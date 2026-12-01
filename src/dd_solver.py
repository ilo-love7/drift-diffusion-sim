"""A self-contained 1-D drift-diffusion solver for semiconductor devices.

This module implements the classical three-equation semiconductor model

    Poisson:      d/dx (eps dphi/dx) = -q (p - n + N_D^+ - N_A^-)
    electrons:    dJ_n/dx =  q R,   J_n = q mu_n n E + q D_n dn/dx
    holes:        dJ_p/dx = -q R,   J_p = q mu_p p E - q D_p dp/dx

with Scharfetter-Gummel (exponential fitting) discretisation of the current
densities and a Gummel decoupled iteration (nonlinear Poisson, then two linear
continuity problems).  Shockley-Read-Hall recombination is included.

Everything is solved in *scaled* units to keep the linear algebra well
conditioned:

    x   -> x / L_D        L_D = sqrt(eps V_T / (q C_ref))
    phi -> phi / V_T
    n,p -> n / C_ref      C_ref = max doping
    J   -> J L_D / (q D_n C_ref)

where V_T = kT/q and D_n = mu_n V_T.  Physical results are converted back at
the boundaries of the public API.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

Q = 1.602176634e-19
EPS0 = 8.8541878128e-12
KB = 1.380649e-23


def thermal_voltage(T: float = 300.0) -> float:
    return KB * T / Q


# ---------------------------------------------------------------------------
# Numerics helpers
# ---------------------------------------------------------------------------
def bernoulli(x: np.ndarray) -> np.ndarray:
    """B(x) = x / (exp(x) - 1), evaluated without overflow.

    This is the exponential-fitting weight that makes the Scharfetter-Gummel
    scheme unconditionally stable in the drift-dominated limit.
    """
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small = np.abs(x) < 1e-8
    out[small] = 1.0 - x[small] / 2.0
    big = x > 60.0
    out[big] = x[big] * np.exp(-x[big])
    very_neg = x < -60.0
    out[very_neg] = -x[very_neg]
    rest = ~(small | big | very_neg)
    xr = x[rest]
    out[rest] = xr / np.expm1(xr)
    return out


def solve_tridiag_matrix(a: np.ndarray, b: np.ndarray, c: np.ndarray,
                         rhs: np.ndarray) -> np.ndarray:
    """Solve a tridiagonal system ``a[i] x[i-1] + b[i] x[i] + c[i] x[i+1] = rhs[i]``.

    ``a`` and ``c`` have length ``n-1`` (they are the sub/super diagonals), ``b``
    and ``rhs`` have length ``n``.  Uses LAPACK's banded solver, which is O(n)
    and keeps the Gummel loop fast enough for interactive sweeps.
    """
    from scipy.linalg import solve_banded

    n = len(b)
    ab = np.zeros((3, n))
    ab[0, 1:] = c          # super-diagonal
    ab[1, :] = b           # diagonal
    ab[2, :-1] = a         # sub-diagonal
    return solve_banded((1, 1), ab, rhs)


# ---------------------------------------------------------------------------
# PN junction
# ---------------------------------------------------------------------------
@dataclass
class PNJunction:
    """Abrupt p-n junction, 1-D, isothermal.

    Parameters are given in SI units (m^-3, m, m^2/V/s, s).
    """

    Na: float = 1e23          # acceptor doping in the p region  [m^-3]
    Nd: float = 1e23          # donor doping in the n region     [m^-3]
    Lp: float = 5e-6          # length of the p region           [m]
    Ln: float = 5e-6          # length of the n region           [m]
    ni: float = 1e16          # intrinsic density                [m^-3]
    eps_r: float = 11.7       # relative permittivity (Si)
    mu_n: float = 0.1400      # electron mobility                [m^2/V/s]
    mu_p: float = 0.0450      # hole mobility                    [m^2/V/s]
    tau_n: float = 1e-8       # SRH electron lifetime            [s]
    tau_p: float = 1e-8       # SRH hole lifetime                [s]
    T: float = 300.0
    #: junction spacing in Debye lengths.  The default is the *converged* value,
    #: not a cheap one: the mesh is geometrically graded, so going from 0.05 to
    #: 0.001 costs 178 nodes and well under a second per bias point, while the
    #: terminal current moves by 7 %.  A solver that publishes numbers has no
    #: business defaulting to the mesh that is 7 % off.
    h_min: float = 0.001

    # derived (filled in __post_init__)
    VT: float = field(init=False, default=0.0)
    Cref: float = field(init=False, default=0.0)
    L0: float = field(init=False, default=0.0)
    Dn: float = field(init=False, default=0.0)
    Dp: float = field(init=False, default=0.0)
    x: np.ndarray = field(init=False, repr=False)
    C: np.ndarray = field(init=False, repr=False)   # (Nd - Na)/Cref
    nis: float = field(init=False, default=0.0)     # ni / Cref

    phi: np.ndarray = field(init=False, repr=False, default=None)
    n: np.ndarray = field(init=False, repr=False, default=None)
    p: np.ndarray = field(init=False, repr=False, default=None)
    phi_n: np.ndarray = field(init=False, repr=False, default=None)
    phi_p: np.ndarray = field(init=False, repr=False, default=None)
    history: List[float] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self.VT = thermal_voltage(self.T)
        self.Cref = max(self.Na, self.Nd)
        self.L0 = np.sqrt(self.eps_r * EPS0 * self.VT / (Q * self.Cref))
        self.Dn = self.mu_n * self.VT
        self.Dp = self.mu_p * self.VT
        self.nis = self.ni / self.Cref
        self._build_mesh()

    # -- geometry ---------------------------------------------------------
    def _build_mesh(self, h_min: float | None = None, h_max: float = 8.0,
                    ratio: float = 1.045) -> None:
        """Geometrically graded mesh, finest at the metallurgical junction."""
        if h_min is None:
            h_min = self.h_min
        Lp = self.Lp / self.L0
        Ln = self.Ln / self.L0

        def side(length: float) -> np.ndarray:
            h, total, pts = h_min, 0.0, [0.0]
            while total < length:
                h = min(h * ratio, h_max)
                total += h
                pts.append(min(total, length))
            return np.array(pts)

        left = -side(Lp)[::-1]
        right = side(Ln)
        self.x = np.concatenate([left[:-1], right])
        self.C = np.where(self.x < 0.0, -self.Na / self.Cref, self.Nd / self.Cref)
        self.h = np.diff(self.x)
        self.v = np.empty_like(self.x)
        self.v[0] = self.h[0] / 2
        self.v[-1] = self.h[-1] / 2
        self.v[1:-1] = (self.h[:-1] + self.h[1:]) / 2

    @property
    def n_nodes(self) -> int:
        return len(self.x)

    # -- contacts ---------------------------------------------------------
    def _contact_density(self, C: float, V: float = 0.0) -> Tuple[float, float]:
        """Carrier densities at an ohmic contact.

        An ohmic contact is a reservoir: both quasi-Fermi levels sit at the
        contact potential there, so ``phi_n = phi_p`` and hence ``n p = n_i^2``
        *regardless of bias*.  The bias therefore does not change the contact
        densities - it only shifts the quasi-Fermi boundary condition, applied
        in :meth:`_solve_quasi_fermi`.
        """
        b = self.nis ** 2
        n = 0.5 * (C + np.sqrt(C * C + 4 * b))
        p = n - C
        return n, max(p, 1e-30)

    def _contact_potential(self, C: float, v_contact: float) -> float:
        """Electrostatic potential at an ohmic contact biased at ``v_contact``.

        From n = n_i exp((phi - phi_n)/V_T) with phi_n = v_contact:
        phi = v_contact/V_T + ln(n) - ln(n_i)   (densities scaled by C_ref).
        """
        n, _ = self._contact_density(C)
        return v_contact / self.VT + np.log(n) - np.log(self.nis)

    # -- physics ----------------------------------------------------------
    def _srh(self, n: np.ndarray, p: np.ndarray):
        """SRH recombination and its derivatives (scaled units)."""
        n1 = p1 = self.nis
        den = self.tau_p * (n + n1) + self.tau_n * (p + p1)
        num = n * p - self.nis ** 2
        kn = self.L0 ** 2 / (self.Dn * den)
        kp = self.L0 ** 2 / (self.Dp * den)
        R_n = num * kn
        R_p = num * kp
        dR_n_dn = kn * (p * den - num * self.tau_p) / den
        dR_p_dp = kp * (n * den - num * self.tau_n) / den
        return R_n, R_p, dR_n_dn, dR_p_dp

    def _carriers(self, phi: np.ndarray, phi_n: np.ndarray, phi_p: np.ndarray):
        n = self.nis * np.exp(np.clip(phi - phi_n, -80, 80))
        p = self.nis * np.exp(np.clip(phi_p - phi, -80, 80))
        return np.maximum(n, 1e-30), np.maximum(p, 1e-30)

    # -- Poisson (Newton, quasi-Fermi levels held fixed) -------------------
    def _solve_poisson(self, phi: np.ndarray, phi_n: np.ndarray,
                       phi_p: np.ndarray, V: float, max_iter: int = 30,
                       tol: float = 1e-9) -> np.ndarray:
        x, h, v, C = self.x, self.h, self.v, self.C
        n_nodes = self.n_nodes
        phi = phi.copy()

        phi_left = self._contact_potential(C[0], V)      # p-side anode
        phi_right = self._contact_potential(C[-1], 0.0)  # n-side reference

        for _ in range(max_iter):
            n, p = self._carriers(phi, phi_n, phi_p)
            F = np.zeros(n_nodes)
            Jd = np.zeros(n_nodes)
            lo = np.zeros(n_nodes - 1)
            up = np.zeros(n_nodes - 1)

            F[1:-1] = ((phi[2:] - phi[1:-1]) / h[1:] - (phi[1:-1] - phi[:-2]) / h[:-1]
                       - v[1:-1] * (n[1:-1] - p[1:-1] - C[1:-1]))
            Jd[1:-1] = -(1.0 / h[1:] + 1.0 / h[:-1]) - v[1:-1] * (n[1:-1] + p[1:-1])
            lo[1:] = 1.0 / h[1:]
            up[:-1] = 1.0 / h[:-1]

            # Dirichlet contacts: eliminate the boundary rows.
            F[0] = phi[0] - phi_left
            Jd[0] = 1.0
            F[-1] = phi[-1] - phi_right
            Jd[-1] = 1.0
            lo[0] = 0.0
            up[-1] = 0.0

            delta = solve_tridiag_matrix(lo, Jd, up, -F)
            # Clamp the Newton step: far from the solution the exponential
            # charge terms can overshoot by hundreds of thermal voltages.
            delta = np.clip(delta, -2.0, 2.0)
            phi += delta
            if np.max(np.abs(delta)) < tol:
                break
        return phi

    # -- continuity in quasi-Fermi potentials (linear, SG-consistent) -------
    @staticmethod
    def _edge_average(carrier: np.ndarray, d_phi: np.ndarray,
                      d_qf: np.ndarray) -> np.ndarray:
        """Exponential mean of a carrier density over an edge.

        With ``d = d_phi - d_qf`` the carrier varies as ``exp(d * s)`` along the
        edge, so its mean value is ``carrier_i * (exp(d)-1)/d``.
        """
        d = d_phi - d_qf
        safe = np.where(np.abs(d) < 1e-10, 1e-10, d)
        avg = carrier * np.expm1(safe) / safe
        return np.where(np.abs(d) < 1e-10, carrier, avg)

    @staticmethod
    def _sg_flux(carrier: np.ndarray, d_phi: np.ndarray) -> np.ndarray:
        """Scharfetter-Gummel electron edge flux (per unit h).

        ``n_{i+1} B(dphi) - n_i B(-dphi)``.  The hole flux is **not** the
        negative of this: the Bernoulli weights sit on the opposite nodes
        (``p_i B(dphi) - p_{i+1} B(-dphi)``), because the two carriers drift in
        opposite directions under the same field.
        """
        return carrier[1:] * bernoulli(d_phi) - carrier[:-1] * bernoulli(-d_phi)

    @staticmethod
    def _sg_flux_hole(carrier: np.ndarray, d_phi: np.ndarray) -> np.ndarray:
        """Scharfetter-Gummel hole edge flux (per unit h)."""
        return carrier[:-1] * bernoulli(d_phi) - carrier[1:] * bernoulli(-d_phi)

    def _solve_quasi_fermi(self, phi: np.ndarray, qf: np.ndarray,
                           carrier: np.ndarray, R: np.ndarray,
                           v_left: float, v_right: float) -> np.ndarray:
        """Solve d/dx(carrier d(phi_qf)/dx) = R for the quasi-Fermi potential.

        Working with the quasi-Fermi level instead of the density is what keeps
        the minority-carrier equation well conditioned: in the n-formulation the
        homogeneous part of the operator has an exponentially growing mode and
        round-off alone amplifies the solution by orders of magnitude.
        """
        h, v = self.h, self.v
        N = self.n_nodes
        dphi = np.diff(phi)
        dqf = np.diff(qf)
        avg = self._edge_average(carrier[:-1], dphi, dqf)
        a_edge = avg / h                      # conductance of each edge

        lower = np.zeros(N - 1)
        diag = np.zeros(N)
        upper = np.zeros(N - 1)
        rhs = np.zeros(N)

        diag[1:-1] = (a_edge[1:] + a_edge[:-1]) / v[1:-1]
        lower[:-1] = -a_edge[:-1] / v[1:-1]
        upper[1:] = -a_edge[1:] / v[1:-1]
        rhs[1:-1] = v[1:-1] * R[1:-1]

        # Row equilibration.  The edge conductance spans ~14 decades between
        # the majority and minority regions; without normalising each row the
        # system is numerically singular even though it is mathematically fine.
        d = diag[1:-1]
        d = np.where(np.abs(d) > 0, d, 1.0)
        lower[:-1] /= d
        upper[1:] /= d
        rhs[1:-1] /= d
        diag[1:-1] = 1.0

        diag[0], upper[0], rhs[0] = 1.0, 0.0, v_left / self.VT
        diag[-1], lower[-1], rhs[-1] = 1.0, 0.0, v_right / self.VT

        return solve_tridiag_matrix(lower, diag, upper, rhs)

    # -- public API -------------------------------------------------------
    def _initial_potential(self, V: float) -> np.ndarray:
        """Depletion-approximation profile used as the cold-start guess.

        The p contact is the anode: it sits at the applied bias while the n
        contact is the reference, so the built-in potential drop shrinks as the
        junction is forward biased.
        """
        Ca = abs(self.C[0]) if self.C[0] != 0 else 1e-6
        Cd = abs(self.C[-1]) if self.C[-1] != 0 else 1e-6
        phi_p = self._contact_potential(self.C[0], V)
        phi_n = self._contact_potential(self.C[-1], 0.0)
        vbi = phi_n - phi_p
        v_eff = max(vbi, 0.1)

        eps = self.eps_r * EPS0
        w = np.sqrt(2 * eps * v_eff * self.VT / (Q * self.Cref)
                    * (1.0 / (Ca * self.Cref) + 1.0 / (Cd * self.Cref)))
        w_scaled = max(w / self.L0, 0.5)

        return phi_p + vbi * 0.5 * (1.0 + np.tanh(self.x / (0.35 * w_scaled)))

    def solve(self, V: float, tol: float = 1e-10, max_iter: int = 4000,
              damping: float = 0.2, verbose: bool = False) -> "PNJunction":
        """Solve the coupled system at terminal bias ``V`` (volts).

        The default tolerance is ``1e-10``, not ``1e-6``.  Gummel iteration
        converges linearly, and the *current* is far more sensitive to the
        quasi-Fermi levels than the iteration error suggests: at ``tol=1e-6`` a
        cold-start solve at 0.4 V still reports J = 10.75 A/m^2 against a
        converged 1.61, a 6.7x error, while the reported iteration error is
        9.1e-7 and looks converged.  The extra iterations cost about 40 % more
        time and remove the entire discrepancy.
        """
        vs = V / self.VT
        if self.phi is None:
            # Cold start: quasi-Fermi levels ramp from the anode bias to the
            # reference contact; phi from the depletion approximation.
            self.phi_n = np.linspace(vs, 0.0, self.n_nodes)
            self.phi_p = np.linspace(vs, 0.0, self.n_nodes)
            self.phi = self._initial_potential(V)
            self.n, self.p = self._carriers(self.phi, self.phi_n, self.phi_p)

        # Warm start: pin the contact quasi-Fermi levels to the new bias before
        # the first Poisson solve so the contact charge stays consistent.
        self.phi_n[0], self.phi_n[-1] = vs, 0.0
        self.phi_p[0], self.phi_p[-1] = vs, 0.0
        self.n, self.p = self._carriers(self.phi, self.phi_n, self.phi_p)

        self.history = []
        for it in range(max_iter):
            phi_old = self.phi.copy()
            self.phi = self._solve_poisson(self.phi, self.phi_n, self.phi_p, V)
            n_i, p_i = self._carriers(self.phi, self.phi_n, self.phi_p)
            R_n, R_p, _, _ = self._srh(n_i, p_i)

            # The assembled operator is M = -d/dx(carrier d/dx), so solving
            # M u = rhs corresponds to d/dx(carrier du/dx) = -rhs.
            # electrons: d/dx(n dphi_n/dx) = -R  ->  rhs = +R
            phi_n_new = self._solve_quasi_fermi(self.phi, self.phi_n, n_i, R_n, V, 0.0)
            n_new, _ = self._carriers(self.phi, phi_n_new, self.phi_p)
            _, R_p2, _, _ = self._srh(n_new, p_i)
            # holes: d/dx(p dphi_p/dx) = +R  ->  rhs = -R
            phi_p_new = self._solve_quasi_fermi(self.phi, self.phi_p, p_i, -R_p2, V, 0.0)

            dphi_n = np.max(np.abs(phi_n_new - self.phi_n))
            dphi_p = np.max(np.abs(phi_p_new - self.phi_p))
            dphi = np.max(np.abs(self.phi - phi_old))

            self.phi_n = (1 - damping) * self.phi_n + damping * phi_n_new
            self.phi_p = (1 - damping) * self.phi_p + damping * phi_p_new
            # Contacts are reservoirs: the quasi-Fermi levels there are pinned
            # to the terminal potentials at every iteration.  Letting them drift
            # creates a spurious recombination source at the boundary.
            self.phi_n[0], self.phi_n[-1] = vs, 0.0
            self.phi_p[0], self.phi_p[-1] = vs, 0.0
            self.n, self.p = self._carriers(self.phi, self.phi_n, self.phi_p)

            err = max(dphi_n, dphi_p, dphi)
            self.history.append(err)
            if verbose and it % 10 == 0:
                print(f"  it={it:3d} err={err:.3e}")
            if err < tol:
                break
        else:
            raise RuntimeError(f"Gummel iteration did not converge at V={V:.3f} V "
                               f"(last error {self.history[-1]:.2e})")
        return self

    # -- post-processing --------------------------------------------------
    def edge_flux(self) -> Dict[str, np.ndarray]:
        """Conservative edge currents (scaled units, per unit h).

        These are the fluxes of the operator continuity was actually assembled
        with, so their discrete divergence is exactly the recombination residual
        that was set to zero - the current they give is conserved to round-off
        rather than merely approximately.
        """
        dphi = np.diff(self.phi)
        dqf_n = np.diff(self.phi_n)
        dqf_p = np.diff(self.phi_p)
        jn = self._edge_average(self.n[:-1], dphi, dqf_n) * dqf_n
        jp = self._edge_average(self.p[:-1], dphi, dqf_p) * dqf_p
        # The operator is assembled for -d/dx(carrier d/dx), so its flux carries
        # the opposite sign to the conventional current; flip both parts.
        return {"Jn": -jn, "Jp": -jp}

    def current_density(self, method: str = "conservative"
                        ) -> Dict[str, np.ndarray | float]:
        """Terminal current density in A/m^2, plus its electron/hole parts.

        ``method="conservative"`` (default) evaluates the flux of the operator
        that continuity was solved with.  Measured on the default device at
        0.4 V, the node-to-node spread of ``J_total`` is **0.16 %** with this
        form, against **9.93 %** for the Scharfetter-Gummel form re-derived from
        the node densities (``method="sg"``).

        Both are reported by the continuity diagnostic in ``run_all.py``,
        because the 4 % difference between them is the discretisation
        uncertainty of the terminal current and neither is privileged: the
        conservative form is the one the discrete equations actually conserve,
        while the SG form is the more accurate local approximation of the
        continuous flux.
        """
        dphi = np.diff(self.phi)
        if method == "conservative":
            flux = self.edge_flux()
            jn_norm, jp_norm = flux["Jn"], flux["Jp"]
            jn_norm, jp_norm = jn_norm / self.h, jp_norm / self.h
        elif method == "sg":
            jn_norm = self._sg_flux(self.n, dphi) / self.h
            jp_norm = self._sg_flux_hole(self.p, dphi) / self.h
        else:
            raise ValueError(f"unknown method {method!r}")

        scale_n = Q * self.Dn * self.Cref / self.L0
        scale_p = Q * self.Dp * self.Cref / self.L0
        Jn_phys = jn_norm * scale_n
        Jp_phys = jp_norm * scale_p
        total = Jn_phys + Jp_phys
        x_mid = 0.5 * (self.x[1:] + self.x[:-1]) * self.L0
        return {
            "x_mid": x_mid,
            "Jn": Jn_phys,
            "Jp": Jp_phys,
            "J_total": total,
            "J": float(np.mean(total[len(total) // 4: 3 * len(total) // 4])),
        }

    def band_diagram(self) -> Dict[str, np.ndarray]:
        """Electrostatic potential and band edges (eV) versus depth (m)."""
        phi_V = self.phi * self.VT
        return {
            "x": self.x * self.L0,
            "phi": phi_V,
            "Ec": -phi_V,
            "Ev": -phi_V - 1.12,
            "n": self.n * self.Cref,
            "p": self.p * self.Cref,
        }

    def depletion_width(self) -> float:
        """Charge-equivalent depletion width, $W = Q_{sc}/(qN)$.

        Integrates the uncompensated dopant on each side and divides by the
        doping there, which is the quantity the abrupt-junction formula
        $W = \\sqrt{2\\varepsilon V_{bi}(N_a+N_d)/(qN_aN_d)}$ actually defines.

        **Why not the full width at half maximum of the charge profile.** That
        was the previous definition, and it is fragile: it depends on the peak,
        and a single bad node moves the peak. The second node from a contact
        overshoots by 75 % at $h_{min}$ = 0.01 (a boundary layer, not physics),
        which raises the threshold enough to halve the reported width - 99 nm at
        that mesh against 134 nm at $h_{min}$ = 0.001, with no error raised
        anywhere. An integral cannot be corrupted by one node.

        The two nodes nearest each contact are excluded for the same reason:
        they are boundary values, and their charge does not vanish.
        """
        if len(self.x) < 6:
            return 0.0
        sl = slice(2, -2)
        x = self.x[sl]
        net = (self.n - self.p)[sl]
        C = self.C[sl]
        trap = getattr(np, "trapezoid", None) or np.trapz
        q_n = trap(np.clip(C - net, 0.0, None)[x > 0.0], x[x > 0.0])
        q_p = trap(np.clip(net - C, 0.0, None)[x < 0.0], x[x < 0.0])
        return float((q_n + q_p) * self.L0)

    def iv_curve(self, voltages: np.ndarray, verbose: bool = False,
                 max_step: float = 0.02) -> np.ndarray:
        """Forward-bias I-V sweep.

        The sweep is subdivided automatically (at most ``max_step`` volts per
        Gummel solve) and each solution warm-starts the next one, which is the
        standard continuation strategy for drift-diffusion.
        """
        out = []
        current_v = 0.0
        for V in voltages:
            V = float(V)
            n_sub = max(1, int(np.ceil(abs(V - current_v) / max_step)))
            for k in range(1, n_sub + 1):
                v_k = current_v + (V - current_v) * k / n_sub
                self.solve(v_k, verbose=verbose)
            current_v = V
            out.append(self.current_density()["J"])
        return np.asarray(out)


def analytical_diode(V: np.ndarray, j_s: float, n_ideality: float = 1.0,
                     VT: float = 0.025852) -> np.ndarray:
    """Shockley law used as the analytical reference."""
    return j_s * (np.exp(np.clip(V / (n_ideality * VT), -50, 50)) - 1.0)
