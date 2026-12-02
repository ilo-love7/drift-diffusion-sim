"""1-D Schrodinger solution of the MOS inversion layer.

Why this exists
---------------
:class:`mos_model.ExactMOS` solves the *classical* Poisson-Boltzmann problem
exactly, and both its docstring and the repository's limitation list end with the
same sentence: confinement pushes the inversion charge about a nanometre away
from the interface, which raises the effective oxide thickness, so every
capacitance in this repository is an upper bound.  That is a claim about a
number, so the number is computed here.

Method
------
Effective-mass approximation, one band per valley ladder, on a uniform finite
grid.  For a (100) Si surface the six conduction-band valleys split into two
ladders, and both are kept because their quantisation masses differ by a factor
of five:

===========  =====  ==========  ==========
ladder       g_v    m_z / m0    m_d / m0
===========  =====  ==========  ==========
Delta2       2      0.916       0.19
Delta4       4      0.19        0.417
===========  =====  ==========  ==========

Each ladder is a 1-D eigenproblem

    -hbar^2/(2 m_z) d^2 psi/dz^2 + V(z) psi = E psi,     V(z) = -q phi(z)

measured from the bulk conduction-band edge, with a **finite** 3.1 eV barrier on
the oxide side.  The barrier is kept finite for honesty rather than because it
matters: :func:`barrier_sensitivity` sweeps it from 2 eV to a numerically
infinite wall and the centroid moves by 4.6 %, so the 3.1 eV number is not
carrying the result.

Subbands are occupied with the 2-D density of states,

    n_i = g_v * m_d kT / (pi hbar^2) * ln(1 + exp((E_F - E_i)/kT)),

and ``E_F`` is fixed by requiring the total inversion charge to equal the
classical value at the same surface potential.  Matching *charge* rather than
Fermi level matters: the latter would mix the quantum shift with a different
amount of charge, and the two effects could not then be separated.
:func:`quantum_threshold_gap` measures exactly that difference, which turns out
to be the largest single effect of confinement.

Two numerical traps, both of which produced wrong answers first
----------------------------------------------------------------
The domain has to reach the neutral bulk.  The well here is ``psi_s`` (0.9 V)
deep and about 340 nm wide, so a 20 nm domain does not truncate a tail - it
turns continuum states into box states with eigenvalues that do not exist and
populations large enough to move the centroid by 10 %.  The default domain is
400 nm and :func:`convergence_check` sweeps depth, grid step and ladder length
independently.

The root find is done in electron-volts.  An absolute tolerance of 1e-14 on a
Fermi level of order 1e-19 J is larger than the whole bracket, and ``brentq``
then returns a bracket edge while still reporting success.

Self-consistency is not established
-----------------------------------
Feeding the classical potential to the Schrodinger solver is the Hartree
approximation without the charge's own screening.  Closing the loop by feeding
the quantum charge back into Poisson does **not** converge:
:meth:`QuantumMOS.fixed_point_sequence` runs it and the centroid walks from
5 nm to over 100 nm in ten passes with successive ratios all above one.  The
reason is structural, not numerical, and it is set out in that method's
docstring: the correction as written holds the bulk potential fixed while
moving the surface potential by tens of millivolts, and holding both requires
the charge to change, which at fixed gate voltage it does.  So the numbers here
are Hartree-level and no number from this module should be quoted as
self-consistent.  Even the sign of the residual error is open: a flatter well
would confine the quantum charge less, but it would also spread the classical
reference the shift is measured against.

Sign conventions follow :mod:`mos_model`: ``psi`` is measured from the neutral
bulk and is positive in inversion, ``z`` points into the semiconductor, and the
interface is at ``z = 0``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

from dd_solver import Q
from mos_model import ExactMOS

HBAR = 1.054571817e-34
M0 = 9.1093837015e-31
KB = 1.380649e-23

#: conduction-band effective density of states of Si at 300 K (m^-3).
#: Only used to turn the bulk electron density into a Fermi level, so a 10 %
#: error here is 2.5 meV - below the resolution of anything reported.
N_C = 2.8e25

#: (name, valley degeneracy, quantisation mass, 2-D DOS mass) per ladder, in m0
LADDERS = (
    ("Delta2", 2, 0.916, 0.19),
    ("Delta4", 4, 0.19, 0.417),
)

#: Si/SiO2 conduction-band offset - the barrier the wavefunction sees at z = 0
BARRIER_EV = 3.1


def triangular_well_e1(field: float, mass_m0: float) -> float:
    """Ground state of an infinite triangular well, ``E1 = c (qF)^(2/3)``.

    ``E1 = (hbar^2/2m)^(1/3) (9 pi q F / 8)^(2/3)``.  Used as an independent
    check on the eigensolver: build a potential that really is ``-qF z`` and the
    numerical eigenvalue must reproduce this.
    """
    m = mass_m0 * M0
    return (HBAR ** 2 / (2.0 * m)) ** (1.0 / 3.0) * (9.0 * np.pi * Q * abs(field) / 8.0) ** (2.0 / 3.0)


def triangular_check(field: float = 1e8, mass_m0: float = 0.19,
                     n_states: int = 3) -> Dict[str, float]:
    """Eigensolver and centroid against the analytic triangular well.

    The MOS potential is not triangular - the field decays with depth - so it
    cannot validate the solver on its own.  This builds a potential that *is*
    ``-qF z`` behind a 100 eV wall and compares the lowest eigenvalues and the
    ground-state centroid with the closed-form values.  If the grid, the
    tridiagonal assembly, the normalisation or the centroid arithmetic were
    wrong, this fails; nothing else in the module can distinguish those cases.
    """
    z_max, dz = 40e-9, 0.02e-9
    n = int(round(z_max / dz)) + 1
    z = np.linspace(0.0, z_max, n)
    v = Q * abs(field) * z
    v[0] = 100.0 * Q                          # infinite wall, numerically
    t = HBAR ** 2 / (2.0 * mass_m0 * M0 * dz * dz)
    e, w = eigh_tridiagonal(2.0 * t + v[1:-1], np.full(n - 3, -t),
                            select="i", select_range=(0, n_states - 1))
    full = np.zeros((len(e), n))
    full[:, 1:-1] = w.T
    norm = np.sqrt(np.trapezoid(full ** 2, z, axis=1))
    full = full / norm[:, None]
    zbar = float(np.trapezoid(z * full[0] ** 2, z))
    e1 = float(e[0] / Q)
    analytic = float(triangular_well_e1(field, mass_m0) / Q)
    return {
        "numeric_e1_mev": e1 * 1e3,
        "analytic_e1_mev": analytic * 1e3,
        "rel_error": abs(e1 - analytic) / analytic,
        # for a triangular well the ground-state centroid is exactly (2/3) E1/qF
        "numeric_centroid_nm": zbar * 1e9,
        "analytic_centroid_nm": (2.0 / 3.0) * e1 / field * 1e9,
    }


def convergence_check(mos: ExactMOS, vg: float,
                      spacings=(0.1e-9, 0.05e-9, 0.025e-9),
                      depths=(100e-9, 200e-9, 400e-9, 600e-9),
                      state_counts=(20, 30, 45)) -> Dict[str, object]:
    """Centroid against grid step, domain depth and ladder length.

    Three truncations could bias the answer: the grid step (which sets how well
    a 2 nm wavefunction is resolved), the depth of the domain, and the number of
    subbands kept.  All three are swept independently so the reported centroid
    can be quoted with a numerical error bar.

    The depth sweep is the one that matters.  A domain that is too short does
    not merely truncate a tail: it turns continuum states into box states, so
    the ladder is populated by eigenvalues that do not exist.  The well here is
    ``psi_s`` deep (0.9 V) and about 340 nm wide, so a domain has to reach a few
    hundred nanometres before the bound spectrum stops depending on it.
    """
    psi_s = mos.surface_potential(vg)
    by_dz = {f"{dz * 1e9:.3f} nm": QuantumMOS(mos, dz=dz).solve(psi_s)["centroid_nm"]
             for dz in spacings}
    by_depth = {f"{d * 1e9:.0f} nm": QuantumMOS(mos, z_max=d).solve(psi_s)["centroid_nm"]
                for d in depths}
    by_states = {f"{n}": QuantumMOS(mos, n_states=n).solve(psi_s)["centroid_nm"]
                 for n in state_counts}
    return {"by_spacing": by_dz, "by_depth": by_depth, "by_states": by_states}


def _dos_prefactor(g_v: float, m_d: float, T: float) -> float:
    """``g_v m_d kT / (pi hbar^2)`` - occupation per unit ``ln(1+exp(...))``."""
    return g_v * m_d * KB * T / (np.pi * HBAR ** 2)


def fermi_from_bulk(mos: ExactMOS) -> float:
    """Equilibrium Fermi level from the bulk doping (J, bulk band edge = 0).

    In the neutral bulk the electron density is ``n_b = n_i^2 / N_A``, so the
    Fermi level sits ``kT ln(n_b / N_c)`` below the bulk conduction band edge.
    Because the Fermi level is flat, this is also the level the inversion layer
    has to be filled to, and it is what a self-consistent solve would impose
    instead of matching the classical charge.
    """
    return KB * mos.T * float(np.log(mos.n_b / N_C))


def quantum_threshold_gap(mos: ExactMOS, psi_s: float) -> Dict[str, float]:
    """What charge matching hides: the Fermi level it had to invent.

    The quantum charge starts at ``E1`` above the band edge because the
    wavefunction vanishes at the interface, while the classical charge sits
    right at the band edge.  Holding the same sheet density therefore requires a
    *higher* Fermi level than the device actually has, and the difference is the
    quantum threshold shift: at fixed gate voltage the surface potential has to
    rise by roughly this much before the inversion charge recovers.

    The size of that effect is measured by refilling the same subbands to the
    equilibrium Fermi level from :func:`fermi_from_bulk` and comparing the
    charge with the classical one.  Both Fermi levels are reported in meV
    relative to the interface band edge.
    """
    qm = QuantumMOS(mos)
    r = qm.solve(psi_s)
    e_ref = float(np.interp(0.0, qm.z, r["potential"]))
    ef_eq = fermi_from_bulk(mos)
    at_eq = qm.solve(psi_s, ef=ef_eq)
    q_cls = mos.charges_at(psi_s)["q_inv"]
    return {
        "ef_matched_mev": float(r["ef_mev"]),
        "ef_equilibrium_mev": float((ef_eq - e_ref) / Q * 1e3),
        "gap_mev": float(r["ef_mev"] - (ef_eq - e_ref) / Q * 1e3),
        "charge_fraction_at_equilibrium": float(at_eq["q_inv"] / q_cls)
        if q_cls else float("nan"),
        "centroid_at_equilibrium_nm": float(at_eq["centroid_nm"]),
    }


@dataclass
class QuantumMOS:
    """Quantum correction to the inversion layer of one :class:`ExactMOS` device.

    The device is passed in rather than copied, so every classical number that
    the quantum result is compared against comes from the same code the rest of
    the repository uses.
    """

    mos: ExactMOS
    dz: float = 0.05e-9
    # 400 nm is not a free parameter: the classical solution needs about 340 nm
    # to recover the bulk, and a shorter domain does not truncate a tail so much
    # as manufacture eigenvalues (see convergence_check)
    z_max: float = 400e-9
    z_ox: float = 1.0e-9
    barrier_ev: float = BARRIER_EV
    n_states: int = 30

    T: float = field(init=False, default=0.0)
    z: np.ndarray = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.T = self.mos.T
        n_ox = int(round(self.z_ox / self.dz))
        n_si = int(round(self.z_max / self.dz))
        self.z = np.concatenate([
            np.linspace(-self.z_ox, 0.0, n_ox, endpoint=False),
            np.linspace(0.0, self.z_max, n_si + 1),
        ])

    # -- classical background at a given surface potential ------------------
    def classical_profile(self, psi_s: float) -> Dict[str, np.ndarray]:
        """Exact classical ``psi(z)`` for an arbitrary ``psi_s``.

        :meth:`ExactMOS.profile` is parameterised by gate voltage; the quantum
        loop needs it parameterised by surface potential, which is what the
        first-integral quadrature actually computes.
        """
        mos = self.mos
        t, psi, dxdt, _, _ = mos._quad_nodes(psi_s)
        x = mos._distance_from_interface(t, dxdt)
        # reverse to ascend from the interface, then interpolate onto the grid
        xs, ps = x[::-1], psi[::-1]
        psi_z = np.interp(self.z, xs, ps)
        psi_z = np.where(self.z >= 0.0, psi_z, 0.0)
        return {"x": xs, "psi": psi_z,
                "n": mos.n_b * np.exp(psi_z / mos.VT),
                "p": mos.Na * np.exp(-psi_z / mos.VT)}

    def potential(self, psi_z: np.ndarray) -> np.ndarray:
        """Electron potential energy (J): the well inside, 3.1 eV outside."""
        v = np.where(self.z >= 0.0, -Q * psi_z, self.barrier_ev * Q)
        return v

    # -- one ladder ---------------------------------------------------------
    def ladder_states(self, v: np.ndarray, mass_m0: float) -> tuple:
        """Lowest ``n_states`` eigenvalues (J) and normalised wavefunctions."""
        m = mass_m0 * M0
        t = HBAR ** 2 / (2.0 * m * self.dz * self.dz)
        diag = 2.0 * t + v[1:-1]
        off = np.full(len(diag) - 1, -t)
        n = max(1, min(self.n_states, len(diag) - 1))
        e, w = eigh_tridiagonal(diag, off, select="i", select_range=(0, n - 1))
        full = np.zeros((len(e), len(self.z)))
        full[:, 1:-1] = w.T
        norm = np.sqrt(np.trapezoid(full ** 2, self.z, axis=1))
        return e, full / np.maximum(norm, 1e-300)[:, None]

    def occupations(self, energies: np.ndarray, g_v: float, m_d: float,
                    ef: float) -> np.ndarray:
        """2-D subband populations (m^-2) at Fermi level ``ef`` (J)."""
        pre = _dos_prefactor(g_v, m_d * M0, self.T)
        return pre * np.log1p(np.exp((ef - energies) / (KB * self.T)))

    # -- one bias -----------------------------------------------------------
    def solve(self, psi_s: float, psi_z: Optional[np.ndarray] = None,
              match_charge: Optional[float] = None,
              ef: Optional[float] = None) -> Dict[str, object]:
        """Subbands, occupations and centroid at one surface potential.

        ``psi_z`` overrides the confining potential (the self-consistent loop
        supplies its own); by default the exact classical profile is used, which
        is the Hartree approximation.

        ``match_charge`` is the inversion charge per unit area (C/m^2, negative)
        that the total quantum charge is matched to; by default the classical
        value at this ``psi_s``, which is what makes the comparison controlled.

        ``ef`` (J) skips the matching and fills the subbands to a given Fermi
        level instead, which is how a self-consistent solve would do it.
        """
        if psi_z is None:
            psi_z = self.classical_profile(psi_s)["psi"]
        v = self.potential(psi_z)

        if match_charge is None:
            match_charge = self.mos.charges_at(psi_s)["q_inv"]
        target = -match_charge / Q                       # positive m^-2
        empty = {"psi_s": psi_s, "q_inv": 0.0, "centroid_nm": float("nan"),
                 "states": [], "e1_mev": float("nan"),
                 "ground_fraction": float("nan"), "n_z": np.zeros_like(self.z),
                 "potential": v, "psi_z": psi_z, "n_bound": 0,
                 "highest_mev": float("nan"), "highest_share": float("nan"),
                 "ef_mev": float("nan")}
        if target <= 0.0 and ef is None:
            return empty

        ladders = []
        # A state only counts as confined if it sits below the potential at the
        # far edge of the domain, which is the bulk band edge to within the
        # residual band bending.  Everything above that is a continuum state
        # that the finite domain has disguised as a bound one; it has no 2-D
        # density of states and must not be occupied.
        e_cont = float(v[-1])
        for name, g_v, m_z, m_d in LADDERS:
            e, w = self.ladder_states(v, m_z)
            keep = e < e_cont
            ladders.append({"name": name, "g_v": g_v, "m_d": m_d,
                            "E": e[keep], "psi": w[keep]})
        if any(len(s["E"]) == 0 for s in ladders):
            return empty

        def total(ef: float) -> float:
            return float(sum(
                self.occupations(s["E"], s["g_v"], s["m_d"], ef).sum()
                for s in ladders))

        # E_F is monotone in the total population, so the bracket only has to
        # straddle the answer; both ends are checked rather than assumed.
        # The root find is done in electron-volts, not joules: an absolute
        # tolerance of 1e-14 on a quantity of order 1e-19 J is larger than the
        # whole bracket, and brentq then returns a point on the bracket edge
        # instead of the root.
        if ef is None:
            e_min = min(float(s["E"][0]) for s in ladders)
            lo, hi = e_min - 40 * KB * self.T, e_min + 1.0 * Q
            if not (total(lo) <= target <= total(hi)):
                return empty
            ef_ev = brentq(lambda x: total(x * Q) - target, lo / Q, hi / Q,
                           xtol=1e-12, rtol=1e-13)
            ef = ef_ev * Q

        # subband energies are reported relative to the band edge at the
        # interface, which is what "E1 = 60 meV" means in the literature; the
        # absolute eigenvalue sits at -0.9 eV and is not the quoted quantity
        e_ref = float(np.interp(0.0, self.z, v))

        n_z = np.zeros_like(self.z)
        total_n = 0.0
        ground = 0.0
        flat: List[dict] = []
        for s in ladders:
            occ = self.occupations(s["E"], s["g_v"], s["m_d"], ef)
            for k, (e_k, n_k) in enumerate(zip(s["E"], occ)):
                n_z += n_k * s["psi"][k] ** 2
                total_n += n_k
                if k == 0:
                    ground += n_k
                flat.append({"ladder": s["name"], "index": k,
                             "E_mev": float((e_k - e_ref) / Q * 1e3),
                             "n": float(n_k)})
        centroid = float(np.trapezoid(self.z * n_z, self.z)
                         / max(np.trapezoid(n_z, self.z), 1e-300))
        return {
            "psi_s": psi_s, "q_inv": -Q * total_n,
            "centroid_nm": centroid * 1e9, "states": flat,
            "e1_mev": min(s["E_mev"] for s in flat),
            "ground_fraction": ground / max(total_n, 1e-30),
            "n_z": n_z, "ef_mev": float((ef - e_ref) / Q * 1e3),
            "n_bound": len(flat),
            "highest_mev": max(s["E_mev"] for s in flat),
            # the population of the topmost state, which is what says whether
            # the ladder was cut where it still mattered
            "highest_share": max(flat, key=lambda s: s["E_mev"])["n"]
            / max(total_n, 1e-30),
            "potential": v, "psi_z": psi_z,
        }

    # -- self-consistent Poisson-Schrodinger --------------------------------
    def _correction(self, n_q: np.ndarray, prof: Dict[str, np.ndarray]) -> tuple:
        """Potential correction produced by a given quantum charge density.

        Returns ``(dE, dpsi)`` on the grid, both zero at ``z_max`` by
        construction because the integrand is zero beyond the inversion layer.
        Adding ``dpsi`` to the exact classical profile gives the potential that
        the charge ``n_q`` actually implies, which is the Hartree correction the
        cheap calculation omits.
        """
        dq = n_q - prof["n"]
        seg = 0.5 * (dq[1:] + dq[:-1]) * np.diff(self.z)
        # dE(z) = -(q/eps_s) * (charge beyond z)
        de = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]]) * (-Q / self.mos.eps_s)
        seg_de = 0.5 * (de[1:] + de[:-1]) * np.diff(self.z)
        # dpsi(z) = int_z^z_max dE dz', a reverse cumulative sum
        dpsi = np.concatenate([np.cumsum(seg_de[::-1])[::-1], [0.0]])
        return de, np.where(self.z >= 0.0, dpsi, 0.0)

    def fixed_point_sequence(self, vg: float, n_passes: int = 10) -> Dict[str, object]:
        """Run the naive Poisson fixed point and report where it goes.

        This exists to justify what is *not* reported.  Feeding the quantum
        charge density back into Poisson is the obvious next step, and it does
        not work: the map is unstable.  Two things are measured here.

        The iteration.  ``psi -> psi + dpsi`` with the total charge held at the
        classical value gives a centroid sequence whose successive ratios are
        all above one (measured 1.2 to 2.0 at 3 V), so the centroid walks from
        5 nm to over 100 nm in ten passes.  That is not a converged inversion
        layer; it is a runaway.

        The reason.  ``_correction`` solves ``eps dpsi'' = -q (n_q - n_cls)``
        with ``dpsi = 0`` at the far end, i.e. it holds the *bulk* potential
        fixed.  Charge is matched, so the far field is zero by construction, but
        nothing then holds the surface potential fixed - the correction moves
        ``psi(0)`` by tens of millivolts.  Holding both ends requires the charge
        to change, and at fixed gate voltage it does change, because the
        redistribution changes the inversion capacitance.  So a consistent
        correction has to re-solve the gate equation together with Poisson and
        Schrodinger; doing one without the other is not a small perturbation of
        the answer, it is an inconsistent step.

        Returns the centroid and interface-potential sequences so the report can
        quote the divergence instead of describing it.
        """
        mos = self.mos
        psi_s = float(mos.surface_potential(vg))
        prof = self.classical_profile(psi_s)
        psi_z = prof["psi"].copy()
        base = self.solve(psi_s)
        q_fixed = base["q_inv"]
        i0 = int(np.searchsorted(self.z, 0.0))
        centroids, dpsi_mv = [], []
        for _ in range(n_passes):
            r = self.solve(psi_s, psi_z=psi_z, match_charge=q_fixed)
            _, dpsi = self._correction(r["n_z"], prof)
            centroids.append(float(r["centroid_nm"]))
            dpsi_mv.append(float(dpsi[i0] * 1e3))
            psi_z = psi_z + dpsi
        ratios = [centroids[k + 1] / centroids[k]
                  for k in range(len(centroids) - 1) if centroids[k] > 0]
        return {"centroid_nm": centroids, "dpsi_interface_mv": dpsi_mv,
                "ratios": ratios, "hartree_centroid_nm": base["centroid_nm"],
                "diverges": bool(all(x > 1.0 for x in ratios))}

    def turning_point_nm(self, psi_s: float, energy_mev: float) -> float:
        """Depth where the classical potential has risen by ``energy_mev``.

        An independent geometric check on the eigenstates: a confined state with
        energy ``E1`` above the interface band edge has to live inside this
        depth, so a centroid far outside it would mean the eigensolver or the
        potential is wrong.
        """
        prof = self.classical_profile(psi_s)
        i0 = int(np.searchsorted(self.z, 0.0))
        target = prof["psi"][i0] - energy_mev * 1e-3
        # search only inside the semiconductor: classical_profile pads the
        # oxide side with zeros, which are below any target and would be
        # picked up as the first crossing
        below = np.flatnonzero(prof["psi"][i0:] <= target)
        if len(below) == 0:
            return float(self.z_max * 1e9)
        return float(self.z[i0 + below[0]] * 1e9)


def barrier_sensitivity(mos: ExactMOS, psi_s: float,
                        barriers=(2.0, 3.1, 5.0, 100.0)) -> Dict[str, float]:
    """Centroid against the assumed barrier height, including an infinite wall.

    An infinite wall is the usual textbook shortcut.  Running it alongside the
    finite ones says how much of the answer is the electrostatics and how much is
    the barrier, and a 100 eV wall is numerically infinite.
    """
    return {f"{b:.1f} eV": QuantumMOS(mos, barrier_ev=b).solve(psi_s)["centroid_nm"]
            for b in barriers}
