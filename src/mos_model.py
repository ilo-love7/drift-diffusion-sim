"""MOS electrostatics and the charge-sheet MOSFET.

Why this module is analytical
-----------------------------
The full numerical drift-diffusion solver in :mod:`dd_solver` resolves the p-n
junction accurately, but a MOS inversion layer is a few nanometres thick.
Resolving it with a finite-volume mesh needs ~0.2 nm spacing near the interface
and the coupled Newton system becomes badly conditioned - which is exactly why
production TCAD tools use specialised meshing and Newton damping there.  The
claim is testable and it holds: ``solve_bvp`` on this equation converges at
``V_G = 1 V`` and diverges above ``V_G ~ 1.2 V``.

Two things follow, and the second one is the reason this module has two classes.

1. For the quantities this project needs (threshold voltage, oxide capacitance,
   inversion charge, long-channel I-V) the classical depletion + charge-sheet
   model is transparent and cheap, and it is the same physics the Level-1
   compact model of project S1 discretises.  That is
   :class:`MOSElectrostatics`, and it is cross-checked against the SPICE
   results.

2. A numerical solve is *not* the only alternative to the charge sheet.  In one
   dimension the Poisson-Boltzmann equation has a first integral, so the exact
   electrostatics of the same classical model are a scalar root find plus a
   quadrature.  That is :class:`ExactMOS`, and it exists to measure what the
   charge sheet costs rather than to replace the compact model: at ``V_G = 3 V``
   the charge-sheet surface potential is 2.48 V against a true 0.90 V, and its
   inversion charge is 190 % high just above threshold.

Neither is quantum mechanics.  Confinement pushes the inversion charge about a
nanometre away from the interface and raises the effective oxide thickness, so
:class:`ExactMOS` is exact only *within* the classical model, and its
capacitances are upper bounds.

References for the equations: Sze & Ng, *Physics of Semiconductor Devices*,
3rd ed., ch. 4; Tsividis, *Operation and Modeling of the MOS Transistor*.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import brentq

from dd_solver import EPS0, Q, thermal_voltage


@dataclass
class MOSElectrostatics:
    """Long-channel n-MOSFET electrostatics on a uniformly doped p-substrate.

    Parameters
    ----------
    Na
        Substrate doping [m^-3].
    tox
        Oxide thickness [m].
    vfb
        Flat-band voltage [V].
    mu_n
        Electron mobility [m^2/V/s].
    w_over_l
        Gate width / length ratio.
    """

    Na: float = 1e22
    tox: float = 20e-9
    vfb: float = 0.0
    eps_ox: float = 3.9
    eps_si: float = 11.7
    ni: float = 1e16
    mu_n: float = 0.06
    T: float = 300.0
    w_over_l: float = 100.0

    def __post_init__(self) -> None:
        self.VT = thermal_voltage(self.T)
        self.cox = self.eps_ox * EPS0 / self.tox
        self.phi_f = self.VT * np.log(self.Na / self.ni)
        self.eps_s = self.eps_si * EPS0

    # -- surface potential -------------------------------------------------
    def surface_potential(self, vg: float) -> float:
        """Solve the gate voltage balance for the surface potential.

        ``V_G - V_FB = phi_s + sqrt(2 eps_s q N_A phi_s) / C_ox``  (depletion)
        ``V_G - V_FB = phi_s``                                    (accumulation)
        """
        v = vg - self.vfb
        if v <= 0:
            return v

        def f(phi: float) -> float:
            return phi + np.sqrt(2 * self.eps_s * Q * self.Na * phi) / self.cox - v

        return brentq(f, 0.0, max(v, 1e-3) + 0.5)

    def depletion_width(self, phi_s: float) -> float:
        if phi_s <= 0:
            return 0.0
        return float(np.sqrt(2 * self.eps_s * phi_s / (Q * self.Na)))

    def depletion_charge(self, phi_s: float) -> float:
        """Depletion charge per unit area [C/m^2] (positive for p-substrate)."""
        return float(np.sqrt(2 * self.eps_s * Q * self.Na * max(phi_s, 0.0)))

    def inversion_charge(self, vg: float) -> float:
        """Inversion charge per unit area [C/m^2] (negative electron charge).

        Above threshold the surface potential is pinned at ``2 phi_F`` and any
        extra gate voltage is absorbed by the inversion layer, which gives the
        charge-sheet result ``Q_inv = -C_ox (V_G - V_th)``.
        """
        if vg <= self.vth:
            return 0.0
        return float(-self.cox * (vg - self.vth))

    # -- threshold and capacitance ----------------------------------------
    @property
    def vth(self) -> float:
        """V_th = V_FB + 2 phi_F + Q_dep(2 phi_F) / C_ox."""
        qdep = self.depletion_charge(2 * self.phi_f)
        return self.vfb + 2 * self.phi_f + qdep / self.cox

    def capacitance(self, vg: float) -> float:
        """Small-signal gate capacitance per unit area [F/m^2]."""
        phi_s = self.surface_potential(vg)
        if phi_s <= 0:
            return self.cox                      # accumulation
        if phi_s >= 2 * self.phi_f + 0.05:
            return self.cox                      # strong inversion (LF C-V)
        cd = np.sqrt(self.eps_s * Q * self.Na / (2 * max(phi_s, 1e-9)))
        return float(self.cox * cd / (self.cox + cd))

    def cv_curve(self, vg_min: float = -1.0, vg_max: float = 3.0,
                 n: int = 200) -> Dict[str, np.ndarray]:
        vg = np.linspace(vg_min, vg_max, n)
        phi_s = np.array([self.surface_potential(v) for v in vg])
        cap = np.array([self.capacitance(v) for v in vg])
        qinv = np.array([self.inversion_charge(v) for v in vg])
        return {"vg": vg, "phi_s": phi_s, "c": cap, "q_inv": qinv,
                "cox": np.full_like(vg, self.cox), "vth": self.vth}

    # -- long-channel current ---------------------------------------------
    def id_vds(self, vgs: np.ndarray, vds: np.ndarray, lam: float = 0.02) -> np.ndarray:
        """Charge-sheet drain current, same functional form as the Level-1 model."""
        vgs = np.asarray(vgs, float)
        vds = np.asarray(vds, float)
        beta = self.mu_n * self.cox * self.w_over_l
        vov = vgs - self.vth
        lin = beta * (vov * vds - 0.5 * vds ** 2) * (1 + lam * vds)
        sat = 0.5 * beta * vov ** 2 * (1 + lam * vds)
        out = np.where(vds < vov, lin, sat)
        return np.where(vov <= 0, 0.0, np.maximum(out, 0.0))

    @property
    def kp(self) -> float:
        """K_P = mu C_ox [A/V^2], the parameter extracted in project S1."""
        return self.mu_n * self.cox


# --------------------------------------------------------------------------- #
# Exact one-dimensional electrostatics
# --------------------------------------------------------------------------- #
@dataclass
class ExactMOS:
    """Exact Poisson-Boltzmann electrostatics of the MOS capacitor.

    Why this exists
    ---------------
    :class:`MOSElectrostatics` is the charge-sheet model: it solves the surface
    potential from the *depletion* equation and then adds inversion charge as a
    sheet at the interface.  Two consequences are worth measuring rather than
    asserting:

    * the surface potential it reports is not pinned by inversion, so at
      ``V_G = 2 V`` it returns 1.58 V for a device whose true surface potential
      is 0.87 V - an artefact of a model that has no inversion charge in
      Poisson's equation;
    * the charge-sheet inversion charge ``-C_ox (V_G - V_th)`` is a linear
      extrapolation of an exponentially rising quantity, and its error is
      therefore largest just above threshold.

    Neither can be fixed inside the charge-sheet framework, but neither needs a
    numerical solve either.  In one dimension the Poisson-Boltzmann equation has
    a first integral: multiplying by ``dpsi/dx`` and integrating from the neutral
    bulk gives

        E(psi)^2 = (2 q / eps_s) F(psi),
        F(psi)   = n_b VT (e^{psi/VT} - 1) + N_A VT (e^{-psi/VT} - 1) + N_A psi

    where ``F`` is exactly ``int_0^psi (n - p + N_A) dpsi'``.  Gauss's law at the
    interface then turns the gate voltage into a **scalar** root find, and every
    other quantity - inversion charge, fixed charge, carrier profile, small-signal
    capacitance - is a quadrature over ``psi``.  No mesh, no Newton iteration, no
    conditioning problem.

    That matters because the conditioning problem is real: ``solve_bvp`` on the
    same equation converges at ``V_G = 1 V`` and diverges above ``1.2 V``, because
    the carrier density spans twenty decades across two nanometres.  The closed
    form sidesteps it entirely.

    Signs: ``psi`` is measured from the neutral bulk, positive for band bending
    towards inversion on a p-type substrate.  ``E = -dpsi/dx`` points into the
    semiconductor, and ``Q_sc = -eps_s E(psi_s)`` is the total semiconductor
    charge per unit area (negative in depletion and inversion).
    """

    Na: float = 1e22
    tox: float = 20e-9
    vfb: float = 0.0
    eps_ox: float = 3.9
    eps_si: float = 11.7
    ni: float = 1e16
    T: float = 300.0

    VT: float = field(init=False, default=0.0)
    Cox: float = field(init=False, default=0.0)
    eps_s: float = field(init=False, default=0.0)
    phi_f: float = field(init=False, default=0.0)
    n_b: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        self.VT = thermal_voltage(self.T)
        self.Cox = self.eps_ox * EPS0 / self.tox
        self.eps_s = self.eps_si * EPS0
        self.phi_f = self.VT * np.log(self.Na / self.ni)
        self.n_b = self.ni ** 2 / self.Na

    # -- the first integral ------------------------------------------------
    def space_charge_integral(self, psi):
        """``F(psi) = int_0^psi (n - p + N_A) dpsi'``  [m^-3 V]."""
        psi = np.asarray(psi, float)
        # exp(psi/VT) is evaluated as expm1 to keep the small-psi limit exact:
        # at psi -> 0 the three terms cancel to first order and a naive
        # difference of exponentials loses all the digits that matter
        return (self.n_b * self.VT * np.expm1(psi / self.VT)
                + self.Na * self.VT * np.expm1(-psi / self.VT)
                + self.Na * psi)

    def field(self, psi):
        """``E = -dpsi/dx`` at the point where the potential is ``psi``."""
        psi = np.asarray(psi, float)
        return np.sign(psi) * np.sqrt(
            2.0 * Q * np.abs(self.space_charge_integral(psi)) / self.eps_s)

    # -- the scalar root find ---------------------------------------------
    def surface_potential(self, vg: float) -> float:
        """Solve ``C_ox (V_G - V_FB - psi_s) = eps_s E(psi_s)`` exactly."""
        v = vg - self.vfb
        if abs(v) < 1e-12:
            return 0.0

        def f(p: float) -> float:
            return self.Cox * (v - p) - self.eps_s * float(self.field(p))

        # psi_s is bracketed by 0 and V_G - V_FB: the oxide drop and the
        # semiconductor drop are both positive and must sum to V_G - V_FB
        lo, hi = (0.0, v) if v > 0 else (v, 0.0)
        return brentq(f, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200)

    # -- charges -----------------------------------------------------------
    def _quad_nodes(self, psi_s: float, n: int = 40001):
        """Quadrature grid in ``t = sqrt(psi/VT)``.

        The substitution removes the ``1/sqrt(psi)`` behaviour of ``1/E`` at the
        neutral end, so a plain trapezoid rule converges spectrally instead of
        fighting an integrable singularity.
        """
        t_s = np.sqrt(max(psi_s, 0.0) / self.VT)
        t = np.linspace(0.0, t_s, n)
        psi = self.VT * t * t
        e = np.maximum(self.field(psi), 1e-300)
        # dx/dt along the profile, and the inversion-charge weight
        dxdt = 2.0 * self.VT * t / e
        w_inv = (np.expm1(t * t)) / e * 2.0 * self.VT * t
        w_fix = (-np.expm1(-t * t)) / e * 2.0 * self.VT * t
        return t, psi, dxdt, w_inv, w_fix

    def charges(self, vg: float) -> Dict[str, float]:
        """``psi_s``, total / inversion / fixed charge, and ``C/C_ox``."""
        return self.charges_at(self.surface_potential(vg))

    def charges_at(self, ps: float) -> Dict[str, float]:
        """Same quantities, parameterised by the surface potential.

        The quantum loop needs the classical solution at an arbitrary ``psi_s``
        rather than at an arbitrary ``V_G``, because the gate voltage is the
        thing it is trying to re-solve.  Keeping one implementation means the
        two entry points cannot drift apart.
        """
        if ps <= 0.0:
            q_sc = -self.eps_s * float(self.field(ps))
            # at flat band the semiconductor capacitance is the Debye
            # capacitance eps_s/L_D, not zero and not C_ox: 0/0 in the general
            # expression, but the limit is well defined
            l_d = np.sqrt(self.eps_s * self.VT / (Q * self.Na))
            c_s = self.eps_s / l_d
            return {"psi_s": ps, "q_sc": q_sc, "q_inv": 0.0, "q_fix": q_sc,
                    "c_over_cox": (c_s / self.Cox) / (1.0 + c_s / self.Cox)}
        t, psi, dxdt, w_inv, w_fix = self._quad_nodes(ps)
        # the inversion weight scales with n_b and the fixed-charge weight with
        # N_A: they differ by twelve orders of magnitude here, and using one
        # prefactor for both silently returns zero for the other
        q_inv = -Q * self.n_b * float(np.trapezoid(w_inv, t))
        q_fix = -Q * self.Na * float(np.trapezoid(w_fix, t))
        # Gauss's law is the definition; the quadratures are the check
        q_sc = -self.eps_s * float(self.field(ps))
        # small-signal: C = C_ox C_s / (C_ox + C_s), C_s = dQ_sc/dpsi_s
        rho = Q * (self.n_b * np.exp(ps / self.VT)
                   - self.Na * np.exp(-ps / self.VT) + self.Na)
        c_s = rho / float(self.field(ps))
        return {"psi_s": ps, "q_sc": q_sc, "q_inv": q_inv,
                "q_fix": q_fix, "c_over_cox": self.Cox * c_s / (self.Cox + c_s)
                / self.Cox}

    # -- spatial profile ---------------------------------------------------
    @staticmethod
    def _distance_from_interface(t: np.ndarray, dxdt: np.ndarray) -> np.ndarray:
        """``x(t_i) = int_{t_i}^{t_s} (dx/dt') dt'``, i.e. distance from x = 0.

        ``t`` increases from the neutral bulk (0) to the interface (``t_s``), so
        the result decreases along the array and is exactly zero at the last
        point, which is where the interface is.
        """
        seg = 0.5 * (dxdt[1:] + dxdt[:-1]) * np.diff(t)
        return np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])

    def profile(self, vg: float, n: int = 40001) -> Dict[str, np.ndarray]:
        """``x``, ``psi``, ``n``, ``p`` from the interface into the bulk."""
        ps = self.surface_potential(vg)
        if ps <= 0.0:
            return {"x": np.array([0.0]), "psi": np.array([ps]),
                    "n": np.array([self.n_b]),
                    "p": np.array([self.Na * np.exp(-ps / self.VT)])}
        t, psi, dxdt, _, _ = self._quad_nodes(ps, n)
        x = self._distance_from_interface(t, dxdt)
        # reverse so that x ascends from the interface into the bulk
        return {"x": x[::-1], "psi": psi[::-1],
                "n": self.n_b * np.exp(psi[::-1] / self.VT),
                "p": self.Na * np.exp(-psi[::-1] / self.VT)}

    # -- inversion layer geometry -----------------------------------------
    def inversion_layer(self, vg: float) -> Dict[str, float]:
        """Centroid depth and the depth holding 90 % of the inversion charge."""
        return self.inversion_layer_at(self.surface_potential(vg))

    def inversion_layer_at(self, ps: float) -> Dict[str, float]:
        """Same geometry, parameterised by the surface potential."""
        # below threshold the (n - n_b) weight is numerical noise: a centroid
        # computed from it would be a number with no meaning
        if ps <= 0.0 or self.charges_at(ps)["q_inv"] > -1e-6 * abs(
                self.charges_at(ps)["q_sc"]):
            return {"centroid_nm": float("nan"), "depth90_nm": float("nan")}
        t, psi, dxdt, w_inv, _ = self._quad_nodes(ps)
        x = self._distance_from_interface(t, dxdt)
        # charge in each segment, and the charge-weighted mean depth
        w = 0.5 * (w_inv[1:] + w_inv[:-1]) * np.diff(t)
        x_mid = 0.5 * (x[1:] + x[:-1])
        total = float(w.sum())
        if total <= 0:
            return {"centroid_nm": float("nan"), "depth90_nm": float("nan")}
        centroid = float((x_mid * w).sum() / total)
        # accumulate from the interface outwards; the index is reversed because
        # x decreases along t
        frac = np.cumsum(w[::-1]) / total
        i90 = int(np.searchsorted(frac, 0.9))
        depth90 = float(x[::-1][min(i90, len(x) - 1)])
        return {"centroid_nm": centroid * 1e9, "depth90_nm": depth90 * 1e9}
