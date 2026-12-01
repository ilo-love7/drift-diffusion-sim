"""MOS electrostatics and the charge-sheet MOSFET.

Why this module is analytical
-----------------------------
The full numerical drift-diffusion solver in :mod:`dd_solver` resolves the p-n
junction accurately, but a MOS inversion layer is 1-3 nm thick.  Resolving it
with a finite-volume mesh needs sub-Angstrom spacing near the interface and the
coupled Newton system becomes badly conditioned - which is exactly why
production TCAD tools use specialised meshing and Newton damping there.

For the quantities this project needs (threshold voltage, oxide capacitance,
inversion charge, long-channel I-V) the classical depletion + charge-sheet
model is both accurate and transparent, and it is the same physics that the
Level-1 compact model of project S1 discretises.  So the MOS part is solved in
closed form and cross-checked against the SPICE results.

References for the equations: Sze & Ng, *Physics of Semiconductor Devices*,
3rd ed., ch. 4; Tsividis, *Operation and Modeling of the MOS Transistor*.
"""

from __future__ import annotations

from dataclasses import dataclass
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
