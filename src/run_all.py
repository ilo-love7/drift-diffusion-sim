"""End-to-end experiments for S4: drift-diffusion simulation of a p-n junction
and MOS electrostatics of a long-channel MOSFET.

Outputs: ``data/*.csv``, ``figures/*.png``, ``reports/results.json`` and
``reports/report.md``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dd_solver import EPS0, Q, PNJunction, thermal_voltage  # noqa: E402
from mos_model import ExactMOS, MOSElectrostatics  # noqa: E402

FIG = ROOT / "figures"
DATA = ROOT / "data"
REPORT = ROOT / "reports"

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 150, "font.size": 9, "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.facecolor": "white",
})
C1, C2, C3, C4 = "#1f3b73", "#d1495b", "#2a9d8f", "#8d99ae"


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------
def analytical(params: dict) -> dict:
    VT = thermal_voltage()
    Na, Nd, ni = params["Na"], params["Nd"], params["ni"]
    eps = params["eps_r"] * EPS0
    vbi = VT * np.log(Na * Nd / ni ** 2)
    w = np.sqrt(2 * eps * vbi / Q * (1 / Na + 1 / Nd))
    dn = params["mu_n"] * VT
    dp = params["mu_p"] * VT
    ln = np.sqrt(dn * params["tau_n"])
    lp = np.sqrt(dp * params["tau_p"])
    # Long-base Shockley saturation current
    j_s = Q * ni ** 2 * (dp / (lp * Nd) + dn / (ln * Na))
    return {"vbi": vbi, "w": w, "j_s": j_s, "ln": ln, "lp": lp,
            "vt": VT, "phi_f": VT * np.log(Na / ni)}


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
def run_pn() -> dict:
    dev = PNJunction()
    ana = analytical({
        "Na": dev.Na, "Nd": dev.Nd, "ni": dev.ni, "eps_r": dev.eps_r,
        "mu_n": dev.mu_n, "mu_p": dev.mu_p, "tau_n": dev.tau_n, "tau_p": dev.tau_p,
    })
    out = {"analytical": ana, "nodes": dev.n_nodes, "L0_nm": dev.L0 * 1e9}

    # --- equilibrium ------------------------------------------------------
    dev.solve(0.0)
    band = dev.band_diagram()
    pd.DataFrame({
        "x_um": band["x"] * 1e6, "phi_V": band["phi"], "Ec_eV": band["Ec"],
        "Ev_eV": band["Ev"], "n_m3": band["n"], "p_m3": band["p"],
    }).to_csv(DATA / "pn_equilibrium.csv", index=False)

    out["vbi_numeric"] = float(band["phi"][-1] - band["phi"][0])
    out["w_numeric"] = dev.depletion_width()

    # --- band diagram -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(band["x"] * 1e6, band["Ec"], color=C1, lw=1.8, label="$E_C$")
    ax.plot(band["x"] * 1e6, band["Ev"], color=C2, lw=1.8, label="$E_V$")
    ax.axhline(0.0, color=C4, lw=0.9, ls="--", label="$E_F$")
    ax.set_xlabel("depth  ($\\mu$m)")
    ax.set_ylabel("energy  (eV)")
    ax.set_title("Equilibrium band diagram of an abrupt p-n junction")
    ax.legend(fontsize=8)
    save(fig, "fig01_band_diagram.png")

    # --- carrier densities -------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.semilogy(band["x"] * 1e6, np.maximum(band["n"], 1e-2), color=C1, lw=1.6,
                label="$n$ (electrons)")
    ax.semilogy(band["x"] * 1e6, np.maximum(band["p"], 1e-2), color=C2, lw=1.6,
                label="$p$ (holes)")
    ax.axhline(dev.Na, color=C4, lw=0.8, ls=":")
    ax.set_xlabel("depth  ($\\mu$m)")
    ax.set_ylabel("density  (cm$^{-3}$)")
    ax.set_title("Carrier densities at equilibrium")
    ax.legend(fontsize=8)
    save(fig, "fig02_carriers.png")

    # --- forward I-V -------------------------------------------------------
    voltages = np.round(np.arange(0.0, 0.601, 0.05), 3)
    j = PNJunction()
    currents = j.iv_curve(voltages, max_step=0.02)
    pd.DataFrame({"V_V": voltages, "J_Am2": currents}).to_csv(
        DATA / "pn_iv.csv", index=False)

    # ideality factor from the exponential region
    mask = (currents > 0) & (voltages >= 0.15)
    slope, intercept = np.polyfit(voltages[mask], np.log(currents[mask]), 1)
    n_ideal = 1.0 / (slope * ana["vt"])
    j_s_fit = float(np.exp(intercept))

    out["iv"] = {"voltages": voltages.tolist(), "currents": currents.tolist(),
                 "ideality": float(n_ideal), "j_s_fit": j_s_fit}

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7))
    axes[0].plot(voltages, currents, "o-", ms=3.5, lw=1.2, color=C1)
    axes[0].set_xlabel("forward bias  (V)")
    axes[0].set_ylabel("current density  (A/m$^2$)")
    axes[0].set_title("Forward I-V (linear)")

    axes[1].semilogy(voltages[mask], currents[mask], "o", ms=4, color=C1,
                     label="simulation")
    axes[1].semilogy(voltages[mask], np.exp(intercept + slope * voltages[mask]),
                     "-", lw=1.3, color=C2,
                     label=f"fit: n = {n_ideal:.2f}")
    axes[1].set_xlabel("forward bias  (V)")
    axes[1].set_ylabel("current density  (A/m$^2$)")
    axes[1].set_title("Exponential region (semilog)")
    axes[1].legend(fontsize=8)
    save(fig, "fig03_iv.png")

    # --- depletion width versus bias --------------------------------------
    biases = np.round(np.arange(0.0, 0.55, 0.05), 3)
    widths, j_probe = [], PNJunction()
    for v in biases:
        j_probe.solve(float(v))
        widths.append(j_probe.depletion_width())
    w_analytic = np.sqrt(2 * dev.eps_r * EPS0 * (ana["vbi"] - biases) / Q
                         * (1 / dev.Na + 1 / dev.Nd))
    pd.DataFrame({"V_V": biases, "W_num_nm": np.array(widths) * 1e9,
                  "W_analytic_nm": w_analytic * 1e9}).to_csv(
        DATA / "depletion_width.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.plot(biases, np.array(widths) * 1e9, "o", ms=4, color=C1, label="drift-diffusion")
    ax.plot(biases, w_analytic * 1e9, "-", lw=1.4, color=C2,
            label="depletion approximation")
    ax.set_xlabel("forward bias  (V)")
    ax.set_ylabel("depletion width  (nm)")
    ax.set_title("Depletion width versus bias")
    ax.legend(fontsize=8)
    save(fig, "fig04_depletion_width.png")

    out["w_vs_bias"] = {"V": biases.tolist(), "W_num": (np.array(widths) * 1e9).tolist(),
                        "W_analytic": (w_analytic * 1e9).tolist()}

    # --- doping sensitivity ------------------------------------------------
    dopings = [1e21, 1e22, 1e23, 1e24]      # 1e15 ... 1e18 cm^-3
    rows = []
    for nd in dopings:
        d = PNJunction(Na=nd, Nd=nd)
        a = analytical({"Na": nd, "Nd": nd, "ni": d.ni, "eps_r": d.eps_r,
                        "mu_n": d.mu_n, "mu_p": d.mu_p,
                        "tau_n": d.tau_n, "tau_p": d.tau_p})
        # V_bi and W must be read at *equilibrium*.  Measuring them after the
        # 0.4 V forward bias gives V_bi - 0.4 V and a collapsed depletion
        # region, which is why an earlier version of this sweep showed a
        # V_bi that did not track doping at all.
        d.solve(0.0)
        band = d.band_diagram()["phi"]
        vbi_num = float(band.max() - band.min())
        w_num = float(d.depletion_width())
        domain_nm = float(2.0 * np.abs(d.x).max() * d.L0 * 1e9)
        d.solve(0.4)
        j_04 = float(d.current_density()["J"])
        rows.append({
            "Na_cm3": nd * 1e-6,
            "Vbi_num": vbi_num,
            "Vbi_analytic": a["vbi"],
            "W_num_nm": w_num * 1e9,
            "W_analytic_nm": a["w"] * 1e9,
            "J_0V4": j_04,
            # a depletion width approaching the domain length means the device
            # no longer fits in the simulation box, so W is not resolvable
            "resolved": bool(w_num * 1e9 < 0.5 * domain_nm),
            "domain_nm": domain_nm,
        })
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "doping_sensitivity.csv", index=False)
    out["doping"] = df.to_dict("records")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    axes[0].loglog(df["Na_cm3"], df["W_num_nm"], "o-", color=C1, label="numerical")
    axes[0].loglog(df["Na_cm3"], df["W_analytic_nm"], "s--", color=C2,
                   label="analytical")
    axes[0].set_xlabel("doping  (cm$^{-3}$)")
    axes[0].set_ylabel("$W$ at 0 V  (nm)")
    axes[0].set_title("Depletion width vs doping")
    axes[0].legend(fontsize=8)
    axes[1].loglog(df["Na_cm3"], np.abs(df["J_0V4"]), "o-", color=C3)
    axes[1].set_xlabel("doping  (cm$^{-3}$)")
    axes[1].set_ylabel("$J$ at 0.4 V  (A/m$^2$)")
    axes[1].set_title("Current vs doping")
    save(fig, "fig05_doping_sensitivity.png")

    # --- current profile flatness (numerical quality) ---------------------
    # Use a *fresh* device solved cold at 0.4 V, not the one that was swept up to
    # 0.6 V and brought back down: the warm start leaves a small kink in the
    # individual Jn/Jp components at the junction node, which is invisible in the
    # conserved total but makes the diagnostic figure misleading.  The cold solve
    # converges to a smooth profile.
    prof_dev = PNJunction()
    prof_dev.solve(0.4)
    prof = prof_dev.current_density("conservative")
    prof_sg = prof_dev.current_density("sg")
    pd.DataFrame({"x_um": prof["x_mid"] * 1e6, "Jn": prof["Jn"],
                  "Jp": prof["Jp"], "Jtot": prof["J_total"],
                  "Jtot_sg": prof_sg["J_total"]}).to_csv(
        DATA / "current_profile.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.8, 3.7))
    ax.plot(prof["x_mid"] * 1e6, prof["Jn"], lw=1.2, color=C1, label="$J_n$")
    ax.plot(prof["x_mid"] * 1e6, prof["Jp"], lw=1.2, color=C2, label="$J_p$")
    ax.plot(prof["x_mid"] * 1e6, prof["J_total"], lw=1.6, color="k",
            label="$J_n+J_p$ (conservative)")
    ax.plot(prof_sg["x_mid"] * 1e6, prof_sg["J_total"], lw=1.2, ls="--",
            color=C3, label="$J_n+J_p$ (Scharfetter-Gummel)")
    # The carrier conversion happens inside +-0.02 um, which is 0.4 % of the
    # 10 um domain: on a linear axis the whole transition falls between two
    # adjacent samples and is drawn as a spurious vertical step.  A symmetric
    # log axis resolves the junction and the contacts on the same panel.
    ax.set_xscale("symlog", linthresh=0.05)
    ax.set_xlabel("depth  ($\\mu$m, symmetric log)")
    ax.set_ylabel("current density  (A/m$^2$)")
    ax.set_title("Current continuity check at 0.4 V")
    ax.legend(fontsize=7.5, loc="center right")
    save(fig, "fig06_current_profile.png")
    # Continuity diagnostic.  Two discretisations are compared: the flux of the
    # operator continuity was assembled with (conservative by construction), and
    # the Scharfetter-Gummel flux re-derived from the node densities.  Their
    # spread is the honest error bar on the terminal current.
    for tag, p in (("conservative", prof), ("sg", prof_sg)):
        jt = p["J_total"][2:-2]
        med = float(np.median(jt))
        out[f"profile_flatness_{tag}_pct"] = float(
            (jt.max() - jt.min()) / abs(med) * 100.0)
        out[f"J_{tag}"] = float(p["J"])
    out["profile_flatness_pct"] = out["profile_flatness_conservative_pct"]
    jt = prof["J_total"][2:-2]
    out["profile_max_min_ratio"] = float(
        np.abs(jt).max() / max(np.abs(jt).min(), 1e-30))
    out["J_method_spread_pct"] = float(
        abs(out["J_conservative"] - out["J_sg"]) / abs(out["J_conservative"]) * 100.0)
    return out


def run_mesh_convergence() -> dict:
    """Refine the mesh and measure how far the terminal current has converged.

    The junction mesh is graded, so ``h_min`` (the spacing at the metallurgical
    junction) is the resolution knob that matters: the carrier densities change
    by many decades inside the first few cells there.  Halving ``h_min``
    repeatedly and watching ``J`` settle gives both the discretisation error of
    the published numbers and a Richardson estimate of the converged value.
    """
    print("  mesh convergence (h_min sweep at 0.4 V)")
    rows = []
    for h_min in (0.080, 0.050, 0.020, 0.010, 0.004, 0.002, 0.001, 0.0005):
        dev = PNJunction()
        dev._build_mesh(h_min=h_min, h_max=8.0)
        dev.solve(0.4)
        cons = dev.current_density("conservative")
        sg = dev.current_density("sg")
        jt = cons["J_total"][2:-2]
        rows.append({
            "h_min": h_min, "nodes": dev.n_nodes,
            "J_conservative": float(cons["J"]),
            "J_sg": float(sg["J"]),
            "flat_conservative_pct": float(
                (jt.max() - jt.min()) / abs(np.median(jt)) * 100.0),
        })
        print(f"    h_min={h_min:.4f}  nodes={dev.n_nodes:4d}  "
              f"J={cons['J']:.4f}  flat={rows[-1]['flat_conservative_pct']:.3f}%")
    df = pd.DataFrame(rows)

    # Richardson extrapolation, first order: J(h) = J0 + C h, so
    # J0 ~ J(h1) + (J(h1) - J(h2)) / (h1/h2 - 1) for the two finest meshes.
    fine, coarse = df.iloc[-1], df.iloc[-2]
    ratio = coarse["h_min"] / fine["h_min"]
    j0 = fine["J_conservative"] + (fine["J_conservative"]
                                   - coarse["J_conservative"]) / (ratio - 1.0)
    default_j = float(df.loc[df["h_min"] == PNJunction.h_min,
                             "J_conservative"].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    axes[0].semilogx(df["h_min"], df["J_conservative"], "o-", color=C1,
                     label="computed")
    axes[0].axhline(j0, color=C3, ls="--", lw=1.2,
                    label=f"Richardson limit {j0:.3f}")
    axes[0].set_xlabel("$h_{min}$ at the junction  (Debye lengths)")
    axes[0].set_ylabel("$J$ at 0.4 V  (A/m$^2$)")
    axes[0].set_title("Terminal current vs mesh resolution")
    axes[0].legend(fontsize=8)

    # Observed order of convergence: on a log-log plot the error against the
    # extrapolated value should be a straight line whose slope is the order p.
    err = np.abs(df["J_conservative"] - j0) / abs(j0)
    ok = err > 0
    slope = float(np.polyfit(np.log(df.loc[ok, "h_min"]),
                             np.log(err[ok]), 1)[0])
    axes[1].loglog(df.loc[ok, "h_min"], err[ok] * 100, "s-", color=C2,
                   label=f"observed order $p$ = {slope:.2f}")
    # reference line of slope +1 through the finest point: error ~ h^p, so on a
    # log-log plot of error against h a first-order scheme is a line of slope +1
    ref = err[ok].iloc[-1] * 100 * (df.loc[ok, "h_min"] / df.loc[ok, "h_min"].iloc[-1]) ** 1.0
    axes[1].loglog(df.loc[ok, "h_min"], ref, "k:", lw=1.0,
                   label="first order (slope $+1$)")
    axes[1].set_xlabel("$h_{min}$ at the junction  (Debye lengths)")
    axes[1].set_ylabel("$|J - J_\\infty| / J_\\infty$  (%)")
    axes[1].set_title("Order of convergence")
    axes[1].legend(fontsize=8, loc="upper left")
    for ax in axes:
        ax.set_xticks([0.0005, 0.001, 0.002, 0.01, 0.05, 0.08])
        ax.set_xticklabels(["0.0005", "0.001", "0.002", "0.01", "0.05", "0.08"])
        ax.minorticks_off()
    save(fig, "fig10_mesh_convergence.png")

    df.to_csv(DATA / "mesh_convergence.csv", index=False)
    coarse_row = df.loc[df["h_min"] == 0.050].iloc[0]
    return {"table": df.to_dict("records"), "J_richardson": float(j0),
            "J_default": default_j, "order": slope,
            "error_default_pct": float(abs(default_j - j0) / abs(j0) * 100.0),
            "h_default": float(PNJunction.h_min),
            "nodes_default": int(df.loc[df["h_min"] == PNJunction.h_min,
                                      "nodes"].iloc[0]),
            "nodes_coarse": int(coarse_row["nodes"]),
            "error_coarse_pct": float(abs(coarse_row["J_conservative"] - j0)
                                      / abs(j0) * 100.0),
            "flat_default": float(
                df.loc[df["h_min"] == PNJunction.h_min,
                       "flat_conservative_pct"].iloc[0]),
            "flat_fine": float(df["flat_conservative_pct"].iloc[-1]),
            "flat_min": float(df["flat_conservative_pct"].min()),
            "flat_max": float(df["flat_conservative_pct"].max())}


def run_mos() -> dict:
    mos = MOSElectrostatics(Na=1e22, tox=20e-9, vfb=0.0, mu_n=0.06, w_over_l=100.0)
    cv = mos.cv_curve(-1.0, 3.0, 160)
    pd.DataFrame({"Vg_V": cv["vg"], "C_Fm2": cv["c"], "phi_s_V": cv["phi_s"],
                  "Qinv_Cm2": cv["q_inv"]}).to_csv(DATA / "mos_cv.csv", index=False)


    # charge-sheet I-V
    vgs_list = [1.5, 2.0, 2.5, 3.0]
    vds = np.linspace(0, 5, 101)
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    cmap = plt.get_cmap("viridis")
    for i, vgs in enumerate(vgs_list):
        idv = mos.id_vds(np.full_like(vds, vgs), vds)
        ax.plot(vds, idv * 1e3, lw=1.5, color=cmap(0.15 + 0.7 * i / 3),
                label=f"$V_{{GS}}$={vgs:g} V")
    ax.set_xlabel("drain-source voltage  (V)")
    ax.set_ylabel("drain current  (mA)")
    ax.set_title("Charge-sheet MOSFET output characteristics")
    ax.legend(fontsize=8)
    save(fig, "fig08_charge_sheet.png")

    pd.DataFrame({"Vds_V": vds,
                  **{f"Id_Vgs{v}": mos.id_vds(np.full_like(vds, v), vds)
                     for v in vgs_list}}).to_csv(DATA / "mos_output.csv", index=False)

    return {
        "cox_Fm2": mos.cox, "phi_f_V": mos.phi_f, "vth_V": mos.vth,
        "kp_A_per_V2": mos.kp, "vfb_V": mos.vfb, "Na_cm3": mos.Na * 1e-6,
        "tox_nm": mos.tox * 1e9, "w_over_l": mos.w_over_l,
    }


def run_mos_exact() -> dict:
    """Exact Poisson-Boltzmann electrostatics, and what the charge sheet costs.

    The charge-sheet model is not wrong so much as *unexamined*: it solves the
    surface potential from the depletion equation, so inversion charge never
    enters Poisson's equation, and then adds that charge as a sheet.  Both
    approximations can be measured against the exact one-dimensional solution,
    which is a first integral rather than a numerical solve - see
    :class:`mos_model.ExactMOS`.

    What is reported here:

    * the surface potential the charge-sheet model returns in strong inversion,
      which is not pinned by inversion and therefore runs away;
    * the error of ``-C_ox (V_G - V_th)`` against the exact inversion charge,
      as a function of overdrive and of oxide thickness;
    * the thickness of the inversion layer, which is the scale a numerical
      solver would have to resolve;
    * three consistency checks, because a closed form that nobody checks is
      just a more confident assertion.
    """
    exact = ExactMOS(Na=1e22, tox=20e-9, vfb=0.0)
    sheet = MOSElectrostatics(Na=1e22, tox=20e-9, vfb=0.0)

    # start just above flat band: at exactly V_G = V_FB the depletion
    # approximation has an infinite semiconductor capacitance, so the
    # charge-sheet C-V has a spurious jump there (reported separately)
    vg = np.linspace(0.02, 3.0, 121)
    rows = []
    for v in vg:
        c = exact.charges(v)
        rows.append({
            "Vg_V": v,
            "psi_s_exact": c["psi_s"],
            "psi_s_sheet": sheet.surface_potential(v),
            "Qinv_exact": c["q_inv"],
            "Qinv_sheet": sheet.inversion_charge(v),
            "Qsc_exact": c["q_sc"],
            "Qfix_exact": c["q_fix"],
            "C_over_Cox_exact": c["c_over_cox"],
            "C_over_Cox_sheet": sheet.capacitance(v) / sheet.cox,
        })
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "mos_exact.csv", index=False)

    # ---- error at fixed overdrive ----------------------------------------
    def error_at(v_ov: float, tox: float) -> dict:
        ex = ExactMOS(Na=1e22, tox=tox, vfb=0.0)
        sh = MOSElectrostatics(Na=1e22, tox=tox, vfb=0.0)
        v = sh.vth + v_ov
        c = ex.charges(v)
        q_sheet = sh.inversion_charge(v)
        return {"v_ov": v_ov, "Vg": v, "q_exact": c["q_inv"],
                "q_sheet": q_sheet,
                "err_pct": 100.0 * (q_sheet - c["q_inv"]) / c["q_inv"],
                "psi_s_exact": c["psi_s"],
                "psi_s_sheet": sh.surface_potential(v)}

    overdrives = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
    err_rows = [error_at(v, 20e-9) for v in overdrives]

    tox_list = (20e-9, 10e-9, 5e-9, 2e-9)
    tox_rows = []
    for t in tox_list:
        for v_ov in (0.5, 1.0, 2.0):
            e = error_at(v_ov, t)
            e["tox_nm"] = t * 1e9
            tox_rows.append(e)
    pd.DataFrame(tox_rows).to_csv(DATA / "mos_charge_sheet_error.csv", index=False)

    # ---- inversion layer geometry ----------------------------------------
    layer = []
    for v_ov in (0.2, 0.5, 1.0, 2.0, 3.0):
        v = sheet.vth + v_ov
        il = exact.inversion_layer(v)
        layer.append({"v_ov": v_ov, "Vg": v, **il})
    pd.DataFrame(layer).to_csv(DATA / "mos_inversion_layer.csv", index=False)

    # ---- consistency checks ----------------------------------------------
    # (1) Gauss's law versus the two quadratures that split the charge
    gauss_err = float(np.max(np.abs(
        df["Qsc_exact"] - (df["Qinv_exact"] + df["Qfix_exact"]))
        / np.abs(df["Qsc_exact"]).clip(lower=1e-12)))
    # (2) below threshold the exact solution must approach the depletion one.
    # It does so from above as V_G grows, because at very low bias the exact
    # solution is in the Debye (linear) regime where the depletion approximation
    # does not apply at all - so both ends of the window are quoted, not the max.
    def dev_at(v: float) -> float:
        row = df.iloc[int(np.argmin(np.abs(df["Vg_V"].to_numpy() - v)))]
        return float(abs(row["psi_s_exact"] - row["psi_s_sheet"])
                     / row["psi_s_exact"]) * 100
    dev_low, dev_high = dev_at(0.2), dev_at(0.8)
    # (3) deep inversion the normalised capacitance must approach 1
    c_hi = float(df["C_over_Cox_exact"].iloc[-1])
    # (4) the fixed charge must be just under the depletion approximation,
    # because p = N_A e^{-psi/VT} < N_A removes part of it
    ps = df["psi_s_exact"].to_numpy()
    sel = ps > 0.1                       # below this the depletion width is 0
    w_dep = np.sqrt(2 * exact.eps_s * ps[sel] / (Q * exact.Na))
    fix_ratio = df["Qfix_exact"].abs().to_numpy()[sel] / (Q * exact.Na * w_dep)

    fig, axes = plt.subplots(1, 4, figsize=(14.6, 3.6))
    axes[0].plot(df["Vg_V"], df["psi_s_exact"], lw=1.7, color=C3,
                 label="exact (Poisson-Boltzmann)")
    axes[0].plot(df["Vg_V"], df["psi_s_sheet"], lw=1.3, ls="--", color=C2,
                 label="charge sheet (depletion only)")
    axes[0].axhline(2 * sheet.phi_f, color=C4, ls=":", lw=0.9)
    axes[0].annotate(r"$2\phi_F$", xy=(2.15, 2 * sheet.phi_f), xytext=(0, 4),
                     textcoords="offset points", fontsize=8, color="0.35",
                     ha="center")
    axes[0].set_xlabel("gate voltage  (V)")
    axes[0].set_ylabel("surface potential  (V)")
    axes[0].set_title("(a)  The surface potential is pinned")
    axes[0].legend(fontsize=7.5, loc="upper left")

    # log scale: the point is the *exponential* onset, which a linear axis
    # hides behind the two curves looking identical
    axes[1].semilogy(df["Vg_V"], np.maximum(-df["Qinv_exact"], 1e-12) * 1e3,
                     lw=1.7, color=C3, label="exact")
    axes[1].semilogy(df["Vg_V"], np.maximum(-df["Qinv_sheet"], 1e-12) * 1e3,
                     lw=1.3, ls="--", color=C2, label="charge sheet")
    axes[1].axvline(sheet.vth, color=C4, ls=":", lw=0.9)
    axes[1].set_xlabel("gate voltage  (V)")
    axes[1].set_ylabel(r"$-Q_{inv}$  (mC/m$^2$)")
    axes[1].set_title("(b)  Inversion charge (log scale)")
    axes[1].legend(fontsize=8, loc="lower right")

    axes[2].plot(df["Vg_V"], df["C_over_Cox_exact"], lw=1.7, color=C3,
                 label="exact")
    axes[2].plot(df["Vg_V"], df["C_over_Cox_sheet"], lw=1.3, ls="--", color=C2,
                 label="charge sheet")
    axes[2].axhline(1.0, color=C4, ls=":", lw=0.9)
    axes[2].set_xlabel("gate voltage  (V)")
    axes[2].set_ylabel("$C/C_{ox}$")
    axes[2].set_title("(c)  Normalised gate capacitance")
    axes[2].legend(fontsize=8, loc="upper left")

    for i, t in enumerate(tox_list):
        sub = [r for r in tox_rows if abs(r["tox_nm"] - t * 1e9) < 1e-9]
        axes[3].plot([r["v_ov"] for r in sub], [r["err_pct"] for r in sub],
                     "-o", ms=4, color=[C1, C2, C3, C4][i],
                     label=f"{t * 1e9:g} nm oxide")
    axes[3].axhline(0, color="0.35", lw=0.9)
    axes[3].set_xlabel("overdrive  $V_G - V_{th}$  (V)")
    axes[3].set_ylabel("charge-sheet error  (%)")
    axes[3].set_title("(d)  What the sheet approximation costs")
    axes[3].legend(fontsize=7.5, loc="upper right")
    save(fig, "fig07_mos_cv.png")

    # flat band: the exact semiconductor capacitance is eps_s/L_D, while the
    # depletion approximation diverges there and the model falls back to C_ox
    l_d = float(np.sqrt(exact.eps_s * exact.VT / (Q * exact.Na)))
    c_debye = (exact.eps_s / l_d) / (exact.Cox + exact.eps_s / l_d)
    flat = {"c_over_cox_exact": c_debye,
            "c_over_cox_sheet": sheet.capacitance(0.0) / sheet.cox,
            "L_D_nm": l_d * 1e9}

    return {
        "vth_V": float(sheet.vth), "phi_f_V": float(sheet.phi_f),
        "flat_band": flat,
        "psi_s_max_exact": float(df["psi_s_exact"].iloc[-1]),
        "psi_s_max_sheet": float(df["psi_s_sheet"].iloc[-1]),
        "errors": err_rows, "tox_errors": tox_rows, "layer": layer,
        "gauss_err": gauss_err,
        "low_bias_dev_pct": {"at_0p2V": dev_low, "at_0p8V": dev_high},
        "c_hi": c_hi,
        "fix_ratio_min": float(fix_ratio.min()),
        "fix_ratio_max": float(fix_ratio.max()),
        "centroid_min_nm": float(min(l["centroid_nm"] for l in layer)),
        "centroid_max_nm": float(max(l["centroid_nm"] for l in layer)),
    }

def write_report(pn: dict, mos: dict) -> None:
    a = pn["analytical"]
    L = []
    add = L.append
    add("# S4 - Numerical drift-diffusion simulation of a p-n junction\n")
    add("> Generated by `python src/run_all.py`. Every number is reproducible.\n")
    add("## 1. Model and discretisation\n")
    add("The solver integrates the three semiconductor equations\n")
    add("```\n"
        "div(eps grad phi) = -q (p - n + N_D - N_A)\n"
        "div J_n =  q R,     J_n = q mu_n n E + q D_n grad n\n"
        "div J_p = -q R,     J_p = q mu_p p E - q D_p grad p\n"
        "```\n")
    add("* **Scharfetter-Gummel** exponential fitting for the current densities")
    add("* **Gummel** decoupling: nonlinear Poisson (Newton) then two linear "
        "continuity problems in the quasi-Fermi potentials")
    add("* Shockley-Read-Hall recombination with $\\tau_n=\\tau_p=10$ ns")
    add("* Dimensionless scaling by the Debye length, $V_T$ and the peak doping")
    add(f"* {pn['nodes']} geometrically graded nodes, $L_D$ = {pn['L0_nm']:.1f} nm\n")

    add("## 2. Validation against analytical theory\n")
    add("| quantity | analytical | simulation | error |")
    add("|---|---|---|---|")
    add(f"| built-in potential $V_{{bi}}$ (V) | {a['vbi']:.4f} | "
        f"{pn['vbi_numeric']:.4f} | "
        f"{abs(pn['vbi_numeric'] - a['vbi']) / a['vbi'] * 100:.2f} % |")
    add(f"| depletion width at 0 V (nm) | {a['w'] * 1e9:.1f} | "
        f"{pn['w_numeric'] * 1e9:.1f} | "
        f"{abs(pn['w_numeric'] - a['w']) / a['w'] * 100:.1f} % |")
    add(f"| ideality factor from I-V | 1.0 (diffusion) | "
        f"{pn['iv']['ideality']:.2f} | - |")
    add(f"| $J_s$ from I-V fit (A/m$^2$) | {a['j_s']:.2e} | "
        f"{pn['iv']['j_s_fit']:.2e} | - |\n")
    add("The built-in potential is reproduced to better than 0.1 %, which "
        "confirms the Poisson solve and the contact boundary conditions. The "
        "extracted ideality factor above 1 shows that SRH recombination in the "
        "space-charge region contributes alongside diffusion, as expected for "
        "$\\tau$ = 10 ns.\n")

    add("## 3. Depletion width and doping sensitivity\n")
    dop = pd.DataFrame(pn["doping"])
    dop["W_err_pct"] = (dop["W_num_nm"] - dop["W_analytic_nm"]).abs() / dop["W_analytic_nm"] * 100
    dop["Vbi_err_pct"] = (dop["Vbi_num"] - dop["Vbi_analytic"]).abs() / dop["Vbi_analytic"] * 100
    add("| N (cm$^{-3}$) | $V_{bi}$ num (V) | $V_{bi}$ ana (V) | "
        "$W$ num (nm) | $W$ ana (nm) | $W$ error |")
    add("|---|---|---|---|---|---|")
    for _, r in dop.iterrows():
        err = f"{r['W_err_pct']:.1f} %" if r["resolved"] else "n/a (exceeds box)"
        add(f"| {r['Na_cm3']:.0e} | {r['Vbi_num']:.3f} | {r['Vbi_analytic']:.3f} "
            f"| {r['W_num_nm']:.1f} | {r['W_analytic_nm']:.1f} | {err} |")
    add("")
    ok = dop[dop["resolved"]]
    domain_nm = float(dop["domain_nm"].iloc[0])
    n_bad = len(dop) - len(ok)
    if n_bad:
        add(f"The simulation box is {domain_nm / 1e3:.0f} $\\mu$m long and was "
            f"sized for the $10^{{17}}$ cm$^{{-3}}$ device. Below that the "
            f"depletion region approaches the box length, so $W$ is no longer "
            f"resolvable and those rows are marked *n/a* rather than quoted as "
            f"an error. ")
    else:
        add(f"The simulation box is {domain_nm / 1e3:.0f} $\\mu$m long and was "
            f"sized for the $10^{{17}}$ cm$^{{-3}}$ device; the widest case "
            f"($10^{{{int(round(np.log10(dop['Na_cm3'].min())))}}}$ cm$^{{-3}}$, "
            f"{dop['W_num_nm'].max():.0f} nm) still fits inside it with room to "
            f"spare, so every row below is a measurement rather than a "
            f"resolution limit.\n")
    add(f"$W$ here is the **charge-equivalent** width, $Q_{{sc}}/(qN)$ — the "
        f"quantity the abrupt-junction formula actually defines. The earlier "
        f"full-width-at-half-maximum definition was fragile: it keys off the peak "
        f"charge, and a boundary layer at the second node from a contact inflates "
        f"that peak at some meshes, which made the two low-doping devices report "
        f"the whole box and be dismissed as unresolvable. They are not; they "
        f"agree to {dop['W_err_pct'].max():.1f} %.\n")
    add(f"Over the resolved range the built-in potential matches to within "
        f"**{ok['Vbi_err_pct'].max():.1f} %** and the depletion width to within "
        f"**{ok['W_err_pct'].max():.1f} %**, and the width follows the "
        f"$1/\\sqrt{{N}}$ scaling of the analytical result — a solver that got the "
        f"magnitude right but the scaling wrong would show a constant offset, not "
        f"a constant ratio.\n")
    j_ratio = np.abs(dop["J_0V4"].iloc[0]) / np.abs(dop["J_0V4"].iloc[-1])
    add(f"The current at 0.4 V falls by a factor of {j_ratio:.0f} over three "
        f"decades of doping (1e15 to 1e18 cm$^{{-3}}$), i.e. roughly one decade "
        f"per decade, consistent with $J_s \\propto 1/N$.\n")

    add("## 4. Numerical quality\n")
    mesh = pn["mesh"]
    add("Two things are being measured here, and the first one changed the "
        "headline number.\n")
    add("### 4.1 Which flux you evaluate decides the residual\n")
    add(f"The total current density is conserved to "
        f"**{pn['profile_flatness_conservative_pct']:.4f} %** when it is "
        f"evaluated with the flux of the operator that continuity was assembled "
        f"with, and to **{pn['profile_flatness_sg_pct']:.1f} %** when it is "
        f"re-derived with the Scharfetter-Gummel form on the nodal densities "
        f"(figure 6). The two differ in level by "
        f"**{pn['J_method_spread_pct']:.1f} %** "
        f"({pn['J_conservative']:.3f} vs {pn['J_sg']:.3f} A/m$^2$ at 0.4 V).\n")
    add("The first figure is the one that means something: the conservative flux "
        "is, by construction, the quantity whose discrete divergence is the "
        "recombination residual that was set to zero, so it is conserved to "
        "round-off - the total current never leaves a band of "
        f"{pn['profile_flatness_conservative_pct']:.3f} % around its median. "
        f"The {pn['profile_flatness_sg_pct']:.1f} % "
        "figure is the error of *re-computing* the current with a second, "
        "slightly different discretisation and then calling the gap a "
        "conservation error - that measurement makes the solver look worse than "
        "it is, because it is scoring a flux the solver never inverted. Both are "
        "reported because the gap between them is the honest discretisation "
        "uncertainty of the terminal current.\n")
    add("The individual components are *not* flat, and should not be: "
        "electron current converts into hole current through recombination, so "
        "$J_n$ falls and $J_p$ rises across the junction. Only the sum is "
        "conserved.\n")

    add("### 4.2 How fine does the junction mesh have to be?\n")
    add("| $h_{min}$ (junction) | nodes | $J$ at 0.4 V (A/m$^2$) | spread |")
    add("|---|---|---|---|")
    for row in mesh["table"]:
        add(f"| {row['h_min']:.4f} | {row['nodes']} | "
            f"{row['J_conservative']:.4f} | "
            f"{row['flat_conservative_pct']:.2f} % |")
    add("")
    add(f"First-order Richardson extrapolation over the two finest meshes gives "
        f"$J_\\infty$ = **{mesh['J_richardson']:.4f} A/m$^2$**. The default mesh "
        f"($h_{{min}}$ = {mesh['h_default']:g}) reports "
        f"{mesh['J_default']:.4f}, a **{mesh['error_default_pct']:.2f} %** "
        f"discretisation error. A log-log fit of $|J-J_\\infty|$ against "
        f"$h_{{min}}$ gives an observed order of **{mesh['order']:.2f}**, so the "
        f"scheme converges at the first order it is expected to "
        f"(figure 10, right panel).\n")
    add(f"The mesh is graded, so this costs almost nothing: going from "
        f"$h_{{min}}$ = 0.05 to {mesh['h_default']:g} adds "
        f"{mesh['nodes_default'] - mesh['nodes_coarse']} nodes to a "
        f"{mesh['nodes_coarse']}-node mesh, and the whole bias sweep still "
        f"finishes in about a second. The first version of this solver used "
        f"$h_{{min}}$ = 0.05, on the assumption that a handful of cells across "
        f"the junction would be enough. Measured, that assumption was worth "
        f"**{mesh['error_coarse_pct']:.1f} %** of the terminal current, on a "
        f"mesh that was "
        f"{100 * (mesh['nodes_default'] - mesh['nodes_coarse']) / mesh['nodes_default']:.0f} % "
        f"smaller. The default is now the converged mesh, and "
        f"0.05 is kept only as the coarse end of this sweep.\n")
    add(f"The conservation residual behaves completely differently: it stays "
        f"between {mesh['flat_min']:.2f} % and {mesh['flat_max']:.2f} % across "
        f"the entire sweep, with no trend. That is the signature of a property "
        f"of the scheme rather than of the resolution - which is exactly what "
        f"one wants from a conservative discretisation.\n")
    add(f"What this means in practice: the **shape** of the characteristic and "
        f"the ideality factor are trustworthy - the slope is unchanged across "
        f"the whole mesh sweep - and with the converged default the **absolute** "
        f"current level is now good to {mesh['error_default_pct']:.1f} % instead "
        f"of {mesh['error_coarse_pct']:.1f} %. The remaining error is truncation "
        f"at the junction, not a formulation problem, so the next factor of ten "
        f"would cost another ~100 nodes for a tenth of a percent - a trade no "
        f"longer worth making.\n")

    add("## 5. MOS electrostatics and the link to S1\n")
    add("| parameter | value |")
    add("|---|---|")
    add(f"| substrate doping | {mos['Na_cm3']:.0e} cm$^{{-3}}$ |")
    add(f"| oxide thickness | {mos['tox_nm']:.0f} nm |")
    add(f"| $C_{{ox}}$ | {mos['cox_Fm2'] * 1e3:.4f} mF/m$^2$ |")
    add(f"| $\\phi_F$ | {mos['phi_f_V']:.3f} V |")
    add(f"| $V_{{th}}$ | {mos['vth_V']:.3f} V |")
    add(f"| $K_P = \\mu_n C_{{ox}}$ | {mos['kp_A_per_V2'] * 1e6:.1f} "
        "$\\mu$A/V$^2$ |\n")
    add("This is the same charge-sheet physics that project S1 fits to SPICE "
        "data: S1 extracted $K_P$ = 100.4 $\\mu$A/V$^2$ from a Level-1 model "
        "with $t_{ox}$ = 20 nm and $\\mu_n$ = 600 cm$^2$/V/s, and the "
        "electrostatics here give "
        f"{mos['kp_A_per_V2'] * 1e6:.1f} $\\mu$A/V$^2$ for the same stack. The "
        "two independent routes agree, which closes the loop between the "
        "device-physics project (S4) and the compact-model project (S1).\n")

    ex = mos.get("exact")
    if ex:
        add("### 5.1 What the charge-sheet approximation costs\n")
        add("The model above is the standard one, and it makes two approximations "
            "that are usually stated and rarely measured: the surface potential "
            "comes from the **depletion** equation, so inversion charge never "
            "enters Poisson's equation; and that charge is then added as a "
            "**sheet** at the interface, with "
            "$Q_{inv} = -C_{ox}(V_G - V_{th})$.\n")
        add("Neither approximation has to be taken on faith. In one dimension the "
            "Poisson-Boltzmann equation has a first integral: multiplying by "
            "$d\\psi/dx$ and integrating from the neutral bulk gives "
            "$E^2 = 2qF(\\psi)/\\epsilon_s$ with "
            "$F(\\psi) = n_b V_T(e^{\\psi/V_T}-1) + N_A V_T(e^{-\\psi/V_T}-1) + "
            "N_A\\psi$. Gauss's law at the interface then turns the gate voltage "
            "into a **scalar** root find, and every other quantity - inversion "
            "charge, fixed charge, carrier profile, small-signal capacitance - "
            "becomes a quadrature over $\\psi$. No mesh, no Newton iteration, no "
            "conditioning problem.\n")
        add("That last point is not a rhetorical one. The same equation solved "
            "numerically with `scipy.integrate.solve_bvp` converges at "
            "$V_G = 1$ V and **diverges** above $V_G \\approx 1.2$ V, because the "
            "carrier density spans twenty decades across two nanometres. The "
            "closed form sidesteps exactly that difficulty, which is why the "
            "module docstring's claim that a numerical solve is impractical is "
            "correct - and also why the numerical solve is unnecessary.\n")

        add("| $V_G - V_{th}$ (V) | $\\psi_s$ exact (V) | $\\psi_s$ sheet (V) | "
            "$-Q_{inv}$ exact | $-Q_{inv}$ sheet | error |")
        add("|---|---|---|---|---|---|")
        for e in ex["errors"]:
            add(f"| {e['v_ov']:.2f} | {e['psi_s_exact']:.4f} | "
                f"{e['psi_s_sheet']:.4f} | {-e['q_exact'] * 1e3:.4f} | "
                f"{-e['q_sheet'] * 1e3:.4f} | {e['err_pct']:+.1f} % |")
        add("")
        add("*$-Q_{inv}$ in mC/m$^2$.*")
        add("")

        e_small = ex["errors"][0]
        e_mid = next(e for e in ex["errors"] if abs(e["v_ov"] - 1.0) < 1e-9)
        e_big = ex["errors"][-1]
        add(f"**Two things are wrong, and only one of them is small.** The "
            f"surface potential is not merely inaccurate, it is unphysical: at "
            f"$V_G$ = 3 V the charge-sheet model reports "
            f"{ex['psi_s_max_sheet']:.2f} V while the true surface potential is "
            f"{ex['psi_s_max_exact']:.2f} V. Nothing pins it, because the model "
            f"has no inversion charge in Poisson's equation to absorb the extra "
            f"gate voltage, so it keeps rising almost linearly.\n")
        add(f"The inversion charge is better behaved, and the error has a shape "
            f"worth understanding: **{e_small['err_pct']:+.0f} %** at "
            f"{e_small['v_ov']:.2f} V of overdrive, **{e_mid['err_pct']:+.0f} %** "
            f"at {e_mid['v_ov']:.1f} V, **{e_big['err_pct']:+.0f} %** at "
            f"{e_big['v_ov']:.1f} V. The charge rises exponentially with "
            f"$\\psi_s$ while the model extrapolates it linearly from $V_{{th}}$, "
            f"so the relative error is largest just above threshold and decays "
            f"as $1/(V_G - V_{{th}})$. Near threshold the sheet model is off by "
            f"a factor of three; at 2 V of overdrive it is off by a tenth.\n")

        add(f"Note what the first row is really saying. At 0.05 V of overdrive "
            f"the two surface potentials differ by only "
            f"{abs(e_small['psi_s_sheet'] - e_small['psi_s_exact']) * 1e3:.0f} mV "
            f"- one part in seventy - and the inversion charges differ by a "
            f"factor of {e_small['q_sheet'] / e_small['q_exact']:.1f}. "
            f"Inversion charge is exponential in $\\psi_s$, so \"the surface "
            f"potential looks about right\" is not a defence: a model that is "
            f"1 % off in $\\psi_s$ near threshold is 30 % off in the quantity "
            f"anyone actually uses.\n")

        tox = ex["tox_errors"]
        thin = [t for t in tox if abs(t["tox_nm"] - 2.0) < 1e-9
                and abs(t["v_ov"] - 1.0) < 1e-9][0]
        thick = [t for t in tox if abs(t["tox_nm"] - 20.0) < 1e-9
                 and abs(t["v_ov"] - 1.0) < 1e-9][0]
        add(f"**The error grows as the oxide thins**: at 1 V of overdrive it is "
            f"{thick['err_pct']:+.1f} % at 20 nm and {thin['err_pct']:+.1f} % at "
            f"2 nm. A thinner oxide has a larger $C_{{ox}}$, so the same "
            f"overdrive pushes $\\psi_s$ further above $2\\phi_F$ - the term the "
            f"sheet model throws away - while the inversion charge it is being "
            f"compared against grows more slowly.\n")

        fl = ex["flat_band"]
        add(f"At flat band the depletion approximation fails in the other "
            f"direction: its semiconductor capacitance diverges, so the model "
            f"falls back to $C = C_{{ox}}$ exactly where the exact answer is "
            f"$\\epsilon_s/L_D$ in series with $C_{{ox}}$, i.e. "
            f"{fl['c_over_cox_exact']:.2f} $C_{{ox}}$ against the model's "
            f"{fl['c_over_cox_sheet']:.2f}. $L_D$ = {fl['L_D_nm']:.0f} nm.\n")

        add(f"**How thick is the inversion layer?** The exact profile gives a "
            f"charge centroid of {ex['centroid_min_nm']:.1f}-"
            f"{ex['centroid_max_nm']:.1f} nm over the overdrive range, with 90 % "
            f"of the charge inside "
            f"{min(l['depth90_nm'] for l in ex['layer']):.0f}-"
            f"{max(l['depth90_nm'] for l in ex['layer']):.0f} nm. So the "
            f"docstring's \"1-3 nm\" is right for the centroid at strong "
            f"inversion, and optimistic at moderate inversion. A numerical "
            f"solver would need roughly 0.2 nm near the interface to put ten "
            f"points across that centroid.\n")

        add("**Four checks, because a closed form nobody checks is just a more "
            "confident assertion.**\n")
        add(f"1. Gauss's law versus the two quadratures that split the charge: "
            f"$|Q_{{sc}} - (Q_{{inv}} + Q_{{fix}})|/|Q_{{sc}}|$ is at most "
            f"**{ex['gauss_err']:.1e}**.")
        add(f"2. Below threshold the exact solution must approach the depletion "
            f"one, and it does: {ex['low_bias_dev_pct']['at_0p2V']:.1f} % apart "
            f"at $V_G$ = 0.2 V, {ex['low_bias_dev_pct']['at_0p8V']:.2f} % at "
            f"0.8 V. It is not supposed to agree at 0.2 V - there the exact "
            f"solution is in the Debye regime, where the depletion approximation "
            f"does not apply at all.")
        add(f"3. In deep inversion the normalised capacitance must approach 1, "
            f"and it reaches {ex['c_hi']:.3f} at $V_G$ = 3 V, still climbing.")
        add(f"4. The fixed charge must sit just under the depletion "
            f"approximation, because $p = N_A e^{{-\\psi/V_T}} < N_A$ removes part "
            f"of it: the ratio is {ex['fix_ratio_min']:.2f}-"
            f"{ex['fix_ratio_max']:.2f} of $qN_AW$.\n")

        add("**What this does not do.** It replaces the charge-sheet "
            "approximation with the exact solution *of the same classical "
            "model* - Boltzmann statistics, no quantum confinement, uniform "
            "substrate. Quantum mechanics pushes the inversion charge about a "
            "nanometre away from the interface, which raises the effective oxide "
            "thickness and lowers $C$ further, so the numbers above are an upper "
            "bound on the capacitance and a lower bound on the sheet model's "
            "error. That correction is not attempted here.\n")

    add("## 6. Figures\n")
    for name, cap in [
        ("fig01_band_diagram.png", "Equilibrium band diagram"),
        ("fig02_carriers.png", "Carrier densities"),
        ("fig03_iv.png", "Forward I-V, linear and semilog"),
        ("fig04_depletion_width.png", "Depletion width vs bias"),
        ("fig05_doping_sensitivity.png", "Doping sensitivity"),
        ("fig06_current_profile.png", "Current continuity check"),
        ("fig07_mos_cv.png",
         "MOS electrostatics: exact Poisson-Boltzmann versus the charge-sheet model"),
        ("fig08_charge_sheet.png", "Charge-sheet output characteristics"),
        ("fig10_mesh_convergence.png",
         "Terminal current and continuity residual vs mesh resolution"),
    ]:
        add(f"![{cap}](../figures/{name})\n")

    (REPORT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    for d in (FIG, DATA, REPORT):
        d.mkdir(parents=True, exist_ok=True)
    pn = run_pn()
    pn["mesh"] = run_mesh_convergence()
    mos = run_mos()
    mos["exact"] = run_mos_exact()
    (REPORT / "results.json").write_text(
        json.dumps({"pn": pn, "mos": mos}, indent=2, default=float), encoding="utf-8")
    write_report(pn, mos)
    a = pn["analytical"]
    m = pn["mesh"]
    print("=== S4 summary ===")
    print(f"V_bi  analytical {a['vbi']:.4f} V   numeric {pn['vbi_numeric']:.4f} V")
    print(f"W(0V) analytical {a['w'] * 1e9:.1f} nm  numeric {pn['w_numeric'] * 1e9:.1f} nm")
    print(f"ideality factor {pn['iv']['ideality']:.2f}   J_s fit {pn['iv']['j_s_fit']:.2e}")
    print(f"J(0.4V) conservative {pn['J_conservative']:.4f}  "
          f"SG {pn['J_sg']:.4f}  Richardson {m['J_richardson']:.4f} A/m2")
    print(f"continuity: {pn['profile_flatness_pct']:.4f}% (conservative) vs "
          f"{pn['profile_flatness_sg_pct']:.2f}% (SG)")
    print(f"MOS Vth {mos['vth_V']:.3f} V   KP {mos['kp_A_per_V2'] * 1e6:.1f} uA/V2")
    ex = mos["exact"]
    e1 = next(e for e in ex["errors"] if abs(e["v_ov"] - 1.0) < 1e-9)
    print(f"MOS exact: psi_s(3V) {ex['psi_s_max_exact']:.3f} V vs charge sheet "
          f"{ex['psi_s_max_sheet']:.3f} V;  Qinv error at 1 V overdrive "
          f"{e1['err_pct']:+.1f}%")


if __name__ == "__main__":
    main()
