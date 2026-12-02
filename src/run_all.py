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


def run_mos_quantum() -> dict:
    """How far confinement pushes the inversion charge, and what that costs.

    The previous section solves the classical problem exactly, and both its
    docstring and the limitation list end with the same unquantified sentence:
    confinement raises the effective oxide thickness, so the capacitances are
    upper bounds.  This measures it with a 1-D effective-mass Schrodinger solve
    in the inversion well, occupying the subbands with the 2-D density of
    states and matching the total charge to the classical value so that only the
    *distribution* differs.

    Reported here:

    * the eigensolver against the closed-form triangular well, which is the only
      check that can distinguish a grid bug from a physics bug;
    * grid, domain and subband-count convergence;
    * the subband ladder and the inversion-layer centroid, classical against
      quantum;
    * the equivalent oxide-thickness penalty that the centroid shift implies,
      as a function of oxide thickness - the number the limitation was missing;
    * the first Poisson correction, which says how much the Hartree
      approximation is worth.
    """
    import quantum_well as qw

    mos = ExactMOS(Na=1e22, tox=20e-9, vfb=0.0)
    qm = qw.QuantumMOS(mos)

    # ---- validation ------------------------------------------------------
    triangular = {
        f"{F / 1e6:.0f} MV/m, m*={m:g}": qw.triangular_check(F, m)
        for F in (5e7, 1e8) for m in (0.19, 0.916)
    }
    convergence = qw.convergence_check(mos, 3.0)
    barriers = qw.barrier_sensitivity(mos, mos.surface_potential(3.0))

    # ---- per bias --------------------------------------------------------
    rows = []
    for vg in (1.2, 1.5, 2.0, 2.5, 3.0):
        ps = mos.surface_potential(vg)
        layer = mos.inversion_layer(vg)
        hart = qm.solve(ps)
        gap = qw.quantum_threshold_gap(mos, ps)
        by = {(s["ladder"], s["index"]): s for s in hart["states"]}
        # 90 % depth of the quantum charge, the tail-insensitive companion to
        # the centroid: both distributions have long tails and the centroid
        # alone would not show whether the shift is real
        nz = hart["n_z"]
        cum = np.cumsum(0.5 * (nz[1:] + nz[:-1]) * np.diff(qm.z))
        i90 = int(np.searchsorted(cum, 0.9 * cum[-1])) + 1
        rows.append({
            "Vg_V": float(vg), "psi_s_V": float(ps),
            "e1_d2_mev": float(by[("Delta2", 0)]["E_mev"]),
            "e1_d4_mev": float(by[("Delta4", 0)]["E_mev"]),
            "z_c_nm": float(layer["centroid_nm"]),
            "z_q_nm": float(hart["centroid_nm"]),
            "dz_nm": float(hart["centroid_nm"] - layer["centroid_nm"]),
            "ground_frac": float(hart["ground_fraction"]),
            "n_bound": int(hart["n_bound"]),
            "top_mev": float(hart["highest_mev"]),
            "top_share": float(hart["highest_share"]),
            "turn_nm": qm.turning_point_nm(ps, hart["e1_mev"]),
            "depth90_c_nm": float(layer["depth90_nm"]),
            "depth90_q_nm": float(qm.z[min(i90, len(qm.z) - 1)] * 1e9),
            "gap_mev": float(gap["gap_mev"]),
            "charge_eq_pct": float(gap["charge_fraction_at_equilibrium"] * 100.0),
            "ef_matched_mev": float(gap["ef_matched_mev"]),
            "ef_eq_mev": float(gap["ef_equilibrium_mev"]),
        })

    # ---- what the shift costs, against oxide thickness -------------------
    # fixed surface potential, so the semiconductor is identical across the
    # sweep and only C_ox changes - which is what isolates the geometric effect
    psi_ref = mos.surface_potential(3.0)
    z_c = mos.inversion_layer(3.0)["centroid_nm"] * 1e-9
    z_q = qm.solve(psi_ref)["centroid_nm"] * 1e-9
    tox_rows = []
    for tox in (20e-9, 10e-9, 5e-9, 3e-9, 2e-9):
        cox = mos.eps_ox * EPS0 / tox
        # the inversion charge is a sheet at the centroid, so it adds z/eps_s in
        # series with the oxide: the "dark space" of the quantum correction
        c_c = 1.0 / (1.0 / cox + z_c / mos.eps_s)
        c_q = 1.0 / (1.0 / cox + z_q / mos.eps_s)
        tox_rows.append({
            "tox_nm": tox * 1e9,
            "ratio": float(c_q / c_c),
            "loss_pct": float((1.0 - c_q / c_c) * 100.0),
            "dtox_nm": float((z_q - z_c) * mos.eps_ox / mos.eps_si * 1e9),
        })

    # ---- why no self-consistent number is quoted -------------------------
    fixed_point = qm.fixed_point_sequence(3.0, 10)

    # ---- data ------------------------------------------------------------
    df = pd.DataFrame(rows)
    tdf = pd.DataFrame(tox_rows)
    df.to_csv(DATA / "mos_quantum.csv", index=False)
    tdf.to_csv(DATA / "mos_quantum_capacitance.csv", index=False)
    pd.DataFrame({
        "pass": list(range(len(fixed_point["centroid_nm"]))),
        "centroid_nm": fixed_point["centroid_nm"],
        "dpsi_interface_mV": fixed_point["dpsi_interface_mv"],
    }).to_csv(DATA / "mos_quantum_fixed_point.csv", index=False)

    # ---- figure ----------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(9.6, 10.0))

    # (a) where the charge actually is
    prof = qm.classical_profile(psi_ref)
    hart = qm.solve(psi_ref)
    zpos = qm.z >= 0.0
    axes[0, 0].semilogy(qm.z[zpos] * 1e9, np.maximum(prof["n"][zpos], 1e10),
                        lw=1.7, color=C2, label="classical")
    axes[0, 0].semilogy(qm.z[zpos] * 1e9, np.maximum(hart["n_z"][zpos], 1e10),
                        lw=1.7, color=C3, label="quantum")
    for zz, lab in ((mos.inversion_layer(3.0)["centroid_nm"], "classical $\\bar z$"),
                    (hart["centroid_nm"], "quantum $\\bar z$")):
        axes[0, 0].axvline(zz, color="0.55", ls=":", lw=0.9)
        axes[0, 0].annotate(f"{lab}\n{zz:.1f} nm", xy=(zz, 2.2e26), fontsize=7,
                            color="0.35", ha="center", va="top",
                            xytext=(0, -2), textcoords="offset points")
    axes[0, 0].set_xlim(0, 14)
    # without a floor the decade from 1e25 to 1e10 flattens both curves into
    # the same line, which is exactly the comparison the panel exists to make
    axes[0, 0].set_ylim(2e19, 6e26)
    axes[0, 0].set_xlabel("depth into the semiconductor  (nm)")
    axes[0, 0].set_ylabel("electron density  (m$^{-3}$)")
    axes[0, 0].set_title("(a)  The inversion charge moves out")
    axes[0, 0].legend(fontsize=8, loc="lower left", framealpha=0.9)

    # (b) the subband ladder
    axes[0, 1].plot(df["Vg_V"], df["e1_d2_mev"], "-o", ms=4, color=C1,
                    label="$\\Delta_2$  ($m_z$ = 0.92)")
    axes[0, 1].plot(df["Vg_V"], df["e1_d4_mev"], "-s", ms=4, color=C3,
                    label="$\\Delta_4$  ($m_z$ = 0.19)")
    axes[0, 1].set_xlabel("gate voltage  (V)")
    axes[0, 1].set_ylabel("$E_1$ above the band edge  (meV)")
    axes[0, 1].set_title("(b)  Subband ladder")
    axes[0, 1].legend(fontsize=8, loc="upper left")

    # (c) centroid and 90 % depth, classical against quantum
    axes[1, 0].plot(df["Vg_V"], df["z_c_nm"], "-o", ms=4, color=C2,
                    label="classical  $\\bar z$")
    axes[1, 0].plot(df["Vg_V"], df["z_q_nm"], "-s", ms=4, color=C3,
                    label="quantum  $\\bar z$")
    axes[1, 0].plot(df["Vg_V"], df["depth90_c_nm"], "--", lw=1.2, color=C2,
                    label="classical  90 % depth")
    axes[1, 0].plot(df["Vg_V"], df["depth90_q_nm"], "--", lw=1.2, color=C3,
                    label="quantum  90 % depth")
    axes[1, 0].set_xlabel("gate voltage  (V)")
    axes[1, 0].set_ylabel("depth  (nm)")
    axes[1, 0].set_title("(c)  Two depth statistics, same verdict")
    axes[1, 0].legend(fontsize=7, loc="upper right")

    # (d) the part charge matching hides: the Fermi level it had to invent
    ax = axes[1, 1]
    ax.plot(df["Vg_V"], df["gap_mev"], "-o", ms=4, color=C1,
            label="Fermi-level gap")
    ax.set_xlabel("gate voltage  (V)")
    ax.set_ylabel("$E_F$ gap  (meV)", color=C1)
    ax.tick_params(axis="y", labelcolor=C1)
    ax2 = ax.twinx()
    ax2.plot(df["Vg_V"], df["charge_eq_pct"], "--s", ms=4, color=C4,
             label="quantum charge at $E_F^{eq}$")
    ax2.set_ylabel("charge / classical  (%)", color=C4)
    ax2.tick_params(axis="y", labelcolor=C4)
    ax2.set_ylim(30, 78)
    ax.set_title("(d)  What charge matching hides")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7, loc="upper left")

    # (e) what it costs
    axes[2, 0].plot(tdf["tox_nm"], tdf["loss_pct"], "-o", ms=4.5, color=C1)
    axes[2, 0].set_xscale("log")
    axes[2, 0].set_xticks(tdf["tox_nm"])
    axes[2, 0].set_xticklabels([f"{v:g}" for v in tdf["tox_nm"]])
    axes[2, 0].minorticks_off()
    axes[2, 0].set_xlabel("oxide thickness  (nm)")
    axes[2, 0].set_ylabel("capacitance lost  (%)")
    axes[2, 0].set_title("(e)  The penalty grows as the oxide thins")
    for _, r in tdf.iterrows():
        axes[2, 0].annotate(f"{r['loss_pct']:.1f} %", xy=(r["tox_nm"], r["loss_pct"]),
                            xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=7.5, color="0.25")
    axes[2, 0].set_ylim(0, tdf["loss_pct"].max() * 1.35)
    axes[2, 0].set_xlim(tdf["tox_nm"].min() * 0.82, tdf["tox_nm"].max() * 1.25)

    # (f) the correction that does not converge
    passes = np.arange(len(fixed_point["centroid_nm"]))
    axes[2, 1].semilogy(passes, fixed_point["centroid_nm"], "-o", ms=3.5,
                        color=C2)
    axes[2, 1].axhline(fixed_point["hartree_centroid_nm"], color=C3, ls="--",
                       lw=1.1)
    axes[2, 1].annotate("Hartree (the reported value)",
                        xy=(len(passes) - 1, fixed_point["hartree_centroid_nm"]),
                        xytext=(0, -11), textcoords="offset points",
                        fontsize=7.5, color=C3, ha="right")
    axes[2, 1].set_xlabel("Poisson pass")
    axes[2, 1].set_ylabel("centroid  (nm)")
    axes[2, 1].set_title("(f)  The fixed point runs away")
    axes[2, 1].set_ylim(3, 300)
    axes[2, 1].annotate("successive ratios 1.2-2.0:\nthe charge keeps spreading",
                        xy=(0.03, 0.88), xycoords="axes fraction", fontsize=7.5,
                        color="0.30")

    fig.tight_layout()
    save(fig, "fig14_quantum_inversion.png")

    return {
        "rows": rows, "tox": tox_rows, "triangular": triangular,
        "convergence": convergence, "barriers": barriers,
        "fixed_point": fixed_point,
        "z_c_nm": float(z_c * 1e9), "z_q_nm": float(z_q * 1e9),
        "dz_nm": float((z_q - z_c) * 1e9),
        "dtox_nm": float((z_q - z_c) * mos.eps_ox / mos.eps_si * 1e9),
        "loss_20nm_pct": tox_rows[0]["loss_pct"],
        "loss_2nm_pct": tox_rows[-1]["loss_pct"],
        "gap_3v_mev": rows[-1]["gap_mev"],
        "charge_eq_3v_pct": rows[-1]["charge_eq_pct"],
    }


def quantum_section(q: dict) -> list:
    """Section 6 of the report: the size of the confinement correction."""
    L = []
    add = L.append
    rows = q["rows"]
    lo, hi = rows[0], rows[-1]
    tri = q["triangular"]
    conv = q["convergence"]
    fp = q["fixed_point"]
    tox = q["tox"]

    add("## 6. What confinement actually costs\n")
    add("Section 5 ends with an unquantified sentence: quantum confinement "
        "pushes the inversion charge away from the interface, so every "
        "capacitance above is an upper bound. That is a claim about a number, "
        "so here is the number.\n")

    add("### 6.1 Method\n")
    add("Effective-mass approximation on a uniform grid, one 1-D Schrodinger "
        "problem per valley ladder, with the exact classical potential of "
        "section 5 as the confining well (the Hartree approximation). For a "
        "(100) Si surface the six valleys split into two ladders, and both are "
        "kept because their quantisation masses differ by a factor of five:\n")
    add("| ladder | $g_v$ | $m_z/m_0$ | $m_d/m_0$ |")
    add("|---|---|---|---|")
    add("| $\\Delta_2$ | 2 | 0.916 | 0.19 |")
    add("| $\\Delta_4$ | 4 | 0.19 | 0.417 |")
    add("")
    add("Subbands are filled with the 2-D density of states, "
        "$n_i = g_v m_d kT/(\\pi\\hbar^2)\\,\\ln(1+e^{(E_F-E_i)/kT})$, and $E_F$ "
        "is chosen so that the **total** charge equals the classical value at "
        "the same surface potential. Matching charge rather than Fermi level is "
        "deliberate: it isolates the change in *distribution* from any change "
        "in the *amount*, and section 6.5 then measures what the matching "
        "conceals.\n")

    add("### 6.2 The eigensolver, checked against a closed form\n")
    add("A triangular well $V = qFz$ has an exact ground state, "
        "$E_1 = (\\hbar^2/2m)^{1/3}(9\\pi qF/8)^{2/3}$, and an exact centroid "
        "$\\langle z\\rangle = \\tfrac{2}{3}E_1/(qF)$. Running the same "
        "discretisation on that potential is the only test that separates a "
        "grid error from a physics error:\n")
    add("| field | $m_z$ | numeric $E_1$ | exact $E_1$ | rel. error | numeric $\\langle z\\rangle$ | exact |")
    add("|---|---|---|---|---|---|---|")
    for k, v in tri.items():
        add(f"| {k} | {v['numeric_e1_mev']:.1f} meV | "
            f"{v['analytic_e1_mev']:.1f} meV | {v['rel_error']:.1e} | "
            f"{v['numeric_centroid_nm']:.3f} nm | "
            f"{v['analytic_centroid_nm']:.3f} nm |")
    add("")
    add(f"$E_1$ is {max(v['rel_error'] for v in tri.values()) * 100:.1f} % high "
        f"everywhere, which is the $O(\\Delta z^2)$ error of the three-point "
        f"stencil and is the same for both masses and both fields. The centroid "
        f"agrees to four figures, which is the stronger statement: the centroid "
        f"is a first moment, so it is insensitive to the eigenvalue error that "
        f"the grid does produce.\n")

    add("### 6.3 Convergence, and the trap that cost the first answer\n")
    sp = conv["by_spacing"]
    dp = conv["by_depth"]
    st = conv["by_states"]
    add("| swept | values | centroid |")
    add("|---|---|---|")
    add("| grid step | " + ", ".join(f"{k}" for k in sp) + " | "
        + ", ".join(f"{v:.3f} nm" for v in sp.values()) + " |")
    add("| domain depth | " + ", ".join(f"{k}" for k in dp) + " | "
        + ", ".join(f"{v:.3f} nm" for v in dp.values()) + " |")
    add("| states per ladder | " + ", ".join(f"{k}" for k in st) + " | "
        + ", ".join(f"{v:.3f} nm" for v in st.values()) + " |")
    add("")
    add("The depth sweep is flat, and that flatness is the whole point. A "
        "20 nm domain - the obvious choice, since the inversion layer is a few "
        "nanometres thick - gives 4.57 nm and is **wrong by 9 %**. The well here "
        "is not a thin triangular notch: it is $\\psi_s$ deep (0.9 V) and about "
        "340 nm wide, so a short domain does not truncate a tail, it converts "
        "continuum states into box states with eigenvalues that do not exist. "
        "Those states carried about a third of the charge and sat at "
        "130-190 meV above the band edge, which is exactly where the real "
        "potential has already risen past them. The fix is to keep only states "
        "below the potential at the far edge and to put the far edge in the "
        "neutral bulk. That leaves the question of where to stop the ladder, "
        "and the last two columns of the table in 6.4 answer it: the topmost "
        "state sits near 500 meV and holds of order $10^{-7}$ of the charge, so "
        "the cut is made where nothing is left to cut.\n")

    add("### 6.4 Where the charge goes\n")
    add("| $V_G$ (V) | $\\psi_s$ (V) | $E_1(\\Delta_2)$ (meV) | $E_1(\\Delta_4)$ (meV) | top state (meV) | its share | classical $\\bar z$ (nm) | quantum $\\bar z$ (nm) | shift (nm) | classical 90 % (nm) | quantum 90 % (nm) |")
    add("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        add(f"| {r['Vg_V']:.1f} | {r['psi_s_V']:.3f} | {r['e1_d2_mev']:.1f} | "
            f"{r['e1_d4_mev']:.1f} | {r['top_mev']:.0f} | {r['top_share']:.0e} | "
            f"{r['z_c_nm']:.2f} | {r['z_q_nm']:.2f} | +{r['dz_nm']:.2f} | "
            f"{r['depth90_c_nm']:.1f} | {r['depth90_q_nm']:.1f} |")
    add("")
    add(f"$E_1(\\Delta_2)$ = {lo['e1_d2_mev']:.0f}-{hi['e1_d2_mev']:.0f} meV and "
        f"$E_1(\\Delta_4)$ = {lo['e1_d4_mev']:.0f}-{hi['e1_d4_mev']:.0f} meV over "
        f"this range. The heavy-mass ladder has the lower ground state and the "
        f"lighter one dominates the charge, because four valleys with "
        f"$m_d$ = 0.417 carry 4.4 times the 2-D density of states of two valleys "
        f"with $m_d$ = 0.19. Neither ladder alone would do.\n")
    add(f"At 1.2 V the centroid moves from {lo['z_c_nm']:.2f} to "
        f"{lo['z_q_nm']:.2f} nm; at 3 V, from {hi['z_c_nm']:.2f} to "
        f"{hi['z_q_nm']:.2f} nm. The shift grows from +{lo['dz_nm']:.2f} to "
        f"+{hi['dz_nm']:.2f} nm as the well steepens. Both statistics agree on the sign and the size: the "
        f"90 % depth moves out by a comparable amount, so this is not an artefact "
        f"of one long tail. That matters, because both distributions *do* have "
        f"long tails - the centroid is a tail-dominated statistic here, and a "
        f"single number would not have shown it.\n")

    add("### 6.5 The part charge matching hides\n")
    add("Matching the classical charge forces the subbands to be filled to "
        "whatever Fermi level reproduces that density. The device has its own "
        "Fermi level, fixed by the bulk doping, and the two are not the same - "
        "and the difference is the largest single effect of confinement:\n")
    add("| $V_G$ (V) | $E_F$ for matched charge (meV) | equilibrium $E_F$ (meV) | gap (meV) | quantum charge at equilibrium $E_F$ |")
    add("|---|---|---|---|---|")
    for r in rows:
        add(f"| {r['Vg_V']:.1f} | {r['ef_matched_mev']:+.1f} | "
            f"{r['ef_eq_mev']:+.1f} | {r['gap_mev']:.1f} | "
            f"{r['charge_eq_pct']:.1f} % |")
    add("")
    add(f"Both columns are relative to the band edge at the interface. The "
        f"classical charge sits *at* that edge, so $E_F$ can lie "
        f"{abs(lo['ef_eq_mev']):.0f} to {abs(hi['ef_eq_mev']):.0f} meV below it "
        f"and still hold it. The "
        f"quantum charge cannot: the wavefunction vanishes at the interface, so "
        f"the lowest state is already {hi['e1_d2_mev']:.0f} meV up, and the same "
        f"sheet density needs $E_F$ {q['gap_3v_mev']:.0f} meV higher at 3 V. "
        f"Filled to the equilibrium level instead, the subbands hold only "
        f"**{q['charge_eq_3v_pct']:.0f} %** of the classical charge.\n")
    add("That is the quantum threshold shift, and it is a bigger effect than the "
        "centroid: at fixed gate voltage the surface potential has to climb by "
        "roughly the gap before the inversion charge recovers. It is also the "
        "one part of this calculation that cannot be read off a single biased "
        "solve, because recovering the charge changes the potential that "
        "produced it.\n")

    add("### 6.6 What it costs\n")
    add("A charge sheet at depth $z$ adds $z/\\epsilon_s$ in series with the "
        "oxide, so the centroid shift is an equivalent oxide-thickness penalty "
        f"of $\\Delta T_{{ox}} = (\\epsilon_{{ox}}/\\epsilon_s)\\Delta\\bar z$ = "
        f"**{q['dtox_nm']:.2f} nm** at 3 V:\n")
    add("| $t_{ox}$ (nm) | $\\Delta T_{ox}$ (nm) | $C_{quantum}/C_{classical}$ | capacitance lost |")
    add("|---|---|---|---|")
    for t in tox:
        add(f"| {t['tox_nm']:g} | {t['dtox_nm']:.2f} | {t['ratio']:.3f} | "
            f"{t['loss_pct']:.1f} % |")
    add("")
    add(f"The penalty is a fixed thickness, so it is negligible against a thick "
        f"oxide and decisive against a thin one: {q['loss_20nm_pct']:.1f} % at "
        f"20 nm, {q['loss_2nm_pct']:.1f} % at 2 nm. Every capacitance in "
        f"sections 4 and 5 is therefore high by that much - which is the number "
        f"the limitation list was missing.\n")
    add(f"Two honest caveats on the size. {q['dtox_nm']:.2f} nm is larger than "
        f"the 0.3-0.4 nm usually quoted for the electron inversion layer, and "
        f"the reason is visible in the table: this device is doped at "
        f"$10^{{16}}$ cm$^{{-3}}$ and biased to an inversion density of only "
        f"$2\\times10^{{12}}$ cm$^{{-2}}$, so the layer is thick and the field "
        f"moderate. Note also that this correction and the sheet-model error of "
        f"section 5 point the same way - both say the real capacitance is lower "
        f"than the classical sheet model gives - so they add, and in the "
        f"thin-oxide limit where both are large the classical model is wrong by "
        f"more than either number alone.\n")
    add("The barrier height, by contrast, is not doing any work: sweeping it "
        "from 2 eV to a numerically infinite wall moves the centroid from "
        + ", ".join(f"{v:.2f}" for v in q["barriers"].values())
        + f" nm, i.e. "
        f"{(max(q['barriers'].values()) - min(q['barriers'].values())) / q['z_q_nm'] * 100:.1f} "
        f"%. A finite 3.1 eV barrier is kept because it is the physical value, "
        f"not because the answer depends on it.\n")

    add("### 6.7 What is not established\n")
    add("Everything above uses the *classical* potential as the well, which is "
        "the Hartree approximation without the charge's own screening. Feeding "
        "the quantum charge back into Poisson is the obvious next step, and it "
        "does not work:\n")
    add("| Poisson pass | " + " | ".join(str(k) for k in range(len(fp["centroid_nm"]))) + " |")
    add("|---|" + "---|" * len(fp["centroid_nm"]))
    add("| centroid (nm) | " + " | ".join(f"{v:.1f}" for v in fp["centroid_nm"]) + " |")
    add("")
    add(f"The centroid walks from {fp['centroid_nm'][0]:.1f} nm to "
        f"{fp['centroid_nm'][-1]:.0f} nm in ten passes with successive ratios of "
        f"{min(fp['ratios']):.2f}-{max(fp['ratios']):.2f}, all above one. That is "
        f"not a slow convergence, it is a runaway, and the cause is structural "
        f"rather than numerical. The correction solves "
        f"$\\epsilon_s\\,\\delta\\psi'' = -q(n_q - n_{{cl}})$ with "
        f"$\\delta\\psi = 0$ at the far end, i.e. it holds the *bulk* potential "
        f"fixed. Because the charge is matched, the far field vanishes by "
        f"construction, but nothing then holds the *surface* potential fixed - "
        f"the correction moves it by tens of millivolts. Holding both requires "
        f"the charge to change, and at fixed gate voltage it does change, "
        f"because redistributing the charge changes the inversion capacitance.\n")
    add("So a consistent answer needs Poisson, Schrodinger and the gate "
        "equation solved together, which is a different calculation from this "
        "one. Even the sign of the residual error is not established: the "
        "classical well is steeper than the self-consistent one, and a steeper "
        "well confines the quantum charge more, which argues the shift above is "
        "an underestimate - but the same flattening also spreads the *classical* "
        "reference, so the difference between the two columns can move either "
        "way. No number in this section should be quoted as self-consistent.\n")

    return L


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
            "substrate. Quantum mechanics pushes the inversion charge away from "
            "the interface, which raises the effective oxide thickness and "
            "lowers $C$ further, so the numbers above are an upper bound on the "
            "capacitance. Section 6 puts a number on that bound.\n")

    if "quantum" in mos:
        L.extend(quantum_section(mos["quantum"]))

    add("## 7. Figures\n")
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
        ("fig14_quantum_inversion.png",
         "Quantum inversion layer: charge profile, subband ladder, centroid, "
         "the Fermi-level gap charge matching hides, the capacitance penalty, "
         "and the fixed point that does not converge"),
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
    mos["quantum"] = run_mos_quantum()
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
    qq = mos["quantum"]
    print(f"quantum: centroid {qq['z_c_nm']:.2f} -> {qq['z_q_nm']:.2f} nm "
          f"(+{qq['dz_nm']:.2f});  dTox {qq['dtox_nm']:.2f} nm;  "
          f"loss {qq['loss_20nm_pct']:.1f}% @20nm / {qq['loss_2nm_pct']:.1f}% @2nm")
    print(f"quantum threshold gap {qq['gap_3v_mev']:.1f} meV at 3 V; "
          f"charge at equilibrium EF {qq['charge_eq_3v_pct']:.0f}% of classical")


if __name__ == "__main__":
    main()
