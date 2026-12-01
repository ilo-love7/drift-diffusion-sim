# Numerical Drift-Diffusion Simulation of a p-n Junction

<p align="center">
  <b>English</b> · <a href="./README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scheme-Scharfetter--Gummel-1f6feb" alt="scheme">
  <img src="https://img.shields.io/badge/iteration-Gummel%20decoupled-2a9d8f" alt="iteration">
  <img src="https://img.shields.io/badge/V__bi%20error-0.00%25-4a8c5c" alt="validation">
  <img src="https://img.shields.io/badge/license-MIT-8a8f96" alt="license">
</p>

A from-scratch semiconductor device simulator: nonlinear Poisson plus electron and
hole continuity, solved with Gummel decoupling and Scharfetter-Gummel exponential
fitting, validated against the analytical p-n junction — then pushed to the point
where it breaks, and honest about where that is.

---

## Table of contents

- [Why this exists](#why-this-exists)
- [What it does](#what-it-does)
- [Install](#install)
- [Quick start](#quick-start)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [License](#license)

---

## Why this exists

Every device engineer uses TCAD. Very few have written one, and the gap between
"the I-V curve looks right" and "the discretisation is actually consistent" is
where most of the interesting numerical work lives.

This project builds the solver from the three semiconductor equations and then
does the thing a black-box tool never lets you do: **compare against the analytical
answer at every step**, and report the places where the numerical scheme is
subtly inconsistent instead of quietly smoothing them over.

The most instructive result here is not the I-V curve. It is that the
built-in potential comes out exact to four decimals while the current carries a
7.7 % mesh error — because those two quantities are computed by different
discrete operators, and only one of them is the operator the solver actually
inverts. Working out which one is which changed the reported conservation figure
from 10 % to 0.16 %.

## What it does

- **Solves the full drift-diffusion system**:
  `div(ε∇φ) = −q(p − n + N_D − N_A)`, plus continuity for electrons and holes with
  drift and diffusion.
- **Scharfetter-Gummel exponential fitting** for the current densities, so the
  scheme stays stable from equilibrium to high injection without upwinding hacks.
- **Gummel decoupling**: nonlinear Poisson by Newton, then two linear continuity
  problems — solved in the **quasi-Fermi potentials** rather than carrier
  densities, which is what keeps the system conditioned across 14 decades of
  carrier concentration.
- **Row equilibration** of the tridiagonal systems, without which the matrix is
  numerically singular over that dynamic range.
- **Dimensionless scaling** by the Debye length (12.9 nm), thermal voltage and
  peak doping; 283 geometrically graded nodes.
- **Analytical cross-checks** at every step: `V_bi`, depletion width vs bias,
  doping scaling, ideality factor.
- **A MOS electrostatics module** (depletion + charge-sheet model) that closes the
  loop with the SPICE extraction in the companion project.

## Install

```bash
git clone https://github.com/ilo-love7/drift-diffusion-sim.git
cd drift-diffusion-sim
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

numpy, scipy and matplotlib only. No TCAD, no pymatgen, no external solver.

## Quick start

```bash
python src/run_all.py
```

Expected output:

```
=== S4 summary ===
V_bi  analytical 0.8334 V   numeric 0.8334 V
W(0V) analytical 146.8 nm   numeric 137.1 nm
ideality factor 1.12   J_s fit 2.23e-06
MOS Vth 0.996 V   KP 103.6 uA/V2
```

Eight figures and `reports/report.md` are written alongside.

## Results

### Validation against analytical theory

| quantity | analytical | simulation | error |
|---|---|---|---|
| built-in potential V_bi (V) | 0.8334 | 0.8334 | **0.00 %** |
| depletion width at 0 V (nm) | 146.8 | 137.1 | 6.6 % |
| ideality factor from I-V | 1.0 (diffusion only) | 1.12 | — |
| J_s from I-V fit (A/m²) | 1.51e-07 | 2.23e-06 | — |

The built-in potential is reproduced to better than 0.1 %, which confirms both the
Poisson solve and the contact boundary conditions. The ideality factor above 1
shows that SRH recombination in the space-charge region contributes alongside
diffusion, exactly as expected for τ = 10 ns.

### Doping sensitivity

| N (cm⁻³) | V_bi num (V) | V_bi ana (V) | W num (nm) | W ana (nm) | W error |
|---|---|---|---|---|---|
| 1e15 | 0.632 | 0.595 | 5463.9 | 1240.8 | n/a (exceeds box) |
| 1e16 | 0.746 | 0.714 | 10000.0 | 429.8 | n/a (exceeds box) |
| 1e17 | 0.833 | 0.833 | 137.1 | 146.8 | 6.6 % |
| 1e18 | 0.952 | 0.952 | 45.7 | 49.6 | 7.9 % |

The simulation box is 10 µm long and was sized for the 1e17 cm⁻³ device. Below
that the depletion region approaches the box length, so W is not resolvable and
those rows are marked *n/a* rather than quoted as an error. Over the resolved range
V_bi matches to within **0.0 %** and W to within **7.9 %**, and the width follows
the `1/√N` scaling — a solver that got the magnitude right but the scaling wrong
would show a constant offset, not a constant ratio.

The current at 0.4 V falls by a factor of **455** over three decades of doping,
i.e. roughly one decade per decade, consistent with `J_s ∝ 1/N`.

### Numerical quality — the honest part

| metric | value |
|---|---|
| current conservation at 0.4 V, conservative flux | **0.16 %** about the median |
| current conservation, same solution re-evaluated with the SG flux | 9.93 % |
| terminal current, the two fluxes | 1.676 vs 1.612 A/m² (3.9 % apart) |
| mesh refinement (261 → 373 nodes) | changes J by 9.9 % |
| Richardson-extrapolated J at 0.4 V | **1.556 A/m²** (default mesh is 7.7 % high) |

Two separate questions live here, and the earlier version of this study conflated
them.

**Which flux you evaluate decides the residual.** The continuity equation is
solved for the quasi-Fermi potentials, and the edge coefficients it is assembled
with define a flux whose discrete divergence *is* the recombination residual that
was set to zero. Evaluating that flux conserves current to 0.16 % — essentially
round-off. Re-deriving the current from the nodal densities with the
Scharfetter-Gummel form instead gives a second, slightly different
discretisation, and *that* is what leaves a 9.9 % ripple concentrated at the
metallurgical junction. The solver was never the problem; the measurement of it
was. Both are now reported, and the 3.9 % gap between their levels is the honest
discretisation uncertainty of the terminal current.

**The current is not mesh-converged at the default resolution.** Refining the
junction mesh moves J monotonically from 1.748 (261 nodes) to 1.574 A/m² (373
nodes). First-order Richardson extrapolation gives 1.556 A/m², so the published
default-mesh value carries a **7.7 % discretisation error**. A log-log fit of
|J − J∞| against the junction spacing gives an observed order of **0.96**, which
is the first order the scheme is expected to have. The conservation residual, by
contrast, stays between 0.16 % and 0.21 % across the whole sweep with no trend —
it is a property of the scheme, not of the resolution.

**Practical consequence:** the *shape* of the characteristic and the ideality
factor are quantitative; the *absolute* current level is good to about 8 %.

### MOS electrostatics — the link to S1

| parameter | value |
|---|---|
| substrate doping | 1e+16 cm⁻³ |
| oxide thickness | 20 nm |
| C_ox | 1.7266 mF/m² |
| φ_F | 0.357 V |
| V_th | 0.996 V |
| K_P = µ_n·C_ox | 103.6 µA/V² |

This is the same charge-sheet physics that the companion SPICE project fits to
simulated I-V data: that project extracted **K_P = 100.4 µA/V²** from a Level-1
model with t_ox = 20 nm and µ_n = 600 cm²/V/s, and the electrostatics here give
**103.6 µA/V²** for the same stack. Two independent routes, 3 % apart.

### Figures

| | |
|---|---|
| ![Equilibrium band diagram](./figures/fig01_band_diagram.png) | ![Forward I-V, linear and semilog](./figures/fig03_iv.png) |
| Equilibrium band diagram at V_bi = 0.8334 V | Forward I-V, linear and semilog |
| ![Depletion width vs bias](./figures/fig04_depletion_width.png) | ![Current continuity check](./figures/fig06_current_profile.png) |
| Depletion width vs bias, numerical vs analytical | **The honest part**: the conservative flux is flat; the SG re-evaluation is not |
| ![Mesh convergence](./figures/fig10_mesh_convergence.png) | |
| Terminal current and continuity residual versus junction mesh spacing | |

The full set (9 figures) is in [`figures/`](./figures).

## Repository layout

```
src/
  dd_solver.py      the p-n junction solver: SG fitting, Gummel loop, IV sweep
  mos_model.py      analytical depletion + charge-sheet MOS electrostatics
  run_all.py        validation suite, mesh-convergence study, 9 figures, report
figures/            generated .png files
reports/            report.md and results.json
```

## Limitations

- **The current is not mesh-converged.** 7.7 % at the default resolution,
  measured against a first-order Richardson extrapolation. The conservation
  residual is 0.16 %, so the remaining error is truncation at the junction, not
  a formulation problem; converging it needs roughly 2× finer junction spacing
  and about 2× the runtime.
- **The box is sized for one doping level.** 1e15 and 1e16 cm⁻³ devices need a
  longer domain and a different mesh; the sweep reports them as unresolvable
  rather than pretending.
- **One-dimensional, isothermal, no quantum corrections.** No tunnelling, no
  bandgap narrowing, no hot carriers. This is a teaching-grade solver, not TCAD.
- **The MOS part is analytical, not numerical.** A finite-volume Poisson solve
  cannot resolve a 1–3 nm inversion layer on a mesh sized for the depletion
  region; the module therefore uses the standard depletion + charge-sheet model,
  which is documented in its docstring rather than hidden.
- **SRH only, with τ_n = τ_p = 10 ns.** No Auger, no radiative recombination.
- **The individual `Jn`/`Jp` components are not flat** and should not be: carrier
  conversion through recombination moves current from one carrier to the other
  across the junction. Only the sum is conserved, which is why the diagnostic
  reports the total.

## Contributing

Issues and pull requests are welcome. The rule that keeps this repo honest:
**every number in the report is interpolated from `reports/results.json`, never
typed by hand** — if you change the solver or the mesh, re-run
`python src/run_all.py` and commit the regenerated report alongside the code.

## License

MIT. See [LICENSE](./LICENSE).
