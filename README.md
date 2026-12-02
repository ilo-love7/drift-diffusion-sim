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
built-in potential comes out exact to four decimals while the current depends on
which discrete operator you evaluate it with — because those two quantities are
computed by different operators, and only one of them is the operator the solver
actually inverts. Working out which one is which changed the reported conservation
figure from 10 % to 0.16 %, and then made the mesh question cheap enough to just
answer: the default resolution is now converged to 0.13 %.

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
  peak doping; 461 geometrically graded nodes, finest at the junction.
- **Analytical cross-checks** at every step: `V_bi`, depletion width vs bias,
  doping scaling, ideality factor.
- **A MOS electrostatics module in two versions**: the standard depletion +
  charge-sheet model that closes the loop with the SPICE extraction in the
  companion project, and the **exact** 1-D Poisson-Boltzmann solution obtained
  from its first integral — a scalar root find plus a quadrature, no mesh and no
  Newton iteration. The second is used to price the first.
- **A 1-D Schrödinger solve in the inversion well**, on both (100) Si valley
  ladders, with the exact classical potential as the confining well. It exists to
  put a number on the repository's own caveat — that the classical capacitances
  are upper bounds — and it reports what that number is, plus the two things the
  cheap calculation cannot see: the quantum threshold shift and the fact that
  closing the Poisson loop does not converge.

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
W(0V) analytical 146.8 nm   numeric 142.2 nm
ideality factor 1.05   J_s fit 6.67e-07
MOS Vth 0.996 V   KP 103.6 uA/V2
MOS exact: psi_s(3V) 0.903 V vs charge sheet 2.475 V;  Qinv error at 1 V overdrive +20.7%
quantum: centroid 2.43 -> 5.00 nm (+2.56);  dTox 0.85 nm;  loss 3.9% @20nm / 23.3% @2nm
quantum threshold gap 24.0 meV at 3 V; charge at equilibrium EF 40% of classical
```

Ten figures and `reports/report.md` are written alongside.

## Results

### Validation against analytical theory

| quantity | analytical | simulation | error |
|---|---|---|---|
| built-in potential V_bi (V) | 0.8334 | 0.8334 | **0.00 %** |
| depletion width at 0 V (nm) | 146.8 | 142.2 | 3.2 % |
| ideality factor from I-V | 1.0 (diffusion only) | 1.05 | — |
| J_s from I-V fit (A/m²) | 1.51e-07 | 6.67e-07 | — |

The built-in potential is reproduced to better than 0.1 %, which confirms both the
Poisson solve and the contact boundary conditions. The ideality factor above 1
shows that SRH recombination in the space-charge region contributes alongside
diffusion, exactly as expected for τ = 10 ns.

The depletion width is the **charge-equivalent** one, W = Q_sc/(qN) — the quantity
the abrupt-junction formula actually defines. An earlier version of this README
measured it as the full width at half maximum of the charge profile and reported
6.6 %. That definition keys off the peak charge, and a boundary layer at the second
node from a contact inflates the peak at some meshes, which is how two of the four
doping levels below ended up reporting the whole simulation box. The integral
cannot be corrupted by one node, and it is stable to 1 % across a 100× mesh range
(140.9 → 142.2 nm from h_min = 0.05 to 0.001).

### Doping sensitivity

| N (cm⁻³) | V_bi num (V) | V_bi ana (V) | W num (nm) | W ana (nm) | W error |
|---|---|---|---|---|---|
| 1e15 | 0.595 | 0.595 | 1185.5 | 1240.8 | 4.5 % |
| 1e16 | 0.714 | 0.714 | 413.9 | 429.8 | 3.7 % |
| 1e17 | 0.833 | 0.833 | 142.2 | 146.8 | 3.2 % |
| 1e18 | 0.952 | 0.952 | 48.3 | 49.6 | 2.8 % |

The simulation box is 10 µm long and was sized for the 1e17 cm⁻³ device; the
widest case (1e15 cm⁻³, 1186 nm) still fits inside it with room to spare, so every
row is a measurement rather than a resolution limit. V_bi matches to within
**0.0 %** and W to within **4.5 %**, and the width follows the `1/√N` scaling — a
solver that got the magnitude right but the scaling wrong would show a constant
offset, not a constant ratio.

The current at 0.4 V falls by a factor of **455** over three decades of doping,
i.e. roughly one decade per decade, consistent with `J_s ∝ 1/N`.

### Numerical quality — the honest part

| metric | value |
|---|---|
| current conservation at 0.4 V, conservative flux | **0.16 %** about the median |
| current conservation, same solution re-evaluated with the SG flux | 5.5 % |
| terminal current, the two fluxes | 1.560 vs 1.527 A/m² (2.1 % apart) |
| mesh refinement (261 → 493 nodes) | changes J by 12.1 % |
| Richardson-extrapolated J at 0.4 V | **1.5578 A/m²** (default mesh is 0.13 % high) |
| observed order of convergence | 1.04 |

Two separate questions live here, and the earlier version of this study conflated
them.

**Which flux you evaluate decides the residual.** The continuity equation is
solved for the quasi-Fermi potentials, and the edge coefficients it is assembled
with define a flux whose discrete divergence *is* the recombination residual that
was set to zero. Evaluating that flux conserves current to 0.16 % — essentially
round-off. Re-deriving the current from the nodal densities with the
Scharfetter-Gummel form instead gives a second, slightly different
discretisation, and *that* is what leaves a 5.5 % ripple concentrated at the
metallurgical junction. The solver was never the problem; the measurement of it
was. Both are now reported, and the 2.1 % gap between their levels is the honest
discretisation uncertainty of the terminal current.

**The mesh was the other half of that story, and it turned out to be cheap.**
Refining the junction mesh moves J monotonically from 1.748 (261 nodes) to 1.559
A/m² (493 nodes). First-order Richardson extrapolation gives 1.5578 A/m², so the
default mesh now carries a **0.13 %** discretisation error, down from 7.6 % at
h_min = 0.05. A log-log fit of |J − J∞| against the junction spacing gives an
observed order of **1.04**, which is the first order the scheme is expected to
have. The earlier version of this README claimed converging it would need "about
2× the runtime"; measured, the extra 178 nodes cost well under a second per bias
point, because the mesh is graded — so there was no trade-off to make. The
conservation residual, by contrast, stays between 0.12 % and 0.21 % across the
whole sweep with no trend — it is a property of the scheme, not of the
resolution.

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

### What the charge-sheet approximation costs

The MOS model is the standard one, and it makes two approximations that are
usually stated and rarely measured: the surface potential comes from the
**depletion** equation, so inversion charge never enters Poisson's equation; and
that charge is then added as a **sheet**, `Q_inv = -C_ox (V_G - V_th)`.

Neither has to be taken on faith. In one dimension the Poisson-Boltzmann equation
has a first integral, `E² = 2qF(ψ)/ε_s` with
`F(ψ) = n_b V_T(e^{ψ/V_T} − 1) + N_A V_T(e^{−ψ/V_T} − 1) + N_A ψ`; Gauss's law at
the interface turns the gate voltage into a **scalar** root find, and everything
else is a quadrature over ψ. No mesh, no Newton iteration.

That is not a rhetorical point. Solving the same equation with
`scipy.integrate.solve_bvp` converges at `V_G = 1 V` and **diverges** above
`V_G ≈ 1.2 V`, because the carrier density spans twenty decades across two
nanometres — which is exactly why the closed form is worth having.

| V_G − V_th | ψ_s exact | ψ_s sheet | −Q_inv exact | −Q_inv sheet | error |
|---|---|---|---|---|---|
| 0.05 V | 0.7462 V | 0.7562 V | 0.0298 | 0.0863 | **+190 %** |
| 0.20 V | 0.7978 V | 0.8828 V | 0.1848 | 0.3453 | +87 % |
| 1.00 V | 0.8697 V | 1.5773 V | 1.4305 | 1.7266 | +21 % |
| 2.00 V | 0.9032 V | 2.4717 V | 3.0972 | 3.4531 | +11.5 % |

*(−Q_inv in mC/m².)*

**The surface potential is not merely inaccurate, it is unphysical.** At
`V_G = 3 V` the charge-sheet model reports 2.48 V against a true 0.90 V. Nothing
pins it, because the model has no inversion charge in Poisson's equation to
absorb the extra gate voltage.

**The inversion charge is better behaved, and its error has a shape.** It is
+190 % at 0.05 V of overdrive and +11.5 % at 2 V: the charge rises exponentially
with ψ_s while the model extrapolates it linearly from V_th. Note what the first
row is really saying — the two surface potentials differ by 10 mV, one part in
seventy, and the charges differ by a factor of 2.9. "The surface potential looks
about right" is not a defence when the quantity anyone uses is exponential in it.

**The error grows as the oxide thins**: +20.7 % at 20 nm and +34.9 % at 2 nm, at
1 V of overdrive. A thinner oxide has a larger C_ox, so the same overdrive pushes
ψ_s further above 2φ_F — the term the sheet model throws away.

At flat band the depletion approximation fails in the other direction: its
semiconductor capacitance diverges, so the model falls back to `C = C_ox` exactly
where the exact answer is `ε_s/L_D` in series with C_ox — 0.59 C_ox against the
model's 1.00 (L_D = 41 nm).

**How thick is the inversion layer?** The exact profile gives a charge centroid of
2.0–5.0 nm over the overdrive range, with 90 % of the charge inside 5–12 nm. The
docstring's "1–3 nm" is right for the centroid at strong inversion and optimistic
at moderate inversion; a numerical solver would need roughly 0.2 nm near the
interface to put ten points across that centroid.

**Four checks, because a closed form nobody checks is just a more confident
assertion:**

1. Gauss's law versus the two quadratures that split the charge:
   `|Q_sc − (Q_inv + Q_fix)|/|Q_sc| ≤ 6.5e-08`.
2. Below threshold the exact solution approaches the depletion one — 9.1 % apart
   at `V_G = 0.2 V`, 0.88 % at 0.8 V. It is not supposed to agree at 0.2 V: there
   the exact solution is in the Debye regime, where the depletion approximation
   does not apply at all.
3. In deep inversion `C/C_ox → 1`; it reaches 0.975 at 3 V, still climbing.
4. The fixed charge sits just under the depletion approximation, because
   `p = N_A e^{−ψ/V_T} < N_A` removes part of it — 0.87–0.98 of `q N_A W`.

### What confinement actually costs

The subsection above ends with a caveat it cannot price: the classical model has
no quantum confinement, so every capacitance it produces is an upper bound. This
prices it.

A 1-D effective-mass Schrödinger problem is solved in the inversion well, once
per valley ladder — (100) Si splits the six valleys into Δ₂ (2 valleys,
`m_z = 0.916`) and Δ₄ (4 valleys, `m_z = 0.19`), and both are kept because the
quantisation masses differ fivefold. Subbands are filled with the 2-D density of
states and the total charge is matched to the classical value at the same
surface potential, so only the *distribution* differs.

**The solver is checked against a closed form first.** A triangular well has an
exact `E₁` and an exact `⟨z⟩`; the same discretisation reproduces `E₁` to 0.8 %
(the O(Δz²) stencil error, identical at both masses and both fields) and `⟨z⟩` to
four figures.

| V_G (V) | E₁(Δ₂) | E₁(Δ₄) | classical z̄ | quantum z̄ | shift |
|---|---|---|---|---|---|
| 1.2 | 26.4 meV | 43.1 meV | 5.04 nm | 6.88 nm | +1.84 nm |
| 2.0 | 44.6 meV | 67.7 meV | 3.33 nm | 5.60 nm | +2.27 nm |
| 3.0 | 60.2 meV | 87.6 meV | 2.43 nm | 5.00 nm | +2.56 nm |

The shift is an equivalent oxide thickness of
`ΔT_ox = (ε_ox/ε_s)·Δz̄` = **0.85 nm**, which costs:

| t_ox | 20 nm | 10 nm | 5 nm | 3 nm | 2 nm |
|---|---|---|---|---|---|
| capacitance lost | 3.9 % | 7.3 % | 12.8 % | 18.3 % | **23.3 %** |

So the caveat has a number, and it is not small: against a 2 nm oxide the
classical model is high by nearly a quarter. 0.85 nm is larger than the
0.3–0.4 nm usually quoted for the electron inversion layer, and the numbers say
why — this device is doped at 1e16 cm⁻³ and biased to only 2e12 cm⁻² of
inversion charge, so the layer is thick and the field moderate.

**Two things the cheap calculation would have hidden.**

*Charge matching invents a Fermi level.* The device's own Fermi level is fixed
by the bulk doping, and the quantum subbands need a higher one to hold the same
sheet density, because the wavefunction vanishes at the interface and the
ground state is already 60 meV up. The gap is 10 meV at 1.2 V and **24 meV at
3 V**; filled to the equilibrium level instead, the subbands hold only **40 %**
of the classical charge. That is the quantum threshold shift, and it is a larger
effect than the centroid.

*Closing the Poisson loop does not converge.* Feeding the quantum charge back
into Poisson moves the centroid 5.0 → 8.2 → 16.4 → … → 117 nm in ten passes,
with successive ratios of 1.19–1.99 — every one above one. The cause is
structural: the correction holds the bulk potential fixed while moving the
surface potential by tens of millivolts, and holding both requires the charge to
change, which at fixed gate voltage it does. A consistent answer needs Poisson,
Schrödinger and the gate equation solved together. **No number here is
self-consistent**, and the report says so.

Two numerical traps are worth recording because both produced wrong answers
first. A 20 nm domain — the obvious choice, since the inversion layer is a few
nanometres thick — gives 4.57 nm and is **9 % wrong**, because the well is 0.9 V
deep and 340 nm wide, so a short domain converts continuum states into box
states with populations large enough to matter; the reported value is flat from
100 nm to 600 nm. And the Fermi-level root find has to be done in electron-volts:
an `xtol` of 1e-14 on a root of order 1e-19 J is larger than the whole bracket,
and `brentq` then returns a bracket edge while reporting success.

### Figures

| | |
|---|---|
| ![Equilibrium band diagram](./figures/fig01_band_diagram.png) | ![Forward I-V, linear and semilog](./figures/fig03_iv.png) |
| Equilibrium band diagram at V_bi = 0.8334 V | Forward I-V, linear and semilog |
| ![Depletion width vs bias](./figures/fig04_depletion_width.png) | ![Current continuity check](./figures/fig06_current_profile.png) |
| Depletion width vs bias, numerical vs analytical | **The honest part**: the conservative flux is flat; the SG re-evaluation is not |
| ![Mesh convergence](./figures/fig10_mesh_convergence.png) | ![MOS electrostatics](./figures/fig07_mos_cv.png) |
| Terminal current and continuity residual versus junction mesh spacing | **Exact Poisson-Boltzmann versus the charge-sheet model**: the surface potential it leaves unpinned, the inversion charge, the capacitance, and what the sheet approximation costs |
| ![Quantum inversion layer](./figures/fig14_quantum_inversion.png) | |
| **Quantum inversion layer**: the charge profile, the subband ladder, the centroid, the Fermi-level gap that charge matching hides, the capacitance penalty versus oxide thickness, and the Poisson fixed point that runs away | |

The full set (10 figures) is in [`figures/`](./figures).

## Repository layout

```
src/
  dd_solver.py      the p-n junction solver: SG fitting, Gummel loop, IV sweep
  mos_model.py      MOS electrostatics: charge-sheet model and the exact
                    Poisson-Boltzmann first integral used to price it
  quantum_well.py   1-D Schrödinger solve in the inversion well, two valley
                    ladders, 2-D subband occupation, capacitance penalty
  run_all.py        validation suite, mesh-convergence study, 10 figures, report
figures/            generated .png files
reports/            report.md and results.json
```

## Limitations

- **The mesh is converged, and that is now measured rather than asserted.** The
  default junction spacing is 0.001 Debye lengths (461 graded nodes), which a
  Richardson extrapolation over the two finest meshes puts at **0.13 %** from the
  continuum limit. The conservation residual is 0.16 %, so the two error sources
  are the same size; pushing the mesh another decade buys 0.1 % for ~100 more
  nodes, which is no longer a trade worth making.
- **The box is sized for one doping level.** 1e15 and 1e16 cm⁻³ devices need a
  longer domain and a different mesh; the sweep reports them as unresolvable
  rather than pretending.
- **One-dimensional, isothermal, no quantum corrections.** No tunnelling, no
  bandgap narrowing, no hot carriers. This is a teaching-grade solver, not TCAD.
- **The MOS part is classical, not numerical — and that is now a choice, not a
  constraint.** A finite-volume Poisson solve cannot resolve the inversion layer
  on a mesh sized for the depletion region, and `solve_bvp` on the same equation
  diverges above `V_G ≈ 1.2 V`. But the 1-D Poisson-Boltzmann equation has a
  first integral, so the *exact* electrostatics of that classical model are
  available in closed form; the charge-sheet model is kept only as the object
  being compared. What the exact solution does not add is quantum mechanics, and
  that is now measured rather than asserted: confinement moves the charge
  centroid out by 2.56 nm at 3 V, which is 0.85 nm of equivalent oxide thickness,
  so the capacitances reported here are high by **3.9 % at 20 nm oxide and 23.3 %
  at 2 nm** — upper bounds, with the number attached.
- **The quantum correction is Hartree-level and is not self-consistent.**
  Feeding the quantum charge back into Poisson diverges (centroid 5 → 117 nm in
  ten passes, ratios 1.19–1.99), because the correction as written pins the bulk
  potential while the surface potential moves. The direction of that residual
  error is not established either, since the same flattening that would spread
  the quantum charge also spreads the classical reference. See the report,
  section 6.7.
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
