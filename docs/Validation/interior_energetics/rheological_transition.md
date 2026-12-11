# Rheological transition Validation

## What this page checks

This page checks the viscosity of partially molten mantle in Aragog: the blend from the solid to the melt viscosity across the [rheological transition](../../Explanations/model.md#the-rheological-transition), set by `interior_energetics.rfront_loc` and `interior_energetics.rfront_wid`. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If the blend is wrong, the mush near the transition is too stiff or too weak. Then the cooling of the magma ocean and the time to solidify are off, without an error message. The case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends the case.

## Slope of the viscosity in melt volume fraction

**Why this check exists.** Aragog blends the viscosity $\eta$ with a smooth step (a tanh) in the melt mass fraction $\phi$. Creep experiments give $\eta \propto \exp(-\alpha\phi_v)$ in the melt volume fraction $\phi_v$. The conversion between the two fractions depends on the ratio $r$ of solid to melt density, so the slope $\alpha$ of the blend in $\phi_v$ is not fixed by `rfront_wid` alone. The test fails when the slope, its dependence on $r$, or the viscosity that the JAX path of Aragog gives changes.

**What it tests.** The test makes the pressure-entropy (P-S) tables from PALEOS with the same call as a run. It runs the Aragog phase evaluator (the part that gives the melt fraction and the viscosity at a given pressure and entropy) with the settings of `input/all_options.toml`. For each $r$ from 1.0 to 1.3 it sets $\phi = \phi_v/[\phi_v + r(1 - \phi_v)]$ for $\phi_v$ from 0 to 0.30 and fits a straight line to $\ln\eta$ over $\phi_v$ = 0.02, 0.03, ..., 0.25. The negative slope of that line is $\alpha$. The test asserts these results:

- $\alpha$ at $r$ = 1.00, 1.05, ..., 1.30 equals the values in the table below, for the default width of 0.2 and for a width of 0.15;
- $\alpha$ falls as $r$ increases, and it is smaller at the width of 0.15;
- $\alpha$ halves when the contrast $\log_{10}(\eta_s/\eta_l)$ halves, and it is the same at 25, 50 and 120 GPa for a given $r$;
- the JAX path gives the same viscosity as the numpy path;
- the volume fraction computed back from the densities of Aragog equals $\phi_v$ within $10^{-4}$.

**How we know the right answer.** Scott & Kohlstedt (2006)[^cite-scott2006] deformed olivine mixed with 15 to 30 weight percent of mid-ocean ridge basalt (MORB), at 300 MPa and 1498 to 1556 K. With earlier data below a melt fraction of 0.15, they fit $\eta \propto \exp(-\alpha\phi_v)$ by least squares, with $\phi_v$ named the volume fraction of melt (their Eq. 1). They find $\alpha = 21 \pm 1$ for diffusion creep and $\alpha = 32 \pm 1$ for dislocation-accommodated grain-boundary sliding, both over $\phi_v$ from 0 to 0.25.

**Why it matters.** The width sets how fast the mantle stiffens as the magma ocean freezes. Which width gives the slope of the experiments depends on $r$.

![Slope alpha against the density ratio](../../assets/validation/interior_energetics_rheological_transition_sk06.svg#only-light)
![Slope alpha against the density ratio](../../assets/validation/interior_energetics_rheological_transition_sk06_dark.svg#only-dark)

**How to read the plot.** The x axis is the ratio $r$ of solid to melt density and the y axis the slope $\alpha$. The solid line is the blend at the default width of 0.2, the dashed line at 0.15. The dotted and dash-dotted lines with their grey bands are the fits of Scott & Kohlstedt (2006), $\alpha = 21 \pm 1$ and $32 \pm 1$. The thin vertical lines mark the $r$ of the PALEOS tables at 120, 50 and 25 GPa (1.22, 1.26 and 1.29). The test asserts the 2 curves; the fits and the vertical lines are context.

The test gives these slopes:

| Width | $r$ = 1.0 | $r$ = 1.1 | $r$ = 1.2 | $r$ = 1.3 |
|---|---|---|---|---|
| 0.2 | 30.9 | 26.2 | 22.6 | 19.8 |
| 0.15 | 20.6 | 16.6 | 13.7 | 11.5 |

**Known limit.**

- The slope of a tanh blend is not a material constant. It scales with the contrast between the solid and melt viscosities, so it changes with `solid_log10visc` and `melt_log10visc`.
- The fit starts at $\phi_v$ = 0.02. Up to a melt fraction of `matprop_smooth_width` (0.01) above the solidus, a second smooth step mixes the blend with the solid viscosity; at zero melt it gives $6.6\times10^{21}$ Pa s, not $10^{22}$ Pa s.
- Scott & Kohlstedt (2006) report a drop of more than 2 orders of magnitude between $\phi_v$ = 0.25 and 0.30, from an upper bound on the viscosity at 0.30. The blend at the default width gives 1.7 orders at $r$ = 1.0 and 1.1 orders at $r$ = 1.3.
- The experiments ran at 300 MPa on olivine and basalt. The test applies their slope to MgSiO3 at 25 to 120 GPa.
- Scott & Kohlstedt (2006) name $\phi$ a volume fraction, but they label each sample by the weight percent of MORB powder mixed in.
- Below a pressure between 3 and 10 GPa the P-S tables from PALEOS give a melt denser than the solid at the phase boundary: at 1 GPa the solid is 0.87 times as dense as the melt. The defect is [PALEOS issue 7](https://github.com/maraattia/PALEOS/issues/7), and no released table holds its fix yet.

??? info "Test details"
    - Reference: Scott & Kohlstedt (2006), $\alpha = 21 \pm 1$ (diffusion creep) and $32 \pm 1$ (grain-boundary sliding) for melt volume fractions of 0 to 0.25.
    - Tolerance: $\alpha$ pinned to a relative $10^{-6}$; the contrast and pressure checks to a relative $10^{-9}$; JAX against numpy to $10^{-12}$ in $\log_{10}\eta$; the PALEOS $r$ to a relative $10^{-3}$, because it follows the table build.
    - Test id: `tests/interior_energetics/test_rheological_transition_sk06.py::test_blend_slope_in_volume_fraction_against_density_ratio`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_rheological_transition_sk06.py --validation-plots`

[^cite-scott2006]: T. Scott, D. L. Kohlstedt, *[The effect of large melt fraction on the deformation behavior of peridotite](https://doi.org/10.1016/j.epsl.2006.04.027)*, Earth and Planetary Science Letters, 246, 177-187, 2006.
