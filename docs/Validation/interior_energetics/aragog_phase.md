# Viscosity of the solid and partially molten mantle

## What this page checks

This page checks the viscosity of solid and partially molten mantle in Aragog. Each test compares the code with a calculation whose result is known. An error in viscosity can change the heat flow and the time the mantle takes to freeze. The first case checks how `interior_energetics.rfront_loc` and `interior_energetics.rfront_wid` control the [transition from solid to melt](../../Explanations/model.md#the-rheological-transition). Laboratory experiments provide context for that case. The second case checks how temperature and pressure affect diffusion creep in solid rock.

## Slope of the viscosity in melt volume fraction

**Why this check exists.** Aragog blends the viscosity $\eta$ with a smooth step (a tanh) in the melt mass fraction $\phi$, but creep experiments give $\eta \propto \exp(-\alpha\phi_v)$ in the melt volume fraction $\phi_v$. The slope $\alpha$ of the blend in $\phi_v$ depends on `rfront_loc`, `rfront_wid`, the viscosity contrast and the ratio $r$ of solid to melt density. A change to the blend or to the values of these settings in `input/all_options.toml` changes $\alpha$. A run then has a mush that stiffens at another rate, with no error message; the tests fail on each of these changes.

**What it tests.** The tests make the pressure-entropy (P-S) tables from PALEOS with the same call as a run. They build the numpy Aragog phase evaluator (the part that gives the melt fraction and the viscosity at a given pressure and entropy) in the test, with the settings that PROTEUS passes to Aragog from `input/all_options.toml`; only the JAX check below goes through the parameter builder of a run. For each $r$ from 1.0 to 1.3 they set $\phi = \phi_v/[\phi_v + r(1 - \phi_v)]$ for $\phi_v$ from 0 to 0.30 and fit a straight line to $\ln\eta$ over $\phi_v$ = 0.02, 0.03, ..., 0.25. The negative slope of that line is $\alpha$. The tests assert these results:

- the viscosity falls as $\phi_v$ rises, at every $r$ and at both widths;
- the viscosity equals a second calculation of the same blend formula, written out in the test from the [Explanations page](../../Explanations/model.md#the-rheological-transition), within $10^{-12}$ in $\log_{10}\eta$;
- $\alpha$ at $r$ = 1.00, 1.05, ..., 1.30 equals the values in the table below, for the default width of 0.2 and for a width of 0.15;
- $\alpha$ falls as $r$ increases, and it is smaller at the width of 0.15;
- at the default width, $\log_{10}\eta$ drops by 1.73 from $\phi_v$ = 0.25 to 0.30 at $r$ = 1.0, and by 1.12 at $r$ = 1.3;
- at $r$ = 1.15, $\alpha$ halves when the contrast $\log_{10}(\eta_s/\eta_l)$ halves, and it is the same at 25, 50 and 120 GPa; both follow from the formula, because the solid and melt viscosities are constants;
- at $r$ = 1.15 and 50 GPa, the JAX version of the phase evaluator gives the same viscosity as the numpy version;
- at 25, 50 and 120 GPa the PALEOS v2 tables give $r$ = 1.19, 1.13 and 1.07, and the volume fraction computed back from the densities of Aragog equals $\phi_v$ within $10^{-4}$ for $\phi_v$ of 0.01 and above.

At these pressures the solid is almost as dense at the solidus in PALEOS v2 as in v1, but the melt is denser at the liquidus, so the solid-to-melt density ratio is smaller.

The pinned slopes, rounded to 0.1:

| $r$ | width 0.2 | width 0.15 |
|---|---|---|
| 1.00 | 30.9 | 20.6 |
| 1.05 | 28.4 | 18.5 |
| 1.10 | 26.2 | 16.6 |
| 1.15 | 24.3 | 15.1 |
| 1.20 | 22.6 | 13.7 |
| 1.25 | 21.1 | 12.5 |
| 1.30 | 19.8 | 11.5 |

**How we know the right answer.** The second calculation above is the blend formula of the code itself, so the pinned slopes guard against a change of the code, not against the experiments. Laboratory experiments are the comparison, not an assertion. Scott & Kohlstedt (2006)[^cite-scott2006] deformed olivine mixed with 15 to 30 weight percent of mid-ocean ridge basalt (MORB), at 300 MPa and 1498 to 1556 K. With earlier data below a melt fraction of 0.15, they fit $\eta \propto \exp(-\alpha\phi_v)$ by least squares, with $\phi_v$ named the volume fraction of melt (their Eq. 1). They find $\alpha = 21 \pm 1$ for diffusion creep and $\alpha = 32 \pm 1$ for dislocation-accommodated grain-boundary sliding, both over $\phi_v$ from 0 to 0.25.

**Why it matters.** The width sets how fast the mantle stiffens as the magma ocean freezes. Which width gives the slope of the experiments depends on $r$.

![Slope alpha against the density ratio](../../assets/validation/interior_energetics_rheological_transition_sk06.svg#only-light)
![Slope alpha against the density ratio](../../assets/validation/interior_energetics_rheological_transition_sk06_dark.svg#only-dark)

*Slope $\alpha$ of the Aragog viscosity blend in melt volume fraction against the solid-to-melt density ratio $r$, for widths of 0.2 and 0.15, with the fits of Scott & Kohlstedt (2006) and the PALEOS $r$ at 25, 50 and 120 GPa.*

**How to read the plot.** The x axis is the ratio $r$ of solid to melt density and the y axis the slope $\alpha$. The solid line is the blend at the default width of 0.2, the dashed line at 0.15. The dotted and dash-dotted lines with their bands, labelled SK06 21 and SK06 32, are the fits of Scott & Kohlstedt (2006), $\alpha = 21 \pm 1$ and $32 \pm 1$. The thin vertical lines, labelled PALEOS r, mark the $r$ of the PALEOS v2 tables at 120, 50 and 25 GPa (1.07, 1.13 and 1.19). The curves pass through 31 values of $r$; the tests pin 7 of them to a relative $10^{-6}$, too small to see. The fits and the vertical lines are context.

**Known limit.**

- The slope of a tanh blend is not a material constant. It scales with the contrast between the solid and melt viscosities, so it changes with `solid_log10visc` and `melt_log10visc`.
- $\alpha$ depends on the fit range. A fit from $\phi_v$ = 0.05 in place of 0.02 gives an $\alpha$ about 10 to 15 percent higher, and a fit from 0.10 gives about 30 to 45 percent higher.
- Next to the solidus, a second tanh step of scale `interior_energetics.spider.matprop_smooth_width` (0.01; Aragog reads it as well as SPIDER) mixes the blend with the solid viscosity. The weight of the blend in this mix is 0.5 at zero melt, 0.88 at a melt mass fraction of 0.01 and 0.98 at 0.02. At zero melt and the default width the viscosity is therefore $6.6\times10^{21}$ Pa s, not $10^{22}$ Pa s. At the first fit point, $\phi_v$ = 0.02, the step still gives the solid viscosity 2 to 4 percent of the weight. The tests reach a melt mass fraction of 0.30 at most, so they check this step next to the solidus only, not the step next to the liquidus.
- The tests use a constant solid viscosity (`interior_energetics.aragog.rheology.enabled = false`). With the solid rheology on, the solid viscosity depends on temperature and pressure, and the slopes above do not hold.
- Scott & Kohlstedt (2006) report a drop of more than 2 orders of magnitude between $\phi_v$ = 0.25 and 0.30, from an upper bound on the viscosity at 0.30. The blend at the default width gives 1.7 orders at $r$ = 1.0 and 1.1 orders at $r$ = 1.3.
- The experiments ran at 300 MPa on olivine and basalt. The plot compares their slope with a blend for MgSiO3 at 25 to 120 GPa.
- Scott & Kohlstedt (2006) call their melt fraction a volume fraction, but they label each sample by the weight percent of MORB powder mixed in.

??? info "Test details"
    - Reference: the blend formula of the code ([rheological transition](../../Explanations/model.md#the-rheological-transition)), computed again in the test. Comparison only, not asserted: Scott & Kohlstedt (2006), $\alpha = 21 \pm 1$ (diffusion creep) and $32 \pm 1$ (grain-boundary sliding) for melt volume fractions of 0 to 0.25.
    - Last compared: 2026-12-18.
    - Tolerance: $\alpha$ pinned to a relative $10^{-6}$; the blend formula and JAX against numpy to $10^{-12}$ in $\log_{10}\eta$; the contrast and pressure checks to a relative $10^{-9}$; the PALEOS $r$ to a relative $10^{-3}$, because it follows the table build.
    - Test ids: `tests/interior_energetics/test_rheological_transition_sk06.py::test_blend_slope_against_density_ratio` (the plot), `::test_blend_slope_scales_with_contrast_and_holds_at_every_pressure`, `::test_paleos_density_ratio_and_volume_fraction_from_aragog_densities`
    - Command: `pytest tests/interior_energetics/test_rheological_transition_sk06.py --validation-plots` (slow tier; runs the 3 tests above and writes the plot)

## Diffusion creep in the solid mantle

**Why this check exists.** In diffusion creep, atoms move through a solid and the rock slowly deforms. Aragog can calculate the viscosity from the energy barrier to this motion. If the solver ignores that energy, it can give the same viscosity at the solidus at all pressures.

**What it tests.** The solidus is the temperature at which melting starts. The test uses the Monteux-600 solidus at 0, 25 and 100 GPa. A synthetic pressure-entropy table sets the temperature to 100%, 80% and 50% of the local solidus. Both NumPy and JAX must reproduce the diffusion viscosity before Aragog blends it with the melt viscosity.

**How we know the right answer.** At zero pressure the energy barrier $E$ for diffusion creep is 300 kJ/mol. The activation volume starts at $V_0$ and falls by a factor of $e$ per pressure interval $P_d$. Integrating that volume over pressure $P$ gives the activation enthalpy $H$ in J/mol.

$$
H(P) = E + V_0 P_d [1-\exp(-P/P_d)].
$$

The test uses $V_0 = 10^{-6}$ m³/mol and $P_d = 50$ GPa. It also checks constant volume ($H = E + V_0 P$) and zero volume ($H = E$). Multiply pressures in GPa by $10^9$ and energies in kJ/mol by 1000 before the calculation.

At zero pressure and 1600 K the reference viscosity $\eta_0$ is $10^{18}$ Pa s. With absolute temperature $T$ in K and molar gas constant $R$ in J/(mol K), the test calculates

$$
\eta = \eta_0 \exp\left(\frac{H(P)}{RT} - \frac{E}{R\,(1600\,\mathrm{K})}\right).
$$

**Why it matters.** The viscosity controls how easily solid rock flows and transports heat. Using the volume at the final pressure for the whole interval underestimates the work when the volume decreases.

![Diffusion viscosity against pressure for three fractions of the solidus temperature](../../assets/validation/interior_energetics_activation_viscosity.svg#only-light)
![Diffusion viscosity against pressure for three fractions of the solidus temperature](../../assets/validation/interior_energetics_activation_viscosity_dark.svg#only-dark)

*Diffusion viscosity for an activation volume that decays over 50 GPa.*

**How to read the plot.** The horizontal axis gives pressure in GPa. The vertical axis gives viscosity in Pa s on a logarithmic scale. Open circles show the analytical values. Each plus sign shows a NumPy result and should lie at the centre of its circle. Each colour represents a fixed fraction of the local solidus. At higher pressures the rock in these samples is hotter. The rise in temperature outweighs the increase in activation enthalpy, so the viscosity falls. The test also checks JAX and the two constant-volume cases, which the plot omits.

**Known limit.** All samples lie below the smooth viscosity limit of $10^{40}$ Pa s. The test checks the diffusion law at the sampled temperatures and pressures. It does not test the limit or determine which law best describes a planet.

??? info "Test details"
    - Reference: the integral above and `solidus.dat` from the [Monteux-600 melting curves](https://doi.org/10.5281/zenodo.15728138).
    - Last compared: 2026-12-29.
    - Tolerance: relative $10^{-12}$ and absolute $10^{-30}$ Pa s.
    - Test id: `tests/interior_energetics/test_aragog_phase.py::test_activation_viscosity_at_solidus_and_below`
    - Command: `pytest tests/interior_energetics/test_aragog_phase.py -k activation_viscosity --validation-plots`

[^cite-scott2006]: T. Scott, D. L. Kohlstedt, *[The effect of large melt fraction on the deformation behavior of peridotite](https://doi.org/10.1016/j.epsl.2006.04.027)*, Earth and Planetary Science Letters, 246, 177-187, 2006. [SciX](https://scixplorer.org/abs/2006E%26PSL.246..177S/abstract).
