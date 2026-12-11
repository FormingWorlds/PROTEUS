# Rheological transition Validation

## What this page checks

This page checks the viscosity of partially molten mantle in Aragog: the blend from the solid to the melt viscosity across the [rheological transition](../../Explanations/model.md#the-rheological-transition), set by `interior_energetics.rfront_loc` and `interior_energetics.rfront_wid`. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If the blend is wrong, the mush near the transition is too stiff or too weak. Then the cooling of the magma ocean and the time to solidify are off, without an error message. The case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends the case.

## Viscosity against melt fraction from experiments

**Why this check exists.** The blend is a tanh in the melt mass fraction. Laboratory creep data give the viscosity as an exponential in the melt volume fraction. A width that looks right in mass fraction can give the wrong slope in volume fraction.

**What it tests.** The test runs the Aragog phase evaluator with the settings of `input/all_options.toml` on the PALEOS P-S tables that the run makes, at 25, 50 and 120 GPa. It converts the melt volume fraction to mass fraction with the solid and melt densities at each pressure. Then it computes the mean slope $\alpha$ of $\ln\eta$ over a volume fraction of 0 to 0.25. At the default width of 0.2, $\alpha$ must lie between 18 and 27 at each pressure; at a width of 0.15 it must lie below 18.

**How we know the right answer.** Scott & Kohlstedt (2006)[^cite-scott2006] deformed aggregates of olivine and mid-ocean ridge basalt with melt volume fractions of up to 0.30. Their fits give $\alpha = 21 \pm 1$ for diffusion creep and $\alpha = 32 \pm 1$ for grain-boundary sliding, both over 0 to 0.25.

**Why it matters.** The width sets how fast the mantle stiffens as the magma ocean freezes.

![Viscosity against melt volume fraction](../../assets/validation/interior_energetics_rheological_transition_sk06.svg#only-light)
![Viscosity against melt volume fraction](../../assets/validation/interior_energetics_rheological_transition_sk06_dark.svg#only-dark)

*Base-10 logarithm of the viscosity of the Aragog blend against melt volume fraction at 25, 50 and 120 GPa, for the default width of 0.2 (solid) and for 0.15 (dashed). The dotted and dash-dotted lines are the fits of Scott & Kohlstedt (2006) with $\alpha$ = 21 and 32. Both start at the blend viscosity at zero melt for the width of 0.2. The vertical line marks the upper end of their fit range, 0.25.*

| Width | $\alpha$ at 25 GPa | $\alpha$ at 50 GPa | $\alpha$ at 120 GPa |
|---|---|---|---|
| 0.2 | 21.4 | 22.1 | 23.2 |
| 0.15 | 12.4 | 12.9 | 13.8 |

??? info "Test details"
    - Reference: Scott & Kohlstedt (2006), $\alpha = 21 \pm 1$ (diffusion creep) and $32 \pm 1$ (grain-boundary sliding) for melt volume fractions of 0 to 0.25.
    - Tolerance: $\alpha$ between 18 and 27 at a width of 0.2 and below 18 at 0.15; the code values are pinned to a relative 1e-6.
    - Test id: `tests/interior_energetics/test_rheological_transition_sk06.py::test_blend_slope_in_volume_fraction_matches_diffusion_creep`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_rheological_transition_sk06.py --validation-plots`

## Known limits

- The slope is normalised to the viscosity of the blend at zero melt, $6.6\times10^{21}$ Pa s at the default width, not to the solid viscosity of $10^{22}$ Pa s: at zero melt the melt weight of the blend is not zero.
- The mean slope of a tanh blend is not a material constant. It scales with the contrast between the solid and melt viscosities, so it changes with `solid_log10visc` and `melt_log10visc`.
- Scott & Kohlstedt (2006) report a drop of more than 2 orders of magnitude between melt volume fractions of 0.25 and 0.30. The blend gives 1.1 to 1.2 orders at the default width.
- Below a pressure between 3 and 10 GPa the P-S tables from PALEOS give a melt denser than the solid at the phase boundary: at 1 GPa the solid is 0.87 times as dense as the melt. The defect is [PALEOS issue 7](https://github.com/maraattia/PALEOS/issues/7), and no released table holds its fix yet. The test therefore uses no pressure below 25 GPa.

[^cite-scott2006]: T. Scott, D. L. Kohlstedt, *[The effect of large melt fraction on the deformation behavior of peridotite](https://doi.org/10.1016/j.epsl.2006.04.027)*, Earth and Planetary Science Letters, 246, 177-187, 2006.
