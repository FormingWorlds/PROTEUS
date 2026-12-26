# Validation: the melt viscosity in the coupled planet

## What this page checks

This page checks how PROTEUS uses the viscosity of the melt: in the surface layer of a magma ocean, and in the evolution of a whole planet. The option `interior_energetics.melt_viscosity` sets the viscosity to a constant or to [a law in temperature and pressure](../../Explanations/model.md#the-viscosity-of-the-melt). Validation means here that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this part were wrong, the surface would have the wrong temperature, and the planet would lose heat at the wrong rate. The law itself is checked in Aragog, against laboratory data and simulations: see its page [The viscosity of the melt](https://proteus-framework.org/aragog/Validation/melt_viscosity.html). Each case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends the case.

## Source under test

`src/proteus/utils/melt_viscosity.py` (`melt_viscosity`), `src/proteus/atmos_clim/surface_skin.py` (`update_surface_skin`), and the whole coupled model in the 2 cases with an Earth-mass planet

## Surface layer over MgSiO3 melt

**Why this check exists.** The [surface layer](../../Explanations/surface_layer.md) must take the law at the magma temperature. The melt at the cold surface is stiffer, so a layer that used the surface temperature would be too thick, and it would look plausible.

**What it tests.** The test calls the step of a run that sets the layer thickness, at magma temperatures of 2000, 2500 and 3000 K and heat losses of 10$^4$ and 10$^5$ W m$^{-2}$, with a gravity of 10 m s$^{-2}$. It asserts these results:

- the 6 thicknesses with the law equal the table below;
- with a constant of 0.1 Pa s the layer is 4.9205 mm thick at 10$^5$ W m$^{-2}$;
- against this constant case, each of the 6 thicknesses goes with the viscosity to the power 1/4 and with the heat loss to the power -1/4;
- the viscosity at the surface temperature, or at the middle of the layer, would give a layer that is more than 5 % thicker at 2000 K and 10$^5$ W m$^{-2}$.

| Magma temperature | Layer at 10$^4$ W m$^{-2}$ | Layer at 10$^5$ W m$^{-2}$ |
|---|---|---|
| 2000 K | 10.125 mm | 5.6934 mm |
| 2500 K | 5.9344 mm | 3.3372 mm |
| 3000 K | 4.5434 mm | 2.5550 mm |

**How we know the right answer.** The table comes from a separate calculation with 2 formulas: the flux law of Solomatov (2015)[^cite-solomatov2015], Eqs. 19 and 20, and the law of the melt viscosity as its page gives it. It shares no code with PROTEUS or Aragog.

**Why it matters.** The thickness sets how much colder than the magma the surface is, and so how much heat the planet loses.

![Layer thickness against magma temperature at 2 heat losses, for the law and for 2 constants](../../assets/validation/atmos_clim_surface_layer_melt_viscosity.svg#only-light){ width="80%" }
![Layer thickness against magma temperature at 2 heat losses, for the law and for 2 constants](../../assets/validation/atmos_clim_surface_layer_melt_viscosity_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the magma temperature in K and the y-axis the thickness in mm on a log scale. Each colour is 1 heat loss. The solid lines are the code with the law, and the points are the separate calculation. A pass means that the points lie on the solid lines; the tolerance is far too small to see. The dotted lines are the code with a constant viscosity: 100 Pa s, the default, is the upper one of each colour, and 0.1 Pa s the lower one. They are flat because a constant does not know the temperature. The test checks the lower one at 10$^5$ W m$^{-2}$; the others are there for comparison.

??? info "Test details"
    - Inputs: surface pressure 0, conductivity 2 W m$^{-1}$ K$^{-1}$, gravity 10 m s$^{-2}$.
    - Reference: Solomatov (2015), Eqs. 19 and 20, with the formula of the [melt viscosity](https://proteus-framework.org/aragog/Explanations/melt_viscosity.html#the-law).
    - Tolerance: relative 1e-4 on each thickness, the digits of the table in the test; relative 1e-10 on the power 1/4.
    - Test id: `tests/atmos_clim/test_surface_skin.py::test_the_layer_over_mgsio3_melt_has_the_calculated_thickness`
    - Command: `pytest -m reference_pinned tests/atmos_clim/test_surface_skin.py --validation-plots`

## The constant changes no output

**Why this check exists.** The setting reaches the interior, the surface layer, the trapping and the tides. With the default, `"constant"`, all of them must do exactly what they did without the setting. A small difference, such as a mean over nodes that all hold the same number, would change every published run a little.

**What it tests.** Two runs of the same planet are compared: 1 Earth mass at 1 AU, half an ocean of hydrogen, a steam atmosphere in AGNI, the interior in Aragog, trapping layer by layer and the surface layer from convection. They go from a molten mantle down to 45 % melt. The first uses a PROTEUS and an Aragog without the setting, the second uses the setting with 100 Pa s. The text of the output file must be the same in every row and every column. Only the column with the computing time is left out.

**How we know the right answer.** The code without the setting is the reference. The runs with 0.02 Pa s and with the law, from the next case, must give another text, so the comparison does see the viscosity.

**Why it matters.** Runs with the default stay comparable across versions.

![Melt fraction, layer thickness and trapped hydrogen against time, with and without the setting](../../assets/validation/interior_energetics_melt_viscosity_constant.svg#only-light){ width="100%" }
![Melt fraction, layer thickness and trapped hydrogen against time, with and without the setting](../../assets/validation/interior_energetics_melt_viscosity_constant_dark.svg#only-dark){ width="100%" }

**How to read the plot.** The x-axis is the time in kyr. The panels show the melt fraction of the mantle, the thickness of the surface layer and the share of the hydrogen that is trapped in the mantle. The line is the run with the setting at 100 Pa s. The points are every 5th row of the run without it. A pass means that the points lie on the line; the test itself compares all 53 rows and all columns.

**Known limit.** This planet has no tides, and gas is trapped only in the last rows, so the case says little about these 2 parts.

??? info "Test details"
    - Reference: PROTEUS `5056f81c4` with Aragog `39f13915`, neither with the setting. The run with the setting used PROTEUS `f180d7143` with Aragog `8168a443`.
    - Tolerance: none; the text of the rows is equal.
    - Data: `tests/data/melt_viscosity/earth_mass_runs.npz`, written by `tools/verification/melt_viscosity/store_runs.py` from runs of `earth_mass_run.toml` in the same folder. The file names the code of each run.
    - Test id: `tests/interior_energetics/test_melt_viscosity_runs.py::test_the_constant_gives_every_row_of_the_code_without_the_setting`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_melt_viscosity_runs.py --validation-plots`

## An Earth-mass planet with the law

**Why this check exists.** In a coupled run the parts that read the viscosity feed back on each other: the layer sets the heat loss, the heat loss sets the temperature, and the temperature sets the viscosity. This case asks if the whole planet evolves as its viscosity demands.

**What it tests.** The planet of the case above cools with 3 melts: the law, a constant of 0.02 Pa s and a constant of 100 Pa s. The test compares the time at which the mantle falls to 80 % and to 50 % melt. The law must agree with 0.02 Pa s within 10 %, and 100 Pa s must not. The planet with the law must be ahead of that with 0.02 Pa s at 80 % melt and behind it at 50 %. The interior solver must need at most 1.2 times the steps that it needs with 100 Pa s.

**How we know the right answer.** At the surface of this planet the law gives 0.003 Pa s at the start and 0.7 Pa s at the end. It passes 0.02 Pa s at 2519 K, when 82 % of the mantle is molten. Before that the melt is thinner, so the layer is thinner and the planet loses more heat than with 0.02 Pa s; after that it loses less. The layer goes with the power 1/4 of the viscosity, so the 2 planets must stay close together.

**Why it matters.** The time that the magma ocean needs to freeze decides how much gas escapes. This planet takes 1.8 times as long to reach 50 % melt with 100 Pa s as with the law.

![Melt fraction, layer thickness and trapped hydrogen against time for 3 melts](../../assets/validation/interior_energetics_melt_viscosity_law.svg#only-light){ width="100%" }
![Melt fraction, layer thickness and trapped hydrogen against time for 3 melts](../../assets/validation/interior_energetics_melt_viscosity_law_dark.svg#only-dark){ width="100%" }

**How to read the plot.** The axes are those of the plot above. A pass means that the solid line of the law lies close to the dashed line of 0.02 Pa s in the top panel, and far from the line of 100 Pa s. The middle panel shows why: the layer over the melt of 100 Pa s is 10 times thicker than the other 2 at 80 % melt. The lines of the law and of 0.02 Pa s cross where the law passes 0.02 Pa s.

| | 100 Pa s | 0.02 Pa s | the law |
|---|---|---|---|
| Time to reach 80 % melt | 18.2 kyr | 5.8 kyr | 5.4 kyr |
| Time to reach 50 % melt | 64.8 kyr | 34.1 kyr | 35.2 kyr |
| Layer at 80 % melt | 43.6 mm | 4.2 mm | 4.3 mm |
| Layer at 50 % melt | 60.5 mm | 6.6 mm | 15.3 mm |
| Steps of the interior solver from 95 to 45 % melt | 12,822 | 9,309 | 12,917 |

At the same melt fraction the 3 planets have the same temperature of the magma within 1 K and the same gas. So here the difference in time comes from the surface layer, not from the flow of crystals in the mantle.

**Known limit.** The case shows that the parts work together, not that the law is right for a real mantle: the melt is pure MgSiO$_3$ without water. Gas is trapped only in the last rows, so the case does not test the trapping with the law. The number of solver steps holds for this planet only. A mantle column that loses a fixed 10$^6$ W m$^{-2}$ needs [many more steps with the law](https://proteus-framework.org/aragog/Explanations/melt_viscosity.html).

??? info "Test details"
    - Reference: the run with a constant of 0.02 Pa s.
    - Tolerance: 10 % on each of the 2 times; the run with 100 Pa s must differ by more. A factor of 1.2 on the solver steps.
    - Data and tool: as for the case above.
    - Test id: `tests/interior_energetics/test_melt_viscosity_runs.py::test_the_law_cools_the_planet_like_a_melt_of_its_own_viscosity`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_melt_viscosity_runs.py --validation-plots`

Last verified: 2026-12-26

[^cite-solomatov2015]: V. Solomatov, *[Magma Oceans and Primordial Mantle Differentiation](https://doi.org/10.1016/B978-0-444-53802-4.00155-X)*, Treatise on Geophysics (Second Edition), 9, 81-104, 2015.
