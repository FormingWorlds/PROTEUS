# Validation: the melt viscosity in the coupled planet

## What this page checks

The [viscosity of the melt](../../Explanations/model.md#the-viscosity-of-the-melt) affects the thickness of the surface layer and the rate at which a magma ocean loses heat. The first test compares the layer with a separate calculation. The next 2 tests use an archive of coupled runs. They calculate the layer again with the current code, but they do not run the planet again. Aragog checks the [law for liquid MgSiO$_3$](https://proteus-framework.org/aragog/Validation/melt_viscosity.html) against data for the melt itself.

## Source under test

The tests call `melt_viscosity` in `src/proteus/utils/melt_viscosity.py` and `update_surface_skin` in `src/proteus/atmos_clim/surface_skin.py`. The archive holds the output of the coupled model and the identity of each code version.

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

**Why this check exists.** The default viscosity of 100 Pa s must preserve the evolution of a planet. Even a small change in the calculation of a constant viscosity can affect later steps.

**What it tests.** The archive contains 2 runs with 100 Pa s. The planet has 1 Earth mass at 1 AU and half an ocean of hydrogen. It has a steam atmosphere in AGNI, an Aragog interior, layer trapping and a surface layer set by convection. The test compares the digests of the 53 rows from each run. Each digest includes the header and every column except the elapsed computer time. The test also compares the stored physical quantities row by row.

**How we know the right answer.** The reference run uses versions of both codes that take only a constant viscosity. Its digest must match the one with `melt_viscosity = "constant"`. The runs with 0.02 Pa s and with the law must each give a different digest.

**Why it matters.** Runs with the default stay comparable across versions.

![Melt fraction, layer thickness and trapped hydrogen against time, with and without the setting](../../assets/validation/interior_energetics_melt_viscosity_constant.svg#only-light){ width="100%" }
![Melt fraction, layer thickness and trapped hydrogen against time, with and without the setting](../../assets/validation/interior_energetics_melt_viscosity_constant_dark.svg#only-dark){ width="100%" }

**How to read the plot.** Time is in kyr. From top to bottom the panels show the mantle melt mass fraction, the surface layer thickness and the fraction of hydrogen trapped in the mantle. The points show every 5th row of the reference. They must lie on the line for the constant option. The test also calculates the thickness at each state after the first from the heat flux of the preceding row.

**Known limit.** The 2 runs have trapped hydrogen in 40 of 53 rows. They have no tides, so this case does not test the mean viscosity that the tides use.

??? info "Test details"
    - Reference: the archive entry `main`. The archive identifies both repositories for each run.
    - Tolerance: identical digests and physical columns. The recalculated thickness must agree to a relative tolerance of 1e-10.
    - Data: `tests/data/melt_viscosity/earth_mass_runs.npz`, written by `tools/verification/melt_viscosity/store_runs.py` from runs of `earth_mass_run.toml` in the same folder. The file names the code of each run.
    - Test id: `tests/interior_energetics/test_melt_viscosity_runs.py::test_the_constant_gives_every_row_of_the_code_without_the_setting`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_melt_viscosity_runs.py --validation-plots`

## An Earth-mass planet with the law

**Why this check exists.** In a coupled run the parts that read the viscosity feed back on each other: the layer sets the heat loss, the heat loss sets the temperature, and the temperature sets the viscosity. This case asks if the whole planet evolves as its viscosity demands.

**What it tests.** The planet of the case above cools with 3 melts: the law, a constant of 0.02 Pa s and a constant of 100 Pa s. The test compares the time at which the mantle falls to 80 % and to 50 % melt. The law must agree with 0.02 Pa s within 10 %, and 100 Pa s must not. The planet with the law must be ahead of that with 0.02 Pa s at 80 % melt and behind it at 50 %. The interior solver must need at most 1.2 times the steps that it needs with 100 Pa s.

**How we know the right answer.** The reference is a run with 0.02 Pa s. At the surface of this planet the law gives a lower viscosity than that early in the run and a higher one later. At a fixed heat flux the thickness goes with the viscosity to the power 1/4, so the 2 planets should stay close. The heat flux also differs between the runs, so equal viscosities do not give equal thicknesses. The limits on the times and the steps are set for this planet only.

**Why it matters.** The time that the magma ocean needs to freeze decides how much gas escapes. This planet takes 1.8 times as long to reach 50 % melt with 100 Pa s as with the law.

![Melt fraction, layer thickness and trapped hydrogen against time for 3 melts](../../assets/validation/interior_energetics_melt_viscosity_law.svg#only-light){ width="100%" }
![Melt fraction, layer thickness and trapped hydrogen against time for 3 melts](../../assets/validation/interior_energetics_melt_viscosity_law_dark.svg#only-dark){ width="100%" }

**How to read the plot.** The axes are those of the plot above. In the top panel compare the times at which the curves reach 80 % and 50 % melt. The solid line for the law reaches the first level before the dashed line for 0.02 Pa s and the second level after it. The middle panel shows the thickness at each time. The test calculates it again for each state after the first. The bottom panel shows trapped hydrogen for context.

| | 100 Pa s | 0.02 Pa s | the law |
|---|---|---|---|
| Time to reach 80 % melt | 18.2 kyr | 5.8 kyr | 5.4 kyr |
| Time to reach 50 % melt | 64.8 kyr | 34.1 kyr | 35.2 kyr |
| Layer at 80 % melt | 43.6 mm | 4.1 mm | 4.3 mm |
| Layer at 50 % melt | 60.5 mm | 6.6 mm | 15.3 mm |
| Solver steps from 95 to 45 % melt | 15,249 | 10,414 | 10,612 |
| Solver steps in the full run | 18,905 | 13,148 | 12,918 |

The step counts include each solve that covers a time span above 0. The row from 95 to 45 % melt counts the solves that start with a melt mass fraction in that range, and the last row counts all solves. The test requires an outward atmospheric heat flux and a surface colder than the magma in every row. It checks that the total hydrogen does not increase after time zero. This check alone cannot establish conservation of hydrogen.

**Scatter between equal runs.** Tiny changes of the start can grow in a coupled run. In 5 more runs with the law the initial superheat of 500 K is changed by 1e-10 to 5e-10 K. All 6 runs reach each melt fraction between 90 and 50 % within 0.03 % of the same time, and with the same heat loss within 0.13 %. Over this range the law changes the time by 46 to 76 % and the heat loss by 31 to 214 % against 100 Pa s, so its effect is more than 1000 times this scatter.

**Known limit.** The law describes dry MgSiO$_3$. It changes the interior as well as the surface layer, so this comparison cannot isolate the effect of the layer on the cooling time. Trapped hydrogen is present in 57 of 68 rows at 0.02 Pa s and 56 of 66 rows with the law. The step count and the computer time depend on the planet, as [the next section](#what-the-law-costs) shows.

??? info "Test details"
    - Reference: the run with a constant of 0.02 Pa s.
    - Tolerance: 10 % relative to 0.02 Pa s at each melt fraction. Both step counts with the law must be at most 1.2 times those with 100 Pa s. The relative thickness tolerance is 1e-10. The allowed hydrogen increase per step is 1e-9 of the initial inventory.
    - Data and tool: as for the case above.
    - Test id: `tests/interior_energetics/test_melt_viscosity_runs.py::test_the_law_cools_the_planet_like_a_melt_of_its_own_viscosity`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_melt_viscosity_runs.py --validation-plots`

## What the law costs

A run with the law can need fewer or many more solver steps than a run with 100 Pa s. The computer time follows a different rule, because each coupled step also calls the atmosphere solver. The law changes the number of coupled steps as well.

This table compares 3 pairs of runs. The 2 runs of a pair ran on the same machine and differ only in the viscosity: 100 Pa s or the law. A cell with 2 values gives 100 Pa s first.

| | 1 Earth mass, archive | 1 Earth mass, second pair | Planet close to its star |
|---|---|---|---|
| Mantle levels | 80 | 80 | 320 |
| Surface layer (`surface_d`) | `"convection"` | `"convection"` | 10 mm, fixed |
| Model time to reach 50 % melt | 64.8 and 35.2 kyr | 64.7 and 35.1 kyr | 12.0 and 5.1 kyr |
| Coupled steps from 95 to 50 % melt | 34 and 46 | 34 and 46 | 71 and 30 |
| Solver steps from 95 to 50 % melt | 15,071 and 10,522 | 15,091 and 10,257 | 3,614 and 54,427 |
| Computer time to 50 % melt, with the start | 1634 and 1814 s | 1745 and 1738 s | 3450 and 2643 s |
| Ratio with the start | 1.11 | 1.00 | 0.77 |
| Computer time from 95 to 50 % melt | 420 and 496 s | 359 and 492 s | 1944 and 1236 s |
| Ratio without the start | 1.18 | 1.37 | 0.64 |

The start is the part of a run before the mantle falls to 95 % melt. Its largest part is the setup before the first coupled step, 990 to 1190 s in these runs. Without the start the ratio depends on the melt fraction at which the comparison ends. At 80, 70, 60 and 50 % melt it is 1.11 to 1.22 in the archive, 1.37 to 1.64 in the second pair and 0.64 to 0.95 in the planet close to its star.

- **1 Earth mass.** The noise of the machines is large: the archive entries `main` and `constant` agree in every row, but their computer times differ by 7 % with the start and by 6 % without it. The 2 pairs give 1.00 and 1.11 with the start, so these runs show no clear cost of the law in the total. After the start the law is slower in both pairs, because it needs more coupled steps.
- **Planet close to its star.** The law needs 15 times as many solver steps, and each coupled step takes 1.5 times as long. The run is still faster, because it needs fewer than half the coupled steps.

The model times do not all show the same effect. In the Earth-mass planet the law acts in the mantle and also makes the surface layer thinner, so the shorter time holds both effects. In the planet close to its star the layer keeps its thickness, and only the mantle uses the law.

### Down to 10 % melt

This table compares 2 more pairs with 320 mantle levels and a surface layer of fixed thickness, down to 10 % melt. Each cell gives the computer time after the setup, from the first coupled step to the melt fraction, for 100 Pa s and for the law, and then their ratio.

| Melt mass fraction | 1 Earth mass | Another planet |
|---|---|---|
| 80 % | 578 and 552 s, 0.95 | 505 and 546 s, 1.08 |
| 50 % | 1259 and 1002 s, 0.80 | 1008 and 1021 s, 1.01 |
| 30 % | 2044 and 1618 s, 0.79 | 1371 and 1526 s, 1.11 |
| 20 % | 2680 and 2248 s, 0.84 | 3091 and 2637 s, 0.85 |
| 15 % | 3311 and 2618 s, 0.79 | 4946 and 4031 s, 0.82 |
| 10 % | 4181 and 3329 s, 0.80 | 7563 and 6446 s, 0.85 |
| Model time to reach 10 % melt | 180.0 and 109.8 kyr | 401.6 and 346.2 kyr |

At 10 % melt the runs with the law need 0.80 and 0.85 times the computer time of those with 100 Pa s, and at none of these melt fractions more than 1.11 times. With the setup the ratios at 10 % melt are 0.81 and 0.85.

The 2 runs of each of these pairs ran on the same machine, but with different development versions of the 2 codes. A further run of the Earth-mass planet with 100 Pa s used the versions of the run with the law and stopped below 50 % melt. It reaches 80 and 50 % melt at the same model times as the run with 100 Pa s in the table. Against it the law needs 1.01 and 0.82 times the computer time, so the versions do not explain the result for this planet.

The Earth-mass planet of the archive gives another result. It has 80 mantle levels and the surface layer from convection, and here it ran on to 10 % melt, twice with each viscosity and always with the same versions of the 2 codes. After the setup the law needs 1.50 times the computer time of 100 Pa s (ratio of the means; 1.25 to 1.83 for single runs). With the setup it needs 1.24 times (1.06 to 1.46). Two equal runs with 100 Pa s differ by 32 % after the setup, because the machine had other work too, so these ratios are rough. Against a constant 0.1 Pa s the law needs 0.86 times the time after the setup, which is no clear difference.

The mantle solver does not cause the extra time. It takes about 100 to 120 s in each run with the law or with 100 Pa s, of 880 to 1630 s after the setup. The runs with the law need 87 coupled steps after the first and those with 100 Pa s need 67. Below 20 % melt 4 of the steps with the law take more than 1 minute, and none with 100 Pa s does.

No test checks the computer times. The archive has those of the first pair in the column `runtime`. The other runs are not in the archive. The second pair, the planet close to its star and the 6 runs of the last comparison used versions of PROTEUS and Aragog in which Aragog calculates the Jacobian of its solver with fewer operations.

Last verified: 2026-12-27

[^cite-solomatov2015]: V. Solomatov, *[Magma Oceans and Primordial Mantle Differentiation](https://doi.org/10.1016/B978-0-444-53802-4.00155-X)*, Treatise on Geophysics (Second Edition), 9, 81-104, 2015.
