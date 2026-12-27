# Sulfur vapour in the atmosphere column

## What this page checks

With `outgas.sulfur_vapour = true`, AGNI, the atmosphere module, splits the sulfur vapour of each layer into the molecules S$_2$ to S$_8$. This page checks how much vapour stands over liquid sulfur, how fast rising gas cools and where clouds form. It also checks how thick the column is and which atoms absorb light.

Each case compares a result with a known answer: a measurement, another code, or separate code written for the test. A fault here would change the heat loss, the sulfur rain or the transit radius of a run. Each case says why it exists, what it tests, how we know the answer and why it matters. The [Explanation page](../../Explanations/sulfur_vapour.md) describes the reactions and the terms *model gas* and *true gas*.

The number of atoms per molecule in the dry vapour has its own checks in CALLIOPE, against 2 sets of measured vapour densities. They are on the [CALLIOPE validation page](https://proteus-framework.org/CALLIOPE/Validation/chemistry.html).

## Source under test

`src/proteus/atmos_clim/agni.py` with `outgas.sulfur_vapour = true`, and the Julia module `AGNI.sulfur` that it calls. The reference side of the tests is `tests/helpers/_sulfur_reference.py`. It takes its constants from the printed tables and shares no function with AGNI or CALLIOPE.

## Symbols used on this page

- $n$: the molecules of the true gas for each molecule of the model gas. It is at most 1, and it is not a number of moles.
- $P$: the total pressure of the gas. $T$: its temperature.

## Reference-pinned tests

| Test ID | Reference | What is pinned |
|---|---|---|
| `test_integration_agni_sulfur_vapour::test_boiling_point_of_sulfur` | boiling point of sulfur, 717.824 K at 1 atm (Riddle et al. 1973[^cite-riddle1973]) | temperature at which the vapour pressure is 1 atm (1 K) |
| `test_integration_agni_sulfur_vapour::test_molecules_over_liquid_sulfur` | Detry et al. (1967)[^cite-detry1967], Table 1 | pressures of S$_6$, S$_7$ and S$_8$ over the liquid at 5 temperatures (10 %) |
| `test_integration_agni_sulfur_vapour::test_adiabat_of_reacting_sulfur_vapour` | constant entropy; the NASA code CEA of Gordon & McBride (1994)[^cite-gordon1994] | temperature gradient of rising gas in 8 states (1e-4; 0.5 %) |
| `test_integration_agni_sulfur_vapour::test_split_agrees_with_fastchem` | FastChem of Stock et al. (2018)[^cite-stock2018] with its JANAF[^cite-chase1998] constants | molecules on the 50 levels of a solved column (1 % in $n$, 0.01 in each share) |
| `test_integration_agni_sulfur_vapour::test_sulfur_that_stays_in_a_cloud_layer` | count of the molecules by separate code | sulfur that a cloud layer and the ground keep (1e-6) |
| `test_integration_agni_sulfur_vapour::test_water_condenses_at_its_true_pressure_in_sulfur_gas` | saturation pressure of water | pressure of water after rain in sulfur gas (1e-6) |
| `test_integration_agni_sulfur_vapour::test_height_of_a_column_follows_the_number_of_molecules` | hydrostatic equation | height of each level of a column at 900 K (1e-6) |
| `test_slow_agni_sulfur_columns::test_solved_column_follows_the_adiabat_of_the_reacting_gas` | adiabat by separate code | temperature of a solved column (1 %) |

## Boiling point of sulfur

**Why this check exists.** Clouds of sulfur form where the pressure of the vapour passes the vapour pressure of the liquid. A wrong curve or a wrong unit moves these clouds by 100 K without an error message.

**What it tests.** The test searches the temperature at which AGNI's vapour pressure, without its correction for a real gas, is 1 atm. It must be the boiling point within 1 K.

**How we know the right answer.** Sulfur boils at 717.824 K at 1 atm. This is a secondary reference point of the International Practical Temperature Scale of 1968, printed in Riddle et al. (1973)[^cite-riddle1973]. AGNI uses the vapour pressure of Peng & Zhao (2001)[^cite-peng2001], a fit to measurements.

**Why it matters.** The vapour pressure decides how much sulfur an atmosphere loses as rain.

**Known limit.** The gas of AGNI is ideal. AGNI therefore limits its molecules to the measured pressure times a correction for the real gas, 0.98 to 0.99 here. In a run, this limit reaches 1 atm at 719.0 K, 1.2 K above the boiling point. The test divides by the correction to compare with the measurement.

![Vapour pressure of liquid sulfur against temperature](../../assets/validation/atmos_clim_sulfur_boiling_point.svg#only-light){ width="80%" }
![Vapour pressure of liquid sulfur against temperature](../../assets/validation/atmos_clim_sulfur_boiling_point_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the temperature and the y-axis the pressure over the liquid, on a log scale. The solid line is the vapour of S$_2$ to S$_8$ in AGNI before the correction. The circle is the measured boiling point. A pass means that the line goes through it within 1 K, which is too small to see. The dashed line is the curve that AGNI uses when all sulfur stays S$_2$. It reaches 1 atm only at 883 K.

??? info "Test details"
    - Reference: 717.824 K at 1 atm, Riddle et al. (1973), Table 6 on p. 42 of the text of the scale (Appendix A).
    - Tolerance: absolute 1 K; the limit for the ideal molecules lies 1.0 to 1.5 K above the boiling point.
    - Test id: `tests/integration/test_integration_agni_sulfur_vapour.py::test_boiling_point_of_sulfur`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_integration_agni_sulfur_vapour.py --validation-plots`

## Molecules over liquid sulfur

**Why this check exists.** The boiling point tests the total pressure. It does not show which molecules make up the vapour.

**What it tests.** At 473, 523, 573, 623 and 673 K the test compares the pressures of S$_6$, S$_7$ and S$_8$ over the liquid with measured values. All 15 values must agree to 10 %.

**How we know the right answer.** Detry et al. (1967) measured the shares of the molecules with a mass spectrometer. They multiplied the shares by an older measurement of the total pressure.

**Why it matters.** These 3 molecules hold 95 to 99 % of the vapour over the liquid, so they decide how much sulfur a cloud layer keeps.

**Known limit.** The same paper gives 24 to 36 % more S$_2$ than AGNI, and its S$_3$ to S$_5$ differ by up to 42 %. These 4 molecules hold at most 5 % of this vapour. The measured vapour densities that CALLIOPE checks support the constants of AGNI.

![Pressures of S6, S7 and S8 over liquid sulfur against temperature](../../assets/validation/atmos_clim_sulfur_over_liquid.svg#only-light){ width="80%" }
![Pressures of S6, S7 and S8 over liquid sulfur against temperature](../../assets/validation/atmos_clim_sulfur_over_liquid_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the temperature. The top panel shows the pressure of each molecule over the liquid, on a log scale: lines for AGNI and symbols for the measurement. The bottom panel shows AGNI divided by the measurement, minus 1. A pass means that all symbols lie between the dotted lines at -10 and +10 %.

??? info "Test details"
    - Reference: Detry et al. (1967), Table 1, p. 317.
    - Tolerance: relative 10 % for each of the 15 values; the largest difference is below 8 %.
    - Test id: `tests/integration/test_integration_agni_sulfur_vapour.py::test_molecules_over_liquid_sulfur`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_integration_agni_sulfur_vapour.py --validation-plots`

## Molecules against FastChem

**Why this check exists.** AGNI finds the pressures of the 7 molecules with its own iterative solver. A fault in that solver, such as a wrong power $k/2$, gives a wrong mixture without an error message.

**What it tests.** The test takes the 50 levels of a solved column of 900 bar with 58 % S$_2$. It gives AGNI's solver the equilibrium constants of FastChem, and compares the molecules with those that FastChem found. The test makes the weights of the atoms and the change to pascal itself. The [comparison of the constants with CALLIOPE](#agni-and-calliope-hold-the-same-constants) checks AGNI's own change to pascal.

**How we know the right answer.** FastChem is a separate code for chemical equilibrium that many atmosphere models use. It ran once on these levels with a gas of sulfur and helium. Both sides use the JANAF tables here, so the test compares the 2 solvers and not the 2 sets of constants.

**Why it matters.** The split feeds every other quantity on this page.

![Share of the sulfur atoms in S2, S4, S6 and S8 against pressure](../../assets/validation/atmos_clim_sulfur_fastchem.svg#only-light){ width="80%" }
![Share of the sulfur atoms in S2, S4, S6 and S8 against pressure](../../assets/validation/atmos_clim_sulfur_fastchem_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The y-axis is the pressure, with the top of the atmosphere at the top. The x-axis is the share of the sulfur atoms in each molecule. Lines are AGNI's solver and circles are FastChem, shown at every third level. A pass means that the circles lie on their lines. The molecules S$_3$, S$_5$ and S$_7$ are tested too, but not shown.

??? info "Test details"
    - Reference: FastChem 3.1, commit cf931e7, stored with its constants in `tests/validation/data/sulfur_vapour/`.
    - Tolerance: relative 1 % on $n$, absolute 0.01 on each share.
    - Wrong rule: the constants of Rau et al. (1973)[^cite-rau1973], which AGNI uses in a run, change the share of S$_2$ by more than 0.05 on some levels.
    - Test id: `tests/integration/test_integration_agni_sulfur_vapour.py::test_split_agrees_with_fastchem`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_integration_agni_sulfur_vapour.py --validation-plots`

## Temperature of rising gas

**Why this check exists.** Rising gas expands and cools. When S$_2$ joins into larger molecules, it releases heat and the gas cools more slowly. 3 effects act together: fewer molecules, a change of their number with temperature, and the heat of the reaction. Code that misses 1 of them still runs and gives a smooth column.

**What it tests.** The test takes 8 states from 600 to 1700 K and from 0.05 to 4300 bar. It compares AGNI's temperature gradient, $\nabla = \mathrm{d}\ln T / \mathrm{d}\ln P$, with a reference. A second comparison checks the formula of the gradient against the NASA code CEA.

**How we know the right answer.** Rising gas keeps its entropy when it exchanges no heat, moves slowly and stays in chemical equilibrium. The first reference is separate code. It calculates the entropy of the mixture and searches the gradient that keeps it constant.

The second reference is CEA. It has other constants for the molecules, and AGNI cannot take them. So separate code evaluates $\nabla = R n \delta / C$ with the constants of CEA:

- $R$ is the gas constant.
- $\delta = 1 + \mathrm{d}\ln n / \mathrm{d}\ln T$, at constant pressure, says how strongly the density falls as the gas warms. It is 1 without reactions.
- $C$ is the heat capacity for each mole of the model gas, with the heat of the reactions.

The first comparison then ties AGNI to the same code.

**Why it matters.** This gradient sets how warm the upper atmosphere is, and so how much heat the planet loses.

![Temperature gradient of rising sulfur gas against temperature and against NASA CEA](../../assets/validation/atmos_clim_sulfur_adiabat.svg#only-light){ width="100%" }
![Temperature gradient of rising sulfur gas against temperature and against NASA CEA](../../assets/validation/atmos_clim_sulfur_adiabat_dark.svg#only-dark){ width="100%" }

**How to read the plot.** Left: $\nabla$ at 2 bar against temperature, for 58 % S$_2$. The other 42 % is a gas with a heat capacity of 35 J K$^{-1}$ mol$^{-1}$. The line is AGNI and the circles keep the entropy constant; a pass means that they lie on the line. The dashed line is the value at 900 K if all sulfur stays S$_2$. Near 900 K, where many S$_8$ molecules form, the right gradient is less than a third of it. Right: the formula with the constants of CEA against CEA itself for the 8 states, without AGNI. A pass means that the squares lie on the line of equal values.

??? info "Test details"
    - Reference: entropy of an ideal reacting mixture; NASA CEA, commit 7640d8f, stored in `tests/validation/data/sulfur_vapour/`.
    - Tolerance: relative 1e-4 against constant entropy; relative 0.5 % against NASA CEA.
    - Wrong rules: at 900 K and 2 bar the right gradient is 0.068. S$_2$ alone gives 0.23, and the formula without $\delta$ gives 0.02.
    - Test id: `tests/integration/test_integration_agni_sulfur_vapour.py::test_adiabat_of_reacting_sulfur_vapour`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_integration_agni_sulfur_vapour.py --validation-plots`

## Sulfur that stays in a cloud layer

**Why this check exists.** AGNI stores the sulfur of a layer as S$_2$ of the model gas. The vapour pressure limits the true molecules. AGNI must convert between the 2, and a mistake removes too much or too little sulfur.

**What it tests.** For 5 states from 450 to 1200 K, the test counts the molecules in the gas that AGNI leaves after the rain. Their pressures must add up to the vapour pressure. The same must hold at the ground, where the other gases keep their pressure and the surface pressure falls by the sulfur that rains out.

**How we know the right answer.** Gas over its own liquid has the vapour pressure, whatever molecules it holds. The count uses separate code that does not know the liquid.

**Why it matters.** This limit sets the sulfur above the clouds, and the rain on the ground lowers the surface pressure.

![Largest share of sulfur in the gas against temperature at 5 pressures](../../assets/validation/atmos_clim_sulfur_cloud.svg#only-light){ width="80%" }
![Largest share of sulfur in the gas against temperature at 5 pressures](../../assets/validation/atmos_clim_sulfur_cloud_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the temperature and the y-axis the largest share of sulfur that the model gas can hold, on a log scale. Each line is 1 pressure in AGNI. The circles are the separate count at the 5 tested states, and a pass means that they lie on their lines. A share of 1 means that no sulfur can condense.

??? info "Test details"
    - Reference: vapour pressure of sulfur and count of the molecules by bisection.
    - Tolerance: relative 1e-6 on the pressure of the vapour, aloft and at the ground.
    - Wrong rules: at 600 K and 1 bar the right share is 0.341. The curve of S$_2$ alone gives 0.0007, and a ratio of the 2 pressures without the other gases gives 0.45.
    - Test id: `tests/integration/test_integration_agni_sulfur_vapour.py::test_sulfur_that_stays_in_a_cloud_layer`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_integration_agni_sulfur_vapour.py --validation-plots`

## Water clouds in sulfur gas

**Why this check exists.** When sulfur forms larger molecules, the same atoms make fewer molecules. Each molecule of water then has a larger part of the total pressure, and water condenses at a higher temperature.

**What it tests.** The test cools a gas of 70 % water and 30 % S$_2$ from 3 surface temperatures and lets water rain out. At 9 levels, the true pressure of the water that stays must be its saturation pressure. The condensation of sulfur is switched off in this test. At these temperatures nearly all sulfur would rain out, and no larger molecules would be left to test.

**How we know the right answer.** Water vapour over liquid water or ice has the saturation pressure. Separate code calculates $n$.

**Why it matters.** Rain removes water from the upper atmosphere, and water vapour absorbs the heat that the planet sends out.

![Pressure of water after rain in sulfur gas against temperature](../../assets/validation/atmos_clim_sulfur_water.svg#only-light){ width="80%" }
![Pressure of water after rain in sulfur gas against temperature](../../assets/validation/atmos_clim_sulfur_water_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the temperature and the y-axis the pressure of water, on a log scale. The line is the saturation pressure of water. The circles are the true pressure $x P / n$ after the rain, with $x$ the share of water in the model gas and $P$ the total pressure. A pass means that they lie on the line. The crosses are $x P$, the pressure of water if all sulfur stayed S$_2$.

??? info "Test details"
    - Reference: saturation pressure of water in AGNI.
    - Tolerance: relative 1e-6.
    - Test id: `tests/integration/test_integration_agni_sulfur_vapour.py::test_water_condenses_at_its_true_pressure_in_sulfur_gas`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_integration_agni_sulfur_vapour.py --validation-plots`

## Height of the column

**Why this check exists.** Fewer and heavier molecules make the gas denser, so the atmosphere is thinner in height. The height sets the radius that a transit shows.

**What it tests.** AGNI integrates the height of a column of 58 % S$_2$ and 42 % N$_2$ at 900 K, with 100 bar at the ground and without rain. The test integrates the same column with separate code.

**How we know the right answer.** In a gas at rest, the thickness of a layer is $n R T\, \Delta P / (\mu g P)$. Here $R$ is the gas constant, $\Delta P$ the pressure difference across the layer, $\mu$ the mean molar mass of the model gas and $g$ the gravity.

**Why it matters.** The transit radius and the escape radius follow from these heights.

![Pressure against height in a column of sulfur gas at 900 K](../../assets/validation/atmos_clim_sulfur_height.svg#only-light){ width="80%" }
![Pressure against height in a column of sulfur gas at 900 K](../../assets/validation/atmos_clim_sulfur_height_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the height above the ground and the y-axis the pressure, which falls upwards. The solid line is AGNI with S$_2$ to S$_8$ and the circles are the separate count. A pass means that the circles lie on the solid line. The dashed line is AGNI with S$_2$ alone: that column is more than 15 % too thick.

??? info "Test details"
    - Reference: hydrostatic equation with the number of molecules from separate code.
    - Tolerance: relative 1e-6 at each level.
    - Test id: `tests/integration/test_integration_agni_sulfur_vapour.py::test_height_of_a_column_follows_the_number_of_molecules`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_integration_agni_sulfur_vapour.py --validation-plots`

## A solved column

**Why this check exists.** The checks above test 1 equation at a time. In a run, AGNI must bring them together: it searches the temperatures at which every layer passes the same heat flux.

**What it tests.** The test solves the atmosphere of a sulfur-rich planet of 1 Earth mass, with Rayleigh scattering, for 4 states of the ground: 500 to 1500 bar, 1700 or 1800 K and 22 to 58 % S$_2$. Each state is solved from 2 first guesses. At all pressures of 0.1 bar and above, the temperature of all 8 columns must agree with the adiabat of the reacting gas to 1 %. The plot shows the column of 900 bar.

**How we know the right answer.** Strong convection keeps the temperature close to the adiabat. The reference integrates the adiabat upwards from the second layer with separate code. The first layer has its own rule: the ground limits the size of the eddies there, so the temperature falls faster.

**Why it matters.** The adiabat links the ground to the layers that send light to space. In the column of 900 bar, the gas at 0.1 bar is more than 300 K hotter than on an adiabat with S$_2$ alone.

**Known limit.** At pressures below 0.1 bar the gas is thin and convection needs a steeper gradient. The column is colder than the adiabat there, and the test sets no limit for these layers.

![Temperature against pressure in a solved column of a sulfur-rich atmosphere](../../assets/validation/atmos_clim_sulfur_column.svg#only-light){ width="80%" }
![Temperature against pressure in a solved column of a sulfur-rich atmosphere](../../assets/validation/atmos_clim_sulfur_column_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the temperature and the y-axis the pressure, with the ground at the bottom. The solid line is the column that AGNI solved. The circles are the separate adiabat. A pass means that the circles lie within 1 % of the line. The dashed line is an adiabat with S$_2$ alone and a constant heat capacity, $T \propto P^{0.232}$.

??? info "Test details"
    - Reference: adiabat of the reacting gas, integrated by separate code. AGNI supplies the heat capacities of the other gases.
    - Tolerance: relative 1 % on the temperature; 1e-4 on $n$, on its change with temperature and on the heat capacity of the vapour at each level.
    - Test id: `tests/integration/test_slow_agni_sulfur_columns.py::test_solved_column_follows_the_adiabat_of_the_reacting_gas`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_slow_agni_sulfur_columns.py --validation-plots`

## The heat loss does not depend on the first guess

**Why this check exists.** AGNI searches the temperature profile from a first guess. The answer must not depend on that guess.

**What it tests.** AGNI solves the 4 ground states of the section above, each from a colder and from a hotter first guess.

**How we know the right answer.** Both solves describe the same atmosphere, so they must give the same heat loss.

**Why it matters.** The heat loss sets how fast the planet cools.

This check has no plot, because it compares 4 pairs of numbers.

??? info "Test details"
    - Reference: the solve from the other first guess.
    - Tolerance: 1 W m$^{-2}$ plus 0.5 %.
    - Test id: `tests/integration/test_slow_agni_sulfur_columns.py::test_heat_loss_does_not_depend_on_the_start`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_sulfur_columns.py`

## Only S$_2$ absorbs light { #only-s2-absorbs-light }

**Why this check exists.** S$_3$ to S$_8$ have no line list, so only the atoms that are left in S$_2$ may absorb.

**What it tests.** The test takes each solved column and keeps its temperatures, densities and layer masses. It switches the setting off and lowers the S$_2$ by hand to the part that is left as S$_2$. Then it calculates the light again.

**How we know the right answer.** Both columns hold the same amount of absorbing gas, so their fluxes must agree.

**Why it matters.** Absorption by atoms that are in S$_3$ to S$_8$ would lower the heat loss.

This check has no plot, because the 2 sets of fluxes are equal to rounding.

??? info "Test details"
    - Reference: the same column with the setting off and the S$_2$ lowered by hand.
    - Tolerance: the flux in each spectral band changes by at most 1e-6 of the largest flux.
    - Test id: `tests/integration/test_slow_agni_sulfur_columns.py::test_only_the_atoms_in_s2_absorb`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_sulfur_columns.py`

## AGNI and CALLIOPE hold the same constants

**Why this check exists.** The outgassing and the atmosphere must split the sulfur in the same way.

**What it tests.** The test compares the constants of Rau et al. (1973)[^cite-rau1973] in both codes. It also compares the equilibrium constants at 5 temperatures, after the change to pascal in AGNI and to bar in CALLIOPE.

**How we know the right answer.** Each code holds its own copy of the same table, so the 2 copies must agree.

**Why it matters.** A run stops if CALLIOPE and AGNI give a different $n$ at the surface.

This check has no plot, because it compares 2 sets of numbers that must be equal.

??? info "Test details"
    - Reference: `calliope.sulfur`.
    - Tolerance: relative 1e-14 on the constants; 1e-10 on the logarithms of the equilibrium constants.
    - Test id: `tests/integration/test_integration_agni_sulfur_vapour.py::test_agni_and_calliope_hold_the_same_constants`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_integration_agni_sulfur_vapour.py::test_agni_and_calliope_hold_the_same_constants`

[^cite-chase1998]: M. W. Chase, *[NIST-JANAF Thermochemical Tables, 4th edition](https://janaf.nist.gov/)*, Journal of Physical and Chemical Reference Data Monograph 9, 1998.
[^cite-gordon1994]: S. Gordon, B. J. McBride, *[Computer program for calculation of complex chemical equilibrium compositions and applications. Part 1: Analysis](https://ntrs.nasa.gov/citations/19950013764)*, NASA Reference Publication 1311, 1994.
[^cite-detry1967]: D. Detry, J. Drowart, P. Goldfinger, H. Keller, H. Rickert, *[Zur Thermodynamik von Schwefeldampf](https://doi.org/10.1524/zpch.1967.55.5_6.314)*, Zeitschrift für Physikalische Chemie, 55, 314-319, 1967.
[^cite-peng2001]: D.-Y. Peng, J. Zhao, *[Representation of the vapour pressures of sulfur](https://doi.org/10.1006/jcht.2001.0835)*, The Journal of Chemical Thermodynamics, 33, 1121-1131, 2001.
[^cite-rau1973]: H. Rau, T. R. N. Kutty, J. R. F. Guedes de Carvalho, *[Thermodynamics of sulphur vapour](https://doi.org/10.1016/S0021-9614(73)80045-X)*, The Journal of Chemical Thermodynamics, 5, 833-844, 1973.
[^cite-riddle1973]: J. L. Riddle, G. T. Furukawa, H. H. Plumb, *[Platinum resistance thermometry](https://doi.org/10.6028/NBS.MONO.126)*, National Bureau of Standards Monograph 126, 1973.
[^cite-stock2018]: J. W. Stock, D. Kitzmann, A. B. C. Patzer, E. Sedlmayr, *[FastChem: A computer program for efficient complex chemical equilibrium calculations in the neutral/ionized gas phase with applications to stellar and planetary atmospheres](https://doi.org/10.1093/mnras/sty1531)*, Monthly Notices of the Royal Astronomical Society, 479, 865-874, 2018. [SciX](https://scixplorer.org/abs/2018MNRAS.479..865S/abstract).
