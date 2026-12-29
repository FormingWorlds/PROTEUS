# Validation: the pressure of the gas on the mantle

## What this page checks

A magma ocean releases gas while it freezes, and the weight of the gas presses the mantle. Zalmoxis computes the pressures of the mantle only at a structure solve. With `interior_struct.zalmoxis.gas_pressure = "follow"`, Aragog moves them between 2 solves by the change of the surface pressure ([The gas between 2 structure solves](../../Explanations/model.md#the-gas-between-2-structure-solves)). This page checks that these pressures and the temperature of the rock are right. A wrong pressure gives a wrong temperature of the ground (the top of the mantle, column `T_magma`), and the planet then cools too fast or too slowly.

Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. Here the right answers are a new structure solve, the tables of the rock and a stored coupled run. The first check of the formula, with a rock of constant properties, is on the [Aragog page](https://proteus-framework.org/aragog/Validation/gas_pressure.html).

## Source under test

`src/proteus/interior_struct/gas_pressure.py` decides which surface pressure the mantle follows and checks the result at every step. Zalmoxis writes the surface pressure of a solve into the last line of `zalmoxis_output.dat`. `src/proteus/interior_energetics/aragog.py` gives both to Aragog, which adds the change to each pressure.

## Reference-pinned tests

| Test ID | Reference | What is pinned |
|---|---|---|
| `test_slow_gas_pressure::test_the_followed_pressure_is_that_of_a_new_structure_solve` | Hydrostatic balance, Seager et al. (2007)[^cite-seager2007] | Pressures for +1, +5, +10 and -5 kbar against 4 new Zalmoxis solves: 5 % of the change at 100 kbar below the surface, 20 % at 320 kbar |
| `test_slow_gas_pressure::test_the_rock_takes_the_enthalpy_and_the_temperature_of_the_table` | PALEOS tables of pressure and entropy | Temperature of the top cell within 10$^{-6}$ K, warming of each cell within 1 %, enthalpy that the pressure adds within 0.3 % |
| `test_slow_gas_pressure::test_the_ground_jumps_of_a_coupled_run_are_those_of_the_followed_pressure` | A stored coupled run with `"last_solve"` | 5 jumps of the ground temperature within 2.5 %, change of the pressure at the base of the mantle within 10 mbar |
| `test_gas_pressure_runs::test_the_cooling_time_does_not_depend_on_the_melt_step` | Coupled runs with a melt step of 0.01 | With `follow`, mean age differences below 0.5 % and net core heat differences below 1 % at step 0.02 |

## The pressure of a new structure solve

**Why this check exists.** The formula adds the same pressure at every depth. A shift that is missing, added 2 times or added with a wrong sign would give the mantle a wrong pressure, and with it a wrong temperature and melting point.

**What it tests.** A planet of 4.8 Earth masses with a molten mantle lies under 57 kbar of gas. The surface pressure changes by +1, +5, +10 and -5 kbar. The test compares the pressures that Aragog then uses with those of a new structure solve at the new surface pressure. It compares them for the same piece of rock: at the same mass above it. The difference must be below 5 % of the change at 100 kbar below the surface, and below 20 % at 320 kbar.

**How we know the right answer.** In hydrostatic balance the pressure at a point is the weight of all that lies above it (Seager et al. (2007)[^cite-seager2007], Eqs. 1 and 2). More gas adds its weight at every depth. It also makes the planet a little smaller, and in a smaller planet the same rock weighs more. The new solve holds both effects, and the formula only the first one. The second one follows from the radii of the 2 solves. A layer of rock at the radius $r$ that sinks by the fraction $\varepsilon$ of $r$ presses harder by the fraction $4\varepsilon$, because its weight per area goes with $1/r^4$. The pressure that the formula misses is therefore

$$
\Delta P_\mathrm{missed} = \int 4\,\varepsilon\,\mathrm{d}P ,
$$

from the surface down to the layer, with the pressure $P$ before the change. The test also demands that the difference has this size within a tenth.

**Why it matters.** The pressure sets the temperature of the rock at its entropy, and the temperatures at which it freezes and melts.

![Change of the mantle pressure in units of the change of the surface pressure, against depth](../../assets/validation/interior_struct_gas_pressure_new_solve.svg#only-light){ width="80%" }
![Change of the mantle pressure in units of the change of the surface pressure, against depth](../../assets/validation/interior_struct_gas_pressure_new_solve_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The vertical axis is the pressure of the rock minus the surface pressure, both before the change, in kbar, so the surface is at the top. The horizontal axis is the change of the pressure of the rock, divided by the change of the surface pressure. The dashed line at 1 is `"follow"`: the same change at every depth. The marks are the new structure solves, one colour for each change. The thin lines are the integral above, divided by the change of the surface pressure, plus 1. A pass means that the marks lie on the thin lines, and near the surface also close to the dashed line. Deeper in the planet the marks show how the error grows. The test compares the numbers at 100 and 320 kbar, at the top of the plot.

**Known limit.** The formula misses the contraction of the planet. At 100 kbar below the surface this is 3.8 to 3.9 % of the change, and at 320 kbar 11 %. At the core-mantle boundary, 6,340 kbar below the surface, it is 104 to 106 %: the pressure there rises by 2 times the change of the gas, and `"follow"` gives it 1 time. The next structure solve removes this error. The core keeps the pressure of the last solve.

??? info "Test details"
    - Reference: Seager et al. (2007), Eqs. 1 and 2, solved by Zalmoxis with the PALEOS MgSiO$_3$ tables.
    - Tolerance: 5 % of the change at 100 kbar and 20 % at 320 kbar below the surface. The difference has the sign and, within 10 %, the size of the integral of $4\varepsilon$. Each solve must also lie on its stored curve in `tests/validation/data/gas_pressure/new_solves.csv`, within 0.003 kbar at the surface and up to 0.1 kbar at the base of the mantle.
    - The plot shows the stored curves, because solves on Linux and macOS differ by up to 0.035 kbar at the base of the mantle.
    - Test id: `tests/interior_struct/test_slow_gas_pressure.py::test_the_followed_pressure_is_that_of_a_new_structure_solve` (slow tier)
    - Command: `pytest -m reference_pinned tests/interior_struct/test_slow_gas_pressure.py --validation-plots`

## The temperature and the enthalpy of the pressed rock

**Why this check exists.** The code could move the pressure and keep the old temperature. It could also count the enthalpy that the pressure adds as heat, and then the entropy of the rock would rise. In both cases the mantle would cool at a wrong rate.

**What it tests.** The same planet gets 10 kbar more and 5 kbar less gas between 2 structure solves. The entropy of the rock stays. The temperature that Aragog uses for its heat flow must then be that of the table at the new pressure: within 10$^{-6}$ K in the top cell, and in each cell a change within 1 % of that of the table. The enthalpy that the pressure adds at this entropy must be right within 0.3 % in the output column `step_dE_compression_J` [J], and negative when gas is lost.

**How we know the right answer.** The PALEOS tables give the temperature and the density $\rho$ [kg/m$^3$] of the rock at each pressure $P$ [Pa] and entropy. Near the melting point Aragog blends the tables of the melt and of the crystals. Its temperature can then differ from that of the melt table by up to 3.7 K, before and after the change alike, so the test compares the change. Rock that is pressed without a flow of heat keeps its entropy. Its enthalpy, the energy plus pressure times volume, rises by $\int \mathrm{d}P/\rho$ for each kilogram. The test adds this up over the cells with 5 densities for each cell, and the code with its own rule.

**Why it matters.** The temperature of the uppermost rock decides how much heat the planet radiates.

![Change of the temperature of the rock against its pressure](../../assets/validation/interior_struct_gas_pressure_rock.svg#only-light){ width="80%" }
![Change of the temperature of the rock against its pressure](../../assets/validation/interior_struct_gas_pressure_rock_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the pressure of the rock before the change in GPa, on a logarithmic scale, with the surface on the left. The vertical axis is the change of its temperature in K. The lines are the tables. The marks are some of the Aragog cells; the test checks all of them. A pass means that the marks lie on the lines. The temperature changes most near the surface, because the rock is least dense there.

??? info "Test details"
    - Reference: the tables of temperature and density at pressure and entropy that PROTEUS writes from PALEOS.
    - Tolerance: 10$^{-6}$ K for the top cell and 1 % of the temperature change in each cell; 0.3 % for the enthalpy; its sign is the sign of the change.
    - Test id: `tests/interior_struct/test_slow_gas_pressure.py::test_the_rock_takes_the_enthalpy_and_the_temperature_of_the_table` (slow tier)
    - Command: `pytest -m reference_pinned tests/interior_struct/test_slow_gas_pressure.py --validation-plots`

## The jumps of the ground temperature in a coupled run

**Why this check exists.** The formula needs the surface pressure that the last structure solve used. The output table holds 2 surface pressures close to a solve: that of the solve, and that of the row after it. With the wrong one, the mantle would miss a part of the gas.

**What it tests.** In a coupled run with `"last_solve"`, the mantle feels at once all the gas of the last 5 % of melt in the first row after a structure solve. In the run of this test PROTEUS takes a very short step there, so the ground has no time to cool, and its temperature jumps up. The test takes 5 such jumps, between 95 and 74 % melt. From the state before each jump it computes the rise with `"follow"`. The 2 must agree within 2.5 %. The pressure at the base of the mantle must rise by the change of the gas since the solve, within 10 mbar.

**How we know the right answer.** The coupled run is the reference. Its jump comes from a full structure solve and not from the formula. The run took its steps with Aragog, Zalmoxis, CALLIOPE and AGNI.

**Why it matters.** The jump is 10 to 15 K, or 3.7 to 3.9 K for each kbar. With `"follow"` the ground gets this warming while the gas comes out, and not in 1 step.

![5 jumps of the ground temperature against the melt fraction: coupled run, follow, and a mantle that was solved with the gas of the next row](../../assets/validation/interior_struct_gas_pressure_jumps.svg#only-light){ width="80%" }
![5 jumps of the ground temperature against the melt fraction: coupled run, follow, and a mantle that was solved with the gas of the next row](../../assets/validation/interior_struct_gas_pressure_jumps_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the melt fraction at the jump in percent; time runs to the right. The vertical axis is the height of the jump in K. The circles are the coupled run and the crosses the formula. A pass means that each cross lies in its circle. The triangles (`mantle 1 row later`) are the formula for a mantle whose last solve took the gas of the row after it. They must miss by more than 5 %. This shows that the mantle of the coupled run held the gas of the solve, as the formula says.

**Known limit.** The ground does not show a reference pressure that is too high. The moved pressures are then too low, and near the top the code holds them at the surface pressure of the row. With the gas of the row after the solve as the reference, the ground is therefore the same, and the base of the mantle misses 320 to 710 bar. The test therefore checks the base too. It takes single pressure changes, not a coupled run with `"follow"`.

??? info "Test details"
    - Reference: 5 rows of a coupled run of a planet of 4.8 Earth masses, `tests/validation/data/gas_pressure/ground_jumps.csv`.
    - Tolerance: 2.5 % for each jump and 10 mbar for the pressure change at the base. A mantle that held the gas of the row after the solve must miss each jump by more than 5 %, and a file that names this gas must miss the pressure at the base by more than 300 bar.
    - Test id: `tests/interior_struct/test_slow_gas_pressure.py::test_the_ground_jumps_of_a_coupled_run_are_those_of_the_followed_pressure` (slow tier)
    - Command: `pytest -m reference_pinned tests/interior_struct/test_slow_gas_pressure.py --validation-plots`

## The cooling time with large and small steps

**Why this check exists.** As gas collects above a magma ocean, its weight increases the pressure in the mantle. With `"last_solve"`, the mantle feels that change only at the next structure solve. If that interval grows, the delay in cooling can grow too.

**What it tests.** The 8 stored runs cover 2 planets. On the larger planet, with 4.8 Earth masses, the surface pressure ranges from about 69 to 126 kbar. On the smaller planet, with 0.7 Earth masses, it ranges from 2.3 to 3.4 kbar.

The code solves the structure each time the melt fraction changes by `update_dphi_abs`. A step of 0.02 means a change of 2 percentage points. Both comparisons start at 60 % melt. With the thick atmosphere, the runs end at 28 % melt. With the thin atmosphere, they end at 15 %.

**How we know the right answer.** For each planet, the reference run uses `"follow"` with a step of 0.01. The test compares the age at which the melt fraction first falls to each target. It averages the relative age differences at 5 targets spaced 0.005 apart. Each window spans 0.02 in melt fraction. For the net heat that leaves the core, the test integrates the heat flux times the core surface area over the full interval.

**Why it matters.** A delay in cooling changes how long the planet can lose gas while its mantle stays molten.

![Age differences for two planets and two melt steps](../../assets/validation/interior_struct_gas_pressure_runs.svg#only-light)
![Age differences for two planets and two melt steps](../../assets/validation/interior_struct_gas_pressure_runs_dark.svg#only-dark)

**How to read the plot.** From left to right, the melt fraction decreases. Each point marks the lower end of a window. Positive values mean later cooling. The solid line shows `"follow"`, the dashed line shows `"last_solve"` and the band gives the 0.5 % limit for `"follow"`.

| Atmosphere | Step | Largest mean age difference with `"follow"`, absolute | Net core heat difference with `"follow"` |
|---|---:|---:|---:|
| Thick | 0.02 | 0.0351 % | -0.3096 % |
| Thick | 0.05 | 0.0380 % | -0.8894 % |
| Thin | 0.02 | 0.2705 % | -0.0166 % |

With the thick atmosphere and `"last_solve"`, the mean delay reaches 0.804 % at a step of 0.02. **The delay still grows at 28 % melt.** In the last 2 windows, the delay rises from 0.793 % to 0.804 %. At a step of 0.05, the delay reaches 1.638 %.

**Known limit.** The stored runs use the PALEOS mantle melting curve, a flat liquidus and `rheology.enabled = false`. The comparison measures sensitivity to the structure step for these settings. It cannot establish the delay below 28 % melt for the thick atmosphere or predict the delay with another melting curve.

??? info "Test details"
    - Reference: the runs with `update_dphi_abs = 0.01` and `"follow"` in `tests/validation/data/gas_pressure/coupled_runs.csv`.
    - Tolerance: with `"follow"`, less than 0.5 % in mean age difference for every window and less than 1 % in net core heat difference at step 0.02. The test checks the tabulated age differences to half the last decimal place.
    - With the thick atmosphere and `"last_solve"`, the maximum mean delay must match 0.804 % within 0.0005 percentage points at step 0.02. It must exceed 1 % at step 0.05.
    - The test reads the stored histories. Repeat the coupled runs after changes to the structure solve, the mantle pressures or the gas pressure rule.
    - Test id: `tests/interior_struct/test_gas_pressure_runs.py::test_the_cooling_time_does_not_depend_on_the_melt_step`
    - Command: `pytest -m reference_pinned tests/interior_struct/test_gas_pressure_runs.py --validation-plots`

[^cite-seager2007]: S. Seager, M. Kuchner, C. A. Hier-Majumder, B. Militzer, *[Mass-radius relationships for solid exoplanets](https://doi.org/10.1086/521346)*, The Astrophysical Journal, 669, 1279-1297, 2007. [SciX](https://scixplorer.org/abs/2007ApJ...669.1279S/abstract).
