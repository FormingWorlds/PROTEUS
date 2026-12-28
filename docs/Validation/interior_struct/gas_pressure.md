# Validation: the pressure of the gas on the mantle

## What this page checks

A magma ocean releases gas while it freezes, and the weight of the gas presses the mantle. Zalmoxis computes the pressures of the mantle only at a structure solve. With `interior_struct.zalmoxis.gas_pressure = "follow"`, Aragog moves them between 2 solves by the change of the surface pressure ([The gas between 2 structure solves](../../Explanations/model.md#the-gas-between-2-structure-solves)). This page checks that these pressures and the temperature of the rock are right.

Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. Here the right answers are a new structure solve, the tables of the rock and a stored coupled run.

A pressure with a wrong sign, or one that is added 2 times, gives a wrong temperature of the ground. The planet then radiates a wrong amount of heat, and all cooling times are wrong by some percent. Nothing else in the output would show it.

Each case below says why the check exists, what it tests, how we know the right answer and why it matters. Then it shows a plot and the test details. The first check of the formula, with a rock of constant properties, is on the [Aragog page](https://proteus-framework.org/aragog/Validation/gas_pressure.html).

## Source under test

`src/proteus/interior_struct/gas_pressure.py` decides which surface pressure the mantle follows and checks the result at every step. Zalmoxis writes the surface pressure of a solve into the last line of `zalmoxis_output.dat`. `src/proteus/interior_energetics/aragog.py` gives both to Aragog, which adds the change to each pressure.

## Reference-pinned tests

| Test ID | Reference | What is pinned |
|---|---|---|
| `test_slow_gas_pressure::test_the_followed_pressure_is_that_of_a_new_structure_solve` | Hydrostatic balance, Seager et al. (2007)[^cite-seager2007] | Pressures for +1, +5, +10 and -5 kbar against 4 new Zalmoxis solves: 5 % of the change at 100 kbar below the surface, 20 % at 320 kbar |
| `test_slow_gas_pressure::test_the_rock_takes_the_enthalpy_and_the_temperature_of_the_table` | PALEOS tables of pressure and entropy | Temperature of the top cell within 10$^{-6}$ K, warming of each cell within 1 %, enthalpy that the pressure adds within 0.3 % |
| `test_slow_gas_pressure::test_the_ground_jumps_of_a_coupled_run_are_those_of_the_followed_pressure` | A stored coupled run with `"last_solve"` | 5 jumps of the ground temperature within 2.5 % |

## The pressure of a new structure solve

**Why this check exists.** The formula adds the same pressure at every depth. A shift that is missing, added 2 times or added with a wrong sign would give the mantle a wrong pressure, and with it a wrong temperature and melting point.

**What it tests.** A planet of 4.8 Earth masses with a molten mantle lies under 57 kbar of gas. The surface pressure changes by +1, +5, +10 and -5 kbar. The test compares the pressures that Aragog then uses with those of a new structure solve at the new surface pressure. It compares them for the same piece of rock: at the same mass above it. The difference must be below 5 % of the change at 100 kbar below the surface, and below 20 % at 320 kbar.

**How we know the right answer.** In hydrostatic balance the pressure at a point is the weight of all that lies above it (Seager et al. (2007)[^cite-seager2007], Eqs. 1 and 2). More gas adds its weight at every depth. It also makes the planet a little smaller, and in a smaller planet the same rock weighs more. The new solve holds both effects, and the formula only the first one. The second one follows from the radii of the 2 solves. A piece of rock that sinks by the fraction $\varepsilon$ of its radius $r$ weighs more by the fraction $4\varepsilon$, because the weight per area goes with $1/r^4$. The pressure that the formula misses is therefore

$$
\Delta P_\mathrm{missed} = \int 4\,\varepsilon\,\mathrm{d}P ,
$$

from the surface down to the rock. The test also demands that the difference has this size within a tenth.

**Why it matters.** The pressure sets the temperature of the rock at its entropy, and the temperatures at which it freezes and melts.

![Change of the mantle pressure in units of the change of the surface pressure, against depth](../../assets/validation/interior_struct_gas_pressure_new_solve.svg#only-light){ width="80%" }
![Change of the mantle pressure in units of the change of the surface pressure, against depth](../../assets/validation/interior_struct_gas_pressure_new_solve_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The vertical axis is the pressure of the rock minus the surface pressure before the change, so the surface is at the top. The horizontal axis is the change of the pressure of the rock, divided by the change of the surface pressure. The dashed line at 1 is `"follow"`: the same change at every depth. The marks are the new structure solves, one colour for each change. The thin lines are 1 plus the integral above. A pass means that the marks lie on the thin lines, and close to 1 near the surface.

**Known limit.** The formula misses the contraction of the planet. At 100 kbar below the surface this is 3.8 to 3.9 % of the change, and at 320 kbar 11 %. At the core-mantle boundary, 6,460 kbar deep, it is 107 %: the pressure there rises by 2 times the change of the gas, and `"follow"` gives it 1 time. The next structure solve removes this error. The core keeps the pressure of the last solve.

??? info "Test details"
    - Reference: Seager et al. (2007), Eqs. 1 and 2, solved by Zalmoxis with the PALEOS MgSiO$_3$ tables.
    - Tolerance: 5 % of the change at 100 kbar and 20 % at 320 kbar below the surface. The difference has the sign and, within 10 %, the size of the integral of $4\varepsilon$.
    - Test id: `tests/interior_struct/test_slow_gas_pressure.py::test_the_followed_pressure_is_that_of_a_new_structure_solve` (slow tier)
    - Command: `pytest -m reference_pinned tests/interior_struct/test_slow_gas_pressure.py --validation-plots`

## The temperature and the enthalpy of the pressed rock

**Why this check exists.** The code could move the pressure and keep the old temperature. It could also count the enthalpy that the pressure adds as heat, and then the entropy of the rock would rise. In both cases the mantle would cool at a wrong rate.

**What it tests.** The same planet gets 10 kbar more and 5 kbar less gas between 2 structure solves. The entropy of the rock stays. The temperature that Aragog uses for its heat flow must then be that of the table at the new pressure: within 10$^{-6}$ K in the top cell, and in each cell a change within 1 % of that of the table. The enthalpy that the pressure adds at this entropy, in the column `step_dE_compression_J`, must be right within 0.3 %, and negative when gas is lost.

**How we know the right answer.** The PALEOS tables give the temperature and the density $\rho$ of the rock at each pressure and entropy. Near the melting point Aragog blends the tables of the melt and of the crystals. Its temperature can then differ from that of the melt table by up to 3.7 K, before and after the change alike, so the test compares the change. Rock that is pressed without a flow of heat keeps its entropy. Its enthalpy, the energy plus pressure times volume, rises by $\int \mathrm{d}P/\rho$ for each kilogram. The test adds this up over the cells with 5 densities for each cell, and the code with its own rule.

**Why it matters.** The temperature of the uppermost rock decides how much heat the planet radiates.

![Change of the temperature of the rock against its pressure](../../assets/validation/interior_struct_gas_pressure_rock.svg#only-light){ width="80%" }
![Change of the temperature of the rock against its pressure](../../assets/validation/interior_struct_gas_pressure_rock_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the pressure of the rock before the change, with the surface on the left. The vertical axis is the change of its temperature. The lines are the tables, the marks a part of the Aragog cells. A pass means that the marks lie on the lines. The rock near the surface warms most, because it is least dense there.

??? info "Test details"
    - Reference: the tables of temperature and density at pressure and entropy that PROTEUS writes from PALEOS.
    - Tolerance: 10$^{-6}$ K for the top cell and 1 % of the temperature change in each cell; 0.3 % for the enthalpy; its sign is the sign of the change.
    - Test id: `tests/interior_struct/test_slow_gas_pressure.py::test_the_rock_takes_the_enthalpy_and_the_temperature_of_the_table` (slow tier)
    - Command: `pytest -m reference_pinned tests/interior_struct/test_slow_gas_pressure.py --validation-plots`

## The jumps of the ground temperature in a coupled run

**Why this check exists.** The formula needs the surface pressure that the last structure solve used. The output table holds 2 surface pressures close to a solve: that of the solve, and that of the row after it. With the wrong one, the mantle would miss a part of the gas or count a part 2 times.

**What it tests.** In a coupled run with `"last_solve"`, the ground temperature jumps up in the first row after each structure solve. The mantle then feels at once all the gas of the last 5 % of melt. The test takes 5 such jumps, between 95 and 74 % melt. From the state before each jump it computes the rise with `"follow"`. The 2 must agree within 2.5 %.

**How we know the right answer.** The coupled run is the reference. Its jump comes from a full structure solve and not from the formula. The run took its steps with Aragog, Zalmoxis, CALLIOPE and AGNI.

**Why it matters.** The jump is 10 to 15 K, or 3.7 to 3.9 K for each kbar. With `"follow"` the ground warms while the gas comes out, and the jumps are gone.

![5 jumps of the ground temperature: coupled run, follow, and a wrong reference pressure](../../assets/validation/interior_struct_gas_pressure_jumps.svg#only-light){ width="80%" }
![5 jumps of the ground temperature: coupled run, follow, and a wrong reference pressure](../../assets/validation/interior_struct_gas_pressure_jumps_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the melt fraction at the jump; time runs to the right. The vertical axis is the height of the jump. The circles are the coupled run and the crosses the formula. A pass means that each cross lies in its circle. The triangles take the surface pressure of the row after the solve as the reference. They must miss by more than 5 %, which shows that the test finds this fault.

??? info "Test details"
    - Reference: 5 rows of a coupled run of a planet of 4.8 Earth masses, `tests/validation/data/gas_pressure/ground_jumps.csv`.
    - Tolerance: 2.5 % for each jump. The wrong reference pressure must miss each jump by more than 5 %.
    - Test id: `tests/interior_struct/test_slow_gas_pressure.py::test_the_ground_jumps_of_a_coupled_run_are_those_of_the_followed_pressure` (slow tier)
    - Command: `pytest -m reference_pinned tests/interior_struct/test_slow_gas_pressure.py --validation-plots`

[^cite-seager2007]: S. Seager, M. Kuchner, C. A. Hier-Majumder, B. Militzer, *[Mass-radius relationships for solid exoplanets](https://doi.org/10.1086/521346)*, The Astrophysical Journal, 669, 1279-1297, 2007. [SciX](https://scixplorer.org/abs/2007ApJ...669.1279S/abstract).
