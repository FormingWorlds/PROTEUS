# Validation: the pressure of the gas on the mantle

## What this page checks

A magma ocean releases gas as it freezes. The extra weight raises the mantle pressure and changes the temperature at the top of the mantle, the ground temperature (`T_magma`). With `interior_struct.zalmoxis.gas_pressure = "last_solve"` (default), the mantle keeps the pressures from the last calculation by the Zalmoxis structure solver. With [`"follow"`](../../Explanations/model.md#the-gas-between-2-structure-solves), the Aragog interior solver adds the change in surface pressure between structure solves.

Validation checks whether a result agrees with a known answer to a stated tolerance. The first 3 tests use new structure solves, rock tables and a stored run.

## Source under test

`src/proteus/interior_struct/gas_pressure.py` decides which surface pressure the mantle follows and checks the result at every step. Zalmoxis writes the surface pressure of a solve into the last line of `zalmoxis_output.dat`. `src/proteus/interior_energetics/aragog.py` gives both to Aragog, which adds the change to each pressure.

## Reference-pinned tests

| Test ID | Reference | What is pinned |
|---|---|---|
| `test_slow_gas_pressure::test_the_followed_pressure_is_that_of_a_new_structure_solve` | Hydrostatic balance, Seager et al. (2007)[^cite-seager2007] | Pressures for +1, +5, +10 and -5 kbar against 4 new Zalmoxis solves: 5 % of the change at 100 kbar below the surface, 20 % at 320 kbar |
| `test_slow_gas_pressure::test_the_rock_takes_the_enthalpy_and_the_temperature_of_the_table` | PALEOS tables of pressure and entropy | Temperature of the top cell within 10$^{-6}$ K, warming of each cell within 1 %, enthalpy that the pressure adds within 0.3 % |
| `test_slow_gas_pressure::test_the_ground_jumps_of_a_coupled_run_are_those_of_the_followed_pressure` | A stored coupled run with `"last_solve"` | 5 jumps of the ground temperature within 2.5 %, change of the pressure at the base of the mantle within 10 mbar |

The [Aragog test](https://proteus-framework.org/aragog/Validation/gas_pressure.html) uses rock with constant properties. The separate [cooling time comparison](#the-cooling-time-with-large-and-small-steps) reads stored output tables. It runs no solver and has no `reference_pinned` marker.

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

**Why this check exists.** Gas released as the mantle freezes adds weight at the surface. With `"last_solve"`, the mantle feels that extra weight only at the next structure solve. The test measures the effect of this delay on the cooling time. This comparison uses 8 stored histories. It runs no solver, so it cannot detect a change in the current pressure calculation.

**What it tests.** The step in the table is the threshold for a structure solve, `interior_struct.zalmoxis.update_dphi_abs`. A value of 0.02 means a change of 2 percentage points in the mantle melt fraction. A time step can carry the melt fraction past that threshold. Other conditions can trigger a solve sooner.

- Thick atmosphere, 4.8 Earth masses, surface pressure about 69 to 127 kbar between 60 % and 28 % melt.
- Thin atmosphere, 0.7 Earth masses, surface pressure about 2.2 to 3.4 kbar between 60 % and 15 % melt.

The test compares the ages at which the melt fraction first falls to each target, from 60 % downwards in intervals of 0.5 percentage points. Age starts at the beginning of each run, so the difference includes any delay before 60 % melt. For each target the test divides the age difference by the reference age. It takes the mean of these signed percentages over 5 consecutive targets, a window of 2 percentage points in melt fraction.

The heat interval starts at 60 % melt and ends at the final target. Heat is positive from the core into the mantle. The heat difference is $100(Q/Q_{\rm ref}-1)$ in percent, where $Q$ is the signed heat through the core-mantle boundary in joules. A positive difference means that more heat left the core.

With `"follow"`, the absolute mean age difference must stay below 0.5 % in every window. At step 0.02, the absolute difference in heat through the boundary must also stay below 1 %.

**How we know the right answer.** For each planet, the reference is the run with `"follow"` at the smallest available threshold, 0.01. This measures sensitivity to the threshold. The comparison with `"last_solve"` changes the pressure rule as well. The reference itself has a finite time step.

**Why it matters.** A delay in cooling changes how long the planet can lose gas while its mantle stays molten.

![Age differences for two planets and two melt thresholds](../../assets/validation/interior_struct_gas_pressure_runs.svg#only-light)
![Age differences for two planets and two melt thresholds](../../assets/validation/interior_struct_gas_pressure_runs_dark.svg#only-dark)

**How to read the plot.** Melt decreases from left to right. Each point lies at the lower end of its window. The first 2 panels show the thick atmosphere at thresholds of 2 and 5 percentage points. The third shows the thin atmosphere at 2 points. The vertical axis, `Age error`, gives the mean age difference in percent. Positive values mean later cooling. The solid line (`"follow"`) must stay in the band from -0.5 % to +0.5 %. The test also checks the largest absolute differences on the dashed line (`"last_solve"`).

The table gives the largest absolute mean age difference over the windows and the signed heat difference at the final target.

| Atmosphere | Step | Age, `"follow"` | Age, `"last_solve"` | Heat, `"follow"` | Heat, `"last_solve"` |
|---|---:|---:|---:|---:|---:|
| Thick | 0.02 | 0.0351 % | 0.8040 % | -0.3097 % | +1.0668 % |
| Thick | 0.05 | 0.0380 % | 1.6380 % | -0.8878 % | +1.9956 % |
| Thin | 0.02 | 0.2705 % | 0.1732 % | -0.0671 % | -0.6117 % |

With the thin atmosphere, `"follow"` gives a larger age difference and a smaller absolute heat difference than `"last_solve"`. With the thick atmosphere and `"last_solve"`, **the delay still grows at 28 % melt**. At step 0.02 the mean delay rises from 0.793 % to 0.804 % in the last 2 windows.

**Change in core heat content.** The core also changes its heat content when a structure solve compresses or expands it at constant entropy. In the thick reference run, $3.069 \times 10^{29}$ J leave through the boundary and structure updates add $3.269 \times 10^{29}$ J. The change in core heat content after subtraction of internal sources is only $1.998 \times 10^{28}$ J. A small change in either large term can therefore give a large percentage change in the difference.

At 0.02 the structure term increases by 2.71 % with `"follow"` and 3.62 % with `"last_solve"`. The corresponding increases in the net change of core heat content are 49.17 % and 42.91 %. At 0.05 they reach 243.09 % and 209.47 %. Both rules show sensitivity to the interval between structure solves. The 1 % limit applies only to heat through the boundary.

With the thick atmosphere at 0.02, the top of the core is 4.9 K (`"follow"`) or 5.5 K (`"last_solve"`) cooler than the 0.01 reference at 60 % melt and 2.5 K or 2.8 K cooler on the final row (all below 0.07 %), while the final difference for the thin atmosphere is below 0.5 K.

**Known limits.** The histories use the PALEOS mantle melting curve, a flat liquidus, `interior_energetics.aragog.rheology.enabled = false` and `outgas.calliope.melt_oxygen = "none"`. The comparison cannot establish the delay below 28 % melt for the thick atmosphere or predict the delay with another melting curve.

In the thin atmosphere the mean drop in melt fraction between successful solves is 1.41 percentage points in the reference run and 2.42 points for both rules at 0.02. Only 65 rows of the reference lie between the targets at 60 % and 15 %. A single time step can span 2.35 points in that run and 2.63 points in the other 2 runs. Several targets can fall in one time step. The digits in the table specify the result of linear interpolation. They give no estimate of the physical accuracy.

??? info "Test details"
    - Reference: the `"follow"` histories at threshold 0.01 in `tests/validation/data/gas_pressure/coupled_steps.npz`.
    - Tolerance: with `"follow"`, less than 0.5 % for the absolute mean age difference in every window and less than 1 % for the absolute heat difference at 0.02. The tolerance for each entry in the table is 0.00005 percentage points.
    - With the thick atmosphere and `"last_solve"` at 0.02 the penultimate delay must be 0.793 % to a tolerance of 0.0005 percentage points. The last window must have the largest delay and exceed the preceding one. At 0.05 the peak must exceed 1 %.
    - Test id: `tests/interior_struct/test_gas_pressure_runs.py::test_cooling_time_and_core_heat_against_the_finer_melt_step`
    - Command: `pytest tests/interior_struct/test_gas_pressure_runs.py --validation-plots`

    **How to repeat the comparison.**

    1. Use `thick_atmosphere.toml` and `thin_atmosphere.toml` beside the archive. Compare runs within each set because the example inputs are rounded to 2 significant digits and a repeat can give different ages from the stored histories calculated with unrounded inputs. Set `interior_struct.zalmoxis.gas_pressure` and `interior_struct.zalmoxis.update_dphi_abs` as in the table. Give each run its own output path. Repeat the coupled runs after changes to the structure or the pressure rule.
    2. The file `coupled_sources.json` lists the revisions, package versions, numerical settings, column units and SHA-256 digests of the rounded examples and raw histories. Each array in `coupled_steps.npz` holds the positive-age rows of one `runtime_helpfile.csv`. The name gives the atmosphere, pressure rule and threshold in percentage points.
    3. Require increasing `Time` in years and an initial `Phi_global` above 0.60. For each target, find the first row at or below it. Interpolate the age linearly between that row and the row immediately before it, even if the melt fraction later rises.
    4. Sum `step_dE_F_cmb_J` cumulatively in joules. Interpolate the sum at each target age and subtract its value at 60 % melt. This assumes constant mean power during each time step. The test compares every age and heat with `coupled_runs.csv`.
    5. For the core budget, subtract `step_dE_struct_core_J` from `step_dE_core_J` before interpolation. Add each structure term in full if its solve falls inside the interval. The solve occurs at the start of the step, on the preceding row.

[^cite-seager2007]: S. Seager, M. Kuchner, C. A. Hier-Majumder, B. Militzer, *[Mass-radius relationships for solid exoplanets](https://doi.org/10.1086/521346)*, The Astrophysical Journal, 669, 1279-1297, 2007. [SciX](https://scixplorer.org/abs/2007ApJ...669.1279S/abstract).
