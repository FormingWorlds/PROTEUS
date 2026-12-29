# Condensation of sulfur in AGNI

## What this page checks

[AGNI](../../Explanations/model.md#atmosphere-climate-agni-janus) lets S$_2$ gas condense and rain out below 1313 K, the critical temperature of sulfur. This page compares the pressure at which this happens with published tables and measurements. It also takes columns (vertical profiles of an atmosphere) from simulated planets, and checks that the solver finds a solution while a layer cools past the temperatures where condensation could end abruptly:

- 717 K, where the gas data end;
- 1313 K, the critical temperature;
- 1263 to 1313 K, the range in which AGNI fades condensation out (the *fade*).

A wrong pressure puts the sulfur cloud at the wrong depth. A missing solution stops a run or repeats its time steps. At 1 surface temperature in the [last case](#a-layer-condenses-sulfur-inside-the-fade), the solver does not always find a solution. [Where sulfur rains out](../../Explanations/sulfur_condensation.md) explains the physics.

## Source under test

The S$_2$ data that AGNI holds after it loads them (`species.jl`), its condensation and rain (`chemistry.jl`), and the way PROTEUS sets up and solves a column (`init_agni_atmos`, `update_agni_atmos` and `_solve_energy` in `src/proteus/atmos_clim/agni.py`).

The stored values in the plots come from earlier versions of AGNI. A run of the tests uses the AGNI commit that `pyproject.toml` names, and must repeat them within the tolerances. The exceptions are the controls, which are the crosses in the last 2 cases.

A *start column* is the temperature profile from which the solver begins. The script `tools/generate_s2_starts.py` solves 2 of them with AGNI 784e425d: one at a surface of 1500 K for the case of 1313 K, and one for both cases of 717 K.

## Reference-pinned tests

All tests are in `tests/atmos_clim/test_slow_s2_saturation.py`.

| Test | Reference | What it checks |
|---|---|---|
| `test_s2_curve_agrees_with_published_pressures` | JANAF tables[^cite-chase1998], Rau et al. (1973)[^cite-rau1973], Braune et al. (1951)[^cite-braune1951], Poulis et al. (1962)[^cite-poulis1962] | S$_2$ pressure over liquid sulfur from 653 to 1223 K |
| `test_layer_passes_the_end_of_the_s2_data_there_and_back` | The same column reached from both sides | A layer passes 717 K in 25 steps and goes back; each solve converges at the first attempt |
| `test_column_has_no_solution_when_s2_stops_to_condense_at_717_K` | A column with condensation switched off above 717 K | No solution in 3 attempts; with condensation up to 1313 K the first attempt succeeds |
| `test_layer_passes_the_critical_temperature_of_sulfur` | The change between neighbouring columns | A layer with more than 95 bar of S$_2$ cools through 1313 K, with a solution at each step |
| `test_layer_loses_its_sulfur_gradually_in_the_fade` | The change between neighbouring columns | The same layer begins to condense S$_2$ inside the fade and cools below 1263 K |

## The pressure of sulfur gas over liquid sulfur

**Why this check exists.** The gas data of AGNI end at 717 K. If the fit for cooler sulfur is simply continued, the pressure at 1200 K is 2 times too high, and sulfur condenses at a temperature that is too low.

**What it tests.** AGNI loads the S$_2$ data as in a run. The test reads the highest S$_2$ pressure that AGNI allows at 22 temperatures, and divides it by the published pressure.

**How we know the right answer.** The JANAF tables give the energies of liquid sulfur and of S$_2$ gas, so the pressure at equilibrium follows from thermodynamics alone. The curve of AGNI is a fit to them from 800 K on. The other 3 sources rest on experiments. Rau et al. (1973) and Braune et al. (1951) derived the share of each sulfur gas from the measured density of the vapour. Poulis et al. (1962) measured the magnetic susceptibility of the vapour, and took S$_2$ as the only gas that adds to it.

**Why it matters.** This pressure sets how much S$_2$ a layer can hold, and so the depth of the sulfur cloud and the amount of S$_2$ above it.

![S2 pressure over liquid sulfur in AGNI and in 4 published sources against temperature, and their ratio](../../assets/validation/atmos_clim_agni_s2_curve.svg#only-light){ width="95%" }
![S2 pressure over liquid sulfur in AGNI and in 4 published sources against temperature, and their ratio](../../assets/validation/atmos_clim_agni_s2_curve_dark.svg#only-dark){ width="95%" }

**How to read the plot.** Left: the S$_2$ pressure limit in bar, on a log scale, against temperature. The solid line is AGNI, and the marks are the published pressures. The dashed part from 1263 K on is the [fade](../../Explanations/sulfur_condensation.md#the-fade-between-1263-and-1313-k), a numerical rule. The dotted line is the fit for cooler sulfur, continued. Right: the AGNI limit divided by each published pressure. A pass means that the JANAF marks lie within 0.5 % of 1 (3 % for the mark at 700 K), and all other marks in the shaded band of 30 %.

**Known limit.** The experiments differ from each other by up to 50 % near 673 K, so they test the curve only to about 30 %. The curve treats S$_2$ as an ideal gas. Real sulfur vapour is denser near the critical temperature.

??? info "Test details"
    - Reference: JANAF tables S-012 (S$_2$ gas) and S-004 (liquid sulfur); 6 values that we derived from the constants of Tables 1 and 2 of Rau et al. (1973), with the total pressure of Peng & Zhao (2001)[^cite-peng2001] Eq. 11 and the fugacity coefficient of the Peng-Robinson equation; Braune et al. (1951) Table 4; the fitted line of Poulis et al. (1962). Values: `tests/validation/data/s2_saturation/s2_over_liquid_sulfur.csv`.
    - Tolerance: relative 0.03 for JANAF at 700 K, where the older data hold, 0.005 for JANAF from 800 to 1200 K, 0.30 for the 16 other values.
    - Last compared: 29 December 2026.
    - Test id: `tests/atmos_clim/test_slow_s2_saturation.py::test_s2_curve_agrees_with_published_pressures`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/atmos_clim/test_slow_s2_saturation.py --validation-plots`

## A layer passes 717 K there and back

**Why this check exists.** Without condensation above 717 K, a layer that holds more than 0.033 bar of S$_2$ can have no steady state while it passes this temperature. The solver then does not converge, at an ordinary time step of a run.

**What it tests.** The column belongs to a planet of 1.9 Earth masses with 878 bar of gas, 58 % of it S$_2$. While the surface cools from 1671.96 to 1669.28 K, outgassing raises the surface pressure, and the layer at 0.09 bar warms from 717.00 to 720.77 K. The test solves the column at 25 points of this passage, then at the same points in reverse order. Each solve starts from the solution before it.

**How we know the right answer.** If a layer has 1 steady state, it does not matter from which side the solver reaches it. We expect the same column on both ways, up to the tolerance of the solver. In addition, no layer may hold more S$_2$ than the saturation pressure.

**Why it matters.** The net flux at the top is the heat loss of the planet. When the solver finds no solution, PROTEUS has no new heat loss for this step.

![Net flux and temperature of the layer at 0.09 bar against surface temperature, there and back](../../assets/validation/atmos_clim_agni_s2_passage.svg#only-light){ width="95%" }
![Net flux and temperature of the layer at 0.09 bar against surface temperature, there and back](../../assets/validation/atmos_clim_agni_s2_passage_dark.svg#only-dark){ width="95%" }

**How to read the plot.** The x-axis is the surface temperature, which falls from left to right. Left: the net flux at the top in W m$^{-2}$. Right: the temperature of the layer at 0.09 bar, with a dotted line at 717.15 K, the end of the gas data. The circles are the way there, and the crosses the way back. A pass means that each cross lies on its circle, to 1 W m$^{-2}$ and 0.5 K. The largest differences are 0.38 W m$^{-2}$ and 0.02 K. The plot draws stored values, which each test run must repeat within 1 W m$^{-2}$ and 0.5 K.

**Known limit.** AGNI accepts a solution when the energy flux through the layers is right. The thin top layers have little effect on this flux, so they can keep a part of the temperature at which the solver starts. With a start column from an earlier version of AGNI, the top layer was 3.1 K hotter on the way there than on the way back. For this reason the start column comes from 5 steps forward and back along the same passage. The test therefore shows that both ways agree from this start, not that the top layers agree from every start.

The heat loss also depends on how the air near the ground takes up heat: another exchange formula changes it by 1.07 % in this column (see the test details).

??? info "Test details"
    - Reference: the same column from both sides (a consistency check), and the saturation pressure as an upper bound.
    - Tolerance: net flux 1 W m$^{-2}$, 2 times the absolute solver tolerance of 0.5 W m$^{-2}$; every layer temperature 0.5 K; S$_2$ pressure at most 1e-6 relative above saturation; all 49 solves converge at attempt 1.
    - Control: with a version of AGNI where S$_2$ condenses only up to 717.15 K, the solver finds no solution in 3 attempts at point 6 of the 25, at a surface temperature of 1671.87 K.
    - Surface exchange: AGNI uses the exchange coefficient $(k/\ln(h/z_0))^2$ of a neutral surface layer. Here $k = 0.4$ is the von Kármán constant, $h$ the height of the centre of the lowest layer (19 m here), and $z_0$ = 1 mm the roughness length. With $k^2/\ln(h/z_0)$, which is 10 times larger here, this column loses 13.39 instead of 13.53 W m$^{-2}$.
    - Last compared: 29 December 2026.
    - Test id: `tests/atmos_clim/test_slow_s2_saturation.py::test_layer_passes_the_end_of_the_s2_data_there_and_back`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/atmos_clim/test_slow_s2_saturation.py --validation-plots`

## No solution when condensation stops at 717 K

**Why this check exists.** The previous case shows that the solver converges. It does not show why. If the column converged for another reason, the longer curve would not be needed.

**What it tests.** The test takes the row of the same planet at which a run had failed, at a surface temperature of 1671.87 K. It sets the critical temperature of S$_2$ in AGNI back to 717.15 K and solves the column. Then it solves the same column with the value that AGNI sets, 1313 K.

**How we know the right answer.** The layer at 0.09 bar can hold 0.033 bar of S$_2$ just below 717.15 K. Just above, without condensation, it holds the 0.054 bar of the gas below. We solved this column 2 more times, with the condensation in the layer held on and held off. Held on, the layer settles at 717.18 K, where condensation must be off. Held off, it settles at 704.97 K, where condensation must be on. Neither state agrees with the rule, so we expect that the solver finds none.

**Why it matters.** This is the state in which runs of sulfur-rich planets failed. The test fails if a later version of AGNI finds a solution without condensation, and the explanation then needs a review.

![S2 pressure in the layer at 0.09 bar against its temperature, with condensation up to 717 K and up to 1313 K](../../assets/validation/atmos_clim_agni_s2_stall.svg#only-light){ width="80%" }
![S2 pressure in the layer at 0.09 bar against its temperature, with condensation up to 717 K and up to 1313 K](../../assets/validation/atmos_clim_agni_s2_stall_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the temperature of the layer in K, and the y-axis the S$_2$ pressure that it holds in bar. The dashed line, with condensation only up to 717.15 K, has a jump, drawn dotted. The solid line, with condensation up to 1313 K, rises smoothly until the layer holds all the S$_2$ of the gas below. The test asserts the jump by more than a factor of 1.5, and at most 1 % between neighbouring points of the solid line.

??? info "Test details"
    - Reference: the 2 solves with the condensation held on and held off, which contradict the rule.
    - Tolerance: exact: with 717.15 K each of the 3 attempts ends at the maximum number of steps, with 1313 K the first attempt succeeds.
    - Last compared: 29 December 2026.
    - Test id: `tests/atmos_clim/test_slow_s2_saturation.py::test_column_has_no_solution_when_s2_stops_to_condense_at_717_K`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/atmos_clim/test_slow_s2_saturation.py --validation-plots`

## A layer cools through the critical temperature

**Why this check exists.** If condensation ended abruptly at 1313 K, a layer with more than 95 bar of S$_2$ would meet the same jump there.

**What it tests.** The column belongs to a planet of 1.8 Earth masses with 4333 bar of gas, 32 % of it S$_2$. The surface cools from 1498 to 1486 K in steps of 2 K, with the same gas. The layer at 661 bar cools from 1313.6 to 1304.7 K. The first solve starts from the solution at 1500 K, and each later one from the solution before it, as in a run. The test repeats the first solve 4 times to check its sensitivity to round-off. For each repeat, it changes the initial temperature of each layer by a random fraction of at most 1 part in 10$^{12}$.

**How we know the right answer.** We expect that a small change of the surface temperature gives a small change of the heat loss, and that each step has a solution. All 5 solves must converge and agree in net flux and in the temperature of every layer.

**Why it matters.** The most sulfur-rich planet of a set of PROTEUS simulations reaches this state when its surface is near 1490 K.

![Net flux and temperature of the layer at 661 bar against surface temperature, with and without the fade](../../assets/validation/atmos_clim_agni_s2_end.svg#only-light){ width="95%" }
![Net flux and temperature of the layer at 661 bar against surface temperature, with and without the fade](../../assets/validation/atmos_clim_agni_s2_end_dark.svg#only-dark){ width="95%" }

**How to read the plot.** The x-axis is the surface temperature, which falls from left to right. Left: the net flux at the top in W m$^{-2}$. Right: the temperature of the layer at 661 bar, with a dotted line at 1313 K. The circles are AGNI with the [fade](../../Explanations/sulfur_condensation.md#the-fade-between-1263-and-1313-k), and the test asserts them. The crosses are a control without the fade: the solver finds no solution at 1494, 1492 and 1490 K. A pass means a circle at every step, with less than 1 W m$^{-2}$ between neighbours. The largest step is 0.37 W m$^{-2}$. The plot draws stored values, which each test run must repeat within 1 W m$^{-2}$ and 0.5 K.

**Known limit.** The fade is a numerical rule and has no measured counterpart. In this column it changes the heat loss at 1486 K by 1.3 W m$^{-2}$. The solver can also fail if it starts from a column that is far from the solution; the test details describe a check of this.

??? info "Test details"
    - Reference: a smooth change of the column with the surface temperature (a consistency check).
    - Tolerance: net flux changes by less than 1 W m$^{-2}$ per step of 2 K; each value within 1 W m$^{-2}$ and 0.5 K of its stored value. The 5 starts agree to 1 W m$^{-2}$, and to 0.5 K in every layer.
    - Control: with a version of AGNI where S$_2$ condenses only up to 717.15 K, the net flux differs by less than 0.2 W m$^{-2}$, but the layer is 2.3 to 3.8 K hotter. The layer temperature therefore shows whether hot S$_2$ condenses.
    - Crosses: from a version of AGNI with the earlier exchange coefficient (see the case of 717 K). The 2 coefficients give circles that differ by at most 0.02 W m$^{-2}$.
    - Last compared: 29 December 2026.
    - Test id: `tests/atmos_clim/test_slow_s2_saturation.py::test_layer_passes_the_critical_temperature_of_sulfur`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/atmos_clim/test_slow_s2_saturation.py --validation-plots`
    - Start far from the solution: a second test starts the solve at 1498 K from another upper atmosphere. At pressures below 0.05 mbar, its layers start between 17 K colder and 44 K hotter than in the series. The other layers differ by less than 4 K.
        - First, the solution from the normal start must match its stored net flux and layer temperature at 661 bar.
        - The far solve then has 3 attempts of 200 steps. If it converges, the 2 net fluxes must differ by less than 1 W m$^{-2}$, and the temperature of each layer at 10 Pa or more by less than 0.5 K.
        - The solver does not fix the temperature of a thinner layer. A change of 5 K in 1 of these layers changes the net flux by less than 0.02 %, far below the solver tolerance. The test therefore compares what these layers do: together they must take up or give off less than 0.1 % of the net flux.
        - Escape reads the height, temperature and gases of the thin layers where the wind starts. The test gives both columns to the escape step of PROTEUS at an XUV flux of 100 W m$^{-2}$, which drives a wind. The 2 escape rates must agree to 1 %. The test does not compare the temperature and gases above the start of the wind: only a planet without a wind depends on them, and this one then loses less than 0.001 kg s$^{-1}$.
        - The test reports an expected failure only if all 3 attempts end without convergence.
    - Command for the far start: `PROTEUS_CI_NIGHTLY=1 pytest -rx tests/atmos_clim/test_slow_s2_saturation.py::test_far_start_converges_to_the_same_column_or_reports_that_it_does_not`

## A layer condenses sulfur inside the fade

**Why this check exists.** In the previous case the layer passes 1313 K, but it is still too hot to condense S$_2$. The fade acts only when a cloud forms between 1263 and 1313 K.

**What it tests.** It is the same planet, with a colder surface: from 1446 to 1406 K in steps of 4 K. The layer at 661 bar cools from 1277 to 1259 K. It has 213 bar of S$_2$ when nothing condenses, and the limit of the fade falls to this value at 1274.5 K. The test solves this series 3 times. The first time, it starts from the stored column at 1446 K. The other 2 times, it first changes each temperature of that column by a random fraction of at most 1 part in 10$^{12}$.

**How we know the right answer.** The layer must begin to lose S$_2$ while it is hotter than 1263 K, and its share must fall step by step. Nothing in the planet changes abruptly, so the heat loss must not jump either.

**Why it matters.** If condensation began abruptly at 1263 K, the layer would lose two thirds of its S$_2$ at once. A run that reaches this state could stop there.

![Net flux against surface temperature, and S2 share of the layer at 661 bar against its temperature, with the fade and with condensation up to 1263 K only](../../assets/validation/atmos_clim_agni_s2_fade.svg#only-light){ width="95%" }
![Net flux against surface temperature, and S2 share of the layer at 661 bar against its temperature, with the fade and with condensation up to 1263 K only](../../assets/validation/atmos_clim_agni_s2_fade_dark.svg#only-dark){ width="95%" }

**How to read the plot.** Both x-axes fall from left to right. Left: the net flux at the top in W m$^{-2}$ against the surface temperature. Right: the S$_2$ share of the layer (mole fraction) against its temperature, with a dotted line at 1263 K. The circles are stored values with the fade, and the crosses are a control with condensation only up to 1263 K. A pass means a smooth fall, with at least 5 circles between 1263 and 1313 K that hold less S$_2$ than the gas below. The net flux must change by less than 0.25 W m$^{-2}$ per K of the surface; the largest change is 0.17 W m$^{-2}$ per K.

**Known limit.** At a surface temperature of 1418 K, the solver sometimes uses all its steps in 3 attempts and finds no solution. Round-off decides if this happens: 2 series can end differently when their first columns, at 1446 K, differ by 1 part in 10$^{12}$. In a check with 13 starts that differ in this way, 12 completed the series and 1 ended at 1418 K. The same start completed it on another type of processor. We do not know the cause yet.

**Second known limit.** The rain of the sulfur cloud can evaporate only in layers [colder than 1263 K](../../Explanations/sulfur_condensation.md#the-fade-between-1263-and-1313-k), and this rule starts abruptly. We solved 2 more columns of this planet, with 250 and 600 bar of gas, at surface temperatures where a layer below the cloud passes 1263 K. Its S$_2$ share then changes by 0.005 at 250 bar and by 0.003 at 600 bar. The heat loss changes by 0.13 W m$^{-2}$ at 250 bar, and by about 0.03 W m$^{-2}$ at 600 bar. At 600 bar, the solver found no solution at 1 of 7 surface temperatures, 1641.85 K, where the layer is 0.01 K below 1263 K. No test covers these 2 columns.

??? info "Test details"
    - Reference: a smooth change of the column with the surface temperature (a consistency check).
    - Tolerance: net flux changes by less than 0.25 W m$^{-2}$ per K; each value within 1 W m$^{-2}$, 0.5 K and 0.01 in the S$_2$ share of its stored value.
    - Series that end early: the test prints the number of solutions from each of the 3 starts. A series can end only at 1418 K, and only when all 3 attempts reach the maximum number of steps. The solutions before that must agree with the stored values, and have the cloud and the slope as above. At least 1 start must complete all 11 solves. At each surface, the net fluxes from the starts agree to 1 W m$^{-2}$.
    - Control: with condensation up to 1263 K only, the layer keeps its full S$_2$ share of 0.322 down to 1264.4 K, at a surface temperature of 1426 K, so the test fails. At 1422 K, the next surface temperature, the solver finds no solution from 2 different starts.
    - Last compared: 29 December 2026.
    - Test id: `tests/atmos_clim/test_slow_s2_saturation.py::test_layer_loses_its_sulfur_gradually_in_the_fade`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/atmos_clim/test_slow_s2_saturation.py --validation-plots`

[^cite-chase1998]: M. W. Chase, *[NIST-JANAF Thermochemical Tables, 4th edition](https://doi.org/10.18434/T42S31)*, Journal of Physical and Chemical Reference Data, Monograph 9, 1998.
[^cite-rau1973]: H. Rau, T. R. N. Kutty, J. R. F. Guedes de Carvalho, *[Thermodynamics of sulphur vapour](https://doi.org/10.1016/S0021-9614(73)80045-X)*, The Journal of Chemical Thermodynamics, 5, 833-844, 1973. [SciX](https://scixplorer.org/abs/1973JChTh...5..833R/abstract).
[^cite-braune1951]: H. Braune, S. Peter, V. Neveling, *[Die Dissoziation des Schwefeldampfes](https://doi.org/10.1515/zna-1951-0105)*, Zeitschrift für Naturforschung A, 6, 32-37, 1951. [SciX](https://scixplorer.org/abs/1951ZNatA...6...32B/abstract).
[^cite-poulis1962]: J. A. Poulis, C. H. Massen, P. v. d. Leeden, *[Magnetic determination of the partial vapour pressure of diatomic sulphur in the saturated vapour](https://doi.org/10.1039/tf9625800052)*, Transactions of the Faraday Society, 58, 52-54, 1962.
[^cite-peng2001]: D.-Y. Peng, J. Zhao, *[Representation of the vapour pressures of sulfur](https://doi.org/10.1006/jcht.2001.0835)*, The Journal of Chemical Thermodynamics, 33, 1121-1131, 2001. [SciX](https://scixplorer.org/abs/2001JChTh..33.1121P/abstract).
