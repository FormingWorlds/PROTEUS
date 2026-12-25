# Validation: the core temperature of the structure solve

## What this page checks

This page checks the temperature that PROTEUS gives the iron core. For the Zalmoxis structure solve, PROTEUS builds a table of pressure and temperature pairs on the core adiabat, and Zalmoxis reads it at each core node. The page also checks the new temperature of a liquid Aragog core when the pressure at the core-mantle boundary (CMB) changes. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. The page has 4 cases:

- The first case takes the right answer from 2 other ways to solve the same structure. It is a cross-check, not a published value.
- The second case checks that a resumed run builds the same table as the run before the stop.
- The third case compares the table with the [`power_law` temperature law](../../Explanations/model.md#how-pressure-sets-the-core-temperature), an optional power of the pressure plus a shift.
- The fourth case checks the new CMB temperature of a liquid Aragog core when the pressure changes.

A table at the end lists the other tests of the core table.

If the table or its use were wrong, the core radius, the central pressure and the CMB pressure of every Zalmoxis run would be wrong. Each case says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends each case.

## Source under test

`src/proteus/interior_struct/core_temperature.py` (the table and its checks) and the call in `src/proteus/interior_struct/zalmoxis.py` that passes the table to Zalmoxis as `core_temperature_arrays`. The third case also tests `config_core_params` and `fitted_core_budget` in `src/proteus/interior_energetics/aragog_core.py`, and the fourth case tests `_carried_temperature` in `src/proteus/interior_energetics/aragog_core.py`.

## The core table gives the structure of 2 independent paths

**Why this check exists.** The table changes the core density, so a fault in the table, in the call or in how Zalmoxis reads it moves the whole structure. Such a fault gives no error message: the solve still converges, at a wrong radius and pressure.

**What it tests.** The test starts from a stored state: the first structure update, at 102 yr, of a 1 Earth-mass planet with `core_bc = "energy_balance"`. The stored state supplies the input profiles. Only the 4 structure solves use the PALEOS v2 tables. The test runs them with `zalmoxis_solver`:

1. with the core table on the JAX path, the default path;
2. with the same table on the numpy path, which uses another integrator and other temperature code;
3. without the table, with the core temperature given by radius and iterated 4 times on the core node pressures (a fixed point);
4. without the table, with the whole core at the temperature of the deepest mantle node.

Solves 2 and 3 must give the core radius $R_\mathrm{core}$, the planet radius $R_\mathrm{int}$, the central pressure $P_\mathrm{center}$ and the CMB pressure $P_\mathrm{cmb}$ of solve 1 within a relative 1e-5. The largest of the 4 differences of solve 4 must be more than 1e-2 (here $P_\mathrm{center}$, 4.8e-2), so the test can see a table that has no effect.

**How we know the right answer.** Solves 2 and 3 reach the same structure in 2 different ways. A fault in the JAX code of the table, or in the table read, moves solve 1 away from both.

**Why it matters.** With the table, the core radius is 0.80 % larger and the central pressure 4.6 % lower than with the core at the deepest mantle temperature (measured on this state). PROTEUS gives the table to every Zalmoxis solve that has a mantle temperature profile, which includes every structure update of a run.

![Temperature against radius in the core and the lower mantle for the 4 solves](../../assets/validation/structure_core_table_temperature.svg#only-light){ width="80%" }
![Temperature against radius in the core and the lower mantle for the 4 solves](../../assets/validation/structure_core_table_temperature_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the radius from the centre in km and the y-axis the temperature in K. The dotted line is solve 4: the whole core is at one temperature. The other 3 lines are solves 1, 2 and 3: the core temperature rises to the centre along the adiabat. A pass means that these 3 lines lie on each other.

![Upper limit 1e-5 for solves 2 and 3 and the measured difference of solve 4, for 4 structure values, on a log axis](../../assets/validation/structure_core_table_paths.svg#only-light){ width="80%" }
![Upper limit 1e-5 for solves 2 and 3 and the measured difference of solve 4, for 4 structure values, on a log axis](../../assets/validation/structure_core_table_paths_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis names 4 structure values. The y-axis is the relative difference to solve 1, on a log axis. Circles are solve 4, the core at the temperature of the deepest mantle node, rounded to 2 digits. The test asserts that the highest circle lies above 1e-2. Triangles stand for solves 2 and 3 and are drawn at the pass mark of 1e-5. They mark an upper limit, not a measured value: a pass means that the measured difference is below the triangle.

The measured differences of solves 2 and 3 come from 2 different numerical methods and change between Linux and macOS, so the stored plot shows the pass mark. The table gives the measured values.

| Value | Solve 2, numpy path | Solve 3, fixed point | Solve 4, deepest mantle temperature |
|---|---|---|---|
| $R_\mathrm{core}$ | 1.0e-7 | 1.7e-8 | 7.9e-3 |
| $R_\mathrm{int}$ | 2.9e-8 | 3.6e-8 | 2.8e-3 |
| $P_\mathrm{center}$ | 1.5e-7 | 4.9e-7 | 4.8e-2 |
| $P_\mathrm{cmb}$ | 7.1e-8 | 1.1e-7 | 2.0e-2 |

The values are the relative differences to solve 1, measured with PALEOS v2 on macOS arm64. The percentages under **Why it matters** (0.80 % and 4.6 %) are relative to solve 4, so they differ a little from the solve 4 column, which is relative to solve 1. With `--junitxml=<file>`, as in the nightly run, the test also writes the 12 values to the JUnit XML report.

**Known limit.** The fixed point uses the same table values at the core node pressures, so a wrong table (a wrong adiabat or anchor) moves all 3 solves the same way. This test does not check the table values themselves. The checks in the next section do: one compares the Gaussian table with a separate integration of the adiabat, and the others check which core and which temperature each solve takes.

??? info "Test details"
    - Last compared with PALEOS v2: 2026-12-18.
    - Reference: cross-check against the numpy path and a fixed point without the table, on the stored state `tests/interior_struct/fixtures/structure_core_table/state_eb_102yr.npz`.
    - Tolerance: relative 1e-5 on each of $R_\mathrm{core}$, $R_\mathrm{int}$, $P_\mathrm{center}$ and $P_\mathrm{cmb}$ for solves 2 and 3; more than 1e-2 for the largest of the 4 differences of solve 4.
    - Test id: `tests/interior_struct/test_slow_structure_core_table.py::test_the_core_table_gives_the_structure_of_two_independent_paths`
    - Command: `pytest tests/interior_struct/test_slow_structure_core_table.py --validation-plots`; add `--junitxml=<file>` for the 12 values

## The core table is the same after a resume

**Why this check exists.** A resumed run must continue the physics of the stopped run. If the core table depended on a state that a resume loses or rounds, the first structure update after a resume would build another core than the stopped run.

**What it tests.** A run with `core_bc = "core_module"` stops at 250 yr and resumes. At the first solve of the core after the resume, before it advances, the test builds the 2 tables PROTEUS uses: the adiabat of the live core through its restored temperature, and the Gaussian fit to the restored row through the restored `T_cmb`. Both must equal, bit for bit, the tables of the stopped run at its last row. A change of the restored temperature by 1 unit in the last place must change each table, so the comparison can see a restore that is off by round-off.

**How we know the right answer.** PROTEUS keeps no state of the core table: each solve builds it from the row and the live core. With an exact restore, the 2 builds see the same inputs and give the same numbers.

**Why it matters.** A long run that the queue stops and resumes must give the same structure updates as one run.

**Known limit.** The resumed run is not the same trajectory as one run without a stop: the stop adds a row at 250 yr, and the time step starts small again after the resume. For information only, from a single sample at 450 yr (`core_module`, [mixing flux](../../Explanations/model.md#how-eddies-move-heat-through-a-mush) on, resumed against not stopped): $P_\mathrm{cmb}$ differs by 5.3e-4 with the table and by 6.5e-4 without it, $R_\mathrm{core}$ by 3.0e-5 and 8.1e-5. In this sample the difference is not larger with the table.

This case has no plot: it checks an exact identity of 2 tables.

??? info "Test details"
    - Reference: the tables of the stopped run at its last row (250 yr).
    - Tolerance: bit for bit; a 1-ulp change of the restored temperature must change the table.
    - Test id: `tests/integration/test_slow_core_table_resume.py::test_the_resumed_run_builds_the_core_table_of_the_stopped_run`
    - Command: `pytest tests/integration/test_slow_core_table_resume.py`

## The core table follows the pressure law

**Why this check exists.** The `power_law` mode needs its pressure shift in Pa. If the code passed the shift in GPa, the shift would nearly vanish and the centre would be too hot.

**What it tests.** The test builds the Zalmoxis core table with `power_law` at a CMB temperature of 4300 K. The core is a Gaussian core: a density profile fitted to the last structure. Pressure rises from 133.3 GPa at the CMB to 367.6 GPa at the centre. The test compares all 161 temperatures with the pressure law. A second test fits the core energy budget with an exponent of 0.33 and shifts of 0 and 7 GPa, and compares the centre temperature of that budget with the table.

**How we know the right answer.** The [law](../../Explanations/model.md#how-pressure-sets-the-core-temperature) gives $T/T_\mathrm{cmb} = [(P+21)/(P_\mathrm{cmb}+21)]^{0.37}$, with the pressures in GPa. Here $T$ is the temperature at the pressure $P$, and $T_\mathrm{cmb}$ and $P_\mathrm{cmb}$ are the values at the CMB.

**Why it matters.** The structure solve uses these temperatures to determine the core density.

**Known limit.** The case checks that the code evaluates the law, not that the law describes liquid iron. The [Aragog validation of the core adiabat](https://proteus-framework.org/aragog/Validation/core_adiabat.html) compares the fit with Li et al. (2022)[^cite-li2022]. The fit is for liquid iron over 15 to 2000 GPa. PROTEUS also uses the law in a solid inner core, and no case compares it with solid iron.

![Core temperature against pressure for the table and the analytical law](../../assets/validation/structure_core_shift.svg#only-light){ width="80%" }
![Core temperature against pressure for the table and the analytical law](../../assets/validation/structure_core_shift_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the pressure in GPa and the vertical axis the temperature in K. The solid line is the pressure law, and the circles are every tenth value of the table. A pass means that the circles lie on the solid line. The dashed line (constant expansivity) is the profile with a constant expansion coefficient; the test asserts that the table is hotter than this profile at the centre.

??? info "Test details"
    - Reference: shifted pressure ratio at each table pressure.
    - Tolerance: relative $10^{-12}$ for the table, $10^{-9}$ between the fitted budget and the table at the centre. At the centre, the table differs by more than 1 % from the law without the shift.
    - Test id: `tests/interior_energetics/test_core_profile_power_law.py::test_structure_core_table_follows_the_power_law` and `::test_fitted_core_budget_and_structure_table_use_one_law`.
    - Command: `pytest tests/interior_energetics/test_core_profile_power_law.py`

## Liquid core temperature after a pressure change

**Why this check exists.** A structure update changes the CMB pressure, so the core takes a new temperature. For a liquid core the update must follow the same adiabat as the temperature profile. If the update used a constant expansion coefficient with a `power_law` profile, the entropy of the core would change.

**What it tests.** The test calls the temperature rule that a structure update applies to the Aragog core with `core_bc = "core_module"`. It fits 3 core profiles at one core mass. From a CMB pressure of 111.4017 GPa and a CMB temperature of 6500 K, it tests a pressure increase, a decrease and no change. The core stays liquid in all 3. `test_liquid_core_follows_the_pressure_law_at_a_structure_update`, in the table at the end of this page, runs the full update.

**How we know the right answer.** On the [liquid adiabat](../../Explanations/model.md#how-pressure-sets-the-core-temperature), $T/(P+P_h)^{n_\infty}$ stays constant. Here $T$ is the CMB temperature in K, $P$ the CMB pressure, $P_h$ is the pressure shift of 21 GPa, and $n_\infty$ is the exponent 0.37. With the initial pressure $P_0$, and both pressures in GPa, the ratio of the final to the initial temperature is $[(P+21)/(P_0+21)]^{0.37}$.

**Why it matters.** After a structure update, the next heat transfer step starts at the new boundary temperature. An error in this temperature also changes the heat that PROTEUS assigns to the structure update.

**Known limit.** The case checks the rule of the update against the law, not the law against data for liquid iron.

![Liquid core temperature ratios for compression and decompression](../../assets/validation/core_update_pressure_ratio.svg#only-light){ width="80%" }
![Liquid core temperature ratios for compression and decompression](../../assets/validation/core_update_pressure_ratio_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis gives the final CMB pressure in GPa. The vertical axis gives the final CMB temperature divided by the initial value. The circles are the ratios that the rule returns at the 3 pressures; they must lie on the solid curve. The dashed curve omits the pressure shift and meets the solid curve only at the initial pressure.

??? info "Test details"
    - Reference: the liquid adiabat at fixed core mass with a pressure shift of 21 GPa.
    - Tolerance: relative $10^{-12}$ for each temperature ratio. At the 2 changed pressures, the law without the shift differs by more than $10^{-3}$.
    - Test id: `tests/interior_energetics/test_aragog_core.py::test_liquid_core_pressure_ratio`.
    - Command: `pytest tests/interior_energetics/test_aragog_core.py -k liquid_core_pressure_ratio`

## What the table does not include

In the default mode the core table is the adiabat of a core with a constant expansion coefficient and heat capacity; with `power_law` it follows the pressure law. No case on this page compares either with the isentrope (temperature against pressure at constant entropy) of the PALEOS liquid iron table of Attia et al. (2026)[^cite-attia2026]. Neither the structure solve nor the core energy budget takes the core temperature from that isentrope.

The table below gives the size of the difference in 2 examples: the core of the 1 Earth-mass planet of the [tutorial](../../Tutorials/core_table.md) and a core of 0.4 Earth masses in a planet of 4 Earth masses (core mass fraction 0.1). The first core comes from a run with the mixing flux on. Each row starts at the CMB temperature and integrates the adiabatic gradient of the PALEOS table over the pressure from the CMB to the centre. The pressure law is a fit to another model of liquid iron, that of Li et al. (2022), so part of the difference is a difference between the 2 models.

| Planet mass [Earth masses] | CMB temperature [K] | Pressure from the CMB to the centre [GPa] | Centre with `"exact"` against the isentrope | Centre with `"power_law"` against the isentrope |
|---|---|---|---|---|
| 1 | 5839 | 88 to 442 | 19 % colder | 14 % colder |
| 4 | 9725 | 536 to 935 | 14 % hotter | 7 % colder |

The limits of the table are in [Limits of the core temperature table](../../Explanations/model.md#limits-of-the-core-temperature-table).

## Other checks of the core table

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_struct/test_core_temperature.py::test_gaussian_pairs_follow_an_independent_integration_of_the_adiabat` | The adiabat equation $dT/dP = \alpha T / (\rho c_p)$, integrated numerically in pressure from the CMB with `solve_ivp` on the density of the Gaussian profile | 5 interior pairs of an Earth-like core at 5600 K, `rtol=1e-6` (measured 6.1e-12) | 2026-11-22 |
| `tests/interior_energetics/test_structure_core_table.py::test_energy_balance_fits_a_gaussian_core_to_the_row_through_t_cmb` | The table of `core_bc = "energy_balance"` is the Gaussian fit to the row through the row `T_cmb` | An Earth-like row at 4300 K, bit for bit | 2026-11-22 |
| `tests/interior_energetics/test_structure_core_table.py::test_a_live_aragog_core_sets_the_table_through_its_own_temperature` | With `core_bc = "core_module"` the table is the adiabat of the live core through its temperature | A live core at 5100 K, bit for bit | 2026-11-22 |
| `tests/interior_energetics/test_structure_core_table.py::test_a_re_solve_anchors_the_table_at_the_row_t_cmb_or_the_deepest_mantle_t` | A structure update takes the row `T_cmb`, else the deepest mantle temperature | Rows with `T_cmb` 4300 K, 0 and missing, `rel=1e-12` | 2026-11-22 |
| `tests/interior_energetics/test_wrapper_adiabat_ic.py::test_an_impact_solve_anchors_the_core_table_at_the_row_t_cmb` | A solve after a giant impact takes the row `T_cmb`, else the deepest mantle temperature; a start-up solve the deepest mantle temperature | Row `T_cmb` 5700 K, 0, NaN, negative; start-up | 2026-11-22 |
| `tests/interior_energetics/test_aragog_core.py::test_liquid_core_follows_the_pressure_law_at_a_structure_update` | $T_\mathrm{cmb}/(P_\mathrm{cmb}+P_h)^{n_\infty}$ and the entropy of the mass parcels stay constant | A liquid core with $(n_\infty, P_h)$ of (0.37, 21 GPa) and (0.25, 0 GPa), and the reverse update, `rel=1e-12`; entropy to 1e-8 J/kg/K | 2026-12-22 |
| `tests/interior_energetics/test_aragog_core.py::test_pressure_law_keeps_the_entropy_of_fusion` | The entropy balance with the change of the solid mass | A core that starts 150 K below its onset of freezing, shift 21 GPa, `abs=1e-8` K | 2026-12-22 |

## Last verified
The structure comparison uses PALEOS v2, checked on 2026-12-18. The 2 cases of the pressure law were checked on 2026-12-22 with Aragog 26.12.22. The other checks date from 2026-11-22.

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy & Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).

[^cite-li2022]: Q. Li, J.-W. Xian, Y. Zhang, T. Sun, L. Vočadlo, *[Thermal properties of liquid iron at conditions of planetary cores](https://doi.org/10.1029/2021JE007015)*, Journal of Geophysical Research: Planets, 127, e2021JE007015, 2022.
