# Validation: the planet mass of the dummy structure

## What this page checks

This page checks the dummy structure, the analytical interior model of `interior_struct.module = 'dummy'` ([Dummy modules](../../Explanations/dummy_modules.md)). It checks how that model divides `planet.mass_tot`, the total planet mass, into the interior and the volatile inventory. The interior holds that mass less the volatile inventory, and a budget in ppmw (parts per million by mass) is a fraction of the mantle of that interior. Each test runs the code on a case whose right answer follows from these 2 definitions, and checks the result within a stated tolerance. PROTEUS sets up the planet in the init stage, its first 4 coupling iterations; each iteration is an init loop and writes 1 init row of the helpfile (`runtime_helpfile.csv`).

If this part were wrong, the planet mass `M_planet`, the radius, the gravity and every volatile budget of a dummy-structure run would be wrong. Each case below says why the check exists, what it tests, how we know the right answer and why it matters, and ends with a box "Test details"; a table at the end lists the other tests. The [mantle mass comparison](#mantle-mass-with-aragog) illustrates a known limit of the model.

## Source under test

`src/proteus/interior_struct/dummy.py` (`solve_dummy_structure`, `equilibrate_dummy_structure`, `check_planet_mass`, `refuse_whole_mass_interior`, `restore_structure_mass`, `rescale_mantle_split`), `refresh_mass_dependent_orbit` in `src/proteus/orbit/wrapper.py`, and their calls in the init loop and the resume of `src/proteus/proteus.py`. The rule is explained in [How the dummy structure holds the planet mass](../../Explanations/dummy_modules.md#how-the-dummy-structure-holds-the-planet-mass).

## The planet mass and the ppmw budget close on every row

**Why this check exists.** The interior mass and the volatile inventory depend on each other: the inventory is a fraction of the mantle, and the mantle is the interior less the core. A fault in this loop gives a planet that is heavier or lighter than `planet.mass_tot`, or a hydrogen budget that is not the ppmw value of the configuration. The run still goes on without an error message.

**What it tests.** The test runs `input/dummy.toml` to 3 yr with the dummy interior, outgassing and atmosphere, once as it is (H 10,000 ppmw of the mantle, labelled 1e4 in the plots) and once with H 50,000 ppmw (5e4). With 50,000 ppmw, the interior mass is below 0.85 Earth masses, which the test also asserts. For each row of the helpfile (`runtime_helpfile.csv`, 1 row per coupling iteration) it computes 2 relative errors:

1. the planet mass error, $M_\mathrm{planet} / (M_\mathrm{tot} + \Delta M_\mathrm{vol}) - 1$, on every row, with $M_\mathrm{tot}$ the value of `planet.mass_tot` in kg and $\Delta M_\mathrm{vol}$ the column `M_volatile_change`;
2. the budget error, $(10^6\, M_\mathrm{H} / M_\mathrm{mantle}) / B_\mathrm{H} - 1$, on every row of the init stage, with $M_\mathrm{H}$ the column `H_kg_total`, $M_\mathrm{mantle}$ the column `M_mantle` and $B_\mathrm{H}$ the H budget in ppmw.

Both errors must be at most 1e-9.

**How we know the right answer.** `planet.mass_tot` is defined as the total planet mass, and a ppmw budget as the mass of the element per million parts of the mantle mass. Both errors are 0 by these definitions.

**Why it matters.** The structure gives the radius and the gravity to the atmosphere and the escape, and the mantle mass to the outgassing. A planet that is 6 % too heavy, as with H 1e4 ppmw when the interior holds all of `planet.mass_tot`, changes all of these.

![Relative errors of the planet mass on every row and of the H budget on every init row, for H at 1e4 and 5e4 ppmw](../../assets/validation/interior_struct_dummy_mass_closure.svg#only-light){ width="90%" }
![Relative errors of the planet mass on every row and of the H budget on every init row, for H at 1e4 and 5e4 ppmw](../../assets/validation/interior_struct_dummy_mass_closure_dark.svg#only-dark){ width="90%" }

**How to read the plot.** The left panel shows the planet mass error against the helpfile row, and the right panel the H budget error against the row of the init stage. Circles are H 1e4 ppmw and squares H 5e4 ppmw. The y-axis is the relative error on a log axis. The dashed line is the pass mark, 1e-9. An error below 1e-12 is drawn at 1e-12, so a point there is round-off. A pass means that every point lies below the dashed line.

**Known limit.** The planet mass error is at most 1e-9 on the init rows of every run, since `check_planet_mass` stops the run there when it is larger. The H budget error is checked on the init rows only. After the init stage the planet mass error holds only with the dummy energetics and an outgassing module that does not set the O total itself ([why](../../Explanations/dummy_modules.md#when-the-planet-mass-moves-after-the-init-stage)). The numbers for `input/dummy.toml`:

- With Aragog and the default PALEOS mantle equation of state, the [mesh mass](#mantle-mass-with-aragog) exceeds the dummy mantle mass by 5.5 %. At 2 yr, `M_planet` is 1.034 times `planet.mass_tot`. With SPIDER, `M_planet` is 1 - 4e-8 times `planet.mass_tot`.
- With CALLIOPE, the O total (`O_kg_total`, the mass of oxygen in the planet) follows the oxygen fugacity (fO2) on each step, and `M_planet` ends 0.508 % below `planet.mass_tot` after 21,768 yr, a loss of 3.03e22 kg of O.

??? info "Test details"
    - Reference: the definitions of `planet.mass_tot` (total planet mass) and of a ppmw budget (fraction of the mantle mass).
    - Tolerance: 1e-9 relative on each row; interior mass below 0.85 Earth masses for H 5e4 ppmw.
    - Test id: `tests/integration/test_integration_dummy_mass_budget.py::test_the_planet_mass_and_the_ppmw_budget_close_on_every_row`
    - Command: `pytest tests/integration/test_integration_dummy_mass_budget.py`
    - Known-limit runs: copies of `input/dummy.toml` with `interior_energetics.module = "aragog"` and `interior_struct.melting_dir = "Monteux-600"`, or with `interior_energetics.module = "spider"`, started with `proteus start -c <copy>`; the factor is `M_planet / M_earth` of the first row after the init stage.

## The interior mass converges in a few structure solves

**Why this check exists.** Each init loop finds the interior mass with the secant method, a root finder that draws a straight line through the last 2 trial masses. Each step of the method solves the structure, the budgets and the outgassing again. A fault in the update step gives a method that does not converge, or that needs many more solves. A stop at a wrong mass shows in the first case above.

**What it tests.** In the same 2 runs, the test reads the residual of each step: the mass that the interior and the inventory have together, less the planet mass, divided by the planet mass. In the first init loop the residual must fall from above 1e-10 to 1e-10 or less, in at most 6 solves. Each later init loop must start converged and take 1 solve.

**How we know the right answer.** The residual is 0 when the interior and the inventory add up to the planet mass, by the definition of `planet.mass_tot`. Near the root the secant method converges faster than linearly, so a few solves are enough; the test asserts at most 6.

**Why it matters.** The solve runs in each init loop. A slow or wrong solve makes the init stage slow or stops the run with an error.

![Relative residual against the structure solve of the first init loop, for H at 1e4 and 5e4 ppmw](../../assets/validation/interior_struct_dummy_mass_secant.svg#only-light){ width="70%" }
![Relative residual against the structure solve of the first init loop, for H at 1e4 and 5e4 ppmw](../../assets/validation/interior_struct_dummy_mass_secant_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The x-axis counts the structure solves of the first init loop. Circles are H 1e4 ppmw and squares H 5e4 ppmw. The y-axis is the absolute relative residual on a log axis. A residual below 1e-12 is drawn at 1e-12. The dashed line is the tolerance of the solve, 1e-10. A pass means that the last point of each line lies below the dashed line.

??? info "Test details"
    - Reference: the residual is 0 by the definition of `planet.mass_tot`.
    - Tolerance: 1e-10 relative within 6 solves in the first init loop; 1 solve in each later init loop.
    - Test id: `tests/integration/test_integration_dummy_mass_budget.py::test_the_secant_solve_of_the_first_init_loop_converges`
    - Command: `pytest tests/integration/test_integration_dummy_mass_budget.py`

## Limits of the solve

- An interior mass outside 0.8 to 2 Earth masses, the fit range of the scaling laws, gives a warning each time a structure solve moves it out of the range. The first solve of a fresh run, at the whole planet mass, is a trial and does not warn. With H 50,000 ppmw `input/dummy.toml` gives 0.774 Earth masses and warns once.
- A non-finite inventory (NaN or infinite) stops the run with an error.
- An inventory at or above the planet mass leaves no interior and stops the run with an error.
- A residual above 1e-10 of the planet mass after 30 solves stops the run with an error.
- A saved run whose interior holds all of `planet.mass_tot`, with the volatiles on top, cannot resume. The check applies when the inventory is above 1e-6 of the planet mass. Start such a run again from t = 0.
- After the init stage an impact solves the structure at `M_int_struct` plus the impactor rock.
- A resumed run saved without `M_int_struct` (stored as 0 or NaN) takes the mass rule of its last init row: `planet.mass_tot` from the configuration, plus `M_volatile_change` of that row, less the inventory of that row. It then adds all the impactor rock accreted up to the last saved row (`M_accreted_rock`), since the configuration value of `planet.mass_tot` holds none of it. A result that is not finite and positive stops the resume.
- A stored `M_int_struct` that is negative or infinite stays, and the next impact stops the run with an error.

## Mantle mass with Aragog

**Known limit.** In this copy of `input/dummy.toml`, Aragog uses the default PALEOS equation of state for MgSiO3. The initial cell masses sum to about three quarters of the dummy mantle mass. The structure, mesh and cells use different densities for the same mantle volume ([issue 1217](https://github.com/FormingWorlds/PROTEUS/issues/1217)).

- **Structure.** The dummy mantle has uniform density. The initial ppmw budgets use its mass, `M_int_struct - M_core` in the helpfile.
- **Mesh.** Aragog integrates the Adams-Williamson density profile over the mantle. This profile accounts for compression with depth. The reported radiogenic flux `F_radio` (W/m²) uses the resulting mesh mass.
- **Cells.** Aragog reads the density of each cell from the PALEOS tables at its pressure and specific entropy. The saved cell mass (`mass_s`) is this density times the cell volume. Aragog uses the cell masses for the radiogenic power `Q_radio_W` (W). Near a phase boundary, the entropy equation uses a smooth blend of the single-phase and mixed-phase densities.

The masses are in units of $10^{24}$ kg. The last column gives the cell sum divided by the dummy mantle mass. The mesh mass stays constant. The helpfile reports the dummy mantle mass in `M_mantle` through 1 yr and the mesh mass from 2 yr onwards.

| Time (yr) | Structure | Mesh | Cell sum | Cell sum / structure |
|---:|---:|---:|---:|---:|
| 0 | 3.629030 | 3.829392 | 2.723129 | 0.750374 |
| 2 | 3.629030 | 3.829392 | 2.723102 | 0.750366 |
| 300 | 3.629030 | 3.829392 | 2.778697 | 0.765686 |

The mesh mass exceeds the cell sum. In this example, `F_radio` times the area at the top of the mantle gives more power than `Q_radio_W`.

At 300 yr, `E_residual_cons_frac` is $-5.15 \times 10^{-6}$. The check compares two cumulative quantities in joules.

- `E_state_heat_cons_J` integrates the heat from changes in specific entropy, $\rho T\,\mathrm{d}S$ per unit volume, over the mantle. Here $\rho$ is density, $T$ is temperature and $S$ is specific entropy.
- `dE_predicted_cons_J` integrates the internal heat sources and the fluxes through the mantle boundaries over time.

PROTEUS subtracts the second quantity from the first and divides by the larger of the absolute value of the first and 1 J. Both the heat integral and the radiogenic power use local densities. A small residual does not show that the cell masses sum to the dummy mantle mass.

The cell sum is closer to the mantle mass of the structure in both Zalmoxis runs. These runs differ from the dummy run in their core mass fractions. In the dummy run, 0.55 is the fraction of the radius occupied by the core. Zalmoxis reads `core_frac` as a mass fraction even with `core_frac_mode = "radius"`.

| Zalmoxis core mass fraction | Cell sum / Zalmoxis mantle mass at 0 yr | At 300 yr |
|---|---:|---:|
| 0.325 (default) | 1.0006 | 1.0184 |
| 0.55 (copied value) | 1.0018 | 1.0254 |

Both Zalmoxis runs reach 300 yr. In each log, the last `Entropy IC cross-check` compares the initial Aragog temperature profile with an independent PALEOS adiabat. The maximum relative difference exceeds 5 %, so the check reports `FAIL`. It does not stop the run. All the mass ratios describe the saved states. They do not validate the initial temperatures or the cooling rate.

??? info "Reproduce the comparison"
    Copy `input/dummy.toml` to `dummy-aragog.toml`. Leave the core settings in `[interior_struct]` unchanged (`core_frac = 0.55` and `core_frac_mode = "radius"`). Add or change the values below in the existing sections. Set both time limits because the default minimum of 1000 yr exceeds the requested maximum.

    | Section | Settings |
    |---|---|
    | `[interior_struct]` | `melting_dir = "Monteux-600"` |
    | `[interior_energetics]` | `module = "aragog"` |
    | `[params.stop.time]` | `minimum = 0.0` and `maximum = 300.0` (yr) |
    | `[params.out]` | `plot_mod = "none"` and `archive_mod = "none"` |

    The dummy structure requires `melting_dir` for Aragog. With this mantle equation of state, Aragog uses the melting curves from PALEOS even when this setting names Monteux-600.

    Run `proteus start --offline -c dummy-aragog.toml` with the reference data installed. The log warns that the initial adiabat uses a fallback pressure of 137.8 GPa at the core boundary. This estimate uses the total planet mass before subtraction of the volatile inventory.

    In the run directory, sum `mass_s` in each `data/*_int.nc` file. Read `M_int_struct` and `M_core` from the helpfile at the snapshot time. At 0 yr use the last of the rows at that time. Use `M_mantle` at 2 yr for all three mesh entries. The mantle radii and the mesh density profile stay constant here.

??? info "Compare with the Zalmoxis structure"
    In a copy of `dummy-aragog.toml`, change `interior_struct.module` to `"zalmoxis"` and omit `melting_dir`, `core_frac` and `core_frac_mode`. Run the model again. For the second comparison, restore the two core settings and repeat the run.

    In each `data/*_int.nc` snapshot, convert the first and last values of `radius_b` from km to m. Choose the `data/*_zalmoxis.dat` file whose first column starts and ends at these radii. Its time can differ from the snapshot time.

    At radius $r$ (m), the enclosed mass is $g r^2/G$ (kg). Use the local gravity $g$ from the fourth column (m/s²) and the Zalmoxis value $G = 6.67428 \times 10^{-11}$ m³/(kg s²). Divide the cell sum by the difference in enclosed mass between the surface and the core boundary.

## Other checks of the dummy mass rule

These tests have no plot: each compares a returned number with a closed form or a stored run value, or checks that the code refuses an input. The table gives the reference and the scope of each.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_secant_solve_reaches_the_closed_form_of_a_linear_inventory` | The closed form of the interior mass for an inventory linear in the mantle mass | 2 linear inventories, one above the planet mass at the first trial mass; 1e-10 relative | 2026-12-15 |
| `tests/interior_struct/test_dummy_mass_property.py::test_the_interior_mass_is_the_planet_mass_less_the_inventory_or_the_solve_stops` | The interior mass is `planet.mass_tot` plus `M_volatile_change` less the inventory, or the solve stops with an error | Hypothesis (a property-based test library), 200 random cases, including NaN, inf, 0 and an inventory at or above the planet mass | 2026-12-14 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_secant_solve_warns_outside_the_noack_lasbleis_mass_range` | The fit range 0.8 to 2 Earth masses of Noack & Lasbleis (2020)[^cite-noack2020] | An interior mass below 0.8 Earth masses warns; one inside the range does not | 2026-12-14 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_a_dummy_solve_outside_the_noack_lasbleis_range_warns` | The same fit range, for every structure solve | 2.1 and 0.79 Earth masses warn; 2.0, 0.8, 0.8 (1 + 1e-12) and 1.0 do not | 2026-12-15 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_a_run_outside_the_noack_lasbleis_range_warns_once` | A mass already outside the fit range does not warn again | 4 solves above 2 and 4 secant solves below 0.8 Earth masses: 2 warnings | 2026-12-15 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_a_fresh_run_warns_on_the_solved_mass_only` | The first solve at the whole planet mass neither warns nor records `M_int_struct` | `planet.mass_tot` 2.03 Earth masses, solved interior mass 1.96 inside the range: no warning; 2.2 Earth masses: 1 warning that names the solved mass | 2026-12-15 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_a_resumed_run_without_the_structure_mass_takes_it_from_the_mass_rule` | A resumed run without `M_int_struct` takes the mass rule of the last init row plus all the rock accreted up to the last saved row, not its `M_int` | 0 and NaN, with an Aragog `M_int` on the init row; 1e-15 relative | 2026-12-15 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_a_resumed_run_keeps_a_stored_structure_mass` | Only the zero fill is restored | -1, inf and a positive stored value stay | 2026-12-15 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_a_resumed_run_whose_mass_rule_is_not_a_mass_is_refused` | A mass rule that is not finite and positive refuses the resume and names both rows | Inventory of 2 Earth masses on the last init row; inf and NaN rock on the last row | 2026-12-15 |
| `tests/integration/test_integration_dummy_mass_budget.py::test_a_run_saved_without_the_structure_mass_resumes_across_an_impact` | A real run saved without `M_int_struct` takes a later impact on its saved structure mass plus the rock | `input/dummy.toml` with CALLIOPE, saved at 3 yr: 1 impact at 3.5 yr, or 4 impacts at 1, 2, 3 and 4 yr (in the init stage and on both sides of the save); 1e-9 relative | 2026-12-15 |
| `tests/accretion/test_wrapper.py::test_a_post_init_dummy_impact_without_a_structure_mass_is_refused` | A post-init dummy impact needs a finite positive `M_int_struct` | 0, -1, NaN, inf and a missing value; nothing moves before the refusal | 2026-12-15 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_dummy_core_density_closes_on_the_core_mass` | $\tfrac{4}{3}\pi R_\mathrm{core}^3 \rho_\mathrm{core} = M_\mathrm{core}$ | 0.7 and 2.4 Earth masses, core fraction by mass and by radius, 1e-12 relative | 2026-12-15 |
| `tests/integration/test_integration_dummy_mass_budget.py::test_every_row_splits_the_solved_mantle_and_takes_the_orbit_from_it` | Melt plus solid mantle equals `M_mantle`; Hill radius, Roche limit and breakup period from `M_int` | Both runs of the first case, every row, 1e-12 relative | 2026-12-15 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_a_resumed_run_row_is_refused_only_under_the_whole_mass_interior` | A row whose interior holds all of `planet.mass_tot` cannot resume | 6 stored rows of real runs, with the dummy, Aragog and SPIDER energetics | 2026-12-14 |
| `tests/integration/test_integration_dummy_mass_budget.py::test_with_calliope_the_planet_mass_moves_by_the_oxygen_the_buffer_takes` | With CALLIOPE, `M_planet` closes on the init rows and then moves by the change of `O_kg_total` | `input/dummy.toml` to 3 yr, 1e-9 relative | 2026-12-15 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_secant_solve_moves_off_a_zero_first_residual` | The closed form of a linear inventory, from a zero first residual | Inventory with 1e-12 relative noise, 1e-9 relative | 2026-12-15 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_secant_solve_refuses_a_non_finite_inventory` | A NaN inventory stops the solve with an error | 1 NaN inventory on the second solve | 2026-12-15 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_secant_solve_refuses_a_non_finite_inventory_at_entry` | A NaN inventory stops the solve before any structure solve | 1 NaN inventory in the first row | 2026-12-15 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_secant_solve_refuses_an_inventory_at_the_planet_mass` | An inventory at the planet mass leaves no interior and stops the solve | Inventory of 1 and 1 + 1e-12 planet masses | 2026-12-15 |
| `tests/integration/test_integration_dummy_mass_budget.py::test_a_dummy_run_resumes_after_a_wet_impact` | A run of the dummy structure resumes after a wet impact (a giant impact that delivers volatiles) in the init stage or after it | `input/dummy.toml` with CALLIOPE and 1 wet impact at 1 or 2 yr, 3 yr then resumed to 4 yr | 2026-12-15 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_resume_check_takes_the_rock_an_impact_added_before_the_row` | The resume check adds the rock of impacts before the row to `planet.mass_tot` | 0.1 Earth masses of rock, inventory 1e-3 Earth masses | 2026-12-15 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_resume_check_takes_the_ledger_of_the_row` | The resume check adds `M_volatile_change` of the row to the interior it expects | `M_volatile_change` of -0.2 Earth masses, inventory 1e-3 Earth masses | 2026-12-15 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_resume_check_refuses_an_inventory_that_leaves_no_interior` | An inventory at or above `planet.mass_tot` plus the accreted rock is refused with its own message | Inventories of 1.0 and 1.2 times that mass, core fraction by mass and by radius | 2026-12-15 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_resume_check_refuses_a_non_finite_last_init_row` | A NaN in the rock, the inventory or the core of the last init row is refused | 1 solved row with each of the 3 values set to NaN | 2026-12-15 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_resume_check_names_a_non_finite_input` | The refusal names the non-finite input of the last init row | NaN in the rock, the inventory, the core and `M_volatile_change` | 2026-12-15 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_resume_refusal_starts_at_an_inventory_of_1e_6_of_the_planet` | Rows above an inventory of 1e-6 of the planet mass are refused only when the interior of the row holds all of `planet.mass_tot` | Inventories of 5e-7, 3e-6 and 1e-3 of the planet mass | 2026-12-15 |
| `tests/accretion/test_wrapper.py::test_a_dummy_structure_impact_keeps_the_planet_mass_on_mass_tot_and_the_ledger` | `M_planet` is `planet.mass_tot` plus `M_volatile_change` after a giant impact | 1 impact with the real dummy solve, 1e-12 relative | 2026-12-14 |
| `tests/accretion/test_wrapper.py::test_a_post_init_dummy_impact_grows_the_structure_mass_by_the_rock` | After the init stage `M_int_struct` grows by the impactor rock (`M_accreted_rock`) | Real dummy solve, O moved by -3.03e22 kg; `M_int` of the dummy and of the Aragog energetics (1.034); 1e-12 relative | 2026-12-15 |
| `tests/accretion/test_wrapper.py::test_a_post_init_dummy_impact_keeps_the_oxygen_drift_in_the_planet_mass` | `M_planet` less its target keeps the O the fO2 buffer moved, across an impact | O moved by -3.03e22 kg before the impact, 1e12 kg | 2026-12-15 |

## Last verified
2026-12-15

[^cite-noack2020]: L. Noack, M. Lasbleis, *[Parameterisations of interior properties of rocky planets](https://doi.org/10.1051/0004-6361/202037723)*, Astronomy & Astrophysics, 638, A129, 2020. [SciX](https://scixplorer.org/abs/2020A%26A...638A.129N/abstract).
