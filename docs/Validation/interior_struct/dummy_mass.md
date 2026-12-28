# Validation: the planet mass of the dummy structure

## What this page checks

This page checks the dummy structure, the analytical interior model of `interior_struct.module = 'dummy'` ([Dummy modules](../../Explanations/dummy_modules.md)). Its interior must hold `planet.mass_tot`, the total planet mass, less the volatile inventory. A volatile budget in ppmw (parts per million by mass) must be that fraction of the mantle of this interior. Aragog, the module that computes the mantle temperature, must keep this interior mass, and its mantle cells must hold this mantle. A fault here gives a wrong planet mass, radius, gravity and volatile budget in every run of the dummy structure. The cases below compare the code with these definitions or with the mass of the structure, and the tables at the end list the other tests.

## Source under test

`src/proteus/interior_struct/dummy.py` (`solve_dummy_structure`, `equilibrate_dummy_structure`, `check_planet_mass`, `refuse_whole_mass_interior`, `restore_structure_mass`, `rescale_mantle_split`, `rewrite_structure_profile`), `refresh_mass_dependent_orbit` in `src/proteus/orbit/wrapper.py`, `apply_structure_mass` in `src/proteus/interior_energetics/wrapper.py`, the mantle profile of `AragogRunner.setup_solver` in `src/proteus/interior_energetics/aragog.py`, and their calls in the init loop and the resume of `src/proteus/proteus.py`. The rule is explained in [How the dummy structure holds the planet mass](../../Explanations/dummy_modules.md#how-the-dummy-structure-holds-the-planet-mass).

## The planet mass and the ppmw budget close on every row

**Why this check exists.** The interior mass and the volatile inventory depend on each other: the inventory is a fraction of the mantle, and the mantle is the interior less the core. A fault in this loop gives a planet that is heavier or lighter than `planet.mass_tot`, or a hydrogen budget that is not the ppmw value of the configuration. The run still goes on without an error message.

**What it tests.** PROTEUS sets up the planet in the init stage, its first 4 coupling iterations. Each of them is an init loop and writes 1 init row of the helpfile (`runtime_helpfile.csv`). The test runs `input/dummy.toml` to 3 yr with the dummy interior, outgassing and atmosphere, once as it is (H 10,000 ppmw of the mantle, labelled 1e4 in the plots) and once with H 50,000 ppmw (5e4). With 50,000 ppmw, the interior mass is below 0.85 Earth masses, which the test also asserts. For each row of the helpfile (`runtime_helpfile.csv`, 1 row per coupling iteration) it computes 2 relative errors:

1. the planet mass error, $M_\mathrm{planet} / (M_\mathrm{tot} + \Delta M_\mathrm{vol}) - 1$, on every row, with $M_\mathrm{tot}$ the value of `planet.mass_tot` in kg and $\Delta M_\mathrm{vol}$ the column `M_volatile_change`;
2. the budget error, $(10^6\, M_\mathrm{H} / M_\mathrm{mantle}) / B_\mathrm{H} - 1$, on every row of the init stage, with $M_\mathrm{H}$ the column `H_kg_total`, $M_\mathrm{mantle}$ the column `M_mantle` and $B_\mathrm{H}$ the H budget in ppmw.

Both errors must be at most 1e-9.

**How we know the right answer.** `planet.mass_tot` is defined as the total planet mass, and a ppmw budget as the mass of the element per million parts of the mantle mass. Both errors are 0 by these definitions.

**Why it matters.** The structure gives the radius and the gravity to the atmosphere and the escape, and the mantle mass to the outgassing. A planet that is 6 % too heavy, as with H 1e4 ppmw when the interior holds all of `planet.mass_tot`, changes all of these.

![Relative errors of the planet mass on every row and of the H budget on every init row, for H at 1e4 and 5e4 ppmw](../../assets/validation/interior_struct_dummy_mass_closure.svg#only-light){ width="90%" }
![Relative errors of the planet mass on every row and of the H budget on every init row, for H at 1e4 and 5e4 ppmw](../../assets/validation/interior_struct_dummy_mass_closure_dark.svg#only-dark){ width="90%" }

**How to read the plot.** The left panel shows the planet mass error against the helpfile row, and the right panel the H budget error against the row of the init stage. Circles are H 1e4 ppmw and squares H 5e4 ppmw. The y-axis is the relative error on a log axis. The dashed line is the pass mark, 1e-9. An error below 1e-12 is drawn at 1e-12, so a point there is round-off. A pass means that every point lies below the dashed line.

**Known limit.** The planet mass error is at most 1e-9 on the init rows of every run, since `check_planet_mass` stops the run there when it is larger. The H budget error is checked on the init rows only. After the init stage the planet mass error holds with an outgassing module that does not set the O total itself ([why](../../Explanations/dummy_modules.md#when-the-planet-mass-moves-after-the-init-stage)); [the Aragog case below](#with-aragog-the-planet-mass-closes-and-falls-by-the-escaped-mass) checks it with Aragog. With CALLIOPE and `planet.fO2_source = "user_constant"`, the value in `input/dummy.toml`, the O total (`O_kg_total`, the mass of oxygen in the planet) follows the oxygen fugacity (fO2) on each step, and `M_planet` ends 0.552 % below `planet.mass_tot` after 22,200 yr, a loss of 3.29e22 kg of O.

??? info "Test details"
    - Reference: the definitions of `planet.mass_tot` (total planet mass) and of a ppmw budget (fraction of the mantle mass).
    - Tolerance: 1e-9 relative on each row; interior mass below 0.85 Earth masses for H 5e4 ppmw.
    - Test id: `tests/integration/test_integration_dummy_mass_budget.py::test_the_planet_mass_and_the_ppmw_budget_close_on_every_row`
    - Command: `pytest tests/integration/test_integration_dummy_mass_budget.py`

## With Aragog the planet mass closes and falls by the escaped mass

**Why this check exists.** Aragog and SPIDER return their own mantle mass after each energetics step. If PROTEUS took `M_int` from that mass, and that mass came from a mantle other than the dummy structure, `M_planet` would move away from `planet.mass_tot` after the init stage, and the gravity and the surface pressure with it, without an error message. Escape must take mass out of the planet, not out of the interior.

**What it tests.** The test runs `input/dummy.toml` with Aragog energetics to 20 yr. The test sets `interior_struct.melting_dir` to Monteux-600, which the configuration requires with Aragog, but the PALEOS mantle equation of state of this file brings its own melting curves, and Aragog uses those. The run takes an entropy table of 150 pressure and 60 entropy points (`interior_struct.zalmoxis.lookup_nP`, `lookup_nS`) that keeps the run short, and there are 3 runs: without escape, with the dummy escape at 1e10 kg/s, and with the same escape, CALLIOPE outgassing and the default oxygen law, `planet.fO2_source = "from_O_budget"`. In the third run the chemistry keeps the oxygen total, so only escape can move the planet mass. The test checks:

1. the planet mass error on every row, as in the first case;
2. on every row after the last init row, `M_int` equals `M_int_struct`, the mass of the last structure solve, exactly, and `M_int_struct` keeps the value of the last init row; `M_mantle` is `M_int` less `M_core`, exactly, and its melt and solid parts add up to `M_mantle` within 1e-12;
3. the fall of `M_planet` since the first row after the init stage equals the escaped mass `esc_kg_cumulative` over the same rows, within 1e-9 of `M_planet`.

The rows from the last init row on must be at 1, 2, 6, 14 and 20 yr. The step cap is `params.dt.maximum`, set to 2 yr, plus `params.dt.maximum_rel` (default 1) times the model time, so the steps grow. Escape skips the first 2 coupling iterations after the init stage, so it acts on the last 2 steps of the 2 escape cases, from 6 to 14 yr and from 14 to 20 yr, the stop time. The test asserts:

- that the last 2 steps of each escape case remove 1e10 kg/s times their length, to 1e-9 relative, and every other step removes nothing;
- that the run without escape removes nothing on any step;
- that the escaped mass is above 100 times the tolerance.

**How we know the right answer.** The planet mass is `planet.mass_tot` plus `M_volatile_change`, and escape lowers `M_volatile_change` and the volatile inventory `M_ele` by the same mass. The interior mass is the structure mass by the rule of [the dummy structure](../../Explanations/dummy_modules.md#when-the-planet-mass-moves-after-the-init-stage).

The same test runs once more with SPIDER energetics and the escape of 1e10 kg/s, with the same limits. SPIDER ends its steps at 1, 2, 5, 12 and 20 yr, so only the number of steps and the stop time are fixed there. This run needs the compiled SPIDER program and is skipped without it. The automatic tests on GitHub do not build SPIDER.

**Why it matters.** Aragog is the default energetics module. Take `input/dummy.toml` with Aragog, on the PALEOS melting curves. With its own Adams-Williamson density profile, the mantle of Aragog holds 5.5 % more mass than the dummy mantle. A run on that mantle gives an `M_planet` of 1.034 times `planet.mass_tot` and a gravity that is 3.6 % too high. After 500 yr its surface pressure is 1.8 % higher and its core-mantle boundary 58 K hotter than in a run on the structure profile (PALEOS v2.0.0 tables, dummy outgassing). The 58 K also include the change of the pressure that Aragog reads.

![Fall of the planet mass against the escaped mass on every row after the init stage, with Aragog energetics](../../assets/validation/interior_struct_dummy_mass_aragog_escape.svg#only-light){ width="70%" }
![Fall of the planet mass against the escaped mass on every row after the init stage, with Aragog energetics](../../assets/validation/interior_struct_dummy_mass_aragog_escape_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The plot shows the fall of `M_planet` against the escaped mass on each row after the init stage, both in units of 1e18 kg: circles without escape, all at 0, and squares with escape. The points of the CALLIOPE run fall on the squares and are not drawn, and the SPIDER run is not drawn. The line marks equality. The tolerance, 1e-9 of `M_planet`, is about 0.006 in these units and too small to see. A pass means that every point lies on the line; the planet mass error and `M_int` are asserted on the same rows and have no plot.

??? info "Test details"
    - Reference: the definition of `planet.mass_tot` and the `M_volatile_change` ledger; `M_int_struct` of the last structure solve.
    - Tolerance: 1e-9 relative; `M_int` equal to `M_int_struct`; escape on exactly the last 2 steps, at the rate of the configuration.
    - Test ids: `tests/integration/test_integration_dummy_mass_budget.py::test_with_aragog_the_planet_mass_closes_and_falls_by_the_escaped_mass`, `tests/integration/test_integration_dummy_mass_budget.py::test_with_spider_the_planet_mass_closes_and_falls_by_the_escaped_mass`
    - Command: `pytest tests/integration/test_integration_dummy_mass_budget.py`

## The Aragog cells hold the mantle of the structure

**Why this check exists.** The dummy structure and Aragog each have a mantle mass. The structure takes the interior mass that closes the planet mass, less the core. Aragog adds up the masses of its mantle cells, thin spherical shells, and these masses weight its energy equation. If the 2 masses differ, the planet cools with another heat content than the mass in the helpfile says. The planet mass alone does not show this fault, since PROTEUS writes the structure mass into the helpfile.

**What it tests.** The test solves the dummy structure for 0.95 Earth masses at 40, 80 and 160 mantle levels (`interior_energetics.num_levels`). The core holds 32.5 % or 1 % of the mass (`interior_struct.core_frac_mode = 'mass'`). PROTEUS then sets up the Aragog solver on this structure, as in a run. The sum of the cell masses of the solver must equal the structure mantle, `M_int_struct` less `M_core`, within 1e-12.

The test also computes 2 wrong masses and asserts that they fail. The first is the trapezoid sum over the levels, which joins the levels by straight lines. It must miss by more than 1e-6. The second is the mass of the cells on Aragog's own Adams-Williamson density profile. It must miss by more than 5 %.

**How we know the right answer.** The mantle has one density, so the integral over a cell is that density times the shell volume, exactly. A unit test compares the density times the volume of the whole mantle with `M_int_struct` less `M_core`, within 1e-12.

**Why it matters.** The heat content of the mantle is proportional to its mass. On its own density profile the mantle of Aragog is 6.0 % too heavy with the core of 32.5 %, and 14.7 % with the core of 1 %. It then cools more slowly than the mantle of the structure.

![Relative error of the mantle mass of Aragog against the number of mantle levels, for the cells of the solver and 2 wrong masses](../../assets/validation/interior_struct_dummy_aragog_cell_mass.svg#only-light){ width="70%" }
![Relative error of the mantle mass of Aragog against the number of mantle levels, for the cells of the solver and 2 wrong masses](../../assets/validation/interior_struct_dummy_aragog_cell_mass_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The x-axis is the number of mantle levels and the y-axis the relative error of the mantle mass, both on log axes. All points are for the core of 32.5 % of the mass. The circles are the cells of the solver. The squares are the trapezoid sum over the levels, and the triangles are the own density profile of Aragog. The dashed line is the pass mark, 1e-12. An error below 1e-14 is drawn at 1e-14. A pass means that the circles lie below the dashed line and all other points above it.

??? info "Test details"
    - Reference: the structure mantle `M_int_struct` less `M_core`, the exact integral of one density over the shell.
    - Tolerance: 1e-12 relative at each level count and core; the 2 wrong masses beyond 1e-6 and 5 %.
    - Test id: `tests/integration/test_integration_dummy_mass_budget.py::test_the_aragog_cells_hold_the_mantle_of_the_structure`
    - Command: `pytest tests/integration/test_integration_dummy_mass_budget.py`

## The cells keep the mantle of the structure during a run

**Why this check exists.** A run solves the structure several times in the init stage, and Aragog reads the stored profile of the structure. A solver that keeps the profile of an earlier solve, or takes another profile, has cells that do not hold the mantle of the structure.

**What it tests.** The test runs `input/dummy.toml` with Aragog energetics to 500 yr and reads the cell masses `mass_s` of each interior snapshot, from 0 yr to 500 yr. Their sum must equal `M_int_struct` less `M_core` of the helpfile row at the same time, within 1e-6. The mantle must cool in the run: the melt fraction at the end must lie below 0.99.

**How we know the right answer.** `M_int_struct` is the mass of the last structure solve, and the cells are the integral of the density of that solve. The column `M_mantle` is no reference here. Without the structure profile in Aragog it would be the sum of the same cells after the init stage, and the test would pass on a wrong mantle.

**Why it matters.** The cell masses set how much heat the mantle must lose before it freezes. The pass mark of 1e-6 is far below the 5.5 % by which the own density profile of Aragog misses.

![Relative error of the summed cell masses in the snapshots of a run to 500 yr](../../assets/validation/interior_struct_dummy_aragog_cell_mass_run.svg#only-light){ width="70%" }
![Relative error of the summed cell masses in the snapshots of a run to 500 yr](../../assets/validation/interior_struct_dummy_aragog_cell_mass_run_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The x-axis is the model time in years and the y-axis the relative error of the mantle mass on a log axis. The circles are the snapshots of the run. The dashed line is the pass mark, 1e-6. The dotted line is the error of Aragog's own density profile on the structure of the same run. An error below 1e-12 is drawn at 1e-12. A pass means that every circle lies below the dashed line.

??? info "Test details"
    - Reference: `M_int_struct` less `M_core` of the helpfile row at the time of the snapshot.
    - Tolerance: 1e-6 relative in each snapshot; melt fraction below 0.99 at 500 yr.
    - Test id: `tests/integration/test_integration_dummy_mass_budget.py::test_the_cells_hold_the_mantle_of_the_structure_during_a_run`
    - Command: `pytest tests/integration/test_integration_dummy_mass_budget.py`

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

## Known limits of the profile that Aragog reads

- The heat flux of Aragog uses the PALEOS table density and not the density of the structure ([why](../../Explanations/dummy_modules.md#which-mantle-aragog-uses-on-the-dummy-structure)). For `input/dummy.toml` with Aragog and `interior_struct.melting_dir = "Monteux-600"` the structure density is 4399 kg m$^{-3}$. The table density runs from 2370 kg m$^{-3}$ at the top of the mantle to 4890 kg m$^{-3}$ at its base at the start. Summed over the volume of the cells it gives 0.868 of the structure mantle at the start and 0.875 after 300 yr (PALEOS v2.0.0 tables, [10.5281/zenodo.24929219](https://doi.org/10.5281/zenodo.24929219), with the separate solid and liquid MgSiO3 tables [10.5281/zenodo.25242964](https://doi.org/10.5281/zenodo.25242964)).
- The pressure and the gravity inside the mantle are straight lines in radius, and both are too high. For the solved interior of `input/dummy.toml` (0.9426 Earth masses), against a shell of the same mass, radii and density, the pressure at the core-mantle boundary is 130.8 GPa and not 121.7 GPa (7.5 % too high). The gravity is too high by up to 11.6 %, at 42 % of the mantle thickness above the core.

## Limits of the solve

- An interior mass outside 0.8 to 2 Earth masses, the fit range of the scaling laws, gives a warning each time a structure solve moves it out of the range. The first solve of a fresh run, at the whole planet mass, is a trial and does not warn. With H 50,000 ppmw `input/dummy.toml` gives 0.774 Earth masses and warns once.
- A non-finite inventory (NaN or infinite) stops the run with an error.
- An inventory at or above the planet mass leaves no interior and stops the run with an error.
- A residual above 1e-10 of the planet mass after 30 solves stops the run with an error.
- A saved run whose interior holds all of `planet.mass_tot`, with the volatiles on top, cannot resume. The check applies when the inventory is above 1e-6 of the planet mass. Start such a run again from t = 0.
- After the init stage an impact solves the structure at `M_int_struct` plus the impactor rock.
- A resumed run saved without `M_int_struct` (stored as 0 or NaN) takes the mass rule of its last init row: `planet.mass_tot` from the configuration, plus `M_volatile_change` of that row, less the inventory of that row. It then adds all the impactor rock accreted up to the last saved row (`M_accreted_rock`), since the configuration value of `planet.mass_tot` holds none of it. A result that is not finite and positive stops the resume.
- Once `M_int_struct` is set, after each energetics step that completes, a structure mantle (`M_int_struct` less `M_core`) or an energetics mantle that is not finite and positive stops the run with `StructureMassError`; with Aragog energetics so does an Aragog mantle that differs from the structure mantle by more than 1e-9 of that mantle. In a run the difference is round-off. The run then writes status 21, an error of the interior. An energetics step that fails and is skipped writes no mass and is not checked.
- A stored `M_int_struct` that is negative or infinite stays on resume. With Aragog energetics the resume then stops with an error that names `M_int_struct` of the last row, before the mantle profile is written. With the other energetics modules the first energetics step that completes stops the run with `StructureMassError`.
- A resumed run with Aragog energetics stops with an error before the mantle profile is written again, in 4 cases ([what to do](../../How-to/troubleshooting.md#resume-stops-on-the-dummy-structure)). The helpfile and the profile files stay as they were. Before these checks the resume has already unpacked archived snapshots, and moved or removed incomplete ones.
    - A saved mass, radius or core density of the row that the run resumes from is not finite and positive (`M_int_struct`, `M_int`, `M_core`, `R_core`, `R_int` or `core_density`).
    - `M_int` of that row is more than 1e-9 off `M_int_struct`. The run then integrated Aragog on another mantle than that of the structure.
    - `interior_energetics.num_levels` is not the number of levels of the run. The resume takes this number from the interior snapshot of that row: the count of the node radii `radius_b`, or, in an older snapshot without them, the count of the cell entropies `entropy_s` plus 1. Only when the snapshot gives neither does it count the rows of the stored profile `zalmoxis_output.dat`. A file that cannot be read, or that holds fewer than 2 levels, then stops the resume.
    - The structure solved at `M_int_struct` gives another `M_core`, `R_core`, `R_int` or `core_density` than the saved row, beyond 1e-9. The configuration has another core (`interior_struct.core_frac` or `core_frac_mode` changed), or `M_int_struct` is not the mass of the last structure solve. Some core changes stop the resume earlier, at the check of the whole-mass interior above, with that check's message.
- Aragog compares its mesh with the one stored in the snapshot after the profile is written. A refusal of that later check, for example for another mesh setting, leaves the rewritten profile in `data/`.

## Other checks of the dummy mass rule

These tests have no plot: each compares a returned number with a closed form or a stored run value, or checks that the code refuses an input. Each table gives the reference and the scope of each.

### The secant solve

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_secant_solve_reaches_the_closed_form_of_a_linear_inventory` | The closed form of the interior mass for an inventory linear in the mantle mass | 2 linear inventories, one above the planet mass at the first trial mass; 1e-10 relative | 2026-12-22 |
| `tests/interior_struct/test_dummy_mass_property.py::test_the_interior_mass_is_the_planet_mass_less_the_inventory_or_the_solve_stops` | The interior mass is `planet.mass_tot` plus `M_volatile_change` less the inventory, or the solve stops with an error | Hypothesis (a property-based test library), 200 random cases, including NaN, inf, 0 and an inventory at or above the planet mass | 2026-12-22 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_secant_solve_warns_outside_the_noack_lasbleis_mass_range` | The fit range 0.8 to 2 Earth masses of Noack & Lasbleis (2020)[^cite-noack2020] | An interior mass below 0.8 Earth masses warns; one inside the range does not | 2026-12-22 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_secant_solve_moves_off_a_zero_first_residual` | The closed form of a linear inventory, from a zero first residual | Inventory with 1e-12 relative noise, 1e-9 relative | 2026-12-22 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_secant_solve_refuses_a_non_finite_inventory` | A NaN inventory stops the solve with an error | 1 NaN inventory on the second solve | 2026-12-22 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_secant_solve_refuses_a_non_finite_inventory_at_entry` | A NaN inventory stops the solve before any structure solve | 1 NaN inventory in the first row | 2026-12-22 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_secant_solve_refuses_an_inventory_at_the_planet_mass` | An inventory at the planet mass leaves no interior and stops the solve | Inventory of 1 and 1 + 1e-12 planet masses | 2026-12-22 |

### The structure and its fit range

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_struct/test_dummy_mass_budget.py::test_a_dummy_solve_outside_the_noack_lasbleis_range_warns` | The same fit range, for every structure solve | 2.1 and 0.79 Earth masses warn; 2.0, 0.8, 0.8 (1 + 1e-12) and 1.0 do not | 2026-12-22 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_a_run_outside_the_noack_lasbleis_range_warns_once` | A mass already outside the fit range does not warn again | 4 solves above 2 and 4 secant solves below 0.8 Earth masses: 2 warnings | 2026-12-22 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_a_fresh_run_warns_on_the_solved_mass_only` | The first solve at the whole planet mass neither warns nor records `M_int_struct` | `planet.mass_tot` 2.03 Earth masses, solved interior mass 1.96 inside the range: no warning; 2.2 Earth masses: 1 warning that names the solved mass | 2026-12-22 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_dummy_core_density_closes_on_the_core_mass` | $\tfrac{4}{3}\pi R_\mathrm{core}^3 \rho_\mathrm{core} = M_\mathrm{core}$ | 0.7 and 2.4 Earth masses, core fraction by mass and by radius, 1e-12 relative | 2026-12-22 |

### Impacts

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/accretion/test_wrapper.py::test_a_post_init_dummy_impact_without_a_structure_mass_is_refused` | A post-init dummy impact needs a finite positive `M_int_struct` | 0, -1, NaN, inf and a missing value; nothing moves before the refusal | 2026-12-22 |
| `tests/accretion/test_wrapper.py::test_a_dummy_structure_impact_keeps_the_planet_mass_on_mass_tot_and_the_ledger` | `M_planet` is `planet.mass_tot` plus `M_volatile_change` after a giant impact | 1 impact with the real dummy solve, 1e-12 relative | 2026-12-22 |
| `tests/accretion/test_wrapper.py::test_a_post_init_dummy_impact_grows_the_structure_mass_by_the_rock` | After the init stage `M_int_struct` grows by the impactor rock (`M_accreted_rock`) | Real dummy solve, O moved by -3.03e22 kg; `M_int` at the structure mass and at 1.034 times it; 1e-12 relative | 2026-12-22 |
| `tests/accretion/test_wrapper.py::test_a_post_init_dummy_impact_keeps_the_oxygen_drift_in_the_planet_mass` | `M_planet` less its target keeps the O the fO2 buffer moved, across an impact | O moved by -3.03e22 kg before the impact, 1e12 kg | 2026-12-22 |

### The mass after an energetics step

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/integration/test_integration_dummy_mass_budget.py::test_every_row_splits_the_solved_mantle_and_takes_the_orbit_from_it` | Melt plus solid mantle equals `M_mantle`; Hill radius, Roche limit and breakup period from `M_int` | Both runs of the first case, every row, 1e-12 relative | 2026-12-22 |
| `tests/integration/test_integration_dummy_mass_budget.py::test_with_calliope_the_planet_mass_moves_by_the_oxygen_the_buffer_takes` | With CALLIOPE, `M_planet` closes on the init rows and then moves by the change of `O_kg_total` | `input/dummy.toml` to 3 yr, 1e-9 relative | 2026-12-22 |
| `tests/interior_energetics/test_wrapper.py::test_run_interior_reports_the_mass_of_the_dummy_structure` | `M_int` is the structure mass and `M_mantle` that mass less the core, whatever mantle mass the energetics returns; the melt share and the gravity follow | Dummy energetics output with a melt share of 0.25 beside `Phi_global` 0.3, of 1.05521, 1 + 8.8e-6 and 1/1.05 times the structure mantle; `M_int` and `M_mantle` exact, melt share and gravity 1e-14 relative | 2026-12-22 |
| `tests/interior_energetics/test_wrapper.py::test_run_interior_keeps_the_energetics_mass_without_a_dummy_structure_mass` | Without a dummy structure mass, `M_int` is the energetics mantle plus the core | Zalmoxis structure; dummy structure with `M_int_struct` 0 or missing; 1e-15 relative | 2026-12-22 |
| `tests/interior_energetics/test_wrapper_structure_mass_property.py::test_an_aragog_mantle_within_the_limit_takes_the_structure_mass` | An Aragog mantle within 1e-9 of the structure mantle passes; `M_int` takes the structure mass and the melt share holds | Hypothesis, 200 cases, core of 1 % to 99 % of the mass, up to 0.999 of the limit on both sides | 2026-12-28 |
| `tests/interior_energetics/test_wrapper_structure_mass_property.py::test_an_aragog_mantle_off_the_structure_mantle_stops_the_run` | A positive Aragog mantle beyond the limit stops the run; the row stays as it was | Hypothesis, 200 cases, core of 1 % to 99 % of the mass: 1.001e-9 to 1e20 of the structure mantle above it, and 1.001e-9 to 0.999 below it | 2026-12-28 |
| `tests/interior_energetics/test_wrapper_structure_mass_property.py::test_the_limit_holds_at_equality_and_not_one_float_beyond` | An Aragog mantle exactly at the limit passes; the next floating-point number beyond it stops the run, and the row stays as it was | Both sides, with a limit of $2^{-30}$ of a mantle of $2^{81}$ kg, an exact floating-point number | 2026-12-28 |
| `tests/interior_struct/test_dummy_aragog_profile_mass.py::test_the_cells_on_the_dummy_profile_hold_the_structure_mantle` | The density times the shell volume, and the cell masses of Aragog's profile class, give `M_int_struct` less `M_core` | 40, 80 and 160 levels, core of 32.5 % and of 1 % of the mass, 1e-12 relative | 2026-12-28 |
| `tests/interior_energetics/test_wrapper_structure_mass_property.py::test_other_energetics_take_the_structure_mass_and_keep_the_melt_share` | With the SPIDER, dummy and boundary energetics any finite positive mantle passes, and the melt share holds | Hypothesis, 200 cases, mantle 1e-3 to 1e3 times the structure mantle, melt fraction 0 to 1; 1e-13 relative | 2026-12-22 |
| `tests/interior_energetics/test_wrapper_structure_mass_property.py::test_a_mantle_that_is_not_finite_and_positive_stops_the_run` | An energetics mantle or a structure mantle that is not finite and positive stops the run, each with its own message; the row stays as it was | Energetics mantle 0, -0, negative, NaN, inf and -inf; `M_int_struct` at and below `M_core`, negative, NaN and inf; with the Aragog, SPIDER, dummy and boundary energetics | 2026-12-22 |
| `tests/interior_energetics/test_aragog.py::test_setup_solver_takes_the_mantle_profile_of_the_structure` | Aragog reads `zalmoxis_output.dat` (`eos_method` 2) on a dummy or Zalmoxis structure, and on a SPIDER structure `spider_mesh.dat` where that file exists, else the Adams-Williamson profile (`eos_method` 1) | Dummy and SPIDER with and without `spider_mesh.dat`, Zalmoxis | 2026-12-22 |
| `tests/interior_energetics/test_wrapper.py::test_run_interior_records_an_interior_error_for_a_structure_without_a_mantle` | A structure mass at the core mass stops the run with status 21 and the reason, before `M_int` is written | `M_int_struct` equal to `M_core`, dummy energetics | 2026-12-28 |

### Resume

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_struct/test_dummy_mass_budget.py::test_a_resumed_run_without_the_structure_mass_takes_it_from_the_mass_rule` | A resumed run without `M_int_struct` takes the mass rule of the last init row plus all the rock accreted up to the last saved row, not its `M_int` | 0 and NaN, with an Aragog `M_int` on the init row; 1e-15 relative | 2026-12-22 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_a_resumed_run_keeps_a_stored_structure_mass` | Only the zero fill is restored | -1, inf and a positive stored value stay | 2026-12-22 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_a_resumed_run_whose_mass_rule_is_not_a_mass_is_refused` | A mass rule that is not finite and positive refuses the resume and names both rows | Inventory of 2 Earth masses on the last init row; inf and NaN rock on the last row | 2026-12-22 |
| `tests/integration/test_integration_dummy_mass_budget.py::test_a_run_saved_without_the_structure_mass_resumes_across_an_impact` | A real run saved without `M_int_struct` takes a later impact on its saved structure mass plus the rock | `input/dummy.toml` with CALLIOPE, saved at 3 yr: 1 impact at 3.5 yr, or 4 impacts at 1, 2, 3 and 4 yr (in the init stage and on both sides of the save); 1e-9 relative | 2026-12-22 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_a_resumed_run_row_is_refused_only_under_the_whole_mass_interior` | A row whose interior holds all of `planet.mass_tot` cannot resume | 6 stored rows of real runs, with the dummy, Aragog and SPIDER energetics | 2026-12-22 |
| `tests/integration/test_integration_dummy_mass_budget.py::test_a_dummy_run_resumes_after_a_wet_impact` | A run of the dummy structure resumes after a wet impact (a giant impact that delivers volatiles) in the init stage or after it | `input/dummy.toml` with CALLIOPE and 1 wet impact at 1 or 2 yr, 3 yr then resumed to 4 yr | 2026-12-22 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_resume_check_takes_the_rock_an_impact_added_before_the_row` | The resume check adds the rock of impacts before the row to `planet.mass_tot` | 0.1 Earth masses of rock, inventory 1e-3 Earth masses | 2026-12-22 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_resume_check_takes_the_ledger_of_the_row` | The resume check adds `M_volatile_change` of the row to the interior it expects | `M_volatile_change` of -0.2 Earth masses, inventory 1e-3 Earth masses | 2026-12-22 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_resume_check_refuses_an_inventory_that_leaves_no_interior` | An inventory at or above `planet.mass_tot` plus the accreted rock is refused with its own message | Inventories of 1.0 and 1.2 times that mass, core fraction by mass and by radius | 2026-12-22 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_resume_check_refuses_a_non_finite_last_init_row` | A NaN in the rock, the inventory or the core of the last init row is refused | 1 solved row with each of the 3 values set to NaN | 2026-12-22 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_resume_check_names_a_non_finite_input` | The refusal names the non-finite input of the last init row | NaN in the rock, the inventory, the core and `M_volatile_change` | 2026-12-22 |
| `tests/interior_struct/test_dummy_mass_budget.py::test_the_resume_refusal_starts_at_an_inventory_of_1e_6_of_the_planet` | Rows above an inventory of 1e-6 of the planet mass are refused only when the interior of the row holds all of `planet.mass_tot` | Inventories of 5e-7, 3e-6 and 1e-3 of the planet mass | 2026-12-22 |
| `tests/test_proteus.py::test_only_a_resumed_dummy_run_checks_the_mass_rule_of_its_last_init_row` | A resumed dummy run checks the mass rule on its last init row before the impacts grow `planet.mass_tot`; with Aragog it then writes the mantle profile of its restored structure mass once, before the accretion state is restored | Resume with the Aragog and the dummy energetics, a SPIDER structure, a fresh start with Aragog | 2026-12-22 |
| `tests/interior_struct/test_dummy_resume_profile_property.py::test_a_resumed_row_gets_its_own_profile_back_after_an_impact` | After a heavier solve replaced the profile, the resume writes the profile of the row again, bitwise, from `M_int_struct` and leaves the row as it was | Hypothesis, 10 cases, 0.8 to 2 Earth masses, 1e-6 to 0.5 Earth masses of rock, core fraction by mass and by radius | 2026-12-28 |
| `tests/interior_struct/test_dummy_aragog_profile_mass.py::test_a_resume_with_another_core_is_refused` | A configuration with another core than the run refuses the resume; the row and every profile file of the run stay as they were | `core_frac` 0.325 to 0.3 and to 0.325 (1 + 1e-6); `core_frac_mode` mass to radius | 2026-12-22 |
| `tests/interior_struct/test_dummy_aragog_profile_mass.py::test_each_saved_core_value_must_match_the_structure_of_the_row` | A saved core value 2e-9 off the structure at `M_int_struct` refuses the resume and names the value; 5e-10 off passes; the row and the run files stay as they were | `M_core`, `R_core`, `R_int` and `core_density`, off to both sides | 2026-12-22 |
| `tests/interior_struct/test_dummy_aragog_profile_mass.py::test_a_saved_value_that_is_not_finite_and_positive_is_refused` | A last row with a saved mass, radius or core density that is not finite and positive refuses the resume, names the value and changes no file | `M_int_struct`, `M_int`, `M_core`, `R_core`, `R_int` and `core_density` at NaN, 0, negative, inf, -inf, None and a missing value | 2026-12-22 |
| `tests/interior_struct/test_dummy_aragog_profile_mass.py::test_a_run_on_another_mantle_profile_is_refused` | A last row whose `M_int` is not `M_int_struct` refuses the resume, says to start again and changes no file | `M_int` at 1.034, 1 + 2e-9 and 1 - 2e-9 times `M_int_struct`; 1 + 5e-10 passes | 2026-12-22 |
| `tests/interior_struct/test_dummy_aragog_profile_mass.py::test_a_resume_with_another_level_count_is_refused` | A `num_levels` that is not the level count of the snapshot, or of the stored profile without a snapshot, refuses the resume, names the file and changes no file | 79 and 81 against 80 levels, in the profile, in the snapshot radii and in the snapshot entropies | 2026-12-22 |
| `tests/interior_struct/test_dummy_aragog_profile_mass.py::test_a_snapshot_level_count_is_refused_without_a_profile` | The snapshot alone refuses another `num_levels` when the profile file is missing, and the resume writes no profile | 79 against 80 levels, from the snapshot radii and from the snapshot entropies | 2026-12-22 |
| `tests/interior_struct/test_dummy_aragog_profile_mass.py::test_a_cut_profile_is_written_again_when_the_snapshot_has_the_levels` | With a level count from the snapshot, a cut profile does not stop the resume, and the resume writes it again, bitwise | Profile cut after row 39 of 80 and inside row 40; count from the snapshot radii and from the snapshot entropies | 2026-12-22 |
| `tests/interior_struct/test_dummy_aragog_profile_mass.py::test_a_profile_cut_in_a_row_is_refused_without_a_snapshot` | A profile that cannot be read stops the resume when no snapshot gives a level count; the message names the file and says to start again, and every file stays as it was | Profile cut inside row 40 of 80, no snapshot | 2026-12-22 |
| `tests/interior_struct/test_dummy_aragog_profile_mass.py::test_a_profile_with_fewer_than_2_levels_is_refused_without_a_snapshot` | A profile with fewer than 2 levels gives the same message, and not a request to set `num_levels` to 0 or 1; every file stays as it was | Profile with the header only, an empty file, a file cut in its first row, and a file with 1 level, no snapshot | 2026-12-28 |
| `tests/interior_struct/test_dummy_aragog_profile_mass.py::test_the_snapshot_radii_count_before_its_entropies` | A snapshot whose radii and cell entropies disagree gives the count of the radii | 80 radii, 60 entropies | 2026-12-22 |
| `tests/interior_struct/test_dummy_aragog_profile_mass.py::test_a_resume_without_a_profile_folder_writes_the_profile_of_the_row` | Without stored files there is no level count to compare, and the resume writes the profile of the row, bitwise | 80 levels, no `data/` folder | 2026-12-22 |
| `tests/test_proteus.py::test_a_refused_profile_rewrite_stops_the_resume_before_the_accretion_state` | A refused profile rewrite writes status 20 and stops the resume before the accretion state is restored | Dummy structure, Aragog energetics, the rewrite patched to refuse | 2026-12-22 |
| `tests/integration/test_integration_dummy_mass_budget.py::test_a_run_with_aragog_resumes_on_the_profile_of_its_row` | A resumed run holds the structure mantle of its row, and after the impact that of the grown planet | `input/dummy.toml` with Aragog, stopped at 5 yr with the profile of a planet 0.1 Earth masses heavier on disk, resumed across an impact at 20 yr to 30 yr; cells within 1e-6, `M_int_struct` within 1e-12 | 2026-12-28 |

## Last verified
2026-12-28

[^cite-noack2020]: L. Noack, M. Lasbleis, *[Parameterisations of interior properties of rocky planets. An investigation of planets with Earth-like compositions but variable iron content](https://doi.org/10.1051/0004-6361/202037723)*, Astronomy & Astrophysics, 638, A129, 2020. [SciX](https://scixplorer.org/abs/2020A%26A...638A.129N/abstract).
