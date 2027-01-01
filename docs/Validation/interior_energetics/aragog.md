# Aragog heat fluxes

## What this page checks

This page checks 4 results of the Aragog interior solver: the buoyancy of partly molten rock, the heat flux out of the core, the rows that a run writes while the base of the mantle freezes, and the radiogenic power of the mantle.
If the core loses too little heat, or the radiogenic power is wrong, the planet cools at the wrong rate.
The buoyancy law sets how much heat convection carries through partly molten rock.

The [buoyancy case](#buoyancy-of-partly-molten-rock) checks that Aragog computes the law that the config selects.
4 cases check whether heat leaves a hot core under a convecting mantle, on meshes of different resolutions.
The mixing length (`interior_energetics.mixing_length`) sets this flux: it is how far mantle rock moves before it mixes with its surroundings.
Another case checks the [extra rows](#extra-rows-while-the-lowest-mantle-cell-freezes) at the melt levels of the lowest cell.
The [last case](#the-radiogenic-power-is-that-of-the-silicate-earth) compares the power from radioactive decay with a published budget of the Earth and with a hand calculation.
Each case compares the code with a physical requirement, a reference run, published values or a hand calculation.
The test details give the tolerance and the command to repeat the check.

### Which settings apply

PROTEUS uses `interior_energetics.mixing_length = "constant"` by default.
Aragog requires this choice for `core_bc = "energy_balance"` and `core_bc = "gradient"`, because `nearest` gives zero length at the core boundary.
[Mixing-length theory](https://proteus-framework.org/aragog/Explanations/mixing_length.html) explains both choices.
The same field selects the SPIDER mixing length (`-mixing_length 1` for `nearest`, 2 for `constant`).
For either solver, a change at resume requires `interior_energetics.aragog.allow_resume_law_change = true`.
This permission does not override the restriction on the Aragog core boundary.

### Separation heat

The setting `interior_energetics.aragog.separation_follows_temperature` stops the heat of melt and crystals where it would flow from [cold to hot rock](../../Explanations/model.md#heat-transfer-by-melt-and-crystals).
Aragog checks the physics of this limit: a [closed column](https://proteus-framework.org/aragog/Validation/separation_flux.html#thermal-equilibrium-in-a-closed-column) must end at one temperature, with the melt profile that follows from it.
PROTEUS adds no physics to the limit, so its unit tests check 2 things: the setting reaches both solver paths of Aragog, and a resumed run keeps it.

??? info "Test details"
    Run the 4 tests with an Aragog that has this setting:

    ```console
    pytest tests/interior_energetics/test_aragog.py::test_every_shared_phase_field_reaches_the_numpy_and_the_jax_path \
        tests/interior_energetics/test_aragog_phase.py::test_independent_separation_keywords \
        tests/interior_energetics/test_resume_laws.py::test_resume_temperature_law \
        tests/interior_energetics/test_resume_laws.py::test_invalid_temperature_law
    ```

## Terms of this page

- CMB: the core-mantle boundary.
- $T_\mathrm{cmb}$: the temperature of the bottom cell of the mantle, in K. Aragog reports it as the core temperature, as SPIDER does; it follows the core only while heat flows out of the core.
- $F_\mathrm{cmb}$: the heat flux out of the core at the CMB, in W m$^{-2}$; positive means heat flows from the core into the mantle.
- Row: one line of the run output `runtime_helpfile.csv`; PROTEUS writes one row per coupling step.
- Eddy diffusivity: the diffusivity, in m$^2$ s$^{-1}$, through which convection carries heat in the mixing-length model. It is 0 at a stable node, where the entropy does not fall with height; the CMB node is the exception, because it copies the diffusivity of the node above it.
- `constant`: the mixing length is 0.25 times the thickness of the mantle everywhere in the mantle.
- `nearest`: the mixing length is the distance to the nearer of the 2 boundaries, so it goes to 0 at the CMB and at the surface.
- Mesh: Aragog divides the mantle into cells, thin spherical shells. A uniform mesh has cells of equal thickness. A mesh with a CMB cell has a thin bottom cell, here 1500 m or 3000 m thick.
- Dip: a row after 10 kyr with $F_\mathrm{cmb}$ below 100 W m$^{-2}$.
- Lose the heat flux: 3 or more dips in a row. The test names call this "decouple".

## How the runs were made

The 4 mixing-length cases use PALEOS v1 and the lid-seal tutorial configuration (`input/tutorials/tutorial_lid_seal.toml`, 1 Earth mass) for 100 kyr, except the fourth case, which uses a planet of 1.5 Earth masses for 300 kyr.
Each run sets the mesh and the mixing length in its configuration.
The tool `tools/verification/mixing_length/cmb_flux.py` names the settings of each run and stores $T_\mathrm{cmb}$ and $F_\mathrm{cmb}$ of every row of the 12 runs in `tests/data/mixing_length/cmb_flux.npz`, with the PROTEUS and Aragog commits of the runs.
The 4 mixing-length tests read this file.
When you set up a new Aragog run, PROTEUS rejects `mixing_length = "nearest"` with `core_bc = "energy_balance"`.
The radiogenic power test starts from `input/dummy.toml` and uses Aragog with PALEOS v2, a set of equation-of-state tables of the mantle rock.
It takes the structure from Zalmoxis and runs PROTEUS 5 times for 150 years, each time from another age of the star.
Each run starts from a molten mantle with 4000 K at the surface and about 7060 K at its base, with tidal heating off.
The table lists the 6 `reference_pinned` tests on this page.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_energetics/test_mixing_length_validation.py::test_the_constant_length_keeps_the_cmb_flux_coupled_on_every_mesh` | Heat leaves a hot core under a convecting mantle; the same result on every mesh | `constant` on 4 meshes: at most 2 dips in a row, no step of $T_\mathrm{cmb}$ below -10 K after 2 kyr, $T_\mathrm{cmb}$ at 100 kyr within 25 K. | 2026-11-14 |
| `tests/interior_energetics/test_mixing_length_validation.py::test_the_nearest_length_decouples_on_80_nodes_and_on_the_3000_m_cell_only` | The same requirement, shown not met by `nearest` | `nearest` on 3 meshes: dips for more than 10 kyr on 2 meshes, none on the finest. | 2026-11-14 |
| `tests/interior_energetics/test_mixing_length_validation.py::test_the_constant_length_keeps_the_flux_coupled_with_the_rheology_on` | As the first case | `constant` with the rheology on, against `nearest`. | 2026-11-14 |
| `tests/interior_energetics/test_mixing_length_validation.py::test_a_15_earth_mass_planet_keeps_its_core_temperature_under_the_default` | A run of the same configuration that sets `constant` in its file | 1.5 Earth masses: $T_\mathrm{cmb}$ at 300 kyr within 1 K of 5195.6 K on the uniform mesh; on both meshes no row with $|F_\mathrm{cmb}|$ below 1 W m$^{-2}$ and at most 2 dips in a row. | 2026-12-04 |
| `tests/integration/test_slow_core_transition.py::test_the_levels_against_a_run_with_short_steps` | The same run with steps of 12 yr and no melt levels | 0.7 Earth masses with 32 melt levels: the time of each later level within 1 %, the first level in the step of 12 yr in which the cell starts to freeze (0.1 % of the time beyond each end is allowed), and the mean heat flux out of the core between 2 levels within 2 %. | 2026-12-28 |
| `tests/integration/test_slow_radiogenic_power.py::test_the_radiogenic_power_is_that_of_the_silicate_earth` | McDonough et al. (2020)[^cite-mcdonough2020] Table 3; Ruedas (2017)[^cite-ruedas2017] Table 2 | Radiogenic power at 5 ages from 0.1 to 4.5 billion years: within 2 % of the published budget and within 0.3 % of the hand calculation. | 2026-12-24 |

## Buoyancy of partly molten rock

**Why this check exists.**
The value of `mush_buoyancy` must reach both the NumPy and the JAX path of Aragog.
If it does not, convection in partly molten rock uses another law than the selected one.

**What it tests.**
PROTEUS reads each [law](../../Explanations/model.md#buoyancy-of-partly-molten-rock) from a TOML file and builds the Aragog phase properties on small test tables, with and without the temperature limit on separation heat.
In these tables, temperature is proportional to entropy at fixed pressure, and the solid and melt densities are 4500 and 4050 kg/m³.
At a melt mass fraction of 0.25, the buoyancy coefficient $\alpha T/c_p$ (kg K/J) must follow the selected law.
Here $\alpha$ is the thermal expansivity (1/K), $T$ the temperature (K) and $c_p$ the heat capacity for convection (J/kg/K).
A second test checks that a change of the law on resume needs explicit permission.

**How we know the right answer.**
The phase densities of the test tables are constant, so each law follows by hand from these densities and the temperatures of the tables.
At this state the 2 laws differ by more than 1 %.
Aragog compares the laws themselves with [differences of tabulated volumes](https://proteus-framework.org/aragog/Validation/mush_buoyancy.html).

**Why it matters.**
The buoyancy sets how much heat convection carries through partly molten rock.

**Known limit.**
The first test needs an installed Aragog with `mush_buoyancy`. Without it, pytest skips its 4 cases and only the resume test runs.

??? info "Test details"
    - Reference: both laws by hand from the phase densities and temperatures of the test tables. The expected $\alpha$ passes through the function that Aragog uses to keep it positive.
    - Tolerance: relative `1e-10` for the NumPy and the JAX value.
    - Test ids: `tests/interior_energetics/test_aragog_rheology_settings.py::test_mush_buoyancy_from_toml_to_adiabat` and, for the resume, `tests/interior_energetics/test_resume_laws.py::test_mush_buoyancy_and_temperature_limit_resume_independently`.

    ```console
    pytest tests/interior_energetics/test_aragog_rheology_settings.py::test_mush_buoyancy_from_toml_to_adiabat \
        tests/interior_energetics/test_resume_laws.py::test_mush_buoyancy_and_temperature_limit_resume_independently
    ```

## The constant length keeps the heat flux out of the core on every mesh

**Why this check exists.**
Aragog gives the CMB node the eddy diffusivity of the first node above it, as SPIDER does, so the flux out of the core follows that node.
If that node turns stable, its diffusivity is 0, and the flux out of the core falls to about 0.
The test fails if, on any of the 4 meshes, 3 rows in a row have $F_\mathrm{cmb}$ below 100 W m$^{-2}$ after 10 kyr.

**What it tests.**
4 runs with `constant`: uniform meshes of 80 and 160 nodes, and meshes of 80 nodes with a CMB cell of 1500 m and of 3000 m.
The 3000 m cell is the default of PROTEUS.
After 10 kyr, no 3 consecutive rows may be dips; after 2 kyr, no step of $T_\mathrm{cmb}$ between 2 rows may fall by more than 10 K.
$T_\mathrm{cmb}$ at 100 kyr of the 4 runs must lie within 25 K of each other.
The test also asserts that the uniform meshes have no dip; a separate test holds the dips of the 2 meshes with a CMB cell (see the known limit).

**How we know the right answer.**
The core is hotter than the mantle above it, and that mantle convects, so heat must flow out of the core.
The test accepts single or double rows without this flux (see the known limit below), but not 3 in a row.
A model with a correct boundary treatment gives the same $T_\mathrm{cmb}$ on a coarse and on a fine mesh, so the test asks that $T_\mathrm{cmb}$ at 100 kyr of the 4 meshes lie within 25 K of each other; they lie within 7.64 K.
Because $T_\mathrm{cmb}$ is the temperature of the bottom cell, the thickness of that cell enters this comparison.
The 160-node mesh is the finest of the 4: its cells are about half as thick as on the 80-node mesh.

**Why it matters.**
$F_\mathrm{cmb}$ sets how fast the core cools, and with it the heat that reaches the base of the mantle.
A run that loses this flux keeps the heat in the core for tens of thousands of years, while the bottom cell of the mantle cools.
In the `nearest` runs of the next case, that cell becomes up to 237 K (80 nodes) and 302 K (3000 m cell) colder than in the `constant` run of the same mesh.

![Absolute heat flux out of the core against time for the constant mixing length on 4 meshes](../../assets/validation/interior_energetics_aragog_constant_cmb_flux.svg#only-light){ width="80%" }
![Absolute heat flux out of the core against time for the constant mixing length on 4 meshes](../../assets/validation/interior_energetics_aragog_constant_cmb_flux_dark.svg#only-dark){ width="80%" }

**How to read the plot.**
The x-axis is the time in kyr, from 2 kyr on.
The y-axis is $|F_\mathrm{cmb}|$ in W m$^{-2}$ on a log scale, one line per mesh.
The dashed line marks 100 W m$^{-2}$.
The lines stay above it, apart from single rows on the 2 meshes with a CMB cell.
A triangle marks a row with $F_\mathrm{cmb} < 0$: the log axis shows its absolute value, so such a row can lie above the dashed line and is still a dip.
The test counts the signed flux, including negative values marked by triangles.
After 10 kyr, 3 consecutive rows below 100 W m$^{-2}$ fail the flux check.

**Known limit.**
With a CMB cell, `constant` gives single dips: 3 rows on the 3000 m cell, at 22.0, 28.4 and 38.1 kyr, and 2 rows on the 1500 m cell.
The next row has a flux above 100 W m$^{-2}$ again, and $T_\mathrm{cmb}$ never rises by more than 0.61 K between 2 rows.
In each of these 5 dip rows $F_\mathrm{cmb}$ is negative: heat flows from the mantle base into the core.
In the 3000 m run, the 1500 m run and the tight-tolerance run further below (9 dip rows in all), 6 rows have $F_\mathrm{cmb}$ between -110 and -3921 W m$^{-2}$ and 3 rows between -0.01 and -0.1 W m$^{-2}$; the largest rise of $T_\mathrm{cmb}$ between 2 rows is 0.78 K, in the tight-tolerance run.
Each dip falls on a row in which `T_magma` falls by more than 25 K while `Phi_global` rises (3 of 4 such rows on the 3000 m cell, 2 of 3 on the 1500 m cell); the uniform meshes have no such row after 10 kyr, and no dip.
At the end of every dip row on the 3000 m and the 1500 m cell the whole mantle is in one state: the net heat flux is below 1.02 W m$^{-2}$ from the CMB up to the top 2 to 4 cells, because in the mush the convective and the mixing flux cancel; each reaches $1.2 \times 10^{12}$ to $2.2 \times 10^{12}$ W m$^{-2}$.
In that state the entropy gradient at the CMB, which the solver carries as a state, ends the step at a small positive value, and the CMB node copies the eddy diffusivity of the node above ($2.5 \times 10^{7}$ to $2.9 \times 10^{7}$ m$^2$ s$^{-1}$), so the end flux at the CMB is about -0.01 W m$^{-2}$; the more negative row values, which are means over the step, need a positive gradient during the step, which the stored end states do not show.
Over each dip row the core heat capacity times the rise of $T_\mathrm{cmb}$ is 94 % to 100 % of the heat that the row flux carries into the core; in the other rows the same sum lies between 90 % and 106 %, so it gives the sign and the size of the heat flow, not a closure of the core balance.
The same state, with the net flux below 1.02 W m$^{-2}$ up to the top 2 to 6 cells, also ends steps without a dip: 3 times on 80 nodes, 4 times on 160 nodes, and once on the 1500 m cell, at 21.4 kyr; only in the dips at 22.0 and 28.4 kyr does it last through a whole step.
At the default tolerance setting the absolute tolerance of this gradient in the solver is $10^{-8}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$, 2000 to 2600 times the gradient around the dips, and on all 4 meshes the gradient is below it in about 60 % of the solves after 2 kyr.
A run with only this tolerance set to $4 \times 10^{-16}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$, $2.5 \times 10^{7}$ times tighter, still has dips: 4 rows instead of 3, down to -3921 W m$^{-2}$, 2 of them in consecutive rows, with $T_\mathrm{cmb}$ at 100 kyr within 0.02 K of this run.
A single-row value of $F_\mathrm{cmb}$ therefore depends on the tolerance of the CMB gradient, while $T_\mathrm{cmb}$ at 100 kyr changes by less than 0.02 K.
So tightening the tolerance of the CMB gradient does not remove the dips, and whether a run has single or double dip rows depends on solver details; why the dips occur is not known.
The test therefore accepts 2 dips in a row and sets no limit on a negative $F_\mathrm{cmb}$ or on a rise of $T_\mathrm{cmb}$ in a dip row; the tight-tolerance run also passes it.
A fix of these dips belongs to the Aragog issue [#113](https://github.com/FormingWorlds/aragog/issues/113), which tracks a treatment of the CMB node; until then, the dips are a known limit of `constant` on a mesh with a CMB cell, which includes the default mesh (3000 m cell).
The aragog mesh study that supports the 3000 m cell runs the core module and the `nearest_boundary` length; for the defaults of PROTEUS, the `energy_balance` boundary and `constant`, the runs of this page are the check, and they show the dips only on meshes with a CMB cell.

??? note "The dips in the run log"
    - On the 3000 m cell the run log (`output/c3000_constant/aragog.log` of the run, not in the repository) gives the gradient as $-3.9 \times 10^{-12}$ to $-5.0 \times 10^{-12}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$ in the rows around the dips, and $+1.9 \times 10^{-17}$ to $+2.3 \times 10^{-17}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$ at the end of each dip row.
    - At 22.0 and 28.4 kyr the gradient starts and ends the step at this value: $F_\mathrm{cmb}$ is -0.011 W m$^{-2}$, and $T_\mathrm{cmb}$ changes by less than $10^{-5}$ K in the row.
    - At 38.1 kyr the gradient reaches this value within the step; the mean flux of the row, -595.5 W m$^{-2}$, needs a larger positive gradient during the step.
    - The 2 dips on the 1500 m cell, -110.4 and -322.5 W m$^{-2}$, end the step at $+2.0 \times 10^{-17}$ and $+2.3 \times 10^{-17}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$, as at 38.1 kyr.
    - In the interior snapshots of the runs (not in the repository) the eddy diffusivity of the CMB node equals that of the node above in every dip row, and the convective flux of the snapshot equals $-\kappa_h \rho T$ times the CMB gradient.
    - The core heat capacity in this sum is the core mass times its heat capacity (450 J kg$^{-1}$ K$^{-1}$) times the ratio of the mean core temperature to $T_\mathrm{cmb}$ (1.147); the heat that crosses the CMB is the row flux times the CMB area times the row length. In the other rows the range is the 5 % to 95 % range of the 590 rows per run after 5 kyr with $|F_\mathrm{cmb}|$ above 500 W m$^{-2}$. The mantle side of the balance is not resolved: the heat to the core is at most 0.3 % of the heat that leaves through the surface in the same row.
    - A run with the planet mass changed by 1 part in $10^{12}$ has its 3 dips within 1 yr of the same times, so the times come from the model, not from round-off; a tolerance effect is also the same in both runs, so this does not rule out a numerical cause. In that run $F_\mathrm{cmb}$ in the dips at 22.0 and 28.4 kyr is 1.6 and 1.0 W m$^{-2}$, not -0.011 W m$^{-2}$; the run with the rheology on (the third case) has dips at the same 2 times, with 4.6 and -0.011 W m$^{-2}$.

??? info "Test details"
    - Reference: heat flows out of a hot core under a convecting mantle; for the mesh comparison, the spread of $T_\mathrm{cmb}$ at 100 kyr over the 4 meshes.
    - Tolerance: at most 2 dips in a row after 10 kyr; steps of $T_\mathrm{cmb}$ of at least -10 K after 2 kyr; spread of $T_\mathrm{cmb}$ at 100 kyr at most 25 K.
    - Test id: `tests/interior_energetics/test_mixing_length_validation.py::test_the_constant_length_keeps_the_cmb_flux_coupled_on_every_mesh`
    - The dips of the known limit: `tests/interior_energetics/test_mixing_length_validation.py::test_known_limit_single_cmb_flux_dips_on_the_cmb_cell_meshes_aragog_issue_113`, a unit test that the command below does not run; a change of the CMB node (Aragog issue #113) changes this test only.
    - The measure of dips and steps is checked on a hand-made series: `tests/interior_energetics/test_mixing_length_validation.py::test_the_dip_measure_counts_consecutive_rows_after_10_kyr`; the stored file is checked for every case and its commits: `tests/interior_energetics/test_mixing_length_validation.py::test_the_stored_runs_hold_every_case_and_name_their_commits`.
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_mixing_length_validation.py --validation-plots`

## The nearest-boundary length loses the heat flux on the meshes of 80 nodes

**Why this check exists.**
This case shows why PROTEUS does not use `nearest` by default.
With `nearest`, the mixing length at the node above the CMB is its distance to the CMB, so it depends on the mesh.
The test fails if the 2 meshes of 80 nodes do not lose the heat flux, or if the 160-node mesh does.

**What it tests.**
3 runs with `nearest`: uniform meshes of 80 and 160 nodes, and 80 nodes with the 3000 m CMB cell.
On the 80-node uniform mesh and on the 3000 m cell, the dips must last more than 10 kyr.
On the 160-node mesh, no row after 10 kyr may be a dip.

**How we know the right answer.**
The requirement is the same as in the case above, and here the 2 meshes of 80 nodes do not meet it.
Counted from the last row above 100 W m$^{-2}$, the dips last 27.0 kyr on the 80-node mesh and 30.0 kyr on the 3000 m cell, with $F_\mathrm{cmb}$ below 1 W m$^{-2}$ in each dip row.
In these dips the entropy gradient at the CMB, the state the solver carries, reaches -0.137 (80 nodes) and -1.33 J kg$^{-1}$ K$^{-1}$ m$^{-1}$ (3000 m cell) in the run logs, large and negative: the flux is lost through an eddy diffusivity of 0, copied from the stable node above, not through the gradient.
On 160 nodes the flux stays above 359 W m$^{-2}$.
So the loss depends on the mesh, not on the planet.
The bottom cell of the 160-node mesh is about half as thick as on the 80-node mesh and thicker than the 3000 m cell, so the thickness of the bottom cell alone does not decide it; which property of the mesh does is not known.

**Why it matters.**
This case is the reason for the default: on the meshes PROTEUS uses, `nearest` makes the core lose the heat flux for about 30 kyr.

![Absolute heat flux out of the core against time for the nearest-boundary mixing length on 3 meshes](../../assets/validation/interior_energetics_aragog_nearest_cmb_flux.svg#only-light){ width="80%" }
![Absolute heat flux out of the core against time for the nearest-boundary mixing length on 3 meshes](../../assets/validation/interior_energetics_aragog_nearest_cmb_flux_dark.svg#only-dark){ width="80%" }

**How to read the plot.**
The axes are as in the plot above.
The lines of the 80-node mesh and of the 3000 m cell fall below the dashed line, to about 1 W m$^{-2}$ and lower, for about 30 kyr.
When the flux returns, one row reaches 2.6 times $10^5$ W m$^{-2}$ on the 3000 m cell at 48.6 kyr, and 4.5 times $10^5$ W m$^{-2}$ on the 80-node mesh at 57.5 kyr: the heat held in the core leaves it.
The line of the 160-node mesh stays above the dashed line.
A pass means exactly this pattern: the 2 meshes of 80 nodes lose the heat flux for more than 10 kyr and the 160-node mesh does not.

**Known limit.**
The `constant` length departs from published models, because it does not go to 0 at the boundaries.
Abe (1997)[^cite-abe1997] and Bower et al. (2018)[^cite-bower2018] use the distance to the nearest boundary as the mixing length; Bower et al. (2018) take a constant length only in their simplified model: 1/4 of the planetary radius.
For the Earth this is about half the thickness of the mantle, so about twice the length of `constant`.
Tachinami et al. (2011)[^cite-tachinami2011] use 0.82 times this distance, and Wagner et al. (2019)[^cite-wagner2019] calibrate a profile that also goes to 0 at both boundaries.
The Aragog issue [#113](https://github.com/FormingWorlds/aragog/issues/113) tracks a CMB treatment for `nearest`.

??? info "Test details"
    - Reference: the requirement of the first case, which `nearest` does not meet on the meshes of 80 nodes.
    - Tolerance: a span of dips longer than 10 kyr on the 2 meshes of 80 nodes; 0 dips after 10 kyr on 160 nodes.
    - Test id: `tests/interior_energetics/test_mixing_length_validation.py::test_the_nearest_length_decouples_on_80_nodes_and_on_the_3000_m_cell_only`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_mixing_length_validation.py --validation-plots`

## The constant length keeps the heat flux with the rheology on

**Why this check exists.**
With the rheology on, the viscosity of solid rock depends on temperature, pressure and stress, and a stagnant lid can form at the surface ([Solid-state convection](https://proteus-framework.org/aragog/Explanations/solid_state_convection.html)).
The viscous part of the eddy diffusivity then uses a length of its own, which goes to 0 at both boundaries.
The test fails if `constant` loses the heat flux in this setup.

**What it tests.**
The 3000 m CMB cell with the rheology on (`interior_energetics.aragog.rheology.enabled = true`), once with `constant` and once with `nearest`.
For `constant`, no 3 consecutive rows may be dips after 10 kyr, and no step of $T_\mathrm{cmb}$ may fall by more than 10 K after 2 kyr.
The `nearest` run is shown for comparison; the test does not bound it.

**How we know the right answer.**
The requirement is that of the first case.
The viscous part of the diffusivity does not depend on the `mixing_length` choice, so we expect the 2 runs to differ only where the inviscid part acts, near the CMB.

**Why it matters.**
The default must keep the heat flux with the rheology on as well as off.

![Absolute heat flux out of the core against time with the rheology on, for the constant and the nearest-boundary mixing length](../../assets/validation/interior_energetics_aragog_rheology_cmb_flux.svg#only-light){ width="80%" }
![Absolute heat flux out of the core against time with the rheology on, for the constant and the nearest-boundary mixing length](../../assets/validation/interior_energetics_aragog_rheology_cmb_flux_dark.svg#only-dark){ width="80%" }

**How to read the plot.**
The axes are as in the plots above.
The `constant` line stays above the dashed line, apart from 2 single rows; a triangle marks a row with $F_\mathrm{cmb} < 0$.
The `nearest` line falls below it for 30.3 kyr, as on the 3000 m cell without the rheology.
For `constant`, 3 consecutive rows with signed flux below 100 W m$^{-2}$ after 10 kyr fail the flux check.

??? info "Test details"
    - Reference: the requirement of the first case.
    - Tolerance: at most 2 dips in a row after 10 kyr; steps of $T_\mathrm{cmb}$ of at least -10 K after 2 kyr.
    - Test id: `tests/interior_energetics/test_mixing_length_validation.py::test_the_constant_length_keeps_the_flux_coupled_with_the_rheology_on`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_mixing_length_validation.py --validation-plots`

## A planet of 1.5 Earth masses under the default mixing length

**Why this check exists.**
The cases above use 1 Earth mass; this case runs the default on a planet of 1.5 Earth masses with the 2-phase PALEOS equation of state of MgSiO$_3$.
Under the current default, `constant`, the run without the key and the reference run have the same settings, so the case is a regression pin of the stored run under the default: it checks that the run under the default still gives the stored result; `tests/config/test_defaults.py` pins the default itself.
The test fails if the run under the default does not reach, within 1 K, the $T_\mathrm{cmb}$ at 300 kyr of the run that sets `constant` in its file.

**What it tests.**
The configuration `tools/verification/mixing_length/planet_1p5_earth.toml`: 1.5 Earth masses, 80 nodes and the melt-solid mixture viscosity for melt separation (`separation_viscosity = "mixture"`), run for 300 kyr without `mixing_length` in its configuration, so under the default mixing length. The file does not set every setting: of the 45 Aragog settings, counted with those of its `rheology` and `core_module` tables, it sets 14, and the others, among them those of the rheology and of the core module, take their defaults.
On the uniform mesh, $T_\mathrm{cmb}$ at 300 kyr must be 5195.6 K within 1 K.
On both meshes, the uniform one and the default one with the 3000 m CMB cell, no row may have $|F_\mathrm{cmb}|$ below 1 W m$^{-2}$, and no 3 consecutive rows may be dips after 10 kyr.
The test does not bound the steps of $T_\mathrm{cmb}$ between rows in this case.

**How we know the right answer.**
The reference is a run of the same configuration that sets `mixing_length = "constant"` in its file; it reaches 5195.6 K at 300 kyr.
This run is not stored; the test holds only its value at 300 kyr.
The run under the default reaches 5195.61 K on the uniform mesh, and 5203.37 K on the default mesh; the test bounds only the uniform mesh.

**Why it matters.**
A configuration without the key must give the same result as one that sets `constant`.

![Core-mantle boundary temperature against time for a planet of 1.5 Earth masses on 2 meshes under the default mixing length](../../assets/validation/interior_energetics_aragog_15_earth_mass_tcmb.svg#only-light){ width="80%" }
![Core-mantle boundary temperature against time for a planet of 1.5 Earth masses on 2 meshes under the default mixing length](../../assets/validation/interior_energetics_aragog_15_earth_mass_tcmb_dark.svg#only-dark){ width="80%" }

**How to read the plot.**
The x-axis is the time in kyr, and the y-axis $T_\mathrm{cmb}$ in K.
The 2 lines are the uniform and the default mesh.
The dot at 300 kyr marks 5195.6 K, the value of the reference run on the uniform mesh.
A pass means that the uniform line ends on the dot.

**Known limit.**
The steps of $T_\mathrm{cmb}$ between rows are not a measure of the heat flux in this run, so the 10 K bound of the first case does not apply.
After 2 kyr, $T_\mathrm{cmb}$ falls by up to 147 K per kyr; between the rows nearest 95 and 105 kyr it falls by 2.6 K per kyr on both meshes, while single steps there range from 2.5 to 2.7 K per kyr; the rows are up to 4000 yr apart.
So after 2 kyr, 32 steps on each mesh fall by more than 10 K.
The largest, -154.4 K on the uniform mesh and -154.7 K on the default mesh, comes at 2.7 kyr, where the rows are 1050 yr apart.
$F_\mathrm{cmb}$ is at least 654 W m$^{-2}$ at each of these steps, and between 38,000 and 40,400 W m$^{-2}$ at the largest, so the heat flux is kept.
The run without the key and the reference run resolve to the same configuration, so this case checks the default against the explicit setting and the stored value; it shows no effect of the mixing length.

??? info "Test details"
    - Reference: a run of the same configuration that sets `constant` in its file: $T_\mathrm{cmb}$ = 5195.6 K at 300 kyr.
    - Tolerance: 1 K at 300 kyr on the uniform mesh; on both meshes 0 rows with $|F_\mathrm{cmb}|$ below 1 W m$^{-2}$ and at most 2 dips in a row after 10 kyr.
    - Test id: `tests/interior_energetics/test_mixing_length_validation.py::test_a_15_earth_mass_planet_keeps_its_core_temperature_under_the_default`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_mixing_length_validation.py --validation-plots`

## Extra rows while the lowest mantle cell freezes

**Why this check exists.** A run adds a row each time the lowest mantle cell reaches the next [melt level](../../Explanations/coupling_loop.md#rows-while-the-base-of-the-mantle-freezes), and then takes the rest of the cut step.
A level at the wrong time would give a wrong history of the freezing, and a rest of the wrong length would move the ordinary steps.

**What it tests.** A planet of 0.7 Earth masses with the Aragog interior starts fully molten and loses a fixed heat flux of $3 \times 10^5\ \mathrm{W\,m^{-2}}$ to space.
The run has steps of 600 yr and the default of 32 melt levels.
The lowest cell must reach each level after the first at the same time as in a run with steps of 12 yr, to 1 %.
The first level, where the cell starts to freeze, must lie in the step of 12 yr in which the cell of that run starts to freeze, or at most 0.1 % of the time outside it.
The mean heat flux out of the core between 2 levels must agree to 2 %.
Every level down to the lowest melt fraction of the run must have a row.
A second test compares the ordinary rows with those of a run with the same steps and no levels.
Their times, the melt fraction of the lowest cell and the temperature of the core-mantle boundary must agree.

**How we know the right answer.** The run with short steps resolves the freezing without any level.
A fixed surface flux makes the comparison exact: the mantle loses the same heat in both runs, however long the steps are.

**Why it matters.** The heat flux out of the core falls when the lowest cell starts to freeze.
With steps of 600 yr and no levels, a run shows only the mean over the time before and after this fall.

![Melt fraction of the lowest mantle cell and heat flux out of the core against time, for short steps, long steps and long steps with levels](../../assets/validation/interior_energetics_core_transition.svg#only-light)
![Melt fraction of the lowest mantle cell and heat flux out of the core against time, for short steps, long steps and long steps with levels](../../assets/validation/interior_energetics_core_transition_dark.svg#only-dark)

**How to read the plot.** The upper panel shows the melt fraction of the lowest cell against time in years, and the lower panel the heat flux out of the core.
The circles are the rows of the run with levels, and the squares are the run with the same long steps and no levels.
Each circle and each square in the lower panel is the mean flux since the row before.
The solid line is the run with short steps; in the lower panel it shows the mean flux of this run between each circle and the circle before, as stairs.
Neighbouring stairs with the same value look like 1 stair.
A pass has the circles on the line in the upper panel, and at the right end of their stairs in the lower panel.
The first square after the fall can lie above the line, because its mean also holds the time before the fall.

**Known limit.** With a surface flux that follows the surface temperature, the levels do not remove the error of a long step.
The step before the first level keeps the surface flux of its start.
In the [tutorial](../../Tutorials/core_transition.md#step-5-find-the-time-of-a-melt-fraction), with steps of 1000 yr, the levels come 5 to 7 % too early, and without levels the same melt fractions come 48 to 51 % too early.

??? info "Test details"
    - Reference: the same run with 0 levels and steps of 12 yr, a comparison of the code with itself.
    - Tolerance: 0.1 % of the time beyond each end of the step of 12 yr for the first level, 1 % in the time of each later level (observed: $2.4 \times 10^{-5}$) and 2 % in the mean heat flux between 2 levels (observed: 0.6 % between the first 2 levels, where the flux falls within 3 steps of the reference, and 0.04 % after them). Ordinary rows: $10^{-9}$ relative in time, $2 \times 10^{-5}$ in melt fraction, $2 \times 10^{-6}$ relative in the temperature of the core-mantle boundary.
    - Test id: `tests/integration/test_slow_core_transition.py::test_the_levels_against_a_run_with_short_steps`, and `tests/integration/test_slow_core_transition.py::test_the_levels_add_rows_and_move_no_ordinary_step` for the ordinary rows
    - Command: `pytest tests/integration/test_slow_core_transition.py -m slow --validation-plots`

## The radiogenic power is that of the silicate Earth

**Why this check exists.** The heat of radioactive decay depends on the mass of the silicate, on the amounts of K, Th and U in it, and on the decay data. An interior solver that gives its cells a wrong mass, or applies the amounts at a wrong age, heats the mantle too much or too little. The run shows no error.

**What it tests.** 5 short runs of 1 Earth mass use the Aragog solver and the Zalmoxis structure. They start when the star is 0.1, 1, 2, 3 and 4.5 billion years (Gyr) old. The mantle of these runs is silicate. It holds 280 mg/kg of K, 0.0754 mg/kg of Th and 0.020 mg/kg of U at 4.567 Gyr, the age of the Earth today. `Q_radio_W` is the radiogenic power of the whole mantle in W. On each row it must agree with 2 answers from published tables. No number in the answers comes from the PROTEUS source.

**How we know the right answer.** Each kilogram of silicate gives the heat $H$ in W kg$^{-1}$:

$$H(t) = \sum_i \frac{C_i X_i N_\mathrm{A}}{m_i}\,\frac{\ln 2}{T_i}\,E_i\,2^{(t_0 - t)/T_i}.$$

The sum runs over 4 nuclides: $^{40}$K, $^{232}$Th, $^{235}$U and $^{238}$U. The symbols are:

- $C_i$: the mass of the element per kilogram of silicate, in kg/kg.
- $X_i$: the fraction of the atoms of this element that are nuclide $i$.
- $m_i$: the molar mass of the element, in kg mol$^{-1}$.
- $T_i$: the half-life, in s.
- $E_i$: the heat of 1 decay, in J. It leaves out the energy of the neutrinos, which leave the planet.
- $N_\mathrm{A}$: the Avogadro constant, in mol$^{-1}$.
- $t$: the age of the star, in s. $C_i$ and $X_i$ are the values at the age $t_0$, 4.567 Gyr.

The power is $H$ times the silicate mass.

- The **published budget** takes all numbers from Table 3 of McDonough et al. (2020)[^cite-mcdonough2020]: amounts, decay data and the silicate mass of the Earth, $4.042 \times 10^{24}$ kg. They give 19.8 TW today for K, Th and U (1 TW is $10^{12}$ W). The paper prints 19.9 ± 3.0 TW, which includes a small part from Rb and Sm. This answer uses other decay data than PROTEUS and another mass, so its limit is 2 %.
- The **hand calculation** takes the decay data from Table 2 of Ruedas (2017)[^cite-ruedas2017], which PROTEUS uses too. Its silicate mass is the planet mass, $5.972 \times 10^{24}$ kg, times 1 less the core mass fraction of 0.325. With the same decay data it finds smaller errors, so its limit is 0.3 %. This is more than the error of the mantle mass in these runs, 0.02 %. It is less than the change from any of the 4 wrong formulas in the test. These count the neutrinos as heat, take the planet mass for the silicate mass, use the amounts of today at every age, or read the atom fraction $X_i$ of $^{40}$K as a mass fraction. The last one gives the smallest change, 0.4 %.

**Why it matters.** Radiogenic heat slows the cooling of the mantle. The [coupling loop](../../Explanations/coupling_loop.md#energy-conservation-diagnostics) also compares the heat that the planet loses with the heat that decay supplies. A wrong power changes the cooling rate and the time at which this balance is reached.

![Radiogenic power against the age of the star, and the difference of PROTEUS to the 2 answers](../../assets/validation/interior_energetics_radiogenic_power.svg#only-light)
![Radiogenic power against the age of the star, and the difference of PROTEUS to the 2 answers](../../assets/validation/interior_energetics_radiogenic_power_dark.svg#only-dark)

**How to read the plot.** The upper panel shows the power in TW against the age of the star. The line is the published budget, and the circles are the last rows of the 5 runs. The diamond with the error bar is the value that the paper prints for today.
The lower panel shows by how many per cent PROTEUS differs from each answer, on the row of each run with the largest difference. Circles compare with the published budget and must lie between the 2 outer lines. Squares compare with the hand calculation and must lie between the 2 inner lines.
The circles fall from 1.6 % at 0.1 Gyr to 0.3 % at 4.5 Gyr. The squares lie on 0, because the largest difference is only 0.02 %.

**Known limit.** The papers use different half-lives of $^{40}$K: 1.248 Gyr in Ruedas (2017) and 1.262 Gyr in McDonough et al. (2020). With the shorter half-life, more of the $^{40}$K decays per year, and more of it was there in the past. This is the main reason why PROTEUS lies above the published budget at early ages. The half-lives of $^{232}$Th and $^{235}$U differ a little too. Replace the half-lives of McDonough et al. by those of Ruedas one at a time: that of $^{40}$K changes the power by +1.8 % at 0.1 Gyr and by +0.2 % at 4.5 Gyr, that of $^{232}$Th by +0.1 % and +0.3 %, and that of $^{235}$U by -0.1 % and 0. The smaller silicate mass changes it by -0.3 % at every age.
The test cannot find an error in a number that both papers share. It compares the total power, not where in the mantle the heat is released. In 150 years the power hardly changes, so another test checks the decay within a run. The mantle of these runs holds almost no water, so the test does not cover a wet mantle.

??? info "Test details"
    - Reference: McDonough et al. (2020), Table 3, and Ruedas (2017), Table 2, with the formula above.
    - Tolerance: 2 % to McDonough et al. (2020) and 0.3 % to the hand calculation, on each row of each run.
    - Test id: `tests/integration/test_slow_radiogenic_power.py::test_the_radiogenic_power_is_that_of_the_silicate_earth`
    - Command: `pytest tests/integration/test_slow_radiogenic_power.py --validation-plots`
    - Related checks: `F_radio` times $4\pi R^2$, with $R$ the radius of the top of the Aragog mesh in m, gives `Q_radio_W`, also after a restart, to a relative $10^{-9}$ (`tests/integration/test_slow_aragog_resume.py::test_radiogenic_flux_recovers_cell_power`). In these runs each cell also has the density of the dummy structure to a relative $10^{-9}$, while the density of the equation-of-state tables differs from it by more than 5 % in at least one cell. The heat per kilogram follows the decay law to a relative $10^{-12}$ (`test_solver_samples_radiogenic_heating_at_the_step_end` in the same file).

[^cite-abe1997]: Y. Abe, *[Thermal and chemical evolution of the terrestrial magma ocean](https://doi.org/10.1016/S0031-9201(96)03229-3)*, Physics of the Earth and Planetary Interiors, 100, 27-39, 1997. [SciX](https://scixplorer.org/abs/1997PEPI..100...27A/abstract).
[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49-62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
[^cite-mcdonough2020]: W. F. McDonough, O. Šrámek, S. A. Wipperfurth, *[Radiogenic power and geoneutrino luminosity of the Earth and other terrestrial bodies through time](https://doi.org/10.1029/2019GC008865)*, Geochemistry, Geophysics, Geosystems, 21, e2019GC008865, 2020. [SciX](https://scixplorer.org/abs/arXiv:1912.04655/abstract).
[^cite-ruedas2017]: T. Ruedas, *[Radioactive heat production of six geologically important nuclides](https://doi.org/10.1002/2017GC006997)*, Geochemistry, Geophysics, Geosystems, 18, 3530-3541, 2017. [SciX](https://scixplorer.org/abs/2017GGG....18.3530R/abstract).
[^cite-tachinami2011]: C. Tachinami, H. Senshu, S. Ida, *[Thermal evolution and lifetime of intrinsic magnetic fields of super-Earths in habitable zones](https://doi.org/10.1088/0004-637X/726/2/70)*, The Astrophysical Journal, 726, 70, 2011. [SciX](https://scixplorer.org/abs/2011ApJ...726...70T/abstract).
[^cite-wagner2019]: F. W. Wagner, A.-C. Plesa, A. B. Rozel, *[Calibrating mixing-length theory for thermal convection in rocky planets](https://doi.org/10.1093/gji/ggy543)*, Geophysical Journal International, 217, 75-89, 2019. [SciX](https://scixplorer.org/abs/2019GeoJI.217...75W/abstract).
