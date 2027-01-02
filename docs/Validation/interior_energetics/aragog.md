# Aragog heat fluxes

## What this page checks

Aragog calculates how much heat leaves the core, how much radioactive decay supplies and how much heat escapes through the crust.
An error in any of these fluxes changes the time the planet takes to cool.
The first 4 cases check the heat flux out of the core on meshes of different resolutions.
The [radiogenic power](#the-radiogenic-power-is-that-of-the-silicate-earth) case compares the calculation with a published budget for Earth.
The [crust case](#a-crust-that-grows-past-the-top-cell-in-a-coupled-run) checks the surface heat flux as the crust grows past the top cell.
Each case gives the reference, the tolerance and the command to repeat the test.

### Which settings apply

PROTEUS uses `interior_energetics.mixing_length = "constant"` by default.
Aragog requires this choice for `core_bc = "energy_balance"` and `core_bc = "gradient"`, because `nearest` gives zero length at the core boundary.
[Mixing-length theory](https://proteus-framework.org/aragog/Explanations/mixing_length.html) explains both choices.
The same field selects the SPIDER mixing length (`-mixing_length 1` for `nearest`, 2 for `constant`).
For either solver, a change at resume requires `interior_energetics.aragog.allow_resume_law_change = true`.
This permission does not override the restriction on the Aragog core boundary.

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
The table lists the 5 `reference_pinned` tests on this page.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_energetics/test_mixing_length_validation.py::test_the_constant_length_keeps_the_cmb_flux_coupled_on_every_mesh` | Heat leaves a hot core under a convecting mantle; the same result on every mesh | `constant` on 4 meshes: at most 2 dips in a row, no step of $T_\mathrm{cmb}$ below -10 K after 2 kyr, $T_\mathrm{cmb}$ at 100 kyr within 25 K. | 2026-11-14 |
| `tests/interior_energetics/test_mixing_length_validation.py::test_the_nearest_length_decouples_on_80_nodes_and_on_the_3000_m_cell_only` | The same requirement, shown not met by `nearest` | `nearest` on 3 meshes: dips for more than 10 kyr on 2 meshes, none on the finest. | 2026-11-14 |
| `tests/interior_energetics/test_mixing_length_validation.py::test_the_constant_length_keeps_the_flux_coupled_with_the_rheology_on` | As the first case | `constant` with the rheology on, against `nearest`. | 2026-11-14 |
| `tests/interior_energetics/test_mixing_length_validation.py::test_a_15_earth_mass_planet_keeps_its_core_temperature_under_the_default` | A run of the same configuration that sets `constant` in its file | 1.5 Earth masses: $T_\mathrm{cmb}$ at 300 kyr within 1 K of 5195.6 K on the uniform mesh; on both meshes no row with $|F_\mathrm{cmb}|$ below 1 W m$^{-2}$ and at most 2 dips in a row. | 2026-12-04 |
| `tests/integration/test_slow_radiogenic_power.py::test_the_radiogenic_power_is_that_of_the_silicate_earth` | McDonough et al. (2020)[^cite-mcdonough2020] Table 3; Ruedas (2017)[^cite-ruedas2017] Table 2 | Radiogenic power at 5 ages from 0.1 to 4.5 billion years: within 2 % of the published budget and within 0.3 % of the hand calculation. | 2026-12-24 |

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
    - Related checks: `F_radio` times $4\pi R^2$, with $R$ the radius of the top of the Aragog mesh in m, gives `Q_radio_W`, also after a restart, to a relative $10^{-9}$ (`tests/integration/test_slow_aragog_resume.py::test_radiogenic_flux_recovers_cell_power`). The heat per kilogram follows the decay law to a relative $10^{-12}$ (`test_solver_samples_radiogenic_heating_at_the_step_end` in the same file).

## A crust that grows past the top cell in a coupled run

**Why this check exists.** Aragog carries a thin crust as a sub-grid lid in the top mesh cell. With `lid_mush_base` the lid stays there, and the solid cells below it carry the rest of a thicker crust. The heat loss of the planet must not jump when the freezing front leaves the top cell. A lid that is handed over to the mesh at that time gives such a jump.

**What it tests.** A coupled run of a planet of 0.1 Earth masses with a core of 60 % of its mass. The mantle starts almost solid (entropy 2500 J kg$^{-1}$ K$^{-1}$), and the top mantle cell is 100 m thick, so the crust passes the top cell within a few hundred years. The atmosphere is grey (module `dummy` with `gamma = 0.54`). The surface then loses about 4900 W m$^{-2}$ at the solidus, which a new lid can take up. The rows at lid formation are not stored in the repository. The run goes from its start to 4000 years.

The test reads the stored rows from about 250 years onwards. It runs no solver. Over all these rows the test checks that the lid keeps weight 1, never thins by more than 0.001 m in a step and ends at 0.8 of the top cell.

The lid fills 0.7 of the top cell at 588 years and reaches its growth stop of 80 m at 627 years. From 588 years on, both the mean flux of the step, `F_int`, and the flux at its end, `F_atm`, must fall in every step by less than 10 %. In all 132 consecutive pairs of stored rows for the lid that stays, `F_int` equals `F_atm` of the preceding row. The two checks therefore sample the same series one step apart.

The supply law is off (`lid_base_supply = false`). Since the lid starts 91 of the 94 tested steps at the 80 m growth stop, the test mainly covers the crust that continues into the mesh below it.

**How we know the right answer.** The mantle of this planet is almost solid, so little heat reaches the crust from melt. A crust that thickens by conduction under these conditions loses less heat with time, and the flux of a step lies below that of the step before. In a planet with more melt the flux can rise again after the growth stop. The limit of 10 % allows for the length of a step, which is up to 2.2 % of the time in the tested rows, and for the change of the conduction path when the front enters a new cell. The run takes steps of at most 1 year plus 2 % of the time, short enough to meet this limit. With 2 years plus 3 % the flux falls by 11.6 % in 1 step. The rows for this longer step are not stored in the repository.

The mean flux falls in each of the 94 steps, by at most 8.0 %, in the step to 744 years. The flux at the end of a step falls by 0.8 to 8.0 %. The smallest fall occurs in the last step, which the end time cuts to 24.8 years. Without that step the smallest fall is 1.2 %. The same run with a lid that is handed over to the mesh at 0.7 of the cell goes from 12.3 to 1,876 W m$^{-2}$ at 599 years, a factor of 153.

**Why it matters.** The heat loss sets how fast the planet cools. When the lid is handed over, the cold surface of the crust is lost, the hot rock below it faces the atmosphere, and the flux rises by more than a factor of 100 in 1 step. Nothing in the planet causes this jump.

![Interior heat flux against time for a lid that stays and a lid that is handed over to the mesh, and the change of the flux per step for the lid that stays](../../assets/validation/interior_energetics_lid_crust_coupled.svg#only-light){ width="80%" }
![Interior heat flux against time for a lid that stays and a lid that is handed over to the mesh, and the change of the flux per step for the lid that stays](../../assets/validation/interior_energetics_lid_crust_coupled_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is time in years on a log scale. The top panel shows the interior heat flux. The dotted line is the run whose lid is handed over: it follows the solid line and then leaves the panel range of a cooling crust in 1 step. The bottom panel shows the change of the flux in each step from 0.7 of the top cell on. A pass is a line that stays inside the grey band, between -10 % and 0.

**Known limit.** The planet is small and its mantle holds almost no melt, so that the crust passes the top cell in a run of a few hours. In a larger planet with a top cell of tens of kilometres the crust needs far longer. With a transparent atmosphere (`gamma = 0`) this start loses 76,000 W m$^{-2}$. The run then stops in its first steps, because this loss is above [the limit for a new lid](../../Reference/lid_coupling.md#other-lids-without-a-heat-profile). The rows for this atmosphere are not stored in the repository.

Over the stored rows, the largest absolute energy residual for the lid that stays is 1.9 $\times 10^{-4}$ of the heat that the mantle has lost since the start. The limit of $2 \times 10^{-4}$ is the peak for this case ($1.93 \times 10^{-4}$) rounded to one significant figure. It leaves about 3 % of the limit as a margin and gives no independent estimate of the flux error. The run in which the lid is handed over has 2.1 $\times 10^{-4}$ and is exempt from this check.

??? info "Test details"
    - Reference: the sign of the change of the flux of a crust that thickens by conduction over an almost solid mantle; the run with a lid that is handed over shows what the test refuses.
    - Tolerance: for the lid that stays, `F_int` and `F_atm` must each fall by more than 0 % and less than 10 % per step from 588 years onwards. Over all stored rows for this lid, the absolute energy residual must be below $2 \times 10^{-4}$ of the heat that the mantle has lost since the start.
    - Data: `tests/data/lid_crust/coupled_rows.json`; its `provenance` entry gives the code versions and the configuration of both runs. The run with the lid that is handed over comes from a version of Aragog that hands it over, with the PROTEUS version that fits it. Its `orbit.s0_factor` is set so that the surface absorbs the same starlight as in the other run.
    - Test id: `tests/interior_energetics/test_lid_crust_coupled.py::test_the_flux_of_a_coupled_run_falls_smoothly_past_the_top_cell`; the test that checks selected phrases against the stored rows: `tests/interior_energetics/test_lid_crust_coupled.py::test_the_page_states_the_numbers_of_the_stored_crust_rows`
    - Command: `pytest tests/interior_energetics/test_lid_crust_coupled.py` (add `--validation-plots` to write the plot pair)

[^cite-abe1997]: Y. Abe, *[Thermal and chemical evolution of the terrestrial magma ocean](https://doi.org/10.1016/S0031-9201(96)03229-3)*, Physics of the Earth and Planetary Interiors, 100, 27-39, 1997. [SciX](https://scixplorer.org/abs/1997PEPI..100...27A/abstract).
[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49-62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
[^cite-mcdonough2020]: W. F. McDonough, O. Šrámek, S. A. Wipperfurth, *[Radiogenic power and geoneutrino luminosity of the Earth and other terrestrial bodies through time](https://doi.org/10.1029/2019GC008865)*, Geochemistry, Geophysics, Geosystems, 21, e2019GC008865, 2020. [SciX](https://scixplorer.org/abs/arXiv:1912.04655/abstract).
[^cite-ruedas2017]: T. Ruedas, *[Radioactive heat production of six geologically important nuclides](https://doi.org/10.1002/2017GC006997)*, Geochemistry, Geophysics, Geosystems, 18, 3530-3541, 2017. [SciX](https://scixplorer.org/abs/2017GGG....18.3530R/abstract).
[^cite-tachinami2011]: C. Tachinami, H. Senshu, S. Ida, *[Thermal evolution and lifetime of intrinsic magnetic fields of super-Earths in habitable zones](https://doi.org/10.1088/0004-637X/726/2/70)*, The Astrophysical Journal, 726, 70, 2011. [SciX](https://scixplorer.org/abs/2011ApJ...726...70T/abstract).
[^cite-wagner2019]: F. W. Wagner, A.-C. Plesa, A. B. Rozel, *[Calibrating mixing-length theory for thermal convection in rocky planets](https://doi.org/10.1093/gji/ggy543)*, Geophysical Journal International, 217, 75-89, 2019. [SciX](https://scixplorer.org/abs/2019GeoJI.217...75W/abstract).
