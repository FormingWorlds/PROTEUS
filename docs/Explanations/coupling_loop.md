# The coupling loop

The [previous page](code_architecture.md) described the static layout of
PROTEUS's modules. This page explains how they run: the fixed execution order
within each timestep, how modules exchange state through `hf_row`, how the
simulation advances and terminates, and what the loop does when the atmosphere
solve fails or returns fluxes it cannot use. For the broader scientific context of each
module, see [Model description](model.md).

## The helpfile row: data bus between modules

All inter-module communication passes through a single Python dictionary called
`hf_row`. Each module reads the quantities it needs from `hf_row`, runs its
solver, and writes its results back. The main loop then appends the completed
row to the helpfile DataFrame (`hf_all`), which is periodically saved to
`runtime_helpfile.csv`.

This design means modules are loosely coupled: they do not call each other
directly. The orchestrator (`proteus.py`) controls the execution order, and
`hf_row` carries the state.

Key quantities in `hf_row` include:

| Category | Examples | Units |
|----------|----------|-------|
| Time | `Time`, `age_star` | yr |
| Structure | `R_int`, `M_int`, `M_core`, `R_core` | m, kg |
| Thermal | `T_surf`, `T_magma`, `T_cmb`, `T_cmb_node` | K |
| Energy fluxes | `F_int`, `F_atm`, `F_net`, `F_ins`, `F_xuv` | W m$^{-2}$ |
| Composition | `H2O_bar`, `CO2_vmr`, `H_kg_total` | bar, 1, kg |
| Orbit | `semimajorax`, `eccentricity` | m, 1 |
| Escape | `esc_rate_total`, `esc_rate_H` | kg s$^{-1}$ |

The full column reference is in the [Output format](../Reference/output.md) page.

## Execution order per iteration

Within each iteration, modules execute in a fixed order. This order matters
for coupling stability: each module sees the most recent output from all
upstream modules.

1. **Interior energetics** (`run_interior`): Evolves the mantle temperature,
   melt fraction, and heat flux using the chosen solver (Aragog, SPIDER,
   boundary, or dummy). Advances simulation time by the interior timestep.

2. **Giant impacts** (`apply_impact`): Applies every impact whose time falls
   within the step just taken. The impactor's rock is added to the planet, and
   the interior structure is re-solved at the new mass. Its volatiles are
   delivered while part of the target's atmosphere is stripped. The impact
   melts the mass fraction $f$ of the mantle: 1 with
   `accretion.remelt = "full"`, the reported `f_melt` with `"computed"`. The
   outermost mantle shells that hold this mass are raised to the run's
   temperature-mode initial condition. Parts that are already hotter keep
   their state, and the deeper mantle keeps its state (see
   [how much of the mantle an impact melts](model.md#how-much-of-the-mantle-an-impact-melts),
   and the tutorial [giant impacts with a partial re-melt](../Tutorials/giant_impact_remelt.md)).
   The orbit takes the impact's change in semi-major axis and eccentricity.
   How molten a full re-melt leaves the mantle follows that initial condition:
   only `planet.temperature_mode = "liquidus_super"` is fully molten for any
   planet mass and melting curve. Runs only when an accretion module is
   configured and an impact is due. When `accretion.atmloss_module = "zephyrus"`,
   the eroded atmosphere fraction is computed by the chosen scaling law
   (`accretion.atmloss_law`, default `roche2026`, or `kegerreis2020`). For
   `roche2026`, the scaling law evaluates collision masses, radii, contact
   velocity, and impact angle from the impact record, and the target atmospheric
   mass fraction $f_\mathrm{atm} = m_\mathrm{atm} / M_\mathrm{planet}$ from
   the running planet state. For `kegerreis2020`, the law evaluates collision
   masses, radii, bulk densities, contact velocity, and impact angle from the
   impact record.

3. **Structure update** (`update_structure_from_interior`): If Zalmoxis is
   active and a structure update is triggered (by elapsed time, melt fraction
   change, or temperature change exceeding configured thresholds), recomputes
   the hydrostatic density profile and planet radius. In every iteration the
   loop then checks that `gravity` follows `M_int` and `R_int` (see
   [Surface gravity follows the interior mass](#surface-gravity-follows-the-interior-mass)).

4. **Volatile trapping** (`run_trapping`): With `outgas.trap_mode = "front"`,
   buries part of the dissolved volatiles in the mantle that froze over the
   step, or returns buried mass to the melt when the mantle remelts. Runs
   before escape and outgassing, so both see the updated inventories. See
   [Volatile trapping](outgas.md#volatile-trapping-in-the-freezing-mantle).

5. **Orbit and tides** (`run_orbit`): Updates orbital elements (semi-major
   axis, eccentricity) and computes tidal heating rates. Tidal power is
   distributed radially and passed to the interior module for the next
   iteration.

6. **Stellar evolution** (`update_stellar_quantities`): Interpolates the
   stellar mass, radius, effective temperature, and luminosity from
   pre-computed evolutionary tracks at the current stellar age. Recomputes
   the instellation flux and XUV flux. The stellar spectrum is updated on a
   separate, longer cadence controlled by `params.dt.starspec`. The helpfile
   stores the times of the last updates and the star age and distance of the
   last spectrum, so a resumed run computes that spectrum again, AGNI builds its
   spectral file from the `.sflux` file of that update, and the run updates at
   the same rows as a run that goes through in one go.

7. **Atmospheric escape** (`run_escape`): Computes mass loss rates for each element (H, C, N, S, O) based on the XUV flux, planet mass, and current atmospheric composition. Under the default ZEPHYRUS dispatcher the rates come from the atmosphere column of the last converged climate solve, so escape at step $n$ reads the structure solved at step $n - 1$. Updates element inventories by debiting the escaped mass. Only active after the initialisation stage.

8. **Outgassing** (`run_outgassing_and_vapourisation`): Given the updated
   element inventories, mantle temperature, and melt fraction, computes the thermodynamic
   equilibrium partitioning of volatiles between atmosphere, melt, and solid.
   Writes partial pressures, mixing ratios, and atmospheric mass to `hf_row`.
   After this step, on each of the 3 outgassing paths (see
   [the order of the volatile steps](outgas.md#the-order-of-the-volatile-steps)),
   the loop calls `update_planet_mass` and `assert_mass_conservation` to
   check the whole-planet mass budget.

9. **Atmosphere climate** (`run_atmosphere`): Solves the radiative-convective
   structure of the atmosphere using the chosen backend (AGNI, JANUS, or
   dummy). Takes the interior heat flux and atmospheric composition as input;
   returns the surface temperature, outgoing longwave radiation, and Bond
   albedo.

10. **Housekeeping**: Updates iteration counters, checks convergence criteria,
   writes the helpfile row to `hf_all`, generates plots and archives if
   scheduled.

Atmospheric chemistry (`run_chemistry`, VULCAN) is not a step of this loop. It
post-processes atmosphere snapshots after the simulation ends, with
`atmos_chem.mode = "offline"` or with `proteus offchem`; see
[Postprocessing and chemistry](../How-to/usage_postprocessing.md#atmospheric-chemistry-with-vulcan).

## Initialisation stage

The first four iterations (iterations 0 to 3) are the **initialisation
stage**. During this stage:

- **Time is reset to zero.** The time is set back to zero after iterations
  0, 1 and 2. Iteration 3 ends the stage and keeps its time. This allows
  modules to exchange boundary conditions and reach a mutually
  consistent state before dynamic evolution begins.

- **Element inventories are recalculated** each iteration based on the
  evolving melt fraction, so the volatile partitioning adjusts to the
  initial structure.

- **Escape is disabled.** No atmospheric mass loss occurs during
  initialisation.

- **The interior solver runs in IC mode**, setting up the initial entropy
  profile and thermal state rather than time-stepping forward.

After iteration 3, the simulation enters the **science stage**: time advances
normally, escape becomes active, and the deadlock detector is armed.

## Time-stepping

PROTEUS uses an adaptive time-stepping scheme controlled by `params.dt.method`:

- **`adaptive`** (default): The controller compares the latest atmospheric flux
  (`F_atm`) and global melt fraction (`Phi_global`) with their median values
  over an earlier window (`params.dt.window`). If both changes fall below
  the tolerances set by `params.dt.atol` and `params.dt.rtol`, it requests a
  longer step, unless the row [reuses atmospheric fluxes](#fluxes-from-a-column-that-cannot-set-the-energy-balance),
  which holds the step size. If either change reaches or exceeds its
  tolerance, the controller multiplies the step by `scale_decr`.

  After a slowdown, `params.dt.hysteresis_iters` sets how many requests for
  a longer step use the smaller of `scale_incr` and `hysteresis_sfinc`.
  Zero disables this limit. A hold preserves the count. Another slowdown resets it.
  Each accepted step that requests an increase uses one count, even if a retry
  or another limit shortens the step. This includes a fallback step that keeps
  the previous interior state (see [Steps with a failed solve](#steps-with-a-failed-solve)). Failed attempts use no counts.

- **`proportional`**: The timestep is proportional to the current simulation
  time: $\Delta t = t / C$ where $C$ is `params.dt.propconst`.

- **`maximum`**: The timestep is always `params.dt.maximum`. Useful for
  steady-state runs.

All methods enforce `params.dt.minimum` (which holds except where atmospheric
escape, the top-cell drain cap, solver retries, mushy-zone limiting, impact
landing steps, and other caps, among them growth, evection, bolometric clamp,
and the final-time cap, shorten the step; escape and the drain cap stop at
`minimum * step_dt_floor_frac`, while other caps can go lower) and
`params.dt.maximum` bounds. During the mushy zone (melt fraction between
`phi_crit` and `mushy_upper`), the timestep is additionally capped at
`params.dt.mushy_maximum` to resolve the rapid solidification transition.
When `interior_energetics.module = 'aragog'` and
`interior_energetics.aragog.top_cell_dt_limit = true` (incompatible with
`interior_energetics.surface_bc_mode = 'grey_body'`), the timestep is further
capped at the top-cell sensible-heat drain timescale $\tau_\mathrm{drain}$
(floored at `params.dt.minimum * escape.step_dt_floor_frac`, which can sit
below `params.dt.minimum`), and the post-step `tmagma_atol`/`tmagma_rtol` clip
(maximum increase $\mathrm{atol} + \mathrm{rtol} \times T_\mathrm{magma,prev}$)
on `T_magma`, `T_surf`, and `Phi_global` is skipped on steps where
$\tau_\mathrm{drain}$ is finite and the step does not exceed
$\tau_\mathrm{drain}$ (staying active when the escape step floor or an
impact-landing snap-forward places the step above $\tau_\mathrm{drain}$, while
`planet.prevent_warming` continues to clamp `T_magma`, `T_surf`, `Phi_global`,
and `F_int` when active). A 1-point EOS temperature lookahead probes
$S_\mathrm{trial} = \max(S_\mathrm{top} - c_{p,\mathrm{eff}}\,\Delta
T_\mathrm{allow} / T_\mathrm{top},\, S_{\min} + 300)$ and replaces
$c_{p,\mathrm{eff}}$ with the chord heat capacity
$T_\mathrm{top}\,(S_\mathrm{top} - S_\mathrm{trial}) / (T_\mathrm{top} -
T_\mathrm{trial})$ whenever $T(P_\mathrm{top}, S_\mathrm{trial})$ falls more
than $\Delta T_\mathrm{allow}$ below $T_\mathrm{top}$ ($T_\mathrm{top} -
T_\mathrm{trial} > \Delta T_\mathrm{allow}$; using $T_\mathrm{mean}$ in the
chord numerator would give a chord $c_p$ smaller by the fraction
$(T_\mathrm{top} - T_\mathrm{trial}) / (2\,T_\mathrm{top})$, about $9\%$ at the
$531.5\,\mathrm{yr}$ state), which fires across a
liquidus crossing and on every step with a mushy top cell at
$\phi_\mathrm{top} > 0.6$, where the tabulated mush `heat_capacity` (a
lever-rule blend) is about $2$ to $2.7$ times $T\,\mathrm{d}S/\mathrm{d}T$
along the EOS ($1.95$ at $\phi_\mathrm{top} = 0.60$ to $2.71$ at the liquidus).
The PALEOS solid table at $P_\mathrm{top} = 0.446\,\mathrm{GPa}$ holds
$T = T_\mathrm{sol} = 1429.77\,\mathrm{K}$ on every node from
$S = 2429.71\,\mathrm{J\,kg^{-1}\,K^{-1}}$, the last node below
$S_\mathrm{sol} = 2503.84\,\mathrm{J\,kg^{-1}\,K^{-1}}$, to the end of the
table. A lookahead trial that reaches or spans this flat part measures a
temperature drop that is too small for its entropy interval, so the chord $c_p$
exceeds the heat taken per kelvin of cooling and the step can exceed
$\Delta T_\mathrm{allow}$. On constructed slice states this gives a linearized
ratio of $1.005$ at $\eta = 0.08$ ($S_\mathrm{top} =
3106.1\,\mathrm{J\,kg^{-1}\,K^{-1}}$, $\phi_\mathrm{top} = 0.605$,
$T_\mathrm{surf}/T_\mathrm{top} = 1.05$) and up to $1.077$ at $\eta = 0.15$
(same $S_\mathrm{top}$, $T_\mathrm{surf}/T_\mathrm{top} = 0.60$). Trials in the
low-entropy clamp of the table stay below $1$ up to $\eta = 0.15$. In the
coupled runs below, trials reach the flat part only near the solidus, where the
chord does not fire, and no step exceeds $\Delta T_\mathrm{allow}$.

Across coupled runs of 2 dummy-atmosphere configurations of a $1\,M_\oplus$
planet with the PALEOS $\mathrm{MgSiO}_3$ EOS and dummy star to $25\,\mathrm{kyr}$
at `top_cell_dt_rel_dT = top_cell_dt_rel_dT_solid = 0.08` and the Aragog defaults
($0.5\,\mathrm{au}$ with `surf_greyalbedo = 0.2`, and $0.7\,\mathrm{au}$ with
`surf_greyalbedo = 0.0`), the maximum per-step $|\Delta T_\mathrm{surf}| /
(\eta_\mathrm{eff} T_\mathrm{surf})$, with $T_\mathrm{surf}$ at step start, is
between $0.68$ and $0.71$ at $0.5\,\mathrm{au}$ (8 runs: 5 starts perturbed at
round-off level and resumed at $1.4\,\mathrm{yr}$, and 3 runs from $t = 0$ with
other PROTEUS and module versions) and $0.69$ at $0.7\,\mathrm{au}$ (1 run from
$t = 0$),
with $0$ steps above $1$ and $0$ late drops (steps where $T_\mathrm{magma}$
falls to the table floor near $302\,\mathrm{K}$). These runs take about
$1850$ rows; with the option off, the same configurations take $50$ rows.
With `atmos_clim.module = 'agni'` in place of the dummy atmosphere and every
other setting of the $0.5\,\mathrm{au}$ configuration unchanged, the $0.08$ run
reaches $25\,\mathrm{kyr}$ in $1357$ to $1360$ rows with a
maximum per-step ratio of $0.47$ in the step that starts at $1241\,\mathrm{yr}$,
$41$ to $62\,\mathrm{yr}$ after the top cell crosses the liquidus (between
$1179$ and $1200\,\mathrm{yr}$), with $0$ steps above $1$ and $0$ late drops
(2 runs of different code versions). With the option off, this configuration
takes about $250$ rows and has $25$ to $31$ steps above $1$, the largest between
$6$ and $10$; these counts differ between the 2 runs, and in one $T_\mathrm{surf}$ falls
from $1373\,\mathrm{K}$ to the $302\,\mathrm{K}$ table floor in one
$160\,\mathrm{yr}$ step.
In an AGNI configuration with `surf_state = 'skin'` (and different albedos,
Rayleigh scattering, observation pressure, and solver settings),
$T_\mathrm{surf}$ is a skin temperature at $0.53$ to $0.94$ of
$T_\mathrm{magma}$ in the $0.08$ run, which reaches $25\,\mathrm{kyr}$ in
$1137$ to $1138$ rows; its largest per-step drop of $T_\mathrm{magma}$ is $0.73$ of the
allowance $0.08\,T_\mathrm{surf}$, while its option-off twin drops to the table
floor in one step.

In a computed unresupplied top-cell estimate that maps the step energy
$q = c_{p,\mathrm{chord}}\,\Delta T_\mathrm{allow}$ back to entropy at a liquid
state just above the liquidus ($t = 531.5\,\mathrm{yr}$, from a separate run of the
$0.5\,\mathrm{au}$ configuration from $t = 0$ with `top_cell_dt_rel_dT_solid = 0.02`,
stopped at $600\,\mathrm{yr}$) and at the worst mushy
step of 2 of these runs, 1 per configuration ($\phi_\mathrm{top} =
0.957$, $\Phi_\mathrm{global} = 0.787$ in both; evaluated on the slice at
the $531.5\,\mathrm{yr}$ top pressure), the linearized drop-to-allowance ratio
with $\Delta S = q / T_\mathrm{top}$ is $0.786$ and $1.000$ (both run states)
at $0.08$, $0.687$ and $0.784$ at the validator maximum $0.15$,
$0.843$ and $0.891$ at $0.30$, and $1.130$ and $1.174$ at $0.50$. Under exact
constant-pressure enthalpy
$\mathrm{d}h = T\,\mathrm{d}S$ ($\int_{S_\mathrm{end}}^{S_\mathrm{top}}
T(P_\mathrm{top}, S)\,\mathrm{d}S = q$), the ratio at the same states is
$0.816$ and $1.043$ at $0.08$, $0.728$ and $0.836$ at $0.15$, and
$1.012$ and $1.257$ at $0.30$.
A grid scan over
$S_\mathrm{top} \in [S_{\min} + 300, 6000]\,\mathrm{J\,kg^{-1}\,K^{-1}}$ in steps of
$5\,\mathrm{J\,kg^{-1}\,K^{-1}}$ and $T_\mathrm{surf}/T_\mathrm{top} \in
\{0.90, 0.95, 0.99, 1.00, 1.02\}$ gives linearized maxima of $1.000$ at
$0.08$, $0.9996$ at $0.15$, $0.993$ at $0.30$, and $1.221$ at $0.50$, and
exact-enthalpy maxima of $1.106$, $1.204$, and $1.370$ at $0.08$, $0.15$, and
$0.30$. Extending the scan to $T_\mathrm{surf}/T_\mathrm{top}$ from $0.50$ to
$1.05$ in steps of $0.05$ raises the linearized maximum to $1.005$ at $0.08$
and $1.077$ at $0.15$ (the 2 plateau states above) and the exact-enthalpy
maximum to $1.110$ at $0.08$ and $1.211$ at $0.15$, both at
$T_\mathrm{surf}/T_\mathrm{top} = 1.05$ in the liquid.

## Rows while the base of the mantle freezes

How can you follow the time in which the lowest part of the mantle freezes on the core, when one time step can jump over all of it?

With the Aragog interior a run writes a row each time the lowest mantle cell has lost another 1/32 of its melt.
These rows come on top of the ordinary rows, and the ordinary time steps keep their lengths.
The setting is `interior_energetics.aragog.cmb_transition_levels` (default 32; 0 switches it off).

**Why it matters.** While the lowest cell is molten, it can exchange heat and elements with the liquid core.
When it is solid, heat leaves the core by the slow creep of solid rock.
The heat flux out of the core changes strongly between these two states.
The time-step control looks at the melt fraction of the whole mantle (`Phi_global`), and the lowest cell is a small part of it.
So an ordinary step can start with a molten and end with a solid lowest cell.

**How it works.** The melt fraction of the lowest cell falls from 1 at its liquidus to 0 at its solidus.
`cmb_transition_levels` is the number $n$ of equal parts of this range. The $n + 1$ ends of these parts are the levels.
The first level is the liquidus itself, so a row gives the time at which the cell starts to freeze.
The interior step ends when the lowest cell reaches the next level below its start ([how Aragog finds this time](https://proteus-framework.org/aragog/Explanations/phi_step_cap_rationale.html#melt-levels-of-the-lowest-cell)).
The run then solves the other modules, writes the row and writes the snapshot files of the interior and the atmosphere, also when `params.out.write_mod` skips other rows.
The next step goes on to the time at which the cut step was to end.
This time is in the column `cmb_cut_step_end`.
It is larger than 0 only on a row at a level, so it also marks these rows.

**Example.** A step starts at 2000 yr and is to end at 2600 yr.
The lowest cell reaches the level 20/32 at 2150 yr and the level 19/32 at 2420 yr.
The run writes 3 rows: at 2150 yr and 2420 yr with `cmb_cut_step_end` = 2600, and at 2600 yr with 0.

**What changes in a run and what does not.**

- The time-step control does not read the rows at a level.
- The limits on each step also act on the rest of a cut step: escape, giant impacts, `params.dt.mushy_maximum` and the end of the run. A limit can end the rest early, and the next step then starts at that time.
- The atmosphere is solved again at each level, so the surface flux follows the interior more closely than without levels. A run with levels therefore differs from a run without them, by about the error that the length of the ordinary step causes. With a fixed surface flux the two agree to the accuracy of the solver.
- Each row at a level counts as an iteration: for `params.stop.iters`, for the rows that `params.out.write_mod` selects, and for the 2 rows in sequence of `params.stop.strict`.
- The heat flux out of the core (`F_cmb`) on a row is the mean over the time since the row before, also on a row at a level. The heat flux at the top of the mantle (`F_int`) is such a mean too. With `interior_energetics.surface_bc_mode = "grey_body"` it is instead the flux at the time of the row.

**Limits.**

- A level gets no row when the step starts on it or less than 0.002 of a part above it. The row at the start of the step then has this melt fraction.
- A lowest cell that melts passes the levels without extra rows. When it freezes again in a later step, the levels below its new start get rows again.
- One passage from the liquidus to the solidus has $n + 1$ rows at a level. It has a few more when the cell melts a little on the way, or when a new structure of the planet changes the pressure at its base. After $2(n + 1)$ rows, 66 by default, the levels stay off until the next giant impact, and the log has a warning.
- PROTEUS asks for a rest of at least 1 yr after a level, and the limits on each step can make it shorter. When several levels come less than 1 yr apart at the end of a step, each of them can move the end of this step by up to 1 yr. No time is left out.
- With `core_bc = "gradient"`, and with the other interior modules, there are no such rows.

**When is the core closed off?** The run gives the state of the lowest cell and sets no time at which the mantle closes off the core.
We know no source that gives the melt fraction for it.
Choose your own criterion, as in the [tutorial](../Tutorials/core_transition.md), and read the time from the columns in the [how-to page](../How-to/usage_core_evolution.md#how-to-follow-the-freezing-of-the-mantle-base).

**Where this is checked.** The [validation case](../Validation/interior_energetics/aragog.md#extra-rows-while-the-lowest-mantle-cell-freezes) compares the levels with a run of short steps. `tests/integration/test_slow_core_transition.py` also restarts a run at a level.

## Convergence and termination

After initialisation, PROTEUS checks the enabled stop criteria at each iteration.
With `params.stop.strict = true`, a criterion must be met on each of 2 consecutive
iterations. Otherwise, 1 iteration suffices. The atmosphere errors (status 22)
stop the run immediately, even during initialisation or before the minimum time.

| Criterion | Config section | Condition |
|-----------|---------------|-----------|
| Maximum iterations | `params.stop.iters` | Loop count exceeds `maximum` |
| Maximum time | `params.stop.time` | Simulation time exceeds `maximum` |
| Solidification | `params.stop.solid` | Global melt fraction below `phi_crit` |
| Radiative equilibrium | `params.stop.radeqm` | $\lvert F_\mathrm{atm}-F_\mathrm{tidal}-F_\mathrm{radio}\rvert \le$ `rtol` $\lvert F_\mathrm{atm}\rvert$ + `atol`. With `planet.prevent_warming = true`, also $F_\mathrm{atm} < F_\mathrm{tidal}+F_\mathrm{radio}$. Rows with `atm_converged = -1` are excluded. |
| Atmosphere loss | `params.stop.escape` | Surface pressure below `p_stop` |
| Disintegration | `params.stop.disint` | Planet inside Roche limit or spinning beyond breakup |
| Unconverged atmosphere | `params.stop.stall` | `maximum` (default 150) consecutive iterations without a converged atmosphere solve (status 22) |
| Unusable atmosphere column | none, always active | third unusable AGNI column since the last converged solve (status 22) |

## Steps with a failed solve

Can you still use a run in which a solver found no solution in some steps?

One failed solve seldom ends the run. The run goes on with an older or approximate state of that module, and a negative number in a [helpfile column](../Reference/output.md#helpfile-columns) marks the row.

| Column | What a failure does | When the run stops |
|--------|---------------------|--------------------|
| `interior_converged` | Aragog and SPIDER keep the old mantle (a skipped step). The boundary interior ends the step early. | Aragog and SPIDER: third error in a row. Boundary interior: no limit |
| `struct_converged` | The planet keeps its old radius and density profile until a later update. | eighth failure in a row |
| `outgas_converged` | The run takes the fallback solution of CALLIOPE. | no limit |
| `atm_converged` | See [Levels from a rejected atmosphere solve](#levels-from-a-rejected-atmosphere-solve). | see [Deadlock detection](#deadlock-detection) |

**What a skipped step means.** Time goes on, but the mantle does not cool. With Aragog the next solve does not catch up, so the mantle is late by about the length of the step. With skipped steps of 50 yr and 150 yr, the mantle at $10^5$ yr is about as hot as it should be 200 yr earlier. This estimate is worse when the heating by the star or the tides changes during these steps. SPIDER keeps its own clock and catches up in the first step that is longer than the delay.

**When you can use the run.** With Aragog or SPIDER, take the rows with `interior_converged` = -1 and add their step lengths, each the time difference to the row before. The sum is the largest possible delay. The run is usable when the sum is short compared with the time over which your result changes, such as the time to solidify. Do not use a marked row itself as a result. With many marked rows, or one during fast change, find the cause first. The boundary interior cools during a marked step and only ends it early, so its marked steps add no delay.

**Where you see it.** The end of the log counts the marked rows of each module, `plot_global` draws a thin red line at each, and `proteus grid-summarise` finds the [completed cases with skipped steps](../How-to/usage_grids.md#viewing-grid-status).

**Where this is checked.** `tests/integration/test_integration_solve_outcomes.py` measures the delay with a simple interior, and checks that a restart continues the count of failures.

## Mass conservation

PROTEUS enforces whole-planet mass conservation as a runtime invariant. After
each outgassing call, `assert_mass_conservation` verifies:

1. $M_\mathrm{atm} \leq M_\mathrm{planet}$ (atmospheric mass cannot exceed
   total planet mass)
2. $\sum_s m_{s,\mathrm{atm}} = M_\mathrm{vol,atm}$ within a relative tolerance
   of $10^{-6}$, summed over the volatile and noble species (excludes rock vapours)

A violation raises a `RuntimeError` and halts the simulation. This invariant
was introduced as part of the whole-planet oxygen accounting framework to
prevent the mass budget from silently diverging.

With `outgas.vapourise = true`, rock vapour enters the atmosphere without being taken from the interior, so the first mass conservation check is not applied. See [Model description](model.md#whole-planet-mass-is-not-conserved-when-vapourisation-is-enabled).

## Surface gravity follows the interior mass

Which gravity do the other modules read? The helpfile column `gravity` (m s$^{-2}$). It must equal $G M_\mathrm{int}/R_\mathrm{int}^2$, with $G$ the gravitational constant, $M_\mathrm{int}$ (`M_int`, kg) the interior mass and $R_\mathrm{int}$ (`R_int`, m) the interior radius.

`assert_gravity_follows_mass` checks this within a relative tolerance of $10^{-9}$ at 2 points of each iteration:

1. after the interior and structure step, before trapping, outgassing and the atmosphere read `gravity`;
2. before the row is written to the helpfile.

A larger difference, or a value that is not finite, raises a `RuntimeError` and halts the simulation. See [The gravity that the other modules read](model.md#the-gravity-that-the-other-modules-read).

**Where this is checked.** `tests/utils/test_coupler.py` holds the check, and `tests/test_proteus.py` holds the 2 points in the loop.

## Deadlock detection

When using the AGNI atmosphere module, the Newton solver can occasionally fail
to converge while the interior state is effectively frozen (bit-exact
`T_magma` and `Phi_global` between iterations). PROTEUS detects this deadlock
by tracking consecutive iterations where:

- The atmosphere solver did not converge
- The interior state has not changed (within machine precision)
- The atmospheric flux is unchanged (relative tolerance $< 10^{-6}$)

After three consecutive deadlocked iterations, PROTEUS aborts with a
diagnostic message identifying the stuck state.

## When does AGNI treat the atmosphere as transparent?

In a transparent atmosphere, radiation from the surface reaches space without absorption or scattering by gas. PROTEUS compares the surface pressure with `atmos_clim.agni.psurf_thresh` in bar. The default limit is 0.0001 bar, or 10 Pa. It sets where the solver changes its treatment of radiation. The opacity of a particular gas can still matter at that pressure.

- Below the limit AGNI turns off gas opacity and scattering. It places the bottom of the model column at 1.1 times the top pressure.
- At or above the limit AGNI uses the full column. If the pressure rises back to the limit, PROTEUS allocates the column again to restore opacity.
- PROTEUS rejects a configuration if the full grid cannot fit between the top pressure and the pressure limit. It also checks both boundaries when AGNI builds the grid. Lower `atmos_clim.p_top` or increase the limit.

In a full column, AGNI samples the grid edge nearest to the observation pressure `atmos_clim.p_obs` when you set it to a number. If the requested pressure exceeds the surface pressure, the reported radius `R_obs` is the surface radius. The output `p_obs` still gives the requested pressure in bar.

At 10 Pa a steam column with a transparent surface temperature of 800 K gives 7.79% less outward flux when gas absorption is included. This difference depends on composition, irradiation and temperature.

**Where this is checked.** See [Gas opacity near the transparent limit](../Validation/atmos_clim/agni.md#gas-opacity-near-the-transparent-limit).

### Set the limit below the escape stop

With `params.stop.escape.enabled = true`, a run can end once the surface pressure is at or below `p_stop` in bar. PROTEUS checks this after the atmosphere solve of each step, except in the first steps, which bring the modules into balance. Keep `psurf_thresh` below `p_stop`:

- **Limit below the stop.** The run ends before AGNI turns off gas opacity. A single step can still cross both pressures, for example when the atmosphere empties at desiccation. That row is transparent, and it is the last one.
- **Limit above the stop.** The run goes on between the two pressures without gas opacity. PROTEUS does not warn about this order.
- **Stop held back.** `params.stop.time.minimum` (1000 yr by default) and `params.stop.iters.minimum` delay the end of the run, and `params.stop.strict = true` needs 2 rows in sequence. The pressure can then fall below the limit before the run ends.

Check also that escape can reach `p_stop`. Unless `escape.reservoir = "bulk"`, escape removes nothing while the atmosphere holds less element mass than `outgas.mass_thresh`, 10$^{16}$ kg by default. A mass $M$ of gas gives a surface pressure of $M g / (4 \pi R^2)$ for a planet of radius $R$ and surface gravity $g$. For the planet of 1 Earth mass below ($R$ = 6285 km, $g$ = 10.09 m s$^{-2}$), 10$^{16}$ kg gives 0.0020 bar. For a lower `p_stop`, lower `outgas.mass_thresh` too.

Three short runs show these cases for a steam atmosphere. A step with escape removes 1/4 of the atmosphere, the largest share that PROTEUS allows. The melt releases most of that gas again, so the pressure falls by 2.5% in such a step. The runs use `input/dummy.toml` with AGNI, a conducting skin, no rainout or oceans, dummy escape at 10$^6$ kg/s and no minimum time. Each run starts just above the pressure that it tests. They were run once, not by a test.

| `p_stop` \[bar\] | `psurf_thresh` \[bar\] | `mass_thresh` \[kg\] | Start \[bar\] | Result |
|---|---|---|---|---|
| 0.001 | 0.0001 | 10$^{12}$ | 0.00104 | The run ends at 0.00099 bar with [status 15](../Reference/output.md#status-codes). Every row has a full column. |
| 0.001 | 0.0001 | 10$^{16}$ | 0.00207 | The pressure stays at 0.00202 bar, because escape removes nothing more (`esc_step_kg` is 0). The run does not reach `p_stop`. |
| 0.0001 | 0.001 | 10$^{12}$ | 0.00101 | Below 0.001 bar the column is transparent. From the last full row to the first transparent row, `T_surf` falls from 1926 to 1718 K and `F_atm` rises by 8.5%. |

**Where this is checked.** `test_escape_stop_and_transparent_limit` in `tests/atmos_clim/test_agni.py` gives a falling pressure to the AGNI update and to the stop check. It checks which rows are transparent and which row ends the run.

## Levels from a rejected atmosphere solve

A solver that rejects its solution still returns an atmospheric structure, and the photospheric and XUV levels read off that structure can sit far outside the planet. Escape reads $R_\mathrm{xuv}$ from the previous iteration, and the energy-limited rate goes as $R_\mathrm{xuv}^3$, so an unusable structure would otherwise become a large mass-loss rate that looks like a physical result. The ZEPHYRUS dispatcher reads the whole column, so a rejected solve also keeps the column of the last converged one for escape, and the helpfile column `esc_profile_source` records which column each escape step read (1 the latest solve, 2 an earlier converged one, 3 an isothermal column at the equilibrium temperature, used with the dummy atmosphere, under AGNI's transparent mode, and before the first converged solve). An envelope so weakly bound that the isothermal column holds fewer than three bound levels (a surface Jeans parameter near 2.5 or below) gets a short isothermal column out to twice the surface radius, on which the dispatcher reads boil-off. A step on which escape does not run writes -1 to `esc_kn_sonic`, `esc_lambda`, `esc_T_exo`, `esc_T_esc_neutral`, `esc_T_esc_plasma`, `esc_f_ion_exo`, `esc_efficiency`, and `esc_T_wind`, and 0 to the regime, branch, column-source, base-clamp, and flag columns. These diagnostics start a run at -1, so they also read -1 under the `el` scheme and every other escape model, and a resumed run whose helpfile predates these columns reads them in the same way.

When the atmosphere solve does not converge, PROTEUS therefore substitutes the
radius, pressure, temperature and gravity of both levels ($R_\mathrm{obs}$,
$p_\mathrm{obs}$, $T_\mathrm{obs}$, $g_\mathrm{obs}$, $R_\mathrm{xuv}$,
$p_\mathrm{xuv}$, $T_\mathrm{xuv}$, $g_\mathrm{xuv}$) together with the volume
mixing ratios at the XUV level, using the values from the most recent converged
solve. A warning reports each such iteration, and the substituted values are
listed at debug level. The levels are carried as a group, so a held radius is
never combined with the pressure, temperature, gravity or composition of a
rejected structure; the quantities derived from the radius, such as
$\rho_\mathrm{obs}$ and the transit depth, are computed from the carried value.
Fluxes and surface state are not carried with the levels: the coupling advances
on them, and the deadlock detector above needs to see them stop moving. The one
exception is a column that cannot set the energy balance (next section).

The record of converged levels is not written to the output files, so a resumed
run starts without one. If the first solve of such a run is rejected, it falls
back on the last committed row instead, which was written before the run began
and is the state escape would have used in any case; the warning names which of
the two sources it used. Later solves never reach back to the committed rows,
because once a run has begun writing rows, an empty record means those rows carry
rejected levels themselves. A run with nothing to fall back on keeps the levels of
the rejected structure and warns that it is doing so. Modules without a nonlinear
solve (JANUS, the dummy module, and AGNI's transparent and prescribed-temperature
branches) always report convergence and are unaffected.

Each warning gives the number of consecutive iterations without a converged solve.
After 10 iterations PROTEUS logs an error. The interior can still cool, so the
[deadlock check](#deadlock-detection) alone cannot limit this count.
By default, PROTEUS stops with status 22 after 150 such iterations, even if the
interior changes. Set `params.stop.stall.maximum` to change this limit.
Setting `params.stop.stall.enabled = false` disables only this limit.
The deadlock check and the check for unusable columns remain active.
If the interior still changes and each rejected column has usable fluxes, the
run can continue until another stop criterion is met.

## Fluxes from a column that cannot set the energy balance

What does the run do when the atmosphere returns fluxes that are not usable?
The row then takes the fluxes of the last converged solve, and the run stops at the
third such column since that solve. Here a converged solve is one whose column is also
usable.

AGNI returns a column: the atmosphere from the surface to the top, with its fluxes.
It computes them with SOCRATES, a radiative transfer code, band by band across the
spectrum. Where SOCRATES returns a non-finite flux in a band, AGNI stores 1 W m$^{-2}$
there (the fill value). For example, for pure steam at 270 bar and the Proudspire
file with 64 bands, every band fails: the outgoing longwave flux $F_\mathrm{olr}$ is
64 W m$^{-2}$, and the net upward flux $F_\mathrm{atm}$ is $-130$ W m$^{-2}$. This
negative value tells the interior that the planet gains heat, unless
`planet.prevent_warming` limits it to a small positive value. PROTEUS checks the column
before that limit.

### Which columns are unusable

PROTEUS checks each AGNI column, converged or not; columns from JANUS and the dummy
module are not checked. A column cannot set the energy balance, and we call it an
unusable column, where:

- $F_\mathrm{atm}$, $F_\mathrm{olr}$, the outgoing shortwave flux $F_\mathrm{sct}$ or
  the surface temperature $T_\mathrm{surf}$ is not finite;
- $T_\mathrm{surf}$ or $F_\mathrm{olr}$ is not positive;
- a band at the top holds the fill value, which PROTEUS reads from AGNI.

### What an unusable row takes

For an unusable column:

- $F_\mathrm{atm}$, $F_\mathrm{olr}$, $F_\mathrm{sct}$ and the Bond albedo come from
  the last converged solve; after a resume, from the last row with
  `atm_converged` = +1 whose $T_\mathrm{surf}$ and $F_\mathrm{olr}$ are positive;
- under a conductive skin, $T_\mathrm{surf}$ keeps the difference
  $T_\mathrm{magma} - T_\mathrm{surf}$ of the last converged skin solve at this
  step's magma temperature $T_\mathrm{magma}$, with its sign: after a solve with a
  negative $F_\mathrm{atm}$, the surface stays above $T_\mathrm{magma}$. Otherwise, or
  where no skin solve is recorded or that temperature would not be positive, it stays
  the input;
- the row has `atm_converged` = -1, so the levels are held too (see
  [Levels from a rejected atmosphere solve](#levels-from-a-rejected-atmosphere-solve));
- the run stops with [status 22](../Reference/output.md#status-codes) at the third
  unusable column since the last converged solve (`ATMOS_NONPHYSICAL_MAX` in
  `atmos_clim/wrapper.py`), and at once when no converged solve exists.

A rejected column that passes the check keeps its own fluxes. This includes a column
with a negative $F_\mathrm{atm}$.

Four helpfile columns record the outcome, so a carried row is identifiable from the
output alone: `atm_converged`, `atm_levels_stale`, `atm_nonphysical_iters` and
`atm_fluxes_carried` (see [Output format](../Reference/output.md#planet-energy-fluxes)).
A resume reads back the 2 counts, so each job of a chain keeps them.

### Time step on a carried row

On a row that takes the fluxes of the last converged solve (`atm_fluxes_carried` = 1),
the adaptive time step does not grow. Where the controller would grow it, the next step
keeps the size of the previous step, or the time-step floor (`params.dt.minimum` plus
`params.dt.minimum_rel` times the model time) if that is larger. The step can still
shrink.

### Energy-balance stop on a rejected row

A rejected solve can return a flux close to zero by chance. PROTEUS skips both
energy tests on every row with `atm_converged = -1`, whether the flux comes from
that solve or from an earlier one. Neither global balance nor the end of cooling
can give status 14 on that row. The escape test still uses the surface pressure
from outgassing, and the solidification test still uses the interior melt fraction.

### Limits

- The record of the last converged solve has no age limit. After a long run of rejected
  solves with their own fluxes, an unusable column takes the fluxes of a converged solve
  from many rows back, although the planet has changed since then.
- Nothing clears the record at a giant impact. The first unusable column after an impact
  can take the fluxes of a solve from before it.
- The carried surface keeps the skin balance
  $F_\mathrm{atm} = (k/d)(T_\mathrm{melt} - T_\mathrm{surf})$ with the carried flux only
  while the skin thickness $d$ and the conductivity $k$ stay those of the recorded solve
  and no lid acts, so that $T_\mathrm{melt} = T_\mathrm{magma}$. A saturation skin whose
  thickness changes, or a live lid, puts the carried row off that balance. The run keeps
  the offset, so the surface stays continuous.
- After a resume, the record comes from the committed rows. A row written before the band
  check existed can hold a column at the fill value with `atm_converged` = +1. Its
  $F_\mathrm{olr}$ (the band count) is positive, so the resume cannot reject it, and the
  row is used.

**Where this is checked.** [Column that cannot set the energy balance](../Validation/atmos_clim/wrapper.md).

## The XUV level is limited to the Hill radius

Independently of convergence, the XUV level itself is bounded: gas beyond the
Hill radius is not bound to the planet, so an XUV radius outside it would size
the escape cross-section with material the planet does not hold, and the
energy-limited rate grows as the cube of the excess. With `escape.hill_clamp`
enabled (the default under the energy-limited `el` scheme), each atmosphere module limits $R_\mathrm{xuv}$ to
`escape.hill_clamp_frac` of the Hill radius, floored at $R_\mathrm{int}$ since
the solid body is always bound. The level moves as a whole: $p_\mathrm{xuv}$,
$T_\mathrm{xuv}$, $g_\mathrm{xuv}$ and the XUV-level mixing ratios are read at
the clipped radius, so escape never sees a radius from one level combined with
a composition from another. Each engagement is logged as a warning. The
observed level is not clipped; a transit radius beyond the Hill radius is
reported as computed and flagged by the orbit module's existing warning.
Under the ZEPHYRUS dispatcher the clip is off unless set: the dispatcher tests the flow radius of each escape branch against the Roche lobe and carries the mass transfer through the inner Lagrange point as a rate of its own.

## Energy conservation diagnostics

Which heat sources enter the energy balance, and how does PROTEUS check it?
The net heat loss is the atmospheric flux minus the radiogenic and tidal fluxes, `F_atm - F_radio - F_tidal` in W m$^{-2}$.
With `params.stop.radeqm.enabled = true`, equilibrium requires a loss of magnitude at most `atol + rtol * abs(F_atm)`.
In `params.stop.radeqm`, `atol` has units of W m$^{-2}$ and `rtol` is dimensionless.
If `planet.prevent_warming = true`, a negative net loss also meets the stop criterion because the planet would gain heat.
The test skips rows whose atmosphere solve did not converge ([Energy-balance stop on a rejected row](#energy-balance-stop-on-a-rejected-row)).
With the test enabled and `params.dt.method = "adaptive"`, the last 2 losses give an estimate of the time to equilibrium.
This estimate can limit the next step, including [on resume](../Reference/output.md#heat-fluxes-on-resume).

Aragog and SPIDER divide radiogenic and tidal power (`Q_radio_W` and `Q_tidal_W`, in W) by the area at the top of the solver mesh.
These fluxes measure heat production per unit area even when the mantle stores heat.
With the default `interior_energetics.heat_tidal = false`, neither the NumPy nor the JAX solver in Aragog adds tidal heat to the mantle.
Aragog then reports zero tidal power even if the orbit module supplies tidal rates.
With `heat_tidal = true`, Aragog uses the latest tidal rates during initialisation.
These rates can give nonzero power even when a step lasts zero seconds and adds no energy.
Each shell contributes its rate in W kg$^{-1}$ times its [heated mass](../Reference/output.md#heat-sources-in-aragog-and-spider) in kg.
At fixed shell volume, a rise in density increases this mass.
The [radiogenic flux](../Validation/interior_energetics/aragog.md#radiogenic-power-and-surface-flux) can then rise even as the rate per kilogram decays.

For Aragog, PROTEUS compares the heat from changes in specific entropy with the accumulated boundary and source energies.
These include the step integrals of radiogenic and tidal power, `step_dE_Q_radio_J` and `step_dE_Q_tidal_J`, in J.
Multiplication of the final power by the duration of a step misses any change in power within the step.
The helpfile gives the difference in joules (`E_residual_cons_J`) and as a fraction of the accumulated heat (`E_residual_cons_frac`).

For a finer per-component flux decomposition in the Aragog NetCDF output,
set `interior_energetics.write_flux_diagnostics = true` (disabled by default).
