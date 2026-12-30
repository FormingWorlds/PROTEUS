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

Within each iteration, the modules run in a fixed order. A module can still read a value from the previous step if the current step has yet to update it.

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
   With Aragog and Zalmoxis the structure is then solved again at the temperature
   of the re-melted mantle and of the core (see
   [the structure of the planet after an impact](model.md#the-structure-of-the-planet-after-an-impact)).
   The orbit takes the impact's change in semi-major axis and eccentricity.
   PROTEUS recalculates the incident stellar flux on this row before escape and
   the atmosphere use it, even within the usual `params.dt.starinst` interval.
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
   stellar radius, effective temperature, and luminosity from
   pre-computed evolutionary tracks at the current stellar age. Recomputes
   the instellation flux and XUV flux. This happens when more than `params.dt.starinst` years
   have passed, with each new spectrum, on the row of a giant impact, and when the interior limits its time step. The stellar spectrum is
   updated less often: when more than `params.dt.starspec` years have passed, when the star changes its
   temperature by more than 50 K or its $\log_{10} g$ by more than 0.1
   ([The light of the star](star_light.md)), or when an impact changes the distance used to scale it.
   Chemistry then reads the flux at the new orbit from the spectrum file. The file name holds the time to
   0.001 yr; of 2 spectra inside 0.001 yr only the later one stays. The helpfile
   stores the times of the last updates and the star age and distance of the
   last spectrum, so a resumed run computes that spectrum again, AGNI builds its
   spectral file from the `.sflux` file of that update, and the run updates at
   the same rows as a run that goes through in one go.

7. **Atmospheric escape** (`run_escape`): Computes mass loss rates for each element (H, C, N, S, O) based on the XUV flux, planet mass, and current atmospheric composition. Escape precedes the climate solve. When the default ZEPHYRUS dispatcher uses a converged column, that column comes from an earlier step. Updates element inventories by debiting the escaped mass. Only active after the initialisation stage.

   In runs with Aragog and Zalmoxis, escape reads the new radius after a structure update but uses the mass and interior flux from before the update.
   Across 246 stored steps with a change of radius, the change in surface area at fixed flux changed the inferred interior power by up to 1.008%.
   None selected boil-off or overflow. This power difference does not measure a change in escape rate.
   In the 3 energy-limited steps, the updated mass changed the calculated rate by up to 0.051% at fixed planet and XUV radii, with the Hill radius and tidal factor recalculated. The rate comparison covers only these 3 steps.

8. **Outgassing** (`run_outgassing_and_vapourisation`): Given the updated
   element inventories, mantle temperature, and melt fraction, computes the thermodynamic
   equilibrium partitioning of volatiles between atmosphere, melt, and solid.
   Writes partial pressures, mixing ratios, and atmospheric mass to `hf_row`.
   The surface pressure uses the mass factor of the last AGNI column. When the
   gas mass is more than 0.4 % off the mass of the shell that step 9 finds,
   steps 8 and 9 repeat in the same row (see
   [The gas mass fits the column of its own row](gas_mass.md#the-gas-mass-fits-the-column-of-its-own-row)
   and [the cases with a flat layer](gas_mass.md#when-the-flat-mass-stays)).
   After this step, on each of the 4 outgassing paths (see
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
  With `interior_energetics.surface_flux_law = "follow"`, the tolerance for the change of `F_atm`
  is [at least `F_atm_slope` times 1 K](surface_heat_loss.md#which-parts-of-the-time-step-change).

  After a slowdown, `params.dt.hysteresis_iters` sets how many requests for
  a longer step use the smaller of `scale_incr` and `hysteresis_sfinc`.
  Zero disables this limit. A hold preserves the count. Another slowdown resets it.
  Each accepted step that requests an increase uses one count, even if a retry
  or another limit shortens the step. This includes a fallback step that keeps
  the previous interior state (see [Steps with a failed solve](#steps-with-a-failed-solve)). Failed attempts use no counts.

- **`proportional`**: The timestep is proportional to the current simulation
  time: $\Delta t = t / C$ where $C$ is `params.dt.propconst`.

- **`maximum`** requests `params.dt.maximum` for steady-state runs.

Before any of these methods applies, the first 2 model years use a step of
1 yr (`static`). After that, while the history has at most `params.dt.window` + 3
rows, the step is `params.dt.initial`, even on a row that carries the flux of an
earlier solve. A giant impact starts this count again at the impact row.

The controller compares no row from before the impact. The `params.dt.minimum_rel`
part of the smallest step, like the step of the `proportional` method, counts the
time from the impact. The reason is the flux: by default (`surface_flux_law = "held"`) the interior keeps the atmospheric
flux of a row over the whole next step, and a freshly melted surface radiates about
$10^5\,\mathrm{W\,m^{-2}}$. For an impact of $0.1\,M_\oplus$ on $1\,M_\oplus$ that
puts $5.3 \times 10^{30}\,\mathrm{J}$ into the mantle, a step of
$10\,\mathrm{yr}$ removes 0.5 % of this heat, and a step of $3200\,\mathrm{yr}$
removes 1.4 times this heat. A partial re-melt under a thin atmosphere is more
sensitive: in the tutorial
[giant impacts with a partial re-melt](../Tutorials/giant_impact_remelt.md) the
surface radiates $9 \times 10^5\,\mathrm{W\,m^{-2}}$ after the impact, and a step of
$100\,\mathrm{yr}$ removes 80 % of the heat of the re-melt. Set
`params.dt.initial` to about $10\,\mathrm{yr}$ in such a run. The
[validation of the time step after an impact](../Validation/interior_energetics/timestep.md)
gives the error of this rule.

In long steps this held flux can also make the surface temperature swing around its balance.
[Heat loss of the mantle during a step](surface_heat_loss.md) explains why, and how `interior_energetics.surface_flux_law = "follow"` removes the swing.

After the static and initial steps, all methods apply `params.dt.minimum`
(which holds except where atmospheric
escape, the top-cell drain cap, solver retries, mushy-zone limiting, impact
landing steps, and other caps, among them growth, evection, bolometric clamp,
and the final-time cap, shorten the step; escape and the drain cap stop at
`minimum * step_dt_floor_frac`, while other caps can go lower) and
`params.dt.maximum` bounds. During the mushy zone (melt fraction between
`phi_crit` and `mushy_upper`), the timestep is additionally capped at
`params.dt.mushy_maximum` to resolve the rapid solidification transition.
After a step with escape, the next step is at most the time in which the same rate
removes the share `escape.step_max_frac` of the mass that is left, down to
`minimum * step_dt_floor_frac`. A step can still ask for more than this share: the
first step with escape, a step on which the rate jumps or the reservoir shrinks, and
each step that the floor holds above the limit. The cap holds the excess back, so the
loss is late by the part of the step that the cap did not allow. These delays add up
while the floor holds, and the mass left then depends on the cap.
When `interior_energetics.module = 'aragog'` and
`interior_energetics.aragog.top_cell_dt_limit = true` (incompatible with
`interior_energetics.surface_bc_mode = 'grey_body'`), the timestep is further
capped at the top-cell sensible-heat drain timescale $\tau_\mathrm{drain}$
(floored at `params.dt.minimum * escape.step_dt_floor_frac`, which can sit
below `params.dt.minimum`), and the post-step `tmagma_atol`/`tmagma_rtol` clip
(maximum increase $\mathrm{atol} + \mathrm{rtol} \times T_\mathrm{magma,prev}$)
on `T_magma` is skipped on steps where
$\tau_\mathrm{drain}$ is finite and the step does not exceed
$\tau_\mathrm{drain}$ (staying active when the escape step floor or an
impact-landing snap-forward places the step above $\tau_\mathrm{drain}$, while
`planet.prevent_warming` continues to clamp `T_magma`, `Phi_global`,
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
[Rayleigh scattering](model.md#scattering-of-ultraviolet-light), observation pressure, and solver settings),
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

### Steps with a limited rise of temperature

`T_magma` can rise by at most `tmagma_atol` + `tmagma_rtol` $\times\ T_\mathrm{magma,prev}$ in one step: 80 K at 3000 K with the default values 20 K and 0.02. A row that would rise more takes the largest allowed temperature and has `T_magma_clipped` = 1. There is no such limit at the start of a run and in the Aragog steps that the drain time limit above covers. A [giant impact](#execution-order-per-iteration) sets `T_magma` again after the interior step, so its row has `T_magma_clipped` = 0, and the next step has no limit. Where a [sub-grid lid](lid_coupling.md) acts in the step, the run stops instead.

- **Aragog and SPIDER** keep their own state, so the interior loses no heat and `Phi_global` is the solved melt fraction. In such a row outgassing uses the limited temperature with the solved melt fraction (`planet.prevent_warming` still limits both).
- **The boundary interior** starts each step from `T_magma`, so its melt fraction is that of the limited temperature. The heat above the limit is lost.
- **The dummy interior** also starts from `T_magma`, but it shortens each step to stay within the limit, also after an impact. It loses no heat.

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
iterations. Otherwise, 1 iteration suffices. The errors in the last 4 rows
of the table stop the run immediately, even during initialisation or before the minimum time.

| Criterion | Config section | Condition |
|-----------|---------------|-----------|
| Maximum iterations | `params.stop.iters` | Loop count exceeds `maximum` |
| Maximum time | `params.stop.time` | Simulation time exceeds `maximum` |
| Solidification | `params.stop.solid` | Global melt fraction below `phi_crit` |
| Radiative equilibrium | `params.stop.radeqm` | $\lvert F_\mathrm{atm}-F_\mathrm{tidal}-F_\mathrm{radio}\rvert \le$ `rtol` $\lvert F_\mathrm{atm}\rvert$ + `atol`. With `planet.prevent_warming = true`, $F_\mathrm{atm} < F_\mathrm{tidal}+F_\mathrm{radio}$ also stops the run. Rows with `atm_converged = -1` are excluded. With `surface_flux_law = "follow"`, the test [uses `F_int` and has more conditions](#energy-conservation-diagnostics). |
| Atmosphere loss | `params.stop.escape` | Surface pressure at or below `p_stop`. Escape can reach a low `p_stop` because the [mass threshold](outgas.md#the-mass-threshold-of-a-thin-atmosphere) falls with the atmosphere. |
| Disintegration | `params.stop.disint` | Planet inside Roche limit or spinning beyond breakup |
| Unconverged atmosphere | `params.stop.stall` | `maximum` (default 150) consecutive iterations without a converged atmosphere solve (status 22) |
| Unusable atmosphere column | none, always active | third unusable AGNI column since the last converged solve (status 22) |
| Repeated limited rise of `T_magma` | none, always active with `surface_flux_law = "follow"` | `T_magma_clipped` = 1 in the present row and in at least 3 of the last 5 rows (status 31) |
| Wrong heat loss | none, always active | the own `F_atm` of a rejected solve has the other sign than that of the last converged solve, or is too far from it ([status 32](#stop-on-a-wrong-heat-loss)) |

With Aragog, a limited row has a `T_magma` that does not match the state of the interior. One such
row can follow from a long step. Several close together are a sign that the heat loss and the
temperature no longer agree, so do not use the rows after them. With `surface_flux_law = "follow"`
the run stops there. A restart keeps the count: the rows up to the snapshot from which the run
resumes count too. A resumed run stops only on a new limited row, so it can go on after you repair
the cause. With any other law the run does not stop. When a run with limited rows ends with a
`Completed` status, the text in the `status` file gives their number, for example
`Completed (target time); rise of T_magma limited in 4 of 812 rows`.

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

## How AGNI starts a second attempt

What temperature does AGNI try if its first energy solve fails? On the first iteration, a surface with a conducting [skin](lid_coupling.md) gets a new estimate. PROTEUS gives the surface and every level of the atmosphere the same temperature. AGNI starts the surface temperature in its energy solve 1 K above the lowest cell centre. It then solves the full energy balance with the same tolerances.

To estimate the temperature, treat the surface as a black body that loses all the heat conducted through the skin. The estimate $T$ in K satisfies

$$
\sigma T^4 = \frac{k}{d}(T_\mathrm{melt}-T).
$$

Here $\sigma$ is the Stefan-Boltzmann constant, $k$ is the thermal conductivity in W m$^{-1}$ K$^{-1}$, $d$ is the skin thickness in m and $T_\mathrm{melt}$ is the melt temperature in K. Under a [lid](lid_coupling.md#what-the-atmosphere-call-sees), `lid_boundary` in `atmos_clim/common.py` combines the lid and the open surface as parallel conductors. Then $k/d$ is their combined conductance, where the lid conducts at most as well as the skin. $T_\mathrm{melt}$ is the mean of the lid-base temperature and the open-melt temperature, which is never below the lid base. The weight of each is its conductance times its share of the surface area. The lid page calls this mean $T_\mathrm{magma,call}$. Both fluxes are in W m$^{-2}$. As $T$ rises from zero to $T_\mathrm{melt}$, emission increases and conduction decreases to zero. They agree at just one temperature.

For melt at 4227 K and a conductance $k/d$ of 200 W m$^{-2}$ K$^{-1}$, the estimate is 1724 K. This estimate assumes unit emissivity and leaves out both the absorption by the gas and the light of the star. The final surface can therefore be much hotter than the estimate: under a thick column, or where the star heats the surface more than conduction does, for example through a thick lid. The estimate is only the start value of the second attempt in the first atmosphere solve. The solve itself includes the gas and the star.

- If the first attempt succeeds, the solver keeps its result. A separate [pressure bound](../Reference/lid_coupling.md#agni-start-temperatures) can change the input even to that attempt.
- On the first iteration, a fixed surface uses a grey radiation estimate on its first retry. A third attempt or a later step does not use the skin estimate.
- If the estimate lies outside the temperature limits of AGNI, or AGNI refuses the isothermal profile, PROTEUS writes a warning and uses the grey radiation estimate instead. The lower limit is `atmos_clim.tmp_minimum`, or 1 K if that is larger.

**Where this is checked.** [The second attempt in AGNI](../Validation/atmos_clim/agni.md#the-second-attempt-in-agni) checks the estimate against the flux balance and 2 recorded starts.

## Deadlock detection

When using the AGNI atmosphere module, the Newton solver can occasionally fail
to converge while the interior state is frozen. PROTEUS detects this deadlock
by tracking consecutive iterations where:

- The atmosphere solver did not converge
- `T_magma` and `Phi_global` are equal to the last bit. For the `boundary` interior,
  `T_surf` must be equal too, because this interior steps it by its own equation
- The atmospheric flux is unchanged (relative tolerance $< 10^{-6}$)

After three consecutive deadlocked iterations, PROTEUS aborts with a
diagnostic message identifying the stuck state.

A rejected row that [takes the flux of the last converged solve](#what-a-rejected-row-takes)
repeats this flux by itself. In the first 3 rows since convergence, only an unusable
column counts if the row carries the flux. An earlier unusable column does not make
a physical rejection count. From the fourth row on, the interior state decides, because a planet
that cools at this flux changes it in each step. Over a solid mantle in the `boundary` interior,
`T_magma` can stay equal to the last bit while the surface still cools, and the run goes on.
When the whole state is equal to the last bit, the detector counts the row and stops the run
after 3 such rows in succession.

## When does AGNI treat the atmosphere as transparent?

In a transparent atmosphere, radiation from the surface reaches space without absorption or scattering by gas. PROTEUS compares the surface pressure with `atmos_clim.agni.psurf_thresh` in bar. The default limit is 0.0001 bar, or 10 Pa. It sets where the solver changes its treatment of radiation. The opacity of a particular gas can still matter at that pressure.

- Below the limit AGNI turns off gas opacity and scattering. It places the bottom of the model column at 1.1 times the top pressure.
- At or above the limit AGNI uses the full column. If the pressure rises back to the limit, PROTEUS allocates the column again to restore opacity.
- PROTEUS rejects a configuration if the full grid cannot fit between the top pressure and the pressure limit. It also checks both boundaries when AGNI builds the grid. Lower `atmos_clim.p_top` or increase the limit.

In a full column, AGNI samples the grid edge nearest to the observation pressure `atmos_clim.p_obs` when you set it to a number. If the requested pressure exceeds the surface pressure, the reported radius `R_obs` is the surface radius. The output `p_obs` still gives the requested pressure in bar.

Compare 2 steam columns at 10 Pa with the same magma temperature. The transparent column has a surface temperature of 800 K. The full column, with gas absorption, gives 7.07% less outward flux. This difference depends on composition, irradiation and temperature.

**Where this is checked.** See [Gas opacity near the transparent limit](../Validation/atmos_clim/agni.md#gas-opacity-near-the-transparent-limit).

### Set the limit below the escape stop

With `params.stop.escape.enabled = true`, a run can end once the surface pressure is at or below `p_stop` in bar. PROTEUS checks this after the atmosphere solve of each step, except in the first steps, which bring the modules into balance. Keep `psurf_thresh` below `p_stop`:

- **Limit below the stop.** The run ends before AGNI turns off gas opacity. A single step can still cross both pressures, for example when the atmosphere empties at desiccation. That row is transparent, and it is the last one.
- **Limit above the stop.** The run goes on between the two pressures without gas opacity. PROTEUS does not warn about this order.
- **Stop held back.** `params.stop.time.minimum` (1000 yr by default) and `params.stop.iters.minimum` delay the end of the run, and `params.stop.strict = true` needs 2 rows in sequence. The pressure can then fall below the limit before the run ends.

For a low `p_stop`, PROTEUS lowers the mass below which escape treats an element as absent, in step with the mass of the atmosphere ([rule and limits](outgas.md#the-mass-threshold-of-a-thin-atmosphere)). So `outgas.mass_thresh` can keep its default.

Two short runs show the first 2 cases for a steam atmosphere. A step with escape removes 1/4 of the atmosphere, the largest share at the default `escape.step_max_frac` = 0.25 (values up to 1 are allowed). The melt releases most of that gas again, so the pressure falls by 2.5% in such a step. The runs use `input/dummy.toml` with AGNI, a conducting skin, no rainout or oceans, dummy escape at 10$^6$ kg/s and no minimum time. Each run starts just above the pressure that it tests. They were run once, not by a test.

| `p_stop` \[bar\] | `psurf_thresh` \[bar\] | Start \[bar\] | Result |
|---|---|---|---|
| 0.001 | 0.0001 | 0.00104 | The run ends at 0.00099 bar with [status 15](../Reference/output.md#status-codes). Every row has a full column. |
| 0.0001 | 0.001 | 0.00101 | Below 0.001 bar the column is transparent. From the last full row to the first transparent row, `T_surf` falls from 1926 to 1718 K and `F_atm` rises by 8.5%. |

**Where this is checked.** `test_escape_stop_and_transparent_limit` in `tests/atmos_clim/test_agni.py` gives a falling pressure to the AGNI update and to the stop check. It checks which rows are transparent and which row ends the run.

## Levels from a rejected atmosphere solve

A solver that rejects its solution still returns an atmospheric structure, and the photospheric and XUV levels read off that structure can sit far outside the planet. Escape reads $R_\mathrm{xuv}$ from the previous iteration, and the energy-limited rate goes as $R_\mathrm{xuv}^3$, so an unusable structure would otherwise become a large mass-loss rate that looks like a physical result. The ZEPHYRUS dispatcher reads the whole column, so a rejected solve also keeps the column of the last converged one for escape, and the helpfile column `esc_profile_source` records which column each escape step read (1 the latest solve, 2 an earlier converged one, 3 an isothermal column at the equilibrium temperature, used with the dummy atmosphere, under AGNI's transparent mode, and before the first converged solve). An envelope so weakly bound that the isothermal column holds fewer than three bound levels (a surface Jeans parameter near 2.5 or below) gets a short isothermal column out to twice the surface radius, on which the dispatcher reads boil-off. The dispatcher skips a step when `F_xuv`, `F_ins` or `F_int` is not finite, or when it has no column. It has no column when no converged column is stored and PROTEUS cannot build the isothermal one, because the surface pressure is not finite or is at or below `atmos_clim.p_top`, or because the atmosphere holds no gas. A skipped step writes -1 to `esc_kn_sonic`, `esc_lambda`, `esc_T_exo`, `esc_T_esc_neutral`, `esc_T_esc_plasma`, `esc_f_ion_exo`, `esc_efficiency`, and `esc_T_wind`, and 0 to the regime, branch, column-source, base-clamp, flag, and energy-ratio columns. A step on which PROTEUS does not call escape, at the start of a run or on a desiccated planet, sets the escape rates, `esc_energy_ratio`, `esc_clamp_frac` and `esc_step_kg` to 0 and keeps the other dispatcher columns of the last step with escape. A step on which escape refuses the loss after the dispatcher ran, for example because the gas is below the mass threshold, sets the same columns to 0. The columns that a skipped step writes start a run at the same values, so they keep them under the `el` scheme and every other escape model, and a resumed run whose helpfile predates these columns reads the same values.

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
on them, and the deadlock detector above needs to see them stop moving. They have
their own rule (next section).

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

What does the run do when the atmosphere returns fluxes that are not usable, or when its
solver does not converge? The row then takes the fluxes of the last converged solve, and the
run stops at the third unusable column since that solve. Here a converged solve is one whose
column is also usable.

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
- a layer from [convection](surface_layer.md) can have another thickness $d$ than in the
  recorded solve, so PROTEUS multiplies this difference by $d$ over the thickness in that solve.
  The conductivity is constant in a run, so the layer conducts the same flux as in that solve;
- the row has `atm_converged` = -1, so the levels are held too (see
  [Levels from a rejected atmosphere solve](#levels-from-a-rejected-atmosphere-solve));
- the run stops with [status 22](../Reference/output.md#status-codes) at the third
  unusable column since the last converged solve (`ATMOS_NONPHYSICAL_MAX` in
  `atmos_clim/wrapper.py`), and at once when no converged solve exists.

### What a rejected row takes

A solve that ends at the iteration limit can miss the net flux at the top by a factor of
2 and more, also when its column passes the check above. The interior would then lose heat at a
wrong rate for a whole step. So a rejected column takes the fluxes of the last converged
solve too, with the surface by the rule above, for the first 3 solves in a row without
convergence (`ATMOS_REJECTED_CARRY_MAX`; a solve with an unusable column counts too). After
that, the state can have moved too far from the last converged one. The limit is 30 solves
[while the planet hardly moves](#a-long-gap-on-a-planet-that-hardly-moves). A rejected column
keeps its own fluxes and surface after this limit, and in 6 more cases:

- **before the first converged solve** of a run;
- **after a giant impact**, until a solve converges again, because the stored fluxes belong to
  the colder planet before the impact;
- **under a live lid, and when the last converged solve had one that is gone**. In 1 step, a
  lid can change the heat that reaches the surface by orders of magnitude, and the last
  converged flux is then far from what the new surface passes;
- **when a saturation skin forms, vanishes or changes thickness or conductivity**.
  The temperature difference across the skin depends on both thickness and conductivity.
  The same heat flux then requires a different temperature difference between the
  magma and the surface. This restriction applies only to `surface_d = "saturation"`;
- **when the scaling of the star has changed** (`star.bol_scale`), because the stored fluxes
  belong to another starlight;
- **when the heat loss follows the surface and the magma is too far from the temperature of the
  stored solve**: by 10 % of this temperature, or by less where the loss falls fast as the magma
  cools. The interior would refuse the stored heat loss there (see
  [When is the line too far from its temperature?](surface_heat_loss.md#when-is-the-line-too-far-from-its-temperature)).

A rejected row does not count towards the stop with status 22 at the third unusable column.

Four helpfile columns record the outcome, so a carried row is identifiable from the
output alone: `atm_converged`, `atm_levels_stale`, `atm_nonphysical_iters` and
`atm_fluxes_carried` (see [Output format](../Reference/output.md#planet-energy-fluxes)).
A resume reads back the 2 counts, so each job of a chain keeps them.

### A long gap on a planet that hardly moves

On a planet that cools slowly, AGNI can reject many solves in a row while
$T_\mathrm{magma}$ falls by only 0.02 K per step. The flux at the top depends on
$T_\mathrm{magma}$, so the last converged flux is then still close, and the flux of a rejected
solve can be far off. From the fourth rejected solve in a row to the 30th
(`ATMOS_REJECTED_NEAR_MAX`), a row takes the stored fluxes when 2 conditions hold:

- the $T_\mathrm{magma}$ from which AGNI starts the solve is at most 1 K
  (`ATMOS_REJECTED_NEAR_DT`) from the value in the row of the last converged solve, and so is
  $T_\mathrm{surf}$. $T_\mathrm{surf}$ counts because the `boundary` interior advances it
  independently, so it can change while the magma temperature stays constant. Under a layer from
  convection only $T_\mathrm{magma}$ counts: $T_\mathrm{surf}$ also moves with the thickness of
  the layer, and the `boundary` interior allows no layer;
- all rows since that solve took the stored fluxes too. Once a row has kept its own flux, this
  flux has changed the mantle, and a $T_\mathrm{magma}$ that comes back does not undo that.

The run log has 1 warning at the start of a gap, with both fluxes, and 1 at its end. Each unusable
column adds its own warning. The limits of 1 K and 30 solves are choices; the
[validation page](../Validation/atmos_clim/wrapper.md#a-long-gap-on-a-slowly-cooling-planet-keeps-the-last-converged-flux)
shows how much the flux changes within them. The carried flux does not make AGNI converge: if no
solve converges in 30 rows, the next row keeps its own flux. A row with an unusable column is the
exception: it takes the stored fluxes at any length of the gap, until the third such column stops
the run.

### Stop on a wrong heat loss

A rejected solve that keeps its own flux can be wrong by much more than the heat loss itself. Close to
a hot star the planet absorbs and emits, for example, 300,000 W m$^{-2}$ and loses 200 W m$^{-2}$ to
space. An error of 0.1 % in the emission then turns the cooling into heating, and the next interior
step melts the mantle again. An error with the same sign cools the mantle too fast.

So the run stops with [status 32](../Reference/output.md#status-codes) when a rejected solve keeps its
own flux and one of these conditions holds:

- its `F_atm` has the other sign than that of the last converged solve;
- its `F_atm` differs from that of the last converged solve by more than a limit. The limit is the size
  of the last converged `F_atm`, and at least 5 W m$^{-2}$ (`ATMOS_REJECTED_CHANGE_MIN`).

So after a heat loss of 200 W m$^{-2}$ a rejected solve can give 0 to 400 W m$^{-2}$, and after
1 W m$^{-2}$ it can give 0 to 6 W m$^{-2}$. In a stored run, for example, the last converged heat loss
was 170 W m$^{-2}$ and a rejected solve gave 1488 W m$^{-2}$: the run stops there. In another,
114 W m$^{-2}$ came after 271 W m$^{-2}$, and that row stays in the table. The factor and the
5 W m$^{-2}$ are choices. The latter is 10 times the default `atmos_clim.agni.solution_atol`.

The heat loss can also change for a real reason:

- With `surface_flux_law = "follow"`, the slope of the last converged heat loss times the change of
  $T_\mathrm{magma}$ since then moves 1 of the 2 limits: the upper one for a hotter magma, the lower one
  for a colder magma.
- Under a live lid, and when a lid comes or goes, only the sign counts.
- The rule does not apply before the first converged solve of a run, of a planet after a giant
  impact, or of another scaling of the star (`star.bol_scale`).

A converged solve can change the flux by any amount. A heat loss that really more than doubles while
AGNI rejects all solves can stop the run, for example when a saturation skin gets much thinner.
With `planet.prevent_warming = true` a heating flux is stored as 10$^{-8}$ W m$^{-2}$, so a rejected
solve that heats the planet does not stop the run: the planet loses no heat in that row.

The message in the run log names the melt fraction, the surface pressure, $T_\mathrm{magma}$ and
the one of the last converged solve. The rejected row is not in the table. A resumed run starts from
the last row that has its snapshots, and it can meet the same rejected solve again. So look for the
cause first, for example in the number of steps that `atmos_clim.agni.max_steps` allows.

A rejected flux that meets neither condition stays in the table. The stop compares it with an older
solve and does not check its energy balance, so it can still be wrong. Check the rows with
`atm_converged` = -1 and `atm_fluxes_carried` = 0 before you use them.

### Time step on a carried row

After the static and initial steps, the adaptive time step does not grow on a row that takes the
fluxes of the last converged solve (`atm_fluxes_carried` = 1). Where the controller would grow it,
the next step keeps the size of the previous step, or the time-step floor if that is larger. The
floor is `params.dt.minimum` plus `params.dt.minimum_rel` times the model time. After a giant
impact, this time counts from the impact. The step can still shrink.

A small step before a gap need not make the gap short in model time, because the floor can
enlarge the next step. With the default values, a step of 100 yr at a model time of 1 Gyr is
followed by one of about 10,000 yr. Each rejected solve costs all attempts of AGNI.

### Energy-balance stop on a rejected row

A rejected solve can return a flux close to zero by chance. PROTEUS skips both
energy tests on every row with `atm_converged = -1`, whether the flux comes from
that solve or from an earlier one. Neither global balance nor the end of cooling
can give status 14 on that row. The escape test still uses the surface pressure
from outgassing, and the solidification test still uses the interior melt fraction.

### Limits

- For an unusable column, the record of the last converged solve has no age limit. After a
  long run of rejected solves with their own fluxes, it takes the fluxes of a converged solve
  from many rows back, although the planet has changed since then.
- Nothing clears the record at a giant impact. The first unusable column after an impact
  can take the fluxes of a solve from before it.
- Where the solve missed only the convergence limit, its own flux can be closer than the
  carried one. In 90 rejected solves of stored runs, this held for 34 of the 79 carried
  rows. The largest error was 12 % for a carried flux and 590 % for an own flux.
- The carried fluxes belong to the starlight of the recorded solve. The slow change of the
  star since then is not in them, so $F_\mathrm{atm}$ can miss the difference in absorbed
  light, 7 % of $F_\mathrm{atm}$ in one stored row.
- The carried surface keeps the skin balance
  $F_\mathrm{atm} = (k/d)(T_\mathrm{melt} - T_\mathrm{surf})$ with the carried flux only
  while the skin thickness $d$ and the conductivity $k$ stay those of the recorded solve
  and no lid acts, so that $T_\mathrm{melt} = T_\mathrm{magma}$.
  With saturation the skin can change both. An unusable column still takes the recorded
  flux if the skin changes or a lid acts. The surface temperature can then disagree with
  that balance. With convection, only the thickness changes in a run, and the surface
  follows it. After a resume with another `surface_d` or `surface_k`, the balance can fail
  until a solve converges, because the recorded difference belongs to the old skin.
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
With `interior_energetics.surface_flux_law = "follow"`, the mean loss of the step, `F_int`, takes the place of `F_atm` in both. Equilibrium then also requires `F_atm` to match the sources within the larger of this tolerance and `F_atm_slope` times 1 K, and the heat from the core to be within the tolerance ([why](surface_heat_loss.md#which-parts-of-the-time-step-change)), and a row with `interior_converged = -1` does not count.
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
In the standard Aragog solver this mass stays the same until the structure changes, so the [radiogenic power](../Validation/interior_energetics/aragog.md#the-radiogenic-power-is-that-of-the-silicate-earth) falls as the isotopes decay.

For Aragog, PROTEUS compares the heat from changes in specific entropy with the accumulated boundary and source energies.
These include the step integrals of radiogenic and tidal power, `step_dE_Q_radio_J` and `step_dE_Q_tidal_J`, in J.
Multiplication of the final power by the duration of a step misses any change in power within the step.
The helpfile gives the difference in joules (`E_residual_cons_J`) and as a fraction of the accumulated heat (`E_residual_cons_frac`).

For a finer per-component flux decomposition in the Aragog NetCDF output,
set `interior_energetics.write_flux_diagnostics = true` (disabled by default).
