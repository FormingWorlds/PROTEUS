# Lid coupling details

The sub-grid lid is a thin solid crust on the magma ocean that the interior mesh cannot resolve. It changes how much heat the interior loses to the atmosphere. This page lists the code paths, the guard codes, the resume fields, the checks during a run and the run numbers of this coupling. Use it when a run with a lid stops, warns or resumes in an unexpected way. The physics is explained on [Sub-grid lid and the surface skin](../Explanations/lid_coupling.md); read that page first.

Symbols used here:

- $w$: the lid weight, from 0 to 1;
- $T_\mathrm{surf}$: the surface temperature of the last atmosphere call, also called the ground temperature, in K; $T_b$: the lid base, in K;
- $T_m=\max(T_\mathrm{node},T_b)$: the melt temperature under the open part, in K, with $T_\mathrm{node}$ the temperature at the top basic node of the mesh;
- $G_\mathrm{skin} = k/d$: the skin conductance, and $G_\mathrm{lid}' = \min(G_\mathrm{lid}, G_\mathrm{skin})$: the capped lid conductance, both in W m$^{-2}$ K$^{-1}$;
- $C$: the cap, in W m$^{-2}$; $F'$: the slope of `F_atm` with the surface temperature, in W m$^{-2}$ K$^{-1}$.

## Code that keeps Rule 1

At $w=0$, `lid_boundary` leaves the skin and `T_magma` unchanged for the atmosphere call. `lid_open_flux` gives `lid_F_open = F_atm`. Both functions are in `atmos_clim/common.py`.

The shared surface requires an Aragog build with `aragog.lid_balance`. In flux mode, `AragogRunner.update_solver` in `interior_energetics/aragog.py` passes four fields when the sub-grid lid and mush base are active and `T_surf` is finite and positive. At $w=0$ it sets `open_lid_flux` and `open_lid_conductance` to zero. It still passes `open_surface_slope` and `open_skin_conductance`.

For a positive step in flux mode, `_surface_flux_of_step` takes the [mean loss](../Explanations/lid_coupling.md#rule-2-the-lid-ledger) if any of these values is positive.

- `lid_delta` at the end of the step
- `lid_weight_max` over the accepted states
- `lid_weight` on the initial row
- `lid_weight` at the end of the step

The mean uses the outer radius `out.r_basic[-1]` in m and the interval from `Time` to `t_end` in years, converted to seconds. A held flux without a lid or a state without a step takes the initial `F_atm`. In grey-body mode `F_int` comes from the outer flux node.

For a lid step in flux mode, `lid_F_diff` is `F_int` minus `F_atm` at the **start** of the step in W m$^{-2}$, even at zero cover. Otherwise it is 0. The output row gives `F_atm` at the **end** of the step. The atmosphere residual `lid_F_resid` measures the difference between the atmosphere flux and the skin balance of that call.

## Code that keeps Rule 3

[Rule 3](../Explanations/lid_coupling.md#rule-3-one-surface-temperature) uses a common temperature for the lid and the melt. The cap $C$ describes the lid contribution per lid area at the reference temperature.

- In the atmosphere call, `lid_boundary` caps $G_\mathrm{lid}$ at $G_\mathrm{skin}$, so a lid never conducts more than the open surface. The open part reads its melt at $T_m \ge T_b$, so with $T_\mathrm{surf} \le T_m$ the lid part never loses more than the open part would at the same surface temperature.
- `update_solver` passes the four [boundary fields](../Explanations/lid_coupling.md#what-the-interior-takes) and the reference temperature `T_surf`. Aragog solves the [common surface balance](../Explanations/lid_coupling.md#the-open-part-within-a-step). Only the conductance limit applies directly to the lid in this balance.
- `_set_lid_surface` also sets `lid_surface_flux_cap` from `lid_flux_cap` and uses the same $F'$ after the [slope guard](#slope-guard-codes). There is no cap at zero cover, without positive lid conductance or at a surface temperature at or above $T_b$. Without a cap, `_correct_lid_cap` skips the repeat.
- With a cap, the dummy atmosphere without `fixed_flux` can repeat the step once if the final surface is warmer than the reference. It evaluates a secant between those temperatures. A non-positive or non-finite secant keeps the first result. A positive secant is subject to the grey limit. A repeat requires a surface rise of at least 1 K (`LID_SLOPE_DT_MIN`) and a change in slope larger than $10^{-3}$ times the larger slope. The first step after a restart has no repeat. AGNI uses the [column derivative](#the-slope-with-agni) without this repeat.

**Prescribed surface temperature.** Aragog can also calculate the lid flux at a prescribed temperature when the four boundary fields are unset. Only this calculation applies $C$ as a separate limit on the flux. The held profile can have a different shape from the profile that gave $C$. Its surface flux $k f_s'(0)(T_b-T_\mathrm{surf})/\delta$ can reach the limit as the lid thins or the shape parameter $s$ increases.

## Slope guard codes

The lid and the exposed melt use the same derivative $F'$ of the net atmosphere flux with respect to surface temperature. The units are W m$^{-2}$ K$^{-1}$. The row where a step ends records the code in `lid_slope_guard`. The initial row has code 0.

| Code | Condition | Slope |
|---|---|---|
| 0 | At or below the limit, the model is off, or the lid passes to the mesh | Unchanged where the lid remains, otherwise recorded as zero |
| 1 | Non-positive response | Zero |
| 2 | Above the grey limit | Grey limit |
| 6 | No usable derivative or secant | Zero with a warning |

`lid_slope_source` records where the slope comes from, and `lid_slope_applied` its value after the guard. If the lid passes to the mesh during a step, all three slope fields are zero at the end of that step, even if the step used a slope.

| Source | Slope from | Used when |
|---|---|---|
| 0 | None | No lid step in flux mode, handover to the mesh, a skipped interior step, or a re-melt by a giant impact |
| 1 | The [AGNI column](#the-slope-with-agni) of the row | Its derivative is usable |
| 2 | The secant of the last two rows (`lid_flux_secant`), or of one step with the dummy atmosphere | The dummy atmosphere, not in the first step after a restart |
| 3 | None: the flux is held | Neither of the other sources is usable |
| 4 | The last AGNI column with a usable derivative | The row has no derivative. That column and every row since then converged, and its surface temperature is at most half of the range below away |

A secant must be finite and positive, and the absolute change in `T_surf` must reach 1 K (`LID_SLOPE_DT_MIN`). The log warns once per row for sources 3 and 4. A derivative that exists but is not usable, for example a negative one, always holds the flux.

**Temperature range.** Aragog ends the step where the surface temperature is 1.25 % below or 0.6 % above that of the atmosphere solve (`LID_SURFACE_RANGE` in `atmos_clim/common.py`, passed as the Aragog setting `open_surface_range`). With source 4 the limits are those of the column that gave the slope. In 2 columns with 60 % steam at 971 bar and a surface at 1552 K, the line stays within 0.05 W m$^{-2}$ or 5 % of the AGNI flux in this range, whichever is larger. It leaves that limit at 2.5 % below and at 1.25 % above.

**Progress in time.** PROTEUS keeps the last 200 steps and checks progress in time in 2 ways.

- The short check excludes steps that start outside the range or end at its limits. For the last 20 other steps in the history, it divides the total time advanced by the total time requested.
- The long check includes all 200 steps. It divides the time advanced by the time requested for each step, then takes the mean of those 200 fractions.

Either check stops the run if its window is full and its result is below 1 %. If most steps in that window started outside the range or ended at a limit, the error gives the lowest and highest atmosphere surface temperatures for those steps.

**A step that starts outside the range.** The lid surface at the start of a step can lie outside the range, for example after a jump of the lid. Aragog then refuses the call with `LidRangeError`. PROTEUS runs one step without the range, for the shorter of the requested interval and $d =$ `params.dt.minimum` + `params.dt.minimum_rel` × `Time`. The next atmosphere call finds a new surface temperature for the new lid. It does not change the heat lost during the step.

The column `lid_range_heat` gives the heat lost in this step minus the loss at the initial `F_atm`, in J (`lid_F_diff` times area and duration). With a held flux (source 3) the difference is zero to rounding even if the atmosphere flux changes, so this column cannot measure the error of the tangent. A step that ends on a giant impact can be longer than its solve by up to 10⁻¹² of the age. The column includes the heat lost over that extra time.

Let $\Delta F$ be the mean flux error of the tangent over the solve and $\bar F > 0$ the mean outward flux over the age $t > 0$. At fixed area the fractional error in heat loss due to this solve is at most $|\Delta F|d/(\bar F t)$, or $d/t$ for an error as large as $\bar F$. Far from the initial temperature the error can exceed even the flux of the step.

A second start outside the range in a row counts as a failed interior call. The third failed call in a row stops the run. This count starts again after a restart. Only on normal exit does the log report a nonzero sum of the absolute values of `lid_range_heat`, also as a percentage of the net heat lost. The percentage is NaN without a known net loss.

**Check of the prediction.** After the next converged atmosphere solve, `lid_F_error` holds the predicted flux `lid_F_predicted` minus the new flux, both in W m$^{-2}$, and `lid_F_compared` is 1. The log warns above 0.05 W m$^{-2}$ and 5 % of the new flux, whichever is larger. The error also contains the change of the gas and the starlight between the two solves.

For a column derivative the grey limit is $4\sigma T_\mathrm{surf}^3$, with $\sigma$ the Stefan-Boltzmann constant. For a secant the limit is $\sigma (T_1^4-T_\mathrm{surf}^4)/(T_1-T_\mathrm{surf})$ over the same interval. Here $T_1$ is the other surface temperature in K. The dummy atmosphere can also supply a secant during one step. A repeat with this secant records its own code.

## The open-part diagnostic

After the atmosphere step, `run_atmosphere` writes `lid_F_open`, the start value of the open part per open area at the weight of the row:

$$F_\mathrm{open,0} = \frac{F_\mathrm{atm} - w\,L}{1 - w}, \qquad L = G_\mathrm{lid}'\,(T_b - T_\mathrm{surf}),$$

and `F_atm` where no lid acts. $L$ is the flux of the lid part in the call, with its sign: it is inward for a surface above $T_b$. Aragog does not read this column; it takes the open part per total area ([What the interior takes](../Explanations/lid_coupling.md#what-the-interior-takes)).

**The residual of the atmosphere solve.** With $S = G_\mathrm{skin}(T_m - T_\mathrm{surf})$ the skin flux of the open part and $B$ the skin balance of the call, $F_\mathrm{open,0} = S + (F_\mathrm{atm} - B)/(1 - w)$. Where the atmosphere closes the balance of its call, the start value is the skin flux. The column `lid_F_resid` records the residual $F_\mathrm{atm} - B$ per total area on every row with a live lid, and 0 on the others; it does not grow near $w = 1$. In coupled 1 Earth-mass runs with AGNI it was at most 0.01 W m$^{-2}$ on the live-lid rows.

Limits of these columns:

- A call whose residual has a size above 1 W m$^{-2}$, or is not finite, logs a warning with the value and the model time; the run goes on. The bound is absolute: a bound relative to `F_atm` would warn on every step where `F_atm` crosses 0.
- Where $1 - w$ is $10^{-9}$ or less, $F_\mathrm{open,0}$ is `F_atm`. $F_\mathrm{open,0}$ tends to `F_atm` as $w$ goes to 0.
- For a lid of positive thickness, even at zero cover, a nonfinite `F_atm` stops the run with status 22. Under a live lid this also applies to $T_\mathrm{surf}$. So does a lid weight that is not finite, a lid conductance that is not finite under a weight above 0, or a node or lid base temperature that is not finite. The check of the lid columns runs before the atmosphere call.

## Resume of a run with the lid

### What a snapshot stores

Each interior snapshot (`data/<time>_int.nc`) of a run with the lid stores:

| Snapshot field | Unit | Content |
|---|---|---|
| `lid_delta_state` | m | lid thickness $\delta$, 0 for a state without a lid |
| `lid_E_state` | J m$^{-2}$ | lid energy $E_\mathrm{lid}$ |
| `lid_handover_time_state` | yr | time at which the lid was handed over to the mesh, only in a state that lost its lid that way |

A run with the lid off writes none of them. A non-finite value is not written, with a warning.

### Checks before the restore

On `proteus start -r -c <config.toml>`, PROTEUS checks the Aragog snapshot before it restores the lid.

- If a structure update was pending when the run stopped, PROTEUS repeats it on resume with `core_bc = "energy_balance"` and no giant impact since the snapshot. Missing entropy or an entropy profile of the wrong length then stops the resume.
- For a stored entropy profile, the mesh check uses the snapshot node radii `radius_b` when present. If the mesh fails this check, the resume stops.
- Without this repeat, if the mesh passes but the entropy profile has the wrong length, PROTEUS logs an error and uses the initial entropy profile without the saved lid.

### Restore of the lid

When the saved entropy profile passes the [checks above](#checks-before-the-restore), PROTEUS restores the lid before it sets the entropy (`restore_lid_start`, then `set_initial_entropy`, in `interior_energetics/aragog.py`). A new solver without a set lid would otherwise start the phantom lid, which refuses a top cell less than 1 J/kg/K above its solidus. The restore of the lid has these cases:

- A solver without the lid takes nothing.
- If the lid thickness or the lid energy is absent or not finite, PROTEUS logs a warning that names the status of both. The lid then restarts as the phantom lid of Aragog at `lid_delta_lo`; by the Aragog default that is half of `lid_delta_on`, 0.01 m for the default skin.
- Otherwise PROTEUS calls the Aragog `set_initial_lid` with the thickness, energy and hand-over time of the snapshot, and with the cover and the remnant heat of the last row. If Aragog refuses the stored lid, the resume stops with an error that names the snapshot time.
- A stored thickness and energy of 0 is a state whose lid was handed over to the mesh. The run goes on without a lid and gives 1 warning. Its surface heat flow can be several times too low until the crust is thicker than the top cell.

A helpfile written without the lid columns resumes with them read as zero, which means no lid.

### Checks of a new lid

A resume starts a new lid if the snapshot has no usable lid thickness and energy. With `interior_energetics.aragog.lid_mush_base = true`, Aragog first refuses a top cell less than 1 J/kg/K above its solidus, with an error that gives the entropy of the cell and the lowest value for a new lid. PROTEUS then repeats a pending structure update. Before the first integration, Aragog makes 3 checks of the new lid, in this order:

1. **Cover.** The lid must have a stable cover fraction, with a margin above 0. The start of each Aragog call makes the same test.
2. **Heat.** The temperature profile must hold the heat of the lid, with the heat balance and the tolerance of an accepted step.
3. **Surface.** The lid surface temperature that balances the heat loss to the atmosphere must be above 0 K. A profile can hold the heat of the lid and still fail this check.

If one of these 3 checks fails, the run stops. Start again from an earlier row. The error gives the time, the top cell temperature, the solidus and the lid surface temperature. When available, it also gives the last ground temperature (`T_surf`). If the cover is not stable, the error gives the margin. If the heat does not fit, it gives the missing heat and its limit. A new lid can still start when the ground temperature is below the solidus.

## Settings the lid refuses

PROTEUS refuses these settings at load. [Checks during a run](#checks-during-a-run) lists what can stop a run later.

- **Interior settings.** `interior_energetics.aragog.lid_mush_base = true` is refused at load without `interior_energetics.module = "aragog"`, without `interior_energetics.aragog.rheology.enabled = true`, with an `interior_energetics.surface_bc_mode` other than `"flux"`, with `interior_energetics.aragog.core_bc = "gradient"` or `"bower2018"`, with `interior_energetics.param_utbl = true`, with an `interior_energetics.kappah_floor` that is not above 0 (0 is allowed with the supply law), and with `interior_energetics.const_properties = true`.
- **Supply law of the base.** `interior_energetics.aragog.lid_base_supply = true` is refused at load without `lid_mush_base = true`, without `interior_energetics.trans_grav_sep = true`, with `separation_viscosity = "mixture"` (the PROTEUS default; its drag needs the solid viscosity after yielding at the lid base, which the lid does not define) and with an infinite `interior_energetics.kappah_floor`. `lid_crystal_retention` must be a number from 0 to 1, also with the law off. An installed Aragog without the law stops the run at setup with status 20. [The heat into the lid base](../Explanations/lid_coupling.md#the-heat-into-the-lid-base) says what the two settings do. With the law on, a new run starts with `F_atm` = 0 and does not use `interior_energetics.flux_guess`. The automatic guess is larger than the heat that the law brings to the base, and would cover hot melt with a lid before the first atmosphere call. The other initial calls keep this 0, so the melt stays bare until the first step in time.
- **JANUS.** JANUS does not read the lid. With `interior_energetics.module = "aragog"` and `interior_energetics.aragog.lid_mush_base = true`, a config with `atmos_clim.module = "janus"` is refused at load, and so is any `atmos_clim.surf_state` other than `"skin"`. The dummy with `atmos_clim.dummy.fixed_flux > 0` is refused too: it returns its flux without the skin, so the lid does not reach the atmosphere.
- **prevent_warming.** `planet.prevent_warming = true` is refused with the lid at load: it raises `F_atm` to at least $10^{-8}$ W m$^{-2}$ and keeps `T_magma` from rising, so the two parts of the surface would lose a flux that the atmosphere did not solve.
- **Saturation skin.** With `atmos_clim.surface_d = "saturation"` the skin is the stack of condensate layers, and it has no thickness while no layer has formed; a condensate layer over the lid is not modelled. A config with the lid and a saturation skin is refused at load.

## Settings that the lid accepts

The lid checks accept each of these settings when PROTEUS reads a configuration with `lid_mush_base = true`.

- `interior_energetics.trans_conduction = false` switches off conduction in the mantle cells, including the solid crust below the lid. It also removes conduction along the solidus from the supply law. The lid itself still conducts heat.
- `interior_energetics.eddy_diffusivity_thermal = 0` sets the thermal eddy diffusivity in the mesh to zero before `kappah_floor` applies.
- A negative `interior_energetics.eddy_diffusivity_thermal` sets the diffusivity to its absolute value in m$^2$ s$^{-1}$ before `kappah_floor` applies. For zero and negative settings the floor depends on the melt fraction. It can raise the diffusivity where entropy decreases outwards ($dS/dr < 0$).
- `outgas.trap_mode = "layers"` is allowed with the lid only if the gas seal is off (`outgas.lid_seal.enabled = false`).
- `outgas.vapourise = true` is allowed with the lid only if `outgas.lid_seal.enabled = false`.
- With `lid_base_supply = false`, `lid_crystal_retention` must still lie in the closed interval [0, 1] but has no effect on lid growth.

## Checks during a run

A run with a lid can also stop, or warn, after it has started. The status file gives one of these codes:

| Stop | Status |
|---|---|
| [Clipped magma temperature](#clipped-magma-temperature), [cold remnant](#cold-remnant-below-open-melt), [lost lid](#lost-lid), [partly open cold lid](#partly-open-cold-lid) | 21 |
| [Zero skin](#zero-skin-with-the-lid), [a new lid on resume that fails a check](#checks-of-a-new-lid) | 20, or 21 in an interior step with `interior_energetics.aragog.core_bc = "core_module"` |
| [Another lid without a heat profile](#other-lids-without-a-heat-profile), at the third failed step in a row | 20 |
| [Lid columns that are not finite](#the-open-part-diagnostic) | 22 |
| [A lid without a surface](#structure-update-under-a-lid) after a structure update | 20 |

Some failed Aragog calls stop the run at once, as the sections below say. After any other failed call the run keeps the interior of the last solved step, and the third failure in a row stops it. [Steps with a failed solve](../Explanations/coupling_loop.md#steps-with-a-failed-solve) explains these steps and the status of a run that ends on one.

### Clipped magma temperature

PROTEUS limits how far `T_magma` can rise in 1 step (the [clip on warming](../Explanations/coupling_loop.md#how-the-drain-cap-interacts-with-other-limits)). The largest allowed value is a *reference temperature* plus `tmagma_atol + tmagma_rtol * T_magma` in K, with `T_magma` from the previous row. PROTEUS clips a higher `T_magma` to this value, or stops the run if a lid acts. The atmosphere sets the ground temperature `T_surf` after the interior step.

**Why a reference temperature.** An opening in the lid can expose hotter rock. This can raise `T_magma` even if the rock cools. So the reference uses the temperatures of the previous row with the cover of the new step. A lid that closes cannot lower it. The limit therefore bounds the rise of the reported temperature, not the change in each part of the surface.

**How the reference is set.** It starts at the previous `T_magma`. If the previous cover (`lid_weight`) was positive, PROTEUS also computes the temperature that the new cover would expose. It uses the previous temperatures of the lid base (`lid_T_base`) and of the top node (`lid_T_node`), both in K.

- For a new cover `w` above zero it is `w * lid_T_base + (1 - w) * max(lid_T_node, lid_T_base)`.
- At zero new cover it is `lid_T_node`. A warmer lid base is already part of the previous `T_magma`.

The reference is the higher of the previous `T_magma` and the exposed temperature. It stays at the previous `T_magma` if a required temperature is missing, not finite or at most 0 K, and if a cover fraction is missing or outside the range from 0 to 1.

**When the limit is off.** The limit does not apply at time zero or at a reset after an impact. For Aragog, it also does not apply when the [drain cap](../Explanations/coupling_loop.md#how-the-drain-cap-interacts-with-other-limits) covers the step.

**What a clip does.** A clip under a lid would break the energy balance because the atmosphere uses the lid base and top node temperatures. The run stops with status 21 and reports the unclipped temperature if any of these lid weights is positive.

- `lid_weight` at the start of the step
- `lid_weight` at the end of the step
- `lid_weight_max` over the accepted solver states in the step

Without a lid the run continues with the clipped value. The column `T_magma_clipped` is 1 on each clipped row and 0 otherwise.

### Zero skin with the lid

A run with the lid model on stops with an error where the skin has no thickness or no conductivity, also over bare melt, because the open part then has no conductance. One example is a resume from a helpfile without `boundary_layer_conductivity`.

### Cold remnant below open melt

A lid that opens can leave a cold remnant below the open melt. No heat profile of Aragog describes this remnant, so its surface flux is not known.

- `lid_remnant_time`: the time of these states in the step, in years.
- `lid_remnant_heat`: the largest heat outside the profile so far of the remnant at the end of the step, in J m$^{-2}$; 0 without a remnant there.
- `lid_lost_heat`: the heat that the remnants gain in the step above their largest heat before, in J m$^{-2}$.

PROTEUS multiplies `lid_lost_heat` of each step by the surface area that the step ran on and adds the steps. The run stops with an error when this sum exceeds 0.1 % of the net heat that the planet lost through its surface. A remnant that lives over several steps adds only what it gains, so the sum does not depend on the length of the steps. A resumed run goes on from `lid_remnant_heat` of its last row.

Every step compares the sum of all rows. The run can therefore stop in a step without a remnant, when the planet gains heat and its net loss falls. A planet that gained heat over the run counts as having lost none, and any remnant then stops the run. A remnant also stops the run where its heat, its area or the heat loss of a step is not a finite number. No setting changes the limit.

### Lost lid

A lid is lost when it becomes such a remnant, whatever its cover was before. At every accepted state of the solver Aragog compares the heat of the remnant with the heat capacity of the top cell, which falls as the cell freezes. If the heat can change the temperature of that cell by more than 5 K, the run stops at once with an error, and the last saved row still has the lid. A resume starts from the last row, or from an earlier one if the last row has no snapshots. No setting changes the limit. Below the limit the run goes on: `lid_lost` counts these lids in the step where they are lost, and the log names the age and the cover before each loss. See [the Aragog page on the lid](https://proteus-framework.org/aragog/Explanations/surface_lid.html#a-thick-crust-that-is-lost).

### Partly open cold lid

A lid with a cold surface can open while the top cell is close to its solidus, less than 6 J kg$^{-1}$ K$^{-1}$ above it. The lid then opens only in part, and no heat profile of Aragog describes the cold part that is left. The run stops at once, without a second try of the step, and the error gives the heat and the cover of the lid. The last saved row still has the lid as it was before the step. No setting changes this stop. See [the limits of the open part](https://proteus-framework.org/aragog/Explanations/surface_lid.html#limits-of-the-open-part) on the Aragog page.

### Other lids without a heat profile

Any other lid without a heat profile fails only its own step, because the next atmosphere solve can give it a profile. Such a step keeps the interior of the row before, and the third failed step in a row stops the run with status 20. A resume whose new lid fails one of its [checks](#checks-of-a-new-lid) stops at once.

**A new lid under a large heat loss.** A planet with almost no gas can lose too much heat for a new lid to form. The base temperature $T_b$ is the solidus. Suppose the temperature falls by 1 K from the base to the top of the lid profile before closure. For constant heat capacity, the profile can hold the stored heat at closure only if the surface temperature $T_s$ is at most about 50 K below $T_b$. This limit applies to both values of `interior_energetics.aragog.lid_base_supply`. The corresponding loss depends on the cover.

- **Closed lid.** The skin conductance $k/d$ caps the conductance of a thin lid. When the cap applies, the loss at $T_s$ is $(k/d)(T_b-T_s)$. With the default $k/d = 200$ W m$^{-2}$ K$^{-1}$, the limit is about $50\,\mathrm{K}\,(k/d) = 10^4$ W m$^{-2}$. For example, a closed lid at the cap would need a surface 41 K below $T_b$ to lose 8,200 W m$^{-2}$. In the linear atmosphere law, the loss at $T_b$ differs from that at $T_s$ by $F'(T_b-T_s)$, where $F'$ is the slope of the loss with surface temperature. The error message compares the loss at $T_b$ with $50\,\mathrm{K}\,(k/d+F')$. For a held flux ($F'=0$), this limit equals the limit at $T_s$.
- **Open surface.** The skin conducts from the melt at the top basic node of the mesh. If that node is warmer than the solidus by $\Delta T$, the loss through the skin is $(k/d)(T_b-T_s+\Delta T)$. The surface can therefore lose more than $10^4$ W m$^{-2}$ before it falls 50 K below the solidus.

The examples below show how the loss changes as the lid forms in coupled runs of a planet of 0.1 Earth masses. The rows are not stored in the repository.

- With `lid_base_supply = true` the cover jumps from open to closed in these examples. One run starts with an open surface at 8,242 W m$^{-2}$. The interior holds the loss at 8,012 W m$^{-2}$ during the step that closes the lid. At the end of that step the atmosphere gives 6,695 W m$^{-2}$, with the surface 33.5 K below $T_b$. In another run the solver rejects a closed lid at 10,035 W m$^{-2}$ because the surface would be 50.2 K below $T_b$.
- With `lid_base_supply = false` the surface stays open as the top basic node cools towards the solidus. In two runs the node starts 14.5 K above the solidus. In the first, a loss of about 12,700 W m$^{-2}$ puts the open surface 49.0 K below the base. The loss falls as the lid closes. The second run starts at about 13,200 W m$^{-2}$, with the surface 51.5 K colder than the base. This exceeds the limit of about 50 K. The run stops at a cover below $10^{-8}$.

The 50 K come from the temperature profile that the lid has before it closes. They are 50 times the temperature difference from the base to the top of that profile. While the open surface is warmer than the base, this difference goes to 1 K with a time constant of about 300 years. A start lid can have a larger difference, and then a higher limit. With the law off, a positive `interior_energetics.flux_guess` starts a run from a lid with the difference `flux_guess` $\times\, \delta_\mathrm{lo} / k_\mathrm{lid}$ (see [the onset](#the-lid-conductance-at-the-onset)), but at least 1 K. This is 2.5 K for 1000 W m$^{-2}$: a surface 120 K below the base passes and one 126 K below it stops the run. The default `flux_guess = -1` takes $\sigma T^4$ with $T$ = `planet.tsurf_init`, which gives a far larger difference at the start. The limit is also higher where the heat capacity of the material table rises right below the solidus.

The error (`LidFluxError`) names the lid surface temperature, the base temperature and the cover. For a closed lid whose loss at the base temperature is above the limit, it also gives the loss and the limit. A loss that puts the lid surface at or below 0 K gives the error `No physical equilibrium of the lid surface` in place of these values.

### Structure update under a lid

A [structure update](../Explanations/coupling_loop.md) changes the pressure of the top Aragog cell, and with it the solidus at the base of the lid. `lid_struct_dP` gives the relative change of that pressure, and `lid_struct_dF` the relative change of the surface flux at an equal atmosphere. Both are NaN where the old or the new structure has no surface for the lid. If it is the new one, the next Aragog calls fail, and the run stops at the third; the 2 rows between keep the interior of the row before. No limit on the 2 changes stops a run. The log has a warning when one of the 2 changes is above 1 %, or when the surface temperature changes by more than 1 K. Compare these values with the change of `F_int` over the first rows under a closed lid. On a resume, a structure update that is repeated (`core_bc = "energy_balance"`) writes the 2 columns too. A lid that moves from the snapshot of an earlier structure without that repeat leaves them at 0.

## The lid conductance at the onset

The lid enters at the phantom thickness $\delta_\mathrm{lo} = \delta_\mathrm{on}/2$, so its conductance at the onset is $2 k_\mathrm{lid} f'(0) / \delta_\mathrm{on}$. Here $k_\mathrm{lid}$ is the lid conductivity `interior_energetics.solid_cond`, and $f'(0)$ is the slope of the scaled lid temperature profile at the surface. With the default $\delta_\mathrm{on} = k_\mathrm{lid}\,d/k$ this is $2 f'(0)\,G_\mathrm{skin}$. For the profile family of the Aragog lid, $f'(0) = 2\sqrt{s}/(\sqrt{\pi}\,\mathrm{erf}\sqrt{s})$ for a growing lid of shape $s > 0$: 1.03 at $s = 0.1$ and 1.34 at $s = 1$; a thinning lid ($s < 0$) has $f'(0) < 1$.

## Setting the onset thickness

`interior_energetics.aragog.lid_delta_on` \[m\]:

- Default none: PROTEUS takes the skin value $k_\mathrm{lid}\,d/k$.
- A finite number above 0: used as given. PROTEUS logs a warning when it differs from the skin value by more than 10 %, for the defaults outside 0.018 to 0.022 m.
- A bool, a string, NaN, 0 or a negative value is refused at config load.

At setup PROTEUS logs the value it passes, `Aragog sub-grid lid onset thickness lid_delta_on = ... m`. The helpfile column `lid_delta_on` holds the value of the solver, 0 without the lid. Aragog refuses an onset thickness at or above 0.8 of the top-cell width, where the lid stops growing.

## Run numbers

The coupled examples below use planets of 1 Earth mass. The runs with a prescribed lid surface temperature illustrate the effect of that boundary condition. Their fluxes do not predict the loss from the common surface balance. The section on AGNI gives the derivative used in that balance.

### The first lid rows

In two AGNI runs, one at the coupling step that the top-cell drain cap sets ([coupling loop](../Explanations/coupling_loop.md)) and one at half of it, the first lid row had $w = 3.0 \times 10^{-10}$ and $3.6 \times 10^{-10}$, with the held surface 13.7 and 15.3 K below $T_b$. That step therefore started from the full `F_atm`. In its row, `F_int` is the heat lost in the step, divided by the area and the duration. The first rows with $w$ above 0.5 came 284 and 267 yr later, with the surface 77 and 79 K below $T_b$.

The [Validation page](../Validation/atmos_clim/common.md) stores 2 segments of coupled runs through the lid onset, each run with and without the in-step response of the open part. In the step that switches the lid on, the lid weight rose from 0 to 0.97 in the first segment and to 0.70 in the second; in that step the weight of the second segment reached 0.79 at the largest (column `lid_weight_max`). In the next step it fell back to 0 in all 4 runs; in the first segment with the response the AGNI solve of that row did not converge, so PROTEUS kept the atmosphere levels of the last committed row. The lid first acts there through the floor weight $g$: at the start of that step the held surface lay 13.2 and 31.8 K above $T_b$, so $w_\mathrm{s}$ was 0, and at its end the top node lay 5.8 and 10.6 K below $T_b$. In the first segment with the response, the weight rose again 2 rows later, to 0.89, with the top node 5.4 K below $T_b$; in the run of that segment without the response it stayed 0 on that row.

### Several balances at the onset

**Common surface.** Aragog uses the initial cover to select a stable branch of the balance. A fold is the point where this branch ends. The solver stops when the signed margin of the branch reaches zero and restarts on the other branch at the same entropy and lid thickness.

**Prescribed surface.** In the comparison runs the interior calculates $w$ at the prescribed temperature. The atmosphere then sets the temperature for the next row at that $w$. This map between rows can have two stable fixed points, a nearly full lid with a cold surface and a small lid fraction with a hot surface. A third, unstable point separates them.

On the state of the Aragog test `test_rows_follow_the_branch_of_the_previous_row` (in the Aragog repository; grey atmosphere, top cells 67 J kg$^{-1}$ K$^{-1}$ above the solidus) the stable branches have $w$ = 0.967 and 0.100 and the unstable one $w$ = 0.71. Whether a coupled run meets a state with 3 fixed points is not known. In a coupled dummy run through the onset, the row-to-row changes of $w$ and $T_\mathrm{surf}$ kept their sign; in two AGNI runs with the same weight, those of $w$ and `F_atm` did.

### The guard and the corrector in dummy runs

After a kick of $-5$ K on the held surface, the row slope (87.4 W m$^{-2}$ K$^{-1}$) lies within 2.2 % of the exact slope of the dummy flux (85.5), and the re-solve moves the end surface by 0.001 K.

### The lid against its growth stop

The lid stops growing at 0.8 of the top-cell width. The lid stays near 0.18 m in the dummy runs of this page and below 0.06 m in the two AGNI onset runs. In a coupled run on a top cell of 100 m the crust passes the stop ([validation](../Validation/interior_energetics/aragog.md#a-crust-that-grows-past-the-top-cell-in-a-coupled-run)).

### The slope with AGNI

A change in temperature below the skin reaches the radiating surface only in part. Let $G$ denote the effective conductance of the mixed skin in W m$^{-2}$ K$^{-1}$. Let $T_\mathrm{magma,call}$ denote the temperature below that skin in K. At fixed gas composition, only the last energy residual, $F-G(T_\mathrm{magma,call}-T_\mathrm{surf})$, contains $T_\mathrm{magma,call}$. Here $F$ is the net atmosphere flux in W m$^{-2}$. The last unknown is $T_\mathrm{surf}$. For the Jacobian $J$ of these residuals, the last diagonal entry of its inverse gives the surface response

$$
q = \frac{dT_\mathrm{surf}}{dT_\mathrm{magma,call}} = G(J^{-1})_{nn}.
$$

The Jacobian comes from central differences. SOCRATES takes the Planck function from a table in the spectral file and interpolates linearly in temperature between its entries. The entries of AGNI are evenly spaced in $\log T$, 6.8 K apart at 1490 K. The step of the difference is half this distance to each side, so its two ends lie at the same relative place in neighbouring intervals, and the leading interpolation errors cancel. A small error remains, because the width of the intervals and the curvature of the Planck function change with temperature. With a much smaller step near an entry of the table, the slope can be too large by a factor of 2. PROTEUS reads the distance at the surface temperature from the spectral file in use.

We compared this slope with the slope between separate solves for 13 columns of coupled runs, with surfaces from 1455 to 1548 K. In 11 columns it is 0.95 to 1.06 times the reference, inside the limit of 8 %. The other 2, both at 1474.6 K, have no reference: the solves beside them did not reach a residual of $10^{-6}$ W m$^{-2}$.

The row stores $q$ in `lid_surface_share` and $G(1-q)$ in `F_atm_slope`. The lid divides the latter by $q$ to obtain $F'$. It uses the conductance of the atmosphere solve even if the mesh changes before the next interior step. For a transparent column the surface derivative is $4F_\mathrm{olr}/T_\mathrm{surf}$, with $F_\mathrm{olr}$ the outgoing thermal flux in W m$^{-2}$.

- A share above one gives a negative response, which is not usable. The flux is held. A share above one by at most $10^{-9}$ is round-off and counts as one.
- A zero share together with a zero slope in the table means no derivative. An earlier column can then supply it ([source 4](#slope-guard-codes)). After a rejected column the flux is held.
- A share of one is a measured zero slope.

A secant from AGNI needs a second solve at a fixed surface temperature. That solve differs from the flux of the row by up to about $2\times10^{-3}$ at `solution_rtol` 0.01 and $2.5\times10^{-3}$ at 0.15. In one AGNI onset passage at `solution_rtol` 0.01, with steps of 12 to 25 K, a secant from the row flux at the held end and a second solve at the end surface was off by 2.5 to 3.6 %. That is as much as the correction itself (0.3 to 3.4 %).

### Lid onset within a step

Two runs with a prescribed lid surface temperature start from the same state at 50828.99 yr, one at the normal coupling step and one at half that step. Their rows are not stored in the repository.

The band of a coupling step is the range between `F_atm` at its start and at its end. A step lies outside the band where its `F_int` is below the smaller or above the larger of the two. The relative gap is that distance divided by the `F_atm` at the start of the step.

| Start of step (yr) | $w$ at start | `F_atm` start (W m$^{-2}$) | `F_atm` end (W m$^{-2}$) | `F_int` (W m$^{-2}$) | Relative gap |
|---|---|---|---|---|---|
| 50913.4 | 0.349 | 26585 | 23457 | 21608 | 7.0 % |
| 50943.8 | 0.957 | 23457 | 21519 | 18161 | 14.3 % |
| 50976.9 | 0.9980 | 21519 | 19722 | 17255 | 11.5 % |
| 51006.7 | 0.99981 | 19722 | 18101 | 16490 | 8.2 % |
| 51038.4 | 0.99997 | 18101 | 16646 | 15602 | 5.8 % |
| 51071.9 | 0.999995 | 16646 | 15424 | 14745 | 4.1 % |
| 51107.3 | 0.999998 | 15424 | 14557 | 14007 | 3.6 % |

#### Mean flux over the step

The table gives the run at the normal step. The step from 50943.8 yr includes the compression work of a structure update ($-7.74 \times 10^{29}$ J). The other 6 steps lie 3.6 to 11.5 % below the band. The step from 51144.4 yr includes another structure update ($-1.73 \times 10^{29}$ J). That step and the next two lie 6.3, 0.8 and 0.1 % below the band.

For steps that start from 50890 to 51300 yr, multiply the signed distance of `F_int` from the band by the step length and sum. A step above the band counts positive. The integral of `F_atm` uses the trapezoid rule.

| Mean step (yr) | Gap integral (J m$^{-2}$) | Atmosphere integral (J m$^{-2}$) | Absolute ratio | Largest relative gap |
| ---: | ---: | ---: | ---: | ---: |
| 35.6 | $-1.30 \times 10^{13}$ | $2.11 \times 10^{14}$ | 6.2 % | 14.3 % |
| 17.8 | $-6.38 \times 10^{12}$ | $2.15 \times 10^{14}$ | 3.0 % | 11.1 % |

At half the step, 2 steps above the band contribute $+7.5 \times 10^{10}$ J m$^{-2}$. At the normal step none lies above it.

#### Instantaneous flux at the start of the step

These runs prescribe the lid surface separately. Their start gap does not apply to the [common surface balance](../Explanations/lid_coupling.md#the-open-part-within-a-step). At the start of a step in these runs the surface loses $F_\mathrm{top} = F_\mathrm{atm} + w\,(F_{s,0} - L)$ per total area. Here $F_\mathrm{top}$ is the heat flux that Aragog takes out at its top node, and $F_{s,0}$ is the loss of the held lid at the start state. A positive start gap means that the interior loses more than `F_atm` at the start of the step. $F_{s,0}$ differs from $L$ for 4 reasons:

- Aragog holds the lid surface at least 1 K below $T_b$.
- $L$ takes the smaller of $G_\mathrm{lid}$ and $G_\mathrm{skin}$.
- Aragog solves the lid profile again at the held surface.
- Above the cap, the lid surface carries $F_s$ of the held-surface law, $F_s=C+F'(T_s-T_\mathrm{surf})$, where $T_s$ is the lid surface temperature in K.

No helpfile column records this instantaneous gap. The column `lid_F_diff` compares the step mean with the initial `F_atm`. For the AGNI run in the table the start gap is $w(F_{s,0}-L)$ with all three quantities evaluated at the start of the step.

Multiplication by the step length gives the energy per unit area that this gap would imply if it persisted throughout the step. The sum from 50890 to 51300 yr is $+9.63 \times 10^{12}$ J m$^{-2}$, or 4.6 % of the atmosphere integral. The [mean flux](#mean-flux-over-the-step) gives a negative gap over this interval.

Over all 24 steps from 50828.99 to 51700.0 yr the sum from the start values is $+9.66 \times 10^{12}$ J m$^{-2}$. This is 2.0 % of the atmosphere integral of $4.74 \times 10^{14}$ J m$^{-2}$.
