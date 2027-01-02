# Sub-grid lid and the surface skin

How does a thin solid crust on the magma ocean change the heat that the interior loses to the atmosphere?

**Short answer.** The solid crust and the exposed melt share a surface temperature. The lid weight $w$ gives the fraction of the surface that conducts through the crust. The rest conducts through a thin skin over the melt. Even at zero cover, the exposed melt can change temperature during a step and change the heat loss. At fixed temperatures, a lid with lower conductance than the skin reduces the heat loss when the lid base is cooler than the melt and hotter than the surface.

In the [coupling loop](coupling_loop.md), the interior takes the flux `F_atm` and temperature `T_surf` from the last atmosphere call. The atmosphere then solves for a new temperature. The lid requires `interior_energetics.module = "aragog"` and `interior_energetics.surface_bc_mode = "flux"`.

See [Surface lid](https://proteus-framework.org/aragog/Explanations/surface_lid.html) for the lid profile and [Lid coupling details](../Reference/lid_coupling.md) for the code and output. The [lid seal](lid_seal.md) uses the crust thickness to calculate how much gas stays in the melt.

## The skin and the lid

**The skin.** With the default `atmos_clim.surf_state = "skin"`, a thin conductive layer sits between the melt and the surface. It stands for the boundary layer at the top of a molten surface. Its thickness $d$ is `atmos_clim.surface_d` (default 0.01 m) and its conductivity $k$ is `atmos_clim.surface_k` (default 2 W m$^{-1}$ K$^{-1}$); [atmosphere settings](../Reference/config/atmosphere.md) lists both. The skin conductance is

$$G_\mathrm{skin} = \frac{k}{d},$$

200 W m$^{-2}$ K$^{-1}$ for the defaults. The atmosphere module (AGNI or the dummy) finds the surface temperature $T_\mathrm{surf}$ at which the heat conducted through the skin equals the net flux the atmosphere carries away:

$$F_\mathrm{atm}(T_\mathrm{surf}) = G_\mathrm{skin}\,(T_\mathrm{magma} - T_\mathrm{surf}).$$

It returns `F_atm`, in W m$^{-2}$ per total area; in AGNI this is the total flux at the top level. With the lid model off and a held flux, the interior uses this value throughout the next step.

**The lid.** A crust that forms at the surface starts metres thick or less, while the top cell of the interior mesh is kilometres thick. The mesh cannot resolve it, so Aragog carries it as a sub-grid lid: a conductive solid layer of thickness $\delta$ at the top of the mantle, with its base at $T_b$, the lower of the solidus at the pressure of the top-cell centre and the temperature of that cell. Aragog holds $\delta$ and the lid energy per area $E_\mathrm{lid}$ as two extra solver states. A weight $w$ from 0 to 1 says how strongly the lid acts: $w = 0$ leaves all the melt exposed, $w = 1$ is a full lid, and values between blend the lid with the open surface. A lid is live where its weight and its conductance are both above 0. The lid conducts with

$$G_\mathrm{lid} = \frac{k_\mathrm{lid}\, f'(0)}{\delta},$$

the helpfile column `lid_conductance`. Here $k_\mathrm{lid}$ is `interior_energetics.solid_cond` and $f'(0)$ is the slope of the temperature profile of the lid at its surface, 1 for a straight profile and at least 0.1 in this conductance.

Set `interior_energetics.aragog.lid_mush_base = true` to run the lid. PROTEUS then passes `subgrid_lid` and `lid_mush_base` to Aragog. In PROTEUS this option requires the solid rheology, `interior_energetics.aragog.rheology.enabled = true`.

### The heat into the lid base

The heat that reaches the lid base decides how fast the lid grows. `interior_energetics.aragog.lid_base_supply` chooses the law:

- `false` (default): the flux of the diffusivity floor `interior_energetics.kappah_floor` plus a boundary-layer flux.
- `true`: the heat of conduction along the solidus, of convection and of the melt that rises to the base. `lid_crystal_retention` is the fraction of the new crystals that stay on the lid: 1 (default) keeps all of them, 0 lets all of them sink.

The supply law needs `separation_viscosity = "melt"`. PROTEUS has `"mixture"` as its default, so set `"melt"` in the config file.

With the supply law, also set `interior_energetics.kappah_floor = 1e-6`. The default of 10 m$^2$ s$^{-1}$ mixes the mush below the lid and brings too much heat to it. In a comparison for one planet on a mesh of 160 levels, the lid was 12 % thinner with the default than with 1e-6 at 30,000 years after closure (52.8 m against 60.0 m). With the default the lid was 9 % thinner after 100,000 years. It also began to thin 15 % earlier than with 1e-6. The repository does not store the rows of this comparison. PROTEUS logs a warning for a value above 0.1 m$^2$ s$^{-1}$ with this law. Without the supply law keep the default. Where this numerical floor supplies most of the heat, doubling `kappah_floor` roughly halves the steady thickness of a linear lid. This estimate holds at fixed cell state and temperature drop for a lid much thinner than the top cell.

The law itself is in Aragog: [Heat and melt supplied to the crust](https://proteus-framework.org/aragog/Explanations/surface_lid.html#heat-and-melt-supplied-to-the-crust) gives its equations, its limits and its checks. PROTEUS passes the two settings on.

### Heat paths through the surface

[![Schematic of the top of the column with the sub-grid lid: the atmosphere above one surface temperature, a lid part of weight w with a solid lid over melt, an open part of weight 1 - w with a thin skin over melt, and the temperature with depth in both parts](../assets/lid_coupling_schematic.svg#only-light){ width="100%" }](../assets/lid_coupling_schematic.svg)
[![Schematic of the top of the column with the sub-grid lid: the atmosphere above one surface temperature, a lid part of weight w with a solid lid over melt, an open part of weight 1 - w with a thin skin over melt, and the temperature with depth in both parts](../assets/lid_coupling_schematic_dark.svg#only-dark){ width="100%" }](../assets/lid_coupling_schematic_dark.svg)

**How to read the figure.** On the left, the lid covers a fraction $w$ of the surface. The rest conducts heat from the melt through the skin. Both parts meet the atmosphere at one temperature. The figure labels the surface temperature $T_\mathrm{surf}$, the lid base temperature $T_b$ and the temperature at the top node of the mesh $T_\mathrm{node}$. All three are in K.

The atmosphere carries away $F_\mathrm{atm}$. Heat enters the lid from the melt at $F_\mathrm{melt}$ and leaves its surface at $F_\mathrm{surf}$ ([Rule 2](#rule-2-the-lid-ledger)). The [open part](#the-open-part-within-a-step) loses $F_\mathrm{open}$ per open area and $A_\mathrm{open}$ per total area.

On the right, the curves give temperature $T$ against depth $z$. Dotted lines mark the melt in the top cell. The lid profile has shape parameter $s=1$.

The lid enters at 1 cm, half the onset thickness $\delta_\mathrm{on} = 0.02$ m of the default skin ([The onset thickness](#the-onset-thickness)), while the top cell of the mesh is tens of kilometres thick (65.6 km in the PALEOS v2 [lid seal tutorial](../Tutorials/lid_seal.md)). Thicknesses are not to scale.

## Three energy rules

The lid must not create or lose energy at the surface. Three rules state this.

### Rule 1: a molten surface

**Rule.** With the lid model off, a held flux gives $F_\mathrm{int}=F_\mathrm{atm}$ of the last atmosphere call.

**How the code keeps it.** At $w=0$ the atmosphere sees the ordinary skin. Aragog retains a thin layer at its minimum thickness, the phantom lid. It has no covered area. The exposed melt still exchanges heat through the skin, and a lid can form within the step.

Use [Rule 2](#rule-2-the-lid-ledger) for such a layer. [Lid coupling details](../Reference/lid_coupling.md#code-that-keeps-rule-1) gives the checks on the row and solver output.

### Rule 2: the lid ledger

**Rule.** At full cover and without internal heat sources, the lid stores heat when the melt supplies more than the surface loses and releases heat when it supplies less. Per unit area,

$$F_\mathrm{melt} = F_\mathrm{surf} + \frac{dE_\mathrm{lid}}{dt},$$

with $F_\mathrm{melt}$ the heat the melt passes to the lid, $F_\mathrm{surf}$ the heat that leaves the lid surface, and $E_\mathrm{lid}$ in J m$^{-2}$.

**How the code keeps it.** Aragog includes the lid energy in the mantle budget. PROTEUS records the mean surface flux if the lid has positive thickness at the end of the step or positive cover at the start, at the end or at any accepted state in between.

The surface energy integral $\Delta E_\mathrm{surf}$ (`step_dE_F_int_J`) is in J and negative for a loss. The mean outward flux in W m$^{-2}$ is

$$F_\mathrm{int} = -\frac{\Delta E_\mathrm{surf}}{A\,\Delta t}.$$

Use $A = 4\pi r^2$ in m$^2$ at the top of the solver mesh and the elapsed time $\Delta t$ in seconds. A structure update can change the radius before the next solve. The column `lid_F_diff` compares this mean with `F_atm` at the **start** of the step.

**Where this is checked.** [A crust that grows past the top cell](../Validation/interior_energetics/aragog.md#a-crust-that-grows-past-the-top-cell-in-a-coupled-run) tests heat loss as the solid region grows beyond the lid.

### Rule 3: one surface temperature

**Rule.** The lid and the melt must supply heat to the atmosphere at one surface temperature. The atmosphere calculation sets a reference temperature $T_\mathrm{surf}$ in K and a flux $F_\mathrm{atm}$. Its local slope $F'$ in W m$^{-2}$ K$^{-1}$ gives the change in heat loss per kelvin of surface temperature change.

**How the code keeps it.** For a surface at $T_s$ in K, Aragog balances both paths against $F_\mathrm{atm}+F'(T_s-T_\mathrm{surf})$. The balance uses $G_\mathrm{lid}'=\min(G_\mathrm{lid},G_\mathrm{skin})$ for the lid. With full cover only the lid supplies heat. With zero cover only the melt does.

See [the surface balance](#the-open-part-within-a-step) and [the boundary fields](../Reference/lid_coupling.md#code-that-keeps-rule-3).

## What the atmosphere call sees

Under a lid the surface has two parts that share one surface temperature. The lid part, weight $w$, conducts from the lid base $T_b$ (column `lid_T_base`). The open part, weight $1 - w$, conducts through the skin from the melt under it. That melt is held at least at the lid base,

$$T_m = \max(T_\mathrm{node}, T_b),$$

with $T_\mathrm{node}$ the temperature at the top basic node of the Aragog mesh (column `lid_T_node`). The coupling sets a lower limit on $T_m$ because the exposed melt must be at least as hot as the solidus. The mesh temperature can be lower. The two parts act in parallel:

$$F = w\,G_\mathrm{lid}'\,(T_b - T_\mathrm{surf}) + (1 - w)\,G_\mathrm{skin}\,(T_m - T_\mathrm{surf}).$$

AGNI and the dummy solve against one skin, so `lid_boundary` writes this sum in the form of one skin. With the blended conductance

$$G = w\,G_\mathrm{lid}' + (1 - w)\,G_\mathrm{skin},$$

the call takes the skin thickness $d_\mathrm{call} = k / G$ (with the same $k$) and the melt temperature

$$T_\mathrm{magma,call} = \frac{w\,G_\mathrm{lid}'\,T_b + (1 - w)\,G_\mathrm{skin}\,T_m}{G}.$$

Then $\frac{k}{d_\mathrm{call}}\,(T_\mathrm{magma,call} - T_\mathrm{surf})$ equals $F$ above for every $T_\mathrm{surf}$, so the atmosphere solves the parallel balance with the skin balance it already has. These values hold for the call only: `lid_boundary` writes nothing to the row. The row keeps the `T_magma` that Aragog writes under a lid, $w T_b + (1 - w) T_m$, the melt temperature that outgassing reads.

**Why the 10 mm skin is not added on top of the lid.** The skin stands for the boundary layer at the top of a molten surface. Under a solid lid no melt reaches the surface, so that boundary layer does not exist: the lid is the conductive layer, and $T_\mathrm{surf}$ is the temperature at its top. Adding the skin in series, $1/G = 1/G_\mathrm{lid} + 1/G_\mathrm{skin}$, would count one layer twice; at $G_\mathrm{lid} = G_\mathrm{skin}$ it would halve the conductance of the lid part.

**Where this is checked.** [The atmosphere call sees the lid and the open surface in parallel](../Validation/atmos_clim/common.md#the-atmosphere-call-sees-the-lid-and-the-open-surface-in-parallel) checks the parallel sum of the call against its closed form.

## What the interior takes

What does the interior take from the atmosphere step under a lid, and why does it not count the lid twice?

**Short answer.** `F_atm` is the flux per total area. The lid and exposed melt supply parts of that same flux. Adding the lid loss to the full atmosphere flux would count the lid twice.

For a finite, positive `T_surf` in flux mode with the mush base, `lid_open_fields` supplies four fields to `AragogRunner.update_solver`.

- `open_lid_flux`, $L = G_\mathrm{lid}'\,(T_b - T_\mathrm{surf})$ in W m$^{-2}$ per lid area: the flux of the lid part in the call, with its sign, inward for a surface above $T_b$;
- `open_surface_slope`, $F'$ in W m$^{-2}$ K$^{-1}$, after [the slope guard](#the-open-part-within-a-step);
- `open_skin_conductance`, $G_\mathrm{skin}$ in W m$^{-2}$ K$^{-1}$;
- `open_lid_conductance`, $G_\mathrm{lid}'$ in W m$^{-2}$ K$^{-1}$.

At zero cover, `open_lid_flux` and `open_lid_conductance` are zero. The slope and skin conductance still describe the exposed melt. With the lid model off, the four fields are unset.

**Inside the step.** The slope and skin conductance enter the surface balance. The other two fields describe the lid at the atmosphere call. Aragog calculates the current lid conductance from its profile and solves for the surface temperature on the current mesh. The profile uses a minimum temperature drop of 1 K. The surface flux uses the drop from the balance, which can be smaller. The [cap](../Reference/lid_coupling.md#code-that-keeps-rule-3) on the flux of a lid at a prescribed temperature does not limit this balance.

**A diagnostic column.** `lid_F_open` assigns the remaining flux $F_\mathrm{atm}-wL$ to the open area when its fraction exceeds $10^{-9}$. Aragog calculates the open flux from the common temperature without division by $1-w$. See [The open-part diagnostic](../Reference/lid_coupling.md#the-open-part-diagnostic) for the formula and limits.

**Where this is checked.** [The two parts of the surface sum to the atmosphere flux](../Validation/atmos_clim/common.md#the-two-parts-of-the-surface-sum-to-the-atmosphere-flux) checks the sum of the two parts at the weight of the row against its closed form.

## The open part within a step

How does the flux of the open part change while the interior step runs?

**Short answer.** The open area is $1-w$ of the total. The melt at $T_m$ loses heat through its skin to the same surface at $T_s$ as the lid. Per total area, this flux vanishes at full cover.

$$A_\mathrm{open} = (1-w)\,G_\mathrm{skin}\,(T_m-T_s).$$

At each evaluation the lid base temperature $T_b$, the melt temperature and the conductances come from the current state. The heat balance gives $T_s$.

$$F_\mathrm{atm}+F'(T_s-T_\mathrm{surf}) = w\,G_\mathrm{lid}'\,(T_b-T_s)+A_\mathrm{open}.$$

At fixed weight, base temperature and conductances, the change in total loss per kelvin of melt warming is $(1-w)G_\mathrm{eff}$, where

$$G_\mathrm{eff} = \frac{G_\mathrm{skin}\,F'}{F' + w\,G_\mathrm{lid}' + (1-w)\,G_\mathrm{skin}}.$$

At zero cover this gives the response of the skin and atmosphere in series.

**The slope guard.** AGNI gives the local derivative $F'$ at fixed gas composition and starlight. The lid uses it even if the step starts on bare melt. A change in gas composition between rows can change the flux at nearly constant temperature. In that case the ratio of the two changes can be very large.

AGNI solves linear equations for the slope. If the matrix is singular, the equations have no unique solution and the row has no slope. PROTEUS can use the slope of an earlier column if that column and all later ones converged without carried fluxes and the surface temperature is close enough. The check puts no limit on changes in surface pressure or starlight, which can change the slope. If no earlier slope is usable, the flux stays constant and the solver warns.

The dummy atmosphere has no such derivative. It uses the last two rows instead, if the surface temperature changes by at least 1 K and the ratio is finite and positive. The response cannot exceed that of a grey surface of emissivity 1. See [Slope guard codes](../Reference/lid_coupling.md#slope-guard-codes) for the limits and the output fields.

**How far the slope holds.** The flux of a real column bends with temperature, so the straight line $F_\mathrm{atm} + F'(T_s - T_\mathrm{surf})$ is good only near $T_\mathrm{surf}$. The step therefore ends early where the surface becomes 1.25 % colder or 0.6 % warmer than the column. At 1550 K this is 19 K colder or 9 K warmer. A slope from an earlier column keeps the limits of that column. The next atmosphere solve then gives a new flux and a new slope. The row records the flux that the line predicts and its error against the new column, in `lid_F_predicted` and `lid_F_error`.

**Where this is checked.** [The response of the shared surface](../Validation/atmos_clim/common.md#the-response-of-the-shared-surface-to-the-melt-temperature) checks the flux changes through both parts and their sum. [Coupled runs through the lid onset](../Validation/atmos_clim/common.md#coupled-runs-through-the-lid-onset) compares the surface temperature in two stored run segments.

## The onset thickness

With `lid_base_supply = false` the lid weight is $w=1-g(1-w_\mathrm{s})$. The floor weight $g$ falls from 1 to 0 as the top cell cools to its floor near the solidus. With `lid_base_supply = true`, $g=1$ and $w=w_\mathrm{s}$. The conductive and convective flux $F_c$ then replaces the basal heat flux $F_b$ in the expression below.

At surface temperature $T_s$, the weight $w_\mathrm{s}$ compares the steady thickness $\delta_\mathrm{eq}=k_\mathrm{lid}(T_b-T_s)/F_b$ with the onset thickness $\delta_\mathrm{on}$. It is 0 for $T_s\ge T_b$. Below $T_b$ it is 1 for $F_b\le0$. For $F_b>0$ it rises smoothly as the surface cools and reaches 0.5 at $\delta_\mathrm{eq}=\delta_\mathrm{on}$. Where $g=1$, a weight at or below $10^{-10}$ counts as 0. PROTEUS derives $\delta_\mathrm{on}$ from the skin:

$$\delta_\mathrm{on} = \frac{k_\mathrm{lid}\, d}{k}.$$

For the defaults ($k_\mathrm{lid} = 4$ W m$^{-1}$ K$^{-1}$, $d = 0.01$ m, $k = 2$ W m$^{-1}$ K$^{-1}$) this gives $\delta_\mathrm{on} = 0.02$ m. At this thickness a straight lid has $k_\mathrm{lid}/\delta_\mathrm{on} = k/d = G_\mathrm{skin}$, so it conducts like the skin it replaces. The lid enters, however, at the phantom thickness $\delta_\mathrm{lo} = \delta_\mathrm{on}/2$ (see [Resume](#resume)), so its conductance at the onset is $2 f'(0)\,G_\mathrm{skin}$. A lid with shape parameter $s\ge 0$ has $f'(0) \ge 1$, so this is at least twice $G_\mathrm{skin}$ ([Lid coupling details](../Reference/lid_coupling.md#the-lid-conductance-at-the-onset)). The atmosphere call caps $G_\mathrm{lid}$ at $G_\mathrm{skin}$ (Rule 3), so it does not see that step while $G_\mathrm{lid} > G_\mathrm{skin}$.

More than one stable temperature can satisfy the balance near the onset. See [Several balances at the onset](../Reference/lid_coupling.md#several-balances-at-the-onset) for the choice of branch and what happens when it ends.

**Setting it.** `interior_energetics.aragog.lid_delta_on` \[m\] defaults to the skin value above. A finite number above 0 is used as given; any other value is refused at config load. [Setting the onset thickness](../Reference/lid_coupling.md#setting-the-onset-thickness) gives the warning band, the log line and the column.

## Resume

Each interior snapshot of a run with the lid stores the lid thickness, the lid energy and the time of a hand-over. On `proteus start -r`, PROTEUS restores the lid of the snapshot first and then its entropy profile. A stored lid that is absent or not finite restarts, with a warning, as the phantom lid of Aragog at `lid_delta_lo`: by the Aragog default half of `lid_delta_on`. A stored lid that Aragog refuses stops the resume with an error. [Resume of a run with the lid](../Reference/lid_coupling.md#resume-of-a-run-with-the-lid) gives the snapshot fields and every case.

A resume that changes `lid_mush_base`, `lid_base_supply` or, with the supply law on, `lid_crystal_retention` from the value in the run's `init_coupler.toml` stops with status 20, unless `interior_energetics.aragog.allow_resume_law_change` is true; see [Resume stops on a separation law](../How-to/troubleshooting.md#resume-stops-on-a-separation-law).

## Helpfile columns

The atmosphere wrapper writes `lid_F_open`, `lid_F_resid`, `lid_surface_share`, `lid_F_compared` and `lid_F_error`. The interior writes the other lid columns. With the lid off the columns read 0, except `lid_T_node` (the temperature at the top basic node of the Aragog mesh) and `lid_F_open` (`F_atm`). With the lid on and $w = 0$, `lid_delta` holds the thin phantom lid, so read it with `lid_weight`. The columns `lid_weight`, `lid_conductance`, `lid_delta`, `lid_delta_on`, `lid_T_base` and `lid_T_node` hold $w$, $G_\mathrm{lid}$, $\delta$, $\delta_\mathrm{on}$, $T_b$ and $T_\mathrm{node}$. With `lid_base_supply = true`, `lid_stop_with_melt` is 1 in each step in which the thickness limit slows the growth of the lid over melt: the lid cannot fill more than 0.8 of the top cell, so it is then too thin. [Output format](../Reference/output.md) gives the unit and meaning of every lid column.

## Limits

- **Settings and stops.** [Settings the lid refuses](../Reference/lid_coupling.md#settings-the-lid-refuses) lists incompatible options. [Checks during a run](../Reference/lid_coupling.md#checks-during-a-run) lists what stops a run. One example is too much heat in *remnants*, the cold crust that opening lids leave below the melt.
- **One column.** The model gives the fraction of the surface covered by crust. It does not predict where the crust lies.
- **Mechanics.** The lid carries no stress. Melt does not erupt through it. The model does not check whether the crust can sink into the melt. See [Aragog lid limits](https://proteus-framework.org/aragog/Explanations/surface_lid.html#settings-and-limits).
- **Heat of freezing.** In a convecting mush the convective flux (`interior_energetics.trans_convection`) follows the entropy gradient and already carries the latent heat. Where the chemical mixing flux is active, it counts the latent heat a second time, even beneath a lid. PROTEUS enables both fluxes by default. Set `interior_energetics.trans_mixing = false` to omit the mixing flux. See [The heat flux of a mush](https://proteus-framework.org/aragog/Explanations/mush_heat_flux.html).
- **Heat from rising melt.** With `lid_base_supply = true` the enthalpy difference over the whole interval from solidus to liquidus sets the heat available per kilogram of rising melt. The growing lid need not use all of this heat. Melt from a partly molten cell can release less heat, so the law can overestimate the supply. If the material table gives denser melt than crystals at the lid base, no melt rises to the lid and this contribution is zero.
- **The melt temperature.** The coupling uses $T_m=\max(T_\mathrm{node},T_b)$ even at zero cover. The mesh retains its own temperature. See [What the atmosphere call sees](#what-the-atmosphere-call-sees).
- **The slope with AGNI.** A tangent can overestimate the heat loss when the atmosphere flux levels off. Only the dummy atmosphere without `fixed_flux` can repeat the step with a new secant, and only with a positive lid flux cap. See [The slope with AGNI](../Reference/lid_coupling.md#the-slope-with-agni).
- **Step length.** A mean flux need not lie between the atmosphere fluxes of the two end states. [Lid onset within a step](../Reference/lid_coupling.md#lid-onset-within-a-step) compares two step lengths in runs with a prescribed lid surface temperature.

For the config keys, see [Aragog](../Reference/config/interior.md#aragog-interior_energeticsaragog) and [Atmosphere climate](../Reference/config/atmosphere.md#atmosphere-climate-atmos_clim).
