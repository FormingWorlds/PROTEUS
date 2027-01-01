# Outgassing, rock vapour and volatile trapping

This page answers one question: **where do the volatiles of a planet go during each step of a PROTEUS run, and which part of the code moves them?**

The short answer: in each step, a chemistry solver splits the volatiles of the planet between the atmosphere and the magma ocean. Before that solve, a trapping step can trap part of the volatiles dissolved in the melt in the mantle that froze since the last step. After the solve, an optional step adds rock vapour from the hot melt surface to the atmosphere. With the optional lid seal, the solver does not run while a closed crust holds the volatiles of the melt; they then reach the atmosphere only by a slow leak. Between trapping and the solve, the escape step removes atmospheric gas to space and lowers the element totals.

The first section gives the order of the steps. The later sections explain these parts of the code:

- what escape does to the element totals: the mass that the escape floor removes beyond escape, the escape credit and how the desiccation check uses it, and what happens when escape drains the oxygen budget that sets fO$_2$;
- the species-to-element split;
- hydrogen dissolved in the melt, and the H$_2$ binodal;
- rock vapour;
- trapping, melt drainage, the layer scheme and the burial ledger;
- the seal of the melt under a closed crust, in short; [Volatiles held under a closed crust](lid_seal.md) has the full account;
- the limits of the trapping inputs.

A section whose part of the code has a Validation case ends with a link to it. For the config keys, see [Escape and outgassing configuration](../Reference/config/escape_outgas.md#outgassing-outgas). For the output columns, see [Output format](../Reference/output.md).

## Terms used on this page

- **Volatile**: an element or molecule that can be a gas at the surface. PROTEUS tracks 5 volatile elements: H, C, N, O and S. It also tracks 11 species made from them: H$_2$O, CO$_2$, H$_2$, CO, CH$_4$, N$_2$, NH$_3$, S$_2$, SO$_2$, H$_2$S and O$_2$. The noble gases He, Ne, Ar, Kr and Xe are tracked too.
- **Reservoir**: a place where a volatile can be. Each species and each element has 3: the atmosphere (`_kg_atm`), the melt (`_kg_liquid`) and the solid mantle (`_kg_solid`). The 5 volatile elements have a fourth, `_kg_condensed`, for condensates. With the lid seal, the volatile species and elements and the noble gases also have `_kg_sealed`.
- **Condensate**: a solid or liquid that forms from the gas at the surface, for example graphite. Only atmodeller makes condensates, and only with `outgas.atmodeller.include_condensates = true`. With `outgas.prevent_desaturation = true`, condensed mass stays condensed: later solves cannot turn it back into gas. With `atmos_clim.surface_d = surface_k = 'saturation'`, the condensed layers form the conductive skin at the surface ([model overview](model.md#atmosphere-climate-agni-janus)).
- **Element total**: `{e}_kg_total`, the mass of element `{e}` in the whole planet \[kg\]. Here `{e}` stands for an element symbol, and `{sp}` below stands for a species name.
- **Budget**: the mass of an element that the planet starts with, from the config.
- **Escape**: the loss of atmospheric gas to space. The escape step lowers the element totals. The chemistry solve does not change them, except for oxygen (see the next section).
- **Chemistry solver**: the module that computes how a volatile inventory divides between gas and melt at the surface. It is set by `outgas.module`: CALLIOPE and atmodeller compute the chemical equilibrium, and the dummy module uses a fixed rule. See [Model description](model.md#volatile-outgassing-calliope-atmodeller).
- **Interior solver**: the module that evolves the mantle temperature and melt fraction, set by `interior_energetics.module` (for example Aragog or SPIDER).
- **Melt fraction** $\Phi$: the mass fraction of the whole mantle that is liquid \[1\], `Phi_global` in the output. The interior solver also has a local melt fraction for each point of its radial grid. Do not confuse either with the porosity $\phi$ (lower case) below, which is a volume fraction.
- **Solid limit**: `params.stop.solid.phi_crit`, the melt fraction at or below which the mantle counts as solid.
- **Oxygen fugacity** (fO$_2$): a measure of how oxidising the melt is, in the form of an effective O$_2$ pressure. PROTEUS gives it relative to the iron-wüstite (IW) buffer, the fO$_2$ at which iron metal and FeO are in equilibrium. `outgas.fO2_shift_IW` ([config](../Reference/config/escape_outgas.md#outgassing-outgas)) is that shift in log10 units, so a value of 2 is 100 times the IW fO$_2$.
- **Mass threshold**: the mass below which the code treats an element as absent \[kg\]. It is `outgas.mass_thresh` ([config](../Reference/config/escape_outgas.md#outgassing-outgas)), or less for a run that stops at a low surface pressure ([The mass threshold of a thin atmosphere](#the-mass-threshold-of-a-thin-atmosphere)). The solve of atmodeller leaves out H, C, N or S at or below it ([where that mass is booked](#where-an-element-below-the-mass-threshold-is-booked)). CALLIOPE solves with every element, and below the threshold it leaves out only some of its gases ([The order of the volatile steps](#the-order-of-the-volatile-steps)). An element that a solver left out comes back [above a slightly higher mass](#when-an-element-comes-back). Escape and the desiccation check (see **Desiccated** below) also use it. The escape terms are defined in [What escape does to the element totals](#what-escape-does-to-the-element-totals).
- **Trapping**: the step that moves volatiles from the melt into the mantle that froze in the step, set by `outgas.trap_mode`.
- **Node**: one cell of the 1-D radial mesh of the interior solver (or of the atmosphere), with its mass, melt and volatiles. Aragog calls them staggered cells.
- **Layer**: a contiguous set of nodes in one phase state: a liquid, mush or solid layer.
- **Run**: one PROTEUS simulation.
- **State**: the phase state of a node (liquid, mush or solid), or the state of a run (running, completed, errored).
- **Seal**: the state in which a closed crust holds the volatiles of the melt below it, with `outgas.lid_seal.enabled = true`; the held mass is in `_kg_sealed`. See [Volatiles held under a closed crust](#volatiles-held-under-a-closed-crust).
- **Trapped mass**: volatile mass that moved from the melt into the mantle that froze, recorded in `_kg_trapped`. It is the sum of the buried and the locked mass. See [Volatile trapping](#volatile-trapping-in-the-freezing-mantle).
- **Buried**: volatiles held at mush nodes, in the pore melt and crystals of nodes below the rheological transition $\Phi_c$. Only the layer scheme has buried mass.
- **Locked**: volatiles held at solid nodes, whose porosity is at or below `outgas.trap_phi_min`, including the melt pockets frozen in them. The front scheme puts its trapped mass straight into the frozen mantle, so all of it is locked.
- **Desiccated**: the state of a planet that has lost its volatiles. For each volatile and noble gas, the mass that can still escape or outgas is at or below the mass threshold. Trapped mass, and condensed mass kept with `outgas.prevent_desaturation = true`, do not count. Mass held under a closed lid seal (`_kg_sealed`) does count.
- **Rock vapour**: gas of rock-forming elements and their compounds, such as SiO, Na, Mg and Fe, above a hot melt surface.
- **Giant impact**: a collision of the planet with another large body, which adds mass and can melt the mantle again. See [Accretion](model.md#accretion-morrigan).
- **Initialisation stage**: the first 4 iterations of a run. They set up the starting state, and the mantle does not evolve in them. The time is set back to 0 after each of them except the last, which ends the stage and keeps its time.
- **`M_atm`**: the total mass of the atmosphere \[kg\].

## The order of the volatile steps

**Question.** In what order do the volatile steps run, and what does each step change?

**Short answer.** Trapping runs first, then escape, then outgassing. So escape and outgassing both see the mass that trapping took in the same step.

Each iteration of the [coupling loop](coupling_loop.md#execution-order-per-iteration) runs these steps, in this order:

1. **Interior and structure.** The interior solver advances the mantle temperature and the melt fraction $\Phi$. A giant impact, if one is due, is applied here.
2. **Trapping** (`run_trapping`). If `outgas.trap_mode` is `"front"` or `"layers"`, part of the dissolved volatiles moves from the melt to the solid mantle. See [Volatile trapping](#volatile-trapping-in-the-freezing-mantle).
3. The orbit and stellar steps run. They do not change the volatiles.
4. **Escape** (`run_escape`). Escape lowers the element totals.
5. **Outgassing** (`run_outgassing_and_vapourisation`). The chemistry solver splits the inventory between the atmosphere and the melt. If `outgas.vapourise = true`, rock vapour follows.
6. **Atmosphere climate.** The climate solver reads the updated composition.

**Gas mass and pressure.** Before it chooses a path, the outgassing step takes the [mass factor](gas_mass.md) of the last AGNI column. The factor ties gas mass to surface pressure, because an extended atmosphere holds more gas than a flat layer. It is 1 in [these cases](gas_mass.md#when-the-flat-mass-stays).

The outgassing step takes the first of these 4 paths that applies:

- **Desiccated** (`run_desiccated`). This path runs when the planet is desiccated and the escape step has already removed the lost mass.
    - The atmosphere is emptied.
    - The melt is emptied, except while trapping is on (`outgas.trap_mode` is `"front"` or `"layers"`). Then the melt keeps its mass, so that trapped mass can return to the melt if the mantle melts again.
    - The solid mantle and the condensates keep their mass.
    - The held mass of the lid seal is emptied with the atmosphere.
    - Rock vapour can still enter the atmosphere (see [Rock vapour](#rock-vapour-from-the-melt-surface)).
- **Crystallised** (`run_crystallized`). This path needs `params.stop.solid.freeze_volatiles = true`.
    - It starts when $\Phi$ falls to the solid limit `params.stop.solid.phi_crit` or below. It stays on after that; only a giant impact turns it off.
    - The melt and the atmosphere exchange no volatiles.
    - Escape still removes gas. With `escape.reservoir` ([config](../Reference/config/escape_outgas.md#atmospheric-escape-escape)) = `"outgas"` or `"bulk"`, the code scales every atmospheric reservoir down by the same fraction, and the composition does not change.
    - With `"pxuv"`, escape takes each element at its own rate, so the composition changes. Carbon that is left without a partner gas becomes graphite. Any other value stops the run with an error.
    - After each loss the totals `{sp}_kg_total` and `{sp}_mol_total` of a volatile are again the sum of its gas, melt, solid and sealed inventory. The mass total of a noble gas is also its element total, which the escape step lowers.
- **Lid seal** (`run_lid_seal_step`). This path needs `outgas.lid_seal.enabled = true`.
    - While the seal is open, the chemistry solver runs as on the normal path; then the seal closes if the crust allows it.
    - While the seal holds, escape is applied to the atmosphere as on the crystallised path, and the held volatiles leak. See [Volatiles held under a closed crust](#volatiles-held-under-a-closed-crust).
- **Normal** (`run_outgassing`). The chemistry solver runs. This is the usual path while a magma ocean exists.

On the normal path, the step does 3 things:

1. It takes out the mass that the solver must not change: the trapped mass, and, with `outgas.prevent_desaturation = true`, the condensed mass.
2. It runs the chemistry solver.
3. It puts the withheld mass back and adds up the atmospheric mass `M_atm`.

With CALLIOPE, H$_2$O, CO$_2$, N$_2$ and S$_2$ are always in the solve. After the start of the run, H$_2$, CO, CH$_4$, NH$_3$, SO$_2$ and H$_2$S take part when their `include_*` option is on and the solve sees at least the [mass threshold](#the-mass-threshold-of-a-thin-atmosphere) of each of their elements besides O. CH$_4$, NH$_3$ and H$_2$S also need `include_H2`. The solve sees the element total less the mass that step 1 takes out. After a giant impact brings its elements back, a gas that was gone therefore returns at the next chemistry solve, once they are [above the return mass](#when-an-element-comes-back). No solve runs while the planet stays on the crystallised path: with `params.stop.solid.freeze_volatiles = true`, a partial re-melt that leaves $\Phi$ at or below `params.stop.solid.phi_crit` does not end that path. While the solve sees a noble gas, the `include_*` options alone decide.

**Oxygen.** With the default `planet.fO2_source = "from_O_budget"`, the O budget is the input, and the solver finds the fO$_2$ that matches it. With `planet.elements.O_mode = "ic_chemistry"`, a chemistry solve at the start sets that budget at `outgas.fO2_shift_IW` ([Start at a buffer offset and keep the oxygen](fo2_start.md)). Sulfur and nitrogen in the melt set oxygen free from the silicate. CALLIOPE adds it to `O_kg_total`, and the budget is `O_kg_total` less this part, `O_kg_from_silicate` ([Oxygen from sulfur and nitrogen in the melt](melt_oxygen.md)).

With CALLIOPE or atmodeller and `planet.fO2_source = "user_constant"` or `"from_mantle_redox"`, the solver holds the fO$_2$ at a set value: `outgas.fO2_shift_IW`, or the offset that the melt redox state gives ([Mantle redox evolution](redox.md)). To do that, it adds or removes oxygen, so `O_kg_total` is a result of each solve and not a fixed budget.

With CALLIOPE, `O_kg_total` is the oxygen in the gas and in the dissolved volatiles, for every `planet.fO2_source`. Sulphur and nitrogen that dissolve as sulphide and nitride also set oxygen free from the silicate. Newer CALLIOPE versions can subtract this oxygen from the total. PROTEUS always switches this off (`melt_oxygen = "none"` in the CALLIOPE call; this is not a PROTEUS config key).

Dummy outgassing has no chemistry solver. Use `planet.fO2_source = "user_constant"` with this module. During initialisation it computes the oxygen total only if that total is zero. Otherwise it keeps the available oxygen. It does not impose a chemical buffer.

**Initialisation check.** In the initialisation stage, the code writes the element budgets to `{e}_kg_total`. They come from `planet.elements` with the default `planet.volatile_mode = "elements"` ([config](../Reference/config/planet.md#parameters-planet)), or from the initial partial pressures of `planet.gas_prs` with `"gas_prs"` ([config](../Reference/config/planet.md#partial-pressures-planetgas_prs)).

You can also set an O budget, with `planet.elements.O_mode` set to `"kg"`, `"ppmw"` or `"FeO_mantle_wt_pct"`. With such an O budget and `planet.fO2_source = "user_constant"` or `"from_mantle_redox"`, the code compares your budget with the oxygen of the first solve. It stops the run if the two differ by more than 50 % of the solve value. The default, `O_mode = "ic_chemistry"`, skips this check.

**Where this is checked.** No Validation case covers the order of the steps. After each outgassing step, a runtime check tests the mass budget; see [Mass conservation](coupling_loop.md#mass-conservation).

## What escape does to the element totals

The escape step lowers the element totals. The sections below explain the mass that the escape floor removes on top of escape, how escape is credited, and the case of the oxygen budget under `planet.fO2_source = "from_O_budget"`. They use these terms:

- **Unreachable mass**: the part of an element total that escape cannot remove: the mass trapped in the solid mantle, the mass held under a closed crust and the condensed mass: all of it with `outgas.prevent_desaturation = true`, otherwise for carbon the graphite that escape left over a frozen mantle (`esc_graphite_kg`), at most the condensed carbon.
- **Reachable mass**: the element total less the unreachable mass.
- **Mass the solve sees**: the element total less the trapped mass and, after the initialisation stage with `outgas.prevent_desaturation = true`, less the condensed mass.
- **Escape floor**: the rule by which the escape step sets an element whose reachable mass falls below the mass threshold to its unreachable mass. Noble gases are exempt. [Mass that the escape floor removes](#mass-that-the-escape-floor-removes) gives when the floor acts and its oxygen exemption. It is not the floor of the lid-seal leak.
- **Escape share**: the mass of one element that the escape step removes in one step \[kg\].
- **Capped loss**: the most mass that escape can remove in 1 step, a fraction `escape.step_max_frac` of the reservoir that it draws from \[kg\].

### The mass threshold of a thin atmosphere

**Question.** How does escape take an atmosphere down to a low stop pressure, when the code treats a small element mass as absent?

**Short answer.** For a run that stops at a low surface pressure, the mass threshold falls with the mass of the atmosphere. A fixed threshold would halt escape above the stop. For a planet of 1 Earth mass, the default `outgas.mass_thresh` of 10$^{16}$ kg is the whole atmosphere at 0.002 bar, so a stop at 0.001 bar would never come.

**The rule.** The atmosphere at the stop pressure has the mass

$$m_\mathrm{stop} = \frac{4\pi R_\mathrm{int}^2\,p_\mathrm{stop}}{g},$$

with the interior radius $R_\mathrm{int}$ \[m\], the surface gravity $g$ \[m s$^{-2}$\] and the stop pressure $p_\mathrm{stop}$ (`params.stop.escape.p_stop`, here in Pa). This is the mass of a flat layer; an extended atmosphere holds more at the same pressure ([mass factor](gas_mass.md)). The threshold is `outgas.mass_thresh` where $m_\mathrm{stop}$ is at least 100 times larger, as with the default stop at 3 bar and the default `mass_thresh` on a body of 5500 kg m$^{-3}$ with a radius above about 400 km, or where `params.stop.escape.enabled = false`. Otherwise it is the smaller of `outgas.mass_thresh` and

$$10^{-3}\,\max(M_\mathrm{atm},\, m_\mathrm{stop}),$$

with the atmosphere mass $M_\mathrm{atm}$ \[kg\] before the escape step.

**Example.** For 1 Earth mass and a stop at 0.001 bar, $m_\mathrm{stop}$ is 4.9 $\times$ 10$^{15}$ kg. An atmosphere of 10$^{17}$ kg (0.02 bar) then has a threshold of 10$^{14}$ kg, and the threshold never falls below 4.9 $\times$ 10$^{12}$ kg.

**What follows.**

- Below the factor of 100, and while the pressure is above the stop, the escape floor removes at most 0.1 % of the atmosphere per element in 1 step: 0.5 % for the 5 elements H, C, N, S and O together.
- From the factor of 100 on, `outgas.mass_thresh` applies as it is. It is then at most 1 % of the atmosphere per element, 5 % for the 5 elements together. So the threshold jumps at this factor: this keeps runs with the default stop at 3 bar as they are.
- A step on which the reservoir of escape is below the threshold removes nothing. The row then gives an escape rate of 0, and the log gives a warning.

**Limits.**

- `params.stop.time.minimum` (1000 yr by default) holds back every stop. A planet that reaches $p_\mathrm{stop}$ earlier goes on in short steps. Set it to 0 to stop at the pressure.
- The threshold follows the atmosphere before the step. With `escape.step_max_frac` close to 1 (the default is 0.25), a capped step can leave less gas than the threshold, and the escape floor then deletes the rest.
- CALLIOPE keeps `outgas.mass_thresh` as the absolute mass tolerance of its solve. With `planet.fO2_source = "user_constant"`, this tolerance is no check of an atmosphere lighter than it.

**Where this is checked.** [The surface pressure of a planet that loses its atmosphere](../Validation/escape/wrapper.md#the-surface-pressure-of-a-planet-that-loses-its-atmosphere).

#### When an element comes back

**Question.** The threshold follows the atmosphere, and an element adds mass to the atmosphere. Can an element near the threshold switch the solve on and off?

**Short answer.** No. An element leaves the solve at the threshold, but beside an atmosphere heavier than the threshold it comes back only above 1.025 times it.

**Why one limit is not enough.** Take an atmosphere without sulfur, and a sulfur mass just above the threshold. The solve takes the sulfur in, and the atmosphere becomes heavier by the SO$_2$. So the threshold rises above the sulfur mass, and the next solve leaves the sulfur out. The atmosphere is then lighter, and the threshold falls again. The planet would alternate between 2 states, also without escape.

**The rule.** The code reads from the last row whether the element had a gas. The factor $F$ must be larger than the rise of the threshold when the element comes back. With a threshold of $f = 10^{-3}$ of the atmosphere, and a gas that weighs $r$ times the element in it, this gives

$$F \ge \frac{1}{1 - f\,r}.$$

The largest $r$ is 16.9, for hydrogen in H$_2$S with the sulfur from the melt, which gives 1.017. When H, C, N and S come back in the same step, $r$ adds up to 23.8, which gives 1.024. The code uses 1.025.

**Limits.**

- Where the atmosphere weighs at most as much as the threshold, an element comes back above the threshold itself. The threshold then follows from $m_\mathrm{stop}$ or `outgas.mass_thresh`, and the gas of the element is too light to raise it above the mass of the element.
- With CALLIOPE and `outgas.vapourise = true`, the rock-vapour step mixes all gases again. The last row then does not show which gases the solve left out, and the threshold itself applies. With atmodeller the same holds for H: the rock-vapour step puts a trace of H into a gas without H.

**Where this is checked.** No Validation case covers this: it is a rule of the solve, not a physical law. `tests/outgas/test_common.py` compares the factor with the masses of all gases. The smoke tests of CALLIOPE and atmodeller repeat a solve near the threshold at constant element masses.

### Mass that the escape floor removes

**Question.** How much mass does the escape floor remove beyond what escape takes?

**Short answer.** Where the floor sets an element to its unreachable mass, it removes more mass than escape took. So in a step, the drop of each element total is its escape share plus its floor-deleted mass. The escape step adds the floor-deleted mass to the columns `H_kg_floor_deleted`, `O_kg_floor_deleted`, `C_kg_floor_deleted`, `N_kg_floor_deleted` and `S_kg_floor_deleted` (kg, summed over the run; see [the output reference](../Reference/output.md#atmospheric-composition-from-outgassing)). `esc_kg_floor_deleted` sums the floor-deleted mass of every element. It leaves out oxygen only where CALLIOPE or atmodeller derive the oxygen total from the fO$_2$ (`"user_constant"`, `"from_mantle_redox"`), so with the dummy outgassing it holds the oxygen that `O_kg_floor_deleted` leaves out.

**When the floor acts.** The floor is off on a step with a crystallised mantle, a closed lid seal or, with `params.stop.solid.freeze_volatiles`, a melt fraction at or below `params.stop.solid.phi_crit`, on a step in which trapping returned mass to the melt, and on a step whose capped escape loss is 0 (an escape rate of 0, or a step that escape refuses). Oxygen is exempt in 2 cases: with atmodeller under `"from_O_budget"`, while H, C, N or S stays above the mass threshold in the mass that the next solve sees ([When escape drains the oxygen budget](#when-escape-drains-the-oxygen-budget)); and with CALLIOPE, while the melt holds more than the mass threshold of [oxygen from the silicate](melt_oxygen.md), because the melt then gives oxygen to the gas again. The rock-forming elements, such as Si, Mg and Fe, have a total of 0 at the escape step, because the outgassing step sets their totals to 0 before each solve; so the floor removes none of their mass.

`O_kg_floor_deleted` does not grow in 3 cases:

- under `"user_constant"` and `"from_mantle_redox"`, because the next solve writes the oxygen total again;
- while the floor exempts oxygen;
- with the dummy outgassing module, because its oxygen total is not tied to its reservoirs.

#### Checks of each escape step

A failed check stops the run with an error:

- the drop of each element total equals its escape share plus its floor-deleted mass, to within 1 kg or 10$^{-12}$ of the total before the step, whichever is larger;
- the escape shares above 0 add up to no more than the capped loss;
- no share exceeds the reachable mass of its element;
- `esc_kg_floor_deleted` is at least the sum of the 5 element floor columns.

With `outgas.module = "dummy"` a share below 0 can occur for oxygen: the [dummy module](dummy_modules.md) builds the oxygen in the atmosphere and melt from the stoichiometry of H$_2$O, CO$_2$ and SO$_2$, which `O_kg_total` does not bound, so trapping can hold more oxygen than the total, and the step raises the total to its unreachable mass. With atmodeller or CALLIOPE, a share below 0 points to an accounting fault upstream of escape that this step does not repair, for example a total below its unreachable mass. Shares that add up to less than the capped loss pass. With the `pxuv` reservoir, the default of the ZEPHYRUS dispatcher, this happens because an element gives no more than its atmosphere holds.

**Where this is checked.** No Validation case covers these columns. The unit tests in `tests/escape/test_o_trace_constraint.py` and `tests/escape/test_escape_shares.py` check the floor, the shares and the stop; `tests/outgas/` checks the steps without a solve.

### Where an element below the mass threshold is booked

**Question.** An element can stay on the planet with a mass at or below the mass threshold, for example on a step where the escape floor is off. In which reservoir is it?

**Short answer.** With atmodeller, the mass of an element that the solve leaves out is in the melt (`{e}_kg_liquid`). So the total of the element stays the sum of its gas, melt, solid and condensed mass.

**What atmodeller does.** The solve leaves out H, C, N or S at or below the threshold, and an element that the last solve left out also up to its [return mass](#when-an-element-comes-back). In the initialisation stage the threshold is always `outgas.mass_thresh`. The wrapper then writes the mass that the solve would see to `{e}_kg_liquid`:

- after a solve of the other elements, and also when [only noble gases are left](model.md#when-only-noble-gases-are-left), for H, C, N, S and O;
- at every melt fraction. With no melt left, the column only records the mass.

The mass belongs to no species. So it adds no gas, trapping does not bury it when the mantle freezes, and the planet mass that sets the gravity in atmodeller leaves it out. With trapping on, desiccation keeps it, like all mass in the melt.

**When no reservoir holds the mass.** When no solve runs and no noble gas is left, the wrapper writes an empty atmosphere and books nothing. After the initialisation stage this happens only when the [desiccation check](#escape-credit-and-the-desiccation-check) refuses a loss that escape does not explain. With trapping on, the check of the element reservoirs then stops the run.

**What CALLIOPE does.** CALLIOPE solves with the mass of every element, also below the threshold, and divides it between the gas and the melt. If no solve closes every element, it returns the closest result with a warning. With trapping on, the check of the element reservoirs then stops the run.

**Where this is checked.** No Validation case covers this: it is mass bookkeeping. `tests/outgas/test_atmodeller_element_closure.py` checks the sum of the reservoirs for each element on both sides of the threshold, with a stand-in for the solve.

### Escape credit and the desiccation check

**Question.** Which mass does the escape credit count, and how does the desiccation check use it?

**Short answer.** The escape credit (`esc_step_kg` for a step, `esc_kg_cumulative` for the run) is the mass that escape took: the drop of the element totals less the floor-deleted mass, held between 0 and the capped loss. A step in which that mass is above the capped loss stops with an error.

The desiccation check catches an upstream failure that empties the atmosphere. It accepts a planet once H, O, C, N, S and every noble gas have a reachable mass at or below the mass threshold, and the credit explains the lost mass: `M_vol_initial`, the element totals at the first escape step, less the element totals now. Both leave out the [oxygen from the silicate](melt_oxygen.md), which the rock holds. It refuses when the lost mass, less `esc_kg_floor_deleted` and `M_desiccated` (the mass removed at desiccation), is more than 1.5 times `esc_kg_cumulative` plus 10$^3$ kg. The floor-deleted mass is an exact record, so the factor 1.5 does not apply to it.

**After a resume.** Without an atmosphere the mass threshold is lower, so the check can give another result for the last row than it gave in the run. A resumed run therefore does not repeat it. It reads the state from the column `desiccated` of the last row.

**Why the check counts the floor.** Where the floor removes a large share of the lost mass, a check without it refuses desiccation and the run goes on.

**Known limit.** Under `"user_constant"` and `"from_mantle_redox"` the credit includes oxygen that the next solve writes again, so part of the credit is mass that the planet did not lose.

**Where this is checked.** No Validation case covers the credit or the check: they are mass bookkeeping, with no published reference. `tests/escape/test_escape_credit.py` checks that the credit and `esc_kg_floor_deleted` add up to the drop of the totals where no oxygen total is written again. It also pins the verdict for 60 synthetic floor sequences and for a wipe after floor steps. In 11 of the 40 sequences with the `outgas` and `bulk` reservoirs, the floor removes 34 to 61 % of the lost mass, and the check passes these 11 only because it counts the floor.

### When escape drains the oxygen budget

**Question.** With `planet.fO2_source = "from_O_budget"`, the volatile oxygen sets the oxygen fugacity (fO$_2$). What happens when escape takes that oxygen below the mass threshold?

**Short answer.** With atmodeller, the run goes on with oxygen as a trace mass in the solve while H, C, N or S is above the mass threshold, and the fO$_2$ falls fast. The run stops with [status 19](../Reference/output.md#status-codes) when the oxygen that the solve sees is at or below the stop value. The stop value is the lower of the mass threshold and a fixed 10$^6$ kg (`O_TRACE_MIN_KG`, a code constant, not a config key).

**Why oxygen is treated apart.** For H, C, N and S, the escape floor applies below the mass threshold, and the solve of atmodeller leaves the element out. Under `"from_O_budget"` the solve needs the oxygen budget for the fO$_2$, so with atmodeller the floor skips oxygen while H, C, N or S stays above the mass threshold in the mass that the next solve sees. In the initialisation stage, oxygen at or below `outgas.mass_thresh` is an error while another budget is above its threshold.

**How fast fO$_2$ falls.** Take a fixed H$_2$-dominated atmosphere of an Earth-mass case at 3703 K, with graphite at the surface:

- at 10$^{16}$ kg of oxygen, the derived IW offset falls by 3.4 units per factor of 10 in oxygen mass;
- below 10$^{12}$ kg, it falls by 4 units per factor of 10, to about IW$-$60 near 10$^6$ kg;
- the surface pressure changes by less than 0.1 %.

The rate depends on how the oxygen divides between the gas and the melt. With graphite present and the H$_2$ pressure fixed, the offset falls by

$$\frac{1}{0.5\,f + 0.25\,(1 - f)}$$

units per factor of 10 in oxygen mass, where $f$ is the share of the oxygen in the gas. [How fast the oxygen fugacity falls with trace oxygen](../Validation/outgas/atmodeller.md#how-fast-the-oxygen-fugacity-falls-with-trace-oxygen) derives it. As escape takes the oxygen, $f$ falls and the rate goes to 4. Without graphite the rate can be higher: with 10$^{15}$ kg of carbon, `outgas.mass_thresh` = 10$^{13}$ kg so that the solve keeps the carbon, and the stored oxygen mass, it is 4.6 units per factor of 10, against 3.6 from the formula. In a run, escape also removes H$_2$, so the offset falls less.

**Where this is checked.** [How fast the oxygen fugacity falls with trace oxygen](../Validation/outgas/atmodeller.md#how-fast-the-oxygen-fugacity-falls-with-trace-oxygen) and [Trace oxygen in a coupled run](../Validation/outgas/atmodeller.md#trace-oxygen-in-a-coupled-run). `tools/verification/trace_oxygen/doc_numbers.py` prints the numbers of this section and the next 2 from atmodeller solves of the stored rows.

#### Limits of the trace-oxygen model

The fall rates above are a result of the `"from_O_budget"` assumption: oxygen does not move between the volatiles and the FeO of the melt. Deng et al. (2020)[^cite-deng2020] give the reaction FeO(melt) + ¼ O$_2$ = FeO$_{1.5}$(melt) as the one that sets the redox state of a magma ocean away from its base. A melt with several weight percent FeO holds far more oxygen than 10$^{16}$ kg. So a real melt would buffer the fO$_2$ long before the offset falls to IW$-$20, the offset at which the Earth-mass case above crosses `outgas.mass_thresh`. To couple the fO$_2$ to the melt, use `planet.fO2_source = "from_mantle_redox"` ([Mantle redox evolution](redox.md)).

The Earth-mass case at IW$-$20 and 3703 K lies outside the data of the solubility laws it uses:

| Law | fO$_2$ dependence | Data | Earth-mass case |
|---|---|---|---|
| H$_2$O, `H2O_peridotite_sossi23` | none; the dissolved mass goes with the square root of the H$_2$O pressure | 2173 K, 1 bar, IW$-$1.9 to IW+6.0 | sets the rate of 4 units; outside the data |
| N$_2$, Dasgupta et al. (2022)[^cite-dasgupta2022], Eq. 10 | rises by a factor e$^{1.6}$ per IW unit below the buffer | up to 2327 $^\circ$C, IW$-$8.3 to IW+8.7 | 11.7 IW units below and 1103 K above the data |
| S$_2$ sulfide, Boulliung & Wood (2023)[^cite-boulliung2023] | rises as fO$_2^{-1/2}$ | 1 atm, 1473 to 1773 K, more than 1 log unit below the fayalite-magnetite-quartz buffer | 1930 K above the data |

- The N$_2$ and S$_2$ laws depend on fO$_2$, and the case is outside their data before the trace regime starts. At IW$-$20 the atmosphere holds 1.2 $\times$ 10$^3$ kg of N (mostly as NH$_3$) and 2.2 $\times$ 10$^7$ kg of S (mostly as H$_2$S), and less than 10$^{-10}$ kg of each at IW$-$56 (10$^7$ kg of oxygen), while the melt keeps 4.0 $\times$ 10$^{20}$ kg of each. Both values are extrapolations of the 2 laws.
- CALLIOPE keeps the escape floor for oxygen under `"from_O_budget"`, unless the melt holds more than the threshold of [oxygen from the silicate](melt_oxygen.md): escape below the threshold sets the oxygen to its unreachable mass. CALLIOPE cannot solve the Earth-mass state above, even before escape: its solver accepts no offset below IW$-$12, and that state is at IW$-$20.

#### How a trace-oxygen run stops

- Unless `escape.reservoir = "bulk"`, escape stops while the atmosphere holds less element mass than the mass threshold, so a run can level off above 10$^6$ kg.
- The run stops at the first step whose solve would see oxygen at or below the stop value. That solve does not run; the output ends on the row before the step.
- A step without a solve does not stop the run: a crystallised or desiccated mantle, or a closed lid seal.
- A run can be resumed after status 19; [Resuming a run that stopped with status 19](../How-to/usage_running.md#resuming-a-run-that-stopped-with-status-19) gives the steps.
- When none of H, C, N and S is left above the mass threshold in the mass that the solve sees, the run does not stop with status 19:
    - The escape step that takes the last of them below the threshold also takes oxygen to its unreachable mass, recorded in `O_kg_floor_deleted`. A later step skips the solve.
    - Oxygen still above its unreachable mass leaves at desiccation once escape explains the lost mass, recorded in `M_desiccated`. This happens after a step with the floor off, or in a run that starts with every budget below `outgas.mass_thresh`.
    - Noble gases above 1000 mol are then the whole atmosphere ([When only noble gases are left](model.md#when-only-noble-gases-are-left)).
- Each step whose solve runs with the oxygen it sees at or below the mass threshold logs one line with the derived offset and its change.
- The escape step that takes `O_kg_total` below the mass threshold logs one warning with what escape knows on that step: whether the escape floor is on, the oxygen it deleted, and the oxygen mass that a solve would see against the stop value. It does not say whether a solve follows: the lid seal can open and the solve run, and a crystallised mantle or a desiccated planet skips the solve.
- A warning at the end of the run gives the number of trace-oxygen rows and the lowest offset. It compares the whole oxygen total of each row, not the oxygen that the solve sees, with the mass threshold of the solve on that row.
- atmodeller 2.1.1 solves the Earth-mass state above down to 1.5 kg of oxygen. It solves a 10 Earth-mass state down to 3 kg, but not at 1.5 kg. So the stop value of 10$^6$ kg is more than 10$^5$ times the lowest oxygen mass that solves.

## From species to elements

**Question.** When the code moves the mass of a molecule from one reservoir to another, how does it move the element masses with it?

**Short answer.** It splits each molecule's mass over its elements by their share of the molecule's molar mass. Trapping and the lid seal use this split (`element_masses_from_species` in `proteus.outgas.common`) for the species they bury or hold.

For an element $e$ with $n_e$ atoms in a molecule, the share $f_e$ of the molecule's mass that is element $e$ is

$$
f_e = \frac{n_e\, m_e}{\sum_i n_i\, m_i},
$$

where $n_i$ is the number of atoms of element $i$ in the molecule, $m_i$ is the molar mass of element $i$ \[kg mol$^{-1}$\], and the sum runs over every element of the molecule.

**Example.** For water, $f_\mathrm{O} = 0.88809$ and $f_\mathrm{H} = 0.11191$. So 1 kg of dissolved water adds 0.888 kg to `O_kg_liquid` and 0.112 kg to `H_kg_liquid`.

The shares of one molecule always add up to 1, so the split conserves mass for any table of molar masses.

CALLIOPE and atmodeller give their own element masses. The atmodeller module takes the element masses of the gas, the melt and the condensates from the element tables that atmodeller returns, and writes them to `{e}_kg_atm`, `{e}_kg_liquid` and `{e}_kg_condensed`. It does not write `{e}_kg_total` for H, C, N or S: the escape step keeps those totals up to date. Oxygen is the exception described above.

**Where this is checked.** [Element budgets close on real solves](../Validation/outgas/atmodeller.md#element-budgets-close-on-real-solves) checks that the element masses that atmodeller returns sum to the budget. No validation case checks `element_masses_from_species` itself.

## Hydrogen dissolved in the melt

**Question.** Does the magma ocean dissolve hydrogen gas (H$_2$)?

**Short answer.** With CALLIOPE not by default. The setting `outgas.calliope.solubility_H2` names a law that dissolves H$_2$ in the melt. On a hydrogen-rich planet this can lower the surface pressure by more than half and leave a more oxidised gas. [Hydrogen dissolved in the melt](h2_melt.md) explains the laws, their effect and their limits.

**Where this is checked.** [Validation: hydrogen dissolved in the melt](../Validation/outgas/h2_melt.md).

## Hydrogen and silicate melt: the binodal

**Question.** Hot hydrogen and silicate melt can mix completely. Does PROTEUS include that?

**Short answer.** The solubility law `"basalt_gilmore26"` of the [melt laws](h2_melt.md) includes the pressure and temperature where they mix. PROTEUS also has a separate model of this mixing, and it is not used in a run. The config loader rejects both switches for it: `outgas.h2_binodal = true` and `interior_struct.zalmoxis.global_miscibility = true` ([config](../Reference/config/interior.md#zalmoxis-interior_structzalmoxis)). The rest of this section describes the code that these switches would use.

H$_2$ and silicate melt are **miscible** when they form 1 phase. Where they separate into a hydrogen-rich gas and a silicate melt, they are immiscible. The line in pressure and temperature where they separate is the **binodal**.

Rogers et al. (2025)[^cite-rogers2025] compute the binodal for H$_2$ and MgSiO$_3$, which stands in for the silicate melt. In their sub-Neptune models, the 2 are miscible above about 4000 K. In the code, the binodal temperature depends on the pressure and on the H$_2$ mass fraction.

With `outgas.h2_binodal = true`, `apply_binodal_h2` would replace the H$_2$ split of the chemistry solver. It takes the fraction $\sigma$ of H$_2$ that dissolves in the melt from the binodal model of the Zalmoxis interior-structure module ([Model description](model.md#interior-structure-zalmoxis)). The inputs are the surface pressure, the magma temperature and the H$_2$ mass fraction. The dissolved mass is $\sigma$ times the total H$_2$ mass, and the rest stays in the atmosphere:

$$
M_\mathrm{H_2,\,melt} = \sigma\, M_\mathrm{H_2,\,total}, \qquad M_\mathrm{H_2,\,atm} = (1-\sigma)\, M_\mathrm{H_2,\,total},
$$

where $M$ is a mass \[kg\] and $M_\mathrm{H_2,\,total}$ is the H$_2$ in the melt and the atmosphere together. $\sigma$ is between 0 (immiscible, all H$_2$ in the atmosphere) and 1 (all H$_2$ in the melt).

**Where this is checked.** [H2-MgSiO3 binodal](../Validation/outgas/binodal.md). That page covers the H$_2$ reservoir bookkeeping of this function. No case compares the split with Rogers et al.

## Rock vapour from the melt surface

**Question.** A very hot magma ocean also evaporates rock. How does that vapour enter the atmosphere?

**Short answer.** With `outgas.vapourise = true`, the LavAtmos code of van Buchem et al. (2023)[^cite-vanbuchem2023] computes the vapour above the melt after the volatile solve, and adds it to the atmosphere.

LavAtmos computes the vapour that is in equilibrium with the melt surface. FastChem, a separate gas-chemistry package, then combines it with the volatile gas.

The inputs are:

- the surface temperature, $\max(T_\mathrm{min}, T_\mathrm{magma})$ \[K\], with $T_\mathrm{min}$ = `outgas.lavatmos.T_min` and $T_\mathrm{magma}$ the magma surface temperature from the interior;
- the volatile surface pressure from the chemistry solve \[bar\];
- the number (mole) fractions of the volatile elements in the atmosphere;
- the melt composition file `outgas.lavatmos.melt_comp_name`.

To turn masses into number fractions, the code needs the molar mass of each species. It sums the atomic masses of the formula and gives the result in g mol$^{-1}$, the unit that FastChem and LavAtmos use. For SiO$_2$ this is 60.083 g mol$^{-1}$.

The vapour step runs on the normal path, after the chemistry solve, and on the desiccated path. It is skipped when $\Phi$ is at the solid limit `params.stop.solid.phi_crit` or below.

Rock vapour enters the atmosphere without being taken from the mantle. So with `outgas.vapourise = true`, whole-planet mass is not conserved; see [Model description](model.md#whole-planet-mass-is-not-conserved-when-vapourisation-is-enabled).

**Where this is checked.** [Rock-vapour molar masses](../Validation/outgas/lavatmos.md).

## Volatile trapping in the freezing mantle

**Question.** When the magma ocean freezes, how much of its dissolved water and gas stays in the solid mantle instead of reaching the atmosphere?

**Short answer.** Each kilogram of frozen mantle keeps some volatiles: a little inside the crystals, and all of those in the melt that stays between the crystals (the **pore melt**). With `outgas.trap_mode = "front"`, the code computes the pore melt from how fast melt drains out of the freezing mush layer, the **freezing front**. With `"layers"`, every node of the interior mesh drains its own pore melt (see [Layer drainage node by node](#layer-drainage-node-by-node)). With `"none"`, the default, nothing is trapped.

### How to turn trapping on and read the result

Trapping needs the Aragog interior solver, because only Aragog gives the radial profiles that the freezing front and the layer drainage need:

```toml
[interior_energetics]
module = "aragog"

[outgas]
trap_mode = "front"
```

Trapping compares each step with the step before it. So it does nothing in the initialisation stage, when the output has no earlier row, or when the time is 0. The first step after the initialisation stage compares with the last initialisation row, and it can trap; nothing is trapped when no mass froze.

These output columns show what trapping did ([full list](../Reference/output.md#solid-phase-volatile-trapping)):

- `trap_kg_step` \[kg\]: the net volatile mass moved from the melt into the solid in this step; negative when trapping returned more than it took.
- `trap_kg_returned` \[kg\]: the volatile mass trapping returned to the melt in this step, by a remelt or, in `"layers"`, by drainage.
- `trap_kg_cumulative` \[kg\]: the net mass trapped since the start of the run.
- `{sp}_kg_trapped` and `{e}_kg_trapped` \[kg\]: the mass of each species and of each element that is trapped at the end of the step.
- `trap_F_tl` \[1\]: the trapped melt fraction of the step, $F_\mathrm{tl}$ below.
- `trap_branch`: which path the step took (see [When the front cannot be integrated](#when-the-front-cannot-be-integrated)).
- `trap_tau_D`, `trap_tau_s` and `trap_t_res` \[yr\]: the 2 timescales and the residence time of the drainage section. The equations below use seconds; the output gives years. These columns show why a step took branch 1 or 2. On branch 3 they are not computed (NaN).
- `trap_L_front` \[m\]: the front thickness.

The other trapping inputs, such as `outgas.D_const_<species>` and `outgas.trap_phi_min`, are in the [config reference](../Reference/config/escape_outgas.md#outgassing-outgas).

### The trapping rule

In one step, the mantle mass $\Delta M$ \[kg\] freezes. The code gets it from the drop of the melt fraction: $\Delta M = M_\mathrm{mantle}\,(\Phi_{n-1} - \Phi_n)$, where $M_\mathrm{mantle}$ is the mantle mass \[kg\] and the index $n$ counts the steps.

Each volatile species $Z$ then locks the mass $\Delta m_Z$ \[kg\] in that frozen mantle, as in Eq. 6 of Sim et al. (2024)[^cite-sim2024]:

$$
\Delta m_Z = \left[(1 - F_\mathrm{tl})\, D_Z + F_\mathrm{tl}\right] C_Z\, \Delta M.
$$

The symbols are:

- $C_Z$: the mass fraction of $Z$ in the melt \[1\], from the last chemistry solve.
- $D_Z$: the crystal/melt partition coefficient \[1\]. It is the mass fraction of $Z$ in the crystals divided by that in the melt, set by `outgas.D_const_<species>`.
- $F_\mathrm{tl}$: the trapped melt fraction \[1\]. It is the mass fraction of the frozen mantle that is pore melt.

The bracket is the effective partition coefficient. If $F_\mathrm{tl} = 0$, it is $D_Z$: only the crystals take up the volatile. If $F_\mathrm{tl} = 1$, it is 1: the frozen mass takes the volatile at the melt concentration, as if it were all melt.

The default $D_Z$ is 0.0017 for H$_2$O and 0 for every other species. A species with $D_Z = 0$, such as CO$_2$ or a noble gas, is locked only with the pore melt. For water, the pore melt locks more than the crystals when $F_\mathrm{tl}$ is above about 0.0017.

**Example.** Take water at $C_Z = 10^{-3}$ (1000 ppm by mass), with $D_Z = 0.0017$ and $F_\mathrm{tl} = 0.02$. Let $2\times10^{23}$ kg of mantle freeze. The bracket is 0.021666, so $4.33\times10^{18}$ kg of water is locked. Of this, the pore melt locks $4.0\times10^{18}$ kg and the crystals take up $3.3\times10^{17}$ kg.

The trapped mass moves from `{sp}_kg_liquid` to `{sp}_kg_solid`, and `{sp}_kg_trapped` records it. The element reservoirs move with it, by the split of the [species-to-element section](#from-species-to-elements). The element totals do not change.

Trapped mass cannot escape or outgas: the escape step and the desiccation check do not count it. The mass a step traps of a species is never more than the mass that the melt holds.

**Where this is checked.** [Solid-phase volatile trapping](../Validation/outgas/trapping.md).

## Melt drainage across the freezing front

**Question.** How much melt is still in the pores when a layer of crystals has frozen?

**Short answer.** Melt leaves the freezing layer only if 2 things happen. The melt must flow out through the pores, and the crystal framework must deform to close the pores. The slower of the 2 sets the rate. The melt that is left when the layer is fully frozen gives $F_\mathrm{tl}$.

### Terms for this section

- **Mush**: a mix of crystals and melt.
- **Matrix**: the connected framework of crystals in a mush.
- **Freezing front**: the layer of mush between the magma ocean above and the solid, nearly melt-free mantle below. The code uses "front" for this layer.
- **Porosity** $\phi$: the volume fraction of melt in the mush \[1\]. It is a volume fraction, while the melt fraction $\Phi$ is a mass fraction.
- **Permeability** $k$: how easily melt flows through the pores \[m$^2$\].
- **Percolation (Darcy flow)**: the flow of melt through the pores of the matrix. The output reference calls branch 1 "Darcy" after it.
- **Parcel**: a small piece of mush. As the front moves up, a parcel enters the front at the top and leaves it at the base.
- **Mesh and nodes**: the radial grid of the interior solver, and its cells (see [Terms used on this page](#terms-used-on-this-page)).
- **Critical melt fraction** $\Phi_c$: `interior_energetics.rfront_loc` (default 0.4), the melt fraction at the centre of the transition where the interior solver changes the mantle from melt-like to solid-like flow (see [The rheological transition](model.md#the-rheological-transition)). It is not the solid limit `params.stop.solid.phi_crit`.

### Where the front is

The code finds the front on the interior mesh (`locate_front`):

- **Top**: where the local melt fraction of the interior solver falls below $\Phi_c$. So trapping and the interior use the same transition.
- **Base**: where the porosity falls below `outgas.trap_phi_min` (default 0.01). If the lowest node is still porous, the core-mantle boundary is the base.

The interior solver gives a local melt fraction for each node, and the top uses it directly.

The code also computes a porosity for each node from the densities \[kg m$^{-3}$\] of the mush $\rho$, the solid $\rho_s$ and the melt $\rho_l$: $\phi = (\rho_s - \rho)/(\rho_s - \rho_l)$. The base uses this porosity. The porosity of the top node is where the drainage equation starts.

### The 2 timescales

The **percolation time** $\tau_D$ is how long melt takes to flow through a front of thickness $L$ \[m\]:

$$
\tau_D = \frac{L}{w_D}, \qquad w_D = \frac{|\Delta\rho|\, g\, F(\phi)}{\eta_\mathrm{melt}}.
$$

Here $w_D$ is the percolation speed \[m s$^{-1}$\] and $\Delta\rho$ is the solid density minus the melt density \[kg m$^{-3}$\], averaged over the front. $g$ is the gravity \[m s$^{-2}$\] from the interior solver, and $\eta_\mathrm{melt}$ is the melt viscosity \[Pa s\] (`interior_energetics.melt_viscosity`, see [The viscosity of the melt](model.md#the-viscosity-of-the-melt)). With the law `"mgsio3"` the viscosity differs from node to node: the front takes the harmonic mean over its nodes, because the speed goes with $1/\eta_\mathrm{melt}$, and in the layer scheme each node takes its own value. Both use the state at the end of the step. If the layer cools rapidly during a step, the viscosity at the end can overestimate the resistance to drainage earlier in the step. Compare runs with shorter steps to measure this effect. $F(\phi)$ \[m$^2$\] is the mobility: the permeability $k$ divided by the porosity, as on the [drainage Validation page](../Validation/outgas/compaction.md).

$F(\phi)$ is the same law that Aragog uses for the separation of melt and solid, from Bower et al. (2018)[^cite-bower2018]. It has 3 regimes: Blake-Kozeny-Carman flow at low porosity, Rumpf-Gupte flow at middle porosity and Stokes settling of single grains at high porosity. The Validation page gives the formula of each.

$F$ grows with the square of the grain size, `interior_energetics.grain_size` \[m\]. With the default buoyancy setting, it rises with $\phi$ and then levels off at the Stokes value $2a^2/9$, with $a$ the grain size.

That buoyancy setting is `interior_energetics.aragog.separation_buoyancy`. With the default, `"mixture"`, the buoyancy of the melt is taken against the mush, which adds a factor $1 - \phi$ to the 2 porous-flow regimes. With `"solid"` it is taken against the solid.

The **matrix time** $\tau_s$ is how long the matrix takes to deform and close the pores:

$$
\tau_s = \frac{\mu_s}{|\Delta\rho|\, g\, L},
$$

where $\mu_s$ is the viscosity of the crystal matrix \[Pa s\].

By default $\mu_s$ comes from the interior solver: it is the viscosity Aragog gives each node, the blend of the solid and melt viscosities described in [The rheological transition](model.md#the-rheological-transition). The matrix therefore weakens with melt as the solver's own does, and no separate factor $\exp(-\alpha\phi)$ is applied; the blend's own slope in melt volume fraction lies between the laboratory values of $\alpha$. With the defaults (solid $10^{22}$ Pa s, melt $10^{2}$ Pa s, `rfront_loc` 0.4, `rfront_wid` 0.2), $\mu_s$ is about $10^{12}$ Pa s at the top of the mush, where the melt fraction is 0.4, $4\times10^{16}$ Pa s at 0.3 and $4\times10^{19}$ Pa s at 0.2. With `interior_energetics.aragog.rheology.enabled = true`, the solid end of the blend is the diffusion-creep viscosity, which changes from node to node.

The front scheme takes one value for the whole front, the harmonic mean of the node viscosities $\mu(r)$ weighted by thickness:

$$
\mu_s = \frac{r_\mathrm{top} - r_\mathrm{base}}{\int_{r_\mathrm{base}}^{r_\mathrm{top}} \mathrm{d}r / \mu(r)},
$$

with $1/\mu$ linear in radius between the cell centres, where the solver gives its viscosity, and the end cells' values held in the half cells at the core-mantle boundary and the surface. A parcel crosses the front at a constant speed, so it spends the same time at every depth. Where the matrix limits the drainage, the logarithm of its porosity then falls in proportion to the mean of $1/\mu$ over the front, and this $\mu_s$ gives the same fall. The weakest parts of the front count most.

Set `outgas.trap_mush_log10visc` above 0 to use one value of your own instead.

### The drainage equation

A parcel takes the **residence time** $t_\mathrm{res} = L / v_f$ to cross the front. Here $v_f$ is the speed at which the front rises \[m s$^{-1}$\], from the mass $\Delta M$ that froze in the step.

While the parcel crosses the front, its porosity falls with the time $t$ \[s\]. The slower of the 2 processes sets the rate:

$$
\frac{d\phi}{dt} = -\frac{\phi}{\max(\tau_D(\phi),\ \tau_s)}.
$$

The code integrates this from the porosity at the top of the front, over the time $t_\mathrm{res}$ (`drainage_integral`). The porosity $f$ at the end is the trapped melt as a volume fraction. The code then turns it into the mass fraction that the trapping rule uses (`volume_to_mass_fraction`):

$$
F_\mathrm{tl} = \frac{\rho_l\, f}{\rho_l\, f + \rho_s\,(1 - f)}.
$$

**Example.** Take the Mars-like front of the [drainage Validation case](../Validation/outgas/compaction.md). It is 60 km thick, with $\Delta\rho = 330$ kg m$^{-3}$ and $g = 3.711$ m s$^{-2}$, and a parcel enters it at $\phi = 0.3$. Use 1 mm grains, a melt viscosity of 100 Pa s and a matrix viscosity of $10^{20}$ Pa s. For the mass fraction, take melt and solid densities of 2800 and 3130 kg m$^{-3}$.

| Front speed | $t_\mathrm{res}$ | $\tau_D$ at entry | $\tau_s$ | Trapped melt, volume fraction | $F_\mathrm{tl}$ (mass fraction) |
|---|---|---|---|---|---|
| 70 cm yr$^{-1}$ | $8.6\times10^4$ yr | $7.0\times10^4$ yr | $4.3\times10^4$ yr | 0.194 | 0.177 |
| 5 cm yr$^{-1}$ | $1.2\times10^6$ yr | $7.0\times10^4$ yr | $4.3\times10^4$ yr | 0.109 | 0.099 |

A slower front gives the melt more time to drain, so it traps less.

$\tau_D$ grows as $\phi$ falls, so here $\tau_D$ is longer than $\tau_s$ during the whole crossing. Percolation therefore limits the drainage, and the code records `trap_branch` = 1.

$\tau_s$ is proportional to $\mu_s$, and it equals $\tau_D$ at entry when $\mu_s$ is about $1.6\times10^{20}$ Pa s. Above that value, the code records branch 2 (matrix-limited). The trapped melt then changes slowly at first: at $1.8\times10^{20}$ Pa s it is still 0.194 for the fast front. At $10^{21}$ Pa s it is 0.246. A lower mush viscosity gives the result of the table.

### When the front cannot be integrated

The code does not integrate a front that the mesh cannot resolve. Then it uses an upper bound for $F_\mathrm{tl}$: the porosity at the top of the front, turned into a mass fraction and capped at $\Phi_c$. This happens when:

- the front spans fewer than `outgas.trap_n_front_min` nodes (default 3);
- the front is thicker than `outgas.trap_max_front_fraction` times the mantle thickness (the default, 1, sets no limit);
- the mush is split into 2 or more porous layers with solid between them;
- the front reaches the top node of the mesh, at the surface;
- the front has no positive thickness;
- the melt is denser than the solid somewhere in the front;
- the front speed is zero.

Each such step logs a warning with the cause. The column `trap_branch` records the path of every step:

| `trap_branch` | Name in the output reference | Meaning |
|---|---|---|
| 0 | no front | no front this step; a freezing step still locks at $D_Z$ |
| 1 | Darcy | drained, limited by percolation at the top of the front |
| 2 | matrix | drained, limited by matrix deformation at the top of the front |
| 3 | guard | upper bound, the front could not be integrated |
| 6 | no interior state | the interior profiles were missing; the step locks at $D_Z$ alone and logs a warning |
| 7 | remelting | the step returns trapped mass to the melt; a diagnostic, since escape and desiccation read `trap_kg_returned` |

The code does not use the values 4 and 5.

**Where this is checked.** [Melt drainage across the freezing front](../Validation/outgas/compaction.md).

## Layer drainage node by node

**Question.** Can the pore melt drain through the whole mush, instead of across one front in one step?

**Short answer.** Yes, with `outgas.trap_mode = "layers"`. Every node of the Aragog mesh that is in the mush keeps its own pore melt from step to step. The melt drains up into the node above, and a node keeps what it still holds when it freezes. The layer scheme needs no front, front speed or residence time. The integration, the bookkeeping, the resume, the output columns and the limits are on [Layer trapping details](../Reference/layer_trapping.md).

### Phase states

Each node is classified at every step from its melt fraction $x$ and the melt volume fraction $\phi = x\rho_s / (x\rho_s + (1 - x)\rho_l)$. Here $\rho_s$ and $\rho_l$ \[kg m$^{-3}$\] are the solid and melt densities at the phase boundaries:

- **liquid**: $x \ge \Phi_c$ (`interior_energetics.rfront_loc`), part of the magma ocean;
- **mush**: $x < \Phi_c$ and $\phi >$ `outgas.trap_phi_min`, so the pore melt leaves only by drainage;
- **solid**: $\phi \le$ `outgas.trap_phi_min`; the pore melt left in the node is locked.

A contiguous set of nodes in one phase state is a liquid, mush or solid layer. A node that enters the mush from above starts with the pore melt of the transition, whose mass fraction is exactly $\Phi_c$, and drains from the time it crosses the transition, interpolated within the coupling step.

### Drainage

PROTEUS calculates the upward melt flux through open mush only. Permeability limits how much melt can pass through each node, while compaction and inflow from below limit the supply. The [matrix time](../Reference/layer_trapping.md#percolation-and-compaction) depends on the depth of each node centre below the top of its mush layer.

The pore melt $\psi$ of a node changes by drainage, and by crystallisation where the solver's porosity falls below it. Take the nodes of a mush layer, counted from its base. The melt volume flux \[m$^3$ s$^{-1}$\] out of the top of node $k$ is

$$
q_k = \min\left(A_k\,\psi_k\,w_D(\psi_k),\; q_{k-1} + \frac{\psi_k V_k}{\tau_{s,k}}\right), \qquad q_\mathrm{base} = 0 .
$$

$A_k$ \[m$^2$\] is the area of the node's upper face and $V_k$ \[m$^3$\] its volume. $w_D$ is the percolation speed of the front scheme at the node's own density contrast and gravity. $\tau_{s,k} = \mu_{s,k} / (|\Delta\rho|\,g\,d_k)$ is the matrix time at depth $d_k$ \[m\], with $\mu_{s,k}$ the solver's blended viscosity at the node itself. The first term is the most the permeability passes. The second is the melt that compaction of the node and of the nodes below it supplies.

A single node with $L = V/A$ follows the front scheme's drainage equation exactly on the percolation branch. On the matrix branch it does not: its matrix time uses the depth of its centre, $L/2$, so at the same viscosity it is twice the front's $\mu_s / (|\Delta\rho|\,g\,L)$.

The solver's own porosity of the node bounds its pore melt, taken linear in time between its values at the start and the end of the step. Pore melt beyond it crystallises in place and stays crystalline: when drainage later lowers the pore melt below the bound, those crystals do not melt back into it. A node receives from below no more than it passes on plus its free pore space, its solver porosity less its pore melt, so no node fills beyond the melt the solver gives it.

**Example.** A node holds $\psi = 0.3$ while its solver porosity is 0.1. The 0.2 beyond it crystallises. Its crystals keep $D_Z$ times the concentration of the melt they grow from, and the 0.1 of melt left carries the rest of the volatiles, at almost three times the concentration. Drained for long enough, the node keeps the crystals' share alone, $0.2\,D_Z$ of its volatiles per unit of the concentration.

### Why can a thin cell need a shorter step?

Each node represents a mantle cell. For the same surface area, a thinner cell has less volume. The same inflow from below therefore raises its pore-melt fraction faster. As the pores fill, the permeability rises and melt can leave the node faster.

The drainage scheme divides the time between calls to the interior model into sub-steps. It estimates the volume of pore melt at the end of each sub-step and uses this trial volume to calculate the outflow again. If that outflow would remove more than 20 % of the trial volume at the default settings, the scheme retries with a [shorter sub-step](../Reference/layer_trapping.md#sub-steps).

This test limits outflow only. Rapid inflow can fill a nearly empty node before the scheme updates the permeability. The amount that drains can then have a large relative error. A negative volume beyond rounding stops the run. If a drainage call reaches 20 000 attempts before it finishes, the log warns that part of the interval remains undrained.

**Where this is checked.** [Convergence in a thin surface cell](../Validation/outgas/layer_drainage.md#a-thin-surface-cell-converges-with-the-sub-step).

### Volatiles

A node's pore melt leaves contact with the magma ocean when it enters the mush. All the volatiles in it are buried then: $C_Z\,F\,m$ of each species, with $F = \Phi_c$ the melt mass fraction of its pore melt and $m$ \[kg\] the node mass. They move with the melt as it drains. Melt that leaves a mush layer returns its share to the melt reservoir, and what a node holds when it freezes is locked.

Crystals that grow in a liquid node take $D_Z\,C_Z$ of their mass from the ocean. Crystals that grow in the pores of the mush take $D_Z$ times the concentration of the pore melt and pass the rest of its volatiles to the melt left. Water and CO$_2$ hardly enter the crystals, $D_Z$ near 0, so the melt that still drains carries them away. A node that does not drain keeps both, $[(1 - \Phi_c)D_Z + \Phi_c]\,C_Z\,m$ in all. That is the [trapping rule](#the-trapping-rule) at the no-drainage bound $F_\mathrm{tl} = \Phi_c$.

Each step moves the net mass, new burials minus returns, between `{sp}_kg_liquid` and `{sp}_kg_solid`. It uses the same `{sp}_kg_trapped` bookkeeping as the front scheme. A step can therefore return more than it buries.

### Mixing of the mush with the ocean

The rheological transition is not a material boundary: mush and magma ocean exchange material across it, and convective mixing evens out the volatile content that drainage separates. Miyazaki (2026, Eq. 8)[^cite-miyazaki2026] adds a mixing term to the transport of the mass fraction $c$ of each component, with the eddy diffusivity $\kappa_h$ of the heat flux:

$$
\rho\,\frac{\partial c}{\partial t} = \frac{1}{r^2}\frac{\partial}{\partial r}\left(r^2\,\rho\,\kappa_h\,\frac{\partial c}{\partial r}\right) + \text{(percolation term)} .
$$

With `outgas.trap_mixing = true`, the default, each layer step adds this term as a split step after the drainage, the burials and the returns. Here $c = (\text{pore} + \text{crystal}) / m$ is the total mass of a species at a mush node, in its pore melt and in its crystals, over the node mass $m$ \[kg\]. Within each mush layer the nodes mix with each other. The nodes at the ends of the layer also mix with a liquid node next to them. The liquid nodes are the ocean, which the chemistry keeps well mixed at one melt concentration $C_Z$ in the melt mass $M$ \[kg\] of the liquid nodes at the current step. This $M$ can be smaller than the melt the last chemistry solve dissolved into, because nodes freeze in between. A liquid node of melt fraction $x$ holds $C_Z\,[x + D_Z(1 - x)]$. $C_Z$ is solved together with the mush over the step, from $M\,(C_Z' - C_Z) = -U_Z$ for the net uptake $U_Z$ \[kg\] of the mush, so what the mush takes up leaves the ocean in the same step. With $C_Z$ held fixed instead, a mush that can hold as much as the ocean takes up the whole ocean in one step and gives it back in the next. The face between two nodes carries the conductance $G = 4\pi r^2 \rho\,\kappa / \Delta r$ \[kg s$^{-1}$\]. Here $\kappa$ \[m$^2$ s$^{-1}$\] is the solver's eddy diffusivity at that face (`eddy_diff_b`), $\rho$ the mean density of the two nodes, and $\Delta r$ \[m\] the distance between their centres. The core-mantle boundary, the surface, and the faces to solid nodes pass nothing, so a solid node's volatiles stay locked.

The step is backward Euler over the coupling step. Each mush layer is tridiagonal for a given $C_Z'$ and $U_Z$ is linear in $C_Z'$, so two solves per layer give $C_Z'$ in closed form. At any step length the step conserves the mass of every species in the mush and the ocean together and keeps every mass non-negative. It starts from what the melt reservoir still holds after the step's other moves, so the mush cannot take up more than that. What a mush layer takes up from the ocean counts as buried, and what it gives off counts as returned, each layer on its own. A return therefore shows also when another layer takes up more in the same step. A layer with no liquid neighbour only evens out and exchanges nothing.

A node shares the change of its total between its pore and crystal stores in proportion to what each held, so mixing leaves the split between crystals and pore melt at that node as it was. Between nodes, mixing does move volatiles from crystals into pore melt. The mass that leaves a node comes from its crystals too, and it joins the pore melt of the next node in the share that node holds there. Drainage can then carry it away.

**Example.** A mush layer 500 km thick mixes over the time $L^2/\kappa$. That is about $8 \times 10^{3}$ yr at $\kappa = 1$ m$^2$ s$^{-1}$, against about 30 yr at the 250 m$^2$ s$^{-1}$ that Miyazaki (2026) gives for the mush.

**Limits.** Aragog's `eddy_diff` is its thermal eddy diffusivity: the mixing-length value, with the numerical floor `interior_energetics.kappah_floor` (10 m$^2$ s$^{-1}$ by default, times a tanh weight in the melt fraction) as a lower bound where $\mathrm{d}S/\mathrm{d}r$ is below the convective threshold. Aragog also computes a chemical eddy diffusivity without the floor, scaled by `interior_energetics.eddy_diffusivity_chemical`, but it does not export it, so the mush mixes at the thermal value. When the mixing time of a layer is short against the coupling step, the mush ends each step close to the ocean's mass fraction, and its crystals lock that bulk content as they freeze. With `trap_mixing = false`, drainage alone moves the buried volatiles, as before.

The pore melt has no solubility limit. Mixing and crystallisation can raise its volatile content above what the melt can dissolve at the pressure of the node, and no bubbles form. This matters for very wet planets, where the mush can then trap more than real melt would hold.

Sinking crystals can suppress the convection that does the mixing. Convection has to spend energy to keep the crystals in suspension, and a layer whose crystal content increases with depth is stable against overturning (Solomatov 2015, Eqs. 38 and 47)[^cite-solomatov2015]. The eddy diffusivity does not include this effect, so the scheme can mix the mush too fast.

**Where this is checked.** [Mixing of the mush with the ocean](../Validation/outgas/layer_mixing.md).

### The chemistry sees the ocean melt

The pore melt of the mush and solid nodes is cut off from the ocean. So with `"layers"` the chemistry solver dissolves volatiles into the melt of the liquid nodes alone. For the length of the solve, `Phi_global` reads `trap_Phi_ocean`: the liquid nodes' share of the melt times the global melt fraction. It is restored after the solve, and the next step takes its melt concentration on that same ocean melt.

**Where this is checked.** [Pore-melt drainage of the layer scheme](../Validation/outgas/layer_drainage.md), [Per-node record of the layer scheme](../Validation/outgas/node_record.md) and [Layer trapping step](../Validation/outgas/layer_trapping.md).

## Remelting and the burial ledger

**Question.** If the mantle melts again, which locked volatiles come back to the melt?

**Short answer.** In the `"front"` mode, the solid that froze last is the first to melt. So a remelt returns the mass that was locked most recently. The `"layers"` mode decides remelting per node instead (see [Remelting node by node](../Reference/layer_trapping.md#remelting-node-by-node)).

The **burial ledger** stores the mass locked in each step as an entry. Each entry has 2 melt fractions: $\Phi$ before the step and $\Phi$ after it.

When $\Phi$ rises to a higher value, the code returns the mass of each entry whose melt fractions are below that value (`remelt_to`). An entry that the higher value cuts in 2 returns the remelted share of its mass.

**Example.** The mantle freezes from $\Phi = 1$ to 0.7 and locks 3 kg. Then it freezes from 0.7 to 0.5 and locks 2 kg. Then it remelts to $\Phi = 0.6$. That remelts half of the second entry, so 1 kg returns to the melt. The first entry and the other half of the second entry stay locked.

At each remelt, the code builds the ledger from the output columns `Phi_global` and `{sp}_kg_trapped`, so a resumed run has the same ledger.

If the history does not account for all of the trapped mass, the rest returns in proportion to the share of the solid that remelted. With the step index $n$, that share is $(\Phi_n - \Phi_{n-1})/(1 - \Phi_{n-1})$.

**Where this is checked.** [Burial ledger for remelting](../Validation/outgas/burial_ledger.md).

## Volatiles held under a closed crust

**Question.** When a crust closes over the magma ocean, can the volatiles dissolved in the melt still reach the atmosphere?

**Short answer.** With `outgas.lid_seal.enabled = true`, a crust that is thick enough holds the dissolved volatiles in the melt below it: this is the **seal**. While the seal holds, the chemistry is frozen. The held volatiles reach the atmosphere only by a slow leak, which stops at the floor: the mass the melt can hold at the pressure of the atmosphere. [Volatiles held under a closed crust](lid_seal.md) explains when the seal closes and opens, the leak and its floor, and their limits.

**Where this is checked.** [Volatiles under a closed crust](../Validation/outgas/lid_seal.md).

## Limits of the trapping inputs

**Question.** Which values can the trapping inputs take?

**Short answer.** The config loader checks each limit below. A value outside a limit stops the load with an error.

- `outgas.trap_mode`: `"none"`, `"front"` or `"layers"`. `"front"` and `"layers"` need `interior_energetics.module = "aragog"`.
- `outgas.trap_phi_min`: above 0 and below 1.
- `outgas.trap_n_front_min`: 2 or more.
- `outgas.trap_max_front_fraction`: above 0 and at most 1.
- `outgas.D_const_<species>`: 0 or more.
- `interior_energetics.rfront_loc`: above 0 and below 1.
- `interior_energetics.grain_size`: above 0 \[m\].
- `outgas.trap_mush_log10visc`: log10 of the matrix viscosity in Pa s. It has no limit. Set it above 0 to give your own value for every node. The default, -1, and any value of 0 or below take the blended viscosity of the interior solver at each node; without one, the step uses `interior_energetics.solid_log10visc`.

During a run, an $F_\mathrm{tl}$ outside 0 to 1 stops the run with an error. A front that the mesh cannot resolve gives a warning and an upper bound, not an error; see [When the front cannot be integrated](#when-the-front-cannot-be-integrated).

**Where this is checked.** No Validation case covers these limits.

[^cite-dasgupta2022]: R. Dasgupta, E. Falksen, A. Pal, C. Sun, *[The fate of nitrogen during parent body partial melting and accretion of the inner solar system bodies at reducing conditions](https://doi.org/10.1016/j.gca.2022.09.012)*, Geochimica et Cosmochimica Acta, 336, 291-307, 2022. [SciX](https://scixplorer.org/abs/2022GeCoA.336..291D/abstract).
[^cite-boulliung2023]: J. Boulliung, B. J. Wood, *[Sulfur oxidation state and solubility in silicate melts](https://doi.org/10.1007/s00410-023-02033-9)*, Contributions to Mineralogy and Petrology, 178, 56, 2023. [SciX](https://scixplorer.org/abs/2023CoMP..178...56B/abstract).
[^cite-rogers2025]: J. G. Rogers, E. D. Young, H. E. Schlichting, *[Redefining interiors and envelopes: hydrogen-silicate miscibility and its consequences for the structure and evolution of sub-Neptunes](https://doi.org/10.1093/mnras/staf1940)*, Monthly Notices of the Royal Astronomical Society, 544, 3496-3511, 2025. [SciX](https://scixplorer.org/abs/2025MNRAS.544.3496R/abstract).
[^cite-sim2024]: S. J. Sim, M. M. Hirschmann, S. Hier-Majumder, *[Volatile and Trace Element Storage in a Crystallizing Martian Magma Ocean](https://doi.org/10.1029/2024je008346)*, Journal of Geophysical Research: Planets, 129, e2024JE008346, 2024. [SciX](https://scixplorer.org/abs/2024JGRE..12908346S/abstract).
[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49-62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
[^cite-vanbuchem2023]: C. P. A. van Buchem, Y. Miguel, M. Zilinskas, W. van Westrenen, *[LavAtmos: An open-source chemical equilibrium vaporization code for lava worlds](https://doi.org/10.1111/maps.13994)*, Meteoritics & Planetary Science, 58, 1149-1161, 2023. [SciX](https://scixplorer.org/abs/2023M%26PS...58.1149V/abstract).
[^cite-miyazaki2026]: Y. Miyazaki, *[Rapid solidification of the mushy magma ocean traps water in the mantle and suppresses chemical fractionation](https://arxiv.org/abs/2612.07971)*, arXiv:2612.07971, 2026.
[^cite-solomatov2015]: V. Solomatov, *[Magma Oceans and Primordial Mantle Differentiation](https://doi.org/10.1016/B978-0-444-53802-4.00155-X)*, Treatise on Geophysics (Second Edition), 9, 81-104, 2015.
[^cite-deng2020]: J. Deng, Z. Du, B. B. Karki, D. B. Ghosh, K. K. M. Lee, *[A magma ocean origin to divergent redox evolutions of rocky planetary bodies and early atmospheres](https://doi.org/10.1038/s41467-020-15757-0)*, Nature Communications, 11, 2007, 2020. [SciX](https://scixplorer.org/abs/2020NatCo..11.2007D/abstract).
