# Core evolution

By default Aragog treats the core as a heat reservoir of fixed heat capacity
below the mantle (`core_bc = "energy_balance"`). The `core_module` boundary
condition replaces that reservoir with an energy budget of the core: secular
cooling along the core adiabat, the latent heat of a growing inner core, the
gravitational energy of the light elements it rejects, and radiogenic heat.
This page explains how to switch it on, what it needs, and which output
columns to read. The last section shows how to follow the freezing of the mantle
on the core, which does not need `core_module`.

The parameters are listed with their types and defaults in the
[interior reference](../Reference/config/interior.md#core-evolution-interior_energeticsaragogcore_module),
and the output columns in the [output reference](../Reference/output.md). The
model, its closure choices and its verification are part of the Aragog
documentation:
[core boundary condition modes](https://proteus-framework.org/aragog/Explanations/core_bc.html)
and
[core module verification](https://proteus-framework.org/aragog/Explanations/core_verification.html).

## How to switch it on

```toml
[interior_struct]
module = "zalmoxis"

[interior_energetics]
module = "aragog"

[interior_energetics.aragog]
core_bc = "core_module"
```

Nothing else is needed. Every key of `[interior_energetics.aragog.core_module]`
has a default, and the defaults describe a core of pure iron. The melting
curve is depressed by the product `depression * light_element_fraction`, and
both factors are 0 by default, so `light_element_fraction` alone changes
nothing. The inner core releases no gravitational energy (`alpha_c = 0`,
`c_light = 0`). Set these keys for a core with light elements.

A config without `core_bc` and without the `core_module` table runs the
default `energy_balance` mode.

## What it needs

- **The Zalmoxis structure.** The density profile of the core is fitted to
  the core mass and the central pressure of the structure solution, which
  only Zalmoxis provides. A config with another structure module is rejected
  when it is read.
- **The entropy equation of state.** The CMB flux of the core model is
  computed with the entropy tables, which
  `interior_energetics.const_properties = true` does not load. A config with
  both is rejected when it is read.
- **A resolved stable layer needs a structure that is solved once.**
  `stratification = true` resolves the outer part of the core as a shell in
  which a stable layer can form. It is experimental. A config that combines it
  with an accretion module, with `solver_method = "radau"`, with structure
  updates (`interior_struct.zalmoxis.update_interval > 0`) or with an initial
  condition other than `planet.temperature_mode = "liquidus_super"` is
  rejected when it is read: a structure update carries the core with its heat
  content, which is not available for a stratified core. The default
  `update_interval = 1e9` keeps the update triggers active, so a stratified
  core needs `update_interval = 0` written in the config.

## Limit the heat flow of a frozen core

A core can freeze completely while the mantle above it still convects. Solid iron moves by slow
creep, so it brings heat to the CMB more slowly than liquid iron. The default ignores this: the
mantle touches iron at the core temperature. Set a heat law for the solid iron to include it:

```toml
[interior_energetics.aragog.core_module]
    solid_creep = "nishihara2023"   # dislocation creep of solid iron
```

`solid_creep = "constant"` with a `solid_viscosity` in Pa s takes 1 viscosity instead, for a test of
how much the result depends on the creep law. Both laws act when the core is within 0.01 K of its
melting temperature at the CMB, or colder. Until then the run follows the run without a law to the
tolerance of the solver. While the law acts and heat flows out of the core, `T_cmb` stays the
temperature of the core below the cold layer and `core_T_top` is the temperature of the iron surface;
their difference is the contrast in the iron. The laws do not work with `stratification = true`.

When the core is only $10^{-5}$ K hotter than the base of the mantle, the derivative of the heat
flux with respect to mantle temperature can have the wrong sign in the Newton matrix even though
heat flows out of the core.
In a 15-year test with constant viscosity that starts 1.99 K below the melting point of iron,
the energy imbalance of the core reaches $2.6 \times 10^{-5}$ of the heat that crosses the CMB.
To allow for the spacing of floating-point numbers, the root solver adds $10^{-14}$ times the
core temperature to its tolerance on the temperature contrast across the iron layer.

[Heat flow through a frozen core](https://proteus-framework.org/aragog/Explanations/core_solid_layer.html)
in the Aragog documentation explains the equations and the limits of the law.

## What happens in a run

### At the start and at a resume

The core temperature is a state of the Aragog solver. It starts at the
temperature of the base of the mantle, so the heat flux through the
core-mantle boundary (CMB) is zero at the start and follows the temperature
contrast between the core and the mantle from then on, positive when the core
is the hotter side. The inner core starts to grow when the core adiabat meets
the melting curve.

With `stratification = true` the flux follows the contrast between the top of
the shell (`core_T_top`) and the base of the mantle, and it is not zero at the
start.

A resumed run reads the core temperature, the entropy gradient at the CMB, the
fitted core profile and, with `stratification = true`, the shell temperatures
from the interior snapshot. A snapshot without a core temperature restarts the
core from `T_cmb` of the resumed row. A resume that changes the core temperature
law (`adiabat_mode`, and with `"power_law"` its exponent or pressure shift) stops,
unless `interior_energetics.aragog.allow_resume_law_change = true`. With
`interior_struct.module = "zalmoxis"` this holds for every `core_bc` and interior module,
because the core temperature table of that structure follows the law. The resume stops
even when no later structure solve reads the table. PROTEUS does not
compare `alpha` and `c_p`, so a change of them gives no message. A change of `c_p` changes
the heat content of the core at the resume; a change of `alpha` does so with `"exact"` only.

### At a structure update

A structure update moves the CMB radius and pressure. Between 2 updates the core keeps
both, also when the mantle follows the weight of the gas
([the gas between 2 structure solves](../Explanations/model.md#the-gas-between-2-structure-solves)).
The update gives
the core nodes of the Zalmoxis structure the temperatures of the Aragog core
adiabat, which goes through the core temperature at the CMB
([the core temperature in the structure solve](../Explanations/model.md#the-core-temperature-in-the-structure-solve)).
With the default `adiabat_mode = "exact"` that adiabat assumes a constant
expansion coefficient and heat capacity; with `"power_law"` it follows
[a pressure law](../Explanations/model.md#how-pressure-sets-the-core-temperature)
fitted to pure liquid iron.
See [the limits of the core temperature table](../Explanations/model.md#limits-of-the-core-temperature-table).

The structure is updated during the run when `interior_struct.zalmoxis.update_interval > 0` (the
default), and once after the start for every initial condition except
`planet.temperature_mode = "liquidus_super"`. The core keeps its mass and its
entropy through an update: the density profile is fitted again to the same
core mass on the new structure, and the core temperature takes the value that
keeps the total entropy of the core, so a core under a rising pressure heats
as an adiabatic body does. With an inner core the pressure change also moves
the melting curve; the entropy of fusion of the mass that freezes or melts at
the update is part of that balance. The gravitational energy of the light
elements that such freezing releases is not put into the core. The change of
the heat content is written to `step_dE_struct_core_J`, on the row of the next
interior solve that is kept. The rule keeps the entropy of the core, while the
evolution in time keeps its energy. With an inner core the two differ: the
column then also holds latent and gravitational energy of the mass that
freezes or melts at the update, which the rule does not put into the core, and
the change of the reference from which each budget counts that energy.

The log gives, for each update, the temperature ratio of the rule and of the
single mass parcels; a warning marks an update where the parcels differ by
more than 1 percent, which means that the fitted profile is far from the old
one compressed. With `adiabat_mode = "power_law"` each parcel has the ratio of the
rule, so this warning does not occur and the parcels do not test the fitted
profile. The profile is fitted to the central pressure of the
structure, whose own core mass can differ from the mass the core keeps; the
log prints both ratios.

### After a giant impact

With an accretion module, a giant impact that re-melts the mantle raises the
core temperature to at least the temperature of the re-melted base (a partial
re-melt never lowers the core temperature and raises it only when the base,
melted or not, is hotter at the new core-mantle boundary pressure), and the
core profile is fitted again to the grown core at the next interior solve. The
heat of that rise is written to `step_dE_impact_core_J`, and the change of the
heat content by the new profile to `step_dE_impact_core_refit_J`, both on the
first kept row after the impact. The step of an impact follows this rule
alone, not the entropy rule of a structure update: the added iron enters at
the core temperature before the impact, and the core is heated neither by the
compression under the grown planet nor by the energy of the iron that sinks
to it.

## When a run stops

Aragog models a core that freezes from the centre outwards. It refuses a state
outside that model with an error that names the state and the core
temperature, and the run ends with the status `Error (Interior model)`:

- the core starts to freeze from the top, or as a solid layer between liquid
  ones (snow), or is frozen in full before growth from the centre has
  started;
- the inner core holds more than 10 percent of the core mass in a core with
  light elements (a depressed melting curve, or `alpha_c * c_light > 0`): the
  light-element content of the outer core is fixed, it is not enriched as the
  inner core grows;
- with `stratification = true`, the inner core reaches the base of the
  resolved shell.

Where the core starts to freeze depends on the temperature law and the melting
curve:

- `"exact"` with the default iron melting curve and the default core fraction:
  the core of a planet of 1 Earth mass freezes from the centre. The cores of
  planets of 2, 3 and 5 Earth masses meet the melting curve first away from the
  centre, so such a run ends when its core starts to freeze.
- `"exact"` with the quadratic curve and its default coefficients: growth starts
  at the centre for 1, 2 and 3 Earth masses, and not for 5.
- `"power_law"` with its default exponent and shift, the default iron melting curve
  and a core of pure iron: the core freezes from the centre in
  planets of 0.5 to 10 Earth masses
  ([checked in Aragog](https://proteus-framework.org/aragog/Validation/core_adiabat.html#where-pure-iron-first-freezes)).
  The law is a fit to liquid iron, and the solid inner core follows the same law.

A run ends with the same status when the structure gives no positive core
mass or central pressure, and when the density profile cannot be fitted to the
core mass and the central pressure, at the start, after a structure update or
after an impact.

## What to read in the output

| Column | Use |
|---|---|
| `T_cmb` | Core temperature: the state of the core that the solver evolves. |
| `T_cmb_node` | Temperature of the base of the mantle at the CMB pressure; `core_T_top - T_cmb_node` is the contrast across the mantle layer at the end of the step, or after an impact at the end of the re-melting. `F_cmb` is the mean of the step, so it does not follow from this contrast alone. |
| `core_T_top` | Temperature at the top of the core: `T_cmb`, or the top cell of the shell with `stratification = true`, or the temperature of the iron surface while a `solid_creep` law acts, from 0.01 K above the melting temperature at the CMB on. |
| `core_r_icb`, `core_regime` | Radius of the inner core and the way the core freezes: 0 fully liquid, 1 from the centre outwards, 4 fully frozen. The codes 2 (from the top) and 3 (snow) do not appear: Aragog ends the run at such a state. |
| `core_dynamo_margin`, `core_B_rms` | Entropy available for a dynamo and an estimate of the field strength. |
| `E_core_residual_frac` | Closure of the core energy ledger: its residual against the summed magnitudes of the CMB heat and of the 3 booked terms. |

Check `E_core_residual_frac` first. The Aragog verification page gives the
values measured in coupled runs and how they depend on
`interior_energetics.rtol`.

The ledger compares the change of the heat content of the core with the heat
that crosses the CMB and with 3 booked terms: the lift and the refit of a
giant impact (`step_dE_impact_core_J`, `step_dE_impact_core_refit_J`) and the
structure updates (`step_dE_struct_core_J`). A booked term is equal to the
jump of the heat content that it explains by construction. The fraction
therefore checks the bookkeeping of those terms and the core heat of the
solver against its CMB flux; it does not check the size of a booked term.

With `core_bc = "energy_balance"` the core has no temperature of its own: its
heat content is `core_C_eff` times the temperature of the CMB basic node, and
the ledger columns `core_C_eff`, `step_dE_core_J`, `step_dE_struct_core_J`,
`step_dE_impact_core_J` and `E_core_residual_frac` are filled. A structure update
carries the mantle entropy by mass parcel onto the new mesh, so the node
temperature changes with the CMB pressure; `step_dE_struct_core_J` books that
change. A giant-impact re-melt also changes the node temperature. The structure
update after the impact books the re-melt and its own change together in
`step_dE_impact_core_J`. Every other column of this
table except `T_cmb` and `T_cmb_node` is zero in every `core_bc` mode other
than `core_module`, and so are the other columns that the
[output reference](../Reference/output.md) marks as computed only with
`core_bc = core_module`. Zero is also a valid value in a `core_module` run (no inner core yet, no field estimate under a
subadiabatic CMB flux), so select runs by their configured `core_bc`, not by
the column values.

## How to follow the freezing of the mantle base

While the lowest mantle cell freezes, the heat flux out of the core changes
fast. An Aragog run writes extra rows and snapshot files in this time, for
`core_bc = "energy_balance"`, `"quasi_steady"`, `"bower2018"` and
`"core_module"`:

```toml
[interior_energetics.aragog]
cmb_transition_levels = 32  # default: a row per 1/32 of the melting interval; 0 = off
```

[Rows while the base of the mantle freezes](../Explanations/coupling_loop.md#rows-while-the-base-of-the-mantle-freezes)
explains the rule, and the tutorial
[Follow the freezing of the mantle on the core](../Tutorials/core_transition.md)
runs an example.

| Column | Use |
|---|---|
| `phi_cmb` | Melt fraction of the lowest mantle cell, at the pressure of the cell centre: 1 above its liquidus, 0 below its solidus. |
| `T_cmb_liquidus`, `T_cmb_solidus` | Liquidus and solidus temperature at the pressure of the core-mantle boundary [K], to compare with `T_cmb` and `T_cmb_node`. |
| `cmb_bed_thickness` | Thickness [m] of the layer above the core in which every cell holds less melt than `interior_energetics.rfront_loc`. |
| `cmb_cut_step_end` | End time [yr] of the step that a melt level cut at this row; 0 on every other row. |

The run sets no time at which the mantle closes off the core, because we know
no source that gives the melt fraction for it. Take the first row at which
`phi_cmb` is below a value that you choose, and test how your result changes
with this value. Use only rows with `T_cmb_liquidus` above 0, which every
Aragog row with entropy tables has. On rows of the other interior modules, and
on rows from a version without these columns, the 5 columns are 0, and a
`phi_cmb` of 0 there does not mean a solid cell.

To compare 2 runs over the freezing, use the rows with
`cmb_cut_step_end` above 0: they have the same melt fractions in both
runs. `F_cmb` on such a row is the mean over the time since the row before.
