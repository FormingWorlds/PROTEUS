# Configuration file

PROTEUS uses [TOML](https://toml.io/en/) to structure its configuration files.
Write numeric settings as numbers. For example, `planet.mass_tot = 1.0` is a number but `"1.0"` is a string.
This page lists all parameters with their types, defaults, and descriptions.
For topic-specific parameter guides, see the **configuration reference** pages:

- [Execution and output](../Reference/config/params.md)
- [Planet and volatiles](../Reference/config/planet.md)
- [Star and orbit](../Reference/config/star_orbit.md)
- [Interior structure and energetics](../Reference/config/interior.md)
- [Atmosphere and chemistry](../Reference/config/atmosphere.md)
- [Escape and outgassing](../Reference/config/escape_outgas.md)
- [Accretion](../Reference/config/accretion.md)
- [Synthetic observations](../Reference/config/observe.md)

For worked examples, see the [Tutorials](../Tutorials/quick_start_dummy.md).

## Defaults and required parameters

**Every parameter has a built-in default.** The defaults are defined in the
configuration schema in
[`src/proteus/config/`](https://github.com/FormingWorlds/PROTEUS/tree/main/src/proteus/config),
so a configuration file only needs to set the parameters whose defaults you
want to change. Empty sections can be omitted entirely. The
[`minimal.toml`](https://github.com/FormingWorlds/PROTEUS/blob/main/input/minimal.toml)
example sets only what its case needs: the planet mass and orbit, the hydrogen
and carbon inventories, the redox state, and four run settings. The carbon
inventory keeps the surface pressure above 90 bar while the mantle cools. The
step floor of 100 yr and the step tolerance set how finely the molten stage is
resolved. The run stops when the melt fraction falls to 0.05, and the interior
structure is solved once at the start. Every other parameter is left at its
default.
[`minimal_quick.toml`](https://github.com/FormingWorlds/PROTEUS/blob/main/input/minimal_quick.toml)
runs the same modules with a grey atmosphere in place of AGNI. It takes about
7 min on 1 thread and reaches its stop at about 1.28 Myr, after 122 output
rows. Both runs are faster on a machine with several free cores.
Both examples use a [reference solve](../Explanations/fo2_start.md) at IW+2 to set the initial
oxygen budget, then conserve oxygen apart from losses to space.

**Where to find the default for each parameter.** The configuration reference
pages listed above give the default value of every parameter in their
`Default` column, alongside its type and description. The auto-generated
listing further down this page is built from the same schema and shows each
parameter's source definition, including the coded default value.

**Parameters of type `bool`** take only a TOML `true` or `false`. A quoted
`"false"`, a `0`, a `1` or any other value is refused when the configuration
is read, with an error that names the parameter.

**To see exactly which defaults applied to a run**, open the
`init_coupler.toml` file in that run's output folder. It is a completed copy of
the configuration with every parameter resolved, including all the defaults
that were filled in for the options you did not set. This is the
fully-expanded configuration the simulation actually used.
A setting whose default comes from the run itself, such as `orbit.axial_period`,
stays `"none"`.

**Some defaults follow other settings.** When you leave one of these 7 settings unset, its value depends on the settings in the last column. `init_coupler.toml` records the value that the run used.

| Setting | Value when unset | Follows |
|---|---|---|
| `escape.reservoir` | `"pxuv"` under the ZEPHYRUS dispatcher, else `"outgas"` | `escape.module`, `escape.zephyrus.scheme` |
| `escape.hill_clamp` | `false` under the ZEPHYRUS dispatcher, else `true` | `escape.module`, `escape.zephyrus.scheme` |
| `escape.zephyrus.tidal` | `true` for the scheme `"dispatcher"`, `false` for `"el"` | `escape.zephyrus.scheme` |
| `accretion.remelt` | `"computed"` with Morrigan, else `"full"` | `accretion.module` |
| `interior_energetics.aragog.lid_delta_on` | `solid_cond * surface_d / surface_k`; no value for a skin from saturation or convection | `interior_energetics.solid_cond`, `atmos_clim.surface_d`, `atmos_clim.surface_k` |
| `outgas.lid_seal.delta_open` | `0.5 * delta_close` | `outgas.lid_seal.delta_close` |
| `outgas.lid_seal.phi_open` | `phi_close + 0.05` | `outgas.lid_seal.phi_close` |

The text `"none"` means unset for these settings, not off: `tidal = "none"` under the dispatcher switches the tidal reduction of the escape barrier on. At the start of a run from a file with `"none"` for any of them, PROTEUS logs one warning with the values it takes. An unset `lid_delta_on` with a skin from saturation or convection has no value, so it is not in this warning and not in `init_coupler.toml`.

If you start a new run from a copy of `init_coupler.toml` and change a setting in the last column, remove the settings that follow it. Otherwise they keep the values of the earlier run, or PROTEUS refuses the file: `escape.reservoir = "pxuv"`, for example, needs the dispatcher.

**Some parameters apply to just one module.** The `mors` stellar evolution
module uses `star.mors.age_now`, which defaults to 4.567 Gyr. The `dummy`
module does not use this age. The configuration loader reports an error at
startup if a required parameter is missing for the chosen modules.

**Keys outside the schema are refused.** Loading a configuration fails if the
file contains a key that the schema does not define, and the error names every
such key. Because each parameter has a default, a misspelled or outdated option
name would otherwise take no effect at all: the run would proceed on the
default while the file appears to say otherwise. The check covers nested keys,
so `planet.elements.H_budgets` is caught as readily as a stray top-level
section. It runs when a run configuration is loaded, which includes `proteus
start`, the data-download commands, and the base configuration of a parameter
grid. If a key is rejected that you expect to exist, check its spelling against
the configuration reference pages above or against `all_options.toml`.

**Sections must be written as single tables.** Writing `[[planet]]` rather than
`[planet]` declares an array of tables, which the parser cannot map onto the
schema: the section is discarded whole and every parameter inside it reverts to
its default. The name itself is spelled correctly in that case, so nothing
about it looks wrong in the file. Loading refuses such a section and names it,
and the fix is to remove the extra brackets.

## Format versions

Set `config_version = "3.4"` in each configuration file.
PROTEUS refuses other versions because an omitted setting can change the result.
It treats a missing version as 3.0.
The table lists the relevant defaults.

| Version | Setting | Value before | Default now |
|---|---|---|---|
| 3.1 | `escape.zephyrus.scheme` | energy-limited escape (`"el"`) | `"dispatcher"`, the ZEPHYRUS regime dispatcher |
| 3.1 | `atmos_clim.p_top` | 1e-6 bar | 1e-10 bar |
| 3.2 | `atmos_clim.spectral_group`, `atmos_clim.spectral_bands` | `"Honeyside"`, `"48"` | `"Proudspire"`, `"64"` |
| 3.2 | `atmos_clim.continua` | no gas continuum in AGNI | `true`, with the gas continuum |
| 3.3 | `planet.fO2_source` | `"user_constant"`, fixed offset | `"from_O_budget"`, offset from the oxygen inventory |
| 3.4 | `atmos_clim.agni.psurf_thresh` | 0.1 bar | 0.0001 bar |
| 3.4 | `outgas.spherical_mass` | the [gas mass](../Explanations/gas_mass.md) of a flat layer | `true`, the gas mass of the AGNI column as a shell |
| 3.4 | `interior_energetics.aragog.separation_heat` | heat of the whole melting interval (`"interval"`) | `"phase"`, the heat of the phase change |

PROTEUS also accepts a 3.4 file that leaves out the 3 settings of 3.4 and takes the default of the last column.
The first 2 act in an AGNI run, the [heat of moving melt](../Explanations/model.md#how-much-heat-does-moving-melt-carry) in an Aragog run.
To keep the results of an older file, set `atmos_clim.agni.psurf_thresh = 0.1`, `outgas.spherical_mass = false` and `interior_energetics.aragog.separation_heat = "interval"`.

By default, a [chemistry solve at the start](../Explanations/fo2_start.md) sets the free oxygen mass at the configured iron-wüstite (IW) offset in a fully molten mantle at 2173 K.
The first output row can have another offset if the starting temperature differs.
Later solves find the offset that matches the available oxygen.
For a fixed offset, set `planet.fO2_source = "user_constant"`.
The default oxygen law requires a chemistry solver and element budgets.
PROTEUS refuses it with dummy outgassing or initial partial pressures (`planet.volatile_mode = "gas_prs"`).

For the ZEPHYRUS dispatcher, an omitted `escape.reservoir` selects `pxuv`.
The default for `escape.hill_clamp` is off and the default for `escape.zephyrus.tidal` is on.
Version 3.0 uses `outgas`, with the clamp on and the tidal correction off.
The top pressure of 1e-10 bar keeps the XUV wind base of the dispatcher, near a nanobar for hydrogen, inside the column.

### Translate a configuration file

Use this command for versions 3.0 through 3.3, and for a 3.4 file with a key that PROTEUS no longer reads.
In a 3.4 file it only removes those keys and writes no default.

```console
python tools/migrate_config_v3.py old.toml -o new.toml
```

The tool preserves explicit settings that PROTEUS reads.
For omitted settings it writes the defaults of the input version, except for the gas continuum.
For example, a 3.1 file can receive both spectral settings, `planet.fO2_source = "user_constant"`, `atmos_clim.agni.psurf_thresh = 0.1`, `outgas.spherical_mass = false` and `interior_energetics.aragog.separation_heat = "interval"`.
A 3.3 file can receive only `atmos_clim.agni.psurf_thresh = 0.1`, `outgas.spherical_mass = false` and `interior_energetics.aragog.separation_heat = "interval"`.
To use the new default, delete the corresponding line from the translated file.

The tool updates `config_version` and removes the keys that PROTEUS no longer reads: `interior_struct.zalmoxis.lowt_extension`, `orbit.obliqua.solid.bulk_l` and `orbit.obliqua.solid.dbulk_power`.
It preserves comments except those on the lines it removes.
The tool refuses a grid that varies a retired key. Remove that dimension before you migrate the grid.

!!! warning "Transparent pressure limit in version 3.4"
    The migration tool writes `psurf_thresh = 0.1` under `[atmos_clim.agni]` if the file omits the limit. It keeps an explicit value. Both values are in bar. If `atmos_clim.p_top` is too close to the limit for AGNI, the tool still writes the file, prints `PROTEUS refuses the new file` and gives the smallest limit that loads. It prints the same notice with the reason for a stated limit that is not a valid pressure.

    New files use 0.0001 bar by default. Between 0.0001 and 0.1 bar this can change the [heat loss](../Validation/atmos_clim/agni.md#gas-opacity-near-the-transparent-limit), and a cold steam atmosphere with rainout and oceans can stop the run; `psurf_thresh = 0.1` avoids this below 0.1 bar. AGNI needs a limit above 0. The other atmosphere modules do not read it. Check that `atmos_clim.p_top` leaves room for the [pressure grid](../Explanations/coupling_loop.md#when-does-agni-treat-the-atmosphere-as-transparent) before you remove `psurf_thresh` to use the default.

!!! warning "Results of AGNI runs change with version 3.2"
    Both migration tools print a notice after `Wrote` for an AGNI or grid file from before 3.2 that omits `atmos_clim.continua`. They leave the key unset. AGNI includes the [gas continuum](../Explanations/model.md#the-gas-continuum) by default when it uses a spectral file. Set `atmos_clim.continua = false` only for a comparison.

    A translated 3.1 file that omits both spectral settings keeps Honeyside 48. With that file, the continuum increases the time to 5 % melt by 3.6 % in a [coupled run](../Validation/atmos_clim/continuum.md#change-in-a-coupled-run) of `input/minimal.toml`.

    The [steam test](../Validation/atmos_clim/continuum.md#steam-atmosphere-with-and-without-the-continuum) uses Proudspire 64, the default for new files. At 600 K with a water inventory of 270 bar, AGNI emits 293 W m$^{-2}$ with the continuum and 483 W m$^{-2}$ without it.

For a grid, translate the reference configuration as well, because the tool updates only the version in the grid file.
Use `tools/migrate_config_v2_to_v3.py` for a 2.0 file.

### Resume a run

1. Translate a copy of the input file. Keep `init_coupler.toml` in the output directory unchanged.
2. Compare the oxygen settings in the input file with the saved record. If the record omits `planet.fO2_source`, versions 3.0 through 3.2 imply `user_constant` and versions 3.3 and 3.4 imply `from_O_budget`. In all these versions, `planet.elements.O_mode` defaults to `ic_chemistry`.
3. Specify each setting that you want to change. PROTEUS refuses a change by default. A record with both settings needs no version. If PROTEUS cannot determine the saved oxygen law, specify both settings in the input file.
4. For an older AGNI run, check the gas continuum separately. The oxygen check does not cover it.

Even an explicit request for `from_O_budget` with `ic_chemistry` requires the original oxygen seed.
A chemistry solve at the start sets this initial oxygen mass in kg.
The row selected for the restart must contain a finite, positive `O_kg_seed`.
If the saved run has no seed, start a new run to set one.
To keep the oxygen mass of the saved row instead, use `planet.fO2_source = "from_O_budget"` with `planet.elements.O_mode = "kg"`.

A run also keeps its `outgas.calliope.melt_oxygen`, because the oxygen columns rest on it.
If `init_coupler.toml` of the run is damaged or lacks the key, the oxygen columns of `runtime_helpfile.csv` show the setting. To continue a run without these columns, set `melt_oxygen = "none"` yourself, because the default is `"sulfide_nitride"` ([Run a planet with much sulfur or nitrogen](usage_sulfur_nitrogen.md#stops)).

See [`all_options.toml`](https://github.com/FormingWorlds/PROTEUS/blob/main/input/all_options.toml) for a comprehensive example. Have a look at the other [input configs](https://github.com/FormingWorlds/PROTEUS/tree/main/input) for ideas of how to set up your config in practice.

## Root parameters

::: proteus.config._config
    options:
      heading_level: 3
      show_root_heading: False
      show_root_toc_entry: False
      members_order: source

## General parameters

::: proteus.config._params
    options:
      heading_level: 3
      show_root_heading: False
      show_root_toc_entry: False
      members_order: source

## Stellar evolution

::: proteus.config._star
    options:
      heading_level: 3
      show_root_heading: False
      show_root_toc_entry: False
      members_order: source

## Orbital evolution and tides

::: proteus.config._orbit
    options:
      heading_level: 3
      show_root_heading: False
      show_root_toc_entry: False
      members_order: source

## Interior structure

::: proteus.config._struct
    options:
      heading_level: 3
      show_root_heading: False
      show_root_toc_entry: False
      members_order: source

## Magma ocean and planetary interior

::: proteus.config._interior
    options:
      heading_level: 3
      show_root_heading: False
      show_root_toc_entry: False
      members_order: source

## Atmosphere climate

::: proteus.config._atmos_clim
    options:
      heading_level: 3
      show_root_heading: False
      show_root_toc_entry: False
      members_order: source

## Atmospheric escape

::: proteus.config._escape
    options:
      heading_level: 3
      show_root_heading: False
      show_root_toc_entry: False
      members_order: source

## Atmospheric chemistry

::: proteus.config._atmos_chem
    options:
      heading_level: 3
      show_root_heading: False
      show_root_toc_entry: False
      members_order: source

## Volatile outgassing

::: proteus.config._outgas
    options:
      heading_level: 3
      show_root_heading: False
      show_root_toc_entry: False
      members_order: source

## Elemental delivery and accretion

::: proteus.config._accretion
    options:
      heading_level: 3
      show_root_heading: False
      show_root_toc_entry: False
      members_order: source

## Synthetic observations

::: proteus.config._observe
    options:
      heading_level: 3
      show_root_heading: False
      show_root_toc_entry: False
      members_order: source

---

??? info "For developers: adding a new parameter"

    So, you are developing a new model and want to add some parameters?
    Follow these steps:

    1. Decide on a good parameter name (*e.g.* `my_star_var`), and under which section to place it (*e.g.* `star`).
       Add the new variable to the [config submodule](https://github.com/FormingWorlds/PROTEUS/tree/main/src/proteus/config/_star.py).
    2. Add the type for your variable, *e.g.* [`float`](https://docs.python.org/3/library/functions.html#float), [`int`](https://docs.python.org/3/library/functions.html#int), [`str`](https://docs.python.org/3/library/stdtypes.html#str).
       You can also add complex types, please check the [code](https://github.com/FormingWorlds/PROTEUS/tree/main/src/proteus/config) for inspiration.
    3. Import `le` from `attrs.validators` to [check the upper limit](https://www.attrs.org/en/stable/api.html#module-attrs.validators).
       Give the field a default because it follows fields with defaults in `Star`.
    4. Add a description for your new variable under `Attributes` in the docstring.
       The documentation uses the description to generate this documentation.
    5. Update the example [input configs](https://github.com/FormingWorlds/PROTEUS/tree/main/input).
       Proteus checks tests all input configs in this directory are valid.
    6. Use your parameter in your code, *i.e.*: `config.star.my_star_var`

    ```python title="src/proteus/config/_star.py"
    from attrs import define, field
    from attrs.validators import le

    @define
    class Star:
        """Stellar parameters.

        Attributes
        ----------
        my_star_var: float
            Stellar parameter with an upper limit of 10.
        """

        my_star_var: float = field(default=1.0, validator=le(10))
    ```

    Proteus uses [attrs](https://www.attrs.org) for its
    parameter handling. Please see the [examples](https://www.attrs.org/en/stable/examples.html)
    for more information how to work with attrs.
