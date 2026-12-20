# Configuration file

PROTEUS uses [TOML](https://toml.io/en/) to structure its configuration files.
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
default. The run takes about 1 h of CPU time and reaches its stop at about
0.84 Myr, after 92 output rows.
[`minimal_quick.toml`](https://github.com/FormingWorlds/PROTEUS/blob/main/input/minimal_quick.toml)
runs the same modules with a grey atmosphere in place of AGNI. It takes about
45 min of CPU time and reaches its stop at about 3.55 Myr, after 122 output
rows. The wall time of both runs is shorter on a machine with several free
cores.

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
Three escape settings are the exception: `escape.reservoir`, `escape.hill_clamp`, and `escape.zephyrus.tidal` stay `"none"` when the file leaves them unset, because their default follows the escape scheme. The same file records the escape module and scheme. With `escape.module = "zephyrus"` and `escape.zephyrus.scheme = "dispatcher"` they resolve to `pxuv`, no Hill clip, and the tidal factor. Under `el` they resolve to `outgas`, the Hill clip, and no tidal factor. Any other escape module uses `outgas` and the Hill clip, and has no tidal factor.

**Some parameters are conditionally required.** A parameter that is only
meaningful for one module is required when that module is selected. For
example, the `mors` stellar evolution module (`star.module = 'mors'`) requires
`star.mors.age_now`, whereas the `dummy` module does not. The configuration
loader reports an error at startup if a required parameter is missing for the
chosen modules.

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

Use `config_version = "3.2"`. PROTEUS refuses other versions and treats a missing version as 3.0. Translate a 3.0 or 3.1 file with this command.

```console
python tools/migrate_config_v3.py old.toml -o new.toml
```

The tool preserves explicit values and comments. A grid file takes its settings from its reference file. Translate both files. Use `tools/migrate_config_v2_to_v3.py` for a 2.0 file. Write numbers as numbers, for example `planet.mass_tot = 1.0`.

### Surface pressure and transparency

An omitted `atmos_clim.agni.psurf_thresh` selects 0.0001 bar after translation. AGNI solves the full column from 0.0001 bar up to, but excluding, 0.1 bar where a file without this key previously selected transparency. This can change the heat flux, surface temperature and cost of a run. Below 0.0001 bar AGNI uses the transparent solver. At 0.0001 bar it retains gas opacity.

To retain the 0.1 bar limit, set `psurf_thresh = 0.1` under `[atmos_clim.agni]`. For a resume, translate the stored `init_coupler.toml` with its explicit limit. PROTEUS reads the file you pass to the resume command.

The full pressure grid must fit between `atmos_clim.p_top` and the limit. A top pressure of 0.0001 bar equals the default limit and leaves no room. Lower the top pressure or increase the limit. The error message gives the minimum for your number of levels.

### Escape and top pressure

For a 3.0 file the tool sets `escape.zephyrus.scheme = "el"` and `atmos_clim.p_top = 1e-6` where omitted. These values preserve energy-limited escape and the top pressure in bar. Remove the two entries to use the ZEPHYRUS dispatcher and a top pressure of 1e-10 bar. This pressure places the wind base for hydrogen near a nanobar inside the column.

With the dispatcher, an omitted `escape.reservoir` selects `pxuv`. The Hill clip defaults to off and the tidal factor to on. The energy-limited scheme uses `outgas`, the Hill clip on and the tidal factor off.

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
    3. Add a [validator](https://www.attrs.org/en/stable/api.html#module-attrs.validators)!
       If your variable has a maximum value (*e.g.* 10), you can add a validator to make sure
       that any values above 10 are rejected: `my_star_var: float = field(validator=attrs.validators.le(10))`
    4. Add a description for your new variable under `Attributes` in the docstring.
       The documentation uses the description to generate this documentation.
    5. Update the example [input configs](https://github.com/FormingWorlds/PROTEUS/tree/main/input).
       Proteus checks tests all input configs in this directory are valid.
    6. Use your parameter in your code, *i.e.*: `config.star.my_star_var`

    ```python title="src/proteus/config/_star.py"
    class Star:
        """Stellar parameters.

        Attributes
        ----------
        my_star_var: float
            Star variable, must be 10 or lower!
        """

        my_star_var: float = field(validator=attrs.validators.le(10))
    ```

    Proteus uses [attrs](https://www.attrs.org) for its
    parameter handling. Please see the [examples](https://www.attrs.org/en/stable/examples.html)
    for more information how to work with attrs.
