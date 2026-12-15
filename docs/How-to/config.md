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

Every configuration file states its format in `config_version`, and a file of another version is refused when it is read. The current version is `"3.1"`. A file without the key is read as 3.0, the version that allowed leaving it out, and is refused with the same message.

Version 3.1 changed three defaults that a 3.0 file relies on without stating them. Escape uses the ZEPHYRUS regime dispatcher (`escape.zephyrus.scheme = "dispatcher"`) where 3.0 used energy-limited escape. Under it an unset `escape.reservoir` means `pxuv` (3.0: `outgas`), an unset `escape.hill_clamp` means off (3.0: on), and an unset `escape.zephyrus.tidal` means on (3.0: off). The top of the atmosphere, `atmos_clim.p_top`, moved from 1e-6 to 1e-10 bar, so that the XUV wind base of the dispatcher, near a nanobar for hydrogen, lies inside the column. The mixing-length law of Aragog takes the smooth switch at the default width $10^{-8}$ J/kg/K/m where 3.0 took the hard switch; a 3.1 file that leaves the width unset takes the smooth switch too, and `interior_energetics.aragog.mlt_switch_width = 0` keeps the hard switch. Since a 3.0 file would load and run differently without saying so, it is refused with the command that translates it:

```console
python tools/migrate_config_v3_0_to_v3_1.py old.toml -o new.toml
```

The tool sets `escape.zephyrus.scheme = "el"` and `atmos_clim.p_top = 1e-6` wherever the file leaves them unset, keeps every value the file states, comments included, and writes `config_version = "3.1"`. The translated file keeps the 3.0 escape scheme and top pressure. To move it to the new behaviour, delete the lines the tool added. A grid file only has its `config_version` updated, since the settings belong in its reference configuration. A run started under 3.0 is resumed with its translated configuration and `interior_energetics.aragog.mlt_switch_width = 0`, since its record holds no width ([Resume stops on a separation law](troubleshooting.md#resume-stops-on-a-separation-law)). Since 3.1 a float setting given as a string, such as `planet.mass_tot = "1.0"`, is refused. Write it as a number. A 2.0 file is translated to 3.1 in one step by `tools/migrate_config_v2_to_v3.py`. Neither tool sets `mlt_switch_width`, so a translated Aragog run takes the smooth switch, which changes the results where entropy gradients lie near 0. Neither tool sets `max_steps_per_call`; a call below its bound of 500000 CVODE steps is unchanged.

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
