"""Options of a run that change the tables made from PALEOS MgSiO3.

Zalmoxis holds the entropy and the melt for the whole process: the P-S and P-T tables, the initial
adiabats and the adiabatic gradient of the structure solve follow them. The form of the liquidus is
an argument of the generators of the P-S tables, so PROTEUS holds it. PROTEUS sets the options once
per start, before the first solve. A resumed run keeps the values it was started with, also in the
tables that it builds after a giant impact, because its snapshots hold entropies that only match
the tables of those values.
"""

from __future__ import annotations

import importlib
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import attrs

from proteus.config import Config, read_config
from proteus.config._struct import Zalmoxis
from proteus.utils.helper import PALEOS_REGISTRY_KEYS, energetics_eos_key

log = logging.getLogger('fwl.' + __name__)

AS_IN_FILE = 'paleos'  # value of the options that reads the PALEOS files as they are
LAST_ZALMOXIS_WITHOUT_OPTION = (26, 12, 10)  # release; every later one has an option


@dataclass(frozen=True)
class TableOption:
    """An option of the P-S tables.

    Attributes
    ----------
    name : str
        Field of ``interior_struct.zalmoxis``.
    module : str or None
        Module of ``zalmoxis.eos`` that holds the option, with ``set_<name>`` and ``get_<name>``;
        None for an argument of the table generators, see :func:`generator_keywords`.
    key : str
        Name of the option in the key of the P-S tables.
    label : str
        What the option selects, for the messages.
    later_default : str
        Value of tables that are later than ``LAST_ZALMOXIS_WITHOUT_OPTION`` and whose key does
        not name the option.
    first : str
        Value of every earlier table and run.
    refuse_change : bool
        Whether a resume stops when its config names another value than the run has. For the
        other options it keeps the value of the run and logs a warning.
    """

    name: str
    module: str | None
    key: str
    label: str
    later_default: str
    first: str = AS_IN_FILE
    refuse_change: bool = False


LIQUIDUS_CURVE = TableOption(
    'liquidus_curve', None, 'liq', 'liquidus', later_default='flat', first='flat'
)
BRG_ENTROPY = TableOption(
    'brg_entropy', 'paleos_overlay', 'brg', 'bridgmanite entropy', later_default='debye893'
)
MELT_HEAT = TableOption(
    'melt_heat', 'melt_overlay', 'melt', 'MgSiO3 melt', later_default=AS_IN_FILE
)
MANTLE_MELTING_CURVE = TableOption(
    'mantle_melting_curve',
    'mantle_melting_curve',
    'curve',
    'melting curve of the mantle',
    later_default=AS_IN_FILE,
    refuse_change=True,
)
OPTIONS = (LIQUIDUS_CURVE, BRG_ENTROPY, MELT_HEAT, MANTLE_MELTING_CURVE)  # in key order

# The melt and the solid that have equal Gibbs energies on the equilibrium curve, and the
# liquidus that repeats this curve in the P-S tables.
EQUILIBRIUM_NEEDS = {
    'melt_heat': 'twostate',
    'brg_entropy': 'debye893',
    'liquidus_curve': 'exact',
}

# The options that PROTEUS holds for the process, with their value.
_generator_values = {o: o.first for o in OPTIONS if o.module is None}


def allowed_values(option: TableOption) -> tuple[str, ...]:
    """Values of the config field of the option."""
    return getattr(attrs.fields(Zalmoxis), option.name).validator.options


def zalmoxis_module(option: TableOption):
    """The Zalmoxis module that holds the option; None without such a module."""
    if option.module is None:
        return None
    try:
        return importlib.import_module(f'zalmoxis.eos.{option.module}')
    except ImportError:
        return None


def selected_value(option: TableOption) -> str:
    """Value of the option in this process."""
    if option in _generator_values:
        return _generator_values[option]
    module = zalmoxis_module(option)
    return option.first if module is None else getattr(module, f'get_{option.name}')()


def _setter(option: TableOption, value: str) -> Callable[[], None] | None:
    """Check a choice and return the call that sets it, or None without the Zalmoxis module."""
    allowed = allowed_values(option)
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f'{option.name} must be one of {allowed}, got {value!r}')
    if option in _generator_values:
        return partial(_generator_values.update, {option: value})
    module = zalmoxis_module(option)
    if module is None:
        return None
    return partial(getattr(module, f'set_{option.name}'), value)


def use_value(option: TableOption, value: str) -> bool:
    """Set one valid option. Return False without the module and raise ValueError for a bad value."""
    setter = _setter(option, value)
    if setter is None:
        return False
    setter()
    return True


def generator_keywords() -> dict[str, str]:
    """Arguments of the Zalmoxis table generators for the liquidus of this process; none for
    ``'flat'``, which every Zalmoxis writes.

    RuntimeError when the installed Zalmoxis does not write the liquidus.
    """
    curve = selected_value(LIQUIDUS_CURVE)
    if curve == LIQUIDUS_CURVE.first:
        return {}
    from zalmoxis import eos_export

    if curve not in getattr(eos_export, 'LIQUIDUS_CURVES', ()):
        raise RuntimeError(
            f'interior_struct.zalmoxis.liquidus_curve = {curve!r} needs a Zalmoxis with '
            'zalmoxis.eos_export.LIQUIDUS_CURVES; update fwl-zalmoxis'
        )
    return {'liquidus_curve': curve}


def key_parts() -> str:
    """The options of the process for the key of the P-S tables, ``_<key>=<value>`` for each.

    A Zalmoxis without the module of an option adds nothing, and neither does a value that a key
    without the name means for each release.
    """
    return ''.join(
        f'_{o.key}={value}'
        for o in OPTIONS
        if ((value := selected_value(o)) != o.first or o.later_default != o.first)
        and (o in _generator_values or zalmoxis_module(o))
    )


def _table_values(eos_dir: str) -> dict[TableOption, str]:
    """Read all choices from one P-S key. Only an absent field takes the release default.

    A release up to 26.12.10 or a key without a release uses ``first``. A development version
    counts as the release before it. A later release uses ``later_default``.
    """
    from proteus.interior_struct.zalmoxis import _stored_ps_key

    key = _stored_ps_key(eos_dir)
    if key is None:
        return {}
    release = re.search(r'_gen=(\d+)-(\d+)-(\d+)', key)
    later = release and tuple(map(int, release.groups())) > LAST_ZALMOXIS_WITHOUT_OPTION
    # Only a new field ends a value. A suffix such as the one in paleos_v2 belongs to it.
    fields = re.split(r'_(?=[A-Za-z][A-Za-z0-9]*=)', key)
    values = {}
    for option in OPTIONS:
        prefix = option.key + '='
        named = [field[len(prefix) :] for field in fields if field.startswith(prefix)]
        if len(named) > 1:
            raise RuntimeError(f'The P-S key in {eos_dir} repeats {option.name} ({prefix})')
        if not named:
            values[option] = option.later_default if later else option.first
        elif named[0] in allowed_values(option):
            values[option] = named[0]
        else:
            raise RuntimeError(
                f'interior_struct.zalmoxis.{option.name} = {named[0]!r} is unknown '
                f'in the P-S key ({prefix}) in {eos_dir}'
            )
    return values


def table_value(option: TableOption, eos_dir: str) -> str | None:
    """Return the option in the P-S key or None for tables without a key."""
    return _table_values(eos_dir).get(option)


def reads_paleos_tables(config: Config) -> bool:
    """Whether the run reads the PALEOS MgSiO3 tables.

    With a PALEOS mantle these are the Zalmoxis structure, the P-S tables of the dummy structure
    and the adiabat of the boundary energetics. With any mantle EOS, Zalmoxis finds the first
    adiabat of ``liquidus_super`` on them.
    """
    struct, energetics = config.interior_struct.module, config.interior_energetics
    mantle_eos = config.interior_struct.zalmoxis.mantle_eos
    if struct == 'zalmoxis' and config.planet.temperature_mode == 'liquidus_super':
        return True
    reads = (
        struct == 'zalmoxis'
        or (struct == 'dummy' and energetics.module in ('spider', 'aragog'))
        or (energetics.module == 'boundary' and energetics.boundary.melt_model == 'adiabat')
    )
    return reads and energetics_eos_key(mantle_eos) in PALEOS_REGISTRY_KEYS


def check_tables(eos_dir: str) -> None:
    """Raise RuntimeError when the P-S tables in ``eos_dir`` hold another option than the run.

    Every set that PROTEUS builds from PALEOS has a key, whatever mantle EOS the config names now.
    A set without a key is not checked: it holds static tables, which have no such option.
    """
    for option, held in _table_values(eos_dir).items():
        used = selected_value(option)
        if held != used:
            raise RuntimeError(
                f'The P-S tables in {eos_dir} hold {option.name} = {held!r}, the run uses '
                f'{used!r}: a run must keep one {option.label}'
            )


def _recorded_tables(output_dir: str) -> dict[TableOption, str]:
    """Read the first recorded set with a key, with complete sets first."""
    from proteus.interior_struct.zalmoxis import _recorded_ps_folders, holds_ps_tables

    folders = sorted(_recorded_ps_folders(output_dir), key=holds_ps_tables, reverse=True)
    for folder in folders:
        if values := _table_values(folder):
            return values
    return {}


def _run_values(options: tuple[TableOption, ...], output_dir: str) -> dict[TableOption, str]:
    """Read the options of a run without tables. Missing fields take their first values."""
    path = Path(output_dir) / 'init_coupler.toml'
    try:
        record = read_config(path) if path.is_file() else {}
    except ValueError as exc:
        raise RuntimeError(
            f'{path} does not parse, the table options are unknown: {exc}'
        ) from exc
    values = {}
    for option in options:
        value = record
        unknown = f'interior_struct.zalmoxis.{option.name} is unknown: {path} holds '
        for name in ('interior_struct', 'zalmoxis', option.name):
            if not isinstance(value, dict):
                raise RuntimeError(f'{unknown}{value!r} in place of the section with {name}')
            if name not in value:
                value = option.first
                break
            value = value[name]
        if value not in allowed_values(option):
            raise RuntimeError(f'{unknown}{value!r}')
        values[option] = value
    return values


def recorded_value(option: TableOption, output_dir: str) -> str:
    """Read the choice in the P-S key or, without a key, in the record of the run."""
    return (_recorded_tables(output_dir) or _run_values((option,), output_dir))[option]


def select_value(option: TableOption, config: Config, output_dir: str) -> str:
    """Choose one option from the config or from the tables or record of a resumed run."""
    return _select_values((option,), config, output_dir)[option]


def _refuse_unified_melt(config: Config, melt: str) -> None:
    """Raise RuntimeError when the run reads the unified PALEOS MgSiO3 table with another melt
    than that of the file: the melting curve of this table belongs to its melt."""
    mantle_eos = config.interior_struct.zalmoxis.mantle_eos
    unified = energetics_eos_key(mantle_eos) in ('PALEOS:MgSiO3', 'PALEOS-API:MgSiO3')
    if melt != AS_IN_FILE and unified and reads_paleos_tables(config):
        other = '' if config.params.resume else " or melt_heat = 'paleos'"
        raise RuntimeError(
            f'interior_struct.zalmoxis.mantle_eos = {mantle_eos!r} is one table for the solid '
            f'and the melt, and melt_heat = {melt!r} needs 2 tables: set mantle_eos = '
            f"'PALEOS-2phase:MgSiO3'{other}"
        )


def _refuse_curve_without_its_phases(config: Config, values: dict[TableOption, str]) -> None:
    """Raise RuntimeError when the run takes the equilibrium melting curve without the solid, the
    melt and the liquidus that it belongs to, or without the Zalmoxis structure. The interior reads
    the files of ``melting_dir`` with each other structure."""
    if values.get(MANTLE_MELTING_CURVE, AS_IN_FILE) == AS_IN_FILE:
        return
    struct = config.interior_struct
    has = {o.name: value for o, value in values.items()}
    wrong = {k: has[k] for k, v in EQUILIBRIUM_NEEDS.items() if has.get(k, v) != v}
    key = energetics_eos_key(struct.zalmoxis.mantle_eos) or ''
    if key.removesuffix('-highres') != 'PALEOS-2phase:MgSiO3':
        wrong['mantle_eos'] = struct.zalmoxis.mantle_eos
    if struct.module != 'zalmoxis':
        wrong['interior_struct.module'] = struct.module
    if wrong:
        needs = {
            'interior_struct.module': 'zalmoxis',
            'mantle_eos': 'PALEOS-2phase:MgSiO3',
            **EQUILIBRIUM_NEEDS,
        }
        needed, held = (
            ', '.join(f'{name} = {value!r}' for name, value in fields.items())
            for fields in (needs, wrong)
        )
        raise RuntimeError(
            f"interior_struct.zalmoxis.mantle_melting_curve = 'equilibrium' needs {needed}; "
            f'the run has {held}'
        )


def _select_values(
    options: tuple[TableOption, ...], config: Config, output_dir: str
) -> dict[TableOption, str]:
    """Check the whole choice before setting or reporting any option of the process."""
    requested = {o: getattr(config.interior_struct.zalmoxis, o.name) for o in options}
    resume = config.params.resume
    # A resume keeps its tables even when the config now names another mantle EOS.
    held = _recorded_tables(output_dir) if resume else {}
    reads = bool(held) or reads_paleos_tables(config)
    if resume and reads:
        recorded = held or _run_values(options, output_dir)
        values = {o: recorded[o] for o in options}
    else:
        values = requested

    for option, value in values.items():
        if option.refuse_change and value != requested[option]:
            raise RuntimeError(
                f'This run was started with interior_struct.zalmoxis.{option.name} = {value!r} and '
                f'cannot resume with {requested[option]!r}: a run keeps its {option.label}. Start a '
                'new run to change it.'
            )
    setters = []
    for option, value in values.items():
        setter = _setter(option, value)
        if setter is not None:
            setters.append(setter)
        elif reads and value != option.first:
            other = '' if resume else f' or set {option.name} = {option.first!r}'
            raise RuntimeError(
                f'interior_struct.zalmoxis.{option.name} = {value!r} needs a Zalmoxis with '
                f'zalmoxis.eos.{option.module}; update fwl-zalmoxis{other}'
            )
    _refuse_curve_without_its_phases(config, values)
    if MELT_HEAT in values:
        _refuse_unified_melt(config, values[MELT_HEAT])

    for setter in setters:
        setter()
    if reads:
        for option, value in values.items():
            if value != requested[option]:
                log.warning(
                    'Resumed run keeps its %s: %s = %r, not %r of the config. Start a new run to '
                    'change it.',
                    option.label,
                    option.name,
                    value,
                    requested[option],
                )
            log.info('PALEOS tables with %s = %s', option.name, value)
    return values


def select_table_options(config: Config, output_dir: str) -> dict[str, str]:
    """Select the table options together and return their values by config path.

    A resumed run keeps the choices in its P-S key or, without a key, in its run record.
    An invalid record or an incompatible mantle raises RuntimeError before any choice is set.
    """
    values = _select_values(OPTIONS, config, output_dir)
    return {f'interior_struct.zalmoxis.{o.name}': value for o, value in values.items()}
