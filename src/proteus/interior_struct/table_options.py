"""Options of a run that change the PALEOS MgSiO3 tables for every Zalmoxis reader.

Zalmoxis holds each option for the whole process: the P-S and P-T tables, the initial adiabats and
the adiabatic gradient of the structure solve follow it. PROTEUS sets the options once per start,
before the first solve. A resumed run keeps the values it was started with, because its snapshots
hold entropies that only match the tables of those values.
"""

from __future__ import annotations

import importlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import attrs

from proteus.config import Config, read_config
from proteus.config._struct import Zalmoxis
from proteus.utils.helper import PALEOS_REGISTRY_KEYS, energetics_eos_key

log = logging.getLogger('fwl.' + __name__)

AS_IN_FILE = 'paleos'  # value of each option that reads the PALEOS files as they are
LAST_ZALMOXIS_WITHOUT_OPTION = (26, 12, 10)  # release; every later one has an option


@dataclass(frozen=True)
class TableOption:
    """An option that Zalmoxis holds for the process.

    Attributes
    ----------
    name : str
        Field of ``interior_struct.zalmoxis``; Zalmoxis has ``set_<name>`` and ``get_<name>``.
    module : str
        Module of ``zalmoxis.eos`` that holds the option.
    key : str
        Name of the option in the key of the P-S tables.
    label : str
        What the option selects, for the messages.
    later_default : str
        Value of tables that are later than ``LAST_ZALMOXIS_WITHOUT_OPTION`` and whose key does
        not name the option. Earlier tables hold ``AS_IN_FILE``.
    """

    name: str
    module: str
    key: str
    label: str
    later_default: str


BRG_ENTROPY = TableOption(
    'brg_entropy', 'paleos_overlay', 'brg', 'bridgmanite entropy', later_default='debye893'
)
MELT_HEAT = TableOption(
    'melt_heat', 'melt_overlay', 'melt', 'MgSiO3 melt', later_default=AS_IN_FILE
)
OPTIONS = (BRG_ENTROPY, MELT_HEAT)


def zalmoxis_module(option: TableOption):
    """The Zalmoxis module that holds the option; None for a Zalmoxis without it."""
    try:
        return importlib.import_module(f'zalmoxis.eos.{option.module}')
    except ImportError:
        return None


def selected_value(option: TableOption) -> str:
    """Value of the option that Zalmoxis uses now."""
    module = zalmoxis_module(option)
    return AS_IN_FILE if module is None else getattr(module, f'get_{option.name}')()


def key_parts() -> str:
    """The options of the process for the key of the P-S tables, ``_<key>=<value>`` for each.

    A Zalmoxis without the option adds nothing, and neither does a value that a key without the
    name means for each release.
    """
    return ''.join(
        f'_{o.key}={selected_value(o)}'
        for o in OPTIONS
        if zalmoxis_module(o)
        and (selected_value(o) != AS_IN_FILE or o.later_default != AS_IN_FILE)
    )


def table_value(option: TableOption, eos_dir: str) -> str | None:
    """Value of the option of the P-S tables in ``eos_dir``, from their key; None without a key.

    A key without the option comes from a PROTEUS or a Zalmoxis without it. Such tables hold the
    default of the Zalmoxis release in the key: ``'paleos'`` up to 26.12.10, ``later_default`` in
    later releases. A development version counts as the release before it. A key without a release
    number means ``'paleos'``.
    """
    from proteus.interior_struct.zalmoxis import _stored_ps_key

    key = _stored_ps_key(eos_dir)
    if key is None:
        return None
    if named := re.search(rf'_{option.key}=([^_]+)', key):
        return named.group(1)
    release = re.search(r'_gen=(\d+)-(\d+)-(\d+)', key)
    if release and tuple(map(int, release.groups())) > LAST_ZALMOXIS_WITHOUT_OPTION:
        return option.later_default
    return AS_IN_FILE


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
    for option in OPTIONS:
        held, used = table_value(option, eos_dir), selected_value(option)
        if held not in (None, used):
            raise RuntimeError(
                f'The P-S tables in {eos_dir} hold {option.name} = {held!r}, the run uses '
                f'{used!r}: the structure and the energetics must read one {option.label}'
            )


def _recorded_table_value(option: TableOption, output_dir: str) -> str | None:
    """Value of the option in the key of the P-S tables that the run in ``output_dir`` recorded,
    from the first set with a key; a set that lacks a table comes last. None without a key."""
    from proteus.interior_struct.zalmoxis import _recorded_ps_folders, holds_ps_tables

    folders = sorted(_recorded_ps_folders(output_dir), key=holds_ps_tables, reverse=True)
    return next(filter(None, (table_value(option, folder) for folder in folders)), None)


def recorded_value(option: TableOption, output_dir: str) -> str:
    """Value of the option in an earlier start of the run in ``output_dir``.

    The key of the P-S tables names it. Only a run without P-S tables reads it from
    ``init_coupler.toml``; a record that does not parse or holds another value there raises
    RuntimeError. When neither names the option, the run read the PALEOS tables as they are,
    ``'paleos'``.
    """
    if held := _recorded_table_value(option, output_dir):
        return held
    path = Path(output_dir) / 'init_coupler.toml'
    if not path.is_file():
        return AS_IN_FILE
    try:
        value = read_config(path)
    except ValueError as exc:
        raise RuntimeError(
            f'{path} does not parse, the {option.label} of the run is unknown: {exc}'
        ) from exc
    unknown = f'interior_struct.zalmoxis.{option.name} is unknown: {path} holds '
    for name in ('interior_struct', 'zalmoxis', option.name):
        if not isinstance(value, dict):
            raise RuntimeError(f'{unknown}{value!r} in place of the section with {name}')
        if name not in value:
            return AS_IN_FILE
        value = value[name]
    if value not in getattr(attrs.fields(Zalmoxis), option.name).validator.options:
        raise RuntimeError(f'{unknown}{value!r}')
    return value


def select_value(option: TableOption, config: Config, output_dir: str) -> str:
    """Set the option of this process and return its value.

    A run takes the field ``option.name`` of ``config.interior_struct.zalmoxis``. A resume that
    reads PALEOS MgSiO3 tables or keeps P-S tables with a key takes the :func:`recorded_value` of
    ``output_dir`` and logs a WARNING when the config names another one.

    RuntimeError when the record that a resume needs is broken, or when a run that reads PALEOS
    tables needs another value than ``'paleos'`` and the installed Zalmoxis has no such option.
    """
    value, resume = getattr(config.interior_struct.zalmoxis, option.name), config.params.resume
    # A resume keeps its PALEOS tables also when the config now names another mantle EOS.
    held = _recorded_table_value(option, output_dir) if resume else None
    reads_paleos = held is not None or reads_paleos_tables(config)
    if reads_paleos and resume:
        recorded = held or recorded_value(option, output_dir)
        if recorded != value:
            log.warning(
                'Resumed run keeps its %s: %s = %r, not %r of the config. Start a new run to '
                'change it.',
                option.label,
                option.name,
                recorded,
                value,
            )
        value = recorded
    module = zalmoxis_module(option)
    if module is not None:
        getattr(module, f'set_{option.name}')(value)
    elif reads_paleos and value != AS_IN_FILE:
        other = '' if resume else f" or set {option.name} = 'paleos'"
        raise RuntimeError(
            f'interior_struct.zalmoxis.{option.name} = {value!r} needs a Zalmoxis with '
            f'zalmoxis.eos.{option.module}; update fwl-zalmoxis{other}'
        )
    if reads_paleos:
        log.info('PALEOS tables with %s = %s', option.name, value)
    return value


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


def select_table_options(config: Config, output_dir: str) -> dict[str, str]:
    """Set each option of this process by :func:`select_value`; return the values by the path of
    their config field. RuntimeError also for a melt that the mantle EOS cannot have."""
    values = {option: select_value(option, config, output_dir) for option in OPTIONS}
    _refuse_unified_melt(config, values[MELT_HEAT])
    return {f'interior_struct.zalmoxis.{o.name}': value for o, value in values.items()}
