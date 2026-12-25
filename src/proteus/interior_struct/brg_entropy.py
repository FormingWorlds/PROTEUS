"""One entropy of bridgmanite per run for every Zalmoxis reader of the PALEOS MgSiO3 tables.

Zalmoxis holds the option for the whole process (``zalmoxis.eos.paleos_overlay``): the P-S and
P-T tables, the initial adiabats and the adiabatic gradient of the structure solve follow it.
PROTEUS sets it once per start, before the first solve. A resumed run keeps the entropy it was
started with, because its snapshots hold entropies that only match the tables of that option.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import attrs

from proteus.config import Config, read_config
from proteus.config._struct import Zalmoxis
from proteus.utils.helper import PALEOS_REGISTRY_KEYS, energetics_eos_key

log = logging.getLogger('fwl.' + __name__)

AS_IN_FILE = 'paleos'  # the entropy that the PALEOS files hold
ZALMOXIS_DEFAULT = 'debye893'  # what Zalmoxis uses when nothing sets the option
LAST_ZALMOXIS_WITHOUT_OPTION = (26, 12, 10)  # release; every later one has the option


def paleos_overlay():
    """The Zalmoxis module that holds the option; None for a Zalmoxis without it."""
    try:
        from zalmoxis.eos import paleos_overlay as module
    except ImportError:
        return None
    return module


def selected_brg_entropy() -> str:
    """Bridgmanite entropy that Zalmoxis uses now: ``'debye893'`` or ``'paleos'``."""
    overlay = paleos_overlay()
    return AS_IN_FILE if overlay is None else overlay.get_brg_entropy()


def table_brg_entropy(eos_dir: str) -> str | None:
    """Bridgmanite entropy of the P-S tables in ``eos_dir``, from their key; None without a key.

    A key without the entropy comes from a PROTEUS or a Zalmoxis without the option. Such tables
    hold the default of the Zalmoxis release in the key: ``'paleos'`` up to 26.12.10,
    ``'debye893'`` in later releases. A development version counts as the release before it.
    A key without a release number means ``'paleos'``.
    """
    from proteus.interior_struct.zalmoxis import _stored_ps_key

    key = _stored_ps_key(eos_dir)
    if key is None:
        return None
    if named := re.search(r'_brg=([^_]+)', key):
        return named.group(1)
    release = re.search(r'_gen=(\d+)-(\d+)-(\d+)', key)
    if release and tuple(map(int, release.groups())) > LAST_ZALMOXIS_WITHOUT_OPTION:
        return ZALMOXIS_DEFAULT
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


def check_table_brg_entropy(eos_dir: str) -> None:
    """Raise RuntimeError when the P-S tables in ``eos_dir`` hold another entropy than the run.

    Every set that PROTEUS builds from PALEOS has a key, whatever mantle EOS the config names now.
    A set without a key is not checked: it holds static tables, which have no such option.
    """
    held, used = table_brg_entropy(eos_dir), selected_brg_entropy()
    if held not in (None, used):
        raise RuntimeError(
            f'The P-S tables in {eos_dir} hold brg_entropy = {held!r}, the run uses {used!r}: '
            'the structure and the energetics must read one entropy'
        )


def recorded_in_tables(output_dir: str, read) -> str | None:
    """Setting that ``read(folder)`` takes from the key of the P-S tables that the run in
    ``output_dir`` recorded, from the first set with a key; a set that lacks a table comes last.
    None without a key."""
    from proteus.interior_struct.zalmoxis import _recorded_ps_folders, holds_ps_tables

    folders = sorted(_recorded_ps_folders(output_dir), key=holds_ps_tables, reverse=True)
    return next(filter(None, map(read, folders)), None)


def recorded_in_config(output_dir: str, setting: str, missing: str) -> str:
    """Value of ``interior_struct.zalmoxis.<setting>`` in ``init_coupler.toml`` of the run in
    ``output_dir``; ``missing`` without this file or field. RuntimeError for a file that does not
    parse or holds a value that is not an option."""
    path = Path(output_dir) / 'init_coupler.toml'
    if not path.is_file():
        return missing
    try:
        value = read_config(path)
    except ValueError as exc:
        raise RuntimeError(f'{path} does not parse, {setting} is unknown: {exc}') from exc
    unknown = f'interior_struct.zalmoxis.{setting} is unknown: {path} holds '
    for name in ('interior_struct', 'zalmoxis', setting):
        if not isinstance(value, dict):
            raise RuntimeError(f'{unknown}{value!r} in place of the section with {name}')
        if name not in value:
            return missing
        value = value[name]
    if value not in attrs.fields_dict(Zalmoxis)[setting].validator.options:
        raise RuntimeError(f'{unknown}{value!r}')
    return value


def recorded_brg_entropy(output_dir: str) -> str:
    """Bridgmanite entropy of an earlier start of the run in ``output_dir``.

    The key of the P-S tables names the entropy. Only a run without P-S tables reads it from
    ``init_coupler.toml``; a record that does not parse or holds another value there raises
    RuntimeError. When neither names an entropy, the run read the PALEOS tables as they are,
    ``'paleos'``.
    """
    held = recorded_in_tables(output_dir, table_brg_entropy)
    return held or recorded_in_config(output_dir, 'brg_entropy', AS_IN_FILE)


def select_brg_entropy(config: Config, output_dir: str) -> str:
    """Set the bridgmanite entropy of this process, ``'debye893'`` or ``'paleos'``; return it.

    A run takes ``interior_struct.zalmoxis.brg_entropy`` of ``config``. A resume that reads
    PALEOS MgSiO3 tables or keeps P-S tables with a key takes the :func:`recorded_brg_entropy`
    of ``output_dir`` and logs a WARNING when the config names the other one.

    RuntimeError when the record that a resume needs is broken, or when a run that reads PALEOS
    tables needs ``'debye893'`` and the installed Zalmoxis does not have it.
    """
    option, resume = config.interior_struct.zalmoxis.brg_entropy, config.params.resume
    # A resume keeps its PALEOS tables also when the config now names another mantle EOS.
    held = recorded_in_tables(output_dir, table_brg_entropy) if resume else None
    reads_paleos = held is not None or reads_paleos_tables(config)
    if reads_paleos and resume:
        recorded = held or recorded_brg_entropy(output_dir)
        if recorded != option:
            log.warning(
                'Resumed run keeps its bridgmanite entropy: brg_entropy = %r, not %r of the '
                'config. Start a new run to change it.',
                recorded,
                option,
            )
        option = recorded
    overlay = paleos_overlay()
    if overlay is not None:
        overlay.set_brg_entropy(option)
    elif reads_paleos and option != AS_IN_FILE:
        other = '' if resume else " or set brg_entropy = 'paleos'"
        raise RuntimeError(
            f'interior_struct.zalmoxis.brg_entropy = {option!r} needs a Zalmoxis with '
            f'zalmoxis.eos.paleos_overlay; update fwl-zalmoxis{other}'
        )
    if reads_paleos:
        log.info('Bridgmanite entropy of the PALEOS tables: %s', option)
    return option
