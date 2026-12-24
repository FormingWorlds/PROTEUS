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


def table_brg_entropy(eos_dir: str) -> str:
    """Bridgmanite entropy in the key of the P-S tables; ``'paleos'`` without a key or field."""
    marker = Path(eos_dir, '.cache_info.txt')
    named = re.search(r'_brg=([^_]+)', marker.read_text()) if marker.is_file() else None
    return named.group(1) if named else AS_IN_FILE


def reads_paleos_tables(config: Config) -> bool:
    """Whether the structure or the energetics of the run read the PALEOS MgSiO3 tables.

    The dummy structure needs them only for an entropy solver, SPIDER or Aragog.
    """
    struct = config.interior_struct
    reads = struct.module == 'zalmoxis' or (
        struct.module == 'dummy' and config.interior_energetics.module in ('spider', 'aragog')
    )
    return reads and energetics_eos_key(struct.zalmoxis.mantle_eos) in PALEOS_REGISTRY_KEYS


def check_table_brg_entropy(config: Config, eos_dir: str) -> None:
    """Raise RuntimeError when the P-S tables in ``eos_dir`` hold another entropy than the run.

    PALEOS tables have a key, whatever mantle EOS the config names now. Without a key they are
    PALEOS tables only in a run with a PALEOS mantle; the static tables of another mantle EOS
    and a folder without tables are not checked.
    """
    from proteus.interior_struct.zalmoxis import holds_ps_tables

    has_key = Path(eos_dir, '.cache_info.txt').is_file()
    if not has_key and not (reads_paleos_tables(config) and holds_ps_tables(eos_dir)):
        return
    held, used = table_brg_entropy(eos_dir), selected_brg_entropy()
    if held != used:
        raise RuntimeError(
            f'The P-S tables in {eos_dir} hold brg_entropy = {held!r}, the run uses {used!r}: '
            'the structure and the energetics must read one entropy'
        )


def _kept_tables(output_dir: str) -> dict | None:
    """The P-S tables that a resume of the run in ``output_dir`` keeps, for any planet mass."""
    from proteus.interior_struct.zalmoxis import _resumed_ps_tables

    return _resumed_ps_tables(output_dir, None)


def recorded_brg_entropy(output_dir: str) -> str:
    """Bridgmanite entropy of an earlier start of the run in ``output_dir``.

    The key of the P-S tables names the entropy. Only a run without P-S tables reads it from
    ``init_coupler.toml``; a record that does not parse or holds another value there raises
    RuntimeError. When neither names an entropy, the run read the PALEOS tables as they are,
    ``'paleos'``.
    """
    kept = _kept_tables(output_dir)
    if kept is not None:
        return table_brg_entropy(kept['eos_dir'])
    path = Path(output_dir) / 'init_coupler.toml'
    if not path.is_file():
        return AS_IN_FILE
    try:
        value = read_config(path)
    except ValueError as exc:
        raise RuntimeError(f'{path} does not parse, the run entropy is unknown: {exc}') from exc
    for name in ('interior_struct', 'zalmoxis', 'brg_entropy'):
        if not isinstance(value, dict):
            break
        if name not in value:
            return AS_IN_FILE
        value = value[name]
    if value not in attrs.fields(Zalmoxis).brg_entropy.validator.options:
        raise RuntimeError(
            f'interior_struct.zalmoxis.brg_entropy is unknown: {path} holds {value!r}'
        )
    return value


def select_brg_entropy(config: Config, output_dir: str) -> str:
    """Set the bridgmanite entropy of this process and return it.

    Parameters
    ----------
    config : Config
        Configuration; ``interior_struct.zalmoxis.brg_entropy`` holds for a new run.
    output_dir : str
        The run output directory. A resumed run keeps its :func:`recorded_brg_entropy`, with
        one WARNING when the config names the other one.

    Returns
    -------
    str
        ``'debye893'`` or ``'paleos'``. A run that has no PALEOS P-S tables and solves no
        PALEOS structure takes the config value, also on a resume.

    Raises
    ------
    RuntimeError
        When a run with PALEOS tables needs ``'debye893'`` and the installed Zalmoxis does
        not have it, or when the run record that must name the entropy is broken.
    """
    option, resume = config.interior_struct.zalmoxis.brg_entropy, config.params.resume
    # A resume keeps its PALEOS tables also when the config now names another mantle EOS.
    reads_paleos = reads_paleos_tables(config) or (
        resume and _kept_tables(output_dir) is not None
    )
    if reads_paleos and resume:
        recorded = recorded_brg_entropy(output_dir)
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
