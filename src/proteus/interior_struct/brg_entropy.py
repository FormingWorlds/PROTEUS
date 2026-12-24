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

from proteus.config import Config, read_config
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
    """Bridgmanite entropy that the key of the P-S tables in ``eos_dir`` names.

    Tables without a key, or with a key without the field, hold the entropy of the files,
    ``'paleos'``.
    """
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

    The static tables of another mantle EOS have no key and are not checked.
    """
    if not reads_paleos_tables(config):
        return
    held, used = table_brg_entropy(eos_dir), selected_brg_entropy()
    if held != used:
        raise RuntimeError(
            f'The P-S tables in {eos_dir} hold brg_entropy = {held!r}, the run uses {used!r}: '
            'the structure and the energetics must read one entropy'
        )


def recorded_brg_entropy(output_dir: str) -> str:
    """Bridgmanite entropy of an earlier start of the run in ``output_dir``.

    The key of the P-S tables names the entropy; a run without P-S tables names it in
    ``init_coupler.toml``. When neither names an entropy, the run read the PALEOS tables as
    they are, ``'paleos'``. A record that does not parse raises RuntimeError.
    """
    from proteus.interior_struct.zalmoxis import _resumed_ps_tables

    kept = _resumed_ps_tables(output_dir, None)
    if kept is not None:
        return table_brg_entropy(kept['eos_dir'])
    path = Path(output_dir) / 'init_coupler.toml'
    if not path.is_file():
        return AS_IN_FILE
    try:
        struct = read_config(path).get('interior_struct', {})
    except ValueError as exc:
        raise RuntimeError(f'{path} does not parse, the run entropy is unknown: {exc}') from exc
    return struct.get('zalmoxis', {}).get('brg_entropy', AS_IN_FILE)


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
        ``'debye893'`` or ``'paleos'``. A run that makes no PALEOS P-S tables and solves no
        PALEOS structure takes the config value, also on a resume.

    Raises
    ------
    RuntimeError
        When a run with a PALEOS mantle needs ``'debye893'`` and the installed Zalmoxis does
        not have it.
    """
    option = config.interior_struct.zalmoxis.brg_entropy
    paleos = reads_paleos_tables(config)
    if paleos and config.params.resume:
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
    elif paleos and option != AS_IN_FILE:
        other = '' if config.params.resume else " or set brg_entropy = 'paleos'"
        raise RuntimeError(
            f'interior_struct.zalmoxis.brg_entropy = {option!r} needs a Zalmoxis with '
            f'zalmoxis.eos.paleos_overlay; update fwl-zalmoxis{other}'
        )
    if paleos:
        log.info('Bridgmanite entropy of the PALEOS tables: %s', option)
    return option
