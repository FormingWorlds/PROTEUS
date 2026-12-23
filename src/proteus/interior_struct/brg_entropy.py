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


def recorded_brg_entropy(output_dir: str) -> str:
    """Bridgmanite entropy of an earlier start of the run in ``output_dir``.

    The key of its P-S tables gives it. A run without P-S tables gives it in
    ``init_coupler.toml``. A key or a record that does not name it belongs to a run that read
    the PALEOS tables as they are, ``'paleos'``.
    """
    from proteus.interior_struct.zalmoxis import _resumed_ps_tables

    kept = _resumed_ps_tables(output_dir, None)
    if kept is not None:
        key = Path(kept['eos_dir'], '.cache_info.txt').read_text()
        named = re.search(r'_brg=([^_]+)', key)
        return named.group(1) if named else AS_IN_FILE
    try:
        record = read_config(Path(output_dir) / 'init_coupler.toml')
        return record['interior_struct']['zalmoxis']['brg_entropy']
    except (OSError, ValueError, KeyError):
        return AS_IN_FILE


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
        ``'debye893'`` or ``'paleos'``. Without a PALEOS mantle nothing is set, and the
        config value returns.

    Raises
    ------
    RuntimeError
        When the run needs ``'debye893'`` and the installed Zalmoxis does not have it.
    """
    struct = config.interior_struct
    option = struct.zalmoxis.brg_entropy
    if (
        struct.module not in ('zalmoxis', 'dummy')
        or energetics_eos_key(struct.zalmoxis.mantle_eos) not in PALEOS_REGISTRY_KEYS
    ):
        return option
    if config.params.resume:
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
    elif option != AS_IN_FILE:
        raise RuntimeError(
            f'interior_struct.zalmoxis.brg_entropy = {option!r} needs a Zalmoxis with '
            "zalmoxis.eos.paleos_overlay; update fwl-zalmoxis or set brg_entropy = 'paleos'"
        )
    log.info('Bridgmanite entropy of the PALEOS tables: %s', option)
    return option
