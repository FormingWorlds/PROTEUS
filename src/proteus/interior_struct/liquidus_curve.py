"""One form of the liquidus per run in the P-S tables that SPIDER and Aragog read.

A resumed run keeps the form it was started with, also in the tables that it builds again after
a giant impact: its snapshots hold entropies, and another liquidus changes their melt fraction.
"""

from __future__ import annotations

import logging

from proteus.config import Config
from proteus.interior_struct.brg_entropy import (
    reads_paleos_tables,
    recorded_in_config,
    recorded_in_tables,
)

log = logging.getLogger('fwl.' + __name__)

FLAT = 'flat'  # the only form before the option existed


def _key_liquidus_curve(key: str) -> str:
    """Liquidus of the P-S tables with ``key``: ``'exact'`` if the key names it, else ``'flat'``."""
    return 'exact' if '_liq=exact' in key else FLAT


def table_liquidus_curve(eos_dir: str) -> str | None:
    """Liquidus of the P-S tables in ``eos_dir``, from their key; None without a key."""
    from proteus.interior_struct.zalmoxis import _stored_ps_key

    key = _stored_ps_key(eos_dir)
    return None if key is None else _key_liquidus_curve(key)


def check_key_liquidus_curve(eos_dir: str, key: str, curve: str) -> None:
    """Raise RuntimeError when ``key``, of the P-S tables in ``eos_dir``, has another liquidus than
    ``curve``."""
    held = _key_liquidus_curve(key)
    if held != curve:
        raise RuntimeError(
            f'The P-S tables in {eos_dir} hold liquidus_curve = {held!r}, the run uses {curve!r}'
        )


def run_liquidus_curve(config: Config, output_dir: str) -> str:
    """Liquidus of the run in ``output_dir``, ``'flat'`` or ``'exact'``.

    A new run takes ``interior_struct.zalmoxis.liquidus_curve`` of ``config``. A resume takes the
    one of its P-S tables, or without a key that of ``init_coupler.toml``, where RuntimeError
    names a broken record. A resume that reads no PALEOS table takes the one of ``config``.
    """
    option = config.interior_struct.zalmoxis.liquidus_curve
    if not config.params.resume:
        return option
    if held := recorded_in_tables(output_dir, table_liquidus_curve):
        return held
    if not reads_paleos_tables(config):
        return option
    return recorded_in_config(output_dir, 'liquidus_curve', FLAT)


def resumed_liquidus_curve(config: Config, output_dir: str) -> str:
    """:func:`run_liquidus_curve`, with a WARNING when ``config`` names the other form."""
    option = config.interior_struct.zalmoxis.liquidus_curve
    curve = run_liquidus_curve(config, output_dir)
    if curve != option:
        log.warning(
            'Resumed run keeps its liquidus: liquidus_curve = %r, not %r of the config. '
            'Start a new run to change it.',
            curve,
            option,
        )
    return curve


def generator_keywords(curve: str) -> dict:
    """Keywords for the Zalmoxis table generators; none for ``'flat'``, which every Zalmoxis writes.

    RuntimeError when the installed Zalmoxis does not write ``curve``.
    """
    if curve == FLAT:
        return {}
    from zalmoxis import eos_export

    if curve not in getattr(eos_export, 'LIQUIDUS_CURVES', ()):
        raise RuntimeError(
            f'interior_struct.zalmoxis.liquidus_curve = {curve!r} needs a Zalmoxis with '
            'zalmoxis.eos_export.LIQUIDUS_CURVES; update fwl-zalmoxis'
        )
    return {'liquidus_curve': curve}
