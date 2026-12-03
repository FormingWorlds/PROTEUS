"""Core split of the bulk volatile inventory at core formation (``planet.core_split``)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from proteus.config import Config

from proteus.utils.constants import core_split_elements

log = logging.getLogger('fwl.' + __name__)


def _laws(cs) -> dict | None:
    """Law of each split element: an entry of ``law_file``, then a name of ``laws``."""
    laws = {}
    if cs.law_file is not None:
        from calliope.metal import load_partition_table

        table = load_partition_table(cs.law_file)
        laws = {el: table[el] for el in cs.elements if el in table}
    laws.update(cs.laws)
    return laws or None


def apply_core_split(config: Config, hf_row: dict) -> None:
    """Split the bulk H, C, N and S of the row between core and mantle.

    The budgets in ``<e>_kg_total`` are the bulk of the planet. CALLIOPE
    ``split_core_mantle`` divides each element of ``planet.core_split.elements`` between
    the solved core (``M_core``, the metal) and mantle (``M_mantle``, the silicate) at
    (``P_eq``, ``T_eq``, ``dIW``). The row keeps the bulk in ``<e>_kg_bulk`` and the core
    share in ``<e>_kg_core``, and ``<e>_kg_total`` becomes the mantle and atmosphere part,
    ``bulk - core``. It runs in every init pass, after the budgets of the pass; the last
    pass sets the values the run keeps.

    Parameters
    ----------
    config : Config
        Configuration of the run.
    hf_row : dict
        Helpfile row with the budgets of the pass and the solved ``M_core`` and
        ``M_mantle`` [kg]; updated in place.

    Raises
    ------
    ValueError
        No solved core or mantle mass in the row, or a split CALLIOPE refuses.
    """
    cs = config.planet.core_split
    if not cs.enabled:
        return
    m_metal, m_silicate = float(hf_row.get('M_core', 0.0)), float(hf_row.get('M_mantle', 0.0))
    if not (m_metal > 0.0 and m_silicate > 0.0):
        raise ValueError(
            f'the core split needs a solved structure: M_core {m_metal!r} kg, '
            f'M_mantle {m_silicate!r} kg'
        )
    from calliope.core_split import split_core_mantle

    bulk = {el: float(hf_row[el + '_kg_total']) for el in core_split_elements}
    core, _, flags = split_core_mantle(
        {el: bulk[el] for el in cs.elements},
        m_metal,
        m_silicate,
        dIW=cs.dIW,
        P_eq=cs.P_eq,
        T_eq=cs.T_eq,
        laws=_laws(cs),
    )
    for el in core_split_elements:
        hf_row[el + '_kg_bulk'] = bulk[el]
        hf_row[el + '_kg_core'] = core.get(el, 0.0)
        hf_row[el + '_kg_total'] = bulk[el] - hf_row[el + '_kg_core']
        hf_row[el + '_core_split_oor'] = float(flags[el]['out_of_range']) if el in core else 0.0
    hf_row['core_split_done'] = 1.0
    log.info(
        'Core split at M_core %.4e kg, M_mantle %.4e kg: core %s kg',
        m_metal,
        m_silicate,
        ', '.join(f'{el} {core[el]:.4e}' for el in cs.elements),
    )


def check_resume(config: Config, hf_row: dict) -> None:
    """Refuse to resume a run with the split on from a row the split did not write.

    The core inventory of a resumed run comes from its last helpfile row, and the split
    does not run again. A row with ``core_split_done`` other than 1 comes from a run
    without the split (or from before its columns existed), so its core holds nothing.

    Parameters
    ----------
    config : Config
        Configuration of the resumed run.
    hf_row : dict
        Helpfile row the run resumes from.

    Raises
    ------
    ValueError
        The split is on and the row was not written with it.
    """
    if not config.planet.core_split.enabled:
        return
    done = hf_row.get('core_split_done', 0.0)
    if done != 1.0:
        raise ValueError(
            'planet.core_split.enabled = true, but the run to resume was started without '
            f'the core split (core_split_done = {done!r} in its last helpfile row). Resume it '
            'with the split off, or start the run again with the split on.'
        )


def check_core_ledger(config: Config, hf_row: dict, prev_row: dict | None) -> None:
    """Assert the core split ledger on a row at the end of an iteration.

    Per element of the split: after the init stage (``prev_row`` given), ``<e>_kg_core``
    equals the value of the previous row, since nothing moves mass into or out of the core
    after the split. On a row without escape, trapping or a held condensate of the element,
    ``<e>_kg_total == <e>_kg_bulk - <e>_kg_core`` holds exactly, as the split wrote it and
    nothing else writes these totals; with any of them the totals move on purpose.

    Parameters
    ----------
    config : Config
        Configuration of the run.
    hf_row : dict
        Helpfile row at the end of the iteration.
    prev_row : dict or None
        Previous helpfile row after the init stage, None during it.

    Raises
    ------
    RuntimeError
        A core mass that changed after the init stage, or a total that is not bulk minus
        core on a row where nothing else writes it.
    """
    if not config.planet.core_split.enabled:
        return
    from proteus.outgas.trapping import trapping_active

    no_loss = float(hf_row.get('esc_kg_cumulative', 0.0)) == 0.0 and not trapping_active(config)
    for el in core_split_elements:
        core = hf_row[el + '_kg_core']
        if prev_row is not None and core != prev_row[el + '_kg_core']:
            raise RuntimeError(
                f'{el}_kg_core changed after the core split: {prev_row[el + "_kg_core"]!r} '
                f'to {core!r} kg'
            )
        held = float(hf_row.get(el + '_kg_condensed', 0.0)) != 0.0
        if no_loss and not held and hf_row[el + '_kg_total'] != hf_row[el + '_kg_bulk'] - core:
            raise RuntimeError(
                f'{el}_kg_total {hf_row[el + "_kg_total"]!r} kg is not bulk minus core '
                f'({hf_row[el + "_kg_bulk"]!r} - {core!r} kg) on a row without escape'
            )
