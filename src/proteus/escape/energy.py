"""Power that a fast gas loss needs, over the power that star and interior can give.

ZEPHYRUS caps boil-off and the loss through the inner Lagrange point at the power
at hand while ``escape.zephyrus.bolometric_limit`` is on. This module writes its
budget to the helpfile row and warns when a loss without the limit asks for more.
"""

from __future__ import annotations

import logging
import math

log = logging.getLogger('fwl.' + __name__)

# Rate branches under the energy limit, and the budget each one has in the
# ``energy`` diagnostics of ZEPHYRUS.
BUDGET_KEYS = {'boiloff': 'boiloff', 'roche_overflow': 'nozzle'}

# Power ratio above which a loss asks for too much; the margin covers round-off at the limit.
RATIO_WARN = 1.0 + 1e-9


def store_budget(hf_row: dict, result) -> None:
    """Write the energy budget of a dispatched loss to the helpfile row.

    Sets ``esc_energy_ratio``, the power that the loss needs over the power of star
    and interior [1], and ``esc_limit_interior``, the rate that the interior heat
    alone can pay for [kg s-1]. Both are 0 without loss and for the rates that do not
    fall under the limit. Where the gas pays for its whole lift with its own heat, the
    ratio is 0 and the rate is -1, as no limit exists.

    Parameters
    ----------
    hf_row : dict
        Helpfile row of this iteration, updated in place.
    result : zephyrus.EscapeResult
        Verdict of the dispatcher.
    """
    hf_row['esc_energy_ratio'] = hf_row['esc_limit_interior'] = 0.0
    key = BUDGET_KEYS.get(result.rate_branch)
    if key is None or result.mdot <= 0.0:
        return
    budget = result.diagnostics['energy'][key]
    interior = float(budget['rate_interior_kg_s'])
    hf_row['esc_energy_ratio'] = float(result.mdot / budget['rate_limit_kg_s'])
    hf_row['esc_limit_interior'] = interior if math.isfinite(interior) else -1.0


def warn_energy_ratio(hf_row: dict) -> bool:
    """Warn when a loss needs more power than there is, and return whether it was logged."""
    ratio = hf_row['esc_energy_ratio']
    if not ratio > RATIO_WARN:
        return False
    log.warning(
        'At %.4g yr the gas loss needs more power than star and interior give '
        '(esc_energy_ratio = %.6g). It is too fast, so do not read its duration as a result. '
        'escape.zephyrus.bolometric_limit = true caps it. See this column for the later steps',
        hf_row['Time'],
        ratio,
    )
    return True
