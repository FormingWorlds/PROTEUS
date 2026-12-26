"""Power that a fast gas loss needs, over the power that star and interior can give.

ZEPHYRUS caps boil-off and the loss through the inner Lagrange point at the power
at hand while ``escape.zephyrus.bolometric_limit`` is on. This module writes its
budget to the helpfile row and warns when a loss without the limit asks for more.
"""

from __future__ import annotations

import logging
import math

from proteus.escape.dispatcher import FLAG_BITS

log = logging.getLogger('fwl.' + __name__)

# Rate branches under the energy limit, and the budget each one has in the
# ``energy`` diagnostics of ZEPHYRUS.
BUDGET_KEYS = {'boiloff': 'boiloff', 'roche_overflow': 'nozzle'}

# Power ratio above which a loss asks for too much; the margin covers round-off at the limit.
RATIO_WARN = 1.0 + 1e-9


def clear_budget(hf_row: dict) -> None:
    """Record a step without an energy budget: 0 in both columns and no ``energy_limited`` flag."""
    hf_row['esc_energy_ratio'] = hf_row['esc_limit_interior'] = 0.0
    flags = int(hf_row.get('esc_flags', 0.0))
    hf_row['esc_flags'] = float(flags & ~FLAG_BITS['energy_limited'])


def store_budget(hf_row: dict, result) -> None:
    """Write the energy budget of a dispatched loss to the helpfile row.

    ``esc_energy_ratio`` [1] is the rate over the one that star and interior pay for, inf
    without any power. ``esc_limit_interior`` [kg s-1] is the rate that the interior alone
    pays for. Both are 0 without loss and for a rate that has no such limit. If the heat of
    the gas pays for its lift and its speed, they are 0 and -1. On an eccentric orbit both
    limits are means over the orbit. The nozzle counts the phases that lose gas, and a phase that
    needs no power with its gas flow. Boil-off counts each phase with at most its gas flow, and
    reports the limit at apoapsis if the limit acts nowhere. So 0 and -1 mean that no phase
    needs power.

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
    limit, interior = float(budget['rate_limit_kg_s']), float(budget['rate_interior_kg_s'])
    hf_row['esc_energy_ratio'] = float(result.mdot) / limit if limit > 0.0 else math.inf
    hf_row['esc_limit_interior'] = interior if math.isfinite(interior) else -1.0


def warn_energy_ratio(hf_row: dict) -> bool:
    """Warn when a loss needs more power than there is, and return whether it was logged."""
    ratio = hf_row['esc_energy_ratio']
    if not ratio > RATIO_WARN:
        return False
    log.warning(
        'At %.4g yr the gas loss needs more power than star and interior give '
        '(esc_energy_ratio = %.10g). It is too fast, so do not read its duration as a result. '
        'escape.zephyrus.bolometric_limit = true caps it. See this column for the later steps',
        hf_row['Time'],
        ratio,
    )
    return True
