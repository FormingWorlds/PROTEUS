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

# Rate over its limit, and power ratio, above which a loss is too fast; covers round-off.
RATIO_WARN = 1.0 + 1e-9


def clear_budget(hf_row: dict) -> None:
    """Record a step without an energy budget: 0 in both columns, no flag and no warning."""
    hf_row['esc_energy_ratio'] = hf_row['esc_limit_interior'] = 0.0
    hf_row['_esc_too_fast'] = False
    flags = int(hf_row.get('esc_flags', 0.0))
    hf_row['esc_flags'] = float(flags & ~FLAG_BITS['energy_limited'])


def store_budget(hf_row: dict, result) -> None:
    """Write the energy budget of a dispatched loss to the helpfile row.

    ``esc_energy_ratio`` [1] is the power that the loss needs over the power of star and interior,
    both as means over the part of the orbit that loses gas. It is inf if the loss needs power and
    there is none. ``esc_limit_interior`` [kg s-1] is the rate that the interior alone pays for.
    Both columns are 0 without loss and for a rate that has no such limit. The ratio is 0 if no
    point that loses gas needs power. The interior limit is -1 if the gas needs no power on the
    whole orbit, or for a Roche-lobe loss on the part that loses gas.

    On an eccentric orbit ``esc_limit_interior`` is the mean over the whole orbit of the smaller
    of gas flow and interior limit, 0 where no gas leaves. If this limit acts nowhere, it is the
    mean rate at which it starts to act: for boil-off the limit at apoapsis, for a Roche-lobe loss
    the mean flow times the 1 factor at which the first point of the orbit reaches its limit.

    ``_esc_too_fast`` is true if the mean rate is above ``RATIO_WARN`` times the mean rate with
    the energy limit at each point of the orbit. So it is true for a ratio above 1 by more than
    round-off, and also for a ratio below 1 if the loss is too fast on a part of an eccentric
    orbit. :func:`warn_energy_ratio` reads it, and the helpfile does not keep it.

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
    needed, available = budget['power_needed_W'], budget['power_available_W']
    interior = float(budget['rate_interior_kg_s'])
    dark = math.inf if needed > 0.0 else 0.0
    hf_row['esc_energy_ratio'] = float(needed / available) if available > 0.0 else dark
    hf_row['esc_limit_interior'] = interior if math.isfinite(interior) else -1.0
    hf_row['_esc_too_fast'] = bool(result.mdot > RATIO_WARN * budget['rate_limit_kg_s'])


def warn_energy_ratio(hf_row: dict) -> bool:
    """Warn of a loss above the energy limit at any point of the orbit; return if it was logged."""
    if not hf_row.get('_esc_too_fast'):  # absent until escape has run
        return False
    log.warning(
        'At %.4g yr the gas loss needs more power than star and interior give, on all or a part '
        'of the orbit (esc_energy_ratio = %.10g, ratio of the mean powers while gas leaves). '
        'It is too fast, so do not read its duration as a result. '
        'escape.zephyrus.bolometric_limit = true caps it. This warning comes once. Later rows '
        'with a ratio above 1 are too fast too, but no column shows a loss that is too fast on '
        'only a part of an eccentric orbit',
        hf_row['Time'],
        hf_row['esc_energy_ratio'],
    )
    return True
