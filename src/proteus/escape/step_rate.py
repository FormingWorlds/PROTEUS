"""The escape rate that sizes the loss of one step (``escape.step_rate``).

The escape module gives the rate at the end of the step. With ``step_rate = "mean"`` the loss
is the step length times the mean of that rate and the rate of the row before (trapezoid rule),
as long as both rates belong to the same atmosphere.
"""

from __future__ import annotations

import logging
from math import isfinite
from typing import TYPE_CHECKING

from proteus.utils.constants import element_list

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# Values of the column ``esc_rate_state``: the atmosphere the reported rate belongs to.
NO_RATE = 0.0
RATE_EXCHANGING = 1.0
RATE_FROZEN = 2.0

RATE_KEYS = ('esc_rate_total', *(f'esc_rate_{e}' for e in element_list))


def start_rates(config: Config, hf_row: dict, state: float) -> dict | None:
    """Escape rates at the start of the step [kg s-1], read before the escape module runs.

    Parameters
    ----------
    config : Config
        Run configuration.
    hf_row : dict
        Helpfile row that still holds the escape columns of the row before.
    state : float
        ``RATE_EXCHANGING``, or ``RATE_FROZEN`` when escape draws on the atmosphere alone.

    Returns
    -------
    rates : dict or None
        None when the end rate counts alone: with ``step_rate = "end"``, when the row before
        has no rate of the same atmosphere (its ``esc_rate_state`` is not ``state``), or, with
        a warning, when it lacks a rate column.

    Raises
    ------
    ValueError
        If the row before claims a rate that is not finite, or a negative bulk rate.
    """
    if config.escape.step_rate != 'mean' or hf_row.get('esc_rate_state', NO_RATE) != state:
        return None
    missing = [k for k in RATE_KEYS if k not in hf_row]
    if missing:
        log.warning('This escape step uses its end rate alone: no column %s', missing)
        return None
    rates = {k: float(hf_row[k]) for k in RATE_KEYS}
    bad = [k for k, r in rates.items() if not isfinite(r)]
    if bad or rates['esc_rate_total'] < 0.0:
        raise ValueError(
            f'The row before the step holds invalid escape rates: {bad or ["esc_rate_total"]}'
        )
    return rates


def mean_rates(hf_row: dict, start: dict | None) -> dict | None:
    """Mean of the escape rates at the start and at the end of the step [kg s-1].

    None when the end rates of ``hf_row`` count alone: without ``start``, or when the escape
    module found no rate. A negative element rate counts as 0, as in the loss of an element.
    """
    if start is None or hf_row['esc_rate_state'] == NO_RATE:
        return None
    return {
        k: 0.5 * (max(0.0, start[k]) + max(0.0, float(hf_row.get(k, 0.0)))) for k in RATE_KEYS
    }


def check_mean_loss(
    booked_kg: float,
    lost: dict,
    start: dict,
    end: dict,
    reach: dict,
    before_kg: float,
    clamp: float,
    max_frac: float,
) -> None:
    """Check that the mass that left on a step lies between the losses at its two rates.

    Each element must lose at least the smaller of its losses at the start and at the end rate,
    or all that escape can reach of it, and at most the larger one. The cap lets the share
    ``max_frac / clamp`` of both through. The booked loss lies between the sums of these bounds.
    The slack for round-off is 1 kg plus 1e-12 of ``before_kg`` plus 1e-9 of the upper bound.

    Parameters
    ----------
    booked_kg : float
        Mass that the step books as escaped [kg].
    lost : dict
        Mass that each element lost [kg]; negative where a total rose to its trapped mass.
    start, end : dict
        Mass of each element that the rate at the start and at the end asks for [kg].
    reach : dict
        Mass of each element that escape can take on the step [kg].
    before_kg : float
        Sum of the element totals before the step [kg], which sets their round-off.
    clamp : float
        Requested loss as a fraction of the reservoir, ``esc_clamp_frac`` [1].
    max_frac : float
        Largest share of the reservoir one step may remove [1].

    Raises
    ------
    RuntimeError
        If the loss of an element or the booked loss lies outside its bounds.
    """
    kept = max_frac / clamp if clamp > max_frac else 1.0
    low_sum = high_sum = 0.0
    bounds = {}
    for e, kg in lost.items():
        low, high = sorted((kept * start[e], kept * end[e]))
        low = min(low, reach[e])
        bounds[e] = (max(0.0, kg), low, high)
        low_sum, high_sum = low_sum + low + min(0.0, kg), high_sum + high
    bounds['all elements'] = (booked_kg, low_sum, high_sum)
    for name, (kg, low, high) in bounds.items():
        slack = 1.0 + 1e-12 * before_kg + 1e-9 * high
        if not low - slack <= kg <= high + slack:
            raise RuntimeError(
                f'The escape loss of this step for {name}, {kg:.6e} kg, lies outside the '
                f'losses at its start and end rates, {low:.6e} to {high:.6e} kg.'
            )
