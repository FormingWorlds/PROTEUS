"""The escape rate that sizes the loss of one step (``escape.step_rate``).

The escape module gives the rate at the end of the step. With ``step_rate = "mean"`` the loss
is the step length times the mean of that rate and the rate of the row before (trapezoid rule),
as long as both rates belong to the same atmosphere.
"""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING

from proteus.utils.constants import element_list

if TYPE_CHECKING:
    from proteus.config import Config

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
        None when the end rate counts alone: with ``step_rate = "end"``, or when the row
        before has no rate of the same atmosphere (its ``esc_rate_state`` is not ``state``).

    Raises
    ------
    ValueError
        If the row before claims a rate that is not finite, or a negative bulk rate.
    """
    if config.escape.step_rate != 'mean' or hf_row.get('esc_rate_state', NO_RATE) != state:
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
    booked_kg: float, lost: dict, asked: dict, reach: dict, before: dict, kept: float
) -> None:
    """Check that a step took the mean of the losses at its start and end rates.

    Each element must lose the share ``kept`` of the mass that its mean rate asks for, or all
    that escape can reach of it. An element whose total rose to its trapped mass lost nothing.
    The slack for round-off is 1 kg plus 1e-12 of the element total before the step plus 1e-9
    of the loss. The booked mass must equal the sum of the changes within the sum of the slacks.

    Parameters
    ----------
    booked_kg : float
        Mass that the step books as escaped [kg].
    lost : dict
        Mass that each element lost [kg]; negative where a total rose to its trapped mass.
    asked : dict
        Mass of each element that its mean rate asks for [kg].
    reach : dict
        Mass of each element that escape can take on the step [kg].
    before : dict
        Total of each element before the step [kg].
    kept : float
        Share of the request that the cap lets through, in (0, 1] [1].

    Raises
    ------
    RuntimeError
        If an element or the booked mass misses its value, or one of them is not finite.
    """
    slacks = 0.0
    for e, kg in asked.items():
        due = max(0.0, min(kept * kg, reach[e]))
        gone = lost.get(e, 0.0)
        slack = 1.0 + 1e-12 * abs(before[e]) + 1e-9 * due
        slacks += slack
        if not abs(max(0.0, gone) - due) <= slack:
            raise RuntimeError(
                f'Escape took {gone:.6e} kg of {e} on this step, but the mean of its start '
                f'and end rates gives {due:.6e} kg.'
            )
    total = max(0.0, sum(lost.values()))
    if not abs(booked_kg - total) <= slacks:
        raise RuntimeError(
            f'Escape booked {booked_kg:.6e} kg on this step, but the elements lost '
            f'{total:.6e} kg at the mean of the start and end rates.'
        )
