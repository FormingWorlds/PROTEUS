"""The escape rate that sizes the loss of one step (``escape.step_rate``).

The escape module gives the rate at the end of the step. With ``step_rate = "mean"`` the loss
is the step length times the mean of that rate and the rate of the row before (trapezoid rule),
as long as both rates belong to the same atmosphere.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from proteus.utils.constants import element_list

if TYPE_CHECKING:
    from proteus.config import Config

# Values of the column ``esc_rate_state``: the atmosphere the reported rate belongs to.
NO_RATE = 0.0
RATE_EXCHANGING = 1.0
RATE_FROZEN = 2.0

RATE_KEYS = ('esc_rate_total', *(f'esc_rate_{e}' for e in element_list))


def _read_rates(row: dict) -> tuple[dict, list]:
    """Bulk and element escape rates of a row [kg s-1], and the names of those that are
    negative or not finite."""
    rates = {k: float(row.get(k, 0.0)) for k in RATE_KEYS}
    return rates, [k for k, r in rates.items() if not (np.isfinite(r) and r >= 0.0)]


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
        If the row before claims a rate that is negative or not finite.
    """
    if config.escape.step_rate != 'mean' or hf_row.get('esc_rate_state', NO_RATE) != state:
        return None
    rates, bad = _read_rates(hf_row)
    if bad:
        raise ValueError(f'The row before the step holds invalid escape rates: {bad}')
    return rates


def loss_rates(hf_row: dict, start: dict | None) -> dict:
    """Escape rates that size the loss of the step [kg s-1].

    Returns ``hf_row`` itself when its end rates count alone, otherwise a new dictionary with
    the mean of ``start`` and the end rates. An end rate that is negative or not finite sets
    ``esc_rate_state`` to ``NO_RATE``.
    """
    end, bad = _read_rates(hf_row)
    if bad:
        hf_row['esc_rate_state'] = NO_RATE
    if start is None or hf_row['esc_rate_state'] == NO_RATE:
        return hf_row
    return {k: 0.5 * (start[k] + end[k]) for k in RATE_KEYS}


def check_mean_loss(
    loss_kg: float, start_kg: float, end_kg: float, clamp: float, max_frac: float
) -> None:
    """Check that a loss sized by the mean rate lies between the losses at its two rates.

    Parameters
    ----------
    loss_kg : float
        Loss of the step after the cap [kg].
    start_kg, end_kg : float
        Mass that the rate at the start and at the end asks for over the step [kg].
    clamp : float
        Requested loss as a fraction of the reservoir, ``esc_clamp_frac`` [1].
    max_frac : float
        Largest share of the reservoir one step may remove [1].

    Raises
    ------
    RuntimeError
        If the loss lies outside the two losses, times the share the cap lets through.
    """
    kept = max_frac / clamp if clamp > max_frac else 1.0
    low, high = sorted((kept * start_kg, kept * end_kg))
    if not low * (1.0 - 1e-12) <= loss_kg <= high * (1.0 + 1e-12):
        raise RuntimeError(
            f'The escape loss of this step, {loss_kg:.6e} kg, lies outside the losses at its '
            f'start and end rates, {low:.6e} to {high:.6e} kg.'
        )
