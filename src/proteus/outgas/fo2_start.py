"""Start an O-budget run at a buffer offset.

With ``planet.fO2_source = 'from_O_budget'`` and ``planet.elements.O_mode = 'ic_chemistry'``
the first outgassing call solves at the fixed offset ``outgas.fO2_shift_IW`` and stores the
free O it holds (atmosphere and dissolved volatiles, in atmodeller also condensates) as
``O_kg_seed`` [kg]. Every later call takes the O budget as input: the seed less the escaped
O. The derived offset ``fO2_shift_IW_derived`` then moves as the melt freezes and the gas
escapes.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# Warnings: O closure above this many solver bounds; offset of the init stage from the start
# above max(floor, factor * fO2_shift_uncertainty) [dex]; fO2_shift_uncertainty crossing [dex].
CLOSURE_WARN_FACTOR = 10.0
START_SHIFT_FLOOR_DEX = 1.0e-3
FO2_UNCERTAINTY_WARN_DEX = 0.1


def seeds_o_budget(config: Config) -> bool:
    """Whether the run starts at ``outgas.fO2_shift_IW`` and then conserves the O it held."""
    return (
        config.planet.fO2_source == 'from_O_budget'
        and config.planet.elements.O_mode == 'ic_chemistry'
    )


def seed_due(config: Config, hf_row: dict) -> bool:
    """Whether this outgassing call is the seed call: start mode, no positive ``O_kg_seed``."""
    return seeds_o_budget(config) and not float(hf_row.get('O_kg_seed', 0.0)) > 0.0


def call_fO2_source(config: Config, hf_row: dict) -> str:
    """fO2 source of this outgassing call.

    ``'user_constant'`` at the seed call, else ``config.planet.fO2_source``.
    """
    return 'user_constant' if seed_due(config, hf_row) else config.planet.fO2_source


def store_seed(hf_row: dict) -> None:
    """Keep the O mass [kg] of the seed call as ``O_kg_seed``.

    Raises
    ------
    RuntimeError
        If ``O_kg_total`` is not finite and positive; nothing is stored.
    """
    O_kg = float(hf_row['O_kg_total'])
    if not (np.isfinite(O_kg) and O_kg > 0.0):
        raise RuntimeError(
            f'O_kg_seed must be finite and positive, the seed call gave {O_kg} kg'
        )
    hf_row['O_kg_seed'] = O_kg
    log.info('O budget seeded at the start offset: O_kg_seed = %.6e kg', O_kg)


def closure_bound(config: Config, O_budget: float) -> float:
    """Return the O closure warning bound [kg]: 10 times the CALLIOPE acceptance bound
    ``solver_rtol * O_budget`` of the O budget [kg] passed to the solve."""
    return CLOSURE_WARN_FACTOR * config.outgas.solver_rtol * O_budget


def check_conserving_call(
    config: Config, hf_row: dict, *, initial: bool, prev_uncertainty: float, O_budget: float
) -> None:
    """Check a conserving call of the start mode and warn; only a broken O total raises.

    The O closure ``|O_res|`` [kg] warns above ``closure_bound`` of ``O_budget`` [kg], the
    O passed to the solve (``O_kg_total`` less trapped and held O). In the init stage the
    derived offset warns when it differs from ``outgas.fO2_shift_IW`` by more than
    ``START_SHIFT_FLOOR_DEX`` or ``CLOSURE_WARN_FACTOR`` times ``fO2_shift_uncertainty``
    [dex], whichever is larger; a NaN uncertainty (atmodeller) leaves the floor, an infinite
    one (O fixes no offset) no limit.
    ``fO2_shift_uncertainty`` warns when it crosses ``FO2_UNCERTAINTY_WARN_DEX`` up or down
    from ``prev_uncertainty``, the value of the previous call.

    Raises
    ------
    RuntimeError
        If ``O_kg_total`` is not finite and non-negative.
    """
    O_kg = float(hf_row['O_kg_total'])
    if not (np.isfinite(O_kg) and O_kg >= 0.0):
        raise RuntimeError(f'O_kg_total of the conserving call is {O_kg} kg')
    res = abs(float(hf_row['O_res']))
    bound = closure_bound(config, O_budget)
    if not res <= bound:
        log.warning('O closure |O_res| = %.3e kg is above %.3e kg', res, bound)
    u = float(hf_row['fO2_shift_uncertainty'])
    if initial:
        shift = abs(float(hf_row['fO2_shift_IW_derived']) - config.outgas.fO2_shift_IW)
        limit = max(START_SHIFT_FLOOR_DEX, CLOSURE_WARN_FACTOR * u if not np.isnan(u) else 0.0)
        level = logging.INFO if shift <= limit else logging.WARNING
        log.log(level, 'Derived offset differs from the start offset by %.3e dex', shift)
    if not np.isnan(u) and (u > FO2_UNCERTAINTY_WARN_DEX) != (
        prev_uncertainty > FO2_UNCERTAINTY_WARN_DEX
    ):
        log.warning(
            'fO2_shift_uncertainty %s %.1f dex: %.3f dex at %.2e yr',
            'rises above' if u > FO2_UNCERTAINTY_WARN_DEX else 'falls below',
            FO2_UNCERTAINTY_WARN_DEX,
            u,
            float(hf_row['Time']),
        )
