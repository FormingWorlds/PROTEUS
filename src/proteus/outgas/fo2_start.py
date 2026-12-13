"""Start an O-budget run at a buffer offset.

With ``planet.fO2_source = 'from_O_budget'`` and ``planet.elements.O_mode = 'ic_chemistry'``
the first outgassing call takes the free O (atmosphere and dissolved volatiles, in
atmodeller also condensates) that the planet holds at the fixed offset ``outgas.fO2_shift_IW``
as ``O_kg_seed`` [kg]. With ``planet.elements.O_seed_at = 'reference'`` (the default) that
seed is made on the start row at ``O_seed_T``, fully molten and without condensates; with
``'start'`` on the start row as it is. Every later call takes the O budget as input: the
seed less the escaped O. The derived offset ``fO2_shift_IW_derived`` then moves as the
planet cools, the melt freezes and the gas escapes.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Callable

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


def _seed_mass(hf_row: dict) -> float:
    """O mass [kg] of a buffered seed solve; RuntimeError unless finite and positive."""
    O_kg = float(hf_row['O_kg_total'])
    if not (np.isfinite(O_kg) and O_kg > 0.0):
        raise RuntimeError(
            f'O_kg_seed must be finite and positive, the seed call gave {O_kg} kg'
        )
    return O_kg


def store_seed(hf_row: dict) -> None:
    """Keep the O mass [kg] of the seed call as ``O_kg_seed``.

    Raises
    ------
    RuntimeError
        If ``O_kg_total`` is not finite and positive; nothing is stored.
    """
    O_kg = _seed_mass(hf_row)
    hf_row['O_kg_seed'] = O_kg
    log.info('O budget seeded at the start offset: O_kg_seed = %.6e kg', O_kg)


def start_shift_limit(u: float) -> float:
    """Largest accepted distance [dex] of a derived offset from the start offset:
    ``START_SHIFT_FLOOR_DEX`` or ``CLOSURE_WARN_FACTOR`` times the uncertainty ``u`` [dex],
    whichever is larger; a NaN ``u`` leaves the floor, an infinite one no limit."""
    return max(START_SHIFT_FLOOR_DEX, CLOSURE_WARN_FACTOR * u if not np.isnan(u) else 0.0)


def speciation(hf_row: dict) -> str:
    """Short text of a solved state: surface pressure, O2 mass share of the O, and the
    H2/H2O and CO/CO2 partial-pressure ratios."""

    def ratio(a: str, b: str) -> float:
        den = float(hf_row.get(f'{b}_bar', 0.0))
        return float(hf_row.get(f'{a}_bar', 0.0)) / den if den > 0.0 else np.nan

    O_kg = float(hf_row.get('O_kg_total', 0.0))
    o2 = float(hf_row.get('O2_kg_atm', 0.0)) / O_kg if O_kg > 0.0 else np.nan
    return (
        f'P_surf {float(hf_row.get("P_surf", np.nan)):.4g} bar, O2 {o2:.3g} of the O, '
        f'H2/H2O {ratio("H2", "H2O"):.3g}, CO/CO2 {ratio("CO", "CO2"):.3g}'
    )


@contextmanager
def _condensates_off(config: Config):
    """Turn the atmodeller condensates off for the solves inside, and back on after."""
    atm = config.outgas.atmodeller
    if config.outgas.module != 'atmodeller' or not atm.include_condensates:
        yield
        return
    atm.include_condensates = False
    try:
        yield
    finally:
        atm.include_condensates = True


def _molten_copy(hf_row: dict, T_ref: float, O_kg: float = 0.0) -> dict:
    """Copy of the row at ``T_ref`` [K], fully molten; a positive O mass [kg] makes it an
    O-budget solve of that mass, zero a buffered solve."""
    copy = dict(hf_row, T_magma=T_ref, Phi_global=1.0, O_kg_seed=O_kg)
    if O_kg > 0.0:
        copy['O_kg_total'] = O_kg
    return copy


def _seed_at_start(hf_row: dict, solve: Callable[[dict], None], T0: float) -> None:
    """Buffered solve of the row as it is; its O is the seed, made at ``T0`` [K]."""
    solve(hf_row)
    store_seed(hf_row)
    hf_row['T_O_seed'] = T0


def seed_call(config: Config, hf_row: dict, solve: Callable[[dict], None]) -> float | None:
    """Make the O seed of the start mode and fill the row; ``solve(row)`` runs the chemistry
    on ``row`` in place.

    With ``planet.elements.O_seed_at = 'start'`` the row solved at ``outgas.fO2_shift_IW``
    gives the seed. With ``'reference'`` that solve runs on a copy of the row at ``O_seed_T``,
    fully molten and without condensates (solve 1); the copy solved from that O must give
    the start offset back within ``start_shift_limit`` (solve 2); row 0 is the O-budget
    solve of the seed at the start state (solve 3). A solve that raises, or solve 2 off the
    start offset, seeds at the start row instead and logs a WARNING. ``T_O_seed`` [K] is
    the temperature of the seed made: ``O_seed_T``, or ``T_magma`` clipped to
    ``outgas.T_floor``.

    Returns
    -------
    float or None
        O budget [kg] of the row's O-budget solve, or None when the row is the buffered seed.

    Raises
    ------
    RuntimeError
        On a resume, as a seed made now would hold the O of a later state, and when the
        seed at the start row fails.
    """
    if config.params.resume:
        raise RuntimeError(
            'The fO2 start mode finds no O seed (O_kg_seed) in the helpfile of this resume; '
            'a seed made now would hold the O of a later state. Start the run again, or set '
            'planet.elements.O_mode = "kg" with the O budget.'
        )
    offset = float(config.outgas.fO2_shift_IW)
    T0 = max(float(hf_row['T_magma']), float(config.outgas.T_floor))
    if config.planet.elements.O_seed_at == 'start':
        _seed_at_start(hf_row, solve, T0)
        return None
    T_ref = float(config.planet.elements.O_seed_T)
    start, step, spec = dict(hf_row), 1, 'no seed state'
    try:
        with _condensates_off(config):
            seed = _molten_copy(start, T_ref)
            solve(seed)
            spec, O_kg = speciation(seed), _seed_mass(seed)
            step, check = 2, _molten_copy(start, T_ref, O_kg)
            solve(check)
        shift = abs(float(check['fO2_shift_IW_derived']) - offset)
        limit = start_shift_limit(float(check['fO2_shift_uncertainty']))
        if not shift <= limit:
            raise RuntimeError(f'the seed gives the start offset back to {shift:.3e} dex')
        step = 3
        hf_row.update(O_kg_seed=O_kg, O_kg_total=O_kg)
        solve(hf_row)
    except (RuntimeError, ValueError) as err:
        hf_row.clear()
        hf_row.update(start)
        log.warning(
            'O seed at T_ref = %.1f K failed in solve %d of 3 (%s; %s): seeding at the start '
            'state, T = %.1f K, offset %+.3f',
            T_ref, step, err, spec, T0, offset,
        )  # fmt: skip
        try:
            _seed_at_start(hf_row, solve, T0)
        except (RuntimeError, ValueError) as err_start:
            raise RuntimeError(
                f'The O seed failed at T_ref = {T_ref} K (solve {step}: {err}) and at the '
                f'start state, T = {T0} K: {err_start}'
            ) from err_start
        return None
    hf_row['T_O_seed'] = T_ref
    moved = float(hf_row['fO2_shift_IW_derived']) - offset
    log.info(
        'O budget seeded at %+.3f at T_ref = %.1f K (%s): O_kg_seed = %.6e kg; row 0 at '
        'T = %.1f K holds it at %+.3f dex from the start offset',
        offset, T_ref, spec, O_kg, T0, moved,
    )  # fmt: skip
    return O_kg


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
        limit = start_shift_limit(u)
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
