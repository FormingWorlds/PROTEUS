"""Gas mass per surface pressure in the outgassing step.

The outgassing codes take ``M = 4 pi R_int^2 P_surf / gravity`` for the gas mass above the
ground. A hydrostatic shell holds ``c`` times that mass (``atmos_clim.gas_shell``). With
``outgas.spherical_mass`` they get the gravity ``gravity / c`` instead, so that the mass that
belongs to a pressure is the mass of the shell. ``c`` comes from the last AGNI column, the one
of the row before. Where the new column of a row has another ``c``, the row repeats the
outgassing and the column until the 2 agree (``settle_mass_factor``).
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Callable

from proteus.utils.constants import gas_list

if TYPE_CHECKING:
    from proteus.atmos_clim.common import Atmos_t
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# Largest relative difference [1] between the gas mass of a row and the shell of its column
MASS_TOL = 5e-3
# A row makes a pass above this difference, below MASS_TOL to leave room for the integral of c
_PASS_ABOVE = 0.8 * MASS_TOL
_MAX_PASSES = 5
# Share of the change of ln(c) that a pass takes. The new pressure moves ln(c) back by k times
# that share, with k from 0 (thin gas) to 0.6 (heavy gas), so a pass leaves at most 23 %.
PASS_WEIGHT = 0.77


def flat_layer_reason(config: Config) -> str:
    """Why every row of this run uses a flat layer; empty when the run uses the shell."""
    if not config.outgas.spherical_mass:
        return 'outgas.spherical_mass = false'
    if config.outgas.module == 'atmodeller':
        return 'atmodeller has no other geometry'
    if config.atmos_clim.module != 'agni':
        return 'only AGNI gives the mass of the shell'
    return ''


def log_mass_rule(config: Config) -> None:
    """Log which gas mass per surface pressure the run uses."""
    reason = flat_layer_reason(config)
    log.info(
        'Gas mass per surface pressure: %s',
        f'a flat layer ({reason})'
        if reason
        else 'the shell of the last AGNI column (outgas.spherical_mass = true)',
    )


def _valid_factor(factor: float) -> float:
    """Check a mass factor [1] of the helpfile; 0 is no record and gives 1, the flat layer."""
    if not 0.0 <= factor < math.inf:
        raise ValueError(
            f'atm_mass_factor or atm_mass_factor_used is {factor} in the helpfile, no gas mass factor'
        )
    return float(factor) or 1.0


def column_factor(config: Config, hf_row: dict) -> float:
    """Mass factor [1] that the outgassing takes from the last AGNI column.

    It is 1, the flat layer, for the settings of ``flat_layer_reason`` and before the first
    column. A column whose mass depends on where it ends (``atm_extended``) also gives 1.
    """
    if flat_layer_reason(config) or hf_row.get('atm_extended', 0.0) != 0.0:
        return 1.0
    return _valid_factor(hf_row.get('atm_mass_factor', 0.0))


def update_mass_factor(
    config: Config, hf_row: dict, *, initial: bool, weight: float = 1.0
) -> None:
    """Take the mass factor of the last column and move the pressures of the row onto it.

    Called before each outgassing solve. The gas masses stay as they are and every
    pressure [bar] changes by the ratio of the old to the new factor. This keeps an atmosphere
    in balance that no solve updates in this step (a frozen mantle, a sealed crust).

    Parameters
    ----------
    config : Config
        Configuration object.
    hf_row : dict
        Helpfile row of this iteration; ``atm_mass_factor_used`` and the pressures are updated.
    initial : bool
        Whether the run is in its init stage. A new factor then clears ``O_kg_seed``: the
        oxygen budget is seeded again, and the run starts at the configured fO2.
    weight : float
        Share of the change of ln(c) that the row takes [1].
    """
    old = _valid_factor(hf_row.get('atm_mass_factor_used', 0.0))
    new = column_factor(config, hf_row)
    if weight != 1.0:
        new = old * (new / old) ** weight
    # After the init stage each row of this version holds a factor
    older_row = not (initial or hf_row.get('atm_mass_factor_used'))
    if older_row and not flat_layer_reason(config):
        log.warning(
            'The resumed run took the gas mass of a flat layer. It goes on with the shell of '
            'the AGNI column, which can change the pressure; outgas.spherical_mass = false keeps '
            'the flat layer.'
        )
    hf_row['atm_mass_factor_used'] = new
    if new == old:
        return
    for key in ('P_surf', 'P_vol', 'P_vap'):
        hf_row[key] = float(hf_row.get(key, 0.0)) * old / new
    for s in gas_list:
        hf_row[f'{s}_bar'] = float(hf_row.get(f'{s}_bar', 0.0)) * old / new
    if initial:
        hf_row['O_kg_seed'] = 0.0


def gas_gravity(hf_row: dict) -> float:
    """Gravity [m s-2] that ties gas mass to pressure, ``P = M g / (4 pi R_int^2)``.

    ``gravity`` over the mass factor of this step (``atm_mass_factor_used``).
    """
    return float(hf_row['gravity']) / _valid_factor(hf_row.get('atm_mass_factor_used', 0.0))


def _mass_error(config: Config, hf_row: dict) -> float:
    """Gas mass of the row over that of the shell of its column, minus 1 [1]; 0 without gas."""
    if not hf_row['P_surf'] > 0.0:
        return 0.0
    return hf_row['atm_mass_factor_used'] / column_factor(config, hf_row) - 1.0


def settle_mass_factor(
    config: Config, hf_row: dict, atmos_o: Atmos_t, solve_pass: Callable[[], None]
) -> None:
    """Repeat the outgassing and the AGNI column until the gas mass fits the column.

    Called after the first column of a row. A column that does not converge in a pass is
    dropped: the row goes back to its last converged column and makes no more passes. A row
    that ends more than ``MASS_TOL`` off gets the flag ``atm_mass_unsettled`` and a warning.

    Parameters
    ----------
    config : Config
        Configuration object.
    hf_row : dict
        Helpfile row of this iteration; gets ``atm_mass_passes`` and ``atm_mass_unsettled``.
    atmos_o : Atmos_t
        Atmosphere object; its records of the last solve go back with the row.
    solve_pass : callable
        Takes ``PASS_WEIGHT`` of the change of the factor and solves the gas and the column.
    """
    hf_row['atm_mass_passes'] = 0.0
    while (
        abs(_mass_error(config, hf_row)) > _PASS_ABOVE
        and hf_row['atm_mass_passes'] < _MAX_PASSES
    ):
        row, records = dict(hf_row), {k: v for k, v in vars(atmos_o).items() if k != '_atm'}
        solve_pass()
        if not atmos_o.converged:
            log.warning('The column of a pass did not converge; the row keeps the one before')
            hf_row.clear()
            hf_row.update(row)
            vars(atmos_o).update(records)
            break
        hf_row['atm_mass_passes'] += 1.0
    error = _mass_error(config, hf_row)
    hf_row['atm_mass_unsettled'] = float(abs(error) > MASS_TOL)
    if hf_row['atm_mass_unsettled']:
        log.warning(
            'The gas mass is %+.2f %% off the shell of the AGNI column after %d passes',
            100.0 * error,
            hf_row['atm_mass_passes'],
        )
