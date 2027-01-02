"""Gas mass per surface pressure in the outgassing step.

The outgassing codes take ``M = 4 pi R_int^2 P_surf / gravity`` for the gas mass above the
ground. A hydrostatic shell holds ``c`` times that mass (``atmos_clim.gas_shell``). With
``outgas.spherical_mass`` they get the gravity ``gravity / c`` instead, so that the mass that
belongs to a pressure is the mass of the shell. ``c`` comes from the last converged AGNI column,
laid under the pressure of the new gas mass (``find_mass_factor``). Where the new column of a row
has another ``c``, the row repeats the outgassing and the column until the 2 agree
(``settle_mass_factor``).
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Callable

import numpy as np
from scipy.optimize import brentq

from proteus.utils.constants import gas_list

if TYPE_CHECKING:
    from proteus.atmos_clim.shell_profile import ShellProfile
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# Largest relative difference [1] between the gas mass of a row and the shell of its column
MASS_TOL = 5e-3
# A row makes a pass above this difference, below MASS_TOL to leave room for the integral of c
_PASS_ABOVE = 0.8 * MASS_TOL
_MAX_PASSES = 5
# Share of the change of ln(c) that a pass takes without a search. The column moves ln(c) back by
# k times that share at the new pressure; for k from 0 to 0.6 a pass leaves at most 23 %.
PASS_WEIGHT = 0.77
# Largest relative difference [1] between the factor in use and that of the search
SEARCH_TOL = 1e-3
MAX_SEARCHES = 8  # outgassing solves of one step after its first
_MOST_LN_FACTOR = 7.0  # end of the search on both sides of a factor of 1, at 1e-3 and 1e3
_MOST_SECANT = 3.0  # longest secant step of the outgassing solves over the last miss [1]
# Steps of the search in ln(c) [1]: the first one, and the longest after doubling
_FIRST_STEP, _LONGEST_STEP = 0.05, 0.2
# Mass of the AGNI column over that of a flat layer above which a flat run warns [1]
_FLAT_WARN_FACTOR = 1.1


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
    column.
    """
    if flat_layer_reason(config):
        return 1.0
    return _valid_factor(hf_row.get('atm_mass_factor', 0.0))


def start_check_done(rows, tol: float) -> bool:
    """Whether a row of ``rows`` shows that the start structure has the right gas mass, or not.

    The start loop takes a flat layer. A row decides about it once a column gave a factor and
    the row took it, or once the factor of the column is that of a flat layer. A row whose first
    pass failed still holds the flat layer under a column that asks for another one.

    Parameters
    ----------
    rows : dict or pandas.DataFrame
        The present row, or the rows of a run before its resume.
    tol : float
        Tolerance [1] of the start loop, relative to its pressure.
    """
    asked = np.asarray(rows.get('atm_mass_factor', 0.0))
    if not np.any(asked):  # no column gave a factor yet
        return False
    used = np.asarray(rows['atm_mass_factor_used'])
    flat = np.abs(asked - 1.0) <= tol
    return bool(np.any((asked != 0.0) & (flat | (np.abs(used - 1.0) > tol))))


def has_search(config: Config, hf_row: dict, profile: ShellProfile | None) -> bool:
    """Whether the row has a gas and a converged column, in a run with the mass of the shell."""
    if flat_layer_reason(config) or profile is None:
        return False
    return hf_row['M_atm'] > 0.0 and hf_row['P_surf'] > 0.0


def find_mass_factor(
    config: Config, hf_row: dict, profile: ShellProfile | None
) -> float | None:
    """Mass factor c [1] at which the last converged column holds the gas mass of the row.

    The gas mass ``M_atm`` gives the pressure of a flat layer. The column at that pressure over c
    must have the factor c (:func:`factor_at_pressure`). Where the end of the shell jumps to
    another level there can be more than one solution. The search goes outward from the factor in
    use, in steps of at most ``_LONGEST_STEP``, and takes the first.

    Parameters
    ----------
    config : Config
        Configuration object.
    hf_row : dict
        Helpfile row after an outgassing solve.
    profile : ShellProfile or None
        The last converged column (``Atmos_t.shell_profile``).

    Returns
    -------
    float or None
        None where no factor fits the column, and where :func:`has_search` is False.
    """
    if not has_search(config, hf_row, profile):
        return None
    from proteus.atmos_clim.shell_profile import factor_at_pressure

    p_flat = _pressure_of_the_gas(hf_row) * hf_row['atm_mass_factor_used']  # at a factor of 1

    def mismatch(ln_c: float) -> float:
        return math.log(factor_at_pressure(profile, hf_row, p_flat * math.exp(-ln_c))) - ln_c

    here = math.log(hf_row['atm_mass_factor_used'])
    up = mismatch(here) > 0.0
    step = _FIRST_STEP if up else -_FIRST_STEP
    there = here + step
    while (mismatch(there) > 0.0) == up:
        if abs(there) >= _MOST_LN_FACTOR:
            log.debug('No pressure of the last column fits the gas mass of the row')
            return None
        step = math.copysign(min(2.0 * abs(step), _LONGEST_STEP), step)
        here, there = there, max(min(there + step, _MOST_LN_FACTOR), -_MOST_LN_FACTOR)
    ln_c = brentq(mismatch, here, there, xtol=1e-6)
    # A jump of the factor, where the end of the shell moves to another level, is no solution
    if abs(mismatch(ln_c)) < SEARCH_TOL:
        return math.exp(ln_c)
    log.debug('The mass of the last column jumps past the gas mass of the row')
    return None


def next_factor(tried: list[tuple[float, float]]) -> float:
    """Factor for the next outgassing solve [1], from the solves made so far.

    A new factor also changes the gas: at a lower pressure the melt keeps less of it, and the
    molar mass moves the height of the column. Taking the factor of each search in turn can then
    swing around the solution. This step is a secant in ln(c), kept between the 2 nearest solves
    with too little and too much gas.

    Parameters
    ----------
    tried : list of tuple
        Factor used in each solve and the factor that :func:`find_mass_factor` gave for it.
    """
    x = [math.log(used) for used, _ in tried]
    miss = [math.log(found / used) for used, found in tried]
    new = x[-1] + miss[-1]
    if len(tried) > 1 and x[-1] != x[-2]:
        slope = (miss[-1] - miss[-2]) / (x[-1] - x[-2])
        if slope < 0.0:  # -1 for a gas that does not change
            new = x[-1] - miss[-1] / min(slope, -1.0 / _MOST_SECANT)
    low = max((a for a, m in zip(x, miss) if m > 0.0), default=-math.inf)
    high = min((a for a, m in zip(x, miss) if m < 0.0), default=math.inf)
    if math.isfinite(high - low) and not low < new < high:
        new = 0.5 * (low + high)
    return math.exp(new)


def warn_flat_layer(config: Config, hf_row: dict) -> bool:
    """Warn when a run with a flat layer has a column with much more gas than its budget."""
    factor, reason = hf_row.get('atm_mass_factor', 0.0), flat_layer_reason(config)
    if not reason or factor <= _FLAT_WARN_FACTOR:
        return False
    log.warning(
        'The AGNI column holds %.2f times the gas mass of the element budget, because the run '
        'takes the surface pressure of a flat layer (%s). That pressure is too high for an '
        'extended atmosphere.',
        factor,
        reason,
    )
    return True


def update_mass_factor(
    config: Config,
    hf_row: dict,
    *,
    initial: bool,
    weight: float = 1.0,
    factor: float | None = None,
) -> None:
    """Take the mass factor of the last column and put the pressures of the row onto it.

    Called before each outgassing solve. The gas masses stay as they are, and every
    pressure [bar] changes by the ratio that gives ``P_surf = M_atm g / (4 pi R_int^2 c)`` with
    the present gravity and radius. This keeps an atmosphere in balance that no solve updates in
    this step (a frozen mantle, a sealed crust). A run with a flat layer keeps its pressures.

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
    factor : float, optional
        Factor [1] of a search, in place of the one of the last column.
    """
    old = _valid_factor(hf_row.get('atm_mass_factor_used', 0.0))
    new = factor or column_factor(config, hf_row)
    if weight != 1.0 and not factor:
        new = old * (new / old) ** weight
    flat = bool(flat_layer_reason(config))
    # After the init stage each row of this version holds a factor
    if not (flat or initial or factor or hf_row.get('atm_mass_factor_used')):
        log.warning(
            'The resumed run took the gas mass of a flat layer. It goes on with the shell of '
            'the AGNI column, which can change the pressure; outgas.spherical_mass = false keeps '
            'the flat layer.'
        )
    hf_row['atm_mass_factor_used'] = new
    if initial and new != old:
        hf_row['O_kg_seed'] = 0.0
    ratio = old / new
    if not flat and hf_row.get('P_surf', 0.0) > 0.0 and hf_row.get('M_atm', 0.0) > 0.0:
        ratio = _pressure_of_the_gas(hf_row) / hf_row['P_surf']
    if ratio == 1.0:
        return
    for key in ('P_surf', 'P_vol', 'P_vap'):
        hf_row[key] = float(hf_row.get(key, 0.0)) * ratio
    for s in gas_list:
        hf_row[f'{s}_bar'] = float(hf_row.get(f'{s}_bar', 0.0)) * ratio


def gas_gravity(hf_row: dict) -> float:
    """Gravity [m s-2] that ties gas mass to pressure, ``P = M g / (4 pi R_int^2)``.

    ``gravity`` over the mass factor of this step (``atm_mass_factor_used``).
    """
    return float(hf_row['gravity']) / _valid_factor(hf_row.get('atm_mass_factor_used', 0.0))


def _pressure_of_the_gas(hf_row: dict) -> float:
    """Surface pressure [bar] under the gas mass of the row, ``M_atm`` [kg]."""
    area = 4.0 * math.pi * float(hf_row['R_int']) ** 2
    return float(hf_row['M_atm']) * gas_gravity(hf_row) / area * 1e-5


def _mass_error(config: Config, hf_row: dict) -> float:
    """Gas mass of the row over that of the shell of its column, minus 1 [1].

    0 without gas and in a run with a flat layer.
    """
    if flat_layer_reason(config) or not hf_row['P_surf'] > 0.0:
        return 0.0
    pressure = _pressure_of_the_gas(hf_row) * hf_row['atm_mass_factor_used']  # at a factor of 1
    return pressure / (hf_row['P_surf'] * column_factor(config, hf_row)) - 1.0


def settle_mass_factor(config: Config, hf_row: dict, solve_pass: Callable[[], bool]) -> int:
    """Repeat the outgassing and the AGNI column until the gas mass fits the column.

    Called after the first column of a row. A pass that fails ends the passes. A row that ends
    more than ``MASS_TOL`` off gets the flag ``atm_mass_unsettled`` and a warning. A flag from
    the outgassing, where the search on the last column failed, stays in a row whose own column
    does not converge.

    Parameters
    ----------
    config : Config
        Configuration object.
    hf_row : dict
        Helpfile row of this iteration. Gets ``atm_mass_unsettled``; the passes are added to
        ``atm_mass_passes``, so row 0 counts those of both of its starts.
    solve_pass : callable
        Takes the new factor, solves the gas and the column and returns True. Where that fails,
        it puts the row back and returns False.

    Returns
    -------
    int
        Number of passes that the row keeps.
    """
    if not hf_row['P_surf'] > 0.0:
        hf_row['atm_mass_factor_used'] = 1.0  # the factor of a column without gas
    passes = 0
    while abs(_mass_error(config, hf_row)) > _PASS_ABOVE and passes < _MAX_PASSES:
        if not solve_pass():
            log.warning('A pass failed; the row keeps the gas and the column before it')
            break
        passes += 1
    error = _mass_error(config, hf_row)
    hf_row['atm_mass_passes'] += passes
    off = abs(error) > MASS_TOL
    no_fit = hf_row.get('atm_mass_unsettled') and hf_row.get('atm_converged') == -1.0
    hf_row['atm_mass_unsettled'] = float(off or bool(no_fit))
    if off:
        log.warning(
            'The gas mass is %+.2f %% off the shell of the AGNI column after %d passes',
            100.0 * error,
            passes,
        )
    return passes
