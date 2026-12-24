"""Tidal heat of the interior from the energy that the star orbit loses in the same step.

The interior takes the heat of a step before the orbit advances. When the tidal response
changes within the step, the power of the last tidal call is not the power that the orbit
and the spin then lose. The heat of a step therefore comes from a trial of the orbit step.
What the interior did not take, for example after an early stop, goes into the next step.
See "Heat of a repeated step" in docs/Explanations/orbit.md.
"""

from __future__ import annotations

from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from proteus.interior_energetics.resolved_mantle import tidal_power
from proteus.utils.constants import secs_per_year
from proteus.utils.helper import UpdateStatusfile

if TYPE_CHECKING:
    from proteus.config import Config
    from proteus.interior_energetics.common import Interior_t
    from proteus.orbit.common import Tides_t


def plans_heat(config: Config) -> bool:
    """Whether the interior takes the heat of a trial of its orbit step (``plan_heat``)."""
    interior = config.interior_energetics
    models = (config.orbit.star_planet_model, config.orbit.module)
    planned = models == ('sp1d', 'obliqua') and interior.module in ('aragog', 'spider')
    return planned and interior.heat_tidal


def keep_call_heat(config: Config, tides_o: Tides_t, interior_o: Interior_t):
    """Keep the heating profile of a tidal call, from which the next step plans its heat.

    Only Aragog and SPIDER with the ``sp1d`` orbit and Obliqua take the planned heat; the
    other models keep the profile of the call for the whole step. The interior and Obliqua
    heat the mass density times volume of each layer, not the mesh mass of SPIDER.

    Parameters
    ----------
    config : Config
        Model configuration.
    tides_o : Tides_t
        Response of the call; stores its heating profile [W/kg] and the heated masses [kg].
    interior_o : Interior_t
        Interior with the heating profile of the call; ``tides_o`` is set if it plans its heat.
    """
    if plans_heat(config):
        tides_o.call_heat, tides_o.response = interior_o.tides.copy(), None
        shells = 4 / 3 * np.pi * np.abs(np.diff(interior_o.radius**3))
        tides_o.heated_mass = interior_o.density * shells
        interior_o.tides_o = tides_o


def plan_heat(dt: float, hf_row: dict, config: Config, dirs: dict, interior_o: Interior_t):
    """Set the tidal heating profile of an interior step from a trial of its orbit step.

    Each attempt of a solver calls this with its own step length. The profile keeps the shape
    of the last tidal call. The heat is never negative: an interior that took too much gets
    none until the orbit has lost as much.

    Parameters
    ----------
    dt : float
        Interval that the interior solves [yr].
    hf_row : dict
        Runtime variables at the start of the step; reads the heat still owed [J].
    config : Config
        Model configuration.
    dirs : dict
        Folders of the run; ``output`` takes the heating file and the status.
    interior_o : Interior_t
        Interior with the tidal response of the last call; ``tides`` [W/kg] changes in place
        and goes to the file that SPIDER reads.

    Raises
    ------
    ArithmeticError
        If the trial of the orbit fails for any reason. The interior solvers would count a
        RuntimeError as their own failure and go on.
    ValueError
        If the heating of a layer is negative or not finite (``Interior_t.write_tides``).
    """
    from proteus.orbit.orbit import follow_response

    tides_o = interior_o.tides_o
    interior_o.tides[:] = tides_o.call_heat
    if dt > 0 and hf_row['Time'] + dt > 1:
        # A lagging SPIDER solves dt from its own time, but the orbit starts at Time. When
        # SPIDER does not reach Time, its step takes only its share of the heat owed.
        lag = hf_row['Time'] - interior_o.tidal_start_yr
        trial = copy(interior_o)
        trial.dt = max(dt - lag, 0)
        # The trial can call the tidal module again, which replaces the Love numbers
        responses = [copy(interaction) for interaction in tides_o.interactions]
        trial_tides = replace(tides_o, interactions=responses)
        try:
            lost, tides_o.response = follow_response(
                dict(hf_row), config, dirs, trial_tides, trial
            )
        except Exception as err:
            UpdateStatusfile(dirs, 26)
            raise ArithmeticError('The orbit failed in the trial of an interior step') from err
        lagging = 4 * np.spacing(hf_row['Time']) < abs(lag) and lag < dt
        if lost is not None or hf_row['tidal_heat_owed'] or lagging:
            call_power = tidal_power(tides_o.call_heat, tides_o.heated_mass)
            heat = max(_lost_heat(lost, call_power, trial.dt) + hf_row['tidal_heat_owed'], 0)
            power = heat / (max(dt, lag) * secs_per_year)
            # A call without heat has no shape: each kilogram then takes the same power
            shape = tides_o.call_heat if call_power else np.ones(len(interior_o.tides))
            interior_o.tides[:] = shape * (power / tidal_power(shape, tides_o.heated_mass))
    interior_o.write_tides(dirs['output'])


def settle_heat(hf_row: dict, lost: float | None, tides_o: Tides_t, interior_o: Interior_t):
    """Add the energy lost by the orbit, less the heat the interior took, to the heat owed.

    Parameters
    ----------
    hf_row : dict
        Runtime variables after the step; updates ``tidal_heat_owed`` [J].
    lost : float or None
        Energy that the orbit and the spin lost in the step [J], None for a step that kept
        the Love numbers of the call and so the power of the call.
    tides_o : Tides_t
        Heating profile [W/kg] and heated masses [kg] of the last call.
    interior_o : Interior_t
        Interior after its solve: the heating it took [W/kg], the time it solved
        (``tidal_dt_yr``) and the step of the orbit (``dt``), both in yr.
    """
    solved_yr = interior_o.tidal_dt_yr
    call_heat_taken = solved_yr > 0 and np.array_equal(interior_o.tides, tides_o.call_heat)
    # The clocks agree to their rounding when the interior solved the step of the orbit
    same_step = abs(solved_yr - interior_o.dt) <= 4 * np.spacing(hf_row['Time'])
    if lost is None and call_heat_taken and same_step and not hf_row['tidal_heat_owed']:
        return
    # Aragog integrates its heat over the step; SPIDER reports only the power at the end
    taken = hf_row['step_dE_Q_tidal_J'] or hf_row['Q_tidal_W'] * solved_yr * secs_per_year
    call_power = tidal_power(tides_o.call_heat, tides_o.heated_mass)
    hf_row['tidal_heat_owed'] += _lost_heat(lost, call_power, interior_o.dt) - taken


def _lost_heat(lost, call_power, dt):
    """Energy lost [J], or the power of the call [W] over a step of dt [yr] if None."""
    return call_power * dt * secs_per_year if lost is None else lost
