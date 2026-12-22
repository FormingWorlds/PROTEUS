"""Tidal heat of the interior from the energy that the star orbit loses in the same step.

The interior takes the heat of a step before the orbit advances. When the tidal response
changes within the step, the power of the last tidal call is not the power that the orbit
and the spin then lose. The heat of a step therefore comes from a trial of the orbit step.
What the interior did not take, for example after an early stop, goes into the next step.
See "Heat of a repeated step" in docs/Explanations/orbit.md.
"""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING

import numpy as np

from proteus.interior_energetics.resolved_mantle import tidal_power
from proteus.utils.constants import secs_per_year

if TYPE_CHECKING:
    from proteus.config import Config
    from proteus.interior_energetics.common import Interior_t
    from proteus.orbit.common import Tides_t


def keep_call_heat(config: Config, tides_o: Tides_t, interior_o: Interior_t):
    """Keep the heating profile of a tidal call, from which the next step plans its heat.

    Only Aragog and SPIDER with the ``sp1d`` orbit and Obliqua take the planned heat; the
    other models keep the profile of the call for the whole step. The interior and Obliqua
    heat the mass density times volume of each layer, not the mesh mass of SPIDER.
    """
    orbit, interior = config.orbit, config.interior_energetics
    if (
        orbit.star_planet_model == 'sp1d'
        and orbit.module == 'obliqua'
        and interior.heat_tidal
        and interior.module in ('aragog', 'spider')
    ):
        tides_o.call_heat, tides_o.response = interior_o.tides.copy(), None
        shells = 4 / 3 * np.pi * np.abs(np.diff(interior_o.radius**3))
        tides_o.heated_mass = interior_o.density * shells
        interior_o.tides_o = tides_o


def plan_heat(dt: float, hf_row: dict, config: Config, dirs: dict, interior_o: Interior_t):
    """Set the tidal heating profile of an interior step from a trial of its orbit step.

    The profile keeps the shape of the last tidal call. A repeat with another step length
    starts from the profile of the call again. The heat is never negative: an interior that
    took too much gets none until the orbit has lost as much.

    Parameters
    ----------
    dt : float
        Interval that the interior solves [yr].
    hf_row : dict
        Runtime variables at the start of the step; reads the heat still owed [J].
    config, dirs
        See ``evolve_orbit_star``.
    interior_o : Interior_t
        Interior with the tidal response of the last call; ``tides`` [W/kg] changes in place.
    """
    from proteus.orbit.orbit import follow_response

    tides_o = interior_o.tides_o
    interior_o.tides[:] = tides_o.call_heat
    if hf_row['Time'] + dt > 1:
        # A lagging SPIDER solves dt from its own time, but the orbit starts at Time. When
        # SPIDER does not reach Time, its step takes only its share of the heat owed.
        orbit_yr = interior_o.tidal_start_yr + dt - hf_row['Time']
        trial = copy(interior_o)
        trial.dt = max(orbit_yr, 0)
        lost, tides_o.response = follow_response(
            dict(hf_row), config, dirs, copy(tides_o), trial
        )
        owed = hf_row['tidal_heat_owed']
        if lost is not None or owed or (orbit_yr > 0 and not np.isclose(orbit_yr, dt)):
            heat = max(_lost_heat(lost, tides_o, trial) + owed, 0)
            power = heat / ((dt - min(orbit_yr, 0)) * secs_per_year)
            if not np.isfinite(power):
                raise ValueError(f'Tidal heating of the next step is {power} W')
            call_power = tidal_power(tides_o.call_heat, tides_o.heated_mass)
            if call_power > 0:
                interior_o.tides *= power / call_power
            else:
                interior_o.tides[:] = power / np.sum(tides_o.heated_mass)
    interior_o.write_tides(dirs['output'])


def settle_heat(hf_row: dict, lost: float | None, tides_o: Tides_t, interior_o: Interior_t):
    """Add the energy lost by the orbit, less the heat the interior took, to the heat owed.

    Parameters
    ----------
    hf_row : dict
        Runtime variables after the step; updates ``tidal_heat_owed`` [J] and the interior
        time ``ps0d_time_yr`` [yr] up to which the orbit has lost the heat.
    lost : float or None
        Energy that the orbit and the spin lost in the step [J], None for a step that kept
        the Love numbers of the call and so the power of the call.
    tides_o, interior_o
        See ``evolve_orbit_star``.
    """
    hf_row['ps0d_time_yr'] = interior_o.tidal_end_yr
    solved_yr = interior_o.tidal_dt_yr
    call_heat_taken = np.array_equal(interior_o.tides, tides_o.call_heat)
    if lost is None and call_heat_taken and np.isclose(solved_yr, interior_o.dt):
        return
    # Aragog integrates its heat over the step; SPIDER reports only the power at the end
    taken = hf_row['step_dE_Q_tidal_J'] or hf_row['Q_tidal_W'] * solved_yr * secs_per_year
    hf_row['tidal_heat_owed'] += _lost_heat(lost, tides_o, interior_o) - taken


def _lost_heat(lost, tides_o, interior_o):
    """Energy [J] that the orbit and the spin lose in the ``interior_o.dt`` years of a step."""
    call_power = tidal_power(tides_o.call_heat, tides_o.heated_mass)
    return call_power * interior_o.dt * secs_per_year if lost is None else lost
