# Generic orbital dynamics stuff
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from proteus.interior_energetics.common import Interior_t
from proteus.orbit.common import Tides_t
from proteus.orbit.heat import keep_call_heat
from proteus.utils.constants import (
    AU,
    L_sun,
    M_earth,
    R_earth,
    R_sun,
    const_G,
    secs_per_day,
    secs_per_hour,
)
from proteus.utils.helper import UpdateStatusfile

if TYPE_CHECKING:
    from proteus import Proteus
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)


def init_orbit(handler: Proteus):
    """
    Initialise orbit and tides stuff.
    """
    module = handler.config.orbit.module
    if module is None:
        return

    log.info(f"Preparing tides model '{module}'")
    if not handler.config.interior_energetics.heat_tidal:
        log.warning('Tidal heating is disabled within interior configuration!')

    if module == 'lovepy':
        from proteus.orbit.lovepy import import_lovepy

        import_lovepy()
    elif module == 'obliqua':
        from proteus.orbit.obliqua import import_obliqua, setup_logging

        import_obliqua(handler.directories)
        # setup logging for Obliqua
        setup_logging(handler.directories, handler.config.orbit.obliqua.verbosity)

    orbit = handler.config.orbit
    if (
        orbit.planet_satellite_model in ('ps1d', 'ps1d_evec')
        and orbit.satellite.include_satellite
    ):
        # The satellite uses Obliqua's lookup even when LovePy supplies the planet's tides.
        from proteus.orbit.hansen import init_hansen_table
        from proteus.orbit.obliqua import import_obliqua, setup_logging

        init_hansen_table()
        import_obliqua(handler.directories)
        # setup logging for Obliqua
        setup_logging(handler.directories, handler.config.orbit.obliqua.verbosity)


def update_separation(hf_row: dict):
    """
    Calculate time-averaged orbital separation on an elliptical path.
    https://physics.stackexchange.com/a/715749

    Calculate periapsis distance on an elliptical path.
    https://mathworld.wolfram.com/Periapsis.html

    Parameters
    -------------
        hf_row: dict
            Current helpfile row
    """

    sma = hf_row['semimajorax']
    ecc = hf_row['eccentricity']

    # Time-averaged separation
    hf_row['separation'] = sma * (1 + 0.5 * ecc * ecc)

    # Periapsis distance around star
    hf_row['perihelion'] = sma * (1 - ecc)


def update_separation_sat(hf_row: dict):
    """
    Calculate time-averaged orbital separation on an elliptical path.
    https://physics.stackexchange.com/a/715749

    Calculate periapsis distance on an elliptical path.
    https://mathworld.wolfram.com/Periapsis.html

    Parameters
    -------------
        hf_row: dict
            Current helpfile row
    """

    sma = hf_row['semimajorax_sat']
    ecc = hf_row['eccentricity_sat']

    # Time-averaged separation
    hf_row['separation_sat'] = sma * (1 + 0.5 * ecc * ecc)

    # Periapsis distance around star
    hf_row['perigee'] = sma * (1 - ecc)


def update_period(hf_row: dict):
    """
    Calculate orbital and axial periods, on an elliptical path.

    Assuming that M_volatiles << M_star + M_mantle + M_core.
    https://en.wikipedia.org/wiki/Elliptic_orbit#Orbital_period

    Parameters
    -------------
        hf_row: dict
            Current helpfile row
    """

    # Total mass of system, kg
    M_total = hf_row['M_star'] + hf_row['M_planet']

    # Sanity check
    if M_total < 1e3:
        log.error('Unreasonable star+planet mass: %.5e kg' % M_total)

    # Standard gravitational parameter (planet mass + star mass)
    mu = const_G * M_total

    # Semimajor axis is already in SI units
    sma = hf_row['semimajorax']

    # Orbital period [seconds]
    hf_row['orbital_period'] = 2 * np.pi * (sma * sma * sma / mu) ** 0.5


def update_period_sat(hf_row: dict):
    """
    Calculate orbital and axial periods, on an elliptical path for satellite.

    Assuming that M_volatiles << M_satellite + M_mantle + M_core.
    https://en.wikipedia.org/wiki/Elliptic_orbit#Orbital_period

    Parameters
    -------------
        hf_row: dict
            Current helpfile row
    """

    # Total mass of system, kg
    M_total = hf_row['M_planet'] + hf_row['M_sat']

    # Sanity check
    if M_total < 1e3:
        log.error('Unreasonable planet+satellite mass: %.5e kg' % M_total)

    # Standard gravitational parameter (planet mass + satellite mass)
    mu = const_G * M_total

    # Semimajor axis is already in SI units
    sma = hf_row['semimajorax_sat']

    # Orbital period [seconds]
    hf_row['orbital_period_sat'] = 2 * np.pi * (sma * sma * sma / mu) ** 0.5


def update_hillradius(hf_row: dict):
    """
    Calculate Hill radius.

    Using equation from: http://astro.vaporia.com/start/hillradius.html

    Parameters
    -------------
        hf_row: dict
            Current helpfile row
    """

    sma = hf_row['semimajorax']
    ecc = hf_row['eccentricity']
    Mpl = hf_row['M_int']
    Mst = hf_row['M_star']

    hf_row['hill_radius'] = sma * (1 - ecc) * (Mpl / (3 * Mst)) ** (1.0 / 3)


def update_rochelimit(hf_row: dict):
    """
    Calculate Roche limit.

    Using equation from: http://astro.vaporia.com/start/rochelimit.html

    Parameters
    -------------
        hf_row: dict
            Current helpfile row
    """

    Rpl = hf_row['R_int']
    Mpl = hf_row['M_int']
    Mst = hf_row['M_star']

    hf_row['roche_limit'] = Rpl * (2 * Mst / Mpl) ** (1.0 / 3)


def update_rochelimit_sat(hf_row: dict):
    """
    Calculate Roche limit for the satellite.

    Using equation from: http://astro.vaporia.com/start/rochelimit.html

    Parameters
    -------------
        hf_row: dict
            Current helpfile row
    """

    Rsa = hf_row['R_sat']
    Msa = hf_row['M_sat']
    Mpl = hf_row['M_int']

    hf_row['roche_limit_sat'] = Rsa * (2 * Mpl / Msa) ** (1.0 / 3)


def update_breakup_period(hf_row: dict):
    """
    Calculate Breakup period.

    Using equation from: https://arxiv.org/abs/2508.09273
    (Note, the equation contains a typo, it should
    read: 2pi/T = Ω = sqrt( G Mp / Rp^3 ). )

    Parameters
    -------------
        hf_row: dict
            Current helpfile row
    """

    Rpl = hf_row['R_int']
    Mpl = hf_row['M_int']

    hf_row['breakup_period'] = 2 * np.pi / np.sqrt(const_G * Mpl / (Rpl**3))


def update_breakup_period_sat(hf_row: dict):
    """
    Calculate Breakup period for the satellite.

    Using equation from: https://arxiv.org/abs/2508.09273
    (Note, the equation contains a typo, it should
    read: 2pi/T = Ω = sqrt( G Mp / Rp^3 ). )

    Parameters
    -------------
        hf_row: dict
            Current helpfile row
    """

    Rsa = hf_row['R_sat']
    Msa = hf_row['M_sat']

    hf_row['breakup_period_sat'] = 2 * np.pi / np.sqrt(const_G * Msa / (Rsa**3))


def sma_for_instellation(config: Config, ecc: float) -> float:
    """
    Semi-major axis at which the dummy star delivers orbit.instellationflux.

    The instellation uses the orbit-averaged inverse-square flux, which on an
    orbit of eccentricity e equals the flux at a (1 - e^2)^(1/4). Inverting it
    gives a = sqrt(L / (4 pi S)) / (1 - e^2)^(1/4), which reduces to the
    circular result at e = 0.

    Parameters
    ----------
        config : Config
            Model configuration.
        ecc : float
            Orbital eccentricity [1].

    Returns
    -------
        float
            Semi-major axis [m].
    """
    from proteus.star.dummy import calc_star_luminosity, get_star_radius

    if not 0.0 <= ecc < 1.0:
        raise ValueError(f'Eccentricity must be >= 0 and < 1, got {ecc}')

    Lbol = calc_star_luminosity(config.star.dummy.Teff, get_star_radius(config) * R_sun)
    S_earth = L_sun / (4 * np.pi * AU * AU)
    S_0 = config.orbit.instellationflux * S_earth

    return np.sqrt(Lbol / (4 * np.pi * S_0)) / (1.0 - ecc * ecc) ** 0.25


def refresh_mass_dependent_orbit(hf_row: dict, config: Config):
    """Recompute the Hill radius, Roche limits and breakup period from ``M_int`` and ``R_int``.

    Parameters
    ----------
        hf_row : dict
            Dictionary of current runtime variables
        config : Config
            Model configuration.
    """
    update_hillradius(hf_row)
    update_rochelimit(hf_row)
    update_breakup_period(hf_row)
    if config.orbit.satellite.include_satellite:
        update_rochelimit_sat(hf_row)


def run_orbit(
    hf_row: dict, config: Config, dirs: dict, tides_o: Tides_t, interior_o: Interior_t
):
    """Update parameters relating to orbital evolution and tides.

    Parameters
    ----------
        hf_row : dict
            Dictionary of current runtime variables
        config : Config
            Model configuration.
        dirs: dict
            Dictionary of directories.
        tides_o: Tides_t
            Tides data containing Imk2 spectra at current time.
        interior_o: Interior_t
            Struct containing interior arrays at current time.
    """

    log.info('Evolve orbit and tides...')

    # Time step
    current_time = float(hf_row['Time'])

    satellite = (
        config.orbit.planet_satellite_model in ('ps1d', 'ps1d_evec')
        and config.orbit.satellite.include_satellite
    )
    if satellite or config.orbit.star_planet_model == 'sp1d':
        if tides_o.needs_response and current_time > 1:
            # An impact can change the mass and orbit before the first advance.
            update_period(hf_row)
            if satellite:
                update_period_sat(hf_row)
            taken = interior_o.tides
            _update_tides(hf_row, config, dirs, tides_o, interior_o)
            # The interior step before used another profile than this call
            interior_o.tides = taken
        tides_o.needs_response = False

    # Use config parameters as initial guess. The ps0d orbit pays for every solve after the
    # initial loops (ic = 1), also within the first year.
    circular = config.orbit.planet_satellite_model == 'ps0d'
    initial = interior_o.ic == 1 if circular else current_time <= 1
    if initial:
        # Set independent orbital parameters from config.
        hf_row['semimajorax'] = config.orbit.semimajoraxis * AU
        hf_row['eccentricity'] = config.orbit.eccentricity

        # set semi-major axis to obtain a particular bolometric instellation flux
        if config.orbit.instellation_method == 'inst' and config.star.module == 'dummy':
            hf_row['semimajorax'] = sma_for_instellation(config, hf_row['eccentricity'])

        # Update orbital period (dependent)
        update_period(hf_row)

        # Axial period [seconds]
        if config.orbit.axial_period is None:
            # set by user to 'none', use 1:1 SOR
            hf_row['axial_period'] = hf_row['orbital_period']
        else:
            # set by user with float, use that
            hf_row['axial_period'] = float(config.orbit.axial_period) * secs_per_hour

        # Set longitude and latitude of the column to zero, for now
        hf_row['longitude'] = 0.0
        hf_row['latitude'] = 0.0

        # Set independent satellite orbital parameters, if included
        if config.orbit.satellite.include_satellite:
            hf_row['M_sat'] = config.orbit.satellite.mass_sat * M_earth  # [kg]
            hf_row['R_sat'] = config.orbit.satellite.radius_sat * R_earth  # [m]
            hf_row['C_sat'] = (
                config.orbit.satellite.c_factor_sat * hf_row['M_sat'] * hf_row['R_sat'] ** 2
            )

            hf_row['semimajorax_sat'] = (
                config.orbit.satellite.semimajoraxis_sat * R_earth
            )  # [m]
            hf_row['eccentricity_sat'] = config.orbit.satellite.eccentricity_sat

            hf_row['evection_angle'] = np.deg2rad(config.orbit.satellite.evection_angle)

            # Update satellite orbital period (dependent)
            update_period_sat(hf_row)

            # Axial period [seconds]
            if config.orbit.satellite.axial_period_sat is None:
                # set by user to 'none', use 1:1 SOR
                hf_row['axial_period_sat'] = hf_row['orbital_period_sat']
            else:
                # set by user with float, use that
                hf_row['axial_period_sat'] = (
                    float(config.orbit.satellite.axial_period_sat) * secs_per_hour
                )

    else:
        # Set independent orbital parameters, through the desired method... (Star-Planet)
        if config.orbit.star_planet_model is not None:
            # set by orbital evolution, based on tidal love number
            from proteus.orbit.orbit import evolve_orbit_star

            try:
                evolve_orbit_star(hf_row, config, dirs, tides_o, interior_o)
            except Exception as err:
                UpdateStatusfile(dirs, 26)
                raise RuntimeError(
                    f'Star-Planet orbital evolution failed for Time={float(hf_row["Time"]):.6e} yr '
                    f'(model={config.orbit.star_planet_model})'
                ) from err

        else:
            # set semi-major axis to obtain a particular bolometric instellation flux
            if config.orbit.instellation_method == 'inst' and config.star.module == 'dummy':
                hf_row['semimajorax'] = sma_for_instellation(config, hf_row['eccentricity'])

        # Set independent orbital parameters, through the desired method... (Planet-Satellite)
        if config.orbit.planet_satellite_model is not None:
            # set by orbital evolution, based on tidal love number
            from proteus.orbit.satellite import SatelliteOrbitError, evolve_orbit_satellite

            try:
                evolve_orbit_satellite(hf_row, config, dirs, tides_o, interior_o)
            except SatelliteOrbitError as err:
                UpdateStatusfile(dirs, 26, detail=str(err))
                raise
            except Exception as err:
                UpdateStatusfile(dirs, 26)
                raise RuntimeError(
                    f'Planet-Satellite orbital evolution failed for Time={float(hf_row["Time"]):.6e} yr '
                    f'(model={config.orbit.planet_satellite_model})'
                ) from err

        # Update orbital period, from independent variables above
        update_period(hf_row)

        # sp0d and a prescribed track move the orbit with no torque on the
        # spin, so the planet stays locked to the orbit it now has
        if config.orbit.star_planet_model in ('sp0d', 'parameterized'):
            hf_row['axial_period'] = hf_row['orbital_period']

        # Update satellite orbital period, from independent variables above
        update_period_sat(hf_row)

    if circular:
        if initial:
            from proteus.orbit.satellite import SatelliteOrbitError, check_ps0d_surface

            try:
                check_ps0d_surface(hf_row, initial=True)
            except SatelliteOrbitError as err:
                UpdateStatusfile(dirs, 26, detail=str(err))
                raise
            hf_row['M_planet_ps0d'] = hf_row['M_planet']
            hf_row['ps0d_dt_yr'] = config.orbit.solver.dt0_yr
    spider = config.interior_energetics.module == 'spider'
    follows = circular or interior_o.tides_o is not None
    if not follows and spider and hf_row.get('ps0d_law') == 2:
        # Without planned heat, a SPIDER that is behind keeps its clock until it catches up
        lag = hf_row['Time'] - interior_o.tidal_end_yr
        follows = lag > 4 * np.spacing(hf_row['Time'])
    if follows:
        # SPIDER restarts from its own state, the other modules at the model time.
        own_state = initial or spider
        hf_row['ps0d_time_yr'] = interior_o.tidal_end_yr if own_state else hf_row['Time']
    # The row starts as a copy of the last one, which can have another law
    hf_row['ps0d_law'] = 1.0 if circular else 2.0 * follows

    # Inform user
    log.info('    Planet SMaxis     = %.5f AU  ' % (hf_row['semimajorax'] / AU))
    log.info('    Planet eccent     = %.5f     ' % (hf_row['eccentricity']))
    log.info('    Planet period     = %.5f days' % (hf_row['orbital_period'] / secs_per_day))
    log.info('    Planet day        = %.5f days' % (hf_row['axial_period'] / secs_per_day))

    if config.orbit.satellite.include_satellite:
        log.info('    Satellite SMaxis  = %.5f AU' % (hf_row['semimajorax_sat'] / AU))
        log.info('    Satellite eccent  = %.5f   ' % (hf_row['eccentricity_sat']))
        log.info(
            '    Satellite period  = %.5f days' % (hf_row['orbital_period_sat'] / secs_per_day)
        )
        log.info('    Satellite day = %.5f days' % (hf_row['axial_period_sat'] / secs_per_day))

    log.info('    Planet + Sat. AM  = %.3e kg.m^2/s' % (hf_row['plan_sat_am']))

    # Update dependent orbital parameters, from independent variables above
    # Update separation
    update_separation(hf_row)

    # Update Breakup period
    update_breakup_period(hf_row)
    if hf_row['axial_period'] <= hf_row['breakup_period'] + float(
        config.params.stop.disint.offset_spin
    ):
        log.warning('Planet is spinning faster than the Breakup rate')

    # Update Roche limit
    update_rochelimit(hf_row)
    if hf_row['separation'] <= hf_row['roche_limit'] + float(
        config.params.stop.disint.offset_roche
    ):
        log.warning('Planet is orbiting within the Roche limit of its star')
    elif hf_row['perihelion'] <= hf_row['roche_limit'] + float(
        config.params.stop.disint.offset_roche
    ):
        log.warning('Planet is (partially) orbiting within the Roche limit of its star')

    # Update Hill radius
    update_hillradius(hf_row)
    if max(hf_row['R_obs'], hf_row['R_xuv']) > hf_row['hill_radius']:
        log.warning('Atmosphere extends beyond the Hill radius')

    # Update Breakup period and Roche limit for satellite
    if config.orbit.satellite.include_satellite:
        # Update separation
        update_separation_sat(hf_row)

        update_breakup_period_sat(hf_row)
        if hf_row['axial_period_sat'] <= hf_row['breakup_period_sat'] + float(
            config.params.stop.disint_sat.offset_spin
        ):
            log.warning('Satellite is spinning faster than the Breakup rate')

        update_rochelimit_sat(hf_row)
        if hf_row['perigee'] <= hf_row['roche_limit_sat'] + float(
            config.params.stop.disint_sat.offset_roche
        ):
            log.warning('Satellite is orbiting within the Roche limit of its planet')

        # If satellite orbit extends beyond the Hill radius, then warn user
        if hf_row['semimajorax_sat'] > hf_row['hill_radius']:
            log.warning('Satellite orbit extends beyond the Hill radius of its planet')

    _update_tides(hf_row, config, dirs, tides_o, interior_o)


def _update_tides(hf_row, config, dirs, tides_o, interior_o):
    """Compute the tidal heating profile [W/kg] and the active tidal responses."""
    # Initialise, set tidal heating to zero
    interior_o.tides = np.zeros(len(interior_o.phi))

    # Call tides module, calculates heating rates and new love number
    if config.orbit.module == 'dummy':
        from proteus.orbit.dummy import run_dummy_tides

        hf_row['Imk2'] = run_dummy_tides(config, interior_o)

    elif config.orbit.module == 'lovepy':
        from proteus.orbit.lovepy import run_lovepy

        hf_row['Imk2'] = run_lovepy(hf_row, dirs, interior_o, tides_o, config)

    elif config.orbit.module == 'obliqua':
        from proteus.orbit.obliqua import run_obliqua

        Imk = run_obliqua(hf_row, dirs, interior_o, tides_o, config)

        if config.orbit.obliqua.n == [2]:
            hf_row['Imk2'] = Imk
        else:
            # Imk2 is only meaningful for degree n=2; for other degrees the
            # full spectrum is still available on tides_o (see
            # docs/Explanations/orbit.md, "Tidal response modules").
            hf_row['Imk2'] = 0.0

    else:
        hf_row['Imk2'] = 0.0

    keep_call_heat(config, tides_o, interior_o)

    # Print info
    if config.orbit.module == 'obliqua':
        log.info('    Planet H_tide = %.1e W kg-1 (mean) ' % np.mean(interior_o.tides))
        log.info('    Planet Im(k)  = %.1e ' % Imk)

    elif config.orbit.module is not None:
        log.info('    Planet H_tide = %.1e W kg-1 (mean) ' % np.mean(interior_o.tides))
        log.info('    Planet Im(k2) = %.1e ' % hf_row['Imk2'])

    # If satellite orbital evolution is enabled, then extract the satellite love number from
    # the provided lookup file
    if config.orbit.planet_satellite_model in ['ps1d', 'ps1d_evec']:
        from proteus.orbit.obliqua import LN_from_lookup

        log.info('    Extracting Love number from satellite lookup table')

        LN_from_lookup(hf_row, dirs, tides_o, config)


def read_tides_data(output_dir: str, model: str, times: list):
    if len(times) == 0:
        return []

    if model == 'obliqua':
        from proteus.orbit.obliqua import read_ncdfs

        return read_ncdfs(output_dir, times)

    else:
        log.warning(
            f"Cannot read tides data for model '{model}', returning empty list of tides data."
        )
        return []
