"""Save tidal responses and prepare the first orbital response on resume."""

from __future__ import annotations

import logging
import os
from functools import partial

import netCDF4 as nc
import numpy as np

from proteus.orbit.common import OBLIQUA_PROFILES, Tides_t, kmin_kmax_for_m0_mirror
from proteus.orbit.hansen import (
    HansenEccentricityError,
    check_hansen_eccentricity,
    response_bounds,
    response_covers,
    snapshot_k_limits,
)
from proteus.utils.helper import atomic_target, format_subyear_time

log = logging.getLogger('fwl.' + __name__)

_PAIRS = (('planet', 'satellite'), ('satellite', 'planet'))
_STAR_ROW = ('Time', 'semimajorax', 'eccentricity', 'axial_period')
_ROW = (
    'Time',
    'semimajorax_sat',
    'eccentricity_sat',
    'axial_period',
    'axial_period_sat',
    'evection_angle',
)
_CLOCKS = ('dt_yr', 'fine_csv_last_t_yr', 'fine_csv_next_target_yr')


def check_ps0d_restart(orbit, output):
    """Refuse an unknown angular momentum convention before any output write.

    Every possible fallback row must use the same law. The orbit
    snapshots for the two spectral models contain no ps0d state.
    """
    import tomllib

    from proteus.utils.coupler import helpfile_path, read_helpfile_table

    requested = orbit.planet_satellite_model == 'ps0d'
    try:
        with open(os.path.join(output, 'init_coupler.toml'), 'rb') as stream:
            stored = tomllib.load(stream).get('orbit', {})
    except (OSError, ValueError) as err:
        if requested:
            raise RuntimeError(
                f'Cannot read init_coupler.toml ({err}). Start a new run at t = 0.'
            ) from err
        return
    model = stored.get('planet_satellite_model') if isinstance(stored, dict) else None
    if model != 'ps0d':
        if requested:
            raise RuntimeError(
                f'init_coupler.toml records satellite model {model!r}, but the run requests '
                'ps0d. Start a new run at t = 0.'
            )
        return
    if not requested:
        raise RuntimeError('Cannot resume ps0d with a different satellite model.')
    try:
        rows = read_helpfile_table(helpfile_path(output), min_rows=1)
    except (OSError, ValueError, RuntimeError) as err:
        raise RuntimeError(
            f'Cannot verify the reduced-mass spin law in the helpfile ({err}). '
            'Start a new run at t = 0.'
        ) from err
    if 'ps0d_law' not in rows or not rows['ps0d_law'].eq(1).all():
        raise RuntimeError(
            'The helpfile lacks the reduced-mass spin law. Start a new run at t = 0.'
        )
    for key in ('M_planet_ps0d', 'ps0d_dt_yr', 'ps0d_time_yr'):
        # All finite. The interior time can be 0 yr, the mass and the substep cannot be 0.
        inclusive = 'left' if key == 'ps0d_time_yr' else 'neither'
        if key not in rows or not rows[key].between(0, np.inf, inclusive=inclusive).all():
            raise RuntimeError(
                f'Missing or invalid {key} in the helpfile. Start a new run at t = 0.'
            )
    if 'eccentricity_sat' not in rows or not rows['eccentricity_sat'].eq(0).all():
        raise RuntimeError(
            'A ps0d restart requires eccentricity_sat = 0 in every row. Start a new run at t = 0.'
        )


def _model(orbit):
    """Return the orbit model that consumes a saved spectrum, if any."""
    if orbit.star_planet_model == 'sp1d':
        return 'sp1d'
    if (
        orbit.planet_satellite_model in ('ps1d', 'ps1d_evec')
        and orbit.satellite.include_satellite
    ):
        return orbit.planet_satellite_model
    return None


def _star_error(orbit, row):
    """Return the reason a star orbit cannot identify a snapshot, if any."""
    if orbit.perturber != 'star':
        return "sp1d requires orbit.perturber = 'star'"
    for key in _STAR_ROW:
        if not np.isfinite(row[key]):
            return f'nonfinite star orbit coordinate {key}'
    return None


def _fields(model, row):
    """Select the interactions, orbit coordinates and clocks for this model."""
    if model == 'sp1d':
        return (
            (('planet', 'star'),),
            {key: row[key] for key in _STAR_ROW},
            ('dt_yr',),
        )
    return _PAIRS, {key: row[key] for key in _ROW}, _CLOCKS


def _profiles(orbit, model):
    """Name the interior profiles that the first step after a restart needs."""
    samples_response = model == 'sp1d' and orbit.module == 'obliqua'
    return ('phi', 'tides') + (('porosity', *OBLIQUA_PROFILES) if samples_response else ())


def _path(folder, row):
    """Use the subyear time of the selected helpfile row."""
    return os.path.join(folder, format_subyear_time(row['Time']) + '_orbit.nc')


def save_orbit(orbit, folder, row, tides, interior):
    """Write the tidal responses and the controller state beside the interior snapshot.

    The responses share the mode indices. Frequencies are in rad/s, clocks in years,
    the tidal heat source in W/kg and the other interior profiles in SI units.
    """
    model = _model(orbit)
    if not model or not tides.interactions:
        return
    if model == 'sp1d' and (reason := _star_error(orbit, row)):
        log.warning('Cannot save %s (%s).', _path(folder, row), reason)
        return
    pairs, coordinates, clocks = _fields(model, row)
    planet = tides.get(*pairs[0])
    with atomic_target(_path(folder, row)) as tmp, nc.Dataset(tmp, 'w') as ds:
        ds.model = model
        ds.module = orbit.module
        for key, value in coordinates.items():
            ds.setncattr(key, float(value))
        for key in clocks:
            value = getattr(tides, key)
            ds.setncattr(key, -1.0 if value is None else float(value))
        ds.createDimension('mode', len(planet.nmk))
        ds.createDimension('index', 3)
        ds.createDimension('cell', len(interior.phi))
        # A readable header can survive loss of the array data.
        variable = partial(ds.createVariable, fletcher32=True)
        variable('nmk', 'i8', ('mode', 'index'))[:] = planet.nmk
        for primary, other in pairs:
            response = tides.get(primary, other)
            for key, data in (
                ('sigma', response.sigma),
                ('real', response.LNk.real),
                ('imag', response.LNk.imag),
            ):
                variable(f'{primary}_{key}', 'f8', ('mode',))[:] = data
        profiles = _profiles(orbit, model)
        if 'radius' in profiles:
            ds.createDimension('edge', len(interior.radius))
        for key in profiles:
            grid = 'edge' if key == 'radius' else 'cell'
            variable(key, 'f8', (grid,))[:] = getattr(interior, key)
        if model == 'sp1d':
            return
        band = tides.resonance_state
        history = band.get('hist_d_a_rel', [])
        ds.cooldown = int(tides.evection_cooldown_remaining)
        ds.zone = int(tides.evection_zone_active)
        ds.active = int(band.get('active', False))
        ds.createDimension('sample', len(tides.evection_ecc_history))
        ds.createDimension('pair', 2)
        ds.createDimension('distance', len(history))
        variable('ecc_history', 'f8', ('sample', 'pair'))[:] = np.asarray(
            tides.evection_ecc_history
        ).reshape(-1, 2)
        variable('band_history', 'f8', ('distance',))[:] = history


def _array(ds, name, shape):
    """Reject missing cells, invalid numbers and mismatched grids."""
    values = ds.variables[name][:]
    if (
        values.shape != shape
        or np.ma.is_masked(values)
        or not np.isfinite(np.asarray(values)).all()
    ):
        raise ValueError(f'bad orbit field {name}')
    return np.asarray(values)


def _read(ds, orbit, model, row, cells):
    """Read into fresh objects so an incomplete file cannot supply half a response."""
    pairs, coordinates, clocks = _fields(model, row)
    if model == 'sp1d' and (reason := _star_error(orbit, row)):
        raise ValueError(reason)
    if (
        ds.model != model
        or ds.module != orbit.module
        or not np.array_equal(
            [ds.getncattr(k) for k in coordinates],
            list(coordinates.values()),
            equal_nan=True,
        )
    ):
        raise ValueError('orbit snapshot does not match the model, time or orbit')
    tides = Tides_t()
    for key in clocks:
        value = ds.getncattr(key)
        # Before the first out-of-band sample the storage target is unbounded.
        if key == 'fine_csv_next_target_yr' and value == -np.inf:
            tides.fine_csv_next_target_yr = -np.inf
        elif value != -1:
            if not np.isfinite(value) or value < 0 or (key == 'dt_yr' and value == 0):
                raise ValueError(f'invalid {key}')
            setattr(tides, key, float(value))
    modes = len(ds.dimensions['mode'])
    nmk = _array(ds, 'nmk', (modes, 3))
    degree, order, _ = nmk.T
    if (
        not modes
        or nmk.dtype.kind != 'i'
        or (degree < 2).any()
        or (order < -degree).any()
        or (order > degree).any()
        or not ((order == 0) | (order == 2)).any()
    ):
        raise ValueError('invalid tidal modes')
    if (
        model != 'sp1d'
        and row['eccentricity_sat'] > 0.9
        and orbit.module == 'obliqua'
        and orbit.perturber == 'satellite'
    ):
        if not response_covers(row['eccentricity_sat'], nmk, orbit.obliqua.m):
            raise ValueError('incomplete tidal response')
    low, high = snapshot_k_limits()
    kmin, kmax = kmin_kmax_for_m0_mirror(nmk)
    if kmin < low or kmax > high:
        raise ValueError('invalid tidal modes')
    for primary, other in pairs:
        response = tides.add(primary, other)
        response.nmk = nmk
        response.sigma = _array(ds, primary + '_sigma', (modes,))
        response.LNk = _array(ds, primary + '_real', (modes,)) + 1j * _array(
            ds, primary + '_imag', (modes,)
        )
    if model != 'sp1d':
        _read_evection(ds, tides)
    sizes = {key: cells + (key == 'radius') for key in _profiles(orbit, model)}
    return tides, {key: _array(ds, key, (size,)) for key, size in sizes.items()}


def _read_evection(ds, tides):
    """Restore the satellite filter and its short histories."""
    if (
        ds.cooldown < 0
        or int(ds.cooldown) != ds.cooldown
        or ds.zone not in (0, 1)
        or ds.active not in (0, 1)
    ):
        raise ValueError('invalid evection controller state')
    tides.evection_zone_active = bool(ds.zone)
    tides.evection_cooldown_remaining = int(ds.cooldown)
    distances = _array(ds, 'band_history', (len(ds.dimensions['distance']),)).tolist()
    if len(distances) > 2 or (ds.active and not distances):
        raise ValueError('invalid evection history')
    if distances:
        tides.resonance_state = dict(
            active=bool(ds.active), hist_d_a_rel=distances, d_a_rel_now=distances[-1]
        )
    samples = _array(ds, 'ecc_history', (len(ds.dimensions['sample']), 2))
    tides.evection_ecc_history = [tuple(sample) for sample in samples]


def restore_orbit(orbit, folder, row, interior):
    """Restore the selected orbit or request a fresh response before its first advance."""
    from proteus.utils.coupler import SnapshotCheckError, _netcdf_readable

    model = _model(orbit)
    if orbit.planet_satellite_model == 'ps0d' and orbit.satellite.include_satellite:
        dt = row.get('ps0d_dt_yr')
        if not isinstance(dt, (float, np.floating)) or not np.isfinite(dt) or dt <= 0:
            raise ValueError('Invalid ps0d_dt_yr in the selected orbit.')
        return Tides_t(dt_yr=dt)
    if not model:
        return Tides_t()
    if model != 'sp1d':
        check_hansen_eccentricity(row['eccentricity_sat'], response_bounds())
    path = _path(folder, row)
    try:
        if not os.path.isfile(path):
            raise FileNotFoundError('missing orbit snapshot')
        if not _netcdf_readable(path):
            raise ValueError('unreadable orbit snapshot')
        try:
            ds = nc.Dataset(path)
        except OSError as exc:
            raise SnapshotCheckError(
                f'The snapshot {path} opens in the check but not in the run ({exc}). '
                'Check whether another process holds it open.'
            ) from exc
        with ds:
            tides, profiles = _read(ds, orbit, model, row, interior.nlev_s)
    except (SnapshotCheckError, HansenEccentricityError):
        raise
    except (
        OSError,
        RuntimeError,
        KeyError,
        AttributeError,
        ValueError,
        TypeError,
        IndexError,
        OverflowError,
    ) as exc:
        if model == 'sp1d':
            log.warning(
                'Cannot restore %s (%s). The first star orbit step is approximate. '
                'The heating and melt fraction in tides_recent.dat can belong to a different step. '
                'The planet response will use the updated interior and the orbit substep '
                'will reset to orbit.solver.dt0_yr.',
                path,
                exc,
            )
            return Tides_t(needs_response=True)
        if model == 'ps1d_evec':
            from proteus.orbit.satellite import EVECTION_NEIGHBOURHOOD_FACTOR, _in_evection_band

            enter = orbit.solver.resonance_margin_enter
            leave = orbit.solver.resonance_margin_exit
            probe = {}
            _in_evection_band(row, probe, enter, leave)
            distance = abs(probe['d_a_rel_now'])
            # Only outside both neighbourhoods is the filter off for every history.
            limit = EVECTION_NEIGHBOURHOOD_FACTOR * max(enter, leave)
            if np.isfinite(distance) and distance <= limit:
                raise ValueError(
                    f'Cannot restore {path} ({exc}). Unknown evection state at |d|={distance:g} '
                    f'(limit={limit:g}, resonance_margin_enter={enter:g}, '
                    f'resonance_margin_exit={leave:g}). '
                    'Restore the matching orbit snapshot from a backup or start again.'
                ) from exc
        log.warning(
            'Cannot restore %s (%s). The first satellite step is approximate. '
            'The heating and melt fraction in tides_recent.dat can belong to a different step. '
            'Both tidal responses will use the updated interior, '
            'with the initial orbit substep.%s',
            path,
            exc,
            ' The evection band, history and cooldown start from their initial values.'
            if model == 'ps1d_evec'
            else '',
        )
        return Tides_t(needs_response=True)
    vars(interior).update(profiles)
    return tides
