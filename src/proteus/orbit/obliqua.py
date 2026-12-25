# Obliqua tidal heating module
from __future__ import annotations

import json
import logging
import os
from typing import TYPE_CHECKING

import juliacall
import netCDF4 as nc
import numpy as np
from attrs import asdict
from juliacall import Main as jl
from scipy.interpolate import interp1d

from proteus.interior_energetics.common import Interior_t
from proteus.orbit.common import OBLIQUA_PROFILES, Tides_t
from proteus.orbit.hansen import (
    HANSEN_LIMIT,
    kmin_kmax_for_e,
    padded_k_range_for_evection,
    response_covers,
)
from proteus.utils.constants import secs_per_year
from proteus.utils.helper import UpdateStatusfile
from proteus.utils.julia_common import make_julia_converters, make_log_syncer, to_julia_dict

# Obliqua-precision-bound converters
_jlarr, _jlsca_float, _jlsca_prec = make_julia_converters('Obliqua')

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

Obliqua_LOGFILE_NAME = 'obliqua_recent.log'


def import_obliqua(dirs: dict):
    """Activate Obliqua's own cloned-and-instantiated Julia project
    (``dirs['obliqua']``, populated by ``tools/get_obliqua.sh``) and import
    it into the shared juliacall session.
    """
    log.debug('Import Obliqua...')
    jl.seval('using Pkg')
    jl.Pkg.activate(dirs['obliqua'])
    jl.seval('using Obliqua')


def _join_user_bounds(k_min: int, k_max: int, config: Config) -> tuple[int, int]:
    """Widen a harmonic range to the integer ``k_min`` and ``k_max`` of the config."""
    user_min, user_max = config.orbit.obliqua.k_min, config.orbit.obliqua.k_max
    if isinstance(user_min, int):
        k_min = min(k_min, user_min)
    if isinstance(user_max, int):
        k_max = max(k_max, user_max)
    return k_min, k_max


def _sp1d_checks_harmonics(hf_row: dict, config: Config) -> bool:
    """Whether ``sp1d`` checks the response: above 0.9, up to the end of the Hansen grid."""
    e = hf_row['eccentricity']
    return config.orbit.star_planet_model == 'sp1d' and 0.9 < e <= HANSEN_LIMIT


def _star_k_range(hf_row: dict, config: Config) -> tuple:
    """(s_min, s_max) to pass to Obliqua's 'adaptive' spectrum for the star orbit."""
    if not _sp1d_checks_harmonics(hf_row, config):
        return config.orbit.obliqua.k_min, config.orbit.obliqua.k_max
    return _join_user_bounds(*kmin_kmax_for_e(hf_row['eccentricity']), config)


def _warn_short_star_response(hf_row: dict, tides_o: Tides_t, config: Config) -> None:
    """Report 1 time per run that Obliqua returned fewer harmonics than the star orbit needs."""
    if tides_o.short_response_warned or not _sp1d_checks_harmonics(hf_row, config):
        return
    nmk, e = tides_o.get('planet', 'star').nmk, hf_row['eccentricity']
    if not response_covers(e, nmk, config.orbit.obliqua.m):
        tides_o.short_response_warned = True
        log.warning(
            'At eccentricity %g the orbit step needs harmonics from k = %d to %d, and some are '
            'missing in the %d that Obliqua returned (k = %d to %d). The next orbit step repeats '
            'the tidal response. A restart from this state begins with an approximate orbit step.',
            e,
            *kmin_kmax_for_e(e),
            len(nmk),
            nmk[:, 2].min(),
            nmk[:, 2].max(),
        )


def _padded_obliqua_k_range(
    hf_row: dict, interior_o: Interior_t, tides_o: Tides_t, config: Config
) -> tuple:
    """(s_min, s_max) to pass to Obliqua's 'adaptive' spectrum for the
    satellite-perturber (evection) case.

    An explicit user-supplied ``k_min``/``k_max`` (an int, not ``'none'``)
    is only ever WIDENED by the padding, never narrowed past what the user
    configured.
    """
    e_now = float(hf_row['eccentricity_sat'])
    padding_factor = float(config.orbit.obliqua.evection_padding_factor)
    if tides_o.evection_zone_active and padding_factor > 0:
        t_now = float(hf_row['Time'])
        e_prev = hf_row.get('_obliqua_prev_ecc')
        t_prev = hf_row.get('_obliqua_prev_time')
        de_dt_yr = 0.0
        if e_prev is not None and t_prev is not None and t_now > t_prev:
            de_dt_yr = (e_now - float(e_prev)) / (t_now - float(t_prev))
        k_min_pad, k_max_pad = padded_k_range_for_evection(
            e_now, de_dt_yr, float(interior_o.dt), padding_factor=padding_factor
        )
        hf_row['_obliqua_prev_ecc'] = e_now
        hf_row['_obliqua_prev_time'] = t_now
    elif e_now > 0.9 and config.orbit.planet_satellite_model in ('ps1d', 'ps1d_evec'):
        k_min_pad, k_max_pad = kmin_kmax_for_e(e_now)
    else:
        return config.orbit.obliqua.k_min, config.orbit.obliqua.k_max

    return _join_user_bounds(k_min_pad, k_max_pad, config)


# Config fields that must NOT pass straight through into Obliqua's cfg dict:
# k_min/k_max are PROTEUS-side inputs to the adaptive s_min/s_max window
# computed per call (see run_obliqua/lookup_from_interior, each of which sets
# its own s_min/s_max or k_min/k_max explicitly); evection_padding_factor and
# verbosity are PROTEUS-side bookkeeping Obliqua itself never reads.
_OBLIQUA_CFG_EXCLUDE = ('k_min', 'k_max', 'evection_padding_factor', 'verbosity')


def _obliqua_module_cfg(config: Config, module_fluid: str | None = None) -> dict:
    """Obliqua options for ``cfg['orbit']['obliqua']``, built from ``config.orbit.obliqua``.

    Every config field is copied (``attrs.asdict``), so a new field reaches Obliqua
    without a change here. Then:

    - the PROTEUS-only fields in ``_OBLIQUA_CFG_EXCLUDE`` are dropped;
    - ``visc_l`` and ``visc_s`` are added, from the interior's melt and solid viscosity;
    - ``fluid.sigma_R_factor`` is replaced by ``fluid.sigma_R_inf``
      (= ``sigma_R_factor * sigma_R``), the name Obliqua reads;
    - if the fluid model that runs is ``fluid1d-relax``, ``visc_lus`` and ``visc_sus``
      become infinite, so Obliqua treats the whole interior as one fluid segment.

    The caller adds its own ``s_min``/``s_max`` and call-specific keys (``spectrum``,
    ``store_3D``, ...).

    Parameters
    ----------
    config : Config
        PROTEUS config.
    module_fluid : str, optional
        Fluid model of this call when it differs from the configured one (the 0-D
        satellite lookup passes ``'fluid0d'``). Default: the configured model.

    Returns
    -------
    dict
        The Obliqua options.
    """
    obliqua_cfg = asdict(config.orbit.obliqua)
    for key in _OBLIQUA_CFG_EXCLUDE:
        obliqua_cfg.pop(key, None)

    obliqua_cfg['visc_l'] = 10**config.interior_energetics.melt_log10visc
    obliqua_cfg['visc_s'] = 10**config.interior_energetics.solid_log10visc

    fluid = obliqua_cfg['fluid']
    fluid['sigma_R_inf'] = fluid.pop('sigma_R_factor') * fluid['sigma_R']

    # fluid1d-relax solves the whole column and classifies the layers itself: one fluid
    # segment. A call running another fluid model keeps the configured hand-off viscosities.
    runs = obliqua_cfg['module_fluid'] if module_fluid is None else module_fluid
    if runs == 'fluid1d-relax':
        obliqua_cfg['visc_lus'] = obliqua_cfg['visc_sus'] = float('inf')

    return obliqua_cfg


# Bulk modulus profiles the interior rheology sets for run_obliqua
_RHEOLOGY_PROFILES = ('bulkd', 'bulk_liq')


def run_obliqua(
    hf_row: dict, dirs: dict, interior_o: Interior_t, tides_o: Tides_t, config: Config
) -> float:
    """Run the Obliqua tidal heating module.

    Sets the interior tidal heating and returns k-love number. All tidal love-numbers
    are stored in the tides_o object for the specific perturber.

    For the satellite perturber, the adaptive k-range window handed to
    Obliqua is padded ahead of where eccentricity is headed over the next
    macro-step while ``tides_o.evection_zone_active`` is set -- see
    ``_padded_obliqua_k_range``. For the star perturber above eccentricity
    0.9 it holds every harmonic of the ``sp1d`` step -- see ``_star_k_range``.

    Parameters
    ----------
        hf_row : dict
            Dictionary of current runtime variables
        dirs: dict
            Dictionary of directories.
        interior_o: Interior_t
            Struct containing interior arrays at current time.
        tides_o: Tides_t
            Struct containing tidal arrays at current time.
        config: Config
            PROTEUS config object
    Returns
    ----------
        Imk: float
            Averaged imaginary part of the k love numbers.
    """

    # Calculate axial frequency of rotation
    axial = _jlsca_prec(2 * np.pi / hf_row['axial_period'])

    if config.orbit.perturber == 'star':
        log.debug('Running Obliqua for star-planet tides...')

        # Calculate orbital frequency of rotation
        omega = _jlsca_prec(2 * np.pi / hf_row['orbital_period'])

        # Convert planet-star orbital eccentricity, semi-major axis, and mass
        ecc = _jlsca_float(hf_row['eccentricity'])
        sma = _jlsca_float(hf_row['semimajorax'])
        M_pert = _jlsca_float(hf_row['M_star'])

        s_min_eff, s_max_eff = _star_k_range(hf_row, config)

    elif config.orbit.perturber == 'satellite':
        log.debug('Running Obliqua for satellite-planet tides...')

        # Calculate orbital frequency of rotation
        omega = _jlsca_prec(2 * np.pi / hf_row['orbital_period_sat'])

        # Convert planet-satellite orbital eccentricity, semi-major axis, and mass
        ecc = _jlsca_float(hf_row['eccentricity_sat'])
        sma = _jlsca_float(hf_row['semimajorax_sat'])
        M_pert = _jlsca_float(hf_row['M_sat'])

        # Compute the padded k-range for the next macro-step if in/near evection band
        s_min_eff, s_max_eff = _padded_obliqua_k_range(hf_row, interior_o, tides_o, config)

    else:
        UpdateStatusfile(dirs, 26)
        raise ValueError(
            f"run_obliqua requires config.orbit.perturber to be 'star' or 'satellite', "
            f'got {config.orbit.perturber!r}'
        )

    # Determine the spectrum type to use for this call, `legacy` mimics `lovepy` and
    # assumes spin-orbit synchronization with eccentricity << 1.
    spectrum = 'legacy' if config.orbit.star_planet_model == 'sp0d' else 'adaptive'

    # Calculate heating using obliqua
    power_prf, power_blk, nmk, sigma, LNk, lov = _run_tides(
        hf_row,
        dirs,
        interior_o,
        config,
        (omega, axial, ecc, sma, M_pert),
        {'spectrum': spectrum, 's_min': s_min_eff, 's_max': s_max_eff},
    )

    if config.interior_energetics.module == 'dummy':
        # Both shells have the same density, so their masses scale with the difference in r³.
        weights = np.diff(np.asarray(lov['radius']) ** 3)
        interior_o.tides[0] = np.average(power_prf, weights=weights)

    else:
        # Store result, flipping for SPIDER
        if config.interior_energetics.module == 'spider':
            interior_o.tides[:] = power_prf[::-1]
        else:
            interior_o.tides[:] = power_prf[:]

        # Verify result against bulk calculation
        power_blk /= np.sum(lov['mass'])
        log.debug('    power from bulk calc: %.3e W kg-1' % power_blk)

    # Store results in tides_o structure
    storage = tides_o.add(primary='planet', perturber=config.orbit.perturber)
    storage.nmk = np.vstack(nmk).astype(int)
    storage.sigma = np.asarray(sigma, dtype=float)
    storage.LNk = np.array(LNk, dtype=complex, copy=True)
    # A static tide does no work. A missing real part gets the fluid limit
    # 3/(2(n-1)), and 0 at n = 1, as in solid0d without rigidity.
    static = storage.sigma == 0
    storage.LNk.imag[static] = 0.0
    missing = static & ~np.isfinite(storage.LNk.real)
    degree = storage.nmk[:, 0]
    storage.LNk.real[missing & (degree == 1)] = 0.0
    higher = missing & (degree >= 2)
    storage.LNk.real[higher] = 1.5 / (degree[higher] - 1)
    if config.orbit.perturber == 'star':
        _warn_short_star_response(hf_row, tides_o, config)

    # Logging
    sync_log_files(dirs['output'])

    # Return the mean of the absolute value of the imaginary part of the k love numbers,
    # with a sign consistent with omega. This is purely for `sp0d` and reflects `lovepy`.
    return -np.sign(float(omega)) * np.mean(np.abs(np.imag(storage.LNk)))


def _interior_arrays(dirs: dict, interior_o: Interior_t, config: Config) -> dict:
    """Julia arrays of the interior profiles, from the core to the surface.

    Parameters
    ----------
    dirs : dict
        Dictionary of directories, for the status file of a missing profile.
    interior_o : Interior_t
        Interior profiles.
    config : Config
        PROTEUS configuration.
    """
    # The interior rheology ('nur' or 'kervazo') sets every modulus profile Obliqua takes;
    # the one-phase Kervazo fits leave the two-phase ones at zero
    missing = [k for k in _RHEOLOGY_PROFILES if getattr(interior_o, k, None) is None]
    if missing:
        UpdateStatusfile(dirs, 26)
        raise ValueError(
            f'Obliqua needs the {", ".join(missing)} profile of the interior, which '
            "interior_energetics.rheology_elastic_prf = 'nur' or 'kervazo' sets"
        )

    # Copy the interior arrays
    arr_keys = ('phi', *OBLIQUA_PROFILES)
    lov = {k: np.array(getattr(interior_o, k), copy=True, dtype=float) for k in arr_keys}
    # Obliqua takes the melt volume fraction (porosity) as phi; the interior's phi is by mass
    porosity = getattr(interior_o, 'porosity', None)
    if porosity is not None:
        lov['phi'] = np.array(porosity, copy=True, dtype=float)

    # Reverse arrays if using SPIDER
    #  Such that i=0 is at the CMB
    if config.interior_energetics.module == 'spider':
        for k in arr_keys:
            lov[k] = lov[k][::-1]

    if config.interior_energetics.module == 'dummy':
        # Construct arrays for obliqua (we need two cells, three edges here)
        for k in arr_keys:
            if k == 'radius':
                rmid = np.median(lov['radius'])
                arr = [lov['radius'][0], rmid, lov['radius'][1]]
                lov[k] = _jlarr(arr[:])
            else:
                arr = [lov[k][0], lov[k][0]]
                lov[k] = _jlarr(arr[:])

    else:
        # for spider/aragog
        # Construct arrays for obliqua using the full interior profile.
        # Obliqua's solid/mushy/fluid multi-phase model resolves the
        # liquid/solid transition internally, so no viscosity-based
        # cutoff is needed here (unlike LovePy's single-phase model).
        n_lev = interior_o.nlev_s
        for k in arr_keys:
            if k == 'radius':
                i = n_lev + 1
            else:
                i = n_lev
            lov[k] = _jlarr(lov[k][:i])

    return lov


def _run_tides(
    hf_row: dict,
    dirs: dict,
    interior_o: Interior_t,
    config: Config,
    orbit: tuple,
    options: dict,
):
    """Call Obliqua for the present interior.

    Parameters
    ----------
    hf_row : dict
        Runtime variables; reads the time and the core density.
    dirs : dict
        Dictionary of directories.
    interior_o : Interior_t
        Interior profiles.
    config : Config
        PROTEUS configuration.
    orbit : tuple
        Orbital and axial frequency [rad/s], eccentricity, semi-major axis [m] and mass of
        the perturber [kg], as Julia numbers.
    options : dict
        Obliqua options of this call, on top of those of the configuration.

    Returns
    -------
    tuple
        Heating profile [W/kg], total heating [W], modes, forcing frequencies [rad/s],
        complex Love numbers and the interior arrays of the call.
    """
    lov = _interior_arrays(dirs, interior_o, config)

    # Create configuration dictionary for Obliqua
    cfg = {
        'title': 'PROTEUS_run_' + str(round(hf_row['Time'])),
        'params': {
            'out': {
                'path': dirs['output/data'],
                'time': round(hf_row['Time']),
            },
        },
        'orbit': {
            'obliqua': {
                **_obliqua_module_cfg(config),
                **options,
            },
        },
        'interior_energetics': {
            'grain_size': config.interior_energetics.grain_size,
        },
        'struct': {
            'core_density': hf_row.get('core_density', config.interior_struct.core_density),
            'core_shear': config.interior_energetics.boundary.core_shear,
            'core_bulk': config.interior_energetics.boundary.core_bulk,
        },
    }

    cfg = to_julia_dict(cfg)

    # Calculate heating using obliqua
    try:
        # Extract arrays
        rho = lov['density']
        radius = lov['radius']
        visc = lov['visc']
        bulk_visc = lov['bulk_visc']
        shear = lov['shear']
        bulk = lov['bulk']
        phi = lov['phi']
        bulkd = lov['bulkd']
        bulk_liq = lov['bulk_liq']

        # Permeability from the interior; apply Obliqua's porosity limit
        perm, phi = jl.Obliqua.interior.limit_porosity(lov['perm'], phi, cfg)

        # Run Obliqua to get tidal heating profile and love number
        result = jl.Obliqua.run_tides(
            *orbit,
            rho,
            radius,
            visc,
            bulk_visc,
            shear,
            bulk,
            bulkd,
            bulk_liq,
            phi,
            perm,
            cfg,
        )

    except juliacall.JuliaError as e:
        UpdateStatusfile(dirs, 26)
        log.error(e)
        raise RuntimeError('Encountered problem when running Obliqua module')

    return *result, lov


def run_love_spectrum(
    hf_row: dict,
    dirs: dict,
    interior_o: Interior_t,
    config: Config,
    lowest: float,
    highest: float,
    samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Degree-2 Love number of the planet at log-spaced forcing frequencies.

    The heating of the interior stays unchanged.

    Parameters
    ----------
    hf_row : dict
        Runtime variables with the orbit of the planet around the star.
    dirs : dict
        Dictionary of directories.
    interior_o : Interior_t
        Interior profiles.
    config : Config
        PROTEUS configuration.
    lowest, highest : float
        Range of the forcing frequency [rad/s].
    samples : int
        Number of frequencies.

    Returns
    -------
    sigma : ndarray
        Forcing frequencies [rad/s], increasing.
    LNk : ndarray
        Complex Love number k2 at each frequency.
    """
    orbit = (
        *(_jlsca_prec(2 * np.pi / hf_row[key]) for key in ('orbital_period', 'axial_period')),
        *(_jlsca_float(hf_row[key]) for key in ('eccentricity', 'semimajorax', 'M_star')),
    )
    # Obliqua takes the range as log10 of the period in kyr
    p_min, p_max = (
        float(np.log10(2 * np.pi / (edge * 1e3 * secs_per_year))) for edge in (highest, lowest)
    )
    options = {
        'n': [2],
        'm': [2],
        'spectrum': 'full',
        'N_sigma': samples,
        'p_min': p_min,
        'p_max': p_max,
        's_min': 'none',
        's_max': 'none',
        'store_3D': False,
        'enforce_ec': False,
    }
    *_, sigma, LNk, _ = _run_tides(hf_row, dirs, interior_o, config, orbit, options)
    sync_log_files(dirs['output'])
    order = np.argsort(sigma)
    return np.array(sigma, dtype=float)[order], np.array(LNk, dtype=complex)[order]


def lookup_from_interior(dirs: dict, config: Config):
    """Run the Obliqua tidal heating module for a simple 0-D interior model.

    Constructs the full k-love number spectrum lookup table.

    Parameters
    ----------
        dirs: dict
            Dictionary of directories.
        config: Config
            PROTEUS config object
    """

    log.info('Running Obliqua for lookup table generation...')

    # Read interior arrays from json file
    file_path = config.orbit.satellite.love_number_sat

    if not file_path:
        UpdateStatusfile(dirs, 26)
        raise ValueError(
            'Satellite tidal data file path (`config.orbit.satellite.love_number_sat`) is not specified.'
        )

    # read interior arrays from json file
    with open(file_path) as f:
        d = json.load(f)

        # Convert orbital parameters to Julia types (not used for lookup table generation, but required by Obliqua)
        omega = _jlsca_prec(d['omega'])
        axial = _jlsca_prec(d['axial'])
        ecc = _jlsca_float(d['ecc'])
        sma = _jlsca_float(d['sma'])
        M_pert = _jlsca_float(d['S_mass'])

        # Extract the iron core density from interior density profile, and convert the rest to a Julia array
        density_full = np.array(d['density'], copy=True, dtype=float)
        core_density = density_full[0]
        rho = _jlarr(density_full[1:])

        radius = _jlarr(np.array(d['radius'], copy=True, dtype=float))
        visc_np = np.array(d['visc'], copy=True, dtype=float)
        visc = _jlarr(visc_np)
        # bulk viscosity from the file, else eta / phi
        if 'bulk_visc' in d:
            bulk_visc = _jlarr(np.array(d['bulk_visc'], copy=True, dtype=float))
        else:
            bulk_visc = _jlarr(visc_np / (np.array(d['phi'], dtype=float) + 1e-15))
        shear = _jlarr(np.array(d['shear'], copy=True, dtype=float))
        bulk = _jlarr(np.array(d['bulk'], copy=True, dtype=float))
        phi = _jlarr(np.array(d['phi'], copy=True, dtype=float))

    # The lookup runs the 0-D models below, which segment the interior by viscosity, so the
    # configured hand-off viscosities apply even when the run itself uses fluid1d-relax
    obliqua_cfg = _obliqua_module_cfg(config, module_fluid='fluid0d')
    # solid0d reads only the shear modulus and viscosity, fluid0d only the density and
    # radius: the drained and melt bulk moduli and the permeability stay zero
    n_lay = len(np.atleast_1d(d['phi']))
    bulkd, bulk_liq, perm = (_jlarr(np.zeros(n_lay)) for _ in range(3))

    # Create configuration dictionary for Obliqua
    cfg = {
        'title': 'Lookup_table',
        'params': {
            'out': {
                'path': dirs['output/data'],
                'time': round(0.0),  # store the Obliqua output file at t=0 to avoid
            },  # overwriting the main PROTEUS+Obliqua output file
        },
        'orbit': {
            'obliqua': {
                **obliqua_cfg,
                'store_3D': False,
                'enforce_ec': False,
                'optimize_scales': False,
                'solid_shell': False,
                'spectrum': 'full',  # full for lookup table generation
                'N_sigma': 100,  # number of frequency points for the lookup table
                'p_min': -8,  # Minimum period for orbital and axial frequencies [log(kyr)]
                'p_max': 4,  # Maximum period for orbital and axial frequencies [log(kyr)]
                'k_min': 'none',  # not used for lookup table generation, k = 1 for all samples
                'k_max': 'none',  # not used for lookup table generation, k = 1 for all samples
                # use 0-D modules for lookup table generation, since we are only interested in
                # the love number spectrum for an unresolved interior structure.
                'module_solid': 'solid0d',
                'module_mushy': 'none',
                'module_fluid': 'fluid0d',
            },
        },
        # Not used:
        'interior_energetics': {
            'grain_size': config.interior_energetics.grain_size,
        },
        # Used:
        'struct': {
            'core_density': core_density,  # used for density contrast in the fluid0d module
            'core_shear': config.interior_energetics.boundary.core_shear,  # not used
            'core_bulk': config.interior_energetics.boundary.core_bulk,  # not used
        },
    }

    cfg = to_julia_dict(cfg)

    # Calculate heating using obliqua
    try:
        # Run Obliqua to get tidal heating profile and love number
        power_prf, power_blk, nmk, sigma, LNk = jl.Obliqua.run_tides(
            omega,
            axial,
            ecc,
            sma,
            M_pert,
            rho,
            radius,
            visc,
            bulk_visc,
            shear,
            bulk,
            bulkd,
            bulk_liq,
            phi,
            perm,
            cfg,
        )

    except juliacall.JuliaError as e:
        UpdateStatusfile(dirs, 26)
        log.error(e)
        raise RuntimeError('Encountered problem when running Obliqua module')

    # Store lookup table in netcdf file
    nc_path = os.path.join(dirs['output/data'], 'sat_tides.nc')
    with nc.Dataset(nc_path, 'w', format='NETCDF4') as ds:
        N = len(nmk)

        ds.createDimension('mode', N)

        # Ensure elements are extracted cleanly from Julia objects to standard Python/NumPy types
        nmk_rows = [[int(mode[0]), int(mode[1]), int(mode[2])] for mode in nmk]
        nmk_np = np.array(nmk_rows, dtype=np.int64)

        n_vals = nmk_np[:, 0]
        m_vals = nmk_np[:, 1]
        k_vals = nmk_np[:, 2]

        v_n = ds.createVariable('n', 'i4', ('mode',))
        v_m = ds.createVariable('m', 'i4', ('mode',))
        v_k = ds.createVariable('k', 'i4', ('mode',))
        v_sigma = ds.createVariable('sigma', 'f8', ('mode',))
        v_LNk_r = ds.createVariable('LNk_real', 'f8', ('mode',))
        v_LNk_i = ds.createVariable('LNk_imag', 'f8', ('mode',))

        v_n[:] = n_vals
        v_m[:] = m_vals
        v_k[:] = k_vals
        v_sigma[:] = np.array(sigma, dtype=np.float64)
        v_LNk_r[:] = np.real(np.array(LNk, dtype=np.complex128))
        v_LNk_i[:] = np.imag(np.array(LNk, dtype=np.complex128))


def LN_from_lookup(hf_row: dict, dirs: dict, tides_o: Tides_t, config: Config):
    """Extract and populate Love numbers for a satellite from a pre-generated lookup table.

    Since Hansen coefficients dictate which modes are relevant for tidal forcing and depend
    only on orbital eccentricity, this function interpolates/matches the Love numbers (LNk)
    for relevant modes from an Obliqua lookup file spanning a broad frequency range.

    Parameters
    ----------
        hf_row : dict
            Dictionary of current runtime variables
        dirs: dict
            Dictionary of directories.
        tides_o: Tides_t
            Struct containing tidal arrays at current time.
        config: Config
            PROTEUS config object
    """
    # Fetch relevant modes from planet-side forcing
    nmk_p = np.asarray(tides_o.get(primary='planet', perturber='satellite').nmk)

    # Vectorized calculation of forcing frequencies (sigma_s = m * omega_rot - k * omega_orb)
    axial_freq_s = 2.0 * np.pi / hf_row['axial_period_sat']
    orbit_freq_s = 2.0 * np.pi / hf_row['orbital_period_sat']

    # nmk_p[:, 1] is 'm', nmk_p[:, 2] is 'k'
    sigma_s = nmk_p[:, 1] * axial_freq_s - nmk_p[:, 2] * orbit_freq_s

    # Retrieve or load satellite lookup data
    try:
        lookup = tides_o.get(primary='satellite_dict', perturber='planet')
    except KeyError:
        file_path = config.orbit.satellite.love_number_sat

        # Check if the file path is specified
        if not file_path:
            UpdateStatusfile(dirs, 26)
            raise ValueError(
                'Satellite tidal data file path (`config.orbit.satellite.love_number_sat`) is not specified.'
            )

        # check the file extension to determine how to read the lookup data or generate it if it doesn't exist
        if file_path.endswith('.nc'):
            # Read the netcdf file
            pass
        elif file_path.endswith('.json'):
            # Generate the lookup data (sat_tides.nc) from the interior json file
            lookup_from_interior(dirs, config)
            # Update the file path to point to the newly generated netcdf file
            file_path = os.path.join(dirs['output/data'], 'sat_tides.nc')

        tides_o.add_from_file(primary='satellite_dict', perturber='planet', file_path=file_path)

        lookup = tides_o.get(primary='satellite_dict', perturber='planet')

    # Extract lookup arrays
    sigma_lookup = np.asarray(lookup.sigma)
    nmk_lookup = np.asarray(lookup.nmk)
    LNk_lookup = np.asarray(lookup.LNk)

    # Interpolate Love numbers degree-by-degree
    LNk_s = np.zeros(len(nmk_p), dtype=complex)

    for n in np.unique(nmk_p[:, 0]):
        # Lookup entries for this degree
        lookup_mask = nmk_lookup[:, 0] == n

        if not np.any(lookup_mask):
            UpdateStatusfile(dirs, 26)
            raise ValueError(f'Lookup table does not contain degree n = {int(n)}.')

        sigma_n = sigma_lookup[lookup_mask]
        LNk_n = LNk_lookup[lookup_mask]

        # Create symmetric lookup
        sigma_sym = np.concatenate((-sigma_n[::-1], sigma_n))
        LNk_sym = np.concatenate((np.conjugate(LNk_n[::-1]), LNk_n))

        # Sort for interpolation
        order = np.argsort(sigma_sym)
        sigma_sym = sigma_sym[order]
        LNk_sym = LNk_sym[order]

        interp_real = interp1d(
            sigma_sym,
            LNk_sym.real,
            kind='linear',
            bounds_error=False,
            fill_value='extrapolate',
        )

        interp_imag = interp1d(
            sigma_sym,
            LNk_sym.imag,
            kind='linear',
            bounds_error=False,
            fill_value='extrapolate',
        )

        # Modes requiring this degree
        mode_mask = nmk_p[:, 0] == n

        sigma_eval = sigma_s[mode_mask]

        LNk_s[mode_mask] = interp_real(sigma_eval) + 1j * interp_imag(sigma_eval)

    # Enforce normalization
    zero_mask = (nmk_p[:, 1] < 0) & (nmk_p[:, 2] < 0)
    LNk_s[zero_mask] = 0.0 + 0.0j

    # Store results
    storage = tides_o.add(primary='satellite', perturber='planet')
    storage.nmk = nmk_p
    storage.sigma = sigma_s
    storage.LNk = LNk_s


def read_ncdf(fpath: str):
    out = {}
    ds = nc.Dataset(fpath)

    for key in ds.variables.keys():
        out[key] = ds.variables[key][:]

    ds.close()
    return out


def read_ncdfs(output_dir: str, times: list):
    return [read_ncdf(os.path.join(output_dir, 'data', '%d_obliqua.nc' % t)) for t in times]


def setup_logging(dirs: dict, verbosity: int):
    # Setup logging from Obliqua
    #    This handle will be kept open throughout the PROTEUS simulation, so the file
    #    should not be deleted at runtime. However, it will be emptied when appropriate.
    logpath = os.path.join(dirs['output'], Obliqua_LOGFILE_NAME)
    jl.Obliqua.setup_logging(logpath, verbosity)

    log.debug("Obliqua will log to '%s'" % logpath)


# Bound to Obliqua's own recent-run logfile name -- see make_log_syncer's
# docstring; agni.py binds the same factory to its own AGNI_LOGFILE_NAME.
sync_log_files = make_log_syncer(Obliqua_LOGFILE_NAME)
