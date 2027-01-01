# Generic stellar evolution wrapper
from __future__ import annotations

import logging
import os
import shutil
from typing import TYPE_CHECKING

import numpy as np

from proteus.observe.common import read_spectrum
from proteus.star.phoenix import MASS_LIM, phoenix_params
from proteus.utils.constants import AU, M_sun, R_sun, const_sigma, ergcm2stoWm2
from proteus.utils.data import RELOCATE_HINT, GetFWLData
from proteus.utils.helper import format_subyear_time, status_on_error
from proteus.utils.phys import absorbed_stellar_flux

log = logging.getLogger('fwl.' + __name__)

if TYPE_CHECKING:
    from mors import StarLight

    from proteus import Proteus
    from proteus.config import Config


@status_on_error(23)
def init_star(handler: Proteus):
    """
    Prepare the evolution track of the star and its spectrum today.

    An error of the track or of the spectrum records status 23.

    Parameters
    ----------
    handler : Proteus
        Proteus object instance
    """

    log.info('Preparing stellar model')
    log.info('')

    # Dummy star module does not require preparation

    # Prepare MORS
    if handler.config.star.module == 'mors':
        import mors

        mors_cfg = handler.config.star.mors
        fwl_dir = handler.directories['fwl']

        if mors_cfg.star_path is not None:
            star_modern_path = mors_cfg.star_path

            # if e.g. $HOME or $FWL_DATA is included in the path, expand it
            star_modern_path = os.path.expandvars(os.path.expanduser(star_modern_path))

            log.info('Using custom stellar spectrum path.')
            if not os.path.exists(star_modern_path):
                raise FileNotFoundError(
                    f'Custom stellar spectrum path does not exist: {star_modern_path}'
                )

        else:
            # PHOENIX builds its spectrum from the stellar track, so star_name
            # may be None there; for the file-based sources an empty name falls
            # through to the not-found handling below.
            starname_input = (mors_cfg.star_name or '').strip()
            star_id = starname_input.lower().replace(' ', '-').replace('gj-', 'gj')
            star_file = star_id + '.txt'

            # Solar special cases
            solar_key = starname_input.lower().replace(' ', '')

            # Make sure lowercase keys match available solar files
            solar_map = {
                'sun': 'sun.txt',
                'sun0.6ga': 'Sun0.6Ga.txt',
                'sun1.8ga': 'Sun1.8Ga.txt',
                'sun2.4ga': 'Sun2.4Ga.txt',
                'sun2.7ga': 'Sun2.7Ga.txt',
                'sun3.8ga': 'Sun3.8Ga.txt',
                'sun4.4ga': 'Sun4.4Ga.txt',
                'sun5.6gyr': 'Sun5.6Gyr.txt',
                'sunmodern': 'SunModern.txt',
            }

            from proteus.data import (
                STELLAR_SPECTRA_MUSCLES,
                STELLAR_SPECTRA_NAMED,
                STELLAR_SPECTRA_SOLAR,
                _dataset,
                dataset_dir,
            )

            # Paths to MUSCLES spectra
            muscles_dir = dataset_dir(STELLAR_SPECTRA_MUSCLES, data_root=fwl_dir)
            solar_dir = dataset_dir(STELLAR_SPECTRA_SOLAR, data_root=fwl_dir)
            muscles_path = os.path.join(muscles_dir, star_file)
            named_dir = dataset_dir(STELLAR_SPECTRA_NAMED, data_root=fwl_dir)
            # Named serves only stars the MUSCLES and solar registries do not list, so a missing
            # local file never switches the spectrum; Named names keep their case (HIP67522.txt).
            listed = set(_dataset(STELLAR_SPECTRA_MUSCLES).registry())
            listed |= set(_dataset(STELLAR_SPECTRA_SOLAR).registry())
            named = {f.lower(): f for f in _dataset(STELLAR_SPECTRA_NAMED).registry()}
            named_path = os.path.join(named_dir, named.get(star_file, star_file))

            # Pick the intended solar_path:
            if solar_key in solar_map:
                solar_path = os.path.join(solar_dir, solar_map[solar_key])
            else:
                solar_path = os.path.join(solar_dir, star_file)

            src = mors_cfg.spectrum_source
            fetch = (
                '`proteus get solar`'
                if solar_key in solar_map
                else f'`proteus get muscles --star {star_id or "<name>"}`'
            )

            # spectrum_source = None -> try MUSCLES, then solar, then Named
            if src is None:
                if os.path.exists(muscles_path):
                    star_modern_path = muscles_path
                elif os.path.exists(solar_path):
                    star_modern_path = solar_path
                elif star_file not in listed and os.path.exists(named_path):
                    star_modern_path = named_path
                else:
                    log.error(
                        f"No stellar spectrum found for '{mors_cfg.star_name}' in reference data."
                    )
                    log.error(
                        'Check the available spectra at https://proteus-framework.org/PROTEUS/Reference/data.html#stellar-spectra.'
                    )
                    raise FileNotFoundError(
                        f"No MUSCLES, solar or Named spectrum found in reference data for '{mors_cfg.star_name}'. "
                        f'Fetch it with {fetch}. `proteus get stellar` fetches the Named spectra. '
                        f'{RELOCATE_HINT}'
                    )

            # spectrum_source = 'solar'
            elif src == 'solar':
                if os.path.exists(solar_path):
                    star_modern_path = solar_path
                elif os.path.exists(muscles_path):
                    log.warning(
                        f"Requested solar spectrum for '{mors_cfg.star_name}', but file cannot be found in solar reference data. "
                    )
                    log.warning('Using available MUSCLES spectrum.')
                    log.warning(
                        "To use MUSCLES by default, set star.mors.spectrum_source = 'muscles'."
                    )
                    star_modern_path = muscles_path
                else:
                    log.error(
                        f"Requested solar spectrum for '{mors_cfg.star_name}', but the file cannot be found in reference data."
                    )
                    log.error(
                        "If you would like to use the NREL modern solar spectrum, please set star.mors.star_name = 'sun'."
                    )
                    raise FileNotFoundError(
                        f"No solar or MUSCLES spectrum for '{mors_cfg.star_name}'. "
                        f'Fetch it with {fetch}. {RELOCATE_HINT}'
                    )

            # spectrum_source = 'muscles'
            elif src == 'muscles':
                if os.path.exists(muscles_path):
                    star_modern_path = muscles_path
                elif os.path.exists(solar_path):
                    log.warning(
                        f"Requested MUSCLES spectrum for '{mors_cfg.star_name}', but the file cannot be found in MUSCLES reference data."
                    )
                    log.warning(
                        'The file is available in solar reference data. Using that instead.'
                    )
                    log.warning(
                        "To use solar by default, set star.mors.spectrum_source = 'solar'."
                    )
                    star_modern_path = solar_path
                else:
                    log.error(
                        f"Requested MUSCLES spectrum for '{mors_cfg.star_name}', but the file cannot be found in MUSCLES reference data."
                    )
                    log.error(
                        'Check the available MUSCLES spectra at https://proteus-framework.org/PROTEUS/Reference/data.html#stellar-spectra'
                    )
                    log.error('To download all MUSCLES spectra: proteus get muscles --all')
                    log.error(
                        "If no observed spectrum is available, consider using a PHOENIX synthetic spectrum by setting star.mors.spectrum_source = 'phoenix'."
                    )
                    raise FileNotFoundError(
                        f"No MUSCLES spectrum for '{mors_cfg.star_name}'. "
                        f'Fetch it with {fetch}. {RELOCATE_HINT}'
                    )

            # spectrum_source = 'phoenix'
            elif src == 'phoenix':
                star_modern_path = None

            else:
                log.error(f'Unknown star.mors.spectrum_source = {src}')
                raise ValueError(f'Unknown spectrum_source: {src}')

        # Clip mass if required
        tracks = mors_cfg.tracks
        Mstar = float(np.clip(handler.config.star.mass, *MASS_LIM[tracks]))
        if Mstar != handler.config.star.mass:
            log.warning(f'Star mass out of range. Clipped to {Mstar} Msun')

        if tracks == 'spada':
            # A percentile is a rotation rate at 1 Myr, as mors.star.Percentile() assumes;
            # a period is the measured one of the star today.
            pcntle = mors_cfg.rot_pcntle
            period = mors_cfg.rot_period if pcntle is None else None
            age_rot_Myr = mors_cfg.age_now * 1000 if pcntle is None else 1.0
            handler.stellar_track = mors.Star(
                Mstar=Mstar, Age=age_rot_Myr, percentile=pcntle, Prot=period
            )
        else:
            handler.stellar_track = mors.BaraffeTrack(Mstar)
        handler.star_light = _init_star_light(handler, star_modern_path)


def _phoenix_grid(handler: Proteus, teffs):
    """PHOENIX spectra for a star with the effective temperatures `teffs` [K] on its track.

    Missing spectra are downloaded, unless PROTEUS runs offline.
    """
    import mors

    mors_cfg, offline = handler.config.star.mors, handler.config.params.offline
    try:
        return mors.LoadPhoenixGrid(
            mors_cfg.phoenix_FeH,
            mors_cfg.phoenix_alpha,
            teffs,
            data_root=GetFWLData(),
            download=not offline,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f'{exc} Each star with an evolution track needs these spectra. {RELOCATE_HINT}'
        ) from exc


def _init_star_light(handler: Proteus, path: str | None) -> StarLight:
    """Prepare the light of the star from its spectrum today, and copy that to `-1.sflux`.

    Parameters
    ----------
    handler : Proteus
        Proteus object instance, with its stellar track
    path : str | None
        File with the spectrum today at 1 au; None takes it from PHOENIX

    Returns
    -------
    mors.StarLight
        Spectrum of the star at any age
    """
    import mors

    track, mors_cfg = handler.stellar_track, handler.config.star.mors
    age_now = mors_cfg.age_now * 1e3  # Gyr to Myr
    backup = os.path.join(handler.directories['output/data'], '-1.sflux')
    teffs = track.Tracks['Teff'] if mors_cfg.tracks == 'spada' else track.track['Teff']

    if path is not None:
        log.info(f'Using stellar spectrum file: {path}')
        light = mors.StarLight(
            track, _phoenix_grid(handler, teffs), age_now, *read_spectrum(path)
        )
        shutil.copyfile(path, backup)
        return light

    params = phoenix_params(handler, stellar_track=track)
    grid = _phoenix_grid(handler, np.append(teffs, params['Teff']))
    today = ()
    if (mors_cfg.phoenix_Teff, mors_cfg.phoenix_radius, mors_cfg.phoenix_log_g) != (None,) * 3:
        # Values that are not those of the track: MORS does not compare this light with the track
        wl, fl = grid.spectrum(params['Teff'], params['logg'])
        today = (wl, fl * (params['radius'] * R_sun / AU) ** 2)
    light = mors.StarLight(track, grid, age_now, *today)

    header = (
        '# PHOENIX spectrum scaled to 1 AU\n'
        '# Teff={Teff:.1f} K, log g={logg:.3f}, radius={radius:.4f} R_sun\n'
        '# WL(nm)\tFlux(erg/cm^2/s/nm) at 1 AU'
    ).format(**params)
    own = light.wl <= light.wl_black_body
    data = np.column_stack([light.wl[own], light.fl_now[own]])
    np.savetxt(backup, data, header=header, comments='', fmt='%.8e', delimiter='\t')
    return light


def get_new_spectrum(t_star: float, config: Config, star_light: StarLight | None = None):
    """
    Get new stellar spectrum at 1 AU.

    Parameters
    ----------
    t_star : float
        Stellar age [yr]
    config : Config
        Proteus configuration object
    star_light : StarLight | None
        Light of a star with an evolution track (`star.module = 'mors'`)

    Returns
    -------
    wl : np.ndarray
        Wavelength [nm]
    fl : np.ndarray
        Flux at 1 AU [erg s-1 cm-2 nm-1]
    """

    log.debug('Get new stellar spectrum (star age = %g Gyr)' % (t_star / 1e9))

    # Dummy case
    if config.star.module == 'dummy':
        from proteus.star.dummy import generate_spectrum, get_star_radius

        return generate_spectrum(config.star.dummy.Teff, get_star_radius(config))

    return star_light.spectrum(t_star / 1e6)  # MORS takes the age in Myr


def scale_spectrum_to_toa(fl_arr, sep: float):
    """
    Scale stellar fluxes from 1 AU to top of the planet's atmosphere.

    Parameters
    ----------
    fl_arr : iterable
        Stellar fluxes at 1 AU [erg s-1 cm-2 nm-1]
    sep : float
        Planet-star distance [m]

    Returns
    -------
    fl_arr : np.ndarray
        Stellar fluxes at the distance of the planet [erg s-1 cm-2 nm-1]
    """
    return np.array(fl_arr) * ((AU / sep) ** 2)


def scale_spectrum_to_stellar_surface(fl_arr, sep: float, r_star: float):
    """
    Scale stellar fluxes from the top of the planet's atmosphere to the stellar surface.

    This inverts the distance-dependent part of scale_spectrum_to_toa. The spectrum
    written to the .sflux file is the flux at the planet, reduced from the stellar
    surface by (r_star / sep) ** 2 with sep the flux-weighted distance it was written
    at, so recovering the surface value multiplies by (sep / r_star) ** 2. A consumer
    that compares against the stellar surface, such as the eclipse-depth denominator
    or the VULCAN stellar input, needs this; the climate
    and photochemistry modules that want the flux at the planet use the file as written.

    Parameters
    ----------
        fl_arr : iterable
            Stellar fluxes at the top of the planet's atmosphere.
        sep : float
            Flux-weighted planet-star distance the spectrum was scaled to [m].
        r_star : float
            Stellar radius [m].
    Returns
    ----------
        fl_arr : np.ndarray
            Stellar fluxes at the stellar surface.
    """
    return np.array(fl_arr) * ((sep / r_star) ** 2)


def write_spectrum(
    wl_arr, fl_arr, hf_row: dict, output_dir: str, wl_black_body: float | None = None
):
    """
    Write stellar spectrum to file.

    Parameters
    ----------
    wl_arr : np.ndarray
        Wavelength array [nm]
    fl_arr : np.ndarray
        Stellar fluxes at the top of the planet's atmosphere
        [erg s-1 cm-2 nm-1]
    hf_row : dict
        Helpfile row: `star_spec_time` [yr] names the file, `star_spec_age` [yr] is in its header
    output_dir : str
        Proteus output directory
    wl_black_body : float | None
        Wavelength above which the light is a black body that continues the spectrum of the
        star [nm], named in the header for `proteus.observe.common.stellar_spectrum`
    """

    log.debug('Writing stellar spectrum to file')

    # Fluxes at the top of the planet's atmosphere, not at the stellar surface;
    # a consumer that wants the stellar surface must undo the distance scaling.
    header = (
        '# WL(nm)\t Flux(ergs/cm**2/s/nm)   '
        'Stellar flux at the top of the planet atmosphere '
        '(scaled from 1 AU to the flux-weighted distance a (1 - e^2)^(1/4)), '
        't_star = %.2e yr' % hf_row['star_spec_age']
    )
    if wl_black_body is not None:
        header += f', black body above {wl_black_body:.8e} nm'

    # Write to TSV file
    np.savetxt(
        os.path.join(
            output_dir, 'data', format_subyear_time(hf_row['star_spec_time']) + '.sflux'
        ),
        np.array([wl_arr, fl_arr]).T,
        header=header,
        comments='',
        fmt='%.8e',
        delimiter='\t',
    )


def update_stellar_quantities(hf_row: dict, config: Config, stellar_track=None):
    """
    Wrapper function to update stellar quantities, such as luminosity and radius.

    Modifies hf_row in-place. This function is called during the PROTEUS simulation loop.

    Parameters
    ----------
        hf_row : dict
            Current helpfile row
        config : Config
            Proteus configuration object
        stellar_track
            Mors stellar track object, if applicable.
    """

    # Update value for star's radius and mass
    log.debug('Update stellar radius and mass')
    update_stellar_radius(hf_row, config, stellar_track)
    update_stellar_mass(hf_row, config)

    # Update value for instellation flux
    log.debug('Update stellar fluxes and temperature')
    update_instellation(hf_row, config, stellar_track)
    update_stellar_temperature(hf_row, config, stellar_track)
    log.info('    F_ins      = %.3e   W m-2' % hf_row['F_ins'])
    log.info('    F_xuv      = %.3e   W m-2' % hf_row['F_xuv'])
    log.info('    T_star     = %.3f    K' % hf_row['T_star'])

    # Inform if applying bolometric scaling
    if hf_row['bol_scale'] != 1.0:
        log.info(
            f'    Scaling factor is currently active on stellar fluxes: {hf_row["bol_scale"]}'
        )

    # Calculate new eqm temperature
    log.debug('Update equilibrium temperature')
    update_equilibrium_temperature(hf_row, config)

    # Calculate new skin temperature
    # Assuming a grey stratosphere in radiative eqm (https://doi.org/10.5194/esd-7-697-2016)
    hf_row['T_skin'] = hf_row['T_eqm'] * (0.5**0.25)


def update_stellar_mass(hf_row: dict, config: Config):
    """
    Update stellar mass in hf_row, stored in SI units.
    """
    hf_row['M_star'] = config.star.mass * M_sun


def update_stellar_radius(hf_row: dict, config: Config, stellar_track=None):
    """
    Update stellar radius in hf_row, stored in SI units.
    """

    # Dummy case
    if config.star.module == 'dummy':
        from proteus.star.dummy import get_star_radius

        R_star = get_star_radius(config)

    # Mors cases
    elif config.star.module == 'mors':
        # which track?
        match config.star.mors.tracks:
            case 'spada':
                R_star = stellar_track.Value(hf_row['age_star'] / 1e6, 'Rstar')
            case 'baraffe':
                R_star = stellar_track.BaraffeStellarRadius(hf_row['age_star'])

    # Dimensionalise and store in dictionary
    hf_row['R_star'] = R_star * R_sun


def update_stellar_temperature(hf_row: dict, config: Config, stellar_track=None):
    """
    Update stellar temperature in hf_row, stored in SI units.
    """

    # Dummy case
    if config.star.module == 'dummy':
        hf_row['T_star'] = config.star.dummy.Teff

    # Mors cases
    elif config.star.module == 'mors':
        # which track?
        match config.star.mors.tracks:
            case 'spada':
                hf_row['T_star'] = stellar_track.Value(hf_row['age_star'] / 1e6, 'Teff')
            case 'baraffe':
                hf_row['T_star'] = stellar_track.BaraffeStellarTeff(hf_row['age_star'])


def flux_weighted_distance(hf_row: dict) -> float:
    """
    Distance reproducing the orbit-averaged inverse-square stellar flux.

    Averaging 1/r^2 over one orbit gives 1 / (a^2 sqrt(1 - e^2)), so the
    distance that carries the same flux is a (1 - e^2)^(1/4). This differs
    from hf_row['separation'], which is the time-averaged separation
    a (1 + e^2 / 2) and is the right quantity for the Roche-limit checks and
    the orbit plots only.

    Parameters
    ----------
    hf_row : dict
        Dictionary of current runtime variables, carrying ``semimajorax`` [m]
        and ``eccentricity`` [1].

    Returns
    -------
    float
        Flux-weighted star-planet distance [m].
    """

    for key in ('semimajorax', 'eccentricity'):
        if key not in hf_row:
            raise ValueError(f"Flux-weighted distance requires hf_row['{key}']")

    ecc = float(hf_row['eccentricity'])
    if not 0.0 <= ecc < 1.0:
        raise ValueError(f'Eccentricity must be >= 0 and < 1, got {ecc}')

    return float(hf_row['semimajorax']) * (1.0 - ecc * ecc) ** 0.25


def update_instellation(hf_row: dict, config: Config, stellar_track=None):
    """
    Update hf_row value of bolometric stellar flux impinging upon the planet.
    """

    # Flux-weighted distance, so bolometric and XUV share one orbital average
    sep_flux = flux_weighted_distance(hf_row)

    # Dummy case
    if config.star.module == 'dummy':
        from proteus.star.dummy import calc_instellation

        S_0 = calc_instellation(config.star.dummy.Teff, hf_row['R_star'], sep_flux)
        Fxuv_SI = 0.0

    # Mors cases
    elif config.star.module == 'mors':
        # which track?
        match config.star.mors.tracks:
            case 'spada':
                age_star = hf_row['age_star'] / 1e6

                # Bolometric flux
                S_0 = (
                    stellar_track.Value(age_star, 'Lbol') * 1e-7 / (4.0 * np.pi * sep_flux**2.0)
                )

                # Interpolating the XUV flux at the age of the star
                Lxuv_cgs = stellar_track.Value(age_star, 'Lx') + stellar_track.Value(
                    age_star, 'Leuv'
                )
                Fxuv_SI = Lxuv_cgs / (4.0 * np.pi * (sep_flux * 1e2) ** 2) * ergcm2stoWm2

            case 'baraffe':
                # Bolometric flux
                S_0 = stellar_track.BaraffeSolarConstant(hf_row['age_star'], sep_flux / AU)

                # XUV flux not provided by Baraffe tracks
                Fxuv_SI = 0.0

    # Determine if bolometric scaling is enabled
    bol_scale_apply = 1.0
    if config.star.bol_scale != 1.0 and config.star.bol_scale_start is not None:
        # Determine when bolometric is currently active
        bol_scale_ini = config.star.bol_scale_start * 1e9
        bol_scale_end = bol_scale_ini + config.star.bol_scale_duration * 1e9

        # Apply it if age is within the range
        if bol_scale_ini <= hf_row['age_star'] < bol_scale_end:
            bol_scale_apply = config.star.bol_scale

    # Update hf_row dictionary
    hf_row['F_ins'] = S_0 * bol_scale_apply
    hf_row['F_xuv'] = Fxuv_SI * bol_scale_apply
    hf_row['bol_scale'] = bol_scale_apply


def update_equilibrium_temperature(hf_row: dict, config: Config):
    """
    Calculate planetary equilibrium temperature ``T_eqm`` [K].

    It balances the stellar flux that the atmosphere absorbs, ``sigma * T_eqm**4``.
    The albedo comes from the config, as the first stellar step runs before the
    atmosphere step has written ``albedo_pl`` to the row.
    """
    F_asf = absorbed_stellar_flux(hf_row['F_ins'], config.atmos_clim.albedo_pl, config.orbit)
    hf_row['T_eqm'] = (F_asf / const_sigma) ** (1.0 / 4.0)
