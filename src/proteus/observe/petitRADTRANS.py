# Function and classes used to run petitRADTRANS
from __future__ import annotations

import io
import logging
import re
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import PchipInterpolator

from proteus.observe.common import latest_sflux_path, stellar_spectrum
from proteus.outgas.sulfur_vapour import split, sulfur_vapour_on
from proteus.star.wrapper import flux_weighted_distance, scale_spectrum_to_stellar_surface
from proteus.utils.constants import (
    prt_cia_species,
    prt_gases,
    prt_ignored_gases,
    prt_rayleigh_species,
)
from proteus.utils.helper import eval_gas_mmw

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

petitRADTRANS_TLIMS = (100.0 + 0.5, 4000.0 - 0.5)


def _get_input_data_path(dirs: dict[str, str]) -> str:
    """Return the petitRADTRANS input-data directory from the startup dirs dict.

    Returns
    -------
    str
        Path to petitRADTRANS input_data directory in $FWL_DATA/prt/input_data

    Raises
    ------
    FileNotFoundError
        If the input_data directory cannot be found
    """
    if 'fwl' not in dirs:
        raise KeyError("Missing required 'fwl' key in dirs dictionary")

    candidate = Path(dirs['fwl']) / 'prt' / 'input_data'
    if candidate.is_dir():
        return str(candidate)

    raise FileNotFoundError(
        f'Could not locate petitRADTRANS input_data directory at {candidate}. '
        'Please ensure dirs["fwl"] points to a valid FWL_DATA directory.'
    )


def _get_supported_line_species(gases: list[str], input_data_path: str) -> list[str]:
    """Return gases that have line-opacity tables in the configured pRT data tree."""

    lines_root = Path(input_data_path) / 'opacities' / 'lines' / 'correlated_k'
    supported = []
    for gas in gases:
        if gas in prt_ignored_gases or gas in prt_rayleigh_species:
            continue
        if (lines_root / gas).is_dir():
            supported.append(gas)
        else:
            log.debug("Skipping gas '%s' because no line-opacity directory exists", gas)
    return supported


def _get_supported_rayleigh_species(gases: list[str], include_rayleigh: bool) -> list[str]:
    if not include_rayleigh:
        return []
    return [gas for gas in gases if gas in prt_rayleigh_species]


def _get_supported_cia_species(gases: list[str], include_cia: bool) -> list[str]:
    if not include_cia:
        return []

    available = []
    for cia_species in prt_cia_species:
        components = [c for c in cia_species.split('--') if c]
        if all(component in gases for component in components):
            available.append(cia_species)
        else:
            log.debug(
                "Skipping CIA species '%s' because not all components are present in the gas mix",
                cia_species,
            )
    return available


def _sulfur_split(
    config: Config,
    source: str,
    gases: list[str],
    vmrs: list[np.ndarray],
    prs: np.ndarray,
    tmp: np.ndarray,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """True moles per mole of the mixing ratios, and the share of S2 in the sulfur vapour.

    Both are 1 without ``outgas.sulfur_vapour``, for a gas without S2, and for the chemistry
    output, whose mixing ratios are those of the molecules. ``prs`` is in Pa, ``tmp`` in K.
    """
    if not sulfur_vapour_on(config) or source == 'offchem' or 'S2' not in gases:
        return 1.0, 1.0
    x = np.asarray(vmrs[gases.index('S2')], dtype=float) / np.sum(vmrs, axis=0)
    p_bar = np.asarray(prs, dtype=float) / 1e5
    n, p_s2 = np.array([split(*level) for level in zip(x, p_bar, tmp)]).T
    share = np.divide(p_s2 * n, p_bar * x, out=np.ones_like(x), where=x > 0.0)
    return n, share


def _vmrs_to_mass_fractions(
    gases: list[str],
    vmrs: list[np.ndarray],
    n: np.ndarray | float = 1.0,
    s2_share: np.ndarray | float = 1.0,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Convert number fractions to pRT mass fractions and mean molar masses.

    ``n`` and ``s2_share`` are those of :func:`_sulfur_split`. The mass of S3 to S8 counts in the
    mean molar mass and has no opacity, so the mass fractions then add up to less than 1.
    """

    if len(vmrs) == 0:
        return {}, np.array([])

    vmr_arr = np.array([np.array(vmr, dtype=float) for vmr in vmrs], dtype=float)

    # Normalize VMRs to sum to 1 (after clip_vmr they may not sum to 1)
    vmr_sum = np.sum(vmr_arr, axis=0)
    if np.any(vmr_sum <= 0.0):
        raise ValueError('Atmospheric composition has zero total VMR at one or more layers')
    vmr_arr = vmr_arr / vmr_sum

    molar_masses = np.array([eval_gas_mmw(gas) for gas in gases], dtype=float)  # kg mol-1
    mass_contrib = vmr_arr * molar_masses[:, None]
    total_mass = np.sum(mass_contrib, axis=0)

    if np.any(total_mass <= 0.0):
        raise ValueError(
            'Atmospheric composition has zero total mass fraction at one or more layers'
        )

    mass_fractions = {
        gas: mass_contrib[i] / total_mass
        for i, gas in enumerate(gases)
        if gas not in prt_ignored_gases
    }
    if 'S2' in mass_fractions:
        mass_fractions['S2'] = mass_fractions['S2'] * s2_share
    mean_molar_masses = total_mass / n / 1.0e-3  # pRT expects amu (g mol-1)
    return mass_fractions, mean_molar_masses


def _build_prt_composition(
    hf_row: dict,
    atm: dict,
    source: str,
    clip_vmr: float,
    include_rayleigh: bool,
    include_cia: bool,
    input_data_path: str,
) -> tuple:
    gases, vmrs = _get_mix(hf_row, atm, source, clip_vmr)
    line_species = _get_supported_line_species(gases, input_data_path)
    rayleigh_species = _get_supported_rayleigh_species(gases, include_rayleigh)
    gas_continuum_contributors = _get_supported_cia_species(gases, include_cia)
    return (
        gases,
        vmrs,
        line_species,
        rayleigh_species,
        gas_continuum_contributors,
    )


def _get_line_species_coverage(
    species: str, input_data_path: str
) -> tuple[float, float] | None:
    """Return the wavelength coverage for a line species, if discoverable.

    The coverage is parsed from petitRADTRANS opacity filenames such as
    ``14N-1H3__CoYuTe.R1000_0.3-50mu.ktable.petitRADTRANS.h5``.
    """

    species_dir = Path(input_data_path) / 'opacities' / 'lines' / 'correlated_k' / species
    if not species_dir.is_dir():
        return None

    best: tuple[float, float] | None = None
    # pRT stores many tables under isotopologue subdirectories, e.g.
    # CH4/12C-1H4/<file>.ktable.petitRADTRANS.h5, so search recursively.
    for path in species_dir.rglob('*.ktable.petitRADTRANS.h5'):
        match = re.search(
            r'_([0-9]*\.?[0-9]+)-([0-9]*\.?[0-9]+)mu\.ktable\.petitRADTRANS\.h5$', path.name
        )
        if match is None:
            continue
        start_um = float(match.group(1))
        end_um = float(match.group(2))
        if end_um <= start_um:
            continue
        candidate = (start_um, end_um)
        if (best is None) or ((candidate[1] - candidate[0]) > (best[1] - best[0])):
            best = candidate
    return best


def _prioritize_broadest_coverage_species(
    line_species: list[str], input_data_path: str
) -> list[str]:
    """Move the line species with the broadest opacity coverage to the front."""

    if not line_species:
        return line_species

    coverages = [
        (_get_line_species_coverage(species, input_data_path), species)
        for species in line_species
    ]
    valid_coverages = [
        (coverage, species) for coverage, species in coverages if coverage is not None
    ]
    if not valid_coverages:
        return line_species

    _, best_species = max(valid_coverages, key=lambda item: item[0][1] - item[0][0])
    prioritized = [best_species]
    prioritized.extend(species for species in line_species if species != best_species)
    return prioritized


def _interpolate_prt_profiles(
    prs: np.ndarray, tmp: np.ndarray, vmrs: list[np.ndarray], n_points: int = 100
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Interpolate temperature and mixing ratios onto a log-spaced pressure grid."""

    log_prs = np.log10(np.asarray(prs, dtype=float))
    pressure_grid = np.logspace(log_prs.min(), log_prs.max(), n_points)
    log_pressure_grid = np.log10(pressure_grid)

    temp_grid = PchipInterpolator(log_prs, np.asarray(tmp, dtype=float))(log_pressure_grid)
    temp_grid = np.clip(
        temp_grid,
        a_min=petitRADTRANS_TLIMS[0],
        a_max=petitRADTRANS_TLIMS[1],
    )

    vmr_grid = []
    for vmr in vmrs:
        interp = PchipInterpolator(log_prs, np.asarray(vmr, dtype=float))(log_pressure_grid)
        vmr_grid.append(np.clip(interp, a_min=0.0, a_max=None))

    return pressure_grid, temp_grid, vmr_grid


def _init_radtrans(radtrans_cls, config: Config, **kwargs):
    """Construct a Radtrans object, optionally silencing its console output."""

    if config.observe.petitRADTRANS.silent:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return radtrans_cls(**kwargs)
    return radtrans_cls(**kwargs)


def _get_atm_profile(outdir: str, hf_row: dict) -> dict:
    """
    Reads the atmosphere data from the NetCDF file produced by the 'atmos_clim' module.
    """
    from proteus.atmos_clim.common import read_atmosphere_data

    atm_arr = read_atmosphere_data(
        outdir, [hf_row['Time']], extra_keys=['tmpl', 'pl', 'rl', 'x_gas']
    )

    if not atm_arr or atm_arr[-1] is None:
        log.warning(f"Could not read atmosphere data from '{outdir}'")
        return None
    return atm_arr[-1]


def _get_reference_prt_values(atm: dict, config: Config) -> tuple[float, float, float]:
    """Return the reference pressure [bar], radius [cm], and gravity [cgs] from the profile.

    Uses the reference pressure from the config to find the closest matching layer.
    """
    prs = np.asarray(atm['p'], dtype=float)  # Pa
    config_ref_pressure_pa = config.observe.reference_pressure * 1e5  # Convert bar to Pa

    # Find the index with closest pressure to config reference
    ref_idx = np.argmin(np.abs(prs - config_ref_pressure_pa))

    reference_pressure = float(prs[ref_idx] / 1e5)
    reference_radius = float(np.asarray(atm['r'], dtype=float)[ref_idx] * 100.0)
    reference_gravity = float(np.asarray(atm['g'], dtype=float)[ref_idx] * 100.0)
    return reference_pressure, reference_radius, reference_gravity


def _get_atm_offchem(outdir: str, hf_row: dict, chem_module: str) -> dict:
    """
    Reads the atmosphere data from the csv file produced by the 'atmos_chem' module.

    The file is the chemistry result at hf_row['Time'] [yr], so that the
    composition and the planet come from the same time.
    """

    # Read file
    from proteus.atmos_chem.common import chem_csv_name, read_result

    df = None
    if chem_module is not None:
        fname = chem_csv_name(chem_module, float(hf_row['Time']))
        df = read_result(outdir, chem_module, filename=fname)

    # Check file exists
    if df is None:
        log.warning(
            'No chemistry result at t=%.3e yr in %s; it needs atmos_chem.times '
            'to include this time' % (float(hf_row['Time']), outdir)
        )
        return None

    df.rename(columns={'tmp': 'tmpl', 'p': 'pl', 'z': 'rl'}, inplace=True)
    df['rl'] = df['rl'] + hf_row['R_int']  # convert height to radius
    return df


def _get_mix(hf_row: dict, atm: dict, source: str, clip_vmr: float) -> tuple:
    """
    Get the gas abundance profiles and names of included gases.

    Parameters
    ---------
    hf_row : dict
        The row of the helpfile for the current time-step.
    atm : dict
        The atmosphere data as a dictionary.
    source : str
        Method for setting the mixing ratios: "outgas", "profile", or "offchem".
    clip_vmr : float
        Minimum VMR for a species to be included in the radiative transfer.
    """

    # Output arrays
    vmr_incl = []  # list of gas VMR arrays
    gas_incl = []  # list of gas names

    nlev_l = len(atm['pl'])

    # For all potentially supported gases...
    for gas in prt_gases:
        key = gas + '_vmr'
        vmr = np.zeros(nlev_l)  # default to zero abundance

        # Read VMR from the source requested
        if source == 'outgas':
            # from helpfile -> constant VMR with height
            if key in hf_row:
                vmr = np.ones(nlev_l) * float(hf_row[key])

        elif source == 'profile':
            # from NetCDF file
            if key in atm.keys():
                vmr = np.array(atm[key])
                vmr = np.append(vmr[0], vmr)

        elif source == 'offchem':
            # from atmos_chem output file
            if gas in atm.keys():
                vmr = np.array(atm[gas])

        # neglect trace gases
        if np.amax(vmr) >= clip_vmr:
            vmr_incl.append(vmr)
            gas_incl.append(gas)

    return gas_incl, vmr_incl


def _get_ptr(
    atm: dict, vmrs: list[np.ndarray] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray] | None]:
    """
    Returns the pressure, temperature and radius from the atmosphere data."""
    prs = np.array(atm['pl'])  # Pa
    tmp = np.array(atm['tmpl'])  # K
    rad = np.array(atm['rl'])  # m
    vmrs_sorted = vmrs
    if prs.size > 1 and prs[1] < prs[0]:
        order = slice(None, None, -1)
        prs = prs[::-1]
        tmp = np.clip(tmp[order], a_min=petitRADTRANS_TLIMS[0], a_max=petitRADTRANS_TLIMS[1])
        rad = rad[::-1]
        if vmrs is not None:
            vmrs_sorted = [np.array(vmr, dtype=float)[order] for vmr in vmrs]
    return prs, tmp, rad, vmrs_sorted


def _load_stellar_toa_flux(
    outdir: str,
    hf_row: dict,
    target_wavelength_nm: np.ndarray,
    extension: str | None = None,
    cache: dict | None = None,
) -> np.ndarray:
    """Stellar flux of the latest ``data/<Number>.sflux`` file at `target_wavelength_nm` [nm].

    Returns erg cm-2 s-1 cm-1. The spectrum is scaled to the top of the planet atmosphere,
    so it carries the reduction by the orbital distance; a consumer that needs the flux at
    the stellar surface, such as the eclipse-depth denominator, must undo that reduction.
    Past the end of the file the spectrum continues with the `extension` file
    (`observe.stellar_spectrum`) or a Planck curve at `T_star`, as in
    `proteus.observe.common.stellar_spectrum`. A `cache` dict keeps the joined spectrum
    between calls, so the leave-one-out columns read it, and warn about it, once.
    """
    wl_max = float(np.max(target_wavelength_nm))
    if cache is None or 'wl' not in cache or cache['wl'][-1] < wl_max:
        wl, flux = stellar_spectrum(
            outdir, extension, hf_row.get('T_star'), wl_max, 'The eclipse spectrum'
        )
        if cache is None:
            cache = {}
        cache['wl'], cache['flux'] = wl, flux
    stellar_flux = np.interp(target_wavelength_nm, cache['wl'], cache['flux'])
    return stellar_flux * 1.0e7  # erg cm-2 s-1 nm-1 -> erg cm-2 s-1 cm-1


def _instellation_ratio(outdir: str, hf_row: dict) -> float:
    """Instellation now over that when the latest ``.sflux`` file was written [1].

    The star module writes a spectrum only every ``params.dt.starspec`` years, while the
    instellation ``F_ins`` [W m-2] follows the stellar luminosity and the orbit at every
    step. Scaling the file by this ratio brings it to the star and orbit of `hf_row`. The
    spectrum's time is `star_spec_time` [yr], or the file name, which is that time cut to
    whole years, when the row has none; its instellation is that of the last helpfile row
    at or before that time, or of the first row for the ``-1.sflux`` backup.

    ``F_ins`` carries ``star.bol_scale`` and the ``.sflux`` file does not, so only the
    ``bol_scale`` of the file's row is divided out: the ratio is
    ``F_ins(now) / (F_ins(then) / bol_scale(then))``. The star then has the brightness that
    heats the planet now, as in the bolometric ``eclipse_depth``, whenever the file was
    written. When ``F_ins`` or ``bol_scale`` is 0 in either row the ratio is undefined: it
    returns 1 and warns.
    """
    if hf_row.get('star_spec_dist', 0.0) > 0:
        t_file = float(hf_row['star_spec_time'])
    else:
        t_file = float(latest_sflux_path(outdir).stem)
    from proteus.utils.coupler import read_helpfile_table

    hf_all = read_helpfile_table(Path(outdir) / 'runtime_helpfile.csv', min_rows=1)
    earlier = hf_all[hf_all['Time'] <= t_file + 1.0e-9 * abs(t_file)]
    row_then = earlier.iloc[-1] if len(earlier) else hf_all.iloc[0]
    f_then, f_now = float(row_then['F_ins']), float(hf_row['F_ins'])
    bol_then = float(row_then['bol_scale']) if 'bol_scale' in row_then else 1.0
    bol_now = float(hf_row.get('bol_scale', 1.0))
    if not (f_then > 0 and f_now > 0 and bol_then > 0 and bol_now > 0):
        log.warning(
            'Stellar spectrum not rescaled to the current instellation: F_ins is '
            f'{f_then} W m-2 (bol_scale {bol_then}) at its time {t_file:g} yr and '
            f'{f_now} W m-2 (bol_scale {bol_now}) now'
        )
        return 1.0
    return f_now / (f_then / bol_then)


def transit_depth(hf_row: dict, config: Config, source: str, dirs: dict[str, str]):
    """
    Computes the transit depth spectrum using petitRADTRANS.

    Parameters
    ----------
    hf_row : dict
        The row of the helpfile for the current time-step.
    config : Config
        PROTEUS config object.
    source : str
        Method for setting the mixing ratios: "outgas", "profile", or "offchem".
    """
    from petitRADTRANS.radtrans import Radtrans

    from proteus.observe.common import get_transit_fpath

    outdir = dirs['output']

    # All planet quantities in SI
    Rs = hf_row['R_star']  # Radius of star [m]
    Rs_cm = Rs * 100.0

    # Get profile from the required source
    if source == 'offchem':
        atm = _get_atm_offchem(outdir, hf_row, config.atmos_chem.module)
    elif source in ('outgas', 'profile'):
        atm = _get_atm_profile(outdir, hf_row)

    atm_reference = _get_atm_profile(outdir, hf_row)

    include_rayleigh = config.observe.petitRADTRANS.include_rayleigh
    include_cia = config.observe.petitRADTRANS.include_cia
    include_vmr_clipping = config.observe.clip_vmr
    input_data_path = _get_input_data_path(dirs)

    # Parse
    if (atm is None) or (atm_reference is None):
        log.warning(f"Could not read atmosphere data for source '{source}'")
        return None

    reference_pressure, reference_radius, reference_gravity = _get_reference_prt_values(
        atm_reference, config
    )

    # Get composition from requested source
    (
        gases,
        vmrs,
        line_species,
        rayleigh_species,
        gas_continuum_contributors,
    ) = _build_prt_composition(
        hf_row,
        atm,
        source,
        include_vmr_clipping,
        include_rayleigh,
        include_cia,
        input_data_path,
    )
    line_species = _prioritize_broadest_coverage_species(line_species, input_data_path)
    log.debug('Using line species: %s', ', '.join(line_species) if line_species else 'None')

    prs, tmp, _, vmrs = _get_ptr(atm, vmrs)
    prs, tmp, vmrs = _interpolate_prt_profiles(prs, tmp, vmrs, n_points=100)
    n, s2_share = _sulfur_split(config, source, gases, vmrs, prs, tmp)

    def _compute_transit_column(
        gases_local: list[str],
        vmrs_local: list[np.ndarray],
        line_species_local: list[str],
        rayleigh_local: list[str],
        cia_local: list[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        mass_fractions_local, mean_molar_masses_local = _vmrs_to_mass_fractions(
            gases_local, vmrs_local, n, s2_share
        )
        radtrans = _init_radtrans(
            Radtrans,
            config,
            pressures=np.array(prs, dtype=float) / 1e5,
            line_species=_prioritize_broadest_coverage_species(
                line_species_local, input_data_path
            ),
            gas_continuum_contributors=cia_local,
            rayleigh_species=rayleigh_local,
            line_opacity_mode=config.observe.petitRADTRANS.line_opacity_mode,
            path_input_data=input_data_path,
        )
        wl_cm_local, transit_radii_local, _ = radtrans.calculate_transit_radii(
            temperatures=np.array(tmp, dtype=float),
            mass_fractions=mass_fractions_local,
            mean_molar_masses=mean_molar_masses_local,
            reference_gravity=reference_gravity,
            reference_pressure=reference_pressure,
            planet_radius=reference_radius,
            frequencies_to_wavelengths=True,
        )
        wl_local = np.array(wl_cm_local, dtype=float) * 1e4
        de_local = (np.array(transit_radii_local, dtype=float) / Rs_cm) ** 2 * 1e6
        return wl_local, de_local

    log.debug('Compute transit depth spectra')
    wl, base_depth = _compute_transit_column(
        gases,
        vmrs,
        line_species,
        rayleigh_species,
        gas_continuum_contributors,
    )

    columns: list[np.ndarray] = [wl, base_depth]
    headers: list[str] = ['Wavelength/um', 'None/ppm']
    remove_one_gas = getattr(config.observe, 'remove_one_gas', True)

    if remove_one_gas:
        for idx, gas_removed in enumerate(gases):
            gases_opacity = [g for j, g in enumerate(gases) if j != idx]
            if len(gases_opacity) == 0:
                continue

            # Keep bulk composition fixed and only remove the selected gas from opacity terms.
            line_removed = _get_supported_line_species(gases_opacity, input_data_path)
            rayleigh_removed = _get_supported_rayleigh_species(gases_opacity, include_rayleigh)
            cia_removed = _get_supported_cia_species(gases_opacity, include_cia)

            wl_removed, depth_removed = _compute_transit_column(
                gases,
                vmrs,
                line_removed,
                rayleigh_removed,
                cia_removed,
            )

            if wl_removed.shape != wl.shape or not np.allclose(wl_removed, wl):
                depth_removed = np.interp(wl, wl_removed, depth_removed)

            columns.append(depth_removed)
            headers.append(f'{gas_removed}_removed/ppm')

    X = np.column_stack(columns)
    header = '\t'.join(name.ljust(14, ' ') for name in headers)

    # write file
    log.debug('Writing transit depth spectrum')
    np.savetxt(
        get_transit_fpath(outdir, source, 'synthesis'),
        X,
        delimiter='\t',
        fmt='%.8e',
        header=header,
        comments='',
    )

    return np.column_stack([wl, base_depth])


def eclipse_depth(hf_row: dict, config: Config, source: str, dirs: dict[str, str]):
    """
    Computes the eclipse depth spectrum using petitRADTRANS.

    Parameters
    ----------
    hf_row : dict
        The row of the helpfile for the current time-step.
    config : Config
        PROTEUS config object.
    source : str
        Method for setting the mixing ratios: "outgas", "profile", or "offchem".
    """
    from petitRADTRANS.radtrans import Radtrans

    from proteus.observe.common import get_eclipse_fpath

    outdir = dirs['output']

    # All planet quantities in SI
    Rs = hf_row['R_star']  # Radius of star [m]
    Ts = hf_row['T_star']  # Stellar temperature
    sep = flux_weighted_distance(hf_row)  # distance the stored spectrum was scaled to
    Rs_cm = Rs * 100.0
    sep_cm = sep * 100.0

    include_rayleigh = config.observe.petitRADTRANS.include_rayleigh
    include_cia = config.observe.petitRADTRANS.include_cia
    include_vmr_clipping = config.observe.clip_vmr
    input_data_path = _get_input_data_path(dirs)

    # Get profile from the required source
    if source == 'offchem':
        atm = _get_atm_offchem(outdir, hf_row, config.atmos_chem.module)
    elif source in ('outgas', 'profile'):
        atm = _get_atm_profile(outdir, hf_row)

    atm_reference = _get_atm_profile(outdir, hf_row)

    # Parse
    if (atm is None) or (atm_reference is None):
        log.warning(f"Could not read atmosphere data for source '{source}'")
        return None

    reference_pressure, reference_radius, reference_gravity = _get_reference_prt_values(
        atm_reference, config
    )

    # Get composition from requested source
    (
        gases,
        vmrs,
        line_species,
        rayleigh_species,
        gas_continuum_contributors,
    ) = _build_prt_composition(
        hf_row,
        atm,
        source,
        include_vmr_clipping,
        include_rayleigh,
        include_cia,
        input_data_path,
    )
    line_species = _prioritize_broadest_coverage_species(line_species, input_data_path)

    prs, tmp, _, vmrs = _get_ptr(atm, vmrs)
    prs, tmp, vmrs = _interpolate_prt_profiles(prs, tmp, vmrs, n_points=100)
    n, s2_share = _sulfur_split(config, source, gases, vmrs, prs, tmp)

    star_cache: dict = {}
    lum_ratio = _instellation_ratio(outdir, hf_row)
    if abs(lum_ratio - 1.0) > 1.0e-3:
        log.info(f'Stellar spectrum rescaled by {lum_ratio:.4f} to the current instellation')

    def _compute_eclipse_column(
        gases_local: list[str],
        vmrs_local: list[np.ndarray],
        line_species_local: list[str],
        rayleigh_local: list[str],
        cia_local: list[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        mass_fractions_local, mean_molar_masses_local = _vmrs_to_mass_fractions(
            gases_local, vmrs_local, n, s2_share
        )
        radtrans = _init_radtrans(
            Radtrans,
            config,
            pressures=np.array(prs, dtype=float) / 1e5,
            line_species=_prioritize_broadest_coverage_species(
                line_species_local, input_data_path
            ),
            gas_continuum_contributors=cia_local,
            rayleigh_species=rayleigh_local,
            line_opacity_mode=config.observe.petitRADTRANS.line_opacity_mode,
            path_input_data=input_data_path,
        )
        wl_cm_local, planet_flux_local, _ = radtrans.calculate_flux(
            temperatures=np.array(tmp, dtype=float),
            mass_fractions=mass_fractions_local,
            mean_molar_masses=mean_molar_masses_local,
            reference_gravity=reference_gravity,
            planet_radius=reference_radius,
            star_effective_temperature=Ts,
            star_radius=Rs_cm,
            orbit_semi_major_axis=sep_cm,
            frequencies_to_wavelengths=True,
        )
        wl_local = np.array(wl_cm_local, dtype=float) * 1e4
        stellar_wavelength_nm = np.array(wl_cm_local, dtype=float) * 1.0e7
        stellar_toa_flux = _load_stellar_toa_flux(
            outdir,
            hf_row,
            stellar_wavelength_nm,
            extension=config.observe.stellar_spectrum,
            cache=star_cache,
        )
        # Bring the stored spectrum to the current star and orbit, then undo the distance.
        stellar_surface_flux = scale_spectrum_to_stellar_surface(
            stellar_toa_flux * lum_ratio, sep, Rs
        )
        depth_local = (
            np.array(planet_flux_local, dtype=float)
            / stellar_surface_flux
            * (reference_radius / Rs_cm) ** 2
            * 1e6
        )
        return wl_local, depth_local

    log.debug('Compute eclipse depth spectrum')
    wl, base_depth = _compute_eclipse_column(
        gases,
        vmrs,
        line_species,
        rayleigh_species,
        gas_continuum_contributors,
    )

    columns: list[np.ndarray] = [wl, base_depth]
    headers: list[str] = ['Wavelength/um', 'None/ppm']
    remove_one_gas = getattr(config.observe, 'remove_one_gas', True)

    if remove_one_gas:
        for idx, gas_removed in enumerate(gases):
            gases_opacity = [g for j, g in enumerate(gases) if j != idx]
            if len(gases_opacity) == 0:
                continue

            # Keep bulk composition fixed and only remove the selected gas from opacity terms.
            line_removed = _get_supported_line_species(gases_opacity, input_data_path)
            rayleigh_removed = _get_supported_rayleigh_species(gases_opacity, include_rayleigh)
            cia_removed = _get_supported_cia_species(gases_opacity, include_cia)

            wl_removed, depth_removed = _compute_eclipse_column(
                gases,
                vmrs,
                line_removed,
                rayleigh_removed,
                cia_removed,
            )

            if wl_removed.shape != wl.shape or not np.allclose(wl_removed, wl):
                depth_removed = np.interp(wl, wl_removed, depth_removed)

            columns.append(depth_removed)
            headers.append(f'{gas_removed}_removed/ppm')

    X = np.column_stack(columns)
    header = '\t'.join(name.ljust(14, ' ') for name in headers)

    # write file
    np.savetxt(
        get_eclipse_fpath(outdir, source, 'synthesis'),
        X,
        delimiter='\t',
        fmt='%.8e',
        header=header,
        comments='',
    )

    return np.column_stack([wl, base_depth])
