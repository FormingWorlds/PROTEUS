# Functions used to handle atmosphere temperature structure (running AGNI, etc.)
from __future__ import annotations

import glob
import logging
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from juliacall import Main as jl
from juliacall import convert
from netCDF4 import Dataset
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from proteus.atmos_clim.common import (
    clip_radius_to_hill,
    get_oarr_from_parr,
    lid_boundary,
    require_spfile_path,
)
from proteus.atmos_clim.flux_slope import solved_flux_slope
from proteus.atmos_clim.gas_shell import agni_mass_factor
from proteus.atmos_clim.rayleigh import add_missing_gases, fill_dark_bands, spectrum_temperature
from proteus.atmos_clim.spectral_cache import cache_key, seed_from_cache, store_in_cache
from proteus.atmos_clim.surface_skin import (
    agni_sol_type,
)
from proteus.data import (
    REFRACTIVE,
    SCATTERING,
    SURFACE_ALBEDOS_HAMMOND_2024,
    dataset_dir,
    missing_files,
)
from proteus.outgas.mass_factor import flat_layer_reason
from proteus.utils.constants import const_sigma, gas_list, noble_gases
from proteus.utils.helper import (
    UpdateStatusfile,
    atomic_target,
    format_subyear_time,
    list_snapshot_times,
    mol_to_ele,
    multiple,
    safe_rm,
    snapshot_path_for_time,
)
from proteus.utils.julia_common import make_log_syncer

if TYPE_CHECKING:
    from collections.abc import Iterable

    from proteus.atmos_clim.common import Atmos_t
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# Constant
AGNI_LOGFILE_NAME = 'agni_recent.log'

# Length in bytes of the file name variables of the SOCRATES tools (prep_spec.f90, open_file_in.f)
SOCRATES_MAX_PATH = 132

# Gases kept out of the condensate set. The noble gases are chemically inert
# and are tracked as conserved reservoirs, so they never rain out.
ALWAYS_DRY = ('CO', 'N2', 'H2', *noble_gases)

# Fields PROTEUS expects to find on the Julia Atmos_t struct after
# `atmosphere.allocate_b` succeeds. The list mirrors what `agni.py` and
# `atmos_clim/common.py` actually read at runtime. A missing entry here
# raises a RuntimeError at IC rather than surfacing as a silent
# AttributeError once the main coupling loop is running.
_REQUIRED_ATMOS_FIELDS = (
    # Pressure-temperature state
    'tmp',
    'tmpl',
    'p',
    'pl',
    # Mass density of the cells, read for the gas mass of the shell
    'layer_ρ',
    'p_boa',
    'p_oboa',
    'p_toa',
    'tmp_surf',
    'tmp_magma',
    # Cell-centre gravity, read at the XUV level
    'g',
    # Hill radius, used by the hydrostatic integration to mark unbound layers
    'hill_radius',
    # Solver flags
    'is_converged',
    'transparent',
    # Radiative fluxes
    'flux_d_sw',
    'flux_u_lw',
    'flux_u_sw',
    'flux_tot',
    # Per-band optical depth [nlev_l x nbands], longwave all-sky
    'tau_band',
    # Spectral data of SOCRATES, with the Rayleigh coefficients
    'spectrum',
    # Diagnostics computed by AGNI's prescribed-T solver path and
    # available on the struct after the radiative calc. Energy-solver
    # path leaves the arrays at their zero-initialised state.
    'diagnostic_Ra',
    'timescale_conv',
    'timescale_rad',
    # Gas composition
    'gas_names',
    'gas_soc_names',
    'gas_vmr',
    'gas_ovmr',
    # Ocean diagnostics
    'ocean_areacov',
    'ocean_maxdepth',
    'ocean_tot',
    # Stellar / transit
    'instellation',
    'toa_heating',
    'transspec_p',
    'transspec_r',
    'transspec_tmp',
    # Chemistry workspace
    'fastchem_work',
    # Gas data: folder of the files and the loaded structs
    'THERMO_DIR',
    'gas_dat',
)


# Range of the dense gas law. Below 700 K it takes its values at 700 K, which matters deeper than
# 100 bar. No data test it above 100,000 bar.
DENSE_COLD_TMP, DENSE_COLD_P, DENSE_DEEP_P = 700.0, 1e7, 1e10  # [K], [Pa], [Pa]
_DENSE_WARNED: set[tuple[str, str]] = set()  # output folder and name of each warning given


def _check_dense_gas(atmos, config: Config, dirs: dict) -> None:
    """Check a solved column for states outside the range of the dense gas law.

    The solver of AGNI rejects a trial with an unusable state and goes on, so only the solved
    column can stop the run.

    Parameters
    ----------
    atmos : AGNI.atmosphere.Atmos_t
        Solved atmosphere
    config : Config
        Model configuration
    dirs : dict
        Paths of the run

    Raises
    ------
    RuntimeError
        A layer has no density or no refractive index. The text names the gas, T and p.
    """
    agni = config.atmos_clim.agni
    if not (agni.dense_scattering or agni.refraction):
        return
    if fault := str(atmos.dense_fault):
        UpdateStatusfile(dirs, 22)
        raise RuntimeError(f'AGNI has no dense gas values for the solved column. {fault}')

    tmp, p = np.asarray(atmos.tmp), np.asarray(atmos.p)
    cold = (tmp < DENSE_COLD_TMP) & (p > DENSE_COLD_P)
    for name, where, reason in (
        ('cold', cold, f'has the dense gas values of {DENSE_COLD_TMP:.0f} K'),
        ('deep', p > DENSE_DEEP_P, 'is deeper than any data that test the dense gas law'),
    ):
        key = (str(dirs['output']), name)
        if key in _DENSE_WARNED or not where.any():
            continue
        _DENSE_WARNED.add(key)
        i = int(np.argmax(np.where(where, p, 0.0)))
        gas = max(atmos.gas_names, key=lambda g: atmos.gas_vmr[g][i])
        log.warning(
            'Gas at %.0f K and %.0f bar (mostly %s) %s', tmp[i], p[i] / 1e5, gas, reason
        )


def _check_agni_schema(atmos, dirs) -> None:
    """Verify the live Atmos_t contains every field that PROTEUS expects.

    Runs after a successful `atmosphere.allocate_b`; both `setup_b` and
    `allocate_b` must have allocated their backing arrays before this
    is called, because several fields (e.g. ``tau_band``,
    ``flux_*``) only exist after the SOCRATES init block runs.
    """

    # Find missing fields
    missing = [name for name in _REQUIRED_ATMOS_FIELDS if not hasattr(atmos, name)]
    if not missing:
        return

    # Report the AGNI version if available, otherwise 'unknown'
    try:
        version = str(jl.AGNI.consts.AGNI_VERSION)
    except Exception:
        version = 'unknown'

    # Raise an error
    UpdateStatusfile(dirs, 22)
    raise RuntimeError(
        f'AGNI {version} Atmos_t is missing PROTEUS-required field(s): '
        f'{", ".join(missing)}. The AGNI pin in pyproject.toml may have '
        'moved past a PROTEUS-known schema; update _REQUIRED_ATMOS_FIELDS '
        'and the matching reads in atmos_clim/agni.py.'
    )


def _log_gas_data(atmos) -> None:
    """Log where AGNI read its gas data, how old the files are, and up to where S2 condenses.

    The critical temperature of S2 [K] is the one that AGNI holds, because AGNI extends the
    saturation curve of the S2 file when it loads it.

    Parameters
    ----------
        atmos : AGNI.atmosphere.Atmos_t
            AGNI atmosphere struct, allocated
    """
    paths = [os.path.join(str(atmos.THERMO_DIR), f'{gas}.nc') for gas in atmos.gas_names]
    created = set()  # YYYYMMDD
    for path in filter(os.path.isfile, paths):
        with Dataset(path) as ds:
            created.add(int(ds['created'][...]))
    s2 = 'S2 not loaded'
    if 'S2' in atmos.gas_dat:
        s2 = f'critical temperature of S2: {float(atmos.gas_dat["S2"].T_crit):.2f} K'
    log.info(
        'AGNI gas data: %s, created: %s, %s',
        atmos.THERMO_DIR,
        ', '.join(map(str, sorted(created))) or 'no files',
        s2,
    )


def _summarise_tau_band(atmos) -> tuple[float, float]:
    """Reduce the per-band optical-depth array to TOA and surface scalars.

    Optical depths are zero if transparent mode is enabled. Return zero on
    shape or read errors so the helpfile column is still well-formed.

    Optical depths extracted at reference wavelength.

    Returns
    -------
    tuple of (tau_atm_TOA, tau_atm_surface)
    """

    # Handle transparent case
    if bool(getattr(atmos, 'transparent', False)):
        return 0.0, 0.0

    # Extract arrays
    try:
        tau_arr = np.asarray(atmos.tau_band)
    except Exception:
        return 0.0, 0.0
    if tau_arr.size == 0:
        return 0.0, 0.0
    if hasattr(atmos, 'nlev_l'):
        nlev_l = int(atmos.nlev_l)
    elif hasattr(atmos, 'nlev_c'):
        nlev_l = int(atmos.nlev_c) + 1
    else:
        nlev_l = tau_arr.shape[0]
    nbands = int(atmos.nbands) if hasattr(atmos, 'nbands') else tau_arr.shape[-1]

    # Find the optical depth at the given wavelength index
    # This could be calculated using a particular wavelength, in the future
    wl_idx = tau_arr.shape[-1] // 2
    wl_idx = max(0, min(wl_idx, nbands - 1))

    # Accept a cell-centre-sized level axis (nlev_l - 1) too: the TOA and
    # surface values sit at indices 0 and -1 on either grid, so the
    # reduction is identical and the helper tolerates both conventions.
    level_sizes = {nlev_l, nlev_l - 1}
    if tau_arr.ndim == 2 and tau_arr.shape[0] in level_sizes and tau_arr.shape[1] == nbands:
        toa = float(tau_arr[0, wl_idx])
        surf = float(tau_arr[-1, wl_idx])
    elif tau_arr.ndim == 2 and tau_arr.shape[0] == nbands and tau_arr.shape[1] in level_sizes:
        toa = float(tau_arr[wl_idx, 0])
        surf = float(tau_arr[wl_idx, -1])
    else:
        log.warning(
            'tau_band has unexpected shape %s for nlev_l=%d, nbands=%d',
            tau_arr.shape,
            nlev_l,
            nbands,
        )
        toa = 0.0
        surf = 0.0

    # Ensure finite
    toa = toa if np.isfinite(toa) else 0.0
    surf = surf if np.isfinite(surf) else 0.0

    # Warn if small
    if surf < 1e-9:
        log.warning('Surface optical depth is small: %.2e', surf)

    return toa, surf


def _summarise_diagnostics(atmos) -> tuple[float, float]:
    """Reduce the convection / radiation diagnostic arrays to scalars.

    Ra_max is the maximum value of Rayleigh number across the column.
    t_conv_over_t_rad is the maximum of the convective/radiative timescales.

    Returns
    -------
    tuple of (Ra_max, t_conv_over_t_rad)
    """

    # Handle transparent case
    if bool(getattr(atmos, 'transparent', False)):
        return 0.0, 0.0

    # Get arrays from AGNI
    ra_arr = np.asarray(atmos.diagnostic_Ra, dtype=float)
    t_conv_arr = np.asarray(atmos.timescale_conv, dtype=float)
    t_rad_arr = np.asarray(atmos.timescale_rad, dtype=float)

    # Replace NaN values with zero
    ra_arr = np.nan_to_num(ra_arr, nan=0.0)
    t_conv_arr = np.nan_to_num(t_conv_arr, nan=0.0)
    t_rad_arr = np.nan_to_num(t_rad_arr, nan=0.0)

    # Get maximum Rayleigh number
    Ra_max = float(np.amax(ra_arr))

    # Get maximum t_conv_t_rad
    mask_c = ra_arr > 1e-9
    if np.any(mask_c):
        ratio = np.amax(t_conv_arr[mask_c] / np.maximum(t_rad_arr[mask_c], 1e-300))
    else:
        ratio = 0.0

    return Ra_max, ratio


# Bound to AGNI's own recent-run logfile name -- see make_log_syncer's
# docstring; obliqua.py binds the same factory to its own Obliqua_LOGFILE_NAME.
# Callers can scan the returned lines for failure-mode markers (see
# `_extract_agni_failure_reason`).
sync_log_files = make_log_syncer(AGNI_LOGFILE_NAME)


# AGNI failure-mode markers emitted by AGNI/src/solver.jl lines 967-993.
# Each `failure (X)` substring corresponds to a CODE_* constant in solver.jl.
# When `_solve_energy` detects a non-convergence, we scan the just-synced AGNI
# log lines for the most recent matching marker so the deadlock detector and
# user can distinguish NaN-flux from singular-jacobian from line-search etc.
_AGNI_FAILURE_MARKERS = (
    ('failure (NaN values)', 'nan_flux'),
    ('failure (singular jacobian)', 'singular_jacobian'),
    ('failure (maximum iterations)', 'max_iterations'),
    ('failure (maximum time)', 'max_time'),
    ('failure (configuration)', 'configuration'),
    ('failure (objective function)', 'objective_function'),
    ('failure (no values for dense gas)', 'dense_gas'),
    ('failure (other; last step not ok)', 'last_step_failed'),
    ('failure (hydrostatic integration)', 'hydrostatic_integration'),
    ('failure (other)', 'unknown'),
)


def _extract_agni_failure_reason(loglines: list[str]) -> str:
    """Scan AGNI log lines for the most-recent failure-mode marker.

    Parameters
    ----------
        loglines : list[str]
            Lines just emitted by AGNI's solver, as returned by `sync_log_files`.

    Returns
    -------
        str
            Short tag identifying the failure mode (e.g. 'nan_flux',
            'singular_jacobian'), or 'unparsed' if no marker matched.
    """
    # Iterate from the end so the LAST attempt's failure wins when multiple
    # AGNI attempts have run within one PROTEUS iteration.
    for line in reversed(loglines):
        for marker, tag in _AGNI_FAILURE_MARKERS:
            if marker in line:
                return tag
    return 'unparsed'


def _validate_agni_state(atmos) -> tuple[bool, str]:
    """Validate that an AGNI atmosphere struct holds physically sane values.

    Even when `solve_energy_b` returns success, the post-processing path can
    leave non-finite or unphysical state on the struct (CHILI sweep R12, R17
    sometimes returned T_surf=NaN with success=True). This guard catches that
    before the values poison hf_row and propagate downstream.

    Parameters
    ----------
        atmos : AGNI.atmosphere.Atmos_t
            Atmosphere struct returned by AGNI's solver.

    Returns
    -------
        ok : bool
            True if all checked fields are finite and physically valid.
        reason : str
            Empty string if ok, otherwise a short description of the failure.
    """
    # AGNI marks `is_converged=True` only on CODE_SUC (solver.jl:962-964).
    # If solve_energy_b returned True but is_converged is False we have a
    # contradictory state and must reject it.
    try:
        is_converged = bool(atmos.is_converged)
    except (AttributeError, Exception):  # noqa: BLE001
        is_converged = True  # missing flag = trust the boolean return
    if not is_converged:
        return False, 'atmos.is_converged is False despite solver success'

    # Surface temperature must be finite and positive.
    try:
        t_surf = float(atmos.tmp_surf)
    except (AttributeError, ValueError, Exception):  # noqa: BLE001
        return False, 'atmos.tmp_surf could not be read'
    if not np.isfinite(t_surf) or t_surf <= 0.0:
        return False, f'atmos.tmp_surf = {t_surf} (non-finite or <= 0)'

    # Total flux profile must be entirely finite.
    try:
        tot_flux = np.array(atmos.flux_tot, dtype=float)
    except (AttributeError, ValueError, Exception):  # noqa: BLE001
        return False, 'atmos.flux_tot could not be read'
    if tot_flux.size == 0:
        return False, 'atmos.flux_tot is empty'
    if not np.all(np.isfinite(tot_flux)):
        n_bad = int(np.sum(~np.isfinite(tot_flux)))
        return False, f'atmos.flux_tot has {n_bad} non-finite element(s)'

    return True, ''


def activate_julia(dirs: dict, verbosity: int):
    log.info('Activating Julia environment')
    jl.seval('using Pkg')
    jl.Pkg.activate(dirs['agni'])

    # Plotting configuration
    jl.seval('ENV["GKSwstype"] = "100"')
    jl.seval('using Plots')
    jl.seval('default(label=nothing, dpi=250)')

    # Import AGNI
    jl.seval('import AGNI')

    # Setup logging from AGNI
    #    This handle will be kept open throughout the PROTEUS simulation, so the file
    #    should not be deleted at runtime. However, it will be emptied when appropriate.
    logpath = os.path.join(dirs['output'], AGNI_LOGFILE_NAME)
    jl.AGNI.setup_logging(logpath, verbosity)

    log.debug("AGNI will log to '%s'" % logpath)


def _construct_voldict(config: Config, hf_row: dict, dirs: dict):
    # Volume mixing ratio of every modelled gas, read from hf_row. AGNI
    # recognises the noble gases as species, so they enter the composition
    # handed to the radiative-convective solve like any other gas.
    vol_dict = {}
    vol_sum = 0.0
    for vol in gas_list:
        vol_dict[vol] = hf_row[vol + '_vmr']
        vol_sum += vol_dict[vol]

    # Check that the total VMR is not zero
    if vol_sum < 1e-4:
        UpdateStatusfile(dirs, 20)
        raise ValueError('All volatiles have a volume mixing ratio of zero')

    if config.atmos_clim.agni.chemistry == 'eq':
        vol_dict = _determine_Hfraction(hf_row, vol_dict)

    return vol_dict


def _determine_Hfraction(hf_row: dict, vol_dict: dict):
    """Ensure that the hydrogen fraction is non-zero if chemistry is enabled.

    Fastchem requires a non-zero H content in order to define metallicity ratios.

    Parameters
    ----------
        hf_row : dict
            Dictionary containing simulation variables for current iteration
        vol_dict : dict
            Dictionary containing volume mixing ratios of gases

    Returns
    ----------
        vol_dict : dict
            Updated dictionary containing volume mixing ratios of gases
    """

    # Loop through all molecules with hydrogen, and check if any are non-zero
    H_abund = 0.0
    for gas in vol_dict.keys():
        if 'H' in gas:
            H_abund += vol_dict[gas] * mol_to_ele(gas).get('H', 0)

    # If H abundance is low, add a small amount of H2 to the atmosphere
    if H_abund < 1e-10:
        vol_dict['H2'] = 1e-10

    return vol_dict


def _determine_condensates(vol_list: list):
    """Determine which gases will be condensable.

    Need to ensure that there's at least one 'dry' gas with non-zero opacity.

    Parameters
    -----------
        config : Config
            Configuration options and other variables
        vol_list: list
            List of included gases.

    Returns
    ----------
        condensates : list
            List of allowed-condensable gases
    """

    # single-gas case must be dry
    if len(vol_list) == 1:
        log.warning('Cannot include rainout condensation with only one gas!')
        return []

    # all dry gases...
    return [v for v in vol_list if v not in ALWAYS_DRY]


REFRACTIVE_ENV = 'AGNI_DIR_refractive'
_refractive_dir_set = None  # the AGNI_DIR_refractive value PROTEUS set, if any


def _point_agni_at_refractive(fwl_dir: str, aerosols_enabled: bool) -> None:
    """Point AGNI at the fetched aerosol refractive indices through ``AGNI_DIR_refractive``.

    With aerosols on, the variable is set to the version directory of ``REFRACTIVE`` when
    every registry file is there, unless the user already set ``AGNI_DIR_refractive`` or
    ``AGNI_DIR_res``; a kept value whose folder holds no material file is a warning. A value
    PROTEUS set in an earlier run of the same process is removed first, but only while
    the variable still holds that value. AGNI reads the variable when it lists its
    materials and when it sets up the atmosphere; an AGNI without this override ignores it.

    Parameters
    ----------
    fwl_dir : str
        Root of the reference-data tree.
    aerosols_enabled : bool
        Whether the run uses aerosols.
    """
    global _refractive_dir_set
    if _refractive_dir_set and os.environ.get(REFRACTIVE_ENV) == _refractive_dir_set:
        del os.environ[REFRACTIVE_ENV]
    _refractive_dir_set = None
    if not aerosols_enabled:
        return
    for var in (REFRACTIVE_ENV, 'AGNI_DIR_res'):
        value = os.environ.get(var, '').strip()
        if value:
            nk_dir = os.path.abspath(value if var == REFRACTIVE_ENV else f'{value}/refractive')
            log.info(f'Refractive indices: keeping {var}={value}; AGNI reads {nk_dir}')
            if not glob.glob(os.path.join(glob.escape(nk_dir), '[!_]*.txt')):
                log.warning(
                    f'{nk_dir} (from {var}) holds no refractive index file, so AGNI '
                    'finds no material for Mie aerosols.'
                )
            return
    fallback = (
        'AGNI then reads its own res/refractive, which is empty unless its get_data.sh '
        'fetched the data; fetch it with `proteus get refractive`.'
    )
    try:
        nk_dir = str(dataset_dir(REFRACTIVE, data_root=fwl_dir))
        missing = missing_files(REFRACTIVE, data_root=fwl_dir)
    except (KeyError, RuntimeError, OSError) as exc:
        log.warning(f'Refractive index data could not be resolved ({exc}). {fallback}')
        return
    if missing:
        more = f' and {len(missing) - 3} more' if len(missing) > 3 else ''
        log.warning(
            f'Refractive index data incomplete in {nk_dir}, missing: '
            f'{", ".join(missing[:3])}{more}. {fallback}'
        )
        return
    os.environ[REFRACTIVE_ENV] = nk_dir
    _refractive_dir_set = nk_dir


def _determine_aerosols(dirs: dict, aerosols_enabled: bool = True) -> dict:
    """
    Determine which aerosols are available, and which method to use for each.

    AGNI can compute aerosol optical properties two ways:
     - Pre-computed monochromatic scattering data
     - Mie theory at runtime from the refractive-index data in the folder AGNI resolves
    Mie is preferred when both are available for the same species.

    Parameters
    ----------
        dirs : dict
            Dictionary containing paths to directories
        aerosols_enabled : bool
            Whether the run uses aerosols; the scattering data is looked up only then.

    Returns
    ----------
        aerosols : dict
            Mapping of aerosol species name to the optical properties method.
    """

    aerosols = {}

    # Pre-computed monochromatic scattering data (FWL_DATA, fetched through fwl-io)
    try:
        scattering_dir = (
            dataset_dir(SCATTERING, data_root=dirs['fwl']) if aerosols_enabled else None
        )
    except (KeyError, RuntimeError, OSError) as exc:
        scattering_dir = f'unresolved ({exc})'
    if scattering_dir is not None and os.path.isdir(scattering_dir):
        for f in os.listdir(scattering_dir):
            if f.endswith('.mon'):
                aerosols[f.replace('.mon', '')] = 'mon'
    elif scattering_dir is not None:
        log.warning(f'Scattering data directory not found: {scattering_dir}')

    # Materials AGNI can compute via Mie theory at runtime.
    # Overrides 'mon' when a species has both.
    for name in jl.AGNI.aerosol_optics.list_materials():
        aerosols[name] = 'mie'

    # Remove H2O from aerosols list
    if 'H2O' in aerosols:
        del aerosols['H2O']
        log.debug('Removed H2O from aerosols list')

    log.debug(f'Available aerosols: {sorted(aerosols)}')
    return aerosols


def _resolve_surface_material(name: str, fwl_dir: str) -> str:
    """Return the path of the surface reflectance file named in the config.

    A bare file name, or the path ``surface_albedos/Hammond24/<file>``, selects
    a file of the Hammond et al. (2024) dataset; the ``r<record-id>`` version
    segment is never part of the configured value. Any other value is a path
    relative to the reference-data root.

    Parameters
    ----------
    name : str
        Value of ``atmos_clim.agni.surf_material``.
    fwl_dir : str
        Root of the reference-data tree.

    Returns
    -------
    str
        Path to the reflectance file, which may not exist.
    """
    parts = Path(name).parts
    if parts[:2] == ('surface_albedos', 'Hammond24') and len(parts) == 3:
        name = parts[2]
    if len(Path(name).parts) == 1:
        return os.path.join(dataset_dir(SURFACE_ALBEDOS_HAMMOND_2024, data_root=fwl_dir), name)
    return os.path.join(fwl_dir, name)


def init_agni_atmos(
    dirs: dict,
    config: Config,
    hf_row: dict,
    star_file: str,
    use_cache: bool = True,
    io_dir: str | None = None,
    row_times: Iterable[float] | None = None,
):
    """Initialise atmosphere struct for use by AGNI.

    Seeds the temperature profile from a stored file (see `_stored_profile_path`), or
    sets the guess profile when no file qualifies: the data folder has none, or with
    ``row_times`` no helpfile row has one.

    Without a ``spectral_file`` in the config, the spectral and opacity files are checked
    even when the prepared pair is in the cache, because the next update of the stellar
    spectrum reads them without the cache.

    Parameters
    ----------
        dirs : dict
            Dictionary containing paths to directories
        config : Config
            Configuration options and other variables
        hf_row : dict
            Dictionary containing simulation variables for current iteration
        star_file : str
            Stellar spectrum (``.sflux``) to prepare the spectral file with: the
            evolution passes that of the last update, postprocessing that of the snapshot.
        use_cache : bool
            Whether to read from and store into `atmos_clim.spectral_cache`.
        io_dir : str or None
            Folder for AGNI's working files, instead of the output folder or the run's
            temporary folder.
        row_times : iterable of float or None
            Times of the helpfile rows written so far [yr]; the seed profile is then
            the file of the newest row that has one, or the guess profile without one.

    Returns
    ----------
        atmos : atmosphere.Atmos_t
            Atmosphere struct

    Raises
    ----------
        FileNotFoundError
            The spectral file is missing. Without a ``spectral_file`` in the config,
            also when the stellar spectrum or the opacity file is missing.
        ValueError
            Without a ``spectral_file`` in the config, the opacity file is not the
            regular file beside the resolved spectral file. Also when AGNI inserts the
            stellar spectrum and the path of ``io_dir/socstar.dat`` is longer than
            ``SOCRATES_MAX_PATH`` bytes.

    """

    log.debug('New AGNI atmosphere')

    atmos = jl.AGNI.atmosphere.Atmos_t()

    # Fast I/O folder. Decided before the spectral file, because AGNI writes the
    # prepared runtime.sf pair here and so this is where the cache reads from.
    if io_dir is not None:
        os.makedirs(io_dir, exist_ok=True)
    elif config.atmos_clim.agni.verbosity >= 2:
        io_dir = dirs['output']
    else:
        io_dir = dirs['temp']
    log.info(f'Temporary-file working dir: {io_dir}')

    # Set when this run built a prepared spectral file that the cache does not
    # yet hold, so it can be stored once the build is known to have succeeded.
    cache_store_key = None
    cache_candidate = False

    # Grey gas, a user-provided spectral file used as it is, or one that AGNI copies
    # from FWL_DATA and inserts the stellar spectrum into
    spectral_file = config.atmos_clim.agni.spectral_file
    input_star = ''
    if spectral_file is not None and str(spectral_file).lower() == 'greygas':
        log.info('Requested grey-gas radiative transfer scheme')
        input_sf = 'greygas'
    elif spectral_file is not None:
        input_sf = os.path.abspath(spectral_file)
        if not os.path.isfile(input_sf):
            UpdateStatusfile(dirs, 20)
            raise FileNotFoundError(
                f'AGNI spectral file not found at specified path: {input_sf}'
            )
    else:
        if not os.path.isfile(star_file):
            UpdateStatusfile(dirs, 20)
            raise FileNotFoundError(f'No stellar spectrum at {star_file}')
        # Julia copies links as links, so AGNI would write through the copy into the source.
        base_sf = require_spfile_path(dirs, config)
        input_sf = os.path.realpath(base_sf)
        companion = base_sf + '_k'
        if not os.path.isfile(companion):
            UpdateStatusfile(dirs, 20)
            raise FileNotFoundError(
                f'Missing opacity file at {companion}. Restore the pair or fetch a '
                'supported dataset with `proteus get spectral`.'
            )
        input_k = input_sf + '_k'
        if (
            os.path.islink(input_k)
            or not os.path.isfile(input_k)
            or not os.path.samefile(companion, input_k)
        ):
            UpdateStatusfile(dirs, 20)
            raise ValueError(
                f'{base_sf} and {companion} resolve to {input_sf} and '
                f'{os.path.realpath(companion)}, which are not a matching pair of '
                'regular files in one folder. Put real copies of both files in one folder.'
            )
        input_star = star_file

        # The cache is consulted once the aerosol species are known, because they
        # are part of the cache key.
        cache_candidate = bool(config.atmos_clim.spectral_cache and use_cache)

    # composition
    vol_dict = _construct_voldict(config, hf_row, dirs)

    # set condensation
    condensates = []
    if config.atmos_clim.agni.oceans or config.atmos_clim.agni.rainout:
        condensates = _determine_condensates(vol_dict.keys())

    # Chemistry
    include_all = bool(config.atmos_clim.agni.chemistry == 'eq')

    # Surface single-scattering albedo
    surface_material = config.atmos_clim.agni.surf_material
    if 'greybody' in str(surface_material).lower():
        # Grey value
        surface_material = 'greybody'
        log.debug('Using grey single-scattering surface properties')

    else:
        # Empirical values
        log.debug(f"Using '{surface_material}' single-scattering surface properties")
        surface_material = _resolve_surface_material(surface_material, dirs['fwl'])
        if not os.path.isfile(surface_material):
            from proteus.utils.data import RELOCATE_HINT

            UpdateStatusfile(dirs, 20)
            raise FileNotFoundError(
                f'Surface albedo file not found: {surface_material}. Fetch it with '
                f'`proteus get surfaces`. {RELOCATE_HINT}'
            )

    # Boundary pressures.
    p_surf = hf_row['P_surf']
    p_top = config.atmos_clim.p_top
    p_surf = max(p_surf, p_top * 1.1)  # this will happen if the atmosphere is stripped

    # Aerosol species dictionary which maps names to properties files
    _point_agni_at_refractive(dirs['fwl'], config.atmos_clim.aerosols_enabled)
    mie_materials_by_lower = {
        str(m).lower(): str(m) for m in jl.AGNI.aerosol_optics.list_materials()
    }
    condensate_by_lower = {c.lower(): c for c in condensates}

    # Dictionary of aerosol species and properties
    aerosol_species = {}

    # Loop through each potential aerosol and determine which method to use
    log.info('Aerosol species:')
    for name, method in _determine_aerosols(dirs, config.atmos_clim.aerosols_enabled).items():
        entry = {'method': method}

        # Try mie
        if method == 'mie':
            entry['nk_file'] = mie_materials_by_lower.get(name, name)
            entry['r_eff'] = config.atmos_clim.agni.aerosol_r_eff
            entry['sigma_g'] = config.atmos_clim.agni.aerosol_sigma_g

        # Associate this with a condensate
        tied = condensate_by_lower.get(name.lower())
        if tied is not None:
            # tied to a species by name
            entry['species'] = tied
            aerosol_species[name] = entry
            log.info(f'    {name:8s} ({method}) tied to condensate {tied}')
        else:
            # skip otherwise
            log.debug(f'    {name:8s} ({method}) not tied to any condensate; skipping')

    # Warn if no aerosol species were found
    if config.atmos_clim.aerosols_enabled and len(aerosol_species) == 0:
        log.warning('    No aerosols mapped or data unavailable')

    # AGNI computes Mie aerosol properties from the stellar spectrum while it
    # builds the file, so a run with a Mie aerosol always refuses the cache.
    if cache_candidate and config.atmos_clim.aerosols_enabled:
        if any(entry['method'] == 'mie' for entry in aerosol_species.values()):
            log.debug('Mie aerosols present; not using the spectral-file cache')
            cache_candidate = False

    # Reuse a cached file built earlier from this base file and this stellar
    # spectrum, and skip the insertion.
    if cache_candidate:
        key = cache_key(
            base_sf,
            star_file,
            config.atmos_clim.spectral_group,
            config.atmos_clim.spectral_bands,
            rayleigh=config.atmos_clim.rayleigh,
            aerosols=list(aerosol_species) if config.atmos_clim.aerosols_enabled else None,
        )
        if seed_from_cache(config.atmos_clim.spectral_cache, key, io_dir):
            log.debug('Reusing prepared spectral file from cache')
            input_sf = os.path.join(io_dir, 'runtime.sf')
            input_star = ''
        else:
            cache_store_key = key

    # prep_spec reads io_dir/runtime.sf and io_dir/socstar.dat, the longer name, as bytes
    socstar = os.path.join(io_dir, 'socstar.dat')
    nbytes = len(os.fsencode(socstar))
    if input_star and nbytes > SOCRATES_MAX_PATH:
        UpdateStatusfile(dirs, 22)
        raise ValueError(
            f'AGNI writes runtime.sf and socstar.dat in {io_dir}; {socstar} is {nbytes} bytes '
            f'long, and the SOCRATES tools read file names of at most {SOCRATES_MAX_PATH} bytes. '
            'Use a shorter output path, or a shorter TMPDIR when AGNI works in a temporary folder.'
        )

    # Build the AGNI setup! kwargs.
    setup_kwargs = dict(
        IO_DIR=io_dir,
        # radtrans
        flag_rayleigh=config.atmos_clim.rayleigh,
        flag_gcontinuum=config.atmos_clim.continua,
        flag_cloud=config.atmos_clim.cloud_enabled,
        flag_aerosol=config.atmos_clim.aerosols_enabled,
        overlap_method=config.atmos_clim.overlap_method,
        # AGNI also loads every opacity when use_all_gases is true
        load_all_opacities=bool(config.atmos_clim.agni.load_all_opacities),
        # surface reflectance
        albedo_s=config.atmos_clim.surf_greyalbedo,
        surface_material=surface_material,
        surf_roughness=config.atmos_clim.agni.surf_roughness,
        surf_windspeed=config.atmos_clim.agni.surf_windspeed,
        # phase change
        condensates=convert(jl.Array[jl.String, 1], condensates),
        phs_timescale=config.atmos_clim.agni.phs_timescale,
        evap_efficiency=config.atmos_clim.agni.evap_efficiency,
        # eqm chemistry
        use_all_gases=include_all,
        fastchem_floor=config.atmos_clim.agni.fastchem_floor,
        fastchem_maxiter_chem=config.atmos_clim.agni.fastchem_maxiter_chem,
        fastchem_maxiter_solv=config.atmos_clim.agni.fastchem_maxiter_solv,
        fastchem_xtol_chem=config.atmos_clim.agni.fastchem_xtol_chem,
        fastchem_xtol_elem=config.atmos_clim.agni.fastchem_xtol_elem,
        # thermodynamics
        real_gas=config.atmos_clim.agni.real_gas,
        thermo_functions=config.atmos_clim.agni.thermo_functions,
        check_integrity=False,  # don't check thermo files every time
        # convection
        mlt_criterion=convert(jl.Char, config.atmos_clim.agni.mlt_criterion),
        # temperatures
        tmp_magma=hf_row['T_surf'],
        tmp_floor=config.atmos_clim.tmp_minimum,
        # grey gas opacities
        κ_grey_lw=config.atmos_clim.agni.grey_opacity_lw,
        κ_grey_sw=config.atmos_clim.agni.grey_opacity_sw,
        # spin rate
        axial_period=hf_row['axial_period'],
        longitude=hf_row['longitude'],
        latitude=hf_row['latitude'],
        # hydrostatic integration parameters
        hydrograv_steps=config.atmos_clim.agni.hydrograv_steps,
        hydrograv_maxdr=config.atmos_clim.agni.hydrograv_maxdr,
        hydrograv_hilldr=config.atmos_clim.agni.hydrograv_hilldr,
        hydrograv_mindr=config.atmos_clim.agni.hydrograv_mindr,
        hydrograv_ming=config.atmos_clim.agni.hydrograv_ming,
        hydrograv_constg=config.atmos_clim.agni.hydrograv_constg,
        hydrograv_selfg=config.atmos_clim.agni.hydrograv_selfg,
        hill_radius=max(float(hf_row['hill_radius']), float(hf_row['R_int'])),
        # photosphere from optical depth, used when atmos_clim.p_obs='none'
        transspec_ref_tau=config.atmos_clim.agni.tau_obs,
        transspec_ref_wl=config.atmos_clim.agni.wl_obs,
    )
    setup_kwargs['aerosol_species'] = convert(jl.Dict, aerosol_species)

    # Light in dense gas; an AGNI without these options still runs when they are off
    scattering = config.atmos_clim.agni.dense_scattering
    if (scattering or config.atmos_clim.agni.refraction) and not hasattr(jl.AGNI, 'fluid'):
        UpdateStatusfile(dirs, 22)
        raise RuntimeError('agni.dense_scattering and agni.refraction need a newer AGNI')
    if scattering:
        setup_kwargs['flag_dense_scattering'] = True
    if config.atmos_clim.agni.refraction:
        setup_kwargs['flag_refraction'] = True

    # Surface CBL; setup! refuses a zero skin, so a fixed surface keeps AGNI's defaults
    if hf_row['boundary_layer_thickness'] > 0:
        setup_kwargs['skin_d'] = float(hf_row['boundary_layer_thickness'])
        setup_kwargs['skin_k'] = float(hf_row['boundary_layer_conductivity'])

    succ = jl.AGNI.atmosphere.setup_b(
        atmos,
        dirs['agni'],
        dirs['output'],
        input_sf,
        hf_row['F_ins'],
        config.orbit.s0_factor,
        float(hf_row['albedo_pl']),
        config.orbit.zenith_angle,
        hf_row['T_surf'],
        hf_row['gravity'],
        hf_row['R_int'],
        int(config.atmos_clim.num_levels),
        p_surf,
        p_top,
        vol_dict,
        '',
        **setup_kwargs,
    )

    # Check setup! success
    if not bool(succ):
        UpdateStatusfile(dirs, 22)
        raise RuntimeError('Could not setup atmosphere object')

    # Allocate arrays (check_safe_gas: require at least one dry gas with opacity/thermo)
    check_safe = bool(getattr(config.atmos_clim.agni, 'check_safe_gas', True))
    succ = jl.AGNI.atmosphere.allocate_b(atmos, input_star, check_safe_gas=check_safe)

    # Check allocate! success
    if not bool(succ):
        UpdateStatusfile(dirs, 22)
        hint = (
            ' With atmos_clim.continua = true the spectral file must hold continuum data '
            '(block 19); the AGNI log names the cause.'
            if config.atmos_clim.continua and input_sf != 'greygas'
            else ''
        )
        if scattering:
            hint += (
                ' With agni.dense_scattering = true the spectral file must hold Rayleigh data '
                'for more than 1 gas.'
            )
        raise RuntimeError('Could not allocate atmosphere object.' + hint)

    # Confirm the live Atmos_t contains every field that PROTEUS expects
    _check_agni_schema(atmos, dirs)
    _log_gas_data(atmos)

    # Stored spectral file is now valid, so store it in the cache if requested.
    if cache_store_key:
        store_in_cache(config.atmos_clim.spectral_cache, cache_store_key, io_dir)

    # The spectral file, cached or new, holds the coefficient 0 where the star has no flux
    if config.atmos_clim.rayleigh and spectral_file is None:
        t_star = spectrum_temperature(hf_row)
        fill_dark_bands(atmos.spectrum, base_sf, t_star)
        if config.atmos_clim.agni.scatter_missing_gases:
            add_missing_gases(atmos, star_file, t_star)

    # Profile from the stored file `_stored_profile_path` chooses, else the initial guess
    nc_path = _stored_profile_path(os.path.join(dirs['output'], 'data'), hf_row, row_times)
    if nc_path:
        log.info('Load NetCDF profile %s', os.path.basename(nc_path))
        _load_stored_profile(atmos, nc_path)
    else:
        _set_guess_profile(atmos, hf_row, dirs, config)

    # Logging
    sync_log_files(dirs['output'])

    return atmos


def _stored_profile_path(
    data_dir: str, hf_row: dict, row_times: Iterable[float] | None = None
) -> str | None:
    """Return the ``_atm.nc`` file that seeds a new struct, or None when ``data_dir`` has none.

    With ``row_times``, the file of the newest helpfile row that has one, else None with
    a warning: after a resume that is the last kept row, never a file that no row backs,
    also when the repeated step ends on its time. Without ``row_times``, the file of this
    row, else the newest file in ``data_dir``. Rows and files of a NaN or infinite time are
    skipped. Files are chosen by name and not opened.

    Parameters
    ----------
        data_dir : str
            Snapshot folder of the run.
        hf_row : dict
            This row; its ``Time`` [yr] is read when ``data_dir`` holds a file and
            ``row_times`` is None.
        row_times : iterable of float, optional
            Times of the helpfile rows written so far [yr].

    Returns
    -------
        str or None
            Path of the file to load.
    """
    times = [t for t in list_snapshot_times(data_dir, '_atm.nc') if np.isfinite(t)]
    if not times:
        return None
    rows = [hf_row['Time']] if row_times is None else row_times
    rows = sorted((t for t in rows if np.isfinite(t)), reverse=True)
    for t in rows:
        path = snapshot_path_for_time(data_dir, t, '_atm.nc')
        if os.path.exists(path):
            return path
    if row_times is not None:
        log.warning('Atmosphere: no helpfile row has a profile file; setting the guess profile')
        return None
    return snapshot_path_for_time(data_dir, times[-1], '_atm.nc')


def _load_stored_profile(atmos, nc_path: str):
    """Copy the cell-centre pressures [Pa] and temperatures [K] of a file onto a new struct.

    `update_agni_atmos` then interpolates them onto the new grid once, as a run in one go
    does. Only the cell centres are copied: until that update, `p` holds the pressures of
    the file and `pl` the edges of the new grid. A file with another number of levels goes
    through AGNI `fromncdf!` instead.

    Parameters
    ----------
        atmos : AGNI.atmosphere.Atmos_t
            AGNI atmosphere struct, allocated
        nc_path : str
            Path to an atmosphere file written by `write_atmos_ncdf`
    """
    with Dataset(nc_path) as ds:
        p = ds['p'][:]
        tmp = ds['tmp'][:]

    if len(p) != len(atmos.p):
        jl.AGNI.setpt.fromncdf_b(atmos, nc_path)
        return

    for i in range(len(p)):
        atmos.p[i] = float(p[i])
        atmos.tmp[i] = float(tmp[i])


def _set_guess_profile(atmos, hf_row: dict, dirs: dict, config: Config):
    """Set the temperature profile to the initial guess requested in the config.

    The guess is anchored on the surface boundary condition, so it needs no
    usable temperature structure on the struct beforehand.

    Parameters
    ----------
        atmos : AGNI.atmosphere.Atmos_t
            AGNI atmosphere struct, with its pressure grid already generated
        hf_row : dict
            Dictionary containing simulation variables for current iteration
        dirs : dict
            Directories dictionary
        config: Config
            PROTEUS config object
    """

    log.info(f'Initialising T(p) as {config.atmos_clim.agni.ini_profile}')
    match config.atmos_clim.agni.ini_profile:
        case 'loglinear':
            jl.AGNI.setpt.loglinear_b(atmos, -0.5 * hf_row['T_surf'])
        case 'isothermal':
            jl.AGNI.setpt.isothermal_b(atmos, hf_row['T_surf'])
        case 'dry_adiabat':
            jl.AGNI.setpt.dry_adiabat_b(atmos)
        case 'analytic':
            jl.AGNI.setpt.analytic_b(atmos)
        case _:
            UpdateStatusfile(dirs, 20)
            raise ValueError('Invalid initial T(p) profile selected')

    # lower-limit on initial profile
    jl.AGNI.setpt.stratosphere_b(atmos, min(400.0, hf_row['T_surf']))


def deallocate_atmos(atmos):
    """
    Deallocate atmosphere struct
    """
    jl.AGNI.atmosphere.deallocate_b(atmos)
    safe_rm(str(atmos.fastchem_work))


# Sets the fields of the struct ``to`` to those of ``from``, all but the SOCRATES objects
_COPY_FIELDS = """
(from, to) -> for name in fieldnames(typeof(to))
    in_socrates = nameof(parentmodule(fieldtype(typeof(to), name))) === :SOCRATES
    if isdefined(from, name) && !in_socrates
        setfield!(to, name, getfield(from, name))
    end
end
"""


# Opacity switches of the SOCRATES object ``control``; AGNI turns them off in a transparent column
_OPACITY_SWITCHES = ('l_gas', 'l_continuum', 'l_cont_gen', 'l_rayleigh', 'l_cloud')


def keep_column(atmos_o: Atmos_t) -> dict:
    """Copy the last AGNI solve: the records of ``atmos_o``, the fields of its struct and, under
    ``switches``, the opacity switches."""
    control = atmos_o._atm.control
    switches = {name: getattr(control, name) for name in _OPACITY_SWITCHES}
    return vars(atmos_o) | {'_atm': jl.deepcopy(atmos_o._atm), 'switches': switches}


def restore_column(atmos_o: Atmos_t, kept: dict) -> None:
    """Put ``atmos_o`` back to the solve that :func:`keep_column` copied.

    The struct keeps its own SOCRATES objects, which each flux calculation fills anew. The copy
    holds only their addresses, and :func:`deallocate_atmos` can have freed them since.
    """
    atmos, records = atmos_o._atm, dict(kept)
    for name, value in records.pop('switches').items():
        setattr(atmos.control, name, value)
    jl.seval(_COPY_FIELDS)(kept['_atm'], atmos)
    vars(atmos_o).update(records, _atm=atmos)


def _validate_stored_profile(p_old, t_old) -> tuple[bool, str]:
    """Check that the profile held on the struct can be interpolated.

    The interpolation onto the new pressure grid takes the base-10 logarithm of
    the stored pressures, so pressures that are not finite, positive and rising
    with depth abort the run inside scipy. A temperature that is not finite and
    positive is carried into the new profile and poisons the next solve. The
    arrays are taken directly rather than read off the struct, because the
    caller has already materialised them for the interpolation itself.

    Parameters
    ----------
        p_old : array_like
            Cell-centre pressures held on the struct [Pa]
        t_old : array_like
            Cell-centre temperatures held on the struct [K]

    Returns
    -------
        usable : bool
            True if the profile can be interpolated onto a new grid.
        reason : str
            Empty string if usable, otherwise which quantity went bad.
    """

    p_arr = np.asarray(p_old, dtype=float)
    t_arr = np.asarray(t_old, dtype=float)

    if p_arr.size == 0 or t_arr.size == 0:
        return False, 'the stored profile is empty'

    if p_arr.size != t_arr.size:
        return False, (
            f'the stored profile holds {p_arr.size} pressures for {t_arr.size} temperatures'
        )

    n_bad = int(np.sum(~np.isfinite(p_arr)))
    if n_bad:
        return False, f'atmos.p holds {n_bad} non-finite value(s)'

    n_bad = int(np.sum(p_arr <= 0.0))
    if n_bad:
        return False, f'atmos.p holds {n_bad} value(s) <= 0 Pa'

    n_bad = int(np.sum(np.diff(p_arr) <= 0.0))
    if n_bad:
        return False, f'atmos.p stops rising with depth at {n_bad} level(s)'

    n_bad = int(np.sum(~np.isfinite(t_arr)))
    if n_bad:
        return False, f'atmos.tmp holds {n_bad} non-finite value(s)'

    n_bad = int(np.sum(t_arr <= 0.0))
    if n_bad:
        return False, f'atmos.tmp holds {n_bad} value(s) <= 0 K'

    return True, ''


def _validate_surface_state(hf_row: dict, dirs: dict):
    """End the run if the surface boundary condition cannot be used.

    Checking the stored profile is not enough on its own: a healthy profile
    carried alongside a surface state an upstream failure has spoiled passes
    that check and then reaches the interpolation, where a non-finite surface
    pressure sets the top of the pressure grid and raises inside scipy. The
    temperatures reach the solver instead, which starts from a value that is
    not a temperature. Every comparison against a value that is not a number
    is false, so each quantity is tested rather than compared.

    Zero means different things either side of the boundary condition. A
    temperature of zero is not a temperature, but a surface pressure of zero
    is a planet that has lost its atmosphere, which transparent mode below
    handles and which desiccation produces deliberately. Pressure is therefore
    held to being finite and non-negative, and only the temperatures to being
    positive.

    Parameters
    ----------
        hf_row : dict
            Dictionary containing simulation variables for current iteration
        dirs : dict
            Directories dictionary

    Raises
    ------
        RuntimeError
            If a temperature is not finite and positive, or the surface
            pressure is not finite and non-negative.
    """

    checks = (
        ('T_surf', 'K', False),
        ('T_magma', 'K', False),
        ('P_surf', 'bar', True),
    )
    for name, unit, zero_ok in checks:
        value = float(hf_row[name])
        bad = value < 0.0 if zero_ok else value <= 0.0
        if not np.isfinite(value) or bad:
            UpdateStatusfile(dirs, 22)
            raise RuntimeError(f'Cannot update the atmosphere because {name} = {value} {unit}')


def _rebuild_agni_profile(atmos, hf_row: dict, dirs: dict, config: Config, reason: str):
    """Discard the profile held on the struct and set the initial guess again.

    Used when the stored profile cannot be interpolated onto the new pressure
    grid. The surface boundary condition is all the guess needs, so the run
    continues from a clean structure; a boundary condition that is itself
    unusable ends the run as an atmosphere failure.

    Parameters
    ----------
        atmos : AGNI.atmosphere.Atmos_t
            AGNI atmosphere struct
        hf_row : dict
            Dictionary containing simulation variables for current iteration
        dirs : dict
            Directories dictionary
        config: Config
            PROTEUS config object
        reason : str
            Which quantity on the stored profile went bad

    Returns
    -------
        atmos : AGNI.atmosphere.Atmos_t
            Atmosphere struct carrying the new guess profile
    """

    log.warning('Cannot use the stored temperature profile: %s', reason)

    t_surf = float(hf_row['T_surf'])
    p_surf = float(hf_row['P_surf'])

    if not np.isfinite(t_surf) or t_surf <= 0.0:
        UpdateStatusfile(dirs, 22)
        raise RuntimeError(
            f'Cannot rebuild the temperature profile ({reason}) because T_surf = {t_surf} K'
        )

    if not np.isfinite(p_surf) or p_surf <= 0.0:
        UpdateStatusfile(dirs, 22)
        raise RuntimeError(
            f'Cannot rebuild the temperature profile ({reason}) because P_surf = {p_surf} bar'
        )

    log.warning('Rebuilding it from the surface boundary condition')

    # The guess routines write onto the new grid, so lay it down first
    _apply_surface_pressure(atmos, p_surf)

    _set_guess_profile(atmos, hf_row, dirs, config)

    return atmos


def _apply_surface_pressure(atmos, p_surf: float):
    """Move the bottom of the atmosphere to the surface and regrid onto it.

    Parameters
    ----------
        atmos : AGNI.atmosphere.Atmos_t
            AGNI atmosphere struct
        p_surf : float
            Surface pressure [bar]
    """

    top, bottom = float(atmos.p_toa), 1.0e5 * float(p_surf)
    atmos.p_oboa = bottom
    atmos.p_boa = bottom
    jl.AGNI.atmosphere.generate_pgrid_b(atmos)
    if not np.allclose([atmos.pl[0], atmos.pl[-1]], [top, bottom], rtol=1e-13, atol=0):
        raise RuntimeError(
            'AGNI pressure grid moved a boundary. Lower p_top or raise psurf_thresh.'
        )


def update_agni_atmos(atmos, hf_row: dict, dirs: dict, config: Config):
    """Update atmosphere struct.

    Sets the new boundary conditions and composition.

    Parameters
    ----------
        atmos : AGNI.atmosphere.Atmos_t
            AGNI atmosphere struct
        hf_row : dict
            Dictionary containing simulation variables for current iteration
        dirs : dict
            Directories dictionary
        config: Config
            PROTEUS config object

    Returns
    ----------
        atmos : AGNI.atmosphere.Atmos_t
            Atmosphere struct
    """

    # ---------------------
    # Update instellation flux
    atmos.instellation = float(hf_row['F_ins'])
    setfield = getattr(jl, 'setfield!')
    setfield(atmos, jl.Symbol('albedo_b'), float(hf_row['albedo_pl']))
    atmos.toa_heating = jl.AGNI.atmosphere.calc_toa_heating(atmos)  # follows from both

    # ---------------------
    # Update compositions
    vol_dict = _construct_voldict(config, hf_row, dirs)
    for g in vol_dict.keys():
        atmos.gas_vmr[g][:] = vol_dict[g]
        atmos.gas_ovmr[g][:] = vol_dict[g]

    # ---------------------
    # Update interior geometry, spin rate, and hill radius
    atmos.grav_surf = float(hf_row['gravity'])
    atmos.rp = float(hf_row['R_int'])
    atmos.interior_mass = float(hf_row['M_int'])
    atmos.hill_radius = max(float(hf_row['hill_radius']), float(hf_row['R_int']))
    atmos.axial_period = float(hf_row['axial_period'])
    atmos.col_lon = float(hf_row['longitude'])
    atmos.col_lat = float(hf_row['latitude'])

    # ---------------------
    # Update surface temperature(s)
    _validate_surface_state(hf_row, dirs)
    atmos.tmp_surf = float(hf_row['T_surf'])

    # Surface CBL
    atmos.skin_d, atmos.skin_k, atmos.tmp_magma = lid_boundary(hf_row)

    # ---------------------
    # Transparent mode?
    if hf_row['P_surf'] < config.atmos_clim.agni.psurf_thresh:
        # set p_boa to threshold value [bar -> Pa]
        atmos.p_boa = float(config.atmos_clim.agni.psurf_thresh) * 1.0e5

        # update struct to handle this mode of operation
        jl.AGNI.atmosphere.make_transparent_b(atmos)
        jl.AGNI.setpt.isothermal_b(atmos, hf_row['T_surf'])

        # return here - don't do anything else to the `atmos` struct
        return atmos

    # ---------------------
    # Store old/current log-pressure vs temperature arrays
    p_old = list(atmos.p)  # pascals
    t_old = list(atmos.tmp)

    # A solve that was rejected can leave a profile that cannot be
    # interpolated, so rebuild it from the surface boundary condition instead.
    usable, reason = _validate_stored_profile(p_old, t_old)
    if not usable:
        return _rebuild_agni_profile(atmos, hf_row, dirs, config, reason)

    nlev_c = len(p_old)
    bottom_p, bottom_t = p_old[-1], t_old[-1]

    #    extend to lower pressures
    p_old = [p_old[0] / 1.1] + p_old
    t_old = [t_old[0]] + t_old

    #    extend to higher pressures
    p_old = p_old + [max(np.amax(p_old) * 1.1, hf_row['P_surf'] * 1e5)]
    t_old = t_old + [t_old[-1]]

    #    create interpolator
    itp = PchipInterpolator(np.log10(p_old), t_old)

    # ---------------------
    # Update surface pressure and generate new grid
    _apply_surface_pressure(atmos, hf_row['P_surf'])

    # ---------------------
    # Set temperatures at all levels
    tmp_max = max(1000, float(hf_row['T_magma']))
    for i in range(nlev_c):
        atmos.tmp[i] = float(min(tmp_max, itp(np.log10(atmos.p[i]))))
        atmos.tmpl[i] = float(min(tmp_max, itp(np.log10(atmos.pl[i]))))
    atmos.tmpl[-1] = float(min(tmp_max, itp(np.log10(atmos.pl[-1]))))

    # AGNI seeds the surface from the bottom centre. On resume only centres retain the old grid.
    if atmos.p[-1] < bottom_p:
        lower = min(bottom_t, atmos.tmp_surf, tmp_max)
        if atmos.tmp[-1] < lower:
            log.info(
                'Lower pressure in the bottom cell raises its temperature guess from %.3f to %.3f K',
                atmos.tmp[-1],
                lower,
            )
            atmos.tmp[-1] = lower

    return atmos


def _set_skin_retry(atmos) -> bool:
    """Set an isothermal column from the conductive and blackbody fluxes.

    Parameters
    ----------
    atmos : AGNI.atmosphere.Atmos_t
        Column with magma temperature in K, skin thickness in m and
        thermal conductivity in W m-1 K-1.

    Returns
    -------
    bool
        False if the temperature lies outside `tmp_floor` to `tmp_ceiling` [K] of AGNI, or if
        AGNI refuses the profile. The column then keeps its state.
    """
    conductance = atmos.skin_k / atmos.skin_d
    magma = atmos.tmp_magma
    temperature = brentq(lambda t: const_sigma * t**4 - conductance * (magma - t), 0.0, magma)
    in_range = atmos.tmp_floor <= temperature <= atmos.tmp_ceiling
    if not (in_range and jl.AGNI.setpt.isothermal_b(atmos, temperature)):
        log.warning(
            'AGNI cannot use the skin temperature estimate of %.3f K (melt at %.3f K, skin of '
            '%g m and %g W/m/K). Attempt 2 uses a grey start.',
            temperature,
            magma,
            atmos.skin_d,
            atmos.skin_k,
        )
        return False
    atmos.tmp_surf = temperature
    log.info('AGNI skin temperature estimate for attempt 2: %.3f K', temperature)
    return True


def _solve_energy(
    atmos, loops_total: int, dirs: dict, config: Config, sol_type: int | None = None
):
    """Use AGNI to solve for energy-conserving solution.

    AGNI gets no time limit, so a row does not depend on the speed of the machine. The step
    limit ends an attempt that does not converge: `max_steps`, or 200 in the first 3 loops.

    Parameters
    ----------
        atmos : AGNI.atmosphere.Atmos_t
            Atmosphere struct
        loops_total : int
            Model total loops counter.
        dirs : dict
            Dictionary containing paths to directories
        config : Config
            Configuration options and other variables
        sol_type : int or None
            AGNI surface boundary condition for this iteration; None uses the
            configured `surf_state`.

    Returns
    ----------
        atmos : AGNI.atmosphere.Atmos_t
            Atmosphere struct
        agni_success : bool
            True if AGNI's Newton solver converged on at least one attempt.
            False if all attempts exhausted with the "Maximum attempts" path.
    """

    # atmosphere solver plotting frequency
    modplot = 0
    if config.params.out.logging == 'DEBUG':
        modplot = 1

    if sol_type is None:
        sol_type = config.atmos_clim.surf_state_int

    # tracking
    agni_success = False  # success?
    attempts = 0  # number of attempts so far

    # make attempts
    while not agni_success:
        attempts += 1
        log.info('Attempt %d' % attempts)

        # default parameters
        linesearch = int(config.atmos_clim.agni.ls_default)
        easy_start = False
        grey_start = False
        dx_max = float(config.atmos_clim.agni.dx_max)
        ls_min_scale = 1e-4
        ls_increase = 0.7
        perturb_all = bool(config.atmos_clim.agni.perturb_all)
        broyden = bool(config.atmos_clim.agni.broyden)
        max_steps = int(config.atmos_clim.agni.max_steps)
        chemistry = bool(config.atmos_clim.agni.chemistry == 'eq')

        # parameters during initial few iterations
        if loops_total < 3:
            dx_max = float(config.atmos_clim.agni.dx_max_ini)
            ls_increase = 1.1
            max_steps = 200

        # parameters for the first iteration
        if loops_total == 0:
            easy_start = True

        # try different solver parameters if struggling
        if attempts == 1:
            pass

        elif attempts == 2:
            linesearch = 1
            dx_max *= 2.0
            ls_increase = 1.1
            perturb_all = True
            broyden = False  # AGNI ignores perturb_all when broyden is on

            if loops_total == 0:
                grey_start = not (sol_type == 2 and _set_skin_retry(atmos))

        elif attempts == 3:
            linesearch = 1
            dx_max *= 2.0
            ls_increase = 1.1
            perturb_all = True
            broyden = False
            easy_start = True

        else:
            # Max attempts
            log.error('Maximum attempts when executing AGNI')
            break

        log.debug('Solver parameters:')
        log.debug(
            '    ls_method=%d, broyden=%s, easy_start=%s, dx_max=%.1f, ls_increase=%.2f'
            % (linesearch, str(broyden), str(easy_start), dx_max, ls_increase)
        )

        # Try solving temperature profile.
        try:
            agni_success = jl.AGNI.solver.solve_energy_b(
                atmos,
                sol_type=int(sol_type),
                method=int(1),
                chem=chemistry,
                conduct=config.atmos_clim.agni.conduction,
                convect=config.atmos_clim.agni.convection,
                sens_heat=config.atmos_clim.agni.sens_heat,
                latent=config.atmos_clim.agni.latent_heat,
                rainout=config.atmos_clim.agni.rainout,
                oceans=config.atmos_clim.agni.oceans,
                max_steps=int(max_steps),
                max_runtime=np.inf,  # max_steps ends the solve, not a clock
                conv_atol=float(config.atmos_clim.agni.solution_atol),
                conv_rtol=float(config.atmos_clim.agni.solution_rtol),
                fdo=int(config.atmos_clim.agni.fdo),
                ls_method=int(linesearch),
                dx_max=float(dx_max),
                easy_start=easy_start,
                grey_start=grey_start,
                perturb_all=perturb_all,
                broyden=broyden,
                save_frames=False,
                modplot=int(modplot),
                ls_increase=float(ls_increase),
                ls_min_scale=float(ls_min_scale),
            )
        except Exception as e:
            # Any Julia-side exception (InexactError on NaN, SingularException,
            # etc.) is treated as an AGNI non-convergence. We intentionally
            # use a bare `Exception` here because juliacall raises its own
            # exception hierarchy that may not be importable at module load
            # time (chicken-and-egg with juliacall init). The message is
            # logged with traceback for post-mortem, and agni_success stays
            # False so the main loop's deadlock counter handles it.
            log.warning(
                'AGNI solve_energy_b raised a Julia-side exception; '
                'treating as a non-converged attempt. Exception: %s',
                e,
            )
            agni_success = False

        # Move AGNI logfile content into PROTEUS logfile (and capture lines
        # for failure-mode parsing).
        log_lines = sync_log_files(dirs['output'])

        # Defensive: even when AGNI reports success, validate that the
        # returned struct holds finite, physically valid state. AGNI's
        # post-solve processing has been observed to leave NaN tmp_surf
        # or non-finite flux_tot on the struct after `is_converged=True`
        # in rare line-search collapse paths (CHILI sweep R12/R17). If we
        # let those values propagate to hf_row, the deadlock detector
        # never fires and the run silently produces garbage.
        if agni_success:
            ok, reason = _validate_agni_state(atmos)
            if not ok:
                log.error(
                    'AGNI reported success but post-solve validation failed '
                    '(%s). Forcing this attempt to be treated as a failure.',
                    reason,
                )
                agni_success = False

        # Model status check
        if agni_success:
            # success
            log.info('Attempt %d succeeded' % attempts)
            break
        else:
            # failure, loop again...
            reason = _extract_agni_failure_reason(log_lines)
            log.warning('Attempt %d failed (reason: %s)', attempts, reason)

    return atmos, bool(agni_success)


def _solve_once(atmos, config: Config):
    """Use AGNI to solve radiative transfer with prescribed T(p) profile

    Parameters
    ----------
        atmos : AGNI.atmosphere.Atmos_t
            Atmosphere struct
        config : Config
            PROTEUS config object

    Returns
    ----------
        atmos : AGNI.atmosphere.Atmos_t
            Atmosphere struct
    """

    # set temperature profile
    #    rainout volatiles at surface
    rained = jl.AGNI.chemistry.calc_composition_b(
        atmos, config.atmos_clim.agni.oceans, False, False
    )

    rained = bool(rained)
    if rained:
        log.info('    gases are condensing at the surface')
    #    dry convection
    jl.AGNI.setpt.dry_adiabat_b(atmos)
    #    condensation above
    if config.atmos_clim.agni.rainout:
        for gas in gas_list:
            if gas in noble_gases:
                # Noble gases are chemically inert and tracked as conserved
                # reservoirs, so they are never rained out of the atmosphere.
                continue
            jl.AGNI.setpt.saturation_b(atmos, str(gas))
    #    temperature floor in stratosphere
    jl.AGNI.setpt.stratosphere_b(atmos, 0.5)

    # do chemistry
    jl.AGNI.chemistry.calc_composition_b(
        atmos,
        config.atmos_clim.agni.oceans,
        config.atmos_clim.agni.chemistry == 'eq',
        config.atmos_clim.agni.rainout,
    )

    # set clouds
    if config.atmos_clim.cloud_enabled:
        jl.AGNI.atmosphere.set_cloud_b(atmos)

    # set aerosols
    if config.atmos_clim.aerosols_enabled:
        jl.AGNI.atmosphere.set_aerosols_b(atmos)

    # solve fluxes
    jl.AGNI.energy.calc_fluxes_b(atmos, radiative=True, convective=True, calc_cf=True)

    # fill kzz values
    jl.AGNI.energy.fill_Kzz_b(atmos)

    return atmos


def _solve_transparent(
    atmos, config: Config, sol_type: int | None = None
) -> tuple[object, bool]:
    """
    Use AGNI to solve for the surface temperature under a transparent atmosphere

    Parameters
    ----------
        atmos : AGNI.atmosphere.Atmos_t
            Atmosphere struct
        config : Config
            PROTEUS config object
        sol_type : int or None
            AGNI surface boundary condition for this iteration; None uses the
            configured `surf_state`.

    Returns
    ----------
        atmos : AGNI.atmosphere.Atmos_t
            Atmosphere struct
        converged : bool
            True if AGNI found a surface temperature within its tolerance. A solve at a
            fixed temperature (`sol_type` 1) makes no search and returns False.
    """

    atol = float(config.atmos_clim.agni.solution_atol)
    rtol = float(config.atmos_clim.agni.solution_rtol)
    max_steps = 120
    if sol_type is None:
        sol_type = config.atmos_clim.surf_state_int

    converged = jl.AGNI.solver.solve_transparent_b(
        atmos,
        sol_type=int(sol_type),
        conv_atol=atol,
        conv_rtol=rtol,
        max_steps=int(max_steps),
    )
    return atmos, bool(converged)


def _skin_balance(
    flux: np.ndarray, transparent: bool, config: Config, flux_before: float
) -> tuple[float, float]:
    """Flux that AGNI compares with the skin flux, and the largest difference it accepts.

    The nonlinear solver compares the flux at the bottom. Its tolerance bounds the 4-norm of
    all residuals, so it bounds this one too. The transparent search compares the flux at the
    top, and accepts a squared difference below the tolerance from the fluxes before it.

    Parameters
    ----------
    flux : np.ndarray
        Total flux at each level after the solve, top to bottom [W m-2].
    transparent : bool
        True after the transparent search.
    config : Config
        Configuration options and other variables.
    flux_before : float
        Largest finite absolute total flux before the solve [W m-2].

    Returns
    -------
    tuple[float, float]
        Net upward flux and largest accepted difference [W m-2].
    """
    agni = config.atmos_clim.agni
    if transparent:
        return float(flux[0]), math.sqrt(agni.solution_atol + agni.solution_rtol * flux_before)
    largest = float(np.max(np.abs(flux[-4:])))
    return float(flux[-1]), agni.solution_atol + agni.solution_rtol * largest


def write_atmos_ncdf(atmos, dirs: dict, time: float, suffix: str = '_atm.nc') -> None:
    """Write the AGNI atmosphere struct to the NetCDF file ``data/<time><suffix>``.

    The default suffix names an atmosphere snapshot; another keeps that snapshot intact.
    The file is written through a temporary name (`atomic_target`), so a write that
    fails leaves no file under that name for a resume to open.
    """

    # Only a successfully allocated struct can be used.
    if not bool(atmos.is_alloc):
        log.warning('Cannot write atmosphere; AGNI struct unallocated')
        return

    # Write the file
    ncdf_path = os.path.join(dirs['output'], 'data', format_subyear_time(time) + suffix)
    log.debug(f'Write AGNI atmosphere to {ncdf_path}')
    with atomic_target(ncdf_path) as partial:
        if not jl.AGNI.save.write_ncdf(atmos, partial):
            safe_rm(partial)
            log.warning(f'AGNI wrote no atmosphere file {ncdf_path}')


def nonphysical_column(atmos, F_atm: float, F_olr: float, F_sct: float, T_surf: float) -> str:
    """Say why the column AGNI returned cannot set the energy balance.

    Where SOCRATES returns a non-finite flux, AGNI stores its fill value
    ``FILL_FINITE_FLUX`` in that entry instead, so a column can be finite and still
    hold no radiative transfer. The test applies to every solve, converged or not.

    Parameters
    ----------
    atmos : AGNI.atmosphere.Atmos_t
        Atmosphere struct after the solve.
    F_atm : float
        Net upward flux at the top [W m-2], before the ``prevent_warming`` limit.
    F_olr : float
        Upward longwave flux at the top [W m-2].
    F_sct : float
        Upward shortwave flux at the top [W m-2].
    T_surf : float
        Surface temperature of the column [K].

    Returns
    -------
    str
        Empty for a usable column; otherwise the reason, for the log.
    """
    values = {'F_atm': F_atm, 'F_olr': F_olr, 'F_sct': F_sct, 'T_surf': T_surf}
    bad = [key for key, val in values.items() if not np.isfinite(val)]
    if bad:
        return 'not finite: ' + ', '.join(bad)
    if T_surf <= 0.0:
        return f'T_surf {T_surf:g} K is not positive'
    if F_olr <= 0.0:
        return f'F_olr {F_olr:g} W m-2 is not positive'
    fill = float(jl.AGNI.energy.radtrans.FILL_FINITE_FLUX)
    n_lw = np.count_nonzero(np.asarray(atmos.band_u_lw)[0, :] == fill)
    n_sw = np.count_nonzero(np.asarray(atmos.band_u_sw)[0, :] == fill)
    if n_lw or n_sw:
        return (
            f'{n_lw} longwave and {n_sw} shortwave bands at the top hold the AGNI fill '
            f'value {fill:g} W m-2 of a non-finite SOCRATES flux'
        )
    return ''


def run_agni(
    atmos, loops_total: int, dirs: dict, config: Config, hf_row: dict, write_data: bool = True
):
    """Run AGNI atmosphere model.

    Calculates the temperature structure of the atmosphere and the fluxes, etc.
    Stores the new flux boundary condition to be provided to SPIDER.

    Parameters
    ----------
        atmos : AGNI.atmosphere.Atmos_t
            Atmosphere struct
        loops_total : int
            Model total loops counter.
        dirs : dict
            Dictionary containing paths to directories
        config : Config
            Configuration options and other variables
        hf_row : dict
            Dictionary containing simulation variables for current iteration
        write_data : bool, optional
            Whether to write AGNI output to NetCDF.

    Returns
    ----------
        atmos : AGNI.atmosphere.Atmos_t
            Atmosphere struct
        output : dict
            Output variables, as a dictionary
    """

    # Inform
    log.debug('Running AGNI...')

    # ---------------------------
    # Solve atmosphere
    # ---------------------------

    # False after a failed `_solve_energy`, and after a failed transparent search
    # under a skin from convection; every other solve counts as converged.
    agni_converged = True

    # Surface state for this iteration: a saturation skin is 'fixed' until a layer forms
    sol_type = agni_sol_type(config, hf_row)
    before = np.abs(np.array(atmos.flux_tot))  # W m-2
    flux_before = float(np.max(before, where=np.isfinite(before), initial=0.0))

    # Transparent case
    if bool(atmos.transparent):
        log.info('Using transparent solver')
        atmos.transspec_ref_p = float(atmos.p_boa)
        photosphere_setby = 'prs'  # set photosphere as surface pressure
        atmos, found = _solve_transparent(atmos, config, sol_type=sol_type)
        # AGNI takes its tolerance from the fluxes before the search
        found = found and bool(np.isfinite(before).all())
        if config.atmos_clim.surface_d == 'convection' and not found:
            agni_converged = False
            log.warning('AGNI found no surface temperature under the transparent atmosphere')

    # Opaque case
    else:
        # p_obs=None means photosphere set from optical depth
        if config.atmos_clim.p_obs is None:
            photosphere_setby = 'tau'
        else:
            atmos.transspec_ref_p = float(config.atmos_clim.p_obs * 1e5)  # converted to Pa
            photosphere_setby = 'prs'

        # full solver
        if config.atmos_clim.agni.solve_energy:
            log.info('Using nonlinear solver to conserve fluxes')
            atmos, agni_converged = _solve_energy(
                atmos, loops_total, dirs, config, sol_type=sol_type
            )

        # simplified T(p)
        else:
            log.info('Using prescribed temperature profile')
            atmos = _solve_once(atmos, config)
        _check_dense_gas(atmos, config, dirs)

    # Set default observed pressure
    atmos.transspec_p = atmos.transspec_ref_p

    # Calculate planet transit radius and other photospheric properties
    jl.AGNI.atmosphere.estimate_photosphere_b(atmos, setby=str(photosphere_setby))

    # Write output data
    if write_data:
        write_atmos_ncdf(atmos, dirs, hf_row['Time'])

    # Make plots
    if multiple(loops_total, config.params.out.plot_mod):
        cff = os.path.join(dirs['output/plots'], f'plot_cff.{config.params.out.plot_fmt}')
        jl.AGNI.plotting.plot_contfunc1(atmos, cff)

    # ---------------------------
    # Parse results
    # ---------------------------

    log.debug('Parse results')
    tot_flux = np.array(atmos.flux_tot)
    LW_flux_up = np.array(atmos.flux_u_lw)
    SW_flux_up = np.array(atmos.flux_u_sw)
    SW_flux_down = np.array(atmos.flux_d_sw)
    # Guard against zero instellation (nightside or F_ins=0), where there is no
    # downward shortwave flux to reflect and the albedo ratio is undefined.
    albedo = SW_flux_up[0] / SW_flux_down[0] if SW_flux_down[0] > 0.0 else 0.0
    if bool(atmos.transparent):
        R_obs = float(hf_row['R_int'])
        T_obs = float(atmos.tmp_surf)
        g_obs = float(hf_row['gravity'])
    else:
        R_obs = float(atmos.transspec_r)
        T_obs = float(atmos.transspec_tmp)
        g_obs = float(atmos.transspec_grav)

    # Print info to user
    if config.atmos_clim.agni.oceans:
        log.info('    oceans area frac   = %6.3f %%' % float(atmos.ocean_areacov * 100))
        log.info('    oceans max depth   = %6.3f km' % float(atmos.ocean_maxdepth / 1e3))
    log.info('    R_obs photosphere  = %6.1f km' % float(R_obs / 1e3))
    log.info('    Planet Bond albedo = %6.3f %%' % float(albedo * 100))

    # New flux from SOCRATES
    F_atm_new = tot_flux[0]
    nonphysical = nonphysical_column(
        atmos, F_atm_new, LW_flux_up[0], SW_flux_up[0], float(atmos.tmp_surf)
    )
    if nonphysical:
        log.warning('AGNI column cannot set the energy balance: %s', nonphysical)

    # Enforce positive limit on F_atm, if enabled
    if config.planet.prevent_warming:
        F_atm_lim = max(1e-8, F_atm_new)
    else:
        F_atm_lim = F_atm_new
    if not np.isclose(F_atm_lim, F_atm_new):
        log.warning('Change in F_atm [W m-2] limited in this step!')
        log.warning('    %g  ->  %g' % (F_atm_new, F_atm_lim))

    # p_xuv from R_xuv, clipping the radius before the pressure lookup
    if config.escape.xuv_defined_by_radius:
        r_xuv = clip_radius_to_hill(config, hf_row, float(hf_row['R_xuv']))  # m
        p_xuv = get_oarr_from_parr(atmos.r, atmos.p, r_xuv)[1] * 1e-5  # bar

    # R_xuv from p_xuv; a clipped radius moves the level, so the pressure is
    # re-read at the clipped radius to keep the level self-consistent
    else:
        p_xuv = hf_row['p_xuv']  # bar
        r_xuv = get_oarr_from_parr(atmos.p, atmos.r, p_xuv * 1e5)[1]  # m
        r_clip = clip_radius_to_hill(config, hf_row, r_xuv)
        if r_clip != r_xuv:
            r_xuv = r_clip
            p_xuv = get_oarr_from_parr(atmos.r, atmos.p, r_xuv)[1] * 1e-5  # bar

    # Temperature and gravity at the XUV level, from the cell-centre profiles.
    # The transparent solver updates only the surface scalars, so in that
    # branch the profiles hold the pre-solve guess and the surface values are
    # the solved ones, exactly as for the observed level above.
    if bool(atmos.transparent):
        t_xuv = float(atmos.tmp_surf)  # K
        g_xuv = float(hf_row['gravity'])  # m s-2
    else:
        t_xuv = get_oarr_from_parr(atmos.p, atmos.tmp, p_xuv * 1e5)[1]  # K
        g_xuv = get_oarr_from_parr(atmos.p, atmos.g, p_xuv * 1e5)[1]  # m s-2

    # Diagnostics surfaced into hf_row: median optical depth at TOA
    # and at the surface, plus the Ra_max and timescale ratios.
    tau_TOA, tau_surface = _summarise_tau_band(atmos)
    Ra_max, t_conv_over_t_rad = _summarise_diagnostics(atmos)

    # final things to store
    output = {}
    output['F_atm'] = F_atm_lim
    output['F_olr'] = LW_flux_up[0]
    output['F_sct'] = SW_flux_up[0]
    output['T_surf'] = float(atmos.tmp_surf)
    output['p_obs'] = float(atmos.transspec_p) / 1e5  # convert [Pa] to [bar]
    output['T_obs'] = T_obs
    output['R_obs'] = R_obs
    output['g_obs'] = g_obs
    output['albedo'] = albedo
    output['tau_atm_TOA'] = tau_TOA
    output['tau_atm_surface'] = tau_surface
    output['atm_Ra_max'] = Ra_max
    output['atm_t_conv_over_t_rad'] = t_conv_over_t_rad
    # Transient-only flag (not persisted to helpfile). The main coupling loop
    # uses it to detect AGNI deadlocks (see proteus.py).
    output['agni_converged'] = bool(agni_converged)
    output['skin_balance'] = _skin_balance(  # not in the helpfile
        tot_flux, bool(atmos.transparent), config, flux_before
    )
    # Transient: why the column cannot set the energy balance, '' when it can.
    output['atm_nonphysical'] = nonphysical
    output['p_xuv'] = p_xuv  # Pressure at Rxuv   [bars]
    output['R_xuv'] = r_xuv  # Radius at Pxuv     [m]
    output['T_xuv'] = float(t_xuv)  # Temperature at Pxuv [K]
    output['g_xuv'] = float(g_xuv)  # Gravity at Pxuv    [m s-2]
    output['ocean_areacov'] = float(atmos.ocean_areacov)
    output['ocean_maxdepth'] = float(atmos.ocean_maxdepth)
    output['P_surf_clim'] = float(atmos.p_boa) / 1e5  # Calculated Psurf [bar]
    shell = agni_mass_factor(
        atmos,
        hf_row,
        solved=agni_converged and not nonphysical,
        coupled=not flat_layer_reason(config),
    )
    if shell is not None:  # else the row keeps the factor of the last converged column
        output['atm_mass_factor'], output['atm_extended'] = shell
    output['longitude'] = float(atmos.col_lon)
    output['latitude'] = float(atmos.col_lat)

    for g in gas_list:
        if g in list(atmos.gas_names):
            output[g + '_ocean'] = float(atmos.ocean_tot[g])
        else:
            output[g + '_ocean'] = 0.0

    # set composition at xuv
    for g in gas_list:
        if g in atmos.gas_vmr:
            _, x_xuv = get_oarr_from_parr(atmos.p, atmos.gas_vmr[g], p_xuv * 1e5)
            hf_row[g + '_vmr_xuv'] = x_xuv
        else:
            hf_row[g + '_vmr_xuv'] = 0.0

    # Last, because the slope evaluates the column again at other temperatures
    if config.interior_energetics.surface_flux_law == 'follow':
        output['F_atm_slope'] = solved_flux_slope(atmos, config, hf_row, output)
        output['F_atm_T_magma'] = float(hf_row['T_magma'])

    return atmos, output
