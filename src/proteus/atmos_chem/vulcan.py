# Run VULCAN chemical kinetics module
from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import netCDF4 as nc
import numpy as np

# Import PROTEUS
from proteus.atmos_chem.common import chem_csv_name, escape_atom_fluxes, snapshot_star_file
from proteus.atmos_chem.vulcan_agni import VULCAN_TMP_FLOOR
from proteus.atmos_chem.vulcan_network import CHEM_SUFFIX, NETWORK_FILES
from proteus.atmos_clim.common import read_atmosphere_data
from proteus.star.wrapper import flux_weighted_distance, scale_spectrum_to_stellar_surface
from proteus.utils.constants import (
    AU,
    CHEM_CONDENSATE_DENSITY,
    R_sun,
    vol_list,
)
from proteus.utils.helper import (
    format_subyear_time,
    list_snapshot_times,
    mol_to_ele,
)

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# Smallest initial mixing ratio of an escaping atom: about 1e4 cm-3 in a top layer of
# 1e14 cm-3, far above VULCAN's absolute tolerance, so the sink starts on a non-zero amount
ESCAPE_ATOM_VMR_MIN = 1e-10

# Gases outside the network that together exceed this surface mixing ratio trigger a warning
NETWORK_DROPPED_VMR_WARN = 0.01

# A gas rained out in AGNI when (top / lowest layer) of its mixing ratio is below this fraction
# of the same ratio of a dry gas
RAINED_OUT_FRACTION = 0.99


def network_condensation(network_path: str) -> dict[str, str]:
    """Condensation reactions of a VULCAN chemical network file.

    Reads the reactions listed after the `# condensation` header, as VULCAN
    does, up to the next reaction-type header.

    Returns
    ----------
    pairs : dict
        Condensate species name, keyed by the name of the gas that condenses.
    """
    pairs = {}
    in_section = False
    with open(network_path) as hdl:
        for line in hdl:
            if line.startswith('#'):
                if line.startswith('# condensation'):
                    in_section = True
                elif line.startswith(('# radiative', '# photo', '# ionisation')):
                    in_section = False
                continue
            if in_section and '[' in line:
                reaction = line.partition('[')[-1].rpartition(']')[0]
                gas, _, product = reaction.partition('->')
                pairs[gas.strip()] = product.strip()
    return pairs


def _write_boundary_file(fpath: str, fixed_vmr: dict) -> None:
    """Write a VULCAN boundary-condition file.

    Each row is: species, flux (cm-2 s-1), deposition velocity (cm s-1) and
    fixed volume mixing ratio, the columns VULCAN reads from `bot_BC_flux_file`.
    Fluxes and deposition velocities are zero; only the fixed mixing ratios
    (dimensionless) in `fixed_vmr` are prescribed.
    """
    with open(fpath, 'w') as hdl:
        hdl.write('# species  flux(cm-2 s-1)  vdep(cm s-1)  fixed_vmr\n')
        for gas, vmr in fixed_vmr.items():
            hdl.write(f'{gas}  0.0  0.0  {vmr:.8e}\n')


def _write_top_flux_file(fpath: str, escape_flux: dict) -> None:
    """Write a VULCAN top boundary file of constant escape fluxes.

    Each row is a species and its flux [cm-2 s-1], the columns VULCAN reads from
    `top_BC_flux_file`. VULCAN counts a negative flux as outflow, so each escape flux
    in `escape_flux`, given as a positive magnitude, is written with a minus sign.
    """
    with open(fpath, 'w') as hdl:
        hdl.write('# species  flux(cm-2 s-1); negative is outflow\n')
        for gas, flux in escape_flux.items():
            hdl.write(f'{gas}  {-flux:.8e}\n')


def read_vulcan_netcdf(fpath: str) -> dict:
    """Read the result of a VULCAN run from its NetCDF output file.

    Values are in the CGS units VULCAN writes: pressure in dyn cm-2, height in
    cm, Kzz in cm2 s-1. Arrays are ordered from the bottom of the column up.

    Parameters
    ----------
    fpath : str
        Path to a ``*_chem.nc`` file written by VULCAN.

    Returns
    -------
    dict
        'p' and 'tmp' at layer centres [nz], 'pl', 'zl' and 'Kzz' at the
        interfaces [nz+1] (Kzz is defined only on the nz-1 interior ones, and
        NaN at the bottom and top), 'species' (list of str) and 'x_gas',
        the volume mixing ratios [nz, number of species]. 'end_case' and
        'termination' say how the run ended (None where the file does not say).
        'atom_loss' is the relative change of the atoms of each element in the column.
    """
    with nc.Dataset(fpath) as ds:
        out = {}
        for key in ('p', 'pl', 'tmp', 'zl', 'Kzz', 'x_gas'):
            out[key] = np.ma.filled(ds.variables[key][:].astype(float), np.nan)
        out['species'] = [str(sp) for sp in ds.variables['species'][:]]
        out['end_case'] = int(ds.end_case) if 'end_case' in ds.ncattrs() else None
        out['termination'] = str(getattr(ds, 'termination', ''))
        out['atom_loss'] = {}
        if 'atom_loss' in ds.variables:
            out['atom_loss'] = dict(zip(ds['atom'][:], map(float, ds['atom_loss'][:])))
    return out


def _set_escape_top_bc(config: Config, hf_row: dict, ele_arr: list, fpath: str) -> None:
    """Write the PROTEUS escape rates of the network elements as atom fluxes at the top.

    The flux of each element is `escape_atom_fluxes`; it leaves VULCAN's top layer as the
    atom of that element.
    """
    escape_flux = escape_atom_fluxes(hf_row, ele_arr)
    _write_top_flux_file(fpath, escape_flux)
    if not any(escape_flux.values()):
        log.warning('escape_bc = true, but every escape rate is zero')
        return
    for e, flux in escape_flux.items():
        log.info(f'    escape top boundary: {e} {flux:.3e} cm-2 s-1')
    if not config.atmos_chem.photo_on:
        log.warning(
            'Escape top boundary without photochemistry: atoms form slowly in the top '
            'layer, so VULCAN may struggle to supply the escape fluxes'
        )


def _warn_dropped_gases(surface: dict, ele_arr: list, network: str) -> None:
    """Warn when the gases outside the chemical network are a major part of the atmosphere.

    VULCAN renormalises the gases it keeps, so leaving out a major gas changes the mean
    molar mass of its column, and with it the scale height and the height grid; with a
    light remainder on a small planet the grid may not exist at all.

    Parameters
    ----------
    surface : dict
        Surface volume mixing ratio [1] of each volatile.
    ele_arr : list
        Elements of the network.
    network : str
        Name of the network.
    """
    dropped = {g: x for g, x in surface.items() if x > 0 and set(mol_to_ele(g)) - set(ele_arr)}
    total = sum(dropped.values())
    if total <= NETWORK_DROPPED_VMR_WARN:
        return
    major = sorted(
        (g for g in dropped if dropped[g] >= 0.01 * total), key=lambda g: -dropped[g]
    )
    log.warning(
        f'{100 * total:.1f}% of the atmosphere ('
        + ', '.join(f'{g} {dropped[g]:.2g}' for g in major)
        + f') is outside the {network} network and left out of VULCAN'
    )


def _warn_unsettled_gases(state, result: dict) -> None:
    """Name the gases that still changed late in a run, the largest change first.

    A gas counts when, in 1 layer or more, its largest mixing ratio in the last half of the
    chemistry time is above 1e-12 and more than 2 times its smallest. The absence of this
    warning does not show a steady state: long steps can hold a gas at a false one.

    Parameters
    ----------
    state : vulcan.store.Variables or None
        Final state with `t_time` [s] and `y_time` [cm-3] (step, layer, species), if returned.
    result : dict
        'p' [dyn cm-2] and 'species' of the same run, from `read_vulcan_netcdf`.
    """
    if state is None:
        return
    times = np.asarray(state.t_time)
    first = np.searchsorted(times, 0.5 * times.max(initial=0.0))  # the times increase
    late = np.asarray(state.y_time[first:])
    if len(late) < 4:
        return
    gases = {gas: i for i, gas in enumerate(result['species']) if '_' not in gas}
    total = sum(late[:, :, i] for i in gases.values())
    changed = []
    for gas, i in gases.items():
        vmr = late[:, :, i] / total
        high, low = np.fmax.reduce(vmr), np.fmin.reduce(vmr)  # leaves out a step with NaN
        layers = (high > 1e-12) & (high > 2 * low)
        if layers.any():
            p = result['p'][layers] / 1e3  # mbar
            name = f'{gas} ({p.max():.3g} to {p.min():.3g} mbar)'
            changed.append((min(low[layers] / high[layers]), name))
    if changed:
        log.warning(
            f'{", ".join(name for _, name in sorted(changed))} still changed by more than a '
            'factor of 2 in the last half of the chemistry time. Do not use their last values'
        )


def rained_out_gases(atmos: dict, ele_arr: list) -> list[str]:
    """Gases of the network that AGNI rained out of an atmosphere snapshot.

    AGNI starts with each gas well mixed. Where a gas condenses, AGNI lowers it to saturation,
    also in the layers above (cold trap), and scales all dry gases up by 1 common factor. So
    the top to lowest layer ratio of a rained out gas is below that of a dry gas. The top layer
    is used because rain that evaporates changes only layers below its cloud. A gas that
    condensed only in the lowest layer stays well mixed and can be missing. Not valid for a
    snapshot made with `atmos_clim.agni.chemistry = 'eq'`, where reactions change the mixing
    ratios too.

    Parameters
    ----------
    atmos : dict
        Snapshot with the layer pressures 'p' [Pa] and '<gas>_vmr' [mol mol-1], in any order.
    ele_arr : list
        Elements of the network.

    Returns
    -------
    list of str
        Names of the gases, sorted.
    """
    top, bottom = np.argmin(atmos['p']), np.argmax(atmos['p'])
    top_ratio = {
        key.removesuffix('_vmr'): vmr[top] / vmr[bottom]
        for key, vmr in atmos.items()
        if key.endswith('_vmr') and vmr[bottom] > 0
    }
    dry_ratio = max([1.0, *top_ratio.values()])  # a dry gas never loses towards the top
    return sorted(
        gas
        for gas, ratio in top_ratio.items()
        if set(mol_to_ele(gas)) <= set(ele_arr) and ratio < RAINED_OUT_FRACTION * dry_ratio
    )


def _rain_mark(config: Config, atmos: dict, ele_arr: list, year: float) -> str:
    """Value of the result attribute `agni_rained_out`; warns when it names a gas.

    The snapshot does not say whether AGNI computed equilibrium chemistry, so this takes the
    setting of `config`, the configuration of the postprocessing.
    """
    if config.atmos_clim.agni.chemistry == 'eq':
        return 'unknown'
    gases = ', '.join(rained_out_gases(atmos, ele_arr))
    if not gases:
        return 'none'
    log.warning(
        f'AGNI rained out {gases} at t={year:.3e} yr. VULCAN can mix it up again: do not use it, '
        'or the gases it makes, above the cold layer'
    )
    return gases


def network_settings(config: Config) -> tuple[str, list, list, list] | None:
    """VULCAN network file and species lists for `atmos_chem.vulcan.network`.

    Returns
    ----------
    settings : tuple or None
        Network file name, elements of the network, species to plot and
        scattering species. None if VULCAN has no such network.
    """
    network, photo_on = config.atmos_chem.vulcan.network, config.atmos_chem.photo_on
    network_file = NETWORK_FILES.get((network, photo_on))
    if network_file is None:
        log.error(f"VULCAN has no network '{network}' with photo_on = {photo_on}")
        return None

    match network:
        case 'CHO':
            ele_arr = ['H', 'O', 'C']
            plt_arr = ['H2', 'H', 'H2O', 'CH4', 'CO', 'CO2', 'C2H2']
            sct_arr = ['H2', 'O2', 'CO2']

        case 'NCHO':
            plt_arr = ['H2', 'H', 'H2O', 'CH4', 'CO', 'CO2', 'C2H2', 'NH3', 'N2']
            sct_arr = ['H2', 'O2', 'N2', 'CO2']
            ele_arr = ['H', 'O', 'C', 'N']

        case _:  # SNCHO and SNCHO_2024
            plt_arr = [
                'H2',
                'H',
                'H2O',
                'CH4',
                'CO',
                'CO2',
                'C2H2',
                'NH3',
                'SO2',
                'H2S',
                'S2',
                'S8',
            ]
            sct_arr = ['H2', 'O2', 'N2', 'CO2']
            ele_arr = ['H', 'O', 'C', 'N', 'S']

    return network_file, ele_arr, plt_arr, sct_arr


def _network_path(network_file: str) -> str:
    """Path of a network file in VULCAN's thermo folder; FileNotFoundError if absent."""
    import vulcan

    path = os.path.join(vulcan.paths.THERMO_DIR, network_file)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f'VULCAN network file not found: {path}. VULCAN reads its data from its '
            'git clone; install it with tools/get_vulcan.sh.'
        )
    return path


def compile_network(config: Config) -> str:
    """Compile the network of `config` for the VULCAN runs.

    VULCAN writes the compiled network into one file of its install and renumbers the
    network file in place, so runs that compile at the same time can corrupt both.
    `proteus offchem --grid` compiles once here, then runs its cases without compiling.
    """
    import vulcan
    from vulcan.make_chem_funs import make_all

    network_file = network_settings(config)[0]
    vcfg = vulcan.Config()
    vcfg.network = _network_path(network_file)
    vcfg.use_photo = config.atmos_chem.photo_on
    make_all(vcfg)
    return network_file


def _write_ini_table(
    fpath: str,
    pco: np.ndarray,
    p_src: np.ndarray,
    vmr_src: dict,
    vmr_min: dict | None = None,
) -> None:
    """Write initial mixing ratios as a VULCAN `table` file on VULCAN's own grid.

    VULCAN reads the rows by index, from the bottom of the column up, so the
    mixing ratios are interpolated in log pressure onto `pco` and written in
    that order. Outside the source range the end values are held constant.
    Linear interpolation keeps the sum of the mixing ratios on each row; a floor
    from `vmr_min` raises it by at most the sum of the floors.

    Parameters
    ----------
    fpath : str
        Path of the file to write.
    pco : np.ndarray
        VULCAN layer-centre pressures [dyn cm-2], from the bottom up.
    p_src : np.ndarray
        Pressures of the source profile, in the same unit as `pco`, in any order.
    vmr_src : dict
        Volume mixing ratio arrays on `p_src`, keyed by species name.
    vmr_min : dict, optional
        Smallest volume mixing ratio of each listed species on every row; a species
        missing from `vmr_src` is added as a column at that value.
    """
    order = np.argsort(p_src)
    logp_src = np.log10(np.asarray(p_src, dtype=float)[order])
    logp_tgt = np.log10(pco)
    rows = {
        gas: np.interp(logp_tgt, logp_src, np.asarray(vmr, dtype=float)[order])
        for gas, vmr in vmr_src.items()
    }
    for gas, low in (vmr_min or {}).items():
        rows[gas] = np.maximum(rows.get(gas, 0.0), low) * np.ones(len(pco))
    cols = [np.asarray(pco, dtype=float), *rows.values()]
    header = '#Input composition arrays\nPressure' + ''.join('\t' + gas for gas in rows)
    np.savetxt(fpath, np.array(cols).T, delimiter='\t', comments='', header=header)


def _find_previous_chem(data_dir: str, year: float) -> str | None:
    """Path of the latest ``<time>_chem.nc`` in `data_dir` earlier than `year` [yr], or None."""
    earlier = [t for t in list_snapshot_times(data_dir, '_chem.nc') if t < year]
    if not earlier:
        return None
    return os.path.join(data_dir, format_subyear_time(earlier[-1]) + '_chem.nc')


def _write_result_csv(csv_file: str, result: dict) -> None:
    """Write a VULCAN result read from NetCDF as the PROTEUS chemistry CSV.

    Columns: temperature `tmp` [K], pressure `p` [Pa] and height `z` [m] of the
    layers, `Kzz` [cm2 s-1], then the mixing ratio of each gas. Rows go from the
    top of the column down, as in AGNI.
    """
    cols = {}
    cols['tmp'] = result['tmp']
    cols['p'] = result['p'] / 10  # dyn cm-2 to Pa
    cols['z'] = result['zl'][:-1] / 100  # bottom interface of each layer, cm to m
    kzz = result['Kzz'][1:-1]  # defined on the interior interfaces only
    cols['Kzz'] = np.insert(kzz, 0, kzz[0])
    for i, gas in enumerate(result['species']):
        if '_' not in gas:  # condensates and excited states carry an underscore
            cols[gas] = result['x_gas'][:, i]

    header = ''.join(str(key).ljust(14, ' ') + '\t' for key in cols)
    arr = np.array(list(cols.values())).T[::-1]
    np.savetxt(csv_file, arr, delimiter='\t', fmt='%.8e', header=header, comments='')


def run_vulcan(
    dirs: dict, config: Config, hf_row: dict, *, network_compiled: bool = False
) -> bool:
    """
    Run VULCAN chemical kinetics on the atmosphere snapshot at hf_row['Time'].

    VULCAN writes its result as NetCDF only (no pickle), which is moved to
    ``data/<time>_chem.nc``. PROTEUS reads it back and writes
    ``offchem/vulcan_<time>.csv``. The time [yr] is in the sub-year form of
    `format_subyear_time`. VULCAN also draws ``offchem/mix.*`` and
    ``offchem/evo.*`` for each run, which the next run overwrites.

    Parameters
    ----------
    dirs : dict
        Dictionary of directories.
    config : Config
        Configuration object.
    hf_row : dict
        Helpfile row at the snapshot time.
    network_compiled : bool
        Whether an earlier run of this sequence has compiled the chemical
        network already. If not, it is compiled (with `atmos_chem.vulcan.make_funs`).

    Returns
    ----------
    success : bool
        Did VULCAN run successfully?

    Raises
    ------
    FileNotFoundError
        The network file is not in VULCAN's thermo folder (a VULCAN without its clone).
    """

    # Imported here, so that reading VULCAN output does not need the package
    import vulcan

    log.debug(f'Using VULCAN from: {vulcan.__file__}')
    log.debug(f'    version {vulcan.__version__}')

    success = True

    # ------------------------------------------------------------
    # CONFIGURATION
    # ------------------------------------------------------------

    if config.atmos_clim.module != 'agni':
        log.warning('VULCAN chemistry only supported with AGNI')
        return False

    os.makedirs(dirs['output/offchem'], exist_ok=True)

    # ------------------------------------------------------------
    # READ DATA FROM PROTEUS RUN
    # ------------------------------------------------------------

    year = float(hf_row['Time'])
    log.info('Running VULCAN chemistry (target t=%.3e yr)' % year)
    vulcan_stem = f'vulcan_{format_subyear_time(year)}'
    vulcan_csv = chem_csv_name('vulcan', year)
    vulcan_cdf_dst = os.path.join(
        dirs['output'], 'data', format_subyear_time(year) + CHEM_SUFFIX
    )
    log.debug(
        'VULCAN at t=%.3e yr writes %s and offchem/%s'
        % (year, os.path.basename(vulcan_cdf_dst), vulcan_csv)
    )

    # Read the atmosphere snapshot; 'p' replaces the combined grid with the
    # layer-centre pressures, on which the mixing ratios are defined
    extra_keys = ['p', 'pl', 'tmpl', 'x_gas', 'Kzz']
    atmos = read_atmosphere_data(dirs['output'], [year], extra_keys=extra_keys)
    if atmos is None:
        log.warning('Atmosphere NetCDF t=%.3e yr could not be read; skipping chemistry' % year)
        return False
    atmos = atmos[0]  # Get the single snapshot from the list

    # ------------------------------------------------------------
    # WRITE VULCAN INPUT FILES
    # ------------------------------------------------------------

    # Output folder
    vulcan_out = dirs['output/offchem']
    vulcan_plt = os.path.join(dirs['output/offchem'], '')  # VULCAN appends file names
    log.debug('Writing VULCAN input data')

    # The stellar spectrum the climate of this snapshot used
    sflux_fpath = snapshot_star_file(dirs['output'], year)
    log.debug('Stellar spectrum: %s' % sflux_fpath)

    # Read spectrum and scale to surface of the star
    sflux_data = np.loadtxt(sflux_fpath, skiprows=1).T
    star_wl = np.array(sflux_data[0])
    star_fl = scale_spectrum_to_stellar_surface(
        sflux_data[1], flux_weighted_distance(hf_row), hf_row['R_star']
    )

    # Remove small values
    star_wl = star_wl[star_fl > config.atmos_chem.vulcan.clip_fl]
    star_fl = star_fl[star_fl > config.atmos_chem.vulcan.clip_fl]

    # Write spectrum
    star_write = os.path.join(dirs['output/offchem'], 'star.dat')
    np.savetxt(
        star_write,
        np.array([star_wl, star_fl]).T,
        header='# WL(nm)    Flux(ergs/cm**2/s/nm)',
        fmt=['%.4f', '%.4e'],
    )

    # Get TP profile
    p_arr = np.array(atmos['pl']) * 10.0  # dyne/cm^2
    t_arr = np.clip(atmos['tmpl'], a_min=VULCAN_TMP_FLOOR, a_max=None)

    # Get Kzz profile
    k_arr = np.array(atmos['Kzz']) * 1e4  # cm^2/s

    # Write TPK profile
    header = '#(dyne/cm2)\t(K)\t(cm2/s)\n'
    header += 'Pressure\tTemp\tKzz'
    prof_write = os.path.join(dirs['output/offchem'], 'profile.dat')
    np.savetxt(
        prof_write,
        np.array([p_arr[::-1], t_arr[::-1], k_arr[::-1]]).T,
        delimiter='\t',
        header=header,
        comments='',
        fmt='%1.5e',
    )

    # VULCAN grid: level edges 'pl', not cell centres 'p', so the column is not cut by half a cell
    P_b = float(np.amax(atmos['pl'])) * 10  # convert Pa to dyne/cm^2
    P_t = float(np.amin(atmos['pl'])) * 10
    pco = np.logspace(np.log10(P_b), np.log10(P_t), len(p_arr))  # as VULCAN builds it

    # Determine network and species of interest
    settings = network_settings(config)
    if settings is None:
        return False
    network_file, ele_arr, plt_arr, sct_arr = settings

    rained_out = _rain_mark(config, atmos, ele_arr, year)

    # Escaping atoms start above zero, so that the top boundary sink has gas to remove
    atom_min = None
    if config.atmos_chem.vulcan.escape_bc:
        atom_min = {e: ESCAPE_ATOM_VMR_MIN for e in ele_arr}

    # Write initial mixing ratios on the VULCAN grid
    vmr_write = os.path.join(dirs['output/offchem'], 'vmrs.dat')
    ini_mix = config.atmos_chem.vulcan.ini_mix
    prev_chem = None
    if ini_mix == 'previous':
        prev_chem = _find_previous_chem(os.path.join(dirs['output'], 'data'), year)
        if prev_chem is None:
            log.debug('No earlier chemistry result; initialising from the climate profile')
    if prev_chem is not None:
        log.debug(f'Initialising from the earlier chemistry result {prev_chem}')
        prev = read_vulcan_netcdf(prev_chem)
        vmr_src = {gas: prev['x_gas'][:, i] for i, gas in enumerate(prev['species'])}
        _write_ini_table(vmr_write, pco, prev['p'], vmr_src, atom_min)
    else:
        vmr_src = {k.split('_')[0]: atmos[k] for k in atmos.keys() if '_vmr' in k}
        _write_ini_table(vmr_write, pco, np.array(atmos['p']) * 10.0, vmr_src, atom_min)

    # ------------------------------------------------------------
    # CREATE VULCAN CONFIG
    # ------------------------------------------------------------

    # Base config
    log.debug('Creating VULCAN config')
    vcfg = vulcan.Config()

    log.info(f"    using '{network_file}' network")
    vcfg.network = _network_path(network_file)
    vcfg.atom_list = ele_arr
    vcfg.use_photo = config.atmos_chem.photo_on
    vcfg.use_ion = False
    vcfg.use_lowT_limit_rates = False
    vcfg.remove_list = []  # reactions switched off, none

    # Parse atmospheric composition into string, work out background gas
    backs = {'H2': 0.0, 'N2': 0.0, 'O2': 0.0, 'CO2': 0.0}
    vcfg.const_mix = {}
    for gas in vol_list:
        # set potential background gases, also from outside the network
        vmr = hf_row[gas + '_vmr']
        if gas in backs.keys():
            backs[gas] = vmr

        # drop gases not in the network
        if len(set(mol_to_ele(gas).keys()) - set(ele_arr)) > 0:
            continue

        # set constant mixing ratio and bottom BC if above the threshold
        if vmr > config.atmos_chem.vulcan.clip_vmr:
            vcfg.const_mix[gas] = vmr

    _warn_dropped_gases(
        {gas: hf_row[gas + '_vmr'] for gas in vol_list},
        ele_arr,
        config.atmos_chem.vulcan.network,
    )

    # Translate initial composition to VULCAN's string
    if ini_mix == 'outgas':
        vcfg.ini_mix = 'const_mix'
    else:
        vcfg.ini_mix = 'table'
    vcfg.vul_ini = vmr_write
    vcfg.scat_sp = sct_arr
    vcfg.T_cross_sp = []

    # Elemental abundances (VULCAN defaults), read only with ini_mix 'eq' or 'const_lowt';
    # use_solar is off, so those modes take these values instead of VULCAN's solar table.
    vcfg.use_solar = False
    vcfg.fastchem_met_scale = 1.0
    vcfg.O_H = 5.37e-4
    vcfg.C_H = 2.95e-4
    vcfg.N_H = 7.08e-5
    vcfg.S_H = 1.41e-5
    vcfg.He_H = 0.0838

    # Surface boundary condition; a copy, because VULCAN can add species to this dict
    vcfg.use_botflux = False
    if config.atmos_chem.vulcan.fix_surf:
        vcfg.use_fix_sp_bot = dict(vcfg.const_mix)
    else:
        vcfg.use_fix_sp_bot = {}
    vcfg.bot_BC_flux_file = os.path.join(vulcan_out, 'bc_bot.dat')
    _write_boundary_file(vcfg.bot_BC_flux_file, dict(vcfg.const_mix))

    # TOA boundary condition
    vcfg.top_BC_flux_file = os.path.join(vulcan_out, 'bc_top.dat')
    if config.atmos_chem.vulcan.escape_bc:
        _set_escape_top_bc(config, hf_row, ele_arr, vcfg.top_BC_flux_file)
        vcfg.use_topflux = True
        # 'outgas' starts from const_mix; seeded after the bottom boundary copied it
        if vcfg.ini_mix == 'const_mix':
            for e, low in atom_min.items():
                vcfg.const_mix[e] = max(vcfg.const_mix.get(e, 0.0), low)
    else:
        vcfg.use_topflux = False
        _write_boundary_file(vcfg.top_BC_flux_file, dict(vcfg.const_mix))
    vcfg.diff_esc = []  # species for diffusion-limit escape at TOA
    vcfg.max_flux = 1e90  # cap on diffusion-limited escape flux (cm-2 s-1)

    # Set background gas
    vcfg.atm_base = max(backs, key=backs.get)
    log.info(f"    background gas is '{vcfg.atm_base}'")

    # TP profile.
    vcfg.nz = len(p_arr)
    vcfg.P_b = P_b
    vcfg.P_t = P_t
    vcfg.atm_type = 'file'
    vcfg.atm_file = prof_write
    vcfg.para_anaTP = [120.0, 1500.0, 0.1, 0.02, 1.0, 1.0]  # unused with atm_type 'file'
    vcfg.Tiso = hf_row['T_surf']  # unused with atm_type 'file'
    vcfg.rocky = True
    vcfg.Rp = hf_row['R_int'] * 100.0  # Planetary radius (cm)
    vcfg.gs = hf_row['gravity'] * 100  # surface gravity (cm/s^2)

    # Spectrum
    vcfg.sflux_file = star_write
    vcfg.r_star = hf_row['R_star'] / R_sun  # stellar radius (R_sun)
    vcfg.orbit_radius = flux_weighted_distance(hf_row) / AU  # same distance as star.dat [AU]
    vcfg.sl_angle = config.orbit.zenith_angle * np.pi / 180.0  # the zenith angle
    vcfg.f_diurnal = config.orbit.s0_factor

    # Photochemistry: Eddington coefficient, wavelength bins (nm), flux update frequency
    vcfg.edd = 0.5
    vcfg.dbin1 = 0.1
    vcfg.dbin2 = 2.0
    vcfg.dbin_12trans = 240.0
    vcfg.ini_update_photo_frq = 100
    vcfg.final_update_photo_frq = 5

    # Mixing processes
    vcfg.update_frq = 50  # frequency for updating dz and dzi due to change of mu
    vcfg.use_moldiff = config.atmos_chem.moldiff_on
    vcfg.use_vm_mol = config.atmos_chem.vulcan.use_vm_mol
    vcfg.use_vz = config.atmos_chem.vulcan.use_vz
    vcfg.vz_prof = 'const'  # Options: 'const' or 'file'
    vcfg.const_vz = config.atmos_chem.updraft_const  # (cm/s)
    vcfg.use_Kzz = config.atmos_chem.Kzz_on
    coupled = config.atmos_chem.vulcan.couple_agni
    if config.atmos_chem.Kzz_const is not None:
        vcfg.Kzz_prof = 'const'
        vcfg.const_Kzz = config.atmos_chem.Kzz_const
    elif coupled:
        vcfg.Kzz_prof = 'climate'  # from AGNI at each climate update
        vcfg.const_Kzz = 1e5  # unused
    else:
        # if None, will get Kzz from profile
        vcfg.Kzz_prof = 'file'
        vcfg.const_Kzz = 1e5  # <- dummy value, will be replaced when VULCAN is run
    vcfg.K_max = 1e5  # only read with Kzz_prof 'Pfunc'
    vcfg.K_p_lev = 0.1  # only read with Kzz_prof 'Pfunc'

    # Condensation of every gas in the network that VULCAN can condense
    vcfg.use_condense = config.atmos_chem.vulcan.use_condense
    vcfg.use_settling = config.atmos_chem.vulcan.use_settling
    conden = {}
    if vcfg.use_condense:
        conden = {
            gas: product
            for gas, product in network_condensation(vcfg.network).items()
            if gas in CHEM_CONDENSATE_DENSITY
        }
        if not conden:
            log.warning(f"Network '{network_file}' has no condensation VULCAN supports")
    elif vcfg.use_settling:
        log.warning('VULCAN settling has no effect without condensation')
    vcfg.start_conden_time = 1e10  # model time [s]
    vcfg.stop_conden_time = 1e10
    if conden:
        log.info(
            f'    VULCAN condenses {", ".join(conden)} from a model time of '
            f'{vcfg.start_conden_time:.0e} s on; the evolution does not see this'
        )
    vcfg.condense_sp = list(conden.keys())
    vcfg.non_gas_sp = list(conden.values())
    vcfg.r_p = {conden[gas]: config.atmos_chem.vulcan.r_p for gas in conden}  # (cm)
    vcfg.rho_p = {conden[gas]: CHEM_CONDENSATE_DENSITY[gas] for gas in conden}  # (g cm-3)
    vcfg.use_relax = []  # VULCAN reads these two with condensation, its Config omits them
    vcfg.use_ini_cold_trap = False
    vcfg.fix_species = []
    vcfg.fix_species_from_coldtrap_lev = False
    vcfg.humidity = 1.0

    # Convergence
    vcfg.st_factor = config.atmos_chem.vulcan.st_factor
    vcfg.conv_step = config.atmos_chem.vulcan.conv_step
    vcfg.yconv_cri = config.atmos_chem.vulcan.yconv_cri  # check steady-state
    vcfg.slope_cri = config.atmos_chem.vulcan.slope_cri  # check steady-state
    vcfg.yconv_min = config.atmos_chem.vulcan.yconv_min
    vcfg.conver_ignore = []

    # Time-stepping
    vcfg.trun_min = 1e2
    vcfg.runtime = config.atmos_chem.vulcan.runtime  # (s)
    vcfg.use_print_prog = True
    vcfg.use_print_delta = False
    vcfg.print_prog_num = 100  # print the progress every x steps
    vcfg.dttry = config.atmos_chem.vulcan.dttry  # (s)
    vcfg.dt_min = config.atmos_chem.vulcan.dt_min  # (s)
    vcfg.dt_max = vcfg.runtime * 1e-4
    if coupled:
        # VULCAN 26.12.02 with moldiff_on loses H at 3e-17 of the column per second, and each
        # climate update adds at least count_min steps, so long steps empty the column
        vcfg.dt_max = min(vcfg.dt_max, 1e11)
    vcfg.dt_var_max = 2.0
    vcfg.dt_var_min = 0.5
    vcfg.count_min = 120
    vcfg.count_max = int(3e4)
    vcfg.atol = config.atmos_chem.vulcan.atol  # number density (cm-3)
    vcfg.mtol = config.atmos_chem.vulcan.mtol
    vcfg.mtol_conv = config.atmos_chem.vulcan.mtol_conv
    vcfg.flux_atol = config.atmos_chem.vulcan.flux_atol  # actinic flux (photons cm-2 s-1 nm-1)
    vcfg.rtol = config.atmos_chem.vulcan.rtol  # relative tolerance for adjusting the stepsize
    vcfg.post_conden_rtol = config.atmos_chem.vulcan.post_conden_rtol
    vcfg.rtol_min = 0.02
    vcfg.rtol_max = 2.5
    vcfg.use_adapt_rtol = True
    vcfg.pos_cut = 0
    vcfg.nega_cut = -1.0
    vcfg.loss_eps = 1e-1
    vcfg.flux_cri = 0.1

    # Climate coupling, through the PROTEUS AGNI setup (SnapshotClimate) when couple_agni.
    # The settings for VULCAN's own AGNI hook follow the PROTEUS config, and are unused.
    vcfg.agni_call_frq = config.atmos_chem.vulcan.agni_call_frq if coupled else 0
    vcfg.agni_T_rtol = config.atmos_chem.vulcan.agni_T_rtol
    vcfg.agni_max_calls = config.atmos_chem.vulcan.agni_max_calls
    vcfg.agni_dir = dirs.get('agni', '')
    vcfg.agni_sol_type = int(config.atmos_clim.surf_state_int)
    vcfg.agni_flux_int = 0.0
    vcfg.spectral_file = 'greygas'
    vcfg.use_rayleigh = config.atmos_clim.rayleigh
    vcfg.surf_albedo = config.atmos_clim.surf_greyalbedo
    vcfg.Tsurf_guess = float(hf_row['T_surf'])
    vcfg.agni_atol = config.atmos_clim.agni.solution_atol
    vcfg.agni_rtol = config.atmos_clim.agni.solution_rtol
    vcfg.agni_nlev = config.atmos_clim.num_levels
    vcfg.solve_rce = config.atmos_clim.agni.solve_energy

    # Folders and output; PROTEUS reads back the NetCDF file
    vcfg.log_level = config.params.out.logging
    vcfg.clean_output = False
    vcfg.output_dir = vulcan_out
    vcfg.plot_dir = vulcan_plt
    vcfg.out_name = vulcan_stem
    vcfg.save_type = ['netcdf']
    vcfg.save_evolution = False
    vcfg.save_evo_frq = 10

    # Plotting
    vcfg.plot_dpi = 150
    vcfg.plot_fmt = config.params.out.plot_fmt
    vcfg.plot_TP = config.atmos_chem.vulcan.save_frames
    vcfg.use_live_plot = config.atmos_chem.vulcan.save_frames
    vcfg.live_plot_frq = 50
    vcfg.use_plot_end = True
    vcfg.use_plot_evo = True
    vcfg.plot_spec = plt_arr
    vcfg.plot_height = False

    # ------------------------------------------------------------
    # RUN VULCAN
    # ------------------------------------------------------------

    make_funs = config.atmos_chem.vulcan.make_funs and not network_compiled
    vulcan_cdf_src = os.path.join(vulcan_out, vulcan_stem + '.nc')
    hook = {}
    if coupled:
        from proteus.atmos_chem.vulcan_agni import SnapshotClimate

        hook['climate'] = SnapshotClimate(dirs, config, hf_row)
    try:
        state = vulcan.run_vulcan(vcfg, make_funs, **hook)
        if not os.path.exists(vulcan_cdf_src):
            log.warning(f'Could not find output file {vulcan_cdf_src}')
            return False
        # before the climate, so that an error here leaves both files of an earlier result
        with nc.Dataset(vulcan_cdf_src, 'a') as ds:
            ds.agni_rained_out = rained_out
        if coupled:
            hook['climate'].write()
    finally:
        if coupled:
            hook['climate'].close()

    # ------------------------------------------------------------
    # READ AND PARSE OUTPUT FILES
    # ------------------------------------------------------------

    # Move NetCDF output to the PROTEUS output/data folder
    log.debug("Moving VULCAN NetCDF output to '%s'" % vulcan_cdf_dst)
    shutil.move(vulcan_cdf_src, vulcan_cdf_dst)
    if not coupled:  # the climate of an earlier coupled result belongs to its composition
        Path(vulcan_cdf_dst.replace(CHEM_SUFFIX, '_chematm.nc')).unlink(missing_ok=True)

    # Write the result as CSV, in a human-readable format
    csv_file = os.path.join(vulcan_out, vulcan_csv)
    log.debug(f'Writing to {csv_file}')
    result = read_vulcan_netcdf(vulcan_cdf_dst)
    _write_result_csv(csv_file, result)
    if result['end_case'] in (2, 3, 4):
        # 2: runtime limit, 3: count_max limit, 4: climate still changing at agni_max_calls
        log.warning(
            'VULCAN at t=%.3e yr did not reach a settled steady state: %s (end_case %d)'
            % (year, result['termination'], result['end_case'])
        )
        _warn_unsettled_gases(state, result)
    if not (vcfg.use_topflux or vcfg.use_fix_sp_bot or vcfg.condense_sp):
        # Nothing enters or leaves this column, so the atom ratios must stay
        loss = result['atom_loss']
        if loss.get('O') == -1.0:
            log.warning('VULCAN closed column has no oxygen at t=%.3e yr', year)
            loss = {}
        for e in sorted(set(loss) - {'O'}) if 'O' in loss else ():
            change = (1.0 + loss[e]) / (1.0 + loss['O']) - 1.0
            if abs(change) > 0.01:
                log.warning(f'VULCAN changed {e}/O by {100 * change:.1f} % in a closed column')

    log.info('    done')
    return success
