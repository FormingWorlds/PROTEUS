# Function and classes used to run SPIDER
from __future__ import annotations

import glob
import json
import logging
import os
import platform
import subprocess as sp
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from proteus.interior_energetics.common import (
    Interior_t,
    MissingMeltingCurveError,
    _mantle_note,
    get_file_tides,
)
from proteus.interior_energetics.radiogenic import radiogenic_inputs
from proteus.interior_energetics.timestep import next_step
from proteus.interior_struct.common import solvus_radius
from proteus.utils.constants import radnuc_data, secs_per_year
from proteus.utils.data import RELOCATE_HINT, find_lookup_table_dir
from proteus.utils.helper import (
    MissingDataError,
    UpdateStatusfile,
    atomic_target,
    natural_sort,
    recursive_get,
)

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

FWL_DATA_DIR = os.environ.get('FWL_DATA', '')
MELTING_CURVES_DIR = os.path.join(FWL_DATA_DIR, 'interior_lookup_tables', 'Melting_curves')
EOS_DYNAMIC_DIR = os.path.join(FWL_DATA_DIR, 'interior_lookup_tables', 'EOS', 'dynamic')


def _coresize_from_mesh(mesh_file: str) -> float:
    """Extract fractional core radius from a SPIDER external mesh file.

    Parameters
    ----------
    mesh_file : str
        Path to the SPIDER mesh file (header + basic nodes + staggered nodes).

    Returns
    -------
    float
        Core-to-surface radius ratio (R_cmb / R_surface).
    """
    with open(mesh_file) as f:
        header = f.readline()
        nb = int(header.strip('# \n').split()[0])
        # First basic node = surface, last basic node = CMB
        r_surface = float(f.readline().split()[0])
        for _ in range(nb - 2):
            f.readline()
        r_cmb = float(f.readline().split()[0])
    return r_cmb / r_surface


def _read_entropy_range(filepath: str) -> tuple[float, float]:
    """Read the lowest and highest entropy [J/kg/K] of a P-S table. Limits that are not finite, or
    not in this order, are a ValueError."""
    with open(filepath) as f:
        head, nx, ny = map(int, f.readline().strip('# \n').split()[:3])
        # The second column is the entropy; the last header line holds the scaling factors
        for _ in range(head - 2):
            f.readline()
        y_scale = float(f.readline().strip('# \n').split()[1])

        y_min = float(f.readline().split()[1]) * y_scale
        # Each entropy is a block of nx rows; the first row of the table is already read
        for _ in range((ny - 1) * nx - 1):
            f.readline()
        y_max = float(f.readline().split()[1]) * y_scale
    if not -np.inf < y_min <= y_max < np.inf:
        raise ValueError(f'{filepath} holds entropies from {y_min} to {y_max} J/kg/K')
    return y_min, y_max


def _check_eos_table_range(eos_dir: str, mesh_file: str | None, P_cmb: float):
    """Warn if CMB pressure approaches EOS table limits.

    Reads the header of the solid-phase density table to determine the
    entropy range.  When the solid-phase table's entropy coverage is
    narrow relative to the melt-phase table, partially-solid nodes near
    the CMB can trigger out-of-range lookups that produce unphysical
    material properties (e.g. negative thermal expansion).

    Parameters
    ----------
    eos_dir : str
        Path to the P-S EOS lookup directory.
    mesh_file : str or None
        Path to the external mesh file (used for context in the warning).
    P_cmb : float
        Pressure at the core-mantle boundary [Pa].
    """
    solid_file = os.path.join(eos_dir, 'density_solid.dat')
    melt_file = os.path.join(eos_dir, 'density_melt.dat')
    if not os.path.isfile(solid_file) or not os.path.isfile(melt_file):
        return

    try:
        s_min_solid, s_max_solid = _read_entropy_range(solid_file)
        s_min_melt, s_max_melt = _read_entropy_range(melt_file)
    except (ValueError, IndexError, IOError):
        return  # cannot parse, skip check

    # The critical scenario: if the initial adiabat entropy exceeds the
    # solid-phase table maximum, partially-solid nodes will get clamped
    # lookups that may produce negative thermal expansion.
    if s_max_solid < s_max_melt:
        log.warning(
            'Solid-phase EOS table entropy range (%.0f to %.0f J/kg/K) is narrower '
            'than the melt-phase range (%.0f to %.0f J/kg/K). '
            'If the initial adiabat entropy exceeds %.0f J/kg/K at partially-solid '
            'nodes (high CMB pressure), the solid-phase lookup will be clamped, '
            'potentially producing unphysical material properties.',
            s_min_solid,
            s_max_solid,
            s_min_melt,
            s_max_melt,
            s_max_solid,
        )


# Nondimensional scaling reference (must match SPIDER call_sequence below)
RADIUS0 = 63710000.0  # m


def _read_mesh_file(mesh_path: str) -> tuple[np.ndarray, ...]:
    """Parse a SPIDER external mesh file.

    Parameters
    ----------
    mesh_path : str
        Path to the mesh file.

    Returns
    -------
    r_b, P_b, rho_b, g_b : np.ndarray
        Basic-node radius [m], pressure [Pa], density [kg/m3],
        gravity [m/s2] (surface to CMB).
    r_s, P_s, rho_s, g_s : np.ndarray
        Staggered-node radius [m], pressure [Pa], density [kg/m3],
        gravity [m/s2] (surface to CMB).
    """
    with open(mesh_path) as f:
        header = f.readline()
        tokens = header.strip('# \n').split()
        nb = int(tokens[0])
        ns = int(tokens[1])

        r_b = np.empty(nb)
        P_b = np.empty(nb)
        rho_b = np.empty(nb)
        g_b = np.empty(nb)
        for i in range(nb):
            cols = f.readline().split()
            r_b[i] = float(cols[0])
            P_b[i] = float(cols[1])
            rho_b[i] = float(cols[2])
            g_b[i] = float(cols[3])

        r_s = np.empty(ns)
        P_s = np.empty(ns)
        rho_s = np.empty(ns)
        g_s = np.empty(ns)
        for i in range(ns):
            cols = f.readline().split()
            r_s[i] = float(cols[0])
            P_s[i] = float(cols[1])
            rho_s[i] = float(cols[2])
            g_s[i] = float(cols[3])

    return r_b, P_b, rho_b, g_b, r_s, P_s, rho_s, g_s


def _write_mesh_file(
    mesh_path: str,
    r_b: np.ndarray,
    P_b: np.ndarray,
    rho_b: np.ndarray,
    g_b: np.ndarray,
    r_s: np.ndarray,
    P_s: np.ndarray,
    rho_s: np.ndarray,
    g_s: np.ndarray,
) -> None:
    """Write a SPIDER external mesh file.

    Parameters
    ----------
    mesh_path : str
        Output file path.
    r_b, P_b, rho_b, g_b : np.ndarray
        Basic-node arrays (surface to CMB).
    r_s, P_s, rho_s, g_s : np.ndarray
        Staggered-node arrays (surface to CMB).
    """
    with open(mesh_path, 'w') as f:
        f.write(f'# {len(r_b)} {len(r_s)}\n')
        for i in range(len(r_b)):
            f.write(f'{r_b[i]:.15e} {P_b[i]:.15e} {rho_b[i]:.15e} {g_b[i]:.15e}\n')
        for i in range(len(r_s)):
            f.write(f'{r_s[i]:.15e} {P_s[i]:.15e} {rho_s[i]:.15e} {g_s[i]:.15e}\n')


def blend_mesh_files(old_path: str, new_path: str, max_shift: float = 0.05) -> float:
    """Clamp the maximum per-update mesh shift by blending old and new meshes.

    Compares radii in old and new mesh files. If the maximum fractional
    radius change exceeds ``max_shift``, linearly blends all columns
    (r, P, rho, g) so that the effective shift equals ``max_shift``, and
    overwrites ``new_path`` with the blended mesh.

    Parameters
    ----------
    old_path : str
        Path to the previous mesh file.
    new_path : str
        Path to the new mesh file (overwritten in-place if blending occurs).
    max_shift : float
        Maximum allowed fractional radius change per update.

    Returns
    -------
    float
        Actual maximum fractional radius shift before blending (0.0 if
        old file is missing or node counts differ).
    """
    if not os.path.isfile(old_path):
        return 0.0

    try:
        r_b_old, P_b_old, rho_b_old, g_b_old, r_s_old, P_s_old, rho_s_old, g_s_old = (
            _read_mesh_file(old_path)
        )
        r_b_new, P_b_new, rho_b_new, g_b_new, r_s_new, P_s_new, rho_s_new, g_s_new = (
            _read_mesh_file(new_path)
        )
    except Exception:
        log.warning('Could not read mesh files for blending')
        return 0.0

    if len(r_b_old) != len(r_b_new) or len(r_s_old) != len(r_s_new):
        log.warning(
            'Mesh node count changed (%d/%d -> %d/%d), skipping blend',
            len(r_b_old),
            len(r_s_old),
            len(r_b_new),
            len(r_s_new),
        )
        return 0.0

    actual_shift = float(np.max(np.abs(r_b_new - r_b_old) / np.abs(r_b_old)))

    if actual_shift <= max_shift:
        log.info(
            'Mesh shift %.3f%% within limit (%.1f%%), no blending needed',
            actual_shift * 100,
            max_shift * 100,
        )
        return actual_shift

    alpha = max_shift / actual_shift
    log.info(
        'Mesh shift %.1f%% exceeds limit %.1f%%, blending with alpha=%.4f',
        actual_shift * 100,
        max_shift * 100,
        alpha,
    )

    def _blend(old, new):
        return old + alpha * (new - old)

    _write_mesh_file(
        new_path,
        _blend(r_b_old, r_b_new),
        _blend(P_b_old, P_b_new),
        _blend(rho_b_old, rho_b_new),
        _blend(g_b_old, g_b_new),
        _blend(r_s_old, r_s_new),
        _blend(P_s_old, P_s_new),
        _blend(rho_s_old, rho_s_new),
        _blend(g_s_old, g_s_new),
    )
    return actual_shift


def _rewrite_json_solution(
    json_path: str,
    dSdxi_nondim: np.ndarray,
    S0_nondim: float,
) -> None:
    """Overwrite the entropy solution vector in a SPIDER JSON file.

    Modifies subdomains 0 (dS/dxi) and 1 (S0) in-place, leaving any
    volatile or reaction subdomains untouched.

    Parameters
    ----------
    json_path : str
        Path to the SPIDER JSON file.
    dSdxi_nondim : np.ndarray
        New nondimensional dS/dxi values at basic nodes.
    S0_nondim : float
        New nondimensional S0 (entropy at first staggered node).
    """
    with open(json_path) as f:
        data = json.load(f)

    sd = data['solution']['subdomain data']
    # Subdomain 0: dS/dxi at basic nodes
    sd[0]['values'] = [f'{v:.17e}' for v in dSdxi_nondim]
    # Subdomain 1: S0 (single value)
    sd[1]['values'] = [f'{S0_nondim:.17e}']

    with open(json_path, 'w') as f:
        json.dump(data, f, indent=2)


def remap_entropy_for_new_mesh(
    json_path: str,
    new_mesh_file: str,
    radius_phys: float,
) -> bool:
    """Interpolate entropy from the old mesh to a new mesh in a SPIDER JSON.

    When Zalmoxis updates the mesh, physical node positions r[i] change.
    The old JSON stores dS/dxi computed on the old mesh; applying it with
    new xi spacing gives incorrect absolute entropy S(r).  This function
    reads S(r) from the old mesh, interpolates onto the new mesh positions,
    then rewrites the JSON solution vector with corrected dS/dxi and S0.

    Parameters
    ----------
    json_path : str
        Path to the SPIDER restart JSON file (modified in-place).
    new_mesh_file : str
        Path to the new external mesh file from Zalmoxis.
    radius_phys : float
        Physical planet surface radius [m] (for consistency check).

    Returns
    -------
    bool
        True if the JSON was modified, False if the mesh change was
        negligible (max relative radius shift < 1e-10).
    """
    # --- Read old mesh data from JSON ---
    with open(json_path) as f:
        jdata = json.load(f)

    data = jdata['data']
    r_s_old = np.array([float(v) for v in data['radius_s']['values']]) * float(
        data['radius_s']['scaling']
    )
    S_s_old = np.array([float(v) for v in data['S_s']['values']]) * float(
        data['S_s']['scaling']
    )
    r_b_old = np.array([float(v) for v in data['radius_b']['values']]) * float(
        data['radius_b']['scaling']
    )

    # --- Read new mesh ---
    r_b_new, _, _, _, r_s_new, _, _, _ = _read_mesh_file(new_mesh_file)
    N_b = len(r_b_new)
    N_s = N_b - 1

    if len(r_b_old) != N_b:
        log.warning(
            'Cannot remap entropy: node count changed (%d -> %d)',
            len(r_b_old),
            N_b,
        )
        return False

    # --- Check if mesh actually changed ---
    max_rel_diff = np.max(np.abs(r_b_new - r_b_old) / r_b_old)
    if max_rel_diff < 1e-10:
        log.debug('Mesh change negligible (max rel diff %.2e), skipping remap', max_rel_diff)
        return False

    log.info(
        'Remapping entropy for new mesh (max radius shift: %.2e relative)',
        max_rel_diff,
    )

    # --- Interpolate S(r) from old to new staggered positions ---
    # SPIDER ordering is surface-to-CMB (decreasing r), np.interp needs ascending
    r_s_old_asc = r_s_old[::-1]
    S_s_old_asc = S_s_old[::-1]
    r_s_new_asc = r_s_new[::-1]
    S_s_new_asc = np.interp(r_s_new_asc, r_s_old_asc, S_s_old_asc)
    S_s_new = S_s_new_asc[::-1]  # back to surface-to-CMB

    # --- Compute new xi coordinates (matches SetMeshRegular in mesh.c) ---
    R_surf = r_b_new[0]
    R_cmb = r_b_new[-1]
    coresize_new = R_cmb / R_surf
    radius_nondim = R_surf / RADIUS0

    dx_b = -radius_nondim * (1.0 - coresize_new) / (N_b - 1)
    xi_s_new = np.array(
        [radius_nondim * coresize_new - 0.5 * dx_b - (N_s - 1 - i) * dx_b for i in range(N_s)]
    )

    # --- Compute dS/dxi (nondimensional) from interpolated entropy ---
    # Get scalings from solution subdomains
    sd = jdata['solution']['subdomain data']
    S0_scaling = float(sd[1]['scaling'])

    S_s_nondim = S_s_new / S0_scaling
    S0_nondim = S_s_nondim[0]

    dSdxi_nondim = np.zeros(N_b)
    # Interior basic nodes: dS/dxi[i] = (S_s[i] - S_s[i-1]) / (xi_s[i] - xi_s[i-1])
    for i in range(1, N_b - 1):
        dSdxi_nondim[i] = (S_s_nondim[i] - S_s_nondim[i - 1]) / (xi_s_new[i] - xi_s_new[i - 1])
    # Boundary extrapolation
    dSdxi_nondim[0] = dSdxi_nondim[1]
    dSdxi_nondim[N_b - 1] = dSdxi_nondim[N_b - 2]

    # --- Write back to JSON ---
    _rewrite_json_solution(json_path, dSdxi_nondim, S0_nondim)

    log.info(
        'Entropy remapped: S0=%.2f J/kg/K, S range=[%.2f, %.2f] J/kg/K',
        S_s_new[0],
        S_s_new.min(),
        S_s_new.max(),
    )
    return True


class MyJSON(object):
    """load and access json data"""

    def __init__(self, filename):
        self.filename = filename
        self.data_d = None
        self._load()

    def _load(self):
        """
        Load json data from file, and store in the class.

        Returns False if file not found.
        """
        if not os.path.isfile(self.filename):
            return False
        with open(self.filename) as json_data:
            self.data_d = json.load(json_data)
        return True

    # was get_field_data
    def get_dict(self, keys):
        """get all data relating to a particular field"""
        dict_d = recursive_get(self.data_d, keys)
        return dict_d

    # was get_field_units
    def get_dict_units(self, keys):
        """get the units (SI) of a particular field"""
        dict_d = recursive_get(self.data_d, keys)
        units = dict_d['units']
        units = None if units == 'None' else units
        return units

    # was get_scaled_field_values
    def get_dict_values(self, keys, fmt_o=''):
        """get the scaled values for a particular quantity"""
        dict_d = recursive_get(self.data_d, keys)
        scaling = float(dict_d['scaling'])
        if len(dict_d['values']) == 1:
            values_a = float(dict_d['values'][0])
        else:
            values_a = np.array([float(value) for value in dict_d['values']])
        scaled_values_a = scaling * values_a
        if fmt_o:
            scaled_values_a = fmt_o.ascale(scaled_values_a)
        return scaled_values_a

    # was get_scaled_field_value_internal
    def get_dict_values_internal(self, keys, fmt_o=''):
        """get the scaled values for the internal nodes (ignore top
        and bottom nodes)"""
        scaled_values_a = self.get_dict_values(keys, fmt_o)
        return scaled_values_a[1:-1]

    def get_mixed_phase_boolean_array(self, nodes='basic'):
        """this array enables us to plot different linestyles for
        mixed phase versus single phase quantities"""
        if nodes == 'basic':
            phi = self.get_dict_values(['data', 'phi_b'])
        elif nodes == 'basic_internal':
            phi = self.get_dict_values_internal(['data', 'phi_b'])
        elif nodes == 'staggered':
            phi = self.get_dict_values(['data', 'phi_s'])
        # define mixed phase by these threshold values
        MIX = (phi < 0.95) & (phi > 0.05)
        return MIX

    def get_melt_phase_boolean_array(self, nodes='basic'):
        """this array enables us to plot different linestyles for
        melt phase regions"""
        if nodes == 'basic':
            phi = self.get_dict_values(['data', 'phi_b'])
        elif nodes == 'basic_internal':
            phi = self.get_dict_values_internal(['data', 'phi_b'])
        elif nodes == 'staggered':
            phi = self.get_dict_values(['data', 'phi_s'])
        MELT = phi > 0.95
        return MELT

    def get_solid_phase_boolean_array(self, nodes='basic'):
        """this array enables us to plot different linestyles for
        solid phase regions"""
        if nodes == 'basic':
            phi = self.get_dict_values(['data', 'phi_b'])
        elif nodes == 'basic_internal':
            phi = self.get_dict_values_internal(['data', 'phi_b'])
        elif nodes == 'staggered':
            phi = self.get_dict_values(['data', 'phi_s'])
        SOLID = phi < 0.05
        return SOLID


def read_jsons(output_dir: str, times: list) -> list[MyJSON]:
    """
    Read JSON files from the output/data/ directory for the specified times.

    Parameters
    ----------
    output_dir : str
        Path to the output directory.
    times : list
        List of times (in years) for which to read the JSON files.

    Returns
    -------
    jsons : list[MyJSON]
        List of MyJSON objects containing the data from the JSON files.
    """
    jsons = []
    for t in times:
        _f = os.path.join(output_dir, 'data', '%.0f.json' % t)  # path to file
        _j = MyJSON(_f)  # load json file
        if _j.data_d is None:
            _j = None  # set to None if data could not be read
        else:
            jsons.append(_j)  # otherwise, append to list
    return jsons


def get_all_output_times(odir: str):
    """
    Get all times (in yr) from the json files located in the output directory
    """

    odir = odir + '/data/'

    # locate times to process based on files located in odir/
    file_l = [f for f in os.listdir(odir) if os.path.isfile(odir + f)]
    if not file_l:
        raise Exception('Output data directory contains no files')

    time_l = [fname for fname in file_l]
    time_l = [name.removesuffix('.json') for name in time_l if name.endswith('.json')]
    time_l = [int(time) for time in time_l if time.isdigit()]

    # ascending order
    time_l = sorted(time_l, key=int)
    time_a = np.array(time_l)

    return time_a


def interp_rho_melt(S: float, P: float, lookup: np.ndarray) -> float:
    """
    Return density of pure melt at given entropy and pressure.

    Parameters
    ---------------
    - entropy: float     entropy of layer [J kg-1 K-1]
    - pressure: float    pressure of layer [Pa]
    - lookup: ndarray    (nS, nP, 3) P-S table from Interior_t._load_ps_table

    Returns
    -----------------
    - density: float    density of pure melt [kg m-3]
    """
    return _interp_ps_lookup(S, P, lookup)


def _interp_ps_lookup(S: float, P: float, lookup: np.ndarray) -> float:
    """Interpolate any SPIDER-format P-S table at scalar (S, P).

    Used for both density_melt and the heat_capacity_solid /
    heat_capacity_melt tables. The lookup array is the (nS, nP, 3)
    layout returned by ``Interior_t._load_ps_table``.
    """
    Pvals, Svals, val_grid = lookup[0, :, 0], lookup[:, 0, 1], lookup[:, :, 2]
    interp = RegularGridInterpolator(
        (Pvals, Svals), val_grid.T, bounds_error=False, fill_value=None
    )
    out = interp(np.column_stack((np.atleast_1d(P), np.atleast_1d(S))))
    return float(np.array(out).item())


# ====================================================================
def _resolve_spider_eos_dir(dirs: dict, config: Config) -> str:
    """Resolve the P-S EOS table directory SPIDER reads for this run.

    Prefers the per-run Zalmoxis/PALEOS-generated tables at
    ``dirs['spider_eos_dir']`` (which may live outside the run's own output
    tree when ``PROTEUS_PS_CACHE_DIR`` is set), then the named EOS folder in
    FWL_DATA, then the fetched Wolf and Bower 2018 tables, then SPIDER's
    bundled lookup_data as a final fallback. Both the initial-entropy
    computation and the solver call site use this so they always agree on
    which directory backs the run.
    """
    if dirs.get('spider_eos_dir') and os.path.isdir(dirs['spider_eos_dir']):
        eos_dir = dirs['spider_eos_dir']
        log.debug('Using Zalmoxis-generated SPIDER EOS tables from %s', eos_dir)
        return eos_dir

    if config.interior_struct.eos_dir is None:
        raise FileNotFoundError(
            'interior_struct.eos_dir must be set when no Zalmoxis-generated '
            'EOS tables are available. Set eos_dir to a valid EOS folder name.'
        )
    eos_dir = os.path.join(EOS_DYNAMIC_DIR, config.interior_struct.eos_dir, 'P-S')
    if not os.path.isdir(eos_dir):
        # The fetched Wolf and Bower 2018 tables are in P-S format and SPIDER
        # reads them in place; the SPIDER submodule is the last resort.
        fetched = find_lookup_table_dir()
        eos_dir = (
            str(fetched)
            if fetched
            else os.path.join(dirs['spider'], 'lookup_data', '1TPa-dK09-elec-free')
        )
    if not os.path.isdir(eos_dir):
        raise MissingDataError(
            f'SPIDER EOS directory not found: {eos_dir}. '
            f"Check interior_struct.eos_dir='{config.interior_struct.eos_dir}', or fetch the "
            f'tables with `proteus get interiordata --config-path <config.toml>`. {RELOCATE_HINT}'
        )
    return eos_dir


def _compute_spider_initial_entropy(config: Config, hf_row: dict, spider_eos_dir: str) -> float:
    """Compute SPIDER's initial mantle entropy via the shared PALEOS lookup.

    This is the entry point SPIDER's own t=0 setup calls in `_try_spider`;
    kept as a standalone function so it can be exercised the same way
    Aragog's `AragogRunner._set_entropy_ic` is, for parity testing between
    the two interior energetics modules.
    """
    from proteus.interior_energetics.common import compute_initial_entropy

    return compute_initial_entropy(
        config,
        hf_row,
        spider_eos_dir=spider_eos_dir,
    )


def _try_spider(
    dirs: dict,
    config: Config,
    IC_INTERIOR: int,
    hf_all: pd.DataFrame,
    hf_row: dict,
    step_sf: float,
    atol_sf: float,
    timeout: float = 60 * 30,
    mesh_file: str | None = None,
    interior_o=None,
):
    """
    Try to run spider with the current configuration.
    """

    # Check that SPIDER can be found
    spider_exec = os.path.join(dirs['spider'], 'spider')
    if not os.path.isfile(spider_exec):
        UpdateStatusfile(dirs, 21)
        raise FileNotFoundError("SPIDER executable could not be found at '%s'" % spider_exec)

    # Scale factors for when SPIDER is failing to converge
    step_sf = max(1.0e-10, step_sf)
    atol_sf = max(1.0e-10, atol_sf)

    # Solver tolerances from config. atol_sf is the per-retry scaling
    # used by _try_spider's adaptive fallback ladder.
    spider_atol = atol_sf * config.interior_energetics.atol
    spider_rtol = atol_sf * config.interior_energetics.rtol

    # Bounds on tolerances
    spider_rtol = min(spider_rtol, 1e-1)
    spider_atol = max(spider_atol, 1e-11)

    # Recalculate time stepping
    if IC_INTERIOR == 2:
        # Get step number from the latest JSON file.
        # Use get_all_output_times (scans for *.json filenames) instead
        # of hf_row['Time'], because SPIDER's tsurf_poststep_change can
        # terminate the BDF early and the JSON filename (llround of
        # actual time) may not match the coupling Time (which advances
        # by dtswitch via Option D).
        all_times = get_all_output_times(dirs['output'])
        latest_spider_time = all_times[-1] if len(all_times) > 0 else 0
        json_path = os.path.join(dirs['output/data'], '%.0f.json' % latest_spider_time)
        json_file = MyJSON(json_path)
        if json_file.data_d is None:
            UpdateStatusfile(dirs, 21)
            raise ValueError("JSON file '%s' could not be loaded" % json_path)
        step = json_file.get_dict(['step'])

        # Get new time-step (pass interior_o for stiffness hysteresis parity
        # with Aragog's compute_time_step, which always passes interior_o)
        dtswitch = next_step(config, dirs, hf_row, hf_all, step_sf, interior_o=interior_o)

        # Number of total steps until currently desired switch/end time
        nsteps = 1
        nstepsmacro = step + nsteps
        dtmacro = dtswitch

        log.debug(
            'SPIDER iteration: dt=%.2e yrs in %d steps (at i=%d)'
            % (dtmacro, nsteps, nstepsmacro)
        )

    # For init loop
    else:
        nstepsmacro = 1
        dtmacro = 0
        dtswitch = 0

    empty_file = os.path.join(dirs['output/data'], '.spider_tmp')
    open(empty_file, 'w').close()

    # Compute coresize: use external mesh radii when available, otherwise config
    coresize = config.interior_struct.core_frac
    from proteus.interior_energetics.wrapper import get_core_density

    rho_core = get_core_density(config, hf_row)
    if mesh_file and os.path.isfile(mesh_file):
        coresize = _coresize_from_mesh(mesh_file)
        log.debug(
            'coresize from external mesh: %.6f (config: %.6f)',
            coresize,
            config.interior_struct.core_frac,
        )
        # Derive average core density from the self-consistent core mass
        # (set by Zalmoxis) and the CMB radius from the mesh file
        R_cmb = coresize * hf_row['R_int']
        M_core = hf_row.get('M_core', 0)
        if R_cmb > 0 and M_core > 0:
            rho_core = M_core / (4.0 / 3.0 * np.pi * R_cmb**3)
            log.debug('rho_core from Zalmoxis structure: %.2f kg/m^3', rho_core)

    # Determine SPIDER domain boundaries.
    # When global_miscibility is enabled, SPIDER evolves the miscible
    # interior (center to solvus), not the full mantle (CMB to surface).
    spider_radius = hf_row['R_int']
    spider_gravity = hf_row['gravity']
    spider_coresize = coresize
    R_solvus = solvus_radius(
        config, hf_row.get('R_solvus'), hf_row['R_int'], R_inner=coresize * hf_row['R_int']
    )
    if R_solvus is not None:
        spider_radius = R_solvus
        # Gravity at solvus: interpolate from structure if available,
        # otherwise scale by (R_solvus/R_int)^2 * M_solvus/M_int
        spider_gravity = hf_row['gravity'] * (R_solvus / hf_row['R_int']) ** 2
        # Coresize relative to solvus, not surface
        R_cmb_actual = coresize * hf_row['R_int']
        spider_coresize = R_cmb_actual / R_solvus
        log.info(
            'SPIDER domain: [%.2e, %.2e] m (solvus), coresize=%.4f, gravity=%.2f m/s^2',
            R_cmb_actual,
            R_solvus,
            spider_coresize,
            spider_gravity,
        )

    ### SPIDER base call sequence
    call_sequence = [
        spider_exec,
        '-options_file',
        empty_file,
        '-outputDirectory',
        dirs['output/data'],
        '-IC_INTERIOR',
        '%d' % (IC_INTERIOR),
        '-OXYGEN_FUGACITY_offset',
        '%.6e' % (config.outgas.fO2_shift_IW),  # Relative to the specified buffer
        '-surface_bc_value',
        '%.6e' % (hf_row['F_atm']),
        '-teqm',
        '%.6e' % (hf_row['T_eqm']),
        '-n',
        '%d' % (config.interior_energetics.num_levels),
        '-nstepsmacro',
        '%d' % (nstepsmacro),
        '-dtmacro',
        '%.6e' % (dtmacro),
        '-radius',
        '%.6e' % spider_radius,
        '-gravity',
        '%.6e' % (-1.0 * spider_gravity),
        '-coresize',
        '%.6e' % spider_coresize,
        '-grain',
        '%.6e' % (config.interior_energetics.grain_size),
    ]

    # Tolerance on the change in T_magma during a single SPIDER call
    if hf_row['Time'] > 0:
        dT_poststep = (
            config.interior_energetics.tmagma_rtol * hf_row['T_magma']
            + config.interior_energetics.tmagma_atol
        )
    else:
        dT_poststep = float(config.interior_energetics.tmagma_atol)
    # When tides active...
    if (
        config.interior_energetics.heat_tidal
        and interior_o is not None
        and (np.amax(interior_o.tides) > 1e-10)
    ):
        dT_poststep = min(dT_poststep, config.interior_energetics.tmagma_tides_step)
        log.info('Tidal heating active; limiting dT_magma to %.2f K' % dT_poststep)
    call_sequence.extend(['-tsurf_poststep_change', str(dT_poststep)])

    # set surface and core entropy (-1 is a flag to ignore)
    call_sequence.extend(['-ic_surface_entropy', '-1'])
    call_sequence.extend(['-ic_core_entropy', '-1'])

    # EOS lookup data: prefer per-run generated tables (from Zalmoxis/PALEOS),
    # then a local EOS directory, then the fetched dataset, then SPIDER local.
    # The initial entropy and the solver arguments both read this directory.
    eos_dir = _resolve_spider_eos_dir(dirs, config)

    # Initial condition
    if IC_INTERIOR == 2:
        call_sequence.extend(
            [
                '-ic_interior_filename',
                _snapshots(dirs)[-1],
                '-activate_poststep',
                '-activate_rollback',
            ]
        )
    else:
        # Compute initial entropy from planet temperature settings (PALEOS lookup)
        ini_entropy = _compute_spider_initial_entropy(config, hf_row, eos_dir)
        call_sequence.extend(
            [
                '-ic_adiabat_entropy',
                str(ini_entropy),
                '-ic_dsdr',
                # Initial entropy gradient with radius. Default -4.698e-6
                # is a small numerical perturbation that SPIDER's BDF needs
                # for stability on a uniform IC; matches CHILI Earth.
                str(float(config.planet.ini_dsdr)),
            ]
        )

    # Mixing length parameterization: SPIDER uses 1=nearest_boundary, 2=constant
    spider_ml = 1 if config.interior_energetics.mixing_length == 'nearest' else 2
    call_sequence.extend(['-mixing_length', str(spider_ml)])

    # Solver tolerances
    call_sequence.extend(['-ts_sundials_atol', str(spider_atol)])
    call_sequence.extend(['-ts_sundials_rtol', str(spider_rtol)])
    call_sequence.extend(
        ['-ts_sundials_type', str(config.interior_energetics.spider.solver_type)]
    )

    # Rollback (only add if not already set by IC_INTERIOR=2 branch above)
    if IC_INTERIOR != 2:
        call_sequence.extend(['-activate_poststep', '-activate_rollback'])

    # Dimensional scalings
    call_sequence.extend(['-radius0', '63710000.0'])
    call_sequence.extend(['-entropy0', '2993.025100070677'])
    call_sequence.extend(['-time0', '1.0E5'])
    call_sequence.extend(['-pressure0', '10.0E5'])

    # Constant-properties mode (bypasses EOS tables)
    _use_const = getattr(config.interior_energetics, 'const_properties', False) is True
    if _use_const:
        call_sequence.extend(['-use_const_properties'])
        call_sequence.extend(['-const_rho', str(float(config.interior_energetics.const_rho))])
        call_sequence.extend(['-const_Cp', str(float(config.interior_energetics.const_Cp))])
        call_sequence.extend(
            ['-const_alpha', str(float(config.interior_energetics.const_alpha))]
        )
        call_sequence.extend(['-const_cond', str(float(config.interior_energetics.const_cond))])
        call_sequence.extend(
            ['-const_log10visc', str(float(config.interior_energetics.const_log10visc))]
        )
        call_sequence.extend(
            ['-const_T_ref', str(float(config.interior_energetics.const_T_ref))]
        )
        call_sequence.extend(
            ['-const_S_ref', str(float(config.interior_energetics.const_S_ref))]
        )

    # Energy transport physics (true->'1', false->'0')
    call_sequence.extend(['-CONDUCTION', str(int(config.interior_energetics.trans_conduction))])
    call_sequence.extend(['-CONVECTION', str(int(config.interior_energetics.trans_convection))])
    call_sequence.extend(['-MIXING', str(int(config.interior_energetics.trans_mixing))])
    call_sequence.extend(['-SEPARATION', str(int(config.interior_energetics.trans_grav_sep))])

    # Tidal heating
    if config.interior_energetics.heat_tidal:
        call_sequence.extend(['-HTIDAL', '2'])
        call_sequence.extend(['-htidal_filename', get_file_tides(dirs['output'])])

    # Melting curve S(P) files: those derived for this run, else the local
    # Melting_curves/<melting_dir> P-S files; a missing curve stops the run.
    # Constant-property runs pass no phase boundaries to SPIDER.
    liquidus_ps = solidus_ps = None
    if not _use_const:
        if dirs.get('spider_liquidus_ps') and os.path.isfile(dirs['spider_liquidus_ps']):
            liquidus_ps = dirs['spider_liquidus_ps']
            solidus_ps = dirs['spider_solidus_ps']
            log.debug(
                'Using P-S phase boundaries from %s (interior_struct.module=%s, melting_dir=%s)',
                os.path.dirname(liquidus_ps),
                config.interior_struct.module,
                config.interior_struct.melting_dir,
            )
        elif config.interior_struct.melting_dir is None:
            raise MissingMeltingCurveError(
                'interior_struct.melting_dir is not set and no PALEOS table set was '
                f'generated{_mantle_note(config)}. Set melting_dir to a melting curve '
                'name (e.g. "Monteux-600").'
            )
        else:
            mc_dir = os.path.join(MELTING_CURVES_DIR, config.interior_struct.melting_dir)
            liquidus_ps = os.path.join(mc_dir, 'liquidus_P-S.dat')
            solidus_ps = os.path.join(mc_dir, 'solidus_P-S.dat')
            missing_ps = [p for p in (solidus_ps, liquidus_ps) if not os.path.isfile(p)]
            if missing_ps:
                raise MissingMeltingCurveError(
                    f'interior_struct.melting_dir={config.interior_struct.melting_dir!r} is '
                    f'configured but its P-S melting curves are missing: '
                    f'{", ".join(missing_ps)}. Generate them with '
                    "'python tools/generate_spider_phase_boundaries.py --melting-dir "
                    f"{config.interior_struct.melting_dir}'."
                )

    # EOS table setup: skip entirely when const_properties is active
    # (SPIDER creates a dummy single-phase EOS internally, no tables needed)
    if not _use_const:
        call_sequence.extend(['-phase_names', 'melt,solid'])

        call_sequence.extend(['-melt_TYPE', '1'])
        call_sequence.extend(
            ['-melt_alpha_filename', os.path.join(eos_dir, 'thermal_exp_melt.dat')]
        )
        call_sequence.extend(
            ['-melt_cp_filename', os.path.join(eos_dir, 'heat_capacity_melt.dat')]
        )
        call_sequence.extend(
            ['-melt_dTdPs_filename', os.path.join(eos_dir, 'adiabat_temp_grad_melt.dat')]
        )
        call_sequence.extend(['-melt_rho_filename', os.path.join(eos_dir, 'density_melt.dat')])
        call_sequence.extend(
            ['-melt_temp_filename', os.path.join(eos_dir, 'temperature_melt.dat')]
        )
        call_sequence.extend(['-melt_phase_boundary_filename', liquidus_ps])
        call_sequence.extend(
            ['-melt_log10visc', '%.6e' % float(config.interior_energetics.melt_log10visc)]
        )
        call_sequence.extend(
            ['-melt_cond', '%.6e' % float(config.interior_energetics.melt_cond)]
        )

        call_sequence.extend(['-solid_TYPE', '1'])
        call_sequence.extend(
            ['-solid_alpha_filename', os.path.join(eos_dir, 'thermal_exp_solid.dat')]
        )
        call_sequence.extend(
            ['-solid_cp_filename', os.path.join(eos_dir, 'heat_capacity_solid.dat')]
        )
        call_sequence.extend(
            ['-solid_dTdPs_filename', os.path.join(eos_dir, 'adiabat_temp_grad_solid.dat')]
        )
        call_sequence.extend(
            ['-solid_rho_filename', os.path.join(eos_dir, 'density_solid.dat')]
        )
        call_sequence.extend(
            ['-solid_temp_filename', os.path.join(eos_dir, 'temperature_solid.dat')]
        )
        call_sequence.extend(['-solid_phase_boundary_filename', solidus_ps])
        call_sequence.extend(
            ['-solid_log10visc', '%.6e' % float(config.interior_energetics.solid_log10visc)]
        )
        call_sequence.extend(
            ['-solid_cond', '%.6e' % float(config.interior_energetics.solid_cond)]
        )

    # Static pressure profile: external mesh from Zalmoxis, or Adams-Williamson
    if mesh_file and os.path.isfile(mesh_file):
        call_sequence.extend(['-MESH_SOURCE', '1'])
        call_sequence.extend(['-mesh_external_filename', mesh_file])

        # Check EOS table range against CMB pressure (first run only)
        if IC_INTERIOR != 2:
            try:
                with open(mesh_file) as mf:
                    header = mf.readline()
                    nb = int(header.strip('# \n').split()[0])
                    # Skip to last basic node (CMB)
                    for _ in range(nb - 1):
                        line = mf.readline()
                    P_cmb = float(line.split()[1])
                _check_eos_table_range(eos_dir, mesh_file, P_cmb)
            except (ValueError, IndexError, IOError):
                pass  # non-critical check
    else:
        # Adams-Williamson EOS parameters from fitting PREM lower mantle (Earth)
        call_sequence.extend(
            [
                '-adams_williamson_rhos',
                '%.12e' % float(config.interior_energetics.adams_williamson_rhos),
            ]
        )
        call_sequence.extend(
            [
                '-adams_williamson_beta',
                '%.12e' % float(config.interior_energetics.adams_williamson_beta),
            ]
        )

    # eddy diffusivity
    # if negative, this value is adopted (units m^2/s)
    # if positive, this value is used to scale the internally calculated eddy diffusivity
    call_sequence.extend(
        [
            '-eddy_diffusivity_thermal',
            '%.6e' % float(config.interior_energetics.eddy_diffusivity_thermal),
        ]
    )
    call_sequence.extend(
        [
            '-eddy_diffusivity_chemical',
            '%.6e' % float(config.interior_energetics.eddy_diffusivity_chemical),
        ]
    )

    # Phase-dependent eddy diffusivity floor
    if config.interior_energetics.kappah_floor > 0:
        call_sequence.extend(['-kappah_floor', str(config.interior_energetics.kappah_floor)])

    # Smoothing of material properties across liquidus and solidus,
    # in units of melt fraction (non-dimensional). SPIDER-only knob
    # (Aragog uses parameter-free Jgrav smoothing).
    call_sequence.extend(
        [
            '-matprop_smooth_width',
            '%.6e' % float(config.interior_energetics.spider.matprop_smooth_width),
        ]
    )

    # Viscosity behaviour (rheological transition location and width, melt fractions)
    call_sequence.extend(['-phi_critical', '%.6e' % (config.interior_energetics.rfront_loc)])
    call_sequence.extend(['-phi_width', '%.6e' % (config.interior_energetics.rfront_wid)])

    # Relating to the planet's metallic core
    call_sequence.extend(['-CORE_BC', '1'])  # CMB boundary condition
    call_sequence.extend(['-rho_core', '%.6e' % rho_core])  # density
    from proteus.interior_energetics.wrapper import get_core_heatcap

    call_sequence.extend(
        ['-cp_core', '%.6e' % get_core_heatcap(config, hf_row)]
    )  # heat capacity

    # Surface boundary condition
    # - 'flux' (default): SURFACE_BC=4, prescribed heat flux from
    #   hf_row['F_atm'] (consumed unchanged for the full coupling step).
    # - 'grey_body': SURFACE_BC=1, SPIDER computes Fatm internally per
    #   CVode substep as emissivity0 * sigma * (T_surf^4 - T_eqm^4) using
    #   the current top-cell T. emissivity0 is pinned to 1.0 to match
    #   Aragog's hardcoded emissivity, so the two solvers follow the
    #   identical physical law in parity runs.
    _bc_mode = config.interior_energetics.surface_bc_mode
    if _bc_mode == 'grey_body':
        call_sequence.extend(['-SURFACE_BC', '1'])
        call_sequence.extend(['-emissivity0', '1.0'])
    else:
        call_sequence.extend(['-SURFACE_BC', '4'])

    # Ultra-thin thermal boundary layer (Bower et al. 2018, Eq. 18).
    # Shared with Aragog via config.interior_energetics.param_utbl.
    utbl_flag = '1' if config.interior_energetics.param_utbl else '0'
    call_sequence.extend(['-PARAM_UTBL', utbl_flag])
    call_sequence.extend(
        ['-param_utbl_const', str(config.interior_energetics.param_utbl_const)]
    )

    # fO2 buffer chosen to define fO2 (7: Iron-Wustite)
    call_sequence.extend(['-OXYGEN_FUGACITY', '2'])

    # radionuclides
    if config.interior_energetics.heat_radiogenic:
        # Inventory and its model time [yr], heating clipped at the model start
        inventory, radio_t0 = radiogenic_inputs(config)
        radnuc_names = []
        for _iso, _cnc, _abund in inventory:
            radnuc_names.append(_iso)
            call_sequence.extend([f'-{_iso}_t0', '%.5e' % radio_t0])
            call_sequence.extend([f'-{_iso}_concentration', '%.5e' % _cnc])
            call_sequence.extend([f'-{_iso}_abundance', '%.5e' % _abund])
            call_sequence.extend(
                [f'-{_iso}_heat_production', '%.5e' % radnuc_data[_iso]['heatprod']]
            )
            call_sequence.extend([f'-{_iso}_half_life', '%.5e' % radnuc_data[_iso]['halflife']])

        call_sequence.extend(['-radionuclide_names', ','.join(radnuc_names)])

    call_string = ' '.join(call_sequence)

    # Environment
    spider_env = os.environ.copy()
    if platform.system() == 'Darwin':
        spider_env['PETSC_ARCH'] = 'arch-darwin-c-opt'
    else:
        spider_env['PETSC_ARCH'] = 'arch-linux-c-opt'
    spider_env['PETSC_DIR'] = os.path.join(dirs['proteus'], 'petsc')

    # SPIDER logging: write to file if log_output is True, else discard.
    log.debug('SPIDER output suppressed')
    if config.interior_energetics.spider.log_output:
        spider_print = open(dirs['output'] + 'spider_recent.log', 'w')
        spider_print.write(call_string + '\n')
        spider_print.flush()
    else:
        spider_print = sp.DEVNULL

    # Run SPIDER
    spider_succ = True
    try:
        proc = sp.run(
            call_sequence,
            timeout=timeout,
            text=True,
            stdout=spider_print,
            stderr=spider_print,
            env=spider_env,
        )
    except sp.TimeoutExpired:
        log.error('SPIDER process timed-out')
        spider_succ = False
    except Exception as e:
        log.error('SPIDER encountered an error: ' + str(type(e)))
        spider_succ = False
    else:
        spider_succ = bool(proc.returncode == 0)

    if spider_print != sp.DEVNULL:
        spider_print.close()

    return spider_succ


class ImpossibleStateError(RuntimeError):
    """SPIDER ended with an entropy or a temperature that is not possible (`_entropy_refusal`,
    `_cold_refusal`, `_base_refusal`). The run stops, because a further row would keep the old
    interior."""


# What a snapshot that is cut or lacks a value raises when PROTEUS reads it
INCOMPLETE = (ValueError, KeyError, TypeError, IndexError, OverflowError)


def _snapshots(dirs: dict) -> list[str]:
    """Paths of the SPIDER JSON files, oldest first. SPIDER starts from the last one.
    SPIDER names them after the model time, for example ``100.json``."""
    paths = glob.glob(os.path.join(glob.escape(dirs['output/data']), '*.json'))
    return natural_sort(path for path in paths if Path(path).stem.isdigit())


def _field(state: dict, *names: str) -> np.ndarray:
    """Values [SI] of the named fields of a SPIDER snapshot, one after the other. A field that
    does not have 1 value per cell (names in ``_s``) or per basic node (``_b``, 1 more than the
    cells) is a ValueError."""
    n_cells, fields = len(state['data']['S_s']['values']), []
    for name in names:
        field = state['data'][name]
        values = float(field['scaling']) * np.array(field['values'], float)
        if n_cells == 0 or values.shape != (n_cells + name.endswith('_b'),):
            raise ValueError(f'{name} has {values.size} values and S_s has {n_cells}')
        fields.append(values)
    return np.concatenate(fields)


def _positive(state: dict, *names: str) -> np.ndarray:
    """`_field` for quantities above 0; a value that is not finite or not above 0 is a
    ValueError."""
    values = _field(state, *names)
    if not (np.isfinite(values) & (values > 0)).all():
        raise ValueError(f'a value of {names} is not above 0')
    return values


def _worst_node(state: dict, excess: np.ndarray) -> tuple[int, str] | None:
    """Index and name of the node with the largest ``excess`` over its limit, or None when no
    excess is above 0. ``excess`` holds the basic nodes and then the staggered nodes (cells)."""
    worst = int(np.argmax(excess))
    if excess[worst] <= 0:
        return None
    n_basic = len(state['data']['S_b']['values'])
    grid, node = ('basic', worst) if worst < n_basic else ('staggered', worst - n_basic)
    pressure = _field(state, 'pressure_b', 'pressure_s')[worst]
    return worst, f'{grid} node {node} at {pressure:.3e} Pa'


def _entropy_range(eos_dir: str) -> tuple[float, float]:
    """Lowest and highest entropy [J/kg/K] of the density tables of both phases."""
    solid_min, solid_max = _read_entropy_range(os.path.join(eos_dir, 'density_solid.dat'))
    melt_min, melt_max = _read_entropy_range(os.path.join(eos_dir, 'density_melt.dat'))
    return min(solid_min, melt_min), max(solid_max, melt_max)


def _entropy_fall(state: dict, start: dict) -> float:
    """Fall of the entropy [J/kg/K] that the heat loss of a SPIDER call can explain.

    SPIDER reads the properties of a surface colder than its tables at the table edge, so a
    surface that goes on losing heat there falls in entropy without a lower limit in time. A cell
    that gives all the heat falls by heat / (mass * temperature), and the surface node by up to
    1.5 times this value, because SPIDER extrapolates it from the 2 uppermost cells. The fall
    returned here is 2 times this value for the cell with the lowest mass * temperature. This
    product comes from the start, because a fault changes it in the end state. Heat that enters the
    surface explains no fall.

    Parameters
    ----------
    state, start : dict
        SPIDER snapshots at the end and at the start of the call.
    """
    seconds = (float(state['time_years']) - float(start['time_years'])) * secs_per_year
    heat = _field(state, 'Etot_b')[0] * seconds  # [J], basic node 0 is the surface
    return 2 * max(heat, 0.0) / _positive(start, 'capacitance_s').min()


def _entropy_refusal(
    state: dict, origin: dict | None, tables: tuple[float, float]
) -> RuntimeError | None:
    """Name the node with an impossible entropy, or an impossible heat flow, if there is one.

    SPIDER clamps its table lookups, so a node far outside the tables does not stop it. The
    limits come from the span of the P-S density tables of the run. A hot magma ocean is above
    the melt table and stays valid up to 1 span above it. The lower limit is 1/4 of the span
    below the tables, which leaves room for cold rock: from 300 K to 0 K, MgSiO3 loses
    680 J/kg/K (its entropy at 300 K from the coefficients of NASA CEA, after Chase 1998).
    With a start snapshot this 1/4 counts from the lowest entropy that the heat loss of the call
    can explain (`_entropy_fall`), when that is below the tables. The fall counts from the lowest
    surface that SPIDER can start from: it extrapolates the surface from 2 cells, whose entropy
    a new mesh interpolates between the lowest and the highest of the start. When the start or the
    heat gives no finite limit, only the tables set the limits.

    Parameters
    ----------
    state, origin : dict
        SPIDER snapshots at the end and at the start of the call. The origin is None after a new
        entropy.
    tables : tuple of float
        Lowest and highest entropy [J/kg/K] of the density tables.
    """
    S, heat_flow = _field(state, 'S_b', 'S_s'), _field(state, 'Etot_b')
    (S_min, S_max), S_start = tables, np.inf
    if origin:
        try:
            cells = _field(origin, 'S_s')
            limit = 1.5 * cells.min() - 0.5 * cells.max() - _entropy_fall(state, origin)
            if not np.isfinite(limit):
                raise ValueError(f'lowest entropy {limit} J/kg/K')
            S_start = limit
        except INCOMPLETE as error:
            log.warning(f'The start state of SPIDER gives no entropy limit: {error!r}')

    span = S_max - S_min
    lower, upper = min(S_min, S_start) - 0.25 * span, S_max + span
    excess = np.where(np.isfinite(S), np.maximum(lower - S, S - upper), np.inf)
    worst = _worst_node(state, excess)
    if worst:
        node, name = worst
        return ImpossibleStateError(
            f'SPIDER ended with an impossible entropy: {name} has {S[node]:.1f} J/kg/K. '
            f'PROTEUS accepts {lower:.1f} to {upper:.1f}, and the tables hold '
            f'{S_min:.1f} to {S_max:.1f} J/kg/K.'
        )
    if not np.isfinite(heat_flow).all():
        node = int(np.argmin(np.isfinite(heat_flow)))
        return ImpossibleStateError(
            f'SPIDER ended with an impossible heat flow of {heat_flow[node]} W at basic node {node}.'
        )
    return None


def _cell_solidus(state: dict) -> np.ndarray:
    """Solidus [K] at the pressure of each cell, linear between the basic nodes. Pressures that do
    not rise with depth from 0 Pa or more, or a solidus not above 0 K, are a ValueError."""
    pressure_b, pressure_s = _field(state, 'pressure_b'), _field(state, 'pressure_s')
    inside = (pressure_b[:-1] < pressure_s) & (pressure_s < pressure_b[1:])
    if not (inside.all() and 0 <= pressure_b[0] and pressure_b[-1] < np.inf):
        raise ValueError('pressure_b does not rise, or pressure_s is not between its 2 nodes')
    return np.interp(pressure_s, pressure_b, _positive(state, 'solidus_temp_b'))


def _cold_refusal(state: dict, origin: dict | None, smooth_width: float) -> RuntimeError | None:
    """Name the node with an impossible temperature, if there is one.

    No node can be at 0 K or below. Conduction and convection do not cool a cell below the coldest
    node of the start or below the surface. Melt that separates from a mush takes its latent heat
    along and can cool the cell to its solidus, or a little below, because SPIDER smooths the melt
    flux across the solidus. So a cell must not end more than a margin below the lowest of these
    3 temperatures. In SPIDER runs with a draining mush, cells ended up to 210 K below their
    solidus at the default ``matprop_smooth_width`` of 0.01, and up to 754 K at 0.05. The margin
    is 300 K, times ``matprop_smooth_width / 0.01`` above the default. A new mesh does not change
    the temperatures in the start snapshot, so the start is then the state on the old mesh.

    Parameters
    ----------
    state, origin : dict
        SPIDER snapshots at the end and at the start of the call. Without an origin, or with one
        that lacks its temperatures (with a warning), the only limit is 0 K.
    smooth_width : float
        ``matprop_smooth_width`` of the run.
    """
    T = _field(state, 'temp_b', 'temp_s')
    lower, margin = np.zeros(T.size), 300.0 * max(1.0, smooth_width / 0.01)
    possible = np.isfinite(T) & (T > 0)
    # 0 K stops the run, also when the pressure or the solidus is wrong too
    if possible.all():
        solidus = _cell_solidus(state)
        cells = slice(solidus.size + 1, None)
        if origin:
            try:
                coldest = min(_positive(origin, 'temp_s', 'temp_b').min(), T[cells][0])
                lower[cells] = np.maximum(np.minimum(solidus, coldest) - margin, 0.0)
            except INCOMPLETE as error:
                log.warning(f'The start state of SPIDER gives no temperature limit: {error!r}')
    worst = _worst_node(state, np.where(possible, lower - T, np.inf))
    if worst is None:
        return None
    node, name = worst
    return ImpossibleStateError(
        f'SPIDER ended with an impossible temperature: {name} has {T[node]:.1f} K. '
        f'PROTEUS accepts temperatures above 0 K that are not below {lower[node]:.1f} K: for '
        f'a cell, {margin:.0f} K less than the lowest of the coldest node at the start of the '
        f'call, the uppermost cell and the solidus of the cell.'
    )


def _base_refusal(state: dict, origin: dict | None) -> RuntimeError | None:
    """Name the lowest cell when it lost more heat than a liquid base can lose, if that is so.

    Convection and conduction do not cool the lowest cell far below the lowest of 3 entropies: its
    own at the start of the call, that of the cell above it and that of the core edge. Melt that
    leaves a mush can, but no crystals form in the cell while all 3 are above the liquidus at the
    core. It must then not end more than 100 J/kg/K below the lowest of the 3. In full SPIDER runs of
    the Earth and Moon tutorial, good states ended at most 0.2 J/kg/K below it and false ones 107 or
    more. The shorter steps of a new attempt also ended between these values, so an accepted base can
    be too cold by up to 100 J/kg/K. Without an ``origin`` (no start snapshot) only the cell above
    and the core edge count.
    """
    S, liquidus = _field(state, 'S_s'), _positive(state, 'liquidus_b')[-1]
    around = {'the cell above it': S[-2], 'the core edge': _field(state, 'S_b')[-1]}
    if origin:
        around['the node at the start of the call'] = _field(origin, 'S_s')[-1]
    limit = min(around.values()) - 100.0
    if min(around.values()) <= liquidus or S[-1] >= limit:
        return None
    liquids = ', '.join(f'{name} ({value:.1f})' for name, value in around.items())
    return ImpossibleStateError(
        f'SPIDER ended with an impossible entropy: staggered node {S.size - 1} at '
        f'{_field(state, "pressure_s")[-1]:.3e} Pa has {S[-1]:.1f} J/kg/K. PROTEUS accepts '
        f'{limit:.1f} or more, because these are above the liquidus of {liquidus:.1f}: {liquids}.'
    )


def _check_form(state: dict, origin: dict | None, num_levels: int) -> None:
    """Raise a ValueError when the state is not later than its origin, has other than
    ``num_levels`` basic nodes, or lacks a value that the next call needs."""
    end = float(state['time_years'])
    # An origin without a time gives nan, so the error does not blame the end state for it
    begin = float(origin.get('time_years', np.nan)) if origin else 0.0
    if not ((begin < end if origin else begin <= end) and end < np.inf):
        raise ValueError(f'the call goes from {begin} to {end} yr')
    levels = _field(state, 'S_b').size
    if levels != num_levels:
        raise ValueError(f'the state has {levels} levels and not {num_levels}')
    _field(state, 'S_s', 'pressure_b', 'pressure_s', 'Etot_b')
    _positive(state, 'capacitance_s')  # the next call divides by it


def _state_refusal(
    dirs: dict, config: Config, start: bytes | None = None
) -> RuntimeError | None:
    """Say why the newest SPIDER state cannot be used, or return None when it can.

    Parameters
    ----------
    dirs : dict
        Directories of the run.
    config : Config
        PROTEUS configuration.
    start : bytes, optional
        Content of the snapshot that SPIDER started from. None when it started from a new
        entropy.

    Returns
    -------
    RuntimeError or None
        An `ImpossibleStateError` that names the node outside the limits of `_entropy_refusal`,
        `_cold_refusal` or `_base_refusal`. A RuntimeError when the state is no later than the
        start or has other levels than the run, or when the file is missing or lacks a value that
        the checks or the next call need. With ``interior_energetics.const_properties``, which has
        no tables and no solidus, only the fields of the entropy limits must be there.

    Raises
    ------
    ValueError
        When the density tables give no entropy limits, which no further attempt repairs.
    """
    snapshots = _snapshots(dirs)
    if not snapshots:
        return RuntimeError(f'SPIDER wrote no snapshot in {dirs["output/data"]}')
    interior = config.interior_energetics
    if not interior.const_properties:
        tables = _entropy_range(_resolve_spider_eos_dir(dirs, config))
    try:
        state = json.loads(Path(snapshots[-1]).read_bytes())
        origin = json.loads(start) if start else None
        refusal = None
        if not interior.const_properties:
            refusal = (
                _entropy_refusal(state, origin, tables)
                or _cold_refusal(state, origin, interior.spider.matprop_smooth_width)
                or _base_refusal(state, origin)
            )
        if refusal is None:
            _check_form(state, origin, interior.num_levels)
        return refusal
    except INCOMPLETE as error:
        return RuntimeError(f'SPIDER wrote an incomplete snapshot {snapshots[-1]}: {error!r}')


def RunSPIDER(
    dirs: dict,
    config: Config,
    hf_all: pd.DataFrame,
    hf_row: dict,
    interior_o: Interior_t,
    mesh_file: str | None = None,
):
    """
    Wrapper function for running SPIDER.
    This wrapper handles cases where SPIDER fails to find a solution. A state that
    `_state_refusal` refuses counts as a failed attempt. When no attempt is good, the call raises
    an `ImpossibleStateError` if at least 1 attempt gave an impossible state, else a RuntimeError.
    """

    # parameters
    max_attempts = 8  # maximum number of attempts (was 5)
    step_sf = 1.0  # step scale factor at attempt 1
    atol_sf = 1.0  # tolerance scale factor at attempt 1

    # tracking
    spider_success = False  # success?
    attempts = 0  # number of attempts so far
    impossible = None  # last attempt with an impossible state

    # snapshots at the start of the call, and the content of the newest, for the next attempt
    before = _snapshots(dirs)
    start = Path(before[-1]) if before else None
    start_content = start.read_bytes() if start else None

    # make attempts
    while not spider_success:
        attempts += 1
        log.debug('Attempt %d' % attempts)

        # only with ic = 2 SPIDER starts from the snapshot; from a new entropy it must write a
        # new one, so the old one cannot stay for the check
        origin = start_content if interior_o.ic == 2 else None

        # after a failure or an error the snapshots are again those of the start
        try:
            if start and origin is None:
                start.unlink()
            finished = _try_spider(
                dirs,
                config,
                interior_o.ic,
                hf_all,
                hf_row,
                step_sf,
                atol_sf,
                mesh_file=mesh_file,
                interior_o=interior_o,
            )
            refusal = _state_refusal(dirs, config, origin) if finished else None
            spider_success = finished and refusal is None
        finally:
            if not spider_success:
                for path in set(_snapshots(dirs)).difference(before):
                    os.remove(path)
                if start and (not start.exists() or start.read_bytes() != start_content):
                    with atomic_target(str(start)) as partial:
                        Path(partial).write_bytes(start_content)

        if refusal:
            log.warning(refusal)
            if isinstance(refusal, ImpossibleStateError):
                impossible = refusal

        if spider_success:
            # success
            log.debug('Attempt %d succeeded' % attempts)
        else:
            # failure
            log.warning('Attempt %d failed' % attempts)
            if attempts >= max_attempts:
                # give up
                log.error('Giving up after %d attempts' % attempts)
                break
            else:
                # try again with smaller timestep and looser tolerance.
                # Use gentler scaling (0.3x step, 5x tol) so more attempts
                # remain in a useful parameter range. The old 0.1x/10x
                # scaling exhausted useful ranges in 3 attempts.
                step_sf *= 0.3
                atol_sf *= 5.0
                log.warning(
                    'Retrying with step_sf=%.2e, atol_sf=%.2e',
                    step_sf,
                    atol_sf,
                )

    # check status
    if spider_success:
        # success after some attempts
        return True
    else:
        # failure of all attempts
        cause = impossible or refusal
        error = (ImpossibleStateError if impossible else RuntimeError)(
            'An error occurred when executing SPIDER (made %d attempts)' % attempts
            + (f'. {cause}' if cause else '')
        )
        UpdateStatusfile(dirs, 21, reason=str(error) if impossible else None)
        raise error


def ReadSPIDER(
    dirs: dict,
    config: Config,
    R_int: float,
    interior_o: Interior_t,
    surface_d: float | None = None,
):
    """
    Read variables from last SPIDER output JSON file into a dictionary

    `surface_d` is the conductive skin thickness in effect [m], recorded as
    `boundary_layer_thickness`; None takes the configured value.
    """

    # Store variables in this dict
    output = {}

    ### Read in last SPIDER base parameters
    sim_time = get_all_output_times(dirs['output'])[-1]  # yr, as an integer value

    # load data file
    json_path = os.path.join(dirs['output/data'], '%.0f.json' % sim_time)
    json_file = MyJSON(json_path)
    if json_file.data_d is None:
        UpdateStatusfile(dirs, 21)
        raise ValueError("JSON file '%s' could not be loaded" % json_path)

    # Use the precise time from inside the JSON (not the llround'd filename).
    # SPIDER stores full-precision time as 'time_years'. The filename is
    # llround(time_years), which loses sub-year precision; using it would
    # desync PROTEUS (advancing by dtswitch) from SPIDER (which evolves
    # only to the poststep-change truncation point).
    sim_time = float(json_file.get_dict(['time_years']))

    # read scalars
    json_keys = {
        'M_mantle_liquid': ('atmosphere', 'mass_liquid'),
        'M_mantle_solid': ('atmosphere', 'mass_solid'),
        'M_mantle': ('atmosphere', 'mass_mantle'),
        'M_core': ('atmosphere', 'mass_core'),
        'T_magma': ('atmosphere', 'temperature_surface'),
        'Phi_global': ('rheological_front_phi', 'phi_global'),
        'F_int': ('atmosphere', 'Fatm'),
        'RF_depth': ('rheological_front_dynamic', 'depth'),
    }

    # Fill the new dict with scalars, and scale values as required
    for key in json_keys:
        output[key] = float(json_file.get_dict_values(json_keys[key]))
    output['RF_depth'] /= R_int

    # read arrays
    area_b = json_file.get_dict_values(['data', 'area_b'])
    Hradio_s = json_file.get_dict_values(['data', 'Hradio_s'])
    Htidal_s = json_file.get_dict_values(['data', 'Htidal_s'])

    # Arrays at current time
    interior_o.phi = np.array(json_file.get_dict_values(['data', 'phi_s']))
    interior_o.density = np.array(json_file.get_dict_values(['data', 'rho_s']))
    interior_o.radius = np.array(json_file.get_dict_values(['data', 'radius_b']))
    interior_o.visc = np.array(json_file.get_dict_values(['data', 'visc_b']))[1:]
    interior_o.mass = np.array(json_file.get_dict_values(['data', 'mass_s']))
    interior_o.temp = np.array(json_file.get_dict_values(['data', 'temp_s']))
    interior_o.pres = np.array(json_file.get_dict_values(['data', 'pressure_s']))

    vshell = json_file.get_dict_values(['data', 'volume_s'])
    mshell = interior_o.density * vshell
    # SPIDER heats the mass rho_s * volume_s in each shell (matprop.c, rhs.c).
    output['Q_radio_W'] = float(np.dot(Hradio_s, mshell))
    output['Q_tidal_W'] = float(np.dot(Htidal_s, mshell))
    output['F_radio'] = output['Q_radio_W'] / area_b[0]
    output['F_tidal'] = output['Q_tidal_W'] / area_b[0]

    # Entropy at each layer [J kg-1 K]
    entropy = np.array(json_file.get_dict_values(['data', 'S_s']))

    # Get density of pure-melt at each layer
    rho_melt_arr = np.ones_like(interior_o.pres)
    for i in range(len(interior_o.pres)):
        rho_melt_arr[i] = interp_rho_melt(
            entropy[i], interior_o.pres[i], interior_o.lookup_rho_melt
        )

    # Determine volume of melt at each layer
    vmelt = interior_o.phi * mshell / rho_melt_arr

    # Total volume of each layer
    volume_mantle = np.sum(vshell)

    # Global melt fraction by volume
    output['Phi_global_vol'] = min(1.0, max(0.0, np.sum(vmelt) / volume_mantle))

    # Get estimate of potential temperature
    Fconv = json_file.get_dict_values(['data', 'Jconv_b'])
    Fcond = json_file.get_dict_values(['data', 'Jcond_b'])
    for i in range(len(Fconv)):
        if Fconv[i] > Fcond[i]:
            break
    i = min(i, len(interior_o.temp) - 1)
    output['T_pot'] = float(interior_o.temp[i])

    # Core (CMB) temperature: last staggered node (SPIDER ordering is surface-to-CMB)
    output['T_cmb'] = float(interior_o.temp[-1])

    # Temperature at the CMB basic node itself (last basic node in the surface-to-CMB order)
    output['T_cmb_node'] = float(json_file.get_dict_values(['data', 'temp_b'])[-1])

    # Core (CMB) pressure and heat flux: last basic node (SPIDER ordering is surface-to-CMB)
    output['P_cmb'] = float(json_file.get_dict_values(['data', 'pressure_b'])[-1])
    output['F_cmb'] = float(json_file.get_dict_values(['data', 'Jtot_b'])[-1])

    # Total thermal energy E_th = sum(mass_i * Cp_i * T_i).
    #
    # Mass: use interior_o.mass (SPIDER's structure-integrated mass)
    # rather than density*volume, which disagrees at surface nodes
    # due to Adams-Williamson vs Wolf-Bower table density differences.
    #
    # Cp: read SPIDER's cp_s field from JSON, which includes the
    # latent-blend formula Cp_mix = (S_liq-S_sol)/(T_liq-T_sol)*T_mid,
    # capturing the latent-heat contribution in the mushy zone.
    # Falls back to P-S Cp tables or hardcoded 1200 J/kg/K if cp_s
    # is unavailable.
    try:
        cp_est = np.full_like(interior_o.temp, 1200.0)

        # Preferred path: read SPIDER's cp_s directly from JSON.
        cp_s_arr = None
        try:
            cp_s_arr = np.array(json_file.get_dict_values(['data', 'cp_s']))
            if cp_s_arr.shape != interior_o.temp.shape:
                log.warning(
                    'SPIDER cp_s shape %s != temp_s shape %s, ignoring',
                    cp_s_arr.shape,
                    interior_o.temp.shape,
                )
                cp_s_arr = None
        except (KeyError, AttributeError, Exception):
            cp_s_arr = None

        if cp_s_arr is not None:
            cp_est = cp_s_arr.astype(float)
        else:
            # Fallback: phase-blend the wrapper-side P-S Cp tables.
            have_cp_tables = (
                getattr(interior_o, 'lookup_cp_solid', None) is not None
                and getattr(interior_o, 'lookup_cp_melt', None) is not None
            )
            if have_cp_tables:
                log.debug(
                    'SPIDER cp_s not in JSON, falling back to wrapper-side '
                    'linear blend of P-S Cp tables (v3 convention)'
                )
                for i in range(len(interior_o.temp)):
                    cp_solid = _interp_ps_lookup(
                        entropy[i], interior_o.pres[i], interior_o.lookup_cp_solid
                    )
                    cp_melt = _interp_ps_lookup(
                        entropy[i], interior_o.pres[i], interior_o.lookup_cp_melt
                    )
                    phi_i = float(np.clip(interior_o.phi[i], 0.0, 1.0))
                    cp_est[i] = (1.0 - phi_i) * cp_solid + phi_i * cp_melt
            else:
                log.warning(
                    'SPIDER E_th: cp_s not in JSON and no wrapper Cp tables '
                    'loaded, falling back to Cp = 1200 J/kg/K. Helpfile E_th '
                    'will be biased low by ~25-30 %.'
                )

        E_th = float(np.sum(interior_o.mass * cp_est * interior_o.temp))
        output['E_th_mantle'] = E_th
        # Effective Cp: mass-weighted average of per-shell Cp.
        total_mass = float(np.sum(interior_o.mass))
        Cp_eff = float(np.sum(interior_o.mass * cp_est)) / max(total_mass, 1.0)
        output['Cp_eff'] = Cp_eff
    except Exception as e:
        log.warning('SPIDER E_th computation failed: %s', e)
        output['E_th_mantle'] = 0.0
        output['Cp_eff'] = 1200.0

    # The F_int positivity clamp under planet.prevent_warming lives in
    # interior_energetics.wrapper.run_interior so all backends share one
    # limiter path.

    # Boundary layer thickness: the conductive skin in effect
    if surface_d is None:
        surface_d = config.atmos_clim.surface_d
    output['boundary_layer_thickness'] = surface_d

    # Check NaNs
    if np.isnan(output['T_magma']):
        UpdateStatusfile(dirs, 21)
        raise ValueError('Magma ocean temperature is NaN')

    return sim_time, output
