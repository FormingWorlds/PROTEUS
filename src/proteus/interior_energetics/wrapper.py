# Generic interior wrapper
from __future__ import annotations

import gc
import logging
import os
import shutil
import sys
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import scipy.optimize as optimise

from proteus.interior_energetics.common import (
    _SPIDER_EOS_MELTING_CURVES,
    _SPIDER_EOS_PHASE_FILES,
    ANCHOR_PASSTHROUGH_ERRORS,
    InitialConditionError,
    Interior_t,
    MissingMeltingCurveError,
    _mantle_note,
    finish_snapshot,
    solve_superliquidus_entropy_from_tables,
)
from proteus.interior_energetics.core_transition import (
    MantleBaseError,
    is_level_row,
    write_transition_columns,
)
from proteus.interior_energetics.melting_guard import (
    LIMITS_FILE,
    MARGIN,
    check_structure,
    file_range,
    last_valid,
    lower_end,
    ordered_to,
    read_pt_curve,
    write_limits,
)
from proteus.interior_struct.common import solvus_radius
from proteus.outgas.wrapper import calc_target_elemental_inventories
from proteus.utils.constants import (
    TDEP_EOS_PREFIXES,
    M_earth,
    R_earth,
    noble_gases,
    vol_element_list,
)
from proteus.utils.helper import (
    MissingDataError,
    ReadStatus,
    UpdateStatusfile,
    energetics_eos_key,
)
from proteus.utils.julia_env import exit_if_stopped, run_was_stopped
from proteus.utils.phys import surface_gravity

if TYPE_CHECKING:
    from proteus.config import Config

# Counter for consecutive Zalmoxis convergence failures during time evolution.
# Reset on each successful structure update. Crash after max_consecutive.
#
# The consecutive-failure counters live on the per-run Interior_t state
# object (interior_energetics/common.py), so concurrent Proteus
# instances in one Python process cannot share failure streaks. The
# abort thresholds below are immutable and stay module-level.
# Allow up to 8 consecutive Zalmoxis failures before aborting. Consecutive
# `pressure=False, density=False, mass=False` streaks can occur transiently;
# 8 retries give recoverable streaks room to recover without hiding a genuine
# deadlock.
_ZALMOXIS_MAX_CONSECUTIVE_FAILS = 8

# Post-acceptance mass-anchor tolerance enforced on every Zalmoxis-success
# boundary in update_structure_from_interior. Zalmoxis' internal
# solver_tol_outer (default 3e-3) is a numerical convergence target,
# not a coupling contract: it leaves room for ~0.3 % drift between
# hf_row['M_int'] and the dry mass target. This wrapper-level guard
# sets the contract to 3e-3 (0.3 %), matching Zalmoxis' own
# tolerance_outer noise floor on hot mantle profiles. A tighter 1e-3
# target collides with Zalmoxis' fixed-point band, so it is not used here.
# The <0.1 % mass conservation contract is delivered by the Newton + brentq
# bracketing in Zalmoxis' outer loop, not by this wrapper guard.
# This guard remains a safety net against off-attractor results
# (9-15 % off target) and gross corruption.
_ZALMOXIS_MASS_ANCHOR_TOL = 3e-3

# Relative tolerance on the monotonic-radius guard enforced on dynamic
# structure re-solves under the super-liquidus adiabat IC. A fully molten
# super-liquidus start can only cool and crystallise, so the solid-body R_int
# is physically non-increasing; any recorded rise is a structure-solver
# cross-table representation artifact (the IC adiabat is a P-T table while the
# evolved interior_o.temp is a P-S representation). The tolerance is tiny so a
# rise is only accepted when it is within floating-point noise of the running
# minimum, and a genuine representation up-step is rejected.
_MONOTONIC_RINT_REL_TOL = 1e-9

# Runtime cooling discriminator for the monotonic-radius guard. The guard
# rejects an R_int up-step under the super-liquidus adiabat IC only while the
# interior is cooling over the step. The up-step is accepted instead when the
# discriminator detects heating between structure decisions, so a genuine
# re-inflation is not clamped as a representation artifact. The accept criterion
# is purely the observed thermal change below, not an assumed heating mechanism.
# The interior counts as re-inflating when the mantle is heating: T_magma has
# risen beyond _REINFLATE_TMAGMA_REL_TOL relative to the last structure decision,
# or the global melt fraction Phi has risen beyond _REINFLATE_PHI_ABS_TOL as
# melt returns. Both thresholds sit above solver step-to-step noise and well
# below the re-solve trigger deltas (dT/T ~ 0.03, dPhi ~ 0.05), so real heating
# is caught while numerical jitter is not.
_REINFLATE_TMAGMA_REL_TOL = 1e-4
_REINFLATE_PHI_ABS_TOL = 1e-3

# A step the mass escape keeps warns above dR/R = slope * dM/M + offset, dM/M from the reached mass.
# Measured up-steps: dM/M 0.07 to 0.19, dR/R / dM/M 0.72 to 0.94; not measured near the anchor.
# The offset (bound floor) is above the largest measured artefact, 7.2e-4, so it does not warn.
_MASS_ESCAPE_RADIUS_SLOPE = 2.0
_MASS_ESCAPE_RADIUS_OFFSET = 1e-3

# Dissolved-volatile species whose mantle mass fraction drives the
# composition-change structure trigger. Single source of truth: the trigger that
# reads these fractions and the sentinel refresh that records them iterate this
# same tuple, so the comparison baseline can never cover a different species set
# than the trigger checks.
_COMPOSITION_SENTINEL_SPECIES = ('H2O', 'H2')

# Abort threshold for consecutive SPIDER CVode failures during time
# evolution; the counter resets on each successful SPIDER call.
_SPIDER_MAX_CONSECUTIVE_FAILS = 3

# Abort threshold for consecutive failed Aragog calls; the counter resets on
# each successful Aragog call.
_ARAGOG_MAX_CONSECUTIVE_FAILS = 3

# Per-call energy columns that a skipped Aragog step sets to 0.
_ARAGOG_CALL_ENERGY_KEYS = (
    'step_dE_F_int_J',
    'step_dE_F_cmb_J',
    'step_dE_Q_radio_J',
    'step_dE_Q_tidal_J',
    'step_dE_Q_radio_cons_J',
    'step_dE_Q_tidal_cons_J',
    'step_solver_residual_J',
    'step_dE_compression_J',
    'step_dE_state_heat_J',
    'step_dE_core_J',
    'step_dE_struct_core_J',
)

# Physical band for retained impact kinetic energy in giant-impact re-melts.
# Values outside this range indicate initial conditions dominate collision energy.
_REMELT_RETAINED_BAND = (0.01, 1.0)

log = logging.getLogger('fwl.' + __name__)


def get_core_density(config: Config, hf_row: dict) -> float:
    """Resolve core density: numerical value from config, or from hf_row if 'self'."""
    val = config.interior_struct.core_density
    if val == 'self':
        return float(hf_row.get('core_density', 10738.0))
    return float(val)


def get_core_heatcap(config: Config, hf_row: dict) -> float:
    """Resolve core heat capacity: numerical value from config, or from hf_row if 'self'."""
    val = config.interior_struct.core_heatcap
    if val == 'self':
        return float(hf_row.get('core_heatcap', 450.0))
    return float(val)


def update_gravity(hf_row: dict):
    """Set the column ``gravity`` [m s-2] to G ``M_int`` / ``R_int``^2.

    Parameters
    ----------
    hf_row : dict
        Helpfile row with ``M_int`` [kg] and ``R_int`` [m]; ``R_int`` must be greater
        than zero. A missing column raises KeyError, and a zero Python float ``R_int``
        raises ZeroDivisionError (see ``utils.phys.surface_gravity``).
    """
    hf_row['gravity'] = surface_gravity(hf_row['M_int'], hf_row['R_int'])


class StructureMassError(RuntimeError):
    """The mantle of the dummy structure or of the energetics step is not a valid mass."""


def apply_structure_mass(config: Config, hf_row: dict):
    """Set ``M_int`` and ``M_mantle`` of the row after an energetics step.

    With the dummy structure and a recorded structure mass ``M_int_struct`` other than 0,
    the interior mass is that structure mass and the mantle is it less ``M_core``; the
    liquid and solid mantle are scaled by the same factor, so the melt share of the
    energetics output holds. Otherwise ``M_int = M_mantle + M_core`` of the energetics output.
    Aragog's trapezoid integral of the uniform-density profile on N = ``num_levels`` radii
    has a relative error of at most 1 / (2 (N - 1)^2); its mantle may differ by twice that.

    Parameters
    ----------
    config : Config
        PROTEUS configuration.
    hf_row : dict
        Helpfile row after the energetics step. Read: ``M_int_struct``, ``M_mantle``,
        ``M_core`` [kg]. Written: ``M_int``, ``M_mantle``, and ``M_mantle_liquid`` and
        ``M_mantle_solid`` scaled to the new mantle [kg].

    Raises
    ------
    StructureMassError
        On a dummy structure with ``M_int_struct`` other than 0, before any write, when the
        structure mantle or the energetics mantle is not finite and positive, or when
        Aragog's mantle differs from the structure mantle by more than 1 / (N - 1)^2.
    """
    m_struct = float(hf_row.get('M_int_struct') or 0.0)
    if config.interior_struct.module != 'dummy' or m_struct == 0.0:
        hf_row['M_int'] = hf_row['M_mantle'] + hf_row['M_core']
        return
    m_mantle = m_struct - hf_row['M_core']
    m_out = float(hf_row['M_mantle'])
    module = config.interior_energetics.module
    if not 0.0 < m_mantle < np.inf:
        raise StructureMassError(
            f'The dummy structure mantle M_int_struct - M_core = {m_mantle!r} kg is not '
            'finite and positive.'
        )
    if not 0.0 < m_out < np.inf:
        raise StructureMassError(
            f'The {module} mantle mass {m_out!r} kg is not finite and positive.'
        )
    cells2 = (config.interior_energetics.num_levels - 1) ** 2
    if module == 'aragog' and abs(m_out - m_mantle) * cells2 > m_mantle:
        raise StructureMassError(
            f'The aragog mantle mass {m_out:.9e} kg differs from the dummy structure mantle '
            f'{m_mantle:.9e} kg by more than 1 / (N - 1)^2 = {1.0 / cells2:.3e}.'
        )
    # Both parts before any write, so that a row without one of them stays as it was.
    scale = m_mantle / m_out
    liquid, solid = hf_row['M_mantle_liquid'] * scale, hf_row['M_mantle_solid'] * scale
    hf_row['M_int'], hf_row['M_mantle'] = m_struct, m_mantle
    hf_row['M_mantle_liquid'], hf_row['M_mantle_solid'] = liquid, solid


def _prevent_warming_clamp_active(config: Config) -> bool:
    """Return True iff the early T_magma = min(new, prev) ratchet should fire.

    The clamp is enabled by ``planet.prevent_warming``. The runaway-T fallback
    elsewhere in run_interior remains active regardless. The user-facing
    advisory at config-load time and at run start (see config/_config.py and
    utils/terminate.py) flags the energy-conservation caveats associated with
    this clamp.
    """
    return bool(config.planet.prevent_warming)


def _use_superliquidus_adiabat_ic(config: Config) -> bool:
    """Return True iff the IC structure solve should integrate against the
    super-liquidus adiabat ``T(P)`` rather than the linear-in-r guess.

    The adiabat-anchored IC keeps the planet radius maximal at ``t = 0`` for any
    Zalmoxis structure run started on a fully molten super-liquidus adiabat. It
    fires for the Zalmoxis structure module with ``temperature_mode =
    'liquidus_super'`` on every energetics backend except SPIDER, which supplies
    its own ``T(r)`` through entropy evolution and so does not need the
    pressure-indexed adiabat hand-off.

    Parameters
    ----------
    config : Config
        PROTEUS configuration.

    Returns
    -------
    bool
        True when the super-liquidus adiabat IC re-solve applies.
    """
    return (
        config.interior_struct.module == 'zalmoxis'
        and config.planet.temperature_mode == 'liquidus_super'
        and config.interior_energetics.module != 'spider'
    )


def calculate_core_mass(hf_row: dict, config: Config):
    """
    Calculate the core mass of the planet.

    ``core_frac`` is cubed as a fraction of the planet radius, so this is
    only valid when ``core_frac_mode == 'radius'``. The only structure
    path that reaches this function is ``interior_struct.module ==
    'spider'``, for which the config validator rejects
    ``core_frac_mode = 'mass'``. The guard below makes that dependency
    explicit so a relaxed validator cannot silently cube a mass fraction
    as a radius fraction.
    """
    if config.interior_struct.core_frac_mode != 'radius':
        raise RuntimeError(
            'calculate_core_mass cubes core_frac as a radius fraction, but '
            'core_frac_mode=%r; this path requires radius mode.'
            % config.interior_struct.core_frac_mode
        )
    rho_core = get_core_density(config, hf_row)
    hf_row['R_core'] = hf_row['R_int'] * config.interior_struct.core_frac
    hf_row['core_density'] = rho_core
    hf_row['core_heatcap'] = get_core_heatcap(config, hf_row)
    hf_row['M_core'] = rho_core * 4.0 / 3.0 * np.pi * hf_row['R_core'] ** 3.0


def update_planet_mass(hf_row: dict):
    """
    Calculate total planet mass, M_planet = M_int - M_dissolved_target + M_ele.

    Whole-planet volatile element accounting (issue #677): M_ele sums over
    ``vol_element_list + noble_gases``, so oxygen is included.

    The atmospheric and dissolved O mass produced by CALLIOPE (from fO2) is
    therefore counted in M_planet through M_ele, keeping the bookkeeping
    symmetric so M_atm cannot exceed M_planet at high H budgets. The part
    ``O_kg_from_silicate`` is taken off, because ``M_int - M_dissolved_target`` still holds it.

    The rock-forming elements of ``vap_element_list`` are deliberately NOT
    summed here. Rock vapour is added to the atmosphere without being
    debited from the interior.

    Mantle FeO-bound oxygen remains implicit in the PALEOS density
    tables that drive ``M_int``; we don't double-count it here.

    With ``interior_struct.zalmoxis.dry_mantle = false`` the structure target
    keeps the dissolved inventory, so ``M_int`` holds it as well as ``M_ele``.
    ``M_dissolved_target``, the dissolved element mass inside the target of the
    last accepted structure solve, is taken off ``M_int`` so that this mass
    counts once. Between solves ``M_int`` is the interior module's integral of
    the last solved structure, so the value of that solve is taken off even
    while outgassing moves volatiles between the melt and the atmosphere.
    Totals that change without leaving the planet between solves,
    such as an oxygen inventory derived from the fO2 buffer, move M_planet
    until the next solve, as with a dry mantle. ``M_dissolved_target`` is 0
    with a dry mantle and with another structure module.
    """
    from proteus.interior_struct.common import stored_dissolved_target

    # Update total element mass.
    hf_row['M_ele'] = 0.0
    for e in vol_element_list + noble_gases:
        hf_row['M_ele'] += float(hf_row.get(e + '_kg_total', 0.0))
    hf_row['M_ele'] -= float(hf_row.get('O_kg_from_silicate', 0.0))

    # Add to total planet mass
    M_dissolved = stored_dissolved_target(hf_row)
    hf_row['M_planet'] = hf_row['M_int'] - M_dissolved + hf_row['M_ele']


def get_nlevb(config: Config):
    """
    Get number of interior basic-nodes (level edges) from config.
    """
    match config.interior_energetics.module:
        case 'spider':
            return int(config.interior_energetics.num_levels)
        case 'aragog':
            return int(config.interior_energetics.num_levels)
        case 'boundary':
            # The adiabat melt model hands the tides modules num_levels - 1 shells.
            if config.interior_energetics.boundary.melt_model == 'adiabat':
                return int(config.interior_energetics.num_levels)
            return 2
        case 'dummy':
            return 2
    raise ValueError(f"Invalid interior module selected '{config.interior_energetics.module}'")


def _rectangularize_spider_ps_file(src: str, dst: str) -> None:
    """Read a SPIDER P-S phase-property table and write a strictly
    rectangular version to dst.

    SPIDER's bundled P-S tables (``SPIDER/lookup_data/1TPa-dK09-elec-free/``
    and the corresponding Zenodo 19473625 uploads) are written with a
    ``# 5 NX NY`` header where NX is the number of pressure points per
    entropy slice and NY is the number of entropy slices. The data
    layout iterates P fastest (inner loop) and S slowest (outer loop),
    which matches what Aragog's EntropyEOS expects. HOWEVER, SPIDER's
    table generator produces a tiny P drift across S slices (relative
    drift ~1e-8), because each slice is computed independently from
    the underlying equation of state. SPIDER's own C loader
    (``interp.c::Interp2dCreateAndSet``) works around this by taking
    the first NX rows as the canonical P grid (line 183-188) and
    ignoring the drift. Aragog's Python loader uses
    ``np.unique(P_all)`` which returns ~NX*NY values for the drifted
    grid, and then scipy's ``RegularGridInterpolator`` refuses the
    mismatch with ``ValueError: There are X points and Y values in
    dimension 0``.

    This helper normalises the grid: it snaps every P value to the
    canonical value from the first S slice and every S value to the
    first value in each slice, then writes a clean rectangular file
    that Aragog can load without modification. Bit-level floating-
    point artefacts are eliminated at the level of the 1e-8 drift,
    which is six orders of magnitude below the physical resolution of
    the tables (~1 K in T, ~1 kg/m^3 in rho).
    """
    with open(src) as f:
        header_lines = []
        for _ in range(5):
            header_lines.append(f.readline())

    h = header_lines[0].strip().lstrip('#').split()
    n_head = int(h[0])
    NX = int(h[1])
    NY = int(h[2])

    data = np.genfromtxt(src, skip_header=n_head)
    if data.shape[0] != NX * NY:
        raise ValueError(f'{src}: header says NX*NY = {NX * NY} rows, file has {data.shape[0]}')

    # SPIDER convention: P varies fastest (inner), S varies slowest
    # (outer). First NX rows give the canonical P grid, first row of
    # each block gives the canonical S grid.
    P_canonical = data[:NX, 0]
    S_canonical = data[::NX, 1][:NY]
    Q_matrix = data[:, 2].reshape(NY, NX)

    # Sanity: the drift should be tiny.
    P_all = data[:, 0].reshape(NY, NX)
    max_p_drift = float(np.max(np.abs(P_all - P_canonical)))
    if max_p_drift / max(abs(P_canonical).max(), 1e-30) > 1e-4:
        # Drift larger than 1e-4 relative is not a SPIDER-style rounding
        # artefact; it means the file is genuinely non-rectangular and
        # we cannot rectangularise it safely.
        raise ValueError(
            f'{src}: P grid drift across S slices is {max_p_drift:.3e} '
            f'absolute, > 1e-4 relative. File is not quasi-rectangular '
            f'and cannot be rectangularised.'
        )

    with open(dst, 'w') as out:
        for line in header_lines:
            out.write(line)
        for yi in range(NY):
            S_val = S_canonical[yi]
            for xi in range(NX):
                out.write(f'{P_canonical[xi]:.18e}\t{S_val:.18e}\t{Q_matrix[yi, xi]:.18e}\n')


def _load_spider_ps_phase_table(
    path: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a rectangularized SPIDER P-S phase-property table.

    Reads a 3-column file in SPIDER's canonical P-S format:
      Line 1: ``# n_header NX NY``  (n_header = lines to skip;
              NX = number of P points per S slice;
              NY = number of S slices)
      Line ``n_header``: ``# P_scale S_scale value_scale``
              (multiply column to recover SI units).
    Data layout iterates P fastest (inner), S slowest (outer).

    Returns
    -------
    P_grid : (NX,) float ndarray, P axis in Pa
    S_grid : (NY,) float ndarray, S axis in J/kg/K
    val    : (NX, NY) float ndarray, value(P_i, S_j) in SI units
    """
    with open(path) as f:
        header_lines = [f.readline() for _ in range(5)]

    h = header_lines[0].strip().lstrip('#').split()
    n_head = int(h[0])
    NX = int(h[1])
    NY = int(h[2])
    scales = header_lines[n_head - 1].strip().lstrip('#').split()
    P_scale = float(scales[0])
    S_scale = float(scales[1])
    val_scale = float(scales[2])

    data = np.loadtxt(path, skiprows=n_head)
    if data.shape[0] != NX * NY:
        raise ValueError(f'{path}: header says NX*NY={NX * NY} rows, file has {data.shape[0]}')

    # Reshape as (NY, NX) since S is outer, P is inner; first row of
    # the reshape is one S slice across all P. Transpose to (NX, NY)
    # to match (P_grid, S_grid) ordering.
    P_grid = data[:, 0].reshape(NY, NX)[0, :] * P_scale
    S_grid = data[:, 1].reshape(NY, NX)[:, 0] * S_scale
    val = (data[:, 2].reshape(NY, NX) * val_scale).T  # (NX, NY)
    return P_grid, S_grid, val


def _derive_ps_melting_curve(
    pt_path: str,
    phase_table_path: str,
    target_path: str,
    *,
    label: str = 'curve',
) -> dict:
    """Derive a SPIDER P-S melting curve by inverting a P-T curve through
    an EoS temperature lookup table.

    For each (P_i, T_target_i) in ``pt_path``, find S_i such that
    ``temperature_grid(P_i, S_i) = T_target_i``. Writes the resulting
    (P, S) pairs into ``target_path`` in SPIDER's canonical 2-column
    format with 5 header lines.

    Why this exists
    ---------------
    The WB17 pipeline's runtime entropy-solver melting curve must be
    derived from the user-configured ``interior_struct.melting_dir``
    P-T file, not byte-copied from the upstream WB+2018 distribution.
    This helper keeps the bookkeeping consistent: both the
    lever-rule mushy-zone path (in aragog.py) and the entropy-form
    integrator (via Aragog's EntropyEOS) read from the same canonical
    P-T specification.

    Parameters
    ----------
    pt_path : str
        Path to the configured P-T melting file (column format: P [Pa]
        and T [K], one pair per line, optional ``#``-prefixed comments).
    phase_table_path : str
        Path to the rectangularized SPIDER P-S temperature lookup table
        (``temperature_solid.dat`` for the solidus inversion,
        ``temperature_melt.dat`` for the liquidus).
    target_path : str
        Output path for the derived P-S melting curve.
    label : str, optional
        Short label used in log messages and the warning summary.

    Returns
    -------
    dict
        Diagnostic summary with keys:
          - ``n_points``: number of (P, S) pairs written
          - ``n_clipped_below``: count of T_target points below the
            lookup grid's T floor at the corresponding P (S clipped
            to S_min)
          - ``n_clipped_above``: count of T_target points above the
            lookup grid's T ceiling (S clipped to S_max)
          - ``max_inversion_residual_K``: maximum |T_recovered -
            T_target| over all clean inversions (excludes clipped
            points). A round-trip sanity metric.
          - ``P_valid_to``: pressure [Pa] of the last row before the first one
            at or above the T ceiling of the table; rows outside its P grid are left out
          - ``curve``: the written pressures [Pa] and entropies [J/kg/K]

    Notes
    -----
    Inversion is 1D linear interpolation in S at fixed P, evaluated
    on the EoS's S grid. Temperature is monotonically increasing in
    S at fixed P for both phase tables (entropy increases with T at
    fixed P, by the second law), so a linear interp is well-posed
    without bracketing acrobatics. Resolution is set by the EoS S
    grid (~125 points for the standard 1TPa-dK09 lookup), giving
    ~10 K precision in T at 100 GPa.
    """
    P_target, T_target = read_pt_curve(pt_path)

    P_grid, S_grid, T_grid = _load_spider_ps_phase_table(phase_table_path)
    # Leave out the rows outside the grid: clipped to its edge, they would repeat 1 pressure.
    inside = (P_target >= P_grid[0]) & (P_target <= P_grid[-1])
    n_p_outside = int(np.sum(~inside))
    if n_p_outside:
        log.warning(
            'derive_ps_melting %s: %d/%d P points outside EoS P grid [%.3e, %.3e] Pa, left out',
            label,
            n_p_outside,
            len(P_target),
            P_grid[0],
            P_grid[-1],
        )
    P_target, T_target = P_target[inside], T_target[inside]
    if len(P_target) < 2:
        rows = '1 row' if len(P_target) else '0 rows'
        raise ValueError(
            f'{pt_path}: {rows} inside the pressures of {phase_table_path}, needs 2'
        )

    # For each P_target, build T(S) at that P by interpolating the
    # T_grid in P, then linearly interp T_target -> S.
    n_clip_below = 0
    n_clip_above = 0
    at_ceiling = np.zeros(len(P_target), dtype=bool)
    residuals = []
    S_out = np.empty_like(P_target)
    # Pre-find P bracket indices for efficiency
    p_idx = np.searchsorted(P_grid, P_target, side='right') - 1
    p_idx = np.clip(p_idx, 0, len(P_grid) - 2)
    P_lo = P_grid[p_idx]
    P_hi = P_grid[p_idx + 1]
    w = (P_target - P_lo) / (P_hi - P_lo)

    for i in range(len(P_target)):
        # T column at P_target[i] from linear interp in P
        T_col = (1 - w[i]) * T_grid[p_idx[i], :] + w[i] * T_grid[p_idx[i] + 1, :]
        # Monotone in S? Verify and warn if not.
        if np.any(np.diff(T_col) <= 0):
            # Locally non-monotonic: usually a cold-end EoS artefact.
            # Sort by T for the interp; this picks the principal branch.
            order = np.argsort(T_col)
            T_col_sorted = T_col[order]
            S_sorted = S_grid[order]
        else:
            T_col_sorted = T_col
            S_sorted = S_grid

        at_ceiling[i] = T_target[i] >= T_col_sorted[-1] * (1.0 - MARGIN)
        if T_target[i] < T_col_sorted[0]:
            S_out[i] = S_sorted[0]
            n_clip_below += 1
        elif T_target[i] > T_col_sorted[-1]:
            S_out[i] = S_sorted[-1]
            n_clip_above += 1
        else:
            S_out[i] = float(np.interp(T_target[i], T_col_sorted, S_sorted))
            # Round-trip residual: re-interpolate T at the recovered S.
            T_back = float(np.interp(S_out[i], S_grid, T_col))
            residuals.append(abs(T_back - T_target[i]))

    if n_clip_below or n_clip_above:
        log.warning(
            'derive_ps_melting %s: clipped %d points below T grid floor and '
            '%d points above T ceiling',
            label,
            n_clip_below,
            n_clip_above,
        )

    # Write SPIDER canonical 2-column P-S file. Use the same scaling
    # factors as the WB+2018 distribution (P_scale=1e9, S_scale=K_B*N_A
    # for MgSiO3 = 4824266.85) so existing loaders accept the file
    # unchanged.
    P_scale = 1.0e9
    S_scale = 4824266.84604467  # = R_universal * 1000 / M_MgSiO3, hard-coded in WB17 dist
    P_nondim = P_target / P_scale
    S_nondim = S_out / S_scale

    with open(target_path, 'w') as out:
        out.write(f'# 5 {len(P_target)}\n')
        out.write('# Pressure [nondim], Entropy [nondim]\n')
        out.write('# column * scaling factor = SI units: Pressure [Pa], Entropy [J/kg/K]\n')
        out.write('# scaling factors (constant) for each column given on line below\n')
        out.write(f'# {P_scale} {S_scale}\n')
        for p, s in zip(P_nondim, S_nondim):
            out.write(f'{p:.18e} {s:.18e}\n')

    summary = {
        'n_points': len(P_target),
        'n_clipped_below': n_clip_below,
        'n_clipped_above': n_clip_above,
        'max_inversion_residual_K': float(max(residuals)) if residuals else 0.0,
        'P_valid_to': last_valid(P_target, at_ceiling),
        'curve': (P_target, S_out),
    }
    log.info(
        'derive_ps_melting %s: wrote %d points to %s; max inversion residual %.3f K',
        label,
        summary['n_points'],
        target_path,
        summary['max_inversion_residual_K'],
    )
    return summary


def _override_melting_curves_from_pt(
    eos_dir: str,
    solidus_pt_path: str,
    liquidus_pt_path: str,
    *,
    label_prefix: str = '',
    name: str = '',
) -> None:
    """Replace existing P-S melting curves in ``eos_dir`` with derivations
    from the configured P-T file.

    This is the single-source-of-truth glue: regardless of whether
    the P-S melting curves were byte-copied from the WB+2018 distribution
    (Case 2), inherited from the SPIDER submodule fallback (Case 3), or
    auto-generated by Zalmoxis (Case 1, PALEOS path), we overwrite them
    with derivations from the user-configured ``melting_dir`` P-T pair.

    Sanity prints the in-grid round-trip residual, the number of clipped
    points, and the change in T_sol(135 GPa) before/after the override
    (when applicable). All warnings flow through the standard logger.

    Writes the valid pressure range of the set ``name`` to
    ``melting_guard.LIMITS_FILE`` in ``eos_dir``, after both curves.
    """
    sol_target = os.path.join(eos_dir, 'solidus_P-S.dat')
    liq_target = os.path.join(eos_dir, 'liquidus_P-S.dat')
    sol_phase = os.path.join(eos_dir, 'temperature_solid.dat')
    liq_phase = os.path.join(eos_dir, 'temperature_melt.dat')
    if not (os.path.isfile(sol_phase) and os.path.isfile(liq_phase)):
        log.warning(
            'override_melting %s: missing temperature_{solid,melt}.dat in %s; '
            'cannot derive melting curves, leaving in place',
            label_prefix,
            eos_dir,
        )
        return

    log.info(
        'override_melting %s: deriving P-S melting tables from %s / %s via %s + %s',
        label_prefix,
        solidus_pt_path,
        liquidus_pt_path,
        sol_phase,
        liq_phase,
    )

    limits = file_range(name, solidus_pt_path, liquidus_pt_path)
    summary_sol = _derive_ps_melting_curve(
        solidus_pt_path,
        sol_phase,
        sol_target + '.new',
        label=f'{label_prefix}_solidus',
    )
    summary_liq = _derive_ps_melting_curve(
        liquidus_pt_path,
        liq_phase,
        liq_target + '.new',
        label=f'{label_prefix}_liquidus',
    )
    # Replace the curves only when both are derived: an error leaves the old pair in place.
    # A stop during the replacement leaves no range, because no range fits a mixed pair.
    Path(eos_dir, LIMITS_FILE).unlink(missing_ok=True)
    for target in (sol_target, liq_target):
        os.replace(target + '.new', target)
    if (
        summary_sol['n_clipped_below']
        + summary_sol['n_clipped_above']
        + summary_liq['n_clipped_below']
        + summary_liq['n_clipped_above']
    ) > 0:
        log.warning(
            'override_melting %s: total %d points clipped to EoS T grid edges '
            '(solidus: %d below, %d above; liquidus: %d below, %d above). '
            'These points fall outside the EoS lookup coverage and are '
            'pinned to the nearest valid S; the resulting curve is a '
            'straight extrapolation in T-S there.',
            label_prefix,
            summary_sol['n_clipped_below']
            + summary_sol['n_clipped_above']
            + summary_liq['n_clipped_below']
            + summary_liq['n_clipped_above'],
            summary_sol['n_clipped_below'],
            summary_sol['n_clipped_above'],
            summary_liq['n_clipped_below'],
            summary_liq['n_clipped_above'],
        )

    edge = min(summary_sol['P_valid_to'], summary_liq['P_valid_to'])
    lower_end(limits, edge, 'a curve reaches the edge of its EOS table')
    ordered = ordered_to(*summary_sol['curve'], *summary_liq['curve'], strict=True)
    lower_end(limits, ordered, 'the entropy of fusion is not positive')
    # Rows below the first table pressure are left out, so a curve can start later than its file.
    limits['valid_from'] = float(max(summary_sol['curve'][0][0], summary_liq['curve'][0][0]))
    write_limits(eos_dir, limits)
    if limits['valid_from'] > 1e5:  # 1 bar in Pa, the surface anchor of the adiabat
        log.warning(
            'melting curves %r start at %.6g GPa; the solver holds the first value at lower pressure',
            name,
            limits['valid_from'] / 1e9,
        )


def _is_spider_ps_format(path: str) -> bool:
    """Cheap first-line sniff to distinguish P-S tables from P-T tables.

    SPIDER's canonical P-S format starts with ``# 5 <n_S> <n_P>`` (5 is
    the number of header lines the loader expects). The P-T
    format (shipped in the Zenodo 17417017 record) starts with
    ``#pressure temperature density``. Both formats use the same
    filenames, so a content sniff is the only way to distinguish them
    when populating spider_eos_dir from FWL_DATA.
    """
    try:
        with open(path) as f:
            first = f.readline().strip()
    except OSError:
        return False
    # P-S header is exactly "# 5 <int> <int>".
    parts = first.split()
    return len(parts) >= 2 and parts[0] == '#' and parts[1] == '5'


def _provide_spider_eos_tables(config: Config, outdir: str, dirs: dict) -> None:
    """Ensure that Aragog and SPIDER can find a complete P-S lookup set.

    Populates ``output/<case>/data/spider_eos/`` with the 12 files both
    solvers need at runtime (10 phase-property files + 2 P-S melting
    curves). This is the PROTEUS-side data-resolution layer that lets
    ``interior_energetics.module = "aragog"`` work with
    ``interior_struct.module = "spider"``. In that combination no other
    code path produces the P-S tables Aragog needs at runtime, so this
    helper is their sole producer; without it the combination raises
    ``FileNotFoundError`` at solver setup.

    Resolution order (first available wins):

    1. **Already populated**: if ``dirs['spider_eos_dir']`` is set and
       the target directory already contains the 12 expected files, do
       nothing. This keeps Zalmoxis's ``generate_spider_tables()``
       output path and cache semantics untouched.

    2. **FWL_DATA (Zenodo 19473625)**: if the canonical Zenodo download
       target exists and is complete, copy the 12 files into the output
       directory. This is the self-sufficient path: once the user runs
       ``proteus get interiordata --config-path <config>`` (or any non-offline
       start), the Zenodo record
       populates FWL_DATA and subsequent runs find the complete set
       here.

    3. **SPIDER submodule fallback**: if FWL_DATA is incomplete but the
       SPIDER git submodule is cloned at ``dirs['spider']/lookup_data/``,
       copy the 10 phase files verbatim and rename the
       ``{solidus,liquidus}_A11_H13.dat`` melting curves to
       ``{solidus,liquidus}_P-S.dat``. This supports the
       workflow for users who have the submodule but haven't
       refreshed their FWL_DATA tree.

    4. **Hard failure**: if neither source yields a complete set, raise
       ``FileNotFoundError`` with a clear message pointing the user at
       ``proteus get interiordata --config-path <config>``.

    When ``interior_struct.melting_dir`` is set, the two P-S melting curves
    are derived from its P-T files in every case above, and missing P-T files
    raise ``MissingMeltingCurveError`` instead of leaving the curves of the
    source. When melting_dir is unset and case 1 does not apply, the helper
    raises ``MissingMeltingCurveError`` rather than take the curves of the
    source; a SPIDER run with constant properties reads no curves and is
    exempt. This helper is not called when a PALEOS table set is generated (the
    Zalmoxis structure, or the dummy structure with a PALEOS mantle EOS); those
    runs take their P-S curves from PALEOS.

    Side effects: sets ``dirs['spider_eos_dir']``,
    ``dirs['spider_solidus_ps']``, ``dirs['spider_liquidus_ps']``.
    """
    target_dir = os.path.join(outdir, 'data', 'spider_eos')

    # Single source of truth: when `interior_struct.melting_dir` is
    # set in config, the runtime entropy-solver melting curves
    # (data/spider_eos/{solidus,liquidus}_P-S.dat) are *derived* from
    # that P-T file via the EoS's own T(P,S) lookup, rather than
    # byte-copied from the upstream WB+2018 distribution or auto-
    # generated by Zalmoxis. This keeps WB17 runs configured with
    # `melting_dir = "PALEOS-Fei2021"` using the configured P-S curves
    # at runtime instead of the WB+2018 curves.
    melting_dir = getattr(config.interior_struct, 'melting_dir', None)
    derive_melting = melting_dir is not None
    if derive_melting:
        from proteus.utils.data import resolve_melting_curve_files

        sol_pt_path, liq_pt_path = resolve_melting_curve_files(melting_dir)
        missing_pt = [str(p) for p in (sol_pt_path, liq_pt_path) if not p.is_file()]
        if missing_pt:
            from proteus.utils.data import RELOCATE_HINT

            # Other curves would change the physics of the run, so stop here.
            raise MissingMeltingCurveError(
                f'interior_struct.melting_dir={melting_dir!r} is configured but its P-T '
                f'melting curves are missing: {", ".join(missing_pt)}. Fetch them with '
                "'proteus get interiordata --config-path <your config>', or set "
                f'melting_dir to an available curve. {RELOCATE_HINT}'
            )

    # Case 1: already populated (e.g. by an earlier call this session or
    # by Zalmoxis's generate_spider_tables in a prior structure solve).
    existing = dirs.get('spider_eos_dir')
    if existing and os.path.isdir(existing):
        missing = [
            f
            for f in (_SPIDER_EOS_PHASE_FILES + _SPIDER_EOS_MELTING_CURVES)
            if not os.path.isfile(os.path.join(existing, f))
        ]
        if not missing:
            log.debug('spider_eos_dir already populated at %s, reusing', existing)
            if derive_melting:
                _override_melting_curves_from_pt(
                    existing,
                    str(sol_pt_path),
                    str(liq_pt_path),
                    label_prefix=f'reuse[{melting_dir}]',
                    name=melting_dir,
                )
            dirs['spider_solidus_ps'] = os.path.join(existing, 'solidus_P-S.dat')
            dirs['spider_liquidus_ps'] = os.path.join(existing, 'liquidus_P-S.dat')
            return
        log.debug(
            'spider_eos_dir=%s exists but is missing %d file(s); repopulating',
            existing,
            len(missing),
        )

    energetics = getattr(config, 'interior_energetics', None)
    const_spider = (
        getattr(energetics, 'module', None) == 'spider'
        and getattr(energetics, 'const_properties', False) is True
    )
    if not derive_melting and not const_spider:
        # Without melting_dir the curves would be whatever set is on disk.
        raise MissingMeltingCurveError(
            'interior_struct.melting_dir is not set and no PALEOS table set was '
            f'generated{_mantle_note(config)}. Set melting_dir to a melting curve name '
            '(e.g. "Monteux-600").'
        )

    os.makedirs(target_dir, exist_ok=True)

    # Import lazily so the helper is usable outside of a full PROTEUS
    # install (e.g. unit tests that stub out FWL_DATA).
    from proteus.utils.data import resolve_lookup_table_dir

    zenodo_root = resolve_lookup_table_dir()

    # Case 2: FWL_DATA (Zenodo 19473625) complete set.
    # We check BOTH that all 12 files exist AND that density_melt.dat
    # is in the canonical SPIDER P-S format (not the P-T format
    # from the Zenodo 17417017 record, which ships under the
    # same filenames). Without this content check a FWL_DATA tree
    # holding the Zenodo 17417017 (P-T format) record would be silently
    # accepted and Aragog's EntropyEOS would then crash trying to parse
    # the P-T file as a P-S table.
    zenodo_files = list(_SPIDER_EOS_PHASE_FILES) + list(_SPIDER_EOS_MELTING_CURVES)
    zenodo_missing = [f for f in zenodo_files if not (zenodo_root / f).is_file()]
    zenodo_format_ok = not zenodo_missing and _is_spider_ps_format(
        str(zenodo_root / 'density_melt.dat')
    )
    if not zenodo_format_ok and not zenodo_missing:
        log.warning(
            'FWL_DATA EOS tables at %s exist but density_melt.dat is not '
            'in SPIDER P-S format. This usually means the directory was '
            'populated by the Zenodo 17417017 record (P-T format). '
            'Falling through to the SPIDER submodule. Refresh FWL_DATA '
            'with `proteus get interiordata --config-path <your config>`.',
            zenodo_root,
        )
    if zenodo_format_ok:
        log.info('Providing P-S EOS tables to spider_eos_dir from FWL_DATA (Zenodo 19473625)')
        for f in _SPIDER_EOS_PHASE_FILES:
            src = str(zenodo_root / f)
            dst = os.path.join(target_dir, f)
            if not os.path.isfile(dst):
                _rectangularize_spider_ps_file(src, dst)
        for f in _SPIDER_EOS_MELTING_CURVES:
            src = zenodo_root / f
            dst = os.path.join(target_dir, f)
            if not os.path.isfile(dst):
                shutil.copy2(src, dst)
        if derive_melting:
            _override_melting_curves_from_pt(
                target_dir,
                str(sol_pt_path),
                str(liq_pt_path),
                label_prefix=f'fwl[{melting_dir}]',
                name=melting_dir,
            )
        dirs['spider_eos_dir'] = target_dir
        dirs['spider_solidus_ps'] = os.path.join(target_dir, 'solidus_P-S.dat')
        dirs['spider_liquidus_ps'] = os.path.join(target_dir, 'liquidus_P-S.dat')
        return

    # Case 3: SPIDER submodule fallback. The 10 phase files have
    # canonical names; the 2 melting curves need the _A11_H13 -> _P-S
    # rename on copy.
    spider_bundle = None
    spider_root = dirs.get('spider')
    if spider_root:
        candidate = os.path.join(spider_root, 'lookup_data', '1TPa-dK09-elec-free')
        if os.path.isdir(candidate):
            spider_bundle = candidate

    if spider_bundle is not None:
        melt_map = {
            'solidus_P-S.dat': 'solidus_A11_H13.dat',
            'liquidus_P-S.dat': 'liquidus_A11_H13.dat',
        }
        phase_missing = [
            f
            for f in _SPIDER_EOS_PHASE_FILES
            if not os.path.isfile(os.path.join(spider_bundle, f))
        ]
        melt_missing = [
            canonical
            for canonical, legacy in melt_map.items()
            if not os.path.isfile(os.path.join(spider_bundle, legacy))
        ]
        if not phase_missing and not melt_missing:
            log.info(
                'Providing P-S EOS tables to spider_eos_dir from SPIDER submodule '
                '(bundled lookup_data). FWL_DATA was incomplete: missing %d file(s).',
                len(zenodo_missing),
            )
            for f in _SPIDER_EOS_PHASE_FILES:
                src = os.path.join(spider_bundle, f)
                dst = os.path.join(target_dir, f)
                if not os.path.isfile(dst):
                    _rectangularize_spider_ps_file(src, dst)
            for canonical, legacy in melt_map.items():
                src = os.path.join(spider_bundle, legacy)
                dst = os.path.join(target_dir, canonical)
                if not os.path.isfile(dst):
                    shutil.copy2(src, dst)
            if derive_melting:
                _override_melting_curves_from_pt(
                    target_dir,
                    str(sol_pt_path),
                    str(liq_pt_path),
                    label_prefix=f'spider_submodule[{melting_dir}]',
                    name=melting_dir,
                )
            dirs['spider_eos_dir'] = target_dir
            dirs['spider_solidus_ps'] = os.path.join(target_dir, 'solidus_P-S.dat')
            dirs['spider_liquidus_ps'] = os.path.join(target_dir, 'liquidus_P-S.dat')
            return
        log.warning(
            'SPIDER submodule lookup_data present at %s but incomplete '
            '(phase missing=%d, melting curves missing=%d). Falling through.',
            spider_bundle,
            len(phase_missing),
            len(melt_missing),
        )

    # Case 4: neither source yielded a complete set.
    from proteus.utils.data import RELOCATE_HINT

    raise MissingDataError(
        'Could not provide SPIDER/Aragog P-S EOS tables at '
        f'{target_dir}. FWL_DATA source '
        f'{zenodo_root} is missing {len(zenodo_missing)} of '
        f'{len(zenodo_files)} required files '
        f'({zenodo_missing[:3]}...), and the SPIDER submodule fallback '
        f'was unavailable at {dirs.get("spider", "<no spider dir set>")}'
        '/lookup_data/1TPa-dK09-elec-free/. Run `proteus get interiordata --config-path <your config>` to '
        'fetch Zenodo record 19473625, or ensure the SPIDER submodule '
        f'is cloned. {RELOCATE_HINT}'
    )


def determine_interior_radius(
    dirs: dict, config: Config, hf_all: pd.DataFrame, hf_row: dict, outdir: str
):
    """
    Determine the interior radius (R_int) of the planet.

    This uses the interior model's hydrostatic integration to estimate the planet's
    interior mass from a given radius. The radius is then adjusted until the interior mass
    achieves the target mass provided by the user in the config file.
    """

    log.info('Using %s interior module to solve structure' % config.interior_energetics.module)

    # P-S lookup tables for the SPIDER or Aragog energetics, as in the
    # zalmoxis and dummy structure paths.
    if config.interior_energetics.module in ('spider', 'aragog'):
        _provide_spider_eos_tables(config, outdir, dirs)

    # R_int override: bypass the root finder and use a fixed radius.
    # This is needed for SPIDER/Aragog parity runs where the two
    # energetics modules have different Adams-Williamson density
    # implementations and the root finder converges to different R_int
    # for the same target mass.
    R_int_override = getattr(config.planet, 'R_int_override', None)
    if R_int_override is not None and R_int_override > 0:
        log.info(
            'R_int override active: using R_int = %.1f m = %.3f R_earth '
            '(bypassing root finder)',
            R_int_override,
            R_int_override / R_earth,
        )
        hf_row['R_int'] = float(R_int_override)
        calculate_core_mass(hf_row, config)

        if config.interior_energetics.module == 'spider':
            spider_dir = dirs['spider']
        else:
            spider_dir = None
        int_o = Interior_t(
            get_nlevb(config),
            spider_dir=spider_dir,
            eos_dir=config.interior_struct.eos_dir,
        )
        int_o.ic = 1
        hf_row['gravity'] = 9.81
        run_interior(dirs, config, hf_all, hf_row, int_o)
        update_gravity(hf_row)
        # Refresh the volatile inventory and total planet mass so the override
        # path leaves hf_row in the same state as the root-finder and the dummy
        # and Zalmoxis structure paths, which all populate M_ele and M_planet.
        calc_target_elemental_inventories(dirs, config, hf_row)
        update_planet_mass(hf_row)
        log.info('R_int: %.1e m  = %.3f R_earth', hf_row['R_int'], hf_row['R_int'] / R_earth)
        return

    # Initial guess for interior radius and gravity
    if config.interior_energetics.module == 'spider':
        spider_dir = dirs['spider']
    else:
        spider_dir = None
    int_o = Interior_t(
        get_nlevb(config), spider_dir=spider_dir, eos_dir=config.interior_struct.eos_dir
    )
    int_o.ic = 1
    hf_row['R_int'] = R_earth
    calculate_core_mass(hf_row, config)
    hf_row['gravity'] = 9.81

    # Target mass
    M_target = config.planet.mass_tot * M_earth

    # We need to solve for the state hf_row[M_planet] = config.planet.mass_tot
    # This function takes R_int as the input value, and returns the mass residual
    def _resid(x):
        hf_row['R_int'] = x

        log.debug('Try R = %.2e m = %.3f R_earth' % (x, x / R_earth))

        # Use interior model to get dry mass from radius
        calculate_core_mass(hf_row, config)
        run_interior(dirs, config, hf_all, hf_row, int_o, verbose=False)
        update_gravity(hf_row)

        # Get wet mass
        calc_target_elemental_inventories(dirs, config, hf_row)

        # Get total planet mass
        update_planet_mass(hf_row)

        # Calculate residual
        res = hf_row['M_planet'] - M_target
        log.debug('    yields M = %.5e kg , resid = %.3e kg' % (hf_row['M_planet'], res))

        return res

    # Set tolerance
    match config.interior_energetics.module:
        case 'aragog':
            rtol = config.interior_energetics.rtol
            atol = config.interior_energetics.aragog.tolerance_struct
        case 'spider':
            rtol = config.interior_energetics.rtol
            atol = config.interior_energetics.spider.tolerance_struct
        case _:
            rtol = 1e-7
            atol = 1e2

    # Find the radius
    r = optimise.root_scalar(
        _resid,
        method='secant',
        xtol=atol,
        rtol=rtol,
        maxiter=20,
        x0=hf_row['R_int'],
        x1=hf_row['R_int'] * 1.5,
    )
    # A non-converged secant (flat residual, EOS clamp, or NaN inside _resid)
    # would otherwise propagate a garbage radius into calculate_core_mass and
    # the rest of the trajectory. Hard-fail instead, as the Zalmoxis path does
    # on a mass-anchor violation.
    if not r.converged or not np.isfinite(r.root) or r.root <= 0.0:
        raise RuntimeError(
            'Interior radius secant solve failed: converged=%s, root=%r, flag=%r'
            % (r.converged, r.root, getattr(r, 'flag', None))
        )
    hf_row['R_int'] = float(r.root)
    calculate_core_mass(hf_row, config)
    run_interior(dirs, config, hf_all, hf_row, int_o)
    update_gravity(hf_row)

    # Result
    log.info('Found solution for interior structure')
    log.info(
        'M_planet: %.1e kg = %.3f M_earth' % (hf_row['M_planet'], hf_row['M_planet'] / M_earth)
    )
    log.info('R_int: %.1e m  = %.3f R_earth' % (hf_row['R_int'], hf_row['R_int'] / R_earth))
    log.info(' ')


def determine_interior_radius_with_dummy(
    dirs: dict,
    config: Config,
    hf_all: pd.DataFrame,
    hf_row: dict,
    outdir: str,
    thermal_solve: bool = True,
    mass: float | None = None,
):
    """Determine interior structure using Noack & Lasbleis (2020) scaling laws.

    Ultra-fast analytical parameterization replacing Zalmoxis. Fills all
    hf_row keys and writes output files needed by SPIDER/Aragog.

    Parameters
    ----------
    dirs : dict
        Directories dictionary.
    config : Config
        Model configuration.
    hf_all : pd.DataFrame
        Historical helpfile dataframe.
    hf_row : dict
        Current step helpfile row.
    outdir : str
        Output directory path.
    thermal_solve : bool, optional
        Whether to run an interior thermal solve or update mechanical mass and
        structure only (default is True).
    mass : float or None, optional
        Interior mass [kg] to solve for; None takes the planet mass less the inventory.
    """
    from proteus.interior_struct.dummy import solve_dummy_structure

    nlev_b = get_nlevb(config)
    num_spider_nodes = nlev_b if config.interior_energetics.module == 'spider' else 0

    spider_mesh_file = solve_dummy_structure(
        config,
        hf_row,
        outdir,
        num_spider_nodes=num_spider_nodes,
        mass=mass,
    )

    if spider_mesh_file:
        dirs['spider_mesh'] = spider_mesh_file
        dirs['spider_mesh_prev'] = spider_mesh_file + '.prev'

    # P-S EOS tables for SPIDER/Aragog: the PALEOS set when mantle_eos is PALEOS (a
    # mixture follows its MgSiO3 component), else the FWL_DATA or SPIDER set and melting_dir.
    if config.interior_energetics.module in ('spider', 'aragog'):
        from proteus.interior_struct.zalmoxis import generate_spider_tables

        spider_tables = generate_spider_tables(config, outdir)
        if spider_tables is not None:
            dirs['spider_eos_dir'] = spider_tables['eos_dir']
            dirs['spider_solidus_ps'] = spider_tables['solidus_path']
            dirs['spider_liquidus_ps'] = spider_tables['liquidus_path']
        else:
            try:
                _provide_spider_eos_tables(config, outdir, dirs)
            except MissingMeltingCurveError:
                raise
            except FileNotFoundError as exc:
                raise MissingDataError(
                    "interior_struct.module='dummy' with interior_energetics.module="
                    f'{config.interior_energetics.module!r} needs the SPIDER/Aragog P-S EOS '
                    'tables from FWL_DATA or the SPIDER lookup_data, and neither is '
                    "available. Fetch them with 'proteus get interiordata --config-path "
                    "<your config>'. "
                    f'Cause: {exc}'
                ) from exc

    # Derived quantities
    hf_row['M_mantle'] = hf_row['M_int'] - hf_row['M_core']

    # Run first interior step
    if thermal_solve:
        int_o = Interior_t(
            nlev_b, spider_dir=dirs.get('spider'), eos_dir=config.interior_struct.eos_dir
        )
        int_o.ic = 1
        run_interior(dirs, config, hf_all, hf_row, int_o, verbose=False)
    update_gravity(hf_row)

    if thermal_solve:
        calc_target_elemental_inventories(dirs, config, hf_row)
    update_planet_mass(hf_row)

    log.info('Dummy structure solve complete')
    log.info(
        'R_int: %.1e m = %.3f R_earth, M_int: %.1e kg = %.3f M_earth',
        hf_row['R_int'],
        hf_row['R_int'] / R_earth,
        hf_row['M_int'],
        hf_row['M_int'] / M_earth,
    )


def _build_superliquidus_adiabat_tp(config: Config, hf_row: dict, P_cmb_target: float):
    """Build a pressure-indexed super-liquidus adiabat ``T(P)`` for the IC solve.

    The ``liquidus_super`` initial condition places the whole mantle on one
    isentropic super-liquidus adiabat. The structure solve must integrate the
    mantle density against that convex adiabat rather than the colder linear-in-r
    guess; otherwise the deep mantle is over-compressed and the planet is solved
    to a radius too small for its own mass.

    The adiabat is anchored at the surface temperature returned by the memoised
    :func:`solve_superliquidus_adiabat`, so the structure CMB anchor and this
    ``T(P)`` profile derive from one P-T adiabat. The
    profile is tabulated from the 1 bar surface to ``P_cmb_target`` so the
    structure integral never extrapolates beyond the adiabat grid.

    Parameters
    ----------
    config : Config
        PROTEUS configuration.
    hf_row : dict
        Helpfile row passed to :func:`solve_superliquidus_adiabat`.
    P_cmb_target : float
        Upper pressure bound of the adiabat grid [Pa]. Pass the structure's own
        ``P_cmb`` with a small margin so the grid covers the full integration
        range.

    Returns
    -------
    tuple or None
        ``(temperature_function, P_arr, T_arr)`` where ``temperature_function``
        is the closure ``f(r, P) -> T`` consumed by the Zalmoxis numpy path
        (``r`` is ignored; ``P`` is clipped into the adiabat grid). Returns
        ``None`` when the adiabat cannot be built or contains NaNs, or when
        the P-T anchor raises ``InitialConditionError`` at this P_cmb and the
        initial entropy re-solves it later (``_anchor_failure_deferred``), so
        the caller can fall back to the linear-guess result.

    Raises
    ------
    InitialConditionError
        If the anchor fails and no later step re-solves it.
    """
    try:
        from zalmoxis.eos_export import compute_entropy_adiabat

        from proteus.interior_struct.zalmoxis import (
            energetics_entry,
            load_zalmoxis_material_dictionaries,
            load_zalmoxis_solidus_liquidus_functions,
            resolve_2phase_mgsio3_paths,
            solve_superliquidus_adiabat,
        )

        surface_T = float(solve_superliquidus_adiabat(config, hf_row)['surface_T'])

        zcfg = config.interior_struct.zalmoxis
        mat_dicts = load_zalmoxis_material_dictionaries()
        solid_eos, liquid_eos = resolve_2phase_mgsio3_paths(
            zcfg.mantle_eos, mat_dicts, required=True
        )
        eos_entry = energetics_entry(zcfg.mantle_eos, mat_dicts)[1]
        eos_file = eos_entry.get('eos_file', '') or solid_eos or ''
        if not eos_file or not os.path.isfile(eos_file):
            log.warning(
                'liquidus_super IC adiabat: PALEOS table not found (%s); '
                'falling back to the linear-guess structure.',
                eos_file,
            )
            return None

        melt_funcs = load_zalmoxis_solidus_liquidus_functions(zcfg.mantle_eos, config)
        sol_func = liq_func = None
        if melt_funcs is not None:
            sol_func, liq_func = melt_funcs

        # Match the 1 bar surface anchor of solve_superliquidus_adiabat and the
        # aragog.py cross-check, so all three derive S_target at one pressure.
        result = compute_entropy_adiabat(
            eos_file=eos_file,
            T_surface=surface_T,
            P_surface=1e5,
            P_cmb=float(P_cmb_target),
            n_points=500,
            solidus_func=sol_func,
            liquidus_func=liq_func,
            solid_eos_file=solid_eos,
            liquid_eos_file=liquid_eos,
        )
    except InitialConditionError as exc:
        # Fall back only where the initial entropy re-solves the anchor at the
        # converged P_cmb; elsewhere nothing would check it again.
        from proteus.interior_struct.zalmoxis import _anchor_failure_deferred
        from proteus.utils.structure_estimate import resolve_P_cmb

        if not _anchor_failure_deferred(config):
            raise

        log.warning(
            'liquidus_super IC adiabat: no P-T anchor at P_cmb=%.0f GPa (%s); falling '
            'back to the linear-guess structure.',
            resolve_P_cmb(hf_row, config)[0] / 1e9,
            exc,
        )
        return None
    except (
        ImportError,
        ModuleNotFoundError,
        RuntimeError,
        FileNotFoundError,
        ValueError,
        KeyError,
    ) as exc:
        from proteus.interior_struct.zalmoxis import ZalmoxisMissingEOSFilesError

        if isinstance(exc, ZalmoxisMissingEOSFilesError):
            raise
        log.warning(
            'liquidus_super IC adiabat construction failed (%s); falling back '
            'to the linear-guess structure.',
            exc,
        )
        return None

    P_arr = np.asarray(result['P'], dtype=float)
    T_arr = np.asarray(result['T'], dtype=float)
    if P_arr.size == 0 or T_arr.size != P_arr.size:
        log.warning(
            'liquidus_super IC adiabat: empty or mismatched P/T arrays; '
            'falling back to the linear-guess structure.',
        )
        return None
    if not np.all(np.isfinite(P_arr)) or not np.all(np.isfinite(T_arr)):
        log.warning(
            'liquidus_super IC adiabat: NaN/inf in the T(P) profile; falling '
            'back to the linear-guess structure.',
        )
        return None

    P_lo = float(P_arr.min())
    P_hi = float(P_arr.max())

    def temperature_function(r, P):
        # The numpy structure path calls this as f(r, P) with P = y[2]. There
        # is no r grid at IC time, so the adiabat is purely pressure-indexed;
        # clip P into the tabulated range to avoid np.interp edge extrapolation.
        P_clipped = min(max(float(P), P_lo), P_hi)
        return float(np.interp(P_clipped, P_arr, T_arr))

    log.info(
        'liquidus_super IC adiabat: surface_T=%.0f K, P span [%.2f, %.1f] GPa, '
        'T span [%.0f, %.0f] K.',
        surface_T,
        P_lo / 1e9,
        P_hi / 1e9,
        float(T_arr.min()),
        float(T_arr.max()),
    )
    return temperature_function, P_arr, T_arr


# Margin on the linear-guess P_cmb when sizing the adiabat grid, so the
# tabulated T(P) covers the structure's full pressure range even if the
# adiabat-anchored re-solve compresses to a slightly deeper CMB. 5 % is ample:
# the re-solve moves R_int outward (lower mean density), so its P_cmb does not
# exceed the linear-guess value in practice; the margin is a one-sided guard.
_ADIABAT_IC_PCMB_MARGIN = 1.05


# hf_row keys an adiabat re-solve writes, restored when it fails or misses the mass anchor.
# M_mantle is absent: the solve does not write it, and the caller sets M_int - M_core after.
_ADIABAT_IC_RESTORE_KEYS = (
    'R_int',
    'R_core',
    'M_int',
    'M_core',
    'M_core_solve',
    'struct_core_T_used',
    'struct_core_T_excess',
    'M_int_target',
    'M_dissolved_target',
    'P_surf',
    'P_center',
    'P_cmb',
    'gravity',
    'core_density',
    'rho_avg',
)


def _structure_core_table(
    config: Config, interior_o, hf_row: dict, t_anchor=None, t_fallback=None
):
    """Core temperature table ``(P, T)`` of a structure solve.

    A given ``t_anchor`` [K] gives the Gaussian core fitted to the row structure through it,
    also with a live core. Without it: the adiabat of the live Aragog core through its
    temperature (``core_bc = "core_module"``), else the Gaussian fit through the row ``T_cmb``,
    or through ``t_fallback`` [K] when the row has no positive ``T_cmb`` (a dummy interior
    writes none). A live core that waits for its refit to a grown planet has the pressures
    from before the impact, so the Gaussian fit replaces it.
    """
    from proteus.interior_energetics.aragog_core import core_temperature_state
    from proteus.interior_struct.core_temperature import structure_core_table

    solver = getattr(interior_o, 'aragog_solver', None)
    budget = getattr(solver, '_core_module_budget', None)
    if getattr(interior_o, '_core_refit_pending', None) is not None:
        budget = None
    if budget is not None and t_anchor is None:
        t_core = core_temperature_state(solver, config.interior_energetics.aragog.core_bc)
        if t_core is not None:
            return structure_core_table(config, hf_row, t_core, budget.profiles)
    if t_anchor is not None:
        return structure_core_table(config, hf_row, float(t_anchor))
    t_row = float(hf_row.get('T_cmb', 0.0))
    return structure_core_table(config, hf_row, t_row if t_row > 0 else t_fallback)


def _solve_on_core_table(config: Config, outdir: str, hf_row: dict, table, **kwargs) -> tuple:
    """Zalmoxis solve on the core ``table``, repeated once where the new core lies past it.

    A large change of the mantle temperature, as at a giant impact, moves the core to pressures
    that the structure of the row does not reach. The second table is the Gaussian core fitted
    to the refused structure, through the same temperature at the CMB; a refused structure that
    gives no such core is a failed solve. ``kwargs`` holds the other arguments of
    :func:`proteus.interior_struct.zalmoxis.zalmoxis_solver`. Returns its two results and the
    core table of the solved structure.
    """
    from proteus.interior_struct.core_temperature import CoreTableRangeError
    from proteus.interior_struct.zalmoxis import zalmoxis_solver

    def solve(table):
        return zalmoxis_solver(config, outdir, hf_row, core_temperature_arrays=table, **kwargs)

    try:
        solved = solve(table)
    except CoreTableRangeError as past:
        refused = past.structure
        if refused is None:
            raise
        log.info('%s. Solving again on the core table of the refused structure.', past)
        try:
            table = _structure_core_table(config, None, refused, t_anchor=table[1][0])
        except ValueError as unfit:
            raise past from unfit
        solved = solve(table)
    return *solved, table


def _sample_adiabat_temperature_arrays(outdir: str, temperature_function):
    """Sample the adiabat closure onto the previous structure's mantle grid.

    The super-liquidus adiabat closure is pressure-indexed (``f(r, P)``
    ignores ``r``), but the Zalmoxis JAX inner path consumes an explicit
    r-indexed ``temperature_arrays=(r_arr, T_arr)``, the only temperature
    input its surrounding numpy Picard helper does not also read. With
    the callable alone, the Picard density updates evaluate the hot
    adiabat near the PALEOS phase-boundary clamps and dominate the IC
    wall time (issue #719). The r to P map needed for the sampling is
    the immediately preceding converged structure in
    ``<outdir>/data/zalmoxis_output.dat`` (mantle rows; columns r, P,
    rho, g, T): ``T_i = temperature_function(r_i, P_i)``. The file is
    read fresh on every call, so equilibration iterations track their
    own drifting ``P_cmb``.

    Out-of-domain radii are safe by construction: the JAX RHS
    interpolates T on radius with ``jnp.interp``, which clamps to the
    endpoint values, extending the adiabat's deepest temperature inward
    over the core (the closure's own pressure clip does the same) and
    the surface temperature outward past the previous surface radius,
    so the outer radius search may probe beyond the sampled domain.

    Parameters
    ----------
    outdir : str
        Output directory holding ``data/zalmoxis_output.dat``.
    temperature_function : callable
        Adiabat ``f(r, P) -> T`` closure to sample.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray] or None
        ``(r_arr, T_arr)`` on the previous structure's mantle radii, or
        None when the previous structure is unavailable or malformed;
        the caller then passes the callable alone and the solve behaves
        as before.
    """
    path = os.path.join(outdir, 'data', 'zalmoxis_output.dat')
    try:
        data = np.loadtxt(path)
    except (OSError, ValueError):
        return None
    if data.ndim != 2 or data.shape[0] < 2 or data.shape[1] < 2:
        return None
    r_arr = np.ascontiguousarray(data[:, 0], dtype=float)
    p_arr = np.ascontiguousarray(data[:, 1], dtype=float)
    if not (np.all(np.isfinite(r_arr)) and np.all(np.isfinite(p_arr))):
        return None
    if np.any(np.diff(r_arr) <= 0.0) or np.any(p_arr < 0.0):
        return None
    try:
        t_arr = np.array(
            [float(temperature_function(float(r), float(P))) for r, P in zip(r_arr, p_arr)],
            dtype=float,
        )
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(t_arr)) or np.any(t_arr <= 0.0):
        return None
    return r_arr, t_arr


def _require_finite_structure(hf_row: dict, where: str) -> None:
    """Refuse a structure solve that left R_int or M_int not finite and positive.

    Only these 2 keys are checked; the other structure keys of the row are not.
    The adiabat and dynamic re-solves run the mass anchor first, so with a positive
    ``M_int_target`` a non-finite ``M_int`` is reported by the anchor; without one, by this check.

    Parameters
    ----------
    hf_row : dict
        Helpfile row after the solve, read for ``R_int`` [m] and ``M_int`` [kg].
    where : str
        Name of the solve, put at the start of the message.

    Raises
    ------
    RuntimeError
        If ``R_int`` or ``M_int`` is NaN, infinite, zero, negative or absent.
    """
    R_int = float(hf_row.get('R_int', 0.0) or 0.0)
    M_int = float(hf_row.get('M_int', 0.0) or 0.0)
    if not (0.0 < R_int < np.inf and 0.0 < M_int < np.inf):
        raise RuntimeError(
            f'{where}: Zalmoxis returned a non-finite or non-positive R_int or M_int: '
            f'R_int={R_int:.6e} m, M_int={M_int:.6e} kg.'
        )


def _solve_structure_with_adiabat_or_rollback(
    config: Config,
    outdir: str,
    hf_row: dict,
    num_spider_nodes: int,
    temperature_function,
    core_t_anchor: float | None = None,
) -> tuple[str | None, bool]:
    """Run one structure solve against ``temperature_function`` with rollback.

    Captures the on-disk ``zalmoxis_output.dat`` and the structure-defining
    ``hf_row`` keys, calls :func:`zalmoxis_solver` with the supplied adiabat
    ``T(P)`` closure plus its r-indexed sampling (see
    :func:`_sample_adiabat_temperature_arrays`), then enforces the
    mass-anchor contract
    (``|M_int / M_int_target - 1| < _ZALMOXIS_MASS_ANCHOR_TOL``) and finite,
    positive ``R_int`` and ``M_int``. On a failed solve or check it restores BOTH the saved ``hf_row``
    keys AND ``zalmoxis_output.dat`` from its ``.prev`` snapshot, so the
    immediately-following ``run_interior`` (Aragog ``ic = 1``) never sees the
    failed adiabat geometry against a linear-guess EOS mesh.

    This is the shared core of the IC two-pass re-solve
    (:func:`_resolve_adiabatic_ic_structure`) and the equilibration-loop
    re-solve (:func:`equilibrate_initial_state`).

    Parameters
    ----------
    config : Config
        PROTEUS configuration.
    outdir : str
        Output directory holding ``data/zalmoxis_output.dat``.
    hf_row : dict
        Helpfile row carrying the linear-guess (or previous-iteration) structure
        on entry; overwritten with the adiabat-anchored structure on success,
        restored from the saved keys on failure.
    num_spider_nodes : int
        SPIDER basic-node count forwarded to the solver (0 for Aragog/dummy).
    temperature_function : callable
        Adiabat ``f(r, P) -> T`` closure. Passed to the solver together
        with the sampled r-indexed arrays; the solver's temperature-source
        dispatch then decides which one the solve consumes.
    core_t_anchor : float or None, optional
        CMB temperature [K] of the core temperature table: the core temperature of the run for a
        solve after a giant impact; None takes the deepest mantle T of the sampled adiabat,
        and gives no core table when the previous structure cannot be sampled.

    Returns
    -------
    tuple
        ``(mesh_file, ok)``. ``mesh_file`` is the solver's mesh path on success
        and ``None`` on failure; ``ok`` is True only when the solve passed both
        the mass anchor and the finite, positive ``R_int`` and ``M_int``. The caller decides
        what to do with the linear-guess mesh on failure.

    Raises
    ------
    ValueError
        When the core temperature table cannot be built. The table is built before the solve,
        so this and every other error of the table builder stop the run with no rollback.
    zalmoxis.invariants.StructureInvariantError
        When the accepted structure breaks an invariant, such as core arrays off the core
        temperature table. It stops the run with no rollback.
    """
    from proteus.interior_struct.zalmoxis import zalmoxis_solver

    # Capture zalmoxis_output.dat -> .prev BEFORE the solve so a rollback can
    # restore the on-disk geometry, mirroring update_structure_from_interior.
    _output_zalmoxis_path = os.path.join(outdir, 'data', 'zalmoxis_output.dat')
    if os.path.isfile(_output_zalmoxis_path):
        try:
            shutil.copy2(_output_zalmoxis_path, _output_zalmoxis_path + '.prev')
        except OSError as _exc:
            log.warning(
                'Could not capture zalmoxis_output.dat -> .prev pre-call: %s',
                _exc,
            )

    saved = {k: hf_row[k] for k in _ADIABAT_IC_RESTORE_KEYS if k in hf_row}
    R_int_prev = float(hf_row.get('R_int', 0.0) or 0.0)

    # Hand the adiabat to the solver in both representations: the P-indexed
    # closure and its r-indexed sampling on the previous structure's grid.
    # zalmoxis_solver's temperature-source dispatch then decides exactly as
    # on evolved re-solves: a JAX-viable EOS withholds the callable and the
    # JAX RHS integrates the arrays (issue #719); any other configuration
    # keeps the callable on the numpy path unchanged. A None sampling (no
    # or malformed previous structure) degrades to the callable-only call.
    adiabat_arrays = _sample_adiabat_temperature_arrays(outdir, temperature_function)

    # The core takes the adiabat through core_t_anchor, else the deepest mantle T of the previous
    # pass, fitted to the row; a table that cannot be built stops the run, as in a re-solve
    anchor = adiabat_arrays[1][0] if core_t_anchor is None and adiabat_arrays else core_t_anchor
    core_table = None if anchor is None else _structure_core_table(config, None, hf_row, anchor)
    try:
        _cmb_radius, adiabat_mesh_file = zalmoxis_solver(
            config,
            outdir,
            hf_row,
            num_spider_nodes=num_spider_nodes,
            temperature_function=temperature_function,
            temperature_arrays=adiabat_arrays,
            core_temperature_arrays=core_table,
        )
        # Mass-anchor contract: a too-loosely-converged adiabat solve is
        # treated as a failure, same as the time-evolution re-solve path.
        M_target = float(hf_row.get('M_int_target', 0.0) or 0.0)
        M_int = float(hf_row.get('M_int', 0.0) or 0.0)
        if M_target > 0.0:
            mass_rel_err = abs(M_int / M_target - 1.0)
            if not mass_rel_err <= _ZALMOXIS_MASS_ANCHOR_TOL:
                raise RuntimeError(
                    'adiabat IC re-solve mass-anchor violation: '
                    f'|M_int / M_int_target - 1| = {mass_rel_err:.3e} > '
                    f'tol={_ZALMOXIS_MASS_ANCHOR_TOL:.3e}.'
                )
        _require_finite_structure(hf_row, 'adiabat IC re-solve')
        R_int_adiabat = float(hf_row['R_int'])
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        # Restore the structure-defining hf_row keys AND the on-disk
        # zalmoxis_output.dat, so the next run_interior reads a mesh that is
        # consistent with the restored hf_row state.
        hf_row.update(saved)
        try:
            _output_prev = _output_zalmoxis_path + '.prev'
            if os.path.isfile(_output_prev):
                shutil.copy2(_output_prev, _output_zalmoxis_path)
                log.info(
                    'Fall-back: restored %s from %s',
                    _output_zalmoxis_path,
                    _output_prev,
                )
        except OSError as _exc:
            log.warning(
                'Could not restore zalmoxis_output.dat from .prev on fall-back: %s',
                _exc,
            )
        log.warning(
            'liquidus_super IC adiabat re-solve failed (%s); restored the '
            'linear-guess structure (R_int=%.1f km).',
            exc,
            R_int_prev / 1e3,
        )
        return None, False

    log.info(
        'liquidus_super IC adiabat re-solve: R_int %.1f km -> %.1f km '
        '(adiabat IC is isentropic and hydrostatically consistent).',
        R_int_prev / 1e3,
        R_int_adiabat / 1e3,
    )
    return adiabat_mesh_file, True


def _resolve_adiabatic_ic_structure(
    config: Config,
    outdir: str,
    hf_row: dict,
    num_spider_nodes: int,
    linear_mesh_file: str | None,
    core_t_anchor: float | None = None,
) -> str | None:
    """Re-solve the IC structure against the super-liquidus adiabat.

    Two-pass: the linear-guess solve has already populated ``hf_row`` (R_int,
    P_cmb, masses, mesh file). This builds the adiabat ``T(P)`` over the
    converged pressure range and re-solves the structure with it via
    :func:`_solve_structure_with_adiabat_or_rollback`. On a failure (adiabat
    unavailable, solver error, mass-anchor violation) the linear-guess
    structure (both ``hf_row`` and the on-disk ``zalmoxis_output.dat``) is
    restored and its mesh file returned, so the IC is never made worse than the
    existing behaviour.

    Parameters
    ----------
    config : Config
        PROTEUS configuration.
    outdir : str
        Output directory for Zalmoxis files.
    hf_row : dict
        Helpfile row carrying the linear-guess structure on entry; overwritten
        with the adiabat-anchored structure on success, restored on fallback.
    num_spider_nodes : int
        SPIDER basic-node count forwarded to the solver (0 for Aragog).
    linear_mesh_file : str or None
        Mesh file path from the linear-guess solve, returned on fallback.
    core_t_anchor : float or None, optional
        CMB temperature [K] of the core temperature table, see
        :func:`_solve_structure_with_adiabat_or_rollback`.

    Returns
    -------
    str or None
        Mesh file path from the accepted solve.

    Raises
    ------
    ValueError
        When the core temperature table cannot be built: no rollback, the run stops, as on
        every other error of the table builder.
    zalmoxis.invariants.StructureInvariantError
        When the accepted structure breaks an invariant: no rollback, the run stops.
    """
    P_cmb_linear = float(hf_row.get('P_cmb', 0.0) or 0.0)
    if P_cmb_linear <= 0.0:
        log.warning(
            'liquidus_super IC adiabat: linear-guess P_cmb is non-positive; '
            'keeping the linear-guess structure.',
        )
        return linear_mesh_file

    built = _build_superliquidus_adiabat_tp(
        config, hf_row, P_cmb_linear * _ADIABAT_IC_PCMB_MARGIN
    )
    if built is None:
        return linear_mesh_file
    temperature_function, _P_arr, _T_arr = built

    adiabat_mesh_file, ok = _solve_structure_with_adiabat_or_rollback(
        config,
        outdir,
        hf_row,
        num_spider_nodes,
        temperature_function,
        core_t_anchor=core_t_anchor,
    )
    if not ok:
        return linear_mesh_file
    return adiabat_mesh_file if adiabat_mesh_file else linear_mesh_file


def determine_interior_radius_with_zalmoxis(
    dirs: dict,
    config: Config,
    hf_all: pd.DataFrame,
    hf_row: dict,
    outdir: str,
    thermal_solve: bool = True,
):
    """Determine the interior radius (R_int) of the planet using Zalmoxis.

    When the interior module is SPIDER, also writes a SPIDER-format mesh
    file from the Zalmoxis structure solution and stores the path in
    ``dirs['spider_mesh']`` for subsequent calls.

    Parameters
    ----------
    dirs : dict
        Directories dictionary.
    config : Config
        Model configuration.
    hf_all : pd.DataFrame
        Historical helpfile dataframe.
    hf_row : dict
        Current step helpfile row.
    outdir : str
        Output directory path.
    thermal_solve : bool, optional
        Whether to run an interior thermal solve or update mechanical mass and
        structure only (default is True). False is the structure solve after a giant
        impact: with the super-liquidus start-up re-solve (``temperature_mode =
        "liquidus_super"``, not SPIDER) its core temperature table goes through the row
        ``T_cmb``, else the deepest mantle T of a sampled previous structure, else no core
        table; other modes give that solve no core table.

    Raises
    ------
    RuntimeError
        When the solve leaves ``R_int`` or ``M_int`` not finite and positive; this solve has
        no fall-back, so the run stops.
    melting_guard.MeltingCurveRangeError
        The mantle leaves the valid pressure range of the melting curves the run reads. The check
        comes before the first interior solve.
    InitialConditionError
        When a structure leaves the table of a calculated melt (``melt_heat``) and this melt
        does not reach ``planet.delta_T_super``.
    """

    log.info('Using Zalmoxis to solve for interior structure')
    from proteus.interior_struct.zalmoxis import zalmoxis_solver

    nlev_b = get_nlevb(config)
    spider_dir = dirs.get('spider') if config.interior_energetics.module == 'spider' else None
    int_o = Interior_t(nlev_b, spider_dir=spider_dir, eos_dir=config.interior_struct.eos_dir)
    int_o.ic = 1

    # A T-dependent mantle EOS runs Zalmoxis in 'adiabatic' mode to select its EOS code
    # paths; the structure converges on the linear T guess before the adiabat gate, and
    # SPIDER supplies its own T(r) through entropy evolution.
    _temp_mode_override: str | None = None
    if (
        config.interior_energetics.module == 'spider'
        and config.planet.temperature_mode == 'isothermal'
        and (energetics_eos_key(config.interior_struct.zalmoxis.mantle_eos) or '').startswith(
            TDEP_EOS_PREFIXES
        )
    ):
        log.info(
            'Overriding Zalmoxis temperature_mode from isothermal to adiabatic '
            'for SPIDER coupling with T-dependent mantle EOS (local override, '
            'does not mutate config)',
        )
        _temp_mode_override = 'adiabatic'

    # Request SPIDER mesh file if interior module is SPIDER.
    # Pass the override as a parameter instead of mutating config.planet.
    num_spider_nodes = nlev_b if config.interior_energetics.module == 'spider' else 0
    with _melt_reaches_superheat(config, None, outdir):
        _cmb_radius, spider_mesh_file = zalmoxis_solver(
            config,
            outdir,
            hf_row,
            num_spider_nodes=num_spider_nodes,
            temperature_mode_override=_temp_mode_override,
        )
    _require_finite_structure(hf_row, 'start-up or post-impact structure solve')

    # liquidus_super: the first solve above integrated the mantle density against
    # Zalmoxis' internal linear-in-r temperature guess, which is colder and
    # denser in the deep mantle and not isentropic, so it solves the planet to a
    # radius too small for its own mass. Re-solve the IC structure against the
    # true super-liquidus adiabat T(P) so the initial condition is isentropic and
    # hydrostatically consistent (maximal radius at t=0). The first solve
    # populates hf_row['P_cmb'], so the adiabat grid is built to span the
    # converged pressure range with a small margin. SPIDER provides its own T(r)
    # through entropy evolution and is intentionally excluded.
    if _use_superliquidus_adiabat_ic(config):
        # after a giant impact (no thermal solve) the core keeps the core temperature of the run
        t_row = float(hf_row.get('T_cmb', 0.0) or 0.0)
        with _melt_reaches_superheat(config, hf_row, outdir):
            spider_mesh_file = _resolve_adiabatic_ic_structure(
                config,
                outdir,
                hf_row,
                num_spider_nodes,
                spider_mesh_file,
                core_t_anchor=None if thermal_solve or not t_row > 0 else t_row,
            )

    # Store mesh file path for subsequent SPIDER calls
    if spider_mesh_file:
        dirs['spider_mesh'] = spider_mesh_file
        # Save initial mesh as baseline for blending comparisons
        prev_path = spider_mesh_file + '.prev'
        shutil.copy2(spider_mesh_file, prev_path)
        dirs['spider_mesh_prev'] = prev_path

    # Mesh convergence starts inactive (no blending needed at init)
    dirs['mesh_shift_active'] = False
    dirs['mesh_convergence_steps'] = 0

    # Zalmoxis writes the P-S tables that SPIDER and Aragog's entropy solver read, from a
    # unified or two-phase PALEOS mantle; for any other mantle EOS (WolfBower2018,
    # RTPress100TPa) it returns None and the static FWL_DATA P-S tables are used.
    if config.interior_energetics.module in ('spider', 'aragog'):
        from proteus.interior_struct.zalmoxis import generate_spider_tables

        spider_tables = generate_spider_tables(config, outdir)
        if spider_tables is not None:
            dirs['spider_eos_dir'] = spider_tables['eos_dir']
            dirs['spider_solidus_ps'] = spider_tables['solidus_path']
            dirs['spider_liquidus_ps'] = spider_tables['liquidus_path']
        else:
            _provide_spider_eos_tables(config, outdir, dirs)

    check_structure(dirs, hf_row, config)

    # NOTE: run_interior runs with the *original* temperature_mode (restored
    # by the finally block above), not the overridden 'adiabatic'.  This is
    # correct: the Zalmoxis solver already used the adiabatic mode to compute
    # the structure, and run_interior (SPIDER/ARAGOG) manages its own T(r).
    if thermal_solve:
        run_interior(dirs, config, hf_all, hf_row, int_o)
    else:
        hf_row['M_mantle'] = hf_row['M_int'] - hf_row['M_core']
        update_planet_mass(hf_row)


def equilibrate_initial_state(dirs: dict, config: Config, hf_row: dict, outdir: str):
    """Iterate CALLIOPE + Zalmoxis until structure and composition converge.

    Runs volatile partitioning (CALLIOPE with optional binodal H2) followed
    by structure re-computation (Zalmoxis) in a loop. No SPIDER call.
    Convergence is checked on relative changes in R_int and P_surf.

    Called from proteus.py after the initial structure solve and volatile
    inventory setup. The converged state provides a self-consistent starting
    point for SPIDER's first time step.

    In the fO2 start mode (``proteus.outgas.fo2_start``) each pass drops the O seed
    from the first change of the mantle mass onwards. Row 0 then seeds O on the mantle
    of the interior mesh, even if the last pass left the mantle mass unchanged.

    Parameters
    ----------
    dirs : dict
        Directory paths (including spider_mesh, spider_eos_dir).
    config : Config
        PROTEUS configuration.
    hf_row : dict
        Current helpfile row with volatile masses, R_int, P_surf, T_magma, etc.
    outdir : str
        Output directory for Zalmoxis files.

    Raises
    ------
    RuntimeError
        When a structure solve of the loop leaves ``R_int`` or ``M_int`` not finite and
        positive; the loop has no fall-back for it, so the run stops.
    """
    from proteus.interior_struct.zalmoxis import generate_spider_tables, zalmoxis_solver
    from proteus.outgas.fo2_start import drop_seed, seeds_o_budget
    from proteus.outgas.wrapper import calc_target_elemental_inventories, run_outgassing

    max_iter = config.interior_struct.zalmoxis.equilibrate_max_iter
    tol = config.interior_struct.zalmoxis.equilibrate_tol
    nlev_b = get_nlevb(config)
    num_spider_nodes = nlev_b if config.interior_energetics.module == 'spider' else 0

    log.info(
        'Starting init equilibration loop (max %d iter, tol %.1f%%)',
        max_iter,
        tol * 100,
    )

    # Initialize convergence metrics (used in the warning if max_iter reached)
    delta_R = 1.0
    delta_P = 1.0

    # liquidus_super: re-solve the structure against the true super-liquidus
    # adiabat T(P), the same hand-off determine_interior_radius_with_zalmoxis
    # uses, so equilibration does not overwrite the isentropic, hydrostatically
    # consistent IC with the colder linear-in-r guess. The molten adiabat is set
    # by the surface superheat, not by the volatile composition this loop
    # iterates, so it is built once from the structure's current P_cmb. None =>
    # the linear guess (unchanged behaviour for SPIDER and non-liquidus_super
    # runs). P_cmb_grid records the upper pressure the grid was sized for so a
    # later iteration whose converged P_cmb exceeds it triggers a rebuild rather
    # than clipping the deep mantle to a flat T_cmb.
    adiabat_tfunc = None
    P_cmb_grid = 0.0
    use_adiabat = _use_superliquidus_adiabat_ic(config)
    if use_adiabat:
        P_cmb_seed = float(hf_row.get('P_cmb', 0.0) or 0.0)
        if P_cmb_seed > 0.0:
            P_cmb_grid = P_cmb_seed * _ADIABAT_IC_PCMB_MARGIN
            with interior_error_status(dirs):
                built = _build_superliquidus_adiabat_tp(config, hf_row, P_cmb_grid)
            if built is not None:
                adiabat_tfunc = built[0]

    mantle_moved = False
    for i in range(max_iter):
        R_old = float(hf_row.get('R_int', 0.0))
        P_old = float(hf_row.get('P_surf', 0.0))
        M_mantle_old = hf_row.get('M_mantle')

        # 1. Volatile partitioning: recompute elemental targets and
        #    run CALLIOPE to get atmosphere/melt distribution
        calc_target_elemental_inventories(dirs, config, hf_row)
        run_outgassing(dirs, config, hf_row, initial=True)

        # 2. Re-compute structure with updated composition (volatile_profile is
        #    built inside zalmoxis_solver from hf_row). When the super-liquidus
        #    adiabat is available, the structure is solved against it with a
        #    mass-anchor guard and rollback; on failure the iteration degrades
        #    to the linear-guess solve so init never aborts where the linear
        #    path would have converged. SPIDER and non-liquidus_super runs take
        #    the linear-guess solve unchanged.
        with interior_error_status(dirs):
            ok = False
            if adiabat_tfunc is not None:
                spider_mesh_file, ok = _solve_structure_with_adiabat_or_rollback(
                    config,
                    outdir,
                    hf_row,
                    num_spider_nodes,
                    adiabat_tfunc,
                )
                if not ok:
                    log.warning(
                        'Equilibration iter %d/%d: adiabat re-solve failed; '
                        'falling back to the linear-guess solve for this iteration.',
                        i + 1,
                        max_iter,
                    )
            if not ok:
                _cmb_radius, spider_mesh_file = zalmoxis_solver(
                    config,
                    outdir,
                    hf_row,
                    num_spider_nodes=num_spider_nodes,
                    temperature_function=None,
                )

            _require_finite_structure(hf_row, f'equilibration iter {i + 1}/{max_iter} solve')

        # Update M_mantle from Zalmoxis results (M_int and M_core are set
        # by zalmoxis_solver, but M_mantle is not). run_outgassing needs
        # an up-to-date M_mantle for dissolved fraction calculations.
        hf_row['M_mantle'] = float(hf_row.get('M_int', 0.0)) - float(hf_row.get('M_core', 0.0))

        # The O seed holds for the mantle it was made on, as the ppmw budgets do.
        mantle_moved |= hf_row['M_mantle'] != M_mantle_old
        if mantle_moved and seeds_o_budget(config):
            drop_seed(hf_row)

        # If this iteration's converged P_cmb now exceeds the pressure span the
        # adiabat grid was tabulated over, rebuild the adiabat so the deepest
        # mantle is not clipped to a flat T_cmb on the next iteration.
        if adiabat_tfunc is not None:
            P_cmb_now = float(hf_row.get('P_cmb', 0.0) or 0.0)
            if P_cmb_now > P_cmb_grid > 0.0:
                P_cmb_grid_new = P_cmb_now * _ADIABAT_IC_PCMB_MARGIN
                log.info(
                    'Equilibration iter %d/%d: converged P_cmb=%.1f GPa exceeds '
                    'the adiabat grid ceiling %.1f GPa; rebuilding the adiabat '
                    'to %.1f GPa.',
                    i + 1,
                    max_iter,
                    P_cmb_now / 1e9,
                    P_cmb_grid / 1e9,
                    P_cmb_grid_new / 1e9,
                )
                with interior_error_status(dirs):
                    rebuilt = _build_superliquidus_adiabat_tp(config, hf_row, P_cmb_grid_new)
                if rebuilt is not None:
                    adiabat_tfunc = rebuilt[0]
                    P_cmb_grid = P_cmb_grid_new

        # Update mesh path if written
        if spider_mesh_file:
            dirs['spider_mesh'] = spider_mesh_file
            prev_path = spider_mesh_file + '.prev'
            shutil.copy2(spider_mesh_file, prev_path)
            dirs['spider_mesh_prev'] = prev_path

        # 3. Check convergence
        R_new = float(hf_row.get('R_int', 0.0))
        P_new = float(hf_row.get('P_surf', 0.0))

        delta_R = abs(R_new - R_old) / R_old if R_old > 0 else 1.0
        delta_P = abs(P_new - P_old) / P_old if P_old > 0 else 1.0

        log.info(
            'Equilibration iter %d/%d: dR/R=%.4f, dP/P=%.4f (R=%.3e m, P=%.2f bar)',
            i + 1,
            max_iter,
            delta_R,
            delta_P,
            R_new,
            P_new,
        )

        if delta_R < tol and delta_P < tol:
            log.info('Equilibration converged after %d iterations', i + 1)
            break
    else:
        log.warning(
            'Equilibration did not converge after %d iterations (dR/R=%.4f, dP/P=%.4f)',
            max_iter,
            delta_R,
            delta_P,
        )

    # 4. Regenerate SPIDER EOS tables with final composition
    if config.interior_energetics.module in ('spider', 'aragog'):
        with interior_error_status(dirs):
            spider_tables = generate_spider_tables(config, outdir)
        if spider_tables is not None:
            dirs['spider_eos_dir'] = spider_tables['eos_dir']
            dirs['spider_solidus_ps'] = spider_tables['solidus_path']
            dirs['spider_liquidus_ps'] = spider_tables['liquidus_path']
    check_structure(dirs, hf_row, config)


def _remelt_scalar_backend(
    config: Config, dirs: dict, hf_row: dict, interior_o, f: float = 1.0
) -> None:
    """Re-melt a temperature-state backend (dummy or boundary) in place.

    These backends carry the mantle thermal state as a surface magma
    temperature they cool from the configured initial value. The re-melt raises
    that temperature by the melted share f of the lift to the initial value
    (``remelt.remelt_temperature``; at f = 1 the initial value, or the current
    temperature when it is higher), and rewrites every melt quantity derived
    from it together with the melt fraction and temperature on the interior
    arrays the same-iteration tidal call reads, so the impact iteration stays
    self-consistent. A row without a finite ``T_magma`` raises; ``remelt_mantle``
    writes interior status 21 for every error of these backends.
    """
    import numpy as np

    from proteus.interior_energetics.dummy import melt_state_from_temperature
    from proteus.interior_energetics.remelt import remelt_temperature

    t_end = float(hf_row['T_magma'])
    t_reset = remelt_temperature(t_end, config.planet.tsurf_init, f)
    state = melt_state_from_temperature(config, hf_row, t_reset)
    hf_row.update(state)
    # The boundary backend starts with the surface at the magma temperature.
    if config.interior_energetics.module == 'boundary':
        hf_row['T_surf'] = t_reset

    # Refresh the layer arrays the orbit/tides block reads later in this same iteration,
    # uniform over the layers (one, or the boundary backend's adiabat shells).
    n_layers = int(getattr(interior_o, 'nlev_s', 1))
    interior_o.phi = np.full(n_layers, state['Phi_global'])
    interior_o.temp = np.full(n_layers, t_reset)
    # The adiabat published before the impact no longer describes the mantle.
    interior_o.temp_profile = None

    if f == 1.0 and state['Phi_global'] < 1.0:
        log.warning(
            '    mantle re-melt left it only %.0f%% molten at %.0f K: planet.tsurf_init=%.0f K '
            'is below the liquidus. Raise planet.tsurf_init for a full re-melt.',
            100.0 * state['Phi_global'],
            t_reset,
            config.planet.tsurf_init,
        )
    if f < 1.0:
        verb = 'raised to' if t_reset > t_end else 'kept at'
    else:
        verb = 'reset to' if t_reset == config.planet.tsurf_init else 'kept at'
    log.info(
        '    mantle re-melted: T_magma %s %.0f K (melt fraction %.2f)',
        verb,
        t_reset,
        state['Phi_global'],
    )


def evaluate_molten_state(solver, hf_row: dict):
    """Evaluate Aragog molten initial condition state without time integration.

    Parameters
    ----------
    solver : EntropySolver
        Aragog solver instance.
    hf_row : dict
        Current helpfile row.

    Returns
    -------
    SolverOutput or None
        State evaluated at the molten entropy profile with no time step.
    """
    if not hasattr(solver, 'get_state'):
        return None

    from proteus.interior_energetics.aragog import state_solution

    prev_solution = getattr(solver, '_solution', None)
    try:
        solver._solution = state_solution(solver._S0, hf_row.get('Time', 0.0))
        return solver.get_state()
    finally:
        solver._solution = prev_solution


def write_melt_state(config: Config, hf_row: dict, interior_o, out) -> None:
    """Write the melt-state columns of an Aragog state without a time step to the row.

    Parameters
    ----------
    config : Config
        Model configuration.
    hf_row : dict
        Current helpfile row with ``M_mantle`` [kg]; the temperature, melt-fraction and lid
        columns and the phase masses change in place.
    interior_o : Interior_t
        Interior state whose solver gave ``out``.
    out : aragog.solver.entropy_solver.SolverOutput
        State from :func:`evaluate_molten_state`.
    """
    from proteus.interior_energetics.aragog import AragogRunner
    from proteus.interior_energetics.aragog_core import core_top_temperature

    output = AragogRunner._build_helpfile_output(
        out,
        hf_row,
        interior_o=interior_o,
        surface_d=hf_row['boundary_layer_thickness'],
        surface_bc_mode=config.interior_energetics.surface_bc_mode,
    )
    # T_cmb and T_cmb_node keep the impact row consistent; the T_core jump guard
    # reads T_cmb only on an Aragog that reports no intra-solve tcore_change_max.
    for key in (
        'T_magma',
        'T_cmb',
        'T_cmb_node',
        'Phi_global',
        'Phi_global_vol',
        'T_pot',
        'RF_depth',
    ):
        hf_row[key] = output[key]
    # The lid columns of the re-melted state, so that the atmosphere of the impact
    # iteration sees the molten surface, not the lid of the cooled mantle.
    for key in LID_COLUMNS:
        if key in output:
            hf_row[key] = output[key]
    if config.interior_energetics.aragog.core_bc == 'core_module':
        hf_row['core_T_top'] = core_top_temperature(out, output['T_cmb'])
    _split_mantle_mass(hf_row)


def _split_mantle_mass(hf_row: dict) -> None:
    """Divide ``M_mantle`` [kg] of the row into melt and solid by its ``Phi_global`` [1]."""
    if 'Phi_global' in hf_row and 'M_mantle' in hf_row:
        phi_g = min(max(float(hf_row['Phi_global']), 0.0), 1.0)
        m_mantle = float(hf_row['M_mantle'])
        hf_row['M_mantle_liquid'] = phi_g * m_mantle
        hf_row['M_mantle_solid'] = (1.0 - phi_g) * m_mantle


def _partial_remelt_profile(solver, S_end: np.ndarray, S_molten: np.ndarray, f: float):
    """Re-melted entropy profile of a partial re-melt on the solver's pre-impact mesh.

    The cell masses are the structural masses of the pre-impact mesh, its staggered
    effective density times the cell volume: they sum to the mantle mass before the
    impact (the row's M_mantle has already grown with the impact's structure solve),
    and the next solve carries the profile to the grown mesh in that frame.
    The melt fills from the largest staggered radius down (``remelt.remelt_weights``).
    """
    from proteus.interior_energetics.remelt import remelt_entropy, remelt_weights

    vol = np.asarray(solver._volume_flat, dtype=float).ravel()
    radii = np.asarray(solver._r_stag_flat, dtype=float).ravel()
    rho = np.asarray(solver.evaluator.mesh.staggered_effective_density, dtype=float).ravel()
    mass = rho * vol
    w = remelt_weights(f, mass, radii)
    log.info(
        '    partial re-melt f = %.4g: %.4e of %.4e kg melted, %d cells in full, %d in part',
        f,
        float(np.sum(w * mass)),
        float(np.sum(mass)),
        np.count_nonzero(w == 1.0),
        np.count_nonzero((w > 0.0) & (w < 1.0)),
    )
    return remelt_entropy(S_end, S_molten, w)


def check_magma_temperature(dirs: dict, T_magma: float) -> None:
    """Stop the run with status 21 where a solved magma temperature is not physical.

    Parameters
    ----------
    dirs : dict
        Run directories; the stop writes the status file.
    T_magma : float
        Solved magma temperature, before a limit on its rise [K].

    Raises
    ------
    ValueError
        Where T_magma is not between 0 and 1e6 K, or is NaN.
    """
    if not (0 < T_magma < 1e6):
        UpdateStatusfile(dirs, 21)
        raise ValueError('T_magma is out of range: %g K' % float(T_magma))


def allowed_rise(config: Config, T_magma_prev: float) -> float:
    """Largest rise of T_magma and of T_surf in one coupling step.

    Parameters
    ----------
    config : Config
        Model configuration, read for ``tmagma_atol`` [K] and ``tmagma_rtol``.
    T_magma_prev : float
        T_magma of the row before [K].

    Returns
    -------
    float
        ``tmagma_atol + tmagma_rtol * T_magma_prev`` [K].
    """
    limits = config.interior_energetics
    return limits.tmagma_atol + limits.tmagma_rtol * T_magma_prev


def guard_t_magma_clip(
    dirs: dict, hf_row: dict, prev_weight: float, clipped_from: float
) -> None:
    """Stop a run whose step clipped a rise of ``T_magma`` while a lid acted, else flag the row.

    Parameters
    ----------
    dirs : dict
        Run directories; the stop writes status 21.
    hf_row : dict
        Current helpfile row, with ``Time`` and, from the interior, ``lid_weight`` and
        ``lid_weight_max``; ``T_magma_clipped`` is set to 1 on it.
    prev_weight : float
        Lid weight of the row before, the start of the step.
    clipped_from : float
        ``T_magma`` [K] of the step before the clip.

    Raises
    ------
    RuntimeError
        Where the lid weight is above 0 at the start or the end of the step, or at an accepted
        state (``lid_weight_max``): a clipped lid step does not conserve energy.

    Notes
    -----
    Aragog sets ``lid_weight_max`` in its energy replay of the step. Where it runs no replay (a
    failed solve, fewer than 2 stored points, or no entropy table), Aragog gives NaN and the row
    stores 0, so the guard sees only the weights at the start and the end of the step.
    """
    weights = (prev_weight, hf_row.get('lid_weight', 0.0), hf_row.get('lid_weight_max', 0.0))
    w = max(float(np.nan_to_num(float(x))) for x in weights)
    if w > 0.0:
        UpdateStatusfile(dirs, 21)
        raise RuntimeError(
            f'T_magma clip from {float(clipped_from):.2f} K at t = {float(hf_row["Time"]):.6e} yr '
            f'in a step with a live lid (largest lid weight {w:.4g})'
        )
    hf_row['T_magma_clipped'] = 1


# Lid columns of the helpfile that a re-melt takes from the re-melted state.
LID_COLUMNS = (
    'lid_weight',
    'lid_conductance',
    'lid_delta',
    'lid_T_surface',
    'lid_T_base',
    'lid_T_node',
    'lid_weight_max',
)


def _remelt_aragog(
    config: Config, dirs: dict, hf_row: dict, interior_o, f: float = 1.0
) -> None:
    """Re-melt the Aragog mantle so the reset survives to the next solve.

    ``_set_entropy_ic`` alone only rewrites the solver's initial-state vector,
    which the next coupling step overwrites when it restores the entropy from
    the previous (cooled) solution. To make the re-melt stick, the restored
    profile carrier ``interior_o._last_entropy`` is set to the re-melted profile,
    the stale trajectory is cleared so the restore path cannot resurrect it,
    and the cached CMB-gradient state is cleared so it is re-derived from the
    re-melted profile rather than inherited from the cooled one. At f = 1 the
    re-melted profile is the molten initial condition in each cell, or the
    end-of-step entropy where that is higher; at f < 1 the outermost cells that
    hold f of the mantle mass take it and the deeper cells keep the end-of-step
    entropy (``_partial_remelt_profile``), so the re-melt never cools the mantle.
    A partial re-melt without a usable end-of-step profile raises instead of
    falling back to the full one. The solver first switches to the P-S tables
    the structure solve of this step built for the grown planet.

    The heat the re-melt injects is booked into ``hf_row['step_dE_impact_J']``
    using the solver's own entropy-transported heat quadrature over the jump
    from the end-of-step profile to the re-melted one, the same
    ``m T dS`` frame the conservation residual integrates. The quadrature runs on the solver's
    current, pre-impact mesh (the solver is rebuilt for the grown planet only
    at its next solve), so the booked value is the heat that re-melts the
    mantle the planet had when the impact struck; the impactor's own heat
    content arrives as part of the new initial condition and is not booked,
    the same way the run's t=0 heat content is not. The coupler adds the
    column to both sides of the energy budget, which keeps the residual closed
    across the impact for any booked value; the magnitude is therefore a
    defined convention quantified in the helpfile, not a quantity the residual
    itself can validate.

    With ``core_bc = 'core_module'`` the core keeps its temperature across the
    re-melt unless the re-melted base is hotter
    (``aragog_core_impact.remelt_core_module``); the core profile is refit to the
    grown core at the next solver reset, and the core's heat goes to
    ``step_dE_impact_core_J`` on the next kept row, not to ``step_dE_impact_J``, which
    stays the mantle's.

    The melt-state keys in ``hf_row`` (``T_magma``, ``T_cmb``, ``Phi_global``,
    ``Phi_global_vol``, ``T_pot``, ``RF_depth``, ``M_mantle_liquid``, ``M_mantle_solid``, and the
    lid columns)
    and the profile arrays on ``interior_o`` are updated to the re-melted
    profile evaluated without time integration, so downstream modules on the
    impact iteration read the post-impact melt state.
    """
    from proteus.interior_energetics.aragog import AragogRunner, phase_temperature

    if interior_o.aragog_solver is None:
        raise RuntimeError(
            'Cannot re-melt the mantle: the Aragog solver is not yet initialised. '
            'An impact cannot precede the first interior solve.'
        )

    solver = interior_o.aragog_solver

    # The structure solve of this step rebuilt the tables for the grown planet.
    if dirs.get('spider_eos_dir'):
        interior_o._spider_eos_dir = dirs['spider_eos_dir']
    AragogRunner._refresh_entropy_eos(config, interior_o)

    # The impact re-melts the state at the end of the landing step.
    sol = getattr(solver, 'solution', None)
    if sol is not None and sol.y.size > 0:
        S_block = solver.entropy_staggered
        S_end = S_block[:, -1] if S_block.ndim > 1 else S_block
    else:
        S_end = getattr(interior_o, '_last_entropy', None)
    if S_end is not None:
        S_end = np.asarray(S_end, dtype=float).ravel().copy()

    # A core_module core keeps its temperature across the re-melt; the lift below
    # raises it to the re-melted base, never lowers it.
    core_module = config.interior_energetics.aragog.core_bc == 'core_module'
    T_core_pre = None
    if core_module:
        T_core_pre = solver.get_current_core_temperature()
        if T_core_pre is None:  # a re-melt before this one dropped the solution
            T_core_pre = getattr(solver, '_T_core_init', None)

    if config.interior_energetics.aragog.core_bc == 'energy_balance':
        from proteus.interior_energetics.aragog_core_balance import hold_heat_for_remelt

        hold_heat_for_remelt(interior_o, solver)

    # Drop cooled trajectory and CMB gradient before rebuilding initial conditions.
    # This prevents hot-starting from obsolete profiles or restoring cooled fields.
    solver._solution = None
    if hasattr(solver, '_dSdr_cmb_init'):
        solver._dSdr_cmb_init = None
    if T_core_pre is not None:
        solver.set_initial_core_temperature(T_core_pre)

    # _set_entropy_ic returns the staggered molten profile it just set. Take it
    # from the return value rather than from the solver's solution object, which
    # holds no valid trajectory now and would in any case lag the reset.
    S_molten = AragogRunner._set_entropy_ic(config, interior_o, dirs['output'], hf_row)
    S_molten = np.asarray(S_molten, dtype=float).ravel()

    if S_end is None or S_end.size == 0:
        unbooked = 'no pre-impact entropy profile is available to measure the jump from'
    elif S_end.shape != S_molten.shape or not np.isfinite(S_end).all():
        unbooked = 'the end-of-step entropy profile is non-finite or not on the re-melt mesh'
    else:
        unbooked = None
    if unbooked is not None and f < 1.0:
        raise RuntimeError(
            f'Cannot apply a partial re-melt with f = {f:g}: {unbooked}. A full re-melt '
            "in its place would apply f = 1; set accretion.remelt = 'full' to accept that."
        )
    if unbooked is None:
        # An impact cannot cool the mantle: cells above the molten profile keep their entropy.
        if f == 1.0:
            S_new = np.maximum(S_end, S_molten)
        else:
            S_new = _partial_remelt_profile(solver, S_end, S_molten, f)
        # _set_entropy_ic left S_molten in the solver; at f = 1 this differs only when
        # a cell is above it.
        if np.any(S_new != S_molten):
            solver.set_initial_entropy(S_new)
        dE_impact = float(solver._step_heat_content(S_end, S_new))
    if unbooked is None:
        n_hot = np.count_nonzero(S_new > S_molten)
        if n_hot:
            log.info(
                "    re-melt keeps %d of %d cells above the temperature_mode='%s' profile",
                n_hot,
                S_new.size,
                config.planet.temperature_mode,
            )
        interior_o._last_entropy = S_new.copy()

        # Accumulate heat across multiple impacts within the same timestep
        # rather than overwriting previous impact energy.
        hf_row['step_dE_impact_J'] = float(hf_row.get('step_dE_impact_J') or 0.0) + dE_impact
        log.info('    re-melt heat injection %.3e J booked into the energy budget', dE_impact)
    else:
        interior_o._last_entropy = S_molten.copy()
        hf_row['step_dE_impact_J'] = float(hf_row.get('step_dE_impact_J') or 0.0)
        log.warning('    re-melt heat injection not booked: %s', unbooked)

    if core_module:
        from proteus.interior_energetics.aragog_core_impact import remelt_core_module

        S_ic = np.asarray(interior_o._last_entropy, dtype=float)
        if T_core_pre is None:
            raise ValueError('core_module: the solver holds no core temperature to re-melt')
        T_core_new = remelt_core_module(hf_row, interior_o, solver, T_core_pre, float(S_ic[0]))
        solver.set_initial_core_temperature(T_core_new)
        solver.set_initial_entropy(S_ic)

    log.info('    mantle re-melted: Aragog restarts from the re-melted entropy profile')
    interior_o.remelt_pending_reset = True

    molten_out = evaluate_molten_state(solver, hf_row)
    if molten_out is not None:
        AragogRunner._store_profiles(interior_o, molten_out, phase_temperature(config, solver))
        write_melt_state(config, hf_row, interior_o, molten_out)
        rfront_loc = config.interior_energetics.rfront_loc
        write_transition_columns(hf_row, solver, molten_out, rfront_loc)
    else:
        _split_mantle_mass(hf_row)


def _aragog_failure_cause(error: RuntimeError) -> str:
    """Name the cause of a failed Aragog call for the skip-step warning.

    Parameters
    ----------
    error : RuntimeError
        Error of the call that the wrapper absorbs.

    Returns
    -------
    str
        'Aragog retry-ladder exhaustion' when every attempt of the ladder failed,
        'Aragog CMB closure check failed (CMBClosureError)' for the CMB ledger check of
        aragog, else 'Aragog call failed (<error class>)'.
    """
    from aragog.solver.entropy_solver import CMBClosureError

    from proteus.interior_energetics.aragog import RetryLadderExhaustedError

    if isinstance(error, RetryLadderExhaustedError):
        return 'Aragog retry-ladder exhaustion'
    if isinstance(error, CMBClosureError):
        return 'Aragog CMB closure check failed (CMBClosureError)'
    return f'Aragog call failed ({type(error).__name__})'


def _skip_aragog_call_energy(hf_row: dict) -> None:
    """Set the per-call energy columns of a skipped Aragog step to 0, in place.

    A skipped call integrates nothing, so the energy ledgers must not count the
    previous call's values again.
    """
    for key in _ARAGOG_CALL_ENERGY_KEYS:
        hf_row[key] = 0.0


def _start_sets_status(exc: BaseException) -> bool:
    """Whether ``Proteus.start`` gives the status: 20 for missing data, an error of the file
    system, a missing package or a resume with another settling law, 25 for a stopped run."""
    from proteus.interior_energetics.resume_laws import ResumeSeparationLawError
    from proteus.interior_struct.zalmoxis import ZalmoxisMissingEOSFilesError

    other = (OSError, ImportError, ZalmoxisMissingEOSFilesError, ResumeSeparationLawError)
    return isinstance(exc, other) or run_was_stopped(exc)


@contextmanager
def interior_error_status(dirs: dict):
    """Record status 21 (interior model) when the block fails; the exception goes on unchanged.

    Missing data and a stopped run keep the status that ``Proteus.start`` gives them, and an
    error status that the failed call wrote stays. On a full disk nothing is recorded.
    """
    try:
        yield
    except Exception as exc:
        with suppress(OSError):
            if not _start_sets_status(exc) and ReadStatus(dirs['output']) < 20:
                UpdateStatusfile(dirs, 21)
        raise


def remelt_mantle(
    dirs: dict, config: Config, hf_row: dict, interior_o, event=None, f: float = 1.0
) -> None:
    """Raise the melted share of the mantle to its initial condition after a giant impact.

    The impact melts the mass fraction f of the mantle (1 for a full re-melt),
    which is raised to the initial condition recomputed for the current, grown
    planet; parts that are already hotter keep their state, and at f < 1 the
    deeper mantle keeps its end-of-step state (``interior_energetics.remelt``).
    The largest f of the row goes to ``hf_row['f_remelt']``. The reset is applied
    to the running interior state, and an ``impact_reset`` flag is raised on
    ``interior_o`` so the next
    interior solve does not clip the resulting temperature jump as if it were
    a solver glitch.

    The backends carry their state differently, so each is reset in its own
    terms: the dummy and boundary backends cool a surface temperature, which is
    raised to the configured initial value (or kept when higher) together with
    every quantity derived from it. An accretion run on the boundary interior is
    refused at configuration load, so its branch serves only direct calls. Aragog
    raises the melted cells to their entropy initial condition (or keeps a higher entropy) and
    carries that profile through the reset the coupling performs on the next step.
    The re-melt never cools the mantle.
    SPIDER keeps its state in a restart file written by the external binary and
    has no validated re-melt path; an accretion run on SPIDER is refused at
    configuration load, and this backstop refuses it at the first impact.

    Every error of the backend re-melt, at any f, and an f that is not a valid fraction
    (for any module) write interior status 21 before the error reaches the caller, so a run
    that stops here does not read as running; SPIDER and an unknown module write status 20.
    Missing reference data and a stopped run get their status in ``Proteus.start``.

    Parameters
    ----------
    dirs : dict
        Directories dictionary.
    config : Config
        Model configuration.
    hf_row : dict
        Current helpfile row, mutated in place for the scalar backends.
    interior_o : Interior_t
        Interior state, reset in place; its ``impact_reset`` flag is raised.
    event : ImpactEvent, optional
        The impact being applied, used only to log the impact energy against
        the enthalpy the re-melt injects.
    f : float
        Melted mass fraction of the mantle [1], in [0, 1].

    Raises
    ------
    NotImplementedError
        If the interior module has no supported re-melt path (SPIDER).
    ValueError
        If f is not a finite number in [0, 1], the interior module is unrecognised,
        or a core_module solver holds no core temperature, or its core or basal
        temperature is not finite
        (``aragog_core_impact.remelt_core_module``).
    RuntimeError
        If the Aragog solver has not been initialised, or a partial re-melt has no
        usable end-of-step entropy profile.
    """
    from proteus.interior_energetics.remelt import check_melt_fraction

    try:
        f = check_melt_fraction(f)
    except ValueError:
        UpdateStatusfile(dirs, 21)
        raise
    module = config.interior_energetics.module

    # The column accumulates over a step, so a second impact inside one
    # timestep would otherwise be weighed against the running total instead of
    # against its own injection.
    booked_before = float(hf_row.get('step_dE_impact_J') or 0.0)

    match module:
        case 'dummy' | 'boundary' | 'aragog':
            backend = _remelt_aragog if module == 'aragog' else _remelt_scalar_backend
            with interior_error_status(dirs):
                backend(config, dirs, hf_row, interior_o, f)
        case 'spider':
            UpdateStatusfile(dirs, 20)
            raise NotImplementedError(
                'Giant-impact mantle re-melt is not supported with the SPIDER '
                'interior. SPIDER holds its state in a restart file written by the '
                'external binary, and no validated re-melt path exists yet. Use '
                "interior_energetics.module = 'aragog' for accretion runs."
            )
        case _:
            UpdateStatusfile(dirs, 20)
            raise ValueError(f'Cannot re-melt the mantle: unknown interior module {module!r}')

    # Tell the time-stepper's limiter the coming temperature jump is a
    # deliberate impact re-melt, not a solver anomaly to be clipped away.
    interior_o.impact_reset = True
    hf_row['T_magma_clipped'] = 0  # the re-melt set T_magma
    hf_row['f_remelt'] = max(float(hf_row.get('f_remelt') or 0.0), f)

    # Compare booked heat injection against impact kinetic energy. The ratio
    # checks physical plausibility since energy residuals cannot detect scaling errors.
    if event is not None:
        reduced = (
            event.M_target_before
            * event.M_impactor
            / (event.M_target_before + event.M_impactor)
        )
        e_impact = 0.5 * reduced * event.v_impact**2
        dE_impact = float(hf_row.get('step_dE_impact_J') or 0.0) - booked_before
        log.info('    impact kinetic energy %.3e J', e_impact)

        if e_impact > 0.0 and dE_impact != 0.0:
            retained = dE_impact / e_impact
            log.info('    re-melt injection is %.3f of the impact kinetic energy', retained)
            if not _REMELT_RETAINED_BAND[0] <= retained <= _REMELT_RETAINED_BAND[1]:
                log.warning(
                    '    re-melt injection is %.3g of the impact kinetic energy, outside '
                    'the physically expected band [%.2g, %.2g]. The re-melt raises the '
                    'melted share of the mantle '
                    'to the temperature-mode initial condition (hotter parts keep their '
                    'state), so its cost is set by the mantle rather than by this collision: a cool mantle '
                    'struck by a small impactor absorbs far more than the impact carried, '
                    'and a mantle already near the initial condition absorbs far less. '
                    'Treat the thermal response to this impact as a property of the '
                    'initial condition, not of the collision.',
                    retained,
                    _REMELT_RETAINED_BAND[0],
                    _REMELT_RETAINED_BAND[1],
                )


def solve_structure(
    dirs: dict,
    config: Config,
    hf_all: pd.DataFrame,
    hf_row: dict,
    outdir: str,
    thermal_solve: bool = True,
    mass: float | None = None,
):
    """Solve for the planet structure based on the method set in the configuration file.

    If the structure is set by the radius, then this is trivial because the radius is used
    as an input to the interior modules anyway. If the structure is set by mass, then it is
    solved as an inverse problem for now.

    Parameters
    ----------
    dirs : dict
        Directories dictionary.
    config : Config
        Model configuration.
    hf_all : pd.DataFrame
        Historical helpfile dataframe.
    hf_row : dict
        Current step helpfile row.
    outdir : str
        Output directory path.
    thermal_solve : bool, optional
        Whether to run an interior thermal solve or update mechanical mass and
        structure only (default is True).
    mass : float or None, optional
        Interior mass [kg] of a dummy structure; another structure module refuses it.

    Raises
    ------
    melting_guard.MeltingCurveRangeError
        A Zalmoxis mantle leaves the valid pressure range of the melting curves the run reads.
    """
    if mass is not None and config.interior_struct.module != 'dummy':
        raise ValueError('an explicit interior mass needs interior_struct.module = "dummy"')
    # Set by total mass (mantle + core + volatiles)
    if config.planet.mass_tot is not None:
        # Choose the method to determine the interior radius
        match config.interior_struct.module:
            case 'dummy':
                return determine_interior_radius_with_dummy(
                    dirs, config, hf_all, hf_row, outdir, thermal_solve=thermal_solve, mass=mass
                )
            case 'spider':
                if not thermal_solve:
                    raise ValueError(
                        "interior_struct.module = 'spider' does not support thermal_solve=False"
                    )
                return determine_interior_radius(dirs, config, hf_all, hf_row, outdir)
            case 'zalmoxis':
                # Zalmoxis computes its own radius; temporarily disable orbital
                # feedback during structure solve (restored after return).
                _orig_orbit_module = config.orbit.module
                config.orbit.module = 'dummy'
                try:
                    if config.params.stop.solid.phi_crit < 0.01:
                        log.warning(
                            'phi_crit=%.4f is below 0.01. Zalmoxis cases may plateau '
                            'at ~0.9%% melt fraction, so phi_crit < 0.01 can prevent '
                            'the simulation from terminating. Consider phi_crit >= 0.01.',
                            config.params.stop.solid.phi_crit,
                        )
                    return determine_interior_radius_with_zalmoxis(
                        dirs, config, hf_all, hf_row, outdir, thermal_solve=thermal_solve
                    )
                finally:
                    config.orbit.module = _orig_orbit_module
        raise ValueError(
            f"Invalid structure interior module selected '{config.interior_struct.module}'"
        )

    else:
        raise ValueError('planet.mass_tot must be set to solve for the interior structure')


@contextmanager
def _core_module_status(config: Config, dirs: dict):
    """Write the interior error status when a ``core_module`` set-up or call raises ``ValueError``.

    Aragog and the core helpers refuse a core state outside the model with that error, which
    ends the run. Every other core boundary passes through unchanged.
    """
    try:
        yield
    except ValueError:
        if config.interior_energetics.aragog.core_bc == 'core_module':
            UpdateStatusfile(dirs, 21)
        raise


@contextmanager
def _melt_reaches_superheat(config: Config, hf_row: dict | None, outdir: str):
    """Raise InitialConditionError in place of StructureInvariantError when a ``liquidus_super``
    start asks more superheat than its calculated melt (``melt_heat``) has.

    The first structure takes an estimated P_cmb, so its adiabat can leave the melt table before
    the entropy of the start is solved. ``hf_row`` is None for this solve: after an impact the row
    still holds the P_cmb of the smaller planet. Every other refused structure raises unchanged.
    """
    from zalmoxis.invariants import StructureInvariantError

    try:
        yield
    except StructureInvariantError as exc:
        from proteus.interior_struct.zalmoxis import (
            _anchor_failure_deferred,
            generate_spider_tables,
        )

        if (
            config.planet.temperature_mode == 'liquidus_super'
            and 'outside the melt table' in str(exc)
            and _anchor_failure_deferred(config)
        ):
            tables = generate_spider_tables(config, outdir)
            solve_superliquidus_entropy_from_tables(config, hf_row, tables['eos_dir'])
        raise


def lid_flux_provider(config, hf_row: dict):
    """Flux of the atmosphere [W m-2] at a surface temperature, for the lid-cap corrector.

    Parameters
    ----------
    config : Config
        Configuration options for PROTEUS.
    hf_row : dict
        Current helpfile row.

    Returns
    -------
    callable or None
        ``T_surf -> F_atm`` for the dummy atmosphere (the lid refuses ``planet.prevent_warming``
        at config load, so no lower limit applies); None for a fixed dummy flux and for the other
        modules, which take the slope of the rows without the corrector.
    """
    if config.atmos_clim.module != 'dummy':
        return None
    fixed_flux = getattr(config.atmos_clim.dummy, 'fixed_flux', -1.0)
    if isinstance(fixed_flux, (int, float)) and fixed_flux > 0:
        return None
    from proteus.atmos_clim.dummy import net_flux

    return lambda T: net_flux(config, hf_row, T)


def run_interior(
    dirs: dict,
    config: Config,
    hf_all: pd.DataFrame,
    hf_row: dict,
    interior_o: Interior_t,
    atmos_o=None,
    verbose: bool = True,
    write_data: bool = True,
    save_history_on_error: bool = True,
):
    """Run interior mantle evolution model.

    Parameters
    ----------
        dirs : dict
            Dictionary of directories.
        config : Config
            Model configuration
        hf_all : pd.DataFrame
            Dataframe of historical runtime variables
        hf_row : dict
            Dictionary of current runtime variables
        interior_o : Interior_t
            Interior struct.
        atmos_o : Atmos_t or None
            Atmosphere struct. Required only for the boundary backend; the
            other backends ignore it.
        verbose : bool
            Verbose printing enabled.
        write_data : bool
            Write per-timestep data files (NetCDF/JSON) to disk. When False,
            the solver still runs but skips the data file write. Used by the
            dt_write time guard to prevent excessive output during rapid
            early evolution. SPIDER JSON writes are unaffected (managed by
            the C binary).
        save_history_on_error : bool
            Save accepted rows on an Aragog step bound. On the first resumed
            step the selected snapshot can precede the last row on disk.
    """

    interior_o.trap_snapshot = None
    hf_row['T_magma_clipped'] = 0
    # Use the appropriate interior model
    if verbose:
        log.debug('Evolve interior...')
    log.debug('Using %s module to evolve interior' % config.interior_energetics.module)

    # Consume one-shot giant-impact re-melt flag up front to avoid suppressing
    # temperature-jump clipping on subsequent ordinary steps.
    impact_reset = getattr(interior_o, 'impact_reset', False)
    interior_o.impact_reset = False
    no_warming = (
        _prevent_warming_clamp_active(config) and interior_o.ic == 2 and not impact_reset
    )

    # Write tidal heating file
    if config.interior_energetics.heat_tidal:
        interior_o.write_tides(dirs['output'])

    if config.interior_energetics.module == 'spider':
        # Import
        from proteus.interior_energetics.spider import ReadSPIDER, RunSPIDER

        # Run SPIDER (pass external mesh file if available from Zalmoxis).
        # Note: write_data is not forwarded here. SPIDER JSON output is
        # controlled by the C binary; Python cannot suppress it per-timestep.
        mesh_file = dirs.get('spider_mesh')
        try:
            RunSPIDER(dirs, config, hf_all, hf_row, interior_o, mesh_file=mesh_file)
            interior_o.spider_fail_count = 0
        except (InitialConditionError, *ANCHOR_PASSTHROUGH_ERRORS):
            # No valid initial condition exists, or a programming error; a retry
            # cannot fix either.
            raise
        except RuntimeError as e:
            interior_o.spider_fail_count += 1
            hf_row['interior_converged'] = -1.0
            log.warning(
                'SPIDER CVode failure #%d/%d. '
                'Keeping previous interior state for this step. Error: %s',
                interior_o.spider_fail_count,
                _SPIDER_MAX_CONSECUTIVE_FAILS,
                str(e)[:200],
            )
            if interior_o.spider_fail_count >= _SPIDER_MAX_CONSECUTIVE_FAILS:
                log.error(
                    'SPIDER failed %d consecutive times. Aborting.',
                    interior_o.spider_fail_count,
                )
                raise
            # Skip ReadSPIDER; keep hf_row values from previous step.
            # The interior state is stale by one coupling step, but the
            # atmosphere + outgassing still advance. The stale interior
            # pushes the planet past the stiff rheological transition.
            #
            # IMPORTANT: still advance interior_o.dt and _spider_cumulative_time
            # so that main-loop bookkeeping stays consistent. Without this,
            # the main loop at proteus.py:496 increments hf_row['Time'] by the
            # previous successful dt (stale) while _spider_cumulative_time is
            # frozen, leaving the two counters desynchronised by one dtswitch
            # per fallback event. That in turn confuses the retry ladder on
            # the next attempt.
            from proteus.interior_energetics.timestep import next_step

            dtswitch = next_step(
                config,
                dirs,
                hf_row,
                hf_all,
                1.0,
                interior_o=interior_o,
            )
            interior_o._spider_cumulative_time += dtswitch
            interior_o.dt = dtswitch
            update_gravity(hf_row)  # the kept row can come from an older helpfile
            return
        sim_time, output = ReadSPIDER(
            dirs,
            config,
            hf_row['R_int'],
            interior_o,
            surface_d=hf_row['boundary_layer_thickness'],
        )

    elif config.interior_energetics.module == 'aragog':
        from aragog.solver import entropy_solver

        from proteus.interior_energetics.aragog import AragogRunner, InteriorStalledError
        from proteus.interior_energetics.surface_flux_law import StepHeatError

        with _core_module_status(config, dirs):
            runner = AragogRunner(config, dirs, hf_row, hf_all, interior_o)
        runner._lid_flux_at = lid_flux_provider(config, hf_row)
        try:
            with _core_module_status(config, dirs):
                sim_time, output = runner.run_solver(
                    hf_row,
                    interior_o,
                    dirs,
                    write_data=write_data,
                )
            interior_o.aragog_fail_count = 0
        except getattr(entropy_solver, 'AragogStepBoundError', ()) as exc:
            from proteus.utils.coupler import WriteHelpfileToCSV

            UpdateStatusfile(dirs, 21, reason=str(exc))
            if save_history_on_error and hf_all is not None and not hf_all.empty:
                WriteHelpfileToCSV(dirs['output'], hf_all)
            raise
        except (
            InteriorStalledError,
            MantleBaseError,
            StepHeatError,
            entropy_solver.AcceptedStateRangeError,
        ):
            # Zero progress across successful steps, an impossible mantle base, an accepted state
            # outside the EOS tables on the last attempt, or a wrong heat of the step: stop, not
            # under the retry counter.
            UpdateStatusfile(dirs, 21)
            raise
        except RuntimeError as e:
            exit_if_stopped()
            interior_o.aragog_fail_count += 1
            hf_row['interior_converged'] = -1.0
            cause = _aragog_failure_cause(e)
            log.warning(
                '%s #%d/%d. Keeping previous interior state for this step. Error: %s',
                cause,
                interior_o.aragog_fail_count,
                _ARAGOG_MAX_CONSECUTIVE_FAILS,
                str(e)[:200],
            )
            if interior_o.aragog_fail_count >= _ARAGOG_MAX_CONSECUTIVE_FAILS:
                log.error(
                    'Aragog failed %d consecutive times. Aborting. Last cause: %s',
                    interior_o.aragog_fail_count,
                    cause,
                )
                raise
            # Keep the previous step's hf_row with the call energies at 0; the solver holds
            # the state this call started from, and the other modules advance.
            _skip_aragog_call_energy(hf_row)
            from proteus.interior_energetics.timestep import next_step

            dtswitch = next_step(
                config,
                dirs,
                hf_row,
                hf_all,
                1.0,
                interior_o=interior_o,
            )
            interior_o.dt = dtswitch
            update_gravity(hf_row)  # the kept row can come from an older helpfile
            return

    elif config.interior_energetics.module == 'boundary':
        from proteus.interior_energetics.boundary import BoundaryRunner

        # The next step starts from T_magma of the row, so its melt has to fit the limited value.
        T_p_max = np.inf
        if hf_row['Time'] > 0 and not (impact_reset or no_warming):
            T_magma_prev = float(hf_all.iloc[-1]['T_magma'])
            T_p_max = T_magma_prev + allowed_rise(config, T_magma_prev)
        BoundaryRunnerInstance = BoundaryRunner(
            config, dirs, hf_row, hf_all, interior_o, atmos_o
        )
        sim_time, output = BoundaryRunnerInstance.run_solver(hf_row, interior_o, dirs, T_p_max)

    elif config.interior_energetics.module == 'dummy':
        # Import
        from proteus.interior_energetics.dummy import run_dummy_int

        # Run dummy interior
        sim_time, output = run_dummy_int(config, dirs, hf_row, hf_all, interior_o)

    hf_row['interior_converged'] = 1.0  # the boundary interior writes its own outcome
    # Read output
    for k in output.keys():
        if k in hf_row.keys():
            val = output[k]
            # Convert numpy arrays and scalars to Python scalars for NumPy 2.0 compatibility
            if isinstance(val, np.generic):
                hf_row[k] = val.item()
            elif np.isscalar(val):
                hf_row[k] = val
            else:
                try:
                    arr = np.asarray(val)
                    if arr.size == 1 and hasattr(arr, 'item'):
                        hf_row[k] = arr.item()
                    else:
                        hf_row[k] = val
                except Exception as exc:
                    log.error(
                        'Failed to convert output value for key %r (%r) to a NumPy array/scalar (%s: %s)',
                        k,
                        val,
                        type(exc).__name__,
                        exc,
                    )
                    raise

    # Update rheological parameters
    #    Only calculate viscosity here if using dummy module
    calc_visc = bool(config.interior_energetics.module == 'dummy')
    interior_o.update_rheology(visc=calc_visc, config=config, dirs=dirs)

    # Ensure values are >= 0
    for k in ('M_mantle', 'M_mantle_liquid', 'M_mantle_solid', 'M_core', 'Phi_global'):
        hf_row[k] = max(hf_row[k], 0.0)

    # Check that the new temperature is remotely reasonable
    check_magma_temperature(dirs, hf_row['T_magma'])

    # Update dry interior mass and the surface gravity that the other modules read
    apply_structure_mass(config, hf_row)
    update_gravity(hf_row)

    # Update planet mass
    update_planet_mass(hf_row)

    # Apply step limiters. The warming clamp and large-increase clips are skipped
    # after giant-impact re-melts so temperature jumps are preserved.
    if hf_row['Time'] > 0:
        # Prevent increasing surface temperature, if enabled. Gated by
        # _prevent_warming_clamp_active(); the runaway-T fallback below
        # remains active regardless.
        T_magma_prev = float(hf_all.iloc[-1]['T_magma'])
        T_surf_prev = float(hf_all.iloc[-1]['T_surf'])
        Phi_global_prev = float(hf_all.iloc[-1]['Phi_global'])
        F_int_prev = float(hf_all.iloc[-1]['F_int'])
        if no_warming:
            hf_row['Phi_global'] = min(hf_row['Phi_global'], Phi_global_prev)
            hf_row['T_magma'] = min(hf_row['T_magma'], T_magma_prev)
            hf_row['T_surf'] = min(hf_row['T_surf'], T_surf_prev)
            hf_row['F_int'] = min(hf_row['F_int'], F_int_prev)

        # Enforce positive F_int floor under prevent_warming for all ic values.
        # This floor remains active during impact steps to prevent negative fluxes.
        if _prevent_warming_clamp_active(config):
            hf_row['F_int'] = max(1.0e-8, hf_row['F_int'])

        # Limit the rise of T_magma and T_surf, not the melt fraction. Skipped on impact steps
        # and on Aragog steps that top_cell_dt_limit keeps within a finite tau_drain.
        aragog_top_dt_limit = (
            config.interior_energetics.module == 'aragog'
            and getattr(
                getattr(config.interior_energetics, 'aragog', None),
                'top_cell_dt_limit',
                False,
            )
            is True
            and getattr(interior_o, '_tau_drain_cap_valid', False) is True
        )
        if not aragog_top_dt_limit and not impact_reset:
            dT_max = allowed_rise(config, T_magma_prev)
            if hf_row['T_magma'] > T_magma_prev + dT_max:
                log.warning('Prevented large increase to T_magma!')
                log.warning('   Clipped from %.2f K' % hf_row['T_magma'])
                guard_t_magma_clip(
                    dirs,
                    hf_row,
                    float(hf_all.iloc[-1].get('lid_weight', 0.0)),
                    hf_row['T_magma'],
                )
                hf_row['T_magma'] = T_magma_prev + dT_max

            if hf_row['T_surf'] > T_surf_prev + dT_max:
                log.warning('Prevented large increase to T_surf!')
                log.warning('   Clipped from %.2f K' % hf_row['T_surf'])
                hf_row['T_surf'] = T_surf_prev + dT_max

    # Print result of interior module
    if verbose:
        log.info('    T_magma    = %.3f K' % float(hf_row['T_magma']))
        log.info('    Phi_global = %.3f  ' % float(hf_row['Phi_global']))
        log.info('    RF_depth   = %.3f  ' % float(hf_row['RF_depth']))
        log.info('    F_int      = %.2e W m-2' % float(hf_row['F_int']))
        if config.interior_energetics.heat_tidal:
            log.info('    F_tidal    = %.2e W m-2' % float(hf_row['F_tidal']))
        if config.interior_energetics.heat_radiogenic:
            log.info('    F_radio    = %.2e W m-2' % float(hf_row['F_radio']))

    # Melt redox tracking (no-op unless planet.fO2_source = 'from_mantle_redox'), after
    # the T_magma clamping so its fO2 uses the T_magma the outgassing uses.
    from proteus.interior_chem.redox import update_melt_redox

    update_melt_redox(interior_o, hf_row, config, dt=float(sim_time) - float(hf_row['Time']))

    # Store the fO2 profile and tracker state with this step's output (Aragog: in
    # its _int.nc; SPIDER: a _redox.nc every step, as resume can land on any JSON).
    write_data = write_data or is_level_row(hf_row)
    if write_data or config.interior_energetics.module == 'spider':
        finish_snapshot(config, dirs, sim_time, interior_o, hf_row)

    # Actual time step size.
    # Use SPIDER's actual sim_time (read from 'time_years' inside the JSON,
    # not from the llround'd filename) to compute the true dt. This fixes
    # the desync where PROTEUS advanced by dtswitch while SPIDER only
    # evolved to a tsurf_poststep_change truncation point. The previous
    # approach (always using dtswitch) caused PROTEUS's clock to race
    # ahead of SPIDER's internal state by hundreds to thousands of years
    # when the poststep change limit was hit every step.
    interior_o.dt = float(sim_time) - hf_row['Time']
    if interior_o.dt <= 0:
        # sim_time <= hf_row['Time'] happens for every backend at the first
        # step (ic == 1 returns sim_time == Time), and for a genuine solver
        # rollback mid-run (rare; e.g. SPIDER reloading a stale JSON state).
        # Fall back to dtswitch so the main loop neither stalls nor goes
        # backwards. This is expected at initialisation and only noteworthy
        # afterwards, so the message is demoted to debug on the first step.
        from proteus.interior_energetics.timestep import next_step

        dtswitch = next_step(
            config,
            dirs,
            hf_row,
            hf_all,
            1.0,
            interior_o=interior_o,
        )
        module = config.interior_energetics.module
        if interior_o.ic == 1:
            log.debug(
                '%s reported sim_time (%.2f yr) == hf_row[Time] (%.2f yr) at '
                'initialisation; using dtswitch=%.2f yr',
                module,
                float(sim_time),
                hf_row['Time'],
                dtswitch,
            )
        else:
            log.warning(
                '%s sim_time (%.2f yr) <= hf_row[Time] (%.2f yr); '
                'falling back to dtswitch=%.2f yr',
                module,
                float(sim_time),
                hf_row['Time'],
                dtswitch,
            )
        interior_o.dt = dtswitch

    # Note: Aragog mesh refresh after a Zalmoxis re-solve runs through the
    # normal coupling path. update_structure_from_interior (below) writes a
    # new zalmoxis_output.dat with current R_int / R_core / gravity. The
    # next interior step reaches AragogRunner.setup_or_update_solver
    # (aragog.py:116), which calls update_structure to copy the updated
    # scalars into solver.parameters.mesh, then solver.reset(), which
    # re-reads the external EOS file (entropy_solver.py:441 with
    # eos_method=2). The init-time equilibrate_initial_state loop runs
    # CALLIOPE + Zalmoxis before the Aragog solver exists, so no refresh
    # is needed there: the first Aragog setup_solver call after
    # equilibration sees the final zalmoxis_output.dat.


def _linux_map_count() -> int:
    """Count virtual memory areas in the current Linux process."""
    with open('/proc/self/maps', 'rb') as maps:
        return sum(1 for _ in maps)


def _clear_jax_caches_after_resolve(config: Config) -> None:
    """Limit JAX memory maps after an accepted Aragog structure update.

    On Linux, clear above half the process map limit. Also clear if either
    count is unreadable or the limit is zero or nonnumeric. Other systems
    keep the compiled programs.
    """
    jax = sys.modules.get('jax')
    if jax is None or config.interior_energetics.module != 'aragog':
        return
    if sys.platform != 'linux':
        log.debug('Keeping JAX caches outside Linux')
        return
    try:
        with open('/proc/sys/vm/max_map_count', 'rb') as limit_file:
            limit = int(limit_file.read())
        count = _linux_map_count()
    except Exception as exc:
        reason = f'Linux map counts unavailable: {exc}'
    else:
        if 2 * count <= limit:
            return
        reason = f'{count} of {limit} maps'
    t0 = time.perf_counter()
    try:
        jax.clear_caches()
    except Exception as exc:
        log.warning('JAX caches not cleared after the structure re-solve: %s', exc)
        return
    log.info(
        'JAX caches cleared after the structure re-solve (%s, %.2f s)',
        reason,
        time.perf_counter() - t0,
    )


def _commit_structure_refs(hf_row: dict) -> None:
    """Make the current state the reference of the structure-update triggers.

    Sets ``struct_ref_time`` [yr], ``struct_ref_T_magma`` [K], ``struct_ref_Phi`` and, when
    ``M_mantle > 0``, the dissolved mass fractions ``struct_ref_w_{species}_liquid``
    (``{species}_kg_liquid / M_mantle``) in the row, which carries them to the next step and
    to a resume.
    """
    hf_row['struct_ref_time'] = float(hf_row['Time'])
    hf_row['struct_ref_T_magma'] = float(hf_row['T_magma'])
    hf_row['struct_ref_Phi'] = float(hf_row['Phi_global'])
    M_mantle = float(hf_row.get('M_mantle', 0.0))
    if M_mantle > 0:
        for species in _COMPOSITION_SENTINEL_SPECIES:
            hf_row[f'struct_ref_w_{species}_liquid'] = (
                float(hf_row.get(f'{species}_kg_liquid', 0.0)) / M_mantle
            )


def _eos_grid_extent_up_step(eos_path: str, hf_row: dict) -> bool:
    """Report whether a regenerated EOS mesh's outer radius up-steps past tolerance.

    A composition-triggered structure re-solve under the super-liquidus adiabat IC
    can write a ``zalmoxis_output.dat`` whose radial grid extends a few km beyond
    the retained ``R_int`` while the scalar ``hf_row['R_int']`` itself stays at the
    running minimum. The scalar monotonic-radius guard compares only that scalar,
    so it stays silent, and the inconsistent mesh reaches Aragog, whose
    ``solver.entropy_solver._validate_eos_radius_range`` then raises
    ``External EOS radius range [...] inconsistent with mesh bounds [...]`` on the
    ``er[-1] > outer + atol`` branch. This predicate reproduces that exact
    comparison on the just-written file so the structure-resolve guard can reject
    the same states Aragog would crash on, before Aragog loads them.

    Parameters
    ----------
    eos_path : str
        Path to the regenerated ``zalmoxis_output.dat`` (column 0 is the radial
        grid ``r`` in metres, ascending from the CMB to the surface).
    hf_row : dict
        Helpfile row carrying the retained ``R_int`` (mesh outer bound) and
        ``R_core`` (mesh inner bound) the next Aragog solve will use.

    Returns
    -------
    bool
        ``True`` only when the file's outer grid radius exceeds the retained
        ``R_int`` by more than Aragog's tolerance ``max(1 m, 1e-9 * span)``, i.e.
        the cross-table representation artifact. ``False`` for a consistent grid,
        an unreadable or degenerate file, or a non-positive ``R_int`` (the caller
        then takes the unchanged success path: pure pass-through).
    """
    try:
        er = np.loadtxt(eos_path, usecols=0)
    except (OSError, ValueError):
        # An unreadable or malformed file is not the artifact this guard targets;
        # let the existing failure handling deal with it, never a spurious reject.
        return False
    er = np.asarray(er, dtype=float).ravel()
    if er.size < 2:
        return False
    outer = float(hf_row.get('R_int', 0.0) or 0.0)
    inner = float(hf_row.get('R_core', 0.0) or 0.0)
    if not (outer > 0.0):
        return False
    # Mirror aragog's _validate_eos_radius_range atol exactly: a span-relative
    # tolerance with a 1 m floor, so single-ULP resume drift is absorbed while a
    # km-scale up-step is caught. Only the outer-extent up-step is the
    # super-liquidus artifact; the inner-bound and span-shrink branches of the
    # Aragog validator are left to Aragog (they are not the monotonic-radius
    # representation artifact and must not be silently restored here).
    span_mesh = outer - inner
    atol = max(1.0, 1.0e-9 * max(span_mesh, 1.0))
    return float(er[-1]) > outer + atol


def interior_temperature_handoff(config: Config, interior_o: Interior_t) -> tuple:
    """Mantle temperature profile handed from the interior to a structure re-solve.

    With a resolved adiabat published by the boundary backend
    (`interior_o.temp_profile`, read only when that backend runs), the callable follows that adiabat on pressure:
    the top of the mantle sits at T_p and every level at its own adiabatic
    temperature wherever the re-solve moves its radius, and the core region,
    beyond the deepest mantle pressure, at T_cmb. Otherwise it interpolates the
    layer temperatures `interior_o.temp` on the mid-radii of `interior_o.radius`,
    sorted by radius (SPIDER stores surface first, Aragog CMB first), and holds
    T_cmb inside the core.

    Parameters
    ----------
    config : Config
        Model configuration.
    interior_o : Interior_t
        Interior state after the energetics step.

    Returns
    -------
    r_asc, T_asc : np.ndarray
        Radius [m], strictly ascending, and temperature [K] of the profile, the
        r-indexed form the Zalmoxis JAX path takes.
    temperature_function : callable
        Maps radius [m] and pressure [Pa] to temperature [K].
    """
    profile = None
    if config.interior_energetics.module == 'boundary':
        profile = getattr(interior_o, 'temp_profile', None)
    if profile is not None:
        radius, pressure, temp = (np.asarray(a, dtype=float).ravel() for a in profile)
        order = np.argsort(pressure)
        p_by_p = np.ascontiguousarray(pressure[order])
        t_by_p = np.ascontiguousarray(temp[order])

        def temperature_function(r, P):
            return float(np.interp(P, p_by_p, t_by_p))

        order_r = np.argsort(radius)
        return (
            np.ascontiguousarray(radius[order_r]),
            np.ascontiguousarray(temp[order_r]),
            temperature_function,
        )

    r_stag = 0.5 * (interior_o.radius[:-1] + interior_o.radius[1:])
    _r_unsorted = np.asarray(r_stag, dtype=float).ravel()
    _T_unsorted = np.asarray(interior_o.temp, dtype=float).ravel()
    _order = np.argsort(_r_unsorted)
    r_asc = np.ascontiguousarray(_r_unsorted[_order])
    T_asc = np.ascontiguousarray(_T_unsorted[_order])
    r_cmb, t_cmb = float(r_asc[0]), float(T_asc[0])

    def temperature_function(r, P):
        if r <= r_cmb:
            return t_cmb
        return float(np.interp(r, r_asc, T_asc))

    return r_asc, T_asc, temperature_function


def _restore_spider_mesh(dirs: dict) -> None:
    """Put the last accepted mesh back into the SPIDER mesh file after a refused solve.

    A solve can write the file before it is refused, and a resume reads the file. The run
    goes on with the same file, so both use the accepted mesh.

    Parameters
    ----------
    dirs : dict
        Directory paths; ``spider_mesh`` and its accepted copy ``spider_mesh_prev``, which
        a run without SPIDER does not have.
    """
    from proteus.interior_struct.zalmoxis import copy_zalmoxis_output

    accepted = dirs.get('spider_mesh_prev')
    if accepted and os.path.isfile(accepted):
        copy_zalmoxis_output(accepted, dirs['spider_mesh'])


def update_structure_from_interior(
    dirs: dict,
    config: Config,
    hf_row: dict,
    interior_o: Interior_t,
    force: bool = False,
) -> None:
    """Re-run Zalmoxis with SPIDER's current T(r) to update structure.

    Uses a hybrid trigger: fires when either the relative change in
    T_magma or the absolute change in Phi_global exceeds configured
    thresholds, subject to a minimum interval (floor) and maximum
    interval (ceiling).  When ``update_interval == 0``, no dynamic
    updates are performed (structure is computed only at init).

    Writes SPIDER's temperature profile to a file, runs Zalmoxis in
    prescribed-temperature mode, and writes an updated mesh file for the
    next SPIDER call.

    Parameters
    ----------
    dirs : dict
        Dictionary of directories.
    config : Config
        Model configuration.
    hf_row : dict
        Current runtime variables. Its ``struct_ref_*`` keys hold the state of the last
        structure update, which the triggers compare with; an update sets them to the
        current state. A T_magma reference of 0 means that there is none.
    interior_o : Interior_t
        Interior state with current T(r) on staggered nodes.
    force : bool, optional
        When True, bypass the dynamic-update interval guard and every
        change-based trigger and solve the structure on the interior
        temperature. Used at the init/evolution boundary and after a giant
        impact, so dynamic and static runs share the same, self-consistent
        structures there. Default False.
    """
    last_struct_time = hf_row['struct_ref_time']
    last_Tmagma = hf_row['struct_ref_T_magma']
    last_Phi = hf_row['struct_ref_Phi']

    if not force and config.interior_struct.zalmoxis.update_interval <= 0:
        return

    elapsed = hf_row['Time'] - last_struct_time

    # Evaluate triggers. A forced baseline counts as an unconditional
    # trigger, so every change-based test below self-skips on `not triggered`.
    triggered = force
    reason = 'forced, on the interior temperature' if force else ''

    # Mesh convergence trigger: bypasses normal floor when mesh is still
    # converging toward the true Zalmoxis solution after blending
    mesh_converging = dirs.get('mesh_shift_active', False)
    if (
        not force
        and mesh_converging
        and elapsed >= config.interior_struct.zalmoxis.mesh_convergence_interval
    ):
        triggered = True
        reason = (
            f'mesh convergence (elapsed {elapsed:.1f} yr '
            f'>= {config.interior_struct.zalmoxis.mesh_convergence_interval:.1f} yr)'
        )

    # Floor: don't update too frequently (only for non-convergence triggers)
    if not triggered and elapsed < config.interior_struct.zalmoxis.update_min_interval:
        return

    # Ceiling: guaranteed update after max interval
    if not triggered and elapsed >= config.interior_struct.zalmoxis.update_interval:
        triggered = True
        reason = f'ceiling ({elapsed:.1f} yr >= {config.interior_struct.zalmoxis.update_interval:.1f} yr)'

    # Recovery after a failed re-solve (structure_stale): re-solve once update_stale_ceiling
    # has passed since the last attempt, unless another trigger fired first.
    stale_ceiling = config.interior_struct.zalmoxis.update_stale_ceiling
    if (
        not triggered
        and stale_ceiling > 0
        and interior_o.structure_stale is True
        and elapsed >= stale_ceiling
    ):
        triggered = True
        reason = f'recovery ({elapsed:.1f} yr since the last attempt >= {stale_ceiling:.1f} yr)'

    # Phi_global absolute change (primary trigger: directly reflects rheological state)
    if not triggered:
        dPhi = abs(hf_row['Phi_global'] - last_Phi)
        if dPhi >= config.interior_struct.zalmoxis.update_dphi_abs:
            triggered = True
            reason = f'dPhi={dPhi:.3f} >= {config.interior_struct.zalmoxis.update_dphi_abs}'

    # T_magma relative change (secondary: catches cases where Phi is constant but T changes)
    if not triggered and last_Tmagma > 0:
        dT_frac = abs(hf_row['T_magma'] - last_Tmagma) / last_Tmagma
        if dT_frac >= config.interior_struct.zalmoxis.update_dtmagma_frac:
            triggered = True
            reason = (
                f'dT/T={dT_frac:.3f} >= {config.interior_struct.zalmoxis.update_dtmagma_frac}'
            )

    # Composition change: check dissolved volatile fractions.
    # When the binodal or CALLIOPE changes how much H2/H2O is dissolved,
    # the mantle density profile shifts, requiring a structure update.
    comp_changed = volume_changed = False
    if not triggered:
        M_mantle = float(hf_row.get('M_mantle', 0.0))
        if M_mantle > 0:
            for species in _COMPOSITION_SENTINEL_SPECIES:
                # The H2 of a CALLIOPE law has no volume in the structure, and in a dry one no mass
                has_volume = species != 'H2' or config.outgas.module != 'calliope'
                if config.interior_struct.zalmoxis.dry_mantle and not has_volume:
                    continue
                w_new = float(hf_row.get(f'{species}_kg_liquid', 0.0)) / M_mantle
                w_old = hf_row.get(f'struct_ref_w_{species}_liquid', 0.0)
                if w_old > 1e-6:
                    dw = abs(w_new - w_old) / w_old
                    dw_threshold = config.interior_struct.zalmoxis.update_dw_comp_abs
                    if dw >= dw_threshold:
                        triggered = True
                        comp_changed = True
                        volume_changed = has_volume
                        reason = f'd_w_{species}={dw:.3f} >= {dw_threshold}'
                        break

    if not triggered:
        return

    log.info('Updating structure from interior T(r) via Zalmoxis (trigger: %s)', reason)

    outdir = dirs['output']

    if config.interior_energetics.module == 'aragog':
        from proteus.interior_energetics.impact_structure import follow_structure

        follow_structure(dirs, config, hf_row, interior_o)

    _r_asc, _T_asc, temperature_function = interior_temperature_handoff(config, interior_o)
    _T_cmb = float(_T_asc[0])

    # Diagnostic: trace the temperature profile actually fed to the structure
    # re-solve (deep/CMB and upper-mantle range) against what the energetics
    # reports and the pre-solve radius, to see whether R_int tracks interior
    # cooling.
    log.info(
        'Re-solve T hand-off: deep/CMB T_fed=%.0f K, upper-mantle T_fed range '
        '[%.0f, %.0f] K | energetics hf_row T_cmb=%.0f K T_magma=%.0f K '
        'Phi=%.3f | pre-solve R_int=%.6e m',
        _T_cmb,
        float(np.min(_T_asc)),
        float(np.max(_T_asc)),
        float(hf_row.get('T_cmb', 0.0)),
        float(hf_row.get('T_magma', 0.0)),
        float(hf_row.get('Phi_global', 0.0)),
        float(hf_row.get('R_int', 0.0)),
    )

    # Save current mesh as baseline for blending
    prev_path = dirs.get('spider_mesh_prev')
    current_mesh = dirs.get('spider_mesh')
    if current_mesh and os.path.isfile(current_mesh):
        if not prev_path:
            prev_path = current_mesh + '.prev'
            dirs['spider_mesh_prev'] = prev_path
        # After a failed update the current mesh is the saved copy itself.
        if os.path.abspath(current_mesh) != os.path.abspath(prev_path):
            shutil.copy2(current_mesh, prev_path)

    # Atomically capture zalmoxis_output.dat -> .prev BEFORE the call.
    # zalmoxis_solver also writes .prev (zalmoxis.py:1888) but only if
    # the call advances past the pre-write checkpoint. When Zalmoxis fails
    # earlier (e.g. Picard plateau), its in-solver .prev save is skipped and
    # the on-disk .prev still reflects the call from one iter further back.
    # The fallback at line ~1768 then restores from this stale .prev,
    # producing an EOS-vs-mesh mismatch with hf_row's _saved_structure
    # (which is consistent with the most-recent successful state).
    # Capturing here unconditionally guarantees .prev == "state at start
    # of this update_structure_from_interior call" == _saved_structure.
    _output_zalmoxis_path = os.path.join(outdir, 'data', 'zalmoxis_output.dat')
    if os.path.isfile(_output_zalmoxis_path):
        try:
            shutil.copy2(_output_zalmoxis_path, _output_zalmoxis_path + '.prev')
        except OSError as _exc:
            log.warning(
                'Could not capture zalmoxis_output.dat -> .prev pre-call: %s',
                _exc,
            )

    nlev_b = get_nlevb(config)
    num_spider_nodes = nlev_b if config.interior_energetics.module == 'spider' else 0

    # Save current structure values for fallback on convergence failure or a
    # rejected (non-physical) radius increase. gravity and P_cmb are included so
    # a restore reverts the radius-derived gravity and the CMB pressure in
    # lockstep with R_int; zalmoxis_solver overwrites both from the new solve, so
    # omitting them would leave them inconsistent with the restored R_int for the
    # downstream outgassing and atmosphere calls in the same iteration.
    _saved_structure = {
        k: hf_row[k]
        for k in (
            'R_int',
            'M_int',
            'M_core',
            'M_core_solve',
            'M_dissolved_target',
            'struct_core_T_used',
            'struct_core_T_excess',
            'core_density',
            'M_mantle',
            'P_surf',
            'R_core',
            'P_center',
            'P_cmb',
            'gravity',
            'rho_avg',
        )
        if k in hf_row
    }

    # Running-minimum radius for the monotonic-radius guard: the last accepted R_int. A cooling
    # re-solve only lowers it; the heating, wet composition and mass escapes below can raise it,
    # and the running minimum then re-anchors to that larger committed value.
    R_int_prev = float(hf_row.get('R_int', 0.0) or 0.0)

    # A core table that cannot be built stops the run; the fallback below is for the solve
    core_table = _structure_core_table(config, interior_o, hf_row, t_fallback=_T_cmb)

    # Also hand the (r, T) arrays to Zalmoxis explicitly. The JAX path
    # needs them in r-indexed form because the default P-indexed
    # tabulation in jax_eos/wrapper.py collapses for this closure
    # (T_asc varies with r and ignores P).
    # zalmoxis_solver dispatches between the two: it feeds the arrays to
    # the JAX path when the configured EOS layout supports it (unified
    # or 2-phase PALEOS mantle plus unified core, with any wet profile
    # inside the Zalmoxis JAX wet envelope) and otherwise passes the
    # callable to the numpy path, so the evolved T(r) reaches the
    # density solve on either path. The arrays are already sorted strictly ascending in r
    # above, as jnp.interp requires monotonically increasing xp; a
    # descending [surface, ..., CMB] array would produce ``Final M=0``
    # failures in JAX.
    try:
        import time as _zalmoxis_time

        _zalmoxis_wall_t0 = _zalmoxis_time.monotonic()
        _cmb_radius, spider_mesh_file, core_table = _solve_on_core_table(
            config,
            outdir,
            hf_row,
            core_table,
            num_spider_nodes=num_spider_nodes,
            temperature_function=temperature_function,
            temperature_arrays=(_r_asc, _T_asc),
            seed_boundary_temperatures=False,
        )
        _zalmoxis_wall = _zalmoxis_time.monotonic() - _zalmoxis_wall_t0
        # Mass-anchor check: enforce |M_int / M_int_target - 1| <
        # _ZALMOXIS_MASS_ANCHOR_TOL after every successful Zalmoxis call.
        # Raise RuntimeError on violation so the except-block
        # fall-back path runs (restore _saved_structure, set
        # interior_o.structure_stale=True, increment interior_o.zalmoxis_fail_count). This
        # treats a too-loose-converged Zalmoxis result the same as a
        # non-converged one.
        _M_target = float(hf_row.get('M_int_target', 0.0) or 0.0)
        _M_int = float(hf_row.get('M_int', 0.0) or 0.0)
        if _M_target > 0.0:
            _mass_rel_err = abs(_M_int / _M_target - 1.0)
            if not _mass_rel_err <= _ZALMOXIS_MASS_ANCHOR_TOL:
                raise RuntimeError(
                    'Zalmoxis mass-anchor violation: '
                    '|M_int / M_int_target - 1| = %.3e > tol=%.3e '
                    '(M_int=%.4e kg, M_target=%.4e kg). '
                    'Treating as non-converged.'
                    % (
                        _mass_rel_err,
                        _ZALMOXIS_MASS_ANCHOR_TOL,
                        _M_int,
                        _M_target,
                    )
                )

        # An R_int or M_int that is not finite and positive is a failed solve; the guard below
        # sees only finite, positive values.
        _require_finite_structure(hf_row, 'Zalmoxis re-solve')
        _R_int_new = float(hf_row['R_int'])

        # Monotonic-radius guard (super-liquidus adiabat IC only): a cooling R_int up-step is a
        # cross-table artifact and is rejected, unless the mantle heats, a wet composition trigger
        # fired, or the retained structure fails the mass anchor against a larger target.
        _scalar_radius_up_step = R_int_prev > 0.0 and _R_int_new > R_int_prev * (
            1.0 + _MONOTONIC_RINT_REL_TOL
        )
        # A re-solve can also leave R_int in place and write a mesh beyond it, which Aragog
        # refuses. A forced solve follows no cooling step: such a mesh is a failed solve, and it
        # has no earlier radius to compare with.
        _superliq = _use_superliquidus_adiabat_ic(config)
        _grid_extent_up_step = (_superliq or force) and _eos_grid_extent_up_step(
            _output_zalmoxis_path, hf_row
        )
        if force and _grid_extent_up_step:
            raise RuntimeError('Zalmoxis wrote a mesh that ends above R_int')
        _superliq = _superliq and not force
        _is_up_step = _scalar_radius_up_step or _grid_extent_up_step
        # Runtime cooling discriminator. An up-step is a representation artifact
        # only while the interior is cooling. If active heating is re-inflating
        # the mantle (T_magma rising, or Phi rising as melt returns) the up-step
        # is physical and must be accepted, not clamped. A positive prior T_magma
        # reference is required: without one (0) the up-step is rejected by the
        # conservative default.
        _Tmagma_now = float(hf_row.get('T_magma', 0.0) or 0.0)
        _Phi_now = float(hf_row.get('Phi_global', 0.0) or 0.0)
        _interior_reinflating = last_Tmagma > 0 and (
            _Tmagma_now > last_Tmagma * (1.0 + _REINFLATE_TMAGMA_REL_TOL)
            or _Phi_now > last_Phi + _REINFLATE_PHI_ABS_TOL
        )
        # Composition escape: more dissolved gas with a volume makes a wet mantle larger while it
        # cools. A reject would take the new content as reference, so this trigger would not fire
        # again. A solve that a thermal trigger started has no escape.
        _composition_driven = volume_changed and not config.interior_struct.zalmoxis.dry_mantle
        # Mass escape: the retained structure fails the mass anchor (its operator) against a larger
        # new target. Scalar up-step only; this escape never keeps a mesh beyond R_int.
        _M_retained = float(_saved_structure.get('M_int', 0.0) or 0.0)
        _target_outgrown = (
            _scalar_radius_up_step
            and not _grid_extent_up_step
            and 0.0 < _M_retained < _M_target
            and abs(_M_retained / _M_target - 1.0) > _ZALMOXIS_MASS_ANCHOR_TOL
        )
        _accept_up_step = _interior_reinflating or _composition_driven or _target_outgrown
        if _superliq and _is_up_step and _accept_up_step:
            if _interior_reinflating:
                log.info(
                    'Accepted R_int increase under active interior heating on the '
                    'super-liquidus adiabat IC: re-solve R_int=%.6e m rose above the '
                    'running minimum %.6e m while the mantle is heating (T_magma '
                    '%.1f -> %.1f K, Phi %.4f -> %.4f). The observed thermal rise '
                    'marks genuine re-inflation, not a cross-table artifact, so the '
                    'new structure is kept.',
                    _R_int_new,
                    R_int_prev,
                    last_Tmagma,
                    _Tmagma_now,
                    last_Phi,
                    _Phi_now,
                )
            elif _composition_driven:
                log.info(
                    'Accepted R_int increase from a composition-driven wet '
                    're-solve on the super-liquidus adiabat IC: re-solve '
                    'R_int=%.6e m rose above the running minimum %.6e m after '
                    'the dissolved-composition trigger fired with '
                    'dry_mantle=false. The volatile-blended mantle EOS makes '
                    'this a physical density response, not a cross-table '
                    'artifact, so the new structure is kept.',
                    _R_int_new,
                    R_int_prev,
                )
            if _target_outgrown:
                log.info(
                    'Accepted R_int increase on the super-liquidus adiabat IC because the retained '
                    'structure fails the mass anchor against the new solve target: re-solve '
                    'R_int=%.6e m rose above the running minimum %.6e m; retained M_int=%.6e kg, '
                    'solve target M_target=%.6e kg (ratio %.6f, relative miss %.3e > anchor %.1e), '
                    'so the new structure is kept.',
                    _R_int_new,
                    R_int_prev,
                    _M_retained,
                    _M_target,
                    _M_target / _M_retained,
                    1.0 - _M_retained / _M_target,
                    _ZALMOXIS_MASS_ANCHOR_TOL,
                )
                if not (_interior_reinflating or _composition_driven):
                    _warn_mass_escape_radius_step(hf_row, R_int_prev, _M_retained, _M_target)
        if _superliq and _is_up_step and not _accept_up_step:
            if _scalar_radius_up_step:
                log.info(
                    'Rejected representation-artifact radius increase under the '
                    'super-liquidus adiabat IC: re-solve R_int=%.6e m > running '
                    'minimum %.6e m (rel +%.3e). Retaining the previous structure; '
                    'this is a clean no-op, not a solver failure.',
                    _R_int_new,
                    R_int_prev,
                    _R_int_new / R_int_prev - 1.0,
                )
            else:
                log.info(
                    'Rejected EOS-grid-extent up-step under the super-liquidus '
                    'adiabat IC: the regenerated zalmoxis_output.dat outer grid '
                    'radius exceeds the retained R_int=%.6e m beyond the Aragog '
                    'mesh-bounds tolerance while the scalar R_int stayed at the '
                    'running minimum. Retaining the previous structure; this is a '
                    'clean no-op, not a solver failure.',
                    _R_int_new,
                )
            # Restore hf_row structure keys exactly like the mass-anchor
            # rollback, but leave interior_o.structure_stale untouched and do not
            # increment zalmoxis_fail_count. A rejected up-step is not a convergence
            # failure, so it must not raise the stale flag; and it commits no new
            # structure, so it must not clear the flag either. The reject restores
            # the very structure the flag described on entry, so leaving the flag
            # paired with it stays consistent: a fresh entry structure stays
            # not-stale, and a stale fall-back structure that was never re-solved
            # stays stale.
            hf_row.update(_saved_structure)
            # Restore zalmoxis_output.dat from its pre-call .prev snapshot so the
            # next solver reads the retained previous geometry, not the rejected
            # up-step geometry the solver just wrote.
            try:
                _output_prev = _output_zalmoxis_path + '.prev'
                if os.path.isfile(_output_prev):
                    shutil.copy2(_output_prev, _output_zalmoxis_path)
                    log.info(
                        'Monotonic-radius no-op: restored %s from %s',
                        _output_zalmoxis_path,
                        _output_prev,
                    )
                else:
                    log.warning(
                        'Monotonic-radius no-op: no %s snapshot to restore, so '
                        'the retained hf_row R_int and the on-disk '
                        'zalmoxis_output.dat outer radius can disagree until the '
                        'next successful re-solve rewrites the file.',
                        _output_prev,
                    )
            except Exception as _exc:
                log.warning(
                    'Could not restore zalmoxis_output.dat from .prev on the '
                    'monotonic-radius no-op: %s',
                    _exc,
                )
            # The super-liquidus guard excludes SPIDER, so there is no mesh to restore.
            dirs['mesh_shift_active'] = False
            dirs['mesh_convergence_steps'] = 0
            del _r_asc, _T_asc, temperature_function
            gc.collect()
            # The structure is unchanged: advance the trigger clock and sentinels, so a
            # recurring cross-table up-step does not re-fire a re-solve every step.
            # Advance the dissolved-volatile composition sentinels exactly as the
            # success path does. This reject path returns before the success-path
            # refresh, so without it the baseline struct_ref_w_{species}_liquid stays
            # frozen at the pre-reject fractions while outgassing keeps moving the
            # live fractions; the growing delta re-fires the composition trigger
            # every step, each firing an inert molten up-step re-solve that is
            # rejected again, and the coupled clock never commits. Refreshing the
            # baseline here de-duplicates the rejected no-op so Time advances
            # through the molten phase; once crystallization begins the radius
            # contracts, the down-step re-solve is accepted, and EOS regeneration
            # resumes on the success path.
            _commit_structure_refs(hf_row)
            _warn_committed_mass_miss(hf_row)
            return

        if interior_o.zalmoxis_fail_count > 0:
            # Quantify how often the relaxed budget actually saved a run: log
            # the streak length before zeroing so post-hoc analysis can grep
            # "consecutive-failure streak reset" from proteus_00.log.
            log.info(
                'Zalmoxis consecutive-failure streak reset on success '
                '(streak length = %d / %d, trigger: %s)',
                interior_o.zalmoxis_fail_count,
                _ZALMOXIS_MAX_CONSECUTIVE_FAILS,
                reason,
            )
        interior_o.zalmoxis_fail_count = 0  # Reset on success
        hf_row['struct_converged'] = 1.0
        # Clear the stale-structure flag so downstream consumers
        # (Aragog setup_or_update_solver) can rely on it. The flag is
        # set to True on fall-back and cleared here on success, so
        # Aragog can tell whether it is running on a fresh or stale mesh.
        # It lives on interior_o (not hf_row) to stay out of the floats-only
        # helpfile schema, and is persisted so a resume recovers it.
        interior_o.structure_stale = False
        interior_o.structure_core_table = core_table
        interior_o.write_structure_stale(dirs['output'])
        check_structure(dirs, hf_row, config)
        # Per-re-solve wall-time trace logged at INFO so the
        # convergence cadence cost can be read from proteus_00.log.
        log.info(
            'Zalmoxis re-solve wall: %.2f s (trigger: %s)',
            _zalmoxis_wall,
            reason,
        )
        _clear_jax_caches_after_resolve(config)
    except RuntimeError as e:
        if _start_sets_status(e):  # no other structure helps
            raise
        interior_o.zalmoxis_fail_count += 1
        # -2 when the baseline solve of this row failed too
        hf_row['struct_converged'] = min(hf_row['struct_converged'], 0.0) - 1.0
        log.warning(
            'Zalmoxis convergence failure #%d/%d during time evolution. '
            'Falling back to previous structure. Error: %s',
            interior_o.zalmoxis_fail_count,
            _ZALMOXIS_MAX_CONSECUTIVE_FAILS,
            str(e)[:200],
        )
        # Restore previous structure values
        hf_row.update(_saved_structure)
        interior_o.structure_stale = True
        interior_o.write_structure_stale(dirs['output'])
        _cmb_radius = float(hf_row.get('R_core', 0.0))
        # Also restore zalmoxis_output.dat from
        # its .prev backup when the wrapper-level mass-anchor check (or
        # any other post-zalmoxis_solver wrapper RuntimeError) raises.
        # zalmoxis_solver creates the .prev backup atomically, but if
        # the raise happens AFTER zalmoxis_solver returns successfully
        # (e.g. the mass-anchor check), the new file is on disk and
        # Aragog will crash on the next iter with EOS-vs-mesh
        # inconsistency unless we roll back here.
        try:
            _output_zalmoxis = os.path.join(outdir, 'data', 'zalmoxis_output.dat')
            _output_prev = _output_zalmoxis + '.prev'
            if os.path.isfile(_output_prev):
                shutil.copy2(_output_prev, _output_zalmoxis)
                log.info(
                    'Fall-back: restored %s from %s',
                    _output_zalmoxis,
                    _output_prev,
                )
        except Exception as _exc:
            log.warning(
                'Could not restore zalmoxis_output.dat from .prev on fall-back: %s',
                _exc,
            )
        _restore_spider_mesh(dirs)
        spider_mesh_file = None  # no new mesh to blend or to remap the entropy to
        # Last, so the row and the files hold the accepted structure when the run ends here.
        if interior_o.zalmoxis_fail_count >= _ZALMOXIS_MAX_CONSECUTIVE_FAILS:
            log.error(
                'Zalmoxis failed %d consecutive times. Aborting.',
                interior_o.zalmoxis_fail_count,
            )
            raise

    if spider_mesh_file:
        dirs['spider_mesh'] = spider_mesh_file

        # Blend mesh to limit per-update radius shift. Per-step blending
        # protects Aragog's entropy remap during evolution; the one-time init
        # baseline instead lands directly on the full callable mesh (max_shift
        # disabled) so the on-disk mesh equals the reported R_int and no
        # convergence state is left dangling. A static run never re-solves to
        # reconcile a clamped intermediate, so the baseline must be unclamped.
        from proteus.interior_energetics.spider import blend_mesh_files

        _blend_max_shift = (
            float('inf') if force else config.interior_struct.zalmoxis.mesh_max_shift
        )
        actual_shift = blend_mesh_files(
            prev_path or '',
            spider_mesh_file,
            max_shift=_blend_max_shift,
        )
        still_converging = (
            not force and actual_shift > config.interior_struct.zalmoxis.mesh_max_shift
        )

        # The unclamped baseline can jump far from the previous mesh; surface
        # that so a large swap is visible in the log. With no .prev mesh on
        # disk, blend_mesh_files returns 0.0 and this cannot fire.
        if force and actual_shift > config.interior_struct.zalmoxis.mesh_max_shift:
            log.warning(
                'One-time baseline mesh swap shift %.1f%% exceeds mesh_max_shift '
                '%.1f%% and lands on the interior solver unclamped in a single step',
                actual_shift * 100,
                config.interior_struct.zalmoxis.mesh_max_shift * 100,
            )

        # Track convergence steps; give up after 20 consecutive blends
        # to avoid infinite rapid-update loops when Zalmoxis and SPIDER
        # persistently disagree (e.g. extreme mass / low CMF)
        max_convergence_steps = 20
        n_conv = dirs.get('mesh_convergence_steps', 0)
        if still_converging:
            n_conv += 1
            if n_conv > max_convergence_steps:
                log.warning(
                    'Mesh convergence did not complete after %d steps '
                    '(shift still %.1f%%), reverting to normal triggers',
                    max_convergence_steps,
                    actual_shift * 100,
                )
                still_converging = False
                n_conv = 0
            else:
                log.info(
                    'Mesh convergence step %d/%d: shift %.1f%% clamped to %.1f%%',
                    n_conv,
                    max_convergence_steps,
                    actual_shift * 100,
                    config.interior_struct.zalmoxis.mesh_max_shift * 100,
                )
        else:
            n_conv = 0

        dirs['mesh_shift_active'] = still_converging
        dirs['mesh_convergence_steps'] = n_conv

        # Update .prev for next iteration
        if not prev_path:
            prev_path = spider_mesh_file + '.prev'
            dirs['spider_mesh_prev'] = prev_path
        shutil.copy2(spider_mesh_file, prev_path)

        # Remap entropy in the latest SPIDER JSON to match the new mesh.
        # Without this, the old dS/dxi applied on the new xi grid produces
        # incorrect absolute entropy, causing CVode failures at high mass.
        if config.interior_energetics.module == 'spider':
            from proteus.interior_energetics.spider import (
                get_all_output_times,
                remap_entropy_for_new_mesh,
            )

            try:
                sim_times = get_all_output_times(dirs['output'])
            except Exception as exc:
                log.warning(
                    'Could not retrieve SPIDER output times from %s; '
                    'skipping entropy remap: %s',
                    dirs['output'],
                    exc,
                )
                sim_times = []
            if len(sim_times) > 0:
                latest_json = os.path.join(dirs['output'], 'data', '%.0f.json' % sim_times[-1])
                # When global_miscibility is enabled, SPIDER's domain
                # extends to R_solvus, not R_int. Use the appropriate
                # radius for entropy remapping.
                remap_radius = solvus_radius(
                    config,
                    hf_row.get('R_solvus'),
                    hf_row['R_int'],
                    R_inner=hf_row.get('R_core') or 0.0,
                )
                if remap_radius is None:
                    remap_radius = hf_row['R_int']
                remap_entropy_for_new_mesh(
                    json_path=latest_json,
                    new_mesh_file=spider_mesh_file,
                    radius_phys=remap_radius,
                )
    else:
        # No new mesh: reset convergence state
        dirs['mesh_shift_active'] = False
        dirs['mesh_convergence_steps'] = 0

    # Clean up temporary arrays
    del _r_asc, _T_asc, temperature_function
    gc.collect()

    # Regenerate P-S EOS tables when volatile shifts exceed 5%.
    # SPIDER and Aragog reload tables on subsequent solver steps.
    if comp_changed and config.interior_energetics.module in ('spider', 'aragog'):
        from proteus.interior_struct.zalmoxis import generate_spider_tables

        spider_tables = generate_spider_tables(config, outdir)
        if spider_tables is not None:
            dirs['spider_eos_dir'] = spider_tables['eos_dir']
            dirs['spider_solidus_ps'] = spider_tables['solidus_path']
            dirs['spider_liquidus_ps'] = spider_tables['liquidus_path']
            log.info('Regenerated SPIDER EOS tables (composition change)')
            if config.interior_energetics.module == 'aragog':
                log.info(
                    'Aragog reloads the regenerated tables on its next solve; '
                    'the entropy carried over from the previous step is not '
                    'bounds-checked against their new range.'
                )

    _commit_structure_refs(hf_row)

    log.info(
        'Structure updated: R_int=%.3e m, gravity=%.3f m/s^2',
        hf_row['R_int'],
        hf_row['gravity'],
    )
    _warn_committed_mass_miss(hf_row)


def _warn_mass_escape_radius_step(
    hf_row: dict, r_prev: float, m_retained: float, m_target: float
) -> None:
    """Warn when a step kept by the mass escape alone has a large radius step for its mass rise.

    The bound is ``_MASS_ESCAPE_RADIUS_SLOPE * dM/M + _MASS_ESCAPE_RADIUS_OFFSET``, with dM/M the
    rise of the mass the solve reached over the retained mass. The step is kept either way. The
    bound lies above every measured mass-driven step plus the largest measured artefact, so the
    warning marks a radius step larger than any measured one; an artefact of measured size passes
    without a warning. The caller passes only a finite, positive radius and reached mass.

    Parameters
    ----------
    hf_row : dict
        Current helpfile row after the solve, read for ``R_int`` [m] and ``M_int`` [kg].
    r_prev : float
        Running minimum of R_int before the solve [m].
    m_retained : float
        M_int of the retained structure [kg].
    m_target : float
        Mass target of the solve [kg].
    """
    d_r = float(hf_row['R_int']) / r_prev - 1.0
    m_reached = float(hf_row['M_int'])
    d_m = m_reached / m_retained - 1.0
    bound = _MASS_ESCAPE_RADIUS_SLOPE * d_m + _MASS_ESCAPE_RADIUS_OFFSET
    if not d_r <= bound:
        log.warning(
            'Mass escape keeps a radius step above its radius bound on the super-liquidus '
            'adiabat IC: dR/R=%.6e > bound %.6e = %.1f dM/M + %.1e at the reached dM/M=%.6e '
            '(target rise %.6e; retained M_int=%.6e kg, reached M_int=%.6e kg, M_target=%.6e kg). '
            'The kept structure can carry a representation artefact.',
            d_r,
            bound,
            _MASS_ESCAPE_RADIUS_SLOPE,
            _MASS_ESCAPE_RADIUS_OFFSET,
            d_m,
            m_target / m_retained - 1.0,
            m_retained,
            m_reached,
            m_target,
        )


def _warn_committed_mass_miss(hf_row: dict) -> None:
    """Warn when the committed structure misses its live mass target by more than the anchor.

    A solve writes its target only when it succeeds. Three fall-backs restore M_int but keep the new
    target, so the committed structure can miss it: a rejected radius up-step, a solve refused by
    the mass anchor, and a solve refused because R_int or M_int is not finite and positive. With
    both keys set, a NaN or infinite value also warns.

    Parameters
    ----------
    hf_row : dict
        Current helpfile row, read for ``M_int`` and ``M_int_target`` [kg].
    """
    m_target = float(hf_row.get('M_int_target', 0.0) or 0.0)
    m_int = float(hf_row.get('M_int', 0.0) or 0.0)
    if m_target == 0.0 or m_int == 0.0:
        return
    miss = abs(m_int / m_target - 1.0)
    if not miss <= _ZALMOXIS_MASS_ANCHOR_TOL:
        log.warning(
            'Committed structure misses its mass target: M_int=%.6e kg, '
            'M_int_target=%.6e kg, relative miss %.3e, anchor %.1e.',
            m_int,
            m_target,
            miss,
            _ZALMOXIS_MASS_ANCHOR_TOL,
        )


def get_all_output_times(output_dir: str, model: str):
    if model == 'spider':
        from proteus.interior_energetics.spider import get_all_output_times as _get_output_times
    elif model == 'aragog':
        from proteus.interior_energetics.aragog import get_all_output_times as _get_output_times
    else:
        return []

    return _get_output_times(output_dir)


def read_interior_data(output_dir: str, model: str, times: list):
    if len(times) == 0:
        return []

    if model == 'spider':
        from proteus.interior_energetics.spider import read_jsons

        return read_jsons(output_dir, times)

    elif model == 'aragog':
        from proteus.interior_energetics.aragog import read_ncdfs

        return read_ncdfs(output_dir, times)

    else:
        return []
