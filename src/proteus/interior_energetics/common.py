# Code shared by all interior modules
from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import numpy as np

from proteus.interior_struct.table_options import AS_IN_FILE, MELT_HEAT, table_value
from proteus.utils.data import find_lookup_table_dir
from proteus.utils.helper import MissingDataError, generates_paleos_tables

if TYPE_CHECKING:
    from aragog.eos.entropy import EntropyEOS

    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)


def melt_fraction_linear(tmp: float, tmp_sol: float, tmp_liq: float) -> float:
    """
    Mantle melt fraction under a linear-in-temperature melting parameterisation.

    Parameters
    ----------
        tmp : float
            Mantle temperature [K].
        tmp_sol : float
            Solidus temperature [K].
        tmp_liq : float
            Liquidus temperature [K].

    Returns
    ----------
        phi : float
            Melt fraction, clipped to [0, 1].
    """
    if tmp_liq <= tmp_sol:
        # Degenerate melting curve: the mantle is either wholly solid or wholly
        # molten, with no mushy zone to interpolate across.
        return 1.0 if tmp >= tmp_liq else 0.0
    return float(np.clip((tmp - tmp_sol) / (tmp_liq - tmp_sol), 0.0, 1.0))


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


def solidification_radius(
    tmp: float, tmp_sol: float, tmp_liq: float, r_int: float, r_core: float
) -> float:
    """
    Radius of the crystallisation front within the mantle.

    The melt fraction is read as a volume fraction of the mantle shell, so the
    front sits at the core-mantle boundary for a wholly molten mantle and at the
    surface for a wholly solid one.

    Parameters
    ----------
        tmp : float
            Mantle temperature [K].
        tmp_sol : float
            Solidus temperature [K].
        tmp_liq : float
            Liquidus temperature [K].
        r_int : float
            Radius of the top of the mantle [m].
        r_core : float
            Radius of the core-mantle boundary [m].

    Returns
    ----------
        r_sol : float
            Solidification radius [m].
    """
    phi = melt_fraction_linear(tmp, tmp_sol, tmp_liq)

    if phi >= 1.0:
        return r_core
    if phi <= 0.0:
        return r_int
    return float((r_int**3 - phi * (r_int**3 - r_core**3)) ** (1.0 / 3.0))


def d_solidification_radius_dT(
    tmp: float, tmp_sol: float, tmp_liq: float, r_int: float, r_core: float
) -> float:
    """
    Derivative of the solidification radius with respect to mantle temperature.

    Obtained by the chain rule from `solidification_radius`, using
    dphi/dT = 1 / (tmp_liq - tmp_sol) within the mushy zone.

    Parameters
    ----------
        tmp : float
            Mantle temperature [K].
        tmp_sol : float
            Solidus temperature [K].
        tmp_liq : float
            Liquidus temperature [K].
        r_int : float
            Radius of the top of the mantle [m].
        r_core : float
            Radius of the core-mantle boundary [m].

    Returns
    ----------
        drdt : float
            Derivative dr_sol/dT [m K-1]. Negative: the front retreats inward
            as the mantle warms.
    """
    if tmp_liq <= tmp_sol:
        return 0.0

    r_sol = solidification_radius(tmp, tmp_sol, tmp_liq, r_int, r_core)
    volume_diff = r_int**3 - r_core**3
    tmp_range = tmp_liq - tmp_sol

    return float(-volume_diff / (3.0 * tmp_range * r_sol**2))


def _verify_initial_entropy(
    eos: EntropyEOS,
    P: float,
    S_target: float,
    tsurf: float,
    source: str,
) -> None:
    """Verify the entropy IC by a single-table temperature round trip.

    The entropy IC comes from ``EntropyEOS.invert_temperature(P, tsurf)``,
    which finds ``S`` such that ``temperature_scalar(P, S) == tsurf`` by Brent
    root-finding. This helper closes the loop on the same table: it maps
    ``S_target`` back to temperature with the vectorised ``EntropyEOS.temperature``
    surface and checks that the recovered temperature matches ``tsurf``.

    The check uses one table only, so it is invariant to the entropy reference
    constant and to the choice of EOS tabulation. It exercises two independent
    lever-rule temperature implementations (``temperature`` vectorised vs
    ``temperature_scalar`` inside the inversion), so a divergence between them,
    a Brent solve that landed off the root, or a non-finite table lookup all
    raise here instead of seeding the interior with a bad entropy.

    Tolerances on the recovered-temperature residual ``|T_recovered - tsurf|``:
        - FAIL threshold : ``max(5.0 K, 2e-3 * tsurf)``
        - WARN threshold : ``max(1.0 K, 5e-4 * tsurf)``
    The residual is bounded by the Brent ``xtol`` (0.1 in ``S``) times the local
    ``dT/dS``, under 0.2 K on the L 98-59 d table (measured 0.01 to 0.04 K over
    2500 to 3700 K), so these thresholds clear the healthy floor by more than an
    order of magnitude while a mis-inverted IC (tens of K off) still FAILs.

    Parameters
    ----------
    eos : EntropyEOS
        The entropy EOS used for the inversion (the same table the interior uses).
    P : float
        Pressure at which ``S_target`` was inverted [Pa].
    S_target : float
        Entropy returned by the inversion path [J/kg/K].
    tsurf : float
        Temperature that was inverted to obtain ``S_target`` [K].
    source : str
        Name of the calling path (for log context).

    Raises
    ------
    RuntimeError
        If the recovered temperature is non-finite or the residual exceeds the
        FAIL threshold.
    """
    if tsurf <= 0.0:
        log.warning('Entropy IC round-trip check skipped: non-positive tsurf=%.3g K', tsurf)
        return

    P_clamped = max(eos.P_min, min(float(P), eos.P_max))
    # Non-tautology contract: this must use the vectorised ``temperature``
    # surface, which is a separate implementation from the ``temperature_scalar``
    # that ``invert_temperature`` uses internally. If a future refactor makes the
    # forward and inverse maps share intermediate state, the round trip degrades
    # to a trivial identity and stops discriminating.
    T_recovered = float(np.ravel(np.asarray(eos.temperature(P_clamped, S_target)))[0])

    if not np.isfinite(T_recovered):
        raise RuntimeError(
            f'Entropy IC round-trip check FAIL ({source}): the temperature table '
            f'returned a non-finite value for S={S_target:.1f} J/kg/K at '
            f'P={P_clamped:.2e} Pa. The EOS lookup is broken; investigate before running.'
        )

    residual = abs(T_recovered - tsurf)
    warn_k = max(1.0, 5e-4 * tsurf)
    fail_k = max(5.0, 2e-3 * tsurf)
    if residual <= warn_k:
        verdict = 'PASS'
    elif residual <= fail_k:
        verdict = 'WARN'
    else:
        verdict = 'FAIL'

    log.debug(
        'Entropy IC round-trip check (%s): tsurf=%.1f K -> S=%.1f J/kg/K -> '
        'T_recovered=%.3f K, residual=%.4f K, verdict=%s',
        source,
        tsurf,
        S_target,
        T_recovered,
        residual,
        verdict,
    )

    if verdict == 'WARN':
        log.warning(
            'Entropy IC round-trip check WARN (%s): residual=%.4f K exceeds the '
            'WARN threshold (%.2f K) but stays under the FAIL threshold (%.2f K). '
            'The inversion is loose; check the EOS table if this persists.',
            source,
            residual,
            warn_k,
            fail_k,
        )

    if verdict == 'FAIL':
        raise RuntimeError(
            f'Entropy IC round-trip check FAIL ({source}): recovered '
            f'T={T_recovered:.1f} K from S={S_target:.1f} J/kg/K disagrees with '
            f'tsurf={tsurf:.1f} K by {residual:.2f} K (> {fail_k:.2f} K). The '
            f'entropy inversion did not land on the temperature table; investigate '
            f'before running.'
        )


_EOS_CACHE: dict = {}
_EOS_CACHE_MAX = 4

# The 10 phase-property files Aragog's EntropyEOS and SPIDER's lookup
# loader both expect, in SPIDER's canonical P-S header format.
_SPIDER_EOS_PHASE_FILES = (
    'temperature_melt.dat',
    'temperature_solid.dat',
    'density_melt.dat',
    'density_solid.dat',
    'heat_capacity_melt.dat',
    'heat_capacity_solid.dat',
    'adiabat_temp_grad_melt.dat',
    'adiabat_temp_grad_solid.dat',
    'thermal_exp_melt.dat',
    'thermal_exp_solid.dat',
)

# P-S melting curves. Aragog's `_load_spider_phase_boundary` hardcodes
# these filenames. SPIDER's bundled lookup_data ships them under the
# `{solidus,liquidus}_A11_H13.dat` names; we rename on copy so a
# single canonical layout satisfies both solvers.
_SPIDER_EOS_MELTING_CURVES = ('solidus_P-S.dat', 'liquidus_P-S.dat')
EOS_MASK_FILES = ('valid_mask_solid.dat', 'valid_mask_melt.dat')
_ANCHOR_CAP_WARNED: set = set()
_TABLE_SUPERLIQ_N_POINTS = 200
_TABLE_SUPERLIQ_N_BISECT = 60


class MissingMeltingCurveError(MissingDataError):
    """The melting curves the run must read are not configured or not on disk.

    Raised when ``interior_struct.melting_dir`` names curves whose files are
    missing, or is unset while no PALEOS table set provides the curves.
    """


def _mantle_note(config) -> str:
    """Name the Zalmoxis mantle EOS in an error, only when Zalmoxis is the structure."""
    struct = config.interior_struct
    if getattr(struct, 'module', None) != 'zalmoxis':
        return ''
    return f' (mantle EOS {getattr(getattr(struct, "zalmoxis", None), "mantle_eos", None)!r})'


class InitialConditionError(RuntimeError):
    """The requested initial condition does not exist for this planet and EOS.

    Raised by the liquidus_super solves when no fully molten initial state is
    reachable, the melting curve is undefined where it must be checked, or
    the PALEOS P-T anchor integration fails numerically (the cause is
    chained). Retrying the interior step cannot change the outcome, so
    interior wrappers must not treat it as a transient solver failure.
    """


def unreachable_superheat(
    wanted: float, possible: float, P_cmb: float, T_surf: float, table: str | None
) -> InitialConditionError:
    """The error of a ``liquidus_super`` start that must not take a lower superheat.

    Parameters
    ----------
    wanted, possible : float
        ``planet.delta_T_super`` and the largest superheat below the limit [K].
    P_cmb : float
        Pressure at the core-mantle boundary [Pa].
    T_surf : float
        Surface temperature of the start with the largest superheat [K].
    table : str or None
        File or folder of the melt table; None for the search window.
    """
    end = f'melt table {table}' if table else 'search window'
    return InitialConditionError(
        f'liquidus_super: a superheat of {wanted:.0f} K is not possible at P_cmb='
        f'{P_cmb / 1e9:.0f} GPa, the largest one is {possible:.0f} K: the {end} holds no start '
        f'above a surface temperature of {T_surf:.0f} K. A start on a calculated melt '
        '(interior_struct.zalmoxis.melt_heat) takes no lower superheat; lower planet.delta_T_super.'
    )


# Numerical failures of the PALEOS P-T anchor integration, raised as a chained
# InitialConditionError. The pass-through types below, and every other type
# (TypeError, AttributeError, OSError, MemoryError), propagate unchanged.
ANCHOR_NUMERICAL_ERRORS = (
    ValueError,
    KeyError,
    IndexError,
    ArithmeticError,
    RuntimeError,
)
# Programming and decoding errors that subclass a numerical type above.
ANCHOR_PASSTHROUGH_ERRORS = (NotImplementedError, RecursionError, UnicodeError)


def _margin_kink_pressures(eos: EntropyEOS) -> np.ndarray:
    """Pressures [Pa] where the table superheat margin can change slope.

    ``T(P, S)`` is bilinear in the melt table and ``S_liq(P)`` is linear
    between liquidus-file nodes, so the margin ``T(P, S) - T(P, S_liq(P))``
    has kinks only at the melt-table pressure nodes, the liquidus-file nodes,
    and the pressures where ``S_liq(P)`` crosses a melt-table entropy node.
    The margin is exact at these kinks; between two of them the bilinear
    cross term makes it a parabola that can sag below both ends, by up to
    about 1 K on the PALEOS tables.

    Parameters
    ----------
    eos : EntropyEOS
        Table interpolator; ``_tables`` and the liquidus ``S`` array are
        optional.

    Returns
    -------
    np.ndarray
        Unsorted kink pressures [Pa].
    """
    P_liq = np.asarray(eos._liquidus['P'], dtype=float)
    nodes = [P_liq]
    melt_T = getattr(eos, '_tables', {}).get('temperature_melt')
    if melt_T is not None:
        nodes.append(np.asarray(melt_T['P'], dtype=float))
        if 'S' in eos._liquidus:
            S_liq = np.asarray(eos._liquidus['S'], dtype=float)
            S_node = np.asarray(melt_T['S'], dtype=float)
            dS = S_node[None, :] - S_liq[:-1, None]
            k, j = np.nonzero(dS * (S_node[None, :] - S_liq[1:, None]) < 0)
            frac = dS[k, j] / (S_liq[k + 1] - S_liq[k])
            nodes.append(P_liq[k] + frac * (P_liq[k + 1] - P_liq[k]))
    return np.concatenate(nodes)


def _kelvin_or_unknown(value: float) -> str:
    """Format a temperature difference as ``'<n> K'``, or ``'unknown'`` if NaN."""
    return f'{value:.0f} K' if np.isfinite(value) else 'unknown'


def _deepest_node_clause(res: dict) -> str:
    """Log clause with the deepest-node superheat, empty unless ini_dsdr < 0."""
    if not res.get('ini_dsdr_applies', False):
        return ''
    return (
        f' ({_kelvin_or_unknown(res["cmb_node_superheat"])} at the deepest node with ini_dsdr)'
    )


def _melt_entropy_range(eos: EntropyEOS) -> tuple[float, float]:
    """Entropy range [J/kg/K] of the melt temperature table.

    Parameters
    ----------
    eos : EntropyEOS
        Table interpolator; without a melt table the overall
        ``S_min``/``S_max`` are returned.

    Returns
    -------
    tuple of float
        Lowest and highest melt-table entropy.
    """
    melt_T = getattr(eos, '_tables', {}).get('temperature_melt')
    if melt_T is None or 'S' not in melt_T:
        return float(eos.S_min), float(eos.S_max)
    S_node = np.asarray(melt_T['S'], dtype=float)
    return float(S_node.min()), float(S_node.max())


def _eos_dir_stamp(eos_dir: str) -> tuple | None:
    """Cache key for the P-S table set in ``eos_dir``.

    Parameters
    ----------
    eos_dir : str
        Directory holding the SPIDER-format P-S tables.

    Returns
    -------
    tuple or None
        The resolved directory path and the name, size and modification time
        of each phase property, melting curve and validity mask (None and None for an
        absent file), or None when a file exists but cannot be stat'ed, so the
        caller loads without caching. Other files in the directory are not
        part of the key.
    """
    stamp = []
    for name in _SPIDER_EOS_PHASE_FILES + _SPIDER_EOS_MELTING_CURVES + EOS_MASK_FILES:
        try:
            st = os.stat(os.path.join(eos_dir, name))
        except FileNotFoundError:
            # Absent files (the loaders treat thermal_exp_* as optional) key as absent.
            stamp.append((name, None, None))
            continue
        except OSError:
            return None
        stamp.append((name, st.st_size, st.st_mtime_ns))
    # Table sets of one grid have identical file sizes, so the path is part of the key.
    return (os.path.realpath(eos_dir), tuple(stamp))


def _cached_by_dir_stamp(cache: dict, eos_dir: str, build):
    """Return ``build(eos_dir)`` from ``cache``, keyed by ``_eos_dir_stamp``.

    A new stamp for a directory replaces its older entries, and at most
    ``_EOS_CACHE_MAX`` table sets are kept, the oldest evicted first.

    Parameters
    ----------
    cache : dict
        Cache to read and fill.
    eos_dir : str
        Directory holding the SPIDER-format P-S tables.
    build : callable
        Constructor called with ``eos_dir`` on a miss.

    Returns
    -------
    object
        The cached or newly built table object.
    """
    key = _eos_dir_stamp(eos_dir)
    if key is None:
        return build(eos_dir)
    if key not in cache:
        for old in [k for k in cache if k[0] == key[0]]:
            del cache[old]
        while len(cache) >= _EOS_CACHE_MAX:
            del cache[next(iter(cache))]
        cache[key] = build(eos_dir)
    return cache[key]


def _load_entropy_eos(eos_dir: str) -> EntropyEOS:
    """Load (and memoise) the P-S EOS tables in ``eos_dir``.

    See ``_cached_by_dir_stamp`` for the cache key and eviction. Aragog's
    solver setup uses the same cache.

    Parameters
    ----------
    eos_dir : str
        Directory holding the SPIDER-format P-S tables.

    Returns
    -------
    EntropyEOS
        Table interpolator with ``P_min``, ``P_max``, ``S_min`` and ``S_max``.

    Raises
    ------
    FileNotFoundError
        If ``eos_dir`` is not a directory.
    """
    if not os.path.isdir(eos_dir):
        raise FileNotFoundError(f'SPIDER EOS table directory not found: {eos_dir}')
    from aragog.eos.entropy import EntropyEOS

    return _cached_by_dir_stamp(_EOS_CACHE, eos_dir, EntropyEOS)


def solve_superliquidus_entropy_from_tables(
    config: Config,
    hf_row: dict | None,
    eos_dir: str,
    S_ceiling: float | None = None,
) -> dict:
    """Solve the ``liquidus_super`` entropy on the in-memory P-S tables.

    Finds the smallest uniform specific entropy whose adiabat lies at least
    ``config.planet.delta_T_super`` above the liquidus at every pressure
    between the surface (1 bar) and the core-mantle boundary. The liquidus is
    the one the interior solver uses for its melt fraction, ``T(P, S_liq(P))``
    from the tables' ``liquidus_P-S.dat``; ``interior_struct.melting_dir`` is
    not read here. No Zalmoxis or PALEOS data are read.

    The highest usable entropy is the melt-table maximum, or ``S_ceiling`` or
    the last valid entropy of a calculated melt (``melt_heat``) at any
    pressure when that is lower, lowered for ``planet.ini_dsdr < 0`` by the entropy
    that perturbation adds at the core-mantle boundary, so the deepest
    initial entropy stays below it. When the requested superheat is not
    reachable below that ceiling but the ceiling still clears the liquidus,
    the entropy is clamped to it and a warning names the requested and
    achieved superheat. When even the ceiling stays below the liquidus
    somewhere, no fully-molten initial condition exists below it and an
    ``InitialConditionError`` is raised instead.

    The molten check uses the uniform entropy ``S_target``. With
    ``ini_dsdr < 0`` the initial profile is hotter at depth, so the check is
    conservative: it can raise or report a smaller superheat where the real
    deepest node is molten. The clamp warning also gives the superheat at
    the deepest node, ``S_target + |ini_dsdr| (R_int - R_core)`` at P_cmb.

    Parameters
    ----------
    config : Config
        PROTEUS configuration. Uses ``planet.delta_T_super``,
        ``planet.ini_dsdr``, and ``planet.mass_tot``,
        ``interior_struct.core_frac`` and ``interior_struct.core_frac_mode``
        for the Noack & Lasbleis (2020) P_cmb estimate only.
    hf_row : dict or None
        Helpfile row. ``hf_row['P_cmb']`` is used when populated; otherwise a
        Noack & Lasbleis (2020) mass-aware estimate is used. ``R_int`` and
        ``R_core`` set the mantle thickness for the ``ini_dsdr`` ceiling.
    eos_dir : str
        Directory holding the SPIDER-format P-S tables.
    S_ceiling : float, optional
        Highest entropy [J/kg/K] the deepest initial state may take, used in
        place of the melt-table maximum when it is lower. The ``ini_dsdr``
        allowance is subtracted from it in the same way.

    Returns
    -------
    dict
        ``S_target`` [J/kg/K], ``surface_T`` [K], ``cmb_T`` [K],
        ``achieved_superheat`` [K], ``binding_P`` [Pa], ``P_cmb`` [Pa],
        ``cmb_node_superheat`` [K] (at the deepest node, with the
        ``ini_dsdr`` perturbation; NaN when ``ini_dsdr < 0`` and ``hf_row``
        has no mantle radii), ``ini_dsdr_applies`` (``ini_dsdr < 0``), ``clamped`` (bool) and
        ``capped_by_ceiling`` (True when the clamp entropy comes from
        ``S_ceiling``; that clamp is logged at INFO, since the caller that
        sets the ceiling reports it).

    Raises
    ------
    FileNotFoundError
        If ``eos_dir`` is not a directory.
    InitialConditionError
        If ``P_cmb`` is above the table maximum or not above the surface, if
        the table liquidus is undefined at any evaluated pressure or above the
        melt-table maximum, if the table temperature is not finite at the
        highest usable entropy, or if no fully-molten initial condition is
        reachable below that entropy. That last error carries the negative
        margin and its pressure as ``margin`` [K] and ``binding_P`` [Pa],
        ``from_ini_dsdr`` (True when the adiabat at the highest entropy without
        the ``ini_dsdr`` allowance would be molten, and the message then says so),
        ``from_ceiling`` (True when ``S_ceiling`` set the highest entropy),
        ``margin_at_ceiling`` [K] and ``binding_P_at_ceiling`` [Pa] (the
        margin at that entropy before the ``ini_dsdr`` allowance, and where
        it is smallest). For tables of a calculated melt, ``melt_heat`` other
        than ``'paleos'``, also instead of a clamp.
    """
    eos = _load_entropy_eos(eos_dir)
    delta = float(config.planet.delta_T_super)

    from proteus.utils.structure_estimate import resolve_P_cmb

    P_cmb, estimated = resolve_P_cmb(hf_row, config)
    if estimated:
        log.warning(
            'liquidus_super: hf_row["P_cmb"] not yet populated; using '
            'Noack & Lasbleis (2020) mass-aware fallback P_cmb=%.1f GPa '
            '(mass_tot=%.2f M_Earth).',
            P_cmb / 1e9,
            float(config.planet.mass_tot),
        )
    # The deep mantle past the table cannot be shown to be molten, so there is
    # no clip; the tolerance only absorbs rounding of the table's end pressure.
    if P_cmb > float(eos.P_max) * (1.0 + 1e-9):
        raise InitialConditionError(
            'liquidus_super: the core-mantle boundary pressure %.3g GPa is above '
            'the EOS table maximum %.3g GPa (table covers %.3g to %.3g GPa); the '
            'deepest mantle cannot be checked for melt.'
            % (
                P_cmb / 1e9,
                float(eos.P_max) / 1e9,
                float(eos.P_min) / 1e9,
                float(eos.P_max) / 1e9,
            )
        )
    P_cmb = min(P_cmb, float(eos.P_max))
    # T(P, S_liq) and every molten adiabat read the melt table, whose entropy
    # range can be narrower than the union over all tables in eos.S_min/S_max.
    S_tab_lo, S_tab_hi = _melt_entropy_range(eos)
    P_surf = max(1e5, float(eos.P_min))
    if P_cmb <= P_surf:
        raise InitialConditionError(
            'liquidus_super: the core-mantle boundary pressure %.3g GPa is not above '
            'the evaluated surface pressure %.3g GPa (the larger of 1 bar and the '
            'table minimum); there is no mantle to check for melt.'
            % (P_cmb / 1e9, P_surf / 1e9)
        )
    P = np.geomspace(P_surf, P_cmb, _TABLE_SUPERLIQ_N_POINTS)
    # Evaluate at every kink of the margin as well: a step in the melt table
    # (for example at the edge of its fill below the valid entropy range)
    # between two grid points is not missed.
    kinks = _margin_kink_pressures(eos)
    P = np.unique(np.concatenate([P, kinks[(kinks > P[0]) & (kinks < P[-1])]]))

    # "Fully molten" is judged against the solver's own phase boundary: the
    # melt fraction comes from liquidus_P-S.dat, so the reference is
    # T(P, S_liq(P)). liquidus_entropy holds its end value outside the file's
    # pressure range, so coverage is checked against that range explicitly.
    # The relative tolerance absorbs the rounding of the file's end pressures
    # against the table edge P_max. Below the melt table's lowest entropy,
    # T(P, S_liq) is a clipped table-edge value, not the liquidus, so it
    # counts as undefined too.
    P_liq_file = np.asarray(eos._liquidus['P'], dtype=float)
    P_liq_lo, P_liq_hi = float(P_liq_file.min()), float(P_liq_file.max())
    S_liq = np.asarray(eos.liquidus_entropy(P), dtype=float)
    T_liq = np.asarray(eos.temperature(P, S_liq), dtype=float)
    covered = (
        (P >= P_liq_lo * (1.0 - 1e-9))
        & (P <= P_liq_hi * (1.0 + 1e-9))
        & (S_liq >= S_tab_lo - 1e-9 * max(1.0, abs(S_tab_lo)))
        & np.isfinite(S_liq)
        & np.isfinite(T_liq)
    )
    if not covered.all():
        missing = P[~covered]
        raise InitialConditionError(
            'liquidus_super: the P-S table liquidus is undefined at %d of %d '
            'pressures between %.3g and %.3g GPa (liquidus file covers %.3g to '
            '%.3g GPa, table entropy from %.0f J/kg/K); the superheat target '
            'cannot be evaluated there.'
            % (
                missing.size,
                P.size,
                float(missing.min()) / 1e9,
                float(missing.max()) / 1e9,
                P_liq_lo / 1e9,
                P_liq_hi / 1e9,
                S_tab_lo,
            )
        )
    above = S_liq > S_tab_hi
    if above.any():
        # The melt starts above the highest tabulated entropy: T(P, S_liq)
        # would be a clipped table-edge value, and no adiabat in the table is
        # molten there.
        i = int(np.argmax(S_liq - S_tab_hi))
        raise InitialConditionError(
            'liquidus_super: no fully-molten initial condition is reachable within '
            f'the EOS table; the table liquidus entropy exceeds the table maximum '
            f'({S_tab_hi:.1f} J/kg/K) at {int(above.sum())} of {P.size} '
            f'pressures, by up to {float(S_liq[i]) - S_tab_hi:.1f} J/kg/K '
            f'at P={float(P[i]) / 1e9:.3g} GPa.'
        )

    def _probe(S: float) -> tuple[float, float]:
        # A NaN temperature is not molten: its margin is -inf, never +inf.
        T = np.asarray(eos.temperature(P, np.full_like(P, S)), dtype=float)
        margin = np.where(np.isfinite(T), T - T_liq, -np.inf)
        i = int(np.argmin(margin))
        return float(margin[i]), float(P[i])

    # With ini_dsdr < 0 the modules add |ini_dsdr| * (R_surf - r) to the
    # uniform S_target, so the deepest node sits that much above S_target;
    # lower the usable ceiling by the same amount to keep it inside the table.
    # Both solvers' meshes end at hf_row R_core on this path: Aragog's inner
    # radius is R_core, and SPIDER's coresize is R_core / R_int (from the dummy
    # structure's mesh file, or core_frac in radius mode for the spider
    # structure, which sets R_core = core_frac * R_int).
    S_lo, S_hi = S_tab_lo, S_tab_hi
    from_ceiling = S_ceiling is not None and float(S_ceiling) < S_hi
    if from_ceiling:
        S_hi = float(S_ceiling)
    ceiling_src = 'the P-T anchor entropy' if from_ceiling else 'the EOS table'
    calculated = table_value(MELT_HEAT, eos_dir) not in (None, AS_IN_FILE)
    # Above the last valid melt these tables hold filled cells of one temperature.
    S_end = eos.domain.melt.ends(P)[1] if calculated else np.array([np.inf])
    S_top = min(S_hi, float(S_end.min()))  # the ceiling before the ini_dsdr allowance
    ini_dsdr = float(config.planet.ini_dsdr)
    dS_deep = 0.0  # entropy the ini_dsdr perturbation adds at the deepest node
    radii_known = True
    if ini_dsdr < 0:
        R_int = hf_row.get('R_int') if hf_row is not None else None
        R_core = hf_row.get('R_core') if hf_row is not None else None
        if R_int and R_core and np.isfinite(R_int - R_core) and R_int > R_core:
            dS_deep = -ini_dsdr * (float(R_int) - float(R_core))
            S_hi = min(S_hi, float(S_end[-1])) - dS_deep
        else:
            radii_known = False
            log.warning(
                'liquidus_super: hf_row has no mantle radii (R_int, R_core), so '
                'the ini_dsdr perturbation is not subtracted from the table '
                'entropy ceiling; the deepest initial entropy can exceed the '
                'melt table maximum.'
            )

    S_hi = min(S_hi, S_top)
    sh_hi, P_hi = _probe(S_hi)
    if not np.isfinite(sh_hi):
        raise InitialConditionError(
            'liquidus_super: the EOS table gives a non-finite temperature at '
            f'P={P_hi / 1e9:.3g} GPa even at the highest usable entropy '
            f'({S_hi:.1f} J/kg/K); the superheat target cannot be evaluated.'
        )
    if sh_hi < 0:
        # One probe at the ceiling entropy serves both the allowance test and
        # margin_at_ceiling, so the two never disagree in sign.
        at_top = _probe(S_top) if (from_ceiling or dS_deep > 0) else (sh_hi, P_hi)
        allowance = bool(dS_deep > 0 and at_top[0] >= 0)
        below = f'the adiabat is {-sh_hi:.0f} K below the liquidus at P={P_hi / 1e9:.3g} GPa.'
        if allowance:
            msg = (
                'liquidus_super: the uniform-entropy molten check fails below '
                f'{ceiling_src} at the highest usable entropy ({S_hi:.1f} J/kg/K) after the ini_dsdr '
                f'allowance: {below} The raise comes from the ini_dsdr allowance: with ini_dsdr = 0 '
                f'the adiabat at the {"last valid melt" if calculated else "deepest-node"} entropy '
                f'({S_top:.1f} J/kg/K) would be {at_top[0]:.0f} K above the liquidus.'
            )
        else:
            msg = (
                'liquidus_super: no fully-molten initial condition is reachable below '
                f'{ceiling_src}; even at the highest usable entropy ({S_hi:.1f} J/kg/K) '
                f'{below}'
            )
        err = InitialConditionError(msg)
        err.margin, err.binding_P, err.from_ceiling = sh_hi, P_hi, from_ceiling
        err.from_ini_dsdr = allowance
        # Margin at the ceiling entropy itself, before the ini_dsdr allowance.
        err.margin_at_ceiling, err.binding_P_at_ceiling = (
            at_top if from_ceiling else (sh_hi, P_hi)
        )
        raise err
    clamped = sh_hi < delta
    if clamped:
        S = S_hi
    elif _probe(S_lo)[0] >= delta:
        S = S_lo
    else:
        for _ in range(_TABLE_SUPERLIQ_N_BISECT):
            mid = 0.5 * (S_lo + S_hi)
            if _probe(mid)[0] >= delta:
                S_hi = mid
            else:
                S_lo = mid
        S = S_hi

    achieved, P_bind = _probe(S)
    T_prof = np.asarray(eos.temperature(P, np.full_like(P, S)), dtype=float)
    if clamped and calculated:
        raise unreachable_superheat(delta, achieved, P_cmb, float(T_prof[0]), eos_dir)
    T_deep = float(np.asarray(eos.temperature(P[-1:], np.array([S + dS_deep])))[0])
    out = {
        'S_target': float(S),
        'surface_T': float(T_prof[0]),
        'cmb_T': float(T_prof[-1]),
        'achieved_superheat': achieved,
        'binding_P': P_bind,
        'P_cmb': P_cmb,
        'cmb_node_superheat': T_deep - float(T_liq[-1]) if radii_known else float('nan'),
        'ini_dsdr_applies': ini_dsdr < 0,
        'clamped': clamped,
        'capped_by_ceiling': bool(clamped and from_ceiling),
    }
    if clamped:
        (log.info if out['capped_by_ceiling'] else log.warning)(
            'liquidus_super: the requested superheat of %.0f K is not reachable '
            'below %s (highest usable entropy %.1f J/kg/K). The initial '
            'entropy is clamped to that value, giving %.0f K of superheat at '
            'P=%.3g GPa%s and a surface temperature of %.0f K.',
            delta,
            ceiling_src,
            S,
            achieved,
            P_bind / 1e9,
            _deepest_node_clause(out),
            out['surface_T'],
        )
    else:
        log.info(
            'liquidus_super (P-S tables): S=%.1f J/kg/K, surface T=%.0f K, '
            'T_cmb=%.0f K, superheat %.0f K at P=%.3g GPa.',
            S,
            out['surface_T'],
            out['cmb_T'],
            achieved,
            P_bind / 1e9,
        )
    return out


def compute_initial_entropy(
    config: Config,
    hf_row: dict | None = None,
    fallback: float = 3200.0,
    spider_eos_dir: str | None = None,
) -> float:
    """Compute initial mantle entropy from planet temperature settings.

    Converts the initial surface temperature to specific entropy using
    the PALEOS EOS tables (via Zalmoxis). Both SPIDER and Aragog use this
    to derive a physically consistent initial condition from
    config.planet.tsurf_init (or the accretion-mode override).

    In ``liquidus_super`` mode, for every structure module, the entropy is
    solved on the interior P-S tables in ``spider_eos_dir`` against their own
    liquidus (see ``solve_superliquidus_entropy_from_tables``). With the
    Zalmoxis structure and a PALEOS mantle, a PALEOS P-T anchor that clamps
    at the EOS table caps the entropy at the anchor entropy.

    Special case: when ``config.planet.temperature_mode == 'isentropic'``,
    the entropy is taken directly from ``config.planet.ini_entropy`` and no
    EOS lookup is performed. This matches the CHILI intercomparison protocol
    and lets the interior solver map S -> T(P) via its own EOS table without
    going through PALEOS or Zalmoxis.

    Parameters
    ----------
    config : Config
        PROTEUS configuration.
    hf_row : dict, optional
        Helpfile row. When provided, checks for T_surface_initial
        (computed by Zalmoxis accretion mode) to override tsurf_init.
    fallback : float
        Entropy value [J/kg/K] returned when PALEOS is unavailable.
    spider_eos_dir : str, optional
        Directory of the interior P-S tables; required in ``liquidus_super``
        mode.

    Returns
    -------
    float
        Initial specific entropy [J/kg/K].

    Raises
    ------
    InitialConditionError
        In ``liquidus_super`` mode, when no fully molten entropy exists in the
        tables. With the Zalmoxis structure also when ``spider_eos_dir`` or
        the ``interior_struct.zalmoxis`` section is missing, when the PALEOS
        P-T anchor finds no molten adiabat at P_cmb or its integration fails
        with one of ``ANCHOR_NUMERICAL_ERRORS`` (chained; see
        ``solve_superliquidus_adiabat`` for the types that propagate), and
        when the anchor clamps and the P-S adiabat at the anchor entropy,
        less the ``ini_dsdr`` allowance, is below the P-S liquidus somewhere.
    FileNotFoundError
        In ``liquidus_super`` mode with another structure module, when no
        ``spider_eos_dir`` is given.
    """
    # Direct-entropy mode: skip all EOS lookups and return the user-set value.
    # This is the CHILI-compatible path for SPIDER (and, once the "self" mode
    # for Aragog lands, for Aragog too).
    if config.planet.temperature_mode == 'isentropic':
        S = float(config.planet.ini_entropy)
        log.info(
            'Initial entropy from planet.ini_entropy (isentropic mode): %.1f J/kg/K',
            S,
        )
        return S

    # liquidus_super: start the mantle on the coolest single adiabat that is
    # fully molten everywhere with delta_T_super of superheat above the
    # liquidus, at the most-constraining depth. The entropy is solved on the
    # interior solver's own P-S tables against their own liquidus, the curve
    # that sets its melt fraction, for every structure module. With the
    # Zalmoxis structure the PALEOS P-T adiabat (solve_superliquidus_adiabat)
    # anchors the structure profile and caps the entropy when it clamps.
    if config.planet.temperature_mode == 'liquidus_super':
        if config.interior_struct.module == 'zalmoxis':
            if not spider_eos_dir or not os.path.isdir(spider_eos_dir):
                raise InitialConditionError(
                    "temperature_mode='liquidus_super' solves the initial entropy "
                    "on the run's P-S tables (dirs['spider_eos_dir']), but that "
                    f'directory is missing: {spider_eos_dir!r}.'
                )
            # The PALEOS P-T anchor finds the validity ceiling that the generated
            # P-S tables hide by filling invalid cells. The two tables share one
            # entropy scale, so a table clamp caps the IC at the anchor entropy.
            zcfg = config.interior_struct.zalmoxis
            if zcfg is None:
                raise InitialConditionError(
                    "temperature_mode='liquidus_super' with interior_struct.module="
                    "'zalmoxis' reads interior_struct.zalmoxis.mantle_eos, but the "
                    'interior_struct.zalmoxis section is missing.'
                )
            mantle_eos = str(zcfg.mantle_eos)
            # Only a generated PALEOS table set has the filled cells the cap avoids.
            if generates_paleos_tables(config.interior_struct):
                from proteus.interior_struct.zalmoxis import solve_superliquidus_adiabat

                # The anchor raises its numerical failures as InitialConditionError.
                anchor = solve_superliquidus_adiabat(config, hf_row)
                if anchor['clamped'] and not anchor.get('window_limited', False):
                    A = float(anchor['achieved_superheat'])
                    try:
                        res = solve_superliquidus_entropy_from_tables(
                            config, hf_row, spider_eos_dir, S_ceiling=float(anchor['S_target'])
                        )
                    except InitialConditionError as exc:
                        if not getattr(exc, 'from_ceiling', False):
                            raise
                        m_anchor = float(exc.margin_at_ceiling)
                        if getattr(exc, 'from_ini_dsdr', False):
                            cause = ''  # the solver message names the allowance
                        elif not np.isfinite(m_anchor):
                            cause = (
                                'The P-S tables give no finite temperature at the anchor '
                                f'entropy at P={exc.binding_P_at_ceiling / 1e9:.3g} GPa.'
                            )
                        else:
                            cause = (
                                f'At the anchor entropy the P-S adiabat is {-m_anchor:.0f} K '
                                'below the P-S table liquidus, while the PALEOS P-T anchor is '
                                f'{A:.0f} K above the P-T liquidus.'
                            )
                        # Above the anchor entropy the P-S tables hold filled cells.
                        raise InitialConditionError(
                            f'{exc} {cause}'.rstrip()
                            + ' The initial entropy is not raised past the anchor entropy, '
                            'where the P-S tables hold filled cells.'
                        ) from exc
                    delta = float(config.planet.delta_T_super)
                    key = (round(float(anchor['P_cmb']) / 1e6), round(delta, 3), mantle_eos)
                    if res['capped_by_ceiling'] and key not in _ANCHOR_CAP_WARNED:
                        _ANCHOR_CAP_WARNED.add(key)
                        log.warning(
                            'liquidus_super: the PALEOS P-T anchor reaches only %.0f K of '
                            'the requested %.0f K superheat above the P-T liquidus at '
                            'P_cmb=%.0f GPa; the initial entropy is capped at %.1f J/kg/K '
                            '(anchor entropy %.1f J/kg/K), %.0f K above the P-S table '
                            'liquidus%s.',
                            A,
                            delta,
                            float(anchor['P_cmb']) / 1e9,
                            float(res['S_target']),
                            float(anchor['S_target']),
                            float(res['achieved_superheat']),
                            _deepest_node_clause(res),
                        )
                    return float(res['S_target'])
        elif not spider_eos_dir:
            raise FileNotFoundError(
                "temperature_mode='liquidus_super' with "
                f"interior_struct.module='{config.interior_struct.module}' "
                'needs the interior P-S EOS tables, but no table directory '
                f'was provided ({spider_eos_dir!r}).'
            )
        return float(
            solve_superliquidus_entropy_from_tables(config, hf_row, spider_eos_dir)['S_target']
        )

    # adiabatic_from_cmb: invert (P_cmb, tcmb_init) -> S via the same entropy
    # tables the interior solver integrates with. Because S is conserved along
    # an adiabat, S(P_cmb, tcmb_init) = S(P_surf, T_surf), so this returns the
    # entropy that reproduces T(P_cmb) = tcmb_init when the solver unpacks the
    # IC. Use this mode to force a fully molten initial state by an explicit
    # user-set CMB temperature.
    cmb_mode = config.planet.temperature_mode == 'adiabatic_from_cmb'

    if cmb_mode:
        from proteus.utils.structure_estimate import resolve_P_cmb

        mode = config.planet.temperature_mode
        # First call: hf_row['P_cmb'] is not yet populated, so a Noack &
        # Lasbleis (2020) mass-aware estimate (within ~5% over 0.5-10 M_Earth)
        # stands in, keeping super-Earths off the Earth-like 135 GPa value.
        P_cmb, estimated = resolve_P_cmb(hf_row, config)
        if estimated:
            mtot = float(config.planet.mass_tot)
            struct_mod = getattr(config.interior_struct, 'module', 'unknown')
            log.warning(
                '%s: hf_row["P_cmb"] missing or non-positive; using '
                'Noack & Lasbleis (2020) mass-aware fallback P_cmb=%.1f GPa '
                '(mass_tot=%.2f M_Earth). '
                'interior_struct.module=%r does not populate P_cmb before '
                'the IC is set. For best accuracy switch to '
                "module='zalmoxis' so a real structure solve populates "
                'P_cmb before the interior step.',
                mode,
                P_cmb / 1e9,
                mtot,
                struct_mod,
            )

        # The adiabatic_from_cmb anchor temperature is the user-set absolute
        # value; S(P_cmb, tcmb_init) is inverted below.
        tcmb = float(config.planet.tcmb_init)

        # Preferred path: invert via the Aragog entropy tables (the same
        # tables the solver integrates with), so the resulting S yields
        # exactly tcmb_init at P_cmb when the IC is unpacked.
        if spider_eos_dir and os.path.isdir(spider_eos_dir):
            try:
                from aragog.eos.entropy import EntropyEOS

                eos = EntropyEOS(spider_eos_dir)
                if P_cmb > eos.P_max:
                    log.warning(
                        'CMB-anchored IC: P_cmb=%.0f GPa exceeds the entropy '
                        'table maximum (%.0f GPa). invert_temperature clamps P '
                        'to the table edge, so the returned entropy reproduces '
                        'tcmb at %.0f GPa, not at the true P_cmb. The initial '
                        'condition is approximate at this planet mass.',
                        P_cmb / 1e9,
                        eos.P_max / 1e9,
                        eos.P_max / 1e9,
                    )
                S_target = float(eos.invert_temperature(P_cmb, tcmb))
                log.info(
                    'Initial entropy from CMB-anchored P-S inversion: '
                    'P_cmb=%.2e Pa, tcmb=%.0f K -> S=%.1f J/kg/K',
                    P_cmb,
                    tcmb,
                    S_target,
                )
                return S_target
            except (ImportError, ValueError, FileNotFoundError) as e:
                log.warning(
                    'CMB-anchored P-S inversion failed (%s); '
                    'falling back to PALEOS-2phase lookup.',
                    e,
                )

        # Fallback: PALEOS-2phase phase-weighted entropy lookup at
        # (P_cmb, tcmb_init). Same path as compute_surface_entropy,
        # just at the CMB instead of the surface.
        try:
            from zalmoxis.eos_export import compute_surface_entropy

            from proteus.interior_struct.zalmoxis import (
                energetics_entry,
                load_zalmoxis_material_dictionaries,
                load_zalmoxis_solidus_liquidus_functions,
                resolve_2phase_mgsio3_paths,
            )
        except (ImportError, ModuleNotFoundError):
            log.warning(
                'Zalmoxis not installed; using fallback S=%.1f J/kg/K for tcmb=%.0f K.',
                fallback,
                tcmb,
            )
            return fallback

        zalmoxis_cfg = getattr(config.interior_struct, 'zalmoxis', None)
        if zalmoxis_cfg is None:
            log.warning(
                '%s mode requires interior_struct.module="zalmoxis"; '
                'using fallback S=%.1f J/kg/K.',
                mode,
                fallback,
            )
            return fallback

        mat_dicts = load_zalmoxis_material_dictionaries()
        # The CMB lookup reads the MgSiO3 2-phase pair for any mantle.
        solid_eos, liquid_eos = resolve_2phase_mgsio3_paths(
            zalmoxis_cfg.mantle_eos, mat_dicts, required=True
        )
        eos_entry = energetics_entry(zalmoxis_cfg.mantle_eos, mat_dicts)[1]
        paleos_eos_file = eos_entry.get('eos_file', '') or solid_eos or ''

        melt_funcs = load_zalmoxis_solidus_liquidus_functions(zalmoxis_cfg.mantle_eos, config)
        sol_func = liq_func = None
        if melt_funcs is not None:
            sol_func, liq_func = melt_funcs

        result = compute_surface_entropy(
            eos_file=paleos_eos_file,
            T_surface=tcmb,
            P_surface=P_cmb,
            solidus_func=sol_func,
            liquidus_func=liq_func,
            solid_eos_file=solid_eos,
            liquid_eos_file=liquid_eos,
        )
        S_target = float(result['S_target'])
        log.info(
            'Initial entropy from CMB-anchored PALEOS-2phase lookup: '
            'P_cmb=%.2e Pa, tcmb=%.0f K -> S=%.1f J/kg/K',
            P_cmb,
            tcmb,
            S_target,
        )
        return S_target

    # Determine effective surface temperature
    tsurf = config.planet.tsurf_init
    if hf_row is not None:
        T_computed = hf_row.get('T_surface_initial', 0)
        if T_computed and T_computed > 0:
            log.info(
                'Overriding tsurf_init with accretion thermal state: %.0f K -> %.0f K',
                tsurf,
                T_computed,
            )
            tsurf = T_computed

    # Try P-S inversion first (same tables as the entropy solver).
    # This is the preferred path: it uses the exact same EOS tables
    # that SPIDER and Aragog use during time integration.
    if spider_eos_dir and os.path.isdir(spider_eos_dir):
        S_target: float | None = None
        try:
            from aragog.eos.entropy import EntropyEOS

            eos = EntropyEOS(spider_eos_dir)
            S_target = eos.invert_temperature(1e5, tsurf)
            log.debug(
                'Initial entropy from P-S inversion: tsurf=%.0f K -> S=%.1f J/kg/K',
                tsurf,
                S_target,
            )
        except (ImportError, ValueError, FileNotFoundError) as e:
            # Expected inversion failures: missing aragog module, out-of-range
            # target temperature, or missing table files. Fall through to the
            # Zalmoxis adiabat path below.
            log.warning('P-S inversion failed in common.py: %s', e)
            S_target = None

        if S_target is not None:
            # Round-trip self-consistency check on the same table. Raises
            # RuntimeError on FAIL; that is a genuine inversion/table drift
            # and MUST propagate up the stack. Do NOT catch this inside the
            # inversion try block, or FAIL verdicts get silently demoted.
            _verify_initial_entropy(eos, 1e5, S_target, tsurf, source='spider_eos_dir')
            return S_target

    # Import errors (broken Zalmoxis install) should propagate, not fall back
    # silently. Only catch expected failures (missing config, missing tables).
    try:
        from zalmoxis.eos_export import compute_entropy_adiabat

        from proteus.interior_struct.zalmoxis import (
            energetics_entry,
            load_zalmoxis_material_dictionaries,
            load_zalmoxis_solidus_liquidus_functions,
            resolve_2phase_mgsio3_paths,
        )
    except (ImportError, ModuleNotFoundError):
        log.warning(
            'Zalmoxis not installed. Using fallback S=%.1f J/kg/K for tsurf=%.0f K.',
            fallback,
            tsurf,
        )
        return fallback

    try:
        # Guard: Zalmoxis config may be absent when interior_struct.module='spider'
        zalmoxis_cfg = getattr(config.interior_struct, 'zalmoxis', None)
        if zalmoxis_cfg is None:
            raise RuntimeError('Zalmoxis config not available')

        mat_dicts = load_zalmoxis_material_dictionaries()
        # API-aware 2-phase table lookup. Required before the eos_file
        # sentinel selection so 2-phase mantle EoS configs (no top-level
        # eos_file) can use the solid sub-table as the sentinel.
        solid_eos, liquid_eos = resolve_2phase_mgsio3_paths(
            zalmoxis_cfg.mantle_eos,
            mat_dicts,
            required=generates_paleos_tables(config.interior_struct),
        )

        eos_entry = energetics_entry(zalmoxis_cfg.mantle_eos, mat_dicts)[1]
        paleos_eos_file = eos_entry.get('eos_file', '') or solid_eos or ''
        if not paleos_eos_file or not os.path.isfile(paleos_eos_file):
            raise FileNotFoundError(f'PALEOS table not found: {paleos_eos_file}')

        melt_funcs = load_zalmoxis_solidus_liquidus_functions(zalmoxis_cfg.mantle_eos, config)
        sol_func = liq_func = None
        if melt_funcs is not None:
            sol_func, liq_func = melt_funcs

        # P_cmb only controls the diagnostic T(P) profile grid, not S_target.
        # S_target = S(P_surface, T_surface) is independent of P_cmb.
        result = compute_entropy_adiabat(
            eos_file=paleos_eos_file,
            T_surface=tsurf,
            P_surface=1e5,  # 1 bar
            P_cmb=135e9,
            n_points=500,
            solidus_func=sol_func,
            liquidus_func=liq_func,
            solid_eos_file=solid_eos,
            liquid_eos_file=liquid_eos,
        )
        S_target = float(result['S_target'])
        log.info(
            'Initial entropy: tsurf=%.0f K -> S=%.1f J/kg/K (PALEOS)',
            tsurf,
            S_target,
        )
        return S_target

    except (RuntimeError, FileNotFoundError, KeyError, ValueError) as e:
        from proteus.interior_struct.zalmoxis import ZalmoxisMissingEOSFilesError

        if isinstance(e, ZalmoxisMissingEOSFilesError):
            raise
        log.warning(
            'Could not compute entropy from PALEOS (%s). '
            'Using fallback S=%.1f J/kg/K for tsurf=%.0f K.',
            e,
            fallback,
            tsurf,
        )
        return fallback


# Path to location at which to save tidal heating array
def get_file_tides(outdir: str):
    return os.path.join(outdir, 'data', 'tides_recent.dat')


# Path to location at which to persist the stale-structure flag. The flag is a
# per-run interior-state bit that must survive a resume: a run that fell back to
# the previous structure on a Zalmoxis non-convergence, then crashed, must come
# back knowing its on-disk mesh is stale rather than assuming it is fresh.
def get_file_structure_stale(outdir: str):
    return os.path.join(outdir, 'data', 'structure_stale.dat')


# Structure for holding interior variables at the current time-step
class Interior_t:
    def __init__(self, nlev_b: int, spider_dir=None, eos_dir=None):
        # Initial condition flag  (-1: init, 1: start, 2: running)
        self.ic = -1

        # Current time step length [yr]
        self.dt = 1.0

        # Consecutive solver-failure counters, reset on each success.
        # Per-run state by construction: every run builds a fresh
        # Interior_t, so concurrent Proteus instances in one Python
        # process (grid ensembles, notebooks, test sessions) cannot
        # share failure streaks. The abort thresholds live in
        # interior_energetics/wrapper.py.
        self.zalmoxis_fail_count = 0
        self.spider_fail_count = 0
        self.aragog_fail_count = 0

        # Rolling record of interior step progress as (advanced, requested)
        # pairs in years, tracking phase-change stalls across valid solves.
        self.aragog_step_progress: list[tuple[float, float]] = []

        # True from a failed Zalmoxis re-solve (previous structure kept) to the next success;
        # it arms the recovery (update_stale_ceiling) and is saved for a resume.
        self.structure_stale = False

        # Core temperature table (P [Pa], T [K]) of the last solved structure update
        self.structure_core_table = None

        # Cumulative SPIDER time [yr]. Used by the CVode failure
        # fallback path (wrapper.py) to keep bookkeeping consistent
        # during retries.
        self._spider_cumulative_time = 0.0

        # All attempts at one step start from the last accepted count.
        self.dt_hysteresis_remaining = 0
        self.dt_hysteresis_next = 0

        # Landing time [yr] of the next giant impact, the last time of its chain
        # (accretion.common.landing_time); the time-stepper clamps dt to it. Infinite if none.
        self.t_next_impact = float('inf')

        # Raised by a giant-impact re-melt: the next interior step skips the warming
        # clamp and the large-increase clips, and that iteration's crystallization
        # check is held. Consumed and cleared by that interior step.
        self.impact_reset = False

        # Raised by an Aragog re-melt, which leaves its state with no solution; the next
        # structure update measures the compression work of the impact from that state.
        self.remelt_pending_reset = False

        # True when the most recent call to next_step() had its step size
        # clamped. For example, by `_estimate_bolscale()`.
        self.timestep_clamped = False

        # Longest next step [yr] on which the last escape rate stays within the
        # per-step cap; infinite when the last step had no escape.
        self.escape_dt_limit = float('inf')

        # Lookup data for SPIDER (P-S tables, used by E_th and
        # melt-volume bookkeeping). Each is a (nS, nP, 3) array, the
        # third channel being the SI value of the quantity.
        self.lookup_rho_melt = None
        self.lookup_cp_solid = None
        self.lookup_cp_melt = None
        if spider_dir:
            resolved_eos = eos_dir or 'WolfBower2018_MgSiO3'
            self.lookup_rho_melt = self._load_ps_table(
                spider_dir, resolved_eos, 'density_melt.dat'
            )
            self.lookup_cp_solid = self._load_ps_table(
                spider_dir, resolved_eos, 'heat_capacity_solid.dat'
            )
            self.lookup_cp_melt = self._load_ps_table(
                spider_dir, resolved_eos, 'heat_capacity_melt.dat'
            )

        # Per-step flag set by next_step when the Aragog top-cell drain cap is finite.
        self._tau_drain_cap_valid = False

        self.aragog_solver = None

        # Per-node record of outgas.trap_mode = 'layers', carried between steps.
        self.trap_record = None
        self.trap_snapshot = None
        self.trap_seed_snapshot = None

        # Melt-redox tracker state (interior_chem/redox.py), created on the first
        # update_melt_redox call under planet.fO2_source = 'from_mantle_redox'.
        self.redox_state = None

        # Counter for consecutive Aragog steps integrated on a stale
        # Zalmoxis structure (i.e. with self.structure_stale=True
        # set by a Zalmoxis fall-back). Resets to 0 on every successful
        # structure refresh. Used by setup_or_update_solver to log how
        # long Aragog has been running on a frozen mesh, surfacing the
        # silent-stale-mesh failure mode. The hard-fail threshold lives
        # separately in the wrapper's _ZALMOXIS_MAX_CONSECUTIVE_FAILS
        # budget; this counter is for visibility, not enforcement.
        self._stale_struct_steps = 0

        # Number of levels
        self.nlev_b = int(nlev_b)
        self.nlev_s = self.nlev_b - 1

        # Arrays of interior properties at CURRENT  time-step.
        #    Radius has a length N+1. All others have length  N.
        self.radius = np.zeros(self.nlev_b)  # Radius [m].
        self.tides = np.zeros(self.nlev_s)  # Tidal power density [W kg-1].
        self.phi = np.zeros(self.nlev_s)  # Melt fraction.
        self.visc = np.zeros(self.nlev_s)  # Viscosity [Pa s].
        self.density = np.zeros(self.nlev_s)  # Mass density [kg m-3]
        self.mass = np.zeros(self.nlev_s)  # Mass of shell [kg]
        self.shear = np.zeros(self.nlev_s)  # Shear modulus [Pa]
        self.bulk = np.zeros(self.nlev_s)  # Bulk modulus [Pa]
        self.bulkd = None  # Drained bulk modulus [Pa]; zero: not set by the rheology
        self.perm = np.zeros(self.nlev_s)  # Permeability input of the tidal module [m2]
        self.porosity = None  # Melt volume fraction for the tidal module
        self.bulk_visc = np.zeros(self.nlev_s)  # Bulk (compaction) viscosity [Pa s]
        self.bulk_liq = None  # Melt bulk modulus [Pa]; zero: not set by the rheology
        self.pres = np.zeros(self.nlev_s)  # Pressure [Pa]
        self.temp = np.zeros(self.nlev_s)  # Temperature [K]
        self.temp_melt = None  # Phase temperature for the melt viscosity [K]
        # Resolved mantle adiabat (radius [m], pressure [Pa], temperature [K]) for the
        # structure re-solve; set by the boundary backend's adiabat model, None otherwise.
        self.temp_profile = None

        # Basic-node profiles, length N+1, written by the aragog interior only.
        self.phi_b = None  # Melt fraction.
        self.rho_b = None  # Mixture density [kg m-3]
        self.rho_solid_b = None  # Solid density at the phase boundary [kg m-3]
        self.rho_melt_b = None  # Melt density at the phase boundary [kg m-3]
        self.g_b = None  # Gravitational acceleration [m s-2]
        self.eddy_diff_b = None  # Mixing-length eddy diffusivity [m2 s-1]

    def _load_ps_table(self, spider_dir: str, eos_dir: str, filename: str) -> np.ndarray | None:
        """Load a SPIDER-format P-S lookup table.

        Used for ``density_melt.dat`` (volumetric melt fraction) and
        for ``heat_capacity_solid.dat`` / ``heat_capacity_melt.dat``
        (E_th computation in :func:`spider.ReadSPIDER`). All three
        files share the same on-disk layout.

        Search order: FWL_DATA dynamic EOS directory, then the fetched
        Wolf and Bower 2018 tables, then SPIDER's bundled
        ``lookup_data/1TPa-dK09-elec-free``.

        Parameters
        ----------
        spider_dir : str
            Path to SPIDER installation directory.
        eos_dir : str
            Name of the dynamic EOS folder (e.g. 'WolfBower2018_MgSiO3').
        filename : str
            Bare filename of the P-S table to load.

        Returns
        -------
        np.ndarray or None
            Array of shape (nS, nP, 3) with columns (P, S, value) in
            SI units, or ``None`` if the file is not found.
        """
        fwl_data = os.environ.get('FWL_DATA', '')
        fwl_path = os.path.join(
            fwl_data,
            'interior_lookup_tables',
            'EOS',
            'dynamic',
            eos_dir,
            'P-S',
            filename,
        )
        local_path = os.path.join(spider_dir, 'lookup_data', '1TPa-dK09-elec-free', filename)
        fetched = find_lookup_table_dir()
        fetched_path = str(fetched / filename) if fetched else ''

        if os.path.isfile(fwl_path):
            filepath = fwl_path
        elif fetched and os.path.isfile(fetched_path):
            filepath = fetched_path
        elif os.path.isfile(local_path):
            filepath = local_path
        else:
            log.warning('%s not found for SPIDER P-S lookup', filename)
            return None

        data = np.loadtxt(filepath)

        # Read dimensions from header: "# 5 nP nS"
        with open(filepath) as f:
            header = f.readline().strip().lstrip('#').split()
        nP = int(header[1])
        nS = int(header[2])

        # Read scale factors from line 5: "# P_scale S_scale value_scale"
        with open(filepath) as f:
            for _ in range(5):
                line = f.readline()
        scales = line.strip().lstrip('#').split()
        sfact = np.array([float(scales[0]), float(scales[1]), float(scales[2])])

        scaled = data * sfact
        return scaled.reshape(nS, nP, 3)

    def resume_tides(self, outdir: str):
        # Read tidal heating array from file, when resuming from disk.

        # If tides_recent.dat exists, we must be resuming a simulation from a
        #     previous state on the disk. Load the `tides` and `phi` arrays
        #     into this object. If we do not do this, tidal heating will be zero
        #     during the first iteration after model is resumed.

        file_tides = get_file_tides(outdir)

        # If the file is missing, then something has gone wrong
        if not os.path.exists(file_tides):
            log.warning('Cannot find tides file to resume from')
            return

        # Read the file
        data = np.loadtxt(file_tides)
        if self.nlev_s == 1:
            # dummy interior
            self.phi = np.array([data[0]])
            self.tides = np.array([data[1]])
        else:
            # resolved interior
            self.phi = np.array(data[:, 0])
            self.tides = np.array(data[:, 1])

        # Check the length
        if len(self.phi) != self.nlev_s:
            log.error('Array length mismatch when reading old tidal data')

    def write_tides(self, outdir: str):
        # Write tidal heating array to file.
        with open(get_file_tides(outdir), 'w') as hdl:
            # header information
            hdl.write('# 3 %d \n' % self.nlev_s)
            hdl.write('# Melt fraction, Tidal heating [W/kg] \n')
            hdl.write('# 1.0 1.0 \n')
            # for each level...
            for i in range(self.nlev_s):
                hdl.write('%.7e %.7e \n' % (self.phi[i], self.tides[i]))

    def write_structure_stale(self, outdir: str):
        # Saved at each change of the flag. A failed write is logged, not raised: a resume
        # then reads the older flag, and a lost True waits for the next failure to recover.
        try:
            with open(get_file_structure_stale(outdir), 'w') as hdl:
                hdl.write('%d\n' % (1 if self.structure_stale else 0))
        except OSError as exc:
            log.warning('Could not persist stale-structure flag file: %s', exc)

    def resume_structure_stale(self, outdir: str):
        # A missing or malformed file reads as no failed re-solve (flag False).
        path = get_file_structure_stale(outdir)
        if not os.path.exists(path):
            self.structure_stale = False
            return
        try:
            with open(path) as hdl:
                self.structure_stale = bool(int(hdl.read().strip()))
        except (ValueError, OSError):
            log.warning('Could not parse stale-structure flag file; assuming fresh')
            self.structure_stale = False

    def update_rheology(
        self, visc: bool = False, config: Config | None = None, dirs: dict | None = None
    ):
        """Update the elastic moduli, bulk viscosity and permeability from the layer state.

        ``dirs`` (the run directories) lets the rheology write the error status before it
        raises.
        """
        from proteus.interior_energetics import rheology_prf

        if visc:
            rheology_prf.update_viscosity_kervazo(self, dirs)
        if config is None:
            return

        from aragog.eos import mobility_function

        # Melt volume fraction (porosity) for the tidal module and the permeability, from the
        # interior's phase densities where it has them; 'nur' replaces it with the volume
        # fraction from its PALEOS solid and melt densities.
        self.porosity = rheology_prf.interior_porosity(self)

        # elastic moduli profiles, only for a tides module that reads them; the config
        # validator rejects any other value
        prf = config.interior_energetics.rheology_elastic_prf
        if rheology_prf.tides_read_moduli(config):
            if prf == 'nur':
                rheology_prf.update_rheology_nur(self, config, dirs)
            elif prf == 'kervazo':
                rheology_prf.update_rheology_kervazo(self, dirs)
            rheology_prf.limit_bulk_viscosity(self, config)

        # Darcy permeability k [m2] for the tides; Aragog's mobility function is k / porosity
        self.perm = self.porosity * mobility_function(
            self.porosity, float(config.interior_energetics.grain_size)
        )


def finish_snapshot(config, dirs, time, interior_o, hf_row):
    """Append redox data before the layer step takes the file version at time [yr]."""
    from proteus.interior_chem.redox import store_profile_snapshot
    from proteus.outgas.node_record_io import snapshot_identity
    from proteus.utils.helper import format_subyear_time

    interior_o.trap_snapshot = None
    store_profile_snapshot(config, dirs, time, interior_o, hf_row)
    if (
        config.interior_energetics.module == 'aragog'
        and getattr(config.outgas, 'trap_mode', None) == 'layers'
        and time > 0
    ):
        path = os.path.join(dirs['output'], 'data', format_subyear_time(time) + '_int.nc')
        try:
            st = os.stat(path)
        except OSError as exc:
            log.warning('Cannot record %s (%s). A resume skips missing snapshots.', path, exc)
            return
        interior_o.trap_snapshot = snapshot_identity(path, time, st)


def get_C_planet(hf_row: dict, config: Config, interior_o: Interior_t):
    """Compute the planet's principal moment of inertia (C_int) based on the interior structure.

    Parameters
    ----------
        hf_row : dict
            Dictionary of current runtime variables
        config : Config
            Model configuration.
        interior_o : Interior_t
            Interior object containing interior arrays
    """
    # Calculate the planet's principal moment of inertia (C_planet)
    # Assuming a spherically symmetric mass distribution, we can use the formula:
    # C = (8/3) * pi * integral_0^R (rho(r) * r^4 dr)
    # where rho(r) is the density profile and R is the radius of the planet.

    # Get the radial grid and density profile from the interior object
    arr_keys = ('density', 'radius')
    lov = {k: np.array(getattr(interior_o, k), copy=True, dtype=float) for k in arr_keys}
    core_density = hf_row.get('core_density', None)
    if core_density is None:
        core_density = config.interior_struct.core_density
        # Warn user
        log.warning(
            'core_density not found in hf_row; using config value: %.3e kg/m^3',
            core_density,
        )

    # Reverse arrays if using SPIDER
    #  Such that i=0 is at the CMB
    if config.interior_energetics.module == 'spider':
        for k in arr_keys:
            lov[k] = lov[k][::-1]

    # Include the core density as the innermost layer
    r_edges = np.concatenate(([0.0], lov['radius']))
    rho = np.concatenate(([core_density], lov['density']))

    r0 = r_edges[:-1]
    r1 = r_edges[1:]

    integral = np.sum(rho * (r1**5 - r0**5) / 5.0)

    C_planet = (8 * np.pi / 3.0) * integral

    # Store C_planet in the helpfile row for later use
    hf_row['C_int'] = C_planet

    # Check if C_planet is physically reasonable
    C_factor_planet = C_planet / (hf_row['M_int'] * hf_row['R_int'] ** 2)
    log.info(
        f'Computed C_planet: {C_planet:.3e} kg.m^2, C_factor_planet: {C_factor_planet:.3f}'
    )
