from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from numpy.typing import NDArray
from scipy.fft import fft, fftshift

log = logging.getLogger('fwl.' + __name__)


def nextpow2_int(x):
    """Return the integer p such that 2^p >= x.

    Attributes
    ----------
    x : int
        Input value.

    Returns
    -------
    p : int
        The smallest integer p such that 2^p >= x.
    """
    return int(np.ceil(np.log2(x))) if x > 0 else 0


def _bracketed_kepler(M, e):
    """Solve for eccentric anomaly in radians on the monotone half orbit.

    Obliqua's kepler_safe bracket follows from 0 <= E - M = e sin(E) <= e
    between periapsis and apoapsis. Reflect the second half about apoapsis.
    """
    M = np.mod(M, 2 * np.pi)
    reflect = M > np.pi
    M = np.where(reflect, 2 * np.pi - M, M)
    lo, hi = M, np.minimum(np.pi, M + e)
    E = hi
    for _ in range(200):
        f = E - e * np.sin(E) - M
        hi = np.where(f > 0, E, hi)
        lo = np.where(f <= 0, E, lo)
        trial = E - f / (1 - e * np.cos(E))
        trial = np.where((lo < trial) & (trial < hi), trial, (lo + hi) / 2)
        done = (f == 0) | (
            abs(trial - E) <= 4 * np.finfo(float).eps * np.maximum(1, abs(trial))
        )
        E = np.where(f == 0, E, trial)
        if done.all():
            return np.mod(np.where(reflect, 2 * np.pi - E, E), 2 * np.pi)
        lo, hi = np.where(done, E, lo), np.where(done, E, hi)
    raise ArithmeticError(f'Kepler iteration failed at eccentricity {e}')


def kepler_newton(M, e):
    """
    Solve Kepler's equation E - e*sin(E) = M using Newton iteration.
    Above e = 0.9, bisect the bracket if a Newton step leaves it.

    Attributes
    ----------
    M : array_like
        Mean anomaly in radians.
    e : float
        Orbital eccentricity (0 <= e < 1).

    Returns
    -------
    E : ndarray
        Eccentric anomaly in radians, same shape as M.
    """
    if not 0 <= e < 1:
        raise ValueError(f'Invalid elliptic eccentricity {e}')
    if not np.all(np.isfinite(M)):
        raise ValueError('Mean anomaly must be finite')
    if e > 0.9:
        return _bracketed_kepler(M, e)

    M = np.array(M, dtype=float)
    E = np.copy(M)

    # Danby-style improved initial guess
    if e > 0:
        E = M + (e * np.sin(M)) / (1 - np.sin(M + e) + np.sin(M))

    # Newton iterations
    for _ in range(10):
        f = E - e * np.sin(E) - M
        fp = 1 - e * np.cos(E)
        dE = -f / fp
        E += dE
        if np.max(np.abs(dE), initial=0.0) < 1e-13:
            break

    return np.mod(E, 2 * np.pi)


def _resolved_spectrum(n, m, e, minimum=0):
    """Resolve the periapsis passage with Obliqua's spectral energy criterion.

    The passage time in units of orbital period scales as (1-e)**1.5.
    The half-angle identity gives 1 - cos(E) without cancellation. The
    real and imaginary parts of phase are cos(v) and sin(v) at true anomaly v.
    The signal at negative mean anomaly is the complex conjugate at positive M.
    """
    if not 0 <= e < 1:
        raise ValueError(f'Invalid elliptic eccentricity {e}')
    power = nextpow2_int(max(4096, minimum, 64 / (1 - e) ** 1.5))
    for exponent in range(power, 27):
        N = 2**exponent
        E = kepler_newton(np.arange(N // 2 + 1) * (2 * np.pi / N), e)
        one_minus_cos = 2 * np.sin(E / 2) ** 2
        radius = (1 - e) + e * one_minus_cos
        phase = ((1 - e) - one_minus_cos + 1j * np.sqrt((1 - e) * (1 + e)) * np.sin(E)) / radius
        signal = radius**n * phase**m
        X = fftshift(fft(np.r_[signal, signal[-2:0:-1].conj()])).real / N
        k = np.arange(-N // 2, N // 2)
        energy = X**2
        if energy[abs(k) > N // 4].sum() <= 1e-13 * energy.sum():
            return k, X
    raise ArithmeticError(f'Unresolved Hansen spectrum at eccentricity {e}')


def hansen_fft(n, m, e, kmin, kmax, N=None):
    """Compute Hansen coefficients X_k^{n,m}(e) using FFT on mean anomaly.

    Attributes
    ----------
    n : int
        Degree of the Hansen coefficient.
    m : int
        Order of the Hansen coefficient.
    e : float
        Orbital eccentricity (0 <= e < 1).
    kmin : int
        Minimum k value for which to compute the coefficient.
    kmax : int
        Maximum k value for which to compute the coefficient.
    N : int, optional
        Number of Fourier samples. Above 0.9 this is a minimum. The
        spectral energy criterion determines the final sample count.

    Returns
    -------
    k : ndarray
        Array of k values from kmin to kmax.
    Xkm : ndarray
        Corresponding Hansen coefficients X_k^{n,m}(e).
    """
    if not 0 <= e < 1:
        raise ValueError(f'Invalid elliptic eccentricity {e}')
    if e > 0.9:
        minimum = max(N or 0, 4 * abs(kmin), 4 * abs(kmax))
        k, X = _resolved_spectrum(n, m, e, minimum)
        window = slice(kmin - k[0], kmax - k[0] + 1)
        return k[window], X[window]

    # Choose FFT size adaptively
    if N is None:
        width = max(64, 4 * (kmax - kmin + 1))
        target = width * max(8, int(np.ceil(16 / (1 - e + np.finfo(float).eps))))
        p = max(12, int(np.ceil(np.log2(target))))
        N = 2**p
    else:
        p = nextpow2_int(N)
        N = 2**p

    # Mean anomaly grid
    M = np.arange(N) * (2 * np.pi / N)

    # Solve Kepler
    E = kepler_newton(M, e)

    ce = np.cos(E)
    se = np.sin(E)
    r_over_a = 1 - e * ce
    v = np.arctan2(np.sqrt(1 - e**2) * se, ce - e)  # true anomaly

    # Hansen integrand
    f = (r_over_a**n) * np.exp(1j * m * v)

    # FFT, normalized like Python’s fft(f)/N
    F = fftshift(fft(f.astype(complex))) / N

    k_all = np.arange(-N // 2, N // 2)
    mask = (k_all >= kmin) & (k_all <= kmax)

    k = k_all[mask]
    Zk = F[mask]
    Xkm = np.real(Zk)

    return k, Xkm


@dataclass
class _HansenTable:
    """Tabulated Hansen coefficients X_k^{n,m}(e), n fixed, over an
    eccentricity grid and a fixed [kmin, kmax] window, for fast linear
    interpolation. Only the default table can grow on demand."""

    e_grid: NDArray[np.floating]
    kmin: int
    kmax: int
    n_deg: int
    values: Dict[int, NDArray[np.floating]]  # m -> array[len(e_grid), kmax-kmin+1]
    expandable: bool = False


@dataclass
class _KRangeTable:
    """Tabulated eccentricity-appropriate [kmin, kmax] window. Built once by
    init_k_range_table(); never rebuilt except via force=True."""

    e_grid: NDArray[np.floating]
    kmin: NDArray[np.integer]
    kmax: NDArray[np.integer]
    by_order: dict[int, NDArray[np.integer]] | None = None


_hansen_table: Optional[_HansenTable] = None
_k_range_table: Optional[_KRangeTable] = None

# Include the upper endpoint beyond the last regular node at 0.898.
_DEFAULT_E_GRID = np.concatenate(
    [np.arange(0.0, 0.1, 0.002), np.arange(0.1, 0.9, 0.003), [0.9]]
)
HANSEN_LIMIT = 0.95


def _extension_grid():
    """Include each hundredth and reduce 1-e by at most 0.5 percent per interval."""
    bands = []
    for i in range(90, round(100 * HANSEN_LIMIT)):
        a, b = i / 100, (i + 1) / 100
        steps = int(np.ceil(np.log((1 - b) / (1 - a)) / np.log(0.995)))
        band = 1 - np.geomspace(1 - a, 1 - b, steps + 1)[1:]
        band[-1] = b
        bands.append(band)
    return np.concatenate(bands)


_EXTENSION = _extension_grid()
_FULL_GRID = np.r_[_DEFAULT_E_GRID, _EXTENSION]
_DEFAULT_K_BOUNDARIES = np.r_[_DEFAULT_E_GRID.round(3), _EXTENSION]


class HansenRangeError(ValueError):
    """The eccentricity or a requested harmonic lies outside the Hansen table."""


class HansenEccentricityError(HansenRangeError):
    """The eccentricity lies outside the active table."""


class HansenResponseError(HansenRangeError):
    """The trial needs harmonics outside the current tidal response."""


def _eccentricity_grid(nodes):
    """Require one or more increasing elliptic eccentricities."""
    grid = np.asarray(nodes, dtype=float)
    if (
        grid.ndim != 1
        or not grid.size
        or not 0 <= grid[0] <= grid[-1] <= HANSEN_LIMIT
        or not np.all(np.diff(grid) > 0)
    ):
        raise ValueError('Invalid Hansen eccentricity grid')
    return grid


def check_hansen_eccentricity(e: float, grid: NDArray[np.floating] = _FULL_GRID) -> None:
    """Require a dimensionless eccentricity inside the closed interval of the grid."""
    if not grid[0] <= e <= grid[-1]:
        raise HansenEccentricityError(
            f'eccentricity {e} outside Hansen grid [{grid[0]}, {grid[-1]}] (Hansen limit {grid[-1]})'
        )


def _select_k_range(
    e: float, threshold: float = 0.001, k_search_max: int = 500, pad: int = 2, orders=(0, 2)
) -> tuple[int, int]:
    """Pad the union of harmonic ranges above the amplitude threshold for the selected orders."""
    lo_all, hi_all = [], []
    for m in orders:
        if e > 0.9:
            k, X = _resolved_spectrum(-3, m, e)
        else:
            k, X = hansen_fft(-3, m, e, -k_search_max, k_search_max)
        above = k[np.abs(X) >= threshold]
        if len(above) == 0:
            lo_all.append(-2)
            hi_all.append(4)
        else:
            lo_all.append(above.min())
            hi_all.append(above.max())
    kmin = min(min(lo_all), -2) - pad
    kmax = max(max(hi_all), 4) + pad
    return int(kmin), int(kmax)


def init_k_range_table(
    e_grid: Optional[NDArray[np.floating]] = None, force: bool = False
) -> None:
    """Build the eccentricity -> [kmin, kmax] lookup table once.

    Safe to call more than once: a no-op unless `force=True`, so callers
    don't need to track whether this has already run.
    """
    global _k_range_table
    if _k_range_table is not None and not force:
        return

    e_grid = _FULL_GRID if e_grid is None else _eccentricity_grid(e_grid)
    bounds = {m: np.empty((len(e_grid), 2), dtype=int) for m in (0, 2)}
    for i, e in enumerate(e_grid):
        for m in bounds:
            bounds[m][i] = _select_k_range(e, orders=(m,))
    kmins = np.minimum(bounds[0][:, 0], bounds[2][:, 0])
    kmaxs = np.maximum(bounds[0][:, 1], bounds[2][:, 1])
    _k_range_table = _KRangeTable(e_grid, kmins, kmaxs, bounds)
    log.info(
        f'k-range table built: {len(e_grid)} grid points'
        f'(e in [{e_grid.min():.3f}, {e_grid.max():.3f}], '
        f'n_modes in [{(kmaxs - kmins + 1).min()}, {(kmaxs - kmins + 1).max()}])'
    )


def kmin_kmax_for_e(e: float) -> tuple[int, int]:
    """Return the inclusive harmonic range for dimensionless eccentricity e.

    At a grid point use its own range. Between points include both ranges
    because a harmonic can exceed the cutoff before the next grid point.
    """
    table, left, right = _bracket(e)
    return (
        int(min(table.kmin[left], table.kmin[right])),
        int(max(table.kmax[left], table.kmax[right])),
    )


def _bracket(e):
    """Select the grid point or the two neighbours around eccentricity e."""
    if _k_range_table is None:
        init_k_range_table()
    table = _k_range_table
    check_hansen_eccentricity(e, table.e_grid)
    nodes = _DEFAULT_K_BOUNDARIES if table.e_grid is _FULL_GRID else table.e_grid
    right = np.searchsorted(nodes, e)
    return table, right if nodes[right] == e else right - 1, right


def response_covers(e, modes, orders, checked=None):
    """Check each active order of a high-eccentricity Obliqua response.

    The degree-two tide uses the positive half of order zero and its
    reflection. Order two has independent negative and positive limits.
    """
    table, left, right = _bracket(e)
    # A spectrum is constant during one solve, including the Jacobian probes.
    bracket = (left, right)
    if checked is not None and bracket in checked:
        return True
    if modes.dtype.kind not in 'iu':
        return False
    for m in orders:
        if m not in (0, 2):
            continue
        if table.by_order is None:
            low, high = kmin_kmax_for_e(e)
        else:
            limits = table.by_order[m]
            low = min(limits[left, 0], limits[right, 0])
            high = max(limits[left, 1], limits[right, 1])
        if m == 0:
            low = 0
        k = modes[(modes[:, 0] == 2) & (modes[:, 1] == m), 2]
        if np.unique(k[(k >= low) & (k <= high)]).size != high - low + 1:
            return False
    if checked is not None:
        checked.add(bracket)
    return True


def response_bounds():
    """Return the common eccentricity interval of the active tables."""
    low, high = 0.0, HANSEN_LIMIT
    for table in (_k_range_table, _hansen_table):
        if table is None or (table is _hansen_table and table.expandable):
            continue
        low = max(low, table.e_grid[0])
        high = min(high, table.e_grid[-1])
    return low, high


def snapshot_k_limits():
    """Restrict the saved harmonic range to the active coefficient table."""
    low, high = default_k_limits()
    if _hansen_table is None or _hansen_table.expandable:
        return low, high
    return max(low, _hansen_table.kmin), min(high, _hansen_table.kmax)


def padded_k_range_for_evection(
    e_now: float,
    de_dt_yr: float,
    dt_next_yr: float,
    padding_factor: float = 1.0,
    e_cap: float | None = None,
) -> tuple[int, int]:
    """Select modes for the forecast eccentricity, with an optional explicit cap.

    The rate is per year and the step is in years. The forecast selects
    harmonics up to the grid edge. An explicit cap cannot exclude the
    current orbit.
    """
    init_k_range_table()
    grid = _k_range_table.e_grid
    check_hansen_eccentricity(e_now, grid)
    if padding_factor == 0:
        return kmin_kmax_for_e(e_now)
    e_pad = e_now + abs(padding_factor * de_dt_yr) * max(dt_next_yr, 0.0)
    if e_cap is not None:
        e_pad = min(e_pad, max(e_now, e_cap))
    return kmin_kmax_for_e(min(e_pad, grid[-1]))


def default_k_limits(*, base=False) -> tuple[int, int]:
    """Cover both signs of every selected harmonic for the order-zero tide."""
    init_k_range_table()
    table = _k_range_table
    stop = len(_DEFAULT_E_GRID) if base and table.e_grid is _FULL_GRID else None
    limit = max(-int(table.kmin[:stop].min()), int(table.kmax[:stop].max()))
    return -limit, limit


def init_hansen_table(
    e_grid: Optional[NDArray[np.floating]] = None,
    kmin: Optional[int] = None,
    kmax: Optional[int] = None,
    n_deg: int = 2,
    force: bool = False,
) -> None:
    """Build the Hansen-coefficient value table once, over `e_grid` and
    [kmin, kmax].

    Safe to call more than once: a no-op unless `force=True`. If kmin/kmax
    are not given, they are derived from the k-range table's own realized
    bounds (building it first if needed) -- this keeps the two tables
    consistent by construction rather than by a hand-picked guess.
    """
    global _hansen_table
    if _hansen_table is not None and not force:
        return

    expandable = e_grid is None and kmin is None and kmax is None
    if e_grid is not None:
        e_grid = _eccentricity_grid(e_grid)
    if kmin is None or kmax is None:
        low, high = default_k_limits(base=expandable)
        kmin = low if kmin is None else kmin
        kmax = high if kmax is None else kmax

    if e_grid is None:
        e_grid = _DEFAULT_E_GRID
        if _k_range_table is not None and _k_range_table.e_grid is not _FULL_GRID:
            expandable = False
            e_grid = _k_range_table.e_grid
    if kmin > kmax:
        raise ValueError(f'Invalid Hansen harmonic interval [{kmin}, {kmax}]')
    n_k = kmax - kmin + 1
    values = {m: np.zeros((len(e_grid), n_k)) for m in range(-n_deg, n_deg + 1)}

    for i, e in enumerate(e_grid):
        for m in range(-n_deg, n_deg + 1):
            _, X = hansen_fft(-(n_deg + 1), m, e, kmin, kmax)
            values[m][i, :] = X
    _hansen_table = _HansenTable(
        e_grid=e_grid, kmin=kmin, kmax=kmax, n_deg=n_deg, values=values, expandable=expandable
    )
    log.info(
        f'Hansen table built: {len(e_grid)} e-points x {n_k} k-modes x '
        f'{2 * n_deg + 1} m-branches'
    )


def _extend_table(table, low, high):
    """Fill the wider window once and preserve all coefficients in the overlap."""
    grid = np.r_[table.e_grid, _EXTENSION]
    values = {}
    for m, old in table.values.items():
        data = np.empty((len(grid), high - low + 1))
        for i, e in enumerate(grid):
            k, X = _resolved_spectrum(-(table.n_deg + 1), m, e, 4 * high)
            data[i] = X[low - k[0] : high - k[0] + 1]
        data[: len(old), table.kmin - low : table.kmax - low + 1] = old
        values[m] = data
    return _HansenTable(grid, low, high, table.n_deg, values)


def _near_circular(offset, w, node):
    """Scale coefficients from the first node down to a circular orbit.

    At degree 2, which PROTEUS uses, a coefficient grows as e^|k-m| from zero,
    or as 1 + O(e^2) for k = m. A straight line would make the e^2 harmonics
    too large by 1/w. The modes k = 0 of orders -2 and 2 vanish at every e
    and stay at round-off. Another degree can start at a higher power: at
    degree 3 the mode m = 2, k = 1 starts as e^3/2.

    Parameters
    ----------
    offset : ndarray
        Harmonic index minus order, k - m.
    w : float
        Eccentricity divided by that of the first node, 0 <= w < 1.
    node : ndarray
        Dimensionless coefficients at the first node.
    """
    circular = offset == 0
    power = np.where(circular, 2, np.abs(offset))
    return circular + (node - circular) * w**power


def get_all_m_hansen(e: float, n_deg: int, kmin: int, kmax: int):
    """Interpolate dimensionless Hansen coefficients over the inclusive harmonic range.

    Between nodes the interpolation is linear. Below the first node after a
    circular orbit each coefficient follows its leading power of e at degree 2.

    For tidal degree 2 (Hansen superscript n = -(2+1) = -3), the table
    contains orders -2 through 2. A high eccentricity or a wide forecast
    extends the default table once. Explicit grids and bounds stay fixed.

    Returns
    -------
    k_range : ndarray
        Array of k values from kmin to kmax.
    results : dict
        Each order maps to coefficients with Hansen superscript -(n_deg + 1).

    Raises
    ------
    HansenRangeError
        If the eccentricity or the requested harmonic window lies outside the table.
    """
    global _hansen_table
    if _hansen_table is None:
        check_hansen_eccentricity(e)
        init_hansen_table(n_deg=n_deg)
    table = _hansen_table
    if table.expandable and (e > table.e_grid[-1] or kmin < table.kmin or kmax > table.kmax):
        check_hansen_eccentricity(e)
        low, high = default_k_limits()
        if low <= kmin <= kmax <= high:
            _hansen_table = table = _extend_table(table, low, high)

    if not table.kmin <= kmin <= kmax <= table.kmax:
        raise HansenRangeError(
            f'Invalid k range [{kmin}, {kmax}] for Hansen table [{table.kmin}, {table.kmax}]'
        )

    check_hansen_eccentricity(e, table.e_grid)
    lo, hi = kmin - table.kmin, kmax - table.kmin + 1
    k_range = np.arange(kmin, kmax + 1)
    if len(table.e_grid) == 1:
        return k_range, {m: v[0, lo:hi].copy() for m, v in table.values.items()}
    idx = np.searchsorted(table.e_grid, e, side='right') - 1
    idx = min(max(idx, 0), len(table.e_grid) - 2)
    e0, e1 = table.e_grid[idx], table.e_grid[idx + 1]
    w = 0.0 if e1 == e0 else (e - e0) / (e1 - e0)

    if e0 == 0 and w < 1:
        return k_range, {
            m: _near_circular(k_range - m, w, values[1, lo:hi])
            for m, values in table.values.items()
        }
    results = {
        m: (1.0 - w) * values[idx, lo:hi] + w * values[idx + 1, lo:hi]
        for m, values in table.values.items()
    }
    return k_range, results


def check_tidal_response(e: float, spectra, orbit) -> None:
    """Require an Obliqua response to cover the harmonics at a high eccentricity.

    The eccentricity e (dimensionless) belongs to the orbit that the response
    forces. Each entry in spectra pairs one body's modes with its checked grid
    intervals. The check applies above e = 0.9, where the table extends
    past its default grid.
    """
    if 0.9 < e <= HANSEN_LIMIT and orbit.module == 'obliqua':
        check_hansen_eccentricity(e, response_bounds())
        if not all(
            response_covers(e, modes, orbit.obliqua.m, checked) for modes, checked in spectra
        ):
            raise HansenResponseError(f'Incomplete tidal response at eccentricity {e}')


def hansen_for_response(e: float, kmin: int, kmax: int, spectra, orbit):
    """Check the supplied harmonics before the order-zero mirror fills the negative side.

    Returns the degree-two coefficients of ``get_all_m_hansen``.
    """
    check_tidal_response(e, spectra, orbit)
    return get_all_m_hansen(e, 2, kmin, kmax)
