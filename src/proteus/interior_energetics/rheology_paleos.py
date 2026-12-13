from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from proteus.utils.data import _PALEOS_2PHASE_FILES
from proteus.utils.helper import UpdateStatusfile, resolve_fwl_data_dir

log = logging.getLogger('fwl.' + __name__)

CACHE_ENV = 'PROTEUS_RHEOLOGY_CACHE_DIR'
CACHE_SUBDIR = Path('interior_lookup_tables') / 'rheology'


def _table_names(files) -> dict[str, str]:
    """Solid and liquid table of a file list, picked by their suffix."""
    names = {p: [f for f in files if f.endswith(f'_{p}.dat')] for p in ('solid', 'liquid')}
    if any(len(v) != 1 for v in names.values()):
        raise ValueError(f'Expected one solid and one liquid PALEOS table in {files}')
    return {p: v[0] for p, v in names.items()}


# The downloaded pair, so a renamed or re-released pair changes in one place
TABLE_NAMES = _table_names(_PALEOS_2PHASE_FILES)
# Column layout of the PALEOS tables with elastic moduli (PALEOS issue #11)
COLUMNS = (
    'P',
    'T',
    'rho',
    'u',
    's',
    'cp',
    'cv',
    'alpha',
    'nabla_ad',
    'phase',
    'K_T',
    'K_S',
    'mu',
)
# Fields the mush needs: density, adiabatic bulk modulus (tidal loading is fast compared
# with heat diffusion) and unrelaxed shear modulus
FIELDS = ('rho', 'K_S', 'mu')
# Arrays a cached grid must hold to be used
CACHE_KEYS = frozenset(FIELDS) | {'log_p', 'log_t'}
CACHE_VERSION = 1  # bump when the cached arrays change meaning
# Density exponent of mu/K_S beyond PALEOS' shear cutoff: the limit of an ionic (Coulomb)
# lattice in a degenerate electron gas, where mu ~ rho^(4/3) and K ~ rho^(5/3)
HIGH_P_SHEAR_EXPONENT = -1.0 / 3.0


def table_paths(dirs: dict | None = None) -> dict:
    """Paths of the PALEOS MgSiO3 solid and liquid tables in the FWL data directory."""
    from proteus.data import EOS_PALEOS_MGSIO3, dataset_dir

    try:
        root = dataset_dir(EOS_PALEOS_MGSIO3, data_root=resolve_fwl_data_dir())
    except KeyError:
        # the dataset key is unknown to the installed fwl-io manifest
        if dirs is not None:
            UpdateStatusfile(dirs, 21)  # interior model error
        raise
    return {phase: root / name for phase, name in TABLE_NAMES.items()}


def read_table(path: Path, dirs: dict | None = None) -> dict:
    """PALEOS table on its regular (log10 P, log10 T) grid; missing nodes are NaN.

    The ``P = 0`` slice that PALEOS prepends to its log grid is dropped. Raises
    ``ValueError`` for a table without the ``K_T K_S mu`` columns, after writing the
    interior error status when the run directories ``dirs`` are given.
    """
    import pandas as pd

    tab = pd.read_csv(path, sep=r'\s+', comment='#', header=None)
    # Tables released before the moduli were added have ten columns
    if tab.shape[1] != len(COLUMNS):
        if dirs is not None:
            UpdateStatusfile(dirs, 21)  # interior model error
        raise ValueError(
            f'{path} has {tab.shape[1]} columns, expected {len(COLUMNS)} '
            f'({" ".join(COLUMNS)}); PALEOS tables with elastic moduli are needed'
        )
    tab.columns = COLUMNS
    # log10(0) is undefined, and the P = 0 slice lies outside any planet interior
    tab = tab[tab['P'] > 0.0]
    lp, lt = np.log10(tab['P'].to_numpy(float)), np.log10(tab['T'].to_numpy(float))
    # Every node of one grid point is printed identically, so unique() recovers the axes.
    # PALEOS omits rows where the EOS fails, so the rows do not fill the grid: place each
    # row at its (i, j) node and leave the omitted nodes NaN.
    log_p, log_t = np.unique(lp), np.unique(lt)
    i, j = np.searchsorted(log_p, lp), np.searchsorted(log_t, lt)
    grid = {'log_p': log_p, 'log_t': log_t}
    for name in FIELDS:
        arr = np.full((log_p.size, log_t.size), np.nan)
        arr[i, j] = tab[name].to_numpy(float)
        grid[name] = arr
    return grid


def cache_dir() -> Path:
    """Cache directory: ``$PROTEUS_RHEOLOGY_CACHE_DIR`` or the FWL_DATA default."""
    env = os.environ.get(CACHE_ENV)
    return Path(env).expanduser() if env else resolve_fwl_data_dir() / CACHE_SUBDIR


def _file_identity(path: Path) -> str:
    # Path, size and modification time of the table: a replaced table (e.g. a new PALEOS
    # release) gets a new cache file instead of reusing the stale grid.
    st = os.stat(path)
    key = f'{os.path.realpath(path)}|{st.st_size}|{st.st_mtime_ns}|{CACHE_VERSION}'
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def cache_path(table: Path, directory: Path | None = None) -> Path:
    """Cache file of the grid parsed from ``table``."""
    directory = cache_dir() if directory is None else Path(directory)
    return directory / f'paleos_moduli_{Path(table).stem}_{_file_identity(table)}.npz'


def write_npz_atomic(path: Path, arrays: dict) -> None:
    """Write ``arrays`` to ``path`` via a temporary file; readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # A unique temporary file in the target directory: concurrent runs, also on other nodes
    # sharing FWL_DATA, never write the same file, and os.replace stays on one filesystem
    fd, tmp = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    # mkstemp creates the file readable by its owner only; give the cache file the mode a
    # plain open() would, so other users of a shared FWL_DATA can read it
    umask = os.umask(0)
    os.umask(umask)
    os.fchmod(fd, 0o666 & ~umask)
    try:
        with os.fdopen(fd, 'wb') as fh:
            np.savez_compressed(fh, **arrays)
        os.replace(tmp, path)  # atomic on POSIX
    finally:
        # after a failed write, do not leave the partial temporary file behind
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_table(path: Path, directory: Path | None = None, dirs: dict | None = None) -> dict:
    """Parsed grid of one table, from the cache or parsed and cached on a miss."""
    path = Path(path)
    if not path.is_file():
        if dirs is not None:
            UpdateStatusfile(dirs, 21)  # interior model error
        raise FileNotFoundError(f'PALEOS MgSiO3 table not found: {path}')
    cpath = cache_path(path, directory)
    if cpath.is_file():
        # A corrupt or incomplete cache is not fatal: parse the table again and overwrite it
        try:
            with np.load(cpath) as data:
                grid = {k: data[k] for k in data.files}
        except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile) as exc:
            log.warning('PALEOS moduli cache %s unreadable (%s); rebuilding', cpath, exc)
        else:
            if CACHE_KEYS <= grid.keys():
                return grid
            log.warning('PALEOS moduli cache %s is incomplete; rebuilding', cpath)
    # Parsing the 50-60 MB text table is much slower than loading the cached .npz
    log.info('Reading PALEOS moduli from %s', path)
    grid = read_table(path, dirs)
    try:
        write_npz_atomic(cpath, grid)
    except OSError as exc:
        # A cache directory without write access only costs the parse on the next run
        log.warning('Could not write the PALEOS moduli cache %s (%s)', cpath, exc)
    return grid


def extend_shear_to_high_pressure(grid: dict) -> tuple[dict, np.ndarray]:
    """Fill the high-pressure gap in mu with mu / K_S falling as rho^(-1/3); returns the
    grid and the mask of filled nodes.

    PALEOS sets the solid shear modulus to NaN beyond the maximum of its third-order
    finite-strain expansion (post-perovskite above about 3.9 TPa), while rho and K_S stay
    finite. Per temperature column, the run of NaN mu that reaches the high-pressure end of
    the table, with rho and K_S finite throughout, takes
    ``K_S * (mu / K_S)_last * (rho / rho_last)^(-1/3)`` from the last finite node. The
    ratio is continuous there, keeps falling slowly with compression, and never reaches
    zero; -1/3 is the limit of an ionic lattice in a degenerate electron gas. NaN mu on the
    hot side of a column (mechanically unstable superheated solid) never reaches the
    table's pressure edge and is left as it is.
    """
    mu, k_s, rho = grid['mu'], grid['K_S'], grid['rho']
    filled = np.zeros(mu.shape, bool)
    new_mu = mu.copy()
    for j in range(mu.shape[1]):
        fin = np.flatnonzero(np.isfinite(mu[:, j]))
        if fin.size == 0 or fin[-1] == mu.shape[0] - 1:
            continue  # no shear data in this column, or no gap at its high-P end
        k = fin[-1]
        tail = slice(k + 1, None)
        # only a gap that runs unbroken to the pressure edge with rho and K_S present
        if not (np.all(np.isfinite(k_s[tail, j])) and np.all(np.isfinite(rho[tail, j]))):
            continue
        ratio = (mu[k, j] / k_s[k, j]) * (rho[tail, j] / rho[k, j]) ** HIGH_P_SHEAR_EXPONENT
        new_mu[tail, j] = k_s[tail, j] * ratio
        filled[tail, j] = True
    return {**grid, 'mu': new_mu}, filled


class PhaseTable:
    """rho [kg/m3], K_S [Pa] and mu [Pa] of one phase, bilinear in (log10 P, log10 T)."""

    def __init__(self, grid: dict, dirs: dict | None = None):
        # mu beyond PALEOS' high-pressure cutoff, mu/K_S ~ rho^(-1/3) (in memory only; the
        # cache keeps the PALEOS values)
        grid, self._filled = extend_shear_to_high_pressure(grid)
        self._warned = False
        if self._filled.any():
            log.info(
                'PALEOS mu extended with mu/K_S ~ rho^(-1/3) to %d nodes above %.2g Pa',
                self._filled.sum(),
                10.0 ** grid['log_p'][np.flatnonzero(self._filled.any(axis=1))[0]],
            )
        ok = np.all([np.isfinite(grid[k]) for k in FIELDS], axis=0)
        has = ok.any(axis=1)
        if np.count_nonzero(has) < 2:
            if dirs is not None:
                UpdateStatusfile(dirs, 21)  # interior model error
            raise ValueError(
                'PALEOS table has no node with finite rho, K_S and mu in at least two '
                'pressure rows'
            )
        # Pressure rows without any valid node are dropped
        self._g = {**grid, 'log_p': grid['log_p'][has], **{k: grid[k][has] for k in FIELDS}}
        self._filled = self._filled[has]
        ok = ok[has]
        self.log_p, self.log_t = self._g['log_p'], self._g['log_t']
        # Temperature range per pressure row where all fields are finite
        first = ok.argmax(axis=1)
        last = ok.shape[1] - 1 - ok[:, ::-1].argmax(axis=1)
        self._lt_lo = (self.log_p, self.log_t[first])
        self._lt_hi = (self.log_p, self.log_t[last])

    def valid_log_t(self, pres) -> tuple:
        """Lower and upper log10 T [K] of the valid range at ``pres`` [Pa]."""
        lp = np.log10(np.asarray(pres, float))
        return np.interp(lp, *self._lt_lo), np.interp(lp, *self._lt_hi)

    def __call__(self, pres, temp) -> dict:
        """Properties at (P [Pa], T [K]); corners without data are dropped and the
        weights renormalised, so values next to a missing node stay finite."""
        # Pressures beyond the table edge take the edge value (no extrapolation)
        lp = np.clip(np.log10(np.asarray(pres, float)), self.log_p[0], self.log_p[-1])
        lt = np.log10(np.asarray(temp, float))
        lp, lt = np.broadcast_arrays(lp, lt)
        # Clamp T into the valid range of this pressure, then into the grid itself
        lo, hi = self.valid_log_t(10.0**lp)
        lt = np.clip(np.clip(lt, lo, hi), self.log_t[0], self.log_t[-1])

        # Lower-left node (i, j) of the enclosing cell and the fractional position in it
        i = np.clip(np.searchsorted(self.log_p, lp) - 1, 0, self.log_p.size - 2)
        j = np.clip(np.searchsorted(self.log_t, lt) - 1, 0, self.log_t.size - 2)
        wp = (lp - self.log_p[i]) / (self.log_p[i + 1] - self.log_p[i])
        wt = (lt - self.log_t[j]) / (self.log_t[j + 1] - self.log_t[j])

        # Warn once when a query leans on the extended shear modulus
        if not self._warned:
            near = np.zeros(lp.shape, bool)
            for di, dj in ((0, 0), (1, 0), (0, 1), (1, 1)):
                near |= self._filled[i + di, j + dj]
            if near.any():
                log.warning(
                    'Solid shear modulus above %.3g Pa extrapolated with mu/K_S ~ '
                    'rho^(-1/3) (beyond the PALEOS finite-strain range)',
                    10.0 ** float(lp[near].min()),
                )
                self._warned = True

        out = {}
        for key in FIELDS:
            grid = self._g[key]
            # Weighted sum over the four corners, skipping NaN corners; dividing by the
            # summed weight of the finite corners keeps the result an average of real data.
            num, den = np.zeros(lp.shape), np.zeros(lp.shape)
            for di, dj, w in ((0, 0, (1 - wp) * (1 - wt)), (1, 0, wp * (1 - wt)),
                              (0, 1, (1 - wp) * wt), (1, 1, wp * wt)):  # fmt: skip
                val = grid[i + di, j + dj]
                ok = np.isfinite(val)
                num += np.where(ok, w * np.where(ok, val, 0.0), 0.0)
                den += np.where(ok, w, 0.0)
            # All four corners missing: NaN, which the Nur model rejects downstream
            with np.errstate(invalid='ignore', divide='ignore'):
                out[key] = np.where(den > 0, num / den, np.nan)
        return out


class PaleosMush:
    """Solid and melt end members of the mush at the layer's own (P, T)."""

    def __init__(self, solid: dict, liquid: dict, dirs: dict | None = None):
        self.solid = PhaseTable(solid, dirs)
        self.liquid = PhaseTable(liquid, dirs)

    def endmembers(self, pres, temp, t_solid_max=None) -> dict:
        """``rho_sol, kappa_sol, mu_sol, rho_liq, kappa_liq, mu_liq`` per layer (SI units).

        ``t_solid_max`` [K], e.g. the liquidus, caps the temperature of the solid: no
        crystal exists above it, so a hotter layer takes the crystal at the cap. Values
        that are not finite and positive leave the layer uncapped.
        """
        # Both phases at the same (P, T): the crystals and the melt of a mush layer share
        # its pressure and temperature, inside the solid-liquid coexistence region.
        t_sol = np.asarray(temp, float)
        if t_solid_max is not None:
            cap = np.asarray(t_solid_max, float)
            with np.errstate(invalid='ignore'):
                cap = np.where(np.isfinite(cap) & (cap > 0.0), cap, np.inf)
            t_sol = np.minimum(t_sol, cap)
        s, m = self.solid(pres, t_sol), self.liquid(pres, temp)
        return {
            'rho_sol': s['rho'],
            'kappa_sol': s['K_S'],
            'mu_sol': s['mu'],
            'rho_liq': m['rho'],
            'kappa_liq': m['K_S'],
            'mu_liq': m['mu'],
        }


# Parsed end members per (solid table, liquid table, cache directory). A plain dict rather
# than functools.lru_cache, because the run directories passed along are not hashable.
_MUSH_CACHE: dict = {}


def load_mush(
    solid_path: Path,
    liquid_path: Path,
    directory: Path | None = None,
    dirs: dict | None = None,
) -> PaleosMush:
    """End members from the PALEOS solid and liquid tables (parsed once per process).

    ``dirs`` (the run directories) is only used to write the error status before a raise;
    it is not part of the cache key.
    """
    key = (str(solid_path), str(liquid_path), None if directory is None else str(directory))
    if key not in _MUSH_CACHE:
        # a failed load raises before this assignment, so a later call retries the tables
        _MUSH_CACHE[key] = PaleosMush(
            load_table(solid_path, directory, dirs),
            load_table(liquid_path, directory, dirs),
            dirs,
        )
    return _MUSH_CACHE[key]


def clear_mush_cache() -> None:
    """Forget the parsed end members, e.g. after the tables were replaced."""
    _MUSH_CACHE.clear()
