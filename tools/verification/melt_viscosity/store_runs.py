"""Store the coupled validation runs of the melt viscosity.

All 4 runs use ``earth_mass_run.toml`` of this folder (1 Earth mass, Aragog, AGNI, the layer
trapping scheme, down to 45 % melt) and differ only in ``[interior_energetics]``:

- ``main``: ``melt_log10visc = 2.0``, with a PROTEUS and an Aragog that have no
  ``melt_viscosity`` setting;
- ``constant``: ``melt_log10visc = 2.0`` (100 Pa s);
- ``thin``: ``melt_log10visc = -1.69897`` (0.02 Pa s);
- ``law``: ``melt_viscosity = "mgsio3"``.

``main`` stores ``COLUMNS`` of every helpfile row of each run in 1 compressed ``.npz``, with the
PROTEUS commit, the Aragog version, a SHA-256 of the whole helpfile without its wall-clock
column, and the melt fraction and the internal steps of each solve of Aragog.

Usage::

    python tools/verification/melt_viscosity/store_runs.py RUNS_DIR NPZ

``RUNS_DIR`` holds the output folder of each run under the names above.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = (
    'Time',
    'Phi_global',
    'T_magma',
    'T_surf',
    'F_atm',
    'P_surf',
    'boundary_layer_thickness',
    'H_kg_total',
    'H_kg_trapped',
    'runtime',
)
CASES = ('main', 'constant', 'thin', 'law')
CONFIG = 'tools/verification/melt_viscosity/earth_mass_run.toml'
WALL_CLOCK = 'runtime'  # the 1 helpfile column that differs between 2 runs of the same code
CODE = {
    'proteus': re.compile(r'PROTEUS git hash\s+([0-9a-f]{40})'),
    'aragog': re.compile(r'Interior module\s+aragog version (\S+)'),
}
SOLVE = re.compile(
    r'integrating from \S+ to \S+ yr \(Phi_init=([\d.]+)|EntropySolver: (\d+) internal steps'
)


def rows_digest(path: Path) -> str:
    """SHA-256 of the text of a helpfile without the wall-clock column."""
    rows = [line.split() for line in path.read_text().splitlines()]
    skip = rows[0].index(WALL_CLOCK)
    text = '\n'.join(' '.join(r[:skip] + r[skip + 1 :]) for r in rows)
    return hashlib.sha256(text.encode()).hexdigest()


def solver_steps(log: str) -> np.ndarray:
    """Melt fraction at the start and number of internal steps of each solve in the text ``log``."""
    solves, melt = [], None
    for start, steps in SOLVE.findall(log):
        if start:
            melt = float(start)
        else:
            solves.append((melt, float(steps)))
    return np.array(solves)


def store(runs_dir: Path, npz: Path) -> None:
    """Write the ``.npz`` of the 4 runs."""
    from proteus.utils.coupler import read_helpfile_table

    arrays = {'config': np.array(CONFIG)}
    for case in CASES:
        run = runs_dir / case
        helpfile = run / 'runtime_helpfile.csv'
        table = read_helpfile_table(helpfile)
        arrays[case] = np.column_stack([table[c].to_numpy(np.float64) for c in COLUMNS])
        arrays[f'{case}.digest'] = np.array(rows_digest(helpfile))
        log = (run / 'proteus_00.log').read_text()
        arrays[f'{case}.solves'] = solver_steps(log)
        for name, pattern in CODE.items():
            arrays[f'{case}.{name}'] = np.array(pattern.search(log)[1])
    np.savez_compressed(npz, **arrays)


def read_case(path, case: str) -> pd.DataFrame:
    """Read the rows of one run from the stored ``.npz``."""
    with np.load(path) as data:
        return pd.DataFrame(data[case], columns=[*COLUMNS])


def read_meta(path, key: str) -> dict[str, str]:
    """Read ``digest``, ``proteus`` or ``aragog`` of each run."""
    with np.load(path) as data:
        return {case: str(data[f'{case}.{key}']) for case in CASES}


def read_steps(path, high: float, low: float) -> dict[str, int]:
    """Internal steps of Aragog in each run, summed over the solves that start at a melt
    fraction from ``high`` down to ``low``."""
    with np.load(path) as data:
        solves = {case: data[f'{case}.solves'].T for case in CASES}
    return {
        case: int(steps[(melt <= high) & (melt >= low)].sum())
        for case, (melt, steps) in solves.items()
    }


def time_at_melt(run: pd.DataFrame, melt: float) -> float:
    """Model time [yr] at which the melt fraction of the mantle first falls to ``melt``."""
    after = int(np.argmax(run['Phi_global'].to_numpy() <= melt))
    if after == 0:
        raise ValueError(f'the run never falls to a melt fraction of {melt}')
    (t0, t1), (p0, p1) = (
        run[c].to_numpy()[after - 1 : after + 1] for c in ('Time', 'Phi_global')
    )
    return float(t0 + (t1 - t0) * (p0 - melt) / (p0 - p1))


def main(argv=None) -> None:
    """Command-line entry: store the runs in RUNS_DIR into NPZ."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('runs_dir', type=Path)
    p.add_argument('npz', type=Path)
    a = p.parse_args(argv)
    store(a.runs_dir, a.npz)


if __name__ == '__main__':
    main()
