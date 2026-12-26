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
column, and the initial melt mass fraction and the internal steps of each solve of Aragog.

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
    'gravity',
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
    r'integrating from (\S+) to (\S+) yr \(Phi_init=|EntropySolver: (\d+) internal steps'
)


def rows_digest(path: Path) -> str:
    """Hash the original bytes except for the wall clock and its tab separator."""
    digest = hashlib.sha256()
    rows = path.read_bytes().splitlines(keepends=True)
    header = rows[0].rstrip(b'\r\n').split(b'\t')
    skip = header.index(WALL_CLOCK.encode())
    for line in rows:
        body = line.rstrip(b'\r\n')
        fields = body.split(b'\t')
        if len(fields) != len(header):
            raise ValueError(f'Incomplete helpfile row in {path}')
        del fields[skip]
        digest.update(b'\t'.join(fields) + line[len(body) :])
    return digest.hexdigest()


def solver_steps(log: str, table: pd.DataFrame) -> np.ndarray:
    """Return 1 row per solve: melt mass fraction at its start [1] and its internal steps.

    A solve is matched to a helpfile interval by its times, which Aragog prints in years to
    3 significant digits. The fraction comes from the helpfile, which weights each cell by its
    mass, because the logged one is a mean over cells. Zero-duration initial evaluations have
    no step count. Incomplete logs and retries raise ValueError.
    """
    t = table['Time'].to_numpy()
    phi = table['Phi_global'].to_numpy()
    intervals = np.flatnonzero(np.diff(t) > 0)
    starts = []
    counts = []
    for start, stop, count in SOLVE.findall(log):
        if count:
            if len(starts) != len(counts) + 1 or int(count) == 0:
                raise ValueError('Unmatched or empty solve in Aragog log')
            counts.append(int(count))
        elif float(start) != 0.0 or float(stop) != 0.0:
            if len(starts) != len(counts):
                raise ValueError('Incomplete solve in Aragog log')
            starts.append((start, stop))
    # PROTEUS can advance the initial clock from 0 to 1 yr without a solve.
    if len(intervals) and t[intervals[0]] == 0 and t[intervals[0] + 1] == 1:
        intervals = intervals[1:]
    expected = [(f'{t[i]:.2e}', f'{t[i + 1]:.2e}') for i in intervals]
    if not counts or len(counts) != len(starts) or starts != expected:
        raise ValueError('Aragog solves do not match the helpfile intervals')
    return np.column_stack((phi[intervals], counts))


def store(runs_dir: Path, npz: Path) -> None:
    """Write the ``.npz`` of the 4 runs."""
    from proteus.utils.coupler import read_helpfile_table

    arrays = {'config': CONFIG, 'columns': COLUMNS}
    for case in CASES:
        run = runs_dir / case
        helpfile = run / 'runtime_helpfile.csv'
        table = read_helpfile_table(helpfile)
        arrays[case] = table.loc[:, list(COLUMNS)].to_numpy(dtype=float)
        arrays[f'{case}.digest'] = rows_digest(helpfile)
        log = (run / 'proteus_00.log').read_text()
        arrays[f'{case}.solves'] = solver_steps(log, table)
        for name, pattern in CODE.items():
            match = pattern.search(log)
            if match is None:
                raise ValueError(f'Missing {name} version in {run}/proteus_00.log')
            arrays[f'{case}.{name}'] = match[1]
    np.savez_compressed(npz, **arrays)


def read_case(path, case: str) -> pd.DataFrame:
    """Read the rows of one run from the stored ``.npz``."""
    with np.load(path) as data:
        return pd.DataFrame(data[case], columns=data['columns'])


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
    phi, time = run['Phi_global'].to_numpy(), run['Time'].to_numpy()
    if not np.all(np.isfinite(phi) & np.isfinite(time)):
        raise ValueError('The melt fraction and time must be finite')
    if phi.size and phi[0] == melt:
        return float(time[0])
    crossings = np.flatnonzero((phi[:-1] > melt) & (phi[1:] <= melt))
    if not crossings.size:
        raise ValueError(f'the run never falls to a melt fraction of {melt}')
    i = crossings[0]
    fraction = (phi[i] - melt) / (phi[i] - phi[i + 1])
    return float(time[i] + fraction * (time[i + 1] - time[i]))


def main(argv=None) -> None:
    """Command-line entry: store the runs in RUNS_DIR into NPZ."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('runs_dir', type=Path)
    p.add_argument('npz', type=Path)
    a = p.parse_args(argv)
    store(a.runs_dir, a.npz)


if __name__ == '__main__':
    main()
