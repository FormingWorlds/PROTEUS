"""Store the trace-oxygen validation run and its resumed starts.

The full run uses ``earth_mass_run.toml`` of this folder (1 Earth mass, atmodeller,
``planet.fO2_source = "from_O_budget"``) to 5000 yr. The 6 resumed starts ``s0`` to ``s5`` copy
the full run up to row ``FIRST``, multiply its ``O_kg_total`` by ``1 + k KICK`` (``s0`` is the
control), and resume (``proteus start -r``) to 2640 yr. ``main`` stores ``COLUMNS`` of every
helpfile row of each case from row ``FIRST`` on (from row 0 for the full run), and the O escape
share that the DEBUG log gives for each row, in one compressed ``.npz`` with the PROTEUS commit
of each case and the config path.

Usage::

    python tools/verification/trace_oxygen/store_run.py RUN_DIR STARTS_DIR NPZ
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = (
    'Time',
    'O_kg_total',
    'fO2_shift_IW_derived',
    'P_surf',
    'H2_bar',
    'M_vol_atm',
    'esc_clamp_frac',
)
CASES = ('run', 's0', 's1', 's2', 's3', 's4', 's5')
CONFIG = 'tools/verification/trace_oxygen/earth_mass_run.toml'
FIRST = 133  # row the resumed starts begin from, the last row above outgas.mass_thresh
KICK = 1e-12  # relative change of O_kg_total per unit of k
SHARE = re.compile(r'Escape share of O: (\S+) kg')
COMMIT = re.compile(r'PROTEUS git hash\s+([0-9a-f]{40})')


def o_shares(log: Path, rows: int) -> np.ndarray:
    """O escape share logged for each helpfile row [kg]; NaN for the rows before the log starts.

    The log adds a row with 'Extending helpfile with new row'; the shares logged since the
    row before belong to that row.
    """
    groups, acc = [], 0.0
    for line in log.read_text().splitlines():
        m = SHARE.search(line)
        if m:
            acc += float(m[1])
        elif 'Extending helpfile with new row' in line:
            groups.append(acc)
            acc = 0.0
    out = np.full(rows, np.nan)
    out[rows - len(groups) :] = groups
    return out


def store(run_dir: Path, starts_dir: Path, npz: Path) -> None:
    """Write the ``.npz`` of the full run and the 6 starts."""
    from proteus.utils.coupler import read_helpfile_table

    arrays = {'config': np.array(CONFIG), 'first': np.array(FIRST), 'kick': np.array(KICK)}
    for case in CASES:
        d = run_dir if case == 'run' else starts_dir / case
        log = sorted(d.glob('proteus_[0-9][0-9].log'))[-1]  # a resume writes the next log
        hf = read_helpfile_table(d / 'runtime_helpfile.csv')
        share = o_shares(log, len(hf))
        start = 0 if case == 'run' else FIRST
        table = np.column_stack([hf[c].to_numpy(np.float64) for c in COLUMNS] + [share])
        arrays[case] = table[start:]
        arrays[f'{case}.commit'] = np.array(COMMIT.search(log.read_text())[1])
    np.savez_compressed(npz, **arrays)


def read_case(path, case: str) -> pd.DataFrame:
    """Read the rows of one case from the stored ``.npz``."""
    with np.load(path) as data:
        return pd.DataFrame(data[case], columns=[*COLUMNS, 'O_share'])


def read_meta(path) -> dict:
    """Read the config path, the first row of the starts, the kick and the commit of each case."""
    with np.load(path) as data:
        meta = {k: data[k].item() for k in ('config', 'first', 'kick')}
        meta['commits'] = {c: str(data[f'{c}.commit']) for c in CASES}
    return meta


def main(argv=None) -> None:
    """Command-line entry: store RUN_DIR and the starts in STARTS_DIR into NPZ."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('run_dir', type=Path)
    p.add_argument('starts_dir', type=Path)
    p.add_argument('npz', type=Path)
    a = p.parse_args(argv)
    store(a.run_dir, a.starts_dir, a.npz)


if __name__ == '__main__':
    main()
