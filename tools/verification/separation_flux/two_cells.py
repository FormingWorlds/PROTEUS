"""Store the states and the EOS tables of the 2-cell check of the separation flux.

The 2 states come from a PROTEUS run of 1 Earth mass with 1 ocean of water at IW and 3.16 au, with
the flux at the melt fraction of the face: the snapshots at 39,392 and 39,655 yr. In both a mush at melt fraction 0.8 lies below
a cell at melt fraction 0.91, at basic node 77 of the Aragog mesh. ``main`` writes into one
compressed ``.npz``:

- ``states``: one row per state with the time [yr], the pressure [Pa] and the gravity [m/s^2] at
  the node, and the pressure [Pa] and the entropy [J/kg/K] of the cell below and above;
- ``<table>.P``, ``.S`` and ``.values`` [SI]: the part of each entropy table around the 2 cells;
- ``solidus.P``, ``.S``, ``liquidus.P``, ``.S``: the phase boundaries over the same pressures.

Usage::

    python tools/verification/separation_flux/two_cells.py RUN_DATA_DIR TABLE_DIR NPZ
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from aragog.eos.entropy import _load_spider_phase_boundary, _load_spider_ps_table

SNAPSHOTS = ('39392p241', '39655p384')  # the time of each state in the names of its files
NODE = 77
P_RANGE = (2.2e9, 3.95e9)  # Pa; holds the node and both cells of the 2 states
TABLES = [
    f'{quantity}_{phase}'
    for quantity in ('temperature', 'density', 'heat_capacity', 'adiabat_temp_grad')
    for phase in ('solid', 'melt')
]


def read_state(data_dir: Path, name: str) -> list[float]:
    """Row of ``states`` of one interior snapshot. The pressure and the gravity of the node come
    from the structure profile whose first and last radius match the mesh to 1 m. No match, or
    matches that differ by more than 1e-6 at the node, raise."""
    from netCDF4 import Dataset

    with Dataset(data_dir / f'{name}_int.nc') as data:
        time = float(data['time'][...])
        radius = np.asarray(data['radius_b'][:], float) * 1e3
        pressure = np.asarray(data['pres_s'][:], float) * 1e9
        entropy = np.asarray(data['entropy_s'][:], float)
    nodes = []
    for path in data_dir.glob('*_zalmoxis.dat'):
        profile = np.loadtxt(path)
        profile = profile[np.argsort(profile[:, 0])]
        if np.abs(profile[[0, -1], 0] - radius[[0, -1]]).max() <= 1.0:
            columns = (np.abs(profile[:, k]) for k in (1, 3))
            nodes.append([np.interp(radius[NODE], profile[:, 0], c) for c in columns])
    if not nodes or not np.allclose(nodes, nodes[0], rtol=1e-6, atol=0.0):
        raise ValueError(
            f'{len(nodes)} structure profiles match the mesh of {name}, or they differ'
        )
    return [time, *nodes[0], *pressure[NODE - 1 : NODE + 1], *entropy[NODE - 1 : NODE + 1]]


def window(grid: np.ndarray, low: float, high: float) -> slice:
    """Points of a rising ``grid`` in [low, high] and 1 more on each side."""
    first, last = np.searchsorted(grid, low), np.searchsorted(grid, high, side='right')
    return slice(max(first - 1, 0), last + 1)


def cut_tables(folder: Path) -> dict[str, np.ndarray]:
    """The part of the tables that the law reads: the solid along the solidus, the melt along
    the liquidus."""
    arrays = {}
    for phase, name in (('solid', 'solidus'), ('melt', 'liquidus')):
        curve = _load_spider_phase_boundary(folder / f'{name}_P-S.dat')
        part = window(curve['P'], *P_RANGE)
        arrays |= {f'{name}.{k}': curve[k][part] for k in 'PS'}
        for table in (t for t in TABLES if t.endswith(phase)):
            full = _load_spider_ps_table(folder / f'{table}.dat')
            rows = window(full['P'], *P_RANGE)
            on_curve = np.interp(full['P'][rows], curve['P'], curve['S'])
            columns = window(full['S'], on_curve.min(), on_curve.max())
            arrays |= {
                f'{table}.P': full['P'][rows],
                f'{table}.S': full['S'][columns],
                f'{table}.values': full['values'][rows, columns],
            }
    return arrays


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('run_data', type=Path, help='data folder of the PROTEUS run')
    ap.add_argument('tables', type=Path, help='pressure-entropy tables of the run')
    ap.add_argument('npz', type=Path)
    a = ap.parse_args(argv)
    states = [read_state(a.run_data, name) for name in SNAPSHOTS]
    a.npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.npz, states=np.array(states), **cut_tables(a.tables))
    print(np.array(states))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
