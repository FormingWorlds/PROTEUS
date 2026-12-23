"""Store and measure the clear magma of the separation-flux validation runs.

Each case is one PROTEUS run in the folder of its name under the output directory, with a
snapshot on every row (``params.out.write_mod = 1``) and without the mixing flux
(``interior_energetics.trans_mixing = false``). The configurations are in this folder. The
``_cells`` runs take the separation flux from the melt fractions of the 2 cells of a face, the
``_face`` runs from the melt fraction at the face. ``main`` writes for every
``data/*_int.nc`` the time [yr], the pressure [Pa] and the entropy [J/kg/K] of the cells, the
temperature of the top cell [K] and the separation heat flux at the faces [W/m^2], with the 2
phase-boundary curves and the commits, into one compressed ``.npz`` (the cell and face arrays
in 32 bits, 2e-4 J/kg/K); ``steps`` measures a case
from it.

The bound of a step: separation gives nothing to a clear cell from below, and convection
carries heat only out of a cell with a higher entropy. So the entropy of a clear top cell ends a
step at or below the larger of 2 values: the liquidus entropy of the highest mush cell at the
end of the step, and the largest start entropy of the cells above that cell. The bound leaves
out internal heating and conduction from below, which add less than 0.003 J/kg/K to the top cell
in any step of these runs.

Usage::

    python tools/verification/separation_flux/clear_magma.py OUTPUT_DIR NPZ --proteus SHA --aragog-cells SHA --aragog-face SHA
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# case: description; the run folder has the name of the case. '_cells' runs take the flux from
# the melt fractions of both cells, '_face' runs at the melt fraction of the face.
CASES = {
    'oxidised_cells': '1 Earth mass, 10 oceans, IW+5, 0.737 au, continued from 84.5 kyr',
    'oxidised_face': '1 Earth mass, 10 oceans, IW+5, 0.737 au, continued from 84.5 kyr',
    'cold_cells': '1 Earth mass, 1 ocean, IW, 3.16 au',
    'cold_face': '1 Earth mass, 1 ocean, IW, 3.16 au',
}


def read_run(run: Path) -> dict[str, np.ndarray]:
    """Time [yr], cell pressure [Pa], cell entropy [J/kg/K], top temperature [K] and separation
    heat flux at the faces between 2 cells [W/m^2] of all interior snapshots of a run, in the
    order of time."""
    from netCDF4 import Dataset

    rows = []
    for path in (run / 'data').glob('*_int.nc'):
        with Dataset(path) as data:
            pressure, entropy, temp = (
                np.asarray(data[k][:], float) for k in ('pres_s', 'entropy_s', 'temp_s')
            )
            # The snapshot a run continues from holds no fluxes.
            flux = np.full(entropy.size + 1, np.nan)
            if 'Jgrav_b' in data.variables:
                flux = np.asarray(data['Jgrav_b'][:], float)
            rows.append(
                (float(data['time'][...]), pressure * 1e9, entropy, temp[-1], flux[1:-1])
            )
    keys = ('time', 'P', 'S', 'T_top', 'J')
    columns = zip(*sorted(rows, key=lambda row: row[0]), strict=True)
    return {key: np.array(column) for key, column in zip(keys, columns, strict=True)}


def read_curve(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Pressure [Pa] and entropy [J/kg/K] of a phase boundary in the SPIDER table layout."""
    scales = np.array(path.read_text().splitlines()[4].lstrip('# ').split(), float)
    return tuple((np.loadtxt(path) * scales).T)


def steps(path, case: str) -> pd.DataFrame:
    """Measure each step of a case at its end.

    Returns
    -------
    DataFrame
        ``time`` [yr]; ``T_top`` [K] and ``S_top`` [J/kg/K], the temperature and the entropy of
        the top cell; ``rise`` [J/kg/K], the change of ``S_top`` in the step; ``excess``
        [J/kg/K], ``S_top`` above its bound (NaN where the top is not clear or no mush lies below
        it); ``missing`` [W/m^2], the largest separation flux that takes melt out of a solid
        cell or crystals out of a clear one.
    """
    with np.load(path) as data:
        time, P, S, top, flux = (data[f'{case}.{k}'] for k in ('time', 'P', 'S', 'T_top', 'J'))
        solidus, liquidus = (
            np.interp(P, data['curve_P'], data[k]) for k in ('solidus', 'liquidus')
        )
    if not np.isfinite(flux[1:]).all():
        raise ValueError(f'the separation flux of {case} is not finite after its first state')
    melt = (S - solidus) / (liquidus - solidus)
    excess = np.full(len(time), np.nan)
    for i in range(1, len(time)):
        mush = np.flatnonzero(melt[i] < 1.0)
        if melt[i, -1] >= 1.0 and mush.size:
            k = mush[-1]
            excess[i] = S[i, -1] - max(liquidus[i, k], S[i - 1, k + 1 :].max())
    below, above = melt[:, :-1], melt[:, 1:]
    lacks = np.where(flux > 0, (below <= 0) | (above >= 1), (above <= 0) | (below >= 1))
    frame = pd.DataFrame({'time': time, 'T_top': top, 'S_top': S[:, -1], 'excess': excess})
    frame['rise'] = frame.S_top.diff()
    frame['missing'] = np.where(lacks, np.abs(flux), 0.0).max(axis=1)
    return frame.iloc[1:].reset_index(drop=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('output', type=Path, help='folder that holds the run folders')
    ap.add_argument('npz', type=Path)
    ap.add_argument('--proteus', required=True, help='PROTEUS commit of the runs')
    ap.add_argument('--aragog-cells', required=True, help='aragog commit of the _cells runs')
    ap.add_argument('--aragog-face', required=True, help='aragog commit of the _face runs')
    a = ap.parse_args(argv)
    arrays = {
        'source': np.array(
            f'PROTEUS commit {a.proteus}, aragog commit {a.aragog_cells} (_cells) and '
            f'{a.aragog_face} (_face)'
        )
    }
    tables = a.output / next(iter(CASES)) / 'data' / 'spider_eos'
    for name in ('solidus', 'liquidus'):
        arrays['curve_P'], arrays[name] = read_curve(tables / f'{name}_P-S.dat')
    for case in CASES:
        for key, value in read_run(a.output / case).items():
            arrays[f'{case}.{key}'] = value.astype('f4') if value.ndim > 1 else value
    a.npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.npz, **arrays)
    for case in CASES:
        found = steps(a.npz, case)
        print(
            f'{case}: {len(found)} steps to {found.time.iloc[-1]:.0f} yr, '
            f'{found.excess.notna().sum()} with a clear top over a mush, largest excess '
            f'{found.excess.max():+.3f} J/kg/K, largest flux of a missing phase '
            f'{found.missing.max():.4g} W/m2'
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
