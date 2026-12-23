"""Store and measure the clear magma of the separation-flux validation runs.

Each case is one PROTEUS run in the folder of its name under the output directory, with a
snapshot on every row (``params.out.write_mod = 1``) and without the mixing flux
(``interior_energetics.trans_mixing = false``). The configurations are in this folder. The
``_cells`` runs take the separation flux from the melt fractions of the 2 cells of a face, the
``_face`` runs from the melt fraction at the face. ``main`` writes for every
``data/*_int.nc`` the time [yr], the pressure [Pa] and the entropy [J/kg/K] of the cells, the
temperature of the top cell [K] and the separation heat flux at the faces [W/m^2], with the 2
phase-boundary curves and the commits, into one compressed ``.npz`` (the cell and face arrays
in 32 bits, 2e-4 J/kg/K). ``steps`` measures a case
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

# Name of a case and of its run folder; the configurations are oxidised.toml and cold.toml.
CASES = ('oxidised_cells', 'oxidised_face', 'cold_cells', 'cold_face')


def read_run(run: Path) -> dict[str, np.ndarray]:
    """Time [yr], cell pressure [Pa], cell entropy [J/kg/K], melt fraction of the solver, top
    temperature [K] and separation heat flux at the faces between 2 cells [W/m^2] of all interior
    snapshots of a run, in the order of time. The flux of a snapshot without fluxes (the one a run
    continues from) is NaN; a flux through the core or the surface raises."""
    from netCDF4 import Dataset

    rows = []
    for path in (run / 'data').glob('*_int.nc'):
        with Dataset(path) as data:

            def read(name):
                return np.ma.filled(data[name][:].astype(float), np.nan)

            pressure, entropy, melt = read('pres_s') * 1e9, read('entropy_s'), read('phi_s')
            if 'Jgrav_b' in data.variables:
                flux = read('Jgrav_b')
                if flux[0] != 0.0 or flux[-1] != 0.0:
                    raise ValueError(f'separation flux through a wall in {path}')
            else:
                flux = np.full(entropy.size + 1, np.nan)
            top = read('temp_s')[-1]
            rows.append((float(data['time'][...]), pressure, entropy, melt, top, flux[1:-1]))
    keys = ('time', 'P', 'S', 'melt', 'T_top', 'J')
    columns = zip(*sorted(rows, key=lambda row: row[0]), strict=True)
    return {key: np.array(column) for key, column in zip(keys, columns, strict=True)}


def read_curve(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Pressure [Pa] and entropy [J/kg/K] of a phase boundary in the SPIDER table layout."""
    scales = np.array(path.read_text().splitlines()[4].lstrip('# ').split(), float)
    return tuple((np.loadtxt(path) * scales).T)


def read_curves(folder: Path) -> dict[str, np.ndarray]:
    """Entropy [J/kg/K] of the ``solidus`` and the ``liquidus`` in ``folder`` at the pressures
    ``curve_P`` [Pa], which must be the same in both files."""
    P, solidus = read_curve(folder / 'solidus_P-S.dat')
    P_liquidus, liquidus = read_curve(folder / 'liquidus_P-S.dat')
    if not np.array_equal(P, P_liquidus):
        raise ValueError(f'the phase boundaries in {folder} have different pressures')
    return {'curve_P': P, 'solidus': solidus, 'liquidus': liquidus}


def melt_fraction(P, S, data) -> tuple[np.ndarray, np.ndarray]:
    """Melt fraction (below 0: solid, above 1: clear melt) of the cells at pressure ``P`` [Pa] and
    entropy ``S`` [J/kg/K], and their liquidus entropy, from the 2 curves in ``data``."""
    solidus, liquidus = (
        np.interp(P, data['curve_P'], data[k]) for k in ('solidus', 'liquidus')
    )
    if not np.all(np.isfinite(liquidus - solidus) & (liquidus > solidus)):
        raise ValueError('each cell needs a finite liquidus above a finite solidus')
    return (S - solidus) / (liquidus - solidus), liquidus


def steps(path, case: str) -> pd.DataFrame:
    """Measure each step of a case at its end.

    Returns
    -------
    DataFrame
        ``time`` [yr]; ``T_top`` [K] and ``S_top`` [J/kg/K], the temperature and the entropy of
        the top cell; ``rise`` [J/kg/K], the change of ``S_top`` in the step; ``excess``
        [J/kg/K], ``S_top`` above its bound (NaN where the top is not clear or no mush lies below
        it); ``missing`` [W/m^2], the largest separation flux that takes melt out of a solid
        cell or crystals out of a clear one; ``largest`` [W/m^2], the largest separation flux.

    Raises
    ------
    ValueError
        For arrays whose shapes do not fit together, a value that is not finite after the first
        state (which has no flux), times that do not rise, or a cell without a finite liquidus
        above a finite solidus.
    """
    with np.load(path) as data:
        time, P, S, top, flux = (data[f'{case}.{k}'] for k in ('time', 'P', 'S', 'T_top', 'J'))
        states, cells = S.shape
        shapes = [(states,), (states, cells), (states,), (states, cells - 1)]
        if [v.shape for v in (time, P, top, flux)] != shapes:
            raise ValueError(f'the arrays of {case} have shapes that do not fit together')
        if not all(np.isfinite(v).all() for v in (time, P, S, top, flux[1:])):
            raise ValueError(f'{case} holds a value that is not finite after its first state')
        if not np.all(np.diff(time) > 0.0):
            raise ValueError(f'the times of {case} do not rise')
        melt, liquidus = melt_fraction(P, S, data)
    excess = np.full(len(time), np.nan)
    for i in range(1, len(time)):
        mush = np.flatnonzero((melt[i] > 0.0) & (melt[i] < 1.0))
        if melt[i, -1] >= 1.0 and mush.size:
            k = mush[-1]
            excess[i] = S[i, -1] - max(liquidus[i, k], S[i - 1, k + 1 :].max())
    below, above = melt[:, :-1], melt[:, 1:]
    lacks = np.where(flux > 0, (below <= 0) | (above >= 1), (above <= 0) | (below >= 1))
    frame = pd.DataFrame({'time': time, 'T_top': top, 'S_top': S[:, -1], 'excess': excess})
    frame['rise'] = frame.S_top.diff()
    frame['missing'] = np.where(lacks, np.abs(flux), 0.0).max(axis=1)
    frame['largest'] = np.abs(flux).max(axis=1)
    return frame.iloc[1:].reset_index(drop=True)


def check_phases(case: str, solver, stored) -> None:
    """Raise if the melt fraction from the stored arrays and curves is not that of the solver to
    1e-5, or puts a cell on another side of a phase boundary."""
    same = np.allclose(np.clip(stored, 0.0, 1.0), solver, rtol=0.0, atol=1e-5)
    if not (
        same
        and np.all((stored <= 0) == (solver <= 0))
        and np.all((stored >= 1) == (solver >= 1))
    ):
        raise ValueError(
            f'the stored arrays of {case} do not give the melt fractions of its run'
        )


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
    arrays |= read_curves(a.output / CASES[0] / 'data' / 'spider_eos')
    for case in CASES:
        run = read_run(a.output / case)
        melt = run.pop('melt')
        run |= {k: run[k].astype('f4') for k in ('P', 'S', 'J')}
        check_phases(case, melt, melt_fraction(run['P'], run['S'], arrays)[0])
        arrays |= {f'{case}.{key}': value for key, value in run.items()}
    a.npz.parent.mkdir(parents=True, exist_ok=True)
    draft = a.npz.with_suffix('.draft.npz')
    np.savez_compressed(draft, **arrays)
    for case in CASES:
        found = steps(draft, case)
        print(
            f'{case}: {len(found)} steps to {found.time.iloc[-1]:.0f} yr, '
            f'{found.excess.notna().sum()} with a clear top over a mush, largest excess '
            f'{found.excess.max():+.3f} J/kg/K, largest flux of a missing phase '
            f'{found.missing.max():.4g} W/m2'
        )
    draft.replace(a.npz)  # only after `steps` accepted each case
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
