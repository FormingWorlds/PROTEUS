"""Write the stored tutorial data of the lid seal tests from the 3 tutorial runs.

Reads the seal run, the open run (seal off) and the hold run (tau_leak = inf) and writes, into
the output folder, ``tutorial_closing_rows.csv`` (the closing row and the 13 rows after it, the
species columns that are not 0 on the closing row), ``tutorial_water.csv`` (water in the
atmosphere and under the crust; every 5th row before closure, every row from it) and
``tutorial_end_rows.csv`` (the last row of each run).

Usage::

    python tools/verification/lid_seal/extract_data.py SEAL OPEN HOLD OUTDIR --commit SHA
        --aragog SHA --calliope VERSION
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from _runs import closing_row, header, read_run


def _write(path: Path, head: str, notes: tuple[str, ...], table: pd.DataFrame) -> None:
    """Write a stored table below its header and its notes, every float with 17 digits."""
    comments = head + ''.join(f'# {note}\n' for note in notes)
    path.write_text(comments + table.to_csv(index=False, float_format='%.17g'))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('seal', type=Path)
    ap.add_argument('open', type=Path)
    ap.add_argument('hold', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--commit', required=True, help='PROTEUS commit of the runs')
    ap.add_argument('--aragog', required=True, help='aragog commit of the runs')
    ap.add_argument('--calliope', required=True, help='CALLIOPE version of the runs')
    a = ap.parse_args(argv)
    dirs = [a.seal, a.open, a.hold]
    seal, off, hold = (read_run(run) for run in dirs)
    for name, run in (('open', off), ('hold', hold)):
        same = np.array_equal(run['Time'], seal['Time'])
        assert same, f'{name}: the run times differ from the seal run'
    k = closing_row(seal)
    head = header(dirs, a.commit, a.aragog, a.calliope)
    c = seal.iloc[k]
    keep = ['Time', 'Phi_global', 'M_mantle', 'R_int', 'gravity', 'T_magma']
    keep += ['fO2_shift_IW_derived', 'M_atm', 'seal_delta', 'seal_phi_top']
    for x in seal.columns:
        if x.endswith(('_kg_atm', '_mol_atm', '_kg_sealed', '_mol_sealed')) and c[x] != 0.0:
            keep.append(x)
    rows = seal.iloc[k : k + 14][keep].copy()
    rows.insert(0, 'row', np.arange(k, k + 14))
    closing_notes = (
        f'Seal run, rows {k} (the closing row) to {k + 13}; '
        f'the species columns that are not 0 on row {k}.',
        'seal_delta is the crust thickness [m], seal_phi_top the top-cell melt fraction.',
    )
    idx = sorted(set(range(0, k, 5)) | set(range(k, len(seal))))
    cols = ('Phi_global', 'M_mantle', 'esc_step_kg', 'esc_rate_total')
    water = pd.DataFrame(
        {
            'Time': seal['Time'].values[idx],
            'seal_atm': seal['H2O_kg_atm'].values[idx],
            'seal_held': seal['H2O_kg_sealed'].values[idx],
            'seal_eq': seal['H2O_kg_eq'].values[idx],
            'seal_active': seal['seal_active'].values[idx],
        }
        | {x: seal[x].values[idx] for x in cols}
    )
    water['open_atm'] = off['H2O_kg_atm'].values[idx]
    water['hold_atm'] = hold['H2O_kg_atm'].values[idx]
    water_notes = (
        'H2O [kg]: atmosphere of the seal, open and hold (tau_leak inf) runs, '
        'held mass and its floor;',
        'melt fraction, mantle mass [kg] and escape of the step [kg, kg s-1] of the seal run.',
        f'Every 5th row before the closing row {k}, every row from it.',
    )
    end = ['Time', 'Phi_global', 'P_surf', 'H2O_kg_atm', 'CO_kg_atm', 'CO2_kg_atm']
    end += ['H2O_kg_liquid', 'H2O_kg_sealed', 'H2O_kg_eq']
    last = pd.DataFrame([run.iloc[-1][end] for run in (seal, off, hold)])
    last.insert(0, 'run', ['seal', 'open', 'hold'])
    end_notes = (
        'Last row of the seal, open and hold (tau_leak inf) runs: Time [yr], melt',
        'fraction, P_surf [bar] and masses [kg]; the floor H2O_kg_eq of the seal run.',
    )
    a.out.mkdir(parents=True, exist_ok=True)
    _write(a.out / 'tutorial_closing_rows.csv', head, closing_notes, rows)
    _write(a.out / 'tutorial_water.csv', head, water_notes, water)
    _write(a.out / 'tutorial_end_rows.csv', head, end_notes, last)
    print('closing row', k, 'columns', len(keep), 'water rows', len(water))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
