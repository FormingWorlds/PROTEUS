"""Draw the temperature and melt histories of the giant impact tutorial."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from proteus.utils.coupler import helpfile_path, read_helpfile_table
from proteus.utils.plot import FADE_MID_GREY, style_neutral


def make_figure(run_dirs: list[Path], out_path: Path) -> None:
    """Compare the three mantle histories on their own time grids.

    Parameters
    ----------
    run_dirs : list of Path
        Run folders for full, partial and no re-melt, in that order.
    out_path : Path
        Image of magma temperature (K) and liquid mass fraction against time (yr).

    Raises
    ------
    KeyError
        If a required helpfile column is absent.
    ValueError
        If a plotted value is non-finite or the runs do not describe the three
        cases at one common impact time.
    """
    from plot_chili_comparison import _legend_below

    labels = ('Full', 'Partial', 'None')
    if len(run_dirs) != len(labels):
        raise ValueError('Expected three runs in order of full, partial and no re-melt')

    runs = []
    t_impact = None
    for folder, label in zip(run_dirs, labels, strict=True):
        table = read_helpfile_table(helpfile_path(str(folder)), min_rows=1)
        if not np.isfinite(table[['Time', 'T_magma', 'Phi_global']].to_numpy()).all():
            raise ValueError(f'{folder}: non-finite time, temperature or liquid fraction')
        # With no re-melt, f_remelt stays zero even on the impact row.
        count = table['n_impacts_applied']
        if not count.is_monotonic_increasing or set(count) != {0, 1}:
            raise ValueError(f'{folder}: expected one impact after the initial state')
        row = table.loc[count.idxmax()]
        fraction = row['f_remelt']
        matches = {'Full': fraction == 1, 'Partial': 0 < fraction < 1, 'None': fraction == 0}
        if not matches[label]:
            raise ValueError(f'{folder}: f_remelt={fraction} does not match {label}')
        if t_impact is not None and row['Time'] != t_impact:
            raise ValueError(f'{folder}: expected the impact at {t_impact} yr')
        t_impact = row['Time']
        runs.append(table)

    fig, (temp, melt) = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
    for table, label, style in zip(runs, labels, ('-', '--', '-.'), strict=True):
        temp.plot(table['Time'], table['T_magma'], ls=style, label=label)
        melt.plot(table['Time'], table['Phi_global'], ls=style)
    temp.set(title='(a) Top of the mantle', ylabel='Temperature (K)')
    melt.set(title='(b) Whole mantle', ylabel='Liquid fraction')
    for ax in (temp, melt):
        ax.axvline(t_impact, ls=':', color=style_neutral(FADE_MID_GREY), zorder=1)
        ax.set_xlabel('Time (yr)')
    _legend_below(fig, temp)
    fig.savefig(out_path)
