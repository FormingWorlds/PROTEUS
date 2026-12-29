"""Draw the temperature and melt histories of the giant impact tutorial."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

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
    """
    from plot_chili_comparison import _legend_below

    runs = [read_helpfile_table(helpfile_path(str(folder)), min_rows=1) for folder in run_dirs]
    full = runs[0]
    impact = full.loc[full['f_remelt'] == 1, 'Time'].item()
    fig, (temp, melt) = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
    for table, label, style in zip(
        runs, ('Full', 'Partial', 'None'), ('-', '--', '-.'), strict=True
    ):
        temp.plot(table['Time'], table['T_magma'], ls=style, label=label)
        melt.plot(table['Time'], table['Phi_global'], ls=style)
    temp.set(title='(a) Top of the mantle', ylabel='Temperature (K)')
    melt.set(title='(b) Whole mantle', ylabel='Liquid fraction')
    for ax in (temp, melt):
        ax.axvline(impact, ls=':', color=style_neutral(FADE_MID_GREY), zorder=1)
        ax.set_xlabel('Time (yr)')
    _legend_below(fig, temp)
    fig.savefig(out_path)
