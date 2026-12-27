#!/usr/bin/env python3
"""Plot the figure of the sulfur vapour tutorial from its 2 runs.

`tools/make_docs_figures.py` calls `make_heat_loss` with the run folders of
`input/tutorials/tutorial_sulfur_vapour.toml` and of the same planet with
`outgas.sulfur_vapour = false`. The figure takes its colours from the active style.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

LABELS = (r'S$_2$ to S$_8$', r'S$_2$ alone')


def make_heat_loss(run_dirs: list[Path], out_path: Path) -> Figure:
    """Plot the heat loss against the magma temperature, and that temperature against time.

    Parameters
    ----------
    run_dirs : list[Path]
        Output folder of the run with S3 to S8, then that of the run with S2 alone.
    out_path : Path
        File to write.

    Returns
    -------
    Figure
        The saved figure.
    """
    fig, (loss, cooling) = plt.subplots(1, 2, figsize=(10, 4.5))
    for run_dir, label, line in zip(run_dirs, LABELS, ('-', '--'), strict=True):
        hf = pd.read_csv(run_dir / 'runtime_helpfile.csv', sep=r'\s+').query('Time > 0')
        loss.plot(hf['T_magma'], hf['F_atm'], line, label=label)
        cooling.plot(hf['Time'], hf['T_magma'], line, label=label)
    loss.set(xlabel='Magma temperature [K]', ylabel=r'Heat loss [W m$^{-2}$]')
    loss.set(yscale='log', ylim=(1e2, 1e4))
    loss.invert_xaxis()
    cooling.set(xlabel='Time [yr]', ylabel='Magma temperature [K]', xscale='log')
    cooling.legend(loc='lower left')
    fig.tight_layout()
    fig.savefig(out_path)
    return fig
