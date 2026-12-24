#!/usr/bin/env python3
"""Plot the sulfur gases of one atmosphere with the two sulfur networks of VULCAN.

Usage:
    python tools/plot_networks_tutorial.py output/tutorial_networks_2024 \
        output/tutorial_chemical_networks --output output/networks.png

Reads `offchem/vulcan.csv` of two run folders (tutorial docs/Tutorials/chemical_networks.md):
the first holds the network of 2024, the second the one of 2025.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from proteus.utils.plot import latexify, style_neutral

GASES = ('H2S', 'CS2', 'CH3', 'CH2')
STYLES = {'network of 2024': '--', 'network of 2025': '-'}


def make_profiles(run_dirs: list[Path], out_path: Path) -> Figure:
    """Draw the mixing ratio of `GASES` against pressure for both networks.

    Parameters
    ----------
    run_dirs : list[Path]
        Run folder with the results of the 2024 network, then the one of 2025.
    out_path : Path
        File to write.

    Returns
    -------
    Figure
        The saved figure.
    """
    colours = plt.rcParams['axes.prop_cycle'].by_key()['color']
    fig, ax = plt.subplots(figsize=(7, 4.5), layout='constrained')
    for run_dir, style in zip(run_dirs, STYLES.values(), strict=True):
        table = pd.read_csv(Path(run_dir) / 'offchem' / 'vulcan.csv', sep=r'\s+')
        for gas, colour in zip(GASES, colours):
            ax.loglog(table[gas], table['p'] / 1e5, style, color=colour)  # Pa to bar
    ax.invert_yaxis()
    ax.set_xlim(left=1e-16)
    ax.set_xlabel('Volume mixing ratio')
    ax.set_ylabel('Pressure [bar]')
    handles = [Line2D([], [], color=c, label=latexify(g)) for g, c in zip(GASES, colours)]
    handles += [
        Line2D([], [], color=style_neutral(0.5), ls=s, label=n) for n, s in STYLES.items()
    ]
    fig.legend(handles=handles, loc='outside right center', frameon=False)
    fig.savefig(out_path)
    return fig


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('run_2024', type=Path, help='run folder with the network of 2024')
    parser.add_argument('run_2025', type=Path, help='run folder with the network of 2025')
    parser.add_argument('--output', type=Path, required=True, help='figure file to write')
    args = parser.parse_args(argv)
    plt.close(make_profiles([args.run_2024, args.run_2025], args.output))
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
