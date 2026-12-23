"""Shared readers of the lid seal tutorial runs."""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from proteus.utils.coupler import read_helpfile_table


def read_run(run: str | Path) -> pd.DataFrame:
    """The helpfile of a PROTEUS output folder, every float as written."""
    return read_helpfile_table(Path(run) / 'runtime_helpfile.csv')


def header(run: str | Path, commit: str, aragog: str, calliope: str) -> str:
    """First comment line of the stored tables: the tutorial, the oxygen setting of ``run`` and
    the versions that made it."""
    source = tomllib.loads((Path(run) / 'init_coupler.toml').read_text())['planet'][
        'fO2_source'
    ]
    return (
        '# Tutorial input/tutorials/tutorial_lid_seal.toml (docs/Tutorials/lid_seal.md) with '
        f'planet.fO2_source = "{source}", PROTEUS commit {commit}, aragog commit {aragog}, '
        f'CALLIOPE {calliope}.\n'
    )


def closing_row(seal: pd.DataFrame) -> int:
    """Index of the first row with an active seal."""
    active = np.flatnonzero(seal['seal_active'].values > 0.5)
    if active.size == 0:
        raise ValueError('the seal never closes in this run')
    return int(active[0])
