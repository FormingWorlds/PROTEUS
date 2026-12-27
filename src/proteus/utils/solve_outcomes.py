"""Outcome of the interior, structure and outgassing solves in each helpfile row.

``interior_converged``, ``struct_converged`` and ``outgas_converged`` hold +1 for a solve,
-1 for a failure the run went on from, and 0 for a row without a solve or, in a helpfile
written without these columns, without a record. After a failure the interior and the structure
keep their old state (the boundary interior a shorter step), and the outgassing takes the
fallback of its solver. ``atm_converged`` has the same signs. A row can hold 2 structure
solves, the baseline and the update, so ``struct_converged`` is -2 when both fail.

``T_magma_clipped`` is 1 in a row whose rise of ``T_magma`` the interior step limited. With
``surface_flux_law = 'follow'`` such rises, again and again, end the run.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from proteus.utils.helper import UpdateStatusfile

if TYPE_CHECKING:
    import pandas as pd

    from proteus.config import Config
    from proteus.interior_energetics.common import Interior_t

log = logging.getLogger('fwl.' + __name__)

# Module name and helpfile column of each solve that can fail without ending the run.
OUTCOME_COLUMNS = {
    'interior': 'interior_converged',
    'structure': 'struct_converged',
    'outgassing': 'outgas_converged',
    'atmosphere': 'atm_converged',
}

# Lowest value of each column that check_outcomes accepts.
_LOWEST = {'interior_converged': -1, 'struct_converged': -2, 'outgas_converged': -1}

# With the follow law, a run ends when this many of the last CLIP_WINDOW rows are limited.
CLIP_LIMIT = 3
CLIP_WINDOW = 5


def reset_outcomes(hf_row: dict) -> None:
    """Set the row to no solve yet, so it does not keep the outcomes of the row before."""
    hf_row['interior_converged'] = 0.0
    hf_row['struct_converged'] = 0.0
    hf_row['outgas_converged'] = 0.0


def check_outcomes(row: Mapping[str, float]) -> None:
    """Raise ValueError for an outcome that is not a whole number from its lowest value to 1."""
    for column, lowest in _LOWEST.items():
        if row[column] not in range(lowest, 2):
            raise ValueError(f'{column} = {row[column]!r} is not in {lowest} to 1')


def failure_streak(outcomes: Iterable[float]) -> int:
    """Count the failed solves since the last success, in one column of outcomes, oldest first.

    A 0 is no solve, so it does not end a streak. A structure outcome of -2 is 2 failures.
    """
    streak = 0
    for value in outcomes:
        streak = 0 if value > 0 else streak - int(value)
    return streak


def restore_fail_counts(interior_o: Interior_t, hf_all: pd.DataFrame) -> None:
    """Set the failure counts and the stale-structure flag of a resumed run from its rows.

    A stop rule then counts the failed solves before and after the restart as one streak. Rows
    without a structure outcome leave the flag as it is, read from its file.
    """
    interior = failure_streak(hf_all['interior_converged'])
    interior_o.aragog_fail_count = interior_o.spider_fail_count = interior
    interior_o.zalmoxis_fail_count = failure_streak(hf_all['struct_converged'])
    if hf_all['struct_converged'].any():
        interior_o.structure_stale = interior_o.zalmoxis_fail_count > 0
    if interior or interior_o.zalmoxis_fail_count:
        log.warning(
            'Resuming after failed solves in a row: interior %d, structure %d',
            interior,
            interior_o.zalmoxis_fail_count,
        )


def failed_times(hf_all: pd.DataFrame) -> dict[str, pd.Series]:
    """Return the model times [yr] of the rows with a failed solve, for each module on record."""
    return {
        name: hf_all['Time'][hf_all[column] < 0]
        for name, column in OUTCOME_COLUMNS.items()
        if column in hf_all
    }


def summarise_outcomes(hf_all: pd.DataFrame) -> str:
    """Log and return one line with the number of rows with a failed solve, for each module.

    The line is a warning when a solve failed, and it gives the model time [yr] of the first one.
    """
    parts, level = [], logging.INFO
    for name, times in failed_times(hf_all).items():
        parts.append(f'{name} {len(times)}')
        if len(times):
            parts[-1] += f' (first at {times.iloc[0]:.3e} yr)'
            level = logging.WARNING
    line = f'Rows with a failed solve, of {len(hf_all)}: ' + ', '.join(parts)
    log.log(level, line)
    return line


def stop_on_clipped_rises(dirs: dict, config: Config, hf_all: pd.DataFrame) -> None:
    """End a run with the follow law when the rise of ``T_magma`` is limited again and again.

    The run ends on a limited row that makes ``CLIP_LIMIT`` of them in the last ``CLIP_WINDOW``
    rows. The rows of ``hf_all`` from before a restart count, but a resumed run only ends on a
    new limited row, so a repaired run can go on. A config without a surface flux law holds the
    flux over the step, which never ends the run here.

    Parameters
    ----------
    dirs : dict
        Directories of the run; the table and status 31 go to ``dirs['output']``.
    config : Config
        Configuration of the run.
    hf_all : pandas.DataFrame
        All rows of the run, the present one last.

    Raises
    ------
    RuntimeError
        When the run ends here.
    """
    if getattr(config.interior_energetics, 'surface_flux_law', 'held') != 'follow':
        return
    window = hf_all['T_magma_clipped'].iloc[-CLIP_WINDOW:]
    if not window.iloc[-1] or window.sum() < CLIP_LIMIT:
        return
    from proteus.utils.coupler import WriteHelpfileToCSV

    WriteHelpfileToCSV(dirs['output'], hf_all)
    message = (
        f'The rise of T_magma was limited in {int(window.sum())} of the last {len(window)} rows, '
        f'at {hf_all["Time"].iloc[-1]:.3e} yr'
    )
    log.error(message)
    UpdateStatusfile(dirs, 31)
    raise RuntimeError(message)


def record_clipped_rises(dirs: dict, hf_all: pd.DataFrame) -> None:
    """Add the number of rows with a limited rise of ``T_magma`` to the status text at the end.

    The status file of a run without such a row stays as it is.
    """
    count = int(hf_all['T_magma_clipped'].sum())
    if count:
        code, text = (Path(dirs['output']) / 'status').read_text().splitlines()[:2]
        text += f'; rise of T_magma limited in {count} of {len(hf_all)} rows'
        UpdateStatusfile(dirs, int(code), reason=text)
