"""Recording and reporting failing inference evaluations, and reporting outcomes
excluded through `failure_codes`.
"""

from __future__ import annotations

import fcntl
import logging
import os
from collections import Counter
from dataclasses import dataclass, field, fields
from pathlib import Path

import pandas as pd

from proteus.utils.helper import STATUS_MISSING, CommentFromStatus

log = logging.getLogger('fwl.' + __name__)

# Whether a failed child run aborts the study, or is scored as a bad sample.
# Defaults to scoring.
ABORT_ON_FAILURE_ENV = 'PROTEUS_INFERENCE_ABORT_ON_FAILURE'

# Suffix for the file holding whatever a child wrote to its console.
CHILD_CONSOLE_SUFFIX = '_console.log'

# A failure produced no result and is a fault. An excluded run completed on a
# status the study does not fit against (`failure_codes`, or status 19 or 29).
CATEGORY_FAILURE = 'failure'
CATEGORY_EXCLUDED = 'excluded'

# One row per unscored evaluation, appended by each worker as it fails and read
# back once at the end, so initial sampling and optimisation share no state.
FAILURE_CSV = 'failures.csv'

# Fixed columns of that table; one column per swept parameter follows. The
# console capture is the only record of a run that died before its logger started.
_FAILURE_COLUMNS = (
    'worker',
    'iter',
    'category',
    'status',
    'status_desc',
    'exit_code',
    'reason',
    'out_dir',
    'log_path',
    'console_path',
)


def _render(value) -> str:
    """One parameter value, short enough to sit on a shared line.
    A sweep is over numbers, so numbers get the compact form.
    """
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f'{value:g}'
    return str(value)


@dataclass(eq=False)
class ProteusRunFailure(RuntimeError):
    """A single child PROTEUS run that did not produce a usable result.

    Carries everything needed to diagnose the run without opening the study
    by hand: which evaluation it was, where its output landed, how it died,
    what PROTEUS recorded in its status file, and the parameter values that
    produced it. `category` separates a genuine fault from a run with an
    excluded status. Both score the failure value, but only the first is
    reported as something having gone wrong.

    Faults that would affect every evaluation (eg no `proteus` on PATH)
    stay as ordinary exceptions so they abort the study instead of being
    scored as a bad sample.
    """

    reason: str
    worker: int
    iter: int
    out_dir: str
    exit_code: int | None = None
    status: int = STATUS_MISSING
    log_path: str | None = None
    console_path: str | None = None
    parameters: dict = field(default_factory=dict)
    category: str = CATEGORY_FAILURE

    @property
    def status_desc(self) -> str:
        """Human-readable form of the PROTEUS status code."""
        if self.status == STATUS_MISSING:
            return 'no readable status file (died during start-up)'
        return CommentFromStatus(self.status)

    def summary(self) -> str:
        """Single-line description naming the outcome and where to look next."""
        verb = 'excluded' if self.category == CATEGORY_EXCLUDED else 'failed'
        parts = [
            f'PROTEUS run {verb} for worker={self.worker} iter={self.iter}: {self.reason}',
            f'status {self.status} ({self.status_desc})',
        ]
        # A zero exit code is the norm for every path except a crash, where it
        # is the one number that says which signal or error ended the run.
        if self.exit_code:
            parts.append(f'exit code {self.exit_code}')
        parts.append(f'output {self.out_dir}')
        return '; '.join(parts)

    def report(self) -> str:
        """The summary plus the detail that is too long to log on one line."""
        lines = [self.summary()]
        if self.log_path:
            lines.append(f'    logfile    = {self.log_path}')
        # Named whether or not a logfile exists: a run that died before its
        # logger was configured left nothing else behind to read.
        if self.console_path:
            lines.append(f'    console    = {self.console_path}')
        if self.parameters:
            pretty = ', '.join(f'{k}={_render(v)}' for k, v in sorted(self.parameters.items()))
            lines.append(f'    parameters = {pretty}')
        return '\n'.join(lines)

    def __str__(self) -> str:
        return self.report()

    def __reduce__(self):
        # Pickled to cross from a pool worker to the parent. The default rebuilds
        # from `self.args`, which the dataclass __init__ leaves empty.
        return (self.__class__, tuple(getattr(self, f.name) for f in fields(self)))


def find_run_logfile(out_abs: Path | str) -> str | None:
    """Return the newest PROTEUS logfile in a run's output folder, if any.

    PROTEUS captures uncaught exceptions into this file, so it usually holds
    the traceback for a crashed run. It does not exist for a run that failed
    before the logger was configured.
    """
    logs = sorted(Path(out_abs).glob('proteus_*.log'))
    return str(logs[-1]) if logs else None


def record_failure(study_abs: Path | str, failure: ProteusRunFailure) -> str | None:
    """Append one row to the study's failure table.

    Workers are separate processes with no shared state, so each appends its
    own row rather than handing the failure back to the parent. The file is
    locked from the check for an empty table through the write, so exactly one
    writer adds the header and no row can land ahead of it, which would leave
    the table unreadable. The lock is advisory and per open file, so it holds
    between the pool workers of initial sampling and the optimisation workers
    alike, which share nothing else.

    Parameters
    ----------
    - study_abs (Path | str): Absolute path to the study output folder.
    - failure (ProteusRunFailure): The failure to record.

    Returns
    ----------
    - str | None: Path written, or None if the row could not be written.
      Recording is best-effort: a study must not be brought down by a fault in
      its own bookkeeping, so the failure being reported still reaches the log.
    """
    row = {key: getattr(failure, key) for key in _FAILURE_COLUMNS} | failure.parameters

    target = Path(study_abs) / FAILURE_CSV
    line = _csv_row(row.values())
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, 'a') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            # Sized after the lock is taken: another writer may have added the
            # header between this one opening the file and acquiring the lock.
            if os.fstat(f.fileno()).st_size == 0:
                line = _csv_row(row.keys()) + line
            f.write(line)
            # Written out before the lock is released on close.
            f.flush()
    except OSError as err:
        log.warning(
            f'Could not record the failure of worker={failure.worker} '
            f'iter={failure.iter}: {err}'
        )
        return None
    return str(target)


def _csv_row(values) -> str:
    """Render one CSV line, quoting the fields that need it."""
    fields = []
    for value in values:
        text = '' if value is None else str(value)
        if any(c in text for c in ',"\n'):
            text = '"' + text.replace('"', '""') + '"'
        fields.append(text)
    return ','.join(fields) + '\n'


def read_failure_records(study_abs: Path | str) -> list[dict]:
    """Read back the failure table written during a study.

    Parameters
    ----------
    - study_abs (Path | str): Absolute path to the study output folder.

    Returns
    ----------
    - list[dict]: One entry per unscored evaluation, ordered by worker then
      iteration. An unreadable table is reported and treated as empty rather
      than aborting the summary it feeds.
    """
    target = Path(study_abs) / FAILURE_CSV
    if not target.is_file():
        return []
    try:
        table = pd.read_csv(target)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as err:
        log.warning(f'Skipping unreadable failure table {target}: {err}')
        return []
    table = table.sort_values(['worker', 'iter'], kind='stable')
    # An absent exit code or logfile reads back as NaN, which would print as
    # 'nan' in the summary and compare equal to nothing.
    return table.astype(object).where(table.notna(), None).to_dict('records')


def summarise_failures(output: str, n_attempted: int) -> int:
    """Report on the study's unscored evaluations.

    The breakdown by cause, and the per-run paths are reported together at the end
    of the inference run. Runs that failed and runs that were excluded are counted apart.

    Parameters
    ----------
    - output (str): Absolute path to the study output folder.
    - n_attempted (int): Total evaluations attempted, initial samples included.

    Returns
    ----------
    - int: Number of evaluations that carry the failure score.
    """
    records = read_failure_records(output)
    n_unscored = len(records)

    log.info('-----------------------------------')
    if not n_unscored:
        log.info(f'Unscored evaluations: none, all {n_attempted} evaluations were usable')
        log.info('-----------------------------------')
        return 0

    # A record with no category describes a genuine fault
    n_excluded = sum(1 for r in records if r.get('category') == CATEGORY_EXCLUDED)
    n_failed = n_unscored - n_excluded

    # One statement of the counts, raised to a warning when a run genuinely
    # produced nothing
    frac = n_unscored / max(n_attempted, 1)
    log.log(
        logging.WARNING if n_failed else logging.INFO,
        f'Unscored evaluations: {n_unscored} of {n_attempted} '
        f'({100 * frac:.1f}%, initial samples included) carry the failure score: '
        f'{n_failed} produced no usable result, {n_excluded} completed on an '
        'excluded status.',
    )

    # Grouped by cause, and labelled so that an excluded outcome is not read as
    # something having gone wrong in the run that reached it.
    log.info(f'{"Cause":52s} | Count')
    for (category, desc), count in Counter(
        (r.get('category') or CATEGORY_FAILURE, r.get('status_desc') or 'unknown')
        for r in records
    ).most_common():
        label = f'{desc} [excluded]' if category == CATEGORY_EXCLUDED else str(desc)
        log.info(f'{label:52s}   {count}')
    # A few concrete places to look. A run that died before configuring its logger
    # has no logfile, and its console capture is then the only record of why it refused to start.
    sample = [rec.get('log_path') or rec.get('console_path') for rec in records]
    sample = [path for path in sample if path][:3]
    if sample:
        log.info(f'Logfiles ({len(sample)} of {n_unscored} shown):')
        for log_path in sample:
            log.info(f'    {log_path}')
    log.info(f'Full list: {Path(output) / FAILURE_CSV}')

    log.info('-----------------------------------')

    return n_unscored
