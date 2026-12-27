"""Unit tests for ``proteus.utils.solve_outcomes``.

Invariants checked:

- The failure count a run keeps in memory equals the streak of the helpfile column at every row,
  so a restart at any row continues with the count of the run.
- A row holds only the documented outcomes: whole numbers from the lowest value of the column to 1.
- The summary counts rows, and it is a warning only when a solve failed.
- With the follow law a run stops on the row that makes 3 limited rises of T_magma in 5 rows, also
  across a restart. With the held law it never stops, and its status text gives the count.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pandas as pd
import pytest

from proteus.interior_energetics.common import Interior_t
from proteus.utils import coupler
from proteus.utils.helper import ReadStatus, UpdateStatusfile
from proteus.utils.solve_outcomes import (
    OUTCOME_COLUMNS,
    check_outcomes,
    failure_streak,
    record_clipped_rises,
    reset_outcomes,
    restore_fail_counts,
    stop_on_clipped_rises,
    summarise_outcomes,
)

pytest.importorskip('hypothesis')
from hypothesis import example, given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _rows(**columns):
    """Helpfile of the given outcome columns, one row per 10 yr, the other outcomes at 0."""
    n = len(next(iter(columns.values())))
    zero = {column: [0.0] * n for column in OUTCOME_COLUMNS.values()}
    return pd.DataFrame({'Time': [10.0 * i for i in range(n)], **zero, **columns})


# Structure solves of a row in order, True for a success. A success moves the references of the
# triggers to the state of the row, so a run makes no second solve after it.
_ROW_SOLVES = [(), (True,), (False,), (False, True), (False, False)]


@given(st.lists(st.sampled_from(_ROW_SOLVES), min_size=1, max_size=40))
def test_a_restart_at_any_row_continues_with_the_count_of_the_run(solves):
    """Each row makes 0, 1 or 2 structure solves that succeed or fail. The count the run keeps
    in memory (0 after a success, plus 1 after a failure) equals the count from the rows up to
    each row, which is where a restart can begin."""
    live, column = 0, []
    for row_solves in solves:
        value = 0.0
        for success in row_solves:
            live = 0 if success else live + 1
            value = 1.0 if success else min(value, 0.0) - 1.0
        column.append(value)
        assert failure_streak(column) == live
    assert set(column) <= {-2.0, -1.0, 0.0, 1.0}


@example(2.0)
@example(-2.0)
@example(-3.0)
@given(st.floats() | st.integers() | st.booleans())
def test_a_row_takes_only_the_documented_outcomes(value):
    """Any number that is not a documented outcome stops the run, NaN and inf included."""
    good = dict.fromkeys(('interior_converged', 'struct_converged', 'outgas_converged'), 0.0)
    check_outcomes(good)
    for column in good:
        lowest = -2 if column == 'struct_converged' else -1
        try:
            check_outcomes(dict(good, **{column: value}))
            message = None
        except ValueError as error:
            message = str(error)
        documented = value in (0, 1, -1) or value == lowest
        assert (message is None) == documented
        assert documented or message.startswith(f'{column} = ')


def test_a_new_row_forgets_the_solves_of_the_row_before():
    """The outcomes start at 0, and the atmosphere keeps its own outcome, which it writes."""
    row = {
        'interior_converged': -1.0,
        'struct_converged': -2.0,
        'outgas_converged': 1.0,
        'atm_converged': -1.0,
        'T_magma': 2500.0,
    }
    reset_outcomes(row)
    assert [row[c] for c in OUTCOME_COLUMNS.values()] == [0.0, 0.0, 0.0, -1.0]
    assert row['T_magma'] == pytest.approx(2500.0, rel=1e-15)


@pytest.mark.parametrize(
    ('struct', 'flag', 'count', 'stale', 'interior'),
    [
        ([1, -1, 0, -2, 0], False, 3, True, 1),
        ([-1, -1, 1, 0], True, 0, False, 2),
        ([0, 0, 0], True, 0, True, 0),
        ([0, 0, 0], False, 0, False, 1),
        ([1, 0, -1], False, 1, True, 0),
    ],
    ids=['failed_last', 'solved_last', 'file_says_stale', 'file_says_fresh', 'failed_once'],
)
def test_a_resumed_run_takes_its_counts_from_the_rows(
    struct, flag, count, stale, interior, caplog
):
    """The rows set the counts, and the stale flag too when they hold a structure outcome. A
    helpfile written without the column reads as zeros, and keeps the flag read from its file."""
    interior_o = Interior_t(5)
    interior_o.structure_stale = flag
    outcomes = [1.0] * (len(struct) - interior) + [-1.0] * interior
    with caplog.at_level(logging.WARNING, logger='fwl'):
        restore_fail_counts(
            interior_o, _rows(struct_converged=struct, interior_converged=outcomes)
        )
    assert interior_o.zalmoxis_fail_count == count
    assert (interior_o.aragog_fail_count, interior_o.spider_fail_count) == (interior,) * 2
    assert interior_o.structure_stale is stale
    warned = f'interior {interior}, structure {count}' in caplog.text
    assert warned == bool(interior or count)


@pytest.mark.parametrize('failed', [False, True])
def test_the_summary_names_each_module_and_warns_only_after_a_failure(failed, caplog):
    """A double structure failure is 1 row, and the first failure is given at its model time."""
    rows = _rows(
        interior_converged=[1.0, 1.0, 1.0, -1.0] if failed else [1.0] * 4,
        struct_converged=[1.0, 0.0, -2.0, -1.0] if failed else [1.0, 0.0, 1.0, 0.0],
        outgas_converged=[-1.0, -1.0, 1.0, -1.0] if failed else [1.0] * 4,
        atm_converged=[1.0, -1.0, 1.0, 1.0] if failed else [1.0] * 4,
    )
    with caplog.at_level(logging.INFO, logger='fwl'):
        line = summarise_outcomes(rows)
    counts = 'interior 0, structure 0, outgassing 0, atmosphere 0'
    if failed:
        counts = (
            'interior 1 (first at 3.000e+01 yr), structure 2 (first at 2.000e+01 yr), '
            'outgassing 3 (first at 0.000e+00 yr), atmosphere 1 (first at 1.000e+01 yr)'
        )
    assert line == f'Rows with a failed solve, of 4: {counts}'
    assert [(r.levelname, r.getMessage()) for r in caplog.records] == [
        ('WARNING' if failed else 'INFO', line)
    ]


def test_an_older_helpfile_resumes_with_no_outcome_on_record(tmp_path):
    """A helpfile without the outcome columns reads them as 0, no record, and still resumes."""
    new = ['interior_converged', 'struct_converged', 'outgas_converged']
    rows = pd.DataFrame([coupler.ZeroHelpfileRow() | {'Time': t} for t in (0.0, 50.0)])
    coupler.WriteHelpfileToCSV(str(tmp_path), rows)
    path = tmp_path / 'runtime_helpfile.csv'
    pd.read_csv(path, sep='\t').drop(columns=new).to_csv(path, sep='\t', index=False)
    read = coupler.ReadHelpfileFromCSV(str(tmp_path))
    assert read[new].to_numpy().tolist() == [[0.0] * 3] * 2
    assert read['Time'].tolist() == [0.0, 50.0]


def _law(name):
    """Config with the surface flux law ``name``; None for a config without the field."""
    fields = {} if name is None else {'surface_flux_law': name}
    return SimpleNamespace(interior_energetics=SimpleNamespace(**fields))


def _clipped(pattern):
    """Helpfile with all columns, one row per 10 yr, and the limited rises of ``pattern``."""
    zero = coupler.ZeroHelpfileRow()
    return pd.DataFrame(
        [zero | {'Time': 10.0 * i, 'T_magma_clipped': c} for i, c in enumerate(pattern)]
    )


def _stop_row(rows, law, dirs, first=0):
    """Index of the row on which the run stops, None when it never stops, from row ``first``."""
    for i in range(first, len(rows)):
        try:
            stop_on_clipped_rises(dirs, _law(law), rows.iloc[: i + 1])
        except RuntimeError:
            return i
    return None


@pytest.mark.parametrize(
    ('pattern', 'row'),
    [
        ([0, 1, 1, 1], 3),
        ([0, 1, 0, 1, 0, 1, 0], 5),
        ([1, 1, 1], 2),
        ([0, 1, 1, 0, 0, 0], None),
        ([1, 0, 1, 0, 0, 1, 0], None),
        ([1, 0, 1, 0, 0, 1, 1], 6),
    ],
    ids=['in_a_row', 'every_second', 'first_rows', '2_of_5', '3_over_6', '3_over_6_then_4th'],
)
def test_the_follow_law_stops_on_the_third_limited_rise_in_5_rows(
    tmp_path, pattern, row, caplog
):
    """The stop row, its status and its table on disk. Three limited rises spread over 6 rows go
    on, so a window of 6 rows or a count over the whole run fails here."""
    dirs = {'output': str(tmp_path)}
    UpdateStatusfile(dirs, 1)
    with caplog.at_level(logging.ERROR, logger='fwl'):
        assert _stop_row(_clipped(pattern), 'follow', dirs) == row
    assert ReadStatus(tmp_path) == (1 if row is None else 31)
    table = tmp_path / 'runtime_helpfile.csv'
    if row is None:
        assert not table.exists()
        assert not caplog.records
        return
    assert (tmp_path / 'status').read_text().splitlines()[1].startswith('Error (')
    assert pd.read_csv(table, sep='\t')['Time'].tolist() == [10.0 * i for i in range(row + 1)]
    assert f'at {10.0 * row:.3e} yr' in caplog.text


@pytest.mark.parametrize('law', ['held', None], ids=['held', 'no_field'])
def test_the_held_law_never_stops_on_limited_rises(tmp_path, law):
    """Twenty limited rises in a row go on with the held law, also when the config names no law."""
    dirs = {'output': str(tmp_path)}
    UpdateStatusfile(dirs, 1)
    rows = _clipped([1] * 20)
    assert _stop_row(rows, law, dirs) is None
    assert ReadStatus(tmp_path) == 1
    assert _stop_row(rows, 'follow', dirs) == 2


@given(st.lists(st.sampled_from([0, 1]), min_size=1, max_size=12), st.data())
def test_the_stop_survives_a_restart_at_any_row(tmp_path_factory, pattern, data):
    """A run restarted from its table at any row stops on the row of the run without a restart:
    the table holds the limited rises up to the resumed row, and they count."""
    folder = tmp_path_factory.mktemp('run')
    dirs = {'output': str(folder)}
    rows = _clipped(pattern)
    expected = next(
        (i for i, c in enumerate(pattern) if c and sum(pattern[max(0, i - 4) : i + 1]) >= 3),
        None,
    )
    assert _stop_row(rows, 'follow', dirs) == expected
    kept = data.draw(st.integers(0, len(pattern) if expected is None else expected))
    if kept:
        coupler.WriteHelpfileToCSV(str(folder), rows.iloc[:kept])
        read = coupler.ReadHelpfileFromCSV(str(folder))
        rows = pd.concat([read, rows.iloc[kept:]], ignore_index=True)
    assert _stop_row(rows, 'follow', dirs, first=kept) == expected


def test_a_run_stopped_on_limited_rises_can_go_on_after_a_repair(tmp_path):
    """The rows of the stop stay in the table, but a resumed run stops only on a new one."""
    rows = _clipped([1, 1, 1, 0, 0, 0, 1])
    dirs = {'output': str(tmp_path)}
    assert _stop_row(rows, 'follow', dirs, first=3) is None
    assert _stop_row(rows, 'follow', dirs) == 2


def test_a_table_without_the_column_resumes_with_no_limited_rise(tmp_path):
    """An older table reads the column as 0, so the rows before the restart do not count."""
    coupler.WriteHelpfileToCSV(str(tmp_path), _clipped([1, 1, 1]))
    path = tmp_path / 'runtime_helpfile.csv'
    table = pd.read_csv(path, sep='\t').drop(columns='T_magma_clipped')
    table.to_csv(path, sep='\t', index=False)
    read = coupler.ReadHelpfileFromCSV(str(tmp_path))
    assert read['T_magma_clipped'].tolist() == [0.0] * 3
    rows = pd.concat([read, _clipped([1, 1, 1])], ignore_index=True)
    assert _stop_row(rows, 'follow', {'output': str(tmp_path)}, first=3) == 5


@pytest.mark.parametrize('reason', [None, 'Completed (own reason)'], ids=['comment', 'reason'])
def test_the_status_text_gives_the_number_of_limited_rises(tmp_path, reason):
    """The text of the end stays, the code too, and the count of the whole run follows it."""
    dirs = {'output': str(tmp_path)}
    UpdateStatusfile(dirs, 13, reason=reason)
    before = (tmp_path / 'status').read_text()
    record_clipped_rises(dirs, _clipped([1, 1, 1, 0, 1, 0, 0]))
    text = reason or 'Completed (target time)'
    assert before == f'13\n{text}\n'
    assert (tmp_path / 'status').read_text() == (
        f'13\n{text}; rise of T_magma limited in 4 of 7 rows\n'
    )


def test_the_status_of_a_run_without_a_limited_rise_stays(tmp_path):
    """No byte of the status file changes, and the file is not written again."""
    dirs = {'output': str(tmp_path)}
    UpdateStatusfile(dirs, 10)
    before = (tmp_path / 'status').read_bytes(), (tmp_path / 'status').stat().st_ino
    record_clipped_rises(dirs, _clipped([0] * 6))
    after = (tmp_path / 'status').read_bytes(), (tmp_path / 'status').stat().st_ino
    assert after == before
    assert ReadStatus(tmp_path) == 10
