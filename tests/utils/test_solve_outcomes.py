"""Unit tests for ``proteus.utils.solve_outcomes``.

Invariants checked:

- The failure count a run keeps in memory equals the streak of the helpfile column at every row,
  so a restart at any row continues with the count of the run.
- A row holds only the documented outcomes: whole numbers from the lowest value of the column to 1.
- The summary counts rows, and it is a warning only when a solve failed.
"""

from __future__ import annotations

import logging

import pandas as pd
import pytest

from proteus.interior_energetics.common import Interior_t
from proteus.utils import coupler
from proteus.utils.solve_outcomes import (
    OUTCOME_COLUMNS,
    check_outcomes,
    failure_streak,
    reset_outcomes,
    restore_fail_counts,
    summarise_outcomes,
)

pytest.importorskip('hypothesis')
from hypothesis import given  # noqa: E402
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
    ('struct', 'flag', 'count', 'stale'),
    [
        ([1, -1, 0, -2, 0], False, 3, True),
        ([-1, -1, 1, 0], True, 0, False),
        ([0, 0, 0], True, 0, True),
        ([0, 0, 0], False, 0, False),
    ],
    ids=['failed_last', 'solved_last', 'file_says_stale', 'file_says_fresh'],
)
def test_a_resumed_run_takes_its_counts_from_the_rows(struct, flag, count, stale, caplog):
    """The rows set the counts, and the stale flag too when they hold a structure outcome. A
    helpfile written without the column reads as zeros, and keeps the flag read from its file."""
    interior_o = Interior_t(5)
    interior_o.structure_stale = flag
    interior = [1.0] * (len(struct) - 2) + [-1.0] * 2
    with caplog.at_level(logging.WARNING, logger='fwl'):
        restore_fail_counts(
            interior_o, _rows(struct_converged=struct, interior_converged=interior)
        )
    assert interior_o.zalmoxis_fail_count == count
    assert (interior_o.aragog_fail_count, interior_o.spider_fail_count) == (2, 2)
    assert interior_o.structure_stale is stale
    assert f'interior 2, structure {count}' in caplog.text


@given(
    st.sampled_from(['interior_converged', 'struct_converged']),
    st.floats() | st.integers(-9, 9),
)
def test_a_restart_refuses_a_stored_value_that_is_no_outcome(column, value):
    """A damaged value does not become a failure count: the restart stops and names the value.
    The other values of -2 to 1 give a count of 0, 1 or 2."""
    interior_o = Interior_t(5)
    rows = _rows(**{column: [1.0, float(value)]})
    if value in (0, 1, -1) or (value == -2 and column == 'struct_converged'):
        restore_fail_counts(interior_o, rows)
        counts = {
            'interior': interior_o.aragog_fail_count,
            'struct': interior_o.zalmoxis_fail_count,
        }
        assert counts.pop(column.split('_')[0]) == max(-value, 0)
        assert list(counts.values()) == [0]
    else:
        with pytest.raises(ValueError, match=f'{column} = '):
            restore_fail_counts(interior_o, rows)
        assert interior_o.zalmoxis_fail_count == interior_o.aragog_fail_count == 0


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
