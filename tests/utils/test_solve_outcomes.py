"""Unit tests for ``proteus.utils.solve_outcomes``.

Invariants checked:

- The failure count a run keeps in memory equals the streak of the helpfile column at every row,
  so a restart at any row continues with the count of the run.
- A row holds only the documented outcomes: whole numbers from the lowest value of the column to 1.
- The summary counts rows, and it is a warning only when a solve failed.
- With the follow law a run stops on the row that makes 3 limited rises of T_magma in 5 rows, also
  across a restart. With the held law it never stops, and its status text gives the count.
- No row of a run holds a heat loss of a rejected atmosphere solve that has the other sign than
  the last converged one or is far from it: the run stops before that row, also after a restart.
"""

from __future__ import annotations

import logging
import math
from contextlib import nullcontext, suppress
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from proteus.atmos_clim.wrapper import _fluxes_from_rows, own_flux_is_wrong
from proteus.interior_energetics.common import Interior_t
from proteus.utils import coupler, solve_outcomes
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
from hypothesis import example, given, settings  # noqa: E402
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


def _clipped(pattern):
    """Helpfile with all columns, one row per 10 yr, and the limited rises of ``pattern``."""
    zero = coupler.ZeroHelpfileRow()
    return pd.DataFrame(
        [zero | {'Time': 10.0 * i, 'T_magma_clipped': c} for i, c in enumerate(pattern)]
    )


def _stop_row(rows, law, dirs, first=0):
    """Index of the row on which the run stops, None when it never stops, from row ``first``.
    The law None is a config without the field."""
    fields = {} if law is None else {'surface_flux_law': law}
    config = SimpleNamespace(interior_energetics=SimpleNamespace(**fields))
    for i in range(first, len(rows)):
        try:
            stop_on_clipped_rises(dirs, config, rows.iloc[: i + 1])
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
    saved = coupler.ReadHelpfileFromCSV(str(tmp_path))
    assert saved['Time'].tolist() == [10.0 * i for i in range(row + 1)]
    assert saved['T_magma_clipped'].tolist() == pattern[: row + 1]
    assert f'at {10.0 * row:.3e} yr' in caplog.text


@pytest.mark.parametrize(
    ('pattern', 'level', 'first', 'row'),
    [
        ([0, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 0], 0, None),
        ([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], [0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0], 0, 10),
        ([1, 1, 1, 1, 0, 1], [0, 0, 0, 1, 0, 0], 3, 5),
    ],
    ids=['limited_level_rows', 'level_rows_between', 'resume_at_a_level_row'],
)
def test_the_rows_at_a_melt_level_do_not_enter_the_stop(tmp_path, pattern, level, first, row):
    """A row that a melt level of the lowest mantle cell cut is no step of its own: its limited
    rise does not count, it does not move an ordinary row out of the window of 5, and a run that
    stopped on limited rises does not stop again on it."""
    dirs = {'output': str(tmp_path)}
    UpdateStatusfile(dirs, 1)
    rows = _clipped(pattern)
    rows['cmb_cut_step_end'] = (rows['Time'] + 5.0) * level
    assert _stop_row(rows, 'follow', dirs, first) == row
    assert ReadStatus(tmp_path) == (1 if row is None else 31)


@pytest.mark.parametrize('law', ['held', None], ids=['held', 'no_field'])
def test_the_held_law_never_stops_on_limited_rises(tmp_path, law):
    """Twenty limited rises in a row go on with the held law, also when the config names no law."""
    dirs = {'output': str(tmp_path)}
    UpdateStatusfile(dirs, 1)
    rows = _clipped([1] * 20)
    assert _stop_row(rows, law, dirs) is None
    assert ReadStatus(tmp_path) == 1
    assert _stop_row(rows, 'follow', dirs) == 2


@settings(deadline=None)  # each example writes and reads a table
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


@pytest.mark.parametrize(
    ('later', 'row'),
    [([0, 0, 0, 1], None), ([1], 3), ([0, 1], 4), ([0, 0, 1], 5)],
    ids=['repaired', '4_of_4', '4_of_5', '3_of_5'],
)
def test_a_run_stopped_on_limited_rises_stops_again_only_on_a_new_one(tmp_path, later, row):
    """The table of the stop goes into the resumed run. Its 3 limited rows do not stop the run on
    a row without a limit, and a new limited row stops it when it makes 3 or more of 5."""
    dirs = {'output': str(tmp_path)}
    rows = _clipped([1, 1, 1] + later)
    assert _stop_row(rows, 'follow', dirs) == 2
    read = coupler.ReadHelpfileFromCSV(str(tmp_path))
    rows = pd.concat([read, rows.iloc[3:]], ignore_index=True)
    assert _stop_row(rows, 'follow', dirs, first=3) == row


def test_a_failed_write_of_the_table_keeps_the_status_of_the_stop(tmp_path):
    """A completion waits for its second row, and the disk is full on the row of the stop: the
    run must not read as completed."""
    dirs = {'output': str(tmp_path)}
    UpdateStatusfile(dirs, 13)
    full = patch.object(coupler, 'WriteHelpfileToCSV', side_effect=OSError(28, 'disk full'))
    with full, pytest.raises(OSError, match='disk full'):
        _stop_row(_clipped([1, 1, 1]), 'follow', dirs)
    assert ReadStatus(tmp_path) == 31


@given(
    st.lists(st.sampled_from([0.0, 1.0]) | st.floats() | st.booleans(), min_size=1, max_size=9)
)
def test_only_a_flag_of_1_counts_as_a_limited_rise(flags):
    """No other number in the column of a damaged table counts, stops the run or raises."""
    rows = pd.DataFrame(
        {'Time': range(len(flags)), 'T_magma_clipped': pd.Series(flags, dtype=float)}
    )
    limited = [flag == 1 for flag in flags]
    config = SimpleNamespace(interior_energetics=SimpleNamespace(surface_flux_law='follow'))
    stops = limited[-1] and sum(limited[-5:]) >= 3
    with (
        patch.object(coupler, 'WriteHelpfileToCSV') as write,
        patch('proteus.utils.solve_outcomes.UpdateStatusfile') as status,
        pytest.raises(RuntimeError) if stops else nullcontext(),
    ):
        stop_on_clipped_rises({'output': 'unused'}, config, rows)
    assert (write.call_count, status.call_count) == (stops, stops)
    with (
        patch('proteus.utils.solve_outcomes.UpdateStatusfile') as status,
        patch('pathlib.Path.read_text', return_value='13\nCompleted (target time)\n'),
    ):
        record_clipped_rises({'output': 'unused'}, rows)
    assert status.call_count == any(limited)
    if any(limited):
        assert f' in {sum(limited)} of {len(flags)} rows' in status.call_args.kwargs['reason']


def test_a_table_without_the_column_resumes_with_no_limited_rise(tmp_path):
    """An older table reads the column as 0, so the rows before the restart do not count."""
    table = _clipped([1, 1, 1]).drop(columns='T_magma_clipped')
    table.to_csv(tmp_path / 'runtime_helpfile.csv', sep='\t', index=False)
    read = coupler.ReadHelpfileFromCSV(str(tmp_path))
    assert read['T_magma_clipped'].tolist() == [0.0] * 3
    rows = pd.concat([read, _clipped([1, 1, 1])], ignore_index=True)
    assert _stop_row(rows, 'follow', {'output': str(tmp_path)}, first=3) == 5


@pytest.mark.parametrize('reason', [None, 'Completed (own reason)'], ids=['comment', 'reason'])
def test_the_status_text_gives_the_number_of_limited_rises(tmp_path, reason):
    """The text of the end stays, the code too, and the count of the whole run follows it, with
    the 3 limited rows from before a restart."""
    dirs = {'output': str(tmp_path)}
    rows = _clipped([1, 1, 1, 0, 1, 0, 0])
    coupler.WriteHelpfileToCSV(str(tmp_path), rows.iloc[:4])
    read = coupler.ReadHelpfileFromCSV(str(tmp_path))
    UpdateStatusfile(dirs, 13, reason=reason)
    before = (tmp_path / 'status').read_text()
    record_clipped_rises(dirs, pd.concat([read, rows.iloc[4:]], ignore_index=True))
    text = reason or 'Completed (target time)'
    assert before == f'13\n{text}\n'
    assert (tmp_path / 'status').read_text() == (
        f'13\n{text}; rise of T_magma limited in 4 of 7 rows\n'
    )


def test_the_status_of_a_run_without_a_limited_rise_stays(tmp_path):
    """The status file keeps its text and is not written again."""
    dirs = {'output': str(tmp_path)}
    UpdateStatusfile(dirs, 10)
    with patch('proteus.utils.solve_outcomes.UpdateStatusfile') as write:
        record_clipped_rises(dirs, _clipped([0] * 6))
    write.assert_not_called()
    assert (tmp_path / 'status').read_text() == '10\nCompleted (solidified)\n'


def _atmosphere_rows(rows):
    """Helpfile with all columns, one row per 10 yr, from (F_atm, atm_converged, carried)."""
    zero = coupler.ZeroHelpfileRow() | {'P_surf': 11.0, 'Phi_global': 0.013, 'T_magma': 1873.0}
    zero |= {'T_surf': 1870.0, 'F_olr': 3.0e5, 'bol_scale': 1.0}
    keys = ('F_atm', 'atm_converged', 'atm_fluxes_carried')
    return pd.DataFrame(
        [zero | {'Time': 10.0 * i} | dict(zip(keys, row)) for i, row in enumerate(rows)]
    )


def _config():
    """The settings that the record of the last converged solve reads."""
    return SimpleNamespace(
        atmos_clim=SimpleNamespace(surf_state='fixed', surface_d=0.01),
        interior_energetics=SimpleNamespace(surface_flux_law='held'),
    )


def _wrong_row(rows, dirs, first=0):
    """Index of the row before which the run stops, None when it never stops. The last converged
    solve comes from the rows before, as after a restart."""
    config = _config()
    for i in range(first, len(rows)):
        before = rows.iloc[:i] if i else None
        atmos_o = SimpleNamespace(fluxes_converged=_fluxes_from_rows(before, config))
        try:
            solve_outcomes.stop_on_wrong_flux(dirs, rows.iloc[i].to_dict(), before, atmos_o)
        except RuntimeError:
            return i
    return None


GOOD, HELD = (200.0, 1.0, 0.0), (200.0, -1.0, 1.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('rows', 'stop'),
    [
        ([GOOD, HELD, (-9.5e4, -1.0, 0.0)], 2),
        ([GOOD, HELD, (390.0, -1.0, 0.0), (-1e-3, -1.0, 0.0)], 3),
        ([(-50.0, 1.0, 0.0), (50.0, -1.0, 0.0)], 1),
        ([(0.3, 1.0, 0.0), (-2.0, -1.0, 0.0)], 1),
        ([(-0.3, 1.0, 0.0), (2.0, -1.0, 0.0)], 1),
        ([GOOD, (-9.5e4, 1.0, 0.0), (-9.0e4, -1.0, 0.0)], None),
        ([GOOD, HELD, (0.0, -1.0, 0.0)], None),
        ([(0.0, 1.0, 0.0), (-4.0, -1.0, 0.0)], None),
        ([(-50.0, -1.0, 0.0), (50.0, -1.0, 0.0)], None),
        ([(-50.0, 1.0, 0.0), (-50.0, -1.0, 1.0), GOOD], None),
    ],
    ids=[
        'cooling_then_heating',
        'same_sign_first',
        'heating_then_cooling',
        'small_cooling_then_heating',
        'small_heating_then_cooling',
        'converged_heating',
        'zero',
        'zero_reference',
        'no_converged_row',
        'converged_change',
    ],
)
def test_a_rejected_solve_never_turns_the_sign_of_the_heat_loss(tmp_path, rows, stop, caplog):
    """A converged solve can change the sign; a rejected one with its own flux ends the run. The
    table keeps the rows before it, and the message names the state and the last converged solve."""
    dirs = {'output': str(tmp_path)}
    UpdateStatusfile(dirs, 1)
    with caplog.at_level(logging.ERROR, logger='fwl'):
        assert _wrong_row(_atmosphere_rows(rows), dirs) == stop
    table = tmp_path / 'runtime_helpfile.csv'
    if stop is None:
        assert ReadStatus(tmp_path) == 1
        assert not table.exists()
        assert not caplog.records
        return
    code, text = (tmp_path / 'status').read_text().splitlines()[:2]
    assert (code, text) == ('32', 'Error (rejected atmosphere solve gives a wrong heat loss)')
    assert table.exists()
    assert coupler.ReadHelpfileFromCSV(str(tmp_path))['Time'].tolist() == [
        10.0 * i for i in range(stop)
    ]
    good = max(i for i in range(stop) if rows[i][1] == 1)
    for text in (
        f'from {rows[good][0]:.10g} to {rows[stop][0]:.10g} W m-2 at {10.0 * stop:.6e} yr',
        'melt fraction 0.013',
        'P_surf 11 bar',
        'T_magma 1873 K; 1873 K in the last converged solve',
    ):
        assert text in caplog.text


def test_the_message_tells_the_rejected_solve_from_the_last_converged_one(tmp_path):
    """Each solve has its own temperature, and the fluxes keep the digits that tell near values
    apart."""
    rows = _atmosphere_rows([(169.8123, 1.0, 0.0), (-2345.678, -1.0, 0.0)])
    rows['T_magma'] = [1873.25, 1872.5]
    atmos_o = SimpleNamespace(fluxes_converged=_fluxes_from_rows(rows[:1], _config()))
    with pytest.raises(RuntimeError) as stop:
        solve_outcomes.stop_on_wrong_flux(
            {'output': str(tmp_path)}, rows.iloc[1].to_dict(), rows[:1], atmos_o
        )
    assert 'from 169.8123 to -2345.678 W m-2' in str(stop.value)
    assert 'T_magma 1872.5 K; 1873.25 K in the last converged solve' in str(stop.value)


def test_a_rejected_solve_before_the_first_table_row_ends_no_run(tmp_path):
    """Without a table there is no row to go back to, also with a record of a converged solve."""
    dirs = {'output': str(tmp_path)}
    UpdateStatusfile(dirs, 1)
    rows = _atmosphere_rows([(50.0, 1.0, 0.0), (-9.5e4, -1.0, 0.0)])
    atmos_o = SimpleNamespace(fluxes_converged=_fluxes_from_rows(rows[:1], _config()))
    assert own_flux_is_wrong(atmos_o.fluxes_converged, rows.iloc[1].to_dict())
    with patch.object(coupler, 'WriteHelpfileToCSV') as write, suppress(RuntimeError):
        solve_outcomes.stop_on_wrong_flux(dirs, rows.iloc[1].to_dict(), None, atmos_o)
    assert ReadStatus(tmp_path) == 1
    write.assert_not_called()


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('good', 'own', 'stops'),
    [
        (169.8, 1488.0, True),
        (181.9, 11599.0, True),
        (271.3, 113.7, False),
        (5.944, 5.813, False),
        (200.0, 400.0, False),
        (200.0, 400.1, True),
        (-200.0, -400.0, False),
        (-200.0, -400.1, True),
        (1e-8, 4.9, False),
        (1e-8, 5.1, True),
        (3.0, 8.0, False),
        (3.0, 8.1, True),
        (-3.0, -8.0, False),
        (0.3, -2.0, True),
        (200.0, 1e-8, False),
        (200.0, math.nan, True),
        (200.0, math.inf, True),
    ],
)
def test_a_rejected_flux_stays_near_the_last_converged_one(tmp_path, good, own, stops):
    """The first 4 cases are rows of stored runs. A rejected flux can change the heat loss by its
    own size and no more, or by 5 W m-2 when it is small. The reference of 1e-8 W m-2 is a
    planet that gains heat with prevent_warming."""
    dirs = {'output': str(tmp_path)}
    UpdateStatusfile(dirs, 1)
    rows = _atmosphere_rows([(good, 1.0, 0.0), (good, -1.0, 1.0), (own, -1.0, 0.0)])
    assert _wrong_row(rows, dirs) == (2 if stops else None)
    assert ReadStatus(tmp_path) == (32 if stops else 1)


@pytest.mark.physics_invariant
def test_the_flux_before_a_giant_impact_is_no_reference(tmp_path):
    """A planet that gains heat from its star is melted by an impact. A rejected solve then gives a
    heat loss, which is no reversal. After a converged solve the rule applies again."""
    dirs = {'output': str(tmp_path)}
    rows = _atmosphere_rows([(-5.0, 1, 0), (5e4, -1, 0), (4e4, 1, 0), (-1e3, -1, 0)])
    rows['n_impacts_applied'] = [0.0, 1.0, 1.0, 1.0]
    assert _wrong_row(rows, dirs) == 3
    assert ReadStatus(tmp_path) == 32


@pytest.mark.physics_invariant
@settings(deadline=None)  # each example writes and reads a table
@given(
    st.lists(
        st.tuples(
            st.one_of(st.integers(-(10**6), 10**6), st.integers(-60, 60)).map(lambda n: n / 4),
            st.sampled_from([(1.0, 0.0), (-1.0, 0.0), (-1.0, 1.0)]),
        ),
        min_size=1,
        max_size=10,
    ),
    st.data(),
)
def test_the_stop_on_a_wrong_flux_survives_a_restart(tmp_path_factory, solves, data):
    """For any sequence of converged, carried and rejected rows, the run stops before the first
    rejected row whose own flux has the other sign than the last converged one, or differs from it
    by more than its size and by more than 5 W m-2, also when it is restarted from its table at
    any row. Quarters of 1 W m-2 make a flux exactly at the limit likely."""
    folder = tmp_path_factory.mktemp('run')
    dirs = {'output': str(folder)}
    rows, good, expected = [], None, None
    for i, (flux, (converged, carried)) in enumerate(solves):
        rows.append(((good or 0.0) if carried else flux, converged, carried))
        if converged > 0:
            good = flux
        elif expected is None and not carried and good is not None:
            close = min(good - 5.0, 0.0, 2 * good) <= flux <= max(good + 5.0, 0.0, 2 * good)
            if flux > 0 > good or flux < 0 < good or not close:
                expected = i
    table = _atmosphere_rows(rows)
    assert _wrong_row(table, dirs) == expected
    kept = data.draw(st.integers(0, len(rows) if expected is None else expected))
    if kept:
        coupler.WriteHelpfileToCSV(str(folder), table.iloc[:kept])
        read = coupler.ReadHelpfileFromCSV(str(folder))
        table = pd.concat([read, table.iloc[kept:]], ignore_index=True)
    assert _wrong_row(table, dirs, first=kept) == expected


def test_a_failed_write_keeps_the_status_of_the_wrong_flux(tmp_path):
    """The disk is full when the run stops: the status still names the cause."""
    dirs = {'output': str(tmp_path)}
    UpdateStatusfile(dirs, 1)
    full = patch.object(coupler, 'WriteHelpfileToCSV', side_effect=OSError(28, 'disk full'))
    with full, pytest.raises(OSError, match='disk full'):
        _wrong_row(_atmosphere_rows([GOOD, (-9.5e4, -1.0, 0.0)]), dirs)
    assert ReadStatus(tmp_path) == 32
