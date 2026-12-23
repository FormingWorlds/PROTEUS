"""Failed interior steps in the coupled loop of ``Proteus.start()``, in one run and across a restart.

All modules are dummies. The interior goes through the Aragog branch of ``run_interior``, with a
runner that cools the mantle as the dummy interior does and raises on chosen calls. Only these
steps get ``interior_converged = -1``, and the mantle is late by their length. A restart keeps the
outcomes of the rows before it and continues their streak of failures.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from itertools import count
from unittest.mock import patch

import netCDF4
import numpy as np
import pytest
from helpers import PROTEUS_ROOT

from proteus import Proteus
from proteus.interior_energetics.dummy import run_dummy_int
from proteus.utils.coupler import WriteHelpfileToCSV
from proteus.utils.helper import format_subyear_time

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]

CONFIG = PROTEUS_ROOT / 'tests' / 'integration' / 'golden_run.toml'


def _run(output_dir, failures, iterations, *, resume=False, writes=None, stops=None):
    """Run up to ``iterations`` passes of the loop; the interior calls numbered in ``failures``
    find no solution. A new run makes call 1 before its first row, so call n + 2 belongs to row n
    of the helpfile. ``writes`` maps a call to more columns that it writes. ``stops`` is the error
    text of a run that must stop; any other error fails the test. Returns the run."""
    text = CONFIG.read_text().replace('path        = "auto"', f'path = "{output_dir}"')
    config = output_dir.parent / f'{output_dir.name}.toml'
    config.write_text(text)
    run = Proteus(config_path=config)
    run.config.interior_energetics.module = 'aragog'
    run.config.params.stop.iters.maximum = iterations
    calls = count(1)

    class Runner:
        def __init__(self, *args):
            self.args = args

        def run_solver(self, *args, **kwargs):
            call = next(calls)
            if call in failures:
                raise RuntimeError('no solution')
            time, output = run_dummy_int(*self.args)
            return time, output | (writes or {}).get(call, {})

    # The runner reads no entropy tables.
    tables = dict.fromkeys(('eos_dir', 'solidus_path', 'liquidus_path'), '')
    with (
        patch('proteus.interior_energetics.aragog.AragogRunner', Runner),
        patch('proteus.interior_struct.zalmoxis.generate_spider_tables', return_value=tables),
        pytest.raises((RuntimeError, ValueError), match=stops) if stops else nullcontext(),
    ):
        run.start(resume=resume, offline=True)
    if not stops:  # As Aragog does, save the state of the last row when the run ends.
        _save_state(output_dir, run.hf_all['Time'].iloc[-1])
    return run


def _save_state(output_dir, time):
    """Write the interior snapshot of the row at ``time`` [yr], from which a run can restart."""
    path = output_dir / 'data' / f'{format_subyear_time(time)}_int.nc'
    with netCDF4.Dataset(path, 'w') as snapshot:
        snapshot.createVariable('time', 'f8')[...] = time


def test_one_failed_step_is_the_only_marked_row_of_the_run(tmp_path, caplog):
    """One interior call without a solution, in a run that then goes on."""
    with caplog.at_level(logging.WARNING, logger='fwl'):
        run = _run(tmp_path / 'one', {9}, 12)
    rows = run.hf_all
    outcomes = [-1 if i == 7 else 1 for i in range(len(rows))]
    assert len(rows) == 13
    assert rows['interior_converged'].tolist() == outcomes
    assert rows['T_magma'].iloc[7] == rows['T_magma'].iloc[6]
    assert rows['T_magma'].is_monotonic_decreasing
    assert not rows['struct_converged'].any()
    assert (rows['outgas_converged'] == 1).all()
    assert run.interior_o.aragog_fail_count == 0
    summary = [m for m in caplog.messages if m.startswith('Rows with a failed solve')]
    first = rows['Time'].iloc[7]
    assert summary == [
        f'Rows with a failed solve, of 13: interior 1 (first at {first:.3e} yr), '
        'structure 0, outgassing 0, atmosphere 0'
    ]
    # Time at which a run without a failure is as hot as this run is at its last row.
    clean = _run(tmp_path / 'clean', set(), 12).hf_all
    same_heat = np.interp(-rows['T_magma'].iloc[-1], -clean['T_magma'], clean['Time'])
    delay = rows['Time'].iloc[-1] - same_heat
    assert delay == pytest.approx(rows['Time'].diff().iloc[7], rel=1e-3)


def test_a_streak_across_a_restart_stops_the_run_like_one_run(tmp_path):
    """Aragog may fail 2 times in a row and stops the run on the third. A run that ended at its
    limit after 2 failures is continued: 1 more failure stops it, as 3 in one run do."""
    out = tmp_path / 'streak'
    first = _run(out, {9, 10}, 8)
    assert first.hf_all['interior_converged'].tolist() == [1] * 7 + [-1] * 2

    second = _run(out, {1}, 20, resume=True, stops='no solution')
    assert second.interior_o.aragog_fail_count == 3
    assert len(second.hf_all) == 9

    third = _run(out, set(), 12, resume=True)
    assert third.hf_all['interior_converged'].tolist() == [1] * 7 + [-1] * 2 + [1] * 4
    assert third.interior_o.aragog_fail_count == 0

    whole = _run(tmp_path / 'whole', {9, 10, 11}, 20, stops='no solution')
    assert len(whole.hf_all) == 9

    # This run stops with 2 failed rows and no state of them on disk. The next one repeats these
    # steps from the last saved row, so their failures do not count.
    fourth = _run(out, {2, 3, 4}, 20, resume=True, stops='no solution')
    assert fourth.hf_all['interior_converged'].tolist()[-4:] == [1, 1, -1, -1]
    fifth = _run(out, {1, 2}, 16, resume=True)
    assert fifth.hf_all['interior_converged'].tolist()[9:] == [1] * 4 + [-1] * 2 + [1] * 2


def test_a_damaged_history_stops_the_restart_before_it_deletes_a_file(tmp_path):
    """A restart deletes the files of the rows after the last saved state. With a value that is
    no outcome in the helpfile it stops before that, so the run folder stays as it was."""
    out = tmp_path / 'damaged'
    run = _run(out, set(), 9)
    before_last, last = run.hf_all['Time'].iloc[-2:]
    _save_state(out, before_last)
    (out / 'data' / f'{format_subyear_time(last)}_int.nc').unlink()
    structure = out / 'data' / f'{format_subyear_time(last)}_zalmoxis.dat'
    structure.write_text('structure of the last row')
    run.hf_all.loc[3, 'outgas_converged'] = 2.0
    WriteHelpfileToCSV(str(out), run.hf_all)
    before = sorted(path.name for path in (out / 'data').iterdir())
    _run(out, set(), 12, resume=True, stops='outgas_converged = 2.0 is not in -1 to 1')
    assert sorted(path.name for path in (out / 'data').iterdir()) == before
    assert structure.read_text() == 'structure of the last row'


def test_each_row_starts_without_an_outcome_and_ends_with_a_documented_one(tmp_path):
    """The dummy structure is not solved, so a -1 that one step leaves in ``struct_converged``
    stays in its own row. A value that is no outcome ends the run before the row is saved."""
    marked = _run(tmp_path / 'marked', set(), 9, writes={9: {'struct_converged': -1.0}})
    assert marked.hf_all['struct_converged'].tolist() == [0] * 7 + [-1] + [0] * 2

    message = 'struct_converged = -3.0 is not in -2 to 1'
    wrong = {9: {'struct_converged': -3.0}}
    run = _run(tmp_path / 'wrong', set(), 9, writes=wrong, stops=message)
    assert len(run.hf_all) == 7
