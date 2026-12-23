"""Integration test: failed interior steps stay visible in the helpfile and across a restart.

The run is the coupled loop of ``Proteus.start()`` on the dummy modules. The interior goes through
the Aragog branch of ``run_interior``, with a runner that cools the mantle as the dummy interior
does and raises on chosen calls, as Aragog does when its retry ladder ends without a solution.

Contract clauses exercised:

- A step that kept the old interior state is the only row with ``interior_converged = -1``, and
  the run logs the count once, at its end.
- The mantle is late by the length of the skipped step, as the next solve does not catch up.
- A streak of failures that spans a restart ends the run after the same number of failures as in
  one run, and the restart keeps the outcomes of the rows before it.
- Each row starts without an outcome, and an outcome outside the documented set ends the run.

See also ``tests/utils/test_solve_outcomes.py`` for the streak rule and
``tests/interior_energetics/test_wrapper.py`` for the interior and structure branches.
"""

from __future__ import annotations

import logging
from unittest.mock import patch

import numpy as np
import pytest
from helpers import PROTEUS_ROOT

from proteus import Proteus
from proteus.interior_energetics.dummy import run_dummy_int

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]

CONFIG = PROTEUS_ROOT / 'tests' / 'integration' / 'golden_run.toml'


def _run(output_dir, failures, iterations, *, resume=False, writes=None):
    """Run up to ``iterations`` passes of the loop; the interior calls numbered in ``failures``
    find no solution. A new run makes call 1 before its first row, so call n + 2 belongs to row n
    of the helpfile. ``writes`` maps a call to more columns that it writes. Returns the finished or
    stopped run, with the error that stopped it."""
    text = CONFIG.read_text().replace('path        = "auto"', f'path = "{output_dir}"')
    config = output_dir.parent / f'{output_dir.name}.toml'
    config.write_text(text)
    run = Proteus(config_path=config)
    run.config.interior_energetics.module = 'aragog'
    run.config.params.stop.iters.maximum = iterations
    run.error, calls = None, []

    class Runner:
        def __init__(self, *args):
            self.args = args

        def run_solver(self, *args, **kwargs):
            calls.append(1)
            if len(calls) in failures:
                raise RuntimeError('no solution')
            time, output = run_dummy_int(*self.args)
            return time, output | (writes or {}).get(len(calls), {})

    with (
        patch('proteus.interior_energetics.aragog.AragogRunner', Runner),
        # The runner reads no entropy tables.
        patch(
            'proteus.interior_struct.zalmoxis.generate_spider_tables',
            return_value=dict.fromkeys(('eos_dir', 'solidus_path', 'liquidus_path'), ''),
        ),
        # The runner writes no snapshot, so every row can be the last one of a restart.
        patch(
            'proteus.utils.coupler.select_resumable_snapshot',
            side_effect=lambda out, hf_all, **kwargs: (hf_all, []),
        ),
    ):
        try:
            run.start(resume=resume, offline=True)
        except (RuntimeError, ValueError) as error:
            run.error = error
    return run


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
    """Aragog may fail 2 times in a row and stops the run on the third: 2 failures, a restart and
    1 failure stop it, as 3 failures in one run do."""
    out = tmp_path / 'streak'
    first = _run(out, {9, 10}, 8)
    assert first.hf_all['interior_converged'].tolist() == [1] * 7 + [-1] * 2
    assert first.error is None

    second = _run(out, {1}, 20, resume=True)
    assert 'no solution' in str(second.error)
    assert second.interior_o.aragog_fail_count == 3
    assert len(second.hf_all) == 9

    third = _run(out, set(), 12, resume=True)
    assert third.hf_all['interior_converged'].tolist() == [1] * 7 + [-1] * 2 + [1] * 4
    assert third.interior_o.aragog_fail_count == 0

    whole = _run(tmp_path / 'whole', {9, 10, 11}, 20)
    assert 'no solution' in str(whole.error)
    assert len(whole.hf_all) == 9


def test_each_row_starts_without_an_outcome_and_ends_with_a_documented_one(tmp_path):
    """The dummy structure is not solved, so a -1 that one step leaves in ``struct_converged``
    stays in its own row. A value that is no outcome ends the run before the row is saved."""
    marked = _run(tmp_path / 'marked', set(), 9, writes={9: {'struct_converged': -1.0}})
    assert marked.error is None
    assert marked.hf_all['struct_converged'].tolist() == [0] * 7 + [-1] + [0] * 2

    wrong = _run(tmp_path / 'wrong', set(), 9, writes={9: {'struct_converged': -3.0}})
    assert 'struct_converged = -3.0 is not in -2 to 1' in str(wrong.error)
    assert len(wrong.hf_all) == 7
