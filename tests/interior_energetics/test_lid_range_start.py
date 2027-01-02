"""An interior step whose lid surface starts outside the temperature range of its column."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('hypothesis')
from hypothesis import given, settings
from hypothesis import strategies as st

from proteus.atmos_clim.common import LID_SURFACE_RANGE
from proteus.config._interior import Aragog, Interior
from proteus.interior_energetics import wrapper
from proteus.interior_energetics.aragog import AragogRunner
from proteus.utils.constants import secs_per_year
from proteus.utils.coupler import GetHelpfileKeys, ZeroHelpfileRow
from tests.atmos_clim.test_common import _row
from tests.interior_energetics.test_aragog_lid_surface import _lid_out_row
from tests.interior_energetics.test_wrapper import (
    _make_run_interior_config,
    _make_run_interior_state,
)

entropy_solver = pytest.importorskip('aragog.solver.entropy_solver')
pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]
AGE = 1.0e7  # yr
SHORTEST = 200.0  # yr, 100 yr + 1e-5 of the age
AREA = 4.0 * np.pi * 6.4e6**2  # m2, radius of the state in _lid_out_row


class _Lid:
    """A solver whose lid surface starts at ``surface`` [K] and loses 900 W/m2, with the range
    check of the real one."""

    def __init__(self, surface, step=1000.0):
        self.surface, self.solves = surface, []
        self._S0, self._last_compression_J, self._lid_init = np.arange(3.0), 5.0, 'lid'
        self.parameters = SimpleNamespace(
            solver=SimpleNamespace(
                start_time=AGE, end_time=AGE + step, rtol=1.0e-6, max_steps=1000
            ),
            boundary_conditions=SimpleNamespace(
                surface_temperature=1500.0, open_surface_range=LID_SURFACE_RANGE
            ),
        )

    def solve(self):
        """Refuse a start outside the range; a solve uses up the lid that was set."""
        from aragog.solver.lid_events import surface_range_margin

        controls, bc = self.parameters.solver, self.parameters.boundary_conditions
        years, limits = controls.end_time - controls.start_time, bc.open_surface_range
        self.solves.append((years, limits, self._lid_init, self._last_compression_J))
        self._lid_init, self._last_compression_J = None, 0.0
        if limits and surface_range_margin(self.surface, bc.surface_temperature, limits) <= 0.0:
            raise entropy_solver.LidRangeError('The lid surface starts outside')
        self.out = _lid_out_row(lid_weight=0.9, F_step=900.0, dt=years)
        self.out.status, self.out.lid_T_surface = 0, self.surface

    def get_state(self):
        """State at the end of the last solve."""
        return self.out

    def set_initial_dSdr_cmb(self, value):
        """The core law of this state has no gradient to set."""


def _step(surface, step=1000.0):
    """A runner with a shortest step of 200 yr, its interior and a row at 1000 W/m2."""
    runner = AragogRunner.__new__(AragogRunner)
    runner._use_jax = False
    dt = SimpleNamespace(minimum=100.0, minimum_rel=1.0e-5)
    runner._config = SimpleNamespace(
        interior_energetics=Interior(aragog=Aragog(core_bc='bower2018')),
        planet=SimpleNamespace(mass_tot=1.0),
        params=SimpleNamespace(dt=dt),
    )
    solver = runner.aragog_solver = _Lid(surface, step)
    interior = SimpleNamespace(
        aragog_solver=solver,
        aragog_step_progress=[],
        lid_started_outside=False,
        update_rheology=lambda **kwargs: None,
    )
    row = {'Time': AGE, 'F_atm': 1000.0, 'boundary_layer_thickness': 0.01, 'T_cmb': 3800.0}
    return runner, interior, row


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if 'temperature range' in r.getMessage()]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('surface', [1481.0, 1509.1], ids=['colder', 'warmer'])
def test_a_start_outside_the_range_runs_the_shortest_step_without_the_range(surface, caplog):
    """1.27 percent below or 0.61 percent above the column of 1500 K: 1 step of 200 yr from the
    same start, and the row has its heat loss minus the loss at the flux of the column. The stall
    check books it as a step at the range: 200 yr of the 1000 yr that the step asked for."""
    runner, interior, row = _step(surface)
    before = dict(row)
    time, got = runner.run_solver(row, interior, {}, write_data=False)
    assert time == pytest.approx(AGE + SHORTEST, rel=1e-14) and row == before
    solves = interior.aragog_solver.solves
    assert solves == [
        (1000.0, LID_SURFACE_RANGE, 'lid', 5.0),
        (pytest.approx(SHORTEST, rel=1e-12), None, 'lid', 5.0),
    ]
    error = -100.0 * AREA * SHORTEST * secs_per_year
    assert got['lid_range_heat'] == pytest.approx(error, rel=1e-9)
    assert abs(got['lid_range_heat']) < abs(got['step_dE_F_int_J']) / 8.0
    assert interior.lid_started_outside
    assert interior.aragog_step_progress == [(pytest.approx(200.0), 1000.0, 1500.0)]
    assert len(_warnings(caplog)) == 1


def test_a_start_outside_the_range_does_not_complete_the_short_window():
    """Only 19 steps count towards the sum of years when the next starts outside."""
    runner, interior, row = _step(1481.0, step=1e6)
    previous = [(1.0, 1e5)] * 19
    interior.aragog_step_progress = previous.copy()
    end, _ = runner.run_solver(row, interior, {}, write_data=False)
    assert end == pytest.approx(AGE + SHORTEST)
    assert interior.aragog_step_progress == [*previous, (SHORTEST, 1e6, 1500.0)]


def test_a_start_outside_the_range_can_complete_the_long_window():
    """The last step covers 200 of 1 million years. A full step puts the mean above 1 %."""
    from proteus.interior_energetics.aragog import InteriorStalledError

    runner, interior, row = _step(1481.0, step=1e6)
    previous = [(750.0, 1e5)] * 19 + [(750.0, 1e5, 1490.0)] * 180
    interior.aragog_step_progress = previous.copy()
    with pytest.raises(InteriorStalledError, match='last 200 steps') as error:
        runner.run_solver(row, interior, {}, write_data=False)
    assert ' 181 of them started outside or ended at' in str(error.value)
    assert 'Atmosphere surface temperatures were between 1490.0 and 1500.0 K' in str(
        error.value
    )
    assert interior.aragog_step_progress == previous
    assert not interior.lid_started_outside


@pytest.mark.physics_invariant
def test_a_retry_outside_the_range_counts_only_the_accepted_interval():
    """The retry asks for 100 yr and reaches a terminal event after 60 yr."""
    runner, interior, row = _step(1481.0)
    solver = interior.aragog_solver
    solve = solver.solve

    def refuse_short_step():
        """Reject the first solve without a surface range."""
        solve()
        if len(solver.solves) == 2:
            raise entropy_solver.AcceptedStateRangeError('Outside the EOS table')
        solver.out = _lid_out_row(lid_weight=0.9, F_step=900.0, dt=60.0)
        solver.out.lid_T_surface = solver.surface

    solver.solve = refuse_short_step
    solver.reset = lambda: None
    end, got = runner.run_solver(row, interior, {}, write_data=False)
    assert [s[0] for s in solver.solves] == pytest.approx([1000.0, SHORTEST, SHORTEST / 2])
    assert end == pytest.approx(AGE + 60.0, rel=1e-14)
    assert got['lid_range_heat'] == pytest.approx(
        -100.0 * AREA * 60.0 * secs_per_year, rel=1e-9
    )
    assert interior.aragog_step_progress == [(60.0, 1000.0, 1500.0)]


@pytest.mark.parametrize('surface', [1482.0, 1500.0, 1508.9])
def test_a_start_inside_the_range_runs_the_whole_step(surface, caplog):
    """Within 1.25 percent colder and 0.6 percent warmer nothing changes and no heat is booked."""
    runner, interior, row = _step(surface)
    interior.lid_started_outside = True  # the step before started outside
    time, got = runner.run_solver(row, interior, {}, write_data=False)
    assert time == pytest.approx(AGE + 1000.0, rel=1e-14)
    assert interior.aragog_solver.solves == [(1000.0, LID_SURFACE_RANGE, 'lid', 5.0)]
    assert got['lid_range_heat'] == 0.0 and got['lid_F_diff'] == pytest.approx(-100.0)
    assert not interior.lid_started_outside and _warnings(caplog) == []


def test_a_step_below_the_shortest_one_keeps_its_length():
    """A step of 20 yr, for example up to an impact, does not grow to the shortest of 200 yr."""
    runner, interior, row = _step(1481.0, step=20.0)
    time, got = runner.run_solver(row, interior, {}, write_data=False)
    assert time == pytest.approx(AGE + 20.0, rel=1e-14)
    assert [s[0] for s in interior.aragog_solver.solves] == [20.0, 20.0]
    assert got['lid_range_heat'] == pytest.approx(-100.0 * AREA * 20.0 * secs_per_year)


@pytest.mark.physics_invariant
def test_the_heat_error_is_the_lost_heat_minus_the_loss_at_the_flux_of_the_column():
    """The row of a step that ends at an impact is 5e-6 yr longer than the solve: its error is the
    900 W/m2 of the solve minus 1000 W/m2 over the length of the row."""
    runner, interior, row = _step(1481.0)
    interior.t_next_impact = AGE + SHORTEST + 5.0e-6
    time, got = runner.run_solver(row, interior, {}, write_data=False)
    years = time - AGE
    assert time == interior.t_next_impact and years > SHORTEST + 4.0e-6
    loss = -got['step_dE_F_int_J'] - 1000.0 * AREA * years * secs_per_year
    assert got['lid_range_heat'] == pytest.approx(loss, rel=1e-11)


@pytest.mark.parametrize(('surface', 'mark'), [(1481.0, False), (1500.0, True)])
@pytest.mark.parametrize(
    'stage', ['_build_helpfile_output', '_write_output_ncdf', '_store_profiles']
)
def test_a_discarded_step_keeps_the_mark_of_the_step_before(stage, surface, mark):
    """A failure after the solve discards the step, short or not: a start outside is no start in a
    row for the next call, and a start inside does not end a row."""
    runner, interior, row = _step(surface)
    interior.lid_started_outside = mark
    with (
        patch.object(AragogRunner, '_write_output_ncdf'),
        patch.object(AragogRunner, stage, side_effect=ValueError('no row')),
        pytest.raises(ValueError, match='no row'),
    ):
        runner.run_solver(row, interior, {'output': ''}, write_data=True)
    assert len(interior.aragog_solver.solves) == (1 if mark else 2)
    assert interior.lid_started_outside is mark


def test_the_short_step_is_not_repeated_with_a_secant():
    """The repeat for the cap of the lid goes back to the length of the first solve, so the short
    step has none."""
    runner, interior, row = _step(1481.0)
    with patch.object(AragogRunner, '_correct_lid_cap') as correct:
        time, _ = runner.run_solver(row, interior, {}, write_data=False)
    assert not correct.called
    assert time == pytest.approx(AGE + SHORTEST, rel=1e-14)


def test_a_repeat_with_a_secant_that_starts_outside_also_gives_the_short_step():
    """Another slope moves the start of the surface, so the repeat can start outside."""
    runner, interior, row = _step(1500.0)
    error = entropy_solver.LidRangeError('The lid surface starts outside')
    with patch.object(AragogRunner, '_correct_lid_cap', side_effect=error):
        time, got = runner.run_solver(row, interior, {}, write_data=False)
    assert time == pytest.approx(AGE + SHORTEST, rel=1e-14)
    assert got['lid_range_heat'] < 0.0 and interior.lid_started_outside
    assert interior.aragog_step_progress == [(pytest.approx(200.0), 1000.0, 1500.0)]


COLDER, WARMER = 1.0 - LID_SURFACE_RANGE[0], 1.0 + LID_SURFACE_RANGE[1]


def _short_steps(surfaces, years=0.01, at_range=True, window=(), move=COLDER):
    """Solve 1 step of 1000 yr per surface temperature [K] after the steps in ``window``. Each ends
    after ``years``, at the temperature range of the lid surface or at another event. Return the
    interior."""
    runner, interior, row = _step(1500.0)
    interior.aragog_step_progress = list(window)
    solver = interior.aragog_solver
    solve = solver.solve

    def short():
        solve()
        solver.out = _lid_out_row(lid_weight=0.9, F_step=900.0, dt=years)
        solver.out.lid_T_surface = solver.surface * move if at_range else solver.surface
        solver._solution = SimpleNamespace(lid_surface_stop=np.bool_(at_range))

    solver.solve = short
    for surface in surfaces:
        solver.surface = solver.parameters.boundary_conditions.surface_temperature = surface
        runner._solve_with_retry(row, interior, np.arange(3.0))
    return interior


@pytest.mark.physics_invariant
@pytest.mark.parametrize('move', [COLDER, WARMER], ids=['cools', 'warms'])
def test_a_surface_that_moves_through_its_range_is_no_stall(move, caplog):
    """A new lid cools through its range in 0.01 yr of a step of 1000 yr. The next atmosphere then
    starts at the new surface, so a row of such steps is progress. 130 of them cool a surface
    from 1500 K to 292 K or warm it from 700 K to 1523 K, and none gives a warning."""
    surfaces = (1500.0 if move < 1.0 else 700.0) * move ** np.arange(131.0)
    assert surfaces.min() > 290.0 and surfaces.max() < 1530.0
    interior = _short_steps(surfaces, move=move)
    assert interior.aragog_step_progress[-1] == (0.01, 1000.0, pytest.approx(surfaces[-1]))
    assert len(interior.aragog_step_progress) == 131
    assert 'of the interval this step asked for' not in caplog.text


@pytest.mark.parametrize('place', [0, 10, 19])
def test_one_short_step_of_another_kind_among_range_stops_is_no_stall(place):
    """A cooling lid can meet 1 other event. The 20 steps then cover 0.001 percent of the time,
    but only 1 of them is short for another reason than the range."""
    surfaces = 1500.0 * COLDER ** np.arange(19.0)
    interior = _short_steps(surfaces[:place])
    interior = _short_steps([1300.0], at_range=False, window=interior.aragog_step_progress)
    interior = _short_steps(surfaces[place:], window=interior.aragog_step_progress)
    window = interior.aragog_step_progress
    assert len(window) == 20
    assert window[place] == (0.01, 1000.0)
    assert [entry[2] for entry in window if len(entry) == 3] == pytest.approx(surfaces)


def test_stops_at_the_range_do_not_count_among_the_other_steps():
    """17 steps of 11 yr cover 1.1 percent of the time they ask for, above the limit of 1 percent.
    3 stops at the range do not change that. 3 such steps that end at another event bring the
    share to 0.94 percent, also with 30 stops at the range between them and the 17 steps."""
    from proteus.interior_energetics.aragog import InteriorStalledError

    surfaces, others = [1500.0, 1481.0, 1463.0], [(11.0, 1000.0)] * 17
    assert _short_steps(surfaces, window=others).aragog_step_progress[:17] == others
    between = [(0.01, 1000.0, 1500.0 * COLDER**n) for n in range(30)]
    for window in (others, others + between):
        assert len(
            _short_steps(surfaces[:2], at_range=False, window=window).aragog_solver.solves
        )
        with pytest.raises(
            InteriorStalledError, match='last 20 steps.*stopping at it'
        ) as error:
            _short_steps(surfaces, at_range=False, window=window)
        assert (
            'neither started outside the surface temperature range nor ended at a limit'
            in str(error.value)
        )


@pytest.mark.parametrize('count', [9, 10], ids=['minority', 'half'])
def test_range_stops_need_a_majority_for_the_range_message(count):
    """The long check stops at 200 steps. Only 90 or 100 of them end at the range."""
    from proteus.interior_energetics.aragog import InteriorStalledError

    cycle = [(20.0, 1000.0)] + [(0.01, 10.0)] * (19 - count) + [(0.01, 1000.0, 1490.0)] * count
    with pytest.raises(InteriorStalledError, match='last 200 steps.*stopping at it') as error:
        _short_steps([1500.0], window=(cycle * 10)[:-1])
    assert 'started outside or ended at' not in str(error.value)


@pytest.mark.parametrize(
    'moves',
    [
        [COLDER, WARMER, WARMER],
        [COLDER] * 20 + [WARMER] * 42,
        [COLDER] * 9 + [WARMER] * 10 + [None],
    ],
    ids=['narrow', 'wide and slow', 'with another step in each turn'],
)
def test_a_surface_that_goes_back_and_forth_is_a_stall(moves):
    """An atmosphere that sends the surface back holds the run at the same age. The run stops at
    step 200, whatever the size and the length of the cycle: 200 stops in 1 direction would cool
    the surface 12 times or warm it 3.3 times. Steps that cover 2 percent carry the run on."""
    from proteus.interior_energetics.aragog import InteriorStalledError

    def entries(number, years):
        surface, rows = 1500.0, []
        for n in range(number):
            move = moves[n % len(moves)]
            rows.append((years, 1000.0) if move is None else (years, 1000.0, surface))
            surface *= move or 1.0
        return rows

    assert COLDER**200 < 1 / 12 and WARMER**200 > 3.3
    window = entries(199, 0.01)
    assert len(_short_steps([1490.0], window=window[1:]).aragog_step_progress) == 199
    with pytest.raises(InteriorStalledError, match='last 200 steps.*between .* and .* K'):
        _short_steps([1490.0], window=window)
    going = _short_steps([1490.0], years=20.0, window=entries(400, 20.0))
    assert len(going.aragog_step_progress) == 200


@pytest.mark.parametrize(
    'window',
    [
        [(0.01, 1.0e7, 1500.0)] + [(200.0, 200.0)] * 198,
        [(200.0, 200.0)] * 174 + [(0.01, 1.0e6, 1500.0 * COLDER**n) for n in range(25)],
    ],
    ids=['full steps after a long one', 'closure after short full steps'],
)
def test_a_long_step_that_ends_early_does_not_outweigh_the_full_ones(window):
    """Each step counts alike in the long window. A closure ends a step of 1e7 yr after 0.01 yr,
    and the next 198 steps of 200 yr run in full: only 0.4 percent of the sum of the years, but
    99 percent of the steps. 1 full step of 10 yr in 200 does not save a run that stands still."""
    from proteus.interior_energetics.aragog import InteriorStalledError, _stalled_steps

    assert sum(row[0] for row in window) < 0.01 * sum(row[1] for row in window)
    for wait in ((0.0, 0.0, 1500.0), (0.01, 1000.0, 1500.0)):  # a step of 0 yr covers nothing
        assert len(_stalled_steps([wait] * 199 + [(10.0, 10.0)])) == 200
    for full in (1e-3, 0.5):  # a full step below 1 yr counts like a long one
        assert _stalled_steps([(full, full, 1500.0)] * 200) == []
    assert len(_short_steps([1090.0], window=window).aragog_step_progress) == 200
    still = [(10.0, 10.0)] + [(0.01, 1000.0, 1500.0)] * 198
    with pytest.raises(
        InteriorStalledError, match=r'last 200 steps.*\(0\.006%, on average 0\.501% of'
    ):
        _short_steps([1500.0], window=still)


@pytest.mark.parametrize(
    'rows, stalled',
    [
        ([(20.0, 1000.0)] * 20, False),
        ([(9.0, 1000.0)] * 20, True),
        ([(10.0, 1000.0)] * 20, False),
        ([(10.0, 10.0)] + [(0.01, 1000.0)] * 19, True),
        ([(0.0, 0.0)] * 20, True),
        ([(9.0, 1000.0)] * 19, False),
    ],
    ids=['2 %', '0.9 %', '1 %', '1 short full step', 'steps of 0 yr', '19 steps'],
)
def test_the_window_of_20_steps_counts_years(rows, stalled):
    """Steps that end at other events stop the run below 1 percent of the sum of their years. 1 full
    step of 10 yr is 5 percent of the steps, but 0.05 percent of the years."""
    from proteus.interior_energetics.aragog import _stalled_steps

    assert _stalled_steps(rows) == (rows if stalled else [])
    at_range = [(0.01, 1000.0, 1500.0)] * 30
    assert _stalled_steps(rows + at_range) == (rows if stalled else [])


def test_short_steps_that_end_at_another_event_are_a_stall(caplog):
    """The 20th short step in a row stops the run, also after 30 full steps, and each one gives
    a warning."""
    from proteus.interior_energetics.aragog import InteriorStalledError

    full = [(1000.0, 1000.0)] * 30
    _short_steps([1500.0] * 19, at_range=False, window=full)
    assert caplog.text.count('of the interval this step asked for') == 19
    for window in ((), full):
        with pytest.raises(InteriorStalledError, match='last 20 steps.*stopping at it'):
            _short_steps([1500.0] * 20, at_range=False, window=window)


def test_a_refused_lid_of_another_kind_gets_no_short_step():
    """Only a start outside the range runs again: a lid without a stable cover goes up at once."""
    from aragog.lid_balance import LidFluxError

    runner, interior, row = _step(1500.0)
    with patch.object(_Lid, 'solve', side_effect=LidFluxError('No stable lid cover')) as solve:
        with pytest.raises(LidFluxError, match='No stable lid cover'):
            runner.run_solver(row, interior, {}, write_data=False)
    assert solve.call_count == 1 and not interior.lid_started_outside


def test_starts_outside_in_a_row_count_under_the_rule_of_3_failures(tmp_path):
    """The first runs the short step. The second to the fourth fail, and the fourth stops the run.
    A step that starts inside ends the row: the next start outside is a first one again."""
    runner, interior, row = _step(1481.0)
    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    start = ZeroHelpfileRow() | _make_run_interior_state()[1] | row
    history = pd.DataFrame([start | {'Time': AGE - 1000.0}])
    interior.aragog_fail_count, solver = 0, interior.aragog_solver

    def call():
        """One interior step from the same row with the range set again."""
        solver.parameters.solver.end_time = AGE + 1000.0
        solver.parameters.boundary_conditions.open_surface_range = LID_SURFACE_RANGE
        solver._S0, solver._lid_init = np.arange(3.0), 'lid'
        now = dict(start)
        wrapper.run_interior(
            {'output': str(tmp_path)}, config, history, now, interior, write_data=False
        )
        return now

    with (
        patch('proteus.interior_energetics.aragog.AragogRunner', return_value=runner),
        patch('proteus.interior_energetics.timestep.next_step', return_value=42.0),
        patch.object(wrapper, 'lid_flux_provider', return_value=None),
    ):
        assert call()['lid_range_heat'] < 0.0 and interior.aragog_fail_count == 0
        for failures in (1, 2):
            now = call()
            assert interior.aragog_fail_count == failures
            assert now['lid_range_heat'] == 0.0 and now['interior_converged'] == -1.0
        solver.surface = 1500.0
        assert call()['lid_range_heat'] == 0.0 and interior.aragog_fail_count == 0
        solver.surface = 1481.0
        assert call()['lid_range_heat'] < 0.0
        call(), call()
        with pytest.raises(entropy_solver.LidRangeError):
            call()
    assert interior.aragog_fail_count == 3
    assert len(solver.solves) == 2 + 1 + 1 + 1 + 2 + 1 + 1 + 1


@pytest.mark.parametrize('surface', [1481.0, 1509.1], ids=['colder', 'warmer'])
def test_the_column_after_the_short_step_puts_the_surface_back_inside(surface):
    """The next atmosphere is solved at the surface of the short step, so the step after it takes
    the range around that surface and its whole length."""
    runner, interior, row = _step(surface)
    solver = interior.aragog_solver
    time, got = runner.run_solver(row, interior, {}, write_data=False)
    bc = solver.parameters.boundary_conditions
    for name, value in dict(
        outer_boundary_condition=4,
        subgrid_lid=True,
        lid_mush_base=True,
        lid_delta_on=0.02,
        equilibrium_temperature=None,
    ).items():
        setattr(bc, name, value)
    solver.parameters.energy = SimpleNamespace(tidal_array=None)
    solver.solution, interior.tides = None, np.zeros(3)
    row.update(
        _row(0.9),
        **got,
        Time=time,
        T_surf=got['lid_T_surface'],
        T_eqm=255.0,
        atm_converged=1.0,
        atm_fluxes_carried=0.0,
        F_atm_slope=0.02,
        lid_surface_share=0.8,
        lid_F_open=0.0,
    )
    AragogRunner.update_solver(1000.0, row, interior, atmosphere='agni')
    assert bc.surface_temperature == surface
    assert bc.open_surface_range == LID_SURFACE_RANGE
    solver._S0, solver.solves = np.arange(3.0), []
    end, got = runner.run_solver(row, interior, {}, write_data=False)
    assert end - time == pytest.approx(1000.0, rel=1e-9)
    assert len(solver.solves) == 1 and got['lid_range_heat'] == 0.0
    assert not interior.lid_started_outside


def _history(heat, flow):
    """Rows with the heat error [J] of short steps and the surface heat [J], into the mantle."""
    return pd.DataFrame({'lid_range_heat': heat, 'step_dE_F_int_J': flow})


@pytest.mark.physics_invariant
@settings(deadline=None)
@given(errors=st.lists(st.floats(-1.0e28, 1.0e28), min_size=1, max_size=5))
def test_the_run_reports_the_sum_of_the_sizes_in_percent_of_the_heat_lost(errors):
    """Errors of both signs do not cancel; the planet lost 2e30 J net of 1e30 J that it gained."""
    n = len(errors)
    rows = _history([0.0, *errors], [1.0e30, *([-3.0e30 / n] * n)])
    total = sum(map(abs, errors))
    with patch.object(wrapper.log, 'warning') as warning:
        wrapper.summarise_lid_range(rows)
    assert warning.call_count == (total > 0.0)
    if total:
        text, *values = warning.call_args.args
        assert values == pytest.approx([total, total / 2.0e28], rel=1e-9)
        assert '%' in text % tuple(values)
        assert 'initial F_atm' in text


@pytest.mark.parametrize('flow', [1.0e30, 0.0, float('nan')], ids=['gain', 'none', 'unknown'])
def test_a_planet_without_a_known_heat_loss_reports_no_percentage(flow, caplog):
    """A net gain, no exchange or an unknown one has no share; the heat in J is still named."""
    with caplog.at_level(logging.WARNING):
        wrapper.summarise_lid_range(_history([0.0, -2.0e26], [0.0, flow]))
    (text,) = [r.getMessage() for r in caplog.records]
    assert '2e+26 J' in text
    assert 'nan %' in text


@pytest.mark.parametrize(
    ('heat', 'flow', 'size'),
    [
        ([-2.0e26, 0.0], [-1.0e30, float('nan')], '2e+26 J'),
        ([-2.0e26, float('nan')], [-1.0e30, -1.0e30], 'nan J'),
    ],
    ids=['loss', 'error'],
)
def test_an_unknown_value_beside_known_ones_is_not_left_out(heat, flow, size, caplog):
    """A sum over the known rows alone would look like a complete one."""
    with caplog.at_level(logging.WARNING):
        wrapper.summarise_lid_range(_history(heat, flow))
    (text,) = [r.getMessage() for r in caplog.records]
    assert 'nan %' in text
    assert f'add up to {size},' in text


@pytest.mark.parametrize(
    'rows', [_history([0.0, 0.0], [-1.0, -1.0]), pd.DataFrame({'Time': [1.0]}), None]
)
def test_a_run_without_such_a_step_reports_nothing(rows, caplog):
    """Also a run of another interior module or without a row gives no line."""
    wrapper.summarise_lid_range(rows)
    assert caplog.records == []
    wrapper.summarise_lid_range(_history([0.0, -3.0], [-1.0, -1.0]))
    assert len(caplog.records) == 1


def test_the_row_has_the_heat_error_and_a_resume_reads_a_missing_one_as_zero():
    """A run written without the column had no such step, and a skipped call books none."""
    from proteus.utils.coupler import RESUMABLE_ZERO_FILL_KEYS

    assert 'lid_range_heat' in GetHelpfileKeys()
    assert 'lid_range_heat' in RESUMABLE_ZERO_FILL_KEYS
    row = {'lid_range_heat': -1.0e25}
    wrapper._skip_aragog_call(row)
    assert row['lid_range_heat'] == 0.0


def test_a_new_run_has_no_earlier_start_outside():
    """The interior state of a fresh run allows the short step."""
    from proteus.interior_energetics.common import Interior_t

    first, second = Interior_t(nlev_b=5), Interior_t(nlev_b=5)
    first.lid_started_outside = True  # each run has its own state
    assert second.lid_started_outside is False
    assert second.aragog_fail_count == 0


@pytest.mark.physics_invariant
def test_short_step_tangent_and_next_atmosphere_balance(monkeypatch):
    """Compare a frozen, fully covered lid with the grey balance at the same base.

    The tangent at 1500 K extrapolates far below that temperature. The next
    atmosphere solve finds its own surface temperature at the same base.
    """
    from aragog.lid_balance import SurfaceLaw, at_cover
    from scipy.optimize import brentq

    from proteus.atmos_clim.common import lid_open_fields
    from proteus.atmos_clim.dummy import RunDummyAtm
    from proteus.utils.constants import const_sigma

    base, conductance, column = 1400.0, 10.0, 1500.0
    absorbed = const_sigma * 300.0**4
    initial = const_sigma * column**4 - absorbed
    slope = 4 * const_sigma * column**3
    runner, interior, row = _step(column)
    row.update(F_atm=initial, T_surf=column, boundary_layer_conductivity=2.0)
    fields, guard = lid_open_fields(row, slope)
    solver = interior.aragog_solver
    bc = solver.parameters.boundary_conditions
    bc.open_surface_slope = fields['open_surface_slope']
    row.update(
        lid_slope_applied=bc.open_surface_slope, lid_slope_source=1, lid_slope_guard=guard
    )
    solve = solver.solve

    def solve_at_full_cover():
        """Use the Aragog surface balance on both attempts at fixed base temperature."""
        law = SurfaceLaw(
            initial,
            bc.open_surface_slope,
            fields['open_skin_conductance'],
            base - column,
            0.0,
            0.0,
            0.0,
            1.0,
        )
        balance = at_cover(law, conductance, 1.0)
        solver.surface = base - balance.drop
        solve()
        solver.out = _lid_out_row(lid_weight=1.0, F_step=balance.net, dt=solver.out.dt_actual)
        solver.out.lid_T_surface = solver.surface
        solver.out.lid_T_base = base
        solver.out.lid_conductance = conductance

    monkeypatch.setattr(solver, 'solve', solve_at_full_cover)
    time, result = runner.run_solver(row, interior, {}, write_data=False)
    assert time - AGE == pytest.approx(SHORTEST)
    assert solver.surface == pytest.approx(1129.14, abs=0.01)
    assert result['F_int'] == pytest.approx(2708.62, abs=0.01)
    assert result['lid_F_predicted'] == pytest.approx(result['F_int'], rel=1e-10)
    exact = brentq(
        lambda t: const_sigma * t**4 - absorbed - conductance * (base - t), 300.0, base
    )
    true_flux = conductance * (base - exact)
    scale = AREA * SHORTEST * secs_per_year
    error = (result['F_int'] - true_flux) * scale
    assert error == pytest.approx(-1.6601054e28, rel=1e-7)
    assert abs(error) > abs(result['step_dE_F_int_J'])
    assert result['lid_range_heat'] == pytest.approx((result['F_int'] - initial) * scale)
    assert abs(result['lid_range_heat']) > 50 * abs(error)

    config = SimpleNamespace(
        atmos_clim=SimpleNamespace(
            dummy=SimpleNamespace(gamma=0.0, height_factor=1.0),
            surf_greyalbedo=0.0,
            surface_d=0.01,
            surf_state='skin',
        ),
        orbit=SimpleNamespace(s0_factor=1.0, zenith_angle=0.0),
        planet=SimpleNamespace(prevent_warming=False),
        escape=SimpleNamespace(effective_hill_clamp=False),
    )
    row.update(result)
    row.update(
        albedo_pl=0.0,
        F_ins=absorbed,
        atm_kg_per_mol=0.029,
        gravity=9.8,
        R_int=6.4e6,
        P_surf=1.0,
        boundary_layer_conductivity=2.0,
    )
    next_column = RunDummyAtm({}, config, row)
    assert next_column['T_surf'] == pytest.approx(exact, abs=1e-6)
    assert next_column['F_atm'] == pytest.approx(true_flux, rel=1e-9)
