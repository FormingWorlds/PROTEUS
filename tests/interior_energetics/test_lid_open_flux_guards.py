"""Aragog boundary of the open lid part and the T_magma clip guard of a lid step."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from proteus.atmos_clim.common import (
    LID_SLOPE_GUARD_SIZE,
    lid_flux_secant,
    lid_open_slope,
)
from proteus.interior_energetics.aragog import AragogRunner
from proteus.interior_energetics.wrapper import (
    _magma_reference,
    guard_lid_remnant,
    guard_t_magma_clip,
)
from proteus.utils.constants import const_sigma
from proteus.utils.coupler import ZeroHelpfileRow
from tests.atmos_clim.test_common import _row
from tests.interior_energetics.test_lid_open_flux_coupled import NAMES, RUNS

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]


def _runner_bc(lid=True):
    bc = SimpleNamespace(
        outer_boundary_condition=4,
        subgrid_lid=lid,
        lid_mush_base=lid,
        outer_boundary_value=None,
        lid_surface_flux_cap=-1.0,
        lid_surface_flux_slope=-1.0,
        open_surface_slope=-1.0,
        equilibrium_temperature=None,
        surface_temperature=-1.0,
    )
    params = SimpleNamespace(
        solver=SimpleNamespace(start_time=None, end_time=None),
        boundary_conditions=bc,
        energy=SimpleNamespace(tidal_array=None),
    )
    interior_o = SimpleNamespace(
        aragog_solver=SimpleNamespace(parameters=params, solution=None), tides=np.zeros(3)
    )
    return bc, interior_o


@pytest.mark.parametrize(('w', 'lid'), [(0.0, True), (0.4, True), (0.4, False)])
def test_update_solver_passes_the_open_conductance_of_a_live_lid(w, lid):
    """A live lid gets the open slope of the row and the guard column; the held surface is the
    one ``surface_temperature`` field, and no lid surface field is written."""
    bc, interior_o = _runner_bc(lid)
    row = _row(w, G=21.9, T_b=1440.0, T_surf=727.3, F_atm=7000.0, lid_F_open=165000.0)
    row.update(Time=30000.0, T_eqm=255.0)
    hf_all = pd.DataFrame(
        {'Time': [29975.0, 30000.0], 'T_surf': [717.3, 727.3], 'F_atm': [6500.0, 7000.0]}
    )
    AragogRunner.update_solver(25.0, row, interior_o, hf_all=hf_all, atmosphere='dummy')
    assert not hasattr(bc, 'lid_surface_temperature')
    assert bc.surface_temperature == row['T_surf']
    if lid:
        F_p, code = lid_open_slope(row, lid_flux_secant(hf_all, row)[0])
        assert bc.open_surface_slope == F_p
        assert F_p > 0.0
        assert row['lid_slope_guard'] == code
        assert bc.open_skin_conductance == pytest.approx(200.0)
        if w > 0:
            assert bc.lid_surface_flux_cap == pytest.approx(21.9 * (1440.0 - 727.3), rel=1e-14)
        else:
            assert bc.lid_surface_flux_cap is None
            assert bc.open_lid_flux == bc.open_lid_conductance == 0.0
    else:
        assert bc.open_surface_slope is None
        assert row['lid_slope_guard'] == 0


@pytest.mark.parametrize(('T_prev', 'slope'), [(527.3, 70.0), (927.3, 100.0)])
def test_update_solver_cuts_the_slope_at_the_grey_secant_of_the_last_2_rows(T_prev, slope):
    """The size cut of the open response uses the surface of the row before. After a warming
    step a slope between the grey secant over the 2 rows and the grey tangent at T_surf is cut
    to that secant; after a cooling step a slope between the tangent and the larger secant
    passes uncut."""
    bc, interior_o = _runner_bc()
    T_s = 727.3
    row = _row(0.4, G=21.9, T_b=1440.0, T_surf=T_s, F_atm=7000.0, lid_F_open=165000.0)
    row.update(Time=30000.0, T_eqm=255.0)
    F_prev = 7000.0 - slope * (T_s - T_prev)
    hf_all = pd.DataFrame(
        {
            'Time': [29975.0, 30000.0],
            'T_surf': [T_prev, T_s],
            'F_atm': [F_prev, 7000.0],
            'T_magma': [3000.0, 3000.0],
        }
    )
    assert lid_flux_secant(hf_all, row)[0] == pytest.approx(slope, rel=1e-12)
    secant = const_sigma * (T_s**4 - T_prev**4) / (T_s - T_prev)
    tangent = 4.0 * const_sigma * T_s**3
    assert min(secant, tangent) < slope < max(secant, tangent)
    AragogRunner.update_solver(25.0, row, interior_o, hf_all=hf_all, atmosphere='dummy')
    cut = slope > secant
    assert row['lid_slope_guard'] == (LID_SLOPE_GUARD_SIZE if cut else 0)
    want = secant * (1.0 - 1e-12) if cut else slope
    assert bc.open_surface_slope == pytest.approx(
        lid_open_slope(row, want, T_prev)[0], rel=1e-9
    )


def test_update_solver_cuts_the_slope_with_the_end_of_its_own_secant():
    """The call site passes the slope and its other end as one pair from lid_flux_secant: a
    secant whose row before lies at 527.3 K is cut to the grey secant over 527.3 to 727.3 K,
    whatever the frame holds."""
    bc, interior_o = _runner_bc()
    T_s, T_o = 727.3, 527.3
    row = _row(0.4, G=21.9, T_b=1440.0, T_surf=T_s, F_atm=7000.0, lid_F_open=165000.0)
    row.update(Time=30000.0, T_eqm=255.0)
    secant = const_sigma * (T_s**4 - T_o**4) / (T_s - T_o)
    with patch('proteus.atmos_clim.common.lid_flux_secant', return_value=(70.0, T_o)):
        AragogRunner.update_solver(25.0, row, interior_o, hf_all=None, atmosphere='dummy')
    assert row['lid_slope_guard'] == LID_SLOPE_GUARD_SIZE
    assert bc.open_surface_slope == pytest.approx(
        lid_open_slope(row, secant * (1.0 - 1e-12), T_o)[0], rel=1e-9
    )


def test_a_live_lid_without_any_usable_slope_holds_the_atmosphere_flux():
    """The first call uses a constant atmosphere flux when no temperature pair exists."""
    bc, interior_o = _runner_bc()
    row = _row(0.4, G=21.9, T_b=1440.0, T_surf=727.3, F_atm=7000.0, lid_F_open=165000.0)
    row.update(Time=30000.0, T_eqm=255.0)
    AragogRunner.update_solver(25.0, row, interior_o, hf_all=None)
    assert bc.open_surface_slope == 0.0
    assert bc.outer_boundary_value == row['F_atm']
    assert row['lid_slope_guard'] == 6


@pytest.mark.parametrize(
    ('prev_w', 'w', 'w_max', 'stops'),
    [
        (0.0, 0.0, 0.0, False),
        (0.0, 0.0, math.nan, False),
        (0.2, 0.0, 0.0, True),
        (0.0, 0.3, 0.3, True),
        (0.0, 0.3, 0.0, True),
        (0.0, 0.0, 0.05, True),
        (0.0, 1e-9, 0.0, True),
        (1e-9, 0.0, 0.0, True),
        (0.0, 0.0, 1e-9, True),
    ],
)
def test_a_t_magma_clip_stops_only_with_a_live_lid_in_the_step(prev_w, w, w_max, stops):
    """A clip in a step where a lid acts (weight above 0 at the start, the end or an accepted
    state) stops the run with the clipped value; elsewhere it is counted."""
    row = {'Time': 9.7e6, 'T_magma': 1600.0, 'lid_weight': w, 'lid_weight_max': w_max}
    before = pd.DataFrame({'lid_weight': [0.9 - prev_w, prev_w]})  # the last row counts
    with patch('proteus.interior_energetics.wrapper.UpdateStatusfile') as status:
        if stops:
            with pytest.raises(RuntimeError, match=r'T_magma clip from 4709\.61 K') as err:
                guard_t_magma_clip({}, before, row, 4709.61, save_history=False)
            status.assert_called_once_with({}, 21, reason=str(err.value))
        else:
            guard_t_magma_clip({}, before, row, 4709.61)
            assert row['T_magma_clipped'] == 1
            status.assert_not_called()


@pytest.mark.parametrize('save', [True, False])
def test_a_stop_at_a_clip_keeps_the_rows_and_the_reason(tmp_path, save):
    """The rows before the clipped step and the reason are on disk for the diagnosis, except where
    the caller keeps the file of an impact that is not recorded."""
    before = pd.DataFrame([ZeroHelpfileRow() | {'Time': 90.0, 'lid_weight': 0.94}])
    row = {'Time': 100.0, 'T_magma': 1600.0, 'lid_weight': 0.0}
    with pytest.raises(RuntimeError, match='T_magma clip') as err:
        guard_t_magma_clip({'output': str(tmp_path)}, before, row, 4709.61, save)
    assert (tmp_path / 'status').read_text().splitlines() == ['21', str(err.value)]
    table = tmp_path / 'runtime_helpfile.csv'
    assert table.exists() == save
    if save:
        assert pd.read_csv(table, sep='\t').lid_weight.tolist() == [0.94]


def test_a_row_without_lid_columns_counts_the_clip():
    """A row without lid columns flags the clip and does not stop."""
    row = {'Time': 1.0, 'T_magma': 3000.0}
    with patch('proteus.interior_energetics.wrapper.UpdateStatusfile') as status:
        guard_t_magma_clip({}, pd.DataFrame({'Time': [0.5]}), row, 3100.0)
    assert row['T_magma_clipped'] == 1
    assert status.call_count == 0


def _steps(heat, loss, radius=6.4e6):
    """Rows with the heat that remnants gained [J/m²] and a surface heat [J/m²] on a planet of ``radius`` [m].
    A row stores the radius after its structure update; its step ran on that of the row before."""
    rows = pd.DataFrame({'lid_lost_heat': heat, 'R_int': radius}, dtype=float)
    ran = rows.R_int.shift().fillna(rows.R_int)
    return rows.assign(step_dE_F_int_J=4.0 * np.pi * ran**2 * np.array(loss, dtype=float))


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('before', 'now', 'stops'),
    [
        ((), 0.0, False),
        ((), 2.9e8, False),
        ((), 3.1e8, True),
        ((4.0e8, 4.0e8), 0.9e8, False),
        ((4.0e8, 4.0e8), 1.1e8, True),
        ((5.0e8,), 0.0, False),
        ((0.0,), math.nan, True),
        ((0.0, math.inf), 0.0, True),
        ((math.nan, 0.0), 0.0, True),
        ((4.0e8,), 1.9e8, False),
    ],
)
def test_the_heat_of_the_remnants_stays_below_a_thousandth_of_the_loss(before, now, stops):
    """Each step loses 3e11 J/m2, so the limit is 3e8 J/m2 of remnant heat per step of the run.
    The heat of every row counts, not that of the last one alone, and a heat that is not known
    stops the run."""
    steps, row = _steps(before, [-3.0e11] * len(before)), _steps([now], [-3.0e11])
    row = row.iloc[0].to_dict() | {'Time': 9.7e6}
    with patch('proteus.interior_energetics.wrapper.UpdateStatusfile') as status:
        if stops:
            with pytest.raises(RuntimeError, match='cold lid below open melt'):
                guard_lid_remnant({}, steps, row, save_history=False)
            assert [c.args[1] for c in status.call_args_list] == [21]
        else:
            guard_lid_remnant({}, steps, row)
            status.assert_not_called()


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('heat', 'loss', 'radius', 'stops'),
    [
        ((2.9e8, 0.0), (-3.0e11, 1.0e11), 6.4e6, True),
        ((1.0e8,), (3.0e11,), 6.4e6, True),
        ((3.1e8, 0.0), (-3.0e11, -0.05e11), (6.4e6, 6.336e6), True),
        ((3.0e8, 0.0), (-3.0e11, -0.05e11), (6.4e6, 6.528e6), False),
        ((0.0, 2.9e8, 0.0), (0.0, -3.0e11, -0.05e11), (5.0e6, 6.4e6, 6.4e6), False),
        ((0.0, 0.0, 7.0e8), (-3.0e11,) * 3, (5.0e6, 6.4e6, 6.4e6), True),
        ((1.0, 0.0), (-3.0e11,) * 2, (math.nan, 6.4e6), True),
        ((1.0, 0.0), (-3.0e11,) * 2, (0.0, 6.4e6), True),
        ((0.0, 0.0), (-3.0e11,) * 2, (math.nan, 6.4e6), False),
        ((1.0, 0.0), (-3.0e11, math.nan), 6.4e6, True),
        ((1.0, 0.0), (-3.0e11, -math.inf), 6.4e6, True),
        ((0.0, 0.0), (-3.0e11, math.nan), 6.4e6, False),
    ],
    ids=[
        'warming after a remnant',
        'net gain',
        'planet shrinks',
        'planet grows',
        'remnant before an impact',
        'remnant after an impact',
        'remnant without a radius',
        'remnant at a radius of 0',
        'no remnant and no radius',
        'loss not known',
        'loss without a limit',
        'no remnant and a loss not known',
    ],
)
def test_the_remnant_limit_counts_each_step_at_its_own_area_and_only_a_net_loss(
    heat, loss, radius, stops
):
    """A step that warms the planet lowers the loss of the run, and a planet that gained heat lost
    none. The heat of a step belongs to the surface it ran on, not to the present or the first
    one: an impact that grows the planet from 5000 to 6400 km adds nothing to an older remnant. A
    remnant stops the run where its area or the loss of the run is not known."""
    steps = _steps(heat, loss, radius)
    row = steps.iloc[-1].to_dict() | {'Time': 9.7e6}
    before = steps.iloc[:-1] if len(steps) > 1 else None  # no rows before the first step
    if before is not None:
        row['R_int'] = before.R_int.iloc[-1]  # the structure update comes after the check
    with patch('proteus.interior_energetics.wrapper.UpdateStatusfile') as status:
        if stops:
            with pytest.raises(RuntimeError, match='cold lid below open melt'):
                guard_lid_remnant({}, before, row, save_history=False)
        else:
            guard_lid_remnant({}, before, row, save_history=False)
    assert status.call_count == stops


@pytest.mark.parametrize('row', [{}, {'R_int': 6.4e6, 'step_dE_F_int_J': 0.0}])
def test_a_run_without_a_remnant_passes_the_heat_limit(row):
    """Rows of a run without the lid have no remnant, whatever the planet lost. The same row with
    a remnant stops the run."""
    row = dict(row, Time=0.0)
    with patch('proteus.interior_energetics.wrapper.UpdateStatusfile') as status:
        guard_lid_remnant({}, pd.DataFrame(), row)
        assert status.call_count == 0
        with pytest.raises(RuntimeError, match='cold lid below open melt'):
            guard_lid_remnant({}, pd.DataFrame(), row | {'lid_lost_heat': 1.0}, False)
    assert status.call_count == 1


@pytest.mark.physics_invariant
def test_the_remnant_limit_does_not_depend_on_the_number_of_rows():
    """A step that is cut in parts gains and loses the same heat in sum, so the decision is the
    same. A remnant that only lives on gains nothing: rows of it with their heat so far do not
    add to the sum."""
    hypothesis = pytest.importorskip('hypothesis')
    st = hypothesis.strategies

    @hypothesis.settings(derandomize=True, deadline=None, max_examples=100)
    @hypothesis.given(
        share=st.one_of(st.floats(1.0e-6, 0.99), st.floats(1.01, 100.0)),
        loss=st.floats(1.0e6, 1.0e14),
        parts=st.lists(st.floats(0.01, 1.0), min_size=1, max_size=6),
    )
    def check(share, loss, parts):
        part = np.array(parts) / sum(parts)
        steps = _steps(share * 1.0e-3 * loss * part, -loss * part[::-1])
        steps['lid_remnant_heat'] = share * 1.0e-3 * loss
        row = steps.iloc[-1].to_dict() | {'Time': 1.0e4}
        stopped = False
        with patch('proteus.interior_energetics.wrapper.UpdateStatusfile') as status:
            try:
                guard_lid_remnant({}, steps.iloc[:-1], row, save_history=False)
            except RuntimeError as err:
                stopped = 'cold lid below open melt' in str(err)
        assert stopped == (share > 1.0)
        assert status.call_count == stopped

    check()


def test_an_accepted_state_out_of_the_tables_ends_the_run():
    """The Aragog error for an accepted state outside the EOS tables is passed up with
    status 21; it is not absorbed as a failed step that keeps the previous state."""
    from aragog.solver.entropy_solver import AcceptedStateRangeError

    from proteus.interior_energetics.wrapper import run_interior
    from tests.interior_energetics.test_wrapper import (
        _make_run_interior_config,
        _make_run_interior_state,
        _mock_interior_o,
    )

    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    hf_all, hf_row = _make_run_interior_state()
    interior_o = _mock_interior_o()
    interior_o.ic = 2
    runner = MagicMock()
    runner.run_solver.side_effect = AcceptedStateRangeError('cell 48 entropy 1e5 at t=1 yr')
    with (
        patch('proteus.interior_energetics.aragog.AragogRunner', return_value=runner),
        patch('proteus.interior_energetics.wrapper.UpdateStatusfile') as status,
        patch('proteus.interior_energetics.wrapper.update_planet_mass'),
        patch('proteus.interior_energetics.timestep.next_step', return_value=10.0),
        pytest.raises(AcceptedStateRangeError, match='cell 48'),
    ):
        run_interior({}, config, hf_all, dict(hf_row), interior_o, MagicMock())
    assert interior_o.aragog_fail_count == 0
    assert 21 in [c.args[1] for c in status.call_args_list]


def _range_solver(fail_attempts, n_total):
    """A scripted solver whose solve() raises AcceptedStateRangeError on the given attempts."""
    from aragog.solver.entropy_solver import AcceptedStateRangeError

    from tests.interior_energetics.test_aragog import _retry_out, _retry_solver

    solver, calls = _retry_solver([_retry_out(0)] * n_total)
    record = solver.solve.side_effect

    def solve():
        record()
        if len(calls) in fail_attempts:
            raise AcceptedStateRangeError(f'cell 48 out of the tables at attempt {len(calls)}')

    solver.solve.side_effect = solve
    return solver, calls


def test_a_state_out_of_the_tables_retries_with_half_the_step(monkeypatch):
    """An attempt whose accepted state leaves the EOS tables is a failed attempt: the ladder
    halves the step, and a later attempt inside the tables is the result."""
    from tests.interior_energetics.test_aragog import _retry_runner

    solver, calls = _range_solver({1, 2}, 4)
    solver._S0, solver._last_compression_J = np.array([1.0, 2.0]), 3.5
    starts = []
    fail = solver.solve.side_effect

    def solve_from_a_state():
        # each attempt records its start, then moves the state as a failed solve does
        starts.append((solver._S0.copy(), solver._last_compression_J))
        solver._S0, solver._last_compression_J = np.array([9.0, 9.0]), -1.0
        fail()

    solver.solve.side_effect = solve_from_a_state
    runner, interior_o, hf_row = _retry_runner(solver, monkeypatch)
    out = runner._solve_with_retry(hf_row, interior_o)
    assert out.status == 0
    assert [round(c['dt'], 6) for c in calls] == [100.0, 50.0, 25.0]
    assert solver.reset.call_count == 2
    for S0, compression in starts:
        np.testing.assert_array_equal(S0, [1.0, 2.0])
        assert compression == starts[0][1]


@pytest.mark.parametrize(
    'first', [dict(cvode_flag=-1, cvode_flag_name='TOO_MUCH_WORK'), dict(cvode_flag=-4)]
)
def test_a_retry_after_a_state_out_of_the_tables_runs_at_the_base_controls(monkeypatch, first):
    """After a stiff or another failed attempt, the attempt that follows a state out of the
    tables runs at half the step with the base rtol, step budget and atol scale."""
    from tests.interior_energetics.test_aragog import (
        _RETRY_BASE_MAX_STEPS,
        _RETRY_BASE_RTOL,
        _retry_out,
        _retry_runner,
        _retry_solver,
    )

    solver, calls = _retry_solver([_retry_out(-1, **first), _retry_out(0)])
    from aragog.solver.entropy_solver import AcceptedStateRangeError

    record = solver.solve.side_effect

    def solve():
        record()
        if len(calls) == 2:
            raise AcceptedStateRangeError('cell 48 out of the tables at attempt 2')

    solver.solve.side_effect = solve
    runner, interior_o, hf_row = _retry_runner(solver, monkeypatch)
    out = runner._solve_with_retry(hf_row, interior_o)
    assert out.status == 0
    assert len(calls) == 3
    assert (calls[1]['rtol'], calls[1]['max_steps'], calls[1]['atol_sf']) != (
        _RETRY_BASE_RTOL,
        _RETRY_BASE_MAX_STEPS,
        1.0,
    )
    assert calls[2]['dt'] < calls[1]['dt']
    assert calls[2]['rtol'] == _RETRY_BASE_RTOL
    assert calls[2]['max_steps'] == _RETRY_BASE_MAX_STEPS
    assert calls[2]['atol_sf'] == calls[0]['atol_sf']


def test_a_state_out_of_the_tables_on_every_attempt_stops_the_run(monkeypatch):
    """When the last attempt still leaves the tables the error reaches the caller, which stops
    the run with status 21; no attempt outside the tables is accepted."""
    from aragog.solver.entropy_solver import AcceptedStateRangeError

    from tests.interior_energetics.test_aragog import _retry_runner

    solver, calls = _range_solver(set(range(1, 20)), 10)
    runner, interior_o, hf_row = _retry_runner(solver, monkeypatch)
    with pytest.raises(AcceptedStateRangeError, match='attempt 6'):
        runner._solve_with_retry(hf_row, interior_o)
    assert [round(c['dt'], 6) for c in calls] == [100.0, 50.0, 25.0, 12.5, 6.25, 3.125]
    solver.get_state.assert_not_called()


def test_a_state_out_of_the_tables_after_a_stiff_failure_stops_on_the_widened_ladder(
    monkeypatch,
):
    """After a stiff first attempt the ladder has 8 attempts; when every later attempt leaves
    the tables the error of the 8th reaches the caller."""
    from aragog.solver.entropy_solver import AcceptedStateRangeError

    from tests.interior_energetics.test_aragog import _retry_out, _retry_runner

    solver, calls = _range_solver(set(range(2, 20)), 12)
    stiff = _retry_out(-1, cvode_flag=-1, cvode_flag_name='TOO_MUCH_WORK')
    solver.get_state.side_effect = [stiff] + [_retry_out(0)] * 12
    runner, interior_o, hf_row = _retry_runner(solver, monkeypatch)
    with pytest.raises(AcceptedStateRangeError, match='attempt 8'):
        runner._solve_with_retry(hf_row, interior_o)
    assert len(calls) == 8


@pytest.mark.parametrize(
    ('prev_w', 'w_end', 'T_magma', 'stops', 'clipped'),
    [
        (0.3, 0.0, 3500.0, True, None),
        (0.0, 0.3, 3500.0, True, None),
        (0.0, 0.0, 3500.0, False, 1),
        (0.3, 0.0, 3005.0, False, 0),
    ],
)
def test_run_interior_guards_the_t_magma_clip_of_a_lid_step(
    prev_w, w_end, T_magma, stops, clipped
):
    """At its call site in run_interior: a clip where the previous row or the end of the step
    has a live lid stops the run with status 21; without a lid the clip is counted; a step
    without a clip counts 0."""
    from proteus.interior_energetics.common import Interior_t
    from proteus.interior_energetics.wrapper import run_interior
    from tests.interior_energetics.test_wrapper import (
        _make_run_interior_config,
        _make_run_interior_state,
    )

    config = _make_run_interior_config(prevent_warming=False)
    hf_all, hf_row = _make_run_interior_state(prev_f_int=1.0)
    hf_all['lid_weight'] = prev_w
    hf_row.update(lid_weight=w_end, lid_weight_max=0.0)
    out = {
        'T_magma': T_magma,
        'T_surf': 2805.0,
        'Phi_global': 0.7,
        'F_int': 2.0,
        'M_mantle': 4.0e24,
        'M_mantle_liquid': 1.0e24,
        'M_mantle_solid': 3.0e24,
        'M_core': 2.0e24,
    }
    interior_o = Interior_t(nlev_b=10)
    interior_o.ic = 2
    with (
        patch('proteus.interior_energetics.dummy.run_dummy_int', return_value=(110.0, out)),
        patch('proteus.interior_energetics.wrapper.update_planet_mass'),
        patch('proteus.interior_energetics.wrapper.UpdateStatusfile') as status,
    ):
        if stops:
            call = config, hf_all, hf_row, interior_o, MagicMock()
            with pytest.raises(RuntimeError, match=r'T_magma clip from 3500\.00 K'):
                run_interior({}, *call, verbose=False, save_history_on_error=False)
            assert [c.args[1] for c in status.call_args_list] == [21]
        else:
            run_interior({}, config, hf_all, hf_row, interior_o, MagicMock(), verbose=False)
            assert hf_row['T_magma_clipped'] == clipped
            status.assert_not_called()


# At nearly full cover on a 3.1 Earth mass planet, the lid base is 180 K below the top node.
OPENING = {
    'Time': 1249629.4062815597,
    'T_magma': 1844.1150712999538,
    'T_surf': 1838.9744904291279,
    'Phi_global': 0.002941865117521555,
    'F_int': 86.28287761836106,
    'lid_weight': 0.9999977432069707,
    'lid_T_base': 1844.1146640583097,
    'lid_T_node': 2024.5661448581695,
}


# A synthetic row with a lid base above the stored T_magma: a blend of a field that is not
# checked would raise the reference to 1800 K.
HOT_BASE = dict(T_magma=1500.0, lid_T_base=1800.0, lid_T_node=1600.0, lid_weight=1.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'field, value',
    [
        (field, value)
        for field, bound in dict(
            new_cover=1.5, lid_weight=1.5, lid_T_base=0.0, lid_T_node=0.0
        ).items()
        for value in (bound, -0.5, -math.inf, math.inf, math.nan, None)
    ]
    + [('lid_weight', 0.0)],
)
def test_incomplete_lid_data_cannot_increase_the_rise_reference(field, value):
    """A missing or invalid field, or a row without a lid, keeps the stored temperature."""
    row, cover = dict(HOT_BASE), {'lid_weight': 0.05}
    assert _magma_reference(pd.Series(row), cover) > HOT_BASE['T_magma']
    target, key = (cover, 'lid_weight') if field == 'new_cover' else (row, field)
    target[key] = value
    if value is None:
        del target[key]
    assert _magma_reference(pd.Series(row), cover) == HOT_BASE['T_magma']
    if field in ('lid_weight', 'lid_T_node'):
        assert _magma_reference(pd.Series(row), {'lid_weight': 0.0}) == HOT_BASE['T_magma']


@pytest.mark.physics_invariant
def test_the_rise_reference_is_the_temperature_of_stored_aragog_rows():
    """At the cover of a row the reference equals its ``T_magma``, with the lid base as the floor.

    The rows are bare or partly covered over a colder top node, and ``OPENING`` has a hotter one.
    """
    rows = pd.concat([pd.DataFrame(RUNS[name]) for name in NAMES] + [pd.DataFrame([OPENING])])
    rows = rows[rows['lid_T_base'] > 0.0]
    partial = rows['lid_weight'].between(0.0, 1.0, inclusive='neither')
    assert (partial & (rows['lid_T_node'] < rows['lid_T_base'])).any()
    assert (partial & (rows['lid_T_node'] > rows['lid_T_base'])).any()
    assert (rows['lid_weight'] == 0.0).any()
    for _, row in rows.iterrows():
        covered = pd.Series(dict(row, T_magma=row['lid_T_base'], lid_weight=1.0))
        assert _magma_reference(covered, row) == pytest.approx(row['T_magma'], rel=1e-12)


@pytest.mark.physics_invariant
def test_a_bare_node_can_be_colder_than_the_lid_base():
    """At zero cover only the top node enters, and under a part of a lid the warmer base."""
    row = pd.Series(HOT_BASE)
    for cover in (0.05, 1.0):
        assert _magma_reference(row, {'lid_weight': cover}) == pytest.approx(1800.0, rel=1e-14)
    assert _magma_reference(row, {'lid_weight': 0.0}) == row['lid_T_node']
    assert _magma_reference(row.drop('lid_T_base'), {'lid_weight': 0.0}) == row['lid_T_node']


@pytest.mark.physics_invariant
def test_the_rise_reference_uses_the_old_rock_and_new_cover():
    """Only newly exposed heat raises the reference, at fixed temperatures in K."""
    hypothesis = pytest.importorskip('hypothesis')
    st = hypothesis.strategies

    @hypothesis.settings(derandomize=True, deadline=None)
    @hypothesis.given(
        old=st.floats(0.0, 1.0),
        new=st.floats(0.0, 1.0),
        node=st.floats(1400.0, 2400.0),
    )
    def compare(old, new, node):
        """Use the exposed fraction to compute the temperature rise in K."""
        base = 1800.0
        excess = max(0.0, node - base)
        magma = base + (1 - old) * excess if old else node
        previous = pd.Series(
            dict(T_magma=magma, lid_weight=old, lid_T_node=node, lid_T_base=base)
        )
        result = _magma_reference(previous, {'lid_weight': new})
        assert result == pytest.approx(magma + max(0.0, old - new) * excess, abs=1e-10)
        assert result >= magma

    compare()


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('w_end', 'node_rise', 'base_rise', 'stops', 'has_node'),
    [
        (0.0, 0.0, 0.0, False, True),
        (0.5, 0.0, 0.0, False, True),
        (0.0, 50.0, 0.0, False, True),
        (0.0, 59.0, 0.0, True, True),
        (0.5, 130.0, 0.0, True, True),
        (1.0, 0.0, 70.0, True, True),
        (0.0, 0.0, 0.0, True, False),
    ],
    ids=[
        'opens',
        'opens-by-half',
        'opens-over-warmer-melt',
        'runaway-at-the-opening',
        'runaway-below-a-half-open-lid',
        'jump-under-a-closed-lid',
        'no-node-in-previous-row',
    ],
)
def test_the_rise_limit_of_t_magma_leaves_out_the_change_of_the_lid_cover(
    w_end, node_rise, base_rise, stops, has_node
):
    """An opening exposes hotter rock without heating it.

    A rise of the melt or lid base above the limit still stops the run.
    The ground temperature stays at the last atmospheric value until the atmosphere solve.
    """
    from proteus.atmos_clim.common import lid_boundary
    from proteus.interior_energetics.common import Interior_t
    from proteus.interior_energetics.wrapper import run_interior
    from tests.interior_energetics.test_wrapper import (
        _make_run_interior_config,
        _make_run_interior_state,
    )

    config = _make_run_interior_config(prevent_warming=False)
    config.interior_energetics.tmagma_rtol = 0.02  # the default, about 57 K here
    hf_row = _make_run_interior_state()[1]
    skin = {'boundary_layer_thickness': 0.0249, 'boundary_layer_conductivity': 2.0}
    hf_row.update(OPENING, lid_weight_max=0.0, lid_conductance=17.3, **skin)
    base, node = OPENING['lid_T_base'] + base_rise, OPENING['lid_T_node'] + node_rise
    end = {
        'T_magma': w_end * base + (1.0 - w_end) * node,
        'lid_weight': w_end,
        'lid_weight_max': 1.0,
        'lid_T_base': base,
        'lid_T_node': node,
        'M_mantle': 1.4302e25,
        'M_core': 3.7308e24,
    }
    assert end['T_magma'] > OPENING['T_magma'] + 57.0  # each case passes the plain limit
    previous = OPENING.copy()
    if not has_node:
        del previous['lid_T_node']
    hotter = previous | {'Time': previous['Time'] - 1.0, 'T_magma': previous['T_magma'] + 500.0}
    interior_o = Interior_t(nlev_b=10)
    interior_o.ic = 2
    with (
        patch(
            'proteus.interior_energetics.dummy.run_dummy_int',
            return_value=(OPENING['Time'] + 1.62, end),
        ),
        patch('proteus.interior_energetics.wrapper.update_planet_mass'),
        patch('proteus.interior_energetics.wrapper.UpdateStatusfile') as status,
    ):
        call = config, pd.DataFrame([hotter, previous]), hf_row, interior_o, MagicMock()
        if stops:
            with pytest.raises(RuntimeError, match=f'T_magma clip from {end["T_magma"]:.2f} K'):
                run_interior({}, *call, verbose=False, save_history_on_error=False)
            assert [c.args[1] for c in status.call_args_list] == [21]
            return
        run_interior({}, *call, verbose=False, save_history_on_error=False)
    status.assert_not_called()
    assert hf_row['T_magma'] == end['T_magma']
    assert hf_row['T_magma_clipped'] == 0
    assert hf_row['T_surf'] == OPENING['T_surf']
    if w_end == 0.0:
        assert lid_boundary(hf_row)[2] == pytest.approx(node, rel=1e-14)


@pytest.mark.parametrize(('obc', 'mush'), [(4, True), (4, False), (1, True), (1, False)])
def test_only_a_flux_lid_with_the_mush_base_gets_an_open_response(obc, mush):
    """The open response needs the flux boundary (outer condition 4) and the mush base; any
    other live lid gets no open fields and guard code 0."""
    bc, interior_o = _runner_bc(True)
    bc.outer_boundary_condition, bc.lid_mush_base = obc, mush
    row = _row(0.4, G=21.9, T_b=1440.0, T_surf=727.3, F_atm=7000.0, lid_F_open=165000.0)
    row.update(Time=30000.0, T_eqm=255.0)
    hf_all = pd.DataFrame(
        {'Time': [29975.0, 30000.0], 'T_surf': [717.3, 727.3], 'F_atm': [6500.0, 7000.0]}
    )
    AragogRunner.update_solver(25.0, row, interior_o, hf_all=hf_all, atmosphere='dummy')
    if obc == 4 and mush:
        assert bc.open_surface_slope > 0.0
    else:
        assert bc.open_surface_slope is None
        assert row['lid_slope_guard'] == 0


@pytest.mark.parametrize('covered', [False, True])
def test_a_lid_step_needs_a_skin_even_when_it_starts_bare(covered):
    """The skin supplies heat to the open part at every interior evaluation."""
    _, interior = _runner_bc()
    row = _row(float(covered), d=0.0, Time=1.0, T_surf=1200.0, F_atm=2.0, T_eqm=255.0)
    with pytest.raises(ValueError, match='the Aragog lid model needs a skin'):
        AragogRunner.update_solver(1.0, row, interior, hf_all=None)
    assert 'lid_slope_guard' not in row
