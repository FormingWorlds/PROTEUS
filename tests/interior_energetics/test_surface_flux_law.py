"""The law of the surface flux inside an Aragog step: what the solver gets, and the check of the
booked heat."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from proteus.interior_energetics.surface_flux_law import (
    SURFACE_CHANGE_MAX,
    StepHeatError,
    check_step_heat,
    start_flux_law,
)

pytest.importorskip('hypothesis')
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]


def config(law='follow'):
    return SimpleNamespace(
        interior_energetics=SimpleNamespace(surface_flux_law=law),
        atmos_clim=SimpleNamespace(surface_k=2.0, surface_d=0.01),
    )


def solver_stand_in(flux=1.0e4):
    """An Aragog solver as it is before a step with a held flux [W/m2]."""
    bc = SimpleNamespace(
        outer_boundary_value=flux,
        surface_flux_slope=None,
        surface_flux_reference_temperature=None,
    )
    energy = SimpleNamespace(surface_temperature_step_cap=None)
    return SimpleNamespace(
        parameters=SimpleNamespace(boundary_conditions=bc, energy=energy),
        keep_energy_trace=False,
    )


def row(**kw):
    """A solved row at the start of a step."""
    return {
        'F_atm': 1.0e4,
        'F_olr': 1.2e4,
        'T_surf': 1950.0,
        'T_magma': 2000.0,
        'F_atm_slope': 18.4,
        'F_atm_T_magma': 1990.0,
        'boundary_layer_thickness': 0.01,
        **kw,
    }


def given_to(solver):
    bc = solver.parameters.boundary_conditions
    return (
        bc.surface_flux_slope,
        bc.surface_flux_reference_temperature,
        solver.parameters.energy.surface_temperature_step_cap,
        solver.keep_energy_trace,
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('slope', [18.4, 0.0])
def test_the_solver_gets_the_pair_of_the_row(slope):
    """The slope of the row, also 0, and the temperature that belongs to F_atm, which is not
    T_magma of the row after a rejected atmosphere solve."""
    solver = solver_stand_in()
    assert start_flux_law(solver, row(F_atm_slope=slope), config()) is True
    assert given_to(solver) == (slope, 1990.0, SURFACE_CHANGE_MAX, True)


def test_the_held_flux_leaves_the_solver_as_it_is():
    """No law with the held flux, and none before the first atmosphere solve, whose row has no
    outgoing flux yet."""
    for hf_row, law in (
        (row(), 'held'),
        (row(F_olr=0.0, F_atm_T_magma=0.0), 'follow'),
        (row(T_surf=0.0, F_atm_T_magma=0.0), 'follow'),
    ):
        solver = solver_stand_in()
        assert start_flux_law(solver, hf_row, config(law)) is False
        assert given_to(solver) == (None, None, None, False)


def test_a_row_without_a_flux_takes_the_old_law_from_the_solver():
    """The solver object stays the same from step to step. A step without a law then does not run
    with the slope, the temperature and the limit of the step before."""
    solver = solver_stand_in()
    assert start_flux_law(solver, row(), config()) is True
    assert start_flux_law(solver, row(F_olr=0.0), config()) is False
    assert given_to(solver) == (None, None, None, False)


def test_a_solver_without_cvode_is_refused(monkeypatch):
    """Aragog takes a scipy solver when it cannot import CVODE. That one keeps no trace of the
    surface, so the run stops at the step and names the package. It is no failed step, after which
    the run goes on with the mantle of the row before."""
    from proteus.interior_energetics.wrapper import run_interior
    from tests.interior_energetics.test_wrapper import (
        _make_run_interior_config,
        _make_run_interior_state,
        _mock_interior_o,
    )

    monkeypatch.setattr('aragog.solver.cvode.available', lambda: False)
    solver = solver_stand_in()
    assert start_flux_law(solver, row(), config('held')) is False
    runner = MagicMock()
    runner.run_solver.side_effect = lambda *_, **__: start_flux_law(solver, row(), config())
    monkeypatch.setattr(
        'proteus.interior_energetics.aragog.AragogRunner', lambda *_, **__: runner
    )
    monkeypatch.setattr('proteus.interior_energetics.wrapper.update_planet_mass', MagicMock())
    chosen = _make_run_interior_config(prevent_warming=False, module='aragog')
    hf_all, start = _make_run_interior_state()
    state = _mock_interior_o()
    state.ic, state.aragog_fail_count = 2, 0
    with pytest.raises(ImportError, match='sundials4py'):
        run_interior({}, chosen, hf_all, start, state, MagicMock())
    assert state.aragog_fail_count == 0 and start.get('interior_converged') != -1.0
    assert given_to(solver) == (None, None, None, False)


@pytest.mark.physics_invariant
def test_a_row_without_the_law_starts_with_a_black_body():
    """A resume from a run with the held flux: 4 F_olr / T_surf = 24.6 W/m2/K in series with the
    layer of 200 W/m2/K, from the T_magma of the row."""
    solver = solver_stand_in()
    before = row(F_atm_slope=0.0, F_atm_T_magma=0.0)
    assert start_flux_law(solver, before, config())
    slope, T_ref, _, _ = given_to(solver)
    assert slope == pytest.approx(1.0 / (1950.0 / 4.8e4 + 1.0 / 200.0), rel=1e-12)
    assert 21.0 < slope < 24.0 and T_ref == before['T_magma']


@pytest.mark.parametrize('law', ['follow', 'held'])
@pytest.mark.parametrize('dt_actual', [30.0, 0.0, 30.0 - 4e-5])
def test_a_step_books_and_checks_the_heat_of_the_law(monkeypatch, law, dt_actual):
    """``run_solver`` gives the solver the law before the solve, books the mean of the step and
    compares it with the law. The held flux, and a call without time, get no check. A step that
    ends 4e-5 yr before a giant impact at 50 million yr is booked up to the impact; the check then
    takes the heat over the time that the solver ran."""
    from proteus.interior_energetics import aragog

    seen = []
    solver = solver_stand_in()
    solver._S0 = np.zeros(3)
    follows = law == 'follow'
    out = SimpleNamespace(dt_actual=dt_actual)

    def solve(hf_row, interior_o, S0_entry):
        seen.append(given_to(solver))
        return out

    def build(out, hf_row, follows=None, **kw):
        seen.append(follows)
        return {'F_int': 77.0}

    monkeypatch.setattr(aragog, '_call_start', lambda *a: {'progress': None})
    monkeypatch.setattr(aragog, 'check_step_heat', lambda s, F: seen.append((s is solver, F)))
    runner = SimpleNamespace(
        _use_jax=False,
        _solve_with_retry=solve,
        _correct_lid_cap=lambda hf_row, interior_o, S0_entry, out, snap: out,
        _build_helpfile_output=build,
        _store_profiles=lambda interior_o, out: None,
        _config=config(law),
    )
    runner._config.interior_energetics.surface_bc_mode = 'flux'
    runner._config.interior_energetics.aragog = SimpleNamespace(core_bc='quasi_steady')
    interior_o = SimpleNamespace(aragog_solver=solver, t_next_impact=5.0e7 + 30.0)
    time, output = aragog.AragogRunner.run_solver(
        runner, row(Time=5.0e7), interior_o, {}, write_data=False
    )
    booked = 30.0 if dt_actual else 0.0  # [yr]
    assert (time, output) == (5.0e7 + booked, {'F_int': 77.0})
    given_law = (
        (18.4, 1990.0, SURFACE_CHANGE_MAX, True) if follows else (None, None, None, False)
    )
    assert seen[:2] == [given_law, follows]
    checked = [(True, 77.0 * booked / dt_actual)] if follows and dt_actual else []
    assert seen[2:] == checked


START = 4.5e4  # [yr] time of the solver at the start of the step


def solved_step(patch, t, T, slope):
    """A solver after a step whose surface had the temperatures ``T`` [K] at the times ``t`` [yr],
    under a flux of 2000 W/m2 at 2000 K with ``slope`` [W/m2/K]. Returns it with that flux."""
    solver = solver_stand_in(2000.0)
    start_flux_law(solver, row(F_atm_slope=slope, F_atm_T_magma=2000.0), config())
    solver._n_stag = 2
    # the surface node lies 7 above the mean of its cell, and the last entry is no cell
    solver.solution = SimpleNamespace(energy_trace=(t, np.array([T + 9.0, T - 7.0, 0.0 * T])))
    solver.state = SimpleNamespace(basic_entropy=lambda cells: cells + 7.0)
    patch.setattr('aragog.solver.energy_stream.surface_node_temperature', lambda s, S: S)
    return solver, 2000.0 + slope * (T - 2000.0)


@pytest.mark.physics_invariant
def test_the_booked_heat_is_the_mean_of_the_law(monkeypatch):
    """A surface that falls by 80 K at a constant rate loses 2000 W/m2 at the start, 400 at the
    end and 1200 in the mean. The flux at the start, at the end, a mean that is 0.001 % off and a
    value that is no number stop the run."""
    t = START + np.array([0.0, 1e-3, 0.5, 7.0, 40.0])
    solver, flux = solved_step(monkeypatch, t, 2000.0 - 2.0 * (t - START), 20.0)
    np.testing.assert_allclose(flux[[0, -1]], [2000.0, 400.0], rtol=0, atol=0)
    assert check_step_heat(solver, 1200.0) is None
    for wrong in (2000.0, 400.0, 1200.0 * 1.00001, 1200.0 * 0.99999, float('nan')):
        with pytest.raises(StepHeatError, match='not the mean of the law'):
            check_step_heat(solver, wrong)


@pytest.mark.physics_invariant
@settings(max_examples=100, deadline=None)
@given(
    steps=st.lists(st.floats(1e-3, 1e4), min_size=1, max_size=20),
    falls=st.lists(st.floats(-90.0, 90.0), min_size=21, max_size=21),
    slope=st.floats(0.0, 700.0),
)
def test_a_step_with_few_uneven_nodes_passes_with_its_own_mean(steps, falls, slope):
    """Aragog books the trapezoid sum over the nodes of its solver, however uneven they are. This
    sum passes also where the surface cools and warms again, and with a slope of 0. A mean that is
    off by 1e-5 of the largest flux does not."""
    t = START + np.r_[0.0, np.cumsum(steps)]
    with pytest.MonkeyPatch.context() as patch:
        solver, flux = solved_step(patch, t, 2000.0 - np.array(falls[: t.size]), slope)
        mean = sum(0.5 * (flux[1:] + flux[:-1]) * np.diff(t)) / (t[-1] - t[0])
        assert check_step_heat(solver, mean) is None
        for error in (-1e-5, 1e-5):
            with pytest.raises(StepHeatError, match='not the mean of the law'):
                check_step_heat(solver, mean + error * np.abs(flux).max())
