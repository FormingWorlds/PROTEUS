"""The law of the surface flux inside an Aragog step: what the solver gets, and the check of the
booked heat."""

from __future__ import annotations

from types import SimpleNamespace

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
@pytest.mark.parametrize('dt_actual', [5.0, 0.0, 4.99999])
def test_a_step_books_and_checks_the_heat_of_the_law(monkeypatch, law, dt_actual):
    """``run_solver`` gives the solver the law before the solve, books the mean of the step and
    compares it with the law. The held flux, and a call without time, get no check. A step that
    ends just before the giant impact at 15 yr is booked to 15 yr; the check then takes the heat
    over the time that the solver ran."""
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
    interior_o = SimpleNamespace(aragog_solver=solver, t_next_impact=15.0)
    time, output = aragog.AragogRunner.run_solver(
        runner, row(Time=10.0), interior_o, {}, write_data=False
    )
    booked = 5.0 if dt_actual else 0.0  # [yr]
    assert (time, output) == (10.0 + booked, {'F_int': 77.0})
    given_law = (
        (18.4, 1990.0, SURFACE_CHANGE_MAX, True) if follows else (None, None, None, False)
    )
    assert seen[:2] == [given_law, follows]
    checked = [(True, pytest.approx(77.0 * booked / dt_actual, rel=1e-12))] if dt_actual else []
    assert seen[2:] == (checked if follows else [])


def cooled(patch, x=3.0, drop=80.0, slope=25.0):
    """A solved step of a layer that goes over ``x`` response times from 2000 K to its balance
    ``drop`` [K] below, under a law of ``slope`` [W/m2/K], and the exact mean flux of the step."""
    t = np.linspace(0.0, x, 201)
    T = 2000.0 - drop * (1.0 - np.exp(-t))
    solver = solver_stand_in(slope * drop)
    bc = solver.parameters.boundary_conditions
    bc.surface_flux_slope, bc.surface_flux_reference_temperature = slope, 2000.0
    solver._n_stag = 2
    # the state holds 2 cells, the upper one at the surface, and an energy
    solver.solution = SimpleNamespace(energy_trace=(t, np.array([T + 9.0, T, 0.0 * T])))
    solver.state = SimpleNamespace(basic_entropy=lambda cells: cells)
    patch.setattr('aragog.solver.energy_stream.surface_node_temperature', lambda s, S: S)
    return solver, slope * drop * (1.0 - np.exp(-x)) / x


@pytest.mark.physics_invariant
def test_the_booked_heat_is_the_mean_of_the_law(monkeypatch):
    """The mean 633 W/m2 of the step passes. The flux at its start (2000), at its end (100), a
    value 1 % off and a value that is no number do not."""
    solver, mean = cooled(monkeypatch)
    assert mean == pytest.approx(633.4, abs=0.1)
    assert check_step_heat(solver, mean) is None
    for wrong in (2000.0, 2000.0 * np.exp(-3.0), 1.01 * mean, 0.99 * mean, float('nan')):
        with pytest.raises(StepHeatError, match='not the mean of the law'):
            check_step_heat(solver, wrong)


@pytest.mark.physics_invariant
@settings(max_examples=100, deadline=None)
@given(x=st.floats(1e-3, 5.0), drop=st.floats(-90.0, 90.0), slope=st.floats(0.0, 700.0))
def test_every_step_of_a_layer_passes_with_its_own_mean(x, drop, slope):
    """Cooling, heating, a surface at rest and a slope of 0 all pass with the exact mean. A mean
    that is off by 1 % of the change of the flux in the step does not."""
    with pytest.MonkeyPatch.context() as patch:
        solver, mean = cooled(patch, x, drop, slope)
        check_step_heat(solver, mean)
        error = 0.01 * abs(slope * drop) * -np.expm1(-x) + 1e-5
        with pytest.raises(StepHeatError, match='not the mean of the law'):
            check_step_heat(solver, mean - error)
        with pytest.raises(StepHeatError, match='not the mean of the law'):
            check_step_heat(solver, mean + error)
