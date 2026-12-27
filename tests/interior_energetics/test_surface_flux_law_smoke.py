"""The law of the surface flux on a real Aragog column: what PROTEUS sets there and reads back."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from proteus.interior_energetics.aragog import _surface_flux_of_step
from proteus.interior_energetics.surface_flux_law import (
    StepHeatError,
    check_step_heat,
    rejected_solve_heats_to_limit,
    start_flux_law,
)
from tests.interior_energetics.test_aragog_core_balance_smoke import (
    _EOS_DIR,
    _parameters,
)

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.timeout(60),
    pytest.mark.skipif(not _EOS_DIR.is_dir(), reason=f'no P-S tables at {_EOS_DIR}'),
]


def molten_column(flux):
    """A molten column of 15 nodes, about 1828.7 K at the top, with a fixed flux [W/m2]."""
    from aragog.eos.entropy import EntropyEOS
    from aragog.solver.entropy_solver import EntropySolver

    parameters = _parameters()
    parameters.energy.solver_method = 'cvode'
    parameters.boundary_conditions.outer_boundary_condition = 4  # a flux
    parameters.boundary_conditions.outer_boundary_value = flux
    solver = EntropySolver(parameters, entropy_eos=EntropyEOS(_EOS_DIR))
    solver.initialize()
    solver.set_initial_entropy(np.full(solver._n_stag, 3000.0))
    return solver


def first_and_last_surface(solver):
    """Surface temperatures at the start and at the end of the call [K]."""
    from aragog.solver.energy_stream import surface_node_temperature

    states = solver.solution.y[: solver._n_stag, [0, -1]].T
    S_top = np.array([solver.state.basic_entropy(cells)[-1] for cells in states])
    return surface_node_temperature(solver, S_top)


def config(atol=20.0, rtol=0.02):
    return SimpleNamespace(
        interior_energetics=SimpleNamespace(
            surface_flux_law='follow',
            melt_viscosity='constant',
            tmagma_atol=atol,
            tmagma_rtol=rtol,
        )
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('slope, T_ref, fall', [(60.0, 1850.0, None), (5000.0, 1828.73, 6.0)])
def test_a_real_step_books_the_mean_of_its_law(slope, T_ref, fall):
    """A molten column of 15 nodes cools by 11 K in 50 yr under 1e5 W/m2 at 1850 K and 60 W/m2/K.
    With 5000 W/m2/K from its start at 1828.73 K the step ends early, after a fall of 6 K, which
    takes 0.3 of the flux. The booked mean flux lies between the law at the start and at the end
    of the step. A mean that is 0.01 % off stops the run."""
    solver = molten_column(1.0e5)
    row = {'F_olr': 1.0e5, 'T_surf': 1800.0, 'T_magma': T_ref}
    row |= {'F_atm': 1.0e5, 'F_atm_slope': slope, 'F_atm_T_magma': T_ref}
    assert start_flux_law(solver, row, config()) is True
    solver.solve()

    out = solver.get_state()
    F_int = _surface_flux_of_step(out, {'Time': 0.0}, 'flux', out.dt_actual, follows=True)
    T_first, T_last = first_and_last_surface(solver)
    first, last = 1.0e5 + slope * (np.array([T_first, T_last]) - T_ref)
    if fall is None:
        assert out.dt_actual == pytest.approx(50.0, rel=1e-9) and T_first - T_last > 8.0
    else:
        assert 5.0 < out.dt_actual < 49.0 and T_first - T_last == pytest.approx(fall, rel=0.05)
    assert last < F_int < first and first - last > 500.0
    assert check_step_heat(solver, F_int) is None
    with pytest.raises(StepHeatError, match='not the mean of the law'):
        check_step_heat(solver, F_int * 1.0001)


@pytest.mark.physics_invariant
def test_a_real_step_that_warms_ends_within_the_rise_of_the_row():
    """The column gains 4e5 W/m2. A row keeps a rise of 5 K + 0.005 * 1828.73 K = 14.1 K, and the
    step ends within it, between the limit and the 5 % that the solver may pass it by, so the row
    of a rejected solve is marked. With a tolerance of 1000 K the same step of 50 yr goes on to a
    larger rise and has no mark."""
    rises = {}
    for name, given in (('row', config(5.0, 0.005)), ('free', config(1000.0))):
        solver = molten_column(-4.0e5)
        row = {'F_olr': 1.0e5, 'T_surf': 1850.0, 'T_magma': 1828.73, 'F_atm': -4.0e5}
        assert start_flux_law(
            solver, row | {'F_atm_slope': 60.0, 'F_atm_T_magma': 1828.73}, given
        )
        solver.solve()
        T_first, T_last = first_and_last_surface(solver)
        rises[name] = T_last - T_first
        rejected = {'T_magma': T_first, 'atm_converged': -1.0, 'atm_fluxes_carried': 0.0}
        step = {'T_magma': T_last, 'F_int': -4.0e5}
        assert rejected_solve_heats_to_limit(rejected, step, given) is (name == 'row')
    allowed = 5.0 + 0.005 * 1828.73
    assert allowed / 1.05 * 0.99 < rises['row'] <= allowed
    assert rises['free'] > 2.0 * allowed
