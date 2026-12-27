"""The law of the surface flux on a real Aragog column: what PROTEUS sets there and reads back."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from proteus.interior_energetics.aragog import _surface_flux_of_step
from proteus.interior_energetics.surface_flux_law import (
    StepHeatError,
    check_step_heat,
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


@pytest.mark.physics_invariant
@pytest.mark.parametrize('slope, T_ref, fall', [(60.0, 1850.0, None), (5000.0, 1828.73, 6.0)])
def test_a_real_step_books_the_mean_of_its_law(slope, T_ref, fall):
    """A molten column of 15 nodes cools by 11 K in 50 yr under 1e5 W/m2 at 1850 K and 60 W/m2/K.
    With 5000 W/m2/K from its start at 1828.73 K the step ends early, after a fall of 6 K, which
    takes 0.3 of the flux. The booked mean flux lies between the law at the start and at the end
    of the step. A mean that is 0.01 % off stops the run."""
    from aragog.eos.entropy import EntropyEOS
    from aragog.solver.energy_stream import surface_node_temperature
    from aragog.solver.entropy_solver import EntropySolver

    parameters = _parameters()
    parameters.energy.solver_method = 'cvode'
    parameters.boundary_conditions.outer_boundary_condition = 4  # a flux
    parameters.boundary_conditions.outer_boundary_value = 1.0e5
    solver = EntropySolver(parameters, entropy_eos=EntropyEOS(_EOS_DIR))
    solver.initialize()
    solver.set_initial_entropy(np.full(solver._n_stag, 3000.0))
    row = {'F_olr': 1.0e5, 'T_surf': 1800.0, 'T_magma': T_ref}
    row |= {'F_atm': 1.0e5, 'F_atm_slope': slope, 'F_atm_T_magma': T_ref}
    law = SimpleNamespace(surface_flux_law='follow', melt_viscosity='constant')
    follow = SimpleNamespace(interior_energetics=law)
    assert start_flux_law(solver, row, follow) is True
    solver.solve()

    out = solver.get_state()
    F_int = _surface_flux_of_step(out, {'Time': 0.0}, 'flux', out.dt_actual, follows=True)
    states = solver.solution.y[: solver._n_stag, [0, -1]].T
    S_top = np.array([solver.state.basic_entropy(cells)[-1] for cells in states])
    T_first, T_last = surface_node_temperature(solver, S_top)
    first, last = 1.0e5 + slope * (np.array([T_first, T_last]) - T_ref)
    if fall is None:
        assert out.dt_actual == pytest.approx(50.0, rel=1e-9) and T_first - T_last > 8.0
    else:
        assert 5.0 < out.dt_actual < 49.0 and T_first - T_last == pytest.approx(fall, rel=0.05)
    assert last < F_int < first and first - last > 500.0
    assert check_step_heat(solver, F_int) is None
    with pytest.raises(StepHeatError, match='not the mean of the law'):
        check_step_heat(solver, F_int * 1.0001)
