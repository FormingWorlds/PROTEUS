"""Tests for ``interior_energetics/impact_structure.py``: the structure after a giant impact.

Invariants:

- the state on a structure comes from a copy of the solver; the live solver does not change,
- profiles on another structure than the row move to it, all others stay as they are,
- the misfit is the mass-weighted mean of the absolute relative temperature difference,
- a structure is accepted only at the temperature of the interior, else the run stops.

The whole impact on a toy planet is tested in tests/accretion/test_wrapper_impact_structure.py,
the state on a structure with a real Aragog solver in test_impact_structure_smoke.py.

See also:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from proteus.interior_energetics import impact_structure as im
from proteus.interior_energetics import wrapper
from proteus.interior_energetics.aragog import AragogRunner
from proteus.utils.helper import STATUS_MISSING, ReadStatus
from tests.accretion.test_wrapper_impact_structure import (
    N_CELL,
    S_MOLTEN,
    ToyRun,
    write_structure,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]


def flat_table(r_core=3.5e6, r_int=7.0e6, T=3000.0, n=150):
    """Structure table with one temperature [K]; the pressure falls linearly with radius."""
    r = np.linspace(r_core, r_int, n)
    P = np.interp(r, [r_core, r_int], [1.5e11, 1.0e7])
    return np.column_stack([r, P, np.full(n, 5.0e3), np.full(n, 10.0), np.full(n, T)])


@pytest.mark.physics_invariant
def test_the_state_on_a_structure_leaves_the_live_solver_alone(monkeypatch, tmp_path):
    """The profiles go to the structure file of the row, the row and the live solver keep every
    value: the copied solver takes the mesh, the parameters and the entropy."""
    run = ToyRun(monkeypatch, tmp_path, 0.3)
    solver = run.interior.aragog_solver
    before, row = dict(vars(solver)), dict(run.row)
    write_structure(run.out, flat_table())

    copies = []

    def update(config, hf_row, interior_o, dt, hf_all=None):
        run.follow_file(config, hf_row, interior_o, dt)
        interior_o.aragog_solver.parameters.outer_radius = hf_row['R_int']
        hf_row['lid_slope_guard'] = 7.0
        copies.append(interior_o.aragog_solver)

    monkeypatch.setattr(AragogRunner, '_apply_structure_update', staticmethod(update))
    out = im.state_on_structure(run.handler.config, run.row, run.interior)
    assert run.row == row
    assert vars(solver) == before and vars(solver.parameters) == {}
    assert run.interior.aragog_solver is solver and copies[0] is not solver
    assert copies[0].parameters.outer_radius == run.row['R_int']
    assert run.interior.radius is out.r_basic
    assert (out.r_basic[0], out.r_basic[-1]) == (3.5e6, 7.0e6)


@pytest.mark.parametrize('law', ['constant', 'mgsio3'])
def test_the_melt_temperature_moves_with_the_profiles(monkeypatch, tmp_path, law):
    """The temperature that the melt viscosity reads moves to the new structure too: it is that of
    the copied solver after its evaluation with the law, and None with the constant."""
    run = ToyRun(monkeypatch, tmp_path, 0.3)
    config, T_phase = run.handler.config, np.linspace(4000.0, 2000.0, N_CELL)
    monkeypatch.setattr(config.interior_energetics, 'melt_viscosity', law)

    def update(config, hf_row, interior_o, dt, hf_all=None):
        run.follow_file(config, hf_row, interior_o, dt)
        solver = interior_o.aragog_solver
        phase = SimpleNamespace(
            temperature=lambda: T_phase if id(solver) in evaluated else T_phase + 500.0
        )
        solver.state = SimpleNamespace(phase_staggered=phase)

    evaluated, evaluate = [], wrapper.evaluate_molten_state

    def evaluate_state(solver, row):
        evaluated.append(id(solver))
        return evaluate(solver, row)

    monkeypatch.setattr(wrapper, 'evaluate_molten_state', evaluate_state)
    monkeypatch.setattr(AragogRunner, '_apply_structure_update', staticmethod(update))
    run.interior.temp_melt = np.zeros(N_CELL)
    im.state_on_structure(config, run.row, run.interior)
    if law == 'constant':
        assert run.interior.temp_melt is None
    else:
        np.testing.assert_array_equal(run.interior.temp_melt, T_phase)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'r_core, r_int, moves',
    [
        (3.5e6, 7.0e6, False),
        (3.5e6, 7.0e6 * (1 + 2e-6), True),
        (3.5e6 * (1 + 2e-6), 7.0e6, True),
        (3.5e6, 7.0e6 * (1 + 5e-7), False),
    ],
    ids=['same', 'outer', 'inner', 'round-off'],
)
def test_only_profiles_off_the_structure_of_the_row_move(
    monkeypatch, tmp_path, r_core, r_int, moves
):
    """Profiles move when the core radius or the outer radius of the row is not that of their
    mesh. A change of 1 radius alone is enough; one of 5e-7 is not another structure."""
    run = ToyRun(monkeypatch, tmp_path, 1.0)
    run.set_state(flat_table(), np.full(N_CELL, S_MOLTEN))
    stored = run.interior.temp
    write_structure(run.out, flat_table(r_core, r_int))
    row = {'R_core': r_core, 'R_int': r_int}
    im.follow_structure(run.dirs, run.handler.config, row, run.interior)
    assert (run.interior.temp is not stored) is moves
    assert run.interior.radius[-1] == (r_int if moves else 7.0e6)


@pytest.mark.physics_invariant
def test_the_misfit_is_the_mass_weighted_mean_of_the_absolute_difference(tmp_path):
    """Two cells with 3 and 1 parts of the mass, 1 % colder and 5 % hotter than the structure at
    3000 K: (3 x 0.01 + 0.05) / 4 = 0.02. The signed mean, -0.005, and the plain mean of the
    two, 0.03, fall outside."""
    (tmp_path / 'data').mkdir()
    write_structure(tmp_path, flat_table())
    state = SimpleNamespace(
        radius=np.array([3.5e6, 6.0e6, 7.0e6]),
        mass=np.array([3.0, 1.0]),
        temp=3000.0 / np.array([1.01, 0.95]),
    )
    assert im.temperature_misfit(str(tmp_path), state) == pytest.approx(0.02, rel=1e-12)
    state.temp = np.array([3000.0, 3000.0])
    assert im.temperature_misfit(str(tmp_path), state) == 0.0


@pytest.mark.physics_invariant
def test_the_cell_at_the_melt_front_asks_for_no_new_solve(tmp_path):
    """1 of 79 cells of equal mass, at the jump of the temperature, is 10 % off: the misfit is
    0.10 / 79 = 0.0013, below the limit. An rms, 0.10 / sqrt(79) = 0.011, exceeds the limit, and
    more solves do not remove it. A miss of 1 % in every cell asks for a solve."""
    (tmp_path / 'data').mkdir()
    write_structure(tmp_path, flat_table())
    miss = np.zeros(79)
    miss[70] = 0.10
    state = SimpleNamespace(
        radius=np.linspace(3.5e6, 7.0e6, 80), mass=np.ones(79), temp=3000.0 / (1.0 + miss)
    )
    misfit = im.temperature_misfit(str(tmp_path), state)
    assert misfit == pytest.approx(0.10 / 79, rel=1e-9)
    assert misfit < 0.005 < 0.10 / np.sqrt(79)
    state.temp = np.full(79, 3000.0 / 1.01)
    assert im.temperature_misfit(str(tmp_path), state) == pytest.approx(0.01, rel=1e-9)


@pytest.mark.parametrize(
    'energetics, struct', [('dummy', 'zalmoxis'), ('aragog', 'dummy'), ('boundary', 'zalmoxis')]
)
def test_other_modules_keep_the_structure_of_the_impact_solve(energetics, struct):
    """Only an Aragog mantle on a Zalmoxis structure is settled; any other pair returns before it
    reads a file or changes the row."""
    config = SimpleNamespace(
        interior_energetics=SimpleNamespace(module=energetics),
        interior_struct=SimpleNamespace(module=struct),
    )
    row, state = {'R_int': 7.0e6}, SimpleNamespace(temp=1.0)
    settled = im.settle_structure_after_impact({'output': '/nonexistent'}, config, row, state)
    assert settled is False
    assert row == {'R_int': 7.0e6}
    assert vars(state) == {'temp': 1.0}


@pytest.mark.physics_invariant
@pytest.mark.parametrize('part', ['mantle', 'core', 'core off its first level'])
@pytest.mark.parametrize('miss, solves', [(0.0049, 1), (-0.0051, 3), (np.nan, 3)])
def test_a_structure_off_the_interior_temperature_stops_the_run(
    monkeypatch, tmp_path, part, miss, solves
):
    """A structure within 0.5 % of the interior temperature, in the mantle and at the top of the
    core, is accepted. When 3 solves do not reach this in one of them, or give no temperature,
    the run stops with interior status 21 instead of going on with a wrong radius. The core
    counts at the CMB pressure of the solve, not at the first level of its table."""
    run = ToyRun(monkeypatch, tmp_path, 1.0)
    write = wrapper.write_melt_state

    def core_miss(config, hf_row, *args):
        write(config, hf_row, *args)
        P, T = hf_row['P_cmb'], hf_row['T_cmb']
        T_core = (1.0 if part == 'mantle' else 1.0 + miss) * T
        T_first = T if part == 'core off its first level' else T_core
        run.interior.structure_core_table = np.array([[0.5 * P, P], [T_first, T_core]])

    monkeypatch.setattr(wrapper, 'write_melt_state', core_miss)
    mantle_miss = abs(miss) if part == 'mantle' else 0.0
    monkeypatch.setattr(im, 'temperature_misfit', lambda *a: mantle_miss)
    if solves == 1:
        run.impact()
    else:
        with pytest.raises(RuntimeError, match='does not take the temperature.* 3 solves'):
            run.impact()
    assert ReadStatus(run.out) == (STATUS_MISSING if solves == 1 else 21)
    assert len(run.solves) == solves
