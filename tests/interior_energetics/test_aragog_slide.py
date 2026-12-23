"""The interior grid that moves between structure solves, on the Aragog side.

Modules under test: ``proteus.interior_energetics.aragog`` (the update of each step, the
snapshot, the resume), ``proteus.interior_energetics.aragog_resume.slid_structure``.
Invariants: the solver takes the grid, the radii, the gravity and the core density of one
structure, the core keeps its mass, and a resumed run starts from the grid of its snapshot.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import netCDF4 as nc
import numpy as np
import pandas as pd
import pytest

from proteus.interior_energetics import aragog, aragog_resume
from proteus.interior_energetics.aragog import AragogRunner
from proteus.interior_struct.slide import (
    StructureSlide,
    StructureSolve,
    read_slide_state,
    slid_mesh,
    write_slide_state,
)
from tests.interior_energetics.test_aragog import _snapshot_output
from tests.interior_struct.test_slide import M_CORE, R_INT, _mantle_mass, _planet

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

KEYS = aragog_resume.STRUCTURE_ROW_KEYS
ENTROPY = np.array([7.4e3, 7.3e3, 7.2e3])  # [J kg-1 K-1], in the snapshot of a resume


def _config(slide=True, core_bc='energy_balance', top_cell_dt_limit=False):
    return SimpleNamespace(
        params=SimpleNamespace(resume=True, out=SimpleNamespace(logging='INFO')),
        interior_struct=SimpleNamespace(
            module='zalmoxis',
            core_frac=0.55,
            zalmoxis=SimpleNamespace(slide_between_updates=slide),
        ),
        interior_energetics=SimpleNamespace(
            num_levels=4,
            aragog=SimpleNamespace(core_bc=core_bc, top_cell_dt_limit=top_cell_dt_limit),
        ),
    )


def _row():
    """Row at a structure solve contracted by 0.998 (P_surf in bar)."""
    Phi, P_surf = 0.25, 260.0
    mesh = _planet(0.998, P_surf * 1e5)
    row = {'Time': 2e5, 'Phi_global': Phi, 'P_surf': P_surf, 'n_impacts_applied': 0.0}
    row |= {'M_atm': 5.4e19 * P_surf}
    row |= {'struct_ref_Phi': Phi, 'M_core': M_CORE, 'core_density': 1.0e4}
    row |= {'M_int': M_CORE + _mantle_mass(R_INT), 'P_center': 3.7e11, 'P_cmb': mesh[0, 1]}
    return row | {'R_int': mesh[-1, 0], 'R_core': mesh[0, 0], 'gravity': mesh[-1, 3]}, mesh


def _table(row):
    """``row`` and a row 1e5 yr before it, with more melt and more gas."""
    earlier = {'Time': 1e5, 'Phi_global': 0.275, 'P_surf': 270.0, 'M_atm': 5.4e19 * 270.0}
    return pd.DataFrame([{**row, **earlier}, row])


def _state():
    """State of the step before: a solve at Phi = 0.30 and its grid moved for the load."""
    solve = StructureSolve(_planet(1.0, 280.0e5), 0.30, 3.69e11)
    grid = slid_mesh(solve, None, 0.0, 270.0e5)
    row = {'R_int': grid[-1, 0], 'R_core': grid[0, 0], 'gravity': grid[-1, 3]}
    volume = 4.0 / 3.0 * np.pi * grid[0, 0] ** 3
    row |= {'M_core': M_CORE, 'core_density': M_CORE / volume}
    return StructureSlide(solve, None, grid, row, 0.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('slide, ic', [(True, 2), (False, 2), (True, 1)])
def test_each_step_hands_the_solver_one_consistent_moved_structure(tmp_path, slide, ic):
    """With the switch on, the mesh file, the row and the solver hold the structure at the end
    of the step when the solver reads it: contracted by half an interval of Phi, on the
    expected surface pressure, with a core of fixed mass. With the switch off, and in the
    equilibration of the initial condition, the row and the file stay as they are."""
    row, mesh = _row()
    table = _table(row)
    file = tmp_path / 'zalmoxis_output.dat'
    np.savetxt(file, mesh, fmt='%.17e')
    before, state = dict(row), _state()
    volume = 4.0 / 3.0 * np.pi * row['R_core'] ** 3
    solver = MagicMock(solution=None)
    solver.parameters.mesh = SimpleNamespace(eos_file=str(file), core_density=M_CORE / volume)
    seen = {}

    def _reset():
        seen.update(vars(solver.parameters.mesh), grid=np.loadtxt(file))

    solver.reset.side_effect = _reset
    interior_o = SimpleNamespace(
        aragog_solver=solver, ic=ic, tides=None, structure_slide=state, _last_entropy=None
    )
    with (
        patch.object(AragogRunner, 'update_solver'),
        patch.object(AragogRunner, '_refresh_entropy_eos'),
        patch.object(aragog.aragog_core_balance, 'heat_before_update'),
    ):
        AragogRunner._apply_structure_update(_config(slide), row, interior_o, 1e5, hf_all=table)

    grid = seen['grid']
    assert (seen['outer_radius'], seen['inner_radius']) == (grid[-1, 0], grid[0, 0])
    assert (row['R_int'], row['R_core']) == (grid[-1, 0], grid[0, 0])
    assert seen['gravitational_acceleration'] == pytest.approx(grid[-1, 3], rel=1e-5)
    mass = seen['core_density'] * 4.0 / 3.0 * np.pi * grid[0, 0] ** 3
    assert mass == pytest.approx(M_CORE, rel=1e-12)
    if slide and ic == 2:
        assert interior_o.structure_slide.before is state.solve
        assert np.array_equal(interior_o.structure_slide.grid, grid)
        assert row['struct_slide_q'] == pytest.approx(0.5, rel=1e-9)
        assert row['R_int'] == pytest.approx((0.998 - 0.5 * 0.002) * R_INT, rel=1e-9)
        # 260 bar less 10 bar at the radius of the row; the weight per area goes with R^-4.
        assert grid[-1, 1] == pytest.approx(250.0e5 * (0.998 / 0.997) ** 4, rel=1e-9)
        assert row['P_cmb'] - mesh[0, 1] > 1e8  # the contraction outweighs the load of 1 MPa
    else:
        assert interior_o.structure_slide is state
        assert np.array_equal(grid, mesh)
        assert {k: row[k] for k in before if k != 'core_density'} == {
            k: v for k, v in before.items() if k != 'core_density'
        }


def _resume(tmp_path, stored, pending=None, replay=None, **config):
    """Start an AragogRunner on the snapshot of a row, with the solver mocked and ``replay`` in
    place of the replay of the structure update (None: a recorder). ``pending`` is the earlier
    structure that the search finds. The solver holds no entropy until it is given one. Returns
    the calls in order, the search, the interior, the row and the table."""
    (tmp_path / 'data').mkdir()
    row, mesh = _row()
    np.savetxt(tmp_path / 'data' / 'zalmoxis_output.dat', mesh, fmt='%.17e')
    with nc.Dataset(tmp_path / 'data' / '200000p000_int.nc', 'w') as ds:
        if stored is not None:
            write_slide_state(ds, stored)
    calls, solver = MagicMock(), MagicMock()
    solver._n_stag, solver._n_lid = 3, 0
    solver.parameters.solver.end_time = 0.0
    solver.initialize.side_effect = lambda: calls.initialize()

    def _set_entropy(S):
        calls.set_initial_entropy(np.array(S))
        solver._S0 = np.array(S)

    def _set_end(dt, hf_row, interior_o, **kwargs):
        solver.parameters.solver.end_time = hf_row['Time'] + dt

    solver.set_initial_entropy.side_effect = _set_entropy
    file = str(tmp_path / 'data' / 'zalmoxis_output.dat')
    solver.parameters.mesh = SimpleNamespace(eos_file=file, core_density=1.0e4)
    solver._S0, solver._last_compression_J = np.zeros(3), 1e27
    solver.reset.side_effect = lambda: calls.reset(solver._solution, np.loadtxt(file))
    interior_o = SimpleNamespace(aragog_solver=None, ic=2, tides=None)
    interior_o._last_entropy = ENTROPY.copy()
    interior_o._last_dSdr_cmb, interior_o.structure_slide = -6.2e-9, None

    def _setup(config, build_row, interior_o, outdir, mesh_file=None):
        calls.setup_solver(
            dict(build_row), None if mesh_file is None else np.loadtxt(mesh_file)
        )
        interior_o.aragog_solver = solver

    with (
        patch.object(aragog, 'require_cvode'),
        patch.object(aragog, 'ode_solver_name', return_value='CVODE'),
        patch.object(aragog, '_maybe_log_solver_environment'),
        patch.object(aragog, 'check_solver_buoyancy'),
        patch.object(aragog, 'restore_lid_start'),
        patch.object(aragog, 'aragog_core'),
        patch.object(aragog_resume, 'refuse_another_mesh'),
        patch.object(AragogRunner, 'setup_logger'),
        patch.object(AragogRunner, 'compute_time_step', return_value=4e4) as step,
        patch.object(AragogRunner, '_pending_structure_update', return_value=pending) as search,
        patch.object(AragogRunner, '_refresh_entropy_eos'),
        patch.object(aragog.aragog_core_balance, 'heat_before_update'),
        patch.object(aragog.aragog_core_balance, 'book_core_across_update'),
        patch.object(AragogRunner, 'setup_solver', side_effect=_setup),
        patch.object(AragogRunner, 'update_solver', side_effect=_set_end),
        patch.object(AragogRunner, '_maybe_install_jax_cvode_factory'),
        patch.object(AragogRunner, '_replay_structure_update', replay or calls.replay),
    ):
        table = _table(row)
        AragogRunner(_config(**config), {'output': str(tmp_path)}, row, table, interior_o)
    assert step.call_count == 1  # its hysteresis counters move with each call
    assert solver.parameters.solver.end_time == 2e5 + 4e4  # of the next integration
    for call in calls.set_initial_entropy.call_args_list:
        assert np.array_equal(call.args[0], ENTROPY)
    return calls, search, interior_o, row, table


@pytest.mark.physics_invariant
@pytest.mark.parametrize('top_cell_dt_limit', [False, True], ids=['dt known', 'dt after setup'])
@pytest.mark.parametrize('core_bc', ['energy_balance', 'core_module'])
def test_a_resume_starts_on_the_grid_of_its_snapshot(tmp_path, core_bc, top_cell_dt_limit):
    """A resumed run builds the solver on the stored grid, bit by bit, and its 5 structure
    keys, restores the entropy on it, and then takes the update of the next step with the real
    step length, for both core boundary conditions, also when the step length is known only
    after the setup. The row of the resume, which is on a later solve, does not change."""
    stored = _state()
    calls, search, interior_o, row, table = _resume(
        tmp_path, stored, core_bc=core_bc, top_cell_dt_limit=top_cell_dt_limit
    )
    names = [c[0] for c in calls.mock_calls]
    assert names == ['setup_solver', 'initialize', 'set_initial_entropy', 'replay']
    build_row, grid = calls.setup_solver.call_args.args
    assert np.array_equal(grid, stored.grid)
    assert {k: build_row[k] for k in KEYS} == {k: stored.row[k] for k in KEYS}
    assert build_row['Time'] == pytest.approx(2e5)
    assert build_row['R_int'] - row['R_int'] == pytest.approx(0.002 * R_INT, rel=1e-9)
    assert calls.replay.call_args.args[1:] == (row, interior_o, 4e4)
    assert calls.replay.call_args.kwargs['hf_all'] is table
    assert np.array_equal(interior_o.structure_slide.grid, stored.grid)
    assert row == _row()[0]
    assert not search.called


@pytest.mark.parametrize('found', [False, True], ids=['on its row', 'on an earlier structure'])
@pytest.mark.parametrize('slide', [True, False])
def test_a_resume_without_a_stored_grid_searches_for_its_structure(tmp_path, slide, found):
    """The snapshot of a run with the switch off holds no moved grid, and a resume with the
    switch off does not read one: the solver starts on the structure of the row, or on the
    earlier one that the search finds. With the switch on, 1 update moves the grid to the end
    of the step; with it off, only a pending structure update is applied."""
    file = str(tmp_path / 'earlier.dat')
    np.savetxt(file, _planet(1.0, 280.0e5), fmt='%.17e')
    pending = ({**_row()[0], 'R_int': R_INT}, file) if found else None
    stored = None if slide else _state()
    calls, search, interior_o, row, _ = _resume(tmp_path, stored, pending, slide=slide)
    build_row, grid = calls.setup_solver.call_args.args
    assert build_row == {**row, 'R_int': R_INT if found else row['R_int']}
    np.testing.assert_equal(grid, np.loadtxt(file) if found else None)
    assert calls.replay.call_count == (1 if slide or found else 0)
    assert all(call.args[3] == pytest.approx(4e4) for call in calls.replay.call_args_list)
    assert search.call_count == 1 and interior_o.structure_slide is None


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'stored, found',
    [(True, False), (False, False), (False, True)],
    ids=['stored grid', 'switched on now', 'switched on with an update pending'],
)
def test_the_update_of_a_resume_resets_the_solver_once_on_the_moved_grid(
    tmp_path, stored, found
):
    """The update of the resume runs in full: 1 reset on the grid at the end of the real step
    of 4e4 yr, with the entropy of the snapshot as the solution from which the solver measures
    the compression work. The solve of the row starts the next interval of a stored state, also
    when the solver was built on an earlier structure."""
    state, file = _state() if stored else None, tmp_path / 'earlier.dat'
    np.savetxt(file, _planet(1.0, 280.0e5), fmt='%.17e')
    pending = ({**_row()[0], 'R_int': R_INT}, str(file)) if found else None
    calls, _, interior_o, row, _ = _resume(
        tmp_path, state, pending, AragogRunner._replay_structure_update
    )
    built_on = calls.setup_solver.call_args.args[1]
    np.testing.assert_equal(
        built_on, state.grid if stored else np.loadtxt(file) if found else None
    )
    assert [c[0] for c in calls.mock_calls][-3:] == [
        'set_initial_entropy',
        'reset',
        'set_initial_entropy',
    ]
    (solution, grid), slide = calls.reset.call_args.args, interior_o.structure_slide
    assert calls.reset.call_count == 1
    assert np.array_equal(solution.y[:3, -1], ENTROPY)
    assert np.array_equal(grid, slide.grid) and row['R_int'] == grid[-1, 0]
    assert np.array_equal(slide.solve.mesh, _row()[1])
    # 260 bar less 4e4/1e5 of 10 bar, at the radius of the row; the weight goes with R^-4.
    shrink = 0.998 * R_INT / row['R_int']
    assert grid[-1, 1] == pytest.approx(256.0e5 * shrink**4, rel=1e-9)
    # Phi falls from 0.25 to 0.24, a fifth of the interval from 0.30 to 0.25.
    assert row['struct_slide_q'] == pytest.approx(0.2 if stored else 0.0, abs=1e-9)
    assert (slide.before is not None) is stored
    if stored:
        assert np.array_equal(slide.before.mesh, state.solve.mesh)
        assert row['R_int'] == pytest.approx((0.998 - 0.2 * 0.002) * R_INT, rel=1e-9)


@pytest.mark.parametrize(
    'running, resume, expected',
    [(False, True, 1), (True, True, 0), (False, False, 0)],
    ids=['first step of a resume', 'later step of a resumed run', 'first step of a run'],
)
def test_only_the_first_step_of_a_resume_replays_its_update(running, resume, expected):
    """The setup of a resume leaves the grid at the structure of the snapshot, so 1 update
    follows. Each other step moves the grid in the setup itself, and a second update would add
    its compression work twice."""
    config, row = _config(), _row()[0]
    config.params.resume = resume
    interior_o = SimpleNamespace(aragog_solver=MagicMock() if running else None, ic=2)
    with (
        patch.object(AragogRunner, 'setup_logger'),
        patch.object(AragogRunner, 'compute_time_step', return_value=4e4),
        patch.object(AragogRunner, 'setup_or_update_solver') as setup,
        patch.object(AragogRunner, '_replay_structure_update') as replay,
    ):
        AragogRunner(config, {'output': 'run'}, row, pd.DataFrame([row]), interior_o)
    assert setup.call_count == 1 and setup.call_args.args[3] == pytest.approx(4e4)
    assert replay.call_count == expected


def test_a_missing_snapshot_holds_no_slid_structure(tmp_path):
    """Without the snapshot of the row there is no state, and no mesh file is written."""
    (tmp_path / 'data').mkdir()
    assert aragog_resume.slid_structure(str(tmp_path), {'Time': 2e5}) == (None, None)
    assert list((tmp_path / 'data').iterdir()) == []


@pytest.mark.parametrize('on', [True, False])
def test_the_interior_snapshot_holds_the_grid_and_its_solves(tmp_path, on):
    """The in-loop and the final snapshot store the state next to the entropy; without the
    slide no variable of it is in the file."""
    (tmp_path / 'data').mkdir()
    state, out = _state() if on else None, _snapshot_output()
    solver = MagicMock(get_state=lambda: out)
    interior_o = SimpleNamespace(aragog_solver=solver, structure_slide=state)
    with (
        patch.object(aragog, 'aragog_core', MagicMock(frozen_profile=lambda i: None)) as core,
        patch.object(aragog, 'cmb_gradient_state', return_value=None),
        patch.object(aragog, 'mesh_surface_pressure_state', return_value=None),
        patch.object(aragog, 'finish_snapshot'),
    ):
        core.core_temperature_state.return_value = None
        config = SimpleNamespace(
            interior_energetics=SimpleNamespace(
                write_flux_diagnostics=False, aragog=SimpleNamespace(core_bc='energy_balance')
            )
        )
        aragog.write_final_snapshot(
            config, interior_o, {'output': str(tmp_path)}, {'Time': 2e5, 'T_surf': 2000.0}
        )
    (file,) = (tmp_path / 'data').glob('*_int.nc')
    stored = read_slide_state(str(file))
    with nc.Dataset(file) as ds:
        np.testing.assert_array_equal(ds['entropy_s'][:], out.S_final)
        assert any(name.startswith('slide') for name in ds.variables) is on
    if on:
        assert np.array_equal(stored.solve.mesh, state.solve.mesh)
        assert np.array_equal(stored.grid, state.grid) and stored.row == state.row
    else:
        assert stored is None
