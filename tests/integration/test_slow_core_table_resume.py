"""The core module across a resume: its temperature table and a structure update that waits.

A run of ``tests/integration/zalmoxis_aragog_calliope.toml`` with ``core_bc = 'core_module'``,
``temperature_mode = 'liquidus_super'`` and a structure update every 100 yr stops at 250 yr and
resumes. PROTEUS keeps no state of the core table: each solve builds it from the row and the
live core. A table built from the restored row and core of the resumed run must therefore
equal, bit for bit, the table built from the stopped run at its last row.

A second run of that config is copied between a structure update and the step that applies it
to Aragog. The resumed copy must give the rows of the uninterrupted run with equal numbers,
also when the first step is limited by the top cell (``top_cell_dt_limit``).
"""

from __future__ import annotations

import pathlib
import shutil

import numpy as np
import pytest

pytest.importorskip('zalmoxis')

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

CONFIG = pathlib.Path(__file__).parent / 'zalmoxis_aragog_calliope.toml'


def _runner(outdir, tmax, dt_limit=False):
    from proteus import Proteus

    runner = Proteus(config_path=str(CONFIG))
    runner.config.params.out.path = str(outdir)
    runner.config.planet.temperature_mode = 'liquidus_super'
    runner.config.interior_energetics.aragog.core_bc = 'core_module'
    runner.config.interior_energetics.aragog.top_cell_dt_limit = dt_limit
    z = runner.config.interior_struct.zalmoxis
    z.update_interval, z.update_min_interval = 100.0, 0.0
    runner.init_directories()
    dt = runner.config.params.dt
    dt.initial, dt.minimum, dt.maximum = 50.0, 5.0, 50.0
    runner.config.params.stop.time.minimum, runner.config.params.stop.time.maximum = 100.0, tmax
    out = runner.config.params.out
    out.plot_mod, out.write_mod, out.dt_write_rel, out.archive_mod = None, 1, 0.0, 'none'
    return runner


def _tables(config, row, t_core, profiles):
    """The live-core table and the row-fit table (the energy_balance input) of one state."""
    from proteus.interior_struct.core_temperature import structure_core_table

    return (
        structure_core_table(config, row, t_core, profiles),
        structure_core_table(config, row, float(row['T_cmb'])),
    )


def _equal(a, b):
    return np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


@pytest.mark.physics_invariant
def test_the_resumed_run_builds_the_core_table_of_the_stopped_run(tmp_path, monkeypatch):
    """On the stopped run at its last row (250 yr), the table of the production dispatch
    _structure_core_table is the live-core table. At the first Aragog solve after the resume,
    before it integrates, the live-core table (restored start T_core, restored core budget) and
    the row-fit table (restored row T_cmb and structure) equal those of the stopped run bit for
    bit. A 1-ulp change of the restored T_core or T_cmb changes its table, so the comparison can
    see a restore that is off by round-off."""
    import aragog.solver as aragog_solver

    from proteus.interior_energetics.aragog_core import start_core_temperature
    from proteus.interior_energetics.wrapper import _structure_core_table

    outdir = tmp_path / 'run'
    first = _runner(outdir, 250.0)
    first.start(resume=False, offline=True)
    solver = first.interior_o.aragog_solver
    t_end = solver.get_current_core_temperature()
    end = _tables(first.config, dict(first.hf_row), t_end, solver._core_module_budget.profiles)
    assert _equal(
        _structure_core_table(first.config, first.interior_o, dict(first.hf_row)), end[0]
    )

    second = _runner(outdir, 260.0)
    seen = {}
    solve = aragog_solver.EntropySolver.solve

    def first_solve(self, *a, **k):
        if 'tables' not in seen:
            t0 = start_core_temperature(self, 'core_module')
            row = dict(second.hf_row)
            profiles = self._core_module_budget.profiles
            seen['time'], seen['t_core'] = float(row['Time']), t0
            seen['tables'] = _tables(second.config, row, t0, profiles)
            up = {**row, 'T_cmb': np.nextafter(float(row['T_cmb']), np.inf)}
            seen['canary'] = _tables(second.config, up, np.nextafter(t0, np.inf), profiles)
        return solve(self, *a, **k)

    monkeypatch.setattr(aragog_solver.EntropySolver, 'solve', first_solve)
    second.start(resume=True, offline=True)

    assert seen['time'] == pytest.approx(250.0, rel=1e-12)
    assert seen['t_core'] == t_end
    for k in (0, 1):
        assert _equal(seen['tables'][k], end[k])
        assert not _equal(seen['canary'][k], end[k])


@pytest.mark.physics_invariant
@pytest.mark.parametrize('dt_limit', [False, True], ids=['plain_step', 'top_cell_limit'])
def test_a_resume_at_a_waiting_structure_update_equals_the_uninterrupted_run(
    tmp_path, monkeypatch, dt_limit
):
    """The structure is solved again at the end of a step, and Aragog takes the new mesh in the
    next step. A resume from the files on disk between the two gives every later row of the
    uninterrupted run with equal numbers in each column except the wall-clock ``runtime``. The
    first new row holds the compression work [J], 0 when a resume skips the update. With
    ``dt_limit`` the drain time [yr] of the top cell sets the length of that step."""
    import proteus.interior_energetics.timestep as timestep
    import proteus.interior_energetics.wrapper as wrapper

    cut, starts = {}, []
    run_interior = wrapper.run_interior

    def copy_at_the_update(dirs, config, hf_all, hf_row, *args, **kwargs):
        """Copy the output folder before the first step that applies a structure update."""
        starts.append(0 if hf_all is None else len(hf_all))
        if not cut and hf_all is not None:
            last = hf_all.iloc[-1]
            if last['Time'] > 50.0 and last['struct_ref_time'] == last['Time']:
                shutil.copytree(tmp_path / 'whole', tmp_path / 'resumed')
                cut['rows'] = len(hf_all)
        return run_interior(dirs, config, hf_all, hf_row, *args, **kwargs)

    monkeypatch.setattr(wrapper, 'run_interior', copy_at_the_update)
    whole = _runner(tmp_path / 'whole', 200.0, dt_limit)
    whole.start(resume=False, offline=True)
    assert cut and len(whole.hf_all) >= cut['rows'] + 2

    starts.clear()
    drain, estimate = [], timestep._estimate_tau_drain
    monkeypatch.setattr(
        timestep, '_estimate_tau_drain', lambda *a: drain.append(estimate(*a)) or drain[-1]
    )
    resumed = _runner(tmp_path / 'resumed', 200.0, dt_limit)
    resumed.start(resume=True, offline=True)
    assert starts[0] == cut['rows']  # the resume took the row of the copy, not an earlier one

    assert len(resumed.hf_all) == len(whole.hf_all)
    for c in whole.hf_all.columns.drop('runtime'):
        np.testing.assert_array_equal(resumed.hf_all[c], whole.hf_all[c], err_msg=c)
    last, first_new = (resumed.hf_all.iloc[cut['rows'] + k] for k in (-1, 0))
    if dt_limit:
        assert first_new['Time'] - last['Time'] == pytest.approx(drain[0], rel=1e-9)
    assert abs(first_new['step_dE_compression_J']) > 1.0e26  # J, not the 0 of a skipped update
