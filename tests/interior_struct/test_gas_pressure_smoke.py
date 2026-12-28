"""A mantle that follows the gas, on a real Aragog solver: a restart equals a run without a stop.

Module under test: ``interior_struct/gas_pressure.py`` with the structure update of
``interior_energetics/aragog.py``. A 15-node solver on the PALEOS P-S tables runs one 50-yr call;
then the gas grows. The tables are at ``ARAGOG_TEST_EOS_DIR`` or ``$FWL_DATA/aragog/spider_eos``;
without them the file skips.

Invariants: the restarted solver has the start vector, the pressures and the compression work of
the running one; the work is that of the gas since the last step, once.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from proteus.interior_energetics.aragog import AragogRunner
from proteus.interior_struct.gas_pressure import row_of_last_step, surface_pressure_line
from tests.interior_energetics.test_aragog_core_balance_smoke import _EOS_DIR, _parameters

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.timeout(60),
    pytest.mark.skipif(not _EOS_DIR.is_dir(), reason=f'no P-S tables at {_EOS_DIR}'),
]

R_CORE, R_INT = 3.480e6, 6.371e6  # [m]
P_SURF = (3000.0, 4000.0, 5000.0)  # surface pressure of the solve and of the last 2 rows [bar]


def _write_structure(file, p_surf, squeeze=0.0):
    """A mantle of a structure solve at ``p_surf`` [bar]; ``squeeze`` [m] lowers its surface."""
    r = np.linspace(R_CORE, R_INT - squeeze, 60)
    depth = r[-1] - r
    rho = 4000.0 + 5.0e-4 * depth
    pressure = p_surf * 1.0e5 + 10.0 * (4000.0 * depth + 2.5e-4 * depth**2)
    columns = np.column_stack([r, pressure, rho, np.full_like(r, 10.0), 3000.0 + 0.0 * r])
    np.savetxt(file, columns, fmt='%.17e')
    with open(file, 'a') as f:
        f.write(surface_pressure_line(p_surf * 1.0e5))
    return r[-1]


@pytest.fixture(scope='module')
def eos():
    """The P-S tables, read once for the file."""
    from aragog.eos.entropy import EntropyEOS

    return EntropyEOS(_EOS_DIR)


def _solver(eos, file, p_surf, radius=R_INT):
    """A solver on the structure ``file`` at the surface pressure ``p_surf`` [bar]."""
    from aragog.solver.entropy_solver import EntropySolver

    p = _parameters()
    fields = dict(eos_method=2, eos_file=str(file), outer_radius=radius)
    p = replace(p, mesh=replace(p.mesh, **fields, gas_pressure_now=p_surf * 1.0e5))
    solver = EntropySolver(p, entropy_eos=eos)
    solver.initialize()
    return solver


@pytest.mark.physics_invariant
@pytest.mark.parametrize('solve_waits', [False, True], ids=['gas_alone', 'solve_waits'])
def test_a_restart_equals_the_run_without_a_stop(tmp_path, eos, solve_waits):
    """The run stops after a row whose outgassing raised the gas from 4,000 to 5,000 bar, 1,000 bar
    above the last structure solve, or right after a new solve at 4,000 bar. The restart has the
    pressures, the entropy and the compression work of the run without a stop. A restart that
    starts at the gas of its own row books no work of the 1,000 bar."""
    config = MagicMock()
    config.params.resume = True
    config.interior_struct.module = 'zalmoxis'
    config.interior_struct.zalmoxis.gas_pressure = 'follow'
    config.interior_energetics.aragog.core_bc = 'energy_balance'
    before, live = tmp_path / 'before.dat', tmp_path / 'zalmoxis_output.dat'
    _write_structure(before, P_SURF[0])
    radius = _write_structure(live, P_SURF[0])

    running = _solver(eos, live, P_SURF[1])
    running.set_initial_entropy(np.linspace(3100.0, 3000.0, 14))
    running.solve()
    state = np.array(running._solution.y[:, -1])
    n = running._n_stag
    if solve_waits:
        radius = _write_structure(live, P_SURF[1], squeeze=400.0)

    row = {'Time': 50.0, 'P_surf': P_SURF[2], 'R_int': radius, 'R_core': R_CORE}
    row.update(gravity=10.0, F_atm=1.0e5, T_eqm=255.0, M_core=1.85e24)
    rows = pd.DataFrame({'P_surf': P_SURF})
    start = row_of_last_step(config, row, rows)['P_surf']
    assert start == pytest.approx(P_SURF[1])

    def resumed(p_surf):
        solver = _solver(eos, before, p_surf)
        solver.parameters.mesh.eos_file = str(live)
        solver.set_initial_dSdr_cmb(state[n])
        solver.set_initial_entropy(state[:n])
        return solver

    results = {}
    for name, solver, update in (
        ('loop', running, AragogRunner._apply_structure_update),
        ('restart', resumed(start), AragogRunner._replay_structure_update),
        ('late', resumed(P_SURF[2]), AragogRunner._replay_structure_update),
    ):
        interior_o = SimpleNamespace(aragog_solver=solver, ic=2, tides=np.zeros(n))
        interior_o._last_entropy = state[:n].copy()
        with patch.object(AragogRunner, '_refresh_entropy_eos'):
            update(config, dict(row), interior_o, 50.0)
        results[name] = (solver._last_compression_J, solver._S0, solver._P_basic_flat)
        assert solver._P_basic_flat[-1] == pytest.approx(P_SURF[2] * 1.0e5, abs=1.0)

    work = {name: r[0] for name, r in results.items()}
    assert work['restart'] == pytest.approx(work['loop'], rel=1e-9)
    np.testing.assert_allclose(results['restart'][1], results['loop'][1], rtol=1e-12)
    np.testing.assert_array_equal(results['restart'][2], results['loop'][2])

    gas = np.sum(
        running._mass_flat / running.evaluator.mesh.staggered_effective_density.ravel()
    )
    gas *= (P_SURF[2] - P_SURF[1]) * 1.0e5  # sum of m dP / rho of the mesh [J]
    if solve_waits:
        assert work['loop'] > 0.9 * gas
    else:
        assert work['loop'] == pytest.approx(gas, rel=0.15)  # the table has another density
        assert work['late'] == pytest.approx(0.0, abs=1e-9 * gas)
    assert work['loop'] - work['late'] == pytest.approx(gas, rel=0.15)
