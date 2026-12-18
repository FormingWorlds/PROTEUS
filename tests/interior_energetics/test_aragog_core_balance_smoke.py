"""Tests for proteus.interior_energetics.aragog_core_balance against a real Aragog solver.

A 15-node energy_balance EntropySolver with the core cooling boundary that PROTEUS sets
runs one 50-yr call from a mantle hotter at the base, on the PALEOS P-S tables a PROTEUS
run writes to ``data/spider_eos``. The tables are found as in the Aragog tests, at
``ARAGOG_TEST_EOS_DIR`` or ``$FWL_DATA/aragog/spider_eos``; without them the file skips.

Invariants checked:
- the core heat content over the capacity is the CMB basic-node temperature Aragog reports;
- the core heat change of the call plus the CMB heat is the closure term of Aragog's own
  CMB check;
- a structure update on an unchanged mesh books exactly 0.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from proteus.interior_energetics import aragog_core_balance as acb

_EOS_DIR = Path(
    os.environ.get('ARAGOG_TEST_EOS_DIR')
    or f'{os.environ.get("FWL_DATA", "")}/aragog/spider_eos'
)

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.timeout(60),
    pytest.mark.skipif(not _EOS_DIR.is_dir(), reason=f'no P-S tables at {_EOS_DIR}'),
]


def _parameters():
    """Earth-sized mantle on 15 nodes, grey-body surface, energy_balance core."""
    from aragog import parser as ap

    phase = dict(heat_capacity=1000.0, thermal_conductivity=4.0, thermal_expansivity=3e-5)
    return ap.Parameters(
        boundary_conditions=ap._BoundaryConditionsParameters(
            outer_boundary_condition=1,
            outer_boundary_value=1500.0,
            inner_boundary_condition=1,  # core cooling, as PROTEUS sets it
            inner_boundary_value=0.0,
            emissivity=1.0,
            equilibrium_temperature=255.0,
            core_heat_capacity=880.0,
            core_bc='energy_balance',
        ),
        energy=ap._EnergyParameters(
            conduction=True,
            convection=True,
            gravitational_separation=False,
            mixing=False,
            radionuclides=False,
            tidal=False,
            solver_method='radau',
        ),
        initial_condition=ap._InitialConditionParameters(),
        mesh=ap._MeshParameters(
            outer_radius=6.371e6,
            inner_radius=3.480e6,
            number_of_nodes=15,
            mixing_length_profile='nearest_boundary',
            core_density=10500.0,
            eos_method=1,
        ),
        phase_solid=ap._PhaseParameters(
            density=4200.0, melt_fraction=0.0, viscosity=1e21, **phase
        ),
        phase_liquid=ap._PhaseParameters(
            density=4000.0, melt_fraction=1.0, viscosity=10.0, **phase
        ),
        phase_mixed=ap._PhaseMixedParameters(
            latent_heat_of_fusion=4.0e5,
            rheological_transition_melt_fraction=0.4,
            rheological_transition_width=0.15,
            solidus='solidus.dat',
            liquidus='liquidus.dat',
            phase='mixed',
            phase_transition_width=0.01,
            grain_size=1.0e-3,
        ),
        radionuclides=[],
        solver=ap._SolverParameters(start_time=0.0, end_time=50.0, atol=1e-6, rtol=1e-6),
    )


@pytest.fixture(scope='module')
def eos():
    """The P-S tables, read once for the file."""
    from aragog.eos.entropy import EntropyEOS

    return EntropyEOS(_EOS_DIR)


@pytest.fixture
def solved(eos):
    """A solver after one call from S = 3100 J/kg/K at the base to 3000 at the top."""
    from aragog.solver.entropy_solver import EntropySolver

    solver = EntropySolver(_parameters(), entropy_eos=eos)
    solver.initialize()
    solver.set_initial_entropy(np.linspace(3100.0, 3000.0, 14))
    solver.solve()
    return solver, solver.get_state()


@pytest.mark.physics_invariant
def test_heat_content_over_capacity_is_the_basic_node_temperature(solved):
    """Core heat content divided by capacity gives the CMB node temperature.

    Basal layers constructed outside the run test whether the calculation
    uses the node entropy for both signs of the entropy gradient.
    """
    solver, out = solved
    y = np.asarray(solver._solution.y)
    c = acb.core_capacity(solver)
    t_node = acb.core_heat_content(solver, y[:, -1]) / c
    assert t_node == pytest.approx(float(np.ravel(out.T_basic)[0]), rel=1e-12)
    assert 3000.0 < t_node < 6000.0
    m_core = 10500.0 * 4.0 / 3.0 * np.pi * 3.480e6**3
    assert c / (880.0 * m_core) == pytest.approx(float(solver._core_tfac), rel=1e-6)
    assert float(solver._core_tfac) > 1.05  # the capacity carries tfac_core_avg

    layer = y[:, 0].copy()
    n = solver._n_stag
    layer[:n] = 3000.0
    layer[n] = 0.0
    t_at_cell_entropy = acb.core_heat_content(solver, layer) / c
    # Node entropy minus cell entropy in J/kg/K at the base of the mantle.
    for delta_s in (100.0, -100.0):
        layer[n] = -delta_s / solver._cmb_dr_half
        solver.state.update(layer[:n], 0.0, dSdr_cmb=layer[n])
        t_boundary = float(np.ravel(solver.state.T_basic_diag)[0])
        t_layer = acb.core_heat_content(solver, layer) / c
        assert t_layer == pytest.approx(t_boundary, rel=1e-12)
        assert np.sign(delta_s) * (t_layer - t_at_cell_entropy) > 1.0


@pytest.mark.physics_invariant
def test_heat_change_plus_cmb_heat_is_the_aragog_closure_term(solved):
    """``C dT_node + q`` of the call equals the closure term ``r`` of Aragog's CMB check,
    for a cooling core; leaving out tfac or the node extrapolation misses it."""
    solver, out = solved
    y = np.asarray(solver._solution.y)
    q = float(out.step_dE_F_cmb_J)
    dE = acb.core_heat_content(solver, y[:, -1]) - acb.core_heat_content(solver, y[:, 0])
    r = float(solver.cmb_ledger['r'])
    assert dE + q == pytest.approx(r, abs=1e-9 * abs(q))
    assert q > 0.0 and dE < 0.0  # the core loses heat to the mantle
    assert abs(dE / float(solver._core_tfac) + q - r) > 1e-3 * abs(q)
    cells = [y[:, k].copy() for k in (0, -1)]
    for state in cells:
        state[solver._n_stag] = 0.0
    dE_cell = acb.core_heat_content(solver, cells[1]) - acb.core_heat_content(solver, cells[0])
    assert abs(dE_cell + q - r) > 1e-3 * abs(q)


@pytest.mark.physics_invariant
def test_an_update_on_an_unchanged_mesh_books_zero(solved):
    """A reset onto the same mesh with the end entropy handed back keeps the CMB gradient
    of the solution, so the booked heat is exactly 0."""
    solver, _ = solved
    interior_o = SimpleNamespace()
    before = acb.heat_before_update(interior_o, solver)
    s_end = np.array(solver.entropy_staggered[:, -1])
    solver.reset()
    solver.set_initial_entropy(s_end)
    acb.book_core_across_update(interior_o, solver, before)
    assert interior_o._core_struct_booked == 0.0
    assert interior_o._core_heat_end == before
    assert 1.0e30 < before < 2.0e31  # about 2e27 J/K at 4700 K
