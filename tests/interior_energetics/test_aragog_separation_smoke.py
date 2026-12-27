"""Tests for the gravitational separation of the Aragog solver that PROTEUS builds.

``AragogRunner.setup_solver`` builds a 40-node Aragog from a configuration file with the
sub-cell melt fractions and the mesh end cells of a long run, on the PALEOS P-S tables that a
PROTEUS run writes to ``data/spider_eos``. The tables are found as in the Aragog tests, at
``ARAGOG_TEST_EOS_DIR`` or ``$FWL_DATA/aragog/spider_eos``; without them the file skips.

Invariants checked:
- between cells of equal melt fraction, the 2 settings of ``separation_heat`` give fluxes in
  the ratio of the 2 heats at the pressure of the face, and no flux crosses the core;
- with the melt viscosity as drag, the solid rheology leaves the separation flux as it is;
- with the mixture viscosity as drag, the solid rheology changes it and a step completes.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from proteus.config import read_config_object

_EOS_DIR = Path(
    os.environ.get('ARAGOG_TEST_EOS_DIR')
    or f'{os.environ.get("FWL_DATA", "")}/aragog/spider_eos'
)
_NODES = 40

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.timeout(120),  # a step with solid rheology takes about 30 s
    pytest.mark.skipif(not _EOS_DIR.is_dir(), reason=f'no P-S tables at {_EOS_DIR}'),
]


def _config(folder, heat='phase', drag='melt', rheology=False):
    """An Aragog configuration with the separation settings under test."""
    path = folder / 'user.toml'
    path.write_text(f"""
config_version = "3.4"
[planet]
mass_tot = 1.0
volatile_mode = "elements"
[planet.elements]
O_mode = "ic_chemistry"
H_mode = "oceans"
H_budget = 1.0
[interior_struct]
module = "spider"
core_density = 10500.0
core_heatcap = 880.0
core_frac_mode = "radius"
melting_dir = "Monteux-600"
eos_dir = "WolfBower2018_MgSiO3"
[interior_energetics]
module = "aragog"
num_levels = {_NODES}
heat_radiogenic = false
heat_tidal = false
trans_grav_sep = true
trans_mixing = false
rfront_loc = 0.4
rfront_wid = 0.2
[interior_energetics.aragog]
backend = "numpy"
core_bc = "energy_balance"
cmb_cell_thickness = 3000.0
surface_cell_thickness = 1000.0
separation_subcell = true
separation_buoyancy = "mixture"
separation_viscosity = "{drag}"
separation_heat = "{heat}"
[interior_energetics.aragog.rheology]
enabled = {str(rheology).lower()}
""")
    return read_config_object(path)


def _solver(folder, melt, **settings):
    """The solver that PROTEUS builds, with its state at the melt fraction ``melt`` of the cells."""
    from proteus.data import LOOKUP_WOLF_BOWER_2018_1TPA, dataset_dir
    from proteus.interior_energetics.aragog import AragogRunner

    # The P-T folder has to exist; the entropy solver takes its properties from the P-S tables.
    lookup = dataset_dir(LOOKUP_WOLF_BOWER_2018_1TPA, data_root=folder)
    lookup.mkdir(parents=True, exist_ok=True)
    (lookup / 'heat_capacity_melt.dat').touch()
    interior = SimpleNamespace(tides=np.zeros(_NODES - 1), _spider_eos_dir=str(_EOS_DIR))
    row = {'R_int': 6.371e6, 'R_core': 3.48e6, 'gravity': 9.81, 'T_eqm': 255.0, 'F_atm': 1e3}
    with (
        patch('proteus.interior_energetics.aragog.FWL_DATA_DIR', folder),
        patch('proteus.interior_energetics.aragog._melting_curve_files', return_value=('', '')),
    ):
        AragogRunner.setup_solver(_config(folder, **settings), row, interior, str(folder))
    solver = interior.aragog_solver
    solver.parameters.solver.end_time = 1.0e-9  # [yr], a call that leaves the state as it is
    solver.initialize()
    P, eos = np.asarray(solver._P_stag_flat), solver.entropy_eos
    S_sol, S_liq = eos.solidus_entropy(P), eos.liquidus_entropy(P)
    S = S_sol + melt * (S_liq - S_sol)
    solver.set_initial_entropy(S)
    solver.state.update(S, 0.0)
    return solver


@pytest.mark.physics_invariant
@pytest.mark.parametrize('melt', [0.1, 0.4, 0.8])
def test_the_configured_heat_sets_the_flux_between_equal_cells(tmp_path, melt):
    """Between cells of equal melt fraction x the flux of ``'phase'`` is that of ``'interval'``
    times L(x) / L_interval at the pressure of the face, with L(x) = T A - D (x c_l + (1 - x) c_s).
    At a kink of the melting curve the sub-cell melt fraction of a face is up to 3e-6 from x,
    which moves the ratio by 2e-7."""
    solver = _solver(tmp_path, melt, heat='phase')
    phase = solver.state.jgrav_heat
    interval = _solver(tmp_path, melt, heat='interval').state.jgrav_heat
    eos, P = solver.entropy_eos, np.asarray(solver._P_basic_flat)
    S_s, S_l = eos.solidus_entropy(P), eos.liquidus_entropy(P)
    at = eos._lookup_at_phase_boundary
    (T_s, c_s), (T_l, c_l) = (
        [at(name, P, side) for name in ('temperature', 'heat_capacity')]
        for side in ('solid', 'melt')
    )
    D, A = T_l - T_s, S_l - S_s
    heat = (T_s + melt * D) * A - D * (melt * c_l + (1.0 - melt) * c_s)

    drains = interval > 1.0  # [W m-2]; near the surface the melt of the tables is denser
    assert np.count_nonzero(drains) >= 20
    ratio = phase[drains] / interval[drains]
    np.testing.assert_allclose(ratio, (heat / eos.latent_heat(P))[drains], rtol=1e-6)
    assert np.max(np.abs(ratio - 1.0)) > 0.1  # a heat that ignores the setting gives 1
    assert [*phase[[0, -1]], *interval[[0, -1]]] == [0.0] * 4


@pytest.mark.physics_invariant
def test_the_solid_rheology_acts_on_the_separation_through_the_mixture_only(tmp_path):
    """Melt that drains with its own viscosity does not feel the solid, so its flux is the same
    with and without the solid rheology. With the mixture viscosity as drag the flux changes."""
    melt = np.linspace(0.7, 0.1, _NODES - 1)
    flux = {
        (drag, on): _solver(tmp_path, melt, drag=drag, rheology=on).state.jgrav_heat
        for drag in ('melt', 'mixture')
        for on in (False, True)
    }
    assert np.count_nonzero(flux['melt', False] > 1.0) >= 20
    np.testing.assert_array_equal(flux['melt', True], flux['melt', False])
    drains = flux['mixture', False] > 1.0
    assert np.count_nonzero(drains) >= 10
    change = flux['mixture', True][drains] / flux['mixture', False][drains] - 1.0
    assert np.max(np.abs(change)) > 0.1


@pytest.mark.physics_invariant
@pytest.mark.parametrize('ends', [(0.7, 0.1), (0.1, 0.7), (0.4, 0.4)])
def test_a_call_with_solid_rheology_and_the_mixture_drag_returns_its_state(tmp_path, ends):
    """With the rheological transition at 0.4 and its width 0.2 the separation flux has 1 peak at
    the solid viscosity of the state, so ``get_state`` returns the state in place of a stop."""
    melt = np.linspace(*ends, _NODES - 1)
    solver = _solver(tmp_path, melt, drag='mixture', rheology=True)
    solver.solve()
    out = solver.get_state()
    np.testing.assert_allclose(out.phi_stag, melt, atol=0.02)
    assert np.ptp(np.log10(out.visc_solid_b[1:-1])) > 0.1  # the solid follows the state
    assert np.count_nonzero(out.jgrav_b > 0.0) >= 20
