"""Element closure of a CALLIOPE step with an element below the mass threshold.

Module under test: ``proteus.outgas.calliope``, through the escape and outgassing steps and the
closure check of the main loop (``assert_mass_conservation``), on real CALLIOPE solves.
Invariant: the total of an element below the threshold equals its gas, melt and solid mass.

Related documentation:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
- docs/Explanations/outgas.md: Where an element below the mass threshold is booked
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from helpers import PROTEUS_ROOT

from proteus import Proteus
from proteus.config import read_config_object
from proteus.outgas.trapping import derived_total_elements, trapping_active
from proteus.outgas.wrapper import run_outgassing_and_vapourisation
from proteus.utils.coupler import ZeroHelpfileRow, assert_mass_conservation

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]


def _step(tmp_path, element, kg, phi=1.0, escape=None, rate=0.0, returned=0.0):
    """Row after an escape and an outgassing step on ``kg`` [kg] of one element in the gas,
    beside 2e15 kg of it in the solid and 1e21 kg of H; the escape rate is in kg/s."""
    config = read_config_object(PROTEUS_ROOT / 'input' / 'dummy.toml')
    config.outgas.module = 'calliope'
    config.outgas.trap_mode = 'front'
    config.outgas.mass_thresh = 1.0e16
    config.outgas.fO2_shift_IW = 2.0
    config.planet.fO2_source = 'user_constant'
    config.params.stop.escape.p_stop = 3.0  # bar; the threshold is then mass_thresh
    config.escape.module = escape
    config.escape.reservoir = 'outgas'
    config.escape.dummy.rate = rate
    row = ZeroHelpfileRow()
    row.update(Time=10.0, T_magma=2200.0, Phi_global=phi, M_mantle=4e24, M_core=2e24)
    row.update(M_int=6e24, M_planet=6.01e24, R_int=6.3e6, gravity=10.0, P_surf=200.0)
    row.update(H_kg_atm=1e21, H_kg_total=1e21, M_atm=1e21 + kg, trap_kg_returned=returned)
    row.update({f'{element}_kg_{r}': 2e15 for r in ('solid', 'trapped')})
    row.update({f'{element}_kg_atm': kg, f'{element}_kg_total': kg + 2e15})
    runner = SimpleNamespace(
        config=config, hf_row=row, loops={'total': 100, 'init_loops': 2}, crystallized=False,
        desiccated=False, lid_sealed=False, directories={}, atmos_o=None,
        interior_o=SimpleNamespace(dt=1.0),
    )  # fmt: skip
    Proteus._run_escape_step(runner)
    run_outgassing_and_vapourisation({'output': str(tmp_path)}, config, row, False)
    assert_mass_conservation(
        row,
        check_element_closure=trapping_active(config),
        derived_elements=derived_total_elements(config),
        closure_rtol=config.outgas.solver_rtol,
    )
    return row


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('escape', 'rate', 'returned'),
    [('dummy', 0.0, 0.0), (None, 0.0, 0.0), ('dummy', 1.0e5, 1.0e15)],
    ids=['escape rate 0', 'escape off', 'step after a remelt'],
)
def test_sulfur_that_the_solve_drops_stays_in_the_melt(tmp_path, escape, rate, returned):
    """CALLIOPE returns no gas and no melt for 1e15 kg of S over a molten mantle, inside its
    mass tolerance. That mass is then in the melt, and the step passes the closure check."""
    row = _step(tmp_path, 'S', 1e15, escape=escape, rate=rate, returned=returned)
    assert row['S_kg_total'] == pytest.approx(3e15, rel=1e-3)  # the floor did not empty it
    assert row['S_kg_atm'] < 1e-3 * 1e15
    assert row['S_kg_liquid'] + row['S_kg_atm'] == pytest.approx(
        row['S_kg_total'] - 2e15, rel=1e-9
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('phi', [0.0, 1.0])
@pytest.mark.parametrize('kg', [9e15, 1e12, 1e6])
@pytest.mark.parametrize('element', ['N', 'S'])
def test_an_element_below_the_threshold_closes(tmp_path, element, kg, phi):
    """The gas and the melt of N and S add up to the mass that the solve sees, from 1e6 kg up
    to just below the threshold. Without melt the solve puts it in the gas."""
    row = _step(tmp_path, element, kg, phi=phi)
    parts = row[f'{element}_kg_atm'] + row[f'{element}_kg_liquid']
    assert row[f'{element}_kg_liquid'] >= 0.0  # also where the gas holds a round-off too much
    assert parts == pytest.approx(kg, rel=1e-4)  # outgas.solver_rtol
    if phi == 0.0:
        assert row[f'{element}_kg_atm'] == pytest.approx(kg, rel=1e-3)
