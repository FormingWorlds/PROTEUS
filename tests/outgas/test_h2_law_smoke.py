"""Smoke tests: the H2 laws of the real CALLIOPE solve through the PROTEUS wrapper.

Each solve closes H, C, N, S and O over gas and melt. ``test_h2_law_validation.py`` checks the
melt H2 against the published laws.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip('calliope')

from proteus.outgas.calliope import calc_surface_pressures
from tests.outgas._calliope_helpers import (  # noqa: F401
    _cold_start_config,
    _restore_global_rng,
    _surface_pressure_hf_row,
)

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]

ROOT = Path(__file__).resolve().parents[2]
LAWS = ('none', 'basalt_chaudhari25', 'basalt_gilmore26')


def _solve(tmp_path, law, H_kg, T_magma, dIW, source='user_constant', O_kg=None):
    """Row after 1 solve of a molten Earth-mass mantle with a small C, N and S budget."""
    config = _cold_start_config()
    config.outgas.calliope.solubility_H2 = law
    config.outgas.calliope.nguess = 1000
    config.outgas.calliope.nsolve = 3000
    config.outgas.fO2_shift_IW = dIW
    config.outgas.solver_rtol = 1e-8
    config.outgas.mass_thresh = 1.0
    config.planet.fO2_source = source
    hf_row = _surface_pressure_hf_row()
    budgets = {'H': H_kg, 'C': 1.0e20, 'N': 1.0e19, 'S': 1.0e20}
    hf_row.update(T_magma=T_magma, **{f'{e}_kg_total': m for e, m in budgets.items()})
    if O_kg is not None:
        hf_row['O_kg_total'] = budgets['O'] = O_kg
    calc_surface_pressures({'output': str(tmp_path)}, config, hf_row)
    for e, m in budgets.items():
        held = sum(hf_row[f'{e}_kg_{r}'] for r in ('atm', 'liquid', 'solid'))
        assert held == pytest.approx(m, rel=1e-6), e
    return hf_row


@pytest.mark.physics_invariant
def test_each_law_moves_h2_into_the_melt_and_closes_the_budgets(tmp_path):
    """1 Earth ocean of H at IW-2 and 2500 K: no melt H2 without a law, more with one."""
    rows = {law: _solve(tmp_path, law, 1.55e20, 2500.0, -2.0) for law in LAWS}
    assert rows['none']['H2_kg_liquid'] == 0.0
    for law in LAWS[1:]:
        row = rows[law]
        assert row['H2_kg_liquid'] > 1e17
        assert row['P_surf'] < rows['none']['P_surf']
        assert row['H2_miscible'] == 0.0  # far below 2 GPa


@pytest.mark.physics_invariant
def test_the_oxygen_budget_path_gets_the_law_and_marks_a_miscible_state(tmp_path):
    """The O budget of a solve at IW-3 gives that offset back with the same melt H2. With 7.5
    wt% of H the gas is above 2 GPa, where H2 and melt mix above 3487 K: the flag is 1 at
    3500 K and 0 at 3300 K."""
    hot = _solve(tmp_path, 'basalt_gilmore26', 3.0e23, 3500.0, -3.0)
    back = _solve(
        tmp_path, 'basalt_gilmore26', 3.0e23, 3500.0, -1.0, 'from_O_budget', hot['O_kg_total']
    )
    assert back['fO2_shift_IW_derived'] == pytest.approx(-3.0, abs=1e-3)
    assert back['H2_kg_liquid'] == pytest.approx(hot['H2_kg_liquid'], rel=1e-3)
    cold = _solve(tmp_path, 'basalt_gilmore26', 3.0e23, 3300.0, -3.0)
    assert min(row['P_surf'] for row in (hot, back, cold)) > 2.0e4
    assert [row['H2_miscible'] for row in (hot, back, cold)] == [1.0, 1.0, 0.0]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['calliope', 'atmodeller', 'dummy'])
def test_the_law_changes_the_start_budget_of_a_calliope_run_only(tmp_path, module):
    """CALLIOPE turns start pressures into element budgets for every outgassing module. Its H2
    law adds dissolved H to the budget of a CALLIOPE run and leaves the others as they are."""
    from proteus.config import read_config_object
    from proteus.outgas.wrapper import calc_target_elemental_inventories
    from proteus.utils.coupler import ZeroHelpfileRow

    config = read_config_object(ROOT / 'input' / 'dummy.toml')
    config.outgas.module, config.planet.volatile_mode = module, 'gas_prs'
    config.planet.gas_prs.H2O, config.outgas.fO2_shift_IW = 20.0, -2.0
    state = {'M_mantle': 4.03e24, 'M_int': 5.97e24, 'M_planet': 5.97e24, 'R_int': 6.37e6}
    state |= {'gravity': 9.81, 'T_magma': 4000.0, 'Phi_global': 1.0}
    budget = {}
    for law in LAWS:
        config.outgas.calliope.solubility_H2 = law
        row = ZeroHelpfileRow() | state
        calc_target_elemental_inventories({'output': str(tmp_path)}, config, row)
        budget[law] = row['H_kg_total']
    assert budget['none'] > 1e20
    if module == 'calliope':
        assert budget['basalt_gilmore26'] > 1.5 * budget['none']
        assert budget['basalt_gilmore26'] > budget['basalt_chaudhari25'] > budget['none']
    else:
        assert budget['none'] == budget['basalt_chaudhari25'] == budget['basalt_gilmore26']
