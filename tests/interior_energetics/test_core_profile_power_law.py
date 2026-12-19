"""Tests of the power-law core adiabat T = T_cmb (P / P_cmb)^n in the PROTEUS core paths.

The config section ``[interior_energetics.aragog.core_module]`` selects the law with
``adiabat_mode = "power_law"`` and its exponent ``adiabat_exponent``. Both the Aragog core
budget and the core temperature table handed to Zalmoxis must use the same law.
"""

from __future__ import annotations

from types import SimpleNamespace

import attrs
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from proteus.config._interior import AragogCoreModule
from proteus.interior_energetics.aragog_core import (
    SOLVER_ONLY_KEYS,
    config_core_params,
    fitted_core_budget,
)
from proteus.interior_struct.core_temperature import structure_core_table

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

ROW = {'M_core': 1.94e24, 'P_center': 3.676e11, 'R_core': 3.4387e6, 'P_cmb': 1.333e11}
T_CMB = 4300.0


def _config(**core):
    return SimpleNamespace(
        interior_energetics=SimpleNamespace(
            aragog=SimpleNamespace(
                core_bc='energy_balance', core_module=AragogCoreModule(**core)
            )
        )
    )


def test_core_module_section_has_the_adiabat_mode_and_exponent():
    """The mode takes 'exact' or 'power_law' (an introspectable in_ validator) and the exponent
    is 0.35 by default; a non-positive exponent or an unknown mode is refused at load."""
    fields = attrs.fields_dict(AragogCoreModule)
    assert set(fields['adiabat_mode'].validator.options) == {'exact', 'power_law'}
    assert AragogCoreModule().adiabat_exponent == pytest.approx(0.35, rel=0, abs=0)
    for bad in (0.0, -0.35):
        with pytest.raises(ValueError, match='adiabat_exponent'):
            AragogCoreModule(adiabat_mode='power_law', adiabat_exponent=bad)
    with pytest.raises(ValueError, match='adiabat_mode'):
        AragogCoreModule(adiabat_mode='small_radius')


@pytest.mark.physics_invariant
def test_structure_core_table_follows_the_power_law():
    """With the power law the Zalmoxis core table holds T = T_cmb (P/P_cmb)^0.35 at every node,
    starts at (P_cmb, T_cmb) and its centre is hotter than the constant-alpha table by > 2 %."""
    p, t = structure_core_table(_config(adiabat_mode='power_law'), dict(ROW), T_CMB)
    np.testing.assert_allclose(t, T_CMB * (p / ROW['P_cmb']) ** 0.35, rtol=1e-12, atol=0.0)
    assert p[0] == pytest.approx(ROW['P_cmb'], rel=1e-12)
    assert p[-1] == pytest.approx(ROW['P_center'], rel=1e-6)
    _, t_exact = structure_core_table(_config(adiabat_mode='exact'), dict(ROW), T_CMB)
    assert t[-1] > 1.02 * t_exact[-1]


@pytest.mark.physics_invariant
@settings(max_examples=25, deadline=None)
@given(n=st.floats(min_value=0.1, max_value=0.8))
def test_structure_core_table_takes_the_configured_exponent(n):
    """For any configured exponent the table centre is T_cmb (P_cen/P_cmb)^n."""
    p, t = structure_core_table(
        _config(adiabat_mode='power_law', adiabat_exponent=n), dict(ROW), T_CMB
    )
    assert t[-1] == pytest.approx(T_CMB * (p[-1] / ROW['P_cmb']) ** n, rel=1e-12)


@pytest.mark.physics_invariant
def test_fitted_core_budget_and_structure_table_use_one_law():
    """The core budget fitted for the solver carries the mode and exponent of the config, and
    its adiabat at the centre equals the centre of the Zalmoxis table of the same structure."""
    core = AragogCoreModule(adiabat_mode='power_law', adiabat_exponent=0.33)
    params = config_core_params(core)
    solver = SimpleNamespace(
        parameters=SimpleNamespace(
            boundary_conditions=SimpleNamespace(core_module_params=params)
        ),
        _r_basic_flat=np.array([ROW['R_core']]),
        _P_basic_flat=np.array([ROW['P_cmb']]),
    )
    budget, _ = fitted_core_budget(solver, ROW['M_core'], ROW['P_center'])
    prof = budget.profiles
    assert prof.adiabat_mode == 'power_law' and prof.adiabat_exponent == pytest.approx(0.33)
    _, t = structure_core_table(
        _config(adiabat_mode='power_law', adiabat_exponent=0.33), dict(ROW), T_CMB
    )
    assert float(prof.adiabat(0.0, T_CMB)) == pytest.approx(t[-1], rel=1e-9)
    assert not set(SOLVER_ONLY_KEYS) & {'adiabat_mode', 'adiabat_exponent'}


def test_config_core_params_passes_the_exponent_with_the_power_law_only():
    """The flat Aragog keys of the section drop the diagnostics-only keys always and the
    exponent with 'exact', so that Aragog's refusal of a stray exponent never fires."""
    exact = config_core_params(AragogCoreModule())
    power = config_core_params(AragogCoreModule(adiabat_mode='power_law', adiabat_exponent=0.3))
    assert exact['adiabat_mode'] == 'exact' and 'adiabat_exponent' not in exact
    assert power['adiabat_exponent'] == pytest.approx(0.3, rel=0, abs=0)
    for params in (exact, power):
        assert not {'f_ohm', 'flux_geometry'} & set(params)
        assert params['c_p'] == pytest.approx(840.0, rel=0, abs=0)
