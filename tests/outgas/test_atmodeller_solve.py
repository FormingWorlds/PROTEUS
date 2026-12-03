"""Tests for the atmodeller 2.x solve in ``proteus.outgas.atmodeller``.

The model is the :class:`FakeModel` of ``_atmodeller_fake``; the species,
``Planet`` and ``Parameters`` objects are atmodeller's own. Covered: the
oxygen fugacity target from CALLIOPE's IW buffer, the network rules (no
dissolved species without melt, the noble-gas mole floor), the model reuse,
and the checks every accepted solve must pass (convergence, finite values,
surface pressure, element closure, the O2 activity target).

See ``docs/How-to/testing.md``.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from calliope.oxygen_fugacity import OxygenFugacity

from tests.outgas._atmodeller_fake import FakeModel, element_totals, molar_mass, solved

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

atmodeller = pytest.importorskip('atmodeller')

from proteus.outgas.atmodeller import (  # noqa: E402
    NOBLE_MOL_FLOOR,
    _o2_log10_fugacity,
    calc_surface_pressures_atmodeller,
)
from proteus.utils.constants import noble_gases  # noqa: E402

_IW = OxygenFugacity('hirschmann')
_GASES = ('H2O', 'CO2', 'H2', 'CH4', 'CO', 'N2', 'NH3', 'S2', 'SO2', 'H2S', 'O2', *noble_gases)


def _config(source: str = 'user_constant', shift: float = 2.0):
    """MagicMock config with every atmodeller field the wrapper reads."""
    config = MagicMock()
    config.outgas.module = 'atmodeller'
    config.outgas.fO2_shift_IW = shift
    config.outgas.T_floor = 1200.0
    config.outgas.mass_thresh = 1e8
    config.outgas.solver_atol = 1e-6
    config.outgas.solver_rtol = 1e-4
    atm = config.outgas.atmodeller
    atm.solver_max_steps = 1024
    atm.solver_multistart = 10
    atm.include_condensates = False
    for gas in ('H2O', 'CO2', 'H2', 'N2', 'S2', 'CO', 'CH4'):
        setattr(atm, f'solubility_{gas}', None)
    atm.solubility_H2O = 'H2O_peridotite_sossi23'
    for gas in _GASES:
        setattr(atm, f'eos_{gas}', None)
    config.planet.fO2_source = source
    config.interior_struct.core_frac = 0.55
    return config


def _row(T: float = 2500.0, phi: float = 1.0, **kg) -> dict:
    """Helpfile row with planet state and element totals [kg] (others 0)."""
    row = {
        'M_planet': 5.97e24,
        'R_int': 6.371e6,
        'T_magma': T,
        'Phi_global': phi,
        'gravity': 9.81,
    }
    for el in ('H', 'C', 'N', 'S', 'O', *noble_gases):
        row[f'{el}_kg_total'] = float(kg.get(el, 0.0))
    return row


def _h_output(T: float, log10_fO2: float, **kw):
    """Fake H-O solve at ``T`` with the O2 activity at ``log10_fO2``."""
    gas = {'H2O': (40.0, 2.0e20), 'H2': (4.0, 1.0e19), 'O2': (10.0**log10_fO2, 1.0e12)}
    return solved(gas, melt={'H2O': 5.0e19}, **kw)


def _run(config, row, model, **spies):
    """Run the wrapper with ``model`` as EquilibriumModel and spies on Planet and Parameters."""
    planet = patch.object(
        atmodeller.Planet, 'from_species', side_effect=atmodeller.Planet.from_species
    )
    params = patch('atmodeller.Parameters', side_effect=atmodeller.Parameters)
    with patch('atmodeller.EquilibriumModel', new=model), planet as p_spy, params as k_spy:
        calc_surface_pressures_atmodeller({'output': '/tmp'}, config, row)
    return p_spy, k_spy


@pytest.mark.parametrize('T', [700.0, 2500.0, 8148.0, 8200.0, 12000.0])
@pytest.mark.parametrize('source', ['user_constant', 'from_mantle_redox'])
def test_buffered_fo2_target_is_calliope_iw_plus_the_offset(source, T):
    """The O2 fugacity target is CALLIOPE's 1 bar IW plus the offset, above 8148 K too."""
    row = {'fO2_shift_IW_mantle': -1.7}
    offset = 2.0 if source == 'user_constant' else -1.7
    assert _o2_log10_fugacity(_config(source, shift=2.0), row, T) == _IW(T, offset)


def test_from_o_budget_has_no_fo2_target():
    """Under from_O_budget the O budget constrains O, so no fugacity target exists."""
    assert _o2_log10_fugacity(_config('from_O_budget'), {}, 2500.0) is None


def test_solve_passes_the_target_and_writes_the_buffered_columns():
    """The O2_g constraint carries 10**target; P_surf, vmr and the element split follow the output."""
    T, config = 2500.0, _config()
    target = _IW(T, 2.0)
    out = _h_output(T, target)
    row = _row(T, H=element_totals(out)['H'])
    _, k_spy = _run(config, row, FakeModel(out))
    constraint = k_spy.call_args.kwargs['activity_constraints']['O2_g']
    assert float(np.log10(constraint.activity)) == pytest.approx(target, abs=1e-12)
    assert set(k_spy.call_args.kwargs['mass_constraints']) == {'H'}
    assert row['P_surf'] == pytest.approx(44.0 + 10.0**target, rel=1e-12)
    assert row['H2O_vmr'] == pytest.approx(40.0 / row['P_surf'], rel=1e-12)
    assert row['H2O_kg_liquid'] == 5.0e19
    totals = element_totals(out)
    assert row['O_kg_total'] == pytest.approx(totals['O'], rel=1e-12)
    assert row['H_kg_atm'] + row['H_kg_liquid'] == pytest.approx(totals['H'], rel=1e-12)
    assert row['atm_kg_per_mol'] == 0.02
    assert row['O_res'] == 0.0


def test_from_o_budget_writes_the_offset_against_calliope_iw():
    """fO2_shift_IW_derived is log10 fO2 of the solve minus CALLIOPE's IW at T_magma."""
    T = 3000.0
    out = _h_output(T, _IW(T, -1.3))
    totals = element_totals(out)
    row = _row(T, H=totals['H'], O=totals['O'])
    _, k_spy = _run(_config('from_O_budget'), row, FakeModel(out))
    assert k_spy.call_args.kwargs['activity_constraints'] == {}
    assert set(k_spy.call_args.kwargs['mass_constraints']) == {'H', 'O'}
    assert row['fO2_shift_IW_derived'] == pytest.approx(-1.3, abs=1e-12)
    assert row['O_kg_total'] == totals['O']
    assert abs(row['O_res']) <= 1e-12 * totals['O']


def test_a_solve_that_did_not_converge_raises_and_writes_nothing():
    """checked_solution.success False raises with T and Phi named; the row keeps its values."""
    T = 2500.0
    out = _h_output(T, _IW(T, 2.0), success=False)
    row = _row(T, H=element_totals(out)['H'])
    row['P_surf'] = -1.0
    with pytest.raises(
        RuntimeError, match=r'did not converge at T_magma = 2500 K, Phi = 1.000'
    ):
        _run(_config(), row, FakeModel(out))
    assert row['P_surf'] == -1.0


def test_no_melt_builds_the_network_without_dissolved_species():
    """At Phi_global = 0 the network has no dissolved species (atmodeller refuses them without melt)."""
    T = 2500.0
    out = solved({'H2O': (40.0, 2.0e20), 'O2': (10.0 ** _IW(T, 2.0), 1.0e12)})
    for phi, n_melt in ((0.0, 0), (0.4, 1)):
        p_spy, _ = _run(_config(), _row(T, phi, H=element_totals(out)['H']), FakeModel(out))
        kwargs = p_spy.call_args.kwargs
        assert len(kwargs['silicate_melt_species']) == n_melt
        assert kwargs['mantle_melt_fraction'] == phi


@pytest.mark.parametrize('gas', noble_gases)
def test_a_noble_gas_below_the_mole_floor_stays_out_of_the_solve(gas):
    """A noble total below NOBLE_MOL_FLOOR is not constrained; its columns are 0 and its total stays."""
    T = 2500.0
    out = _h_output(T, _IW(T, 2.0))
    trace = 0.5 * NOBLE_MOL_FLOOR * molar_mass(gas)
    row = _row(T, H=element_totals(out)['H'], **{gas: trace})
    p_spy, k_spy = _run(_config(), row, FakeModel(out))
    assert gas not in k_spy.call_args.kwargs['mass_constraints']
    assert f'{gas}_g' not in [s.name for s in p_spy.call_args.args[0]]
    assert row[f'{gas}_kg_total'] == trace
    assert row[f'{gas}_kg_atm'] == row[f'{gas}_kg_liquid'] == row[f'{gas}_bar'] == 0.0
    assert row[f'{gas}_mol_total'] == pytest.approx(0.5 * NOBLE_MOL_FLOOR, rel=1e-12)


def test_a_noble_gas_above_the_floor_is_solved_and_keeps_its_escape_total():
    """Above the floor the noble gas is a mass constraint; its kg_total stays the escape-owned value."""
    T = 2500.0
    gas = {'H2O': (40.0, 2.0e20), 'O2': (10.0 ** _IW(T, 2.0), 1.0e12), 'Ar': (1e-3, 4.0e15)}
    out = solved(gas, melt={'H2O': 5.0e19, 'Ar': 1.0e15})
    totals = element_totals(out)
    row = _row(T, H=totals['H'], Ar=totals['Ar'])
    _, k_spy = _run(_config(), row, FakeModel(out))
    assert k_spy.call_args.kwargs['mass_constraints']['Ar'] == totals['Ar']
    assert (row['Ar_kg_atm'], row['Ar_kg_liquid']) == (4.0e15, 1.0e15)
    assert row['Ar_kg_total'] == totals['Ar']


def test_the_model_is_built_once_and_updated_for_the_next_state():
    """A second solve of the same network updates the cached model instead of building one."""
    T1, T2 = 2500.0, 2400.0
    out1, out2 = _h_output(T1, _IW(T1, 2.0)), _h_output(T2, _IW(T2, 2.0))
    model = FakeModel(out1, out2)
    H = element_totals(out1)['H']
    _run(_config(), _row(T1, H=H), model)
    _run(_config(), _row(T2, 0.8, H=H), model)
    assert len(model.parameters) == 1
    (_, state), (_, constraints) = model.updates
    assert state['temperature'] == T2 and state['mantle_melt_fraction'] == 0.8
    target = np.log10(constraints['activity_constraints']['O2_g'].activity)
    assert float(target) == pytest.approx(_IW(T2, 2.0), abs=1e-12)
    assert constraints['mass_constraints'] == {'H': H}


@pytest.mark.parametrize(
    ('change', 'match'),
    [
        ({'pressure': 50.0}, 'P_surf'),
        ({'budget': 2.0}, 'closure'),
        ({'fO2': 0.1}, 'O2 activity'),
        ({'nan': 'H2'}, 'not finite'),
    ],
    ids=['pressure-sum', 'closure', 'fo2-target', 'non-finite'],
)
def test_an_output_that_breaks_an_invariant_raises(change, match):
    """Each check on an accepted solve raises when the output breaks it."""
    T = 2500.0
    target = _IW(T, 2.0) + change.get('fO2', 0.0)
    gas = {'H2O': (40.0, 2.0e20), 'H2': (4.0, 1.0e19), 'O2': (10.0**target, 1.0e12)}
    if 'nan' in change:
        gas[change['nan']] = (float('nan'), 1.0e19)
    out = solved(gas, melt={'H2O': 5.0e19}, pressure=change.get('pressure'))
    row = _row(T, H=element_totals(out)['H'] * change.get('budget', 1.0))
    with pytest.raises(RuntimeError, match=match):
        _run(_config(), row, FakeModel(out))
