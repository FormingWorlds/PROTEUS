"""Tests for the fO2 sources of the atmodeller wrapper.

Module under test: ``proteus.outgas.atmodeller``, with the model replaced by
the :class:`FakeModel` of ``_atmodeller_fake``.

* ``from_O_budget``: H, C, N, S and O are mass constraints and no O2 activity
  is constrained; ``fO2_shift_IW_derived`` is log10 fO2 of the solve minus
  CALLIOPE's IW, ``O_res`` the solved O minus the target, and ``O_kg_total``
  stays the target.
* ``user_constant``: H, C, N and S are mass constraints and the O2 activity is
  CALLIOPE's IW plus the offset; ``O_kg_total`` is the O of the solve (gas,
  melt and condensates) and ``fO2_shift_IW_derived`` keeps its input value.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
from calliope.oxygen_fugacity import OxygenFugacity

from proteus.interior_chem.redox import IW_BUFFER

pytest.importorskip('atmodeller')

from proteus.outgas.atmodeller import NOBLE_MOL_FLOOR  # noqa: E402
from proteus.utils.constants import noble_gases  # noqa: E402
from proteus.utils.helper import eval_gas_mmw  # noqa: E402
from tests.outgas._atmodeller_fake import (  # noqa: E402
    FakeModel,
    element_totals,
    make_config,
    make_row,
    run,
    solved,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_IW = OxygenFugacity(IW_BUFFER)
_T = 1800.0


def _output(
    log10_fO2: float, S: bool = True, extra: dict | None = None, cd: dict | None = None
):
    """Fake solve of an H-C-N(-S) network at _T with O2 at ``log10_fO2``."""
    gas = {
        'H2O': (50.0, 3.0e20),
        'H2': (5.0, 3.0e18),
        'CO2': (5.0, 3.0e19),
        'CO': (1.0, 4.0e18),
        'CH4': (1e-4, 1.0e14),
        'N2': (1.0, 5.0e18),
        'H3N': (1e-3, 2.0e15),
        'O2': (10.0**log10_fO2, 4.0e12),
    }
    if S:
        gas |= {'S2': (0.5, 2.5e18), 'O2S': (0.2, 1.0e18), 'H2S': (0.1, 5.0e17)}
    return solved(gas | (extra or {}), melt={'H2O': 2.0e19}, cd=cd)


def _case(source: str, log10_fO2: float | None = None, **kw):
    """Config, row with the output's element totals as budgets, and model."""
    out = _output(_IW(_T, 4.0) if log10_fO2 is None else log10_fO2, **kw)
    totals = element_totals(out)
    row = make_row(_T, **{el: totals[el] for el in totals if el in ('H', 'C', 'N', 'S')})
    if source == 'from_O_budget':
        row['O_kg_total'] = totals['O']
    return make_config(source, shift=4.0), row, FakeModel(out), totals


def test_from_o_budget_constrains_five_element_masses_and_no_activity():
    """Under from_O_budget the mass constraints are H, C, N, S and O; no O2 activity is set."""
    config, row, model, totals = _case('from_O_budget', _IW(_T, -0.5))
    _, k_spy = run(config, row, model)
    kw = k_spy.call_args.kwargs
    assert set(kw['mass_constraints']) == {'H', 'C', 'N', 'S', 'O'}
    assert kw['mass_constraints']['O'] == totals['O']
    assert kw['activity_constraints'] == {}


def test_user_constant_constrains_four_masses_and_the_buffered_activity():
    """Under user_constant the mass constraints are H, C, N, S and O2 carries IW + offset."""
    config, row, model, _ = _case('user_constant')
    _, k_spy = run(config, row, model)
    kw = k_spy.call_args.kwargs
    assert set(kw['mass_constraints']) == {'H', 'C', 'N', 'S'}
    target = float(np.log10(kw['activity_constraints']['O2_g'].activity))
    assert target == pytest.approx(_IW(_T, 4.0), abs=1e-12)


def test_wrapper_reuses_model_until_species_network_changes():
    """Two solves of one network build one model; S below the threshold builds a second."""
    config, row, model, _ = _case('user_constant')
    run(config, row, model)
    run(config, dict(row), model)
    assert len(model.parameters) == 1
    shrunk = FakeModel(_output(_IW(_T, 4.0), S=False))
    run(
        config,
        row | {'S_kg_total': 0.0, 'H_kg_total': element_totals(shrunk.outputs[0])['H']},
        shrunk,
    )
    assert len(shrunk.parameters) == 1


@pytest.mark.physics_invariant
def test_from_o_budget_writes_the_solve_offset_and_keeps_the_o_target():
    """fO2_shift_IW_derived is the solve's offset from CALLIOPE's IW; O_kg_total stays the target."""
    config, row, model, totals = _case('from_O_budget', _IW(_T, -2.7))
    row['fO2_shift_IW_derived'] = 4.0
    run(config, row, model)
    assert row['fO2_shift_IW_derived'] == pytest.approx(-2.7, abs=1e-12)
    assert row['O_kg_total'] == totals['O']
    assert np.isfinite(row['O_res']) and abs(row['O_res']) <= 1e-12 * totals['O']


@pytest.mark.physics_invariant
def test_user_constant_keeps_the_input_offset_and_writes_the_solved_o():
    """fO2_shift_IW_derived keeps its pre-dispatch value; O_kg_total is the O of the solve."""
    config, row, model, totals = _case('user_constant')
    offset = row['fO2_shift_IW_derived'] = 4.0
    row['O_kg_total'] = 5.5e21
    run(config, row, model)
    assert row['fO2_shift_IW_derived'] == offset
    assert row['O_kg_total'] == pytest.approx(totals['O'], rel=1e-12)
    assert abs(row['O_kg_total'] - 5.5e21) > 1e21
    assert row['O_res'] == 0.0


@pytest.mark.physics_invariant
def test_species_kg_total_is_atm_plus_liquid_and_not_stale():
    """Each species kg_total is kg_atm + kg_liquid + kg_solid, overwriting a stale value."""
    config, row, model, _ = _case('from_O_budget', _IW(_T, -0.5))
    row.update({f'{sp}_kg_total': 1.0e30 for sp in ('H2O', 'CO2', 'N2', 'S2')})
    run(config, row, model)
    for sp in ('H2O', 'CO2', 'N2', 'S2'):
        parts = sum(row[f'{sp}_kg_{r}'] for r in ('atm', 'liquid', 'solid'))
        assert row[f'{sp}_kg_total'] == pytest.approx(parts, rel=1e-12)
    assert row['H2O_kg_total'] == pytest.approx(3.2e20, rel=0.0, abs=0.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('source', ['user_constant', 'from_O_budget'])
def test_condensed_oxygen_counts_in_the_o_total(source):
    """O in water condensate enters O_kg_condensed and the O balance of either source."""
    cd = {'H2O': (1.0, 4.5e19)}
    log10_fO2 = _IW(_T, 4.0) if source == 'user_constant' else _IW(_T, -0.5)
    config, row, model, totals = _case(source, log10_fO2, cd=cd)
    config.outgas.atmodeller.include_condensates = True
    run(config, row, model)
    o_cd = 4.5e19 * 15.999 / 18.015
    assert row['O_kg_condensed'] == pytest.approx(o_cd, rel=1e-3)
    parts = sum(row[f'O_kg_{r}'] for r in ('atm', 'liquid', 'condensed'))
    assert parts == pytest.approx(totals['O'], rel=1e-12)
    assert row['O_kg_total'] == pytest.approx(totals['O'], rel=1e-12)


def test_from_o_budget_with_o_below_the_threshold_raises():
    """With H, C, N, S budgets but O at or below mass_thresh, from_O_budget raises."""
    config, row, model, _ = _case('from_O_budget', _IW(_T, -0.5))
    row['O_kg_total'] = 1.0
    before = dict(row)
    with pytest.raises(ValueError, match='from_O_budget'):
        run(config, row, model)
    assert model.parameters == []
    assert row == before  # raised before any column was reset


@pytest.mark.parametrize('M_core', [None, -1.0])
def test_o_below_the_threshold_raises_with_only_a_noble_gas_and_before_the_core_guard(M_core):
    """With O at or below mass_thresh and only a noble gas above its floor, from_O_budget
    raises its O budget error, also when M_core is invalid: that error comes first."""
    config, row, model, _ = _case('from_O_budget', _IW(_T, -0.5))
    row.update({f'{e}_kg_total': 0.0 for e in ('H', 'C', 'N', 'S')})
    row.update(O_kg_total=1.0, He_kg_total=4.0 * NOBLE_MOL_FLOOR * eval_gas_mmw('He'))
    if M_core is not None:
        row['M_core'] = M_core
    before = dict(row)
    with pytest.raises(ValueError, match='from_O_budget'):
        run(config, row, model)
    assert row == before
    assert model.parameters == []


def test_temperature_below_the_floor_is_clamped(caplog):
    """T_magma below T_floor solves at T_floor and logs the clip."""
    config, row, model, _ = _case('user_constant')
    T_floor = config.outgas.T_floor = 2000.0
    model = FakeModel()
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.atmodeller'):
        p_spy, _ = run(config, row, model)
    assert p_spy.call_args.kwargs['temperature'] == T_floor
    assert model.solves == 1
    assert any('clipped' in r.message for r in caplog.records)


def test_a_solver_exception_propagates():
    """An exception of the solve reaches the caller unchanged."""
    config, row, model, _ = _case('user_constant')

    def fail():
        raise RuntimeError('contrived solver failure')

    model.solve_with_default = fail
    with pytest.raises(RuntimeError, match='contrived solver failure'):
        run(config, row, model)
    assert len(model.parameters) == 1  # the model was built before the solve failed


@pytest.mark.physics_invariant
def test_noble_gas_is_a_mass_constraint_and_keeps_its_escape_total():
    """A He inventory above the floor is its own constraint; its reservoirs come from the solve."""
    config, row, _, _ = _case('from_O_budget', _IW(_T, -0.5))
    out = _output(_IW(_T, -0.5), extra={'He': (0.02, 2.0e16)})
    out.data['silicate_melt'] = solved({}, melt={'H2O': 2.0e19, 'He': 1.0e16}).data[
        'silicate_melt'
    ]
    totals = element_totals(out)
    row.update(O_kg_total=totals['O'], He_kg_total=totals['He'])
    _, k_spy = run(config, row, FakeModel(out))
    assert k_spy.call_args.kwargs['mass_constraints']['He'] == pytest.approx(3.0e16, rel=1e-12)
    assert (row['He_kg_atm'], row['He_kg_liquid']) == (2.0e16, 1.0e16)
    assert row['He_kg_total'] == totals['He']


def test_without_noble_budget_no_noble_gas_joins_and_stale_columns_clear():
    """No noble inventory: no noble constraint, and stale noble columns read 0."""
    config, row, model, _ = _case('from_O_budget', _IW(_T, -0.5))
    row.update(He_kg_atm=5.0e15, He_bar=5.0, He_vmr=0.09)
    _, k_spy = run(config, row, model)
    assert not set(noble_gases) & set(k_spy.call_args.kwargs['mass_constraints'])
    assert (row['He_kg_total'], row['He_kg_atm'], row['He_bar'], row['He_vmr']) == (0.0,) * 4
    assert row['atm_kg_per_mol'] > 0.0
