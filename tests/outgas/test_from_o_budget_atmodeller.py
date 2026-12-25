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
import math
from unittest.mock import patch

import numpy as np
import pytest
from calliope.oxygen_fugacity import OxygenFugacity

from proteus.interior_chem.redox import IW_BUFFER

pytest.importorskip('atmodeller')
pytest.importorskip('hypothesis')

from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.outgas.atmodeller import NOBLE_MOL_FLOOR  # noqa: E402
from proteus.utils.constants import element_list, gas_list, noble_gases  # noqa: E402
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


def test_o_below_mass_thresh_is_a_constraint_only_after_the_init_stage():
    """O between O_TRACE_MIN_KG and outgas.mass_thresh (5e7 kg, mass_thresh 1e8 kg) reaches
    the solve as a mass constraint after the init stage; in the init stage it is an error."""
    from proteus.outgas.common import OxygenTraceSpent

    config = make_config('from_O_budget')
    model = FakeModel()
    try:
        _, k_spy = run(config, _trace_row(5.0e7), model)
    except OxygenTraceSpent as exc:
        pytest.fail(f'the solve stopped above O_TRACE_MIN_KG: {exc}')
    assert model.solves == 1
    assert k_spy.call_args.kwargs['mass_constraints']['O'] == pytest.approx(5.0e7, rel=1e-12)
    with pytest.raises(ValueError, match='requires hf_row'):
        run(config, _trace_row(5.0e7), FakeModel(), initial=True)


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


def _trace_row(o_kg: float) -> dict:
    """Row with H, C, N, S budgets above mass_thresh and ``o_kg`` of O."""
    row = make_row(_T, H=1.5e20, C=1.5e19, N=8.0e18, S=8.0e20, O=o_kg)
    row.update(M_planet=row['M_int'], Time=0.0)
    row.update(
        {f'{s}_{f}': 0.0 for s in gas_list for f in ('kg_atm', 'kg_liquid', 'vmr', 'bar')}
    )
    return row


@pytest.mark.unit
def test_from_o_budget_error_names_the_threshold_in_use(tmp_path):
    """In the init stage the error names outgas.mass_thresh, its value and the O budget."""
    from proteus.outgas.atmodeller import calc_surface_pressures_atmodeller

    config = make_config('from_O_budget')
    hf_row = _trace_row(5.0e7)
    with pytest.raises(ValueError, match='from_O_budget') as err:
        calc_surface_pressures_atmodeller(
            {'output': str(tmp_path)}, config, hf_row, initial=True
        )
    for text in ('outgas.mass_thresh', '1.0e+08 kg', '5.000e+07 kg'):
        assert text in str(err.value)


@pytest.mark.unit
@settings(max_examples=60, deadline=None, derandomize=True)
@given(
    o_kg=st.one_of(
        st.floats(min_value=0.0, max_value=1e6),
        st.sampled_from([1e6, 0.0, -1.0, -math.inf, math.nan]),
    ),
    initial=st.booleans(),
)
def test_o_at_or_below_its_threshold_stops_only_after_the_init_stage(
    tmp_path_factory, o_kg, initial
):
    """With O at or below its threshold (1e6 kg after the init stage, mass_thresh 1e8 kg in
    it), the solve raises OxygenTraceSpent after the init stage, also on an O that the
    withheld masses take below 0, and ValueError in it; a non-finite O is a fault and
    raises ValueError in both."""
    from proteus.outgas.atmodeller import calc_surface_pressures_atmodeller
    from proteus.outgas.common import OxygenTraceSpent

    config = make_config('from_O_budget')
    hf_row = _trace_row(o_kg)
    spent = not initial and math.isfinite(o_kg)
    with pytest.raises(OxygenTraceSpent if spent else ValueError) as err:
        calc_surface_pressures_atmodeller(
            {'output': str(tmp_path_factory.mktemp('o_stop'))}, config, hf_row, initial=initial
        )
    if spent:
        assert (err.value.o_kg, err.value.o_min) == (o_kg, 1e6)


@pytest.mark.unit
def test_the_stop_names_mass_thresh_when_it_is_below_the_trace_minimum(tmp_path):
    """With mass_thresh 1e5 kg, below O_TRACE_MIN_KG, 5e4 kg of O stops the run at 1e5 kg."""
    from proteus.outgas.atmodeller import calc_surface_pressures_atmodeller
    from proteus.outgas.common import OxygenTraceSpent

    config = make_config('from_O_budget')
    config.outgas.mass_thresh = 1.0e5
    row = _trace_row(5.0e4) | {'H2O_bar': 1.0e-3}  # O took part in the last solve
    with pytest.raises(OxygenTraceSpent) as err:
        calc_surface_pressures_atmodeller({'output': str(tmp_path)}, config, row)
    assert (err.value.o_kg, err.value.o_min) == (5.0e4, 1.0e5)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('trapped', 'held'), [(4.5e6, 0.0), (0.0, 4.5e6), (0.0, 5.0e6 * (1 + 1e-15))]
)
def test_withheld_oxygen_does_not_hide_the_lower_end(tmp_path, trapped, held):
    """After the init stage the solve stops the run on the O it sees: of 5e6 kg, 4.5e6 kg
    trapped or held as condensate leaves 5e5 kg, below O_TRACE_MIN_KG, and held condensate
    6 ulp above the total leaves a round-off below 0. The row keeps its whole O total."""
    from proteus.outgas.common import OxygenTraceSpent
    from proteus.outgas.wrapper import run_outgassing

    config = make_config('from_O_budget')
    config.outgas.prevent_desaturation = True
    hf_row = _trace_row(5.0e6)
    hf_row['O_kg_trapped'], hf_row['O_kg_condensed'] = trapped, held
    with pytest.raises(OxygenTraceSpent) as err:
        run_outgassing({'output': str(tmp_path)}, config, hf_row, initial=False)
    assert err.value.o_kg == pytest.approx(5.0e6 - trapped - held, rel=1e-12, abs=1e-6)
    assert hf_row['O_kg_total'] == pytest.approx(5.0e6, rel=1e-12)
    assert (hf_row['O_kg_trapped'], hf_row['O_kg_condensed']) == pytest.approx((trapped, held))


@pytest.mark.unit
def test_withheld_oxygen_far_above_the_total_is_an_error(tmp_path):
    """Held condensate twice the O total is an accounting fault, not spent O: the
    outgassing step raises ValueError, and the row keeps its O total."""
    from proteus.outgas.wrapper import run_outgassing

    config = make_config('from_O_budget')
    config.outgas.prevent_desaturation = True
    hf_row = _trace_row(5.0e6)
    hf_row['O_kg_condensed'] = 1.0e7
    with pytest.raises(ValueError, match='withheld'):
        run_outgassing({'output': str(tmp_path)}, config, hf_row, initial=False)
    assert hf_row['O_kg_total'] == pytest.approx(5.0e6, rel=1e-12)


@pytest.mark.unit
def test_spent_oxygen_with_no_other_element_left_skips_the_solve(tmp_path):
    """After the init stage, O at or below its threshold with no other element budget above
    mass_thresh is left out like the rest: the step skips the solve and does not stop the
    run, as in the init stage (test_empty_constraints_from_o_budget_returns_an_empty_atmosphere)."""
    from proteus.outgas.atmodeller import calc_surface_pressures_atmodeller

    config = make_config('from_O_budget')
    hf_row = _trace_row(5.0e5)
    for e in ('H', 'C', 'N', 'S'):
        hf_row[f'{e}_kg_total'] = 0.0
    calc_surface_pressures_atmodeller({'output': str(tmp_path)}, config, hf_row, initial=False)
    assert hf_row['outgas_called'] == 0.0 and hf_row['P_surf'] == 0.0
    assert hf_row['O_kg_total'] == pytest.approx(5.0e5, rel=1e-15)


@pytest.mark.unit
def test_a_negative_oxygen_total_is_an_error_before_the_solve(tmp_path):
    """A negative whole O total is an accounting fault: the outgassing step raises
    ValueError before any mass is withheld, in and after the init stage."""
    from proteus.outgas.wrapper import run_outgassing

    config = make_config('from_O_budget')
    for initial in (False, True):
        hf_row = _trace_row(-1.0)
        hf_row.update(P_surf=0.0, atm_kg_per_mol=0.0)
        with (
            patch('proteus.outgas.wrapper._solve_chemistry') as solve,
            pytest.raises(ValueError, match='negative'),
        ):
            run_outgassing({'output': str(tmp_path)}, config, hf_row, initial=initial)
        assert not solve.called


@pytest.mark.unit
@pytest.mark.parametrize(
    ('o_kg', 'held', 'match'), [(-1.0, 0.0, 'negative'), (5.0e6, 1.0e7, 'withheld')]
)
def test_the_oxygen_guards_also_hold_for_calliope(tmp_path, o_kg, held, match):
    """Under from_O_budget the 2 accounting guards of the outgassing step (a negative O
    total, withheld O far above the total) raise before the CALLIOPE solve too."""
    from proteus.outgas.wrapper import run_outgassing

    config = make_config('from_O_budget')
    config.outgas.module = 'calliope'
    config.outgas.prevent_desaturation = True
    hf_row = _trace_row(o_kg)
    hf_row.update(O_kg_condensed=held, P_surf=0.0, atm_kg_per_mol=0.0)
    with (
        patch('proteus.outgas.wrapper._solve_chemistry') as solve,
        pytest.raises(ValueError, match=match),
    ):
        run_outgassing({'output': str(tmp_path)}, config, hf_row, initial=False)
    assert not solve.called
    assert hf_row['O_kg_total'] == o_kg


@pytest.mark.unit
def test_the_trace_log_reads_the_oxygen_the_solve_sees(tmp_path, caplog):
    """The per-step trace log compares the O of the solve with mass_thresh: 1.5e8 kg less
    1e8 kg trapped is 5e7 kg, at or below mass_thresh 1e8 kg, so the step is logged."""
    from proteus.outgas.wrapper import run_outgassing

    config = make_config('from_O_budget')
    hf_row = _trace_row(1.5e8)
    hf_row.update(O_kg_trapped=1.0e8, P_surf=0.0, atm_kg_per_mol=0.0)
    seen = []
    with (
        patch(
            'proteus.outgas.wrapper._solve_chemistry',
            side_effect=lambda d, c, row, **k: seen.append(row['O_kg_total']),
        ),
        caplog.at_level('INFO', logger='fwl.proteus.outgas.wrapper'),
    ):
        run_outgassing({'output': str(tmp_path)}, config, hf_row, initial=False)
    assert seen == pytest.approx([5.0e7], rel=1e-12)
    assert '5.000e+07' in caplog.text
    assert 'trace mass constraint' in caplog.text
    assert hf_row['O_kg_total'] == pytest.approx(1.5e8, rel=1e-12)


@pytest.mark.unit
def test_the_trace_log_takes_the_threshold_of_the_atmosphere_before_the_solve(tmp_path, caplog):
    """9e14 kg of O beside 1e18 kg of gas is below the threshold of the solve, 1e15 kg, also
    when the solve leaves 1e17 kg of gas."""
    from proteus.outgas.wrapper import run_outgassing

    config = make_config('from_O_budget')
    config.outgas.mass_thresh = 1.0e16
    config.params.stop.escape.p_stop = 1.0e-3
    hf_row = _trace_row(9.0e14)
    hf_row.update(M_atm=1.0e18, gravity=9.81, P_surf=0.0, atm_kg_per_mol=0.0)
    with (
        patch(
            'proteus.outgas.wrapper._solve_chemistry',
            side_effect=lambda d, c, row, **k: row.update(H2_kg_atm=1.0e17),
        ),
        caplog.at_level('INFO', logger='fwl.proteus.outgas.wrapper'),
    ):
        run_outgassing({'output': str(tmp_path)}, config, hf_row, initial=False)
    assert hf_row['M_atm'] == pytest.approx(1.0e17, rel=1e-12)
    assert '9.000e+14 kg, is at or below the mass threshold 1.0e+15 kg' in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize(
    ('before', 'change'), [(None, 'n/a'), (math.nan, 'n/a'), (-19.0, '-1.50')]
)
def test_the_trace_log_gives_the_offset_and_its_change(before, change, tmp_path, caplog):
    """The solve derives IW-20.50; the log gives that offset and its change from the row
    before, or n/a where the row has no finite offset."""
    from proteus.outgas.wrapper import run_outgassing

    config = make_config('from_O_budget')
    hf_row = _trace_row(5.0e7)
    hf_row.update(P_surf=0.0, atm_kg_per_mol=0.0)
    hf_row.pop('fO2_shift_IW_derived', None)
    if before is not None:
        hf_row['fO2_shift_IW_derived'] = before
    with (
        patch(
            'proteus.outgas.wrapper._solve_chemistry',
            side_effect=lambda d, c, row, **k: row.update(fO2_shift_IW_derived=-20.5),
        ),
        caplog.at_level('INFO', logger='fwl.proteus.outgas.wrapper'),
    ):
        run_outgassing({'output': str(tmp_path)}, config, hf_row, initial=False)
    assert 'derived fO2 IW-20.50' in caplog.text
    assert f'step change {change}' in caplog.text


@pytest.mark.unit
def test_a_skipped_solve_of_trace_oxygen_alone_logs_no_trace_step(tmp_path, caplog):
    """With H, C, N, S at 0 and 5e7 kg of O, the step skips the solve (no stop), writes an
    empty atmosphere and does not log a trace-oxygen step."""
    from proteus.outgas.wrapper import run_outgassing

    config = make_config('from_O_budget')
    hf_row = _trace_row(5.0e7)
    hf_row.update({f'{e}_kg_total': 0.0 for e in ('H', 'C', 'N', 'S')})
    hf_row.update(P_surf=0.0, atm_kg_per_mol=0.0)
    with caplog.at_level('INFO', logger='fwl.proteus.outgas.wrapper'):
        run_outgassing({'output': str(tmp_path)}, config, hf_row, initial=False)
    assert hf_row['outgas_called'] == 0.0 and hf_row['P_surf'] == 0.0
    assert 'trace mass constraint' not in caplog.text
    assert hf_row['O_kg_total'] == pytest.approx(5.0e7, rel=1e-15)


@pytest.mark.physics_invariant
@pytest.mark.unit
def test_trace_oxygen_alone_is_removed_by_desiccation(tmp_path):
    """With H, C, N, S at 0 and 5e7 kg of O, below mass_thresh 1e8 kg, the planet is
    desiccated once escape explains the loss: the trace O goes with the rest and is
    booked in M_desiccated."""
    from proteus.outgas.wrapper import check_desiccation, run_desiccated

    config = make_config('from_O_budget')
    config.outgas.vapourise = False
    hf_row = _trace_row(5.0e7)
    hf_row.update({f'{e}_kg_total': 0.0 for e in ('H', 'C', 'N', 'S')})
    left = sum(float(hf_row.get(f'{e}_kg_total', 0.0)) for e in element_list)
    hf_row.update(M_vol_initial=left + 1.0e9, esc_kg_cumulative=1.0e9, M_desiccated=0.0)
    assert check_desiccation(config, hf_row)
    run_desiccated({'output': str(tmp_path)}, config, hf_row, first_iter=False)
    assert hf_row['O_kg_total'] == 0.0
    assert hf_row['M_desiccated'] == pytest.approx(left, rel=1e-12)
    assert check_desiccation(config, hf_row)


def test_from_o_budget_with_o_below_the_threshold_raises():
    """With H, C, N, S budgets but O at or below mass_thresh, from_O_budget raises."""
    config, row, model, _ = _case('from_O_budget', _IW(_T, -0.5))
    row['O_kg_total'] = 1.0
    before = dict(row)
    with pytest.raises(ValueError, match='from_O_budget'):
        run(config, row, model, initial=True)
    assert model.parameters == []
    assert row == before  # raised before any column was reset


@pytest.mark.parametrize('M_core', [None, -1.0])
def test_o_below_the_threshold_raises_with_only_a_noble_gas_and_before_the_core_guard(M_core):
    """In the init stage, with O at or below mass_thresh and only a noble gas above its floor,
    from_O_budget raises its O budget error, also when M_core is invalid: it comes first."""
    config, row, model, _ = _case('from_O_budget', _IW(_T, -0.5))
    row.update({f'{e}_kg_total': 0.0 for e in ('H', 'C', 'N', 'S')})
    row.update(O_kg_total=1.0, He_kg_total=4.0 * NOBLE_MOL_FLOOR * eval_gas_mmw('He'))
    if M_core is not None:
        row['M_core'] = M_core
    before = dict(row)
    with pytest.raises(ValueError, match='from_O_budget'):
        run(config, row, model, initial=True)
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
