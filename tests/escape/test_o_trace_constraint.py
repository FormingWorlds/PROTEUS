"""Tests for oxygen as a trace mass constraint under ``from_O_budget`` with atmodeller.

The data are the last row of a 1 Earth-mass run (``tests/data/escape/o_trace_case32``)
whose next escape step takes ``O_kg_total`` from 1.0165e16 kg to below
``outgas.mass_thresh`` (1e16 kg). With atmodeller and ``from_O_budget`` the volatile
O sets fO2, so the run goes on with O as a trace constraint: the escape floor
leaves O at its escape share, and escape is credited with every kilogram that left.

Related documentation:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
- docs/Explanations/test_framework.md: Test tiers, physics invariants, and quality rules
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest import mock

import attrs
import numpy as np
import pytest

from tests.helpers._o_trace_cases import (
    CASE32_DT_YR,
    CASE32_ESC_STEP_KG,
    dummy_escape_case,
    o_trace_case,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]


@pytest.fixture(scope='module')
def case32():
    return o_trace_case()


@pytest.mark.physics_invariant
def test_escape_leaves_trace_oxygen_at_its_escape_share(case32):
    """The step takes O below mass_thresh; only the escape share of O leaves."""

    config, row = case32
    tgt = _step(config, row)
    old = row['O_kg_total']
    assert old == pytest.approx(1.0164544832123596e16, rel=1e-12)
    assert tgt['O'] < config.outgas.mass_thresh
    assert tgt['O'] == pytest.approx(9.201782685508326e15, rel=1e-6)
    assert old - tgt['O'] == pytest.approx(9.62762146615270e14, rel=1e-6)


@pytest.mark.physics_invariant
def test_escape_is_credited_with_all_oxygen_that_left(case32, caplog):
    """run_escape on the same row: the credit equals the drop of every element, and the
    step that takes O below mass_thresh is logged as a warning."""
    from proteus.escape.wrapper import run_escape
    from proteus.utils.constants import element_list

    config, hf = dummy_escape_case(case32)
    before = {e: hf[f'{e}_kg_total'] for e in element_list}
    cum0 = hf['esc_kg_cumulative']

    with caplog.at_level('WARNING', logger='fwl.proteus.escape.wrapper'):
        run_escape(config, hf, dt=CASE32_DT_YR)

    assert 'Escape takes O_kg_total from 1.016e+16 to 9.202e+15 kg' in caplog.text
    drop = sum(before[e] - hf[f'{e}_kg_total'] for e in element_list)
    assert hf['esc_step_kg'] == pytest.approx(CASE32_ESC_STEP_KG, rel=1e-3)
    assert hf['O_kg_total'] == pytest.approx(9.2018e15, rel=1e-3)
    assert hf['esc_kg_cumulative'] - cum0 == pytest.approx(drop, rel=1e-9)


@pytest.mark.physics_invariant
def test_the_oxygen_warning_takes_the_threshold_of_a_thin_atmosphere(case32, caplog):
    """The step with every mass and the rate at 1/10: beside 1e18 kg of gas and a stop at
    0.001 bar the threshold is 1e15 kg, so O that falls from 1.016e15 to 9.202e14 kg warns."""
    from proteus.escape.wrapper import run_escape

    config, hf = dummy_escape_case(case32)
    config.params.stop.escape.enabled = True
    config.params.stop.escape.p_stop = 1.0e-3
    config.escape.dummy.rate *= 0.1
    hf.update({k: 0.1 * v for k, v in hf.items() if '_kg_' in k and k != 'atm_kg_per_mol'})
    hf['M_atm'] = 1.0e18
    with caplog.at_level('WARNING', logger='fwl.proteus.escape.wrapper'):
        run_escape(config, hf, dt=CASE32_DT_YR)
    assert hf['O_kg_total'] == pytest.approx(9.2018e14, rel=1e-3)
    assert (
        'O_kg_total from 1.016e+15 to 9.202e+14 kg, below the mass threshold 1.000e+15 kg'
        in caplog.text
    )


# Totals of the same step when the escape floor applies to O, which it then empties.
MAIN_TOTALS = {
    'H': 1.6632087943171635e19,
    'O': 0.0,
    'C': 3.7161112451953734e20,
    'N': 4.017683228161328e20,
    'S': 4.017683333926169e20,
}


def _step(config, row, *, parts=None):
    from proteus.escape.wrapper import calc_new_elements

    return calc_new_elements(
        copy.deepcopy(row),
        CASE32_DT_YR,
        config.escape.effective_reservoir,
        min_thresh=config.outgas.mass_thresh,
        esc_mass=CASE32_ESC_STEP_KG,
        config=config,
        parts=parts,
    )


@pytest.mark.parametrize(
    ('module', 'source'),
    [
        ('atmodeller', 'user_constant'),
        ('atmodeller', 'from_mantle_redox'),
        ('calliope', 'user_constant'),
        ('calliope', 'from_mantle_redox'),
        ('calliope', 'from_O_budget'),
    ],
)
def test_other_modes_keep_the_step_of_main(case32, module, source):
    """Outside the trace rule the step gives the totals of main, O emptied by the floor."""
    config, row = case32
    config = copy.deepcopy(config)
    config.outgas.module, config.planet.fO2_source = module, source
    parts = {}
    got = _step(config, row, parts=parts)
    assert {e: got[e] for e in MAIN_TOTALS} == pytest.approx(MAIN_TOTALS, rel=1e-12)
    assert sum(parts['O']) == pytest.approx(row['O_kg_total'], rel=1e-12)  # all O left


@pytest.mark.parametrize(
    ('module', 'source', 'o_deleted'),
    [
        ('atmodeller', 'from_O_budget', 0.0),
        ('calliope', 'from_O_budget', 9.201782685508326e15),
        ('atmodeller', 'user_constant', 0.0),
        ('calliope', 'from_mantle_redox', 0.0),
        ('dummy', 'user_constant', 0.0),
    ],
)
def test_the_floor_ledger_books_what_the_floor_deleted(case32, module, source, o_deleted):
    """<E>_kg_floor_deleted holds the floor-deleted mass, 0 for an O total the outgassing
    derives, and the drop of each total is its escape share plus that mass."""
    from proteus.escape.wrapper import run_escape
    from proteus.utils.constants import vol_element_list

    config, hf = dummy_escape_case(case32)
    row = case32[1]
    config.outgas.module, config.planet.fO2_source = module, source
    hf['O_kg_floor_deleted'] = hf['esc_kg_floor_deleted'] = 2.0e3  # booked on an earlier step
    o_before = hf['O_kg_total']

    run_escape(config, hf, dt=CASE32_DT_YR)

    # run_escape sizes its own capped step, 1e-6 relative off the logged one.
    assert hf['O_kg_floor_deleted'] == pytest.approx(2.0e3 + o_deleted, rel=1e-5)
    assert (hf['O_kg_floor_deleted'] > 2.0e3) == (o_deleted > 0.0)
    for e in vol_element_list:
        if e != 'O':
            assert hf.get(f'{e}_kg_floor_deleted', 0.0) == 0.0
    parts = {}
    tgt = _step(config, row, parts=parts)
    share, deleted = parts['O']
    assert share + deleted == pytest.approx(o_before - tgt['O'], rel=1e-12)
    assert share == pytest.approx(9.62762146615270e14, rel=1e-6)


@pytest.mark.parametrize('elem', ['H', 'C', 'N', 'S'])
def test_the_floor_ledger_counts_each_floor_step(elem):
    """A molten step that tips one element under the floor books its rest in its own column
    only, beside 3 other elements of different masses above the floor; a second step adds on."""
    from proteus.escape.wrapper import run_escape
    from proteus.utils.constants import element_list

    others = dict(zip([e for e in 'HCNS' if e != elem], (3.0e17, 5.0e17, 7.0e17)))
    hf = {f'{e}_kg_atm': 0.0 for e in element_list}
    hf.update({f'{e}_kg_total': 0.0 for e in element_list})
    for e, kg in {elem: 1.001e16, **others}.items():
        hf[f'{e}_kg_total'] = hf[f'{e}_kg_atm'] = kg
    hf.update(esc_kg_cumulative=0.0, M_vol_initial=1.001e16 + 1.5e18)
    config = SimpleNamespace(
        escape=SimpleNamespace(
            module='dummy',
            effective_reservoir='outgas',
            dummy=SimpleNamespace(rate=8.0e4),
            step_rate='end',
            step_max_frac=0.25,
            step_dt_floor_frac=1.0e-3,
        ),
        outgas=SimpleNamespace(module='calliope', mass_thresh=1e16, prevent_desaturation=False),
        planet=SimpleNamespace(fO2_source='from_O_budget'),
    )
    before = sum(hf[f'{e}_kg_total'] for e in 'HCNS')
    run_escape(config, hf, dt=1.0e3)
    first = hf[f'{elem}_kg_floor_deleted']
    assert hf[f'{elem}_kg_total'] == 0.0 and first > 0.0
    assert all(hf.get(f'{e}_kg_floor_deleted', 0.0) == 0.0 for e in others)
    drop = before - sum(hf[f'{e}_kg_total'] for e in 'HCNS')
    assert first + hf['esc_kg_cumulative'] == pytest.approx(drop, rel=1e-12)
    hf.update({f'{elem}_kg_total': 1.0005e16, f'{elem}_kg_atm': 1.0005e16})
    for e in others:
        hf[f'{e}_kg_atm'] = hf[f'{e}_kg_total']
    cum = hf['esc_kg_cumulative']
    totals = {e: hf[f'{e}_kg_total'] for e in 'HCNS'}
    run_escape(config, hf, dt=1.0e3)
    assert hf[f'{elem}_kg_total'] == 0.0
    step_drop = sum(totals.values()) - sum(hf[f'{e}_kg_total'] for e in 'HCNS')
    added = hf[f'{elem}_kg_floor_deleted'] - first
    assert added + hf['esc_kg_cumulative'] - cum == pytest.approx(step_drop, rel=1e-12)
    assert 0.0 < added < 1.0005e16


@pytest.mark.parametrize('elem', ['H', 'C', 'N', 'S'])
def test_oxygen_is_a_trace_constraint_only_beside_an_element_above_the_threshold(elem):
    """A total equal to the threshold is absent from the solve, as in the atmodeller mask."""
    from proteus.outgas.common import o_trace_others

    assert o_trace_others({elem: 1.0e15 * (1.0 + 1.0e-12)}, 1.0e15) is True
    assert o_trace_others({elem: 1.0e15, 'O': 9.0e15}, 1.0e15) is False


def test_a_share_far_below_the_total_passes_the_split_check():
    """A share 1e-14 of the total is lost to round-off in the subtraction; the check
    scale (1e-12 of the total, at least 1 kg) accepts it, and a missing share fails."""
    from proteus.escape.wrapper import book_floor_deleted

    total, share = 1.0e20, 1.0e6
    hf = {'H_kg_total': total - share}
    book_floor_deleted(None, hf, {'H': total}, {'H': (share, 0.0)})
    with pytest.raises(RuntimeError, match='floor-deleted'):
        book_floor_deleted(None, hf, {'H': total}, {'H': (share + 2e8, 0.0)})
    hf = {'H_kg_total': 10.0}
    with pytest.raises(RuntimeError, match='escape share'):
        book_floor_deleted(None, hf, {'H': 20.0}, {'H': (8.0, 0.0)})


def test_the_frozen_debit_is_checked_against_the_loss_the_gases_gave(case32):
    """On a frozen atmosphere the check uses the loss plan_frozen_debit applied, which
    can be smaller than the share asked for; nothing is booked as floor-deleted."""
    from proteus.escape.wrapper import book_floor_deleted
    from proteus.outgas.fractionated_debit import plan_frozen_debit
    from proteus.utils.constants import element_list

    config, row = case32
    hf = copy.deepcopy(row)
    hf['O2_kg_atm'] = hf['H2O_kg_atm'] = hf['CO2_kg_atm'] = hf['CO_kg_atm'] = 0.0
    hf['SO2_kg_atm'] = 0.0
    before = {e: hf[f'{e}_kg_total'] for e in element_list}
    target = dict(before, O=before['O'] - 1e15, H=before['H'] - 1e17)
    out = plan_frozen_debit(hf, target)
    applied = hf['_esc_frozen_atm_kg']['applied_kg']
    assert applied['O'] < 1e15  # the gases hold too little O to give it all
    for e, mass in out.items():
        hf[f'{e}_kg_total'] = mass
    asked = {e: (before[e] - target[e], 0.0) for e in target}
    book_floor_deleted(config, hf, before, {e: (kg, 0.0) for e, kg in applied.items()})
    with pytest.raises(RuntimeError, match='O total'):
        book_floor_deleted(config, hf, before, asked)
    assert all(hf.get(f'{e}_kg_floor_deleted', 0.0) == 0.0 for e in 'HOCNS')


@pytest.mark.physics_invariant
@pytest.mark.parametrize('case', ['o_trace_case32', 'o_trace_case106'])
def test_the_logged_oxygen_share_follows_from_the_row_rates(case, caplog):
    """The O escape share in the step log equals esc_step_kg * esc_rate_O / esc_rate_total
    of the row, and the O drop, on the 1 and 10 Earth-mass rows (reservoir "outgas", no
    element capped): the per-step O closure of such a run can be checked from its log."""
    from proteus.escape.wrapper import run_escape

    config, hf = dummy_escape_case(o_trace_case(case))
    o_before = hf['O_kg_total']
    with caplog.at_level('DEBUG', logger='fwl.proteus.escape.wrapper'):
        run_escape(config, hf, dt=CASE32_DT_YR)
    shares = [r.args for r in caplog.records if r.msg.startswith('Escape share of %s')]
    logged = {e: s for e, s, _ in shares}
    assert 'O' in logged, 'the step log holds no O escape share'
    o_share = logged['O']
    assert hf['esc_rate_O'] > 0.0 and o_share > 0.0
    assert o_share == pytest.approx(
        hf['esc_step_kg'] * hf['esc_rate_O'] / hf['esc_rate_total'], rel=1e-9
    )
    assert o_share == pytest.approx(o_before - hf['O_kg_total'], rel=1e-9)


def test_the_step_log_gives_the_floor_deleted_mass(case32, caplog):
    """For an element the floor empties, the debug log gives its escape share and the mass
    the floor deleted, each as booked."""
    from proteus.escape.wrapper import book_floor_deleted

    config, row = case32
    hf = copy.deepcopy(row)
    before = {'H': hf['H_kg_total']}
    hf['H_kg_total'] = before['H'] - 3.0e15 - 2.0e15
    with caplog.at_level('DEBUG', logger='fwl.proteus.escape.wrapper'):
        book_floor_deleted(config, hf, before, {'H': (3.0e15, 2.0e15)})
    logged = [r.args for r in caplog.records if r.msg.startswith('Escape share of %s')]
    assert logged == [('H', 3.0e15, 2.0e15)]
    assert hf['H_kg_floor_deleted'] == pytest.approx(2.0e15, rel=1e-12)


def _pxuv_case(case32):
    """Config with the pxuv reservoir and the case row without solid, trapped or condensed mass."""
    import attrs

    base, row = case32
    zeph = attrs.evolve(base.escape.zephyrus, scheme='dispatcher')
    config = attrs.evolve(
        base, escape=attrs.evolve(base.escape, zephyrus=zeph, reservoir='pxuv')
    )
    hf = {k: (0.0 if v is None else v) for k, v in row.items()}
    for k in [k for k in hf if k.endswith(('_kg_solid', '_kg_trapped', '_kg_condensed'))]:
        hf[k] = 0.0
    return config, hf


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('o_trapped', 'o0'), [(0.0, 5.0e15), (1.0e15, 5.0e15), (0.0, 1.05e16), (1.0e15, 1.05e16)]
)
def test_trace_oxygen_goes_with_the_last_other_volatile(
    tmp_path, case32, o_trapped, o0, monkeypatch, caplog
):
    """A pxuv step floors H, C, N and S together; O then goes to its unreachable mass
    (the trapped O), also from above mass_thresh, and the crossing line gives the floor on,
    the deleted O and no O for a solve. The next outgassing step skips the solve without a
    stop, and every element total equals the sum of its reservoirs."""
    import proteus.escape.wrapper as wrapper
    from proteus.interior_energetics.wrapper import update_planet_mass
    from proteus.outgas.common import OxygenTraceSpent
    from proteus.outgas.wrapper import run_outgassing
    from proteus.utils.constants import element_list
    from proteus.utils.coupler import assert_mass_conservation

    config, hf = _pxuv_case(case32)
    totals = dict(H=1.2e16, C=1.2e16, N=1.2e16, S=1.2e16, O=o0)
    for e in element_list:
        hf[f'{e}_kg_total'] = totals.get(e, 0.0)
        hf[f'{e}_kg_atm'] = 0.9 * totals.get(e, 0.0)
    hf.update(O_kg_trapped=o_trapped, O_kg_floor_deleted=0.0)

    def rates(*args, **kwargs):
        hf.update({f'esc_rate_{e}': (1.0e5 if e in 'HCNS' else 0.0) for e in element_list})
        hf['esc_rate_O'] = 1.0e5 if o0 > 1e16 else 0.0  # takes O across mass_thresh
        hf['esc_rate_total'] = 4.0e5 + hf['esc_rate_O']

    monkeypatch.setattr(wrapper, 'run_escape_module', rates)
    with caplog.at_level('INFO', logger='fwl.proteus.escape.wrapper'):
        wrapper.run_escape(config, hf, dt=3.0e3)
    assert {e: hf[f'{e}_kg_total'] for e in 'HCNSO'} == dict(H=0, C=0, N=0, S=0, O=o_trapped)
    if o0 > 1e16:
        _, _, _, floor, deleted, seen, rel, _ = _crossing(caplog)
        assert (floor, deleted, seen, rel) == (
            'on',
            hf['O_kg_floor_deleted'],
            0.0,
            'at or below',
        )
    else:
        assert not [r for r in caplog.records if r.msg.startswith('Escape takes O_kg_total')]
    if o0 > 1e16:
        assert 0.0 < hf['O_kg_floor_deleted'] < 1e16  # O below mass_thresh after its share
    else:
        assert hf['O_kg_floor_deleted'] == pytest.approx(o0 - o_trapped, rel=1e-12)
    try:
        run_outgassing({'output': str(tmp_path)}, config, hf, initial=False)
    except OxygenTraceSpent:
        pytest.fail('the solve stopped on trace oxygen with no other volatile left')
    assert hf['outgas_called'] == 0.0 and hf['P_surf'] == 0.0
    assert hf['O_kg_solid'] == o_trapped == hf['O_kg_total']
    update_planet_mass(hf)
    assert_mass_conservation(hf, check_element_closure=True, closure_rtol=1e-6)


def _pxuv_step(case32, monkeypatch, caplog, rates, outgas=None, frozen=False, **row):
    """Run one pxuv escape step over 3e3 yr on the case row with every element total 0 except
    ``row``; ``rates`` are escape rates by element [kg/s], ``outgas`` overrides config.outgas
    and ``frozen`` passes atmosphere_only. Returns the config and the row."""
    import attrs

    import proteus.escape.wrapper as wrapper
    from proteus.utils.constants import element_list

    config, hf = _pxuv_case(case32)
    config = attrs.evolve(config, outgas=attrs.evolve(config.outgas, **(outgas or {})))
    hf.update({f'{e}_kg_{k}': 0.0 for e in element_list for k in ('total', 'atm')})
    hf.update(O_kg_floor_deleted=0.0, **row)
    esc = {f'esc_rate_{e}': rates.get(e, 0.0) for e in element_list}
    esc['esc_rate_total'] = sum(rates.values())
    monkeypatch.setattr(wrapper, 'run_escape_module', lambda *a, **k: hf.update(esc))
    with caplog.at_level('INFO', logger='fwl.proteus.escape.wrapper'):
        wrapper.run_escape(config, hf, dt=3.0e3, atmosphere_only=frozen)
    return config, hf


def _crossing(caplog) -> tuple:
    """Arguments of the one oxygen crossing line of an escape step, which must name no
    outcome of a later solve: O before and after, mass_thresh, floor on or off, O the floor
    deleted, O a solve would see, its relation to the stop value, the stop value."""
    lines = [r for r in caplog.records if r.msg.startswith('Escape takes O_kg_total')]
    assert len(lines) == 1 and lines[0].levelname == 'WARNING'
    text = lines[0].getMessage()
    for claim in ('next solve', 'status 19', 'no outgassing solve', 'keep', 'stops'):
        assert claim not in text
    return lines[0].args


@pytest.mark.physics_invariant
@pytest.mark.parametrize('o_trapped', [0.0, 1.0e15], ids=['no_trapped_O', 'trapped_O'])
def test_escape_that_takes_all_reachable_oxygen_logs_no_oxygen_for_a_solve(
    case32, monkeypatch, caplog, o_trapped
):
    """A pxuv step takes all reachable O of 1.05e16 kg, all in the atmosphere except the
    trapped O, while 5e17 kg of H stays: O goes to its unreachable mass by its escape share,
    with the floor on and no O deleted by it, and a solve would see no O."""
    config, hf = _pxuv_step(
        case32, monkeypatch, caplog, {'H': 1.0e3, 'O': 1.0e9},
        H_kg_total=5.0e17, H_kg_atm=4.5e17, O_kg_total=1.05e16,
        O_kg_atm=1.05e16 - o_trapped, O_kg_trapped=o_trapped,
    )  # fmt: skip
    assert (hf['O_kg_total'], hf['O_kg_floor_deleted']) == (o_trapped, 0.0)
    assert hf['H_kg_total'] > 1e17
    assert _crossing(caplog) == (
        1.05e16,
        o_trapped,
        1.0e16,
        'on',
        0.0,
        0.0,
        'at or below',
        1.0e6,
    )


@pytest.mark.physics_invariant
def test_oxygen_at_or_below_the_stop_value_is_logged_against_it(case32, monkeypatch, caplog):
    """With mass_thresh 1e5 kg a pxuv step takes the 2.5e5 kg of atmospheric O and leaves the
    5e4 kg in the melt, above its unreachable mass of 0: the line gives 5e4 kg for a solve,
    at or below the stop value min(mass_thresh, 1e6 kg) = 1e5 kg."""
    _, hf = _pxuv_step(
        case32, monkeypatch, caplog, {'H': 1.0e3, 'O': 1.0e9}, {'mass_thresh': 1.0e5},
        H_kg_total=5.0e17, H_kg_atm=4.5e17, O_kg_total=3.0e5, O_kg_atm=2.5e5,
    )  # fmt: skip
    assert hf['O_kg_total'] == pytest.approx(5.0e4, rel=1e-12)
    assert _crossing(caplog)[5:] == (hf['O_kg_total'], 'at or below', 1.0e5)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('held', ['trapped', 'condensed'])
def test_the_oxygen_log_reads_the_mass_a_solve_sees(case32, monkeypatch, caplog, held):
    """Escape takes all reachable O while 5e17 kg of H stays and 5e6 kg of O is trapped or
    held as condensate under prevent_desaturation: O_kg_total stays 5e6 kg, above the stop
    value, but a solve would see 0 kg, at or below it."""
    _, hf = _pxuv_step(
        case32, monkeypatch, caplog, {'H': 1.0e3, 'O': 1.0e9},
        {'prevent_desaturation': held == 'condensed'},
        H_kg_total=5.0e17, H_kg_atm=4.5e17, **{f'O_kg_{held}': 5.0e6},
        O_kg_total=1.05e16, O_kg_atm=1.05e16 - 5.0e6,
    )  # fmt: skip
    assert hf['O_kg_total'] == 5.0e6
    assert _crossing(caplog)[5:] == (0.0, 'at or below', 1.0e6)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('left', [1.0e6, 1.0e6 + 4.0], ids=['at_stop_value', 'above_it'])
def test_the_oxygen_log_splits_at_the_stop_value(case32, monkeypatch, caplog, left):
    """A pxuv step takes all atmospheric O of 2**54 kg and leaves ``left`` kg in the melt
    while 5e17 kg of H stays: O at the stop value of 1e6 kg is at or below it, 4 kg above it
    (the next float) is above it."""
    _, hf = _pxuv_step(
        case32, monkeypatch, caplog, {'H': 1.0e3, 'O': 1.0e9},
        H_kg_total=5.0e17, H_kg_atm=4.5e17, O_kg_total=2.0**54, O_kg_atm=2.0**54 - left,
    )  # fmt: skip
    assert hf['O_kg_total'] == left
    assert _crossing(caplog)[5:] == (left, 'at or below' if left == 1.0e6 else 'above', 1.0e6)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('thresh', 'o0'), [(1.0e16, 1.05e16), (1.0e5, 1.5e5)], ids=['above_stop', 'at_stop']
)
def test_a_frozen_step_logs_the_oxygen_crossing_with_the_floor_off(
    case32, monkeypatch, caplog, thresh, o0
):
    """On a step with atmosphere_only (crystallised mantle, closed lid seal) escape takes O
    below mass_thresh while 5e17 kg of H stays: the line gives the floor off and no deleted
    O, and names no later solve."""
    _, hf = _pxuv_step(
        case32, monkeypatch, caplog, {'H': 1.0e3, 'O': 1.0e9}, {'mass_thresh': thresh},
        frozen=True, H_kg_total=5.0e17, H_kg_atm=4.5e17, O_kg_total=o0, O_kg_atm=o0,
    )  # fmt: skip
    assert hf['O_kg_total'] <= thresh
    assert _crossing(caplog)[:6] == (o0, hf['O_kg_total'], thresh, 'off', 0.0, hf['O_kg_total'])


@pytest.mark.physics_invariant
def test_a_sealed_step_that_opens_solves_after_the_oxygen_crossing(
    tmp_path, case32, monkeypatch, caplog
):
    """Escape with atmosphere_only, as on a step that starts with the lid seal closed, takes
    O to 5e4 kg, below mass_thresh 1e5 kg, and its line claims no outcome. A seal step on the
    case row with that O and the seal opening then runs the solve once, which stops on trace
    oxygen."""
    import proteus.outgas.atmodeller as atm
    from proteus.outgas.common import OxygenTraceSpent
    from proteus.outgas.lid_seal import run_lid_seal_step

    _, hf = _pxuv_step(
        case32, monkeypatch, caplog, {'H': 1.0e3, 'O': 1.0e9}, {'mass_thresh': 1.0e5},
        frozen=True, H_kg_total=5.0e17, H_kg_atm=4.5e17, O_kg_total=3.0e5, O_kg_atm=2.5e5,
    )  # fmt: skip
    assert _crossing(caplog)[3] == 'off'
    config, row = o_trace_case()
    config = attrs.evolve(config, outgas=attrs.evolve(config.outgas, mass_thresh=1.0e5))
    row = {**row, 'O_kg_total': hf['O_kg_total']}
    solve = mock.Mock(wraps=atm.calc_surface_pressures_atmodeller)
    monkeypatch.setattr(atm, 'calc_surface_pressures_atmodeller', solve)
    monkeypatch.setattr('proteus.outgas.lid_seal.closure_state', lambda *a, **k: (0.0, 1.0, 1))
    with pytest.raises(OxygenTraceSpent):
        run_lid_seal_step(
            {'output': str(tmp_path)}, config, row, SimpleNamespace(impact_reset=False), True,
            hf_all=None, first_iter=False, init_stage=False, dt=CASE32_DT_YR,
        )  # fmt: skip
    assert solve.call_count == 1


@pytest.mark.physics_invariant
@pytest.mark.parametrize('returned', [1.0, 0.0], ids=['floor_off', 'floor_on'])
def test_oxygen_crossing_without_other_volatiles_logs_the_floor_state(
    case32, monkeypatch, caplog, returned
):
    """Escape takes O below mass_thresh with no H, C, N or S left. With the floor off
    (trapping returned mass) O drops by its escape share; with the floor on it goes to its
    unreachable mass of 0 and the line gives the O the floor deleted."""
    from proteus.utils.constants import secs_per_year

    _, hf = _pxuv_step(
        case32, monkeypatch, caplog, {'O': 1.0e4},
        O_kg_total=1.05e16, O_kg_atm=1.05e16, trap_kg_returned=returned,
    )  # fmt: skip
    after_share = 1.05e16 - 1.0e4 * 3.0e3 * secs_per_year
    left = after_share if returned else 0.0
    assert hf['O_kg_total'] == pytest.approx(left, rel=1e-9, abs=0.0)
    args = _crossing(caplog)
    assert args[3] == ('off' if returned else 'on')
    assert args[4] == pytest.approx(0.0 if returned else after_share, rel=1e-9, abs=0.0)
    assert args[5] == pytest.approx(left, rel=1e-9, abs=0.0)


@pytest.mark.physics_invariant
def test_a_start_below_every_threshold_desiccates_with_its_trace_oxygen(tmp_path, case32):
    """With every budget below mass_thresh the init solve writes an empty atmosphere, so the
    first escape step finds its outgas reservoir below mass_thresh and debits nothing; the
    desiccation check then passes and the desiccated path removes the 5e15 kg of O too."""
    from proteus.escape.wrapper import run_escape
    from proteus.outgas.wrapper import check_desiccation, run_desiccated, run_outgassing
    from proteus.utils.constants import element_list

    config, hf = dummy_escape_case(case32)
    assert config.escape.effective_reservoir == 'outgas'
    for k in [k for k in hf if k.endswith(('_kg_solid', '_kg_trapped', '_kg_condensed'))]:
        hf[k] = 0.0
    totals = dict(H=5.0e15, C=5.0e15, N=5.0e15, S=5.0e15, O=5.0e15)
    hf.update({f'{e}_kg_total': totals.get(e, 0.0) for e in element_list})
    hf.update(M_vol_initial=0.0, esc_kg_cumulative=0.0, M_desiccated=0.0)
    run_outgassing({'output': str(tmp_path)}, config, hf, initial=True)
    assert hf['outgas_called'] == 0.0 and hf['O_kg_atm'] == 0.0
    run_escape(config, hf, dt=CASE32_DT_YR)
    assert {e: hf[f'{e}_kg_total'] for e in totals} == totals
    assert check_desiccation(config, hf)
    run_desiccated({'output': str(tmp_path)}, config, hf, first_iter=False)
    assert hf['O_kg_total'] == 0.0
    assert hf['M_desiccated'] == pytest.approx(sum(totals.values()), rel=1e-12)


def _floor_step(totals, atm_frac=0.9, esc_mass=1.0e14, extra=None, prevent=False):
    """calc_new_elements on an outgas reservoir under atmodeller and from_O_budget,
    mass_thresh 1e16 kg; ``extra`` row entries go in last. Returns the new totals and the
    (share, floor deleted) parts."""
    from proteus.escape.wrapper import calc_new_elements
    from proteus.utils.constants import element_list

    config = SimpleNamespace(
        outgas=SimpleNamespace(
            module='atmodeller', mass_thresh=1e16, prevent_desaturation=prevent
        ),
        planet=SimpleNamespace(fO2_source='from_O_budget'),
    )
    hf = {f'{e}_kg_{r}': 0.0 for e in element_list for r in ('total', 'atm', 'liquid')}
    for e, kg in totals.items():
        hf[f'{e}_kg_total'], hf[f'{e}_kg_atm'] = kg, atm_frac * kg if np.isfinite(kg) else 0.0
    hf.update(extra or {})
    parts = {}
    tgt = calc_new_elements(
        hf, 1.0, 'outgas', min_thresh=1e16, esc_mass=esc_mass, floor=True, config=config,
        parts=parts,
    )  # fmt: skip
    return tgt, parts


@pytest.mark.parametrize('elem', ['H', 'C', 'N', 'S'])
def test_one_other_element_left_keeps_trace_oxygen(elem):
    """The step floors 3 of H, C, N and S; the one left above mass_thresh keeps O at its
    escape share, and O goes with it once the same step leaves none above."""
    totals = {e: 1.0001e16 for e in 'HCNS'} | {'O': 5.0e15}
    tgt, parts = _floor_step(totals | {elem: 5.0e16})
    assert [e for e in 'HCNS' if tgt[e] > 0.0] == [elem]
    assert parts['O'][1] == 0.0 and tgt['O'] == pytest.approx(5.0e15 - parts['O'][0])
    tgt, parts = _floor_step(totals)
    assert tgt['O'] == 0.0 and parts['O'][1] > 0.0


def test_a_non_finite_other_element_keeps_trace_oxygen():
    """A non-finite H total is left as it stands, and O keeps its exemption: the solve
    raises on the H total instead of finding O spent by the floor. With H at 0 the floor
    takes O; the 2e16 kg of He keeps the reservoir above mass_thresh."""
    totals = {'C': 0.0, 'N': 0.0, 'S': 0.0, 'O': 5.0e15, 'He': 2.0e16}
    tgt, parts = _floor_step(totals | {'H': float('nan')})
    assert np.isnan(tgt['H'])
    assert parts['O'][1] == 0.0 and tgt['O'] > 0.0
    tgt, parts = _floor_step(totals | {'H': 0.0})
    assert tgt['O'] == 0.0 and parts['O'][1] > 0.0


@pytest.mark.parametrize(
    ('elem', 'held', 'prevent'),
    [('H', 'H_kg_trapped', False), ('C', 'C_kg_condensed', True)],
)
def test_held_mass_does_not_keep_trace_oxygen(elem, held, prevent):
    """The floor takes H to its trapped mass, or C to its condensed mass under
    prevent_desaturation, 1.2e16 kg in both cases. The solve does not see that mass, so it
    keeps no other volatile above mass_thresh, and O goes to its unreachable mass too."""
    totals = {'H': 0.0, 'C': 0.0, 'N': 0.0, 'S': 0.0, 'O': 5.0e15, 'He': 2.0e16}
    totals[elem] = 1.5e16
    extra = {held: 1.2e16, f'{elem}_kg_atm': 2.7e15}
    tgt, parts = _floor_step(totals, extra=extra, prevent=prevent)
    assert tgt[elem] == pytest.approx(1.2e16, rel=1e-12)
    assert tgt['O'] == 0.0 and parts['O'][1] > 0.0
