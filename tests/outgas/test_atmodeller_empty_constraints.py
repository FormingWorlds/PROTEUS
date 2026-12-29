"""Tests for the atmodeller wrapper when no volatile element budget is above the threshold.

Module under test: ``proteus.outgas.atmodeller``.

Under ``user_constant`` the wrapper solves the O2-only network against the IW
buffer, as CALLIOPE does (the real solve is in ``test_atmodeller_output_smoke.py``).
Under ``from_O_budget`` with the O budget also at or below the threshold it returns
without a solve and writes an empty atmosphere; after the init stage this holds for any O
while no H, C, N or S budget is above the threshold. Noble gases that are then left are the
atmosphere.
A non-finite total of a constrained element or a noble gas raises with it named.

See ``docs/How-to/testing.md``.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from calliope.oxygen_fugacity import OxygenFugacity

from proteus.interior_chem.redox import IW_BUFFER

pytest.importorskip('atmodeller')
pytest.importorskip('hypothesis')

from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.outgas.atmodeller import _MODEL_CACHE, NOBLE_MOL_FLOOR  # noqa: E402
from proteus.outgas.common import RETURN_FACTOR  # noqa: E402
from proteus.utils.constants import noble_gases, vol_list  # noqa: E402
from proteus.utils.helper import eval_gas_mmw  # noqa: E402
from tests.outgas._atmodeller_fake import FIELDS as _FIELDS  # noqa: E402
from tests.outgas._atmodeller_fake import (  # noqa: E402
    FakeModel,
    make_config,
    make_row,
    run,
    solved,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_THRESH = 1e8  # config.outgas.mass_thresh of make_config
_IW = OxygenFugacity(IW_BUFFER)


@pytest.mark.parametrize('o_kg', [5e7, 0.0])
def test_empty_constraints_from_o_budget_returns_an_empty_atmosphere(o_kg):
    """Under from_O_budget with O also below its threshold no model is built, the
    atmosphere left from an earlier call is replaced by an empty one with its vmrs kept,
    and the derived IW offset and the O residual are undefined. No solve runs, so a row
    without the planet masses and radius is accepted. This holds in the init stage; after
    it, the same holds while no other budget is above mass_thresh; O at or below 1e6 kg stops
    the run (OxygenTraceSpent) only while another budget is above it."""
    config = make_config('from_O_budget')
    hf_row = make_row(2200.0)
    del hf_row['M_int'], hf_row['M_core'], hf_row['R_int']
    hf_row.update({f'{s}_{f}': 1.0 for s in vol_list + noble_gases for f in _FIELDS})
    totals = {'H': 1e7, 'C': 2e7, 'N': 3e7, 'S': 4e7, 'O': o_kg,
              'He': -5.0, 'Ne': -3.0, 'Ar': -2.0, 'Kr': -1.0, 'Xe': -0.5}  # fmt: skip
    hf_row.update({f'{e}_kg_total': v for e, v in totals.items()})
    hf_row.update(
        O2_bar=2.227, O2_kg_atm=1.1e19, P_surf=2.232, fO2_shift_IW_derived=2.0, O_res=0.0
    )
    hf_row.update({f'{e}_kg_{r}': 7.0e18 for e in 'HCNOS' for r in ('atm', 'liquid')})
    model = FakeModel()
    run(config, hf_row, model, initial=True)
    assert model.parameters == [] and model.solves == 0
    assert hf_row['outgas_called'] == 0.0
    assert np.isnan(hf_row['fO2_shift_IW_derived'])
    assert np.isnan(hf_row['O_res'])
    columns = {f'{s}_{f}': hf_row[f'{s}_{f}'] for s in vol_list + noble_gases
               for f in _FIELDS if f != 'vmr'
               if not (s in noble_gases and f in ('kg_total', 'mol_total'))}  # fmt: skip
    assert columns == dict.fromkeys(columns, 0.0)
    vmrs = {s: hf_row[f'{s}_vmr'] for s in vol_list + noble_gases}
    assert vmrs == dict.fromkeys(vmrs, 1.0)
    assert {e: hf_row[f'{e}_kg_total'] for e in totals} == totals
    mol = {g: hf_row[f'{g}_mol_total'] for g in noble_gases}
    assert mol == pytest.approx(
        {g: totals[g] / eval_gas_mmw(g) for g in noble_gases}, rel=1e-12
    )
    reservoirs = {
        f'{e}_kg_{r}': hf_row[f'{e}_kg_{r}'] for e in 'HCNOS' for r in ('atm', 'liquid')
    }
    assert reservoirs == dict.fromkeys(reservoirs, 0.0)
    assert hf_row['P_surf'] == 0.0


@pytest.mark.physics_invariant
def test_a_noble_rest_without_a_solve_is_booked_in_the_atmosphere_at_zero_bar():
    """Under from_O_budget in the init stage with every budget below its threshold, a noble
    gas below the mole floor keeps its total in the atmosphere columns, at 0 bar since P_surf is 0; the vmrs and
    atm_kg_per_mol keep the values of the row, and the row needs no radius."""
    he = 3.0
    hf_row = make_row(2200.0, H=1e7, O=5e7, He=he)
    del hf_row['R_int']
    kept = {'H2O_vmr': 0.6, 'CO2_vmr': 0.4, 'He_vmr': 0.0, 'atm_kg_per_mol': 0.0265}
    hf_row.update(kept)
    run(make_config('from_O_budget'), hf_row, FakeModel(), initial=True)
    assert {k: hf_row[k] for k in kept} == kept
    assert hf_row['P_surf'] == hf_row['He_bar'] == 0.0
    assert hf_row['He_kg_atm'] == hf_row['He_kg_total'] == he
    assert hf_row['He_mol_atm'] == hf_row['He_mol_total'] == he / eval_gas_mmw('He')
    assert hf_row['He_kg_liquid'] == 0.0


def test_empty_from_o_budget_row_keeps_a_composition_agni_accepts(monkeypatch):
    """The empty from_O_budget return of the init stage keeps the columns run_desiccated
    keeps (every vmr and atm_kg_per_mol), so the next AGNI call builds its composition without the
    zero-vmr raise (status 20) and goes to transparent mode on P_surf 0."""
    agni = pytest.importorskip('proteus.atmos_clim.agni')
    from proteus.outgas.common import EMPTY_ATMOSPHERE_KEPT_KEYS
    from proteus.utils.constants import gas_list

    hf_row = make_row(2200.0)
    vmr = {g: 0.0 for g in gas_list} | {'H2O': 0.6, 'CO2': 0.3, 'N2': 0.1}
    hf_row.update({f'{g}_vmr': v for g, v in vmr.items()}, atm_kg_per_mol=0.0251, P_surf=2.2)
    kept = {k: hf_row[k] for k in EMPTY_ATMOSPHERE_KEPT_KEYS}
    status = []
    monkeypatch.setattr(agni, 'UpdateStatusfile', lambda dirs, code: status.append(code))
    model = FakeModel()
    run(make_config('from_O_budget'), hf_row, model, initial=True)
    assert model.parameters == []
    cfg = MagicMock()
    cfg.atmos_clim.agni.chemistry = 'none'
    try:
        composition = agni._construct_voldict(cfg, hf_row, {'output': '/tmp/test'})
    except ValueError as e:
        pytest.fail(f'AGNI refuses the empty from_O_budget row: {e}')
    assert sum(composition.values()) == pytest.approx(1.0, rel=1e-12)
    assert status == []
    assert {k: hf_row[k] for k in EMPTY_ATMOSPHERE_KEPT_KEYS} == kept
    assert hf_row['P_surf'] == 0.0


@pytest.mark.parametrize(
    'element,source',
    [(e, 'user_constant') for e in ('H', 'C', 'N', 'S', 'He', 'Xe')] + [('O', 'from_O_budget')],
)
@pytest.mark.parametrize('value', [float('nan'), float('inf'), float('-inf')])
def test_non_finite_element_total_raises_with_the_element_named(element, source, value):
    """A NaN or infinite total of a constrained element or a noble gas raises before any
    model is built: H, C, N, S, every noble gas, and O when it is a constraint."""
    hf_row = make_row(2200.0, H=1.2e22, S=1.9e21, O=1.0e20)
    hf_row[f'{element}_kg_total'] = value
    model = FakeModel()
    with pytest.raises(ValueError, match=f'{element}_kg_total is not finite'):
        run(make_config(source), hf_row, model)
    assert model.parameters == []


_TOTALS = st.sampled_from(
    [0.0, -1.0, _THRESH * (1 - 1e-12), _THRESH, _THRESH * (1 + 1e-12), 1e30]
)


@settings(max_examples=60, deadline=None)
@given(
    totals=st.fixed_dictionaries({e: _TOTALS for e in 'HCNS'}),
    noble=st.sampled_from(noble_gases),
    noble_mol=st.sampled_from([0.0, NOBLE_MOL_FLOOR * (1 - 1e-12), NOBLE_MOL_FLOOR * 1.001]),
    t_magma=st.sampled_from([500.0, 1200.0, 5000.0]),
    shift=st.floats(-10.0, 10.0),
)
def test_o2_only_network_exactly_when_no_budget_is_above_the_threshold(
    totals, noble, noble_mol, t_magma, shift
):
    """After a row with a gas of each element, the network is O2 alone, with no mass
    constraint, exactly when no H, C, N or S total exceeds mass_thresh and no noble gas is above
    the mole floor; the O2 target is CALLIOPE's IW at the temperature clamped at T_floor plus
    the shift."""
    hf_row = make_row(t_magma, **totals, **{noble: noble_mol * eval_gas_mmw(noble)})
    hf_row.update({f'{gas}_bar': 1.0 for gas in ('H2O', 'CO2', 'N2', 'S2')})
    _MODEL_CACHE.clear()  # the autouse fixture clears once per test, not per example
    model = FakeModel()
    p_spy, k_spy = run(make_config(shift=shift), hf_row, model)

    empty = max(totals.values()) <= _THRESH and noble_mol <= NOBLE_MOL_FLOOR
    kw = k_spy.call_args.kwargs
    T = max(t_magma, 1200.0)
    assert ([s.name for s in p_spy.call_args.args[0]] == ['O2_g']) == empty
    assert (kw['mass_constraints'] == {}) == empty
    target = float(np.log10(kw['activity_constraints']['O2_g'].activity))
    assert target == pytest.approx(_IW(T, shift), abs=1e-12)
    assert p_spy.call_args.kwargs['temperature'] == T


@pytest.mark.physics_invariant
def test_an_o2_only_solve_replaces_a_stale_atmosphere():
    """With no budget above the threshold under user_constant, the O2-only output replaces a
    stale atmosphere: CO2, H2O and N2, seeded in all fields, report 0 in each, every other gas
    has 0 bar, P_surf is the O2 pressure and O_kg_total = O_kg_atm."""
    target = OxygenFugacity(IW_BUFFER)(2200.0, 2.0)
    row = make_row(2200.0)
    seeded = ('CO2', 'H2O', 'N2')
    for sp in seeded:
        row.update({f'{sp}_{f}': 1.0e10 * (i + 1) for i, f in enumerate(_FIELDS)})
    row.update(C_kg_atm=8.76e15, P_surf=2.232)
    run(make_config(shift=2.0), row, FakeModel(solved({'O2': (10.0**target, 3.0e15)})))
    for sp in seeded:
        assert not any(row[f'{sp}_{f}'] for f in _FIELDS), sp
    assert not any(row[f'{sp}_bar'] for sp in vol_list if sp != 'O2')
    assert not any(row[f'{e}_kg_{r}'] for e in ('C', 'H', 'N') for r in ('atm', 'liquid'))
    assert row['P_surf'] == pytest.approx(10.0**target, rel=1e-12)
    assert row['O_kg_total'] == row['O_kg_atm'] == pytest.approx(3.0e15, rel=1e-12)


@pytest.mark.parametrize(('h_kg', 'solves'), [(1e7, 0), (2e8, 1)])
def test_trace_oxygen_alone_is_left_out_of_the_solve_after_the_init_stage(h_kg, solves):
    """After the init stage, O between 1e6 kg and mass_thresh with no H, C, N or S above
    mass_thresh is left out: no model, an empty atmosphere and no stop, as for any element
    below mass_thresh. With H above mass_thresh the same O stays a trace mass constraint."""
    config = make_config('from_O_budget')
    hf_row = make_row(2200.0)
    totals = {'H': h_kg, 'C': 2e7, 'N': 3e7, 'S': 4e7, 'O': 5e7,
              'He': -5.0, 'Ne': -3.0, 'Ar': -2.0, 'Kr': -1.0, 'Xe': -0.5}  # fmt: skip
    hf_row.update({f'{e}_kg_total': v for e, v in totals.items()})
    hf_row['outgas_converged'] = 1.0  # run_outgassing sets it before the call
    model = FakeModel()
    _, k_spy = run(config, hf_row, model, initial=False)
    assert model.solves == hf_row['outgas_converged'] == solves
    assert {e: hf_row[f'{e}_kg_total'] for e in totals} == totals
    if solves:
        assert set(k_spy.call_args.kwargs['mass_constraints']) == {'H', 'O'}
    else:
        assert hf_row['outgas_called'] == 0.0 and hf_row['P_surf'] == 0.0


@pytest.mark.physics_invariant
def test_escape_keeps_trace_oxygen_while_the_solve_sees_graphite_carbon():
    """Graphite C left over a frozen mantle (esc_graphite_kg) is unreachable for escape but
    seen by the solve. With 1.5e8 kg of it above mass_thresh and no H, N or S, the escape
    step keeps O at its escape share, and the next solve takes O as a trace mass constraint
    beside C, with no stop."""
    from proteus.escape.wrapper import calc_new_elements

    config = make_config('from_O_budget')
    hf_row = make_row(2200.0)
    hf_row.update({f'{e}_kg_{r}': 0.0 for e in 'HCNOS' for r in ('atm', 'liquid', 'solid')})
    totals = {'H': 0.0, 'C': 1.6e8, 'N': 0.0, 'S': 0.0, 'O': 9.9e7,
              'He': -5.0, 'Ne': -3.0, 'Ar': -2.0, 'Kr': -1.0, 'Xe': -0.5}  # fmt: skip
    hf_row.update({f'{e}_kg_total': v for e, v in totals.items()})
    hf_row.update(C_kg_atm=1.0e7, C_kg_condensed=1.5e8, esc_graphite_kg=1.5e8)
    hf_row.update(O_kg_atm=9.5e7, O_kg_liquid=4.0e6)
    parts = {}
    tgt = calc_new_elements(
        hf_row, 1.0, 'outgas', min_thresh=1e8, esc_mass=1e4, floor=True, config=config,
        parts=parts,
    )  # fmt: skip
    assert tgt['C'] == pytest.approx(1.5e8, rel=1e-12)
    assert parts['O'][1] == 0.0 and tgt['O'] == pytest.approx(9.9e7 - parts['O'][0], rel=1e-12)
    hf_row.update({f'{e}_kg_total': tgt[e] for e in 'HCNOS'})
    model = FakeModel()
    _, k_spy = run(config, hf_row, model, initial=False)
    assert model.solves == 1
    assert set(k_spy.call_args.kwargs['mass_constraints']) == {'C', 'O'}


@pytest.mark.parametrize('o_kg', [5e7, 5e5, 0.0])
@pytest.mark.physics_invariant
def test_noble_gases_left_alone_are_the_atmosphere(o_kg):
    """After the init stage with H, C, N, S and O at or below mass_thresh and He and Ar above
    their mole floor, no solve runs: the gases are the atmosphere, with their weight as the
    surface pressure, mole fractions as mixing ratios and no derived IW offset."""
    kg = {'He': 1e12, 'Ar': 1e13}
    hf_row = make_row(2200.0, C=2e7, O=o_kg, **kg)
    hf_row.update({f'{s}_{f}': 1.0 for s in vol_list for f in _FIELDS})
    left = {e: hf_row[f'{e}_kg_total'] for e in 'HCNSO'}
    model = FakeModel()
    run(make_config('from_O_budget'), hf_row, model, initial=False)
    assert model.solves == 0 and model.parameters == []
    weight = 1.1e13 * 9.81 / (4.0 * np.pi * 6.371e6**2) / 1.0e5  # [bar]
    assert hf_row['P_surf'] == pytest.approx(weight, rel=1e-12)
    mol = {g: m / eval_gas_mmw(g) for g, m in kg.items()}
    x_he = mol['He'] / sum(mol.values())
    assert 0.4 < x_he < 0.6  # discrimination: the mass share of He is 0.09
    assert hf_row['He_vmr'] == pytest.approx(x_he, rel=1e-12)
    assert hf_row['He_bar'] == pytest.approx(x_he * weight, rel=1e-12)
    assert hf_row['atm_kg_per_mol'] == pytest.approx(1.1e13 / sum(mol.values()), rel=1e-12)
    assert sum(hf_row[f'{s}_vmr'] for s in vol_list + noble_gases) == pytest.approx(1.0)
    assert {hf_row[f'{s}_kg_atm'] for s in vol_list} == {0.0}
    assert {g: hf_row[f'{g}_kg_atm'] for g in kg} == kg
    assert np.isnan(hf_row['fO2_shift_IW_derived']) and hf_row['outgas_called'] == 0.0
    assert {e: hf_row[f'{e}_kg_total'] for e in 'HCNSO'} == left
    assert {e: hf_row[f'{e}_kg_liquid'] for e in 'HCNSO'} == left


@settings(max_examples=60, deadline=None, derandomize=True)
@given(
    kg=st.lists(st.one_of(st.just(0.0), st.floats(1e-3, 1e21)), min_size=5, max_size=5),
    r=st.floats(1e6, 5e7),
    g=st.floats(1.0, 60.0),
)
@pytest.mark.physics_invariant
def test_noble_gases_left_alone_close_the_pressure_for_any_budget(kg, r, g):
    """For any noble budgets, radius and gravity, no solve runs. With a gas above its mole
    floor, the partial pressures add up to the weight of all gases and the vmrs are mole fractions;
    otherwise the atmosphere has no pressure. No noble mass is lost."""
    budget = dict(zip(noble_gases, kg, strict=True))
    hf_row = make_row(2200.0, **budget) | {'R_int': r, 'gravity': g}
    model = FakeModel()
    run(make_config('from_O_budget'), hf_row, model, initial=False)
    assert model.solves == 0
    assert {e: hf_row[f'{e}_kg_atm'] for e in budget} == budget
    mol = {e: m / eval_gas_mmw(e) for e, m in budget.items()}
    if max(mol.values()) <= NOBLE_MOL_FLOOR:
        assert hf_row['P_surf'] == 0.0
        return
    weight = sum(kg) * g / (4.0 * np.pi * r**2) / 1.0e5  # [bar]
    assert hf_row['P_surf'] == pytest.approx(weight, rel=1e-12, abs=0.0)
    assert sum(hf_row[f'{e}_bar'] for e in budget) == pytest.approx(weight, rel=1e-12, abs=0.0)
    vmr = {e: hf_row[f'{e}_vmr'] for e in budget}
    assert vmr == pytest.approx({e: n / sum(mol.values()) for e, n in mol.items()}, rel=1e-12)
    # Bound: the mean molar mass lies between that of He and that of Xe.
    assert 4.0e-3 < hf_row['atm_kg_per_mol'] < 0.1314


def test_noble_gases_alone_in_the_init_stage_are_an_error():
    """A planet that starts with an O budget at or below mass_thresh beside He is a config
    error: the oxygen law has no oxygen to start from."""
    hf_row = make_row(2200.0, O=5e7, He=1e12)
    before = dict(hf_row)
    model = FakeModel()
    with pytest.raises(ValueError, match='requires hf_row\\["O_kg_total"\\] above'):
        run(make_config('from_O_budget'), hf_row, model, initial=True)
    assert model.solves == 0 and hf_row == before


@pytest.mark.parametrize('elem', ['H', 'C', 'N', 'S'])
def test_any_one_other_element_keeps_trace_oxygen_in_the_solve(elem):
    """After the init stage, one of H, C, N or S above mass_thresh, with the other 3 below,
    keeps O between 1e6 kg and mass_thresh as a trace mass constraint beside it."""
    config = make_config('from_O_budget')
    hf_row = make_row(2200.0)
    totals = {e: 5e7 for e in 'HCNS'} | {elem: 2e8, 'O': 5e7}
    totals |= {'He': -5.0, 'Ne': -3.0, 'Ar': -2.0, 'Kr': -1.0, 'Xe': -0.5}
    hf_row.update({f'{e}_kg_total': v for e, v in totals.items()})
    model = FakeModel()
    _, k_spy = run(config, hf_row, model, initial=False)
    assert model.solves == 1
    assert set(k_spy.call_args.kwargs['mass_constraints']) == {elem, 'O'}


@pytest.mark.parametrize(
    ('p_stop', 'initial', 'constraints'),
    [(1e-3, False, {'H', 'S', 'O'}), (1e-3, True, None), (3.0, False, None)],
)
def test_the_solve_takes_the_mass_threshold_of_a_thin_atmosphere(p_stop, initial, constraints):
    """Beside 7e15 kg of gas and a stop at 0.001 bar the threshold is 7e12 kg: 1e13 kg of S
    is a constraint, C with 5e12 kg is not, and trace O stays one. The init stage and the
    default stop keep mass_thresh, 1e16 kg, so no solve runs."""
    config = make_config('from_O_budget')
    config.outgas.mass_thresh, config.params.stop.escape.p_stop = 1e16, p_stop
    hf_row = make_row(2200.0, H=5e15, S=1e13, C=5e12, O=1e10) | {'M_atm': 7e15}
    model = FakeModel()
    _, k_spy = run(config, hf_row, model, initial=initial)
    assert model.solves == (1 if constraints else 0)
    if constraints:
        assert set(k_spy.call_args.kwargs['mass_constraints']) == constraints


@pytest.mark.parametrize('phi', [0.0, 0.4])
@pytest.mark.physics_invariant
def test_elements_below_the_threshold_stay_in_the_melt_beside_noble_gases(phi):
    """Trapping returns 2e6 kg of C and 5e5 kg of O to a planet with He alone above its limit.
    No solve runs, and each element total still equals the sum of its reservoirs."""
    hf_row = make_row(2200.0, phi=phi, C=2e6, O=5e5, He=1e12)
    model = FakeModel()
    run(make_config('from_O_budget'), hf_row, model, initial=False)
    assert model.solves == 0 and hf_row['P_surf'] > 0.0
    for e, kg in {'H': 0.0, 'C': 2e6, 'N': 0.0, 'S': 0.0, 'O': 5e5}.items():
        assert hf_row[f'{e}_kg_total'] == hf_row[f'{e}_kg_liquid'] == kg
        assert hf_row[f'{e}_kg_atm'] == hf_row[f'{e}_kg_solid'] == 0.0


@pytest.mark.parametrize(
    'planet',
    [{'R_int': v} for v in (0.0, -6.4e6, np.nan, np.inf)]
    + [{'gravity': v} for v in (0.0, -1.0, np.nan, np.inf)],
    ids=str,
)
def test_noble_gases_alone_need_a_readable_planet(planet):
    """The pressure of the noble gases divides by the surface: a radius or gravity that is not
    positive and finite raises by name and leaves the row unchanged."""
    hf_row = make_row(2200.0, He=1e12) | planet
    before = dict(hf_row)
    with pytest.raises(ValueError, match=f'{next(iter(planet))} = .* not positive and finite'):
        run(make_config('from_O_budget'), hf_row, FakeModel(), initial=False)
    assert str(hf_row) == str(before)


_BAND = 0.5 * (1.0 + RETURN_FACTOR)  # a mass between the 2 thresholds, over the threshold


@pytest.mark.parametrize('source', ['user_constant', 'from_O_budget'])
@pytest.mark.parametrize(
    ('last_bar', 'share', 'solved'),
    [
        (1.0, _BAND, True),
        (1.0, 1.0, False),
        (0.0, _BAND, False),
        (0.0, RETURN_FACTOR, False),
        (0.0, RETURN_FACTOR * 1.001, True),
    ],
)
def test_an_element_that_the_last_row_left_out_returns_above_a_higher_mass(
    source, last_bar, share, solved
):
    """N leaves the solve at the threshold and returns above ``RETURN_FACTOR`` times it. Trace O
    beside H stays a constraint in both cases, also when the last row holds no gas of it."""
    row = make_row(2200.0, H=1e12, N=share * _THRESH, O=5e7) | {
        'N2_bar': last_bar,
        'H2_bar': 1.0,
        'M_atm': 1e12,
    }
    model = FakeModel()
    _, k_spy = run(make_config(source), row, model)
    assert model.solves == 1
    trace = {'O'} if source == 'from_O_budget' else set()
    expected = {'H'} | trace | ({'N'} if solved else set())
    assert set(k_spy.call_args.kwargs['mass_constraints']) == expected


@pytest.mark.parametrize('share', [1.0, _BAND, RETURN_FACTOR])
@pytest.mark.parametrize('he', [0.0, 10.0, _THRESH, 1.0e12])
@pytest.mark.parametrize(
    ('source', 'element'),
    [('from_O_budget', 'H'), ('from_O_budget', 'O'), ('user_constant', 'H')],
)
def test_an_empty_atmosphere_is_refilled_at_the_threshold_itself(source, element, share, he):
    """A remelt gives a planet with at most He in its atmosphere a mass at the threshold, between
    the 2 thresholds, or at the higher one. Escape takes nothing from an atmosphere at or below the
    threshold, so there the solve takes each mass above the threshold, as the desiccation check
    counts it. Beside more He the element stays in the melt."""
    row = make_row(2200.0, He=he) | {'O_kg_total': 5e7, 'M_atm': he}
    row[f'{element}_kg_total'] = share * _THRESH
    model = FakeModel()
    _, k_spy = run(make_config(source), row, model)
    budget, taken = source == 'from_O_budget', share > 1.0 and he <= _THRESH
    assert model.solves == (taken or not budget)
    if model.solves:
        expected = ({element} if taken else set()) | ({'He'} if he else set())
        expected |= {'O'} if budget else set()
        assert set(k_spy.call_args.kwargs['mass_constraints']) == expected
    elif he:
        assert row[f'{element}_kg_liquid'] == row[f'{element}_kg_total'] == share * _THRESH


def test_the_init_stage_has_one_threshold():
    """The init stage solves the same start state again: a mass above the threshold takes part,
    whatever the row held before. After the init stage the same row leaves the element out."""
    row = make_row(2200.0, H=1e12, N=_BAND * _THRESH)
    row |= {'N2_bar': 0.0, 'H2_bar': 1.0, 'M_atm': 1e12}
    _, k_spy = run(make_config(), dict(row), FakeModel(), initial=True)
    assert set(k_spy.call_args.kwargs['mass_constraints']) == {'H', 'N'}
    _, k_spy = run(make_config(), dict(row), FakeModel())
    assert set(k_spy.call_args.kwargs['mass_constraints']) == {'H'}
