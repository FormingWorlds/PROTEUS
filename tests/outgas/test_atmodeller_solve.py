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

import numpy as np
import pytest
from calliope.oxygen_fugacity import FO2_MODELS, OxygenFugacity
from scipy.constants import gravitational_constant as G

from tests.outgas._atmodeller_fake import FakeModel, element_totals, molar_mass, solved
from tests.outgas._atmodeller_fake import make_config as _config
from tests.outgas._atmodeller_fake import make_row as _row
from tests.outgas._atmodeller_fake import run as _run

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

atmodeller = pytest.importorskip('atmodeller')
pytest.importorskip('hypothesis')

from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.outgas.atmodeller import NOBLE_MOL_FLOOR, _o2_log10_fugacity  # noqa: E402
from proteus.outgas.fo2_warnings import BUFFER_T_RANGE_K  # noqa: E402
from proteus.utils.constants import gas_list, noble_gases  # noqa: E402
from proteus.utils.helper import eval_gas_mmw  # noqa: E402

_IW = OxygenFugacity('sastre27')


def _h_output(T: float, log10_fO2: float, **kw):
    """Fake H-O solve at ``T`` with the O2 activity at ``log10_fO2``."""
    gas = {'H2O': (40.0, 2.0e20), 'H2': (4.0, 1.0e19), 'O2': (10.0**log10_fO2, 1.0e12)}
    return solved(gas, melt={'H2O': 5.0e19}, **kw)


def _own_iw(T: float, offset: float) -> float:
    """atmodeller's own IW buffer at 1 bar and ``T`` plus ``offset``."""
    return float(atmodeller.IronWustiteBuffer(offset).log10_fugacity(T, 1.0))


@pytest.mark.parametrize(
    'source,T',
    [('from_mantle_redox', T) for T in (700.0, 999.0, 1000.0, 2500.0, 8148.0, 8200.0, 12000.0)]
    + [('user_constant', T) for T in (1000.0, 2500.0, 8148.0, 8200.0, 12000.0)],
)
def test_buffered_fo2_target_is_calliope_iw_plus_the_offset(source, T):
    """The O2 fugacity target is CALLIOPE's 1 bar IW plus the offset: from_mantle_redox at
    every temperature, user_constant from 1000 K up, above 8148 K too."""
    row = {'fO2_shift_IW_mantle': -1.7}
    offset = 2.0 if source == 'user_constant' else -1.7
    got = _o2_log10_fugacity(_config(source, shift=2.0), row, T)
    assert got == _IW(T, offset)
    assert got != _IW(T, 0.3 - offset)  # the offset of the other source is not used


@pytest.mark.parametrize('T,gap', [(700.0, -0.180013), (999.0, -0.018892), (999.99, -0.018641)])
def test_user_constant_below_1000_k_takes_atmodeller_own_iw(T, gap):
    """Under user_constant below 1000 K the target is atmodeller's own 1 bar IW plus the
    offset, which lies below CALLIOPE's by the measured gap [dex]."""
    got = _o2_log10_fugacity(_config('user_constant', shift=2.0), {}, T)
    assert got == _own_iw(T, 2.0)
    assert got - _IW(T, 2.0) == pytest.approx(gap, abs=1e-6)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('source', ['user_constant', 'from_mantle_redox'])
@pytest.mark.parametrize('T', [700.0, 999.99, 1000.0, 2500.0, 4000.0])
@pytest.mark.parametrize('buffer', FO2_MODELS)
def test_the_fo2_target_takes_the_iw_buffer_of_the_config(source, T, buffer):
    """The target is ``outgas.iw_buffer`` plus the offset. fischer and oneill hold at every
    temperature; under user_constant below 1000 K sastre27 and hirschmann, the same fit at
    1 bar, give way to atmodeller's own buffer."""
    config = _config(source, shift=2.0)
    config.outgas.iw_buffer = buffer
    got = _o2_log10_fugacity(config, {'fO2_shift_IW_mantle': -1.7}, T)
    offset = 2.0 if source == 'user_constant' else -1.7
    same_fit = buffer in ('sastre27', 'hirschmann')
    own = source == 'user_constant' and T < 1000.0 and same_fit
    assert got == (_own_iw(T, offset) if own else OxygenFugacity(buffer)(T, offset))
    assert same_fit or got not in (_own_iw(T, offset), _IW(T, offset))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('buffer', FO2_MODELS)
@pytest.mark.parametrize('source, T', [('from_O_budget', 2500.0), ('user_constant', 900.0)])
def test_the_offset_column_takes_the_iw_buffer_of_the_config(source, T, buffer):
    """The derived offset plus ``outgas.iw_buffer`` is the O2 activity of the solve. The O
    budget gives IW+0.63 here, and the configured offset is 2. Under user_constant at 900 K
    fischer and oneill hold the configured offset, so the seeded value stays (a sentinel of 7),
    while the other two are solved with atmodeller's own buffer."""
    config = _config(source)
    config.outgas.iw_buffer, config.outgas.T_floor = buffer, 700.0
    iw = OxygenFugacity(buffer)
    own = source == 'user_constant' and buffer in ('sastre27', 'hirschmann')
    log10_fO2 = _own_iw(T, 2.0) if own else iw(T, 0.63 if source == 'from_O_budget' else 2.0)
    out = _h_output(T, log10_fO2)
    row = _row(T, **element_totals(out)) | {'fO2_shift_IW_derived': 7.0}
    _run(config, row, FakeModel(out))
    expected = log10_fO2 - iw(T) if source == 'from_O_budget' or own else 7.0
    assert row['fO2_shift_IW_derived'] == pytest.approx(expected, abs=1e-12)
    assert np.log10(row['O2_bar']) == pytest.approx(log10_fO2, abs=1e-9)


_NON_FINITE = (float('nan'), float('inf'), float('-inf'))


@pytest.mark.parametrize('source', ['user_constant', 'from_mantle_redox'])
@pytest.mark.parametrize(
    'T,offset',
    [(x, 0.0) for x in _NON_FINITE] + [(1500.0, x) for x in _NON_FINITE] + [(500.0, np.nan)],
)
def test_a_non_finite_temperature_or_offset_raises(source, T, offset):
    """A NaN or infinite temperature or IW offset raises, naming the source and both values,
    instead of giving a NaN target."""
    row = {'fO2_shift_IW_mantle': offset}
    with pytest.raises(ValueError, match=f'{source}.*not finite.*T = {T} K'):
        _o2_log10_fugacity(_config(source, shift=offset), row, T)
    assert row == {'fO2_shift_IW_mantle': offset}


@settings(max_examples=200, deadline=None, derandomize=True)
@given(
    source=st.sampled_from(['user_constant', 'from_mantle_redox']),
    T=st.floats(300.0, 12000.0),
    offset=st.floats(-10.0, 10.0),
)
def test_the_target_is_the_buffer_of_the_rule_over_the_valid_domain(source, T, offset):
    """Over 300-12000 K and offsets of -10 to 10 dex the target is atmodeller's own IW only
    under user_constant below 1000 K, and CALLIOPE's IW everywhere else."""
    got = _o2_log10_fugacity(_config(source, shift=offset), {'fO2_shift_IW_mantle': offset}, T)
    own = source == 'user_constant' and T < 1000.0
    assert got == (_own_iw(T, offset) if own else _IW(T, offset))
    base = _own_iw(T, 0.0) if own else _IW(T, 0.0)
    assert got - offset == pytest.approx(base, abs=1e-9)  # the offset adds in dex


@pytest.mark.parametrize(
    'source,key', [('user_constant', 'T_magma'), ('from_mantle_redox', 'fO2_shift_IW_mantle')]
)
def test_a_non_finite_fo2_input_raises_before_any_column_is_reset(source, key):
    """A NaN temperature or IW offset raises in the wrapper before a species column is reset."""
    row = _row(2500.0, H=1e20)
    row.update({'fO2_shift_IW_mantle': 2.0, 'H2O_bar': 123.0, key: float('nan')})
    before = dict(row)
    with pytest.raises(ValueError, match='not finite'):
        _run(_config(source), row, FakeModel())
    assert row == before
    assert row['H2O_bar'] == before['H2O_bar']


def test_from_o_budget_has_no_fo2_target():
    """Under from_O_budget the O budget constrains O, so no fugacity target exists."""
    assert _o2_log10_fugacity(_config('from_O_budget'), {}, 2500.0) is None
    buffered = _o2_log10_fugacity(_config('user_constant'), {}, 2500.0)
    assert buffered == pytest.approx(_IW(2500.0, 2.0), abs=1e-12)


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
    assert row['H2O_kg_liquid'] == pytest.approx(5.0e19, rel=0.0, abs=0.0)
    totals = element_totals(out)
    assert row['O_kg_total'] == pytest.approx(totals['O'], rel=1e-12)
    assert row['H_kg_atm'] + row['H_kg_liquid'] == pytest.approx(totals['H'], rel=1e-12)
    assert row['atm_kg_per_mol'] == pytest.approx(0.02, rel=0.0, abs=0.0)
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


@pytest.mark.parametrize(
    'source,T,column',
    [
        ('user_constant', 900.0, 1.94917),
        ('user_constant', 999.99, 1.98136),
        ('user_constant', 500.0, 1.81999),  # T_magma below T_floor: the buffers at 700 K
        ('user_constant', 1000.0, 7.0),
        ('from_mantle_redox', 900.0, 7.0),
    ],
)
def test_the_offset_column_is_rewritten_only_where_atmodeller_holds_its_own_buffer(
    source, T, column
):
    """Under user_constant below 1000 K the column becomes the solved offset from CALLIOPE's IW
    at max(T_magma, T_floor); elsewhere the seeded value stays, here a sentinel of 7. The pins
    are atmodeller's own IW+2 minus CALLIOPE's IW at 900, 999.99 and 700 K."""
    config = _config(source)
    config.outgas.T_floor = 700.0
    T_eval = max(T, 700.0)
    own = source == 'user_constant' and T_eval < 1000.0
    target = _own_iw(T_eval, 2.0) if own else _IW(T_eval, 2.0)
    out = _h_output(T_eval, target)
    row = _row(T, H=element_totals(out)['H'])
    row |= {'fO2_shift_IW_derived': 7.0, 'fO2_shift_IW_mantle': 2.0}
    _run(config, row, FakeModel(out))
    assert row['fO2_shift_IW_derived'] == pytest.approx(column, abs=1e-5)
    if own:
        assert row['fO2_shift_IW_derived'] == pytest.approx(
            target - _IW(T_eval, 0.0), abs=1e-12
        )


def test_from_o_budget_writes_the_o_residual_of_the_solve():
    """O_res is the O mass the solve holds minus the O budget, within the closure tolerance."""
    T = 3000.0
    out = _h_output(T, _IW(T, -1.3))
    totals = element_totals(out)
    row = _row(T, H=totals['H'], O=totals['O'] * (1.0 + 1e-7))
    _run(_config('from_O_budget'), row, FakeModel(out))
    assert row['O_res'] == pytest.approx(-1e-7 * totals['O'], rel=1e-6)
    assert row['O_kg_total'] == totals['O'] * (1.0 + 1e-7)


def test_a_solve_that_did_not_converge_raises_and_keeps_the_surface_pressure():
    """checked_solution.success False raises with T and Phi named; P_surf keeps its value.

    The species and element columns are set to 0 before the solve, and the raise stops the run.
    """
    T = 2500.0
    out = _h_output(T, _IW(T, 2.0), success=False)
    row = _row(T, H=element_totals(out)['H'])
    row['P_surf'] = row['H2O_bar'] = row['H_kg_atm'] = -1.0
    with pytest.raises(
        RuntimeError, match=r'did not converge at T_magma = 2500 K, Phi = 1.000'
    ):
        _run(_config(), row, FakeModel(out))
    assert row['P_surf'] == -1.0
    assert row['H2O_bar'] == row['H_kg_atm'] == 0.0


def test_no_melt_builds_the_network_without_dissolved_species():
    """At Phi_global = 0 the network has no dissolved species (atmodeller refuses them without melt)."""
    T = 2500.0
    out = _h_output(T, _IW(T, 2.0))
    for phi, n_melt in ((0.0, 0), (0.4, 1)):
        p_spy, _ = _run(_config(), _row(T, phi, H=element_totals(out)['H']), FakeModel(out))
        kwargs = p_spy.call_args.kwargs
        assert len(kwargs['silicate_melt_species']) == n_melt
        assert kwargs['mantle_melt_fraction'] == phi


@pytest.mark.physics_invariant
@pytest.mark.parametrize('gas', noble_gases)
def test_a_noble_gas_below_the_mole_floor_is_booked_in_the_atmosphere(gas):
    """A noble total below NOBLE_MOL_FLOOR stays out of the solve and is booked in the gas, so
    escape can remove it and its reservoirs sum to its total; its pressure is its weight."""
    T = 2500.0
    out = _h_output(T, _IW(T, 2.0))
    trace = 0.5 * NOBLE_MOL_FLOOR * molar_mass(gas)
    row = _row(T, H=element_totals(out)['H'], **{gas: trace})
    p_spy, k_spy = _run(_config(), row, FakeModel(out))
    assert gas not in k_spy.call_args.kwargs['mass_constraints']
    assert f'{gas}_g' not in [s.name for s in p_spy.call_args.args[0]]
    assert row[f'{gas}_kg_total'] == row[f'{gas}_kg_atm'] == trace
    assert row[f'{gas}_kg_liquid'] == 0.0
    assert row[f'{gas}_mol_atm'] == row[f'{gas}_mol_total']
    assert row[f'{gas}_mol_total'] == pytest.approx(0.5 * NOBLE_MOL_FLOOR, rel=1e-12)
    bar = trace * _bar_per_kg(row['M_int'] + 5.0e19, row['R_int'])
    solved_bar = sum(row[f'{s}_bar'] for s in ('H2O', 'H2', 'O2'))
    assert row[f'{gas}_bar'] == pytest.approx(bar, rel=1e-12, abs=0.0)
    assert row['P_surf'] == pytest.approx(solved_bar + bar, rel=1e-12, abs=0.0)
    assert row[f'{gas}_vmr'] == pytest.approx(bar / row['P_surf'], rel=1e-12, abs=0.0)


def _bar_per_kg(M_below: float, R: float) -> float:
    """Surface pressure [bar] of 1 kg of gas over the mass ``M_below`` [kg] of radius ``R`` [m]."""
    return G * M_below / R**2 / (4.0 * np.pi * R**2) / 1e5


@pytest.mark.physics_invariant
def test_a_noble_rest_beside_a_thin_atmosphere_adds_its_weight_and_the_vmrs_sum_to_one():
    """500 mol He and 200 mol Ne beside 1 mol O2: each rest pressure is its weight, P_surf the
    solved pressure plus both, the vmrs sum to 1 and the mean molar mass holds the rest."""
    T = 2500.0
    p_O2 = 10.0 ** _IW(T, 2.0)
    out = solved({'O2': (p_O2, molar_mass('O2'))}, molar_mass_gas=molar_mass('O2'))
    mol = {'He': 0.5 * NOBLE_MOL_FLOOR, 'Ne': 0.2 * NOBLE_MOL_FLOOR}
    kg = {g: n * molar_mass(g) for g, n in mol.items()}
    row = _row(T, **kg)
    _run(_config(), row, FakeModel(out))
    bar = {g: m * _bar_per_kg(row['M_int'], row['R_int']) for g, m in kg.items()}
    for g in mol:
        assert row[f'{g}_bar'] == pytest.approx(bar[g], rel=1e-12, abs=0.0)
    assert row['P_surf'] == pytest.approx(p_O2 + sum(bar.values()), rel=1e-12, abs=0.0)
    assert sum(row.get(f'{s}_bar', 0.0) for s in gas_list) == pytest.approx(
        row['P_surf'], rel=1e-12
    )
    assert sum(row.get(f'{s}_vmr', 0.0) for s in gas_list) == pytest.approx(
        1.0, rel=1e-12, abs=0.0
    )
    mmw = (molar_mass('O2') + sum(kg.values())) / (1.0 + sum(mol.values()))
    assert row['atm_kg_per_mol'] == pytest.approx(mmw, rel=1e-12, abs=0.0)


@pytest.mark.physics_invariant
def test_the_pressure_sum_check_holds_the_solved_gas_without_the_rest():
    """A He rest of most of the surface pressure passes the pressure-sum check, which holds
    the solved partial pressures to the solved gas pressure only."""
    p_O2 = 1.0e-20
    out = solved({'O2': (p_O2, 2.0e8)})
    trace = 0.5 * NOBLE_MOL_FLOOR * molar_mass('He')
    row = _row(2500.0, O=element_totals(out)['O'], He=trace)
    try:
        _run(_config('from_O_budget'), row, FakeModel(out))
    except RuntimeError as err:
        pytest.fail(f'the pressure-sum check refused a valid row: {err}')
    bar = trace * _bar_per_kg(row['M_int'], row['R_int'])
    assert row['P_surf'] == pytest.approx(p_O2 + bar, rel=1e-12, abs=0.0)
    assert row['He_vmr'] > 0.9


def test_a_noble_gas_at_exactly_the_floor_stays_out():
    """A noble gas of exactly NOBLE_MOL_FLOOR moles stays out of the solve, with its total kept."""
    kr = 83.798  # Kr: a kg total that is exactly 1000 mol in floating point
    assert kr / eval_gas_mmw('Kr') == NOBLE_MOL_FLOOR
    row = _row(2500.0, H=1e20, Kr=kr)
    _, k_spy = _run(_config(), row, FakeModel())
    assert set(k_spy.call_args.kwargs['mass_constraints']) == {'H'}
    assert row['Kr_kg_total'] == kr


def test_totals_below_their_thresholds_are_not_constrained():
    """An element at or below mass_thresh and a noble gas below the mole floor stay out."""
    ar = 0.5 * NOBLE_MOL_FLOOR * molar_mass('Ar')
    row = _row(2500.0, H=1e20, C=0.5e8, Ar=ar)
    _, k_spy = _run(_config(), row, FakeModel())
    assert set(k_spy.call_args.kwargs['mass_constraints']) == {'H'}
    assert row['Ar_kg_total'] == ar  # a noble total below the floor is kept


def test_a_noble_gas_above_the_floor_is_solved_and_keeps_its_escape_total():
    """Above the floor the noble gas is a mass constraint; its kg_total stays the escape-owned value."""
    T = 2500.0
    gas = {'H2O': (40.0, 2.0e20), 'H2': (4.0, 1.0e19), 'O2': (10.0 ** _IW(T, 2.0), 1.0e12)}
    gas['Ar'] = (1e-3, 4.0e15)
    out = solved(gas, melt={'H2O': 5.0e19, 'Ar': 1.0e15})
    totals = element_totals(out)
    row = _row(T, H=totals['H'], Ar=totals['Ar'])
    _, k_spy = _run(_config(), row, FakeModel(out))
    assert k_spy.call_args.kwargs['mass_constraints']['Ar'] == totals['Ar']
    assert (row['Ar_kg_atm'], row['Ar_kg_liquid']) == (4.0e15, 1.0e15)
    assert row['Ar_kg_total'] == totals['Ar']


def test_the_model_is_built_once_and_updated_for_the_next_state():
    """A second solve of the same network updates the cached model instead of building one."""
    T1, T2, phi2 = 2500.0, 2400.0, 0.8
    out1, out2 = _h_output(T1, _IW(T1, 2.0)), _h_output(T2, _IW(T2, 2.0))
    model = FakeModel(out1, out2)
    H = element_totals(out1)['H']
    _run(_config(), _row(T1, H=H), model)
    _run(_config(), _row(T2, phi2, H=H), model)
    assert len(model.parameters) == 1
    assert [kind for kind, _ in model.updates] == ['state', 'constraints']
    (_, state), (_, constraints) = model.updates
    assert state['temperature'] == T2 and state['mantle_melt_fraction'] == phi2
    assert constraints['activity_constraints'] is not None
    target = np.log10(constraints['activity_constraints']['O2_g'].activity)
    assert float(target) == pytest.approx(_IW(T2, 2.0), abs=1e-12)
    assert constraints['mass_constraints'] == {'H': H}


@pytest.mark.parametrize(
    ('field', 'value'), [('eos_H2O', 'H2O_zhang09'), ('solubility_H2O', 'H2O_basalt_dixon95')]
)
def test_a_changed_eos_or_solubility_law_builds_a_new_model(field, value):
    """The species names stay the same, so the cache key must hold the EOS and the law."""
    T = 2500.0
    out = _h_output(T, _IW(T, 2.0))
    model, config, H = FakeModel(out, out), _config(), element_totals(out)['H']
    _run(config, _row(T, H=H), model)
    setattr(config.outgas.atmodeller, field, value)
    _run(config, _row(T, H=H), model)
    assert len(model.parameters) == 2
    assert model.updates == []


@pytest.mark.parametrize(
    ('section', 'field', 'name', 'value'),
    [
        ('outgas', 'solver_atol', 'atol', 1e-9),
        ('outgas', 'solver_rtol', 'rtol', 1e-8),
        ('atmodeller', 'solver_max_steps', 'max_steps', 64),
        ('atmodeller', 'solver_multistart', 'max_starts', 3),
    ],
)
def test_a_changed_solver_setting_builds_a_new_model(section, field, name, value):
    """update_state and update_constraints keep the SolverParameters a model was built with,
    so the cache key must hold each solver setting."""
    T = 2500.0
    out = _h_output(T, _IW(T, 2.0))
    model, config, H = FakeModel(out, out), _config(), element_totals(out)['H']
    _run(config, _row(T, H=H), model)
    target = config.outgas if section == 'outgas' else config.outgas.atmodeller
    setattr(target, field, value)
    _run(config, _row(T, H=H), model)
    assert len(model.parameters) == 2
    assert model.updates == []
    assert getattr(model.parameters[1].solver_parameters, name) == value


@pytest.mark.physics_invariant
def test_a_noble_total_is_kept_when_the_solve_holds_a_slightly_different_mass():
    """The noble kg_total is the escape-owned input, not the sum the solve writes back."""
    T = 2500.0
    gas = {'H2O': (40.0, 2.0e20), 'H2': (4.0, 1.0e19), 'O2': (10.0 ** _IW(T, 2.0), 1.0e12)}
    gas['Ar'] = (1e-3, 4.0e15)
    out = solved(gas, melt={'H2O': 5.0e19, 'Ar': 1.0e15})
    total = element_totals(out)['Ar'] * (1.0 + 1e-7)
    row = _row(T, H=element_totals(out)['H'], Ar=total)
    _run(_config(), row, FakeModel(out))
    assert row['Ar_kg_total'] == total
    assert row['Ar_kg_total'] != row['Ar_kg_atm'] + row['Ar_kg_liquid']


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('change', 'raises'),
    [
        ({'budget': 1.0 + 0.5e-6}, False),
        ({'budget': 1.0 + 2e-6}, True),
        ({'pressure': 1.0 + 5e-11}, False),
        ({'pressure': 1.0 + 2e-10}, True),
        ({'fO2': 5e-7}, False),
        ({'fO2': 2e-6}, True),
    ],
    ids=['closure-in', 'closure-out', 'pressure-in', 'pressure-out', 'fo2-in', 'fo2-out'],
)
def test_each_check_on_an_accepted_solve_holds_its_threshold(change, raises):
    """Element closure 1e-6 relative, pressure sum 1e-10 relative, O2 target 1e-6 dex."""
    T = 2500.0
    target = _IW(T, 2.0) + change.get('fO2', 0.0)
    gas = {'H2O': (40.0, 2.0e20), 'H2': (4.0, 1.0e19), 'O2': (10.0**target, 1.0e12)}
    p_sum = sum(p for p, _ in gas.values())
    out = solved(gas, melt={'H2O': 5.0e19}, pressure=p_sum * change.get('pressure', 1.0))
    row = _row(T, H=element_totals(out)['H'] * change.get('budget', 1.0))
    if raises:
        with pytest.raises(RuntimeError, match='closure|P_surf|O2 activity'):
            _run(_config(), row, FakeModel(out))
    else:
        _run(_config(), row, FakeModel(out))
        assert row['P_surf'] == p_sum * change.get('pressure', 1.0)


def _h_row(**cols):
    """H-O fake solve and its row at 2500 K, IW+2, with the planet columns ``cols`` changed."""
    out = _h_output(2500.0, _IW(2500.0, 2.0))
    row = _row(2500.0, H=element_totals(out)['H'], cmf=0.3)
    row.update(cols)
    return out, row


@pytest.mark.parametrize('dissolved', [0.0, 3.0e21], ids=['dry-mantle', 'wet-mantle'])
def test_the_solve_gets_the_dry_interior_mass_and_the_structure_core_mass(dissolved):
    """planet_mass is M_int less the dissolved target, its core fraction M_core / planet_mass,
    also with a radius core fraction in the config, on the build and on a cached model."""
    out, row = _h_row(M_dissolved_target=dissolved)
    config = _config()
    config.interior_struct.core_frac_mode = 'radius'
    config.interior_struct.core_frac = 0.828
    model = FakeModel(out)
    p_spy, _ = _run(config, row, model)
    dry = row['M_int'] - dissolved
    assert p_spy.call_args.kwargs['planet_mass'] == dry
    assert p_spy.call_args.kwargs['core_mass_fraction'] == row['M_core'] / dry
    moved = dict(row, M_int=1.1 * row['M_int'], M_core=0.4 * row['M_int'])
    _run(config, moved, model)
    state = model.updates[-2][1]
    assert state['planet_mass'] == moved['M_int'] - dissolved
    assert state['core_mass_fraction'] == moved['M_core'] / (moved['M_int'] - dissolved)


@pytest.mark.parametrize('key', ['M_int', 'M_core', 'R_int'])
def test_a_row_without_the_interior_mass_core_mass_or_radius_raises(key):
    """No Earth default stands in for a missing structure column."""
    out, row = _h_row()
    del row[key]
    model, before = FakeModel(out), dict(row)
    with pytest.raises(KeyError, match=key):
        _run(_config(), row, model)
    assert model.solves == 0
    assert row == before


def _valid_interior(M_int, M_core, dissolved) -> bool:
    """A dry interior mass above a core mass of at least 0, all finite numbers."""
    try:
        M_int, M_core = float(M_int), float(M_core)
    except ValueError:
        return False
    if not all(np.isfinite((M_int, M_core, dissolved))) or dissolved < 0.0:
        return False
    return 0.0 <= M_core < M_int - dissolved


_MASS = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True),
    st.sampled_from([0.0, -0.0, -1.0, 1.0e24, 5.97e24, 'abc', '']),
)


@settings(max_examples=300, deadline=None)
@given(M_int=_MASS, M_core=_MASS, dissolved=st.floats(allow_nan=True, allow_infinity=True))
@example(
    M_int=float('inf'), M_core=1.0e24, dissolved=0.0
)  # every core is below an infinite mass
def test_an_interior_that_is_not_a_planet_raises_before_the_solve(M_int, M_core, dissolved):
    """Non-finite, negative or non-numeric masses, and a core at or above the dry interior mass,
    raise ValueError before atmodeller runs; every other state reaches the solve."""
    from proteus.outgas.atmodeller import _MODEL_CACHE

    _MODEL_CACHE.clear()  # the autouse fixture clears once per test, not per example
    _, row = _h_row(M_int=M_int, M_core=M_core, M_dissolved_target=dissolved)
    model = FakeModel()
    if _valid_interior(M_int, M_core, dissolved):
        _run(_config(), row, model)
        assert model.solves == 1
    else:
        before = dict(row)
        with pytest.raises(ValueError):
            _run(_config(), row, model)
        assert model.solves == 0
        assert row == before  # the guard runs before any column is reset


@settings(max_examples=200, deadline=None)
@given(
    M_int=st.floats(1e20, 1e27),
    wet=st.floats(0.0, 0.5),
    core=st.floats(0.0, 1.0, exclude_max=True),
)
def test_every_planet_reaches_the_solve_with_its_dry_mass_and_core_fraction(M_int, wet, core):
    """A dissolved target below half the interior mass and any core below the dry mass give
    atmodeller the dry mass and the core fraction of it."""
    from proteus.outgas.atmodeller import _MODEL_CACHE

    _MODEL_CACHE.clear()
    dissolved = wet * M_int
    M_core = core * (M_int - dissolved)
    _, row = _h_row(M_int=M_int, M_core=M_core, M_dissolved_target=dissolved)
    model = FakeModel()
    p_spy, _ = _run(_config(), row, model)
    assert model.solves == 1
    assert p_spy.call_args.kwargs['planet_mass'] == M_int - dissolved
    assert p_spy.call_args.kwargs['core_mass_fraction'] == M_core / (M_int - dissolved)


@pytest.mark.parametrize(
    ('M_core', 'raises'),
    [(0.0, False), (5.97e24 * (1.0 - 1e-12), False), (5.97e24, True), (-1e-300, True)],
    ids=['no-core', 'just-below', 'all-core', 'negative'],
)
def test_the_core_mass_bounds_of_the_interior(M_core, raises):
    """The core mass runs from 0 to just below the dry interior mass."""
    out, row = _h_row(M_core=M_core)
    if raises:
        before = dict(row)
        with pytest.raises(ValueError, match='M_core'):
            _run(_config(), row, FakeModel(out))
        assert row == before
    else:
        _run(_config(), row, FakeModel(out))
        assert row['P_surf'] > 0.0


@pytest.mark.parametrize(
    ('R_int', 'raises'),
    [(np.nan, True), (np.inf, True), (0.0, True), (-6.371e6, True), (1e-3, False)],
    ids=['nan', 'inf', 'zero', 'negative', 'small'],
)
def test_a_radius_that_is_not_positive_and_finite_stops_the_solve(R_int, raises):
    """A NaN, infinite, zero or negative R_int raises before the solve and leaves the row;
    a small positive one reaches the solve."""
    out, row = _h_row(R_int=R_int)
    model, before = FakeModel(out), dict(row)
    if not raises:
        _run(_config(), row, model)
        assert model.solves == 1
        return
    with pytest.raises(Exception) as err:
        _run(_config(), row, model)
    assert err.type is ValueError and 'R_int' in str(err.value)
    assert model.solves == 0
    assert row == before


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('error', 'omit', 'raises'),
    [
        (0.5e-9, False, False),
        (-0.5e-9, False, False),
        (2e-9, False, True),
        (-2e-9, False, True),
        (float('nan'), False, True),
        (0.0, True, True),
    ],
    ids=['in-above', 'in-below', 'out-above', 'out-below', 'nan', 'no-dissolved'],
)
def test_the_gravity_mass_check_holds_its_threshold(error, omit, raises):
    """atmodeller's planet mass is the dry interior plus the dissolved mass within 1e-9; a
    NaN mass and a mass without the dissolved species fail."""
    out, row = _h_row()
    model = FakeModel(out, gravity_mass_error=error, omit_dissolved=omit)
    if raises:
        with pytest.raises(RuntimeError, match='gravity mass'):
            _run(_config(), row, model)
    else:
        _run(_config(), row, model)
        assert row['P_surf'] > 0.0


def test_every_element_reservoir_column_is_a_float():
    """An element absent from a phase table is written as 0.0, not the int 0 of an empty sum."""
    T = 2500.0
    out = _h_output(T, _IW(T, 2.0))
    row = _row(T, 0.0, H=element_totals(out)['H'])
    _run(_config(), row, FakeModel(out))
    cols = [
        f'{el}_kg_{r}'
        for el in ('H', 'C', 'N', 'S', 'O')
        for r in ('atm', 'liquid', 'condensed')
    ]
    assert {c: type(row[c]) for c in cols} == dict.fromkeys(cols, float)
    assert row['H_kg_atm'] + row['H_kg_liquid'] == pytest.approx(row['H_kg_total'], rel=1e-12)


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
    row, model = _row(T, H=element_totals(out)['H'] * change.get('budget', 1.0)), FakeModel(out)
    with pytest.raises(RuntimeError, match=match):
        _run(_config(), row, model)
    assert model.solves == 1


@pytest.mark.physics_invariant
@pytest.mark.parametrize('value', [-1e-30, -1.0])
def test_a_negative_written_value_raises(value):
    """No real solve of the sweep wrote a negative value, so any negative output raises."""
    T = 2500.0
    gas = {'H2O': (40.0, 2.0e20), 'H2': (value, 1.0e19), 'O2': (10.0 ** _IW(T, 2.0), 1.0e12)}
    out = solved(gas, melt={'H2O': 5.0e19})
    model = FakeModel(out)
    with pytest.raises(RuntimeError, match=r"not finite and >= 0: \['H2_bar'\]"):
        _run(_config(), _row(T, H=element_totals(out)['H']), model)
    assert model.solves == 1  # the check of the output raised, not the solve


@pytest.mark.physics_invariant
def test_the_own_buffer_switch_is_the_lower_bound_of_the_buffer_warning():
    """The cold warning describes the rows below its lower bound as rows on atmodeller's own
    buffer, so the target must switch from CALLIOPE's to atmodeller's buffer exactly there."""
    lo = BUFFER_T_RANGE_K['sastre27'][0]
    below = float(np.nextafter(lo, 0.0))
    config = _config('user_constant')
    assert _o2_log10_fugacity(config, {}, lo) == pytest.approx(_IW(lo, 2.0), abs=1e-12)
    assert _o2_log10_fugacity(config, {}, below) == pytest.approx(
        _own_iw(below, 2.0), abs=1e-12
    )
    assert abs(_own_iw(below, 2.0) - _IW(below, 2.0)) > 0.01


def _start_config(shift: float = -4.0):
    config = _config('from_O_budget', shift=shift)
    config.planet.elements.O_mode = 'ic_chemistry'
    return config


def test_start_mode_seed_call_solves_at_the_start_offset():
    """from_O_budget with ic_chemistry and no seed: the O2 target is CALLIOPE's IW plus the start
    offset, O joins no mass constraint, and O_kg_total is the O of the solve."""
    T = 3000.0
    out = _h_output(T, _IW(T, -4.0))
    row = _row(T, H=element_totals(out)['H'])
    _, k_spy = _run(_start_config(), row, FakeModel(out))
    constraint = k_spy.call_args.kwargs['activity_constraints']['O2_g']
    assert float(np.log10(constraint.activity)) == pytest.approx(_IW(T, -4.0), abs=1e-12)
    assert set(k_spy.call_args.kwargs['mass_constraints']) == {'H'}
    assert row['O_kg_total'] == pytest.approx(element_totals(out)['O'], rel=1e-12)
    assert row['O_res'] == pytest.approx(0.0, abs=0.0)


def test_start_mode_after_the_seed_constrains_o():
    """With a positive seed the start mode is from_O_budget: O is a mass constraint, no target."""
    T = 3000.0
    out = _h_output(T, _IW(T, -3.7))
    totals = element_totals(out)
    row = _row(T, H=totals['H'], O=totals['O'])
    row['O_kg_seed'] = totals['O']
    assert _o2_log10_fugacity(_start_config(), row, T) is None
    _, k_spy = _run(_start_config(), row, FakeModel(out))
    assert k_spy.call_args.kwargs['activity_constraints'] == {}
    assert set(k_spy.call_args.kwargs['mass_constraints']) == {'H', 'O'}
    assert row['fO2_shift_IW_derived'] == pytest.approx(-3.7, abs=1e-12)
