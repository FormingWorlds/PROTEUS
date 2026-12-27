"""Unit tests for ``proteus.outgas.sulfur_vapour``: S2 to S8 between CALLIOPE and AGNI.

Invariants checked: the pressures of S2, of S3 to S8 and of the other gases add up to the
surface pressure; the sulfur atoms of the split are those of the gas; the true gas has at most as
many moles as the model gas; cooling moves sulfur from S2 to S8 at constant mass.

See also:
- docs/How-to/testing.md
- docs/Explanations/test_framework.md
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('calliope.sulfur')

from calliope.sulfur import allotrope_pressures

from proteus.outgas import sulfur_vapour as sv
from proteus.outgas.calliope import construct_options
from proteus.outgas.fractionated_debit import plan_frozen_debit
from proteus.outgas.wrapper import run_crystallized
from proteus.utils.constants import element_list, gas_list
from proteus.utils.helper import eval_gas_mmw
from tests.outgas._calliope_helpers import _HF_ROW, _element_mode_config

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

HALF = np.arange(2, 9) / 2.0


def _config(on=True, T_floor=700.0, reservoir='outgas'):
    """Config stub with the outgassing setting and the escape reservoir."""
    return SimpleNamespace(
        outgas=SimpleNamespace(
            sulfur_vapour=on, T_floor=T_floor, lid_seal=SimpleNamespace(enabled=False)
        ),
        escape=SimpleNamespace(effective_reservoir=reservoir),
    )


def _solved():
    """A CALLIOPE result at 30 bar of S2 and 1200 K, with its row before ``store_solve``.

    The masses follow from the pressures of an atmosphere of 1e20 mol of gas.
    """
    p_s2, others = 30.0, {'H2O': 40.0, 'SO2': 5.0, 'N2': 1.0}  # [bar]
    allotropes = {s: float(p) for s, p in allotrope_pressures(p_s2, 1200.0).items()}
    p_surf = sum(others.values()) + p_s2 + sum(allotropes.values())
    result = {'P_surf': p_surf}
    for gas, p in {**others, 'S2': p_s2, **allotropes}.items():
        mol = 1e20 * p / p_surf
        half = int(gas[1:]) / 2 if gas in allotropes else 1.0
        kg = mol * half * eval_gas_mmw('S2' if gas in allotropes else gas)
        result |= {f'{gas}_bar': p, f'{gas}_mol_atm': mol, f'{gas}_kg_atm': kg}
        for part, share in (('liquid', 0.0), ('solid', 0.0), ('total', 1.0)):
            result |= {f'{gas}_mol_{part}': share * mol, f'{gas}_kg_{part}': share * kg}
    row = {f'{gas}_bar': 0.0 for gas in gas_list}
    row |= {
        f'{g}_{u}_{part}': 0.0
        for g in gas_list
        for u in ('kg', 'mol')
        for part in ('atm', 'liquid', 'solid', 'total')
    }
    row |= {k: v for k, v in result.items() if not k.startswith(tuple(allotropes))}
    row |= {f'{e}_kg_atm': 0.0 for e in element_list if e not in gas_list}
    kg_atm = [v for k, v in result.items() if k.endswith('_kg_atm')]
    row |= {'M_atm': sum(kg_atm), 'P_vol': p_surf, 'M_vol_atm': sum(kg_atm)}
    row |= {'S_kg_atm': 0.8 * sum(kg_atm), 'H_kg_atm': 0.2 * sum(kg_atm)}
    return result, row


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize(
    'temp, p_pa, x, n, share',
    [
        (900.0, 2e5, 0.58, 0.73751151244588, 0.29529399829613),
        (700.0, 5e4, 0.3, 0.79821659952774, 0.039445105020384),
        (1200.0, 5e6, 0.32, 0.95395982462812, 0.69216655234005),
        (1700.0, 4.3e8, 0.32, 0.92235553124584, 0.50742801268029),
        (900.0, 2e5, 1.0, 0.4274558163885, 0.14898545196187),
    ],
)
def test_split_matches_a_separate_derivation(temp, p_pa, x, n, share):
    """Moles and share of S2 equal those of a derivation with separate code.

    That code solves the constants of Rau et al. (1973) for ln p(S2). Taking atm for bar in the
    constants moves n by more than 1e-5, so the limit of 1e-9 finds it.
    """
    got_n, p_sulfur = sv.split(x, p_pa / 1e5, temp)
    assert got_n == pytest.approx(n, rel=1e-9)
    assert p_sulfur[0] * got_n / (x * p_pa / 1e5) == pytest.approx(share, rel=1e-9)
    wrong_n = sv.split(x, p_pa / 101325.0, temp)[0]
    assert abs(wrong_n / n - 1.0) > 1e-5


@pytest.mark.physics_invariant
def test_split_without_sulfur_or_pressure_is_the_model_gas():
    """A gas without sulfur, or without pressure, keeps its moles and holds no S2.

    A trace of sulfur stays S2: S8 needs 4 molecules of S2 and falls as the cube of its pressure.
    """
    for x, p in ((0.0, 100.0), (0.3, 0.0)):
        n, p_sulfur = sv.split(x, p, 900.0)
        assert n == pytest.approx(1.0, abs=1e-15)
        assert p_sulfur.shape == (7,) and not np.any(p_sulfur)
    n, p_sulfur = sv.split(1e-9, 1.0, 1500.0)
    assert n == pytest.approx(1.0, abs=1e-12)
    assert p_sulfur[0] == pytest.approx(1e-9, rel=1e-4)


@pytest.mark.physics_invariant
def test_cooling_or_compression_moves_sulfur_to_large_molecules():
    """n falls with a lower temperature and with a higher pressure, and stays in (0, 1]."""
    n_cool = [sv.split(0.4, 10.0, t)[0] for t in (2500.0, 1500.0, 1100.0, 900.0, 700.0)]
    n_dense = [sv.split(0.4, p, 1100.0)[0] for p in (1e-3, 1.0, 100.0, 1e4)]
    assert np.all(np.diff(n_cool) < 0.0) and np.all(np.diff(n_dense) < 0.0)
    assert 0.25 < min(n_cool) and max(n_cool) <= 1.0
    # all sulfur as S8: 1 - 0.4 + 0.4 / 4
    assert sv.split(0.4, 1e4, 400.0)[0] == pytest.approx(0.7, abs=5e-3)


@pytest.mark.physics_invariant
def test_store_solve_counts_atoms_in_the_shares_and_molecules_in_the_pressures():
    """The row holds the true pressures, shares of the model moles, and all mass of the sulfur.

    At 1200 K and 30 bar of S2, S3 to S8 hold more than 0.5 bar. Shares that count molecules
    would give a share of S2 below that of its atoms.
    """
    result, row = _solved()
    sv.store_solve(row, result, 1200.0)
    p = np.array(list(allotrope_pressures(30.0, 1200.0).values()))
    p_model = 46.0 + 30.0 + float(np.sum(HALF[1:] * p))
    assert row['S3_S8_bar'] == pytest.approx(float(np.sum(p)), rel=1e-12)
    assert row['S3_S8_bar'] > 0.5
    assert row['S2_bar'] == result['S2_bar']
    assert row['H2O_vmr'] == pytest.approx(40.0 / p_model, rel=1e-12)
    assert row['S2_vmr'] == pytest.approx(1.0 - 46.0 / p_model, rel=1e-12)
    assert row['S2_vmr'] > 1.001 * (30.0 + float(np.sum(p))) / result['P_surf']
    # mass over moles is the molar mass of S2, for the atoms of all its molecules
    assert row['S2_kg_atm'] / row['S2_mol_atm'] == pytest.approx(eval_gas_mmw('S2'), rel=1e-12)
    assert sum(row[f'{g}_kg_atm'] for g in gas_list) == pytest.approx(row['M_atm'], rel=1e-12)


@pytest.mark.physics_invariant
def test_surface_gas_returns_the_solved_state_and_follows_the_temperature():
    """From the composition alone, the solved pressures come back; a colder gas has less S2.

    At constant mass, the pressures add up to the same surface pressure at each temperature.
    """
    result, row = _solved()
    sv.store_solve(row, result, 1200.0)
    before = dict(row)
    sv.set_surface_gas(row, 1200.0)
    for key in ('H2O_bar', 'SO2_bar', 'N2_bar', 'S2_bar', 'S3_S8_bar'):
        assert row[key] == pytest.approx(before[key], rel=1e-9), key
    warm_mmw = row['atm_kg_per_mol']
    assert warm_mmw == pytest.approx(row['M_atm'] / 1e20, rel=1e-9)

    sv.set_surface_gas(row, 900.0)
    assert row['S2_bar'] < 0.8 * before['S2_bar']
    assert row['S3_S8_bar'] > before['S3_S8_bar']
    assert row['H2O_bar'] > before['H2O_bar']
    assert row['atm_kg_per_mol'] > 1.02 * warm_mmw
    total = sum(row[f'{g}_bar'] for g in gas_list) + row['S3_S8_bar']
    assert total == pytest.approx(row['P_surf'], rel=1e-9)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('reservoir, retained', [('outgas', 0.75), ('pxuv', 1.0)])
def test_a_frozen_mantle_reacts_the_sulfur_of_the_gas_that_is_left(reservoir, retained):
    """Escape scales the masses; the pressures and the molar mass follow from what is left.

    A quarter of the atmosphere escapes and the surface is colder than at the solve. Scaling the
    pressures alike would keep the share of S2, which falls here.
    """
    result, row = _solved()
    sv.store_solve(row, result, 1200.0)
    before = dict(row)
    elements = row['S_kg_atm'] + row['H_kg_atm']
    step = {'T_magma': 1000.0, 'esc_rate_total': 1.0, 'esc_step_kg': (1 - retained) * elements}
    row |= step
    run_crystallized(_config(reservoir=reservoir), row, 1.0)
    assert row['P_surf'] == pytest.approx(retained * before['P_surf'], rel=1e-12)
    moles = sum(before[f'{g}_mol_atm'] for g in gas_list) * retained
    assert row['S2_vmr'] == before['S2_vmr']
    assert row['S2_bar'] < 0.95 * retained * before['S2_bar']
    n, p_sulfur = sv.split(before['S2_vmr'], row['P_surf'], 1000.0)
    assert row['S2_bar'] == pytest.approx(p_sulfur[0], rel=1e-9)
    assert row['H2O_bar'] == pytest.approx(row['H2O_vmr'] * row['P_surf'] / n, rel=1e-12)
    assert row['atm_kg_per_mol'] == pytest.approx(row['M_atm'] / (n * moles), rel=1e-9)
    # the setting changes no other count: moles and totals of the planet are those without it
    plain = before | step
    run_crystallized(_config(on=False, reservoir=reservoir), plain, 1.0)
    for key in (k for k in plain if ('_mol_' in k or '_kg_' in k) and k != 'atm_kg_per_mol'):
        assert row[key] == plain[key], key


@pytest.mark.physics_invariant
@pytest.mark.parametrize('reservoir', ['outgas', 'pxuv'])
def test_a_frozen_mantle_resumed_without_the_setting_holds_s2_alone(reservoir):
    """A row of a run with the setting turns into the gas in which all sulfur is S2.

    A quarter of the gas escapes, or half of its sulfur. The mixing ratios count the atoms, so the
    pressures follow from them. Without the change, S3 to S8 would keep their old pressure.
    """
    result, row = _solved()
    sv.store_solve(row, result, 1200.0)
    row |= {'T_magma': 1000.0, 'Time': 5.0, 'P_vol': row['P_surf'], 'P_vap': 0.0}
    row |= {'M_vol_atm': row['M_atm'], 'esc_rate_total': 1.0}
    before = dict(row)
    if reservoir == 'pxuv':
        target = {e: row.get(f'{e}_kg_total', 0.0) for e in element_list}
        plan_frozen_debit(row, target | {'S': target['S'] - 0.5 * before['S2_kg_atm']})
    else:
        row['esc_step_kg'] = 0.25 * (row['S_kg_atm'] + row['H_kg_atm'])
    run_crystallized(_config(on=False, reservoir=reservoir), row, 1.0)
    assert before['S3_S8_bar'] > 0.5 and not row['S3_S8_bar']
    vmr = {g: row[f'{g}_vmr'] for g in gas_list}
    assert vmr['S2'] == before['S2_vmr'] or vmr['S2'] < 0.8 * before['S2_vmr']
    assert (vmr['S2'] < before['S2_vmr']) == (reservoir == 'pxuv')
    assert row['P_surf'] < 0.9 * before['P_surf']
    for g in ('H2O', 'N2', 'S2'):
        assert row[f'{g}_bar'] == pytest.approx(vmr[g] * row['P_surf'], rel=1e-12), g
    model = sum(x * eval_gas_mmw(g) for g, x in vmr.items())
    assert row['atm_kg_per_mol'] == pytest.approx(model, rel=1e-12)


@pytest.mark.physics_invariant
def test_a_frozen_mantle_that_loses_sulfur_atoms_only_reacts_the_rest():
    """Escape that takes half of the sulfur leaves its other gases, and S2 to S8 react again.

    The water keeps its mass. The split is that of the new share at the new surface pressure.
    """
    result, row = _solved()
    sv.store_solve(row, result, 1200.0)
    row |= {'T_magma': 1200.0, 'Time': 5.0, 'P_vol': row['P_surf'], 'P_vap': 0.0}
    row['M_vol_atm'] = row['M_atm']
    before = dict(row)
    target = {e: row.get(f'{e}_kg_total', 0.0) for e in element_list}
    target['S'] -= 0.5 * before['S2_kg_atm']
    plan_frozen_debit(row, target)
    run_crystallized(_config(reservoir='pxuv'), row, 1.0)
    lost = before['S2_kg_atm'] + before['SO2_kg_atm'] - row['S2_kg_atm'] - row['SO2_kg_atm']
    assert lost == pytest.approx(0.5 * before['S2_kg_atm'], rel=0.05)
    assert row['H2O_kg_atm'] == pytest.approx(before['H2O_kg_atm'], rel=1e-9)
    assert row['S2_vmr'] < 0.8 * before['S2_vmr']
    assert row['P_surf'] < 0.9 * before['P_surf']
    n, p_sulfur = sv.split(row['S2_vmr'], row['P_surf'], 1200.0)
    assert row['S2_bar'] == pytest.approx(p_sulfur[0], rel=1e-9)
    assert row['S3_S8_bar'] == pytest.approx(np.sum(p_sulfur[1:]), rel=1e-9)
    assert row['H2O_bar'] == pytest.approx(row['H2O_vmr'] * row['P_surf'] / n, rel=1e-12)
    moles = n * sum(row[f'{g}_mol_atm'] for g in gas_list)
    assert row['atm_kg_per_mol'] == pytest.approx(row['M_atm'] / moles, rel=1e-9)


def test_a_solve_or_a_composition_that_does_not_fit_stops_the_run():
    """Both writers check their row: pressures of another temperature, or shares below 1."""
    result, row = _solved()
    with pytest.raises(RuntimeError, match='pressure of S2'):
        sv.store_solve(dict(row), result, 1150.0)
    sv.store_solve(row, result, 1200.0)
    row['H2O_vmr'] *= 0.9
    with pytest.raises(RuntimeError, match='sum of the mixing ratios'):
        sv.set_surface_gas(row, 1200.0)


def test_a_frozen_mantle_without_the_setting_keeps_the_scaled_pressures():
    """With the setting off, the pressure of S2 scales with the mass and S3 to S8 stay absent."""
    result, row = _solved()
    row |= {'T_magma': 1000.0, 'esc_rate_total': 1.0, 'atm_kg_per_mol': 0.05}
    row['esc_step_kg'] = 0.25 * (row['S_kg_atm'] + row['H_kg_atm'])
    before = dict(row)
    run_crystallized(_config(on=False), row, 1.0)
    assert row['S2_bar'] == pytest.approx(0.75 * before['S2_bar'], rel=1e-12)
    assert row['atm_kg_per_mol'] == before['atm_kg_per_mol']
    assert 'S3_S8_bar' not in row


def test_an_empty_atmosphere_has_no_s3_to_s8():
    """Without pressure, the pressure of S3 to S8 is 0 and nothing else moves."""
    result, row = _solved()
    sv.store_solve(row, result, 1200.0)
    row |= {'P_surf': 0.0} | {f'{g}_vmr': 0.0 for g in gas_list}
    before = dict(row)
    assert before['S3_S8_bar'] > 0.5
    sv.set_surface_gas(row, 900.0)
    assert row == before | {'S3_S8_bar': 0.0}


@pytest.mark.physics_invariant
@pytest.mark.parametrize('x', [1e-3, 1e-7, 1e-10, 1e-14, 1e-301])
def test_a_trace_of_sulfur_keeps_its_split(x):
    """The pressures of a trace have the relative accuracy of those of a sulfur-rich gas.

    At 1500 K and 1e4 bar the pressures of S3 to S8 follow from that of S2 with the constants of
    CALLIOPE. The difference of the pressures of all gases would lose them below 1e-12 bar. A row
    whose S2 is counted as S3 to S8 stops the run, although the sum of its pressures is right.
    """
    row = {f'{g}_{u}': 0.0 for g in gas_list for u in ('bar', 'vmr')}
    row |= {'S2_vmr': x, 'N2_vmr': 1.0 - x, 'P_surf': 1e4}
    sv.set_surface_gas(row, 1500.0)
    large = sum(allotrope_pressures(row['S2_bar'], 1500.0).values())
    assert row['S2_bar'] == pytest.approx(sv.split(x, 1e4, 1500.0)[1][0], rel=1e-9, abs=0.0)
    if x < 1e-300:  # S3 would have a pressure below the smallest float
        assert row['S2_bar'] == pytest.approx(x * 1e4, rel=1e-9, abs=0.0)
        return
    assert row['S3_S8_bar'] == pytest.approx(large, rel=1e-9, abs=0.0)
    assert 0.0 < row['S3_S8_bar'] < row['S2_bar'] * 100.0
    moved = row | {'S2_bar': 0.0, 'S3_S8_bar': row['S3_S8_bar'] + row['S2_bar']}
    with pytest.raises(RuntimeError, match='pressure of S2'):
        sv.check_row(moved, 1500.0)


@pytest.mark.physics_invariant
def test_the_molecules_of_a_column_keep_its_atoms_and_add_up_to_1():
    """The mixing ratios of the molecules add up to 1 at each level and keep S per N.

    A gas of 0.4 S2 and 0.6 N2, given with a sum of 2, at 3 levels: hot and thin, where it is the
    same as before, and 2 colder ones. The mean molar mass is that of the model over ``n``.
    """
    p, temp = np.array([1e-3, 1.0, 100.0]), np.array([2500.0, 900.0, 800.0])
    gas = sv.true_gas({'S2': np.full(3, 0.8), 'N2': np.full(3, 1.2)}, p, temp)
    assert set(gas) == {'N2', *(f'S{k}' for k in range(2, 9))}
    np.testing.assert_allclose(sum(gas.values()), 1.0, rtol=1e-12)
    atoms = sum(k * gas[f'S{k}'] for k in range(2, 9))
    np.testing.assert_allclose(atoms / gas['N2'], 2 * 0.4 / 0.6, rtol=1e-12)
    assert gas['S2'][0] == pytest.approx(0.4, rel=1e-4) and gas['S2'][2] < 0.05
    n = np.array([sv.split(0.4, *level)[0] for level in zip(p, temp)])
    np.testing.assert_allclose(gas['N2'], 0.6 / n, rtol=1e-12)
    plain = {'N2': np.ones(3)}
    assert sv.true_gas(plain, p, temp) is plain  # no sulfur, no change


@pytest.mark.physics_invariant
def test_one_share_or_one_temperature_serves_all_levels_of_a_column():
    """A share or a temperature given once counts at each level, with the split of that level.

    Below 200 K, the levels have the constants of 200 K, as in AGNI. The free energies of the
    molecules at 1 K would put no sulfur in S8, or give no number at all.
    """
    p = np.array([1e-3, 1.0, 100.0])
    gas = sv.true_gas({'S2': 0.4, 'N2': 0.6}, p, 900.0)
    n = np.array([sv.split(0.4, level, 900.0)[0] for level in p])
    np.testing.assert_allclose(gas['N2'], 0.6 / n, rtol=1e-12)
    np.testing.assert_allclose(sum(gas.values()), 1.0, rtol=1e-12)
    cold = sv.true_gas({'S2': 0.4, 'N2': 0.6}, p, [1.0, 150.0, 200.0])
    floor = sv.true_gas({'S2': 0.4, 'N2': 0.6}, p, 200.0)
    for name, x in cold.items():
        np.testing.assert_allclose(x, floor[name], rtol=1e-12, err_msg=name)
    assert np.all(cold['S8'] > 0.13)
    one = sv.true_gas({'S2': 0.4, 'N2': 0.6}, 100.0, 900.0)  # 1 level from 3 numbers
    for name, x in one.items():
        np.testing.assert_allclose(x, gas[name][2:], rtol=1e-12, err_msg=name)


@pytest.mark.parametrize('temp', [0.0, -1.0, -np.inf, np.inf, np.nan])
def test_a_column_with_an_impossible_temperature_stops_the_run(temp):
    """The limit of 200 K holds for cold gas and does not turn 0 K or -1 K into 200 K."""
    gas = {'S2': np.full(2, 0.4), 'N2': np.full(2, 0.6)}
    assert set(sv.true_gas(gas, [1.0, 1.0], [900.0, 1.0])) == {'N2', *sv.SULFUR_GASES}
    with pytest.raises(ValueError, match='No sulfur vapour at'):
        sv.true_gas(gas, [1.0, 1.0], [900.0, temp])


def test_a_column_of_32_bit_numbers_has_the_split_of_64_bit():
    """No sulfur, a trace below the smallest normal 32-bit number, and much sulfur."""
    x = np.array([0.0, 1e-40, 0.4], dtype=np.float32)
    column = np.full(3, 10.0, np.float32), np.full(3, 900.0, np.float32)
    gas = sv.true_gas({'S2': x, 'N2': 1.0 - x}, *column)
    wide = sv.true_gas({'S2': x.astype(float), 'N2': 1.0 - x.astype(float)}, 10.0, 900.0)
    assert gas['S2'][0] == 0.0 and gas['S2'][1] > 0.0
    for name in sv.SULFUR_GASES:
        np.testing.assert_allclose(gas[name], wide[name], rtol=1e-6, err_msg=name)


@pytest.mark.parametrize(
    'key, name',
    [
        ('H2O_bar', 'sum of the pressures'),
        ('H2O_vmr', 'sum of the mixing ratios'),
        ('S2_vmr', 'pressure of S2'),
    ],
)
@pytest.mark.parametrize('value', [1.0 + 3e-6, float('nan')])
def test_an_inconsistent_row_stops_the_run(key, name, value):
    """A miss of 3e-6 in a pressure or a share, or a NaN, raises and names the check."""
    result, row = _solved()
    sv.store_solve(row, result, 1200.0)
    assert sv.check_row(row, 1200.0) is None
    row[key] *= 1.0 + 20.0 * (value - 1.0)
    if key == 'S2_vmr' and np.isnan(value):
        name = 'No sulfur vapour at x = nan'  # the split itself refuses it
    with pytest.raises((RuntimeError, ValueError), match=name) as info:
        sv.check_row(row, 1200.0)
    assert '1200.0 K' in str(info.value)


def test_the_moles_of_the_surface_gas_follow_the_setting_and_the_temperature_floor():
    """n is 1 with the setting off; on, it is that of the outgassing temperature."""
    result, row = _solved()
    sv.store_solve(row, result, 1200.0)
    row['T_magma'] = 500.0
    floor = 900.0
    assert sv.true_per_model(_config(on=False), row) == pytest.approx(1.0, abs=0.0)
    assert sv.outgas_temperature(_config(T_floor=floor), row) == floor
    n = sv.true_per_model(_config(T_floor=floor), row)
    assert n == sv.split(row['S2_vmr'], row['P_surf'], floor)[0]
    assert n < sv.true_per_model(_config(T_floor=1200.0), row) < 1.0
    assert not sv.sulfur_vapour_on(_config(on=False)) and sv.sulfur_vapour_on(_config())


def test_the_setting_reaches_the_input_of_the_outgassing_solve():
    """On, the CALLIOPE input asks for S3 to S8; off, it has no such key and is otherwise equal."""
    config = _element_mode_config({})
    options = {}
    for on in (True, False):
        config.outgas.sulfur_vapour = on
        options[on] = construct_options({}, config, _HF_ROW)
    assert options[True].pop('sulfur_vapour') is True
    assert 'sulfur_vapour' not in options[False]
    assert options[True] == options[False]
