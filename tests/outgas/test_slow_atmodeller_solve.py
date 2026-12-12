"""Real atmodeller 2.1.1 solves of the paths that the fake model in the unit tests cannot check.

Module under test: ``proteus.outgas.atmodeller``. Covered: a cached model moved to a new
state gives the result of a fresh build, the real-gas EOS changes the surface pressure by the
documented amount, ``from_O_budget`` gives back the buffer offset of a buffered solve, the
melt background of atmodeller is CALLIOPE's melt mass, and a noble gas below the mole floor is
part of the weight of the atmosphere.

See ``docs/How-to/testing.md``.
"""

from __future__ import annotations

import pytest

pytest.importorskip('atmodeller')

from proteus.config._outgas import Atmodeller  # noqa: E402
from proteus.outgas.atmodeller import _MODEL_CACHE  # noqa: E402
from proteus.outgas.atmodeller import calc_surface_pressures_atmodeller as _calc  # noqa: E402
from proteus.utils.constants import vol_list  # noqa: E402
from proteus.utils.helper import eval_gas_mmw  # noqa: E402
from tests.outgas._atmodeller_fake import make_config, make_row  # noqa: E402

pytestmark = [pytest.mark.slow, pytest.mark.timeout(900)]

_BUDGET = {'H': 1.6e20, 'C': 1.0e20, 'N': 4.0e18, 'S': 3.0e20}
_COLUMNS = ('_bar', '_kg_atm', '_kg_liquid', '_kg_condensed')


def _config(source='user_constant', shift=2.0, **fields):
    """Config with the default ``outgas.atmodeller`` settings and ``fields`` changed."""
    config = make_config(source, shift=shift)
    config.outgas.atmodeller = Atmodeller(**fields)
    return config


def _solve(config, T, phi=1.0, scale=1.0, cmf=0.55, **budget):
    """Solve one row at ``T``, melt fraction ``phi`` and core mass fraction ``cmf``, with the
    interior mass times ``scale`` and R_int times ``scale ** (1 / 3)``."""
    row = make_row(T, phi, cmf, **budget)
    for key in ('M_int', 'M_core', 'M_mantle'):
        row[key] *= scale
    row['R_int'] *= scale ** (1 / 3)
    _calc({'output': '/tmp'}, config, row)
    return row


def test_a_cached_model_moved_to_a_new_state_gives_the_fresh_result():
    """T, melt fraction, planet mass, radius, core mass fraction and budgets all reach a cached model."""
    _MODEL_CACHE.clear()
    budget = _BUDGET | {'H': 0.5 * _BUDGET['H'], 'C': 2.0 * _BUDGET['C']}
    first = _solve(_config(), 2500.0, **_BUDGET)
    cached = _solve(_config(), 2000.0, 0.4, 1.5, 0.325, **budget)
    assert len(_MODEL_CACHE) == 1
    _MODEL_CACHE.clear()
    fresh = _solve(_config(), 2000.0, 0.4, 1.5, 0.325, **budget)
    keys = [k for k in fresh if k.endswith(_COLUMNS) and isinstance(fresh[k], float)]
    assert len(keys) > 40
    assert cached['P_surf'] == pytest.approx(fresh['P_surf'], rel=1e-9)
    assert (
        abs(first['P_surf'] / fresh['P_surf'] - 1.0) > 0.1
    )  # the new state changes the result
    for k in keys:
        assert cached[k] == pytest.approx(fresh[k], rel=1e-9, abs=1e-6), k


@pytest.mark.parametrize(('H', 'ratio'), [(1e22, 1.038), (5e22, 1.535)])
def test_the_ideal_gas_surface_pressure_against_zhang09_is_the_documented_one(H, ratio):
    """Ideal over zhang09 (H2O, H2, O2) surface pressure over a fully molten mantle, H only, 2500 K, IW+2."""
    eos = {f'eos_{sp}': f'{sp}_zhang09' for sp in ('H2O', 'H2', 'O2')}
    ideal = _solve(_config(), 2500.0, cmf=0.325, H=H)
    real = _solve(_config(**eos), 2500.0, cmf=0.325, H=H)
    assert ideal['P_surf'] / real['P_surf'] == pytest.approx(ratio, abs=0.005)
    assert real['H_kg_atm'] + real['H_kg_liquid'] + real['H_kg_condensed'] == pytest.approx(
        H, rel=1e-9
    )


@pytest.mark.parametrize(('T', 'gap'), [(900.0, -0.0508), (1500.0, 0.0), (2500.0, 0.0)])
def test_from_o_budget_gives_back_the_offset_of_a_buffered_solve(T, gap):
    """The O total of an IW+2 solve, given as the O budget, returns its offset and the same atmosphere.

    Both rows give the offset from CALLIOPE's buffer: below 1000 K the IW+2 target is on
    atmodeller's own buffer, which lies lower. The inverse config has an offset of 0, so the
    derived offset cannot come from the config.
    """
    from atmodeller import IronWustiteBuffer
    from calliope.oxygen_fugacity import OxygenFugacity

    offset = float(IronWustiteBuffer(2.0).log10_fugacity(T, 1.0)) - OxygenFugacity(
        'hirschmann'
    )(T, 0.0)
    config, inverse_config = _config(), _config('from_O_budget', shift=0.0)
    config.outgas.T_floor = inverse_config.outgas.T_floor = 700.0
    buffered = make_row(T, **_BUDGET) | {
        'fO2_shift_IW_derived': 2.0
    }  # seeded as run_outgassing does
    _calc({'output': '/tmp'}, config, buffered)
    inverse = make_row(T, O=buffered['O_kg_total'], **_BUDGET)
    _calc({'output': '/tmp'}, inverse_config, inverse)
    assert offset - 2.0 == pytest.approx(gap, abs=5e-4)  # column minus the configured offset
    assert buffered['fO2_shift_IW_derived'] == pytest.approx(offset, abs=1e-6)
    assert inverse['fO2_shift_IW_derived'] == pytest.approx(offset, abs=1e-9)
    assert inverse['P_surf'] == pytest.approx(buffered['P_surf'], rel=1e-9)
    assert abs(inverse['O_res']) < 1e-9 * buffered['O_kg_total']
    for sp in ('H2O', 'H2', 'CO2', 'CO', 'CH4', 'S2', 'SO2', 'H2S'):
        assert inverse[f'{sp}_bar'] == pytest.approx(
            buffered[f'{sp}_bar'], rel=1e-6, abs=1e-12
        ), sp


@pytest.mark.physics_invariant
def test_the_molar_columns_of_a_real_solve_use_the_molar_mass_of_each_gas():
    """kg over mol of each gas in the atmosphere and the melt is its molar mass, and
    atm_kg_per_mol is the vmr-weighted molar mass, to the 1.5e-4 of the atomic masses of
    the 2 codes (S2); a g/mol or per-basis error is off by >= 2x."""
    row = _solve(_config(), 2500.0, 0.5, **_BUDGET)
    gases = [sp for sp in vol_list if row[f'{sp}_mol_atm'] > 0]
    assert len(gases) >= 8
    assert sum(row[f'{sp}_vmr'] for sp in vol_list) == pytest.approx(1.0, abs=1e-12)
    mmw = sum(row[f'{sp}_vmr'] * eval_gas_mmw(sp) for sp in vol_list)
    assert row['atm_kg_per_mol'] == pytest.approx(mmw, rel=3e-4)
    for sp in gases:
        assert row[f'{sp}_kg_atm'] / row[f'{sp}_mol_atm'] == pytest.approx(
            eval_gas_mmw(sp), rel=3e-4
        ), sp
    melt = [sp for sp in gases if row[f'{sp}_mol_liquid'] > 0]
    assert len(melt) >= 4
    for sp in melt:
        assert row[f'{sp}_kg_liquid'] / row[f'{sp}_mol_liquid'] == pytest.approx(
            eval_gas_mmw(sp), rel=3e-4
        ), sp


@pytest.mark.physics_invariant
@pytest.mark.parametrize('phi', [1.0, 0.4])
def test_the_melt_background_of_atmodeller_is_the_melt_mass_of_calliope(phi, monkeypatch):
    """With a dry mantle the background melt mass of the solve is ``M_mantle * Phi_global``, the
    melt mass CALLIOPE dissolves into, within relative 1e-12 (core fraction 0.325 of the row,
    0.55 in the config)."""
    import numpy as np

    from proteus.outgas import atmodeller as wrapper

    seen = []
    to_dict = wrapper._TO_DICT
    monkeypatch.setattr(wrapper, '_TO_DICT', lambda o: seen.append(to_dict(o)) or seen[-1])
    row = make_row(2500.0, phi, cmf=0.325, H=1e22)
    config = _config()
    config.interior_struct.core_frac = 0.55
    _calc({'output': '/tmp'}, config, row)
    background = float(np.ravel(seen[-1]['silicate_melt']['phase']['background_mass'])[0])
    assert background == pytest.approx(row['M_mantle'] * phi, rel=1e-12)
    assert abs(background / ((1.0 - 0.55) * row['M_int'] * phi) - 1.0) > 0.1  # not the config


@pytest.mark.physics_invariant
def test_a_noble_rest_over_an_o2_only_atmosphere_is_part_of_its_weight():
    """3 kg He (750 mol, below the mole floor) over the O2-only atmosphere at 1200 K and IW: the
    vmrs sum to 1 and P_surf is the weight of the whole gas over the mass below."""
    import numpy as np
    from scipy.constants import gravitational_constant as G

    from proteus.utils.constants import gas_list

    he = 3.0
    row = _solve(_config(shift=0.0), 1200.0, He=he)
    M_atm = sum(row.get(f'{s}_kg_atm', 0.0) for s in gas_list)
    M_below = row['M_int'] + sum(row.get(f'{s}_kg_liquid', 0.0) for s in gas_list)
    weight = M_atm * G * M_below / (4.0 * np.pi * row['R_int'] ** 4) / 1e5
    assert row['He_kg_atm'] == he
    assert row['He_vmr'] > 1e-3  # the rest is not negligible in this atmosphere
    assert sum(row.get(f'{s}_vmr', 0.0) for s in gas_list) == pytest.approx(
        1.0, rel=1e-12, abs=0.0
    )
    assert row['P_surf'] == pytest.approx(weight, rel=1e-9, abs=0.0)
