"""Real atmodeller 2.1.1 solves of the paths that the fake model in the unit tests cannot check.

Module under test: ``proteus.outgas.atmodeller``. Covered: a cached model moved to a new
state gives the result of a fresh build, the real-gas EOS changes the surface pressure by the
documented amount, and ``from_O_budget`` gives back the buffer offset of a buffered solve.

See ``docs/How-to/testing.md``.
"""

from __future__ import annotations

import pytest

pytest.importorskip('atmodeller')

from proteus.config._outgas import Atmodeller  # noqa: E402
from proteus.outgas.atmodeller import _MODEL_CACHE  # noqa: E402
from proteus.outgas.atmodeller import calc_surface_pressures_atmodeller as _calc  # noqa: E402
from tests.outgas._atmodeller_fake import make_config, make_row  # noqa: E402

pytestmark = [pytest.mark.slow, pytest.mark.timeout(900)]

_BUDGET = {'H': 1.6e20, 'C': 1.0e20, 'N': 4.0e18, 'S': 3.0e20}
_COLUMNS = ('_bar', '_kg_atm', '_kg_liquid', '_kg_condensed')


def _config(source='user_constant', shift=2.0, core_frac=0.55, **fields):
    """Config with the default ``outgas.atmodeller`` settings and ``fields`` changed."""
    config = make_config(source, shift=shift)
    config.outgas.atmodeller = Atmodeller(**fields)
    config.interior_struct.core_frac = core_frac
    return config


def _solve(config, T, phi=1.0, scale=1.0, **budget):
    """Solve one row at ``T`` and melt fraction ``phi``, with M_planet and R_int times ``scale``."""
    row = make_row(T, phi, **budget)
    row['M_planet'] *= scale
    row['R_int'] *= scale ** (1 / 3)
    _calc({'output': '/tmp'}, config, row)
    return row


def test_a_cached_model_moved_to_a_new_state_gives_the_fresh_result():
    """T, melt fraction, planet mass, radius, core mass fraction and budgets all reach a cached model."""
    _MODEL_CACHE.clear()
    budget = _BUDGET | {'H': 0.5 * _BUDGET['H'], 'C': 2.0 * _BUDGET['C']}
    first = _solve(_config(), 2500.0, **_BUDGET)
    cached = _solve(_config(core_frac=0.325), 2000.0, 0.4, 1.5, **budget)
    assert len(_MODEL_CACHE) == 1
    _MODEL_CACHE.clear()
    fresh = _solve(_config(core_frac=0.325), 2000.0, 0.4, 1.5, **budget)
    keys = [k for k in fresh if k.endswith(_COLUMNS) and isinstance(fresh[k], float)]
    assert len(keys) > 40
    assert cached['P_surf'] == pytest.approx(fresh['P_surf'], rel=1e-9)
    assert (
        abs(first['P_surf'] / fresh['P_surf'] - 1.0) > 0.1
    )  # the new state changes the result
    for k in keys:
        assert cached[k] == pytest.approx(fresh[k], rel=1e-9, abs=1e-6), k


@pytest.mark.parametrize(
    ('phi', 'H', 'ratio'),
    [(1.0, 1e22, 1.038), (1.0, 5e22, 1.535), (0.0, 1e22, 0.998), (0.0, 5e22, 1.394)],
)
def test_the_ideal_gas_surface_pressure_against_zhang09_is_the_documented_one(phi, H, ratio):
    """Ideal over zhang09 (H2O, H2, O2) surface pressure, H only, 2500 K, IW+2, core mass fraction 0.325."""
    eos = {f'eos_{sp}': f'{sp}_zhang09' for sp in ('H2O', 'H2', 'O2')}
    ideal = _solve(_config(core_frac=0.325), 2500.0, phi, H=H)
    real = _solve(_config(core_frac=0.325, **eos), 2500.0, phi, H=H)
    assert ideal['P_surf'] / real['P_surf'] == pytest.approx(ratio, abs=0.005)
    assert real['H_kg_atm'] + real['H_kg_liquid'] + real['H_kg_condensed'] == pytest.approx(
        H, rel=1e-9
    )


@pytest.mark.parametrize('T', [1500.0, 2500.0])
def test_from_o_budget_gives_back_the_offset_of_a_buffered_solve(T):
    """The O total of an IW+2 solve, given as the O budget, returns IW+2 and the same atmosphere.

    The inverse config has an offset of 0, so the derived offset cannot come from the config.
    """
    buffered = _solve(_config(), T, **_BUDGET)
    inverse = _solve(
        _config('from_O_budget', shift=0.0), T, O=buffered['O_kg_total'], **_BUDGET
    )
    assert inverse['fO2_shift_IW_derived'] == pytest.approx(2.0, abs=1e-9)
    assert inverse['P_surf'] == pytest.approx(buffered['P_surf'], rel=1e-9)
    assert abs(inverse['O_res']) < 1e-9 * buffered['O_kg_total']
    for sp in ('H2O', 'H2', 'CO2', 'CO', 'CH4', 'S2', 'SO2', 'H2S'):
        assert inverse[f'{sp}_bar'] == pytest.approx(
            buffered[f'{sp}_bar'], rel=1e-6, abs=1e-12
        ), sp
