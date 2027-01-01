"""
Unit tests of the checks in ``tests/helpers/_sulfur_column.py`` on stored numbers, without AGNI.

The nightly tests of the sulfur columns accept a stall of the solver at 1 surface temperature
only. These tests show which faults the checks refuse, also in a series that stalls.

See also:
- docs/How-to/testing.md
- docs/Validation/atmos_clim/sulfur_condensation.md
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from helpers import PROTEUS_ROOT
from scipy.constants import R
from scipy.integrate import cumulative_trapezoid

from proteus.utils.helper import eval_gas_mmw
from tests.helpers._sulfur_column import (
    LIMIT,
    P_LAYER,
    T_CRIT,
    THIN_HEAT,
    check_fade,
    check_fade_series,
    check_same_column,
    converged,
    escape_rate,
    shake,
    stalled_starts,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

STORE = json.loads(
    (PROTEUS_ROOT / 'tests' / 'data' / 'atmos_clim' / 's2_columns.json').read_text()
)
SURFACES = STORE['fade_T_surf']
STALL = {'ok': False, 'attempts': [LIMIT] * 3}


def _series():
    """The complete fade series with the stored results, on 3 layers."""
    rec, deep = STORE['fade_result'], STORE['end_row']['S2_vmr']
    return [
        {
            'ok': True,
            'attempts': ['succeeded'],
            'flux': flux,
            'p': np.array([345e5, P_LAYER, 1265e5]),
            'tmp': np.array([1000.0, tmp, 1400.0]),
            'x_S2': np.array([0.01, share if n else deep, deep]),
        }
        for n, (flux, tmp, share) in enumerate(
            zip(rec['flux'], rec['layer_tmp'], rec['layer_S2'])
        )
    ]


def _stall(solves):
    """The series with its last solve at the iteration limit in all 3 attempts, 5 W m-2 off."""
    return solves[:-1] + [solves[-1] | STALL | {'flux': solves[-1]['flux'] + 5.0}]


def test_the_starts_of_the_series_differ_by_round_off():
    """Each seed gives another start within a relative change of 1e-12; no seed changes nothing."""
    stored = np.array(STORE['fade_column']['tmp_K'])
    starts = [stored.copy() for _ in range(3)]
    for start, seed in zip(starts, (None, 1, 2)):
        shake(start, seed)
    np.testing.assert_array_equal(starts[0], stored)
    for start in starts[1:]:
        change = np.abs(start / stored - 1)
        assert 5e-13 < change.max() <= 1.001e-12
    assert np.any(starts[1] != starts[2])


def test_a_stall_at_1418_K_is_named_and_the_rest_is_checked():
    """A stall at the 8th surface is counted for its start; the 7 solves before it pass."""
    whole = _series()
    stall = _stall(whole[:8])
    assert SURFACES.index(1418.0) == 7
    assert stalled_starts([whole] * 3, SURFACES) == []
    assert stalled_starts([stall, whole, stall], SURFACES) == [0, 2]
    assert check_fade(whole, STORE) == 1
    assert check_fade(stall[:-1], STORE) == 1


@pytest.mark.parametrize(
    'end, message',
    [
        (lambda whole: _stall(whole[:7]), 'start 1 stalls at 1422.0 K'),
        (lambda whole: _stall(whole[:9]), 'start 1 stalls at 1414.0 K'),
        (lambda whole: whole[:10], 'start 1 ends early'),
        (lambda whole: _stall(whole[:8]) + whole[8:], 'solve after a stall'),
        (
            lambda whole: whole[:7] + [whole[7] | STALL | {'attempts': ['unparsed'] * 3}],
            'attempts',
        ),
    ],
    ids=['warmer surface', 'colder surface', 'too short', 'goes on', 'another error'],
)
def test_no_other_end_of_a_series_is_accepted(end, message):
    """2 complete starts do not hide another end of the third."""
    whole = _series()
    with pytest.raises(AssertionError, match=message):
        stalled_starts([whole, end(whole), whole], SURFACES)
    with pytest.raises(AssertionError, match='all starts stall at 1418.0 K'):
        stalled_starts([_stall(whole[:8])] * 3, SURFACES)


def _change(key, change, first=0, layer=1):
    """A fault that adds `change` to `key` of each solve from the index `first` on."""

    def fault(solves):
        for solve in solves[first:]:
            if key == 'flux':
                solve[key] += change
            else:
                solve[key][layer] += change

    return fault


def _set(key, values):
    """A fault that sets `key` of the solves from the third on to `values`, in the layer that
    condenses."""

    def fault(solves):
        for solve, value in zip(solves[2:], values):
            solve[key][1] = value

    return fault


def _steep(solves):
    """A fault that makes the heat loss fall by 0.27 W m-2 per K at the first step, not 0.12."""
    solves[0]['flux'] += 0.6


def _rise(solves):
    """A fault that makes the last solve lose 0.03 W m-2 more than the one before it."""
    solves[-1]['flux'] = solves[-2]['flux'] + 0.03


@pytest.mark.parametrize(
    'fault, message',
    [
        (_change('flux', 1.1), 'flux'),
        (_change('tmp', -0.6), 'temperature'),
        (_change('x_S2', 0.011, first=1), 'S2 share'),
        (_change('x_S2', 5e-7, layer=2), 'gas below'),
        (_change('x_S2', 5e-7, first=0), 'first S2 share'),
        (_steep, 'slope of the heat loss'),
        (_rise, 'slope of the heat loss'),
    ],
    ids=['flux', 'temperature', 'share', 'gas below', 'first share', 'steep', 'rising'],
)
@pytest.mark.parametrize('solved', [11, 7], ids=['complete', 'before a stall'])
def test_a_wrong_number_is_refused(fault, message, solved):
    """The check that a fault names refuses it, in a complete series and before a stall."""
    solves = _series()[:solved]
    assert check_fade(solves, STORE) == 1
    fault(solves)
    with pytest.raises(AssertionError, match=message):
        check_fade(solves, STORE)


@pytest.mark.parametrize(
    'shares, message',
    [
        ([0.322] * 9, 'cloud in the fade'),
        ([0.322] * 3 + [0.25, 0.2, 0.15, 0.12, 0.1, 0.1], 'cloud in the fade'),
        ([0.29, 0.25, 0.25, 0.18, 0.16, 0.13, 0.11, 0.1, 0.1], 'falling S2 share'),
        ([0.29, 0.25, 0.22, 0.19, 0.18, 0.175, 0.17, 0.1, 0.1], 'last S2 share in the fade'),
    ],
    ids=['no cloud', '4 layers', 'constant', 'too much left'],
)
def test_the_shape_of_the_fade_is_checked_apart_from_the_stored_values(shares, message):
    """With the wrong S2 shares also in the store, the checks of the shape still refuse them."""
    solves = _series()
    _set('x_S2', shares)(solves)
    result = STORE['fade_result'] | {'layer_S2': [solve['x_S2'][1] for solve in solves]}
    with pytest.raises(AssertionError, match=message):
        check_fade(solves, STORE | {'fade_result': result})
    with pytest.raises(AssertionError, match='S2 share'):
        check_fade(solves, STORE)


def test_a_layer_above_1313_K_is_no_cloud_of_the_fade():
    """S2 lost from a layer hotter than its critical temperature does not count as a cloud."""
    solves = _series()
    _set('tmp', [T_CRIT + 1] * 7)(solves)
    result = STORE['fade_result'] | {'layer_tmp': [solve['tmp'][1] for solve in solves]}
    with pytest.raises(AssertionError, match='cloud in the fade'):
        check_fade(solves, STORE | {'fade_result': result})
    with pytest.raises(AssertionError, match='temperature'):
        check_fade(solves, STORE)


def test_the_starts_are_compared_at_each_surface_with_a_solution():
    """After 1 start stalls, the 2 complete ones must still agree up to the last surface."""
    whole, stall, low, high = _series(), _stall(_series()[:8]), _series(), _series()
    assert check_fade_series([whole, stall, whole], STORE) == [1]
    low[-1]['flux'] -= 0.45
    high[-2]['flux'] += 0.25
    high[-1]['flux'] += 0.47
    assert check_fade_series([stall, low, high], STORE) == [0]
    low[-1]['flux'] -= 0.1
    assert check_fade(low, STORE) == check_fade(high, STORE) == 1
    with pytest.raises(AssertionError, match='heat loss of the starts at solve 11'):
        check_fade_series([stall, low, high], STORE)


def test_a_start_that_stalls_is_checked_up_to_its_stall():
    """Its solutions must agree with the stored values, and with those of the other starts."""
    whole, stall = _series(), _stall(_series()[:8])
    for solve in whole:
        solve['flux'] += 0.55
    assert check_fade_series([whole, _series()], STORE) == []
    for solve in stall:
        solve['flux'] -= 0.55
    with pytest.raises(AssertionError, match='heat loss of the starts at solve 1$'):
        check_fade_series([whole, stall], STORE)
    stall[3]['x_S2'][2] += 0.001
    with pytest.raises(AssertionError, match='gas below'):
        check_fade_series([whole, stall], STORE)


def test_the_far_start_differs_from_the_series_in_the_top_layers():
    """Below 5 Pa it is between 17 K colder and 44 K hotter; elsewhere it differs by under 4 K."""
    far, end = (np.array(STORE[f'{case}_column']['tmp_K']) for case in ('far', 'end'))
    top = np.array(STORE['far_column']['p_Pa']) < 5
    np.testing.assert_allclose(
        STORE['far_column']['p_Pa'], STORE['end_column']['p_Pa'], rtol=1e-6
    )
    assert np.round([(far - end)[top].min(), (far - end)[top].max()]).tolist() == [-17, 44]
    assert np.abs(far - end)[~top].max() < 4


def _solved(change=0.0, layers=slice(None), **values):
    """A solve with the stored profile of 'end_column': `change` [K] on top in `layers`, heights
    in hydrostatic balance, S2 only where `p` >= 10 Pa, no heat exchange in a layer, and `values`
    in place of its own."""
    p, tmp = (np.array(STORE['end_column'][key]) for key in ('p_Pa', 'tmp_K'))
    tmp[layers] += change
    row = STORE['end_row']
    vmr = {key[:-4]: np.full(len(p), x) for key, x in row.items() if key.endswith('_vmr')}
    vmr['S2'][p < 10] = 0.0
    total = sum(vmr.values())
    vmr = {gas: x / total for gas, x in vmr.items()}
    molar_mass = sum(x * eval_gas_mmw(gas) for gas, x in vmr.items())
    scale_height = R * tmp / (molar_mass * row['gravity'])  # [m]
    depth = cumulative_trapezoid(scale_height, np.log(p), initial=0.0)  # [m] from the top
    solve = {'p': p, 'r': row['R_int'] + depth[-1] - depth, 'tmp': tmp, 'vmr': vmr}
    return solve | {'flux': 22.6, 'flux_dif': np.zeros(len(p))} | values


def test_each_layer_that_carries_heat_must_have_the_same_temperature():
    """5 K, or 0.6 K, in any single layer at 10 Pa or more is refused, and 0.4 K passes."""
    base = _solved()
    deep = np.flatnonzero(base['p'] >= 10)
    assert len(deep) == 29
    for change in (5.0, -5.0, 0.6):
        for i in deep:
            with pytest.raises(AssertionError, match='layer that carries heat'):
                check_same_column(base, _solved(change, i))
    check_same_column(base, _solved(0.4, deep))


def test_a_thin_layer_can_have_another_temperature_while_heat_and_escape_agree():
    """Changes of 31.2 K at 0.03 Pa, or of 3 K or 10 km in all layers below 10 Pa, pass. Thin
    layers 80 K colder, also at the same radii, or 15 km higher, or with S2 that did not rain out,
    change the escape rate by more than 1 %."""
    base = _solved()
    thin = base['p'] < 10
    assert np.sum(thin) == 21
    for change, layers in ((31.2, 12), (-31.2, 12), (3.0, thin), (-3.0, thin)):
        check_same_column(base, _solved(change, layers))
    check_same_column(base, _solved(r=base['r'] + 10e3 * thin))
    wet = {gas: np.full(50, x[-1]) for gas, x in base['vmr'].items()}
    cold = _solved(-80.0, thin)
    high = _solved(r=base['r'] + 15e3 * thin)
    for other in (cold, cold | {'r': base['r']}, base | {'vmr': wet}, high):
        with pytest.raises(AssertionError, match='escape rate'):
            check_same_column(base, other)
        with pytest.raises(AssertionError, match='escape rate'):
            check_same_column(other, base)


def test_the_thin_layers_exchange_less_than_0_1_percent_of_the_heat_loss():
    """The limit is 0.0226 W m-2 for the sum over the thin layers without regard to the sign, in
    each of the 2 solves. A deeper layer does not count."""
    base, layer = _solved(), np.eye(50)
    assert THIN_HEAT * base['flux'] == pytest.approx(0.0226)
    for heat in (0.011 * (layer[13] - layer[20]), 0.1 * layer[21]):
        check_same_column(base, _solved(flux_dif=heat))
    unknown = np.where(layer[5], np.nan, 0.0)
    for heat in (0.012 * (layer[13] - layer[20]), -0.023 * layer[0], unknown):
        for pair in ((base, _solved(flux_dif=heat)), (_solved(flux_dif=heat), base)):
            with pytest.raises(AssertionError, match='heat of the thin layers'):
                check_same_column(*pair)


def test_the_heat_loss_and_the_pressure_of_the_layers_must_agree():
    """Net fluxes 0.9 W m-2 apart pass. 1.1 W m-2, or 1 layer at another pressure, is refused."""
    base = _solved()
    for change in (1.0, -1.0):
        check_same_column(base, _solved(flux=22.6 + 0.9 * change))
        with pytest.raises(AssertionError, match='heat loss'):
            check_same_column(base, _solved(flux=22.6 + 1.1 * change))
    other = _solved()
    other['p'][30] *= 1 + 2e-6
    with pytest.raises(AssertionError, match='pressure'):
        check_same_column(base, other)


def test_the_escape_rate_is_that_of_a_wind(monkeypatch):
    """The planet loses more than 1e5 kg s-1 at 100 W m-2 and has no wind at 0.1 W m-2."""
    assert 1e5 < escape_rate(_solved()) < 1e9
    folded = _solved()
    folded['r'][3] = folded['r'][4]
    with pytest.raises(AssertionError, match='a layer that escape cannot read'):
        escape_rate(folded)
    monkeypatch.setattr('tests.helpers._sulfur_column.XUV', 0.1)
    with pytest.raises(AssertionError, match='no wind'):
        escape_rate(_solved())


def test_the_layer_is_found_by_its_pressure():
    """The check follows the layer at 661 bar, also when the column has 1 more layer on top."""
    solves = _series()
    for solve in solves:
        for key, top in (('p', 180e5), ('tmp', 900.0), ('x_S2', 0.001)):
            solve[key] = np.append(top, solve[key])
    assert check_fade(solves, STORE) == 2
    assert check_fade(solves[:7], STORE) == 2


def test_a_drift_inside_the_tolerance_passes_with_and_without_a_stall():
    """The S2 share can be 0.009 above its stored value in a complete series and before a stall."""
    solves = _series()
    _change('x_S2', 0.009, first=2)(solves)
    assert check_fade(solves, STORE) == 1
    assert check_fade(solves[:7], STORE) == 1
    assert solves[6]['x_S2'][1] > 0.5 * STORE['end_row']['S2_vmr']


def test_the_layer_of_the_fade_must_be_the_one_that_passes_1263_K():
    """A second layer that passes 1263 K between the first and last solve is refused."""
    solves = _series()
    solves[-1]['tmp'][2] = 1262.0
    with pytest.raises(AssertionError):
        check_fade(solves, STORE)
    assert check_fade(solves[:-1], STORE) == 1


INVALID = {
    'error before success': {'ok': True, 'attempts': ['unparsed', 'succeeded']},
    'success without an attempt': {'ok': True, 'attempts': []},
    'success after 3 limits only': {'ok': True},
    'success on attempt 4': {'ok': True, 'attempts': [LIMIT] * 3 + ['succeeded']},
    'error between 2 limits': {'attempts': [LIMIT, 'nan_flux', LIMIT]},
    'only 2 limits': {'attempts': [LIMIT] * 2},
    'infinite temperature': {'tmp': np.array([np.inf])},
    'zero temperature': {'tmp': np.array([0.0])},
    'undefined flux': {'flux': np.nan},
}


@pytest.mark.parametrize('invalid', INVALID.values(), ids=INVALID)
def test_the_column_check_separates_a_stall_from_an_error(invalid):
    """Only 3 attempts at the iteration limit, with a finite state, count as a stall."""
    stall = {'ok': False, 'attempts': [LIMIT] * 3, 'tmp': np.array([T_CRIT]), 'flux': 22.6}
    assert not converged(stall)
    for limits in range(3):
        assert converged(stall | {'ok': True, 'attempts': [LIMIT] * limits + ['succeeded']})
    with pytest.raises(AssertionError):
        converged(stall | invalid)
