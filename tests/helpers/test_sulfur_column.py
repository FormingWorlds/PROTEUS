"""
Unit tests of the checks in ``tests/helpers/_sulfur_column.py`` on stored numbers, without AGNI.

The nightly tests of the sulfur columns accept a stall of the solver at 1 surface temperature
only. These tests show that each check refuses the fault it names, also in a series that stalls.

See also:
- docs/How-to/testing.md
- docs/Validation/atmos_clim/sulfur_condensation.md
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from helpers import PROTEUS_ROOT

from tests.helpers._sulfur_column import (
    LIMIT,
    P_LAYER,
    ROUND_OFF,
    check_fade,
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
    """The series with its last solve at the iteration limit in all 3 attempts."""
    return solves[:-1] + [solves[-1] | STALL]


def test_the_starts_of_the_series_differ_by_round_off():
    """Each seed gives another start within a relative change of 1e-12; no seed changes nothing."""
    stored = np.array(STORE['fade_column']['tmp_K'])
    starts = [stored.copy() for _ in range(3)]
    for start, seed in zip(starts, (None, 1, 2)):
        shake(start, seed)
    np.testing.assert_array_equal(starts[0], stored)
    for start in starts[1:]:
        change = np.abs(start / stored - 1)
        assert 0.5 * ROUND_OFF < change.max() <= ROUND_OFF * 1.001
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
            solve[key] = np.array(solve[key]) + change * (
                1.0 if key == 'flux' else np.eye(3)[layer]
            )

    return fault


def _set(key, values, layer=1):
    """A fault that sets `key` of the solves from the third on to `values`."""

    def fault(solves):
        for solve, value in zip(solves[2:], values):
            if key == 'flux':
                solve[key] = value
            else:
                solve[key][layer] = value

    return fault


@pytest.mark.parametrize(
    'fault, message',
    [
        (_change('flux', 1.1), 'flux'),
        (_change('tmp', -0.6), 'temperature'),
        (_change('x_S2', 0.011, first=1), 'S2 share'),
        (_change('x_S2', 0.001, layer=2), 'gas below'),
        (_change('x_S2', 0.001, first=0), 'first S2 share'),
        (_set('flux', [14.4, 12.0]), 'slope of the heat loss'),
        (_set('flux', [14.3]), 'slope of the heat loss'),
    ],
    ids=['flux', 'temperature', 'share', 'gas below', 'first share', 'steep', 'rising'],
)
@pytest.mark.parametrize('solved', [11, 7], ids=['complete', 'before a stall'])
def test_a_wrong_number_is_refused(fault, message, solved):
    """Each fault is outside 1 tolerance only, and the check of this tolerance refuses it."""
    solves = _series()[:solved]
    assert check_fade(solves, STORE) == 1
    fault(solves)
    with pytest.raises(AssertionError, match=message):
        check_fade(solves, STORE)


@pytest.mark.parametrize(
    'shares, message',
    [
        ([0.322] * 9, 'cloud in the fade'),
        ([0.29, 0.25, 0.25, 0.18, 0.16, 0.13, 0.11, 0.1, 0.1], 'falling S2 share'),
        ([0.29, 0.25, 0.22, 0.19, 0.18, 0.175, 0.17, 0.1, 0.1], 'last S2 share in the fade'),
    ],
    ids=['no cloud', 'constant', 'too much left'],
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
