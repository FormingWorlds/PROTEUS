"""Unit tests for proteus.utils.melt_viscosity: the melt viscosity of the run.

The option ``interior_energetics.melt_viscosity`` selects the constant ``melt_log10visc`` or the
law of Aragog for liquid MgSiO3, at the temperature [K] and the pressure [Pa] of the melt.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from proteus.utils.melt_viscosity import (
    mean_melt_viscosity,
    melt_viscosity,
    melt_viscosity_change,
    melt_viscosity_reach,
)

pytest.importorskip('aragog.rheology_melt')

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]


def _config(mode, log10visc=2.0, module='aragog'):
    """The config fields that the melt viscosity reads."""
    fields = {'module': module, 'melt_viscosity': mode, 'melt_log10visc': log10visc}
    return SimpleNamespace(interior_energetics=SimpleNamespace(**fields))


@pytest.mark.parametrize('log10visc', [-6.0, -1.7, 2, 30.0])
def test_the_constant_is_the_configured_value_at_any_state(log10visc):
    """The constant is 10**melt_log10visc to the last bit, 1 number whatever the state."""
    config = _config('constant', log10visc)
    for state in ((2000.0, 0.0), (np.full(5, 3000.0), np.full(5, 1e11)), (math.nan, None)):
        value = melt_viscosity(config, *state)
        assert isinstance(value, float) and value == 10.0 ** float(log10visc)
    assert mean_melt_viscosity(config, None, None, None) == 10.0 ** float(log10visc)


@pytest.mark.physics_invariant
def test_the_law_takes_kelvin_and_pascal():
    """5 states of the law [K, Pa] have the viscosity [Pa s] that a separate evaluation of its
    formula gives, to 5 digits. A pressure in bar in place of Pa changes the deep ones."""
    T = np.array([2000.0, 2500.0, 3834.0, 5944.0, 10000.0])
    P = np.array([0.0, 0.0, 25e9, 135e9, 1000e9])
    expected = [0.17920, 0.021152, 0.0076010, 0.013666, 0.032451]
    config = _config('mgsio3')
    np.testing.assert_allclose(melt_viscosity(config, T, P), expected, rtol=5e-5)
    assert melt_viscosity(config, 2000.0, 0.0) == pytest.approx(expected[0], rel=5e-5)
    bar = melt_viscosity(config, T, P * 1e-5)
    assert np.all(np.abs(bar[2:] / expected[2:] - 1.0) > 0.1)


@pytest.mark.parametrize(
    'state',
    [
        (math.nan, 0.0),
        (2000.0, math.nan),
        ([2e3, math.nan], 0.0),
        (0.0, 0.0),
        (-500.0, 0.0),
        (math.inf, 0.0),
        ([2e3, 0.0], [0.0, 1e9]),
        (2000.0, math.inf),
        (2000.0, -math.inf),
    ],
)
def test_a_state_without_a_viscosity_stops_the_run(state):
    """A temperature that is not finite and above 0 K, or a pressure that is not finite, gives no
    viscosity, so the call raises with the state in its message; finite numbers pass. The law
    itself holds its value below 1400 K, so 0 K, an array that nobody filled, would pass it."""
    with pytest.raises(RuntimeError, match='no viscosity'):
        melt_viscosity(_config('mgsio3'), *map(np.asarray, state))
    assert melt_viscosity(_config('mgsio3'), np.asarray(2e3), np.asarray(0.0)) > 0.0


@pytest.mark.physics_invariant
def test_the_law_is_positive_and_falls_with_temperature():
    """Property: at 0 to 5000 GPa and 300 to 50,000 K the viscosity is finite and above 0, and
    a hotter melt is never more viscous."""
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')

    @hypothesis.settings(max_examples=300, deadline=None)
    @hypothesis.given(
        T=st.floats(300.0, 5e4), hotter=st.floats(0.0, 5e4), P=st.floats(-1e9, 5e12)
    )
    @hypothesis.example(1000.0, 0.0, 0.0)
    def check(T, hotter, P):
        cold = melt_viscosity(_config('mgsio3'), T, P)
        assert 0.0 < cold < math.inf
        assert melt_viscosity(_config('mgsio3'), T + hotter, P) <= cold

    check()


def test_the_reach_of_the_law_ends_where_its_value_is_held():
    """A melt at 1401 K comes after 1 K to the temperature below which the law has no slope. A colder
    melt is past it, and a constant has none."""
    law = _config('mgsio3')
    reach = melt_viscosity_reach(law, 1401.0)
    assert reach == pytest.approx(1.0, abs=1e-9)
    assert melt_viscosity_change(law, 1401.0 - reach + 0.01, 1e5) < -0.02
    assert melt_viscosity_change(law, 1401.0 - reach - 0.01, 1e5) == 0.0
    assert melt_viscosity_reach(law, 1400.0) == melt_viscosity_reach(law, 1399.0) == math.inf
    assert melt_viscosity_reach(_config('constant'), 1401.0) == math.inf


@pytest.mark.physics_invariant
def test_the_mean_over_the_melt_is_geometric_and_weighted_by_its_mass():
    """1 kg of melt at 0.17920 Pa s and 3 kg at 0.021152 Pa s have the mean
    exp((ln a + 3 ln b) / 4) = 0.036087 Pa s; a node without melt does not count, and the
    arithmetic mean, 0.0607 Pa s, is out."""
    T, P = np.array([2000.0, 2500.0, 1500.0]), np.zeros(3)
    config = _config('mgsio3', log10visc=1.0)
    mean = mean_melt_viscosity(config, T, P, np.array([1.0, 3.0, 0.0]))
    assert mean == pytest.approx((0.17920 * 0.021152**3) ** 0.25, rel=1e-4)
    assert abs(mean - 0.0607) > 0.02


@pytest.mark.parametrize('mode', ['constant', 'mgsio3'])
def test_the_mean_without_melt_or_without_a_mantle_profile_is_the_constant(mode):
    """A mantle without melt has no mean, and only Aragog has a temperature and a pressure for
    each cell, so both cases keep 10**melt_log10visc, to the last bit."""
    T, P, melt = np.array([2000.0, 2500.0]), np.zeros(2), np.array([1.0, 3.0])
    solid = mean_melt_viscosity(_config(mode, 1.3), T, P, np.zeros(2))
    dummy = mean_melt_viscosity(_config(mode, 1.3, module='dummy'), T, P, melt)
    assert (solid, dummy) == (10.0**1.3, 10.0**1.3)
    aragog = mean_melt_viscosity(_config(mode, 1.3), T, P, melt)
    assert (aragog == 10.0**1.3) is (mode == 'constant')


@pytest.mark.parametrize(
    'melt', [[1.0, math.nan], [math.nan] * 2, [math.inf, 1.0], [1.0, -1.0], [1.0, -0.99]]
)
def test_a_melt_mass_that_is_no_mass_stops_the_run(melt):
    """A melt mass that is negative or not finite raises; as a weight it would give a NaN, or a
    mean far outside the viscosities of the cells."""
    T, P = np.array([2000.0, 2500.0]), np.zeros(2)
    with pytest.raises(RuntimeError, match='melt mass'):
        mean_melt_viscosity(_config('mgsio3'), T, P, np.array(melt))
    assert 0.02 < mean_melt_viscosity(_config('mgsio3'), T, P, np.array([1.0, 0.0])) < 0.2


@pytest.mark.physics_invariant
@pytest.mark.parametrize('scale', [1e308, np.nextafter(0.0, 1.0)])
def test_mass_units_do_not_change_the_geometric_mean(scale):
    """Even when the sum overflows, equal weights give the square root of the product."""
    config = _config('mgsio3')
    T, P = np.array([2000.0, 2500.0]), np.zeros(2)
    mean = mean_melt_viscosity(config, T, P, np.full(2, scale))
    assert math.isfinite(mean)
    assert mean == pytest.approx(math.sqrt(0.17920 * 0.021152), rel=5e-5)


def test_an_empty_profile_does_not_hide_an_invalid_state():
    """A cell with no melt still needs a finite state. An empty array cannot mask NaN."""
    config = _config('mgsio3')
    with pytest.raises(RuntimeError, match='no viscosity'):
        melt_viscosity(config, np.nan, np.empty(0))
    with pytest.raises(RuntimeError, match='no viscosity'):
        mean_melt_viscosity(config, np.array([0.0]), np.zeros(1), np.zeros(1))


@pytest.mark.parametrize('log_eta', [-400.0, 400.0, np.nan])
def test_the_law_must_return_a_finite_positive_viscosity(monkeypatch, log_eta):
    """An invalid log viscosity in a single cell must stop the calculation."""
    from aragog.rheology_melt import MELT_VISCOSITY_LAWS

    def invalid(temperature, pressure):
        """Return log10 of a viscosity [Pa s] for each cell."""
        return np.array([0.0, log_eta])

    config = _config('mgsio3')
    state = np.full(2, 2000.0), np.zeros(2)
    np.testing.assert_allclose(melt_viscosity(config, *state), [0.17920, 0.17920], rtol=1e-4)
    monkeypatch.setitem(MELT_VISCOSITY_LAWS, 'mgsio3', invalid)
    with np.errstate(over='ignore'), pytest.raises(RuntimeError, match='no viscosity'):
        melt_viscosity(config, *state)
