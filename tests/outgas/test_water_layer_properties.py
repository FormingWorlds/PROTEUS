"""Property tests of ``proteus.outgas.water_layer`` over the range of the water table.

Invariants checked: for any sea surface from 90 to 3000 K, gas from 1 bar to 10 GPa, and water
from 0 to 700 Earth oceans, the masses close, the pressures rise with depth, and the state
names what the masses say; more water gives at least as much ocean and as much ice; the
melting pressure and the melting temperature are inverse functions.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip('hypothesis')

from hypothesis import example, given, settings
from hypothesis import strategies as st

from proteus.outgas import water_layer as wl

from ._water_layer_helpers import OCEAN, R_EARTH, water

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

SURFACE = {
    'T_surf': st.floats(240.0, 640.0),
    'log_P': st.floats(5.0, 10.0),
    'gravity': st.floats(3.0, 40.0),
}


def _shell_volume(r, depth):
    """Volume [m3] of a shell of ``depth`` [m] on the radius ``r`` [m], exact for thin shells."""
    return 4.0 / 3.0 * np.pi * depth * (3.0 * r**2 + 3.0 * r * depth + depth**2)


def _boils(P, T):
    """True when the vapour pressure at ``T`` [K] is above ``P`` [Pa], or above 647.096 K."""
    return T > 647.096 or wl.vapour_pressure(T) > P


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None)
@given(
    oceans=st.floats(0.0, 700.0),
    radius=st.floats(1.0e5, 1.4e7),
    **SURFACE | {'T_surf': st.floats(90.0, 3000.0), 'gravity': st.floats(0.02, 40.0)},
)
@example(oceans=1e-12, radius=R_EARTH, T_surf=300.0, log_P=7.0, gravity=9.81)
@example(oceans=4e-10, radius=3.0e6, T_surf=240.0, log_P=10.0, gravity=4.0)
@example(oceans=100.0, radius=R_EARTH, T_surf=273.0, log_P=5.0, gravity=9.81)
@example(oceans=100.0, radius=R_EARTH, T_surf=274.0, log_P=5.0, gravity=9.81)
@example(oceans=0.1, radius=R_EARTH, T_surf=255.0, log_P=8.3, gravity=9.81)
@example(oceans=1.0, radius=R_EARTH, T_surf=639.0, log_P=5.0, gravity=9.81)
@example(oceans=0.1, radius=R_EARTH, T_surf=647.0, log_P=7.0, gravity=9.81)
@example(oceans=0.1, radius=R_EARTH, T_surf=700.0, log_P=7.3, gravity=9.81)
@example(oceans=700.0, radius=2.0e4, T_surf=250.0, log_P=5.0, gravity=0.01)
@example(oceans=1.0, radius=R_EARTH, T_surf=585.0, log_P=7.0, gravity=9.81)
def test_split_closes_the_mass_and_orders_the_pressures(oceans, radius, T_surf, log_P, gravity):
    """Ocean plus ice is the water given, P_gas <= P_ice_top <= P_base, and each state has
    the masses it names. Each phase has a density of its own. None appears only for water
    deeper than the table and for a sea surface that boils, is above the critical temperature
    or is colder than 100 K."""
    mass, P_gas = oceans * OCEAN, 10.0**log_P
    layer = wl.split_water(water(), mass, P_gas, T_surf, radius, gravity)
    if layer is None:
        plane = P_gas + mass * gravity / (4.0 * np.pi * radius**2)
        assert plane > water().P[-1] or T_surf < 100.0 or _boils(P_gas, T_surf)
        return
    assert T_surf >= 100.0 or mass < 1.0
    assert layer.M_ocean == 0.0 or not _boils(1.02 * P_gas, T_surf)
    held = layer.M_ocean + layer.M_ice
    assert held == pytest.approx(mass if mass >= 1.0 else 0.0, rel=1e-9)
    assert (layer.state == wl.NO_WATER) == (mass < 1.0)
    assert (layer.M_ocean > 0.0) == (layer.state in (wl.OCEAN, wl.ICE_BELOW_OCEAN))
    assert (layer.M_ice > 0.0) == (layer.state in (wl.ICE_BELOW_OCEAN, wl.ICE_UNDER_GAS))
    if layer.M_ocean > 0.0:
        assert (
            322.0 < layer.M_ocean / _shell_volume(radius + layer.D_ice, layer.D_ocean) < 2.5e3
        )
    if layer.M_ice > 0.0:
        assert P_gas <= layer.P_ice_top <= layer.P_base
        assert 100.0 <= layer.T_ice_top < water().line_T[-1]
        assert 900.0 < layer.M_ice / _shell_volume(radius, layer.D_ice) < 2.5e3


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None)
@given(oceans=st.floats(1.0, 300.0), more=st.floats(1.0001, 2.0), **SURFACE)
def test_more_water_never_makes_less_ice_or_a_higher_ice_top(
    oceans, more, T_surf, log_P, gravity
):
    """The top of the ice depends on the surface state only, so added water goes to its base."""
    a, b = (
        wl.split_water(water(), k * OCEAN, 10.0**log_P, T_surf, R_EARTH, gravity)
        for k in (oceans, oceans * more)
    )
    if a is None or b is None:
        return
    assert b.M_ice >= a.M_ice * (1.0 - 1e-9)
    assert b.D_ocean >= a.D_ocean * (1.0 - 1e-9)
    assert b.M_ocean >= a.M_ocean * (1.0 - 1e-9)
    if a.M_ice > 0.0:
        assert b.P_ice_top == pytest.approx(a.P_ice_top, rel=1e-12)


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None)
@given(T=st.floats(276.0, 400.0), step=st.floats(2.0, 60.0))
def test_a_warmer_sea_surface_moves_the_ice_deeper(T, step):
    """The top of the ice below 100 bar of gas rises in pressure with the sea-surface T."""
    cold, warm = (wl._column(water(), 1.0e7, t)[2] for t in (T, min(T + step, 410.0)))
    assert warm >= cold
    assert cold >= water().melting_pressure(T)  # the ocean warms with depth


@pytest.mark.physics_invariant
@given(T=st.floats(258.0, 870.0))
def test_melting_pressure_and_temperature_are_inverse(T):
    """T -> P -> T returns the temperature, and ice exists on the high-pressure side only."""
    P = float(water().melting_pressure(T))
    assert water().melting_temperature(P) == pytest.approx(T, rel=1e-9)
    assert water().is_frozen(1.001 * P, T)
    assert not water().is_frozen(0.999 * P, max(T, 274.0))
