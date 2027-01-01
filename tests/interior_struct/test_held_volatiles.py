"""Tests of the dissolved volatiles that a wet structure holds against the booked masses."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

hypothesis = pytest.importorskip('hypothesis')
from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.interior_struct.held_volatiles import (  # noqa: E402
    FIRST_STEPS,
    HELD_RTOL,
    MAX_GRIDS,
    MAX_VOLATILE_FRACTION,
    booked_masses,
    cell_profiles,
    expected_melt_share,
    held_error,
    melt_share,
    row_phases,
    spread,
    temperature_source,
    trapezoid_errors,
)
from proteus.interior_struct.zalmoxis import build_volatile_profile  # noqa: E402
from proteus.utils.constants import const_G  # noqa: E402
from tests.helpers._melt_cells import melt_cells  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

M_MANTLE = 4.0e24  # mantle mass of the row [kg]
WATER = 'PALEOS:H2O'
STATE = Path(__file__).parents[1] / 'data' / 'structure_melt' / 'thin_melt_layer.json'
CURVES = (lambda P: 2000.0, lambda P: 3000.0)  # solidus and liquidus, constant in P [K]


def _row(phi, w_melt=0.02, w_solid=0.001):
    """Row whose melt and solid hold the given water mass fractions [1]."""
    return {
        'M_mantle': M_MANTLE,
        'Phi_global': phi,
        'H2O_kg_liquid': w_melt * phi * M_MANTLE,
        'H2O_kg_solid': w_solid * (1.0 - phi) * M_MANTLE,
    }


def _held(profile, mantle, share, name=WATER):
    """Mass [kg] of a species in ``mantle`` kg with the melt ``share`` [1]."""
    return (share * profile.w_liquid[name] + (1.0 - share) * profile.w_solid[name]) * mantle


@pytest.mark.physics_invariant
@settings(max_examples=300, deadline=None)
@given(
    phi=st.floats(0.05, 1.0),
    share=st.floats(0.0, 1.0),
    growth=st.floats(0.05, 1.0),
    w_melt=st.floats(1.0e-5, 0.95),
    w_solid=st.floats(0.0, 0.95),
)
@example(phi=1.0, share=2.0**-52, growth=1.0, w_melt=0.0625, w_solid=0.0)
@example(phi=1.0, share=5e-324, growth=0.05, w_melt=0.1, w_solid=0.0)
@example(phi=1.0, share=1.0 - 2.0**-53, growth=0.05, w_melt=0.95, w_solid=0.0)
@example(phi=0.5, share=1.0e-16, growth=0.05, w_melt=0.95, w_solid=0.95)
def test_a_grown_mantle_holds_the_booked_water(phi, share, growth, w_melt, w_solid):
    """Mass conservation: a structure whose mantle grew by 5 to 100 % and that has any melt share
    holds the water that the row books, within 1e-9, and no phase has more than 0.95 of it. The
    fractions of the row alone hold the booked mass times the growth."""
    row = _row(phi, w_melt, w_solid)
    profile = build_volatile_profile(row, 'PALEOS:MgSiO3')
    grown = (1.0 + growth) * M_MANTLE
    booked = row['H2O_kg_liquid'] + row['H2O_kg_solid']
    assert _held(profile, grown, phi) / booked - 1.0 == pytest.approx(growth, rel=1e-6)

    masses = booked_masses(row)
    spread(profile, masses, grown, share)
    assert _held(profile, grown, share) == pytest.approx(booked, rel=1e-9)
    assert held_error(profile, masses, grown, share) < 1e-9
    for fractions in (profile.w_liquid, profile.w_solid):
        assert 0.0 <= fractions[WATER] <= MAX_VOLATILE_FRACTION * (1.0 + 1e-9)


def test_an_unchanged_structure_keeps_the_mass_fractions():
    """With the mantle mass and melt share of the row the fractions stay those of the row."""
    row = _row(0.4)
    profile = build_volatile_profile(row, 'PALEOS:MgSiO3')
    spread(profile, booked_masses(row), M_MANTLE, 0.4)
    assert profile.w_liquid[WATER] == pytest.approx(0.02, rel=1e-12)
    assert profile.w_solid[WATER] == pytest.approx(0.001, rel=1e-12)


def test_melt_that_shrinks_in_the_step_keeps_its_mass_fraction():
    """The melt share falls from 0.5 to 0.4 in the step: the booked mass is the fraction of the
    melt before times the melt now, 20 % below the mass that the row still lists."""
    row = _row(0.5, w_solid=0.0) | {'Phi_global': 0.4, '_Phi_global_prev': 0.5}
    melt, solid = booked_masses(row)[WATER]
    assert melt == pytest.approx(0.02 * 0.4 * M_MANTLE, rel=1e-12)
    assert melt == pytest.approx(0.8 * row['H2O_kg_liquid'], rel=1e-12)
    assert solid == pytest.approx(0.0, abs=1.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('full', [0, 1], ids=['full_melt', 'full_solid'])
def test_a_phase_without_room_gives_the_rest_to_the_other(full, caplog):
    """A phase of 0.005 of the mantle has room for 0.95 of its mass; the other phase takes the rest.
    2 species keep their mass ratio of 3 in the full phase and their total mass, also with a
    booked mass in the other phase, and a warning names the share that moves."""
    booked = {WATER: [3.0e22, 2.0e21], 'Chabrier:H': [1.0e22, 5.0e20]}
    share = 0.005 if full == 0 else 0.995
    masses = {name: tuple(m if full == 0 else m[::-1]) for name, m in booked.items()}
    profile = SimpleNamespace(w_liquid={}, w_solid={})
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.interior_struct.held_volatiles'):
        spread(profile, masses, M_MANTLE, share)
    small, large = (profile.w_liquid, profile.w_solid)[:: 1 if full == 0 else -1]
    assert sum(small.values()) == pytest.approx(MAX_VOLATILE_FRACTION, rel=1e-12)
    assert small[WATER] / small['Chabrier:H'] == pytest.approx(3.0, rel=1e-12)
    kept = 0.95 * 0.005 * M_MANTLE * np.array([0.75, 0.25])  # water and hydrogen [kg]
    rest = np.array([3.2e22, 1.05e22]) - kept
    assert [large[name] for name in booked] == pytest.approx(
        rest / (0.995 * M_MANTLE), rel=1e-9
    )
    moved = (4.0e22 - kept.sum()) / 4.25e22
    assert f'{moved:.2g} of the dissolved volatiles' in caplog.text


def test_volatiles_that_fit_move_nothing_and_give_no_warning(caplog):
    """With room in both phases each one holds its booked mass, without a warning."""
    profile = SimpleNamespace(w_liquid={}, w_solid={})
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.interior_struct.held_volatiles'):
        spread(profile, {WATER: (2.0e22, 1.0e22)}, M_MANTLE, 0.25)
    assert profile.w_liquid[WATER] == pytest.approx(0.02, rel=1e-12)
    assert profile.w_solid[WATER] == pytest.approx(1.0 / 300.0, rel=1e-12)
    assert caplog.text == ''


@pytest.mark.parametrize(
    ('booked', 'share'),
    [
        ((M_MANTLE, 0.0), 0.5),
        ((1e22, 0.0), float('nan')),
        ((float('nan'), 0.0), 0.5),
        ((0.0, float('nan')), 0.5),
        ((float('inf'), 0.0), 0.5),
        ((3e22, -1e22), 0.5),
        ((-1e21, 2e21), 0.5),
        ((1e22, 0.0), -0.1),
        ((1e22, 0.0), 1.1),
    ],
    ids=[
        'more_than_the_mantle',
        'share_nan',
        'melt_nan',
        'solid_nan',
        'melt_inf',
        'solid_negative',
        'melt_negative',
        'share_negative',
        'share_above_1',
    ],
)
def test_masses_that_do_not_fit_are_refused(booked, share):
    """A booked mass above the room of the mantle, below 0 or not finite, or a share off 0 to 1
    raises the error that a structure update answers with the structure before."""
    profile = SimpleNamespace(w_liquid={WATER: 0.3}, w_solid={WATER: 0.1})
    with pytest.raises(RuntimeError, match='do not fit'):
        spread(profile, {WATER: booked}, M_MANTLE, share)
    kept = [profile.w_liquid[WATER], profile.w_solid[WATER]]
    assert kept == pytest.approx([0.3, 0.1], rel=1e-15)


def _levels(mass=(1.0, 2.0, 5.0), pressure=(3.0e10, 2.0e10, 1.0e10)):
    """Radius [m], mass [kg], pressure [Pa] and density [kg/m^3] of levels in uniform rock."""
    mass = np.array(mass)
    return np.cbrt(mass), mass, np.array(pressure), np.full(len(mass), 3.0 / (4.0 * np.pi))


@pytest.mark.physics_invariant
def test_melt_share_weights_the_melt_by_mass():
    """Levels at enclosed masses 1, 2 and 5. A melt fraction that rises from 0 to 1 in the inner
    cell and stays at 1 gives (0.5 + 3) / 4 = 0.875; equal weights of the cells give 0.75."""
    levels = _levels()
    share = melt_share(levels, CURVES, lambda r, P: 1000.0 + 1000.0 * r**3)
    assert share == pytest.approx(0.875, rel=1e-9)

    # Melt fraction 2.5 - P / 1e10 between 0 and 1. In uniform rock dP/dm ~ m / r^4 = m^(-1/3), so
    # P is linear in m^(2/3) in a cell. The levels alone give 0.625, a P linear in the mass 0.6875.
    curves = (lambda P: 1.0e-7 * P, lambda P: 1.0e-7 * P + 1000.0)
    share = melt_share(levels, curves, lambda r, P: np.full_like(r, 2500.0))
    a, b, c = np.array([1.0, 2.0, 5.0]) ** (2.0 / 3.0)
    m_0, m_1 = (0.5 * (a + b)) ** 1.5, (0.5 * (b + c)) ** 1.5  # mass at phi = 0 and 1

    def melt(m, low, high, phi_low):
        """Integral of phi = phi_low + (m^(2/3) - low) / (high - low) over the mass."""
        return (0.6 * m ** (5.0 / 3.0) - low * m) / (high - low) + phi_low * m

    inner = melt(2.0, a, b, -0.5) - melt(m_0, a, b, -0.5)
    outer = melt(m_1, b, c, 0.5) - melt(2.0, b, c, 0.5) + 5.0 - m_1
    assert abs((inner + outer) / 4.0 / 0.6875 - 1.0) > 5e-3
    assert share == pytest.approx((inner + outer) / 4.0, rel=2e-3)


@pytest.mark.physics_invariant
def test_melt_share_takes_the_density_of_melt_and_solid_inside_a_cell(caplog):
    """Melt in the outer half of 1 cell with half the density of the solid: its mass share is
    4.625 / (4.625 + 2 * 2.375). A density that is linear between the levels gives 5 % more,
    also when the density function has no value, which gives a warning."""

    def temperature(r, P):
        return np.where(r > 1.5, 4000.0, 1000.0)

    levels = ([1.0, 2.0], [1.0, 2.0], [2.0e10, 1.0e10], [2.0, 1.0])
    case = (levels, CURVES, temperature)
    edge = (1.5, 1.5 + 1e-9)
    share = melt_share(*case, edge, lambda P, T: np.where(T > 2500.0, 1.0, 2.0))
    assert share == pytest.approx(4.625 / 9.375, rel=1e-6)
    linear = melt_share(*case, edge)
    assert linear > 1.04 * share
    assert not caplog.records
    unknown = melt_share(*case, edge, lambda P, T: np.full_like(P, np.nan))
    assert unknown == pytest.approx(linear, rel=1e-15)
    assert 'no mantle density' in caplog.text


def _soft_melt(P, T):
    """Density [kg/m^3] of rock whose melt, above 1500 to 1900 K, is 40 % lighter."""
    return 4000.0 * (1.0 + 1.0e-11 * P) * (1.0 - 0.4 * np.clip((T - 1500.0) / 400.0, 0.0, 1.0))


def _vapour_like_melt(P, T):
    """Density [kg/m^3] of rock whose melt, above 1600 K, grows from 300 with the pressure."""
    return np.where(T > 1600.0, 300.0 * (1.0 + P / 1.0e7) ** 0.35, 4000.0)


def _cell(P_surf, depths, T, density):
    """``melt_cells`` with a solidus of 1400 K + 1.3e-7 P and a liquidus 400 K above it."""
    curves = (lambda P: 1400.0 + 1.3e-7 * P, lambda P: 1800.0 + 1.3e-7 * P)
    levels, temperature, knots, share = melt_cells(P_surf, depths, T, density, curves)
    return levels, temperature, knots, curves, share


# Depths [km] and temperatures [K] of a mantle that is solid below a thin or a deep melt layer.
# The last one is 10 K above the solidus at the surface and rises half as fast as the solidus.
FRONTS = {
    'surface_2_km': ((0.0, 2.0), (2150.0, 1400.0)),
    'shallow_2_km': ((0.5, 2.5), (2150.0, 1400.0)),
    'shallow_4_km': ((0.5, 4.5), (2150.0, 1400.0)),
    'jump_5_km': ((5.0, 5.001), (2150.0, 1400.0)),
    'ramp_10_km': ((12.0, 22.0), (2150.0, 1400.0)),
    'at_a_level': ((53.5, 55.5), (2150.0, 1400.0)),
    'near_the_solidus': ((0.0, 108.0), (0.0, 378.0)),
}


@pytest.mark.physics_invariant
@pytest.mark.parametrize('P_surf', [1.0e7, 1.0e9])
@pytest.mark.parametrize('front', FRONTS)
@pytest.mark.parametrize(
    'density', [_soft_melt, _vapour_like_melt], ids=['soft', 'vapour_like']
)
def test_the_melt_share_of_a_cell_is_that_of_a_50_m_integration(P_surf, front, density):
    """A melting front of 1 m to 10 km at several depths in cells of 54 km, with melt that is
    lighter than the solid and so moves the pressure. The melt share is within 0.2 % of a separate
    integration: with the radii of the temperature profile, without them, and with radii 1 m
    beside each point of the first grid, which leave a wide step between 2 narrow ones."""
    depths, T = FRONTS[front]
    if front == 'near_the_solidus':
        T = np.add(T, 1410.0 + 1.3e-7 * P_surf)
    levels, temperature, knots, curves, expected = _cell(P_surf, depths, T, density)
    assert 1.0e-4 < expected < 0.5
    first = np.linspace(levels[0][0], levels[0][-1], 2 * FIRST_STEPS + 1)
    for radii in (knots, (), np.concatenate([first[1:] - 1.0, first[:-1] + 1.0])):
        share = melt_share(levels, curves, temperature, radii, density)
        assert share == pytest.approx(expected, rel=2e-3)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('thickness', [10.0, 1000.0])
@pytest.mark.parametrize(
    'density', [_soft_melt, _vapour_like_melt], ids=['soft', 'vapour_like']
)
def test_a_thin_solid_layer_on_a_molten_mantle_has_its_mass(density, thickness):
    """The mass fraction of the solid divides by the solid share, so the share of a layer that is
    colder over its outer 10 m or 1 km is as accurate as that of thin melt: within 0.2 %."""
    case = (1.0e7, (0.0, 1.0e-3 * thickness), (1400.0, 3000.0), density)
    levels, temperature, knots, curves, melt = _cell(*case)
    assert 1.0e-7 < 1.0 - melt < 0.01
    share = melt_share(levels, curves, temperature, knots, density)
    assert 1.0 - share == pytest.approx(1.0 - melt, rel=2e-3)


@pytest.mark.parametrize('top, seen', [(28.0, False), (22.9, True)])
def test_a_melt_sheet_counts_where_the_first_grid_has_a_point(top, seen):
    """The first grid has points at 23.6, 27.0 and 30.4 km depth, 1/16 of a cell apart. Melt from
    22.9 to 24.4 km counts without the radii of the temperature profile. Melt from 28.0 to 29.5 km
    lies between 2 points, so it counts only with these radii."""
    depths = np.add(top, (0.0, 0.2, 1.3, 1.5))
    case = (1.0e9, depths, (1400.0, 2150.0, 2150.0, 1400.0), _soft_melt)
    levels, temperature, knots, curves, expected = _cell(*case)
    assert expected > 0.005
    share = melt_share(levels, curves, temperature, knots, _soft_melt)
    assert share == pytest.approx(expected, rel=2e-3)
    without_radii = melt_share(levels, curves, temperature, (), _soft_melt)
    assert without_radii == pytest.approx(expected if seen else 0.0, rel=2e-3, abs=1e-15)


@pytest.mark.parametrize('position', [0.01, 0.3, 0.5, 0.99])
def test_the_error_estimate_covers_a_kink_or_a_jump_inside_a_step(position):
    """The integral of a line with a kink or a jump is known. In a step h the trapezoidal rule is
    wrong by at most h^2 / 8 times the change of the slope, or by h / 2 times the jump. The
    estimate is 2 times the first and 1 time the second, also beside narrow steps."""
    x = np.array([0.0, 1.0, 5.0, 5.5])
    change = 1.0 + 4.0 * position
    above = np.maximum(x - change, 0.0)
    kink, jump = 3.0 * x + 2.0 * above, 3.0 * x + 7.0 * (above > 0.0)
    kink_error = 2.0 * (kink[1] + kink[2]) - (36.0 + (5.0 - change) ** 2)
    jump_error = 2.0 * (jump[1] + jump[2]) - (36.0 + 7.0 * (5.0 - change))
    assert 0.0 < kink_error <= 4.0 and abs(jump_error) < 14.0
    assert trapezoid_errors(x, kink)[1] == pytest.approx(8.0, rel=1e-12)
    assert trapezoid_errors(x, jump)[1] == pytest.approx(14.0, rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('above', [2.3e-13, 1.0e-9, 1.0e-3, 0.1, 30.0])
def test_a_trace_of_melt_has_a_melt_share(above):
    """The top of a solid mantle of uniform rock is above the solidus, by 1 rounding step to 30 K.
    The melt fraction rises linearly to the top, which gives the share as an integral. The melt
    share is within 0.2 % of it, or within 1e-12 where it is smaller than 1e-9."""
    r = np.array([6.35e6, 6.4e6])
    mass = 2.0e24 + 4.0 / 3.0 * np.pi * 4.0e3 * r**3
    levels = (r, mass, np.array([3.0e9, 1.0e9]), np.full(2, 4.0e3))
    slope = (1000.0 + above) / (r[1] - r[0])
    width = above / slope  # of the melt layer [m]
    base = r[1] - width
    # Integral of slope (x - base) / 1000 K times x^2 from the base of the melt to the top
    melt = slope / 1000.0 * (base**2 / 2 + 2 * base * width / 3 + width**2 / 4) * width**2
    expected = melt / ((r[1] ** 3 - r[0] ** 3) / 3.0)

    share = melt_share(levels, CURVES, lambda x, P: np.interp(x, r, (1000.0, 2000.0 + above)))
    assert share == pytest.approx(expected, rel=2e-3, abs=1e-12)
    assert (share > 1.0e-9) == (above > 0.05)


def test_a_melt_layer_without_thickness_has_no_melt_share():
    """Only the radius of the surface is molten, so the melt layer gets thinner with each step. A
    solid surface on molten rock has no solid share in the same way."""
    r = np.array([6.35e6, 6.4e6])
    levels = (r, np.array([4.0e24, 4.1e24]), np.array([3.0e9, 1.0e9]), np.full(2, 4.0e3))
    share = melt_share(levels, CURVES, lambda x, P: np.where(x < r[1], 1000.0, 4000.0))
    assert share == pytest.approx(0.0, abs=1e-12)
    share = melt_share(levels, CURVES, lambda x, P: np.where(x < r[1], 4000.0, 1000.0))
    assert share == pytest.approx(1.0, abs=1e-12)


def test_a_melt_share_that_does_not_settle_is_refused():
    """A melt whose density changes from grid to grid by a factor of 2 has no melt share within
    0.1 %. The structure update catches the RuntimeError and keeps the last structure."""
    calls = []

    def density(P, T):
        calls.append(len(P))
        return np.where(T > 2500.0, 2000.0 * (1 + len(calls) % 2 * change), 4000.0)

    def temperature(r, P):
        return np.where(r > 1.5, 4000.0, 1000.0)

    change = 0
    assert 0.27 < melt_share(_levels(), CURVES, temperature, (), density) < 0.29
    calls, change = [], 1
    with pytest.raises(RuntimeError, match=f'no melt share within 0.001 in {MAX_GRIDS} grids'):
        melt_share(_levels(), CURVES, temperature, (), density)
    assert len(calls) == MAX_GRIDS


def test_a_temperature_that_no_grid_resolves_is_refused_in_time():
    """Waves of 0.6 um in the melt fraction double the radii with each grid. The melt share is
    refused before more than 1e5 radii fill the memory; a solved mantle needs some 1e3."""
    sizes = []

    def temperature(r, P):
        sizes.append(len(r))
        assert len(r) <= 1.0e5
        return 2500.0 + 1000.0 * np.sin(1.0e7 * r)

    r = np.array([6.3e6, 6.4e6])
    levels = (r, np.array([4.0e24, 4.2e24]), np.array([5.0e9, 1.0e9]), np.full(2, 4.0e3))
    with pytest.raises(RuntimeError, match='no melt share within 0.001'):
        melt_share(levels, CURVES, temperature)
    assert len(sizes) < 20 and sizes[-1] > 1.0e4


def test_every_temperature_of_the_melt_share_is_finite():
    """A profile that depends on the pressure and has no value at 1 radius in any one of the calls
    gives no melt share. The lever rule alone would take that point as molten."""

    def temperature(r, P):
        calls.append(len(r))
        T = 1500.0 + 1.0e-7 * P
        T[3] = np.nan if len(calls) == bad else T[3]
        return T

    curves, calls, bad = (lambda P: 2000.0, lambda P: 5000.0), [], 0
    assert 0.0 < melt_share(_levels(), curves, temperature) < 1.0
    n_calls = len(calls)
    assert n_calls > 2
    for bad in range(1, n_calls + 1):
        calls = []
        with pytest.raises(RuntimeError, match='temperature is not finite'):
            melt_share(_levels(), curves, temperature)
        assert len(calls) == bad


def test_a_temperature_that_is_not_finite_stops_before_the_density():
    """A profile with a NaN has no melt share. The density tables refuse a NaN with a ValueError,
    which would end the run; the structure update catches a RuntimeError."""

    def density(P, T):
        if not np.all(np.isfinite(T)):
            raise ValueError('table')
        return np.full_like(P, 4.0e3)

    def temperature(r, P):
        return np.where(r > 1.5, outer_T, 2500.0)

    outer_T = 2500.0
    share = melt_share(_levels(), CURVES, temperature, density=density)
    assert share == pytest.approx(0.5, rel=1e-12)
    for outer_T in (float('nan'), float('inf')):
        with pytest.raises(RuntimeError, match='temperature is not finite'):
            melt_share(_levels(), CURVES, temperature, density=density)


def test_the_temperature_source_is_the_one_that_zalmoxis_takes():
    """Zalmoxis takes the arrays with use_jax only, else the function, else a temperature of its
    own. The radii of the arrays serve the grid also when the function gives the temperature."""
    arrays = (np.array([1.0, 2.0]), np.array([3000.0, 2000.0]))
    r, P = np.array([1.0, 1.5, 3.0]), np.array([3.0e10, 2.0e10, 1.0e10])

    def function(ri, Pi):
        assert np.ndim(ri) == 0  # Zalmoxis calls it with numbers
        return 1000.0 * ri + 1.0e-7 * Pi

    for f in (function, None):
        T, radii = temperature_source(f, arrays, use_jax=True)
        assert T(r, P) == pytest.approx([3000.0, 2500.0, 2000.0], rel=1e-15)
        assert radii is arrays[0]
    T, radii = temperature_source(function, arrays, use_jax=False)
    assert T(r, P) == pytest.approx([4000.0, 3500.0, 4000.0], rel=1e-15)
    assert radii is arrays[0]
    T, radii = temperature_source(function, None, use_jax=True)
    assert T(r, P) == pytest.approx([4000.0, 3500.0, 4000.0], rel=1e-15) and len(radii) == 0
    T, _ = temperature_source(lambda ri, Pi: 2000 if ri < 1.2 else 2500.5, None, use_jax=True)
    assert T(r, P) == pytest.approx([2000.0, 2500.5, 2500.5], rel=1e-15)
    assert temperature_source(None, None, use_jax=True)[0] is None
    assert temperature_source(None, arrays, use_jax=False)[0] is None


@pytest.mark.physics_invariant
@settings(max_examples=50, deadline=None)
@given(
    data=st.data(),
    n=st.integers(2, 12),
    contrast=st.floats(0.0, 0.5),
    hotter=st.floats(0.0, 2000.0),
)
def test_a_cell_keeps_its_levels_and_the_share_stays_a_share(data, n, contrast, hotter):
    """At any levels the profiles in the cells have the mass and the pressure of each level, the
    mass rises and the pressure falls with the radius, and the melt share is in 0 to 1 and grows
    with the temperature. A mantle with 1 melt fraction has exactly this share. The radii of the
    temperature profile can lie outside the mantle, which has no pressure there."""

    def column(low, high, *others):
        values = st.one_of(st.floats(low, high), *others)
        return np.array(data.draw(st.lists(values, min_size=n, max_size=n)))

    r = 3.0e6 + np.cumsum(column(1.0e3, 2.0e5))
    mass = 2.0e24 + np.cumsum(column(0.0, 1.0e23)) + np.arange(n) * 1.0e18
    pressure = np.cumsum(column(1.0e5, 5.0e9))[::-1]
    levels = (r, mass, pressure, column(2.0e3, 6.0e3))
    # Also on the solidus or the liquidus, or some rounding steps from it
    near = st.builds(
        lambda T, steps: T + steps * np.spacing(T),
        st.sampled_from([2000.0, 3000.0]),
        st.integers(-3, 3),
    )
    T_levels = column(1000.0, 4000.0, near)

    def temperature(x, P):
        assert r[0] <= x[0] and x[-1] <= r[-1]
        return np.interp(x, r, T_levels)

    def density(P, T):
        return 4.0e3 * (1.0 - contrast * (T > 2500.0))

    x = np.unique(np.concatenate([r, np.clip(column(2.9e6, 5.0e6), r[0], r[-1])]))
    m, P = cell_profiles(levels, x, 4.0e3 * (1.0 - contrast * (np.sin(x) > 0.0)))
    at = np.searchsorted(x, r)
    np.testing.assert_allclose(m[at], mass, rtol=1e-12)
    np.testing.assert_allclose(P[at], pressure, rtol=1e-9)
    assert np.all(np.diff(m) >= 0.0) and np.all(np.diff(P) <= 0.0)
    share = melt_share(levels, CURVES, temperature, column(2.9e6, 5.0e6))
    assert 0.0 <= share <= 1.0
    hot = melt_share(levels, CURVES, lambda x, P: temperature(x, P) + hotter)
    assert hot >= share * (1.0 - 2.0e-3)
    for T_uniform, exact in ((1500.0, 0.0), (2500.0, 0.5), (3500.0, 1.0)):
        uniform = melt_share(
            levels, CURVES, lambda x, P: np.full_like(x, T_uniform), (), density
        )
        assert uniform == exact


@pytest.mark.parametrize('curves', [None, (None, None)], ids=['no_curves', 'empty_curves'])
def test_melt_share_without_melting_curves_is_one_half(curves):
    """Without melting curves Zalmoxis takes a melt fraction of 0.5 in every shell."""

    def temperature(r, P):
        return np.full_like(r, 4000.0)

    assert melt_share(_levels(), curves, temperature) == pytest.approx(0.5, rel=1e-15)
    assert melt_share(_levels(), CURVES, temperature) > 0.6


@pytest.mark.parametrize(
    'column', range(6), ids=['r', 'mass', 'P', 'rho', 'temperature', 'T_radii']
)
@pytest.mark.parametrize('bad', [float('nan'), float('inf')])
def test_a_level_that_is_not_finite_gives_no_melt_share(column, bad):
    """A mantle without a finite value everywhere raises; the lever rule alone would give the
    level a melt fraction of 0, 0.5 or 1."""
    levels, T = [a.copy() for a in _levels()], np.array([2500.0, 2400.0, 2300.0])
    r = levels[0].copy()
    T_radii = r.copy()

    def temperature(x, P):
        return np.interp(x, r, T)

    assert 0.3 < melt_share(levels, CURVES, temperature, T_radii) < 0.5
    [*levels, T, T_radii][column][1] = bad
    with pytest.raises(RuntimeError, match='not finite'):
        melt_share(levels, CURVES, temperature, T_radii)


@pytest.mark.parametrize(
    ('row', 'expected'),
    [
        ({'M_mantle': 4e24, 'Phi_global': 0.3, 'M_mantle_liquid': 9e24}, (4e24, 0.3)),
        ({'M_mantle': 4e24, 'Phi_global': 1.2}, (4e24, 1.0)),
        ({'M_mantle': 4e24, 'Phi_global': -0.1}, (4e24, 0.0)),
        ({'M_mantle_liquid': 1e24, 'M_mantle_solid': 3e24}, (4e24, 0.25)),
        ({'M_mantle': 0.0, 'Phi_global': 0.5}, (0.0, 0.0)),
    ],
    ids=['global_melt', 'above_1', 'below_0', 'phase_masses', 'no_mantle'],
)
def test_row_phases_follow_the_fields_of_the_volatile_profile(row, expected):
    """The melt fraction of the row comes before the phase masses, clipped to 0 and 1."""
    mantle, share = row_phases(row)
    assert mantle == pytest.approx(expected[0], rel=1e-12)
    assert share == pytest.approx(expected[1], rel=1e-12)


@pytest.mark.parametrize(
    'row',
    [{'M_mantle': 4e24}, {'M_mantle': 0.0, 'Phi_global': 0.2}, {'Phi_global': 0.2}],
    ids=['no_melt_fraction', 'empty_mantle', 'no_mantle'],
)
def test_booked_masses_are_those_of_a_row_without_a_melt_fraction_or_a_mantle(row):
    """No melt fraction of a mantle: no step of freezing or melting moves the masses."""
    row = row | {'_Phi_global_prev': 0.8, 'H2O_kg_liquid': 3e21, 'H2O_kg_solid': 1e21}
    assert booked_masses(row)[WATER] == (3e21, 1e21)
    # With both, the melt that shrank to a quarter keeps a quarter of its water.
    melt = booked_masses(row | {'M_mantle': 4e24, 'Phi_global': 0.2})[WATER][0]
    assert melt == pytest.approx(0.75e21, rel=1e-12)


@pytest.mark.parametrize('field', ['H2O_kg_liquid', 'H2O_kg_solid'])
def test_a_water_mass_that_is_not_a_number_is_refused(field):
    """Without this check the structure would be solved as a dry one."""
    row = _row(0.5)
    assert build_volatile_profile(row, 'PALEOS:MgSiO3').w_liquid[WATER] == pytest.approx(0.02)
    with pytest.raises(RuntimeError, match='do not fit'):
        build_volatile_profile(row | {field: np.nan}, 'PALEOS:MgSiO3')


def _write_structure(outdir):
    """Structure file with 3 mantle levels; the outer shell has 1.5 times the mass of the inner.
    Returns the radii [m] of the levels, a fine grid of radii and the mass [kg] of its shells."""
    r, rho = np.cbrt([1.0, 2.0, 3.0]) * 3.0e6, [2e3, 4e3, 5e3]
    x = np.linspace(r[0], r[2], 200001)
    shells = 4.0 / 3.0 * np.pi * np.diff(x**3) * np.interp(0.5 * (x[1:] + x[:-1]), r, rho)
    mass = 2.0e24 + np.interp(r, x, np.concatenate(([0.0], np.cumsum(shells))))
    (outdir / 'data').mkdir()
    table = np.column_stack([r, [3e10, 2e10, 1e10], rho, const_G * mass / r**2, [2e3] * 3])
    np.savetxt(outdir / 'data' / 'zalmoxis_output.dat', table)
    return r, x, shells


def test_expected_share_takes_the_temperature_that_is_handed_over(tmp_path):
    """The melt share is the mass integral of the melt fraction over the last structure, with the
    hydrostatic pressure in a cell and the temperature of the arrays; a function of the pressure
    gives 0.5 everywhere. The levels alone give 0.40. The row, 0.9, serves without a source."""
    r, x, shells = _write_structure(tmp_path)
    curves = (lambda P: 1.0e-7 * P, lambda P: 2.0e-7 * P)
    grid = np.array([r[0], r[2]])  # the temperature between its 2 points is interpolated
    arrays = (grid, np.array([3000.0, 2000.0]))
    mass = 2.0e24 + np.cumsum(shells) - 0.5 * shells
    fall = np.concatenate(([0.0], np.cumsum(mass / (0.5 * (x[1:] + x[:-1])) ** 4 * shells)))
    P = np.interp(fall, np.interp(r, x, fall), [3e10, 2e10, 1e10])
    phi = np.clip(np.interp(x, *arrays) / (1.0e-7 * P) - 1.0, 0.0, 1.0)
    expected = np.average(0.5 * (phi[1:] + phi[:-1]), weights=shells)
    outdir, row = str(tmp_path), _row(0.9)
    source = temperature_source(None, arrays, use_jax=True)
    share = expected_melt_share(outdir, row, curves, *source)
    assert share == pytest.approx(expected, rel=1e-3)
    share = expected_melt_share(outdir, row, curves, lambda ri, Pi: 1.5e-7 * Pi)
    assert share == pytest.approx(0.5, rel=1e-9)
    assert expected_melt_share(outdir, row, curves) == pytest.approx(0.9, rel=1e-15)


def _thin_layer_share(outdir, shift=0.0):
    """Melt share [1] of the stored structure with a melt layer as thick as its outer cell.

    ``shift`` [m] moves the surface, and the levels in proportion to their radius, against the
    temperature profile. Returns the share, the state and the melting curves.
    """
    pytest.importorskip('zalmoxis')
    from zalmoxis.melting_curves import (
        derive_solidus_from_liquidus,
        get_solidus_liquidus_functions,
    )

    state = json.loads(STATE.read_text())
    r = np.array(state['r']) * (1.0 + shift / state['r'][-1])
    liquidus = get_solidus_liquidus_functions('Stixrude14-solidus', 'PALEOS-liquidus')[1]
    curves = (derive_solidus_from_liquidus(liquidus, 0.8), liquidus)
    (outdir / 'data').mkdir(exist_ok=True)
    P, rho = np.array(state['P']), np.array(state['rho'])
    column = 0.5 * (rho[0] + rho[1]) * (r[1] - r[0])  # mass per area, first cell [kg/m^2]
    base = (P[0] - P[1]) / column * r[0] ** 2 / const_G  # mass below the mantle [kg]
    shells = 2.0 / 3.0 * np.pi * np.diff(r**3) * (rho[1:] + rho[:-1])
    mass = base + np.concatenate(([0.0], np.cumsum(shells)))
    table = np.column_stack([r, P, rho, const_G * mass / r**2])
    np.savetxt(outdir / 'data' / 'zalmoxis_output.dat', table)
    arrays = (np.array(state['r_T']), np.array(state['T']))
    share = expected_melt_share(
        str(outdir),
        _row(0.9),
        curves,
        *temperature_source(None, arrays, use_jax=True),
        surface_pressure=state['surface_pressure'],
    )
    return share, state, curves


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_a_melt_layer_as_thick_as_a_cell_has_the_melt_of_the_interior(
    tmp_path, validation_plot
):
    """The outer cell is 54 km thick and the melt layer 55 km. The interior solver, with a mesh of
    its own, has a melt share of 0.01254. The structure has the same within 2 %, and a radius that
    moves by 1 km, 1.8 % of the layer, as between 2 solves with another water content, moves the
    share by less than 2 %. The mean over the levels is 13 % off and moves by 13 %."""
    from zalmoxis.mixing import compute_melt_fraction

    share, state, curves = _thin_layer_share(tmp_path)
    assert np.diff(state['r'])[-1] == pytest.approx(5.4e4, rel=0.01)
    assert share == pytest.approx(state['melt_share'], rel=0.02)
    shifts = np.arange(-6.0, 6.5, 0.5)  # km
    shares = np.array([_thin_layer_share(tmp_path, 1000.0 * km)[0] for km in shifts])
    per_km = np.abs(shares[2:] / shares[:-2] - 1.0)
    assert np.all(np.diff(shares) > 0.0)
    assert 0.005 < per_km.min() and per_km.max() < 0.02

    def over_the_levels(km):
        """Trapezoid of the melt fraction over the shells between the levels."""
        r = np.array(state['r']) * (1.0 + 1000.0 * km / state['r'][-1])
        T = np.interp(r, state['r_T'], state['T'])
        phi = np.array([compute_melt_fraction(*pt, *curves) for pt in zip(state['P'], T)])
        shells = np.diff(r**3) * (np.array(state['rho'][1:]) + state['rho'][:-1])
        return np.average(0.5 * (phi[1:] + phi[:-1]), weights=shells)

    levels = np.array([over_the_levels(km) for km in shifts])
    assert np.abs(levels[2:] / levels[:-2] - 1.0).max() > 0.1

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4.6), layout='constrained')
        ax.plot(shifts, 100.0 * shares, '-', label='Structure, fine grid')
        ax.plot(shifts, 100.0 * levels, '--', label='Mean over the levels')
        interior = 100.0 * state['melt_share']
        ax.errorbar([0.0], [interior], [0.02 * interior], fmt='o', label='Interior solver')
        ax.set_xlabel('Shift of the surface radius [km]')
        ax.set_ylabel('Melt share [%]')
        fig.legend(loc='outside upper center', ncols=2)
        return fig

    validation_plot(figure, 'interior_struct_thin_melt_layer')


def test_a_structure_without_a_mantle_has_no_melt_share():
    """Levels that enclose no mass between them have no mean melt fraction. The structure update
    catches a RuntimeError and keeps the last structure, a ZeroDivisionError ends the run."""
    r, P, rho = [1.0, 2.0], [3e10, 2e10], [3e3, 3e3]

    def temperature(x, P):
        return np.full_like(x, 2500.0)

    with pytest.raises(RuntimeError, match='no mantle'):
        melt_share((r, [2.0, 2.0], P, rho), CURVES, temperature)
    share = melt_share((r, [2.0, 2.1], P, rho), CURVES, temperature)
    assert share == pytest.approx(0.5, rel=1e-9)


def test_expected_share_takes_a_level_without_pressure_at_the_surface_pressure(tmp_path):
    """Melting curves of 0 K at zero pressure would melt the cold outer level: from 7.5e9 Pa, with
    a mean melt fraction of 1 below 5e9 Pa, a part of the outer shell."""
    r, x, shells = _write_structure(tmp_path)
    path = tmp_path / 'data' / 'zalmoxis_output.dat'
    table = np.loadtxt(path)
    table[-1, 1] = 0.0
    np.savetxt(path, table)
    curves = (lambda P: 2.0e-7 * P, lambda P: 3.0e-7 * P)
    source = (str(tmp_path), _row(0.9), curves, lambda x, P: np.full_like(x, 1500.0))
    assert expected_melt_share(*source, surface_pressure=1.0e10) == pytest.approx(
        0.0, abs=1e-15
    )
    middle = 0.5 * (x[1:] + x[:-1])
    outer, mass = middle > r[1], 2.0e24 + np.cumsum(shells) - 0.5 * shells
    P = np.cumsum((mass / middle**4 * shells * outer)[::-1])[::-1]
    phi = np.clip(1500.0 / (1.0e-7 * 2.0e10 * P / P[0]) - 2.0, 0.0, 1.0) * outer
    melt = np.average(phi, weights=shells)
    assert melt > 0.15
    assert expected_melt_share(*source) == pytest.approx(melt, rel=2e-3)


@pytest.mark.parametrize(
    'text',
    [
        None,
        '',
        '# header\n',
        '3.0e6 3e10 4e3 9.0 2e3\n',
        '3.0e6 3e10 4e3 9.0 2e3\n3.5e6 2e10\n',
        '3.0e6 3e10 4e3 9.0 2e3\n3.5e6 nan 4e3 9.5 2e3\n',
        '3.0e6 3e10 4e3 9.0 2e3\n3.5e6 2e10 4e3 9.0 2e3\n',
    ],
    ids=['no_file', 'empty', 'header_only', 'one_level', 'cut_line', 'nan', 'one_gravity'],
)
@pytest.mark.filterwarnings('ignore:loadtxt')
def test_without_a_usable_structure_file_the_row_gives_the_share(tmp_path, text):
    """No file, one without 2 complete levels, or one with the uniform gravity of
    ``scalar_gravity_override``, which hides the enclosed mass, is no earlier structure: the melt
    share of the row, 0.7, is the estimate, from arrays and from a function."""
    (tmp_path / 'data').mkdir()
    if text is not None:
        (tmp_path / 'data' / 'zalmoxis_output.dat').write_text(text)
    arrays = (np.array([1.0e6, 9.0e6]), np.array([3000.0, 3000.0]))
    source = temperature_source(None, arrays, use_jax=True)
    share = expected_melt_share(str(tmp_path), _row(0.7), CURVES, *source)
    assert share == pytest.approx(0.7, rel=1e-15)
    share = expected_melt_share(str(tmp_path), _row(0.7), CURVES, lambda r, P: 3000.0)
    assert share == pytest.approx(0.7, rel=1e-15)


@pytest.mark.physics_invariant
def test_held_error_counts_melt_and_solid_apart():
    """Water spread for a melt share of 0.5 in a structure of share 0.8: with equal fractions the
    total is right, but the melt holds 1.6 and the solid 0.4 times its booked mass, 0.3 of the
    total each. The error of a share of 0.505 with all water in the melt is 0.01."""
    booked = {WATER: (4.0e22, 4.0e22)}
    profile = SimpleNamespace(w_liquid={}, w_solid={})
    spread(profile, booked, M_MANTLE, 0.5)
    assert _held(profile, M_MANTLE, 0.8) == pytest.approx(8.0e22, rel=1e-12)
    assert held_error(profile, booked, M_MANTLE, 0.8) == pytest.approx(0.3, rel=1e-9)
    booked = {WATER: (4.0e22, 0.0), 'Chabrier:H': (0.0, 0.0)}
    spread(profile, booked, M_MANTLE, 0.5)
    assert held_error(profile, booked, M_MANTLE, 0.505) == pytest.approx(0.01, rel=1e-9)
    assert held_error(profile, booked, 1.02 * M_MANTLE, 0.5) == pytest.approx(0.02, rel=1e-9)
    assert HELD_RTOL == pytest.approx(0.01, rel=1e-15)


@pytest.mark.physics_invariant
def test_held_error_counts_the_mass_of_both_phases_together():
    """A melt share of 0.01033 in place of 0.01000 and 0.2 % more mantle: the melt holds 0.98 %
    and the solid 0.12 % too much of 1e21 kg of water. Each is below the limit of 1 %, and the
    mantle holds 1.10 % too much."""
    booked = {WATER: (2.8e20, 7.2e20), 'Chabrier:H': (1.0e20, 1.0e18)}
    profile = SimpleNamespace(w_liquid={}, w_solid={})
    spread(profile, booked, M_MANTLE, 0.01)
    mantle, share = 1.002 * M_MANTLE, 0.01033
    phases = np.array([share, 1.0 - share]) * mantle
    held = phases * [profile.w_liquid[WATER], profile.w_solid[WATER]]
    apart = np.abs(held - booked[WATER]) / 1.0e21
    assert np.max(apart) < HELD_RTOL < held.sum() / 1.0e21 - 1.0
    water = {WATER: booked[WATER]}
    assert held_error(profile, water, mantle, share) == pytest.approx(0.0110, abs=5e-5)
