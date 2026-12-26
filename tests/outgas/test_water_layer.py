"""Tests of ``proteus.outgas.water_layer``: ocean and ice in the condensed water of a planet.

Invariants checked: the ocean and the ice hold the condensed water, for H and for O; the
pressure rises from the gas over the top of the ice to the rock; the report changes no other
column of the row. The published cases are in ``test_water_layer_validation.py``.
"""

from __future__ import annotations

import dataclasses
import logging
from unittest.mock import patch

import numpy as np
import pytest

from proteus.config._outgas import Outgas
from proteus.data import dataset_dir
from proteus.outgas import water_layer as wl
from proteus.utils.constants import element_mmw
from proteus.utils.coupler import _DIAGNOSTIC_KEYS, GetHelpfileKeys

from ._water_layer_helpers import (
    OCEAN,
    R_EARTH,
    WATER_KEYS,
    columns,
    config,
    excerpt,
    iapws_melting_pressure,
    solved_row,
    water,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

G = 9.81  # [m s-2]
WATER_LOG = 'fwl.proteus.outgas.water_layer'


@pytest.fixture(autouse=True)
def _no_table_of_another_test():
    """Each test starts and ends without a loaded table."""
    wl._installed_table.cache_clear()
    yield
    wl._installed_table.cache_clear()


def _split(oceans, P_gas=1.0e7, T_surf=300.0, gravity=G):
    return wl.split_water(water(), oceans * OCEAN, P_gas, T_surf, R_EARTH, gravity)


def _report(row, warned=None, **options):
    """Run the report on ``row`` with the excerpt in place of the 240 MB table."""
    with patch.object(wl, '_load_table', return_value=water()):
        wl.report_water_layer(config(**options), row, set() if warned is None else warned)
    return row


@pytest.mark.physics_invariant
def test_ice_starts_at_the_mass_that_brings_the_ocean_base_to_the_melting_line():
    """With 1 % less water than the threshold the whole layer is liquid. With 1 % more, the
    ice holds the excess and starts on the melting line of the table. A split that compares
    the sea-surface temperature with the melting line puts the ice at 1.0 GPa, not 2.27."""
    first = _split(200).M_ocean
    P_ice = _split(200).P_ice_top
    below, above = (_split(f * _threshold(P_ice) / OCEAN) for f in (0.99, 1.01))
    assert (below.state, below.M_ice, below.P_ice_top) == (wl.OCEAN, 0.0, 0.0)
    assert above.state == wl.ICE_BELOW_OCEAN
    assert above.M_ice / _threshold(P_ice) == pytest.approx(0.01, rel=0.05)
    assert above.T_ice_top == pytest.approx(water().melting_temperature(P_ice), rel=1e-6)
    assert P_ice == pytest.approx(2.265e9, rel=0.01)
    assert water().melting_pressure(300.0) == pytest.approx(0.99e9, rel=0.02)
    assert first > _threshold(P_ice)  # the ocean lies on the ice, so its shell is wider


def _threshold(P_ice):
    """Water [kg] that brings the base of an ocean at 300 K below 100 bar to ``P_ice``."""
    P, volume, _, _ = wl._column(water(), 1.0e7, 300.0)
    return wl._shell(P - P[0], volume, P_ice - P[0], R_EARTH, G)[2][-1]


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'P_gas, T_surf, state',
    [
        pytest.param(1.0e5, 268.0, wl.ICE_UNDER_GAS, id='frozen-sea-surface'),
        pytest.param(1.0e5, 200.0, wl.ICE_UNDER_GAS, id='below-all-liquid-nodes'),
        pytest.param(3.0e9, 300.0, wl.ICE_UNDER_GAS, id='ice-VII-under-heavy-gas'),
        pytest.param(1.0e5, 276.0, wl.OCEAN, id='cold-liquid-surface'),
        pytest.param(0.8e9, 300.0, wl.OCEAN, id='liquid-under-heavy-gas'),
        pytest.param(2.0e8, 255.074278, wl.OCEAN, id='coldest-liquid-beside-ice-Ih'),
        pytest.param(2.7e8, 255.074278, wl.OCEAN, id='coldest-liquid-beside-ice-III'),
        pytest.param(1.5e8, 255.0, wl.ICE_UNDER_GAS, id='ice-Ih-under-1.5-kbar'),
        pytest.param(3.0e8, 250.0, wl.ICE_UNDER_GAS, id='ice-III'),
        pytest.param(3.54e8, 250.0, wl.ICE_UNDER_GAS, id='edge-of-ice-III-to-the-line'),
        pytest.param(3.6e8, 255.0, wl.ICE_UNDER_GAS, id='ice-V'),
    ],
)
def test_water_that_is_ice_at_the_sea_surface_counts_as_ice(P_gas, T_surf, state):
    """1 ocean is ice in full where the table is solid at the surface, and liquid
    elsewhere. A test of the ocean base alone calls the 3 GPa case an ocean."""
    layer = _split(1, P_gas=P_gas, T_surf=T_surf)
    ice = state == wl.ICE_UNDER_GAS
    assert layer.state == state
    assert (layer.M_ice, layer.M_ocean) == pytest.approx((OCEAN * ice, OCEAN * (not ice)))
    assert (layer.P_ice_top, layer.T_ice_top) == ((P_gas, T_surf) if ice else (0.0, 0.0))
    assert (layer.D_ice > 1.5e3) == ice


@pytest.mark.physics_invariant
def test_a_split_never_has_ice_without_mass_or_depth():
    """Water that ends within a few rounding steps of the top of the ice is an ocean until the
    ice has a mass and a thickness. Its mass closes on both sides."""
    kinds = set()
    for T_surf in (275.0, 330.0, 380.0):
        P, volume, P_ice, _ = wl._column(water(), 1.0e7, T_surf)
        first = wl._shell(P - P[0], volume, P_ice - P[0], R_EARTH, G)[2][-1]
        for n in range(-40, 41):
            layer = wl.split_water(
                water(), first * (1.0 + n * 1e-16), 1.0e7, T_surf, R_EARTH, G
            )
            ice = layer.state == wl.ICE_BELOW_OCEAN
            assert (layer.M_ice > 0.0, layer.D_ice > 0.0) == (ice, ice)
            assert (layer.P_ice_top > 0.0, layer.T_ice_top > 0.0) == (ice, ice)
            assert layer.M_ocean + layer.M_ice == pytest.approx(first, rel=1e-13)
            kinds.add(layer.state)
    assert kinds == {wl.OCEAN, wl.ICE_BELOW_OCEAN}


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'radius, gravity, mass', [(1.0e5, 0.05, 1.0e26), (2.0e4, 0.01, 1.0e25)]
)
def test_a_layer_much_deeper_than_its_body_closes(radius, gravity, mass):
    """Ice 275 times and 686 times as deep as the radius of the rock: the load of a flat layer
    is over 10,000 times the real one, so a root search with a tolerance relative to it loses
    1e-9 to 5e-9 of the mass. The mass is that of a shell of ice Ih, 905 to 920 kg m-3."""
    layer = wl.split_water(water(), mass, 1.0e5, 250.0, radius, gravity)
    assert layer.state == wl.ICE_UNDER_GAS
    assert layer.M_ice == pytest.approx(mass, rel=1e-11)
    shell = 4.0 / 3.0 * np.pi * ((radius + layer.D_ice) ** 3 - radius**3)
    assert 905.0 < mass / shell < 1150.0


@pytest.mark.physics_invariant
def test_cold_ocean_ends_at_ice_III_or_V():
    """Below 0.20 GPa of gas an ocean at 253.3 to 253.6 K warms by 2 to 3 K down to ice III, on
    the line of IAPWS R14-08; from 254 K on it meets ice V. The ice is as warm as the water it
    touches. A line that starts with ice V puts the ice of the coldest ocean at 357 MPa and
    makes it 1.5 K warmer than this water."""
    tops = []
    for T_surf in (253.3, 253.5, 253.6, 254.0, 255.0, 256.0):
        P, T, _ = water().isentrope(2.0e8, T_surf)
        layer = _split(10, P_gas=2.0e8, T_surf=T_surf)
        assert layer.state == wl.ICE_BELOW_OCEAN
        T_ocean = np.interp(np.log(layer.P_ice_top), np.log(P), T)
        assert layer.T_ice_top == pytest.approx(T_ocean, abs=0.1)
        assert (layer.T_ice_top < 256.164) == (T_surf < 253.8)  # the end of ice III
        standard = iapws_melting_pressure(layer.T_ice_top)
        assert layer.P_ice_top == pytest.approx(standard, rel=2e-3 if T_surf < 253.8 else 0.025)
        tops.append(layer.P_ice_top)
    assert np.all(np.diff(tops) > 0.0)
    assert water().melting_pressure(254.0) == pytest.approx(0.2687e9, rel=1e-3)
    assert _split(1, P_gas=3.5e8, T_surf=254.0).state == wl.ICE_UNDER_GAS


@pytest.mark.physics_invariant
def test_ice_density_comes_from_ice_nodes_only():
    """A pressure row without a pure ice node takes the density of the ice at the next higher
    pressure that has one, not that of the vapour in the row."""
    data = excerpt()
    low = {key: data[key][:1] for key in ('rho', 's')}
    low |= {'P': [100.0], 'phase': np.full((1, data['T'].size), 'vapor')}
    low['rho'] = np.full_like(low['rho'], 0.24)
    full = {key: np.concatenate([low[key], data[key]]) for key in low} | {'T': data['T']}
    table = wl.build_water_table(*columns(full))
    assert table.rho_ice[0] == table.rho_ice[1] == water().rho_ice[0]
    assert 900.0 < table.rho_ice[0] < 940.0


@pytest.mark.physics_invariant
def test_nodes_beside_the_melting_line_are_ice_or_liquid_as_their_phase_says():
    """The melting line joins the middles of the steps between the nodes, so only nodes within
    7.2 % in pressure of it can have the other phase: under 0.3 % of the nodes that are not
    vapour, below the end of the line in pressure and temperature. Beside ice III the table has
    1 edge at 253 K, where the line is that of IAPWS: 10 nodes at 255 K differ there."""
    data, table = excerpt(), water()
    P, T = np.meshgrid(data['P'], data['T'], indexing='ij')
    ice_III = (P > 208.566e6) & (P < 3.548e8) & (T < 256.164)
    moved = ice_III & (P >= table.melting_pressure(T)) & (data['phase'] == 'liquid')
    assert 5 <= moved.sum() <= 15 and np.ptp(T[moved]) == 0.0
    judged = (data['phase'] != 'vapor') & (P < table.P[-1]) & (T < table.line_T[-1]) & ~moved
    solid = np.char.startswith(data['phase'][judged], 'solid')
    frozen = np.array([table.is_frozen(p, t) for p, t in zip(P[judged], T[judged])])
    wrong = np.flatnonzero(frozen != solid)
    off = np.log(P[judged][wrong] / table.melting_pressure(T[judged][wrong]))
    assert solid.size > 50_000 and 0.2 < solid.mean() < 0.8
    assert wrong.size < 0.003 * solid.size and np.abs(off).max() < 0.07


@pytest.mark.physics_invariant
def test_a_sea_surface_on_the_melting_line_is_split():
    """1 rounding step on each side of the melting line, thin and deep water split without an
    error, and all of it is ice: the ocean cannot get below the line that it stands on."""
    for T_surf in np.linspace(260.0, 620.0, 40):
        for side in (0.0, np.inf):
            P_gas = float(np.nextafter(water().melting_pressure(T_surf), side))
            for oceans in (1e-3, 1.0):
                layer = _split(oceans, P_gas=P_gas, T_surf=T_surf)
                assert layer.state in (wl.ICE_BELOW_OCEAN, wl.ICE_UNDER_GAS)
                assert layer.M_ice == pytest.approx(oceans * OCEAN, rel=1e-6)
                assert layer.P_ice_top == pytest.approx(P_gas, rel=1e-9)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('phase', ['vapor', 'solid-ice-Ih'])
def test_cold_water_under_thin_gas_is_ice(phase):
    """Below 611 Pa the ice of the table borders the vapour, or fills the row, and its edge is
    colder than 273 K. This edge is not a melting temperature: water at 260 K is ice there."""
    data = excerpt()
    thin, edge = [100.0, 200.0, 400.0], np.array([254.0, 261.0, 266.0])
    ice = data['T'] < edge[:, None]
    low = {key: np.repeat(data[key][:1], 3, axis=0) for key in ('rho', 's')}
    low |= {'P': thin, 'phase': np.where(ice, 'solid-ice-Ih', phase)}
    full = {key: np.concatenate([low[key], data[key]]) for key in low} | {'T': data['T']}
    table = wl.build_water_table(*columns(full))
    for P_gas in (0.0, 100.0, 300.0, 1.0e3, 1.0e5):
        cold, warm = (
            wl.split_water(table, OCEAN, P_gas, T, R_EARTH, G) for T in (260.0, 275.0)
        )
        assert cold is not None and (warm is None) == (P_gas < 690.0)  # it boils at 698 Pa
        assert (cold.state, cold.M_ice) == (wl.ICE_UNDER_GAS, pytest.approx(OCEAN))
        assert warm is None or (warm.state, warm.M_ice) == (wl.OCEAN, 0.0)


@pytest.mark.physics_invariant
def test_the_coldest_liquid_keeps_its_own_entropy():
    """Below 2 kbar of gas the liquid reaches 253 K. The isentrope leaves the sea surface
    without a jump in temperature, and a warmer surface puts the ice deeper. A liquid held at
    the coldest pure node (263 K) gives 617 MPa for each surface."""
    tops = []
    for T_surf in (256.0, 258.0, 260.0, 262.0, 264.0, 266.0):
        _, T, _ = water().isentrope(2.0e8, T_surf)
        assert 0.0 <= T[1] - T[0] < 0.2
        tops.append(wl._column(water(), 2.0e8, T_surf)[2])
    assert np.all(np.diff(tops) > 1.0e7)
    data = excerpt()  # the liquid nodes at 259 K, which the pure nodes leave out
    i, j = np.searchsorted(data['P'], [2.0e8, 3.0e8]), np.searchsorted(data['T'], 258.9)
    assert np.all(data['phase'][i, j] == 'liquid')
    for k in i:
        for grid, name, limit in (
            (water().s_liquid, 's', 30.0),
            (water().rho_liquid, 'rho', 5),
        ):
            row = np.interp(np.log(data['T'][j]), np.log(water().T), grid[k])
            assert row == pytest.approx(data[name][k, j], abs=limit)


@pytest.mark.physics_invariant
def test_isentrope_goes_through_the_nodes_of_the_table():
    """The density at the sea surface is that of the pure node there, and halfway between 2
    pressure nodes it is the mean of the 2, so the top uses the interval it lies in."""
    table = water()
    i, j = np.searchsorted(table.P, 1.0e8), np.searchsorted(table.T, 320.0)
    for k, top in ((i, table.P[i]), (i, np.sqrt(table.P[i] * table.P[i + 1]))):
        P, T, rho = table.isentrope(top, table.T[j])
        share = np.log(top / table.P[k]) / np.log(table.P[k + 1] / table.P[k])
        mean = (1 - share) * table.rho_liquid[k, j] + share * table.rho_liquid[k + 1, j]
        assert rho[0] == pytest.approx(mean, rel=1e-13)
        assert (P[0], T[0]) == (top, table.T[j]) and P[1] == table.P[k + 1]


@pytest.mark.physics_invariant
def test_shell_that_ends_on_a_phase_change_has_the_volume_of_the_upper_phase():
    """2 layers of constant density, 1000 over 1500 kg m-3, that meet at 1 GPa: the depth at
    loads just below, at and just above 1 GPa is the closed form of the upper layer. With the
    volume of the lower phase at the end point the depth is 1/60 of a level too small."""
    load = np.append(np.linspace(0.0, 1.0e9, 11), np.linspace(1.0e9, 2.0e9, 11))
    volume = np.repeat([1 / 1000, 1 / 1500], 11)
    for base in np.nextafter(1.0e9, [0.0, 1.0e9, 2.0e9]):
        depth = wl._shell(load, volume, base, R_EARTH, 10.0)[1][-1]
        assert depth == pytest.approx(1.0e5, rel=1e-12)
    x, depth, _ = wl._shell(load, volume, 1.6e9, R_EARTH, 10.0)
    assert depth[-1] == pytest.approx(1.0e5 + 4.0e4, rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'P_gas, T_surf',
    [
        pytest.param(1.0e7, 585.0, id='vapour-1-K-above-boiling'),
        pytest.param(1.0e7, 600.0, id='vapour'),
        pytest.param(1.0e7, 644.0, id='vapour-near-critical'),
        pytest.param(1.0e7, 700.0, id='vapour-above-critical'),
        pytest.param(1.0e5, 500.0, id='steam-at-1-bar'),
        pytest.param(0.0, 300.0, id='no-gas'),
        pytest.param(3.0e7, 648.0, id='1-K-above-critical'),
        pytest.param(1.0e8, 800.0, id='supercritical'),
        pytest.param(1.0e9, 5000.0, id='hotter-than-the-table'),
        pytest.param(1.0e5, 99.0, id='colder-than-the-table'),
    ],
)
def test_a_sea_surface_that_is_not_liquid_gives_no_split(caplog, P_gas, T_surf):
    """No ocean exists above the boiling point (584.1 K at 100 bar) and above the critical
    temperature, 647.1 K. The row is not evaluated and 1 warning says so. The liquid of the
    table, extrapolated, is still 490 kg m-3 at 600 K, so its density cannot tell."""
    assert _split(1.0, P_gas=P_gas, T_surf=T_surf) is None
    row = solved_row(1.0, T_surf=T_surf, P_gas=P_gas * 1e-5)
    with caplog.at_level(logging.WARNING, logger=WATER_LOG):
        _report(row)
    assert [row[key] for key in WATER_KEYS] == [0.0] * len(WATER_KEYS)
    assert len(caplog.records) == 1 and 'outside the range' in caplog.text


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'P_gas, T_surf, state',
    [
        pytest.param(1.0e7, 584.0, wl.OCEAN, id='just-below-boiling'),
        pytest.param(2.3e7, 647.0, wl.OCEAN, id='just-below-critical'),
        pytest.param(1.2e10, 660.0, wl.ICE_UNDER_GAS, id='ice-VII-above-critical'),
        pytest.param(1.0e5, 101.0, wl.ICE_UNDER_GAS, id='coldest-ice'),
    ],
)
def test_water_next_to_the_limits_of_the_range_is_split(P_gas, T_surf, state):
    """The range ends at the boiling point, at the critical temperature for a liquid and at
    100 K for ice, and not before them."""
    layer = _split(0.1, P_gas=P_gas, T_surf=T_surf)
    assert layer is not None and layer.state == state
    assert layer.M_ocean + layer.M_ice == pytest.approx(0.1 * OCEAN, rel=1e-9)
    assert layer.P_base > P_gas


@pytest.mark.physics_invariant
@pytest.mark.parametrize('T_surf', [280.0, 373.0, 500.0, 600.0, 640.0])
def test_an_ocean_in_balance_with_its_steam_is_liquid(T_surf):
    """A steam atmosphere holds the vapour pressure of its ocean, and the weight of the gas can
    come out lower after rain. The pressure of the AGNI column shows that the water does not
    boil; with a column 3 % below the vapour pressure it does."""
    P_sat = float(wl.vapour_pressure(T_surf))
    row = solved_row(1.0, T_surf=T_surf, P_gas=0.5e-5 * P_sat)
    held = _report(row | {'P_surf_clim': 1e-5 * P_sat})
    boiling = _report(row | {'P_surf_clim': 0.97e-5 * P_sat})
    assert (held['water_state'], boiling['water_state']) == (wl.OCEAN, wl.NOT_EVALUATED)
    assert held['P_gas'] == pytest.approx(0.5e-5 * P_sat, rel=1e-6)


def test_the_table_ends_inside_its_melting_line():
    """No pressure node lies below the last point of the melting line, where the line would
    keep its last temperature and an ocean could miss the ice."""
    table = water()
    assert table.line_P[-2] < table.P[-1] < table.line_P[-1]
    assert table.rho_ice.size == table.P.size == table.s_liquid.shape[0]


def test_split_without_water_and_beyond_the_table():
    """Less than 1 kg of water gives no layer, 1 kg gives an ocean that holds it, and water
    below the deepest pressure of the table gives None."""
    for mass in (0.0, 5e-324, 0.999):
        dry = wl.split_water(water(), mass, 1.0e7, 300.0, R_EARTH, G)
        assert dry == wl.WaterLayer(state=wl.NO_WATER)
    drop = wl.split_water(water(), 1.0, 5.0e9, 600.0, R_EARTH, G)
    assert (drop.state, drop.M_ocean) == (wl.OCEAN, 1.0)
    assert _split(5000) is None
    assert _split(1000).P_base < water().P[-1]


def test_an_inconsistent_split_raises():
    """The check refuses a split that loses 1e-6 of the water, has its base above its ice, or a
    depth that is negative or not finite."""
    good = _split(200)
    wl._assert_layer(good, 200 * OCEAN, 1.0e7)
    with pytest.raises(RuntimeError, match='Inconsistent water layer'):
        wl._assert_layer(good, 200 * OCEAN * (1.0 + 1e-6), 1.0e7)
    with pytest.raises(RuntimeError, match='Inconsistent water layer'):
        wl._assert_layer(good, 200 * OCEAN, 1.01 * good.P_ice_top)
    for depth in ('D_ocean', 'D_ice'):
        for value in (-1.0, np.nan, np.inf):
            bad = dataclasses.replace(good, **{depth: value})
            with pytest.raises(RuntimeError, match='Inconsistent water layer'):
                wl._assert_layer(bad, 200 * OCEAN, 1.0e7)


@pytest.mark.physics_invariant
def test_report_writes_the_split_and_the_pressure_of_the_gas():
    """120 oceans at 300 K below 100 bar: H and O of ocean and ice add up to the condensed
    water, and P_gas is the weight of the gas. Without the weight of the condensed CO2 it
    would be 98 bar higher; P_surf_clim (40 bar) is not the weight of the gas."""
    row = _report(solved_row(120, other={'CO2': 1.0e6}))
    mass = 120 * OCEAN
    share_H = 2 * element_mmw['H'] / (2 * element_mmw['H'] + element_mmw['O'])
    assert row['P_gas'] == pytest.approx(100.0, rel=1e-9)
    assert row['H_kg_ocean'] + row['H_kg_ice'] == pytest.approx(share_H * mass, rel=1e-9)
    assert row['O_kg_ocean'] + row['O_kg_ice'] == pytest.approx((1 - share_H) * mass, rel=1e-9)
    assert row['water_state'] == wl.ICE_BELOW_OCEAN
    assert row['P_ice_top'] == pytest.approx(2.265e9, rel=0.01)  # [Pa], not bar
    assert row['T_ice_top'] == pytest.approx(363.0, abs=2.0)
    # The weight of the ocean on the sphere at its middle depth, at 1250 kg m-3 on average
    dP, D_ice = row['P_ice_top'] - 1.0e7, row['D_ice_layer']
    middle = R_EARTH + D_ice + 0.5 * dP / (1250 * G)
    ocean = row['H_kg_ocean'] + row['O_kg_ocean']
    assert ocean == pytest.approx(4 * np.pi * middle**2 * dP / G, rel=5e-3)
    # The ice over the sphere at the density of ice VII, 1520 to 1560 kg m-3
    ice = row['H_kg_ice'] + row['O_kg_ice']
    assert D_ice == pytest.approx(ice / (4 * np.pi * R_EARTH**2 * 1540), rel=0.03)


@pytest.mark.physics_invariant
def test_condensed_water_is_at_most_the_water_outside_the_interior():
    """AGNI can report more of a condensate than the row holds. The excess is not split, and
    its weight stays with the gas, so gas, ocean and ice still weigh P_surf."""
    row = solved_row(50, other={'CO2': 1.0e6})
    area = 4 * np.pi * R_EARTH**2
    row |= {'H2O_kg_atm': 40 * OCEAN, 'CO2_kg_atm': 0.25e6 * area}
    _report(row)
    water_mass = sum(row[f'{e}_kg_{part}'] for e in 'HO' for part in ('ocean', 'ice'))
    assert water_mass == pytest.approx(40 * OCEAN, rel=1e-9)
    assert row['H_kg_ice'] == pytest.approx(0.0, abs=1.0)
    gas = row['P_surf'] - 1e-5 * G * (40 * OCEAN / area + 0.25e6)
    assert row['P_gas'] == pytest.approx(gas, rel=1e-9)
    assert row['P_gas'] > 2000.0  # 100 bar with the excess taken off


def test_condensate_heavier_than_the_surface_pressure_leaves_no_gas():
    """P_surf of the row can be below the weight of its condensate. The gas then has the
    pressure 0, not a negative one, and the water is split all the same."""
    row = _report(solved_row(120) | {'P_surf': 10.0})
    assert row['P_gas'] == 0.0
    assert row['water_state'] == wl.ICE_BELOW_OCEAN


@pytest.mark.parametrize('key', ['CO2_ocean', 'CO2_kg_atm'])
def test_a_negative_condensate_has_no_weight(key):
    """A condensate below 0 does not add its weight to the pressure of the gas."""
    row = _report(solved_row(120) | {'CO2_ocean': 1.0e6, 'CO2_kg_atm': 1.0e21} | {key: -1.0e21})
    assert row['P_gas'] == pytest.approx(100.0, rel=1e-9)
    assert row['water_state'] == wl.ICE_BELOW_OCEAN


@pytest.mark.parametrize(
    'oceans, state', [(0, wl.NO_WATER), (50, wl.OCEAN), (120, 3), (900, 3)]
)
def test_report_changes_no_other_column(oceans, state):
    """The report writes its own columns only; every other value keeps its bits."""
    row = solved_row(oceans) | {'M_atm': 0.1 + 0.2, 'F_int': -0.0, 'F_tidal': np.nan}
    before = dict(row)
    bits = np.array(list(before.values())).tobytes()
    _report(row)
    assert [k for k in row if k not in WATER_KEYS] == list(before)
    assert np.array([row[k] for k in before]).tobytes() == bits
    assert set(row) - set(before) == set(WATER_KEYS)
    assert row['water_state'] == state


@pytest.mark.parametrize(
    'options, change',
    [
        pytest.param({'water_layer': 'off'}, {}, id='option-off'),
        pytest.param({'module': 'janus'}, {}, id='no-agni'),
        pytest.param({}, {'H2O_ocean': np.nan}, id='failed-atmosphere-solve'),
        pytest.param({}, {'T_surf': np.inf}, id='infinite-temperature'),
        pytest.param({}, {'T_surf': 0.0}, id='zero-temperature'),
        pytest.param({}, {'H2O_kg_atm': np.nan}, id='unknown-inventory'),
        pytest.param({}, {'CO2_ocean': np.nan}, id='unknown-other-condensate'),
        pytest.param({}, {'H2O_ocean': np.inf}, id='infinite-condensate'),
        pytest.param({}, {'CO2_kg_atm': np.inf}, id='infinite-other-inventory'),
        pytest.param({}, {'P_surf': -np.inf}, id='infinite-negative-pressure'),
        pytest.param({}, {'P_surf': -100.0}, id='negative-pressure'),
        pytest.param({}, {'P_surf_clim': np.nan}, id='unknown-column-pressure'),
        pytest.param({}, {'gravity': 0.0}, id='zero-gravity'),
        pytest.param({}, {'gravity': -9.81}, id='negative-gravity'),
        pytest.param({}, {'R_int': np.inf}, id='infinite-radius'),
        pytest.param({}, {'R_int': 0.0}, id='zero-radius'),
        pytest.param({}, {'H2O_ocean': 1e12, 'H2O_kg_atm': 1e27, 'P_surf': 1e9}, id='too-deep'),
    ],
)
def test_a_row_that_is_not_evaluated_holds_zeros(options, change):
    """Columns of an earlier step do not survive in a row that the report does not evaluate."""
    row = solved_row(120) | dict.fromkeys(WATER_KEYS, 7.0) | change
    _report(row, **options)
    assert [row[key] for key in WATER_KEYS] == [0.0] * len(WATER_KEYS)
    assert row['water_state'] == wl.NOT_EVALUATED


@pytest.mark.parametrize(
    'row, text',
    [
        pytest.param(solved_row(120), 'below the ocean', id='below-ocean'),
        pytest.param(solved_row(5, T_surf=250.0), 'directly under the gas', id='under-gas'),
    ],
)
def test_ice_gives_1_warning_per_run(caplog, row, text):
    """The first row with ice warns; later rows of the same run and rows without ice do not."""
    warned = set()
    with caplog.at_level(logging.WARNING, logger=WATER_LOG):
        _report(solved_row(20), warned)
        assert not caplog.records
        _report(dict(row), warned)
        _report(dict(row), warned)
    assert len(caplog.records) == 1
    assert text in caplog.text and 'only reports' in caplog.text
    assert warned == {'ice'}


def test_a_rejected_atmosphere_solve_writes_its_ice_and_does_not_warn(caplog):
    """The columns of a rejected row hold the split, and the 1 warning of the run waits for a
    converged row."""
    warned = set()
    with caplog.at_level(logging.WARNING, logger=WATER_LOG):
        row = _report(solved_row(120) | {'atm_converged': -1.0}, warned)
        assert (row['water_state'], warned) == (wl.ICE_BELOW_OCEAN, set())
        _report(solved_row(120), warned)
    assert len(caplog.records) == 1 and warned == {'ice'}


@pytest.mark.parametrize('error', [RuntimeError, ValueError, FloatingPointError, IndexError])
def test_a_failed_split_costs_the_report_only(caplog, error):
    """A split that fails its own check, or in any other way, leaves the 9 columns at 0. The
    run goes on, and only the first such row warns, with the reason."""
    warned = set()
    with (
        patch.object(wl, 'split_water', side_effect=error('no closure')) as split,
        caplog.at_level(logging.WARNING, logger=WATER_LOG),
    ):
        for _ in range(3):
            row = _report(solved_row(120) | dict.fromkeys(WATER_KEYS, 7.0), warned)
            assert [row[key] for key in WATER_KEYS] == [0.0] * len(WATER_KEYS)
    assert split.call_count == 3
    assert len(caplog.records) == 1 and 'no closure' in caplog.text
    assert warned == {'split'}


def test_a_rejected_atmosphere_solve_does_not_use_up_the_range_warning(caplog):
    """Water outside the range of the table warns on the first converged row only."""
    warned, row = set(), solved_row(1, T_surf=700.0)
    with caplog.at_level(logging.WARNING, logger=WATER_LOG):
        _report(row | {'atm_converged': -1.0}, warned)
        assert (caplog.records, warned) == ([], set())
        _report(row, warned)
    assert 'outside the range' in caplog.text and warned == {'range'}


@pytest.fixture
def data_folder(monkeypatch, tmp_path):
    """An empty data folder, and the list of the files that something tries to download."""
    monkeypatch.setenv('FWL_DATA', str(tmp_path))
    monkeypatch.setattr('proteus.utils.data.FWL_DATA_DIR', tmp_path)
    downloads = []
    monkeypatch.setattr(
        'fwl_io.fetch.Fetcher._download', lambda self, *args, **kw: downloads.append(args)
    )
    folder = dataset_dir('interior.eos.paleos_h2o')
    assert tmp_path in folder.parents
    return folder, downloads


@pytest.mark.parametrize('text', [None, '1e5 300 cut'])
def test_a_table_that_cannot_be_read_gives_1_warning_and_no_split(caplog, data_folder, text):
    """Offline without the table, or with a damaged one, the run goes on without a download:
    1 warning names the command that gets the table. A run without condensed water does not
    look for the table."""
    folder, downloads = data_folder
    if text is not None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / wl.WATER_TABLE).write_text(text)
    warned = set()
    with caplog.at_level(logging.WARNING, logger=WATER_LOG):
        dry = solved_row(0)
        wl.report_water_layer(config(), dry, warned)
        assert (dry['water_state'], warned) == (wl.NO_WATER, set())
        for _ in range(2):
            row = solved_row(120)
            wl.report_water_layer(config(), row, warned)
            assert row['water_state'] == wl.NOT_EVALUATED
    assert len(caplog.records) == 1
    assert 'fwl-io fetch --key interior.eos.paleos_h2o' in caplog.text
    assert downloads == []


@pytest.mark.parametrize(
    'text, reason',
    [
        ('1e5 300 cut', 'could not convert'),
        ('1e5 300 997 0 390 1 1 1 1 liquid', 'no melting line'),
    ],
)
def test_a_table_that_cannot_be_parsed_gives_1_warning(caplog, tmp_path, text, reason):
    """A cut line fails in the reader and a table of 1 node in the builder. Both cost the
    report only."""
    path = tmp_path / 'water.dat'
    path.write_text(text)
    warned, row = set(), solved_row(120)
    with (
        patch('proteus.data.fetch_dataset_file', return_value=path),
        caplog.at_level(logging.WARNING, logger=WATER_LOG),
    ):
        wl.report_water_layer(config(offline=False), row, warned)
    assert (row['water_state'], warned) == (wl.NOT_EVALUATED, {'table'})
    assert 'cannot be read' in caplog.text and reason in caplog.text


@pytest.mark.parametrize('error', [KeyError, RuntimeError, MemoryError, OSError, ValueError])
def test_a_failed_fetch_is_tried_once_and_does_not_stop_the_run(caplog, error):
    """Every failure to get the table costs the report only: 1 warning, 1 try for the run."""
    warned = set()
    with (
        patch('proteus.data.fetch_dataset_file', side_effect=error('no table')) as fetch,
        caplog.at_level(logging.WARNING, logger=WATER_LOG),
    ):
        for _ in range(3):
            row = solved_row(120)
            wl.report_water_layer(config(offline=False), row, warned)
            assert row['water_state'] == wl.NOT_EVALUATED
    assert fetch.call_count == 1
    assert len(caplog.records) == 1 and 'no table' in caplog.text


@pytest.mark.parametrize('offline', [True, False])
def test_the_table_is_fetched_only_online(offline, tmp_path):
    """An offline run reads the table in place; an online run asks fwl-io for the file first.
    Both do this once: fwl-io hashes the 240 MB on each call, 0.4 s for each row with water."""
    warned = set()
    path = tmp_path / 'paleos_water_eos_table_pt.dat'
    path.write_text('')
    with (
        patch('proteus.data.fetch_dataset_file', return_value=path) as fetch,
        patch('proteus.data.dataset_dir', return_value=tmp_path),
        patch('zalmoxis.eos.registry_guard.verify_digest'),
        patch.object(wl, 'read_water_table', return_value='table') as read,
    ):
        assert [wl._load_table(offline, warned) for _ in range(3)] == ['table'] * 3
    read.assert_called_once_with(str(path))
    calls = [call.args for call in fetch.call_args_list]
    assert calls == ([] if offline else [('interior.eos.paleos_h2o', wl.WATER_TABLE)])


def test_reader_takes_the_columns_of_the_text_table(tmp_path):
    """The reader picks P, T, rho, s and phase from the 16 columns of the PALEOS layout and
    gives the same melting line as the arrays. Entropy is column 5, after the energy."""
    part = columns(excerpt(), slice(400, 780), slice(14, 40))
    path = tmp_path / 'water.dat'
    with path.open('w') as f:
        f.write('# header\n')
        for P, T, rho, s, phase in zip(*part):
            f.write(f'{P:.10e} {T:.10e} {rho} -1.0 {s} 1 2 3 4 {phase} 0.018 0 0 5 6 7\n')
    table, direct = wl.read_water_table(str(path)), wl.build_water_table(*part)
    np.testing.assert_allclose(table.line_P, direct.line_P, rtol=1e-9)
    np.testing.assert_allclose(table.s_liquid, direct.s_liquid, rtol=1e-6)
    assert table.line_P.size > 10


def test_builder_refuses_a_table_with_a_hole_or_without_ice():
    """A missing node and a table that never freezes stop the build."""
    P, T, rho, s, phase = columns(excerpt())
    with pytest.raises(ValueError, match='full rectangle'):
        wl.build_water_table(P[1:], T[1:], rho[1:], s[1:], phase[1:])
    with pytest.raises(ValueError, match='no melting line'):
        wl.build_water_table(P, T, rho, s, np.full(P.size, 'liquid'))


def test_columns_are_declared_and_resume_as_zero():
    """Each water column is in the helpfile schema, and an older run resumes without it."""
    assert set(WATER_KEYS) <= set(GetHelpfileKeys())
    assert set(WATER_KEYS) <= set(_DIAGNOSTIC_KEYS)


@pytest.mark.parametrize('value', ['on', 'active', '', 'Report', True, 1, None, float('nan')])
def test_option_refuses_other_values(value):
    """``outgas.water_layer`` takes 'off' and 'report'; the default reports."""
    assert Outgas().water_layer == 'report'
    assert Outgas(water_layer='off').water_layer == 'off'
    with pytest.raises((ValueError, TypeError)):
        Outgas(water_layer=value)
