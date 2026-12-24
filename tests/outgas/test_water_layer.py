"""Tests of ``proteus.outgas.water_layer``: ocean and ice in the condensed water of a planet.

Invariants checked: the ocean and the ice hold the condensed water, for H and for O; the
pressure rises from the gas over the top of the ice to the rock; the report changes no other
column of the row. The published cases are in ``test_water_layer_validation.py``.
"""

from __future__ import annotations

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
    ],
)
def test_water_that_is_ice_at_the_sea_surface_counts_as_ice(P_gas, T_surf, state):
    """10 oceans are ice in full where the table is solid at the surface, and liquid
    elsewhere. A test of the ocean base alone calls the 3 GPa case an ocean."""
    layer = _split(10, P_gas=P_gas, T_surf=T_surf)
    ice = state == wl.ICE_UNDER_GAS
    assert layer.state == state
    assert (layer.M_ice, layer.M_ocean) == pytest.approx(
        (10 * OCEAN * ice, 10 * OCEAN * (not ice))
    )
    assert (layer.P_ice_top, layer.T_ice_top) == ((P_gas, T_surf) if ice else (0.0, 0.0))
    assert (layer.D_ice > 5.0e3) == ice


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
    """The check refuses a split that loses 1e-6 of the water or has its base above its ice."""
    good = _split(200)
    wl._assert_layer(good, 200 * OCEAN, 1.0e7)
    with pytest.raises(RuntimeError, match='Inconsistent water layer'):
        wl._assert_layer(good, 200 * OCEAN * (1.0 + 1e-6), 1.0e7)
    with pytest.raises(RuntimeError, match='Inconsistent water layer'):
        wl._assert_layer(good, 200 * OCEAN, 1.01 * good.P_ice_top)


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


def test_condensed_water_is_at_most_the_water_outside_the_interior():
    """AGNI can report more condensed water than the row holds; the excess is not split."""
    row = solved_row(50)
    row['H2O_kg_atm'] = 40 * OCEAN
    _report(row)
    assert row['H_kg_ocean'] + row['O_kg_ocean'] == pytest.approx(40 * OCEAN, rel=1e-9)
    assert row['H_kg_ice'] + row['O_kg_ice'] == pytest.approx(0.0, abs=1.0)


@pytest.mark.parametrize(
    'oceans, state', [(0, wl.NO_WATER), (50, wl.OCEAN), (120, 3), (900, 3)]
)
def test_report_changes_no_other_column(oceans, state):
    """The report writes its own columns only; every other value keeps its bits."""
    row = solved_row(oceans) | {'M_atm': 0.1 + 0.2, 'T_magma': 1500.0}
    before = dict(row)
    _report(row)
    assert {k: v for k, v in row.items() if k not in WATER_KEYS} == before
    assert set(row) - set(before) == set(WATER_KEYS)
    assert row['water_state'] == state


@pytest.mark.parametrize(
    'options, change',
    [
        pytest.param({'water_layer': 'off'}, {}, id='option-off'),
        pytest.param({'module': 'janus'}, {}, id='no-agni'),
        pytest.param({}, {'H2O_ocean': np.nan}, id='failed-atmosphere-solve'),
        pytest.param({}, {'T_surf': np.inf}, id='infinite-temperature'),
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


@pytest.mark.parametrize('text', [None, '', '1e5 300 cut', '1e5 300 997 0 390 1 1 1 1 liquid'])
def test_a_table_that_cannot_be_read_gives_1_warning_and_no_split(
    caplog, monkeypatch, tmp_path, text
):
    """Offline without the table, or with a damaged one, the run goes on: 1 warning names the
    command that gets it. A run without condensed water does not look for the table."""
    monkeypatch.setenv('FWL_DATA', str(tmp_path))
    if text is not None:
        path = dataset_dir('interior.eos.paleos_h2o') / wl.WATER_TABLE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        monkeypatch.setattr('zalmoxis.eos.interpolation.require_eos_file', lambda path: None)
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


@pytest.mark.parametrize('offline', [True, False])
def test_the_table_is_fetched_only_online(offline, tmp_path):
    """An offline run reads the table in place; an online run asks fwl-io for the file first.
    Both do this once: fwl-io hashes the 240 MB on each call, 0.4 s for each row with water."""
    warned = set()
    with (
        patch('proteus.data.fetch_dataset_file') as fetch,
        patch('proteus.data.dataset_dir', return_value=tmp_path),
        patch.object(wl, 'read_water_table', return_value='table') as read,
    ):
        assert [wl._load_table(offline, warned) for _ in range(3)] == ['table'] * 3
    read.assert_called_once_with(str(tmp_path / 'paleos_water_eos_table_pt.dat'))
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
