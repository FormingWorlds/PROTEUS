"""Tests for ``proteus.outgas.mass_factor``, the gas mass per surface pressure.

Invariants: a pressure and a gas mass stay tied by ``M = c 4 pi R_int^2 P / g`` in every place
of the outgassing step; a new factor moves the pressures and no mass; a flat layer gives the
factor 1.

See also:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from proteus.atmos_clim.gas_shell import agni_mass_factor, shell_mass_factor
from proteus.outgas.binodal import apply_binodal_h2
from proteus.outgas.calliope import construct_options
from proteus.outgas.dummy import calc_surface_pressures_dummy
from proteus.outgas.mass_factor import (
    column_factor,
    gas_gravity,
    log_mass_rule,
    update_mass_factor,
)
from proteus.outgas.wrapper import run_crystallized
from proteus.utils.constants import const_G, const_R, element_list, gas_list
from proteus.utils.coupler import ReadHelpfileFromCSV, ZeroHelpfileRow
from tests.atmos_clim.test_gas_shell import agni_column

from ._calliope_helpers import _element_mode_config, _surface_pressure_hf_row

pytest.importorskip('hypothesis')

from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

R_INT = 6.371e6  # m
GRAVITY = 9.81  # m s-2
AREA = 4.0 * math.pi * R_INT**2  # m2
FACTORS = st.floats(0.5, 20.0)


def _config(spherical=True, outgas='calliope', atmos='agni'):
    """Config stand-in with the settings that select the gas mass."""
    return SimpleNamespace(
        outgas=SimpleNamespace(spherical_mass=spherical, module=outgas),
        atmos_clim=SimpleNamespace(module=atmos),
        escape=SimpleNamespace(effective_reservoir='outgas'),
    )


def _row(**over):
    """Row of 300 bar of H2O and 100 bar of CO2 in balance with the flat mass."""
    row = {k: 0.0 for e in element_list for k in (f'{e}_kg_atm', f'{e}_kg_total')}
    for s in gas_list:
        row |= {f'{s}_{q}': 0.0 for q in ('kg_atm', 'mol_atm', 'bar', 'vmr')}
    row |= {'H2O_bar': 300.0, 'CO2_bar': 100.0, 'H2O_vmr': 0.75, 'CO2_vmr': 0.25}
    row |= {'P_surf': 400.0, 'P_vol': 400.0, 'P_vap': 0.0, 'atm_kg_per_mol': 0.0245}
    row |= {'R_int': R_INT, 'gravity': GRAVITY, 'M_atm': 400e5 * AREA / GRAVITY}
    row |= {'atm_mass_factor': 1.0, 'atm_extended': 0.0, 'atm_mass_factor_used': 1.0}
    row |= {'O_kg_seed': 3.0e21, 'M_vol_atm': row['M_atm']}
    return row | over


@pytest.mark.parametrize(
    'config, column, expected',
    [
        (_config(), {}, 1.7),
        (_config(spherical=False), {}, 1.0),
        (_config(outgas='atmodeller'), {}, 1.0),
        (_config(outgas='dummy'), {}, 1.7),
        (_config(atmos='janus'), {}, 1.0),
        (_config(atmos='dummy'), {}, 1.0),
        (_config(), {'atm_extended': 1.0}, 1.0),
        (_config(), {'atm_extended': math.nan}, 1.0),
        (_config(), {'atm_mass_factor': 0.0}, 1.0),
    ],
    ids=[
        'shell',
        'switched-off',
        'atmodeller',
        'simple-outgassing',
        'janus-after-agni',
        'simple-atmosphere-after-agni',
        'open-end',
        'unreadable-flag',
        'no-column-yet',
    ],
)
def test_factor_of_the_column_is_used_only_where_it_applies(config, column, expected):
    """The outgassing takes the factor of the last column, and 1 with the setting off, with
    atmodeller, with an atmosphere module other than AGNI (also when a resumed row holds a
    factor of AGNI), for a column without a clear end and before the first column."""
    row = _row(atm_mass_factor=1.7) | column
    assert column_factor(config, row) == pytest.approx(expected, rel=1e-15)
    update_mass_factor(config, row, initial=False)
    assert row['atm_mass_factor_used'] == pytest.approx(expected, rel=1e-15)
    assert gas_gravity(row) == pytest.approx(GRAVITY / expected, rel=1e-15)
    assert row['gravity'] == pytest.approx(GRAVITY, rel=1e-15)


def test_a_row_without_the_columns_reads_as_a_flat_layer():
    """A row of an older helpfile, without the three columns, gives the flat layer."""
    row = _row()
    for key in ('atm_mass_factor', 'atm_extended', 'atm_mass_factor_used'):
        del row[key]
    before = dict(row)
    assert gas_gravity(row) == pytest.approx(GRAVITY, rel=1e-15)
    update_mass_factor(_config(), row, initial=True)
    assert row == before | {'atm_mass_factor_used': 1.0}


@pytest.mark.physics_invariant
@pytest.mark.parametrize('key', ['atm_mass_factor', 'atm_mass_factor_used'])
@settings(max_examples=30, deadline=None)
@given(value=st.floats(max_value=0.0, exclude_max=True) | st.sampled_from([math.nan, math.inf]))
@example(value=-1.0)
def test_a_stored_factor_that_is_no_factor_stops_the_run(key, value):
    """A negative or non-finite factor of a damaged helpfile would give negative or undefined
    pressures. The step stops with the name of the column and leaves the row as it was."""
    row = _row() | {key: value}
    before = dict(row)
    with pytest.raises(ValueError, match=key):
        update_mass_factor(_config(), row, initial=False)
    assert repr(row) == repr(before)


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None)
@given(old=FACTORS, new=FACTORS, vapour=st.floats(0.0, 500.0))
@example(old=1.0, new=2.0, vapour=0.0)
def test_new_factor_moves_every_pressure_and_no_mass(old, new, vapour):
    """The gas mass of a row in balance, c A P / g, is the same before and after a change of
    the factor, for the total and for each gas; masses and mixing ratios do not move."""
    row = _row(
        atm_mass_factor_used=old, atm_mass_factor=new, P_vap=vapour, P_surf=400.0 + vapour
    )
    row['SiO_bar'] = vapour
    before = dict(row)
    update_mass_factor(_config(), row, initial=False)
    pressures = ('P_surf', 'P_vol', 'P_vap', 'H2O_bar', 'CO2_bar', 'SiO_bar')
    for key in pressures:
        assert row[key] * new == pytest.approx(before[key] * old, rel=1e-12, abs=1e-290)
    changed = {k for k in row if row[k] != before[k]}
    assert changed <= {*pressures, 'atm_mass_factor_used'}
    assert row['P_surf'] == pytest.approx(row['P_vol'] + row['P_vap'], rel=1e-12)


@pytest.mark.parametrize(
    'initial, factor, seed', [(True, 1.7, 0.0), (True, 1.0, 3.0e21), (False, 1.7, 3.0e21)]
)
def test_only_a_new_factor_in_the_init_stage_seeds_the_oxygen_again(initial, factor, seed):
    """The oxygen budget starts at the configured fO2 for the gas mass in use. A new factor
    clears it while the run starts, and never after that."""
    row = _row(atm_mass_factor=factor)
    update_mass_factor(_config(), row, initial=initial)
    assert row['O_kg_seed'] == pytest.approx(seed, rel=1e-15)
    assert row['atm_mass_factor_used'] == pytest.approx(factor, rel=1e-15)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('lost', [0.0, 0.1], ids=['no-escape', 'a-tenth-escapes'])
def test_frozen_atmosphere_follows_a_new_factor(lost):
    """On a frozen mantle no solve sets the pressure. It still follows the factor of the last
    column, and with escape the balance c A P / g holds the mass that is left."""
    row = _row(atm_mass_factor=1.5, esc_rate_total=1.0)
    row['esc_step_kg'] = lost * row['M_atm']
    mass = row['M_atm']
    update_mass_factor(_config(), row, initial=False)
    run_crystallized(_config(), row, dt=10.0)
    assert row['M_atm'] == pytest.approx((1.0 - lost) * mass, rel=1e-12)
    held = row['P_surf'] * 1e5 * AREA / gas_gravity(row)
    assert held == pytest.approx(row['M_atm'], rel=1e-12)
    assert row['P_surf'] == pytest.approx(400.0 * (1.0 - lost) / 1.5, rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('factor', [0.95, 1.0, 1.5, 2.0])
def test_calliope_gets_the_gravity_that_ties_the_shell_mass_to_the_pressure(factor):
    """CALLIOPE turns a pressure into a mass with P A / g. With the gravity it gets, that mass
    is the mass of the shell, and the gravity of the row does not change."""
    row = _surface_pressure_hf_row() | {'atm_mass_factor_used': factor}
    before = row['gravity']
    options = construct_options({}, _element_mode_config({}), row)
    assert options['gravity'] == pytest.approx(before / factor, rel=1e-15)
    assert row['gravity'] == pytest.approx(before, rel=1e-15)
    assert options['radius'] == pytest.approx(row['R_int'], rel=1e-15)


@pytest.mark.physics_invariant
def test_simple_outgassing_puts_the_same_gas_under_a_lower_pressure():
    """The module without chemistry releases the same gas mass at every factor; the pressure
    falls by the factor."""
    pressure, mass = [], []
    for factor in (1.0, 1.5):
        row = _row(
            atm_mass_factor_used=factor, Phi_global=0.5, T_magma=3000.0, H_kg_total=1.0e20
        )
        calc_surface_pressures_dummy({}, _config(), row, initial=True)
        pressure.append(row['P_surf'])
        mass.append(sum(row[f'{s}_kg_atm'] for s in gas_list))
        held = row['P_surf'] * 1e5 * AREA * factor / GRAVITY
        assert held == pytest.approx(mass[-1], rel=1e-12)
    assert mass[1] == pytest.approx(mass[0], rel=1e-14)
    assert pressure[1] == pytest.approx(pressure[0] / 1.5, rel=1e-14)


@pytest.mark.parametrize(
    'config, text',
    [
        (_config(), 'the shell of the last AGNI column (outgas.spherical_mass = true)'),
        (_config(spherical=False), 'a flat layer (outgas.spherical_mass = false)'),
        (_config(outgas='atmodeller'), 'a flat layer (atmodeller has no other geometry)'),
        (_config(atmos='janus'), 'a flat layer (only AGNI gives the mass of the shell'),
    ],
    ids=['shell', 'flat', 'atmodeller', 'janus'],
)
def test_log_names_the_gas_mass_in_use(config, text, caplog):
    """One line at the start names the value of the setting and the gas mass it gives."""
    with caplog.at_level(logging.INFO, logger='fwl.proteus.outgas.mass_factor'):
        log_mass_rule(config)
    assert len(caplog.records) == 1
    assert text in caplog.text


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mass_earth, mmw, p_flat', [(0.5, 0.004, 2e9), (1.0, 0.004, 3e9)])
def test_pressure_settles_although_the_factor_is_one_row_late(mass_earth, mmw, p_flat):
    """Each row takes the factor of the column before it. For much light gas on 0.5 and 1
    Earth mass the pressure settles within 1e-4 in 6 rows, without a growing swing."""
    r_int = R_INT * mass_earth**0.27
    gravity = const_G * 5.972e24 * mass_earth / r_int**2
    row = _row(P_surf=p_flat / 1e5, P_vol=p_flat / 1e5, gravity=gravity, R_int=r_int)
    pressures = []
    for _ in range(12):
        update_mass_factor(_config(), row, initial=False)
        pressures.append(row['P_surf'])
        p = np.geomspace(row['P_surf'] * 1e5, 1.0, 200)
        temp = np.maximum(3000.0 * (p / p[0]) ** 0.28, 800.0)
        factor, extended = shell_mass_factor(
            p, const_R * temp / mmw, r_int, gravity, r_max=1.5e9
        )
        assert not extended
        row['atm_mass_factor'] = factor
    steps = np.abs(np.diff(np.log(pressures)))
    assert pressures[-1] < 0.9 * pressures[0]
    assert np.all(steps[5:] < 1e-4)
    assert np.all(steps[1:5] < 0.5 * steps[:4])


@pytest.mark.physics_invariant
@pytest.mark.parametrize('p_flat, lam', [(5e3, 14.83), (5e4, 14.2), (5e4, 14.3)])
def test_flag_does_not_alternate_at_its_limit(p_flat, lam):
    """A light gas near the limit of the flag: at the lower pressure of the shell the gas
    pulls less on itself, which puts the flag back on. The run then keeps one state, so the
    pressure settles and does not swing by a factor of 1.4 in every second row."""
    row = _row(P_surf=p_flat, P_vol=p_flat)
    pressures = []
    for _ in range(8):
        update_mass_factor(_config(), row, initial=False)
        pressures.append(row['P_surf'])
        atmos, column_row = agni_column(p_ground=row['P_surf'] * 1e5, lam=lam)
        row['atm_mass_factor'], row['atm_extended'] = agni_mass_factor(atmos, column_row | row)
    assert pressures[3:] == pytest.approx([pressures[2]] * 5, rel=1e-3)
    assert np.sum(np.abs(np.diff(np.log(pressures))) > 0.1) <= 2


def test_resume_of_an_older_run_says_that_the_pressure_changes(caplog):
    """A helpfile without the columns continues on the shell mass. The log names the change
    of the law once, and stays silent when the run keeps the flat layer."""
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.mass_factor'):
        for config in (_config(), _config(spherical=False), _config(atmos='janus')):
            row = _row(atm_mass_factor=0.0, atm_mass_factor_used=0.0)
            for _ in range(2):
                update_mass_factor(config, row, initial=False)
        update_mass_factor(_config(), _row(atm_mass_factor_used=0.0), initial=True)
    assert len(caplog.records) == 1
    assert 'spherical_mass = false' in caplog.text


def test_h2_from_an_unmixed_melt_uses_the_mass_of_the_shell(monkeypatch):
    """The hydrogen that leaves an unmixed melt adds its mass over the shell to the pressure,
    not its mass over a flat layer. A tenth of 1e21 kg stays in the gas."""
    monkeypatch.setattr('zalmoxis.binodal.rogers2025_suppression_weight', lambda **_: 0.9)
    config = _config()
    config.outgas.calliope = SimpleNamespace(is_included=lambda s: s == 'H2')
    pressure = []
    for factor in (1.0, 1.5):
        row = _row(
            atm_mass_factor_used=factor, T_magma=3000.0, H2_kg_total=1.0e21, M_mantle=4.0e24
        )
        apply_binodal_h2(row, config)
        assert row['H2_kg_atm'] == pytest.approx(1.0e20, rel=1e-12)
        pressure.append(row['H2_bar'])
    assert pressure[0] == pytest.approx(1.0e20 * GRAVITY / AREA / 1e5, rel=1e-12)
    assert pressure[1] == pytest.approx(pressure[0] / 1.5, rel=1e-12)


@pytest.mark.parametrize('stored', [True, False], ids=['with-columns', 'older-helpfile'])
def test_resumed_run_takes_the_factor_of_the_last_row(tmp_path, stored):
    """The first step after a resume uses the factor that the last row holds, as the run
    without a break does. A helpfile without the columns starts from the flat layer."""

    @settings(max_examples=25, deadline=None)
    @given(factor=FACTORS, extended=st.sampled_from([0.0, 1.0]), used=FACTORS)
    @example(factor=1.7, extended=0.0, used=1.6)
    def check(factor, extended, used):
        row = ZeroHelpfileRow() | {'gravity': GRAVITY, 'P_surf': 400.0, 'P_vol': 400.0}
        row |= {'atm_mass_factor': factor, 'atm_extended': extended}
        row['atm_mass_factor_used'] = used
        table = pd.DataFrame([row])
        if not stored:
            table = table.drop(
                columns=['atm_mass_factor', 'atm_extended', 'atm_mass_factor_used']
            )
        table.to_csv(tmp_path / 'runtime_helpfile.csv', sep='\t', index=False)
        resumed = ReadHelpfileFromCSV(str(tmp_path)).iloc[-1].to_dict()
        for r in (row, resumed):
            update_mass_factor(_config(), r, initial=False)
        factor, pressure = (
            (row['atm_mass_factor_used'], row['P_surf']) if stored else (1.0, 400.0)
        )
        assert resumed['atm_mass_factor_used'] == factor
        assert resumed['P_surf'] == pressure

    check()
