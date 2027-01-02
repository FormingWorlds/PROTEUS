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

from proteus.atmos_clim.gas_shell import EXTENDED_SLOPE, shell_mass_factor
from proteus.atmos_clim.shell_profile import ShellProfile, factor_at_pressure, shell_profile
from proteus.outgas.binodal import apply_binodal_h2
from proteus.outgas.calliope import construct_options
from proteus.outgas.dummy import calc_surface_pressures_dummy
from proteus.outgas.mass_factor import (
    MASS_TOL,
    PASS_WEIGHT,
    column_factor,
    find_mass_factor,
    gas_gravity,
    log_mass_rule,
    next_factor,
    settle_mass_factor,
    update_mass_factor,
    warn_flat_layer,
)
from proteus.outgas.wrapper import run_crystallized
from proteus.utils.constants import const_G, const_R, element_list, gas_list
from proteus.utils.coupler import ReadHelpfileFromCSV, ZeroHelpfileRow
from tests.atmos_clim.test_gas_shell import G_EARTH, R_EARTH, agni_column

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
    """Row of 300 bar of H2O and 100 bar of CO2 over the gas mass that belongs to it."""
    row = {k: 0.0 for e in element_list for k in (f'{e}_kg_atm', f'{e}_kg_total')}
    for s in gas_list:
        row |= {f'{s}_{q}': 0.0 for q in ('kg_atm', 'mol_atm', 'bar', 'vmr')}
    row |= {'H2O_bar': 300.0, 'CO2_bar': 100.0, 'H2O_vmr': 0.75, 'CO2_vmr': 0.25}
    row |= {'P_surf': 400.0, 'P_vol': 400.0, 'P_vap': 0.0, 'atm_kg_per_mol': 0.0245}
    row |= {'R_int': R_INT, 'gravity': GRAVITY, 'O_kg_seed': 3.0e21}
    row |= {'atm_mass_passes': 0.0, 'atm_mass_unsettled': 0.0}
    row |= {'atm_mass_factor': 1.0, 'atm_extended': 0.0, 'atm_mass_factor_used': 1.0} | over
    mass = row['P_surf'] * 1e5 * 4.0 * math.pi * row['R_int'] ** 2 / gas_gravity(row)
    moles = mass / row['atm_kg_per_mol']
    row |= {'H2O_kg_atm': 0.75 * moles * 0.018, 'CO2_kg_atm': 0.25 * moles * 0.044}
    return row | {'M_atm': mass, 'M_vol_atm': mass} | over


@pytest.mark.parametrize(
    'config, column, expected',
    [
        (_config(), {}, 1.7),
        (_config(spherical=False), {}, 1.0),
        (_config(outgas='atmodeller'), {}, 1.0),
        (_config(outgas='dummy'), {}, 1.7),
        (_config(atmos='janus'), {}, 1.0),
        (_config(atmos='dummy'), {}, 1.0),
        (_config(), {'atm_extended': 1.0}, 1.7),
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
        'no-column-yet',
    ],
)
def test_factor_of_the_column_is_used_only_where_it_applies(config, column, expected):
    """The outgassing takes the factor of the last column, and 1 with the setting off, with
    atmodeller, with an atmosphere module other than AGNI (also when a resumed row holds a
    factor of AGNI) and before the first column. A column without a clear end keeps its factor."""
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
    assert row == pytest.approx(before | {'atm_mass_factor_used': 1.0}, rel=1e-14)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('key', ['atm_mass_factor', 'atm_mass_factor_used'])
@settings(max_examples=30, deadline=None)
@given(value=st.floats(max_value=0.0, exclude_max=True) | st.sampled_from([math.nan, math.inf]))
@example(value=-1.0)
def test_a_stored_factor_that_is_no_factor_stops_the_run(key, value):
    """A negative or non-finite factor of a damaged helpfile would give negative or undefined
    pressures. The step stops, names the 2 columns and leaves the row as it was."""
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
@settings(max_examples=40, deadline=None)
@given(size=st.floats(0.95, 1.05), old=FACTORS, new=FACTORS)
@example(size=0.99, old=1.6, new=1.4)
def test_frozen_atmosphere_keeps_its_mass_on_a_planet_that_changes_size(size, old, new):
    """The planet shrinks or grows at a fixed interior mass while the mantle is frozen. The
    pressure then follows g / R^2 as well as the factor, and the mixture stays the same.
    The ratio of the factors alone misses the mass by 4 % for a radius 1 % smaller."""
    row = _row(atm_mass_factor_used=old, atm_mass_factor=new)
    row['R_int'] *= size
    row['gravity'] /= size**2
    mass = row['M_atm']
    update_mass_factor(_config(), row, initial=False)
    run_crystallized(_config(), row, dt=10.0)
    area = 4.0 * math.pi * row['R_int'] ** 2
    assert row['P_surf'] * 1e5 * area / gas_gravity(row) == pytest.approx(mass, rel=1e-12)
    assert row['H2O_bar'] + row['CO2_bar'] == pytest.approx(row['P_surf'], rel=1e-12)
    assert row['H2O_bar'] == pytest.approx(0.75 * row['P_surf'], rel=1e-12)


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
        row['atm_mass_factor'], growth = shell_mass_factor(
            p, const_R * temp / mmw, r_int, gravity, r_max=1.5e9
        )
        assert growth < EXTENDED_SLOPE
    steps = np.abs(np.diff(np.log(pressures)))
    assert pressures[-1] < 0.9 * pressures[0]
    assert np.all(steps[5:] < 1e-4)
    assert np.all(steps[1:5] < 0.5 * steps[:4])


def _column(row, lam, kappa=0.0, cold=1.0):
    """AGNI stand-in above ``row`` and the profile that the run keeps of it. ``lam`` [1] is the
    ground radius in scale heights at the ground; the temperature follows ``(p/P_surf)**kappa``
    down to the share ``cold``."""
    atmos, _ = agni_column(p_ground=row['P_surf'] * 1e5, lam=lam)
    for p, temp in ((atmos.p, atmos.tmp), (atmos.pl, atmos.tmpl)):
        temp *= np.maximum((p / (row['P_surf'] * 1e5)) ** kappa, cold)
    atmos.layer_ρ *= 1500.0 / atmos.tmp * G_EARTH * R_EARTH / (row['gravity'] * row['R_int'])
    return atmos, shell_profile(atmos, row)


@pytest.mark.physics_invariant
@settings(max_examples=25, deadline=None)
@given(
    share=st.floats(1e-4, 0.1),
    lam=st.floats(4.0, 60.0),
    kappa=st.floats(0.0, 0.3),
    cold=st.floats(0.15, 1.0),
    r_int=st.floats(3e6, 1.2e7),
    gravity=st.floats(2.5, 25.0),
)
@example(share=0.02, lam=4.8, kappa=0.28, cold=0.2, r_int=R_EARTH, gravity=G_EARTH)
@example(share=0.1, lam=60.0, kappa=0.0, cold=1.0, r_int=3e6, gravity=2.5)
def test_search_puts_the_column_under_the_gas_mass(share, lam, kappa, cold, r_int, gravity):
    """The column of a row was solved under a flat layer, for a gas of up to a tenth of the
    planet mass. The factor of the search puts the gas mass of the row under that same column at
    the lower pressure, without a new solve, and it is the only one that does."""
    p_flat = share * gravity**2 / (4.0 * np.pi * const_G) / 1e5  # bar
    row = _row(
        P_surf=p_flat, P_vol=p_flat, R_int=r_int, gravity=gravity, hill_radius=60 * r_int
    )
    _, profile = _column(row, lam, kappa, cold)
    factor = find_mass_factor(_config(), row, profile)
    held = factor_at_pressure(profile, row, p_flat / factor)
    assert held == pytest.approx(factor, rel=2e-3)
    for other in (0.9, 1.1):  # the mismatch changes its sign at the solution
        miss = factor_at_pressure(profile, row, p_flat / (other * factor)) / (other * factor)
        assert (miss > 1.0) == (other < 1.0)


@pytest.mark.physics_invariant
def test_search_takes_the_solution_next_to_the_factor_in_use():
    """A gas that is light at high pressure and heavy at low pressure, 5 and 30 scale heights per
    radius. Under a deeper light layer the shell ends inside that layer and loses the heavy gas, so the mass of the column falls in a
    jump, and 80 bar of flat pressure fit it at about 7 bar and again at 24 bar. A run stays at
    the solution next to its last factor."""
    levels = np.geomspace(1e7, 1.0, 400)
    lam = np.interp(np.log10(levels), [2.0, 5.0], [30.0, 5.0])
    row = _row(P_surf=80.0, P_vol=80.0, hill_radius=1.5e9)
    ratio = G_EARTH * R_EARTH / lam / 1500.0  # p/(rho T) at each pressure, at one temperature
    profile = ShellProfile(levels, np.full(400, 1500.0), ratio, 1.0, row['atm_kg_per_mol'])
    found = []
    for used in (10.0, 3.0):
        near = row | {'atm_mass_factor_used': used, 'P_surf': 80.0 / used}
        factor = find_mass_factor(_config(), near, profile)
        assert factor_at_pressure(profile, near, 80.0 / factor) == pytest.approx(
            factor, rel=1e-3
        )
        found.append(80.0 / factor)
    assert found == pytest.approx([7.3, 24.1], rel=0.05)


@pytest.mark.parametrize(
    'tried',
    [[(1.0, 1.2), (1.2, 1.4399)], [(1.0, 1.5), (1.5, 2.2499)], [(2.0, 1.8), (1.8, 1.62)]],
)
def test_outgassing_step_stays_near_the_last_miss(tried):
    """Two solves that miss by almost the same ratio say little about the slope. The secant would
    jump to 1e208; the step goes at most 3 times the last miss, in its direction."""
    used, found = tried[-1]
    new = next_factor(tried)
    assert abs(math.log(new / used)) <= 3.0 * abs(math.log(found / used)) * (1.0 + 1e-12)
    assert (new > used) == (found > used)


@pytest.mark.parametrize(
    'tried, new',
    [
        ([(1.0, 2.0)], 2.0),
        ([(1.0, 1.2), (1.4, 1.9)], 1.9),
        ([(1.0, 4.0), (3.0, 1.5), (1.4, 0.9)], math.sqrt(1.4)),
    ],
    ids=['one-solve', 'rising-miss', 'outside-the-bracket'],
)
def test_outgassing_step_without_a_usable_secant(tried, new):
    """One solve gives no slope, and a miss that grows with the factor gives a wrong one: the step
    takes the last factor. A step beyond the solves with too little and too much gas goes to their
    middle in ln(c)."""
    assert next_factor(tried) == pytest.approx(new, rel=1e-12)
    low = max((used for used, found in tried if found > used), default=0.0)
    high = min((used for used, found in tried if found < used), default=math.inf)
    assert low < next_factor(tried) < high


def _needs(monkeypatch, curve):
    """Let each column need the factor ``curve(ln(c))`` at the flat pressure over c."""
    flat = _row()['P_surf']
    monkeypatch.setattr(
        'proteus.atmos_clim.shell_profile.factor_at_pressure',
        lambda _profile, _row, p_surf: curve(math.log(flat / p_surf)),
    )


def test_search_does_not_step_over_near_solutions(monkeypatch):
    """The column fits at ln(c) = 1.0, 1.3 and 5.0. A search from c = 1 ends at the first one."""
    _needs(monkeypatch, lambda x: math.exp(x - 0.1 * (x - 1.0) * (x - 1.3) * (x - 5.0)))
    factor = find_mass_factor(_config(), _row(), object())
    assert math.log(factor) == pytest.approx(1.0, abs=1e-5)
    far = _row() | {'atm_mass_factor_used': math.exp(4.8), 'P_surf': 400.0 * math.exp(-4.8)}
    near = find_mass_factor(_config(), far, object())
    assert math.log(near) == pytest.approx(5.0, abs=1e-5)


def test_search_takes_no_jump_for_a_solution(monkeypatch):
    """The factor of the column falls from 3 to 1.5 where c passes 2: more gas than the row has
    above, less below, and no pressure in between that fits."""
    _needs(monkeypatch, lambda x: 3.0 if x < math.log(2.0) else 1.5)
    assert find_mass_factor(_config(), _row(), object()) is None
    _needs(monkeypatch, lambda x: 3.0 if x < math.log(4.0) else 1.5)  # the jump lies behind 3
    assert find_mass_factor(_config(), _row(), object()) == pytest.approx(3.0, rel=1e-5)


def test_factor_of_a_search_is_no_resume_of_an_older_run(caplog):
    """The warning about a helpfile without the columns belongs to the first solve of a row. The
    solves with the factor of a search do not repeat it."""
    row = _row(atm_mass_factor_used=0.0, atm_mass_factor=0.0)
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.mass_factor'):
        update_mass_factor(_config(), row, initial=False, factor=2.0)
    assert row['atm_mass_factor_used'] == pytest.approx(2.0, rel=1e-15)
    assert not caplog.records


@pytest.mark.parametrize(
    'needed, found', [(0.03, True), (500.0, True), (1e-9, False), (1e9, False)]
)
def test_search_ends_at_factors_that_no_gas_has(needed, found, monkeypatch):
    """A column that needs a factor of 0.03 or 500 at each pressure gets it. One that needs 1e-9
    or 1e9 is no atmosphere of this planet: the search ends with no factor."""
    monkeypatch.setattr(
        'proteus.atmos_clim.shell_profile.factor_at_pressure', lambda *_: needed
    )
    factor = find_mass_factor(_config(), _row(), object())
    assert (factor is not None) == found
    if found:
        assert factor == pytest.approx(needed, rel=1e-5)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'gain, jump, solves',
    [(0.0, 0.0, 2), (0.5, 0.0, 5), (-0.9, 0.0, 5), (-3.0, 0.0, 6), (-1.0, 0.25, 8)],
    ids=['same-gas', 'soluble-gas', 'weak-swing', 'strong-swing', 'near-a-jump'],
)
def test_outgassing_solves_close_in_on_the_factor(gain, jump, solves):
    """The factor that the column needs is 2 (c / 2)**gain for a gas made at the factor c, and in
    one case a quarter more below c = 1.9. A gain below -1 swings away from the solution when each
    solve takes the last factor. The steps start from a flat layer and find it."""

    def column(c):
        return 2.0 * (c / 2.0) ** gain * (1.0 + jump * (c < 1.9))

    tried = [(1.0, column(1.0))]
    while abs(tried[-1][0] / tried[-1][1] - 1.0) > 1e-3 and len(tried) < 12:
        new = next_factor(tried)
        tried.append((new, column(new)))
    assert tried[-1][0] == pytest.approx(2.0, rel=2e-3)
    assert len(tried) <= solves


@pytest.mark.parametrize(
    'config, profile, over',
    [
        (_config(), False, {}),
        (_config(spherical=False), True, {}),
        (_config(outgas='atmodeller'), True, {}),
        (_config(), True, {'M_atm': 0.0}),
        (_config(), True, {'P_surf': 0.0}),
    ],
    ids=['no-column-yet', 'switched-off', 'atmodeller', 'no-gas', 'no-pressure'],
)
def test_no_search_without_a_column_or_a_gas(config, profile, over):
    """Such a row keeps the factor that it has. The same row with a column and gas gets one."""
    row = _row(hill_radius=1.5e9)
    _, column = _column(row, 30.0)
    assert find_mass_factor(_config(), row, column) > 1.1
    before = row | over
    assert find_mass_factor(config, dict(before), column if profile else None) is None


@pytest.mark.parametrize(
    'spherical, factor, warned',
    [
        (False, 1.3, True),
        (False, 1.101, True),
        (False, 1.099, False),
        (True, 1.3, False),
        (False, 0.0, False),
    ],
)
def test_flat_run_warns_where_its_column_holds_much_more_gas(spherical, factor, warned, caplog):
    """A run with a flat layer says so once its AGNI column holds over 1.1 times its gas."""
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.mass_factor'):
        said = warn_flat_layer(_config(spherical=spherical), _row(atm_mass_factor=factor))
    assert said is warned
    assert (f'{factor:.2f} times the gas mass' in caplog.text) == warned


def test_flat_run_of_atmodeller_warns_with_its_own_reason(caplog):
    """atmodeller takes a flat layer whatever the setting says. The warning names that reason."""
    config = _config(outgas='atmodeller')
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.mass_factor'):
        assert warn_flat_layer(config, _row(atm_mass_factor=2.5)) is True
    assert 'atmodeller has no other geometry' in caplog.text
    assert 'spherical_mass' not in caplog.text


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
    """The first step after a resume uses the factor that the last row holds, with any flag,
    and moves the pressure by the ratio of the 2 factors. A helpfile without the columns starts
    from the flat layer. The oxygen seed stays."""

    @settings(max_examples=25, deadline=None)
    @given(factor=FACTORS, extended=st.sampled_from([0.0, 1.0]), used=FACTORS)
    @example(factor=1.7, extended=0.0, used=1.6)
    def check(factor, extended, used):
        row = ZeroHelpfileRow() | {'gravity': GRAVITY, 'P_surf': 400.0, 'P_vol': 400.0}
        row |= {'atm_mass_factor': factor, 'atm_extended': extended}
        row |= {'atm_mass_factor_used': used, 'O_kg_seed': 3.0e21}
        table = pd.DataFrame([row])
        if not stored:
            table = table.drop(
                columns=['atm_mass_factor', 'atm_extended', 'atm_mass_factor_used']
            )
        table.to_csv(tmp_path / 'runtime_helpfile.csv', sep='\t', index=False)
        resumed = ReadHelpfileFromCSV(str(tmp_path)).iloc[-1].to_dict()
        update_mass_factor(_config(), resumed, initial=False)
        expected = factor if stored else 1.0
        pressure = 400.0 * (used if stored else 1.0) / expected
        assert resumed['atm_mass_factor_used'] == pytest.approx(expected, rel=1e-12)
        assert resumed['P_surf'] == pytest.approx(pressure, rel=1e-12)
        assert resumed['P_vol'] == pytest.approx(pressure, rel=1e-12)
        assert resumed['O_kg_seed'] == pytest.approx(3.0e21, rel=1e-12)

    check()


class _Shell:
    """Planet whose column has the factor ``c0 (P / P0)**k``, with a fixed gas mass. The column
    of pass ``fails`` does not converge."""

    def __init__(self, c0, k, fails=None, **over):
        self.c0, self.k, self.fails, self.passes = c0, k, fails, 0
        self.row, self.config = _row(**over), _config()
        self.p0 = self.row['P_surf'] * self.row['atm_mass_factor_used']
        self.column()

    def column(self):
        """Solve a column."""
        self.row['atm_mass_factor'] = self.c0 * (self.row['P_surf'] / self.p0) ** self.k

    def solve_pass(self):
        """Move the pressures to the new factor, as an outgassing at fixed masses does."""
        self.passes += 1
        if self.passes == self.fails:
            return False
        update_mass_factor(self.config, self.row, initial=False, weight=PASS_WEIGHT)
        self.column()
        return True

    def settle(self):
        """Run the passes of the row and return its gas mass over that of its column, less 1."""
        kept = settle_mass_factor(self.config, self.row, self.solve_pass)
        assert kept == self.row['atm_mass_passes'] == self.passes - (self.fails is not None)
        assert self.row['P_surf'] * self.row['atm_mass_factor_used'] == pytest.approx(
            self.p0, rel=1e-12
        )
        return self.row['atm_mass_factor_used'] / self.row['atm_mass_factor'] - 1.0


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None)
@given(c0=st.floats(0.5, 3.0), k=st.floats(-0.1, 0.6), used=st.floats(0.7, 3.0))
@example(c0=3.0, k=0.6, used=0.7)
@example(c0=1.0, k=0.0, used=1.0)
def test_gas_mass_of_a_row_fits_its_own_column(c0, k, used):
    """The passes bring the gas mass within 0.5 % of the shell of the column in the same row,
    for a column that does not answer the new pressure (k = 0) and for one that moves ln(c)
    back by up to 60 %, and move no mass."""
    planet = _Shell(c0, k, atm_mass_factor_used=used)
    before = abs(math.log(planet.row['atm_mass_factor'] / used))
    assert abs(planet.settle()) <= MASS_TOL
    assert planet.row['atm_mass_unsettled'] == 0.0
    assert planet.passes <= 5
    # A pass leaves at most 31 % of the difference (k = -0.1), so few passes are enough
    needed = math.log(max(before / 3.9e-3, 1.0)) / math.log(1.0 / 0.31)
    assert planet.passes <= math.ceil(needed)
    assert planet.row['M_atm'] == _row(atm_mass_factor_used=used)['M_atm']


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'k, settled', [(-0.4, False), (-0.25, True), (0.0, True), (0.85, True), (1.0, False)]
)
def test_five_passes_settle_a_row_whose_column_answers_moderately(k, settled):
    """The first column is a factor of 1.4 off, and ln(c) follows k ln(P). A pass leaves the
    share 0.23 - 0.77 k of the difference, so 5 passes settle the row from k = -0.25 to 0.85."""
    planet = _Shell(1.4, k)
    miss = math.log1p(planet.settle())
    share = 0.23 - 0.77 * k
    assert miss == pytest.approx(-math.log(1.4) * share**planet.passes, rel=1e-9)
    assert planet.row['atm_mass_unsettled'] == float(not settled)
    assert planet.passes == 5 or settled


@pytest.mark.physics_invariant
def test_row_that_does_not_settle_gets_the_flag(caplog):
    """A column that overreacts to its pressure (k = 1.6, a stand-in beyond any gas here) swings.
    The row stops after 5 passes with the flag and a warning that gives the size."""
    planet = _Shell(1.5, 1.6)
    with caplog.at_level(logging.WARNING):
        error = planet.settle()
    assert abs(error) > MASS_TOL
    assert (planet.row['atm_mass_unsettled'], planet.row['atm_mass_passes']) == (1.0, 5.0)
    assert f'{100 * error:+.2f} % off the shell' in caplog.text
    assert 'after 5 passes' in caplog.text


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'factor, failed, unsettled', [(1.64, 1, 1.0), (1.64, 2, 1.0), (1.08, 3, 0.0)]
)
def test_column_that_fails_ends_the_passes(factor, failed, unsettled, caplog):
    """No further pass starts after a column that does not converge, and that pass does not
    count. The flag says whether the column before it is within 0.5 %."""
    planet = _Shell(factor, 0.0, fails=failed)
    with caplog.at_level(logging.WARNING):
        error = planet.settle()
    assert planet.passes == failed
    assert error == pytest.approx(factor ** -((1.0 - PASS_WEIGHT) ** (failed - 1)) - 1.0)
    assert planet.row['atm_mass_unsettled'] == unsettled == float(abs(error) > MASS_TOL)
    assert 'A pass failed' in caplog.text


@pytest.mark.parametrize(
    'converged, before, mark', [(-1.0, 1.0, 1.0), (1.0, 1.0, 0.0), (-1.0, 0.0, 0.0)]
)
def test_mark_of_a_failed_search_stays_only_without_a_new_column(
    converged, before, mark, caplog
):
    """The gas fits the factor of the row, so the mass alone gives no mark. A mark of the search
    on the last column stays when the column of the row fails; a new column that fits clears it.
    The log gives no difference of the masses, since there is none."""
    row = _row(atm_mass_factor=1.0) | {'atm_mass_unsettled': before, 'atm_converged': converged}
    solves = []
    assert settle_mass_factor(_config(), row, lambda: solves.append(1)) == 0
    assert not solves
    assert row['atm_mass_unsettled'] == pytest.approx(mark)
    assert 'off the shell' not in caplog.text


@pytest.mark.physics_invariant
def test_gas_far_from_the_last_column_is_marked_without_a_new_column(caplog):
    """The gas of the row belongs to a flat layer, the last column holds 1.6 times that mass, and
    no column of the row converges. The mark and the log say that the gas is 37.5 % too light,
    also when the search itself left no mark."""
    row = _row(atm_mass_factor=1.6) | {'atm_converged': -1.0}
    assert settle_mass_factor(_config(), row, lambda: False) == 0
    assert row['atm_mass_unsettled'] == pytest.approx(1.0)
    assert '-37.50 % off the shell' in caplog.text


def test_row_without_gas_makes_no_pass():
    """A planet without gas solves 1 column only."""
    row = _row(atm_mass_factor=1.9) | {'P_surf': 0.0}
    before, solves = dict(row), []
    assert settle_mass_factor(_config(), row, lambda: solves.append(1)) == 0
    assert not solves
    assert row == before


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'config',
    [_config(spherical=False), _config(outgas='atmodeller')],
    ids=['switched-off', 'atmodeller'],
)
def test_run_with_a_flat_layer_keeps_its_row(config):
    """Such a run takes the pressure as its outgassing gave it, with 1 column in each row. That
    holds also where pressure and gas mass differ by 2 %: a frozen mantle, 1 % smaller."""
    row = _row(atm_mass_factor=1.9)
    row['R_int'] *= 0.99
    before, solves = dict(row), []
    update_mass_factor(config, row, initial=False)
    assert settle_mass_factor(config, row, lambda: solves.append(1)) == 0
    assert not solves
    assert row == before


@pytest.mark.physics_invariant
def test_pressure_that_does_not_belong_to_the_gas_mass_gets_the_flag(caplog):
    """The check compares the gas mass, and not the 2 factors alone. A row with 1 % more gas
    than its pressure holds has the factor of its column and is still not settled."""
    row = _row(atm_mass_factor=1.9, atm_mass_factor_used=1.9)
    row['M_atm'] *= 1.01
    assert settle_mass_factor(_config(), row, lambda: True) == 5
    assert row['atm_mass_unsettled'] == 1
    assert '+1.00 % off the shell' in caplog.text


@pytest.mark.physics_invariant
@pytest.mark.parametrize('miss, passes', [(3.9e-3, 0), (4.1e-3, 1), (4.9e-3, 1)])
@pytest.mark.parametrize('sign', [1, -1], ids=['too-much-gas', 'too-little-gas'])
def test_row_makes_a_pass_above_0p4_percent(miss, passes, sign):
    """The limit of a row is 0.5 %. A pass starts at 0.4 % already, which leaves room for the
    error of the integral."""
    planet = _Shell(1.9, 0.0, atm_mass_factor_used=1.9 * (1.0 + sign * miss))
    planet.settle()
    assert planet.passes == planet.row['atm_mass_passes'] == passes
    left = planet.row['atm_mass_factor_used'] / 1.9 - 1.0
    assert left == pytest.approx(sign * miss * (0.23 if passes else 1.0), rel=0.01)


def test_lost_atmosphere_takes_the_factor_1():
    """A row that loses its gas had the factor of the column before. Without gas it holds 1,
    like the factor of the column, and not a number that belongs to no pressure."""
    row = _row(atm_mass_factor_used=1.35)
    row |= {'P_surf': 0.0, 'P_vol': 0.0, 'M_atm': 0.0}
    settle_mass_factor(_config(), row, lambda: False)
    assert row['atm_mass_factor_used'] == 1
    assert row['atm_mass_passes'] == row['atm_mass_unsettled'] == 0.0
