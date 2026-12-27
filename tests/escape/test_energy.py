"""Unit tests for ``proteus.escape.energy``, the energy budget of a fast gas loss.

Invariants checked: boil-off follows the Parker wind up to the energy limit and
the first law above it; no loss needs more power than star and interior give while
the limit is on; the limit never raises a rate; each budget column has the value of
its branch, and 0 or -1 where no budget exists.
"""

from __future__ import annotations

import json
import logging
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import PROTEUS_ROOT
from scipy.constants import G, k
from scipy.optimize import brentq
from zephyrus.constants import amu

from proteus.config._escape import Escape, Zephyrus
from proteus.escape.dispatcher import (
    PROFILE_ISOTHERMAL,
    PROFILE_KEPT,
    REGIME_CODES,
    decode_flags,
    run_dispatcher,
)
from proteus.escape.energy import store_budget, warn_energy_ratio
from proteus.escape.wrapper import limit_escape_step
from proteus.utils.constants import M_earth, M_sun, element_list, gas_list, secs_per_year

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

STEPS = json.loads(
    (PROTEUS_ROOT / 'tests' / 'data' / 'escape' / 'energy_ratio_steps.json').read_text()
)
LOSS = json.loads(
    (PROTEUS_ROOT / 'tests' / 'data' / 'escape' / 'boil_off_coupled_loss.json').read_text()
)
GAS = 1.2e22  # gas of the loss time of LOSS, 94% of the first atmosphere [kg]
P_PHOTO = 2.0e3  # photosphere of the default settings, 20 mbar [Pa]
KAPPA = Zephyrus().kappa_photo  # default opacity of the photosphere [m2 kg-1]


def _run(row, column, star_mass, current=True, dt=1.0, **settings):
    """Run the dispatcher through PROTEUS on a helpfile row and a column, base to top.

    ``dt`` is the length of the step [yr].
    """
    config = SimpleNamespace(
        escape=Escape(module='zephyrus', zephyrus=Zephyrus(**settings)),
        star=SimpleNamespace(mass=star_mass),
        atmos_clim=SimpleNamespace(module='agni', p_top=1e-10),
    )
    atmos_o = SimpleNamespace(escape_profile=column, escape_profile_current=current)
    run_dispatcher(config, row, atmos_o=atmos_o, dt=dt)
    return row


def _stored_column(name):
    """The column of a stored step, base to top; AGNI stores its levels from the top."""
    raw = STEPS[name]['column']
    column = {key: np.array(raw[key])[::-1] for key in ('p', 'r', 'T', 'cp')}
    return column | {'vmr': {g: np.array(x)[::-1] for g, x in raw['vmr'].items()}}


def _dispatch(name, cp='stored', settings=None, current=True, stand_in=False, **row):
    """Run the dispatcher on a stored loss step and return its helpfile row.

    The row starts without the stored rate and branch, so both come from this call.
    ``cp`` [J kg-1 K-1] replaces the heat capacity of each level, None leaves it out,
    and ``stand_in`` leaves out the whole column.
    """
    case = STEPS[name]
    hf_row = {f'{g}_vmr': 0.0 for g in gas_list} | case['row']
    hf_row |= dict.fromkeys(('esc_rate_total', 'esc_rate_O', 'esc_rate_branch'), np.nan) | row
    column = _stored_column(name)
    if cp is None:
        del column['cp']
    elif not isinstance(cp, str):
        column['cp'] = np.full(column['p'].size, cp)
    column = None if stand_in else column
    return _run(hf_row, column, case['star_mass'], current, **(settings or {}))


def _isothermal_state(gas, x):
    """Row, column and particle mass [kg] of 5 Earth masses with 20 mbar at ``x`` Bondi radii.

    The column is hydrostatic at 1000 K, in closed form, from two thirds of that
    radius to 5 Bondi radii of the wind, with a level at 20 mbar.
    """
    T_eqm, M = 1000.0, 5.0 * M_earth
    element, mass_amu = {'H2': ('H', 2.016), 'He': ('He', 4.0026)}[gas]
    m = mass_amu * amu
    r_bondi = G * M * m / (2.0 * k * T_eqm / 2**0.25)
    scale = G * M * m / (k * T_eqm)
    r = np.append(np.linspace(x / 1.5, x, 30), np.geomspace(x, 5.0, 31)[1:]) * r_bondi
    p = P_PHOTO * np.exp(scale * (1.0 / r - 1.0 / (x * r_bondi)))
    column = {'p': p, 'r': r, 'T': np.full(r.size, T_eqm), 'vmr': {gas: np.ones(r.size)}}
    row = {f'{g}_vmr': float(g == gas) for g in gas_list}
    row |= {f'{e}_kg_atm': 1e21 * (e == element) for e in element_list}
    row |= {'M_planet': M, 'R_int': r[0], 'semimajorax': 1.0e11, 'eccentricity': 0.0}
    row |= {'T_eqm': T_eqm, 'T_surf': T_eqm, 'F_xuv': 0.0, 'F_ins': 2.3e5, 'F_int': 1e3}
    return row | {'age_star': 1e8, 'P_surf': p[0] * 1e-5}, column, m


def _mach(x):
    """Mach number of the isothermal Parker wind at ``x`` Bondi radii, by its own root [1]."""
    if x >= 1.0:
        return 1.0
    return brentq(lambda M: M**2 - 2 * np.log(M) - 4 * np.log(x) - 4 / x + 3, 1e-12, 1.0)


def _parker(row, m, T_wind, x, kappa=KAPPA):
    """Boil-off rate 4 pi G M Mach / (kappa c_s) of Owen & Wu (2016) [kg s-1]."""
    c_s = np.sqrt(k * T_wind / m)
    return 4.0 * np.pi * G * row['M_planet'] * _mach(x) / (kappa * c_s)


def _powers(row, star_mass, m, T_wind, heat, r_photo):
    """Energy that 1 kg of gas needs [J kg-1], and the powers of star and interior [W].

    ``heat`` [J kg-1] is what the gas gives off, ``m`` [kg] its particle mass. The
    starlight falls on the disc where the lift equals the heat, a root of the cubic
    r^3 / (2 r_H^3) - A r + 1 = 0, and on the surface disc for a gas that takes up heat.
    An interior that takes up heat gives no power.
    """
    M, R = row['M_planet'], row['R_int']
    r_h = row['semimajorax'] * (1.0 - row['eccentricity'])
    r_h *= (M / (3.0 * star_mass * M_sun)) ** (1.0 / 3.0)
    need = G * M * (1 / R + R**2 / (2 * r_h**3) - 1.5 / r_h) + 0.5 * k * T_wind / m - heat
    A = 1.0 / R + R**2 / (2 * r_h**3) - heat / (G * M)
    roots = np.roots([1.0 / (2 * r_h**3), 0.0, -A, 1.0])
    inside = roots[np.isreal(roots)].real
    inside = inside[(inside >= R * (1 - 1e-9)) & (inside <= r_h)]
    disc = min(inside.min() if inside.size else r_h, r_photo) if heat > 0.0 else R
    return need, np.pi * disc**2 * row['F_ins'], 4.0 * np.pi * R**2 * max(row['F_int'], 0.0)


def _first_law(*state):
    """Rate that star and interior pay for, and that of the interior alone [kg s-1].

    ``state`` is the input of ``_powers``. If the heat pays for everything, no limit exists:
    inf and the -1 of the helpfile column.
    """
    need, star, interior = _powers(*state)
    return ((star + interior) / need, interior / need) if need > 0.0 else (np.inf, -1.0)


def _at_distance(row, x):
    """The planet of ``row`` on a circular orbit at ``x`` semi-major axes, with its light there."""
    flux = row['F_ins'] * np.sqrt(1.0 - row['eccentricity'] ** 2) / x**2
    return row | {'semimajorax': row['semimajorax'] * x, 'eccentricity': 0.0, 'F_ins': flux}


def _column_reference(T_surf, T_wind, column):
    """Particle mass [kg], heat [J kg-1] and 20 mbar radius [m] of a column, base to top."""
    from zephyrus.composition import species_mass_amu

    T, cp, p, r = (column[key] for key in ('T', 'cp', 'p', 'r'))
    heat, T_low, cp_low = 0.0, T_surf, cp[0]
    for T_up, cp_up in zip(T, cp):
        if T_up <= T_wind:
            cp_up += (cp_low - cp_up) * (T_wind - T_up) / (T_low - T_up)
            heat += 0.5 * (cp_low + cp_up) * (T_low - T_wind)
            break
        heat += 0.5 * (cp_low + cp_up) * (T_low - T_up)
        T_low, cp_low = T_up, cp_up
    mmw = sum(x * species_mass_amu(g) for g, x in column['vmr'].items())
    mmw /= sum(column['vmr'].values())
    at_photo = [np.interp(-np.log(P_PHOTO), -np.log(p), y) for y in (mmw, r)]
    return at_photo[0] * amu, heat, at_photo[1]


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_boiloff_follows_the_parker_wind_up_to_the_energy_limit(validation_plot):
    """The boil-off rate is the Parker wind, or the rate that the first law allows.

    Physical scenario: 6 isothermal columns of H2 or He whose 20 mbar level is at
    0.3, 0.5 and 0.8 Bondi radii, and a loss step of a 0.77 Earth-mass planet
    with its 20 mbar level above the Bondi radius. References: without the limit
    4 pi G M Mach / (kappa c_s) of Owen & Wu (2016) to 1e-8, with the Mach number
    from a root of the Parker equation; with the limit the smaller of that rate and
    the first law to 1e-6, also in the 2 columns that record the budget.
    Discrimination: a wind at T_eqm, an opacity taken in cm2 g-1, and the step of the
    0.77 Earth-mass planet without the limit miss.
    """
    points = []  # radius and 3 rates in units of 4 pi G M / (kappa c_s)
    for gas, x in product(('H2', 'He'), (0.3, 0.5, 0.8)):
        row, column, m = _isothermal_state(gas, x)
        T_wind = row['T_eqm'] / 2**0.25
        rows = [_run(dict(row), column, 1.0, bolometric_limit=on) for on in (False, True)]
        free, held = (r['esc_rate_total'] for r in rows)
        parker = _parker(row, m, T_wind, x)
        assert free == pytest.approx(parker, rel=1e-8)
        assert abs(_parker(row, m, row['T_eqm'], x * 2**0.25) / free - 1.0) > 0.05
        assert _parker(row, m, T_wind, x, kappa=10.0 * KAPPA) < 0.2 * free
        heat = 3.5 * k / m * (row['T_surf'] - T_wind)
        paid, interior = _first_law(row, 1.0, m, T_wind, heat, np.inf)
        law = min(parker, paid)
        assert held == pytest.approx(law, rel=1e-6)
        for r, rate in zip(rows, (parker, law)):
            assert r['esc_energy_ratio'] == pytest.approx(rate / paid, rel=1e-6)
            assert r['esc_limit_interior'] == pytest.approx(interior, rel=1e-6)
        assert ('energy_limited' in decode_flags(rows[1]['esc_flags'])) is bool(paid < parker)
        points.append(np.array([x, free, held, law]) / [1.0, *[parker / _mach(x)] * 3])

    free = _dispatch('boil_off', settings={'bolometric_limit': False})
    held = _dispatch('boil_off')
    T_wind = free['T_eqm'] / 2**0.25
    m, heat, r_photo = _column_reference(free['T_surf'], T_wind, _stored_column('boil_off'))
    x = r_photo * 2.0 * k * T_wind / (G * free['M_planet'] * m)
    unit = _parker(free, m, T_wind, x)
    assert x > 1.0 and free['esc_rate_total'] == pytest.approx(unit, rel=1e-8)
    paid, interior = _first_law(free, STEPS['boil_off']['star_mass'], m, T_wind, heat, r_photo)
    assert held['esc_rate_total'] == pytest.approx(paid, rel=1e-6)
    assert free['esc_energy_ratio'] == pytest.approx(unit / paid, rel=1e-6) and unit > 40 * paid
    assert held['esc_limit_interior'] == pytest.approx(interior, rel=1e-6)
    points.append([x, *(rate / unit for rate in (unit, held['esc_rate_total'], paid))])
    xs, off, on, law = np.array(points).T

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 5))
        line = np.linspace(0.2, 1.2 * x, 80)
        ax.semilogy(line, [_mach(q) for q in line], '-', label='Parker wind, at most Mach 1')
        ax.semilogy(xs, law, '_', ms=22, mew=2, label='Smaller of Parker wind and first law')
        ax.semilogy(xs, off, 'o', ms=9, mfc='none', label='PROTEUS, limit off')
        ax.semilogy(xs, on, 'x', ms=7, label='PROTEUS, limit on')
        ax.set_xlabel('Radius of the 20 mbar level / Bondi radius')
        ax.set_ylabel(r'Boil-off rate $\times\ \kappa c_s / (4 \pi G M)$')
        ax.set_ylim(5e-3, 2.0)
        fig.legend(loc='outside upper center', ncols=2, fontsize=9)
        return fig

    validation_plot(figure, 'escape_boiloff_energy_limit')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_a_coupled_run_loses_its_gas_at_the_power_at_hand(validation_plot):
    """Each step of a coupled run closes its energy budget, and the loss takes decades.

    Physical scenario: the 0.77 Earth-mass planet of a coupled run loses 1.2e22 kg of gas
    beside its M dwarf, 94% of its first atmosphere. Each stored step has the state and the
    column that escape read. References: the first law of this module for each step to 1e-6,
    the mass of a step from its rate and length, and 30 to 130 yr, half to twice the gas
    mass over the first rate at the limit. Discrimination: the same run without the limit
    loses the gas too early and needs more than 40 times the power.
    """
    star, power_ratio, branch = LOSS['star_mass'], [], 0.0
    for step in LOSS['steps']:
        stored, raw = step['row'], step['column']
        column = {key: np.array(raw[key]) for key in ('p', 'r', 'T', 'cp')}
        column['vmr'] = {g: np.full(column['p'].size, x) for g, x in raw['vmr'].items()}
        row = {f'{g}_vmr': 0.0 for g in gas_list} | stored
        out = ('esc_rate_total', 'esc_rate_O', 'esc_energy_ratio', 'esc_limit_interior')
        row |= dict.fromkeys(out, np.nan) | {'esc_rate_branch': branch}
        _run(row, column, star, dt=stored['Time'] - stored['Time_before'])
        branch = stored['esc_rate_branch']
        assert row['esc_rate_branch'] == branch
        T_wind = stored['T_eqm'] / 2**0.25
        m, heat, r_photo = _column_reference(stored['T_surf'], T_wind, column)
        x = r_photo * 2.0 * k * T_wind / (G * stored['M_planet'] * m)
        paid, interior = _first_law(stored, star, m, T_wind, heat, r_photo)
        booked = stored['esc_rate_total']
        assert booked <= paid * (1.0 + 1e-6)
        assert booked == pytest.approx(min(_parker(stored, m, T_wind, x), paid), rel=1e-6)
        assert row['esc_rate_total'] == pytest.approx(booked, rel=1e-6)
        for budget in (stored, row):
            assert budget['esc_limit_interior'] == pytest.approx(interior, rel=1e-6)
            assert budget['esc_energy_ratio'] == pytest.approx(booked / paid, rel=1e-6)
        power_ratio.append(booked / paid)

    rows = [step['row'] for step in LOSS['steps']]
    start = rows[0]['Time_before']
    t = np.array([start, *(r['Time'] for r in rows)])
    lost = np.array([0.0, *(r['esc_kg_cumulative'] for r in rows)])
    step, rate = (np.array([r[x] for r in rows]) for x in ('esc_step_kg', 'esc_rate_total'))
    assert [r['Time_before'] for r in rows] == t[:-1].tolist()
    np.testing.assert_allclose(np.diff(lost), step, rtol=1e-6)
    np.testing.assert_allclose(step, rate * np.diff(t) * secs_per_year, rtol=1e-6)
    t_off, lost_off, ratio_off = (np.array(x) for x in LOSS['off'].values())
    assert (t_off[0], lost_off[0], ratio_off[0]) == (start, 0.0, 0.0)
    assert np.diff(t_off).min() > 0.0 and np.diff(lost_off).min() > 0.0
    assert min(lost[-1], lost_off[-1]) >= GAS
    assert 30.0 < np.interp(GAS, lost, t) - start < 130.0
    assert np.interp(GAS, lost_off, t_off) - t_off[0] < 30.0
    assert ratio_off[1:].min() > 40.0

    def figure():
        import matplotlib.pyplot as plt

        fig, (top, low) = plt.subplots(2, 1, sharex=True, figsize=(6.4, 6.6))
        lines = (top, lost / 1e22, lost_off / 1e22), (low, power_ratio, ratio_off[1:])
        for ax, y, y_off in lines:
            ax.plot((t - start)[-len(y) :], y, 'o-', ms=4, label='Limit on')
            ax.plot((t_off - t_off[0])[-len(y_off) :], y_off, 's--', ms=4, label='Limit off')
        top.axhline(GAS / 1e22, ls=':', color='0.5', label=r'$1.2 \times 10^{22}$ kg')
        low.axhline(1.0, ls=':', color='0.5')
        low.set_yscale('log')
        low.set_xlabel('Time since the loss began [yr]')
        top.set_ylabel(r'Lost gas [$10^{22}$ kg]')
        low.set_ylabel('Power ratio')
        fig.legend(
            *top.get_legend_handles_labels(), loc='outside upper center', ncols=3, fontsize=9
        )
        return fig

    validation_plot(figure, 'escape_coupled_energy_limit')


@pytest.mark.physics_invariant
@pytest.mark.parametrize('T_surf', [1500.0, 3000.0, 4500.0])
@pytest.mark.parametrize('limit', [True, False])
def test_constant_heat_capacity_gives_the_closed_form(T_surf, limit):
    """The ratio and the interior rate of a column with constant cp follow the first law.

    With cp = 9000 J/kg/K the gas of the 0.77 Earth-mass planet gives off
    cp (T_surf - T_wind). At 4500 K its disc has a 2.6 times larger radius than at
    1500 K. Discrimination: leaving the heat out misses by more than 18 percent.
    """
    row = _dispatch('boil_off', cp=9.0e3, T_surf=T_surf, settings={'bolometric_limit': limit})
    assert row['esc_rate_branch'] == REGIME_CODES['boiloff']
    T_wind = row['T_eqm'] / 2**0.25
    m, _, r_photo = _column_reference(T_surf, T_wind, _stored_column('boil_off'))
    args = row, STEPS['boil_off']['star_mass'], m, T_wind
    total, interior = _first_law(*args, 9.0e3 * (T_surf - T_wind), r_photo)
    assert row['esc_energy_ratio'] == pytest.approx(row['esc_rate_total'] / total, rel=1e-6)
    assert row['esc_limit_interior'] == pytest.approx(interior, rel=1e-6)
    assert (row['esc_energy_ratio'] == pytest.approx(1.0, rel=1e-9)) is limit
    assert ('energy_limited' in decode_flags(row['esc_flags'])) is limit
    assert interior / _first_law(*args, 0.0, r_photo)[1] > 1.18


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('name', 'branch', 'held', 'ratio', 'interior'),
    [
        ('boil_off', 'boiloff', 5.405e12, 48.29, 3.189e12),
        ('roche_lobe_loss', 'roche_overflow', 1.733e13, 36.53, 2.275e12),
    ],
)
def test_stored_loss_steps_are_held_at_the_power_at_hand(name, branch, held, ratio, interior):
    """A loss step of 2 planets with rounded values, one for each branch under the energy limit.

    ``boil_off`` is a 0.77 Earth-mass planet that boils off, ``roche_lobe_loss`` a 10 Earth-mass
    planet that loses its gas through the inner Lagrange point. Without the limit the
    dispatcher gives the stored rate again. The expected values come from an
    evaluation of the first law on the stored values that shares no code with PROTEUS.
    """
    free = _dispatch(name, settings={'bolometric_limit': False})
    row = _dispatch(name)
    assert row['esc_rate_branch'] == free['esc_rate_branch'] == REGIME_CODES[branch]
    stored = STEPS[name]['row']['esc_rate_total']
    assert free['esc_rate_total'] == pytest.approx(stored, rel=1e-3)
    assert free['esc_energy_ratio'] == pytest.approx(ratio, rel=2e-3)
    assert row['esc_rate_total'] == pytest.approx(held, rel=2e-3)
    assert row['esc_energy_ratio'] == pytest.approx(1.0, rel=1e-9)
    for case in (free, row):
        assert case['esc_limit_interior'] == pytest.approx(interior, rel=2e-3)
        assert warn_energy_ratio(case | {'Time': 1.0}) is (case is free)
    # The gas leaves with the mass shares of the atmosphere: neither branch sorts it by weight.
    atmosphere = {e: STEPS[name]['row'].get(f'{e}_kg_atm', 0.0) for e in element_list}
    assert min(atmosphere[e] for e in ('H', 'O', 'C', 'S', 'He')) > 0.0
    for case in (free, row):
        for e, kg in atmosphere.items():
            expected = case['esc_rate_total'] * kg / sum(atmosphere.values())
            assert case[f'esc_rate_{e}'] == pytest.approx(expected, rel=1e-9, abs=1e-300), e
    # A diatomic gas with 7/2 R gives off less heat than these hot columns do.
    assert _dispatch(name, cp=None)['esc_rate_total'] < 0.99 * row['esc_rate_total']


@pytest.mark.physics_invariant
def test_the_column_of_an_earlier_solve_keeps_its_heat_capacity():
    """After a rejected solve the limit still takes the cp stored with the column it reads."""
    row, diatomic = (_dispatch('boil_off', cp=cp, current=False) for cp in ('stored', None))
    assert row['esc_profile_source'] == PROFILE_KEPT
    fresh = _dispatch('boil_off')
    assert row['esc_limit_interior'] == pytest.approx(fresh['esc_limit_interior'], rel=2e-3)
    assert diatomic['esc_limit_interior'] < 0.99 * row['esc_limit_interior']


@pytest.mark.physics_invariant
def test_the_stand_in_column_takes_the_heat_from_the_hot_surface():
    """Without a column the gas cools from T_surf, not from the T_eqm of the stand-in."""
    gas = {f'{g}_vmr': x[-1] for g, x in STEPS['boil_off']['column']['vmr'].items()}
    row = _dispatch('boil_off', stand_in=True, **gas)
    cold = _dispatch('boil_off', stand_in=True, T_surf=row['T_eqm'], **gas)
    assert row['esc_profile_source'] == PROFILE_ISOTHERMAL
    assert row['esc_rate_branch'] == cold['esc_rate_branch'] == REGIME_CODES['boiloff']
    assert row['esc_limit_interior'] > 1.3 * cold['esc_limit_interior'] > 0.0


@pytest.mark.physics_invariant
def test_a_branch_with_its_own_energy_limit_records_zero():
    """A cold, bound envelope escapes in an energy-limited or hydrostatic branch: no budget."""
    far = {'semimajorax': 1.5e12, 'T_eqm': 150.0}
    row = _dispatch('boil_off', M_planet=5.972e25, esc_energy_ratio=7.0, **far)
    assert row['esc_rate_total'] > 0.0
    assert row['esc_rate_branch'] not in (
        REGIME_CODES['boiloff'],
        REGIME_CODES['roche_overflow'],
    )
    assert row['esc_energy_ratio'] == pytest.approx(0.0, abs=0.0)
    assert row['esc_limit_interior'] == pytest.approx(0.0, abs=0.0)


@pytest.mark.physics_invariant
def test_the_limit_ends_where_the_heat_pays_for_lift_and_speed():
    """Heat that pays for the lift alone leaves a finite limit, as the speed costs too.

    With cp = 19500 J/kg/K the gas of the 0.77 Earth-mass planet gives off 48.0 MJ/kg,
    more than the lift of 47.4 and less than lift and speed together.
    """
    row = _dispatch('boil_off', cp=1.95e4)
    T_wind = row['T_eqm'] / 2**0.25
    m, _, r_photo = _column_reference(row['T_surf'], T_wind, _stored_column('boil_off'))
    heat = 1.95e4 * (row['T_surf'] - T_wind)
    _, interior = _first_law(row, STEPS['boil_off']['star_mass'], m, T_wind, heat, r_photo)
    assert row['esc_limit_interior'] == pytest.approx(interior, rel=1e-6) and interior > 1e13
    assert 0.0 < row['esc_energy_ratio'] < 1.0


@pytest.mark.physics_invariant
def test_gas_that_pays_for_its_own_lift_has_no_limit():
    """With cp = 30 kJ/kg/K the heat of the gas exceeds the need: the loss stays, without a mark."""
    row = _dispatch('boil_off', cp=3.0e4)
    stored = STEPS['boil_off']['row']['esc_rate_total']
    assert row['esc_rate_total'] == pytest.approx(stored, rel=1e-3)
    assert (row['esc_energy_ratio'], row['esc_limit_interior']) == (0.0, -1.0)
    assert 'energy_limited' not in decode_flags(row['esc_flags'])


@pytest.mark.physics_invariant
def test_an_eccentric_transfer_records_the_mean_over_its_orbit():
    """The ratio is the mean power that the loss needs over the mean power of star and interior.

    A planet of 5 Earth masses loses H2 through the inner Lagrange point on an orbit with
    e = 0.1. The gas pays for its own lift near periapsis only and needs no power there. Reference:
    circular orbits at 512 separations, spaced in eccentric anomaly E and weighted with
    1 - e cos E, each with its own first law. The limit holds a part of the orbit, so the ratio of
    the held loss is below 1. A surface of 7000 K pays on the whole orbit: 0 and -1.
    """
    row, column, m = _isothermal_state('H2', 0.06)
    a = 1.9 / 0.9 * row['R_int'] * (3.0 * M_sun / row['M_planet']) ** (1.0 / 3.0)
    row |= {'semimajorax': a, 'eccentricity': 0.1, 'T_surf': 4600.0, 'F_ins': 2e4, 'F_int': 1.0}
    r_photo = np.interp(-np.log(P_PHOTO), -np.log(column['p']), column['r'])
    heat = 3.5 * k / m * (row['T_surf'] - row['T_eqm'])
    w = 1.0 - 0.1 * np.cos((np.arange(512) + 0.5) * np.pi / 512)
    circles = [_at_distance(row, x) for x in w]
    free = [_run(dict(circle), column, 1.0, bolometric_limit=False) for circle in circles]
    gas = np.array([r['esc_rate_total'] for r in free])
    state = 1.0, m, row['T_eqm'], heat, r_photo
    need, star, interior = np.array([_powers(circle, *state) for circle in circles]).T
    paid, alone = (np.where(need > 0.0, x / need, np.inf) for x in (star + interior, interior))
    assert 0 < np.sum(need < 0.0) < 512 and np.sum(paid < gas) > 0
    held, off = (_run(dict(row), column, 1.0, bolometric_limit=on) for on in (True, False))
    for r, rate in ((held, np.minimum(gas, paid)), (off, gas)):
        assert r['esc_rate_branch'] == REGIME_CODES['roche_overflow']
        assert r['esc_rate_total'] == pytest.approx(np.average(rate, weights=w), rel=2e-3)
        needed = np.average(rate * np.maximum(need, 0.0), weights=w)
        ratio = needed / np.average(star + interior, weights=w)
        assert r['esc_energy_ratio'] == pytest.approx(ratio, rel=2e-3)
        inside = np.average(np.minimum(gas, alone), weights=w)
        assert r['esc_limit_interior'] == pytest.approx(inside, rel=2e-3)
    assert held['esc_energy_ratio'] < 0.95 and off['esc_energy_ratio'] > 4.0
    assert 'energy_limited' in decode_flags(held['esc_flags'])
    hot = _run(row | {'T_surf': 7000.0}, column, 1.0)
    assert (hot['esc_energy_ratio'], hot['esc_limit_interior']) == (0.0, -1.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('limit', [True, False])
def test_an_eccentric_boiloff_records_the_power_of_its_whole_orbit(limit):
    """At e = 0.6 the stored boil-off needs over 20 times the power of the orbit as a whole.

    Reference: the Parker wind and the first law of 512 circular orbits at the distances of the
    orbit. Held at the limit of each point, the loss needs all the power, so the ratio is 1.
    """
    row = _dispatch(
        'boil_off', cp=9.0e3, eccentricity=0.6, settings={'bolometric_limit': limit}
    )
    assert row['esc_rate_branch'] == REGIME_CODES['boiloff']
    T_wind = row['T_eqm'] / 2**0.25
    m, _, r_photo = _column_reference(row['T_surf'], T_wind, _stored_column('boil_off'))
    state = STEPS['boil_off']['star_mass'], m, T_wind, 9.0e3 * (row['T_surf'] - T_wind), r_photo
    w = 1.0 - 0.6 * np.cos((np.arange(512) + 0.5) * np.pi / 512)
    need, star, interior = np.array([_powers(_at_distance(row, x), *state) for x in w]).T
    assert np.all(need > 0.0)
    power = star + interior
    x_photo = r_photo * 2.0 * k * T_wind / (G * row['M_planet'] * m)
    wind = _parker(row, m, T_wind, x_photo)
    loss = np.minimum(wind, power / need) if limit else np.full(w.size, wind)
    assert row['esc_rate_total'] == pytest.approx(np.average(loss, weights=w), rel=1e-3)
    ratio = np.average(loss * need, weights=w) / np.average(power, weights=w)
    assert row['esc_energy_ratio'] == pytest.approx(ratio, rel=1e-3)
    assert bool(ratio > 20.0) is not limit


@pytest.mark.parametrize('T_surf', [np.nan, np.inf, None, 0.0, -5.0])
def test_a_step_without_a_surface_temperature_has_no_escape(caplog, T_surf):
    """The heat of the gas needs T_surf, so a step without a positive one loses no gas.

    A NaN becomes 0 K when the row goes into the helpfile, so 0 counts as missing too.
    """
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.escape.dispatcher'):
        row = _dispatch('boil_off', T_surf=T_surf, esc_limit_interior=5.0)
    assert 'no valid T_surf' in caplog.text
    assert (row['esc_rate_total'], row['esc_limit_interior']) == (0.0, 0.0)


@pytest.mark.physics_invariant
def test_an_interior_that_takes_up_heat_pays_for_no_loss():
    """Zero and inward heat flux give an interior rate of exactly 0, and the star pays alone."""
    for F_int in (0.0, -50.0):
        row = _dispatch('boil_off', F_int=F_int)
        assert row['esc_limit_interior'] == 0.0 and row['esc_rate_total'] > 1e12
        assert row['esc_energy_ratio'] == pytest.approx(1.0, rel=1e-9)
    dark = _dispatch('boil_off', F_int=-5.0, F_ins=0.0, F_xuv=0.0)
    assert (
        dark['esc_rate_total'] == dark['esc_limit_interior'] == dark['esc_energy_ratio'] == 0.0
    )
    free = _dispatch('boil_off', F_int=0.0, F_ins=0.0, settings={'bolometric_limit': False})
    assert free['esc_energy_ratio'] == np.inf and warn_energy_ratio(free | {'Time': 1.0})
    paid = _dispatch('boil_off', cp=3.0e4, F_int=0.0, F_ins=0.0)
    assert paid['esc_rate_total'] > 1e12 and paid['esc_energy_ratio'] == 0.0
    assert paid['esc_limit_interior'] == -1.0
    assert not warn_energy_ratio(paid | {'Time': 1.0})
    # The gas needs power only near apoapsis, where no power is left and so no gas leaves.
    mixed = dict(cp=1.9e4, T_surf=3167.0, F_int=0.0, F_ins=0.0, F_xuv=0.0, eccentricity=0.2)
    part = _dispatch('boil_off', **mixed)
    assert part['esc_energy_ratio'] == 0.0
    assert part['esc_limit_interior'] == pytest.approx(part['esc_rate_total'], rel=1e-9)
    assert 1e12 < part['esc_rate_total'] < 0.99 * paid['esc_rate_total']


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'refusal', [{'min_thresh': 1e30}, {'dt': 0.0}, {'H_kg_atm': np.nan}, {'empty': True}]
)
@pytest.mark.parametrize('limit', [True, False])
def test_a_refused_loss_keeps_no_budget(refusal, limit):
    """A step that removes nothing needs no power: no ratio, no mark and no warning.

    The dispatched loss is refused for a thin, empty or unreadable atmosphere and for a
    step of no length. A loss that is only capped keeps its budget.
    """
    row = _dispatch('boil_off', settings={'bolometric_limit': limit})
    config = SimpleNamespace(escape=Escape(module='zephyrus'))
    args = {'reservoir': 'pxuv', 'max_frac': 0.3, 'min_thresh': 1e16, 'config': config}
    assert limit_escape_step(row, 1.0, **args) > 0.0
    assert row['esc_energy_ratio'] > 0.99 and row['esc_limit_interior'] > 1e12
    assert ('energy_limited' in decode_flags(row['esc_flags'])) is limit
    if 'empty' in refusal:
        row.update({f'{e}_kg_atm': 0.0 for e in element_list})
    row.update({key: x for key, x in refusal.items() if key == 'H_kg_atm'})
    args['min_thresh'] = refusal.get('min_thresh', 1e16)
    assert limit_escape_step(row, refusal.get('dt', 1.0), **args) == 0.0
    assert row['esc_rate_total'] == row['esc_energy_ratio'] == row['esc_limit_interior'] == 0.0
    assert decode_flags(row['esc_flags']) == ['bondi_inflated', 'near_roche']
    assert warn_energy_ratio(row | {'Time': 1.0}) is False


@pytest.mark.physics_invariant
def test_an_admitted_residual_stops_at_the_smaller_of_its_2_caps():
    """Past the boil-off threshold the interior luminosity caps the wind, then the power.

    With a cold surface the gas gives off no heat and its speed comes on top of the lift,
    so the energy limit is the lower cap. A hot surface pays for most of the lift, so the
    luminosity cap stays.
    """
    residual = {'residual_mode': 'luminosity_capped', 'lambda_crit': 1.0}
    state = {'cp': 1.0e4, 'F_int': 1.0e5, 'F_ins': 1.0e4}
    for T_surf, held in ((400.0, 'energy_limited'), (3000.0, 'luminosity_capped')):
        row = _dispatch('boil_off', T_surf=T_surf, settings=residual, **state)
        off = _dispatch(
            'boil_off', T_surf=T_surf, settings=residual | {'bolometric_limit': False}, **state
        )
        flags = decode_flags(row['esc_flags'])
        assert held in flags and 'bolometric_residual' in flags
        assert ('luminosity_capped' in flags) is (held == 'luminosity_capped')
        assert 'luminosity_capped' in decode_flags(off['esc_flags'])
        expected = off['esc_rate_total'] / max(off['esc_energy_ratio'], 1.0)
        assert row['esc_rate_total'] == pytest.approx(expected, rel=1e-9)
        assert (off['esc_energy_ratio'] > 1.0) is (held == 'energy_limited')


@pytest.mark.physics_invariant
def test_the_limit_never_raises_a_rate_and_never_exceeds_the_power():
    """Over a wide range of states boil-off is the smaller of the wind and the first law.

    The surface, the heat capacity and both fluxes vary over 1 to 6 decades, down to an
    interior that takes up heat, on a circular and an eccentric orbit. The reference is the
    first law of this module. On the eccentric orbit 2 sums over 256 steps bracket the mean in time
    of the smaller of gas flow and first law, or the limit at apoapsis is larger. Where another
    branch wins, it is above the limit.
    """
    pytest.importorskip('hypothesis')
    from hypothesis import example, given, settings
    from hypothesis import strategies as st

    star, T_wind = STEPS['boil_off']['star_mass'], STEPS['boil_off']['row']['T_eqm'] / 2**0.25
    m, _, r_photo = _column_reference(3000.0, T_wind, _stored_column('boil_off'))

    @settings(max_examples=40, deadline=None)
    @given(
        T_surf=st.floats(300.0, 6000.0),
        cp=st.floats(1e2, 2e4),
        F_int=st.floats(-1e3, 1e7),
        F_ins=st.floats(0.0, 1e7),
        e=st.sampled_from([0.0, 0.2]),
    )
    @example(
        T_surf=3166.750849362103, cp=1.95e4, F_int=1e3, F_ins=2e4, e=0.2
    )  # need close to 0
    def check(T_surf, cp, F_int, F_ins, e):
        state = {'cp': cp, 'T_surf': T_surf, 'F_int': F_int, 'F_ins': F_ins, 'eccentricity': e}
        free = _dispatch('boil_off', settings={'bolometric_limit': False}, **state)
        held = _dispatch('boil_off', **state)
        rate, limited = free['esc_rate_total'], held['esc_rate_total']
        assert np.isfinite(limited) and 0.0 <= limited <= rate
        E = np.linspace(0.0, np.pi, 257)
        time = np.diff(E - e * np.sin(E)) / np.pi
        state = star, m, T_wind, cp * (T_surf - T_wind), r_photo
        laws = [_first_law(_at_distance(free, x), *state) for x in 1.0 - e * np.cos(E)]
        laws = np.where(np.array(laws) < 0.0, np.inf, laws)  # -1 stands for no limit
        # A limit falls with the distance, so the sums over both ends of the steps bracket its mean.
        (low, inner), (high, outer) = (
            [max(np.sum(time * np.minimum(rate, law[part])), law[-1]) for law in laws.T]
            for part in (slice(1, None), slice(-1))
        )
        if held['esc_rate_branch'] == REGIME_CODES['boiloff']:
            assert min(rate, low) * (1.0 - 1e-6) <= limited <= min(rate, high) * (1.0 + 1e-6)
            got = held['esc_limit_interior']
            assert got == -1.0 if np.isinf(inner) else got >= inner * (1.0 - 1e-6)
            assert got <= outer * (1.0 + 1e-6)
        else:
            assert limited >= low * (1.0 - 1e-6)
        free['Time'] = held['Time'] = 1.0
        assert not warn_energy_ratio(held)
        if limited == rate or limited < rate * (1.0 - 1e-6):
            assert warn_energy_ratio(free) is (limited < rate)

    check()


@pytest.mark.physics_invariant
def test_a_loss_too_fast_on_a_part_of_the_orbit_is_warned(caplog):
    """The power of the whole orbit can pay for a loss that is too fast far from the star.

    A planet of 5 Earth masses boils off H2 at e = 0.4. The first law of circular orbits at
    its distances pays for the gas flow at periapsis and falls short at apoapsis, so the run
    is warned although the ratio of the whole orbit is below 1.
    """
    row, column, m = _isothermal_state('H2', 0.25)
    row |= {'eccentricity': 0.4, 'Time': 22.0}
    r_photo = np.interp(-np.log(P_PHOTO), -np.log(column['p']), column['r'])
    T_wind = row['T_eqm'] / 2**0.25
    heat = 3.5 * k / m * (row['T_surf'] - T_wind)
    rate = _parker(row, m, T_wind, 0.25)
    paid = {
        x: _first_law(_at_distance(row, x), 1.0, m, T_wind, heat, r_photo)[0]
        for x in (0.6, 1.4)
    }
    assert paid[1.4] < 0.9 * rate and rate < 0.9 * paid[0.6]
    held, off = (_run(dict(row), column, 1.0, bolometric_limit=on) for on in (True, False))
    assert off['esc_rate_total'] == pytest.approx(rate, rel=1e-3)
    assert held['esc_rate_total'] < 0.99 * rate
    assert 0.5 < held['esc_energy_ratio'] < 0.99 * off['esc_energy_ratio'] < 0.9
    assert 'energy_limited' in decode_flags(held['esc_flags'])
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.escape.energy'):
        assert warn_energy_ratio(held) is False
        assert warn_energy_ratio(off) is True
    assert len(caplog.records) == 1 and 'on all or a part of the orbit' in caplog.text


@pytest.mark.parametrize('branch, key', [('boiloff', 'boiloff'), ('roche_overflow', 'nozzle')])
@pytest.mark.parametrize(
    'ratio, excess, logged',
    [
        (0.0, 0.0, False),
        (1.0, 1.0, False),
        (0.5, 0.5, False),
        (1.0, 1.0 + 0.5e-9, False),
        (1.0, 1.0 + 2e-9, True),
        (0.7, 1.2, True),
        (42.5, 42.5, True),
    ],
)
def test_a_rate_above_its_limit_is_warned(caplog, branch, key, ratio, excess, logged):
    """The warning names the ratio, the time and the setting, and comes only above the limit.

    ``excess`` is the rate over its limit, both as means over the orbit. It differs from the
    power ratio where light or lift change along an eccentric orbit. An excess of 1e-9 is
    round-off, so a loss at the limit. The interior gives 3 quarters of the power.
    """
    limit = 8.0 / excess if excess else np.inf
    budget = {'power_needed_W': ratio, 'power_available_W': 1.0}
    budget |= {'rate_limit_kg_s': limit, 'rate_interior_kg_s': 0.75 * limit}
    result = SimpleNamespace(
        rate_branch=branch, mdot=8.0, diagnostics={'energy': {key: budget}}
    )
    row = {'Time': 22.0}
    store_budget(row, result)
    assert row['esc_limit_interior'] == (
        0.75 * limit if excess else -1.0
    )  # not cut at the rate
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.escape.energy'):
        assert warn_energy_ratio(row) is logged
    text = (
        'At 22 yr the gas loss needs more power than star and interior give, on all or a part '
        f'of the orbit (esc_energy_ratio = {ratio:.10g}, ratio of the mean powers while gas leaves)'
    )
    assert (text in caplog.text) is logged and len(caplog.records) == int(logged)
    assert ('escape.zephyrus.bolometric_limit = true caps it' in caplog.text) is logged
