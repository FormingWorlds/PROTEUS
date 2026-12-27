"""Unit tests for ``proteus.escape.energy``, the power budget of a fast gas loss.

Invariants checked: boil-off follows the Parker wind up to the power limit and
the energy balance above it; no loss needs more power than star and interior give while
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
from scipy.constants import G, atomic_mass, k
from scipy.integrate import quad
from scipy.optimize import bisect, brentq

from proteus.config._escape import Escape, Zephyrus
from proteus.escape.dispatcher import (
    PROFILE_ISOTHERMAL,
    PROFILE_KEPT,
    REGIME_CODES,
    decode_flags,
    run_dispatcher,
)
from proteus.escape.energy import warn_power_ratio
from proteus.escape.wrapper import limit_escape_step
from proteus.utils.constants import M_earth, M_sun, element_list, gas_list

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

STEPS = json.loads(
    (PROTEUS_ROOT / 'tests' / 'data' / 'escape' / 'power_ratio_steps.json').read_text()
)
LOSS = json.loads(
    (PROTEUS_ROOT / 'tests' / 'data' / 'escape' / 'boiloff_coupled_loss.json').read_text()
)
GAS = 1.21e22  # gas that the planet of LOSS loses in the estimate of its loss time [kg]
P_PHOTO = 2.0e3  # photosphere of the default settings, 20 mbar [Pa]
KAPPA = Zephyrus().kappa_photo  # default opacity of the photosphere [m2 kg-1]


def _run(row, column, star_mass, current=True, **settings):
    """Run the dispatcher through PROTEUS on a helpfile row and a column, base to top."""
    config = SimpleNamespace(
        escape=Escape(module='zephyrus', zephyrus=Zephyrus(**settings)),
        star=SimpleNamespace(mass=star_mass),
        atmos_clim=SimpleNamespace(module='agni', p_top=1e-10),
    )
    atmos_o = SimpleNamespace(escape_profile=column, escape_profile_current=current)
    run_dispatcher(config, row, atmos_o=atmos_o, dt=1.0)
    return row


def _stored_column(name):
    """The column of a stored step, base to top; AGNI stores its levels from the top."""
    raw = STEPS[name]['column']
    column = {key: np.array(raw[key])[::-1] for key in ('p', 'r', 'T', 'cp')}
    return column | {'vmr': {g: np.array(x)[::-1] for g, x in raw['vmr'].items()}}


def _dispatch(name, cp='stored', settings=None, current=True, stand_in=False, **row):
    """Run the dispatcher on a stored first loss step and return its helpfile row.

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
    m = mass_amu * atomic_mass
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


def _power_balance(row, star_mass, m, T_wind, heat, r_photo):
    """Rate that star and interior pay for, and that of the interior alone [kg s-1].

    ``heat`` [J kg-1] is what the gas gives off, ``m`` [kg] its particle mass. The
    starlight falls on the disc where the lift equals the heat, a root of the cubic
    r^3 / (2 r_H^3) - A r + 1 = 0, and on the surface disc for a gas that takes up heat.
    An interior that takes up heat gives no power. If the heat pays for everything, no
    limit exists: inf and the -1 of the helpfile column.
    """
    M, R = row['M_planet'], row['R_int']
    r_h = row['semimajorax'] * (1.0 - row['eccentricity'])
    r_h *= (M / (3.0 * star_mass * M_sun)) ** (1.0 / 3.0)
    need = G * M * (1 / R + R**2 / (2 * r_h**3) - 1.5 / r_h) + 0.5 * k * T_wind / m - heat
    if need <= 0.0:
        return np.inf, -1.0
    A = 1.0 / R + R**2 / (2 * r_h**3) - heat / (G * M)
    roots = np.roots([1.0 / (2 * r_h**3), 0.0, -A, 1.0])
    inside = roots[np.isreal(roots)].real
    inside = inside[(inside >= R * (1 - 1e-9)) & (inside <= r_h)]
    disc = min(inside.min() if inside.size else r_h, r_photo) if heat > 0.0 else R
    interior = 4.0 * np.pi * R**2 * max(row['F_int'], 0.0) / need
    return np.pi * disc**2 * row['F_ins'] / need + interior, interior


def _orbit_mean(row, rate, *args):
    """Mean over the orbit in time [kg s-1] of the smaller of ``rate`` and the energy balance.

    Kepler's dt goes as (1 - e cos E) dE. Each phase is a circular orbit at its separation,
    with the starlight that has the orbit mean ``F_ins``. The integral is split where the
    limit starts to act, since without any power the rate jumps there.
    """
    e = row['eccentricity']

    def circle(E):
        """Time weight, and the rate that star and interior pay for at the anomaly E."""
        d = 1.0 - e * np.cos(E)
        at = {'eccentricity': 0.0, 'semimajorax': row['semimajorax'] * d}
        at['F_ins'] = row['F_ins'] * np.sqrt(1.0 - e**2) / d**2
        return d, _power_balance(row | at, *args)[0]

    split = None
    if circle(np.pi)[1] < rate <= circle(0.0)[1]:
        split = [bisect(lambda E: (circle(E)[1] < rate) - 0.5, 0.0, np.pi, xtol=1e-14)]

    def loss(E):
        d, paid = circle(E)
        return d * min(rate, paid)

    return quad(loss, 0.0, np.pi, points=split, limit=200)[0] / np.pi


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
    return at_photo[0] * atomic_mass, heat, at_photo[1]


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_boiloff_follows_the_parker_wind_up_to_the_power_limit(validation_plot):
    """The boil-off rate is the Parker wind, or the rate that the energy balance allows.

    Physical scenario: 6 isothermal columns of H2 or He whose 20 mbar level is at
    0.3, 0.5 and 0.8 Bondi radii, and the first loss step of a 0.76 Earth-mass planet
    with its 20 mbar level above the Bondi radius. References: without the limit
    4 pi G M Mach / (kappa c_s) of Owen & Wu (2016) to 1e-8, with the Mach number
    from a root of the Parker equation; with the limit the smaller of that rate and
    the energy balance to 1e-6, also in the 2 columns that record the budget.
    Discrimination: a wind at T_eqm, an opacity taken in cm2 g-1, and the step of the
    0.76 Earth-mass planet without the limit miss.
    """
    points = []  # radius and 3 rates in units of 4 pi G M / (kappa c_s)
    for gas, x in product(('H2', 'He'), (0.3, 0.5, 0.8)):
        row, column, m = _isothermal_state(gas, x)
        T_wind = row['T_eqm'] / 2**0.25
        rows = [_run(dict(row), column, 1.0, power_limit=on) for on in (False, True)]
        free, held = (r['esc_rate_total'] for r in rows)
        parker = _parker(row, m, T_wind, x)
        assert free == pytest.approx(parker, rel=1e-8)
        assert abs(_parker(row, m, row['T_eqm'], x * 2**0.25) / free - 1.0) > 0.05
        assert _parker(row, m, T_wind, x, kappa=10.0 * KAPPA) < 0.2 * free
        heat = 3.5 * k / m * (row['T_surf'] - T_wind)
        paid, interior = _power_balance(row, 1.0, m, T_wind, heat, r_photo=np.inf)
        law = min(parker, paid)
        assert held == pytest.approx(law, rel=1e-6)
        for r, rate in zip(rows, (parker, law)):
            assert r['esc_power_ratio'] == pytest.approx(rate / paid, rel=1e-6)
            assert r['esc_limit_interior'] == pytest.approx(interior, rel=1e-6)
        assert ('power_limited' in decode_flags(rows[1]['esc_flags'])) is bool(paid < parker)
        points.append(np.array([x, free, held, law]) / [1.0, *[parker / _mach(x)] * 3])

    free = _dispatch('boiling', settings={'power_limit': False})
    held = _dispatch('boiling')
    T_wind = free['T_eqm'] / 2**0.25
    m, heat, r_photo = _column_reference(free['T_surf'], T_wind, _stored_column('boiling'))
    x = r_photo * 2.0 * k * T_wind / (G * free['M_planet'] * m)
    unit = _parker(free, m, T_wind, x)
    assert x > 1.0 and free['esc_rate_total'] == pytest.approx(unit, rel=1e-8)
    paid, interior = _power_balance(
        free, STEPS['boiling']['star_mass'], m, T_wind, heat, r_photo
    )
    assert held['esc_rate_total'] == pytest.approx(paid, rel=1e-6)
    assert free['esc_power_ratio'] == pytest.approx(unit / paid, rel=1e-6) and unit > 40 * paid
    assert held['esc_limit_interior'] == pytest.approx(interior, rel=1e-6)
    points.append([x, *(rate / unit for rate in (unit, held['esc_rate_total'], paid))])
    xs, off, on, law = np.array(points).T

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 5))
        line = np.linspace(0.2, 1.2 * x, 80)
        ax.semilogy(line, [_mach(q) for q in line], '-', label='Parker wind, at most Mach 1')
        ax.semilogy(
            xs, law, '_', ms=22, mew=2, label='Smaller of Parker wind and energy balance'
        )
        ax.semilogy(xs, off, 'o', ms=9, mfc='none', label='PROTEUS, limit off')
        ax.semilogy(xs, on, 'x', ms=7, label='PROTEUS, limit on')
        ax.set_xlabel('Radius of the 20 mbar level / Bondi radius')
        ax.set_ylabel(r'Boil-off rate $\times\ \kappa c_s / (4 \pi G M)$')
        ax.set_ylim(5e-3, 2.0)
        fig.legend(loc='outside upper center', ncols=2, fontsize=9)
        return fig

    validation_plot(figure, 'escape_boiloff_power_limit')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_a_coupled_run_loses_its_gas_at_the_power_at_hand(validation_plot):
    """Each step of a coupled run closes its power budget, and the gas lasts for decades.

    Physical scenario: the 0.76 Earth-mass planet of a coupled run loses 1.21e22 kg of gas
    beside its M dwarf. Each stored step has the state and the column that escape read.
    References: the energy balance of this module for each step to 1e-6, and 30 to 130 yr, half
    to twice the gas mass over the first rate at the limit. Discrimination: the same run
    without the limit loses the gas too early and needs more than 40 times the power.
    """
    star, power_ratio = LOSS['star_mass'], []
    for step in LOSS['steps']:
        stored, raw = step['row'], step['column']
        column = {key: np.array(raw[key]) for key in ('p', 'r', 'T', 'cp')}
        column['vmr'] = {g: np.full(column['p'].size, x) for g, x in raw['vmr'].items()}
        row = {f'{g}_vmr': 0.0 for g in gas_list} | stored
        row |= dict.fromkeys(('esc_rate_total', 'esc_rate_O', 'esc_rate_branch'), np.nan)
        _run(row, column, star)
        T_wind = stored['T_eqm'] / 2**0.25
        m, heat, r_photo = _column_reference(stored['T_surf'], T_wind, column)
        x = r_photo * 2.0 * k * T_wind / (G * stored['M_planet'] * m)
        paid, interior = _power_balance(stored, star, m, T_wind, heat, r_photo)
        booked = stored['esc_rate_total']
        assert booked <= paid * (1.0 + 1e-6)
        assert booked == pytest.approx(min(_parker(stored, m, T_wind, x), paid), rel=1e-6)
        assert row['esc_rate_total'] == pytest.approx(booked, rel=1e-6)
        assert stored['esc_limit_interior'] == pytest.approx(interior, rel=1e-6)
        power_ratio.append(booked / paid)

    rows = [step['row'] for step in LOSS['steps']]
    start = rows[0]['Time_before']
    t = np.array([start, *(r['Time'] for r in rows)])
    lost = np.array([0.0, *(r['esc_kg_cumulative'] for r in rows)])
    t_off, lost_off, ratio_off = (np.array(x) for x in LOSS['off'].values())
    assert 30.0 < np.interp(GAS, lost, t) - start < 130.0
    assert np.interp(GAS, lost_off, t_off) - t_off[0] < 30.0
    assert ratio_off.max() > 40.0

    def figure():
        import matplotlib.pyplot as plt

        fig, (top, low) = plt.subplots(2, 1, sharex=True, figsize=(6.4, 6.6))
        lines = (top, lost / 1e22, lost_off / 1e22), (low, power_ratio, ratio_off[1:])
        for ax, y, y_off in lines:
            ax.plot((t - start)[-len(y) :], y, 'o-', ms=4, label='Limit on')
            ax.plot((t_off - t_off[0])[-len(y_off) :], y_off, 's--', ms=4, label='Limit off')
        top.axhline(GAS / 1e22, ls=':', color='0.5', label=r'$1.21 \times 10^{22}$ kg')
        low.axhline(1.0, ls=':', color='0.5')
        low.set_yscale('log')
        low.set_xlabel('Time since the loss began [yr]')
        top.set_ylabel(r'Lost gas [$10^{22}$ kg]')
        low.set_ylabel('Power ratio')
        fig.legend(
            *top.get_legend_handles_labels(), loc='outside upper center', ncols=3, fontsize=9
        )
        return fig

    validation_plot(figure, 'escape_coupled_power_limit')


@pytest.mark.physics_invariant
@pytest.mark.parametrize('T_surf', [1500.0, 3000.0, 4500.0])
@pytest.mark.parametrize('limit', [True, False])
def test_constant_heat_capacity_gives_the_closed_form(T_surf, limit):
    """The ratio and the interior rate of a column with constant cp follow the energy balance.

    With cp = 9000 J/kg/K the gas of the 0.76 Earth-mass planet gives off
    cp (T_surf - T_wind). At 4500 K its disc has a 2.6 times larger radius than at
    1500 K. Discrimination: leaving the heat out misses by more than 9 percent.
    """
    row = _dispatch('boiling', cp=9.0e3, T_surf=T_surf, settings={'power_limit': limit})
    assert row['esc_rate_branch'] == REGIME_CODES['boiloff']
    T_wind = row['T_eqm'] / 2**0.25
    m, _, r_photo = _column_reference(T_surf, T_wind, _stored_column('boiling'))
    args = row, STEPS['boiling']['star_mass'], m, T_wind
    total, interior = _power_balance(*args, 9.0e3 * (T_surf - T_wind), r_photo)
    assert row['esc_power_ratio'] == pytest.approx(row['esc_rate_total'] / total, rel=1e-6)
    assert row['esc_limit_interior'] == pytest.approx(interior, rel=1e-6)
    assert (row['esc_power_ratio'] == pytest.approx(1.0, rel=1e-9)) is limit
    assert ('power_limited' in decode_flags(row['esc_flags'])) is limit
    assert interior / _power_balance(*args, 0.0, r_photo)[1] > 1.09


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('name', 'branch', 'held', 'ratio', 'interior'),
    [
        ('boiling', 'boiloff', 6.098e12, 42.52, 3.367e12),
        ('overflowing', 'roche_overflow', 1.735e13, 36.51, 2.187e12),
    ],
)
def test_stored_loss_steps_are_held_at_the_power_at_hand(name, branch, held, ratio, interior):
    """The first loss step of 2 coupled runs, one for each branch under the power limit.

    ``boiling`` is a 0.76 Earth-mass planet that boils off, ``overflowing`` a 10 Earth-mass
    planet that loses its gas through the inner Lagrange point. Without the limit the
    dispatcher gives the stored rate again. The expected values come from an
    evaluation of the energy balance on the raw files that shares no code with PROTEUS.
    """
    free = _dispatch(name, settings={'power_limit': False})
    row = _dispatch(name)
    assert row['esc_rate_branch'] == free['esc_rate_branch'] == REGIME_CODES[branch]
    stored = STEPS[name]['row']['esc_rate_total']
    assert free['esc_rate_total'] == pytest.approx(stored, rel=1e-3)
    assert free['esc_power_ratio'] == pytest.approx(ratio, rel=2e-3)
    assert row['esc_rate_total'] == pytest.approx(held, rel=2e-3)
    assert row['esc_power_ratio'] == pytest.approx(1.0, rel=1e-9)
    for case in (free, row):
        assert case['esc_limit_interior'] == pytest.approx(interior, rel=2e-3)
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
    row, diatomic = (_dispatch('boiling', cp=cp, current=False) for cp in ('stored', None))
    assert row['esc_profile_source'] == PROFILE_KEPT
    fresh = _dispatch('boiling')
    assert row['esc_limit_interior'] == pytest.approx(fresh['esc_limit_interior'], rel=2e-3)
    assert diatomic['esc_limit_interior'] < 0.99 * row['esc_limit_interior']


@pytest.mark.physics_invariant
def test_the_stand_in_column_takes_the_heat_from_the_hot_surface():
    """Without a column the gas cools from T_surf, not from the T_eqm of the stand-in."""
    gas = {f'{g}_vmr': x[-1] for g, x in STEPS['boiling']['column']['vmr'].items()}
    row = _dispatch('boiling', stand_in=True, **gas)
    cold = _dispatch('boiling', stand_in=True, T_surf=row['T_eqm'], **gas)
    assert row['esc_profile_source'] == PROFILE_ISOTHERMAL
    assert row['esc_rate_branch'] == cold['esc_rate_branch'] == REGIME_CODES['boiloff']
    assert row['esc_limit_interior'] > 1.3 * cold['esc_limit_interior'] > 0.0


@pytest.mark.physics_invariant
def test_a_branch_with_its_own_power_limit_records_zero():
    """A cold, bound envelope escapes in an energy-limited or hydrostatic branch: no budget."""
    far = {'semimajorax': 1.5e12, 'T_eqm': 150.0}
    row = _dispatch('boiling', M_planet=5.972e25, esc_power_ratio=7.0, **far)
    assert row['esc_rate_total'] > 0.0
    assert row['esc_rate_branch'] not in (
        REGIME_CODES['boiloff'],
        REGIME_CODES['roche_overflow'],
    )
    assert row['esc_power_ratio'] == pytest.approx(0.0, abs=0.0)
    assert row['esc_limit_interior'] == pytest.approx(0.0, abs=0.0)


@pytest.mark.physics_invariant
def test_the_limit_ends_where_the_heat_pays_for_lift_and_speed():
    """Heat that pays for the lift alone leaves a finite limit, as the speed costs too.

    With cp = 18800 J/kg/K the gas of the 0.76 Earth-mass planet gives off 47.3 MJ/kg,
    more than the lift of 46.8 and less than lift and speed together.
    """
    row = _dispatch('boiling', cp=1.88e4)
    T_wind = row['T_eqm'] / 2**0.25
    m, _, r_photo = _column_reference(row['T_surf'], T_wind, _stored_column('boiling'))
    heat = 1.88e4 * (row['T_surf'] - T_wind)
    _, interior = _power_balance(row, STEPS['boiling']['star_mass'], m, T_wind, heat, r_photo)
    assert row['esc_limit_interior'] == pytest.approx(interior, rel=1e-6) and interior > 1e13
    assert 0.0 < row['esc_power_ratio'] < 1.0


@pytest.mark.physics_invariant
def test_gas_that_pays_for_its_own_lift_has_no_limit():
    """With cp = 30 kJ/kg/K the heat of the gas exceeds the need: the loss stays, without a mark."""
    row = _dispatch('boiling', cp=3.0e4)
    stored = STEPS['boiling']['row']['esc_rate_total']
    assert row['esc_rate_total'] == pytest.approx(stored, rel=1e-3)
    assert (row['esc_power_ratio'], row['esc_limit_interior']) == (0.0, -1.0)
    assert 'power_limited' not in decode_flags(row['esc_flags'])


@pytest.mark.parametrize('T_surf', [np.nan, np.inf, None, 0.0, -5.0])
def test_a_step_without_a_surface_temperature_has_no_escape(caplog, T_surf):
    """The heat of the gas needs T_surf, so a step without a positive one loses no gas.

    A NaN becomes 0 K when the row goes into the helpfile, so 0 counts as missing too.
    """
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.escape.dispatcher'):
        row = _dispatch('boiling', T_surf=T_surf, esc_limit_interior=5.0)
    assert 'no valid T_surf' in caplog.text
    assert (row['esc_rate_total'], row['esc_limit_interior']) == (0.0, 0.0)


@pytest.mark.physics_invariant
def test_an_interior_that_takes_up_heat_pays_for_no_loss():
    """Zero and inward heat flux give an interior rate of exactly 0, and the star pays alone."""
    for F_int in (0.0, -50.0):
        row = _dispatch('boiling', F_int=F_int)
        assert row['esc_limit_interior'] == 0.0 and row['esc_rate_total'] > 1e12
        assert row['esc_power_ratio'] == pytest.approx(1.0, rel=1e-9)
    dark = _dispatch('boiling', F_int=-5.0, F_ins=0.0, F_xuv=0.0)
    assert (
        dark['esc_rate_total'] == dark['esc_limit_interior'] == dark['esc_power_ratio'] == 0.0
    )
    free = _dispatch('boiling', F_int=0.0, F_ins=0.0, settings={'power_limit': False})
    assert free['esc_power_ratio'] == np.inf and warn_power_ratio(free | {'Time': 1.0})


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
    row = _dispatch('boiling', settings={'power_limit': limit})
    config = SimpleNamespace(escape=Escape(module='zephyrus'))
    args = {'reservoir': 'pxuv', 'max_frac': 0.3, 'min_thresh': 1e16, 'config': config}
    assert limit_escape_step(row, 1.0, **args) > 0.0
    assert row['esc_power_ratio'] > 0.99 and row['esc_limit_interior'] > 1e12
    assert ('power_limited' in decode_flags(row['esc_flags'])) is limit
    if 'empty' in refusal:
        row.update({f'{e}_kg_atm': 0.0 for e in element_list})
    row.update({key: x for key, x in refusal.items() if key == 'H_kg_atm'})
    args['min_thresh'] = refusal.get('min_thresh', 1e16)
    assert limit_escape_step(row, refusal.get('dt', 1.0), **args) == 0.0
    assert row['esc_rate_total'] == row['esc_power_ratio'] == row['esc_limit_interior'] == 0.0
    assert decode_flags(row['esc_flags']) == ['bondi_inflated', 'near_roche']
    assert warn_power_ratio(row | {'Time': 1.0}) is False


@pytest.mark.physics_invariant
def test_an_admitted_residual_stops_at_the_smaller_of_its_2_caps():
    """Past the boil-off threshold the interior luminosity caps the wind, then the power.

    With a cold surface the gas gives off no heat and its speed comes on top of the lift,
    so the power limit is the lower cap. A hot surface pays for most of the lift, so the
    luminosity cap stays.
    """
    residual = {'residual_mode': 'luminosity_capped', 'lambda_crit': 1.0}
    state = {'cp': 1.0e4, 'F_int': 1.0e5, 'F_ins': 1.0e4}
    for T_surf, held in ((400.0, 'power_limited'), (3000.0, 'luminosity_capped')):
        row = _dispatch('boiling', T_surf=T_surf, settings=residual, **state)
        off = _dispatch(
            'boiling', T_surf=T_surf, settings=residual | {'power_limit': False}, **state
        )
        flags = decode_flags(row['esc_flags'])
        assert held in flags and 'bolometric_residual' in flags
        assert ('luminosity_capped' in flags) is (held == 'luminosity_capped')
        assert 'luminosity_capped' in decode_flags(off['esc_flags'])
        expected = off['esc_rate_total'] / max(off['esc_power_ratio'], 1.0)
        assert row['esc_rate_total'] == pytest.approx(expected, rel=1e-9)
        assert (off['esc_power_ratio'] > 1.0) is (held == 'power_limited')


@pytest.mark.physics_invariant
def test_the_columns_of_an_eccentric_orbit_follow_the_mean_in_time():
    """Both columns of a boil-off row, for a limit that lowers no phase and for one that acts.

    The first one is recorded at apoapsis, where it is smallest. The second one is the mean of
    the smaller of loss and limit, for the interior alone and for both powers.
    """
    e, star, column = 0.3, STEPS['boiling']['star_mass'], _stored_column('boiling')
    for F_int, F_ins, acts in ((1e9, None, False), (8.876e6, 0.0, True)):
        state = {'eccentricity': e, 'F_int': F_int} | (
            {} if F_ins is None else {'F_ins': F_ins}
        )
        row = _dispatch('boiling', **state)
        free = _dispatch('boiling', settings={'power_limit': False}, **state)
        T_wind = row['T_eqm'] / 2**0.25
        m, heat, r_photo = _column_reference(row['T_surf'], T_wind, column)
        args = star, m, T_wind, heat, r_photo
        rate = free['esc_rate_total']
        assert ('power_limited' in decode_flags(row['esc_flags'])) is acts
        if acts:
            paid = interior = _orbit_mean(row, rate, *args)
            assert paid < 0.99 * rate
        else:
            far = {'eccentricity': 0.0, 'semimajorax': row['semimajorax'] * (1.0 + e)}
            far['F_ins'] = row['F_ins'] * np.sqrt(1.0 - e**2) / (1.0 + e) ** 2
            paid, interior = _power_balance(row | far, *args)
        assert row['esc_limit_interior'] == pytest.approx(interior, rel=1e-4)
        assert row['esc_power_ratio'] == pytest.approx(row['esc_rate_total'] / paid, rel=1e-4)


@pytest.mark.physics_invariant
def test_the_limit_never_raises_a_rate_and_never_exceeds_the_power():
    """Over a wide range of states boil-off is the smaller of the wind and the energy balance.

    The surface, the heat capacity and both fluxes vary over 1 to 6 decades, down to an
    interior that takes up heat, on a circular and an eccentric orbit. The reference is
    the energy balance of this module at each phase of the orbit, to 1e-6 on a circular
    orbit and 1e-4 for the mean over an orbit. Where another branch wins, it is above the limit.
    """
    pytest.importorskip('hypothesis')
    from hypothesis import example, given, settings
    from hypothesis import strategies as st

    star, T_wind = STEPS['boiling']['star_mass'], STEPS['boiling']['row']['T_eqm'] / 2**0.25
    m, _, r_photo = _column_reference(3000.0, T_wind, _stored_column('boiling'))

    @settings(max_examples=40, deadline=None)
    @given(
        T_surf=st.floats(300.0, 6000.0),
        cp=st.floats(1e2, 2e4),
        F_int=st.floats(-1e3, 1e7),
        F_ins=st.floats(0.0, 1e7),
        e=st.sampled_from([0.0, 0.2]),
    )
    @example(T_surf=3131.0, cp=18729.0, F_int=0.0, F_ins=0.0, e=0.2)  # a jump on the orbit
    def check(T_surf, cp, F_int, F_ins, e):
        state = {'cp': cp, 'T_surf': T_surf, 'F_int': F_int, 'F_ins': F_ins, 'eccentricity': e}
        free = _dispatch('boiling', settings={'power_limit': False}, **state)
        held = _dispatch('boiling', **state)
        rate, limited = free['esc_rate_total'], held['esc_rate_total']
        assert np.isfinite(limited) and 0.0 <= limited <= rate
        args = star, m, T_wind, cp * (T_surf - T_wind), r_photo
        paid, interior = _power_balance(free, *args)
        rel = 1e-6 if e == 0.0 else 1e-4
        mean = min(rate, paid) if e == 0.0 else _orbit_mean(free, rate, *args)
        if held['esc_rate_branch'] == REGIME_CODES['boiloff']:
            assert limited == pytest.approx(mean, rel=rel)
            if e == 0.0:
                assert held['esc_limit_interior'] == pytest.approx(interior, rel=1e-6)
        else:
            assert limited >= mean * (1.0 - rel)

    check()


@pytest.mark.parametrize(
    ('ratio', 'logged'),
    [
        (0.0, False),
        (1.0, False),
        (1.0 + 1e-12, False),
        (1.00000001, True),
        (1.0001, True),
        (42.5, True),
    ],
)
def test_a_ratio_above_one_is_warned(caplog, ratio, logged):
    """The warning names the ratio, the time and the setting, and comes only above the limit.

    A ratio that rounds to 1 is a loss at the power limit, so it logs nothing.
    """
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.escape.energy'):
        assert warn_power_ratio({'esc_power_ratio': ratio, 'Time': 22.0}) is logged
    text = (
        'At 22 yr the gas loss needs more power than star and interior give '
        f'(esc_power_ratio = {ratio!r})'
    )
    assert (text in caplog.text) is logged and len(caplog.records) == int(logged)
    assert ('escape.zephyrus.power_limit = true caps it' in caplog.text) is logged
