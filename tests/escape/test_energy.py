"""Unit tests for ``proteus.escape.energy``, the power a fast gas loss needs over the power at hand.

Invariants checked: the ratio equals the closed form for a constant heat
capacity and is linear in the escape rate; gas that cools on its way needs less
power and gas that warms needs more; a planet that fills its Hill sphere lifts
nothing; the starlight at hand does not depend on the eccentricity; the rates
with an energy limit of their own record 0.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import PROTEUS_ROOT
from scipy.constants import Avogadro, G, R

from proteus.config import read_config_object
from proteus.config._escape import Escape, Zephyrus
from proteus.escape.dispatcher import PROFILE_KEPT, REGIME_CODES, decode_flags, run_dispatcher
from proteus.escape.energy import energy_ratio, gas_heat, warn_energy_ratio
from proteus.escape.wrapper import run_escape
from proteus.utils.constants import M_sun, element_list, gas_list

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

STEPS = json.loads(
    (PROTEUS_ROOT / 'tests' / 'data' / 'escape' / 'energy_ratio_steps.json').read_text()
)
M_H2 = 2.016e-3  # kg mol-1


def _stored_step(name, vmr=None, cp='stored', settings=None, current=True, **row):
    """Config, helpfile row and atmosphere of a stored loss step.

    The row starts without the stored rate and branch, so both come from this call.
    ``current`` is False for the column of an earlier solve.
    """
    case = STEPS[name]
    hf_row = {f'{g}_vmr': 0.0 for g in gas_list} | case['row']
    hf_row |= dict.fromkeys(('esc_rate_total', 'esc_rate_O', 'esc_rate_branch'), np.nan) | row
    # AGNI stores its levels from the top; escape reads them from the base.
    raw = case['column']
    column = {k: np.array(raw[k])[::-1] for k in ('p', 'r', 'T', 'cp')}
    column['vmr'] = {g: np.array(x)[::-1] for g, x in (vmr or raw['vmr']).items()}
    if cp is None:
        del column['cp']
    elif cp != 'stored':
        column['cp'] = np.full(column['p'].size, cp)
    config = SimpleNamespace(
        escape=Escape(module='zephyrus', zephyrus=Zephyrus(**(settings or {}))),
        star=SimpleNamespace(mass=case['star_mass']),
        atmos_clim=SimpleNamespace(module='agni', p_top=1e-10),
    )
    return (
        config,
        hf_row,
        SimpleNamespace(escape_profile=column, escape_profile_current=current),
    )


def _dispatch(name, **changes):
    """Run the dispatcher on the step of :func:`_stored_step` and return its helpfile row."""
    config, hf_row, atmos_o = _stored_step(name, **changes)
    returned = run_dispatcher(config, hf_row, atmos_o=atmos_o, dt=1.0)
    assert returned == pytest.approx(hf_row['esc_rate_total'], rel=1e-15)
    return hf_row


def _closed_form(row, r_h, T_out, heat):
    """Power ratio of a hydrogen stream at T_out [K] that gives off ``heat`` [J kg-1]."""
    M, R_int = row['M_planet'], row['R_int']
    tide = 0.5 * (R_int / r_h) ** 3
    lift = G * M / R_int * (1.0 + tide) - 1.5 * G * M / r_h
    need = lift + 0.5 * R * T_out / M_H2 - heat
    supply = np.pi * r_h**2 * row['F_ins'] + 4.0 * np.pi * R_int**2 * row['F_int']
    return row['esc_rate_total'] * need / supply


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_constant_heat_capacity_gives_the_closed_form(validation_plot):
    """A hydrogen column with constant cp needs the power of the closed form.

    Physical scenario: a loss step of a 0.77 Earth-mass planet whose
    envelope is replaced by hydrogen, with cp = 9000 J/kg/K at every level and
    surface temperatures of 1500 to 4500 K. Reference: the first law of a steady
    stream, rate (lift + c_s^2 / 2 - cp (T_surf - T_wind)) over the power of
    the star on the Hill disc and of the interior. Discrimination: leaving
    out the heat misses by more than 15 percent, and the potential of the planet
    alone, G M (1/R_int - 1/r_H), by more than 2 percent.
    """
    cp, T_surf = 9.0e3, np.linspace(1500.0, 4500.0, 7)
    case = STEPS['boil_off']
    first, star_mass = case['row'], case['star_mass'] * M_sun
    vmr = {'H2': np.ones(len(case['column']['p']))}
    assert first['eccentricity'] == pytest.approx(0.0, abs=0.0)
    r_h = first['semimajorax'] * (first['M_planet'] / (3.0 * star_mass)) ** (1.0 / 3.0)
    ratio, exact, no_heat, planet_only = [], [], [], []
    for T in T_surf:
        row = _dispatch('boil_off', vmr=vmr, cp=cp, T_surf=T)
        assert row['esc_rate_branch'] == REGIME_CODES['boiloff']
        T_wind = row['T_eqm'] / 2**0.25
        heat = cp * (T - T_wind)
        exact.append(_closed_form(row, r_h, T_wind, heat))
        no_heat.append(_closed_form(row, r_h, T_wind, 0.0))
        ratio.append(row['esc_energy_ratio'])
        # Lift that the stellar tide saves [J kg-1].
        tide = G * row['M_planet'] / r_h * (0.5 - 0.5 * (row['R_int'] / r_h) ** 2)
        planet_only.append(_closed_form(row, r_h, T_wind, heat - tide))
    np.testing.assert_allclose(ratio, exact, rtol=1e-4)
    assert np.all(np.diff(ratio) < 0.0)
    assert np.all(np.array(no_heat) / ratio > 1.15)
    assert np.all(np.array(planet_only) / ratio > 1.02)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(T_surf, exact, '-', label='Closed form')
        ax.plot(T_surf, no_heat, '--', label='Without the heat that the gas gives off')
        ax.plot(T_surf, ratio, 'o', label='Dispatcher through PROTEUS')
        ax.set_xlabel(r'Surface temperature $T_\mathrm{surf}$ [K]')
        ax.set_ylabel('Power ratio [1]')
        ax.set_ylim(0.0, 1.35 * max(no_heat))
        legend = ax.legend(fontsize=8, loc='upper right')
        fig.tight_layout()
        fig.canvas.draw()
        top_line = ax.transData.transform((T_surf[0], max(no_heat)))[1]
        assert legend.get_window_extent().y0 > top_line, 'the legend covers a line'
        return fig

    validation_plot(figure, 'escape_energy_ratio')


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('name', 'branch', 'expected'),
    [('boil_off', 'boiloff', 2.7061), ('roche_lobe_loss', 'roche_overflow', 2.9493)],
)
def test_stored_loss_steps_give_the_ratio_of_a_separate_evaluation(name, branch, expected):
    """A loss step of 2 planets with rounded values, one for each branch without an energy limit.

    ``boil_off`` is a 0.77 Earth-mass planet that boils off, ``roche_lobe_loss`` a 10 Earth-mass
    planet that loses its gas through the inner Lagrange point. The dispatcher
    gives the stored rate again. ``expected`` comes from an evaluation of the
    first law on the stored values that shares no code with PROTEUS.
    """
    row = _dispatch(name)
    assert row['esc_rate_branch'] == REGIME_CODES[branch]
    assert row['esc_rate_total'] == pytest.approx(
        STEPS[name]['row']['esc_rate_total'], rel=1e-3
    )
    assert row['esc_energy_ratio'] == pytest.approx(expected, rel=2e-3)
    # A diatomic gas with 7/2 R gives off less heat than these hot columns do.
    assert _dispatch(name, cp=None)['esc_energy_ratio'] > 1.015 * row['esc_energy_ratio']


def test_the_column_of_an_earlier_solve_keeps_its_heat_capacity():
    """After a rejected solve the ratio still takes the cp stored with the column it reads."""
    row = _dispatch('boil_off', current=False)
    assert row['esc_profile_source'] == PROFILE_KEPT
    assert row['esc_energy_ratio'] == pytest.approx(2.7061, rel=1e-4)
    diatomic = _dispatch('boil_off', cp=None, current=False)
    assert diatomic['esc_energy_ratio'] == pytest.approx(3.1344, rel=1e-4)


def test_a_branch_with_its_own_energy_limit_records_zero():
    """A cold, bound envelope escapes in an energy-limited or hydrostatic branch: no mark."""
    far = {'semimajorax': 1.5e12, 'T_eqm': 150.0}
    row = _dispatch('boil_off', M_planet=5.972e25, esc_energy_ratio=7.0, **far)
    assert row['esc_rate_total'] > 0.0
    assert row['esc_rate_branch'] not in (
        REGIME_CODES['boiloff'],
        REGIME_CODES['roche_overflow'],
    )
    assert row['esc_energy_ratio'] == pytest.approx(0.0, abs=0.0)


@pytest.mark.parametrize(
    'state, binds',
    [({'F_xuv': 1e-3, 'F_int': 1e5}, True), ({'F_xuv': 0.0, 'F_int': 5e5}, False)],
)
def test_the_luminosity_capped_residual_records_zero(state, binds):
    """The residual rate counts as boil-off and has an energy limit, also where it does not bind."""
    settings = {'residual_mode': 'luminosity_capped', 'lambda_crit': 1.0}
    if not binds:
        settings['kappa_photo'] = 1.0
    row = _dispatch('boil_off', settings=settings, esc_energy_ratio=7.0, **state)
    assert row['esc_rate_branch'] == REGIME_CODES['boiloff'] and row['esc_rate_total'] > 0.0
    flags = decode_flags(row['esc_flags'])
    assert 'bolometric_residual' in flags and ('luminosity_capped' in flags) is binds
    assert row['esc_energy_ratio'] == pytest.approx(0.0, abs=0.0)


@pytest.mark.physics_invariant
def test_gas_heat_integrates_the_heat_capacity_along_the_column():
    """cp rising linearly with T integrates to the difference of the squares.

    With cp = a T the heat is a (T_surf^2 - T_out^2) / 2 as long as the levels
    are linear in T. Outside the range of the column the cp of the nearest level
    holds, and without cp the gas counts as diatomic with the particle mass of
    the lowest level.
    """
    T = np.linspace(3000.0, 1000.0, 41)
    mmw = np.linspace(1.0, 3.0, T.size) * M_H2 / Avogadro
    column = SimpleNamespace(T=T, mmw=mmw)
    heat = gas_heat(column, 3000.0, 1000.0, cp=5.0 * T)
    assert heat == pytest.approx(2.5 * (3000.0**2 - 1000.0**2), rel=1e-12)
    below = gas_heat(column, 3000.0, 600.0, cp=5.0 * T)
    assert below - heat == pytest.approx(5.0 * 1000.0 * 400.0, rel=1e-12)
    skin = gas_heat(column, 3100.0, 1000.0, cp=5.0 * T)
    assert skin - heat == pytest.approx(5.0 * 3000.0 * 100.0, rel=1e-12)
    warmed = gas_heat(column, 3000.0, 3010.0, cp=5.0 * T)
    assert warmed == pytest.approx(-5.0 * 3000.0 * 10.0, rel=1e-12)
    diatomic = gas_heat(column, 3000.0, 1000.0)
    assert diatomic == pytest.approx(3.5 * R / M_H2 * 2000.0, rel=1e-4)


@pytest.mark.physics_invariant
def test_gas_heat_ends_where_the_column_reaches_the_outflow_temperature():
    """Levels above the outflow add no heat: the integral ends inside a level pair.

    With cp = 5 T the heat from 3000 K to 1510 K is 2.5 (3000^2 - 1510^2) J/kg on
    a column that goes on to 600 K, and also when its top turns warm again. A
    column that warms with height takes up the same heat on its way down again.
    """
    exact = 2.5 * (3000.0**2 - 1510.0**2)
    falling = np.linspace(3000.0, 600.0, 25)
    for T in (falling, np.append(falling, [1300.0, 2500.0, 400.0])):
        heat = gas_heat(SimpleNamespace(T=T), 3000.0, 1510.0, cp=5.0 * T)
        assert heat == pytest.approx(exact, rel=1e-12)
    rising = SimpleNamespace(T=falling[::-1])
    warmed = gas_heat(rising, 600.0, 1510.0, cp=5.0 * falling[::-1])
    assert warmed == pytest.approx(-2.5 * (1510.0**2 - 600.0**2), rel=1e-12)
    assert gas_heat(rising, 900.0, 900.0, cp=5.0 * falling) == pytest.approx(0.0, abs=0.0)


@pytest.mark.physics_invariant
def test_gas_heat_takes_the_heat_capacity_below_an_inversion():
    """The gas reaches 1500 K below the inversion, where cp is 1000 J/kg/K, not above it.

    Ending at the last level pair around 1500 K gives 1.93 MJ/kg in place of 1.5.
    An outflow colder than every level continues from the coldest one, not from the top.
    """
    T = np.array([3000.0, 1600.0, 1000.0, 2000.0, 900.0])
    cp = np.array([1000.0, 1000.0, 1000.0, 1200.0, 5000.0])
    heat = gas_heat(SimpleNamespace(T=T), 3000.0, 1500.0, cp=cp)
    assert heat == pytest.approx(1.5e6, rel=1e-12)
    colder = gas_heat(SimpleNamespace(T=T[:4]), 3000.0, 800.0, cp=cp[:4])
    assert colder == pytest.approx(2.2e6, rel=1e-12)


def _state(mass, radius, r_hill, rate, F_bol, F_int, T_out, e=0.0):
    """Dispatcher inputs and a boil-off result, reduced to what the ratio reads.

    Mass [kg], radii [m], rate [kg s-1], fluxes [W m-2], outflow temperature [K],
    eccentricity [1].
    """
    profile = SimpleNamespace(T=np.linspace(2000.0, T_out, 5))
    inputs = SimpleNamespace(
        M_p=mass, R_p=radius, F_bol=F_bol, F_int=F_int, e=e, profile=profile
    )
    diagnostics = {
        'bolometric': {'T_wind': T_out, 'c_s': np.sqrt(R * T_out / M_H2)},
        'roche': {'R_hill_periapsis': r_hill},
    }
    result = SimpleNamespace(
        rate_branch='boiloff', mdot=rate, flags={}, diagnostics=diagnostics
    )
    return inputs, result


@pytest.mark.physics_invariant
@pytest.mark.parametrize('hill', [1.0, 0.5])
def test_a_planet_that_fills_its_hill_sphere_lifts_nothing(hill):
    """At R_int >= r_H only the kinetic energy is left to pay, over the smaller disc."""
    radius, rate, T_out = 6.0e6, 1.0e14, 1000.0
    inputs, result = _state(6e24, radius, hill * radius, rate, 1.0e5, 50.0, T_out)
    supply = np.pi * radius**2 * (hill**2 * 1.0e5 + 4.0 * 50.0)
    expected = rate * 0.5 * R * T_out / M_H2 / supply
    ratio = energy_ratio(inputs, result, T_surf=3000.0, cp=np.zeros(5))
    assert ratio == pytest.approx(expected, rel=1e-12)
    assert energy_ratio(inputs, result, 3000.0, cp=np.full(5, 1e4)) == pytest.approx(0, abs=0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('e', [0.06, 0.5])
def test_the_starlight_at_hand_does_not_depend_on_the_eccentricity(e):
    """r_H^2 F is the same at every point of an orbit, so its mean is that of a circle.

    The Hill radius is the one at the closest approach, a (1 - e), and F_ins the
    mean over the orbit, which grows as 1 / sqrt(1 - e^2). With the interior flux
    of this test their plain product gives a ratio 6.8 percent too high at e = 0.06
    and 1.65 times the right one at e = 0.5.
    """
    radius, F_ins, F_int = 6.0e6, 1.0e5, 2.0e4  # [m], [W m-2]; r_H = radius on the circle

    def ratio_at(e):
        r_hill, flux = (1.0 - e) * radius, F_ins / np.sqrt(1.0 - e**2)
        inputs, result = _state(6e24, radius, r_hill, 1.0e14, flux, F_int, 1000.0, e)
        return energy_ratio(inputs, result, T_surf=3000.0, cp=np.zeros(5))

    circular = ratio_at(0.0)
    assert circular > 0.0
    assert ratio_at(e) == pytest.approx(circular, rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('mass_thresh', 'n_kg', 'refused'),
    [(1e16, 7e17, False), (1e25, 7e17, True), (1e16, np.nan, True)],
    ids=['capped', 'below the mass threshold', 'unreadable reservoir'],
)
def test_a_refused_step_records_neither_a_rate_nor_a_ratio(mass_thresh, n_kg, refused):
    """A loss that escape refuses after the dispatcher ran leaves 0 in every rate and in the ratio.

    The boil-off of ``boil_off`` asks for more than half of its 1.3e22 kg of gas in 1 yr. The
    limit on the loss of 1 step keeps the rate and the ratio, and the run warns. Below the
    mass threshold, or with a nitrogen mass that is not finite, nothing leaves: no warning.
    """
    stored, row, atmos_o = _stored_step('boil_off', N_kg_atm=n_kg, esc_energy_ratio=7.0)
    config = read_config_object(PROTEUS_ROOT / 'input' / 'dummy.toml')
    config.escape, config.star.mass = stored.escape, stored.star.mass
    config.outgas.mass_thresh = mass_thresh
    row |= {f'{e}_kg_total': row.get(f'{e}_kg_atm', 0.0) for e in element_list}
    run_escape(config, row, dt=1.0, atmos_o=atmos_o)
    assert row['esc_rate_branch'] == REGIME_CODES['boiloff']
    rates = [row[f'esc_rate_{e}'] for e in ('total', *element_list)]
    if refused:
        assert row['esc_step_kg'] == pytest.approx(0.0, abs=0.0)
        assert rates == pytest.approx([0.0] * len(rates), abs=0.0)
        assert row['esc_energy_ratio'] == pytest.approx(0.0, abs=0.0)
    else:
        assert row['esc_clamp_frac'] > 0.5 > config.escape.step_max_frac
        assert row['esc_step_kg'] > 0.0 and rates[0] > 0.0
        assert row['esc_energy_ratio'] == pytest.approx(2.7061, rel=1e-4)
    assert warn_energy_ratio(row | {'Time': 22.0}) is not refused


@pytest.mark.physics_invariant
@pytest.mark.parametrize('current', [True, False], ids=['latest solve', 'earlier solve'])
@pytest.mark.parametrize('name', ['boil_off', 'roche_lobe_loss'])
def test_the_heat_of_the_gas_changes_no_other_column(name, current):
    """Without cp, or without a surface temperature, the loss and its records stay the same.

    This holds for the column of the latest solve and of an earlier one. The planet loses
    the stored bulk rate, and each element, oxygen included, at its mass share of the
    atmosphere, because neither branch sorts the gas by weight.
    """
    stored = _dispatch(name, current=current)
    rate = STEPS[name]['row']['esc_rate_total']
    assert stored['esc_rate_total'] == pytest.approx(rate, rel=1e-3)
    mass = {e: stored.get(f'{e}_kg_atm', 0.0) for e in element_list}
    total = stored['esc_rate_total']
    for e, kg in mass.items():
        share = total * kg / sum(mass.values())
        assert stored[f'esc_rate_{e}'] == pytest.approx(share, rel=1e-12, abs=0.0), e
    assert sum(stored[f'esc_rate_{e}'] for e in mass) == pytest.approx(total, rel=1e-12)
    for change in ({'cp': None}, {'T_surf': np.nan}):
        row = _dispatch(name, current=current, **change)
        assert row['esc_energy_ratio'] != pytest.approx(stored['esc_energy_ratio'], rel=0.01)
        for key in stored.keys() - {'esc_energy_ratio', 'T_surf'}:
            assert np.array_equal(row[key], stored[key], equal_nan=True), key
    assert np.isnan(row['esc_energy_ratio'])


@pytest.mark.physics_invariant
def test_the_ratio_is_bounded_and_linear_in_the_rate():
    """The ratio is finite, not negative, linear in the rate, and ordered by the heat.

    The Hill radius goes from half the planet radius, where nothing is left to
    lift, to 1e4 radii. Gas that gives off heat never needs more than gas with
    cp = 0, and a surface colder than the outflow never needs less.
    """
    pytest.importorskip('hypothesis')
    from hypothesis import given, settings
    from hypothesis import strategies as st

    @settings(max_examples=100, deadline=None)
    @given(
        mass=st.floats(1e23, 1e26),
        radius=st.floats(1e6, 2e7),
        hill=st.floats(0.5, 1e4),
        rate=st.floats(1e-3, 1e18),
        F_bol=st.floats(1e-10, 1e8),
        F_int=st.floats(1e-10, 1e7),
        T_out=st.floats(30.0, 3000.0),
        T_surf=st.floats(300.0, 6000.0),
        cp=st.floats(0.0, 2e4),
    )
    def check(mass, radius, hill, rate, F_bol, F_int, T_out, T_surf, cp):
        inputs, result = _state(mass, radius, hill * radius, rate, F_bol, F_int, T_out)

        def ratio_at(cp):
            return energy_ratio(inputs, result, T_surf, cp=np.full(5, cp))

        ratio, no_heat = ratio_at(cp), ratio_at(0.0)
        assert np.isfinite(ratio) and ratio >= 0.0 and no_heat > 0.0
        if T_surf >= T_out:
            assert ratio <= no_heat * (1.0 + 1e-12)
        else:
            assert ratio >= no_heat * (1.0 - 1e-12)
        result.mdot = 2.0 * rate
        assert ratio_at(cp) == pytest.approx(2.0 * ratio, rel=1e-9, abs=1e-12 * no_heat)
        result.mdot = 0.0
        assert ratio_at(cp) == pytest.approx(0.0, abs=0.0)

    check()


@pytest.mark.parametrize(
    ('ratio', 'logged'),
    [(0.0, False), (1.0, False), (1.0 + 1e-9, True), (1.0001, True), (2.47, True)],
)
def test_a_ratio_above_one_is_warned(caplog, ratio, logged):
    """The warning names the ratio and the time, and comes only above 1.

    A ratio that rounds to 1 is still a need above the power at hand, so the text says so.
    """
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.escape.energy'):
        assert warn_energy_ratio({'esc_energy_ratio': ratio, 'Time': 22.0}) is logged
    text = (
        'At 22 yr the gas loss needs more power than star and interior give '
        f'(esc_energy_ratio = {ratio:.6g})'
    )
    assert (text in caplog.text) is logged and len(caplog.records) == int(logged)
