"""Slow tests: scattering and refraction of light in dense gas, with the real AGNI and SOCRATES.

`atmos_clim.agni.dense_scattering` changes the Rayleigh scattering of gas whose molecules keep a
distance from each other, and `atmos_clim.agni.refraction` includes the refractive index of the
gas in the transport of light. AGNI takes both from the density law in its module `fluid`. The
tests skip with an AGNI that has no such module.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from helpers import assert_legend_clear
from scipy import constants
from scipy.optimize import brentq

import proteus.atmos_clim.agni as agni_mod
from tests.integration.test_slow_agni_rayleigh import (
    INDEX,
    N_DARK,
    T_STAR,
    _atmosphere,
    _average,
    _band_limits,
    _coefficients,
    _finish,
    _planck,
)

pytest.importorskip('hypothesis')
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

RUN_NIGHTLY = os.environ.get('PROTEUS_CI_NIGHTLY', '0') == '1'
pytestmark = [
    pytest.mark.slow,
    pytest.mark.timeout(1800),
    pytest.mark.skipif(
        not RUN_NIGHTLY, reason='needs the Julia AGNI install (PROTEUS_CI_NIGHTLY=1)'
    ),
]

DATA = Path(__file__).parents[1] / 'validation' / 'data' / 'dense_gas'
SWITCHES = {'dense_scattering': True, 'refraction': True}


def _reference(quantity, *sources):
    """Rows (gas, T [K], p [bar], value) of the stored reference values."""
    with open(DATA / 'reference.csv') as file:
        rows = list(csv.DictReader(line for line in file if not line.startswith('#')))
    return [
        (r['gas'], float(r['T_K']), float(r['p_bar'] or 'nan'), float(r['value']))
        for r in rows
        if r['quantity'] == quantity and r['source'] in sources
    ]


@pytest.fixture(scope='module', autouse=True)
def fluid():
    """The dense gas module of AGNI."""
    with _atmosphere({'N2': 1.0}, 1.0, 1000.0):
        if not hasattr(agni_mod.jl.AGNI, 'fluid'):
            pytest.skip('the installed AGNI has no options for dense gas')
        return agni_mod.jl.AGNI.fluid


def test_proteus_and_agni_use_the_same_floor_and_message(fluid):
    """The warning of PROTEUS for cold gas starts at the temperature below which AGNI keeps the
    values of the density law. PROTEUS knows the text with which the solver of AGNI ends when it
    finds no state with values."""
    solver = agni_mod.jl.AGNI.solver.solve_energy
    text = str(solver._classify_status(solver.CODE_GAS, 1)[2])
    assert agni_mod._extract_agni_failure_reason([text]) == 'dense_gas'
    assert agni_mod.DENSE_COLD_TMP == fluid.T_FLOOR
    volumes = [fluid.volume_structure('CO', t, 1e8)[0] for t in (300.0, 700.0, 710.0)]
    assert volumes[0] == volumes[1] < volumes[2]


def _misses(fluid, rows):
    """Miss of S(0) in AGNI against each reference row [%]."""
    return np.array(
        [100 * (fluid.volume_structure(g, t, p * 1e5)[1] / s0 - 1) for g, t, p, s0 in rows]
    )


def _own_law(fluid, gas, temp, p):
    """Volume per molecule [m3] and S(0) at `temp` [K] and `p` [Pa] from the equation of the
    docs page, solved here for the density, with the numbers of AGNI for the gas."""
    d0, q, a, s = fluid.GASES[gas][:4]
    kt = constants.k * temp
    size = np.pi / 6 * (d0 * 1e-10 * (temp / 1500) ** -q) ** 3

    def pressure(u):  # u = size times density
        e = u / (1 + s * u)
        z = (1 + e + e**2 - e**3) / (1 - e) ** 3
        return kt * u / size * z - a * 1e-49 * (u / size) ** 2

    u = brentq(lambda x: pressure(x) / p - 1, 1e-12, 0.99 / (1 - s), xtol=1e-15)
    h = 1e-5 * u
    return size / u, kt * 2 * h / size / (pressure(u + h) - pressure(u - h))


def _own_factors(fluid, atmos):
    """Scattering factor and squared refractive index of N2 in each layer, from `_own_law`."""
    alpha, king = 1.7403e-30, 1.035268  # [m3], [1]; the N2 row of `fluid.GASES`
    layers = zip(np.array(atmos.tmp), np.array(atmos.p))
    volume, s0 = np.array([_own_law(fluid, 'N2', t, p) for t, p in layers]).T
    y = 4 * np.pi / 3 * alpha / volume
    return (s0 + king - 1) / king / (1 - y) ** 4, (1 + 2 * y) / (1 - y)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_dense_nitrogen_and_carbon_dioxide_follow_their_equations_of_state(
    fluid, validation_plot
):
    """S(0) of N2 within 5 % (700 to 1,000 K, to 21,900 bar) and of CO2 within 10 % (700 to
    1,100 K, to 8,000 bar) of their reference equations. S(0) falls to 0.03 and 0.06 there, so a
    dilute gas, which has S(0) = 1, misses by more than 10 times."""
    for gas, source, limit in (('N2', 'span2000', 5), ('CO2', 'span1996', 10)):
        rows = [row for row in _reference('S0', source) if row[1] >= fluid.T_FLOOR]
        assert len(rows) >= 48 and {row[0] for row in rows} == {gas}
        assert np.max(np.abs(_misses(fluid, rows))) < limit
        assert min(row[3] for row in rows) < 0.1
        # The numbers of the other gas miss the limit, so the test tells the gases apart
        other = {'N2': 'CO2', 'CO2': 'N2'}[gas]
        assert np.max(np.abs(_misses(fluid, [(other, *row[1:]) for row in rows]))) > limit
    assert_legend_clear(_structure_figure(fluid))
    validation_plot(lambda: _structure_figure(fluid), 'atmos_clim_dense_gas_structure_factor')


def _structure_figure(fluid):
    """S(0) of N2 and CO2 against pressure; dashed outside the range of the reference."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    size = axes[0].get_xticklabels()[0].get_fontsize()
    for ax, (gas, source, top) in zip(
        axes, (('N2', 'span2000', 21900), ('CO2', 'span1996', 8000))
    ):
        rows = _reference('S0', source)
        for k, temp in enumerate((700, 1000, 2000)):
            for p, inside in (
                (np.geomspace(10, top, 30), temp < 2000),
                (np.geomspace(top, 1e5, 10), False),
            ):
                s0 = [fluid.volume_structure(gas, float(temp), x * 1e5)[1] for x in p]
                ax.loglog(p, s0, '-' if inside else '--', color=f'C{k}')
            marks = np.array([(p, s0) for _, t, p, s0 in rows if t == temp and p >= 10])
            ax.plot(*marks.reshape(-1, 2)[::2].T, 'o', ms=4, mfc='none', color=f'C{k}')
            ax.plot([], [], color=f'C{k}', label=f'{temp} K')
        ax.minorticks_off()
        ax.set_title(gas.replace('2', '$_2$'), fontsize=size)
        ax.set_xlabel('Pressure [bar]', fontsize=size)
    axes[0].set_ylabel('Structure factor $S(0)$', fontsize=size)
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=size)
    fig.tight_layout()
    return fig


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_hot_nitrogen_follows_its_second_virial_coefficient(fluid):
    """B of N2 at 1,500 to 3,000 K, the first correction to the ideal gas law, is within
    4 cm3/mol of the values of Hellmann et al. (2026). An ideal gas has B = 0."""
    rows = _reference('B', 'hellmann2026')
    assert [row[1] for row in rows] == [1500, 2000, 2500, 3000]
    for gas, temp, _, target in rows:
        volume = fluid.volume_structure(gas, temp, 1e5)[0]  # [m3] at 1 bar
        b = (volume - constants.k * temp / 1e5) * constants.N_A * 1e6  # [cm3 mol-1]
        assert abs(b - target) < 4
        assert target > 30


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_hot_and_deep_gas_stays_near_other_descriptions(fluid, validation_plot):
    """A guard against a wrong extension: S(0) of N2, CO, CO2 and H2O at 2,500 K and 10,000 to
    100,000 bar, and of CO at 1,000 to 2,500 K and 1,000 to 100,000 bar, within 10 %. The last
    rows check the constants alone, in the equation of this file: without the limit of 700 K,
    which AGNI has, they would also hold for CO at 600 K."""
    rows = _reference('S0', 'belonoshko1992', 'zhang2009', 'zaug2013')
    hot = [row for row in rows if row[1] >= fluid.T_FLOOR]
    cold = [row for row in rows if row[1] < fluid.T_FLOOR]
    assert len(hot) == 42 and {row[0] for row in hot} == {'N2', 'CO', 'CO2', 'H2O'}
    assert np.max(np.abs(_misses(fluid, hot))) < 10
    for gas, temp, p, _ in hot:
        got = fluid.volume_structure(gas, temp, p * 1e5)
        np.testing.assert_allclose(got, _own_law(fluid, gas, temp, p * 1e5), rtol=1e-6)
    assert len(cold) == 9 and {row[:2] for row in cold} == {('CO', 600.0)}
    for gas, temp, p, target in cold:
        assert abs(_own_law(fluid, gas, temp, p * 1e5)[1] / target - 1) < 0.1
    figure = lambda: _miss_figure(fluid, rows + _reference('S0', 'span1996'))  # noqa: E731
    assert_legend_clear(figure())
    validation_plot(figure, 'atmos_clim_dense_gas_misses')


def _miss_figure(fluid, rows):
    """Miss of S(0) in AGNI against pressure, with open marks for gas below 700 K."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    miss = _misses(fluid, rows)
    for k, (gas, marker) in enumerate((('N2', 'D'), ('CO', 'o'), ('CO2', 's'), ('H2O', '^'))):
        for cold in (False, True):
            part = [r[0] == gas and (r[1] < fluid.T_FLOOR) == cold for r in rows]
            if any(part):
                p = np.array([r[2] for r in rows])[part]
                name = gas.replace('2', '$_2$') + (', below 700 K' if cold else '')
                face = 'none' if cold else f'C{k}'
                ax.semilogx(p, miss[part], marker, ms=5, color=f'C{k}', mfc=face, label=name)
    ax.axhspan(-10, 10, alpha=0.12, lw=0)
    ax.minorticks_off()
    return _finish(fig, ax, 'Pressure [bar]', 'Difference in $S(0)$ [%]')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_gas_colder_than_the_floor_has_a_known_miss(fluid):
    """AGNI takes the values at 700 K for colder gas. CO2 at 550 to 650 K and 50 to 300 bar then
    stays within 7 %, and at 500 K the miss is up to 14 %. CO at 600 K above 1,000 bar is up to
    26 % too high: the law is not meant for such gas."""
    rows = [r for r in _reference('S0', 'span1996', 'zaug2013') if r[1] < fluid.T_FLOOR]
    miss = _misses(fluid, rows)
    for gas, temps, states, low, high in (
        ('CO2', (550, 600, 650), 12, -7, 2),
        ('CO2', (500,), 4, -14, -4),
        ('CO', (600,), 9, 8, 26),
    ):
        part = miss[[r[0] == gas and r[1] in temps for r in rows]]
        assert part.size == states
        assert low < part.min() and part.max() < high


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_steam_near_its_critical_point_has_a_known_miss(fluid, validation_plot):
    """S(0) of steam at 900 to 1,200 K and 100 to 8,000 bar is within 7 % of the reference
    equation of water (Wagner & Pruss 2002). Below 900 K, closer to the critical point at 647 K
    and 221 bar, the miss grows. At 700 K the peak of S(0) lies at 450 bar in place of 350 bar,
    so AGNI is up to 59 % too low below 400 bar and up to 148 % too high above it."""
    rows = _reference('S0', 'wagner2002')
    temps = (700, 750, 800, 900, 1000, 1200)
    pressures = (100, 200, 300, 350, 400, 450, 500, 600, 1000, 3000, 8000)
    assert [row[:3] for row in rows] == [('H2O', t, p) for t in temps for p in pressures]
    miss = _misses(fluid, rows).reshape(6, 11)
    assert np.abs(miss[3:]).max() < 7
    assert miss[:3].min(axis=1) == pytest.approx([-59.3, -29.3, -14.5], abs=0.5)
    assert miss[:3].max(axis=1) == pytest.approx([148.4, 25.3, 10.0], abs=0.5)
    at_700 = np.array([row[3] for row in rows[:11]])
    assert pressures[np.argmax(at_700)] == 350
    assert pressures[np.argmax(at_700 * (1 + miss[0] / 100))] == 450
    figure = lambda: _steam_figure(fluid, rows)  # noqa: E731
    assert_legend_clear(figure())
    validation_plot(figure, 'atmos_clim_dense_gas_steam')


def _steam_figure(fluid, rows):
    """S(0) of steam against pressure: AGNI as lines, the reference equation as marks."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    pressures = np.sort(
        np.append(np.geomspace(50, 1e4, 42), np.linspace(360, 560, 12))
    )  # [bar]
    for k, temp in enumerate((700, 750, 800, 1000)):
        s0 = [fluid.volume_structure('H2O', float(temp), p * 1e5)[1] for p in pressures]
        ax.loglog(pressures, s0, color=f'C{k}', label=f'{temp} K, AGNI')
        marks = [(p, value) for _, t, p, value in rows if t == temp]
        ax.loglog(*zip(*marks), 'o', mfc='none', color=f'C{k}', label=f'{temp} K, reference')
    ax.minorticks_off()
    return _finish(fig, ax, 'Pressure [bar]', 'Structure factor $S(0)$')


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'mix', [{'N2': 1.0}, {'CO': 1.0}, {'H2O': 0.7, 'CO2': 0.3}], ids=['N2', 'CO', 'steam_CO2']
)
def test_at_1_bar_dense_gas_changes_nothing(mix):
    """With the ground at 1 bar each band flux with both options equals the one without them
    within 0.5 % or 1e-5 W m-2, the round-off of the downward light, as the upward light of the
    same band is up to 4,000 W m-2. The factors differ from 1, so not all bits are equal."""
    fluxes = []
    for options in ({}, SWITCHES):
        with _atmosphere(mix, 1.0, 1500.0, scatter_missing_gases=True, **options) as atmos:
            assert agni_mod.jl.AGNI.energy.radtrans_b(atmos, True)
            fluxes.append(np.concatenate([atmos.band_u_lw, atmos.band_d_lw]))
    np.testing.assert_allclose(fluxes[1], fluxes[0], rtol=5e-3, atol=1e-5)
    assert not np.array_equal(*fluxes)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_dense_nitrogen_lets_more_light_through(fluid, validation_plot):
    """Below 290 nm N2 only scatters, so the share of the light of the ground that leaves is
    1 / (1 + 0.83 tau), within 1 %. The depth tau sums the scattering of each layer times the
    factor f and over the squared refractive index n2. All gas is at 3500 K, as light from colder
    layers would add to the share. At 10,000 bar 1.7 times more light leaves."""
    share = {on: [] for on in (False, True)}
    exact = {on: [] for on in (False, True)}
    pressures = (10.0, 100.0, 1000.0, 10000.0)  # [bar]
    for p_surf in pressures:
        for on in (False, True):
            options = dict.fromkeys(SWITCHES, on)
            with _atmosphere({'N2': 1.0}, p_surf, 3500.0, **options) as atmos:
                assert agni_mod.jl.AGNI.energy.radtrans_b(atmos, True)
                up = np.array(atmos.band_u_lw)[:, :N_DARK]
                f, n2 = _own_factors(fluid, atmos) if on else (1, 1)
                mass = np.array(atmos.layer_σ) * f / n2  # [kg m-2]
                short, long = _band_limits(atmos)
            share[on].append(up[0] / up[-1])
            waves = [np.linspace(short[b], long[b], 5001) for b in range(N_DARK)]
            kappa = np.array([_average('N2', wl, _planck(wl, T_STAR)) for wl in waves])
            exact[on].append(1 / (1 + 0.83 * kappa * mass.sum()))
    for on in (False, True):
        np.testing.assert_allclose(share[on], exact[on], rtol=1e-2)
    gain = np.array(share[True]) / np.array(share[False])
    assert np.all(np.abs(gain[0] - 1) < 0.02)
    assert np.all((gain[-1] > 1.6) & (gain[-1] < 1.8))
    figure = lambda: _share_figure(pressures, share, exact)  # noqa: E731
    assert_legend_clear(figure())
    validation_plot(figure, 'atmos_clim_dense_gas_pressure')


def _share_figure(pressures, share, exact):
    """Share of the light at 264 to 290 nm that leaves N2 against the ground pressure."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, (on, name, marker) in enumerate(((False, 'Dilute', 'o'), (True, 'Dense', 's'))):
        band = N_DARK - 1
        ax.loglog(
            pressures, np.array(exact[on])[:, band], color=f'C{k}', label=f'{name}, exact'
        )
        ax.loglog(
            pressures,
            np.array(share[on])[:, band],
            marker,
            mfc='none',
            color=f'C{k}',
            label=f'{name}, AGNI',
        )
    return _finish(fig, ax, 'Ground pressure [bar]', '$F_\\mathrm{top} / F_\\mathrm{ground}$')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_second_gas_array_acts_in_each_layer(fluid):
    """SOCRATES takes the amounts for scattering from the second gas array, layer by layer. The
    test sets the factors 0.25 and 0.75 in alternate layers by hand. In gas that only scatters the
    upward light grows from the top down by 0.83 times the depth of each layer, in units of the
    light at the top. So the growth across 1 layer gives the factor of this layer, within 1 %."""
    call = agni_mod.jl.seval("""
        function (a, f)
            n, g = Int(a.spectrum.Dim.nd_species), a.atm.gas_mix_ratio
            g[1, :, n+1:2n] .= g[1, :, 1:n] .* f
            AGNI.atmosphere.SOCRATES.radiance_calc(
                a.control, a.dimen, a.spectrum, a.atm, a.cld, a.aer, a.bound, a.radout)
            up = a.radout.flux_up
            return [up[i + (b-1)*a.nlev_l] for i in 1:a.nlev_l, b in 1:a.nbands]
        end""")
    with _atmosphere({'N2': 1.0}, 1000.0, 2500.0, dense_scattering=True) as atmos:
        assert agni_mod.jl.AGNI.energy.radtrans_b(atmos, True)
        factors = np.where(np.arange(len(atmos.tmp)) % 2, 0.25, 0.75)
        up = np.array(call(atmos, agni_mod.convert(agni_mod.jl.Array, factors)))[:, :N_DARK]
        mass = np.array(atmos.layer_σ)  # [kg m-2]
        kappa = _coefficients(atmos)[INDEX['N2'], :N_DARK]
    depth = 0.83 * mass[:, None] * kappa
    seen = np.diff(up, axis=0) / up[0] / depth
    deep = depth.min(axis=1) > 0.01
    assert deep.sum() > 10
    np.testing.assert_allclose(seen[deep], np.tile(factors, (N_DARK, 1)).T[deep], rtol=1e-2)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_starlight_follows_the_two_stream_solution_in_dense_nitrogen(fluid, validation_plot):
    """AGNI solves its equations for starlight, in which the refractive index is left out. N2 only
    scatters starlight of 300 to 500 nm. With a black ground and a direct beam at the zenith angle
    z, c = cos(z), the 2-stream equations (PIFM80) let the share
    [1 - (1 - exp(-tau/c)) (1/2 - 3c/4)] / (1 + 3 tau/4) reach the ground. The bracket is 1.25 at
    0 degrees and 0.76 at 70 degrees. The depth tau has the scattering factor of dense gas, so
    more light gets through 10,000 bar than without it. With the index tau would be 14 % smaller.
    """
    share, exact = {}, {}
    for on in (False, True):
        options = dict.fromkeys(SWITCHES, on)
        with _atmosphere(
            {'N2': 1.0}, 10000.0, 2500.0, state={'F_ins': 1000.0}, **options
        ) as atmos:
            bands = np.arange(N_DARK, np.sum(_band_limits(atmos)[1] < 500e-9))
            f = _own_factors(fluid, atmos)[0] if on else 1.0
            mass = np.array(atmos.layer_σ) * f  # [kg m-2]
            tau = _coefficients(atmos)[INDEX['N2'], bands] * mass.sum()
            assert bands.size >= 3 and tau.min() > 100
            waves = 5e8 * np.sum(_band_limits(atmos), axis=0)[bands]  # band centres [nm]
            for angle in (0.0, 70.0):
                atmos.zenith_degrees = angle
                assert agni_mod.jl.AGNI.energy.radtrans_b(atmos, False)
                assert (np.max(atmos.refract_sq) > 1.2) == on
                down = np.array(atmos.band_d_sw)[:, bands]
                assert down[0].min() > 1
                c = np.cos(np.radians(angle))
                bracket = 1 - (1 - np.exp(-tau / c)) * (0.5 - 0.75 * c)
                exact[on, angle] = bracket / (1 + 0.75 * tau)
                share[on, angle] = down[-1] / down[0]
                np.testing.assert_allclose(share[on, angle], exact[on, angle], rtol=1e-2)
    for angle in (0.0, 70.0):
        assert np.all(share[True, angle] > 1.5 * share[False, angle])
    figure = lambda: _starlight_figure(waves, share, exact)  # noqa: E731
    assert_legend_clear(figure())
    validation_plot(figure, 'atmos_clim_dense_gas_starlight')


def _starlight_figure(waves, share, exact):
    """Share of the starlight that reaches the ground below 10,000 bar of N2 in each band."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, (on, angle) in enumerate(share):
        name = f'{"Dense" if on else "Dilute"}, {angle:.0f}°'
        ax.semilogy(waves, exact[on, angle], color=f'C{k}', label=f'{name}, exact')
        ax.semilogy(
            waves, share[on, angle], 'o', mfc='none', color=f'C{k}', label=f'{name}, AGNI'
        )
    return _finish(fig, ax, 'Wavelength [nm]', 'Share of starlight at the ground')


@pytest.mark.physics_invariant
def test_a_solved_atmosphere_loses_more_heat_with_the_options(monkeypatch, caplog):
    """`run_agni` solves N2 with 5,000 bar at a ground of 2500 K. Without convection it finds the
    balance in its first attempt. The net flux is the same at every level. The heat loss is 292 kW
    m-2, and 374 kW m-2 with both options, as the gas then scatters less light back. The gas
    between 100 and 5,000 bar is hotter than 700 K, so there is no warning. S2 that is too cold
    for a refractive index stops the run with the gas, the temperature and the pressure in the
    error."""
    caplog.set_level('INFO', logger=agni_mod.log.name)
    monkeypatch.setattr(agni_mod, '_DENSE_WARNED', set())
    grid = dict(p_top=1e-2, num_levels=30)
    options = dict(grid, real_gas=True, rainout=False, oceans=False, conduction=False)
    options.update(sens_heat=False, convection=False, surf_state='fixed')
    options.update(solution_rtol=1e-3, solution_atol=0.1)
    with _atmosphere({'N2': 1.0}, 5e3, 2500.0, **grid) as atmos:
        start = np.maximum(700.0, 2500.0 * (np.array(atmos.p) / 5e8) ** 0.25)
    for on, loss in ((False, 291.7e3), (True, 373.9e3)):  # [W m-2]
        switches = dict.fromkeys(SWITCHES, on)
        with _atmosphere(
            {'N2': 1.0}, 5e3, 2500.0, start, state={'F_ins': 0.0}, **options, **switches
        ) as atmos:
            net = np.array(atmos.flux_tot)
        np.testing.assert_allclose(net, net[0], rtol=1e-2)
        assert net[0] == pytest.approx(loss, rel=0.02)
    assert [m for m in caplog.messages if 'ttempt' in m] == [
        'Attempt 1',
        'Attempt 1 succeeded',
    ] * 2
    assert agni_mod._DENSE_WARNED == set()
    with pytest.raises(RuntimeError, match='S2.*T=.*p='):
        with _atmosphere(
            {'S2': 1.0}, 1e5, 1000.0, np.full(len(start), 1000.0), **options, **SWITCHES
        ):
            pass


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_heat_loss_agrees_with_the_second_program(fluid, validation_plot):
    """A second program with its own density law, light transfer and solver calculated the heat
    loss of 50,000 bar of N2 and of CO above a ground at 3000 K. The test sets the temperatures
    that the solver of AGNI found for the same atmospheres. AGNI then gives a net flux that is the
    same at every level, which is the heat loss. Each heat loss agrees with the second program
    within 15 %, and so does the heat loss with both options over that of dilute gas without CO
    scattering. Without the options AGNI misses the dense heat loss by more than 30 %."""
    with open(DATA / 'heat_loss.csv') as file:
        rows = list(csv.DictReader(line for line in file if not line.startswith('#')))
    second = {(r['gas'], r['law']): float(r['second_program_W_m2']) for r in rows}
    profiles = np.genfromtxt(
        DATA / 'heat_loss_temperatures.csv', delimiter=',', names=True, skip_header=1
    )
    options = dict(real_gas=True, surf_greyalbedo=0.1, p_top=1e-10)
    options['state'] = {'F_ins': 0.0, 'gravity': 10.0, 'R_int': 1e7}
    laws = {'dilute': {}, 'gases': {'scatter_missing_gases': True}}
    laws['dense'] = laws['gases'] | SWITCHES
    loss = {}
    for gas, law in second:
        with _atmosphere({gas: 1.0}, 5e4, 3000.0, **options, **laws[law]) as atmos:
            np.testing.assert_allclose(np.array(atmos.p), profiles['p_Pa'], rtol=1e-6)
            net = _net_flux(atmos, profiles[f'{gas}_{law}_K'])
        np.testing.assert_allclose(net, net[0], rtol=0.005)
        loss[gas, law] = net[0]
        assert loss[gas, law] == pytest.approx(second[gas, law], rel=0.15)
        assert law == 'dense' or abs(loss[gas, law] / second[gas, 'dense'] - 1) > 0.3
    for gas in ('N2', 'CO'):
        ratio, other = (x[gas, 'dense'] / x[gas, 'dilute'] for x in (loss, second))
        assert ratio == pytest.approx(other, rel=0.15)
    figure = lambda: _heat_loss_figure(loss, second)  # noqa: E731
    assert_legend_clear(figure())
    validation_plot(figure, 'atmos_clim_dense_gas_heat_loss')


def _net_flux(atmos, temperatures):
    """Net upward flux [W m-2] of light and convection at each level for the layer temperatures
    `temperatures` [K]."""
    jl, agni = agni_mod.jl, agni_mod.jl.AGNI
    atmos.tmp = agni_mod.convert(jl.Array[jl.Float64, 1], temperatures)
    agni.atmosphere.set_tmpl_from_tmp_b(atmos)
    assert agni.atmosphere.calc_layer_props_b(atmos)
    assert agni.energy.calc_fluxes_b(atmos, radiative=True, convective=True)
    return np.array(atmos.flux_tot)


def _heat_loss_figure(loss, second):
    """Heat loss of the N2 and CO atmospheres from AGNI and from the second program."""
    names = {'dilute': 'without options', 'gases': 'CO scatters', 'dense': 'both options'}
    fig, ax = plt.subplots(figsize=(8, 3.6))
    rows = range(len(loss))
    for values, marker, label in ((loss, 'o', 'AGNI'), (second, 's', 'Second program')):
        ax.semilogx([values[k] / 1e3 for k in loss], rows, marker, mfc='none', label=label)
    ax.set_yticks(rows, [f'{gas}, {names[law]}' for gas, law in loss])
    ticks = [100, 200, 500, 1000, 2000]
    ax.set_xticks(ticks, [f'{x:,}' for x in ticks])
    ax.set_xticks([], minor=True)
    ax.invert_yaxis()
    return _finish(fig, ax, 'Heat loss [kW m$^{-2}$]', '')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_heat_flow_through_thick_gas_grows_with_the_index(fluid, validation_plot):
    """In gas that is thick at all wavelengths the heat flow is proportional to n2 dB/d(tau), so
    refraction raises it by the squared refractive index n2 between the 2 layers beside a level.
    Steam with CO2 has n2 from 1.02 to 1.3 at 1,000 to 10,000 bar, and dilute gas has n2 = 1."""
    flux = {}
    for on in (False, True):
        mix = {'H2O': 0.7, 'CO2': 0.3}
        with _atmosphere(mix, 10000.0, 3000.0, refraction=on) as atmos:
            p, p_edge = np.array(atmos.p), np.array(atmos.pl)
            for column, levels in ((atmos.tmp, p), (atmos.tmpl, p_edge)):
                for i, x in enumerate(levels):
                    column[i] = max(800.0, 3000.0 * (x / p_edge[-1]) ** 0.1)
            agni_mod.jl.AGNI.atmosphere.calc_layer_props_b(atmos)
            assert agni_mod.jl.AGNI.energy.radtrans_b(atmos, True)
            flux[on] = np.array(atmos.flux_n_lw)
            temp = np.array(atmos.tmp)
    v = [[fluid.volume_structure(g, t, x)[0] for g in ('H2O', 'CO2')] for t, x in zip(temp, p)]
    alpha = 0.7 * 1.506e-30 + 0.3 * 2.65e-30  # [m3]
    y = 4 * np.pi / 3 * alpha / (np.array(v) @ [0.7, 0.3])
    n2 = (1 + 2 * y) / (1 - y)
    deep = np.flatnonzero(p_edge[:-1] > 1e8)
    assert deep.size >= 3 and n2[-1] > 1.2
    ratio = flux[True][deep] / flux[False][deep]
    assert np.all(ratio > n2[deep - 1] * 0.995) and np.all(ratio < n2[deep] * 1.005)
    figure = lambda: _index_figure(p / 1e5, n2, p_edge[deep] / 1e5, ratio)  # noqa: E731
    assert_legend_clear(figure())
    validation_plot(figure, 'atmos_clim_dense_gas_refraction')


def _index_figure(p, n2, p_deep, ratio):
    """Ratio of the heat flow with and without refraction, and the squared refractive index."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.semilogx(p[p > 100], n2[p > 100], color='C0', label='Squared refractive index')
    ax.semilogx(p_deep, ratio, 'o', mfc='none', color='C1', label='Heat flow ratio in AGNI')
    return _finish(fig, ax, 'Pressure [bar]', 'With refraction / without')


def test_a_new_atmosphere_repeats_the_dense_gas_fluxes_in_all_bits():
    """A run that resumes builds the atmosphere again. With both options on it then gets the same
    factors and the same fluxes as before, in all bits."""
    results = []
    for _ in range(2):
        with _atmosphere({'CO': 0.6, 'CO2': 0.4}, 5000.0, 2500.0, **SWITCHES) as atmos:
            assert agni_mod.jl.AGNI.energy.radtrans_b(atmos, True)
            names = ('scatter_fac', 'refract_sq', 'band_u_lw', 'band_d_lw')
            results.append([np.array(getattr(atmos, name)) for name in names])
    for first, second in zip(*results):
        assert np.array_equal(first, second)
    assert results[0][0].min() < 0.6 and results[0][1].max() > 1.1


@pytest.mark.physics_invariant
@settings(max_examples=300, deadline=None, derandomize=True)
@given(data=st.data())
def test_the_density_law_is_stable_for_each_gas(fluid, data):
    """From 200 to 6,000 K and 1 Pa to 250,000 bar the density of each gas rises with pressure,
    S(0) is above 0, and S(0) equals k_B T times the numerical derivative of the density."""
    gas = data.draw(st.sampled_from(sorted(fluid.GASES)))
    temp = data.draw(st.floats(200, 6000))
    p = 10 ** data.draw(st.floats(0, np.log10(2.5e10)))
    volume, s0 = fluid.volume_structure(gas, temp, p)
    n_low, n_high = (1 / fluid.volume_structure(gas, temp, p * x)[0] for x in (0.9999, 1.0001))
    assert 0 < n_low < 1 / volume < n_high
    kt = constants.k * max(temp, fluid.T_FLOOR)
    assert s0 > 0
    assert s0 == pytest.approx(kt * (n_high - n_low) / (2e-4 * p), rel=2e-5)
