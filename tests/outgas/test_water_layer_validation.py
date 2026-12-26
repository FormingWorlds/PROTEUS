"""Validation of ``proteus.outgas.water_layer`` against published curves and closed forms.

Invariants checked: the melting line read from the PALEOS water table is the line that built
the table; it satisfies Clapeyron with the entropies and the densities of the same table; a
shell of constant density has the mass of its closed form; the water for ice and the depth of
the ocean match 2 published figures. See ``docs/Validation/outgas/water_layer.md``.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from proteus.outgas import water_layer as wl

from ._water_layer_helpers import R_EARTH, excerpt, iapws_melting_pressure, water

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

DATA = Path(__file__).parents[1] / 'validation' / 'data' / 'water_layer'
IAPWS_TABLE_2 = ([251.165, 256.164], [0.208566, 0.3501])  # [K], [GPa], both ends of ice III
IAPWS_TABLE_3 = ([265.0, 320.0, 550.0], [0.479640, 1.35676, 6.30871])  # [K], [GPa]
G_EARTH = 6.6743e-11 * 5.9722e24 / R_EARTH**2  # [m s-2]


def _axes(ratio=(2, 1)):
    """2 panels with 1 temperature axis; the legend goes above the upper panel."""
    import matplotlib.pyplot as plt

    plt.rcParams['svg.fonttype'] = 'none'  # text as SVG text, not glyph paths
    return plt.subplots(2, 1, figsize=(6, 5.6), sharex=True, height_ratios=ratio)


def _finish(fig, ax, columns):
    """Put the legend above ``ax``, outside every axes box, and lay the figure out."""
    fig.legend(*ax.get_legend_handles_labels(), loc='outside upper center', ncols=columns)
    fig.set_layout_engine('constrained')
    fig.canvas.draw()
    legend = fig.legends[0].get_window_extent()
    assert all(legend.y0 >= a.get_window_extent().y1 for a in fig.axes)
    return fig


def _aqua_ice_VII(T):
    """Melting pressure [Pa] of ice VII above 355 K, Haldemann et al. (2020), Eq. 23 (p. 4)."""
    x = np.asarray(T, float) / 355.0
    return 10.0 ** (np.exp(2.6752 * x**-0.0269 - 0.46234 / x + 0.1237 * x**-3.0) - 1.0)


def _simon(T, P0, a, c):
    """Simon equation P0 + a ((T / 355 K)**c - 1) in GPa, returned in Pa."""
    return 1e9 * (P0 + a * ((np.asarray(T, float) / 355.0) ** c - 1.0))


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_iapws_function_gives_the_check_values_of_the_release():
    """IAPWS R14-08(2011), Table 3 (p. 7): 479.640 MPa at 265 K, 1356.76 MPa at 320 K and
    6308.71 MPa at 550 K, to 1e-5. The ice VI equation used at 265 K misses by more than 1 %."""
    P = iapws_melting_pressure(IAPWS_TABLE_3[0]) / 1e9
    np.testing.assert_allclose(P, IAPWS_TABLE_3[1], rtol=1e-5)
    ice_VI = 632.4 * (1.0 - 1.07476 * (1.0 - (265.0 / 273.31) ** 4.6))
    assert abs(ice_VI / 1e3 / P[0] - 1.0) > 0.01


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_vapour_pressure_and_ice_III_give_the_published_values():
    """The 2 laws that the model takes from IAPWS. The vapour pressure is Table 13.1 of Wagner &
    Pruss (2002), pp. 486 to 491, to its last digit, and 611.657 Pa at the triple point. The
    melting line has the triple points of IAPWS R14-08, Table 2: 208.566 MPa at 251.165 K and
    350.1 MPa at 256.164 K. Psat 1 K away and ice V below 256 K miss by over 1 %."""
    T = np.array([300.0, 450.0, 584.0, 600.0, 640.0])
    P = np.array([0.003537, 0.93220, 9.9800, 12.345, 20.265])  # [MPa]
    np.testing.assert_allclose(wl.vapour_pressure(T) / 1e6, P, rtol=1.5e-4)
    assert np.all(np.abs(wl.vapour_pressure(T + 1.0) / 1e6 / P - 1.0) > 0.01)
    assert wl.vapour_pressure(273.16) == pytest.approx(611.657, rel=1e-5)
    line = water().melting_pressure(IAPWS_TABLE_2[0]) / 1e9
    np.testing.assert_allclose(line, IAPWS_TABLE_2[1], rtol=1e-3)
    ice_V = 0.3501 * (1.0 - 1.18721 * (1.0 - (251.165 / 256.164) ** 8))
    assert abs(ice_V / line[0] - 1.0) > 0.1


def _line_through_single_nodes():
    """Melting line [K, Pa] with 1 point for each temperature node of the excerpt."""
    data = excerpt()
    wet = np.isin(data['phase'], ('liquid', 'supercritical'))[:-1]
    frozen = np.char.startswith(data['phase'], 'solid')[1:]
    edge = wet & frozen & (data['P'][:-1, None] > wl.P_DEEP)
    j = np.flatnonzero(edge.any(axis=0))
    i = np.argmax(edge[:, j], axis=0)
    return data['T'][j], np.sqrt(data['P'][i] * data['P'][i + 1])


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_melting_line_of_the_table_is_the_line_that_built_it(validation_plot):
    """Above 360 K the line read from the nodes is Eq. 23 of Haldemann et al. (2020) to 2.5 %
    at each temperature and 1.2 % rms. Below 350 K it is IAPWS R14-08 to 2.5 %. The line
    through single nodes misses both by over 4 %. For ice VII IAPWS is up to 11 % higher to 600 K and
    45 to 52 % higher at 700 K, outside the tolerance; 2 laboratory fits lie on both sides."""
    line = water().melting_pressure
    cold, hot = np.linspace(258.0, 350.0, 185), np.linspace(360.0, 860.0, 501)
    aqua = _aqua_ice_VII(hot) / line(hot) - 1.0
    assert np.abs(aqua).max() < 0.025
    assert np.sqrt(np.mean(aqua**2)) < 0.012
    assert np.abs(iapws_melting_pressure(cold) / line(cold) - 1.0).max() < 0.025
    steps_T, steps_P = _line_through_single_nodes()
    for T, law in ((hot, _aqua_ice_VII), (cold, iapws_melting_pressure)):
        steps = np.exp(np.interp(np.log(T), np.log(steps_T), np.log(steps_P)))
        assert np.abs(law(T) / steps - 1.0).max() > 0.04
    warm = np.linspace(360.0, 600.0, 241)
    assert 0.08 < (iapws_melting_pressure(warm) / line(warm) - 1.0).max() < 0.11
    assert 0.45 < iapws_melting_pressure(700.0) / line(700.0) - 1.0 < 0.52
    # Frank et al. (2004), Eq. 6; Lin et al. (2004), Eq. 1
    frank, lin = ((2.17, 0.764, 4.32), (2.17, 0.85, 3.47))
    assert 0.15 < _simon(700.0, *frank) / line(700.0) - 1.0 < 0.25
    assert -0.25 < _simon(700.0, *lin) / line(700.0) - 1.0 < -0.15

    def figure():
        fig, (ax, low) = _axes()
        T = np.linspace(251.2, 714.0, 464)
        ax.semilogy(T, line(T) / 1e9, lw=2.5, label='code')
        curves = {
            'AQUA Eq. 23': (hot[hot < 715], _aqua_ice_VII, ':'),
            'IAPWS R14-08': (T, iapws_melting_pressure, '--'),
            'Frank et al. (2004)': (hot[hot < 715], lambda t: _simon(t, *frank), '-.'),
            'Lin et al. (2004)': (hot[hot < 715], lambda t: _simon(t, *lin), '-'),
        }
        for label, (t, law, style) in curves.items():
            (h,) = ax.semilogy(t, law(t) / 1e9, style, label=label)
            low.plot(t, 100 * (law(t) / line(t) - 1), style, color=h.get_color())
        ax.semilogy(*IAPWS_TABLE_3, 'o', mfc='none', color='C2', label='IAPWS Table 3')
        ax.semilogy(*IAPWS_TABLE_2, 's', mfc='none', color='C2', label='IAPWS Table 2')
        low.axhspan(-2.5, 2.5, alpha=0.2, lw=0)
        ax.set_ylabel('Pressure [GPa]')
        low.set_ylabel('Difference [%]')
        low.set_xlabel('Temperature [K]')
        return _finish(fig, ax, 3)

    validation_plot(figure, 'outgas_water_layer_melting_line')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_melting_line_obeys_clapeyron_with_the_table(validation_plot):
    """Latent heat of ice VI from 280 to 350 K: T (s_liquid - s_ice) from the entropies equals
    T (1/rho_liquid - 1/rho_ice) dP/dT from the densities and the slope of the line, to 5 %.
    The slope is that of a parabola in ln T through the points of the line, since a straight
    piece between 2 points can be 25 % off. The ice is carried to the line from its 3 warmest
    pure nodes. With the density of ice Ih the volume term changes sign."""
    data, table = excerpt(), water()
    ice = np.char.startswith(data['phase'], 'solid')
    pure = ice & ~wl._grow(~ice)
    VI = (table.line_P > 0.63e9) & (table.line_P < 2.2e9)
    slope = np.polyder(fit := np.polyfit(np.log(table.line_T[VI]), np.log(table.line_P[VI]), 2))
    T = np.arange(280.0, 351.0, 5.0)

    def both(temp):
        i = np.argmin(np.abs(table.P - table.melting_pressure(temp)))
        j = np.searchsorted(table.P_liquid, table.P[i])
        n = np.flatnonzero(pure[i])[-3:]  # the 3 warmest pure nodes, carried to the line
        x = np.log(temp)
        s, rho = (
            np.interp(x, np.log(table.T[j:]), v[i, j:])
            for v in (table.s_liquid, table.rho_liquid)
        )
        s_i, rho_i = (
            np.polyval(np.polyfit(np.log(data['T'][n]), data[v][i, n], 1), x)
            for v in ('s', 'rho')
        )
        dPdT = np.exp(np.polyval(fit, x)) * np.polyval(slope, x) / temp
        return (
            temp * (s - s_i),
            temp * (1.0 / rho - 1.0 / rho_i) * dPdT,
            1.0 / rho - 1.0 / 917.0,
        )

    entropy, volume, wrong = np.array([both(t) for t in T]).T
    np.testing.assert_allclose(volume, entropy, rtol=0.05)
    assert np.all(wrong < 0.0)
    assert entropy[0] < entropy[-1]

    def figure():
        fig, (ax, low) = _axes()
        ax.plot(T, entropy / 1e3, label='from the entropies')
        ax.plot(T, volume / 1e3, 'o', mfc='none', label='from the densities and the line')
        low.plot(T, 100 * (volume / entropy - 1), 'C1o', mfc='none')
        low.axhspan(-5, 5, alpha=0.2, lw=0)
        low.set_ylim(-9, 9)
        ax.set_ylabel(r'Latent heat [kJ kg$^{-1}$]')
        low.set_ylabel('Difference [%]')
        low.set_xlabel('Melting temperature [K]')
        return _finish(fig, ax, 2)

    validation_plot(figure, 'outgas_water_layer_latent_heat')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_shell_of_constant_density_matches_its_closed_form(validation_plot):
    """At constant density the depth is dP/(rho g) and the mass 4/3 pi rho ((R+D)**3 - R**3),
    to 1e-10 for 1 to 1000 km on the Earth. The plane formula 4 pi R**2 dP/g is 1.6 % too low
    at 100 km."""
    rho, g = 1100.0, 9.81
    depth = np.geomspace(1.0e3, 1.0e6, 13)
    load = np.append(0.0, np.geomspace(1.0e5, 2.0e10, 90))
    shells = [
        wl._shell(load, np.full(load.size, 1 / rho), rho * g * d, R_EARTH, g) for d in depth
    ]
    mass = np.array([above[-1] for _, _, above in shells])
    exact = 4.0 / 3.0 * np.pi * rho * ((R_EARTH + depth) ** 3 - R_EARTH**3)
    np.testing.assert_allclose([z[-1] for _, z, _ in shells], depth, rtol=1e-10)
    np.testing.assert_allclose(mass, exact, rtol=1e-10)
    plane = 4.0 * np.pi * R_EARTH**2 * rho * depth
    assert plane[8] / exact[8] - 1.0 == pytest.approx(-0.0155, abs=5e-4)  # 100 km

    def figure():
        fig, (ax, low) = _axes()
        ax.loglog(depth / 1e3, exact, label='closed form')
        ax.loglog(depth / 1e3, mass, 'o', mfc='none', label='code')
        ax.loglog(depth / 1e3, plane, '--', label='plane formula')
        low.semilogx(depth / 1e3, 100 * np.round(mass / exact - 1, 10), 'C1o', mfc='none')
        low.semilogx(depth / 1e3, 100 * (plane / exact - 1), '--', color='C2')
        ax.set_ylabel('Water [kg]')
        low.set_ylabel('Difference [%]')
        low.set_xlabel('Depth of the water [km]')
        return _finish(fig, ax, 3)

    validation_plot(figure, 'outgas_water_layer_shell')


def _first_ice(table, P_gas, T_surf, gravity):
    """Mass [kg] and depth [m] of the ocean whose base just reaches the ice."""
    P, volume, P_ice, _ = wl._column(table, P_gas, T_surf)
    _, depth, above = wl._shell(P - P[0], volume, P_ice - P[0], R_EARTH, gravity)
    return above[-1], depth[-1]


def _dunaeva_line(table):
    """``table`` with the melting line of ice VI and VII by Dunaeva et al. (2010), 0.64 to
    12 GPa, in the form of Nakayama et al. (2019), Eq. 5 and Table 1 (p. 4)."""
    P = np.geomspace(6.4e3, 1.2e5, 600)  # [bar]
    VI = 4.2804 - 0.0013 * P + 21.8756 * np.log(P) + 1.0018 / P + 1.0785 * np.sqrt(P)
    VII = -1355.42 + 0.0018 * P + 167.0609 * np.log(P) - 0.6633 / P
    return dataclasses.replace(table, line_T=np.where(P < 22160.0, VI, VII), line_P=1e5 * P)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_water_for_ice_matches_nakayama_2019(validation_plot):
    """Nakayama et al. (2019), Fig. 1: water mass that brings the first ice below an ocean of
    constant temperature on the Earth, to 5 % from 276 to 390 K and 6 % to 398 K. With the
    melting line of the paper in place of the line of the table the whole curve agrees to 3 %.
    An adiabatic ocean needs 1.5 to 2.5 times the water to 366 K and up to 6 times above."""
    paper = pd.read_csv(DATA / 'nakayama2019_fig1.csv', comment='#')
    T, M = paper['T_K'].to_numpy(float), paper['M_ocean_vector'].to_numpy()
    np.testing.assert_allclose(paper['M_ocean_pixels'], M, rtol=0.005)
    # an entropy equal to the temperature turns the isentrope into an isotherm
    table = water()
    cold = dataclasses.replace(table, s_liquid=np.broadcast_to(table.T, table.s_liquid.shape))
    runs = {'table': cold, 'paper line': _dunaeva_line(cold), 'adiabat': table}
    code = {
        key: np.array([_first_ice(tab, 1.0e5, t, G_EARTH)[0] for t in T]) / 1.37e21
        for key, tab in runs.items()
    }
    np.testing.assert_allclose(code['table'][T <= 390], M[T <= 390], rtol=0.05)
    np.testing.assert_allclose(code['table'], M, rtol=0.06)
    np.testing.assert_allclose(code['paper line'], M, rtol=0.03)
    ratio = code['adiabat'] / M
    assert np.all((ratio[T <= 366] > 1.5) & (ratio[T <= 366] < 2.5))
    assert np.all((ratio[T > 366] > 2.5) & (ratio[T > 366] < 6.0))

    def figure():
        fig, (ax, low) = _axes()
        ax.plot(T, M, lw=2.5, label='Nakayama et al. (2019)')
        for (key, style), label in zip(
            (('table', 'o'), ('paper line', '^')), ('code', 'code, line of the paper')
        ):
            (h,) = ax.plot(T, code[key], style, mfc='none', label=label)
            low.plot(T, 100 * (code[key] / M - 1), style, mfc='none', color=h.get_color())
        low.axhspan(-5, 5, alpha=0.2, lw=0)
        low.set_ylim(-9, 9)
        ax.set_ylabel('Water for the first ice\n[Earth oceans]')
        low.set_ylabel('Difference [%]')
        low.set_xlabel('Temperature of the ocean [K]')
        return _finish(fig, ax, 3)

    validation_plot(figure, 'outgas_water_layer_nakayama')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_ocean_depth_matches_nixon_2021(validation_plot):
    """Nixon & Madhusudhan (2021), Fig. 10 right: depth of an adiabatic ocean below 100 bar
    down to the ice, for log g 3.0, 3.4 and 3.8 (cgs). With the melting line that the paper
    cites the depth agrees to 2 % from 276 to 380 K. With the line of the table it agrees to
    10 % up to 350 K and is 45 to 60 % larger at 380 K. An ocean of constant temperature is
    over 30 % too shallow above 290 K."""
    paper = pd.read_csv(DATA / 'nixon2021_fig10.csv', comment='#')
    np.testing.assert_allclose(paper['depth_km_pixels'], paper['depth_km_vector'], rtol=0.045)
    table = water()
    cold = dataclasses.replace(table, s_liquid=np.broadcast_to(table.T, table.s_liquid.shape))
    curves = {}
    for log_g, part in paper.groupby('curve'):
        T, D = part['T_K'].to_numpy(float), part['depth_km_vector'].to_numpy()
        code, cited, flat = (
            np.array([_first_ice(tab, 1.0e7, t, 10.0 ** (log_g - 2))[1] / 1e3 for t in T])
            for tab in (table, _dunaeva_line(table), cold)
        )
        np.testing.assert_allclose(cited, D, rtol=0.02)
        np.testing.assert_allclose(code[T <= 350], D[T <= 350], rtol=0.10)
        assert T[-1] == 380 and 0.45 < code[-1] / D[-1] - 1.0 < 0.60
        assert np.all(flat[T >= 290] < 0.7 * D[T >= 290])
        curves[log_g] = (T, D, code, cited)
    assert list(curves) == [3.0, 3.4, 3.8]

    def figure():
        fig, (ax, low) = _axes()
        for k, (log_g, (T, D, *_)) in enumerate(curves.items()):
            ax.semilogy(T, D, color=f'C{k}', label=f'paper, log g = {log_g}')
        for n, (mark, name) in enumerate((('o', 'code'), ('^', 'code, line of the paper'))):
            for k, (T, D, *depths) in enumerate(curves.values()):
                style = {'mfc': 'none', 'color': f'C{k}'}
                ax.semilogy(T, depths[n], mark, label=None if k else name, **style)
                low.plot(T, 100 * (depths[n] / D - 1), mark, **style)
        low.axhspan(-10, 10, alpha=0.2, lw=0)
        low.set_ylim(-15, 60)
        ax.set_yticks([20, 50, 100, 200, 400], ['20', '50', '100', '200', '400'])
        ax.minorticks_off()
        ax.set_ylabel('Ocean depth [km]')
        low.set_ylabel('Difference [%]')
        low.set_xlabel('Temperature at 100 bar [K]')
        return _finish(fig, ax, 3)

    validation_plot(figure, 'outgas_water_layer_nixon')
