"""The surface gravity and pressure that a dry structure gives when the melt holds volatiles.

Dissolved volatiles add mass and volume to the mantle. The tests hold the size and the sign of
the 2 effects that ``proteus.interior_struct.common.warn_dry_gravity`` quotes, and compare 2
sources for the density of dissolved water, on which the sign depends.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from proteus.interior_struct.common import DRY_GRAVITY_WARN_SHARE

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# Mean density of the dry planet and mass-mean density of its dissolved water [kg m-3]:
# a molten 1 Earth mass Zalmoxis planet and the dummy planet of input/dummy.toml.
PLANETS = {'Zalmoxis': (4070.0, 1600.0), 'dummy': (5688.0, 1816.0)}

# Partial molar volumes in pyrolite melt [cm3/mol] at P_GPA, tables of Solomatova & Caracas
# (2021), https://doi.org/10.5281/zenodo.4334000.
P_GPA = np.array([10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0])
VOLUMES = {
    ('H2O', 3000): [11.939, 9.513, 7.842, 7.104, 6.654, 6.337, 6.095],
    ('H2O', 4000): [13.777, 10.783, 8.542, 7.504, 6.865, 6.416, 6.075],
    ('CO2', 3000): [19.372, 15.961, 13.318, 12.041, 11.227, 10.641, 10.187],
    ('CO2', 4000): [20.708, 16.787, 13.842, 12.451, 11.578, 10.953, 10.472],
}
MOLAR_MASS = {'H2O': 18.015, 'CO2': 44.010}  # [g/mol]


def _wet_over_dry(x, rho_m, rho_d):
    """Gravity and surface pressure of the wet planet over those of the dry planet.

    ``x`` is the dissolved mass over the dry mass. The volumes add up, so the radius cubed
    grows by x rho_m / rho_d. The atmosphere mass is the same in both planets.
    """
    radius = np.cbrt(1.0 + x * rho_m / rho_d)
    return (1.0 + x) / radius**2, (1.0 + x) / radius**4


def _karki_volume(p_gpa, temp):
    """Partial molar volume [cm3/mol] of water in silicate melt, Karki et al. (2021).

    Fourth-order Birch-Murnaghan equation at 2000 K (Table 2) plus their thermal pressure.
    """
    v0, k0, kp, kpp = 25.0, 1.91, 5.80, -5.1  # cm3/mol, GPa, -, GPa-1

    def excess(v):
        x = v0 / v
        f = 0.5 * (x ** (2 / 3) - 1)
        c2 = 1.5 * (k0 * kpp + (kp - 4) * (kp - 3) + 35 / 9)
        cold = 3 * k0 * f * (1 + 2 * f) ** 2.5 * (1 + 1.5 * (kp - 4) * f + c2 * f**2)
        return cold + (0.3 - 0.8 * x + 0.9 * x**2) * 1e-3 * (temp - 2000.0) - p_gpa

    return brentq(excess, 5.0, 25.0)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_dissolved_water_lowers_the_gravity_by_the_first_order_law(validation_plot):
    """The exact 2-density planet follows dg/g = x (1 - 2 rho_m / 3 rho_d) and dP/P =
    x (1 - 4 rho_m / 3 rho_d), with an error that falls as x^2."""
    x = np.logspace(-5, -1, 17)
    curves = {}
    for name, (rho_m, rho_d) in PLANETS.items():
        g, p = _wet_over_dry(x, rho_m, rho_d)
        slope_g, slope_p = 1 - 2 * rho_m / (3 * rho_d), 1 - 4 * rho_m / (3 * rho_d)
        assert np.all(g < 1.0) and np.all(p < g), name
        small = x <= 1e-2
        for exact, slope in ((g, slope_g), (p, slope_p)):
            rest = np.abs(exact - 1.0 - slope * x)[small]
            order = np.polyfit(np.log(x[small]), np.log(rest), 1)[0]
            assert order == pytest.approx(2.0, abs=0.1), name
        # The factors that the warning quotes. Atmodeller adds the dissolved mass at the dry
        # radius, so its pressure error is larger by 1 share.
        assert 0.65 <= -slope_g <= 1.15, name
        assert 2.0 <= -slope_p and 1 - slope_p <= 4.2, name
        at_warning = np.array([-slope_p, 1 - slope_p]) * DRY_GRAVITY_WARN_SHARE
        assert np.all((0.009 <= at_warning) & (at_warning <= 0.017)), name
        curves[name] = (1 / g - 1, 1 / p - 1, slope_g, slope_p)
    # The thresholds: a solute at 2/3 or 4/3 of the mean density leaves g or P as it is.
    assert _wet_over_dry(1e-6, 3000.0, 2000.0)[0] == pytest.approx(1.0, abs=1e-11)
    assert _wet_over_dry(1e-6, 3000.0, 4000.0)[1] == pytest.approx(1.0, abs=1e-11)

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
        for ls, (name, (dg, dp, slope_g, slope_p)) in zip(('-', '--'), curves.items()):
            for ax, exact, slope in ((axes[0], dg, slope_g), (axes[1], dp, slope_p)):
                (line,) = ax.plot(100 * x, 100 * exact, ls=ls, label=name)
                ax.plot(100 * x[::4], -100 * slope * x[::4], 'o', ms=4, color=line.get_color())
        for ax, title in zip(axes, ('Surface gravity', 'Surface pressure')):
            ax.axvline(100 * DRY_GRAVITY_WARN_SHARE, ls=':', label='warning')
            ax.set(xscale='log', yscale='log', title=title)
            ax.set_xticks([1e-3, 1e-1, 1e1])
            ax.set_yticks([1e-3, 1e-1, 1e1])
            ax.minorticks_off()
            ax.set_xlabel('Dissolved share [%]')
        axes[0].set_ylabel('Dry excess over wet [%]')
        axes[1].legend(loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout()
        return fig

    validation_plot(figure, 'interior_struct_dry_gravity_error')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_two_sources_agree_on_the_density_of_dissolved_water(validation_plot):
    """Karki et al. (2021) and Solomatova & Caracas (2021) agree within 12 % of the latter from 10 to 120 GPa,
    and both put dissolved water below 2/3 of the mean density of the dummy planet."""
    density = {
        key: MOLAR_MASS[key[0]] / np.array(volume) * 1e3 for key, volume in VOLUMES.items()
    }
    karki = {
        t: MOLAR_MASS['H2O'] / np.array([_karki_volume(p, t) for p in P_GPA]) * 1e3
        for t in (3000, 4000)
    }
    for t in (3000, 4000):
        assert karki[t] == pytest.approx(density['H2O', t], rel=0.12)
        for rho in (karki[t], density['H2O', t], density['CO2', t]):
            assert np.all(np.diff(rho) > 0.0), 'the density must rise with pressure'
        assert max(karki[t].max(), density['H2O', t].max()) < 2 / 3 * PLANETS['dummy'][0]
        assert np.all(density['CO2', t] > 1.3 * density['H2O', t])

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
        for ax, t in zip(axes, (3000, 4000)):
            ax.plot(P_GPA, density['CO2', t], 's-', label='CO2, S&C')
            ax.plot(P_GPA, density['H2O', t], 'o-', label='H2O, S&C')
            ax.plot(P_GPA, karki[t], '^--', label='H2O, Karki')
            for ls, (name, (rho_m, _)) in zip((':', '-.'), PLANETS.items()):
                ax.axhline(2 / 3 * rho_m, ls=ls, label=f'limit, {name}')
            ax.set(title=f'{t} K', xlabel='Pressure [GPa]', xticks=[0, 40, 80, 120])
        axes[0].set_ylabel('Density [kg m$^{-3}$]')
        axes[1].legend(loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout()
        return fig

    validation_plot(figure, 'interior_struct_dissolved_density')
