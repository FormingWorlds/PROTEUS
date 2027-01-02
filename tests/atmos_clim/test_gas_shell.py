"""Tests for ``proteus.atmos_clim.gas_shell``, the gas mass of an extended atmosphere.

Invariants: the factor of a shell with one temperature equals its exact integral; it follows
the scale height, not the pressure, for a thin gas; the gas mass itself pulls it below 1; it
depends on the pressure, temperature and density of an AGNI column alone.

See also:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid, quad, solve_ivp

from proteus.atmos_clim.gas_shell import (
    EXTENDED_SLOPE,
    agni_mass_factor,
    shell_mass_factor,
)
from proteus.utils.constants import const_G, const_R
from tests.outgas.test_lid_seal import _assert_legend_clear

pytest.importorskip('hypothesis')

from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

R_EARTH = 6.371e6  # m
M_EARTH = 5.972e24  # kg
G_EARTH = const_G * M_EARTH / R_EARTH**2  # m s-2
R_HILL = 1.5e9  # m
STRONG_G = 1.0e4  # m s-2; the gas mass is then below 1e-8 of the planet mass


def exact_factor(lam: float, p_ground: float = 1e8, p_top: float = 1.0) -> float:
    """Factor of a shell of one temperature without the pull of its own gas.

    ``lam`` is the ground radius in scale heights, so ``r / R = 1 / (1 - x / lam)`` at ``x``
    e-folds of pressure above the ground, and the shell ends at the sonic radius ``lam R / 2``
    at the latest. The pressure left there counts as a flat layer. The weight ``(r/R)^4`` is
    written out here, apart from the source.
    """
    return exact_factor_to(lam, min(np.log(p_ground / p_top), lam - 2.0))


def exact_factor_to(lam: float, efolds: float) -> float:
    """Factor of a shell of one temperature that ends ``efolds`` above the ground."""
    shell = quad(lambda x: (1.0 - x / lam) ** -4 * np.exp(-x), 0.0, efolds, epsrel=1e-12)[0]
    return shell + np.exp(-efolds)


def one_temperature(lam: float, p_ground: float = 1e8, p_top: float = 1.0, n: int = 51):
    """Factor and flag of the source for a shell of one temperature under ``STRONG_G``."""
    p = np.geomspace(p_ground, p_top, n)
    p_over_rho = np.full(n, STRONG_G * R_EARTH / lam)
    return shell(p, p_over_rho)


def shell(p, p_over_rho, r_int=R_EARTH, gravity=STRONG_G, r_max=1e12):
    """Factor of the source, and whether it grows with the radius of the top above the limit."""
    factor, growth = shell_mass_factor(p, p_over_rho, r_int, gravity, r_max)
    return factor, growth > EXTENDED_SLOPE


def adiabat(p_ground: float, t_ground: float, t_top: float, mmw: float, kappa: float):
    """Pressure [Pa] and p/rho [J kg-1] of an ideal gas on an adiabat above ``t_top`` [K]."""
    p = np.geomspace(p_ground, 1.0, 400)
    return p, const_R * np.maximum(t_ground * (p / p_ground) ** kappa, t_top) / mmw


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_shell_of_one_temperature_matches_the_exact_integral(validation_plot):
    """A shell of one temperature holds the mass of the exact hydrostatic integral, from hot
    hydrogen (6 scale heights per radius) to steam on an Earth (220). Below 15 to 16 scale
    heights the mass follows the end of the shell, and the flag says so."""
    scale_heights = np.array([6, 7, 8, 10, 12, 14, 17, 22, 30, 50, 90, 150, 220, 300], float)
    results = [one_temperature(lam) for lam in scale_heights]
    factors = np.array([c for c, _ in results])
    flagged = np.array([extended for _, extended in results])
    exact = np.array([exact_factor(lam) for lam in scale_heights])
    assert factors == pytest.approx(exact, rel=5e-5)
    assert np.array_equal(flagged, scale_heights < 15.0)
    # The area alone, 1 + 2/lam, and the first order, 1 + 4/lam, miss by more than that
    assert np.all(np.abs(factors / (1.0 + 2.0 / scale_heights) - 1.0) > 5e-3)
    first_order = 1.0 + 4.0 / scale_heights
    assert np.all(factors - first_order > 10.0 / scale_heights**2)

    def figure():
        import matplotlib.pyplot as plt

        plt.rcParams['svg.fonttype'] = 'none'  # text as SVG text, not glyph paths
        fig, ax = plt.subplots(figsize=(6, 4))
        x = np.geomspace(6.0, 300.0, 80)
        ax.plot(x, [exact_factor(v) for v in x], label='exact integral')
        ax.plot(x, 1.0 + 4.0 / x, '--', label=r'first order, $1 + 4/\lambda$')
        ax.plot(x, np.ones_like(x), ':', label='flat layer')
        ax.plot(scale_heights[~flagged], factors[~flagged], 'o', label='code')
        ax.plot(
            scale_heights[flagged], factors[flagged], 's', mfc='none', label='code, with flag'
        )
        ax.set_xscale('log')
        ax.set_xticks([10, 30, 100, 300], ['10', '30', '100', '300'])
        ax.set_xlabel(r'Radius of the ground in scale heights $\lambda$')
        ax.set_ylabel('Mass factor $c$')
        ax.legend(loc='upper right')
        fig.tight_layout()
        _assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'atmos_clim_gas_shell_one_temperature')


@pytest.mark.physics_invariant
def test_thin_gas_follows_the_scale_height_and_not_the_pressure():
    """Carbon dioxide at 1 bar and at 0.01 bar has the same factor 1 + 4h + 20h^2, not 1."""
    factors = []
    for p_ground in (1e5, 1e3):
        p, p_over_rho = adiabat(p_ground, 1500.0, 1500.0, 0.04401, 0.2)
        factors.append(shell(p, p_over_rho, R_EARTH, G_EARTH, R_HILL)[0])
    h = const_R * 1500.0 / (0.04401 * G_EARTH * R_EARTH)
    assert factors == pytest.approx([1.0 + 4.0 * h + 20.0 * h**2] * 2, rel=1e-4)
    assert factors[0] - 1.0 > 0.018  # the flat layer is outside the tolerance


@pytest.mark.physics_invariant
def test_shell_that_is_bound_only_between_two_levels_keeps_its_gas():
    """The gas cools within 0.01 e-folds, becomes bound and reaches the Hill radius before the
    next level. The factor is the integral up to that radius, and levels in between that add no
    new information do not change it. Without the bound part there would be no shell at all."""
    efolds, end = np.array([0.0, 1.0, 1.01, 18.0]), 1.009
    scale_height = np.array([0.51, 0.51, 0.14, 0.14])  # over the ground radius

    def height(x):
        """Fall of R/r over the first ``x`` e-folds."""
        parts = np.unique(np.r_[efolds[efolds < x], x])
        return np.trapezoid(np.interp(parts, efolds, scale_height), parts)

    r_max = R_EARTH / (1.0 - height(end))
    exact = quad(
        lambda x: (1.0 - height(x)) ** -4 * np.exp(-x), 0.0, end, points=[1.0], epsrel=1e-10
    )[0] + np.exp(-end)
    assert exact > 1.08
    results = []
    for x in (efolds, np.union1d(efolds, np.linspace(1.0, 1.01, 11))):
        p_over_rho = STRONG_G * R_EARTH * np.interp(x, efolds, scale_height)
        results.append(
            shell_mass_factor(1e8 * np.exp(-x), p_over_rho, R_EARTH, STRONG_G, r_max)
        )
    assert [c for c, _ in results] == pytest.approx([exact] * 2, rel=3e-3)
    # The coarse column has 1 step over the layer, in which p/rho falls by a factor of 3.6
    assert results[0][1] == pytest.approx(results[1][1], rel=0.15)


@pytest.mark.physics_invariant
def test_heavy_gas_layer_pulls_itself_below_the_flat_mass():
    """50,000 bar of CO2 on an Earth adds to the gravity, so the factor falls below 1."""
    p, p_over_rho = adiabat(5e9, 1500.0, 1500.0, 0.04401, 0.2)
    factor, extended = shell(p, p_over_rho, R_EARTH, G_EARTH, R_HILL)
    assert factor == pytest.approx(0.9965, abs=1e-3)
    assert not extended
    assert 1.0185 - factor > 0.02  # without the pull of the gas


@pytest.mark.physics_invariant
def test_steam_adiabat_uses_the_temperature_of_each_level():
    """1000 bar of steam from 3000 K at the ground to 1000 K aloft: the cooler gas above
    holds less than a column that keeps the ground temperature."""
    p, p_over_rho = adiabat(1e8, 3000.0, 1000.0, 0.018015, 0.1627)
    factor, _ = shell(p, p_over_rho, R_EARTH, G_EARTH, R_HILL)
    assert factor == pytest.approx(1.0826, rel=1e-3)
    hot, _ = shell(p, np.full(p.size, p_over_rho[0]), R_EARTH, G_EARTH, R_HILL)
    assert hot - factor > 0.01


@pytest.mark.physics_invariant
@pytest.mark.parametrize('lam, extended', [(26.0, False), (17.0, False), (13.0, True)])
def test_factor_does_not_depend_on_the_top_pressure_of_the_column(lam, extended):
    """The gas goes on above the top of the column, so 1e-5, 1e-8 and 1e-10 bar give the same
    factor; the flag marks the light gas whose mass depends on where the shell ends."""
    results = [one_temperature(lam, p_top=p_top) for p_top in (1.0, 1e-3, 1e-5)]
    factors = [r[0] for r in results]
    assert factors == pytest.approx([exact_factor(lam, p_top=1e-30)] * 3, rel=1e-4)
    assert [r[1] for r in results] == [extended] * 3


@pytest.mark.physics_invariant
def test_flag_marks_a_mass_that_follows_the_end_of_the_shell():
    """A shell cut at 1.6 radii by the Hill sphere holds less than the whole one; the flag
    is on only when the gas there still adds more than 1 % per e-fold of the radius."""
    p, p_over_rho = np.geomspace(1e8, 1.0, 51), np.full(51, STRONG_G * R_EARTH / 12.0)
    cut, flag_cut = shell(p, p_over_rho, R_EARTH, STRONG_G, 1.6 * R_EARTH)
    whole, flag_whole = shell(p, p_over_rho)
    # At 1.6 radii the pressure is down by x = 12 (1 - 1/1.6) = 4.5 e-folds
    expected = exact_factor_to(12.0, 4.5)
    assert cut == pytest.approx(expected, rel=1e-4)
    assert whole - cut > 0.05
    assert flag_cut and flag_whole
    cold, flag_cold = shell(p, p_over_rho / 10.0, R_EARTH, STRONG_G, 1.6 * R_EARTH)
    assert cold == pytest.approx(exact_factor(120.0), rel=1e-4) and not flag_cold


@pytest.mark.physics_invariant
@pytest.mark.parametrize('efolds', [0.004, 0.0199, 1.263, 9.0095])
def test_shell_ends_at_the_hill_radius_and_not_at_a_level(efolds):
    """The Hill radius lies between two steps of the integral, also inside the first one. The
    factor and its growth there are the exact ones; the last whole step has up to 1 % more
    growth, enough to move the flag."""
    ratio = 1.0 / (1.0 - efolds / 24.0)  # radius over the ground radius, 24 scale heights
    p, p_over_rho = np.geomspace(1e8, 1.0, 51), np.full(51, STRONG_G * R_EARTH / 24.0)
    factor, growth = shell_mass_factor(p, p_over_rho, R_EARTH, STRONG_G, ratio * R_EARTH)
    exact = exact_factor_to(24.0, efolds)
    assert factor == pytest.approx(exact, rel=2e-5)
    # Of the gas m below the end: d ln(m) / d ln(r) = lam (r/R)^3 exp(-x) / m
    gas = exact - np.exp(-efolds)
    assert growth == pytest.approx(24.0 * ratio**3 * np.exp(-efolds) / gas, rel=4e-3)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('bound_at, hill_at', [(1.0095, 1.0005), (1.0005, 1.0095)])
def test_shell_ends_at_the_lower_of_two_limits_inside_one_step(bound_at, hill_at):
    """The last bound level and the Hill radius lie inside the same step of the integral. The
    shell ends at the lower one; the other end has 1 % less growth."""
    lam, end = 2.0 + bound_at, min(bound_at, hill_at)  # bound up to lam - 2 e-folds
    r_max = R_EARTH / (1.0 - hill_at / lam)
    p, p_over_rho = np.geomspace(1e8, 1.0, 51), np.full(51, STRONG_G * R_EARTH / lam)
    _, growth = shell_mass_factor(p, p_over_rho, R_EARTH, STRONG_G, r_max)
    exact = quad(lambda x: (1.0 - x / lam) ** -4 * np.exp(-x), 0.0, end, epsrel=1e-12)[0]
    # d ln(c) / d ln(r) = lam (r/R)^3 exp(-x) / c
    expected = lam * (1.0 - end / lam) ** -3 * np.exp(-end) / exact
    assert growth == pytest.approx(expected, rel=3e-3)
    assert 0.0 < growth < lam


@pytest.mark.physics_invariant
@pytest.mark.parametrize('hill_at, bound', [(1.001, False), (1.009, True)])
def test_gas_that_is_bound_only_above_the_hill_radius_is_no_shell(hill_at, bound):
    """Loose gas under cold gas, 1.7 and 10 scale heights per radius. The gas becomes bound in
    the step of the integral that holds the Hill radius; only gas below that radius counts."""
    x, h = np.array([0.0, 1.0, 1.01, 18.0]), np.array([0.6, 0.6, 0.1, 0.1])
    lost = cumulative_trapezoid(h, x, initial=0.0)  # of the inverse radius
    r_max = R_EARTH / (1.0 - np.interp(hill_at, x, lost))
    factor, growth = shell_mass_factor(
        1e8 * np.exp(-x), STRONG_G * R_EARTH * h, R_EARTH, STRONG_G, r_max
    )
    exact = quad(lambda v: (1.0 - np.interp(v, x, lost)) ** -4 * np.exp(-v), 0.0, hill_at)[0]
    exact += np.exp(-hill_at)
    assert exact > 1.5
    assert factor == pytest.approx(exact if bound else 1.0, rel=2e-3)
    assert np.isfinite(growth) == bound


@pytest.mark.physics_invariant
def test_unbound_gas_gives_the_flat_mass_and_the_flag():
    """Gas with fewer than 2 scale heights per radius at every level lies outside its sonic
    radius, and a Hill radius inside the planet leaves no room for a shell: factor 1, flagged.
    At 2 the shell has no thickness."""
    assert [one_temperature(lam) for lam in (1.5, 1.999, 2.0)] == [(1.0, True)] * 3
    p, p_over_rho = np.geomspace(1e8, 1.0, 51), np.full(51, STRONG_G * R_EARTH / 90.0)
    for r_max in (0.0, 0.5 * R_EARTH, R_EARTH, float('nan')):
        assert shell(p, p_over_rho, R_EARTH, STRONG_G, r_max) == (1.0, True)
    bound, flag = shell(p, p_over_rho)
    assert bound > 1.04 and not flag


@pytest.mark.physics_invariant
@pytest.mark.parametrize('lam', [2.0001, 2.05, 2.2, 2.5, 3.0])
def test_barely_bound_gas_goes_over_to_the_flat_mass(lam):
    """Just above 2 scale heights per radius the shell below the sonic radius is thin. The gas
    farther out still presses on the ground, so the factor goes to 1 with the thickness, and
    not to the 0 of the shell alone, which would put the gas under any pressure."""
    factor, extended = one_temperature(lam)
    assert extended
    assert factor == pytest.approx(exact_factor(lam), rel=1e-5)
    shell_alone = factor - np.exp(2.0 - lam)
    assert 1.0 <= factor and shell_alone < 1.1 * (lam - 2.0) * (lam / 2.0) ** 4
    assert factor < 1.01 or lam > 2.1


def ode_factor(p, p_over_rho, r_int, gravity, reach=1e3):
    """Factor of the shell up to the sonic radius, 2 scale heights per radius, or to ``reach``
    ground radii, by an adaptive solver of the 2 balance equations, level by level, apart from
    the source."""
    mass = gravity * r_int**2 / const_G
    efolds, state = np.log(p[0] / p), [1.0, 0.0]
    x = np.r_[efolds, efolds[-1] + np.arange(1.0, 21.0)]

    def slope(v, y):
        enclosed = mass + y[1]
        ratio = np.interp(v, efolds, p_over_rho)
        return [
            -ratio * r_int / (const_G * enclosed),
            4.0 * np.pi * r_int**4 * p[0] * np.exp(-v) / (const_G * enclosed * y[0] ** 4),
        ]

    def bound(v, y):  # radius over the scale height, less 2; below 0 also beyond the reach
        ratio = np.interp(v, efolds, p_over_rho)
        sonic = const_G * (mass + y[1]) * y[0] / (r_int * ratio) - 2.0
        return min(sonic, reach * y[0] - 1.0)

    total, end = 0.0, 0.0
    for lower, upper in zip(x[:-1], x[1:]):
        path = solve_ivp(slope, (lower, upper), state, events=bound, rtol=1e-9, atol=1e-6)
        assert path.success and path.t[-1] == upper
        if path.t_events[0].size:
            total, end = path.y_events[0][-1][1], path.t_events[0][-1]
        state = path.y[:, -1]
        if bound(upper, state) >= 0.0:
            total, end = state[1], upper
        if state[0] < 0.5 / reach:
            break
    flat = 4.0 * np.pi * r_int**2 * p[0] / gravity
    return total / flat + np.exp(-end) * mass / (mass + total)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('centre', [0.3, 0.833, 1.21, 2.0])
@pytest.mark.parametrize('width', [0.004, 0.08, 0.5])
def test_factor_holds_a_thin_warm_layer_at_any_level(centre, width):
    """A layer of 0.004 to 0.5 e-folds with twice the scale height lifts all gas above it. The
    integral visits each level of the column, also the thin ones that AGNI has near the
    ground, wherever they lie."""
    knots = centre + width / 2.0 * np.array([-1.0, 0.0, 1.0])
    x = np.unique(np.r_[np.linspace(0.0, 30.0, 61), knots])
    p_over_rho = STRONG_G * R_EARTH / 17.0 * np.interp(x, knots, [1.0, 2.0, 1.0])
    p = 1e8 * np.exp(-x)
    factor, _ = shell(p, p_over_rho)
    assert factor == pytest.approx(ode_factor(p, p_over_rho, R_EARTH, STRONG_G), rel=1e-4)
    # The layer adds more than the tolerance to a column of one temperature
    assert factor / one_temperature(17.0)[0] - 1.0 > 0.02 * width


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'lam, p_ground, gravity',
    [(12.0, 1e10, G_EARTH), (2.8, 5e9, G_EARTH), (12.0, 5e10, 2.5 * G_EARTH)],
    ids=['light', 'loose', 'strong-gravity'],
)
def test_pull_of_the_gas_lowers_each_level_and_moves_the_end(lam, p_ground, gravity):
    """100,000 bar of gas is 9 % of the mass of an Earth. Its pull holds each level lower and
    binds levels further out, both by more than the tolerance. The share of the gas in the mass
    follows p / g^2, so 500,000 bar under 2.5 times the gravity is 7 %."""
    p = np.geomspace(p_ground, 1.0, 101)
    p_over_rho = np.full(101, gravity * R_EARTH / lam)
    factor, _ = shell(p, p_over_rho, gravity=gravity, r_max=8.0 * R_EARTH)
    exact = ode_factor(p, p_over_rho, R_EARTH, gravity, reach=8.0)
    assert factor == pytest.approx(exact, rel=2e-4)
    light = shell(p, p_over_rho * STRONG_G / gravity, r_max=8.0 * R_EARTH)[0]
    assert abs(factor / light - 1.0) > 0.05  # without the pull


@pytest.mark.physics_invariant
@pytest.mark.parametrize('warm', [0.55, 0.6])
def test_shell_ends_inside_a_thin_warm_layer(warm):
    """The scale height rises from 0.45 to 0.55 or 0.6 ground radii over the first 0.01 e-folds,
    so the shell ends inside this layer, where the radius is 2 scale heights."""
    x = np.r_[0.0, 0.01, np.linspace(0.3, 18.0, 60)]
    p, p_over_rho = 1e8 * np.exp(-x), G_EARTH * R_EARTH * np.r_[0.45, np.full(61, warm)]
    factor, extended = shell(p, p_over_rho, gravity=G_EARTH, r_max=8.0 * R_EARTH)
    exact = ode_factor(p, p_over_rho, R_EARTH, G_EARTH, reach=8.0)
    assert factor == pytest.approx(exact, rel=1e-3)
    assert extended


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'lam, p_ground', [(3.33, 1e8), (3.33, 2.6e9), (6.67, 1e9), (8.0, 5e9), (3.0, 1e11)]
)
def test_shell_ends_at_its_sonic_radius_for_any_hill_radius(lam, p_ground):
    """Beyond its sonic radius a static atmosphere of light gas would weigh more than the planet
    and bind itself again. That gas is no part of the shell: the factor is the same for a Hill
    radius of 20, 60 and 235 ground radii. The last case holds 3 planet masses of gas."""
    p, p_over_rho = np.geomspace(p_ground, 1.0, 100), np.full(100, G_EARTH * R_EARTH / lam)
    factors = [
        shell(p, p_over_rho, gravity=G_EARTH, r_max=x * R_EARTH)[0] for x in (20, 60, 235)
    ]
    assert factors[1:] == pytest.approx(factors[:1] * 2, rel=1e-9)
    exact = ode_factor(p, p_over_rho, R_EARTH, G_EARTH, reach=20.0)
    assert factors[0] == pytest.approx(exact, rel=1e-3)
    assert 1.5 < factors[0] < 4.0


@pytest.mark.physics_invariant
def test_narrow_bound_level_ends_the_shell():
    """Loose gas around one cold level, 4.4 scale heights per radius there. The shell ends at
    that level and holds the gas below it."""
    x = np.array([0.0, 0.8, 0.91, 1.02, 18.0])
    ratio = np.array([0.55, 0.55, 0.12, 0.55, 0.55])
    p, p_over_rho = 1e8 * np.exp(-x), STRONG_G * R_EARTH * ratio
    factor, extended = shell(p, p_over_rho)
    assert extended
    assert factor == pytest.approx(ode_factor(p, p_over_rho, R_EARTH, STRONG_G), rel=2e-3)
    assert factor > 1.5


@pytest.mark.physics_invariant
def test_dense_gas_near_the_ground_does_not_end_the_shell():
    """Compressed gas near the ground can have p/rho above g r / 2 although the lighter gas
    above it is bound. The sonic radius is the first one above the lowest level that the planet
    holds, so the shell does not end in the dense gas."""
    p = np.geomspace(1e10, 1.0, 200)
    p_over_rho = np.where(p > 6e9, STRONG_G * R_EARTH / 1.7, STRONG_G * R_EARTH / 100.0)
    factor, extended = shell(p, p_over_rho)
    assert factor > 2.0
    assert not extended


@pytest.mark.physics_invariant
@settings(max_examples=40, deadline=None)
@given(
    lam=st.floats(16.0, 500.0),
    p_ground=st.floats(1e3, 1e10),
    gravity=st.floats(1.0, 60.0),
    radius=st.floats(2e6, 2e7),
)
def test_factor_is_finite_and_grows_with_temperature(lam, p_ground, gravity, radius):
    """Over the range of rocky planets the factor is finite and positive, a hotter gas holds
    more mass at the same pressure, and no column gets the value 0 that means no record."""
    p = np.geomspace(p_ground, 1e-5, 60)
    cool, hot = (
        shell(p, np.full(60, gravity * radius / x), radius, gravity, 100 * radius)
        for x in (lam, 0.9 * lam)
    )
    assert np.isfinite(cool[0]) and cool[0] > 0.0
    assert hot[0] > cool[0] or hot[1]
    assert cool[0] < exact_factor(lam) + 1e-4  # the pull of the gas only lowers it


def agni_column(p_ground=1e8, lam=60.0, density_factor=1.0, n=50, **changes):
    """AGNI struct stub: a column of one temperature, ground last, and its helpfile row."""
    edge = np.geomspace(1.0, p_ground, n + 1)
    centre = np.sqrt(edge[1:] * edge[:-1])
    p_over_rho = G_EARTH * R_EARTH / lam
    atmos = SimpleNamespace(
        transparent=False,
        p=centre,
        pl=edge,
        tmp=np.full(n, 1500.0),
        tmpl=np.full(n + 1, 1500.0),
        layer_ρ=density_factor * centre / p_over_rho,
        p_boa=p_ground,
    )
    for key, value in changes.items():
        setattr(atmos, key, value)
    row = {'P_surf': p_ground * 1e-5, 'R_int': R_EARTH, 'gravity': G_EARTH}
    return atmos, row | {'hill_radius': R_HILL}


@pytest.mark.physics_invariant
def test_agni_column_gives_the_mass_of_its_own_density():
    """The factor of an AGNI column follows its stored density: a real gas at 1/2 of the ideal
    density is taller and holds more mass, whatever its molar mass says."""
    p = np.geomspace(1e8, 1.0, 400)
    for density_factor in (1.0, 0.5):
        atmos, row = agni_column(density_factor=density_factor)
        factor, extended = agni_mass_factor(atmos, row)
        p_over_rho = np.full(p.size, G_EARTH * R_EARTH / 60.0 / density_factor)
        expected, _ = shell(p, p_over_rho, R_EARTH, G_EARTH, R_HILL)
        assert factor == pytest.approx(expected, rel=1e-6)
        assert extended == 0.0
    assert expected > 1.15  # against 1.07 at the ideal density


@pytest.mark.physics_invariant
def test_agni_column_uses_the_state_of_each_level():
    """A column whose temperature and molar mass both fall with height, ground last. The
    factor equals the integral of the same profile, and not that of a column upside down, of
    one temperature or of one molar mass."""
    edge = np.geomspace(1.0, 1e8, 401)
    centre = np.sqrt(edge[1:] * edge[:-1])

    def temp(p):
        return 600.0 + 2400.0 * (p / 1e8) ** 0.25

    def mmw(p):
        return 0.004 + 0.006 * (p / 1e8) ** 0.1

    atmos, row = agni_column(
        p=centre,
        pl=edge,
        tmp=temp(centre),
        tmpl=temp(edge),
        n=400,
        layer_ρ=centre * mmw(centre) / (const_R * temp(centre)),
    )
    factor, _ = agni_mass_factor(atmos, row)
    p = np.geomspace(1e8, 1.0, 2000)

    def on_earth(p_over_rho):
        return shell(p, p_over_rho, R_EARTH, G_EARTH, R_HILL)[0]

    assert factor == pytest.approx(on_earth(const_R * temp(p) / mmw(p)), rel=2e-4)
    for wrong in (
        temp(p[::-1]) / mmw(p[::-1]),
        temp(1e8) / mmw(p),
        temp(p) / mmw(1e8),
    ):
        assert abs(on_earth(const_R * wrong) / factor - 1.0) > 5e-3


@pytest.mark.parametrize(
    'bad', [np.nan, np.inf, 0.0, -1.0], ids=['nan', 'inf', 'zero', 'minus']
)
@pytest.mark.parametrize(
    'field, level',
    [(f, n) for f in ('p', 'pl', 'tmp', 'tmpl', 'layer_ρ') for n in (0, 20, -1)]
    + [('p_boa', None)],  # the pressure of the gas on the ground
)
def test_column_with_a_state_that_is_no_state_keeps_the_row(field, bad, level, caplog):
    """A pressure, temperature or density that is not positive and finite gives no mass. The
    row keeps the factor of the last column, and the log names the cause."""
    atmos, row = agni_column()
    if level is None:
        setattr(atmos, field, bad)
    else:
        getattr(atmos, field)[level] = bad
    with caplog.at_level('WARNING', logger='fwl.proteus.atmos_clim.gas_shell'):
        assert agni_mass_factor(atmos, row) is None
    assert 'mass factor kept' in caplog.text


@pytest.mark.parametrize('case', ['swapped', 'low', 'upside-down', 'above-the-total'])
def test_column_with_pressures_out_of_order_keeps_the_row(case, caplog):
    """The pressure of a column falls with height, each cell lies between its 2 edges, and the
    gas on the ground has at most the total pressure. Another column gives no mass."""
    atmos, row = agni_column(lam=20.0)
    assert agni_mass_factor(atmos, row)[0] > 1.2
    if case == 'swapped':
        atmos.p[[-1, -2]] = atmos.p[[-2, -1]]
    elif case == 'low':
        atmos.p[-2] = 1.0
    elif case == 'upside-down':
        atmos.p, atmos.pl = atmos.p[::-1], atmos.pl[::-1]
    else:
        atmos.p_boa = 1.001e5 * row['P_surf']
    with caplog.at_level('WARNING', logger='fwl.proteus.atmos_clim.gas_shell'):
        assert agni_mass_factor(atmos, row) is None
    assert 'mass factor kept' in caplog.text


@pytest.mark.physics_invariant
def test_agni_gravity_and_layer_masses_do_not_enter():
    """AGNI stores a lower limit of the gravity and masses with the rotation in them where a
    layer is not bound; the factor stays the one of the pressure, temperature and density."""
    clean = agni_mass_factor(*agni_column())
    limited = agni_mass_factor(
        *agni_column(g=np.full(50, 1e-4), ml=np.full(51, 1e40), layer_σ=np.full(50, 1e30))
    )
    assert limited == clean
    assert 1.05 < clean[0] < 1.1


@pytest.mark.physics_invariant
def test_water_on_the_ground_keeps_the_flat_mass():
    """With 270 bar of steam condensed to 1 bar of gas, the water lies flat and only the gas
    gets its factor, so the factor of the whole is near 1 and not 1/270 of the gas."""
    atmos, row = agni_column(p_ground=1e5)
    gas = agni_mass_factor(atmos, row)[0]
    row['P_surf'] = 270.0
    whole = agni_mass_factor(atmos, row)[0]
    assert whole == pytest.approx(1.0 + (gas - 1.0) / 270.0, rel=1e-12)
    assert 1.0 < whole < 1.001 < gas
    # The flag follows the whole: 5 bar of gas that needs it adds little to 270 bar in all
    atmos, row = agni_column(p_ground=5e5, lam=11.0)
    flags = {}
    for total in (5.0, 100.0, 270.0):
        row['P_surf'] = total
        flags[total] = agni_mass_factor(atmos, row)[1]
    assert flags == {5.0: 1.0, 100.0: 1.0, 270.0: 0.0}
    factor, _ = agni_mass_factor(atmos, row)
    assert factor - 1.0 == pytest.approx((exact_factor(11.0) - 1.0) / 54.0, rel=1e-2)


@pytest.mark.physics_invariant
def test_flag_changes_no_factor_and_forgets_the_last_column():
    """The factor of a flagged column is that of its shell, and the flag follows the column
    alone, whatever flag the last one had."""
    for lam, flag in ((14.0, 1.0), (15.3, 0.0), (17.0, 0.0)):
        atmos, row = agni_column(lam=lam)
        off, on = (agni_mass_factor(atmos, row | {'atm_extended': f}) for f in (0.0, 1.0))
        assert off == on
        assert off[1] == flag
        assert off[0] == pytest.approx(exact_factor(lam), rel=2e-3)


def test_column_without_a_solution_keeps_the_row_and_a_lost_atmosphere_resets_it():
    """A transparent or rejected column with gas leaves the last factor in the row, so the gas
    does not cross the limit of the transparent solver in every step. Without gas the factor
    is 1, also when the column was rejected."""
    for transparent, solved in ((True, True), (True, False), (False, False)):
        atmos, row = agni_column(transparent=transparent)
        assert agni_mass_factor(atmos, row, solved=solved) is None
        row['P_surf'] = 0.0
        assert agni_mass_factor(atmos, row, solved=solved) == (1.0, 0.0)


def test_warning_names_a_column_that_becomes_extended(caplog):
    """A light, hot column whose mass depends on where it ends is flagged. The log says so
    when the flag goes on, and not again in the rows after."""
    atmos, row = agni_column(lam=11.0)
    with caplog.at_level('WARNING', logger='fwl.proteus.atmos_clim.gas_shell'):
        for _ in range(3):
            row['atm_mass_factor'], row['atm_extended'] = agni_mass_factor(atmos, row)
    assert row['atm_extended'] == pytest.approx(1.0, abs=0.0)
    assert row['atm_mass_factor'] == pytest.approx(exact_factor(11.0), rel=2e-3)
    assert len(caplog.records) == 1 and 'where it ends' in caplog.text


def test_warning_of_a_column_without_a_shell_names_the_cause(caplog):
    """Hydrogen so hot that its sonic radius lies in the ground gives the flat layer. The growth
    of its mass is infinite there, and the log names the cause and no such number."""
    atmos, row = agni_column(lam=1.5)
    with caplog.at_level('WARNING', logger='fwl.proteus.atmos_clim.gas_shell'):
        assert agni_mass_factor(atmos, row) == (1.0, 1.0)
    assert 'no level lies below the sonic and the Hill radius' in caplog.text
    assert 'inf' not in caplog.text
