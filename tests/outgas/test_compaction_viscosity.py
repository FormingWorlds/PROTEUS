"""The matrix viscosity the trapping schemes compact a mush with, from ``proteus.outgas.compaction``.

``harmonic_mean_viscosity`` averages a viscosity over the parts of a matrix by thickness,
the mean a parcel crossing it at constant speed drains with, and ``front_viscosity`` takes
that mean over a freezing front from a viscosity at the nodes, which ``cell_profile`` builds
from the solver's values on its cells. See
``docs/How-to/testing.md`` and ``docs/Explanations/test_framework.md`` for the test
framework.
"""

from __future__ import annotations

import numpy as np
import pytest

from proteus.outgas.compaction import (
    cell_profile,
    darcy_velocity,
    drainage_integral,
    front_viscosity,
    harmonic_mean_viscosity,
    matrix_time,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.physics_invariant
def test_harmonic_mean_viscosity_takes_the_weakest_part_most():
    """Two parts of equal thickness at 1e19 and 1e21 Pa s average to 2 / (1e-19 + 1e-21),
    1.98e19 Pa s, near the weaker part. The arithmetic mean (5.05e20) and the geometric
    mean (1e20) lie outside the tolerance by factors of 25 and 5. A 3:1 thickness split
    weights the parts by thickness."""
    equal = harmonic_mean_viscosity(np.array([1.0e19, 1.0e21]), np.array([1.0, 1.0]))
    assert equal == pytest.approx(2.0 / (1.0e-19 + 1.0e-21), rel=1e-14)
    assert equal == pytest.approx(1.980198e19, rel=1e-6)
    assert abs(5.05e20 - equal) > 20.0 * equal
    assert abs(1.0e20 - equal) > 4.0 * equal

    split = harmonic_mean_viscosity(np.array([1.0e20, 1.0e22]), np.array([3.0e3, 1.0e3]))
    assert split == pytest.approx(4.0 / (3.0e-20 + 1.0e-22), rel=1e-14)


@pytest.mark.physics_invariant
def test_harmonic_mean_viscosity_lies_between_the_extremes_and_below_the_other_means():
    """For 200 seeded random profiles spanning up to six orders of magnitude, the mean lies
    within [min, max] of the viscosities and at or below their weighted geometric mean,
    which lies at or below the weighted arithmetic mean; a uniform profile returns its
    value exactly, whatever the weights."""
    rng = np.random.default_rng(20261208)
    for _ in range(200):
        n = int(rng.integers(1, 12))
        mu = 10.0 ** rng.uniform(16.0, 22.0, n)
        w = rng.uniform(0.0, 1.0, n) + 1.0e-3
        mean = harmonic_mean_viscosity(mu, w)
        geometric = 10.0 ** (np.sum(w * np.log10(mu)) / np.sum(w))
        arithmetic = np.sum(w * mu) / np.sum(w)
        assert mu.min() * (1.0 - 1e-12) <= mean <= mu.max() * (1.0 + 1e-12)
        assert mean <= geometric * (1.0 + 1e-12)
        assert geometric <= arithmetic * (1.0 + 1e-12)

    value = 3.7e20
    assert harmonic_mean_viscosity(np.full(7, value), rng.uniform(0.1, 9.0, 7)) == value


@pytest.mark.parametrize(
    'viscosity, weights, match',
    [
        ([1.0e20, 1.0e21], [1.0], 'against'),
        ([], [], 'against'),
        ([1.0e20, 0.0], [1.0, 1.0], 'positive and finite'),
        ([1.0e20, np.nan], [1.0, 1.0], 'positive and finite'),
        ([1.0e20, -1.0e20], [1.0, 1.0], 'positive and finite'),
        ([1.0e20, 1.0e21], [1.0, -0.5], 'non-negative'),
        ([1.0e20, 1.0e21], [0.0, 0.0], 'non-negative'),
    ],
    ids=['sizes', 'empty', 'zero', 'nan', 'negative', 'negative-weight', 'zero-weights'],
)
def test_harmonic_mean_viscosity_refuses_what_has_no_mean(viscosity, weights, match):
    """Mismatched or empty arrays, a viscosity that is not positive and finite, a negative
    weight and weights without a positive sum are refused, and the inputs are left as
    they were."""
    mu, w = np.array(viscosity, dtype=float), np.array(weights, dtype=float)
    kept = (mu.copy(), w.copy())
    with pytest.raises(ValueError, match=match):
        harmonic_mean_viscosity(mu, w)
    np.testing.assert_array_equal(mu, kept[0])
    np.testing.assert_array_equal(w, kept[1])


@pytest.mark.physics_invariant
def test_front_viscosity_is_exact_for_an_inverse_viscosity_linear_in_radius():
    """With ``1/mu = a + b r`` at the nodes, 1e22 Pa s at the first and 3.3e19 Pa s at the
    last, the front's viscosity is ``L / int(a + b r) dr`` in closed form: for a front with
    both ends between nodes, one inside a single interval and one over every node.
    Discrimination: leaving out the parts of the front beyond its outermost nodes moves
    the first by over 2 percent. A uniform profile returns its value bit for bit."""
    r = np.array([0.0, 1.0e4, 2.0e4, 3.0e4])
    a, b = 1.0e-22, 1.0e-24
    mu = 1.0 / (a + b * r)
    for r_base, r_top in [(0.2e4, 2.9e4), (1.2e4, 1.7e4), (0.0, 3.0e4)]:
        integral = a * (r_top - r_base) + 0.5 * b * (r_top**2 - r_base**2)
        expected = (r_top - r_base) / integral
        assert front_viscosity(r, mu, r_base, r_top) == pytest.approx(expected, rel=1e-13)

    nodes_only = front_viscosity(r, mu, 1.0e4, 2.0e4)
    assert abs(nodes_only - front_viscosity(r, mu, 0.2e4, 2.9e4)) > 0.02 * nodes_only
    value = 3.7e20
    assert front_viscosity(r, np.full(4, value), 1.3e3, 2.2e4) == value


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_parcel_crossing_a_varying_matrix_drains_as_at_the_front_viscosity(validation_plot):
    """A parcel crossing the front at constant speed, each point at its own matrix time,
    keeps what the drainage integral keeps at the front viscosity.

    The matrix spans 6e19 to 2e22 Pa s over a front of 236 km whose ends lie between
    nodes. A 1 cm grain in a 0.1 Pa s melt keeps the percolation at least 9 times
    faster than the matrix along the whole path, so the matrix limits throughout. The
    reference integrates the path on its own, ``dphi/dt = -phi / max(tau_D, tau_s(z))``
    with ``z`` falling from the top of the front to its base at constant speed. In this
    regime the harmonic mean is exact; the arithmetic and geometric means by thickness
    keep 8 and 4 times more melt.
    """
    from scipy.integrate import solve_ivp

    r = np.linspace(4.0e6, 4.3e6, 31)
    r_base, r_top = 4.0283e6, 4.2641e6
    length = r_top - r_base
    x = (r - r[0]) / (r[-1] - r[0])
    mu = 10.0 ** (22.0 - 2.0 * x + 0.5 * np.sin(12.0 * x))
    grain, drho, g, eta, phi_top = 1.0e-2, 400.0, 10.0, 0.1, 0.3
    mu_front = front_viscosity(r, mu, r_base, r_top)
    t_res = 2.5 * matrix_time(mu_front, drho, g, length)

    def tau_s_at(z):
        return 1.0 / float(np.interp(z, r, 1.0 / mu)) / (drho * g * length)

    ratios = []

    def rhs(t, y):
        phi = max(float(y[0]), 0.0)
        tau_s = tau_s_at(r_top - length * t / t_res)
        tau_d = length / darcy_velocity(phi, grain, drho, g, eta, buoyancy='mixture')
        ratios.append(tau_d / tau_s)
        return [-phi / max(tau_d, tau_s)]

    path = solve_ivp(
        rhs,
        (0.0, t_res),
        [phi_top],
        method='LSODA',
        rtol=1e-10,
        atol=1e-14,
        max_step=t_res / 2000.0,
        dense_output=True,
    )
    assert path.success
    assert max(ratios) < 0.12

    def kept(mush_visc, t=t_res):
        return drainage_integral(
            phi_top, t, length, grain, drho, g, eta, mush_visc, buoyancy='mixture'
        )[0]

    reference = float(path.y[0, -1])
    model = kept(mu_front)
    assert model == pytest.approx(reference, rel=1e-6)
    assert 0.01 < reference < 0.05

    z = np.linspace(r_base, r_top, 20001)
    mu_z = 1.0 / np.interp(z, r, 1.0 / mu)
    arithmetic = np.trapezoid(mu_z, z) / length
    geometric = 10.0 ** (np.trapezoid(np.log10(mu_z), z) / length)
    assert kept(arithmetic) > 6.0 * reference
    assert kept(geometric) > 3.0 * reference

    def figure():
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.4))
        inside = (r > r_base) & (r < r_top)
        z_plot = np.linspace(r_base, r_top, 100)
        mu_plot = 1.0 / np.interp(z_plot, r, 1.0 / mu)
        ax1.plot((r_top - z_plot) / 1.0e3, np.log10(mu_plot))
        ax1.plot((r_top - r[inside]) / 1.0e3, np.log10(mu[inside]), 'o')
        means = (('Harmonic', mu_front, '-'), ('Geometric', geometric, '--'))
        means = (*means, ('Arithmetic', arithmetic, ':'))
        for _, value, style in means:
            ax1.axhline(np.log10(value), ls=style, lw=1.0, color='k')
        ax1.set_xlabel('Depth below the front top [km]')
        ax1.set_ylabel('log10 viscosity [Pa s]')

        s = np.linspace(0.0, 1.0, 41)
        ax2.plot(s, path.sol(s * t_res)[0], label='Path')
        for name, value, style in means:
            phi = [kept(value, t) for t in s * t_res]
            ax2.plot(s, phi, ls=style, lw=1.0, color='k', label=name)
        ax2.plot([1.0], [reference], 'o', ms=8, mfc='none', label='Asserted')
        ax2.plot([1.0], [model], 's', ms=4)
        ax2.set_ylim(0.0, 0.42)
        ax2.set_xlabel('Time / residence time')
        ax2.set_ylabel('Porosity')
        ax2.legend(fontsize=7, loc='upper center', ncol=3)
        for ax, tag in ((ax1, '(a)'), (ax2, '(b)')):
            ax.set_title(tag, loc='left')
        fig.tight_layout()
        return fig

    validation_plot(figure, 'compaction_front_viscosity')


@pytest.mark.parametrize(
    'radius, viscosity, r_base, r_top, match',
    [
        ([0.0, 1.0, 2.0], [1.0e20, 1.0e21], 0.5, 1.5, 'viscosities on 3 radii'),
        ([0.0, 2.0, 1.0], [1.0e20, 1.0e21, 1.0e22], 0.5, 0.9, 'must increase'),
        ([0.0, 1.0, 2.0], [1.0e20, 1.0e21, 1.0e22], 1.5, 1.5, 'non-empty'),
        ([0.0, 1.0, 2.0], [1.0e20, 1.0e21, 1.0e22], -0.5, 1.5, 'within the nodes'),
        ([0.0, 1.0, 2.0], [1.0e20, 1.0e21, 1.0e22], 0.5, 2.5, 'within the nodes'),
        ([0.0, 1.0, 2.0], [1.0e20, -1.0e21, 1.0e22], 0.5, 1.5, 'positive and finite'),
    ],
    ids=['sizes', 'decreasing', 'empty', 'below', 'above', 'negative'],
)
def test_front_viscosity_refuses_a_front_it_cannot_average(
    radius, viscosity, r_base, r_top, match
):
    """Mismatched arrays, radii that do not increase, an empty front, one reaching
    outside the nodes, and a viscosity that is not positive inside the front are
    refused, and the inputs are left as they were."""
    r, mu = np.array(radius, dtype=float), np.array(viscosity, dtype=float)
    kept = (r.copy(), mu.copy())
    with pytest.raises(ValueError, match=match):
        front_viscosity(r, mu, r_base, r_top)
    np.testing.assert_array_equal(r, kept[0])
    np.testing.assert_array_equal(mu, kept[1])


@pytest.mark.physics_invariant
def test_cell_profile_puts_each_cell_value_at_its_centre_and_holds_the_ends():
    """On basic nodes at 0, 10, 30 and 60 km, three cell values sit at 5, 20 and 45 km, and
    the boundaries at 0 and 60 km keep the values of the end cells. A front inside the
    bottom half cell then averages to that cell's value exactly, and a front from the
    boundary to the second centre gives the harmonic mean over its two parts: 5 km at
    1e21 Pa s and 15 km over which 1/mu rises linearly from 1e-21 to 1e-19."""
    r_basic = np.array([0.0, 10.0, 30.0, 60.0]) * 1e3
    cells = np.array([1.0e21, 1.0e19, 1.0e18])
    radius, values = cell_profile(r_basic, cells)
    np.testing.assert_array_equal(radius, np.array([0.0, 5.0, 20.0, 45.0, 60.0]) * 1e3)
    np.testing.assert_array_equal(values, [1.0e21, 1.0e21, 1.0e19, 1.0e18, 1.0e18])

    assert front_viscosity(radius, values, 1.0e3, 4.0e3) == pytest.approx(1.0e21, rel=1e-14)
    inverse = 5.0e3 * 1.0e-21 + 15.0e3 * 0.5 * (1.0e-21 + 1.0e-19)
    assert front_viscosity(radius, values, 0.0, 20.0e3) == pytest.approx(
        20.0e3 / inverse, rel=1e-12
    )
    assert 20.0e3 / inverse == pytest.approx(2.623e19, rel=1e-3)


@pytest.mark.parametrize('n_cells', [4, 2, 0], ids=['basic-size', 'one-short', 'empty'])
def test_cell_profile_needs_one_value_per_cell(n_cells):
    """Four basic nodes bound three cells: three values give a profile of five points,
    and any other number of values is refused."""
    r_basic = np.array([0.0, 1.0, 2.0, 3.0])
    radius, values = cell_profile(r_basic, np.ones(3))
    assert radius.size == values.size == 5
    with pytest.raises(ValueError, match=f'{n_cells} cell values for 4 basic nodes'):
        cell_profile(r_basic, np.ones(n_cells))
