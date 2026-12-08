"""The matrix viscosity the trapping schemes compact a mush with, from ``proteus.outgas.compaction``.

``harmonic_mean_viscosity`` averages a viscosity over the parts of a matrix by thickness,
the mean a parcel crossing it at constant speed drains with. See ``docs/How-to/testing.md``
and ``docs/Explanations/test_framework.md`` for the test framework.
"""

from __future__ import annotations

import numpy as np
import pytest

from proteus.outgas.compaction import harmonic_mean_viscosity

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
