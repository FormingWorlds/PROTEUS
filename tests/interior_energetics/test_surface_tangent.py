"""Tests of the grey tangent surface law of the interior step (surface_bc_mode = 'tangent')."""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from proteus.utils.constants import const_sigma

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _grey(eps: float, T_eq: float, T: float) -> tuple[float, float]:
    """Value and slope of eps sigma (T^4 - T_eq^4) at T."""
    return eps * const_sigma * (T**4 - T_eq**4), 4.0 * eps * const_sigma * T**3


@pytest.mark.physics_invariant
def test_grey_tangent_matches_value_and_slope_at_the_start():
    """The fitted grey law has the flux F0 and the slope s at T0, and not the T_eq of a fit
    without the emissivity (T_eq^4 = T0^4 - F0 / sigma)."""
    from proteus.interior_energetics.surface_tangent import grey_tangent

    F0, s, T0 = 300.0, 12.0, 1500.0
    eps, T_eq = grey_tangent(F0, s, T0)
    F, dF = _grey(eps, T_eq, T0)
    assert F == pytest.approx(F0, rel=1e-12)
    assert dF == pytest.approx(s, rel=1e-12)
    assert eps == pytest.approx(s / (4.0 * const_sigma * T0**3), rel=1e-14)
    assert T_eq**4 == pytest.approx(T0**3 * (T0 - 4.0 * F0 / s), rel=1e-12)
    assert abs(T_eq - (T0**4 - F0 / const_sigma) ** 0.25) > 50.0  # the fit without eps
    assert 0.0 < T_eq < T0  # a cooling surface lies above its equilibrium


@pytest.mark.physics_invariant
def test_grey_tangent_of_a_grey_body_returns_that_body():
    """A grey body with emissivity 0.7 and T_eq 255 K is its own tangent fit."""
    from proteus.interior_energetics.surface_tangent import grey_tangent

    T0 = 1800.0
    F0, s = _grey(0.7, 255.0, T0)
    eps, T_eq = grey_tangent(F0, s, T0)
    assert eps == pytest.approx(0.7, rel=1e-13)
    assert T_eq == pytest.approx(255.0, rel=1e-9)


@pytest.mark.physics_invariant
def test_grey_tangent_existence_edge_and_warming_surface():
    """The fit exists up to F0 = s T0 / 4 (T_eq = 0), not above it; a surface that takes up
    heat (F0 < 0) gets T_eq above T0."""
    from proteus.interior_energetics.surface_tangent import grey_tangent

    s, T0 = 8.0, 1200.0
    eps, T_eq = grey_tangent(s * T0 / 4.0, s, T0)
    assert T_eq == pytest.approx(0.0, abs=1e-9 * T0)
    assert eps > 0.0
    assert grey_tangent(s * T0 / 4.0 * (1.0 + 1e-9), s, T0) is None
    eps, T_eq = grey_tangent(-40.0, s, T0)
    assert T_eq > T0
    assert _grey(eps, T_eq, T0)[0] == pytest.approx(-40.0, rel=1e-10)


@pytest.mark.parametrize(
    'F0, s, T0',
    [
        (100.0, 0.0, 1500.0),
        (100.0, -3.0, 1500.0),
        (100.0, math.nan, 1500.0),
        (100.0, math.inf, 1500.0),
        (math.nan, 5.0, 1500.0),
        (math.inf, 5.0, 1500.0),
        (-math.inf, 5.0, 1500.0),
        (100.0, 5.0, 0.0),
        (100.0, 5.0, -10.0),
        (100.0, 5.0, math.nan),
        (100.0, True, 1500.0),
        (100.0, 5.0, '1500'),
    ],
)
def test_grey_tangent_refuses_an_unusable_input(F0, s, T0):
    """No fit for a slope that is 0, negative or not finite, a start temperature at or below
    0 K, a flux that is not finite, or a value that is not a real number."""
    from proteus.interior_energetics.surface_tangent import grey_tangent

    assert grey_tangent(F0, s, T0) is None


_finite = dict(allow_nan=False, allow_infinity=False)


@pytest.mark.physics_invariant
@settings(max_examples=300, deadline=None)
@given(
    F0=st.floats(-1e6, 1e6, **_finite),
    s=st.floats(1e-6, 1e5, **_finite),
    T0=st.floats(50.0, 6000.0, **_finite),
)
def test_grey_tangent_reproduces_value_and_slope_or_refuses(F0, s, T0):
    """Over the whole input range the fit either reproduces F0 and s at T0 with T_eq >= 0, or
    is refused exactly where T_eq^4 would be negative."""
    from proteus.interior_energetics.surface_tangent import grey_tangent

    fit = grey_tangent(F0, s, T0)
    if F0 > s * T0 / 4.0 * (1.0 + 1e-12):
        assert fit is None
        return
    if F0 < s * T0 / 4.0 * (1.0 - 1e-12):
        assert fit is not None
    if fit is None:
        return
    eps, T_eq = fit
    assert eps > 0.0 and T_eq >= 0.0
    F, dF = _grey(eps, T_eq, T0)
    assert dF == pytest.approx(s, rel=1e-12)
    assert F == pytest.approx(F0, rel=1e-9, abs=1e-9 * s * T0)


@pytest.mark.physics_invariant
def test_tangent_mode_books_the_step_integral_of_the_surface_flux():
    """In tangent mode F_int is the mean surface flux of the step, -step_dE_F_int_J / (A dt),
    not the F_atm of the row (held-flux booking) nor the end-state node flux (grey_body)."""
    from types import SimpleNamespace

    import numpy as np

    from proteus.interior_energetics.aragog import _surface_flux_of_step
    from proteus.utils.constants import secs_per_year

    r_top, dt, F_step = 6.371e6, 25.0, 1234.5
    out = SimpleNamespace(
        heat_flux=np.array([90.0, 80.0, 500.0]),
        r_basic=np.array([3.4e6, 5.0e6, r_top]),
        step_dE_F_int_J=-F_step * 4.0 * np.pi * r_top**2 * dt * secs_per_year,
        lid_weight=float('nan'),
    )
    row = {'F_atm': 2000.0, 'Time': 30000.0}
    F = _surface_flux_of_step(out, row, 'tangent', t_end=30000.0 + dt)
    assert F == pytest.approx(F_step, rel=1e-12)
    assert abs(F - row['F_atm']) > 100.0 and abs(F - 500.0) > 100.0
    assert _surface_flux_of_step(out, row, 'tangent', t_end=None) == row['F_atm']
    assert _surface_flux_of_step(out, row, 'tangent', t_end=30000.0) == row['F_atm']
