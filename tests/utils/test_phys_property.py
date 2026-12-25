"""Bounds and zenith-angle dependence of ``proteus.utils.phys.absorbed_stellar_flux``."""

from __future__ import annotations

import pytest

from proteus.config._orbit import Orbit
from proteus.utils.phys import absorbed_stellar_flux

hypothesis = pytest.importorskip('hypothesis')
st = hypothesis.strategies

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.physics_invariant
@hypothesis.given(
    F_ins=st.floats(1e-3, 1e8),
    albedo=st.floats(0.0, 1.0),
    s0_factor=st.floats(1e-3, 1.0),
    zenith_angle=st.floats(0.0, 89.0),
    step=st.floats(0.1, 0.99),
)
@hypothesis.example(F_ins=1361.0, albedo=1.0, s0_factor=1.0, zenith_angle=0.0, step=0.5)
@hypothesis.example(F_ins=1361.0, albedo=0.3, s0_factor=1.0, zenith_angle=89.0, step=0.99)
def test_absorbed_stellar_flux_stays_in_bounds_and_falls_with_the_zenith_angle(
    F_ins, albedo, s0_factor, zenith_angle, step
):
    """For s0_factor up to 1 the flux is in [0, F_ins] and 0 only at an albedo of 1. Below
    that albedo, a star that stands lower by 0.1 to 0.99 degrees heats less."""
    high, low = (
        absorbed_stellar_flux(F_ins, albedo, Orbit(zenith_angle=angle, s0_factor=s0_factor))
        for angle in (zenith_angle, zenith_angle + step)
    )
    assert 0.0 <= low <= high <= F_ins
    assert (low > 0.0) == (albedo < 1.0)
    assert (low < high) == (albedo < 1.0)
