"""Property test of ``absorbed_stellar_flux`` over the geometries of the orbit options.

Module under test: ``proteus.utils.phys``.

Related documentation:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
"""

from __future__ import annotations

import pytest

from proteus.config._orbit import Orbit
from proteus.utils.phys import absorbed_stellar_flux

pytest.importorskip('hypothesis')
from hypothesis import given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30), pytest.mark.physics_invariant]


@given(
    F_ins=st.floats(1e-3, 1e8),
    albedo=st.floats(0.0, 1.0),
    s0_factor=st.floats(1e-3, 1.0),
    zenith_angle=st.floats(0.0, 88.0),
    step=st.floats(1.0, 1.99),
)
def test_absorbed_stellar_flux_stays_in_bounds_and_falls_with_the_zenith_angle(
    F_ins, albedo, s0_factor, zenith_angle, step
):
    """For s0_factor up to 1 the flux is in [0, F_ins], and a star 1 degree lower heats less."""
    high, low = (
        absorbed_stellar_flux(F_ins, albedo, Orbit(zenith_angle=angle, s0_factor=s0_factor))
        for angle in (zenith_angle, zenith_angle + step)
    )
    assert 0.0 <= low <= high <= F_ins
    assert (low < high) == (albedo < 1.0)
