"""Surface and magma derivatives at fixed gas composition."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

pytest.importorskip('hypothesis')

from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.atmos_clim import flux_slope  # noqa: E402
from proteus.atmos_clim.common import lid_column_slope  # noqa: E402
from proteus.atmos_clim.flux_slope import lid_column_tangent  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]


def test_the_lid_uses_the_matrix_of_the_solved_column(monkeypatch):
    """The actual skin conducts 12 W/m²/K and the atmosphere 4 W/m²/K."""
    column = SimpleNamespace(transparent=False, skin_d=0.25, skin_k=3.0)
    agni = SimpleNamespace(
        solve_energy=True, latent_heat=True, convection=False, sens_heat=True, conduction=False
    )
    calls = []

    def share(atmos, **transport):
        """Return the response of the two conductances in series."""
        calls.append((atmos, transport))
        return 0.75

    monkeypatch.setattr(flux_slope, '_surface_share', lambda: share)
    slope, q = lid_column_tangent(column, agni, {})
    assert calls == [(column, dict(latent=True, convect=False, sens=True, cond=False))]
    assert (slope, q) == pytest.approx((3.0, 0.75), rel=1e-14)
    row = dict(atm_converged=1, F_atm_slope=slope, lid_surface_share=q)
    assert lid_column_slope(row) == pytest.approx(4.0, rel=1e-14)
    agni.solve_energy = False
    assert lid_column_tangent(column, agni, {}) == (0.0, 0.0)
    assert len(calls) == 1


@pytest.mark.parametrize('bad', [0.0, math.nan, math.inf, -math.inf])
def test_an_unusable_matrix_has_no_surface_share(monkeypatch, bad):
    """An unavailable derivative cannot represent a measured zero slope."""
    column = SimpleNamespace(transparent=False, skin_d=0.01, skin_k=2.0)
    agni = SimpleNamespace(
        solve_energy=True, latent_heat=False, convection=True, sens_heat=True, conduction=True
    )
    monkeypatch.setattr(flux_slope, '_surface_share', lambda: lambda *a, **kw: bad)
    slope, q = lid_column_tangent(column, agni, {})
    assert (slope, q) == (0.0, 0.0)
    assert (
        lid_column_slope(dict(atm_converged=1, F_atm_slope=slope, lid_surface_share=q)) is None
    )


@settings(max_examples=150, deadline=None)
@given(share=st.floats(), slope=st.floats())
def test_only_finite_derivatives_reach_the_lid(share, slope):
    """The surface share must lie in (0, 1] and both slopes must be finite and nonnegative."""
    row = dict(atm_converged=1.0, F_atm_slope=slope, lid_surface_share=share)
    result = lid_column_slope(row)
    if (
        0 < share <= 1
        and 0 <= slope < math.inf
        and (slope or not share < 1)
        and math.isfinite(slope / share)
    ):
        assert result == slope / share
    else:
        assert result is None


@pytest.mark.parametrize('key', ['skin_d', 'skin_k', 'T_surf', 'F_olr'])
@pytest.mark.parametrize('bad', [-1.0, math.nan, math.inf])
def test_transparent_column_requires_physical_surface_data(key, bad):
    """A missing surface state or conductance cannot set the transparent slope."""
    fields = dict(skin_d=0.01, skin_k=2.0, T_surf=1500.0, F_olr=1e5)
    fields[key] = bad
    column = SimpleNamespace(transparent=True, **fields)
    slope, q = lid_column_tangent(column, None, fields)
    assert (slope, q) == (0.0, 0.0)
    assert (
        lid_column_slope(dict(atm_converged=1, F_atm_slope=slope, lid_surface_share=q)) is None
    )
