"""Slope of the lid cap and the open response when the secant of the last 2 rows is unusable.

Under a live lid an unusable secant (a surface step below ``LID_SLOPE_DT_MIN``, a slope of 0
or below, or one that is not finite) is replaced by the newest usable secant of 2 consecutive
earlier rows, or by zero with a warning if no such secant exists.
"""

from __future__ import annotations

import logging
import math

import pandas as pd
import pytest

pytest.importorskip('hypothesis')

from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.atmos_clim.common import LID_SLOPE_DT_MIN  # noqa: E402
from proteus.interior_energetics.aragog import AragogRunner  # noqa: E402
from proteus.utils.constants import const_sigma  # noqa: E402
from tests.atmos_clim.test_common import _row  # noqa: E402
from tests.interior_energetics.test_lid_open_flux_guards import _runner_bc  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]


def _update(T, F, w=1.0, mush=True):
    """Run update_solver on a history with surfaces ``T`` and fluxes ``F``, the last entry being
    the current row; return the boundary parameters and the row. ``mush`` False: no open part."""
    bc, interior_o = _runner_bc()
    bc.lid_mush_base = mush
    hf_all = pd.DataFrame(
        {'Time': [10.0 * (i + 1) for i in range(len(T))], 'T_surf': T, 'F_atm': F}
    )
    row = _row(w, G=21.9, T_b=1440.0, T_surf=float(T[-1]), F_atm=float(F[-1]))
    row.update(Time=float(hf_all['Time'].iloc[-1]), T_eqm=255.0, lid_F_open=float(F[-1]))
    AragogRunner.update_solver(25.0, row, interior_o, hf_all=hf_all)
    return bc, row


def _newest_usable(T, F):
    """Newest usable secant of 2 consecutive rows before the current one, or None."""
    for i in range(len(T) - 2, 0, -1):
        dT = T[i] - T[i - 1]
        if abs(dT) >= LID_SLOPE_DT_MIN:
            s = (F[i] - F[i - 1]) / dT
            if math.isfinite(s) and s > 0.0:
                return s, len(T) - 1 - i
    return None


@pytest.mark.parametrize(
    'T_last, F_last',
    [(1170.005, 14801.0), (1171.0, 14790.0)],
    ids=['short step', 'slope below 0'],
)
def test_a_live_lid_takes_the_newest_usable_secant(T_last, F_last, caplog):
    """A short step or a slope below 0 under a live lid takes the secant of the 2 rows before
    (40 W m-2 K-1, 1 row back) for the cap, with guard code 3 and the age in the log."""
    with caplog.at_level(logging.INFO):
        bc, row = _update([1150.0, 1160.0, 1170.0, T_last], [14000.0, 14400.0, 14800.0, F_last])
    assert bc.lid_surface_flux_slope == pytest.approx(40.0, rel=1e-12)
    assert row['lid_slope_guard'] == 3
    assert any('1 row' in r.getMessage() and 'secant' in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    'T, F',
    [([1170.0], [14800.0]), ([1170.0, 1170.0, 1170.001], [14800.0, 14700.0, 14600.0])],
    ids=['first row', 'no usable secant'],
)
def test_a_live_lid_without_a_usable_secant_holds_the_flux(T, F, caplog):
    """Without a measured slope, both parts use zero and the run warns of the constant flux."""
    with caplog.at_level(logging.WARNING):
        bc, row = _update(T, F)
    assert bc.lid_surface_flux_slope == bc.open_surface_slope == 0.0
    assert row['lid_slope_guard'] == 6
    assert sum('no usable secant' in item.getMessage() for item in caplog.records) == 1


@pytest.mark.parametrize('bad', [math.nan, math.inf, -math.inf, 0.0, -1.0])
def test_bad_secants_cannot_supply_a_positive_response(bad):
    """A missing response stays zero even if a grey surface would have a large derivative."""
    bc, row = _update([1160.0, 1170.0, 1170.0], [0.0, bad, 20.0])
    assert bc.open_surface_slope == bc.lid_surface_flux_slope == 0.0
    assert row['lid_slope_guard'] == 6


def test_a_usable_secant_is_kept():
    """A usable secant of the last 2 rows is passed unchanged, with no fallback code."""
    bc, row = _update([1150.0, 1160.0, 1170.0], [14000.0, 14400.0, 14900.0])
    assert bc.lid_surface_flux_slope == pytest.approx(50.0, rel=1e-12)
    assert row['lid_slope_guard'] == 0


def test_a_bare_surface_can_close_within_the_step():
    """A missing last secant still gives the open skin the latest usable slope."""
    bc, row = _update(
        [1150.0, 1160.0, 1170.0, 1170.005], [1.4e4, 1.44e4, 1.48e4, 1.48e4], w=0.0
    )
    assert bc.lid_surface_flux_slope is None
    assert bc.open_surface_slope == pytest.approx(40.0)
    assert row['lid_slope_guard'] == 3


@settings(max_examples=120, deadline=None)
@given(
    T=st.lists(st.floats(1000.0, 1430.0), min_size=2, max_size=8),  # below the lid base 1440 K
    F=st.lists(st.floats(1.0e3, 3.0e4), min_size=9, max_size=9),
    tiny=st.floats(0.0, 0.009),
)
def test_the_fallback_is_the_newest_usable_secant_of_any_age(T, F, tiny):
    """For any history whose last step is short, the cap takes the newest usable secant of 2
    consecutive earlier rows, or zero when none exists."""
    T = [*T, T[-1] + tiny]
    F = F[: len(T)]
    bc, row = _update(T, F)
    want = _newest_usable(T, F)
    if want is None:
        assert bc.lid_surface_flux_slope == bc.open_surface_slope == 0.0
        assert row['lid_slope_guard'] == 6
    else:
        # the cap and the open part take the fallback cut at the grey tangent of the surface
        grey = 4.0 * const_sigma * T[-1] ** 3
        assert bc.open_surface_slope == pytest.approx(min(want[0], grey), rel=1e-12)
        assert bc.lid_surface_flux_slope == bc.open_surface_slope
        assert row['lid_slope_guard'] == (5 if want[0] > grey else 3)


def test_the_fallback_passes_over_an_earlier_pair_with_a_short_step(caplog):
    """An earlier pair whose surface step is below LID_SLOPE_DT_MIN is not usable either: the
    fallback goes on to the pair before it (40 W m-2 K-1, 2 rows back)."""
    T = [1150.0, 1160.0, 1160.005, 1160.008]
    F = [14000.0, 14400.0, 15400.0, 15400.5]
    with caplog.at_level(logging.INFO):
        bc, row = _update(T, F)
    assert bc.lid_surface_flux_slope == pytest.approx(40.0, rel=1e-12)
    assert row['lid_slope_guard'] == 3
    assert any('2 rows back' in r.getMessage() for r in caplog.records)


def test_a_fallback_above_the_grey_tangent_is_cut_with_its_own_code():
    """A fallback secant above the grey tangent of the current surface is cut to the tangent
    for the cap and the open part; the column records code 5, not the code 2 of a cut last
    secant."""
    T = [1150.0, 1160.0, 1170.0, 1170.004]
    F = [14000.0, 14400.0, 24400.0, 24400.5]  # earlier secant 1000 W m-2 K-1
    bc, row = _update(T, F)
    grey = 4.0 * const_sigma * T[-1] ** 3
    assert grey < 1000.0
    assert bc.lid_surface_flux_slope == pytest.approx(grey, rel=1e-12)
    assert bc.open_surface_slope == pytest.approx(grey, rel=1e-12)
    assert row['lid_slope_guard'] == 5


def test_the_fallback_is_cut_at_the_grey_tangent_not_at_the_last_secant():
    """After a fallback the open part cuts at the grey tangent of the current surface: a slope
    between the grey secant of the last 2 rows and that tangent stays as it is (code 3)."""
    T0, T1 = 1170.0, 1171.0
    g_sec = const_sigma * (T0**2 + T1**2) * (T0 + T1)
    g_tan = 4.0 * const_sigma * T1**3
    s = 0.5 * (g_sec + g_tan)
    F = [14000.0, 14400.0, 14400.0 + 10.0 * s, 14390.0 + 10.0 * s]  # last secant below 0
    bc, row = _update([1150.0, 1160.0, T0, T1], F)
    assert g_sec < s < g_tan
    assert bc.lid_surface_flux_slope == pytest.approx(s, rel=1e-12)
    assert bc.open_surface_slope == pytest.approx(s, rel=1e-12)
    assert row['lid_slope_guard'] == 3


@pytest.mark.physics_invariant
def test_a_cut_last_secant_is_the_slope_of_the_cap_and_the_open_part():
    """A last secant of 1000 W m-2 K-1, above the grey secant over the same 2 rows, is cut to
    that grey secant for the cap and for the open part (code 2): both take one slope."""
    T0, T1 = 1160.0, 1170.0
    bc, row = _update([T0, T1], [14000.0, 24000.0])
    grey = const_sigma * (T0**2 + T1**2) * (T0 + T1)
    assert grey < 1000.0
    assert bc.open_surface_slope == pytest.approx(grey, rel=1e-12)
    assert bc.lid_surface_flux_slope == pytest.approx(grey, rel=1e-12)
    assert row['lid_slope_guard'] == 2


@pytest.mark.physics_invariant
def test_no_fallback_is_recorded_for_a_slope_that_no_field_takes(caplog):
    """Without the open part (no mush base) a live lid has no cap and no field takes the slope,
    so no fallback is logged and the column records 0. With the open part the same rows take
    the fallback (code 3)."""
    T = [1440.0, 1450.0, 1450.005]  # above the lid base 1440 K
    F = [14000.0, 14400.0, 14400.0]
    with caplog.at_level(logging.INFO):
        bc, row = _update(T, F, mush=False)
    assert bc.lid_surface_flux_cap is None and bc.lid_surface_flux_slope is None
    assert row['lid_slope_guard'] == 0
    assert not any('Lid slope' in r.getMessage() for r in caplog.records)
    bc, row = _update(T, F)
    assert bc.open_surface_slope == pytest.approx(40.0, rel=1e-12)
    assert row['lid_slope_guard'] == 3
    # the wrong slopes: the unusable last secant (0) and the grey tangent at the last row
    assert (F[2] - F[1]) / (T[2] - T[1]) == 0.0 and 4.0 * const_sigma * T[2] ** 3 > 2.0 * 40.0
