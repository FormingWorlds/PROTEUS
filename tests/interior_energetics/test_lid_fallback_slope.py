"""Response of the lid to a solved atmosphere column and to incomplete rows."""

from __future__ import annotations

import logging
import math

import pandas as pd
import pytest

pytest.importorskip('hypothesis')

from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.interior_energetics.aragog import AragogRunner  # noqa: E402
from proteus.utils.constants import const_sigma  # noqa: E402
from tests.atmos_clim.test_common import _row  # noqa: E402
from tests.interior_energetics.test_lid_open_flux_guards import _runner_bc  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]


def _update(T, F, w=1.0, mush=True, **column):
    """Run update_solver on a history with surfaces ``T`` and fluxes ``F``, the last entry being
    the current row; return the boundary parameters and the row. ``mush`` False: no open part."""
    bc, interior_o = _runner_bc()
    bc.lid_mush_base = mush
    hf_all = pd.DataFrame(
        {'Time': [10.0 * (i + 1) for i in range(len(T))], 'T_surf': T, 'F_atm': F}
    )
    row = _row(w, G=21.9, T_b=1440.0, T_surf=float(T[-1]), F_atm=float(F[-1]))
    row.update(
        **column, Time=float(hf_all['Time'].iloc[-1]), T_eqm=255.0, lid_F_open=float(F[-1])
    )
    AragogRunner.update_solver(
        25.0, row, interior_o, hf_all=hf_all, atmosphere='agni' if column else 'dummy'
    )
    return bc, row


@pytest.mark.physics_invariant
@pytest.mark.parametrize('restart', [False, True])
def test_first_lid_loss_with_a_stationary_surface(restart):
    """The flux changes by 10 % while the surface warms by 0.04 K.

    A closed lid of conductance g loses g times the drop across it. The atmosphere
    at 1440 K loses F + p (1440 - T_s). The two conductances g and p act in series.
    An older table has no column derivative and includes a larger step before the jump.
    """
    t, f, g, p = 1439.98, 2.2, 3.0, 0.04
    temperatures = [t - 5.04, t - 0.04, t]
    fluxes = [1.0, 2.0, f]
    share = 21.9 / (21.9 + p)
    column = (
        {} if restart else dict(atm_converged=1, F_atm_slope=p * share, lid_surface_share=share)
    )
    bc, row = _update(temperatures, fluxes, **column)
    expected = g * (f + p * (1440.0 - t)) / (g + p)
    slope = bc.open_surface_slope
    loss = (
        g * (bc.outer_boundary_value + slope * (1440.0 - bc.surface_temperature)) / (g + slope)
    )
    wrong = g * (f + 5.0 * (1440.0 - t)) / (g + 5.0)
    assert abs(wrong / expected - 1.0) > 0.02
    assert loss == pytest.approx(expected, rel=0.02)
    assert bc.lid_surface_flux_slope == slope
    assert slope == pytest.approx(0.0 if restart else p)
    assert row['lid_slope_guard'] == (6 if restart else 0)


@pytest.mark.parametrize('w', [0.0, 0.5, 1.0])
@pytest.mark.parametrize('p', [0.0, 0.2, 10.0, 1000.0])
def test_column_takes_precedence_over_a_usable_secant(w, p):
    """The lid takes the surface derivative even when the column has a flat response."""
    g = (1.0 - w) * 200.0 + w * 21.9
    share = g / (g + p)
    bc, row = _update(
        [1150.0, 1170.0],
        [100.0, 800.0],
        w=w,
        atm_converged=1.0,
        lid_surface_share=share,
        F_atm_slope=p * share,
    )
    grey = 4.0 * const_sigma * 1170.0**3
    assert bc.open_surface_slope == pytest.approx(min(p, grey))
    assert row['lid_slope_guard'] == (2 if p > grey else 1 if p == 0 else 0)
    if w:
        assert bc.open_surface_slope == bc.lid_surface_flux_slope
    else:
        assert bc.lid_surface_flux_slope is None


@pytest.mark.parametrize(
    'overrides',
    [
        {'atm_converged': -1.0},
        {'atm_fluxes_carried': 1.0},
        {'lid_surface_share': 0.0},
        {'lid_surface_share': math.nan},
        {'lid_surface_share': 1.1},
        {'lid_surface_share': -0.5},
        {'F_atm_slope': -1.0},
        {'F_atm_slope': math.inf},
        {'F_atm_slope': math.nan},
    ],
)
def test_invalid_or_carried_columns_do_not_set_the_derivative(overrides):
    """The 1 K secular change cannot replace an invalid AGNI response."""
    column = dict(atm_converged=1.0, lid_surface_share=0.5, F_atm_slope=10.95)
    column.update(overrides)
    bc, _ = _update([1169.0, 1170.0], [100.0, 102.0], **column)
    assert bc.open_surface_slope == 0.0
    assert bc.lid_surface_flux_slope == bc.open_surface_slope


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


@settings(max_examples=120, deadline=None)
@given(
    T=st.lists(st.floats(1000.0, 1430.0), min_size=2, max_size=8),
    F=st.lists(st.floats(1.0e3, 3.0e4), min_size=9, max_size=9),
    short=st.floats(-0.99999, 0.99999),
    w=st.sampled_from([0.0, 0.4, 1.0]),
)
def test_a_short_step_never_reuses_an_older_secant(T, F, short, w):
    """A step below 1 K has no slope from the rows even if the lid starts on bare melt."""
    T = [*T, T[-1] + short]
    bc, row = _update(T, F[: len(T)], w=w)
    assert bc.open_surface_slope == 0.0
    assert row['lid_slope_guard'] == 6
    if w:
        assert bc.lid_surface_flux_slope == 0.0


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
    """Only a live model warns when the last step has no usable slope."""
    T = [1440.0, 1450.0, 1450.005]
    F = [14000.0, 14400.0, 14400.0]
    with caplog.at_level(logging.INFO):
        bc, row = _update(T, F, mush=False)
    assert bc.lid_surface_flux_cap is None and bc.lid_surface_flux_slope is None
    assert row['lid_slope_guard'] == 0
    assert not any('Lid slope' in r.getMessage() for r in caplog.records)
    bc, row = _update(T, F)
    assert bc.open_surface_slope == 0.0
    assert row['lid_slope_guard'] == 6


@pytest.mark.parametrize('weight', [0.0, 0.4])
def test_one_warning_per_age_when_the_boundary_is_set_twice(weight, caplog):
    """A restart can set the flux on the snapshot mesh and again on the updated mesh."""
    bc, interior = _runner_bc()
    row = _row(weight, G=21.9, T_b=1440.0, T_surf=1439.99, F_atm=2.2)
    row.update(T_eqm=255.0, lid_slope_guard=6)
    with caplog.at_level(logging.WARNING):
        for age in (100.0, 100.0, 125.0):
            row['Time'] = age
            bc.open_surface_slope = None
            AragogRunner.update_solver(25.0, row, interior, hf_all=None)
            assert bc.open_surface_slope == 0.0
            assert row['lid_slope_guard'] == 6
            count = sum('no usable secant' in item.getMessage() for item in caplog.records)
            assert count == (1 if age < 125.0 else 2)
