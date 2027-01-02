"""Surface flux response at the first interior step and on a continuous trajectory."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

pytest.importorskip('hypothesis')
from hypothesis import given, settings
from hypothesis import strategies as st

from proteus.atmos_clim import flux_slope, wrapper
from proteus.atmos_clim.common import LID_HELD, LID_PREVIOUS, lid_response
from proteus.interior_energetics import aragog
from tests.atmos_clim.test_common import _row
from tests.interior_energetics.test_lid_open_flux_guards import _runner_bc

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _case(slope, share, gap=2.0):
    """Return a live lid with a 2 W/m²/K secant and the specified column fields."""
    bc, interior = _runner_bc()
    row = _row(
        1.0,
        T_surf=1400.0,
        T_b=1440.0,
        F_atm=10.0,
        Time=50.0,
        T_eqm=255.0,
        lid_F_open=0.0,
        atm_converged=1.0,
        F_atm_slope=slope,
        lid_surface_share=share,
    )
    history = pd.DataFrame(
        [dict(row, Time=20.0, T_surf=1400.0 - gap, F_atm=10.0 - 2 * gap), row]
    )
    return bc, interior, row, history


@pytest.mark.physics_invariant
@pytest.mark.parametrize('share', [-0.001, -1.0e-9, -1.0e-10, 1.001, 1.000000002])
def test_unphysical_jacobian_retains_both_raw_values(monkeypatch, share):
    """Invalid finite response values must remain visible for diagnosis."""
    c = SimpleNamespace(transparent=False, skin_d=0.01, skin_k=2.0)
    a = SimpleNamespace(
        solve_energy=True, latent_heat=False, convection=True, sens_heat=True, conduction=True
    )
    monkeypatch.setattr(flux_slope, '_surface_share', lambda: lambda *args, **kwargs: share)
    m, u = flux_slope.lid_column_tangent(c, a, {})
    assert u == pytest.approx(share, rel=1e-14)
    assert m == pytest.approx(200 * (1 - share), rel=1e-12)
    assert m != 0.0


@pytest.mark.parametrize('m,u', [(0.0, 0.0), (-0.02, 0.5), (1.0, 1.001), (1.0, -0.01)])
def test_bad_column_holds_flux_once_per_age(caplog, m, u):
    """A positive secular slope cannot stand in for the AGNI derivative."""
    bc, interior, row, hist = _case(m, u)
    for age in [50.0, 50.0, 51.0]:
        row['Time'] = age
        aragog.AragogRunner.update_solver(10.0, row, interior, hf_all=hist, atmosphere='agni')
        assert bc.open_surface_slope == bc.lid_surface_flux_slope == 0.0
        assert (row['F_atm_slope'], row['lid_surface_share']) == (m, u)
        assert row['lid_slope_guard'] == 6 and row['lid_slope_source'] == 3
    assert sum('Lid slope' in r.getMessage() for r in caplog.records) == 2


@pytest.mark.parametrize(
    'restart,module,expected',
    [(True, 'dummy', 0.0), (False, 'dummy', 2.0), (False, 'agni', 0.0), (True, 'agni', 0.0)],
)
def test_secant_needs_continuous_history(monkeypatch, restart, module, expected):
    """Use exactly 1 K of continuous change for a model without derivatives."""
    import numpy as np

    bc, interior, row, hist = _case(0.0, 0.0, 1.0)
    monkeypatch.setattr(aragog, 'read_last_Sfield', lambda *args: np.ones(3))
    monkeypatch.setattr(aragog, '_snapshot_scalar', lambda *args: (0.0, 'ok'))
    monkeypatch.setattr(aragog.aragog_core, 'snapshot_shell', lambda *args: None)
    monkeypatch.setattr(aragog.aragog_core, 'restore_frozen_profile', lambda *args: None)
    interior.aragog_solver.parameters.mesh = SimpleNamespace(eos_method=2)
    aragog.AragogRunner.update_solver(
        10.0, row, interior, 'state' if restart else None, hist, atmosphere=module
    )
    assert bc.open_surface_slope == pytest.approx(expected)
    assert row['lid_slope_source'] == (2 if expected else 3)
    assert row['lid_slope_applied'] == pytest.approx(expected)
    if restart:
        row['T_surf'] = 0.0
        del interior._lid_restart_age
        aragog.AragogRunner.update_solver(10.0, row, interior, 'state', hist, atmosphere=module)
        row['T_surf'] = 1400.0
        aragog.AragogRunner.update_solver(10.0, row, interior, hf_all=hist, atmosphere=module)
        assert bc.open_surface_slope == 0.0


@pytest.mark.physics_invariant
@settings(max_examples=40, deadline=None)
@given(gap=st.floats(1.0, 10.0), m=st.sampled_from([0.0, 0.02]))
def test_valid_column_includes_measured_zero(gap, m):
    """A measured zero slope is distinct from an absent matrix."""
    bc, interior, row, hist = _case(m, 1.0 if m == 0.0 else 0.8, gap)
    aragog.AragogRunner.update_solver(10.0, row, interior, hf_all=hist, atmosphere='agni')
    assert bc.open_surface_slope == pytest.approx(m / row['lid_surface_share'])
    assert row['lid_slope_source'] == 1
    assert row['lid_slope_guard'] == (1 if m == 0 else 0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('source', [1, LID_PREVIOUS])
@pytest.mark.parametrize('actual,count', [(1.75, 0), (1.6, 1), (2.0, 1), (-2.0, 1)])
def test_signed_flux_error_at_next_converged_column(caplog, actual, count, source):
    """The predicted top flux is 1.8 W/m², independent of the mean heat loss."""
    a = SimpleNamespace()
    row = dict(
        Time=30.0,
        F_atm=actual,
        atm_converged=1.0,
        atm_fluxes_carried=0.0,
        lid_F_predicted=1.8,
        lid_slope_source=source,
    )
    for _ in range(2):
        wrapper._check_lid_prediction(a, row)
        assert row['lid_F_error'] == pytest.approx(1.8 - actual)
        assert row['lid_F_compared'] == 1
    assert len(caplog.records) == count
    for rejected in ({'atm_fluxes_carried': 1.0}, {'atm_converged': -1.0}):
        other = dict(row, **rejected)
        wrapper._check_lid_prediction(a, other)
        assert other['lid_F_compared'] == other['lid_F_error'] == 0.0
    assert len(caplog.records) == count


@pytest.mark.parametrize(
    'flux,predicted,count',
    [
        (0.0, 0.04, 0),
        (0.0, 0.05, 0),  # at the limit
        (0.0, 0.06, 1),
        (0.5, 0.54, 0),
        (10.0, 10.4, 0),
        (10.0, 10.51, 1),  # above 5 percent of the flux, below 5 percent of the prediction
        (-10.0, -9.6, 0),  # the planet gains heat
    ],
)
def test_the_limit_of_the_flux_error_is_the_larger_of_two(caplog, flux, predicted, count):
    """A small flux has the limit of 0.05 W/m2 and a large one 5 percent of its size."""
    row = dict(Time=30.0, F_atm=flux, atm_converged=1.0, atm_fluxes_carried=0.0)
    row.update(lid_F_predicted=predicted, lid_slope_source=1)
    wrapper._check_lid_prediction(SimpleNamespace(), row)
    assert row['lid_F_error'] == pytest.approx(predicted - flux)
    assert len(caplog.records) == count


@pytest.mark.parametrize('share', [1.0 + 1.0e-10, 1.0 + 1.0e-9])
def test_roundoff_in_the_share_gives_a_measured_zero(share, monkeypatch):
    """The upper allowance applies to the share before forming the derivative."""
    c = SimpleNamespace(transparent=False, skin_d=0.01, skin_k=2.0)
    a = SimpleNamespace(
        solve_energy=True, latent_heat=False, convection=True, sens_heat=True, conduction=True
    )
    monkeypatch.setattr(flux_slope, '_surface_share', lambda: lambda *args, **kwargs: share)
    m, u = flux_slope.lid_column_tangent(c, a, {})
    assert m == 0.0
    assert u == pytest.approx(1.0, rel=1.0e-14)


@pytest.mark.parametrize('bad,source,expected', [(False, 4, 0.025), (True, 3, 0.0)])
def test_saved_derivative_and_invalid_current_response(bad, source, expected, caplog):
    """An invalid value prevents reuse of an earlier valid slope."""
    bc, interior, row, hist = _case(-0.02 if bad else 0.0, 0.8 if bad else 0.0)
    hist.loc[0, 'F_atm_slope'] = 0.02
    hist.loc[0, 'lid_surface_share'] = 0.8
    for _ in range(2):
        aragog.AragogRunner.update_solver(10.0, row, interior, hf_all=hist, atmosphere='agni')
    assert bc.open_surface_slope == pytest.approx(expected)
    assert row['lid_slope_source'] == source
    assert sum('Lid slope' in r.getMessage() for r in caplog.records) == 1


@pytest.mark.physics_invariant
def test_prediction_uses_endpoint_and_applied_slope():
    """For a fall of 10 K the surface loses 0.25 W/m² less at the endpoint."""
    row = dict(F_atm=2.0, T_surf=1400.0, lid_slope_applied=0.025, lid_slope_source=1)
    assert aragog._lid_prediction(row, 1390.0) == pytest.approx(1.75)
    row['lid_slope_source'] = 3
    row['lid_slope_applied'] = 0.0
    assert aragog._lid_prediction(row, 1390.0) == pytest.approx(2.0)
    row['lid_slope_source'] = 0
    assert aragog._lid_prediction(row, 1390.0) == 0.0


@pytest.mark.parametrize('module', [None, 'janus'])
def test_an_atmosphere_that_does_not_read_the_lid_supplies_no_secant(module):
    """Only the dummy atmosphere uses the secant; the config refuses a lid under JANUS."""
    bc, interior, row, hist = _case(0.0, 0.0)
    aragog.AragogRunner.update_solver(10.0, row, interior, hf_all=hist, atmosphere=module)
    assert bc.open_surface_slope == 0.0
    assert row['lid_slope_source'] == 3


@pytest.mark.parametrize('m,u', [(-0.02, 0.8), (1.0, 1.001), (1.0, -0.01)])
def test_invalid_response_cannot_supply_a_secant(m, u, caplog):
    """A negative derivative or invalid share invalidates an otherwise usable secant."""
    bc, interior, row, hist = _case(m, u)
    aragog.AragogRunner.update_solver(10.0, row, interior, hf_all=hist, atmosphere='dummy')
    assert bc.open_surface_slope == bc.lid_surface_flux_slope == 0.0
    assert row['lid_slope_source'] == 3
    assert (row['F_atm_slope'], row['lid_surface_share']) == (m, u)
    assert sum('Lid slope' in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize('gap,expected', [(0.99, 0.0), (1.0, 2.0), (1.01, 2.0)])
def test_the_dummy_secant_needs_a_full_kelvin(gap, expected):
    """A continuous step with the dummy atmosphere needs a change of at least 1 K."""
    bc, interior, row, hist = _case(0.0, 0.0, gap)
    aragog.AragogRunner.update_solver(10.0, row, interior, hf_all=hist, atmosphere='dummy')
    assert bc.open_surface_slope == pytest.approx(expected)
    assert row['lid_slope_source'] == (2 if expected else 3)


@pytest.mark.parametrize('bad', ['rejected', 'carried', 'invalid', 'outside', 'zero'])
def test_unusable_previous_response_holds_the_flux(bad):
    """No earlier derivative applies through an invalid response or outside its temperature range."""
    bc, interior, row, hist = _case(0.0, 0.0)
    hist.loc[0, 'F_atm_slope'] = 0.02
    hist.loc[0, 'lid_surface_share'] = 0.8
    if bad == 'invalid':
        hist = pd.concat(
            [
                hist.iloc[:1],
                pd.DataFrame([dict(row, Time=40.0, F_atm_slope=-1.0, lid_surface_share=0.8)]),
                hist.iloc[1:],
            ],
            ignore_index=True,
        )
    elif bad == 'outside':
        hist.loc[0, 'T_surf'] = 1500.0
    elif bad == 'zero':
        row['lid_surface_share'] = 0.5
    elif bad == 'carried':
        row['atm_fluxes_carried'] = 1.0
    else:
        row['atm_converged'] = -1.0
    aragog.AragogRunner.update_solver(10.0, row, interior, hf_all=hist, atmosphere='agni')
    assert bc.open_surface_slope == 0.0
    assert row['lid_slope_source'] == 3


@pytest.mark.parametrize('source', [float('nan'), -1, 5, 0])
def test_unrecognised_source_cannot_trigger_a_comparison(source):
    """Only a recorded prediction can give a signed error."""
    row = dict(
        Time=30.0,
        F_atm=2.0,
        atm_converged=1.0,
        atm_fluxes_carried=0.0,
        lid_F_predicted=1.8,
        lid_slope_source=source,
    )
    wrapper._check_lid_prediction(SimpleNamespace(), row)
    assert row['lid_F_compared'] == 0.0
    assert row['lid_F_error'] == 0.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('change', 'used'), [(-0.0062, True), (-0.0063, False), (0.0029, True), (0.0031, False)]
)
def test_an_earlier_derivative_serves_half_of_the_range_and_keeps_its_limits(change, used):
    """A column at 1500 K gives its slope to a ground up to 0.625 percent colder and 0.3 percent
    warmer. The step then still ends at 1481.25 K or 1509 K, the limits of that column."""
    old = dict(Time=10.0, T_surf=1500.0, F_atm=2.0, F_atm_slope=0.02, lid_surface_share=0.8)
    old.update(atm_converged=1.0, atm_fluxes_carried=0.0)
    row = dict(
        old, Time=20.0, T_surf=1500.0 * (1.0 + change), F_atm_slope=0.0, lid_surface_share=0.0
    )
    slope, other, source, (cold, warm) = lid_response(
        row, pd.DataFrame([old, row]), 'agni', False
    )
    assert other is None
    assert source == (LID_PREVIOUS if used else LID_HELD)
    assert slope == pytest.approx(0.025 if used else 0.0, rel=1e-12)
    reference = 1500.0 if used else row['T_surf']
    assert row['T_surf'] * (1.0 - cold) == pytest.approx(0.9875 * reference, rel=1e-14)
    assert row['T_surf'] * (1.0 + warm) == pytest.approx(1.006 * reference, rel=1e-14)


def test_the_interior_gets_the_range_with_the_open_part():
    """A step with the shared surface limits its temperature change; a step without it has none."""
    bc, interior, row, hist = _case(0.02, 0.8)
    aragog.AragogRunner.update_solver(10.0, row, interior, hf_all=hist, atmosphere='agni')
    assert bc.open_surface_slope == pytest.approx(0.025, rel=1e-12)
    assert bc.open_surface_range == (0.0125, 0.006)
    hist.loc[0, ['T_surf', 'F_atm_slope', 'lid_surface_share']] = 1402.0, 0.02, 0.8
    row.update(F_atm_slope=0.0, lid_surface_share=0.0)
    aragog.AragogRunner.update_solver(10.0, row, interior, hf_all=hist, atmosphere='agni')
    assert row['lid_slope_source'] == LID_PREVIOUS
    assert 1400.0 * (1.0 - bc.open_surface_range[0]) == pytest.approx(0.9875 * 1402.0)
    assert 1400.0 * (1.0 + bc.open_surface_range[1]) == pytest.approx(1.006 * 1402.0)
    row['T_surf'] = 0.0  # no surface: no open part
    aragog.AragogRunner.update_solver(10.0, row, interior, hf_all=hist, atmosphere='agni')
    assert bc.open_surface_slope is None and bc.open_surface_range is None


@pytest.mark.parametrize(
    ('case', 'expected'),
    [
        ('one row', 0.0),
        ('no share column', 0.0),
        ('same age', 0.025),
        ('later age', 0.025),
        ('rejected age', 0.0),
        ('carried age', 0.0),
        ('warmer age', 0.025),
        ('nan age', 0.025),
    ],
)
def test_the_history_before_the_row_supplies_the_earlier_derivative(case, expected):
    """Without an earlier row or its share, or after a rejected column, the flux is held; a row
    of the same or a later age, or without an age, with a slope of 0.0625 W/m²/K is no earlier
    one. A column between them without a slope counts for nothing, also at 1520 K."""
    row = dict(Time=20.0, T_surf=1499.0, F_atm=2.0, F_atm_slope=0.0, lid_surface_share=0.0)
    row.update(atm_converged=1.0, atm_fluxes_carried=0.0)
    old = dict(row, Time=10.0, T_surf=1500.0, F_atm_slope=0.02, lid_surface_share=0.8)
    other = dict(old, Time=20.0 if case == 'same age' else 30.0, F_atm_slope=0.05)
    if case == 'rejected age':  # the atmosphere step stores no slope of a rejected column
        other = dict(row, Time=15.0, atm_converged=-1.0)
    elif case == 'carried age':
        other = dict(row, Time=15.0, atm_fluxes_carried=1.0)
    elif case == 'warmer age':
        other = dict(row, Time=15.0, T_surf=1520.0)
    elif case == 'nan age':
        other['Time'] = float('nan')
    history = pd.DataFrame([old, other, row] if 'age' in case else [old, row])
    if case == 'one row':
        history = history.iloc[1:]
    elif case == 'no share column':
        history = history.drop(columns='lid_surface_share')
    for restart in (False, True):  # the slope of a column holds also after a restart
        slope, _, source, _ = lid_response(row, history, 'agni', restart)
        assert source == (LID_PREVIOUS if expected else LID_HELD)
        assert slope == pytest.approx(expected, rel=1e-12)


@pytest.mark.physics_invariant
@settings(deadline=None)
@given(
    temperature=st.floats(max_value=0.0) | st.sampled_from([float('nan'), float('inf')]),
    flux=st.sampled_from([float('nan'), float('inf'), float('-inf')]),
)
def test_a_prediction_needs_a_surface_above_zero_kelvin_and_a_finite_flux(temperature, flux):
    """An endpoint at or below 0 K and a flux that is not finite stop the interior step."""
    row = dict(F_atm=2.0, T_surf=1400.0, lid_slope_applied=0.025, lid_slope_source=1)
    with pytest.raises(ValueError, match='finite positive surface temperature'):
        aragog._lid_prediction(row, temperature)
    with pytest.raises(ValueError, match='Nonfinite atmosphere flux prediction'):
        aragog._lid_prediction(dict(row, F_atm=flux), 1390.0)


@pytest.mark.parametrize('predicted', [float('nan'), float('inf'), float('-inf')])
def test_a_nonfinite_flux_difference_stops_and_is_not_recorded(predicted):
    """The row counts no comparison when the predicted flux in W/m² is not finite."""
    row = dict(Time=30.0, F_atm=2.0, atm_converged=1.0, atm_fluxes_carried=0.0)
    row.update(lid_F_predicted=predicted, lid_slope_source=1)
    with pytest.raises(ValueError, match='Nonfinite lid flux difference'):
        wrapper._check_lid_prediction(SimpleNamespace(), row)
    assert row['lid_F_compared'] == row['lid_F_error'] == 0.0


@pytest.mark.parametrize('change', [{}, {'P_surf': 0.1}, {'F_ins': 5000.0}, {'T_surf': 1500.0}])
@pytest.mark.physics_invariant
def test_singular_column_uses_only_temperature_for_the_previous_slope(monkeypatch, change):
    """At a singular Jacobian the missing share permits reuse within half the temperature range."""
    column = SimpleNamespace(transparent=False, skin_d=0.01, skin_k=2.0)
    agni = SimpleNamespace(
        solve_energy=True, latent_heat=False, convection=True, sens_heat=True, conduction=True
    )
    # The matrix solve returns NaN for a singular Jacobian.
    monkeypatch.setattr(flux_slope, '_surface_share', lambda: lambda *a, **kw: float('nan'))
    slope, share = flux_slope.lid_column_tangent(column, agni, {})
    assert (slope, share) == (0.0, 0.0)
    _, _, row, history = _case(slope, share)
    assert lid_response(row, history, 'agni', False)[2] == LID_HELD
    history.loc[0, ['F_atm_slope', 'lid_surface_share', 'P_surf', 'F_ins']] = [
        40.0,
        0.5,
        100.0,
        1000.0,
    ]
    row.update(P_surf=100.0, F_ins=1000.0)
    row.update(change)
    value, _, source, _ = lid_response(row, history, 'agni', False)
    assert source == (LID_HELD if 'T_surf' in change else LID_PREVIOUS)
    assert value == pytest.approx(0.0 if 'T_surf' in change else 80.0)
