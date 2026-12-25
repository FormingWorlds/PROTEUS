"""Unit tests for ``proteus.orbit.common``: the ``Tides_t`` container and
the adaptive substep controller shared by the star-planet and
planet-satellite tidal evolution models.

Exercises:

- ``Tides_t``: interaction lookup/registration contract.
- ``run_adaptive_orbit_substeps``: the shared accept/reject controller,
  including its ``get_C_planet`` refresh call (mocked here; see
  ``tests/interior_energetics/test_common.py`` for ``get_C_planet``'s
  own physics tests since it now lives in
  ``proteus.interior_energetics.common``).

Anti-happy-path coverage:

- ``Tides_t.get`` on an unregistered (primary, perturber) pair must
  raise ``KeyError`` rather than returning a default.

The Kepler solver and Hansen-coefficient machinery previously covered
here now live in ``proteus.orbit.hansen``; see ``test_hansen.py``.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pytest

from proteus.config._orbit import OrbitSolver
from proteus.orbit.common import Tides_t, kmin_kmax_for_m0_mirror, run_adaptive_orbit_substeps
from proteus.orbit.hansen import HansenEccentricityError

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


# ---------------------------------------------------------------------------
# Tides_t
# ---------------------------------------------------------------------------


def test_tides_t_get_raises_keyerror_for_unregistered_interaction():
    """Error-contract case: querying an interaction that was never
    ``add``-ed must raise ``KeyError`` rather than returning ``None`` or
    a default, since callers (``sp1d``) index straight into ``.nmk``
    without a None-check.
    """
    tides = Tides_t()
    with pytest.raises(KeyError):
        tides.get(primary='planet', perturber='star')
    # No side effect: a failed lookup must not have registered anything.
    assert tides.interactions == []


def test_tides_t_add_from_file_populates_interaction_from_a_real_netcdf(tmp_path):
    """``add_from_file`` must register a (primary, perturber) interaction
    (same object ``add`` would return) and populate its ``nmk``/``sigma``/
    ``LNk`` arrays directly from a real netCDF lookup file, with the
    complex Love number correctly reassembled from its real/imaginary
    parts.
    """
    import netCDF4 as nc

    nmk_rows = np.array([[2, 0, -1], [2, 2, 3]], dtype=np.int64)
    sigma = np.array([0.1, 0.2], dtype=np.float64)
    lnk = np.array([0.3 - 0.05j, 0.4 - 0.06j], dtype=np.complex128)

    path = tmp_path / 'lookup.nc'
    with nc.Dataset(path, 'w', format='NETCDF4') as ds:
        ds.createDimension('mode', len(sigma))
        ds.createVariable('n', 'i4', ('mode',))[:] = nmk_rows[:, 0]
        ds.createVariable('m', 'i4', ('mode',))[:] = nmk_rows[:, 1]
        ds.createVariable('k', 'i4', ('mode',))[:] = nmk_rows[:, 2]
        ds.createVariable('sigma', 'f8', ('mode',))[:] = sigma
        ds.createVariable('LNk_real', 'f8', ('mode',))[:] = np.real(lnk)
        ds.createVariable('LNk_imag', 'f8', ('mode',))[:] = np.imag(lnk)

    tides = Tides_t()
    interaction = tides.add_from_file('planet', 'satellite', str(path))

    # Same registered object `add`/`get` would return, not a detached copy.
    assert interaction is tides.get(primary='planet', perturber='satellite')
    np.testing.assert_array_equal(interaction.nmk, nmk_rows)
    np.testing.assert_allclose(interaction.sigma, sigma)
    np.testing.assert_allclose(interaction.LNk, lnk)


def test_tides_t_add_is_idempotent_for_the_same_pair():
    """Calling ``add`` twice for the same (primary, perturber) pair must
    return the SAME object both times, not create a duplicate
    interaction (``sp1d`` calls ``.get`` repeatedly assuming a single
    canonical entry per pair).
    """
    tides = Tides_t()
    first = tides.add(primary='planet', perturber='star')
    second = tides.add(primary='planet', perturber='star')
    assert first is second
    assert len(tides.interactions) == 1
    # A different perturber must create a genuinely distinct entry.
    third = tides.add(primary='planet', perturber='moon')
    assert third is not first
    assert len(tides.interactions) == 2


# ---------------------------------------------------------------------------
# kmin_kmax_for_m0_mirror
#
# _dense_love (in orbit.py's sp1d and satellite.py's ps1d/ps1d_evec)
# reconstructs the m=0 branch's negative-k content via conjugation, using
# index `-s_pos - kmin`. Real Obliqua output only ever supplies k>=0 for
# every m branch, so kmin computed straight from that raw data is always
# 0 (or positive), and the reconstruction index is always negative --
# discarded by _dense_love's own validity check, silently dropping the
# m=0 branch's negative-k content. kmin_kmax_for_m0_mirror exists
# specifically to widen kmin so that mirror has somewhere to land.
# ---------------------------------------------------------------------------


def test_kmin_kmax_for_m0_mirror_widens_kmin_for_real_obliqua_shaped_data():
    """Obliqua's real output convention: k>=0 for both the m=0 and m=2
    branches (verified directly against a real run's netCDF output).
    Naively taking kmin from this raw data gives kmin=0, which then
    defeats _dense_love's own m=0 negative-k mirror reconstruction
    (`-s_pos - kmin` is always negative when kmin=0). kmin must be
    widened to `-max(k where m==0)` so that mirror has valid array
    slots to write into.
    """
    # m=0: k=0..8: m=2: k=1..13 (mirrors the real 17890_obliqua.nc shape
    # inspected directly against a real tutorial_earth_star run).
    nmk = np.array(
        [(2, 0, k) for k in range(0, 9)] + [(2, 2, k) for k in range(1, 14)], dtype=int
    )
    kmin, kmax = kmin_kmax_for_m0_mirror(nmk)

    assert kmin == -8
    assert kmax == 13
    # Discrimination: the naive (buggy) computation straight from the raw
    # data gives kmin=0, not -8 -- confirms this isn't a coincidental
    # match to the raw range's own minimum.
    naive_kmin = int(np.min(nmk[:, 2]))
    assert naive_kmin == 0
    assert kmin != naive_kmin


def test_kmin_kmax_for_m0_mirror_is_a_no_op_when_raw_data_already_spans_negative_k():
    """Synthetic/test fixtures that already supply explicit negative-k
    rows for m=0 (unlike real Obliqua output) must not be needlessly
    widened further -- kmin should stay exactly at the raw minimum in
    that case, not get pushed more negative than necessary.
    """
    nmk = np.array(
        [(2, 0, k) for k in range(-6, 7)] + [(2, 2, k) for k in range(-6, 7)], dtype=int
    )
    kmin, kmax = kmin_kmax_for_m0_mirror(nmk)

    assert kmin == -6
    assert kmax == 6


def test_kmin_kmax_for_m0_mirror_handles_no_m0_modes_present():
    """A tidal-mode table with only the m=2 branch (no m=0 modes at all)
    must not raise (the m0_k selection is empty) and must fall back to
    the raw min/max unchanged.
    """
    nmk = np.array([(2, 2, k) for k in range(1, 14)], dtype=int)
    kmin, kmax = kmin_kmax_for_m0_mirror(nmk)

    assert kmin == 1
    assert kmax == 13


# ---------------------------------------------------------------------------
# run_adaptive_orbit_substeps
#
# Every production caller (sp1d, ps0d, ps1d, ps1d_evec) currently passes
# needs_c_planet=True, so several of this function's own branches
# (needs_c_planet=False, a degenerate/raising C_planet refresh, a
# rejected substep's diagnostic log, the every-5000-steps progress log)
# are not reachable through any current indirect caller. Exercised here
# directly against the function's own documented contract instead.
# ---------------------------------------------------------------------------


def _make_solver_config(**overrides) -> Any:
    return cast(
        Any,
        SimpleNamespace(
            orbit=SimpleNamespace(solver=OrbitSolver(**overrides)),
            interior_energetics=SimpleNamespace(module='aragog'),
        ),
    )


def _make_interior_o(dt: float) -> Any:
    return cast(
        Any,
        SimpleNamespace(
            radius=np.array([0.0, 3.0e6, 6.371e6]), density=np.array([5500.0, 5000.0]), dt=dt
        ),
    )


def test_run_adaptive_orbit_substeps_skips_c_planet_refresh_when_not_needed():
    """``needs_c_planet=False`` must never call ``get_C_planet`` nor
    write ``hf_row['C_int']`` -- the branch every current production
    caller (sp1d/ps1d/ps1d_evec) skips by always passing True."""
    config = _make_solver_config(dt0_yr=1.0, dt_max_yr=10.0, max_rel_da=1.0)
    interior_o = _make_interior_o(dt=5.0)
    hf_row: dict = {'Time': 0.0, 'x': 1.0}

    def step_fn(hf_row, dt_yr, t_elapsed_yr):
        hf_row['x'] += dt_yr
        return None

    with patch('proteus.orbit.common.get_C_planet') as mock_get_c:
        run_adaptive_orbit_substeps(
            hf_row,
            config,
            {},  # dirs (unused by this test)
            Tides_t(),
            interior_o,
            'testmodel',
            step_fn,
            lambda hf_row: True,
            lambda hf_row, snapshot: {},
            {},
            needs_c_planet=False,
        )
    mock_get_c.assert_not_called()
    assert 'C_int' not in hf_row


def test_run_adaptive_orbit_substeps_logs_error_on_degenerate_c_planet_result(caplog):
    """A ``get_C_planet`` result that is zero or non-finite must be
    logged as an error and the structural update skipped, rather than
    propagating a degenerate value into ``hf_row['C_int']`` silently
    (which would divide-by-zero the very next AM-conserving rescale)."""
    config = _make_solver_config(dt0_yr=1.0, dt_max_yr=10.0)
    interior_o = _make_interior_o(dt=5.0)
    hf_row: dict = {'Time': 0.0, 'C_int': 1.0e37, 'axial_period': 86400.0}

    def fake_get_c_planet(hf_row, config, interior_o):
        hf_row['C_int'] = 0.0  # degenerate

    with (
        patch('proteus.orbit.common.get_C_planet', side_effect=fake_get_c_planet),
        caplog.at_level(logging.ERROR, logger='fwl.proteus.orbit.common'),
    ):
        run_adaptive_orbit_substeps(
            hf_row,
            config,
            {},  # dirs (unused by this test)
            Tides_t(),
            interior_o,
            'testmodel',
            lambda hf_row, dt_yr, t_elapsed_yr: None,
            lambda hf_row: True,
            lambda hf_row, snapshot: {},
            {},
            needs_c_planet=True,
        )
    assert any('structural update will be skipped' in rec.message for rec in caplog.records)
    # Discrimination: despite the degenerate target, axial_period must
    # NOT have been rescaled (the guard inside _rescale_c_planet_to
    # skips the rescale when target_c_p == 0) -- a broken guard would
    # divide by zero here instead of leaving spin untouched.
    assert hf_row['axial_period'] == pytest.approx(86400.0, rel=1e-12)


def test_run_adaptive_orbit_substeps_reraises_when_c_planet_refresh_raises(caplog):
    """An exception from ``get_C_planet`` itself must be logged and
    re-raised (wrapped in a RuntimeError naming the model/time context,
    chained via ``from err`` so the original cause is preserved), not
    swallowed -- a genuinely broken interior state should stop the run,
    not silently continue with a stale C_planet. Also confirms the
    status file is updated (code 26) before the re-raise, so a crashed
    run is recorded as such rather than left unexplained."""
    config = _make_solver_config(dt0_yr=1.0, dt_max_yr=10.0)
    interior_o = _make_interior_o(dt=5.0)
    hf_row: dict = {'Time': 0.0, 'C_int': 1.0e37, 'axial_period': 86400.0}
    dirs = {'output': '/tmp/unused'}
    original_err = RuntimeError('boom')

    with (
        patch('proteus.orbit.common.get_C_planet', side_effect=original_err),
        patch('proteus.orbit.common.UpdateStatusfile') as mock_update_status,
        caplog.at_level(logging.ERROR, logger='fwl.proteus.orbit.common'),
        pytest.raises(RuntimeError, match='C_planet update failed') as excinfo,
    ):
        run_adaptive_orbit_substeps(
            hf_row,
            config,
            dirs,
            Tides_t(),
            interior_o,
            'testmodel',
            lambda hf_row, dt_yr, t_elapsed_yr: None,
            lambda hf_row: True,
            lambda hf_row, snapshot: {},
            {},
            needs_c_planet=True,
        )
    assert any('C_planet update RAISED' in rec.message for rec in caplog.records)
    mock_update_status.assert_called_once_with(dirs, 26)
    # Discrimination: the original exception must still be reachable via
    # exception chaining, not discarded when wrapped into the clearer
    # top-level RuntimeError.
    assert excinfo.value.__cause__ is original_err


def test_run_adaptive_orbit_substeps_logs_nonfinite_fields_on_rejected_substep(caplog):
    """A rejected substep (``state_is_valid_fn`` returns False) must log
    which fields were actually non-finite, not just that a rejection
    happened -- the diagnostic this controller relies on to distinguish
    a genuine solver blow-up from a spuriously tight tolerance."""
    config = _make_solver_config(dt0_yr=1.0, dt_max_yr=10.0, shrink=0.5, max_substeps=5)
    interior_o = _make_interior_o(dt=5.0)
    hf_row: dict = {'Time': 0.0, 'x': 1.0}

    def step_fn(hf_row, dt_yr, t_elapsed_yr):
        hf_row['x'] = float('nan')
        return None

    with caplog.at_level(logging.WARNING, logger='fwl.proteus.orbit.common'):
        run_adaptive_orbit_substeps(
            hf_row,
            config,
            {},  # dirs (unused by this test)
            Tides_t(),
            interior_o,
            'testmodel',
            step_fn,
            lambda hf_row: np.isfinite(hf_row['x']),
            lambda hf_row, snapshot: {},
            {},
            needs_c_planet=False,
        )
    reject_records = [
        rec.message for rec in caplog.records if 'state_is_valid_fn rejected' in rec.message
    ]
    assert len(reject_records) > 0
    # Discrimination: the logged diagnostic must actually name the bad
    # field, not just report a generic rejection.
    assert any("'x'" in msg for msg in reject_records)


def test_run_adaptive_orbit_substeps_logs_progress_every_5000_accepted_steps(caplog):
    """Every 5000th ACCEPTED substep must emit a progress log line --
    otherwise a long-running call (millions of substeps for a gentle
    ODE forced through a small dt_max_yr) gives no feedback at all
    until it either completes or exhausts max_substeps.

    dt_yr is held exactly constant across every substep by having
    ``rel_change_fn`` return a value pinned at exactly the no-growth
    threshold (0.3 * limit): the growth condition is strict (`<`), so
    equality never grows dt_yr. With dt0_yr=dt_max_yr=1.0 yr and
    t_total_yr=5000 yr, this takes EXACTLY 5000 accepted substeps to
    complete, hitting the modulo check exactly once, cheaply (no real
    physics in step_fn).
    """
    config = _make_solver_config(
        dt0_yr=1.0, dt_max_yr=1.0, growth=1.5, shrink=0.5, max_rel_da=1.0, max_substeps=6000
    )
    interior_o = _make_interior_o(dt=5000.0)
    hf_row: dict = {'Time': 0.0, 'x': 0.0}

    def step_fn(hf_row, dt_yr, t_elapsed_yr):
        hf_row['x'] += dt_yr
        return None

    def rel_change_fn(hf_row, snapshot):
        return {'dx': 0.3}  # exactly the no-growth threshold at limit=1.0

    with caplog.at_level(logging.DEBUG, logger='fwl.proteus.orbit.common'):
        run_adaptive_orbit_substeps(
            hf_row,
            config,
            {},  # dirs (unused by this test)
            Tides_t(),
            interior_o,
            'testmodel',
            step_fn,
            lambda hf_row: True,
            rel_change_fn,
            {'dx': 1.0},
            needs_c_planet=False,
        )
    assert hf_row['x'] == pytest.approx(5000.0, rel=1e-9)
    progress_records = [
        rec.message for rec in caplog.records if 'progress t_elapsed=' in rec.message
    ]
    assert len(progress_records) > 0
    assert any('n_steps=5000' in msg for msg in progress_records)


def test_run_adaptive_orbit_substeps_cumulative_cap_gated_to_ps0d():
    """The cumulative drift cap must fire for ``model='ps0d'`` but be a
    complete no-op for every other model (sp1d/ps1d/ps1d_evec), which
    integrate eccentricity/spin directly and rely on the per-substep
    check alone (see "Adaptive substep controller" in
    docs/Explanations/orbit.md). Regression guard for a change that
    accidentally re-widens the cap to non-ps0d models, which would
    silently truncate their per-call progress and desync the main loop's
    ``Time`` advance from what the orbit module actually achieved.
    """
    config = _make_solver_config(dt0_yr=1.0, dt_max_yr=1.0, max_rel_da=5.0)
    interior_o = _make_interior_o(dt=20.0)

    def step_fn(hf_row, dt_yr, t_elapsed_yr):
        hf_row['x'] += dt_yr
        return None

    def rel_change_fn(a, b):
        return {'da': abs(a['x'] - b['x'])}

    def run(model):
        hf_row: dict = {'Time': 0.0, 'x': 0.0}
        run_adaptive_orbit_substeps(
            hf_row,
            config,
            {},  # dirs (unused by this test)
            Tides_t(),
            interior_o,
            model,
            step_fn,
            lambda hf_row: True,
            rel_change_fn,
            {'da': 5.0},
            needs_c_planet=False,
        )
        return hf_row['x']

    # ps0d: the cumulative cap trips once accumulated |dx| exceeds 5.0,
    # i.e. after 6 accepted 1.0-yr substeps (5.0 itself is not > 5.0).
    assert run('ps0d') == pytest.approx(6.0, rel=1e-9)

    # Every other model: no cumulative cap, so the full requested 20 yr
    # is advanced despite the identical (and identically "tripping" once
    # accumulated) rel_change_fn.
    for other_model in ('sp1d', 'ps1d', 'ps1d_evec'):
        assert run(other_model) == pytest.approx(20.0, rel=1e-9)


def _try_one_year(row, step):
    """Advance a scalar for one year and halve the step after each rejection."""
    run_adaptive_orbit_substeps(
        row,
        _make_solver_config(dt0_yr=1.0, shrink=0.5),
        {},
        Tides_t(),
        _make_interior_o(1.0),
        'ps1d',
        step,
        lambda row: True,
        lambda *args: {},
        {},
        needs_c_planet=False,
    )


@pytest.mark.parametrize(
    'error', [KeyError('planet <- satellite'), ValueError('bad mode'), TypeError('bad type')]
)
def test_substep_stops_on_invalid_input(error, caplog):
    """Smaller steps cannot supply a missing interaction or repair an invalid input."""
    attempts = []

    def step(row, dt, elapsed):
        """Fail after a tentative change."""
        attempts.append(dt)
        row['x'] = 2.0
        raise error

    row = {'Time': 10.0, 'x': 1.0}
    with pytest.raises(type(error), match=error.args[0]):
        _try_one_year(row, step)
    assert attempts == [1.0]
    assert row['x'] == 1
    assert any(
        r.levelno == logging.ERROR and error.args[0] in r.message for r in caplog.records
    )


@pytest.mark.parametrize(
    'error', [FloatingPointError, OverflowError, ZeroDivisionError, np.linalg.LinAlgError]
)
def test_substep_retries_a_numerical_failure(error):
    """Reject the failed trial and cover the full interval with smaller steps."""
    attempts = []

    def step(row, dt, elapsed):
        """Simulate a numerical failure at the largest step."""
        attempts.append(dt)
        row['x'] += dt
        if dt > 0.5:
            raise error()

    row = {'Time': 10.0, 'x': 0.0}
    _try_one_year(row, step)
    assert attempts == [1.0, 0.5, 0.5]
    assert row['x'] == pytest.approx(1.0)


@pytest.mark.parametrize('method', ['Radau', 'BDF'])
def test_nonfinite_trial_rate_retries_the_orbit_step(method):
    """The implicit solver samples an invalid rate on the long trial only."""
    from proteus.orbit.satellite import solve_ivp

    attempts = []
    accepted = []

    def step(row, dt, elapsed):
        """Integrate a unit rate with an invalid trial outside the short step."""
        attempts.append(dt)

        def rate(t, y):
            """Reject a perturbed state during the long step."""
            return np.array([np.nan if dt > 0.5 and y[0] != 1 else 1.0])

        result = solve_ivp(rate, (0, dt), [row['x']], method=method)
        assert result.success
        row['x'] = result.y[0, -1]
        accepted.append(dt)

    row = {'Time': 10.0, 'x': 1.0}
    _try_one_year(row, step)
    assert attempts == [1.0, 0.5, 0.5]
    assert accepted == [0.5, 0.5]
    assert row['x'] == pytest.approx(2.0)


def test_orbit_solver_distinguishes_nonfinite_input_from_bad_method():
    """Only a numerical failure can trigger a shorter orbit step."""
    from proteus.orbit.orbit import solve_ivp

    with pytest.raises(FloatingPointError, match='finite'):
        solve_ivp(lambda t, y: y, (0, 1), [np.nan])
    with pytest.raises(ValueError, match='method'):
        solve_ivp(lambda t, y: y, (0, 1), [1.0], method='unknown')


@pytest.mark.physics_invariant
def test_short_radau_solution_does_not_count_as_a_full_step():
    """A finite prefix of a failed trial contributes no elapsed time or displacement."""
    from proteus.orbit.common import solve_ivp

    attempts = []
    accepted = []

    def step(row, dt, elapsed):
        """Limit the local interval over which the unit rate is defined."""
        attempts.append(dt)
        result = solve_ivp(
            lambda t, y: np.array([1.0 if t <= 0.3 else np.nan]),
            (0, dt),
            [row['x']],
            method='Radau',
        )
        row['x'] = result.y[0, -1]
        accepted.append((elapsed, result.t[-1]))

    row = {'Time': 10.0, 'x': 1.0}
    _try_one_year(row, step)
    assert attempts[:3] == [1.0, 0.5, 0.25]
    assert sum(duration for _, duration in accepted) == pytest.approx(1.0)
    assert row['x'] == pytest.approx(2.0)


def test_terminal_orbit_event_is_a_success():
    """A terminal event can stop the solver before the requested end time."""
    from proteus.orbit.common import solve_ivp

    def stop(t, y):
        """Stop when the integrated coordinate reaches 1.3."""
        return y[0] - 1.3

    stop.terminal = True
    result = solve_ivp(lambda t, y: np.ones_like(y), (0, 1), [1.0], events=stop, method='Radau')
    assert result.status == 1
    assert result.t[-1] == pytest.approx(0.3)


@pytest.fixture
def tidal_grid(monkeypatch):
    """Tabulate a short interval that includes the upper eccentricity limit."""
    from proteus.orbit import hansen

    monkeypatch.setattr(hansen, '_hansen_table', None)
    hansen.init_hansen_table(np.array([0.85, 0.9]), -2, 2)
    return hansen


@pytest.mark.physics_invariant
@pytest.mark.parametrize('first_step', [None, 0.1])
def test_orbit_solver_retries_a_hansen_trial(tidal_grid, first_step):
    """Relaxation towards 0.8995 stays below 0.9 even when a trial crosses it."""
    from proteus.orbit.common import solve_ivp

    samples = []

    def rate(t, y):
        """Check each trial against the coefficient table."""
        samples.append((t, y[0]))
        tidal_grid.get_all_m_hansen(y[0], 2, -2, 2)
        return 100 * (0.8995 - y)

    def advance(step):
        """Use the same RK tolerances for the reference and the large step."""
        return solve_ivp(rate, (0, 0.1), [0.899], first_step=step, rtol=1e-9, atol=1e-12)

    ref = advance(0.001)
    samples.clear()
    result = advance(first_step)
    failed = next(i for i, (_, e) in enumerate(samples) if e > 0.9)
    assert samples[failed + 1][0] == 0
    assert 0 < samples[failed + 2][0] < samples[failed][0]
    assert np.all(result.y[0] <= 0.9)
    assert result.t[-1] == pytest.approx(0.1)
    assert result.y[0, -1] == pytest.approx(ref.y[0, -1], abs=1e-9)
    assert result.y[0, -1] == pytest.approx(0.8995 - 0.0005 * np.exp(-10), abs=1e-9)


@pytest.mark.parametrize('method', ['RK45', 'Radau', 'BDF'])
def test_orbit_solver_stops_on_invalid_initial_eccentricity_or_modes(tidal_grid, method):
    """A smaller trial cannot change the initial state or supply missing harmonics."""
    from proteus.orbit.common import solve_ivp

    calls = []

    def rate(t, y):
        """Request a missing mode only after the first derivative."""
        calls.append(t)
        tidal_grid.get_all_m_hansen(y[0], 2, -2, 2 if t == 0 else 3)
        return -y

    with pytest.raises(tidal_grid.HansenRangeError, match=r'eccentricity 0\.91 .*0\.9\]'):
        solve_ivp(rate, (0, 1), [0.91], method=method)
    assert calls == [0]
    calls.clear()
    with pytest.raises(tidal_grid.HansenRangeError, match='k range'):
        solve_ivp(rate, (0, 1), [0.88], method=method)
    assert len(calls) == 2


def test_orbit_solver_cannot_integrate_past_the_hansen_limit(tidal_grid):
    """The solution e = 0.89 + t crosses the edge at t = 0.01."""
    from proteus.orbit.common import solve_ivp

    starts = []

    def rate(t, y):
        """Increase eccentricity at a constant rate."""
        if t == 0:
            starts.append(y[0])
        tidal_grid.get_all_m_hansen(y[0], 2, -2, 2)
        return np.ones_like(y)

    with pytest.raises(tidal_grid.HansenRangeError, match=r'eccentricity .*0\.9\]'):
        solve_ivp(rate, (0, 0.02), [0.89], first_step=0.02)
    assert 1 < len(starts) <= 10
    np.testing.assert_array_equal(starts, np.full(len(starts), 0.89))


@pytest.mark.parametrize('failures', [8, 9])
def test_orbit_retry_budget(failures):
    """Allow the eighth retry and propagate a failure on that attempt."""
    from proteus.orbit.common import solve_ivp

    starts = []
    rejected = []

    def rate(t, y):
        """Reject the first trial of each attempt at the same initial orbit."""
        if t == 0:
            starts.append(y[0])
        elif len(rejected) < failures:
            rejected.append(t)
            raise HansenEccentricityError
        return np.zeros_like(y)

    try:
        result = solve_ivp(rate, (0, 1), [0.89], first_step=1.0)
    except HansenEccentricityError:
        assert failures == 9
    else:
        assert failures == 8
        assert result.t[-1] == 1
    assert len(rejected) == failures
    assert np.all(np.diff(rejected) < 0)
    assert starts == [0.89] * 9


@pytest.mark.physics_invariant
def test_orbit_retry_respects_max_step(tidal_grid):
    """The initial slope probe can exceed the caller's step limit."""
    from proteus.orbit.common import solve_ivp

    rejected = []
    limit = 1e-4

    def rate(t, y):
        """Relax towards an orbit just below the table edge."""
        if y[0] > 0.9:
            rejected.append(t)
        tidal_grid.get_all_m_hansen(y[0], 2, -2, 2)
        return 1e3 * (0.8995 - y)

    result = solve_ivp(rate, (0, 0.01), [0.899], max_step=limit)
    assert rejected and rejected[0] > 2 * limit
    assert result.t[-1] == pytest.approx(0.01)
    assert np.all(result.y[0] <= 0.9)
    assert np.max(np.diff(result.t)) <= limit * (1 + 1e-12)


def test_orbit_retry_stops_below_time_resolution():
    """The first DOP853 stage is one float above the initial time."""
    from proteus.orbit.common import solve_ivp

    times = []

    def rate(t, y):
        """Reject every trial beyond the accepted orbit."""
        times.append(t)
        if t > 1:
            raise HansenEccentricityError
        return -y

    with pytest.raises(HansenEccentricityError):
        solve_ivp(rate, (1, 2), [0.89], method='DOP853', first_step=np.spacing(1.0))
    assert times == [1, np.nextafter(1.0, 2.0)]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('method', ['Radau', 'LSODA'])
def test_orbit_restart_preserves_solver_options_and_counts(method):
    """A rejected trial contributes to the cost and leaves later steps free to grow."""
    from proteus.orbit.common import solve_ivp

    times = []
    jacobians = []

    def rate(t, y):
        """Reject only the first nonzero trial time."""
        times.append(t)
        if t > 0 and len(times) == 2:
            raise HansenEccentricityError
        return -y

    def jacobian(t, y):
        """Record each request for the supplied derivative."""
        jacobians.append(t)
        return -np.eye(1)

    options = {'jac': jacobian} if method == 'Radau' else {}
    result = solve_ivp(
        rate, (0, 1), [0.89], method=method, first_step=0.01, rtol=1e-8, atol=1e-11, **options
    )
    assert times[0] == times[2] == 0 < times[1]
    assert result.nfev == len(times)
    if method == 'Radau':
        assert result.njev == len(jacobians) >= 2
    assert np.max(np.diff(result.t)) > 0.01
    assert result.y[0, -1] == pytest.approx(0.89 * np.exp(-1), rel=1e-7)


@pytest.mark.physics_invariant
def test_orbit_jacobian_couples_retrograde_spin_and_eccentricity(tidal_grid):
    """Check the column order and the direction of the probe at the lower edge."""
    from proteus.orbit.common import _orbit_jacobian

    def rate(t, y):
        """Use unequal slopes with a nonzero offset in each rate."""
        spin, e = y
        assert e >= 0.85
        tidal_grid.get_all_m_hansen(e, 2, -2, 2)
        return np.array([3.1 * spin + 2 * e, spin - 0.7 * e])

    jac = _orbit_jacobian(rate, 0, np.array([-0.2, 0.85]))
    np.testing.assert_allclose(jac, [[3.1, 2], [1, -0.7]], rtol=1e-7, atol=0)


def test_orbit_jacobian_propagates_missing_harmonics(tidal_grid):
    """A different probe direction cannot supply a missing harmonic."""
    from proteus.orbit.common import _orbit_jacobian

    calls = []

    def rate(t, y):
        """Request a missing mode on any perturbation."""
        calls.append(y[0])
        tidal_grid.get_all_m_hansen(y[0], 2, -2, 2 if len(calls) == 1 else 3)
        return -y

    with pytest.raises(tidal_grid.HansenRangeError, match='k range'):
        _orbit_jacobian(rate, 0, np.array([0.88]))
    assert len(calls) == 2


@pytest.mark.physics_invariant
def test_orbit_jacobian_resolves_synchronous_spin_at_the_hansen_limit(tidal_grid):
    """Resolve the k = 2 torque slope at synchronism and the inward eccentricity slope."""
    from proteus.orbit.common import _orbit_jacobian

    n = 2.0e-7  # mean motion [rad/s]
    scale = 1.0e-4 * n

    def rate(t, y):
        """Return the spin acceleration, eccentricity rate and accumulated change rate."""
        spin, e, change = y
        tidal_grid.get_all_m_hansen(e, 2, -2, 2)
        return np.array([-(n**2) * np.tanh(2 * (spin - n) / scale), n * (0.9 - e), -n * change])

    state = np.array([n, 0.9, 0.0])
    jac = _orbit_jacobian(rate, 0.0, state)
    np.testing.assert_array_equal(state, [n, 0.9, 0.0])
    expected = np.diag([-2 * n**2 / scale, -n, -n])
    np.testing.assert_allclose(jac, expected, rtol=1e-7, atol=0.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('method', ['Radau', 'BDF'])
@pytest.mark.parametrize('first_step', [None, 0.01])
def test_orbit_jacobian_at_hansen_edge(tidal_grid, method, first_step):
    """The eccentricity stays at the upper limit while a second coordinate decays."""
    from proteus.orbit.common import solve_ivp

    samples = []

    def rate(t, y, limit):
        """Couple the second coordinate to a stationary orbit at the edge."""
        tidal_grid.get_all_m_hansen(y[0], 2, -2, 2)
        samples.append((t, y[0]))
        return np.array([limit - y[0], y[0] - y[1]])

    result = solve_ivp(
        rate,
        (0, 1),
        [0.9, 0.4],
        method=method,
        args=(0.9,),
        rtol=1e-9,
        atol=1e-12,
        first_step=first_step,
    )
    assert any(t == 0 and e < 0.9 for t, e in samples)
    np.testing.assert_array_equal(result.y[0], 0.9)
    assert result.y[1, -1] == pytest.approx(0.9 - 0.5 * np.exp(-1), abs=1e-8)

    with pytest.raises(tidal_grid.HansenRangeError, match=r'eccentricity 0\.91 .*0\.9\]'):
        solve_ivp(rate, (0, 1), [0.91, 0.4], method=method, args=(0.9,))


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'method, speed, target', [('RK45', 1000, 0.89999), ('Radau', 10000, 0.899999)]
)
def test_orbit_retry_uses_the_failed_interval(tidal_grid, method, speed, target):
    """Fast relaxation stays inside the grid even if a later trial overshoots."""
    from proteus.orbit.common import solve_ivp

    rejected = []

    def rate(t, y):
        """Relax towards a fixed eccentricity just below the limit."""
        if y[0] > 0.9:
            rejected.append(t)
        tidal_grid.get_all_m_hansen(y[0], 2, -2, 2)
        return speed * (target - y)

    result = solve_ivp(rate, (0, 1), [0.86], method=method, rtol=1e-6, atol=1e-9)
    assert rejected and min(rejected) > 0
    assert result.t[-1] == 1
    assert np.all(result.y[0] <= 0.9)
    assert result.y[0, -1] == pytest.approx(target, abs=1e-8)


@pytest.mark.physics_invariant
def test_radau_recovers_after_a_rejected_orbit_step(tidal_grid):
    """Fast relaxation permits long steps once the eccentricity reaches equilibrium."""
    from proteus.orbit.common import solve_ivp

    samples = []
    target = 0.899999

    def rate(t, y):
        """Count all rate evaluations, including the rejected trials."""
        samples.append((t, y[0]))
        tidal_grid.get_all_m_hansen(y[0], 2, -2, 2)
        return 1e4 * (target - y)

    result = solve_ivp(
        rate, (0, 1), [0.86], method='Radau', rtol=1e-6, atol=1e-9, dense_output=True
    )
    failed = next(i for i, (_, e) in enumerate(samples) if e > 0.9)
    assert result.t[-1] == 1
    assert result.y[0, -1] == pytest.approx(target, abs=1e-8)
    assert len(samples) <= 396  # Twice the cost of the unrestricted relaxation.
    assert samples[failed + 1][0] > 0
    assert np.max(np.diff(result.t)) > 0.1
    times = np.array([0.0, 0.0001, 0.01, 1.0])
    exact = target + (0.86 - target) * np.exp(-1e4 * times)
    np.testing.assert_allclose(result.sol(times)[0], exact, rtol=1e-6)


@pytest.mark.physics_invariant
def test_radau_retries_an_error_estimate_at_the_start_time(tidal_grid):
    """An inward Gaussian pulse keeps the exact orbit below the upper limit."""
    from math import erf, exp, pi, sqrt

    from proteus.orbit.common import solve_ivp

    tidal_grid.init_hansen_table(np.array([0.0, 0.9]), -2, 2, force=True)

    def rate(t, y):
        """Apply a pulse centred at 0.02 s with a width of 0.005 s."""
        tidal_grid.get_all_m_hansen(y[0], 2, -2, 2)
        return np.array([-20 * exp(-(((t - 0.02) / 0.005) ** 2))])

    result = solve_ivp(
        rate,
        (0, 0.5),
        [0.9],
        method='Radau',
        first_step=0.25,
        max_step=0.25,
        rtol=1e-6,
        atol=1e-9,
    )
    exact = 0.9 - 0.05 * sqrt(pi) * (1 + erf(4))
    assert result.y[0, -1] == pytest.approx(exact, rel=1e-6)
    assert np.max(np.diff(result.t)) <= 0.25


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'first,second,budget', [('Radau', 'LSODA', 180), ('LSODA', 'Radau', 70)]
)
def test_orbit_rate_budget_restarts_state_and_heat(
    tidal_grid, monkeypatch, caplog, first, second, budget
):
    """Compare a repeated trial with the unrestricted second method, including dissipated heat."""
    from proteus.orbit import common

    calls = []

    def rate(t, y):
        """Relax towards a prescribed eccentricity and integrate a power proportional to e squared."""
        calls.append((t, y.copy()))
        e = y[0]
        tidal_grid.get_all_m_hansen(e, 2, -2, 2)
        if first == 'Radau':
            slope = 1e4 * (0.899999 - e)
        else:
            slope = 0.02 * t + 1e6 * (0.86 + 0.01 * t * t - e)
        return np.array([slope, e**2])

    options = dict(rtol=1e-6, atol=1e-9)
    start = np.array([0.86, 0.0])
    reference = common.solve_ivp(rate, (0, 1), start.copy(), second, **options)
    count = len(calls)
    calls.clear()
    monkeypatch.setattr(common, '_MAX_RATE_CALLS', budget)
    with (
        caplog.at_level(logging.WARNING, logger=common.log.name),
        patch.object(common, '_integrate_orbit', wraps=common._integrate_orbit) as integrate,
    ):
        result = common.solve_ivp(rate, (0, 1), start, first, model='ps1d', **options)
    assert [call.kwargs.get('model') for call in integrate.call_args_list] == ['ps1d', 'ps1d']
    assert len(calls) == budget + count
    assert calls[budget][0] == 0
    np.testing.assert_array_equal(calls[budget][1], [0.86, 0.0])
    np.testing.assert_array_equal(result.t, reference.t)
    np.testing.assert_array_equal(result.y, reference.y)
    assert result.y[1, -1] > 0
    switches = [s for s in caplog.messages if 'ps1d' in s]
    assert len(switches) == 1
    assert all(s in switches[0] for s in [first, second, str(budget), '(0, 1)'])


@pytest.mark.parametrize('method', ['Radau', 'LSODA'])
def test_orbit_rate_budget_rejects_only_after_both_methods(monkeypatch, method):
    """Each solver gets the full allowance, including probes at the initial state."""
    from proteus.orbit import common

    calls = []

    def rate(t, y):
        """Count calls outside SciPy's nfev, including its numerical Jacobian."""
        calls.append(t)
        return -y

    monkeypatch.setattr(common, '_MAX_RATE_CALLS', 4)
    with pytest.raises(FloatingPointError, match='rate'):
        common.solve_ivp(rate, (0, 1), [1.0], method)
    assert len(calls) == 8
    assert calls[0] == calls[4] == 0
    result = common.solve_ivp(rate, (0, 1), [1.0], 'BDF', rtol=1.0e-7)
    assert result.y[0, -1] == pytest.approx(np.exp(-1), abs=1.0e-5)


def test_rate_budget_counts_restarts_at_hansen_edge(monkeypatch, tidal_grid):
    """A rejected Jacobian probe and its retries draw from the same allowance."""
    from proteus.orbit import common

    calls = []

    def rate(t, y):
        """Hold the orbit at the upper node."""
        calls.append(y[0])
        tidal_grid.get_all_m_hansen(y[0], 2, -2, 2)
        return 1e4 * (0.9 - y)

    monkeypatch.setattr(common, '_MAX_RATE_CALLS', 3)
    with pytest.raises(FloatingPointError):
        common.solve_ivp(rate, (0, 1), [0.9], 'Radau', rtol=1e-6, atol=1e-9)
    assert max(calls[:3]) > 0.9
    assert len(calls) == 6
    with pytest.raises(HansenEccentricityError):
        common.solve_ivp(rate, (0, 1), [0.91], 'Radau')
    assert len(calls) == 7


def test_rate_budget_rejection_halves_the_trial(monkeypatch):
    """Only accepted half steps contribute to the elapsed time."""
    from proteus.orbit import common

    attempts = []

    def step(row, dt, elapsed):
        """Make the long trial exceed both limits with a stiff decay."""
        attempts.append((dt, elapsed))
        result = common.solve_ivp(
            lambda t, y: -1e4 * y if dt > 0.5 else np.ones_like(y),
            (0, dt),
            [row['x']],
            method='LSODA',
            rtol=1e-6,
            atol=1e-9,
        )
        row['x'] = result.y[0, -1]

    monkeypatch.setattr(common, '_MAX_RATE_CALLS', 20)
    row = {'Time': 10.0, 'x': 1.0}
    _try_one_year(row, step)
    assert attempts == [(1, 0), (0.5, 0), (0.5, 0.5)]
    assert row['x'] == pytest.approx(2)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('boundary', ['response', 'grid'])
def test_lsoda_stiff_jacobian_at_boundary(tidal_grid, boundary):
    """The fast variable relaxes while the orbit stays on the upper boundary."""
    from proteus.orbit.common import solve_ivp

    samples = []

    def rate(t, y):
        """Keep the eccentricity fixed and relax the second coordinate."""
        samples.append(y[0])
        if boundary == 'response' and y[0] > 0.9:
            raise tidal_grid.HansenResponseError('missing harmonic')
        tidal_grid.get_all_m_hansen(y[0], 2, -2, 2)
        return np.array([0.0, 1e5 * (y[0] - y[1])])

    sol = solve_ivp(rate, (0, 1), [0.9, 0.4], method='LSODA', rtol=1.0e-7, atol=1.0e-10)
    assert min(samples) < 0.9 < max(samples)
    np.testing.assert_allclose(sol.y[:, -1], [0.9, 0.9], atol=1.0e-9, rtol=0.0)


def test_response_required_at_lower_grid_node(tidal_grid):
    """The caller can widen the response when only the outward probe lies on the grid."""
    from proteus.orbit.common import solve_ivp

    probes = []

    def rate(t, y):
        """Bound the table below the start and the response above it."""
        probes.append(y[0])
        if y[0] > 0.91:
            raise tidal_grid.HansenResponseError('missing harmonic')
        if y[0] < 0.91:
            raise tidal_grid.HansenEccentricityError('below grid')
        return np.zeros_like(y)

    with pytest.raises(tidal_grid.HansenResponseError, match='missing harmonic'):
        solve_ivp(rate, (0, 1), [0.91], method='Radau')
    assert min(probes) < 0.91 < max(probes)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('angle', [0.0, 1e-12, -1e-12])
def test_orbit_jacobian_at_zero_angle(angle):
    """Resolve small changes in eccentricity and evection angle against a nonzero offset."""
    from proteus.orbit.common import _orbit_jacobian

    def rate(t, y):
        """Return rates with independent eccentricity and angle derivatives."""
        return np.array([1.0 + 0.2 * y[3], 1.0 + 0.2 * y[4], 0.0, -y[3], -y[4]])

    state = np.array([2e-7, 2e-7, 4e8, abs(angle), angle])
    jac = _orbit_jacobian(rate, 0, state, atol=1e-9, model='ps1d_evec')
    np.testing.assert_array_equal(state, [2e-7, 2e-7, 4e8, abs(angle), angle])
    expected = np.vstack([0.2 * np.eye(2), np.zeros(2), -np.eye(2)])
    np.testing.assert_allclose(jac[:, 3:], expected, rtol=1e-7, atol=0)


def test_orbit_jacobian_uses_spin_tolerance():
    """A zero spin uses its tolerance. Without a model, all zeros use unit scale."""
    from proteus.orbit.common import _orbit_jacobian

    probes = []

    def rate(t, y):
        """Record both spin probes in radians per second."""
        probes.append(y.copy())
        return -y

    atol = np.array([1e-9, 1e-10, 1e-6, 1e-9, 1e-9])
    jac = _orbit_jacobian(rate, 0, np.zeros(5), atol=atol, model='ps1d_evec')
    root_eps = np.sqrt(np.finfo(float).eps)
    steps = np.diag(probes[1:]) / root_eps
    np.testing.assert_allclose(steps, [1e-9, 1e-10, 1e-6, 1, 1], rtol=1e-12, atol=0)
    np.testing.assert_array_equal(jac, -np.eye(5))

    probes.clear()
    _orbit_jacobian(rate, 0, np.zeros(5), atol=atol)
    np.testing.assert_array_equal(np.diag(probes[1:]), np.full(5, root_eps))


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'model,unit_scale',
    [('sp0d', (1,)), ('sp1d', (2,)), ('ps0d', ()), ('ps1d', (3,)), ('ps1d_evec', (3, 4))],
)
def test_circular_orbit_probe_scales(monkeypatch, model, unit_scale):
    """Only eccentricity and evection angle need unit probes in a circular orbit."""
    from proteus.orbit import common, hansen, orbit, satellite

    monkeypatch.setattr(hansen, '_hansen_table', None)
    hansen.init_hansen_table(np.array([0.0, 0.1]), -2, 2)
    row = dict(
        M_star=1.989e30,
        R_star=6.96e8,
        M_int=5.972e24,
        R_int=6.371e6,
        M_sat=7.34e22,
        R_sat=1.737e6,
        C_int=8e37,
        C_sat=9e34,
        axial_period=86400.0,
        axial_period_sat=2.36e6,
        semimajorax=1.5e11,
        semimajorax_sat=3.844e8,
        eccentricity=0.0,
        eccentricity_sat=0.0,
        evection_angle=0.0,
        Time=0.0,
        plan_sat_am=0.0,
        Imk2=0.0,
        F_tidal=0.0,
    )
    config = SimpleNamespace(orbit=SimpleNamespace(solver=OrbitSolver()))
    tides = Tides_t()
    for primary, other in [
        ('planet', 'star'),
        ('planet', 'satellite'),
        ('satellite', 'planet'),
    ]:
        entry = tides.add(primary, other)
        entry.nmk = np.array([[2, 0, 0], [2, 2, 2]])
        entry.LNk = np.zeros(2, dtype=complex)
    evolve = getattr(orbit if model.startswith('sp') else satellite, model)
    args = () if model.endswith('0d') else (tides,)
    with patch.object(common, '_integrate_orbit', wraps=common._integrate_orbit) as integrate:
        evolve(row, *args, dt=1e-7, config=config)
    call = integrate.call_args
    assert call.kwargs.get('model') == model
    state = np.array(call.args[2])
    np.testing.assert_array_equal(state[list(unit_scale)], 0)
    probes = []

    def rate(t, y):
        """Record each perturbed orbit."""
        probes.append(y.copy())
        return -y

    common._orbit_jacobian(rate, 0, state, model=model, atol=1e-9)
    steps = np.diag(np.array(probes[1:]) - state) / np.sqrt(np.finfo(float).eps)
    expected = np.where(state == 0, 1e-9, abs(state))
    expected[list(unit_scale)] = 1
    np.testing.assert_allclose(steps, expected, rtol=1e-7, atol=0)


@pytest.mark.physics_invariant
def test_radau_budget_for_a_long_stationary_orbit():
    """Radau can take 8192 short steps without a switch to LSODA."""
    from proteus.orbit import common

    step = 2**-13
    with patch.object(common, '_integrate_orbit', wraps=common._integrate_orbit) as integrate:
        result = common.solve_ivp(
            lambda t, y: np.zeros_like(y),
            (0, 1),
            [0.5],
            'Radau',
            first_step=step,
            max_step=step,
        )
    assert [call.args[3] for call in integrate.call_args_list] == ['Radau']
    np.testing.assert_array_equal(result.y[0], np.full(result.t.size, 0.5))


@pytest.mark.physics_invariant
def test_star_response_retry_uses_the_planet_period(monkeypatch):
    """A missing harmonic refreshes the star response at the accepted planet orbit.

    The refresh sees the Kepler period of the accepted planet orbit, not the
    stale period of the row or a satellite period, and the widest harmonic range.
    """
    from proteus.orbit import hansen, wrapper
    from proteus.orbit.common import advance_with_response
    from proteus.utils.constants import AU, M_earth, M_sun, const_G

    monkeypatch.setattr(hansen, '_k_range_table', None)
    monkeypatch.setattr(hansen, '_hansen_table', None)
    hansen.init_k_range_table(np.array([0.91, 0.95]))
    # a = 0.05 AU and 0.1 M_sun separate a**1.5 from a and the stale period of 1 s.
    start = dict(
        semimajorax=0.05 * AU,
        eccentricity=0.92,
        M_star=0.1 * M_sun,
        M_planet=M_earth,
        orbital_period=1.0,
    )
    row, original, dt = dict(start), dict(start), 0.5
    config = cast(
        Any,
        SimpleNamespace(orbit=SimpleNamespace(obliqua=SimpleNamespace(k_min=-10, k_max=12))),
    )
    refreshes, trials = [], []

    def refresh(accepted, cfg, dirs, tides, interior):
        """Record the period and harmonics sent to Obliqua."""
        options = cfg.orbit.obliqua
        refreshes.append((accepted['orbital_period'], options.k_min, options.k_max))

    def solve(trial, tides, dt, cfg):
        """Fail the first trial on a missing harmonic, then damp e by 0.01."""
        trials.append(dt)
        if len(trials) == 1:
            raise hansen.HansenResponseError('Missing harmonic')
        trial['eccentricity'] -= 0.01

    monkeypatch.setattr(wrapper, '_update_tides', refresh)
    advance_with_response(solve, 'star', start, row, Tides_t(), dt, config, {}, None)
    period = 2 * np.pi * np.sqrt((0.05 * AU) ** 3 / (const_G * (0.1 * M_sun + M_earth)))
    assert len(refreshes) == 1 and trials == [dt, dt]
    assert refreshes[0][0] == pytest.approx(period, rel=1e-12)
    assert abs(refreshes[0][0] - 1.0) > 1e5  # the stale period would pass unchanged
    low, high = hansen.kmin_kmax_for_e(0.95)
    assert refreshes[0][1:] == (min(low, -10), max(high, 12))
    assert row['eccentricity'] == pytest.approx(0.91, abs=1e-14)
    assert start == original
    assert (config.orbit.obliqua.k_min, config.orbit.obliqua.k_max) == (-10, 12)
