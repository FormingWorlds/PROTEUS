# Common tides model functions
from __future__ import annotations

import logging
from collections import ChainMap
from copy import copy
from dataclasses import dataclass, field
from typing import Any, List, Optional

import netCDF4 as nc
import numpy as np
from numpy.typing import NDArray
from scipy import integrate

from proteus.config import Config
from proteus.interior_energetics.common import Interior_t, get_C_planet
from proteus.orbit.hansen import (
    HansenEccentricityError,
    HansenResponseError,
    kmin_kmax_for_e,
    response_bounds,
)
from proteus.utils.helper import UpdateStatusfile

log = logging.getLogger('fwl.' + __name__)


@dataclass
class TidalInteraction:
    """Tides interaction between a primary and a perturber.
    This class stores the tidal mode information for a specific interaction
    between a primary and a perturber. It contains the tidal modes (n, m, k),
    the forcing frequencies (sigma), and the complex Love numbers (LNk).
    """

    primary: Any
    perturber: Any

    nmk: Optional[NDArray[np.int_]] = None
    sigma: Optional[NDArray[np.floating]] = None
    LNk: Optional[NDArray[np.complexfloating]] = None


@dataclass
class Tides_t:
    """Registry of tidal interactions (mode, forcing frequency, Love number)
    keyed by (primary, perturber), plus controller-only bookkeeping with no
    physical meaning of its own (adaptive step size, evection-band
    hysteresis state, fine-CSV write cursors). See "Adaptive substep
    controller" and "The three clocks" in docs/Explanations/orbit.md for what
    each of these fields feeds into.
    """

    interactions: List[TidalInteraction] = field(default_factory=list)
    dt_yr: Optional[float] = None
    fine_csv_last_t_yr: Optional[float] = None
    fine_csv_next_target_yr: Optional[float] = None
    resonance_state: dict = field(default_factory=dict)
    evection_ecc_history: List[tuple] = field(default_factory=list)
    evection_zone_active: bool = False
    evection_cooldown_remaining: int = 0
    needs_response: bool = False
    short_response_warned: bool = False

    def add(self, primary, perturber):
        """Add a new tidal interaction between the primary and the perturber.
        If an interaction already exists, it will be returned instead of creating a new one.
        """
        try:
            return self.get(primary, perturber)
        except KeyError:
            interaction = TidalInteraction(primary, perturber)
            self.interactions.append(interaction)
            return interaction

    def get(self, primary, perturber):
        """Get the tidal interaction between the primary and the perturber.
        If no such interaction exists, a KeyError is raised.
        """
        for interaction in self.interactions:
            if interaction.primary == primary and interaction.perturber == perturber:
                return interaction
        raise KeyError(f'No tidal interaction: {primary} <- {perturber}')

    def add_from_file(self, primary, perturber, file_path: str):
        """Add a new tidal interaction between the primary and the perturber,
        loading the tidal mode information from a NetCDF file.
        """
        interaction = self.add(primary, perturber)

        with nc.Dataset(file_path, 'r') as ds:
            n = ds.variables['n'][:]
            m = ds.variables['m'][:]
            k = ds.variables['k'][:]

            interaction.nmk = np.column_stack([n, m, k]).astype(int)
            interaction.sigma = ds.variables['sigma'][:]
            interaction.LNk = ds.variables['LNk_real'][:] + 1j * ds.variables['LNk_imag'][:]

        return interaction


def kmin_kmax_for_m0_mirror(nmk: NDArray[np.int_]) -> tuple[int, int]:
    """(kmin, kmax) spanning the raw supplied k range PLUS the negative-k
    mirror the m=0 branch needs.
    """
    kmin = int(np.min(nmk[:, 2]))
    kmax = int(np.max(nmk[:, 2]))
    m0_k = nmk[nmk[:, 1] == 0, 2]
    if len(m0_k) > 0:
        kmin = min(kmin, -int(np.max(m0_k)))
    return kmin, kmax


def _orbit_jacobian(fun, t, y, *params, atol=1e-6, model='orbit'):
    """Estimate rate derivatives on the side covered by the grid and the tidal response."""
    base = np.asarray(fun(t, y, *params))
    jac = np.empty((y.size, y.size))
    # A probe based on atol can span the resonance of a slow, nonzero spin.
    scale = np.where(y == 0, atol, np.abs(y))
    # Eccentricity and evection angle need a unit scale near zero to
    # resolve small rate differences against a nonzero offset.
    dimensionless = {
        'sp0d': (1,),
        'sp1d': (2,),
        'ps0d': (),
        'ps1d': (3,),
        'ps1d_evec': (3, 4),
    }
    for j in dimensionless.get(model, np.flatnonzero(y == 0)):
        if j < y.size:
            scale[j] = max(scale[j], 1.0)
    for j, step in enumerate(np.sqrt(np.finfo(float).eps) * scale):
        probe = y.copy()
        probe[j] += step
        try:
            rate = fun(t, probe, *params)
        except (HansenEccentricityError, HansenResponseError) as outside:
            probe[j] = y[j] - step
            try:
                rate = fun(t, probe, *params)
            except HansenEccentricityError:
                # The positive probe can require more modes at the lowest grid node.
                raise outside from None
        jac[:, j] = (rate - base) / (probe[j] - y[j])
    return jac


_MAX_RATE_CALLS = 250_000


class _RateLimit(FloatingPointError):
    """One orbit solver exhausted its allowance for this trial."""


def _integrate_orbit(fun, t_span, y0, method='RK45', *args, model='orbit', **kwargs):
    """Retry a trial outside the Hansen grid from the last accepted orbit."""
    if method not in ('RK23', 'RK45', 'DOP853', 'Radau', 'BDF', 'LSODA'):
        return integrate.solve_ivp(fun, t_span, y0, method, *args, **kwargs)
    solver = getattr(integrate, method)

    class OrbitStep(solver):
        """Return to the caller's step limit as the orbit moves past a rejected trial."""

        def __init__(self, rhs, t0, state, bound, **options):
            """Retain the rates and options after SciPy binds the extra arguments."""
            self._calls = 0
            self._raw_rate = rhs
            self._rhs = self._counted_rate if method in ('Radau', 'LSODA') else rhs
            self._options = options
            self._bound = bound
            self._retries = 0
            self.nfev = self.njev = self.nlu = 0
            self._max_step = options.get('max_step', np.inf)
            self._advance(t0, state, initial=True)

        def _counted_rate(self, t, y):
            """Count all rate evaluations, including Jacobian probes and grid retries."""
            if self._calls >= _MAX_RATE_CALLS:
                raise _RateLimit(f'{method} exhausted {self._calls} rate evaluations')
            self._calls += 1
            return self._raw_rate(t, y)

        def _rate(self, t, y):
            """Record the trial interval, including probes of the initial slope."""
            if t != self._start:
                self._interval = abs(t - self._start)
            value = self._rhs(t, y)
            self._valid_start = True
            return value

        def _jacobian(self, t, y):
            """Use inward differences where a perturbation exceeds the table."""
            return _orbit_jacobian(
                self._rhs, t, y, atol=self._options.get('atol', 1e-6), model=model
            )

        def step(self):
            """Save the accepted orbit before the solver changes its internal state."""
            message = self._advance(self.t, self.y.copy(), initial=False)
            if self._retries and solver is not integrate.LSODA:
                self._hold -= 1
                if self._hold <= 0:
                    self.max_step = min(self._max_step, 2 * self.max_step)
            return message

        def _restart(self, t, y):
            """Retain the evaluation counts across a restart at the accepted state."""
            nfev, njev, nlu = self.nfev, self.njev, self.nlu
            self._valid_start = False
            try:
                super().__init__(self._rate, t, y, self._bound, **self._options)
            finally:
                self.nfev += nfev
                self.njev += njev
                self.nlu += nlu

        def _advance(self, t, y, initial):
            """Rebuild the solver history only when a trial leaves the grid."""
            self._start = t
            restart = initial
            while True:
                self._interval = 0
                try:
                    if restart:
                        self._restart(t, y)
                    if initial:
                        return
                    return super().step()
                except (HansenEccentricityError, HansenResponseError) as exc:
                    if not self._valid_start:
                        raise
                    if (
                        solver in (integrate.Radau, integrate.BDF, integrate.LSODA)
                        and self._options.get('jac') is None
                    ):
                        self._options['jac'] = self._jacobian
                        if not self._interval or isinstance(exc, HansenResponseError):
                            restart = True
                            continue
                    if isinstance(exc, HansenResponseError):
                        raise
                    if not self._interval or self._retries == 8:
                        raise
                    first = min(self._interval / 2, self._max_step, abs(self._bound - t))
                    if first == 0 or t + self.direction * first == t:
                        raise
                    self._options['first_step'] = first
                    # Repeated overshoots need more small steps before growth resumes.
                    # LSODA controls subsequent steps inside its Fortran integrator.
                    if solver is not integrate.LSODA:
                        self._options['max_step'] = first
                        self._hold = 2**self._retries
                    self._retries += 1
                    restart = True

    return integrate.solve_ivp(fun, t_span, y0, OrbitStep, *args, **kwargs)


def solve_ivp(fun, t_span, y0, method='RK45', *args, model='orbit', **kwargs):
    """Retry a slow orbit trial once with the other stiff solver from the same state."""
    try:
        try:
            sol = _integrate_orbit(fun, t_span, y0, method, *args, model=model, **kwargs)
        except _RateLimit as exc:
            alternate = 'LSODA' if method == 'Radau' else 'Radau'
            log.warning('%s over %s s, %s. Retry with %s.', model, t_span, exc, alternate)
            sol = _integrate_orbit(fun, t_span, y0, alternate, *args, model=model, **kwargs)
    except ValueError as exc:
        if str(exc) not in (
            'All components of the initial state `y0` must be finite.',
            'array must not contain infs or NaNs',
        ):
            raise
        raise FloatingPointError(str(exc)) from exc
    if not sol.success:
        raise FloatingPointError(sol.message)
    return sol


def advance_with_response(
    solve, perturber, start, row, tides, dt, config, dirs, interior, *args, **kwargs
):
    """Retry once from the accepted orbit if a trial exceeds the tidal response.

    Obliqua recomputes the response at the last accepted orbit for the
    harmonics required at the upper eccentricity bound. It retains any wider
    integer bounds in ``k_min`` and ``k_max``. ``perturber`` ('star' or 'satellite')
    names the orbit whose period sets the forcing. The time step is in years.
    """
    try:
        return solve(row, tides, dt, config, *args, **kwargs)
    except HansenResponseError:
        from proteus.orbit.wrapper import _update_tides, update_period, update_period_sat

        wide = copy(config)
        wide.orbit = copy(config.orbit)
        options = wide.orbit.obliqua = copy(config.orbit.obliqua)
        low, high = kmin_kmax_for_e(response_bounds()[1])
        options.k_min = min(low, options.k_min) if isinstance(options.k_min, int) else low
        options.k_max = max(high, options.k_max) if isinstance(options.k_max, int) else high
        accepted = start.copy()
        if perturber == 'satellite':
            update_period_sat(accepted)
        else:
            update_period(accepted)
        _update_tides(accepted, wide, dirs, tides, copy(interior))
    return solve(row, tides, dt, config, *args, **kwargs)


def run_adaptive_orbit_substeps(
    hf_row: dict,
    config: Config,
    dirs: dict,
    tides_o: Tides_t,
    interior_o: Interior_t,
    model: str,
    step_fn,
    state_is_valid_fn,
    rel_change_fn,
    rel_change_limits: dict,
    needs_c_planet: bool,
    on_accept_fn=None,
    log_label: str = 'run_adaptive_orbit_substeps',
):
    """Advance an orbital-evolution model by `interior_o.dt` yr using an
    adaptive accept/reject substep controller, shared by sp1d/ps0d/ps1d/
    ps1d_evec. Each call site supplies the model-specific ODE step, state-validity
    check, and relative-change metrics as callables; this function owns the
    substep loop, the angular-momentum-conserving `C_int` ramp, and the
    persistence of the step-size state across calls. See "Adaptive substep
    controller" in docs/Explanations/orbit.md for the physical and
    numerical rationale (why C_int is ramped rather than jumped, and why
    attempts are staged in a `ChainMap` overlay rather than mutating
    `hf_row` directly).

    Parameters
    ----------
    hf_row : dict
        Runtime state; mutated only once a substep is accepted.
    config : Config
        Reads `config.orbit.solver` for every tolerance/controller knob.
    dirs : dict
        Directory paths, used only for logging and error messages.
    tides_o : Tides_t
        `tides_o.dt_yr` carries the controller's step-size state across
        calls (one call per PROTEUS main-loop iteration).
    interior_o : Interior_t
        `interior_o.dt` is the total elapsed time to advance by, in years.
    model : str
        Name of the active model, used only for log messages.
    step_fn : callable(attempt, dt_yr, t_elapsed_yr) -> Any
        Advances `attempt` in place by `dt_yr`. May return arbitrary
        "extra" data, forwarded to `on_accept_fn` only if the substep is
        accepted.
    state_is_valid_fn : callable(attempt) -> bool
        Whether the state `step_fn` produced is physical; False or a numerical
        failure rejects the trial. Other exceptions stop the integration.
    rel_change_fn : callable(attempt, hf_row) -> dict[str, float]
        Named relative-change metrics; keys must match `rel_change_limits`.
    rel_change_limits : dict[str, float]
        Maximum tolerated value per key; exceeding any rejects the substep.
        Growth only occurs once every value is below 30% of its limit.
    needs_c_planet : bool
        Whether this model reads `hf_row['C_int']`; if True, `C_int` is
        ramped from its call-start value to a freshly computed target
        across the substep loop, with `axial_period` rescaled at each
        accepted substep to conserve `C_int * Omega_p`.
    on_accept_fn : callable(hf_row, extra) -> None, optional
        Called once a substep is confirmed accepted, for side effects that
        must not run on a rejected trial (e.g. ps1d_evec's fine-CSV write).
    log_label : str, optional
        Prefix for log messages, to distinguish the two call sites.
    """
    solver = config.orbit.solver

    # Specify the initial timestep size
    dt_yr = tides_o.dt_yr if tides_o.dt_yr is not None else solver.dt0_yr

    # Setup the solver clock timescales
    t_total_yr = interior_o.dt
    dt_max = solver.dt_max_yr if solver.dt_max_yr is not None else t_total_yr
    dt_yr = min(dt_yr, t_total_yr) if t_total_yr > 0 else dt_yr

    # Accumulators
    t_elapsed = 0.0
    n_steps = 0
    n_rejected = 0

    # Cumulative drift cap: only ps0d needs it.
    enable_cumulative_cap = model == 'ps0d'
    call_start_snapshot = dict(hf_row) if enable_cumulative_cap else None

    log.debug(
        '%s: ENTER model=%s Time=%.6e yr t_total_yr=%.6e dt_yr_start=%.3e',
        log_label,
        model,
        float(hf_row['Time']),
        t_total_yr,
        dt_yr,
    )

    # Refresh the planet's moment-of-inertia coefficient from the current
    # interior state. The resulting jump (if any) is smoothed across the
    # substep loop below rather than applied here -- see "Smoothing the
    # structural C_planet update" in this function's own docstring.
    C_p_call_start = None
    C_p_call_target = None
    ramp_c_planet = False

    def _rescale_c_planet_to(row, target_c_p):
        """Move row['C_int'] to target_c_p, rescaling axial_period to
        conserve C_int*Omega_p (a no-op on the rescale if there is no
        valid prior C_int/axial_period to conserve against)."""
        c_p_before = row.get('C_int')
        if (
            c_p_before is not None
            and np.isfinite(c_p_before)
            and c_p_before > 0
            and np.isfinite(target_c_p)
            and target_c_p != 0
        ):
            omega_p_before = 2 * np.pi / float(row['axial_period'])
            row['axial_period'] = 2 * np.pi / (omega_p_before * c_p_before / target_c_p)
        row['C_int'] = target_c_p

    if needs_c_planet:
        C_p_call_start = hf_row.get('C_int')

        try:
            get_C_planet(hf_row, config, interior_o)
            C_p_call_target = hf_row['C_int']

            if not np.isfinite(C_p_call_target) or C_p_call_target == 0:
                log.error(
                    '%s: get_C_planet produced C_p_new=%r (C_p_old=%r) at '
                    'Time=%.6e yr -- structural update will be skipped',
                    log_label,
                    C_p_call_target,
                    C_p_call_start,
                    float(hf_row['Time']),
                )

            ramp_c_planet = (
                C_p_call_start is not None
                and np.isfinite(C_p_call_start)
                and C_p_call_start > 0
                and np.isfinite(C_p_call_target)
                and C_p_call_target != 0
                and t_total_yr > 0
            )
            if not ramp_c_planet:
                # No prior value to ramp from (bootstrap), a degenerate
                # get_C_planet result (logged above), or a zero-length
                # call (no substeps will run to do the ramping): apply
                # the full jump immediately, same as the un-smoothed
                # behaviour in all three cases.
                _rescale_c_planet_to(hf_row, C_p_call_target)
            else:
                # Restore the call-start value so the substep loop below
                # ramps toward the target instead of landing on it in
                # one jump.
                hf_row['C_int'] = C_p_call_start
        except Exception as err:
            log.error(
                '%s: C_planet update RAISED at Time=%.6e yr (C_p_old=%r, model=%s); re-raising',
                log_label,
                float(hf_row['Time']),
                C_p_call_start,
                model,
                exc_info=True,
            )
            UpdateStatusfile(dirs, 26)
            raise RuntimeError(
                f'C_planet update failed for {log_label} at Time={float(hf_row["Time"]):.6e} yr '
                f'(model={model}, C_p_old={C_p_call_start!r})'
            ) from err

    # Initialize exit_reason to None.
    exit_reason = None

    # Loop until the requested total time has been advanced, or until the
    # maximum number of substeps has been reached.
    while t_elapsed < t_total_yr and n_steps < solver.max_substeps:
        dt_yr = min(dt_yr, t_total_yr - t_elapsed)

        # Stage this substep's tentative changes in an overlay rather than
        # mutating hf_row directly, so a rejected attempt costs nothing to
        # discard (docs/Explanations/orbit.md, "Adaptive substep controller").
        attempt = ChainMap({}, hf_row)

        try:
            with np.errstate(all='ignore'):
                # If ramping C_planet, compute the linearly-interpolated target for
                # this substep and rescale the planet's spin to conserve AM.
                if ramp_c_planet:
                    frac = min(1.0, (t_elapsed + dt_yr) / t_total_yr)
                    target_this_substep = (
                        C_p_call_start + (C_p_call_target - C_p_call_start) * frac
                    )
                    _rescale_c_planet_to(attempt, target_this_substep)

                # Run the model's ODE step for this substep, and check whether the
                # resulting state is physically valid. Extra data returned by the step
                # function is only forwarded to on_accept_fn if the substep is accepted.
                extra = step_fn(attempt, dt_yr, t_elapsed)

            # Check whether the resulting state is physically valid. If not, discard
            # this attempt (hf_row was never touched) and shrink the timestep.
            ok = state_is_valid_fn(attempt)
            if not ok:
                bad_fields = {
                    k: v
                    for k, v in attempt.items()
                    if isinstance(v, (int, float)) and not np.isfinite(v)
                }
                log.warning(
                    '%s: state_is_valid_fn rejected the state at '
                    't_elapsed=%.6e/%.6e yr, dt_yr=%.3e; non-finite fields=%r',
                    log_label,
                    t_elapsed,
                    t_total_yr,
                    dt_yr,
                    bad_fields,
                )
        except (FloatingPointError, OverflowError, ZeroDivisionError, np.linalg.LinAlgError):
            log.warning(
                '%s: substep raised (model=%s, dt_yr=%.3e, t_elapsed=%.6e/%.6e yr)',
                log_label,
                model,
                dt_yr,
                t_elapsed,
                t_total_yr,
                exc_info=True,
            )
            ok = False
            extra = None
        except Exception as exc:
            log.error(
                '%s: cannot advance %s at t=%.6e yr: %s', log_label, model, t_elapsed, exc
            )
            raise

        # Check the tracked quantities' relative change against their limits.
        rel_changes = {}
        if ok:
            rel_changes = rel_change_fn(attempt, hf_row)
            tripped = [
                f'{key}={value:.4g}>{rel_change_limits[key]:.4g}'
                for key, value in rel_changes.items()
                if value > rel_change_limits[key]
            ]
            if tripped:
                ok = False
                log.debug(
                    '%s: reject at t_elapsed=%.6e yr, dt_yr=%.3e -- tripped: %s',
                    log_label,
                    t_elapsed,
                    dt_yr,
                    ', '.join(tripped),
                )

        # If current step gets rejected, discard the attempt and retry with a
        # smaller dt_yr; hf_row was never mutated, so there is nothing to restore.
        if not ok:
            dt_yr *= solver.shrink
            n_rejected += 1

            if dt_yr < 1e-10:
                exit_reason = 'internal step size collapsed to zero'
                log.warning(
                    '%s: internal step size collapsed to zero at t=%.3e yr of a '
                    '%.3e yr requested call; stopping early (n_steps=%d, '
                    'n_rejected=%d, last rel_changes=%r)',
                    log_label,
                    t_elapsed,
                    t_total_yr,
                    n_steps,
                    n_rejected,
                    rel_changes,
                )
                break
            continue

        # This substep is now confirmed ACCEPTED. Merge only the keys this
        # attempt actually wrote into the real hf_row, then run any side
        # effect gated on genuine acceptance.
        hf_row.update(attempt.maps[0])

        if on_accept_fn is not None:
            on_accept_fn(hf_row, extra)

        # Update the elapsed time and step count, and log progress every 5000 accepted steps.
        t_elapsed += dt_yr
        n_steps += 1

        if n_steps % 5000 == 0:
            log.debug(
                '%s: progress t_elapsed=%.6e/%.6e yr n_steps=%d n_rejected=%d dt_yr=%.3e',
                log_label,
                t_elapsed,
                t_total_yr,
                n_steps,
                n_rejected,
                dt_yr,
            )

        # Cumulative drift cap.
        if enable_cumulative_cap:
            cumulative_changes = rel_change_fn(hf_row, call_start_snapshot)
            cumulative_tripped = [
                f'{key}={value:.4g}>{rel_change_limits[key]:.4g}'
                for key, value in cumulative_changes.items()
                if value > rel_change_limits[key]
            ]
            if cumulative_tripped:
                exit_reason = 'cumulative drift cap reached'
                log.debug(
                    '%s: cumulative drift cap reached at t_elapsed=%.6e/%.6e yr '
                    '(n_steps=%d) -- tripped: %s. Stopping so the tidal forcing '
                    'can be refreshed before advancing further.',
                    log_label,
                    t_elapsed,
                    t_total_yr,
                    n_steps,
                    ', '.join(cumulative_tripped),
                )
                break

        # Adaptively grow the timestep once every tracked quantity is
        # comfortably inside its limit.
        if all(value < 0.3 * rel_change_limits[key] for key, value in rel_changes.items()):
            dt_yr = min(dt_yr * solver.growth, dt_max)

    # Log a warning if the requested total time was not fully advanced, but do not raise an exception:
    # the caller may have requested a very large time step that cannot be completed in a single call,
    # and the controller is designed to handle that gracefully.
    if t_elapsed < t_total_yr - 1e-9:
        log.warning(
            '%s: only advanced %.3e of the requested %.3e yr (%d accepted / '
            '%d rejected internal steps); reason: %s',
            log_label,
            t_elapsed,
            t_total_yr,
            n_steps,
            n_rejected,
            exit_reason or f'hit max_substeps={solver.max_substeps}',
        )

    # Log the exit status of this call, including the final elapsed time, number of steps, and whether
    # the requested total time was fully advanced.
    log.debug(
        '%s: EXIT model=%s t_elapsed=%.6e/%.6e yr n_steps=%d n_rejected=%d '
        'dt_yr_final=%.3e complete=%s',
        log_label,
        model,
        t_elapsed,
        t_total_yr,
        n_steps,
        n_rejected,
        dt_yr,
        t_elapsed >= t_total_yr - 1e-9,
    )

    # Persist the controller's own step-size state for the next call.
    tides_o.dt_yr = dt_yr
