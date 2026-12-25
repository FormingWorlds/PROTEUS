# Orbit evolution module
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from proteus.interior_energetics.common import Interior_t
from proteus.orbit.common import (
    Tides_t,
    advance_with_response,
    kmin_kmax_for_m0_mirror,
    run_adaptive_orbit_substeps,
    solve_ivp,
)
from proteus.orbit.hansen import check_tidal_response, get_all_m_hansen
from proteus.orbit.heat import settle_heat
from proteus.orbit.parameterized import (
    run_parameterized_orbital_migration,
    update_orbital_energy_rate,
)
from proteus.orbit.response import (
    STATIC_FRACTION,
    ResponseTable,
    planet_response,
    response_outdated,
    sign_width,
)
from proteus.utils.constants import const_G, secs_per_year
from proteus.utils.helper import UpdateStatusfile

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# Fewest timesteps that can carry a smooth migration window. Below this the
# track is sampled at little more than its endpoints.
MIN_MIGRATION_SAMPLES = 3.0

# Largest error of an orbit solver over its tolerance. LSODA reaches 2 in 200 steps.
SOLVER_ERROR = 100


def _warn_if_migration_window_unresolved(hf_row: dict, config: Config, dt: float):
    """Warn when the timestep cannot resolve a smooth prescribed migration.

    The sigmoid and high-eccentricity laws carry the orbit over a window of
    length ``tau_migration``. A timestep comparable to that window samples the
    track at little more than its endpoints, so the run silently reduces to the
    instant regime while still reporting the smooth one. Fires only for a step
    that overlaps the window, ``[Time - dt, Time]`` against
    ``[time_migration, time_migration + tau_migration]``, so it cannot spam a
    whole run. That includes the step that carries the run past the end of the
    window, since it jumps over the last part of the track.

    Parameters
    ----------
        hf_row : dict
            Dictionary of current runtime variables
        config : Config
            Configuration options
        dt : float
            Length of the step that ended at ``hf_row['Time']`` [yr]
    """
    params = config.orbit.parameterized
    if params.migration not in ('sigmoid', 'high_ecc'):
        return

    tau = float(params.tau_migration)
    t_mig = float(params.time_migration)
    time = float(hf_row['Time'])
    dt = float(dt)

    if dt <= 0.0 or tau <= 0.0 or not (time >= t_mig and time - dt <= t_mig + tau):
        return

    samples = tau / dt
    if samples < MIN_MIGRATION_SAMPLES:
        log.warning(
            'Migration window is undersampled at Time = %.6e yr: tau_migration = %.3e yr '
            'spans only %.1f timesteps of %.3e yr, so the %r track is degenerating '
            'towards an instant step. Increase tau_migration or reduce the timestep.',
            time,
            tau,
            samples,
            dt,
            params.migration,
        )


def _state_is_valid_star(hf_row):
    """Reject a substep whose resulting state is unphysical or non-finite:
    the planet spiralling into the star (a <= 1.05 R_star), eccentricity
    outside [0, 0.999), or a non-finite spin period. Mirrors
    ``satellite._state_is_valid``; used by the adaptive substep controller.
    """
    a = hf_row.get('semimajorax', np.nan)
    e = hf_row.get('eccentricity', 0.0)
    if not np.isfinite(a) or a <= 1.05 * hf_row.get('R_star', 0.0):
        return False
    if not np.isfinite(e) or e < 0.0 or e >= 0.999:
        return False
    axp = hf_row.get('axial_period')
    if axp is not None and not np.isfinite(axp):
        return False
    return True


def _prescribed_state_is_valid_star(hf_row):
    """Reject an unphysical prescribed orbit. Extends the substep guard with
    a periapsis test, since an eccentric orbit approaches its star at
    ``a (1 - e)`` rather than at ``a``: a track can hold a comfortable
    semi-major axis while grazing the star once per orbit.
    """
    if not _state_is_valid_star(hf_row):
        return False

    a = hf_row.get('semimajorax', np.nan)
    e = hf_row.get('eccentricity', 0.0)
    return a * (1.0 - e) > 1.05 * hf_row.get('R_star', 0.0)


def evolve_orbit_star(
    hf_row: dict, config: Config, dirs: dict, tides_o: Tides_t, interior_o: Interior_t
):
    """Evolve the planet's orbital parameters by interior_o.dt of physical
    time. Dispatches to the requested star-planet model (sp0d, sp1d); sp1d
    goes through the shared adaptive-substep controller (see
    docs/Explanations/orbit.md).

    Parameters
    ----------
        hf_row : dict
            Dictionary of current runtime variables
        config : Config
            Configuration options
        tides_o : Tides_t
            Tides object containing tidal interactions
        interior_o : Interior_t
            Interior object; interior_o.dt is the requested total elapsed
            time in years for this call
    """
    model = config.orbit.star_planet_model

    if model == 'sp0d':
        sp0d(hf_row, interior_o.dt, config)

    elif model == 'sp1d' and config.orbit.module == 'obliqua':
        lost, _ = follow_response(hf_row, config, dirs, tides_o, interior_o)
        if tides_o.call_heat is not None:
            settle_heat(hf_row, lost, tides_o, interior_o)

    elif model == 'sp1d':
        _advance_sp1d(hf_row, config, dirs, tides_o, interior_o)

    elif model == 'parameterized':
        _warn_if_migration_window_unresolved(hf_row, config, interior_o.dt)
        run_parameterized_orbital_migration(hf_row, config)
        update_orbital_energy_rate(hf_row, config)
        # No substep to reject on a prescribed track, so an unphysical orbit
        # stops the run before it reaches the flux and escape modules.
        if not _prescribed_state_is_valid_star(hf_row):
            UpdateStatusfile(dirs, 26)
            periapsis = hf_row['semimajorax'] * (1.0 - hf_row['eccentricity'])
            raise ValueError(
                f'Prescribed orbit is unphysical at Time = {float(hf_row["Time"]):.6e} yr: '
                f'a = {hf_row["semimajorax"]:.6e} m, e = {hf_row["eccentricity"]:.6f}, '
                f'periapsis = {periapsis:.6e} m, R_star = {hf_row.get("R_star", 0.0):.6e} m'
            )

    else:
        UpdateStatusfile(dirs, 26)
        raise ValueError(f'unrecognised star_planet_model: {model!r}')


def follow_response(
    hf_row: dict, config: Config, dirs: dict, tides_o: Tides_t, interior_o: Interior_t
) -> tuple[float | None, ResponseTable | None]:
    """Advance sp1d with a tidal loss that holds at the present rotation.

    The step first runs with the Love numbers of the last tidal call. When a forcing
    frequency moves too far for them (``response_outdated``), the whole step runs again
    with the loss of the planet as a function of frequency. The first run leaves the orbit
    unchanged; a second tidal call in it leaves its Love numbers. After an impact there is
    no first run: the call saw the mantle that the impact then melted.
    See "Response at the present rotation" in docs/Explanations/orbit.md. The parameters
    are those of ``evolve_orbit_star``.

    Returns
    -------
        lost : float or None
            Energy that the orbit and the spin lost [J], None for a step that kept the Love
            numbers of the call or has no length. A second tidal call within the step
            replaces them (``advance_with_response``).
        response : ResponseTable or None
            Loss of the planet, ``tides_o.response`` where it exists and no impact came after
            it; None for a step that did not run again, so a later step samples the interior
            that it follows, or if no loss could be sampled
    """
    interaction = tides_o.get(primary='planet', perturber='star')
    love, lost = interaction.LNk, []
    sma = hf_row['semimajorax']
    spin, mean_motion = (2 * np.pi / hf_row[key] for key in ('axial_period', 'orbital_period'))
    # The period of the tidal call keeps a static mode static. An impact changes the orbit
    # but not the period, and then the masses give the orbital frequency.
    grav_param = const_G * (hf_row['M_star'] + hf_row['M_planet'])
    grav_param_of_call = mean_motion**2 * sma**3
    if abs(grav_param_of_call / grav_param - 1) < 1e-9:
        grav_param = grav_param_of_call

    def outdated(path):
        motions = np.append(mean_motion, np.sqrt(grav_param / path[1] ** 3))
        return response_outdated(np.append(spin, path[0]), motions, interaction.nmk)

    def add_loss(_, step):
        lost.append(-step[1][2])

    def check_path(_, step):
        if outdated(step[0]):
            raise _ResponseOutdated
        add_loss(_, step)

    if not (interior_o.impact_reset or outdated((spin, sma))):
        kept = dict(hf_row)
        try:
            _advance_sp1d(kept, config, dirs, tides_o, interior_o, on_accept=check_path)
        except _ResponseOutdated:
            pass
        else:
            hf_row.update(kept)
            return (None if interaction.LNk is love else sum(lost)), None

    present = hf_row | {'orbital_period': 2 * np.pi / np.sqrt(grav_param / sma**3)}
    response = None if interior_o.impact_reset else tides_o.response
    response = response or planet_response(present, dirs, interior_o, config, interaction.nmk)
    lost.clear()

    def check_laws(_, step):
        _check_conserved(_, step)
        add_loss(_, step)

    follow = (None, None, add_loss)
    if response is not None:
        follow = (response, grav_param, check_laws)
    repeated = dict(hf_row)
    _advance_sp1d(repeated, config, dirs, tides_o, interior_o, *follow)
    hf_row.update(repeated)
    return (sum(lost) if interior_o.dt else None), response


class _ResponseOutdated(Exception):
    """The Love numbers of the last tidal call do not hold at an accepted point."""


def _check_conserved(_, step):
    """Stop the run when an accepted substep of ``_sp1d_present`` breaks a conservation law."""
    (momentum, energy), limits, _ = step[1]
    if not (abs(momentum) < limits[0] and energy < limits[1]):
        raise RuntimeError(
            f'Tides changed the angular momentum of spin and orbit by {momentum:.3e} and their '
            f'energy by {energy:.3e} of the spin scale, with the limits {limits[0]:.1e} and '
            f'{limits[1]:.1e}; the energy must not rise'
        )


def _advance_sp1d(
    hf_row: dict,
    config: Config,
    dirs: dict,
    tides_o: Tides_t,
    interior_o: Interior_t,
    response: ResponseTable | None = None,
    grav_param: float | None = None,
    on_accept=None,
):
    """Advance sp1d over the step with the adaptive-substep controller.

    The first parameters are those of ``evolve_orbit_star``; response and grav_param are
    those of ``sp1d``. The function on_accept gets the row and the result of ``sp1d`` after
    each accepted substep.
    """
    solver = config.orbit.solver

    def step_fn(attempt, dt_yr, t_elapsed_yr):
        # The controller rescales the spin of attempt for the change of C_int
        start_period = hf_row['axial_period']
        present = (response, grav_param, start_period)
        # The controller updates hf_row in place after each accepted substep
        return advance_with_response(
            sp1d, 'star', hf_row, attempt, tides_o, dt_yr, config, dirs, interior_o, *present
        )

    def rel_change_fn(attempt, hf_row):
        # A relative-change ratio needs a finite, nonzero prior value.
        with np.errstate(divide='ignore', invalid='ignore'):
            a_prev = hf_row.get('semimajorax', np.nan)
            da = np.divide(abs(attempt['semimajorax'] - a_prev), a_prev)

            e_prev = hf_row.get('eccentricity', 0.0)
            e_new = attempt.get('eccentricity', 0.0)
            de = abs(e_new - e_prev) / max(e_prev, solver.de_floor)

            axp_prev = hf_row.get('axial_period', np.nan)
            axp_new = attempt.get('axial_period', np.nan)
            dOmega_p = np.divide(
                abs(np.divide(1.0, axp_new) - np.divide(1.0, axp_prev)),
                np.divide(1.0, axp_prev),
            )

        return {
            key: value
            for key, value in (('da', da), ('de', de), ('dOmega_p', dOmega_p))
            if np.isfinite(value)
        }

    rel_change_limits = {
        'da': solver.max_rel_da,
        'de': solver.max_rel_de,
        'dOmega_p': solver.max_rel_dOmega,
    }

    run_adaptive_orbit_substeps(
        hf_row,
        config,
        dirs,
        tides_o,
        interior_o,
        'sp1d',
        step_fn,
        _state_is_valid_star,
        rel_change_fn,
        rel_change_limits,
        needs_c_planet=True,
        on_accept_fn=on_accept,
        log_label='evolve_orbit_star',
    )


def sp0d(hf_row: dict, dt: float, config: Config):
    """Evolve the orbit of a synchronously rotating planet.

    For an eccentric orbit, a negative ``Imk2`` reduces both eccentricity
    and semi-major axis (Driscoll & Barnes 2015, Eqs. 15 and 16). Both
    rates vanish for a circular orbit or zero ``Imk2``. The model has no
    independent spin variable and does not track total angular momentum.

    Parameters
    ----------
    hf_row : dict
        Current state, including the dimensionless imaginary part of the
        Love number (``Imk2``). Updates the semi-major axis [m] and
        eccentricity [dimensionless] in place.
    dt : float
        Orbital time step [yr].
    config : Config
        Integration method and tolerances from ``config.orbit.solver``.
    """

    def de_dt(a, e, params):
        """Return the eccentricity rate [1/s] from Driscoll & Barnes (2015), Eq. 16.

        For positive eccentricity the rate has the sign of ``Imk2``.
        """
        Imk2, Mst, G, Rpl, Mpl = params
        return (21 / 2) * Imk2 * Mst**1.5 * G**0.5 * Rpl**5 / (Mpl * a**6.5) * e

    def da_dt(a, e, params):
        """
        ODE describing evolution of semimajor axis based on Eq. 15 of
        Driscoll and Barnes (2015), Astrobiology 15, 739.
        """
        return 2 * a * e * de_dt(a, e, params)

    def orbitals(t, z, params):
        """
        Helper function for solving coupled ODEs.
        """
        a, e = z
        return [da_dt(a, e, params), de_dt(a, e, params)]

    Imk2 = hf_row['Imk2']

    Rpl = hf_row['R_int']
    Mpl = hf_row['M_int']
    Mst = hf_row['M_star']

    sma = float(hf_row['semimajorax'])
    ecc = float(hf_row['eccentricity'])

    # Convert time to seconds
    dt = float(dt) * secs_per_year

    # Collect system parameters at previous_time
    params = (Imk2, Mst, const_G, Rpl, Mpl)

    # Find new semimajor axis and eccentricity using solve_ivp
    solver = config.orbit.solver
    log.debug('Integrate sma and ecc with solve_ivp')
    sol = solve_ivp(
        orbitals,
        [0, dt],
        [sma, ecc],
        args=(params,),
        model='sp0d',
        method=solver.method,
        rtol=solver.rtol,
        atol=solver.atol,
    )

    # Update semimajor axis and eccentricity
    hf_row['semimajorax'] = sol.y[0][-1]
    hf_row['eccentricity'] = sol.y[1][-1]


def _dense_love(nmk, LNk, m_target, kmin, kmax):
    """Love numbers of order m_target for every harmonic from kmin to kmax; 0 without a mode."""
    mask = nmk[:, 1] == m_target
    dense = np.zeros(kmax - kmin + 1, dtype=complex)
    dense[(nmk[mask, 2] - kmin).astype(int)] = LNk[mask]
    if m_target == 0:
        # Obliqua gives order 0 for k >= 0 only; kmin leaves room for the mirror image
        positive = mask & (nmk[:, 2] > 0)
        dense[(-nmk[positive, 2] - kmin).astype(int)] = np.conj(LNk[positive])
    return dense


def _kept_loss(LNk_m0, LNk_m2):
    """Loss of the last tidal call, with the sign of the present forcing frequency."""
    loss_m0, loss_m2 = np.abs(LNk_m0.imag), np.abs(LNk_m2.imag)

    def loss(sigma_0, sigma_2, mean_motion):
        width = sign_width(mean_motion)
        return loss_m0 * np.tanh(sigma_0 / width), loss_m2 * np.tanh(sigma_2 / width)

    return loss


def _sp1d_rates(z, p, loss, sigma_2=None):
    """Rates of spin, semi-major axis and eccentricity, and the tidal power.

    Correia & Valente (2022), Eqs. 131-135, for a spin axis normal to the orbit.

    Parameters
    ----------
        z : sequence
            Spin [rad/s], semi-major axis [m] and eccentricity
        p : dict
            Masses M_p, M_s [kg], radius R_p [m], moment of inertia C_p [kg m^2], constant
            G of the orbit [m^3 kg^-1 s^-2] and range kmin to kmax of the harmonics
        loss : callable
            Loss -Im k2 of the modes with m = 0 and m = 2, from their forcing frequencies
            and the mean motion [rad/s]
        sigma_2 : ndarray, optional
            Forcing frequency [rad/s] of each mode with m = 2, when it is known to more
            digits than from the spin and the mean motion

    Returns
    -------
        rates : list
            Rates of the spin [rad/s^2], semi-major axis [m/s] and eccentricity [1/s]
        power : float
            Tidal power [W]
    """
    Omega_p, a, e = z
    e_safe = min(
        max(e, 1e-12), 1.0 - 1e-9
    )  # symmetric: also guards e briefly exceeding 1 during a solver trial

    n_mm = np.sqrt(p['G'] * (p['M_p'] + p['M_s']) / a**3)

    # Tidal scaling factors
    E_p = n_mm * (p['M_s'] / p['M_p']) * (p['R_p'] / a) ** 5
    I_p = (p['G'] * p['M_s'] ** 2 * p['R_p'] ** 5) / a**6

    k, X_all = get_all_m_hansen(e_safe, 2, p['kmin'], p['kmax'])
    s_arr = k.astype(float)
    sigma_0 = -s_arr * n_mm
    sigma_p2 = 2 * Omega_p - s_arr * n_mm if sigma_2 is None else sigma_2

    K_p0, K_p2 = loss(sigma_0, sigma_p2, n_mm)

    X0_sq = X_all[0] ** 2
    X2_sq = X_all[2] ** 2
    sqrt_e = np.sqrt(1.0 - e_safe**2)

    dOmega_p = np.sum(K_p2 * X2_sq)
    da_p = np.sum(s_arr * (K_p0 * X0_sq + 3.0 * K_p2 * X2_sq))
    de_p = np.sum(K_p0 * X0_sq * s_arr * sqrt_e - 3.0 * K_p2 * X2_sq * (2.0 - s_arr * sqrt_e))

    da_dt_p = a * (E_p / 2.0) * da_p
    de_dt_p = (E_p * sqrt_e / (4.0 * e_safe)) * de_p
    # Planar secular tidal spin
    domega_dt = -(3.0 * I_p / (2.0 * p['C_p'])) * dOmega_p

    power = I_p * np.sum(sigma_0 * K_p0 * X0_sq + 3.0 * sigma_p2 * K_p2 * X2_sq) / 4
    return [domega_dt, da_dt_p, de_dt_p], power


def _dissipated_energy(times, states, p, loss):
    """Energy [J] that spin and orbit lose along the accepted points of the solver.

    This is the integral of the tidal power with Simpson's rule. The difference of 2 orbital
    energies is no substitute: the last digit of the semi-major axis can hold more energy than
    a weak tide takes in a step. The state in the middle of an interval comes from the cubic
    through the states and the rates at its ends. The parameters p and loss are those of
    ``_sp1d_rates``; states has one column per time [s].
    """
    rates, power = zip(*(_sp1d_rates(state, p, loss) for state in states.T))
    interval, rates = np.diff(times), np.transpose(rates)
    middle = (states[:, 1:] + states[:, :-1]) / 2 - interval / 8 * np.diff(rates)
    power_middle = np.array([_sp1d_rates(state, p, loss)[1] for state in middle.T])
    return np.sum(interval / 6 * (power[1:] + 4 * power_middle + power[:-1]))


def _angular_momentum(z, p):
    """Angular momentum of the orbit and the spin of the planet [kg m^2/s]."""
    Omega_p, a, e = z
    return p['C_p'] * Omega_p + (p['M_p'] * p['M_s']) / (p['M_p'] + p['M_s']) * np.sqrt(
        p['G'] * (p['M_p'] + p['M_s']) * a * (1 - e**2)
    )


def _missed_resonance(sigma, states, inertia, p, loss, samples) -> bool:
    """Whether the solver jumped over a resonance that holds the spin.

    The torque of a mode changes sign with its forcing frequency. When its peak is larger
    than the torque of the other modes, the spin cannot pass. A solver step across the
    whole peak does not see it, so the drift of the forcing frequency is checked at each
    sample of the loss between 2 accepted points. The spin cannot pass a sample where the
    drift points back for the orbit of both points.

    Parameters
    ----------
        sigma : ndarray
            Forcing frequency [rad/s] of the modes with m = 2, one column per accepted point
        states : ndarray
            Spin [rad/s], semi-major axis [m] and eccentricity at these points
        inertia : ndarray
            Moment of inertia at these points over its value C_p at the end of the step
        p, loss
            Parameters and loss of ``_sp1d_rates``; p also has the relative rate spin_up
            [1/s] at which a change of the moment of inertia turns the planet faster
        samples : ndarray
            Positive forcing frequencies [rad/s] that resolve the loss
    """
    k = np.arange(p['kmin'], p['kmax'] + 1)
    mean_motion = np.sqrt(p['G'] * (p['M_p'] + p['M_s']) / states[1] ** 3)
    samples = np.concatenate([-samples[::-1], samples])

    def drift(mode, i, sample):
        """Rate [rad/s^2] of 2 * spin - k * n, with dn/dt = -1.5 n (da/dt) / a."""
        orbital = k[mode] * mean_motion[i]
        spin = (sample + orbital) / 2
        sigma_2 = sample + (k[mode] - k) * mean_motion[i]
        (spin_rate, sma_rate, _), _ = _sp1d_rates((spin, *states[1:, i]), p, loss, sigma_2)
        spin_rate = (spin_rate + spin * p['spin_up']) / inertia[i]
        return 2 * spin_rate + 1.5 * orbital * sma_rate / states[1, i]

    passed = np.searchsorted(samples, sigma)
    for mode, i in np.argwhere(np.diff(passed, axis=1)):
        direction = sigma[mode, i + 1] - sigma[mode, i]
        first, stop = sorted(passed[mode, i : i + 2])
        for sample in samples[first:stop]:
            if all(drift(mode, end, sample) * direction <= 0 for end in (i, i + 1)):
                return True
    return False


def _sp1d_present(start, p, nmk, response, dt, spin_start, orbit_config):
    """Integrate sp1d with the loss at the present forcing frequency of each mode.

    A resonance can be 1e-15 of the spin wide. The unknowns are therefore the relative
    changes of the spin and the semi-major axis and the change of the eccentricity since the
    start. The forcing frequencies come from these changes, because the difference of the
    spin and the mean motion loses the digits that resolve the resonance.

    The spin has the moment of inertia C(t), which goes in a straight line to C_p at the end:
    C dw/dt = torque - w dC/dt.

    Parameters
    ----------
        start : ndarray
            Spin with the moment of inertia C_p [rad/s], semi-major axis [m] and eccentricity
        p : dict
            Parameters of ``_sp1d_rates``
        nmk : ndarray
            Degree, order and harmonic of each mode of the last tidal call
        response
            See ``sp1d``
        dt : float
            Time step [s]
        spin_start : float
            Spin before the moment of inertia changes [rad/s]
        orbit_config : Orbit
            ``config.orbit``, for the solver options and the check of the harmonics

    Returns
    -------
        states : ndarray
            Spin [rad/s], semi-major axis [m] and eccentricity, one column per accepted point
        power : float
            Tidal power at the start [W]
        changes : tuple
            Changes of the angular momentum and of the energy of spin and orbit, over C_p w and
            C_p w^2 for the larger of the spin and the mean motion w at the start; the limits of
            these 2 numbers for a step without a fault; and the change of the energy [J]
    """
    spin_0, sma_0, ecc_0 = start
    solver, spectra = orbit_config.solver, ((nmk, set()),)
    k = np.arange(p['kmin'], p['kmax'] + 1)
    motion_0 = np.sqrt(p['G'] * (p['M_p'] + p['M_s']) / sma_0**3)
    sigma_0 = 2 * spin_start - k * motion_0
    sigma_0[np.abs(sigma_0) <= STATIC_FRACTION * motion_0] = 0.0
    c_start = spin_0 / spin_start - 1
    p = p | {'spin_up': c_start / dt}
    # 1 for each harmonic that the tidal call has, else 0
    has_0, has_2 = (_dense_love(nmk, np.ones(len(nmk)), m, k[0], k[-1]).real for m in (0, 2))

    def loss(sigma_m0, sigma_m2, mean_motion):
        return has_0 * response(sigma_m0), has_2 * response(sigma_m2)

    def unpack(y):
        """Spin, semi-major axis and eccentricity, and the frequencies of the modes m = 2."""
        sigma_2 = sigma_0 + 2 * spin_start * y[0]
        sigma_2 -= k * motion_0 * np.expm1(-1.5 * np.log1p(y[1]))
        return (spin_start * (1 + y[0]), sma_0 * (1 + y[1]), ecc_0 + y[2]), sigma_2

    def inertia(t):
        """Moment of inertia over C_p."""
        return 1 + c_start * (1 - t / dt)

    def rates(t, y):
        state, sigma_2 = unpack(y)
        check_tidal_response(state[2], spectra, orbit_config)
        spin_rate, sma_rate, ecc_rate = _sp1d_rates(state, p, loss, sigma_2)[0]
        spin_rate = (spin_rate + state[0] * p['spin_up']) / inertia(t)
        return [spin_rate / spin_start, sma_rate / sma_0, ecc_rate]

    rtol = min(solver.rtol, 1e-8)
    atol = min(solver.atol, 1e-13, response.sigma[0] / abs(spin_start))
    sol = solve_ivp(
        fun=rates,
        t_span=(0, dt),
        y0=np.zeros(3),
        model='sp1d',
        # An explicit method needs 1e7 evaluations to stay in a narrow resonance
        method=solver.method if solver.method in ('Radau', 'BDF', 'LSODA') else 'Radau',
        rtol=rtol,
        atol=atol,
    )
    states, sigma = zip(*map(unpack, sol.y.T))
    states, sigma = np.transpose(states), np.transpose(sigma)
    if _missed_resonance(sigma, states, inertia(sol.t), p, loss, response.sigma):
        raise FloatingPointError('The spin jumped over a resonance that holds it')

    # From the changes, because the orbit can have 1e12 times the angular momentum of the spin
    _, d_sma, d_ecc = sol.y[:, -1]
    orbit = np.log1p(d_sma) + np.log1p(-d_ecc * (2 * ecc_0 + d_ecc) / (1 - ecc_0**2))
    orbit_momentum = _angular_momentum((0, sma_0, ecc_0), p)
    momentum = orbit_momentum * np.expm1(orbit / 2) + p['C_p'] * (states[0, -1] - spin_0)
    # The tide changes the spin energy by the integral of spin * d(C * spin)
    spin_momentum = p['C_p'] * inertia(sol.t) * states[0]
    energy = np.sum((states[0, 1:] + states[0, :-1]) / 2 * np.diff(spin_momentum))
    orbit_energy = p['G'] * p['M_p'] * p['M_s'] / (2 * sma_0)
    energy += orbit_energy * d_sma / (1 + d_sma)
    # For the same reason, the error of the solver in the orbit can be larger than the spin
    sma_error, ecc_error = SOLVER_ERROR * (rtol * np.abs(sol.y[1:]).max(axis=1) + atol)
    orbit_error = sma_error / 2 + ecc_0 * ecc_error / (1 - ecc_0**2)
    unit = p['C_p'] * max(abs(spin_0), motion_0) ** np.array([1, 2])
    limits = 1e-4 + np.array([orbit_momentum * orbit_error, orbit_energy * sma_error]) / unit
    changes = np.array([momentum, energy]) / unit, limits, energy
    return states, _sp1d_rates(states[:, 0], p, loss, sigma[:, 0])[1], changes


def sp1d(
    hf_row, tides_o, dt, config: Config, response=None, grav_param=None, start_period=None
):
    """Evolve the planet's semi-major axis, eccentricity, and spin under
    planetary tides raised by the star, via Correia & Valente (2022);
    angular-momentum-conserving by construction. Structurally identical to
    ps1d, but omits stellar tides (the star is assumed non-dissipative).
    See "Star-planet models" in docs/Explanations/orbit.md.

    Parameters
    ----------
        hf_row : dict
            Dictionary of current runtime variables
        tides_o : Tides_t
            Tides object containing tidal interactions
        dt : float
            Time interval over which escape is occuring [yr]
        config : Config
            Configuration options; reads config.orbit.solver for the
            solve_ivp method/rtol/atol, shared with every other
            orbital-evolution model.
        response : ResponseTable, optional
            Loss of the planet as a function of frequency. Without it, each mode keeps
            the loss of the last tidal call, with the sign of its present frequency.
        grav_param : float, optional
            Gravitational parameter of the orbit [m^3/s^2] of a step with ``response``,
            from the orbital frequency of the last tidal call. A mode that is static in
            that call is then static in the solver too.
        start_period : float, optional
            Axial period [s] before the moment of inertia changes; that of the row holds the
            whole change. A step with ``response`` spreads the change over the step, so that
            a resonance can hold the spin against it.

    Returns
    -------
        path : ndarray
            Spin [rad/s] (row 0) and semi-major axis [m] (row 1) at the accepted points
        changes : tuple
            The changes of ``_sp1d_present``. Without ``response`` only the last one, the
            change of the energy of spin and orbit [J]; the others are None.

    Raises
    ------
        FloatingPointError
            If a step with ``response`` jumped over a resonance that holds the spin
    """

    # Convert time to seconds
    dt = float(dt) * secs_per_year

    # Orbital parameters from helpfile
    axial_p = 2 * np.pi / float(hf_row['axial_period'])
    sma = float(hf_row['semimajorax'])
    ecc = float(hf_row['eccentricity'])

    # Setup Initial State and Parameters
    y0 = np.array([axial_p, sma, ecc])

    # Retrieve tidal mode information from tides_o object
    nmk_p = np.asarray(tides_o.get(primary='planet', perturber='star').nmk)
    LNk_p = np.asarray(tides_o.get(primary='planet', perturber='star').LNk)

    kmin, kmax = kmin_kmax_for_m0_mirror(nmk_p)

    params = {
        'M_p': hf_row['M_int'],
        'M_s': hf_row['M_star'],
        'R_p': hf_row['R_int'],
        'C_p': hf_row['C_int'],
        'G': const_G,
        'kmin': kmin,
        'kmax': kmax,
    }

    solver = config.orbit.solver
    log.debug('Integrating the sp1d orbital model with solve_ivp')
    if response is None:
        loss = _kept_loss(*(_dense_love(nmk_p, LNk_p, m, kmin, kmax) for m in (0, 2)))
        spectra = ((nmk_p, set()),)

        def rates(_, y):
            check_tidal_response(y[2], spectra, config.orbit)
            return _sp1d_rates(y, params, loss)[0]

        sol = solve_ivp(
            fun=rates,
            t_span=(0, dt),
            y0=y0,
            model='sp1d',
            method=solver.method,
            rtol=solver.rtol,
            atol=solver.atol,
        )
        states = sol.y
        changes = (None, None, -_dissipated_energy(sol.t, states, params, loss))
        dE_tide_p = _sp1d_rates(y0, params, loss)[1]
    else:
        orbit = params | {'G': grav_param / (params['M_p'] + params['M_s'])}
        spin_start = 2 * np.pi / (start_period or hf_row['axial_period'])
        states, dE_tide_p, changes = _sp1d_present(
            y0, orbit, nmk_p, response, dt, spin_start, config.orbit
        )

    # With const_G on every step, so that the column is continuous over a repeated step
    L_final = _angular_momentum(states[:, -1], params)

    # log energy per surface area for debugging
    energy_per_area = dE_tide_p / (4 * np.pi * params['R_p'] ** 2)
    log.debug(
        f'Total tidal power: {dE_tide_p:.3e} W, Energy per unit area: {energy_per_area:.3e} W/m^2'
    )

    # Exact, solver-consistent split of the changes accumulated over this step
    spin, sma, ecc = states
    hf_row['sma_dot_planet'] = (sma[-1] - sma[0]) / dt  # m/s, planet-raised tide
    hf_row['ecc_dot_planet'] = (ecc[-1] - ecc[0]) / dt  # 1/s

    # Update semimajor axis and axial period
    hf_row['axial_period'] = 2 * np.pi / spin[-1]
    hf_row['semimajorax'] = sma[-1]
    # Circularization (e -> 0) is a valid terminal state, but the ODE can
    # cross exactly zero and land on a floating-point-noise-scale negative
    # value.
    hf_row['eccentricity'] = max(ecc[-1], 0.0)
    hf_row['plan_star_am'] = L_final
    return states[:2], changes
