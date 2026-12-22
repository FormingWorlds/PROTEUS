# Orbit evolution module
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from proteus.interior_energetics.common import Interior_t
from proteus.orbit.common import (
    Tides_t,
    kmin_kmax_for_m0_mirror,
    run_adaptive_orbit_substeps,
    solve_ivp,
)
from proteus.orbit.hansen import get_all_m_hansen
from proteus.orbit.parameterized import (
    run_parameterized_orbital_migration,
    update_orbital_energy_rate,
)
from proteus.orbit.response import (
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
        _follow_response(hf_row, config, dirs, tides_o, interior_o)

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


def _follow_response(
    hf_row: dict, config: Config, dirs: dict, tides_o: Tides_t, interior_o: Interior_t
):
    """Advance sp1d with a tidal loss that holds at the present rotation.

    The step first runs with the Love numbers of the last tidal call. When a forcing
    frequency moves too far for them (``response_outdated``), the whole step runs again
    with the loss of the planet as a function of frequency. The first run leaves no trace.
    See "Response at the present rotation" in docs/Explanations/orbit.md.

    Parameters
    ----------
        hf_row : dict
            Dictionary of current runtime variables
        config : Config
            Configuration options
        dirs : dict
            Dictionary of directories
        tides_o : Tides_t
            Tides object with the modes and Love numbers of the last tidal call
        interior_o : Interior_t
            Interior object; interior_o.dt is the length of the step in years
    """
    modes = tides_o.get(primary='planet', perturber='star').nmk
    # The orbital frequency of the tidal call fixes the mass sum for the whole step
    mean_motion = 2 * np.pi / hf_row['orbital_period']
    grav_param = mean_motion**2 * hf_row['semimajorax'] ** 3

    def outdated(path):
        spin, sma = np.hstack(path)
        return response_outdated(spin, np.sqrt(grav_param / sma**3), modes)

    path = [np.array([[2 * np.pi / hf_row['axial_period']], [hf_row['semimajorax']]])]
    if not outdated(path):
        kept, dt_yr = dict(hf_row), tides_o.dt_yr
        path += _advance_sp1d(kept, config, dirs, tides_o, interior_o)
        if not outdated(path):
            hf_row.update(kept)
            return
        tides_o.dt_yr = dt_yr

    response = planet_response(hf_row, dirs, interior_o, config, modes)
    _advance_sp1d(hf_row, config, dirs, tides_o, interior_o, response, grav_param)


def _advance_sp1d(
    hf_row: dict,
    config: Config,
    dirs: dict,
    tides_o: Tides_t,
    interior_o: Interior_t,
    response: ResponseTable | None = None,
    grav_param: float | None = None,
) -> list:
    """Advance sp1d over the step with the adaptive-substep controller.

    Parameters
    ----------
        hf_row : dict
            Dictionary of current runtime variables
        config : Config
            Configuration options
        dirs : dict
            Dictionary of directories
        tides_o : Tides_t
            Tides object with the modes and Love numbers of the last tidal call
        interior_o : Interior_t
            Interior object; interior_o.dt is the length of the step in years
        response : ResponseTable, optional
            Loss of the planet as a function of frequency; see ``sp1d``
        grav_param : float, optional
            Gravitational parameter of the orbit [m^3/s^2]; see ``sp1d``

    Returns
    -------
        path : list
            Spin [rad/s] and semi-major axis [m] at the accepted points of each substep
    """
    solver = config.orbit.solver
    path = []

    def step_fn(hf_row, dt_yr, t_elapsed_yr):
        return sp1d(hf_row, tides_o, dt_yr, config, response, grav_param)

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
        on_accept_fn=lambda _, points: path.append(points),
        log_label='evolve_orbit_star',
    )
    return path


def sp0d(hf_row: dict, dt: float, config: Config):
    """Evolve the planet's semi-major axis and eccentricity via
    Driscoll & Barnes (2015), Eq. 15-16. Angular momentum is deliberately
    not tracked: the model has no spin/rotation state (contrast sp1d), so
    there is no conserved AM quantity to check. See "Star-planet models"
    in docs/Explanations/orbit.md for the model's scope and its sign-
    convention mismatch with PROTEUS's tidal modules.

    Parameters
    ----------
        hf_row : dict
            Dictionary of current runtime variables
        dt : float
            Time interval over which escape is occuring [yr]
        config : Config
            Configuration options; reads config.orbit.solver for the
            solve_ivp method/rtol/atol, shared with every other
            orbital-evolution model.
    """

    def de_dt(a, e, params):
        """ODE for orbital eccentricity, Driscoll & Barnes (2015) Eq. 16.
        Sign convention: PROTEUS's tidal modules feed a positive Imk2,
        which expands the orbit rather than circularising it (see
        docs/Explanations/orbit.md); do not invert without checking every
        Imk2 producer.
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
    # Sparse-mode-safe (real tidal data need not have a row for every
    # integer s in [kmin, kmax]) AND folds in the m=0/s<0 modes that
    # Obliqua's own emission only supplies for s>=0.
    n_k = kmax - kmin + 1
    mask = (nmk[:, 1] == m_target) & (nmk[:, 2] >= kmin) & (nmk[:, 2] <= kmax)
    dense = np.zeros(n_k, dtype=complex)
    dense[(nmk[mask, 2] - kmin).astype(int)] = LNk[mask]
    if m_target == 0:
        pos_mask = mask & (nmk[:, 2] > 0)
        s_pos = nmk[pos_mask, 2].astype(int)
        neg_idx = -s_pos - kmin
        valid = (neg_idx >= 0) & (neg_idx < n_k)
        dense[neg_idx[valid]] = np.conj(LNk[pos_mask][valid])
    return dense


def _kept_loss(LNk_m0, LNk_m2):
    """Loss of the last tidal call, with the sign of the present forcing frequency."""
    loss_m0, loss_m2 = np.abs(LNk_m0.imag), np.abs(LNk_m2.imag)

    def loss(sigma_0, sigma_2, mean_motion):
        width = sign_width(mean_motion)
        return loss_m0 * np.tanh(sigma_0 / width), loss_m2 * np.tanh(sigma_2 / width)

    return loss


def _sp1d_rates(z, p, loss):
    """Rates of spin, semi-major axis and eccentricity, and the tidal power.

    Correia & Valente (2022), Eqs. 131-135, for a spin axis normal to the orbit.

    Parameters
    ----------
        z : sequence
            Spin [rad/s], semi-major axis [m] and eccentricity
        p : dict
            Masses M_p, M_s [kg], radius R_p [m], moment of inertia C_p [kg m^2] and
            gravitational constant G of the orbit, with the harmonic range kmin, kmax
        loss : callable
            Loss -Im k2 of the modes with m = 0 and m = 2, from their forcing frequencies
            and the mean motion [rad/s]

    Returns
    -------
        rates : list
            Rates of the 3 unknowns, per second
        power : float
            Tidal power [W]
    """
    Omega_p, a, e = z
    e_safe = min(
        max(e, 1e-12), 1.0 - 1e-9
    )  # symmetric: also guards e briefly exceeding 1 during a solver trial

    # Basic Orbital and Physical Parameters
    n_mm = np.sqrt(p['G'] * (p['M_p'] + p['M_s']) / a**3)

    # Tidal scaling factors
    E_p = n_mm * (p['M_s'] / p['M_p']) * (p['R_p'] / a) ** 5
    I_p = (p['G'] * p['M_s'] ** 2 * p['R_p'] ** 5) / a**6

    k, X_all = get_all_m_hansen(e_safe, 2, p['kmin'], p['kmax'])
    s_arr = k.astype(float)
    sigma_0 = -s_arr * n_mm
    sigma_p2 = 2 * Omega_p - s_arr * n_mm

    K_p0, K_p2 = loss(sigma_0, sigma_p2, n_mm)

    X_0 = X_all[0]
    X_2 = X_all[2]
    X0_sq = X_0**2
    X2_sq = X_2**2
    sqrt_e = np.sqrt(1.0 - e_safe**2)

    dOmega_p = np.sum(K_p2 * X2_sq)
    da_p = np.sum(s_arr * (K_p0 * X0_sq + 3.0 * K_p2 * X2_sq))
    de_p = np.sum(K_p0 * X0_sq * s_arr * sqrt_e - 3.0 * K_p2 * X2_sq * (2.0 - s_arr * sqrt_e))

    sqrt_term = np.sqrt(1.0 - e_safe**2)
    da_dt_p = a * (E_p / 2.0) * da_p
    de_dt_p = (E_p * sqrt_term / (4.0 * e_safe)) * de_p
    # Planar secular tidal spin
    domega_dt = -(3.0 * I_p / (2.0 * p['C_p'])) * dOmega_p

    power = I_p * np.sum(sigma_0 * K_p0 * X0_sq + 3.0 * sigma_p2 * K_p2 * X2_sq) / 4
    return [domega_dt, da_dt_p, de_dt_p], power


def _angular_momentum(z, p):
    """Angular momentum of the orbit and the spin of the planet [kg m^2/s]."""
    Omega_p, a, e = z
    return p['C_p'] * Omega_p + (p['M_p'] * p['M_s']) / (p['M_p'] + p['M_s']) * np.sqrt(
        p['G'] * (p['M_p'] + p['M_s']) * a * (1 - e**2)
    )


def _missed_resonance(states, p, response) -> bool:
    """Whether the solver jumped over a resonance that holds the spin.

    The torque of a mode changes sign with its forcing frequency. When its peak is larger
    than the torque of the other modes, the spin cannot pass. A solver step across the
    whole peak does not see it, so the rate is checked at the samples of the response
    between the 2 accepted states.

    Parameters
    ----------
        states : ndarray
            Spin [rad/s], semi-major axis [m] and eccentricity, one column per accepted point
        p : dict
            Parameters of ``_sp1d_rates``
        response : ResponseTable
            Loss of the planet as a function of frequency
    """
    k = np.arange(p['kmin'], p['kmax'] + 1)
    mean_motion = np.sqrt(p['G'] * (p['M_p'] + p['M_s']) / states[1] ** 3)
    sigma = 2 * states[0] - np.outer(k, mean_motion)
    samples = np.concatenate([-response.sigma[::-1], response.sigma])
    for mode, i in np.argwhere(sigma[:, :-1] * sigma[:, 1:] < 0):
        low, high = sorted(sigma[mode, i : i + 2])
        for between in samples[(samples > low) & (samples < high)]:
            spin = (between + k[mode] * mean_motion[i]) / 2
            (spin_rate, sma_rate, _), _ = _sp1d_rates(
                (spin, *states[1:, i]), p, _present_loss(response)
            )
            drift = 2 * spin_rate + 1.5 * k[mode] * mean_motion[i] * sma_rate / states[1, i]
            if drift * (sigma[mode, i + 1] - sigma[mode, i]) <= 0:
                return True
    return False


def _present_loss(response):
    """Loss of the planet at the present forcing frequency of each mode."""

    def loss(sigma_0, sigma_2, mean_motion):
        return response(sigma_0), response(sigma_2)

    return loss


def sp1d(hf_row, tides_o, dt, config: Config, response=None, grav_param=None):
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

    Returns
    -------
        path : ndarray
            Spin [rad/s] (row 0) and semi-major axis [m] (row 1) at the accepted points

    Raises
    ------
        FloatingPointError
            If a step with ``response`` jumped over a resonance that holds the spin
        RuntimeError
            If a step with ``response`` changes the angular momentum or gains energy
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
    tolerance = {'rtol': solver.rtol, 'atol': solver.atol}
    if response is None:
        unit = np.ones(3)
        loss = _kept_loss(*(_dense_love(nmk_p, LNk_p, m, kmin, kmax) for m in (0, 2)))
    else:
        # A resonance can be 1e-7 of the spin wide: the solver needs unknowns of order 1
        unit = np.array([axial_p, sma, 1.0])
        tolerance = {'rtol': 1e-8, 'atol': 1e-13}
        params['G'] = grav_param / (params['M_p'] + params['M_s'])
        loss = _present_loss(response)

    # Integration
    log.debug('Integrating the sp1d orbital model with solve_ivp')
    sol = solve_ivp(
        fun=lambda t, y: np.array(_sp1d_rates(y * unit, params, loss)[0]) / unit,
        t_span=(0, dt),
        y0=y0 / unit,
        model='sp1d',
        method=solver.method,
        **tolerance,
    )
    states = sol.y * unit[:, None]

    # Total angular momentum at the end and tidal power at the start of the integration
    L_final = _angular_momentum(states[:, -1], params)
    dE_tide_p = _sp1d_rates(y0, params, loss)[1]

    if response is not None:
        if _missed_resonance(states, params, response):
            raise FloatingPointError('The spin jumped over a resonance that holds it')
        L_start = _angular_momentum(y0, params)
        if not (abs(L_final / L_start - 1) < 1e-9 and dE_tide_p >= 0):
            raise RuntimeError(
                f'Tides changed the angular momentum by {L_final - L_start:.3e} of '
                f'{L_start:.3e} kg m^2/s, with a tidal power of {dE_tide_p:.3e} W'
            )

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
    return states[:2]
