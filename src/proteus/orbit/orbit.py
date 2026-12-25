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
from proteus.orbit.hansen import hansen_for_response
from proteus.orbit.parameterized import (
    run_parameterized_orbital_migration,
    update_orbital_energy_rate,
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
    solver = config.orbit.solver

    if model == 'sp0d':
        sp0d(hf_row, interior_o.dt, config)
        return

    elif model == 'sp1d':
        # The controller updates this row in place after each accepted substep.
        accepted_row = hf_row

        def step_fn(hf_row, dt_yr, t_elapsed_yr):
            advance_with_response(
                sp1d, 'star', accepted_row, hf_row, tides_o, dt_yr, config, dirs, interior_o
            )
            return None

        needs_c_planet = True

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
        return

    else:
        UpdateStatusfile(dirs, 26)
        raise ValueError(f'unrecognised star_planet_model: {model!r}')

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
        model,
        step_fn,
        _state_is_valid_star,
        rel_change_fn,
        rel_change_limits,
        needs_c_planet=needs_c_planet,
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


def sp1d(hf_row, tides_o, dt, config: Config):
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
    """

    # Convert time to seconds
    dt = float(dt) * secs_per_year

    # Orbital parameters from helpfile
    axial_p = 2 * np.pi / float(hf_row['axial_period'])
    sma = float(hf_row['semimajorax'])
    ecc = float(hf_row['eccentricity'])

    # Setup Initial State and Parameters
    y0 = [
        axial_p,
        sma,
        ecc,
    ]

    params = {
        'M_p': hf_row['M_int'],
        'M_s': hf_row['M_star'],
        'R_p': hf_row['R_int'],
        'R_s': hf_row['R_star'],
        'C_p': hf_row['C_int'],
    }

    # Retrieve tidal mode information from tides_o object
    nmk_p = np.asarray(tides_o.get(primary='planet', perturber='star').nmk)
    LNk_p = np.asarray(tides_o.get(primary='planet', perturber='star').LNk)

    kmin, kmax = kmin_kmax_for_m0_mirror(nmk_p)
    n_k = kmax - kmin + 1
    spectra = ((nmk_p, set()),)

    def _dense_love(nmk, LNk, m_target):
        # Sparse-mode-safe (real tidal data need not have a row for every
        # integer s in [kmin, kmax]) AND folds in the m=0/s<0 modes that
        # Obliqua's own emission only supplies for s>=0.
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

    LNk_p_m0 = _dense_love(nmk_p, LNk_p, 0)
    LNk_p_m2 = _dense_love(nmk_p, LNk_p, 2)

    def domega_dt(I_j, C_j, sum_dOmega):
        """Planar secular tidal spin"""
        return -(3.0 * I_j / (2.0 * C_j)) * sum_dOmega

    def smooth_sign(sigma, scale=1e-12):
        """Smooth approximation to sign(sigma) using tanh to avoid solver kinks."""
        return np.tanh(sigma / scale)

    def dE_dt(z, p):
        """Tidal energy dissipation rate"""

        Omega_p, a, e = z
        e_safe = min(
            max(e, 1e-12), 1.0 - 1e-9
        )  # symmetric: also guards e briefly exceeding 1 during a solver trial

        # Basic Orbital and Physical Parameters
        n_mm = np.sqrt(const_G * (p['M_p'] + p['M_s']) / a**3)
        I_p = (const_G * p['M_s'] ** 2 * p['R_p'] ** 5) / a**6

        k, X_all = hansen_for_response(e_safe, kmin, kmax, spectra, config.orbit)
        s_arr = k.astype(float)

        X_0 = X_all[0]
        X_2 = X_all[2]
        X0_sq = X_0**2
        X2_sq = X_2**2

        K_p0 = -LNk_p_m0.imag
        K_p2 = -LNk_p_m2.imag

        dE_orb_p = I_p * n_mm * np.sum(s_arr * (K_p0 * X0_sq + 3.0 * K_p2 * X2_sq)) / 4

        dE_rot_p = -I_p * 3 * Omega_p * np.sum(K_p2 * X2_sq) / 2

        return -(dE_orb_p + dE_rot_p)

    def orbitals(t, z, p):
        Omega_p, a, e = z
        e_safe = min(
            max(e, 1e-12), 1.0 - 1e-9
        )  # symmetric: also guards e briefly exceeding 1 during a solver trial

        # Basic Orbital and Physical Parameters
        n_mm = np.sqrt(const_G * (p['M_p'] + p['M_s']) / a**3)

        # Tidal scaling factors
        E_p = n_mm * (p['M_s'] / p['M_p']) * (p['R_p'] / a) ** 5
        I_p = (const_G * p['M_s'] ** 2 * p['R_p'] ** 5) / a**6

        k, X_all = hansen_for_response(e_safe, kmin, kmax, spectra, config.orbit)
        s_arr = k.astype(float)
        sig_scale = max(1e-12, 1e-4 * n_mm)
        sigma_0 = -s_arr * n_mm
        sigma_p2 = 2 * Omega_p - s_arr * n_mm

        K_p0 = np.abs(LNk_p_m0.imag) * smooth_sign(sigma_0, sig_scale)
        K_p2 = np.abs(LNk_p_m2.imag) * smooth_sign(sigma_p2, sig_scale)

        X_0 = X_all[0]
        X_2 = X_all[2]
        X0_sq = X_0**2
        X2_sq = X_2**2
        sqrt_e = np.sqrt(1.0 - e_safe**2)

        dOmega_p = np.sum(K_p2 * X2_sq)
        da_p = np.sum(s_arr * (K_p0 * X0_sq + 3.0 * K_p2 * X2_sq))
        de_p = np.sum(
            K_p0 * X0_sq * s_arr * sqrt_e - 3.0 * K_p2 * X2_sq * (2.0 - s_arr * sqrt_e)
        )

        sqrt_term = np.sqrt(1.0 - e_safe**2)
        da_dt_p = a * (E_p / 2.0) * da_p
        de_dt_p = (E_p * sqrt_term / (4.0 * e_safe)) * de_p

        return [
            domega_dt(I_p, p['C_p'], dOmega_p),
            da_dt_p,
            de_dt_p,
        ]

    # Integration
    solver = config.orbit.solver
    log.debug('Integrating the sp1d orbital model with solve_ivp')
    sol = solve_ivp(
        fun=lambda t, y: orbitals(t, y, params),
        t_span=(0, dt),
        y0=y0,
        model='sp1d',
        method=solver.method,
        rtol=solver.rtol,
        atol=solver.atol,
    )

    # Compute total angular momentum at the end of the integration
    L_final = params['C_p'] * sol.y[0][-1] + (params['M_p'] * params['M_s']) / (
        params['M_p'] + params['M_s']
    ) * np.sqrt(
        const_G * (params['M_p'] + params['M_s']) * sol.y[1][-1] * (1 - sol.y[2][-1] ** 2)
    )

    # Compute total energy dissipated by tides over the time step
    dE_tide_p = dE_dt(y0, params)

    # log energy per surface area for debugging
    energy_per_area = dE_tide_p / (4 * np.pi * params['R_p'] ** 2)
    log.debug(
        f'Total tidal power: {dE_tide_p:.3e} W, Energy per unit area: {energy_per_area:.3e} W/m^2'
    )

    # Exact, solver-consistent split of the changes accumulated over this step
    da_planet_tide = sol.y[1][-1] - sol.y[1][0]
    de_planet_tide = sol.y[2][-1] - sol.y[2][0]

    # Update semimajor axis and axial period
    hf_row['sma_dot_planet'] = da_planet_tide / dt  # m/s, planet-raised tide
    hf_row['ecc_dot_planet'] = de_planet_tide / dt  # 1/s

    # Update semimajor axis and axial period
    hf_row['axial_period'] = 2 * np.pi / sol.y[0][-1]
    hf_row['semimajorax'] = sol.y[1][-1]
    # Circularization (e -> 0) is a valid terminal state, but the ODE can
    # cross exactly zero and land on a floating-point-noise-scale negative
    # value.
    hf_row['eccentricity'] = max(sol.y[2][-1], 0.0)
    hf_row['plan_star_am'] = L_final
