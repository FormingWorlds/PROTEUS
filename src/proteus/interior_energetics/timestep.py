# Contains routines for setting the model timestep
from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from proteus.atmos_clim.flux_slope import SETTLED_DT_MAGMA, first_heat_loss, follows_surface
from proteus.interior_energetics.core_transition import split_level_rows
from proteus.utils.constants import secs_per_year
from proteus.utils.helper import SUBYEAR_TIME_RESOLUTION, UpdateStatusfile

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# Constants
SMALL = 1e-8  # Small number
_TAU_DRAIN_F_MIN = 1.0  # Minimum surface flux [W m^-2] for top-cell drain timescale
_TAU_DRAIN_PHI_SOLID_CP = 0.60  # Melt fraction at or below which cp_eff = min(cp_top, cp_solid)
_TAU_DRAIN_PHI_RAMP = 0.40  # Melt-fraction upper endpoint of the optional solid rel_dT ramp
# Entropy offset [J/(kg K)] above S_min for the solid heat-capacity probe and lookahead floor
_TAU_DRAIN_SOLID_S_OFFSET = 300.0
# Upper entropy cap [J/(kg K)] for the solid heat-capacity probe in the pure solid phase
_TAU_DRAIN_SOLID_S_CAP = 1800.0
_ARAGOG_SOLVER_ATTRS: tuple[str, ...] = (
    '_solution',
    '_S0',
    '_n_stag',
    '_r_basic_flat',
    '_volume_flat',
    '_P_stag_flat',
)
_ARAGOG_EOS_ATTRS: tuple[str, ...] = (
    'S_min',
    'density',
    'heat_capacity',
    'melt_fraction',
    'temperature',
)


def _warn_invalid_tau_drain(
    interior_o,
    s_top: float = float('nan'),
    t_surf: float = float('nan'),
    phi_raw: float = float('nan'),
    rho_top: float = float('nan'),
    cp_top: float = float('nan'),
    dr_eff: float = float('nan'),
) -> float:
    """Log one warning per run for an incomplete or invalid tau_drain state and return inf."""
    if interior_o is not None and not getattr(interior_o, '_tau_drain_invalid_warned', False):
        log.warning(
            'Non-finite or non-positive top-cell state in tau_drain '
            '(S=%.3g, T_surf=%.3g, phi=%.3g, rho=%.3g, cp=%.3g, dr=%.3g); skipping cap.',
            s_top,
            t_surf,
            phi_raw,
            rho_top,
            cp_top,
            dr_eff,
        )
        interior_o._tau_drain_invalid_warned = True
    return np.inf


def _estimate_tau_drain(config: Config, hf_row: dict, interior_o) -> float:
    """Estimate the top-cell sensible-heat drain timescale for Aragog.

    When ``interior_o`` or ``interior_o.aragog_solver`` is ``None``, when
    ``interior_o.ic == 1``, or before the first atmosphere call at ``Time <= 0``
    when ``T_surf <= 0``, ``np.inf`` is returned without logging a warning. Once
    ``aragog_solver`` is active in the main loop, missing any attribute in
    ``_ARAGOG_SOLVER_ATTRS`` or ``_ARAGOG_EOS_ATTRS`` or encountering a non-finite
    or non-positive state logs one warning per run and returns ``np.inf``.

    At the top staggered cell, when $\\phi_{\\text{top}} \\le 0.60$, the step-start
    heat capacity uses $c_{p,\\text{eff}} = \\min(c_{p,\\text{top}},\\, c_{p,\\text{solid}})$
    where the solid heat-capacity probe evaluates
    $S_{\\text{probe}} = \\max(S_{\\min} + 300,\\, \\min(S_{\\text{top}},\\, 1800))\\text{ J kg}^{-1}\\text{ K}^{-1}$
    in the solid phase (at $P_{\\text{top}}$ on the PALEOS table, the $S_{\\min} + 300$
    floor lies inside the low-entropy table clamp).

    A 1-point EOS temperature lookahead probes
    $S_{\\text{trial}} = \\max(S_{\\text{top}} - c_{p,\\text{eff}}\\,\\Delta T_{\\text{allow}} / T_{\\text{top}},\\, S_{\\min} + 300)$
    and replaces $c_{p,\\text{eff}}$ with the chord heat capacity in the $T_{\\text{top}}$ form,
    $c_{p,\\text{chord}} = \\min(c_{p,\\text{eff}},\\, T_{\\text{top}}\\,\\Delta S_{\\text{trial}} / \\Delta T_{\\text{trial}})$,
    whenever $T(P_{\\text{top}}, S_{\\text{trial}})$ falls more than $\\Delta T_{\\text{allow}}$
    below $T_{\\text{top}}$ ($\\Delta T_{\\text{trial}} = T_{\\text{top}} - T(P_{\\text{top}}, S_{\\text{trial}}) > \\Delta T_{\\text{allow}}$
    and $S_{\\text{top}} > S_{\\text{trial}}$). Under the step's linearization
    $\\Delta S = q / T_{\\text{top}}$ with $q = c_{p,\\text{chord}}\\,\\Delta T_{\\text{allow}}$,
    this bounds the linearized unresupplied top-cell temperature drop
    $T_{\\text{top}} - T(P_{\\text{top}}, S_{\\text{top}} - q / T_{\\text{top}})$ by
    $\\Delta T_{\\text{allow}}$ across a liquidus crossing and in the mushy regime
    where the tabulated mush ``heat_capacity`` (a lever-rule blend of the end-member heat
    capacities) exceeds $T\\,\\mathrm{d}S/\\mathrm{d}T$ along the EOS. A lookahead trial that
    reaches or spans the flat part of the PALEOS solid table (where $T$ is held at
    $T_{\\text{sol}}$ from the last node below $S_{\\text{sol}}$) can give a step that exceeds
    $\\Delta T_{\\text{allow}}$; this is shown on constructed slice states, and no step of the
    coupled runs exceeded $\\Delta T_{\\text{allow}}$. On an energy basis
    ($\\int T\\,\\mathrm{d}S = q$ at constant $P_{\\text{top}}$) the drop also exceeds
    $\\Delta T_{\\text{allow}}$ in the liquid, by at most a factor $1.106$ at
    top_cell_dt_rel_dT = 0.08 and $1.204$ at $0.15$ for
    $T_{\\text{surf}} / T_{\\text{top}} \\le 1.02$, and up to $1.110$ and $1.211$ at $1.05$.
    The condition
    $\\Delta T_{\\text{trial}} > \\Delta T_{\\text{allow}}$ forces the chord value below
    $c_{p,\\text{eff}}$, and $\\min()$ guards floating-point round-off; using
    $T_{\\text{mean}} = 0.5\\,(T_{\\text{top}} + T_{\\text{trial}})$ in the chord numerator
    would give a chord $c_p$ smaller by the fraction
    $(T_{\\text{top}} - T_{\\text{trial}}) / (2\\,T_{\\text{top}})$.
    See ``docs/Explanations/coupling_loop.md`` for the measured run results and EOS evaluations.

    Parameters
    ----------
    config : Config
        PROTEUS configuration object.
    hf_row : dict
        Current helpfile dictionary with ``F_atm`` [W m^-2] and ``T_surf`` [K].
    interior_o : Interior_t or None
        Interior state carrier holding ``aragog_solver``.

    Returns
    -------
    float
        Estimated top-cell drain timescale in years, or ``np.inf`` when
        no valid Aragog solver state is available.
    """
    solver = getattr(interior_o, 'aragog_solver', None) if interior_o is not None else None
    if solver is None or getattr(interior_o, 'ic', 2) == 1:
        return np.inf
    raw_t_surf = hf_row.get('T_surf')
    raw_time = hf_row.get('Time', 0.0)
    if (
        isinstance(raw_t_surf, (int, float, np.number))
        and not isinstance(raw_t_surf, bool)
        and isinstance(raw_time, (int, float, np.number))
        and not isinstance(raw_time, bool)
        and float(raw_t_surf) <= 0.0
        and float(raw_time) <= 0.0
    ):
        return np.inf

    eos = getattr(solver, 'entropy_eos', None)
    if (
        any(not hasattr(solver, attr) for attr in _ARAGOG_SOLVER_ATTRS[2:])
        or (not hasattr(solver, '_solution') and not hasattr(solver, '_S0'))
        or eos is None
        or any(not hasattr(eos, attr) for attr in _ARAGOG_EOS_ATTRS)
    ):
        return _warn_invalid_tau_drain(interior_o)

    try:
        sol = getattr(solver, '_solution', None)
        if sol is not None and getattr(sol, 'y', None) is not None and np.size(sol.y) > 0:
            if not hasattr(solver, 'entropy_staggered'):
                return _warn_invalid_tau_drain(interior_o)
            s_block = np.asarray(getattr(solver, 'entropy_staggered'), dtype=float)
            if s_block.size == 0:
                return _warn_invalid_tau_drain(interior_o)
            s_vec = s_block[:, -1] if s_block.ndim > 1 else s_block
            s_top = float(s_vec.ravel()[-1])
        else:
            n_stag_raw = getattr(solver, '_n_stag', None)
            s0_raw = getattr(solver, '_S0', None)
            if n_stag_raw is None or s0_raw is None:
                return _warn_invalid_tau_drain(interior_o)
            n_stag = int(n_stag_raw)
            s0 = np.asarray(s0_raw, dtype=float).ravel()
            if s0.size == 0 or n_stag <= 0:
                return _warn_invalid_tau_drain(interior_o)
            if getattr(solver, '_core_bc', None) == 'gradient':
                s_top = float(s0[-1])
            else:
                s_top = float(s0[n_stag - 1] if n_stag <= s0.size else s0[-1])

        r_basic_raw = getattr(solver, '_r_basic_flat', None)
        vol_raw = getattr(solver, '_volume_flat', None)
        p_stag_raw = getattr(solver, '_P_stag_flat', None)
        if r_basic_raw is None or vol_raw is None or p_stag_raw is None:
            return _warn_invalid_tau_drain(interior_o, s_top=s_top)

        r_basic = np.asarray(r_basic_raw, dtype=float).ravel()
        vol_arr = np.asarray(vol_raw, dtype=float).ravel()
        p_stag = np.asarray(p_stag_raw, dtype=float).ravel()
        if r_basic.size == 0 or vol_arr.size == 0 or p_stag.size == 0:
            return _warn_invalid_tau_drain(interior_o, s_top=s_top)

        r_outer = float(r_basic[-1])
        vol_top = float(vol_arr[-1])
        p_top = float(p_stag[-1])
        area_s = 4.0 * math.pi * r_outer * r_outer
        dr_eff = vol_top / area_s if area_s > 0.0 else float('nan')
        t_surf = float(hf_row.get('T_surf', hf_row.get('T_magma', float('nan'))))
        follows = config.interior_energetics.surface_flux_law == 'follow'
        f_raw = first_heat_loss(hf_row) if follows else float(hf_row.get('F_atm', float('nan')))
        s_min = float(getattr(eos, 'S_min', float('nan')))

        if (
            not (
                math.isfinite(s_top)
                and math.isfinite(p_top)
                and math.isfinite(dr_eff)
                and math.isfinite(t_surf)
                and math.isfinite(f_raw)
                and math.isfinite(s_min)
            )
            or p_top <= 0.0
            or dr_eff <= 0.0
            or t_surf <= 0.0
        ):
            return _warn_invalid_tau_drain(
                interior_o, s_top=s_top, t_surf=t_surf, dr_eff=dr_eff
            )

        rho_top = float(
            np.asarray(eos.density(np.array([p_top]), np.array([s_top])), dtype=float).ravel()[
                0
            ]
        )
        cp_top = float(
            np.asarray(
                eos.heat_capacity(np.array([p_top]), np.array([s_top])), dtype=float
            ).ravel()[0]
        )
        phi_raw = float(
            np.asarray(
                eos.melt_fraction(np.array([p_top]), np.array([s_top])), dtype=float
            ).ravel()[0]
        )
        t_top = float(
            np.asarray(
                eos.temperature(np.array([p_top]), np.array([s_top])), dtype=float
            ).ravel()[0]
        )
        # Apply the same S_min + offset floor used by the lookahead trial.
        s_floor = s_min + _TAU_DRAIN_SOLID_S_OFFSET
        s_solid_probe = max(s_floor, min(s_top, _TAU_DRAIN_SOLID_S_CAP))
        cp_solid = float(
            np.asarray(
                eos.heat_capacity(np.array([p_top]), np.array([s_solid_probe])), dtype=float
            ).ravel()[0]
        )
    except (AttributeError, TypeError, ValueError, IndexError):
        return _warn_invalid_tau_drain(interior_o)

    if (
        not (
            math.isfinite(s_top)
            and math.isfinite(p_top)
            and math.isfinite(dr_eff)
            and math.isfinite(rho_top)
            and math.isfinite(cp_top)
            and math.isfinite(cp_solid)
            and math.isfinite(phi_raw)
            and math.isfinite(t_top)
            and math.isfinite(t_surf)
            and math.isfinite(f_raw)
        )
        or dr_eff <= 0.0
        or rho_top <= 0.0
        or cp_top <= 0.0
        or cp_solid <= 0.0
        or t_top <= 0.0
        or t_surf <= 0.0
    ):
        return _warn_invalid_tau_drain(
            interior_o,
            s_top=s_top,
            t_surf=t_surf,
            phi_raw=phi_raw,
            rho_top=rho_top,
            cp_top=cp_top,
            dr_eff=dr_eff,
        )

    phi_top = max(0.0, phi_raw)
    cp_eff = min(cp_top, cp_solid) if phi_top <= _TAU_DRAIN_PHI_SOLID_CP else cp_top

    aragog_cfg = config.interior_energetics.aragog
    eta_melt = float(aragog_cfg.top_cell_dt_rel_dT)
    eta_solid = float(aragog_cfg.top_cell_dt_rel_dT_solid)
    eta_eff = eta_solid + (eta_melt - eta_solid) * min(phi_top / _TAU_DRAIN_PHI_RAMP, 1.0)

    dt_allow_k = eta_eff * t_surf
    s_trial = max(s_top - (cp_eff * dt_allow_k) / t_top, s_floor)
    try:
        t_trial = float(
            np.asarray(
                eos.temperature(np.array([p_top]), np.array([s_trial])), dtype=float
            ).ravel()[0]
        )
    except (AttributeError, TypeError, ValueError, IndexError):
        return _warn_invalid_tau_drain(
            interior_o,
            s_top=s_top,
            t_surf=t_surf,
            phi_raw=phi_raw,
            rho_top=rho_top,
            cp_top=cp_top,
            dr_eff=dr_eff,
        )
    if not math.isfinite(t_trial) or t_trial <= 0.0:
        return _warn_invalid_tau_drain(
            interior_o,
            s_top=s_top,
            t_surf=t_surf,
            phi_raw=phi_raw,
            rho_top=rho_top,
            cp_top=cp_top,
            dr_eff=dr_eff,
        )

    dt_trial = t_top - t_trial
    cp_chord = (
        min(cp_eff, t_top * (s_top - s_trial) / dt_trial)
        if (dt_trial > dt_allow_k and s_top > s_trial)
        else cp_eff
    )
    f_abs = max(abs(f_raw), _TAU_DRAIN_F_MIN)
    return float((rho_top * cp_chord * dr_eff * dt_allow_k) / (f_abs * secs_per_year))


def _hf_from_iters(hf_all: pd.DataFrame, i1: int, i2: int):
    # Get helpfile rows for two different iterations

    # i2 must be larger than i1
    if i1 >= i2:
        log.error('Cannot compare helpfile rows (i1=%d  >=  i2=%d)' % (i1, i2))

    # Return HF rows at the requested iterations
    return dict(hf_all.iloc[i1]), dict(hf_all.iloc[i2])


def _estimate_solid(hf_all: pd.DataFrame, i1: int, i2: int) -> float:
    """
    Estimate the time remaining until the planet solidifies.
    """

    # HF at times
    h1, h2 = _hf_from_iters(hf_all, i1, i2)

    # Melt fractions
    p1 = h1['Phi_global']
    p2 = h2['Phi_global']

    # Check if planet has already solidified
    if p2 < SMALL:
        dt_solid = np.inf

    else:
        # Change in time and global melt frac
        dt = h2['Time'] - h1['Time']
        dp = p2 - p1

        # Estimate how long Δt until p=0
        if abs(dp / p2) < SMALL:
            dt_solid = np.inf
        else:
            #  dp/dt * Δt + p2 = 0    ->   Δt = -p2/(dp/dt)
            dt_solid = abs(-1.0 * p2 / (dp / dt))

    log.debug('Solidification expected in %.3e yrs' % dt_solid)

    return dt_solid


def _estimate_radeq(hf_all: pd.DataFrame, i1: int, i2: int) -> float:
    """
    Estimate the time remaining until the energy balance is achieved.

    With a flux that follows the surface (``F_atm_T_magma`` above 0) the heat loss is ``F_int``,
    the mean of a step, which belongs to the middle of its step. ``F_atm`` is the loss at the
    start of the next step; a small change of the gas in each step keeps it away from the heat
    sources, while the mean settles. The line through the 2 means can cross the balance before the
    last row, so the estimate is at least half the last step. The rows i1 - 1, i1 and i2 follow
    each other.
    """

    # HF at times
    h1, h2 = _hf_from_iters(hf_all, i1, i2)

    # Flux residuals
    follows = follows_surface(h2)
    loss = 'F_int' if follows else 'F_atm'
    f2 = h2[loss] - h2['F_tidal'] - h2['F_radio']
    f1 = h1[loss] - h1['F_tidal'] - h1['F_radio']

    # Check if planet is already at radeq
    if abs(f2) < SMALL:
        dt_radeq = np.inf

    else:
        # Change in time and global melt frac
        last_step = h2['Time'] - h1['Time']
        # with the step means, the time between the middles of the 2 steps
        dt = 0.5 * (h2['Time'] - hf_all['Time'].iloc[i1 - 1]) if follows else last_step
        df = f2 - f1

        # Estimate how long until f=0
        if abs(df / f2) < SMALL:
            dt_radeq = np.inf
        else:
            dt_radeq = abs(-1.0 * f2 / (df / dt))
            if follows:
                dt_radeq = max(dt_radeq - 0.5 * last_step, 0.5 * last_step)

    log.debug('Energy balance expected in %.3e yrs' % dt_radeq)

    return dt_radeq


def _estimate_escape(hf_all: pd.DataFrame, i1: int, i2: int) -> float:
    """
    Estimate the time remaining until the surface pressure is zero.
    """

    # HF at times
    h1, h2 = _hf_from_iters(hf_all, i1, i2)

    # Surface pressures of a flat layer: a change of the gas mass factor is no escape
    p1 = h1['P_surf'] * (h1.get('atm_mass_factor_used') or 1.0)
    p2 = h2['P_surf'] * (h2.get('atm_mass_factor_used') or 1.0)

    # Check if the atmosphere has already escaped (guards the dp/p2 division
    # below, which is 0/0 -> nan when P_surf reaches exactly zero).
    if p2 < SMALL:
        dt_escape = np.inf

    else:
        # Change in time and surface pressure
        dt = h2['Time'] - h1['Time']
        dp = p2 - p1

        # Estimate how long Δt until p=0
        if abs(dp / p2) < SMALL:
            # already escaped
            dt_escape = np.inf
        else:
            #  dp/dt * Δt + p2 = 0    ->   Δt = -p2/(dp/dt)
            dt_escape = abs(-1.0 * p2 / (dp / dt))

    log.debug('Escape expected in %.3e yrs' % dt_escape)

    return dt_escape


def _estimate_bolscale(hf_all: pd.DataFrame, config: Config) -> float:
    """
    Estimate the time remaining until the bolometric scaling begins or ends.

    This ensures that the timestep does not skip over the bolometric scaling
    period, if the period is small and the timestep is large.

    Arguments
    ----------
    hf_all : pd.DataFrame
        Dataframe containing simulation variables
    config : Config
        Configuration object

    Returns
    ----------
    dt_bolscale : float
        Time remaining until bolometric scaling begins or ends [years].
    """

    dt_bolscale = np.inf

    # Trivial case: bolometric scaling is not enabled
    if config.star.bol_scale == 1.0 or config.star.bol_scale_start is None:
        log.debug('Bolometric scaling is disabled')
        return dt_bolscale

    # Stellar age now, and the start/end of bolometric scaling
    age_now = hf_all.iloc[-1].get('age_star', 0.0)
    age_ini = config.star.bol_scale_start * 1e9
    age_end = age_ini + config.star.bol_scale_duration * 1e9

    # Before bolometric scaling begins
    if age_now < age_ini:
        dt_bolscale = abs(age_ini - age_now)
        log.debug('Bolometric scaling starts in %.3e yrs' % dt_bolscale)

    # During bolometric scaling
    elif age_now < age_end:
        dt_bolscale = abs(age_end - age_now)
        log.debug('Bolometric scaling ends in %.3e yrs' % dt_bolscale)

    return dt_bolscale


def _since_last_impact(
    hf_all: pd.DataFrame | None, time: float
) -> tuple[pd.DataFrame | None, float]:
    """
    Rows and time since the last giant impact.

    Parameters
    ----------
    hf_all : pd.DataFrame or None
        Committed helpfile rows.
    time : float
        Model time [yr].

    Returns
    -------
    rows : pd.DataFrame or None
        The rows from the impact row on, or all rows without an impact.
    elapsed : float
        Time since the impact row [yr], or ``time`` without an impact.
    """
    if hf_all is None or 'n_impacts_applied' not in hf_all.columns:
        return hf_all, time
    count = hf_all['n_impacts_applied']
    if not count.max() > 0:
        return hf_all, time
    rows = hf_all.iloc[count.argmax() :]  # the count never falls
    return rows, time - float(rows['Time'].iloc[0])


def next_step(
    config: Config,
    dirs: dict,
    hf_row: dict,
    hf_all: pd.DataFrame,
    step_sf: float,
    interior_o=None,
) -> float:
    """
    Determine the size of the next interior time-step.

    Each attempt reads the last accepted count and proposes the count
    for the next step in ``interior_o.dt_hysteresis_next``. A slowdown
    resets it to ``hysteresis_iters``, a hold leaves it unchanged,
    a speed-up uses one count even if another limit shortens the step, and
    a step of ``dt.initial`` clears it.

    A giant impact starts the control again. From the impact row on, the
    steps are ``dt.initial`` until the window has filled, the comparisons
    read no row from before the impact, and the ``minimum_rel`` floor and the
    proportional step count the time from the impact. The atmosphere of a
    freshly melted surface radiates 1e5 W m-2 and more, and the interior holds
    that flux over a step, so a step of the size before the impact would lose
    the heat of the impact at once.

    Parameters
    -----------
        config : dict
            Dictionary of configuration options
        dirs : dict
            Dictionary of directories
        hf_row : dict
            Dictionary containing simulation variables for current iteration
        hf_all : pd.DataFrame
            Dataframe containing simulation variables (now and historic)
        step_sf : float
            Scale factor to apply to step size
        interior_o : Interior_t, optional
            Interior state with the step limits and hysteresis count.
            Without it the controller does not apply hysteresis.

    Returns
    -----------
        dtswitch : float
            Optimal step size [years].
    """

    # Adaptive-controller knobs (config-driven; defaults are
    # LBAVG=3, SFINC=1.6, SFDEC=0.8).
    dt_window = int(config.params.dt.window)
    dt_sfinc = float(config.params.dt.scale_incr)
    dt_sfdec = float(config.params.dt.scale_decr)

    # The comparisons below read no row that a melt level of the lowest cell cut short.
    all_rows = hf_all
    hf_all, rest = split_level_rows(all_rows, float(hf_row['Time']))

    hyst_remaining = getattr(interior_o, 'dt_hysteresis_remaining', 0)
    if interior_o is not None:
        interior_o.dt_hysteresis_next = hyst_remaining

    hf_all, t_since_impact = _since_last_impact(hf_all, float(hf_row['Time']))
    dtfloor = config.params.dt.minimum + config.params.dt.minimum_rel * t_since_impact
    if rest > 0.0:
        dtswitch = rest
        log.info('Time-stepping intent: rest of a step cut at a melt level')

    # First years, use small step
    elif hf_row['Time'] < 2.0:
        dtswitch = 1.0
        log.info('Time-stepping intent: static')

    elif dt_window + 3 >= len(hf_all['Time']):
        dtswitch = config.params.dt.initial
        if interior_o is not None:
            interior_o.dt_hysteresis_next = 0
        log.info('Time-stepping intent: initial')

    else:
        i2 = -1
        i1 = -2
        i0 = i1 - dt_window

        # Proportional time-step calculation
        if config.params.dt.method == 'proportional':
            log.info('Time-stepping intent: proportional')
            dtswitch = t_since_impact / config.params.dt.propconst

        # Dynamic time-step calculation
        elif config.params.dt.method == 'adaptive':
            dtprev = float(hf_all.iloc[-1]['Time'] - hf_all.iloc[-2]['Time'])
            # A row that took its fluxes from the last converged solve cannot show that
            # the flux settled, so the step starts from the last one and does not grow.
            carried = (
                'atm_fluxes_carried' in hf_all and hf_all['atm_fluxes_carried'].iloc[-1] == 1.0
            )
            # Try to maintain a minimum step size of dt_initial at first
            if t_since_impact <= config.params.dt.initial and not carried:
                dtprev = config.params.dt.initial
            log.debug('Previous step size: %.2e yr' % dtprev)

            # Change in F_atm
            F_atm_2 = hf_all['F_atm'].iloc[i2]
            F_atm_1 = np.median(hf_all['F_atm'].iloc[i0:i1])
            F_atm_12 = abs(F_atm_2 - F_atm_1)

            # Change in global melt fraction
            phi_2 = hf_all['Phi_global'].iloc[i2]
            phi_1 = np.median(hf_all['Phi_global'].iloc[i0:i1])
            phi_12 = abs(phi_2 - phi_1)

            # Determine new time-step given the tolerances
            dt_rtol = config.params.dt.rtol
            dt_atol = config.params.dt.atol
            # dF_max [W m-2]; with 'follow' at least the change of the flux over SETTLED_DT_MAGMA
            dF_max = dt_rtol * abs(F_atm_2) + dt_atol
            if config.interior_energetics.surface_flux_law == 'follow':
                dF_max = max(dF_max, hf_all['F_atm_slope'].iloc[i2] * SETTLED_DT_MAGMA)
            speed_up = F_atm_12 < dF_max and phi_12 < dt_rtol * abs(phi_2) + dt_atol

            sfinc_effective = dt_sfinc
            if hyst_remaining > 0:
                sfinc_effective = min(float(config.params.dt.hysteresis_sfinc), dt_sfinc)
                log.info(
                    'Time-stepping: hysteresis active (%d speed-ups remaining), '
                    'using gentler sfinc=%.2f instead of %.2f',
                    hyst_remaining,
                    sfinc_effective,
                    dt_sfinc,
                )

            if speed_up and carried:
                dtswitch = dtprev
                log.info(
                    'Time-stepping intent: hold (fluxes carried from the last converged solve)'
                )
            elif speed_up:
                dtswitch = dtprev * sfinc_effective
                log.info('Time-stepping intent: speed up')
                if hyst_remaining > 0:
                    interior_o.dt_hysteresis_next = hyst_remaining - 1
            else:
                dtswitch = dtprev * dt_sfdec
                log.info('Time-stepping intent: slow down')
                # Arm the hysteresis timer on every slow-down.
                if interior_o is not None:
                    interior_o.dt_hysteresis_next = int(config.params.dt.hysteresis_iters)

            # Do not allow step size to exceed predicted point of termination
            if config.params.stop.solid.enabled:
                dtswitch = min(dtswitch, _estimate_solid(hf_all, i1, i2))
            if config.params.stop.radeqm.enabled:
                dtswitch = min(dtswitch, _estimate_radeq(hf_all, i1, i2))
            if config.params.stop.escape.enabled:
                dtswitch = min(dtswitch, _estimate_escape(hf_all, i1, i2) * 1.1)

        # Always use the maximum time-step, which can be adjusted in the cfg file
        elif config.params.dt.method == 'maximum':
            log.info('Time-stepping intent: maximum')
            dtswitch = config.params.dt.maximum

        # Handle all other inputs
        else:
            UpdateStatusfile(dirs, 20)
            raise ValueError(f'Invalid time-stepping method: {config.params.dt.method}')

        # Minimum step size. Applies to every dynamic-stepping method
        # (proportional, adaptive, maximum); the static (Time < 2 yr) and
        # initial branches keep their explicit config value and are not
        # floored to dt.minimum before the retry scaling is applied.
        dtswitch = max(dtswitch, dtfloor)

    # Keep the loss of the next step within the escape cap. Applied to every branch,
    # because escape can be running during the static and initial ones.
    esc_dt_limit = (
        getattr(interior_o, 'escape_dt_limit', float('inf'))
        if interior_o is not None
        else float('inf')
    )
    if np.isfinite(esc_dt_limit) and esc_dt_limit < dtswitch:
        # The escape limit may go below dt.minimum, but only by a bounded
        # factor: the floor otherwise overrides it on almost every step the cap
        # binds on, while an unbounded shrink produces a step no run finishes.
        esc_floor = config.params.dt.minimum * float(config.escape.step_dt_floor_frac)
        allowed = max(esc_dt_limit, esc_floor)
        if allowed < dtswitch:
            log.info(
                'Time-stepping: escape limits dt to %.2e yr instead of %.2e yr; the last rate '
                'removes the per-step cap in %.2e yr',
                allowed,
                dtswitch,
                esc_dt_limit,
            )
            dtswitch = allowed
        if esc_dt_limit < esc_floor:
            log.warning(
                'Escape asked for a step of %.2e yr, below the escape floor of '
                '%.2e yr; the loss stays capped and the run-down is spread over '
                'more steps than the rate implies.',
                esc_dt_limit,
                esc_floor,
            )

    # Do not allow step size to skip bolometric scaling start/stop
    if hf_all is not None:
        # Clamp dtswitch
        dt_bolscale = _estimate_bolscale(all_rows, config)
        dtswitch = min(dtswitch, dt_bolscale)

        # Record the timestep as having been clamped
        if interior_o is not None:
            interior_o.timestep_clamped = bool(dt_bolscale <= dtswitch)

    # Apply the SPIDER-retry step scale factor uniformly to all branches.
    # In the "static" (Time < 2 yr) and "initial" branches, step_sf is
    # applied so each retry actually shrinks dt rather than reusing the
    # same macro step with only tightened tolerances. See
    # next_step_retry notes in spider.py (max_attempts = 8).
    dtswitch *= step_sf

    # Always enforce the absolute maximum (with optional time-fraction allowance)
    dtmaximum = config.params.dt.maximum
    dtmaximum += config.params.dt.maximum_rel * hf_row['Time']

    # Limit overshoot of the final time (#676): the step ends at stop.time.maximum, or
    # less than 1 yr past it by the floor that keeps tiny remainders from collapsing dt;
    # the impact snap-forward below can extend a step by up to 1e-3 yr more.
    if config.params.stop.time.enabled:
        maxtime = config.params.stop.time.maximum
        dtmaximum = min(dtmaximum, max(1.0, float(maxtime - hf_row['Time'])))

    dtswitch = min(dtswitch, dtmaximum)

    # Mushy-regime dt cap: tightens dt when actively solidifying
    # because phase-boundary Jgrav + rheology contrast creates
    # stiffness cliffs that the output-based adaptive controller
    # cannot detect in advance. Active when:
    #   (1) mushy_maximum > 0 in the config (feature enabled),
    #   (2) Phi_global is inside the mushy band
    #       (stop.solid.phi_crit < Phi_global < mushy_upper).
    # Read from hf_row so it reflects the freshly-updated interior
    # state from the current iteration, not the previous one.
    mushy_max = float(config.params.dt.mushy_maximum)
    if mushy_max > 0.0:
        phi_now = float(hf_row.get('Phi_global', 1.0))
        phi_floor = float(config.params.stop.solid.phi_crit)
        phi_ceiling = float(config.params.dt.mushy_upper)
        if phi_floor < phi_now < phi_ceiling:
            if dtswitch > mushy_max:
                log.info(
                    'Time-stepping: mushy cap active '
                    '(Phi_global=%.4f in (%.3f, %.3f)), '
                    'capping dt at %.2e yr (was %.2e yr)',
                    phi_now,
                    phi_floor,
                    phi_ceiling,
                    mushy_max,
                    dtswitch,
                )
                dtswitch = mushy_max

    # Evection-resonance dt cap: mirrors the mushy-regime cap above, for a
    # different stiffness source. Computed and exported by
    # proteus.orbit.satellite.evolve_orbit_satellite -- see
    # _estimate_evection_dt_cap_yr's own docstring there for the physical
    # reasoning (tidal-mode-window coverage, not just orbital-state
    # smoothness) and why the whole mechanism (rate cap AND the evection-
    # scoped growth limiter that used to sit here, with its own cooldown
    # counter) is computed in orbit now: this is the ONLY evection-related
    # read left in next_step, a single precomputed value folded into
    # dtswitch like any other cap.
    #
    # `evection_dt_cap_yr` is a registered helpfile column, so
    # ZeroHelpfileRow() has already initialised it to 0.0 in hf_row before
    # orbit ever runs (e.g. no planet_satellite_model configured, or the
    # very first iteration) -- NOT np.inf, unlike the in-memory default
    # `_estimate_evection_dt_cap_yr` itself returns. A genuine computed
    # cap can never be <= 0.0 (every bound it folds together is strictly
    # positive whenever finite), so <= 0.0 unambiguously means "not yet
    # computed", treated as no cap.
    evection_cap = float(hf_row.get('evection_dt_cap_yr', np.inf))
    if evection_cap <= 0.0:
        evection_cap = np.inf
    if np.isfinite(evection_cap) and dtswitch > evection_cap:
        log.info(
            'Time-stepping: evection cap active, capping dt at %.2e yr (was %.2e yr)',
            evection_cap,
            dtswitch,
        )
        dtswitch = evection_cap

    # Top-cell sensible-heat drain cap for Aragog, floored at the escape step floor.
    ie_cfg = getattr(config, 'interior_energetics', None)
    aragog_drain_limit_active = (
        getattr(ie_cfg, 'module', None) == 'aragog'
        and getattr(getattr(ie_cfg, 'aragog', None), 'top_cell_dt_limit', False) is True
    )
    tau_drain = float('inf')
    if aragog_drain_limit_active:
        if interior_o is not None:
            interior_o._tau_drain_cap_valid = False
        tau_drain = _estimate_tau_drain(config, hf_row, interior_o)
        if np.isfinite(tau_drain) and tau_drain > 0.0:
            esc_floor = config.params.dt.minimum * config.escape.step_dt_floor_frac
            dt_drain = max(esc_floor, tau_drain)
            if dtswitch > dt_drain:
                log.info(
                    'Time-stepping: top-cell drain cap active, capping dt at %.2e yr '
                    '(tau_drain=%.2e yr, was %.2e yr)',
                    dt_drain,
                    tau_drain,
                    dtswitch,
                )
                dtswitch = dt_drain

    # a_Fe cap (redox tracker): scale the next step by dt.afe_max_rel_change over the
    # last relative change of a_fe_max_mantle, floored like the impact alignment
    # below so a jump not set by dt cannot drive dt to zero. Needs metal_saturation.
    afe_target = float(config.params.dt.afe_max_rel_change)
    if (
        afe_target > 0.0
        and config.planet.interior_chem.metal_saturation
        and hf_all is not None
        and 'a_fe_max_mantle' in hf_all.columns
        and len(hf_all['Time']) >= 2
    ):
        a_prev = float(hf_all['a_fe_max_mantle'].iloc[-2])
        a_last = float(hf_all['a_fe_max_mantle'].iloc[-1])
        dt_prev_afe = float(hf_all['Time'].iloc[-1] - hf_all['Time'].iloc[-2])
        if a_prev > 0.0 and a_last > 0.0 and dt_prev_afe > 0.0:
            rel_change = abs(a_last - a_prev) / a_prev
            if rel_change > afe_target:
                log.debug('a_Fe changed by %.2f%% over the last step', 100.0 * rel_change)
            if rel_change > 0.0:
                dt_afe = dt_prev_afe * afe_target / rel_change
                dt_afe = max(dt_afe, dtfloor)
                if dtswitch > dt_afe:
                    log.info(
                        'Time-stepping: a_Fe cap active (a_Fe changed by %.2f%% over the '
                        'last %.2e yr, target %.1f%%), capping dt at %.2e yr (was %.2e yr)',
                        100.0 * rel_change,
                        dt_prev_afe,
                        100.0 * afe_target,
                        dt_afe,
                        dtswitch,
                    )
                    dtswitch = dt_afe

    # On retries (step_sf < 1) in the static/initial branches we
    # deliberately allow dt to fall below dt.minimum; the whole point of
    # a retry is to shrink the step below what would otherwise be allowed.
    # In the adaptive branch, min has already been enforced before retry
    # scaling, so there is no additional floor to apply here.

    # Growth-rate cap relative to previous successful step. Prevents
    # large dt jumps that push stiff solvers past their error-test
    # margin (e.g. the 10 yr -> 100 yr jump that occasionally wedges
    # CVODE in Aragog at the molten-to-mushy transition).
    max_growth = float(config.params.dt.max_growth_factor)
    if max_growth > 0.0 and hf_all is not None and len(hf_all['Time']) >= 2:
        dt_prev_actual = float(hf_all['Time'].iloc[-1] - hf_all['Time'].iloc[-2])
        if dt_prev_actual > 0.0:
            dt_capped = dt_prev_actual * max_growth
            if dtswitch > dt_capped:
                log.info(
                    'Time-stepping: growth cap active '
                    '(max_growth_factor=%.2f, dt_prev=%.2e yr), '
                    'capping dt at %.2e yr (was %.2e yr)',
                    max_growth,
                    dt_prev_actual,
                    dt_capped,
                    dtswitch,
                )
                dtswitch = dt_capped

    # A step reaching the next impact lands on it, cut to dt/ceil(dt/ceiling) with
    # impact_maximum set; one ending within the snapshot-name resolution short of it
    # is extended onto it. The landing step can be shorter than dtfloor.
    if interior_o is not None and np.isfinite(interior_o.t_next_impact):
        dt_to_impact = interior_o.t_next_impact - hf_row['Time']
        if 0.0 < dt_to_impact - dtswitch <= SUBYEAR_TIME_RESOLUTION and not (
            config.params.stop.time.enabled
            and hf_row['Time'] + dtswitch >= config.params.stop.time.maximum
        ):
            dtswitch = dt_to_impact
        impact_ceiling = float(config.params.dt.impact_maximum)
        if impact_ceiling > 0.0:
            ceiling = max(impact_ceiling, dtfloor)
            if dtswitch >= dt_to_impact > ceiling:
                dt_to_impact /= math.ceil(dt_to_impact / ceiling)
        if dtswitch > dt_to_impact:
            log.info(
                'Time-stepping: impact landing at %.4e yr, capping dt at %.2e yr (was %.2e yr)',
                interior_o.t_next_impact,
                dt_to_impact,
                dtswitch,
            )
            dtswitch = dt_to_impact

    if (
        aragog_drain_limit_active
        and interior_o is not None
        and np.isfinite(tau_drain)
        and tau_drain > 0.0
    ):
        interior_o._tau_drain_cap_valid = bool(dtswitch <= tau_drain)

    log.info('New time-step target is %.2e years' % dtswitch)
    return dtswitch
