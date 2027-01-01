# Contains routines for model termination and convergence

# Import utils-specific modules
from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from proteus.atmos_clim.flux_slope import SETTLED_DT_MAGMA, follows_surface
from proteus.utils.constants import R_earth
from proteus.utils.helper import UpdateStatusfile, format_subyear_time

if TYPE_CHECKING:
    import pandas as pd

    from proteus import Proteus
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)


# Summarise convergence criteria
def print_termination_criteria(config: Config):
    log.info('Active termination criteria')

    def _print_criterion(state, msg):
        log.info(f'    {msg:16} {"✔" if state else "✗"}  ')

    # Optionally enabled:
    _print_criterion(config.params.stop.solid.enabled, 'Solidification')
    _print_criterion(config.params.stop.radeqm.enabled, 'Energy balance')
    _print_criterion(config.params.stop.escape.enabled, 'Volatile escape')
    _print_criterion(config.params.stop.time.enabled, 'Maximum time')
    _print_criterion(config.params.stop.iters.enabled, 'Maximum loops')
    _print_criterion(config.params.stop.clock.enabled, 'Maximum runtime')

    # Always enabled:
    _print_criterion(True, 'Keepalive file')

    # Re-emit the prevent_warming advisory in proteus_00.log. The same
    # advisory fires from the config validator at config-load time (so it
    # appears in stderr / launch logs), but the run logfile is opened
    # later by setup_logger and would otherwise miss it.
    if config.planet.prevent_warming:
        log.warning('planet.prevent_warming = true')
        log.warning(
            '    T_magma is forced to monotonically'
            'decrease each iteration, which can hide energy non-conservation.'
            'Enable only for known strictly-cooling regimes.'
        )


# Print message in common format
def _msg_termination(msg: str):
    log.info('')
    log.info(f'===> {msg}! <===')
    log.info('')


def _interior_failed(row: dict | pd.Series) -> bool:
    """Tell if the interior solve of a helpfile row failed."""
    return row.get('interior_converged', 0.0) == -1.0


def _report_interior_stop(
    handler: Proteus, code: int, message: str, criterion: str, failed: bool
) -> None:
    """Report a stop with ``code``, or with 21 and the criterion after a failed interior solve."""
    if failed:
        message = f'{criterion} reached after a failed interior solve'
        UpdateStatusfile(handler.directories, 21, reason=message)
    else:
        UpdateStatusfile(handler.directories, code)
    _msg_termination(message)


# Solidified condition
def _check_solid(handler: Proteus) -> bool:
    log.debug('Check solidification')
    phi_crit = handler.config.params.stop.solid.phi_crit
    if handler.hf_row['Phi_global'] <= phi_crit:
        failed = _interior_failed(handler.hf_row)
        if failed and handler.finished_prev:
            # Strict mode: a solved first row at the limit decides.
            first = handler.hf_all.iloc[-2]
            failed = _interior_failed(first) or not first['Phi_global'] <= phi_crit
        _report_interior_stop(handler, 10, 'Planet solidified!', 'Solidification limit', failed)
        return True
    return False


# Energy balance condition
def _check_radeqm(handler: Proteus) -> bool:
    log.debug('Check energy balance / radeqm')

    # The fluxes of a rejected solve, its own or carried ones, cannot show a balance.
    if handler.hf_row.get('atm_converged', 1.0) == -1.0:
        log.debug('    skipped: the atmosphere solve of this row did not converge')
        return False
    # The next row puts the gas onto the shell of the column: other pressure, other heat loss
    if handler.hf_row.get('atm_mass_unsettled', 0.0):
        log.debug('    skipped: the gas mass of this row does not fit its column')
        return False
    # Without an interior step F_int is the loss of the row before.
    row = handler.hf_row
    follows = follows_surface(row)
    if follows and row['interior_converged'] == -1.0:
        log.debug('    skipped: the interior step of this row failed')
        return False

    # Balance: the heat loss equals the tidal and radiogenic heat. A loss that follows the surface
    # settles inside the step, so its step mean F_int is the loss. F_atm, of the mantle after the
    # step, can then differ from the sources by its change over SETTLED_DT_MAGMA.
    F_loss = row['F_int'] if follows else row['F_atm']
    F_eps = F_loss - row['F_tidal'] - row['F_radio']
    F_ref = (
        abs(F_loss) * handler.config.params.stop.radeqm.rtol
        + handler.config.params.stop.radeqm.atol
    )
    log.debug('    val, req = %.3e, %.3e  W m-2' % (F_eps, F_ref))

    balanced = abs(F_eps) <= F_ref
    if follows:
        F_eps_next = row['F_atm'] - row['F_tidal'] - row['F_radio']
        F_ref_next = max(F_ref, row['F_atm_slope'] * SETTLED_DT_MAGMA)
        log.debug('    next step: val, req = %.3e, %.3e  W m-2' % (F_eps_next, F_ref_next))
        # A mantle at rest passes on the heat of its core. While the core gives heat that F_int does
        # not hold, the mantle still changes below a still top layer.
        F_core = row['F_cmb'] * (row['R_core'] / row['R_int']) ** 2
        log.debug('    heat of the core: val, req = %.3e, %.3e  W m-2' % (F_core, F_ref))
        balanced &= abs(F_eps_next) <= F_ref_next and abs(F_core) <= F_ref
    if balanced:
        UpdateStatusfile(handler.directories, 14)
        _msg_termination('Planet has reached global energy balance')
        return True

    # Simulation when wants to warm up but cannot do so
    if handler.config.planet.prevent_warming and (F_eps < 0):
        UpdateStatusfile(handler.directories, 14)
        _msg_termination('Planet is no longer cooling')
        return True

    return False


# Volatiles have escaped
def _check_escape(handler: Proteus) -> bool:
    log.debug('Check escape')

    P_surf = handler.hf_row['P_surf']
    P_stop = handler.config.params.stop.escape.p_stop
    log.debug('    val, req = %.3e, %.3e  bar' % (P_surf, P_stop))

    if P_surf <= P_stop:
        UpdateStatusfile(handler.directories, 15)
        _msg_termination('Atmosphere has escaped')
        return True

    return False


def stop_o_trace_spent(handler: Proteus, exc) -> None:
    """End the run with status 19 on an ``OxygenTraceSpent`` from the outgassing solve.

    The step that raised is dropped: ``hf_row`` returns to the last helpfile row, which
    the end-of-run snapshots then carry. The interior snapshots and stellar spectra the
    step wrote move to ``.incomplete`` names, and ``o_trace_stop`` tells the end of the
    run not to write the interior state, which is a step ahead of that row. A tides file of
    the dropped step (``<year>_obliqua.nc``) moves aside too, unless it has the whole-year
    name of the kept row.
    """
    from proteus.utils.coupler import (
        set_aside_after,
        set_aside_interior_after,
        spectrum_time,
    )

    log.warning(
        'The O budget the solve sees (the total less trapped mass, and less held '
        'condensate under outgas.prevent_desaturation) is %.3e kg, at or below %.1e kg, '
        'under planet.fO2_source = "from_O_budget"; the run stops before the outgassing '
        'solve.',
        exc.o_kg,
        exc.o_min,
    )
    handler.hf_row = handler.hf_all.iloc[-1].to_dict()
    handler.o_trace_stop = True
    UpdateStatusfile(handler.directories, 19)
    _msg_termination('Volatile oxygen is spent')
    handler.finished_prev = True
    handler.finished_both = True
    data, kept = handler.directories['output/data'], handler.hf_row['Time']
    set_aside_interior_after(data, kept, handler.config.interior_energetics.module)
    spec = spectrum_time(handler.hf_row)
    set_aside_after(data, spec, '.sflux', [format_subyear_time(spec) + '.sflux'])
    set_aside_after(data, kept, '_obliqua.nc', ['%.0f_obliqua.nc' % kept])


# Planet has disintegrated
def _check_separation(handler: Proteus) -> bool:
    log.debug('Check separation')

    separation = handler.hf_row['separation']
    roche_limit = handler.hf_row['roche_limit']
    offset = handler.config.params.stop.disint.offset_roche
    log.debug('    sep, roc = %.3e, %.3e  m' % (separation, roche_limit - offset))

    if separation <= roche_limit + offset:
        UpdateStatusfile(handler.directories, 16)
        _msg_termination('Planet has disintegrated')
        return True

    return False


def _check_spinrate(handler: Proteus) -> bool:
    log.debug('Check spin rate')

    axial_period = handler.hf_row['axial_period']
    breakup_period = handler.hf_row['breakup_period']
    offset = handler.config.params.stop.disint.offset_spin
    log.debug('    axr, bur = %.3e, %.3e  s' % (axial_period, breakup_period))

    if axial_period <= breakup_period + offset:
        UpdateStatusfile(handler.directories, 16)
        _msg_termination('Planet has disintegrated')
        return True

    return False


def _check_satellite(handler: Proteus) -> bool:
    log.debug('Check satellite')

    sma = handler.hf_row['semimajorax_sat']
    sma_max = handler.config.params.stop.satellite.sma_max * R_earth
    log.debug('    sma, sma_max = %.3e, %.3e  m' % (sma, sma_max))

    if sma >= sma_max:
        UpdateStatusfile(handler.directories, 17)
        _msg_termination('Satellite reached escape semimajor axis')
        return True

    return False


def _check_satellite_separation(handler: Proteus) -> bool:
    log.debug('Check satellite separation')

    separation_sat = handler.hf_row['separation_sat']
    roche_limit_sat = handler.hf_row['roche_limit_sat']
    offset = handler.config.params.stop.disint_sat.offset_roche
    log.debug('    sep, roc = %.3e, %.3e  m' % (separation_sat, roche_limit_sat - offset))

    if separation_sat <= roche_limit_sat + offset:
        UpdateStatusfile(handler.directories, 18)
        _msg_termination('Satellite has disintegrated')
        return True

    return False


def _check_satellite_spinrate(handler: Proteus) -> bool:
    log.debug('Check satellite spin rate')

    axial_period_sat = handler.hf_row['axial_period_sat']
    breakup_period_sat = handler.hf_row['breakup_period_sat']
    offset = handler.config.params.stop.disint_sat.offset_spin
    log.debug('    axr, bur = %.3e, %.3e  s' % (axial_period_sat, breakup_period_sat))

    if axial_period_sat <= breakup_period_sat + offset:
        UpdateStatusfile(handler.directories, 18)
        _msg_termination('Satellite has disintegrated')
        return True

    return False


# Maximum time
def _check_maxtime(handler: Proteus) -> bool:
    log.debug('Check maximum time')

    if handler.hf_row['Time'] >= handler.config.params.stop.time.maximum:
        failed = _interior_failed(handler.hf_row)
        _report_interior_stop(handler, 13, 'Target time reached', 'Target time', failed)
        return True
    return False


# Minimum time (return true when exit is allowed)
def _check_mintime(handler: Proteus, finished: bool) -> bool:
    log.debug('Check minimum time')

    if handler.hf_row['Time'] < handler.config.params.stop.time.minimum:
        if finished:
            # Model thinks that it is done
            log.warning('Minimum integration time has not been reached')
            log.warning('    Model will continue')
            UpdateStatusfile(handler.directories, 1)
        return False  # do not exit
    return True


# Maximum iterations
def _check_maxiter(handler: Proteus) -> bool:
    log.debug('Check maximum iterations')

    if handler.loops['total'] > handler.loops['total_loops']:
        UpdateStatusfile(handler.directories, 12)
        _msg_termination('Maximum number of iterations reached')
        return True
    return False


# Minimum iterations (return true when exit is allowed)
def _check_miniter(handler: Proteus, finished: bool) -> bool:
    log.debug('Check minimum iterations')

    # Number of iterations not reached
    if handler.loops['total'] <= handler.loops['total_min']:
        if finished:
            # Model thinks that it is done
            log.warning('Minimum number of iterations has not been reached')
            log.warning('    Model will continue')
            UpdateStatusfile(handler.directories, 1)
        return False  # do not exit
    return True


# Maximum clock runtime
def _check_clock(handler: Proteus) -> bool:
    log.debug('Check maximum clock runtime')

    if handler.hf_row['runtime'] >= handler.config.params.stop.clock.maximum:
        UpdateStatusfile(handler.directories, 11)
        _msg_termination('Maximum clock runtime reached')
        return True
    return False


def _check_keepalive(handler: Proteus) -> bool:
    log.debug('Check keepalive file')

    if not os.path.exists(handler.lockfile):
        UpdateStatusfile(handler.directories, 25)
        _msg_termination('Model termination was requested')
        return True
    return False


def check_termination(handler: Proteus) -> bool:
    """**Decide if the model should stop or not.**

    This function checks numerical and physical criteria for model termination.
    It is called at the end of each iteration, and returns a boolean
    indicating whether the model should terminate.

    The criteria are evaluated in priority order, and the first criterion that
    is satisfied will trigger termination.

    The check can be performed 'strictly' or 'non-strictly'.
    In strict mode, the model must satisfy the termination criteria for two
    consecutive iterations before it will terminate.

    Parameters
    --------------
    - handler: Proteus
        Proteus instance

    Returns
    --------------
    - finished: bool
        Should the model terminate now?
    """

    # Quantify model state at this iteration
    finished = False
    handler.finished_both = False

    # ------------------------
    # 1) Should exit immediately if keepalive file is removed,
    #    regardless of the other criteria.

    if _check_keepalive(handler):
        handler.finished_both = True
        handler.finished_prev = True
        return True

    # ------------------------
    # 2) Check physical criteria which are enabled by user.
    #    These correspond to measures for the 'real' state of the planet.

    # Planet reached certain age (since initial time)
    if handler.config.params.stop.time.enabled:
        finished = finished or _check_maxtime(handler)

    # Mantle solidified (global melt fraction below threshold)
    if handler.config.params.stop.solid.enabled:
        finished = finished or _check_solid(handler)

    # Radiative equilibrium (balance between production and net outgoing flux)
    if handler.config.params.stop.radeqm.enabled:
        finished = finished or _check_radeqm(handler)

    # Atmosphere escaped (surface pressure below threshold)
    if handler.config.params.stop.escape.enabled:
        finished = finished or _check_escape(handler)

    # Two criteria for planet disintegration
    if handler.config.params.stop.disint.enabled:
        # Orbiting within Roche limit (tidal disruption when close to star)
        if handler.config.params.stop.disint.roche_enabled:
            finished = finished or _check_separation(handler)

        # Spinning faster than breakup rate (centrifugal disruption)
        if handler.config.params.stop.disint.spin_enabled:
            finished = finished or _check_spinrate(handler)

    # Two criteria for satellite disintegration
    if handler.config.params.stop.disint_sat.enabled:
        # Orbiting within Roche limit (tidal disruption when close to planet)
        if handler.config.params.stop.disint_sat.roche_enabled:
            finished = finished or _check_satellite_separation(handler)

        # Spinning faster than breakup rate (centrifugal disruption)
        if handler.config.params.stop.disint_sat.spin_enabled:
            finished = finished or _check_satellite_spinrate(handler)

    # Satellite escaped
    if handler.config.params.stop.satellite.enabled:
        finished = finished or _check_satellite(handler)

    # ------------------------
    # 3) Check resource-based criteria, set by user according to the
    #    available the machine / job. These are not physical criteria.

    # Maximum loops reached
    if handler.config.params.stop.iters.enabled:
        finished = finished or _check_maxiter(handler)

    # Maximum clock runtime reached
    if handler.config.params.stop.clock.enabled:
        finished = finished or _check_clock(handler)

    # ------------------------
    # 4) Handle *minimum* criteria, which PREVENT model exiting until
    #    they have been satisfied by the simulation.

    # Minimum simulation physical time reached (since initial time)
    if handler.config.params.stop.time.enabled:
        finished = finished and _check_mintime(handler, finished)

    # Minimum number of iterations reached (numerical check)
    if handler.config.params.stop.iters.enabled:
        finished = finished and _check_miniter(handler, finished)

    # ------------------------
    # Now, decide whether model should terminate 'strictly' or not.
    if not handler.config.params.stop.strict:
        # This iteration satisfied the criteria
        if finished:
            handler.finished_prev = True
            handler.finished_both = True
            log.info('Termination criteria satisfied')
            log.debug('Model will exit')
            return True

    # Strict check (criteria satisfied for two sequential iterations)
    else:
        # previous iteration satisfied the criteria...
        if handler.finished_prev:
            # this one also satisfied the criteria
            if finished:
                handler.finished_both = True
                log.info('Termination criteria satisfied twice')
                log.debug('Model will exit')
                return True

            # convergence no longer satisfied - reset flags
            else:
                handler.finished_prev = False
                log.warning('Termination criteria no longer satisfied')

        # previous iteration DID NOT satisfy criteria...
        else:
            handler.finished_prev = finished
            if finished:
                log.info('Termination criteria satisfied once')

    # Did not satisfy the criteria for termination (model will continue)
    return False
