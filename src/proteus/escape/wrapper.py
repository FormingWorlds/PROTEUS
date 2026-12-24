# Functions used to handle escape
from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING

import numpy as np

from proteus.escape.common import calc_unfract_fluxes, mass_threshold
from proteus.escape.step_rate import (
    NO_RATE,
    RATE_EXCHANGING,
    RATE_FROZEN,
    RATE_KEYS,
    check_mean_loss,
    mean_rates,
    start_rates,
)
from proteus.utils.constants import (
    M_sun,
    element_list,
    noble_gases,
    secs_per_year,
    vap_element_list,
    vol_element_list,
)
from proteus.utils.helper import UpdateStatusfile

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# Largest share of the escapable reservoir a single step may remove. This guards
# reduced compositions rather than limiting the grid: measured on production
# cases, every one at IW-5 asks for more than this at some step and the worst for
# eighty times the reservoir, while cases from IW-1 to IW+5 never reach a
# thousandth of it and the cap never acts on them.
ESCAPE_STEP_MAX_FRAC = 0.25


def reservoir_key(reservoir: str) -> str:
    """Return the helpfile suffix naming the reservoir escape draws from.

    Parameters
    ----------
        reservoir : str
            Reservoir name from ``config.escape.effective_reservoir``.

    Returns
    -------
        key : str
            Helpfile column suffix, appended to an element symbol. ``pxuv``
            draws on the atmosphere, as ``outgas`` does, with the composition
            set by the per-element rates.

    Raises
    ------
        ValueError
            If the reservoir is unrecognised.
    """
    match reservoir:
        case 'bulk':
            return '_kg_total'
        case 'outgas' | 'pxuv':
            return '_kg_atm'
        case _:
            raise ValueError(f"Invalid escape reservoir '{reservoir}'")


def reservoir_mass(hf_row: dict, element: str, key: str, config: Config | None = None) -> float:
    """Mass of one element escape can draw on from the named reservoir [kg].

    Mass trapped in the solid mantle is locked there, and so is condensed mass kept
    from re-vapourising (``outgas.prevent_desaturation``): it is neither in the
    atmosphere nor available to be stripped from it. The `_kg_atm` reservoir
    never holds it, so only the whole-planet `_kg_total` reservoir needs the
    subtraction, and sizing a loss from a reservoir that included it would ask
    escape to remove mass it cannot reach.
    """
    # Imported here: proteus.outgas imports this module at load.
    from proteus.outgas.trapping import unreachable_mass

    mass = float(hf_row.get(f'{element}{key}', 0.0))
    if key != '_kg_total' or not np.isfinite(mass):
        return mass
    return max(0.0, mass - unreachable_mass(hf_row, element, config))


def escapable_mass(
    hf_row: dict,
    reservoir: str,
    config: Config | None = None,
    elements: list[str] | None = None,
) -> float:
    """Return the mass escape can draw on this step [kg].

    Parameters
    ----------
        hf_row : dict
            Dictionary of helpfile variables, at this iteration only
        reservoir : str
            Reservoir name from ``config.escape.effective_reservoir``.
        config : Config or None
            Run configuration; with ``outgas.prevent_desaturation`` on, condensed
            mass is excluded from what escape can reach. None excludes only
            trapped mass.
        elements : list of str or None
            Elements escape can remove; None means all of them.

    Returns
    -------
        mass : float
            Summed elemental mass held in that reservoir [kg].
    """
    key = reservoir_key(reservoir)
    elements = element_list if elements is None else elements
    return float(sum(reservoir_mass(hf_row, e, key, config) for e in elements))


def readable_total(hf_row: dict) -> float:
    """Return the summed whole-planet inventory over the readable elements [kg].

    An element an upstream failure left unreadable is skipped rather than
    carried into the sum, where it would make every later difference unreadable
    too and stop the accounting for elements that are perfectly fine.

    Parameters
    ----------
        hf_row : dict
            Dictionary of helpfile variables, at this iteration only

    Returns
    -------
        mass : float
            Summed ``*_kg_total`` over the elements holding a finite value [kg].
    """
    total = 0.0
    for e in element_list:
        mass = float(hf_row.get(f'{e}_kg_total', 0.0))
        if np.isfinite(mass):
            total += mass
    return total


def requested_loss(hf_row: dict, dt: float, elements: list[str] | None = None) -> float:
    """Mass [kg] the escape rates of the row ask for over ``dt`` [yr].

    The bulk rate counts, or with ``elements`` the sum of their positive rates.
    """
    if elements is None:
        rate = float(hf_row.get('esc_rate_total', 0.0))
    else:
        rate = sum(
            max(0.0, float(hf_row.get(f'esc_rate_{e}', 0.0)))
            for e in element_list
            if e in elements
        )
    return rate * secs_per_year * float(dt)


def has_air(hf_row: dict, min_thresh: float) -> bool:
    """Whether the atmosphere holds at least ``min_thresh`` [kg], above 0, and every element
    mass in it is finite and not negative. The sum is that of :func:`escapable_mass`."""
    air = [float(hf_row.get(f'{e}_kg_atm', 0.0)) for e in element_list]
    total = sum(air)
    return bool(np.isfinite(total) and min(air) >= 0.0 and total > 0.0 and total >= min_thresh)


def clear_escape_rates(hf_row: dict) -> None:
    """Record a step on which escape removes nothing: zero rates and clamp fraction."""
    hf_row['esc_clamp_frac'] = 0.0
    hf_row['esc_rate_state'] = NO_RATE
    hf_row['esc_rate_total'] = 0.0
    for e in element_list:
        hf_row[f'esc_rate_{e}'] = 0.0


def limit_escape_step(
    hf_row: dict,
    dt: float,
    reservoir: str,
    max_frac: float = ESCAPE_STEP_MAX_FRAC,
    min_thresh: float = 0.0,
    config: Config | None = None,
    elements: list[str] | None = None,
    rates: dict | None = None,
) -> float:
    """Cap the mass a single escape step may remove, and record what it asked for.

    The bulk rate is set without reference to how much mass is actually left, so
    over a long step it can ask for many times the escapable reservoir. Nothing
    downstream catches that: with ``reservoir = "outgas"`` the per-element ratios
    come from ``*_kg_atm`` while the debit lands on ``*_kg_total``, so the
    non-negativity clamp in :func:`calc_new_elements` never fires and interior
    inventory is drained without a trace.

    Parameters
    ----------
    hf_row : dict
        Dictionary of helpfile variables, at this iteration only. Gains
        ``esc_clamp_frac``, the requested loss as a fraction of the
        reservoir, which stays above ``max_frac`` on a capped step. Its
        escape rates become 0 when the step is refused.
    dt : float
        Time interval over which escape is occuring [yr]
    reservoir : str
        Reservoir the per-element loss is drawn from.
    max_frac : float
        Largest share of the reservoir one step may remove.
    min_thresh : float
        Reservoir mass [kg] below which the step is refused.
    config : Config or None
        Run configuration; with ``outgas.prevent_desaturation`` on, condensed
        mass is excluded from what escape can reach. None excludes only
        trapped mass.
    elements : list of str or None
        Elements escape can remove. None means all of them, and the request
        is the bulk rate; otherwise it is the sum of their rates.
    rates : dict or None
        Escape rates that size the request [kg s-1]; None means those of ``hf_row``.

    Returns
    -------
    esc_mass : float
        Mass to remove over this step [kg], capped at ``max_frac`` of the
        reservoir.
    """
    escapable = escapable_mass(hf_row, reservoir, config, elements)
    if not np.isfinite(escapable):
        # An upstream failure has left the reservoir unreadable. Sizing a loss
        # against it would spread the non-finite value through every inventory.
        clear_escape_rates(hf_row)
        log.warning(
            'Escapable reservoir is not finite, so this step removes nothing; '
            'the inventories it is drawn from need checking.'
        )
        return 0.0

    requested = requested_loss(hf_row if rates is None else rates, dt, elements)
    bulk = float(hf_row.get('esc_rate_total', 0.0))
    ends = [bulk, *(float(hf_row.get(f'esc_rate_{e}', 0.0)) for e in element_list)]
    unreadable = bulk < 0.0 or not np.all(np.isfinite([requested, *ends]))
    if unreadable:
        log.warning(
            'Escape removes nothing: the bulk rate, %.3e kg s-1, is negative, or a rate or '
            'the loss it asks for is not finite. The reported rate is 0.',
            bulk,
        )
        clear_escape_rates(hf_row)
        return 0.0

    thin = escapable <= 0.0 or escapable < min_thresh
    if requested <= 0.0:
        # The next step can start from a rate of 0, but not from absent gas or a step of length 0.
        state = NO_RATE if thin or not dt > 0.0 else hf_row.get('esc_rate_state', NO_RATE)
        clear_escape_rates(hf_row)
        hf_row['esc_rate_state'] = state
        return 0.0

    if thin:
        # calc_new_elements declines the debit below the same threshold. A clamp
        # fraction here would shorten the next step for a loss of nothing.
        clear_escape_rates(hf_row)
        log.warning(
            "Escape removes nothing: the '%s' reservoir holds %.3e kg, and escape stops "
            'below %.3e kg. The reported rate is 0.',
            reservoir,
            escapable,
            min_thresh,
        )
        return 0.0

    frac = requested / escapable
    hf_row['esc_clamp_frac'] = frac
    allowed = max_frac * escapable
    # A step sized on the cap asks for it within the round-off of the model time, no excess.
    if frac > max_frac * (1.0 + 1e-4):
        log.warning(
            'Escape asked for %.3e kg this step, %.3gx the escapable reservoir of '
            '%.3e kg; the loss is capped at %.3e kg, a fraction %.3g of it.',
            requested,
            frac,
            escapable,
            allowed,
            max_frac,
        )
    return min(requested, allowed)


def escape_dt_limit(
    requested: float,
    left: float,
    dt: float,
    max_frac: float = ESCAPE_STEP_MAX_FRAC,
) -> float:
    """Longest next step [yr] on which the present escape rate stays within the cap.

    The step of length ``dt`` asked for the mass ``requested``, so the rate is
    ``requested / dt``. It takes the share ``max_frac`` of the mass that is left in::

        dt_limit = max_frac * left / (requested / dt)

    The limit also holds after a small request: without it, the next step can be as long as
    ``params.dt.minimum`` and ask for many times the reservoir. A weak loss gives a limit far
    above any step. :func:`proteus.interior_energetics.timestep.next_step` applies the floor of
    ``escape.step_dt_floor_frac``.

    Parameters
    ----------
    requested : float
        Mass that the rate asked for over ``dt``, before the cap [kg].
    left : float
        Escapable mass left after the step [kg].
    dt : float
        Length of the step that made the request [yr].
    max_frac : float
        Largest share of the reservoir one step may remove, above 0 and at most 1 [1].

    Returns
    -------
    dt_limit : float
        Longest next step [yr], infinite without a loss. Never 0, which the helpfile stores
        for no limit: an empty reservoir gives the smallest normal float.
    """
    if not np.all(np.isfinite([requested, left, dt])) or requested <= 0.0 or dt <= 0.0:
        return float('inf')
    return max(
        float(dt) * (float(max_frac) * float(left) / float(requested)), sys.float_info.min
    )


def run_escape_module(
    config: Config,
    hf_row: dict,
    dirs: dict,
    dt: float,
    stellar_track=None,
    atmosphere_only: bool = False,
    atmos_o=None,
) -> None:
    """Compute this step's bulk and per-element escape rates with the configured module.

    Raises
    ------
        ValueError
            If ``escape.module`` names no known module.
    """
    if config.escape.module == 'dummy':
        run_dummy(config, hf_row, atmosphere_only=atmosphere_only)

    elif config.escape.module == 'zephyrus':
        if config.escape.uses_dispatcher:
            from proteus.escape.dispatcher import run_dispatcher

            run_dispatcher(config, hf_row, atmos_o=atmos_o, dt=dt)
        else:
            run_zephyrus(config, hf_row, stellar_track, atmosphere_only=atmosphere_only)

    elif config.escape.module == 'boreas':
        from proteus.escape.boreas import run_boreas

        run_boreas(config, hf_row, dirs)

    else:
        if dirs.get('output'):
            UpdateStatusfile(dirs, 20)
        raise ValueError(f'Invalid escape model: {config.escape.module}')


def run_escape(
    config: Config,
    hf_row: dict,
    dirs: dict | None = None,
    dt: float = 0.0,
    stellar_track=None,
    atmosphere_only: bool = False,
    interior_o=None,
    atmos_o=None,
) -> None:
    """Run Escape submodule.

    Computes the escape rates with the configured module (ZEPHYRUS, dummy or
    BOREAS), caps the step's loss, and debits the element inventories.

    Parameters
    ----------
        config : dict
            Dictionary of configuration options
        hf_row : dict
            Dictionary of helpfile variables, at this iteration only
        dirs: dict
            Dictionary of directories
        dt : float
            Time interval over which escape is occuring [yr]
        atmosphere_only : bool
            If True, size the per-element loss from the atmospheric reservoir
            regardless of ``config.escape.effective_reservoir``. Set once the mantle has
            solidified: dissolved volatiles are then frozen into the solid and
            the atmosphere is the only reservoir that can supply escape. The
            element floor of :func:`calc_new_elements` is then off, since no
            outgassing solve follows to repartition a zeroed total. It is also
            off on a step on which trapping returned mass to the melt, and on a
            step whose capped loss is 0.
        interior_o : Interior_t | None
            Interior state. When given, its ``escape_dt_limit`` is set, the longest
            next step at this rate; see :func:`escape_dt_limit`.
        atmos_o : Atmos_t | None
            Atmosphere state holding the last converged column, which the
            ZEPHYRUS dispatcher reads.
    """
    # Imported here: proteus.outgas imports this module at load.
    from proteus.outgas.fractionated_debit import clear_frozen_debit, plan_frozen_debit
    from proteus.outgas.trapping import trapping_returned_mass

    dirs = dirs or {}

    if not config.escape.module:
        # Keep a minimal, dependency-free disabled path for unit tests. The
        # per-step records are cleared alongside the rates so a step that ran
        # before escape was switched off cannot read as the current one.
        clear_escape_rates(hf_row)
        hf_row['esc_step_kg'] = 0.0
        if interior_o is not None:
            interior_o.escape_dt_limit = float('inf')
        log.info(f'Escape is disabled, bulk rate = {hf_row["esc_rate_total"]:.2e} kg s-1')
        return

    # Read first, so a refused row keeps its ledger.
    state = RATE_FROZEN if atmosphere_only else RATE_EXCHANGING
    start = start_rates(config, hf_row, state)

    # Snapshot the initial bulk volatile inventory on the first escape call.
    # This baseline is used by `outgas.wrapper.check_desiccation` to verify
    # that any subsequent collapse of `*_kg_total` is actually accounted for
    # by cumulative escape, rather than by an upstream AGNI/outgas failure
    # zeroing the atmosphere as a side effect (CHILI sweep R7/R21 cascade).
    m_init_prev = hf_row.get('M_vol_initial', None)
    try:
        m_init_prev_f = float(m_init_prev) if m_init_prev is not None else 0.0
    except (TypeError, ValueError):
        m_init_prev_f = 0.0
    if not np.isfinite(m_init_prev_f) or m_init_prev_f <= 0.0:
        # Issue #677 fix: include O in the baseline. The desiccation gate
        # compares (M_vol_initial - cur_m_ele) against 1.5 * esc_kg_cumulative;
        # for the comparison to be consistent, the baseline and cur_m_ele
        # must both account for O loss (calc_new_elements now debits
        # O_kg_total, escape/common.py now produces esc_rate_O, so esc_kg_cum
        # implicitly carries the O contribution).
        m_vol_baseline = sum(float(hf_row.get(f'{e}_kg_total', 0.0)) for e in element_list)
        hf_row['M_vol_initial'] = m_vol_baseline
        # Reset the escape and desiccation ledgers alongside the baseline so the
        # ratio (lost vs escaped) starts from a consistent zero.
        hf_row['esc_kg_cumulative'] = 0.0
        hf_row['M_desiccated'] = 0.0
        for e in vol_element_list:
            hf_row[f'{e}_kg_floor_deleted'] = 0.0
        hf_row['esc_kg_floor_deleted'] = 0.0

    hf_row['esc_rate_state'] = state  # a module without a rate sets it to NO_RATE
    run_escape_module(config, hf_row, dirs, dt, stellar_track, atmosphere_only, atmos_o)
    threshold = mass_threshold(config, hf_row)
    if not has_air(hf_row, threshold):
        hf_row['esc_rate_state'] = NO_RATE
    mean = mean_rates(hf_row, start)
    end = {k: float(hf_row.get(k, 0.0)) for k in RATE_KEYS}  # a request of 0 clears the row

    log.info(f'Bulk escape rate = {hf_row["esc_rate_total"]:.2e} kg s-1')

    log.info('Elemental escape fluxes:')
    for e in element_list:
        esc_e = float(hf_row.get(f'esc_rate_{e}', 0.0))
        if esc_e > 0:
            log.info('    %2s = %.2e kg s-1' % (e, esc_e))

    # Reservoir the per-element loss is drawn from. With a solidified mantle
    # the atmosphere is the only escapable reservoir, so the loss is sized from
    # `*_kg_atm` (atmospheric abundance). This keeps the per-element `*_kg_total`
    # debit proportional to the atmosphere, matching the uniform atmospheric
    # scaling that `outgas.wrapper.run_crystallized` applies in the same step.
    reservoir = config.escape.effective_reservoir
    if atmosphere_only and reservoir != 'pxuv':
        reservoir = 'outgas'
    # The frozen per-element debit cannot erode rock vapour, so the cap and the
    # escaping fractions see the elements it can remove.
    frozen_pxuv = atmosphere_only and reservoir == 'pxuv'
    elements = [e for e in element_list if e not in vap_element_list] if frozen_pxuv else None
    if config.escape.step_rate == 'mean' and reservoir == 'pxuv':
        elements = elements or element_list  # the request is the sum of the positive rates

    max_frac = float(config.escape.step_max_frac)

    # Cap what one step may remove before anything acts on it.
    esc_step_kg = limit_escape_step(
        hf_row,
        dt,
        reservoir,
        max_frac=max_frac,
        min_thresh=threshold,
        config=config,
        elements=elements,
        rates=mean,
    )
    if hf_row['esc_rate_state'] == NO_RATE:
        mean = None  # refused, or no valid air

    from proteus.outgas.trapping import unreachable_mass

    before_kg = readable_total(hf_row)
    before = {e: float(hf_row.get(f'{e}_kg_total', 0.0)) for e in element_list}
    locked = {e: unreachable_mass(hf_row, e, config) for e in element_list}
    parts: dict = {}
    key = reservoir_key(reservoir)
    held = {e: reservoir_mass(hf_row, e, key, config) for e in elements or element_list}

    # calculate new elemental inventories from loss over duration `dt`
    floor = esc_step_kg > 0.0 and not (atmosphere_only or trapping_returned_mass(hf_row))
    solvevol_target = calc_new_elements(
        hf_row,
        dt,
        reservoir,
        min_thresh=threshold,
        esc_mass=esc_step_kg,
        floor=floor,
        config=config,
        elements=elements,
        parts=parts,
        rates=mean,
    )

    # A frozen atmosphere loses each element from its own gases.
    clear_frozen_debit(hf_row)
    if frozen_pxuv:
        solvevol_target = plan_frozen_debit(hf_row, solvevol_target)
        plan = hf_row['_esc_frozen_atm_kg']
        parts = {e: (kg, 0.0) for e, kg in plan['applied_kg'].items()}

    # store new elemental inventories, once the shares pass their check
    check_escape_shares(before, locked, parts, esc_step_kg)
    for e, mass in solvevol_target.items():
        hf_row[f'{e}_kg_total'] = mass
    book_floor_deleted(config, hf_row, before, parts)
    from proteus.outgas.common import o_is_trace_constraint

    o_after = float(hf_row.get('O_kg_total', 0.0))
    if o_is_trace_constraint(config) and before['O'] > threshold >= o_after:
        from proteus.outgas.atmodeller import element_mass_threshold

        o_seen = seen_by_solve(hf_row, config)['O']
        o_stop = element_mass_threshold(config, 'O', threshold, initial=False, others=True)
        log.warning(
            'Escape takes O_kg_total from %.3e to %.3e kg, below the mass threshold %.3e kg; '
            'escape floor %s for this step, O it deleted %.3e kg; O a solve would see %.3e kg, '
            '%s the stop value %.3e kg.',
            before['O'],
            o_after,
            threshold,
            'on' if floor else 'off',
            parts.get('O', (0.0, 0.0))[1],
            o_seen,
            'above' if o_seen > o_stop else 'at or below',
            o_stop,
        )

    # The mass that escape took: the drop of the inventories less the floor-deleted mass,
    # bounded by the capped loss.
    drop_kg = before_kg - readable_total(hf_row) - sum(p[1] for p in parts.values())
    # Test both operands, not the result: `min` returns whichever argument comes
    # first when the other is not a number, so a non-finite one would survive.
    if np.isfinite(drop_kg) and np.isfinite(esc_step_kg):
        removed_kg = max(0.0, min(drop_kg, esc_step_kg))
        if drop_kg - removed_kg > max(1.0, 1e-12 * esc_step_kg) + 1e-12 * abs(before_kg):
            raise RuntimeError(
                f'Escape credit {removed_kg:.6e} kg, held to the capped loss, is below the '
                f'escaped mass {drop_kg:.6e} kg (drop of the totals less the floor-deleted mass).'
            )
    else:
        removed_kg = 0.0

    # `outgas.wrapper.run_crystallized` rescales a frozen atmosphere by this value.
    hf_row['esc_step_kg'] = removed_kg
    if mean is None:
        check_reported_loss(hf_row, dt, max_frac, before_kg, elements)
    else:
        gas_kg = plan['held_kg'] if frozen_pxuv else None
        reach, size = loss_limits(before, locked, held, gas_kg)
        lost_kg = {e: share for e, (share, _) in parts.items()}
        ends = tuple(element_losses(r, dt, reservoir, held) for r in (start, end))
        cap = max_frac * sum(held.values())
        check_mean_loss(removed_kg, lost_kg, ends, reach, size, cap)
    if removed_kg > 0.0:
        hf_row['esc_kg_cumulative'] = float(hf_row.get('esc_kg_cumulative', 0.0)) + removed_kg

    # The shares, not removed_kg, tell a small loss from none: the planet totals round it off.
    # A share is negative where a total was raised to its unreachable mass.
    if interior_o is not None:
        lost = any(share > 0.0 for share, _ in parts.values())
        asked = requested_loss(hf_row, dt, elements) if lost else 0.0
        gone = {e: max(0.0, share) + deleted for e, (share, deleted) in parts.items()}
        left = sum(max(0.0, kg - gone.get(e, 0.0)) for e, kg in held.items())
        interior_o.escape_dt_limit = escape_dt_limit(asked, left, dt, max_frac=max_frac)


def check_reported_loss(
    hf_row: dict,
    dt: float,
    max_frac: float,
    before_kg: float,
    elements: list[str] | None = None,
) -> None:
    """Raise RuntimeError if more mass left on a step than the reported rates give.

    The mass that left, ``esc_step_kg``, is at most :func:`requested_loss` over ``dt`` [yr],
    times ``max_frac / esc_clamp_frac`` [1] on a capped step. It can be smaller, because an
    element gives no more than escape can reach of it. The slack for round-off is 1 kg plus
    1e-12 of the sum of ``before_kg``, the element totals before the step [kg], and that loss.
    """
    asked = requested_loss(hf_row, dt, elements)
    clamp = float(hf_row['esc_clamp_frac'])
    allowed = asked * max_frac / clamp if clamp > max_frac else asked
    limit = allowed + 1.0 + 1e-12 * (abs(before_kg) + abs(allowed))
    step = float(hf_row['esc_step_kg'])
    if not (np.all(np.isfinite([limit, clamp, step])) and step <= limit):
        raise RuntimeError(
            f'Escape removed {step:.6e} kg on this step, above the reported '
            f'rate, which gives {allowed:.6e} kg.'
        )


def seen_by_solve(hf_row: dict, config: Config, totals: dict | None = None) -> dict:
    """H, O, C, N and S totals that the next solve sees [kg]: ``totals`` (else the row's
    totals) less the trapped mass and the condensed mass held under
    ``outgas.prevent_desaturation``."""
    from proteus.outgas.trapping import locked_condensed_mass, locked_solid_mass

    totals = totals or {}
    return {
        x: totals.get(x, float(hf_row.get(f'{x}_kg_total', 0.0)))
        - locked_solid_mass(hf_row, x)
        - locked_condensed_mass(hf_row, x, config)
        for x in ('H', 'O', 'C', 'N', 'S')
    }


def check_escape_shares(before: dict, locked: dict, parts: dict, esc_step_kg: float) -> None:
    """Check the escape shares of a step against its capped loss and each reachable mass.

    The shares come from the escaping fractions and the cap from :func:`limit_escape_step`.
    Each share is a difference of two element totals, so the sum of the positive shares
    must not exceed ``esc_step_kg`` by more than ``max(1 kg, 1e-12 esc_step_kg)`` plus 1e-12
    of each element total; no share may exceed the reachable mass of its element, its total
    less its unreachable mass before the step, by more than ``max(1 kg, 1e-12 |total|)``. A
    sum below the cap passes, since under ``pxuv`` an element gives no more than its
    atmosphere holds; so a set of fractions that sums to less than one is not caught.

    Parameters
    ----------
    before : dict
        Element totals before the step [kg].
    locked : dict
        Unreachable mass of each element before the step [kg].
    parts : dict
        ``(escape share, floor deleted)`` per element [kg], as for :func:`book_floor_deleted`.
    esc_step_kg : float
        Capped loss of the step [kg].

    Raises
    ------
    RuntimeError
        If the positive shares add up to more than the capped loss, or a share exceeds the
        reachable mass of its element.
    """
    shares = {e: share for e, (share, _) in parts.items() if np.isfinite(share)}
    # A share below 0 is a total raised to its unreachable mass.
    total = sum(max(0.0, s) for s in shares.values())
    slack = max(1.0, 1e-12 * esc_step_kg) + 1e-12 * sum(abs(before.get(e, 0.0)) for e in shares)
    if np.isfinite(esc_step_kg) and total > esc_step_kg + slack:
        raise RuntimeError(
            f'The escape shares of this step add up to {total:.6e} kg, more than its '
            f'capped loss {esc_step_kg:.6e} kg.'
        )
    for e, share in shares.items():
        old = before.get(e, 0.0)
        reach = max(0.0, old - locked.get(e, 0.0))
        if np.isfinite(old) and share > reach + max(1.0, 1e-12 * abs(old)):
            raise RuntimeError(
                f'The escape share of {e}, {share:.6e} kg, exceeds the {reach:.6e} kg '
                'that escape can reach of it.'
            )


def book_floor_deleted(config: Config, hf_row: dict, before: dict, parts: dict) -> None:
    """Check each element's drop and add its floor-deleted mass to ``<E>_kg_floor_deleted``.

    The drop of each element total, read from ``hf_row`` before and after the step,
    must equal its escape share plus the mass the escape floor deleted, to within
    ``max(1 kg, 1e-12 |before|)``; a mismatch raises. Each share and deleted mass goes to the debug log,
    so the per-step closure of an element can be checked from the log.

    ``esc_kg_floor_deleted`` sums the floor-deleted mass of every element except an O total
    that the next solve writes again (:func:`proteus.outgas.wrapper.outgassing_derives_o_kg_total`),
    which would count the same mass each step. The element columns also leave out the dummy
    O total (:func:`proteus.outgas.trapping.derived_total_elements`), which is not tied to its
    reservoirs. The column must hold at least the sum of the element columns.

    Parameters
    ----------
    config : Config
        Run configuration.
    hf_row : dict
        Helpfile row after the new totals are stored.
    before : dict
        Element totals before the step [kg].
    parts : dict
        ``(escape share, floor deleted)`` per element [kg]: from :func:`calc_new_elements`,
        or on a frozen atmosphere the loss its gases gave up, with no floor.

    Raises
    ------
    RuntimeError
        If the drop of an element total differs from its two parts, or if
        ``esc_kg_floor_deleted`` is below the sum of the element columns.
    """
    from proteus.outgas.trapping import derived_total_elements
    from proteus.outgas.wrapper import outgassing_derives_o_kg_total

    total = float(hf_row.get('esc_kg_floor_deleted', 0.0))
    total = total if np.isfinite(total) else 0.0

    for e, old in before.items():
        new = float(hf_row.get(f'{e}_kg_total', 0.0))
        if not (np.isfinite(old) and np.isfinite(new)):
            continue
        share, deleted = parts.get(e, (0.0, 0.0))
        log.debug('Escape share of %s: %.17g kg, floor deleted %.17g kg', e, share, deleted)
        if abs((old - new) - (share + deleted)) > max(1.0, 1e-12 * abs(old)):
            raise RuntimeError(
                f'Escape changed the {e} total by {old - new:.6e} kg, but its escape '
                f'share {share:.6e} kg and floor-deleted mass {deleted:.6e} kg add up '
                'to a different mass.'
            )
        if deleted > 0.0 and not (e == 'O' and outgassing_derives_o_kg_total(config)):
            total += deleted
        if deleted > 0.0 and e in vol_element_list and e not in derived_total_elements(config):
            booked = float(hf_row.get(f'{e}_kg_floor_deleted', 0.0))
            hf_row[f'{e}_kg_floor_deleted'] = (booked if np.isfinite(booked) else 0.0) + deleted
    hf_row['esc_kg_floor_deleted'] = total
    booked = sum(float(hf_row.get(f'{e}_kg_floor_deleted', 0.0)) for e in vol_element_list)
    if np.isfinite(booked) and total < booked - max(1.0, 1e-12 * booked):
        raise RuntimeError(
            f'esc_kg_floor_deleted {total:.6e} kg is below the sum of the element '
            f'floor columns {booked:.6e} kg.'
        )


def run_dummy(config: Config, hf_row: dict, atmosphere_only: bool = False):
    """Run dummy escape model.

    Uses a fixed mass loss rate and does not fractionate.

    Parameters
    ----------
        config : Config
            Configuration options for the escape module
        hf_row : dict
            Dictionary of helpfile variables, at this iteration only
        atmosphere_only : bool
            If True, size the per-element fluxes from the atmospheric reservoir
            (used once the mantle has solidified).
    """

    # Set sound speed to zero
    hf_row['cs_xuv'] = 0.0

    # Set Pxuv to Psurf (if available)
    if 'P_surf' in hf_row:
        hf_row['p_xuv'] = hf_row['P_surf']
    if 'R_int' in hf_row:
        hf_row['R_xuv'] = hf_row['R_int']

    # Set bulk escape rate based on value from user
    hf_row['esc_rate_total'] = float(
        getattr(getattr(config.escape, 'dummy', None), 'rate', 0.0)
    )

    # Always unfractionating (best-effort: unit tests may not populate all keys)
    try:
        reservoir = getattr(config.escape, 'effective_reservoir', None)
        if atmosphere_only and isinstance(reservoir, str):
            reservoir = 'outgas'
        if isinstance(reservoir, str):
            calc_unfract_fluxes(
                hf_row,
                reservoir=reservoir,
                min_thresh=mass_threshold(config, hf_row),
            )
    except (KeyError, ValueError, TypeError) as exc:
        # calc_unfract_fluxes needs a fully-populated hf_row; a partial row
        # (e.g. in a unit test) can raise. Zero the per-element rates to keep
        # the row well-formed, but warn: esc_rate_total is left unchanged, so
        # sum(esc_rate_e) no longer matches it.
        log.warning(
            'calc_unfract_fluxes failed (%s); zeroing per-element escape rates. '
            'esc_rate_total=%.3e is unchanged, so the per-element sum no longer '
            'matches it.',
            exc,
            float(hf_row.get('esc_rate_total', 0.0)),
        )
        for e in element_list:
            hf_row[f'esc_rate_{e}'] = 0.0


def run_zephyrus(
    config: Config, hf_row: dict, stellar_track=None, atmosphere_only: bool = False
) -> float:
    """Run ZEPHYRUS escape model.

    Calculates the bulk mass loss rate of all elements.

    Parameters
    ----------
        config : dict
            Dictionary of configuration options
        hf_row : dict
            Dictionary of helpfile variables, at this iteration only
        atmosphere_only : bool
            If True, size the per-element fluxes from the atmospheric reservoir
            (used once the mantle has solidified).
    """

    from zephyrus.escape import EL_escape

    # Compute energy-limited escape
    mlr = EL_escape(
        config.escape.zephyrus.effective_tidal,  # tidal contribution (True/False)
        hf_row['semimajorax'],  # planetary semi-major axis [m]
        hf_row['eccentricity'],  # eccentricity
        hf_row['M_planet'],  # planetary mass [kg]
        config.star.mass * M_sun,  # stellar mass [kg] (config is in M_sun)
        config.escape.zephyrus.efficiency,  # efficiency factor
        hf_row['R_int'],  # planetary radius [m]
        hf_row['R_xuv'],  # XUV optically thick planetary radius [m]
        hf_row['F_xuv'],  # [W m-2]
        scaling=3,
    )

    hf_row['esc_rate_total'] = mlr
    hf_row['p_xuv'] = config.escape.zephyrus.Pxuv
    hf_row['R_xuv'] = 0.0  # to be calc'd by atmosphere module

    # Always unfractionating - escaping in bulk
    try:
        reservoir = getattr(config.escape, 'effective_reservoir', None)
        if atmosphere_only and isinstance(reservoir, str):
            reservoir = 'outgas'
        if isinstance(reservoir, str):
            calc_unfract_fluxes(
                hf_row,
                reservoir=reservoir,
                min_thresh=mass_threshold(config, hf_row),
            )
    except (KeyError, ValueError, TypeError) as exc:
        # calc_unfract_fluxes needs a fully-populated hf_row; a partial row
        # (e.g. in a unit test) can raise. Zero the per-element rates to keep
        # the row well-formed, but warn: esc_rate_total is left unchanged, so
        # sum(esc_rate_e) no longer matches it.
        log.warning(
            'calc_unfract_fluxes failed (%s); zeroing per-element escape rates. '
            'esc_rate_total=%.3e is unchanged, so the per-element sum no longer '
            'matches it.',
            exc,
            float(hf_row.get('esc_rate_total', 0.0)),
        )
        for e in element_list:
            hf_row[f'esc_rate_{e}'] = 0.0

    log.debug(f'escape rate = {mlr}')
    return float(mlr)


def escaping_fractions(rates: dict, reservoir: str, res: dict, M_vols: float) -> dict:
    """Mass fraction of each element in the escaping gas.

    Under ``pxuv`` these are the per-element rates over the bulk rate, as the
    dispatcher sets them at the wind base; otherwise the element mass
    fractions of the reservoir.

    Parameters
    ----------
        rates : dict
            Escape rates [kg s-1], as ``esc_rate_<e>``: a helpfile row, or the mean rates.
        reservoir : str
            Reservoir name from ``config.escape.effective_reservoir``.
        res : dict
            Element masses in the reservoir [kg].
        M_vols : float
            Their sum [kg].

    Returns
    -------
        emr : dict
            Element to mass fraction, summing to one or all zero.
    """
    if reservoir == 'pxuv':
        positive = {
            e: max(0.0, float(rates.get(f'esc_rate_{e}', 0.0)))
            for e in element_list
            if e in res
        }
        total = sum(positive.values())
        return {e: (r / total if total > 0 else 0.0) for e, r in positive.items()}
    return {e: (res[e] / M_vols if M_vols > 0 else 0.0) for e in res}


def element_losses(rates: dict, dt: float, reservoir: str, held: dict) -> dict:
    """Mass of each element of ``held`` [kg] that ``rates`` ask for over ``dt`` [yr], before the cap.

    Under ``pxuv`` each element has its own rate; otherwise the bulk rate is shared out by
    the element masses ``held`` of the reservoir [kg].
    """
    span = secs_per_year * float(dt)
    if reservoir == 'pxuv':
        return {e: max(0.0, rates[f'esc_rate_{e}']) * span for e in held}
    per_kg = rates['esc_rate_total'] * span / sum(held.values())
    return {e: kg * per_kg for e, kg in held.items()}


def loss_limits(
    before: dict, locked: dict, held: dict, gas_kg: dict | None = None
) -> tuple[dict, dict]:
    """``reach`` and ``size`` [kg] of :func:`proteus.escape.step_rate.check_mean_loss`.

    Parameters
    ----------
    before, locked : dict
        Total and unreachable mass of each element before the step [kg]. An element whose
        total is not finite is left out, as escape does not change it.
    held : dict
        Mass of each element in the reservoir of the loss [kg].
    gas_kg : dict or None
        With the ``pxuv`` debit of a frozen atmosphere, the mass of each element in the gases
        [kg]; this debit takes no more than they hold and never raises a total.
    """
    size = {e: max(kg, held.get(e, 0.0)) for e, kg in before.items() if np.isfinite(kg)}
    reach = {e: min(kg, before[e] - locked[e]) for e, kg in held.items() if e in size}
    if gas_kg is not None:
        reach = {e: max(0.0, min(kg, gas_kg.get(e, 0.0))) for e, kg in reach.items()}
    return reach, size


def calc_new_elements(
    hf_row: dict,
    dt: float,
    reservoir: str,
    min_thresh: float = 1e10,
    esc_mass: float | None = None,
    floor: bool = True,
    config: Config | None = None,
    elements: list[str] | None = None,
    parts: dict | None = None,
    rates: dict | None = None,
):
    """Calculate new elemental inventory based on escape rate.

    Parameters
    ----------
        hf_row : dict
            Dictionary of helpfile variables, at this iteration only
        dt : float
            Time-step length [years]
        min_thresh: float
            Minimum threshold for element mass [kg]. A reservoir below it is not
            debited; with ``floor``, an element whose reachable mass is below it
            is emptied to its unreachable mass (trapped in the solid, plus the
            condensed mass held by ``outgas.prevent_desaturation``).
        esc_mass : float | None
            Mass to remove over this step [kg]. Defaults to the unrestricted
            ``esc_rate_total * dt``; pass the value from
            :func:`limit_escape_step` to apply the per-step cap.
        floor : bool
            Empty a non-noble element whose reachable mass, its total less the
            unreachable mass (trapped in the solid, plus held condensed mass with
            ``outgas.prevent_desaturation``), falls below ``min_thresh``, down to
            that unreachable mass. The desiccation gate tests the same reachable mass,
            so the two agree on what depleted means. Only for a step whose
            outgassing solve repartitions the totals afterwards; on a frozen
            mantle no solve follows and the atmosphere keeps the mass. On a step
            on which trapping returned buried mass to the melt, by a remelt or,
            in the layer scheme, by pore melt draining back to the ocean, the
            element is being resupplied rather than depleted: flooring it then
            would delete the return whenever it is small, so the result would
            depend on how many steps the return takes, and the caller turns the
            floor off.
        config : Config or None
            Run configuration; with ``outgas.prevent_desaturation`` on, condensed
            mass is excluded from what escape can reach. None excludes only
            trapped mass.
        elements : list of str or None
            Elements escape can remove; None means all of them. The others keep
            their inventory and are absent from the result, and the escaping
            fractions are shared out over these alone.
        parts : dict or None
            If given, filled per element with ``(escape share, floor deleted)`` [kg]:
            the mass escape took, and the mass the floor removed on top of it. The two
            add up to the drop of the element total. Under
            :func:`proteus.outgas.common.o_is_trace_constraint` the floor leaves O
            alone while the next solve keeps it as a trace constraint
            (:func:`proteus.outgas.common.o_trace_others` on the totals after the step),
            so O drops by its escape share only.
        rates : dict or None
            Escape rates that set the escaping composition under ``pxuv`` [kg s-1]; None
            means those of ``hf_row``. The mass that they ask for goes in ``esc_mass``.

    Returns
    -------
        tgt : dict
            Volatile element whole-planet inventories [kg]
    """
    # Imported here: proteus.outgas imports this module at load.
    from proteus.outgas.common import o_is_trace_constraint, o_trace_others
    from proteus.outgas.trapping import unreachable_mass

    # which reservoir?

    log.info(f'Calculating new elemental inventories from escape, reservoir = {reservoir}')

    key = reservoir_key(reservoir)

    # Calculate mass of elements in the reservoir. Issue #677 fix:
    # include O so the per-element subtraction sums to esc_mass and
    # the planetary O budget responds to escape (CALLIOPE's next call
    # may overwrite O_kg_total, but the bulk MLR is now attributed to
    # all elements proportionally rather than concentrated on H+C+N+S).
    elements = element_list if elements is None else elements
    res: dict[str, float] = {}
    for e in elements:
        res[e] = reservoir_mass(hf_row, e, key, config)

    M_vols = float(sum(res.values()))

    # Nothing to share out, either because the reservoir is spent or because an
    # upstream failure left it unreadable. Return the totals unchanged: `res`
    # holds the reservoir the loss is sized from, which is `*_kg_atm` for
    # `outgas`, so returning it would overwrite the whole-planet inventory with
    # the atmospheric one and erase volatiles still held in the mantle.
    if not np.isfinite(M_vols):
        log.warning(
            'Volatile reservoir is not finite in the escape calculation, so no '
            'inventory is debited this step; the reservoir needs checking.'
        )
        return {e: float(hf_row.get(f'{e}_kg_total', 0.0)) for e in elements}
    if M_vols < min_thresh:
        log.debug('Total mass of volatiles below threshold in escape calculation')
        return {e: float(hf_row.get(f'{e}_kg_total', 0.0)) for e in elements}

    # compute mass ratios in escaping reservoir.
    # With `outgas.vapourise=True` the rock-forming elements can take a share of
    # the outflow, diluting what is available to H/C/N/O/S. This depends on the
    # selected reservoir (outgas vs bulk).
    emr = escaping_fractions(hf_row if rates is None else rates, reservoir, res, M_vols)

    # total escaped mass over dt [kg]
    if esc_mass is None:
        esc_mass = float(hf_row.get('esc_rate_total', 0.0)) * secs_per_year * float(dt)
    esc_mass = float(esc_mass)

    # compute new TOTAL inventories; O last, since its exemption reads the others
    tgt: dict[str, float] = {}
    for e in sorted(res, key=lambda x: x == 'O'):
        # An element cannot lose more than the reservoir holds of it.
        lost = min(esc_mass * emr[e], res[e]) if reservoir == 'pxuv' else esc_mass * emr[e]
        old_total = float(hf_row.get(f'{e}_kg_total', 0.0))
        if not np.isfinite(old_total):
            # Left as it stands: a clamp would hide the upstream failure as a depleted element.
            log.warning(
                'Whole-planet inventory of %s is not finite, so escape leaves '
                'it untouched this step; it needs checking upstream.',
                e,
            )
            tgt[e] = old_total
            continue
        new_total = old_total - lost
        locked = unreachable_mass(hf_row, e, config)
        exempt = e in noble_gases
        if e == 'O' and o_is_trace_constraint(config):
            exempt = o_trace_others(seen_by_solve(hf_row, config, tgt), min_thresh)
        # A volatile whose reachable mass falls below min_thresh is depleted, as
        # check_desiccation reads it, and goes to its unreachable mass.
        escaped_to = max(locked, new_total)
        floored = floor and not exempt
        tgt[e] = locked if floored and new_total - locked < min_thresh else escaped_to
        if parts is not None:
            parts[e] = (old_total - escaped_to, escaped_to - tgt[e])

    return tgt
