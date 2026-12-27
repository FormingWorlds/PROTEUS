# Generic accretion wrapper
from __future__ import annotations

import logging
import math
import os
from typing import TYPE_CHECKING

from proteus.accretion.atmloss import _as_float, _zephyrus_loss_fraction
from proteus.escape.common import mass_threshold
from proteus.outgas.melt_oxygen import oxygen_per_kg
from proteus.outgas.trapping import escapable_inventory
from proteus.utils.constants import AU, M_earth, element_list, noble_gases, vol_element_list
from proteus.utils.coupler import helpfile_path
from proteus.utils.helper import UpdateStatusfile

if TYPE_CHECKING:
    from proteus.accretion.common import ImpactEvent
    from proteus.config import Config
    from proteus.proteus import Proteus

log = logging.getLogger('fwl.' + __name__)

# Config fields that apply_impact and restore_accretion_state change during a run.
IMPACT_CONFIG_FIELDS = ('planet.mass_tot', 'orbit.semimajoraxis', 'orbit.eccentricity')

# Volatile elements whose whole-planet budgets are conserved across impact mass
# growth. This set matches what update_planet_mass sums into M_ele.
_VOLATILE_ELEMENTS = tuple(e for e in element_list if e in vol_element_list or e in noble_gases)

# Elements configurable through the per-element ppmw fields. The ppmw mode
# can only deliver these; the planet-matching mode covers the full volatile
# set above, noble gases included.
_PPMW_ELEMENTS = ('H', 'C', 'N', 'S', 'O')

# Where the run records the impact timeline it resolved at initialisation, in
# its own output directory. A resumed run replays this file instead of asking
# the module for a timeline again.
_RESOLVED_TIMELINE_FILE = 'impact_timeline.csv'

# Longest step of the init stage [yr]: the time-stepper's static 1 yr step, which shrinks
# on retry; the impact snap-forward can extend it by up to SUBYEAR_TIME_RESOLUTION.
_INIT_STAGE_HORIZON_YR = 1.0

# Ceiling on the planet's eccentricity after an impact applies its change. An
# impact excites a bound orbit; it cannot unbind one, and the rest of the model
# assumes a closed orbit throughout.
_ECC_MAX = 0.99

# Relative mismatch between a borrowed timeline's target mass and the planet
# mass above which the run warns that collisions are sized for another body.
_TARGET_MASS_RTOL = 0.1


def init_accretion(handler: Proteus) -> list[ImpactEvent]:
    """Prepare the impact timeline for a run.

    Builds the list of giant impacts the planet will experience, either by
    running a dynamical model or by replaying a timeline written earlier.
    The list is fixed at initialisation and consulted on every step, in
    the same way the stellar evolution track is.

    Parameters
    ----------
    handler : Proteus
        Proteus object instance.

    Returns
    -------
    events : list of ImpactEvent
        Impacts to apply during the run, in time order. Empty when no
        accretion module is selected.
    """
    config = handler.config
    module = config.accretion.module

    if module is None:
        return []

    log.info('Preparing accretion model')

    # Advise when the Aragog re-melt temperature mode does not guarantee a molten
    # state. Only 'liquidus_super' guarantees a fully molten mantle.
    _GUARANTEED_MOLTEN_MODES = ('liquidus_super',)
    if (
        config.interior_energetics.module == 'aragog'
        and config.planet.temperature_mode not in _GUARANTEED_MOLTEN_MODES
    ):
        log.warning(
            "Accretion on Aragog with temperature_mode='%s': an impact raises the melted "
            'share of the mantle to this initial condition, which is not guaranteed '
            "fully molten. Use temperature_mode='liquidus_super' for a molten re-melt, "
            'or confirm the initial melt fraction is what you intend.',
            config.planet.temperature_mode,
        )
    log.info('')

    from proteus.accretion.common import read_timeline, write_timeline

    resolved_path = os.path.join(handler.directories['output'], _RESOLVED_TIMELINE_FILE)

    # Resumed runs replay the previously resolved timeline to ensure consistent
    # impact history across restarts.
    if config.params.resume and os.path.exists(resolved_path):
        # Written on the PROTEUS axis with the offset already applied, so it
        # must not be offset a second time.
        events = read_timeline(resolved_path, time_offset=0.0)
        _require_melt_fractions(config, events, resolved=resolved_path)
        log.info('Replaying the impact timeline resolved at the start of this run')
    else:
        match module:
            case 'dummy':
                from proteus.accretion.dummy import get_timeline
            case 'timeline':
                from proteus.accretion.timeline import get_timeline
            case 'morrigan':
                from proteus.accretion.morrigan import get_timeline
            case _:
                raise ValueError(f"Invalid accretion module: '{module}'")

        events = get_timeline(config)
        _require_melt_fractions(config, events)
        write_timeline(events, resolved_path)

    if not events and module in ('timeline', 'morrigan'):
        log.warning("Accretion module '%s' resolved to 0 impacts", module)
    if config.orbit.instellation_method == 'inst':
        log.warning(
            "accretion.module = '%s' with orbit.instellation_method = 'inst': the "
            'semi-major axis follows orbit.instellationflux, so the semi-major axis '
            'change of each impact is not applied; its eccentricity change is.',
            module,
        )

    resumed = bool(config.params.resume)
    kept = _drop_events_before_start(events, handler.hf_row.get('Time', 0.0), resumed=resumed)
    # The configured mass is the planet's only at the start of a fresh run.
    if kept and not resumed and module in ('timeline', 'morrigan'):
        _warn_target_mass_mismatch(kept[0], config.planet.mass_tot * M_earth, 'configured')
    return kept


def _require_melt_fractions(
    config: Config, events: list[ImpactEvent], resolved: str | None = None
) -> None:
    """Refuse a 'computed' re-melt when an impact carries no melt fraction.

    ``resolved`` is the resolved timeline a resume reads, which names the source of f.

    Raises
    ------
    ValueError
        Naming the impacts without f_melt and where the value comes from.
    """
    if config.accretion.remelt_mode != 'computed':
        return
    missing = [i for i, event in enumerate(events) if event.f_melt is None]
    if not missing:
        return
    named = ', '.join(str(i) for i in missing[:10]) + (', ...' if len(missing) > 10 else '')
    if resolved is not None:
        source = (
            f'the resolved timeline {resolved} has no f_melt; resume with '
            "accretion.remelt = 'full' to keep the re-melt of the run's start"
        )
    elif config.accretion.module == 'morrigan':
        source = (
            'fwl-morrigan >= 26.10.23 reports the f_melt of each merger; the installed '
            'version does not'
        )
    else:
        source = 'the impact timeline file needs an f_melt column with a value for every impact'
    raise ValueError(
        f"accretion.remelt = 'computed' needs the melt fraction f_melt of each impact, "
        f'but impacts {named} have none: {source}'
    )


def remelt_keeps_latch(f: float, phi: float, phi_crit: float) -> bool:
    """Does a re-melt of share f that leaves Phi_global = phi keep the solidification latch?

    A partial re-melt (f < 1) that does not leave Phi_global above phi_crit keeps it; a
    full re-melt, or one that leaves melt, clears it. A NaN phi keeps it.
    """
    return f < 1.0 and not phi > phi_crit


def remelt_fraction(config: Config, event: ImpactEvent) -> float:
    """Melt mass fraction of the mantle this impact re-melts [1].

    Raises
    ------
    RuntimeError
        If the mode is 'computed' and the event carries no f_melt.
    """
    if config.accretion.remelt_mode == 'full':
        return 1.0
    if event.f_melt is None:
        raise RuntimeError(
            f"accretion.remelt = 'computed' but the impact at t = {event.time:.4e} yr "
            'carries no f_melt'
        )
    return float(event.f_melt)


def _warn_target_mass_mismatch(event: ImpactEvent, m_planet: float, which: str) -> None:
    """Warn when a borrowed timeline's target mass is not the planet's.

    The impactor mass, loss fraction and impact energy of a timeline belong
    to its dynamical bodies, so a target mass far from the simulated planet
    applies collisions sized for another body.
    """
    if abs(event.M_target_before / m_planet - 1.0) > _TARGET_MASS_RTOL:
        log.warning(
            'Impact at t = %.4e yr: the timeline target mass %.3e kg differs from the '
            '%s planet mass %.3e kg by more than %.0f %%; the collision is sized for '
            'the timeline body, not this planet',
            event.time,
            event.M_target_before,
            which,
            m_planet,
            100.0 * _TARGET_MASS_RTOL,
        )


def _valid_mass(value) -> bool:
    """Whether a stored mass or count is finite and not negative (absent counts as 0)."""
    return 0.0 <= float(value or 0.0) < math.inf


def _current_orbit(hf_row: dict, config: Config) -> tuple[float, float]:
    """Return the current planetary orbit (semi-major axis [m] and eccentricity [1]).

    Reads from ``hf_row`` when available, falling back to ``config.orbit``
    when row entries are missing, non-finite, or unphysical (non-positive
    semi-major axis or negative eccentricity).

    Parameters
    ----------
    hf_row : dict
        Current step helpfile row.
    config : Config
        Model configuration.

    Returns
    -------
    tuple of float
        Current semi-major axis in metres [m] and eccentricity [1].
    """
    a = _as_float(hf_row.get('semimajorax'))
    e = _as_float(hf_row.get('eccentricity'))
    e_cfg = float(config.orbit.eccentricity)
    if not (math.isfinite(a) and a > 0.0):
        return float(config.orbit.semimajoraxis) * AU, e_cfg
    return a, (e if math.isfinite(e) and e >= 0.0 else e_cfg)


def restore_accretion_state(handler: Proteus) -> None:
    """Rebuild the accretion state a resumed run cannot read from its TOML.

    Each impact grows ``config.planet.mass_tot`` and moves
    ``config.orbit.semimajoraxis`` and ``config.orbit.eccentricity``. The
    configuration is the run's specification, rebuilt from file on every start,
    so none of that survives a restart: without this, a resumed run would solve
    the structure against the planet's original mass, discarding the growth of
    every impact before the resume point, and would snap the orbit back to its
    configured value on the first step whenever tides are off, because that
    path re-pins the row from the configuration each iteration.

    The mass is rebuilt from ``M_accreted_rock``, the cumulative rock the
    impacts added, on top of the configured mass rather than from ``M_planet``:
    the anchor carries rock alone, while ``M_planet`` also carries the volatile
    budgets, so anchoring on it would fold the volatiles into the rock and
    drift further on every subsequent resume.

    Call after :func:`init_accretion`, so the timeline is still resolved
    against the configured mass and orbit and a re-run dynamical model selects
    the same body it selected originally.

    On resume the helpfile row is checked in this order:

    1. ``Time``, ``M_accreted_rock`` and ``n_impacts_applied`` must be finite
       and non-negative, and the counter must be an integer.
    2. Rock with a zero or absent counter is refused when an accretion module
       is selected, since that run predates the counter. With accretion off it
       is accepted with a warning and the mass is rebuilt from the ledger.
    3. With a module selected, the counter is checked against the resolved
       timeline: it may not be below the number of impacts at or before the
       resume time, and any surplus must be the next impacts after the resume
       time, each within the init stage (``t <= 1 yr``): only there can an
       impact land after the row's Time, since the init steps restart from
       zero. Those surplus impacts are dropped from the schedule.

    Parameters
    ----------
    handler : Proteus
        Proteus object instance, whose configuration is updated in place.

    Raises
    ------
    RuntimeError
        If ``Time``, ``M_accreted_rock`` or ``n_impacts_applied`` is not a
        finite non-negative number, the counter is not an integer, rock is
        recorded with no counter while a module is selected, or the counter
        disagrees with the resolved timeline.
    """
    config = handler.config

    # Restore accretion state from the helpfile ledger rather than config settings,
    # ensuring mass history persists even if accretion is later disabled.
    if not config.params.resume:
        return

    hf_row = handler.hf_row
    out_dir = getattr(handler, 'directories', {}).get('output', '.')
    hf_name = helpfile_path(out_dir)

    t_raw = hf_row.get('Time')
    t_num = _as_float(0.0 if t_raw is None else t_raw)
    if not (0.0 <= t_num < math.inf):
        raise RuntimeError(
            f'Resume refused: {hf_name} contains invalid Time = {t_raw!r}. '
            'Restart the simulation.'
        )
    resume_time = t_num

    m_raw = hf_row.get('M_accreted_rock')
    accreted = _as_float(0.0 if m_raw is None else m_raw)
    if not (0.0 <= accreted < math.inf):
        raise RuntimeError(
            f'Resume refused: {hf_name} contains invalid M_accreted_rock = {m_raw!r}. '
            'Restart the simulation.'
        )

    n_raw = hf_row.get('n_impacts_applied')
    n_num = _as_float(0.0 if n_raw is None else n_raw)
    if not (n_num >= 0.0 and n_num.is_integer()):
        raise RuntimeError(
            f'Resume refused: {hf_name} contains corrupt n_impacts_applied = {n_raw!r}. '
            'Restart the simulation.'
        )

    module_on = config.accretion.module is not None

    if accreted > 0.0 and n_num == 0.0:
        if module_on:
            raise RuntimeError(
                f'Resume refused: {hf_name} records M_accreted_rock = {accreted:.6e} kg, '
                f'but n_impacts_applied is {n_raw!r}. This run predates the impact counter '
                'and cannot be resumed safely. Restart the simulation.'
            )
        log.warning(
            'Helpfile %s records M_accreted_rock = %.6e kg but n_impacts_applied is %r. '
            'Accretion is disabled for this resume; restoring mass and orbit from the ledger.',
            hf_name,
            accreted,
            n_raw,
        )

    n_applied = int(n_num)
    resolved_path = os.path.join(out_dir, _RESOLVED_TIMELINE_FILE)
    n_drop = 0
    if module_on and os.path.exists(resolved_path):
        from proteus.accretion.common import read_timeline

        all_events = read_timeline(resolved_path, time_offset=0.0)
        events_before = sum(1 for ev in all_events if 0.0 < ev.time <= resume_time)
        if n_applied < events_before:
            raise RuntimeError(
                f'Resume refused: {hf_name} records n_impacts_applied = {n_applied}, '
                f'but {events_before} impact(s) precede the resume time {resume_time} yr. '
                'Restart the simulation.'
            )
        # A counted impact after the resume time can only have landed during the
        # init stage.
        later = [ev for ev in all_events if ev.time > resume_time]
        n_drop = n_applied - events_before
        if n_drop > len(later):
            raise RuntimeError(
                f'Resume refused: {hf_name} records n_impacts_applied = {n_applied}, '
                f'but the resolved timeline holds only {events_before + len(later)} '
                'impact(s). Restart the simulation.'
            )
        if any(ev.time > _INIT_STAGE_HORIZON_YR for ev in later[:n_drop]):
            raise RuntimeError(
                f'Resume refused: {hf_name} records n_impacts_applied = {n_applied}, '
                f'but only {events_before} impact(s) precede the resume time {resume_time} yr '
                f'and the next {n_drop} cannot have landed during the init stage '
                f'(t <= {_INIT_STAGE_HORIZON_YR} yr). Restart the simulation.'
            )
        if n_drop > 0:
            log.info(
                'Resume: %d impact(s) after the resume time landed during the init stage '
                'and are not applied again: %s',
                n_drop,
                ', '.join(f'{ev.time:g} yr' for ev in later[:n_drop]),
            )

    hf_row['n_impacts_applied'] = n_applied
    if getattr(handler, 'hf_all', None) is not None and len(handler.hf_all) > 0:
        handler.hf_all.loc[handler.hf_all.index[-1], 'n_impacts_applied'] = float(n_applied)

    pending = getattr(handler, 'impact_events', None)
    if module_on and pending:
        handler.impact_events = [ev for ev in pending if ev.time > resume_time][n_drop:]

    if accreted <= 0.0:
        # Inform user when continuing from configured mass, which occurs either
        # prior to any impacts or when resuming from an older helpfile format.
        if config.accretion.module is not None:
            log.info(
                'No accreted rock recorded before this resume: continuing from the '
                'configured mass of %.4f M_earth. If this run had already applied an '
                'impact, its helpfile predates the ledger and that growth is lost.',
                config.planet.mass_tot,
            )
        return

    config.planet.mass_tot += accreted / M_earth

    base_a, base_e = _current_orbit(hf_row, config)
    config.orbit.semimajoraxis = base_a / AU
    config.orbit.eccentricity = base_e

    log.info(
        'Restored accretion state: %.4f M_earth at %.5f AU, e = %.4f '
        '(%.3e kg of rock accreted before the resume)',
        config.planet.mass_tot,
        config.orbit.semimajoraxis,
        config.orbit.eccentricity,
        accreted,
    )


def apply_due_impacts(handler: Proteus, is_snapshot: bool) -> list[ImpactEvent]:
    """Apply the impacts the step just taken reached, each once and in time order.

    An impact is applied at the end of the first step that reaches its time. In a
    chain of impacts each less than ``SUBYEAR_TIME_RESOLUTION`` after the one
    before, that can be later than the impact time by up to the chain span. A
    chain spanning that resolution or more gets one warning, on the row that lands
    its last impact, naming its span and the largest delay.

    Parameters
    ----------
    handler : Proteus
        Coupler state; ``impact_events`` loses the applied events and
        ``impact_chain`` holds (first time, landing time, largest delay) [yr]
        of a chain whose last impact is still pending.
    is_snapshot : bool
        Whether this row writes a snapshot, which a landing row discards.

    Returns
    -------
    list of ImpactEvent
        The impacts applied on this row.
    """
    from proteus.accretion.common import due_events, landing_time
    from proteus.utils.helper import SUBYEAR_TIME_RESOLUTION

    time_now = handler.hf_row['Time']
    time_previous = time_now - handler.interior_o.dt
    landed = due_events(handler.impact_events, time_previous, time_now)
    if not landed:
        return landed
    end = landing_time(handler.impact_events, time_previous)
    chain = getattr(handler, 'impact_chain', None)
    first, delay = (chain[0], chain[2]) if chain and chain[1] == end else (landed[0].time, 0.0)
    delay = max(delay, time_now - landed[0].time)
    if len(landed) > 1:
        log.info(
            'Impacts at t = %s yr land in one step at %.6e yr',
            ', '.join(f'{e.time:.6e}' for e in landed),
            time_now,
        )
    change = handler.hf_row.get('M_volatile_change', 0.0)
    for event in landed:
        apply_impact(handler, event)
        handler.impact_events.remove(event)
    if getattr(handler, 'init_stage', False):
        # The init stage rebuilds the budgets from config, so its targets hold no change.
        handler.hf_row['M_volatile_change'] = change
    # Discard snapshot taken before remelting so resume does not
    # load an un-melted mantle while keeping post-impact mass.
    if is_snapshot:
        discard_preimpact_snapshot(handler)
    handler.impact_chain = (first, end, delay) if time_now < end else None
    if time_now >= end and end - first >= SUBYEAR_TIME_RESOLUTION:
        log.warning(
            'Impacts from t = %.6e to %.6e yr form a chain %.3e yr wide; they were '
            'applied up to %.3e yr after their times',
            first,
            end,
            end - first,
            delay,
        )
    return landed


def discard_preimpact_snapshot(handler: Proteus) -> None:
    """Drop the interior snapshot a step wrote before an impact re-melted it.

    The interior writes its snapshot while the step is solved, which is before
    the impacts falling in that step are applied at the end of it. When a step
    both writes a snapshot and lands an impact, the snapshot therefore holds
    the mantle from before the re-melt while the helpfile row it shares a time
    with already carries the impact's mass, orbit and volatile budgets.

    Keep the only snapshot on disk for the interior history. If an earlier
    snapshot exists, remove the unusable pre-impact file to save space.
    On resume, :func:`proteus.utils.coupler.select_resumable_snapshot`
    skips any impact row it reaches, even if the snapshot exists.
    PROTEUS replays the impact from an earlier usable pair or refuses
    the restart if replay is impossible.

    Only the interior modules that write a snapshot need this. The dummy and
    boundary interiors carry their state in the helpfile row itself, which is
    already post-impact, and SPIDER has no re-melt path and is refused for
    accretion runs before the first impact.

    Parameters
    ----------
    handler : Proteus
        Proteus object instance, read for the output directory, the interior
        module and the current time.
    """
    if handler.config.interior_energetics.module != 'aragog':
        return

    from proteus.interior_energetics.aragog import (
        discard_snapshot,
        earlier_snapshot_exists,
    )

    output = handler.directories['output']
    time = float(handler.hf_row['Time'])

    handler.interior_o.trap_snapshot = None
    handler.interior_o.trap_seed_snapshot = None
    if not earlier_snapshot_exists(output, time):
        log.warning(
            '    the interior snapshot at %.4e yr predates the re-melt and is the '
            'only one on disk. PROTEUS keeps it for the record. A restart needs '
            'an earlier snapshot to replay the impact.',
            time,
        )
        return

    if discard_snapshot(output, time):
        log.info(
            '    discarded the interior snapshot at %.4e yr: it predates this '
            "step's re-melt, so a resume continues from the previous one",
            time,
        )


def apply_impact(handler: Proteus, event: ImpactEvent) -> None:
    """Apply one giant impact's consequences to the running planet.

    Called once for each impact, at the end of the timestep that lands on
    its time, so the orbit and structure of that step already use the grown
    planet and the next interior solve evolves it from there.

    The impactor's rock is added to the planet's total mass and the interior
    structure is re-solved, so the radius, gravity and the core/mantle split
    follow the new mass at the configured core fraction. With the Zalmoxis or
    the dummy structure the delivered volatiles minus the stripped atmosphere
    are added to ``M_volatile_change``, which their target adds to ``mass_tot``.
    In the init stage ``apply_due_impacts`` sets this column back after the impacts.
    The orbit change updates the running row base (which tides evolve) and the
    configuration reflects the current post-impact orbit.

    Parameters
    ----------
    handler : Proteus
        Proteus object instance, mutated in place.
    event : ImpactEvent
        The impact to apply.
    """
    from proteus.accretion.common import MASS_CLOSURE_RTOL
    from proteus.interior_energetics.impact_structure import settle_structure_after_impact
    from proteus.interior_energetics.wrapper import (
        interior_error_status,
        remelt_mantle,
        solve_structure,
    )
    from proteus.interior_struct.common import (
        record_volatile_change,
        stored_core_target,
        volatile_mass_change,
    )
    from proteus.outgas.wrapper import outgassing_derives_o_kg_total

    config = handler.config
    hf_row = handler.hf_row

    ratio = event.semimajoraxis_ratio
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError(
            f'Impact event at t = {event.time:.4e} yr has non-positive or non-finite '
            f'semimajoraxis_ratio = {ratio!r}'
        )
    try:
        f_remelt = remelt_fraction(config, event)
    except RuntimeError:
        UpdateStatusfile(handler.directories, 21)
        raise

    log.info(
        'Giant impact at t = %.4e yr: target %d struck by %d, adding %.4f M_earth',
        event.time,
        event.id_target,
        event.id_impactor,
        event.mass_delta / M_earth,
    )
    # The first impact of a fresh run was checked at load, against mass_tot.
    first_of_fresh_run = not config.params.resume and not hf_row.get('n_impacts_applied')
    if config.accretion.module in ('timeline', 'morrigan') and not first_of_fresh_run:
        m_planet = _as_float(hf_row.get('M_planet'))
        if not 0.0 < m_planet < math.inf:
            m_planet = config.planet.mass_tot * M_earth
        _warn_target_mass_mismatch(event, m_planet, 'running')

    # Calculate volatile stripping and delivery from the pre-impact state
    # before applying any mass updates.
    log.info(
        '    impactor volatiles: %s; atmosphere loss: %s',
        config.accretion.impactor_volatiles,
        config.accretion.atmloss_module or 'off',
    )
    f_loss = _impact_loss_fraction(config, hf_row, event)
    strip = _target_strip_amounts(config, hf_row, f_loss)
    content = _impactor_volatile_content(config, handler.hf_all, event, hf_row=hf_row)
    content, given = _impactor_silicate_oxygen(config, handler.hf_all, event, hf_row, content)
    delivered, impactor_lost = _partition_impactor_content(config, hf_row, content, f_loss)
    if outgassing_derives_o_kg_total(config):
        o_rock, o_owed = delivered.pop('O', 0.0), 0.0
    else:
        o_rock, o_owed = _return_silicate_oxygen(delivered, given)
    # Refuse a corrupt ledger or a negative or non-finite mass before anything
    # moves; with valid inputs the loss split closes by construction.
    volatile_mass_change(hf_row)
    core_target = stored_core_target(hf_row)
    bad = [f'{e}_kg_atm' for e in element_list if not _valid_mass(hf_row.get(f'{e}_kg_atm'))]
    bad += [
        f'{e}_kg_total' for e in element_list if not _valid_mass(hf_row.get(f'{e}_kg_total'))
    ]
    bad += [
        k for k in ('M_accreted_rock', 'n_impacts_applied') if not _valid_mass(hf_row.get(k))
    ]
    bad += [f'impactor {e}' for e, m in content.items() if not _valid_mass(m)]
    if bad:
        raise RuntimeError(f'impact masses are negative or not finite: {", ".join(bad)}')
    net_volatiles = sum(delivered.values()) - o_owed - sum(strip.values())

    # Snapshot volatile budgets before the structure solve to prevent ppmw
    # recomputation from artificially inflating volatile inventories.
    volatile_budgets = _snapshot_volatile_budgets(hf_row)

    impactor_volatiles = sum(content.values()) - o_rock - o_owed
    impactor_rock = event.mass_delta - impactor_volatiles
    # Validate that volatile mass does not exceed impactor mass beyond numerical
    # closure tolerance. Small negative remainders within tolerance clamp to zero.
    rock_tol = MASS_CLOSURE_RTOL * (event.M_target_before + event.M_impactor)
    if impactor_rock < -rock_tol:
        raise ValueError(
            f'Impactor volatile content {impactor_volatiles:.6e} kg exceeds the '
            f'{event.mass_delta:.6e} kg it adds to the planet, so the impact would '
            f'remove {-impactor_rock:.4e} kg of rock from the interior. With '
            f'accretion.impactor_volatiles = {config.accretion.impactor_volatiles!r}, '
            'the content is set by '
            + (
                'the per-element accretion.impactor_<e>_ppmw budgets, which must '
                'total below 1e6 ppmw.'
                if config.accretion.impactor_volatiles == 'ppmw'
                else "the planet's own composition at the time of impact."
            )
        )
    impactor_rock = max(impactor_rock, 0.0)
    _check_impact_split(content, o_rock, delivered, impactor_lost)
    # After the init stage the dummy structure grows by the rock alone, so the inventory
    # the fO2 buffer moved since its last solve stays out of the interior.
    struct_mass = None
    if config.interior_struct.module == 'dummy' and not getattr(handler, 'init_stage', False):
        struct_mass = _as_float(hf_row.get('M_int_struct'))
        if not 0.0 < struct_mass < math.inf:
            raise RuntimeError(
                f'impact on a dummy structure with M_int_struct = {struct_mass!r} kg; a row '
                'without the structure mass cannot take the impactor rock'
            )
        struct_mass += impactor_rock
    config.planet.mass_tot += impactor_rock / M_earth

    # Record accreted rock and impact counts in the helpfile so resumed runs
    # can restore the accumulated mass and event state.
    hf_row['M_accreted_rock'] = float(hf_row.get('M_accreted_rock') or 0.0) + impactor_rock
    # The core takes its fraction of the impactor rock; a structure without a core target has 0.
    if core_target > 0.0:
        hf_row['M_core_target'] += config.interior_struct.core_frac * impactor_rock
    hf_row['n_impacts_applied'] = int(float(hf_row.get('n_impacts_applied') or 0.0)) + 1
    with interior_error_status(handler.directories):
        solve_structure(
            handler.directories,
            config,
            handler.hf_all,
            hf_row,
            handler.directories['output'],
            thermal_solve=False,
            mass=struct_mass,
        )

        # Restore the conserved volatile budgets over the mass-scaled values the
        # structure solve wrote, so the growth adds rock, not volatiles.
        _restore_volatile_budgets(hf_row, *volatile_budgets)

        # Apply the sized consequences to the whole-planet budgets and refresh the tracked-element
        # total. The Zalmoxis and dummy targets follow the change, so the solves keep the rock mass.
        _apply_volatile_consequences(hf_row, strip, delivered, impactor_lost, f_loss, o_owed)
        record_volatile_change(config, hf_row, net_volatiles)

        # Raise the melted share of the mantle to its initial condition; hotter parts keep their state.
        log.info(
            '    re-melt mode %s, melt fraction %.4g', config.accretion.remelt_mode, f_remelt
        )
        remelt_mantle(
            handler.directories, config, hf_row, handler.interior_o, event, f=f_remelt
        )
        # An impact step cannot stop the volatile exchange, and new melt starts it again
        if f_remelt > 0.0:
            hf_row['gas_melt_exchange_ended'] = 0.0
        stopped = (
            getattr(handler, 'crystallized', False)
            and f_remelt < 1.0
            and remelt_keeps_latch(
                f_remelt, hf_row['Phi_global'], config.params.stop.solid.phi_crit
            )
        )
        hf_row['_Phi_frozen_below'] = 1.0 if stopped else -1.0
        settled = settle_structure_after_impact(
            handler.directories, config, hf_row, handler.interior_o
        )
    if settled and not getattr(handler, 'init_stage', False):
        # The first step solves the structure on the interior temperature once: this was it.
        handler._baseline_structure_done = True
    phi = float(hf_row.get('Phi_global', 1.0))
    if f_remelt < 1.0:
        _warn_solid_after_partial_remelt(config, phi)

    # A full re-melt, or a partial one that leaves melt above stop.solid.phi_crit,
    # lifts the one-way solidification latch, so outgassing resumes.
    if getattr(handler, 'crystallized', False):
        if f_remelt >= 1.0 or not remelt_keeps_latch(
            f_remelt, phi, config.params.stop.solid.phi_crit
        ):
            handler.crystallized = False
            log.info('    solidification latch cleared: the mantle is molten again')
        else:
            log.info('    solidification latch kept: Phi_global = %.3g after the re-melt', phi)

    # Clear the desiccation latch if volatiles were delivered to allow
    # outgassing to resume. The latch will re-evaluate on the next step.
    if delivered and getattr(handler, 'desiccated', False):
        handler.desiccated = False
        log.info('    desiccation latch cleared: the impact delivered volatiles')

    # Apply the impact's relative orbit change to the running row base,
    # updating config to reflect the new orbit and clamping eccentricity.
    base_a, base_e = _current_orbit(hf_row, config)

    requested = base_e + event.eccentricity_change
    eccentricity = min(max(requested, 0.0), _ECC_MAX)

    # A saturated clamp means the impact asked for an orbit the rest of the model
    # cannot represent, so report it rather than absorbing it. Clamping in silence
    # is how a compounding drift in the applied change hides for a whole run.
    if abs(requested - eccentricity) > 1e-12:
        log.warning(
            '    impact asked for eccentricity %.4f, clamped to %.4f: the change it '
            'applies (%+.4f) takes the orbit outside the representable range',
            requested,
            eccentricity,
            event.eccentricity_change,
        )

    new_a = base_a * ratio
    config.orbit.semimajoraxis = new_a / AU
    config.orbit.eccentricity = eccentricity
    hf_row['semimajorax'] = new_a
    hf_row['eccentricity'] = eccentricity

    if config.orbit.instellation_method == 'inst':
        log.info(
            '    planet is now %.4f M_earth, e = %.4f; the orbit step resets the '
            'semi-major axis from orbit.instellationflux',
            config.planet.mass_tot,
            config.orbit.eccentricity,
        )
    else:
        log.info(
            '    planet is now %.4f M_earth at %.5f AU, e = %.4f',
            config.planet.mass_tot,
            config.orbit.semimajoraxis,
            config.orbit.eccentricity,
        )


def _warn_solid_after_partial_remelt(config: Config, phi: float) -> None:
    """Warn when a partial re-melt leaves Phi_global = phi low enough for stop.solid to end the run."""
    solid = config.params.stop.solid
    if solid.enabled and phi <= solid.phi_crit:
        log.warning(
            '    the partial re-melt leaves Phi_global = %.3g <= stop.solid.phi_crit = %.3g: '
            'stop.solid can end the run at the end of this step, with later impacts not applied',
            phi,
            solid.phi_crit,
        )


def _apply_volatile_consequences(
    hf_row: dict,
    strip: dict,
    delivered: dict,
    impactor_lost: dict,
    f_loss: float,
    o_owed: float = 0.0,
) -> None:
    """Apply an impact's sized volatile changes to the whole-planet budgets.

    Debits the stripped target atmosphere from the whole-planet and the
    atmospheric budgets, books it into the escaped-mass ledger the
    desiccation gate audits, credits the delivered impactor volatiles to the
    budgets and to the gate's baseline ``M_vol_initial`` (once escape has
    set one), and refreshes the tracked-element total. The outgassing step
    later this iteration re-equilibrates the atmosphere against the updated
    totals; oxygen, where ``outgassing_derives_o_kg_total``, is derived there either way.

    Parameters
    ----------
    hf_row : dict
        Current helpfile row, mutated in place.
    strip, delivered, impactor_lost : dict
        Per-element masses [kg] sized from the pre-impact state.
    f_loss : float
        Collision loss fraction in [0, 1], reported in the strip log line.
    o_owed : float
        O [kg] that S and N of the impactor still owe to its silicate
        (:func:`_return_silicate_oxygen`). The gas of the planet pays it. Where it holds too
        little, the rest goes to ``O_kg_from_silicate`` and needs S or N in a melt.
    """
    # Debit the atmosphere too: escape on this step sizes its loss from it.
    for e in element_list:
        if e in strip:
            removed = strip[e]
            hf_row[f'{e}_kg_total'] = max(
                0.0, float(hf_row.get(f'{e}_kg_total', 0.0)) - removed
            )
            hf_row[f'{e}_kg_atm'] = max(0.0, float(hf_row.get(f'{e}_kg_atm', 0.0)) - removed)
    if strip:
        stripped_total = sum(strip.values())
        # The mass threshold of the escape step reads it.
        hf_row['M_atm'] = max(0.0, float(hf_row.get('M_atm', 0.0)) - stripped_total)
        hf_row['esc_kg_cumulative'] = (
            float(hf_row.get('esc_kg_cumulative', 0.0)) + stripped_total
        )
        log.info(
            '    impact stripped %.1f%% of the atmosphere: %.3e kg removed',
            100.0 * f_loss,
            stripped_total,
        )
    for e, added in delivered.items():
        hf_row[f'{e}_kg_total'] = float(hf_row.get(f'{e}_kg_total', 0.0)) + added
    if delivered or strip or o_owed > 0.0:
        hf_row['gas_melt_exchange_ended'] = 0.0  # the changed volatiles need a solve
    if o_owed > 0.0:
        # Within the solver error the gas can hold more O than the planet has outside the solid
        paid = min(o_owed, escapable_inventory(hf_row, 'O'), hf_row['O_kg_atm'])
        for column in ('O_kg_total', 'O_kg_atm', 'M_atm'):
            hf_row[column] = max(0.0, float(hf_row.get(column, 0.0)) - paid)
        unpaid = o_owed - paid
        hf_row['O_kg_from_silicate'] = float(hf_row.get('O_kg_from_silicate', 0.0)) + unpaid
    # Credit the escape-balance baseline, or the desiccation gate reads the
    # delivered mass as loss it may accept without escape.
    if (hf_row.get('M_vol_initial') or 0.0) != 0.0:
        hf_row['M_vol_initial'] += sum(delivered.values()) - o_owed
    if delivered:
        log.info(
            '    delivered impactor volatiles [kg]: %s',
            ', '.join(f'{e}={v:.3e}' for e, v in delivered.items()),
        )
    if impactor_lost:
        log.info(
            '    impactor atmosphere lost with the collision [kg]: %s (%.3e total)',
            ', '.join(f'{e}={v:.3e}' for e, v in impactor_lost.items()),
            sum(impactor_lost.values()),
        )

    # Refresh tracked-element total and whole-planet mass from updated budgets
    # so M_planet follows the new element totals for subsequent modules.
    from proteus.interior_energetics.wrapper import update_planet_mass

    update_planet_mass(hf_row)


def _formation_row(hf_all, hf_row=None):
    """Settled initial state of the planet, read from the run's own history.

    The last row of the init epoch (``Time < 1`` yr, the same discriminator the
    outgassing warm start uses), or the first row when no init row exists. When no
    history is available yet (step 0), falls back to the current step row.

    Raises
    ------
    RuntimeError
        If neither history nor step row is available.
    """
    if hf_all is not None and len(hf_all) > 0:
        init_rows = hf_all[hf_all['Time'] < 1.0]
        return init_rows.iloc[-1] if len(init_rows) else hf_all.iloc[0]
    if hf_row is not None:
        return hf_row
    raise RuntimeError(
        'Cannot scale impactor volatiles to the planet: no helpfile history '
        'is available to read the formation composition from.'
    )


def _primordial_mass_fractions(hf_all, hf_row=None) -> dict:
    """Volatile mass fractions of the planet at formation (:func:`_formation_row`) [kg/kg].

    Parameters
    ----------
    hf_all : pd.DataFrame or None
        Full helpfile history of the run.
    hf_row : dict or None, optional
        Current step row, consulted when ``hf_all`` is None or empty.

    Returns
    -------
    dict
        Mapping of volatile element to ``<e>_kg_total / M_planet`` at the
        formation state.

    Raises
    ------
    RuntimeError
        If neither history nor step row is available, or the formation row
        carries no positive finite planet mass or a non-finite element budget.
    """
    t0 = _formation_row(hf_all, hf_row)
    m_planet = float(t0.get('M_planet', 0.0))
    if not 0.0 < m_planet < math.inf:
        raise RuntimeError(
            'Cannot scale impactor volatiles to the planet: the formation row '
            f'carries M_planet = {m_planet!r}.'
        )

    fractions = {e: float(t0.get(f'{e}_kg_total', 0.0)) / m_planet for e in _VOLATILE_ELEMENTS}
    if not all(math.isfinite(x) for x in fractions.values()):
        raise RuntimeError(
            'Cannot scale impactor volatiles to the planet: the formation row '
            f'carries a non-finite element budget ({fractions}).'
        )
    log.info(
        '    formation composition (M_planet=%.3e kg at t=%.2e yr): %s',
        m_planet,
        float(t0.get('Time', 0.0)),
        ', '.join(f'{e}={x:.2e}' for e, x in fractions.items() if x > 0.0),
    )
    return fractions


def _impactor_volatile_content(config, hf_all, event: ImpactEvent, hf_row=None) -> dict:
    """Total volatile mass the impactor carries, per element [kg].

    Dispatches on ``accretion.impactor_volatiles``: a dry impactor carries
    nothing; ``match_planet`` scales the planet's formation mass fractions to
    the impactor mass, on the assumption that every embryo in the dynamical
    model co-formed from the same disk material; ``ppmw`` uses the configured
    per-element budgets. Only positive contributions are returned.
    """
    mode = config.accretion.impactor_volatiles
    content: dict[str, float] = {}

    if mode == 'match_planet':
        fractions = _primordial_mass_fractions(hf_all, hf_row=hf_row)
        for e, x0 in fractions.items():
            if x0 > 0.0:
                content[e] = x0 * event.M_impactor
    elif mode == 'ppmw':
        for e in _PPMW_ELEMENTS:
            ppmw = getattr(config.accretion, f'impactor_{e}_ppmw')
            if ppmw > 0.0:
                content[e] = event.M_impactor * ppmw / 1.0e6

    return content


def _impactor_silicate_oxygen(
    config, hf_all, event: ImpactEvent, hf_row: dict, content: dict
) -> tuple[dict, float]:
    """Volatiles of the impactor with their O at the impact, and the O its silicate gives, in kg.

    An impactor with the composition of the planet has the oxygen budget of the formation row in
    proportion. It splits S and N between gas and mantle as the planet does at the impact, so its
    volatiles hold that budget plus the O for the S and nitride of its mantle, or no O where this
    is below 0. The ``ppmw`` budgets give the O of the impactor itself, so there it is 0.
    """
    if config.accretion.impactor_volatiles != 'match_planet' or not content:
        return content, 0.0
    t0 = _formation_row(hf_all, hf_row)
    formed = float(t0.get('O_kg_from_silicate', 0.0)) / float(t0['M_planet']) * event.M_impactor
    if not _valid_mass(formed):
        raise RuntimeError(f'O from the silicate of the impactor is {formed!r} kg')
    budget = content.get('O', 0.0) - formed
    per_s, per_n = oxygen_per_kg(config)
    nitride = hf_row.get('N_kg_nitride', 0.0) + hf_row.get('N_kg_nitride_trapped', 0.0)
    n_total = float(hf_row.get('N_kg_total', 0.0))
    o_mantle = per_s * content.get('S', 0.0) * (1.0 - _atmosphere_fraction(hf_row, 'S'))
    if n_total > 0.0:
        o_mantle += per_n * content.get('N', 0.0) * min(nitride / n_total, 1.0)
    o_volatile = max(budget + o_mantle, 0.0)
    return content | {'O': o_volatile}, o_volatile - budget


def _return_silicate_oxygen(delivered: dict, given: float) -> tuple[float, float]:
    """Give the silicate of the impactor its O back; the next solve lets S and N take it again.

    The planet conserves ``O_kg_total - O_kg_from_silicate``, so the impactor adds its O less
    ``given`` [kg]. The O that arrives in ``delivered`` pays first and is lowered in place.
    Where it is too little, the budget of the impactor is below 0 and the rest is still owed.

    Returns
    -------
    (o_rock, o_owed) : tuple of float
        O that joins the rock of the impactor and O that its S and N still owe to it [kg].
    """
    o_rock = min(given, delivered.get('O', 0.0))
    if o_rock > 0.0:
        delivered['O'] -= o_rock
    return o_rock, given - o_rock


def _check_impact_split(content: dict, o_rock: float, delivered: dict, lost: dict) -> None:
    """Refuse an impact split that loses or creates mass.

    Per element, the delivered and the lost impactor volatiles plus, for oxygen, the
    oxygen put into the rock ``o_rock`` [kg] must equal the impactor content [kg] within
    1e-12 of it, and every part must be >= 0. An element with no content, or a content
    of exactly 0, has a tolerance of 0: its parts must all be 0. Where ``mass_delta`` is
    below the content less ``o_rock``, the rock clamps to 0 and ``o_rock`` is booked
    nowhere; the clamp admits at most ``MASS_CLOSURE_RTOL`` (1e-6) of the target plus
    impactor mass.

    Raises
    ------
    RuntimeError
        If a part is negative or an element does not close; nothing has moved yet.
    """
    total: dict[str, float] = {}
    bad_parts = []
    for name, part in (('delivered', delivered), ('lost', lost), ('rock', {'O': o_rock})):
        for e, m in part.items():
            if not m >= 0.0:
                bad_parts.append(f'{name} {e} {m:.6e} kg')
            total[e] = total.get(e, 0.0) + m
    bad = [
        e
        for e in sorted(set(total) | set(content))
        if not abs(total.get(e, 0.0) - content.get(e, 0.0)) <= 1e-12 * content.get(e, 0.0)
    ]
    if bad or bad_parts:
        raise RuntimeError(
            'impact split does not close: '
            + ', '.join(
                bad_parts
                + [
                    f'{e} parts {total.get(e, 0.0):.6e} kg against content '
                    f'{content.get(e, 0.0):.6e} kg'
                    for e in bad
                ]
            )
        )


def _atmosphere_fraction(hf_row: dict, element: str) -> float:
    """Share of ``element`` in the atmosphere of the planet, in [0, 1].

    For an element the planet no longer holds, it is the share of all volatile elements.
    """
    held = float(hf_row.get(f'{element}_kg_total', 0.0)) > 0.0
    elements = [element] if held else _VOLATILE_ELEMENTS
    total = sum(float(hf_row.get(f'{e}_kg_total', 0.0)) for e in elements)
    atm = sum(float(hf_row.get(f'{e}_kg_atm', 0.0)) for e in elements)
    return min(max(atm / total, 0.0), 1.0) if total > 0.0 else 0.0


def _partition_impactor_content(
    config, hf_row: dict, content: dict, f_loss: float
) -> tuple[dict, dict]:
    """Split the impactor's volatiles into a delivered and a lost part [kg].

    The impactor's internal partitioning is unknowable, so the planet's own
    atmosphere-versus-interior split per element at impact time is mirrored
    onto it. The impactor's atmospheric part is then lost with the same
    collision loss fraction that strips the target's atmosphere, and the
    remainder of its content is delivered: a fast head-on impact loses
    nearly all of it, a slow grazing one delivers most of it, and with loss
    disabled the whole content arrives. The mirror understates a smaller
    body's atmospheric fraction (it equilibrates at lower surface
    pressure), so delivery is somewhat overestimated.

    For an element the planet no longer holds, the per-element mirror is
    undefined and the planet's bulk atmospheric fraction is used instead.

    Parameters
    ----------
    config : Config
        Model configuration; read for the loss-module switch.
    hf_row : dict
        Current helpfile row, supplying the partitioning mirror.
    content : dict
        Per-element volatile mass the impactor carries [kg].
    f_loss : float
        Collision loss fraction in [0, 1] applied to the atmospheric part.

    Returns
    -------
    (delivered, lost) : tuple of dict
        Per-element masses delivered into the planet and lost to space [kg].
    """
    if config.accretion.atmloss_module is None or f_loss <= 0.0:
        return dict(content), {}

    delivered: dict[str, float] = {}
    lost: dict[str, float] = {}
    mirror: dict[str, float] = {}
    for e, mass in content.items():
        mirror[e] = _atmosphere_fraction(hf_row, e)
        lost_e = mass * mirror[e] * f_loss
        if lost_e > 0.0:
            lost[e] = lost_e
        if mass - lost_e > 0.0:
            delivered[e] = mass - lost_e

    if mirror:
        log.info(
            '    impactor atmospheric fraction per element (planet mirror): %s',
            ', '.join(f'{e}={f:.2f}' for e, f in mirror.items()),
        )
    return delivered, lost


def _target_strip_amounts(config, hf_row: dict, f_loss: float) -> dict:
    """Mass the impact strips from the target's atmosphere, per element [kg].

    Sizes the debit from the pre-impact state without mutating it: each element
    loses the loss fraction of its own atmospheric mass, which is what
    partitioning the total stripped mass in proportion to the atmospheric
    abundances amounts to. The collision reaches only the atmosphere, so the
    per-element loss is capped at the whole-planet total as well, and the
    dissolved interior inventory is left intact.

    The debit is deliberately NOT routed through the continuous-escape path.
    That path, except on a mantle frozen with freeze_volatiles, applies a
    desiccation floor which zeroes an element's whole-planet total once it
    falls below the outgassing mass threshold, a
    reasonable convention for an element being ground down over many steps but
    wrong for a single collision: it would delete dissolved mantle inventory
    the impact never touched and book it as mass lost to space.

    An atmosphere below the outgassing mass threshold is treated as nothing to
    strip, the same convention continuous escape applies to it.

    Parameters
    ----------
    config : Config
        Model configuration; read for the outgassing mass threshold.
    hf_row : dict
        Current helpfile row, read only.
    f_loss : float
        Collision loss fraction in [0, 1] from :func:`_impact_loss_fraction`.
    """
    if f_loss <= 0.0:
        return {}

    m_atm = sum(float(hf_row.get(f'{e}_kg_atm', 0.0)) for e in element_list)
    if m_atm < mass_threshold(config, hf_row):
        log.info(
            '    impact atmosphere loss: atmosphere below the mass threshold, not stripped'
        )
        return {}

    strip = {}
    for e in element_list:
        atm_e = float(hf_row.get(f'{e}_kg_atm', 0.0))
        removed = min(f_loss * atm_e, float(hf_row.get(f'{e}_kg_total', 0.0)))
        if removed > 0.0:
            strip[e] = removed
    return strip


def _impact_loss_fraction(config, hf_row: dict, event: ImpactEvent) -> float:
    """Fraction of the atmosphere removed by this impact [0-1].

    Dispatches on ``accretion.atmloss_module``. The constant module returns
    the configured fixed fraction; the zephyrus module evaluates giant-impact
    erosion scaling laws through ``zephyrus.collision.impact_loss``, selecting
    either ``kegerreis2020`` or ``roche2026`` via ``accretion.atmloss_law``.
    The collision parameters come from the impact record so the speed, masses,
    radii, densities, and angle stay in the one frame the dynamical model
    produced them in (event mass is the total mass; the refractory mass passed
    to roche2026 is that times (1 - f_atm), and its ``v_impact`` is the speed
    at first contact). Kegerreis et al. (2020) take the radii at the base of
    the atmosphere, the bulk densities without it, and name their scenarios by
    atmosphere-free masses; the total event mass changes X by a relative amount
    of order f_atm. The target atmospheric fraction ``f_atm`` comes from the
    running planet state (the sum of ``<e>_kg_atm`` over ``M_planet`` across
    all elements including rock vapour; vapour adds to the envelope mass the
    law sees, but PROTEUS does not debit stripped rock vapour because its
    inventory re-equilibrates with the magma ocean at each step).
    The returned fraction applies to the target's atmosphere and to a
    volatile-bearing impactor's atmospheric part alike. PROTEUS itself ships
    no impact loss physics.

    When ``kegerreis2020`` is selected and the planet's atmosphere exceeds a
    few percent of its mass, the fitted thin-atmosphere regime no longer
    covers the impact and a warning is logged; when ``roche2026`` is selected
    and collision parameters fall outside its fitted range, one warning is logged
    per impact listing the extrapolated parameters.

    Parameters
    ----------
    config : Config
        Model configuration; reads ``accretion.atmloss_module``,
        ``accretion.atmloss_law``, and ``accretion.atmloss_frac``.
    hf_row : dict
        Current helpfile row, supplying planet mass and volatile budgets for
        ``f_atm`` and domain checks.
    event : ImpactEvent
        The impact being applied (the collision parameters the law reads).

    Returns
    -------
    float
        Loss fraction in [0, 1]. Zero when the loss is disabled.

    Raises
    ------
    ValueError
        If a loss module returns a fraction outside [0, 1], or if
        ``accretion.atmloss_law = 'roche2026'`` encounters an invalid
        ``M_planet``, invalid atmosphere mass, or ``f_atm >= 1`` in ``hf_row``.
        The debit partitioning is only meaningful on [0, 1], so a provider
        violating it is a contract error, not a value to clamp silently.
    ImportError
        If the zephyrus module is selected but the installed fwl-zephyrus
        does not provide ``zephyrus.collision.impact_loss``.
    """
    atmloss_module = config.accretion.atmloss_module
    if atmloss_module is None:
        return 0.0

    match atmloss_module:
        case 'constant':
            f_loss = float(config.accretion.atmloss_frac)
        case 'zephyrus':
            f_loss = _zephyrus_loss_fraction(config, hf_row, event)
        case _:
            raise ValueError(f"Invalid accretion.atmloss_module: '{atmloss_module}'")

    if not 0.0 <= f_loss <= 1.0:
        raise ValueError(
            f'Impact atmosphere loss fraction must be in [0, 1], got {f_loss!r} '
            f"from atmloss_module '{atmloss_module}'"
        )
    return f_loss


def _snapshot_volatile_budgets(hf_row: dict) -> tuple[dict, float]:
    """Capture the whole-planet volatile element budgets and the O from the silicate [kg].

    Parameters
    ----------
    hf_row : dict
        Current helpfile row.

    Returns
    -------
    budgets : dict
        Mapping of volatile element symbol to its ``<e>_kg_total`` value [kg],
        for the elements conserved across an impact's mass growth. Only the
        elements that already carry a budget in the row are captured, so the
        restore conserves what existed rather than fabricating zero-valued keys
        for volatiles the run does not track.
    o_silicate : float
        ``O_kg_from_silicate`` [kg].
    """
    budgets = {
        e: float(hf_row[f'{e}_kg_total'])
        for e in _VOLATILE_ELEMENTS
        if f'{e}_kg_total' in hf_row
    }
    return budgets, float(hf_row.get('O_kg_from_silicate', 0.0))


def _restore_volatile_budgets(hf_row: dict, budgets: dict, o_silicate: float) -> None:
    """Write the conserved budgets back into the helpfile row.

    Parameters
    ----------
    hf_row : dict
        Current helpfile row, mutated in place.
    budgets, o_silicate : dict, float
        Snapshot returned by :func:`_snapshot_volatile_budgets`.
    """
    for element, kg in budgets.items():
        hf_row[f'{element}_kg_total'] = kg
    hf_row['O_kg_from_silicate'] = o_silicate


def _drop_events_before_start(
    events: list[ImpactEvent], time_start: float, resumed: bool = False
) -> list[ImpactEvent]:
    """Remove impacts that precede the current point on the time axis.

    On a fresh run the configuration owns the planet's initial mass and orbit,
    so an impact landing before the run begins cannot be applied without
    contradicting it. Such impacts are reported rather than dropped in silence,
    since they usually mean the time offset needs adjusting.

    On a resume the same filter serves the opposite purpose: it removes impacts
    the earlier session already applied, whose mass the planet is carrying and
    whose rock is restored from the helpfile. Those are not missing from the
    run, so they are reported as already applied and the offset advice is
    withheld, because acting on it would apply them a second time.

    Parameters
    ----------
    events : list of ImpactEvent
        Timeline, in time order.
    time_start : float
        Simulation time at the start of the run [yr].
    resumed : bool
        Whether this run is resuming an earlier session.

    Returns
    -------
    kept : list of ImpactEvent
        Impacts after the current point on the time axis.
    """
    kept = [e for e in events if e.time > time_start]
    dropped = len(events) - len(kept)

    if dropped:
        missed_mass = sum(e.mass_delta for e in events if e.time <= time_start)
        if resumed:
            log.info(
                '%d impact(s) fall at or before the resume point (t = %.4e yr) and were '
                'applied by an earlier session, adding %.4f M_earth that the planet is '
                'already carrying.',
                dropped,
                time_start,
                missed_mass / M_earth,
            )
        else:
            log.warning(
                '%d impact(s) fall at or before the start of the run (t = %.4e yr) and '
                'will not be applied, because the configured planet mass and orbit define '
                'the initial state. They would have added %.4f M_earth. Adjust '
                'accretion.time_offset to bring them into the simulated interval.',
                dropped,
                time_start,
                missed_mass / M_earth,
            )

    log.info('Scheduled %d impact(s)', len(kept))
    if kept:
        log.info('    first at %.4e yr, last at %.4e yr', kept[0].time, kept[-1].time)

    return kept
