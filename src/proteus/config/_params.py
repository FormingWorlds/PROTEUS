"""This module describes the parameters for the data location, data output, and logging.
It also defines stopping criteria."""

from __future__ import annotations

from attrs import define, field
from attrs.validators import ge, gt, in_, lt, optional

from ._converters import none_if_none


def valid_path(instance, attribute, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{attribute.name}' must be a non-empty string")


def max_bigger_than_min(instance, attribute, value):
    """The maximum must exceed the minimum on the same section."""
    if value <= instance.minimum:
        raise ValueError("'maximum' has to be bigger than 'minimum'.")


def valid_mod(instance, attribute, value):
    if value is None:
        return
    if value < 0:
        raise ValueError(f"Parameter '{attribute.name}' must be None or at least 0.")


@define
class OutputParams:
    """Parameters for output files and logging.

    Note that `write_mod` and `dt_write_rel` are independent triggers for
    writing output files. The model will write output if either trigger
    is individually satisfied.

    Attributes
    ----------
    path: str
        Output folder name inside ``PROTEUS/output/``. Set to ``"auto"``
        (default) for a unique timestamped name (``run_YYYYMMDD_HHMMSS_xxxx``),
        or any string for a fixed folder (e.g. ``"my_earth_run"``).
    logging: str
        Log verbosity. Choices: 'INFO', 'DEBUG', 'ERROR', 'WARNING'.
    plot_fmt: str
        Plotting output file format. Choices: "png", "pdf".
    write_mod: int
        Write data every n iterations. 0 switches off this trigger; ``dt_write_rel``, the
        target times of ``atmos_chem.times`` and the write at the end of the run still act.
    dt_write_rel: float
        Write data when the time since the last write reaches this fraction of the current
        simulation time. While the simulation time is below 1 yr, the fraction is of 1 yr.
        0 switches off this trigger.
    plot_mod: int | None
        Plotting frequency. 0: wait until completion. n: every n iterations. None: never plot.
    archive_mod: int | None
        Archive frequency. 0: wait until completion. n: every n iterations. None: never archive.
    remove_sf: bool
        Remove SOCRATES spectral files after model terminates.
    """

    path: str = field(default='auto', validator=valid_path)
    logging: str = field(default='INFO', validator=in_(('INFO', 'DEBUG', 'ERROR', 'WARNING')))
    plot_fmt: str = field(default='png', validator=in_(('pdf', 'png')))
    write_mod: int = field(default=1, validator=ge(0))
    dt_write_rel: float = field(default=0.0, validator=ge(0))
    # Type hint includes `str` so cattrs can structure the literal string
    # "none" before the `none_if_none` converter maps it to Python None.
    # Without `str` in the union, `int("none")` raises ValueError at
    # structure time. Same pattern as star._star.Mors.rot_period.
    plot_mod: int | str | None = field(default=5, validator=valid_mod, converter=none_if_none)
    archive_mod: int | str | None = field(
        default=None, validator=valid_mod, converter=none_if_none
    )
    remove_sf: bool = field(default=False)


@define
class TimeStepParams:
    """Parameters for time-stepping.

    Attributes
    ----------
    minimum: float
        Minimum absolute time-step size [yr] after the static and initial steps.
        Escape and the drain cap stop at
        ``minimum * escape.step_dt_floor_frac``, and other caps, among them
        growth, evection, bolometric clamp, the final-time cap, solver retries,
        mushy-zone limiting, and impact landing steps, can go lower.
    minimum_rel: float
        Minimum relative time-step size [dimensionless]. The floor of a step
        is dtfloor = ``minimum + minimum_rel * t``, where t is the model time,
        or the time since the last giant impact.
    maximum: float
        Maximum time-step size [yr].
    initial: float
        Time-step size [yr] while there are at most ``window + 3`` rows, counted
        from the start of the run (initialisation included) or from the row of the
        last giant impact. This includes rows with carried fluxes. Steps in the
        first 2 yr of model time are 1 yr.
    starspec: float
        Interval after which the next step recalculates the stellar spectrum [yr]. A star
        with an evolution track also gets a new spectrum when its effective temperature
        changes by more than 50 K or its log10(g) by more than 0.1. An impact also triggers
        an update if the distance used to scale the spectrum changes.
    starinst: float
        Interval between instellation updates [yr]. A giant impact also triggers
        an update on the impact row.
    method: str
        Time-stepping method. All methods start with a trial step of 1 yr
        while model time is below 2 yr. From 2 yr onwards, they use
        dt.initial while the history has at most dt.window + 3 rows.
        With 'maximum', the trial step then equals dt.maximum.
        The step limits can change the trial step.
    propconst: float
        Proportionality constant (proportional method): a step is the model
        time, or the time since the last giant impact, divided by it.
    atol: float
        Absolute tolerance (adaptive method) on the change of F_atm [W m-2]
        and of Phi_global [1] over the last steps; the step grows while both
        changes are smaller than ``rtol * abs(value) + atol``. With ``atol`` above 1,
        the melt fraction never limits the step.
    rtol: float
        Relative tolerance on the same 2 changes (adaptive method) [dimensionless].
    scale_incr: float
        Scale factor to grow time-step on a successful adaptive step
        [dimensionless, must be >1].
    scale_decr: float
        The adaptive method multiplies the step by this factor when the change of
        F_atm or of Phi_global reaches its tolerance [dimensionless, in (0, 1)].
    window: int
        Number of previous steps to consider for adaptive-method comparison
        [dimensionless].
    max_growth_factor: float
        Cap on the dt growth ratio between consecutive steps [dimensionless].
        Bounds dtswitch / dtprev, preventing large jumps that can wedge the
        interior solver; 0 (default) disables the cap. The step that lands
        on a giant impact does not count as dtprev.
    maximum_rel: float
        Time-fraction allowance added to ``dt.maximum`` on every step
        [dimensionless]. The effective per-step cap is the sum
        ``dt.maximum + maximum_rel * Time``, so at the default 1.0 the
        allowance grows linearly with simulation Time, and the absolute
        ``dt.maximum`` acts as the early-time floor (cap doubles at
        ``Time = dt.maximum``). Set ``maximum_rel = 0.0`` to disable the
        time-proportional allowance and recover the strict
        ``dt = min(dt.maximum, ...)`` cap.
    mushy_maximum: float
        Maximum time-step size [yr] during the mushy-zone transition
        (``phi_crit < Phi_global < mushy_upper``). Tighter than
        ``maximum`` because the interior solver hits stiffness
        cliffs in this regime (phase-boundary Jgrav + rheology
        contrast). Set to 0 (default) to disable the mushy-regime
        cap, in which case ``maximum`` applies throughout. A
        typical value for Aragog at 1 M_E is ~4e3 yr; see
        ``input/tutorials/tutorial_earth.toml``.
    afe_max_rel_change: float
        Largest relative change of the Fe-metal activity
        (``a_fe_max_mantle``, melt-redox tracker) allowed between two
        consecutive steps [dimensionless]. The next step is capped at
        ``dt_prev * afe_max_rel_change / |Δa_Fe / a_Fe|``, the change of
        the last step extrapolated at its own rate, and not below dtfloor
        (see ``minimum_rel``). Applies only while both of the last two
        steps tested a cell (``a_fe_max_mantle > 0``), i.e. under
        ``planet.fO2_source = "from_mantle_redox"`` with
        ``planet.interior_chem.metal_saturation = true``. Default 0.03; 0 disables the
        cap.
    mushy_upper: float
        Upper bound of the mushy regime [dimensionless melt
        fraction]. A ``mushy_maximum`` above 0 caps the time step
        while ``stop.solid.phi_crit < Phi_global < mushy_upper``.
    evection_maximum: float | str
        Ceiling on the time-step size [yr] while the planet-satellite
        system is inside, or approaching, the evection resonance band.
        Default ``'none'`` switches off this ceiling and the limit of
        ``evection_target_rel_de``; ``evection_growth_factor`` can still
        limit the step.
    evection_target_rel_de: float
        Target maximum fractional change in ``eccentricity_sat`` per
        macro-step while inside/approaching the evection band. Obliqua's
        own adaptive mode-window selection is keyed on the eccentricity
        it is given at call time, and that window is then held fixed for
        the whole of the following macro-step, so a large fractional swing
        in ``e`` within one step risks needing modes outside that window.
        Default 0.05 (5%).
    evection_de_floor: float
        Floor on the eccentricity value used in the
        ``evection_target_rel_de`` ratio's denominator, so a tiny
        eccentricity right at capture onset does not make the allowed
        step blow up. Default 0.02.
    evection_rate_window: int
        Number of trailing accepted macro-steps used to estimate the
        SECULAR ``|de/dt|`` this cap bounds against (a least-squares
        linear fit for windows > 2, the plain two-point difference at
        the default of 2). Default 2, preserves the two-point behaviour.
    evection_growth_factor: float | str
        Cap on the dt growth ratio between consecutive steps while the
        system is inside/approaching the evection band, or within
        ``evection_cooldown_iters`` steps of having left it. Separate
        from the global ``max_growth_factor`` (which most evection runs
        leave disabled, since it would also throttle ordinary bulk
        evolution for the rest of the run). Must be > 0 when set. Default
        ``'none'`` (disabled).
    evection_cooldown_iters: int | str
        Number of PROTEUS iterations, after the system is no longer judged
        in/near the evection band, during which ``evection_growth_factor``
        remains active. Refreshed to this value on every iteration the
        zone is active, so a long stay in the band does not exhaust it
        before exit. Must be > 0 when set. Default ``'none'`` (no cooldown
        tail; growth limiting turns off the instant the zone is left).
    hysteresis_iters: int
        Number of accepted steps that limit a requested increase to the
        factor ``hysteresis_sfinc`` after a slowdown. Retries use no extra counts.
        A hold leaves the count unchanged. Another slowdown resets it to
        this value. Zero disables the limit.
    hysteresis_sfinc: float
        Upper bound on the adaptive growth factor while the counter
        is positive. The controller uses the smaller of this value
        and ``scale_incr``.
    impact_maximum: float
        Ceiling [yr] for the step that reaches a scheduled giant
        impact. Such a step is otherwise clamped only to the time left
        before the impact, which after a long quiescent phase can
        itself be large. With the ceiling set, a reaching step longer
        than ``max(impact_maximum, dtfloor)`` (see ``minimum_rel``) is cut to
        an equal fraction of the time left; later steps are evaluated again,
        and the step that lands is no longer than
        ``max(impact_maximum, dtfloor)``. Set to 0 (default) to
        disable. Independent of this setting, the step
        that lands on an impact can be shorter than dtfloor, a step
        ending at most 1e-3 yr short of an impact is extended onto it
        (unless the step already reaches stop.time.maximum), and an
        impact is applied at the end of the first step that reaches its
        time. Impacts each less than 1e-3 yr after the one before form a
        chain that the step aims at the last of, so an impact in a chain
        can be applied later than its time by up to the chain span; a
        chain spanning 1e-3 yr or more is logged as a warning.
    """

    starspec: float = field(default=1e8, validator=ge(0))
    starinst: float = field(default=1e2, validator=ge(0))

    method: str = field(
        default='adaptive', validator=in_(('proportional', 'adaptive', 'maximum'))
    )

    propconst: float = field(default=52.0, validator=gt(0))
    atol: float = field(default=0.02, validator=gt(0))
    rtol: float = field(default=0.10, validator=gt(0))
    scale_incr: float = field(default=1.6, validator=gt(1))
    scale_decr: float = field(default=0.8, validator=(gt(0), lt(1)))
    window: int = field(default=3, validator=ge(1))

    minimum: float = field(default=1e2, validator=gt(0))
    minimum_rel: float = field(default=1e-5, validator=gt(0))
    maximum: float = field(default=1e7, validator=gt(0))
    maximum_rel: float = field(default=1.0, validator=ge(0))
    initial: float = field(default=3e1, validator=gt(0))

    # Stiffness-aware adaptive time-stepping extensions.
    # Defaults OFF (mushy_maximum=0, hysteresis_iters=0); enable via
    # positive config values. The evection_* trio below use 'none' rather
    # than 0 as their opt-out sentinel (see each field's own docstring
    # above): 0 is not a meaningful value for any of the three (a zero
    # ceiling/growth-factor/cooldown is behaviourally identical to
    # disabled, so collapsing that ambiguity into an explicit 'none'
    # avoids a silently-degenerate positive-looking config value).
    mushy_maximum: float = field(default=0.0, validator=ge(0))
    mushy_upper: float = field(default=0.99, validator=(gt(0), lt(1)))
    evection_maximum: float | str = field(
        default=None, validator=optional(gt(0)), converter=none_if_none
    )
    evection_target_rel_de: float = field(default=0.05, validator=gt(0))
    evection_de_floor: float = field(default=0.02, validator=gt(0))
    evection_rate_window: int = field(default=2, validator=ge(2))
    evection_growth_factor: float | str = field(
        default=None, validator=optional(gt(0)), converter=none_if_none
    )
    evection_cooldown_iters: int | str = field(
        default=None, validator=optional(gt(0)), converter=none_if_none
    )
    hysteresis_iters: int = field(default=0, validator=ge(0))
    hysteresis_sfinc: float = field(default=1.1, validator=ge(1.0))
    impact_maximum: float = field(default=0.0, validator=ge(0))

    # Cap on dt growth ratio between consecutive steps. Bounds
    # dtswitch / dtprev to at most max_growth_factor, preventing
    # large dt jumps that can push stiff solvers past their error-test
    # margin. Default 0.0 = disabled. Typical value for
    # stability-sensitive runs is 3.0; CHILI Aragog
    # sets this to smooth the initial 10x dt jump that can wedge CVODE.
    max_growth_factor: float = field(default=0.0, validator=ge(0))

    # Cap on the relative change of the Fe-metal activity between steps
    # (melt-redox tracker, a_fe_max_mantle). 0 disables it.
    afe_max_rel_change: float = field(default=0.03, validator=ge(0))


@define
class StopIters:
    """Parameters for iteration number criteria.

    Attributes
    ----------
    enabled: bool
        Enable criteria if True
    minimum: int
        When enabled, the iteration count must exceed this value for the
        regular stop checks to end the run.
    maximum: int
        When enabled, this criterion is met once the iteration count exceeds
        this value. The minimum time and strict mode can delay the stop.
    """

    enabled: bool = field(default=True)
    minimum: int = field(default=5, validator=ge(0))
    maximum: int = field(default=9000, validator=max_bigger_than_min)


@define
class StopTime:
    """Parameters for maximum time criteria.

    Attributes
    ----------
    enabled: bool
        Enable criteria if True
    minimum: float
        When enabled, the model time must reach this value [yr] for the
        regular stop checks to end the run.
    maximum: float
        When enabled, this criterion is met when the model time reaches or
        exceeds this value [yr].
    """

    enabled: bool = field(default=True)
    maximum: float = field(default=6e9, validator=max_bigger_than_min)
    minimum: float = field(default=1e3, validator=ge(0))


@define
class StopSolid:
    """Parameters for solidification criteria.

    Attributes
    ----------
    enabled: bool
        Enable termination at solidification if True.
    phi_crit: float
        Model will terminate (if enabled) or freeze volatiles (if
        freeze_volatiles) when global melt fraction is at or below this value.
    freeze_volatiles: bool
        When True, outgassing stops at crystallization (Phi_global <= phi_crit)
        and escape still removes gas. Dissolved volatiles are trapped in the
        solid mantle and preserved in the helpfile. Set ``enabled = false`` to continue
        after that: the stop uses the same ``phi_crit``.
        When False, outgassing continues regardless of melt fraction.
    """

    phi_crit: float = field(default=0.01, validator=(gt(0), lt(1)))
    enabled: bool = field(default=True)
    freeze_volatiles: bool = field(default=False)


@define
class StopRadeqm:
    """Parameters for radiative equilibrium stopping criteria.

    Attributes
    ----------
    enabled: bool
        Enable criteria if True
    atol: float
        Absolute tolerance on energy balance [W m-2].
    rtol: float
        Relative tolerance on energy balance.
    """

    enabled: bool = field(default=True)
    atol: float = field(default=1.0, validator=gt(0))
    rtol: float = field(default=1e-3, validator=ge(0))


@define
class StopEscape:
    """Parameters for escape stopping criteria.

    Attributes
    ----------
    enabled: bool
        Enable criteria if True
    p_stop: float
        Model will terminate when surface pressure is at or below this value [bar]. It
        does not stop before params.stop.time.minimum. For a low value, the element mass
        threshold falls below outgas.mass_thresh, so that escape can reach the pressure
        ([rule](https://proteus-framework.org/PROTEUS/Explanations/outgas.html#the-mass-threshold-of-a-thin-atmosphere)).
    """

    enabled: bool = field(default=True)
    p_stop: float = field(default=3.0, validator=(gt(0), lt(1e6)))


@define
class StopDisint:
    """Parameters for planet disintegration stopping criteria.

    Attributes
    ----------
    enabled: bool
        Use the planet disintegration criteria that ``roche_enabled`` and
        ``spin_enabled`` select, if True.
    roche_enabled: bool
        Check the Roche limit, if ``enabled`` is True.
    offset_roche: float
        Absolute correction (+/-) to (increase/decrease) calculated Roche limit [m].
    spin_enabled: bool
        Check the breakup period, if ``enabled`` is True.
    offset_spin: float
        Absolute correction (+/-) to (increase/decrease) calculated Breakup period [s].
    """

    enabled: bool = field(default=False)

    roche_enabled: bool = field(default=True)
    offset_roche: float = field(default=0)

    spin_enabled: bool = field(default=True)
    offset_spin: float = field(default=0)


@define
class StopDisintSat:
    """Parameters for satellite disintegration stopping criteria.

    Attributes
    ----------
    enabled: bool
        Use the satellite disintegration criteria that ``roche_enabled`` and
        ``spin_enabled`` select, if True.
    roche_enabled: bool
        Check the Roche limit, if ``enabled`` is True.
    offset_roche: float
        Absolute correction (+/-) to (increase/decrease) calculated Roche limit [m].
    spin_enabled: bool
        Check the breakup period, if ``enabled`` is True.
    offset_spin: float
        Absolute correction (+/-) to (increase/decrease) calculated Breakup period [s].
    """

    enabled: bool = field(default=False)

    roche_enabled: bool = field(default=True)
    offset_roche: float = field(default=0)

    spin_enabled: bool = field(default=True)
    offset_spin: float = field(default=0)


@define
class StopSatellite:
    """Parameters for satellite escape stopping criteria.

    Attributes
    ----------
    enabled: bool
        Enable criteria if True
    sma_max: float
        Maximum semi-major axis for the satellite [R_Earth].
    """

    enabled: bool = field(default=False)
    sma_max: float = field(default=60)


@define
class StopClock:
    """Parameters for maximum clock runtime stopping criteria.

    Attributes
    ----------
    enabled: bool
        Enable criteria if True
    maximum: float
        The criterion is met when the runtime reaches this value [s]. The ``minimum``
        of ``stop.time`` and of ``stop.iters`` still applies while they are enabled.
    """

    enabled: bool = field(default=True)
    maximum: float = field(default=60 * 60 * 24 * 7, validator=gt(0))


@define
class StopStall:
    """Parameters for the unconverged-atmosphere stopping criteria.

    Attributes
    ----------
    enabled: bool
        Enable criteria if True
    maximum: int
        Model will terminate after this many consecutive iterations without a
        converged atmosphere solve, whatever the interior is doing. Sized on 27
        stalled GJ 9827 d cases as they stood on 2026-08-08: the deepest streak
        a run recovered from is 126 and the deepest open one, which never
        converged, is 233. Raising it past the open streak defeats the
        criterion; lowering it below the recovered one ends runs that come back.
    """

    enabled: bool = field(default=True)
    maximum: int = field(default=150, validator=gt(0))


@define
class StopParams:
    """Parameters for termination criteria.

    Attributes
    ----------
    strict: bool
        Require termination criteria to be satisfied twice before the model exits.
    iters: StopIters
        Parameters for iteration number criteria.
    time: StopTime
        Parameters for maximum time criteria.
    solid: StopSolid
        Parameters for solidification criteria.
    radeqm: StopRadeqm
        Parameters for radiative equilibrium criteria.
    escape: StopEscape
        Parameters for escape criteria.
    disint: StopDisint
        Parameters for planet disintegration criteria.
    disint_sat: StopDisintSat
        Parameters for satellite disintegration criteria.
    clock: StopClock
        Parameters for maximum clock runtime criteria.
    stall: StopStall
        Parameters for the unconverged-atmosphere criteria.
    """

    iters: StopIters = field(factory=StopIters)
    time: StopTime = field(factory=StopTime)
    solid: StopSolid = field(factory=StopSolid)
    radeqm: StopRadeqm = field(factory=StopRadeqm)
    escape: StopEscape = field(factory=StopEscape)
    disint: StopDisint = field(factory=StopDisint)
    disint_sat: StopDisintSat = field(factory=StopDisintSat)
    satellite: StopSatellite = field(factory=StopSatellite)
    clock: StopClock = field(factory=StopClock)
    stall: StopStall = field(factory=StopStall)

    strict: bool = field(default=False)


@define
class Params:
    """Parameters for code execution, output files, time-stepping, convergence.

    Attributes
    ----------
    out: OutputParams
        Parameters for data / logging output.
    dt: TimeStepParams
        Parameters for time-stepping.
    stop: StopParams
        Parameters for stopping criteria.
    resume: bool
        Resume the simulation from the last archived state in the output
        folder, instead of starting from scratch. `proteus start` ignores the value in
        the file: it sets true with `--resume` and false without.
    offline: bool
        Skip the reference data download for this configuration. `proteus start`
        takes this setting from `--offline` alone. Without the flag it
        ignores a true value in the file. `proteus install-all` and
        `proteus update-all` read the setting from `--config-path` for
        this download only. They can still use the network for other tasks,
        including module installation.
    """

    out: OutputParams = field(factory=OutputParams)
    dt: TimeStepParams = field(factory=TimeStepParams)
    stop: StopParams = field(factory=StopParams)

    resume: bool = field(default=False)
    offline: bool = field(default=False)
