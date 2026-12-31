from __future__ import annotations

import math
import numbers

from attr.validators import ge, gt, in_, le, lt
from attrs import define, field

from proteus.utils.constants import AU

from ._converters import none_if_none

SELECTORS = ('match_config', 'mass', 'semimajoraxis', 'id')


def _convert_selector_value(val: object) -> float | int | str | None:
    """Map the TOML sentinel 'none' to None and numeric input to a number.

    Integers keep their exact value, other reals become float, and numeric
    strings are parsed the same way. Any other string is returned unchanged
    so that the validator refuses it by name when the selector needs a target.
    """
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, numbers.Integral):
        return int(val)
    if isinstance(val, numbers.Real):
        return float(val)
    if isinstance(val, str):
        text = val.strip()
        if text.lower() == 'none':
            return None
        try:
            return int(text)
        except ValueError:
            pass
        try:
            num = float(text)
        except (ValueError, OverflowError):
            return val
        return num if math.isfinite(num) else val
    return val


def _as_finite_float(val: object) -> float | None:
    """Return a converted selector value as a finite float, else None."""
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        return None
    try:
        num = float(val)
    except OverflowError:
        return None
    return num if math.isfinite(num) else None


def valid_morrigan(instance, attribute, value):
    """For Morrigan, supply one mass per embryo in `masses` or leave the list empty to use `mass_equal` for all embryos. The loader rejects zero and negative entries. A selector by semi-major axis or planet id also needs a valid selector value.

    Validate Morrigan configuration and check selector constraints.
    """
    if instance.module != 'morrigan':
        return

    mor = value

    if mor.masses and len(mor.masses) != mor.num_planets:
        raise ValueError(
            f'`accretion.morrigan.masses` has {len(mor.masses)} entries but '
            f'num_planets = {mor.num_planets}; they must match'
        )

    if any(m <= 0 for m in mor.masses):
        raise ValueError('All `accretion.morrigan.masses` entries must be > 0')

    if mor.selector == 'semimajoraxis':
        if mor.selector_value is None:
            raise ValueError(
                '`accretion.morrigan.selector_value` must be set (target orbit in AU) '
                "when selector = 'semimajoraxis'"
            )
        val = _as_finite_float(mor.selector_value)
        if val is None or val <= 0 or not math.isfinite(val * AU):
            raise ValueError(
                '`accretion.morrigan.selector_value` must be a finite positive number '
                "when selector = 'semimajoraxis'"
            )

    if mor.selector == 'id':
        if mor.selector_value is None:
            raise ValueError(
                "`accretion.morrigan.selector_value` must be set (planet id) when selector = 'id'"
            )
        val = _as_finite_float(mor.selector_value)
        if val is None or val < 0 or not val.is_integer():
            raise ValueError(
                '`accretion.morrigan.selector_value` must be a finite non-negative integer '
                "when selector = 'id'"
            )


@define
class Morrigan:
    """Parameters for the Morrigan giant-impact module.

    Morrigan evolves a system of embryos after disk dispersal, following
    Kimura et al. (2025), and reports the impacts experienced by one
    selected survivor. The stellar mass is taken from ``star.mass`` rather
    than repeated here, so the dynamical model and the rest of PROTEUS
    cannot disagree about the host star.

    Attributes
    ----------
    seed: int
        Random seed for the Monte Carlo. Fixing it makes an impact
        history reproducible; sweeping it samples the outcome distribution.
    num_planets: int
        Number of embryos the system starts with.
    masses: list of float
        Initial embryo masses [M_earth], one per embryo. An empty list
        starts every embryo at ``mass_equal``.
    mass_equal: float
        Initial mass of every embryo [M_earth], used when ``masses`` is empty.
    eccentricity_init: float
        Initial eccentricity shared by all embryos.
    inner_edge: float
        Semi-major axis of the innermost embryo [AU].
    spacing: float
        Initial separation between adjacent embryos, in mutual Hill radii.
        Typical values are 5 to 15; beyond roughly 30 the system does not
        go unstable within any useful evolution time, so the run finishes
        with no impacts. Capped at 50 purely to catch an
        order-of-magnitude mistake at configuration load.

        The cap is not the physical limit and does not track it. The
        layout condition has a pole where the requested gap approaches
        the span it is measured across, and its position scales with the
        embryo masses and with the cube root of the stellar mass: near 74
        mutual Hill radii for a pair of ten-Earth-mass embryos around a
        solar-mass star, but near 34 for the same pair around a
        0.1-solar-mass host. A spacing this validator accepts can
        therefore still be too wide for a compact, low-mass-host system.
        The dynamical model applies the exact condition and refuses such
        a layout by name, so that check, not this cap, is what guarantees
        a valid layout.
    density: float
        Uniform bulk density used to convert embryo mass to radius [kg m-3].
    impact_angle: float
        Impact angle [deg]. The impact parameter is its sine.
    evolution_time: float
        Duration of the dynamical evolution [Gyr].
    inner_cutoff: float
        Perihelion inside which an embryo counts as lost to the star [AU].
    selector: str
        Which survivor's impact history PROTEUS follows. 'match_config'
        picks the survivor whose initial mass and orbit are closest to the
        PROTEUS configuration, 'mass' the most massive survivor,
        'semimajoraxis' the survivor whose final orbit is nearest
        ``selector_value`` [AU], and 'id' the embryo with index
        ``selector_value``.
    selector_value: float or int or str or None
        Target value for the 'semimajoraxis' and 'id' selectors. Ignored
        otherwise. The field converter parses numeric strings to numbers.
    """

    seed: int = field(default=1, validator=ge(0))

    num_planets: int = field(default=10, validator=ge(2))
    masses: list[float] = field(factory=list)
    mass_equal: float = field(default=0.5, validator=gt(0))
    eccentricity_init: float = field(default=0.01, validator=[ge(0), lt(1)])

    inner_edge: float = field(default=0.1, validator=gt(0))
    spacing: float = field(default=10.0, validator=[gt(0), le(50.0)])
    density: float = field(default=5500.0, validator=gt(0))
    impact_angle: float = field(default=45.0, validator=[ge(0), le(90)])

    evolution_time: float = field(default=1.0, validator=gt(0))

    inner_cutoff: float = field(default=0.005, validator=gt(0))

    selector: str = field(default='match_config', validator=in_(SELECTORS))
    selector_value: float | int | str | None = field(
        default=None, converter=_convert_selector_value
    )


def valid_accretiondummy(instance, attribute, value):
    """Refuse a timeline path aimed at the module that generates its own."""
    if instance.dummy.timeline_path is None:
        return

    raise ValueError(
        '`accretion.dummy.timeline_path` is not a parameter of the analytical '
        'accretion module, which derives its own impact history. To replay a '
        "timeline from a file, set `accretion.module = 'timeline'` and move the "
        'path to `accretion.timeline.timeline_path`.'
    )


def valid_accretiontimeline(instance, attribute, value):
    """The timeline accretion module requires a path to an impact timeline file."""
    if instance.module != 'timeline':
        return

    if instance.timeline.timeline_path is None:
        raise ValueError(
            '`accretion.timeline.timeline_path` must point at an impact timeline file '
            "when accretion.module = 'timeline'"
        )


@define
class AccretionTimeline:
    """Impact timeline replayed from a file.

    Applies a pre-written sequence of impacts instead of deriving one from a
    dynamical model. Every impact consequence is computed exactly as it is for
    a model-derived timeline, so this reproduces a published impact history,
    drives PROTEUS from a history computed elsewhere, or applies a hand-written
    sequence for a controlled experiment.

    Attributes
    ----------
    timeline_path: str or None
        Path to the impact timeline file. Environment variables and ``~``
        are expanded. An optional ``f_melt`` column gives the melted mass
        fraction of the mantle of each impact [1], in [0, 1]; when present, every
        impact needs a value, and a blank cell is refused under every
        ``accretion.remelt`` setting, ``'full'`` included.
    """

    timeline_path: str | None = field(default=None, converter=none_if_none)


@define
class AccretionDummy:
    """Analytical stand-in for a dynamical giant-impact model.

    Builds a self-consistent accretion history from scaling laws rather than
    integrating a system of embryos, in the same spirit as the other dummy
    modules in PROTEUS: fast, deterministic, and dependency-free, at the cost
    of the dynamics.

    The planet approaches an asymptotic mass exponentially, the standard
    picture of an accretion rate that decays as the feeding zone empties.
    Impacts are placed at evenly spaced times and each one delivers the mass
    the law accretes over its interval, so the increments decay with time and
    the largest impact is the first. Radii follow the Noack & Lasbleis (2020)
    mass-radius scaling, collision velocities combine the pair's mutual escape
    velocity with an encounter velocity set by ``eccentricity``, and each
    merged orbit follows from conserving linear momentum through the collision.

    Attributes
    ----------
    mass_accreted: float
        Total mass delivered over the whole timeline [M_earth]. The growth law
        sets how this is distributed in time and between impacts; the
        increments are scaled so they sum to exactly this value.
    num_impacts: int
        Number of impacts in the timeline.
    timescale: float
        E-folding time of the accretion law [yr]. Short compared with
        ``time_last`` concentrates the mass in the first impacts; long
        compared with it spreads the mass evenly.
    time_last: float
        Time of the final impact [yr]. Impacts are spaced evenly from
        ``time_last / num_impacts`` up to this time.
    eccentricity: float
        Eccentricity of the orbit of every impactor [1]. With the eccentricity of the
        target it sets the encounter velocity, which adds in quadrature to the mutual
        escape velocity.
    impact_parameter: float
        Impact parameter of every collision [1], the sine of the impact angle.
        Zero is head-on, one is grazing.
    timeline_path: str or None
        Not a parameter of this module. Present only to reject a configuration
        that sets it here, which asks to replay a file and would otherwise be
        served a generated timeline at default settings. Use
        ``accretion.module = "timeline"`` and ``accretion.timeline.timeline_path``.
    """

    timeline_path: str | None = field(default=None, converter=none_if_none)
    mass_accreted: float = field(default=0.1, validator=gt(0))
    num_impacts: int = field(default=3, validator=ge(1))
    timescale: float = field(default=1.0e6, validator=gt(0))
    time_last: float = field(default=5.0e6, validator=gt(0))
    eccentricity: float = field(default=0.05, validator=[ge(0), lt(1)])
    impact_parameter: float = field(default=0.5, validator=[ge(0), le(1)])


def valid_impactor_volatiles(instance, attribute, value):
    """Refuse ppmw budgets that the selected content mode would ignore."""
    if instance.impactor_volatiles == 'ppmw':
        return
    set_fields = [
        f'impactor_{e}_ppmw'
        for e in ('H', 'C', 'N', 'S', 'O')
        if getattr(instance, f'impactor_{e}_ppmw') > 0.0
    ]
    if set_fields:
        raise ValueError(
            f'`accretion.{"`, `accretion.".join(set_fields)}` set, but the ppmw '
            f"budgets are read only when accretion.impactor_volatiles = 'ppmw' "
            f"(currently '{instance.impactor_volatiles}'). Select the ppmw mode "
            'or remove the budgets.'
        )


def valid_impactor_budget_total(instance, attribute, value):
    """Refuse a volatile budget that exceeds the impactor's own mass.

    The budgets are fractions of the impactor mass, and the rock the impact
    adds to the interior anchor is what is left once they are taken out. A
    total at or above 1e6 ppmw leaves nothing or less than nothing, so the
    impact would shrink the anchor while still crediting the full volatile
    mass to the planet. Whole-planet mass stays self-consistent through that,
    so nothing downstream can detect it.

    Cross-field checks only see a complete object, so this rides on the last
    ppmw field and covers construction, which is where every entry point
    arrives: a config read from TOML, and a grid case, which is written out
    and read back before it runs. Assigning to one of the earlier budgets on
    a live object does not re-run it, so ``apply_impact`` refuses a negative
    rock remainder as well rather than relying on this alone.
    """
    if instance.impactor_volatiles != 'ppmw':
        return
    budgets = {e: getattr(instance, f'impactor_{e}_ppmw') for e in ('H', 'C', 'N', 'S', 'O')}
    total = sum(budgets.values())
    if total >= 1.0e6:
        named = ', '.join(f'{e}={v:g}' for e, v in budgets.items() if v > 0.0)
        raise ValueError(
            f'The impactor volatile budgets sum to {total:g} ppmw ({total / 1.0e4:.3g}% '
            f'of the impactor mass), which leaves no rock to accrete ({named}). '
            'Each budget is a fraction of the impactor mass, so they must total '
            'below 1e6 ppmw.'
        )


@define
class Accretion:
    """Giant-impact accretion, delivery, and module selection.

    An impact grows the planet, delivers volatiles, re-melts the mantle,
    strips part of the atmosphere, and moves the orbit. The impactor
    volatile content is set by ``impactor_volatiles``: "dry" impactors
    (the default) add silicate and iron mass only, "match_planet"
    impactors carry the planet's own formation composition, and "ppmw"
    impactors carry the per-element budgets configured below.

    The mantle re-melt is a thermodynamic reset, not an energy deposition.
    It raises the melted share of the mantle (all of it under ``remelt = 'full'``)
    to the run's ``planet.temperature_mode`` initial condition, and hotter parts
    keep their state, so the heat it injects is set by the mantle's own state
    and mass rather than by the energy the collision carried. The two agree in
    order of magnitude for a large impact onto a mantle that has cooled
    appreciably, which is the regime this coupling targets, and diverge outside
    it: a mantle already near the initial condition absorbs almost nothing, and
    a cool mantle struck by a small impactor absorbs far more than the impact
    supplied. On the Aragog interior, which resolves an entropy profile and so
    can quantify the injection, the run reports it as a fraction of the impact
    kinetic energy and warns when that fraction leaves the physically expected
    band. That report is the only check available, because the conservation
    residual adds the injection to both of its sides and so stays closed for
    any value. The scalar interiors reset a temperature rather than a profile
    and book no injection, so neither the report nor the warning applies there.
    Interpret the thermal response to an impact as a property of the chosen
    initial condition rather than of the collision.

    Attributes
    ----------
    module: str or None
        Accretion module to use. A "timeline" or "morrigan" history is borrowed
        from its dynamical bodies: impactor masses, collision loss fractions and
        impact energies are theirs, not rescaled to this planet. A warning is
        logged when the timeline's target mass differs from the planet mass by
        more than 10 %, a round threshold (about 3.5 % in escape speed, which
        scales as M^0.36), at load and per impact. Choices: None, "dummy",
        "timeline", "morrigan".
    morrigan: Morrigan
        Parameters for the Morrigan giant-impact module.
    dummy: AccretionDummy
        Parameters for the analytical dummy module.
    timeline: AccretionTimeline
        Parameters for replaying an impact timeline from file.
    time_offset: float
        Offset applied to every impact time when mapping the timeline onto
        the PROTEUS time axis [yr]. A dynamical model measures time from
        disk dispersal, while PROTEUS measures it from the start of its
        own evolution. Impacts that still land at or before the start of
        the run are discarded with a warning, and their mass is not
        applied anywhere: the configured planet mass and orbit define the
        initial state on their own.
    impactor_volatiles: str
        Where each impactor's volatile content comes from. Choices:
        "dry" (impactors carry rock and iron only), "match_planet" (every
        impactor carries the planet's own initial fractional volatile
        abundances, scaled to the impactor mass, on the assumption that
        all embryos co-formed from the same disk material), "ppmw" (the
        per-element ``impactor_<e>_ppmw`` budgets below). The content is
        split into an atmospheric and a dissolved part by mirroring the
        planet's own partitioning at impact time; the atmospheric part
        loses the same collision fraction that strips the target's
        atmosphere and the remainder of the content is delivered.
    impactor_H_ppmw: float
        Hydrogen carried by each impactor [ppmw of impactor mass].
    impactor_C_ppmw: float
        Carbon carried by each impactor [ppmw of impactor mass].
    impactor_N_ppmw: float
        Nitrogen carried by each impactor [ppmw of impactor mass].
    impactor_S_ppmw: float
        Sulfur carried by each impactor [ppmw of impactor mass].
    impactor_O_ppmw: float
        Oxygen carried by each impactor [ppmw of impactor mass]. With CALLIOPE
        or atmodeller the outgassing can hold the fO2 at an offset from the IW
        buffer: ``outgas.fO2_shift_IW`` under ``planet.fO2_source = 'user_constant'``,
        or ``fO2_shift_IW_mantle`` of the melt redox state under
        ``'from_mantle_redox'``. It then derives the O budget, so the delivered part
        counts as rock. Otherwise the delivered part joins the O budget.
    atmloss_module: str or None
        How impact atmosphere loss is computed. Choices: None (no impact
        atmosphere loss at all: the target keeps its atmosphere and a
        volatile-bearing impactor delivers its whole content), "constant"
        (the fixed fraction below), "zephyrus" (the giant-impact erosion
        scaling laws evaluated by ``zephyrus.collision.impact_loss`` from each
        impact's collision parameters). One fraction governs both bodies at
        each impact: the target loses that fraction of its atmosphere, and a
        volatile-bearing impactor loses the same fraction of its
        atmospheric part and delivers the remainder. PROTEUS itself ships
        no impact loss physics.
    atmloss_law: str
        Which erosion scaling law to evaluate when ``atmloss_module = 'zephyrus'``.
        Choices: "roche2026" (Roche et al. (2026)[^cite-roche2026],
        parameterized by impact angle, mass ratio, contact velocity, target
        mass, radius ratio, and target atmospheric fraction), "kegerreis2020"
        (Kegerreis et al. (2020)[^cite-kegerreis2020], parameterized by
        impact angle, contact velocity, mass ratio, radii, and bulk densities).
        The default is "roche2026". Both laws are calibrated on H2-He
        atmospheres: Kegerreis et al. (2020) used the HM80 equation of state,
        and Roche et al. (2026) Sect. 2.1 fitted H2-He envelopes. For atmospheres of higher mean
        molecular weight (H2O, CO2, O2), the shock-driven loss is an upper
        limit for a given envelope mass, as Roche et al. (2026) Sect. 4.3 state.
        The law covers the immediate shock- and vapour-plume-driven loss
        only; it neglects later thermally driven loss, an outflow driven by
        heat from the post-impact interior that Biersteker & Schlichting
        (2021)[^cite-biersteker2021] describe,
        so for primordial H2-He envelopes the total loss can be higher
        (Roche et al. (2026) Sect. 4.1); that later loss becomes negligible
        for envelopes of higher mean molecular weight. Conversely, envelope
        miscibility may lead to overestimating loss from massive young
        envelopes (Roche et al. (2026) Sect. 4.1). The atmospheric mass
        fraction f_atm is computed from the running planet state as the sum
        of ``<e>_kg_atm`` over ``M_planet`` across all elements including
        rock vapour. Rock vapour adds to the
        envelope mass the scaling law sees, but PROTEUS does not debit stripped
        rock vapour because its inventory re-equilibrates with the magma ocean
        at each step. With ``roche2026``, an airless target (m_atm = 0) returns
        f_loss = 0 so an impactor delivers its full volatile content. An
        atmosphere with f_atm between 1e-6 and below 0.0099 (1 % tolerance)
        is flagged and extrapolated without a clamp; f_atm below the 1e-6
        stability bound is evaluated at 1e-6, and the resulting fraction depends
        on the collision parameters. When parameters are clamped, only the fit
        terms use the clamped value while v_esc, Q'_R, and the mass ratio use
        the raw collision state. When the far-field term predicts loss without
        impact energy, the 'X_FF_zero_energy' flag is set; this flag can fire
        inside the fitted range (for high gamma at f_atm 0.01 to 0.1) and is
        common below f_atm 0.01.
    atmloss_frac: float
        Fraction of the atmosphere removed by each impact when
        ``atmloss_module = "constant"`` [0-1]. Applies to the target's
        atmosphere and to the impactor's atmospheric part alike.
    remelt: str or None
        How much of the mantle an impact re-melts. Choices: None (the default:
        "computed" with the "morrigan" module, "full" otherwise), "full" (every
        impact raises the whole mantle to the initial condition, hotter parts
        keeping their state), "computed" (each impact re-melts its own melt mass
        fraction f_melt: Morrigan reports it per merger, a "timeline" file
        carries it as an f_melt column). A partial re-melt raises the outermost
        shells that hold f_melt of the mantle mass to the initial condition and
        keeps the deeper mantle at its end-of-step state; f_melt = 1 is the full
        re-melt. Each impact fills its share from the surface down, also where the
        shells already hold the initial condition (the scalar interiors compound
        repeated impacts instead). "computed" needs the
        "morrigan" or "timeline" module.
    """

    module: str | None = field(
        default='none',
        validator=in_((None, 'dummy', 'timeline', 'morrigan')),
        converter=none_if_none,
    )

    morrigan: Morrigan = field(factory=Morrigan, validator=valid_morrigan)
    dummy: AccretionDummy = field(factory=AccretionDummy, validator=valid_accretiondummy)
    timeline: AccretionTimeline = field(
        factory=AccretionTimeline, validator=valid_accretiontimeline
    )

    time_offset: float = field(default=0.0)

    # Impactor volatile source: 'dry' delivers silicates and iron only;
    # 'match_planet' scales target formation composition to impactor mass;
    # 'ppmw' reads per-element budgets directly.
    impactor_volatiles: str = field(
        default='dry',
        validator=in_(('dry', 'match_planet', 'ppmw')),
    )

    # Per-element impactor content, read when impactor_volatiles = 'ppmw'.
    impactor_H_ppmw: float = field(default=0.0, validator=ge(0))
    impactor_C_ppmw: float = field(default=0.0, validator=ge(0))
    impactor_N_ppmw: float = field(default=0.0, validator=ge(0))
    impactor_S_ppmw: float = field(default=0.0, validator=ge(0))
    # The cross-field check rides on the LAST ppmw field: attrs runs field
    # validators in definition order, so only here are the mode selector and
    # every budget it guards populated.
    impactor_O_ppmw: float = field(
        default=0.0,
        validator=[ge(0), valid_impactor_volatiles, valid_impactor_budget_total],
    )

    # Impact atmosphere loss. Disabled by default; the constant module
    # applies a fixed fraction, the zephyrus module evaluates scaling laws
    # from each impact's collision parameters.
    atmloss_module: str | None = field(
        default='none',
        validator=in_((None, 'constant', 'zephyrus')),
        converter=none_if_none,
    )
    atmloss_law: str = field(
        default='roche2026',
        validator=in_(('kegerreis2020', 'roche2026')),
    )
    atmloss_frac: float = field(default=0.0, validator=[ge(0), le(1)])

    remelt: str | None = field(
        default='none',
        validator=in_((None, 'full', 'computed')),
        converter=none_if_none,
    )

    @property
    def remelt_mode(self) -> str:
        """The re-melt mode in force: ``remelt``, or its default for the selected module."""
        if self.remelt is not None:
            return self.remelt
        return 'computed' if self.module == 'morrigan' else 'full'

    @property
    def delivers_volatiles(self) -> bool:
        """Can an impactor carry any volatile mass under the selected mode?"""
        if self.impactor_volatiles == 'dry':
            return False
        if self.impactor_volatiles == 'match_planet':
            return True
        return any(getattr(self, f'impactor_{e}_ppmw') > 0.0 for e in ('H', 'C', 'N', 'S', 'O'))
