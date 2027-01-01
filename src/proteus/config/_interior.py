from __future__ import annotations

import math
import numbers
import warnings

from attrs import asdict, define, field, fields
from attrs.converters import pipe
from attrs.validators import ge, gt, in_, le, lt, optional

from ._converters import none_if_none

_TOL_UNSET = -1.0
PHASE_BOUNDARY_MAX_STEP_YR = 100.0


def default_rtol(module: str) -> float:
    """Interior rtol when unset: 1e-8 for Aragog (the tolerance at which its rate
    phase-boundary cap is verified), 1e-10 otherwise."""
    return 1e-8 if module == 'aragog' else 1e-10


def rtol_is_set(ie: dict) -> bool:
    """Whether a raw ``[interior_energetics]`` table sets rtol or one of its aliases."""
    return (
        ie.get('rtol', _TOL_UNSET) != _TOL_UNSET
        or ie.get('num_tolerance', _TOL_UNSET) != _TOL_UNSET
        or ie.get('spider', {}).get('tolerance_rel', _TOL_UNSET) > 0
    )


# Single canonical "disabled" value for the three per-call Aragog step caps.
# The schema default 0.0 resolves to off (no cap), a positive value is used
# verbatim, and this sentinel is the explicit off spelling written back into a
# config snapshot. Any other negative, NaN, or infinity is a malformed cap.
_STEP_CAP_OFF = -1.0

# The three per-call Aragog step-cap field names, named once here so the
# config-load validator and the config writer stay in step with each other
# and with the fields defined below.
_STEP_CAP_FIELDS = ('phi_step_cap', 'temperature_step_cap', 'entropy_step_cap')


def _finite_number(instance, attribute, value):
    """Require a finite real number; refuse a bool, a string, NaN and inf."""
    try:
        valid = isinstance(value, numbers.Real) and not isinstance(value, bool)
        valid = valid and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f'`{attribute.name}` must be a finite number, got {value!r}')


def _number_as_float(value):
    """Store a real number, NumPy included, as a Python float; leave the rest to the validator."""
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        try:
            return float(value)
        except OverflowError:
            return value
    return value


def _finite_or_inf(instance, attribute, value):
    """Allow finite numbers and the constant-volume limit at positive infinity."""
    if isinstance(value, float) and (math.isfinite(value) or value == math.inf):
        return
    raise ValueError(
        f'`{attribute.name}` must be a positive pressure in Pa or unquoted inf, got {value!r}'
    )


def _gt0_or_unset(instance, attribute, value):
    """Allow the unset sentinel; otherwise require a finite number above 0."""
    _finite_number(instance, attribute, value)
    if value != _TOL_UNSET and value <= 0:
        raise ValueError(f'`{attribute.name}` must be greater than 0, got {value}')


def _step_cap_valid(instance, attribute, value):
    """Accept the -1.0 off sentinel or any finite value >= 0; reject the rest.

    The three per-call step caps use -1.0 as the canonical explicit "disabled"
    value. The schema default 0.0 also resolves to off (no cap) and a positive
    value is a real cap. Any other negative, along with NaN and the infinities,
    is a malformed value and raises rather than silently disabling a cap the
    user asked for.
    """
    if value == _STEP_CAP_OFF:
        return
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            f'`{attribute.name}` must be -1.0 (disabled) or a finite value >= 0, got {value}'
        )


def _valid_bool(instance, attribute, value):
    """Require a boolean value."""
    if not isinstance(value, bool):
        raise TypeError(f'`{attribute.name}` must be a bool, got {value!r}')


def _valid_number(instance, attribute, value):
    """Require an int or a float; refuse a bool, which a TOML true would give."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f'`{attribute.name}` must be a number, got {value!r}')


def _melt_viscosity_law_is_read(instance, attribute, value):
    """Refuse melt_viscosity = 'mgsio3' with SPIDER, the boundary interior, and Aragog with const_properties."""
    if value == 'constant':
        return
    if instance.module == 'spider':
        why = 'SPIDER takes the constant melt_log10visc'
    elif instance.module == 'boundary':
        why = 'the boundary interior has viscosity models of its own (boundary.viscosity_model)'
    elif instance.module == 'aragog' and instance.const_properties:
        why = 'const_properties = true takes the viscosity from const_log10visc'
    else:
        return
    raise ValueError(f'interior_energetics.{attribute.name} = {value!r} has no effect: {why}')


CMB_TRANSITION_LEVELS_MAX = 200


def _valid_melt_levels(instance, attribute, value):
    """Require 0 (off) or a whole number from 2 to 200; refuse a bool, a float and a string."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f'`{attribute.name}` must be a whole number, got {value!r}')
    if value != 0 and not 2 <= value <= CMB_TRANSITION_LEVELS_MAX:
        raise ValueError(
            f'`{attribute.name}` must be 0 or 2 to {CMB_TRANSITION_LEVELS_MAX}, got {value}'
        )


def _in_aragog_rheology_limits(instance, attribute, value):
    """Check a value with aragog's own limits; the default passes without the import of aragog."""
    if value != attribute.default:
        from aragog.rheology import SolidRheologyParams

        SolidRheologyParams(**{attribute.name: value})


RA_CRIT_EQ16 = 'eq16'
RA_CRIT_PHASE = 'phase'
SOLID_CREEP_LAWS = ('none', 'nishihara2023', 'constant')


def _ra_crit_cmb_number(value):
    """Store a number of ``ra_crit_cmb`` as a float; leave a string or a bool for the check."""
    if isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def _valid_ra_crit_cmb(instance, attribute, value):
    """``ra_crit_cmb`` is 'phase', 'eq16' or a positive, finite number."""
    if isinstance(value, str) and value in (RA_CRIT_PHASE, RA_CRIT_EQ16):
        return
    if not (isinstance(value, float) and 0.0 < value < math.inf):
        raise ValueError(
            f"`{attribute.name}` must be '{RA_CRIT_PHASE}', '{RA_CRIT_EQ16}' or a positive, "
            f'finite number, got {value!r}'
        )


def _valid_cell_thickness(instance, attribute, value):
    """Accept 0 or a finite number of at least 2 m, and "uniform" for the surface cell."""
    surface = attribute.name == 'surface_cell_thickness'
    if surface and value == 'uniform':
        return
    rule = ('"uniform", 0, or ' if surface else '0 or ') + 'finite and at least 2 m'
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f'`{attribute.name}` must be {rule}, got {value!r}')
    try:
        ok = value == 0 or (math.isfinite(value) and value >= 2.0)
    except OverflowError:  # an int that no float holds
        ok = False
    if not ok:
        raise ValueError(f'`{attribute.name}` must be {rule}, got {value}')


def _valid_lid_delta_on(instance, attribute, value):
    """Accept None or a finite number above 0; reject a bool, a string, NaN and the rest."""
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f'`{attribute.name}` must be None or a number, got {value!r}')
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f'`{attribute.name}` must be finite and above 0, got {value}')


def _check_top_cell_dt_rel_dT_pair(aragog) -> None:
    """Require top_cell_dt_rel_dT_solid <= top_cell_dt_rel_dT."""
    if aragog.top_cell_dt_rel_dT_solid > aragog.top_cell_dt_rel_dT:
        raise ValueError(
            f'`top_cell_dt_rel_dT_solid` ({aragog.top_cell_dt_rel_dT_solid}) must be <= '
            f'top_cell_dt_rel_dT ({aragog.top_cell_dt_rel_dT})'
        )


def valid_uranium_abund(instance, attribute, value):
    """Reject 235U/U + 238U/U above 1 (both mass ratios, kg/kg)."""
    total = instance.radio_U235_abund + value
    if total > 1.0 + 1e-9:
        raise ValueError(
            'interior_energetics.radio_U235_abund + radio_U238_abund must not '
            f'exceed 1, got {instance.radio_U235_abund} + {value} = {total}'
        )


def valid_spider(instance, attribute, value):
    """SPIDER requires at least one energy transport term to be enabled."""
    if instance.module != 'spider':
        return

    # at least one energy term enabled
    if not (
        instance.trans_conduction
        or instance.trans_convection
        or instance.trans_mixing
        or instance.trans_grav_sep
    ):
        raise ValueError('Must enable at least one energy transport term in SPIDER')


def valid_interiorboundary(instance, attribute, value):
    """Validate Boundary backend's solidus/liquidus ordering.

    Only fires when ``module == 'boundary'``; otherwise the subclass is
    constructed with defaults and never exercised.
    """
    if instance.module != 'boundary':
        return

    tsol = instance.boundary.T_solidus
    tliq = instance.boundary.T_liquidus
    if tliq <= tsol:
        raise ValueError(f'Boundary liquidus ({tliq}K) must be greater than solidus ({tsol}K)')

    if instance.boundary.viscosity_phi == 'top' and instance.boundary.melt_model != 'adiabat':
        raise ValueError(
            'interior_energetics.boundary.viscosity_phi = "top" needs '
            'melt_model = "adiabat" (the linear model has no depth profile)'
        )


@define
class Spider:
    """SPIDER-specific parameters.

    ``solver_type`` is the SUNDIALS integrator choice.
    ``tolerance_rel`` is a deprecated alias for the top-level
    ``[interior_energetics].rtol``; set ``rtol`` instead.
    ``matprop_smooth_width`` sets the smoothing width for
    material-property blending across the solidus/liquidus, read by
    both SPIDER and Aragog.

    Attributes
    ----------
    solver_type: str
        SUNDIALS integrator choice. Choices: 'adams', 'bdf'.
    tolerance_rel: float
        Deprecated alias for ``Interior.rtol``. Set
        ``interior_energetics.rtol`` at the top level instead.
    matprop_smooth_width: float
        Melt-fraction window width for smoothing material properties
        across the solidus/liquidus. Passed to SPIDER as
        ``-matprop_smooth_width`` and to Aragog via
        ``_PhaseMixedParameters``.
    tolerance_struct: float
        Absolute tolerance [m] on the change between successive radius estimates
        in the secant search. The relative tolerance is interior_energetics.rtol.
        Only interior_struct.module = 'spider' uses this search, and a positive
        planet.R_int_override bypasses it.
    log_output: bool
        Write SPIDER solver log output.
    """

    solver_type: str = field(default='bdf', validator=in_(('adams', 'bdf')))

    # Sentinel -1 means "not set". A positive value is copied to the
    # top-level rtol in Interior.__attrs_post_init__ and emits a
    # DeprecationWarning. The validator allows -1 as a pass-through.
    tolerance_rel: float | int = field(
        default=-1.0, converter=_number_as_float, validator=_finite_number
    )

    # Material-property smoothing width for the phase-boundary blend.
    # Passed to SPIDER as ``-matprop_smooth_width`` and to Aragog's
    # ``EntropyPhaseEvaluator`` via ``_PhaseMixedParameters``. Controls
    # the tanh transition between two-phase (Lever Rule) and single-
    # phase material properties near the solidus and liquidus.
    matprop_smooth_width: float = field(default=1.0e-2, validator=(gt(0), lt(1)))

    # Absolute mass tolerance [kg] for the secant solver in
    # determine_interior_radius. Tightens with mass scale; the default
    # 100 kg is below SPIDER's own internal mass-balance error on a 1
    # M_E planet.
    tolerance_struct: float = field(default=1e2, validator=gt(0))

    # When True (default), the SPIDER subprocess writes stdout/stderr
    # to ``<output>/spider_recent.log``. Set False to discard the
    # subprocess output entirely (sp.DEVNULL); useful for batch runs
    # where the log files accumulate disk pressure.
    log_output: bool = field(default=True)


def _check_aragog_rheology_module(interior) -> None:
    """Reject the Aragog solid rheology when another interior module runs."""
    if interior.module != 'aragog' and interior.aragog.rheology.enabled:
        raise ValueError(
            'interior_energetics.aragog.rheology.enabled = true needs interior_energetics.'
            f"module = 'aragog', got {interior.module!r}"
        )


def _check_aragog_mixing_length(interior) -> None:
    """Aragog requires constant mixing length for the energy_balance and gradient core conditions."""
    if (
        interior.module == 'aragog'
        and interior.mixing_length == 'nearest'
        and interior.aragog.core_bc in ('energy_balance', 'gradient')
    ):
        raise ValueError(
            f"interior_energetics.mixing_length = 'nearest' gives zero length at the "
            f'core boundary with aragog.core_bc = {interior.aragog.core_bc!r}. '
            "Set mixing_length = 'constant'."
        )


def _check_aragog_lid(interior) -> None:
    """Reject the Aragog sub-grid lid where Aragog refuses it or where it cannot act.

    ``lid_mush_base`` needs the Aragog module, the solid rheology, the flux surface mode, a
    diffusivity floor ``kappah_floor > 0`` and the EOS tables, and refuses the ``gradient``
    and ``bower2018`` core boundaries and ``param_utbl``. Aragog refuses an onset thickness at
    or above 0.7 of the top-cell width at setup; the atmosphere-side rules are in
    ``lid_requires_the_skin_atmosphere``.
    """
    aragog = interior.aragog
    if not aragog.lid_mush_base:
        return
    key = 'interior_energetics.aragog.lid_mush_base = true'
    if interior.module != 'aragog':
        raise ValueError(
            f"{key} needs interior_energetics.module = 'aragog', got {interior.module!r}"
        )
    if not aragog.rheology.enabled:
        raise ValueError(
            f'{key} needs interior_energetics.aragog.rheology.enabled = true: the lid base of the '
            'mush base needs the solid rheology'
        )
    if interior.surface_bc_mode != 'flux':
        raise ValueError(
            f"{key} needs interior_energetics.surface_bc_mode = 'flux', got "
            f'{interior.surface_bc_mode!r}: the lid takes its surface from the atmosphere'
        )
    if aragog.core_bc in ('gradient', 'bower2018'):
        raise ValueError(
            f'{key} cannot be used with interior_energetics.aragog.core_bc = {aragog.core_bc!r}'
        )
    if interior.param_utbl:
        raise ValueError(
            f'{key} cannot be used with interior_energetics.param_utbl = true: the lid replaces '
            'the surface flux that the ultra-thin boundary layer acts on'
        )
    if not interior.kappah_floor > 0.0:
        raise ValueError(
            f'{key} needs interior_energetics.kappah_floor > 0, got {interior.kappah_floor!r}: '
            'the base flux of the mush base is the floor flux'
        )
    if interior.const_properties:
        raise ValueError(
            f'{key} cannot be used with interior_energetics.const_properties = true: the lid '
            'needs the EOS tables'
        )


def _check_aragog_top_cell_dt_limit_surface_bc(interior) -> None:
    """Reject Aragog top_cell_dt_limit with grey_body surface boundary conditions."""
    if (
        interior.module == 'aragog'
        and interior.aragog.top_cell_dt_limit
        and interior.surface_bc_mode == 'grey_body'
    ):
        raise ValueError(
            'interior_energetics.aragog.top_cell_dt_limit = true cannot be used with '
            "interior_energetics.surface_bc_mode = 'grey_body'"
        )


def valid_aragog(instance, attribute, value):
    """Aragog requires at least one energy transport term to be enabled."""
    if instance.module != 'aragog':
        return

    # at least one energy term enabled (uses top-level interior fields)
    if not (
        instance.trans_conduction
        or instance.trans_convection
        or instance.trans_mixing
        or instance.trans_grav_sep
    ):
        raise ValueError('Must enable at least one energy transport term in Aragog')


@define
class AragogCoreModule:
    """Parameters of the core evolution module (core_bc = 'core_module').

    The core carries its own state: an energy budget with inner-core
    growth and light-element gravitational energy, evolved as an extra
    ODE state inside Aragog. The CMB radius and pressure always come from
    the running mesh, so only material and model choices live here.

    Attributes
    ----------
    alpha: float
        Core thermal expansion coefficient [K-1]. Without a running core module (any other
        core_bc, or SPIDER) also the expansion coefficient of the Gaussian core fitted to the
        Zalmoxis structure, whose adiabat sets the core temperature of the next structure solve.
        It does not change the core temperature with adiabat_mode = 'power_law'.
    c_p: float
        Core specific heat capacity [J kg-1 K-1]. Used for that Gaussian core in the same way.
    adiabat_mode: str
        Law of the core temperature: 'exact' integrates d ln T / dr = -alpha g / c_p with
        constant alpha; 'power_law' sets T = T_cmb ((P + P_h) / (P_cmb + P_h))^n, a fit to
        liquid iron that is also used in a solid inner core. The core temperature table of a
        Zalmoxis structure follows it with every core_bc and interior module, the core energy
        budget only with core_bc = 'core_module'. With the Zalmoxis structure a resume that
        changes the law stops unless allow_resume_law_change is true.
    adiabat_exponent: float
        High-pressure exponent n [dimensionless], finite and positive. The default 0.37 is the
        fit of Aragog over 15 to 2000 GPa to the liquid iron of Li et al. (2022)[^cite-li2022]. Another
        value needs 'power_law'.
    adiabat_pressure_shift: float
        Shift P_h [Pa], finite and nonnegative. The default 2.1e10 Pa is the value of the same
        fit, and 0 gives a constant exponent. Another value than the default needs 'power_law'.
    melting_curve: str
        'iron' (Anzellini et al. (2013)[^cite-anzellini2013] via PALEOS, with light-element
        depression) or 'quadratic' (Nimmo (2015)[^cite-nimmo2015] Eq. 6 parameterisation).
    light_element_fraction: float
        Mole fraction of light elements depressing the iron melting curve.
    depression: float
        Melting-point depression per unit mole fraction, as a fraction of the melting
        temperature [1]; its product with light_element_fraction must stay below 1.
    t_m0: float
        Quadratic-curve prefactor [K] (melting_curve = 'quadratic').
    t_m1: float
        Quadratic-curve linear coefficient [Pa-1].
    t_m2: float
        Quadratic-curve quadratic coefficient [Pa-2].
    ds_fusion: float
        Entropy of fusion at the inner-core boundary [J kg-1 K-1].
    alpha_c: float
        Compositional expansivity of the outer-core alloy.
    c_light: float
        Light-element mass fraction of the outer core (complete rejection).
    q_radio: float
        Core radiogenic power [W], constant over a run.
    stratification: bool
        When true, the outer core above layer_base_fraction of the CMB radius is a resolved
        shell whose temperatures are part of the solver state: heat moves
        through it by conduction and, where its gradient is superadiabatic,
        by convective mixing, so a stable layer forms below the CMB when the
        CMB heat flow is subadiabatic and erodes when it is not. The CMB heat
        flow sees the temperature of the top of the shell. Experimental:
        erosion of a layer does not run on CVODE at the default tolerances.
        Not available with accretion.
    k_core: float
        Core thermal conductivity [W m-1 K-1], finite and positive, for conduction in the
        stratified shell and in the solid iron layer of solid_creep, and for the entropy and
        dynamo diagnostics; the default is the Nimmo (2015)[^cite-nimmo2015] Table 2 value.
    solid_creep: str
        Heat law of an iron core that is frozen at the core-mantle boundary (CMB). With 'none'
        (the default) the mantle touches iron at the core temperature also when it is frozen,
        so the solid iron carries every heat flux. The other laws put a convecting boundary
        layer of solid iron with the conductivity k_core between the core and the CMB, which
        limits the CMB heat flux:
        'nishihara2023' takes the dislocation creep of Nishihara et al.
        (2023)[^cite-nishihara2023], 'constant' the viscosity solid_viscosity. The layer
        appears over the 0.01 K above the melting temperature at the CMB; a core that is
        warmer there has no layer. Used with core_bc = 'core_module', without stratification.
    solid_viscosity: float | str | None
        Dynamic viscosity of the solid iron [Pa s], finite and positive. Needed with
        solid_creep = 'constant'; 'none' (the default) with the other laws, where a viscosity
        has no effect and is refused.
    layer_base_fraction: float
        Base of the stratified shell as a fraction of the CMB radius, in (0, 1);
        the inner core must stay below it. Used with the experimental
        stratification.
    layer_k_mix: float
        Eddy diffusivity [m2 s-1] of convective mixing in the stratified shell
        at the reference superadiabatic gradient. Used with the experimental
        stratification.
    layer_g_mix: float
        Reference superadiabatic gradient of the shell mixing, as a fraction of
        the adiabatic gradient at the CMB. Used with the experimental
        stratification.
    f_ohm: float
        Ohmic fraction of the dissipation in the field-strength scaling,
        in (0, 1]; Christensen et al. (2009)[^cite-christensen2009] adopt 1 for planets.
    ra_crit_cmb: float | str
        Critical Rayleigh number of the mantle-side boundary layer at the core-mantle
        boundary (CMB). It sets the thickness of this layer: the layer is as thick as a
        layer whose Rayleigh number equals this value, so the CMB heat flux at a given
        core-mantle temperature contrast scales as Ra_crit^(-1/3). 'phase' (the default)
        takes 450 while the bottom cell is liquid and eq. 16 while it is solid, blended in
        the logarithm with the melt weight of the Aragog viscosity blend of the bottom
        cell. This weight is a tanh centred on rfront_loc (default 0.4, the melt fraction
        of the rheological transition of Miyazaki & Korenaga
        (2019b)[^cite-miyazaki2019b]) with the scale rfront_wid: it is 0.12 at
        rfront_loc - rfront_wid and 0.88 at rfront_loc + rfront_wid when these melt
        fractions lie between the solidus and the liquidus. It goes to 0 below the solidus
        and to 1 above the liquidus over the smoothing width
        ``interior_energetics.spider.matprop_smooth_width``. The law takes every rfront_loc
        and rfront_wid that the viscosity takes. A run resumed with fwl-aragog 26.12.14 or
        later takes this weight from the resume row on. 'eq16' takes the lower-layer law
        of Thiriet et al. (2019)[^cite-thiriet2019], eq. 16, from the internal Rayleigh
        number of the mantle; a positive, finite number fixes it, for example 450, their
        Table 2 value for the upper boundary layer.
    flux_geometry: str
        Which printed Earth-core efficiency factor converts the
        superadiabatic flux into the field-strength scaling's F:
        'const_flux' or 'zero_outer'.
    """

    alpha: float = field(default=1.35e-5, validator=gt(0))
    c_p: float = field(default=840.0, validator=gt(0))
    adiabat_mode: str = field(default='exact', validator=in_(('exact', 'power_law')))
    adiabat_exponent: float = field(
        default=0.37, validator=(_finite_number, gt(0)), converter=_number_as_float
    )
    adiabat_pressure_shift: float = field(
        default=21e9, validator=(_finite_number, ge(0)), converter=_number_as_float
    )
    melting_curve: str = field(default='iron', validator=in_(('iron', 'quadratic')))
    light_element_fraction: float = field(default=0.0, validator=(ge(0), lt(1)))
    depression: float = field(default=0.0, validator=ge(0))
    t_m0: float = field(default=2677.0, validator=gt(0))
    t_m1: float = field(default=2.95e-12)
    t_m2: float = field(default=8.37e-25)
    ds_fusion: float = field(default=172.8, validator=gt(0))
    alpha_c: float = field(default=0.0, validator=ge(0))
    c_light: float = field(default=0.0, validator=(ge(0), lt(1)))
    q_radio: float = field(default=0.0, validator=ge(0))
    stratification: bool = field(default=False)
    k_core: float = field(default=130.0, validator=(_finite_number, gt(0)))
    solid_creep: str = field(default='none', validator=in_(SOLID_CREEP_LAWS))
    solid_viscosity: float | str | None = field(
        default=None,
        converter=pipe(none_if_none, _number_as_float),
        validator=optional((_finite_number, gt(0))),
    )
    layer_base_fraction: float = field(default=0.4, validator=(gt(0), lt(1)))
    layer_k_mix: float = field(default=1.0e7, validator=gt(0))
    layer_g_mix: float = field(default=1.0e-3, validator=gt(0))
    f_ohm: float = field(default=1.0, validator=(gt(0), le(1)))
    ra_crit_cmb: float | str = field(
        default=RA_CRIT_PHASE, converter=_ra_crit_cmb_number, validator=_valid_ra_crit_cmb
    )
    flux_geometry: str = field(
        default='const_flux', validator=in_(('const_flux', 'zero_outer'))
    )

    def __attrs_post_init__(self):
        # The iron melting curve scales with 1 - depression * light_element_fraction.
        product = self.depression * self.light_element_fraction
        if self.melting_curve == 'iron' and not product < 1:
            raise ValueError(
                'interior_energetics.aragog.core_module: depression * light_element_fraction '
                f'= {product:g} must be below 1.'
            )
        # 'exact' reads neither number, so a changed one would be lost without a message.
        own = fields(AragogCoreModule)
        for setting in (own.adiabat_exponent, own.adiabat_pressure_shift):
            value = getattr(self, setting.name)
            if self.adiabat_mode == 'exact' and value != setting.default:
                raise ValueError(
                    f'interior_energetics.aragog.core_module.{setting.name} = {value} needs '
                    "adiabat_mode = 'power_law'."
                )
        if (self.solid_creep == 'constant') != (self.solid_viscosity is not None):
            raise ValueError(
                "interior_energetics.aragog.core_module: solid_creep = 'constant' needs a "
                'solid_viscosity [Pa s], and the other laws take none; got '
                f'{self.solid_creep!r} with {self.solid_viscosity}.'
            )
        if self.solid_creep != 'none' and self.stratification:
            raise ValueError(
                'interior_energetics.aragog.core_module.solid_creep = '
                f'{self.solid_creep!r} needs stratification = false: both options set the '
                'temperature at the top of the core.'
            )


@define
class Rheology:
    """Solid-state mantle rheology of the Aragog solver.

    Attributes
    ----------
    enabled : bool
        Use the temperature- and pressure-dependent solid viscosity and the stagnant-lid
        closure of ``aragog.rheology.SolidRheologyParams``, with its defaults for every
        parameter that is not a field here. False uses the constant ``solid_log10visc``.
    activation_energy : float or none
        Energy barrier E for diffusion creep at zero pressure [J/mol]. A finite positive E
        requires ``enabled = true``. With E set, ``10**solid_log10visc`` Pa s is the reference
        viscosity at zero pressure and the Aragog reference temperature (default 1600 K),
        before the smooth upper limit of 10^40 Pa s. With rheology enabled and E set to
        ``"none"``, viscosity depends on the ratio of the local solidus temperature to the
        rock temperature.
    activation_volume : float
        Finite, non-negative activation volume V0 at zero pressure [m^3/mol]. A positive V0
        requires ``activation_energy``. At V0 = 0 the activation enthalpy is independent of pressure.
    activation_volume_decay_pressure : float
        Positive pressure scale Pd [Pa] for the activation volume V(P) = V0 exp(-P/Pd)
        at pressure P [Pa]. A finite Pd requires ``activation_energy``. The activation enthalpy
        H(P) = E + V0 Pd (1 - exp(-P/Pd)) [J/mol] includes the work over the full pressure
        interval. Refit parameters derived for E + P V(P) before use. With unquoted ``inf``,
        H(P) = E + V0 P. Pd has no effect on viscosity when V0 is zero.
    mlt_bottom_slope : float
        Slope of the viscous-branch mixing length above the CMB, l = slope (r - r_cmb), in
        (0, 1]. ``s_top_inf``, ``c_theta`` and the default 1.0 are model defaults of Aragog.
        Aragog's viscous flux carries a factor 1/18 that the mixing-length flux of
        Tachinami et al. (2011)[^cite-tachinami2011] (Eq. 13 and 14) does not, so a slope of 1
        is a mixing length of 0.49 times the distance in their terms. Read only with ``enabled``.
    g_homologous : float
        Slope g [1] of the solid viscosity eta = 10**solid_log10visc * exp(g (T_sol(P) / T -
        t_sol_0 / arrhenius_t_ref)), with T_sol(P) the local solidus of the EOS tables. Another
        value than the default needs ``enabled``.
    t_sol_0 : float
        Solidus temperature of the reference state of that law [K]. Another value than the
        default needs ``enabled``.
    arrhenius_t_ref : float
        Temperature [K] at which rock with a solidus of ``t_sol_0`` has the viscosity
        10**solid_log10visc. A value equal to ``t_sol_0`` gives that viscosity at the local
        solidus at every pressure. Another value than the default needs ``enabled``.
    s_top_inf : float
        End value [1] of the slope of the viscous-branch mixing length below the surface, l =
        s_top (r_surf - r), in (0, 1], with s_top = s_top_inf + (1 - s_top_inf) exp(-c_theta
        theta). Here theta >= 0 is the temperature drop from the convecting interior to the
        surface over the rheological temperature scale; near conduction, Aragog blends it with
        its value at the lowest interior node. The default is a model default of Aragog, not a
        fit to named data. Another value than the default needs ``enabled``.
    c_theta : float
        Decay [1] of that slope with theta, 0 or more. With 0 the slope is 1 at every theta, not
        ``s_top_inf``; a slope of ``s_top_inf`` at every theta above 0 needs a large value.
        The default is a model default of Aragog, not a fit to named data. Another value
        than the default needs ``enabled``.
    """

    enabled: bool = field(default=False, validator=_valid_bool)
    activation_energy: float | str | None = field(
        default=None,
        converter=pipe(none_if_none, _number_as_float),
        validator=optional((_finite_number, gt(0))),
    )
    activation_volume: float = field(
        default=0.0, converter=_number_as_float, validator=(_finite_number, ge(0))
    )
    activation_volume_decay_pressure: float = field(
        default=math.inf, converter=_number_as_float, validator=(_finite_or_inf, gt(0))
    )
    mlt_bottom_slope: float | int = field(default=1.0, validator=(_valid_number, gt(0), le(1)))
    g_homologous: float = field(
        default=25.0, validator=(_finite_number, gt(0)), converter=_number_as_float
    )
    t_sol_0: float = field(
        default=1400.0, validator=(_finite_number, gt(0)), converter=_number_as_float
    )
    arrhenius_t_ref: float = field(
        default=1600.0, validator=(_finite_number, gt(0)), converter=_number_as_float
    )
    s_top_inf: float = field(
        default=0.22,
        validator=(_finite_number, _in_aragog_rheology_limits),
        converter=_number_as_float,
    )
    c_theta: float = field(
        default=0.15,
        validator=(_finite_number, _in_aragog_rheology_limits),
        converter=_number_as_float,
    )

    def __attrs_post_init__(self):
        if (
            self.activation_energy is not None
            or self.activation_volume != 0
            or self.activation_volume_decay_pressure != math.inf
        ):
            if not self.enabled:
                raise ValueError(
                    'activation_energy and its volume parameters require '
                    'interior_energetics.aragog.rheology.enabled = true'
                )

            from aragog.rheology import SolidRheologyParams

            SolidRheologyParams(**asdict(self))
        if self.enabled:
            return
        own = fields(Rheology)
        for setting in (
            own.g_homologous,
            own.t_sol_0,
            own.arrhenius_t_ref,
            own.s_top_inf,
            own.c_theta,
        ):
            value = getattr(self, setting.name)
            if value != setting.default:
                raise ValueError(
                    f'interior_energetics.aragog.rheology.{setting.name} = {value} needs '
                    'interior_energetics.aragog.rheology.enabled = true; without it the solver '
                    'does not read the setting.'
                )


@define
class Aragog:
    """Aragog-specific parameters.

    Attributes
    ----------
    mass_coordinates: bool
        Whether to use mass coordinates in the model. With True, the mesh starts from
        uniform spacing in mass coordinate. This gives larger cells at the surface, where
        density is lower, like SPIDER's mesh. The thin cells set by `cmb_cell_thickness`
        and `surface_cell_thickness` then change the spacing near the 2 boundaries.
    backend: str
        ODE backend selector. Default 'jax'.
          - 'jax'   : CVODE with JAX-derived RHS and JAX analytic Jacobian
                     (`jax.jacrev`). Recommended for production.
          - 'numpy' : CVODE with numpy RHS and CVODE finite-difference
                     Jacobian. Available for development and SPIDER-parity
                     comparisons; less robust than 'jax' at production
                     resolution because the FD-Jacobian noise can trip
                     Aragog's T_core-jump retry guard at tight tolerances.
        The diffrax direct-JAX integration path is research-only and
        gated on a code-level flag in `proteus.interior_energetics.aragog`.
    atol_temperature_equivalent: float
        Effective temperature-scale absolute tolerance [K] for Aragog's
        CVODE integrator. Aragog's state variable is entropy (J/kg/K),
        but users think in Kelvin, so this is exposed as a temperature
        equivalent that Aragog converts internally via Cp/T. Default is
        1e-8 K; this tight
        tolerance eliminates the CVODE marginal-stability bifurcation
        at the first dt jump after equilibration.
    core_bc: str
        Core-mantle boundary condition mode. Default 'energy_balance'.
        Valid values:
          - 'quasi_steady': alpha-factor heat-flux partition; gives
                            about -19% T_core offset vs SPIDER.
          - 'energy_balance': SPIDER bit-parity BC with dSdr_cmb as a
                              new state variable (mirrors SPIDER
                              bc.c:76-131).
          - 'gradient': gradient-based state with two boundary entropies
                        as state variables.
          - 'bower2018': experimental, do not use for production.
          - 'core_module': full core evolution module with nucleation,
                           crystallisation regimes, and dynamo energetics
                           (aragog.core), coupled through a boundary-layer
                           CMB flux in the core-mantle temperature contrast.
    """

    mass_coordinates: bool = field(default=True)
    cmb_cell_thickness: float | int = field(default=3000.0, validator=_valid_cell_thickness)
    """Radial thickness [m] of the mesh cell at the CMB: 0 (the uniform mesh at that end) or a
    finite value of at least 2 m. The cells grow away from the CMB with a tanh stretching. A
    value at or above the bottom cell of the uniform mesh of the same coordinate mode gives no
    CMB refinement, and aragog logs it: with the 'uniform' or 0 surface cell the mesh keeps that
    uniform bottom cell. A resume keeps the value its run was written with."""
    surface_cell_thickness: float | str = field(
        default='uniform', validator=_valid_cell_thickness
    )
    """Radial thickness [m] of the mesh cell at the surface: 0 (the uniform mesh at that end),
    'uniform' (the top cell of the uniform mesh of the same coordinate mode; with
    mass_coordinates the top cell of the uniform mass-coordinate mesh), or a finite value of at
    least 2 m and below the uniform radial cell (R_int - R_core)/(num_levels - 1). It has no
    fallback: aragog refuses a larger value when it builds the mesh. With cmb_cell_thickness = 0
    and 'uniform' the mesh is the uniform mesh. A resume keeps the value its run was written
    with."""
    backend: str = field(default='jax', validator=in_(('numpy', 'jax')))
    atol_temperature_equivalent: float = field(default=1.0e-8, validator=gt(0))
    """Effective temperature-scale absolute tolerance [K] for Aragog's ODE integrator.
    The tight default avoids a marginal-stability bifurcation at the first dt jump after
    equilibration."""
    core_bc: str = field(
        default='energy_balance',
        validator=in_(
            ('quasi_steady', 'energy_balance', 'gradient', 'bower2018', 'core_module')
        ),
    )
    phase_smoothing: str = field(
        default='tanh',
        validator=in_(('tanh', 'cubic_hermite')),
    )
    """Phase-boundary smoothing for Jgrav and Jmix: 'tanh' (SPIDER parity) or 'cubic_hermite'."""
    separation_viscosity: str = field(
        default='mixture',
        validator=in_(('melt', 'mixture')),
    )
    """Drag viscosity for the gravitational-separation velocity
    v_rel = |dRho| g F(phi) / eta. 'melt' (fixed single-phase liquid
    viscosity, SPIDER parity) keeps separation active below the
    rheological transition in coupled caps-off runs, which collapses
    the CMB temperature; 'mixture' (rheological-transition-blended bulk
    viscosity) ties the drag viscosity to the same solid-fraction rise
    that stiffens the bulk rheology, so separation locks up at the same
    melt fraction instead, which is why the default here is 'mixture'
    while Aragog's own default stays 'melt' for SPIDER parity. The
    regime boundaries are the porosities where adjacent permeability
    laws cross (Bower et al. (2018)[^cite-bower2018], Section 2.1, Eqs. 13a to 13c). The melt
    drainage of front and layer trapping (outgas.trap_mode 'front' or 'layers')
    takes the melt viscosity whatever this setting."""
    separation_buoyancy: str = field(
        default='mixture',
        validator=in_(('mixture', 'solid')),
    )
    """Buoyancy of the gravitational-separation velocity. 'mixture' takes it
    against the mixture, (1 - phi) (rho_s - rho_l) g (McKenzie (1984)[^cite-mckenzie1984], Eq. 3.7),
    on the Blake-Kozeny-Carman and Rumpf-Gupte regimes, while the Stokes
    regime of a grain settling alone keeps (rho_s - rho_l) g; 'solid' takes
    (rho_s - rho_l) g on every regime (Abe (1995)[^cite-abe1995], Eq. 40), as SPIDER does, so
    'solid' with separation_viscosity 'melt' and separation_heat 'interval' is the SPIDER setting. The melt
    drainage of front and layer trapping (outgas.trap_mode 'front' or 'layers')
    takes the same buoyancy.
    Up to a porosity of 0.4 'mixture' equals (1 - phi) times 'solid' within 1e-5;
    from a porosity of 0.91 up both modes take the plain-contrast Stokes rate within 1e-2."""
    separation_subcell: bool = field(default=False, validator=_valid_bool)
    """Melt fractions that set the separation flux at a cell face. False takes the means of
    the 2 cells, so the error of the flux is proportional to the cell size. True takes the
    profile inside the cells, with the height of a freezing front in its cell. It needs an
    Aragog with this setting; the run stops at setup without it."""
    separation_heat: str = field(
        default='phase',
        validator=in_(('phase', 'interval')),
    )
    """Heat [J/kg] that 1 kg of melt carries as it moves against crystals in the gravitational
    separation (trans_grav_sep). 'phase' takes the heat of the phase change alone,
    T(x) (S_l - S_s) - (T_l - T_s) [x c_l + (1 - x) c_s]. Here x is the melt mass fraction that sets
    the flux between 2 cells, T [K], S [J/kg/K] and c [J/kg/K] are the temperature, the specific
    entropy and the specific heat capacity at the solidus (s) and at the liquidus (l) at the pressure
    between the cells, and T(x) = T_s + x (T_l - T_s). 'interval' takes the heat that brings the rock
    from the solidus to the liquidus, (S_l - S_s) (T_s + T_l) / 2, so it also counts the warming of
    crystals and melt. SPIDER does this: take 'interval' to compare with SPIDER or to repeat a run
    made with it. Eddy mixing (trans_mixing) takes the heat of the whole interval with either value."""
    allow_resume_law_change: bool = field(default=False, validator=_valid_bool)
    """Allow a change of a recorded law on resume and log each change. False stops the
    resume if a law differs. The comparison covers melt_viscosity and
    interior_struct.zalmoxis.gas_pressure for all interiors, mixing_length for Aragog and
    SPIDER, and separation_viscosity, separation_buoyancy, separation_subcell,
    separation_heat (if trans_grav_sep is on in either run),
    rheology.enabled and lid_mush_base for Aragog. It covers
    the other rheology fields with the rheology on in both runs, and core_module.ra_crit_cmb,
    solid_creep and solid_viscosity with core_bc = 'core_module' in both, k_core with a
    solid_creep law in both. With Zalmoxis it
    also covers adiabat_mode and the exponent and pressure shift of a power law. A nonempty
    interior table without melt_viscosity means 'constant', an Aragog table without
    separation_subcell means false. A record for Aragog without separation_heat means
    'interval'. An absent or empty table leaves these laws unchecked. An
    unreadable or malformed init_coupler.toml stops the resume. The run records false in
    init_coupler.toml."""
    solver_method: str = field(
        default='cvode',
        validator=in_(('cvode', 'radau', 'bdf')),
    )
    """ODE solver: 'cvode' (SUNDIALS, SPIDER parity; needs sundials4py==7.9.0 and stops the run at setup without it), 'radau' (scipy), 'bdf' (scipy)."""
    scalar_gravity_override: bool = field(default=False)
    """Scalar-gravity comparison setting. When True, the external mesh file that
    Zalmoxis writes has its gravity column overwritten with a uniform scalar
    (the surface value from ``hf_row['gravity']``) before Aragog reads it, so
    Aragog's per-node gravity path interpolates to that scalar everywhere.
    False by default; set True only when running a paired scalar-gravity
    comparison."""
    phi_step_cap: float = field(default=0.0, validator=_step_cap_valid)
    """Per-call melt-fraction step cap. When > 0 and any staggered cell is in
    or near the two-phase window at solve() entry, a CVODE root function (and
    the equivalent scipy event) returns control at the exact time the larger
    of the global mass-weighted |ΔΦ| and the maximum single-cell |Δφ| reaches
    this cap. Off by default: the schema default 0.0 resolves to no cap,
    because on a benign freezing-front crossing the root function slices the
    coupled step into many small ones and drives the reported CMB heat flux
    briefly negative where the uncapped run stays positive, so the cap is a
    debugging control, not a production setting. Set a positive value
    to enable it; -1.0 is the explicit off spelling. An explicit 0.0 is
    rejected at load, since it cannot be told apart from the unset default;
    any other negative, NaN, or infinity is rejected too."""

    rheology: Rheology = field(factory=Rheology)
    """Solid-state mantle rheology of the Aragog solver."""

    lid_mush_base: bool = field(default=False, validator=_valid_bool)
    """Run the sub-grid lid with its base at the solidus. It needs the Aragog module with the
    solid rheology, surface_bc_mode = 'flux', kappah_floor > 0, the EOS tables and the dummy
    (without fixed_flux) or AGNI atmosphere with surf_state = 'skin' and a numeric surface_d,
    and is refused with core_bc gradient or bower2018, with param_utbl and with
    planet.prevent_warming. A resume that changes it stops unless allow_resume_law_change is true."""

    lid_delta_on: float | str | None = field(
        default=None, converter=none_if_none, validator=_valid_lid_delta_on
    )
    """Onset thickness [m] of the sub-grid lid. None takes solid_cond surface_d / surface_k, at
    which a linear lid conducts like the skin (0.02 m for the default skin). A finite value above
    0 is used as given, with a warning beyond 10 % of the skin value."""

    core_module: AragogCoreModule = field(factory=AragogCoreModule)
    """Core evolution module parameters, active when core_bc =
    'core_module': the core evolves its own energy budget (inner-core
    growth, latent and gravitational terms) as an extra ODE state, and
    the reported core temperature (T_cmb) is that state, not the temperature
    of the lowermost mantle node."""

    temperature_step_cap: float = field(default=0.0, validator=_step_cap_valid)
    """Per-call per-cell temperature step cap [K]. Shares the same root
    function as phi_step_cap and fires on the maximum single-cell |ΔT| since
    solve() entry. When enabled it bounds the per-cell temperature change on
    the solid adiabat just below the solidus, where the melt-fraction cap
    cannot act because a fully solid cell's melt fraction no longer moves. Off
    by default (schema default 0.0 resolves to no cap); on a benign
    freezing-front crossing the caps slice the coupled step into many small
    ones and drive the reported CMB heat flux briefly negative, so they are a
    debugging control, not a production setting. Set a positive value to enable
    it; -1.0 is the explicit
    off spelling. An explicit 0.0 is rejected at load, since it cannot be told
    apart from the unset default; any other negative, NaN, or infinity is
    rejected too."""

    entropy_step_cap: float = field(default=0.0, validator=_step_cap_valid)
    """Per-call per-cell entropy step cap [J/kg/K], in the native solver
    variable; same role as temperature_step_cap without an EOS lookup in the
    root function. Off by default (schema default 0.0 resolves to no cap); on
    a benign freezing-front crossing the caps slice the coupled step into many
    small ones and drive the reported CMB heat flux briefly negative, so they
    are a debugging control, not a production setting. Set a positive value to
    enable it; -1.0 is the explicit off spelling. An explicit 0.0 is rejected
    at load, since it
    cannot be told apart from the unset default; any other negative, NaN, or
    infinity is rejected too."""

    phase_boundary_entropy_margin: float = field(default=200.0, validator=gt(0))
    """Entropy distance [J/kg/K] within which a cell counts as near the solidus
    or liquidus. The default is 200 J/kg/K. If the band is too narrow, CVODE
    can step over a phase change. If it is too wide, the solver can apply
    the phase boundary policy on every call, even far from a transition."""

    phase_boundary_cap: str = field(
        default='rate',
        validator=in_(('fixed', 'rate')),
    )
    """Step policy near or inside the two-phase band. With 'fixed', the limit
    is 1 yr. With 'rate' (default), Aragog estimates the time to a phase boundary
    at the start of each CVODE segment. The limit is 10% of that time, with
    a minimum of 1 yr. If any cell is above its solidus, phase_boundary_max_step_yr
    also bounds the estimate from above.
    Without CVODE, or with core_bc = 'gradient', Aragog logs the fallback to 1 yr.
    The accuracy tests use rtol 1e-8 and the default upper bound. Aragog warns
    once per solver for rtol above 1e-7."""

    phase_boundary_max_step_yr: float = field(
        default=PHASE_BOUNDARY_MAX_STEP_YR,
        converter=_number_as_float,
        validator=[_finite_number, ge(100), le(10000)],
    )
    """Upper bound [yr] for the CVODE phase-boundary rate policy with melt present.
    It also limits increases between events, which require an initial limit below
    90 yr. A fully solid column can start a segment above this bound. Calls outside
    the rate policy keep their own limits, including 1 yr for the fixed policy.
    Only the default of 100 yr works with Aragog versions that lack this option.
    The accuracy tests for the rate policy use the default."""

    cmb_transition_levels: float | int = field(default=32, validator=_valid_melt_levels)
    """Number of equal melt intervals between the liquidus and the solidus of the lowest mantle
    cell, a whole number from 2 to 200, or 0 for none. An Aragog call ends when the falling melt
    fraction of this cell reaches the next level, 1/32 of the melting interval apart by default.
    PROTEUS writes a row and its snapshot files there, whatever `params.out.write_mod` says, and
    the next step takes the rest of the step that was cut. After 2 (n + 1) such rows without a
    giant impact between them the levels are off until the next impact. They have no effect with
    core_bc = 'gradient' and in the other interior modules."""

    tolerance_struct: float = field(default=1e2, validator=gt(0))
    """Absolute tolerance [m] on the change between successive radius estimates
    in the secant search. The relative tolerance is interior_energetics.rtol.
    Only interior_struct.module = 'spider' uses this search, and a positive
    planet.R_int_override bypasses it."""

    top_cell_dt_limit: bool = field(default=False, validator=_valid_bool)
    """Limit the step to the top-cell drain time tau_drain, down to
    params.dt.minimum * escape.step_dt_floor_frac. Skip the warming clip when
    tau_drain is finite and the step does not exceed tau_drain. The floor or
    an impact can make the step longer than tau_drain. The first step after an
    impact skips the clip regardless. On ordinary evolution steps,
    planet.prevent_warming limits the interior result even with the drain cap.
    It prevents increases in T_magma, T_surf, Phi_global and F_int during the
    interior step. On the first interior step after an impact, only the F_int floor applies.
    With a skin, AGNI and the dummy atmosphere can then raise T_surf.
    At positive times, JANUS caps T_surf at the previous value if that value
    exceeds the minimum temperature of the atmosphere model.
    Incompatible with surface_bc_mode = 'grey_body'.
    For a target temperature drop dT_allow [K], estimate the trial entropy as
    S_trial = max(S_top - cp_eff * dT_allow / T_top, S_min + 300) [J/kg/K].
    S_top and T_top are the top-cell entropy [J/kg/K] and temperature [K].
    S_min is the lowest tabulated entropy and cp_eff the effective specific
    heat capacity [J/kg/K] before the trial. Read T_trial [K] at S_trial and
    the top-cell pressure. If T_top - T_trial exceeds dT_allow, use
    cp_chord = min(cp_eff, T_top * (S_top - S_trial) / (T_top - T_trial)) in the T_top form.
    dT_allow is a target and not a strict limit, and T_surf can change by more in a step.
    See docs/Explanations/coupling_loop.md for the measured run results and EOS evaluations."""

    top_cell_dt_rel_dT: float = field(
        default=0.08,
        converter=float,
        validator=(gt(0.0), le(0.15)),
    )
    """Relative surface-temperature change allowance eta_T at a top-cell melt fraction
    >= 0.40 (mush and liquid) for the top-cell drain-time step limit; must lie in (0, 0.15].
    The config requires top_cell_dt_rel_dT_solid <= top_cell_dt_rel_dT.
    Below 0.08, reduce top_cell_dt_rel_dT_solid from its default as well.
    Sets the allowed temperature scale dT_allow = eta_eff * T_surf for the step energy
    q = cp_chord * dT_allow. dT_allow is a target and not a strict limit, and T_surf can
    change by more in a step (see top_cell_dt_limit). See
    docs/Explanations/coupling_loop.md for the measured run results and EOS evaluations."""

    top_cell_dt_rel_dT_solid: float = field(
        default=0.08,
        converter=float,
        validator=(gt(0.0), le(0.15)),
    )
    """Relative surface-temperature change allowance eta_T_solid at a fully solid
    top cell (top-cell melt fraction 0), ramped linearly to top_cell_dt_rel_dT at
    a top-cell melt fraction of 0.40; must lie in (0, top_cell_dt_rel_dT] (up to 0.15), with
    the pair checked when the config is loaded. See
    docs/Explanations/coupling_loop.md for the measured run results and EOS evaluations."""

    def __attrs_post_init__(self):
        """Check top_cell_dt_rel_dT_solid against top_cell_dt_rel_dT once both are set."""
        _check_top_cell_dt_rel_dT_pair(self)


def valid_interiordummy(instance, attribute, value):
    """Dummy interior requires the liquidus to sit above the solidus."""
    if instance.module != 'dummy':
        return

    pass  # dummy uses planet.tsurf_init for initial temperature

    tliq = instance.dummy.mantle_tliq
    tsol = instance.dummy.mantle_tsol
    if tliq <= tsol:
        raise ValueError(f'Dummy liquidus ({tliq}K) must be greater than solidus ({tsol}K)')


def _warn_ignored_key(path: str, reason: str) -> None:
    """Warn that a deprecated configuration key is set and ignored.

    FutureWarning, not DeprecationWarning: Python shows it by default, so a
    user loading an older configuration or run record sees it.
    """
    warnings.warn(
        f'{path} is deprecated and ignored: {reason}.',
        FutureWarning,
        stacklevel=4,
    )


@define
class InteriorBoundary:
    """Parameters for the boundary interior model of Schaefer et al. (2016).

    `interior_energetics.latent_heat_of_fusion` sets the mantle mean heat of melting.

    The mantle and core masses and radii come from the interior structure
    module, so the mantle and core densities are not set here.

    Attributes
    ----------
    melt_model: str
        How the mantle melt fraction follows from the potential temperature.
        With ``"linear"`` (default) the mantle is a single isothermal,
        uniform-density layer whose melt fraction is linear between the
        constant `T_solidus` and `T_liquidus`. With ``"adiabat"`` the potential
        temperature is integrated down the mantle along an adiabat, on the
        radial profile written by the interior structure module and with the
        adiabatic gradient taken from the Zalmoxis equation of state; the melt
        fraction is the mass integral of the local melt fraction between the
        pressure-dependent solidus and liquidus: the PALEOS MgSiO3 curves when
        the structure module is Zalmoxis (solidus set by
        `interior_struct.zalmoxis.mushy_zone_factor`), otherwise the folder
        named by `interior_struct.melting_dir`. The
        latent heat follows from how that melt fraction responds to the
        potential temperature, and the mantle is handed to the tides modules as
        ``num_levels - 1`` shells, each with its own melt fraction, temperature
        and viscosity.
    T_solidus: float
        Mantle solidus temperature [K]. Read only when
        ``melt_model = "linear"``.
    T_liquidus: float
        Mantle liquidus temperature [K]. Read only when
        ``melt_model = "linear"``.
    critical_rayleigh_number: float
        Critical Rayleigh number for onset of convection [-].
    nusselt_exponent: float
        Nusselt-Rayleigh scaling exponent [-].
    silicate_heat_capacity: float
        Silicate heat capacity [J/kg/K].
    atm_heat_capacity_const: bool
        Give the atmosphere reservoir that the surface temperature carries the constant
        `atm_heat_capacity`. With false it takes the layer-mass-weighted mean heat capacity
        of the last atmosphere solve, so it follows the composition.
    atm_heat_capacity: float
        Atmosphere heat capacity when `atm_heat_capacity_const` is true, and the fallback
        before the first atmosphere solve otherwise [J/kg/K].
    silicate_density: float or None
        Deprecated and ignored: the boundary interior takes its mantle mass and radius from the structure.
    core_density: float or None
        Deprecated and ignored: the boundary interior takes its core mass and radius from the structure.
    core_shear: float
        Core shear modulus [Pa].
    core_bulk: float
        Core bulk modulus [Pa].
    thermal_conductivity: float
        Thermal conductivity [W/m/K].
    thermal_diffusivity: float
        Thermal diffusivity [m^2/s].
    thermal_expansivity: float
        Thermal expansivity [1/K].
    viscosity_model: int
        Model 1 keeps the viscosity constant (`const_log10visc`). Model 2 (default)
        varies the logarithm of viscosity smoothly with melt fraction, from
        `solid_log10visc` to `melt_log10visc`, centred on `rfront_loc` with the width
        `phase_transition_width`. With the defaults it is 1e12 Pa s at 40% melt.
        Model 3 uses an Arrhenius law below `rfront_loc` and a Vogel-Fulcher-Tammann
        law at and above it. The factor for suspended crystals increases the
        liquid viscosity without bound as the melt fraction approaches
        `rfront_loc` from above. At equality the denominator is zero.
        The keys named here are in `[interior_energetics]`.
    dynamic_viscosity: float
        Reference dynamic viscosity [Pa s] for Arrhenius solid mantle model.
    activation_energy: float
        Activation energy [J/mol] for Arrhenius solid mantle model.
    creep_parameter: float
        Creep parameter [-] for Arrhenius solid mantle model.
    viscosity_prefactor: float
        Viscosity prefactor [Pa s] for Vogel-Fulcher-Tammann magma ocean model.
    viscosity_activation_temp: float
        Activation temperature [K] for Vogel-Fulcher-Tammann magma ocean model.
    include_core_heat_capacity: bool
        Whether the core's heat capacity (`interior_struct.core_heatcap` times
        the core mass) is added to the mantle's, as in the dummy backend. The
        core sits at the core-mantle boundary temperature, so with
        ``melt_model = "adiabat"`` its share is scaled by dT_cmb/dT_p on the
        adiabat. With false only the mantle stores and releases heat.
    sensible_heat: str
        Which part of a partly molten mantle the sensible heat counts with
        ``melt_model = "linear"``. With ``"molten"`` only the shell above the
        solidification front cools with the potential temperature, the
        solidification-front picture this backend was built on. With
        ``"whole"`` the whole mantle does (c_p M), as in the dummy backend. The
        latent heat of the front is added in both cases. Not read with
        ``melt_model = "adiabat"``: the adiabat moves the temperature of every
        level, solid or molten, so the sensible heat is always that of the whole
        mantle, c_p M times the mass mean of dT/dT_p at constant pressure.
    tidal_viscosity: str
        Viscosity of each mantle shell handed to the tides modules. With
        ``"boundary"`` it is this backend's own `viscosity_model`, the same
        viscosity that sets its convective heat flux. With ``"kervazo"`` it is
        the melt-fraction rheology of Kervazo et al. (2021)[^cite-kervazo2021] that the dummy
        backend hands them, which matches the shear and bulk moduli the
        interior wrapper sets for every 0-D backend. The convective heat flux
        always uses `viscosity_model`.
    viscosity_phi: str
        Which melt fraction sets the viscosity of the convective heat flux
        (Rayleigh number, flux and boundary-layer thickness). With
        ``"global"`` it is the mantle's mass-averaged melt fraction. With
        ``"top"`` it is the melt fraction at the top of the mantle on the
        adiabat, at the structure's top level: the material just beneath the
        thermal boundary layer, which is what the lid rests on. A lid then forms
        only once that material passes the rheological transition, not once the
        mantle average does. Needs ``melt_model = "adiabat"``. Heat capacity,
        latent heat, the reported melt fraction and outgassing always use the
        mass-averaged melt fraction.
    logging: bool
        Whether to create diagnostic CSV data files from boundary interior module.
    """

    melt_model: str = field(default='linear', validator=in_(('adiabat', 'linear')))
    T_solidus: float = field(default=1420.0, validator=ge(0))
    T_liquidus: float = field(default=2020.0, validator=gt(0))

    critical_rayleigh_number: float = field(default=1.1e3, validator=gt(0))  # -
    nusselt_exponent: float = field(default=0.33, validator=gt(0))  # -
    silicate_heat_capacity: float = field(default=1.2e3, validator=gt(0))  # J/kg/K
    core_shear: float = field(default=1.0e-1, validator=gt(0))  # Pa
    core_bulk: float = field(default=5e11, validator=gt(0))  # Pa
    atm_heat_capacity_const: bool = field(default=True)
    atm_heat_capacity: float = field(default=1.7e4, validator=gt(0))  # J/kg/K
    thermal_conductivity: float = field(default=4.2, validator=gt(0))  # W/m/K
    thermal_diffusivity: float = field(default=1e-6, validator=gt(0))  # m^2/s
    thermal_expansivity: float = field(default=2e-5, validator=gt(0))  # 1/K

    # Viscosity parameterisation
    viscosity_model: int = field(
        default=2, validator=in_((1, 2, 3))
    )  # 1=constant, 2=aggregate, 3=Arrhenius

    # Arrhenius solid mantle parameters
    dynamic_viscosity: float = field(default=3.8e9, validator=gt(0))  # Pa s
    activation_energy: float = field(default=3.5e5, validator=gt(0))  # J/mol
    creep_parameter: float = field(default=26.0, validator=gt(0))

    # Arrhenius magma ocean parameters (Vogel-Fulcher-Tammann)
    viscosity_prefactor: float = field(default=2.4e-4, validator=gt(0))  # Pa s
    viscosity_activation_temp: float = field(default=4600, validator=gt(0))  # K

    # Choices the dummy backend makes differently; the defaults keep this backend's own.
    include_core_heat_capacity: bool = field(default=False)
    sensible_heat: str = field(default='molten', validator=in_(('molten', 'whole')))
    tidal_viscosity: str = field(default='boundary', validator=in_(('boundary', 'kervazo')))
    viscosity_phi: str = field(default='global', validator=in_(('global', 'top')))

    logging: bool = field(default=False)

    # Deprecated and ignored; kept so that older configurations and run records load.
    silicate_density: float | str | None = field(default=None, converter=none_if_none)
    core_density: float | str | None = field(default=None, converter=none_if_none)

    def __attrs_post_init__(self):
        if self.silicate_density is not None:
            _warn_ignored_key(
                'interior_energetics.boundary.silicate_density',
                'the boundary interior takes its mantle mass and radius from the structure',
            )
        if self.core_density is not None:
            _warn_ignored_key(
                'interior_energetics.boundary.core_density',
                'the boundary interior takes its core mass and radius from the structure',
            )


@define
class InteriorDummy:
    """Parameters for Dummy interior module.

    The mantle density the dummy interior reports is its mantle mass over the
    mantle shell volume.

    Attributes
    ----------
    mantle_rho: float or None
        Deprecated and ignored: the dummy interior reports its mantle mass over
        the mantle shell volume as its density.
    mantle_cp: float
        Mantle specific heat capacity [J kg-1 K-1]
    mantle_tliq: float
        Mantle liquidus temperature [K]
    mantle_tsol: float
        Mantle solidus temperature [K]
    heat_internal: float
        Fixed internal heating rate (e.g. radiogenic) [W kg-1].
        Tidal heating is handled separately via `heat_tidal` and is
        added on top of this value.
    """

    mantle_tliq: float = field(default=2700.0, validator=ge(0))
    mantle_tsol: float = field(default=1700.0, validator=ge(0))
    mantle_cp: float = field(default=1792.0, validator=ge(0))
    heat_internal: float = field(default=0.0, validator=ge(0))

    # Deprecated and ignored; kept so that older configurations and run records load.
    mantle_rho: float | str | None = field(default=None, converter=none_if_none)

    def __attrs_post_init__(self):
        if self.mantle_rho is not None:
            _warn_ignored_key(
                'interior_energetics.dummy.mantle_rho',
                'the dummy interior reports its mantle mass over the mantle shell volume '
                'as its density',
            )


@define
class MushRheology:
    """Crystal-melt mush rheology of the mantle (moduli of ``rheology_elastic_prf = 'nur'``).

    Attributes
    ----------
    nur_critical_melt_volume_fraction: float or None
        Critical melt volume fraction v_c of the Nur et al. (1998)[^cite-nur1998] model [-], above which
        the crystals no longer support the load.
    """

    nur_critical_melt_volume_fraction: float | str | None = field(
        default=None, converter=none_if_none, validator=optional((gt(0), lt(1)))
    )


@define
class Interior:
    """Magma ocean model selection and parameters.

    Attributes
    ----------
    grain_size: float
        Crystal settling grain size [m].
    flux_guess: float
        Initial heat flux guess [W m-2]. When < 0 (default), computed
        automatically as sigma * T_magma^4. Set to a positive value to
        prescribe a specific initial flux. Set to 0 for zero initial flux.
    radio_tref: float
        Stellar age at which the radionuclide inputs below apply [Gyr];
        4.567 is the present day, 0 the formation of the Solar System.
    radio_Al: float
        Total aluminium concentration in the mantle at radio_tref [ppmw].
    radio_Al26_abund: float
        Mass ratio 26Al/Al at radio_tref [kg/kg]. The canonical early Solar
        System 26Al/27Al = 5.25e-5 (atoms) is 5.0563e-5 kg/kg.
    radio_Fe: float
        Total iron concentration in the mantle at radio_tref [ppmw].
    radio_Fe60_abund: float
        Mass ratio 60Fe/Fe at radio_tref [kg/kg]. An early Solar System
        60Fe/56Fe = 1e-8 (atoms) is 9.8472e-9 kg/kg.
    radio_K: float
        Total potassium concentration in the mantle at radio_tref [ppmw].
    radio_K40_abund: float
        Mass ratio 40K/K at radio_tref [kg/kg]. The default is the present-day
        atom ratio 1.1668e-4 of Ruedas (2017)[^cite-ruedas2017], Table 2, as a
        mass ratio.
    radio_U: float
        Total uranium concentration in the mantle at radio_tref [ppmw].
    radio_U235_abund: float
        Mass ratio 235U/U at radio_tref [kg/kg]. The default is the present-day
        atom ratio 0.0072045 of Ruedas (2017)[^cite-ruedas2017], Table 2, as a
        mass ratio.
    radio_U238_abund: float
        Mass ratio 238U/U at radio_tref [kg/kg]; radio_U235_abund +
        radio_U238_abund must not exceed 1. The default is the present-day
        atom ratio 0.9927955 of Ruedas (2017)[^cite-ruedas2017], Table 2, as a
        mass ratio.
    radio_Th: float
        Total thorium concentration in the mantle at radio_tref [ppmw].
    radio_Th232_abund: float
        Mass ratio 232Th/Th at radio_tref [kg/kg].
    heat_radiogenic: bool
        Include radiogenic heat production?
    heat_tidal: bool
        Include tidal heating?
    rfront_loc: float
        Centre of rheological transition in terms of melt fraction. SPIDER
        receives it as ``-phi_critical``. Aragog centres its viscosity blend,
        its reported rheological front and the melt-fraction ramp of
        ``kappah_floor`` on it; the boundary module uses it as the transition
        point of its viscosity models.
        SPIDER and Aragog use melt mass fraction (0.4 by volume is about 0.375 by
        mass at a 10 percent melt-solid density contrast); the boundary module
        takes its melt fraction linearly in temperature between solidus and
        liquidus and its rheological transition width from
        ``phase_transition_width``, not ``rfront_wid``. See the rheological transition in the
        Explanations page of the model.
    rfront_wid: float
        Width of the rheological transition in melt mass fraction: the scale of the tanh
        in the viscosity blend of Aragog and SPIDER. The melt weight of the blend is 0.12 at
        rfront_loc - rfront_wid and 0.88 at rfront_loc + rfront_wid when these melt
        fractions lie between the solidus and the liquidus. The CMB critical Rayleigh number
        by phase takes the same melt weight (see ``ra_crit_cmb``). See
        the rheological transition in the Explanations page of the model.
    num_levels: int
        Number of radial grid levels for the energetics domain.
    num_tolerance: float
        Deprecated alias for rtol; emits a DeprecationWarning when set.
    trans_conduction: bool
        Include conductive heat transfer.
    trans_convection: bool
        Include convective heat transfer (mixing length theory).
    trans_grav_sep: bool
        Include gravitational separation (Stokes settling).
    trans_mixing: bool
        Include the chemical mixing flux.
    mixing_length: str
        Mixing-length scale of Aragog and SPIDER: 'constant' (0.25 of the mantle depth at
        every node) or 'nearest' (distance to the nearest boundary). A resume that changes the recorded value is
        refused unless interior_energetics.aragog.allow_resume_law_change is true.
        With core_bc 'energy_balance' or 'gradient', Aragog requires 'constant'
        because 'nearest' gives zero mixing length at the core boundary.
    kappah_floor: float
        Eddy diffusivity floor [m2 s-1]; prevents mixing-length transport
        from freezing out.
    tmagma_atol: float
        Maximum increase in T_magma and T_surf per PROTEUS step (maximum
        increase atol + rtol * T_magma_prev) [K]; disabled on Aragog steps
        where interior_energetics.aragog.top_cell_dt_limit is true,
        tau_drain is finite, and the step does not exceed tau_drain.
    tmagma_rtol: float
        Maximum relative increase in T_magma and T_surf per PROTEUS step
        (maximum increase atol + rtol * T_magma_prev); disabled on Aragog
        steps where interior_energetics.aragog.top_cell_dt_limit is true,
        tau_drain is finite, and the step does not exceed tau_drain.
    tmagma_tides_step: float
        SPIDER only: maximum change in T_magma per call [K] while tides heat a layer
        by more than 1e-10 W/kg. The smaller of this limit and the limit from
        tmagma_atol and tmagma_rtol applies.
    param_utbl: bool
        Take the drop over the ultra-thin boundary layer inside the interior model:
        T_interior = T_surf + param_utbl_const * T_surf^3, in Aragog only with surface_bc_mode
        = 'grey_body'. Incompatible with atmos_clim.surface_d = 'convection' in both.
    param_utbl_const: float
        Coefficient of T_surf^3 [K] in the drop over the ultra-thin boundary layer [K-2].
    surface_bc_mode: str
        Surface boundary condition for SPIDER/Aragog: 'flux' (prescribed
        F_atm from the atmosphere module) or 'grey_body' (native grey-body
        boundary condition computed inside the interior solver).
        'grey_body' is incompatible with interior_energetics.aragog.top_cell_dt_limit = true
        and with atmos_clim.surface_d = 'convection'.
    surface_flux_law: str
        Heat loss of the mantle inside an Aragog step in the 'flux' mode: 'held' keeps F_atm,
        'follow' moves it with the surface temperature along the slope of the AGNI column.
    const_properties: bool
        Enable constant-properties mode: bypass the EOS tables and use the
        analytical T(S) = T_ref * exp((S - S_ref) / Cp) relationship, for
        controlled parity tests.
    rheology_elastic_prf: str
        Elastic rheology model for the tidal interior profiles: 'kervazo', 'nur', or 'none'.
    rheology: MushRheology
        Crystal-melt mush rheology profiles for the elastic moduli.

    module: str
        Module for simulating the magma ocean. Choices: 'spider', 'aragog', 'dummy'.
    spider: Spider
        Parameters for running the SPIDER module.
    aragog: Aragog
        Parameters for running the aragog module.
    dummy: Dummy
        Parameters for running the dummy module.

    Notes
    -----
    The ``melting_dir`` and ``eos_dir`` fields live on the parent
    ``[interior_struct]`` section (class ``Struct`` in
    ``config/_struct.py``), not here. They are shared across SPIDER,
    Aragog, and Zalmoxis and so belong with the structure config.
    """

    module: str = field(
        default='aragog', validator=in_(('spider', 'aragog', 'dummy', 'boundary'))
    )
    num_levels: int = field(default=80, validator=ge(40))

    # Unified ODE tolerance for SPIDER and Aragog; num_tolerance is a deprecated alias.
    # The sentinel default tells "unset" apart from an explicit value equal to the
    # default; __attrs_post_init__ resolves it per module.
    rtol: float | int = field(
        default=_TOL_UNSET, converter=_number_as_float, validator=_gt0_or_unset
    )
    """Relative numerical tolerance for the interior ODE solver.
    SPIDER: -ts_sundials_rtol (used internally via atol_sf scaling).
    Aragog: rtol of SUNDIALS CVODE, the default integrator; of scipy solve_ivp only
    with [interior_energetics.aragog].solver_method 'radau' or 'bdf'. The deprecated aliases num_tolerance and
    [interior_energetics.spider].tolerance_rel copy into this field.
    Resolves to 1e-8 for Aragog and 1e-10 for SPIDER when left unset.
    With interior_struct.module = 'spider' it also sets the relative tolerance
    of the secant solve for the interior radius. Aragog with CVODE: a call that takes its
    maximum number of CVODE steps without reaching its end (CV_TOO_MUCH_WORK) is
    retried with a larger step budget and a looser rtol, then with a halved step;
    the looser rtol is at most 2 times this value at 1e-10 or below, and at most
    10 times above it, so a value of 2e-10 or 5e-10 can retry at 1e-9 or looser.
    Must be a finite number above 0."""

    atol: float = field(default=1e-10, validator=gt(0))
    """Absolute numerical tolerance for the interior ODE solver.
    SPIDER: -ts_sundials_atol (scaled by atol_sf at runtime). Aragog
    uses [interior_energetics.aragog].atol_temperature_equivalent
    instead because its state variable is entropy, not temperature, and
    a direct entropy-scale atol would be unintuitive to tune."""

    # Deprecated alias for rtol. Emits DeprecationWarning when set to a
    # positive value; will be removed in a future release.
    num_tolerance: float | int = field(
        default=_TOL_UNSET, converter=_number_as_float, validator=_gt0_or_unset
    )

    trans_conduction: bool = field(default=True)
    trans_convection: bool = field(default=True)
    trans_grav_sep: bool = field(default=True)
    trans_mixing: bool = field(default=True)
    heat_radiogenic: bool = field(default=True)
    heat_tidal: bool = field(default=False)

    spider: Spider = field(factory=Spider, validator=valid_spider)
    aragog: Aragog = field(factory=Aragog, validator=valid_aragog)
    dummy: InteriorDummy = field(factory=InteriorDummy, validator=valid_interiordummy)
    boundary: InteriorBoundary = field(
        factory=InteriorBoundary, validator=valid_interiorboundary
    )
    rheology_elastic_prf: str = field(
        default='kervazo', validator=in_(('none', 'kervazo', 'nur'))
    )
    rheology: MushRheology = field(factory=MushRheology)

    mixing_length: str = field(default='constant', validator=in_(('constant', 'nearest')))
    grain_size: float = field(default=1e-3, validator=gt(0))
    flux_guess: float = field(default=-1)
    tmagma_atol: float = field(default=20.0, validator=ge(0))
    tmagma_rtol: float = field(default=0.02, validator=ge(0))

    radio_tref: float = field(default=4.567, validator=ge(0))
    radio_Al: float = field(default=2.35e4, validator=ge(0))
    radio_Al26_abund: float = field(default=0.0, validator=(ge(0), le(1)))
    radio_Fe: float = field(default=6.26e4, validator=ge(0))
    radio_Fe60_abund: float = field(default=0.0, validator=(ge(0), le(1)))
    radio_K: float = field(default=310.0, validator=ge(0))
    radio_K40_abund: float = field(default=1.1926e-4, validator=(ge(0), le(1)))
    radio_U: float = field(default=0.031, validator=ge(0))
    radio_U235_abund: float = field(default=0.0071141, validator=(ge(0), le(1)))
    radio_U238_abund: float = field(
        default=0.9928859, validator=(ge(0), le(1), valid_uranium_abund)
    )
    radio_Th: float = field(default=0.124, validator=ge(0))
    radio_Th232_abund: float = field(default=1.0, validator=(ge(0), le(1)))

    rfront_loc: float = field(default=0.4, validator=(gt(0), lt(1)))
    rfront_wid: float = field(default=0.2, validator=(gt(0), lt(1)))
    tmagma_tides_step: float = field(default=10.0, validator=ge(0))

    # Phase-dependent eddy diffusivity floor [m^2/s]. Default 0 = standard MLT.
    # When > 0, applies max(kh_MLT, floor * f(phi)) where f transitions from
    # 1 (liquid) to 0 (solid) at the rheological transition. Passed to both
    # SPIDER (-kappah_floor) and Aragog (kappah_floor in energy config).
    kappah_floor: float = field(default=10.0, validator=ge(0))

    # Ultra-thin thermal boundary layer parameterization (Bower et al. 2018, Eq. 18).
    # Corrects the surface temperature for the unresolved boundary layer:
    #   T_interior = T_surf + param_utbl_const * T_surf^3
    # Applies to both SPIDER and Aragog. Default off.
    param_utbl: bool = field(default=False)
    param_utbl_const: float = field(default=1e-7, validator=gt(0))

    surface_bc_mode: str = field(
        default='flux',
        validator=in_(('flux', 'grey_body')),
    )
    """Surface boundary condition mode for SPIDER and Aragog: 'flux' or 'grey_body'.
    'flux' consumes prescribed F_atm from the atmosphere module as the upper boundary flux.
    'grey_body' evaluates radiative surface cooling sigma * (T_surf^4 - T_eqm^4) inside the
    interior solver per substep from current top-cell T (SPIDER uses -SURFACE_BC 1
    -emissivity0 1.0; Aragog uses outer_boundary_condition=1 with emissivity=1). The
    atmosphere module still runs to populate diagnostic helpfile fields (F_olr, F_sct,
    R_obs), but its F_atm output is not used by the interior. 'grey_body' is incompatible with
    interior_energetics.aragog.top_cell_dt_limit = true and with atmos_clim.surface_d =
    'convection'."""

    surface_flux_law: str = field(default='held', validator=in_(('held', 'follow')))
    """Heat loss at the top of the mantle inside an Aragog step.
    'held' keeps F_atm over the whole step. 'follow' takes F_atm + F_atm_slope *
    (T - F_atm_T_magma) [W m-2], with T the magma temperature at each moment of the step,
    F_atm_slope [W m-2 K-1] the slope of the converged AGNI column and F_atm_T_magma
    [K] the T_magma it was solved for. A step ends after a change of 100 K, or of less where the
    line reaches zero within 333 K; a change of 5 K is always free. 'follow' needs module = 'aragog'
    with surface_bc_mode = 'flux', const_properties = false, aragog.solver_method = 'cvode',
    aragog.core_bc = 'quasi_steady', 'energy_balance' or 'core_module' and
    aragog.lid_mush_base = false; atmos_clim.module = 'agni' with surf_state = 'skin' and
    surface_d other than 'saturation'; planet.prevent_warming = false.
    See docs/Explanations/surface_heat_loss.md."""

    # -----------------------------------------------------------------
    # EOS and rheology parameters exposed to config. Defaults match
    # SPIDER values for cross-solver consistency.
    # -----------------------------------------------------------------

    # Adams-Williamson mantle hydrostatic EOS parameters.
    adams_williamson_rhos: float = field(
        default=4078.95095544,
        validator=gt(0),
    )
    """Adams-Williamson surface density [kg/m^3]. Matches SPIDER
    -adams_williamson_rhos and Aragog _MeshParameters.surface_density."""

    adams_williamson_beta: float = field(
        default=1.1115348931000002e-07,
        validator=gt(0),
    )
    """Adams-Williamson density gradient [1/m]. Matches SPIDER
    -adams_williamson_beta. It sets the density profile of SPIDER and Aragog when
    interior_struct.module = 'spider' and no external mesh file is set, and of Aragog
    also when interior_struct.module = 'dummy'."""

    adiabatic_bulk_modulus: float = field(
        default=260e9,
        validator=gt(0),
    )
    """Adiabatic bulk modulus [Pa] passed to Aragog. It has no effect on a run:
    Aragog uses it only if adams_williamson_beta is not positive, and PROTEUS always
    passes a positive value."""

    # Phase viscosities (log10 Pa s).
    melt_viscosity: str = field(
        default='constant',
        validator=(in_(('constant', 'mgsio3')), _melt_viscosity_law_is_read),
    )
    """Viscosity of molten silicate: 'constant' takes melt_log10visc everywhere, 'mgsio3' a law
    in temperature and pressure for liquid MgSiO3. The law acts in the mantle, in the boundary
    layer above the core (aragog.core_bc = 'core_module'), in the surface layer
    (atmos_clim.surface_d = 'convection', at the magma temperature), in the drainage of the
    trapped volatiles and in the tides. With the dummy interior it acts in the surface layer
    only. SPIDER, the boundary interior and Aragog with const_properties = true refuse it."""

    melt_log10visc: float = field(default=2.0, validator=(_finite_number, ge(-6), le(30)))
    """log10 of the viscosity of molten silicate in Pa s (2.0 = 1e2 Pa s), used with
    melt_viscosity = 'constant'. Matches SPIDER -melt_log10visc. Sets the skin thickness as well
    with atmos_clim.surface_d = 'convection'."""

    solid_log10visc: float = field(default=22.0)
    """log10 viscosity of solid silicate [Pa s]. Matches SPIDER
    -solid_log10visc (22.0 = 1e22 Pa s). Shared by SPIDER and Aragog so
    both apply the same solid-phase rheology; a mis-set value diverges
    both solvers' solid-phase rheology by the same factor."""

    # Phase thermal conductivity [W/m/K].
    melt_cond: float = field(default=4.0, validator=gt(0))
    """Thermal conductivity of molten silicate [W/m/K]. Matches SPIDER
    -melt_cond."""

    solid_cond: float = field(default=4.0, validator=gt(0))
    """Thermal conductivity of solid silicate [W/m/K]. Matches SPIDER
    -solid_cond."""

    # Eddy diffusivities of the mixing-length model: a multiplier or a fixed value.
    eddy_diffusivity_thermal: float = field(default=1.0, validator=_finite_number)
    """Thermal eddy diffusivity. A positive value multiplies the mixing-length diffusivity,
    a negative value sets a fixed diffusivity of its magnitude [m2 s-1] at every node, and 0
    sets it to 0. Where kappah_floor > 0, Aragog raises it on cells with dS/dr below the
    convective threshold to at least kappah_floor times a melt-fraction weight from 0 (solid)
    to 1 (melt), so 0 turns the convective heat flux off only with kappah_floor = 0.
    SPIDER: -eddy_diffusivity_thermal (1.0 default)."""

    eddy_diffusivity_chemical: float = field(default=1.0, validator=_finite_number)
    """Chemical eddy diffusivity, which sets the mixing flux. A positive value multiplies the
    mixing-length diffusivity, a negative value sets a fixed diffusivity of its magnitude
    [m2 s-1] at every node, and 0 turns the mixing flux off. The mixing flux enters the heat
    flux only with trans_mixing = true; kappah_floor does not apply to it. It does not act on
    the trapped volatiles yet: outgas.trap_mixing mixes them with the thermal eddy diffusivity.
    SPIDER: -eddy_diffusivity_chemical (1.0 default)."""

    # Constant-properties mode (SPIDER -use_const_properties parity).
    # When True, both SPIDER and Aragog bypass EOS tables and use
    # analytical T(S) = T_ref * exp((S - S_ref) / Cp) with constant
    # rho, Cp, alpha, k, visc. phi=1 always (no phase transitions).
    # For controlled parity comparisons with dummy structure + atmosphere.
    const_properties: bool = field(default=False)
    const_rho: float = field(default=4000.0, validator=gt(0))
    """Constant density [kg/m3]. SPIDER and Aragog read it only when
    const_properties = true. The dummy interior also uses it for its mantle mass
    when the helpfile row has no M_int or M_core."""
    const_Cp: float = field(default=1000.0, validator=gt(0))
    """Constant heat capacity [J/kg/K]."""
    const_alpha: float = field(default=1e-5, validator=gt(0))
    """Constant thermal expansivity [1/K]."""
    const_cond: float = field(default=4.0, validator=gt(0))
    """Constant thermal conductivity [W/m/K]."""
    const_log10visc: float = field(default=2.0)
    """Constant log10 dynamic viscosity [Pa.s]."""
    const_T_ref: float = field(default=3500.0, validator=gt(0))
    """Reference temperature for T(S) = T_ref * exp((S-S_ref)/Cp) [K]."""
    const_S_ref: float = field(default=3000.0)
    """Reference entropy for T(S) [J/kg/K]. No positivity constraint
    since entropy reference states can be zero or negative."""

    # Phase transition thermodynamics.
    latent_heat_of_fusion: float = field(default=4e6, validator=gt(0))
    """Latent heat of fusion of silicate [J/kg], averaged over the mantle in the
    boundary model. Schaefer et al. (2016)[^cite-schaefer2016] use 4e5 J/kg in
    Eq. 13. Aragog and SPIDER use the solidus and liquidus entropies at each
    pressure in their EOS tables and ignore this scalar. See
    docs/Validation/interior_energetics/boundary.md for a comparison of the
    default with the PALEOS tables."""

    phase_transition_width: float = field(
        default=0.1,
        validator=(gt(0), lt(1)),
    )
    """Width [melt fraction] of the tanh in the aggregate viscosity of the boundary
    module (``boundary.viscosity_model = 2``), centred on ``rfront_loc``. PROTEUS also
    passes it to Aragog's _PhaseMixedParameters, which stores it; Aragog does not read
    it. Aragog and SPIDER blend the viscosity with ``rfront_wid`` and smooth the
    material properties next to the solidus and the liquidus with
    ``[interior_energetics.spider].matprop_smooth_width``."""

    # Core thermal model (Bower et al. 2018, Eq. 20 and Table 2).
    core_tfac_avg: float = field(default=1.147, validator=gt(0))
    """Core T_avg / T_cmb ratio of an isentropic core (Bower et al. (2018)[^cite-bower2018],
    Eq. 20 and Table 2). Used by Aragog's _BoundaryConditionsParameters.tfac_core_avg.
    SPIDER derives its own internally."""

    # Diagnostic flag for T_core investigations.
    write_flux_diagnostics: bool = field(default=False)
    """When True, Aragog's NetCDF output includes per-component flux
    decomposition (Jcond_b, Jconv_b, Jgrav_b, Jmix_b) and basic-node
    state variables (dSdr_b, eddy_diff_b, phi_basic_b, T/cp/rho_basic_b).
    Adds ~10 fields per snapshot; default False keeps output compact.
    Useful for diagnosing T_core and CMB-closure behaviour near phi=0.
    SPIDER path ignores this flag (uses SPIDER's own JSON output which
    already includes Jcond_b, Jconv_b, Jgrav_b, Jmix_b)."""

    def __attrs_post_init__(self):
        """Resolve deprecated tolerance aliases.

        Two deprecated fields are accepted as aliases for
        ``interior_energetics.rtol``: ``num_tolerance`` (top-level)
        and ``[interior_energetics.spider].tolerance_rel`` (per-solver).

        The resolution rules are:

        - If only the alias is set, its value is copied to ``rtol``
          and a ``DeprecationWarning`` is emitted.
        - If both are set to the same value, the alias is silently
          ignored (the user is in a clean state).
        - If both are set to DISTINCT values, ``ValueError`` is raised
          because we cannot guess which one the user meant.

        "Set" is detected via a sentinel default, so an explicit value
        equal to the resolved default still counts as set and is not
        overridden by an alias.

        All aliases will be removed in a future release. The Aragog cross-field
        checks run last: the top_cell_dt_rel_dT pair (again, for an aragog section
        changed after its own construction), top_cell_dt_limit against
        surface_bc_mode = 'grey_body', the solid rheology against the module, and the
        sub-grid lid.
        """
        # Whether each field was supplied is tracked via the sentinel
        # default, not by value-comparison against the resolved default.
        num_tol_set = self.num_tolerance != _TOL_UNSET
        rtol_set = self.rtol != _TOL_UNSET

        # --- num_tolerance (top-level) -> rtol ---
        if num_tol_set and rtol_set and self.num_tolerance != self.rtol:
            raise ValueError(
                'interior_energetics.num_tolerance and .rtol are both '
                'set to distinct values '
                f'(num_tolerance={self.num_tolerance}, rtol={self.rtol}). '
                'num_tolerance is deprecated; set rtol only.'
            )
        if num_tol_set and not rtol_set:
            warnings.warn(
                'interior_energetics.num_tolerance is deprecated; use '
                'interior_energetics.rtol instead. The value is copied to '
                'rtol. This alias will be removed in a future release.',
                DeprecationWarning,
                stacklevel=2,
            )
            object.__setattr__(self, 'rtol', float(self.num_tolerance))
            rtol_set = True

        # --- spider.tolerance_rel -> rtol ---
        spider_tol = float(self.spider.tolerance_rel)
        if spider_tol > 0:
            if rtol_set and spider_tol != self.rtol:
                raise ValueError(
                    'interior_energetics.spider.tolerance_rel is a '
                    'deprecated alias for interior_energetics.rtol, but '
                    f'both are set to distinct values ({spider_tol} vs '
                    f'{self.rtol}). Remove the [interior_energetics.spider] '
                    'section and set rtol at the top level.'
                )
            # Only warn and copy when the alias actually changes rtol;
            # an alias equal to an explicit rtol is a silent no-op.
            if not (rtol_set and spider_tol == self.rtol):
                warnings.warn(
                    'interior_energetics.spider.tolerance_rel is deprecated; '
                    'use interior_energetics.rtol at the top level instead. '
                    'The value is copied to rtol. This alias will be removed '
                    'in a future release.',
                    DeprecationWarning,
                    stacklevel=2,
                )
            object.__setattr__(self, 'rtol', spider_tol)
            rtol_set = True

        # Resolve the sentinel to the real default if nothing set rtol.
        if not rtol_set:
            object.__setattr__(self, 'rtol', default_rtol(self.module))

        _check_top_cell_dt_rel_dT_pair(self.aragog)
        _check_aragog_top_cell_dt_limit_surface_bc(self)
        _check_aragog_rheology_module(self)
        _check_aragog_lid(self)
        _check_aragog_mixing_length(self)


# Thematic grouping for the generated configuration reference. Each entry is
# ``(heading, qualifier, option names)``; a heading of ``None`` renders the
# section's opening table with no heading of its own. Order here is the order
# on the page, and is independent of the order the fields are declared in.
DOC_GROUPS = {
    'Interior': (
        (
            None,
            None,
            (
                'module',
                'num_levels',
                'rtol',
                'num_tolerance',
                'atol',
                'flux_guess',
                'surface_bc_mode',
                'surface_flux_law',
            ),
        ),
        (
            'Transport physics',
            None,
            (
                'trans_conduction',
                'trans_convection',
                'trans_grav_sep',
                'trans_mixing',
            ),
        ),
        (
            'Heating',
            None,
            (
                'heat_tidal',
                'heat_radiogenic',
                'radio_tref',
                'radio_Al',
                'radio_Al26_abund',
                'radio_Fe',
                'radio_Fe60_abund',
                'radio_K',
                'radio_K40_abund',
                'radio_U',
                'radio_U235_abund',
                'radio_U238_abund',
                'radio_Th',
                'radio_Th232_abund',
            ),
        ),
        (
            'Rheology and convection',
            None,
            (
                'rfront_loc',
                'rfront_wid',
                'grain_size',
                'rheology_elastic_prf',
                'mixing_length',
                'kappah_floor',
            ),
        ),
        (
            'Coupling limits',
            None,
            (
                'tmagma_atol',
                'tmagma_rtol',
                'tmagma_tides_step',
            ),
        ),
        (
            'Ultra-thin boundary layer',
            None,
            (
                'param_utbl',
                'param_utbl_const',
            ),
        ),
        (
            'Hydrostatic EOS (Adams-Williamson)',
            None,
            (
                'adams_williamson_rhos',
                'adams_williamson_beta',
                'adiabatic_bulk_modulus',
            ),
        ),
        (
            'Phase material properties',
            None,
            (
                'melt_viscosity',
                'melt_log10visc',
                'solid_log10visc',
                'melt_cond',
                'solid_cond',
                'eddy_diffusivity_thermal',
                'eddy_diffusivity_chemical',
                'latent_heat_of_fusion',
                'phase_transition_width',
            ),
        ),
        (
            'Core thermal model',
            None,
            ('core_tfac_avg',),
        ),
        (
            'Diagnostics',
            None,
            ('write_flux_diagnostics',),
        ),
        (
            'Constant-properties mode',
            None,
            (
                'const_properties',
                'const_rho',
                'const_Cp',
                'const_alpha',
                'const_cond',
                'const_log10visc',
                'const_T_ref',
                'const_S_ref',
            ),
        ),
    ),
}
