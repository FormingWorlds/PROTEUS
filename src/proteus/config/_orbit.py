from __future__ import annotations

from typing import Literal, Union

from attrs import define, field
from attrs.validators import ge, gt, in_, le, lt, optional

from ._converters import none_if_none


def phi_tide_validator(instance, attribute, value):
    # direction of inequality
    if (value[0] not in ('<', '>')) or (len(value) < 2):
        raise ValueError(f"Phi_tide must be an inequality (e.g. '<0.3') got {value}")

    # value of inequality
    try:
        number = float(value[1:])
    except ValueError:
        raise ValueError(f'Phi_tide must contain a number (e.g. "<0.3"), got {value}')
    if (number < 0.0) or (number > 1.0):
        raise ValueError(f'Phi_tide value must be between 0 and 1, got {number}')


@define
class Dummy:
    """Dummy tidal heating module.

    Uses a fixed tidal heating power density and love number.

    Attributes
    ----------
    H_tide: float
        Fixed global heating rate from tides [W kg-1].
    Phi_tide: str
        Inequality which, if locally true, determines in which regions tides are applied.
    Imk2: float
        Imaginary part of k2 Love number, which is usually negative.
    """

    H_tide: float = field(default=0.0, validator=ge(0.0))
    Phi_tide: str = field(default='<0.3', validator=phi_tide_validator)
    Imk2: float = field(default=0.0, validator=le(0.0))


@define
class Lovepy:
    """Lovepy tides module.

    Attributes
    ----------
    visc_thresh: float
        Minimum viscosity required for heating [Pa s].
    ncalc: int
        Number of interpoltaed interior levels to use for solving tidal heating rates.
    """

    visc_thresh: float = field(default=1e9, validator=gt(0))
    ncalc: int = field(default=1000, validator=gt(100))


@define
class ObliquaSolid:
    """Solid-tide configuration for Obliqua tides.

    Attributes
    ----------
    ncalc: int
        Number of interpolated interior levels to use for solving tidal heating rates (shooting method).
    dr_min: float
        Minimum radial grid spacing [m] (Henyey/relaxation method).
    dr_max: float
        Maximum radial grid spacing [m] (Henyey/relaxation method).
    core: str
        Core solution vector ("liquid", "solid", "inertial-liquid", or "inertial").
    core_props: str
        Core properties to use ("core" or "mantle").
    inertial_terms: bool
        Whether to include inertial terms in the solid-tide solution.
    porosity_thresh: float
        Porosity threshold, hard cutoff below which melt fraction is set to zero [dimensionless]. Below it the permeability is zero and the bulk viscosity is (4/3) eta / 1e-15, so the layer does not compact.
    """

    ncalc: int = field(default=1000, validator=gt(100))
    dr_min: int = field(default=300, validator=gt(0))
    dr_max: int = field(default=3000, validator=gt(0))
    core: str = field(
        default='liquid', validator=in_(('liquid', 'solid', 'inertial-liquid', 'inertial'))
    )
    core_props: str = field(default='core', validator=in_(('core', 'mantle')))
    inertial_terms: bool = field(default=True)
    porosity_thresh: float = field(default=3e-2, validator=gt(0))


@define
class ObliquaMushy:
    """Mushy-tide configuration for Obliqua tides.

    Attributes
    ----------
    b_width: float
        Scale width of the bottom heating decay profile [dimensionless].
    t_width: float
        Scale width of the top heating decay profile [dimensionless].
    """

    b_width: float = field(default=5e-1, validator=gt(0))
    t_width: float = field(default=3e-2, validator=gt(0))


@define
class ObliquaFluid:
    """Fluid-tide configuration for Obliqua tides.

    Attributes
    ----------
    sigma_R: float
        Rayleigh drag in the fluid-mush/solid boundary layers [1/s].
    sigma_R_factor: float
        Rayleigh drag in the pure fluid as a fraction of the interface [dimensionless].
    sigma_R_prf: str
        Radial heating distribution profile [dimensionless].
    H_R: float
        Scale height to be used by heating profile [m].
    efficiency: float
        Rayleigh drag efficiency at core interface [dimensionless].
    visc_fluid: float
        Viscosity below which a layer is fluid [Pa s]. Read by "fluid1d-relax", which is not available yet.
    n_sub: int
        Number of sub-layers per interior layer so that the fluid interface moves
        continuously instead of by whole layers [dimensionless]. Read by "fluid1d-relax", which is not available yet.
    """

    sigma_R: float = field(default=1e-3, validator=gt(0))
    sigma_R_factor: float = field(default=0.5, validator=gt(0))
    sigma_R_prf: str = field(
        default='exp',
        validator=in_(('uniform', 'exp', 'linear', 'quadratic', 'dynamic', 'dynamic_interp')),
    )
    H_R: float = field(default=1e4, validator=gt(0))
    efficiency: float = field(default=0.3, validator=gt(0))
    visc_fluid: float = field(default=1e8, validator=gt(0))
    n_sub: int = field(default=10, validator=ge(1))


# Obliqua solvers that treat the mush as a solid and a melt phase: they read the drained
# and melt bulk moduli, the porosity and the permeability of the interior
OBLIQUA_TWO_PHASE_SOLVERS = ('solid1d-mush', 'solid1d-mush-relax', 'fluid1d-relax')


def obliqua_indices(instance, attribute, value):
    """Use non-empty lists of distinct integers for ``orbit.obliqua.n`` (degrees of at least 2)
    and ``orbit.obliqua.m`` (orders from 0 to the largest degree, inclusive).
    """
    # On assignment attrs validates the proposed list before it replaces the stored one.
    n = value if attribute.name == 'n' else instance.n
    m = value if attribute.name == 'm' else instance.m
    for name, indices, minimum in (('n', n, 2), ('m', m, 0)):
        if (
            not isinstance(indices, list)
            or not indices
            or any(type(i) is not int or i < minimum for i in indices)
        ):
            raise ValueError(
                f'orbit.obliqua.{name} = {indices!r} must be a non-empty list of '
                f'distinct integers >= {minimum}'
            )
        # A repeat counts the same tidal work twice in the adaptive spectrum.
        seen = set()
        for i in indices:
            if i in seen:
                raise ValueError(
                    f'orbit.obliqua.{name} = {indices!r} contains repeated {i}. '
                    'Use each integer only once.'
                )
            seen.add(i)
    if max(m) > max(n):
        raise ValueError(
            f'orbit.obliqua.m = {m!r} must contain orders <= {max(n)} '
            f'for orbit.obliqua.n = {n!r}'
        )


@define
class Obliqua:
    """Obliqua tides module.

    Attributes
    ----------
    store_3D : bool
        Whether to store 3D information for solid tides.
    enforce_ec : bool
        Whether to enforce energy conservation between Lovenumbers and heating profile.
    optimize_scales : bool
        Whether to optimize the non-dimensional scaling parameters for solid tides.
    solid_shell : bool
        Whether to insert an infinitesimal solid shell around the core.
    cap_LN : bool
        Whether to clamp each mode's Love number to a fixed multiple of the
        classical fluid limit for its degree.
    min_frac : float
        Minimal segment radius fraction before smoothing.
    visc_lus : float
        Liquidus viscosity [Pa s].
    visc_sus : float
        Solidus viscosity [Pa s].
    n : list of int
        Power of the radial factor (r/a)^n.
    m : list of int
        Tidal harmonic (m=2 semidiurnal, m=1 diurnal).
    k_min : int
        Lowest harmonic index k of the response. With "none", Obliqua selects it; an
        integer replaces that choice and can narrow the range. PROTEUS requests the range
        itself above eccentricity 0.9 for ``sp1d``, ``ps1d`` and ``ps1d_evec``, and near
        evection if ``evection_padding_factor`` > 0; there an integer can only widen it.
        These three models stop if k leaves the range -1432 to 1432. ``sp0d`` ignores this key.
    k_max : int
        Highest harmonic index k of the response. With "none", Obliqua selects it; an
        integer replaces that choice and can narrow the range. PROTEUS requests the range
        itself above eccentricity 0.9 for ``sp1d``, ``ps1d`` and ``ps1d_evec``, and near
        evection if ``evection_padding_factor`` > 0; there an integer can only widen it.
        These three models stop if k leaves the range -1432 to 1432. ``sp0d`` ignores this key.
    evection_padding_factor : float
        Safety multiplier on the linear look-ahead eccentricity padding
        applied to Obliqua's own adaptive k-range selection.
    material_mu : str
        Rheology model for complex shear modulus ("andrade" or "maxwell").
    material_k : str
        Rheology model for complex bulk modulus ("andrade" or "maxwell").
    alpha : float
        Andrade power-law exponent.
    verbosity : int
        Logging verbosity level (0=silent, 1=info, 2=debug).
    module_solid : str
        Solid-tide module to use ("none", "solid0d", "solid1d", "solid1d-relax", "solid1d-mush", "solid1d-mush-relax", "solid1d-equil-relax"). The two-phase "solid1d-mush" and "solid1d-mush-relax" are not available yet.
    module_mushy : str
        Mushy-tide module to use ("none", "interp").
    module_fluid : str
        Fluid-tide module to use ("none", "fluid0d", "fluid1d", "fluid1d-relax"). The two-phase "fluid1d-relax" is not available yet.
    solid : ObliquaSolid
        Solid-tide configuration.
    mushy : ObliquaMushy
        Mushy-tide configuration.
    fluid : ObliquaFluid
        Fluid-tide configuration.
    """

    # global configuration
    store_3D: bool = field(default=False)
    enforce_ec: bool = field(default=True)
    optimize_scales: bool = field(default=False)
    solid_shell: bool = field(default=True)
    cap_LN: bool = field(default=False)

    min_frac: float = field(default=0.02, validator=gt(0))

    visc_lus: float = field(default=5e5, validator=gt(0))
    visc_sus: float = field(default=5e5, validator=gt(0))

    n: list = field(factory=lambda: [2], validator=obliqua_indices)
    m: list = field(factory=lambda: [0, 2], validator=obliqua_indices)

    k_min: Union[int, Literal['none']] = field(default='none')
    k_max: Union[int, Literal['none']] = field(default='none')
    evection_padding_factor: float = field(default=2.0, validator=ge(0))

    material_mu: str = field(
        default='andrade', validator=in_(('andrade', 'maxwell', 'elastic'))
    )
    material_k: str = field(default='andrade', validator=in_(('andrade', 'maxwell', 'elastic')))
    alpha: float = field(default=0.3, validator=gt(0))

    verbosity: int = field(default=1, validator=in_((0, 1, 2)))

    # module selection
    module_solid: str = field(
        default='solid0d',
        validator=in_(
            (
                'none',
                'solid0d',
                'solid1d',
                'solid1d-relax',
                'solid1d-mush',
                'solid1d-mush-relax',
                'solid1d-equil-relax',
            )
        ),
    )
    module_mushy: str = field(default='none', validator=in_(('none', 'interp')))
    module_fluid: str = field(
        default='fluid0d', validator=in_(('none', 'fluid0d', 'fluid1d', 'fluid1d-relax'))
    )

    # submodules
    solid: ObliquaSolid = field(factory=ObliquaSolid)
    mushy: ObliquaMushy = field(factory=ObliquaMushy)
    fluid: ObliquaFluid = field(factory=ObliquaFluid)


def ax_valid(instance, attribute, value):
    if value is None:
        return

    if float(value) <= 0:
        raise ValueError(f'Initial axial period must be >0 hours, got {value}')


@define
class Parameterized:
    """Parameterized orbital migration module.

    The track starts from ``orbit.semimajoraxis`` and ``orbit.eccentricity``,
    which seed the orbit at the initial condition as for every other model.

    Attributes
    ----------
    migration: str
        Type of orbital migration to apply.
    sma_final: float | None
        Final semi-major axis [AU].
    time_migration: float
        Time at which migration begins [yr].
    tau_migration: float
        Timescale of migration, used by the sigmoid and high_ecc laws [yr].
    """

    sma_final = field(default=None, validator=optional(gt(0)), converter=none_if_none)

    migration: str = field(
        default='none', validator=in_(('none', 'instant', 'sigmoid', 'high_ecc'))
    )
    time_migration: float = field(default=1e6, validator=gt(1))
    tau_migration: float = field(default=1e9, validator=gt(0))

    def __attrs_post_init__(self):
        if self.migration != 'none' and self.sma_final is None:
            raise ValueError(
                f'orbit.parameterized.migration = {self.migration!r} requires sma_final'
            )


@define
class Satellite:
    """Satellite orbit configuration for planet-satellite systems.

    Attributes
    ----------
    include_satellite: bool
        Whether to model a satellite orbiting the planet.
    mass_sat: float
        Satellite mass [M_earth].
    radius_sat: float
        Satellite radius [R_earth].
    axial_period_sat: float | None
        Satellite initial day length [hours], will use orbital period if value is None.
    semimajoraxis_sat: float
        Satellite initial semi-major axis [R_earth].
    eccentricity_sat: float
        Satellite initial orbital eccentricity [dimensionless].
    evection_angle: float
        Satellite evection angle [deg].
    c_factor_sat: float
        Satellite tidal dissipation factor (<= 0.4) [dimensionless].
    love_number_sat: str | None
        Satellite love number spectrum, provide absolute path to netCDF file containing forcing
        frequencies and complex Lovenumbers, and corresponding tidal degree in nmk format.
    """

    # Satellite orbit
    include_satellite: bool = field(default=False)
    mass_sat: float = field(default=0.012, validator=gt(0))
    radius_sat: float = field(default=0.273, validator=gt(0))
    axial_period_sat = field(default=None, validator=ax_valid, converter=none_if_none)
    semimajoraxis_sat: float = field(default=3.5, validator=gt(0))
    eccentricity_sat: float = field(default=0.0, validator=ge(0))
    evection_angle: float = field(default=0.0, validator=ge(0))
    c_factor_sat: float = field(
        default=0.4,
        validator=(
            gt(0),
            le(0.4),
        ),
    )
    love_number_sat: str | None = field(default=None, converter=none_if_none)


@define
class OrbitSolver:
    """Shared numerical-solver settings for the orbital-evolution ODE models.

    Used by both the star-planet models (sp0d, sp1d) and the
    planet-satellite models (ps0d, ps1d, ps1d_evec): a single set of
    tolerances and adaptive-substep-controller knobs, since only one of
    the two model families is ever active in a given run (star-planet
    evolution and a satellite are mutually exclusive; see
    `satellite_evolve`).

    Attributes
    ----------
    method: str
        scipy.integrate.solve_ivp integration method.
    rtol: float
        Relative tolerance passed to solve_ivp.
    atol: float
        Absolute tolerance passed to solve_ivp.
    dt0_yr: float
        Initial adaptive-substep size [yr].
    dt_max_yr: float
        Maximum adaptive-substep size [yr].
    growth: float
        Substep growth factor applied after an accepted step.
    shrink: float
        Substep shrink factor applied after a rejected step.
    max_rel_da: float
        Maximum tolerated relative change in semi-major axis per substep.
    max_rel_de: float
        Maximum tolerated relative change in eccentricity per substep.
    max_rel_dOmega: float
        Maximum tolerated relative change in a spin rate per substep.
    de_floor: float
        Floor on the eccentricity-change-ratio denominator, so a small
        starting eccentricity does not make the ratio spuriously huge.
    max_substeps: int
        Maximum number of substeps attempted per call.
    resonance_margin_enter: float
        Evection-band entry margin (ps1d_evec only).
    resonance_margin_exit: float
        Evection-band exit margin (ps1d_evec only).
    resonance_margin_approach: float
        Wider, purely-diagnostic margin used to set a pre-emptive signal
        that the system is closing in on the band before the tighter
        ``resonance_margin_enter`` would declare capture.
    fine_csv_target_rel_dt: float
        Target storage-clock spacing for out-of-band fine samples, as a
        fraction of the requested call duration (ps1d_evec only).
    """

    method: str = field(
        default='Radau',
        validator=in_(('RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA')),
    )
    rtol: float = field(default=1e-6, validator=gt(0))
    atol: float = field(default=1e-9, validator=gt(0))

    dt0_yr: float = field(default=1e-4, validator=gt(0))
    dt_max_yr: float = field(default=2000.0, validator=gt(0))
    growth: float = field(default=1.15, validator=gt(1.0))
    shrink: float = field(default=0.35, validator=(gt(0), lt(1)))

    max_rel_da: float = field(default=0.01, validator=gt(0))
    max_rel_de: float = field(default=0.01, validator=gt(0))
    max_rel_dOmega: float = field(default=0.02, validator=gt(0))
    de_floor: float = field(default=0.05, validator=gt(0))
    max_substeps: int = field(default=10_000_000, validator=gt(0))

    resonance_margin_enter: float = field(default=0.10, validator=gt(0))
    resonance_margin_exit: float = field(default=0.50, validator=gt(0))
    resonance_margin_approach: float = field(default=0.30, validator=gt(0))
    fine_csv_target_rel_dt: float = field(default=0.01, validator=gt(0))


@define
class Orbit:
    """Planetary and satellite orbital parameters.

    Includes initial conditions, and options for enabling dynamical evolution.

    Attributes
    ----------
    semimajoraxis: float
        Initial semi-major axis of the planet's orbit [AU].
    eccentricity: float
        Initial Eccentricity of the planet's orbit.
    instellation_method: str
        Whether to use the semi-major axis ('distance') or instellation flux ('inst') to define the planet's initial orbit. With 'inst' the semi-major axis follows the flux at every step, so a giant impact's semi-major axis change is not applied; its eccentricity change is.
    instellationflux: float
        Instellation flux initially received by the planet in Earth units.

    zenith_angle: float
        Characteristic angle of incoming stellar radiation, relative to the zenith [deg].
    s0_factor: float
        Scale factor applies to incoming stellar radiation to represent planetary rotation.

    star_planet_model: str | None
        Select star-planet orbit module to use. Choices: 'none', 'sp0d', 'sp1d', 'parameterized'.
    axial_period: float | None
        Planet initial day length [hours], will use orbital period if value is None. Must be None for sp0d and parameterized, which keep the spin locked to the orbit.

    satellite: Satellite
        Satellite and orbit configuration for planet-satellite systems.

    planet_satellite_model: str | None
        Select planet-satellite orbit module to use. Choices: 'none', 'ps0d', 'ps1d', 'ps1d_evec'.

    solver: OrbitSolver
        Shared ODE-solver and adaptive-substep-controller settings for the
        star-planet and planet-satellite orbital-evolution models.

    parameterized: Parameterized
        Prescribed orbital-migration track, used when
        star_planet_model = 'parameterized'.

    perturber: str | None
        Select perturber to induce tides on the planet. Options: 'none', 'star', 'satellite'.

    module: str | None
        Select tides module to use. Choices: 'none', 'dummy', 'lovepy', 'obliqua'.

    dummy: Dummy
        Dummy tidal heating module configuration.
    lovepy: Lovepy
        Lovepy tidal heating module configuration.
    obliqua: Obliqua
        Obliqua tidal heating module configuration.
    """

    # Planet initial orbital parameter
    semimajoraxis: float = field(default=1.0, validator=gt(0))
    eccentricity: float = field(
        default=0.0,
        validator=(
            ge(0),
            lt(1),
        ),
    )
    instellation_method: str = field(default='distance', validator=in_(('distance', 'inst')))
    instellationflux: float = field(default=1.0, validator=gt(0))

    # Climate parameters set by rotation of planet
    zenith_angle: float = field(
        default=48.19,
        validator=(
            ge(0),
            lt(90),
        ),
    )
    s0_factor: float = field(default=0.375, validator=gt(0))

    # Orbital model to use for star-planet orbit evolution based on tides
    star_planet_model: str | None = field(
        default='none',
        validator=in_((None, 'none', 'sp0d', 'sp1d', 'parameterized')),
        converter=none_if_none,
    )
    # Initial day length for planet [hours]
    # If none, assume 1:1 spin orbit synchronization and use orbital period as day length
    axial_period = field(default=None, validator=ax_valid, converter=none_if_none)

    # Satellite orbit configuration
    satellite: Satellite = field(factory=Satellite)

    # Orbital model to use for planet-satellite orbit evolution based on tides
    planet_satellite_model: str | None = field(
        default='none',
        validator=in_((None, 'none', 'ps0d', 'ps1d', 'ps1d_evec')),
        converter=none_if_none,
    )

    # Shared ODE-solver and adaptive-substep-controller settings
    solver: OrbitSolver = field(factory=OrbitSolver)

    # Parameterized orbital migration
    parameterized: Parameterized = field(factory=Parameterized)

    # Perturber to induce tides on the planet. Options: 'none', 'star', 'satellite'.
    perturber: str | None = field(
        default=None, validator=in_((None, 'none', 'star', 'satellite')), converter=none_if_none
    )

    # Tidal heating modules
    module: str | None = field(
        default='none',
        validator=in_((None, 'dummy', 'lovepy', 'obliqua')),
        converter=none_if_none,
    )

    dummy: Dummy = field(factory=Dummy)
    lovepy: Lovepy = field(factory=Lovepy)
    obliqua: Obliqua = field(factory=Obliqua)
