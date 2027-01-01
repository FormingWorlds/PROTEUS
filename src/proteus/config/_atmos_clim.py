from __future__ import annotations

import logging
import math
import os
import sys
from typing import Literal, Union

from attrs import define, field, fields
from attrs.validators import ge, gt, in_, le

from proteus.utils.constants import R_earth

from ._converters import lowercase, none_if_none
from ._interior import _finite_number, _number_as_float
from ._outgas import _finite_nonnegative, _finite_positive

log = logging.getLogger('fwl.' + __name__)

KSTOP_RANGE = (1e-8, 1e8)  # mixing coefficients above 0 that AGNI accepts [m2/s]


def warn_if_dummy(instance, attribute, value):
    """Reject enabling this option when the dummy atmos_clim module is selected."""
    if (instance.module == 'dummy') and value:
        raise ValueError(f'Dummy atmos_clim module is incompatible with {attribute.name}=True')


def valid_rayleigh(instance, attribute, value):
    """Reject Rayleigh scattering with the dummy module or AGNI in grey-gas mode."""
    if not value:
        return

    if instance.module == 'dummy':
        raise ValueError('Dummy atmos_clim is incompatible with Rayleigh scattering')

    if instance.module == 'agni' and (str(instance.agni.spectral_file).lower() == 'greygas'):
        raise ValueError('AGNI grey gas is incompatible with Rayleigh scattering')


def valid_continua(instance, attribute, value):
    """Refuse `continua = false` with JANUS, which always includes the continuum."""
    if not value and instance.module == 'janus':
        raise ValueError(
            'JANUS always includes the gas continuum. Remove `continua = false`, or use '
            "module = 'agni' for a comparison without it."
        )


def valid_aerosols_enabled(instance, attribute, value):
    """Aerosol scattering needs band-resolved RT.

    Reuses the dummy guard from ``warn_if_dummy`` and rejects the
    AGNI grey-gas combination: grey gas has no spectral bands, so a
    Mie-scattering aerosol library is either silently ignored or
    crashes on the Julia side. The check fires only when aerosols
    are enabled (``value is True``).
    """
    if not value:
        return

    if instance.module == 'dummy':
        raise ValueError(f'Dummy atmos_clim module is incompatible with {attribute.name}=True')

    if instance.module == 'agni' and (str(instance.agni.spectral_file).lower() == 'greygas'):
        raise ValueError(
            'AGNI grey gas is incompatible with aerosols (band-resolved Mie '
            'scattering requires a real spectral file)'
        )


def valid_p_obs(instance, attribute, value):
    """p_obs is either a positive pressure [bar], or None ('none' in the
    config file), which lets AGNI determine the photosphere self-consistently
    from optical depth instead. The latter is only meaningful for AGNI.
    """
    if value is None:
        if instance.module != 'agni':
            raise ValueError("`p_obs='none'` requires atmos_clim.module='agni'")
        return

    if value <= 0:
        raise ValueError('`p_obs` must be > 0')


def valid_surface_skin(instance, attribute, value):
    """surface_d and surface_k are each a positive number, or both 'saturation'; surface_d
    can also be 'convection'.

    'saturation' derives the skin from the saturated condensate layers and needs
    `surf_state = 'skin'`, which then falls back to 'fixed' while no layer has formed.
    'convection' derives the thickness from the heat flux of the magma ocean. It needs
    `surf_state = 'skin'`, a finite number for `surface_k`, and an atmosphere that solves
    the balance of the skin, so not the dummy with `fixed_flux > 0`.
    """
    name = attribute.name
    if name == 'surface_d' and value == 'convection':
        if instance.surf_state != 'skin':
            raise ValueError("`surface_d='convection'` requires `surf_state='skin'`")
        _finite_positive(instance, fields(AtmosClim).surface_k, instance.surface_k)
        if instance.module == 'dummy' and instance.dummy.fixed_flux > 0:
            raise ValueError("`surface_d='convection'` requires `dummy.fixed_flux = 0`")
        return
    if value == 'saturation':
        other = 'surface_k' if name == 'surface_d' else 'surface_d'
        if getattr(instance, other) != 'saturation':
            raise ValueError(f"`{name}='saturation'` requires `{other}='saturation'`")
        if instance.surf_state != 'skin':
            raise ValueError(f"`{name}='saturation'` requires `surf_state='skin'`")
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        derived = "'convection' or 'saturation'" if name == 'surface_d' else "'saturation'"
        raise ValueError(f'`{name}` must be a positive number or {derived}, got {value!r}')


def surf_state_to_int(surf_state: str) -> int:
    """Return the AGNI integer surface boundary condition for a surface state."""
    match surf_state:
        case 'fixed':
            return 1
        case 'skin':
            return 2
        case _:
            raise ValueError(f"Invalid surf_state for AGNI: '{surf_state}'")


def check_overlap(instance, attribute, value):
    _overlaps = ('ro', 'ee', 'rorr')
    if value not in _overlaps:
        raise ValueError('Overlap type must be one of ' + str(_overlaps))


def valid_surf_level_density(instance, attribute, value):
    """surf_level_density is a finite number from 1 to 20, and 1 with JANUS or the dummy module."""
    _finite_number(instance, attribute, value)
    if not 1 <= value <= 20:
        raise ValueError(f'`{attribute.name}` must be from 1 to 20, got {value}')
    if value != 1 and instance.module != 'agni':
        raise ValueError(
            f"`{attribute.name} = {value}` needs module = 'agni'; '{instance.module}' has no "
            'such setting. Remove it.'
        )


def _check_agni_pressure_grid(top: float, levels: int, limit: float, density: float = 1.0):
    """Check that the AGNI grid fits between p_top and psurf_thresh.

    Parameters
    ----------
    top : float
        ``p_top``, pressure at the top of the grid [bar]
    levels : int
        ``num_levels``, number of layers
    limit : float
        ``agni.psurf_thresh``, lowest surface pressure of a full column [bar]
    density : float
        ``surf_level_density``, density of the levels at the surface relative to the top

    Raises
    ------
    ValueError
        If ``p_top``, ``num_levels`` or ``agni.psurf_thresh`` is invalid or the grid does not
        fit.
    """
    # AGNI places the first centre 0.1 of a log step below the top. Each centre
    # and its adjacent edges need a pressure ratio of at least 1.0001.
    if not math.isfinite(top) or top <= 0 or levels < 15:
        raise ValueError('AGNI needs a finite positive p_top and at least 15 levels')
    if limit <= 0:
        raise ValueError(f'AGNI needs agni.psurf_thresh above 0 bar and p_top, got {limit:g}')
    # A layer at the surface can be thinner than the mean one by the density.
    log_top, log_gap = math.log10(top), density * math.log10(1.0001)
    # generate_pgrid! compresses the bottom two cells in log10(P / Pa).
    span = 10 * log_gap * (levels - 2) / (1 - 0.4 / (levels - 1))
    min_from_first_centre = (log_top + 5 + span) / 0.9999 - 5
    min_from_spacing = log_top + 2 * levels * log_gap
    minimum = max(min_from_first_centre, min_from_spacing)
    if minimum > math.log10(sys.float_info.max) - 5:
        raise ValueError(
            'AGNI pressure grid exceeds the range in Pa. Lower p_top, num_levels or '
            'surf_level_density.'
        )
    if math.log10(limit) < minimum:
        raise ValueError(
            'Must set `p_top` to be less than `agni.psurf_thresh`. '
            f'For p_top = {top:g} bar, {levels} levels and surf_level_density = {density:g}, '
            f'{limit:g} bar leaves too little room for the pressure grid. Lower p_top, '
            'num_levels or surf_level_density, or set agni.psurf_thresh above '
            f'{10**minimum * (1 + 1e-7):.8g} bar.'  # rounded up, so the check accepts it
        )


def valid_agni(instance, attribute, value):
    """Validate AGNI settings: pressure ordering, surface-state support, rainout, spectral file."""
    if instance.module != 'agni':
        return

    # attrs checks this field after `agni`, but the grid needs it here
    density = instance.surf_level_density
    valid_surf_level_density(instance, fields(AtmosClim).surf_level_density, density)
    _check_agni_pressure_grid(
        instance.p_top, instance.num_levels, instance.agni.psurf_thresh, density
    )

    # ensure p_obs is greater than p_top
    if instance.p_obs is not None and instance.p_top > instance.p_obs:
        raise ValueError('Must set `p_top` to be less than `p_obs`')

    # agni does not support mixed_layer surface state
    if instance.surf_state == 'mixed_layer':
        raise ValueError(
            "AGNI does not support `surf_state='mixed_layer'`. Use 'fixed' or 'skin'."
        )

    # agni must solve_energy=true if surf_state=skin
    if (not instance.agni.solve_energy) and (instance.surf_state == 'skin'):
        raise ValueError("Must set `agni.solve_energy=true` if using `surf_state='skin'`")

    if instance.agni.latent_heat and not instance.agni.rainout:
        raise ValueError(
            '`atmos_clim.agni`: Must set `rainout=true` if setting `latent_heat=true`'
        )

    if instance.agni.helium_table and not instance.agni.real_gas:
        raise ValueError(
            '`atmos_clim.agni`: Must set `real_gas=true` if setting `helium_table=true`'
        )

    # set spectral files?
    if instance.agni.spectral_file is not None:
        if instance.agni.spectral_file.lower() == 'greygas':
            # grey gas: no SOCRATES spectral file needed
            pass
        elif not os.path.isfile(instance.agni.spectral_file):
            raise FileNotFoundError(
                f'AGNI spectral file not found at specified path: {instance.agni.spectral_file}'
            )
    else:
        # provided by group and bands at parent level
        if not instance.spectral_group:
            raise ValueError('Must set atmos_clim.spectral_group')
        if not instance.spectral_bands:
            raise ValueError('Must set atmos_clim.spectral_bands')

    # AGNI loads every opacity with equilibrium chemistry, which can add any gas
    if instance.agni.chemistry == 'eq' and not instance.agni.load_all_opacities:
        log.warning(
            'atmos_clim.agni.load_all_opacities = false has no effect with chemistry = "eq"'
        )

    # fastchem installed?
    if instance.agni.chemistry == 'eq':
        FC_DIR = os.environ.get('FC_DIR')
        if FC_DIR:
            if not os.path.isdir(FC_DIR):
                raise FileNotFoundError(f'Fastchem not found at FC_DIR={FC_DIR}')
        else:
            raise EnvironmentError(
                'Chemistry is enabled but environment variable `FC_DIR` is not set'
            )


def valid_moist_convection(instance, attribute, value):
    """AGNI combines `convection_moist = true` only with `convection = true`, `rainout = true`,
    `latent_heat = false` and `mlt_criterion = "s"`, and `convection_kstop` only with
    `convection_moist = true`."""
    if instance.module != 'agni':
        return
    if not instance.agni.convection_moist:
        if instance.agni.convection_kstop is not None:
            raise ValueError(
                '`atmos_clim.agni.convection_kstop` requires `convection_moist = true`'
            )
        return
    needs = {
        'convection = true': instance.agni.convection,
        'rainout = true': instance.agni.rainout,
        'latent_heat = false': not instance.agni.latent_heat,
        'mlt_criterion = "s"': instance.agni.mlt_criterion == 's',
    }
    missing = [option for option, met in needs.items() if not met]
    if missing:
        raise ValueError(
            f'`atmos_clim.agni.convection_moist = true` requires {" and ".join(missing)}'
        )


def _moist_convection_valid(instance, attribute, value):
    """`convection_moist` is true or false."""
    if type(value) is not bool:
        raise ValueError(
            f'`atmos_clim.agni.convection_moist` must be true or false, got {value!r}'
        )


def _kstop_valid(instance, attribute, value):
    """`convection_kstop` is 'none' or a number from 1e-8 to 1e8 m2/s. Zero is refused."""
    if value is None:
        return
    low, high = KSTOP_RANGE
    if type(value) is float and value == 0:
        raise ValueError(
            '`atmos_clim.agni.convection_kstop = 0` leaves layers without any heat transport but '
            'radiation, and some atmospheres then have no steady state. Use a weak mixing such as '
            '0.03 m2/s, or "none" for convection that never stops.'
        )
    if type(value) is not float or not low <= value <= high:
        raise ValueError(
            f'`atmos_clim.agni.convection_kstop` must be "none" or a number from {low:g} to '
            f'{high:g} m2/s, got {value!r}'
        )


@define
class Agni:
    """AGNI atmosphere module (AGNI-specific parameters only).

    Grid, spectral, and pressure parameters are shared with JANUS
    and live on the parent AtmosClim class.

    Attributes
    ----------
    verbosity: int
        Logging and output verbosity for agni (0:none, 1:info, 2:debug).
    surf_material: str
        Surface scattering material: the file name of a Hammond et al. (2024)[^cite-hammond2024] spectrum (Zenodo record 15880455), e.g. 'lunarmarebasalt.dat', or 'greybody' to use surf_greyalbedo.
    chemistry: str | None
        Atmospheric chemistry treatment. Choices: 'none', 'eq' (FastChem).
    solve_energy: bool
        Solve for an energy-conserving atmosphere solution.
    solution_atol: float
        Absolute tolerance on the atmosphere solution [W/m2], a finite number. A TOML integer is read as a float; a boolean or a quoted number stops the config load.
    solution_rtol: float
        Relative tolerance on the atmosphere solution (dimensionless), a finite number. The energy solve is accepted when the norm of the flux residual is below solution_atol plus solution_rtol times the largest absolute net flux at the 4 deepest levels; the transparent solve takes the same two values for its own stopping rule. A TOML integer is read as a float; a boolean or a quoted number stops the config load.
    surf_roughness: float
        Characteristic surface roughness scale [metres].
    surf_windspeed: float
        Characteristic surface wind speed [m/s].
    phs_timescale: float
        Relaxation timescale for phase changes (condensation/evaporation) [seconds].
    evap_efficiency: float
        Efficiency of raindrop re-evaporation (0 to 1).
    rainout: bool
        Enable volatile condensation and evaporation in the atmosphere.
    oceans: bool
        Enable volatile ocean formation at the surface.
    latent_heat: bool
        Account for latent heat from condense/evap when solving temperature profile. Requires `rainout=true`.
    convection: bool
        Account for convective heat transport, using MLT.
    convection_moist: bool
        Include the heat of condensation of all gases that rain out in the convection. Requires `convection = true`, `rainout = true`, `latent_heat = false` and `mlt_criterion = "s"`.
    convection_kstop: float | None
        Mixing coefficient [m2/s] in layers where heavy vapour makes warm gas denser than cold gas, so that convection stops. From 1e-8 to 1e8, and 0 is refused. With 'none' convection never stops. Requires `convection_moist = true`.
    conduction: bool
        Account for conductive heat transport, using Fourier's law. On by default,
        for a more stable temperature in the optically thin upper atmosphere.
    sens_heat: bool
        Include sensible heat flux at surface
    real_gas: bool
        Use real gas equations of state in atmosphere, where possible.
    helium_table: bool
        Take the density of helium from the table of Chabrier et al. (2019)[^cite-chabrier2019] instead of the
        Van der Waals equation. Requires ``real_gas=true``, the table in ``He.nc`` and an AGNI version
        that accepts ``helium_table`` in ``atmosphere.setup!``, as the pinned AGNI does.
    thermo_functions: bool
        Use temperature-dependent thermodynamic properties.
    psurf_thresh: float
        Use the transparent solver below this surface pressure [bar]. At the limit
        AGNI solves the full column. With AGNI the grid must fit above p_top at this
        pressure, so 0 is refused. The other modules do not read it. Keep it below
        params.stop.escape.p_stop, or the run goes on without gas opacity before it ends.
    dx_max: float
        Nominal maximum step size to T(p) during the solver process, although this is dynamic.
    dx_max_ini: float
        Initial maximum step size to T(p) when AGNI is called in the first few PROTEUS loops.
    max_steps: int
        Maximum number of AGNI iterations per attempt. The first 3 PROTEUS iterations use
        200 and the solve of a transparent atmosphere always uses 120, whatever this value.
        AGNI has no time limit.
    perturb_all: bool
        Recalculate entire jacobian matrix at every iteration? Has no effect when `broyden` is enabled.
    mlt_criterion: str
        Convection criterion. Options: (l)edoux, (s)chwarzschild.
    fastchem_floor:float
        Minimum temperature allowed to be sent to FC
    fastchem_maxiter_chem:int
        Maximum FC iterations (chemistry)
    fastchem_maxiter_solv:int
        Maximum FC iterations (internal solver)
    fastchem_xtol_chem:float
        FC solver tolerance (chemistry)
    fastchem_xtol_elem:float
        FC solver tolerance (elemental)
    ini_profile: str
        Shape of initial T(p) guess: 'loglinear', 'isothermal', 'dry_adiabat', 'analytic'.
    ls_default: int
        Default linesearch method. 0: disabled, 1: goldensection, 2: backtracking, 3: non-monotone Armijo.
    broyden: bool
        Update the jacobian with Broyden's method between finite-difference evaluations, to reduce the number of radiative transfer calculations. Intended for use with `ls_default = 3`. Disabled when PROTEUS retries a failed solve.
    fdo: int
        Numerical order of finite-difference for jacobian. 2 or 4.
    spectral_file: str | None
        Path to AGNI spectral file, or 'greygas' to enable the grey-gas RT scheme.
        If None, will use atmos_clim.spectral_group and atmos_clim.spectral_bands.
    load_all_opacities: bool
        Load the opacities of every gas in the spectral file into SOCRATES. If false, only the gases that PROTEUS models are loaded, which makes each radiative transfer calculation faster with spectral files that hold other gases. Has no effect with `chemistry = "eq"`, which loads every gas.
    grey_opacity_lw: float
        Grey longwave opacity [m2 kg-1], used when `spectral_file='greygas'`.
    grey_opacity_sw: float
        Grey shortwave opacity [m2 kg-1], used when `spectral_file='greygas'`.
    hydrograv_steps: int
        Number of steps to use when calculating heights and gravity.
    hydrograv_maxdr: float
        Maximum step size to use when calculating heights [m]
    hydrograv_hilldr: float
        Maximum step size to use beyond the Hill radius [m]
    hydrograv_mindr: float
        Minimum step size to use when calculating heights [m]
    hydrograv_ming: float
        Minimum allowed gravity in the atmosphere [m/s^2]
    hydrograv_constg: bool
        Constant gravity with height?
    hydrograv_selfg: bool
        Include self-gravity of the atmosphere?
    aerosol_r_eff: float
        Effective radius of log-normal size distribution for Mie aerosols [m].
    aerosol_sigma_g: float
        Standard deviation of log-normal particle-size distribution for Mie aerosols.
    tau_obs: float
        Reference vertical optical depth defining the photosphere, used when
        `atmos_clim.p_obs='none'`.
    wl_obs: float
        Reference wavelength [m] at which `tau_obs` is evaluated, used when
        `atmos_clim.p_obs='none'`.
    """

    verbosity: int = field(
        default=1,
        validator=in_(
            (
                0,
                1,
                2,
            )
        ),
    )
    surf_material: str = field(default='greybody')
    chemistry: str = field(default='none', validator=in_((None, 'eq')), converter=none_if_none)
    solve_energy: bool = field(default=True)
    # gt(0) adds no check after _finite_positive; it gives the generated schema its bound.
    solution_atol: float | int = field(
        default=0.5, converter=_number_as_float, validator=[_finite_positive, gt(0)]
    )
    solution_rtol: float | int = field(
        default=3e-3, converter=_number_as_float, validator=[_finite_positive, gt(0)]
    )
    surf_roughness: float = field(default=1e-3, validator=gt(0))
    surf_windspeed: float = field(default=2.0, validator=gt(0))
    phs_timescale: float = field(default=1e6, validator=gt(0))
    evap_efficiency: float = field(default=0.01, validator=(le(1), ge(0)))
    rainout: bool = field(default=True)
    oceans: bool = field(default=True)
    latent_heat: bool = field(default=False)
    convection: bool = field(default=True)
    convection_moist: bool = field(default=False, validator=_moist_convection_valid)
    convection_kstop: float | int | None = field(
        default=None, converter=[none_if_none, _number_as_float], validator=_kstop_valid
    )
    conduction: bool = field(default=True)
    sens_heat: bool = field(default=True)
    real_gas: bool = field(default=False)
    helium_table: bool = field(default=False)
    thermo_functions: bool = field(default=True)
    psurf_thresh: float = field(
        default=1e-4, converter=_number_as_float, validator=[_finite_nonnegative, ge(0)]
    )
    dx_max: float = field(default=35.0, validator=gt(1))
    dx_max_ini: float = field(default=50.0, validator=gt(1))
    max_steps: int = field(default=200, validator=gt(2))
    perturb_all: bool = field(default=False)
    mlt_criterion: str = field(
        default='s',
        validator=in_(
            (
                'l',
                's',
            )
        ),
    )
    fastchem_floor: float = field(default=1000.0, validator=gt(0.0))
    fastchem_maxiter_chem: int = field(default=60000, validator=gt(200))
    fastchem_maxiter_solv: int = field(default=20000, validator=gt(200))
    fastchem_xtol_chem: float = field(default=1e-4, validator=gt(0.0))
    fastchem_xtol_elem: float = field(default=1e-4, validator=gt(0.0))
    ini_profile: str = field(
        default='isothermal',
        converter=lowercase,
        validator=in_(('loglinear', 'isothermal', 'dry_adiabat', 'analytic')),
    )
    ls_default: int = field(default=3, validator=in_((0, 1, 2, 3)))
    broyden: bool = field(default=True)
    fdo: int = field(default=2, validator=in_((2, 4)))
    check_safe_gas: bool = field(
        default=True,
        metadata={
            'doc': (
                'Require at least one "safe" gas (dry, has opacity, has thermo) when '
                'allocating AGNI atmosphere. Set False to allow compositions that '
                'AGNI would otherwise reject (e.g. for tests or exotic setups).'
            ),
        },
    )
    spectral_file: str | None = field(default=None, converter=none_if_none)
    load_all_opacities: bool = field(default=True)
    grey_opacity_lw: float = field(default=1e1, validator=gt(0))
    grey_opacity_sw: float = field(default=1e-4, validator=gt(0))
    hydrograv_steps: int = field(default=2048, validator=gt(0))
    hydrograv_maxdr: float = field(default=R_earth, validator=gt(0))
    hydrograv_hilldr: float = field(default=R_earth * 1e-3, validator=gt(0))
    hydrograv_mindr: float = field(default=1e-5, validator=gt(0))
    hydrograv_ming: float = field(default=1e-4, validator=gt(0))
    hydrograv_constg: bool = field(default=False)
    hydrograv_selfg: bool = field(default=True)
    aerosol_r_eff: float = field(default=1.0e-6, validator=(gt(1e-10), le(1.0)))
    aerosol_sigma_g: float = field(default=1.65, validator=(ge(1.0), le(100.0)))
    tau_obs: float = field(default=0.02, validator=(gt(1e-10), le(1e10)))
    wl_obs: float = field(default=1.125e-6, validator=(gt(1e-10), le(1.0)))


def valid_janus(instance, attribute, value):
    """Validate JANUS settings: spectral file selection and temperature-bound ordering."""
    if instance.module != 'janus':
        return

    # set spectral files?
    if not instance.spectral_group:
        raise ValueError('Must set atmos_clim.spectral_group')
    if not instance.spectral_bands:
        raise ValueError('Must set atmos_clim.spectral_bands')

    # tmp_maximum must exceed tmp_minimum
    if instance.janus.tmp_maximum <= instance.tmp_minimum:
        raise ValueError("'janus.tmp_maximum' has to be bigger than 'tmp_minimum'.")


@define
class Janus:
    """JANUS atmosphere module (JANUS-specific parameters only).

    Grid, spectral, and pressure parameters are shared with AGNI
    and live on the parent AtmosClim class.

    Attributes
    ----------
    F_atm_bc: int
        Outgoing flux boundary: 0 (TOA) or 1 (surface).
    tropopause: str | None
        Tropopause scheme. Choices: 'none', 'skin', 'dynamic'.
    cloud_alpha: float
        Condensate retention fraction (0 = full rainout, 1 = fully retained).
    tmp_maximum: float
        Solver temperature ceiling [K].
    """

    F_atm_bc: int = field(default=0, validator=in_((0, 1)))
    tropopause: str | None = field(
        default='none', validator=in_((None, 'skin', 'dynamic')), converter=none_if_none
    )
    cloud_alpha: float = field(default=0.0, validator=(ge(0), le(1)))
    tmp_maximum: float = field(default=5000.0, validator=gt(0))


@define
class Dummy:
    """Dummy atmosphere module.

    A parametrised model of the atmosphere designed for debugging. The greenhouse effect
    is captured by `gamma` which produces a transparent atmosphere when 0, and a completely
    opaque atmosphere when 1. The height of the atmosphere equals the scale height times
    the `height_factor` variable.

    When ``fixed_flux`` is set to a positive value, the dummy module bypasses the
    grey-body calculation entirely and returns that constant flux as F_atm at every
    coupling step. This is useful for controlled parity comparisons between interior
    solvers where the surface BC must be identical.

    Attributes
    ----------
    gamma: float
        Atmosphere opacity factor between 0 and 1.
    height_factor: float
        A multiplying factor applied to the ideal-gas scale height.
    fixed_flux: float
        If > 0, return this constant flux [W/m2] instead of computing it.
        Default -1 (disabled, use the grey-body calculation).
    """

    gamma: float = field(default=0.5, validator=(ge(0), le(1)))
    height_factor: float = field(default=3.0, validator=ge(0))
    fixed_flux: float = field(default=-1.0)


@define
class AtmosClim:
    """Atmosphere parameters, model selection.

    Attributes
    ----------
    module: str
        Which atmosphere module to use. Choices: 'agni', 'janus', 'dummy'.
    spectral_group: str
        Spectral file group defining gas opacities. See https://proteus-framework.org/SOCRATES/Reference/proteus_spectral_file_reference.html
    spectral_bands: str
        Number of wavenumber bands in k-table; a band count that `spectral_group` has (see Reference data: Spectral files), or one with a file placed at the path that the error names.
    spectral_cache: str | None
        Folder in which to reuse prepared spectral files across runs that share
        a stellar spectrum. None disables the cache and every run builds its own.
    num_levels: int
        Number of vertical atmosphere levels.
    surf_level_density: float
        Number of AGNI levels per decade of pressure at the surface, relative to the top, 1 to 20. 1 spaces the levels evenly. For a surface pressure below about 100 bar, 5.5 with `num_levels = 72` resolves the gas just above the surface.
    p_top: float
        Top-of-atmosphere pressure [bar]. The default, 1e-10 bar, keeps the
        XUV wind base of the ZEPHYRUS dispatcher, near a nanobar for hydrogen,
        inside the column.
    p_obs: float | Literal['none']
        Observation pressure level [bar] (transit radius). Set to 'none'
        (-> None) to instead let AGNI determine this pressure level
        self-consistently from the optical depth (see `agni.tau_obs`,
        `agni.wl_obs`); AGNI only.
    overlap_method: str
        Gas overlap method. Choices: 'ro', 'rorr', 'ee'.
    surface_d: float | str
        Conductive skin thickness [m], or 'convection' to derive it at each step from the
        heat flux of the convecting magma ocean, the melt viscosity
        (`interior_energetics.melt_viscosity`) and `surface_convection_coefficient`, or
        'saturation' (together with `surface_k`) to use the total thickness of the
        saturated condensate layers, such as graphite, that float on the surface.
        'convection' and 'saturation' need `surf_state='skin'`; with 'saturation' the surface
        is fixed (T_surf = T_magma) while the layers are negligible.
    surface_convection_coefficient: float
        Coefficient C [1] of the convective heat flux F = C k dT / D Ra^(1/3) that sets the skin thickness with `surface_d = 'convection'`, 0.05 to 0.2. The default 0.089 is the value for a free surface, from Solomatov (2015)[^cite-solomatov2015].
    surface_k: float | str
        Conductive skin thermal conductivity [W m-1 K-1], or 'saturation' to combine
        the conductivities of the stacked condensate layers in series,
        k = d / sum(d_i / k_i).
    aerosols_enabled: bool
        Enable aerosol radiative effects.
    cloud_enabled: bool
        Enable water cloud radiative effects (AGNI, JANUS only).
    surf_state: str
        Surface energy balance scheme. Choices: 'mixed_layer', 'fixed', 'skin'.
    surf_greyalbedo: float
        Grey surface albedo.
    albedo_pl: float
        Planetary bond albedo (0 to 1).
    cloud_alpha: float
        Condensate retention fraction (0 = full rainout, 1 = fully retained).
    rayleigh: bool
        Include Rayleigh scattering (AGNI, JANUS only).
    continua: bool
        Include the continuum absorption of the spectral file in AGNI: collision-induced absorption and the H2O continuum. Leave it on for science runs; off is for tests and comparisons. JANUS always includes it.
    tmp_minimum: float
        Minimum temperature throughout the atmosphere [K] (AGNI, JANUS only).
    agni: Agni
        Config parameters for AGNI atmosphere module.
    janus: Janus
        Config parameters for JANUS atmosphere module.
    dummy: Dummy
        Config parameters for dummy atmosphere module.
    """

    module: str = field(default='agni', validator=in_(('dummy', 'agni', 'janus')))

    agni: Agni = field(factory=Agni, validator=(valid_agni, valid_moist_convection))
    janus: Janus = field(factory=Janus, validator=valid_janus)
    dummy: Dummy = field(factory=Dummy)

    # Grid and spectral setup (shared by agni + janus)
    spectral_group: str = field(default='Proudspire')
    spectral_bands: str = field(default='64')
    spectral_cache: str | None = field(default=None, converter=none_if_none)
    num_levels: int = field(default=50, validator=ge(15))
    surf_level_density: float = field(
        default=1.0, converter=_number_as_float, validator=valid_surf_level_density
    )
    p_top: float = field(default=1e-10, validator=gt(0))
    p_obs: Union[float, Literal['none']] = field(
        default=20e-3, validator=valid_p_obs, converter=none_if_none
    )
    overlap_method: str = field(default='ee', validator=check_overlap)

    # Radiative and surface properties
    surf_state: str = field(default='skin', validator=(in_(('mixed_layer', 'fixed', 'skin')),))
    surface_d = field(default=0.01, validator=valid_surface_skin)
    surface_convection_coefficient: float = field(
        default=0.089, validator=(_finite_number, ge(0.05), le(0.2))
    )
    surface_k = field(default=2.0, validator=valid_surface_skin)
    aerosols_enabled: bool = field(default=False, validator=valid_aerosols_enabled)
    cloud_enabled: bool = field(default=False, validator=warn_if_dummy)
    cloud_alpha: float = field(default=0.0, validator=(ge(0), le(1)))
    surf_greyalbedo: float = field(default=0.1, validator=(ge(0), le(1)))
    albedo_pl: float = field(default=0.0, validator=(ge(0), le(1)))
    rayleigh: bool = field(default=True, validator=valid_rayleigh)
    continua: bool = field(default=True, validator=valid_continua)
    tmp_minimum: float = field(default=0.5, validator=gt(0))

    @property
    def surf_state_int(self) -> int:
        """Return integer surface boundary condition for agni."""
        return surf_state_to_int(self.surf_state)


# Thematic grouping for the generated configuration reference. Each entry is
# ``(heading, qualifier, option names)``; a heading of ``None`` renders the
# section's opening table with no heading of its own. Order here is the order
# on the page, and it is deliberately independent of the order the fields are
# declared in above, which follows the code rather than the reader.
#
# Every option of a listed class must appear exactly once across its groups.
# ``tools/_config_schema.py`` fails the build otherwise, so an option added
# here cannot quietly go missing from the documentation.
DOC_GROUPS = {
    'AtmosClim': (
        (
            None,
            None,
            (
                'module',
                'spectral_group',
                'spectral_bands',
                'spectral_cache',
                'num_levels',
                'surf_level_density',
                'p_top',
                'p_obs',
                'overlap_method',
            ),
        ),
        (
            'Radiative properties',
            None,
            (
                'rayleigh',
                'continua',
                'cloud_enabled',
                'cloud_alpha',
                'aerosols_enabled',
                'albedo_pl',
                'surf_greyalbedo',
            ),
        ),
        (
            'Surface boundary condition',
            None,
            ('surf_state', 'surface_d', 'surface_k', 'surface_convection_coefficient'),
        ),
        ('Solver limits', None, ('tmp_minimum',)),
    ),
    'Agni': (
        (
            'Physics',
            None,
            (
                'solve_energy',
                'convection',
                'convection_moist',
                'convection_kstop',
                'conduction',
                'sens_heat',
                'rainout',
                'oceans',
                'latent_heat',
                'real_gas',
                'helium_table',
                'thermo_functions',
                'chemistry',
                'mlt_criterion',
            ),
        ),
        ('Surface properties', None, ('surf_material', 'surf_roughness', 'surf_windspeed')),
        ('Condensation', None, ('phs_timescale', 'evap_efficiency')),
        (
            'Solver tuning',
            None,
            (
                'solution_atol',
                'solution_rtol',
                'psurf_thresh',
                'dx_max',
                'dx_max_ini',
                'max_steps',
                'perturb_all',
                'ini_profile',
                'ls_default',
                'broyden',
                'fdo',
                'verbosity',
            ),
        ),
        (
            'Spectral and gas allocation',
            None,
            (
                'spectral_file',
                'load_all_opacities',
                'grey_opacity_lw',
                'grey_opacity_sw',
                'check_safe_gas',
            ),
        ),
        (
            'FastChem equilibrium chemistry',
            'used when `chemistry = "eq"`',
            (
                'fastchem_floor',
                'fastchem_maxiter_chem',
                'fastchem_maxiter_solv',
                'fastchem_xtol_chem',
                'fastchem_xtol_elem',
            ),
        ),
        (
            'Hydrostatic integration',
            None,
            (
                'hydrograv_steps',
                'hydrograv_maxdr',
                'hydrograv_hilldr',
                'hydrograv_mindr',
                'hydrograv_ming',
                'hydrograv_constg',
                'hydrograv_selfg',
            ),
        ),
        (
            'Aerosol optics',
            'used for auto-discovered Mie-theory aerosols',
            ('aerosol_r_eff', 'aerosol_sigma_g'),
        ),
        (
            'Photosphere from optical depth',
            "used when `atmos_clim.p_obs='none'`",
            ('tau_obs', 'wl_obs'),
        ),
    ),
}
