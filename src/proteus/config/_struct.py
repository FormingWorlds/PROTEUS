from __future__ import annotations

from typing import Optional

from attrs import define, field
from attrs.validators import ge, gt, in_, le, lt

from proteus.utils.constants import PALEOS_EOS_PREFIXES, TDEP_EOS_PREFIXES

from ._converters import none_if_none


def is_bool(instance, attribute, value):
    """Refuse a value that is not a bool; a TOML 1 or "true" is not cast."""
    if not isinstance(value, bool):
        raise TypeError(f'{attribute.name} must be true or false, got {value!r}')


def valid_zalmoxis(instance, attribute, value):
    """Validate Zalmoxis EOS format strings and reject unsupported miscibility options."""
    # `global_miscibility` needs the H2-silicate binodal handoff (Zalmoxis tracker #64),
    # not yet implemented. Reject it for every structure module: only the zalmoxis
    # structure writes the solvus that the main loop and SPIDER read.
    if instance.zalmoxis.global_miscibility:
        raise ValueError(
            '`interior_struct.zalmoxis.global_miscibility = true` is not yet usable: '
            'it requires the H2-silicate binodal handoff on the Zalmoxis side '
            '(Zalmoxis tracker #64), which the pinned release does not implement. '
            'Use `dry_mantle = false` for phase-aware H2O mixing without miscibility.'
        )

    if instance.module == 'spider':
        return

    core_eos = instance.zalmoxis.core_eos
    mantle_eos = instance.zalmoxis.mantle_eos
    ice_layer_eos = instance.zalmoxis.ice_layer_eos
    mantle_mass_fraction = instance.zalmoxis.mantle_mass_fraction

    # EOS format validation: must be "<source>:<material>"
    for name, eos_val in [('core_eos', core_eos), ('mantle_eos', mantle_eos)]:
        if ':' not in eos_val:
            raise ValueError(
                f"`interior_struct.zalmoxis.{name}` must be in '<source>:<material>' format, "
                f"got '{eos_val}'"
            )
    if ice_layer_eos is not None and ':' not in ice_layer_eos:
        raise ValueError(
            f"`interior_struct.zalmoxis.ice_layer_eos` must be 'none' or '<source>:<material>' format, "
            f"got '{ice_layer_eos}'"
        )

    # A component is '<source>:<material>' with at most one positive fraction, as Zalmoxis
    # parses it; Zalmoxis divides a mixture's fractions by their sum.
    def _number(token):
        try:
            return float(token)
        except ValueError:
            return None

    layers = [
        ('core_eos', core_eos),
        ('mantle_eos', mantle_eos),
        ('ice_layer_eos', ice_layer_eos),
    ]
    for name, eos_val in (layer for layer in layers if layer[1]):
        for comp in (c.strip() for c in eos_val.split('+')):
            tokens = comp.split(':')
            fraction = _number(tokens[2]) if len(tokens) == 3 else 1.0
            if (
                len(tokens) not in (2, 3)
                or not all(tokens[:2])
                or any(_number(t) is not None for t in tokens[:2])
                or any(ch.isspace() for ch in comp)
                or fraction is None
                or not 0 < fraction < float('inf')
            ):
                raise ValueError(
                    f"`interior_struct.zalmoxis.{name}` component '{comp}' is not "
                    "'<source>:<material>[:<fraction>]' with a positive finite fraction "
                    'and no spaces'
                )

    # WolfBower2018 EOS is limited to 1 TPa. For planets > 2 M_earth,
    # CMB pressure exceeds this and Zalmoxis will fail to converge.
    import logging as _logging

    _log = _logging.getLogger('fwl.' + __name__)
    # mushy_zone_factor scales the derived solidus only for the PALEOS EOS family
    mzf = instance.zalmoxis.mushy_zone_factor
    layer_eos = [core_eos, mantle_eos, ice_layer_eos]
    if mzf < 1.0 and not any(e and e.startswith(PALEOS_EOS_PREFIXES) for e in layer_eos):
        _log.warning(
            'mushy_zone_factor=%.2f has no effect with core EOS %s, mantle EOS %s '
            'and ice layer EOS %s. The mushy zone factor applies only to the PALEOS '
            'EOS family. For WolfBower2018/RTPress100TPa, the mushy zone is defined '
            'by the solidus/liquidus melting curve files.',
            mzf,
            core_eos,
            mantle_eos,
            ice_layer_eos,
        )

    # 2-layer model (no ice layer, non-T-dep mantle): mantle_mass_fraction must be 0
    if ice_layer_eos is None and not mantle_eos.startswith(TDEP_EOS_PREFIXES):
        if mantle_mass_fraction != 0:
            raise ValueError(
                '`interior_struct.zalmoxis.mantle_mass_fraction` must be 0 for a 2-layer model '
                'without T-dependent mantle EOS (only core + mantle are modeled).'
            )

    # 3-layer model (with ice layer): mass fractions must not exceed 75%
    if ice_layer_eos is not None:
        cmf = instance.core_frac if instance.core_frac_mode == 'mass' else 0.325
        if cmf + mantle_mass_fraction > 0.75:
            raise ValueError(
                '`core_frac` and `zalmoxis.mantle_mass_fraction` '
                'must add up to <= 75% for a 3-layer model (Seager 2007).'
            )


@define
class Zalmoxis:
    """Parameters for Zalmoxis module.

    Attributes
    ----------
    core_eos: str
        EOS for the core layer. Format: "<source>:<material>".
        Tabulated: "PALEOS:iron" (default), "Seager2007:iron".
        Analytic: "Analytic:iron", "Analytic:MgFeSiO3", etc.
    mantle_eos: str
        EOS for the mantle layer. Format: "<source>:<material>".
        Tabulated: "PALEOS:MgSiO3" (default), "PALEOS-2phase:MgSiO3",
        "Seager2007:MgSiO3", "WolfBower2018:MgSiO3".
        Analytic: "Analytic:MgSiO3", "Analytic:MgFeSiO3", etc.
    ice_layer_eos: str or None
        EOS for the ice/water layer (3-layer model). 'none' for
        2-layer model (core + mantle only).
        Tabulated: "PALEOS:H2O", "Seager2007:H2O". Analytic: "Analytic:H2O".
    mushy_zone_factor: float
        Cryoscopic depression factor controlling the width of the mushy
        zone (partially molten region) in the PALEOS EOS family.
        Defines the solidus as T_sol = T_liq * mushy_zone_factor.
        1.0 = sharp phase boundary (no mushy zone).
        0.8 = solidus at 80% of the liquidus temperature, the constant
        solidus-to-liquidus ratio of Stixrude (2014)[^cite-stixrude2014] for MgSiO3, applied here
        to the PALEOS liquidus.
        Must be in [0.7, 1.0]. Applies to the PALEOS EOS family (PALEOS,
        PALEOS-2phase, PALEOS-API, PALEOS-API-2phase); ignored for
        WolfBower2018 and RTPress100TPa (which use explicit melting curve
        files) and for Seager2007/Analytic (no derived solidus).
    lowt_extension: bool
        Extend the solid P-S entropy tables below 300 K, where the Zalmoxis
        generator starts them, with the PALEOS phase potentials evaluated down to about
        50 K on the rows below 12 GPa (file
        ``paleos_mgsio3_tables_pt_proteus_solid_lowT.dat`` next to the solid
        table). PALEOS values are used wherever the solid table has them.
        Applies to the P-S tables of the PALEOS MgSiO3 mantle and needs
        interior_energetics.module = 'aragog' and interior_struct.module
        'zalmoxis' or 'dummy'; a mantle whose MgSiO3 (energetics) EOS is
        PALEOS-API or -highres is refused when the config loads, and a mantle
        without PALEOS tables ignores the switch with a warning. A resumed run
        keeps the tables it started with, so the switch acts on a fresh table
        build. The standard
        data set does not hold the extension file: write it with Zalmoxis's
        tools/converters/paleos_lowt_extension.py (--paleos-src, --table, and
        --out with the file name above in the folder of the solid table; see
        the Zalmoxis coupling page). A missing extension file, or a Zalmoxis
        whose table generator has no solid_lowt_file, stops the run at start-up
        (with the dummy structure, at the first table build). The Zalmoxis
        coupling page gives the range of the extended tables, the accuracy of
        their lowest entropy interval per planet mass and the entropy zero of each
        PALEOS phase. Aragog's entropy solver reads its thermodynamic properties
        from the P-S tables only; the phase P-T tables written for it are not
        read, so they need no extension. With the switch on, Aragog logs its
        minimum heat capacity warning at each coupling iteration.
    mantle_mass_fraction: float
        Fraction of the planet's interior mass corresponding to the mantle.
        Required for 3-layer models (with ice layer) and for T-dependent
        2-layer models (WolfBower2018, RTPress100TPa) where it partitions
        mass between core and mantle layers.
    num_levels: int
        Number of Zalmoxis radius layers.
    solver_tol_outer: float
        Relative tolerance for mass convergence (outer loop).
    solver_tol_inner: float
        Relative tolerance for density convergence (inner loop).
    solver_max_iter_outer: int
        Max iterations for mass convergence (outer loop).
    solver_max_iter_inner: int
        Max iterations for density convergence (inner loop).
    lookup_nP: int
        Number of pressure points in SPIDER P-S tables generated from PALEOS.
    lookup_nS: int
        Number of entropy points in SPIDER P-S tables generated from PALEOS.
    outer_solver: str
        Outer mass-radius solver: 'newton' (recommended) or 'picard'.
    use_jax: bool
        Use the JAX backend for the structure solver.
    use_anderson: bool
        Anderson Type-II Picard acceleration on the density loop.
    newton_max_iter: int
        Maximum Newton iterations (outer_solver = 'newton').
    newton_tol: float
        Newton convergence tolerance (outer_solver = 'newton').
    newton_relative_tolerance: float
        Integrator relative tolerance for the Newton path.
    newton_absolute_tolerance: float
        Integrator absolute tolerance for the Newton path.
    update_dphi_abs: float
        Re-solve the structure when the global melt fraction changes by
        this absolute amount since the last solve.
    update_dtmagma_frac: float
        Re-solve the structure when T_magma changes by this fraction.
    update_dw_comp_abs: float
        Re-solve when the relative dissolved-volatile (H2O or H2) mantle
        mass fraction changes by this amount.
    update_interval: float
        Maximum time between structure updates [yr]; effectively disabled
        at the default.
    update_min_interval: float
        Minimum time between structure updates [yr]; prevents thrashing.
        Every trigger waits for it, the recovery of `update_stale_ceiling`
        included. Only mesh convergence skips it: the extra re-solves,
        spaced by `mesh_convergence_interval`, that follow an update whose
        mesh shift was limited to `mesh_max_shift`.
    update_stale_ceiling: float
        Recovery after a failed re-solve [yr]: if no other trigger fires,
        a new re-solve starts once this time has passed since the last
        attempt. The other triggers can start one sooner, after
        `update_min_interval`. On resume the last attempt before the stop
        counts, as the helpfile row stores it. Has an effect only if smaller than `update_interval`,
        and only while the last re-solve has failed; 0 disables.
    slide_between_updates: bool
        Move the interior grid in each step between two structure updates.
        The surface pressure moves the pressure of all layers, and the
        contraction of the last interval goes on with the global melt
        fraction, at most twice. False keeps the grid of the last update,
        so all of the contraction enters the energy budget in the step after
        the next one. True needs the zalmoxis structure with
        `update_interval > 0`, and the aragog interior with
        `scalar_gravity_override = false`. Use `update_dw_comp_abs = 0.025`
        with it: with the default 0.05 the temperature at the core-mantle
        boundary of 2 test planets was up to 1.4 K off, with 0.025 up to 0.9 K.
        The smaller value costs 1 to 2 more structure solves per Myr in these
        runs, 60 to 110 s each.
    mesh_max_shift: float
        Maximum fractional radius shift per structure update.
    mesh_convergence_interval: float
        Convergence relaxation time after a mesh update [yr].
    equilibrate_init: bool
        Equilibrate structure and composition before the main loop.
    equilibrate_max_iter: int
        Maximum equilibration iterations.
    equilibrate_tol: float
        Equilibration convergence tolerance.
    dry_mantle: bool
        Structure EOS assumes a dry mantle. Set False for
        melt-fraction-aware dissolved-volatile mixing in the mantle
        density (per-shell volatile profile); the dissolved mass then
        stays inside the interior mass target and inside the mass that
        core_frac refers to.
    global_miscibility: bool
        Enable the H2-silicate binodal-aware radial structure. True is
        rejected at config load: it requires the binodal handoff on the
        Zalmoxis side, which is not yet implemented.
    miscibility_max_iter: int
        Maximum miscibility iterations.
    miscibility_tol: float
        Miscibility convergence tolerance.
    """

    core_eos: str = field(default='PALEOS:iron')
    mantle_eos: str = field(default='PALEOS:MgSiO3')
    ice_layer_eos = field(default=None, converter=none_if_none)

    mushy_zone_factor: float = field(default=0.8, validator=(ge(0.7), le(1.0)))
    lowt_extension: bool = field(default=False, validator=is_bool)

    mantle_mass_fraction: float = field(default=0, validator=(ge(0), lt(1)))

    num_levels: int = field(default=150)

    # Solver tuning (passed to Zalmoxis iterative solver)
    solver_tol_outer: float = field(default=3e-3, validator=gt(0))
    solver_tol_inner: float = field(default=1e-4, validator=gt(0))
    solver_max_iter_outer: int = field(default=100, validator=ge(10))
    solver_max_iter_inner: int = field(default=100, validator=ge(10))

    # Structure update triggers (during coupled evolution)
    update_interval: float = field(default=1e9, validator=ge(0))
    update_min_interval: float = field(default=0, validator=ge(0))
    update_dtmagma_frac: float = field(default=0.05, validator=(gt(0), lt(1)))
    update_dphi_abs: float = field(default=0.05, validator=(gt(0), lt(1)))
    # Dissolved-volatile composition trigger: fires when the relative
    # change in H2O or H2 mass fraction in the liquid mantle exceeds
    # this threshold between consecutive iterations. Pairs with the
    # T_magma and Phi triggers above.
    update_dw_comp_abs: float = field(default=0.05, validator=(gt(0), lt(1)))
    update_stale_ceiling: float = field(default=2.5e4, validator=ge(0))
    slide_between_updates: bool = field(default=False, validator=is_bool)

    # Mesh smoothing
    mesh_max_shift: float = field(default=0.05, validator=(gt(0), lt(1)))
    mesh_convergence_interval: float = field(default=10.0, validator=gt(0))

    # Pre-main-loop equilibration (CALLIOPE + Zalmoxis convergence)
    equilibrate_init: bool = field(default=True)
    equilibrate_max_iter: int = field(default=15, validator=ge(1))
    equilibrate_tol: float = field(default=0.01, validator=gt(0))

    # Structure solver assumes a dry mantle (no dissolved volatile
    # components mixed into the mantle EOS via VolatileProfile) by default.
    # The structure surface then depends only on the canonical solid +
    # liquid mantle tables and the core EOS. Volatile partitioning still
    # happens in the outgassing module; this flag only controls whether
    # dissolved volatile mass shifts the structure-side EOS density /
    # mixing. Set to False to enable phi-aware volatile mixing in the
    # mantle density. When False, the dry-mass target excludes only the
    # atmospheric inventory (the dissolved mass stays inside the interior);
    # the dissolved-volatile mass carried by the structure is set by the
    # per-shell profile fractions and is not iterated to match the
    # outgassing module's dissolved kg (a small, diagnosed approximation).
    dry_mantle: bool = field(default=True)

    # SPIDER P-S table resolution (generated from PALEOS)
    lookup_nP: int = field(default=1350, validator=ge(100))
    lookup_nS: int = field(default=280, validator=ge(50))

    # Binodal-aware miscibility (H2-MgSiO3 solvus)
    global_miscibility: bool = field(default=False)
    miscibility_max_iter: int = field(default=10, validator=ge(1))
    miscibility_tol: float = field(default=0.01, validator=gt(0))

    # Zalmoxis JAX + diffrax structure path. Default on; the numpy path
    # is selectable for bit-identical reproduction of the numpy-path
    # trajectory or for systems without a JAX-compatible backend.
    use_jax: bool = field(default=True)
    # Anderson Type-II Picard acceleration on the density loop.
    # Active on both numpy and JAX structure paths; default on.
    use_anderson: bool = field(default=True)

    # Outer mass-radius solver. 'newton' (Newton + brentq bracketing,
    # default) is robust on hot fully-molten mantle profiles where the
    # damped fixed-point 'picard' search can stall in a basin attractor
    # during the radius search. 'picard' (damped fixed-point) remains
    # available as an alternative.
    outer_solver: str = field(
        default='newton',
        validator=in_(('picard', 'newton')),
    )

    # Newton-specific knobs (only used when outer_solver='newton').
    newton_max_iter: int = field(default=30, validator=ge(5))
    newton_tol: float = field(default=1.0e-4, validator=gt(0))
    # Integrator tolerance overrides for the Newton path. Newton requires
    # tight integrator tolerances (rel <= 1e-7) so M(R) is smooth at the
    # central-difference dM/dR scale; looser tolerances leave M(R) noise
    # that dominates Newton's derivative estimate. Auto-applied when
    # outer_solver='newton'.
    newton_relative_tolerance: float = field(default=1.0e-9, validator=gt(0))
    newton_absolute_tolerance: float = field(default=1.0e-10, validator=gt(0))

    def __attrs_post_init__(self):
        if self.update_interval > 0 and self.update_min_interval > self.update_interval:
            raise ValueError(
                f'`update_min_interval` ({self.update_min_interval}) must be '
                f'<= `update_interval` ({self.update_interval}), otherwise '
                f'the floor blocks all updates before the ceiling can fire.'
            )


@define
class Struct:
    """Planetary structure (mass, radius).

    Attributes
    ----------
    core_frac: float
        Core fraction of the planet, by mass or by radius (see core_frac_mode).
        With module = 'zalmoxis' the core mass is this fraction of the planet
        mass without the volatile inventories that the outgassing takes as
        inputs (H, C, N, S, noble gases; O when it is an input), or without
        their atmosphere part with zalmoxis.dry_mantle = false. It is set when
        the init stage ends and then kept. With module = 'dummy' and
        core_frac_mode = 'mass' the core mass is this fraction of the interior
        mass of each structure solve: planet.mass_tot plus M_volatile_change, less
        the volatile inventory, in the init stage, and M_int_struct plus the
        impactor rock after it.
    module: str
        Module for solving the planet's interior structure. Choices: 'dummy', 'spider', 'zalmoxis'.
    zalmoxis: Zalmoxis
        Zalmoxis parameters.
    core_frac_mode: str
        How core_frac is interpreted. 'radius': fraction of planet radius.
        'mass': mass fraction, of the interior mass with module = 'dummy'
        (planet.mass_tot plus M_volatile_change, less the volatile inventory) and
        of the mass given under core_frac with module = 'zalmoxis'. Only 'radius'
        is supported when module = 'spider'. The zalmoxis module always interprets
        core_frac as a mass fraction and ignores this flag (a warning is
        emitted at runtime if 'radius' is set with module = 'zalmoxis').
    core_density: float or str
        Density of the planet's core [kg m-3]. Set to 'self' for a value derived
        by the structure module (not available with module = 'spider'). With
        module = 'dummy' the core density follows from M_core and R_core, a
        numeric value is not applied, and the Aragog solver takes the same value.
    core_heatcap: float or str
        Specific heat capacity of the planet's core [J kg-1 K-1]. Set to 'self'
        for self-consistent calculation by Zalmoxis (requires module = 'zalmoxis').
    melting_dir: str
        Melting curve name in FWL_DATA. Required for the SPIDER structure
        module and for any run without a PALEOS table set; not read with
        module = 'zalmoxis' and a single PALEOS mantle EOS. With module =
        'dummy' and a PALEOS mantle EOS, Aragog requires it but the solve uses the PALEOS set.
    eos_dir: str
        EOS folder name in FWL_DATA, for the SPIDER structure module.
    """

    core_frac: float = field(default=0.325, validator=(gt(0), lt(1)))
    core_frac_mode: str = field(default='mass', validator=in_(('radius', 'mass')))

    module: Optional[str] = field(
        default='zalmoxis',
        validator=in_((None, 'dummy', 'spider', 'zalmoxis')),
    )
    zalmoxis: Zalmoxis = field(factory=Zalmoxis, validator=valid_zalmoxis)

    core_density = field(default='self')
    core_heatcap = field(default='self')

    melting_dir = field(default=None, converter=none_if_none)
    eos_dir = field(default=None, converter=none_if_none)

    def __attrs_post_init__(self):
        # core_frac_mode = "mass" requires Zalmoxis
        if self.core_frac_mode == 'mass' and self.module == 'spider':
            raise ValueError(
                '`core_frac_mode = "mass"` requires `module = "zalmoxis"`. '
                'The spider module only supports radius-based core fraction.'
            )

        # core_density and core_heatcap: "self" requires Zalmoxis
        for param_name in ('core_density', 'core_heatcap'):
            val = getattr(self, param_name)
            if val == 'self':
                if self.module == 'spider':
                    raise ValueError(
                        f'`{param_name} = "self"` requires `module = "zalmoxis"`. '
                        f'Set a numerical value when using module = "spider".'
                    )
            elif not isinstance(val, (int, float)) or val <= 0:
                raise ValueError(
                    f'`{param_name}` must be "self" or a positive number, got {val!r}'
                )

        # A PALEOS energetics key (a mixture follows its MgSiO3 component) derives the
        # curves from PALEOS; energetics_eos_key rejects two MgSiO3 sources.
        from proteus.utils.helper import energetics_eos_key, generates_paleos_tables

        if self.module == 'zalmoxis':
            energetics_eos_key(self.zalmoxis.mantle_eos)
        if self.melting_dir is not None and generates_paleos_tables(self):
            import logging as _logging

            _logging.getLogger('fwl.' + __name__).warning(
                'interior_struct.melting_dir=%r is not read: with module = "zalmoxis" and '
                'the PALEOS mantle EOS %s, the solidus and liquidus are derived from PALEOS.',
                self.melting_dir,
                self.zalmoxis.mantle_eos,
            )

        # melting_dir and eos_dir: required for the spider struct module
        # (Zalmoxis and dummy derive EOS from their own config)
        if self.module == 'spider':
            if self.melting_dir is None:
                raise ValueError(
                    'interior_struct.melting_dir must be set when module = "spider". '
                    'Provide a melting curve name (e.g. "Monteux-600"): one of the '
                    'curves fetched into FWL_DATA/interior/melting_curves/, or a '
                    'folder in FWL_DATA/interior_lookup_tables/Melting_curves/.'
                )
            if self.eos_dir is None:
                raise ValueError(
                    'interior_struct.eos_dir must be set when module = "spider". '
                    'Provide an EOS folder name (e.g. "WolfBower2018_MgSiO3") from '
                    'FWL_DATA/interior_lookup_tables/EOS/dynamic/.'
                )


# Thematic grouping for the generated configuration reference. Each entry is
# ``(heading, qualifier, option names)``; a heading of ``None`` renders the
# section's opening table with no heading of its own. Order here is the order
# on the page, and is independent of the order the fields are declared in.
DOC_GROUPS = {
    'Zalmoxis': (
        (
            'Equation of state',
            None,
            (
                'core_eos',
                'mantle_eos',
                'ice_layer_eos',
                'mushy_zone_factor',
                'lowt_extension',
                'mantle_mass_fraction',
                'dry_mantle',
            ),
        ),
        (
            'Grid and solver',
            None,
            (
                'num_levels',
                'outer_solver',
                'use_jax',
                'use_anderson',
                'solver_tol_outer',
                'solver_tol_inner',
                'solver_max_iter_outer',
                'solver_max_iter_inner',
            ),
        ),
        (
            'Newton solver tuning',
            'used when `outer_solver = "newton"`',
            (
                'newton_max_iter',
                'newton_tol',
                'newton_relative_tolerance',
                'newton_absolute_tolerance',
            ),
        ),
        (
            'Structure update triggers',
            None,
            (
                'update_dphi_abs',
                'update_dtmagma_frac',
                'update_dw_comp_abs',
                'update_interval',
                'update_min_interval',
                'update_stale_ceiling',
                'slide_between_updates',
                'mesh_max_shift',
                'mesh_convergence_interval',
            ),
        ),
        (
            'Initialisation',
            None,
            (
                'equilibrate_init',
                'equilibrate_max_iter',
                'equilibrate_tol',
            ),
        ),
        (
            'P-S entropy lookup tables',
            None,
            (
                'lookup_nP',
                'lookup_nS',
            ),
        ),
        (
            'Miscibility',
            'experimental, not production-ready',
            (
                'global_miscibility',
                'miscibility_max_iter',
                'miscibility_tol',
            ),
        ),
    ),
}
