from __future__ import annotations

from typing import Optional

from attrs import define, field
from attrs.validators import ge, gt, in_, le, lt

from proteus.utils.constants import PALEOS_EOS_PREFIXES, TDEP_EOS_PREFIXES
from proteus.utils.helper import can_be_wet

from ._converters import none_if_none


def is_bool(instance, attribute, value):
    """Refuse a value that is not a bool; a TOML 1 or "true" is not cast."""
    if not isinstance(value, bool):
        raise TypeError(f'{attribute.name} must be true or false, got {value!r}')


def no_ice_layer(instance, attribute, value):
    """Refuse an ice layer; the 'none' of a config file arrives here as None."""
    if value is not None:
        raise ValueError(
            f'`interior_struct.zalmoxis.ice_layer_eos = {value!r}` is not supported: a run '
            'normally starts with a molten planet, and the energetics and the outgassing would '
            'treat the ice as rock. Start a new run with `ice_layer_eos = "none"` and '
            '`mantle_mass_fraction = 0`.'
        )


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
    mantle_mass_fraction = instance.zalmoxis.mantle_mass_fraction

    layers = (('core_eos', core_eos), ('mantle_eos', mantle_eos))
    # EOS format validation: must be "<source>:<material>"
    for name, eos_val in layers:
        if ':' not in eos_val:
            raise ValueError(
                f"`interior_struct.zalmoxis.{name}` must be in '<source>:<material>' format, "
                f"got '{eos_val}'"
            )

    # A component is '<source>:<material>' with at most one positive fraction, as Zalmoxis
    # parses it; Zalmoxis divides a mixture's fractions by their sum.
    def _number(token):
        try:
            return float(token)
        except ValueError:
            return None

    for name, eos_val in layers:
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
    if mzf < 1.0 and not any(e.startswith(PALEOS_EOS_PREFIXES) for e in (core_eos, mantle_eos)):
        _log.warning(
            'mushy_zone_factor=%.2f has no effect with core EOS %s and mantle EOS '
            '%s. The mushy zone factor applies only to the PALEOS '
            'EOS family. For WolfBower2018/RTPress100TPa, the mushy zone is defined '
            'by the solidus/liquidus melting curve files.',
            mzf,
            core_eos,
            mantle_eos,
        )

    # The mantle is the rest of the planet above the core: mantle_mass_fraction must be 0
    if mantle_mass_fraction != 0 and not mantle_eos.startswith(TDEP_EOS_PREFIXES):
        raise ValueError(
            '`interior_struct.zalmoxis.mantle_mass_fraction` must be 0 for a 2-layer model '
            'without T-dependent mantle EOS (only core + mantle are modeled).'
        )

    wet = instance.module == 'zalmoxis' and not instance.zalmoxis.dry_mantle
    if wet and not can_be_wet(mantle_eos):
        raise ValueError(
            f'`interior_struct.zalmoxis.mantle_eos = "{mantle_eos}"` cannot be combined with '
            '`interior_struct.zalmoxis.dry_mantle = false`: a wet mantle needs 1 component, and '
            'it must be MgSiO3. PROTEUS dissolves the volatiles in no other silicate, and a '
            'mixture keeps its own fractions, so the structure would not hold the volatiles. '
            'Set `dry_mantle = true`, or for example `mantle_eos = "PALEOS:MgSiO3"`.'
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
        With module = "zalmoxis" and dry_mantle = false it must be 1
        component of MgSiO3: PROTEUS dissolves the volatiles in no other
        silicate, and a mixture keeps its own fractions, so the structure
        would not hold the volatiles.
    ice_layer_eos: str or None
        Must be 'none': PROTEUS has no model for an ice or water layer. A run
        normally starts with a molten planet, and the energetics and the
        outgassing would treat the ice as rock.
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
    brg_entropy: str
        Entropy of bridgmanite and post-perovskite in every PALEOS MgSiO3 table that the
        run reads. ``'debye893'`` gives the 2 phases a Debye temperature of 893 K, which
        agrees with the measured entropy and with the Clausius-Clapeyron heat of melting
        at 25 GPa; ``'paleos'`` reads the files as they are (1000 K). Use ``'debye893'``
        for SPIDER energetics on these tables: with ``'paleos'`` a stable layer can form at
        12 GPa and heat the mantle above. A resumed run with these tables keeps the entropy
        it was started with, and logs a warning when this field differs. A run that needs
        ``'debye893'`` stops when the installed Zalmoxis has no
        ``zalmoxis.eos.paleos_overlay``.
    melt_heat: str
        Heat capacity of the MgSiO3 melt in the PALEOS 2-phase tables. ``'paleos'`` reads the
        liquid table as it is: 6.5 k per atom at 1 bar and 1831 K, against a measured 4.2 to
        4.6. ``'twostate'`` calculates the melt again with a bounded heat capacity (4.2 there),
        and needs a 2-phase ``mantle_eos``. With ``'twostate'`` a ``planet.delta_T_super``
        above the end of the melt table stops the run; with ``'paleos'`` the start takes the
        largest possible superheat. A resumed run keeps the melt it was started with, as for
        ``brg_entropy``. The elastic moduli for the tides come from the PALEOS
        melt with both values.
    liquidus_curve: str
        Form of the liquidus in the P-S tables that PROTEUS builds from PALEOS for SPIDER and
        Aragog; other tables do not follow it. With ``'exact'`` it is the entropy of the PALEOS
        melt at the liquidus temperature at each pressure. With ``'flat'`` it is a smooth fit
        that does not fall with pressure, although the entropy of the melt falls above about
        145 GPa. The flat liquidus is too hot at the top of the tables, by over 100 K for 1
        Earth mass and over 1000 K for 10. The fall of the exact one can shorten the time step
        when the mantle starts to freeze. A resumed run keeps the form it was started with, and
        logs a warning when this field differs. New ``'exact'`` tables need a Zalmoxis that has
        this option, and a run stops without it.
    mantle_melting_curve: str
        Liquidus temperature of the MgSiO3 mantle; the solidus is ``mushy_zone_factor`` times it.
        ``'paleos'`` is the published liquidus of Belonoshko et al. (2005) below 2.55 GPa and
        Fei et al. (2021) above. ``'equilibrium'`` has equal Gibbs energies of the solid and the
        melt of the tables from 21.6 GPa up to the published liquidus at 150 GPa, is a fit to
        measured melting points below, lies up to 942 K lower and equals ``'paleos'`` above 150
        GPa. It needs ``interior_struct.module = 'zalmoxis'``, ``melt_heat = 'twostate'``,
        ``mantle_eos = 'PALEOS-2phase:MgSiO3'``, ``brg_entropy = 'debye893'`` and
        ``liquidus_curve = 'exact'``; the start stops without them. A resume stops when this
        field differs from the curve of the run.
    mantle_mass_fraction: float
        Must be 0 unless mantle_eos is WolfBower2018 or RTPress100TPa, where
        a value above 0 loads but changes nothing: the mantle is always the
        rest of the interior mass above the core (core_frac).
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
        Number of pressure points in the pressure-entropy (P-S) tables that Zalmoxis builds from
        PALEOS for Aragog and SPIDER.
    lookup_nS: int
        Number of entropy points in the pressure-entropy (P-S) tables that Zalmoxis builds from
        PALEOS for Aragog and SPIDER. In the solid table they cover the states from 300 K up.
        Zalmoxis adds points of the same entropy step for the colder states of the PALEOS solid
        table (v2 starts at 100 K), so that table has more entropy points than this number.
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
        mass fraction changes by this amount. A species counts only when its mass
        fraction at the last update was above 1e-6. H2 does not count with
        outgas.module = 'calliope' and dry_mantle = true, where the
        structure does not depend on it.
    update_interval: float
        Maximum time between structure updates [yr]. 0 switches off every
        routine update, including those that a change of melt fraction, temperature
        or composition triggers.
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
        core_frac refers to. A wet mantle needs a mantle_eos of 1
        component, MgSiO3.
    gas_pressure: str
        Pressure of the mantle between two structure solves, with Aragog. With ``'last_solve'``
        the mantle keeps the pressures of the last solve, so a surface pressure that changes
        acts on it at the next solve. With ``'follow'`` each mantle pressure changes with the
        surface pressure at every step, ``P(r) = P_solve(r) + P_surf(now) - P_surf(solve)``; the
        masses, the radii and a ``core_module`` core keep the values of the solve. ``'follow'`` needs
        ``interior_struct.module = 'zalmoxis'``, ``interior_energetics.module = 'aragog'`` and
        ``interior_energetics.const_properties = false``. A resume that changes the recorded value
        is refused unless ``interior_energetics.aragog.allow_resume_law_change`` is true.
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
    ice_layer_eos = field(default=None, converter=none_if_none, validator=no_ice_layer)

    mushy_zone_factor: float = field(default=0.8, validator=(ge(0.7), le(1.0)))
    brg_entropy: str = field(default='debye893', validator=in_(('debye893', 'paleos')))
    melt_heat: str = field(default='paleos', validator=in_(('paleos', 'twostate')))
    liquidus_curve: str = field(default='flat', validator=in_(('flat', 'exact')))
    mantle_melting_curve: str = field(
        default='paleos', validator=in_(('paleos', 'equilibrium'))
    )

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
    # Composition trigger: relative change of the dissolved H2O or H2 mass fraction of the
    # mantle since the last structure update. Pairs with the T_magma and Phi triggers above.
    update_dw_comp_abs: float = field(default=0.05, validator=(gt(0), lt(1)))
    update_stale_ceiling: float = field(default=2.5e4, validator=ge(0))

    # Mesh smoothing
    mesh_max_shift: float = field(default=0.05, validator=(gt(0), lt(1)))
    mesh_convergence_interval: float = field(default=10.0, validator=gt(0))

    # Pre-main-loop equilibration (CALLIOPE + Zalmoxis convergence)
    equilibrate_init: bool = field(default=True)
    equilibrate_max_iter: int = field(default=15, validator=ge(1))
    equilibrate_tol: float = field(default=0.01, validator=gt(0))

    # A wet structure is solved again until it holds the dissolved mass of the outgassing within
    # 1 % (interior_struct/held_volatiles.py); a dry one uses the solid and liquid tables alone.
    dry_mantle: bool = field(default=True)

    # Mantle pressure between two structure solves (interior_struct/gas_pressure.py)
    gas_pressure: str = field(default='last_solve', validator=in_(('last_solve', 'follow')))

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
        Specific heat capacity of the planet's core [J kg-1 K-1]. 'self' takes
        450 J kg-1 K-1 (not available with module = 'spider').
    melting_dir: str
        Melting curve name in FWL_DATA. Required for the SPIDER structure
        module and for any run without a PALEOS table set; not read with
        module = 'zalmoxis' and a single PALEOS mantle EOS. With module =
        'dummy' and a PALEOS mantle EOS, Aragog requires it but the solve uses the PALEOS set.
        A run stops with MeltingCurveRangeError when the mantle reaches a pressure outside
        the valid range of the set (Reference, Melting curves).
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
                'brg_entropy',
                'melt_heat',
                'liquidus_curve',
                'mantle_melting_curve',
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
                'mesh_max_shift',
                'mesh_convergence_interval',
                'gas_pressure',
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
