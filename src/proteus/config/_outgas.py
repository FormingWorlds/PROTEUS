from __future__ import annotations

import math
import sys
import warnings

from attrs import define, field, fields, validators

from ._converters import none_if_none

# atmodeller names a species by its Hill formula; these PROTEUS gases differ.
_ATMODELLER_NAME = {'NH3': 'H3N', 'SO2': 'O2S'}


def _key(default=None):
    """An atmodeller catalogue key: a string, or 'none' for None."""
    return field(
        default=default,
        converter=none_if_none,
        validator=validators.optional(validators.instance_of(str)),
    )


def _drop_solver_mode(value):
    """Warn on a set outgas.atmodeller.solver_mode and ignore it."""
    if value not in (None, 'none'):
        warnings.warn(
            'outgas.atmodeller.solver_mode is deprecated and ignored: atmodeller 2 has one '
            'solver; remove the key.',
            FutureWarning,
            stacklevel=4,
        )
    return None


def _atmodeller_keys_known(instance, attribute, value):
    """With module 'atmodeller', refuse an EOS or solubility key the species does not have.

    The keys are read from the installed atmodeller; without it the check is skipped and
    the run stops at its import.
    """
    if instance.module != 'atmodeller':
        return
    try:
        from atmodeller import get_eos_models, get_solubility_models
    except ImportError:
        return
    for prefix, catalogue in (
        ('eos', get_eos_models()),
        ('solubility', get_solubility_models()),
    ):
        for f in (f for f in value.__attrs_attrs__ if f.name.startswith(prefix + '_')):
            key = getattr(value, f.name)
            gas = f.name.removeprefix(prefix + '_')
            valid = sorted(
                k for k in catalogue if k.startswith(_ATMODELLER_NAME.get(gas, gas) + '_')
            )
            if key is not None and key not in valid:
                raise ValueError(
                    f'outgas.atmodeller.{f.name} = {key!r} is not an atmodeller {prefix} key of '
                    f'{gas}; valid keys: {valid + ["none"]}'
                )


def _reject_enabled_binodal(instance, attribute, value):
    """Reject `h2_binodal = true` until the feature is production ready.

    `apply_binodal_h2` overwrites the H2 split of the chemistry solve with the miscibility
    model of Rogers et al. (2025) and leaves the other gases as they were. The laws of
    `outgas.calliope.solubility_H2` dissolve H2 inside the chemistry solve instead.
    """
    if value:
        raise ValueError(
            '`outgas.h2_binodal = true` is not yet supported: the H2-silicate '
            'binodal partitioning (Rogers et al. 2025) is not production '
            'ready. Keep `h2_binodal = false`; `outgas.calliope.solubility_H2` '
            'names the laws that dissolve H2 in the melt.'
        )


def _h2_law_acts(instance, attribute, value):
    """Refuse an H2 law that cannot act in a CALLIOPE run: no solubility or no H2 in the gas."""
    law = value.solubility_H2
    if instance.module != 'calliope' or law == 'none':
        return
    for name in ('solubility', 'include_H2'):
        if not getattr(value, name):
            raise ValueError(
                f'outgas.calliope.solubility_H2 = {law!r} needs outgas.calliope.{name} = true'
            )


@define
class Calliope:
    """Module parameters for Calliope.

    Attributes
    ----------
    include_H2O: bool
        If True, include H2O.
    include_CO2: bool
        If True, include CO2.
    include_N2: bool
        If True, include N2.
    include_S2: bool
        If True, include S2.
    include_SO2: bool
        If True, include SO2.
    include_H2S: bool
        If True, include H2S.
    include_NH3: bool
        If True, include NH3.
    include_H2: bool
        If True, include H2.
    include_CH4: bool
        If True, include CH4.
    include_CO: bool
        If True, include CO.
    include_He: bool
        If True, include He (noble gas; budget set in planet.elements).
    include_Ne: bool
        If True, include Ne (noble gas; budget set in planet.elements).
    include_Ar: bool
        If True, include Ar (noble gas; budget set in planet.elements).
    include_Kr: bool
        If True, include Kr (noble gas; budget set in planet.elements).
    include_Xe: bool
        If True, include Xe (noble gas; budget set in planet.elements).
    solubility: bool
        Enable solubility of volatiles into melt.
    solubility_H2: str
        Law of the H2 dissolved in the melt. 'none' keeps H2 in the gas. 'basalt_chaudhari25'
        rests on basalt melt at about 1673 K and does not change with temperature.
        'basalt_gilmore26' combines basalt data with simulations of H2 in MgSiO3 melt from 2 to
        10 GPa; hotter melt dissolves more. In a CALLIOPE run a law needs CALLIOPE 26.12.23 or
        newer, solubility = true and include_H2 = true, and is refused with
        outgas.lid_seal.enabled = true. The structure gives the dissolved H2 no volume.
    melt_oxygen: str
        O that sulfur and nitrogen set free when they dissolve in the melt. 'sulfide_nitride'
        counts 1 O per sulfide S and 1.5 O per nitride N, 'sulfide' the first alone, and 'none'
        neither. This O joins the volatiles, so the O budget of a run and its fO2 follow it.
        A resumed run keeps the setting it started with. outgas.lid_seal.enabled = true needs
        'none'.
    nguess: int
        Number of initial guesses in the first search. If CALLIOPE exhausts
        them without a result, PROTEUS retries once with 10 times this limit.
        Both searches use seed 42. A fixed-offset search can return a fallback
        outside an element tolerance. This counts as a result.
    nsolve: int
        Limit on function evaluations per root search with fsolve.
    p_guess_max: float
        Upper bound [bar] for random partial pressure guesses. This applies
        to the first draw without a previous solution and to subsequent draws
        after failed attempts. It does not bound the solution pressure.
    """

    include_H2O: bool = field(default=True)
    include_CO2: bool = field(default=True)
    include_N2: bool = field(default=True)
    include_S2: bool = field(default=True)
    include_SO2: bool = field(default=True)
    include_H2S: bool = field(default=True)
    include_NH3: bool = field(default=True)
    include_H2: bool = field(default=True)
    include_CH4: bool = field(default=True)
    include_CO: bool = field(default=True)
    # Noble gases are opt-in and default off, so a run with no noble budget is
    # unchanged. A noble gas contributes to the solve only when its flag is
    # true and its element budget in planet.elements is positive.
    include_He: bool = field(default=False)
    include_Ne: bool = field(default=False)
    include_Ar: bool = field(default=False)
    include_Kr: bool = field(default=False)
    include_Xe: bool = field(default=False)
    solubility: bool = field(default=True)
    solubility_H2: str = field(
        default='none',
        validator=validators.in_(('none', 'basalt_chaudhari25', 'basalt_gilmore26')),
    )
    melt_oxygen: str = field(
        default='sulfide_nitride',
        validator=validators.in_(('none', 'sulfide', 'sulfide_nitride')),
    )
    nguess: int = field(default=int(1e3), validator=validators.gt(0))
    nsolve: int = field(default=int(3e3), validator=validators.gt(0))
    # Default 1e5 bar mirrors CALLIOPE's P_GUESS_MAX_BAR (so the default leaves
    # the cold-start draw unchanged); the 1e7 upper bound mirrors CALLIOPE's
    # P_CEILING_BAR solver box, above which a raised ceiling is unreachable
    # (the solver rejects roots beyond the box). The le() bound also rejects inf.
    p_guess_max: float = field(
        default=1.0e5, validator=validators.and_(validators.gt(0), validators.le(1.0e7))
    )

    def is_included(self, vol: str) -> bool:
        """Helper method for getting flag if `vol` is included in outgassing."""
        return getattr(self, f'include_{vol}')


@define
class Atmodeller:
    """Module parameters for Atmodeller (Bower+2025, ApJ 995:59).

    JAX-based volatile partitioning with real gas EOS, non-ideal
    solubility laws, and condensation. Replaces CALLIOPE for
    thermodynamically consistent magma-atmosphere equilibrium.

    Each solubility and EOS key must be an atmodeller key of that species
    (``atmodeller.get_solubility_models()``, ``atmodeller.get_eos_models()``, keyed by
    the Hill formula, so NH3 is ``H3N_...`` and SO2 is ``O2S_...``); with
    ``outgas.module = 'atmodeller'`` another key is refused at load.

    Attributes
    ----------
    solver_mode : str
        Deprecated and ignored: atmodeller 2 has one solver. A set value warns.
    solver_max_steps : int
        Maximum iterations for the root-finder.
    solver_multistart : int
        Maximum number of attempts per solve (atmodeller's ``max_starts``). atmodeller
        perturbs a start that fails and tries again, up to this many times, so a
        larger value costs time only on a solve that does not converge at once. A
        solve that still fails raises.
    include_condensates : bool
        Enable condensed phases in the equilibrium: every condensate atmodeller
        provides for the outgassing elements, which are graphite (C), sulfur (S),
        water (H2O) and sulfuric acid (H2O4S). Each joins a solve when its elements
        have budgets; outside the temperature range of its data atmodeller makes it
        unstable.
    solubility_H2O : str
        Solubility law for H2O. See atmodeller.solubility.library.
    solubility_CO2 : str
        Solubility law for CO2.
    solubility_H2 : str
        Solubility law for H2.
    solubility_N2 : str
        Solubility law for N2.
    solubility_S2 : str
        Solubility law for S2.
    solubility_CO : str
        Solubility law for CO. 'none' = no solubility.
    solubility_CH4 : str
        Solubility law for CH4. 'none' = no solubility.
    eos_H2O : str
        Real gas EOS for H2O. 'none' = ideal gas.
    eos_CO2 : str
        Real gas EOS for CO2. 'none' = ideal gas.
    eos_H2 : str
        Real gas EOS for H2. 'none' = ideal gas.
    eos_CH4 : str
        Real gas EOS for CH4. 'none' = ideal gas.
    eos_CO : str
        Real gas EOS for CO. 'none' = ideal gas.
    eos_N2 : str
        Real gas EOS for N2. 'none' = ideal gas.
    eos_NH3 : str
        Real gas EOS for NH3 (keys H3N_...). 'none' = ideal gas.
    eos_S2 : str
        Real gas EOS for S2. 'none' = ideal gas.
    eos_SO2 : str
        Real gas EOS for SO2 (keys O2S_...). 'none' = ideal gas.
    eos_H2S : str
        Real gas EOS for H2S. 'none' = ideal gas.
    eos_O2 : str
        Real gas EOS for O2. 'none' = ideal gas.
    eos_He : str
        Real gas EOS for He. 'none' = ideal gas.
    eos_Ne : str
        Real gas EOS for Ne. 'none' = ideal gas.
    eos_Ar : str
        Real gas EOS for Ar. 'none' = ideal gas.
    eos_Kr : str
        Real gas EOS for Kr. 'none' = ideal gas.
    eos_Xe : str
        Real gas EOS for Xe. 'none' = ideal gas.
    """

    solver_mode: str | None = field(default=None, converter=_drop_solver_mode)
    solver_max_steps: int = field(default=1024, validator=validators.gt(0))
    solver_multistart: int = field(default=50, validator=validators.gt(0))
    include_condensates: bool = field(default=True)
    solubility_H2O: str | None = _key('H2O_peridotite_sossi23')
    solubility_CO2: str | None = _key('CO2_basalt_dixon95')
    solubility_H2: str | None = _key('H2_basalt_hirschmann12')
    solubility_N2: str | None = _key('N2_basalt_dasgupta22')
    solubility_S2: str | None = _key('S2_sulfide_basalt_boulliung23')
    solubility_CO: str | None = _key('CO_basalt_yoshioka19')
    solubility_CH4: str | None = _key('CH4_basalt_ardia13')
    eos_H2O: str | None = _key()
    eos_CO2: str | None = _key()
    eos_H2: str | None = _key()
    eos_CH4: str | None = _key()
    eos_CO: str | None = _key()
    eos_N2: str | None = _key()
    eos_NH3: str | None = _key()
    eos_S2: str | None = _key()
    eos_SO2: str | None = _key()
    eos_H2S: str | None = _key()
    eos_O2: str | None = _key()
    eos_He: str | None = _key()
    eos_Ne: str | None = _key()
    eos_Ar: str | None = _key()
    eos_Kr: str | None = _key()
    eos_Xe: str | None = _key()


@define
class Lavatmos:
    """Module parameters for LavAtmos rock vapourisation.

    Attributes
    ----------
    T_min: float
        Lower bound [K] on the surface temperature that LavAtmos uses: the
        vapourisation runs at max(T_min, T_magma).
    melt_comp_name: str
        Name of the melt composition file, a CSV file without its extension
        in the `input/lava_compositions` folder of `LAVA_DIR`.
    P_melt: float
        Pressure used for melt activities [bar].
    xatol: float
        Absolute tolerance of the LavAtmos fO2 solve, passed to LavAtmos as
        its `xatol` argument.
    fO2_buffer_model: str
        IW buffer model used for LavAtmos fO2 solve. One of 'oneill', 'fischer'.
    """

    T_min: float = field(default=1500.0, validator=validators.gt(0.0))
    melt_comp_name: str = field(default='BSE_palm')
    P_melt: float = field(default=0.01, validator=validators.gt(0.0))
    xatol: float = field(default=1e-5, validator=validators.gt(0.0))
    fO2_buffer_model: str = field(
        default='oneill', validator=validators.in_(('oneill', 'fischer'))
    )


def _real(value) -> bool:
    """Whether ``value`` is an int or float in the float range, not a bool (TOML ``true``)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return isinstance(value, float) or abs(value) <= sys.float_info.max


def _finite_positive(instance, attribute, value):
    """A finite real number above 0."""
    if not (_real(value) and math.isfinite(value) and value > 0):
        raise ValueError(f'{attribute.name} must be a finite number > 0, got {value!r}')


def _fraction_open(instance, attribute, value):
    """A real number in (0, 1)."""
    if not (_real(value) and 0 < value < 1):
        raise ValueError(f'{attribute.name} must be a number in (0, 1), got {value!r}')


def _delta_open(instance, attribute, value):
    """outgas.lid_seal.delta_open [m]: None, or a thickness in (0, delta_close]."""
    if value is None:
        return
    if not (_real(value) and 0 < value <= instance.delta_close):
        raise ValueError(
            f'delta_open must be None or a number in (0, delta_close = '
            f'{instance.delta_close}], got {value!r}'
        )


def _phi_open(instance, attribute, value):
    """outgas.lid_seal.phi_open [1]: None (then phi_close + 0.05 must be below 1), or a number in [phi_close, 1)."""
    if value is None:
        if instance.phi_close + PHI_OPEN_BAND >= 1:
            raise ValueError(
                f'phi_open = None gives phi_close + {PHI_OPEN_BAND} = '
                f'{instance.phi_close + PHI_OPEN_BAND}, which must be below 1'
            )
        return
    if not (_real(value) and instance.phi_close <= value < 1):
        raise ValueError(
            f'phi_open must be None or a number in [phi_close = {instance.phi_close}, 1), '
            f'got {value!r}'
        )


def _tau_leak(instance, attribute, value):
    """A real number > 0 with a finite rate 1/tau_leak; inf allowed, NaN refused."""
    if not (_real(value) and value > 0 and math.isfinite(1.0 / value)):
        raise ValueError(
            f'tau_leak must be a number > 0 with a finite 1/tau_leak (inf allowed), got {value!r}'
        )


def _unit_interval(instance, attribute, value):
    """A real number in [0, 1]."""
    if not (_real(value) and 0 <= value <= 1):
        raise ValueError(f'{attribute.name} must be a number in [0, 1], got {value!r}')


def _finite_nonnegative(instance, attribute, value):
    """A finite real number >= 0."""
    if not (_real(value) and math.isfinite(value) and value >= 0):
        raise ValueError(f'{attribute.name} must be a finite number >= 0, got {value!r}')


def _phi_solid(instance, attribute, value):
    """outgas.lid_seal.phi_solid [1]: a real number in (0, phi_close)."""
    if not (_real(value) and 0 < value < instance.phi_close):
        raise ValueError(
            f'phi_solid must be a number in (0, phi_close = {instance.phi_close}), got {value!r}'
        )


PHI_OPEN_BAND = 0.05


@define
class LidSeal:
    """Volatiles held in the melt under a closed crust (``proteus.outgas.lid_seal``).

    Attributes
    ----------
    enabled: bool
        Whether a crust can seal the melt inventory from the atmosphere.
    delta_close: float
        Crust thickness [m] at or above which the seal can close.
    phi_close: float
        Melt fraction [1] of the top mesh cell below which the seal can close.
    delta_open: float or None
        Crust thickness [m] below which a closed seal opens; `none` means
        `0.5 delta_close`.
    phi_open: float or None
        Top-cell melt fraction [1] at or above which a closed seal opens; `none`
        means `phi_close + 0.05`.
    tau_leak: float
        Positive relaxation time [yr] towards equilibrium with the atmosphere.
        Its reciprocal must be finite.
        With inf, only volcanism can release gas through the seal.
    chi_d: float
        Degassing efficiency [1] of the melt that reaches the crust (Schaefer &
        Sasselov (2015)[^cite-schaefer2015], Table 3).
    crust_rate: float
        Mass of melt that reaches the crust per year [kg yr-1].
    phi_solid: float
        Melt fraction [1]. An open seal uses the thickness of the active
        sub-grid lid. Without that lid, it counts consecutive cells from
        the surface with melt fractions below this value as crust.
        A closed seal that reads the mesh uses ``phi_open`` instead.
        No new crust forms when the global melt fraction is below ``phi_solid``.
    """

    enabled: bool = field(default=False)
    # Untyped, as orbit.parameterized.sma_final: cattrs would turn a TOML true into 1.0.
    delta_close = field(default=1e4, validator=_finite_positive)
    phi_close = field(default=0.3, validator=_fraction_open)
    delta_open = field(default=None, validator=_delta_open, converter=none_if_none)
    phi_open = field(default=None, validator=_phi_open, converter=none_if_none)
    tau_leak = field(default=math.inf, validator=_tau_leak)
    chi_d = field(default=0.02, validator=_unit_interval)
    crust_rate = field(default=0.0, validator=_finite_nonnegative)
    phi_solid = field(default=1e-3, validator=_phi_solid)

    @property
    def delta_open_value(self) -> float:
        """Crust thickness [m] below which a closed seal opens."""
        return 0.5 * self.delta_close if self.delta_open is None else float(self.delta_open)

    @property
    def phi_open_value(self) -> float:
        """Top-cell melt fraction [1] at or above which a closed seal opens."""
        return self.phi_close + PHI_OPEN_BAND if self.phi_open is None else float(self.phi_open)


@define
class Outgas:
    """Outgassing parameters (fO2) and included volatiles.

    Attributes
    ----------
    module: str
        Outgassing module to be used. Choices: 'calliope', 'atmodeller', 'dummy'.
    fO2_shift_IW: float
        Offset from the iron-wüstite buffer [dex]. The default oxygen law
        (planet.fO2_source = 'from_O_budget', O_mode = 'ic_chemistry') sets
        the free oxygen budget at this offset in a fully molten mantle at
        planet.elements.O_seed_T (2173 K). With planet.elements.O_seed_at =
        'start' or if the reference solve fails, it uses the start state.
        With an explicit oxygen budget the offset is an initial guess.
        With planet.fO2_source = 'user_constant' the offset stays fixed.
        With planet.fO2_source = 'from_mantle_redox' the Fe3+/Fe2+ ratio
        in the melt sets the offset. Dummy outgassing imposes no buffer.
    mass_thresh: float
        Minimum threshold for element mass [kg]. atmodeller leaves H, C, N or S at or
        below it out of its solve and books them in the melt. Escape sets a non-noble
        element whose reachable mass is below it to its unreachable mass; noble gases are
        exempt. A run with a low
        params.stop.escape.p_stop uses a lower threshold for a thin atmosphere
        ([rule](https://proteus-framework.org/PROTEUS/Explanations/outgas.html#the-mass-threshold-of-a-thin-atmosphere)).
        The steps on which this escape floor is off, and the exemption of O under
        planet.fO2_source = 'from_O_budget', are in
        [Mass that the escape floor removes](https://proteus-framework.org/PROTEUS/Explanations/outgas.html#mass-that-the-escape-floor-removes).
        CALLIOPE also uses it as the absolute mass tolerance [kg] of its equilibrium solve.
    h2_binodal: bool
        Enable binodal-controlled H2 partitioning between atmosphere and
        magma ocean with the H2-MgSiO3 miscibility model of Rogers et al. (2025)[^cite-rogers2025].
        Not available yet: `true` is rejected when the config loads.
    T_floor: float
        Temperature floor [K]. The outgassing temperature is clamped to
        this value from below for the chemistry solve and the target masses.
    prevent_desaturation: bool
        Whether condensed mass leaves the outgassing system for good. With
        `false`, each solve re-equilibrates the whole inventory, so a condensate can
        re-vapourise as conditions change. With `true`, the mass held in each
        `{e}_kg_condensed` reservoir is withheld from the chemistry, from escape and
        from the desiccation gate, and the reservoir can only grow: a condensed
        layer can only get thicker. Each condensate's `{X}_cd_activity` is then the
        saturation of the inventory left in the solve, so it can fall below 1 while
        its layer is held. Only atmodeller with `outgas.atmodeller.include_condensates`
        forms condensates: with another backend, or with atmodeller and its
        condensates off, the flag holds nothing, and a warning at config load says
        so.
    solver_rtol: float
        Relative tolerance [1] of the CALLIOPE and atmodeller equilibrium
        solvers. It is also the relative tolerance of the per-element mass
        closure check that runs after each outgassing step while trapping is on.
    solver_atol: float
        Absolute tolerance of the equilibrium solvers: CALLIOPE takes it as
        `xtol` of its root solve, atmodeller as `atol`. Unused by the dummy
        module.
    spherical_mass: bool
        Which gas mass belongs to a surface pressure. `true` takes the hydrostatic shell of the
        AGNI column, which usually holds more gas than a flat layer and so lowers the surface
        pressure of a given gas mass. `false` takes a flat layer. A run also takes a flat layer
        with atmodeller, with another atmosphere module than AGNI, and for a column whose mass
        depends on where it ends (`atm_extended`). The helpfile column `atm_mass_factor_used`
        gives the ratio of the gas mass to that of a flat layer.
    trap_mode: str
        Solid-phase volatile trapping during mantle crystallisation.
        Choices: 'none' (off), 'front' (F_tl from the drainage of melt
        across the freezing front the interior solver resolves) and 'layers'
        (every node buries the volatiles of its pore melt when it enters the
        mush, drains that melt through the nodes above it, and locks what is
        left when it reaches `trap_phi_min`; the chemistry then dissolves into
        the melt of the liquid nodes alone, and a node that melts returns what
        it holds). Both schemes need
        `interior_energetics.module = 'aragog'`. The disaggregation melt
        fraction that tops the front is `interior_energetics.rfront_loc`,
        the melt fraction of the solver's own rheological transition, not a
        separate field.
    trap_phi_min: float
        Porosity below which a node counts as solid [1]. Needed because
        the density-derived porosity never reaches exactly zero.
    trap_mush_log10visc: float
        Log10 viscosity of the mush matrix [log10(Pa s)], entering the
        matrix deformation time. A value above zero sets it for every node.
        Zero or below, the default, takes the viscosity Aragog gives each
        node, its log-linear blend of the solid and melt viscosities over the
        rheological transition, so the matrix weakens with melt as the
        solver's does. The layer scheme compacts each node with its own value; the front
        scheme takes their harmonic mean over the front, weighted by
        thickness.
    trap_mixing: bool
        Mix the volatiles buried in the mush of the layer scheme with each
        other and with the magma ocean, with the eddy diffusivity of the
        interior solver, after the drainage of each step. Off leaves the
        drainage alone to move them. Used with `trap_mode = 'layers'` only.
    trap_n_front_min: int
        Fewest nodes a freezing front must span before its drainage is
        integrated rather than bounded above.
    trap_max_front_fraction: float
        Largest fraction of the mantle thickness the front may occupy
        before its drainage is bounded above instead of integrated [1].
        The default of 1 sets no limit: where percolation controls the
        drainage, the retained fraction depends on the ratio of drainage
        speed to front speed and not on the front thickness, and a thicker
        front only lengthens the residence time.
    D_const_H2O: float
        Crystal/melt partition coefficient of H2O [1], D = w_solid / w_liquid.
    D_const_CO2: float
        Crystal/melt partition coefficient of CO2 [1], D = w_solid / w_liquid.
    D_const_O2: float
        Crystal/melt partition coefficient of O2 [1], D = w_solid / w_liquid.
    D_const_H2: float
        Crystal/melt partition coefficient of H2 [1], D = w_solid / w_liquid.
    D_const_CH4: float
        Crystal/melt partition coefficient of CH4 [1], D = w_solid / w_liquid.
    D_const_CO: float
        Crystal/melt partition coefficient of CO [1], D = w_solid / w_liquid.
    D_const_N2: float
        Crystal/melt partition coefficient of N2 [1], D = w_solid / w_liquid.
    D_const_NH3: float
        Crystal/melt partition coefficient of NH3 [1], D = w_solid / w_liquid.
    D_const_S2: float
        Crystal/melt partition coefficient of S2 [1], D = w_solid / w_liquid.
    D_const_SO2: float
        Crystal/melt partition coefficient of SO2 [1], D = w_solid / w_liquid.
    D_const_H2S: float
        Crystal/melt partition coefficient of H2S [1], D = w_solid / w_liquid.
    calliope: Calliope
        Parameters for CALLIOPE module.
    atmodeller: Atmodeller
        Parameters for atmodeller module.
    vapourise: bool
        Enable rock vapourisation via LavAtmos/ThermoEngineLite. Requires
        `LAVA_DIR` and `FC_DIR` to be set; see the optional modules
        installation guide. LavAtmos parameters are set in `outgas.lavatmos`.
    lavatmos: Lavatmos
        Parameters for the LavAtmos rock-vapour module.
    lid_seal: LidSeal
        Volatiles held in the melt under a closed crust, and their leak.
    """

    module: str = field(
        default='calliope', validator=validators.in_(('calliope', 'atmodeller', 'dummy'))
    )
    fO2_shift_IW: float = field(
        default=2.0, validator=[validators.ge(-12.0), validators.le(12.0)]
    )

    mass_thresh: float = field(default=1e16, validator=validators.gt(0.0))
    # H2-silicate binodal partitioning (Rogers et al. 2025). Not yet
    # production ready: the H2 mass-fraction definition for multi-species
    # inventories and the coupling to the structure side are unsettled,
    # so enabling the flag is rejected at config load.
    h2_binodal: bool = field(
        default=False,
        validator=_reject_enabled_binodal,
    )

    # Shared solver parameters (calliope + atmodeller)
    T_floor: float = field(default=700.0, validator=validators.gt(0.0))
    solver_rtol: float = field(default=1e-4, validator=validators.gt(0.0))
    solver_atol: float = field(default=1e-6, validator=validators.gt(0.0))

    # Condensed mass removed from the chemistry once formed, so it cannot re-vapourise
    prevent_desaturation: bool = field(default=False)

    # Gas mass of the shell that AGNI solves, not of a flat layer
    spherical_mass: bool = field(default=True)

    # Solid-phase volatile trapping, run before and apart from the chemistry solve,
    # so it sits beside T_floor rather than under [outgas.calliope]. The default
    # 'none' leaves a run as it was without trapping.
    trap_mode: str = field(
        default='none', validator=validators.in_(('none', 'front', 'layers'))
    )

    # Drainage-integral parameters of the front scheme, which computes the
    # trapped melt fraction from the front the interior solver resolves.
    trap_phi_min: float = field(
        default=0.01, validator=[validators.gt(0.0), validators.lt(1.0)]
    )
    trap_mush_log10visc: float = field(default=-1.0)
    trap_mixing: bool = field(default=True)
    trap_n_front_min: int = field(default=3, validator=validators.ge(2))
    trap_max_front_fraction: float = field(
        default=1.0, validator=[validators.gt(0.0), validators.le(1.0)]
    )

    # Crystal/melt partition coefficients D = w_solid / w_liquid. Only water enters
    # the lattice appreciably (Hauri, Gaetani & Green 2006; Hirschmann et al.
    # 2016); the other species are buried with the interstitial melt alone.
    D_const_H2O: float = field(default=0.0017, validator=validators.ge(0.0))
    D_const_CO2: float = field(default=0.0, validator=validators.ge(0.0))
    D_const_O2: float = field(default=0.0, validator=validators.ge(0.0))
    D_const_H2: float = field(default=0.0, validator=validators.ge(0.0))
    D_const_CH4: float = field(default=0.0, validator=validators.ge(0.0))
    D_const_CO: float = field(default=0.0, validator=validators.ge(0.0))
    D_const_N2: float = field(default=0.0, validator=validators.ge(0.0))
    D_const_NH3: float = field(default=0.0, validator=validators.ge(0.0))
    D_const_S2: float = field(default=0.0, validator=validators.ge(0.0))
    D_const_SO2: float = field(default=0.0, validator=validators.ge(0.0))
    D_const_H2S: float = field(default=0.0, validator=validators.ge(0.0))

    calliope: Calliope = field(factory=Calliope, validator=_h2_law_acts)
    atmodeller: Atmodeller = field(factory=Atmodeller, validator=_atmodeller_keys_known)
    lavatmos: Lavatmos = field(factory=Lavatmos)
    lid_seal: LidSeal = field(factory=LidSeal)

    # LavAtmos / silicate coupling is opt-in: default to disabled.
    vapourise: bool = field(default=False)


# Thematic grouping for the generated configuration reference. Each entry is
# ``(heading, qualifier, option names)``; a heading of ``None`` renders the section's opening
# table with no heading of its own. Order here is the order on the page; eos_* keep field order.
DOC_GROUPS = {
    'Calliope': (
        (
            'Species',
            'H2O, CO2, N2 and S2 are required',
            (
                'include_H2O',
                'include_CO2',
                'include_N2',
                'include_S2',
                'include_SO2',
                'include_H2S',
                'include_NH3',
                'include_H2',
                'include_CH4',
                'include_CO',
                'include_He',
                'include_Ne',
                'include_Ar',
                'include_Kr',
                'include_Xe',
            ),
        ),
        (
            'Solver',
            None,
            ('solubility', 'solubility_H2', 'melt_oxygen', 'nguess', 'nsolve', 'p_guess_max'),
        ),
    ),
    'Atmodeller': (
        (
            None,
            None,
            (
                'solver_mode',
                'solver_max_steps',
                'solver_multistart',
                'include_condensates',
            ),
        ),
        (
            'Solubility laws',
            'set to `"none"` to disable dissolution for a species',
            (
                'solubility_H2O',
                'solubility_CO2',
                'solubility_H2',
                'solubility_N2',
                'solubility_S2',
                'solubility_CO',
                'solubility_CH4',
            ),
        ),
        (
            'Real gas EOS',
            'set to `"none"` for ideal gas',
            tuple(f.name for f in fields(Atmodeller) if f.name.startswith('eos_')),
        ),
    ),
}
