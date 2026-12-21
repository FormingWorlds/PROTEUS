from __future__ import annotations

import math

from attr.validators import ge, gt, in_, le, lt, optional
from attrs import define, field

from ._converters import none_if_none

# Range [K] of the reference seed temperature: the calibrated range of the IW buffer fit.
O_SEED_T_RANGE = (1000.0, 3000.0)


def _validate_O_seed_T(instance, attribute, value):
    """Reference seed temperature [K]: a number inside ``O_SEED_T_RANGE``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f'planet.elements.O_seed_T must be a temperature in K, got {value!r}')
    lo, hi = O_SEED_T_RANGE
    if not lo <= value <= hi:
        raise ValueError(
            f'planet.elements.O_seed_T = {value} K lies outside {lo:.0f}-{hi:.0f} K, '
            'the calibrated range of the IW buffer fit'
        )


@define
class Elements:
    """Initial volatile inventory by element abundances.

    Each element has a mode (how the budget is specified) and a budget (the value).

    H_mode options:
        'oceans': H_budget in Earth oceans (1 EO ~ 1.55e20 kg H).
        'ppmw': H_budget in ppmw relative to volatile_reservoir mass.
        'kg': H_budget in kg (absolute).

    C_mode / N_mode / S_mode options:
        'C/H' / 'N/H' / 'S/H': budget is mass ratio to H.
        'ppmw': budget in ppmw relative to volatile_reservoir mass.
        'kg': budget in kg (absolute).

    O_mode options (whole-planet oxygen accounting, see issue #677):
        'ppmw': O_budget in ppmw relative to volatile_reservoir mass.
        'kg': O_budget in kg (absolute).
        'FeO_mantle_wt_pct': O_budget interpreted as mantle FeO weight
            percent; converted to kg-of-O via M_O/M_FeO = 0.2227.
            Unit-of-convenience for petrologists. Does NOT change the
            mantle EOS density (PALEOS still assumes its built-in FeO
            content); the user-supplied wt% only sets the atmospheric
            and dissolved O budget that PROTEUS carries through the
            mass-balance bookkeeping.
        'ic_chemistry': do not pre-populate O_kg_total; let the first
            outgas call (CALLIOPE / atmodeller) populate it from the
            fO2-buffered equilibrium given the H/C/N/S budgets at IC.
            The O inventory is then defined entirely by the chemistry
            solver rather than a user-supplied budget. With
            ``fO2_source = 'from_O_budget'`` the O of that first call is
            the O budget of the run (the fO2 start mode).

    use_metallicity: when True, C/N/S are scaled from solar metallicity
    relative to H, overriding C_mode/N_mode/S_mode settings.

    Attributes
    ----------
    H_mode: str
        How H_budget is interpreted: 'oceans', 'ppmw', 'kg'.
    H_budget: float
        Hydrogen inventory value (units depend on H_mode).
    C_mode: str
        How C_budget is interpreted: 'C/H', 'ppmw', 'kg'.
    C_budget: float
        Carbon inventory value (units depend on C_mode).
    N_mode: str
        How N_budget is interpreted: 'N/H', 'ppmw', 'kg'.
    N_budget: float
        Nitrogen inventory value (units depend on N_mode).
    S_mode: str
        How S_budget is interpreted: 'S/H', 'ppmw', 'kg'.
    S_budget: float
        Sulfur inventory value (units depend on S_mode).
    O_mode: str
        How O_budget is interpreted: 'ppmw', 'kg', 'FeO_mantle_wt_pct',
        'ic_chemistry'. With 'ic_chemistry' the O comes from the chemistry at
        outgas.fO2_shift_IW; with fO2_source = 'from_O_budget' the first outgassing
        call sets the O budget.
    O_budget: float
        Oxygen inventory value (units depend on O_mode). Ignored when
        O_mode = 'ic_chemistry'.
    O_seed_at: str
        State at which the fO2 start mode (fO2_source = 'from_O_budget', O_mode =
        'ic_chemistry') takes its O budget at outgas.fO2_shift_IW. 'reference': the
        start row, fully molten and without condensates, at O_seed_T; the run then starts
        from that O at its own state. 'start': the start row as it is. A reference seed
        that fails falls back to the start row; T_O_seed records the temperature used.
    O_seed_T: float
        Reference seed temperature [K], 1000-3000 K and not below outgas.T_floor.
        Default 2173 K (see the Explanation page fO2 start mode). The CALLIOPE fits of
        the H2O and CO2 equilibrium constants cover 1500-3000 K.
    use_metallicity: bool
        Scale C/N/S from solar metallicity (overrides C/N/S mode+budget).
    metallicity: float
        Metallicity relative to solar, by mass (only if use_metallicity=True).
    He_mode: str
        How He_budget is interpreted: 'kg', 'ppmw' (relative to the volatile
        reservoir), or 'solar' (multiple of the protosolar He/H mass ratio).
    He_budget: float
        Helium inventory value (units depend on He_mode).
    Ne_mode: str
        As He_mode, for neon.
    Ne_budget: float
        Neon inventory value (units depend on Ne_mode).
    Ar_mode: str
        As He_mode, for argon.
    Ar_budget: float
        Argon inventory value (units depend on Ar_mode).
    Kr_mode: str
        As He_mode, for krypton.
    Kr_budget: float
        Krypton inventory value (units depend on Kr_mode).
    Xe_mode: str
        As He_mode, for xenon.
    Xe_budget: float
        Xenon inventory value (units depend on Xe_mode).
    """

    H_mode: str = field(default='oceans', validator=in_(('oceans', 'ppmw', 'kg')))
    H_budget: float = field(default=0.0, validator=ge(0))

    C_mode: str = field(default='C/H', validator=in_(('C/H', 'ppmw', 'kg')))
    C_budget: float = field(default=0.0, validator=ge(0))

    N_mode: str = field(default='N/H', validator=in_(('N/H', 'ppmw', 'kg')))
    N_budget: float = field(default=0.0, validator=ge(0))

    S_mode: str = field(default='S/H', validator=in_(('S/H', 'ppmw', 'kg')))
    S_budget: float = field(default=0.0, validator=ge(0))

    O_mode: str = field(
        default='ic_chemistry',
        validator=in_(('ppmw', 'kg', 'FeO_mantle_wt_pct', 'ic_chemistry')),
    )
    O_budget: float = field(default=0.0, validator=ge(0))
    O_seed_at: str = field(default='reference', validator=in_(('reference', 'start')))
    O_seed_T: float = field(default=2173.0, validator=_validate_O_seed_T)

    use_metallicity: bool = field(default=False)
    metallicity: float = field(default=1000.0, validator=ge(0))

    # Noble gases (He, Ne, Ar, Kr, Xe). Opt-in per gas: a gas contributes
    # only when its inclusion flag is set in outgas.calliope and its budget
    # is positive. Each mode is one of:
    #   'kg':    budget in kg (absolute).
    #   'ppmw':  budget in ppmw relative to volatile_reservoir mass.
    #   'solar': budget is a multiple of the protosolar X/H mass ratio, so
    #            the inventory is budget * (X/H)_solar * H_kg. A value of 1.0
    #            gives a protosolar noble gas complement, which is an
    #            upper-bound reference rather than a realistic planetary
    #            budget (planetary bodies are strongly noble-gas depleted).
    He_mode: str = field(default='kg', validator=in_(('kg', 'ppmw', 'solar')))
    He_budget: float = field(default=0.0, validator=ge(0))
    Ne_mode: str = field(default='kg', validator=in_(('kg', 'ppmw', 'solar')))
    Ne_budget: float = field(default=0.0, validator=ge(0))
    Ar_mode: str = field(default='kg', validator=in_(('kg', 'ppmw', 'solar')))
    Ar_budget: float = field(default=0.0, validator=ge(0))
    Kr_mode: str = field(default='kg', validator=in_(('kg', 'ppmw', 'solar')))
    Kr_budget: float = field(default=0.0, validator=ge(0))
    Xe_mode: str = field(default='kg', validator=in_(('kg', 'ppmw', 'solar')))
    Xe_budget: float = field(default=0.0, validator=ge(0))


@define
class GasPrs:
    """Initial volatile inventory set by partial pressures in atmosphere.

    Attributes
    ----------
    H2O: float
        Initial atmospheric partial surface pressure of H2O [bar].
    CO2: float
        Initial atmospheric partial surface pressure of CO2 [bar].
    N2: float
        Initial atmospheric partial surface pressure of N2 [bar].
    S2: float
        Initial atmospheric partial surface pressure of S2 [bar].
    SO2: float
        Initial atmospheric partial surface pressure of SO2 [bar].
    H2S: float
        Initial atmospheric partial surface pressure of H2S [bar].
    NH3: float
        Initial atmospheric partial surface pressure of NH3 [bar].
    H2: float
        Initial atmospheric partial surface pressure of H2 [bar].
    CH4: float
        Initial atmospheric partial surface pressure of CH4 [bar].
    CO: float
        Initial atmospheric partial surface pressure of CO [bar].
    """

    H2O: float = field(default=0, validator=ge(0))
    CO2: float = field(default=0, validator=ge(0))
    N2: float = field(default=0, validator=ge(0))
    S2: float = field(default=0, validator=ge(0))
    SO2: float = field(default=0, validator=ge(0))
    H2S: float = field(default=0, validator=ge(0))
    NH3: float = field(default=0, validator=ge(0))
    H2: float = field(default=0, validator=ge(0))
    CH4: float = field(default=0, validator=ge(0))
    CO: float = field(default=0, validator=ge(0))

    def get_pressure(self, s: str) -> float:
        """Helper method for getting the pressure for `vol` by string."""
        return getattr(self, s)


@define
class InteriorChem:
    """Options of the melt-redox tracker, the ``[planet.interior_chem]`` section.

    All of them are read only when ``planet.fO2_source = 'from_mantle_redox'``.

    Attributes
    ----------
    ferric_fraction_initial: float
        Initial ferric fraction Fe3+/FeT of the melt at the first
        tracker call, in (0, 1). Seeds the global Fe3+/Fe2+ reservoirs
        (``interior_chem/redox.py``, Step 1-2 / Eq 1-3). Default 0.1,
        the BSE-like value used by Schaefer et al. (2024)[^cite-schaefer2024]. Read only
        when ``planet.fO2_source = 'from_mantle_redox'``; ignored otherwise.
        The endpoints are excluded because the tracker forms the redox
        ratio f/(1-f), which is undefined at 1 and gives log10(0) at 0.
    metal_saturation: bool
        Whether the melt-redox tracker reacts a supersaturated melt to
        Fe-metal equilibrium (3FeO = 2FeO1.5 + Fe; ``interior_chem/redox.py``,
        Step 9, Schaefer et al. 2024 Section 2.7). Default False. When False
        no metal forms and Fe3+/FeT follows crystallization alone, so the
        melt can be left supersaturated in metal without this being
        detected; a_Fe is not evaluated (``a_fe_max_mantle`` = 0,
        ``a_fe_max_cell_mantle`` = -1), the
        ``params.dt.afe_max_rel_change`` time-step cap
        is inactive, crystallization uses the solver melt fraction
        as is, without the PHI_SOLID = 0.15 solid threshold, and the
        radial fO2 profiles are pressure-free (Eq 13 without int(dV dP),
        Delta-IW against Hirschmann 2021 at 1 bar) unless
        ``fO2_pressure_term`` is True. Read only when
        ``planet.fO2_source = 'from_mantle_redox'``.
    partition_coefficients: str
        Solid/melt partition coefficients of Fe2+ and Fe3+ in the
        melt-redox tracker (``interior_chem/redox.py``, Step 5-6), chosen
        per cell from its pressure at the first tracker call.
        'mgsio3' (default): the MgSiO3 phases only, bridgmanite at
        P >= 22 GPa and a 1:1 Cpx/Opx mix below, with the mineral values of
        Schaefer et al. (2024) Table S1 (Fe2+) and Table 3 (Fe3+).
        'bulk_BSE': the bulk coefficients of the full mineral assemblage of
        each Schaefer et al. (2024) layer (boundaries 1, 2.5, 15, 18,
        22 GPa) for their bulk-silicate-Earth magma ocean, the medians over
        all draws of their archived 1000 km run; this follows their mean
        Fe3+/FeT.
        'mgsio3_kd': 'mgsio3', but at P >= 22 GPa the Fe2+ split follows the
        Fe-Mg exchange coefficient K_D(P, T) of bridgmanite, from Dragulet &
        Stixrude (2024)[^cite-dragulet2024], and, at P >= 180 GPa, of post-perovskite,
        from Dragulet & Stixrude (2026)[^cite-dragulet2026], recomputed every step from the cell temperature and
        the melt composition in the (Mg,Fe)SiO3 basis
        (``interior_chem/partitioning.py``); Fe3+ keeps the 'mgsio3' values.
        Read only when ``planet.fO2_source = 'from_mantle_redox'``; a
        resumed run keeps the coefficients it started with, except that
        'mgsio3_kd' recomputes D(Fe2+) each step.
    redox_dV_eos: str
        Melt equation of state for the volume change of FeO -> FeO1.5 in the
        pressure term int(dV dP) of the melt-redox tracker
        (``interior_chem/eos_deng.py``): the radial fO2 profile and the
        Fe-disproportionation equilibrium. The profile carries the pressure
        term with ``metal_saturation`` or ``fO2_pressure_term`` True, the
        equilibrium only with ``metal_saturation`` True; otherwise the choice
        has no effect.
        'deng2020': the Deng et al. (2020)[^cite-deng2020] fourth-order
        Birch-Murnaghan fit as constructed by Schaefer et al. (2024), valid to
        6500 K and 136 GPa.
        'keane_table' (default): a Keane cold curve with the Deng et al. (2020)
        thermal term, fitted to the Deng FPMD points of the 12.5 mol% Fe melts
        and tabulated over 1 bar - 4 TPa and 1000 - 20000 K for super-Earth
        mantles; the table is built in memory once per process
        (``interior_chem/keane_table.py``). It agrees with 'deng2020' inside the FPMD coverage
        (2000-4000 K, up to about 74-94 GPa) and is an extrapolation beyond.
        Read only when ``planet.fO2_source = 'from_mantle_redox'`` and
        ``metal_saturation`` or ``fO2_pressure_term`` is True.
    feo_volume: str
        Liquid FeO volume in the pressure term of the Fe-disproportionation
        equilibrium (Schaefer et al. 2024 Eqs 11-12, ``interior_chem/eos_deng.py``):
        'komabayashi2014' (default), as the paper text states;
        'lange_carmichael', the Lange & Carmichael (1987)[^cite-lange1987] volume with a Murnaghan
        compression used in Schaefer et al.'s archived code
        (``deltaGFeOFeO15_Deng.m``), needed to reproduce their metal results. It
        gives a larger FeO volume at depth, so metal is more favourable there.
        Liquid Fe is Komabayashi (2014)[^cite-komabayashi2014] in both. The fO2 profile does not use it.
        Read only with ``metal_saturation`` True.
    metal_saturation_cell: str
        Melt cell in which the metal-saturation step (``interior_chem/redox.py``
        Step 9) evaluates a_Fe and forms metal. 'base' (default): the deepest
        melt cell, the base of the magma ocean, as Schaefer et al. (2024)
        Section 2.7 evaluate it; the step is skipped while that cell lies
        outside the ``redox_dV_eos`` envelope. 'max_afe': the melt cell with
        the largest a_Fe. Read only with ``metal_saturation`` True.
    metal_saturation_model: str
        How the metal-saturation step evaluates the Fe metal activity a_Fe.
        'disproportionation' (default): the equilibrium constant of
        3FeO = 2FeO1.5 + Fe from the Kowalski & Spencer (1995) Gibbs energies of
        liquid Fe, FeO and FeO1.5, as Schaefer et al. (2024) Section 2.7
        (``interior_chem/disproportionation.py``). 'iwstar': the melt fO2 of the
        radial profile (Hirschmann 2022 Eq 21 with ``redox_dV_eos``) against the
        liquid Fe - liquid FeO buffer IW* of Hirschmann (2022)[^cite-hirschmann2022] Eq 8
        (``interior_chem/metal_iwstar.py``): metal forms where
        Delta-IW* <= 2 log10(1.55 X_FeO / ``metal_activity``), so the metal test
        and the fO2 profile use one oxidation model. ``feo_volume`` is not read
        with 'iwstar' (Komabayashi 2014 liquids). Read only with
        ``metal_saturation`` True.
    metal_activity: float
        Activity of Fe in the metal that forms, in (0, 1]. 1 (default): pure Fe.
        Hirschmann (2022) Table 1 gives about 0.64-0.87 for proposed core alloys
        (0.79 for McDonough 2003). Lowers the fO2 at which metal coexists with
        the melt by -2 log10(metal_activity). Read only with
        ``metal_saturation_model = 'iwstar'``.
    metal_saturation_at_start: bool
        Whether the metal-saturation step also runs on the first tracker call,
        so that the initial melt is brought to equilibrium with metal before
        the first step (the melt that set ``ferric_fraction_initial`` loses the
        Fe metal it is supersaturated in at t = 0). Default False: the first
        call is skipped, as in Schaefer et al. (2024), who check after the
        first solid forms. Read only with ``metal_saturation`` True.
    metal_saturation_relaxation: str
        How fast a supersaturated melt reaches Fe-metal equilibrium
        (``interior_chem/metal_relaxation.py``). 'none' (default): within the
        step, as Schaefer et al. (2024). 'convective_transit': each step applies
        the fraction 1 - exp(-dt / tau) of the equilibrium reaction extent,
        where tau is the time a melt parcel takes to travel from the top of the
        melt column to the reacting cell at the mixing-length velocity
        kappa_h / l of the interior solver. Needs the Aragog interior, the only
        one that provides kappa_h. Read only with ``metal_saturation`` True.
    fO2_pressure_term: bool
        Whether the radial fO2 profile (Schaefer et al. 2024 Eq 13 at each melt
        cell's T and P, ``interior_chem/redox.py`` Step 10a) carries the
        pressure term int(dV dP) of FeO + 1/4 O2 = FeO1.5 from ``redox_dV_eos``,
        and its Delta-IW the Hirschmann (2021)[^cite-hirschmann2021] IW buffer at the cell pressure.
        Default True; False evaluates the profile at 1 bar. With
        ``metal_saturation`` True the term is always included and this option
        has no effect. The profile is a diagnostic: it
        changes neither Fe3+/FeT nor the 1 bar surface fO2 passed to the
        outgassing.
    """

    # Initial melt Fe3+/FeT of the redox tracker; open interval because the
    # tracker forms f/(1-f) and log10 of it.
    ferric_fraction_initial: float = field(default=0.1, validator=(gt(0), lt(1)))

    # Fe-metal saturation step of the redox tracker (redox.py Step 9). False
    # skips the step: a_Fe is not evaluated and no metal forms. Only read under
    # planet.fO2_source = 'from_mantle_redox'.
    metal_saturation: bool = field(default=False)

    # Partition-coefficient prescription of the redox tracker
    # (redox.py Step 5-6). Only read under planet.fO2_source = 'from_mantle_redox'.
    partition_coefficients: str = field(
        default='mgsio3', validator=in_(('mgsio3', 'bulk_BSE', 'mgsio3_kd'))
    )

    # Melt EOS of the redox pressure term (eos_deng.MODELS). Only read under
    # planet.fO2_source = 'from_mantle_redox' with metal_saturation or
    # fO2_pressure_term True.
    redox_dV_eos: str = field(
        default='keane_table',
        validator=in_(('deng2020', 'keane_table')),
    )

    # Liquid FeO volume of the disproportionation pressure term (eos_deng.FEO_VOLUMES).
    feo_volume: str = field(
        default='komabayashi2014', validator=in_(('komabayashi2014', 'lange_carmichael'))
    )

    # Cell of the metal-saturation step (redox.py Step 9e): magma-ocean base
    # as Schaefer et al. (2024), or the largest a_Fe.
    metal_saturation_cell: str = field(default='base', validator=in_(('base', 'max_afe')))

    # Metal-activity model of the metal step (redox.py Step 9d): Kowalski & Spencer
    # disproportionation, or Eq 21 against the liquid Fe-FeO buffer (metal_iwstar.py).
    metal_saturation_model: str = field(
        default='disproportionation', validator=in_(('disproportionation', 'iwstar'))
    )

    # Activity of Fe in the metal that forms (1: pure Fe); 'iwstar' only.
    metal_activity: float = field(default=1.0, validator=(gt(0), le(1)))

    # Run the metal step on the first tracker call as well (t = 0 equilibration).
    metal_saturation_at_start: bool = field(default=False)

    # Rate of the metal step (metal_relaxation.py): within the step, or limited
    # by the convective transit time to the reacting cell.
    metal_saturation_relaxation: str = field(
        default='none', validator=in_(('none', 'convective_transit'))
    )

    # int(dV dP) in the radial fO2 profile without the metal step (redox.py
    # Step 10a); always on with metal_saturation True.
    fO2_pressure_term: bool = field(default=True)


def _validate_ini_dsdr(instance, attribute, value):
    """Reject a non-finite ``ini_dsdr``, and a positive one with liquidus_super.

    SPIDER and Aragog add ``ini_dsdr * (r - R_surf)`` to the uniform initial
    entropy in every temperature mode, so a non-finite value gives a
    non-finite profile. With ``temperature_mode = 'liquidus_super'`` a
    positive gradient also lowers the deep entropy below the adiabat that was
    shown to be ``delta_T_super`` above the liquidus.
    """
    if not math.isfinite(value):
        raise ValueError(
            f'planet.ini_dsdr = {value} is not finite; the interior solvers add it '
            'to the initial entropy profile.'
        )
    if value > 0 and instance.temperature_mode == 'liquidus_super':
        raise ValueError(
            f'planet.ini_dsdr = {value} is positive, which lowers the deep initial '
            'entropy below the adiabat that planet.temperature_mode = '
            '"liquidus_super" solves to be fully molten. Use ini_dsdr <= 0 with '
            'liquidus_super.'
        )


@define
class Planet:
    """Bulk planet properties, initial temperature profile, and volatile inventory.

    Attributes
    ----------
    mass_tot: float
        Total planet mass (interior + atmosphere) in Earth masses [M_earth].
    temperature_mode: str
        How to set the initial mantle thermal state.
        'isothermal': T = tsurf_init everywhere.
        'linear': T from tsurf_init (surface) to tcenter_init (center).
        'adiabatic': integrate dT/dP|_S downward from tsurf_init.
        'adiabatic_from_cmb': anchor the adiabat at the core-mantle
            boundary (T = tcmb_init at P_cmb) and integrate upward to the
            surface. Use this when the surface-anchored adiabat under the
            current EOS would put the mantle into the mushy zone at IC
            and you want to force a fully molten initial state by pinning
            the CMB temperature instead. PROTEUS converts the (P_cmb,
            tcmb_init) anchor into a target entropy via PALEOS-2phase
            lookup, then hands that S to the interior solver as if it
            were the isentropic IC.
        'accretion': White & Li (2025)[^cite-white2025] parameterization.
        'isentropic': set the initial specific entropy directly via
            ini_entropy + ini_dsdr (bypasses PALEOS lookup; matches the
            CHILI intercomparison protocol). The interior solver maps the
            entropy IC to T(P) via its own EOS table.
        'liquidus_super' (default): start the mantle on the coolest single
            adiabat that is fully molten everywhere, with at least
            delta_T_super Kelvin of superheat above the configured liquidus.
            The surface temperature (hence the uniform initial entropy) is
            solved so the minimum superheat over the whole mantle equals
            delta_T_super, evaluated against the solidus/liquidus actually in
            use. This controls the molten margin without the user picking a
            surface temperature or entropy. If the requested superheat cannot
            be reached before the deep adiabat exhausts the EOS table, the
            solve clamps to the largest achievable superheat and emits a
            warning that reports it. If even the hottest adiabat the table
            supports stays below the liquidus somewhere in the mantle, no fully
            molten initial condition exists and the solve raises a
            RuntimeError. The liquidus is the one in the interior P-S tables,
            which the interior solver also uses for its melt fraction, for
            every structure module.
    tsurf_init: float
        Initial surface temperature [K]. In every mode it is the initial magma
        temperature of the dummy and boundary energetics, the floor of their full
        re-melt after a giant impact (a partial one moves the share f of the way to
        it), and the temperature of the initial flux
        guess when interior_energetics.flux_guess < 0. Its other uses depend on
        temperature_mode; the How-to page on initial thermal conditions lists
        them per mode.
    tcmb_init: float
        Initial core-mantle boundary temperature [K] (adiabatic_from_cmb).
        The mantle adiabat is anchored at this temperature at P = P_cmb
        and integrated outward to the surface. With liquidus_super the
        Zalmoxis structure takes it, together with tsurf_init, when no
        super-liquidus pair was solved for the same delta_T_super and mantle
        EOS: on a call driven by an external temperature source (in a resumed
        run until the next anchor solve), and on a P-T anchor failure that a
        later step re-solves (a PALEOS mantle with spider or aragog energetics).
    tcenter_init: float
        Center temperature [K] (linear only).
    f_accretion: float
        Accretion heat retention [0-1] (accretion mode, White & Li (2025)[^cite-white2025]).
    f_differentiation: float
        Differentiation heat retention [0-1] (accretion mode).
    ini_entropy: float
        Initial specific entropy at the surface [J/kg/K] (isentropic mode).
        CHILI Earth-SPIDER reference: 3900.0.
    ini_dsdr: float
        Initial entropy gradient with radius [J/kg/K/m], added to the uniform
        initial entropy by SPIDER and Aragog in every temperature mode; must
        be finite, and must be <= 0 with liquidus_super. CHILI Earth-SPIDER reference:
        -4.698e-6 (small numerical perturbation needed for SPIDER's BDF
        stability on a uniform IC).
    delta_T_super: float
        Minimum superheat [K] above the liquidus for the liquidus_super
        initial condition (liquidus_super mode only). The initial adiabat is
        solved so that, at its most-constraining depth, the temperature is at
        least delta_T_super above the liquidus of the interior P-S tables;
        this fixes the whole isentropic profile. Whether the default 500 K is
        reachable depends on the tables and the planet mass (see the
        initial-conditions guide). delta_T_super = 0 makes the mantle marginally
        molten (just touching the liquidus at the binding depth). If the
        requested superheat cannot be reached within the EOS table, the solve
        clamps to the largest achievable superheat and emits a warning that
        reports it; if no fully molten adiabat exists within the table at
        all, it raises a RuntimeError.
    volatile_mode: str
        How to set the initial volatile inventory: 'elements' or 'gas_prs'.
    volatile_reservoir: str
        Interior mass reference for ppmw calculations.
        'mantle': M_mantle = M_int - M_core (default).
        'mantle+core': M_int = M_mantle + M_core (total dry interior).
    elements: Elements
        Element abundance parameters (used when volatile_mode = 'elements').
    gas_prs: GasPrs
        Partial pressure parameters (used when volatile_mode = 'gas_prs').
    fO2_source: str
        How the chemistry solver treats atmospheric fO2.

        'user_constant': fO2 is buffered to the iron-wustite
            offset set by ``outgas.fO2_shift_IW``; atmospheric and
            dissolved O are derived from the equilibrium chemistry at
            that fO2.
        'from_O_budget' (default): the free O budget (from
            ``planet.elements.O_mode``/``O_budget``) is authoritative;
            fO2 is *derived* by the chemistry solver as the IW-buffer
            offset that produces the supplied O inventory. Use this when
            you want whole-planet O accounting to drive the redox state
            instead of buffering to a fixed IW offset. With
            ``O_mode = 'ic_chemistry'`` the first outgassing call solves at
            ``outgas.fO2_shift_IW`` and its free O [kg] is the budget from
            then on (``O_kg_seed``); the fO2 then follows that budget less
            the escaped O. With atmodeller, escape can take
            the O budget below ``outgas.mass_thresh``; O then stays a
            trace mass constraint while H, C, N or S is above
            ``outgas.mass_thresh``, and the run stops with status 19 when
            the O the solve sees is at or below min(mass_thresh, 1e6 kg).
            The fall rate of fO2 and the steps without a solve are in
            [When escape drains the oxygen budget](https://proteus-framework.org/PROTEUS/Explanations/outgas.html#when-escape-drains-the-oxygen-budget).
        'from_mantle_redox': fO2 is derived from a Fe3+/Fe2+ ratio tracked
            through fractional crystallization of the melt (Schaefer
            et al. (2024)[^cite-schaefer2024]; see
            ``interior_chem/redox.py``), using prescribed
            melt/solid partition coefficients rather than an equilibrium
            constant. The tracker needs a per-cell radial melt-fraction
            profile, so requires ``interior_energetics.module`` to be
            'spider' or 'aragog' (checked by the config-level
            validator).
    interior_chem: InteriorChem
        Options of the melt-redox tracker (``interior_chem/redox.py``), read
        only when ``fO2_source = 'from_mantle_redox'``.
    prevent_warming: bool
        When True, require the planet to monotonically cool over time.
        Enforced in all atmosphere modules and termination checks. Refused with the
        sub-grid lid (interior_energetics.aragog.lid_mush_base = true).
    R_int_override: float
        Bypass the radius root finder and force a fixed interior radius [m];
        'none' (default) uses the root finder. Used for SPIDER/Aragog parity
        runs where the two energetics modules have different
        Adams-Williamson density implementations.
    """

    mass_tot: float = field(default=1.0, validator=gt(0))

    # Initial temperature profile. Default 'liquidus_super' solves for the
    # coolest adiabat that is fully molten everywhere with delta_T_super of
    # superheat above the table liquidus. The other six modes cover the fixed-T_cmb adiabat
    # (adiabatic_from_cmb), surface-anchored adiabatic, isothermal, linear,
    # accretion (White & Li 2025), and isentropic (CHILI protocol) ICs.
    temperature_mode: str = field(
        default='liquidus_super',
        validator=in_(
            (
                'isothermal',
                'linear',
                'adiabatic',
                'adiabatic_from_cmb',
                'accretion',
                'isentropic',
                'liquidus_super',
            )
        ),
    )
    tsurf_init: float = field(default=4000.0, validator=gt(0))
    tcmb_init: float = field(default=6000.0, validator=gt(0))
    tcenter_init: float = field(default=6000.0, validator=gt(0))
    f_accretion: float = field(default=0.04, validator=ge(0))
    f_differentiation: float = field(default=0.50, validator=ge(0))

    # Isentropic IC: set the initial specific entropy directly. Used when
    # temperature_mode = 'isentropic' (CHILI protocol). The interior solver
    # maps S -> T(P) via its own EOS table.
    ini_entropy: float = field(default=3900.0, validator=gt(0))
    ini_dsdr: float = field(default=-4.698e-6, validator=_validate_ini_dsdr)

    # Minimum superheat above the liquidus for temperature_mode =
    # 'liquidus_super'. The IC adiabat is solved so its temperature exceeds the
    # table liquidus by at least delta_T_super at the most-constraining mantle
    # depth; delta_T_super = 0 makes the mantle marginally molten (touching the
    # liquidus at the binding depth).
    delta_T_super: float = field(default=500.0, validator=ge(0))

    # Initial volatile inventory
    volatile_mode: str = field(default='elements', validator=in_(('elements', 'gas_prs')))
    volatile_reservoir: str = field(default='mantle', validator=in_(('mantle', 'mantle+core')))
    elements: Elements = field(factory=Elements)
    gas_prs: GasPrs = field(factory=GasPrs)

    # fO2 source (class docstring); compatibility with
    # interior_energetics.module is checked at the Config level, below.
    fO2_source: str = field(
        default='from_O_budget',
        # A one-element list on purpose: test_generate_config_reference.py
        # pins the schema generator's validator extraction on this field.
        validator=[in_(('user_constant', 'from_O_budget', 'from_mantle_redox'))],
    )

    # Melt-redox tracker options ([planet.interior_chem]); only read under
    # fO2_source = 'from_mantle_redox'.
    interior_chem: InteriorChem = field(factory=InteriorChem)

    # Structure override: bypass the root finder and use a fixed R_int.
    # Needed for SPIDER/Aragog parity runs where the two energetics
    # modules have different Adams-Williamson density implementations.
    # Set to the SPIDER run's R_int (in meters) to force both codes
    # onto the same mesh. Default None = use the root finder. A supplied
    # value must be a positive radius in metres.
    R_int_override = field(default='none', converter=none_if_none, validator=optional(gt(0)))

    # Cooling constraint
    prevent_warming: bool = field(default=False)
