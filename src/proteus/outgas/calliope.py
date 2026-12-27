# Function and classes used to run CALLIOPE
from __future__ import annotations  # noqa: I001

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from proteus.config import Config

import calliope.solubility
from calliope.constants import molar_mass, ocean_moles
from calliope.solve import (
    equilibrium_atmosphere,
    equilibrium_atmosphere_authoritative_O,
    get_target_from_params,
    get_target_from_pressures,
)

from proteus.escape.common import mass_threshold
from proteus.interior_chem.redox import IW_BUFFER
from proteus.outgas.common import expected_keys, solve_threshold
from proteus.outgas.fo2_start import call_fO2_source
from proteus.outgas.mass_factor import gas_gravity
from proteus.outgas.melt_oxygen import (
    ExchangeEnded,
    OxygenShortfall,
    check_oxygen_reach,
    no_ocean_melt,
    oxygen_budget,
    oxygen_per_kg,
)
from proteus.utils.constants import (
    C_solar,
    N_solar,
    S_solar,
    element_list,
    noble_gases,
    noble_solar_mass_ratio,
    vol_element_list,
    vol_list,
)
from proteus.utils.helper import UpdateStatusfile

log = logging.getLogger('fwl.' + __name__)

# Constants
mass_ocean = ocean_moles * molar_mass['H2']

# Seed of CALLIOPE's start and restart draws, so identical runs agree. The same integer
# seeds CALLIOPE's own PCG64 generator (from_O_budget) or the global MT19937 stream.
RANDOM_SEED = 42


def _h2_law(config: Config) -> str:
    """The H2 law of a CALLIOPE run, 'none' for another outgassing module, whose element
    budgets CALLIOPE computes too; RuntimeError if the installed CALLIOPE lacks the law.

    CALLIOPE before 26.12.23 ignores the option, so its solve would leave all H2 in the gas.
    """
    if config.outgas.module != 'calliope':
        return 'none'
    law = config.outgas.calliope.solubility_H2
    if law != 'none' and law not in getattr(calliope.solubility, 'H2_LAWS', ()):
        raise RuntimeError(
            f'outgas.calliope.solubility_H2 = {law!r} needs fwl-calliope 26.12.23 or newer, '
            f'not the installed {calliope.__version__}. Update with: '
            'pip install -U "fwl-calliope>=26.12.23"'
        )
    return law


def _melt_oxygen(config: Config) -> str:
    """The setting ``melt_oxygen`` of a CALLIOPE run, 'none' for another outgassing module;
    RuntimeError if the installed CALLIOPE does not have it and would ignore it."""
    if config.outgas.module != 'calliope':
        return 'none'
    law = config.outgas.calliope.melt_oxygen
    try:
        oxygen_per_kg(config)
    except ImportError as err:
        raise RuntimeError(
            f'outgas.calliope.melt_oxygen = {law!r} needs a newer fwl-calliope than the '
            f'installed {calliope.__version__}. Update with: pip install -U fwl-calliope'
        ) from err
    return law


def warn_h2_miscible(hf_all: pd.DataFrame):
    """Log the last row of a helpfile when H2 and melt begin to be 1 fluid in it.

    Only rows count, not the solves at trial masses of the structure or for the oxygen seed.
    A first row in this state begins it, and so does the 1 row that a run resumes at. A flag
    that is absent or NaN counts as outside the state, and so does a helpfile without a row.
    """
    if 'H2_miscible' not in hf_all:
        return
    before, last = [0.0, 0.0, *hf_all['H2_miscible'].iloc[-2:]][-2:]
    if last != 1.0 or before == 1.0:
        return
    log.warning(
        'H2 and melt are 1 fluid at t = %.4g yr (T_magma = %.0f K, P_vol = %.5g bar): '
        'the split of the H2 into gas and melt is a convention while H2_miscible is 1',
        *hf_all.iloc[-1][['Time', 'T_magma', 'P_vol']],
    )


def construct_options(dirs: dict, config: Config, hf_row: dict, warn: bool = True):
    """Construct the CALLIOPE options dictionary, with T_magma clipped to outgas.T_floor.

    Parameters
    ----------
    dirs : dict
        Run directories.
    config : Config
        PROTEUS configuration.
    hf_row : dict
        Current helpfile row; read only.
    warn : bool, default True
        Log a warning when T_magma lies below outgas.T_floor.

    Returns
    -------
    dict
        CALLIOPE options.
    """

    solvevol_inp = {}

    # Planet properties
    solvevol_inp['M_mantle'] = hf_row['M_mantle']
    solvevol_inp['gravity'] = gas_gravity(hf_row)  # its only use is gas mass to pressure
    solvevol_inp['radius'] = hf_row['R_int']

    # Mantle melt fraction
    if config.outgas.calliope.solubility:
        solvevol_inp['Phi_global'] = hf_row['Phi_global']
    else:
        solvevol_inp['Phi_global'] = 0.0
    solvevol_inp['solubility_H2'] = _h2_law(config)
    solvevol_inp['melt_oxygen'] = _melt_oxygen(config)

    # Surface properties; the target masses and the solve both use the floored temperature
    solvevol_inp['T_magma'] = max(hf_row['T_magma'], config.outgas.T_floor)
    if warn and hf_row['T_magma'] < config.outgas.T_floor:
        log.warning('Outgassing temperature clipped to %.1f K' % solvevol_inp['T_magma'])

    if config.planet.fO2_source == 'from_mantle_redox':
        solvevol_inp['fO2_shift_IW'] = float(hf_row['fO2_shift_IW_mantle'])
    else:
        solvevol_inp['fO2_shift_IW'] = config.outgas.fO2_shift_IW
    solvevol_inp['fO2_model'] = IW_BUFFER

    # Volatile inventory
    for s in vol_list:
        if s != 'O2':
            pressure = config.planet.gas_prs.get_pressure(s)
            included = config.outgas.calliope.is_included(s)
        else:
            pressure = 0.0
            included = True

        solvevol_inp[f'{s}_initial_bar'] = float(pressure)
        solvevol_inp[f'{s}_included'] = int(included)

        if (s in ('H2O', 'CO2', 'N2', 'S2')) and not included:
            UpdateStatusfile(dirs, 20)
            raise ValueError(f'Missing required volatile {s}')

    # Noble gases default to excluded with no pressure and no budget. The
    # element-abundance branch below overrides the inclusion flag and the
    # ppmw budget for any noble gas the user has switched on. Noble gases are
    # not yet supported through the partial-pressure (gas_prs) mode, so they
    # stay excluded there.
    for gas in noble_gases:
        solvevol_inp[f'{gas}_included'] = 0
        solvevol_inp[f'{gas}_initial_bar'] = 0.0
        solvevol_inp[f'{gas}_ppmw'] = 0.0

    # Set by partial pressures?
    if config.planet.volatile_mode == 'gas_prs':
        return solvevol_inp

    # --- Element abundance mode ---
    elem = config.planet.elements

    # Reservoir mass for ppmw calculations
    M_mantle = hf_row['M_mantle']
    if config.planet.volatile_reservoir == 'mantle+core':
        M_reservoir = hf_row['M_int']  # M_mantle + M_core
    else:
        M_reservoir = M_mantle

    # Hydrogen inventory [kg]
    match elem.H_mode:
        case 'oceans':
            H_kg = float(elem.H_budget) * mass_ocean
        case 'ppmw':
            H_kg = float(elem.H_budget) * 1e-6 * M_reservoir
        case 'kg':
            H_kg = float(elem.H_budget)

    if H_kg < 1.0:
        log.error(
            'Hydrogen inventory is zero or unspecified (H_mode=%s, H_budget=%g)',
            elem.H_mode,
            elem.H_budget,
        )
        UpdateStatusfile(dirs, 20)
        raise ValueError('Hydrogen inventory must be > 0')

    # C/N/S inventories
    if elem.use_metallicity:
        # Scale from solar metallicity relative to H
        CH_ratio = elem.metallicity * C_solar
        N_kg = elem.metallicity * N_solar * H_kg
        S_kg = elem.metallicity * S_solar * H_kg
    else:
        # Carbon
        C_kg = _resolve_element(elem.C_mode, elem.C_budget, H_kg, M_reservoir, 'C')
        CH_ratio = C_kg / H_kg if H_kg > 0 else 0.0

        # Nitrogen
        N_kg = _resolve_element(elem.N_mode, elem.N_budget, H_kg, M_reservoir, 'N')

        # Sulfur
        S_kg = _resolve_element(elem.S_mode, elem.S_budget, H_kg, M_reservoir, 'S')

    # Convert to CALLIOPE's internal units (always relative to M_mantle)
    N_ppmw = 1e6 * N_kg / M_mantle if M_mantle > 0 else 0.0
    S_ppmw = 1e6 * S_kg / M_mantle if M_mantle > 0 else 0.0

    solvevol_inp['hydrogen_earth_oceans'] = H_kg / mass_ocean
    solvevol_inp['CH_ratio'] = CH_ratio
    solvevol_inp['nitrogen_ppmw'] = N_ppmw
    solvevol_inp['sulfur_ppmw'] = S_ppmw

    # Noble gas inventories. A gas is passed to CALLIOPE only when it is both
    # switched on in the outgassing config and carries a positive budget. Its
    # budget is converted to ppmw relative to the mantle mass, the unit
    # CALLIOPE expects for the noble gases.
    for gas in noble_gases:
        if not config.outgas.calliope.is_included(gas):
            continue
        mode = getattr(elem, f'{gas}_mode')
        budget = float(getattr(elem, f'{gas}_budget'))
        gas_kg = _resolve_element(mode, budget, H_kg, M_reservoir, gas)
        if gas_kg <= 0.0:
            continue
        solvevol_inp[f'{gas}_included'] = 1
        solvevol_inp[f'{gas}_ppmw'] = 1e6 * gas_kg / M_mantle if M_mantle > 0 else 0.0

    return solvevol_inp


def _resolve_element(
    mode: str, budget: float, H_kg: float, M_reservoir: float, name: str
) -> float:
    """Convert an element mode+budget to absolute mass [kg].

    Handles both the reacting elements and the noble gases; the two share
    the 'ppmw' and 'kg' modes and differ only in the ratio mode. A reacting
    element uses the 'X/H' mode, where the mode string is '<name>/H' and the
    budget is the mass ratio to hydrogen directly. A noble gas uses the
    'solar' mode, where the budget is a multiple of the fixed protosolar X/H
    mass ratio for that gas.

    Parameters
    ----------
    mode : str
        '<name>/H' (mass ratio to H), 'solar' (multiple of the protosolar X/H
        ratio, noble gases only), 'ppmw' (relative to M_reservoir), or 'kg'.
    budget : float
        The value in the units defined by mode.
    H_kg : float
        Hydrogen mass [kg] (for the 'X/H' and 'solar' modes).
    M_reservoir : float
        Reservoir mass [kg] for ppmw (M_mantle or M_int).
    name : str
        Element or noble gas symbol (for the solar ratio and error messages).

    Returns
    -------
    float
        Element mass [kg].
    """
    ratio_key = f'{name}/H'
    match mode:
        case _ if mode == ratio_key:
            return float(budget) * H_kg
        case 'solar':
            return float(budget) * noble_solar_mass_ratio[name] * H_kg
        case 'ppmw':
            return float(budget) * 1e-6 * M_reservoir
        case 'kg':
            return float(budget)
        case _:
            raise ValueError(
                f"Unknown {name}_mode: '{mode}'. "
                f"Expected '{ratio_key}', 'solar', 'ppmw', or 'kg'"
            )


def calc_target_masses(dirs: dict, config: Config, hf_row: dict):
    """Write the delivered element budgets [kg] to ``{e}_kg_total``.

    The budgets come from ``planet.elements`` when ``planet.volatile_mode`` is
    ``'elements'``, else from the configured initial partial pressures. Oxygen is
    not among them: its total follows from the fO2 or from the O budget. A value of the planet
    that is not finite raises a ValueError before the pressures become masses.
    """
    # make solvevol options
    # Only the pressure path reads T_magma, so only it warns about the clip.
    solvevol_inp = construct_options(
        dirs, config, hf_row, warn=config.planet.volatile_mode != 'elements'
    )

    # calculate target mass of atoms (except O, which is derived from fO2)
    if config.planet.volatile_mode == 'elements':
        solvevol_target = get_target_from_params(solvevol_inp)
    else:
        # CALLIOPE takes a NaN mass of the gas or of the melt as 0
        planet = ('M_mantle', 'gravity', 'radius', 'Phi_global', 'T_magma', 'fO2_shift_IW')
        bad = {k: solvevol_inp[k] for k in planet if not np.isfinite(solvevol_inp[k])}
        if bad:
            raise ValueError(f'planet.volatile_mode = "gas_prs": not finite: {bad}')
        solvevol_target = get_target_from_pressures(solvevol_inp)

    # store in hf_row as elements
    for e in solvevol_target.keys():
        hf_row[e + '_kg_total'] = solvevol_target[e]


# CALLIOPE solves for these 4 gases also without their element, and starts from their pressures.
PRIMARY_GASES = ('H2O', 'CO2', 'N2', 'S2')


def absent_elements(hf_row: dict, target: dict, mass_thresh: float) -> set:
    """H, C, N and S with at most their ``solve_threshold`` in ``target`` [kg].

    ``mass_thresh`` is the mass threshold [kg]. The gases of an element besides the
    ``PRIMARY_GASES`` show in ``hf_row`` whether the last solve took it.
    """
    return {
        e
        for e in vol_element_list
        if e != 'O' and target[e] <= solve_threshold(hf_row, e, mass_thresh, skip=PRIMARY_GASES)
    }


def _has_elements(gas: str, absent: set) -> bool:
    """Whether ``gas`` holds none of the ``absent`` elements."""
    return not any(e in gas for e in absent)


def construct_guess(hf_row: dict, target: dict, absent: set) -> dict | None:
    """
    Construct initial guess for CALLIOPE.

    Returns None for time=0, otherwise returns a dictionary of partial pressures.

    Parameters
    ----------
    hf_row : dict
        Dictionary containing the current state of the planet
    target : dict
        Dictionary containing the target elemental inventories [kg]
    absent : set
        The :func:`absent_elements`. A species with one of them gets a zero guess; any
        positive noble-gas target returns None instead.

    Returns
    -------
    p_guess : dict | None
        Dictionary containing the guess for the surface pressures [bar]
    """

    log.debug('Initial guess for CALLIOPE')

    # During initial phase, allow CALLIOPE to make its own guess
    if hf_row['Time'] < 1:
        log.debug('    providing None, allowing CALLIOPE to guess')
        return None

    # Noble gas partial pressures are not carried in the helpfile (the noble
    # gases are tracked as element masses, not as radiative gas species), so a
    # warm guess cannot supply them. When any noble gas is active, defer to
    # CALLIOPE's own two-stage cold start rather than hand it an incomplete
    # guess that would omit the required noble pressures. The trigger is any
    # positive noble inventory, not a mass_thresh comparison: noble budgets are
    # intrinsically trace and routinely sit below the major-volatile threshold,
    # so a threshold test would miss an active noble gas and let an incomplete
    # warm guess reach CALLIOPE.
    if any(target.get(gas, 0.0) > 0.0 for gas in noble_gases):
        log.debug('    noble gas active; providing None for a full cold start')
        return None

    # Previous pressures [bar]; a gas without its elements starts at 0
    log.debug('    using previous partial pressures from hf_row')
    return {s: hf_row[f'{s}_bar'] if _has_elements(s, absent) else 0.0 for s in vol_list}


def flag_included_volatiles(guess: dict | None, absent: set, config: Config) -> dict:
    """
    Determine which volatiles are included in the outgassing calculation

    A gas takes part when the config includes it and, with a guess, the planet holds its
    elements. Its earlier pressure does not count, so a gas returns with its elements.
    CALLIOPE solves for H2O, CO2, N2 and S2 whatever this function returns.

    Parameters
    ----------
    guess : dict | None
        Guess for the surface pressures [bar]; None leaves the choice to the config.
    absent : set
        The :func:`absent_elements`.
    config : Config
        Configuration object

    Returns
    -------
    p_included : dict
        Dictionary containing the inclusion status of each volatile (true/false)
    """

    # O2 has no config switch
    return {
        s: (s == 'O2' or bool(getattr(config.outgas.calliope, f'include_{s}')))
        and (guess is None or _has_elements(s, absent))
        for s in vol_list
    }


def calc_surface_pressures(dirs: dict, config: Config, hf_row: dict):
    """Partition the volatile and noble-gas inventory with CALLIOPE.

    Solves the gas-melt equilibrium for the element totals [kg] in ``hf_row``
    and copies the partial pressures [bar], mixing ratios and reservoir masses
    [kg] of ``expected_keys`` into the row. Under ``planet.fO2_source =
    'from_O_budget'`` the :func:`~proteus.outgas.melt_oxygen.oxygen_budget` of the row is a
    constraint and keeps its value, except at the seed call of the fO2 start mode
    (``proteus.outgas.fo2_start``); otherwise the fO2 is fixed at ``outgas.fO2_shift_IW``.
    If the solver exhausts its guesses without a result, repeat the search
    once with seed 42 and ten times the limit. Keep any first result,
    including a fallback from the fixed-offset solver.
    A conserving call writes ``fO2_shift_uncertainty`` [dex] of the CALLIOPE result.

    Raises
    ------
    RuntimeError
        If the CALLIOPE solve fails.
    ValueError
        If H2O, CO2, N2 or S2 is excluded from the solve, or, with
        ``planet.volatile_mode = 'elements'``, the hydrogen budget of
        ``planet.elements`` is below 1 kg.
    KeyError
        If the row has no ``{e}_kg_total`` for a volatile element or a noble
        gas. ``O_kg_total`` is needed under every ``planet.fO2_source``.
    """
    opts = construct_options(dirs, config, hf_row)
    limit = config.outgas.calliope.nguess
    try:
        _partition(opts.copy(), config, hf_row, limit)
        return
    except RuntimeError as err:
        _check_exchange(err, config, hf_row)
        if not _search_exhausted(err, limit, call_fO2_source(config, hf_row)):
            log.error('Outgassing calculation with CALLIOPE failed')
            UpdateStatusfile(dirs, 27)
            raise

    extended = 10 * limit
    log.warning(
        'CALLIOPE exhausted %d guesses at T_magma=%g K, Phi_global=%g, '
        'P_surf=%s bar. Retry with a limit of %d guesses.',
        limit,
        opts['T_magma'],
        opts['Phi_global'],
        hf_row.get('P_surf', 'unknown'),
        extended,
    )
    try:
        fallback = _partition(opts.copy(), config, hf_row, extended)
    except Exception as err:
        _check_exchange(err, config, hf_row)
        context = f'guess limits {limit} and {extended}'
        log.error('Outgassing calculation with CALLIOPE failed (%s)', context)
        UpdateStatusfile(dirs, 27)
        if type(err) is RuntimeError:
            raise RuntimeError(f'{err} ({context})') from err
        err.add_note(context)
        raise
    if fallback:
        log.warning('CALLIOPE returned a fallback with a limit of %d guesses.', extended)


def _check_exchange(error: Exception, config: Config, row: dict) -> None:
    """End exchange only for a layer without ocean melt and a known oxygen shortfall.

    CALLIOPE distinguishes a search with no possible offset from a failed solve.
    The lower bound on the oxygen budget [kg] gives the other proof.
    """
    no_offset = getattr(calliope.solve, 'NoOffsetHoldsO', ())
    if (
        isinstance(error, (OxygenShortfall, no_offset))
        and no_ocean_melt(config, row)
        and config.outgas.calliope.melt_oxygen != 'none'
        and call_fO2_source(config, row) == 'from_O_budget'
        and np.isfinite(oxygen_budget(row))
    ):
        raise ExchangeEnded(str(error)) from error


def _search_exhausted(error: RuntimeError, limit: int, source: str) -> bool:
    """Match the active solver's exhaustion message at the configured limit."""
    message = 'Could not find solution for volatile abundances'
    if source == 'from_O_budget':
        return str(error).startswith(
            f'{message} + fO2 under authoritative-O mode (max attempts: {limit}). Final attempt: '
        )
    return str(error) == f'{message} (max attempts, {limit})'


def _partition(opts: dict, config: Config, hf_row: dict, nguess: int) -> bool:
    """Copy a successful result into the row and report a fixed-offset fallback."""
    log.debug('Running CALLIOPE...')

    # Under from_O_budget the O-conserving solve inverts the O budget (of the user, or of
    # the seed in the start mode, less escape); the start-mode seed call is buffered.
    # CALLIOPE handles the volatile elements and the noble gases.
    fO2_source = call_fO2_source(config, hf_row)
    target_elements = vol_element_list + noble_gases
    target = {}
    for e in element_list:
        if e in target_elements:
            target[e] = hf_row[e + '_kg_total']
    if fO2_source == 'from_O_budget':
        if 'O_kg_total' not in hf_row:
            raise ValueError(
                'planet.fO2_source = "from_O_budget" requires '
                'hf_row["O_kg_total"]. It is written by '
                'calc_target_elemental_inventories on a fresh run and must '
                'be present in runtime_helpfile.csv on a resume.'
            )
        target['O'] = oxygen_budget(hf_row)
        check_oxygen_reach(config, target, opts['M_mantle'] * opts['Phi_global'])

    # construct guess for CALLIOPE
    absent = absent_elements(hf_row, target, mass_threshold(config, hf_row))
    p_guess = construct_guess(hf_row, target, absent)

    # check if gas is included or not
    p_incl = flag_included_volatiles(p_guess, absent, config)
    if fO2_source == 'from_O_budget' and p_guess is not None:
        p_guess['fO2_shift_IW'] = float(hf_row['fO2_shift_IW_derived'])

    # Set included
    for s in vol_list:
        opts[f'{s}_included'] = int(p_incl[s])

    # The caller's global RNG state is handed back after the call (not thread-safe).
    state = np.random.get_state()

    # Dispatch on planet.fO2_source. The two entry points share the
    # output-dict schema (volatile partial pressures, per-species reservoir
    # masses, elemental totals, atmospheric diagnostics) so downstream
    # consumers are agnostic; the 'from_O_budget' source adds two extra keys
    # (fO2_shift_derived, O_res) that we plumb into hf_row below.
    try:
        if fO2_source == 'from_O_budget':
            solvevol_result = equilibrium_atmosphere_authoritative_O(
                target,
                opts,
                fO2_hint=config.outgas.fO2_shift_IW,
                xtol=config.outgas.solver_atol,
                rtol=config.outgas.solver_rtol,
                atol=config.outgas.mass_thresh,
                nguess=nguess,
                nsolve=config.outgas.calliope.nsolve,
                p_guess=p_guess,
                p_guess_max=config.outgas.calliope.p_guess_max,
                random_seed=RANDOM_SEED,
                print_result=False,
                opt_solver=False,
            )
        else:
            # equilibrium_atmosphere takes no seed and draws from the global stream.
            np.random.seed(RANDOM_SEED)
            solvevol_result = equilibrium_atmosphere(
                target,
                opts,
                xtol=config.outgas.solver_atol,
                rtol=config.outgas.solver_rtol,
                atol=config.outgas.mass_thresh,
                nguess=nguess,
                nsolve=config.outgas.calliope.nsolve,
                p_guess=p_guess,
                p_guess_max=config.outgas.calliope.p_guess_max,
                print_result=False,
                opt_solver=False,
            )
    finally:
        np.random.set_state(state)

    given = float(solvevol_result.get('O_kg_from_silicate', 0.0))
    if fO2_source == 'from_O_budget' and target['O'] + given < 0.0 < given:
        raise OxygenShortfall(
            f'With the melt of this solve the planet lacks {-given - target["O"]:.3e} kg of O. '
            f'The solve accepts an error of outgas.solver_rtol times the {given:.3e} kg of O '
            'from the silicate, more than the O of its volatiles. Set a lower solver_rtol.'
        )

    # Get result
    for k in expected_keys():
        if k in solvevol_result:
            hf_row[k] = solvevol_result[k]
    # CALLIOPE gives the flag only with the law that has a critical temperature
    hf_row['H2_miscible'] = float(solvevol_result.get('H2_miscible', 0))

    # CALLIOPE gives the budget, the row holds the O of the volatiles. A budget that is an
    # input keeps its exact value, or the solver residual would build up over the steps.
    budget = target['O'] if fO2_source == 'from_O_budget' else hf_row['O_kg_total']
    hf_row['O_kg_total'] = float(budget) + given

    # Derived offset and O residual: solved for 'from_O_budget'; otherwise the offset
    # used as the constraint is echoed, and O is an output, so its residual is 0.
    if fO2_source == 'from_O_budget':
        hf_row['fO2_shift_IW_derived'] = float(solvevol_result['fO2_shift_derived'])
        hf_row['O_res'] = float(solvevol_result['O_res'])
        hf_row['fO2_shift_uncertainty'] = float(
            solvevol_result.get('fO2_shift_uncertainty', np.nan)
        )
    elif fO2_source == 'from_mantle_redox':
        hf_row['fO2_shift_IW_derived'] = float(hf_row['fO2_shift_IW_mantle'])
        hf_row['O_res'] = 0.0
    else:
        hf_row['fO2_shift_IW_derived'] = float(config.outgas.fO2_shift_IW)
        hf_row['O_res'] = 0.0
    fallback = bool(solvevol_result.get('fallback', False))
    hf_row['outgas_converged'] = -1.0 if fallback else 1.0
    return fallback
