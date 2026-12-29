"""Atmodeller outgassing module wrapper for PROTEUS.

Wraps the atmodeller package (Bower+2025, ApJ 995:59) to compute
volatile partitioning between atmosphere and magma ocean using
thermodynamically consistent equilibrium chemistry with real gas
EOS and non-ideal solubility laws.

Replaces CALLIOPE as an alternative outgassing module when
``config.outgas.module = 'atmodeller'``.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

import equinox as eqx
import numpy as np
from calliope.oxygen_fugacity import OxygenFugacity

from proteus.config._outgas import _ATMODELLER_NAME, H21_BUFFERS
from proteus.escape.common import mass_threshold
from proteus.outgas.common import (
    O_TRACE_MIN_KG,
    VOLATILE_ELEMENT_STOICH,
    OxygenTraceSpent,
    o_is_trace_constraint,
    solve_threshold,
)
from proteus.outgas.fo2_start import call_fO2_source
from proteus.utils.helper import eval_gas_mmw

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# A noble gas at or below this many moles stays out of the solve. At 2500 K, IW+2, 1e22 kg of H
# and core mass fraction 0.325 or 0.55, atmodeller 2.1.1 fails on 10 or 3 mol of He, is 6 to
# 62 % below proportional at 10 to 30 mol, and is proportional to 2e-4 from 100 mol up.
NOBLE_MOL_FLOOR = 1.0e3

# Checks on every accepted solve: element closure and pressure sum (relative), O2 target (dex).
_CLOSURE_RTOL = 1e-6
_PRESSURE_RTOL = 1e-10
_FO2_ATOL_DEX = 1e-6
_GRAVITY_RTOL = 1e-9

# Below this temperature [K] the O2 target can use atmodeller's own buffer (_own_buffer_holds).
_OWN_IW_BELOW_K = 1000.0

# Gases with a solubility_<gas> field; a noble gas dissolves by Jambon et al. (1986).
_SOLUBLE = ('H2O', 'CO2', 'H2', 'N2', 'S2', 'CO', 'CH4')

# The elements each gas needs a budget for (O is buffered or the O budget); O2 always joins.
_SPECIES_ELEMENTS = {sp: set(st) - {'O'} for sp, st in VOLATILE_ELEMENT_STOICH.items()}

# One EquilibriumModel per signature (species, EOS and solubility law of each, constraint keys,
# solver settings); atmodeller keeps its compiled solver through update_state/update_constraints.
_MODEL_CACHE: dict = {}
# An eager to_dict compiles new programs on every call and JAX keeps them; this compiles once.
_TO_DICT = eqx.filter_jit(lambda output: output.to_dict())


def _own_buffer_holds(config: Config, source: str, T: float) -> bool:
    """Whether atmodeller's own IW buffer sets the fO2 of a solve at ``T`` [K]: under
    ``user_constant`` below 1000 K, where the Hirschmann (2021) fit has no data, with an
    ``outgas.iw_buffer`` that is this fit."""
    return (
        source == 'user_constant'
        and T < _OWN_IW_BELOW_K
        and config.outgas.iw_buffer in H21_BUFFERS
    )


def _o2_log10_fugacity(config: Config, hf_row: dict, T: float) -> float | None:
    """log10 O2 fugacity target [bar] of a buffered fO2 source, or None.

    The IW buffer at 1 bar and ``T`` plus the offset (``outgas.fO2_shift_IW`` under
    ``user_constant``, ``fO2_shift_IW_mantle`` of the row under ``from_mantle_redox``). The
    buffer is CALLIOPE's ``outgas.iw_buffer``, the call that sets O2 in CALLIOPE's own solve,
    except where :func:`_own_buffer_holds`: there it is atmodeller's own ``IronWustiteBuffer``,
    below 1000 K its ``IronWustiteBufferHirschmann08`` form, on the Fe-"FeO" data of O'Neill &
    Pownceby (1993) over 833-1184 K. It agrees with the Hirschmann (2021) fit from 1000 to
    8148 K; below 1000 K it lies 0.019 dex (999 K) to 0.18 dex (700 K) lower.

    Parameters
    ----------
    config : Config
        PROTEUS configuration.
    hf_row : dict
        Current helpfile row.
    T : float
        Temperature of the solve [K].

    Returns
    -------
    float or None
        log10 fO2 [bar]; None under ``from_O_budget``, where the O budget constrains O, except
        at the seed call of the fO2 start mode (``proteus.outgas.fo2_start``).

    Raises
    ------
    ValueError
        If ``T`` or the offset is NaN or infinite.
    """
    source = call_fO2_source(config, hf_row)
    if source == 'user_constant':
        offset = config.outgas.fO2_shift_IW
    elif source == 'from_mantle_redox':
        offset = float(hf_row['fO2_shift_IW_mantle'])
    else:
        return None
    if not (np.isfinite(T) and np.isfinite(offset)):
        raise ValueError(
            f'O2 target under {source} is not finite: T = {T} K, offset = {offset}'
        )
    if _own_buffer_holds(config, source, T):
        from atmodeller import IronWustiteBuffer

        return float(IronWustiteBuffer(offset).log10_fugacity(T, 1.0))
    return float(OxygenFugacity(config.outgas.iw_buffer)(T, offset))


def _book_noble_rest(hf_row: dict, gases: list, bar_per_kg: float) -> list:
    """Book each noble gas outside the solve with a positive total in the gas phase.

    Its kg and mole totals become its atmosphere columns, so escape can remove it and its
    reservoirs sum to its total; its partial pressure is its weight, ``bar_per_kg`` [bar/kg]
    times its mass. Returns the booked gases.
    """
    from proteus.utils.constants import noble_gases

    rest = [g for g in noble_gases if g not in gases and hf_row[f'{g}_kg_total'] > 0.0]
    for g in noble_gases:  # the output reference scan resolves keys over a named list
        if g in rest:
            hf_row[f'{g}_kg_atm'] = hf_row[f'{g}_kg_total']
            hf_row[f'{g}_mol_atm'] = hf_row[f'{g}_mol_total']
            hf_row[f'{g}_bar'] = bar_per_kg * hf_row[f'{g}_kg_atm']
    return rest


def _leaf(table: dict, key: str) -> float:
    """One value of atmodeller's ``Output.to_dict`` (a (1, 1) array) as a float."""
    return float(np.ravel(table[key])[0])


def _write_unsolved_atmosphere(hf_row: dict, noble_alone: bool) -> None:
    """Write the atmosphere of a call that needs no solve.

    With ``noble_alone`` the noble gases are the atmosphere: ``P_surf`` [bar] is their weight
    over the surface, their partial pressures and vmrs follow their mole fractions, and
    ``atm_kg_per_mol`` is mass over moles. H, C, N, S and O, all below their thresholds, stay
    in the melt, where trapping returns them. Without it ``P_surf`` is 0, and the vmrs and
    ``atm_kg_per_mol`` keep their values, as in ``run_desiccated``. In both cases the derived
    IW offset and the O residual are undefined (NaN), and ``outgas_called`` and
    ``outgas_converged`` are 0.
    """
    from proteus.utils.constants import gas_list, noble_gases, vol_element_list

    _book_noble_rest(hf_row, [], 0.0)
    hf_row['P_surf'] = 0.0
    hf_row['fO2_shift_IW_derived'] = hf_row['O_res'] = float('nan')
    hf_row['outgas_called'] = hf_row['outgas_converged'] = 0.0
    if not noble_alone:
        log.warning('No volatile element budgets above threshold; skipping atmodeller')
        return
    log.warning('Only noble gases are above their limits; they form the atmosphere unsolved')
    for e in vol_element_list:
        hf_row[f'{e}_kg_liquid'] = max(0.0, hf_row[f'{e}_kg_total'])
    kg = sum(hf_row[f'{g}_kg_atm'] for g in noble_gases)
    mol = sum(hf_row[f'{g}_mol_atm'] for g in noble_gases)
    area = 4.0 * np.pi * float(hf_row['R_int']) ** 2  # m2
    hf_row['P_surf'] = kg * float(hf_row['gravity']) / area / 1e5
    hf_row['atm_kg_per_mol'] = kg / mol
    for s in gas_list:
        hf_row[f'{s}_vmr'] = hf_row[f'{s}_mol_atm'] / mol if s in noble_gases else 0.0
        hf_row[f'{s}_bar'] = hf_row[f'{s}_vmr'] * hf_row['P_surf']


def element_mass_threshold(
    config: Config, element: str, threshold: float, *, initial: bool, others: bool
) -> float:
    """Mass above which an element total enters the solve as a mass constraint [kg].

    ``threshold``, except for O after the init stage under
    :func:`proteus.outgas.common.o_is_trace_constraint` while ``others`` (H, C, N or S
    above ``threshold``), where it is at most ``O_TRACE_MIN_KG``.
    """
    if element == 'O' and not initial and others and o_is_trace_constraint(config):
        return min(threshold, O_TRACE_MIN_KG)
    return threshold


def calc_surface_pressures_atmodeller(
    dirs: dict, config: Config, hf_row: dict, *, initial: bool = False
):
    """Compute volatile partitioning using atmodeller.

    Solves for chemical equilibrium between the magma ocean and
    atmosphere, accounting for real gas EOS, solubility laws, and
    optionally condensation. Updates hf_row with partial pressures,
    VMRs, dissolved masses, and total surface pressure.

    Parameters
    ----------
    dirs : dict
        Directory paths.
    config : Config
        PROTEUS configuration object.
    hf_row : dict
        Current helpfile row (modified in place).
    initial : bool
        Whether this is an init-stage call. After the init stage, under
        :func:`proteus.outgas.common.o_is_trace_constraint`, O stays a mass
        constraint above ``O_TRACE_MIN_KG`` instead of the mass threshold: escape can take
        the O budget that sets fO2 below the threshold.

    Raises
    ------
    KeyError
        If a solve runs and the row has no ``M_int``, ``M_core`` or ``R_int``, or if noble
        gases alone form the atmosphere and it has no ``R_int`` or ``gravity``.
    ValueError
        If a solve runs and ``M_core`` is not in [0, ``M_int - M_dissolved_target``), if the
        ``R_int`` or ``gravity`` of the cases above is not positive and finite, if the kg total
        of a constrained element or a noble gas, or the temperature or IW offset of a buffered
        fO2 source, is not finite, or if
        ``planet.fO2_source = "from_O_budget"`` in the init stage, the O budget is at or
        below ``outgas.mass_thresh``, and another element has a mass constraint (H, C,
        N or S above the threshold, or a noble gas above ``NOBLE_MOL_FLOOR``).
    OxygenTraceSpent
        Under ``planet.fO2_source = "from_O_budget"`` after the init stage, if the O the
        solve sees (the total less trapped and held condensate) is at or below
        ``O_TRACE_MIN_KG`` (or a lower mass threshold) while H, C, N or S is above the element
        limit; the run then stops with status 19.
    RuntimeError
        If the solve does not converge, or if its output breaks a check: every
        written value finite and >= 0, the solved gas pressure equal to the sum of the
        partial pressures of the solved species, the mass of each constrained element equal
        to its constraint, the O2 activity equal to the fugacity target of a buffered source,
        and the planet mass of the solve equal to the dry interior mass plus the dissolved
        species mass.

    Notes
    -----
    The mass threshold is ``outgas.mass_thresh`` in the init stage and
    :func:`proteus.escape.common.mass_threshold` after it, or
    :func:`proteus.outgas.common.solve_threshold` for an element without a gas in the row: a
    margin that keeps it from alternating. The network holds a gas for every
    species whose elements have budgets (H, C, N, S above the mass threshold, O under
    ``from_O_budget`` above :func:`element_mass_threshold`, a noble gas above
    ``NOBLE_MOL_FLOOR`` moles), a dissolved species for each gas with a solubility law
    when ``Phi_global > 0``, and the condensates of the active elements. H, C, N or S that
    the solve leaves out is booked in ``{e}_kg_liquid``, also at ``Phi_global = 0``, so its
    reservoirs sum to its total; no species holds it, so it is in neither the gas, the
    dissolved mass nor the gravity. An empty atmosphere books no such mass. A noble gas
    below the floor keeps its kg total and is booked in the atmosphere: its partial pressure
    is the weight of its mass, added to ``P_surf``, so its vmr is a pressure share, not a
    mole share. ``atm_kg_per_mol``, total mass over total moles, holds its mass and moles, so
    the mean of the molar masses weighted by the vmrs differs from it. Under ``user_constant``
    with no budget above its threshold, the O2-only network is solved against the buffer.
    Under ``from_O_budget`` no solve runs with no budget above its threshold, or after the init
    stage with noble gases alone (:func:`_write_unsolved_atmosphere`): the noble gases are then
    the whole atmosphere, and the part of them that would dissolve in melt is neglected.

    atmodeller gets the interior mass without its dissolved target,
    ``M_int - M_dissolved_target``, with the core fraction ``M_core`` over it, and adds the
    dissolved species of the solve: its gravity is that of the mass below the surface. With
    a dry mantle its background melt mass is ``(M_int - M_core) * Phi_global``, the melt mass
    of CALLIOPE where ``M_mantle = M_int - M_core``. Volatiles that trapping withholds from
    the solve are in neither mass, so with ``outgas.trap_mode`` other than ``'none'`` the
    gravity and ``P_surf`` are low by about the trapped mass over ``M_int``.
    """
    from atmodeller import (
        ChemicalSpecies,
        EquilibriumModel,
        Parameters,
        Planet,
        PurePhase,
        ReservoirSpecies,
        SolverParameters,
        get_eos_models,
        get_solubility_models,
    )
    from atmodeller.parameters import FixedActivityConstraint

    from proteus.interior_struct.common import stored_dissolved_target
    from proteus.utils.constants import (
        condensate_density,
        gas_list,
        noble_gases,
        vol_element_list,
    )

    atm_config = config.outgas.atmodeller
    fO2_source = call_fO2_source(config, hf_row)
    species_elements = _SPECIES_ELEMENTS | {g: {g} for g in noble_gases}

    # O joins the mass constraints only under from_O_budget; otherwise the fO2 fixes it.
    constrained_elements = (
        ('H', 'C', 'N', 'S', 'O') if fO2_source == 'from_O_budget' else ('H', 'C', 'N', 'S')
    )
    totals = {
        e: float(hf_row.get(f'{e}_kg_total', 0.0))
        for e in constrained_elements + tuple(noble_gases)
    }
    for element, total in totals.items():
        if not np.isfinite(total):
            raise ValueError(
                f'{element}_kg_total is not finite ({total}) at the atmodeller call'
            )
    # Trace O sets the fO2 through H, C, N or S; without them it is left out, as below.
    threshold = config.outgas.mass_thresh if initial else mass_threshold(config, hf_row)
    nobles = {
        g: totals[g] for g in noble_gases if totals[g] / eval_gas_mmw(g) > NOBLE_MOL_FLOOR
    }
    limits = dict.fromkeys(constrained_elements, threshold)
    if not initial:
        limits = {e: solve_threshold(hf_row, e, threshold) for e in constrained_elements}
    others = any(totals[e] > limits[e] for e in ('H', 'C', 'N', 'S'))
    limits['O'] = o_min = element_mass_threshold(
        config, 'O', limits.get('O', threshold), initial=initial, others=others
    )
    mass_constraints = {e: totals[e] for e in constrained_elements if totals[e] > limits[e]}
    chemistry = bool(mass_constraints)
    mass_constraints |= nobles
    active = [sp for sp, els in species_elements.items() if els <= set(mass_constraints)]
    if fO2_source == 'from_O_budget' and not initial and others and totals['O'] <= o_min:
        # also an O that the withheld masses take a round-off below 0
        raise OxygenTraceSpent(totals['O'], o_min)

    T_magma = float(hf_row.get('T_magma', 3000.0))
    Phi_global = float(hf_row.get('Phi_global', 1.0))
    if T_magma < config.outgas.T_floor:
        T_magma = float(config.outgas.T_floor)
        log.warning('Outgassing temperature clipped to %.1f K' % T_magma)
    solve = fO2_source != 'from_O_budget' or (bool(mass_constraints) if initial else chemistry)
    if solve:  # each check of the inputs of the solve raises before the reset
        if fO2_source == 'from_O_budget' and 'O' not in mass_constraints:
            raise ValueError(
                'planet.fO2_source = "from_O_budget" requires hf_row["O_kg_total"] above '
                f'outgas.mass_thresh = {config.outgas.mass_thresh:.1e} kg, but it is '
                f'{totals["O"]:.3e} kg. Increase planet.elements.O_budget '
                '(in the fO2 start mode, outgas.fO2_shift_IW) or switch to '
                'fO2_source = "user_constant".'
            )
        M_dry = float(hf_row['M_int']) - stored_dissolved_target(hf_row)
        M_core, R_int = float(hf_row['M_core']), float(hf_row['R_int'])
        if not (np.isfinite(M_dry) and 0.0 <= M_core < M_dry):
            raise ValueError(
                f'M_core = {M_core!r} kg is not in [0, {M_dry!r}) kg, the interior mass less '
                'M_dissolved_target: the row is not a planet.'
            )
    planet = {'R_int': hf_row['R_int']} if solve or mass_constraints else {}
    if mass_constraints and not solve:  # the weight of noble gases alone
        planet['gravity'] = hf_row['gravity']
    for name, value in planet.items():
        if not 0.0 < float(value) < np.inf:
            raise ValueError(f'{name} = {value!r} is not positive and finite')
    log10_fO2 = _o2_log10_fugacity(config, hf_row, T_magma)

    # Every species column is rewritten; a species outside the solve reports 0, as in CALLIOPE.
    for sp in species_elements:
        hf_row[f'{sp}_bar'] = 0.0
        hf_row[f'{sp}_kg_atm'] = hf_row[f'{sp}_kg_liquid'] = hf_row[f'{sp}_kg_solid'] = 0.0
        hf_row[f'{sp}_mol_atm'] = hf_row[f'{sp}_mol_liquid'] = hf_row[f'{sp}_mol_solid'] = 0.0
        kg_total = float(hf_row.get(f'{sp}_kg_total', 0.0)) if sp in noble_gases else 0.0
        hf_row[f'{sp}_kg_total'] = kg_total  # a noble total is the escape-owned element total
        hf_row[f'{sp}_mol_total'] = kg_total / eval_gas_mmw(sp)
    for el in vol_element_list:
        hf_row[f'{el}_kg_atm'] = hf_row[f'{el}_kg_liquid'] = 0.0
        hf_row[f'{el}_kg_solid'] = hf_row[f'{el}_kg_condensed'] = 0.0
    for formula in condensate_density:
        hf_row[f'{formula}_cd_activity'] = hf_row[f'{formula}_cd_kg'] = 0.0

    if not solve:
        _write_unsolved_atmosphere(hf_row, noble_alone=bool(mass_constraints))
        return

    eos_models, solubility_models = get_eos_models(), get_solubility_models()
    gas, melt, cond, physics = [], [], [], []
    for sp in active:
        name = _ATMODELLER_NAME.get(sp, sp)
        eos = getattr(atm_config, f'eos_{sp}')
        gas.append(
            ChemicalSpecies.create_gas(name, **({'activity': eos_models[eos]} if eos else {}))
        )
        law = f'{sp}_basalt_jambon86' if sp in noble_gases else None
        law = getattr(atm_config, f'solubility_{sp}') if sp in _SOLUBLE else law
        physics.append((sp, eos, law))
        # atmodeller refuses a dissolved species without melt.
        if law and Phi_global > 0:
            melt.append(
                ReservoirSpecies.create_dissolved(name, solubility=solubility_models[law])
            )
    if atm_config.include_condensates:
        for formula in condensate_density:
            if set(re.findall(r'[A-Z][a-z]?', formula)) - {'O'} <= set(mass_constraints):
                cond.append(PurePhase.from_formula(formula))

    activity = {} if log10_fO2 is None else {'O2_g': FixedActivityConstraint(10.0**log10_fO2)}
    solver = {
        'atol': config.outgas.solver_atol,
        'rtol': config.outgas.solver_rtol,
        'max_steps': atm_config.solver_max_steps,
        'max_starts': atm_config.solver_multistart,
    }
    state = {
        'planet_mass': M_dry,
        'core_mass_fraction': M_core / M_dry,
        'mantle_melt_fraction': Phi_global,
        'surface_radius': R_int,
        'temperature': T_magma,
    }

    signature = (
        tuple(x.name for x in gas)
        + tuple(x.data.name for x in melt)
        + tuple(x.name for x in cond),
        tuple(physics),
        tuple(mass_constraints),
        tuple(activity),
        tuple(solver.values()),
    )
    model = _MODEL_CACHE.get(signature)
    if model is None:
        planet = Planet.from_species(
            tuple(gas), silicate_melt_species=tuple(melt), condensates=tuple(cond), **state
        )
        model = _MODEL_CACHE[signature] = EquilibriumModel(
            Parameters(
                planet,
                activity_constraints=activity,
                mass_constraints=mass_constraints,
                solver_parameters=SolverParameters(**solver),
            )
        )
    else:
        model = model.update_state(**state).update_constraints(
            mass_constraints=mass_constraints, activity_constraints=activity or None
        )
    log.debug(
        'Atmodeller solve: T=%.0f K, Phi=%.2f, species=%s, elements=%s',
        T_magma,
        Phi_global,
        signature[0],
        {k: f'{v:.2e}' for k, v in mass_constraints.items()},
    )
    output = model.solve_with_default()
    if not np.all(output.checked_solution.success):
        masses = ', '.join(f'{el} {kg:.3e}' for el, kg in mass_constraints.items())
        raise RuntimeError(
            f'atmodeller did not converge at T_magma = {T_magma:.0f} K, Phi = '
            f'{Phi_global:.3f} ({masses} kg): no attempt converged within '
            f'solver_multistart = {atm_config.solver_multistart} attempts of '
            f'solver_max_steps = {atm_config.solver_max_steps}. Raise '
            'outgas.atmodeller.solver_multistart or solver_max_steps.'
        )
    out = _TO_DICT(output)

    gas_sp = out['gas']['species']
    melt_sp = out.get('silicate_melt', {}).get('species', {'mass': {}, 'number_moles': {}})
    for sp in active:
        g, d = f'{_ATMODELLER_NAME.get(sp, sp)}_g', f'{_ATMODELLER_NAME.get(sp, sp)}_d'
        hf_row[f'{sp}_bar'] = _leaf(gas_sp['partial_pressure'], g)
        hf_row[f'{sp}_kg_atm'] = _leaf(gas_sp['mass'], g)
        hf_row[f'{sp}_mol_atm'] = _leaf(gas_sp['number_moles'], g)
        if d in melt_sp['mass']:
            hf_row[f'{sp}_kg_liquid'] = _leaf(melt_sp['mass'], d)
            hf_row[f'{sp}_mol_liquid'] = _leaf(melt_sp['number_moles'], d)
        if sp not in noble_gases:
            hf_row[f'{sp}_kg_total'] = hf_row[f'{sp}_kg_atm'] + hf_row[f'{sp}_kg_liquid']
            hf_row[f'{sp}_mol_total'] = hf_row[f'{sp}_mol_atm'] + hf_row[f'{sp}_mol_liquid']

    # A noble rest is part of the weight of the atmosphere; atmodeller's gas phase is not.
    P_solved = _leaf(out['gas']['phase'], 'pressure')
    n_solved = sum(hf_row[f'{sp}_mol_atm'] for sp in active)
    solved_state = out['state']
    rest = _book_noble_rest(
        hf_row,
        active,
        _leaf(solved_state, 'surface_gravity') / _leaf(solved_state, 'surface_area') / 1e5,
    )
    P_surf = P_solved + sum(hf_row[f'{g}_bar'] for g in rest)
    hf_row['P_surf'] = P_surf
    for s in gas_list:
        hf_row[f'{s}_vmr'] = float(hf_row.get(f'{s}_bar', 0.0)) / P_surf if P_surf > 0 else 0.0
    hf_row['atm_kg_per_mol'] = _leaf(out['gas']['phase'], 'molar_mass')
    if rest:  # mean molar mass of the gas with the rest in it
        kg = hf_row['atm_kg_per_mol'] * n_solved + sum(hf_row[f'{g}_kg_atm'] for g in rest)
        hf_row['atm_kg_per_mol'] = kg / (n_solved + sum(hf_row[f'{g}_mol_atm'] for g in rest))

    # Element reservoirs from atmodeller's element tables; condensed mass apart from the mantle.
    def _element_kg(phases, el):
        tables = [out[p]['elements']['mass'] for p in phases if p in out]
        return sum((_leaf(t, el) for t in tables if el in t), 0.0)

    condensed = [p for p in out if p.endswith('_cd')]
    left_out = set(constrained_elements) - set(mass_constraints)
    for el in vol_element_list:
        hf_row[f'{el}_kg_atm'] = _element_kg(['gas'], el)
        hf_row[f'{el}_kg_liquid'] = (  # an element left out stays in the melt
            max(0.0, totals[el]) if el in left_out else _element_kg(['silicate_melt'], el)
        )
        hf_row[f'{el}_kg_condensed'] = _element_kg(condensed, el)
    for formula in condensate_density:
        if (phase := out.get(f'{formula}_cd')) is not None:
            hf_row[f'{formula}_cd_activity'] = _leaf(
                phase['species']['activity'], f'{formula}_cd'
            )
            hf_row[f'{formula}_cd_kg'] = _leaf(phase['species']['mass'], f'{formula}_cd')
            log.info(
                'Condensate %s: activity=%.3f, condensed mass=%.2e kg',
                formula,
                hf_row[f'{formula}_cd_activity'],
                hf_row[f'{formula}_cd_kg'],
            )

    written = [f'{sp}_{c}' for sp in active for c in ('bar', 'kg_atm', 'kg_liquid', 'mol_atm')]
    written += [
        f'{el}_kg_{r}' for el in vol_element_list for r in ('atm', 'liquid', 'condensed')
    ]
    written += ['P_surf', 'atm_kg_per_mol']
    bad = [k for k in written if not 0.0 <= hf_row[k] < np.inf]  # False for NaN and inf
    if bad:
        raise RuntimeError(f'atmodeller output not finite and >= 0: {bad}')
    P_sum = sum(hf_row[f'{sp}_bar'] for sp in active)
    if abs(P_sum - P_solved) > _PRESSURE_RTOL * P_solved:
        raise RuntimeError(
            f'solved P_surf {P_solved} bar != sum of its partial pressures {P_sum} bar'
        )
    for el, target in mass_constraints.items():
        if el in noble_gases:
            got = hf_row[f'{el}_kg_atm'] + hf_row[f'{el}_kg_liquid']
        else:
            got = sum(hf_row[f'{el}_kg_{r}'] for r in ('atm', 'liquid', 'condensed'))
        if abs(got - target) > _CLOSURE_RTOL * target:
            raise RuntimeError(
                f'{el} closure: solve holds {got:.9e} kg, constraint {target:.9e} kg'
            )
    M_below = M_dry + sum(hf_row[f'{sp}_kg_liquid'] for sp in active)
    M_gravity = _leaf(solved_state, 'planet_mass')
    if not abs(M_gravity - M_below) <= _GRAVITY_RTOL * M_below:  # also fails on NaN
        raise RuntimeError(
            f'gravity mass {M_gravity:.12e} kg != dry interior + dissolved {M_below:.12e} kg'
        )
    log10_aO2 = float(np.log10(_leaf(gas_sp['activity'], 'O2_g')))
    if log10_fO2 is not None and abs(log10_aO2 - log10_fO2) > _FO2_ATOL_DEX:
        raise RuntimeError(
            f'O2 activity 10^{log10_aO2:.9f} != fugacity target 10^{log10_fO2:.9f}'
        )

    log.debug(
        'Atmodeller: P_surf=%.2f bar, MMW=%.3f g/mol', P_surf, hf_row['atm_kg_per_mol'] * 1e3
    )

    O_kg = sum(hf_row[f'O_kg_{r}'] for r in ('atm', 'liquid', 'condensed'))
    if fO2_source == 'from_O_budget' or _own_buffer_holds(config, fO2_source, T_magma):
        # The column is the offset from outgas.iw_buffer, also under atmodeller's own target.
        iw_buffer = OxygenFugacity(config.outgas.iw_buffer)
        hf_row['fO2_shift_IW_derived'] = log10_aO2 - float(iw_buffer(T_magma))
    if fO2_source == 'from_O_budget':
        # The O budget is the escape-owned constraint; the solve holds it to its residual.
        hf_row['O_res'] = O_kg - mass_constraints['O']
        hf_row['O_kg_total'] = mass_constraints['O']
    else:
        # A buffered fO2 derives the O inventory from H, C and S each call, as in CALLIOPE.
        hf_row['O_kg_total'] = O_kg
        hf_row['O_res'] = 0.0
