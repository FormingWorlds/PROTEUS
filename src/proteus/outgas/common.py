# Shared code for outgassing wrapper
from __future__ import annotations

import math

from proteus.utils.constants import element_list, gas_list, noble_gases, vol_list

# Atoms per formula unit of every species in constants.vol_list (SiO excluded,
# as no backend outgasses it), splitting species masses into the element masses
# the whole-planet accounting keeps. Checked against vol_list at import.
VOLATILE_ELEMENT_STOICH: dict[str, dict[str, int]] = {
    'H2O': {'H': 2, 'O': 1},
    'CO2': {'C': 1, 'O': 2},
    'O2': {'O': 2},
    'H2': {'H': 2},
    'CH4': {'C': 1, 'H': 4},
    'CO': {'C': 1, 'O': 1},
    'N2': {'N': 2},
    'NH3': {'N': 1, 'H': 3},
    'S2': {'S': 2},
    'SO2': {'S': 1, 'O': 2},
    'H2S': {'H': 2, 'S': 1},
}

assert set(VOLATILE_ELEMENT_STOICH) == set(vol_list), (
    'VOLATILE_ELEMENT_STOICH must cover exactly constants.vol_list; '
    f'missing={set(vol_list) - set(VOLATILE_ELEMENT_STOICH)} '
    f'extra={set(VOLATILE_ELEMENT_STOICH) - set(vol_list)}'
)


# Columns an emptied atmosphere keeps, so AGNI still reads a composition and no
# mean molar mass is zero.
EMPTY_ATMOSPHERE_KEPT_KEYS = ('atm_kg_per_mol', *(f'{g}_vmr' for g in gas_list))

# An element that the last row left out returns above this multiple of the threshold [1].
RETURN_FACTOR = 1.025

# Lowest O budget atmodeller takes as a trace constraint [kg]; the run stops at it.
O_TRACE_MIN_KG = 1.0e6


def o_is_trace_constraint(config) -> bool:
    """Whether O stays a mass constraint below the mass threshold of the other elements.

    The threshold is :func:`proteus.escape.common.mass_threshold`. True only for atmodeller
    under ``planet.fO2_source = 'from_O_budget'``. There the volatile O sets fO2, so escape
    takes O at its escape share without the escape floor of
    ``escape.wrapper.calc_new_elements``, and after the init stage atmodeller keeps O as a
    mass constraint down to the lower of that threshold and :data:`O_TRACE_MIN_KG`. Any
    other value gives False.
    """
    module = getattr(getattr(config, 'outgas', None), 'module', None)
    source = getattr(getattr(config, 'planet', None), 'fO2_source', None)
    return bool(module == 'atmodeller' and source == 'from_O_budget')


def o_trace_others(totals: dict, threshold: float) -> bool:
    """Whether H, C, N or S is above ``threshold`` [kg] in ``totals`` [kg].

    ``threshold`` is :func:`proteus.escape.common.mass_threshold`. ``totals`` are the element
    totals that the atmodeller solve sees: the whole-planet totals less the trapped mass and,
    after the init stage, less the condensed mass held under ``outgas.prevent_desaturation``.
    Under :func:`o_is_trace_constraint` this decides whether the escape floor leaves O alone. A
    non-finite total counts as above; the solve raises on it.
    """
    return any(
        not math.isfinite(totals.get(e, 0.0)) or totals.get(e, 0.0) > threshold
        for e in ('H', 'C', 'N', 'S')
    )


def solve_threshold(hf_row: dict, element: str, threshold: float, skip: tuple = ()) -> float:
    """Mass below which the next chemistry solve leaves ``element`` out [kg].

    An element of the last solve leaves at ``threshold``, the
    :func:`proteus.escape.common.mass_threshold`. One without a gas in ``hf_row`` returns above
    ``RETURN_FACTOR`` times it beside an atmosphere heavier than ``threshold``. This threshold can
    be a share f = 1e-3 of the atmosphere mass, which the element raises, so a single limit would
    exclude it again on the next step. The factor must be at least 1 / (1 - f r), with r the gas
    mass per mass of the element: 23.8 at most, for H, C, N and S together.

    Parameters
    ----------
    hf_row : dict
        Row with the ``{gas}_bar`` [bar] and ``M_atm`` [kg] of the last solve.
    element : str
        H, C, N, S or O.
    threshold : float
        Mass threshold of this step [kg].
    skip : tuple
        Gases that the solver computes also for an element it leaves out.

    Returns
    -------
    float
        ``threshold``, or ``RETURN_FACTOR`` times it [kg].
    """
    gases = [s for s, atoms in VOLATILE_ELEMENT_STOICH.items() if element in atoms]
    present = any(hf_row.get(f'{s}_bar', 0.0) != 0.0 for s in gases if s not in skip)
    thin = hf_row.get('M_atm', math.nan) <= threshold  # too light to set the threshold
    return threshold if present or thin else RETURN_FACTOR * threshold


class OxygenTraceSpent(Exception):
    """Raised by the atmodeller solve after the init stage, under
    :func:`o_is_trace_constraint`, when the O it sees is at or below its threshold.

    The main loop drops the step and ends the run with status 19 on the helpfile row
    before it.
    """

    def __init__(self, o_kg: float, o_min: float):
        super().__init__(f'O budget {o_kg:.3e} kg is at or below {o_min:.1e} kg')
        self.o_kg, self.o_min = o_kg, o_min


def element_masses_from_species(species_kg: dict[str, float]) -> dict[str, float]:
    """Split per-species masses [kg] into per-element masses [kg].

    Each species mass is apportioned across its constituent elements by their
    share of the formula mass, so the element masses sum back to the species
    mass. A species absent from ``VOLATILE_ELEMENT_STOICH`` (a noble gas, a rock
    vapour) is carried through under its own symbol, which is how those species
    already appear in ``element_list``.

    Parameters
    ----------
    species_kg : dict
        Mass per gas species [kg].

    Returns
    -------
    dict
        Mass per element [kg], covering only the elements the input touches.
    """
    from proteus.utils.constants import element_mmw

    out: dict[str, float] = {}
    for species, mass in species_kg.items():
        if not mass:
            continue
        stoich = VOLATILE_ELEMENT_STOICH.get(species)
        if stoich is None:
            # Monatomic species (noble gases, rock vapours) are their own element.
            out[species] = out.get(species, 0.0) + float(mass)
            continue
        formula_mmw = sum(n * element_mmw[el] for el, n in stoich.items())
        if formula_mmw <= 0.0:
            continue
        for el, n in stoich.items():
            out[el] = out.get(el, 0.0) + float(mass) * (n * element_mmw[el] / formula_mmw)
    return out


def set_element_ratios(hf_row: dict) -> None:
    """Write each ``{e2}/{e1}_atm`` column of the row from the atmospheric element masses.

    A ratio whose numerator or denominator is below 1e-30 kg is set to 0; a ratio
    column absent from the row is left absent.
    """
    for e1 in element_list:
        for e2 in element_list:
            key = f'{e2}/{e1}_atm'
            if key not in hf_row:
                continue
            if min(hf_row[f'{e1}_kg_atm'], hf_row[f'{e2}_kg_atm']) < 1e-30:
                hf_row[key] = 0.0
            else:
                hf_row[key] = hf_row[f'{e2}_kg_atm'] / hf_row[f'{e1}_kg_atm']


# Content of the melt against its limits, from the last CALLIOPE solve
MELT_CONTENT_KEYS = (
    'S_ppmw_melt',
    'S_ppmw_limit',
    'N_ppmw_melt',
    'N_ppmw_limit',
    'melt_overfull',
)


def oxygen_budget(hf_row: dict) -> float:
    """O [kg] that a closed planet conserves: O of the volatiles less the O from the silicate.

    Sulfide and nitride take the place of O in the silicate melt, and that O joins the
    volatiles. The budget changes by escape and accretion alone, and it can be below 0.
    """
    return float(hf_row.get('O_kg_total', 0.0)) - float(hf_row.get('O_kg_from_silicate', 0.0))


def melt_silicate_oxygen(hf_row: dict) -> float:
    """O from the silicate [kg] that belongs to the S and N of the melt, without the trapped part."""
    keys = ('O_kg_from_silicate', 'O_kg_from_silicate_trapped')
    given, trapped = (float(hf_row.get(k, 0.0)) for k in keys)
    return max(0.0, given - trapped)


def oxygen_per_kg(config) -> tuple[float, float]:
    """O [kg/kg] that the silicate gives up per S and per nitride N of the melt.

    The values of CALLIOPE for ``outgas.calliope.melt_oxygen``; 0 for another module.
    """
    law = config.outgas.calliope.melt_oxygen if config.outgas.module == 'calliope' else 'none'
    if law == 'none':
        return 0.0, 0.0
    from calliope.melt_oxygen import oxygen_per_kg as calliope_oxygen_per_kg

    return calliope_oxygen_per_kg(law)


def expected_keys():
    """Helpfile keys that an outgassing module writes on every call.

    The pressures [bar], mixing ratios, masses [kg] and moles of each gas per
    reservoir, the element reservoirs, the atmospheric element mass ratios and
    the bulk columns. ``{e}_kg_total`` is left out for every element except O,
    since escape owns those totals.
    """
    copy_keys = [
        'P_surf',
        'P_vol',
        'P_vap',
        'M_atm',
        'M_vol_atm',
        'M_vaps',
        'atm_kg_per_mol',
        'fO2_shift_IW_derived',
        'fO2_shift_uncertainty',
        'O_res',
        'H2_miscible',
        'O_kg_from_silicate',
        'N_kg_nitride',
        *MELT_CONTENT_KEYS,
    ]

    # reservoirs
    res_list = ('atm', 'liquid', 'solid', 'total')

    # gases
    for s in gas_list:
        copy_keys.append(f'{s}_bar')
        copy_keys.append(f'{s}_vmr')
        for r in res_list:
            # A noble gas is also an element; its _kg_total is escape-owned
            # (like every non-O element total), so it is not copied from the
            # backend here. Its atm/liquid/solid reservoirs are.
            if not (r == 'total' and s in noble_gases):
                copy_keys.append(f'{s}_kg_{r}')
            copy_keys.append(f'{s}_mol_{r}')

    # elements. Every `_kg_total` is escape-owned except O, whose total the solver derives
    # under a held fO2; the wrapper restores the input O total under from_O_budget.
    # Monatomic vap_list species ('Si', 'Na', 'Fe') already added their keys above.
    for e in element_list:
        if e in noble_gases:
            continue  # noble reservoirs are handled in the gas-species loop
        for r in res_list:
            if (r != 'total') or (e == 'O'):
                key = f'{e}_kg_{r}'
                if key not in copy_keys:
                    copy_keys.append(key)

    # element mass ratios in atmosphere (must mirror the unordered-pair
    # registration in coupler.GetHelpfileKeys so run_desiccated zeros
    # them on desiccation instead of leaving stale ratios in hf_row).
    for e1 in element_list:
        for e2 in element_list:
            if (e1 == e2) or (f'{e1}/{e2}_atm' in copy_keys):
                continue
            copy_keys.append(f'{e2}/{e1}_atm')

    return copy_keys
