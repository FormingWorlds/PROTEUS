"""Oxygen that dissolved sulfide and nitride set free from the silicate melt.

S dissolves in a reduced silicate melt as S(2-) and N as N(3-). Each takes the place of O(2-) in
the melt, 1 O per S and 1.5 O per N, and that O joins the volatiles. CALLIOPE counts it with
``outgas.calliope.melt_oxygen``; this module keeps the account of it on the helpfile row [kg]:

- ``O_kg_total`` is the O of the volatiles, in the gas, the melt and the solid;
- ``O_kg_from_silicate`` is the O that the S and N set free. The rock mass still holds it, so a
  mass sum over the elements and the rock takes it off once;
- ``O_kg_total - O_kg_from_silicate`` is the :func:`oxygen_budget`, which a closed planet
  conserves while S and N move between the gas and the melt. It is below 0 where the melt took up
  more S and N than the volatiles hold O for.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from proteus.config import Config

# Relative and absolute [kg] tolerance of the row check: the columns come from 1 solve and move
# together
ROW_RTOL = 1.0e-9
ROW_ATOL = 1.0


def oxygen_budget(hf_row: dict) -> float:
    """O [kg] that a closed planet conserves: O of the volatiles less the O from the silicate.

    The budget changes by escape and accretion alone, and it can be below 0.
    """
    return float(hf_row.get('O_kg_total', 0.0)) - float(hf_row.get('O_kg_from_silicate', 0.0))


def melt_silicate_oxygen(hf_row: dict) -> float:
    """O from the silicate [kg] that belongs to the S and N of the melt, without the trapped part."""
    given = float(hf_row.get('O_kg_from_silicate', 0.0))
    return max(0.0, given - float(hf_row.get('O_kg_from_silicate_trapped', 0.0)))


def oxygen_per_kg(config: Config) -> tuple[float, float]:
    """O [kg/kg] that the silicate gives up per S and per nitride N of the melt.

    The values of CALLIOPE for ``outgas.calliope.melt_oxygen``; 0 for another module.
    """
    law = config.outgas.calliope.melt_oxygen if config.outgas.module == 'calliope' else 'none'
    if law == 'none':
        return 0.0, 0.0
    from calliope.melt_oxygen import oxygen_per_kg as calliope_oxygen_per_kg

    return calliope_oxygen_per_kg(law)


class OxygenShortfall(RuntimeError):
    """The available oxygen [kg] is below the lower bound of the gas and melt."""


class ExchangeEnded(RuntimeError):
    """No gas state holds the oxygen budget after the last ocean melt freezes."""


def no_ocean_melt(config: Config, row: dict) -> bool:
    """Whether a step of ``trap_mode = 'layers'`` leaves no ocean to exchange gas with the mantle.

    An ocean fraction of 0 alone can be an unset column. It counts with a node in the mush, in a
    fully solid mantle, or after the end of the exchange, which lasts until a step writes an ocean.
    """
    return (
        row.get('trap_Phi_ocean') == 0
        and (
            float(row.get('trap_n_mush', 0.0)) > 0.0
            or row.get('Phi_global') == 0
            or row.get('gas_melt_exchange_ended') == 1
        )
        and config.outgas.trap_mode == 'layers'
    )


def check_oxygen_reach(config: Config, target: dict, melt_kg: float) -> None:
    """Stop with the cause where no gas and melt can hold the O budget of ``target`` [kg].

    The lowest budget has no O in the volatiles and all S and N in the melt; without melt it is
    0. A planet falls below it where its last melt is gone and the gas has too little O to give
    back. With ``outgas.trap_mode = 'layers'`` the run then goes on with the gas alone.

    Raises
    ------
    OxygenShortfall
        If the budget is below the lowest one.
    """
    per_s, per_n = oxygen_per_kg(config)
    reach = per_s * target['S'] + per_n * target['N'] if melt_kg > 0.0 else 0.0
    if target['O'] >= -reach:
        return
    cause = 'all S and N in the melt' if melt_kg > 0.0 else 'no melt in exchange with the gas'
    raise OxygenShortfall(
        f'With {cause} the planet lacks {-reach - target["O"]:.3e} kg of O: the S and N that '
        'leave the melt take back the O that they set free from the silicate, and the '
        'volatiles do not hold it. A real melt would keep a separate sulfide or nitride, which '
        'CALLIOPE does not have. outgas.trap_mode = "layers" goes on with the gas alone once no '
        'ocean melt is left, and outgas.calliope.melt_oxygen = "none" leaves this O out.'
    )


def _silicate_oxygen_fault(hf_row: dict, per_s: float, per_n: float) -> str:
    """Text of the masses [kg] whose O from the silicate is not that of their S and nitride N.

    ``per_s`` and ``per_n`` [kg/kg] are the O per S and per nitride N. The text is empty where
    every mass is finite and not below 0 and the row holds the relations to ``ROW_RTOL`` or
    ``ROW_ATOL``.
    """
    # Each pair: the melt, the trapped melt [kg]
    s2 = np.array([hf_row.get('S2_kg_liquid', 0.0), hf_row.get('S2_kg_trapped', 0.0)])
    n2 = np.array([hf_row.get('N2_kg_liquid', 0.0), hf_row.get('N2_kg_trapped', 0.0)])
    nitride = np.array(
        [hf_row.get('N_kg_nitride', 0.0), hf_row.get('N_kg_nitride_trapped', 0.0)]
    )
    whole = float(hf_row.get('O_kg_from_silicate', 0.0))
    trapped = float(hf_row.get('O_kg_from_silicate_trapped', 0.0))
    given, held = np.array([whole - trapped, trapped]), per_s * s2 + per_n * nitride
    masses = np.concatenate([s2, n2, nitride, [whole, trapped]])
    if (
        np.all(np.isfinite(masses) & (masses >= 0.0))
        and np.all(np.abs(given - held) <= ROW_ATOL + ROW_RTOL * whole)
        and np.all(nitride <= n2 + ROW_RTOL * n2.sum() + ROW_ATOL)
    ):
        return ''
    return (
        f'melt {given[0]:.12e} kg against {held[0]:.12e} kg, trapped {given[1]:.12e} kg '
        f'against {held[1]:.12e} kg, nitride N {nitride.tolist()} kg of {n2.tolist()} kg N2'
    )


def assert_silicate_oxygen(config: Config, hf_row: dict) -> None:
    """Runtime invariant: the O from the silicate is that of the S and nitride N in the mantle.

    ``O_kg_from_silicate`` and its trapped part equal 1 O per S and 1.5 O per nitride N of the
    dissolved and the trapped mass, and nitride is a part of its N2, to ``ROW_RTOL`` of the whole or
    1 kg.

    Raises
    ------
    RuntimeError
        If a mass [kg] is not finite or below 0, or one of these relations does not hold.
    """
    fault = _silicate_oxygen_fault(hf_row, *oxygen_per_kg(config))
    if fault:
        raise RuntimeError(
            'The O from the silicate is not that of the dissolved and trapped S and N: '
            f'{fault}. A step moved S or N without its O.'
        )


def settings_of_rows(rows: list[dict]) -> list[str]:
    """Values of ``outgas.calliope.melt_oxygen`` that every helpfile row of a run fits.

    Rows without S and N in the mantle fit each value, rows of a damaged file none.
    """
    from calliope.melt_oxygen import MELT_OXYGEN

    return [
        law
        for law, per_kg in MELT_OXYGEN.items()
        if not any(_silicate_oxygen_fault(row, *per_kg) for row in rows)
    ]
