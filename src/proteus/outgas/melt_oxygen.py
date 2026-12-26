"""Oxygen that dissolved sulfide and nitride set free from the silicate melt.

S dissolves in a reduced silicate melt as S(2-) and N as N(3-). Each takes the place of O(2-) in
the melt, 1 O per S and 1.5 O per N, and that O joins the volatiles. CALLIOPE counts it with
``outgas.calliope.melt_oxygen``; this module keeps the account of it on the helpfile row [kg]:

- ``O_kg_total`` is the O of the volatiles, in the gas, the melt and the solid;
- ``O_kg_from_silicate`` is the part of it that the silicate gave up. The rock mass still holds
  this part, so a mass sum over the elements and the rock takes it off once;
- ``O_kg_total - O_kg_from_silicate`` is the :func:`oxygen_budget`, which a closed planet
  conserves while S and N move between the gas and the melt.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from proteus.config import Config


def oxygen_budget(hf_row: dict) -> float:
    """O [kg] that a closed planet conserves: O of the volatiles less the O from the silicate.

    The budget changes by escape and accretion alone. It is below 0 where the melt took up more
    S and N than the O that the volatiles started with accounts for.
    """
    return float(hf_row.get('O_kg_total', 0.0)) - float(hf_row.get('O_kg_from_silicate', 0.0))


def melt_silicate_oxygen(hf_row: dict) -> float:
    """O from the silicate [kg] that belongs to the S and N of the melt, without the trapped part."""
    keys = ('O_kg_from_silicate', 'O_kg_from_silicate_trapped')
    given, trapped = (float(hf_row.get(k, 0.0)) for k in keys)
    return max(0.0, given - trapped)


def oxygen_per_kg(config: Config) -> tuple[float, float]:
    """O [kg/kg] that the silicate gives up per S and per nitride N of the melt.

    The values of CALLIOPE for ``outgas.calliope.melt_oxygen``; 0 for another module.
    """
    law = config.outgas.calliope.melt_oxygen if config.outgas.module == 'calliope' else 'none'
    if law == 'none':
        return 0.0, 0.0
    from calliope.melt_oxygen import oxygen_per_kg as calliope_oxygen_per_kg

    return calliope_oxygen_per_kg(law)
