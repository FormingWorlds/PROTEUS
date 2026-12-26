"""O atoms of a helpfile row and of its sulfide and nitride, counted without the code under test.

The count takes the species masses [kg], the pressures [bar], the temperature and the IW offset
of a row, atomic weights of its own (IUPAC 2021, abridged) and the nitride term of Dasgupta et
al. (2022), Eq. 10. It reads no column with the O of an element or of the silicate.
"""

from __future__ import annotations

import math

WEIGHT = {'H': 1.008e-3, 'C': 12.011e-3, 'N': 14.007e-3, 'O': 15.999e-3, 'S': 32.06e-3}
# H, C, N, S and O atoms of the species of a gas-melt solve
ATOMS = {
    'H2O': (2, 0, 0, 0, 1),
    'CO2': (0, 1, 0, 0, 2),
    'O2': (0, 0, 0, 0, 2),
    'H2': (2, 0, 0, 0, 0),
    'CH4': (4, 1, 0, 0, 0),
    'CO': (0, 1, 0, 0, 1),
    'N2': (0, 0, 2, 0, 0),
    'NH3': (3, 0, 1, 0, 0),
    'S2': (0, 0, 0, 2, 0),
    'SO2': (0, 0, 0, 1, 2),
    'H2S': (2, 0, 0, 1, 0),
}


def oxygen_of(row: dict, reservoir: str) -> float:
    """O [mol] of the species in ``reservoir``: ``'atm'``, ``'liquid'``, ``'trapped'``."""
    total = 0.0
    for name, atoms in ATOMS.items():
        weight = sum(n * WEIGHT[e] for n, e in zip(atoms, 'HCNSO'))
        total += atoms[4] * row.get(f'{name}_kg_{reservoir}', 0.0) / weight
    return total


def nitride_kg(row: dict) -> float:
    """Nitride N [kg] of the melt: the first term of Dasgupta et al. (2022), Eq. 10, [ppmw]."""
    n2, whole = row['N2_bar'] * 1e-4, row['P_surf'] * 1e-4  # GPa
    ppmw = math.sqrt(n2) * math.exp(
        5908.0 * math.sqrt(whole) / row['T_magma'] - 1.6 * row['fO2_shift_IW_derived']
    )
    return ppmw * 1e-6 * row['M_mantle'] * row['Phi_global']


def silicate_oxygen(sulfide_kg: float, nitride_n_kg: float) -> float:
    """O [mol] that 1 O per S and 3 O per 2 N of the given masses [kg] take from the silicate."""
    return sulfide_kg / WEIGHT['S'] + 1.5 * nitride_n_kg / WEIGHT['N']


class NitrideLedger:
    """Nitride N [kg] of the trapped N2 of a mantle that freezes from the bottom.

    Each step that buries N2 adds a layer with the nitride share of the melt before it; a step
    that melts takes N2 back from the layer that froze last.
    """

    def __init__(self):
        self.layers, self.n2 = [], 0.0

    def follow(self, before: dict, after: dict) -> float:
        """Take the change of ``N2_kg_trapped`` between 2 rows; return the nitride held [kg]."""
        moved, self.n2 = after['N2_kg_trapped'] - self.n2, after['N2_kg_trapped']
        if moved > 0.0:
            self.layers.append([moved, nitride_kg(before) / before['N2_kg_liquid']])
        while moved < 0.0 and self.layers:
            layer = self.layers[-1]
            taken = min(-moved, layer[0])
            layer[0], moved = layer[0] - taken, moved + taken
            if layer[0] <= 1e-12 * max(self.n2, 1.0) or layer[0] == 0.0:
                self.layers.pop()
            if taken == 0.0:
                break
        return sum(kg * share for kg, share in self.layers)
