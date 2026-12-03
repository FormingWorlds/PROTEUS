"""A stand-in for the atmodeller 2.x model and its ``Output.to_dict`` layout.

The wrapper tests patch ``atmodeller.EquilibriumModel`` with :class:`FakeModel`,
which records how the wrapper builds and updates the model and returns a
:class:`FakeOutput` from ``solve_with_default``. :func:`solved` builds that
output in the nested layout of atmodeller 2.1.1 (``gas``, ``silicate_melt``
and one ``<formula>_cd`` phase per condensate, each with ``species``,
``elements`` and ``phase`` tables), with the element tables summed from the
species masses so that the element closure of the output holds by construction.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np

from proteus.utils.constants import element_mmw


def _formula(name: str) -> dict[str, int]:
    """Atom counts of a Hill formula, for example ``'O2S'`` -> ``{'O': 2, 'S': 1}``."""
    return {el: int(n or 1) for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', name)}


def molar_mass(name: str) -> float:
    """Molar mass [kg/mol] of a Hill formula from ``element_mmw``."""
    return sum(n * element_mmw[el] for el, n in _formula(name).items())


def _a(value) -> np.ndarray:
    """The (1, 1) array shape of every leaf of ``Output.to_dict``."""
    return np.full((1, 1), value, dtype=float)


def _phase(species: dict[str, float], suffix: str) -> dict:
    """Species and element tables of one phase from species masses [kg]."""
    elements: dict[str, float] = {}
    for name, kg in species.items():
        for el, n in _formula(name).items():
            elements[el] = elements.get(el, 0.0) + kg * n * element_mmw[el] / molar_mass(name)
    return {
        'species': {
            'mass': {f'{s}_{suffix}': _a(kg) for s, kg in species.items()},
            'number_moles': {
                f'{s}_{suffix}': _a(kg / molar_mass(s)) for s, kg in species.items()
            },
        },
        'elements': {'mass': {el: _a(kg) for el, kg in elements.items()}},
    }


def solved(gas, melt=None, cd=None, success=True, pressure=None, molar_mass_gas=0.02):
    """Build a :class:`FakeOutput` in the atmodeller 2.1.1 ``to_dict`` layout.

    Parameters
    ----------
    gas : dict
        Hill formula (``'H2O'``, ``'O2S'``, ``'He'``) -> ``(partial pressure [bar], mass [kg])``.
        The O2 activity is its partial pressure (ideal gas).
    melt : dict, optional
        Hill formula -> dissolved mass [kg].
    cd : dict, optional
        Condensate formula (``'C'``) -> ``(activity, mass [kg])``.
    success : bool
        ``checked_solution.success``.
    pressure : float, optional
        Gas phase pressure [bar]; the sum of the partial pressures when None.
    molar_mass_gas : float
        Gas phase mean molar mass [kg/mol].
    """
    d = {'gas': _phase({s: kg for s, (_, kg) in gas.items()}, 'g')}
    d['gas']['species']['partial_pressure'] = {f'{s}_g': _a(p) for s, (p, _) in gas.items()}
    d['gas']['species']['activity'] = {f'{s}_g': _a(p) for s, (p, _) in gas.items()}
    total = sum(p for p, _ in gas.values()) if pressure is None else pressure
    d['gas']['phase'] = {'pressure': _a(total), 'molar_mass': _a(molar_mass_gas)}
    if melt is not None:
        d['silicate_melt'] = _phase(melt, 'd')
    for formula, (activity, kg) in (cd or {}).items():
        phase = _phase({formula: kg}, 'cd')
        phase['species']['activity'] = {f'{formula}_cd': _a(activity)}
        phase['species']['stable'] = {f'{formula}_cd': np.full((1, 1), activity >= 1.0)}
        d[f'{formula}_cd'] = phase
    return FakeOutput(d, success)


def element_totals(output: FakeOutput) -> dict[str, float]:
    """Element masses [kg] summed over every phase of a fake output."""
    totals: dict[str, float] = {}
    for phase in output.data.values():
        for el, kg in phase['elements']['mass'].items():
            totals[el] = totals.get(el, 0.0) + float(kg[0, 0])
    return totals


class FakeOutput:
    """``Output`` with ``checked_solution.success`` and ``to_dict(to_numpy=True)``."""

    def __init__(self, data: dict, success: bool = True):
        self.data = data
        self.checked_solution = SimpleNamespace(success=np.array([success]))

    def to_dict(self, to_numpy: bool = False) -> dict:
        """The nested output dictionary."""
        return self.data


class FakeModel:
    """``EquilibriumModel`` that records its build and updates and returns fixed outputs.

    Call the instance as the class: ``patch('atmodeller.EquilibriumModel', new=FakeModel(out))``.
    Each solve returns the next output of ``outputs`` (the last one repeats).
    """

    def __init__(self, *outputs: FakeOutput):
        self.outputs = list(outputs)
        self.parameters = []
        self.updates = []
        self.solves = 0

    def __call__(self, parameters):
        self.parameters.append(parameters)
        return self

    def update_state(self, **kwargs):
        self.updates.append(('state', kwargs))
        return self

    def update_constraints(self, **kwargs):
        self.updates.append(('constraints', kwargs))
        return self

    def solve_with_default(self):
        out = self.outputs[min(self.solves, len(self.outputs) - 1)]
        self.solves += 1
        return out
