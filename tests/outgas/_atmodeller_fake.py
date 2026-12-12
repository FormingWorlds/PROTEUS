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

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from scipy.constants import gravitational_constant

from proteus.utils.constants import element_mmw, noble_gases

_GASES = ('H2O', 'CO2', 'H2', 'CH4', 'CO', 'N2', 'NH3', 'S2', 'SO2', 'H2S', 'O2', *noble_gases)


# The 10 columns of each species in the helpfile row.
FIELDS = ('bar', 'vmr', 'kg_atm', 'kg_liquid', 'kg_solid', 'kg_total',
          'mol_atm', 'mol_liquid', 'mol_solid', 'mol_total')  # fmt: skip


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


class Stop(Exception):
    """Raised by a :class:`FakeModel` without outputs at its solve; :func:`run` absorbs it."""


class FakeModel:
    """``EquilibriumModel`` that records its build and updates and returns fixed outputs.

    Call the instance as the class: ``patch('atmodeller.EquilibriumModel', new=FakeModel(out))``.
    Each solve returns the next output of ``outputs`` (the last one repeats); without
    outputs the solve raises :class:`Stop`, for a test of the network and constraints only.
    As atmodeller does, the output's ``state.planet_mass`` is the ``planet_mass`` given plus
    the dissolved species mass (left out with ``omit_dissolved``), times
    ``1 + gravity_mass_error``; ``surface_gravity`` and ``surface_area`` follow from it.
    """

    def __init__(
        self, *outputs: FakeOutput, gravity_mass_error: float = 0.0, omit_dissolved=False
    ):
        self.outputs = list(outputs)
        self.gravity_mass_error = gravity_mass_error
        self.omit_dissolved = omit_dissolved
        self.parameters = []
        self.updates = []
        self.solves = 0

    def __call__(self, parameters):
        self.parameters.append(parameters)
        self.planet_mass = float(parameters.state.background_planet_mass)
        self.radius = float(np.ravel(parameters.state.surface_radius)[0])
        return self

    def update_state(self, **kwargs):
        self.updates.append(('state', kwargs))
        self.planet_mass = float(kwargs['planet_mass'])
        self.radius = float(kwargs['surface_radius'])
        return self

    def update_constraints(self, **kwargs):
        self.updates.append(('constraints', kwargs))
        return self

    def solve_with_default(self):
        self.solves += 1
        if not self.outputs:
            raise Stop
        out = self.outputs[min(self.solves, len(self.outputs)) - 1]
        melt = out.data.get('silicate_melt', {'species': {'mass': {}}})['species']['mass']
        dissolved = 0.0 if self.omit_dissolved else sum(float(kg[0, 0]) for kg in melt.values())
        mass = (self.planet_mass + dissolved) * (1.0 + self.gravity_mass_error)
        state = {
            'planet_mass': _a(mass),
            'surface_gravity': _a(gravitational_constant * mass / self.radius**2),
            'surface_area': _a(4.0 * np.pi * self.radius**2),
        }
        return FakeOutput(out.data | {'state': state}, bool(out.checked_solution.success[0]))


def make_config(source: str = 'user_constant', shift: float = 2.0, condensates: bool = False):
    """MagicMock config with every atmodeller field the wrapper reads (H2O soluble only)."""
    config = MagicMock()
    config.outgas.module = 'atmodeller'
    config.outgas.fO2_shift_IW = shift
    config.outgas.T_floor = 1200.0
    config.outgas.mass_thresh = 1e8
    config.outgas.solver_atol = 1e-6
    config.outgas.solver_rtol = 1e-4
    atm = config.outgas.atmodeller
    atm.solver_max_steps = 1024
    atm.solver_multistart = 10
    atm.include_condensates = condensates
    for gas in ('H2O', 'CO2', 'H2', 'N2', 'S2', 'CO', 'CH4'):
        setattr(atm, f'solubility_{gas}', None)
    atm.solubility_H2O = 'H2O_peridotite_sossi23'
    for gas in _GASES:
        setattr(atm, f'eos_{gas}', None)
    config.planet.fO2_source = source
    return config


def make_row(T: float = 2500.0, phi: float = 1.0, cmf: float = 0.55, **kg) -> dict:
    """Helpfile row of a dry mantle with core mass fraction ``cmf`` and element totals [kg]."""
    M_int = 5.97e24
    row = {
        'M_int': M_int,
        'M_core': cmf * M_int,
        'M_mantle': (1.0 - cmf) * M_int,
        'R_int': 6.371e6,
        'T_magma': T,
        'Phi_global': phi,
        'gravity': 9.81,
    }
    for el in ('H', 'C', 'N', 'S', 'O', *noble_gases):
        row[f'{el}_kg_total'] = float(kg.get(el, 0.0))
    return row


def run(config, row, model, initial: bool = False):
    """Run the wrapper with ``model`` as EquilibriumModel; return the Planet and Parameters spies.

    ``initial`` is the init-stage flag of the wrapper call.
    """
    import atmodeller

    from proteus.outgas.atmodeller import calc_surface_pressures_atmodeller

    planet = patch.object(
        atmodeller.Planet, 'from_species', side_effect=atmodeller.Planet.from_species
    )
    params = patch('atmodeller.Parameters', side_effect=atmodeller.Parameters)
    with patch('atmodeller.EquilibriumModel', new=model), planet as p_spy, params as k_spy:
        try:
            calc_surface_pressures_atmodeller({'output': '/tmp'}, config, row, initial=initial)
        except Stop:
            pass
    return p_spy, k_spy


O_TRACE_DT_YR = 0.169  # step length of the case 32 row [yr]


def o_trace_case32():
    """Config and last row of the 1 Earth-mass atmodeller run with from_O_budget."""
    from proteus.config import read_config_object

    data = Path(__file__).parents[1] / 'data' / 'escape' / 'o_trace_case32'
    return read_config_object(data / 'config.toml'), json.loads((data / 'row.json').read_text())
