"""A planet that cools, freezes, traps melt, loses gas and melts again, for the silicate oxygen tests.

The functions of the main loop run as they are, in its order: trapping, escape, outgassing with
the real CALLIOPE, and the mass checks. The melt fraction, the temperature and the lost mass of
each step are given. The table holds the inputs of 40 planets, a Latin hypercube over the ranges
of its ``about`` [Earth masses, ppmw, dex]. ``CASES`` names the 4 that the detailed tests take.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLE = json.loads(
    (ROOT / 'tests' / 'data' / 'outgas' / 'melt_oxygen_planets.json').read_text()
)
PLANETS = {name: dict(zip(TABLE['inputs'], row)) for name, row in TABLE['planets'].items()}
CASES = {
    'sulfur_rich': 'planet_23',
    'nitrogen_rich': 'planet_16',
    'rich_in_both': 'planet_36',
    'oxygen_poor': 'planet_24',
}
M_EARTH, R_EARTH, G = 5.9722e24, 6.371e6, 6.6743e-11
N_NODES = 20
# Mass per mass of H in the planets of the table, about that of the Sun: fixed inputs, so that
# the stored offsets do not follow the ratios of planet.elements.<gas>_mode = 'solar'
NOBLE_PER_H = {'He': 0.379, 'Ne': 2.25e-3, 'Ar': 1.25e-4, 'Kr': 1.48e-7, 'Xe': 2.32e-8}


def config_of(planet: dict, law: str = 'sulfide_nitride', trap_mode: str = 'none'):
    """The all-options config with the volatiles, the start offset and the 2 settings."""
    from proteus.config import read_config_object

    config = read_config_object(ROOT / 'input' / 'all_options.toml')
    outgas, elements = config.outgas, config.planet.elements
    outgas.module, outgas.fO2_shift_IW = 'calliope', planet['dIW']
    outgas.trap_mode, outgas.calliope.melt_oxygen = trap_mode, law
    # CALLIOPE narrows the offset to 1e-8 dex, which closes O to 1e-8 and not to 1e-9
    outgas.solver_rtol, outgas.solver_atol = 1e-8, 1e-10
    outgas.calliope.solubility, outgas.calliope.nguess = True, 20
    config.planet.fO2_source = 'from_O_budget'
    elements.O_mode, elements.O_seed_at, elements.O_seed_T = 'ic_chemistry', 'reference', 2173.0
    config.planet.volatile_mode, elements.use_metallicity = 'elements', False
    config.planet.volatile_reservoir = 'mantle'
    for e in 'HCNS':
        setattr(elements, f'{e}_mode', 'ppmw')
        setattr(elements, f'{e}_budget', planet[f'{e}_ppmw'])
    for gas, per_h in NOBLE_PER_H.items():
        setattr(outgas.calliope, f'include_{gas}', True)
        setattr(elements, f'{gas}_mode', 'ppmw')
        setattr(elements, f'{gas}_budget', per_h * planet['H_ppmw'])
    return config


def start_row(planet: dict, phi: float = 1.0, T: float = 2173.0) -> dict:
    """Helpfile row of the planet with its volatiles not yet solved for.

    The radius law of a rocky planet, 1.13 (1.07 - 0.21 f_core) M^(1/3.7) Earth radii.
    """
    from proteus.utils.coupler import ZeroHelpfileRow

    mass, core = planet['planet_mass'] * M_EARTH, planet['core_frac']
    radius = 1.13 * (1.07 - 0.21 * core) * planet['planet_mass'] ** (1.0 / 3.7) * R_EARTH
    row = ZeroHelpfileRow() | {'M_mantle': mass * (1.0 - core), 'M_core': mass * core}
    row |= {'M_int': mass, 'M_planet': mass, 'R_int': radius, 'gravity': G * mass / radius**2}
    return row | {'Phi_global': phi, 'T_magma': T, 'Time': 0.0}


def node_melt(phi: float, width: float = 0.3) -> np.ndarray:
    """Melt fraction of 20 nodes of equal mass that freeze from the bottom, with the mean ``phi``.

    The mush is a linear ramp over ``width`` of the depth.
    """
    from scipy.optimize import brentq

    depth = (np.arange(N_NODES) + 0.5) / N_NODES

    def ramp(front):
        return np.clip((depth - front) / width, 0.0, 1.0)

    if phi <= 0.0 or phi >= 1.0:
        return np.full(N_NODES, float(phi >= 1.0))
    return ramp(brentq(lambda f: ramp(f).mean() - phi, -1.0, 1.0, xtol=1e-14))


def interior_of(row: dict) -> SimpleNamespace:
    """Interior state that both trapping schemes read, with the densities of a deep mantle."""
    n = N_NODES
    r = np.linspace(0.55, 1.0, n + 1) * row['R_int']
    rho_s, rho_l = np.linspace(4600.0, 3500.0, n + 1), np.linspace(4400.0, 3200.0, n + 1)
    return SimpleNamespace(
        radius=r, mass=np.full(n, row['M_mantle'] / n), density=np.full(n, 4000.0),
        rho_solid_b=rho_s, rho_melt_b=rho_l, g_b=np.full(n + 1, row['gravity']),
        temp=np.full(n, row['T_magma']), temp_melt=None, pres=np.linspace(1.3e11, 1e9, n),
        trap_record=None, trap_snapshot=None, trap_seed_snapshot=None, visc=None, phi=None,
        phi_b=None, rho_b=None, eddy_diff_b=np.full(n + 1, 1.0e-3),
    )  # fmt: skip


class Planet:
    """1 planet on a given path; ``rows`` holds the helpfile rows, the seed first."""

    def __init__(self, inputs: dict, output, law='sulfide_nitride', trap_mode='none', **start):
        from proteus.outgas.wrapper import calc_target_elemental_inventories, run_outgassing

        self.config = config_of(inputs, law, trap_mode)
        self.dirs, self.law = {'output': str(output)}, law
        row = start_row(inputs, **start)
        self.interior = interior_of(row)
        calc_target_elemental_inventories(self.dirs, self.config, row)
        run_outgassing(self.dirs, self.config, row, initial=True)
        self.rows, self.escaped = [row], [0.0]

    def step(self, phi: float, T: float, lost: float = 0.0, dt: float = 1.0e4) -> dict:
        """One step of the main loop to the melt fraction ``phi`` and the temperature ``T`` [K].

        ``lost`` is the share of the atmosphere that escapes; ``escaped`` keeps the O of it [kg].
        """
        from proteus.escape.wrapper import calc_new_elements, reservoir_mass
        from proteus.outgas.trapping import run_trapping
        from proteus.outgas.wrapper import run_outgassing
        from proteus.utils.constants import vol_element_list
        from proteus.utils.coupler import assert_mass_conservation

        config, inner = self.config, self.interior
        row = dict(self.rows[-1])
        row |= {'Time': row['Time'] + dt, 'Phi_global': phi}
        inner.phi = node_melt(phi)
        inner.phi_b = np.interp(np.arange(N_NODES + 1), np.arange(N_NODES) + 0.5, inner.phi)
        inner.rho_b = 1.0 / (
            inner.phi_b / inner.rho_melt_b + (1.0 - inner.phi_b) / inner.rho_solid_b
        )
        run_trapping(config, row, pd.DataFrame(self.rows), inner)
        row['T_magma'], before = T, row['O_kg_total']
        if lost > 0.0:
            size = sum(reservoir_mass(row, e, '_kg_atm', config) for e in vol_element_list)
            left = calc_new_elements(
                row, 1.0, 'outgas', min_thresh=1e16, esc_mass=lost * size, config=config,
                elements=list(vol_element_list),
            )  # fmt: skip
            row |= {f'{e}_kg_total': kg for e, kg in left.items()}
        self.escaped.append(before - row['O_kg_total'])
        run_outgassing(self.dirs, config, row, initial=False)
        assert_mass_conservation(
            row,
            require_atm_le_planet=False,
            check_element_closure=config.outgas.trap_mode != 'none',
            closure_rtol=config.outgas.solver_rtol,
        )
        self.rows.append(row)
        return row
