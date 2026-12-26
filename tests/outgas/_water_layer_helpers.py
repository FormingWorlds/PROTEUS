"""Shared inputs of the ``proteus.outgas.water_layer`` tests: the excerpt of the PALEOS water
table, the IAPWS melting pressure that measures its melting line, and a solved helpfile row."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from proteus.outgas.water_layer import build_water_table
from proteus.utils.constants import gas_list

EXCERPT = Path(__file__).parents[1] / 'data' / 'water_layer' / 'paleos_water_excerpt.npz'
R_EARTH = 6.371e6  # [m]
WATER_KEYS = (
    'P_gas',
    'H_kg_ocean',
    'O_kg_ocean',
    'H_kg_ice',
    'O_kg_ice',
    'P_ice_top',
    'T_ice_top',
    'D_ice_layer',
    'water_state',
)
OCEAN = 1.4e21  # [kg], the water of the Earth


@lru_cache(maxsize=1)
def excerpt():
    """Axes and grids (P [Pa], T [K], rho [kg m-3], s [J kg-1 K-1], phase) of the excerpt."""
    with np.load(EXCERPT) as z:
        data = {key: z[key] for key in ('P', 'T', 'rho', 's')}
        data['phase'] = z['phase_names'][z['phase']]
    return data


def columns(data, rows=slice(None), cols=slice(None)):
    """The excerpt as 5 table columns, over a part of the pressure rows and temperature columns."""
    P, T = np.meshgrid(data['P'][rows], data['T'][cols], indexing='ij')
    grids = (data[key][rows][:, cols].ravel() for key in ('rho', 's', 'phase'))
    return (P.ravel(), T.ravel(), *grids)


@lru_cache(maxsize=1)
def water():
    """The :class:`WaterTable` of the excerpt (1 bar to 25 GPa, 240 to 900 K)."""
    return build_water_table(*columns(excerpt()))


def iapws_melting_pressure(T):
    """Melting pressure [Pa] of ice III, V, VI and VII at ``T`` [K], 251.165 to 715 K.

    IAPWS R14-08(2011), Eqs. 2 to 5. It measures how far the melting line of the model is from
    the international standard. The model takes ice III from Eq. 2 too, in code of its own.
    """
    T = np.asarray(T, float)
    x5, x6, x7 = T / 256.164, T / 273.31, T / 355.0
    ice_III = 208.566e6 * (1.0 - 0.299948 * (1.0 - (T / 251.165) ** 60))
    ice_V = 350.1e6 * (1.0 - 1.18721 * (1.0 - x5**8))
    ice_VI = 632.4e6 * (1.0 - 1.07476 * (1.0 - x6**4.6))
    ice_VII = 2216.0e6 * np.exp(
        1.73683 * (1.0 - 1.0 / x7) - 0.0544606 * (1.0 - x7**5) + 0.806106e-7 * (1.0 - x7**22)
    )
    return np.select([T < 256.164, T < 273.31, T < 355.0], [ice_III, ice_V, ice_VI], ice_VII)


def config(water_layer='report', module='agni', offline=True):
    """Config stand-in with the 3 fields that the report reads."""
    return SimpleNamespace(
        outgas=SimpleNamespace(water_layer=water_layer),
        atmos_clim=SimpleNamespace(module=module),
        params=SimpleNamespace(offline=offline),
    )


def solved_row(oceans, T_surf=300.0, P_gas=100.0, gravity=9.81, other=None):
    """Row after an atmosphere step: ``oceans`` of condensed water below ``P_gas`` [bar] of gas.

    ``other`` maps further condensates to their mass per area [kg m-2].
    """
    area = 4.0 * np.pi * R_EARTH**2
    row = {f'{gas}_ocean': 0.0 for gas in gas_list} | (
        {f'{gas}_ocean': load for gas, load in (other or {}).items()}
    )
    row['H2O_ocean'] = oceans * OCEAN / area
    row |= {f'{gas}_kg_atm': 1.01 * area * row[f'{gas}_ocean'] for gas in gas_list}
    load = sum(row[f'{gas}_ocean'] for gas in gas_list)
    row |= {
        'P_surf': P_gas + gravity * load * 1e-5,
        'P_surf_clim': 0.4 * P_gas,
        'atm_converged': 1.0,
        'T_surf': T_surf,
        'R_int': R_EARTH,
        'gravity': gravity,
    }
    return row
