"""Surface pressure from the last AGNI column (``proteus.atmos_clim.shell_profile``) with the real AGNI.

The search for the surface pressure lays the pressure and density of a solved column under
another pressure, without a new solve. AGNI lays a column of one temperature there with its own
densities and its own hydrostatic integration. Both must hold the same gas.

Invariant: the layers of AGNI at the pressure of the search add up to the gas mass of the row.
"""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
from juliacall import Main as jl

from proteus.atmos_clim.agni import (
    activate_julia,
    init_agni_atmos,
    update_agni_atmos,
)
from proteus.atmos_clim.shell_profile import store_shell_profile
from proteus.outgas.mass_factor import find_mass_factor
from proteus.utils.constants import const_G
from tests.integration.test_integration_agni_transparent_limit import (
    RUN_NIGHTLY_SMOKE,
    _make_hf_row,
    _make_runner,
    _stellar_spectrum,
    write_spectrum,
)

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]


def _layer_mass(atmos):
    """Gas mass [kg] of the layers of AGNI, from their density and volume."""
    jl.AGNI.atmosphere.calc_layer_props_b(atmos)
    edge, density = np.array(atmos.rl), np.array(getattr(atmos, 'layer_ρ'))
    return float(np.sum(4.0 / 3.0 * np.pi * density * (edge[:-1] ** 3 - edge[1:] ** 3)))


@pytest.mark.physics_invariant
@pytest.mark.skipif(not RUN_NIGHTLY_SMOKE, reason='needs the Julia and AGNI binaries')
@pytest.mark.parametrize('p_flat, h2', [(3000.0, 0.85), (300.0, 0.0)], ids=['h2-he', 'steam'])
def test_agni_holds_the_gas_mass_at_the_pressure_of_the_search(request, p_flat, h2):
    """A column of one temperature is laid out at the pressure of a flat layer. At the pressure of
    the search AGNI lays out one with the gas mass of the row, and at the flat pressure one with
    20 % more for hydrogen and helium, and 2 % more for steam."""
    folder = tempfile.TemporaryDirectory()  # SOCRATES reads no path as long as tmp_path
    request.addfinalizer(folder.cleanup)
    runner = _make_runner(folder.name, spectral_file='greygas', surf_greyalbedo=0.1)
    dirs, config = runner.directories, runner.config
    config.atmos_clim.num_levels = 100
    config.outgas.module, config.outgas.spherical_mass = 'calliope', True
    os.makedirs(dirs['output/data'], exist_ok=True)
    write_spectrum(*_stellar_spectrum(), {'Time': 0.0, 'age_star': 4.6e9}, dirs['output'])
    activate_julia(dirs, 0)

    row = _make_hf_row(2200.0, p_flat) | {'F_ins': 900.0, 'hill_radius': 1.5e9}
    gases = {'H2': h2, 'He': 1.0 - h2, 'H2O': 0.0} if h2 else {'H2O': 1.0}
    row |= {f'{gas}_vmr': share for gas, share in gases.items()}
    row['axial_period'] = 1.0e9  # s, no rotation, which the factor leaves out
    mass = {'H2': 2.01588e-3, 'He': 4.0026e-3, 'H2O': 1.801528e-2}  # kg mol-1
    row |= {'R_int': 1.0e7, 'gravity': 20.0, 'M_int': 20.0 * 1.0e14 / const_G}  # 5 Earth masses
    row['atm_kg_per_mol'] = sum(mass[gas] * share for gas, share in gases.items())
    row['M_atm'] = 4.0 * np.pi * row['R_int'] ** 2 * p_flat * 1e5 / row['gravity']
    row['atm_mass_factor_used'] = 1.0
    atmos = init_agni_atmos(dirs, config, row, f'{dirs["output/data"]}/0.sflux', row_times=())
    atmos = update_agni_atmos(atmos, row, dirs, config)
    jl.AGNI.setpt.isothermal_b(atmos, row['T_surf'])
    jl.AGNI.atmosphere.calc_layer_props_b(atmos)
    column = SimpleNamespace(converged=True, _atm=atmos, shell_profile=None)
    store_shell_profile(column, row)

    factor = find_mass_factor(config, row, column.shell_profile)
    held = {}
    for name, pressure in (('search', p_flat / factor), ('flat', p_flat)):
        atmos = update_agni_atmos(atmos, row | {'P_surf': pressure}, dirs, config)
        held[name] = _layer_mass(atmos) / row['M_atm']
    assert held['search'] == pytest.approx(1.0, rel=5e-3)
    assert held['flat'] > (1.15 if h2 else 1.01)
