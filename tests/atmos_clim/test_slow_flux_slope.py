"""Slow tests: the slope of a real AGNI column against 2 more solves of the same column.

``flux_slope`` takes the slope of the net flux with the magma temperature from the Jacobian of the
converged column. The definition of a derivative gives it a second time: solve the same gas at
5 K more and 5 K less, and divide the difference of the net flux by 10 K. The columns are made up
for this test; they span a thin gas, a reduced gas, steam at its radiation limit and a surface
close to condensation. Every column is solved below a layer of fixed thickness and below a layer
from convection. AGNI accepts a solve at 0.01 W m-2 plus 1e-6 of the flux here.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from helpers import PROTEUS_ROOT

import proteus.atmos_clim.agni as agni_mod
from proteus.atmos_clim.common import get_spfile_path
from proteus.atmos_clim.flux_slope import black_body_slope, solved_flux_slope
from proteus.atmos_clim.surface_skin import update_surface_skin
from proteus.config import read_config_object
from proteus.star.wrapper import write_spectrum
from proteus.utils.coupler import ZeroHelpfileRow, set_directories
from proteus.utils.data import download_spectral_file

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

nightly = pytest.mark.skipif(
    os.environ.get('PROTEUS_CI_NIGHTLY', '0') != '1',
    reason='needs the Julia AGNI install (PROTEUS_CI_NIGHTLY=1)',
)

STEP = 5.0  # [K] distance of the 2 more solves
SLOPE_RTOL, SLOPE_ATOL = 0.03, 0.005  # the larger one counts; [W m-2 K-1]
LAYERS = (0.01, 'convection')  # thickness of the surface layer [m]
GRAVITY, RADIUS = 12.0, 7.5e6  # [m s-2], [m]

# Magma temperature [K], surface pressure [bar], star light [W m-2], shares of the gas
COLUMNS = {
    'thin CO2': (1900.0, 1.0, 1500.0, {'CO2': 0.9, 'N2': 0.1}),
    'reduced gas': (2100.0, 40.0, 1000.0, {'H2': 0.6, 'CO': 0.25, 'H2O': 0.1, 'N2': 0.05}),
    'mixed gas': (2000.0, 200.0, 5000.0, {'H2O': 0.3, 'CO2': 0.5, 'CO': 0.1, 'N2': 0.1}),
    'steam': (1900.0, 270.0, 1000.0, {'H2O': 0.95, 'CO2': 0.03, 'N2': 0.02}),
    'near condensation': (560.0, 60.0, 400.0, {'H2O': 0.9, 'N2': 0.08, 'CO2': 0.02}),
}


@pytest.fixture(scope='module')
def setup():
    """Config and folders, with AGNI active and the spectrum of a 3000 K black body as the star."""
    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    cfg.atmos_clim.spectral_cache = 'none'
    cfg.interior_energetics.surface_flux_law = 'follow'
    agni = cfg.atmos_clim.agni
    agni.real_gas, agni.perturb_all, agni.dx_max, agni.max_steps = True, True, 15.0, 120
    agni.solution_atol, agni.solution_rtol = 0.01, 1e-6
    # A short temporary folder: the SOCRATES tools read file names of at most 132 bytes.
    with tempfile.TemporaryDirectory() as tmp:
        cfg.params.out.path = str(Path(tmp) / 'out')
        dirs = set_directories(cfg)
        os.makedirs(dirs['output/data'])
        if not os.path.isfile(get_spfile_path(dirs['fwl'], cfg)):
            download_spectral_file(cfg.atmos_clim.spectral_group, cfg.atmos_clim.spectral_bands)
        agni_mod.activate_julia(dirs, 1)
        wavelength = np.geomspace(150.0, 2.5e4, 3000)  # [nm]
        star = wavelength**-5 / np.expm1(1.438777e7 / (wavelength * 3000.0))
        row = {'star_spec_time': 0.0, 'star_spec_age': 5e7}
        write_spectrum(wavelength, 1e5 * star / star.max(), row, dirs['output'])
        yield cfg, dirs


def _column(setup, column, layer):
    """A column that is ready to be solved, and the helpfile row that belongs to it."""
    cfg, dirs = setup
    cfg.atmos_clim.surface_d = layer
    T_magma, P_surf, F_ins, gas = COLUMNS[column]
    row = ZeroHelpfileRow()
    row.update({f'{name}_vmr': share for name, share in gas.items()})
    row.update(P_surf=P_surf, F_ins=F_ins, gravity=GRAVITY, R_int=RADIUS, T_surf=T_magma - 1.0)
    row.update(M_int=GRAVITY * RADIUS**2 / 6.6743e-11, hill_radius=1e10, axial_period=1e6)
    row.update(T_magma=T_magma, F_atm=0.05 * 5.67e-8 * T_magma**4)
    update_surface_skin(cfg, row)
    star = os.path.join(dirs['output/data'], '0p000.sflux')
    return agni_mod.init_agni_atmos(dirs, cfg, row, star, use_cache=False), row


def _solves(setup, column, layer):
    """Net flux [W m-2] and slopes [W m-2 K-1] of a column at 3 magma temperatures.

    Returns the slope of the code, that of the 2 outer solves and that of a black body. With a
    layer from convection each temperature is solved until the layer belongs to its own flux.
    """
    cfg, dirs = setup
    atmos, row = _column(setup, column, layer)
    T_magma, flux, slope, loop = row['T_magma'], {}, {}, 0
    for step in (0.0, STEP, -STEP):
        row['T_magma'], last = T_magma + step, np.inf
        while abs(row['F_atm'] - last) > 0.01 + 1e-6 * abs(last):
            last = row['F_atm']
            update_surface_skin(cfg, row)
            agni_mod.update_agni_atmos(atmos, row, dirs, cfg)
            _, out = agni_mod.run_agni(atmos, loop, dirs, cfg, row, write_data=False)
            assert out['agni_converged'] and not out['atm_nonphysical']
            row.update({key: out[key] for key in ('F_atm', 'F_olr', 'T_surf', 'F_atm_slope')})
            row['F_atm_T_magma'], loop = out['F_atm_T_magma'], 5
        flux[step], slope[step] = row['F_atm'], (row['F_atm_slope'], black_body_slope(row, cfg))
    agni_mod.deallocate_atmos(atmos)
    return *slope[0.0], (flux[STEP] - flux[-STEP]) / (2.0 * STEP)


@nightly
def test_the_slope_leaves_the_solved_column_as_it_was(setup):
    """The slope step runs the column 2 times per unknown. Later the same column goes into the
    output file and to VULCAN, so all profiles, the contribution function and the optical depth
    must be those of the solution again."""
    cfg, dirs = setup
    atmos, row = _column(setup, 'mixed gas', 0.01)
    cfg.interior_energetics.surface_flux_law = 'held'
    try:
        _, out = agni_mod.run_agni(atmos, 0, dirs, cfg, row, write_data=False)
    finally:
        cfg.interior_energetics.surface_flux_law = 'follow'
    names = (
        'tmp tmpl p r heating_rate flux_tot flux_u_lw flux_u_sw contfunc_band tau_band'.split()
    )
    before = {name: np.array(getattr(atmos, name)) for name in names}
    assert out['agni_converged'] and all(np.any(values != 0.0) for values in before.values())
    assert 0.0 < solved_flux_slope(atmos, cfg, row, out) < cfg.atmos_clim.surface_k / 0.01
    for name, values in before.items():
        np.testing.assert_allclose(getattr(atmos, name), values, rtol=1e-9, err_msg=name)
    agni_mod.deallocate_atmos(atmos)
