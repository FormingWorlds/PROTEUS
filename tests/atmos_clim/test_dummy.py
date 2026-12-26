"""Dummy climate when the volatile inventory cannot form a gas."""

from __future__ import annotations

import pytest

from proteus.atmos_clim.dummy import RunDummyAtm, _observed_radius
from proteus.config import read_config_object
from proteus.outgas.dummy import calc_surface_pressures_dummy

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.parametrize('fixed_flux', [-1.0, 100.0])
def test_dummy_oxygen_alone_has_no_atmospheric_height(config_dummy, fixed_flux):
    """The dummy species need H, C, N or S. Oxygen alone adds no height to the radius."""
    config = read_config_object(config_dummy)
    config.atmos_clim.dummy.fixed_flux = fixed_flux
    row = {
        'R_int': 6.0e6,
        'gravity': 10.0,
        'T_magma': 1800.0,
        'Phi_global': 0.5,
        'O_kg_total': 2.0 * config.outgas.mass_thresh,
        'albedo_pl': 0.1,
        'F_ins': 1000.0,
        'boundary_layer_thickness': 0.01,
        'boundary_layer_conductivity': 2.0,
    }
    calc_surface_pressures_dummy({}, config, row, initial=False)
    assert row['P_surf'] == row['atm_kg_per_mol'] == 0.0
    assert row['O_kg_total'] > config.outgas.mass_thresh

    result = RunDummyAtm({}, config, row)

    assert result['R_obs'] == result['R_xuv'] == row['R_int']
    assert result['p_obs'] == result['p_xuv'] == 0.0
    assert result['F_atm'] > 0.0
    if fixed_flux > 0:
        assert result['F_atm'] == fixed_flux


def test_gas_without_a_mean_molar_mass_is_an_error(config_dummy):
    """Only a column with neither pressure nor molar mass is empty; half of that is a fault."""
    config = read_config_object(config_dummy)
    row = {'R_int': 6.0e6, 'gravity': 10.0, 'P_surf': 1.0, 'atm_kg_per_mol': 0.0}
    with pytest.raises(ZeroDivisionError):
        _observed_radius(config, row, 1800.0)
    row['P_surf'] = 0.0
    assert _observed_radius(config, row, 1800.0) == row['R_int']
