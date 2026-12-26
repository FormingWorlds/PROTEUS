"""Integration test: Aragog with constant material properties in a coupled run."""

from __future__ import annotations

import math

import pytest

from proteus.utils.constants import secs_per_year

pytestmark = [pytest.mark.integration, pytest.mark.timeout(600)]

CONFIG = """
config_version = "3.4"
[params.stop.iters]
    enabled = true
    minimum = 2
    maximum = 7
[star]
    module = "dummy"
    [star.dummy]
        radius = 1.0
[orbit]
    module = "none"
    semimajoraxis = 0.5
[planet]
    fO2_source = "user_constant"
    temperature_mode = "isentropic"
    ini_entropy = 3000.0
    [planet.elements]
        H_mode = "ppmw"
        H_budget = 100.0
[interior_struct]
    module = "dummy"
    core_frac = 0.55
    core_frac_mode = "radius"
    melting_dir = "Monteux-600"
[interior_energetics]
    module = "aragog"
    const_properties = true
    heat_radiogenic = false
[outgas]
    module = "dummy"
[atmos_clim]
    module = "dummy"
    surf_state = "fixed"
    rayleigh = false
[escape]
    module = "dummy"
    [escape.dummy]
        rate = 0.0
"""


@pytest.mark.physics_invariant
def test_constant_properties_cool_by_the_closed_heat_balance(
    proteus_multi_timestep_run, tmp_path
):
    """A liquid mantle with constant properties stays isentropic, so the mantle and the core
    cool together: F A dt = (rho V c_p + tfac M_core c_core) dT for the flux F of the step.

    The run uses the default Jacobian option. The table-based right-hand side cools the
    surface to 0 K within 100 years and misses the balance.
    """
    path = tmp_path / 'const.toml'
    path.write_text(CONFIG)
    runner = proteus_multi_timestep_run(path, num_timesteps=4, max_time=400.0, min_time=1.0)
    interior = runner.config.interior_energetics
    assert interior.aragog.backend == 'jax'
    rows = runner.hf_all[runner.hf_all['Time'] > 1.5].to_dict('records')
    assert len(rows) >= 3
    for old, new in zip(rows, rows[1:]):
        seconds = (new['Time'] - old['Time']) * secs_per_year
        heat = new['F_int'] * 4 * math.pi * new['R_int'] ** 2 * seconds
        volume = 4 / 3 * math.pi * (new['R_int'] ** 3 - new['R_core'] ** 3)
        capacity = interior.const_rho * volume * interior.const_Cp
        core = interior.core_tfac_avg * new['M_core'] * new['core_heatcap']
        assert old['T_magma'] - new['T_magma'] == pytest.approx(
            heat / (capacity + core), rel=5e-3
        )
        assert new['T_cmb'] == pytest.approx(new['T_magma'], rel=1e-3)
