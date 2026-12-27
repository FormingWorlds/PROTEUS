"""
Unit tests for proteus.atmos_clim.dummy module

This module tests the dummy atmosphere model including:
- RunDummyAtm(): Main function orchestrating flux calculations and surface temperature
- Fixed surface temperature mode (surf_state='fixed')
- Conductive boundary layer mode (surf_state='skin') with root-finding
- Flux calculation physics (OLR, scattered SW, net flux)
- Scale height and observed radius calculations

Physics tested:
- Stefan-Boltzmann radiative transfer (σT⁴ scaling)
- Gamma-factor atmospheric opacity parameterization (0=transparent, 1=opaque)
- Solar flux geometry (zenith angle, albedo, s0_factor)
- Conductive boundary layer energy balance (skin conductivity)
- Scale height H = RT/(μg) for atmospheric thickness
- Net flux constraint (prevent warming: F_atm >= 0)

All tests use mocked config objects to isolate physics calculations (<100ms runtime).

Related documentation:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
- docs/Explanations/test_framework.md: Test tiers, physics invariants, and quality rules
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from proteus.utils.constants import const_R, const_sigma

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


# =======================================================================================
# SECTION: RunDummyAtm(), fixed surface temperature mode
# =======================================================================================


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_rundummyatm_fixed_surface():
    """Test dummy atmosphere with fixed surface temperature (surf_state='fixed').

    Physical scenario: Magma ocean planet with T_surf = T_magma (no conductive lid).
    Validates that surface temperature equals magma temperature and fluxes are calculated.
    """
    from proteus.atmos_clim.dummy import RunDummyAtm

    # Mock config for fixed surface state
    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.5  # Semi-opaque atmosphere
    config.atmos_clim.dummy.height_factor = 1.0
    config.orbit.zenith_angle = 0.0  # Subsolar point
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.1  # Low surface albedo
    config.atmos_clim.surf_state = 'fixed'
    config.planet.prevent_warming = False

    # Minimal dirs (not used in fixed mode but required by function signature)
    dirs = {}

    # Minimal hf_row for Earth-like planet
    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'T_magma': 1800.0,  # K; magma ocean temperature
        'albedo_pl': 0.3,  # Planetary albedo
        'F_ins': 1361.0,  # W/m²; Solar constant at 1 AU
        'atm_kg_per_mol': 0.029,  # kg/mol; mean molecular weight (N₂-like)
        'gravity': 9.8,  # m/s²; Earth surface gravity
        'R_int': 6.371e6,  # m; Earth radius
        'P_surf': 1e5,  # Pa; 1 bar surface pressure
    }

    # Call RunDummyAtm
    output = RunDummyAtm(dirs, config, hf_row)

    # Verify T_surf equals T_magma (fixed mode)
    assert output['T_surf'] == pytest.approx(1800.0, rel=1e-8)

    # Verify OLR > 0 (Stefan-Boltzmann emission)
    assert output['F_olr'] > 0.0

    # Verify net flux F_atm > 0 (radiative cooling)
    assert output['F_atm'] > 0.0

    # Verify scattered flux F_sct >= 0
    assert output['F_sct'] >= 0.0

    # Verify observed radius R_obs > R_int (atmosphere adds thickness)
    assert output['R_obs'] > hf_row['R_int']

    # Verify albedo is physical (0 <= albedo <= 1)
    assert 0.0 <= output['albedo'] <= 1.0


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_rundummyatm_transparent_atmosphere():
    """Test dummy atmosphere with gamma=0 (transparent atmosphere).

    Physical scenario: Planet with no atmospheric opacity (OLR = sigma T^4).
    Validates that gamma=0 gives full surface emission (no atmospheric absorption).
    """
    from proteus.atmos_clim.dummy import RunDummyAtm

    # Mock config with transparent atmosphere
    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.0  # Fully transparent
    config.atmos_clim.dummy.height_factor = 1.0
    config.orbit.zenith_angle = 0.0
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.0  # Zero surface albedo
    config.atmos_clim.surf_state = 'fixed'
    config.planet.prevent_warming = False

    dirs = {}

    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'T_magma': 1500.0,  # K
        'albedo_pl': 0.0,
        'F_ins': 1000.0,  # W/m²
        'atm_kg_per_mol': 0.044,  # kg/mol; CO₂-like
        'gravity': 10.0,  # m/s²
        'R_int': 6.0e6,  # m
        'P_surf': 1e5,  # Pa
    }

    # Call RunDummyAtm
    output = RunDummyAtm(dirs, config, hf_row)

    # With gamma=0, OLR should equal sigma T^4 exactly
    expected_olr = const_sigma * hf_row['T_magma'] ** 4.0
    assert output['F_olr'] == pytest.approx(expected_olr, rel=1e-8)
    # Exponent guard: a T^3 regression at T=1500 would land at
    # 5.67e-8 * 1500**3 = 1.91e2 W/m^2 vs T^4 at 2.87e5 W/m^2.
    # The two differ by a factor 1500 (well above any tolerance).
    wrong_t3 = const_sigma * hf_row['T_magma'] ** 3.0
    assert abs(output['F_olr'] - wrong_t3) > 1.0e4
    # Sign / positivity guard: Stefan-Boltzmann produces strictly positive
    # OLR for T > 0; a sign flip would land below zero.
    assert output['F_olr'] > 0.0


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_rundummyatm_opaque_atmosphere():
    """Test dummy atmosphere with gamma=1 (fully opaque atmosphere).

    Physical scenario: Planet with maximum atmospheric opacity (OLR = 0).
    Validates that gamma=1 gives zero OLR (complete atmospheric absorption).
    """
    from proteus.atmos_clim.dummy import RunDummyAtm

    # Mock config with opaque atmosphere
    config = MagicMock()
    config.atmos_clim.dummy.gamma = 1.0  # Fully opaque
    config.atmos_clim.dummy.height_factor = 1.0
    config.orbit.zenith_angle = 0.0
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.0
    config.atmos_clim.surf_state = 'fixed'
    config.planet.prevent_warming = False

    dirs = {}

    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'T_magma': 1500.0,  # K
        'albedo_pl': 0.0,
        'F_ins': 1000.0,  # W/m²
        'atm_kg_per_mol': 0.044,
        'gravity': 10.0,
        'R_int': 6.0e6,
        'P_surf': 1e5,
    }

    # Call RunDummyAtm
    output = RunDummyAtm(dirs, config, hf_row)

    # With gamma=1, OLR should be zero (fully absorbed by atmosphere)
    assert output['F_olr'] == pytest.approx(0.0, abs=1e-10)
    # Limit-input invariant: a regression that omitted the (1-gamma)
    # opacity factor would still emit ~sigma T^4 ~ 2.87e5 W/m^2 at
    # T_magma=1500 K (orders of magnitude above the 1e-10 tolerance).
    # Pin the symbolic limit with the absolute scale of the failure
    # mode.
    full_emission = const_sigma * hf_row['T_magma'] ** 4.0
    assert output['F_olr'] < full_emission * 1e-9


# =======================================================================================
# SECTION: RunDummyAtm(), conductive boundary layer (skin) mode
# =======================================================================================


@pytest.mark.unit
def test_rundummyatm_skin_mode():
    """Test dummy atmosphere with conductive boundary layer (surf_state='skin').

    Physical scenario: Planet with conductive lid separating surface from magma.
    Validates that T_surf < T_magma and energy balance F_net = F_conductive is satisfied.
    """
    from proteus.atmos_clim.dummy import RunDummyAtm

    # Mock config for skin mode
    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.5
    config.atmos_clim.dummy.height_factor = 1.0
    config.orbit.zenith_angle = 0.0
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.1
    config.atmos_clim.surf_state = 'skin'
    config.planet.prevent_warming = False
    config.atmos_clim.surface_k = 2.0  # W/(m·K); thermal conductivity
    config.atmos_clim.surface_d = 1000.0  # m; conductive lid thickness

    dirs = {}

    hf_row = {
        'boundary_layer_thickness': 1000.0,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'T_magma': 1800.0,  # K; magma temperature below lid
        'albedo_pl': 0.3,
        'F_ins': 1361.0,  # W/m²
        'atm_kg_per_mol': 0.029,
        'gravity': 9.8,
        'R_int': 6.371e6,
        'P_surf': 1e5,
    }

    # Call RunDummyAtm
    output = RunDummyAtm(dirs, config, hf_row)

    # Verify T_surf < T_magma (conduction cools surface)
    assert output['T_surf'] < hf_row['T_magma']

    # Verify T_surf is physical (> 0 K)
    assert output['T_surf'] > 0.0

    # Verify net flux F_atm > 0
    assert output['F_atm'] > 0.0

    # Verify observed radius includes atmosphere
    assert output['R_obs'] > hf_row['R_int']


@pytest.mark.unit
def test_rundummyatm_skin_convergence():
    """Test that skin mode root-finding converges successfully.

    Physical scenario: Standard Earth-like conductive lid parameters.
    Validates that scipy.optimize.root_scalar finds T_surf solution.
    """
    from proteus.atmos_clim.dummy import RunDummyAtm

    # Mock config with realistic skin parameters
    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.6
    config.atmos_clim.dummy.height_factor = 1.0
    config.orbit.zenith_angle = 30.0  # 30° zenith angle
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.2
    config.atmos_clim.surf_state = 'skin'
    config.planet.prevent_warming = False
    config.atmos_clim.surface_k = 3.0  # W/(m·K)
    config.atmos_clim.surface_d = 500.0  # m

    dirs = {}

    hf_row = {
        'boundary_layer_thickness': 500.0,  # m, written by the skin step
        'boundary_layer_conductivity': 3.0,  # W m-1 K-1
        'T_magma': 1600.0,  # K
        'albedo_pl': 0.25,
        'F_ins': 1200.0,  # W/m²
        'atm_kg_per_mol': 0.030,
        'gravity': 9.5,
        'R_int': 6.2e6,
        'P_surf': 1e5,
    }

    # Should converge without raising RuntimeError
    output = RunDummyAtm(dirs, config, hf_row)

    # Verify solution exists
    assert output['T_surf'] > 0.0
    assert output['T_surf'] < hf_row['T_magma']


# =======================================================================================
# SECTION: RunDummyAtm(), flux physics and edge cases
# =======================================================================================


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_rundummyatm_prevent_warming():
    """Test prevent_warming constraint enforces F_atm >= 1e-8 W/m².

    Physical scenario: Planet with near-zero or negative net flux.
    Validates that prevent_warming clamps F_atm to small positive value.
    """
    from proteus.atmos_clim.dummy import RunDummyAtm

    # Mock config with high albedo + low insolation → negative flux
    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.1  # Very transparent
    config.atmos_clim.dummy.height_factor = 1.0
    config.orbit.zenith_angle = 80.0  # High zenith angle (low flux)
    config.orbit.s0_factor = 0.1  # Very low insolation factor
    config.atmos_clim.surf_greyalbedo = 0.9  # High surface albedo
    config.atmos_clim.surf_state = 'fixed'
    config.planet.prevent_warming = True  # Enable constraint

    dirs = {}

    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'T_magma': 500.0,  # K; low surface temp
        'albedo_pl': 0.8,  # High planetary albedo
        'F_ins': 100.0,  # W/m²; very low insolation
        'atm_kg_per_mol': 0.044,
        'gravity': 5.0,
        'R_int': 3.0e6,
        'P_surf': 1e4,
    }

    # Call RunDummyAtm
    output = RunDummyAtm(dirs, config, hf_row)

    # Verify F_atm >= 1e-8 (prevent_warming enforced)
    assert output['F_atm'] >= 1.0e-8
    # Sign guard: a regression that flipped the clamp's sign would
    # produce a negative result not satisfying the >= 1e-8 already,
    # but pin positivity explicitly to discriminate the strict-zero
    # vs strict-positive boundary.
    assert output['F_atm'] > 0.0
    # Re-run with prevent_warming disabled on the same hf_row. The
    # unclamped F_atm must be identically positive here (T_magma=500 K
    # emits ~3.5e3 W/m^2 of OLR even at gamma=0.1) AND must not differ
    # from the clamped output, since the clamp only activates when
    # F_atm < 1e-8. A regression that always clamped (independent of
    # the prevent_warming flag) would produce 1e-8 here.
    config.planet.prevent_warming = False
    output2 = RunDummyAtm(dirs, config, hf_row)
    assert output2['F_atm'] == pytest.approx(output['F_atm'], rel=1e-12)
    assert output2['F_atm'] > 1.0


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_rundummyatm_scale_height():
    """Test scale height calculation H = RT/(μg).

    Physical scenario: Earth-like planet with known molecular weight and gravity.
    Validates that observed radius increases by atmospheric scale height.
    """
    from proteus.atmos_clim.dummy import RunDummyAtm

    # Mock config
    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.4
    config.atmos_clim.dummy.height_factor = 2.0  # 2x scale height
    config.orbit.zenith_angle = 0.0
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.1
    config.atmos_clim.surf_state = 'fixed'
    config.planet.prevent_warming = False

    dirs = {}

    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'T_magma': 1200.0,  # K
        'albedo_pl': 0.3,
        'F_ins': 1000.0,  # W/m²
        'atm_kg_per_mol': 0.029,  # kg/mol; N₂
        'gravity': 10.0,  # m/s²
        'R_int': 6.0e6,  # m
        'P_surf': 1e5,  # Pa
    }

    # Call RunDummyAtm
    output = RunDummyAtm(dirs, config, hf_row)

    # Calculate expected scale height manually
    H_expected = (const_R * output['T_surf']) / (hf_row['atm_kg_per_mol'] * hf_row['gravity'])

    # Verify R_obs = R_int + height_factor * H
    R_obs_expected = hf_row['R_int'] + config.atmos_clim.dummy.height_factor * H_expected
    assert output['R_obs'] == pytest.approx(R_obs_expected, rel=1e-8)
    # Monotonicity guard: the atmosphere always adds thickness, so
    # R_obs must strictly exceed R_int by a positive (height_factor * H).
    # At T~1200 K, mu=0.029, g=10, H ~ R*T/(mu*g) ~ 3.4e4 m, and
    # height_factor=2 puts R_obs about 6.8e4 m above R_int (far above
    # any tolerance). A sign-flipped or zero-H regression would either
    # subtract or land on R_int exactly.
    assert output['R_obs'] - hf_row['R_int'] > 1.0e4


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_rundummyatm_gobs_inverse_square_of_robs():
    """Observed gravity obeys the inverse-square law against R_obs.

    Physical scenario: the dummy atmosphere reports its constraining
    observable at the level R_obs, which sits height_factor scale heights
    above the surface R_int. Gravity is (R_int/R_obs)**2
    """
    from proteus.atmos_clim.dummy import RunDummyAtm

    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.4
    config.atmos_clim.dummy.height_factor = 3.0
    config.orbit.zenith_angle = 0.0
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.1
    config.atmos_clim.surf_state = 'fixed'
    config.planet.prevent_warming = False

    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'T_magma': 1200.0,  # K
        'albedo_pl': 0.3,
        'F_ins': 1000.0,  # W/m^2
        'atm_kg_per_mol': 0.029,  # kg/mol; N2
        'gravity': 10.0,  # m/s^2 surface gravity
        'R_int': 6.0e6,  # m
        'P_surf': 1e5,  # Pa
    }

    output = RunDummyAtm({}, config, hf_row)

    # Scaled gravity from surface
    g_expected = hf_row['gravity'] * (hf_row['R_int'] / output['R_obs']) ** 2
    assert output['g_obs'] == pytest.approx(g_expected, rel=1e-10)

    # g_obs must be strictly weaker than the surface gravity
    assert output['R_obs'] > hf_row['R_int']
    assert output['g_obs'] < hf_row['gravity']


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_rundummyatm_zenith_angle_effect():
    """Test that zenith angle reduces scattered solar flux via cosine factor.

    Physical scenario: Planet with varying solar geometry (0° vs 60° zenith).
    Validates that F_sct (scattered SW) decreases with increasing zenith angle.
    """
    from proteus.atmos_clim.dummy import RunDummyAtm

    # Mock config
    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.5
    config.atmos_clim.dummy.height_factor = 1.0
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.1
    config.atmos_clim.surf_state = 'fixed'
    config.planet.prevent_warming = False

    dirs = {}

    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'T_magma': 1500.0,  # K
        'albedo_pl': 0.3,
        'F_ins': 1361.0,  # W/m²
        'atm_kg_per_mol': 0.029,
        'gravity': 9.8,
        'R_int': 6.371e6,
        'P_surf': 1e5,
    }

    # Case 1: Zenith angle = 0° (subsolar point)
    config.orbit.zenith_angle = 0.0
    output_0deg = RunDummyAtm(dirs, config, hf_row)

    # Case 2: Zenith angle = 60° (oblique incidence)
    config.orbit.zenith_angle = 60.0
    output_60deg = RunDummyAtm(dirs, config, hf_row)

    # Verify F_sct (scattered SW) decreases with zenith angle
    # At 60 deg, cos(60) = 0.5, so F_D_SW is halved, thus F_sct is halved
    assert output_60deg['F_sct'] < output_0deg['F_sct']
    # Quantitative monotonicity: the cosine geometry predicts a factor
    # of ~2 reduction (cos(60)/cos(0) = 0.5). A regression that used
    # sin(theta) or omitted the geometry entirely would either invert
    # the ordering or leave the ratio at 1.0. Pin the magnitude of
    # the reduction within a wide band that still discriminates.
    ratio = output_60deg['F_sct'] / output_0deg['F_sct']
    assert 0.3 < ratio < 0.7


@pytest.mark.unit
@patch('proteus.atmos_clim.dummy.UpdateStatusfile')
def test_rundummyatm_invalid_surf_state(mock_update):
    """Test that invalid surf_state raises ValueError.

    Physical scenario: Configuration error with unrecognized surf_state.
    Validates proper error handling for invalid modes.
    """
    from proteus.atmos_clim.dummy import RunDummyAtm

    # Mock config with invalid surf_state
    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.5
    config.atmos_clim.dummy.height_factor = 1.0
    config.orbit.zenith_angle = 0.0
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.1
    config.atmos_clim.surf_state = 'invalid_state'  # Invalid
    config.planet.prevent_warming = False

    dirs = {}

    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'T_magma': 1500.0,
        'albedo_pl': 0.3,
        'F_ins': 1361.0,
        'atm_kg_per_mol': 0.029,
        'gravity': 9.8,
        'R_int': 6.371e6,
        'P_surf': 1e5,
    }

    # Verify ValueError is raised
    with pytest.raises(ValueError, match='Invalid surface state'):
        RunDummyAtm(dirs, config, hf_row)
    # Discrimination: a valid surface state on the same hf_row must
    # complete normally and return a well-formed output. This rules
    # out a regression that hard-raises on every input regardless of
    # surf_state (which would also pass the pytest.raises block).
    config.atmos_clim.surf_state = 'fixed'
    output = RunDummyAtm(dirs, config, hf_row)
    assert output['T_surf'] == pytest.approx(hf_row['T_magma'], rel=1e-8)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_rundummyatm_albedo_calculation():
    """Test albedo calculation (scattered SW / downwelling SW).

    Physical scenario: Planet with known surface and planetary albedo.
    Validates that output albedo = F_sct / F_D_SW is the surface albedo.
    """
    from proteus.atmos_clim.dummy import RunDummyAtm

    # Mock config with moderate surface albedo
    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.3
    config.atmos_clim.dummy.height_factor = 1.0
    config.orbit.zenith_angle = 0.0
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.3  # differs from 1 - a and from albedo_pl
    config.atmos_clim.surf_state = 'fixed'
    config.planet.prevent_warming = False

    dirs = {}

    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'T_magma': 1400.0,  # K
        'albedo_pl': 0.2,
        'F_ins': 1361.0,  # W/m²
        'atm_kg_per_mol': 0.029,
        'gravity': 9.8,
        'R_int': 6.371e6,
        'P_surf': 1e5,
    }

    # Call RunDummyAtm
    output = RunDummyAtm(dirs, config, hf_row)

    D0 = 1361.0 * (1.0 - 0.2) * 1.0 * 1.0
    olr = const_sigma * ((1.0 - 0.3) * 1400.0) ** 4
    assert output['albedo'] == pytest.approx(0.3, rel=1e-12)
    assert output['F_sct'] == pytest.approx(0.3 * D0, rel=1e-12)
    assert output['F_atm'] == pytest.approx(olr - 0.7 * D0, rel=1e-12)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_rundummyatm_albedo_zero_when_no_downwelling_flux():
    """Regression: zero instellation (F_ins=0, e.g. night side / a star
    that has switched off) drives the downwelling shortwave flux to zero.
    """
    from proteus.atmos_clim.dummy import RunDummyAtm

    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.3
    config.atmos_clim.dummy.height_factor = 1.0
    config.orbit.zenith_angle = 0.0
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.5
    config.atmos_clim.surf_state = 'fixed'
    config.planet.prevent_warming = False

    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'T_magma': 1400.0,
        'albedo_pl': 0.2,
        'F_ins': 0.0,  # no instellation -> fl_D_SW == 0.0
        'atm_kg_per_mol': 0.029,
        'gravity': 9.8,
        'R_int': 6.371e6,
        'P_surf': 1e5,
    }

    # Zero instellation gives zero albedo
    output = RunDummyAtm({}, config, hf_row)
    assert output['albedo'] == pytest.approx(0.0, abs=1e-15)

    # Discrimination: the rest of the flux chain (surface emission) is
    # unaffected by the F_ins=0 change, so F_olr must stay positive
    assert output['F_olr'] > 0.0


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_rundummyatm_albedo_formula_flux_positive():
    """The zero-flux guard must only fire on the degenerate F_ins=0 case;
    with positive instellation, the albedo is the reflected over the incident
    shortwave at the surface, ``surf_greyalbedo`` (the F_ins-dependent
    prefactor cancels between numerator and denominator).
    """
    from proteus.atmos_clim.dummy import RunDummyAtm

    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.3
    config.atmos_clim.dummy.height_factor = 1.0
    config.orbit.zenith_angle = 0.0
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.25
    config.atmos_clim.surf_state = 'fixed'
    config.planet.prevent_warming = False

    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'T_magma': 1400.0,
        'albedo_pl': 0.2,
        'F_ins': 1361.0,
        'atm_kg_per_mol': 0.029,
        'gravity': 9.8,
        'R_int': 6.371e6,
        'P_surf': 1e5,
    }

    # albedo derived correctly from F_ins and surf_greyalbedo
    output = RunDummyAtm({}, config, hf_row)
    assert output['albedo'] == pytest.approx(config.atmos_clim.surf_greyalbedo, rel=1e-12)

    # Discrimination: the zero-flux guard's hardcoded 0.0 must NOT have
    # leaked into this positive-flux case
    assert output['albedo'] != pytest.approx(0.0, abs=1e-6)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_rundummyatm_output_keys():
    """Test that all expected output keys are present in returned dictionary.

    Physical scenario: Standard Earth-like planet.
    Validates that output includes all required keys for downstream coupling.
    """
    from proteus.atmos_clim.dummy import RunDummyAtm

    # Mock config
    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.5
    config.atmos_clim.dummy.height_factor = 1.0
    config.orbit.zenith_angle = 0.0
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.1
    config.atmos_clim.surf_state = 'fixed'
    config.planet.prevent_warming = False

    dirs = {}

    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'T_magma': 1500.0,
        'albedo_pl': 0.3,
        'F_ins': 1361.0,
        'atm_kg_per_mol': 0.029,
        'gravity': 9.8,
        'R_int': 6.371e6,
        'P_surf': 1e5,
    }

    # Call RunDummyAtm
    output = RunDummyAtm(dirs, config, hf_row)

    # Verify all required keys are present
    required_keys = [
        'T_surf',
        'F_atm',
        'F_olr',
        'F_sct',
        'R_obs',
        'albedo',
        'p_xuv',
        'R_xuv',
        'T_xuv',
        'g_xuv',
        'p_obs',
        'P_surf_clim',
    ]
    for key in required_keys:
        assert key in output
    # The dummy XUV level coincides with the observed one, so its temperature
    # is the surface temperature and its gravity matches g_obs; hardcoded
    # zeros would fail both pins.
    assert output['T_xuv'] == pytest.approx(output['T_surf'], rel=1e-12)
    assert output['g_xuv'] == pytest.approx(output['g_obs'], rel=1e-12)
    assert output['g_xuv'] > 0.0
    # Positivity guard on the physical quantities: temperature, radii,
    # and pressures must all be strictly positive. A regression that
    # populated these keys with default zeros or NaN would still pass
    # the membership check above but fail the physics contract.
    assert output['T_surf'] > 0.0
    assert output['R_obs'] > 0.0
    assert output['P_surf_clim'] > 0.0


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_rundummyatm_clips_the_xuv_radius_to_the_hill_radius():
    """With the clip enabled and a Hill radius below the observed radius, the
    dummy XUV level moves to the Hill radius while the observed level stays,
    and g_xuv strengthens by the inverse square of the ratio.

    Discrimination: without the clip the XUV level coincides with the observed
    one and g_xuv equals g_obs; with it, g_xuv exceeds g_obs by the squared
    radius ratio, which the final pin resolves far outside tolerance.
    """
    from proteus.atmos_clim.dummy import RunDummyAtm

    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.5
    config.atmos_clim.dummy.height_factor = 1.0
    config.atmos_clim.dummy.fixed_flux = -1.0
    config.orbit.zenith_angle = 0.0
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.1
    config.atmos_clim.surf_state = 'fixed'
    config.planet.prevent_warming = False
    config.escape.effective_hill_clamp = True
    config.escape.hill_clamp_frac = 1.0

    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'T_magma': 2500.0,
        'albedo_pl': 0.1,
        'F_ins': 1000.0,
        'atm_kg_per_mol': 0.029,
        'gravity': 9.8,
        'R_int': 6.371e6,
        'P_surf': 1e5,
    }
    output = RunDummyAtm({}, config, dict(hf_row))
    r_obs = output['R_obs']
    assert r_obs > 6.371e6  # the scale height lifted the observed level

    # Hill radius between R_int and R_obs, so the clip engages.
    hf_row['hill_radius'] = 6.371e6 + 0.4 * (r_obs - 6.371e6)
    clipped = RunDummyAtm({}, config, dict(hf_row))

    assert clipped['R_xuv'] == pytest.approx(hf_row['hill_radius'], rel=1e-12)
    assert clipped['R_obs'] == pytest.approx(r_obs, rel=1e-12)  # untouched
    expected_g = 9.8 * (6.371e6 / hf_row['hill_radius']) ** 2
    assert clipped['g_xuv'] == pytest.approx(expected_g, rel=1e-10)
    assert clipped['g_xuv'] > clipped['g_obs']  # deeper level, stronger gravity
    assert clipped['g_xuv'] != pytest.approx(clipped['g_obs'], rel=1e-3)


# =======================================================================================
# SECTION: RunDummyAtm() fixed_flux bypass mode
# =======================================================================================


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_rundummyatm_fixed_flux_bypasses_grey_body_computation():
    """``config.atmos_clim.dummy.fixed_flux > 0`` short-circuits the
    full grey-body chain and returns the supplied flux directly.

    Physical scenario: forcing the atmosphere flux to a prescribed
    value, useful for parameter sweeps where the radiative response
    is held at a fixed offset. The wrapper must not call the Stefan-
    Boltzmann path; the returned ``F_atm`` and ``F_olr`` are exactly
    the configured flux and ``F_sct`` collapses to zero.
    """
    from proteus.atmos_clim.dummy import RunDummyAtm
    from proteus.utils.constants import gas_list

    config = MagicMock()
    config.atmos_clim.dummy.fixed_flux = 250.0  # W/m^2
    config.atmos_clim.dummy.height_factor = 1.0
    config.atmos_clim.surf_state = 'fixed'  # irrelevant in this branch
    config.planet.prevent_warming = False

    hf_row = {
        'T_magma': 1800.0,
        'P_surf': 1e5,
        'atm_kg_per_mol': 0.029,
        'gravity': 9.8,
        'R_int': 6.371e6,
        'albedo_pl': 0.3,
    }
    for g in gas_list:
        hf_row[f'{g}_vmr'] = 0.0
    hf_row['H2O_vmr'] = 0.5
    hf_row['CO2_vmr'] = 0.5

    output = RunDummyAtm({}, config, hf_row)

    # The fixed-flux mode pins F_atm and F_olr to the input and zeroes
    # the scattered shortwave contribution.
    assert output['F_atm'] == pytest.approx(250.0, rel=1e-12)
    assert output['F_olr'] == pytest.approx(250.0, rel=1e-12)
    assert output['F_sct'] == pytest.approx(0.0, abs=1e-15)
    assert output['albedo'] == pytest.approx(0.0, abs=1e-15)
    # Discrimination guard: a regression that fell through to the
    # grey-body branch on this config (e.g. by checking the wrong
    # attribute name) would compute F_olr via sigma * T^4 and land
    # around 5.95e5 W/m^2 for T_magma = 1800 K, three orders of
    # magnitude above the configured 250.
    assert output['F_olr'] < 1e3
    # T_surf must equal the magma temperature in this branch.
    assert output['T_surf'] == pytest.approx(1800.0, rel=1e-12)
    # Scale-height path is still taken: R_obs > R_int.
    assert output['R_obs'] > hf_row['R_int']
    # The XUV mixing ratios were copied from the volatile mixing
    # ratios. H2O and CO2 were set above; verify the pass-through.
    assert hf_row['H2O_vmr_xuv'] == pytest.approx(0.5, rel=1e-12)
    assert hf_row['CO2_vmr_xuv'] == pytest.approx(0.5, rel=1e-12)
    # An untouched species defaults to zero, not the MagicMock that a
    # raw .get on the missing key would otherwise return.
    assert hf_row['N2_vmr_xuv'] == pytest.approx(0.0, abs=1e-15)
    # Type guard: a regression that returned MagicMock here would not
    # be a plain float.
    assert isinstance(hf_row['N2_vmr_xuv'], float)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_rundummyatm_fixed_flux_returns_the_same_quantities_as_the_grey_body():
    """The fixed flux returns every key of the grey-body path, and its transit gravity g_obs
    follows the inverse-square law at R_obs; without the key a run keeps the old g_obs. The
    XUV level is limited to a Hill radius between R_int and R_obs, and g_xuv belongs to it."""
    from proteus.atmos_clim.dummy import RunDummyAtm

    config, hf_row, _ = _albedo_case(0.1, 'fixed')
    grey = RunDummyAtm({}, config, dict(hf_row))
    config.atmos_clim.dummy.fixed_flux = 250.0  # W m-2
    config.atmos_clim.dummy.height_factor = 8.0
    config.escape.effective_hill_clamp = True
    config.escape.hill_clamp_frac = 1.0
    hf_row['hill_radius'] = 6.6e6  # m
    fixed = RunDummyAtm({}, config, dict(hf_row))

    assert set(fixed) == set(grey)
    # R_obs = R_int + 8 R T / (mu g), with T = 2000 K, mu = 0.029 kg mol-1, g = 9.8 m s-2
    r_obs = 6.371e6 + 8.0 * const_R * 2000.0 / (0.029 * 9.8)
    assert fixed['g_obs'] == pytest.approx(9.8 * (6.371e6 / r_obs) ** 2, rel=1e-12)
    assert fixed['g_obs'] < 0.9 * 9.8  # far from the surface gravity
    assert fixed['R_xuv'] == pytest.approx(6.6e6, rel=1e-12)
    assert fixed['g_xuv'] == pytest.approx(9.8 * (6.371e6 / 6.6e6) ** 2, rel=1e-12)
    assert fixed['p_obs'] == fixed['p_xuv'] == pytest.approx(1e5, rel=1e-12)


@pytest.mark.unit
def test_rundummyatm_fixed_flux_ignored_when_value_non_positive():
    """``fixed_flux <= 0`` (the default sentinel) must fall through to
    the grey-body computation. Pinning fixed_flux = -1.0 confirms the
    sentinel is treated as a flag and not as a real flux value.
    """
    from proteus.atmos_clim.dummy import RunDummyAtm

    config = MagicMock()
    config.atmos_clim.dummy.fixed_flux = -1.0  # sentinel
    config.atmos_clim.dummy.gamma = 0.5
    config.atmos_clim.dummy.height_factor = 1.0
    config.orbit.zenith_angle = 0.0
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.1
    config.atmos_clim.surf_state = 'fixed'
    config.interior_energetics.module = 'aragog'  # anything other than 'boundary'
    config.planet.prevent_warming = False

    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'T_magma': 1800.0,
        'albedo_pl': 0.3,
        'F_ins': 1361.0,
        'atm_kg_per_mol': 0.029,
        'gravity': 9.8,
        'R_int': 6.371e6,
        'P_surf': 1e5,
    }

    output = RunDummyAtm({}, config, hf_row)

    # OLR must be the Stefan-Boltzmann value, not the sentinel.
    # sigma * (T - gamma*T)**4 = sigma * (T*0.5)**4 at gamma=0.5.
    assert output['F_olr'] > 0.0
    assert output['F_olr'] != pytest.approx(-1.0)
    # F_sct in the grey-body path is non-zero (zenith=0, albedo_s=0.1).
    assert output['F_sct'] > 0.0


@pytest.mark.unit
def test_rundummyatm_boundary_module_keeps_existing_t_surf():
    """When ``interior_energetics.module = 'boundary'`` and surf_state
    is ``'fixed'``, the dummy atmosphere must read the surface
    temperature from ``hf_row['T_surf']`` (already advanced by the
    boundary backend) rather than from ``hf_row['T_magma']``.
    """
    from proteus.atmos_clim.dummy import RunDummyAtm

    config = MagicMock()
    config.atmos_clim.dummy.fixed_flux = -1.0
    config.atmos_clim.dummy.gamma = 0.5
    config.atmos_clim.dummy.height_factor = 1.0
    config.orbit.zenith_angle = 0.0
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.1
    config.atmos_clim.surf_state = 'fixed'
    config.interior_energetics.module = 'boundary'
    config.planet.prevent_warming = False

    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'T_magma': 2000.0,
        'T_surf': 1450.0,  # distinct from T_magma to discriminate
        'albedo_pl': 0.3,
        'F_ins': 1361.0,
        'atm_kg_per_mol': 0.029,
        'gravity': 9.8,
        'R_int': 6.371e6,
        'P_surf': 1e5,
    }

    output = RunDummyAtm({}, config, hf_row)

    # In the boundary branch, T_surf is honoured as-is.
    assert output['T_surf'] == pytest.approx(1450.0, rel=1e-12)
    # Discrimination guard: a regression that always reads T_magma
    # would land at 2000 K, 550 K above the boundary-advanced value.
    assert output['T_surf'] < 1800.0


def _albedo_case(albedo_s, surf_state):
    """Dummy-atmosphere config and helpfile row with a known incident shortwave D0 [W m-2]."""
    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.3
    config.atmos_clim.dummy.height_factor = 1.0
    config.atmos_clim.dummy.fixed_flux = -1.0
    config.orbit.zenith_angle = 48.19
    config.orbit.s0_factor = 0.375
    config.atmos_clim.surf_greyalbedo = albedo_s
    config.atmos_clim.surf_state = surf_state
    config.planet.prevent_warming = False
    config.interior_energetics.module = 'dummy'
    hf_row = {'T_magma': 2000.0, 'albedo_pl': 0.1, 'F_ins': 1361.0, 'atm_kg_per_mol': 0.029,
              'gravity': 9.8, 'R_int': 6.371e6, 'P_surf': 1e5,
              'boundary_layer_thickness': 0.01, 'boundary_layer_conductivity': 2.0}  # fmt: skip
    D0 = 1361.0 * (1.0 - 0.1) * 0.375 * np.cos(48.19 * np.pi / 180.0)
    return config, hf_row, D0


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('albedo_s', [0.0, 0.1, 0.3, 1.0])
def test_rundummyatm_counts_the_surface_albedo_once(albedo_s):
    """The net surface flux is sigma((1 - gamma) T)^4 - (1 - albedo_s) D0, the reflected
    flux albedo_s D0 and the albedo albedo_s, for D0 the shortwave reaching the surface."""
    from proteus.atmos_clim.dummy import RunDummyAtm

    config, hf_row, D0 = _albedo_case(albedo_s, 'fixed')
    out = RunDummyAtm({}, config, hf_row)
    olr = const_sigma * ((1.0 - 0.3) * 2000.0) ** 4
    assert out['F_atm'] == pytest.approx(olr - (1.0 - albedo_s) * D0, rel=1e-13, abs=1e-9)
    assert out['F_sct'] == pytest.approx(albedo_s * D0, rel=1e-13, abs=1e-12)
    assert out['albedo'] == pytest.approx(albedo_s, rel=1e-13, abs=1e-15)


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('albedo_s', [0.0, 0.1, 0.3, 1.0])
def test_rundummyatm_skin_balance_counts_the_surface_albedo_once(albedo_s):
    """In skin mode the conducted flux through the lid equals the net flux with the
    absorbed shortwave (1 - albedo_s) D0 at the returned surface temperature."""
    from proteus.atmos_clim.dummy import RunDummyAtm

    config, hf_row, D0 = _albedo_case(albedo_s, 'skin')
    out = RunDummyAtm({}, config, hf_row)
    T = out['T_surf']
    net = const_sigma * ((1.0 - 0.3) * T) ** 4 - (1.0 - albedo_s) * D0
    assert net == pytest.approx(2.0 / 0.01 * (2000.0 - T), rel=1e-7)
    assert out['F_atm'] == pytest.approx(net, rel=1e-12)
    assert out['F_sct'] == pytest.approx(albedo_s * D0, rel=1e-13, abs=1e-12)
    assert out['albedo'] == pytest.approx(albedo_s, rel=1e-13, abs=1e-15)
    assert 0.0 < T < 2000.0


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_rundummyatm_without_shortwave_reports_the_olr_and_albedo_zero():
    """With no instellation and a nonzero surface albedo the net flux is the OLR, nothing
    is reflected and the albedo is 0."""
    from proteus.atmos_clim.dummy import RunDummyAtm

    config, hf_row, _ = _albedo_case(0.3, 'fixed')
    hf_row['F_ins'] = 0.0
    out = RunDummyAtm({}, config, hf_row)
    assert out['F_atm'] == pytest.approx(const_sigma * ((1.0 - 0.3) * 2000.0) ** 4, rel=1e-13)
    assert out['F_sct'] == 0.0
    assert out['albedo'] == 0.0


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('prevent_warming', [True, False])
def test_rundummyatm_prevent_warming_floors_a_warming_net_flux(prevent_warming):
    """When the absorbed shortwave exceeds the OLR the net flux is negative; prevent_warming
    holds it at 1e-8 W/m2, and without it the net flux keeps its value."""
    from proteus.atmos_clim.dummy import RunDummyAtm

    config, hf_row, _ = _albedo_case(0.9, 'fixed')
    config.atmos_clim.dummy.gamma = 0.999
    config.orbit.zenith_angle = 0.0
    config.planet.prevent_warming = prevent_warming
    hf_row.update(T_magma=100.0, albedo_pl=0.0)
    out = RunDummyAtm({}, config, hf_row)
    net = const_sigma * ((1.0 - 0.999) * 100.0) ** 4 - (1.0 - 0.9) * 1361.0 * 0.375
    assert net < 0.0
    assert out['F_atm'] == pytest.approx(1.0e-8 if prevent_warming else net, rel=1e-12)


# =======================================================================================
# SECTION: RunDummyAtm(), skin from saturated condensate layers
# =======================================================================================


def _saturation_dummy_config():
    """Dummy-atmosphere config with surface_d = surface_k = 'saturation'."""
    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.5
    config.atmos_clim.dummy.height_factor = 1.0
    config.atmos_clim.dummy.fixed_flux = -1.0
    config.orbit.zenith_angle = 0.0
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.1
    config.atmos_clim.surf_state = 'skin'
    config.atmos_clim.surface_d = 'saturation'
    config.atmos_clim.surface_k = 'saturation'
    config.planet.prevent_warming = False
    config.interior_energetics.module = 'dummy'
    return config


def _saturation_dummy_row(thickness, conductivity):
    """Mercury-like row with the skin [m, W m-1 K-1] written by update_surface_skin."""
    return {
        'T_magma': 1800.0,  # K
        'albedo_pl': 0.0,
        'F_ins': 9000.0,  # W m-2
        'atm_kg_per_mol': 0.044,
        'gravity': 3.7,
        'R_int': 2.4397e6,
        'P_surf': 10.0,
        'boundary_layer_thickness': thickness,
        'boundary_layer_conductivity': conductivity,
    }


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_rundummyatm_saturation_skin_is_fixed_until_a_layer_forms():
    """With no saturated layer (zero thickness) the surface sits at T_magma, as in the
    fixed state; a graphite layer then lowers T_surf, and its conductive flux
    k (T_magma - T_surf) / d balances the net radiative flux F_atm."""
    from proteus.atmos_clim.dummy import RunDummyAtm

    config = _saturation_dummy_config()
    fixed = RunDummyAtm({}, config, _saturation_dummy_row(0.0, 0.0))
    assert fixed['T_surf'] == pytest.approx(1800.0, rel=1e-12)

    d, k = 5.9, 100.0  # m, W m-1 K-1: 1e18 kg of graphite on Mercury
    skin = RunDummyAtm({}, config, _saturation_dummy_row(d, k))
    assert 0.0 < skin['T_surf'] < 1800.0
    F_cond = k * (1800.0 - skin['T_surf']) / d  # W m-2
    assert skin['F_atm'] == pytest.approx(F_cond, rel=1e-6)
    # The skin carries less heat than the bare surface radiates
    assert skin['F_atm'] < fixed['F_atm']


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_rundummyatm_saturation_skin_cools_the_surface_as_it_thickens():
    """A thicker layer of the same conductivity insulates more: T_surf and the flux
    both fall monotonically with the skin thickness read from the helpfile row."""
    from proteus.atmos_clim.dummy import RunDummyAtm

    config = _saturation_dummy_config()
    results = [RunDummyAtm({}, config, _saturation_dummy_row(d, 2.9)) for d in (0.1, 1.0, 10.0)]
    T_surf = [r['T_surf'] for r in results]
    F_atm = [r['F_atm'] for r in results]
    assert T_surf[0] > T_surf[1] > T_surf[2] > 0.0
    assert F_atm[0] > F_atm[1] > F_atm[2] > 0.0


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_rundummyatm_solves_the_parallel_balance_of_a_lid():
    """Under a live lid the dummy finds the surface temperature of the parallel balance of the
    lid part (from the lid base) and the open part (from the top node), not of the skin and
    T_magma alone."""
    from proteus.atmos_clim.dummy import RunDummyAtm

    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.0
    config.atmos_clim.dummy.height_factor = 1.0
    config.orbit.zenith_angle = 0.0
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.0
    config.atmos_clim.surf_state = 'skin'
    config.planet.prevent_warming = False
    hf_row = {
        'boundary_layer_thickness': 0.01,
        'boundary_layer_conductivity': 2.0,
        'T_magma': 1600.0,
        'lid_weight': 0.5,
        'lid_conductance': 100.0,
        'lid_T_base': 1440.0,
        'lid_T_node': 1550.0,
        'albedo_pl': 0.0,
        'F_ins': 0.0,
        'atm_kg_per_mol': 0.030,
        'gravity': 9.8,
        'R_int': 6.4e6,
        'P_surf': 1e5,
    }
    out = RunDummyAtm({}, config, hf_row)
    T = out['T_surf']
    G_skin = 2.0 / 0.01
    parallel = 0.5 * 100.0 * (1440.0 - T) + 0.5 * G_skin * (1550.0 - T)
    assert out['F_atm'] == pytest.approx(parallel, rel=1e-6)
    assert 0.0 < T < 1440.0


@pytest.mark.unit
@pytest.mark.parametrize('surf_state', ['skin', 'fixed'])
def test_dummy_net_flux_is_the_flux_of_the_run(surf_state):
    """net_flux at the surface temperature of a RunDummyAtm call gives the F_atm of that call."""
    from proteus.atmos_clim.dummy import RunDummyAtm, net_flux

    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.5
    config.atmos_clim.dummy.height_factor = 1.0
    config.orbit.zenith_angle = 0.0
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.1
    config.atmos_clim.surf_state = surf_state
    config.planet.prevent_warming = False
    config.interior_energetics.module = 'aragog'
    hf_row = {
        'boundary_layer_thickness': 1000.0,
        'boundary_layer_conductivity': 2.0,
        'T_magma': 1800.0,
        'T_surf': 1800.0,
        'albedo_pl': 0.3,
        'F_ins': 1361.0,
        'atm_kg_per_mol': 0.029,
        'gravity': 9.8,
        'R_int': 6.371e6,
        'P_surf': 1e5,
    }
    out = RunDummyAtm({}, config, hf_row)
    assert net_flux(config, hf_row, out['T_surf']) == pytest.approx(out['F_atm'], rel=1e-12)
    T = 1500.0
    want = const_sigma * (0.5 * T) ** 4 - (1.0 - 0.1) * 0.7 * 1361.0
    assert net_flux(config, hf_row, T) == pytest.approx(want, rel=1e-12)


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('fixed_flux', [-1.0, 250.0])
def test_rundummyatm_without_gas_puts_every_level_at_the_surface(fixed_flux):
    """A planet that lost all its gas has a mean molar mass of 0: no layer lies above the
    surface, so the observed and the XUV level are at R_int. A NaN molar mass stays visible."""
    from proteus.atmos_clim.dummy import RunDummyAtm

    config = MagicMock()
    config.atmos_clim.dummy.gamma = 0.4
    config.atmos_clim.dummy.height_factor = 3.0
    config.atmos_clim.dummy.fixed_flux = fixed_flux
    config.orbit.zenith_angle = 0.0
    config.orbit.s0_factor = 1.0
    config.atmos_clim.surf_greyalbedo = 0.1
    config.atmos_clim.surf_state = 'fixed'
    config.planet.prevent_warming = False
    row = {
        'boundary_layer_thickness': 0.01,  # m
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'T_magma': 1200.0,  # K
        'albedo_pl': 0.3,
        'F_ins': 1000.0,  # W m-2
        'atm_kg_per_mol': 0.0,  # kg mol-1
        'gravity': 10.0,  # m s-2
        'R_int': 6.0e6,  # m
        'P_surf': 0.0,  # bar
    }
    out = RunDummyAtm({}, config, dict(row))
    assert (out['R_obs'], out['R_xuv']) == (row['R_int'], row['R_int'])
    assert out['g_xuv'] == row['gravity']
    assert out['p_obs'] == 0.0 and out['F_atm'] > 0.0
    broken = RunDummyAtm({}, config, row | {'atm_kg_per_mol': float('nan')})
    assert math.isnan(broken['R_obs'])
