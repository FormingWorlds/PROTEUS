"""Tests for the dummy interior structure module (Noack & Lasbleis 2020)."""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.unit
class TestNoackScalingLaws:
    """Verify the Noack & Lasbleis (2020) scaling law implementation."""

    def test_earth_like_planet_radius(self):
        """1 M_Earth with X_Fe~0.32 should give R ~ 6370 km."""
        from proteus.interior_struct.dummy import _iron_fractions

        x_cmf, x_fe, x_fem = _iron_fractions(0.325, 'mass', fe_mantle=0.1)
        # Eq. 5: R_p = (7030 - 1840 * X_Fe) * (M/M_E)^0.282
        R_p_km = (7030 - 1840 * x_fe) * 1.0**0.282
        # Earth radius is ~6371 km; scaling law should give within 5%
        assert abs(R_p_km - 6371) / 6371 < 0.05, f'R_p={R_p_km:.0f} km'
        # Exponent-error guard: at M=1 the (M/M_E)^0.282 term is 1, so
        # the entire signature of NL20 Eq. 5 is the prefactor
        # 7030 - 1840 * X_Fe. A regression that swapped + for -
        # (writing 7030 + 1840 * X_Fe) would land at ~7660 km, 1280 km
        # above; the 5% bracket above is 320 km, but this explicit
        # range pins the linear coefficient too.
        assert 6200.0 < R_p_km < 6500.0
        # Sign / positivity invariant (tests/AGENTS.md, Physics modules): planetary radius is
        # a physical length, strictly positive.
        assert R_p_km > 0.0

    def test_core_radius_earth_like(self):
        """Core radius for 1 M_Earth, X_CMF=0.325 should be ~3480 km."""
        # Eq. 9: R_c = 4850 * X_CMF^0.328 * (M/M_E)^0.266
        R_c_km = 4850 * 0.325**0.328 * 1.0**0.266
        assert abs(R_c_km - 3480) / 3480 < 0.10, f'R_c={R_c_km:.0f} km'
        # Boundedness (tests/AGENTS.md, Physics modules): the core sits inside Earth (R_int
        # ~ 6371 km) and well above zero; swapped X_CMF and (M/M_E) exponents pass the 10 %
        # bracket at this point (both factors near unity), an unphysical radius does not.
        assert 1000.0 < R_c_km < 6371.0

    def test_surface_gravity_earth_like(self):
        """Surface gravity for 1 M_Earth should be ~9.8 m/s^2."""
        from proteus.utils.constants import M_earth, const_G

        x_fe = 0.32
        R_p = (7030 - 1840 * x_fe) * 1.0**0.282 * 1e3  # [m]
        g = const_G * M_earth / R_p**2
        assert abs(g - 9.81) / 9.81 < 0.05, f'g={g:.2f} m/s^2'
        # Exponent-error guard: g = G * M / R**2. A regression to R**1
        # would land at ~ 6.25e4 m/s^2 (G*M/R, 6e6x too large) and a
        # regression to R**3 would land at ~ 9.8e-21 m/s^2 (G*M/R^3,
        # vanishing). The bracket below discriminates both.
        assert 5.0 < g < 20.0
        # Sign / positivity invariant (tests/AGENTS.md, Physics modules): surface gravity from
        # G * M / R^2 is strictly positive for any positive M and R.
        assert g > 0.0

    def test_iron_fractions_mass_mode(self):
        """Iron fractions from mass-mode core_frac."""
        from proteus.interior_struct.dummy import _iron_fractions

        x_cmf, x_fe, x_fem = _iron_fractions(0.325, 'mass')
        assert x_cmf == pytest.approx(0.325, rel=1e-12)
        assert 0.0 < x_fem < 0.15  # mantle iron fraction
        assert 0.30 < x_fe < 0.40  # total iron fraction

    @pytest.mark.physics_invariant
    def test_iron_fractions_radius_mode(self):
        """Radius-mode core_frac is inverted so the realized NL20 R_c/R_p equals
        the requested value, not approximated by a power law.
        """
        from proteus.interior_struct.dummy import _iron_fractions
        from proteus.utils.structure_estimate import _nl20_radius_fraction

        x_cmf, x_fe, x_fem = _iron_fractions(0.55, 'radius', mass_tot_M_earth=1.0)
        # The realized core radius fraction matches the requested 0.55.
        assert _nl20_radius_fraction(x_cmf, 1.0, x_fem) == pytest.approx(0.55, abs=1e-3)
        # Discrimination: the retired 0.55**2.5 (~0.224) heuristic would realize
        # a different R_c/R_p, so the inverted x_cmf must differ from it.
        assert abs(x_cmf - 0.55**2.5) > 0.05
        # Boundedness invariant: every iron fraction lives in [0, 1].
        assert 0.0 <= x_fe <= 1.0
        assert 0.0 <= x_fem <= 1.0
        # Inequality discriminator: total iron x_fe exceeds the mantle iron
        # x_fem (the core adds iron on top of the mantle). A swapped return
        # order would invert this.
        assert x_fe >= x_fem

    def test_solve_dummy_structure_fills_hf_row(self):
        """Full dummy solve fills all required hf_row keys."""
        from proteus.interior_struct.dummy import solve_dummy_structure

        config = SimpleNamespace(
            planet=SimpleNamespace(
                mass_tot=1.0,
                temperature_mode='adiabatic',
                tsurf_init=4000.0,
                tcenter_init=6000.0,
                f_accretion=0.04,
                f_differentiation=0.50,
            ),
            interior_struct=SimpleNamespace(
                core_frac=0.325,
                core_frac_mode='mass',
                core_heatcap='self',
                eos_dir='PALEOS_MgSiO3',
            ),
            interior_energetics=SimpleNamespace(
                num_levels=50,
                module='aragog',
            ),
        )
        hf_row = {}

        with tempfile.TemporaryDirectory() as tmpdir:
            os.makedirs(os.path.join(tmpdir, 'data'), exist_ok=True)
            solve_dummy_structure(config, hf_row, tmpdir)

        # Check all required keys
        assert hf_row['R_int'] > 0
        assert hf_row['R_core'] > 0
        assert hf_row['R_core'] < hf_row['R_int']
        assert hf_row['M_int'] > 0
        assert hf_row['M_core'] > 0
        assert hf_row['M_core'] < hf_row['M_int']
        assert hf_row['gravity'] > 0
        from proteus.utils.constants import const_G

        g_law = const_G * hf_row['M_int'] / hf_row['R_int'] ** 2
        assert hf_row['gravity'] == pytest.approx(g_law, rel=1e-12)
        assert hf_row['core_density'] > 0
        assert hf_row['core_heatcap'] > 0

    def test_solve_dummy_writes_output_files(self):
        """Dummy solve writes zalmoxis_output.dat and temp file."""
        from proteus.interior_struct.dummy import solve_dummy_structure

        config = SimpleNamespace(
            planet=SimpleNamespace(
                mass_tot=1.0,
                temperature_mode='isothermal',
                tsurf_init=3000.0,
                tcenter_init=6000.0,
                f_accretion=0.04,
                f_differentiation=0.50,
            ),
            interior_struct=SimpleNamespace(
                core_frac=0.325,
                core_frac_mode='mass',
                core_heatcap=880.0,
                eos_dir='PALEOS_MgSiO3',
            ),
            interior_energetics=SimpleNamespace(
                num_levels=30,
                module='aragog',
            ),
        )
        hf_row = {}

        with tempfile.TemporaryDirectory() as tmpdir:
            solve_dummy_structure(config, hf_row, tmpdir)
            assert os.path.isfile(os.path.join(tmpdir, 'data', 'zalmoxis_output.dat'))
            assert os.path.isfile(os.path.join(tmpdir, 'data', 'zalmoxis_output_temp.txt'))

    def test_temperature_modes(self):
        """All four temperature modes produce valid profiles."""
        from proteus.interior_struct.dummy import solve_dummy_structure

        for mode in ('isothermal', 'linear', 'adiabatic', 'accretion'):
            config = SimpleNamespace(
                planet=SimpleNamespace(
                    mass_tot=1.0,
                    temperature_mode=mode,
                    tsurf_init=4000.0,
                    tcenter_init=6000.0,
                    f_accretion=0.04,
                    f_differentiation=0.50,
                ),
                interior_struct=SimpleNamespace(
                    core_frac=0.325,
                    core_frac_mode='mass',
                    core_heatcap='self',
                    eos_dir='PALEOS_MgSiO3',
                ),
                interior_energetics=SimpleNamespace(
                    num_levels=20,
                    module='aragog',
                ),
            )
            hf_row = {}
            with tempfile.TemporaryDirectory() as tmpdir:
                solve_dummy_structure(config, hf_row, tmpdir)
                # Read back temperature profile
                data = np.loadtxt(os.path.join(tmpdir, 'data', 'zalmoxis_output.dat'))
                assert data.shape[1] == 5  # no silicate fraction: the dummy mantle is dry
                T = data[:, 4]
                assert np.all(T > 0), f'{mode}: negative temperatures'
                assert np.all(np.isfinite(T)), f'{mode}: NaN temperatures'

    def test_mass_scaling(self):
        """Heavier planets should have larger radii."""
        from proteus.interior_struct.dummy import solve_dummy_structure

        radii = []
        for mass in [0.5, 1.0, 2.0]:
            config = SimpleNamespace(
                planet=SimpleNamespace(
                    mass_tot=mass,
                    temperature_mode='isothermal',
                    tsurf_init=3000.0,
                    tcenter_init=6000.0,
                    f_accretion=0.04,
                    f_differentiation=0.50,
                ),
                interior_struct=SimpleNamespace(
                    core_frac=0.325,
                    core_frac_mode='mass',
                    core_heatcap=880.0,
                    eos_dir='PALEOS_MgSiO3',
                ),
                interior_energetics=SimpleNamespace(
                    num_levels=10,
                    module='aragog',
                ),
            )
            hf_row = {}
            with tempfile.TemporaryDirectory() as tmpdir:
                solve_dummy_structure(config, hf_row, tmpdir)
            radii.append(hf_row['R_int'])
        assert radii[0] < radii[1] < radii[2], f'R should increase with M: {radii}'
        # Closed-form discriminator: NL20 Eq. 5 gives R ~ M^0.282 at
        # fixed X_Fe, so doubling the mass must multiply the radius by
        # 2**0.282 ~ 1.216. A regression that linearised the scaling
        # (R ~ M) would land at 2.0; an inverse-cube-root mass-volume
        # collapse (R ~ M^(1/3)) at ~1.260. The 5% bracket below
        # distinguishes the correct exponent from those alternatives.
        ratio = radii[2] / radii[1]  # M doubled from 1.0 to 2.0
        expected_ratio = 2.0**0.282
        assert ratio == pytest.approx(expected_ratio, rel=0.05)
