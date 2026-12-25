"""Sign of the tidal work of the installed Obliqua and LovePy, for the modes a run stores.

An interior without an energy source of its own only takes energy from the tide. With the time
dependence exp(+i sigma t) this is sigma * Im(k) <= 0 for every mode. The interiors are a solid
mantle and a partly molten mantle with an ocean above it; the spin is retrograde, slower and
faster than the orbit. ``tests/orbit/test_passivity.py`` holds the same check of the PROTEUS
functions between the modules and the orbit, with analytic Love numbers.
"""

from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('juliacall')

from proteus.config import read_config_object
from proteus.orbit.common import Tides_t
from proteus.orbit.lovepy import import_lovepy, run_lovepy
from proteus.orbit.obliqua import import_obliqua, run_obliqua
from proteus.utils.constants import const_G
from proteus.utils.coupler import get_proteus_directories

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]

R_CORE, R_PLANET = 3.48e6, 6.371e6  # [m]
ORBIT = 7.9e-6  # orbital frequency of a 9.2 day orbit [rad/s]
SPINS = (-0.7, 0.4, 1.5, 2.3)  # rotation over orbital frequency
PERTURBER_MASS = {'star': 1.989e30, 'satellite': 7.35e22}  # [kg]


@pytest.fixture(scope='module')
def obliqua_dirs(tmp_path_factory):
    """Directories of a run, with Obliqua loaded into Julia."""
    dirs = get_proteus_directories()
    if not Path(dirs['obliqua'], 'Project.toml').is_file():
        pytest.skip('Obliqua is not installed (tools/get_obliqua.sh)')
    import_obliqua(dirs)
    output = str(tmp_path_factory.mktemp('obliqua'))
    return dirs | {'output': output, 'output/data': output}


def layered_planet(molten):
    """Mantle of 40 layers: solid, or with a mush above 40 % and an ocean above 70 % depth."""
    edges = np.linspace(R_CORE, R_PLANET, 41)
    middle = (edges[1:] + edges[:-1]) / 2
    zone = np.searchsorted([0.4, 0.7], (middle - R_CORE) / (R_PLANET - R_CORE)) * molten
    planet = types.SimpleNamespace(radius=edges, nlev_s=40, porosity=None, tides=np.zeros(40))
    planet.phi = np.array([0.0, 0.4, 1.0])[zone]
    # solid1d needs viscosity times frequency above 1e8 Pa in its softest layer
    planet.visc = np.array([1e21, 1e15, 0.1])[zone]  # [Pa s]
    planet.shear = np.array([8e10, 4e10, 1e-3])[zone]  # [Pa]
    planet.density = np.full(40, 4500.0)
    planet.mass = 4 / 3 * np.pi * np.diff(edges**3) * planet.density
    planet.bulk, planet.bulkd = np.full(40, 2e11), np.full(40, 2e11)
    planet.bulk_liq, planet.perm = np.full(40, 1e11), np.zeros(40)
    planet.bulk_visc = planet.visc * 4 / 3 / np.maximum(planet.phi, 1e-3)
    return planet


def orbit_row(spin, perturber):
    """Helpfile row of an eccentric orbit around the star, or of a satellite."""
    mass = PERTURBER_MASS[perturber]
    axis = (const_G * (mass + 6e24) / ORBIT**2) ** (1 / 3)
    suffix = '' if perturber == 'star' else '_sat'
    row = {'Time': 0.0, 'axial_period': 2 * np.pi / (spin * ORBIT), 'core_density': 10900.0}
    row |= {f'orbital_period{suffix}': 2 * np.pi / ORBIT, f'semimajorax{suffix}': axis}
    return row | {f'eccentricity{suffix}': 0.2, f'M_{"star" if not suffix else "sat"}': mass}


def tide_config(perturber):
    """Configuration of a run with 1-D orbit equations."""
    root = Path(get_proteus_directories()['proteus'])
    config = read_config_object(root / 'input' / 'tutorials' / 'tutorial_earth_moon.toml')
    config.orbit.perturber = perturber
    config.orbit.star_planet_model = 'sp1d' if perturber == 'star' else None
    config.interior_energetics.module = 'aragog'
    config.orbit.obliqua.n, config.orbit.obliqua.m = [2], [0, 2]
    return config


@pytest.mark.physics_invariant
@pytest.mark.parametrize('perturber', PERTURBER_MASS)
@pytest.mark.parametrize(
    'solid,fluid,mushy,molten',
    [
        pytest.param('solid0d', 'fluid1d', 'interp', True, id='solid0d-interp-partly_molten'),
        pytest.param('solid1d', 'fluid1d', 'none', False, id='solid1d-solid'),
        pytest.param('solid1d', 'fluid1d', 'none', True, id='solid1d-partly_molten'),
    ],
)
def test_obliqua_modes_take_energy_from_the_tide(
    solid, fluid, mushy, molten, perturber, obliqua_dirs
):
    """Every mode of Obliqua has the frequency m * spin - k * orbit and sigma * Im(k) <= 0."""
    config = tide_config(perturber)
    module = config.orbit.obliqua
    module.module_solid, module.module_fluid, module.module_mushy = solid, fluid, mushy
    signs = set()
    for spin in SPINS:
        planet, tides = layered_planet(molten), Tides_t()
        run_obliqua(orbit_row(spin, perturber), obliqua_dirs, planet, tides, config)
        modes = tides.get(primary='planet', perturber=perturber)
        expected = (modes.nmk[:, 1] * spin - modes.nmk[:, 2]) * ORBIT
        np.testing.assert_allclose(modes.sigma, expected, rtol=1e-9, atol=1e-9 * ORBIT)
        moving = np.abs(modes.sigma) > 1e-9 * ORBIT
        assert np.all(modes.sigma[moving] * modes.LNk.imag[moving] < 0)
        assert np.sum(planet.tides * planet.mass) > 0
        signs |= set(np.sign(modes.sigma[moving]))
    assert signs == {-1.0, 1.0}


@pytest.mark.physics_invariant
@pytest.mark.parametrize('perturber', PERTURBER_MASS)
def test_lovepy_modes_take_energy_from_the_tide(perturber):
    """LovePy returns a negative Im(k2) at the orbital frequency, and each of its 3 modes has
    sigma * Im(k) < 0."""
    try:
        import_lovepy()
    except Exception:
        pytest.skip('LovePy is not installed (tools/get_lovepy.sh)')
    planet, tides, config = layered_planet(False), Tides_t(), tide_config(perturber)
    imk2 = run_lovepy(orbit_row(1.0, perturber), {}, planet, tides, config)
    modes = tides.get(primary='planet', perturber=perturber)
    assert -1.5 < imk2 < 0
    assert np.all(modes.sigma * modes.LNk.imag < 0)
    np.testing.assert_allclose(np.abs(modes.sigma), ORBIT, rtol=1e-12)
    assert np.sum(planet.tides * planet.mass) > 0
