"""Sign of the tidal work of every source of Love numbers.

A tide with the time dependence exp(+i sigma t) heats a body at a rate proportional to
-sigma * Im(k), summed over its modes. An interior without an energy source of its own only
takes energy from the tide, so sigma * Im(k) <= 0 for every mode, at both signs of sigma. A
mode that breaks this drives the spin and the orbit the wrong way, also where the total
power stays positive.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

pytest.importorskip('juliacall')

from proteus.config._orbit import Dummy
from proteus.orbit import obliqua
from proteus.orbit.common import Tides_t
from proteus.orbit.dummy import run_dummy_tides
from proteus.orbit.lovepy import store_lovepy_tides
from proteus.orbit.orbit import _kept_loss
from proteus.orbit.response import ResponseTable
from tests.orbit.test_obliqua import (
    _make_config,
    _make_interior_t,
    _make_satellite_config,
    _patch_identity_conversions,
    _seed_planet_modes,
    _seed_satellite_dict_cache,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

ORBIT = 7.9e-6  # orbital frequency of a 9.2 day orbit [rad/s]
# Rotation over orbital frequency: retrograde, slower than the orbit, 3:2 and faster
SPINS = {'retrograde': -0.7, 'slow': 0.4, 'three_halves': 1.5, 'fast': 2.3}
MODES = np.array([(2, m, k) for m in (0, 2) for k in range(-2 if m else 0, 8)])


def maxwell(sigma):
    """Degree-2 Love number of a homogeneous Maxwell body, for exp(+i sigma t)."""
    return 0.3 + 1.2 / (1 + 1j * np.asarray(sigma) * 3e5)


def obliqua_modes(spin, perturber, monkeypatch):
    """Modes that run_obliqua stores for a planet with a Maxwell response."""
    sigma = (MODES[:, 1] * spin - MODES[:, 2]) * ORBIT
    interior = _make_interior_t(3)
    result = (np.zeros(3), 0.0, list(MODES), sigma, maxwell(sigma), {'mass': interior.mass})
    _patch_identity_conversions(monkeypatch, obliqua)
    monkeypatch.setattr(obliqua, '_run_tides', lambda *args: result)
    monkeypatch.setattr(obliqua, 'sync_log_files', lambda *args: None)
    monkeypatch.setattr(obliqua, '_padded_obliqua_k_range', lambda *args: (None, None))
    row = {'axial_period': 2 * np.pi / (spin * ORBIT), 'M_star': 2e30, 'M_sat': 7e22}
    for suffix in ('', '_sat'):
        row |= {f'orbital_period{suffix}': 2 * np.pi / ORBIT, f'eccentricity{suffix}': 0.2}
        row[f'semimajorax{suffix}'] = 1e10
    tides, config = Tides_t(), _make_config('aragog', perturber, 'sp1d')
    mean = obliqua.run_obliqua(row, {'output': ''}, interior, tides, config)
    stored = tides.get(primary='planet', perturber=perturber)
    # The mean over the modes is the Love number at the positive orbital frequency
    return np.append(stored.sigma, ORBIT), np.append(stored.LNk.imag, mean)


def lovepy_modes(spin, perturber, monkeypatch):
    """Modes of LovePy, which takes its forcing frequency from the orbit."""
    tides = Tides_t()
    config = types.SimpleNamespace(orbit=types.SimpleNamespace(perturber=perturber))
    store_lovepy_tides(np.sign(spin) * ORBIT, -0.02, config, tides)
    stored = tides.get(primary='planet', perturber=perturber)
    return stored.sigma, stored.LNk.imag


def satellite_modes(spin, perturber, monkeypatch):
    """Modes of a satellite, read from a table of positive frequencies."""
    sigma, tides = np.logspace(-9, -3, 40), Tides_t()
    _seed_planet_modes(tides, MODES)
    _seed_satellite_dict_cache(tides, [(2, 2, 1)] * len(sigma), sigma, maxwell(sigma))
    row = {'axial_period_sat': 2 * np.pi / (spin * ORBIT)}
    row['orbital_period_sat'] = 2 * np.pi / ORBIT
    obliqua.LN_from_lookup(row, {}, tides, _make_satellite_config('unused.nc'))
    stored = tides.get(primary='satellite', perturber='planet')
    return stored.sigma, stored.LNk.imag


def table_modes(spin, perturber, monkeypatch):
    """Modes of sp1d at the present rotation, from below to above the samples."""
    samples = ORBIT * np.logspace(-1, 0.5, 7)
    response = ResponseTable(samples, -maxwell(samples).imag)
    sigma = np.append((2 * spin - np.arange(-60, 60)) * ORBIT, [-1e-3 * ORBIT, 1e-3 * ORBIT])
    return sigma, -response(sigma)


def kept_modes(spin, perturber, monkeypatch):
    """Modes of sp1d with kept Love numbers, after every frequency has changed its sign."""
    k = np.arange(-7, 8)
    called = [(m * spin - k) * ORBIT for m in (0, 2)]
    present = [-sigma for sigma in called]
    loss = _kept_loss(*(maxwell(sigma) for sigma in called))(*present, ORBIT)
    return np.concatenate(present), -np.concatenate(loss)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('perturber', ['star', 'satellite'])
@pytest.mark.parametrize('spin', SPINS.values(), ids=SPINS)
@pytest.mark.parametrize(
    'modes', [obliqua_modes, lovepy_modes, satellite_modes, table_modes, kept_modes]
)
def test_no_mode_gives_energy_to_the_tide(modes, spin, perturber, monkeypatch):
    """sigma * Im(k) is negative for each moving mode and zero for a static one."""
    sigma, imaginary = modes(spin, perturber, monkeypatch)
    moving = sigma != 0
    assert np.all(sigma[moving] * imaginary[moving] < 0)
    assert np.all(imaginary[~moving] == 0)
    # Both signs of the frequency occur, so an imaginary part of one sign fails here
    assert sigma.min() < 0 < sigma.max()


@pytest.mark.physics_invariant
def test_dummy_accepts_no_love_number_that_gives_energy_to_the_tide():
    """The dummy module returns Im(k2) at the orbital frequency, which is positive."""
    interior = types.SimpleNamespace(phi=np.zeros(3))
    for value in (0.0, -1e-3, -1.5):
        config = types.SimpleNamespace(orbit=types.SimpleNamespace(dummy=Dummy(Imk2=value)))
        returned = run_dummy_tides(config, interior)
        assert returned == value
        assert ORBIT * returned <= 0
    with pytest.raises(ValueError, match='Imk2'):
        Dummy(Imk2=1e-3)
