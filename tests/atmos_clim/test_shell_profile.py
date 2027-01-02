"""Tests for ``proteus.atmos_clim.shell_profile``, the last column under another pressure.

Invariants: the factor of a stored column under its own pressure is that of the AGNI column; under
another pressure the ground keeps its temperature; a lighter gas holds more mass.

See also:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from netCDF4 import Dataset

from proteus.atmos_clim.gas_shell import agni_mass_factor, shell_mass_factor
from proteus.atmos_clim.shell_profile import (
    factor_at_pressure,
    restore_shell_profile,
    shell_profile,
    store_shell_profile,
)
from proteus.utils.helper import snapshot_path_for_time

from .test_gas_shell import G_EARTH, R_EARTH, R_HILL, agni_column, exact_factor

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _column(kappa=0.2, lam=20.0, p_ground=1e8, **changes):
    """AGNI stand-in on an adiabat of the exponent ``kappa`` and its helpfile row."""
    atmos, row = agni_column(p_ground=p_ground, lam=lam, n=200)
    for p, temp in ((atmos.p, atmos.tmp), (atmos.pl, atmos.tmpl)):
        temp *= (p / p_ground) ** kappa
    atmos.layer_ρ *= 1500.0 / atmos.tmp
    for key, value in changes.items():
        setattr(atmos, key, value)
    return atmos, row | {'atm_kg_per_mol': 0.004, 'Time': 100.0}


def _adiabat(p_ground, kappa=0.2, lam=20.0, p_ref=None, scale=1.0, stiff=0.0):
    """Factor of a gas on an adiabat with its ground at ``p_ground`` [Pa], on a fine grid. The
    temperature at the pressure ``p_ref`` is that of the ground of :func:`_column`."""
    p = np.geomspace(p_ground, 1.0, 3000)
    ratio = scale * G_EARTH * R_EARTH / lam * (p / (p_ref or p_ground)) ** kappa
    return shell_mass_factor(p, ratio * (1.0 + stiff * p), R_EARTH, G_EARTH, R_HILL)[0]


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('lam', [6.0, 12.0, 40.0])
def test_column_of_one_temperature_follows_the_exact_integral(lam):
    """The factor of a gas of one temperature depends on its scale heights per radius alone, by
    the exact hydrostatic integral. A stored column of 1 bar gives it at 0.01 to 30 bar, and for
    a gas of twice the molar mass, which has twice the scale heights per radius."""
    atmos, row = agni_column(p_ground=1e5, lam=lam, n=200)
    row |= {'atm_kg_per_mol': 0.002}
    profile = shell_profile(atmos, row)
    for p_surf in (0.01, 0.4, 1.0, 30.0):
        for mmw, heights in ((0.002, lam), (0.004, 2.0 * lam)):
            factor = factor_at_pressure(profile, row | {'atm_kg_per_mol': mmw}, p_surf)
            assert factor == pytest.approx(exact_factor(heights, p_top=1e-30), rel=1e-3)
    assert exact_factor(lam) / exact_factor(2.0 * lam) > 1.05  # the molar mass counts


@pytest.mark.physics_invariant
@pytest.mark.parametrize('stiff', [0.0, 2e-8], ids=['ideal-gas', 'dense-gas'])
@pytest.mark.parametrize('ratio', [1e-3, 0.21, 0.9, 1.0, 1.1, 1.3])
def test_column_under_another_pressure_keeps_the_ground_temperature(ratio, stiff):
    """A column of 1000 bar on an adiabat, from 1 bar to 1300 bar. The adiabat starts at the same
    temperature at each ground. The density belongs to the pressure: a dense gas, with p/rho
    3 times the ideal one at 1000 bar, gets stiffer below the old ground. A column that keeps its
    temperature at each pressure, or a gas that gets no stiffer, misses by more than the
    tolerance."""
    atmos, row = _column()
    atmos.layer_ρ /= 1.0 + stiff * atmos.p
    factor = factor_at_pressure(shell_profile(atmos, row), row, 1e3 * ratio)
    exact = _adiabat(1e8 * ratio, stiff=stiff)
    assert factor == pytest.approx(exact, rel=3e-3 if ratio > 1.0 else 2e-4)
    if ratio < 0.5:
        assert abs(factor / _adiabat(1e8 * ratio, p_ref=1e8, stiff=stiff) - 1.0) > 4e-3
    if ratio > 1.2 and stiff:
        flat = 1.0 + stiff * 1e8
        p = np.geomspace(1.3e8, 1.0, 3000)
        soft = G_EARTH * R_EARTH / 20.0 * (p / p[0]) ** 0.2 * np.minimum(1.0 + stiff * p, flat)
        assert abs(factor / shell_mass_factor(p, soft, R_EARTH, G_EARTH, R_HILL)[0] - 1) > 0.01


@pytest.mark.physics_invariant
def test_column_under_its_own_pressure_has_the_factor_of_agni():
    """The stored column gives back the factor that the AGNI solve wrote into the row, also with
    water on the ground: 1000 bar of gas under 4000 bar in all."""
    atmos, row = _column()
    for p_surf in (1e3, 4e3):
        row['P_surf'] = p_surf
        stored = factor_at_pressure(shell_profile(atmos, row), row, p_surf)
        assert stored == pytest.approx(agni_mass_factor(atmos, row)[0], rel=1e-12)
    dry = agni_mass_factor(atmos, row | {'P_surf': 1e3})[0]
    assert stored - 1.0 == pytest.approx((dry - 1.0) / 4.0, rel=1e-9)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mmw', [0.002, 0.008])
def test_new_molar_mass_of_the_gas_scales_the_height(mmw):
    """The outgassing changes the gas after the column was solved. p/rho goes with 1 over the
    molar mass: half of it doubles the scale height and raises the factor."""
    atmos, row = _column(lam=40.0)
    profile = shell_profile(atmos, row)
    factor = factor_at_pressure(profile, row | {'atm_kg_per_mol': mmw}, 1e3)
    assert factor == pytest.approx(_adiabat(1e8, lam=40.0, scale=0.004 / mmw), rel=2e-4)
    assert (factor > factor_at_pressure(profile, row, 1e3)) == (mmw < 0.004)


def test_only_a_usable_column_replaces_the_last_one():
    """The profile of a rejected solve, or one with a density of 0, is no state of the gas: the
    column before it stays. A transparent column is collapsed onto its top level, and a planet
    without gas has no column, so these clear it."""
    atmos, row = _column()
    atmos_o = SimpleNamespace(converged=True, _atm=atmos, shell_profile=None)
    store_shell_profile(atmos_o, row)
    kept = atmos_o.shell_profile
    assert kept.p[0] == pytest.approx(1e8)
    atmos_o.converged, atmos_o._atm = False, _column(lam=9.0)[0]
    store_shell_profile(atmos_o, row)
    assert atmos_o.shell_profile is kept
    atmos_o.converged = True
    atmos_o._atm.layer_ρ[3] = 0.0
    store_shell_profile(atmos_o, row)
    assert atmos_o.shell_profile is kept
    for changes, over in (({'transparent': True}, {}), ({}, {'P_surf': 0.0})):
        atmos_o._atm, atmos_o.shell_profile = _column(**changes)[0], kept
        store_shell_profile(atmos_o, row | over)
        assert atmos_o.shell_profile is None


def _write_snapshot(folder, atmos, time, transparent=b'n'):
    """Write the fields of ``atmos`` that a snapshot of AGNI holds."""
    (folder / 'data').mkdir(exist_ok=True)
    path = snapshot_path_for_time(str(folder / 'data'), time, '_atm.nc')
    with Dataset(path, 'w') as ds:
        ds.createDimension('nlev_c', atmos.p.size)
        ds.createDimension('nlev_l', atmos.pl.size)
        fields = {'p': 'nlev_c', 'tmp': 'nlev_c', 'density': 'nlev_c'}
        for name, dim in (fields | {'pl': 'nlev_l', 'tmpl': 'nlev_l'}).items():
            source = 'layer_ρ' if name == 'density' else name
            ds.createVariable(name, 'f8', (dim,))[:] = getattr(atmos, source)
        ds.createVariable('transparent', 'S1', ())[...] = transparent
    return path


@pytest.mark.parametrize('stale', [0, 1])
def test_resumed_run_holds_the_column_of_the_unbroken_run(tmp_path, stale):
    """A resume reads the column from the snapshot of the last converged row, bit for bit. The
    last row can be one whose solve was rejected; its own snapshot is not taken."""
    atmos, row = _column()
    _write_snapshot(tmp_path, atmos, 100.0)
    _write_snapshot(tmp_path, _column(lam=9.0)[0], 200.0)
    rows = [row | {'atm_levels_stale': 0.0}, row | {'Time': 200.0, 'atm_levels_stale': 1.0}]
    atmos_o = SimpleNamespace(shell_profile=None)
    restore_shell_profile(atmos_o, pd.DataFrame(rows[: 1 + stale]), str(tmp_path))
    unbroken = shell_profile(atmos, row)
    for name in ('p', 'temp', 'r_specific'):
        assert np.array_equal(getattr(atmos_o.shell_profile, name), getattr(unbroken, name))
    assert atmos_o.shell_profile[3:] == unbroken[3:]


def test_resume_takes_no_transparent_column(tmp_path):
    """The snapshot of a transparent column holds a collapsed profile. The same file without the
    mark gives a column."""
    atmos, row = _column()
    found = []
    for mark in (b'y', b'n'):
        _write_snapshot(tmp_path, atmos, 100.0, transparent=mark)
        atmos_o = SimpleNamespace(shell_profile=None)
        restore_shell_profile(atmos_o, pd.DataFrame([row]), str(tmp_path))
        found.append(atmos_o.shell_profile)
    assert found[0] is None
    assert found[1].p[0] == pytest.approx(1e8)


def test_resume_without_a_snapshot_starts_without_a_column(tmp_path, caplog):
    """With a snapshot at every few rows only, the last converged one can be missing. The run
    then goes on from the factor of its last row, and the log says so."""
    (tmp_path / 'data').mkdir()
    atmos_o = SimpleNamespace(shell_profile=None)
    table = pd.DataFrame([_column()[1]])
    with caplog.at_level('INFO', logger='fwl.proteus.atmos_clim.shell_profile'):
        restore_shell_profile(atmos_o, table, str(tmp_path))
        restore_shell_profile(atmos_o, table.assign(atm_levels_stale=1.0), str(tmp_path))
    assert atmos_o.shell_profile is None
    assert caplog.text.count('no snapshot of a converged AGNI column') == 2


@pytest.mark.parametrize('damage', ['cut', 'no-edges', 'density'])
def test_resume_goes_on_after_a_snapshot_that_cannot_be_read(tmp_path, damage, caplog):
    """A snapshot that is cut off, lacks a field or holds no gas state does not stop the run."""
    atmos, row = _column()
    if damage == 'density':
        atmos.layer_ρ[3] = -1.0
    path = _write_snapshot(tmp_path, atmos, 100.0)
    if damage == 'cut':
        content = open(path, 'rb').read()
        open(path, 'wb').write(content[: len(content) // 3])
    elif damage == 'no-edges':
        with Dataset(path, 'a') as ds:
            ds.renameVariable('pl', 'other')
    atmos_o = SimpleNamespace(shell_profile=None)
    with caplog.at_level('WARNING', logger='fwl.proteus.atmos_clim.shell_profile'):
        restore_shell_profile(atmos_o, pd.DataFrame([row]), str(tmp_path))
    assert atmos_o.shell_profile is None
    assert ('not restored' in caplog.text) == (damage != 'density')
