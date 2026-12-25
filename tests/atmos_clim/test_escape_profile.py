"""Unit tests for ``proteus.atmos_clim.escape_profile``, the column kept for escape.

Invariants checked: the stored column runs from the deepest level up, with
pressure strictly falling and radius strictly rising; a rejected climate solve
never replaces the column of an accepted one.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from proteus.atmos_clim.escape_profile import column_from_arrays, store_escape_profile

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _agni_atm(p_top_down, r_top_down, t_top_down, vmr_top_down, transparent=False):
    """Stand-in for an AGNI atmosphere: cell-centre arrays ordered top to bottom."""
    return SimpleNamespace(
        p=p_top_down,
        r=r_top_down,
        tmp=t_top_down,
        gas_names=list(vmr_top_down),
        gas_vmr=vmr_top_down,
        layer_cp=1000.0 + np.asarray(t_top_down),
        transparent=transparent,
    )


def _config(module, dispatcher=True):
    """Config stub selecting the climate backend and whether escape uses the dispatcher."""
    return SimpleNamespace(
        atmos_clim=SimpleNamespace(module=module),
        escape=SimpleNamespace(uses_dispatcher=dispatcher),
    )


@pytest.mark.physics_invariant
def test_a_top_down_column_is_stored_base_to_top():
    """AGNI orders its levels from the top; escape reads them from the base.

    Physical scenario: five levels from 1e-6 to 1e2 Pa, given top first, with
    a water mixing ratio that falls with height and a CO2 one that is zero
    everywhere. The stored column starts at the deepest level and drops the
    absent gas.
    """
    p = np.array([1e-6, 1e-4, 1e-2, 1e0, 1e2])
    r = np.array([7.0e6, 6.9e6, 6.8e6, 6.7e6, 6.6e6])
    T = np.array([300.0, 310.0, 320.0, 330.0, 340.0])
    vmr = {'H2O': np.array([0.1, 0.2, 0.3, 0.4, 0.5]), 'CO2': np.zeros(5)}
    col = column_from_arrays(p, r, T, vmr)
    np.testing.assert_allclose(col['p'], p[::-1], rtol=1e-15)
    np.testing.assert_allclose(col['r'], r[::-1], rtol=1e-15)
    np.testing.assert_allclose(col['T'], T[::-1], rtol=1e-15)
    np.testing.assert_allclose(col['vmr']['H2O'], vmr['H2O'][::-1], rtol=1e-15)
    assert 'CO2' not in col['vmr']
    assert np.all(np.diff(col['p']) < 0.0) and np.all(np.diff(col['r']) > 0.0)


@pytest.mark.physics_invariant
def test_levels_that_do_not_rise_are_dropped():
    """A level whose radius does not rise above the one below it is dropped.

    Physical scenario: the second level from the base repeats the radius of
    the base, as a degenerate cell would. Keeping it would hand the dispatcher
    a column that is not monotone in radius, which it refuses.
    """
    p = np.array([1e5, 1e4, 1e3, 1e2])
    r = np.array([6.4e6, 6.4e6, 6.5e6, 6.6e6])
    T = np.array([500.0, 400.0, 300.0, 250.0])
    col = column_from_arrays(p, r, T, {'N2': np.ones(4)})
    np.testing.assert_allclose(col['p'], [1e5, 1e3, 1e2], rtol=1e-15)
    np.testing.assert_allclose(col['T'], [500.0, 300.0, 250.0], rtol=1e-15)


@pytest.mark.physics_invariant
def test_the_heat_capacity_follows_its_levels_or_is_left_out():
    """cp keeps the order and the kept levels of the column, and an unusable cp is dropped.

    Physical scenario: five levels given top first whose second level from the
    base repeats the radius of the base. The stored cp belongs to the levels
    kept. A cp of 0, NaN or infinity at a kept level, or of another shape, leaves the
    column without cp, and the pressures, radii and temperatures as they are.
    """
    p = np.array([1e1, 1e2, 1e3, 1e4, 1e5])
    r = np.array([6.7e6, 6.6e6, 6.5e6, 6.4e6, 6.4e6])
    T = np.array([200.0, 250.0, 300.0, 400.0, 500.0])
    vmr = {'N2': np.ones(5)}
    for dropped in (1400.0, 0.0):
        cp = np.array([1100.0, 1200.0, 1300.0, dropped, 1500.0])
        col = column_from_arrays(p, r, T, vmr, cp=cp)
        assert 'cp' in col
        np.testing.assert_allclose(col['cp'], [1500.0, 1300.0, 1200.0, 1100.0], rtol=1e-15)
    for bad in (0.0, np.nan, np.inf):
        broken = np.array([1100.0, 1200.0, bad, 0.0, 1500.0])
        other = column_from_arrays(p, r, T, vmr, cp=broken)
        assert 'cp' not in other
        np.testing.assert_array_equal(other['T'], col['T'])
    for shape in (cp[1:], cp[:, None]):
        assert set(column_from_arrays(p, r, T, vmr, cp=shape)) == {'p', 'r', 'T', 'vmr'}


@pytest.mark.parametrize(
    'cp',
    [
        None,
        ['1'] * 3,
        [[1e3, 1e3], [1e3]],
        np.ones(3, dtype=[('value', float)]),
        np.full((3, 1), 1e3),
        np.full(2, 1e3),
        np.ma.masked_equal([1e3, 5e4, 1e3], 5e4),
    ],
    ids=['no field', 'text', 'ragged', 'compound', '2-D', 'short', 'masked'],
)
def test_a_live_agni_column_without_usable_heat_capacity_is_still_stored(caplog, cp):
    """The heat capacity only feeds a diagnostic, so its faults never cost escape the column."""
    p, r = np.array([1e-4, 1e0, 1e4]), np.array([6.6e6, 6.5e6, 6.4e6])
    T = np.array([200.0, 250.0, 300.0])
    atm = _agni_atm(p, r, T, {'N2': np.ones(3)})
    atm.layer_cp = cp
    if cp is None:
        del atm.layer_cp
    live = SimpleNamespace(_atm=atm, converged=True, escape_profile=None)
    store_escape_profile(live, _config('agni'), {})
    assert live.escape_profile_current is True
    assert set(live.escape_profile) == {'p', 'r', 'T', 'vmr'}
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    np.testing.assert_allclose(live.escape_profile['T'], T[::-1], rtol=1e-15)


def test_a_malformed_column_is_refused():
    """Arrays of different lengths, too few usable levels, or no gas are refused."""
    with pytest.raises(ValueError, match='differ in length'):
        column_from_arrays([1.0, 2.0], [1.0], [1.0, 1.0], {})
    with pytest.raises(ValueError, match='three usable levels'):
        column_from_arrays([1e3, 1e2], [1.0, 2.0], [300.0, 300.0], {'N2': [1.0, 1.0]})
    with pytest.raises(ValueError, match='no gas'):
        column_from_arrays([1e3, 1e2, 1e1], [1.0, 2.0, 3.0], [300.0] * 3, {'N2': [0.0] * 3})


def test_a_rejected_solve_keeps_the_last_accepted_column(caplog):
    """A solve the climate solver rejected leaves the stored column in place.

    The column is then marked as not current, so the escape step records that
    it read an older structure. A column that cannot be read keeps the old
    one in the same way and logs why.
    """
    p = np.array([1e-4, 1e0, 1e4])
    r = np.array([6.6e6, 6.5e6, 6.4e6])
    T = np.array([200.0, 250.0, 300.0])
    good = _agni_atm(p, r, T, {'N2': np.ones(3)})
    atmos_o = SimpleNamespace(
        _atm=good, converged=True, escape_profile=None, escape_profile_current=False
    )
    store_escape_profile(atmos_o, _config('agni'), {})
    assert atmos_o.escape_profile_current is True
    stored = atmos_o.escape_profile
    np.testing.assert_allclose(stored['p'], p[::-1], rtol=1e-15)

    atmos_o._atm = _agni_atm(p * 2.0, r, T, {'N2': np.ones(3)})
    atmos_o.converged = False
    store_escape_profile(atmos_o, _config('agni'), {})
    assert atmos_o.escape_profile is stored
    assert atmos_o.escape_profile_current is False

    atmos_o.converged = True
    atmos_o._atm = SimpleNamespace()
    with caplog.at_level(logging.WARNING):
        store_escape_profile(atmos_o, _config('agni'), {})
    assert atmos_o.escape_profile is stored
    assert atmos_o.escape_profile_current is False
    assert 'not stored for escape' in caplog.text


def test_janus_heights_are_measured_from_the_surface():
    """JANUS heights start at the surface, so the interior radius is added."""
    atm = SimpleNamespace(
        p=np.array([1e5, 1e3, 1e1]),
        z=np.array([0.0, 5.0e4, 1.0e5]),
        tmp=np.array([300.0, 250.0, 200.0]),
        x_gas={'H2O': np.array([0.5, 0.5, 0.5])},
    )
    atmos_o = SimpleNamespace(
        _atm_janus_last=atm,
        converged=True,
        escape_profile=None,
        escape_profile_current=False,
    )
    store_escape_profile(atmos_o, _config('janus'), {'R_int': 6.4e6})
    np.testing.assert_allclose(atmos_o.escape_profile['r'], [6.4e6, 6.45e6, 6.5e6], rtol=1e-15)
    np.testing.assert_allclose(atmos_o.escape_profile['p'], [1e5, 1e3, 1e1], rtol=1e-15)
    assert atmos_o.escape_profile_current is True


def test_the_dummy_atmosphere_stores_no_column():
    """The dummy atmosphere has no column; escape builds its own stand-in."""
    atmos_o = SimpleNamespace(
        converged=True, escape_profile={'p': 1}, escape_profile_current=True
    )
    store_escape_profile(atmos_o, _config('dummy'), {})
    assert atmos_o.escape_profile is None
    assert atmos_o.escape_profile_current is False


@pytest.mark.physics_invariant
def test_levels_with_no_pressure_or_temperature_are_dropped():
    """Levels at zero pressure or temperature, and NaN mixing ratios, never reach escape.

    Physical scenario: a five-level column whose second level from the top
    has T = 0 K and whose top level has p = 0 Pa, with a NaN water mixing
    ratio at the base. The two bad levels are dropped and the NaN reads as
    no water, so the stored column is three levels with positive p and T.
    """
    p = np.array([0.0, 1e-2, 1e0, 1e2, 1e4])
    r = np.array([7.0e6, 6.9e6, 6.8e6, 6.7e6, 6.6e6])
    T = np.array([300.0, 0.0, 320.0, 330.0, 340.0])
    vmr = {'H2O': np.array([0.1, 0.2, 0.3, 0.4, np.nan]), 'N2': np.full(5, 0.5)}
    col = column_from_arrays(p, r, T, vmr)
    np.testing.assert_allclose(col['p'], [1e4, 1e2, 1e0], rtol=1e-15)
    np.testing.assert_allclose(col['T'], [340.0, 330.0, 320.0], rtol=1e-15)
    np.testing.assert_allclose(col['vmr']['H2O'], [0.0, 0.4, 0.3], rtol=1e-15)
    assert np.all(col['p'] > 0.0) and np.all(col['T'] > 0.0)


def test_no_column_is_kept_without_the_dispatcher_or_for_a_transparent_agni():
    """Escape keeps no column when it does not use the dispatcher, or when AGNI is transparent.

    Below its surface-pressure threshold AGNI collapses the column onto the
    top level at its floor temperature, which escape must not read as an
    atmosphere: the stored column is cleared so escape builds its stand-in
    from the surface pressure. Without the dispatcher nothing is stored.
    """
    p = np.array([1e-4, 1e0, 1e4])
    r = np.array([6.6e6, 6.5e6, 6.4e6])
    T = np.array([200.0, 250.0, 300.0])
    stale = {'p': np.ones(3)}
    for atm, dispatcher in (
        (_agni_atm(p, r, T, {'N2': np.ones(3)}, transparent=True), True),
        (_agni_atm(p, r, T, {'N2': np.ones(3)}), False),
    ):
        atmos_o = SimpleNamespace(
            _atm=atm, converged=True, escape_profile=stale, escape_profile_current=True
        )
        store_escape_profile(atmos_o, _config('agni', dispatcher=dispatcher), {})
        assert atmos_o.escape_profile is None
        assert atmos_o.escape_profile_current is False
    # The same opaque column under the dispatcher is stored.
    atmos_o = SimpleNamespace(
        _atm=_agni_atm(p, r, T, {'N2': np.ones(3)}),
        converged=True,
        escape_profile=None,
        escape_profile_current=False,
    )
    store_escape_profile(atmos_o, _config('agni'), {})
    assert atmos_o.escape_profile_current is True
    np.testing.assert_allclose(atmos_o.escape_profile['p'], p[::-1], rtol=1e-15)


def _write_snapshot(data_dir, time, p, r_or_z, T, vmr, janus=False, transparent=False, cp=True):
    """Write an atmosphere snapshot with the variables PROTEUS reads, cell centres top first."""
    import netCDF4 as nc

    from proteus.utils.helper import snapshot_path_for_time

    path = snapshot_path_for_time(str(data_dir), time, '_atm.nc')
    n, gases = len(p), list(vmr)
    with nc.Dataset(path, 'w') as ds:
        ds.createDimension('nlev_c', n)
        ds.createDimension('nlev_l', n + 1)
        ds.createDimension('ngases', len(gases))
        ds.createDimension('nchars', 16)
        ds.createDimension('one', 1)
        edges = np.concatenate([[p[0] / 2.0], np.sqrt(p[:-1] * p[1:]), [p[-1] * 2.0]])
        for name, dim, val in (
            ('p', 'nlev_c', p),
            ('pl', 'nlev_l', edges),
            ('tmp', 'nlev_c', T),
            ('tmpl', 'nlev_l', np.interp(np.arange(n + 1) - 0.5, np.arange(n), T)),
        ):
            ds.createVariable(name, 'f8', (dim,))[:] = val
        if cp in (True, 'damaged'):
            checked = ds.createVariable('cp', 'f8', ('nlev_c',), fletcher32=cp == 'damaged')
            checked[:] = 1000.0 + np.asarray(T)
        elif cp == 'never written':
            ds.createVariable('cp', 'f8', ('nlev_c',))
        elif cp == 'text':
            ds.createVariable('cp', 'S1', ('nlev_c',))[:] = b'1'
        elif cp == 'compound':
            pair = np.dtype([('value', 'f8'), ('error', 'f8')])
            kind = ds.createCompoundType(pair, 'pair')
            ds.createVariable('cp', kind, ('nlev_c',))[:] = np.ones(n, dtype=pair)
        elif cp == 'string':
            ds.createVariable('cp', str, ())[...] = 'N/A'
        height = 'z' if janus else 'r'
        ds.createVariable(height, 'f8', ('nlev_c',))[:] = r_or_z
        ds.createVariable(height + 'l', 'f8', ('nlev_l',))[:] = np.interp(
            np.arange(n + 1) - 0.5, np.arange(n), r_or_z
        )
        ds.createVariable('planet_radius', 'f8', ('one',))[:] = 1.0
        ds.createVariable('gravity', 'f8', ('nlev_c',))[:] = np.full(n, 9.8)
        ds.createVariable('transparent', 'S1', ('one',))[:] = np.array(
            [b'y' if transparent else b'n']
        )
        names = ds.createVariable('gases', 'S1', ('ngases', 'nchars'))
        names[:] = np.array([list(g.ljust(16)) for g in gases], dtype='S1')
        # JANUS write_ncdf stores x_gas in reverse level order against p. AGNI does not.
        order = slice(None, None, -1) if janus else slice(None)
        ds.createVariable('x_gas', 'f8', ('nlev_c', 'ngases'))[:] = np.column_stack(
            [np.asarray(vmr[g])[order] for g in gases]
        )
    return path


def _resume_case(tmp_path, stale, times=(10.0, 20.0, 30.0)):
    """Helpfile of a resumed run whose last row carries ``atm_levels_stale = stale``."""
    import pandas as pd

    (tmp_path / 'data').mkdir(exist_ok=True)
    rows = [{'Time': t, 'R_int': 6.4e6, 'atm_levels_stale': 0.0} for t in times]
    rows[-1]['atm_levels_stale'] = float(stale)
    return pd.DataFrame(rows)


def _fresh_atmos():
    return SimpleNamespace(escape_profile=None, escape_profile_current=False)


@pytest.mark.physics_invariant
def test_a_resume_restores_the_column_the_continuous_run_holds(tmp_path):
    """A resumed AGNI run hands escape the column of its last converged solve.

    Physical scenario: an N2-H2O column of five levels from 1e-6 to 1e2 Pa
    written at the resumed row. Stored from the live struct and restored from
    the snapshot, the two columns agree level by level, and the restored one
    is current, as after an accepted solve. Without the restore the first
    escape step of a resumed run read the isothermal stand-in instead.
    """
    from proteus.atmos_clim.escape_profile import restore_escape_profile

    p = np.array([1e-6, 1e-4, 1e-2, 1e0, 1e2])
    r = np.array([7.0e6, 6.9e6, 6.8e6, 6.7e6, 6.6e6])
    T = np.array([900.0, 700.0, 500.0, 400.0, 350.0])
    vmr = {
        'H2O': np.array([0.1, 0.2, 0.3, 0.4, 0.5]),
        'N2': np.array([0.9, 0.8, 0.7, 0.6, 0.5]),
    }
    live = SimpleNamespace(
        _atm=_agni_atm(p, r, T, vmr),
        converged=True,
        escape_profile=None,
        escape_profile_current=False,
    )
    store_escape_profile(live, _config('agni'), {})

    hf_all = _resume_case(tmp_path, stale=0)
    _write_snapshot(tmp_path / 'data', 30.0, p, r, T, vmr)
    resumed = _fresh_atmos()
    restore_escape_profile(resumed, _config('agni'), hf_all, str(tmp_path))
    assert resumed.escape_profile_current is True
    for column in (live.escape_profile, resumed.escape_profile):
        assert 'cp' in column
        np.testing.assert_allclose(column['cp'], 1000.0 + T[::-1], rtol=1e-15)
    for key in ('p', 'r', 'T'):
        np.testing.assert_allclose(
            resumed.escape_profile[key], live.escape_profile[key], rtol=1e-15
        )
    assert set(resumed.escape_profile['vmr']) == set(live.escape_profile['vmr'])
    for gas, x in live.escape_profile['vmr'].items():
        np.testing.assert_allclose(resumed.escape_profile['vmr'][gas], x, rtol=1e-15)


@pytest.mark.parametrize(
    'cp', [False, 'never written', 'text', 'string', 'compound', 'damaged']
)
def test_a_snapshot_without_heat_capacity_still_restores_the_column(tmp_path, caplog, cp):
    """The heat capacity only feeds a diagnostic, so without it the column is complete."""
    from proteus.atmos_clim.escape_profile import restore_escape_profile

    p, r = np.array([1e-4, 1e0, 1e4]), np.array([6.6e6, 6.5e6, 6.4e6])
    T = np.array([200.0, 250.0, 300.0])
    hf_all = _resume_case(tmp_path, stale=0)
    path = Path(_write_snapshot(tmp_path / 'data', 30.0, p, r, T, {'N2': np.ones(3)}, cp=cp))
    if cp == 'damaged':
        # Change the values on disk but not their checksum, so that the read fails.
        raw, values = path.read_bytes(), (1000.0 + T).tobytes()
        assert raw.count(values) == 1
        path.write_bytes(raw.replace(values, values[::-1]))
    resumed = _fresh_atmos()
    restore_escape_profile(resumed, _config('agni'), hf_all, str(tmp_path))
    assert resumed.escape_profile_current is True
    assert 'cp' not in resumed.escape_profile
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    np.testing.assert_allclose(resumed.escape_profile['r'], r[::-1], rtol=1e-15)


def test_a_resume_after_rejected_solves_restores_the_last_accepted_column(tmp_path):
    """After a streak of rejected solves the restored column is the last accepted one.

    The resumed row carries ``atm_levels_stale = 1``, so the continuous run
    held the column of the row before it, marked as not current. The rejected
    snapshot of the resumed row is not read.
    """
    from proteus.atmos_clim.escape_profile import restore_escape_profile

    p = np.array([1e-4, 1e0, 1e4])
    r = np.array([6.6e6, 6.5e6, 6.4e6])
    T = np.array([200.0, 250.0, 300.0])
    hf_all = _resume_case(tmp_path, stale=1)
    _write_snapshot(tmp_path / 'data', 20.0, p, r, T, {'N2': np.ones(3)})
    _write_snapshot(tmp_path / 'data', 30.0, p * 3.0, r, T * 2.0, {'N2': np.ones(3)})
    resumed = _fresh_atmos()
    restore_escape_profile(resumed, _config('agni'), hf_all, str(tmp_path))
    assert resumed.escape_profile_current is False
    np.testing.assert_allclose(resumed.escape_profile['p'], p[::-1], rtol=1e-15)
    np.testing.assert_allclose(resumed.escape_profile['T'], T[::-1], rtol=1e-15)
    assert 'cp' in resumed.escape_profile
    np.testing.assert_allclose(resumed.escape_profile['cp'], 1000.0 + T[::-1], rtol=1e-15)


@pytest.mark.parametrize('stored', ['20p000_atm.nc', '20.000_atm.nc', '20_atm.nc'])
def test_a_resume_unpacks_the_last_accepted_column_from_the_archive(tmp_path, stored):
    """The snapshot of the last accepted solve is unpacked when the resume left it archived.

    A resume unpacks only the latest snapshot times, so after a long streak of rejected solves the snapshot of the last accepted one is still in data.tar. Here it is archived as the running model archives old snapshots, under each of the three names a snapshot can carry. The restored column is that snapshot's, marked as not current, and the tar file still holds it.
    """
    import os
    import tarfile

    from proteus.atmos_clim.escape_profile import restore_escape_profile
    from proteus.utils import archive

    p = np.array([1e-4, 1e0, 1e4])
    r = np.array([6.6e6, 6.5e6, 6.4e6])
    T = np.array([200.0, 250.0, 300.0])
    hf_all = _resume_case(tmp_path, stale=1)
    data = tmp_path / 'data'
    old = _write_snapshot(data, 20.0, p, r, T, {'N2': np.ones(3)})
    os.replace(old, data / stored)
    _write_snapshot(data, 30.0, p * 3.0, r, T * 2.0, {'N2': np.ones(3)})
    archive.archive_old(str(data), 25.0)
    name = stored
    assert not (data / name).exists()

    resumed = _fresh_atmos()
    restore_escape_profile(resumed, _config('agni'), hf_all, str(tmp_path))
    assert resumed.escape_profile_current is False
    np.testing.assert_allclose(resumed.escape_profile['p'], p[::-1], rtol=1e-15)
    np.testing.assert_allclose(resumed.escape_profile['T'], T[::-1], rtol=1e-15)
    with tarfile.open(data / 'data.tar') as tar_file:
        assert name in tar_file.getnames()


def test_a_resumed_janus_column_starts_at_the_interior_radius(tmp_path):
    """JANUS snapshots hold heights, so the restored radii add the row's interior radius."""
    from proteus.atmos_clim.escape_profile import restore_escape_profile

    hf_all = _resume_case(tmp_path, stale=0)
    _write_snapshot(
        tmp_path / 'data',
        30.0,
        np.array([1e1, 1e3, 1e5]),
        np.array([1.0e5, 5.0e4, 0.0]),
        np.array([200.0, 250.0, 300.0]),
        {'H2O': np.full(3, 0.5)},
        janus=True,
    )
    resumed = _fresh_atmos()
    restore_escape_profile(resumed, _config('janus'), hf_all, str(tmp_path))
    np.testing.assert_allclose(resumed.escape_profile['r'], [6.4e6, 6.45e6, 6.5e6], rtol=1e-15)
    # The snapshot holds a positive cp, which JANUS gives per mole.
    assert set(resumed.escape_profile) == {'p', 'r', 'T', 'vmr'}
    assert resumed.escape_profile_current is True


def _janus_snapshot(tmp_path, monkeypatch, time):
    """Write a JANUS snapshot with JANUS's own writer and return the atmosphere written.

    A cold-trapped H2O-N2-CO2 column of five levels from 10 Pa to 1 bar: water falls from 0.9 at the base to 1e-4 at the top.
    """
    column = pytest.importorskip('janus.utils.atmosphere_column')
    from proteus.utils.helper import snapshot_path_for_time

    rad = tmp_path / 'rad'
    rad.mkdir()
    (rad / 'version').write_text('test\n')
    monkeypatch.setenv('RAD_DIR', str(rad))

    atm = column.atmos(
        300.0,
        1e5,
        1e1,
        6.4e6,
        6.0e24,
        band_edges=[1e-7, 1e-6, 1e-5],
        vol_mixing={'H2O': 0.5, 'N2': 0.3, 'CO2': 0.2},
    )
    n = 5
    # JANUS arrays run from the top down.
    atm.p = np.logspace(1.0, 5.0, n)
    atm.pl = np.logspace(0.5, 5.5, n + 1)
    atm.tmp = np.linspace(200.0, 300.0, n)
    atm.tmpl = np.linspace(195.0, 305.0, n + 1)
    h2o = np.array([1e-4, 1e-3, 1e-2, 0.5, 0.9])
    atm.x_gas = {'H2O': h2o, 'N2': 0.8 * (1.0 - h2o), 'CO2': 0.2 * (1.0 - h2o)}
    atm.x_cond = {g: np.zeros(n) for g in atm.vol_list}
    atm.p_vol = {g: np.zeros(n) for g in atm.vol_list}
    atm.pl_vol = {g: np.zeros(n + 1) for g in atm.vol_list}
    for key in ('mu', 're', 'lwm', 'clfr'):
        setattr(atm, key, np.zeros(n))
    atm.cp = np.linspace(30.0, 40.0, n)  # [J mol-1 K-1]
    atm.bands_set = False
    atm.has_contfunc = False
    (tmp_path / 'data').mkdir(exist_ok=True)
    atm.write_ncdf(snapshot_path_for_time(str(tmp_path / 'data'), time, '_atm.nc'))
    return atm


@pytest.mark.physics_invariant
def test_a_resumed_janus_column_pairs_each_composition_with_its_level(tmp_path, monkeypatch):
    """A JANUS snapshot written by JANUS restores the column the live solve held.

    Physical scenario: a cold-trapped column, water-rich at the base and dry at the top. JANUS writes x_gas in reverse level order against p, tmp, and z, so read as written the restored column would carry 0.9 water at the 10 Pa top. Restored, every level keeps its own composition, as in the column stored from the live solve, and the shared reader returns the composition in the level order of p.
    """
    from proteus.atmos_clim.escape_profile import restore_escape_profile

    atm = _janus_snapshot(tmp_path, monkeypatch, 30.0)
    live = SimpleNamespace(
        _atm_janus_last=atm,
        converged=True,
        escape_profile=None,
        escape_profile_current=False,
    )
    store_escape_profile(live, _config('janus'), {'R_int': 6.4e6})

    resumed = _fresh_atmos()
    restore_escape_profile(
        resumed, _config('janus'), _resume_case(tmp_path, stale=0), str(tmp_path)
    )
    col = resumed.escape_profile
    assert set(col) == set(live.escape_profile) == {'p', 'r', 'T', 'vmr'}
    # Base first: the deepest level holds the most water.
    np.testing.assert_allclose(col['p'], [1e5, 1e4, 1e3, 1e2, 1e1], rtol=1e-6)
    np.testing.assert_allclose(col['vmr']['H2O'], [0.9, 0.5, 1e-2, 1e-3, 1e-4], rtol=1e-6)
    for key in ('p', 'r', 'T'):
        np.testing.assert_allclose(col[key], live.escape_profile[key], rtol=1e-6)
    for gas, x in live.escape_profile['vmr'].items():
        np.testing.assert_allclose(col['vmr'][gas], x, rtol=1e-6)

    # Every reader of the snapshot gets the composition in the level order of p.
    from proteus.atmos_clim.common import read_ncdf_profile
    from proteus.utils.helper import snapshot_path_for_time

    path = snapshot_path_for_time(str(tmp_path / 'data'), 30.0, '_atm.nc')
    prof = read_ncdf_profile(path, extra_keys=['x_gas'], combine_edges=False)
    np.testing.assert_allclose(prof['p'], atm.p, rtol=1e-6)
    np.testing.assert_allclose(prof['H2O_vmr'], atm.x_gas['H2O'], rtol=1e-6)


def test_a_resume_without_a_usable_snapshot_leaves_the_stand_in(tmp_path, caplog):
    """No column is restored from a missing, corrupt, or transparent snapshot, or past the record.

    Escape then builds its isothermal stand-in, as it did before, and the resume
    goes on. Without the dispatcher, or with the dummy atmosphere, nothing is
    read at all.
    """
    from proteus.atmos_clim.escape_profile import restore_escape_profile

    p = np.array([1e-4, 1e0, 1e4])
    r = np.array([6.6e6, 6.5e6, 6.4e6])
    T = np.array([200.0, 250.0, 300.0])

    hf_all = _resume_case(tmp_path, stale=0)
    resumed = _fresh_atmos()
    with caplog.at_level(logging.WARNING):
        restore_escape_profile(resumed, _config('agni'), hf_all, str(tmp_path))
    assert resumed.escape_profile is None and resumed.escape_profile_current is False
    assert 'no atmosphere snapshot of the last converged solve' in caplog.text

    # A snapshot cut short by a crash is passed over, not raised.
    from proteus.utils.helper import snapshot_path_for_time

    cut = snapshot_path_for_time(str(tmp_path / 'data'), 30.0, '_atm.nc')
    _write_snapshot(tmp_path / 'data', 30.0, p, r, T, {'N2': np.ones(3)})
    whole = open(cut, 'rb').read()
    with open(cut, 'wb') as hdl:
        hdl.write(whole[: len(whole) // 3])
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        restore_escape_profile(resumed, _config('agni'), hf_all, str(tmp_path))
    assert resumed.escape_profile is None
    assert 'escape column not restored' in caplog.text

    _write_snapshot(tmp_path / 'data', 30.0, p, r, T, {'N2': np.ones(3)}, transparent=True)
    restore_escape_profile(resumed, _config('agni'), hf_all, str(tmp_path))
    assert resumed.escape_profile is None and resumed.escape_profile_current is False

    restore_escape_profile(
        resumed, _config('agni'), _resume_case(tmp_path, stale=3), str(tmp_path)
    )
    assert resumed.escape_profile is None

    _write_snapshot(tmp_path / 'data', 30.0, p, r, T, {'N2': np.ones(3)})
    for config in (_config('agni', dispatcher=False), _config('dummy')):
        restore_escape_profile(resumed, config, hf_all, str(tmp_path))
        assert resumed.escape_profile is None
