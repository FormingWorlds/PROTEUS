"""Unit tests for the resume path of ``proteus.outgas.layer_trapping``.

The per-node record of the layer scheme lives on the interior object and in
the interior snapshots. These tests exercise:

* the record written into the interior snapshot and read back on a resume,
* trapped mass from before a record assigned to the nodes that are not liquid,
* a record restarted on the melt fraction of the snapshot a run resumes from,
  also on a mesh that changed size, so nodes leaving the ocean still bury,
* the same trapped mass whether a run continues, resumes or changes its mesh,
* the end-of-run write and an unreadable snapshot.

The helpers come from ``test_layer_trapping.py``. See ``docs/How-to/testing.md``
and ``docs/Explanations/test_framework.md`` for the test framework.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import netCDF4 as nc
import numpy as np
import pandas as pd
import pytest

from proteus.outgas.layer_drainage import PHASE_MUSH
from proteus.outgas.layer_trapping import (
    _snapshot_for,
    persist_node_record,
    restore_node_record,
)
from proteus.outgas.node_record_io import write_record
from proteus.outgas.trapping import run_trapping
from proteus.utils.helper import snapshot_path_for_time

from .test_layer_trapping import (
    _C_H2O,
    _D_H2O,
    _H2O_LIQUID,
    _M_MANTLE,
    _M_NODE,
    _N,
    _X_FREEZE,
    _config,
    _hf_all,
    _hf_row,
    _interior,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _snapshot(output: str, time: float) -> str:
    """Bare interior snapshot with the staggered dimension the solver writes."""
    data = os.path.join(output, 'data')
    os.makedirs(data, exist_ok=True)
    path = snapshot_path_for_time(data, time, '_int.nc')
    with nc.Dataset(path, mode='w') as ds:
        ds.createDimension('staggered', _N)
        ds.createVariable('phi', 'f8', ('staggered',))[:] = np.ones(_N)
    return path


@pytest.mark.physics_invariant
def test_the_record_survives_a_resume_through_the_interior_snapshot(tmp_path):
    """The step writes the per-node record into its interior snapshot. A
    resumed run reads it back and continues exactly as the run that kept it in
    memory, so a node that remelts after the resume returns what it held."""
    output = str(tmp_path)
    dirs = {'output': output}
    hf_row = _hf_row(_X_FREEZE)
    path = _snapshot(output, hf_row['Time'])
    stiff = _config(melt_log10visc=30.0)
    interior = _interior(_X_FREEZE)
    _written(interior, path, hf_row['Time'])
    with patch('subprocess.run', side_effect=subprocess.TimeoutExpired('python', 120)) as child:
        run_trapping(stiff, hf_row, _hf_all(), interior, dirs=dirs)
    child.assert_not_called()
    assert interior.trap_snapshot is None
    with nc.Dataset(path) as ds:
        stored = np.array(ds.variables['trap_pore_H2O_s'][:])
        stored += np.array(ds.variables['trap_crystal_H2O_s'][:])
    assert stored[6] > 0.0

    x = _X_FREEZE.copy()
    x[6] = 1.0
    hf_all = pd.DataFrame([hf_row])
    row = dict(hf_row, Time=3.0e4, Phi_global=float(np.mean(x)))
    kept = _interior(_X_FREEZE)
    run_trapping(stiff, _hf_row(_X_FREEZE), _hf_all(), kept)
    kept.phi = x
    in_memory = run_trapping(stiff, dict(row), hf_all, kept)

    resume = _config(resume=True, melt_log10visc=30.0)
    restarted = _interior(x)
    restore_node_record(resume, dirs, hf_row, restarted)
    assert restarted.trap_record.trapped('H2O') == pytest.approx(stored.sum(), rel=1e-12)
    resumed = run_trapping(resume, row, hf_all, restarted, dirs=dirs)
    assert resumed.trapped_kg['H2O'] == pytest.approx(in_memory.trapped_kg['H2O'], rel=1e-12)
    assert resumed.trapped_kg['H2O'] == pytest.approx(-stored[6], rel=1e-12)
    assert resumed.remelted


@pytest.mark.physics_invariant
def test_a_resume_without_a_record_assigns_the_trapped_mass_to_the_nodes(tmp_path, caplog):
    """A run resumed without a stored record holds trapped mass on the helpfile
    that no node holds. It is assigned to the nodes that are not liquid, so the
    record matches the helpfile and that mass remelts with its nodes; the mush
    the new record finds holds that mass and buries nothing new."""
    caplog.set_level(logging.WARNING, logger='fwl.proteus.outgas.layer_trapping')
    trapped = 4.0e19
    hf_row = _hf_row(
        _X_FREEZE,
        H2O_kg_liquid=_H2O_LIQUID - trapped,
        H2O_kg_solid=trapped,
        H2O_kg_trapped=trapped,
    )
    interior = _interior(_X_FREEZE)
    dirs = {'output': str(tmp_path)}
    restore_node_record(_config(resume=True), dirs, {'Time': 1.0e4}, interior)
    assert any('no per-node record' in r.getMessage() for r in caplog.records)
    assert interior.trap_record is None
    run_trapping(_config(resume=True), hf_row, _hf_all(), interior, dirs=dirs)
    assert interior.trap_record.trapped('H2O') == pytest.approx(trapped, rel=1e-9)
    # Discrimination: burying the mush it finds again would add C (0.2 + 0.4) m.
    assert hf_row['H2O_kg_trapped'] == pytest.approx(trapped, rel=1e-12)

    # Every node liquid again: everything trapped returns, the adopted mass included.
    hf_all = pd.DataFrame([hf_row])
    interior.phi = np.ones(_N)
    row = dict(hf_row, Time=3.0e4, Phi_global=1.0)
    run_trapping(_config(), row, hf_all, interior)
    assert row['H2O_kg_trapped'] == pytest.approx(0.0, abs=1e-6 * trapped)
    assert row['H2O_kg_liquid'] == pytest.approx(_H2O_LIQUID, rel=1e-12)


@pytest.mark.physics_invariant
def test_continuous_resumed_and_resized_runs_trap_the_same_mass():
    """After a first step that buries the mush, an unchanged step with a melt
    that cannot drain keeps the trapped mass, whether the run continues with
    its record, resumes without one, or finds one sized for another mesh."""
    config = _config(melt_log10visc=30.0)
    interior = _interior(_X_FREEZE)
    first = _hf_row(_X_FREEZE)
    run_trapping(config, first, _hf_all(), interior)
    held = first['H2O_kg_trapped']
    assert held == pytest.approx(_C_H2O * 0.6 * _M_NODE, rel=1e-10)
    hf_all = pd.DataFrame([first])
    from proteus.outgas.node_record import NodeRecord

    records = {
        'continuous': interior.trap_record,
        'resumed': None,
        'resized': NodeRecord.initial(np.zeros(5, dtype=int), np.ones(5), np.ones(5), 0.0),
    }
    for name, record in records.items():
        row = dict(first, Time=3.0e4)
        again = _interior(_X_FREEZE, trap_record=record)
        run_trapping(config, row, hf_all, again)
        assert row['H2O_kg_trapped'] == pytest.approx(held, rel=1e-12), name
        assert again.trap_record.size == _N, name
        assert again.trap_record.trapped('H2O') == pytest.approx(held, rel=1e-9), name


def test_persisting_without_a_record_or_a_snapshot_writes_nothing(tmp_path):
    """The end-of-run write skips a run that kept no record and a time that
    has no snapshot, and creates no file."""
    output = str(tmp_path)
    persist_node_record({'output': output}, {'Time': 2.0e4}, SimpleNamespace(trap_record=None))
    assert not os.path.exists(os.path.join(output, 'data'))

    interior = _interior(_X_FREEZE)
    run_trapping(_config(), _hf_row(_X_FREEZE), _hf_all(), interior)
    persist_node_record({'output': output}, {'Time': 2.0e4}, interior)
    assert not os.path.exists(os.path.join(output, 'data'))
    path = _snapshot(output, 2.0e4)
    empty = SimpleNamespace(trap_record=None)
    _written(empty, path, 2.0e4)
    persist_node_record({'output': output}, {'Time': 2.0e4}, empty)
    assert empty.trap_snapshot is None
    with nc.Dataset(path) as ds:
        assert 'trap_phase_s' not in ds.variables
    _written(interior, path, 2.0e4)
    persist_node_record({'output': output}, {'Time': 2.0e4}, interior)
    with nc.Dataset(path) as ds:
        assert 'trap_phase_s' in ds.variables
        assert int(ds.variables['trap_phase_s'][7]) == PHASE_MUSH


def test_an_unreadable_snapshot_restarts_the_record_with_a_warning(tmp_path, caplog):
    """A snapshot the record cannot be read from, or written into, is reported
    and the step goes on: on a resume the record restarts and adopts the
    trapped mass, and a failed write leaves the step's moves in place."""
    caplog.set_level(logging.WARNING, logger='fwl.proteus.outgas.layer_trapping')
    output = str(tmp_path)
    hf_row = _hf_row(_X_FREEZE)
    path = _snapshot(output, hf_row['Time'])
    interior = _interior(_X_FREEZE)
    with open(path, 'wb') as handle:
        handle.write(b'not a netCDF file')
    _written(interior, path, hf_row['Time'])
    interior.trap_seed_snapshot = interior.trap_snapshot
    run_trapping(_config(), hf_row, _hf_all(), interior, dirs={'output': output})
    assert interior.trap_seed_snapshot is None
    assert any('could not write' in r.getMessage() for r in caplog.records)
    assert hf_row['H2O_kg_trapped'] == pytest.approx(_C_H2O * 0.6 * _M_NODE, rel=1e-10)

    prev = pd.DataFrame([dict(hf_row)])
    row = dict(hf_row, Time=3.0e4)
    restarted = _interior(_X_FREEZE)
    restore_node_record(_config(resume=True), {'output': output}, dict(hf_row), restarted)
    assert any('could not read' in r.getMessage() for r in caplog.records)
    assert restarted.trap_record is None
    run_trapping(_config(resume=True), row, prev, restarted, dirs={'output': output})
    assert row['H2O_kg_trapped'] == pytest.approx(hf_row['H2O_kg_trapped'], rel=1e-6)


def _resume_snapshot(output: str, time: float, x: np.ndarray, n: int = _N) -> None:
    """Snapshot of an Aragog run with its melt fraction and radius but no record."""
    data = os.path.join(output, 'data')
    os.makedirs(data, exist_ok=True)
    r = np.linspace(3.5e6, 6.3e6, n + 1)
    centre = 0.5 * (r[:-1] + r[1:])
    with nc.Dataset(snapshot_path_for_time(data, time, '_int.nc'), mode='w') as ds:
        ds.createDimension('staggered', n)
        ds.createVariable('phi_s', 'f8', ('staggered',))[:] = x
        ds.createVariable('radius_s', 'f8', ('staggered',))[:] = centre / 1.0e3


@pytest.mark.physics_invariant
def test_a_resume_without_a_record_buries_the_nodes_that_leave_the_ocean(tmp_path, caplog):
    """Resumed from a snapshot without a record, the first step restarts the
    record on that snapshot's melt fraction: node 5, which leaves the ocean in
    that step, buries C F m as in the run that kept its record, while the mush
    found there holds the trapped mass and dates from the snapshot's time, as
    in that run, so its residence counts from there. A snapshot on a finer mesh
    gives the same. Restarting on the current mesh instead buries nothing for
    node 5."""
    config = _config(melt_log10visc=30.0)
    first = _hf_row(_X_FREEZE)
    kept = _interior(_X_FREEZE)
    run_trapping(config, first, _hf_all(), kept)
    x = _X_FREEZE.copy()
    x[5] = 0.3
    hf_all = pd.DataFrame([first])
    row = dict(first, Time=3.0e4, Phi_global=float(np.mean(x)))
    kept.phi = x
    run_trapping(config, row, hf_all, kept)
    continuous = row['H2O_kg_trapped']
    # Node 5 buries C F m and its crystals D C m (1 - F), on the first step's ocean melt.
    c = first['H2O_kg_liquid'] / (first['trap_Phi_ocean'] * _M_MANTLE)
    entered = c * (0.5 + _D_H2O * 0.5) * _M_NODE
    assert continuous - first['H2O_kg_trapped'] == pytest.approx(entered, rel=1e-6)

    found = _X_FREEZE < 0.5  # the mush of the first step, nodes 6 and 7
    assert np.all(kept.trap_record.t_entry[found] == first['Time'])
    for n in (_N, 2 * _N):
        output = str(tmp_path / f'run{n}')
        fine = np.repeat(_X_FREEZE, n // _N)
        _resume_snapshot(output, first['Time'], fine, n)
        resumed = dict(first, Time=3.0e4, Phi_global=float(np.mean(x)))
        interior = _interior(x)
        if n == _N:
            path = snapshot_path_for_time(
                os.path.join(output, 'data'), first['Time'], '_int.nc'
            )
            _written(kept, path, first['Time'])
            os.utime(path, ns=(0, 0))
            persist_node_record({'output': output}, first, kept)
            assert 'melt fraction' in caplog.text and 'new record' in caplog.text
        restore_node_record(_config(resume=True), {'output': output}, first, interior)
        assert interior.trap_record is None
        run_trapping(config, resumed, hf_all, interior, dirs={'output': output})
        assert resumed['H2O_kg_trapped'] == pytest.approx(continuous, rel=1e-9), n
        np.testing.assert_array_equal(interior.trap_record.t_entry, kept.trap_record.t_entry)
    blind = dict(first, Time=3.0e4, Phi_global=float(np.mean(x)))
    run_trapping(config, blind, hf_all, _interior(x))
    # Discrimination: without the earlier profile node 5 is found in the mush.
    assert continuous - blind['H2O_kg_trapped'] == pytest.approx(entered, rel=1e-6)


def _written(interior, path, time):
    """Record the file version immediately after the writer closes it."""
    from proteus.interior_energetics.common import finish_snapshot

    config = _config()
    config.planet = SimpleNamespace(fO2_source='user_constant')
    config.interior_energetics.module = 'aragog'
    dirs = {'output': os.path.dirname(os.path.dirname(path))}
    finish_snapshot(config, dirs, time, interior, {'Time': time})
    assert interior.trap_snapshot.path == os.path.realpath(path)


def _backdate_recorded_change(interior):
    """Give the recorded version an earlier status change time than the file has: 2 changes
    inside 1 step of the file clock have the same time."""
    own = interior.trap_snapshot
    interior.trap_snapshot = own._replace(ctime=own.ctime - 1)


@pytest.mark.parametrize(
    'case', ['missing', 'changed', 'size', 'replaced', 'other row', 'skipped', 'no output']
)
@pytest.mark.physics_invariant
def test_only_the_fresh_snapshot_gets_the_record(tmp_path, caplog, case):
    """A stale file cannot acquire the current row's trapped mass."""
    dirs = {'output': str(tmp_path)}
    row = _hf_row(_X_FREEZE)
    interior = _interior(_X_FREEZE, trap_snapshot=None)
    path = _snapshot(dirs['output'], row['Time'])
    if case != 'skipped':
        _written(interior, path, row['Time'] + (0.0001 if case == 'other row' else 0))
    if case == 'missing':
        os.remove(path)
    if case == 'changed':
        os.utime(path, ns=(0, 0))
    if case in ('size', 'replaced'):
        mtime = os.stat(path).st_mtime_ns
        if case == 'size':
            with open(path, 'ab') as stream:
                stream.write(b' ')
        else:
            os.rename(path, path + '.old')
            assert _snapshot(dirs['output'], row['Time']) == path
        os.utime(path, ns=(mtime, mtime))
    if case == 'no output':
        dirs = None

    with patch('subprocess.run', side_effect=AssertionError('unexpected probe')):
        run_trapping(_config(), row, _hf_all(), interior, dirs=dirs)
    assert interior.trap_snapshot is None
    assert row['H2O_kg_trapped'] == pytest.approx(_C_H2O * 0.6 * _M_NODE, rel=1e-10)
    if case not in ('skipped', 'no output'):
        assert path in caplog.text and 'new record' in caplog.text
    if case == 'missing':
        assert not os.path.exists(path)
    else:
        with nc.Dataset(path) as ds:
            assert 'trap_phase_s' not in ds.variables


@pytest.mark.parametrize('case', ['fallback', 'resized', 'symlink'])
@pytest.mark.physics_invariant
def test_seed_from_own_snapshot_needs_no_child(tmp_path, case):
    """Reuse the seed after fallback or a mesh change, also through a symlink."""
    config = _config(melt_log10visc=30.0)
    fallback = case == 'fallback'
    output = tmp_path
    if case == 'symlink':
        target = tmp_path / 'run'
        target.mkdir()
        output = tmp_path / 'link'
        output.symlink_to(target, target_is_directory=True)
    dirs = {'output': str(output)}
    first = _hf_row(_X_FREEZE)
    if fallback:
        interior = _interior(_X_FREEZE, rho_solid_b=None)
    else:
        n = 2 * _N
        interior = _interior(
            np.repeat(_X_FREEZE, 2),
            radius=np.linspace(3.5e6, 6.3e6, n + 1),
            mass=np.full(n, _M_NODE / 2),
            density=np.full(n, 4000.0),
            rho_solid_b=np.linspace(4200.0, 3800.0, n + 1),
            rho_melt_b=np.linspace(3800.0, 3400.0, n + 1),
            g_b=np.linspace(10.5, 9.8, n + 1),
        )
    _resume_snapshot(str(output), first['Time'], interior.phi, interior.phi.size)
    path = snapshot_path_for_time(str(output / 'data'), first['Time'], '_int.nc')
    _written(interior, path, first['Time'])
    run_trapping(config, first, _hf_all(), interior, dirs=dirs)
    assert first['H2O_kg_trapped'] > 0
    assert (interior.trap_record is None) == fallback
    if not fallback:
        with nc.Dataset(path) as ds:
            assert 'trap_phase_s' in ds.variables
            np.testing.assert_array_equal(ds['trap_phase_s'][:], interior.trap_record.phase)

    x = _X_FREEZE.copy()
    x[5] = 0.3
    row = dict(first, Time=3.0e4, Phi_global=float(np.mean(x)))
    expected = row.copy()
    vars(interior).update(vars(_interior(x, trap_record=interior.trap_record)))
    _resume_snapshot(str(output), row['Time'], x)
    current = snapshot_path_for_time(str(output / 'data'), row['Time'], '_int.nc')
    _written(interior, current, row['Time'])
    with patch('subprocess.run', wraps=subprocess.run) as probe:
        run_trapping(config, row, pd.DataFrame([first]), interior, dirs=dirs)
    checked = _interior(x)
    with patch('subprocess.run', wraps=subprocess.run) as control:
        run_trapping(config, expected, pd.DataFrame([first]), checked, dirs=dirs)
    assert row['H2O_kg_trapped'] > first['H2O_kg_trapped']
    assert row == expected
    np.testing.assert_array_equal(interior.trap_record.t_entry, checked.trap_record.t_entry)
    assert probe.call_count == 0, [call.args[0][-1] for call in probe.call_args_list]
    assert control.call_count == 1
    assert control.call_args.args[0][-1] == path


@pytest.mark.parametrize(
    'change', ['pid', 'time', 'path', 'size', 'mtime', 'inode', 'device', 'ctime']
)
def test_a_different_snapshot_or_process_needs_the_child(tmp_path, change):
    """Change one part of the identity at a time, even within a filename time bucket."""
    dirs = {'output': str(tmp_path)}
    time = 2.0e4
    path = _snapshot(dirs['output'], time)
    interior = _interior(_X_FREEZE)
    _written(interior, path, time)
    own = interior.trap_snapshot
    delta = '.old' if change == 'path' else 0.0001 if change == 'time' else 1
    changed = own._replace(**{change: getattr(own, change) + delta})
    with patch('subprocess.run', wraps=subprocess.run) as probe:
        assert _snapshot_for(dirs, time, changed) == path
    assert probe.call_count == 1
    assert probe.call_args.args[0][-1] == path


def test_only_the_writer_can_skip_the_snapshot_check(tmp_path):
    """A different process must check the file even if it inherits the writer's identity."""
    dirs = {'output': str(tmp_path)}
    time = 2.0e4
    path = _snapshot(dirs['output'], time)
    interior = _interior(_X_FREEZE)
    _written(interior, path, time)
    with (
        patch('os.getpid', return_value=os.getpid() + 1),
        patch('subprocess.run', wraps=subprocess.run) as probe,
    ):
        assert _snapshot_for(dirs, time, interior.trap_snapshot) == path
    assert probe.call_count == 1
    assert probe.call_args.args[0][-1] == path


def test_resume_checks_the_snapshot_and_discards_both_identities(tmp_path):
    """Even a resume in the writer process must check the file."""
    dirs = {'output': str(tmp_path)}
    row = _hf_row(_X_FREEZE)
    path = _snapshot(dirs['output'], row['Time'])
    interior = _interior(_X_FREEZE)
    _written(interior, path, row['Time'])
    interior.trap_seed_snapshot = interior.trap_snapshot
    with patch('subprocess.run', wraps=subprocess.run) as probe:
        restore_node_record(_config(resume=True), dirs, row, interior)
    assert probe.call_count == 1
    assert probe.call_args.args[0][-1] == path
    assert interior.trap_snapshot is None
    assert interior.trap_seed_snapshot is None


@pytest.mark.parametrize('fallback', [False, True])
def test_a_new_run_directory_cannot_keep_the_old_identity(tmp_path, fallback):
    """A directory change invalidates both the seed and the append for this row."""
    row = _hf_row(_X_FREEZE)
    path = _snapshot(str(tmp_path), row['Time'])
    interior = _interior(_X_FREEZE)
    _written(interior, path, row['Time'])
    interior.trap_seed_snapshot = interior.trap_snapshot
    if fallback:
        interior.rho_solid_b = None
    run_trapping(_config(), row, _hf_all(), interior, dirs={'output': str(tmp_path / 'other')})
    assert interior.trap_seed_snapshot is None
    assert interior.trap_snapshot is None
    with nc.Dataset(path) as ds:
        assert 'trap_phase_s' not in ds.variables


@pytest.mark.parametrize('change', ['inode', 'size', 'mtime'])
def test_the_seed_requires_the_file_that_replaced_the_snapshot(tmp_path, change):
    """A change during publication must not give a different file the writer's identity."""
    row = _hf_row(_X_FREEZE)
    dirs = {'output': str(tmp_path)}
    path = _snapshot(dirs['output'], row['Time'])
    interior = _interior(_X_FREEZE)
    _written(interior, path, row['Time'])

    def changed(path, record, *args, **kwargs):
        """Change the target after the writer closes its copy."""
        st = write_record(path, record, *args, **kwargs)
        if change == 'inode':
            os.rename(path, path + '.old')
            shutil.copy2(path + '.old', path)
        elif change == 'size':
            with open(path, 'ab') as stream:
                stream.write(b' ')
            os.utime(path, ns=(0, st.st_mtime_ns))
        else:
            os.utime(path, ns=(0, 0))
        return st

    with patch('proteus.outgas.layer_trapping.write_record', side_effect=changed) as write:
        run_trapping(_config(), row, _hf_all(), interior, dirs=dirs)
    write.assert_called_once()
    assert interior.trap_seed_snapshot is None


def test_equivalent_directory_keeps_the_layer_record(tmp_path):
    """An equivalent spelling of the output path still identifies the writer's file."""
    row = _hf_row(_X_FREEZE)
    path = _snapshot(str(tmp_path), row['Time'])
    interior = _interior(_X_FREEZE)
    _written(interior, path, row['Time'])
    run_trapping(_config(), row, _hf_all(), interior, dirs={'output': str(tmp_path) + '/.'})
    with nc.Dataset(path) as ds:
        assert 'trap_phase_s' in ds.variables
        np.testing.assert_array_equal(ds['trap_phase_s'][:], interior.trap_record.phase)


@pytest.mark.parametrize('other_time', [False, True])
def test_fallback_consumes_the_append_permission(tmp_path, other_time):
    """Only this row's snapshot can supply the next melt profile after fallback."""
    row = _hf_row(_X_FREEZE)
    path = _snapshot(str(tmp_path), row['Time'])
    interior = _interior(_X_FREEZE, rho_solid_b=None)
    _written(interior, path, row['Time'] + (0.0001 if other_time else 0))
    expected = None if other_time else interior.trap_snapshot
    run_trapping(_config(), row, _hf_all(), interior, dirs={'output': str(tmp_path)})
    assert interior.trap_seed_snapshot == expected
    assert interior.trap_snapshot is None


def test_metadata_change_preserves_the_layer_record(tmp_path):
    """A permissions change alone does not remove a record from a resumed run."""
    row = _hf_row(_X_FREEZE)
    path = _snapshot(str(tmp_path), row['Time'])
    with nc.Dataset(path, mode='a') as ds:
        ds.createVariable('time', 'f8')[...] = row['Time']
    interior = _interior(_X_FREEZE)
    _written(interior, path, row['Time'])
    os.chmod(path, os.stat(path).st_mode ^ 0o040)
    _backdate_recorded_change(interior)
    with patch('subprocess.run', wraps=subprocess.run) as probe:
        run_trapping(_config(), row, _hf_all(), interior, dirs={'output': str(tmp_path)})
    assert probe.call_count == 1
    assert probe.call_args.args[0][-1] == path
    with nc.Dataset(path) as ds:
        assert 'trap_phase_s' in ds.variables
        np.testing.assert_array_equal(ds['trap_phase_s'][:], interior.trap_record.phase)


def test_unknown_version_needs_the_child(tmp_path):
    """Loss of the version after the file check requires the separate read."""
    dirs = {'output': str(tmp_path)}
    time = 2.0e4
    path = _snapshot(dirs['output'], time)
    interior = _interior(_X_FREEZE)
    _written(interior, path, time)
    with (
        patch('proteus.outgas.layer_trapping.snapshot_identity', side_effect=OSError) as stat,
        patch('subprocess.run', wraps=subprocess.run) as probe,
    ):
        assert _snapshot_for(dirs, time, interior.trap_snapshot) == path
    stat.assert_called_once()
    assert probe.call_count == 1
    assert probe.call_args.args[0][-1] == path


@pytest.mark.parametrize('time', [2.0e4, 3.0e9, None])
def test_a_changed_file_with_the_wrong_time_gets_no_layer_record(tmp_path, time):
    """A matching size and modification time cannot identify a file from another row."""
    row = _hf_row(_X_FREEZE)
    if time is not None:
        row['Time'] = time
    path = _snapshot(str(tmp_path), row['Time'])
    if time is not None:
        with nc.Dataset(path, mode='a') as ds:
            ds.createVariable('time', 'f8')[...] = time
    interior = _interior(_X_FREEZE)
    _written(interior, path, row['Time'])
    before = os.stat(path)
    with nc.Dataset(path, mode='a') as ds:
        if time is None:
            ds['phi'][:] = 0.5
        else:
            ds['time'][...] = time + 0.1
    os.utime(path, ns=(0, before.st_mtime_ns))
    _backdate_recorded_change(interior)
    assert os.stat(path).st_size == before.st_size
    with patch('subprocess.run', wraps=subprocess.run) as probe:
        run_trapping(_config(), row, _hf_all(), interior, dirs={'output': str(tmp_path)})
    assert probe.call_count == 1
    assert probe.call_args.args[0][-1] == path
    assert interior.trap_seed_snapshot is None
    with nc.Dataset(path) as ds:
        assert 'trap_phase_s' not in ds.variables


def test_replacement_before_the_copy_cannot_inherit_the_layer_record(tmp_path):
    """The writer must check the file it copies before it opens the copy as netCDF."""
    row = _hf_row(_X_FREEZE)
    path = _snapshot(str(tmp_path), row['Time'])
    interior = _interior(_X_FREEZE)
    _written(interior, path, row['Time'])

    def replace_before_copy(*args, **kwargs):
        """Replace the snapshot between the row check and the copy."""
        os.rename(path, path + '.old')
        shutil.copy2(path + '.old', path)
        assert not os.path.samefile(path, path + '.old')
        return write_record(*args, **kwargs)

    with patch(
        'proteus.outgas.layer_trapping.write_record', side_effect=replace_before_copy
    ) as write:
        run_trapping(_config(), row, _hf_all(), interior, dirs={'output': str(tmp_path)})
    write.assert_called_once()
    assert interior.trap_seed_snapshot is None
    with nc.Dataset(path) as ds:
        assert 'trap_phase_s' not in ds.variables
