"""Readability check of resume snapshots with the real check child (proteus.utils.coupler).

The unit tests in test_coupler.py run the check script in the test process. These tests start
the real child: they check that the file is opened outside the run process, that the child sees
the PYTHONPATH of the run and not a module in the working directory, that an abort is placed
by the lines the child printed, that a netCDF4 file cut at any point reads as unreadable, and
that only unreadable files after the kept row are moved aside (hypothesis).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

import proteus.utils.coupler as coupler_mod
from proteus.utils.coupler import _netcdf_readable, _snapshot_time, select_resumable_snapshot
from proteus.utils.helper import format_subyear_time
from tests.utils.test_coupler import (
    _hf_times,
    _snapshot_dir,
    _write_corrupt_nc,
    _write_valid_nc,
)

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]


@pytest.fixture(autouse=True)
def _fresh_snapshot_check_cache():
    """Each test starts and ends with an empty cache of snapshot check results."""
    coupler_mod._probe_netcdf.cache_clear()
    yield
    coupler_mod._probe_netcdf.cache_clear()


# Lines the check child prints after its import of netCDF4 and after a clean open and close.
_IMPORTED = "print('snapshot check: netCDF4 imported', flush=True)\n"
_OPENED = "print('snapshot check: file opened', flush=True)\n"
_ABORT = 'import os, signal\nos.kill(os.getpid(), signal.SIGABRT)\n'


def test_orphan_quarantine_moves_exactly_the_unreadable_files_after_the_kept_row():
    """Hypothesis over files before, at and after the kept row in each state (absent, complete,
    truncated) for both halves: only truncated files after the kept row move aside, with their
    bytes; every other file is unchanged and the selected rows are the ones without orphans."""
    pytest.importorskip('hypothesis')
    from hypothesis import given, settings
    from hypothesis import strategies as st

    times = (5.0, 15.0, 20.0, 25.25, 31.0, 1000.75)
    kept_rows = {20.0}  # written by _snapshot_dir; the kept row is the last one
    state = st.sampled_from(['absent', 'valid', 'corrupt'])

    @settings(max_examples=20, deadline=None)
    @given(
        files=st.dictionaries(
            st.tuples(st.sampled_from(times), st.sampled_from(['atm', 'int'])), state
        )
    )
    def check(files):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = _snapshot_dir(root, ('10', '20'))
            expect_moved = set()
            for (t, half), kind in files.items():
                if kind == 'absent' or t in kept_rows:
                    continue
                path = data / f'{format_subyear_time(t)}_{half}.nc'
                (_write_valid_nc if kind == 'valid' else _write_corrupt_nc)(str(path))
                if kind == 'corrupt' and t > 20.0:
                    expect_moved.add(path.name)
            before = {p.name: p.read_bytes() for p in data.iterdir()}

            out, dropped = select_resumable_snapshot(str(root), _hf_times([10, 20]))

            after = {p.name: p.read_bytes() for p in data.iterdir()}
            assert (dropped, out['Time'].tolist()) == ([], [10.0, 20.0])
            assert {n for n in before if n not in after} == expect_moved
            for name in expect_moved:
                assert after[name + '.incomplete'] == before[name]
            for name, content in before.items():
                if name not in expect_moved:
                    assert after[name] == content

    check()


class _OpenedInProcess(BaseException):
    """Raised by a netCDF4.Dataset stand-in: the check opened the file in the run process."""


def test_netcdf_readable_opens_the_file_in_a_separate_process(tmp_path, monkeypatch):
    """On some truncated HDF5 files netCDF4 aborts the whole process (SIGABRT) in some runs and
    raises an OSError in others, more often aborting with Julia loaded. The check must open the
    file in a separate process, so it answers for a complete and a truncated file without
    calling the Dataset of this process."""
    import netCDF4

    valid = _write_valid_nc(str(tmp_path / 'ok.nc'))
    corrupt = _write_corrupt_nc(str(tmp_path / 'bad.nc'))

    monkeypatch.setattr(netCDF4, 'Dataset', MagicMock(side_effect=_OpenedInProcess))
    assert _netcdf_readable(valid) is True
    assert _netcdf_readable(corrupt) is False
    assert _netcdf_readable(str(tmp_path / 'missing.nc')) is False


def test_snapshot_time_of_an_unreadable_netcdf_is_none_without_opening_it(
    tmp_path, monkeypatch
):
    """The quarantine path asks for the recorded time of a truncated snapshot; the answer is None
    (accept on its name) and the file is not opened in the run process. A readable file still
    gives its recorded time."""
    import netCDF4

    corrupt = _write_corrupt_nc(str(tmp_path / '30_atm.nc'))
    valid = str(tmp_path / '20_int.nc')
    with netCDF4.Dataset(valid, 'w') as ds:
        ds.createVariable('time', 'f8', ())
        ds.variables['time'].assignValue(20.0)

    assert _snapshot_time(valid) == pytest.approx(20.0, rel=1e-15)

    monkeypatch.setattr(netCDF4, 'Dataset', MagicMock(side_effect=_OpenedInProcess))
    try:
        recorded = _snapshot_time(corrupt)
    except _OpenedInProcess:
        pytest.fail('the recorded-time lookup opened an unreadable file in the run process')
    assert recorded is None


@pytest.mark.parametrize(
    ('probe', 'readable'),
    [(_ABORT, None), (_IMPORTED + _ABORT, False), (_IMPORTED + _OPENED + _ABORT, True)],
    ids=['before_the_import', 'while_opening', 'after_the_open'],
)
def test_where_the_check_child_crashes_decides_the_answer(
    tmp_path, monkeypatch, probe, readable
):
    """A child that aborts while it opens the file (the SIGABRT of netCDF4 on a truncated HDF5
    file) reads it as unreadable. One that aborts before its import of netCDF4 has finished says
    nothing about the file, so the resume stops; one that aborts after a clean open and close
    has read the file. The real check on the same file answers True."""
    valid = _write_valid_nc(str(tmp_path / 'ok.nc'))

    monkeypatch.setattr(coupler_mod, '_NETCDF_PROBE', probe)
    if readable is None:
        with pytest.raises(coupler_mod.SnapshotCheckError, match='before'):
            _netcdf_readable(valid)
    else:
        assert _netcdf_readable(valid) is readable

    monkeypatch.undo()
    coupler_mod._probe_netcdf.cache_clear()
    assert _netcdf_readable(valid) is True


def test_the_snapshot_check_child_sees_the_python_path_of_the_run(tmp_path, monkeypatch):
    """The child imports what the run process can import: a module reachable only through
    PYTHONPATH (as netCDF4 is in some cluster environments) loads in the child."""
    mods = tmp_path / 'mods'
    mods.mkdir()
    (mods / 'only_on_the_path_for_probe.py').write_text('import sys; sys.exit(0)\n')
    monkeypatch.setenv('PYTHONPATH', str(mods))
    monkeypatch.setattr(coupler_mod, '_NETCDF_PROBE', 'import only_on_the_path_for_probe')
    try:
        readable = _netcdf_readable(_write_valid_nc(str(tmp_path / 'ok.nc')))
    except coupler_mod.SnapshotCheckError as exc:
        pytest.fail(f'the child did not see the PYTHONPATH of the run: {exc}')
    assert readable is True

    monkeypatch.delenv('PYTHONPATH')
    with pytest.raises(coupler_mod.SnapshotCheckError, match='exited with 1'):
        _netcdf_readable(_write_valid_nc(str(tmp_path / 'ok2.nc')))


def test_the_snapshot_check_child_ignores_a_netcdf4_module_in_the_working_directory(
    tmp_path, monkeypatch
):
    """A file named netCDF4.py in the working directory of the run does not replace the real
    netCDF4 in the child, so a truncated file still reads as unreadable."""
    work = tmp_path / 'work'
    work.mkdir()
    (work / 'netCDF4.py').write_text(
        'class Dataset:\n    def __init__(self, path):\n        pass\n    def close(self):\n        pass\n'
    )
    corrupt = _write_corrupt_nc(str(tmp_path / 'bad.nc'))
    monkeypatch.chdir(work)
    assert _netcdf_readable(corrupt) is False
    # Discrimination: without -P the child imports the stub and reads the file as readable.
    plain = subprocess.run([sys.executable, '-c', coupler_mod._NETCDF_PROBE, corrupt], cwd=work)
    assert plain.returncode == 0


def test_a_cut_empty_or_zeroed_netcdf4_file_is_unreadable(tmp_path):
    """A netCDF4 (HDF5) snapshot with data, cut at fractions from 0.1 % to 99.99 % of its length
    as a write that stopped would leave it, reads as unreadable, and so do an empty file, its
    first byte, its HDF5 signature alone and a file of full length filled with zeros; the whole
    file reads as readable."""
    from netCDF4 import Dataset

    full = tmp_path / 'full_atm.nc'
    with Dataset(str(full), 'w', format='NETCDF4') as ds:
        ds.createDimension('level', 2000)
        for name in ('p', 'tmp', 'flux'):
            var = ds.createVariable(name, 'f8', ('level',))
            var[:] = np.linspace(1.0, 2.0, 2000)
    whole = full.read_bytes()
    assert _netcdf_readable(str(full)) is True

    files = dict(empty=b'', one_byte=whole[:1], signature=whole[:8], zeros=bytes(len(whole)))
    for frac in (0.001, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999, 0.9999):
        files[frac] = whole[: int(len(whole) * frac)]
    cut = {}
    for name, content in files.items():
        path = tmp_path / f'{name}_atm.nc'
        path.write_bytes(content)
        cut[name] = _netcdf_readable(str(path))
    assert whole[:8] == b'\x89HDF\r\n\x1a\n'
    assert cut == dict.fromkeys(cut, False)


def test_the_real_check_child_prints_its_lines_after_each_step(tmp_path):
    """The real check script prints the import line after the import of netCDF4 and the open
    line only after a clean open and close, and exits 3 when the open raises."""
    imported, opened = coupler_mod._PROBE_IMPORTED, coupler_mod._PROBE_OPENED
    for path, code, lines in (
        (_write_valid_nc(str(tmp_path / 'ok.nc')), 0, [imported, opened]),
        (
            _write_corrupt_nc(str(tmp_path / 'bad.nc')),
            coupler_mod._PROBE_UNREADABLE,
            [imported],
        ),
    ):
        child = subprocess.run(
            [sys.executable, '-P', '-c', coupler_mod._NETCDF_PROBE, path], capture_output=True
        )
        assert child.returncode == code
        assert child.stdout.decode().splitlines() == lines


@pytest.mark.parametrize(
    ('stub', 'readable'),
    [
        ('    def __init__(self, path):\n        os.abort()\n', False),
        ('    def close(self):\n        atexit.register(os.abort)\n', True),
    ],
    ids=['abort_inside_the_open', 'abort_after_a_clean_close'],
)
def test_the_real_check_child_reports_an_abort_by_where_it_happened(
    tmp_path, monkeypatch, stub, readable
):
    """The real check script, with a netCDF4 whose open aborts the process (an HDF5 abort),
    reads the file as unreadable; one that aborts only at exit, after a clean close, reads it
    as readable. Its lines must be printed in order and flushed before the abort."""
    mods = tmp_path / 'mods'
    mods.mkdir()
    base = 'class Dataset:\n    def __init__(self, path):\n        pass\n    def close(self):\n        pass\n'
    (mods / 'netCDF4.py').write_text('import atexit, os\n' + base + stub)
    monkeypatch.setenv('PYTHONPATH', str(mods))
    try:
        answer = _netcdf_readable(_write_valid_nc(str(tmp_path / 'ok.nc')))
    except coupler_mod.SnapshotCheckError as exc:
        pytest.fail(f'the check gave no answer for an abort it can place: {exc}')
    assert answer is readable


def test_the_real_check_child_stops_on_a_file_it_may_not_read(tmp_path):
    """A complete snapshot of mode 0 raises a PermissionError in the real child, so the check
    gives no answer instead of reading the file as unreadable; with its mode back it reads."""
    path = Path(_write_valid_nc(str(tmp_path / '20_atm.nc')))
    path.chmod(0)
    if os.access(path, os.R_OK):
        pytest.skip('this user or file system reads a file of mode 0')
    with pytest.raises(coupler_mod.SnapshotCheckError, match='exited with 1: PermissionError'):
        _netcdf_readable(str(path))
    path.chmod(0o644)
    assert _netcdf_readable(str(path)) is True


@pytest.mark.parametrize(
    ('rows', 'kept', 'dropped'),
    [((10, 20), [10.0], [20]), ((2e9, 3e9), [2e9, 3e9], [])],
    ids=['dropped_below_2p5_gyr', 'kept_on_its_name_above_2p5_gyr'],
)
def test_known_limit_a_zeroed_tail_that_holds_the_recorded_time(tmp_path, rows, kept, dropped):
    """Known limit (see _netcdf_readable): an interior snapshot of full length whose tail, which
    holds the recorded time written after the arrays, is zeroed opens and records time 0.
    Below about 2.5 Gyr its row is dropped, its readable atmosphere half deleted and the zeroed
    file left under its name; above it the name alone decides and the row is kept."""
    from netCDF4 import Dataset

    first, last = (format_subyear_time(t) for t in rows)
    data = tmp_path / 'data'
    data.mkdir()
    for name in (f'{first}_int.nc', f'{first}_atm.nc', f'{last}_atm.nc'):
        _write_valid_nc(str(data / name))
    with Dataset(str(data / f'{last}_int.nc'), 'w', format='NETCDF4') as ds:
        ds.createDimension('level', 2000)
        ds.createVariable('T', 'f8', ('level',))[:] = np.linspace(1.0, 2.0, 2000)
        ds.createVariable('time', 'f8', ()).assignValue(float(rows[1]))
    whole = (data / f'{last}_int.nc').read_bytes()
    zeroed = whole[: len(whole) // 2].ljust(len(whole), b'\0')
    (data / f'{last}_int.nc').write_bytes(zeroed)
    assert _snapshot_time(str(data / f'{last}_int.nc')) == 0.0

    out, gone = select_resumable_snapshot(str(tmp_path), _hf_times(rows))

    assert (out['Time'].tolist(), gone) == (kept, dropped)
    assert (data / f'{last}_int.nc').read_bytes() == zeroed
    assert (data / f'{last}_atm.nc').exists() is (not dropped)


_HOLD = "import sys, time\nfrom netCDF4 import Dataset\nds = Dataset(sys.argv[1], 'a')\nprint('held', flush=True)\ntime.sleep(60)\n"


def _hold(path):
    """Start a process that holds ``path`` open for writing with HDF5 file locking on."""
    env = {**os.environ, 'HDF5_USE_FILE_LOCKING': 'TRUE'}
    holder = subprocess.Popen(
        [sys.executable, '-c', _HOLD, path], stdout=subprocess.PIPE, text=True, env=env
    )
    assert holder.stdout.readline().strip() == 'held'
    return holder


def test_a_snapshot_held_open_by_another_process_is_readable(tmp_path):
    """A complete netCDF4 file that another process holds open for writing (an HDF5 file lock)
    reads as readable through the real check child, and a cut file next to it as unreadable. A
    child with locking on refuses the held file, so the lock does conflict here."""
    path = _write_valid_nc(str(tmp_path / '20_atm.nc'))
    cut = _write_corrupt_nc(str(tmp_path / '30_atm.nc'))
    holder = _hold(path)
    try:
        locked = {**os.environ, 'HDF5_USE_FILE_LOCKING': 'TRUE'}
        cmd = [sys.executable, '-P', '-c', coupler_mod._NETCDF_PROBE, path]
        assert subprocess.run(cmd, capture_output=True, env=locked).returncode == 3
        assert _netcdf_readable(path) is True
        assert _netcdf_readable(cut) is False
    finally:
        holder.kill()
        holder.wait()


def test_a_resume_stops_on_a_snapshot_held_open_by_another_process(tmp_path):
    """Row 100 has only an interior file that records time 37 (another step's), and another
    process holds it open for writing. The resume stops with every file in place instead of
    taking the held file as a file that records no time and deleting it."""
    from netCDF4 import Dataset

    data = _snapshot_dir(tmp_path, (50,))
    held = data / '100p000_int.nc'
    with Dataset(str(held), 'w', format='NETCDF4') as ds:
        ds.createVariable('time', 'f8', ())
        ds.variables['time'].assignValue(37.0)
    holder = _hold(str(held))
    before = {p.name: p.read_bytes() for p in data.iterdir()}  # the holder writes to its file
    try:
        with pytest.raises(coupler_mod.SnapshotCheckError, match='100p000_int.nc'):
            select_resumable_snapshot(str(tmp_path), _hf_times([50, 100]))
    finally:
        holder.kill()
        holder.wait()
    assert {p.name: p.read_bytes() for p in data.iterdir()} == before


@pytest.mark.parametrize(
    ('byte', 'error'),
    [
        (8, r'\[Errno 22\] Invalid argument'),
        (17, r'\[Errno 7\] Argument list too long'),
    ],
    ids=['errno_22', 'errno_7'],
)
def test_a_damaged_netcdf3_header_gives_no_answer(tmp_path, byte, error):
    """A netCDF3 classic file with one damaged header byte makes netCDF4 raise an OSError with a
    positive errno, so the real check gives no answer; the intact file reads as readable."""
    from netCDF4 import Dataset

    intact = tmp_path / 'intact.nc'
    with Dataset(str(intact), 'w', format='NETCDF3_CLASSIC') as ds:
        ds.createDimension('level', 50)
        ds.createVariable('tmp', 'f8', ('level',))[:] = np.linspace(1.0, 2.0, 50)
    whole = intact.read_bytes()
    damaged = tmp_path / 'damaged.nc'
    damaged.write_bytes(whole[:byte] + b'\xff' + whole[byte + 1 :])
    assert _netcdf_readable(str(intact)) is True
    with pytest.raises(
        coupler_mod.SnapshotCheckError, match='exited with 1: OSError: ' + error
    ):
        _netcdf_readable(str(damaged))
