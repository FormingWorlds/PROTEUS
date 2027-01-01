"""Stops with real signals while PROTEUS appends snapshots to its archive (proteus.utils.archive).

The unit tests in test_archive.py cut the archive at chosen places. These tests start a process
that appends large files and send it SIGKILL, or SIGTERM with the handler of a PROTEUS run, while
the archive grows. The resume and the final unpack must then give every snapshot back.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

import pytest

import proteus.utils.archive as archive_mod

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]

# Appends all snapshots of the folder; SIGTERM ends it with SystemExit, as in a PROTEUS run.
_APPEND = """
import sys
from proteus.utils import archive, julia_env
assert julia_env.exit_on_sigterm()
print('append', flush=True)
archive.archive_old(sys.argv[1], 1e9)
print('finished', flush=True)
"""


@pytest.mark.parametrize('stop', [signal.SIGKILL, signal.SIGTERM])
def test_a_signal_during_the_append_costs_no_snapshot(tmp_path, stop):
    """The process is stopped after the archive grew by at least 40 MB of 160 MB. The resume
    then unpacks, the next append works, and all 11 snapshots have their bytes.

    The stop leaves an archive without the zero blocks at its end, in nearly every case cut
    inside a file, which tarfile cannot read.
    """
    data = tmp_path / 'data'
    data.mkdir()
    files = {f'{t}p000_int.nc': os.urandom(10**6) for t in range(3)}
    for name, content in files.items():
        (data / name).write_bytes(content)
    archive_mod.archive_old(str(data), 1e9)
    tar = data / 'data.tar'
    before = tar.stat().st_size
    new = {f'{t}p000_int.nc': os.urandom(2 * 10**7) for t in range(3, 11)}
    for name, content in new.items():
        (data / name).write_bytes(content)

    # With this setting, as in CI, Julia takes SIGTERM and PROTEUS installs no handler
    env = {k: v for k, v in os.environ.items() if k != 'PYTHON_JULIACALL_HANDLE_SIGNALS'}
    child = subprocess.Popen(
        [sys.executable, '-c', _APPEND, str(data)], env=env, stdout=subprocess.PIPE, text=True
    )
    assert child.stdout.readline() == 'append\n'
    while tar.stat().st_size < before + 4 * 10**7 and child.poll() is None:
        time.sleep(0.001)
    child.send_signal(stop)
    assert 'finished' not in child.communicate(timeout=30)[0]
    assert child.returncode == (-signal.SIGKILL if stop == signal.SIGKILL else 143)
    assert before < tar.stat().st_size < before + 16 * 10**7
    with open(tar, 'rb') as stopped:
        stopped.seek(-1024, os.SEEK_END)
        assert any(stopped.read())

    archive_mod.extract_latest(str(data))
    archive_mod.archive_old(str(data), 1e9)
    assert os.listdir(data) == ['data.tar']
    archive_mod.extract(str(data), remove_tar=True)

    assert {p.name: p.read_bytes() for p in data.iterdir()} == {**files, **new}
