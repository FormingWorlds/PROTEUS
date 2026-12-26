"""The last step of ``tools/get_spider.sh``: the check of the SPIDER binary that ``make`` built.

The script runs whole in a throwaway PROTEUS root, with stubs for git, the compiler and ``make``;
the ``make`` stub writes the ``spider`` program of each case. Contract: the check ends also when
SPIDER does not, a program that does not start gives a warning with its reason, and a build
without a program is an error.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys

import pytest

from .test_install_scripts import _INSTALL_STUB_COMMANDS, _fake_checkout, _write_stub

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# Like the real program on Linux: it does not end when its output closes (here for 25 s), and
# only the introduction ends with status 0.
HEALTHY = """#!/bin/bash
trap '' PIPE
echo "SPIDER. Magma ocean timestepper"
sleep 0.5
echo "-n : specify the number of staggered points" 2>/dev/null || exec sleep 25
[ "$*" = "-help intro" ] || exit 56
"""
HANGS = '#!/bin/bash\nexec sleep 25\n'
BROKEN = '#!/bin/bash\necho "spider: libpetsc.so.3.19: cannot open shared object file" >&2\nexit 127\n'


def _run(tmp_path, program, limit=None):
    """Run the script with ``program`` as the SPIDER that make builds (None: make builds nothing).

    ``limit`` replaces the time limit [s] of the check. Raises TimeoutExpired after 12 s.
    """
    root = _fake_checkout(tmp_path)
    script = root / 'tools' / 'get_spider.sh'
    if limit is not None:
        text, count = re.subn(
            r'(?m)^start_limit=\d+', f'start_limit={limit}', script.read_text()
        )
        assert count == 1, 'the script does not set its time limit'
        script.write_text(text)
    stubs = tmp_path / 'stubs'
    stubs.mkdir()
    for command in _INSTALL_STUB_COMMANDS:
        _write_stub(stubs, command, '#!/bin/bash\nexit 0\n')
    _write_stub(
        stubs, 'git', '#!/bin/bash\nif [ "$1" = clone ]; then mkdir -p "${@: -1}"; fi\nexit 0\n'
    )
    # The pin reader and the binary check need only the standard library.
    for name in ('python', 'python3'):
        _write_stub(stubs, name, f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -I -S "$@"\n')
    if program is not None:
        _write_stub(tmp_path, 'program', program)
        _write_stub(stubs, 'make', f'#!/bin/bash\ncp "{tmp_path}/program" spider\n')
    return subprocess.run(
        ['bash', str(script), str(root / 'SPIDER')],
        cwd=tmp_path,
        env={**os.environ, 'PATH': f'{stubs}:{os.environ["PATH"]}'},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=12,
    )


def test_the_check_ends_for_a_spider_that_starts(tmp_path):
    """The check reads all output of SPIDER, so the program ends, and there is no warning."""
    done = _run(tmp_path, HEALTHY)
    assert done.returncode == 0, done.stdout
    assert 'SPIDER starts.' in done.stdout and 'WARNING' not in done.stdout
    assert 'SPIDER installation complete.' in done.stdout


def test_the_check_ends_for_a_spider_that_does_not_end(tmp_path):
    """The time limit stops a SPIDER that goes on, and the user reads that it did not end."""
    done = _run(tmp_path, HANGS, limit=1)
    assert done.returncode == 0, done.stdout
    assert (
        'WARNING: SPIDER was built, but' in done.stdout
        and 'did not end within 1 s' in done.stdout
    )
    assert 'SPIDER starts.' not in done.stdout


def test_a_spider_that_cannot_start_gives_a_warning_with_the_reason(tmp_path):
    """A missing library shows in the output, and the text does not call the program ready."""
    done = _run(tmp_path, BROKEN)
    assert done.returncode == 0, done.stdout
    assert 'WARNING: SPIDER was built, but' in done.stdout
    assert (
        'cannot open shared object file' in done.stdout and 'SPIDER starts.' not in done.stdout
    )


@pytest.mark.parametrize(
    'end, cause',
    [('kill -SEGV $$', 'died with <Signals.SIGSEGV: 11>'), ('exit 3', 'exit status 3')],
    ids=['signal', 'status'],
)
def test_a_spider_that_fails_without_an_error_text_gives_its_end(tmp_path, end, cause):
    """The user reads how SPIDER ended and the last 5 lines of its output, where MPI and PETSc
    can write their errors; the lines before them stay out."""
    done = _run(tmp_path, f'#!/bin/bash\nprintf "output line %s\\n" {{1..7}}\n{end}\n')
    assert done.returncode == 0, done.stdout
    assert cause in done.stdout.split('WARNING: SPIDER was built, but')[0]
    assert re.findall(r'output line (\d)', done.stdout) == ['3', '4', '5', '6', '7']


def test_a_build_without_a_program_is_an_error(tmp_path):
    """When make ends without a ``spider`` file the script stops with status 1."""
    done = _run(tmp_path, None)
    assert done.returncode == 1, done.stdout
    assert 'SPIDER binary not found after build' in done.stdout
    assert 'SPIDER installation complete.' not in done.stdout
