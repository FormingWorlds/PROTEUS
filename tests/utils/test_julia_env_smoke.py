"""Julia thread and signal settings in a new process that imports PROTEUS and starts Julia."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import proteus
from proteus.utils.helper import ReadStatus

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(120)]

_SRC = str(Path(proteus.__file__).resolve().parents[1])

# The two ways to ask for 2 Julia threads: JULIA_NUM_THREADS gives 1 thread and Python
# handles SIGTERM; PYTHON_JULIACALL_THREADS gives 2 threads and Julia's signal handlers.
_ARMS = {
    'julia_num_threads': ('JULIA_NUM_THREADS', 1, None),
    'juliacall_threads': ('PYTHON_JULIACALL_THREADS', 2, 'yes'),
}

_STUB_RUN = """
import sys, time
import proteus.cli as cli
from proteus.proteus import _status_on_exit
from proteus.utils.helper import UpdateStatusfile

class StubProteus:
    def __init__(self, config_path):
        self.directories = {'output': sys.argv[1]}

    @_status_on_exit
    def start(self, resume, offline):
        UpdateStatusfile(self.directories, 1)
        print('running', flush=True)
        time.sleep(60)

cli.Proteus = StubProteus
cli.start.main(['-c', sys.argv[2]])
"""

_HOOK_RUN = """
import sys
import time
from proteus.utils.helper import UpdateStatusfile
from proteus.utils.julia_env import register_status_hook

first, last, status = sys.argv[1:]
UpdateStatusfile({'output': first}, 1)
assert register_status_hook(first)
if status != 'none':
    UpdateStatusfile({'output': last}, int(status))
assert register_status_hook(last)
"""


_STRIPPED = ('PYTHON_JULIACALL_THREADS', 'PYTHON_JULIACALL_HANDLE_SIGNALS', 'JULIA_NUM_THREADS')


def _run(args, env, timeout=100):
    return subprocess.run(args, env=env, capture_output=True, text=True, timeout=timeout)


def _env(key):
    env = {k: v for k, v in os.environ.items() if k not in _STRIPPED}
    env[key] = '2'
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [_SRC, env.get('PYTHONPATH')]))
    return env


@pytest.mark.parametrize('arm', _ARMS)
def test_two_thread_request_starts_julia_as_set_and_exits_0(arm):
    """A process that asks for 2 Julia threads and imports PROTEUS exits with 0: through
    JULIA_NUM_THREADS it runs 1 Julia thread, through PYTHON_JULIACALL_THREADS 2 threads
    with Julia's signal handlers on. With 2 threads and the handlers off, the exit of this
    process ends with SIGBUS (code 138) in some tries on macOS, so the exit code alone does
    not show the fix; the thread count and the signal setting do."""
    key, threads, signals = _ARMS[arm]
    code = (
        'import proteus, juliacall\n'
        "print(juliacall.Main.seval('Threads.nthreads()'), juliacall.CONFIG['opt_handle_signals'], flush=True)"
    )
    res = subprocess.run(
        [sys.executable, '-c', code], env=_env(key), capture_output=True, text=True, timeout=100
    )
    assert res.returncode == 0, res.stderr[-2000:]
    assert res.stdout.split()[-2:] == [str(threads), str(signals)]


@pytest.mark.parametrize('arm', _ARMS)
def test_sigterm_records_status_25(arm, tmp_path):
    """SIGTERM (scancel, a SLURM time limit) to `proteus start` records status 25 on both
    ways: from the guard of `Proteus.start` when Python handles the signal, from the Julia
    exit hook when Julia does. The stub run writes status 1 and waits for the signal."""
    key, _, signals = _ARMS[arm]
    cfg = tmp_path / 'stub.toml'
    cfg.write_text('# stub\n')
    out = tmp_path / 'out'
    proc = subprocess.Popen(
        [sys.executable, '-c', _STUB_RUN, str(out), str(cfg)],
        env=_env(key),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout.readline().strip() == 'running'
        assert ReadStatus(out) == 1
        proc.send_signal(signal.SIGTERM)
        _, err = proc.communicate(timeout=60)
    finally:
        proc.kill()
    assert ReadStatus(out) == 25, err[-2000:]
    assert proc.returncode == (128 + signal.SIGTERM if signals is None else -signal.SIGTERM)


@pytest.mark.parametrize(
    'status, expected', [('0', 25), ('1', 25), ('10', 10), ('20', 20), ('none', None)]
)
def test_status_hook_keeps_a_final_status_and_follows_the_last_run(tmp_path, status, expected):
    """With Julia's signal handlers on, the exit hook runs at every exit, also a normal one.
    It writes 25 only while the last run reads as started (0) or running (1); it keeps a
    final status (10, 20), creates no status file and does not write into the folder of an
    earlier run of the same process, which still reads as running."""
    first, last = tmp_path / 'first', tmp_path / 'last'
    res = subprocess.run(
        [sys.executable, '-c', _HOOK_RUN, str(first), str(last), status],
        env=_env('PYTHON_JULIACALL_THREADS'),
        capture_output=True,
        text=True,
        timeout=100,
    )
    assert res.returncode == 0, res.stderr[-2000:]
    assert ReadStatus(first) == 1
    if expected is None:
        assert not last.exists() or list(last.iterdir()) == []
    else:
        assert ReadStatus(last) == expected
        assert [p.name for p in last.iterdir()] == ['status']


_MOVE_RUN = """
import os, sys
from proteus.utils.helper import UpdateStatusfile
from proteus.utils.julia_env import register_status_hook

UpdateStatusfile({'output': 'run'}, 1)
print(os.stat('run/status').st_ino, flush=True)
assert register_status_hook('run')
os.makedirs('elsewhere')
os.chdir('elsewhere')
"""


def test_status_hook_writes_a_new_file_into_the_folder_it_was_given(tmp_path):
    """The exit hook takes the output folder as an absolute path, so a later change of the
    working folder does not move the status file. It writes a new file and renames it over
    the old one, so a reader never sees a truncated status."""
    res = subprocess.run(
        [sys.executable, '-c', _MOVE_RUN],
        cwd=tmp_path,
        env=_env('PYTHON_JULIACALL_THREADS'),
        capture_output=True,
        text=True,
        timeout=100,
    )
    assert res.returncode == 0, res.stderr[-2000:]
    run = tmp_path / 'run'
    assert ReadStatus(run) == 25
    assert [p.name for p in run.iterdir()] == ['status']
    assert (run / 'status').stat().st_ino != int(res.stdout.split()[0])


_FINALIZER_RUN = """
import proteus
from juliacall import Main

Main.seval('const KEEP = Ref{Any}(finalizer(_ -> write(ENV["MARK"], "ran"), Ref(1)))')
Main.seval('Base.atexit(() -> write(ENV["HOOK"], "ran"))')
Main.seval('Base.atexit(() -> error("a failing hook"))')
"""


@pytest.mark.parametrize('threads, finalizer_runs', [('1', True), ('2', False), ('1,1', False)])
def test_more_than_one_julia_thread_ends_julia_with_its_atexit_hooks_only(
    tmp_path, threads, finalizer_runs
):
    """With more than 1 Julia thread, a normal exit runs the Julia atexit hooks, also after a
    hook that fails, but not the finalizers of live objects: Julia's full exit routine, which
    also suspends the other threads, is not used; '1,1' counts its interactive thread. With 1
    thread the exit routine of juliacall stays."""
    mark = tmp_path / 'mark'
    env = _env('PYTHON_JULIACALL_THREADS') | {
        'PYTHON_JULIACALL_THREADS': threads,
        'MARK': str(mark),
        'HOOK': str(tmp_path / 'hook'),
    }
    res = _run([sys.executable, '-c', _FINALIZER_RUN], env)
    assert res.returncode == 0, res.stderr[-2000:]
    assert (tmp_path / 'hook').exists()
    assert mark.exists() is finalizer_runs


_SEARCH_RUN = """
import juliacall
from proteus.utils.julia_env import _juliacall_exit_functions

print(juliacall.__version__, len(_juliacall_exit_functions()))
"""


def test_the_installed_juliacall_registers_one_exit_function_the_search_finds():
    """The search of `exit_with_julia_atexit_hooks_only` finds exactly 1 exit function in
    the installed juliacall; with 1 thread PROTEUS leaves it registered."""
    env = _env('PYTHON_JULIACALL_THREADS') | {'PYTHON_JULIACALL_THREADS': '1'}
    res = _run([sys.executable, '-c', _SEARCH_RUN], env)
    assert res.returncode == 0, res.stderr[-2000:]
    version, count = res.stdout.split()[-2:]
    assert count == '1', f'juliacall {version}: exit function found {count} times'


_STOP_WORKER = """
import sys
import time
import proteus.proteus
from proteus.inference import runner
from proteus.utils import julia_env

class StubProteus:
    def __init__(self, config_path):
        self.config_path = config_path

    def start(self, offline):
        open(self.config_path, 'a').write('ran\\n')
        if self.config_path.endswith('a.toml'):
            julia_env.STOP_SIGNAL = 15

proteus.proteus.Proteus = StubProteus
runner.serve(int(sys.argv[1]), int(sys.argv[2]))
"""


def test_a_stopped_worker_fails_its_own_job_and_the_next_gets_a_new_worker(
    monkeypatch, tmp_path
):
    """A serve worker whose job recorded a stop ends without a reply, so the parent books
    that job as crashed with 143 and runs the next job in a new worker, not in the one that
    is ending."""
    from proteus.inference.runner import _CRASHED, ProteusRunner

    script = tmp_path / 'worker.py'
    script.write_text(_STOP_WORKER)
    for key in _STRIPPED:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('PYTHONPATH', _env('JULIA_NUM_THREADS')['PYTHONPATH'])
    runner = ProteusRunner(tmp_path / 'console.log', command=[sys.executable, str(script)])
    try:
        first = runner.run(tmp_path / 'a.toml', timeout=100)
        second = runner.run(tmp_path / 'b.toml', timeout=100)
    except BrokenPipeError:
        pytest.fail('the parent wrote the next job into the worker that is ending')
    finally:
        try:
            runner.stop()
        except BrokenPipeError:
            pass
    assert first == (_CRASHED, 128 + signal.SIGTERM)
    assert second is None
    assert (tmp_path / 'b.toml').read_text() == 'ran\n'


_ATEXIT_RUN = """
import os
from juliacall import Main
from proteus.utils.julia_env import _run_julia_atexit_hooks

Main.seval('Base.atexit(() -> write(ENV["HOOK"], "ran"))')
Main.seval('print(stdout, "julia-out"); print(stderr, "julia-err")')
_run_julia_atexit_hooks()
print('hook', os.path.exists(os.environ['HOOK']), flush=True)
os._exit(0)
"""


def test_the_run_of_the_julia_atexit_hooks_runs_them_and_flushes(tmp_path):
    """A direct call runs a Julia atexit hook and flushes Julia's stdout and stderr: the
    child then leaves with os._exit, which runs no further exit step."""
    env = _env('PYTHON_JULIACALL_THREADS') | {'HOOK': str(tmp_path / 'hook')}
    res = _run([sys.executable, '-c', _ATEXIT_RUN], env)
    assert res.returncode == 0, res.stderr[-2000:]
    assert (tmp_path / 'hook').read_text() == 'ran'
    assert res.stdout.index('julia-out') < res.stdout.index('hook True')
    assert 'julia-err' in res.stderr


_CLOSED_PIPE_RUN = """
import os, sys, time
import proteus
from juliacall import Main

Main.seval('print(stdout, "julia-out"); print(stderr, "julia-err-tail")')
print('ready', file=sys.stderr, flush=True)
while not os.path.exists(sys.argv[1]):
    time.sleep(0.05)
"""


def test_a_closed_stdout_at_exit_still_flushes_julia_stderr(tmp_path):
    """With 2 Julia threads, a stdout pipe that its reader closed before the exit makes the
    flush of Julia's stdout fail at exit; the flush of Julia's stderr still runs and the
    exit of PROTEUS prints no traceback."""
    err, go = tmp_path / 'stderr.txt', tmp_path / 'go'
    with err.open('w') as stderr:
        proc = subprocess.Popen(
            [sys.executable, '-c', _CLOSED_PIPE_RUN, str(go)],
            env=_env('PYTHON_JULIACALL_THREADS'),
            stdout=subprocess.PIPE,
            stderr=stderr,
        )
        try:
            for _ in range(1000):
                if 'ready' in err.read_text() or proc.poll() is not None:
                    break
                time.sleep(0.1)
            proc.stdout.close()
            go.touch()
            proc.wait(timeout=100)
        finally:
            proc.kill()
    text = err.read_text()
    assert 'julia-err-tail' in text
    assert '_run_julia_atexit_hooks' not in text, text[-2000:]


_END_RUN = """
import atexit, os, sys
log = os.open(os.environ['LOG'], os.O_WRONLY | os.O_CREAT | os.O_APPEND)
atexit.register(os.write, log, b'early;')
hooks = (sys.excepthook, sys.exit, atexit.register)
import proteus  # noqa: E402

class Teardown:
    def __del__(self, write=os.write, log=log):
        write(log, b'teardown;')

KEEP = Teardown()
atexit.register(os.write, log, b'late;')
os.write(log, b'same;' if hooks == (sys.excepthook, sys.exit, atexit.register) else b'')
{end}
"""

_PYTEST_END = (
    'import runpy\n'
    'sys.argv = ["pytest", "-q", "-p", "no:cacheprovider", os.environ["FAILING"]]\n'
    'runpy.run_module("pytest", run_name="__main__")'
)

_ENDS = {
    'success': ('pass', 0),
    'exception': ('raise ValueError("x")', 1),
    'exception_own_hook': ('sys.excepthook = lambda *a: None\nraise ValueError("x")', 1),
    'sys_exit': ('sys.exit(7)', 7),
    'raise_system_exit': ('raise SystemExit(5)', 5),
    'builtin_exit': ('exit(3)', 3),
    'caught_sys_exit': ('try:\n    sys.exit(3)\nexcept SystemExit:\n    pass', 0),
    'keyboard_interrupt': ('raise KeyboardInterrupt', None),
    'sys_exit_300': ('sys.exit(300)', 300 % 256),
    'sys_exit_text': ('sys.exit("bye")', 1),
    'pytest_failure': (_PYTEST_END, 1),
    'cli_usage_error': ('from proteus.cli import cli\ncli(["no-such-command"])', 2),
}


@pytest.mark.parametrize('end', _ENDS)
@pytest.mark.parametrize('threads', ['1', '2'])
def test_the_exit_keeps_the_exit_code_and_the_python_teardown(tmp_path, end, threads):
    """A script that uses PROTEUS leaves with the exit code that Python sets, with 1 and with
    2 Julia threads: 0, 1 for an exception, the code of SystemExit however it is raised,
    and for KeyboardInterrupt the code of plain Python started the same way (SIGINT, or 130
    when the parent blocks SIGINT). PROTEUS changes no Python exit hook; every atexit
    callback runs once and the teardown of the modules runs."""
    body, code = _ENDS[end]
    script = tmp_path / 'script.py'
    script.write_text(_END_RUN.format(end=body))
    failing = tmp_path / 'failing' / 'test_failing.py'
    failing.parent.mkdir()
    failing.write_text('def test_failing():\n    assert 1 == 2\n')
    log = tmp_path / 'log'
    env = _env('PYTHON_JULIACALL_THREADS') | {
        'PYTHON_JULIACALL_THREADS': threads,
        'LOG': str(log),
        'FAILING': str(failing),
        'PYTEST_DISABLE_PLUGIN_AUTOLOAD': '1',
    }
    if code is None:
        plain = [sys.executable, '-c', 'raise KeyboardInterrupt']
        code = subprocess.run(plain, env=env, capture_output=True, timeout=100).returncode
        assert code in (-signal.SIGINT, 128 + signal.SIGINT)
    res = _run([sys.executable, str(script)], env)
    assert res.returncode == code, res.stderr[-2000:]
    assert log.read_text() == 'same;late;early;teardown;'


_BUSY_RUN = """
import time
import proteus
from juliacall import Main
from proteus.utils.julia_env import JULIA_EXIT_NOTE

print(JULIA_EXIT_NOTE, flush=True)
Main.seval(
    'for k in 1:3; Threads.@spawn while true; '
    'f = eval(Expr(:->, :x, Expr(:call, :+, :x, rand(1:10^9)))); '
    'Base.invokelatest(f, 1); end; end'
)
time.sleep(0.3)
KEEP = [Main.seval('Ref(1)') for _ in range(200)]
"""


@pytest.mark.timeout(400)
@pytest.mark.skipif(sys.platform != 'linux', reason='on_exit of glibc ends the process')
def test_julia_tasks_that_still_run_at_exit_end_the_process_with_0_on_linux():
    """With 4 Julia threads, 3 Julia tasks that compile code until the process ends do not
    crash the exit on Linux: glibc ends the process with its exit code right after the
    Python teardown, as the log line says. Without that end, most such exits crash in the
    C library exit."""
    env = _env('PYTHON_JULIACALL_THREADS') | {'PYTHON_JULIACALL_THREADS': '4'}
    for _ in range(3):
        res = _run([sys.executable, '-c', _BUSY_RUN], env, timeout=120)
        assert res.returncode == 0, res.stderr[-2000:]
        assert '_exit after the Python shutdown' in res.stdout


_CONSOLE = Path(sys.executable).with_name('proteus')


@pytest.mark.parametrize(
    'case, code',
    [('doctor_fails', 1), ('start_fails', 1), ('start_succeeds', 0)],
)
def test_the_proteus_console_script_keeps_its_exit_code_with_2_threads(tmp_path, case, code):
    """With 2 Julia threads the installed console script exits 1 when a command raises
    SystemExit(1) (doctor without RAD_DIR), 1 when the run fails and 0 after a run."""
    cfg = tmp_path / 'run.toml'
    stop = 'minimum = 9\n maximum = 3' if case == 'start_fails' else 'minimum = 1\n maximum = 3'
    text = Path(_SRC).parent.joinpath('input', 'dummy.toml').read_text()
    cfg.write_text(f'{text}\n[params.stop.iters]\n enabled = true\n {stop}\n')
    env = _env('PYTHON_JULIACALL_THREADS') | {'PROTEUS_OUTPUT_PATH': str(tmp_path / 'out')}
    if case == 'doctor_fails':
        env.pop('RAD_DIR', None)
    args = ['doctor'] if case == 'doctor_fails' else ['start', '--offline', '-c', str(cfg)]
    res = _run([str(_CONSOLE), *args], env, timeout=110)
    assert res.returncode == code, (res.stdout + res.stderr)[-2000:]
    if case == 'doctor_fails':
        assert 'RAD_DIR: not set' in res.stdout


_FORTRAN = """subroutine w() bind(C, name="w")
  open(unit=11, file="fort-unit.txt")
  write(11, *) "fortran-unit-tail"
  write(6, *) "fortran-stdout-tail"
end subroutine
"""

_NATIVE_WRITES = """
import ctypes, os, sys
libc = ctypes.CDLL(None)
libc.fopen.restype = ctypes.c_void_p
libc.fprintf(ctypes.c_void_p(libc.fopen(b'c-file.txt', b'w')), b'c-file-tail')
ctypes.CDLL(sys.argv[1]).w()
"""

_NATIVE_FLUSH_RUN = """
from proteus.utils import julia_env as je
maps = '/proc/self/maps'
if sys.platform == 'darwin':
    libc._dyld_get_image_name.restype = ctypes.c_char_p
    maps = 'maps.txt'
    with open(maps, 'w') as out:
        for i in range(libc._dyld_image_count()):
            out.write('0-0 r-xp 0 0:0 0 ' + libc._dyld_get_image_name(i).decode() + '\\n')
if sys.argv[2] == 'flush':
    je._flush_c_and_fortran_output(maps)
os._exit(0)
"""


@pytest.fixture(scope='module')
def fortran_lib(tmp_path_factory):
    """A shared library whose routine ``w`` writes Fortran unit 11 and unit 6 without a
    flush."""
    if shutil.which('gfortran') is None:
        pytest.skip('needs gfortran')
    folder = tmp_path_factory.mktemp('fortran')
    (folder / 'w.f90').write_text(_FORTRAN)
    lib = folder / 'libw.so'
    subprocess.run(
        ['gfortran', '-shared', '-fPIC', '-o', str(lib), 'w.f90'], cwd=folder, check=True
    )
    return lib


def _native_outputs(folder):
    def read(name):
        path = folder / name
        return path.read_text().strip() if path.exists() else ''

    return {
        'c_file': read('c-file.txt'),
        'fortran_unit': read('fort-unit.txt'),
        'fortran_stdout': 'fortran-stdout-tail' in read('stdout.txt'),
    }


def _native_run(folder, script, *args):
    folder.mkdir()
    with (folder / 'stdout.txt').open('w') as out:
        res = subprocess.run(
            [sys.executable, '-c', script, *args],
            env=_env('PYTHON_JULIACALL_THREADS'),
            cwd=folder,
            stdout=out,
            stderr=subprocess.PIPE,
            text=True,
            timeout=100,
        )
    assert res.returncode == 0, res.stderr[-2000:]
    return _native_outputs(folder)


@pytest.mark.parametrize('mode', ['flush', 'none'])
def test_the_native_flush_writes_c_and_fortran_buffers_before_a_bare_exit(
    tmp_path, fortran_lib, mode
):
    """Unflushed data of a C FILE, of a Fortran file unit and of Fortran unit 6 to a file
    reach their files when the flush runs before ``os._exit``; without it all 3 are lost,
    which shows that the check can tell them apart."""
    out = _native_run(
        tmp_path / mode, _NATIVE_WRITES + _NATIVE_FLUSH_RUN, str(fortran_lib), mode
    )
    kept = mode == 'flush'
    assert out['c_file'] == ('c-file-tail' if kept else '')
    assert out['fortran_unit'] == ('fortran-unit-tail' if kept else '')
    assert out['fortran_stdout'] is kept


@pytest.mark.skipif(sys.platform != 'linux', reason='on_exit of glibc ends the process')
def test_c_and_fortran_buffers_survive_the_exit_with_2_julia_threads_on_linux(
    tmp_path, fortran_lib
):
    """With 2 Julia threads the process ends by ``_exit`` after the Python shutdown; the
    unflushed data of a C FILE, of a Fortran file unit and of Fortran unit 6 to a file
    still reach their files."""
    script = 'import proteus\n' + _NATIVE_WRITES
    out = _native_run(tmp_path / 'exit', script, str(fortran_lib))
    assert out['c_file'] == 'c-file-tail'
    assert out['fortran_unit'] == 'fortran-unit-tail'
    assert out['fortran_stdout'] is True
