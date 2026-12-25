"""
Unit tests for the PROTEUS process that inference workers reuse.

Covers the contract of `proteus.inference.runner`: one process serving many
evaluations, the reason and exit code reported for a run that overran, for one
whose process died without replying, for one whose request pipe broke and for
one that raised, replacement after `max_jobs` and of a process that died while
idle, the console file a process shares across its simulations, the streams
that `stop` closes when the reap or a close fails, and an import path that
leaves out the working directory.

References:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import errno
import json
import logging
import os
import select
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from unittest import mock

import pytest

from proteus.inference.runner import ProteusRunner, handle_job, serve
from proteus.proteus import _status_on_exit
from proteus.utils.helper import ReadStatus, UpdateStatusfile

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# Loop body recording the serving process, then answering.
_RECORD_PID = """
open(job['config'], 'a').write(str(os.getpid()) + '\\n')
reply.write(json.dumps({'error': None}) + '\\n')
reply.flush()
"""

# Loop body naming the run on the console, then answering.
_ECHO = """
print('ran ' + job['config'], flush=True)
reply.write(json.dumps({'error': None}) + '\\n')
reply.flush()
"""


def _stub_child(tmp_path, body: str) -> list[str]:
    """Command for a stand-in child speaking the runner protocol.

    The real child imports PROTEUS and Julia, far beyond a unit test's budget,
    so a small script answers on the same pipes instead. `body` runs once per
    request, with `job`, `reply` and `os` in scope.
    """
    lines = [
        'import json, os, sys, time',
        'requests = os.fdopen(int(sys.argv[1]), "r")',
        'reply = os.fdopen(int(sys.argv[2]), "w")',
        'for line in requests:',
        '    job = json.loads(line)',
    ]
    lines += ['    ' + line for line in textwrap.dedent(body).strip('\n').splitlines()]

    script = tmp_path / 'stub_child.py'
    script.write_text('\n'.join(lines) + '\n')
    return [sys.executable, str(script)]


def _reply(payload: str = 'None') -> str:
    """Loop body that answers one request and keeps the process alive."""
    return f"reply.write(json.dumps({{'error': {payload}}}) + '\\n')\nreply.flush()"


@pytest.fixture
def runner_factory(tmp_path):
    """Build runners against a stub child, and stop them when the test ends."""
    started = []

    def build(body: str, max_jobs: int = 0) -> ProteusRunner:
        runner = ProteusRunner(
            tmp_path / 'runner_console.log', max_jobs, _stub_child(tmp_path, body)
        )
        started.append(runner)
        return runner

    yield build
    for runner in started:
        runner.stop()


def test_one_process_serves_every_evaluation(runner_factory, tmp_path):
    """Consecutive evaluations reach the same process, so the Julia environment
    is loaded once rather than once per sample.
    """
    pidfile = tmp_path / 'pids.txt'
    runner = runner_factory(_RECORD_PID)

    for _ in range(3):
        assert runner.run(pidfile, timeout=20) is None

    pids = pidfile.read_text().split()
    assert len(pids) == 3
    # Discrimination: one process per evaluation would write three distinct
    # pids, which is exactly the cost this module exists to remove.
    assert len(set(pids)) == 1
    assert pids[0] == str(runner._proc.pid)
    assert runner._proc.poll() is None


def test_overrunning_simulation_is_killed_and_reported(runner_factory, tmp_path):
    """A run past its timeout cannot be interrupted, so the process is killed
    and the sample scored as failed.
    """
    runner = runner_factory('time.sleep(60)')
    started = time.perf_counter()
    reason, exit_code = runner.run(tmp_path / 'in.toml', timeout=0.5)
    elapsed = time.perf_counter() - started

    assert reason == 'exceeded the 0.5 s timeout'
    # No exit code: stopped rather than ended on its own.
    assert exit_code is None
    # Discrimination: waiting out the child's 60 s sleep, or failing to kill
    # it, would both take far longer than this bound.
    assert elapsed < 20
    assert runner._proc is None


def test_child_that_dies_without_replying_reports_its_exit_code(runner_factory, tmp_path):
    """A crash closes the pipe instead of answering; the exit code is carried
    through, and the next evaluation starts a fresh process.
    """
    runner = runner_factory('sys.exit(7)')
    cfg = tmp_path / 'in.toml'
    reason, exit_code = runner.run(cfg, timeout=20)

    assert reason == 'the simulator exited with an error'
    # Discrimination: hard-coding 0 or 1, or reporting None as the timeout
    # path does, would all fail here.
    assert exit_code == 7
    # A dead process does not wedge the worker for the rest of the study.
    assert runner.run(cfg, timeout=20)[1] == 7


def test_process_survives_a_simulation_that_raised(runner_factory, tmp_path):
    """A parameter combination the simulator cannot integrate is expected, so
    the process is kept and the next evaluation reuses it.
    """
    runner = runner_factory(
        """
        failed = getattr(sys.modules[__name__], 'failed', False)
        payload = None if failed else 'RuntimeError: boom'
        setattr(sys.modules[__name__], 'failed', True)
        reply.write(json.dumps({'error': payload}) + '\\n')
        reply.flush()
        """
    )
    cfg = tmp_path / 'in.toml'

    first = runner.run(cfg, timeout=20)
    pid_after_failure = runner._proc.pid
    second = runner.run(cfg, timeout=20)

    # Exit code 1, as the same failure gives as a one-shot child.
    assert first == ('the simulator exited with an error', 1)
    assert second is None
    # Discrimination: tearing the process down on a failed sample would give a
    # different pid here, and would pay the Julia load again.
    assert runner._proc.pid == pid_after_failure


def test_process_is_replaced_after_max_jobs(runner_factory, tmp_path):
    """`max_jobs` bounds how long one process is kept, guarding against state
    or memory accumulating across a long study.
    """
    runner = runner_factory(_reply(), max_jobs=2)
    cfg = tmp_path / 'in.toml'

    runner.run(cfg, timeout=20)
    first_pid = runner._proc.pid
    runner.run(cfg, timeout=20)
    # The second run reaches the limit, so it is stopped on the way out.
    assert runner._proc is None

    runner.run(cfg, timeout=20)
    assert runner._proc is not None
    # Discrimination: recycling after one or three jobs would put the boundary
    # elsewhere, and `first_pid` would be reused here.
    assert runner._proc.pid != first_pid


@pytest.mark.parametrize('parent_closes', [True, False], ids=['parent_end', 'child_end'])
def test_a_broken_request_pipe_is_reported_as_a_crash(runner_factory, tmp_path, parent_closes):
    """A live process whose request pipe is closed at either end fails the sample
    instead of raising out of the worker, the process is killed, its streams are
    closed, and the next evaluation starts a fresh process.

    child_end guards the fix: the child closed its end, so writing the request
    raises BrokenPipeError in the parent. parent_end, with the parent's own end
    closed, is a regression guard of the crash report.
    """
    # The child closes its end and sleeps, so the next run finds it alive with a dead pipe.
    runner = runner_factory(
        _reply() + "\nrequests.close()\nprint('closed', flush=True)\ntime.sleep(60)"
    )
    cfg = tmp_path / 'in.toml'
    assert runner.run(cfg, timeout=20) is None
    first_pid = runner._proc.pid
    console = tmp_path / 'runner_console.log'
    deadline = time.monotonic() + 10
    while 'closed' not in console.read_text() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert 'closed' in console.read_text()
    assert runner._proc.poll() is None
    proc = runner._proc
    streams = [runner._requests, runner._replies, runner._out]
    if parent_closes:
        runner._requests.close()

    assert runner.run(cfg, timeout=20) == ('the simulator exited with an error', None)
    assert runner._proc is None
    assert proc.poll() is not None
    assert all(stream.closed for stream in streams)
    assert runner.run(cfg, timeout=20) is None
    assert runner._proc.pid != first_pid


def test_a_process_that_died_between_evaluations_is_replaced(runner_factory, tmp_path):
    """A process that died while idle is replaced at the next evaluation, which runs
    normally instead of reporting a crash. A regression guard of the liveness check
    before a request.
    """
    runner = runner_factory(_reply())
    cfg = tmp_path / 'in.toml'
    assert runner.run(cfg, timeout=20) is None
    first = runner._proc
    first.kill()
    first.wait(timeout=10)

    assert runner.run(cfg, timeout=20) is None
    assert runner._proc.pid != first.pid


def test_stop_closes_the_streams_and_kills_the_process_when_reaping_fails(
    runner_factory, tmp_path, monkeypatch
):
    """When the reap raises, stop() still kills the process, closes the streams and
    clears the state before the error leaves it."""
    runner = runner_factory(_reply())
    assert runner.run(tmp_path / 'in.toml', timeout=20) is None
    proc = runner._proc
    streams = [runner._requests, runner._replies, runner._out]

    monkeypatch.setattr(runner, '_reap', mock.Mock(side_effect=RuntimeError('reap failed')))
    with pytest.raises(RuntimeError, match='reap failed'):
        runner.stop()
    assert (runner._proc, runner._requests, runner._replies, runner._out) == (None,) * 4
    assert all(stream.closed for stream in streams)
    assert proc.wait(timeout=10) == -signal.SIGKILL


def test_stop_warns_when_the_killed_process_gives_no_exit_code(
    runner_factory, tmp_path, monkeypatch, caplog
):
    """When the reap times out after the kill, stop() logs a warning, closes the
    streams and clears the state."""
    runner = runner_factory(_reply())
    assert runner.run(tmp_path / 'in.toml', timeout=20) is None
    proc = runner._proc
    streams = [runner._requests, runner._replies, runner._out]

    monkeypatch.setattr(runner, '_reap', mock.Mock(return_value=None))
    with caplog.at_level('DEBUG', logger='fwl.proteus.inference.runner'):
        runner.stop()
    assert [(r.levelname, r.getMessage()) for r in caplog.records] == [
        ('WARNING', 'Reused PROTEUS process did not exit after being killed')
    ]
    assert (runner._proc, runner._requests, runner._replies, runner._out) == (None,) * 4
    assert all(stream.closed for stream in streams)
    assert proc.wait(timeout=10) == -signal.SIGKILL


_STREAMS = ['_requests', '_replies', '_out']


class _Interrupt(BaseException):
    """An interruption, such as KeyboardInterrupt, that no cleanup may swallow."""


def _stop_with_failing_close(runner, tmp_path, name, error):
    """Run once, make the close of stream `name` raise `error`, call stop().

    Returns the process, the other streams and what left stop().
    """
    assert runner.run(tmp_path / 'in.toml', timeout=20) is None
    proc, real = runner._proc, getattr(runner, name)
    others = [getattr(runner, n) for n in _STREAMS if n != name]
    setattr(runner, name, mock.Mock(close=mock.Mock(side_effect=error)))
    escaped = []
    try:
        runner.stop()
    except BaseException as err:
        escaped.append(err)
    finally:
        real.close()
    return proc, others, escaped


@pytest.mark.parametrize('name', _STREAMS)
@pytest.mark.parametrize(
    'error',
    [
        BrokenPipeError(errno.EPIPE, 'Broken pipe'),
        OSError(errno.EIO, 'Input/output error'),
        ValueError('close failed'),
    ],
    ids=['broken_pipe', 'other_os_error', 'not_os_error'],
)
def test_stop_logs_a_close_that_fails_and_closes_the_other_streams(
    runner_factory, tmp_path, caplog, name, error
):
    """A failing close leaves no error from stop(); the other streams close and
    the state clears. An OSError of a pipe is logged at debug level, an OSError
    of the console file and any other error as a warning with the error type."""
    with caplog.at_level('DEBUG', logger='fwl.proteus.inference.runner'):
        proc, others, escaped = _stop_with_failing_close(
            runner_factory(_reply()), tmp_path, name, error
        )
    assert escaped == []
    assert all(stream.closed for stream in others)
    assert proc.wait(timeout=10) == -signal.SIGKILL
    quiet = isinstance(error, OSError) and name != '_out'
    assert [r.levelname for r in caplog.records if repr(error) in r.getMessage()] == [
        'DEBUG' if quiet else 'WARNING'
    ]


@pytest.mark.parametrize('name', _STREAMS)
def test_stop_closes_the_other_streams_and_clears_the_state_when_a_close_is_interrupted(
    runner_factory, tmp_path, name
):
    """An interruption during a close leaves stop() only after the other streams
    are closed and the state cleared."""
    runner = runner_factory(_reply())
    proc, others, escaped = _stop_with_failing_close(runner, tmp_path, name, _Interrupt())
    assert [type(err) for err in escaped] == [_Interrupt]
    assert (runner._proc, runner._requests, runner._replies, runner._out) == (None,) * 4
    assert all(stream.closed for stream in others)
    assert proc.wait(timeout=10) == -signal.SIGKILL


def test_stop_skips_a_stream_that_was_never_opened(runner_factory, tmp_path, caplog):
    """A stream left None by a partial start is skipped without a warning."""
    runner = runner_factory(_reply())
    assert runner.run(tmp_path / 'in.toml', timeout=20) is None
    proc, replies, others = runner._proc, runner._replies, [runner._requests, runner._out]
    replies.close()
    runner._replies = None
    with caplog.at_level('DEBUG', logger='fwl.proteus.inference.runner'):
        runner.stop()
    assert (runner._proc, runner._requests, runner._replies, runner._out) == (None,) * 4
    assert all(stream.closed for stream in others)
    assert proc.wait(timeout=10) == -signal.SIGKILL
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


@pytest.mark.parametrize(
    'reply', ['not json', '{}', '[1]'], ids=['not_json', 'no_error_key', 'not_an_object']
)
def test_unreadable_reply_fails_the_sample_not_the_worker(runner_factory, tmp_path, reply):
    """A reply `serve` would never write is reported as a crash and the process
    replaced, rather than raising out of `run_proteus` and ending the worker.
    """
    runner = runner_factory(f'reply.write({reply!r} + "\\n")\nreply.flush()')
    cfg = tmp_path / 'in.toml'

    assert runner.run(cfg, timeout=20) == ('the simulator exited with an error', None)
    assert runner._proc is None
    # Not counted as a finished job, so the max_jobs budget is untouched.
    assert runner._jobs == 0


@pytest.mark.parametrize('max_jobs', [0, -5])
def test_max_jobs_at_or_below_zero_keeps_one_process(runner_factory, tmp_path, max_jobs):
    """Edge case at the boundary: 0 means no limit, and a negative value is
    clamped rather than becoming a truthy limit that recycles every time.
    """
    runner = runner_factory(_reply(), max_jobs=max_jobs)
    cfg = tmp_path / 'in.toml'

    assert runner.max_jobs == 0
    runner.run(cfg, timeout=20)
    first_pid = runner._proc.pid
    runner.run(cfg, timeout=20)

    assert runner._proc is not None
    assert runner._proc.pid == first_pid


def test_stop_is_safe_before_anything_has_run(runner_factory):
    """Edge case on teardown: workers call `close_worker_runner` in a `finally`,
    which can fire before any evaluation started a process.
    """
    runner = runner_factory(_reply())

    assert runner._proc is None
    runner.stop()
    runner.stop()
    assert runner._proc is None


def test_default_command_ignores_packages_in_the_working_directory(tmp_path):
    """From a developer's PROTEUS root, a module clone folder such as ./aragog
    must not shadow the installed package inside the reused process.
    """
    (tmp_path / 'shadow_probe').mkdir()
    (tmp_path / 'shadow_probe' / '__init__.py').write_text('')
    command = ProteusRunner(tmp_path / 'console.log').command
    # Same interpreter and flags, with the module replaced by an import probe.
    flags = command[: command.index('-m')]
    probe = ['-c', 'import shadow_probe']

    shielded = subprocess.run([*flags, *probe], cwd=tmp_path, capture_output=True)
    assert shielded.returncode != 0
    assert b'ModuleNotFoundError' in shielded.stderr
    # Discrimination: without the flag the folder in the working directory is imported.
    exposed = subprocess.run([sys.executable, *probe], cwd=tmp_path, capture_output=True)
    assert exposed.returncode == 0


def test_console_file_collects_every_simulation_across_a_replacement(runner_factory, tmp_path):
    """One console file holds every run, because Julia's output cannot be
    re-pointed between simulations; a process replaced at `max_jobs` appends
    to it rather than starting it afresh.
    """
    runner = runner_factory(_ECHO, max_jobs=1)

    assert runner.run(tmp_path / 'first.toml', timeout=20) is None
    assert runner.run(tmp_path / 'second.toml', timeout=20) is None
    runner.stop()

    console = runner.console.read_text()
    # Discrimination: opening the file for writing would leave only the second run.
    assert 'first.toml' in console
    assert 'second.toml' in console
    assert console.count('ran ') == 2


def test_handle_job_reports_the_exception_type_and_message(capsys):
    """A simulation that raises is described by type and message, and its
    traceback is printed rather than swallowed.
    """

    def explode(config_path):
        raise RuntimeError('mantle did not converge')

    reply = handle_job({'config': 'x.toml'}, explode)
    printed = capsys.readouterr()

    assert reply == {'error': 'RuntimeError: mantle did not converge'}
    assert 'Traceback' in printed.err
    assert 'mantle did not converge' in printed.err
    # The run is named on the console, so a file holding a whole worker's
    # output can still be read one run at a time.
    assert 'x.toml' in printed.out


def test_handle_job_reports_nothing_for_a_simulation_that_finished():
    """The success reply carries an explicit null rather than an absent key, so
    the parent can tell a finished run from a malformed message.
    """
    seen = []

    reply = handle_job({'config': 'x.toml'}, seen.append)

    assert reply == {'error': None}
    assert seen == ['x.toml']
    # The reply travels the pipe, so it has to serialise.
    assert json.loads(json.dumps(reply)) == {'error': None}


def test_serve_answers_each_request_in_order_until_the_pipe_closes(monkeypatch, tmp_path):
    """The real child loop: each request runs one simulation and gets one
    reply, a failed one included, and the loop ends when the parent closes
    the request pipe.
    """
    ran = []

    class _Proteus:
        def __init__(self, config_path):
            self.config_path = config_path

        def start(self, offline):
            ran.append((self.config_path, offline))
            if self.config_path.endswith('bad.toml'):
                raise RuntimeError('solver diverged')

    monkeypatch.setattr('proteus.proteus.Proteus', _Proteus)
    request_r, request_w = os.pipe()
    reply_r, reply_w = os.pipe()
    with os.fdopen(request_w, 'w') as requests:
        for name in ('a.toml', 'bad.toml', 'b.toml'):
            requests.write(json.dumps({'config': str(tmp_path / name)}) + '\n')

    serve(request_r, reply_w)

    with os.fdopen(reply_r) as replies:
        answers = [json.loads(line) for line in replies]
    assert answers == [
        {'error': None},
        {'error': 'RuntimeError: solver diverged'},
        {'error': None},
    ]
    # Every run is offline, as `proteus start --offline` is on the default dispatch.
    assert ran == [(str(tmp_path / n), True) for n in ('a.toml', 'bad.toml', 'b.toml')]


def test_serve_records_status_25_when_sigterm_stops_a_run(monkeypatch, tmp_path):
    """SLURM sends SIGTERM at the time limit. In the reused process it ends the run through
    the status guard of `Proteus.start`, which records status 25, and the process exits
    with code 143; without the handler the run would keep status 1 (running). The stub
    calls the installed handler instead of sending a real SIGTERM, because with
    PYTHON_JULIACALL_HANDLE_SIGNALS=yes (as in CI) Julia takes the signal and ends pytest."""

    class _Proteus:
        def __init__(self, config_path):
            self.directories = {'output': str(tmp_path)}

        @_status_on_exit
        def start(self, offline):
            UpdateStatusfile(self.directories, 1)
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)

    monkeypatch.setattr('proteus.proteus.Proteus', _Proteus)
    monkeypatch.setattr('proteus.utils.julia_env.julia_handles_signals', lambda: False)
    request_r, request_w = os.pipe()
    reply_r, reply_w = os.pipe()
    with os.fdopen(request_w, 'w') as requests:
        requests.write(json.dumps({'config': str(tmp_path / 'a.toml')}) + '\n')

    # Without the handler under test, the stub calls this one and the run keeps status 1.
    signal.signal(signal.SIGTERM, lambda *_: None)
    with pytest.raises(SystemExit) as stopped:
        serve(request_r, reply_w)
    os.close(reply_r)
    assert stopped.value.code == 143
    assert ReadStatus(tmp_path) == 25


def test_serve_records_status_20_when_the_config_does_not_load(tmp_path):
    """A job whose config is refused leaves status 20 in its output folder, as `proteus start`
    does, and the process answers with the reason."""
    config = tmp_path / 'bad.toml'
    config.write_text(f'[params.out]\npath = "{tmp_path / "run"}"\n')  # no config_version
    request_r, request_w = os.pipe()
    reply_r, reply_w = os.pipe()
    with os.fdopen(request_w, 'w') as requests:
        requests.write(json.dumps({'config': str(config)}) + '\n')
    serve(request_r, reply_w)
    with os.fdopen(reply_r) as replies:
        answer = json.loads(replies.read())
    assert 'Invalid configuration' in answer['error']
    assert ReadStatus(tmp_path / 'run') == 20


def _serve_jobs(monkeypatch, tmp_path, start, names, replies=None):
    """Run `serve` over one job per name with `start` as the run; return the folders run.
    ``replies``, when given, receives each reply `serve` wrote, read without waiting."""
    ran = []

    class _Proteus:
        def __init__(self, config_path):
            self.directories = {'output': str(tmp_path / Path(config_path).stem)}

        @_status_on_exit
        def start(self, offline):
            ran.append(self.directories['output'])
            UpdateStatusfile(self.directories, 1)
            start()

    monkeypatch.setattr('proteus.proteus.Proteus', _Proteus)
    monkeypatch.setattr('proteus.utils.julia_env.julia_handles_signals', lambda: False)
    request_r, request_w = os.pipe()
    reply_r, reply_w = os.pipe()
    with os.fdopen(request_w, 'w') as requests:
        for name in names:
            requests.write(json.dumps({'config': str(tmp_path / f'{name}.toml')}) + '\n')
    try:
        serve(request_r, reply_w)
    finally:
        if replies is not None and select.select([reply_r], [], [], 0)[0]:
            replies += [json.loads(r) for r in os.read(reply_r, 65536).decode().splitlines()]
        os.close(reply_r)
    return ran


def test_serve_ends_when_a_solver_drops_the_stop(monkeypatch, tmp_path):
    """CVODE can drop the SystemExit that the SIGTERM handler raises in its callback; the run
    then ends with an error of its own, which `handle_job` would answer. The recorded stop
    ends the worker with 143 after the status 25 write, and no later job runs."""

    def dropped():
        try:
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        except SystemExit:
            pass
        raise RuntimeError('CVODE step failed')

    with pytest.raises(SystemExit) as stopped:
        _serve_jobs(monkeypatch, tmp_path, dropped, ['a', 'b'])
    assert stopped.value.code == 143
    assert ReadStatus(tmp_path / 'a') == 25
    assert not (tmp_path / 'b').exists()


@pytest.mark.usefixtures('signals_unblocked')
def test_a_sigterm_during_an_error_status_write_ends_serve_before_the_next_job(
    monkeypatch, tmp_path
):
    """A SIGTERM while the guard writes 20 for a failed job is recorded, so the worker ends
    with 143 before its reply and before the next job."""
    import proteus.utils.helper as helper

    real = helper.CommentFromStatus

    def comment(code):
        if code == 20:
            signal.raise_signal(signal.SIGTERM)
        return real(code)

    def fails():
        raise RuntimeError('solver failed')

    monkeypatch.setattr(helper, 'CommentFromStatus', comment)
    replies = []
    with pytest.raises(SystemExit) as stop:
        _serve_jobs(monkeypatch, tmp_path, fails, ['a', 'b'], replies)
    assert stop.value.code == 143
    assert replies == []
    assert ReadStatus(tmp_path / 'a') == 20
    assert not (tmp_path / 'b').exists()


@pytest.mark.parametrize('names', [['a'], ['a', 'b']])
def test_serve_ends_after_the_job_that_recorded_a_stop(monkeypatch, tmp_path, names):
    """A job that drops a stop and returns ends the worker with 128 + signal before its reply,
    also as the last job; the next job is left for a new worker."""
    from proteus.utils import julia_env

    def drops_a_stop():
        julia_env.STOP_SIGNAL = signal.SIGTERM

    replies = []
    with pytest.raises(SystemExit) as stop:
        _serve_jobs(monkeypatch, tmp_path, drops_a_stop, names, replies)
    assert stop.value.code == 143
    assert replies == []
    assert (tmp_path / 'a').exists() and not (tmp_path / 'b').exists()


def test_serve_replies_once_per_job_without_a_stop(monkeypatch, tmp_path):
    """Without a stop, `serve` writes one reply per job, so the stop test reads a reply
    pipe that a reply would reach."""
    replies = []
    ran = _serve_jobs(monkeypatch, tmp_path, lambda: None, ['a', 'b'], replies)
    assert ran == [str(tmp_path / 'a'), str(tmp_path / 'b')]
    assert replies == [{'error': None}, {'error': None}]
