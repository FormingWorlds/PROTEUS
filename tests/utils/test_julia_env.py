"""Tests of the Julia thread and signal settings that PROTEUS applies before juliacall starts."""

from __future__ import annotations

import os
import signal
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

pytest.importorskip('hypothesis')
from hypothesis import example, given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.utils import julia_env as je  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# Julia 1.12 starts '-t 2' with 2 default threads and 1 interactive thread, '-t 1,1' with 1 and 1
_VALUES = [
    '1',
    '2',
    '1,1',
    '2,0',
    'auto',
    'auto,1',
    '1,auto',
    '0',
    '-1',
    '3,-1',
    'x',
    '',
    ' 2 ',
]
_MANY = {'2', '1,1', '2,0', 'auto', 'auto,1', '1,auto', ' 2 '}


@contextmanager
def _before_juliacall():
    """The state of a process that has not imported juliacall yet."""
    with patch.dict(sys.modules):
        sys.modules.pop('juliacall', None)
        yield


@pytest.mark.parametrize('value', _VALUES)
def test_julia_num_threads_above_one_sets_one_thread(value):
    """JULIA_NUM_THREADS with more than 1 thread (also interactive or auto) sets
    PYTHON_JULIACALL_THREADS to 1 and returns the log line; 1 thread and a value Julia
    refuses leave the environment as it is."""
    env = {'JULIA_NUM_THREADS': value}
    with _before_juliacall(), patch.object(je, 'JULIA_THREADS_NOTE', ''):
        je.set_julia_threads(env, {})
        note = je.JULIA_THREADS_NOTE
    many = value in _MANY
    assert env == (
        {'JULIA_NUM_THREADS': value, 'PYTHON_JULIACALL_THREADS': '1'}
        if many
        else {'JULIA_NUM_THREADS': value}
    )
    assert (f'JULIA_NUM_THREADS={value} not used' in note) is many


_SETTING = st.one_of(st.none(), st.sampled_from(_VALUES), st.text(max_size=5))


@example(julia='4', user='1', signals=None, xthreads=None)
@example(julia='2', user=' 1 ', signals=None, xthreads=None)
@given(
    julia=_SETTING,
    user=_SETTING,
    signals=st.sampled_from([None, 'yes', 'no']),
    xthreads=st.one_of(st.none(), st.sampled_from(['1', '2', 'auto']), st.just(True)),
)
def test_a_user_value_is_never_changed(julia, user, signals, xthreads):
    """Only an unset key is written, so every value the user set wins. A user thread
    count (-X juliacall-threads before PYTHON_JULIACALL_THREADS, as juliacall reads them)
    above 1 sets the signal handlers on; without one, a JULIA_NUM_THREADS above 1 sets 1
    thread and never the signal handlers. The note is logged whenever 1 thread runs while
    JULIA_NUM_THREADS asks for more."""
    keys = ('JULIA_NUM_THREADS', 'PYTHON_JULIACALL_THREADS', 'PYTHON_JULIACALL_HANDLE_SIGNALS')
    env = {k: v for k, v in zip(keys, (julia, user, signals)) if v is not None}
    before = dict(env)
    xoptions = {} if xthreads is None else {'juliacall-threads': xthreads}
    with _before_juliacall(), patch.object(je, 'JULIA_THREADS_NOTE', ''):
        je.set_julia_threads(env, xoptions)
        note = je.JULIA_THREADS_NOTE
    changed = {k for k in env if env.get(k) != before.get(k)}
    assert not changed & set(before)
    asked = xthreads if xthreads is not None else user
    if asked is None:
        many = julia is not None and je._more_than_one(julia)
        assert changed == ({'PYTHON_JULIACALL_THREADS'} if many else set())
        assert not many or env['PYTHON_JULIACALL_THREADS'] == '1'
        assert bool(note) is many
    else:
        sets_signals = signals is None and je._more_than_one(asked)
        assert changed == ({'PYTHON_JULIACALL_HANDLE_SIGNALS'} if sets_signals else set())
        assert env.get('PYTHON_JULIACALL_HANDLE_SIGNALS') == (
            'yes' if sets_signals else signals
        )
        one = str(asked).strip() == '1'
        assert bool(note) is (one and julia is not None and je._more_than_one(julia))


@pytest.mark.parametrize('key', ['JULIA_NUM_THREADS', 'PYTHON_JULIACALL_THREADS'])
def test_no_change_once_juliacall_has_started(monkeypatch, key):
    """After juliacall has started Julia a new setting has no effect, so the environment
    and the log note stay as they are; a note would claim 1 thread while Julia runs more."""
    monkeypatch.setitem(sys.modules, 'juliacall', MagicMock())
    env = {key: '2'}
    with patch.object(je, 'JULIA_THREADS_NOTE', ''):
        je.set_julia_threads(env, {})
        assert je.JULIA_THREADS_NOTE == ''
    assert env == {key: '2'}


def test_an_inherited_single_thread_logs_the_note():
    """A child process (a grid case, the --deterministic re-exec) inherits
    PYTHON_JULIACALL_THREADS=1 from its parent and logs the same note."""
    parent = {'JULIA_NUM_THREADS': '4'}
    with _before_juliacall(), patch.object(je, 'JULIA_THREADS_NOTE', ''):
        je.set_julia_threads(parent, {})
        note = je.JULIA_THREADS_NOTE
        je.JULIA_THREADS_NOTE = ''
        child = dict(parent)
        je.set_julia_threads(child, {})
        assert je.JULIA_THREADS_NOTE == note != ''
    assert child == parent


def test_status_hook_is_not_set_when_python_handles_the_signals(monkeypatch, tmp_path):
    """Without Julia's signal handlers, Python records status 25 itself, so no Julia exit
    hook is set and no Julia code runs."""
    import juliacall

    main = MagicMock()
    monkeypatch.setattr(juliacall, 'Main', main)
    monkeypatch.setattr(je, '_status_hook', None)
    monkeypatch.setattr(je, 'julia_handles_signals', lambda: False)
    assert je.register_status_hook(str(tmp_path)) is False
    main.seval.assert_not_called()
    assert je._status_hook is None


def test_status_hook_is_set_once_and_follows_the_last_run(monkeypatch, tmp_path):
    """With Julia's signal handlers on, the first call sets the Julia exit hook; every call
    points it to the status file of that run, with the text of status 25."""
    import juliacall

    main = MagicMock()
    monkeypatch.setattr(juliacall, 'Main', main)
    monkeypatch.setattr(je, '_status_hook', None)
    monkeypatch.setattr(je, 'julia_handles_signals', lambda: True)
    assert all(je.register_status_hook(str(tmp_path / d)) for d in ('a', 'b'))
    main.seval.assert_called_once()
    text = '25\nError (died, or exit requested by user)\n'
    assert main.seval.return_value.call_args_list == [
        call(str(tmp_path / d / 'status'), text) for d in ('a', 'b')
    ]


@pytest.mark.parametrize('julia', [False, True])
def test_python_sigterm_handler_only_without_the_julia_handlers(monkeypatch, julia):
    """Python takes SIGTERM only when Julia does not: its handler would replace Julia's and
    stop the Julia exit hook. The Python handler records the stop and stays installed, and
    SIGTERM blocked from the parent process is unblocked so that the handler runs."""
    import juliacall

    monkeypatch.setitem(juliacall.CONFIG, 'opt_handle_signals', 'yes' if julia else None)
    saved = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
    try:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        assert je.exit_on_sigterm() is not julia
        handler = signal.getsignal(signal.SIGTERM)
        assert (handler is signal.SIG_DFL) is julia
        blocked = signal.pthread_sigmask(signal.SIG_BLOCK, set())
        assert (signal.SIGTERM in blocked) is julia
        if not julia:
            with pytest.raises(SystemExit) as stop:
                handler(signal.SIGTERM, None)
            assert stop.value.code == 143
            assert je.STOP_SIGNAL == signal.SIGTERM
            assert signal.getsignal(signal.SIGTERM) is handler
            with pytest.raises(KeyboardInterrupt):
                signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            assert je.STOP_SIGNAL == signal.SIGINT
    finally:
        signal.signal(signal.SIGTERM, saved[0])
        signal.signal(signal.SIGINT, saved[1])
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)


@pytest.mark.usefixtures('signals_unblocked')
@pytest.mark.parametrize('signame', ['SIGTERM', 'SIGINT'])
def test_a_stop_in_a_held_status_write_is_recorded_not_raised(monkeypatch, tmp_path, signame):
    """A stop signal while a status write is held records the signal and lets the write
    finish; after the hold, also one that a raise ended, the handler writes 25 and raises."""
    from proteus.utils.helper import ReadStatus, UpdateStatusfile

    signum = getattr(signal, signame)
    signal.signal(signum, je._HANDLERS[signum])
    monkeypatch.setattr(je, '_status_output', str(tmp_path))
    UpdateStatusfile({'output': str(tmp_path)}, 1)
    ends = []
    with pytest.raises(ValueError):
        with je.sigterm_held():
            try:
                signal.raise_signal(signum)
                ends.append('returned')
            except (SystemExit, KeyboardInterrupt):
                ends.append('raised')
            ends.append((je.STOP_SIGNAL, ReadStatus(tmp_path)))
            raise ValueError
    assert ends == ['returned', (signum, 1)]
    with pytest.raises(SystemExit if signum == signal.SIGTERM else KeyboardInterrupt):
        signal.raise_signal(signum)
    assert ReadStatus(tmp_path) == 25


def test_a_status_write_over_files_left_by_a_killed_write(monkeypatch, tmp_path):
    """Temporary files that a killed write left next to the status file, one of them with
    the name the next write takes, do not stop that write."""
    import itertools

    import proteus.utils.helper as helper
    from proteus.utils.helper import ReadStatus, UpdateStatusfile

    UpdateStatusfile({'output': str(tmp_path)}, 1)
    monkeypatch.setattr(helper, '_STATUS_WRITES', itertools.count())
    for name in ('status.tmp', f'status.{os.getpid()}.0.tmp'):
        (tmp_path / name).write_text('9\n')
    errors = []
    try:
        UpdateStatusfile({'output': str(tmp_path)}, 10)
    except OSError as exc:
        errors.append(exc)
    assert errors == []
    assert ReadStatus(tmp_path) == 10
    assert sorted(os.listdir(tmp_path)) == ['status', 'status.tmp']


@pytest.mark.usefixtures('signals_unblocked')
@pytest.mark.parametrize('signame', ['SIGTERM', 'SIGINT'])
@pytest.mark.parametrize('before', [0, 1])
def test_a_stop_inside_a_status_write_leaves_status_25(monkeypatch, tmp_path, before, signame):
    """A stop that comes while the status file is rewritten finds the old status on disk,
    writes 25 over it, and leaves no other file in the run folder."""
    import proteus.utils.helper as helper
    from proteus.utils.helper import ReadStatus, UpdateStatusfile

    signum = getattr(signal, signame)
    signal.signal(signum, je._HANDLERS[signum])
    UpdateStatusfile({'output': str(tmp_path)}, before)
    monkeypatch.setattr(je, '_status_output', str(tmp_path))
    real, calls = helper.CommentFromStatus, []

    def stop_in_write(status):
        calls.append(status)
        if len(calls) == 1:
            signal.raise_signal(signum)
        return real(status)

    monkeypatch.setattr(helper, 'CommentFromStatus', stop_in_write)
    with pytest.raises(SystemExit if signum == signal.SIGTERM else KeyboardInterrupt):
        UpdateStatusfile({'output': str(tmp_path)}, 13)
    assert calls == [13, 25]
    assert ReadStatus(tmp_path) == 25
    assert sorted(os.listdir(tmp_path)) == ['status']


@pytest.mark.usefixtures('signals_unblocked')
@pytest.mark.parametrize('signame', ['SIGTERM', 'SIGINT'])
def test_a_stop_after_the_data_of_a_status_write_leaves_status_25(
    monkeypatch, tmp_path, signame
):
    """A stop after a write has put its data in the file, before the file is closed, writes
    25 through a file of its own: the data of the interrupted write never reaches the
    status file."""
    import proteus.utils.helper as helper
    from proteus.utils.helper import UpdateStatusfile

    signum = getattr(signal, signame)
    signal.signal(signum, je._HANDLERS[signum])
    UpdateStatusfile({'output': str(tmp_path)}, 1)
    monkeypatch.setattr(je, '_status_output', str(tmp_path))
    opened = []

    class SignalAfterWrite:
        def __init__(self, f):
            self.f = f

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.f.close()

        def write(self, text):
            self.f.write(text)
            signal.raise_signal(signum)

    def first_write_signals(path, mode='r'):
        f = open(path, mode)
        if mode != 'w':
            return f
        opened.append(path)
        return SignalAfterWrite(f) if len(opened) == 1 else f

    monkeypatch.setattr(helper, 'open', first_write_signals, raising=False)
    with pytest.raises(SystemExit if signum == signal.SIGTERM else KeyboardInterrupt):
        UpdateStatusfile({'output': str(tmp_path)}, 13)
    assert len(opened) == 2
    assert (tmp_path / 'status').read_text() == '25\nError (died, or exit requested by user)\n'
    assert sorted(os.listdir(tmp_path)) == ['status']


def test_a_status_write_inside_a_status_write_leaves_the_outer_status(monkeypatch, tmp_path):
    """A status write that runs inside another one, with no stop, ends first; the outer write
    then replaces it whole, and no other file is left."""
    import proteus.utils.helper as helper
    from proteus.utils.helper import UpdateStatusfile

    real, calls = helper.CommentFromStatus, []

    def nested(status):
        calls.append(status)
        if len(calls) == 1:
            UpdateStatusfile({'output': str(tmp_path)}, 25)
        return real(status)

    monkeypatch.setattr(helper, 'CommentFromStatus', nested)
    errors = []
    try:
        UpdateStatusfile({'output': str(tmp_path)}, 13)
    except OSError as exc:
        errors.append(exc)
    assert errors == []
    assert calls == [13, 25]
    assert (tmp_path / 'status').read_text() == '13\nCompleted (target time)\n'
    assert sorted(os.listdir(tmp_path)) == ['status']


@pytest.mark.usefixtures('signals_unblocked')
@pytest.mark.parametrize('signame', ['SIGTERM', 'SIGINT'])
def test_a_dropped_stop_inside_a_status_write_leaves_status_25(monkeypatch, tmp_path, signame):
    """A stop whose exception a finalizer drops inside a status write that is not held leaves
    25: the status that write chose before the stop does not replace the 25 of the handler.
    A held write (the error status of the guard) keeps its status."""
    import proteus.utils.helper as helper
    from proteus.utils.helper import ReadStatus, UpdateStatusfile

    signum = getattr(signal, signame)
    signal.signal(signum, je._HANDLERS[signum])
    monkeypatch.setattr(je, '_status_output', str(tmp_path))
    real = helper.CommentFromStatus

    def dropped(status):
        if je.STOP_SIGNAL is None:
            try:
                signal.raise_signal(signum)
            except (SystemExit, KeyboardInterrupt):
                pass
        return real(status)

    for held, final in ((False, 25), (True, 20)):
        monkeypatch.setattr(je, 'STOP_SIGNAL', None)
        monkeypatch.setattr(helper, 'CommentFromStatus', real)
        UpdateStatusfile({'output': str(tmp_path)}, 1)
        monkeypatch.setattr(helper, 'CommentFromStatus', dropped)
        with je.sigterm_held() if held else contextmanager(lambda: (yield))():
            UpdateStatusfile({'output': str(tmp_path)}, 13 if final == 25 else 20)
        assert (je.STOP_SIGNAL, ReadStatus(tmp_path)) == (signum, final)
        assert sorted(os.listdir(tmp_path)) == ['status']


def test_a_stop_is_read_from_the_handler_or_the_exception_chain(monkeypatch):
    """An error is a stop when the SIGTERM handler ran (a solver dropped its SystemExit) or
    when a KeyboardInterrupt or SystemExit is in its cause or context chain."""

    def chained(outer, inner, link='__context__'):
        setattr(outer, link, inner)
        return outer

    assert je.run_was_stopped(KeyboardInterrupt())
    assert je.run_was_stopped(chained(SystemError('callback'), SystemExit(143)))
    assert je.run_was_stopped(chained(RuntimeError('x'), KeyboardInterrupt(), '__cause__'))
    both = chained(
        chained(RuntimeError('y'), ValueError('cause'), '__cause__'), SystemExit(143)
    )
    assert je.run_was_stopped(both)
    assert not je.run_was_stopped(chained(RuntimeError('b'), ValueError('a')))
    loop = chained(ValueError('a'), ValueError('b'), '__cause__')
    loop.__cause__.__cause__ = loop
    assert not je.run_was_stopped(loop)
    monkeypatch.setattr(je, 'STOP_SIGNAL', signal.SIGTERM)
    assert je.run_was_stopped(RuntimeError('solver failed'))


@pytest.mark.parametrize('exit_note', ['Julia exit        Base._atexit (Julia threads: 3)', ''])
@pytest.mark.parametrize(
    'note', ['Julia threads     1 (JULIA_NUM_THREADS=4 not used; ...)', '']
)
def test_system_configuration_logs_the_thread_and_exit_notes(note, exit_note):
    """The lines of `set_julia_threads` and `exit_with_julia_atexit_hooks_only` go into the
    run log with the system configuration; an empty note logs no line."""
    from proteus.utils.coupler import print_system_configuration

    with (
        patch.object(je, 'JULIA_THREADS_NOTE', note),
        patch.object(je, 'JULIA_EXIT_NOTE', exit_note),
        patch('proteus.utils.coupler.log') as log,
        patch('proteus.utils.coupler._get_julia_version', return_value='1.12'),
    ):
        print_system_configuration({'fwl': '/fwl'})
    lines = [c.args[0] for c in log.info.call_args_list]
    assert (note in lines) is bool(note)
    assert (exit_note in lines) is bool(exit_note)
    assert len(lines) == 8 + bool(note) + bool(exit_note)


def _exit_swap(monkeypatch, threads, found, juliacall='loaded', ends=True):
    """Run `exit_with_julia_atexit_hooks_only` with a set thread count, search result,
    juliacall state ('loaded', None in sys.modules, or 'absent') and result of the end by
    ``_exit`` after the Python shutdown, which must come before the flush registration."""
    if juliacall == 'loaded':
        monkeypatch.setitem(sys.modules, 'juliacall', MagicMock())
    elif juliacall is None:
        monkeypatch.setitem(sys.modules, 'juliacall', None)
    else:
        monkeypatch.delitem(sys.modules, 'juliacall', raising=False)
    monkeypatch.setattr(je, 'JULIA_EXIT_NOTE', '')
    monkeypatch.setattr(je, '_julia_thread_count', MagicMock(return_value=threads))
    search = MagicMock(return_value=found)
    monkeypatch.setattr(je, '_juliacall_exit_functions', search)
    flush = MagicMock()

    def end():
        assert not flush.called, 'flush handlers registered before the on_exit _exit'
        return ends

    monkeypatch.setattr(je, '_exit_after_python_shutdown', MagicMock(side_effect=end))
    monkeypatch.setattr(je, '_register_native_flush_handlers', flush)
    with (
        patch.object(je.atexit, 'unregister') as unregister,
        patch.object(je.atexit, 'register') as register,
    ):
        done = je.exit_with_julia_atexit_hooks_only()
    return done, search, unregister, register


@pytest.mark.parametrize('ends', [True, False])
@pytest.mark.parametrize('threads', [2, 3])
def test_more_than_one_julia_thread_replaces_the_exit_function_of_juliacall(
    monkeypatch, threads, ends
):
    """With more than 1 Julia thread, the one exit function of juliacall is unregistered,
    the run of the Julia atexit hooks is registered in its place and the end by ``_exit``
    after the Python shutdown is set where the C library has it, with the C and Fortran
    flush registered now and again after the Julia hooks; the note names both and the
    threads."""
    old = MagicMock()
    done, _, unregister, register = _exit_swap(monkeypatch, threads, [old], ends=ends)
    assert done is True
    unregister.assert_called_once_with(old)
    flush = je._register_native_flush_handlers
    assert register.call_args_list == [call(flush)] * ends + [call(je._run_julia_atexit_hooks)]
    assert flush.call_count == int(ends)
    je._exit_after_python_shutdown.assert_called_once_with()
    after = ', _exit after the Python shutdown' if ends else ''
    assert (
        je.JULIA_EXIT_NOTE
        == f'Julia exit        Base._atexit{after} (Julia threads: {threads})'
    )


def test_one_julia_thread_keeps_the_exit_function_of_juliacall(monkeypatch, recwarn):
    """With 1 Julia thread nothing is searched or replaced and no warning is given."""
    done, search, unregister, register = _exit_swap(monkeypatch, 1, [MagicMock()])
    assert done is False
    search.assert_not_called()
    unregister.assert_not_called()
    register.assert_not_called()
    je._exit_after_python_shutdown.assert_not_called()
    assert not [w for w in recwarn if w.category is RuntimeWarning]
    assert je.JULIA_EXIT_NOTE == 'Julia exit        juliacall jl_atexit_hook (Julia threads: 1)'


@pytest.mark.parametrize('count', [0, 2])
def test_an_exit_function_not_found_once_keeps_juliacall_and_warns(monkeypatch, count):
    """When the search finds the exit function of juliacall 0 or 2 times, nothing is replaced,
    a warning names the count, and the note names juliacall's exit."""
    with pytest.warns(RuntimeWarning, match=f'found {count} times'):
        done, _, unregister, register = _exit_swap(monkeypatch, 3, [MagicMock()] * count)
    assert done is False
    unregister.assert_not_called()
    register.assert_not_called()
    je._exit_after_python_shutdown.assert_not_called()
    assert je.JULIA_EXIT_NOTE == 'Julia exit        juliacall jl_atexit_hook (Julia threads: 3)'


@pytest.mark.parametrize('juliacall', [None, 'absent'])
def test_no_loaded_juliacall_leaves_the_exit_as_it_is(monkeypatch, recwarn, juliacall):
    """A process that imports proteus without juliacall (a stubbed pipeline, as in the config
    migration tool) does not start Julia for the exit swap and logs no exit line."""
    done, search, unregister, register = _exit_swap(monkeypatch, 3, [MagicMock()], juliacall)
    assert done is False
    je._julia_thread_count.assert_not_called()
    search.assert_not_called()
    unregister.assert_not_called()
    register.assert_not_called()
    je._exit_after_python_shutdown.assert_not_called()
    assert je.JULIA_EXIT_NOTE == ''
    assert not [w for w in recwarn if w.category is RuntimeWarning]


def test_the_search_finds_only_the_exit_function_of_juliacall(monkeypatch):
    """The search takes a function by its module and qualified name, and no other object;
    an object whose attribute access would call Julia is never asked for its name. It
    returns every match, so the caller sees 2 functions as 2."""

    def at_jl_exit():
        pass

    def other():
        pass

    at_jl_exit.__module__, at_jl_exit.__qualname__ = 'juliacall', 'init.<locals>.at_jl_exit'
    other.__module__, other.__qualname__ = 'juliacall', 'init.<locals>.other'
    elsewhere = lambda: None  # noqa: E731
    elsewhere.__module__, elsewhere.__qualname__ = 'other', 'init.<locals>.at_jl_exit'

    class Proxy:
        def __getattribute__(self, name):
            raise AssertionError(f'asked for {name}')

    proxy = Proxy()
    monkeypatch.setattr(
        je.gc, 'get_objects', lambda: [other, elsewhere, proxy, at_jl_exit, len]
    )
    assert je._juliacall_exit_functions() == [at_jl_exit]
    twin = types.FunctionType(at_jl_exit.__code__, {}, 'at_jl_exit')
    twin.__module__, twin.__qualname__ = 'juliacall', 'init.<locals>.at_jl_exit'
    monkeypatch.setattr(je.gc, 'get_objects', lambda: [at_jl_exit, proxy, twin])
    assert je._juliacall_exit_functions() == [at_jl_exit, twin]


def test_a_second_call_or_reload_keeps_the_replacement_without_a_warning(monkeypatch, recwarn):
    """A second call, also after a reload of the module that resets its note, reads the
    replacement from the mark on juliacall: it searches and registers nothing, keeps the
    note and gives no warning."""
    done, *_ = _exit_swap(monkeypatch, 3, [MagicMock()])
    note = je.JULIA_EXIT_NOTE
    monkeypatch.setattr(je, 'JULIA_EXIT_NOTE', '')
    search = MagicMock(return_value=[])
    monkeypatch.setattr(je, '_juliacall_exit_functions', search)
    with patch.object(je.atexit, 'register') as register:
        again = je.exit_with_julia_atexit_hooks_only()
    assert done is True
    assert again is True
    search.assert_not_called()
    register.assert_not_called()
    assert je.JULIA_EXIT_NOTE == note
    assert not [w for w in recwarn if w.category is RuntimeWarning]


@pytest.mark.parametrize('name', ['_julia_thread_count', '_juliacall_exit_functions'])
def test_a_failing_julia_query_keeps_juliacall_and_warns(monkeypatch, name):
    """When the thread query or the search raises, import of proteus goes on: juliacall's
    exit stays, a warning names the error, and the note gives no thread count."""
    monkeypatch.setitem(sys.modules, 'juliacall', MagicMock())
    monkeypatch.setattr(je, 'JULIA_EXIT_NOTE', '')
    monkeypatch.setattr(je, '_julia_thread_count', MagicMock(return_value=3))
    monkeypatch.setattr(je, '_juliacall_exit_functions', MagicMock(return_value=[MagicMock()]))
    failing = MagicMock(side_effect=RuntimeError('julia says no'))
    monkeypatch.setattr(je, name, failing)
    with (
        pytest.warns(RuntimeWarning, match='julia says no'),
        patch.object(je.atexit, 'unregister') as unregister,
        patch.object(je.atexit, 'register') as register,
    ):
        done = je.exit_with_julia_atexit_hooks_only()
    assert done is False
    unregister.assert_not_called()
    register.assert_not_called()
    assert (
        je.JULIA_EXIT_NOTE
        == 'Julia exit        juliacall jl_atexit_hook (Julia threads: unknown)'
    )


@pytest.mark.parametrize('stop', [None, signal.SIGTERM, signal.SIGINT])
def test_exit_if_stopped_exits_with_128_plus_the_recorded_signal(monkeypatch, stop):
    """No stop recorded: the call returns. A recorded SIGTERM or SIGINT ends the process with
    143 or 130, the code a shell reports for that signal."""
    monkeypatch.setattr(je, 'STOP_SIGNAL', stop)
    if stop is None:
        assert je.exit_if_stopped() is None
        return
    with pytest.raises(SystemExit) as end:
        je.exit_if_stopped()
    assert end.value.code == {signal.SIGTERM: 143, signal.SIGINT: 130}[stop]


@pytest.mark.parametrize('exc', [KeyboardInterrupt(), SystemExit(2)])
def test_the_status_guard_reraises_an_interrupt_or_exit_unchanged(monkeypatch, tmp_path, exc):
    """A KeyboardInterrupt or SystemExit leaves `Proteus.start` as raised, also while a stop
    is recorded: only an error that hides a dropped stop becomes the exit of that signal."""
    from proteus.proteus import _status_on_exit
    from proteus.utils.helper import ReadStatus, UpdateStatusfile

    class Stub:
        directories = {'output': str(tmp_path)}

        @_status_on_exit
        def start(self):
            UpdateStatusfile(self.directories, 1)
            raise exc

    monkeypatch.setattr(je, 'julia_handles_signals', lambda: False)
    monkeypatch.setattr(je, 'STOP_SIGNAL', signal.SIGTERM)
    with pytest.raises(BaseException) as end:
        Stub().start()
    assert end.value is exc
    assert ReadStatus(tmp_path) == 25


@pytest.mark.parametrize('signame', ['SIGTERM', 'SIGINT'])
@pytest.mark.parametrize('status', [0, 1, 10, 12, 20, 22, 25, None])
def test_a_stop_writes_status_25_only_over_a_started_or_running_run(
    monkeypatch, tmp_path, status, signame
):
    """The stop handlers write 25 when the run reads as started (0) or running (1), keep a
    final or error status and a missing file, and write nothing without a run folder."""
    from proteus.utils.helper import ReadStatus, UpdateStatusfile

    signum = getattr(signal, signame)
    handler = je._HANDLERS[signum]
    run = tmp_path / 'run'
    if status is not None:
        UpdateStatusfile({'output': str(run)}, status)
    for folder in (None, str(run)):
        monkeypatch.setattr(je, '_status_output', folder)
        monkeypatch.setattr(je, 'STOP_SIGNAL', None)
        with pytest.raises(
            SystemExit if signum == signal.SIGTERM else KeyboardInterrupt
        ) as end:
            handler(signum, None)
        assert je.STOP_SIGNAL == signum
        if signum == signal.SIGTERM:
            assert end.value.code == 128 + signum
        if folder is None:
            assert ReadStatus(run) == (-1 if status is None else status)
    assert ReadStatus(run) == (25 if status in (0, 1) else -1 if status is None else status)


def test_a_status_written_after_a_stop_records_the_stop(monkeypatch, tmp_path):
    """Once a stop is recorded, every status write records 25, so a termination check or an
    error site later in the same step cannot hide the stop."""
    from proteus.utils.helper import ReadStatus, UpdateStatusfile

    UpdateStatusfile({'output': str(tmp_path)}, 13)
    assert ReadStatus(tmp_path) == 13
    monkeypatch.setattr(je, 'STOP_SIGNAL', signal.SIGTERM)
    for code in (1, 13, 21):
        UpdateStatusfile({'output': str(tmp_path)}, code)
        assert ReadStatus(tmp_path) == 25


def _libc(monkeypatch, platform, on_exit=0):
    """Set the platform and a C library whose ``on_exit`` returns ``on_exit``; None gives a
    library without it, an exception a library that fails to load."""
    libc = MagicMock(spec=['_exit'] + ([] if on_exit is None else ['on_exit']))
    if on_exit is not None:
        libc.on_exit.return_value = on_exit
    fail = on_exit if isinstance(on_exit, Exception) else None
    cdll = MagicMock(side_effect=fail, return_value=libc)
    monkeypatch.setattr(je.sys, 'platform', platform)
    monkeypatch.setattr(je.ctypes, 'CDLL', cdll)
    monkeypatch.setattr(je.ctypes, 'cast', lambda f, t: ('cast', f, t))
    return libc, cdll


def test_glibc_ends_the_process_with_exit_after_the_python_shutdown(monkeypatch):
    """On Linux the exit handler of the C library is ``_exit`` itself, which on_exit calls
    with the exit status of the process."""
    libc, cdll = _libc(monkeypatch, 'linux')
    assert je._exit_after_python_shutdown() is True
    cdll.assert_called_once_with(None)
    libc.on_exit.assert_called_once_with(('cast', libc._exit, je.ctypes.c_void_p), None)


@pytest.mark.parametrize(
    'platform, on_exit',
    [
        ('darwin', 0),
        ('linux', None),
        ('linux', 1),
        ('linux', OSError()),
        ('linux', TypeError()),
    ],
)
def test_no_on_exit_leaves_the_c_exit_as_it_is(monkeypatch, platform, on_exit):
    """macOS has no on_exit and is not asked; a C library without it (musl), one that does
    not register the handler, or one that fails to load or to call leaves the exit as it is,
    and the import of PROTEUS goes on."""
    libc, cdll = _libc(monkeypatch, platform, on_exit)
    assert je._exit_after_python_shutdown() is False
    if platform == 'darwin':
        cdll.assert_not_called()


def test_the_julia_exit_flushes_stdout_and_stderr_each_on_its_own(monkeypatch):
    """The run of the Julia atexit hooks runs ``Base._atexit`` and then flushes each of
    Julia's stdout and stderr in its own try, so a failing stdout keeps the stderr flush;
    after that, and only then, the calling thread unblocks SIGINT."""
    calls = MagicMock()
    monkeypatch.setitem(sys.modules, 'juliacall', calls.juliacall)
    monkeypatch.setattr(je.signal, 'pthread_sigmask', calls.sigmask)
    je._run_julia_atexit_hooks()
    code = calls.juliacall.Main.seval.call_args.args[0]
    assert code.startswith('Base._atexit(Int32(0));')
    assert 'for io in (stdout, stderr) try flush(io) catch end end' in code
    assert calls.mock_calls == [
        call.juliacall.Main.seval(code),
        call.sigmask(signal.SIG_UNBLOCK, {signal.SIGINT}),
    ]


def _flush_of(lib, path):
    """The flush function that the registration takes from ``lib`` (None when absent)."""
    return getattr(lib, 'fcloseall' if path is None else '_gfortran_flush_i4', None)


def _native_libs(monkeypatch, broken=(), fails=()):
    """The C library and libgfortran copies; a path in ``broken`` is not loaded (OSError)
    and a path ending in ``nosym.so`` has no flush symbol. ``__cxa_atexit`` records the
    handlers in the order of registration, and returns 1 for the handler of a path in
    ``fails`` (None for the C library)."""
    libs, handlers = {}, []

    def cdll(path, mode=None):
        if path in broken:
            raise OSError(path)
        if path is None:
            spec = ['fcloseall', '__cxa_atexit']
        else:
            assert mode == je.os.RTLD_NOLOAD | je.os.RTLD_NODELETE
            spec = [] if path.endswith('nosym.so') else ['_gfortran_flush_i4']
        lib = libs.setdefault(path, MagicMock(spec=spec))
        if path is None:
            lib.__cxa_atexit.side_effect = lambda f, arg, dso: (
                1
                if any(f is _flush_of(libs.get(p), p) for p in fails)
                else handlers.append((f, arg, dso)) or 0
            )
        return lib

    monkeypatch.setattr(je.ctypes, 'CDLL', MagicMock(side_effect=cdll))
    monkeypatch.setattr(je.ctypes, 'cast', lambda f, t: f)
    monkeypatch.setattr(je, '_NATIVE_FLUSH', set())
    return libs, handlers


def _maps(tmp_path, *paths):
    """A maps file with one line per (inode, path[, device]), a path of None giving an
    anonymous map; the device is 08:01 when not given."""
    maps = tmp_path / 'maps'
    lines = [
        b'7f00-7f01 r-xp 0 %s %d' % ((*p[2:], b'08:01')[0], p[0])
        + (b' ' + p[1] if p[1] else b'')
        for p in paths
    ]
    maps.write_bytes(b'\n'.join(lines) + b'\n')
    return str(maps)


def test_the_native_flush_registers_fortran_handlers_after_the_c_flush(monkeypatch, tmp_path):
    """``fcloseall`` and each libgfortran's ``_gfortran_flush_i4`` are the C exit handlers,
    with a NULL argument and a NULL DSO handle; each libgfortran (device and inode) once,
    after ``fcloseall``, so the Fortran units are flushed first, as in a normal exit."""
    libs, handlers = _native_libs(monkeypatch)
    maps = _maps(
        tmp_path,
        (1, b'/usr/lib/libgfortran.so.5'),
        (1, b'/usr/lib/libgfortran.so.5'),
        (2, b'/env/lib/libgfortran.so.5.0.0'),
        (3, b'/usr/lib/libm.so.6'),
        (4, b'/opt/libgfortran-build/libx.so'),
        (0, None),
    )
    je._register_native_flush_handlers(maps)
    assert handlers == [
        (libs[None].fcloseall, None, None),
        (libs['/usr/lib/libgfortran.so.5']._gfortran_flush_i4, None, None),
        (libs['/env/lib/libgfortran.so.5.0.0']._gfortran_flush_i4, None, None),
    ]
    assert sorted(k for k in libs if k) == [
        '/env/lib/libgfortran.so.5.0.0',
        '/usr/lib/libgfortran.so.5',
    ]


def test_a_later_libgfortran_is_registered_once_on_the_next_call(monkeypatch, tmp_path):
    """A second call registers only a libgfortran loaded since the first one."""
    libs, handlers = _native_libs(monkeypatch)
    je._register_native_flush_handlers(_maps(tmp_path, (1, b'/a/libgfortran.so.5')))
    later = _maps(tmp_path, (1, b'/a/libgfortran.so.5'), (2, b'/b/libgfortran.so.5'))
    je._register_native_flush_handlers(later)
    assert je._NATIVE_FLUSH == {'libc', (b'08:01', b'1'), (b'08:01', b'2')}
    assert handlers == [
        (libs[None].fcloseall, None, None),
        (libs['/a/libgfortran.so.5']._gfortran_flush_i4, None, None),
        (libs['/b/libgfortran.so.5']._gfortran_flush_i4, None, None),
    ]


def test_the_native_flush_skips_what_it_cannot_load_or_read(monkeypatch, tmp_path):
    """A libgfortran that is not loaded or has no flush symbol is skipped and the next one
    is still registered; a path that is not UTF-8 is read; without a maps file only the C
    streams are flushed."""
    libs, handlers = _native_libs(monkeypatch, broken={'/a/libgfortran.so'})
    maps = _maps(
        tmp_path,
        (1, b'/a/libgfortran.so'),
        (2, b'/b/libgfortran-nosym.so'),
        (3, b'/c/j\xf6rg/libgfortran.so'),
    )
    je._register_native_flush_handlers(maps)
    path = je.os.fsdecode(b'/c/j\xf6rg/libgfortran.so')
    assert handlers == [
        (libs[None].fcloseall, None, None),
        (libs[path]._gfortran_flush_i4, None, None),
    ]
    libs, handlers = _native_libs(monkeypatch)
    je._register_native_flush_handlers(str(tmp_path / 'absent'))
    assert handlers == [(libs[None].fcloseall, None, None)]


def test_the_native_flush_keys_each_libgfortran_by_device_and_inode(monkeypatch, tmp_path):
    """One inode on 2 devices is 2 copies; 2 paths to one device and inode are 1 copy."""
    libs, handlers = _native_libs(monkeypatch)
    maps = _maps(
        tmp_path,
        (5, b'/a/libgfortran.so.5', b'08:01'),
        (5, b'/b/libgfortran.so.5', b'08:02'),
        (6, b'/c/libgfortran.so.5'),
        (6, b'/d/libgfortran.so.5'),
    )
    je._register_native_flush_handlers(maps)
    assert sorted(k for k in libs if k) == [f'/{x}/libgfortran.so.5' for x in 'abc']
    assert handlers == [(libs[None].fcloseall, None, None)] + [
        (libs[f'/{x}/libgfortran.so.5']._gfortran_flush_i4, None, None) for x in 'abc'
    ]


def test_a_c_library_that_cannot_be_opened_warns_and_a_later_call_registers(
    monkeypatch, tmp_path
):
    """When the C library cannot be opened, nothing is registered, a warning names the
    loss and the import of PROTEUS goes on; a later call registers the handlers."""
    maps = _maps(tmp_path, (1, b'/a/libgfortran.so.5'))
    libs, handlers = _native_libs(monkeypatch, broken={None})
    with pytest.warns(RuntimeWarning, match='C and Fortran output can be lost at exit'):
        je._register_native_flush_handlers(maps)
    assert je._NATIVE_FLUSH == set()
    libs, handlers = _native_libs(monkeypatch)
    je._register_native_flush_handlers(maps)
    assert handlers == [
        (libs[None].fcloseall, None, None),
        (libs['/a/libgfortran.so.5']._gfortran_flush_i4, None, None),
    ]


def test_a_refused_libgfortran_handler_stays_out_and_is_tried_again(
    monkeypatch, tmp_path, recwarn
):
    """A libgfortran whose handler ``__cxa_atexit`` refuses stays out of the set, with no
    warning, and the next call registers it."""
    maps = _maps(tmp_path, (1, b'/a/libgfortran.so.5'))
    _native_libs(monkeypatch, fails={'/a/libgfortran.so.5'})
    je._register_native_flush_handlers(maps)
    assert je._NATIVE_FLUSH == {'libc'}
    assert not [w for w in recwarn if w.category is RuntimeWarning]
    libs, handlers = _native_libs(monkeypatch)
    monkeypatch.setattr(je, '_NATIVE_FLUSH', {'libc'})
    je._register_native_flush_handlers(maps)
    assert handlers == [(libs['/a/libgfortran.so.5']._gfortran_flush_i4, None, None)]


def test_a_refused_c_flush_handler_warns(monkeypatch, tmp_path):
    """When ``__cxa_atexit`` refuses the ``fcloseall`` handler, a warning names the loss; the
    libgfortran handlers are still registered."""
    libs, handlers = _native_libs(monkeypatch, fails={None})
    with pytest.warns(RuntimeWarning, match='C and Fortran output can be lost at exit'):
        je._register_native_flush_handlers(_maps(tmp_path, (1, b'/a/libgfortran.so.5')))
    assert je._NATIVE_FLUSH == {(b'08:01', b'1')}
    assert handlers == [(libs['/a/libgfortran.so.5']._gfortran_flush_i4, None, None)]


def test_a_reload_keeps_the_set_of_registered_native_flush_handlers(monkeypatch, tmp_path):
    """The module source run again in its own namespace, as a reload does, keeps the set, so
    the registration from before a reload adds no handler a second time."""
    libs, handlers = _native_libs(monkeypatch)
    je._register_native_flush_handlers(_maps(tmp_path))
    namespace = dict(vars(je))
    exec(compile(Path(je.__file__).read_text(), je.__file__, 'exec'), namespace)
    namespace['_register_native_flush_handlers'](_maps(tmp_path))
    assert namespace['_NATIVE_FLUSH'] is je._NATIVE_FLUSH
    assert handlers == [(libs[None].fcloseall, None, None)]


def test_the_package_loads_juliacall_through_the_pipeline_module_before_the_exit_swap():
    """The exit swap of the package finds juliacall's exit function only once juliacall is
    loaded, which the module-level import of proteus.proteus does before the swap."""
    import ast

    import proteus

    tree = ast.parse(Path(proteus.__file__).with_name('proteus.py').read_text())
    assert any(isinstance(n, ast.ImportFrom) and n.module == 'juliacall' for n in tree.body)
    body = ast.parse(Path(proteus.__file__).read_text()).body
    pipeline = [
        n.lineno for n in body if isinstance(n, ast.ImportFrom) and n.module == 'proteus'
    ]
    swap = [
        n.lineno
        for n in body
        if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and getattr(n.value.func, 'id', None) == 'exit_with_julia_atexit_hooks_only'
    ]
    assert len(swap) == 1 and pipeline and min(pipeline) < swap[0]
