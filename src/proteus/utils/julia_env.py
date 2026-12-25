"""Julia thread, signal and exit settings that PROTEUS applies around the import of juliacall.

With more than one Julia thread and Julia's signal handlers off (the juliacall default), a
process can end with SIGBUS (exit code 138 on macOS) in a Julia worker thread at exit.
With the handlers on, Julia takes SIGTERM and SIGINT, so Python never records status 25.
PROTEUS therefore starts Julia with 1 thread unless the user asks for more through juliacall
itself; then it turns the handlers on and writes status 25 from a Julia exit hook.
With more than 1 thread, Julia ends at exit with its atexit hooks only, since its full exit
routine can leave the process waiting forever, and on Linux the process ends right after the
Python shutdown, since Julia tasks that still run can crash the C library exit.
"""

from __future__ import annotations

import atexit
import ctypes
import gc
import os
import signal
import sys
import types
import warnings
from contextlib import contextmanager, suppress

# The line `print_system_configuration` logs when 1 thread runs instead of JULIA_NUM_THREADS
JULIA_THREADS_NOTE = ''
# The line `print_system_configuration` logs for the way Julia ends at exit
JULIA_EXIT_NOTE = ''
# attribute of the juliacall module that holds JULIA_EXIT_NOTE once the exit is replaced
_EXIT_MARK = '_proteus_julia_exit_note'
# 'libc' and the (device, inode) of each libgfortran whose flush is a C exit handler; a
# reload keeps the set, since the handlers stay registered
_NATIVE_FLUSH = globals().get('_NATIVE_FLUSH', set())

_status_hook = None

# The signal number once a Python stop handler (SIGTERM, SIGINT) has run
STOP_SIGNAL = None
_status_output = None
# True while a status write must finish: a stop handler then only records the signal
_writing = False


def _more_than_one(value: str) -> bool:
    """True when a thread setting such as '2', '1,1' or 'auto' asks for more than 1 thread.

    Parameters
    ----------
    value : str
        A value in the form of ``JULIA_NUM_THREADS``: ``N`` or ``N,M`` (M interactive
        threads), where ``N`` and ``M`` can also be ``auto``.

    Returns
    -------
    bool
        False for 1 thread and for a value Julia does not accept (left to Julia to report).
    """
    parts = [p.strip() for p in str(value).split(',')]
    if 'auto' in parts:
        return True
    try:
        counts = [int(p) for p in parts]
    except ValueError:
        return False
    return min(counts) >= 0 and sum(counts) > 1


def set_julia_threads(environ=os.environ, xoptions=None) -> None:
    """Choose the Julia threads and signal handling before juliacall starts Julia.

    A thread count from ``-X juliacall-threads`` or ``PYTHON_JULIACALL_THREADS`` is the
    user's choice and is kept; above 1 thread, ``PYTHON_JULIACALL_HANDLE_SIGNALS`` is set
    to ``yes`` unless already set. Without it, juliacall would take ``JULIA_NUM_THREADS``;
    above 1 thread, ``PYTHON_JULIACALL_THREADS`` is set to 1 instead. ``JULIA_THREADS_NOTE``
    is set whenever 1 thread runs while ``JULIA_NUM_THREADS`` asks for more, also in a
    child process that inherits the setting. Has no effect once juliacall is imported.

    Parameters
    ----------
    environ : MutableMapping[str, str]
        The environment to read and change.
    xoptions : Mapping or None
        The ``-X`` options; ``sys._xoptions`` when None.

    Notes
    -----
    With the Julia handlers on, a SLURM time limit under ``srun`` can leave status 1:
    2 SIGTERMs within a few ms can end the process before the Julia exit hook runs.
    Under ``exec`` in the batch script the process gets 1 SIGTERM and records status 25.
    """
    global JULIA_THREADS_NOTE
    if 'juliacall' in sys.modules:
        return
    xoptions = sys._xoptions if xoptions is None else xoptions
    julia = environ.get('JULIA_NUM_THREADS', '1')
    user = xoptions.get('juliacall-threads', environ.get('PYTHON_JULIACALL_THREADS'))
    if user is None and _more_than_one(julia):
        user = environ['PYTHON_JULIACALL_THREADS'] = '1'
    elif user is not None and _more_than_one(user):
        environ.setdefault('PYTHON_JULIACALL_HANDLE_SIGNALS', 'yes')
    if str(user).strip() == '1' and _more_than_one(julia):
        JULIA_THREADS_NOTE = (
            f'Julia threads     1 (JULIA_NUM_THREADS={julia} not used; '
            'set PYTHON_JULIACALL_THREADS for more)'
        )


def julia_handles_signals() -> bool:
    """True when juliacall started Julia with its signal handlers (``handle_signals = yes``)."""
    import juliacall

    return juliacall.CONFIG.get('opt_handle_signals') == 'yes'


def _juliacall_exit_functions() -> list:
    """The functions ``at_jl_exit`` that juliacall registers with `atexit` at import."""
    return [
        f
        for f in gc.get_objects()
        if type(f) is types.FunctionType
        and f.__module__ == 'juliacall'
        and f.__qualname__ == 'init.<locals>.at_jl_exit'
    ]


def _julia_thread_count() -> int:
    """Number of Julia threads that run tasks: the default and the interactive ones."""
    import juliacall

    return int(
        juliacall.Main.seval('Threads.nthreads(:default) + Threads.nthreads(:interactive)')
    )


def _run_julia_atexit_hooks():
    """Run the Julia atexit hooks, then flush Julia's stdout and stderr each on its own.

    A closed stdout then does not stop the flush of stderr. The main thread then unblocks
    SIGINT, so the SIGINT with which Python ends after a KeyboardInterrupt reaches it and
    ends the process, and not Julia's signal thread, which does not end it.
    """
    import juliacall

    juliacall.Main.seval(
        'Base._atexit(Int32(0)); for io in (stdout, stderr) try flush(io) catch end end'
    )
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})


def _register_native_flush_handlers(maps: str = '/proc/self/maps'):
    """Register ``fcloseall`` and each loaded libgfortran's unit flush as C exit handlers.

    Registered with ``__cxa_atexit`` after the ``on_exit`` handler of
    `_exit_after_python_shutdown`, they run before that ``_exit`` and flush the C streams
    and every unit of each libgfortran (``_gfortran_flush_i4(NULL)``); the Fortran handlers
    come last, so they run first, as in a normal exit. ``fcloseall`` is the C stream
    clean-up that glibc's ``exit`` runs (flush, then unbuffer each stream), so it waits for
    a stream lock only where ``exit`` does. Each libgfortran is opened with
    ``RTLD_NOLOAD | RTLD_NODELETE``: only a copy that is mapped already, kept mapped to the
    end, so a handler never points into an unloaded library. Each copy is registered once,
    by device and inode. A copy that is not loaded or lacks the symbol, and a maps file that
    cannot be read, are skipped and tried again on the next call; a warning names a C stream
    flush that is not registered.

    Parameters
    ----------
    maps : str
        The memory map of the process, in the format of ``/proc/self/maps``.
    """
    fields = []
    with suppress(OSError), open(maps, 'rb') as lines:
        fields = [line.split(maxsplit=5) for line in lines]
    targets = [('libc', None, 'fcloseall')] + [
        ((f[3], f[4]), os.fsdecode(f[5].strip()), '_gfortran_flush_i4')
        for f in fields
        if len(f) == 6 and os.path.basename(f[5].strip()).startswith(b'libgfortran')
    ]
    mode = os.RTLD_NOLOAD | os.RTLD_NODELETE
    for key, path, name in targets:
        if key in _NATIVE_FLUSH:
            continue
        with suppress(Exception):
            libc = ctypes.CDLL(None)
            lib = libc if path is None else ctypes.CDLL(path, mode=mode)
            handler = ctypes.cast(getattr(lib, name), ctypes.c_void_p)
            if libc.__cxa_atexit(handler, None, None) == 0:
                _NATIVE_FLUSH.add(key)
    if 'libc' not in _NATIVE_FLUSH:
        warnings.warn(
            'C and Fortran output can be lost at exit, since the flush of the C streams is '
            'not registered',
            RuntimeWarning,
            stacklevel=2,
        )


def _exit_after_python_shutdown() -> bool:
    """On Linux, end the process with ``_exit`` once Python has shut down.

    glibc ``on_exit`` calls the handler with the exit status of the process, so ``_exit``
    keeps the exit code that Python sets. It runs after the Python teardown and after the C
    exit handlers registered later, and skips those registered earlier and the destructors
    of the shared libraries, steps that Julia tasks still running can crash.

    Returns
    -------
    bool
        True when the handler is registered. False on macOS, and with a C library that has
        no ``on_exit`` (musl), does not register it or fails the call.
    """
    if not sys.platform.startswith('linux'):
        return False
    try:
        libc = ctypes.CDLL(None)
        return libc.on_exit(ctypes.cast(libc._exit, ctypes.c_void_p), None) == 0
    except Exception:
        return False


def exit_with_julia_atexit_hooks_only() -> bool:
    """With more than 1 Julia thread, end Julia at exit with its atexit hooks only.

    juliacall ends Julia with ``jl_atexit_hook``, which runs the atexit hooks and the
    finalizers and then suspends the other Julia threads; a suspended thread can hold a lock
    that Python then waits on forever when it frees a juliacall object. With more than 1
    thread, juliacall's exit function is replaced by `_run_julia_atexit_hooks` (the hook of
    `register_status_hook` among them), and on Linux `_exit_after_python_shutdown` ends the
    process after the Python teardown, with the C and Fortran output flushed by the C exit
    handlers of `_register_native_flush_handlers`. The finalizers of live Julia objects do
    not run, so a Julia file still open at exit, and a Python object that only a Julia
    object holds, lose the data they have not written. Python atexit functions registered
    between the import of juliacall and this call run after the Julia hooks. The replacement
    is marked on the juliacall module, so a second call or a reload of this module keeps it.
    Sets ``JULIA_EXIT_NOTE``. Without a loaded juliacall nothing happens; a failing thread
    query or search keeps juliacall's exit with a warning, so the import does not fail here.

    Returns
    -------
    bool
        True when the exit function is replaced, now or before. False otherwise; a warning
        names the cause when the query fails or, with more than 1 thread, the exit function
        of juliacall is not found exactly once.

    Notes
    -----
    When the lowest juliacall that ``pyproject.toml`` allows contains PythonCall PR 763
    (https://github.com/JuliaPy/PythonCall.jl/pull/763), which ends Julia with
    ``Base._atexit`` in juliacall itself, remove the replacement of juliacall's exit
    function. The ``_exit`` after the Python shutdown on Linux and the native flush handlers
    stay, since PR 763 does not change the C library exit.
    """
    global JULIA_EXIT_NOTE
    juliacall = sys.modules.get('juliacall')
    if juliacall is None:
        return False
    if _EXIT_MARK in vars(juliacall):  # replaced by an earlier call, also before a reload
        JULIA_EXIT_NOTE = vars(juliacall)[_EXIT_MARK]
        return True
    try:
        threads = _julia_thread_count()
        found = _juliacall_exit_functions() if threads > 1 else []
    except Exception as exc:
        JULIA_EXIT_NOTE = 'Julia exit        juliacall jl_atexit_hook (Julia threads: unknown)'
        warnings.warn(
            f'The Julia exit is not changed, since the query of the Julia threads or of the '
            f'exit function of juliacall failed: {exc!r:.200}',
            RuntimeWarning,
            stacklevel=2,
        )
        return False
    if len(found) == 1:
        ends = _exit_after_python_shutdown()
        if ends:  # now for the copies loaded, at exit for those loaded during the run
            _register_native_flush_handlers()
            atexit.register(_register_native_flush_handlers)
        atexit.unregister(found[0])
        atexit.register(_run_julia_atexit_hooks)
        after = ', _exit after the Python shutdown' if ends else ''
        JULIA_EXIT_NOTE = f'Julia exit        Base._atexit{after} (Julia threads: {threads})'
        setattr(juliacall, _EXIT_MARK, JULIA_EXIT_NOTE)
        return True
    JULIA_EXIT_NOTE = f'Julia exit        juliacall jl_atexit_hook (Julia threads: {threads})'
    if threads > 1:
        warnings.warn(
            f'The exit function of juliacall was found {len(found)} times, not once; Julia '
            f'ends through jl_atexit_hook, which can hang at exit with {threads} threads',
            RuntimeWarning,
            stacklevel=2,
        )
    return False


def _record_stop(signum) -> bool:
    """Record the stop, and write status 25 while the run reads as started or running.

    The status is on disk before the handler raises, so a stop whose exception a finalizer
    or a C solver drops, or a SIGKILL that follows it, still leaves status 25. During a
    held status write (`sigterm_held`) only the signal is recorded.

    Returns
    -------
    bool
        True when the handler raises, False during a held status write.
    """
    global STOP_SIGNAL
    from proteus.utils.helper import ReadStatus, UpdateStatusfile

    STOP_SIGNAL = signum
    if _writing:
        return False
    if _status_output is not None and ReadStatus(_status_output) in (0, 1):
        with sigterm_held():
            UpdateStatusfile({'output': _status_output}, 25)
    return True


def _exit_on_sigterm(signum, _frame):
    if _record_stop(signum):
        sys.exit(128 + signum)


def _interrupt(signum, frame):
    if _record_stop(signum):
        signal.default_int_handler(signum, frame)


_HANDLERS = {signal.SIGTERM: _exit_on_sigterm, signal.SIGINT: _interrupt}


def exit_if_stopped() -> None:
    """End the process with 128 + signal when a stop is recorded in ``STOP_SIGNAL``.

    A C solver (CVODE) or a finalizer (a weakref callback, ``__del__``) can drop the
    SystemExit or KeyboardInterrupt that a stop handler raises. The main loop calls this once
    per iteration and after the final snapshots, code that retries or skips a failed step
    calls it first, and so do ``proteus start`` after the run and ``serve`` after each job.
    """
    if STOP_SIGNAL is not None:
        sys.exit(128 + STOP_SIGNAL)


def exit_on_sigterm() -> bool:
    """End the process on SIGTERM (scancel, a SLURM time limit) with SystemExit, so that
    ``Proteus.start`` records status 25.

    The handler, and a SIGINT handler that raises KeyboardInterrupt, record the signal in
    ``STOP_SIGNAL``, so the run reads as stopped also when a C solver (CVODE) turns the
    exception raised in its callback into its own error, or drops it; see `run_was_stopped`
    and `exit_if_stopped`. SIGTERM is unblocked, since a process
    started from one whose Julia handles the signals inherits it blocked. When Julia
    handles the signals, its handler stays: a Python one would also stop the Julia exit hook.

    Returns
    -------
    bool
        True when the Python handler is installed.
    """
    if julia_handles_signals():
        return False
    for signum, handler in _HANDLERS.items():
        signal.signal(signum, handler)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
    return True


def run_was_stopped(exc: BaseException) -> bool:
    """True when ``exc`` ends a run that was stopped, not one that failed.

    A run was stopped when a Python stop handler has run, or when ``exc`` or an exception
    that its cause and context links reach is a KeyboardInterrupt or SystemExit.

    Parameters
    ----------
    exc : BaseException
        The exception that ends the run.

    Returns
    -------
    bool
        True for a stop (status 25), False for an error (status 20).
    """
    todo, seen = [exc], set()
    while todo:
        exc = todo.pop()
        if exc is None or id(exc) in seen:
            continue
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            return True
        seen.add(id(exc))
        todo += [exc.__cause__, exc.__context__]
    return STOP_SIGNAL is not None


@contextmanager
def sigterm_held():
    """Let a status write finish when SIGTERM or SIGINT comes: the Python stop handlers
    only record the signal in ``STOP_SIGNAL`` until the write ends.

    At a SLURM time limit srun and slurmstepd both send SIGTERM, and Ctrl-C can come twice;
    an exception would stop the status write. The caller ends the process afterwards: the
    handler raises after its own write, the status guard calls `exit_if_stopped`.
    """
    global _writing
    before, _writing = _writing, True
    try:
        yield
    finally:
        _writing = before


def register_status_hook(output_dir: str) -> bool:
    """Write status 25 at Julia exit while the run still reads as started or running.

    With ``handle_signals`` on, Julia ends the process on SIGTERM and SIGINT before
    Python can record the stop; a Julia ``atexit`` hook still runs. It writes status 25
    through a temporary file and a rename, so the status file is never absent. One hook
    per process; a later call moves it to the new output folder. The folder is also where
    the Python stop handler writes status 25.

    Parameters
    ----------
    output_dir : str
        Output folder of the run; the hook writes ``<output_dir>/status``.

    Returns
    -------
    bool
        True when the hook is set, False when Julia does not handle the signals.
    """
    global _status_hook, _status_output
    from proteus.utils.helper import CommentFromStatus

    _status_output = os.path.abspath(output_dir)
    if not julia_handles_signals():
        return False
    if _status_hook is None:
        import juliacall

        _status_hook = juliacall.Main.seval("""
            let path = Ref(""), text = Ref("")
                Base.atexit() do
                    s = try parse(Int, readline(path[])) catch; -1 end
                    if s in (0, 1)
                        write(path[] * ".tmp", text[])
                        Base.Filesystem.rename(path[] * ".tmp", path[])
                    end
                end
                (p, t) -> (path[] = p; text[] = t; nothing)
            end""")
    _status_hook(os.path.join(_status_output, 'status'), f'25\n{CommentFromStatus(25)}\n')
    return True
