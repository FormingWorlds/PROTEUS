# Small helper functions that can be used universally
# This file should not depend on too many other files, as this can cause circular import issues
from __future__ import annotations

import contextlib
import functools
import glob
import hashlib
import itertools
import logging
import math
import os
import re
import shutil
import uuid
from pathlib import Path

import numpy as np

from proteus.utils.constants import (
    PALEOS_EOS_PREFIXES,
    PALEOS_REGISTRY_KEYS,
    element_list,
    element_mmw,
)

log = logging.getLogger('fwl.' + __name__)


class MissingDataError(FileNotFoundError):
    """A reference data file or table the run needs is not on disk."""


def _strip_fraction_tokens(component: str) -> str:
    """Strip trailing mass-fraction tokens from an EOS component string.

    Extended mantle EOS strings carry per-component fractions, e.g.
    ``'PALEOS:MgSiO3:0.9800'``; the registry key is the prefix without
    the numeric token. Only finite numbers count as fraction tokens:
    ``'nan'`` and ``'inf'`` parse as floats but are never written by
    the EOS extension, so they stay part of the identifier.
    """
    tokens = component.split(':')
    while tokens:
        try:
            value = float(tokens[-1])
        except ValueError:
            break
        if not math.isfinite(value):
            break
        tokens.pop()
    return ':'.join(tokens)


def eos_components(eos: str) -> list[str]:
    """Registry keys of the components of a ``+``-joined EOS string.

    Parameters
    ----------
    eos : str
        EOS identifier, e.g. ``'PALEOS:MgSiO3:0.9 + PALEOS:H2O:0.1'``.

    Returns
    -------
    list[str]
        One key per component, with spaces and fraction tokens stripped.
    """
    return [k for c in str(eos or '').split('+') if (k := _strip_fraction_tokens(c.strip()))]


def is_mgsio3(component: str) -> bool:
    """Whether an EOS registry key names an MgSiO3 material, e.g. ``'PALEOS:MgSiO3'``."""
    return component.partition(':')[2].startswith('MgSiO3')


def can_be_wet(mantle_eos: str) -> bool:
    """Whether a Zalmoxis mantle can hold dissolved volatiles: 1 component, and it is MgSiO3."""
    components = eos_components(mantle_eos)
    return len(components) == 1 and is_mgsio3(components[0])


def energetics_eos_key(mantle_eos: str) -> str | None:
    """Registry key of the EOS whose melting curves and P-S tables a mantle uses.

    The structure melting curves and the energetics both follow this key, so a
    run has one melting curve.

    Parameters
    ----------
    mantle_eos : str
        Mantle EOS, possibly a ``+``-joined mixture.

    Returns
    -------
    str or None
        The MgSiO3 component. Without one, the MgSiO3 2-phase pair of the PALEOS
        family when a component is a PALEOS registry key (so PALEOS H2O and iron
        mantles use MgSiO3 curves and tables); else the key of a single component,
        or None for a mixture.

    Raises
    ------
    ValueError
        If a mixture has MgSiO3 components with different registry keys.
    """
    components = sorted(set(eos_components(mantle_eos)))
    mgsio3 = [c for c in components if is_mgsio3(c)]
    if len(mgsio3) > 1:
        raise ValueError(
            f'mantle_eos={mantle_eos!r} has MgSiO3 components from different sources '
            f'({", ".join(mgsio3)}); the melting curves and energetics follow one '
            'MgSiO3 component, so keep one of them.'
        )
    if mgsio3:
        return mgsio3[0]
    if any(c in PALEOS_REGISTRY_KEYS for c in components):
        return twophase_registry_key(mantle_eos)
    return components[0] if len(components) == 1 else None


def lowt_extension_unsupported(key: str | None) -> bool:
    """Whether the low-temperature solid extension cannot continue the solid table of ``key``.

    The extension file next to the solid tables continues the 150 points per decade grid of the
    standard PALEOS solid table; the ``-highres`` table in the same folder has 600 points per
    decade, and a PALEOS-API key tabulates its own tables on demand.

    Parameters
    ----------
    key : str or None
        Energetics key of the mantle EOS (:func:`energetics_eos_key`).

    Returns
    -------
    bool
        True for a PALEOS-API or ``-highres`` key.
    """
    return bool(key) and (key.startswith('PALEOS-API') or key.endswith('-highres'))


def generates_paleos_tables(interior_struct) -> bool:
    """Return whether Zalmoxis generates a PALEOS table set for this structure.

    Under the Zalmoxis structure, a mantle EOS gets one when its energetics key
    (:func:`energetics_eos_key`) is a PALEOS key of the Zalmoxis material
    registry. SPIDER, Aragog and the table fetch then use the PALEOS-derived
    curves instead of interior_struct.melting_dir. The table files are not checked.
    The dummy structure builds the same P-S set for a PALEOS mantle EOS, but Aragog
    still requires melting_dir there, so it is not covered here.

    Parameters
    ----------
    interior_struct : Struct
        The interior_struct section of the configuration.

    Returns
    -------
    bool
        True for module 'zalmoxis' with a PALEOS energetics key.
    """
    if getattr(interior_struct, 'module', None) != 'zalmoxis':
        return False
    mantle = getattr(getattr(interior_struct, 'zalmoxis', None), 'mantle_eos', None)
    return energetics_eos_key(mantle or '') in PALEOS_REGISTRY_KEYS


def twophase_registry_key(mantle_eos: str) -> str:
    """Return the 2-phase MgSiO3 registry key matching a mantle EOS name.

    Parameters
    ----------
    mantle_eos : str
        Configured mantle EOS name.

    Returns
    -------
    str
        ``'PALEOS-API-2phase:MgSiO3'`` when a component is of the PALEOS-API
        family, ``'PALEOS-2phase:MgSiO3-highres'`` when a component is the
        high-resolution shipped key, and ``'PALEOS-2phase:MgSiO3'`` otherwise.
        A PALEOS MgSiO3 component, when present, alone sets the family.
    """
    components = eos_components(mantle_eos)
    mgsio3 = [c for c in components if c.startswith(PALEOS_EOS_PREFIXES) and is_mgsio3(c)]
    components = mgsio3 or components
    if any(c.startswith(('PALEOS-API:', 'PALEOS-API-2phase:')) for c in components):
        return 'PALEOS-API-2phase:MgSiO3'
    if 'PALEOS-2phase:MgSiO3-highres' in components:
        return 'PALEOS-2phase:MgSiO3-highres'
    return 'PALEOS-2phase:MgSiO3'


def paleos_companion_keys(mantle_eos: str) -> list[str]:
    """Registry key of the table pair a PALEOS mantle reads besides its own tables.

    A mantle EOS with any PALEOS component also reads the MgSiO3 2-phase
    pair of its family (P-S tables, Aragog tables, the liquidus_super anchor).

    Parameters
    ----------
    mantle_eos : str
        Configured mantle EOS, possibly a ``+``-joined mixture.

    Returns
    -------
    list[str]
        The 2-phase pair key, or an empty list for a mantle without a PALEOS component.
    """
    if not any(c.startswith(PALEOS_EOS_PREFIXES) for c in eos_components(mantle_eos)):
        return []
    return [twophase_registry_key(mantle_eos)]


def resolve_fwl_data_dir() -> Path:
    """Return the FWL_DATA directory.

    The single source of truth for the FWL data location: the ``FWL_DATA``
    environment variable when set, otherwise a repo-local default
    (``FWL_DATA`` alongside the proteus package source). Both the CLI and
    ``utils.data`` resolve through this so the two cannot diverge.

    Returns
    -------
    Path
        Directory where FWL reference data is stored.
    """
    env = os.environ.get('FWL_DATA')
    if env:
        # expanduser matches how fwl-io resolves the same variable. Without it
        # a value carrying a literal '~' becomes a directory of that name below
        # the working directory, and the two resolvers point at different trees.
        return Path(env).expanduser()
    return Path(__file__).resolve().parents[2] / 'FWL_DATA'


def get_proteus_dir():
    """
    Get absolute path to PROTEUS directory.

    This should be a directory containing `pyproject.toml`.
    """

    # Assuming that this file is in `PROTEUS/src/proteus/utils/`
    utils = os.path.dirname(os.path.abspath(__file__))

    # Work upwards from utils
    root = os.path.abspath(os.path.join(utils, '..', '..', '..'))

    # Check that this path is reasonable
    if 'pyproject.toml' not in os.listdir(root):
        raise EnvironmentError(f"Cannot locate PROTEUS directory. Tried '{root}' ")

    return root


def proteus_julia_exe() -> str | None:
    """Return the Julia binary PROTEUS uses when ``PYTHON_JULIAPKG_EXE`` names one.

    Returns
    -------
    str or None
        ``PYTHON_JULIAPKG_EXE`` when it points at an executable file, else None.
        juliacall uses the ``julia`` on ``PATH`` only when the variable is unset
        or empty; when it is set to anything else, juliacall fails at import.
    """
    exe = os.environ.get('PYTHON_JULIAPKG_EXE')
    if exe and os.path.isfile(exe) and os.access(exe, os.X_OK):
        return exe
    return None


def link_proteus_julia(root: Path) -> Path | None:
    """Link ``<root>/.proteus-julia/julia`` to the Julia PROTEUS uses.

    The folder holds that one link, so that putting it first on ``PATH``
    makes a bare ``julia`` the bound binary, whatever its own name, without
    putting the other programs of the binary's folder (a ``python``) first.

    Parameters
    ----------
    root : Path
        PROTEUS source tree.

    Returns
    -------
    Path or None
        The folder, or None when ``proteus_julia_exe`` names no binary.
    """
    exe = proteus_julia_exe()
    if exe is None:
        return None
    folder = root / '.proteus-julia'
    folder.mkdir(exist_ok=True)
    link = folder / 'julia'
    link.unlink(missing_ok=True)
    link.symlink_to(os.path.abspath(exe))
    return folder


# Environment variables that make git answer for another repository than the one -C names.
GIT_REPO_ENV = (
    'GIT_DIR',
    'GIT_WORK_TREE',
    'GIT_INDEX_FILE',
    'GIT_COMMON_DIR',
    'GIT_NAMESPACE',
)


def git_env() -> dict[str, str]:
    """Return the environment of a git call in a checkout.

    Returns
    -------
    dict of str to str
        ``os.environ`` without the keys of ``GIT_REPO_ENV``, so that
        ``git -C <path>`` reads the repository at ``<path>``.
    """
    return {key: value for key, value in os.environ.items() if key not in GIT_REPO_ENV}


def snapshot_path_for_time(data_dir: str, time: float, suffix: str) -> str:
    """Return the snapshot path for a time, preferring the sub-year name.

    A snapshot filename can take three forms: the ``p`` sub-year form
    ``format_subyear_time(time) + suffix`` (e.g. ``'884p700_int.nc'``),
    the dot-decimal sub-year form ``'%.3f' + suffix`` (e.g.
    ``'884.700_int.nc'``), or the whole-year form ``'%.0f' + suffix``
    (e.g. ``'884_int.nc'``). Probes in that order.

    Parameters
    ----------
    data_dir : str
        Directory holding the snapshot files (a run's ``data/``).
    time : float
        Simulation time [yr] to build the filename from.
    suffix : str
        Filename suffix after the formatted time, e.g. ``'_int.nc'`` or
        ``'_atm.nc'``.

    Returns
    -------
    str
        Path to the existing snapshot. When no form exists, the ``p``
        sub-year path is returned so the caller reports a consistent name.
    """
    names = snapshot_names_for_time(time, suffix)
    for name in names:
        path = os.path.join(data_dir, name)
        if os.path.exists(path):
            return path
    return os.path.join(data_dir, names[0])


def snapshot_names_for_time(time: float, suffix: str) -> list[str]:
    """Return the snapshot filenames a time can take, in the order :func:`snapshot_path_for_time` probes them: the ``p`` sub-year form, the dot-decimal sub-year form, and the whole-year form."""
    return [
        format_subyear_time(time) + suffix,
        '%.3f%s' % (time, suffix),
        '%.0f%s' % (time, suffix),
    ]


def list_snapshot_times(directory: str, suffix: str, prefix: str = '') -> list[float]:
    """Return the sorted times of the snapshot files in a directory.

    A snapshot file is named ``prefix + token + suffix``, where the token is
    any form that `parse_subyear_time` reads (``'884p700'``, ``'884.700'``
    or ``'884'``). Files whose token does not parse are logged and skipped.

    Parameters
    ----------
    directory : str
        Directory holding the snapshot files.
    suffix : str
        Filename suffix after the time token, e.g. ``'_atm.nc'``.
    prefix : str
        Filename prefix before the time token, e.g. ``'vulcan_'``.

    Returns
    -------
    list of float
        Snapshot times [yr] in ascending order, without duplicates.
    """
    times = set()
    for fpath in glob.glob(os.path.join(directory, glob.escape(prefix) + '*' + suffix)):
        token = os.path.basename(fpath)[len(prefix) : -len(suffix)]
        try:
            times.add(parse_subyear_time(token))
        except ValueError:
            log.warning(f"Could not parse time from snapshot file '{fpath}'")
    return sorted(times)


# Smallest time difference [yr] that format_subyear_time resolves.
SUBYEAR_TIME_RESOLUTION = 1.0e-3


def format_subyear_time(time: float) -> str:
    """Format a simulation time with sub-year precision for snapshot filenames.

    Uses ``p`` as the decimal separator so the resulting token has no dot,
    avoiding ambiguity with file extensions.  E.g. ``884.7`` becomes
    ``'884p700'`` and ``0.0`` becomes ``'0p000'``.

    Parameters
    ----------
    time : float
        Simulation time [yr].

    Returns
    -------
    str
        Formatted time token, e.g. ``'884p700'``.
    """
    return ('%.3f' % time).replace('.', 'p')


def latest_at_or_before(times, target: float) -> float | None:
    """The latest of `times` [yr] at or before `target` [yr], or None when all are later.

    Snapshot and spectrum files are matched to a time this way, so each time uses the
    files the run had written by then. Half of SUBYEAR_TIME_RESOLUTION is allowed after
    `target`, for the rounding of a file name to that resolution.
    """
    earlier = [float(t) for t in times if t <= target + 0.5 * SUBYEAR_TIME_RESOLUTION]
    return max(earlier) if earlier else None


def parse_subyear_time(token: str) -> float:
    """Parse a sub-year time token back to a float.

    Accepts both the ``p`` convention (``'884p700'``) and the plain-dot
    convention (``'884.700'``).

    Parameters
    ----------
    token : str
        The numeric portion of a snapshot filename.

    Returns
    -------
    float
        The simulation time [yr].

    Raises
    ------
    ValueError
        If the token contains more than one ``p``.
    """
    if token.count('p') > 1:
        raise ValueError(f"Snapshot time token '{token}' contains multiple 'p' characters")
    return float(token.replace('p', '.'))


def spectrum_files(data_dir: str) -> list[tuple[float, str]]:
    """Time [yr] and path of each stellar spectrum ``<time>.sflux`` of a run, sorted by time.

    A run names them with `format_subyear_time`; the names of older runs hold the whole year,
    cut and not rounded. ``-1.sflux``, the spectrum of today, comes first with the time -1. A
    name without a time is left out.
    """
    files = []
    for path in glob.glob(os.path.join(glob.escape(data_dir), '*.sflux')):
        with contextlib.suppress(ValueError):
            token = os.path.basename(path).removesuffix('.sflux')
            files.append((parse_subyear_time(token), path))
    return sorted(files)


def PrintSeparator():
    log.info('===================================================')
    pass


def PrintHalfSeparator():
    log.info('---------------------------------------------------')
    pass


def multiple(a: int, b: int) -> bool:
    """
    Return true if a is an integer multiple of b. Otherwise, return false.

    This is a more robust version of the modulo operator, which can fail if a or b are None, or if b is 0.
    """
    if (a is None) or (b is None) or (b == 0):
        return False
    else:
        return bool(a % b == 0)


def is_write_snapshot(
    loops_total: int,
    write_mod: int,
    dt_write_rel: float,
    cur_time: float,
    last_write_time: float,
) -> bool:
    """
    Decide whether the current iteration of PROTEUS should write data to disk.

    Two criteria, each individually sufficient:
      1. Iteration count is a multiple of ``write_mod``.
      2. Enough simulation time has elapsed since the last write, where the
         relative interval is ``dt_write_rel * max(cur_time, 1)``.
    """

    # Iteration criterion
    iter_ok = multiple(loops_total, write_mod)

    # Time criterion
    time_ok = False
    if dt_write_rel > 0:
        time_ok = bool(cur_time - last_write_time >= dt_write_rel * max(cur_time, 1.0))

    # Logical OR of the two criteria
    return iter_ok or time_ok


def mol_to_ele(mol: str):
    """
    Return the number of atoms of each element in a given molecule, as a dictionary

    https://codereview.stackexchange.com/a/232664
    """

    # Validate
    if not str(mol[0]).isupper:
        raise ValueError(f"Molecule name '{mol}' is invalid")

    # Get atoms
    decomp = re.findall(r'([A-Z][a-z]?)(\d*)', mol)
    elems = {}
    for ev in decomp:
        if ev[1] == '':
            val = 1
        else:
            val = int(ev[1])
        elems[str(ev[0])] = elems.get(ev[0], 0) + val

    # Check that what we got is reasonable
    if not elems:
        raise ValueError(f"Could not decompose molecule '{mol}'")

    return elems


# String sorting inspired by natsorted
def natural_sort(lst):
    def convert(text):
        return int(text) if text.isdigit() else text.lower()

    def alphanum_key(key):
        return [convert(c) for c in re.split('([0-9]+)', key)]

    return sorted(lst, key=alphanum_key)


def safe_rm(fpath: str):
    """
    Safely remove a file or folder
    """

    if fpath == '':
        log.warning('Could not remove file at empty path')
        return

    fpath = os.path.abspath(fpath)
    if os.path.exists(fpath):
        if os.path.isfile(fpath):
            os.remove(fpath)

        elif os.path.isdir(fpath):
            subfolders = [f.path.split('/')[-1] for f in os.scandir(fpath) if f.is_dir()]
            if '.git' in subfolders:
                log.warning(
                    "Not emptying directory '%s' as it contains a Git repository" % fpath
                )
                return
            shutil.rmtree(fpath)

        else:
            log.warning("Cannot remove unhandled path '%s'" % fpath)


def _fsync(path: str, best_effort: bool = False) -> None:
    """Flush a file or directory to storage; with ``best_effort`` an OSError is ignored."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        if not best_effort:
            raise


@contextlib.contextmanager
def atomic_target(path: str):
    """Yield a temporary path next to ``path``; move the file written there to ``path``.

    The temporary path is ``path + '.partial'`` in the same directory, so ``os.replace``
    moves the finished file into place in one step. When the writing process fails or is
    stopped, a reader of ``path`` sees the earlier file or the complete new one, never a
    partial write. The new file is flushed with ``fsync`` before the move and its
    directory after it (where the file system allows), so its data reach the file system
    before the name points to it, and a crash of the machine leaves the earlier or the
    complete new file as far as the file system honours ``fsync`` (on macOS ``fsync``
    does not empty the write cache of the drive). A temporary file left by an earlier
    crash is removed first. When the block raises, the temporary file
    is removed and the error propagates; when the block writes no file, ``path`` is left
    as it was.

    Parameters
    ----------
    path : str
        Final file path.

    Yields
    ------
    str
        Temporary path to write the file to.
    """
    partial = path + '.partial'
    safe_rm(partial)
    try:
        yield partial
        if os.path.isfile(partial):
            _fsync(partial)
            os.replace(partial, path)
            _fsync(os.path.dirname(os.path.abspath(path)), best_effort=True)
    finally:
        safe_rm(partial)


# Attribute of a snapshot file that holds the digest of its variables.
NETCDF_DIGEST = 'content_sha256'


def netcdf_digest(ds) -> str:
    """SHA-256 of the names, types, shapes and stored values of all variables of ``ds``.

    The writers of the interior and orbit files store it as the attribute `NETCDF_DIGEST` after their last variable,
    because a file that keeps its numbers uncompressed opens and reads without an error when
    some of them became zeros. The check of a resume runs the source of this function in its
    child process, so the function uses only ``hashlib`` and ``np`` beside the builtins.

    Parameters
    ----------
    ds : netCDF4.Dataset
        Open file. Its variables then return their stored values, without a mask or scaling.

    Returns
    -------
    str
        Hexadecimal digest.
    """
    ds.set_auto_maskandscale(False)
    ds.set_auto_chartostring(False)
    digest = hashlib.sha256()
    for name, var in sorted(ds.variables.items()):
        values = np.asarray(var[...])
        digest.update(repr((name, values.dtype.str, values.shape)).encode())
        # text of variable length comes as Python objects, which have no stored bytes
        text = values.dtype.hasobject
        digest.update(repr(values.tolist()).encode() if text else values.tobytes())
    return digest.hexdigest()


@contextlib.contextmanager
def shared_target(path: str | Path):
    """Yield an open temporary file that becomes ``path``, a file that several runs share.

    Each call has its own temporary file in the folder of ``path``, so several runs, also on
    different nodes, can write the same ``path`` at once: a reader sees the earlier file, one
    complete new file or none. A killed process leaves only its temporary file. The new file
    has the mode of a plain ``open``, so other users can read it. For a file that one run
    writes, :func:`atomic_target` also removes the leftover of an earlier crash.

    Parameters
    ----------
    path : str or Path
        Final file path; its folder must exist.

    Yields
    ------
    BinaryIO
        Temporary file, open for writing in binary mode.
    """
    folder = os.path.dirname(os.path.abspath(path))
    tmp = os.path.join(folder, f'.{uuid.uuid4().hex}.tmp')
    with open(tmp, 'xb') as file:
        # From here on the temporary file belongs to this call.
        try:
            yield file
            file.flush()
            os.fsync(file.fileno())
            os.replace(tmp, path)
        except BaseException:
            safe_rm(tmp)
            raise


STATUS_COMMENTS = {
    # No readable status file (STATUS_MISSING)
    -1: 'Unknown (no readable status file)',
    # Running cases
    0: 'Started',
    1: 'Running',
    # Successful cases
    10: 'Completed (solidified)',
    11: 'Completed (maximum clock runtime)',
    12: 'Completed (maximum iterations)',
    13: 'Completed (target time)',
    14: 'Completed (net flux is small)',
    15: 'Completed (volatiles escaped)',
    16: 'Completed (planet disintegrated)',
    17: 'Completed (satellite escaped)',
    18: 'Completed (satellite disintegrated)',
    19: 'Completed (volatile O spent)',
    29: 'Completed (planet evaporated)',
    # Error cases
    20: 'Error (generic case, or configuration issue)',
    21: 'Error (Interior model)',
    22: 'Error (Atmosphere model)',
    23: 'Error (Stellar evolution model)',
    24: 'Error (Kinetics model)',
    25: 'Error (died, or exit requested by user)',
    26: 'Error (Tides/orbit model)',
    27: 'Error (Outgassing model)',
    28: 'Error (Escape model)',
    30: 'Error (killed for memory)',
}


def CommentFromStatus(status: int):
    """
    Convert status number into comment string
    """
    if status in STATUS_COMMENTS:
        return STATUS_COMMENTS[status]
    log.warning('Unhandled model status (%d) selected' % status)
    return 'UNHANDLED STATUS (%d)' % status


_STATUS_WRITES = itertools.count()


def UpdateStatusfile(dirs: dict, status: int, *, reason: str | None = None):
    """
    Record the status and optional reason on the second line. Once a stop signal is
    recorded (`julia_env.STOP_SIGNAL`), every write records 25, so a later termination
    check or error site cannot hide the stop. The new file replaces the old one in one
    rename, so a reader (a stop handler, the grid manager) always finds a status. A stop
    recorded during a write that `julia_env.sigterm_held` does not hold, whose exception a
    finalizer dropped, is written as 25 after it. With ``dirs['keep_status']``, which a
    command that postprocesses a run sets, nothing is written.
    """
    if dirs.get('keep_status'):
        return
    from proteus.utils import julia_env

    stopped = julia_env.STOP_SIGNAL is not None
    if stopped:
        status = 25
        reason = None

    stsfile = os.path.join(os.path.abspath(dirs['output']), 'status')
    os.makedirs(os.path.dirname(stsfile), exist_ok=True)
    # A stop handler can write the status inside this write, so each write has its own file
    tmp = f'{stsfile}.{os.getpid()}.{next(_STATUS_WRITES)}.tmp'
    try:
        with open(tmp, 'w') as hdl:
            hdl.write('%d\n%s\n' % (status, reason or CommentFromStatus(status)))
        os.replace(tmp, stsfile)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    if not stopped and julia_env.STOP_SIGNAL is not None and not julia_env._writing:
        UpdateStatusfile(dirs, 25)


def status_on_error(status: int):
    """Decorate a step of the run, whose first argument is the `Proteus` object. An error in the
    step records `status` and is raised again; a stop of the run records nothing here."""
    from proteus.utils.julia_env import run_was_stopped

    def decorate(step):
        @functools.wraps(step)
        def wrapper(handler, *args, **kwargs):
            try:
                return step(handler, *args, **kwargs)
            except Exception as exc:
                if not run_was_stopped(exc):
                    UpdateStatusfile(handler.directories, status)
                raise

        return wrapper

    return decorate


# Status of a run with no readable status file.
STATUS_MISSING = -1


def ReadStatus(out_abs: Path | str) -> int:
    """Read the PROTEUS status code from a finished run's output folder.

    Parameters
    ----------
    - out_abs (Path | str): Absolute path to the run's output folder.

    Returns
    ----------
    - int: The status code, or `STATUS_MISSING` when no readable status file
      exists (missing, empty or unparsable).
    """
    try:
        with open(Path(out_abs) / 'status', 'r') as f:
            return int(f.readlines()[0].strip())
    except Exception:
        return STATUS_MISSING


def CleanDir(directory, keep_stdlog=False):
    """Clean a directory.

    Deletes a given directory and its contents, then creates it as empty.

    Parameters
    ----------
        directory : string
            Path to directory

    """

    def _check_safe(d):
        subfolders = [f.path.split('/')[-1] for f in os.scandir(d) if f.is_dir()]
        if '.git' in subfolders:
            raise Exception('Not emptying directory - it contains a Git repository!')

    # Simple case...
    if not keep_stdlog:
        if os.path.exists(directory):
            _check_safe(directory)
            shutil.rmtree(directory)
        os.makedirs(directory)
        return

    # Case where we want to keep log file...
    # If exists
    if os.path.exists(directory):
        for p in glob.glob(directory + '/*'):
            p = str(p)
            if os.path.isdir(p):
                # Remove folders
                _check_safe(p)
                shutil.rmtree(p)
            else:
                # Remove all files EXCEPT logfiles in topmost dir
                if '.log' not in p:
                    os.remove(p)
    else:
        os.makedirs(directory)


def find_nearest(array, target):
    """Find the element of an array that has a value closest to the target

    Parameters
    ----------
        array : list
            Array to search
        target : float
            Value to approximate

    Returns
    ----------
        close : float
            Element of array that is closest to target
        idx : int
            Index of closest element of array
    """
    array = np.asarray(array)
    idx = (np.abs(array - target)).argmin()
    close = array[idx]
    return close, idx


def recursive_get(d, keys):
    """
    Function to access nested dictionaries
    """
    if len(keys) == 1:
        return d[keys[0]]
    return recursive_get(d[keys[0]], keys[1:])


def recursive_getattr(obj, attr: str):
    """Get object's attribute. May use dot notation.

    https://gist.github.com/alixedi/4695abcd259d1493ac9c

    ```python
    >>> class C(object): pass
    >>> a = C()
    >>> a.b = C()
    >>> a.b.c = 4
    >>> rec_getattr(a, 'b.c')
    4
    ```
    """
    if '.' not in attr:
        return getattr(obj, attr)
    else:
        L = attr.split('.')
        return recursive_getattr(getattr(obj, L[0]), '.'.join(L[1:]))


def recursive_setattr(obj, attr: str, value):
    """Set object's attribute. May use dot notation.

    https://gist.github.com/alixedi/4695abcd259d1493ac9c

    ```python
    >>> class C(object): pass
    >>> a = C()
    >>> a.b = C()
    >>> a.b.c = 4
    >>> rec_setattr(a, 'b.c', 2)
    >>> a.b.c
    2
    ```
    """
    if '.' not in attr:
        setattr(obj, attr, value)
    else:
        L = attr.split('.')
        recursive_setattr(getattr(obj, L[0]), '.'.join(L[1:]), value)


def gas_vmr_to_emr(gases: dict):
    """Calculate elemental mass mixing ratios from gas volume mixing ratios.

    Parameters
    ----------
    gases : dict
        Dictionary mapping gas identifiers to their volume mixing ratios.
        Keys are gas formula strings (for example ``"H2O"``, ``"CO2"``),
        and values are the corresponding volume mixing ratios (floats) in
        the gas mixture.

    Returns
    -------
    dict
        Dictionary mapping element symbols to elemental mass mixing ratios.
        Keys are element symbols present in the input gases (for example
        ``"H"``, ``"C"``, ``"O"``) and values are the associated mass
        mixing ratios (floats), computed using :data:`element_mmw` and
        normalized by the total mass of all elements. Only elements with
        non-negligible contributions (mass > 1e-20 per unit mole of
        mixture) are included.
    """

    # Numbers and masses of each element
    M_e = {e: 0.0 for e in element_list}

    # Loop over gases
    for g in gases.keys():
        # split into atoms
        atoms = mol_to_ele(g)

        # vmr of this gas
        vmr = gases[g]

        # add mass of atoms in this molecule to element counter
        for e in atoms:
            M_e[e] += atoms[e] * vmr * element_mmw[e]

    # Get total mass of all atoms in these gases (per unit mole of mixture)
    M_ele = sum(list(M_e.values()))

    # Guard against zero or non-finite total mass to avoid division by zero
    if (not np.isfinite(M_ele)) or abs(M_ele) < 1e-30:
        log.warning(
            'gas_vmr_to_emr: total elemental mass M_ele is zero or invalid '
            'for provided gas VMRs; returning empty elemental mass ratios.'
        )
        return {}

    # Get mass mixing ratios of elements
    emr = {e: M_e[e] / M_ele for e in element_list if M_e[e] > 1e-20}

    return emr


def eval_gas_mmw(gas: str):
    """Evaluate gas mmw [kg mol-1] from its atoms.

    Parameters
    ----------
    gas : str
        Chemical formula of the gas. This should be composed of element symbols
        (as defined in ``element_mmw``) optionally followed by integer
        stoichiometric coefficients, for example ``"H2O"``, ``"CO2"`` or
        ``"CH4"``. If the string is exactly an element symbol present in
        ``element_mmw``, that elemental molar mass is used directly.

    Returns
    -------
    float
        Molecular mass of the gas in kg mol-1.
    """
    # gas is just an element
    if gas in element_mmw.keys():
        return element_mmw[gas]

    atoms = mol_to_ele(gas)
    mmw = 0.0
    for e in atoms:
        mmw += atoms[e] * element_mmw[e]
    return mmw
