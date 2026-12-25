# Archival functions and utilities

# Import utils-specific modules
from __future__ import annotations

import glob
import hashlib
import logging
import math
import os
import shutil
import tarfile
from typing import NamedTuple

from proteus.utils.helper import _fsync, parse_subyear_time, safe_rm

log = logging.getLogger('fwl.' + __name__)

# Snapshot times a resume unpacks: the resume row, the rows it may fall back to
# when the latest pair is incomplete, and the mesh copy of an earlier structure.
RESUME_SNAPSHOT_TIMES = 10

# The two zero blocks that end an archive
_ENDING = bytes(2 * tarfile.BLOCKSIZE)

_HELP = (
    'https://proteus-framework.org/PROTEUS/How-to/troubleshooting.html'
    '#resume-stops-the-archive-lost-data'
)


def _tarfile_from_dir(dir: str) -> str:
    name = os.path.split(dir)[-1]
    return os.path.join(dir, f'{name}.tar')


def _same_content(tar: str, member: tarfile.TarInfo, path: str) -> bool:
    """Whether the loose file at `path` holds the bytes of the archived `member`."""
    with (
        tarfile.open(tar) as archive,
        archive.extractfile(member) as old,
        open(path, 'rb') as new,
    ):
        return (
            hashlib.file_digest(old, 'sha256').digest()
            == hashlib.file_digest(new, 'sha256').digest()
        )


def _header(block: bytes) -> tarfile.TarInfo | None:
    """The tar header in a block of 512 bytes, or None if the block holds no valid one."""
    try:
        return tarfile.TarInfo.frombuf(block, tarfile.ENCODING, 'surrogateescape')
    except tarfile.HeaderError:
        return None


def _cut_file(rest, size: int) -> tarfile.TarInfo | None:
    """Header of the file that is cut at the end of an archive of `size` bytes, if one can be read.

    `rest` is the open archive, placed after its last complete file. A stopped append leaves the
    start of one file there, or zeros. A complete file, or data that follow a block without a
    header, are taken as damage older than the last append. A crash of the machine during an
    append can leave the same, with all files after that place still loose.

    Raises
    ------
    tarfile.ReadError
        The archive lost data before its end and can hold the only copy of the files after it.
    """
    start = rest.tell()
    while info := _header(rest.read(tarfile.BLOCKSIZE)):
        # a file fills whole blocks, so one cut inside its last block is not complete
        end = rest.tell() + math.ceil(info.size / tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE
        records = info.type == tarfile.XHDTYPE  # they stand before the header with the name
        if end > size:
            return None if records else info
        if not records:
            break
        rest.seek(end)
    else:
        if not any(chunk.strip(b'\0') for chunk in iter(lambda: rest.read(2**20), b'')):
            return None
    raise tarfile.ReadError(
        f'{rest.name} lost data at byte {start}, before its end. It is not changed; the '
        f'documentation gives the way to unpack it: {_HELP}'
    )


class _Content(NamedTuple):
    """What an archive holds: its complete files, the place [byte] where they end, whether the
    zero blocks follow there, and the header of the file that is cut after them, if known."""

    members: list[tarfile.TarInfo]
    end: int
    whole: bool
    cut_file: tarfile.TarInfo | None


def _read_content(tar: str) -> _Content:
    """List the complete files of `tar`, which is only read.

    An append writes over the two zero blocks that end the archive. A stop then leaves the
    archive without them, with a last file that is cut and still loose in the folder. A copy of
    an archive that was stopped looks the same, without the loose file. An archive to which a
    run adds files at this moment looks the same too. The log names the cut file.

    Raises
    ------
    tarfile.ReadError
        The archive lost data before its end (:func:`_cut_file`).
    """
    size, members, end, cut_file, whole = os.path.getsize(tar), [], 0, None, False
    try:
        with tarfile.open(tar, 'r:') as archive:
            for member in archive:
                if member.offset_data + member.size > size:
                    cut_file = member
                    break
                members.append(member)
                end = archive.offset
    except tarfile.ReadError:
        pass  # an empty archive, or the place where an append was stopped

    if cut_file is None:
        with open(tar, 'rb') as rest:
            rest.seek(end)
            cut_file = _cut_file(rest, size)
            rest.seek(end)
            whole = rest.read(len(_ENDING)) == _ENDING
    if not whole:
        log.warning(
            f'The end of {tar} is incomplete: {len(members)} files are complete, and '
            + (f'{cut_file.name} is cut' if cut_file else 'no other file can be read')
        )
    return _Content(members, end, whole, cut_file)


def _is_loose(tar: str, cut_file: tarfile.TarInfo | None) -> bool:
    """Whether a copy of `cut_file` is loose beside `tar`; True for None, as no file is lost then.

    The loose file must be at least as new, to the second: an unpack can put an older archived copy
    of the same name there.
    """
    if cut_file is None:
        return True
    path = os.path.join(os.path.dirname(tar), cut_file.name)
    return os.path.isfile(path) and os.stat(path).st_mtime >= math.floor(cut_file.mtime)


def _drop_cut_end(tar: str) -> None:
    """Cut `tar` back to its last complete file, for a run that adds files to it.

    A whole archive is only read.

    Raises
    ------
    tarfile.ReadError
        The archive lost data before its end, or the folder holds no copy of the file that is cut
        at its end (:func:`_is_loose`). The archive can hold the only copy of a file, so it is not
        changed.
    """
    content = _read_content(tar)
    if content.whole:
        return
    if not _is_loose(tar, content.cut_file):
        raise tarfile.ReadError(
            f'{tar} is cut inside {content.cut_file.name}, and the folder holds no copy of this '
            'file that is as new. It is not changed; the documentation gives the way to unpack it: '
            f'{_HELP}'
        )
    with open(tar, 'r+b') as archive:
        archive.truncate(content.end)
        archive.seek(content.end)
        archive.write(_ENDING)
    _fsync(tar)
    log.warning(f'Removed the incomplete end of {tar} after byte {content.end}')


def _move_into_tar(dir: str, files: list[str]) -> str:
    """Add `files` to the tar file in `dir`, creating it if missing, then remove them.

    A file whose last archived copy has the same size, modification time and content
    is not added again: a resume unpacks files with their archived modification time,
    so the unchanged ones go back into the tar only once. The content is compared
    because two writes within the time resolution of the file system get the same
    modification time. The tar file is flushed to disk before the loose files go, so a stop
    or a crash at any point leaves one copy of each file (:func:`_drop_cut_end`).
    """
    tar = _tarfile_from_dir(dir)
    if os.path.exists(tar):
        _drop_cut_end(tar)
    with tarfile.open(tar, 'a') as tar_file:
        archived = {m.name: m for m in tar_file.getmembers()}

        def changed(info):
            """Leave out a file whose last archived copy has its size, mtime and bytes."""
            last = archived.get(info.name)
            if (
                info.isfile()
                and last
                and (last.size, last.mtime) == (info.size, info.mtime)
                and _same_content(tar, last, os.path.join(dir, info.name))
            ):
                return None
            return info

        for f in files:
            tar_file.add(f, arcname=os.path.basename(f), filter=changed)
    _fsync(tar)
    _fsync(dir, best_effort=True)
    for f in files:
        if f != tar:
            safe_rm(f)
    return tar


def _snapshot_time(name: str) -> float | None:
    """Parse the simulated time from a timestamped snapshot filename.

    A timestamped snapshot is a file ending in ``.nc``, ``.json`` or
    ``_zalmoxis.dat`` whose leading token is the simulated time in years, e.g.
    ``1000p000_int.nc``, ``1000p000_atm.nc``, ``0p200_int.nc``, or
    ``5000.json``. Whole-year names without a fractional part
    (``1000_int.nc``) parse to the same value.

    Arguments
    ---------
    name : str
        The basename to parse (not a full path).

    Returns
    -------
    float or None
        The simulated time [years] for a timestamped snapshot, or None
        for any other entry: the fixed-name runtime files that the
        interior modules re-read between structure re-solves
        (``zalmoxis_output.dat`` and its ``.prev`` backup,
        ``zalmoxis_output_temp.txt``, ``spider_mesh.dat``), the EOS and
        other runtime table directories, the timestamped ``.sflux``
        stellar-spectrum files (which stay loose during the run and are
        captured only by the final full archive), and the tar archive
        itself.
    """

    if not name.endswith(('.nc', '.json', '_zalmoxis.dat')):
        return None
    try:
        return parse_subyear_time(name.rsplit('.', 1)[0].split('_')[0])
    except ValueError:
        return None


def archive_exists(dir: str, ignore_warnings: bool = False) -> bool:
    """
    Check if the archive tar file exists inside a directory.

    Arguments
    ---------
    dir : str
        The directory to check.

    Returns
    -------
    bool
        Whether the tar file exists.
    """

    # Tar file path
    tar = _tarfile_from_dir(os.path.abspath(dir))

    # Exists?
    exists = os.path.exists(tar)

    if (not exists) and (not ignore_warnings):
        log.warning(f'The archive tar file does not exist: {tar}')

    return exists


def create(dir: str) -> str:
    """
    Create a new tar archive from a directory of files, placing the tar inside that directory.

    Removes the archived files from the directory.

    Arguments
    ---------
    dir : str
        The directory to archive.

    Returns
    -------
    str
        The path to the tar file created.
    """

    # Tar file path
    dir = os.path.abspath(dir)
    log.debug(f'Creating new archive of {dir}')

    # Check if the directory exists
    if not os.path.exists(dir):
        log.error(f'Directory {dir} does not exist. Cannot archive it.')
        return

    # Check if the tar file exists
    if archive_exists(dir, ignore_warnings=True):
        log.error(f'Archive tar file for {dir} already exists. Will not create a new one.')
        return

    return _move_into_tar(dir, glob.glob(os.path.join(dir, '*')))


def append(dir: str) -> str:
    """
    Move the files within `dir` into `dir/dir.tar`.

    The tar file must already exist.

    Arguments
    ---------
    dir:str
        Path to the archived directory.

    Returns
    -------
    str
        The path to the tar file which was updated.
    """

    # Paths
    dir = os.path.abspath(dir)
    log.debug(f'Appending files to archive in {dir}')

    # Check if the tar file exists
    if not archive_exists(dir, ignore_warnings=False):
        log.error('Cannot append to archive.')
        return

    return _move_into_tar(dir, glob.glob(os.path.join(dir, '*')))


def _extract_missing(tar: str, archived: list[tarfile.TarInfo], dir: str, keep=None) -> None:
    """Extract the last copy in `archived`, the complete files of `tar`, of each name that `keep`
    accepts and that is not loose in `dir`; a loose file is newer than its archived copy.

    The files are unpacked into a hidden folder and then renamed into place, so an
    unpack that is stopped part way leaves no cut file that a later unpack would keep.
    A hard stop leaves the hidden folder, which the next unpack removes.
    """
    unpacking = os.path.join(dir, '.unpacking')
    try:
        filtered = (tarfile.data_filter(m, unpacking) for m in archived)
        members = {m.name: m for m in filtered}
        wanted = [
            m
            for n, m in members.items()
            if (keep is None or keep(n)) and not os.path.lexists(os.path.join(dir, n))
        ]
        log.info(f'Extracting {len(wanted)} of {len(members)} archived files in {dir}')
        if wanted:
            with tarfile.open(tar, 'r:') as tar_file:
                tar_file.extractall(unpacking, members=wanted, filter='data')
        for m in wanted:
            target = os.path.join(dir, m.name)
            if m.isdir():
                os.makedirs(target, exist_ok=True)
            else:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                os.replace(os.path.join(unpacking, m.name), target)
    finally:
        shutil.rmtree(unpacking, ignore_errors=True)


def extract(dir: str, remove_tar: bool = False, ignore_warnings: bool = False) -> str:
    """
    Extract the tar file contained within a directory, placing the content within that directory.

    A file that is already loose in the directory keeps its loose copy.
    Removes the tar file afterwards if `remove_tar` is set to True, except when it can hold a file
    that was not unpacked: it is cut inside a file without a loose copy, or it changed meanwhile.
    Does not complain if the tar file does not exist, if `ignore_warnings` is set to True.

    Arguments
    ---------
    dir : str
        The directory to extract.
    remove_tar : bool
        Whether to remove the tar file after extraction.
    ignore_warnings : bool
        Whether to complain if the tar file does not exist.

    Returns
    -------
    str
        The path to the tar file which was extracted.
    """

    # Paths
    dir = os.path.abspath(dir)
    tar = _tarfile_from_dir(dir)
    log.debug(f'Extracting tar file inside {dir}')

    # Check if the directory exists
    if not os.path.exists(dir):
        log.error(f'Directory {dir} does not exist.')
        log.error('Cannot extract archive.')
        return

    # Check if the tar file exists
    if not archive_exists(dir, ignore_warnings=ignore_warnings):
        return

    # Extract tar file
    before = os.stat(tar)
    content = _read_content(tar)
    _extract_missing(tar, content.members, dir)

    # Remove tar file
    if remove_tar:
        after = os.stat(tar)
        unchanged = (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
        if unchanged and _is_loose(tar, content.cut_file):
            safe_rm(tar)
        else:
            log.warning(f'Kept {tar}: it can hold a file that was not unpacked')


def repair(dir: str) -> None:
    """
    Remove the incomplete end that a stopped append left in the tar file in `dir`.

    A run that resumes calls this before it deletes or renames a loose file, because the cut
    file must still be loose. A whole tar file is only read, and a missing one is passed over.

    Arguments
    ---------
    dir : str
        The directory holding the tar file.

    Raises
    ------
    tarfile.ReadError
        The tar file can hold the only copy of a file (:func:`_drop_cut_end`).
    """

    dir = os.path.abspath(dir)
    if archive_exists(dir, ignore_warnings=True):
        _drop_cut_end(_tarfile_from_dir(dir))


def extract_latest(dir: str, count: int = RESUME_SNAPSHOT_TIMES) -> None:
    """
    Extract the entries a resume reads from the tar file in `dir`, which keeps all its files.

    These are every entry that is not a snapshot (see :func:`_snapshot_time`) and
    the snapshots of the latest `count` snapshot times. A name that is already
    loose in `dir` keeps its loose copy. The tar file is only read, so a resume
    that is stopped part way loses no data, and :func:`_move_into_tar` skips the
    extracted files that are archived again unchanged.

    Arguments
    ---------
    dir : str
        The directory holding the tar file.
    count : int
        Number of latest snapshot times to extract.
    """

    dir = os.path.abspath(dir)
    if not archive_exists(dir):
        return

    tar = _tarfile_from_dir(dir)
    archived = _read_content(tar).members
    times = {m.name: _snapshot_time(m.name) for m in archived}
    latest = sorted({t for t in times.values() if t is not None})[-count:]
    _extract_missing(tar, archived, dir, lambda n: times[n] is None or times[n] >= latest[0])


def member_names(dir: str) -> set[str]:
    """Return the names of the complete files in the archive of ``dir``, or an empty set if it is
    absent."""
    dir = os.path.abspath(dir)
    if not archive_exists(dir, ignore_warnings=True):
        return set()
    return {m.name for m in _read_content(_tarfile_from_dir(dir)).members}


def extract_names(dir: str, names) -> None:
    """
    Extract the archived files called `names` from the tar file in `dir`, leaving the tar file whole.

    A name that is already loose in `dir` keeps its loose copy, and a name the tar file does not hold is passed over.

    Arguments
    ---------
    dir : str
        The directory holding the tar file.
    names : iterable of str
        File names inside the tar file.
    """

    dir = os.path.abspath(dir)
    if not archive_exists(dir, ignore_warnings=True):
        return

    wanted = set(names)
    tar = _tarfile_from_dir(dir)
    _extract_missing(tar, _read_content(tar).members, dir, lambda n: n in wanted)


def update(dir: str) -> None:
    """
    Create and/or update a data file archive.

    This function moves the files inside `dir/` into a tar file called
    `dir.tar` located in `dir/`. The tar file is created if it does not
    already exist, otherwise it is updated with the contents of `dir/`.

    All paths should be absolute.

    Arguments
    ---------
    dir : str
        The directory to archive.
    """

    # Paths
    dir = os.path.abspath(dir)

    # Update archive
    if archive_exists(dir, ignore_warnings=True):
        append(dir)

    # Create new archive
    else:
        create(dir)


def archive_old(dir: str, before: float) -> None:
    """
    Move the snapshots (see :func:`_snapshot_time`) older than `before` into
    the tar file, creating it if missing. Every other entry stays in `dir`.

    Arguments
    ---------
    dir : str
        The directory holding the snapshots and the tar file.
    before : float
        Archive snapshot files corresponding to simulated times before
        this time [years].
    """

    dir = os.path.abspath(dir)
    old = []
    for f in glob.glob(os.path.join(dir, '*')):
        age = _snapshot_time(os.path.basename(f))
        if age is not None and age < before:
            old.append(f)
    if old:
        log.debug(f'Moving {len(old)} snapshot files into the archive in {dir}')
        _move_into_tar(dir, old)
