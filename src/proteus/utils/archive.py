# Archival functions and utilities

# Import utils-specific modules
from __future__ import annotations

import glob
import hashlib
import logging
import os
import shutil
import tarfile
from collections.abc import Iterator

from proteus.utils.helper import parse_subyear_time, safe_rm

log = logging.getLogger('fwl.' + __name__)

# Snapshot times a resume unpacks: the resume row, the rows it may fall back to
# when the latest pair is incomplete, and the mesh copy of an earlier structure.
RESUME_SNAPSHOT_TIMES = 10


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


def _move_into_tar(dir: str, files: list[str]) -> str:
    """Add `files` to the tar file in `dir`, creating it if missing, then remove them.

    A file whose last archived copy has the same size, modification time and content
    is not added again: a resume unpacks files with their archived modification time,
    so the unchanged ones go back into the tar only once. The content is compared
    because two writes within the time resolution of the file system get the same
    modification time.
    """
    tar = _tarfile_from_dir(dir)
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


def _extract_missing(tar_file, dir: str, keep=None) -> None:
    """Extract the last archived copy of each name that `keep` accepts and that is
    not loose in `dir`; a loose file is newer than its archived copy.

    The files are unpacked into a hidden folder and then renamed into place, so an
    unpack that is stopped part way leaves no cut file that a later unpack would keep.
    A hard stop leaves the hidden folder, which the next unpack removes.
    """
    unpacking = os.path.join(dir, '.unpacking')
    try:
        filtered = (tarfile.data_filter(m, unpacking) for m in tar_file.getmembers())
        members = {m.name: m for m in filtered}
        wanted = [
            m
            for n, m in members.items()
            if (keep is None or keep(n)) and not os.path.lexists(os.path.join(dir, n))
        ]
        log.info(f'Extracting {len(wanted)} of {len(members)} archived files in {dir}')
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
    Removes the tar file afterwards if `remove_tar` is set to True.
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
    with tarfile.open(tar, 'r') as tar_file:
        _extract_missing(tar_file, dir)

    # Remove tar file
    if remove_tar:
        safe_rm(tar)


def extract_latest(dir: str, count: int = RESUME_SNAPSHOT_TIMES) -> None:
    """
    Extract the entries a resume reads from the tar file in `dir`, leaving the tar file whole.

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

    with tarfile.open(_tarfile_from_dir(dir), 'r') as tar_file:
        times = {n: _snapshot_time(n) for n in tar_file.getnames()}
        latest = sorted({t for t in times.values() if t is not None})[-count:]
        _extract_missing(tar_file, dir, lambda n: times[n] is None or times[n] >= latest[0])


def member_names(dir: str) -> set[str]:
    """Return the names in the archive of ``dir``, or an empty set if it is absent."""
    dir = os.path.abspath(dir)
    if not archive_exists(dir, ignore_warnings=True):
        return set()
    with tarfile.open(_tarfile_from_dir(dir), 'r') as tar_file:
        return set(tar_file.getnames())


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
    with tarfile.open(_tarfile_from_dir(dir), 'r') as tar_file:
        _extract_missing(tar_file, dir, lambda n: n in wanted)


def read_members(dir: str, names) -> Iterator[tuple[str, bytes]]:
    """Yield the name and the content of each archived file of `names`, writing nothing.

    A name with several copies in the tar file gives the last one, as an extraction does.
    """
    dir = os.path.abspath(dir)
    if not names:
        return
    with tarfile.open(_tarfile_from_dir(dir), 'r') as tar_file:
        for name in sorted(names):
            with tar_file.extractfile(name) as content:
                yield name, content.read()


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
