"""Reuse of prepared spectral files across runs that share a stellar spectrum.

A run's `runtime.sf` is the base spectral file from FWL_DATA with that run's
stellar spectrum inserted, plus Rayleigh and aerosol blocks when enabled. This
module keeps one copy per distinct input set so later runs copy it instead.

The cache is seeded into the run's output folder as `runtime.sf`, which is
where the atmosphere wrapper already expects to manage it.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

log = logging.getLogger('fwl.' + __name__)

# Prepared spectral files come in a pair, and the existence check in the AGNI
# module only tests the first. Seeding one without the other would leave the
# module using a file whose companion is absent.
SPECTRAL_SUFFIXES = ('', '_k')

# Bytes read per chunk when fingerprinting a file.
_CHUNK = 1 << 20


def _file_digest(path: Path) -> str:
    """Hash a file's contents."""
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def cache_key(
    base_sf: Path | str,
    star_spectrum: Path | str,
    group: str,
    bands: str,
    *,
    rayleigh: bool,
    aerosols: Sequence[str] | None,
    rad_dir: Path | str,
    agni_dir: Path | str,
) -> str:
    """Name the cache entry for a prepared spectral file. The stellar spectrum is hashed by content.

    AGNI also writes Rayleigh scattering and aerosol blocks into the prepared
    file, so both settings are part of the key. AGNI prepares the pair with the
    SOCRATES program `prep_spec`, and two builds of one SOCRATES version can write
    different `.sf_k` files, so the key holds the content of that program and not the
    version. The keyword-only settings have no default, so a caller cannot leave them
    out and reuse the wrong file.

    Parameters
    ----------
    - base_sf (Path | str): Base spectral file, from FWL_DATA.
    - star_spectrum (Path | str): Stellar spectrum (`.sflux`) to be inserted.
    - group (str): Spectral file group.
    - bands (str): Number of wavenumber bands.
    - rayleigh (bool): Whether Rayleigh scattering is included.
    - aerosols (Sequence[str] | None): Aerosol species included, or None when
      aerosols are disabled. Order does not matter.
    - rad_dir (Path | str): SOCRATES folder, which holds `bin/prep_spec`.
    - agni_dir (Path | str): AGNI folder, whose `Project.toml` holds the version.

    Returns
    ----------
    - str: Hex digest naming this combination.

    Raises
    ----------
    - OSError: One of the files cannot be read, so the pair has no name.
    """
    base = Path(base_sf)
    stat = base.stat()
    parts = (
        group,
        bands,
        base.name,
        str(stat.st_size),
        str(int(stat.st_mtime)),
        _file_digest(Path(star_spectrum)),
        f'rayleigh={bool(rayleigh)}',
        # Disabled and enabled with no species are distinct: AGNI still sets
        # the aerosol flag when inserting blocks in the second case.
        'aerosols=off' if aerosols is None else 'aerosols=' + ','.join(sorted(aerosols)),
        _file_digest(Path(rad_dir) / 'bin' / 'prep_spec'),
        _file_digest(Path(agni_dir) / 'Project.toml'),
    )
    return hashlib.sha256('\0'.join(parts).encode()).hexdigest()[:32]


def _entry_paths(cache_dir: Path | str, key: str) -> list[Path]:
    """Paths of the cached pair for one key."""
    return [Path(cache_dir) / f'{key}.sf{suffix}' for suffix in SPECTRAL_SUFFIXES]


def _output_paths(out_dir: Path | str) -> list[Path]:
    """Paths of the prepared pair inside a run's output folder."""
    return [Path(out_dir) / f'runtime.sf{suffix}' for suffix in SPECTRAL_SUFFIXES]


def _copy_pair(sources: list[Path], targets: list[Path]) -> None:
    """Copy a spectral file pair to its target paths in one folder.

    Both files are copied into a new temporary folder beside the targets and then
    renamed into place. No two writers share a temporary file, no target is ever half
    written, and a link at a target is replaced, so the file it points to stays as it is.
    The pair is not replaced in one step: a reader between the two renames sees one new
    file and one old one.

    Parameters
    ----------
    - sources (list[Path]): The two files to copy.
    - targets (list[Path]): Their target paths, in the same order.

    Raises
    ----------
    - OSError: A file could not be copied or renamed. Every target that was not yet
      replaced is as it was.
    """
    folder = targets[0].parent
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder, prefix='.spectral-') as tmp:
        copies = [Path(tmp) / target.name for target in targets]
        for source, copy in zip(sources, copies):
            shutil.copyfile(source, copy)
        for copy, target in zip(copies, targets):
            os.replace(copy, target)


def seed_from_cache(cache_dir: Path | str, key: str, out_dir: Path | str) -> bool:
    """Copy a cached spectral file pair into a run's output folder.

    Parameters
    ----------
    - cache_dir (Path | str): Folder holding cached entries.
    - key (str): Key from `cache_key`.
    - out_dir (Path | str): The run's output folder.

    Returns
    ----------
    - bool: True if the run can now use `runtime.sf` as-is. False on a miss, or
      on any error: a cache that cannot be read is a slower run, never a failed
      one, so the caller falls back to building the file. AGNI removes a pair that
      is in `out_dir` before it builds its own.
    """
    entries = _entry_paths(cache_dir, key)
    try:
        if not all(entry.is_file() for entry in entries):
            return False
        _copy_pair(entries, _output_paths(out_dir))
    except OSError as err:
        log.warning(f'Could not seed spectral file from cache: {err}')
        return False

    log.debug(f'Seeded spectral file from cache entry {key}')
    return True


def store_in_cache(cache_dir: Path | str, key: str, out_dir: Path | str) -> bool:
    """Copy a run's prepared spectral file pair into the cache.

    Parameters
    ----------
    - cache_dir (Path | str): Folder holding cached entries.
    - key (str): Key from `cache_key`.
    - out_dir (Path | str): The run's output folder, holding the prepared pair.

    Returns
    ----------
    - bool: True if the entry was stored. False if the run produced no prepared
      file, or the cache could not be written; neither is a fault of the run.
    """
    sources = _output_paths(out_dir)
    try:
        if not all(source.is_file() for source in sources):
            return False
        _copy_pair(sources, _entry_paths(cache_dir, key))
    except OSError as err:
        log.warning(f'Could not store spectral file in cache: {err}')
        return False

    log.debug(f'Stored spectral file in cache as entry {key}')
    return True
