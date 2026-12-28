"""Install the basic inputs of the pinned AGNI checkout for CI.

Each row in ci_agni_data.txt gives the path under AGNI/res, Zenodo record,
DataverseNL file ID and SHA-256 digest of the original file. Keep the gas
archive intact in the cache so the same check covers all its members.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

INPUTS = Path(__file__).with_suffix('.txt')


def _sha256(path: Path) -> str:
    """Return the digest of a file without loading it into memory."""
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_requests(script: Path, manifest: Path = INPUTS) -> None:
    """Check the basic request and its complete list before a cache save."""
    if _sha256(manifest) != 'ef18b2a3a1c0172cf633154d516f66e8c9b523536a8c850b9a9e67b12e1002b4':
        raise ValueError(
            'Check ci_agni_data.txt against the basic request and update its digest'
        )
    if _sha256(script) != '4a81e92d0463d80e1dd50f128108dd89fbf3d87d5f943f2baf21278d576e932b':
        raise ValueError(
            'Compare get_data.sh basic with tools/ci_agni_data.txt and update the script digest'
        )


def _fetch(path: Path, record: str, file_id: str, digest: str, dataverse_first: bool) -> bool:
    """Cache a verified file and return whether to try DataverseNL first for the next file."""
    if path.is_file() and _sha256(path) == digest:
        return dataverse_first
    urls = (
        f'https://dataverse.nl/api/access/datafile/{file_id}',
        f'https://zenodo.org/records/{record}/files/{path.name}',
    )
    if not dataverse_first:
        urls = urls[::-1]
    seconds = {'.zip': 600, '.sf_k': 120}.get(path.suffix, 30)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        target = Path(temp) / path.name
        for url in urls:
            try:
                subprocess.run(
                    ['curl', '-fsSL', '--connect-timeout', '10', '--output', target, url],
                    check=True,
                    timeout=seconds,
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                # curl reports a connection timeout with exit code 28.
                if isinstance(exc, subprocess.TimeoutExpired) or exc.returncode == 28:
                    dataverse_first = not dataverse_first
                print(f'{url} failed with {exc}', flush=True)
                continue
            if _sha256(target) == digest:
                target.replace(path)
                return dataverse_first
            print(f'Wrong checksum for {url}', flush=True)
    raise RuntimeError(f'Neither source supplied a valid {path.name}')


def install(cache: Path, resources: Path, manifest: Path) -> None:
    """Check all input files and install only the listed paths in AGNI."""
    dataverse_first = os.environ.get('DATAVERSE_FIRST') != 'false'
    for line in manifest.read_text().splitlines():
        relative, record, file_id, digest = line.split()
        path = cache / relative
        target = resources / relative
        dataverse_first = _fetch(path, record, file_id, digest, dataverse_first)
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.name == 'gases.zip':
            with ZipFile(path) as archive:
                archive.getinfo('H2O.nc')
                for name in archive.namelist():
                    if name not in {'_readme.txt', 'MANIFEST.TXT'}:
                        archive.extract(name, target.parent)
        else:
            shutil.copyfile(path, target)


if __name__ == '__main__':
    check_requests(Path('AGNI/src/get_data.sh'))
    install(Path.home() / '.cache/proteus-agni', Path('AGNI/res'), INPUTS)
