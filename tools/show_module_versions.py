"""Print the version, the commit and the folder of each module that this Python environment loads.

A module from a release has no commit. A module from a git clone, as the install scripts and
paired branches make it, shows the commit of that clone, with ``+changes`` when tracked files
of the clone differ from it. AGNI and SOCRATES are folders of the PROTEUS repository.

Usage: ``python tools/show_module_versions.py``
"""

from __future__ import annotations

import subprocess
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = (
    'aragog',
    'atmodeller',
    'calliope',
    'fwl_io',
    'janus',
    'mors',
    'vulcan',
    'zalmoxis',
    'zephyrus',
)
FOLDERS = ('AGNI', 'socrates')


def _git(folder: Path, *command: str) -> str:
    """Output of a git command in a folder, '' when it fails."""
    out = subprocess.run(['git', '-C', str(folder), *command], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else ''


def clone_commit(folder: Path) -> str:
    """Commit of the git clone that holds `folder`; 'release' outside a clone of its own."""
    top = _git(folder, 'rev-parse', '--show-toplevel')
    if not top or Path(top).resolve() == ROOT:
        return 'release'
    changes = _git(folder, 'status', '--porcelain', '--untracked-files=no')
    return _git(folder, 'rev-parse', 'HEAD') + ('+changes' if changes else '')


def describe(package: str) -> str:
    """One line for a Python package: name, version, commit and folder."""
    spec = find_spec(package)
    if spec is None:
        return f'{package}: not installed'
    folder = Path(spec.origin).resolve().parent
    name = package if package.startswith('fwl') else f'fwl-{package}'
    return f'{package}: {metadata.version(name)} {clone_commit(folder)} {folder}'


def main() -> None:
    """Print one line for each module."""
    for package in PACKAGES:
        print(describe(package))
    for name in FOLDERS:
        folder = ROOT / name
        print(
            f'{name}: {clone_commit(folder)} {folder}' if folder.is_dir() else f'{name}: none'
        )


if __name__ == '__main__':
    main()
