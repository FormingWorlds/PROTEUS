"""Print the version, the commit and the folder of each module that this Python environment loads.

A module from a release, or from a copy of a source tree, has no commit. One from a git clone, as the install scripts and paired
branches make it, shows the commit of that clone, with ``+changes`` when tracked files of the
clone differ from it. One that pip installed from a git address shows the commit of that install.

Usage: ``python tools/show_module_versions.py``
"""

from __future__ import annotations

import os
from importlib.util import find_spec
from pathlib import Path

from proteus import doctor

ROOT = Path(__file__).resolve().parents[1]
DISTRIBUTIONS = (*doctor.PYTHON_PACKAGES, *doctor.STANDARD_MODULE_PACKAGES, 'boreas')


def loaded_folder(distribution: str) -> str:
    """Folder of the package that an import loads for a distribution, '' without one."""
    name = {'fwl-io': 'fwl_io'}.get(distribution, distribution.removeprefix('fwl-'))
    spec = find_spec(name)
    return str(Path(spec.origin).parent) if spec and spec.origin else ''


def clone_commit(folder: str) -> str:
    """Commit of the git clone that tracks a folder, '' when no clone does."""
    if doctor._git_stdout(folder, 'ls-files', '--error-unmatch', '.') is None:
        return ''
    changes = doctor._git_stdout(folder, 'status', '--porcelain', '--untracked-files=no')
    return f'{doctor._git_head(folder)}{"+changes" if changes else ""}'


def describe(distribution: str) -> str:
    """One line for a Python package: name, installed version, commit and loaded folder."""
    version = doctor._installed_version(distribution)
    if version is None:
        return f'{distribution}: not installed'
    folder = loaded_folder(distribution)
    record = doctor._direct_url_info(distribution).get('vcs_info', {})
    commit = (folder and clone_commit(folder)) or record.get('commit_id', 'no commit')
    return f'{distribution}: {version}, {commit}, {folder or "no folder"}'


def main() -> None:
    """Print one line for each module."""
    for distribution in DISTRIBUTIONS:
        print(describe(distribution))
    folders = {name: ROOT / name for name in ('AGNI', 'Obliqua')}
    folders['SOCRATES'] = Path(os.environ.get('RAD_DIR') or ROOT / 'socrates')
    for name, folder in folders.items():
        print(f'{name}: {clone_commit(str(folder)) or "no commit"}, {folder}')


if __name__ == '__main__':
    main()
