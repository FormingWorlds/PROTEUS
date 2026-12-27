"""Tests of tools/show_module_versions.py, which names the commit of each loaded module."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest
from helpers import PROTEUS_ROOT

sys.path.insert(0, str(PROTEUS_ROOT / 'tools'))
import show_module_versions as show  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.fixture
def clone(tmp_path):
    """Git clone with a package in src/mors, and its commit."""
    folder = tmp_path / 'src' / 'mors'
    folder.mkdir(parents=True)
    (folder / '__init__.py').write_text('')
    git = ['git', '-C', str(tmp_path), '-c', 'user.name=t', '-c', 'user.email=t@t.t']
    for command in (['init', '-q'], ['add', '.'], ['commit', '-qm', 'one']):
        subprocess.run([*git, *command], check=True)
    head = subprocess.run([*git, 'rev-parse', 'HEAD'], capture_output=True, text=True)
    return folder, head.stdout.strip()


def test_a_module_from_a_clone_shows_its_commit_and_its_changes(clone, monkeypatch):
    """The line holds the version of fwl-mors, the commit of the clone and the loaded folder.
    A changed file adds a mark, an untracked file does not."""
    folder, head = clone
    monkeypatch.setattr(
        show, 'find_spec', lambda name: SimpleNamespace(origin=folder / '__init__.py')
    )
    monkeypatch.setattr(show.metadata, 'version', {'fwl-mors': '26.1.2'}.__getitem__)
    (folder / 'new.txt').write_text('untracked')
    assert show.describe('mors') == f'mors: 26.1.2 {head} {folder.resolve()}'
    (folder / '__init__.py').write_text('x = 1')
    assert show.describe('mors') == f'mors: 26.1.2 {head}+changes {folder.resolve()}'


def test_a_folder_without_its_own_clone_is_a_release(tmp_path, clone, monkeypatch):
    """A folder outside git, and one that only the PROTEUS repository itself holds, have no
    commit of a module."""
    folder, _ = clone
    outside = tmp_path.parent / 'site-packages'
    outside.mkdir(exist_ok=True)
    assert show.clone_commit(outside) == 'release'
    monkeypatch.setattr(show, 'ROOT', tmp_path.resolve())
    assert show.clone_commit(folder) == 'release'


def test_every_module_gets_a_line(tmp_path, monkeypatch, capsys):
    """The tool prints each package and folder once, also when it is not there."""
    monkeypatch.setattr(show, 'find_spec', lambda name: None)
    monkeypatch.setattr(show, 'ROOT', tmp_path)
    show.main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1] == 'socrates: none'
    assert [line.split(':')[0] for line in lines] == [*show.PACKAGES, *show.FOLDERS]
    assert {'zephyrus', 'mors', 'calliope', 'janus'} <= set(show.PACKAGES)
