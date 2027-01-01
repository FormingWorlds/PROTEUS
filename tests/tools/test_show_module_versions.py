"""Tests of tools/show_module_versions.py, which names the commit of each loaded module."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest
from helpers import PROTEUS_ROOT

sys.path.insert(0, str(PROTEUS_ROOT / 'tools'))
import show_module_versions as show  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]


@pytest.fixture
def clone(tmp_path):
    """Git clone with a tracked package in src/mors, and its commit."""
    folder = tmp_path / 'clone' / 'src' / 'mors'
    folder.mkdir(parents=True)
    (folder / '__init__.py').write_text('')
    git = ['git', '-C', str(tmp_path / 'clone'), '-c', 'user.name=t', '-c', 'user.email=t@t.t']
    for command in (['init', '-q'], ['add', '.'], ['commit', '-qm', 'one']):
        subprocess.run([*git, *command], check=True)
    head = subprocess.run([*git, 'rev-parse', 'HEAD'], capture_output=True, text=True)
    return folder, head.stdout.strip()


@pytest.fixture
def installed(monkeypatch):
    """Function that sets the loaded folder and the install record of every distribution."""

    def put(folder, record=None, version='26.1.2'):
        found = SimpleNamespace(origin=folder and str(folder / '__init__.py'))
        monkeypatch.setattr(show, 'find_spec', {'mors': found, 'fwl_io': found}.get)
        monkeypatch.setattr(show.doctor, '_installed_version', lambda name: version)
        monkeypatch.setattr(show.doctor, '_direct_url_info', lambda name: record or {})

    return put


def test_a_module_from_a_clone_shows_its_commit_and_its_changes(clone, installed, monkeypatch):
    """The commit is that of the clone that holds the loaded folder, also when `GIT_DIR` names
    another repository. A changed file adds a mark, an untracked file does not."""
    folder, head = clone
    installed(folder)
    monkeypatch.setenv('GIT_DIR', str(PROTEUS_ROOT / '.git'))
    (folder / 'new.txt').write_text('untracked')
    assert show.describe('fwl-mors') == f'fwl-mors: 26.1.2, {head}, {folder}'
    (folder / '__init__.py').write_text('x = 1')
    assert show.describe('fwl-mors') == f'fwl-mors: 26.1.2, {head}+changes, {folder}'


def test_a_package_that_no_repository_tracks_shows_no_commit_of_one(clone, installed, tmp_path):
    """A package in `site-packages` has no commit, also inside the folder of an unrelated clone.
    An install from a git address shows the commit of its install record."""
    inside = clone[0].parents[1] / 'env' / 'site-packages' / 'mors'
    outside = tmp_path / 'site-packages' / 'mors'
    for folder in (inside, outside):
        folder.mkdir(parents=True)
        (folder / '__init__.py').write_text('')
        installed(folder)
        assert show.describe('fwl-mors') == f'fwl-mors: 26.1.2, no commit, {folder}'
        assert show.describe('fwl-io') == f'fwl-io: 26.1.2, no commit, {folder}'
        assert show.describe('boreas') == 'boreas: 26.1.2, no commit, no folder'
        installed(folder, {'vcs_info': {'vcs': 'git', 'commit_id': 'abc123'}})
        assert show.describe('fwl-mors') == f'fwl-mors: 26.1.2, abc123, {folder}'


def test_a_module_without_a_loadable_package_gets_a_line(installed):
    """A package without a file (an empty rest of an old install) and a distribution that is not
    installed give a line and no error."""
    installed(None)
    assert show.describe('fwl-mors') == 'fwl-mors: 26.1.2, no commit, no folder'
    installed(None, version=None)
    assert show.describe('fwl-mors') == 'fwl-mors: not installed'


def test_every_module_gets_a_line(clone, installed, monkeypatch, capsys):
    """The tool prints each module once. SOCRATES comes from `RAD_DIR`."""
    folder, head = clone
    installed(None)
    monkeypatch.setenv('RAD_DIR', str(folder))
    show.main()
    lines = capsys.readouterr().out.splitlines()
    assert sorted(line.split(':')[0] for line in lines) == sorted(
        'AGNI Obliqua SOCRATES boreas fwl-aragog fwl-atmodeller fwl-calliope fwl-io fwl-janus '
        'fwl-morrigan fwl-mors fwl-proteus fwl-vulcan fwl-zalmoxis fwl-zephyrus'.split()
    )
    assert f'SOCRATES: {head}, {folder}' in lines
