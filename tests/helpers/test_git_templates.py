"""Unit tests for the copied test repositories of `tests/helpers/_git_templates.py`.

Contract clauses exercised:

- The build runs once for each set of arguments, positional or named, and once
  for each function; it runs in an empty folder that is not the folder of a test.
- Every caller gets its own files and its own result, so a change that one test
  makes never reaches another test.
- A clone in the copy fetches from the repository in the same copy, not from the
  template.
- Links, file modes and file times are those of the build.
- A file that is already in the folder is never replaced.
"""

from __future__ import annotations

import importlib.util
import os
import shutil

import pytest
from _git_templates import built_once
from helpers import git

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _commit(repo, name):
    """Add the file ``name`` to ``repo`` in a commit of its own; return the commit."""
    (repo / name).write_text(name)
    git(repo, 'add', name)
    git(repo, 'commit', '-q', '-m', name)
    return git(repo, 'rev-parse', 'HEAD')


def test_build_runs_once_for_each_set_of_arguments(tmp_path):
    """The same arguments share 1 build; another value, or the value by name, has its own."""
    calls = []

    @built_once
    def build(folder, text, end=''):
        calls.append((folder, text, end))
        assert list(folder.iterdir()) == []
        (folder / 'a.txt').write_text(text + end)
        return text + end

    results = [build(tmp_path / str(i), 'one') for i in range(3)]
    results += [build(tmp_path / '3', 'two'), build(tmp_path / '4', 'one', end='!')]
    assert results == ['one', 'one', 'one', 'two', 'one!']
    assert [(text, end) for _, text, end in calls] == [('one', ''), ('two', ''), ('one', '!')]
    assert len({folder for folder, _, _ in calls}) == 3
    assert not any(folder.is_relative_to(tmp_path) for folder, _, _ in calls)
    assert [(tmp_path / str(i) / 'a.txt').read_text() for i in range(5)] == results


def test_functions_of_one_name_do_not_share_a_build(tmp_path):
    """Two local functions with the same name and arguments each keep their own files."""

    def make(text):
        @built_once
        def build(folder):
            (folder / 'a.txt').write_text(text)

        return build

    for name in ('first', 'second'):
        make(name)(tmp_path / name)
    assert (tmp_path / 'first' / 'a.txt').read_text() == 'first'
    assert (tmp_path / 'second' / 'a.txt').read_text() == 'second'


def test_a_change_in_one_copy_does_not_reach_the_next(tmp_path):
    """Commits, files and results that a caller changes stay with that caller."""

    @built_once
    def build(folder):
        git(folder, 'init', '-q', '-b', 'main')
        return {'shas': [_commit(folder, 'a')]}

    first = build(tmp_path / 'first')
    first['shas'].append(_commit(tmp_path / 'first', 'b'))
    second = build(tmp_path / 'second')
    assert second['shas'] == first['shas'][:1]
    assert git(tmp_path / 'second', 'rev-parse', 'HEAD') == second['shas'][0]
    assert git(tmp_path / 'first', 'rev-parse', 'HEAD') == first['shas'][1]
    assert not (tmp_path / 'second' / 'b').exists()
    assert git(tmp_path / 'second', 'status', '--porcelain') == ''


def test_a_clone_in_the_copy_fetches_from_its_own_copy(tmp_path):
    """The remote of a clone names the folder of the copy, so a fetch finds a commit made there."""

    @built_once
    def build(folder):
        remote = folder / 'remote'
        remote.mkdir()
        git(remote, 'init', '-q', '-b', 'main')
        _commit(remote, 'a')
        git(folder, 'clone', '-q', str(remote), 'clone')

    for name in ('first', 'second'):
        build(tmp_path / name)
    clone = tmp_path / 'first' / 'clone'
    assert git(clone, 'remote', 'get-url', 'origin') == str(tmp_path / 'first' / 'remote')
    tip = _commit(tmp_path / 'first' / 'remote', 'b')
    git(clone, 'fetch', '-q')
    assert git(clone, 'rev-parse', 'origin/main') == tip
    other = tmp_path / 'second' / 'clone'
    git(other, 'fetch', '-q')
    assert git(other, 'rev-parse', 'origin/main') != tip


def test_links_modes_and_times_are_kept(tmp_path):
    """A link stays a link, a script stays executable, and the time stays that of the build."""

    @built_once
    def build(folder):
        (folder / 'run.sh').write_text('#!/bin/sh\n')
        (folder / 'run.sh').chmod(0o755)
        os.utime(folder / 'run.sh', (1e9, 1e9))
        (folder / 'link').symlink_to('run.sh')
        (folder / 'broken').symlink_to('nowhere')

    build(tmp_path / 'copy')
    script = tmp_path / 'copy' / 'run.sh'
    assert script.stat().st_mode & 0o777 == 0o755
    assert script.stat().st_mtime == pytest.approx(1e9, abs=1e-3)
    assert os.readlink(tmp_path / 'copy' / 'link') == 'run.sh'
    assert os.readlink(tmp_path / 'copy' / 'broken') == 'nowhere'


def test_a_build_can_use_another_build(tmp_path):
    """A build that copies a second template keeps the files of both."""

    @built_once
    def inner(folder):
        (folder / 'inner.txt').write_text(str(folder))

    @built_once
    def outer(folder):
        inner(folder / 'part')
        (folder / 'outer.txt').write_text(str(folder))

    for name in ('first', 'second'):
        copy = tmp_path / name
        outer(copy)
        assert (copy / 'outer.txt').read_text() == str(copy)
        assert (copy / 'part' / 'inner.txt').read_text() == str(copy / 'part')


@pytest.mark.parametrize('kind', ['file', 'broken link'])
def test_an_existing_file_is_not_replaced(tmp_path, kind):
    """The copy joins the files of the folder, and stops at a name that is already there."""

    @built_once
    def build(folder):
        (folder / 'a.txt').write_text('template')

    (tmp_path / 'own.txt').write_text('mine')
    build(tmp_path)
    assert (tmp_path / 'own.txt').read_text() == 'mine'
    taken = tmp_path / 'taken'
    taken.mkdir()
    if kind == 'file':
        (taken / 'a.txt').write_text('mine')
    else:
        (taken / 'a.txt').symlink_to('nowhere')
    with pytest.raises(shutil.Error, match=r'a\.txt'):
        build(taken)
    if kind == 'file':
        assert (taken / 'a.txt').read_text() == 'mine'
    else:
        assert os.readlink(taken / 'a.txt') == 'nowhere'
        assert not (taken / 'nowhere').exists()


def test_templates_stay_out_of_a_redirected_temporary_folder(tmp_path, monkeypatch, request):
    """A test that redirects the temporary folder keeps it empty, also as the first caller."""
    spec = importlib.util.find_spec('_git_templates')
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    request.addfinalizer(fresh._STORE.cleanup)
    redirected = tmp_path / 'redirected'
    redirected.mkdir()
    monkeypatch.setenv('TMPDIR', str(redirected))
    monkeypatch.setattr('tempfile.tempdir', None)

    @fresh.built_once
    def build(folder):
        (folder / 'a.txt').write_text('a')
        return str(folder)

    assert not build(tmp_path / 'copy').startswith(str(tmp_path))
    assert (tmp_path / 'copy' / 'a.txt').read_text() == 'a'
    assert list(redirected.iterdir()) == []
