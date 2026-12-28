"""The install scripts never delete a folder they cannot vouch for: they move it aside.

Source under test: ``make_room`` in ``tools/_get_common.sh`` and its callers
``get_socrates.sh``, ``get_lavatmos.sh``, ``get_thermoenginelite.sh``, ``get_spider.sh``,
``get_prt.sh`` and ``get_petsc.sh``. Each script runs whole in a throwaway PROTEUS root.
A clean clone of the pinned url is replaced as before; any other folder (the user's files,
a clone with local changes, a clone of another repository, an earlier PETSc tree) is moved to
``<path>.kept-<date>-<pid>``, named in one printed line, and the install goes on into the
original path. A symbolic link, or a move that fails, stops the script with the path unchanged.
Git runs with no global or system configuration and cannot look above ``tmp_path``.
"""

from __future__ import annotations

import functools
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from _git_templates import built_once
from helpers import tree_snapshot

from .test_install_scripts import (
    _INSTALL_STUB_COMMANDS,
    COMMON_LIB,
    _fake_checkout,
    _write_stub,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

PRT_URL = 'https://github.com/FormingWorlds/petitRADTRANS.git'
OTHER_URL = 'https://github.com/example/other.git'
KEPT = re.compile(r'moved it to (.+); delete it when you no longer need it$')

# (script, destination, arguments, pin name or literal url; None for the archive installer)
SCRIPTS = (
    ('get_socrates.sh', '{root}/socrates', (), 'socrates'),
    ('get_socrates.sh', '{root}/custom/socrates', ('{root}/custom/socrates',), 'socrates'),
    ('get_lavatmos.sh', '{root}/LavAtmos', (), 'lavatmos'),
    ('get_thermoenginelite.sh', '{root}/ThermoEngineLite', (), 'thermoenginelite'),
    ('get_spider.sh', '{root}/custom/SPIDER', ('{root}/custom/SPIDER',), 'spider'),
    ('get_prt.sh', '{cwd}/prt', (), PRT_URL),
    ('get_petsc.sh', '{root}/custom/petsc', ('{root}/custom/petsc',), None),
)
SCRIPT_IDS = ('socrates', 'socrates custom path', 'lavatmos', 'thermoenginelite', 'spider')
SCRIPT_IDS += ('prt', 'petsc')
GIT_SCRIPTS = [s for s in SCRIPTS if s[3] is not None]
MOVE_CASES = ('user folder', 'path with a space', 'dirty clone', 'other repository')


def _env(tmp_path):
    """Environment with no inherited git state, a scratch HOME and no git look-up above tmp_path."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    for name in ('BASH_ENV', 'ENV', 'CPATH', 'PYTHON_JULIAPKG_EXE', 'SPIDER_GIT_URL'):
        env.pop(name, None)
    env.pop('SPIDER_GIT_REF', None)
    home = tmp_path / 'home'
    home.mkdir(exist_ok=True)
    (home / '.gitconfig').write_text('')
    env.update(
        HOME=str(home),
        GIT_CONFIG_GLOBAL=str(home / '.gitconfig'),
        GIT_CONFIG_NOSYSTEM='1',
        GIT_CEILING_DIRECTORIES=str(tmp_path),
        GIT_ALLOW_PROTOCOL='file',
    )
    return env


def _git(env, cwd, *args):
    """Run the real git for a fixture, in the isolated environment."""
    subprocess.run(
        ['git', '-c', 'user.email=t@e.st', '-c', 'user.name=t', *args],
        cwd=cwd,
        env=env,
        check=True,
        capture_output=True,
    )


def _norm(path):
    """``path`` with its parent folder resolved and the last component kept as it is."""
    path = os.path.normpath(path)
    return os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))


@functools.cache
def _pin_url(pin):
    """Return the url the script clones: the pin in pyproject.toml, or a literal url."""
    if pin is None or pin.startswith('https://'):
        return pin
    return subprocess.run(
        [sys.executable, str(COMMON_LIB.parent / '_module_pins.py'), pin, 'url'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@built_once
def _clean_clone(folder):
    """Fill ``folder`` with a clean clone, on main, of a repository of 1 commit at PRT_URL."""
    with tempfile.TemporaryDirectory() as scratch:
        env, upstream = _env(Path(scratch)), Path(scratch) / 'upstream'
        upstream.mkdir()
        _git(env, upstream, 'init', '-q', '-b', 'main')
        (upstream / 'setup.py').write_text('# tracked\n')
        (upstream / 'make').mkdir()
        (upstream / 'make' / 'Mk_cmd').write_text('# build config\n')
        _git(env, upstream, 'add', 'setup.py', 'make/Mk_cmd')
        _git(env, upstream, 'commit', '-q', '-m', 'c1')
        _git(env, folder, 'clone', '-q', str(upstream), '.')
        _git(env, folder, 'remote', 'set-url', 'origin', PRT_URL)


def _make_own(env, dest, url, origin=None):
    """Make ``dest`` a clean clone whose origin is ``origin`` or ``url``; an earlier PETSc tree
    when ``url`` is None."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if url is None:
        dest.mkdir()
        (dest / 'setup.py').write_text('# an earlier build\n')
        return
    _clean_clone(dest)
    config = dest / '.git' / 'config'
    config.write_text(config.read_text().replace(PRT_URL, origin or url))
    # A copy has new inodes; the index records them, as after a real clone.
    _git(env, dest, 'update-index', '--refresh')


def _make_case(env, tmp_path, case, dest, url):
    """Build the destination of ``case``; return the folder whose content must survive."""
    if case in ('user folder', 'path with a space'):
        dest.mkdir(parents=True)
        (dest / 'notes.txt').write_text('my own work\n')
        return dest
    if case == 'symlink':
        target = tmp_path / 'elsewhere'
        _make_own(env, target, url)
        (target / 'notes.txt').write_text('my own work\n')
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(target)
        return target
    if case == 'empty folder':
        dest.mkdir(parents=True)
        return None
    if case == 'nothing':
        return None
    if case.startswith('own clone'):
        _make_own(env, dest, url, origin=case.partition(' at ')[2])
        return dest
    if case == 'other repository':
        _make_own(env, dest, OTHER_URL)
        return dest
    if case == 'build config change':
        _make_own(env, dest, url)
        (dest / 'make' / 'Mk_cmd').write_text('# written by configure\n')
        return dest
    _make_own(env, dest, url)
    (dest / 'setup.py').write_text('# my change\n')
    return dest


def _write_stubs(stubs, failing_move=False, failing_clone=False):
    """Stub every tool that fetches, builds or installs; log clones, downloads and pip installs.
    With ``failing_move`` a move to a ``.kept-`` name fails, with ``failing_clone`` a clone fails."""
    stubs.mkdir()
    real_git = shutil.which('git')
    clone = {False: f'exec "{real_git}" init -q "${{@: -1}}"', 'empty': 'exit 0'}.get(
        failing_clone, 'exit 1'
    )
    _write_stub(
        stubs,
        'git',
        '#!/bin/bash\nif [ "$1" = clone ]; then { printf %s git; printf " %q" "$@"; echo; } >> "$STUB_LOG"; '
        f'{clone}; fi\nexec "{real_git}" "$@"\n',
    )
    _write_stub(
        stubs,
        'python',
        '#!/bin/bash\nif [ "$1" = -m ] && [ "$2" = pip ]; then echo "pip $*" >> "$STUB_LOG"; '
        'exit 0; fi\nif [ "$1" = - ]; then cat >> "$STUB_LOG.py"; exit 1; fi\n'
        f'exec "{sys.executable}" "$@"\n',
    )
    for name in ('curl', 'pip'):
        _write_stub(
            stubs,
            name,
            f'#!/bin/bash\n{{ printf %s {name}; printf " %q" "$@"; echo; }} >> "$STUB_LOG"\nexit 1\n',
        )
    _write_stub(stubs, 'ssh', '#!/bin/bash\nexit 255\n')
    real_realpath = shutil.which('realpath')
    _write_stub(
        stubs,
        'realpath',
        '#!/bin/bash\nprintf "%s\\n" "$@" >> "$STUB_LOG.realpath"\n'
        + (f'exec "{real_realpath}" "$@"\n' if real_realpath else 'exit 1\n'),
    )
    if failing_move:
        real_mv = shutil.which('mv')
        _write_stub(
            stubs,
            'mv',
            f'#!/bin/bash\ncase "$*" in *.kept-*) echo "mv: denied" >&2; exit 1;; esac\n'
            f'exec "{real_mv}" "$@"\n',
        )
    for command in _INSTALL_STUB_COMMANDS:
        if command != 'pip':
            _write_stub(stubs, command, '#!/bin/bash\nexit 0\n')


def _run(tmp_path, case, script, dest_tpl, argv, pin, failing_move=False, failing_clone=False):
    """Run ``script`` whole against the destination of ``case`` with stubbed tools."""
    env = _env(tmp_path)
    base = tmp_path / ('with space' if case == 'path with a space' else 'plain')
    base.mkdir()
    root = _fake_checkout(base)
    cwd = base / 'cwd'
    cwd.mkdir()
    url = _pin_url(pin)
    dest = Path(dest_tpl.format(root=root, cwd=cwd))
    kept = _make_case(env, tmp_path, case, dest, url)
    before = tree_snapshot(kept) if kept is not None else None
    _write_stubs(tmp_path / 'stubs', failing_move, failing_clone)
    log = tmp_path / 'calls.log'
    log.write_text('')
    env.update(
        PATH=f'{tmp_path / "stubs"}:{os.environ["PATH"]}',
        STUB_LOG=str(log),
        FWL_DATA=str(tmp_path / 'fwl_data'),
        CONDA_PREFIX=str(root / 'conda'),
        GSL_SYS_INCLUDE=str(tmp_path / 'no_usr_include'),
        GSL_LOCAL_INCLUDE=str(tmp_path / 'no_usr_local_include'),
        RAD_DIR='',
        LAVA_DIR='',
    )
    res = subprocess.run(
        ['bash', str(root / 'tools' / script), *(a.format(root=root) for a in argv)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=25,
    )
    return res, dest, before, log.read_text().splitlines()


def _resolved(tmp_path):
    """The arguments of every realpath call of the script, one per line."""
    log = tmp_path / 'calls.log.realpath'
    return log.read_text().splitlines() if log.exists() else []


def _fetch_target(calls, cwd):
    """Return the destination of the first clone or download in ``calls``, normalised; a relative
    destination is taken from the working folder ``cwd`` of the script."""
    for line in calls:
        words = shlex.split(line)
        if words[:2] == ['git', 'clone']:
            return _norm(os.path.join(cwd, words[-1]))
        if words[0] == 'curl':
            return _norm(os.path.join(cwd, os.path.dirname(words[words.index('-o') + 1])))
    return None


def _kept_paths(res, dest):
    """The folders that the printed lines name as moved, resolved against the parent of ``dest``."""
    names = [m.group(1) for ln in res.stdout.splitlines() if (m := KEPT.search(ln))]
    return [Path(_norm(n if os.path.isabs(n) else dest.parent / n)) for n in names]


def _siblings_kept(dest):
    """Every ``<dest>.kept-*`` folder beside ``dest``."""
    return sorted(dest.parent.glob(f'{dest.name}.kept-*'))


def _assert_moved(res, dest, before, calls):
    """The content is at the one printed place, named <dest>.kept-<date>-<pid>, and the install
    fetched the module into ``dest`` itself."""
    kept = _kept_paths(res, dest)
    assert len(kept) == 1, res.stdout + res.stderr
    assert re.fullmatch(re.escape(dest.name) + r'\.kept-\d{8}-\d{6}-\d+', kept[0].name)
    assert _siblings_kept(dest) == [Path(_norm(kept[0]))]
    assert tree_snapshot(kept[0]) == before
    assert _fetch_target(calls, dest.parent) == _norm(dest), calls
    assert dest.is_dir() and not dest.is_symlink()  # the new install stays in place
    return kept[0]


@pytest.mark.parametrize('case', MOVE_CASES)
@pytest.mark.parametrize(('script', 'dest', 'argv', 'pin'), SCRIPTS, ids=SCRIPT_IDS)
def test_a_folder_the_script_cannot_vouch_for_is_moved_aside(
    tmp_path, script, dest, argv, pin, case
):
    """The user's files, local changes or a clone of another repository survive byte for byte at
    the printed place, and the install goes on into the original path."""
    res, path, before, calls = _run(tmp_path, case, script, dest, argv, pin)
    kept = _assert_moved(res, path, before, calls)
    assert kept.parent == Path(_norm(path)).parent
    assert not (path / 'notes.txt').exists()  # the user's files left the install path


@pytest.mark.parametrize(('script', 'dest', 'argv', 'pin'), SCRIPTS, ids=SCRIPT_IDS)
def test_a_symbolic_link_stops_the_script(tmp_path, script, dest, argv, pin):
    """A symbolic link is neither followed nor removed: the script stops before any fetch, and
    the link and the folder it points to stay as they were."""
    res, path, before, calls = _run(tmp_path, 'symlink', script, dest, argv, pin)
    assert res.returncode == 1, res.stdout + res.stderr
    shown = re.search(r'ERROR: (.+) is a symbolic link', res.stderr).group(1)
    assert _norm(os.path.join(tmp_path / 'plain' / 'cwd', shown)) == _norm(path), res.stderr
    assert os.readlink(path) == str(tmp_path / 'elsewhere')
    assert tree_snapshot(tmp_path / 'elsewhere') == before
    assert calls == [], calls
    assert _siblings_kept(path) == []


@pytest.mark.parametrize(('script', 'dest', 'argv', 'pin'), SCRIPTS, ids=SCRIPT_IDS)
def test_a_failed_move_stops_the_script_with_the_folder_in_place(
    tmp_path, script, dest, argv, pin
):
    """When the folder cannot be moved aside, the script stops before any fetch and the user's
    files stay where they were."""
    res, path, before, calls = _run(
        tmp_path, 'user folder', script, dest, argv, pin, failing_move=True
    )
    assert res.returncode == 1, res.stdout + res.stderr
    assert f'cannot move {path.name}' in res.stderr or f'cannot move {path}' in res.stderr, (
        res.stderr
    )
    assert tree_snapshot(path) == before
    assert calls == [], calls


@pytest.mark.parametrize(('script', 'dest', 'argv', 'pin'), SCRIPTS, ids=SCRIPT_IDS)
def test_an_empty_folder_is_used_as_it_is(tmp_path, script, dest, argv, pin):
    """An empty destination holds nothing to keep: the module is fetched into that path and no
    folder is moved aside."""
    res, path, _, calls = _run(tmp_path, 'empty folder', script, dest, argv, pin)
    assert _fetch_target(calls, path.parent) == _norm(path), res.stdout + res.stderr
    assert _kept_paths(res, path) == []
    assert _siblings_kept(path) == []


@pytest.mark.parametrize(
    'origin',
    ('own clone', 'own clone at git@github.com:FormingWorlds/{repo}'),
    ids=('https origin', 'SSH origin'),
)
@pytest.mark.parametrize(('script', 'dest', 'argv', 'pin'), GIT_SCRIPTS, ids=SCRIPT_IDS[:-1])
def test_a_clean_clone_of_the_pinned_url_is_replaced(tmp_path, script, dest, argv, pin, origin):
    """A clean clone of the pinned url, in its https or SSH form, is the script's own
    installation: it is deleted and fetched again into the same path, with nothing kept."""
    repo = _pin_url(pin).removeprefix('https://github.com/FormingWorlds/')
    res, path, _, calls = _run(tmp_path, origin.format(repo=repo), script, dest, argv, pin)
    assert _fetch_target(calls, path.parent) == _norm(path), res.stdout + res.stderr
    assert not (path / 'setup.py').exists()
    assert _kept_paths(res, path) == []
    assert _siblings_kept(path) == []


def test_an_earlier_petsc_tree_is_moved_aside(tmp_path):
    """The PETSc script has no clone to compare with, so an earlier tree is moved aside, not
    deleted, and the archive is fetched into the original path."""
    script, dest, argv, pin = SCRIPTS[-1]
    res, path, before, calls = _run(tmp_path, 'own clone', script, dest, argv, pin)
    kept = _assert_moved(res, path, before, calls)
    assert (kept / 'setup.py').read_text() == '# an earlier build\n'
    assert not (path / 'setup.py').exists()


@pytest.mark.parametrize('case', ('dirty clone', 'user folder', 'other repository'))
@pytest.mark.parametrize(
    ('script', 'dest', 'argv', 'pin'),
    [s for s in GIT_SCRIPTS if s[0] != 'get_prt.sh'],
    ids=SCRIPT_IDS[:5],
)
def test_force_discards_local_work_but_never_a_users_folder(
    tmp_path, script, dest, argv, pin, case
):
    """--force deletes a clone of the pinned url with local changes, as before; a folder that is
    no such clone, a clone of another repository included, is still moved aside."""
    res, path, before, calls = _run(tmp_path, case, script, dest, (*argv, '--force'), pin)
    if case == 'dirty clone':
        assert _fetch_target(calls, path.parent) == _norm(path), res.stdout + res.stderr
        assert not (path / 'setup.py').exists()
        assert _siblings_kept(path) == []
    else:
        _assert_moved(res, path, before, calls)


@pytest.mark.parametrize(('script', 'dest', 'argv', 'pin'), SCRIPTS[:2], ids=SCRIPT_IDS[:2])
def test_socrates_counts_its_regenerated_build_config_as_no_local_work(
    tmp_path, script, dest, argv, pin
):
    """A SOCRATES clone whose only change is make/Mk_cmd, which configure writes on every build,
    is replaced like a clean clone; nothing is moved aside."""
    res, path, _, calls = _run(tmp_path, 'build config change', script, dest, argv, pin)
    assert _fetch_target(calls, path.parent) == _norm(path), res.stdout + res.stderr
    assert not (path / 'make' / 'Mk_cmd').exists()
    assert _siblings_kept(path) == []


@pytest.mark.parametrize('mode', (True, 'empty'), ids=('clone fails', 'clone makes no folder'))
def test_prt_stops_after_a_failed_clone(tmp_path, mode):
    """A failed petitRADTRANS clone, or one that leaves no folder to enter, stops the script
    before it installs anything from the working folder."""
    script, dest, argv, pin = SCRIPTS[5]
    res, path, _, calls = _run(
        tmp_path, 'empty folder', script, dest, argv, pin, failing_clone=mode
    )
    assert res.returncode == 1, res.stdout + res.stderr
    assert ('git clone failed' in res.stderr) == (mode is True), res.stderr
    assert not any('-e' in shlex.split(c) for c in calls), calls


def test_prt_keeps_a_folder_at_the_path_of_its_config_file(tmp_path):
    """A folder where petitRADTRANS keeps its config file is not deleted with its content."""
    script, dest, argv, pin = SCRIPTS[5]
    folder = tmp_path / 'home' / '.petitradtrans' / 'petitradtrans_config_file.ini'
    folder.mkdir(parents=True)
    (folder / 'mine.txt').write_text('my own work\n')
    _, path, _, calls = _run(tmp_path, 'empty folder', script, dest, argv, pin)
    assert _fetch_target(calls, path.parent) == _norm(path), calls
    run_after_config = 'from petitRADTRANS.radtrans import Radtrans'
    assert run_after_config in (tmp_path / 'calls.log.py').read_text()  # past the config step
    assert (folder / 'mine.txt').read_text() == 'my own work\n'


def _helper(tmp_path, body, extra_env=None):
    """Run ``body`` in bash in ``tmp_path`` with the shipped helper library sourced."""
    script = f'source {shlex.quote(str(COMMON_LIB))} || exit 1\n{body}\n'
    env = {**_env(tmp_path), **(extra_env or {})}
    return subprocess.run(
        ['bash', '-c', script], cwd=tmp_path, capture_output=True, text=True, env=env
    )


def test_the_helper_strips_one_trailing_slash_and_keeps_a_relative_name(tmp_path):
    """``make_room prt/`` moves the folder ``prt`` to a sibling, not into itself, and prints the
    new name relative to the working folder, as it was given."""
    (tmp_path / 'prt').mkdir()
    (tmp_path / 'prt' / 'notes.txt').write_text('mine\n')
    res = _helper(tmp_path, f'make_room prt/ get_prt.sh "{PRT_URL}"')
    assert res.returncode == 0, res.stderr
    assert re.fullmatch(r'prt\.kept-\d{8}-\d{6}-\d+', KEPT.search(res.stdout).group(1))
    kept = _kept_paths(res, tmp_path / 'prt')
    assert len(kept) == 1 and kept[0].parent == Path(_norm(tmp_path))
    assert (kept[0] / 'notes.txt').read_text() == 'mine\n'
    assert not (tmp_path / 'prt').exists()


def test_a_symbolic_link_behind_several_trailing_slashes_stops(tmp_path):
    """``sym//`` is still the link ``sym``: neither the link nor the clean clone it points to,
    with a file git does not track, is removed."""
    target = tmp_path / 'target'
    _make_own(_env(tmp_path), target, PRT_URL)
    (target / 'notes.txt').write_text('mine\n')
    (tmp_path / 'sym').symlink_to(target)
    res = _helper(tmp_path, f'make_room sym// get_prt.sh "{PRT_URL}"')
    assert res.returncode == 1, res.stdout
    assert 'sym is a symbolic link' in res.stderr
    assert (tmp_path / 'sym').is_symlink()
    assert (target / 'notes.txt').read_text() == 'mine\n'


def test_a_folder_with_an_empty_git_folder_inside_a_clean_clone_is_moved(tmp_path):
    """An empty ``.git`` makes git answer for the clone around the folder; the folder is not that
    clone, so it is moved aside, not deleted."""
    outer = tmp_path / 'outer'
    _make_own(_env(tmp_path), outer, PRT_URL)
    (outer / 'child' / '.git').mkdir(parents=True)
    (outer / 'child' / 'mine.txt').write_text('mine\n')
    child = shlex.quote(str(outer / 'child'))
    res = _helper(tmp_path, f'make_room {child} get_prt.sh "{PRT_URL}"')
    assert res.returncode == 0, res.stderr
    kept = _kept_paths(res, outer / 'child')
    assert len(kept) == 1, res.stdout
    assert (kept[0] / 'mine.txt').read_text() == 'mine\n'


@pytest.mark.parametrize('flag', ('', '--force'), ids=('default', 'force'))
def test_a_clone_with_a_linked_worktree_keeps_its_detached_commit(tmp_path, flag):
    """The linked worktree can recover its local commit from the saved clone."""
    env = _env(tmp_path)
    dest = tmp_path / 'module'
    linked = tmp_path / 'linked'
    _make_own(env, dest, PRT_URL)
    _git(env, dest, 'worktree', 'add', '-q', '--detach', str(linked))
    (linked / 'notes').write_text('local work')
    _git(env, linked, 'add', 'notes')
    _git(env, linked, 'commit', '-qm', 'Save notes')

    res = _helper(
        tmp_path, f'get_parse_args {flag}; make_room module get_spider.sh "{PRT_URL}"'
    )
    assert res.returncode == 0, res.stderr
    kept = _kept_paths(res, dest)
    assert len(kept) == 1 and not dest.exists(), res.stdout
    _git(env, kept[0], 'worktree', 'repair')
    _git(env, linked, 'cat-file', '-e', 'HEAD:notes')


@pytest.mark.parametrize('flag', ('', '--force'), ids=('default', 'force'))
def test_a_symbolic_link_to_another_git_directory_preserves_local_files(tmp_path, flag):
    """A matching origin reached through a .git link cannot authorise deletion."""
    dest = tmp_path / 'module'
    _make_own(_env(tmp_path), dest, PRT_URL)
    git_dir = (dest / '.git').rename(tmp_path / 'metadata')
    (dest / '.git').symlink_to(git_dir)
    (dest / 'notes').write_text('local work')

    res = _helper(
        tmp_path, f'get_parse_args {flag}; make_room module get_spider.sh "{PRT_URL}"'
    )
    assert res.returncode == 0, res.stderr
    kept = _kept_paths(res, dest)
    assert len(kept) == 1 and not dest.exists(), res.stdout
    assert (kept[0] / '.git').readlink() == git_dir
    assert (kept[0] / 'notes').read_text() == 'local work'


def test_prt_ignores_exported_get_force(tmp_path, monkeypatch):
    """An exported get_force cannot discard a local change to petitRADTRANS."""
    monkeypatch.setenv('get_force', 'true')
    res, path, before, calls = _run(tmp_path, 'dirty clone', *SCRIPTS[5])
    kept = _assert_moved(res, path, before, calls)
    assert (kept / 'setup.py').read_text() == '# my change\n'
    assert not (path / 'setup.py').exists()


def test_a_failed_delete_stops_the_script(tmp_path):
    """When the clean clone cannot be deleted in full, the script stops instead of installing
    into what is left."""
    _make_own(_env(tmp_path), tmp_path / 'prt', PRT_URL)
    body = f'rm() {{ return 1; }}\nmake_room prt get_prt.sh "{PRT_URL}"\necho GOES_ON'
    res = _helper(tmp_path, body)
    assert res.returncode == 1, res.stdout
    assert 'could not delete all of prt' in res.stderr
    assert 'GOES_ON' not in res.stdout
    assert (tmp_path / 'prt' / 'setup.py').exists()


@pytest.mark.parametrize('kind', ('folder', 'dangling link', 'file and dangling link'))
def test_an_occupied_kept_name_stops_the_script(tmp_path, kind):
    """A path that already has the kept name is never moved into or over: the script stops and
    both stay as they were; a file would replace a dangling link, a folder would not."""
    mine = (
        tmp_path / 'user'
        if kind == 'file and dangling link'
        else tmp_path / 'user' / 'mine.txt'
    )
    mine.parent.mkdir(exist_ok=True)
    mine.write_text('mine\n')
    body = (
        'date() { echo 20260101-000000; }\n'
        + ('mkdir' if kind == 'folder' else 'ln -s nowhere')
        + ' "user.kept-20260101-000000-$$"\n'
        f'make_room user get_prt.sh "{PRT_URL}"\necho GOES_ON'
    )
    res = _helper(tmp_path, body)
    assert res.returncode == 1, res.stdout
    assert 'cannot move user aside' in res.stderr
    assert 'GOES_ON' not in res.stdout
    assert mine.read_text() == 'mine\n'
    (name,) = [n for n in os.listdir(tmp_path) if n.startswith('user.kept-')]
    occupied = tmp_path / name
    assert occupied.is_symlink() if kind != 'folder' else list(occupied.iterdir()) == []


def test_sourcing_the_helpers_unsets_the_git_variables(tmp_path):
    """GIT_CONFIG, GIT_DIR and GIT_WORK_TREE from the caller's shell do not reach the git calls."""
    names = ('GIT_CONFIG', 'GIT_DIR', 'GIT_WORK_TREE')
    body = 'for v in GIT_CONFIG GIT_DIR GIT_WORK_TREE; do echo "$v=${!v-unset}"; done'
    res = _helper(tmp_path, body, {n: str(tmp_path / 'elsewhere') for n in names})
    assert res.returncode == 0, res.stderr
    assert res.stdout.split() == [f'{n}=unset' for n in names], res.stdout + res.stderr


@pytest.mark.parametrize('kind', ('linked worktree', 'separate git folder'))
def test_a_dirty_clone_whose_git_entry_is_a_file_is_moved(tmp_path, kind):
    """A checkout of the pinned url whose ``.git`` is a file, with a changed tracked file, holds
    local work: it is moved aside, not deleted."""
    env = _env(tmp_path)
    main = tmp_path / 'main'
    _make_own(env, main, PRT_URL)
    dest = tmp_path / 'prt'
    if kind == 'linked worktree':
        _git(env, main, 'worktree', 'add', '-q', '--detach', str(dest))
    else:
        gitdir = str(tmp_path / 'gitdir')
        _git(env, tmp_path, 'clone', '-q', '--separate-git-dir', gitdir, str(main), 'prt')
        _git(env, dest, 'remote', 'set-url', 'origin', PRT_URL)
    assert (dest / '.git').is_file()
    (dest / 'setup.py').write_text('# my change\n')
    res = _helper(tmp_path, f'make_room prt get_prt.sh "{PRT_URL}"')
    assert res.returncode == 0, res.stderr
    kept = _kept_paths(res, dest)
    assert len(kept) == 1, res.stdout
    assert (kept[0] / 'setup.py').read_text() == '# my change\n'
    assert not dest.exists()  # moved, not copied


@pytest.mark.parametrize('case', ('user folder', 'symlink'))
@pytest.mark.parametrize('script', ('get_socrates.sh', 'get_petsc.sh'))
def test_a_path_with_a_dotdot_component_is_refused(tmp_path, script, case):
    """``absent/../<name>`` would name another folder after a resolve than before it: the script
    stops before anything resolves it, names the path, and changes nothing."""
    _, dest, _, pin = next(s for s in SCRIPTS[1:] if s[0] == script)
    name = Path(dest).name
    argv = (f'{{root}}/custom/absent/../{name}',)
    res, path, before, calls = _run(tmp_path, case, script, dest, argv, pin)
    assert res.returncode == 1, res.stdout + res.stderr
    assert re.search(
        rf"ERROR: \S+/custom/absent/\.\./{name} has a '\.\.' component", res.stderr
    )
    assert calls == [], calls
    assert [a for a in _resolved(tmp_path) if 'absent' in a] == []  # refused before a resolve
    assert _siblings_kept(path) == []
    assert tree_snapshot(tmp_path / 'elsewhere' if case == 'symlink' else path) == before


@pytest.mark.parametrize('path', ('../prt', 'a/../prt', 'prt/..', 'prt/../'))
def test_the_helper_refuses_a_dotdot_component(tmp_path, path):
    """make_room refuses a path with a ``..`` component anywhere, naming it, and moves nothing."""
    (tmp_path / 'a').mkdir()
    (tmp_path / 'prt').mkdir()
    (tmp_path / 'prt' / 'notes.txt').write_text('mine\n')
    res = _helper(tmp_path, f'make_room {path} get_prt.sh "{PRT_URL}"\necho GOES_ON')
    assert res.returncode == 1, res.stdout
    assert f"ERROR: {path} has a '..' component" in res.stderr
    assert 'GOES_ON' not in res.stdout
    assert (tmp_path / 'prt' / 'notes.txt').read_text() == 'mine\n'
    assert [n for n in os.listdir(tmp_path) if '.kept-' in n] == []


@pytest.mark.parametrize('kind', ('empty folder', 'user folder'))
def test_the_helper_takes_a_name_with_a_leading_dash_as_a_path(tmp_path, kind):
    """A folder named ``-prt`` is a path, not an option: an empty one is used as it is, one with
    files is moved to ``./-prt.kept-...``."""
    (tmp_path / '-prt').mkdir()
    if kind == 'user folder':
        (tmp_path / '-prt' / 'notes.txt').write_text('mine\n')
    res = _helper(tmp_path, f'make_room -prt get_prt.sh "{PRT_URL}"')
    assert res.returncode == 0, res.stderr
    kept = _kept_paths(res, tmp_path / '-prt')
    assert len(kept) == (kind == 'user folder'), res.stdout
    assert not (tmp_path / '-prt').exists()
    if kept:
        assert (kept[0] / 'notes.txt').read_text() == 'mine\n'


@pytest.mark.parametrize('script', ('get_socrates.sh', 'get_petsc.sh'))
def test_an_install_path_with_a_leading_dash_is_a_path(tmp_path, script):
    """An install path ``-name`` relative to the working folder is installed into, with the
    folder there moved aside first, as for any other name."""
    _, _, _, pin = next(s for s in SCRIPTS[1:] if s[0] == script)
    res, path, before, calls = _run(
        tmp_path, 'user folder', script, '{cwd}/-mod', ('-mod',), pin
    )
    kept = _assert_moved(res, path, before, calls)
    assert (kept / 'notes.txt').read_text() == 'my own work\n'
    assert not (path / 'notes.txt').exists()  # the user's files left the install path
    resolved = _resolved(tmp_path)
    assert './-mod' in resolved, resolved
    assert [a for a in resolved if a.startswith('-')] == []  # never an option to realpath


def test_petsc_stops_when_the_folder_of_its_install_path_is_missing(tmp_path):
    """A PETSc install path in a folder that does not exist stops the script with the path named,
    and creates no folder."""
    script, dest, _, pin = SCRIPTS[-1]
    argv = ('{root}/custom/none/petsc',)
    res, path, _, calls = _run(tmp_path, 'nothing', script, dest, argv, pin)
    assert res.returncode == 1, res.stdout + res.stderr
    assert re.search(
        r'ERROR: \S+/custom/none, the folder of \S+/custom/none/petsc,', res.stderr
    )
    assert calls == [], calls
    assert not (path.parent / 'none').exists()
