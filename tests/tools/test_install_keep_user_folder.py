"""The install scripts delete only an installation they made themselves.

Source under test: ``remove_own_install`` in ``tools/_get_common.sh`` and its callers
``get_socrates.sh``, ``get_lavatmos.sh``, ``get_thermoenginelite.sh``, ``get_spider.sh``,
``get_prt.sh`` and ``get_petsc.sh``. Each script runs whole in a throwaway PROTEUS root
against a destination that holds something of the user: a folder that is not a git clone,
the same in a path with a space, a clone with local changes, a clean clone of another
repository, a symbolic link to the script's own installation, a folder with the marker of
another script. It must stop with the destination unchanged, for the stated reason, and
start no clone, download or pip install. An empty folder, and the script's own installation
(a clean clone of the pinned url, a PETSc tree with its marker), are replaced as before.
Git runs with no global or system configuration and cannot look above ``tmp_path``.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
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
MARKER = '.proteus-installed-by'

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
KEEP_CASES = (
    'user folder',
    'path with a space',
    'dirty clone',
    'other repository',
    'symlink',
    'marker of another script',
)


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


def _pin_url(root, pin):
    """Return the url the script clones: the pyproject pin, or a literal url."""
    if pin is None or pin.startswith('https://'):
        return pin
    return subprocess.run(
        [sys.executable, str(root / 'tools' / '_module_pins.py'), pin, 'url'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _make_own(env, tmp_path, dest, url, origin=None):
    """Make ``dest`` the script's own installation: a clean clone of ``url``, or a marked PETSc tree."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if url is None:
        dest.mkdir()
        (dest / MARKER).write_text('get_petsc.sh\n')
        (dest / 'setup.py').write_text('# an earlier build\n')
        return
    upstream = tmp_path / 'upstream'
    if not upstream.exists():
        upstream.mkdir()
        _git(env, upstream, 'init', '-q', '-b', 'main')
        (upstream / 'setup.py').write_text('# tracked\n')
        _git(env, upstream, 'add', 'setup.py')
        _git(env, upstream, 'commit', '-q', '-m', 'c1')
    _git(env, tmp_path, 'clone', '-q', str(upstream), str(dest))
    _git(env, dest, 'remote', 'set-url', 'origin', origin or url)


def _make_case(env, tmp_path, case, dest, url):
    """Build the destination of ``case``; return the folder whose content must survive."""
    if case in ('user folder', 'path with a space', 'marker of another script'):
        dest.mkdir(parents=True)
        (dest / 'notes.txt').write_text('my own work\n')
        if case == 'marker of another script':
            (dest / MARKER).write_text('get_spider.sh\n')
        return dest
    if case == 'symlink':
        target = tmp_path / 'elsewhere'
        _make_own(env, tmp_path, target, url)
        (target / 'notes.txt').write_text('my own work\n')
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(target)
        return target
    if case == 'empty folder':
        dest.mkdir(parents=True)
        return None
    if case == 'other repository':
        _make_own(env, tmp_path, dest, url or OTHER_URL, origin=OTHER_URL)
        return dest
    _make_own(env, tmp_path, dest, url)
    if case == 'dirty clone' and url is not None:
        (dest / 'setup.py').write_text('# my change\n')
    elif case == 'dirty clone':
        (dest / MARKER).write_text('get_spider.sh\n')
    return dest


def _write_stubs(stubs):
    """Stub every tool that fetches, builds or installs; log clones, downloads and pip installs."""
    stubs.mkdir()
    real_git = shutil.which('git')
    _write_stub(
        stubs,
        'git',
        '#!/bin/bash\nif [ "$1" = clone ]; then echo "git $*" >> "$STUB_LOG"; '
        f'exec "{real_git}" init -q "${{@: -1}}"; fi\nexec "{real_git}" "$@"\n',
    )
    _write_stub(
        stubs,
        'python',
        '#!/bin/bash\nif [ "$1" = -m ] && [ "$2" = pip ]; then echo "pip $*" >> "$STUB_LOG"; '
        'exit 0; fi\nif [ "$1" = - ]; then cat >/dev/null; exit 1; fi\n'
        f'exec "{sys.executable}" "$@"\n',
    )
    for name in ('curl', 'pip'):
        _write_stub(stubs, name, f'#!/bin/bash\necho "{name} $*" >> "$STUB_LOG"\nexit 1\n')
    _write_stub(stubs, 'ssh', '#!/bin/bash\nexit 255\n')
    for command in _INSTALL_STUB_COMMANDS:
        if command != 'pip':
            _write_stub(stubs, command, '#!/bin/bash\nexit 0\n')


def _run(tmp_path, case, script, dest_tpl, argv, pin):
    """Run ``script`` whole against the destination of ``case`` with stubbed tools."""
    env = _env(tmp_path)
    base = tmp_path / ('with space' if case == 'path with a space' else 'plain')
    base.mkdir()
    root = _fake_checkout(base)
    cwd = base / 'cwd'
    cwd.mkdir()
    url = _pin_url(root, pin)
    dest = Path(dest_tpl.format(root=root, cwd=cwd))
    kept = _make_case(env, tmp_path, case, dest, url)
    before = tree_snapshot(kept) if kept is not None else None
    link = os.readlink(dest) if case == 'symlink' else None
    _write_stubs(tmp_path / 'stubs')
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
    return res, dest, kept, before, link, log.read_text().splitlines()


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


def _reason(case, pin):
    """The part of the refusal that names why the destination stays."""
    if case == 'symlink':
        return 'is a symbolic link'
    if pin is None:
        return 'is a folder that this script did not make'
    return {
        'dirty clone': 'has uncommitted changes or commits not on a remote',
        'other repository': f'is a clone of {OTHER_URL}, not of',
    }.get(case, 'is not a git clone that this script made')


@pytest.mark.parametrize('case', KEEP_CASES)
@pytest.mark.parametrize(('script', 'dest', 'argv', 'pin'), SCRIPTS, ids=SCRIPT_IDS)
def test_a_folder_the_script_did_not_make_stays_unchanged(
    tmp_path, script, dest, argv, pin, case
):
    """A destination with the user's files stops the script before any delete, fetch or install.

    The kept folder must match its snapshot byte for byte, a symlink must still point where it
    did, the message must give the reason and a mv command for this very path.
    """
    res, path, kept, before, link, calls = _run(tmp_path, case, script, dest, argv, pin)
    assert res.returncode == 1, res.stdout + res.stderr
    assert tree_snapshot(kept) == before
    if link is not None:
        assert os.readlink(path) == link
    assert calls == [], calls
    assert _reason(case, pin) in res.stderr, res.stderr
    moves = [
        shlex.split(ln) for ln in res.stderr.splitlines() if ln.strip().startswith('mv -- ')
    ]
    if _reason(case, pin).startswith('has uncommitted'):
        assert moves == [], res.stderr
    else:
        assert len(moves) == 1, res.stderr
        src, dst = moves[0][2:]
        # get_prt.sh names its folder relative to the working folder, the parent of the destination.
        assert _norm(src if os.path.isabs(src) else path.parent / src) == _norm(path)
        assert os.path.basename(dst).startswith(os.path.basename(src) + '.old-')


@pytest.mark.parametrize(('script', 'dest', 'argv', 'pin'), SCRIPTS, ids=SCRIPT_IDS)
def test_an_empty_folder_is_replaced(tmp_path, script, dest, argv, pin):
    """An empty destination holds nothing to lose: the script fetches the module into that path."""
    res, path, _, _, _, calls = _run(tmp_path, 'empty folder', script, dest, argv, pin)
    assert 'unchanged' not in res.stderr, res.stderr
    assert _fetch_target(calls, path.parent) == _norm(path), calls
    if pin is None:
        assert (path / MARKER).read_text() == 'get_petsc.sh\n'


@pytest.mark.parametrize(('script', 'dest', 'argv', 'pin'), SCRIPTS, ids=SCRIPT_IDS)
def test_the_scripts_own_installation_is_refreshed(tmp_path, script, dest, argv, pin):
    """A clean clone of the pinned url, or a PETSc tree with the marker of get_petsc.sh, is the
    script's own installation: it is removed and fetched again into the same path."""
    res, path, _, _, _, calls = _run(tmp_path, 'own clone', script, dest, argv, pin)
    assert 'unchanged' not in res.stderr, res.stderr
    assert _fetch_target(calls, path.parent) == _norm(path), calls
    assert not (path / 'setup.py').exists()
    if pin is None:
        assert (path / MARKER).read_text() == 'get_petsc.sh\n'


@pytest.mark.parametrize('case', ('user folder', 'other repository', 'symlink', 'dirty clone'))
@pytest.mark.parametrize(
    ('script', 'dest', 'argv', 'pin'),
    [s for s in SCRIPTS if s[3] is not None],
    ids=SCRIPT_IDS[:-1],
)
def test_force_discards_local_work_but_never_a_users_folder(
    tmp_path, script, dest, argv, pin, case
):
    """--force discards changes in the script's own clone, as before, but a folder that is not
    such a clone, or a symlink to one, stays unchanged even then."""
    res, path, kept, before, link, calls = _run(
        tmp_path, case, script, dest, (*argv, '--force'), pin
    )
    if case == 'dirty clone':
        assert 'unchanged' not in res.stderr, res.stderr
        assert _fetch_target(calls, path.parent) == _norm(path), calls
        assert not (path / 'setup.py').exists()
    else:
        assert res.returncode == 1, res.stdout + res.stderr
        assert tree_snapshot(kept) == before
        assert calls == [], calls
        assert _reason(case, pin) in res.stderr, res.stderr
        if link is not None:
            assert os.readlink(path) == link


# ---------------------------------------------------------------------------
# remove_own_install on its own: each safeguard against the input that defeats it
# ---------------------------------------------------------------------------
PIN = 'https://github.com/FormingWorlds/Mod.git'
PATCH_FILES = ('petitRADTRANS/__file_conversion.py', 'petitRADTRANS/opacities/opacities.py')


def _helper(tmp_path, dest, url, *pathspec, extra_env=None, stubs=None):
    """Run remove_own_install from the shipped library; return the result and whether it removed."""
    env = _env(tmp_path)
    if stubs is not None:
        env['PATH'] = f'{stubs}:{env["PATH"]}'
    env.update(extra_env or {})
    args = ' '.join(shlex.quote(a) for a in pathspec)
    snippet = (
        f'source {shlex.quote(str(COMMON_LIB))}\nget_force=false\n'
        f'remove_own_install {shlex.quote(str(dest))} get_x.sh {shlex.quote(url)} {args}\n'
        'echo REMOVED\n'
    )
    res = subprocess.run(
        ['bash', '-c', snippet],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=25,
    )
    return res, 'REMOVED' in res.stdout


def _own_clone(tmp_path, name='own', files=None, origin=PIN):
    """A clean clone at ``tmp_path/name`` whose origin reads ``origin``."""
    env = _env(tmp_path)
    upstream = tmp_path / f'{name}-upstream'
    upstream.mkdir()
    _git(env, upstream, 'init', '-q', '-b', 'main')
    for rel, text in (files or {'setup.py': '# tracked\n'}).items():
        (upstream / rel).parent.mkdir(parents=True, exist_ok=True)
        (upstream / rel).write_text(text)
    _git(env, upstream, 'add', '-A')
    _git(env, upstream, 'commit', '-q', '-m', 'c1')
    dest = tmp_path / name
    _git(env, tmp_path, 'clone', '-q', str(upstream), str(dest))
    _git(env, dest, 'remote', 'set-url', 'origin', origin)
    return dest, env


def _second_origin(tmp_path, dest, env):
    _git(env, dest, 'config', '--add', 'remote.origin.url', OTHER_URL)


def _included_origin(tmp_path, dest, env):
    extra = tmp_path / 'extra.cfg'
    extra.write_text(f'[remote "origin"]\n\turl = {OTHER_URL}\n')
    _git(env, dest, 'config', 'include.path', str(extra))


def _empty_second_origin(tmp_path, dest, env):
    _git(env, dest, 'config', '--add', 'remote.origin.url', '')


def _stash(tmp_path, dest, env):
    (dest / 'setup.py').write_text('# stashed work\n')
    _git(env, dest, 'stash', 'push', '-q')


def _stash_without_reflog(tmp_path, dest, env):
    _stash(tmp_path, dest, env)
    _git(env, dest, 'reflog', 'expire', '--expire=all', 'refs/stash')


def _linked_worktree(tmp_path, dest, env):
    _git(env, dest, 'worktree', 'add', '-q', '--detach', str(tmp_path / 'linked'))


KEEP_CLONES = {
    'second origin url': _second_origin,
    'origin in an included file': _included_origin,
    'empty second origin url': _empty_second_origin,
    'stash': _stash,
    'stash with an expired reflog': _stash_without_reflog,
    'linked worktree': _linked_worktree,
}


@pytest.mark.parametrize('case', KEEP_CLONES)
def test_a_clone_with_more_than_the_pinned_origin_or_with_saved_work_stays(tmp_path, case):
    """A clone of the pinned url with a second origin, an origin from an included file, a stash
    (also one whose reflog has expired) or a linked worktree is not the script's own clone."""
    dest, env = _own_clone(tmp_path)
    KEEP_CLONES[case](tmp_path, dest, env)
    before = tree_snapshot(dest)
    res, removed = _helper(tmp_path, dest, PIN)
    assert res.returncode == 1, res.stdout + res.stderr
    assert not removed
    assert tree_snapshot(dest) == before


@pytest.mark.parametrize(
    'origin',
    (PIN, 'git@github.com:FormingWorlds/Mod.git', 'ssh://git@github.com/formingworlds/mod/'),
    ids=('https', 'scp form', 'ssh url'),
)
def test_a_clean_clone_of_the_pinned_repository_in_any_github_form_is_removed(tmp_path, origin):
    """The https, git@ and ssh:// forms of the pinned GitHub url, in any case, name one repository."""
    dest, _ = _own_clone(tmp_path, origin=origin)
    res, removed = _helper(tmp_path, dest, PIN)
    assert removed, res.stdout + res.stderr
    assert not dest.exists()


def test_a_non_github_url_must_match_exactly(tmp_path):
    """Outside GitHub, a url with .git and one without can be different repositories."""
    dest, _ = _own_clone(tmp_path, origin='https://example.test/Repo')
    res, removed = _helper(tmp_path, dest, 'https://example.test/Repo.git')
    assert res.returncode == 1, res.stdout + res.stderr
    assert not removed
    assert (dest / 'setup.py').exists()


def test_a_leading_dash_path_with_a_linked_worktree_stays(tmp_path):
    """A destination named like an option is still read as a path by every check."""
    dest, env = _own_clone(tmp_path, name='-dir')
    _linked_worktree(tmp_path, dest, env)
    before = tree_snapshot(dest)
    res, removed = _helper(tmp_path, '-dir', PIN)
    assert res.returncode == 1, res.stdout + res.stderr
    assert not removed
    assert tree_snapshot(dest) == before


def test_literal_pathspecs_do_not_hide_a_dirty_file(tmp_path):
    """GIT_LITERAL_PATHSPECS in the caller's environment must not turn the exclusions into
    literal paths, which would hide every change from the dirty check."""
    dest, _ = _own_clone(tmp_path)
    (dest / 'setup.py').write_text('# my change\n')
    res, removed = _helper(
        tmp_path,
        dest,
        PIN,
        '--',
        ':(exclude)other.py',
        extra_env={'GIT_LITERAL_PATHSPECS': '1'},
    )
    assert res.returncode == 1, res.stdout + res.stderr
    assert not removed
    assert (dest / 'setup.py').read_text() == '# my change\n'


@pytest.mark.parametrize('tool', ('tr', 'sed'))
def test_a_check_that_cannot_run_keeps_the_folder(tmp_path, tool):
    """When a tool of the comparison fails, the folder counts as not the script's own."""
    dest, _ = _own_clone(tmp_path, origin=OTHER_URL)
    stubs = tmp_path / 'broken'
    stubs.mkdir()
    _write_stub(stubs, tool, '#!/bin/bash\nexit 1\n')
    res, removed = _helper(tmp_path, dest, PIN, stubs=stubs)
    assert res.returncode == 1, res.stdout + res.stderr
    assert not removed
    assert (dest / 'setup.py').exists()


@pytest.mark.parametrize(
    'marker',
    ('get_x.sh\nget_y.sh\n', 'symlink'),
    ids=('two script names', 'marker is a symlink'),
)
def test_only_a_marker_file_naming_the_script_alone_counts(tmp_path, marker):
    """The marker of an archive install is a regular file that holds the script name and nothing else."""
    dest = tmp_path / 'tree'
    dest.mkdir()
    (dest / 'notes.txt').write_text('mine\n')
    if marker == 'symlink':
        real = tmp_path / 'real-marker'
        real.write_text('get_x.sh\n')
        (dest / MARKER).symlink_to(real)
    else:
        (dest / MARKER).write_text(marker)
    before = tree_snapshot(dest)
    res, removed = _helper(tmp_path, dest, '')
    assert res.returncode == 1, res.stdout + res.stderr
    assert not removed
    assert tree_snapshot(dest) == before


def test_a_symlink_with_several_trailing_slashes_stays(tmp_path):
    """A trailing slash makes the shell follow a link; every one of them is stripped first."""
    dest, _ = _own_clone(tmp_path)
    link = tmp_path / 'link'
    link.symlink_to(dest)
    res, removed = _helper(tmp_path, f'{link}//', PIN)
    assert res.returncode == 1, res.stdout + res.stderr
    assert not removed
    assert link.is_symlink() and (dest / 'setup.py').exists()


def test_the_advice_never_names_a_path_that_exists(tmp_path):
    """The printed mv target is a new path, also when the first choice exists already."""
    dest = tmp_path / 'mine'
    dest.mkdir()
    (dest / 'notes.txt').write_text('mine\n')
    stubs = tmp_path / 'clock'
    stubs.mkdir()
    _write_stub(stubs, 'date', '#!/bin/bash\necho 20261218-203000\n')
    (tmp_path / 'mine.old-20261218-203000').mkdir()
    res, removed = _helper(tmp_path, dest, PIN, stubs=stubs)
    moves = [
        shlex.split(ln) for ln in res.stderr.splitlines() if ln.strip().startswith('mv -- ')
    ]
    assert not removed
    assert len(moves) == 1, res.stderr
    assert not os.path.lexists(moves[0][3])


def _prt_site(tmp_path, patched, edited):
    """A petitRADTRANS clone in ``tmp_path/cwd/prt`` with the two files get_prt.sh patches."""
    src = '    try:\n        import x\n    except ImportError:\n        pass\n'
    cwd = tmp_path / 'cwd'
    cwd.mkdir()
    dest, env = _own_clone(
        cwd, name='prt', files=dict.fromkeys(PATCH_FILES, src), origin=PRT_URL
    )
    for rel in PATCH_FILES:
        text = src.replace('except ImportError', 'except Exception') if patched else src
        (dest / rel).write_text(text + ('# my edit\n' if edited else ''))
    return cwd, dest


@pytest.mark.parametrize(
    ('patched', 'edited', 'kept'),
    ((True, False, False), (True, True, True), (False, True, True)),
    ids=('only the patch', 'patch and a user edit', 'only a user edit'),
)
def test_prt_counts_only_its_own_patch_as_no_local_work(tmp_path, patched, edited, kept):
    """get_prt.sh patches two tracked files; that exact change is not local work, any other
    change to the same files is."""
    cwd, dest = _prt_site(tmp_path, patched, edited)
    root = _fake_checkout(tmp_path / 'root')
    env = _env(tmp_path)
    _write_stubs(tmp_path / 'stubs')
    log = tmp_path / 'calls.log'
    log.write_text('')
    env.update(PATH=f'{tmp_path / "stubs"}:{env["PATH"]}', STUB_LOG=str(log), FWL_DATA='x')
    res = subprocess.run(
        ['bash', str(root / 'tools' / 'get_prt.sh')],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=25,
    )
    calls = log.read_text().splitlines()
    assert (res.returncode == 1) is kept, res.stdout + res.stderr
    assert (dest / PATCH_FILES[0]).exists() is kept
    assert any(ln.startswith('git clone ') for ln in calls) is not kept, calls


@pytest.mark.parametrize('cdpath', (False, True), ids=('plain', 'CDPATH with a prt folder'))
def test_prt_stops_after_a_failed_clone_and_enters_only_its_own_folder(tmp_path, cdpath):
    """A failed clone stops get_prt.sh before any install in its folder, and CDPATH cannot send
    the script into another prt folder."""
    cwd = tmp_path / 'cwd'
    cwd.mkdir()
    root = _fake_checkout(tmp_path / 'root')
    env = _env(tmp_path)
    _write_stubs(tmp_path / 'stubs')
    if not cdpath:
        _write_stub(
            tmp_path / 'stubs', 'git', '#!/bin/bash\necho "git $*" >> "$STUB_LOG"\nexit 1\n'
        )
    else:
        (tmp_path / 'other' / 'prt').mkdir(parents=True)
        env['CDPATH'] = str(tmp_path / 'other')
    _write_stub(
        tmp_path / 'stubs',
        'python',
        '#!/bin/bash\nif [ "$1" = -m ]; then echo "pip $PWD $*" >> "$STUB_LOG"; exit 0; fi\n'
        f'if [ "$1" = - ]; then cat >/dev/null; exit 1; fi\nexec "{sys.executable}" "$@"\n',
    )
    log = tmp_path / 'calls.log'
    log.write_text('')
    env.update(PATH=f'{tmp_path / "stubs"}:{env["PATH"]}', STUB_LOG=str(log), FWL_DATA='x')
    res = subprocess.run(
        ['bash', str(root / 'tools' / 'get_prt.sh')],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=25,
    )
    editable = [ln for ln in log.read_text().splitlines() if ' -e ' in ln]
    if not cdpath:
        assert res.returncode == 1, res.stdout + res.stderr
        assert editable == []
    else:
        assert len(editable) == 1, log.read_text()
        assert editable[0].split()[1] == os.path.realpath(cwd / 'prt')
