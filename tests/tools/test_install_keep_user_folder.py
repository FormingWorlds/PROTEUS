"""The install scripts delete only an installation they made themselves.

Each script runs whole in a throwaway PROTEUS root against a destination that
holds something of the user: a folder that is not a git clone, a clone with
local changes, a clean clone of another repository, a symbolic link, the same
folder in a path with a space. It must stop with the destination unchanged.
An empty folder, and a clean clone of the pinned repository (the refresh that
``proteus update`` runs), are replaced as before.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import pytest
from helpers import tree_snapshot

from .test_install_scripts import _INSTALL_STUB_COMMANDS, _fake_checkout, _git, _write_stub

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

PRT_URL = 'https://github.com/FormingWorlds/petitRADTRANS.git'

# (script, destination, arguments, pin name or literal url; None for the archive installer)
SCRIPTS = (
    ('get_socrates.sh', '{root}/socrates', (), 'socrates'),
    ('get_lavatmos.sh', '{root}/LavAtmos', (), 'lavatmos'),
    ('get_thermoenginelite.sh', '{root}/ThermoEngineLite', (), 'thermoenginelite'),
    ('get_spider.sh', '{root}/custom/SPIDER', ('{root}/custom/SPIDER',), 'spider'),
    ('get_prt.sh', '{cwd}/prt', (), PRT_URL),
    ('get_petsc.sh', '{root}/custom/petsc', ('{root}/custom/petsc',), None),
)
SCRIPT_IDS = ('socrates', 'lavatmos', 'thermoenginelite', 'spider', 'prt', 'petsc')
KEEP_CASES = ('user folder', 'path with a space', 'dirty clone', 'other repository', 'symlink')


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


def _clone_with_origin(tmp_path, dest, origin):
    """Make ``dest`` a clean clone of a local upstream whose origin url reads ``origin``."""
    upstream = tmp_path / 'upstream'
    if not upstream.exists():
        upstream.mkdir()
        _git(upstream, 'init', '-q', '-b', 'main')
        (upstream / 'setup.py').write_text('# tracked\n')
        _git(upstream, 'add', 'setup.py')
        _git(upstream, 'commit', '-q', '-m', 'c1')
    dest.parent.mkdir(parents=True, exist_ok=True)
    _git(tmp_path, 'clone', '-q', str(upstream), str(dest))
    _git(dest, 'remote', 'set-url', 'origin', origin)


def _make_case(tmp_path, case, dest, url):
    """Build the destination of ``case``; return the folder whose content must survive."""
    if case in ('user folder', 'path with a space'):
        dest.mkdir(parents=True)
        (dest / 'notes.txt').write_text('my own work\n')
        return dest
    if case == 'symlink':
        target = tmp_path / 'elsewhere'
        target.mkdir()
        (target / 'notes.txt').write_text('my own work\n')
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(target)
        return target
    if case == 'empty folder':
        dest.mkdir(parents=True)
        return None
    if case == 'own clone' and url is None:
        dest.mkdir(parents=True)
        (dest / '.proteus-installed-by').write_text('get_petsc.sh\n')
        (dest / 'setup.py').write_text('# an earlier build\n')
        return dest
    _clone_with_origin(tmp_path, dest, url or 'https://github.com/FormingWorlds/petsc.git')
    if case == 'dirty clone':
        (dest / 'setup.py').write_text('# my change\n')
    elif case == 'other repository':
        _git(dest, 'remote', 'set-url', 'origin', 'https://github.com/example/other.git')
    return dest


def _run(tmp_path, case, script, dest_tpl, argv, pin):
    """Run ``script`` whole against the destination of ``case`` with stubbed tools."""
    base = tmp_path / ('with space' if case == 'path with a space' else 'plain')
    base.mkdir()
    root = _fake_checkout(base)
    cwd = base / 'cwd'
    cwd.mkdir()
    url = _pin_url(root, pin)
    dest = type(root)(dest_tpl.format(root=root, cwd=cwd))
    kept = _make_case(tmp_path, case, dest, url)
    before = tree_snapshot(kept) if kept is not None else None
    link = os.readlink(dest) if case == 'symlink' else None

    stubs = tmp_path / 'stubs'
    stubs.mkdir()
    log = tmp_path / 'calls.log'
    log.write_text('')
    real_git = shutil.which('git')
    _write_stub(
        stubs,
        'git',
        '#!/bin/bash\necho "git $*" >> "$STUB_LOG"\n'
        'if [ "$1" = clone ]; then mkdir -p "${@: -1}/.git"; exit 0; fi\n'
        f'exec "{real_git}" "$@"\n',
    )
    _write_stub(
        stubs,
        'python',
        '#!/bin/bash\nif [ "$1" = -m ] && [ "$2" = pip ]; then exit 0; fi\n'
        'if [ "$1" = - ]; then cat >/dev/null; exit 1; fi\n'
        f'exec "{sys.executable}" "$@"\n',
    )
    _write_stub(stubs, 'curl', '#!/bin/bash\necho "curl $*" >> "$STUB_LOG"\nexit 1\n')
    _write_stub(stubs, 'ssh', '#!/bin/bash\nexit 255\n')
    for command in _INSTALL_STUB_COMMANDS:
        _write_stub(stubs, command, '#!/bin/bash\nexit 0\n')
    home = tmp_path / 'home'
    home.mkdir()
    env = {
        **os.environ,
        'PATH': f'{stubs}:{os.environ["PATH"]}',
        'STUB_LOG': str(log),
        'HOME': str(home),
        'FWL_DATA': str(tmp_path / 'fwl_data'),
        'CONDA_PREFIX': str(root / 'conda'),
        'GSL_SYS_INCLUDE': str(tmp_path / 'no_usr_include'),
        'GSL_LOCAL_INCLUDE': str(tmp_path / 'no_usr_local_include'),
        'RAD_DIR': '',
        'LAVA_DIR': '',
    }
    for name in ('CPATH', 'GIT_SSH_COMMAND', 'PYTHON_JULIAPKG_EXE', 'SPIDER_GIT_URL'):
        env.pop(name, None)
    res = subprocess.run(
        ['bash', str(root / 'tools' / script), *(a.format(root=root) for a in argv)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=50,
    )
    return res, dest, kept, before, link, log.read_text()


@pytest.mark.parametrize('case', KEEP_CASES)
@pytest.mark.parametrize(('script', 'dest', 'argv', 'pin'), SCRIPTS, ids=SCRIPT_IDS)
def test_a_folder_the_script_did_not_make_stays_unchanged(
    tmp_path, script, dest, argv, pin, case
):
    """A destination with the user's files stops the script before any delete or download.

    The kept folder must match its snapshot byte for byte, a symlink must still
    point where it did, and no clone or download may have started.
    """
    res, path, kept, before, link, calls = _run(tmp_path, case, script, dest, argv, pin)
    assert res.returncode == 1, res.stdout + res.stderr
    assert tree_snapshot(kept) == before
    if link is not None:
        assert os.readlink(path) == link
    assert 'git clone' not in calls and 'curl' not in calls, calls
    assert path.name in res.stderr and 'delete' in res.stderr, res.stderr


@pytest.mark.parametrize(('script', 'dest', 'argv', 'pin'), SCRIPTS, ids=SCRIPT_IDS)
def test_an_empty_folder_is_replaced(tmp_path, script, dest, argv, pin):
    """An empty destination holds nothing to lose, so the script goes on to fetch the module."""
    res, path, _, _, _, calls = _run(tmp_path, 'empty folder', script, dest, argv, pin)
    fetches = [ln for ln in calls.splitlines() if ln.startswith(('git clone ', 'curl '))]
    assert 'unchanged' not in res.stderr, res.stderr
    assert len(fetches) >= 1, calls
    assert path.name in fetches[0], fetches


@pytest.mark.parametrize(('script', 'dest', 'argv', 'pin'), SCRIPTS, ids=SCRIPT_IDS)
def test_the_scripts_own_installation_is_refreshed(tmp_path, script, dest, argv, pin):
    """A clean clone of the pinned url, or a PETSc tree that holds the marker of get_petsc.sh, is
    the script's own installation: it is removed and fetched again."""
    res, path, _, _, _, calls = _run(tmp_path, 'own clone', script, dest, argv, pin)
    fetches = [ln for ln in calls.splitlines() if ln.startswith(('git clone ', 'curl '))]
    assert 'unchanged' not in res.stderr, res.stderr
    assert len(fetches) in (1, 2), calls  # PETSc tries the mirror after Zenodo
    assert path.name in fetches[0], fetches
    assert not (path / 'setup.py').exists()


@pytest.mark.parametrize('case', ('user folder', 'dirty clone'))
@pytest.mark.parametrize(('script', 'dest', 'argv', 'pin'), SCRIPTS[:4], ids=SCRIPT_IDS[:4])
def test_force_discards_local_work_but_never_a_users_folder(
    tmp_path, script, dest, argv, pin, case
):
    """--force discards changes in the script's own clone, as before, but a folder that is not
    such a clone stays unchanged even then."""
    res, path, kept, before, _, calls = _run(
        tmp_path, case, script, dest, (*argv, '--force'), pin
    )
    if case == 'user folder':
        assert res.returncode == 1, res.stdout + res.stderr
        assert tree_snapshot(kept) == before
        assert 'git clone' not in calls
    else:
        assert 'unchanged' not in res.stderr, res.stderr
        assert [ln for ln in calls.splitlines() if ln.startswith('git clone ')], calls
        assert not (path / 'setup.py').exists()
