"""Unit tests for the hang limits of the setup-proteus composite action and its callers.

Every mamba or conda solve step of .github/actions/setup-proteus/action.yml sets
``MAMBA_USE_SHARDED_REPODATA`` to ``'false'``, and every workflow step that calls the action sets
``timeout-minutes`` for its ``full-data`` input (a step inside a composite action has none).
"""

from __future__ import annotations

import importlib.util
import os
import re
import socket
import subprocess
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import yaml

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

ROOT = Path(__file__).resolve().parents[2]
ACTION = ROOT / '.github/actions/setup-proteus/action.yml'
CALL = './.github/actions/setup-proteus'
# A full-data setup can download FWL_DATA inside the action, so it gets more time.
SETUP_MINUTES = {'false': 90, 'true': 110}
_SOLVE = re.compile(
    r'(?<![\w-])(?:mamba|micromamba|conda)\s+(?:env\s+)?(?:install|create|update)\b'
)


def _job_minutes(job: dict) -> int | None:
    """Smallest job limit: the integer, or the default and matrix values of an expression."""
    cap = job.get('timeout-minutes')
    if cap is None or type(cap) is int:
        return cap
    include = (job.get('strategy') or {}).get('matrix', {}).get('include') or []
    values = re.findall(r'\|\|\s*(\d+)', cap) + [
        e['job_minutes'] for e in include if 'job_minutes' in e
    ]
    return min(int(v) for v in values)


def test_solve_pattern_matches_solves_only():
    """The solve pattern finds mamba and conda solves anywhere in a line, not other subcommands."""
    for line in (
        'mamba install -n proteus -y sundials',
        'if ! conda env create -f e.yml; then',
    ):
        assert _SOLVE.search(line), line
    for line in (
        'blas_info="$(mamba list -n proteus \'^libblas$\')"',
        'pip install conda-lock',
    ):
        assert not _SOLVE.search(line), line


def test_mamba_solve_steps_run_with_sharded_repodata_off():
    """Check every solve, including environment setup and the macOS BLAS install."""
    steps = yaml.safe_load(ACTION.read_text(encoding='utf-8'))['runs']['steps']
    solve = [
        s
        for s in steps
        if s.get('uses', '').startswith('conda-incubator/setup-miniconda')
        or _SOLVE.search(s.get('run', ''))
    ]
    for step in solve:
        env = step.get('env') or {}
        assert env.get('MAMBA_USE_SHARDED_REPODATA') == 'false', step.get('name')

    names = {s.get('name') for s in solve}
    assert {
        'Set up miniforge + proteus env',
        'Install conda dependencies (macOS)',
    } <= names, names


def test_every_caller_step_has_the_setup_timeout_of_its_data_input():
    """Each workflow step that uses setup-proteus has the timeout of its full-data input."""
    found, bad, text_calls = [], [], 0
    for path in sorted((ROOT / '.github/workflows').glob('*.y*ml')):
        text = path.read_text(encoding='utf-8')
        text_calls += len(re.findall(r'^\s*(?:-\s+)?uses:.*setup-proteus', text, re.M))
        for job_id, job in yaml.safe_load(text)['jobs'].items():
            for step in job.get('steps', []):
                if str(step.get('uses', '')).rstrip('/').split('@')[0] != CALL:
                    continue
                found.append((path.name, job_id))
                data = str((step.get('with') or {}).get('full-data', 'false')).lower()
                minutes, cap = step.get('timeout-minutes'), _job_minutes(job)
                if minutes != SETUP_MINUTES.get(data) or (cap is not None and minutes >= cap):
                    bad.append((path.name, job_id, minutes, data, cap))
    assert len({f for f, _ in found}) >= 4, found
    assert len(found) == text_calls, (found, text_calls)
    assert not bad, bad


@pytest.mark.parametrize(
    'path,job',
    [
        (ACTION, None),
        (ROOT / '.github/workflows/ci-nightly.yml', 'conda-route-install'),
        (ROOT / '.github/workflows/docs-install-linux.yml', 'install'),
    ],
    ids=['setup-action', 'nightly-conda-route', 'docs-install'],
)
def test_data_key_covers_the_providers_used_by_ci(path, job):
    """A prefix match must still check downloads and save under the installed data pins."""
    workflow = yaml.safe_load(path.read_text())
    steps = (workflow['runs'] if job is None else workflow['jobs'][job])['steps']
    (key,) = (s for s in steps if s.get('id') == 'data-key')
    (command,) = re.findall(r'^fwl-io cache key .+$', key['run'], re.M)
    providers = re.findall(r'--provider (\S+)', command)
    assert sorted(providers) == ['fwl-io-shared', 'mors', 'proteus']
    (restore,) = (s['with'] for s in steps if s.get('id') == 'data-cache')
    (save,) = (
        s
        for s in steps
        if s.get('uses', '').startswith('actions/cache/save@')
        and s['with']['path'] == restore['path']
    )
    pins = '${{ steps.data-key.outputs.key }}'
    primary = '${{ steps.data-cache.outputs.cache-primary-key }}'
    if job is None:
        prefix = 'fwl-data-${{ runner.os }}-${{ inputs.full-data }}-'
        assert '--prefix pins-' in command and restore['key'].endswith(pins)
        (ready,) = (s for s in steps if s.get('id') == 'data-ready')
        assert ready['if'] == "steps.data-cache.outputs.cache-hit != 'true'"
        assert save['with']['key'] == primary
    else:
        prefix = 'docs-install-data-v1-'
        assert '--prefix "$CACHE_PREFIX"' in command and key['env']['CACHE_PREFIX'] == primary
        assert save['with']['key'] == pins
    assert restore['restore-keys'].strip() == prefix
    assert restore['key'].startswith(prefix)


@pytest.mark.parametrize(
    'workflow,job',
    [('ci-nightly', 'conda-route-install'), ('docs-install-linux', 'install')],
)
def test_installer_download_warnings_prevent_cache_save(tmp_path, workflow, job):
    """Each installer download warning must suppress the key that permits a cache save."""
    install = (ROOT / 'install.sh').read_text()
    commands = re.findall(r'^\s*proteus get .+$', install, re.M)
    warnings = {line.split('|| warn ')[1].strip('"') for line in commands}
    assert len(warnings) == 6

    path = ROOT / '.github/workflows' / f'{workflow}.yml'
    steps = yaml.safe_load(path.read_text())['jobs'][job]['steps']
    (key,) = (s for s in steps if s.get('id') == 'data-key')
    (save,) = (
        s
        for s in steps
        if s.get('uses') == 'actions/cache/save@v5' and s['with']['path'] == 'fwl-data-cache'
    )
    log = tmp_path / 'install_full.log'
    output = tmp_path / 'output'
    stubs = """
    source() { :; }
    conda() { :; }
    fwl-io() { if [[ $1 == cache ]]; then echo "key=${CACHE_PREFIX}pins" >> "$GITHUB_OUTPUT"; fi; }
    """
    for message in ['', *sorted(warnings)]:
        log.write_text(f'[WARN]  {message}\n')
        output.write_text('')
        result = subprocess.run(
            ['bash', '-eo', 'pipefail', '-c', stubs + key['run']],
            env=dict(
                os.environ,
                CACHE_PREFIX='test-',
                INSTALL_LOG=str(log),
                GITHUB_OUTPUT=str(output),
                GITHUB_WORKSPACE=str(tmp_path),
            ),
            capture_output=True,
            text=True,
            check=True,
        )
        assert output.read_text() == ('' if message else 'key=test-pins\n'), message
        assert ('::warning::' in result.stdout) == bool(message)
    assert key['continue-on-error'] is True
    assert "steps.data-key.outcome == 'success'" in save['if']
    assert "steps.data-key.outputs.key != ''" in save['if']


def test_data_cache_save_requires_complete_downloads(tmp_path):
    """Only a clean download log permits the setup action to save FWL_DATA."""
    steps = yaml.safe_load(ACTION.read_text())['runs']['steps']
    (ready,) = (s for s in steps if s.get('id') == 'data-ready')
    (save,) = (s for s in steps if s.get('uses') == 'actions/cache/save@v5')
    assert save['with']['path'] == '~/fwl_data'
    assert save['if'] == "steps.data-ready.outputs.complete == 'true'"

    failures = re.findall(
        r"log\.(?:warning|error)\(\s*'((?:Problem|Failed|Could|Lookup)[^']*)'",
        (ROOT / 'src/proteus/utils/data.py').read_text(),
    )
    warnings = re.findall(r"print\(f'(warning: [^']+)'\)", ACTION.read_text())
    assert (len(failures), len(warnings)) == (6, 3)
    phoenix = (ROOT / 'tools/ci_phoenix_window.py').read_text()
    (warning,) = re.findall(r"print\(f'(::warning::[^']+)'\)", phoenix)
    warnings.append(warning)

    log = tmp_path / 'fwl-download.log'
    output = tmp_path / 'output'
    for message in [None, '', *failures, *warnings]:
        if message is not None:
            message = re.sub(r'%[sd]|\{\w+\}', '1', message)
            log.write_text(f'Download started\n{message}\n')
        output.write_text('')
        result = subprocess.run(
            ['bash', '-e', '-c', ready['run']],
            env=dict(os.environ, RUNNER_TEMP=str(tmp_path), GITHUB_OUTPUT=str(output)),
            capture_output=True,
            text=True,
            check=True,
        )
        assert output.read_text() == ('complete=true\n' if message == '' else ''), message
        assert ('::warning::' in result.stdout) == bool(message)


def test_full_data_step_fetches_every_track_family_of_the_manifest(monkeypatch, capsys):
    """The step fetches the Spada and the Baraffe tracks, which the slow tests read offline. A
    failed fetch prints the warning that stops the save of the cache."""
    import proteus.utils.data as data

    steps = yaml.safe_load(ACTION.read_text(encoding='utf-8'))['runs']['steps']
    (run,) = [s['run'] for s in steps if s.get('name') == 'Download full integration data']
    (script,) = re.findall(r"<<'PY'[^\n]*\n(.*?)^PY$", run, re.S | re.M)
    monkeypatch.chdir(ROOT)
    for name in ('download_sufficient_data', 'download_eos_dynamic'):
        monkeypatch.setattr(data, name, Mock())
    tracks = Mock()
    monkeypatch.setattr(data, 'download_stellar_tracks', tracks)
    exec(script, {})
    assert sorted(call.args for call in tracks.call_args_list) == [('Baraffe',), ('Spada',)]
    assert 'warning:' not in capsys.readouterr().out
    tracks.reset_mock()
    tracks.side_effect = [OSError('no route'), None]
    exec(script, {})
    assert tracks.call_count == 2
    assert capsys.readouterr().out == 'warning: download_stellar_tracks(Spada) -> no route\n'


def test_the_star_light_test_runs_on_both_systems():
    """One slow shard per runner system lists the test that reads the tracks of both families."""
    nightly = yaml.safe_load((ROOT / '.github/workflows/ci-nightly.yml').read_text())
    slow = nightly['jobs']['slow-tier']['strategy']['matrix']['include']
    shards = [s for s in slow if 'tests/star/test_slow_star_light.py' in s['files'].split()]
    assert sorted(s['os'] for s in shards) == ['macos-latest', 'ubuntu-latest']
    assert all('select' not in s for s in shards)


def test_paired_branch_step_installs_modules_whose_script_follows_the_branch():
    """The step that installs module branches named like the PROTEUS branch lists Aragog, Zalmoxis,
    MORS and ZEPHYRUS, each with a script of ``tools/`` that checks out that branch and not only a
    tag. A later step prints the commit of each module."""
    steps = yaml.safe_load(ACTION.read_text(encoding='utf-8'))['runs']['steps']
    names = [s.get('name') for s in steps]
    show = names.index('Show the version and the commit of each module')
    assert steps[show]['run'] == 'python tools/show_module_versions.py'
    assert not any('pip install' in s.get('run', '') for s in steps[show:])
    (run,) = [s['run'] for s in steps if s.get('name') == 'Install paired-branch submodules']
    specs = re.findall(r'"(\w+)\|(https://\S+?)\|(tools/[^"]+)"', run)
    assert [name for name, _, _ in specs] == ['aragog', 'Zalmoxis', 'MORS', 'ZEPHYRUS']
    for name, url, command in specs:
        assert url == f'https://github.com/FormingWorlds/{name}.git'
        path, *arguments = command.split()
        script = (ROOT / path).read_text()
        known = re.findall(r'^modules="(.*)"$', script, re.M)
        assert arguments == ([name] if known else []), name
        assert not known or name in known[0].split(), name
        assert 'get_pairs_branch=true' in script and 'checkout_paired_or_floor' in script, name
    assert 'bash $script --force' in run


def test_paired_branch_step_finds_only_the_branch_of_exactly_that_name(tmp_path):
    """The branch lookup of the step finds `tl/x` and exits with 2 (absent) for `x`, the end of
    that name, and for a branch that does not exist."""
    steps = yaml.safe_load(ACTION.read_text(encoding='utf-8'))['runs']['steps']
    (run,) = [s['run'] for s in steps if s.get('name') == 'Install paired-branch submodules']
    ((command, status),) = re.findall(r'^\s*(git ls-remote .*?) >/dev/null 2>&1(.*)', run, re.M)
    git = ['git', '-C', str(tmp_path), '-c', 'user.name=t', '-c', 'user.email=t@t.t']
    subprocess.run([*git, 'init', '-q', '-b', 'main'], check=True)
    subprocess.run([*git, 'commit', '-q', '--allow-empty', '-m', 'one'], check=True)
    subprocess.run([*git, 'branch', 'tl/x'], check=True)
    for branch, code, found in (('tl/x', 0, ['refs/heads/tl/x']), ('x', 2, []), ('y', 2, [])):
        script = f'url={tmp_path} branch={branch} rc=0; {command}{status}; exit $rc'
        out = subprocess.run(['bash', '-c', script], capture_output=True, text=True)
        assert out.returncode == code, branch
        assert out.stdout.split()[1:] == found


@pytest.fixture(scope='module')
def patched_fetch(tmp_path_factory):
    """Run the data step on a private copy and return the path of the patched module."""
    import fwl_io.fetch

    steps = yaml.safe_load(ACTION.read_text(encoding='utf-8'))['runs']['steps']
    names = [s.get('name') for s in steps]
    ask = names.index('Ask DataverseNL before Zenodo for the reference data')
    assert ask < names.index('Read the shared, MORS and PROTEUS data pins')
    assert ask < names.index('Download smoke data')
    assert not any('pip install' in s.get('run', '') for s in steps[ask:])

    (script,) = re.findall(r"<<'PY'[^\n]*\n(.*?)^PY$", steps[ask]['run'], re.S | re.M)
    fetch = tmp_path_factory.mktemp('mirrors') / 'fetch.py'
    # CI runs the action before pytest. Restore the released loop in the copy.
    text = Path(fwl_io.fetch.__file__).read_text().partition('\n_ci_zenodo_first = False')[0]
    text = text.replace('        mirrors = _ci_mirrors(self.mirrors)\n', '')
    fetch.write_text(text.replace('for mirror in mirrors:', 'for mirror in self.mirrors:'))
    assert fetch.read_text().count('for mirror in self.mirrors:') == 1

    with patch.object(fwl_io.fetch, '__file__', str(fetch)):
        exec(script, {})
        with pytest.raises(AssertionError):
            exec(script, {})
    return fetch


def _load_fetch(path):
    """Load the copy with fresh module state for each sequence of downloads."""
    spec = importlib.util.spec_from_file_location('test_fetch', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ZENODO = 'doi:10.5281/zenodo.1/'
DATAVERSE = 'doi:10.34894/ABCDEF/'


def _mirror_order(module, connect, files):
    """Record both attempts for each file, with a new fetcher for the last file."""
    calls = []

    def retrieve(self, mirror, *args):
        """Force a fallback so the test observes the order of both mirrors."""
        calls.append(mirror)
        raise ValueError('absent')

    with (
        patch.object(socket, 'create_connection', connect),
        patch.object(module.Fetcher, '_retrieve_once', retrieve),
    ):
        for index in range(files):
            if index in (0, files - 1):
                fetcher = module.Fetcher(
                    'data',
                    {str(i): 'md5:0' for i in range(files)},
                    zenodo='10.5281/zenodo.1',
                    dataverse='10.34894/ABCDEF',
                    data_root=Path(module.__file__).parent,
                )
            with pytest.raises(module.DownloadError):
                fetcher._retrieve_from_mirrors(str(index), 'md5:0', None)
    return calls


def test_dataversenl_store_closes_between_files(patched_fetch):
    """A closed port puts Zenodo first for this file and the next fetcher."""
    connect = socket.create_connection
    probes = []
    with socket.socket() as store:
        store.bind(('127.0.0.1', 0))
        store.listen()
        endpoint = store.getsockname()

        def probe(address, timeout):
            """Send only the store probe to the local port and close it after one connection."""
            probes.append((address, timeout))
            if len(probes) == 1:
                client = connect(endpoint, timeout)
                store.accept()[0].close()
                store.close()
                return client
            return connect(endpoint, timeout)

        calls = _mirror_order(_load_fetch(patched_fetch), probe, 3)
    assert calls == [DATAVERSE, ZENODO, ZENODO, DATAVERSE, ZENODO, DATAVERSE]
    assert probes == [(('objectstore.surf.nl', 443), 3)] * 2


def test_first_failed_probe_decides_the_rest_of_the_process(patched_fetch):
    """No later file probes the store after a timeout, even if it recovers."""
    st = pytest.importorskip('hypothesis.strategies')
    from hypothesis import given

    @given(st.lists(st.booleans(), min_size=1, max_size=8))
    def check(reachable):
        """Compare every file with the order at the first failure."""
        probes = Mock(side_effect=[Mock() if ok else TimeoutError() for ok in reachable])
        calls = _mirror_order(_load_fetch(patched_fetch), probes, len(reachable))
        successes = reachable.index(False) if False in reachable else len(reachable)
        assert calls == [DATAVERSE, ZENODO] * successes + [ZENODO, DATAVERSE] * (
            len(reachable) - successes
        )
        assert probes.call_count == min(successes + 1, len(reachable))

    check()
