"""Unit tests for the hang limits of the setup-proteus composite action and its callers.

Every mamba or conda solve step of .github/actions/setup-proteus/action.yml sets
``MAMBA_USE_SHARDED_REPODATA`` to ``'false'``, and every workflow step that calls the action sets
``timeout-minutes`` for its ``full-data`` input (a step inside a composite action has none).
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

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
    (save,) = (
        s
        for s in steps
        if s.get('uses') == 'actions/cache/save@v5' and s['with']['path'] == '~/fwl_data'
    )
    assert save['if'].startswith("steps.data-ready.outputs.complete == 'true' &&")

    failures = re.findall(
        r"log\.(?:warning|error)\(\s*'((?:Problem|Failed|Could|Lookup)[^']*)'",
        (ROOT / 'src/proteus/utils/data.py').read_text(),
    )
    warnings = re.findall(r"print\(f'(warning: [^']+)'\)", ACTION.read_text())
    assert (len(failures), len(warnings)) == (6, 2)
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


def test_agni_checkout_requires_the_pinned_commit(tmp_path, monkeypatch):
    """Check out a pin behind HEAD and reject an empty pin before checkout."""
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', os.devnull)
    steps = yaml.safe_load(ACTION.read_text())['runs']['steps']
    (clone,) = (s for s in steps if 'git -C AGNI checkout' in s.get('run', ''))
    remote = tmp_path / 'remote'
    subprocess.run(['git', 'init', '-q', remote], check=True)

    def commit(message):
        """Create a local reference for the checkout test."""
        subprocess.run(
            [
                'git',
                '-c',
                'user.name=Test',
                '-c',
                'user.email=test@example.org',
                'commit',
                '-q',
                '--allow-empty',
                '--no-gpg-sign',
                '-m',
                message,
            ],
            cwd=remote,
            check=True,
        )
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=remote, text=True
        ).strip()

    pin = commit('Pinned')
    assert commit('Unpinned') != pin
    script = clone['run'].replace('${{ steps.pins.outputs.agni_url }}', remote.as_uri())
    assert '${{ steps.pins.outputs.agni_ref }}' in script
    for ref in (pin, ''):
        work = tmp_path / (ref or 'empty')
        work.mkdir()
        command = script.replace('${{ steps.pins.outputs.agni_ref }}', ref)
        result = subprocess.run(['bash', '-eo', 'pipefail', '-c', command], cwd=work)
        if ref:
            assert result.returncode == 0
            head = subprocess.check_output(
                ['git', '-C', work / 'AGNI', 'rev-parse', 'HEAD'], text=True
            )
            assert head.strip() == pin
        else:
            assert result.returncode != 0
            assert not (work / 'AGNI/.git/FETCH_HEAD').exists()


def test_agni_build_uses_the_stored_julia_manifest(tmp_path):
    """The build of one AGNI commit resolves the same Julia packages in every run."""
    steps = yaml.safe_load(ACTION.read_text())['runs']['steps']
    path = 'AGNI/Manifest.toml'
    stored = [s for s in steps if (s.get('with') or {}).get('path') == path]
    assert [s['uses'] for s in stored] == ['actions/cache/restore@v5', 'actions/cache/save@v5']
    restore, save = stored
    assert restore['with'] == {
        'path': path,
        'key': 'agni-manifest-${{ runner.os }}-${{ runner.arch }}-${{ inputs.julia-version }}'
        '-${{ steps.pins.outputs.agni_ref }}',
    }
    assert 'if' not in restore
    assert save['if'] == f"steps.{restore['id']}.outputs.cache-hit != 'true'"
    assert save['with']['key'] == f'${{{{ steps.{restore["id"]}.outputs.cache-primary-key }}}}'

    (build,) = (s for s in steps if 'Pkg.instantiate()' in s.get('run', ''))
    (clone,) = (s for s in steps if 'git -C AGNI checkout' in s.get('run', ''))
    (depot,) = (s for s in steps if s.get('id') == 'cache-julia')
    order = [steps.index(s) for s in (clone, restore, depot, build, save)]
    assert order == sorted(order)

    julia = tmp_path / 'bin/julia'
    julia.parent.mkdir()
    # Like Pkg, the stub writes a new manifest only if the project has none.
    julia.write_text(
        '#!/bin/sh\necho "$@" >> ../calls\ntest -f Manifest.toml || echo resolved > Manifest.toml\n'
    )
    julia.chmod(0o755)
    (tmp_path / 'AGNI').mkdir()
    env = dict(
        os.environ,
        GITHUB_WORKSPACE=str(tmp_path),
        PATH=f'{julia.parent}:{os.environ["PATH"]}',
    )
    for content in ('resolved\n', 'stored\n'):
        if content == 'stored\n':
            (tmp_path / path).write_text(content)
        log = subprocess.check_output(
            ['bash', '-c', build['run']], cwd=tmp_path, env=env, text=True
        )
        assert (tmp_path / path).read_text() == content
        assert hashlib.sha256(content.encode()).hexdigest() in log
    # No other call may resolve newer packages than the stored file holds.
    calls = ['--project=. -e using Pkg; Pkg.instantiate()', '--project=. deps/build.jl nodata']
    assert (tmp_path / 'calls').read_text().splitlines() == calls * 2


def test_agni_source_and_inputs_have_separate_lifetimes():
    """Always check the source pin and the data, even on an exact cache hit."""
    steps = yaml.safe_load(ACTION.read_text())['runs']['steps']
    assert 'agni-clone-' not in ACTION.read_text()
    (clone,) = (s for s in steps if 'git -C AGNI checkout' in s.get('run', ''))
    assert 'if' not in clone and 'continue-on-error' not in clone
    assert clone['shell'] == 'bash'
    (restore,) = (s for s in steps if s.get('id') == 'agni-data')
    assert restore['uses'] == 'actions/cache/restore@v5'
    config = restore['with']
    assert config['path'] == '~/.cache/proteus-agni'
    assert config['key'] == "agni-data-${{ hashFiles('tools/ci_agni_data.txt') }}"
    assert config['restore-keys'].strip() == 'agni-data-'
    (check,) = (s for s in steps if 'python tools/ci_agni_data.py' in s.get('run', ''))
    (save,) = (
        s
        for s in steps
        if s.get('uses') == 'actions/cache/save@v5' and s['with']['path'] == config['path']
    )
    assert 'if' not in check and 'continue-on-error' not in check
    assert save['with']['key'] == '${{ steps.agni-data.outputs.cache-primary-key }}'
    assert steps.index(clone) < steps.index(restore) < steps.index(check) < steps.index(save)


@pytest.mark.parametrize(
    'path,job,cache',
    [
        (ACTION, None, 'agni-data'),
        (ACTION, None, 'data-cache'),
        (ROOT / '.github/workflows/ci-nightly.yml', 'conda-route-install', 'data-cache'),
        (ROOT / '.github/workflows/docs-install-linux.yml', 'install', 'data-cache'),
    ],
)
def test_branch_saves_data_only_after_a_complete_miss(path, job, cache):
    """Only main saves a new key after a prefix match."""
    workflow = yaml.safe_load(path.read_text())
    steps = (workflow['runs'] if job is None else workflow['jobs'][job])['steps']
    (restore,) = (s for s in steps if s.get('id') == cache)
    (save,) = (
        s
        for s in steps
        if s.get('uses') == 'actions/cache/save@v5'
        and s['with']['path'] == restore['with']['path']
    )
    matched = f'steps.{cache}.outputs.cache-matched-key'
    if job:
        guard = (
            "success() && steps.data-key.outcome == 'success' && steps.data-key.outputs.key != '' && "
            f"{matched} != steps.data-key.outputs.key && steps.data-cache.outcome == 'success'"
        )
    elif cache == 'agni-data':
        guard = "steps.agni-data.outputs.cache-hit != 'true'"
    else:
        guard = "steps.data-ready.outputs.complete == 'true'"
    assert restore['uses'] == 'actions/cache/restore@v5'
    assert ' '.join(save['if'].split()) == (
        f"{guard} && (github.ref == 'refs/heads/main' || {matched} == '')"
    )


_FETCH = """class Fetcher:
    def order(self):
        for mirror in self.mirrors:
            yield mirror
"""
_ASK = 'Ask DataverseNL before Zenodo for the reference data'


@pytest.fixture
def mirror_step(tmp_path):
    """Run the action with a local fwl-io package and a known version."""
    package = tmp_path / 'fwl_io'
    package.mkdir()
    (package / '__init__.py').touch()
    fetch = package / 'fetch.py'
    fetch.write_text(_FETCH)
    metadata = tmp_path / 'fwl_io-1.2.3.dist-info'
    metadata.mkdir()
    (metadata / 'METADATA').write_text('Name: fwl-io\nVersion: 1.2.3\n')
    python = Path(sys.executable).parent
    env = dict(os.environ, PYTHONPATH=str(tmp_path), PATH=f'{python}:{os.environ["PATH"]}')
    env['GITHUB_OUTPUT'] = str(tmp_path / 'output')

    def run(*command):
        """Run a probe or the setup step in the package directory."""
        return subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)

    steps = yaml.safe_load(ACTION.read_text(encoding='utf-8'))['runs']['steps']
    return steps, fetch, run


@pytest.mark.parametrize(
    'source',
    [
        _FETCH.replace('self.mirrors', 'reversed(self.mirrors)'),
        _FETCH + _FETCH,
        '# for mirror in self.mirrors:\n',
    ],
    ids=['different-loop', 'two-loops', 'comment'],
)
def test_dataversenl_warns_and_preserves_unrecognised_loops(mirror_step, source):
    """A change in fwl-io must not stop the download or alter fetch.py."""
    steps, fetch, run = mirror_step
    fetch.write_text(source)
    step = next(s for s in steps if s.get('name') == _ASK)
    result = run('bash', '-e', '-c', step['run'])
    assert result.returncode == 0, result.stderr
    assert fetch.read_bytes() == source.encode()
    (warning,) = result.stdout.splitlines()
    assert warning.startswith('::warning::')
    assert 'fwl-io 1.2.3' in warning


def test_dataversenl_step_patches_the_released_fwl_io_before_the_first_download(
    tmp_path, mirror_step
):
    """AGNI and FWL-IO use one connection check before they download data."""
    steps, fetch, run = mirror_step
    names = [s.get('name') for s in steps]
    ask = names.index(_ASK)
    (probe,) = (s for s in steps if 'socket.create_connection' in s.get('run', ''))
    agni = names.index('Check and install AGNI inputs')
    assert steps.index(probe) < agni < ask
    assert probe['id'] == 'dataverse'
    assert steps[agni]['env']['DATAVERSE_FIRST'] == '${{ steps.dataverse.outputs.first }}'
    assert steps[ask]['if'] == "steps.dataverse.outputs.first == 'true'"
    assert ask < names.index('Read the shared, MORS and PROTEUS data pins')
    assert ask < names.index('Download smoke data')
    assert not any('pip install' in s.get('run', '') for s in steps[ask:])
    output = tmp_path / 'output'
    site = tmp_path / 'sitecustomize.py'
    connect = (
        'import socket\ndef connect(address, timeout):\n    print(*address, timeout)\n    {}\n'
    )
    connect += 'socket.create_connection = connect\n'

    asked = """
from fwl_io.fetch import Fetcher
probe = Fetcher()
probe.mirrors = ['doi:10.5281/zenodo.1/', 'doi:10.34894/ABCDEF/']
print(*probe.order())
"""
    zenodo, dataverse = 'doi:10.5281/zenodo.1/', 'doi:10.34894/ABCDEF/'
    assert run(sys.executable, '-c', asked).stdout.split() == [zenodo, dataverse]
    site.write_text(connect.format("raise OSError('Network is unreachable')"))
    away = run('bash', '-e', '-c', probe['run'])
    assert away.returncode == 0, away.stderr
    assert away.stdout.splitlines()[0] == 'objectstore.surf.nl 443 5'
    assert output.read_text() == 'first=false\n'
    assert 'Zenodo stays first' in away.stdout
    assert run(sys.executable, '-c', asked).stdout.split() == [zenodo, dataverse]
    site.write_text(connect.format('return None'))
    output.write_text('')
    reachable = run('bash', '-e', '-c', probe['run'])
    assert reachable.returncode == 0, reachable.stderr
    assert reachable.stdout.splitlines() == ['objectstore.surf.nl 443 5']
    assert output.read_text() == 'first=true\n'
    first = run('bash', '-e', '-c', steps[ask]['run'])
    assert first.returncode == 0, first.stderr
    assert first.stdout.strip() == str(fetch)
    assert run(sys.executable, '-c', asked).stdout.split() == [dataverse, zenodo]
    patched = fetch.read_bytes()
    repeat = run('bash', '-e', '-c', steps[ask]['run'])
    assert repeat.returncode == 0, repeat.stderr
    assert fetch.read_bytes() == patched
    (warning,) = repeat.stdout.splitlines()
    assert warning.startswith('::warning::')
    assert 'fwl-io 1.2.3' in warning
