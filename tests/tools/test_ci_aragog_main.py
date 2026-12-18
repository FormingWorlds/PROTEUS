"""Check the weekly Linux test of PROTEUS with Aragog main."""

from __future__ import annotations

import importlib.metadata
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest
import yaml

from tests.tools.test_ci_tier_coverage import _tiers_per_test

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

WORKFLOWS = Path(__file__).resolve().parents[2] / '.github/workflows'
WORKFLOW = WORKFLOWS / 'ci-aragog-main.yml'
UNIT = (
    'test_setup_solver_zalmoxis_inner_radius',
    'test_cvode_factory_installs_with_empty_mesh_mock',
)
SMOKE = (
    'test_heat_content_over_capacity_is_the_basic_node_temperature',
    'test_heat_change_plus_cmb_heat_is_the_aragog_closure_term',
    'test_an_update_on_an_unchanged_mesh_books_zero',
)


def _job():
    """Read the single job without converting the YAML key on to a boolean."""
    workflow = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)
    (job,) = workflow['jobs'].values()
    return workflow, job


def test_aragog_main_runs_both_tiers_without_conditions():
    """Keep both tiers mandatory and upload the reports even on failure."""
    workflow, job = _job()
    assert set(workflow['on']) == {'schedule', 'workflow_dispatch'}
    assert workflow['permissions'] == {'contents': 'read'}
    assert workflow['concurrency']['cancel-in-progress'] == 'false'
    assert 'if' not in job
    steps = job['steps']
    (upload,) = [s for s in steps if s.get('uses', '').startswith('actions/upload-artifact@')]
    assert all('if' not in s for s in steps if s is not upload)
    assert all('|| true' not in s.get('run', '') for s in steps)
    assert upload.get('if') == 'always()'
    assert upload['with']['path'] == 'junit-*.xml'
    assert upload['with'].get('retention-days') == '14'
    assert job['env']['PROTEUS_CI_NIGHTLY'] == '1'
    assert 'strategy' not in job
    assert 'continue-on-error' not in job
    assert all('continue-on-error' not in step for step in job['steps'])


def test_aragog_main_replaces_the_release_before_both_tiers():
    """Use the Aragog commit, CVODE and the same smoke tables as the nightly."""
    _, job = _job()
    steps = job['steps']
    (setup,) = [s for s in steps if s.get('uses') == './.github/actions/setup-proteus']
    assert setup['with']['full-data'] == 'false'
    runs = {s['id']: s for s in steps if 'id' in s}
    install, unit, tables, smoke = (runs[k] for k in ('aragog', 'unit', 'tables', 'smoke'))
    sequence = (setup, install, runs['dependencies'], unit, tables, smoke, runs['check'])
    order = [steps.index(s) for s in sequence]
    assert order == sorted(order)
    assert 'https://github.com/FormingWorlds/aragog.git' in install['run']
    assert install['run'].startswith('set -euo pipefail')
    assert 'git ls-remote --exit-code "$repo" refs/heads/main' in install['run']
    assert '--no-deps --force-reinstall "fwl-aragog @ git+$repo@$sha"' in install['run']
    assert steps[0]['with'] == {'fetch-depth': '0', 'persist-credentials': 'false'}
    assert '^[0-9a-f]{40}$' in install['run']
    assert sum(s.get('run', '').count('pip install') for s in steps) == 1
    nightly = yaml.safe_load((WORKFLOWS / 'ci-nightly.yml').read_text())['jobs']['unit-tier']
    assert job['env']['EOS_SHA256'] == nightly['env']['EOS_SHA256']
    (cache,) = [s for s in steps if s.get('uses', '').startswith('actions/cache@')]
    assert '${{ env.EOS_SHA256 }}' in cache['with']['key']
    reference = {s['id']: s for s in nightly['steps'] if 'id' in s}
    for step in (unit, smoke):
        args = shlex.split(step['run'])
        assert args[:3] == shlex.split(reference[step['id']]['run'])[:3]
        assert '-k' not in args
        assert '--cov' not in step['run'] and '-n' not in step['run'].split()
        assert f'--junitxml=junit-{step["id"]}.xml' in step['run']
    required = reference['check']['run']
    assert set(re.findall(r'test_aragog_core_balance_smoke\.(test_\w+)', required)) == set(
        SMOKE
    )
    assert '--ignore=tests/examples' in unit['run']
    assert 'shasum -a 256 -c -' in tables['run']
    assert 'test -s "$table.cache.npz"' in tables['run']
    assert (
        smoke['env']['ARAGOG_TEST_EOS_DIR'] == reference['smoke']['env']['ARAGOG_TEST_EOS_DIR']
    )


@pytest.mark.parametrize('conflict', [False, True])
def test_aragog_main_warns_about_unrelated_dependencies(conflict):
    """Keep unrelated conflicts visible even when pip also reports an Aragog error."""
    _, job = _job()
    (check,) = [s['run'] for s in job['steps'] if s.get('id') == 'dependencies']
    assert 'python -m pip check' in check
    output = 'other requires numpy' + ('\nPROTEUS requires FWL-Aragog' if conflict else '')
    script = 'python() { echo "$report"; return 1; }\n' + check
    result = subprocess.run(
        ['bash', '-ec', script], env={'report': output}, text=True, capture_output=True
    )
    assert result.returncode == int(conflict)
    assert '::warning::other requires numpy' in result.stdout
    assert ('::error::PROTEUS requires FWL-Aragog' in result.stdout) == conflict


@pytest.mark.parametrize(
    'commit, cvode, error',
    [('main', True, None), ('other', True, 'requested commit'), ('main', False, 'CVODE')],
)
def test_aragog_main_checks_the_imported_solver(monkeypatch, capsys, commit, cvode, error):
    """Run the install step's Python check against a known distribution and solver."""
    _, job = _job()
    (install,) = [s['run'] for s in job['steps'] if s.get('id') == 'aragog']
    code = install.split("<<'PY'\n")[1].split('\nPY')[0]
    dist = SimpleNamespace(
        read_text=lambda _: json.dumps({'vcs_info': {'commit_id': commit}}),
        locate_file=Path,
    )
    solver = SimpleNamespace(__file__='aragog/solver/entropy_solver.py', _CVODE_AVAILABLE=cvode)
    monkeypatch.setitem(sys.modules, 'aragog.solver', SimpleNamespace(entropy_solver=solver))
    monkeypatch.setattr(importlib.metadata, 'distribution', {'fwl-aragog': dist}.__getitem__)
    monkeypatch.setattr(sys, 'argv', ['-', 'main'])
    try:
        exec(code, {})
    except SystemExit as exc:
        assert error and error in str(exc)
    else:
        assert error is None
    output = capsys.readouterr().out
    assert f'Aragog {commit}' in output
    assert solver.__file__ in output


@pytest.mark.parametrize(
    'bad, target',
    [
        (None, None),
        *(('missing', name) for name in UNIT + SMOKE),
        ('skipped', 'test_optional_interface'),
        ('skipped', SMOKE[1]),
    ],
)
def test_aragog_main_requires_the_wrapper_and_core_tests(tmp_path, bad, target):
    """Reject missing cases and skips that could hide a change to the Aragog interface."""
    _, job = _job()
    (check,) = [s['run'] for s in job['steps'] if s.get('id') == 'check']
    for tier, module, names in [
        ('unit', 'test_aragog', UNIT),
        ('smoke', 'test_aragog_core_balance_smoke', SMOKE),
    ]:
        tiers = _tiers_per_test(
            WORKFLOWS.parents[1] / 'tests/interior_energetics' / f'{module}.py'
        )
        assert all(tiers[name] == {tier} for name in names)
        suite = ET.Element('testsuite')
        for name in (*names, 'test_optional_interface') if tier == 'unit' else names:
            if name == target and bad == 'missing':
                continue
            case = ET.SubElement(
                suite, 'testcase', classname=f'tests.interior_energetics.{module}', name=name
            )
            if name == target:
                ET.SubElement(case, bad)
        ET.ElementTree(suite).write(tmp_path / f'junit-{tier}.xml')
    result = subprocess.run(
        ['bash', '-ec', check], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == int(bad is not None), result.stderr
    if bad:
        assert target in result.stderr
