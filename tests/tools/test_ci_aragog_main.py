"""Check the weekly Linux test of PROTEUS with Aragog main."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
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


def test_aragog_main_runs_once_a_week_on_one_linux_runner():
    """Limit the scheduled check to one runner and keep it separate from pull requests."""
    workflow, job = _job()
    assert workflow['on'] == {'schedule': [{'cron': '37 15 * * 0'}], 'workflow_dispatch': ''}
    assert workflow['permissions'] == {'contents': 'read'}
    assert workflow['concurrency']['cancel-in-progress'] == 'false'
    assert job['runs-on'] == 'ubuntu-24.04'
    assert job['timeout-minutes'] == '45'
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
    install, unit, tables, smoke, check = (
        runs[k] for k in ('aragog', 'unit', 'tables', 'smoke', 'check')
    )
    order = [steps.index(s) for s in (setup, install, unit, tables, smoke, check)]
    assert order == sorted(order)
    assert 'https://github.com/FormingWorlds/aragog.git' in install['run']
    assert install['run'].startswith('set -euo pipefail')
    assert 'git ls-remote --exit-code "$repo" refs/heads/main' in install['run']
    assert '--no-deps --force-reinstall "fwl-aragog @ git+$repo@$sha"' in install['run']
    assert 'python -m pip check' in install['run']
    assert steps[0]['with'] == {'fetch-depth': '0', 'persist-credentials': 'false'}
    assert '^[0-9a-f]{40}$' in install['run']
    assert 'commit_id' in install['run'] and '_CVODE_AVAILABLE' in install['run']
    nightly = yaml.safe_load((WORKFLOWS / 'ci-nightly.yml').read_text())['jobs']['unit-tier']
    assert job['env']['EOS_SHA256'] == nightly['env']['EOS_SHA256']
    (cache,) = [s for s in steps if s.get('uses', '').startswith('actions/cache@')]
    assert '${{ env.EOS_SHA256 }}' in cache['with']['key']
    reference = {s['name']: s for s in nightly['steps'] if 'name' in s}
    for step in (unit, smoke):
        assert reference[step['name']]['run'].splitlines()[0] in step['run']
        assert '--cov' not in step['run'] and '-n' not in step['run'].split()
        assert f'--junitxml=junit-{step["id"]}.xml' in step['run']
    (upload,) = [s for s in steps if s.get('uses', '').startswith('actions/upload-artifact@')]
    assert upload.get('if') == 'always()' and upload['with']['path'] == 'junit-*.xml'
    required = reference['Check required smoke tests']['run']
    assert set(re.findall(r'test_aragog_core_balance_smoke\.(test_\w+)', required)) == set(
        SMOKE
    )
    assert '--ignore=tests/examples' in unit['run']
    assert 'shasum -a 256 -c -' in tables['run']
    assert 'test -s "$table.cache.npz"' in tables['run']
    assert (
        smoke['env']['ARAGOG_TEST_EOS_DIR']
        == reference['Run smoke tests']['env']['ARAGOG_TEST_EOS_DIR']
    )


@pytest.mark.parametrize(
    'bad, target',
    [
        (None, None),
        *(('missing', name) for name in UNIT + SMOKE),
        ('skipped', 'test_optional_interface'),
        ('skipped', SMOKE[1]),
        ('failure', UNIT[0]),
        ('error', SMOKE[2]),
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
