"""Test the manual regime request and the report that refers to it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]
WORKFLOW = Path(__file__).resolve().parents[2] / '.github/workflows/regime-set.yml'


@pytest.fixture
def request_and_report(tmp_path, monkeypatch):
    """Create the request for a main commit in an empty directory."""
    workflow = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)
    assert workflow['on'] == {
        'workflow_dispatch': '',
        'repository_dispatch': {'types': ['regime-report']},
    }
    jobs = workflow['jobs']
    assert jobs['report']['steps'][-1]['run'] == 'test ! -f attention'
    for job, event in [('request', 'workflow_dispatch'), ('report', 'repository_dispatch')]:
        assert (
            jobs[job]['if']
            == f"github.event_name == '{event}' && github.ref == 'refs/heads/main'"
        )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('GITHUB_SHA', 'a' * 40)
    monkeypatch.setenv('GITHUB_RUN_ID', '42')
    monkeypatch.setenv('GITHUB_EVENT_PATH', 'event.json')
    monkeypatch.setenv('GITHUB_STEP_SUMMARY', 'summary')
    exec(jobs['request']['steps'][0]['run'], {})
    request = json.loads(Path('request.json').read_text())
    assert request['sha'] == 'a' * 40 and request['run_id'] == '42'
    assert request['github'] == ['00', '05', '06', '16', '22', '23', '24', '25']
    assert request['known_failures'] == ['19', '20']
    assert '26' in request['norma']
    cases = {f'{i:02}' for i in range(27)}
    assert (
        sorted(cases - set(request['github'] + request['known_failures'])) == request['norma']
    )
    assert sorted(request['variants']) == ['03-short', '09-short', '13-short', '22-plus']
    cases.update(request['variants'])
    reply = dict(
        sha=request['sha'],
        run_id=request['run_id'],
        cases={k: {'verdict': 'pass'} for k in cases},
    )
    return reply, jobs['report']['steps'][1]['run']


@pytest.mark.parametrize('verdict', ['pass', 'review', 'fail', 'missing'])
def test_report_preserves_failures(request_and_report, verdict):
    """A known failure still needs attention and appears in both outputs."""
    reply, report = request_and_report
    reply['cases']['19']['verdict'] = verdict
    Path('event.json').write_text(json.dumps({'client_payload': reply}))
    exec(report, {})
    assert json.loads(Path('results.json').read_text()) == reply
    assert f'| 19 | {verdict} |' in Path('summary').read_text()
    assert Path('attention').exists() == (verdict != 'pass')


@pytest.mark.parametrize('fault', ['sha', 'run_id', 'absent', 'extra', 'verdict'])
def test_report_rejects_bad_reply(request_and_report, fault):
    """A different request or an invalid set of results cannot publish a summary."""
    reply, report = request_and_report
    if fault == 'absent':
        del reply['cases']['19']
    elif fault == 'extra':
        reply['cases']['27'] = {'verdict': 'pass'}
    elif fault == 'verdict':
        reply['cases']['20']['verdict'] = 'skip'
    else:
        reply[fault] = 'b' * 40 if fault == 'sha' else '43'
    Path('event.json').write_text(json.dumps({'client_payload': reply}))
    with pytest.raises(ValueError, match='Report does not match|Incomplete regime report'):
        exec(report, {})
    assert not Path('results.json').exists()
    assert not Path('summary').exists()


@pytest.mark.parametrize('field', ['known_failures', 'variants'])
def test_report_requires_complete_request(request_and_report, field):
    """Reject matching omissions from the request and its reply."""
    reply, report = request_and_report
    path = Path('request.json')
    request = json.loads(path.read_text())
    del reply['cases'][request[field].pop()]
    path.write_text(json.dumps(request))
    Path('event.json').write_text(json.dumps({'client_payload': reply}))
    with pytest.raises(ValueError, match='Invalid case list'):
        exec(report, {})
    assert not Path('results.json').exists()
