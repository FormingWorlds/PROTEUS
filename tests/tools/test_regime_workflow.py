"""Test the manual regime request and the report that refers to it."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]
ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / '.github/workflows/regime-set.yml'


@pytest.fixture
def request_and_report(tmp_path, monkeypatch):
    """Create the request for a main commit in an empty directory."""
    workflow = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)
    assert workflow['on'] == {
        'workflow_dispatch': '',
        'repository_dispatch': {'types': ['regime-report']},
    }
    jobs = workflow['jobs']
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


def flag_step():
    """Run the last step of the report job as GitHub does, and return its result."""
    step = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)['jobs']['report']['steps'][
        -1
    ]
    return subprocess.run(['bash', '-e', '-c', step['run']], capture_output=True, text=True)


@pytest.mark.parametrize(
    ('case', 'verdict', 'text', 'red'),
    [
        ('19', 'fail', 'fail (known failure)', False),
        ('19', 'pass', 'pass: remove it from the list of known failures', True),
        ('19', 'review', 'review', True),
        ('19', 'missing', 'missing', True),
        ('18', 'fail', 'fail', True),
        ('18', 'pass', 'pass', False),
    ],
)
def test_report_marks_known_failures(request_and_report, case, verdict, text, red):
    """A known failure alone leaves the job green. One that passes turns it red, as does every
    other result that is no pass. The stored results keep the verdicts of the reply."""
    reply, report = request_and_report
    for known in ('19', '20'):
        reply['cases'][known]['verdict'] = 'fail'
    reply['cases'][case]['verdict'] = verdict
    Path('event.json').write_text(json.dumps({'client_payload': reply}))
    exec(report, {})
    assert json.loads(Path('results.json').read_text()) == reply
    summary = Path('summary').read_text()
    assert f'| {case} | {text} |' in summary and '| 20 | fail (known failure) |' in summary
    flag = flag_step()
    assert (flag.returncode != 0) == red
    assert flag.stdout == (f'| {case} | {text} |\n' if red else '')


def test_report_prints_every_flagged_case(request_and_report):
    """The last step prints all unexpected results, not only the last one."""
    reply, report = request_and_report
    for case, verdict in (('18', 'fail'), ('19', 'pass'), ('20', 'fail')):
        reply['cases'][case]['verdict'] = verdict
    Path('event.json').write_text(json.dumps({'client_payload': reply}))
    exec(report, {})
    flag = flag_step()
    assert flag.returncode == 1
    assert flag.stdout == (
        '| 18 | fail |\n| 19 | pass: remove it from the list of known failures |\n'
    )


def test_regime_page_names_the_known_failures(request_and_report):
    """The table of hosts gives the list of the workflow."""
    known = json.loads(Path('request.json').read_text())['known_failures']
    page = (ROOT / 'docs/How-to/regime_set.md').read_text()
    assert known == ['19', '20']
    assert f'| Norma, known failures | {", ".join(known)} |' in page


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
