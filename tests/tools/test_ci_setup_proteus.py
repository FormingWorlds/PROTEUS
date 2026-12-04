"""Unit tests for the hang limits of the setup-proteus composite action and its callers.

Every mamba or conda solve step of .github/actions/setup-proteus/action.yml sets
``MAMBA_USE_SHARDED_REPODATA`` to ``'false'``, and every workflow step that calls the action sets
``timeout-minutes`` for its ``full-data`` input (a step inside a composite action has none).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

ROOT = Path(__file__).resolve().parents[2]
ACTION = ROOT / '.github/actions/setup-proteus/action.yml'
CALL = './.github/actions/setup-proteus'
# A full-data setup can download FWL_DATA inside the action, so it gets more time.
SETUP_MINUTES = {'false': 30, 'true': 50}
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
    """setup-miniconda and both conda install steps set MAMBA_USE_SHARDED_REPODATA=false."""
    steps = yaml.safe_load(ACTION.read_text(encoding='utf-8'))['runs']['steps']
    solve = [
        s
        for s in steps
        if s.get('uses', '').startswith('conda-incubator/setup-miniconda')
        or _SOLVE.search(s.get('run', ''))
    ]
    names = {s.get('name') for s in solve}
    assert {
        'Set up miniforge + proteus env',
        'Install conda dependencies (Linux)',
        'Install conda dependencies (macOS)',
    } <= names, names
    assert all(
        (s.get('env') or {}).get('MAMBA_USE_SHARDED_REPODATA') == 'false' for s in solve
    ), names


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
