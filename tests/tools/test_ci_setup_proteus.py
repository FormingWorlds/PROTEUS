"""Unit tests for the hang limits of the setup-proteus composite action and its callers.

Contract checked:
- every step of the action that runs a mamba solve (setup-miniconda's env creation and
  the conda install steps) sets ``MAMBA_USE_SHARDED_REPODATA`` to ``'false'``;
- every workflow step that calls the action sets ``timeout-minutes`` of at most 30, since a
  step inside a composite action cannot carry its own timeout.

See also:
- .github/actions/setup-proteus/action.yml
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
SETUP_MINUTES_MAX = 30
_SOLVE = re.compile(r'^\s*mamba\s+(install|create|update)\b', re.M)


def _solve_steps(steps: list[dict]) -> list[dict]:
    """Steps that run a mamba solve: setup-miniconda, or a run script with mamba install."""
    return [
        s
        for s in steps
        if str(s.get('uses', '')).startswith('conda-incubator/setup-miniconda')
        or _SOLVE.search(s.get('run', ''))
    ]


def _caller_steps() -> list[tuple[str, dict]]:
    """(workflow file and job, step) for every workflow step that calls the action."""
    found = []
    for path in sorted((ROOT / '.github/workflows').glob('*.y*ml')):
        for job_id, job in (yaml.safe_load(path.read_text(encoding='utf-8'))['jobs']).items():
            for step in job.get('steps', []):
                if step.get('uses') == CALL:
                    found.append((f'{path.name}:{job_id}', step))
    return found


def test_mamba_solve_steps_run_with_sharded_repodata_off():
    """setup-miniconda and both conda install steps set MAMBA_USE_SHARDED_REPODATA=false."""
    steps = yaml.safe_load(ACTION.read_text(encoding='utf-8'))['runs']['steps']
    assert _SOLVE.search('        mamba install -n proteus -y sundials')
    assert not _SOLVE.search('        blas_info="$(mamba list -n proteus \'^libblas$\')"')
    solve = _solve_steps(steps)
    names = {s.get('name') for s in solve}
    assert {
        'Set up miniforge + proteus env',
        'Install conda dependencies (Linux)',
        'Install conda dependencies (macOS)',
    } <= names, names
    off = [
        s.get('name')
        for s in solve
        if (s.get('env') or {}).get('MAMBA_USE_SHARDED_REPODATA') == 'false'
    ]
    assert sorted(off) == sorted(names)


def test_every_caller_step_has_a_setup_timeout():
    """Each workflow step that uses setup-proteus has timeout-minutes in 1..30."""
    callers = _caller_steps()
    assert len({where.split(':')[0] for where, _ in callers}) >= 4, callers
    bad = [
        (where, step.get('timeout-minutes'))
        for where, step in callers
        if not isinstance(step.get('timeout-minutes'), int)
        or not 0 < step['timeout-minutes'] <= SETUP_MINUTES_MAX
    ]
    assert not bad, bad
