"""
Tests of ``tools/generate_s2_starts.py`` without Julia: a stand-in replaces the AGNI solves.

The script solves the start profiles of the sulfur column tests. It must change these profiles
only, and it must refuse a failed solve, another AGNI source and another seed file.

See also:
- docs/How-to/testing.md
- docs/Validation/atmos_clim/sulfur_condensation.md
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

ROOT = Path(__file__).resolve().parents[2]
SOLVED = {
    'ok': True,
    'p': np.arange(1.0, 51.0),
    'tmp': np.linspace(200.0, 1500.0, 50),
}


@pytest.fixture
def tool(monkeypatch, tmp_path):
    """The script, a stand-in for the test module with the solves, and an AGNI source folder."""
    monkeypatch.setattr(sys, 'path', list(sys.path))
    spec = importlib.util.spec_from_file_location(
        'generate_s2_starts', ROOT / 'tools' / 'generate_s2_starts.py'
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    store = json.loads(script.STORE.read_bytes())
    s2 = SimpleNamespace(
        STORE=script.STORE,
        solves=[],
        freed=0,
        result=SOLVED,
        _row=lambda name, **values: store[name] | values,
        _agni_setup=lambda: nullcontext((None, {'agni': str(tmp_path)})),
        _column=lambda setup, row, case: case,
        _converged=lambda result: result['ok'],
    )

    def solve(setup, case, row):
        s2.solves.append((case, row['T_surf']))
        return s2.result

    s2._solve = solve
    s2.agni_mod = SimpleNamespace(
        deallocate_atmos=lambda atmos: setattr(s2, 'freed', s2.freed + 1)
    )
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'AGNI.jl').write_bytes(b'module AGNI end')
    source = hashlib.sha256(b'module AGNI end').hexdigest()
    monkeypatch.setattr(script, 'SOURCE_SHA256', source)
    monkeypatch.setitem(sys.modules, 'tests.atmos_clim.test_slow_s2_saturation', s2)
    monkeypatch.setattr(
        sys.modules.setdefault('tests.atmos_clim', SimpleNamespace()),
        'test_slow_s2_saturation',
        s2,
        raising=False,
    )
    return script, s2


def test_only_the_2_start_profiles_change(tool):
    """Every other entry of the store stays, and each profile comes from its own planet."""
    script, s2 = tool
    old = json.loads(script.STORE.read_bytes())
    new = json.loads(script._generate(script.STORE))
    assert list(new) == list(old)
    assert {key for key in old if new[key] != old[key]} == {'end_column', 'passage_column'}
    for case in ('end_column', 'passage_column'):
        assert new[case] == {'p_Pa': SOLVED['p'].tolist(), 'tmp_K': SOLVED['tmp'].tolist()}
    first, change = old['passage_row']['T_surf'], old['passage_change']['T_surf']
    there = [first + n * change for n in old['passage_steps'][:6]]
    assert s2.solves[0] == ('end', 1500.0)
    assert s2.solves[1:] == [('passage', T) for T in there + there[-2::-1]]
    assert s2.freed == 2


@pytest.mark.parametrize(
    'fault',
    [
        {'ok': False},
        {'p': np.arange(50.0)},
        {'p': np.ones(50)},
        {'p': np.full(50, np.nan)},
        {'tmp': np.ones(49)},
    ],
    ids=['no solution', 'zero pressure', 'equal pressures', 'undefined', '49 layers'],
)
def test_an_invalid_column_is_refused(tool, fault):
    """No profile is written from a failed solve or from a state without increasing pressure."""
    script, s2 = tool
    s2.result = SOLVED | fault
    with pytest.raises(ValueError, match='Invalid end column at 1500.0 K'):
        script._generate(script.STORE)
    assert s2.solves == [('end', 1500.0)]
    assert s2.freed == 1


def test_another_agni_source_or_seed_is_refused(tool, monkeypatch, tmp_path):
    """The checksums of the Julia source and of the seed file must both match."""
    script, s2 = tool
    seed, output = tmp_path / 'seed.json', tmp_path / 'new.json'
    seed.write_bytes(script.STORE.read_bytes() + b' ')
    monkeypatch.setattr(sys, 'argv', ['generate', str(output), '--seed', str(seed)])
    with pytest.raises(ValueError, match='Unexpected sulfur seed file'):
        script.main()
    monkeypatch.setattr(script, 'SOURCE_SHA256', '0' * 64)
    with pytest.raises(ValueError, match='Expected the Julia source of AGNI 784e425d'):
        script._generate(script.STORE)
    assert s2.solves == []
    assert not output.exists()


def test_the_output_file_is_complete_and_never_overwritten(tool, monkeypatch, tmp_path):
    """A run from an accepted seed writes the whole store; a second run keeps the first file."""
    script, _ = tool
    seed, output = tmp_path / 'seed.json', tmp_path / 'new.json'
    seed.write_bytes(script.STORE.read_bytes())
    monkeypatch.setattr(script, 'SEED_SHA256', hashlib.sha256(seed.read_bytes()).hexdigest())
    monkeypatch.setattr(sys, 'argv', ['generate', str(output), '--seed', str(seed)])
    script.main()
    data = output.read_bytes()
    assert json.loads(data)['end_column']['tmp_K'] == SOLVED['tmp'].tolist()
    assert data.count(b'\n') == script.STORE.read_bytes().count(b'\n')
    with pytest.raises(FileExistsError):
        script.main()
    assert output.read_bytes() == data
