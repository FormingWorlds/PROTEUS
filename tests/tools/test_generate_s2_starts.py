"""
Tests of ``tools/generate_s2_starts.py`` without Julia: a stand-in replaces the AGNI solves.

The script solves the start profiles of the sulfur column tests. It must change these profiles
only, solve the rows of the current data file from the fixed first starts, and refuse a failed
solve and another AGNI source.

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
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import PROTEUS_ROOT

from tests.atmos_clim import test_slow_s2_saturation as s2

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_spec = importlib.util.spec_from_file_location(
    'generate_s2_starts', PROTEUS_ROOT / 'tools' / 'generate_s2_starts.py'
)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)
STORE = json.loads((script.DATA / 's2_columns.json').read_text())
SOLVED = {
    'ok': True,
    'attempts': ['succeeded'],
    'flux': 22.6,
    'p': np.arange(1.0, 51.0),
    'tmp': np.linspace(200.0, 1500.0, 50),
}


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Record of the solves and the freed columns. `result` is what each solve returns.

    The stand-ins replace functions that the test module must have; the rows come from it."""
    record = SimpleNamespace(solves=[], starts=[], freed=[], result=SOLVED)

    def column(setup, row, case):
        record.starts.append(json.loads(s2.STORE.read_text())[f'{case}_column'])
        return case

    def solve(setup, case, row):
        record.solves.append((case, dict(row)))
        return record.result

    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'AGNI.jl').write_bytes(b'module AGNI ')
    (tmp_path / 'src' / 'solver.jl').write_bytes(b'end')
    setup = (None, {'agni': str(tmp_path)})
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setattr(s2, '_agni_setup', lambda: nullcontext(setup))
    monkeypatch.setattr(s2, '_column', column)
    monkeypatch.setattr(s2, '_solve', solve)
    monkeypatch.setattr(s2.agni_mod, 'deallocate_atmos', record.freed.append)
    source = hashlib.sha256(b'module AGNI end').hexdigest()
    monkeypatch.setattr(script, 'SOURCE_SHA256', source)
    return record


def test_only_the_2_start_profiles_change(run):
    """Every other entry of the store stays, and the solves start from the fixed first starts."""
    path = s2.STORE
    new = json.loads(script._generate())
    assert list(new) == list(STORE)
    assert {key for key in STORE if new[key] != STORE[key]} == {'end_column', 'passage_column'}
    for case in ('end_column', 'passage_column'):
        assert new[case] == {'p_Pa': SOLVED['p'].tolist(), 'tmp_K': SOLVED['tmp'].tolist()}
    first = json.loads((script.DATA / 's2_first_starts.json').read_text())
    assert run.starts == [first['end_column'], first['passage_column']]
    assert run.starts[0]['tmp_K'] != STORE['end_column']['tmp_K']
    assert run.freed == ['end', 'passage']
    assert s2.STORE == path


def test_each_profile_belongs_to_its_own_planet_and_row(run):
    """1 solve at 1500 K for the end, and 5 rows forward and back to the first for the passage."""
    script._generate()
    case, hot = run.solves[0]
    assert (case, hot['T_surf'], hot['T_magma']) == ('end', 1500.0, 1500.0)
    assert hot['P_surf'] == STORE['end_row']['P_surf']
    assert [case for case, _ in run.solves[1:]] == ['passage'] * 11
    base, change = STORE['passage_row'], STORE['passage_change']
    for n, (_, row) in zip([-4, -3, -2, -1, 0, 1, 0, -1, -2, -3, -4], run.solves[1:]):
        for key in ('T_surf', 'T_magma', 'P_surf', 'S2_vmr'):
            assert row[key] == pytest.approx(base[key] + n * change[key], rel=1e-14)


@pytest.mark.parametrize(
    'fault',
    [
        {'ok': False, 'attempts': ['max_iterations'] * 3},
        {'p': np.arange(50.0)},
        {'p': np.ones(50)},
        {'p': np.append(np.arange(1.0, 50.0), np.inf)},
        {'tmp': np.linspace(1.0, 2.0, 49)},
    ],
    ids=['no solution', 'zero pressure', 'equal pressures', 'infinite', '49 layers'],
)
def test_an_invalid_column_is_refused(run, fault):
    """No profile comes from a failed solve or from a state without increasing pressure."""
    run.result = SOLVED | fault
    with pytest.raises(ValueError, match='Invalid end column at 1500.0 K'):
        script._generate()
    assert run.freed == ['end']


@pytest.mark.parametrize('T', [0.0, -50.0, np.nan], ids=['zero', 'negative', 'undefined'])
def test_a_temperature_is_checked_apart_from_the_solve(run, monkeypatch, T):
    """The script refuses a wrong temperature also when the check of the solve lets it pass."""
    monkeypatch.setattr(s2, 'converged', lambda solve: True)
    run.result = SOLVED | {'tmp': np.append(np.linspace(200.0, 1500.0, 49), T)}
    with pytest.raises(ValueError, match='Invalid end column'):
        script._generate()
    assert run.freed == ['end']


def test_another_agni_source_is_refused(run, monkeypatch):
    """The checksum of all Julia sources must match before the first solve."""
    monkeypatch.setattr(script, 'SOURCE_SHA256', '0' * 64)
    found = hashlib.sha256(b'module AGNI end').hexdigest()
    with pytest.raises(ValueError, match=f'AGNI 784e425d.*found {found}'):
        script._generate()
    assert run.solves == []


def test_the_output_is_a_new_file(run, monkeypatch, tmp_path, capsys):
    """A run writes the whole store and its checksum. An existing file, an empty path, and a folder
    that is missing or read-only stop the next run before its first solve."""
    output = tmp_path / 'new.json'
    monkeypatch.setattr(sys, 'argv', ['generate', str(output)])
    script.main()
    data = output.read_bytes()
    assert json.loads(data)['end_column']['tmp_K'] == SOLVED['tmp'].tolist()
    assert data.count(b'\n') == s2.STORE.read_bytes().count(b'\n')
    assert hashlib.sha256(data).hexdigest() in capsys.readouterr().err
    run.solves.clear()
    closed = tmp_path / 'closed'
    closed.mkdir(mode=0o500)
    for path in (output, '', tmp_path / 'missing' / 'new.json', closed / 'new.json'):
        monkeypatch.setattr(sys, 'argv', ['generate', str(path)])
        with pytest.raises(SystemExit):
            script.main()
        assert 'must be a new file' in capsys.readouterr().err
    assert run.solves == []
    assert output.read_bytes() == data


def test_a_failed_run_leaves_no_file(run, monkeypatch, tmp_path):
    """No file exists during the solves, so a run that fails or is killed leaves its path free."""
    output = tmp_path / 'new.json'
    monkeypatch.setattr(sys, 'argv', ['generate', str(output)])
    seen = []
    monkeypatch.setattr(s2, 'converged', lambda solve: seen.append(output.exists()) or True)
    run.result = SOLVED | {'p': np.ones(50)}
    with pytest.raises(ValueError, match='Invalid end column'):
        script.main()
    assert seen == [False]
    assert not output.exists()
