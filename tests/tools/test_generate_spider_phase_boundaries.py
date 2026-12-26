"""Check both phase files before publication."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from proteus.utils import data

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import generate_spider_phase_boundaries as phase  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.fixture
def curves(tmp_path, monkeypatch):
    """Supply linear temperature tables on 0 to 4 GPa and two existing files."""
    monkeypatch.setattr(phase, 'MELTING_CURVES_BASE', tmp_path)
    monkeypatch.setattr(phase, 'EOS_DYNAMIC_BASE', tmp_path / 'eos')
    monkeypatch.setattr(phase, 'SPIDER_ROOT', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['phase', '--melting-dir', 'curves'])
    folder = tmp_path / 'curves'
    folder.mkdir()
    inputs, outputs = [], []
    for name in ('solidus', 'liquidus'):
        inputs.append(folder / f'{name}_P-T.dat')
        outputs.append(folder / f'{name}_P-S.dat')
        inputs[-1].write_text('0 1000\n4e9 1100\n')
        outputs[-1].write_bytes(name.encode())
    monkeypatch.setattr(phase, 'find_tp_curves', lambda name: inputs)
    fetched = tmp_path / 'fetched'
    local = tmp_path / 'lookup_data/1TPa-dK09-elec-free'
    for pair in (fetched, local):
        pair.mkdir(parents=True)
        for part in ('solid', 'melt'):
            (pair / f'temperature_{part}.dat').touch()
    monkeypatch.setattr(data, 'find_lookup_table_dir', lambda root: fetched)
    reads = []

    def table(path):
        """Return T(S,P) in K with an exact inverse inside the grid."""
        reads.append(path.parent)
        return dict(
            nS=2,
            nP=2,
            S_nd=np.array([0.0, 1.0]),
            P_nd=np.array([0.0, 4.0]),
            S_scale=1e3,
            P_scale=1e9,
            values=np.array([[500.0, 500.0], [1500.0, 1500.0]]),
        )

    monkeypatch.setattr(phase, 'load_spider_2d', table)
    return inputs, outputs, reads


@pytest.mark.parametrize(
    'bad',
    [
        '0 1000\n4 1100\n',
        '0 1800\n4e9 2000\n',
        '0 1000\n2e9 2500\n4e9 1000\n',
        '0 1000\n2e9 nan\n4e9 1000\n',
        '4e9 1000\n5e9 1100\n',
    ],
)
def test_bad_liquidus_preserves_pair(curves, bad):
    """An empty or disconnected common pressure interval cannot replace either file."""
    inputs, outputs, _ = curves
    inputs[1].write_text(bad)
    with pytest.raises(SystemExit) as exc:
        phase.main()
    assert 'Input pressures [Pa]' in exc.value.code
    assert 'melt 500 to 1500' in exc.value.code
    assert [p.read_bytes() for p in outputs] == [b'solidus', b'liquidus']


def test_fetched_tables_and_edge_trim(curves, tmp_path):
    """Use fetched tables before bundled tables and allow a shorter liquidus."""
    inputs, outputs, reads = curves
    inputs[1].write_text('1e9 1000\n3e9 1100\n')
    phase.main()
    assert reads == [tmp_path / 'fetched'] * 2
    np.testing.assert_array_equal(np.loadtxt(outputs[1])[:, 0], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(np.loadtxt(outputs[0])[:, 0], [0.0, 1.0, 2.0, 3.0, 4.0])


def test_no_default_for_custom_eos(curves, monkeypatch):
    """An absent named EOS stops before any read of the default pair."""
    _, outputs, reads = curves
    monkeypatch.setattr(sys, 'argv', [*sys.argv, '--eos-dir', 'absent'])
    with pytest.raises(SystemExit) as exc:
        phase.main()
    assert exc.value.code and not reads
    assert [p.read_bytes() for p in outputs] == [b'solidus', b'liquidus']


@pytest.mark.parametrize('present', ['solid', 'melt'])
def test_one_table_is_not_a_pair(curves, tmp_path, monkeypatch, present):
    """A folder with the table of one phase stops the tool before any read."""
    _, outputs, reads = curves
    folder = tmp_path / 'eos/half/P-S'
    folder.mkdir(parents=True)
    (folder / f'temperature_{present}.dat').touch()
    monkeypatch.setattr(sys, 'argv', [*sys.argv, '--eos-dir', 'half'])
    with pytest.raises(SystemExit) as exc:
        phase.main()
    assert str(folder) in str(exc.value.code) and not reads
    assert [p.read_bytes() for p in outputs] == [b'solidus', b'liquidus']


@pytest.mark.parametrize('named', [True, False])
def test_local_table_selection(curves, tmp_path, monkeypatch, named):
    """Prefer a complete named pair and use the bundled pair as a last resort."""
    _, outputs, reads = curves
    path = tmp_path / 'eos/WolfBower2018_MgSiO3/P-S'
    path.mkdir(parents=True)
    (path / 'temperature_melt.dat').touch()
    if named:
        (path / 'temperature_solid.dat').touch()
    else:
        monkeypatch.setattr(data, 'find_lookup_table_dir', lambda root: None)
    phase.main()
    expected = path if named else tmp_path / 'lookup_data/1TPa-dK09-elec-free'
    assert reads == [expected] * 2
    assert all(f.read_text().startswith('# 5 5') for f in outputs)


def test_gap_in_one_curve(curves):
    """A solidus with a gap above the end of the liquidus cannot be written."""
    inputs, outputs, _ = curves
    inputs[0].write_text('0 1000\n2e9 1000\n3e9 2500\n4e9 1000\n')
    inputs[1].write_text('0 1000\n2e9 1100\n')
    with pytest.raises(SystemExit) as exc:
        phase.main()
    assert 'solidus 4, liquidus 3' in exc.value.code
    assert [p.read_bytes() for p in outputs] == [b'solidus', b'liquidus']


def test_disjoint_pressure_ranges(curves):
    """Two finite intervals with only one common point cannot define a pair."""
    inputs, outputs, _ = curves
    inputs[0].write_text('0 1100\n2e9 1100\n')
    inputs[1].write_text('2e9 1200\n4e9 1300\n')
    with pytest.raises(SystemExit) as exc:
        phase.main()
    assert exc.value.code
    assert [p.read_bytes() for p in outputs] == [b'solidus', b'liquidus']
