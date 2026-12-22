"""Tests of proteus.interior_energetics.melting_guard and its calls in wrapper.py and adiabat.py.

Invariants checked: a run stops when its mantle leaves the pressure range in which the melting
curves are valid, and passes inside it; the range ends at the last row before the first faulty
row (solidus above liquidus, or a row at the temperature ceiling of the EOS table).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from proteus.interior_energetics import adiabat, wrapper
from proteus.interior_energetics import melting_guard as mg
from tests.interior_energetics.test_wrapper_melting_derive import (
    _write_synthetic_ps_phase_table,
)

hypothesis = pytest.importorskip('hypothesis')
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

GPA = 1.0e9
S_MAX = 3000.0


def _table_T(P, S):
    return 300.0 + 1.0e-9 * P + 2.0 * S


def _write_eos_tables(folder: Path) -> None:
    """Write both phase tables with T = _table_T, S from 100 to 3000 J/kg/K, P to 1 TPa."""
    for name in ('temperature_melt.dat', 'temperature_solid.dat'):
        _write_synthetic_ps_phase_table(
            folder / name, np.linspace(0.0, 1.0e12, 11), np.linspace(100.0, S_MAX, 30), _table_T
        )


def _write_pt(path: Path, P, T) -> Path:
    np.savetxt(path, np.column_stack([P, T]), fmt='%.18e', header='Pressure_Pa Temperature_K')
    return path


def _pair(folder: Path, P_gpa, T_sol, T_liq) -> tuple[Path, Path]:
    P = np.asarray(P_gpa, dtype=float) * GPA
    return _write_pt(folder / 'solidus.dat', P, T_sol), _write_pt(
        folder / 'liquidus.dat', P, T_liq
    )


def _grid_pair(folder: Path, cross_gpa: float) -> tuple[Path, Path]:
    """Curves 600 K apart on rows 0 to 999 GPa; the solidus is 50 K too high from ``cross_gpa``."""
    P = np.arange(1000.0)
    T_liq = 2000.0 + 2.0 * P
    return _pair(folder, P, np.where(P >= cross_gpa, T_liq + 50.0, T_liq - 600.0), T_liq)


def _stop(check, *args) -> str:
    """The message of the range error that ``check`` raises, or '' when it passes."""
    try:
        check(*args)
    except mg.MeltingCurveRangeError as exc:
        return str(exc)
    return ''


def _run_config(
    module='spider',
    mantle='WolfBower2018:MgSiO3',
    const_properties=False,
    energetics='aragog',
    melting_dir='my_set',
):
    """The config fields that the checks read."""
    return SimpleNamespace(
        interior_struct=SimpleNamespace(
            module=module,
            melting_dir=melting_dir,
            zalmoxis=SimpleNamespace(mantle_eos=mantle),
        ),
        interior_energetics=SimpleNamespace(
            module=energetics, const_properties=const_properties
        ),
    )


@pytest.mark.parametrize(
    'P, T, match',
    [
        ([0.0], [2000.0], '2-column'),
        ([0.0, 1.0e9], [[2000.0, 1.0], [2100.0, 1.0]], '2-column'),
        ([0.0, 1.0e9], [2000.0, np.nan], 'finite'),
        ([0.0, np.inf], [2000.0, 2100.0], 'finite'),
        ([-1.0, 1.0e9], [2000.0, 2100.0], '0 Pa or more'),
        ([1.0e9, 0.0, 1.0e9], [2100.0, 2000.0, 2200.0], '1 row per pressure'),
        ([0.0, 1.0e9], [0.0, 2000.0], 'temperatures above 0 K'),
    ],
    ids=[
        'one_row',
        'three_columns',
        'nan_temperature',
        'inf_pressure',
        'negative_pressure',
        'repeated_pressure',
        'zero_temperature',
    ],
)
def test_read_pt_curve_refuses_invalid_files(tmp_path, P, T, match):
    """A file without one finite temperature per pressure is refused, and the message names it."""
    with pytest.raises(ValueError, match=match) as exc:
        mg.read_pt_curve(_write_pt(tmp_path / 'curve.dat', P, T))
    assert 'curve.dat' in str(exc.value)


@pytest.mark.parametrize('text', ['0 2000\n1e9 2100 1\n', '0 2000\n1e9 abc\n'])
def test_read_pt_curve_names_a_file_that_it_cannot_parse(tmp_path, text):
    """A ragged row or a word instead of a number gives an error with the file name."""
    (tmp_path / 'curve.dat').write_text(text)
    with pytest.raises(ValueError, match='curve.dat') as exc:
        mg.read_pt_curve(tmp_path / 'curve.dat')
    assert 'columns' in str(exc.value) or 'abc' in str(exc.value)


@settings(max_examples=40, deadline=None)
@given(
    rows=st.dictionaries(st.floats(0.0, 1.0e13), st.floats(1.0, 1.0e5), min_size=2, max_size=8)
)
def test_read_pt_curve_returns_the_rows_in_pressure_order(tmp_path_factory, rows):
    """Rows in any order come back ascending in pressure, each with its own temperature."""
    path = _write_pt(tmp_path_factory.mktemp('pt') / 'c.dat', list(rows), list(rows.values()))
    P, T = mg.read_pt_curve(path)
    assert P.tolist() == sorted(rows)
    assert T.tolist() == [rows[p] for p in sorted(rows)]


@pytest.mark.parametrize(
    'bad, expected', [([0, 0, 0], 3.0), ([0, 1, 0], 1.0), ([0, 0, 1], 2.0), ([1, 0, 0], 0.0)]
)
def test_last_valid_is_the_row_before_the_first_bad_row(bad, expected):
    """A valid row after a bad row does not extend the range; a bad first row leaves none."""
    P = np.array([1.0, 2.0, 3.0])
    assert mg.last_valid(P, np.array(bad, dtype=bool)) == expected
    assert mg.last_valid(P, np.logical_or.accumulate(bad)) == expected


@pytest.mark.physics_invariant
@pytest.mark.parametrize('cross_gpa, valid_gpa', [(475.0, 474.0), (0.0, 0.0)])
def test_file_range_ends_before_the_solidus_passes_the_liquidus(tmp_path, cross_gpa, valid_gpa):
    """The range ends at the row before the crossing, and at 0 GPa for a swapped pair."""
    limits = mg.file_range('X', *_grid_pair(tmp_path, cross_gpa))
    assert limits['valid_to'] == pytest.approx(valid_gpa * GPA, rel=1e-12)
    assert (limits['set'], limits['valid_from']) == ('X', 0.0)
    assert limits['reason'] == 'the solidus lies above the liquidus'


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'T_sol, T_liq',
    [
        ([2000.0, 3000.0], [2500.0, 2900.0, 2400.0, 3500.0]),
        ([2000.0, 2400.0, 3600.0, 3000.0], [2500.0, 3500.0]),
    ],
    ids=['liquidus_dips', 'solidus_peaks'],
)
def test_file_range_finds_a_crossing_between_the_rows_of_one_file(tmp_path, T_sol, T_liq):
    """The curves cross only at 50 GPa, a row that 1 of the 2 files does not hold."""
    rows = {2: np.array([0.0, 100.0]) * GPA, 4: np.array([0.0, 40.0, 50.0, 100.0]) * GPA}
    sol = _write_pt(tmp_path / 's.dat', rows[len(T_sol)], T_sol)
    liq = _write_pt(tmp_path / 'l.dat', rows[len(T_liq)], T_liq)
    limits = mg.file_range('X', sol, liq)
    assert limits['valid_to'] == pytest.approx(40.0 * GPA)
    assert limits['reason'] == 'the solidus lies above the liquidus'


@pytest.mark.physics_invariant
def test_file_range_accepts_equal_curves_on_different_rows(tmp_path):
    """One line sampled on 2 grids differs by round-off only, which is no order fault."""
    P_s, P_l = np.linspace(0.0, 300.0, 97) * GPA, np.linspace(0.0, 300.0, 41) * GPA
    sol = _write_pt(tmp_path / 's.dat', P_s, 1500.0 + P_s / 3.0e7)
    liq = _write_pt(tmp_path / 'l.dat', P_l, 1500.0 + P_l / 3.0e7)
    limits = mg.file_range('X', sol, liq)
    assert limits['valid_to'] == pytest.approx(300.0 * GPA)
    assert 'last row' in limits['reason']


def test_file_range_is_the_range_that_both_files_cover(tmp_path):
    """The higher first row and the lower last row count, and not the solidus past the last
    liquidus row, where the held liquidus lies below it."""
    sol = _write_pt(tmp_path / 's.dat', [2.0 * GPA, 100.0 * GPA], [1800.0, 3500.0])
    P_liq = np.array([0.0, 2.0, 80.0, 90.0]) * GPA
    liq = _write_pt(tmp_path / 'l.dat', P_liq, [1900.0, 2500.0, 3300.0, 3400.0])
    limits = mg.file_range('X', sol, liq)
    assert limits['valid_from'] == pytest.approx(2.0 * GPA)
    assert limits['valid_to'] == pytest.approx(90.0 * GPA)
    assert 'l.dat' in limits['reason'] and 'in Pa' in limits['reason']


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'P_sol, T_sol, T_liq',
    [([1.0, 90.0], [2600.0, 3600.0], [2500.0, 3500.0]), ([5.0, 90.0], [2600.0, 2700.0], None)],
    ids=['swapped_from_a_late_first_row', 'held_solidus_above_the_liquidus'],
)
def test_a_pair_in_the_wrong_order_at_the_mantle_top_has_no_valid_pressure(
    tmp_path, P_sol, T_sol, T_liq
):
    """The solver holds the first value, so a pair that is reversed there stops every mantle,
    also one that ends above the first row."""
    sol = _write_pt(tmp_path / 's.dat', np.array(P_sol) * GPA, T_sol)
    P_liq = P_sol if T_liq else [0.0, 90.0]
    liq = _write_pt(tmp_path / 'l.dat', np.array(P_liq) * GPA, T_liq or [2500.0, 3500.0])
    limits = mg.file_range('X', sol, liq)
    assert limits['reason'] == 'the solidus lies above the liquidus'
    assert 'valid to 0 GPa' in _stop(mg.check_range, limits, 0.8 * GPA)


@pytest.mark.physics_invariant
@settings(max_examples=100, deadline=None)
@given(
    valid_from=st.floats(0.0, 1.0e10),
    valid_to=st.floats(1.0e10, 1.0e12),
    P_max=st.floats(1.0e9, 2.0e12),
    P_min=st.none() | st.floats(0.0, 2.0e10),
)
def test_check_range_stops_exactly_outside_the_range(valid_from, valid_to, P_max, P_min):
    """A mantle stops when it is deeper than the end, or starts above a first row it needs."""
    limits = {'set': 'X', 'valid_from': valid_from, 'valid_to': valid_to, 'reason': 'r'}
    message = _stop(mg.check_range, limits, P_max, P_min)
    assert ('are valid to' in message) == (P_max > valid_to)
    late_start = P_min is not None and P_min < valid_from
    assert (message != '') == (P_max > valid_to or late_start)


def test_the_messages_give_the_range_the_reason_and_the_mantle_pressure():
    """The error names the set, the pressures in GPa, and what to do about a late first row."""
    limits = {'set': 'X', 'valid_from': 6.5e9, 'valid_to': 397.0e9, 'reason': 'table edge'}
    assert _stop(mg.check_range, limits, 400.0e9) == (
        "melting curves 'X' are valid to 397 GPa (table edge); the mantle reaches 400 GPa"
    )
    shallow = _stop(mg.check_range, limits, 100.0e9, 1.0e5)
    assert 'start at 6.5 GPa, but the mantle starts at 0.0001 GPa' in shallow
    assert shallow.endswith('Add a first row at 0 GPa')


@pytest.mark.parametrize('record, limit', [('r15728072', 397.0), ('my_folder', 474.0)])
def test_the_limit_of_a_served_file_belongs_to_its_record(tmp_path, record, limit):
    """The stored limit applies to the files of that record; another folder has its own faults."""
    folder = tmp_path / record
    folder.mkdir()
    paths = _grid_pair(folder, cross_gpa=475.0)
    assert _stop(mg.check_files, 'X', paths, limit * GPA) == ''
    assert f'valid to {limit:.0f} GPa' in _stop(mg.check_files, 'X', paths, (limit + 1.0) * GPA)


def _write_mesh(folder: Path, P) -> None:
    (folder / 'data').mkdir(exist_ok=True)
    mesh = np.zeros((len(P), 2))
    mesh[:, 1] = P
    np.savetxt(folder / 'data' / 'zalmoxis_output.dat', mesh)


@pytest.mark.parametrize(
    'row, stored, mesh, expected',
    [
        ({'P_cmb': 140.0e9}, None, None, (140.0e9, 0.0)),
        ({}, 380.0e9, None, (380.0e9, 0.0)),
        ({'P_cmb': 265.0e9}, 248.0e9, None, (248.0e9, 0.0)),
        ({'P_cmb': 0.0}, None, [135.0e9, 60.0e9, 2.0e5], (135.0e9, 2.0e5)),
        ({'P_cmb': 140.0e9}, None, [135.0e9, 2.0e5, 0.0], (140.0e9, 2.0e5)),
    ],
    ids=['row', 'solver', 'solver_before_row', 'mesh', 'row_and_padded_mesh'],
)
def test_mantle_pressures_take_the_deepest_and_the_shallowest_value(
    tmp_path, row, stored, mesh, expected
):
    """The solver's own pressure counts first, then the deeper of the row and the mesh; padding
    at 0 Pa is not the mantle top."""
    if mesh is not None:
        _write_mesh(tmp_path, mesh)
    dirs = {'output': str(tmp_path), 'mantle_pressure_max': stored}
    P_max, P_min = mg.mantle_pressures(row, dirs)
    assert P_max == pytest.approx(expected[0], rel=1e-12)
    assert P_min == pytest.approx(expected[1], rel=1e-12)


@pytest.mark.parametrize(
    'P_cmb, mesh',
    [
        (np.nan, None),
        (np.inf, None),
        (-1.0e9, None),
        (None, None),
        (0.0, [0.0, 0.0]),
        (140.0e9, [135.0e9, np.nan]),
    ],
)
def test_mantle_pressures_refuse_a_mantle_without_a_finite_positive_pressure(
    tmp_path, P_cmb, mesh
):
    """A value that would pass every comparison raises instead, from the row and from the mesh."""
    if mesh is not None:
        _write_mesh(tmp_path, mesh)
    with pytest.raises(ValueError, match='finite and above 0') as exc:
        mg.mantle_pressures({'P_cmb': P_cmb}, {'output': str(tmp_path)})
    assert not isinstance(exc.value, mg.MeltingCurveRangeError)


@pytest.mark.parametrize(
    'fields, reads',
    [
        ({}, True),
        ({'energetics': 'spider'}, True),
        ({'energetics': 'boundary'}, False),
        ({'const_properties': True}, False),
        ({'module': 'zalmoxis'}, True),
        ({'module': 'zalmoxis', 'mantle': 'PALEOS:MgSiO3'}, False),
        ({'module': 'dummy', 'mantle': 'PALEOS:MgSiO3'}, False),
        ({'module': 'spider', 'mantle': 'PALEOS:MgSiO3'}, True),
    ],
    ids=lambda v: '-'.join(f'{x}' for x in v.values()) if isinstance(v, dict) else None,
)
def test_only_a_run_that_reads_the_entropy_curves_uses_their_range(
    tmp_path, caplog, fields, reads
):
    """Only a P-S solver without a PALEOS table set reads the curves of melting_dir, so only it
    warns on resume when their range is missing."""
    config = _run_config(**fields)
    assert mg.reads_entropy_curves(config) is reads
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.melting_guard'):
        mg.warn_resumed_limits(config, str(tmp_path))
    assert len(caplog.records) == int(reads)


@pytest.mark.physics_invariant
def test_the_derivation_ends_the_range_at_the_edge_of_the_eos_table(tmp_path):
    """The range ends before a row at the T ceiling, or on it within round-off."""
    _write_eos_tables(tmp_path)
    P = np.linspace(0.0, 900.0, 10)
    ceiling = _table_T(P * GPA, S_MAX)
    cases = {
        'above': (np.where(P >= 600.0, ceiling + 10.0, ceiling - 500.0), 500.0, 4),
        'on': (np.where(P >= 700.0, ceiling * (1.0 - 1e-12), ceiling - 500.0), 600.0, 0),
    }
    for case, (T, valid_to, clipped) in cases.items():
        pt = _write_pt(tmp_path / 'c.dat', P * GPA, T)
        summary = wrapper._derive_ps_melting_curve(
            str(pt), str(tmp_path / 'temperature_melt.dat'), str(tmp_path / 'o.dat'), label=case
        )
        assert summary['P_valid_to'] == pytest.approx(valid_to * GPA, rel=1e-12), case
        assert summary['n_clipped_above'] == clipped, case


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'P, valid_gpa, clipped',
    [([0.0, 149.0, 900.0], 0.0, 1), ([0.0, 500.0, 1010.0, 1100.0], 500.0, 0)],
    ids=['ceiling_between_the_table_pressures', 'past_the_last_table_pressure'],
)
def test_the_range_ends_at_the_table_edge_between_and_past_its_pressures(
    tmp_path, P, valid_gpa, clipped
):
    """The ceiling is that of the row pressure, not of the nearest table pressure (their
    difference is 49 K here), and no row past the last table pressure counts."""
    _write_eos_tables(tmp_path)
    P = np.array(P) * GPA
    T = _table_T(P, S_MAX) + np.where(P == 149.0 * GPA, 20.0, -500.0)
    pt = _write_pt(tmp_path / 'c.dat', P, T)
    summary = wrapper._derive_ps_melting_curve(
        str(pt), str(tmp_path / 'temperature_melt.dat'), str(tmp_path / 'o.dat'), label='c'
    )
    assert summary['P_valid_to'] == pytest.approx(valid_gpa * GPA)
    assert summary['n_clipped_above'] == clipped


@pytest.mark.physics_invariant
def test_the_range_ends_where_the_entropies_of_the_two_curves_cross(tmp_path):
    """The melt table is 400 K hotter than the solid table at 1 entropy here, so a liquidus less
    than 400 K above the solidus gets the lower entropy, although its temperature is higher."""
    P_eos, S_eos = np.linspace(0.0, 1.0e12, 11), np.linspace(100.0, S_MAX, 30)
    _write_synthetic_ps_phase_table(tmp_path / 'temperature_solid.dat', P_eos, S_eos, _table_T)
    _write_synthetic_ps_phase_table(
        tmp_path / 'temperature_melt.dat', P_eos, S_eos, lambda P, S: _table_T(P, S) + 400.0
    )
    P = np.array([0.0, 100.0, 200.0, 300.0])
    T_sol = 2000.0 + P
    sol, liq = _pair(tmp_path, P, T_sol, T_sol + [600.0, 600.0, 200.0, 600.0])
    wrapper._override_melting_curves_from_pt(str(tmp_path), str(sol), str(liq), name='X')
    limits = mg.read_limits(str(tmp_path))
    assert limits['valid_to'] == pytest.approx(100.0 * GPA)
    assert limits['reason'] == 'the solidus entropy lies above the liquidus entropy'


def test_a_refused_file_leaves_the_derived_curves_as_they_are(tmp_path):
    """A faulty liquidus stops the derivation before it writes a new solidus."""
    _write_eos_tables(tmp_path)
    P = [0.0, 100.0, 200.0]
    paths = _pair(tmp_path, P, [2000.0, 2100.0, 2200.0], [2500.0, 2600.0, 2700.0])
    args = str(tmp_path), *map(str, paths)
    wrapper._override_melting_curves_from_pt(*args, name='X')
    names = ('solidus_P-S.dat', 'liquidus_P-S.dat', mg.LIMITS_FILE)
    before = [(tmp_path / f).read_text() for f in names]
    _pair(tmp_path, P, [1900.0, 2000.0, 2100.0], [2500.0, np.nan, 2700.0])
    with pytest.raises(ValueError, match='liquidus.dat'):
        wrapper._override_melting_curves_from_pt(*args, name='X')
    assert [(tmp_path / f).read_text() for f in names] == before


@pytest.mark.physics_invariant
def test_a_descending_file_gives_the_curve_of_the_sorted_file(tmp_path):
    """The derived entropy table does not depend on the row order of the P-T file."""
    _write_eos_tables(tmp_path)
    P = np.linspace(0.0, 900.0, 10) * GPA
    T = _table_T(P, S_MAX) - np.linspace(4000.0, -300.0, 10)
    rows = []
    for step in (1, -1):
        pt = _write_pt(tmp_path / 'c.dat', P[::step], T[::step])
        out = tmp_path / f'o{step}.dat'
        wrapper._derive_ps_melting_curve(
            str(pt), str(tmp_path / 'temperature_melt.dat'), str(out), label='c'
        )
        rows.append(np.loadtxt(out))
    np.testing.assert_array_equal(rows[0], rows[1])
    assert np.all(np.diff(rows[0][:, 0]) > 0.0)


@pytest.mark.parametrize('first_gpa, warns', [(0.0, 0), (1.0e-4, 0), (1.0, 1)])
def test_the_derivation_stores_the_range_and_warns_about_a_late_first_row(
    tmp_path, caplog, first_gpa, warns
):
    """The lowest limit of the pair is stored; a first row below the surface gives 1 warning."""
    _write_eos_tables(tmp_path)
    P = np.array([first_gpa, 100.0, 500.0, 800.0])
    ceiling = _table_T(P * GPA, S_MAX)
    T_liq = np.array([3000.0, 4000.0, 5000.0, ceiling[-1] + 1.0])
    sol, liq = _pair(tmp_path, P, T_liq - 500.0, T_liq)
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.wrapper'):
        wrapper._override_melting_curves_from_pt(
            str(tmp_path), str(sol), str(liq), name='my_set'
        )
    assert mg.read_limits(str(tmp_path)) == {
        'set': 'my_set',
        'valid_from': pytest.approx(first_gpa * GPA),
        'valid_to': pytest.approx(500.0 * GPA),
        'reason': 'the liquidus reaches the edge of its EOS table',
    }
    messages = [r.getMessage() for r in caplog.records]
    assert sum("'my_set' start at" in m for m in messages) == warns


@pytest.mark.parametrize('stop', [True, False])
def test_solve_structure_checks_the_solved_structure(tmp_path, monkeypatch, stop):
    """The check reads the pressures of the new structure, not those of the row before it."""
    monkeypatch.setattr(
        wrapper,
        'determine_interior_radius_with_dummy',
        lambda dirs, config, hf_all, hf_row, *a, **k: hf_row.update(P_cmb=431.0 * GPA),
    )
    config = _run_config('dummy')
    config.planet = SimpleNamespace(mass_tot=1.0)
    limits = {'set': 'my_set', 'valid_from': 0.0, 'reason': 'r'}
    mg.write_limits(str(tmp_path), limits | {'valid_to': (430.0 if stop else 432.0) * GPA})
    dirs = {'output': str(tmp_path), 'spider_eos_dir': str(tmp_path)}
    hf_row = {'P_cmb': 100.0 * GPA}
    message = _stop(wrapper.solve_structure, dirs, config, None, hf_row, str(tmp_path))
    assert hf_row['P_cmb'] == pytest.approx(431.0 * GPA)
    assert ('reaches 431 GPa' in message) == stop, message


def test_equilibration_checks_its_last_structure(monkeypatch):
    """The Zalmoxis equilibration ends with 1 check, on the P_cmb of its last solve."""
    from tests.interior_energetics.test_wrapper_adiabat_ic import (
        _equilibrate_config,
        _good_adiabat,
        _linear_hf_row,
        _patch_equilibrate_io,
    )

    seen, solves = [], []
    monkeypatch.setattr(wrapper, 'check_structure', lambda d, row, c: seen.append(row['P_cmb']))

    def fake_solver(cfg, outdir, row, num_spider_nodes=0, temperature_function=None, **kw):
        solves.append(1)
        row.update(R_int=1.27e7 if len(solves) % 2 else 1.28e7, P_surf=1.0e5)
        row.update(M_int=row['M_int_target'], P_cmb=(400.0 + len(solves)) * GPA)
        return 6.0e6, None

    prof = _good_adiabat()
    tp = (lambda r, P: float(np.interp(P, prof['P'], prof['T'])), prof['P'], prof['T'])
    with (
        patch.object(wrapper, '_build_superliquidus_adiabat_tp', return_value=tp),
        patch('proteus.interior_struct.zalmoxis.zalmoxis_solver', side_effect=fake_solver),
        _patch_equilibrate_io(),
    ):
        config = _equilibrate_config(max_iter=3, tol=1e-9)
        wrapper.equilibrate_initial_state({'output': '/o'}, config, _linear_hf_row(), '/o')
    assert len(solves) == 3
    assert seen == [pytest.approx(403.0 * GPA)]


@pytest.mark.usefixtures('_no_core_table')
def test_a_structure_update_checks_the_new_structure(tmp_path):
    """The range error of a re-solve ends the run; it is not kept as a failed re-solve."""
    from tests.interior_energetics.test_wrapper import (
        _mock_config,
        _mock_dirs,
        _mock_interior_o,
    )

    error = mg.MeltingCurveRangeError('beyond')
    row = {'Time': 1100.0, 'T_magma': 3000.0, 'Phi_global': 0.8}
    row |= {'R_int': 6.371e6, 'gravity': 9.81, 'M_int': 5.972e24, 'struct_ref_time': 0.0}
    row |= {'struct_ref_T_magma': 3000.0, 'struct_ref_Phi': 0.8}
    interior = _mock_interior_o()
    with (
        patch.object(wrapper, 'check_structure', side_effect=error, autospec=True),
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, str(tmp_path / 'mesh.dat')),
        ),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
        patch('proteus.interior_energetics.spider.blend_mesh_files', return_value=0.0),
        pytest.raises(mg.MeltingCurveRangeError, match='beyond'),
    ):
        config = _mock_config()
        wrapper.update_structure_from_interior(_mock_dirs(), config, row, interior, True)
    assert interior.structure_stale is False


@pytest.mark.parametrize(
    'solver, expected',
    [(None, 380.0e9), (SimpleNamespace(_P_basic_flat=np.array([391.0e9, 2.0e5])), 391.0e9)],
    ids=['spider', 'aragog'],
)
def test_the_spider_structure_stores_its_deepest_pressure(monkeypatch, solver, expected):
    """SPIDER gives its levels; Aragog gives its basic nodes, which reach the core."""
    for name in ('calculate_core_mass', 'update_gravity', 'update_planet_mass', 'run_interior'):
        monkeypatch.setattr(wrapper, name, lambda *a, **k: None)
    monkeypatch.setattr(wrapper, 'calc_target_elemental_inventories', lambda *a: None)
    monkeypatch.setattr(wrapper, 'get_nlevb', lambda config: 10)
    interior = SimpleNamespace(pres=np.linspace(1.0e5, 380.0e9, 10), aragog_solver=solver)
    monkeypatch.setattr(wrapper, 'Interior_t', lambda *a, **k: interior)
    root = SimpleNamespace(converged=True, root=6.4e6)
    monkeypatch.setattr(wrapper.optimise, 'root_scalar', lambda f, **k: root)
    config = _run_config(energetics='dummy')
    config.interior_struct.eos_dir = None
    deepest = []
    for override in (6.4e6, None):
        config.planet = SimpleNamespace(R_int_override=override, mass_tot=1.0)
        dirs = {}
        wrapper.determine_interior_radius(dirs, config, None, {'M_planet': 6.0e24}, '/o')
        deepest.append(dirs.get('mantle_pressure_max'))
    assert deepest[0] == pytest.approx(expected, rel=1e-12), 'R_int_override'
    assert deepest[1] == pytest.approx(expected, rel=1e-12), 'secant'


@pytest.mark.parametrize(
    'melting_dir, eos, first_gpa, top_gpa, deep_gpa, match',
    [
        ('set', 'WolfBower2018:MgSiO3', 0.0, 0.0, 396.0, None),
        ('set', 'WolfBower2018:MgSiO3', 0.0, 0.0, 398.0, 'valid to 397 GPa'),
        (None, 'WolfBower2018:MgSiO3', 0.0, 0.0, 398.0, "'Wolf_Bower+2018' are valid to 397"),
        ('set', 'WolfBower2018:MgSiO3', 10.0, 5.0, 90.0, None),
        ('set', 'PALEOS-2phase:MgSiO3', 10.0, 5.0, 90.0, 'mantle starts at 5 GPa'),
        ('set', 'PALEOS-2phase:MgSiO3-highres', 10.0, 11.0, 90.0, None),
        ('set', 'PALEOS:MgSiO3', 10.0, 5.0, 900.0, None),
    ],
    ids=['inside', 'deep', 'default_set', 'held', 'no_gradient', '2phase_inside', 'zalmoxis'],
)
def test_the_melt_model_checks_its_mesh(
    tmp_path, monkeypatch, melting_dir, eos, first_gpa, top_gpa, deep_gpa, match
):
    """The boundary module stops past the limit of the file, and above the first row only for a
    2-phase EOS, whose gradient has no value there. A Zalmoxis structure reads no file."""
    from proteus.utils import data as data_mod

    folder = tmp_path / 'r15728072'
    folder.mkdir()
    P = np.linspace(first_gpa, 999.0, 1000)
    paths = _pair(folder, P, 1500.0 + P, 2000.0 + P)
    monkeypatch.setattr(data_mod, 'resolve_melting_curve_files', lambda name, data_root: paths)
    pressure = np.linspace(deep_gpa, top_gpa, 5) * GPA
    monkeypatch.setattr(
        adiabat, 'read_mantle_mesh', lambda *a: SimpleNamespace(pressure=pressure)
    )
    monkeypatch.setattr(adiabat, 'load_melting_curves', lambda config: (np.asarray, np.asarray))
    monkeypatch.setattr(adiabat, 'zalmoxis_nabla_ad', lambda *a: None)
    module = 'zalmoxis' if eos == 'PALEOS:MgSiO3' else 'dummy'
    config = _run_config(module, eos, energetics='boundary', melting_dir=melting_dir)
    message = _stop(adiabat.AdiabatMeltModel, config, str(tmp_path), {}, None)
    assert (message == '') == (match is None), message
    assert (match or '') in message


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mantle', ['WolfBower2018:MgSiO3', 'RTPress100TPa:MgSiO3'])
@pytest.mark.parametrize(
    'pad_pa, deep_gpa, match',
    [
        (0.0, 140.0, None),
        (5.0e4, 140.0, 'first row at 0 GPa'),
        (0.0, 401.0, 'reaches 401 GPa'),
    ],
)
def test_the_mesh_of_zalmoxis_stays_in_the_range_of_its_files(
    tmp_path, monkeypatch, pad_pa, deep_gpa, match, mantle
):
    """Mesh nodes at P = 0 past a surface stop are padding: a set from 1 bar passes under a
    1 bar surface. A real node at 0.5 bar, where the set has no value, stops the run, and so
    does a node below the last row."""
    from proteus.utils import data as data_mod

    P = np.linspace(1.0e5, 400.0 * GPA, 50)
    pair = [
        _write_pt(tmp_path / f'{k}.dat', P, 1500.0 + d + P / GPA)
        for k, d in (('s', 0), ('l', 300))
    ]
    monkeypatch.setattr(data_mod, 'resolve_melting_curve_files', lambda name, **k: pair)
    _write_mesh(tmp_path, [deep_gpa * GPA, 50.0 * GPA, 1.0e5, pad_pa, pad_pa])
    args = {'output': str(tmp_path)}, {'P_cmb': 140.0 * GPA}, _run_config('zalmoxis', mantle)
    message = _stop(mg.check_structure, *args)
    assert (message == '') == (match is None), message
    assert (match or '') in message


@pytest.mark.physics_invariant
@pytest.mark.parametrize('P_aragog, stops', [(398.0, True), (300.0, False)])
def test_aragog_on_the_dummy_structure_is_checked_at_its_own_pressure(
    tmp_path, P_aragog, stops
):
    """The dummy structure gives Aragog no mesh, so Aragog integrates another pressure than the
    P_cmb of the row. Only the pressure of Aragog decides, before its first solve."""
    from tests.interior_energetics.test_wrapper import _make_run_interior_config

    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    config.interior_struct = _run_config('dummy').interior_struct
    config.interior_energetics.const_properties = False
    limits = {'set': 'my_set', 'valid_from': 0.0, 'valid_to': 397.0 * GPA, 'reason': 'r'}
    mg.write_limits(str(tmp_path), limits)
    dirs = {'output': str(tmp_path), 'spider_eos_dir': str(tmp_path)}
    interior = SimpleNamespace(
        aragog_fail_count=0,
        aragog_solver=SimpleNamespace(_P_basic_flat=np.array([P_aragog, 0.0]) * GPA),
    )
    runner = MagicMock()
    runner.run_solver.side_effect = KeyError('solve')
    row = {'P_cmb': (700.0 - P_aragog) * GPA}
    expected = mg.MeltingCurveRangeError if stops else KeyError
    with (
        patch('proteus.interior_energetics.aragog.AragogRunner', return_value=runner),
        patch.object(wrapper, 'lid_flux_provider', return_value=None),
        pytest.raises(expected, match='reaches 398 GPa' if stops else 'solve'),
    ):
        wrapper.run_interior(dirs, config, None, row, interior)
    assert runner.run_solver.called != stops
    assert dirs['mantle_pressure_max'] == pytest.approx(P_aragog * GPA)


def test_a_structure_without_zalmoxis_does_not_read_its_mantle_mixture(tmp_path):
    """A mixture of 2 MgSiO3 tables is refused for Zalmoxis; another structure ignores it."""
    mixture = 'WolfBower2018:MgSiO3:0.5+RTPress100TPa:MgSiO3:0.5'
    args = {'output': str(tmp_path)}, {'P_cmb': 140.0 * GPA}
    with pytest.raises(ValueError, match='MgSiO3'):
        mg.check_structure(*args, _run_config('zalmoxis', mixture, energetics='boundary'))
    assert (
        _stop(mg.check_structure, *args, _run_config('dummy', mixture, energetics='dummy'))
        == ''
    )


@pytest.mark.parametrize('const_properties', [True, False])
def test_a_run_with_constant_properties_reads_no_limits(tmp_path, const_properties):
    """A set valid to 474 GPa stops a mantle that reaches 480 GPa, unless the solver uses
    constant properties and reads no melting curves."""
    _write_eos_tables(tmp_path)
    sol, liq = _grid_pair(tmp_path, cross_gpa=475.0)
    wrapper._override_melting_curves_from_pt(str(tmp_path), str(sol), str(liq), name='my_set')
    dirs = {'output': str(tmp_path), 'spider_eos_dir': str(tmp_path)}
    args = dirs, {'P_cmb': 480.0 * GPA}, _run_config(const_properties=const_properties)
    message = _stop(mg.check_structure, *args)
    assert (message == '') == const_properties, message
    assert ('valid to 474 GPa' in message) != const_properties
