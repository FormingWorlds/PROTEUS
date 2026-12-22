"""Tests of proteus.interior_energetics.melting_guard and its calls in wrapper.py and adiabat.py.

Invariants checked: a run stops when the mantle reaches a pressure at which its melting-curve
set is not valid (solidus above liquidus, a row above the temperature ceiling of the EOS table,
or beyond the file limit of a served set); a mantle inside the valid range passes; the valid
range ends at the last row before the first faulty row.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from proteus.interior_energetics import melting_guard as mg
from tests.interior_energetics.test_wrapper_melting_derive import (
    _write_synthetic_ps_phase_table,
)

hypothesis = pytest.importorskip('hypothesis')
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

GPA = 1.0e9


def _write_eos_table(path: Path) -> Path:
    """Write a P-S table with T = 300 K + 1e-9 K/Pa * P + 2 K kg/J * S, to 3000 J/kg/K and 1 TPa."""
    _write_synthetic_ps_phase_table(
        path,
        np.linspace(0.0, 1.0e12, 11),
        np.linspace(100.0, 3000.0, 30),
        lambda p, s: 300.0 + 1.0e-9 * p + 2.0 * s,
    )
    return path


def _write_pt(path: Path, P: np.ndarray, T: np.ndarray) -> Path:
    np.savetxt(path, np.column_stack([P, T]), fmt='%.18e', header='Pressure_Pa Temperature_K')
    return path


def _config(module: str, melting_dir, mantle_eos: str = 'PALEOS:MgSiO3'):
    from types import SimpleNamespace

    zal = SimpleNamespace(mantle_eos=mantle_eos)
    return SimpleNamespace(
        interior_struct=SimpleNamespace(module=module, melting_dir=melting_dir, zalmoxis=zal)
    )


def _grid_pair(tmp_path: Path, cross_gpa: float | None = None, offset: float = 600.0):
    """Solidus and liquidus on rows 0 to 999 GPa; the solidus jumps above the liquidus at cross_gpa."""
    P = np.arange(0.0, 1000.0) * GPA
    T_liq = 2000.0 + 8.0 * P / GPA
    T_sol = T_liq - offset
    if cross_gpa is not None:
        T_sol = np.where(P >= cross_gpa * GPA, T_liq + 50.0, T_sol)
    return _write_pt(tmp_path / 'solidus.dat', P, T_sol), _write_pt(
        tmp_path / 'liquidus.dat', P, T_liq
    )


def test_valid_to_is_last_row_before_first_fault():
    """The valid range ends at the row before the first faulty row, not at the faulty row."""
    P = np.array([0.0, 1.0, 2.0, 3.0]) * GPA
    assert mg.valid_to(P, np.array([False, False, True, False])) == (1.0 * GPA, 2.0 * GPA)
    assert mg.valid_to(P, np.zeros(4, dtype=bool)) == (None, None)
    assert mg.valid_to(P, np.array([True, False, False, False])) == (None, 0.0)


@pytest.mark.parametrize(
    'P, T',
    [
        ([1.0e9], [2000.0]),
        ([1.0e9, 2.0e9], [2000.0, np.nan]),
        ([np.nan, 1.0e9], [2000.0, 2100.0]),
    ],
    ids=[
        'single_row',
        'nan_temperature',
        'nan_pressure',
    ],
)
def test_read_pt_curve_refuses_invalid_files(tmp_path, P, T):
    """A curve file that cannot define T(P) raises ValueError naming the file."""
    path = _write_pt(tmp_path / 'curve.dat', np.array(P), np.array(T))
    with pytest.raises(ValueError, match='curve.dat') as exc:
        mg.read_pt_curve(path)
    assert not isinstance(exc.value, mg.MeltingCurveRangeError)


@settings(max_examples=40, deadline=None)
@given(
    n=st.integers(min_value=2, max_value=30),
    bad=st.sampled_from([np.nan, np.inf, -np.inf]),
    data=st.data(),
)
def test_read_pt_curve_refuses_a_bad_temperature_anywhere(tmp_path_factory, n, bad, data):
    """A non-finite temperature at any row raises; it never passes silently."""
    i = data.draw(st.integers(min_value=0, max_value=n - 1))
    P = np.linspace(0.0, 500.0, n) * GPA
    T = 2000.0 + 5.0 * P / GPA
    T[i] = bad
    path = _write_pt(tmp_path_factory.mktemp('c') / 'curve.dat', P, T)
    with pytest.raises(ValueError, match='curve.dat') as exc:
        mg.read_pt_curve(path)
    assert 'finite' in str(exc.value)


def test_order_limit_swapped_pair_fails_from_first_row(tmp_path):
    """A solidus 600 K above the liquidus (a swapped Monteux+600 pair) has no valid pressure."""
    sol, liq = _grid_pair(tmp_path, offset=-600.0)
    lim = mg.order_limit('Monteux+600', sol, liq)
    assert lim['valid_to'] is None
    assert lim['fault_at'] == 0.0
    assert lim['set'] == 'Monteux+600'


@pytest.mark.physics_invariant
def test_order_limit_ends_before_the_crossing(tmp_path):
    """A solidus that crosses the liquidus at 475 GPa is valid to 474 GPa (the Wolf_Bower+2018 case)."""
    sol, liq = _grid_pair(tmp_path, cross_gpa=475.0)
    lim = mg.order_limit('Wolf_Bower+2018', sol, liq)
    assert lim['valid_to'] == pytest.approx(474.0 * GPA, rel=1e-12)
    assert lim['fault_at'] == pytest.approx(475.0 * GPA, rel=1e-12)


def test_order_limit_accepts_equal_curves(tmp_path):
    """Equal solidus and liquidus (mushy_zone_factor 1.0) are legal: no limit."""
    sol, liq = _grid_pair(tmp_path, offset=0.0)
    assert mg.order_limit('equal', sol, liq) is None
    assert mg.order_limit('equal', liq, liq) is None


def _no_stop(check, *args):
    """Fail the test, not error it, when a check stops a mantle that it must pass."""
    try:
        check(*args)
    except mg.MeltingCurveRangeError as exc:
        pytest.fail(f'stopped a mantle inside the valid range: {exc}')


def test_check_limits_passes_at_and_raises_above_the_valid_pressure():
    """The guard passes a mantle at the valid pressure and stops one 0.1 GPa beyond it."""
    limits = [mg.make_limit('Wolf_Bower+2018', 'file limit', 397.0 * GPA, 398.0 * GPA)]
    _no_stop(mg.check_limits, limits, 397.0 * GPA)
    with pytest.raises(
        mg.MeltingCurveRangeError,
        match=r"'Wolf_Bower\+2018' are valid to 397 GPa \(file limit\); the mantle reaches 397.1 GPa",
    ) as exc:
        mg.check_limits(limits, 397.1 * GPA)
    assert isinstance(exc.value, ValueError)


def test_check_limits_without_a_valid_row_stops_any_mantle():
    """A set that fails from its first row stops a mantle at any pressure."""
    limits = [mg.make_limit('Monteux+600', mg.ORDER_CHECK, None, 0.0)]
    with pytest.raises(
        mg.MeltingCurveRangeError, match='solidus above liquidus from 0 GPa;'
    ) as exc:
        mg.check_limits(limits, 1.0e5)
    assert "'Monteux+600'" in str(exc.value)


def test_a_set_without_a_valid_row_stops_only_a_mantle_that_reaches_its_fault():
    """Rows above the fault lie in the file start (held, warned); only the fault stops."""
    limits = [mg.make_limit('X', mg.TABLE_EDGE_LIQUIDUS, None, 300.0 * GPA)]
    _no_stop(mg.check_limits, limits, 299.0 * GPA)
    with pytest.raises(
        mg.MeltingCurveRangeError, match='range from 300 GPa; the mantle reaches 300 GPa'
    ) as exc:
        mg.check_limits(limits, 300.0 * GPA)
    assert str(exc.value).startswith("melting curves 'X' fail the table edge")


@settings(max_examples=30, deadline=None)
@given(
    P_cmb=st.one_of(
        st.sampled_from([np.nan, np.inf, -np.inf, 0.0, True, False]),
        st.floats(max_value=0.0, allow_nan=False),
    )
)
def test_mantle_pressure_max_refuses_invalid_pressures(tmp_path_factory, P_cmb):
    """A highest mantle pressure that is not finite and positive raises; the guard never skips."""
    outdir = tmp_path_factory.mktemp('out')
    with pytest.raises(ValueError, match='mantle pressure') as exc:
        mg.mantle_pressure_max({'P_cmb': P_cmb}, str(outdir))
    assert not isinstance(exc.value, mg.MeltingCurveRangeError)


def test_mantle_pressure_max_reads_the_mesh_when_p_cmb_is_unset(tmp_path):
    """The dummy structure leaves P_cmb at 0; the mesh file gives the pressure at the base."""
    (tmp_path / 'data').mkdir()
    mesh = np.column_stack(
        [np.linspace(3.4e6, 6.4e6, 5), np.linspace(137.8e9, 1.0e5, 5), np.ones((5, 3))]
    )
    np.savetxt(tmp_path / 'data' / 'zalmoxis_output.dat', mesh)
    assert mg.mantle_pressure_max({'P_cmb': 0.0}, str(tmp_path)) == pytest.approx(
        137.8e9, rel=1e-12
    )
    assert mg.mantle_pressure_max({'P_cmb': 140.0e9}, str(tmp_path)) == pytest.approx(
        140.0e9, rel=1e-12
    )


def test_check_structure_stops_a_mantle_beyond_the_limit(tmp_path):
    """The structure check reads the stored limits and stops at P_cmb 431.2 GPa for a 397 GPa set."""
    dirs = {
        'output': str(tmp_path),
        'melting_curve_limits': [
            mg.make_limit('Wolf_Bower+2018', 'table edge, liquidus', 397.0 * GPA, 398.0 * GPA)
        ],
    }
    cfg = _config('dummy', 'Wolf_Bower+2018')
    mg.check_structure(dirs, {'P_cmb': 200.0e9}, cfg)
    with pytest.raises(mg.MeltingCurveRangeError, match='431.2 GPa'):
        mg.check_structure(dirs, {'P_cmb': 431.2e9}, cfg)
    no_limits = {'output': str(tmp_path)}
    mg.check_structure(no_limits, {'P_cmb': 431.2e9}, cfg)
    assert no_limits['melting_curve_limits'] == []


def test_solve_structure_runs_the_guard_after_each_solve(tmp_path, monkeypatch):
    """solve_structure checks the stored limits once per solve, after the structure is known."""
    from proteus.interior_energetics import wrapper

    calls = []

    def fake_dummy(dirs, config, hf_all, hf_row, outdir, thermal_solve=True, mass=None):
        hf_row['P_cmb'] = 431.2e9
        return 'solved'

    monkeypatch.setattr(wrapper, 'determine_interior_radius_with_dummy', fake_dummy)
    monkeypatch.setattr(
        wrapper, 'check_structure', lambda dirs, hf_row, config: calls.append(hf_row['P_cmb'])
    )

    class _Cfg:
        class planet:
            mass_tot = 1.0

        class interior_struct:
            module = 'dummy'

    hf_row = {'P_cmb': 0.0}
    assert (
        wrapper.solve_structure({'output': str(tmp_path)}, _Cfg, None, hf_row, str(tmp_path))
        == 'solved'
    )
    assert calls == [431.2e9]


def test_derive_ps_melting_curve_reports_the_last_row_below_the_ceiling(tmp_path):
    """Rows above the EOS temperature ceiling set the table-edge limit; the written S is unchanged."""
    from proteus.interior_energetics.wrapper import _derive_ps_melting_curve

    path = _write_eos_table(tmp_path / 'temperature_melt.dat')
    P = np.linspace(0.0, 900.0, 10) * GPA
    ceiling = 300.0 + 1.0e-9 * P + 2.0 * 3000.0
    T = np.where(P >= 600.0 * GPA, ceiling + 10.0, ceiling - 500.0)
    pt = _write_pt(tmp_path / 'liquidus.dat', P, T)
    summary = _derive_ps_melting_curve(
        str(pt), str(path), str(tmp_path / 'out.dat'), label='liq'
    )
    assert summary['n_clipped_above'] == 4
    assert summary['P_valid_to'] == pytest.approx(500.0 * GPA, rel=1e-12)
    assert summary['P_fault'] == pytest.approx(600.0 * GPA, rel=1e-12)


def test_override_returns_the_order_and_table_edge_limits(tmp_path):
    """The P-S derivation returns 1 limit per faulty check, each named by the set."""
    from proteus.interior_energetics.wrapper import _override_melting_curves_from_pt

    for name in ('temperature_melt.dat', 'temperature_solid.dat'):
        _write_eos_table(tmp_path / name)
    sol, liq = _grid_pair(tmp_path, cross_gpa=475.0, offset=600.0)
    limits = _override_melting_curves_from_pt(
        str(tmp_path), str(sol), str(liq), name='Wolf_Bower+2018'
    )
    checks = {lim['check']: lim for lim in limits}
    assert checks[mg.ORDER_CHECK]['valid_to'] == pytest.approx(474.0 * GPA, rel=1e-12)
    assert checks[mg.FILE_END]['valid_to'] == pytest.approx(999.0 * GPA, rel=1e-12)
    assert [st[1] for st in checks[mg.FILE_START]['starts']] == [0.0, 0.0]
    assert mg.read_limits(str(tmp_path), 'Wolf_Bower+2018') == limits
    edge = [lim for lim in limits if lim['check'].startswith('table edge')]
    assert edge and all(lim['set'] == 'Wolf_Bower+2018' for lim in edge)


def test_file_limit_belongs_to_its_record():
    """The stored Wolf_Bower+2018 limit holds for record r15728072 only; other sets have none."""
    root = Path('/data/interior/melting_curves')
    lim = mg.file_limit(
        'Wolf_Bower+2018', root / 'wolf_bower_2018' / 'r15728072' / 'solidus.dat'
    )
    assert lim['valid_to'] == pytest.approx(397.0 * GPA, rel=1e-12)
    assert lim['check'] == 'file limit'
    assert (
        mg.file_limit('Wolf_Bower+2018', root / 'wolf_bower_2018' / 'r99999999' / 'solidus.dat')
        is None
    )
    assert (
        mg.file_limit('Monteux-600', root / 'monteux_minus_600' / 'r15728138' / 'solidus.dat')
        is None
    )
    assert mg.file_limit('my_curves', Path('/local/my_curves/solidus.dat')) is None


@pytest.mark.parametrize(
    'top_gpa, stops',
    [(396.0, False), (397.0, False), (398.0, True)],
    ids=['below', 'at_limit', 'beyond'],
)
def test_temperature_path_stops_beyond_the_file_limit(tmp_path, top_gpa, stops):
    """The temperature path applies the 397 GPa file limit to the deepest mesh level."""
    pres = np.linspace(top_gpa, 0.0, 20) * GPA
    (tmp_path / 'r15728072').mkdir()
    paths = _grid_pair(tmp_path / 'r15728072')
    args = ('Wolf_Bower+2018', paths, pres, 2000.0 + 0.0 * pres, 2600.0 + 0.0 * pres)
    if stops:
        with pytest.raises(mg.MeltingCurveRangeError, match='file limit') as exc:
            mg.check_temperature_path(*args)
        assert f'the mantle reaches {top_gpa:.4g} GPa' in str(exc.value)
    else:
        _no_stop(mg.check_temperature_path, *args)


@pytest.mark.physics_invariant
def test_temperature_path_stops_where_the_solidus_passes_the_liquidus(tmp_path):
    """On the mesh, a solidus above the liquidus from 300 GPa stops the run at that level."""
    paths = _grid_pair(tmp_path)
    pres = np.linspace(400.0, 0.0, 41) * GPA
    tmp_liq = 2000.0 + 8.0 * pres / GPA
    tmp_sol = np.where(pres >= 300.0 * GPA, tmp_liq + 1.0, tmp_liq - 600.0)
    with pytest.raises(
        mg.MeltingCurveRangeError, match=r'valid to 290 GPa \(order check'
    ) as exc:
        mg.check_temperature_path('my_curves', paths, pres, tmp_sol, tmp_liq)
    assert 'the mantle reaches 400 GPa' in str(exc.value)
    mg.check_temperature_path('my_curves', paths, pres, tmp_liq - 600.0, tmp_liq)


def test_melt_model_runs_the_temperature_path_check(monkeypatch):
    """AdiabatMeltModel checks the curves it evaluated on the mesh before it is used."""
    from types import SimpleNamespace

    from proteus.interior_energetics import adiabat

    seen = {}
    pres = np.linspace(100.0, 0.0, 5) * GPA
    monkeypatch.setattr(adiabat, 'mesh_identity', lambda outdir: ('id',))
    monkeypatch.setattr(
        adiabat,
        'read_mantle_mesh',
        lambda config, outdir, hf_row: SimpleNamespace(pressure=pres),
    )
    monkeypatch.setattr(
        adiabat,
        'load_melting_curves',
        lambda config: (lambda p: 2000.0 + 0 * p, lambda p: 2600.0 + 0 * p),
    )
    monkeypatch.setattr(adiabat, 'zalmoxis_nabla_ad', lambda *a: None)
    monkeypatch.setattr(
        adiabat, 'guard_melting_curves', lambda config, p, s, l: seen.update(p=p, s=s, l=l)
    )
    adiabat.AdiabatMeltModel(SimpleNamespace(), 'out', {}, None)
    assert set(seen) == {'p', 's', 'l'}, 'the melt model did not call the guard'
    np.testing.assert_array_equal(seen['p'], pres)
    np.testing.assert_allclose(seen['l'] - seen['s'], 600.0)


def test_row_on_the_ceiling_rounded_down_is_at_the_table_edge(tmp_path):
    """A row 1e-11 below the ceiling is not clipped, but it sits at the edge and ends the range."""
    from proteus.interior_energetics.wrapper import _derive_ps_melting_curve

    path = _write_eos_table(tmp_path / 'temperature_melt.dat')
    P = np.linspace(0.0, 900.0, 10) * GPA
    ceiling = 300.0 + 1.0e-9 * P + 2.0 * 3000.0
    T = np.where(P >= 600.0 * GPA, ceiling * (1.0 - 1.0e-11), ceiling - 500.0)
    pt = _write_pt(tmp_path / 'liquidus.dat', P, T)
    summary = _derive_ps_melting_curve(str(pt), str(path), str(tmp_path / 'out.dat'), label='l')
    assert summary['n_clipped_above'] == 0
    assert summary['P_fault'] == pytest.approx(600.0 * GPA, rel=1e-12)


def test_repeated_pressure_rows_are_refused(tmp_path):
    """A step (2 rows at 1 pressure) stops the read: the order check would miss a crossing below it."""
    sol = _write_pt(
        tmp_path / 'solidus.dat',
        np.array([0.0, 10.0, 10.0, 20.0]) * GPA,
        np.array([1500.0, 1600.0, 1900.0, 2000.0]),
    )
    liq = _write_pt(
        tmp_path / 'liquidus.dat',
        np.array([0.0, 10.0, 20.0]) * GPA,
        np.array([1800.0, 1850.0, 2300.0]),
    )
    with pytest.raises(ValueError, match=r'solidus.dat: 2 rows at 10 GPa') as exc:
        mg.order_limit('step', sol, liq)
    assert not isinstance(exc.value, mg.MeltingCurveRangeError)


def test_negative_pressure_rows_are_refused(tmp_path):
    """A row below 0 Pa stops the read, at the start of a run as at a resume."""
    P = np.array([-1.0, 10.0, 20.0]) * GPA
    path = _write_pt(tmp_path / 'liquidus.dat', P, 2000.0 + 10.0 * P / GPA)
    with pytest.raises(
        ValueError, match=r'liquidus.dat: a pressure below 0 Pa \(-1 GPa\)'
    ) as exc:
        mg.read_pt_curve(path)
    assert not isinstance(exc.value, mg.MeltingCurveRangeError)


@settings(max_examples=40, deadline=None)
@given(
    P=st.lists(
        st.floats(min_value=-1.0e12, max_value=1.0e12, allow_nan=False), min_size=2, max_size=20
    )
)
def test_read_pt_curve_takes_distinct_pressures_at_or_above_0(tmp_path_factory, P):
    """A file reads if and only if its pressures are distinct and none lies below 0 Pa."""
    P = np.array(P)
    path = _write_pt(tmp_path_factory.mktemp('c') / 'curve.dat', P, 2000.0 + 0.0 * P)
    P_file = np.loadtxt(path)[:, 0]
    if np.unique(P_file).size == P_file.size and P_file.min() >= 0.0:
        assert np.array_equal(mg.read_pt_curve(path)[0], np.sort(P_file))
    else:
        with pytest.raises(ValueError, match='curve.dat'):
            mg.read_pt_curve(path)


def test_mantle_pressure_max_takes_the_profile_of_the_spider_structure(tmp_path):
    """The SPIDER structure leaves P_cmb at 0 and no mesh file; its interior profile gives the pressure."""
    assert mg.mantle_pressure_max({'P_cmb': 0.0}, str(tmp_path), 120.0e9) == pytest.approx(
        120.0e9
    )
    with pytest.raises(ValueError, match='finite and positive'):
        mg.mantle_pressure_max({'P_cmb': 0.0}, str(tmp_path))


def test_mantle_pressure_max_refuses_a_nan_in_the_mesh(tmp_path):
    """A NaN at any mesh level raises; max() would otherwise drop it and pass a smaller pressure."""
    (tmp_path / 'data').mkdir()
    mesh = np.column_stack([np.linspace(3.4e6, 6.4e6, 4), [1.0e11, np.nan, 5.0e10, 1.0e5]])
    np.savetxt(tmp_path / 'data' / 'zalmoxis_output.dat', mesh)
    with pytest.raises(ValueError, match='finite and positive'):
        mg.mantle_pressure_max({'P_cmb': 5.0e9}, str(tmp_path))
    with pytest.raises(ValueError, match='finite and positive'):
        mg.mantle_pressure_max({'P_cmb': 0.0}, str(tmp_path), np.nan)


def test_resumed_run_checks_the_limits_stored_next_to_the_ps_curves(tmp_path):
    """A resumed run has no limits in dirs; it reads them from the P-S folder and still stops."""
    limits = [
        mg.make_limit('Wolf_Bower+2018', mg.TABLE_EDGE_LIQUIDUS, 397.0 * GPA, 398.0 * GPA)
    ]
    mg.write_limits(str(tmp_path), limits)
    dirs = {'output': str(tmp_path), 'spider_eos_dir': str(tmp_path)}
    with pytest.raises(mg.MeltingCurveRangeError, match='valid to 397 GPa'):
        mg.check_structure(dirs, {'P_cmb': 431.2e9}, _config('zalmoxis', 'Wolf_Bower+2018'))
    assert dirs['melting_curve_limits'] == limits
    assert mg.read_limits(str(tmp_path / 'none'), 'Wolf_Bower+2018') is None


def test_zalmoxis_structure_with_a_tdep_mantle_checks_its_melting_dir(tmp_path, monkeypatch):
    """A Zalmoxis structure with a WolfBower2018 mantle reads melting_dir itself; its order is checked."""
    from proteus.utils import data as data_mod

    sol, liq = _grid_pair(tmp_path, cross_gpa=300.0)
    monkeypatch.setattr(
        data_mod, 'resolve_melting_curve_files', lambda name, data_root: (sol, liq)
    )
    tdep = _config('zalmoxis', 'my_curves', 'WolfBower2018:MgSiO3')
    limits = {lim['check']: lim['valid_to'] for lim in mg.structure_limits(tdep)}
    assert limits[mg.ORDER_CHECK] == pytest.approx(299.0 * GPA, rel=1e-12)
    assert limits[mg.FILE_END] == pytest.approx(999.0 * GPA, rel=1e-12)
    starts = [lim for lim in mg.structure_limits(tdep) if lim['check'] == mg.FILE_START]
    assert [[st[1] for st in lim['starts']] for lim in starts] == [[0.0, 0.0]]
    assert [lim.get('stop') for lim in starts] == [mg.STOP_STRUCTURE]
    assert mg.structure_limits(_config('zalmoxis', 'my_curves')) == []
    assert mg.structure_limits(_config('dummy', 'my_curves', 'WolfBower2018:MgSiO3')) == []
    with pytest.raises(mg.MeltingCurveRangeError, match='valid to 299 GPa'):
        mg.check_structure({'output': str(tmp_path)}, {'P_cmb': 350.0e9}, tdep)
    derived = {'output': str(tmp_path), 'melting_curve_limits': []}
    with pytest.raises(mg.MeltingCurveRangeError, match='valid to 299 GPa'):
        mg.check_structure(derived, {'P_cmb': 350.0e9}, tdep)


@pytest.mark.usefixtures('_no_core_table')
def test_update_structure_runs_the_guard_after_a_resolve(tmp_path, monkeypatch):
    """The Zalmoxis re-solve checks the new structure, and the guard error is not caught there."""
    from unittest.mock import patch

    from proteus.interior_energetics import wrapper
    from tests.interior_energetics.test_wrapper import (
        _mock_config,
        _mock_dirs,
        _mock_interior_o,
    )

    seen = []

    def stop(dirs, hf_row, config):
        seen.append(config)
        raise mg.MeltingCurveRangeError('beyond')

    monkeypatch.setattr(wrapper, 'check_structure', stop)
    config = _mock_config(update_interval=1000.0, update_min_interval=100.0)
    hf_row = {
        'Time': 1100.0,
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': 6.371e6,
        'gravity': 9.81,
        'M_int': 5.972e24,
    }
    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, str(tmp_path / 'mesh.dat')),
        ),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
        patch('proteus.interior_energetics.spider.blend_mesh_files', return_value=0.0),
        pytest.raises(mg.MeltingCurveRangeError, match='beyond'),
    ):
        wrapper.update_structure_from_interior(
            _mock_dirs(), config, hf_row, _mock_interior_o(), 0.0, 3000.0, 0.8
        )
    assert seen == [config]


def test_guard_melting_curves_skips_paleos_and_checks_a_served_set(tmp_path, monkeypatch):
    """The temperature path skips the PALEOS curves of a Zalmoxis structure and checks a served set."""
    from proteus.interior_energetics import adiabat
    from proteus.utils import data as data_mod

    (tmp_path / 'r15728072').mkdir()
    served = _grid_pair(tmp_path / 'r15728072')
    monkeypatch.setattr(data_mod, 'resolve_melting_curve_files', lambda name, data_root: served)
    pres = np.linspace(500.0, 0.0, 11) * GPA
    sol, liq = 2000.0 + 0.0 * pres, 2600.0 + 0.0 * pres
    adiabat.guard_melting_curves(_config('zalmoxis', 'Wolf_Bower+2018'), pres, sol, liq)
    with pytest.raises(mg.MeltingCurveRangeError, match='file limit') as exc:
        adiabat.guard_melting_curves(_config('dummy', 'Wolf_Bower+2018'), pres, sol, liq)
    assert 'the mantle reaches 500 GPa' in str(exc.value)
    adiabat.guard_melting_curves(_config('dummy', 'Wolf_Bower+2018'), pres * 0.5, sol, liq)


def test_file_end_is_the_lower_last_row_of_the_pair(tmp_path):
    """The pair is valid to the lower of its 2 last rows; the readers hold the last value beyond it."""
    P = np.linspace(0.0, 120.0, 13) * GPA
    sol = _write_pt(tmp_path / 'solidus.dat', P[:11], 1500.0 + 10.0 * P[:11] / GPA)
    liq = _write_pt(tmp_path / 'liquidus.dat', P, 2000.0 + 10.0 * P / GPA)
    lim = mg.range_limits('cut', sol, liq)[1]
    assert lim['check'] == mg.FILE_END
    assert lim['valid_to'] == pytest.approx(100.0 * GPA, rel=1e-12)
    assert lim['file'] == str(sol)
    with pytest.raises(
        mg.MeltingCurveRangeError, match=r'last row at 100 GPa in .*solidus.dat'
    ):
        mg.check_limits([lim], 135.0 * GPA)


@pytest.mark.parametrize(
    'top_gpa, stops', [(100.0, False), (135.0, True)], ids=['at_end', 'beyond']
)
def test_temperature_path_stops_beyond_the_file_end(tmp_path, top_gpa, stops):
    """A mesh deeper than the last row of the curve files stops the run, as no limit covers it."""
    P = np.linspace(0.0, 100.0, 11) * GPA
    paths = (
        _write_pt(tmp_path / 'solidus.dat', P, 1500.0 + 10.0 * P / GPA),
        _write_pt(tmp_path / 'liquidus.dat', P * 1.1, 2000.0 + 11.0 * P / GPA),
    )
    pres = np.linspace(top_gpa, 0.0, 20) * GPA
    args = ('cut', paths, pres, 1500.0 + 0.0 * pres, 2000.0 + 0.0 * pres)
    if stops:
        with pytest.raises(
            mg.MeltingCurveRangeError, match=r'valid to 100 GPa \(file end'
        ) as exc:
            mg.check_temperature_path(*args)
        assert str(paths[0]) in str(exc.value)
    else:
        _no_stop(mg.check_temperature_path, *args)


@pytest.fixture
def _fresh_warnings():
    """Clear the per-process record of mismatch warnings around a test."""
    mg._warned_records.clear()
    yield
    mg._warned_records.clear()


def test_read_pt_curve_reads_files_the_run_reads(tmp_path):
    """Descending rows and a 0 K row are read as load_melting_curve reads them: sorted by pressure."""
    P = np.array([30.0, 20.0, 10.0, 0.0]) * GPA
    path = _write_pt(tmp_path / 'desc.dat', P, np.array([1800.0, 1700.0, 1600.0, 0.0]))
    P_r, T_r = mg.read_pt_curve(path)
    np.testing.assert_allclose(P_r, P[::-1])
    np.testing.assert_allclose(T_r, [0.0, 1600.0, 1700.0, 1800.0])
    assert mg.range_limits('desc', path, path)[1]['valid_to'] == pytest.approx(30.0 * GPA)


@pytest.mark.physics_invariant
def test_order_check_finds_a_crossing_between_solidus_rows(tmp_path):
    """A liquidus dip between 2 solidus rows puts the solidus above the liquidus at 10 GPa."""
    sol = _write_pt(
        tmp_path / 's.dat',
        np.array([0.0, 20.0, 40.0]) * GPA,
        np.array([1500.0, 1700.0, 1900.0]),
    )
    P_l = np.array([0.0, 10.0, 20.0, 30.0, 40.0]) * GPA
    liq = _write_pt(tmp_path / 'l.dat', P_l, np.array([2000.0, 1550.0, 2200.0, 2300.0, 2400.0]))
    lim = mg.order_limit('dip', sol, liq)
    assert lim['fault_at'] == pytest.approx(10.0 * GPA)
    assert lim['valid_to'] == pytest.approx(0.0)


def test_valid_to_steps_back_past_a_repeated_pressure():
    """A fault on the second row of a repeated pressure ends the range at the row below that pressure."""
    P = np.array([0.0, 10.0, 10.0, 20.0]) * GPA
    assert mg.valid_to(P, np.array([False, False, True, False])) == (0.0, 10.0 * GPA)
    assert mg.valid_to(P, np.array([False, False, False, True])) == (10.0 * GPA, 20.0 * GPA)


def test_rows_beyond_the_eos_pressure_grid_are_at_the_table_edge(tmp_path):
    """A P-T row deeper than the EOS pressure grid (1 TPa here) is clipped, so it ends the range."""
    from proteus.interior_energetics.wrapper import _derive_ps_melting_curve

    path = _write_eos_table(tmp_path / 'temperature_melt.dat')
    P = np.array([0.0, 500.0, 1000.0, 1100.0]) * GPA
    pt = _write_pt(tmp_path / 'liquidus.dat', P, 1000.0 + 1.0e-9 * P)
    summary = _derive_ps_melting_curve(str(pt), str(path), str(tmp_path / 'out.dat'), label='l')
    assert summary['P_fault'] == pytest.approx(1100.0 * GPA)
    assert summary['P_valid_to'] == pytest.approx(1000.0 * GPA)


def test_descending_rows_give_the_table_edge_of_the_sorted_file(tmp_path):
    """A P-T file with descending rows gives the same table-edge range as the sorted file."""
    from proteus.interior_energetics.wrapper import _derive_ps_melting_curve

    path = _write_eos_table(tmp_path / 'temperature_melt.dat')
    P = np.linspace(0.0, 900.0, 10) * GPA
    T = np.where(P >= 600.0 * GPA, 1.0e5, 2000.0)
    out = str(tmp_path / 'out.dat')
    up = _derive_ps_melting_curve(str(_write_pt(tmp_path / 'up.dat', P, T)), str(path), out)
    down = _write_pt(tmp_path / 'down.dat', P[::-1], T[::-1])
    summary = _derive_ps_melting_curve(str(down), str(path), out)
    assert (summary['P_valid_to'], summary['P_fault']) == (up['P_valid_to'], up['P_fault'])
    assert summary['P_fault'] == pytest.approx(600.0 * GPA)


def test_file_limit_warns_once_per_record(tmp_path, caplog, _fresh_warnings):
    """Another record of a served set gets 1 warning that names the checks still run."""
    other = Path('/data/wolf_bower_2018/r99999999/solidus.dat')
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.melting_guard'):
        assert mg.file_limit('Wolf_Bower+2018', other) is None
        assert mg.file_limit('Wolf_Bower+2018', other) is None
    warnings = [r for r in caplog.records if 'r99999999' in r.getMessage()]
    assert len(warnings) == 1
    assert 'order check and the file end' in warnings[0].getMessage()


def test_limits_file_is_read_for_the_configured_set_only(tmp_path):
    """A limits file of another set is not applied; a corrupt file stops with its path named."""
    mg.write_limits(
        str(tmp_path), [mg.make_limit('old', mg.ORDER_CHECK, 10.0 * GPA, 11.0 * GPA)]
    )
    assert mg.read_limits(str(tmp_path), 'new') == []
    assert mg.read_limits(str(tmp_path), 'old')[0]['set'] == 'old'
    (tmp_path / mg.LIMITS_FILE).write_text('[{"set": "old", "che')
    with pytest.raises(ValueError, match=mg.LIMITS_FILE):
        mg.read_limits(str(tmp_path), 'old')
    start = '[{"set": "old", "check": "file start", "starts": [["l.dat", 1.0, 2.0, "first row"], %s]}]'
    end = '[{"set": "old", "check": "file end", "valid_to": %s, "fault_at": null}]'
    order = '[{"set": "old", "check": "order check", "valid_to": %s, "fault_at": %s}]'
    (tmp_path / mg.LIMITS_FILE).write_text(start % '["s.dat", 1.0, 2.0, "first row"]')
    assert len(mg.read_limits(str(tmp_path), 'old')[0]['starts']) == 2
    for shape in (
        '[{"check": "x"}]',
        '{"set": "old"}',
        '[1]',
        '[{"set": "old"}]',
        '[{"set": "old", "check": "file start", "held": [1, 2]}]',
        start % '["s.dat", 1.0, 2.0]',
        start % '"abcd"',
        start % '["s.dat", null, 2.0, "first row"]',
        start % '["s.dat", "1", 2.0, "first row"]',
        start % '["s.dat", true, 2.0, "first row"]',
        end % 'null',
        end % 'NaN',
        end % 'Infinity',
        end % '"10"',
        start % '["s.dat", 1.0, "2", "first row"]',
        start % '["s.dat", 1.0, 2.0, null]',
        '[{"set": "old", "check": "file start", "starts": [["l.dat", 1.0, 2.0, "first row"]]}]',
        '[{"set": "old", "check": "file start", "starts": []}]',
        '[{"set": "old", "check": "file start", "starts": {}}]',
        order % ('1.0', '"2.0"'),
        order % ('5e11', '1e11'),
        order % ('1e11', '1e11'),
        order % ('-5.0', '-3.0'),
        end % '-1.0',
    ):
        (tmp_path / mg.LIMITS_FILE).write_text(shape)
        with pytest.raises(ValueError, match=mg.LIMITS_FILE):
            mg.read_limits(str(tmp_path), 'old')


def test_check_structure_takes_the_profile_pressure_from_dirs(tmp_path):
    """With P_cmb 0 and no mesh file, the stored profile pressure decides, as for the SPIDER structure."""
    lim = mg.make_limit('Wolf_Bower+2018', mg.TABLE_EDGE_LIQUIDUS, 397.0 * GPA, 398.0 * GPA)
    cfg = _config('spider', 'Wolf_Bower+2018')
    dirs = {
        'output': str(tmp_path),
        'melting_curve_limits': [lim],
        'mantle_pressure_max': 420.0e9,
    }
    with pytest.raises(mg.MeltingCurveRangeError, match='420 GPa'):
        mg.check_structure(dirs, {'P_cmb': 0.0}, cfg)
    dirs['mantle_pressure_max'] = 390.0e9
    mg.check_structure(dirs, {'P_cmb': 0.0}, cfg)
    assert dirs['structure_melting_limits'] == []


@pytest.mark.parametrize('override', [True, False], ids=['R_int_override', 'secant'])
@pytest.mark.parametrize('module', ['spider', 'aragog'])
def test_interior_radius_solve_stores_the_deepest_mantle_pressure(
    monkeypatch, override, module
):
    """Both branches store the deepest pressure: SPIDER levels, or the Aragog basic node at the CMB."""
    from types import SimpleNamespace

    from proteus.interior_energetics import wrapper

    pres = np.linspace(1.0e5, 380.0e9, 10)

    def fake_run(dirs, config, hf_all, hf_row, int_o, verbose=True):
        int_o.pres = pres
        if module == 'aragog':
            int_o.aragog_solver = SimpleNamespace(_P_basic_flat=np.array([391.0e9, 2.0e5]))
        hf_row['M_planet'] = 5.97e24

    for name in (
        'calculate_core_mass',
        'update_gravity',
        'calc_target_elemental_inventories',
        'update_planet_mass',
        '_provide_spider_eos_tables',
    ):
        monkeypatch.setattr(wrapper, name, lambda *a, **k: None)
    monkeypatch.setattr(wrapper, 'run_interior', fake_run)
    monkeypatch.setattr(wrapper, 'Interior_t', lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(wrapper, 'get_nlevb', lambda config: 10)
    monkeypatch.setattr(
        wrapper.optimise,
        'root_scalar',
        lambda f, **k: SimpleNamespace(converged=True, root=6.4e6, flag='ok'),
    )
    eng = SimpleNamespace(
        module=module,
        rtol=1e-7,
        spider=SimpleNamespace(tolerance_struct=1e2),
        aragog=SimpleNamespace(tolerance_struct=1e2),
    )
    config = SimpleNamespace(
        interior_energetics=eng,
        interior_struct=SimpleNamespace(eos_dir=None),
        planet=SimpleNamespace(R_int_override=6.4e6 if override else None, mass_tot=1.0),
    )
    dirs = {'spider': '/tmp/spider'}
    wrapper.determine_interior_radius(dirs, config, None, {}, '/tmp/out')
    assert set(dirs) == {'spider', 'mantle_pressure_max', 'mantle_pressure_min'}
    expected = 391.0e9 if module == 'aragog' else 380.0e9
    assert dirs['mantle_pressure_max'] == pytest.approx(expected, rel=1e-12)
    expected_min = 2.0e5 if module == 'aragog' else 1.0e5
    assert dirs['mantle_pressure_min'] == pytest.approx(expected_min, rel=1e-12)


def test_equilibration_checks_the_final_structure(monkeypatch):
    """The Zalmoxis equilibration loop ends with the guard on the P_cmb of its last solve."""
    from unittest.mock import patch

    from proteus.interior_energetics import wrapper as wmod
    from tests.interior_energetics.test_wrapper_adiabat_ic import (
        _equilibrate_config,
        _good_adiabat,
        _linear_hf_row,
        _patch_equilibrate_io,
    )

    seen = []
    monkeypatch.setattr(wmod, 'check_structure', lambda d, row, cfg: seen.append(row['P_cmb']))
    solves = []

    def fake_solver(cfg, outdir, row, num_spider_nodes=0, temperature_function=None, **kw):
        solves.append(1)
        row.update(R_int=1.27e7 if len(solves) % 2 else 1.28e7, P_surf=1.0e5)
        row.update(M_int=row['M_int_target'], P_cmb=(400.0 + len(solves)) * GPA)
        return 6.0e6, None

    adiabat = _good_adiabat()
    tp = (
        lambda r, P: float(np.interp(P, adiabat['P'], adiabat['T'])),
        adiabat['P'],
        adiabat['T'],
    )
    with (
        patch.object(wmod, '_build_superliquidus_adiabat_tp', return_value=tp),
        patch('proteus.interior_struct.zalmoxis.zalmoxis_solver', side_effect=fake_solver),
        _patch_equilibrate_io(),
    ):
        wmod.equilibrate_initial_state(
            {'output': '/tmp/out'},
            _equilibrate_config(max_iter=3, tol=1e-9),
            _linear_hf_row(),
            '/tmp/out',
        )
    assert len(solves) == 3
    assert seen == [pytest.approx(403.0 * GPA)]


def _start_warnings(caplog):
    return [
        r.getMessage() for r in caplog.records if 'less than the first row' in r.getMessage()
    ]


@pytest.mark.usefixtures('_fresh_warnings')
def test_file_start_is_the_higher_first_row_of_the_pair(tmp_path, caplog):
    """The pair holds its first values above the higher first row: 1 warning, no stop."""
    P = np.linspace(0.0, 100.0, 11) * GPA
    sol = _write_pt(tmp_path / 'solidus.dat', P[1:], 1500.0 + 10.0 * P[1:] / GPA)
    liq = _write_pt(tmp_path / 'liquidus.dat', P, 2000.0 + 10.0 * P / GPA)
    lim = mg.range_limits('cut', sol, liq)[0]
    assert lim['check'] == mg.FILE_START
    assert 'valid_from' not in lim
    assert lim['starts'][0][:2] == [str(sol), pytest.approx(10.0 * GPA, rel=1e-12)]
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.melting_guard'):
        mg.check_limits([lim], 50.0 * GPA, 10.0 * GPA)
        assert _start_warnings(caplog) == []
        mg.check_limits([lim], 50.0 * GPA, 5.0 * GPA)
        mg.check_limits([lim], 50.0 * GPA)
    (msg,) = _start_warnings(caplog)
    assert f'reaches 5 GPa, less than the first row of {sol} (10 GPa, 1600.0 K);' in msg
    assert str(liq) not in msg


@pytest.mark.usefixtures('_fresh_warnings')
@pytest.mark.parametrize(
    'top_gpa, warns', [(10.0, False), (0.0, True)], ids=['at_start', 'above']
)
def test_temperature_path_warns_above_the_file_start(tmp_path, caplog, top_gpa, warns):
    """A mesh shallower than the first row runs on, with 1 warning and the mesh values unchanged."""
    P = np.linspace(10.0, 100.0, 10) * GPA
    paths = (
        _write_pt(tmp_path / 'solidus.dat', P, 1500.0 + 10.0 * P / GPA),
        _write_pt(tmp_path / 'liquidus.dat', P, 2000.0 + 10.0 * P / GPA),
    )
    pres = np.linspace(90.0, top_gpa, 20) * GPA
    sol, liq = 1500.0 + 0.0 * pres, 2000.0 + 0.0 * pres
    before = [a.tobytes() for a in (pres, sol, liq)]
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.melting_guard'):
        assert mg.check_temperature_path('cut', paths, pres, sol, liq) is None
    assert [a.tobytes() for a in (pres, sol, liq)] == before
    assert len(_start_warnings(caplog)) == (1 if warns else 0)


@pytest.mark.usefixtures('_fresh_warnings')
def test_check_structure_takes_the_lowest_mantle_pressure(tmp_path, caplog):
    """The structure check warns once on the lowest pressure of the interior solve and changes no row."""
    P = np.linspace(10.0, 100.0, 10) * GPA
    lim = mg.range_limits(
        'local',
        _write_pt(tmp_path / 's.dat', P, 1500.0 + 10.0 * P / GPA),
        _write_pt(tmp_path / 'l.dat', P, 2000.0 + 10.0 * P / GPA),
    )[0]
    cfg = _config('spider', 'local')
    dirs = {'output': str(tmp_path), 'melting_curve_limits': [lim]}
    dirs.update(mantle_pressure_max=50.0 * GPA, mantle_pressure_min=5.0 * GPA)
    row = {'P_cmb': 0.0}
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.melting_guard'):
        mg.check_structure(dirs, row, cfg)
        mg.check_structure(dirs, row, cfg)
    assert len(_start_warnings(caplog)) == 1
    assert row == {'P_cmb': 0.0}
    assert dirs['structure_melting_limits'] == []


def test_mantle_pressure_min_takes_the_mesh_top_or_the_surface(tmp_path):
    """The lowest pressure is the top of the mesh file or the profile, else 0 (the surface)."""
    assert mg.mantle_pressure_min(str(tmp_path)) == 0.0
    assert mg.mantle_pressure_min(str(tmp_path), 3.0e9) == pytest.approx(3.0e9)
    (tmp_path / 'data').mkdir()
    mesh = np.column_stack([np.linspace(3.4e6, 6.4e6, 4), [1.0e11, 2.0e10, 5.0e9, 1.0e9]])
    np.savetxt(tmp_path / 'data' / 'zalmoxis_output.dat', mesh)
    assert mg.mantle_pressure_min(str(tmp_path), 3.0e9) == pytest.approx(1.0e9)


@settings(max_examples=20, deadline=None)
@given(bad=st.sampled_from([np.nan, np.inf, -np.inf, -1.0]))
def test_mantle_pressure_min_refuses_invalid_pressures(tmp_path_factory, bad):
    """A lowest mantle pressure that is not finite or is negative raises; the guard never skips."""
    outdir = tmp_path_factory.mktemp('out')
    with pytest.raises(ValueError, match='lowest mantle pressure') as exc:
        mg.mantle_pressure_min(str(outdir), bad)
    assert not isinstance(exc.value, mg.MeltingCurveRangeError)


@pytest.mark.physics_invariant
def test_equal_curves_on_different_rows_pass_the_order_check(tmp_path):
    """A solidus equal to its liquidus on other rows is legal: interpolation round-off is no fault."""
    rng = np.random.default_rng(7)
    f = lambda P: 1500.0 + 3.7e-9 * P  # noqa: E731
    P_s, P_l = (np.r_[0.0, np.sort(rng.uniform(0.0, 500.0e9, n)), 500.0e9] for n in (38, 35))
    sol = _write_pt(tmp_path / 's.dat', P_s, f(P_s))
    liq = _write_pt(tmp_path / 'l.dat', P_l, f(P_l))
    assert mg.order_limit('equal', sol, liq) is None
    pres = np.linspace(400.0, 0.0, 41) * GPA
    mg.check_temperature_path('equal', (sol, liq), pres, f(pres) * (1.0 + 1.0e-13), f(pres))
    lifted = _write_pt(tmp_path / 's2.dat', P_s, f(P_s) * (1.0 + 1.0e-6))
    assert mg.order_limit('lifted', lifted, liq)['valid_to'] is None


def test_the_entropy_path_writes_the_rows_in_pressure_order(tmp_path):
    """A descending P-T file gives the same P-S file as the sorted file, which SPIDER and Aragog read."""
    from proteus.interior_energetics.wrapper import _derive_ps_melting_curve

    path = _write_eos_table(tmp_path / 'temperature_melt.dat')
    P = np.linspace(0.0, 900.0, 10) * GPA
    T = 2000.0 + 3.0 * P / GPA
    up, down = str(tmp_path / 'up_ps.dat'), str(tmp_path / 'down_ps.dat')
    _derive_ps_melting_curve(str(_write_pt(tmp_path / 'up.dat', P, T)), str(path), up)
    _derive_ps_melting_curve(
        str(_write_pt(tmp_path / 'dn.dat', P[::-1], T[::-1])), str(path), down
    )
    assert Path(down).read_bytes() == Path(up).read_bytes()
    assert np.all(np.diff(np.loadtxt(down, comments='#')[:, 0]) > 0)


def _synthetic_structure(tmp_path, monkeypatch, mantle_eos):
    """Config and dirs of a Zalmoxis structure with a local set whose first row lies at 0.1 GPa."""
    from proteus.utils import data as data_mod

    folder = tmp_path / 'fwl' / 'interior_lookup_tables' / 'Melting_curves' / 'first-0.1GPa'
    folder.mkdir(parents=True)
    P = np.linspace(0.1, 100.0, 50) * GPA
    _write_pt(folder / 'solidus_P-T.dat', P, 1500.0 + 10.0 * P / GPA)
    _write_pt(folder / 'liquidus_P-T.dat', P, 1800.0 + 10.0 * P / GPA)
    monkeypatch.setattr(data_mod, 'FWL_DATA_DIR', tmp_path / 'fwl')
    dirs = {
        'output': str(tmp_path),
        'melting_curve_limits': [],
        'mantle_pressure_max': 50.0 * GPA,
        'mantle_pressure_min': 1.0e5,
    }
    return _config('zalmoxis', 'first-0.1GPa', mantle_eos), dirs


@pytest.mark.parametrize('mantle_eos', ['WolfBower2018:MgSiO3', 'RTPress100TPa:MgSiO3'])
def test_zalmoxis_structure_stops_above_the_first_row_of_a_set(
    tmp_path, monkeypatch, mantle_eos
):
    """A T-dependent Zalmoxis mantle above the first row of its set stops; at the first row it passes."""
    cfg, dirs = _synthetic_structure(tmp_path, monkeypatch, mantle_eos)
    (start,) = [lim for lim in mg.structure_limits(cfg) if lim['check'] == mg.FILE_START]
    assert start.get('stop') == mg.STOP_STRUCTURE
    dirs['mantle_pressure_min'] = 0.05 * GPA
    with pytest.raises(mg.MeltingCurveRangeError) as err:
        mg.check_structure(dirs, {'P_cmb': 0.0}, cfg)
    msg = str(err.value)
    top = 'the mantle top, which the structure anchors at the surface pressure P_surf, lies at 0.05 GPa'
    assert f"melting curves 'first-0.1GPa': {top}, less than the first row of" in msg
    assert 'solidus_P-T.dat (0.1 GPa, 1501.0 K)' in msg
    assert msg.endswith(
        'the structure reads no value there and takes the solid phase. Add a first row at 0 GPa to the set'
    )
    dirs['mantle_pressure_min'] = 0.1 * GPA
    _no_stop(mg.check_structure, dirs, {'P_cmb': 0.0}, cfg)


def test_paleos_mantle_reads_no_melting_dir_and_does_not_stop(tmp_path, monkeypatch):
    """A PALEOS mantle takes the analytic PALEOS liquidus (zalmoxis.py), not the melting_dir files."""
    for i, eos in enumerate(('PALEOS:MgSiO3', 'PALEOS-2phase:MgSiO3')):
        cfg, dirs = _synthetic_structure(tmp_path / str(i), monkeypatch, eos)
        assert mg.structure_limits(cfg) == []
        dirs['mantle_pressure_min'] = 0.05 * GPA
        _no_stop(mg.check_structure, dirs, {'P_cmb': 0.0}, cfg)
        assert dirs['structure_melting_limits'] == []


def _floor_liquidus(tmp_path, cold):
    """Liquidus on rows 0 to 900 GPa, 50 K below the floor of _write_eos_table where cold is True."""
    P = np.linspace(0.0, 900.0, 10) * GPA
    floor = 300.0 + 1.0e-9 * P + 2.0 * 100.0
    return P, _write_pt(
        tmp_path / 'liquidus.dat', P, np.where(cold(P), floor - 50.0, floor + 500.0)
    )


@pytest.mark.physics_invariant
def test_rows_below_the_table_floor_at_the_top_raise_the_file_start(tmp_path, caplog):
    """Rows held at the EOS temperature floor at the top start the set lower down, with a warning."""
    from proteus.interior_energetics.wrapper import (
        _derive_ps_melting_curve,
        _override_melting_curves_from_pt,
    )

    for name in ('temperature_melt.dat', 'temperature_solid.dat'):
        _write_eos_table(tmp_path / name)
    P, liq = _floor_liquidus(tmp_path, lambda P: P <= 200.0 * GPA)
    summary = _derive_ps_melting_curve(
        str(liq), str(tmp_path / 'temperature_melt.dat'), str(tmp_path / 'o.dat')
    )
    assert summary['n_clipped_below'] == 3
    assert summary['P_valid_from'] == pytest.approx(300.0 * GPA, rel=1e-12)
    assert summary['P_fault'] is None
    sol = _write_pt(tmp_path / 'solidus.dat', P, np.loadtxt(liq)[:, 1] - 1.0)
    limits = _override_melting_curves_from_pt(str(tmp_path), str(sol), str(liq), name='cold')
    (start,) = [lim for lim in limits if lim['check'] == mg.FILE_START]
    assert max(st[1] for st in start['starts']) == pytest.approx(300.0 * GPA, rel=1e-12)
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.melting_guard'):
        mg.check_limits(limits, 800.0 * GPA, 0.0)
    (msg,) = _start_warnings(caplog)
    assert 'EOS temperature floor' in msg and str(liq) in msg


@pytest.mark.physics_invariant
def test_a_row_below_the_table_floor_after_a_valid_row_ends_the_range(tmp_path):
    """A floor clip below a valid row ends the valid range, as a row on the ceiling does."""
    from proteus.interior_energetics.wrapper import _derive_ps_melting_curve

    path = _write_eos_table(tmp_path / 'temperature_melt.dat')
    _, liq = _floor_liquidus(tmp_path, lambda P: np.isclose(P, 500.0 * GPA))
    summary = _derive_ps_melting_curve(str(liq), str(path), str(tmp_path / 'o.dat'))
    assert summary['P_valid_from'] == 0.0
    assert summary['P_valid_to'] == pytest.approx(400.0 * GPA, rel=1e-12)
    assert summary['P_fault'] == pytest.approx(500.0 * GPA, rel=1e-12)


@pytest.mark.physics_invariant
def test_a_range_that_starts_on_a_bad_row_fails_from_its_first_row(tmp_path):
    """Floor rows at the top, then a row above the ceiling: no row is valid, so the set fails."""
    from proteus.interior_energetics.wrapper import _derive_ps_melting_curve

    path = _write_eos_table(tmp_path / 'temperature_melt.dat')
    P = np.linspace(0.0, 900.0, 10) * GPA
    floor, ceiling = 300.0 + 1.0e-9 * P + 200.0, 300.0 + 1.0e-9 * P + 6000.0
    T = np.where(
        P <= 200.0 * GPA,
        floor - 50.0,
        np.where(np.isclose(P, 300.0 * GPA), ceiling + 10.0, floor + 500.0),
    )
    summary = _derive_ps_melting_curve(
        str(_write_pt(tmp_path / 'l.dat', P, T)), str(path), str(tmp_path / 'o.dat')
    )
    assert summary['P_valid_from'] == pytest.approx(300.0 * GPA, rel=1e-12)
    assert summary['P_valid_to'] is None
    assert summary['P_fault'] == pytest.approx(300.0 * GPA, rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('rel', 'floor_row', 'clipped'), [(-1e-12, True, 1), (1e-12, True, 0), (1e-8, False, 0)]
)
def test_a_row_on_the_table_floor_within_round_off_is_a_floor_row(
    tmp_path, rel, floor_row, clipped
):
    """As on the ceiling, a row within the margin of the floor is at the table edge; S as before."""
    from proteus.interior_energetics.wrapper import _derive_ps_melting_curve

    path = _write_eos_table(tmp_path / 'temperature_melt.dat')
    P = np.linspace(0.0, 900.0, 10) * GPA
    floor = 300.0 + 1.0e-9 * P + 200.0
    T = np.where(np.isclose(P, 500.0 * GPA), floor * (1.0 + rel), floor + 500.0)
    summary = _derive_ps_melting_curve(
        str(_write_pt(tmp_path / 'l.dat', P, T)), str(path), str(tmp_path / 'o.dat')
    )
    assert summary['P_fault'] == (pytest.approx(500.0 * GPA, rel=1e-12) if floor_row else None)
    assert summary['n_clipped_below'] == clipped


def test_messages_give_pressures_to_4_significant_digits():
    """A file in GPa read as Pa shows its real end pressure, not 0.0 GPa."""
    limits = [mg.make_limit('gpa_set', mg.FILE_END, 1000.0, None, file='l.dat')]
    with pytest.raises(
        mg.MeltingCurveRangeError,
        match=r'valid to 1e-06 GPa \(file end, last row at 1e-06 GPa in l\.dat\); the mantle reaches 135 GPa',
    ):
        mg.check_limits(limits, 135.0e9)
    limits = [mg.make_limit('s', 'file limit', 397.1234e9, None)]
    with pytest.raises(
        mg.MeltingCurveRangeError, match=r'valid to 397\.1 GPa .*reaches 1235 GPa$'
    ):
        mg.check_limits(limits, 1234.5678e9)


def test_a_limit_and_a_mantle_pressure_that_round_alike_print_apart():
    """A mantle just past a limit shows enough digits to differ from it."""
    limits = [mg.make_limit('s', 'file limit', 397.0e9, None)]
    with pytest.raises(
        mg.MeltingCurveRangeError, match=r'valid to 397 GPa .*reaches 397\.04 GPa$'
    ) as exc:
        mg.check_limits(limits, 397.04e9)
    assert '(file limit)' in str(exc.value)


@pytest.mark.parametrize('bad', [float('nan'), float('inf')])
@pytest.mark.parametrize(
    'lim', [(None, 300.0e9), (300.0e9, None)], ids=['no_valid_row', 'valid_to']
)
@pytest.mark.parametrize('which', ['P_max', 'P_min'])
def test_check_limits_refuses_a_non_finite_mantle_pressure(bad, lim, which):
    """A pressure that is not finite passes no comparison, so it stops the check."""
    P = {'P_max': 100.0e9, 'P_min': 0.0} | {which: bad}
    with pytest.raises(ValueError, match='finite') as exc:
        mg.check_limits([mg.make_limit('s', mg.ORDER_CHECK, *lim)], **P)
    assert not isinstance(exc.value, mg.MeltingCurveRangeError)


def test_a_mantle_past_several_faults_gets_the_shallowest_limit():
    """The served Wolf_Bower+2018 records: order fault at 475 GPa listed before the edge at 398."""
    limits = [
        mg.make_limit('s', mg.ORDER_CHECK, 474.0 * GPA, 475.0 * GPA),
        mg.make_limit('s', mg.TABLE_EDGE_LIQUIDUS, 397.0 * GPA, 398.0 * GPA),
    ]
    with pytest.raises(
        mg.MeltingCurveRangeError, match=r'valid to 397 GPa \(table edge'
    ) as exc:
        mg.check_limits(limits, 500.0 * GPA)
    assert 'order check' not in str(exc.value)


@pytest.mark.parametrize(
    ('first', 'second', 'P_max', 'valid'),
    [
        ((mg.ORDER_CHECK, None, 10.0), (mg.TABLE_EDGE_SOLIDUS, 4.0, 5.0), 20.0, '4'),
        ((mg.TABLE_EDGE_LIQUIDUS, None, 50.0), (mg.TABLE_EDGE_SOLIDUS, 30.0, 31.0), 60.0, '30'),
    ],
)
def test_a_deeper_record_without_a_valid_row_does_not_hide_a_shallower_limit(
    first, second, P_max, valid
):
    """A record without a valid row sorts by its first fault, not before every other record."""
    limits = [
        mg.make_limit('s', c, None if v is None else v * GPA, f * GPA)
        for c, v, f in (first, second)
    ]
    with pytest.raises(mg.MeltingCurveRangeError, match=rf'valid to {valid} GPa') as exc:
        mg.check_limits(limits, P_max * GPA)
    assert str(exc.value).endswith(f'the mantle reaches {P_max:g} GPa')


@pytest.mark.parametrize('extra', ['', ', "valid_to": "x"'])
def test_a_file_start_record_read_from_a_file_needs_no_valid_to(
    tmp_path, caplog, _fresh_warnings, extra
):
    """check_limits reads only the start rows of a file-start record."""
    row = '["l.dat", 1.0, 2.0, "first row"]'
    (tmp_path / mg.LIMITS_FILE).write_text(
        '[{"set": "old", "check": "file start", "starts": [%s, %s]%s}]' % (row, row, extra)
    )
    limits = mg.read_limits(str(tmp_path), 'old')
    assert [lim['check'] for lim in limits] == [mg.FILE_START]
    mg.check_limits(limits, 10.0 * GPA, 0.0)
    assert 'less than the first row of l.dat' in caplog.text


@pytest.mark.parametrize(
    ('P_max', 'shown'), [(397.000001e9, '397.000001'), (397.0e9 + 1.0, '397.000000001')]
)
def test_pressures_that_differ_beyond_7_digits_print_apart(P_max, shown):
    """Up to 17 significant digits, until the limit and the mantle pressure differ."""
    limits = [mg.make_limit('s', 'file limit', 397.0e9, None)]
    with pytest.raises(
        mg.MeltingCurveRangeError, match=rf'valid to 397 GPa .*reaches {shown}'
    ) as exc:
        mg.check_limits(limits, P_max)
    assert str(exc.value).endswith(f'reaches {shown} GPa')


def test_the_order_check_reads_only_the_range_that_both_files_cover(tmp_path):
    """Below the later first row the reader holds an edge value, so no crossing is found there."""
    sol = _write_pt(
        tmp_path / 's.dat',
        np.array([0.0, 5.0, 10.0, 100.0]) * GPA,
        [2500.0, 2400.0, 2200.0, 4000.0],
    )
    liq = _write_pt(tmp_path / 'l.dat', np.array([10.0, 100.0]) * GPA, [2300.0, 5000.0])
    assert mg.order_limit('s', sol, liq) is None
    liq_0 = _write_pt(tmp_path / 'l0.dat', np.array([0.0, 100.0]) * GPA, [2300.0, 5000.0])
    assert mg.order_limit('s', sol, liq_0)['fault_at'] == pytest.approx(0.0, abs=1e-12)


def test_the_file_start_stop_comes_before_a_deeper_fault():
    """A Zalmoxis mantle above the first row and past the file end gets the file-start stop."""
    starts = [
        ['s.dat', 1.0 * GPA, 1500.0, 'first row'],
        ['l.dat', 1.0 * GPA, 2000.0, 'first row'],
    ]
    limits = [
        mg.make_limit('s', mg.FILE_END, 10.0 * GPA, None, file='l.dat'),
        mg.make_limit('s', mg.FILE_START, None, None, starts=starts)
        | {'stop': mg.STOP_STRUCTURE},
    ]
    with pytest.raises(mg.MeltingCurveRangeError, match='Add a first row at 0 GPa') as exc:
        mg.check_limits(limits, 20.0 * GPA, 0.0)
    assert 'file end' not in str(exc.value)


def test_mantle_pressure_range_takes_the_aragog_basic_nodes():
    """A real Aragog EntropySolver sets ``_P_basic_flat``; its CMB node lies below the staggered rows."""
    from types import SimpleNamespace

    from aragog.solver.entropy_solver import EntropySolver

    from proteus.interior_energetics import wrapper
    from tests.interior_energetics.test_aragog_core_balance_smoke import _parameters

    solver = EntropySolver(_parameters(), entropy_eos=None)
    solver.initialize()
    dirs = {}
    wrapper._store_mantle_pressure_range(
        dirs, SimpleNamespace(aragog_solver=solver, pres=solver._P_stag_flat)
    )
    assert dirs['mantle_pressure_max'] == float(solver._P_basic_flat.max())
    assert dirs['mantle_pressure_max'] > float(solver._P_stag_flat.max())
    assert dirs['mantle_pressure_min'] == 0.0


@pytest.mark.parametrize('solver, n_warn', [(None, 0), (object(), 1)], ids=['spider', 'aragog'])
def test_mantle_pressure_range_warns_without_basic_nodes(caplog, solver, n_warn):
    """An Aragog solver without basic-node pressures falls back to the staggered rows and warns."""
    from types import SimpleNamespace

    from proteus.interior_energetics import wrapper

    dirs = {}
    pres = np.array([100.0, 1.0]) * GPA
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.wrapper'):
        wrapper._store_mantle_pressure_range(
            dirs, SimpleNamespace(aragog_solver=solver, pres=pres)
        )
    assert (dirs['mantle_pressure_max'], dirs['mantle_pressure_min']) == (
        100.0 * GPA,
        1.0 * GPA,
    )
    hits = [r for r in caplog.records if '_P_basic_flat' in r.getMessage()]
    assert len(hits) == n_warn


@pytest.mark.usefixtures('_fresh_warnings')
@pytest.mark.parametrize(
    'eos, stops',
    [
        ('PALEOS-2phase:MgSiO3', True),
        ('PALEOS-2phase:MgSiO3-highres', True),
        ('WolfBower2018:MgSiO3', False),
    ],
)
def test_two_phase_gradient_stops_above_the_file_start(
    tmp_path, monkeypatch, caplog, eos, stops
):
    """A two-phase mantle EOS reads no gradient above the first row and takes the solid table: stop."""
    from proteus.interior_energetics import adiabat
    from proteus.utils import data as data_mod

    P = np.linspace(10.0, 100.0, 10) * GPA
    paths = (
        _write_pt(tmp_path / 'solidus.dat', P, 1500.0 + 10.0 * P / GPA),
        _write_pt(tmp_path / 'liquidus.dat', P, 2000.0 + 10.0 * P / GPA),
    )
    monkeypatch.setattr(data_mod, 'resolve_melting_curve_files', lambda name, data_root: paths)
    cfg = _config('dummy', 'local', eos)
    pres = np.linspace(90.0, 5.0, 20) * GPA
    sol, liq = 1500.0 + 0.0 * pres, 2000.0 + 0.0 * pres
    adiabat.guard_melting_curves(cfg, pres[:10], sol[:10], liq[:10])
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.melting_guard'):
        if stops:
            with pytest.raises(mg.MeltingCurveRangeError) as exc:
                adiabat.guard_melting_curves(cfg, pres, sol, liq)
            msg = str(exc.value)
            assert "melting curves 'local': the mantle reaches 5 GPa, less than" in msg
            assert 'the adiabatic gradient of the two-phase mantle EOS reads no value' in msg
            assert msg.endswith('Add a first row at 0 GPa to the set')
        else:
            _no_stop(adiabat.guard_melting_curves, cfg, pres, sol, liq)
    assert len(_start_warnings(caplog)) == (0 if stops else 1)


def test_file_end_below_10_kpa_names_the_unit(tmp_path):
    """A file whose last row lies below 1e4 Pa (pressures in GPa) stops with a unit hint."""
    P = np.linspace(0.0, 100.0, 11)
    paths = (
        _write_pt(tmp_path / 'solidus.dat', P, 1500.0 + 10.0 * P),
        _write_pt(tmp_path / 'liquidus.dat', P, 2000.0 + 10.0 * P),
    )
    end = mg.range_limits('gpa', *paths)[1]
    with pytest.raises(mg.MeltingCurveRangeError) as exc:
        mg.check_limits([end], 20.0 * GPA)
    assert str(exc.value).endswith(
        'the mantle reaches 20 GPa; a last row below 1e4 Pa points to pressures in GPa, '
        'but PROTEUS reads Pa'
    )
    paths_pa = [_write_pt(p.with_suffix('.pa'), P * GPA, 2000.0 + 10.0 * P) for p in paths]
    with pytest.raises(mg.MeltingCurveRangeError) as exc:
        mg.check_limits([mg.range_limits('pa', *paths_pa)[1]], 120.0 * GPA)
    assert str(exc.value).endswith('the mantle reaches 120 GPa')


NOTE = '; a last row below 1e4 Pa points to pressures in GPa, but PROTEUS reads Pa'


@pytest.mark.parametrize(
    'check, valid_to, fault_at',
    [
        (mg.TABLE_EDGE_LIQUIDUS, 88.0, 89.0),
        (mg.ORDER_CHECK, 250.0, 251.0),
        (mg.ORDER_CHECK, None, 0.0),
    ],
    ids=['table_edge', 'order_check', 'no_valid_row'],
)
def test_the_unit_note_comes_with_any_check_that_fails_first(check, valid_to, fault_at):
    """A GPa file fails a check below its file end on the entropy path too; the note still shows."""
    limits = [
        mg.make_limit('gpa', check, valid_to, fault_at),
        mg.make_limit('gpa', mg.FILE_END, 999.0, None, file='l.dat'),
    ]
    with pytest.raises(mg.MeltingCurveRangeError) as exc:
        mg.check_limits(limits, 20.0 * GPA)
    assert str(exc.value).endswith('the mantle reaches 20 GPa' + NOTE)
    assert 'file end' not in str(exc.value)


@pytest.mark.usefixtures('_fresh_warnings')
@pytest.mark.parametrize('stop', [mg.STOP_STRUCTURE, mg.STOP_GRADIENT, None])
@pytest.mark.parametrize(
    'top, row, text',
    [
        (0.0999996, 0.1, '0.0999996 GPa, less than the first row of s.dat (0.1 GPa, 1500.0 K)'),
        (
            0.1,
            0.10000004,
            '0.1 GPa, less than the first row of s.dat (0.10000004 GPa, 1500.0 K)',
        ),
    ],
)
def test_a_mantle_top_that_rounds_to_the_first_row_prints_apart_from_it(
    caplog, stop, top, row, text
):
    """A mantle top and a first row that round alike at 4 digits show enough digits to differ."""
    starts = [['s.dat', row * GPA, 1500.0, 'first row'], ['l.dat', 0.0, 1800.0, 'first row']]
    lim = mg.make_limit('s', mg.FILE_START, None, None, starts=starts) | {'stop': stop}
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.melting_guard'):
        if stop:
            with pytest.raises(mg.MeltingCurveRangeError) as exc:
                mg.check_limits([lim], 50.0 * GPA, top * GPA)
            msg = str(exc.value)
        else:
            mg.check_limits([lim], 50.0 * GPA, top * GPA)
            (msg,) = _start_warnings(caplog)
    assert text in msg
    assert 'l.dat' not in msg


@pytest.mark.parametrize('stop', [mg.STOP_STRUCTURE, mg.STOP_GRADIENT])
def test_the_unit_note_comes_with_the_file_start_stop(stop):
    """A GPa file whose first row lies above 0 stops at the file start first; the note still shows."""
    starts = [['s.dat', 0.1, 1500.0, 'first row'], ['l.dat', 0.1, 1800.0, 'first row']]
    limits = [
        mg.make_limit('gpa', mg.FILE_START, None, None, starts=starts) | {'stop': stop},
        mg.make_limit('gpa', mg.FILE_END, 400.0, None, file='l.dat'),
    ]
    with pytest.raises(mg.MeltingCurveRangeError) as exc:
        mg.check_limits(limits, 20.0 * GPA, 0.0)
    assert str(exc.value).endswith('Add a first row at 0 GPa to the set' + NOTE)
    assert 'less than the first row of s.dat' in str(exc.value)


def test_a_file_end_without_a_valid_pressure_is_refused_at_the_read(tmp_path):
    """A stored file-end record must hold its last row; check_limits never meets a None there."""
    (tmp_path / mg.LIMITS_FILE).write_text(
        '[{"set": "x", "check": "file end", "valid_to": null, "fault_at": 5e9, "file": "l.dat"}]'
    )
    with pytest.raises(ValueError, match='incomplete melting-curve limit record'):
        mg.read_limits(str(tmp_path), 'x')
    end = mg.make_limit('x', mg.FILE_END, None, 5.0 * GPA, file='l.dat')
    with pytest.raises(mg.MeltingCurveRangeError, match='fail the file end from 5 GPa'):
        mg.check_limits([end], 20.0 * GPA)


def test_a_set_without_a_valid_row_prints_the_fault_apart_from_the_mantle():
    """A mantle just past the first fault shows enough digits to differ from it."""
    limits = [mg.make_limit('X', mg.ORDER_CHECK, None, 300.0 * GPA)]
    with pytest.raises(mg.MeltingCurveRangeError) as exc:
        mg.check_limits(limits, 300.0001 * GPA)
    assert 'from 300 GPa; the mantle reaches 300.0001 GPa' in str(exc.value)
    assert str(exc.value).startswith("melting curves 'X' fail the order check")


def _run_config(module='spider', mantle='WolfBower2018:MgSiO3', const_properties=False):
    """The config fields that the structure check reads, with Aragog energetics."""
    from types import SimpleNamespace

    return SimpleNamespace(
        interior_struct=SimpleNamespace(
            module=module, melting_dir='my_set', zalmoxis=SimpleNamespace(mantle_eos=mantle)
        ),
        interior_energetics=SimpleNamespace(module='aragog', const_properties=const_properties),
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('pad_pa, stops', [(0.0, False), (5.0e4, True)])
def test_zalmoxis_padding_is_not_the_mantle_top(tmp_path, monkeypatch, pad_pa, stops):
    """Mesh nodes at P = 0 past a surface stop are padding: a set from 1 bar passes under a
    1 bar surface. A real node at 0.5 bar, where the set has no value, stops the run."""
    from proteus.utils import data as data_mod

    P = np.linspace(1.0e5, 400.0 * GPA, 50)
    pair = [
        _write_pt(tmp_path / f'{k}.dat', P, 1500.0 + d + P / GPA)
        for k, d in (('s', 0), ('l', 300))
    ]
    monkeypatch.setattr(data_mod, 'resolve_melting_curve_files', lambda name, **k: pair)
    (tmp_path / 'data').mkdir()
    mesh = np.zeros((5, 2))
    mesh[:, 1] = [140.0 * GPA, 50.0 * GPA, 1.0e5, pad_pa, pad_pa]
    np.savetxt(tmp_path / 'data' / 'zalmoxis_output.dat', mesh)
    args = {'output': str(tmp_path)}, {'P_cmb': 140.0 * GPA}, _run_config('zalmoxis')
    if stops:
        with pytest.raises(mg.MeltingCurveRangeError, match='first row at 0 GPa'):
            mg.check_structure(*args)
    else:
        _no_stop(mg.check_structure, *args)


@pytest.mark.parametrize('const_properties', [True, False])
def test_a_run_with_constant_properties_reads_no_limits(tmp_path, const_properties):
    """A set valid to 474 GPa stops a mantle that reaches 480 GPa, unless the solver uses
    constant properties and reads no melting curves."""
    from proteus.interior_energetics.wrapper import _override_melting_curves_from_pt

    for name in ('temperature_melt.dat', 'temperature_solid.dat'):
        _write_eos_table(tmp_path / name)
    sol, liq = _grid_pair(tmp_path, cross_gpa=475.0)
    _override_melting_curves_from_pt(str(tmp_path), str(sol), str(liq), name='my_set')
    dirs = {'output': str(tmp_path), 'spider_eos_dir': str(tmp_path)}
    args = dirs, {'P_cmb': 480.0 * GPA}, _run_config(const_properties=const_properties)
    if const_properties:
        _no_stop(mg.check_structure, *args)
    else:
        with pytest.raises(mg.MeltingCurveRangeError, match='474 GPa'):
            mg.check_structure(*args)
