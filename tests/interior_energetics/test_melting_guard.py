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
        ([2.0e9, 1.0e9], [2000.0, 2100.0]),
        ([1.0e9, 2.0e9], [2000.0, -5.0]),
    ],
    ids=[
        'single_row',
        'nan_temperature',
        'pressure_decreasing',
        'negative_temperature',
    ],
)
def test_read_pt_curve_refuses_invalid_files(tmp_path, P, T):
    """A curve file that cannot define T(P) raises ValueError naming the file."""
    path = _write_pt(tmp_path / 'curve.dat', np.array(P), np.array(T))
    with pytest.raises(ValueError, match='curve.dat'):
        mg.read_pt_curve(path)


@settings(max_examples=40, deadline=None)
@given(
    n=st.integers(min_value=2, max_value=30),
    bad=st.sampled_from([np.nan, np.inf, -np.inf, 0.0, -1.0]),
    data=st.data(),
)
def test_read_pt_curve_refuses_a_bad_temperature_anywhere(tmp_path_factory, n, bad, data):
    """A non-finite or non-positive temperature at any row raises; it never passes silently."""
    i = data.draw(st.integers(min_value=0, max_value=n - 1))
    P = np.linspace(0.0, 500.0, n) * GPA
    T = 2000.0 + 5.0 * P / GPA
    T[i] = bad
    path = _write_pt(tmp_path_factory.mktemp('c') / 'curve.dat', P, T)
    with pytest.raises(ValueError, match='curve.dat'):
        mg.read_pt_curve(path)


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


def test_check_limits_passes_at_and_raises_above_the_valid_pressure():
    """The guard passes a mantle at the valid pressure and stops one 0.1 GPa beyond it."""
    limits = [mg.make_limit('Wolf_Bower+2018', 'file limit', 397.0 * GPA, 398.0 * GPA)]
    mg.check_limits(limits, 397.0 * GPA)
    with pytest.raises(
        mg.MeltingCurveRangeError,
        match=r"'Wolf_Bower\+2018' are valid to 397.0 GPa \(file limit\); the mantle reaches 397.1 GPa",
    ):
        mg.check_limits(limits, 397.1 * GPA)


def test_check_limits_without_a_valid_row_stops_any_mantle():
    """A set that fails from its first row stops a mantle at any pressure."""
    limits = [mg.make_limit('Monteux+600', mg.ORDER_CHECK, None, 0.0)]
    with pytest.raises(mg.MeltingCurveRangeError, match='from their first row at 0.0 GPa'):
        mg.check_limits(limits, 1.0e5)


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
    with pytest.raises(ValueError, match='mantle pressure'):
        mg.mantle_pressure_max({'P_cmb': P_cmb}, str(outdir))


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

    def fake_dummy(dirs, config, hf_all, hf_row, outdir, thermal_solve=True):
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
    assert mg.read_limits(str(tmp_path)) == limits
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
        with pytest.raises(mg.MeltingCurveRangeError, match='file limit'):
            mg.check_temperature_path(*args)
    else:
        mg.check_temperature_path(*args)


@pytest.mark.physics_invariant
def test_temperature_path_stops_where_the_solidus_passes_the_liquidus(tmp_path):
    """On the mesh, a solidus above the liquidus from 300 GPa stops the run at that level."""
    paths = _grid_pair(tmp_path)
    pres = np.linspace(400.0, 0.0, 41) * GPA
    tmp_liq = 2000.0 + 8.0 * pres / GPA
    tmp_sol = np.where(pres >= 300.0 * GPA, tmp_liq + 1.0, tmp_liq - 600.0)
    with pytest.raises(mg.MeltingCurveRangeError, match=r'valid to 290.0 GPa \(order check'):
        mg.check_temperature_path('my_curves', paths, pres, tmp_sol, tmp_liq)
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
    np.testing.assert_array_equal(seen['p'], pres)
    np.testing.assert_allclose(seen['l'] - seen['s'], 600.0)


def _served_pair(name):
    from proteus.utils.data import FWL_DATA_DIR, resolve_melting_curve_files

    sol, liq = resolve_melting_curve_files(name, data_root=FWL_DATA_DIR)
    if not (sol.is_file() and liq.is_file()):
        pytest.skip(f'melting curves {name} are not in FWL_DATA')
    return sol, liq


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_served_sets_fail_where_the_records_show(tmp_path):
    """Limits derived from the served records r15728072, r15728091, r15728138 in the WB 1 TPa tables r19473625.

    Wolf_Bower+2018 rows above 397 GPa (liquidus) and 870 GPa (solidus) equal T at the entropy
    maximum of the 1 TPa table, and its solidus passes the liquidus at 475 GPa; the Monteux+600
    files hold the solidus 600 K above the liquidus (Monteux et al. 2016, Eq. 10); the Monteux-600
    liquidus leaves the table at 714 GPa. The stored file limit of Wolf_Bower+2018 must equal
    the derived liquidus table edge.
    """
    from proteus.interior_energetics.wrapper import (
        _override_melting_curves_from_pt,
        _rectangularize_spider_ps_file,
    )
    from proteus.utils.data import resolve_lookup_table_dir

    eos = Path(resolve_lookup_table_dir())
    if not (eos / 'temperature_melt.dat').is_file():
        pytest.skip('WB 1 TPa tables r19473625 are not in FWL_DATA')
    for f in ('temperature_melt.dat', 'temperature_solid.dat'):
        _rectangularize_spider_ps_file(str(eos / f), str(tmp_path / f))

    def limits(name):
        sol, liq = _served_pair(name)
        return {
            lim['check']: lim
            for lim in _override_melting_curves_from_pt(
                str(tmp_path), str(sol), str(liq), name=name
            )
        }

    wb = limits('Wolf_Bower+2018')
    assert wb[mg.TABLE_EDGE_LIQUIDUS]['valid_to'] == pytest.approx(397.0 * GPA, rel=1e-9)
    assert wb[mg.TABLE_EDGE_LIQUIDUS]['fault_at'] == pytest.approx(398.0 * GPA, rel=1e-9)
    assert wb[mg.TABLE_EDGE_SOLIDUS]['fault_at'] == pytest.approx(871.0 * GPA, rel=1e-9)
    assert wb[mg.ORDER_CHECK]['fault_at'] == pytest.approx(475.0 * GPA, rel=1e-9)
    sol, _ = _served_pair('Wolf_Bower+2018')
    assert (
        mg.file_limit('Wolf_Bower+2018', sol)['valid_to']
        == wb[mg.TABLE_EDGE_LIQUIDUS]['valid_to']
    )
    assert limits('Monteux+600')[mg.ORDER_CHECK]['valid_to'] is None
    m600 = limits('Monteux-600')
    assert m600[mg.TABLE_EDGE_LIQUIDUS]['fault_at'] == pytest.approx(714.0 * GPA, rel=1e-9)
    assert mg.ORDER_CHECK not in m600
    for name, lims in (
        ('Wolf_Bower+2018', wb),
        ('Monteux-600', m600),
        ('Monteux+600', limits('Monteux+600')),
    ):
        # The served files end at 999 GPa, beyond every other limit: the file end changes no result.
        assert lims[mg.FILE_END]['valid_to'] == pytest.approx(999.0 * GPA, rel=1e-9), name
        others = [lim['valid_to'] or 0.0 for c, lim in lims.items() if c != mg.FILE_END]
        assert max(others) < lims[mg.FILE_END]['valid_to'], name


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


def test_repeated_pressure_rows_are_legal(tmp_path):
    """A step in a curve (2 rows at 1 pressure) is read and checked, as the derivation accepts it."""
    P = np.array([0.0, 10.0, 10.0, 20.0]) * GPA
    sol = _write_pt(tmp_path / 'solidus.dat', P, np.array([1500.0, 1600.0, 1700.0, 1800.0]))
    liq = _write_pt(tmp_path / 'liquidus.dat', P, np.array([2000.0, 2100.0, 2200.0, 2300.0]))
    assert mg.read_pt_curve(sol)[0].size == 4
    assert mg.order_limit('step', sol, liq) is None


def test_mantle_pressure_max_takes_the_profile_of_the_spider_structure(tmp_path):
    """The SPIDER structure leaves P_cmb at 0 and no mesh file; its interior profile gives the pressure."""
    assert mg.mantle_pressure_max({'P_cmb': 0.0}, str(tmp_path), 120.0e9) == 120.0e9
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
    with pytest.raises(mg.MeltingCurveRangeError, match='valid to 397.0 GPa'):
        mg.check_structure(dirs, {'P_cmb': 431.2e9}, _config('zalmoxis', 'Wolf_Bower+2018'))
    assert dirs['melting_curve_limits'] == limits
    assert mg.read_limits(str(tmp_path / 'none')) is None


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
    assert mg.structure_limits(_config('zalmoxis', 'my_curves')) == []
    assert mg.structure_limits(_config('dummy', 'my_curves', 'WolfBower2018:MgSiO3')) == []
    with pytest.raises(mg.MeltingCurveRangeError, match='valid to 299.0 GPa'):
        mg.check_structure({'output': str(tmp_path)}, {'P_cmb': 350.0e9}, tdep)
    derived = {'output': str(tmp_path), 'melting_curve_limits': []}
    with pytest.raises(mg.MeltingCurveRangeError, match='valid to 299.0 GPa'):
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
    with pytest.raises(mg.MeltingCurveRangeError, match='file limit'):
        adiabat.guard_melting_curves(_config('dummy', 'Wolf_Bower+2018'), pres, sol, liq)
    adiabat.guard_melting_curves(_config('dummy', 'Wolf_Bower+2018'), pres * 0.5, sol, liq)


def test_file_end_is_the_lower_last_row_of_the_pair(tmp_path):
    """The pair is valid to the lower of its 2 last rows; the readers hold the last value beyond it."""
    P = np.linspace(0.0, 120.0, 13) * GPA
    sol = _write_pt(tmp_path / 'solidus.dat', P[:11], 1500.0 + 10.0 * P[:11] / GPA)
    liq = _write_pt(tmp_path / 'liquidus.dat', P, 2000.0 + 10.0 * P / GPA)
    lim = mg.end_limit('cut', sol, liq)
    assert lim['check'] == mg.FILE_END
    assert lim['valid_to'] == pytest.approx(100.0 * GPA, rel=1e-12)
    assert lim['file'] == str(sol)
    with pytest.raises(
        mg.MeltingCurveRangeError, match=r'last row at 100.0 GPa in .*solidus.dat'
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
        _write_pt(tmp_path / 'liquidus.dat', P, 2000.0 + 10.0 * P / GPA),
    )
    pres = np.linspace(top_gpa, 0.0, 20) * GPA
    args = ('cut', paths, pres, 1500.0 + 0.0 * pres, 2000.0 + 0.0 * pres)
    if stops:
        with pytest.raises(mg.MeltingCurveRangeError, match=r'valid to 100.0 GPa \(file end'):
            mg.check_temperature_path(*args)
    else:
        mg.check_temperature_path(*args)
