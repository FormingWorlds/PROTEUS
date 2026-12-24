"""Tests of the core temperature table that a structure solve hands to Zalmoxis."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from proteus.interior_energetics.wrapper import _structure_core_table
from proteus.interior_struct.core_temperature import (
    core_temperature_table,
    structure_core_table,
)
from tests.interior_energetics.test_wrapper import _update_from_refs

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

ROW = {
    'M_core': 1.94e24,
    'P_center': 3.6e11,
    'R_core': 3.48e6,
    'P_cmb': 1.36e11,
    'T_cmb': 4300.0,
}


def _config(core_bc='energy_balance', alpha=1.35e-5, c_p=840.0):
    core = SimpleNamespace(alpha=alpha, c_p=c_p)
    return SimpleNamespace(
        interior_energetics=SimpleNamespace(
            aragog=SimpleNamespace(core_bc=core_bc, core_module=core)
        )
    )


def _gaussian(alpha=1.35e-5, c_p=840.0, **row):
    from aragog.core.profiles import GaussianCoreProfiles

    r = {**ROW, **row}
    return GaussianCoreProfiles.from_structure(
        m_core=r['M_core'],
        p_cen=r['P_center'],
        r_cmb=r['R_core'],
        p_cmb=r['P_cmb'],
        alpha=alpha,
        c_p=c_p,
    )


def _re_solve_case(tmp_path):
    """Config, dirs, SPIDER-ordered interior object and row of a due structure re-solve at 500 yr
    (deepest mantle T 3600 K, row T_cmb 4300 K)."""
    from unittest.mock import MagicMock

    from proteus.interior_energetics.common import Interior_t

    config = MagicMock()
    z = config.interior_struct.zalmoxis
    z.update_interval, z.update_min_interval, z.update_stale_ceiling = 100.0, 0.0, 0.0
    z.update_dtmagma_frac, z.update_dphi_abs, z.num_levels = 0.03, 0.05, 50
    z.mesh_max_shift, z.mesh_convergence_interval = 0.05, 10.0
    config.planet.temperature_mode = 'isothermal'
    config.interior_energetics.module = 'spider'
    config.interior_energetics.aragog = _config().interior_energetics.aragog
    (tmp_path / 'data').mkdir()
    dirs = {'output': str(tmp_path), 'spider': str(tmp_path), 'mesh_shift_active': False}
    interior_o = Interior_t(50)
    interior_o.radius = np.linspace(6.371e6, 3.504e6, 50)
    interior_o.temp = np.linspace(2000.0, 3600.0, 49)  # surface-first, as SPIDER stores it
    row = {**ROW, 'Time': 500.0, 'T_magma': 2000.0, 'Phi_global': 0.8, 'R_int': 6.371e6}
    row.update(gravity=9.81, M_int=5.972e24, M_int_target=5.972e24)
    return config, dirs, interior_o, row


def _live(t_core, profiles):
    """Interior object with an Aragog solver holding a core budget at ``t_core``."""
    solver = SimpleNamespace(
        _core_module_budget=SimpleNamespace(profiles=profiles),
        get_current_core_temperature=lambda: t_core,
    )
    return SimpleNamespace(aragog_solver=solver)


@pytest.mark.physics_invariant
def test_energy_balance_fits_a_gaussian_core_to_the_row_through_t_cmb():
    """Without a live Aragog core the table is the adiabat of a Gaussian core fitted to the row
    structure with the config alpha and c_p, through the row T_cmb: it starts at (P_cmb, T_cmb)
    and equals the table of the same fit built directly; another c_p gives another table."""
    p, t = _structure_core_table(_config(), SimpleNamespace(), dict(ROW))
    pr, tr = core_temperature_table(_gaussian(), 4300.0)
    assert np.array_equal(p, pr) and np.array_equal(t, tr)
    assert p[0] == pytest.approx(1.36e11, rel=1e-12) and t[0] == pytest.approx(
        4300.0, rel=1e-12
    )
    _, t2 = _structure_core_table(_config(c_p=420.0), SimpleNamespace(), dict(ROW))
    assert t2[-1] > t[-1] * 1.05


@pytest.mark.physics_invariant
def test_a_live_aragog_core_sets_the_table_through_its_own_temperature():
    """With core_bc = "core_module" and a live budget, the table is the adiabat of the budget
    profiles through the Aragog core temperature, not a fit to the row through T_cmb."""
    profiles = _gaussian(P_cmb=1.30e11)
    p, t = _structure_core_table(_config('core_module'), _live(5100.0, profiles), dict(ROW))
    pr, tr = core_temperature_table(profiles, 5100.0)
    assert np.array_equal(p, pr) and np.array_equal(t, tr)
    assert t[0] == pytest.approx(5100.0, rel=1e-12)
    assert p[0] == pytest.approx(1.30e11, rel=1e-12)


@pytest.mark.parametrize('case', ['anchor given', 'not core_module'])
def test_the_row_fit_is_used_with_an_anchor_or_without_core_module(case):
    """An explicit anchor (the start-up passes) or a core_bc other than core_module gives the
    Gaussian fit to the row, even when the interior object holds an Aragog budget."""
    live = _live(5100.0, _gaussian(P_cmb=1.30e11))
    if case == 'anchor given':
        p, t = _structure_core_table(_config('core_module'), live, dict(ROW), t_anchor=4800.0)
        anchor = 4800.0
    else:
        p, t = _structure_core_table(_config('energy_balance'), live, dict(ROW))
        anchor = 4300.0
    pr, tr = structure_core_table(_config(), dict(ROW), anchor)
    assert np.array_equal(p, pr) and np.array_equal(t, tr)
    assert t[0] == pytest.approx(anchor, rel=1e-12)  # the table starts at its anchor


def test_a_live_core_from_before_an_impact_does_not_set_the_table():
    """After an impact the live core keeps the pressures of the smaller planet until its refit.
    The table is then the Gaussian core of the grown planet through the row T_cmb."""
    live = _live(5100.0, _gaussian(P_center=2.4e11, P_cmb=0.8e11, M_core=1.2e24, R_core=3.0e6))
    live._core_refit_pending = {'t_pre': 5000.0}
    p, t = _structure_core_table(_config('core_module'), live, dict(ROW))
    pr, tr = core_temperature_table(_gaussian(), 4300.0)
    assert np.array_equal(p, pr) and np.array_equal(t, tr)
    live._core_refit_pending = None
    p, t = _structure_core_table(_config('core_module'), live, dict(ROW))
    assert (p[0], t[0]) == pytest.approx((0.8e11, 5100.0), rel=1e-12)


REFUSED = {'M_core': 1.94e24, 'R_core': 3.38e6, 'P_cmb': 1.42e11, 'P_center': 4.0e11}


def _refused_result():
    """Zalmoxis result with a denser core than the row: its centre lies past the row table."""
    core = {'r': np.array([0.0, REFUSED['R_core']]), 'P': np.array([4.0e11, REFUSED['P_cmb']])}
    return {'cmb_mass': REFUSED['M_core'], 'core': core, 'pressure': np.array([4.0e11, 1.0e7])}


@pytest.mark.physics_invariant
@pytest.mark.parametrize('refusals', [1, 2])
def test_a_core_past_its_table_gets_one_solve_on_the_table_of_its_own_structure(
    tmp_path, refusals
):
    """A solve whose core lies past the core table is repeated once, on the table fitted to the
    refused structure through the same T_cmb; this table reaches its central pressure. When the
    second solve is refused too, the previous structure stays and one failure is counted."""
    from unittest.mock import patch

    from proteus.interior_struct.core_temperature import CoreTableRangeError

    config, dirs, interior_o, row = _re_solve_case(tmp_path)
    tables = []

    def solve(config, outdir, hf_row, core_temperature_arrays, **kwargs):
        tables.append(core_temperature_arrays)
        if len(tables) <= refusals:
            raise CoreTableRangeError('core past the table', _refused_result())
        hf_row.update(M_int=5.972e24, M_int_target=5.972e24, R_int=6.36e6, P_cmb=1.6e11)
        return (3.504e6, 'mesh.dat')

    with (
        patch('proteus.interior_struct.zalmoxis.zalmoxis_solver', side_effect=solve),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
        patch('proteus.interior_energetics.spider.blend_mesh_files', return_value=0.0),
    ):
        _update_from_refs(dirs, config, row, interior_o, 0.0, 2000.0, 0.8)
    assert len(tables) == 2
    want = structure_core_table(_config(), {**ROW, **REFUSED}, 4300.0)
    np.testing.assert_array_equal(tables[1], want)
    assert tables[0][0][-1] < 0.95 * REFUSED['P_center'] < tables[1][0][-1]
    assert interior_o.zalmoxis_fail_count == refusals - 1
    assert interior_o.structure_stale is (refusals == 2)
    if refusals == 1:
        assert interior_o.structure_core_table is tables[1]
    else:
        assert interior_o.structure_core_table is None
    assert row['R_int'] == pytest.approx(6.36e6 if refusals == 1 else 6.371e6, rel=1e-12)
    assert row['R_core'] == pytest.approx(ROW['R_core'], rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('case', ['accepted', 'mass off', 'radius rise'])
def test_the_stored_core_table_is_that_of_the_structure_of_the_row(tmp_path, monkeypatch, case):
    """A solve that misses the mass target by 1 %, or whose radius rises while the mantle cools
    on a super-liquidus start, is not taken over: the row keeps its structure, and the stored
    core table stays that of this structure. An accepted solve stores its own table."""
    from unittest.mock import patch

    config, dirs, interior_o, row = _re_solve_case(tmp_path)
    interior_o.structure_core_table = kept = np.array([[1.36e11, 3.6e11], [4000.0, 5000.0]])
    radius = 6.40e6 if case == 'radius rise' else 6.36e6
    mass = 5.972e24 * (0.99 if case == 'mass off' else 1.0)
    monkeypatch.setattr(
        'proteus.interior_energetics.wrapper._use_superliquidus_adiabat_ic', lambda c: True
    )

    def solve(config, outdir, hf_row, **kwargs):
        hf_row.update(M_int=mass, M_int_target=5.972e24, R_int=radius)
        return (3.504e6, 'mesh.dat')

    with (
        patch('proteus.interior_struct.zalmoxis.zalmoxis_solver', side_effect=solve) as solver,
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
        patch('proteus.interior_energetics.spider.blend_mesh_files', return_value=0.0),
    ):
        _update_from_refs(dirs, config, row, interior_o, 0.0, 2000.0, 0.9)
    solved_on = solver.call_args.kwargs['core_temperature_arrays']
    # the solve starts from T_cmb of the row, not from the 4000 K of the stored table
    assert solved_on[1][0] == pytest.approx(ROW['T_cmb'], rel=1e-12)
    accepted = case == 'accepted'
    assert interior_o.structure_core_table is (solved_on if accepted else kept)
    assert row['R_int'] == (6.36e6 if accepted else 6.371e6)


def _without_a_core(case):
    """Refused result that gives no core for a second table."""
    result = _refused_result()
    if case == 'missing':
        del result['core']
    elif case == 'none':
        result['core'] = None
    elif case == 'empty':
        result['core'] = {}
    elif case == 'nan pressure':
        result['core']['P'][-1] = np.nan
    elif case == 'no fit':  # the pressure rises outward, which no Gaussian core has
        result['core']['P'][-1] = 5.0e11
    return result


@pytest.mark.physics_invariant
@pytest.mark.parametrize('case', ['missing', 'none', 'empty', 'nan pressure', 'no fit'])
def test_a_refused_structure_without_a_usable_core_is_a_failed_solve(tmp_path, case):
    """When the refused structure gives no core for a second table, the solve counts as failed:
    the previous structure stays, one failure is counted and no other error stops the run. The
    error has a structure only when its core is complete and finite."""
    from unittest.mock import patch

    from proteus.interior_struct.core_temperature import CoreTableRangeError

    config, dirs, interior_o, row = _re_solve_case(tmp_path)
    error = CoreTableRangeError('core past the table', _without_a_core(case))
    assert (error.structure is None) == (case != 'no fit')
    with patch('proteus.interior_struct.zalmoxis.zalmoxis_solver', side_effect=error) as solver:
        _update_from_refs(dirs, config, row, interior_o, 0.0, 2000.0, 0.8)
    assert solver.call_count == 1
    assert interior_o.zalmoxis_fail_count == 1 and interior_o.structure_stale is True
    assert (row['R_int'], row['R_core']) == (6.371e6, ROW['R_core'])


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('row_t_cmb', 'anchor'), [(0.0, 'deepest'), (None, 'deepest'), (4300.0, 4300.0)]
)
def test_a_re_solve_anchors_the_table_at_the_row_t_cmb_or_the_deepest_mantle_t(
    tmp_path, row_t_cmb, anchor
):
    """A structure re-solve anchors the core table at the row T_cmb; a row without a positive
    T_cmb (a dummy interior writes none) takes the deepest temperature of the mantle profile
    it hands to Zalmoxis, as the start-up passes do."""
    from unittest.mock import patch

    config, dirs, interior_o, row = _re_solve_case(tmp_path)
    if row_t_cmb is None:
        del row['T_cmb']
    else:
        row['T_cmb'] = row_t_cmb

    def solve(config, outdir, hf_row, **kwargs):
        hf_row['M_int'] = hf_row['M_int_target'] = 5.972e24
        return (3.504e6, 'mesh.dat')

    with (
        patch('proteus.interior_struct.zalmoxis.zalmoxis_solver', side_effect=solve) as solver,
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
        patch('proteus.interior_energetics.spider.blend_mesh_files', return_value=0.0),
    ):
        _update_from_refs(dirs, config, row, interior_o, 0.0, 2000.0, 0.8)
    kw = solver.call_args.kwargs
    want = kw['temperature_arrays'][1][0] if anchor == 'deepest' else anchor
    assert want == pytest.approx(3600.0 if anchor == 'deepest' else 4300.0, rel=1e-12)
    p, t = kw['core_temperature_arrays']
    assert t[0] == pytest.approx(want, rel=1e-12)
    assert p[0] == pytest.approx(ROW['P_cmb'], rel=1e-9)


@pytest.mark.parametrize(
    'error', [ValueError('bad anchor'), KeyError('M_core'), RuntimeError('fit')]
)
def test_a_core_table_error_in_a_re_solve_stops_the_run(tmp_path, monkeypatch, error):
    """A core temperature table that cannot be built stops a structure re-solve with that error,
    before the solver runs, instead of the fallback to the previous structure; a RuntimeError,
    which the fallback catches from the solve, also stops the run when the builder raises it."""
    from unittest.mock import patch

    import proteus.interior_energetics.wrapper as wrapper_mod

    def broken(*a, **k):
        raise error

    monkeypatch.setattr(wrapper_mod, '_structure_core_table', broken)
    config, dirs, interior_o, row = _re_solve_case(tmp_path)
    with (
        patch('proteus.interior_struct.zalmoxis.zalmoxis_solver') as solver,
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
    ):
        with pytest.raises(type(error)):
            _update_from_refs(dirs, config, row, interior_o, 0.0, 2000.0, 0.8)
    assert solver.call_count == 0
    assert interior_o.zalmoxis_fail_count == 0
