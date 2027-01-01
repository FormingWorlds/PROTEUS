"""Unit tests for the core_module core state across a giant-impact re-melt."""

from __future__ import annotations

import re
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from aragog.solver.entropy_solver import EntropySolver
from scipy import constants
from scipy.integrate import cumulative_trapezoid, trapezoid

from proteus.interior_energetics.aragog_core_impact import (
    core_call_heat,
    lift_core_again,
    refit_core_at_reset,
    remelt_core_module,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

STRUCT = dict(M_core=2.06e24, P_center=3.81e11, P_cmb=1.38e11)
MESH = dict(r_cmb=3.508e6, p_cmb=1.057e11)


class _Budget:
    """Stub budget: heat content linear in T with a profile-dependent slope and offset."""

    def __init__(self, slope, offset, m_core=STRUCT['M_core'], p_cen=STRUCT['P_center']):
        self.slope, self.offset = slope, offset
        # The slope stands for the profile: 2 stubs of one slope are one core.
        self.profiles = SimpleNamespace(
            enclosed_mass=lambda r: m_core,
            pressure=lambda r: p_cen,
            rho_cen=0.0,
            length_scale=slope,
            r_cmb=MESH['r_cmb'],
            p_cmb=MESH['p_cmb'],
        )

    def heat_content(self, t):
        return self.slope * t + self.offset


class _Solver(SimpleNamespace):
    """Solver stand-in: _cache_bc_constants rebuilds the budget from the params."""

    structure_pressure_cmb = EntropySolver.structure_pressure_cmb
    _solved_pressure_cmb = None

    def _cache_bc_constants(self):
        self.rebuilds += 1
        params = self.parameters.boundary_conditions.core_module_params
        self._core_module_budget = SimpleNamespace(
            profiles=SimpleNamespace(
                rho_cen=params['rho_cen'], length_scale=params['length_scale']
            )
        )


def _solver(t_basal=6089.0):
    params = {
        'alpha': 1.35e-5,
        'c_p': 840.0,
        'rho_cen': 12000.0,
        'length_scale': 7.0e6,
        'fit_profile': False,
        'q_radio': 0.0,
        'ra_crit_cmb': 450.0,
    }
    seen = []
    eos = SimpleNamespace(temperature=lambda p, s: seen.append((p, s)) or np.array([t_basal]))
    solver = _Solver(
        parameters=SimpleNamespace(
            boundary_conditions=SimpleNamespace(core_module_params=params)
        ),
        _core_module_budget=_Budget(1.6e27, 2.0e29),
        _r_basic_flat=np.array([MESH['r_cmb'], 3.6e6]),
        _P_basic_flat=np.array([MESH['p_cmb'], 1.0e11]),
        entropy_eos=eos,
        rebuilds=0,
    )
    return solver, params, seen


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('t_pre', 't_basal', 't_expected'),
    [(5091.0, 6089.0, 6089.0), (5600.0, 5200.0, 5600.0)],
    ids=['basal_hotter', 'core_hotter'],
)
def test_the_remelt_lifts_the_core_and_defers_the_refit(t_pre, t_basal, t_expected):
    """T_core after the impact is max(kept, basal), with T_basal the bottom entropy at
    P_cmb; the refit and the booking wait for the reset, so no column changes yet."""
    solver, _, seen = _solver(t_basal)
    hf_row = dict(STRUCT, step_dE_impact_J=5.0e28, step_dE_impact_core_J=0.0)
    interior_o = SimpleNamespace()
    t_new = remelt_core_module(hf_row, interior_o, solver, t_pre, 3123.4)
    assert t_new == pytest.approx(t_expected, rel=1e-15)
    assert seen == [(pytest.approx(STRUCT['P_cmb']), pytest.approx(3123.4))]
    pending = interior_o._core_refit_pending
    assert (pending['t_pre'], pending['t_new']) == (t_pre, pytest.approx(t_expected))
    assert pending['budget'] is solver._core_module_budget
    assert hf_row == dict(STRUCT, step_dE_impact_J=5.0e28, step_dE_impact_core_J=0.0)


def test_a_chain_of_remelts_keeps_the_first_start_and_the_last_lift():
    """Two impacts before a reset keep the first pre-impact temperature and budget and
    the last lifted temperature, so the reset books the chain once."""
    solver, _, _ = _solver(6089.0)
    interior_o = SimpleNamespace()
    t1 = remelt_core_module(dict(STRUCT), interior_o, solver, 5091.0, 3100.0)
    first_budget = solver._core_module_budget
    solver._core_module_budget = _Budget(9.9e27, 0.0)
    solver.entropy_eos = SimpleNamespace(temperature=lambda p, s: np.array([6300.0]))
    t2 = remelt_core_module(dict(STRUCT), interior_o, solver, t1, 3100.0)
    pending = interior_o._core_refit_pending
    assert (pending['t_pre'], pending['t_new']) == (5091.0, pytest.approx(t2))
    assert t2 == pytest.approx(6300.0)
    assert pending['budget'] is first_budget


@pytest.mark.physics_invariant
def test_a_repeated_lift_starts_from_the_core_before_the_last_impact():
    """The lift at the CMB pressure of a later structure solve replaces the first one: a core
    that a too high pressure had lifted to 6300 K goes back to the 6089 K of the bottom cell at
    the new one, never below its 5091 K before the impact. The solver starts from this value."""
    solver, _, seen = _solver(6300.0)
    calls = []
    solver.set_initial_core_temperature = lambda t: calls.append(('T_core', t))
    solver.set_initial_entropy = lambda s: calls.append(('S', s))
    entropy = np.array([3123.4, 3200.0])
    interior_o = SimpleNamespace(aragog_solver=solver, _last_entropy=entropy)
    remelt_core_module(dict(STRUCT), interior_o, solver, 5091.0, 3123.4)
    budget = interior_o._core_refit_pending['budget']
    for t_basal, t_core in ((6089.0, 6089.0), (4900.0, 5091.0)):
        solver.entropy_eos.temperature = lambda p, s, t=t_basal: (
            seen.append((p, s)) or np.array([t])
        )
        lift_core_again(dict(STRUCT, P_cmb=1.2e11), interior_o)
        assert calls == [('T_core', t_core), ('S', entropy)]
        assert seen[-1] == (1.2e11, 3123.4)
        pending = interior_o._core_refit_pending
        assert (pending['t_pre'], pending['t_new']) == (5091.0, t_core)
        assert pending['budget'] is budget
        calls.clear()
    # The core of a second impact is not colder after it than the 6100 K it had before it
    remelt_core_module(dict(STRUCT), interior_o, solver, 6100.0, 3123.4)
    lift_core_again(dict(STRUCT, P_cmb=1.2e11), interior_o)
    assert calls == [('T_core', 6100.0), ('S', entropy)]
    pending = interior_o._core_refit_pending
    assert (pending['t_pre'], pending['t_new']) == (5091.0, 6100.0)


def test_no_lift_is_repeated_without_a_pending_refit():
    """A core without its own temperature, or one that is refitted already, stays as it is."""
    interior_o = SimpleNamespace(aragog_solver=None, _core_refit_pending=None)
    row = dict(STRUCT)
    lift_core_again(row, interior_o)
    assert vars(interior_o) == {'aragog_solver': None, '_core_refit_pending': None}
    assert row == STRUCT


@pytest.mark.parametrize('bad', ['core', 'basal'])
def test_a_non_finite_temperature_raises_before_anything_is_pending(bad):
    """A NaN core or basal temperature stops the re-melt and leaves no pending refit."""
    solver, _, _ = _solver(float('nan') if bad == 'basal' else 6089.0)
    interior_o = SimpleNamespace()
    t_pre = float('nan') if bad == 'core' else 5091.0
    with pytest.raises(ValueError, match='not finite'):
        remelt_core_module(dict(STRUCT), interior_o, solver, t_pre, 3100.0)
    assert getattr(interior_o, '_core_refit_pending', None) is None


def test_the_reset_refit_does_nothing_without_a_pending_impact():
    """A reset without a preceding impact leaves the profile, the budget and the row."""
    solver, params, _ = _solver()
    before, budget = dict(params), solver._core_module_budget
    with patch('aragog.core.fit_gaussian_core_profiles') as fit_mock:
        refit_core_at_reset(dict(STRUCT), SimpleNamespace(), solver)
    fit_mock.assert_not_called()
    assert params == before
    assert solver._core_module_budget is budget


def _reset_refit(new):
    solver, params, _ = _solver()
    old = solver._core_module_budget
    pending = {'t_pre': 5091.0, 't_new': 6089.0, 'budget': old}
    interior_o = SimpleNamespace(_core_refit_pending=pending)
    fit = SimpleNamespace(rho_cen=12345.0, length_scale=7.1e6)
    with (
        patch('aragog.core.fit_gaussian_core_profiles', return_value=fit) as fit_mock,
        patch('aragog.core.build_core_module_budget', return_value=new) as build_mock,
    ):
        refit_core_at_reset(dict(STRUCT), interior_o, solver)
    return solver, params, interior_o, old, fit_mock, build_mock


@pytest.mark.physics_invariant
def test_the_reset_refit_uses_the_solver_mesh_and_books_only_the_lift():
    """The refit fits M_core and P_center at the solver's own CMB radius and pressure,
    books the lift under the refitted profile, E_new(T_new) - E_new(T_pre), and records
    the refit term E_new(T_pre) - E_old(T_pre) apart. Booking E_new(T_new) - E_old(T_pre)
    instead would add the refit term, 5.2e29 J here."""
    new = _Budget(1.8e27, -3.0e29)
    solver, params, interior_o, old, fit_mock, build_mock = _reset_refit(new)
    lift = new.heat_content(6089.0) - new.heat_content(5091.0)
    refit = new.heat_content(5091.0) - old.heat_content(5091.0)
    assert interior_o._core_impact_booked == (pytest.approx(lift), pytest.approx(refit))
    assert abs(refit) > 5.0e29
    assert fit_mock.call_args.kwargs == dict(
        m_core=STRUCT['M_core'],
        p_cen=STRUCT['P_center'],
        r_cmb=MESH['r_cmb'],
        p_cmb=MESH['p_cmb'],
        alpha=1.35e-5,
        c_p=840.0,
    )
    assert build_mock.call_args.kwargs == dict(
        r_cmb=MESH['r_cmb'], p_cmb_fallback=MESH['p_cmb']
    )
    assert 'q_radio' not in build_mock.call_args.args[0]
    assert (params['rho_cen'], params['length_scale']) == (12345.0, 7.1e6)
    assert solver.rebuilds == 1
    assert solver._core_module_budget.profiles.rho_cen == pytest.approx(12345.0)
    assert interior_o._frozen_core_m_core == pytest.approx(STRUCT['M_core'])
    assert interior_o._core_refit_pending is None


@pytest.mark.parametrize('failure', ['fit', 'budget', 'heat_nan'])
def test_a_failed_reset_refit_changes_nothing(failure):
    """A fit or budget error, or a non-finite heat change, raises with the params, the
    solver budget and the pending refit untouched and nothing booked."""
    new = _Budget(float('nan') if failure == 'heat_nan' else 1.8e27, -3.0e29)
    solver, params, _ = _solver()
    old = solver._core_module_budget
    pending = {'t_pre': 5091.0, 't_new': 6089.0, 'budget': old}
    interior_o = SimpleNamespace(_core_refit_pending=pending)
    before = dict(params)
    fit = SimpleNamespace(rho_cen=12345.0, length_scale=7.1e6)
    fit_kw = (
        {'side_effect': ValueError('p_cen too low')}
        if failure == 'fit'
        else {'return_value': fit}
    )
    build_kw = (
        {'side_effect': ValueError('r_peak')} if failure == 'budget' else {'return_value': new}
    )
    with (
        patch('aragog.core.fit_gaussian_core_profiles', **fit_kw),
        patch('aragog.core.build_core_module_budget', **build_kw),
        pytest.raises(ValueError),
    ):
        refit_core_at_reset(dict(STRUCT), interior_o, solver)
    assert params == before
    assert solver._core_module_budget is old
    assert interior_o._core_refit_pending is pending
    assert getattr(interior_o, '_core_impact_booked', None) is None


@pytest.mark.parametrize('stale', ['budget', 'length_scale'])
def test_a_rebuilt_budget_without_the_refit_profile_raises(stale):
    """If the solver's rebuilt budget does not carry the refitted profile (the params the
    solver reads are not the ones updated, or only the central density matches), the
    refit stops loudly."""
    solver, params, _ = _solver()
    if stale == 'budget':
        solver._cache_bc_constants = lambda: None
    else:
        solver._cache_bc_constants = lambda: setattr(
            solver,
            '_core_module_budget',
            SimpleNamespace(profiles=SimpleNamespace(rho_cen=12345.0, length_scale=7.0e6)),
        )
    pending = {'t_pre': 5091.0, 't_new': 6089.0, 'budget': solver._core_module_budget}
    interior_o = SimpleNamespace(_core_refit_pending=pending)
    fit = SimpleNamespace(rho_cen=12345.0, length_scale=7.1e6)
    with (
        patch('aragog.core.fit_gaussian_core_profiles', return_value=fit),
        patch('aragog.core.build_core_module_budget', return_value=_Budget(1.8e27, -3.0e29)),
        pytest.raises(ValueError, match='refitted core profile'),
    ):
        refit_core_at_reset(dict(STRUCT), interior_o, solver)
    assert params['rho_cen'] == pytest.approx(12345.0)


@pytest.mark.physics_invariant
def test_core_call_heat_adds_the_jump_since_the_last_call_and_removes_the_source(caplog):
    """The core's heat change over a call is the capacity integral net of its internal
    source, plus the jump of the heat content since the last kept call; a continuous
    T_core under the same budget adds no jump, and a budget that changed at a continuous
    T_core (capacity 1.9e27 to 2.0e27 J K-1 at 6000 K) adds the difference of the two
    heat contents. A new budget object for the same profile and CMB, which Aragog builds
    when its parameter set changes form, is not a change: no heat content is evaluated,
    which a stratified budget does not give. The start state carries two shell cells of
    a stratified core after T_core, which the jump must not read."""
    budget = _Budget(2.0e27, 0.0)
    solver = SimpleNamespace(
        _S0=np.array([3000.0, -1e-5, 6124.0, 6130.0, 6150.0]),
        _n_stag=1,
        _core_module_budget=budget,
        _core_module_q_radio=1.0e12,
    )
    out = SimpleNamespace(step_dE_core_J=-4.0e29, T_core=6000.0, dt_actual=10.0)
    interior_o = SimpleNamespace(_core_t_end=5153.0, aragog_solver=solver)
    with caplog.at_level('DEBUG', logger='fwl.proteus.interior_energetics.aragog_core_impact'):
        heat = core_call_heat(out, interior_o, lift=1.9e30)
    jump = 2.0e27 * (6124.0 - 5153.0)
    assert heat == pytest.approx(-4.0e29 - 1.0e12 * 10.0 * 3.15576e7 + jump, rel=1e-12)
    logged = float(re.search(r'difference (\S+) J', caplog.text).group(1))
    assert logged == pytest.approx(jump - 1.9e30, rel=1e-12)
    # The caller moves the end of the last call when the row is kept.
    assert interior_o._core_t_end == pytest.approx(5153.0, rel=1e-15)
    solver._S0[2], interior_o._core_t_end = 6000.0, 6000.0
    heat = core_call_heat(out, interior_o)
    assert heat == pytest.approx(-4.0e29 - 3.15576e20, rel=1e-12)
    interior_o._core_budget_end = _Budget(1.9e27, 0.0)
    heat = core_call_heat(out, interior_o)
    assert heat == pytest.approx(-4.0e29 - 3.15576e20 + 0.1e27 * 6000.0, rel=1e-12)
    same_core = _Budget(2.0e27, 0.0)
    same_core.heat_content = budget.heat_content = None  # as a stratified budget: not callable
    interior_o._core_budget_end = same_core
    assert core_call_heat(out, interior_o) == pytest.approx(-4.0e29 - 3.15576e20, rel=1e-12)


class _RealSolver(SimpleNamespace):
    """Solver stand-in that builds its budget as Aragog does: from the live params with
    the solver-only keys taken out, on its own CMB radius and pressure."""

    structure_pressure_cmb = EntropySolver.structure_pressure_cmb
    _solved_pressure_cmb = None

    def _cache_bc_constants(self):
        from aragog.core import build_core_module_budget

        params = dict(self.parameters.boundary_conditions.core_module_params)
        self._core_module_q_radio = float(params.pop('q_radio'))
        params.pop('ra_crit_cmb')
        self._core_module_budget = build_core_module_budget(
            params,
            r_cmb=float(self._r_basic_flat[0]),
            p_cmb_fallback=self.structure_pressure_cmb,
        )


def _secular_capacity(rho_cen, length, r_cmb, linear=False, alpha=1.35e-5, c_p=840.0):
    """Core heat per kelvin of CMB temperature [J K-1] and core mass [kg] of a Gaussian
    density on its adiabat, by the trapezoid rule with the G of aragog (scipy);
    ``linear`` takes gravity linear in radius in place of G M(r) / r^2."""
    r = np.linspace(0.0, r_cmb, 20001)
    shell = 4.0 * np.pi * r**2 * rho_cen * np.exp(-((r / length) ** 2))
    if linear:
        g = 4.0 * np.pi / 3.0 * constants.G * rho_cen * r
    else:
        mass = cumulative_trapezoid(shell, r, initial=0.0)
        g = np.divide(constants.G * mass, r**2, out=np.zeros_like(r), where=r > 0)
    psi = cumulative_trapezoid(g, r, initial=0.0)
    ratio = np.exp(alpha * (psi[-1] - psi) / c_p)
    return c_p * trapezoid(shell * ratio, r), trapezoid(shell, r)


@pytest.mark.physics_invariant
def test_a_real_refit_books_the_lift_the_next_call_measures(caplog):
    """With the real profile fit and budget, the full config parameter set and the
    pre- and post-impact structure of a 0.05 M_E giant impact: the reset refit books a lift
    and a refit term, and the next call measures their sum again as the jump of the heat
    content from the pre-impact budget to the refitted one; with the current budget on both
    sides the jump is the lift alone, and the pre-impact budget alone would measure a jump
    different by more than 1e28 J. Lift and refit
    equal an independent quadrature of the adiabat with the exact gravity of the fitted
    density; the adiabat of gravity linear in radius gives a lift 2 percent higher."""

    from proteus.config._interior import AragogCoreModule
    from proteus.interior_energetics.aragog_core import config_core_params

    params = config_core_params(AragogCoreModule())
    params.update(m_core=1.891516e24, p_cen=3.413884e11)
    solver = _RealSolver(
        parameters=SimpleNamespace(
            boundary_conditions=SimpleNamespace(core_module_params=params)
        ),
        _r_basic_flat=np.array([3.409098e6, 3.5e6]),
        _P_basic_flat=np.array([1.029895e11, 1.0e11]),
        entropy_eos=SimpleNamespace(temperature=lambda p, s: np.array([6124.36])),
    )
    solver._cache_bc_constants()
    old = solver._core_module_budget
    params.update(
        rho_cen=float(old.profiles.rho_cen), length_scale=float(old.profiles.length_scale)
    )
    params.update(fit_profile=False)
    del params['m_core'], params['p_cen']
    interior_o = SimpleNamespace(_core_t_end=5940.16)
    remelt_core_module(dict(STRUCT, P_cmb=1.057153e11), interior_o, solver, 5940.16, 3100.0)
    solver._r_basic_flat = np.array([3.508037e6, 3.6e6])
    solver._solved_pressure_cmb = 1.057153e11  # only the mantle gains 1,000 bar
    solver._P_basic_flat = np.array([solver._solved_pressure_cmb + 1.0e8, 1.0e11])  # Pa
    solver._cache_bc_constants()
    hf_row = dict(M_core=2.055439e24, P_center=3.608753e11)
    with caplog.at_level('INFO', logger='fwl.proteus.interior_energetics.aragog_core_impact'):
        refit_core_at_reset(hf_row, interior_o, solver)
    assert 'P_cmb 1.057153e+11 Pa' in caplog.text
    profiles = solver._core_module_budget.profiles
    assert profiles.p_cmb == pytest.approx(1.057153e11, rel=1e-15)
    assert profiles.pressure(0.0) == pytest.approx(3.608753e11, rel=1e-6)
    lift, refit = interior_o._core_impact_booked
    solver._S0, solver._n_stag = np.array([3100.0, 0.0, 6124.36]), 1
    out = SimpleNamespace(step_dE_core_J=0.0, T_core=6100.0, dt_actual=0.0)
    interior_o.aragog_solver = solver
    assert core_call_heat(out, interior_o) == pytest.approx(lift, rel=1e-15)
    interior_o._core_budget_end = old
    assert core_call_heat(out, interior_o) == pytest.approx(lift + refit, rel=1e-13)
    # Above onset the lift is dT times the secular capacity, M_core c_p times the mass-weighted
    # mean of T / T_cmb on the adiabat (1.156 here).
    new = solver._core_module_budget.profiles
    cap, mass = _secular_capacity(float(new.rho_cen), float(new.length_scale), 3.508037e6)
    cap_old, _ = _secular_capacity(
        float(old.profiles.rho_cen), float(old.profiles.length_scale), 3.409098e6
    )
    assert mass == pytest.approx(2.055439e24, rel=1e-6)
    assert lift == pytest.approx(cap * (6124.36 - 5940.16), rel=1e-8)
    assert refit == pytest.approx(5940.16 * (cap - cap_old), rel=1e-8)
    assert 1.1 < lift / (2.055439e24 * 840.0 * (6124.36 - 5940.16)) < 1.3
    cap_linear, _ = _secular_capacity(
        float(new.rho_cen), float(new.length_scale), 3.508037e6, linear=True
    )
    assert cap_linear * (6124.36 - 5940.16) == pytest.approx(1.022 * lift, rel=2e-3)
    assert abs((old.heat_content(6124.36) - old.heat_content(5940.16)) - lift) > 1.0e28


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_an_impact_after_a_skipped_call_adds_its_core_heat_to_the_booking():
    """Impact A, its refit at the next reset, a call that is skipped (nothing committed),
    impact B and its refit: the booking holds the lift and the refit of both, and the
    next kept call measures their sum as the jump of the heat content from the budget
    before A to the budget after B. A booking of impact B alone would leave the heat of
    impact A in the ledger for the rest of the run."""

    from proteus.config._interior import AragogCoreModule
    from proteus.interior_energetics.aragog_core import config_core_params

    params = config_core_params(AragogCoreModule())
    params.update(m_core=1.891516e24, p_cen=3.413884e11)
    t_basal = [6124.36]
    solver = _RealSolver(
        parameters=SimpleNamespace(
            boundary_conditions=SimpleNamespace(core_module_params=params)
        ),
        _r_basic_flat=np.array([3.409098e6, 3.5e6]),
        _P_basic_flat=np.array([1.029895e11, 1.0e11]),
        entropy_eos=SimpleNamespace(temperature=lambda p, s: np.array(t_basal)),
    )
    solver._cache_bc_constants()
    old = solver._core_module_budget
    params.update(
        rho_cen=float(old.profiles.rho_cen),
        length_scale=float(old.profiles.length_scale),
        fit_profile=False,
    )
    del params['m_core'], params['p_cen']
    interior_o = SimpleNamespace(_core_t_end=5940.16, _core_budget_end=old)

    def impact(t_pre, structure):
        r_cmb, p_cmb, m_core, p_cen = structure
        remelt_core_module(dict(STRUCT, P_cmb=p_cmb), interior_o, solver, t_pre, 3100.0)
        solver._r_basic_flat, solver._P_basic_flat = (
            np.array([r_cmb, 3.7e6]),
            np.array([p_cmb, 1.0e11]),
        )
        solver._cache_bc_constants()
        refit_core_at_reset(dict(M_core=m_core, P_center=p_cen), interior_o, solver)

    impact(5940.16, (3.508037e6, 1.057153e11, 2.055439e24, 3.608753e11))
    first = interior_o._core_impact_booked
    t_basal[0] = 6230.0
    impact(6124.36, (3.566e6, 1.085e11, 2.16e24, 3.80e11))
    lift, refit = interior_o._core_impact_booked
    assert lift > first[0] > 1.0e29 and refit > first[1] > 1.0e29

    solver._S0, solver._n_stag = np.array([3100.0, 0.0, 6230.0]), 1
    interior_o.aragog_solver = solver
    out = SimpleNamespace(step_dE_core_J=0.0, T_core=6200.0, dt_actual=0.0)
    assert core_call_heat(out, interior_o) == pytest.approx(lift + refit, rel=1e-12)
