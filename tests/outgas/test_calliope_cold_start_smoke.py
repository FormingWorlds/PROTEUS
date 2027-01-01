"""Smoke test: a real CALLIOPE cold start through PROTEUS is reproducible.

``calc_surface_pressures`` runs CALLIOPE's real equilibrium solver from a
cold start (no previous pressures). CALLIOPE starts from a root search in log
pressure, which draws nothing from the global ``np.random``. Where that search
finds no start, or the solve from its start does not converge, CALLIOPE draws
random starts from the global stream and its root moves within the solver
tolerance with the draw, so the wrapper seeds the stream.
The tests of the random starts switch the root search off.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip('calliope')

from proteus.escape.common import mass_threshold
from proteus.interior_chem.redox import IW_BUFFER
from proteus.outgas.calliope import calc_surface_pressures
from proteus.outgas.common import RETURN_FACTOR
from proteus.utils.constants import element_list, noble_gases, vol_list
from tests.outgas._calliope_helpers import (  # noqa: F401
    _cold_start_config,
    _restore_global_rng,
    _surface_pressure_hf_row,
    _without_root_search,
)

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]


def _trace_draws(monkeypatch):
    """Record each random start that CALLIOPE draws in fixed-offset solves."""
    import calliope.solve as calliope_solve

    real, draws = calliope_solve.get_initial_pressures, []
    monkeypatch.setattr(
        calliope_solve,
        'get_initial_pressures',
        lambda *a, **k: draws.append(real(*a, **k)) or draws[-1],
    )
    return draws


def _trace_o_budget_limits(monkeypatch):
    """Record the attempt limit of each oxygen-budget solve."""
    import proteus.outgas.calliope as wrapper

    real, limits = wrapper.equilibrium_atmosphere_authoritative_O, []
    monkeypatch.setattr(
        wrapper,
        'equilibrium_atmosphere_authoritative_O',
        lambda *a, **k: limits.append(k['nguess']) or real(*a, **k),
    )
    return limits


def _cold_start(caller_seed, config=None):
    hf_row = _surface_pressure_hf_row()
    np.random.set_state(np.random.RandomState(caller_seed).get_state())
    calc_surface_pressures({'output': '/tmp/test'}, config or _cold_start_config(), hf_row)
    return hf_row


@pytest.mark.physics_invariant
@pytest.mark.parametrize('source', ['user_constant', 'from_O_budget'])
def test_oxygen_total_is_the_sum_in_gas_and_melt(source, tmp_path):
    """At fixed fO2 or fixed oxygen mass, the gas and melt account for all oxygen [kg]."""
    config = _cold_start_config()
    config.planet.fO2_source = source
    row = _surface_pressure_hf_row()
    budget = row['O_kg_total']

    calc_surface_pressures({'output': str(tmp_path)}, config, row)

    assert row['outgas_converged'] > 0
    assert row['O_kg_atm'] > 0 and row['O_kg_liquid'] > 0
    if source == 'from_O_budget':
        assert row['O_kg_total'] == budget
    assert row['O_kg_atm'] + row['O_kg_liquid'] == pytest.approx(
        row['O_kg_total'], rel=config.outgas.solver_rtol
    )


def test_real_cold_start_is_identical_for_any_caller_rng_state(monkeypatch):
    """Two real cold starts under different caller RNG states agree in every
    copied value, from the root search and from random starts; random starts
    without the wrapper's seed do not (negative control). The count of draws
    shows which kind of start the solves used.

    The seeded root lies within 5 x solver_rtol of the root of the search and of
    the two unseeded ones: each root closes the mass balance only to solver_rtol,
    so two valid roots can differ by more than solver_rtol. A sanity bound on the
    seed, not the physics.
    """
    draws = _trace_draws(monkeypatch)
    a, b = _cold_start(1), _cold_start(2)
    assert a['P_surf'] > 0.0
    assert [k for k in a if a[k] != b[k]] == []
    assert draws == []

    _without_root_search(monkeypatch)
    c, d = _cold_start(1), _cold_start(2)
    assert len(draws) >= 2
    assert [k for k in c if c[k] != d[k]] == []

    monkeypatch.setattr(np.random, 'seed', lambda *a, **k: None)
    e, f = _cold_start(1), _cold_start(2)
    assert e['P_surf'] != f['P_surf']
    for other in (a, e, f):
        assert c['P_surf'] == pytest.approx(
            other['P_surf'], rel=5 * _cold_start_config().outgas.solver_rtol
        )


def test_cold_start_with_helium_is_identical_for_any_caller_rng_state(monkeypatch):
    """With He active a random start also draws the He pressure from the global
    stream; two caller RNG states give identical rows with and without the root search."""
    config = _cold_start_config({'He': True}, He_budget=3.0e16)
    draws = _trace_draws(monkeypatch)
    a, b = _cold_start(1, config), _cold_start(2, config)
    assert a['He_bar'] > 0.0
    assert [k for k in a if a[k] != b[k]] == []
    assert draws == []

    _without_root_search(monkeypatch)
    c, d = _cold_start(1, config), _cold_start(2, config)
    assert len(draws) >= 2
    assert c['He_bar'] == pytest.approx(a['He_bar'], rel=5 * config.outgas.solver_rtol)
    assert [k for k in c if c[k] != d[k]] == []


def test_failing_solve_draws_the_same_guesses_on_a_rerun(monkeypatch, tmp_path):
    """A solve without a start from the root search that exhausts its attempts
    fails after the same sequence of random starts whatever state the caller's
    RNG is in, so a rerun of the input fails the same way. The row stays as it was."""
    _without_root_search(monkeypatch)
    config = _cold_start_config()
    config.outgas.calliope.nguess = 3
    config.outgas.calliope.nsolve = 1
    draws = _trace_draws(monkeypatch)
    for caller_seed in (1, 2):
        row = _surface_pressure_hf_row()
        np.random.set_state(np.random.RandomState(caller_seed).get_state())
        with pytest.raises(RuntimeError, match='Could not find solution'):
            calc_surface_pressures({'output': str(tmp_path)}, config, row)
        assert row == _surface_pressure_hf_row()
    # One random start per attempt, at a limit of 3 and then of 30 from the same seed.
    assert len(draws) == 2 * (3 + 30)
    assert draws[:3] == draws[3:6]
    assert draws[:33] == draws[33:]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('buffer, p_surf', [(IW_BUFFER, 24.0992), ('fischer', 22.7382)])
def test_seeded_low_h_cold_start_returns_the_physical_root(
    buffer, p_surf, monkeypatch, tmp_path
):
    """A low-H, C-rich inventory at IW+2 and 1500 K returns the physical root without a
    random start: positive H2O and H2, and each element closes within the relative
    tolerance of a converged solve. The pinned surface pressures [bar] tell the 2 IW
    buffers apart: that of PROTEUS, also when CALLIOPE has another default, and one that
    replaces it."""
    if buffer == IW_BUFFER:  # the solve must not fall back on the default of CALLIOPE
        monkeypatch.setattr('calliope.solve.DEFAULT_FO2_MODEL', 'fischer')
    else:
        monkeypatch.setattr('proteus.outgas.calliope.IW_BUFFER', buffer)
    config = _cold_start_config()
    config.outgas.fO2_shift_IW = 2.0
    hf_row = _surface_pressure_hf_row()
    budgets = {'H': 1.0e19, 'C': 5.0e19, 'N': 1.0e17, 'S': 1.0e18}
    hf_row.update(T_magma=1500.0, **{f'{e}_kg_total': m for e, m in budgets.items()})
    draws = _trace_draws(monkeypatch)
    calc_surface_pressures({'output': str(tmp_path)}, config, hf_row)
    assert draws == []
    assert hf_row['H2O_bar'] > 0.0
    assert hf_row['H2_bar'] > 0.0
    assert hf_row['P_surf'] == pytest.approx(p_surf, rel=1e-4)
    assert hf_row['outgas_converged'] == 1
    for e, m in budgets.items():
        held = sum(hf_row[f'{e}_kg_{r}'] for r in ('atm', 'liquid', 'solid'))
        assert held == pytest.approx(m, rel=config.outgas.solver_rtol), e


def test_oxygen_budget_exhaustion_preserves_both_limits(monkeypatch, tmp_path):
    """Without a start from the root search, the real oxygen-budget solve fails and its
    error names the exhausted limits and the final state; the row stays as it was."""
    _without_root_search(monkeypatch)
    cfg = _cold_start_config()
    cfg.planet.fO2_source = 'from_O_budget'
    cfg.outgas.calliope.nguess = 3
    cfg.outgas.calliope.nsolve = 1
    row = _surface_pressure_hf_row()
    before = row.copy()
    limits = _trace_o_budget_limits(monkeypatch)
    with pytest.raises(RuntimeError, match=r'\bguess limits 3 and 30\b') as error:
        calc_surface_pressures({'output': str(tmp_path)}, cfg, row)
    assert limits == [3, 30]
    assert 'authoritative-O mode' in str(error.value)
    assert 'Final attempt:' in str(error.value)
    # An error class of CALLIOPE keeps its type and takes the limits as a note
    text = [str(error.value), *getattr(error.value, '__notes__', ())]
    assert sum('guess limits 3 and 30' in part for part in text) == 1
    assert row == before


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_structure_solve_after_a_fast_freeze_reads_the_solubility_of_the_last_solve(tmp_path):
    """Between a CALLIOPE solve and the next structure solve the melt fraction falls 4 times:
    the water fraction of the structure stays at the peridotite law 663 ppm (p / bar)^0.5 of
    Sossi et al. (2023), https://doi.org/10.1016/j.epsl.2022.117894, with the absorption
    coefficient of Bondar et al. (2026), https://doi.org/10.1016/j.chemgeo.2026.123668."""
    from proteus.interior_struct.zalmoxis import build_volatile_profile
    from proteus.outgas.wrapper import run_outgassing
    from proteus.utils.constants import gas_list

    config = _cold_start_config()
    config.outgas.module, config.outgas.trap_mode = 'calliope', 'none'
    config.outgas.h2_binodal = config.outgas.prevent_desaturation = False
    config.interior_struct.zalmoxis.global_miscibility = False
    hf_row = {f'{s}_{k}': 0.0 for s in gas_list for k in ('kg_atm', 'vmr', 'bar')}
    hf_row |= _surface_pressure_hf_row() | {'Phi_global': 0.2}
    run_outgassing({'output': str(tmp_path)}, config, hf_row, initial=False)
    law = 663e-6 * hf_row['H2O_bar'] ** 0.5

    def water_fraction(phi):
        row = hf_row | {'_Phi_global_prev': 0.2, 'Phi_global': phi}
        return build_volatile_profile(row, 'PALEOS:MgSiO3').w_liquid['PALEOS:H2O']

    for phi in (0.2, 0.05, 1e-6):
        assert water_fraction(phi) == pytest.approx(law, rel=1e-9)
    # Error contract: more melt than at the solve dilutes the water below the law.
    assert water_fraction(0.8) == pytest.approx(law / 4, rel=1e-9)


def test_oxygen_budget_out_of_range_stops_after_one_solve(monkeypatch, tmp_path):
    """No offset at 1800 K holds 1e27 kg of O: the error names the budget and the nearest
    offset, the status is 27, the solve is not repeated and the row stays as it was."""
    cfg = _cold_start_config()
    cfg.planet.fO2_source = 'from_O_budget'
    row = _surface_pressure_hf_row()
    row['O_kg_total'] = 1.0e27
    before = row.copy()
    limits = _trace_o_budget_limits(monkeypatch)
    with pytest.raises(RuntimeError, match=r'holds the O budget of 1e\+27 kg') as error:
        calc_surface_pressures({'output': str(tmp_path)}, cfg, row)
    assert 'hold less O' in str(error.value)
    assert 'the nearest at IW+15.57' in str(error.value)
    assert limits == [cfg.outgas.calliope.nguess]
    assert (tmp_path / 'status').read_text().split()[0] == '27'
    assert row == before


@pytest.mark.physics_invariant
def test_sulfur_that_returns_to_the_solve_reaches_the_cold_start_state():
    """A real solve leaves S out below the mass threshold. When the threshold falls below the
    S mass, the next warm solve gives the speciation of a cold start: SO2 at IW+4 is not 0."""
    config = _cold_start_config()
    config.params.stop.escape.p_stop = 1.0e-3
    config.outgas.mass_thresh, config.outgas.fO2_shift_IW = 1.0e16, 4.0
    row = dict(_surface_pressure_hf_row(), R_int=6.284777e6, gravity=10.09, Phi_global=0.3)
    row.update({f'{e}_kg_total': 0.0 for e in element_list}, T_magma=2100.0)
    row.update({f'{e}_kg_total': 4.0e17 for e in 'HCN'}, S_kg_total=1.4e15)

    def solve(row, **state):
        hf = dict(row, **state)
        calc_surface_pressures({'output': '/tmp/test'}, config, hf)
        return hf

    cold = solve(row, Time=0.0, M_atm=1.0e18)
    row = {**cold, 'Time': 10.0}
    row = solve(row, M_atm=2.0e18)  # threshold 2e15 kg
    assert row['SO2_bar'] == 0.0 and row['S_kg_total'] == pytest.approx(1.4e15, rel=1e-3)
    back = solve(row, M_atm=1.0e18)  # threshold 1e15 kg
    # Each solve holds its budgets to solver_rtol = 1e-4, so 2 solves can differ by more.
    assert back['SO2_bar'] == pytest.approx(cold['SO2_bar'], rel=1e-3)
    assert back['SO2_bar'] > 1e-6
    assert back['S_kg_atm'] == pytest.approx(cold['S_kg_atm'], rel=1e-3)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('stored', ['no gas', 'no S', 'no H', 'only H2 and H2S at 0 bar'])
@pytest.mark.parametrize('source', ['user_constant', 'from_O_budget'])
def test_a_gas_returns_when_its_elements_come_back(stored, source):
    """A gas at 0 bar in the row before takes part in the solve once the planet holds its
    elements: the pressures are those of a solve that knows no earlier row. With the O budget
    as input the solve also finds the offset again from a wrong first guess."""
    config = _cold_start_config()
    config.outgas.fO2_shift_IW = -2.0
    full = _surface_pressure_hf_row() | {'Phi_global': 0.0, 'T_magma': 1600.0}
    full |= {f'{gas}_kg_total': 0.0 for gas in noble_gases}
    calc_surface_pressures({}, config, full)
    gone = {
        'no gas': vol_list,
        'no S': [s for s in vol_list if 'S' in s],
        'no H': [s for s in vol_list if 'H' in s],
        'only H2 and H2S at 0 bar': ['H2', 'H2S'],
    }[stored]
    again = full | {'Time': 1.0e6, 'fO2_shift_IW_derived': 0.0}
    again |= {f'{s}_bar': 0.0 for s in gone}
    if source == 'from_O_budget':
        config.planet.fO2_source = source
        config.outgas.fO2_shift_IW = 1.0
    calc_surface_pressures({}, config, again)
    bars = {s: full[f'{s}_bar'] for s in vol_list}
    assert min(bars[s] for s in vol_list if s != 'O2') > 0.0 and bars['H2'] > 10.0
    assert {s: again[f'{s}_bar'] for s in vol_list} == pytest.approx(bars, rel=1e-4, abs=0.0)
    assert again['atm_kg_per_mol'] == pytest.approx(full['atm_kg_per_mol'], rel=1e-4)


@pytest.mark.physics_invariant
def test_a_return_step_leaves_out_the_gases_without_their_elements():
    """N2 returns while the S budget is below ``mass_thresh``: this step gives the gases of a
    step without a return, so it holds no SO2 and no H2S for a single step."""
    config = _cold_start_config()
    config.outgas.mass_thresh = 1.0e16
    row = _surface_pressure_hf_row() | {'Phi_global': 0.0, 'T_magma': 1600.0}
    row |= {f'{gas}_kg_total': 0.0 for gas in noble_gases}
    calc_surface_pressures({}, config, row)
    row |= {'Time': 1.0e6, 'S_kg_total': 5.0e15}
    back = row | {'N2_bar': 0.0, 'NH3_bar': 0.0}
    calc_surface_pressures({}, config, row)
    calc_surface_pressures({}, config, back)
    assert (back['SO2_bar'], back['H2S_bar']) == (0.0, 0.0)
    assert back['N2_bar'] > 0.0 and back['NH3_bar'] > 0.0
    bars = {f'{s}_bar': row[f'{s}_bar'] for s in vol_list}
    assert {k: back[k] for k in bars} == pytest.approx(bars, rel=1e-6, abs=0.0)


@pytest.mark.physics_invariant
def test_an_empty_planet_is_refilled_with_h2_beside_its_steam():
    """H at 1.01 times the mass threshold reaches a planet without an atmosphere. It is above
    the limit of the desiccation check, so each solve holds H2 at the H2/H2O ratio that a cold
    start has at IW-2, where H2 is the larger."""
    config = _cold_start_config()
    config.outgas.fO2_shift_IW, config.params.stop.escape.p_stop = -2.0, 1.0e-3
    row = dict(_surface_pressure_hf_row(), R_int=6.284777e6, gravity=10.09, M_atm=0.0)
    row |= {f'{e}_kg_total': 0.0 for e in element_list} | {f'{s}_bar': 0.0 for s in vol_list}
    row['H_kg_total'] = 1.01 * mass_threshold(config, row)
    cold = dict(row)
    calc_surface_pressures({'output': '/tmp/test'}, config, cold)
    assert cold['H2_bar'] > cold['H2O_bar'] > 0.0
    row['Time'] = 1.0e4
    for _ in range(3):
        calc_surface_pressures({'output': '/tmp/test'}, config, row)
        row['M_atm'] = sum(row[f'{s}_kg_atm'] for s in vol_list)
        ratio = row['H2_bar'] / row['H2O_bar']
        assert ratio == pytest.approx(cold['H2_bar'] / cold['H2O_bar'], rel=1e-6)


@pytest.mark.physics_invariant
def test_sulfur_near_the_moving_threshold_does_not_alternate():
    """The mass threshold is 1e-3 of the atmosphere mass. The S mass is set 0.09 % above the
    threshold of the atmosphere without sulfur; its own SO2 raises the threshold by 0.18 %, to
    above the S mass. At constant element totals SO2 then stays out of the solve; it comes back
    once S is above ``RETURN_FACTOR`` times the threshold, and stays."""
    config = _cold_start_config()
    config.params.stop.escape.p_stop = 1.0e-3
    row = dict(_surface_pressure_hf_row(), R_int=6.284777e6, gravity=10.09, Phi_global=0.3)
    row.update({f'{e}_kg_total': 0.0 for e in element_list}, T_magma=2100.0, M_atm=1.7e18)
    row.update({f'{e}_kg_total': 4.0e17 for e in 'HCN'})
    row |= {f'{s}_bar': 1.0e-3 for s in vol_list} | {'Time': 1.0e4}

    def steps(n):
        bars = []
        for _ in range(n):
            calc_surface_pressures({'output': '/tmp/test'}, config, row)
            row['M_atm'] = sum(row[f'{s}_kg_atm'] for s in vol_list)
            bars.append(row['SO2_bar'])
        return bars

    assert steps(1) == [0.0]
    threshold = 1.0e-3 * row['M_atm']
    row.update(S_kg_total=1.0009 * threshold, SO2_bar=1.0e-3)
    first, *later = steps(5)
    assert first > 1.0e-4
    assert later == [0.0] * 4
    assert 1.0e-3 * row['M_atm'] == pytest.approx(threshold, rel=1e-4)
    row['S_kg_total'] = 0.999 * RETURN_FACTOR * threshold
    assert steps(1) == [0.0]
    row['S_kg_total'] = 1.001 * RETURN_FACTOR * threshold
    assert min(steps(3)) > 1.0e-4
