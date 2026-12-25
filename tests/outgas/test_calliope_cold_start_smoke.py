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

from proteus.outgas.calliope import calc_surface_pressures
from proteus.utils.constants import noble_gases, vol_list
from tests.outgas._calliope_helpers import (  # noqa: F401
    _cold_start_config,
    _restore_global_rng,
    _surface_pressure_hf_row,
    _without_root_search,
)

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]

# P_surf [bar] of the seeded low-H cold start per IW buffer of the installed CALLIOPE:
# Fischer in CALLIOPE 26.10.5, Hirschmann (2021) on CALLIOPE main.
_LOW_H_P_SURF = {'fischer': 24.8673, 'hirschmann': 25.0959}
_LOW_H_REL = 1e-4


def _low_h_p_surf(model):
    """The pinned P_surf of the IW buffer ``model``; a buffer without a pin fails by name."""
    if model not in _LOW_H_P_SURF:
        pytest.fail(f'no pinned low-H P_surf for the IW buffer {model!r}')
    return _LOW_H_P_SURF[model]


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
def test_seeded_low_h_cold_start_returns_the_physical_root(monkeypatch, tmp_path):
    """A low-H, C-rich inventory at IW+2 and 1500 K returns the physical root without
    a random start: positive H2O and H2, and each element closes within the solver's
    mass gate."""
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
    from calliope.oxygen_fugacity import DEFAULT_FO2_MODEL

    assert hf_row['P_surf'] == pytest.approx(_low_h_p_surf(DEFAULT_FO2_MODEL), rel=_LOW_H_REL)
    gate = max(budgets.values()) * config.outgas.solver_rtol + config.outgas.mass_thresh
    for e, m in budgets.items():
        held = sum(hf_row[f'{e}_kg_{r}'] for r in ('atm', 'liquid', 'solid'))
        assert abs(held - m) <= gate, e


def test_low_h_pin_follows_the_iw_buffer_and_names_a_buffer_without_a_pin():
    """The pin tolerance tells the IW buffers apart (0.9 % apart); a buffer without a pin fails."""
    fischer, hirschmann = _low_h_p_surf('fischer'), _low_h_p_surf('hirschmann')
    assert hirschmann != pytest.approx(fischer, rel=_LOW_H_REL)
    with pytest.raises(pytest.fail.Exception, match="IW buffer 'oneill'"):
        _low_h_p_surf('oneill')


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
    with pytest.raises(RuntimeError, match='authoritative-O mode') as error:
        calc_surface_pressures({'output': str(tmp_path)}, cfg, row)
    assert limits == [3, 30]
    assert 'Final attempt:' in str(error.value)
    assert 'guess limits 3 and 30' in str(error.value)
    assert row == before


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
@pytest.mark.parametrize('source', ['user_constant', 'from_O_budget'])
@pytest.mark.parametrize('gases', [('He',), noble_gases], ids=['He', 'all noble gases'])
def test_a_noble_gas_that_is_on_with_no_mass_left_has_zero_pressure(gases, source):
    """Noble gases with a positive config budget are all trapped or lost, so the solve sees
    0 kg of them. Their columns go from the values of the step before to 0, and the volatiles
    get the pressures of a planet without noble gases."""
    on, off = _cold_start_config({gas: True for gas in gases}), _cold_start_config()
    for gas in gases:
        setattr(on.planet.elements, f'{gas}_budget', 3.0e16)
    row = _surface_pressure_hf_row()
    calc_surface_pressures({}, on, row)
    assert min(row[f'{gas}_bar'] for gas in gases) > 0.0

    row |= {'Time': 1.0e6, **{f'{gas}_kg_total': 0.0 for gas in noble_gases}}
    on.planet.fO2_source = off.planet.fO2_source = source
    without = dict(row)
    calc_surface_pressures({}, on, row)
    calc_surface_pressures({}, off, without)
    columns = ('bar', 'vmr', 'kg_atm', 'kg_liquid', 'kg_total', 'mol_atm')
    assert {row[f'{gas}_{c}'] for gas in gases for c in columns} == {0.0}
    bars = {f'{s}_bar': without[f'{s}_bar'] for s in vol_list}
    assert bars['CO2_bar'] > 1.0
    assert {k: row[k] for k in bars} == pytest.approx(bars, rel=1e-4, abs=0.0)
    assert row['P_surf'] == pytest.approx(sum(row[k] for k in bars), rel=1e-12)
