"""Tests for proteus.interior_energetics.aragog_core_balance.

The energy_balance core heat content is ``c_core tfac_core_avg M_core T_node``, with
``T_node`` the temperature of the CMB basic node. The solver is a stand-in with a
closed-form node evaluator, ``T = T0 exp((S - S0) / c_p) (P / P0)**0.3``, so that at
fixed entropy the node heats under a rising pressure, as along the mantle isentrope.

Invariants checked:
- the booked heat of a structure update is ``C (T_node(P_new) - T_node(P_old))`` at the
  carried entropy, positive under compression and negative under expansion;
- an update that moves nothing books exactly 0;
- the core ledger closes over a call, an update and a call with the booked heat, and
  misses by the booked heat without it;
- after a giant-impact re-melt the update books the change from the end of the landing
  step as impact heat, and the ledger closes over the impact.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from proteus.interior_energetics import aragog_core_balance as acb
from proteus.utils.coupler import _populate_core_residual

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_T0, _S0, _CP, _P0 = 4000.0, 3000.0, 1200.0, 100.0e9
_C_CORE, _TFAC, _M_CORE = 450.0, 1.147, 1.94e24  # J/kg/K, 1, kg (Earth's core)
_DR = 2.0e4  # basic spacing at the CMB [m]
_DSDR = -2.0e-3  # CMB gradient [J/kg/K/m]: the node is 20 J/kg/K above the bottom cell
# The CMB pressures of the replayed update in FormingWorlds/PROTEUS#1113 [Pa].
_P_OLD, _P_NEW = 108.50e9, 111.18e9


def _t_node(p, s):
    """Closed-form node temperature [K] at pressure p [Pa] and entropy s [J/kg/K]."""
    return _T0 * np.exp((s - _S0) / _CP) * (p / _P0) ** 0.3


class _Node:
    """CMB node evaluator with the calls of the Aragog phase evaluator."""

    def set_pressure(self, p):
        self.p = np.asarray(p, dtype=float)

    def set_entropy(self, s):
        self.s = np.asarray(s, dtype=float)

    def update(self):
        self.t = _t_node(self.p, self.s)

    def temperature(self):
        return self.t


def _solver(p_cmb=_P_OLD, columns=None):
    """Stand-in solver on 3 cells at CMB pressure p_cmb, with a solution of columns."""
    y = None if columns is None else np.column_stack(columns)
    return SimpleNamespace(
        _core_cp=_C_CORE,
        _core_tfac=_TFAC,
        _core_M=_M_CORE,
        _cmb_dr_cmb=_DR,
        _n_stag=3,
        _P_basic_flat=np.array([p_cmb, 60.0e9, 10.0e9]),
        _cmb_node_phase=_Node(),
        _solution=None if y is None else SimpleNamespace(y=y),
        _S0=None,
    )


def _state(s_bottom, dsdr=_DSDR):
    """Energy_balance state [S_0, S_1, S_2, dSdr_cmb]."""
    return np.array([s_bottom, s_bottom - 100.0, s_bottom - 200.0, dsdr])


def _update(solver, p_new, s0):
    """Move the stand-in to the CMB pressure p_new with start vector s0, as a reset does."""
    solver._P_basic_flat = np.array([p_new, 60.0e9, 10.0e9])
    solver._S0 = s0


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'p_new', [_P_NEW, 2.0 * _P_OLD - _P_NEW], ids=['compression', 'expansion']
)
def test_booked_heat_is_the_capacity_times_the_node_temperature_change(p_new):
    """An update that carries the entropy to a new CMB pressure books
    ``c_core tfac M_core (T_node(P_new) - T_node(P_old))``, with the node entropy
    extrapolated from the bottom cell, and its sign follows the pressure change."""
    end = _state(2400.0)
    solver = _solver(columns=[_state(2450.0), _state(2420.0), end])
    interior_o = SimpleNamespace()
    before = acb.end_heat_content(solver)
    _update(solver, p_new, end.copy())
    acb.book_core_across_update(interior_o, solver, before)

    s_node = 2400.0 - 0.5 * _DR * _DSDR
    dT = _t_node(p_new, s_node) - _t_node(_P_OLD, s_node)
    expected = _C_CORE * _TFAC * _M_CORE * dT
    booked = interior_o._core_struct_booked
    assert booked == pytest.approx(expected, rel=1e-12)
    assert np.sign(booked) == np.sign(p_new - _P_OLD)
    # About 23 K for 2.68 GPa (the issue measured 28 K/GPa on the real mantle melt).
    assert 15.0 < abs(dT) < 40.0
    # Wrong formulas: no tfac_core_avg (13 % off) and the bottom cell entropy in place
    # of the node entropy (1.7 % off) both fall outside the tolerance.
    assert abs(booked / (expected / _TFAC) - 1.0) > 0.1
    dT_cell = _t_node(p_new, 2400.0) - _t_node(_P_OLD, 2400.0)
    assert abs(booked / (_C_CORE * _TFAC * _M_CORE * dT_cell) - 1.0) > 0.01
    assert interior_o._core_heat_end == pytest.approx(before, rel=1e-15)


@pytest.mark.physics_invariant
def test_an_update_that_moves_nothing_books_zero():
    """With the CMB pressure and the start state unchanged the booked heat is exactly
    0, while the ledger reference is set to the heat content before."""
    end = _state(2400.0)
    solver = _solver(columns=[_state(2450.0), end])
    interior_o = SimpleNamespace()
    before = acb.end_heat_content(solver)
    _update(solver, _P_OLD, end.copy())
    acb.book_core_across_update(interior_o, solver, before)

    assert interior_o._core_struct_booked == 0.0
    expected = _C_CORE * _TFAC * _M_CORE * _t_node(_P_OLD, 2400.0 - 0.5 * _DR * _DSDR)
    assert before == pytest.approx(expected, rel=1e-12)
    assert 1.0e30 < before < 1.0e31  # 1e27 J/K at about 5000 K


@pytest.mark.physics_invariant
def test_updates_add_up_until_a_kept_call_and_keep_the_first_reference():
    """Two updates between kept calls book the sum of their changes, which is the
    change from the first state to the last, and keep the first reference."""
    end = _state(2400.0)
    solver = _solver(columns=[_state(2450.0), end])
    interior_o = SimpleNamespace()
    first = acb.end_heat_content(solver)
    _update(solver, _P_NEW, end.copy())
    acb.book_core_across_update(interior_o, solver, first)
    solver._solution = SimpleNamespace(y=np.column_stack([end, end]))
    second = acb.end_heat_content(solver)
    _update(solver, 115.0e9, end.copy())
    acb.book_core_across_update(interior_o, solver, second)

    last = acb.core_heat_content(solver, end)
    assert interior_o._core_struct_booked == pytest.approx(last - first, rel=1e-12)
    assert interior_o._core_heat_end == first
    assert second > first  # the middle state is on the higher pressure


@pytest.mark.physics_invariant
def test_without_a_solution_nothing_is_booked():
    """Before the first solve there is no heat content to start from: the end heat
    is None for no solution and for an empty one, and the booking changes nothing."""
    solver = _solver()
    interior_o = SimpleNamespace()
    assert acb.end_heat_content(solver) is None
    solver._solution = SimpleNamespace(y=np.empty((4, 0)))
    assert acb.end_heat_content(solver) is None
    acb.book_core_across_update(interior_o, solver, None)
    assert vars(interior_o) == {}


def _ledger(rows):
    """Run the coupler's core ledger over helpfile rows; return the residual column."""
    hf = pd.DataFrame()
    for row in rows:
        _populate_core_residual(hf, row)
        hf = pd.concat([hf, pd.DataFrame([row])], ignore_index=True)
    return hf['E_core_residual_J'].to_numpy()


def _call(solver, interior_o, start, end, time):
    """One kept call from start to end whose CMB heat closes the node change."""
    mid = 0.5 * (start + end) + np.array([7.0, 0.0, 0.0, 0.0])  # off the line, not an end
    solver._solution = SimpleNamespace(y=np.column_stack([start, mid, end]))
    q = -(acb.core_heat_content(solver, end) - acb.core_heat_content(solver, start))
    row = {'Time': time, 'step_dE_F_cmb_J': q}
    acb.write_core_columns(row, interior_o)
    acb.commit_core_call(interior_o)
    return row


@pytest.mark.physics_invariant
def test_core_ledger_closes_with_the_booked_update_and_not_without_it():
    """A call, a structure update and a call: the cumulative core ledger
    ``sum(step_dE_core_J + step_dE_F_cmb_J - step_dE_struct_core_J)`` stays at 0 with
    the booked heat and misses by exactly the booked heat without it."""
    solver = _solver(columns=[_state(2500.0)])
    interior_o = SimpleNamespace(aragog_solver=solver)
    first = _call(solver, interior_o, _state(2500.0), _state(2450.0), 100.0)
    before = acb.end_heat_content(solver)
    _update(solver, _P_NEW, _state(2450.0))
    acb.book_core_across_update(interior_o, solver, before)
    second = _call(solver, interior_o, _state(2450.0), _state(2420.0), 200.0)

    booked = second['step_dE_struct_core_J']
    scale = sum(abs(r['step_dE_F_cmb_J']) for r in (first, second)) + abs(booked)
    assert first['core_C_eff'] == pytest.approx(_C_CORE * _TFAC * _M_CORE, rel=1e-15)
    assert first['step_dE_struct_core_J'] == 0.0
    assert first['step_dE_impact_core_J'] == second['step_dE_impact_core_J'] == 0.0
    assert booked > 0.0  # compression
    assert _ledger([first, second]) == pytest.approx([0.0, 0.0], abs=1e-12 * scale)
    # The jump is in step_dE_core_J, so the row without its booking misses by it.
    unbooked = _ledger([first, {**second, 'step_dE_struct_core_J': 0.0}])
    assert unbooked[-1] == pytest.approx(booked, rel=1e-9)
    assert abs(unbooked[-1]) > 1e-3 * scale
    assert interior_o._core_struct_booked == 0.0


@pytest.mark.physics_invariant
def test_first_call_measures_from_its_own_start():
    """A call with no earlier kept call (a fresh or resumed run without an update)
    measures the core heat change from its own start state."""
    solver = _solver()
    interior_o = SimpleNamespace(aragog_solver=solver)
    row = _call(solver, interior_o, _state(2500.0), _state(2450.0), 100.0)
    assert row['step_dE_core_J'] == pytest.approx(-row['step_dE_F_cmb_J'], rel=1e-12)
    assert row['step_dE_core_J'] < 0.0  # a cooling call
    assert interior_o._core_heat_end == pytest.approx(
        acb.core_heat_content(solver, _state(2450.0)), rel=1e-15
    )


@pytest.mark.physics_invariant
def test_update_after_a_remelt_books_the_impact_and_the_ledger_closes():
    """Two re-melts drop the solution before one update: the update books the change
    from the end of the landing step to its start state in ``step_dE_impact_core_J``,
    none in ``step_dE_struct_core_J``, and the ledger closes over the impact."""
    solver = _solver(columns=[_state(2500.0)])
    interior_o = SimpleNamespace(aragog_solver=solver)
    first = _call(solver, interior_o, _state(2500.0), _state(2450.0), 100.0)
    landing = acb.end_heat_content(solver)
    for _ in range(2):  # the second re-melt finds no solution and keeps the first heat
        acb.hold_heat_for_remelt(interior_o, solver)
        solver._solution = None
    _update(solver, _P_NEW, _state(2600.0))  # re-melted and compressed
    acb.book_core_across_update(interior_o, solver, acb.heat_before_update(interior_o, solver))
    second = _call(solver, interior_o, _state(2600.0), _state(2580.0), 200.0)

    impact = second['step_dE_impact_core_J']
    s_node = 2600.0 - 0.5 * _DR * _DSDR
    expected = _C_CORE * _TFAC * _M_CORE * _t_node(_P_NEW, s_node) - landing
    assert impact == pytest.approx(expected, rel=1e-12)
    # The re-melt alone (at the old pressure) misses the compression part by over 5 %.
    remelt_only = _C_CORE * _TFAC * _M_CORE * _t_node(_P_OLD, s_node) - landing
    assert abs(impact / remelt_only - 1.0) > 0.05
    assert impact > 0.0
    assert second['step_dE_struct_core_J'] == 0.0
    scale = sum(abs(r['step_dE_F_cmb_J']) for r in (first, second)) + abs(impact)
    assert _ledger([first, second]) == pytest.approx([0.0, 0.0], abs=1e-12 * scale)
    unbooked = _ledger([first, {**second, 'step_dE_impact_core_J': 0.0}])
    assert unbooked[-1] == pytest.approx(impact, rel=1e-9)
    assert interior_o._core_heat_pre_impact is None
    assert interior_o._core_impact_heat == 0.0


@pytest.mark.physics_invariant
def test_update_without_a_remelt_measures_from_the_end_of_the_solution():
    """With no re-melt held, the update measures from the end of the last solution, and
    a re-melt before any solution holds nothing."""
    end = _state(2400.0)
    solver = _solver(columns=[_state(2450.0), end])
    interior_o = SimpleNamespace()
    assert acb.heat_before_update(interior_o, solver) == acb.core_heat_content(solver, end)
    empty = _solver()
    acb.hold_heat_for_remelt(interior_o, empty)
    assert interior_o._core_heat_pre_impact is None
    assert acb.heat_before_update(interior_o, empty) is None
