"""Unit and validation tests for ``proteus.outgas.node_entry``.

A node that enters the mush within a coupling step drains from its entry time
to the end of that step. These tests exercise:

* a node falling from melt fraction 1 to 0.3 over 1000 yr and then freezing,
  which locks the share of its water the continuous drainage keeps, whether
  its fall takes 1, 2, 4 or 32 coupling steps,
* a node entering in a step that ends with it at the transition, which loses
  next to nothing in that step,
* two nodes entering one after the other in one step, the lower draining into
  the upper once the upper has entered,
* a node entering below an older mush node that becomes liquid, or reaches the
  porosity floor, in the same step: the share of the burial that drained into
  that node returns to the melt with it, or is locked in its crystals.

The helpers come from ``test_node_record.py``. See ``docs/How-to/testing.md``
and ``docs/Explanations/test_framework.md`` for the test framework.
"""

from __future__ import annotations

import numpy as np
import pytest
from _layer_reference import kept_share, kept_share_path

from proteus.outgas.compaction import darcy_velocity
from proteus.outgas.layer_drainage import (
    PHASE_LIQUID,
    PHASE_MUSH,
    PHASE_SOLID,
    mass_fraction_of_volume,
    melt_volume_fraction,
    node_geometry,
)
from proteus.outgas.node_record import advance_record
from proteus.utils.constants import secs_per_year

from .test_node_record import _DRHO, _G, _GRAIN, _RHO_L, _RHO_S, _mesh_kwargs

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

_C, _M, _D = 1.0e-3, 1.0e23, 0.0017
_FALL_YR = 1.0e3  # x falls from 1 to 0.3 over this time, then the node freezes over it
_MELT_VISC, _MUSH_VISC = 0.1, 1.0e19


def _enter_and_freeze(n_entry: int, n_freeze: int = 64, d_h2o: float = _D) -> float:
    """Share of its buried water the top node of a 6-node mantle locks.

    Its melt fraction falls linearly in time from 1 to 0.3 over ``_FALL_YR`` in
    ``n_entry`` coupling steps, crossing the transition at 0.5, then its solver
    porosity falls linearly to zero over ``_FALL_YR`` in ``n_freeze`` steps.
    """
    n = 6
    kw = _mesh_kwargs(n, melt_visc=_MELT_VISC, mush_visc=_MUSH_VISC)
    vol = dict(concentration={'H2O': _C}, partition={'H2O': d_h2o}, liquid={'H2O': 1e30})
    x = np.ones(n)
    record, _ = advance_record(None, time_prev=0.0, time_now=0.0, melt_fraction=x, **kw)
    for k in range(1, n_entry + 1):
        x[-1] = 1.0 - 0.7 * k / n_entry
        t0, t1 = _FALL_YR * (k - 1) / n_entry, _FALL_YR * k / n_entry
        record, _ = advance_record(
            record, time_prev=t0, time_now=t1, melt_fraction=x, **vol, **kw
        )
    phi0 = float(melt_volume_fraction(0.3, _RHO_S, _RHO_L))
    for k in range(1, n_freeze + 1):
        x[-1] = float(mass_fraction_of_volume(phi0 * (1.0 - k / n_freeze), _RHO_L, _RHO_S))
        t0, t1 = _FALL_YR * (1.0 + (k - 1) / n_freeze), _FALL_YR * (1.0 + k / n_freeze)
        record, step = advance_record(
            record, time_prev=t0, time_now=t1, melt_fraction=x, **vol, **kw
        )
        if step.exited.size:
            break
    # The burial C F m at F = 0.5, and the crystals grown while liquid, D C m (1 - F).
    buried, grown = _C * 0.5 * _M, d_h2o * _C * 0.5 * _M
    return (float(record.crystal['H2O'][-1]) - grown) / buried


def _rate_of():
    """Drainage rate of the top node's pore melt relative to itself [s-1]."""
    r = np.linspace(3.5e6, 6.3e6, 7)
    volume, area, centre = node_geometry(r)
    tau = _MUSH_VISC / (_DRHO * _G * (r[-1] - centre[-1]))

    def rate_of(f):
        w = float(darcy_velocity(f, _GRAIN, _DRHO, _G, _MELT_VISC, buoyancy='mixture'))
        return min(w * area[-1] / volume[-1], 1.0 / tau)

    return rate_of


def _continuous_path() -> list[tuple[float, float]]:
    """Solver porosity of the node from its crossing at x = 0.5, in 400 linear pieces [s, 1]."""
    t_cross = _FALL_YR * 0.5 / 0.7
    t = np.linspace(t_cross, _FALL_YR, 401)
    x = 1.0 - 0.7 * t / _FALL_YR
    phi = melt_volume_fraction(x, _RHO_S, _RHO_L)
    path = [((ti - t_cross) * secs_per_year, float(p)) for ti, p in zip(t, phi)]
    path.append(((2.0 * _FALL_YR - t_cross) * secs_per_year, 0.0))
    return path


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_node_entering_within_a_step_keeps_what_the_continuous_drainage_keeps(
    validation_plot,
):
    """Cross-check against the continuous problem, integrated without coupling
    steps: a node whose melt fraction falls from 1 to 0.3 over 1000 yr crosses
    the transition at 714 yr, drains from then on while its solver porosity
    falls with its melt fraction, and then freezes over 1000 yr. It locks the
    same share of its water whether its fall takes 1, 2, 4 or 32 coupling
    steps. A node that drained only from the end of its entry step keeps 0.48
    in one step. The tolerance of 2e-3 covers the 4.8e-4 the scheme's
    porosity, linear in time within each step, misses against the curved
    porosity of a linear melt fraction in one step; at 32 steps it is 1e-4.
    """
    steps = (1, 2, 4, 32)
    kept = np.array([_enter_and_freeze(k) for k in steps])
    rate_of = _rate_of()
    psi_t = float(melt_volume_fraction(0.5, _RHO_S, _RHO_L))
    exact = kept_share_path(rate_of, _continuous_path(), 0.01, psi_t, partition=_D)
    np.testing.assert_allclose(kept, exact, rtol=2.0e-3)
    assert kept[-1] == pytest.approx(exact, rel=1.0e-4)
    # Discrimination: drained only from the end of the step it entered in.
    phi0 = float(melt_volume_fraction(0.3, _RHO_S, _RHO_L))
    late = kept_share(rate_of, phi0, _FALL_YR * secs_per_year, 0.01, psi_t, partition=_D)
    assert late > 1.3 * exact

    def figure():
        import matplotlib.pyplot as plt

        where = np.log2(steps)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
        ax1.plot(where, kept, 'o', mfc='none', label='layer record')
        ax1.axhline(exact, color='C0', label='continuous drainage')
        ax1.axhline(late, color='C1', ls='--', label='drained from the end of the entry step')
        ax1.set_ylabel('Water locked / water buried')
        ax1.set_ylim(0.0, 1.0)
        ax1.legend(fontsize=8)
        ax2.plot(where, 1.0e3 * (kept / exact - 1.0), 'o', mfc='none')
        ax2.axhline(2.0, color='C2', lw=1, label='tolerance')
        ax2.axhline(-2.0, color='C2', lw=1)
        ax2.axhline(0.0, color='0.5', lw=0.8)
        ax2.set_ylabel('Relative deviation / 1e-3')
        ax2.legend(fontsize=8)
        for ax in (ax1, ax2):
            ax.set_xticks(where, [str(k) for k in steps])
            ax.set_xlabel('Coupling steps over the fall from x = 1 to 0.3')
        fig.tight_layout()
        return fig

    validation_plot(figure, 'node_entry_within_a_step')


@pytest.mark.physics_invariant
def test_a_node_entering_at_the_end_of_its_step_keeps_its_burial():
    """A node that reaches the transition 1e-9 of the step before its end
    drains for 1e-9 of 100 yr: its pore melt and its water stay what it
    buried, to 1e-8, and the step returns next to nothing."""
    kw = _mesh_kwargs(6, melt_visc=_MELT_VISC, mush_visc=_MUSH_VISC)
    vol = dict(concentration={'H2O': _C}, partition={'H2O': 0.0}, liquid={'H2O': 1e30})
    x = np.ones(6)
    record, _ = advance_record(None, time_prev=0.0, time_now=0.0, melt_fraction=x, **kw)
    x[-1] = 0.5 * (1.0 - 1.0e-9)
    record, step = advance_record(
        record, time_prev=0.0, time_now=100.0, melt_fraction=x, **vol, **kw
    )
    assert record.phase[-1] == PHASE_MUSH
    assert record.pore['H2O'][-1] == pytest.approx(_C * 0.5 * _M, rel=1e-8)
    assert record.psi[-1] == pytest.approx(record.psi_entry[-1], rel=1e-8)
    assert step.released_kg['H2O'] < 1e-8 * _C * 0.5 * _M
    # Entering two thirds of the way through the same step drains a visible share.
    x[-1] = 0.25
    early, early_step = advance_record(
        advance_record(None, time_prev=0.0, time_now=0.0, melt_fraction=np.ones(6), **kw)[0],
        time_prev=0.0,
        time_now=100.0,
        melt_fraction=x,
        **vol,
        **kw,
    )
    assert early_step.released_kg['H2O'] > 1e-3 * _C * 0.5 * _M


@pytest.mark.physics_invariant
def test_two_nodes_entering_in_one_step_pass_melt_up_only_after_both_entered():
    """The two top nodes cross the transition at 0.6 and 0.9 of one step. The
    lower drains to the ocean until the upper enters, then into it, so the
    upper ends the step with more water than it holds when the lower stays
    liquid; the water of both is conserved between the record and the
    return."""
    kw = _mesh_kwargs(6, melt_visc=_MELT_VISC, mush_visc=_MUSH_VISC)
    vol = dict(concentration={'H2O': _C}, partition={'H2O': 0.0}, liquid={'H2O': 1e30})
    start, _ = advance_record(None, time_prev=0.0, time_now=0.0, melt_fraction=np.ones(6), **kw)
    upper_x = 1.0 - 0.5 / 0.9
    x = np.ones(6)
    x[-2], x[-1] = 1.0 - 0.5 / 0.6, upper_x
    both, step = advance_record(
        start, time_prev=0.0, time_now=1.0e3, melt_fraction=x, **vol, **kw
    )
    assert step.n_entered == 2
    np.testing.assert_allclose(both.t_entry[-2:], [600.0, 900.0], rtol=1e-12)
    assert np.all(both.psi[-2:] < both.psi_entry[-2:])
    buried = step.buried_kg['H2O']
    assert both.trapped('H2O') + step.released_kg['H2O'] == pytest.approx(buried, rel=1e-10)
    alone_x = np.ones(6)
    alone_x[-1] = upper_x
    alone, _ = advance_record(
        start, time_prev=0.0, time_now=1.0e3, melt_fraction=alone_x, **vol, **kw
    )
    assert both.pore['H2O'][-1] > alone.pore['H2O'][-1] * (1.0 + 1e-3)


def _enter_next_to_older_mush(order: str, n_entry: int) -> tuple[float, float]:
    """H2O at the entering node and in the whole record, for a node next to older mush.

    Node 5 (``order='below'``) or node 4 (``'above'``) of a 6-node mantle sits
    in the mush at x = 0.45 from a step before; the other falls from x = 1 to
    0.3 over 1000 yr in ``n_entry`` coupling steps, crossing the transition at
    5/7 of the fall.
    """
    n = 6
    kw = _mesh_kwargs(n, melt_visc=_MELT_VISC, mush_visc=_MUSH_VISC)
    vol = dict(concentration={'H2O': _C}, partition={'H2O': _D}, liquid={'H2O': 1e30})
    old, new = (5, 4) if order == 'below' else (4, 5)
    x = np.ones(n)
    record, _ = advance_record(None, time_prev=-1.0, time_now=-1.0, melt_fraction=x, **kw)
    x[old] = 0.45
    record, _ = advance_record(
        record, time_prev=-1.0, time_now=0.0, melt_fraction=x, **vol, **kw
    )
    for k in range(1, n_entry + 1):
        x[new] = 1.0 - 0.7 * k / n_entry
        t0, t1 = _FALL_YR * (k - 1) / n_entry, _FALL_YR * k / n_entry
        record, _ = advance_record(
            record, time_prev=t0, time_now=t1, melt_fraction=x, **vol, **kw
        )
    return float(record.species_profile('H2O')[new]), record.trapped('H2O')


@pytest.mark.physics_invariant
@pytest.mark.parametrize('order', ['below', 'above'])
def test_a_node_entering_next_to_older_mush_drains_alike_at_any_step_count(order):
    """A node entering the mush directly below a mush node of an earlier step
    drains up through it from its entry time; one entering directly above it
    takes the melt it passes up from its entry time. Either way the entering
    node, and the record as a whole, keep within 0.5 % of the same water
    whether the fall takes 1, 2, 4 or 64 coupling steps. When the older node
    sealed the one below it in the entry step, as before, the node below kept
    its whole burial, 5.0e19 kg, with 1 and 2 steps and 1.8e19 kg with 64."""
    runs = [_enter_next_to_older_mush(order, k) for k in (1, 2, 4, 64)]
    node = np.array([r[0] for r in runs])
    total = np.array([r[1] for r in runs])
    np.testing.assert_allclose(node, node[-1], rtol=5e-3)
    np.testing.assert_allclose(total, total[-1], rtol=5e-3)
    burial = _C * 0.5 * _M
    # Discrimination: the node drains, so it keeps well under its burial.
    assert node[0] < 0.5 * burial


def _enter_below_a_node_leaving_the_mush(x_older: float):
    """Node 1 of 4 enters the mush below node 2 while node 2 leaves it.

    Node 2 sits in the mush at x = 0.45 from a step before and holds water.
    Over one step of 1000 yr node 1 falls from x = 1 to 0.3 and node 2 moves
    to ``x_older``; CO2 is in the melt only in that step, so all the CO2 the
    record holds is node 1's burial. Returns the record before the step, the
    record after it and the step.
    """
    kw = _mesh_kwargs(4, melt_visc=_MELT_VISC, mush_visc=_MUSH_VISC)
    part = {'H2O': _D, 'CO2': _D}
    x = np.ones(4)
    record, _ = advance_record(None, time_prev=-1.0, time_now=-1.0, melt_fraction=x, **kw)
    x[2] = 0.45
    before, _ = advance_record(
        record,
        time_prev=-1.0,
        time_now=0.0,
        melt_fraction=x,
        concentration={'H2O': _C},
        partition=part,
        liquid={'H2O': 1e30},
        **kw,
    )
    x[1], x[2] = 0.3, x_older
    after, step = advance_record(
        before,
        time_prev=0.0,
        time_now=_FALL_YR,
        melt_fraction=x,
        concentration={'H2O': _C, 'CO2': _C},
        partition=part,
        liquid={'H2O': 1e30, 'CO2': 1e30},
        **kw,
    )
    return before, after, step


@pytest.mark.physics_invariant
def test_burial_drained_into_a_node_that_becomes_liquid_returns_with_it():
    """Node 2 rises from x = 0.45 to 0.8 and becomes liquid in the step node 1
    enters below it. Node 1's melt drains up into node 2 during the step, and
    node 2 returns that share of the burial with everything else it held,
    counted as remelting: node 2 holds nothing at the end of the step, nor
    after 5 more steps that take it to x = 1. The CO2 node 2 returns by
    remelting is node 1's alone, 28 % of its burial. Settling the burial after
    node 2 had emptied left that share in the pore melt of a liquid node."""
    before, after, step = _enter_below_a_node_leaving_the_mush(0.8)
    burial = _C * 0.5 * _M
    liquid = after.phase == PHASE_LIQUID
    assert liquid.tolist() == [True, False, True, True]
    for sp in ('H2O', 'CO2'):
        assert np.all(after.pore[sp][liquid] == 0.0), sp
        assert np.all(after.crystal[sp][liquid] == 0.0), sp
        assert after.trapped(sp) - before.trapped(sp) == pytest.approx(
            step.moved_kg[sp], abs=1e-12 * burial
        )
    assert step.remelt_kg['CO2'] > 0.2 * burial
    assert after.trapped('CO2') + step.released_kg['CO2'] == pytest.approx(
        step.buried_kg['CO2'], rel=1e-12
    )
    kw = _mesh_kwargs(4, melt_visc=_MELT_VISC, mush_visc=_MUSH_VISC)
    x = np.array([1.0, 0.3, 0.8, 1.0])
    record, t = after, _FALL_YR
    for x_older in (0.85, 0.9, 0.95, 0.98, 1.0):
        x[2] = x_older
        record, _ = advance_record(
            record,
            time_prev=t,
            time_now=t + _FALL_YR,
            melt_fraction=x,
            concentration={'H2O': _C, 'CO2': _C},
            partition={'H2O': _D, 'CO2': _D},
            liquid={'H2O': 1e30, 'CO2': 1e30},
            **kw,
        )
        t += _FALL_YR
    for sp in ('H2O', 'CO2'):
        assert record.pore[sp][2] == 0.0, sp
        assert record.crystal[sp][2] == 0.0, sp


@pytest.mark.physics_invariant
def test_burial_drained_into_a_node_that_reaches_the_floor_is_locked():
    """Node 2 falls from x = 0.45 to 0.005, below the porosity floor, in the
    step node 1 enters below it. Node 1's melt drains up into node 2 during
    the step; what of it is still in node 2's pore melt at the end is locked
    in node 2's crystal store with node 2's own pore melt, so the solid node
    holds no pore melt volatiles and the step returns nothing by remelting.
    Settling the burial after node 2 had frozen left 0.3 % of it in the pore
    store of a solid node."""
    before, after, step = _enter_below_a_node_leaving_the_mush(0.005)
    burial = _C * 0.5 * _M
    assert after.phase.tolist() == [PHASE_LIQUID, PHASE_MUSH, PHASE_SOLID, PHASE_LIQUID]
    for sp in ('H2O', 'CO2'):
        assert after.pore[sp][2] == 0.0, sp
        assert after.trapped(sp) - before.trapped(sp) == pytest.approx(
            step.moved_kg[sp], abs=1e-12 * burial
        )
        assert step.remelt_kg[sp] == 0.0, sp
    # Node 2 locks its pore share of node 1's burial, 0.3 % of it.
    assert after.crystal['CO2'][2] > 1e-3 * burial
    assert after.trapped('CO2') + step.released_kg['CO2'] == pytest.approx(
        step.buried_kg['CO2'], rel=1e-12
    )
