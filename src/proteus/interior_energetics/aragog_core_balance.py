"""Core heat ledger of the Aragog ``core_bc = 'energy_balance'`` core.

The core has no state of its own: its heat content is ``C T_node``, with
``C = core_heat_capacity * tfac_core_avg * M_core`` [J K-1] and ``T_node`` [K] the
temperature of the CMB basic node, as in the CMB closure check of Aragog
(``EntropySolver._check_cmb_ledger``). A structure update carries the mantle entropy
onto the new mesh by mass parcel, so ``T_node`` changes at the new CMB pressure; that
change is booked in ``step_dE_struct_core_J``. A giant-impact re-melt drops the
solution, so the update after it measures from the end of the landing step and books
the re-melt and its structure change together in ``step_dE_impact_core_J``.
"""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger('fwl.' + __name__)


def core_capacity(solver) -> float:
    """Heat capacity [J K-1] of the energy_balance core, ``c_core tfac_core_avg M_core``."""
    return float(solver._core_cp) * float(solver._core_tfac) * float(solver._core_M)


def core_heat_content(solver, state) -> float:
    """Heat content [J] of the energy_balance core for one solver state vector.

    The node entropy is the bottom cell entropy extrapolated half a basic spacing down
    with the CMB gradient, at the CMB pressure of the mesh the solver is on.
    """
    s_node = float(state[0]) - 0.5 * float(solver._cmb_dr_cmb) * float(state[solver._n_stag])
    ev = solver._cmb_node_phase
    ev.set_pressure(np.array([float(solver._P_basic_flat[0])]))
    ev.set_entropy(np.array([s_node]))
    ev.update()
    return core_capacity(solver) * float(np.ravel(ev.temperature())[0])


def end_heat_content(solver) -> float | None:
    """Core heat content [J] at the end of the last solution, or None without one."""
    sol = solver._solution
    if sol is None or np.size(sol.y) == 0:
        return None
    return core_heat_content(solver, np.asarray(sol.y)[:, -1])


def hold_heat_for_remelt(interior_o, solver) -> None:
    """Keep the core heat content [J] at the end of the landing step of a re-melt.

    The first re-melt before the next structure update sets it; a later one finds no
    solution and keeps it.
    """
    if getattr(interior_o, '_core_heat_pre_impact', None) is None:
        interior_o._core_heat_pre_impact = end_heat_content(solver)


def heat_before_update(interior_o, solver) -> float | None:
    """Core heat content [J] the next structure update measures from."""
    held = getattr(interior_o, '_core_heat_pre_impact', None)
    return end_heat_content(solver) if held is None else held


def book_core_across_update(interior_o, solver, before: float | None) -> None:
    """Book the core heat change of a structure update [J], positive when it rises.

    ``before`` is from ``heat_before_update``, and the change is the heat content of
    the new start state ``solver._S0`` on the current mesh minus it. After a re-melt
    it goes to the impact booking, else to the structure booking. A first booking
    without a ledger reference sets the reference to ``before``, so that the next call
    measures its jump from there.
    """
    if before is None:
        return
    dE = core_heat_content(solver, solver._S0) - before
    if getattr(interior_o, '_core_heat_end', None) is None:
        interior_o._core_heat_end = before
    key = '_core_struct_booked'
    if getattr(interior_o, '_core_heat_pre_impact', None) is not None:
        key, interior_o._core_heat_pre_impact = '_core_impact_heat', None
    setattr(interior_o, key, getattr(interior_o, key, 0.0) + dE)
    if dE:
        log.info('    core heat content across the structure update: %+.6e J', dE)


def write_core_columns(output: dict, interior_o) -> None:
    """Fill the core ledger columns of an energy_balance call.

    ``step_dE_core_J`` is the heat content at the end of the call minus that at the end
    of the last kept call (at the start of this call when there is none), so it holds
    the jump between the calls; ``step_dE_struct_core_J`` and ``step_dE_impact_core_J``
    the heat booked for it.
    """
    solver = interior_o.aragog_solver
    y = np.asarray(solver._solution.y)
    ref = getattr(interior_o, '_core_heat_end', None)
    if ref is None:
        ref = core_heat_content(solver, y[:, 0])
    output['core_C_eff'] = core_capacity(solver)
    output['step_dE_struct_core_J'] = getattr(interior_o, '_core_struct_booked', 0.0)
    output['step_dE_impact_core_J'] = getattr(interior_o, '_core_impact_heat', 0.0)
    output['step_dE_core_J'] = core_heat_content(solver, y[:, -1]) - ref


def commit_core_call(interior_o) -> None:
    """Move the core ledger state to the end of a call whose row is kept."""
    interior_o._core_struct_booked = interior_o._core_impact_heat = 0.0
    interior_o._core_heat_end = end_heat_content(interior_o.aragog_solver)
