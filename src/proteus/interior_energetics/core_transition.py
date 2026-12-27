"""Rows of the run while the lowest mantle cell freezes.

An Aragog call ends when the lowest mantle cell reaches the next of
``interior_energetics.aragog.cmb_transition_levels`` equal melt levels between its liquidus and
its solidus. The row of such a call is a level row. Its column ``cmb_transition_t_end`` holds the
time at which the step would have ended, and the next step runs up to this time. The column is 0
on every other row, so it is also the flag of a level row.

A level row is no step of the time-step control: :func:`split_level_rows` takes these rows out of
the history that ``next_step`` compares, so the ordinary steps do not depend on the levels.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

CUT_STEP_END = 'cmb_transition_t_end'  # helpfile column of the end time of a cut step [yr]
REST_MIN = 1.0  # shortest rest of a cut step [yr]
ROUND_OFF = 1e-12  # relative round-off of the sum of the step start and its length [1]


class MantleBaseError(RuntimeError):
    """A solve that succeeded gave an impossible level time or state of the mantle base.

    ``run_interior`` stops the run on it with status 21, and does not count it as a failed solve.
    """


def is_level_row(row) -> bool:
    """Whether a helpfile row (mapping or Series) ended at a melt level of the lowest cell."""
    return float(row.get(CUT_STEP_END) or 0.0) > 0.0


def split_level_rows(hf_all: pd.DataFrame | None, time: float) -> tuple:
    """Take the level rows out of the history and give the rest of a cut step.

    Parameters
    ----------
    hf_all : pandas.DataFrame or None
        Committed helpfile rows, the last one the start of the next step.
    time : float
        Start time of the next step [yr].

    Returns
    -------
    rows : pandas.DataFrame or None
        The rows without the level rows.
    rest : float
        Rest of the step that the last row cut, at least ``REST_MIN`` [yr]; 0 after a full step.
    """
    if hf_all is None or CUT_STEP_END not in hf_all.columns:
        return hf_all, 0.0
    level = hf_all[CUT_STEP_END] > 0.0
    if not level.any():
        return hf_all, 0.0
    rest = max(REST_MIN, float(hf_all[CUT_STEP_END].iloc[-1]) - time) if level.iloc[-1] else 0.0
    return hf_all[~level], rest


def levels_of_call(config: Config, hf_all: pd.DataFrame | None, interior_o) -> int:
    """Number of melt levels that the next Aragog call gets.

    A cell that freezes and melts again and again could cut a run into very many rows. One
    passage crosses at most ``n + 1`` levels, so after ``2 (n + 1)`` level rows without a giant
    impact the levels are off until the next impact, with 1 warning.

    Parameters
    ----------
    config : Config
        Configuration of the run.
    hf_all : pandas.DataFrame or None
        Committed helpfile rows.
    interior_o : Interior_t
        Interior state; it keeps whether the warning is out.

    Returns
    -------
    int
        ``cmb_transition_levels``, or 0 when the bound is reached.
    """
    n = config.interior_energetics.aragog.cmb_transition_levels
    if n == 0 or hf_all is None or CUT_STEP_END not in hf_all.columns:
        return n
    level = hf_all[CUT_STEP_END] > 0.0
    if 'n_impacts_applied' in hf_all.columns:
        level &= hf_all['n_impacts_applied'] == hf_all['n_impacts_applied'].iloc[-1]
    bound = 2 * (n + 1)
    reached = int(level.sum()) >= bound
    if reached and not interior_o.cmb_levels_off:
        log.warning(
            'The lowest mantle cell ended %d calls at a melt level since the last giant impact, '
            'the largest number allowed; no more level rows until the next impact',
            bound,
        )
    interior_o.cmb_levels_off = reached
    return 0 if reached else n


def step_end_of_level(level: float, t_start: float, t_target: float, t_end: float) -> float:
    """Value of ``cmb_transition_t_end`` for a call.

    Parameters
    ----------
    level : float
        Melt level at which the call ended [1]; NaN for a call that ended elsewhere.
    t_start, t_target : float
        Start of the step and the end it was given [yr].
    t_end : float
        Time at which the call ended [yr].

    Returns
    -------
    float
        ``t_target`` when a level cut the step, else 0 [yr].

    Raises
    ------
    MantleBaseError
        When a call at a level did not end inside its step.
    """
    if not np.isfinite(level):
        return 0.0
    if not t_start < t_end <= t_target + ROUND_OFF * abs(t_target):
        raise MantleBaseError(
            f'a call at the melt level {level:.4f} of the lowest mantle cell ended at '
            f'{t_end:.6e} yr, outside its step from {t_start:.6e} to {t_target:.6e} yr'
        )
    return max(t_target, t_end)


def write_transition_columns(output: dict, solver, out, rfront_loc: float) -> None:
    """Write the state of the base of the mantle at the end of an Aragog call.

    The columns are ``phi_cmb``, the melt fraction of the lowest cell [1]; ``T_cmb_liquidus`` and
    ``T_cmb_solidus``, the melting temperatures at the lowest basic node, the core-mantle
    boundary [K]; and ``cmb_bed_thickness``, the thickness of the layer above the core in which
    every cell holds less melt than ``rfront_loc`` [m]. Constant properties have no tables, so
    the columns stay as they are.

    Parameters
    ----------
    output : dict
        Helpfile output of the call, or the helpfile row.
    solver : aragog.solver.EntropySolver
        Solver with the entropy tables and the mesh pressures of the call.
    out : aragog.solver.SolverOutput
        Output of the call.
    rfront_loc : float
        Melt fraction of the rheological transition [1].

    Raises
    ------
    MantleBaseError
        When the solidus is not between 0 K and the liquidus, the melt fraction of a cell is
        outside 0 to 1 or the layer is thicker than the mantle.
    """
    eos = solver.entropy_eos
    if eos is None:
        return
    phi, r = np.asarray(out.phi_stag, dtype=float), np.asarray(out.r_basic, dtype=float)
    p_cmb = solver._P_basic_flat[:1]
    t_liq = float(eos.temperature(p_cmb, eos.liquidus_entropy(p_cmb))[0])
    t_sol = float(eos.temperature(p_cmb, eos.solidus_entropy(p_cmb))[0])
    below = phi < rfront_loc
    n_bed = below.size if below.all() else int(np.argmin(below))
    bed = float(r[n_bed] - r[0])
    melt_in_range = bool(np.all((phi >= 0.0) & (phi <= 1.0)))
    if not (0.0 < t_sol < t_liq and melt_in_range and 0.0 <= bed <= r[-1] - r[0]):
        raise MantleBaseError(
            f'state of the mantle base out of range: solidus {t_sol:.1f} K, liquidus '
            f'{t_liq:.1f} K, melt fractions {phi.min():.4g} to {phi.max():.4g}, {phi[0]:.4g} in '
            f'the lowest cell, bed {bed:.4g} m'
        )
    output['phi_cmb'] = float(phi[0])
    output['T_cmb_liquidus'], output['T_cmb_solidus'] = t_liq, t_sol
    output['cmb_bed_thickness'] = bed
