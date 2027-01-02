"""Validation of the crust that grows past the top cell in a coupled run, from stored rows.

Invariant: a crust that thickens by conduction over an almost solid mantle loses less heat with
time. In a coupled run with ``lid_mush_base`` the mean interior flux of a step falls once the lid
fills 0.7 of its cell, also when the last melt of the top cell is gone and the crust enters the
cell below. The rows are in ``tests/data/lid_crust/coupled_rows.json``; see
``docs/Validation/interior_energetics/aragog.md``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

DATA = Path(__file__).parents[1] / 'data' / 'lid_crust' / 'coupled_rows.json'
PAGE = Path(__file__).parents[2] / 'docs' / 'Validation' / 'interior_energetics' / 'aragog.md'
HEADING = '## A crust that grows past the top cell in a coupled run'
RUNS = json.loads(DATA.read_text())
STAYS = {k: np.array(v) for k, v in RUNS['stays'].items()}
OVER = {k: np.array(v) for k, v in RUNS['handed_over'].items()}
TOP_CELL = 100.0  # m
# Largest fall of the flux in a step from the lid at 0.7 of the cell on.
FALL_LIMIT = 0.10
# Largest energy residual, as a fraction of the heat that the mantle has lost since the start.
RESIDUAL_LIMIT = 2e-4


def _changes(run, key):
    """Relative change of ``key`` in each step after the lid first fills 0.7 of the top cell,
    and the time [yr] at the end of the step."""
    first = int(np.argmax(run['lid_delta'] >= 0.7 * TOP_CELL))
    F = run[key][first:]
    return F[1:] / F[:-1] - 1.0, run['Time'][first + 1 :]


def _jump():
    """Index of the row of the other run whose step starts without a lid."""
    return int(np.argmax(OVER['lid_delta'] == 0.0)) + 1


def _facts():
    """Return page phrases with numbers computed from the stored rows.

    Notes
    -----
    The range for ``F_atm`` includes the shortened final step.
    The page test checks only the phrases in this list.
    """
    d, t = STAYS['lid_delta'], STAYS['Time']
    dF, tF = _changes(STAYS, 'F_int')
    dA, _ = _changes(STAYS, 'F_atm')
    dt, _ = _changes(STAYS, 'Time')
    k, F = _jump(), OVER['F_int']
    fall = np.argmin(dF)
    residual = [1e4 * np.max(np.abs(r['E_residual_cons_frac'])) for r in (STAYS, OVER)]
    return [
        f'fills 0.7 of the top cell at {t[np.argmax(d >= 70.0)]:.0f} years',
        f'its growth stop of 80 m at {t[np.argmax(d >= 79.99)]:.0f} years',
        f'up to {100 * np.max(dt):.1f} % of the time',
        f'falls in each of the {dF.size} steps, by at most {-100 * dF[fall]:.1f} %, '
        f'in the step to {tF[fall]:.0f} years',
        f'end of a step falls by {-100 * dA.max():.1f} to {-100 * dA.min():.1f} %',
        f'from {F[k - 1]:.1f} to {F[k]:,.0f} W m$^{{-2}}$ at {OVER["Time"][k]:.0f} years',
        f'a factor of {F[k] / F[k - 1]:.0f}',
        f'{residual[0]:.1f} $\\times 10^{{-4}}$ of the heat that the mantle has lost',
        f'handed over has {residual[1]:.1f} $\\times 10^{{-4}}$',
    ]


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_flux_of_a_coupled_run_falls_smoothly_past_the_top_cell(validation_plot):
    """From the lid at 0.7 of its cell on, the mean flux of a step and the flux at its end fall in
    every step, by at most 10 %. The lid reaches its growth stop, so the crust goes on into the
    next cell inside this span. The same run with a lid that is handed over to the mesh raises
    the flux by more than 1000 times this limit."""
    dF, t = _changes(STAYS, 'F_int')
    assert dF.size > 50 and t[-1] >= 4000.0
    for change in (dF, _changes(STAYS, 'F_atm')[0]):
        assert np.min(change) > -FALL_LIMIT and np.max(change) < 0.0
    d = STAYS['lid_delta']
    assert np.all(np.diff(d) >= -1e-3) and d[-1] == pytest.approx(0.8 * TOP_CELL, rel=1e-3)
    np.testing.assert_array_equal(STAYS['lid_weight'], 1.0)
    assert np.max(np.abs(STAYS['E_residual_cons_frac'])) < RESIDUAL_LIMIT
    k = _jump()
    assert OVER['lid_delta'][k - 2] > 0.65 * TOP_CELL
    assert OVER['F_int'][k] / OVER['F_int'][k - 1] - 1.0 > 1000.0 * FALL_LIMIT

    def figure():
        import matplotlib.pyplot as plt
        from matplotlib.ticker import NullLocator

        fig, axes = plt.subplots(2, 1, figsize=(6.4, 6.4), sharex=True)
        n = _jump() + 1
        axes[0].loglog(OVER['Time'][:n], OVER['F_int'][:n], 'C1:', label='lid handed over')
        axes[0].loglog(STAYS['Time'], STAYS['F_int'], 'C0-', label='lid stays')
        axes[0].set(ylabel='Flux [W m$^{-2}$]')
        axes[0].legend(fontsize=9, loc='upper right')
        axes[1].axhspan(-100 * FALL_LIMIT, 0.0, color='0.5', alpha=0.2, lw=0, label='limit')
        axes[1].plot(t, 100.0 * dF, 'C0-', label='lid stays')
        axes[1].set(xlabel='Time [yr]', ylabel='Change [%]', ylim=(-13.0, 4.0))
        axes[1].legend(fontsize=9, loc='upper right', ncols=2)
        axes[1].set_xticks([300, 500, 1000, 2000, 4000], ['300', '500', '1000', '2000', '4000'])
        axes[1].xaxis.set_minor_locator(NullLocator())
        fig.tight_layout()
        return fig

    validation_plot(figure, 'interior_energetics_lid_crust_coupled')


@pytest.mark.physics_invariant
def test_the_page_states_the_numbers_of_the_stored_crust_rows():
    """Check the selected numerical phrases on the Validation page against the stored rows."""
    text = PAGE.read_text()
    assert text.count(HEADING) == 1
    section = text.split(HEADING, 1)[1].split('\n## ', 1)[0]
    missing = [
        f for f in _facts() if not re.search(rf'(?<![\d.]){re.escape(f)}(?!\d)', section)
    ]
    assert missing == []
