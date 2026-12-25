"""Validation of the crust that grows past the top cell in a coupled run, from stored rows.

Invariant: a crust that thickens by conduction loses less heat in each step. In a coupled run
with ``lid_mush_base`` the mean interior flux of a step never rises once the lid fills 0.7 of
its cell, also when the crust enters the cell below. The rows are in
``tests/data/lid_crust/coupled_rows.json``; see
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
# Largest change of the mean flux of a step from the lid at 0.7 of the cell on.
STEP_LIMIT = 0.10
# Largest rise of the flux at the end of a step.
END_RISE = 0.03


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
    """Phrases of the page with the numbers of the stored rows."""
    d, t = STAYS['lid_delta'], STAYS['Time']
    dF, tF = _changes(STAYS, 'F_int')
    dA, tA = _changes(STAYS, 'F_atm')
    k, F = _jump(), OVER['F_int']
    big, small, rise = np.argmin(dF), np.argmax(dF), np.argmax(dA)
    return [
        f'fills 0.7 of the top cell at {t[np.argmax(d >= 70.0)]:.0f} years',
        f'its growth stop of 80 m at {t[np.argmax(d >= 79.99)]:.0f} years',
        f'between {-100 * dF[small]:.1f} and {-100 * dF[big]:.1f} % in each of the {dF.size} steps',
        f'largest at {tF[big]:.0f} years',
        f'rises once, by {100 * dA[rise]:.1f} % at {tA[rise]:.0f} years',
        f'from {F[k - 1]:.0f} to {F[k]:,.0f} W m$^{{-2}}$ at {OVER["Time"][k]:.0f} years',
        f'a factor of {F[k] / F[k - 1]:.0f}',
        f'{1e5 * np.max(np.abs(STAYS["E_residual_cons_frac"])):.1f} $\\times 10^{{-5}}$',
    ]


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_flux_of_a_coupled_run_falls_smoothly_past_the_top_cell(validation_plot):
    """From the lid at 0.7 of its cell on, the mean flux of each step falls, by at most 10 %,
    and the flux at the end of a step rises by at most 3 %. The lid reaches its growth stop, so
    the crust goes on into the next cell inside this span. The same run with a lid that is
    handed over to the mesh breaks the limit by more than a factor of 1000."""
    dF, t = _changes(STAYS, 'F_int')
    assert dF.size > 50 and t[-1] >= 4000.0
    assert np.all(dF < 0.0) and np.min(dF) > -STEP_LIMIT
    assert np.max(_changes(STAYS, 'F_atm')[0]) < END_RISE
    d = STAYS['lid_delta']
    assert np.all(np.diff(d) >= -1e-3) and d[-1] == pytest.approx(0.8 * TOP_CELL, rel=1e-3)
    assert np.all(STAYS['lid_weight'] == 1.0)
    assert np.max(np.abs(STAYS['E_residual_cons_frac'])) < 1e-4
    k = _jump()
    assert OVER['lid_delta'][k - 2] > 0.65 * TOP_CELL
    assert OVER['F_int'][k] / OVER['F_int'][k - 1] - 1.0 > 1000.0 * STEP_LIMIT

    def figure():
        import matplotlib.pyplot as plt
        from matplotlib.ticker import NullLocator

        fig, axes = plt.subplots(2, 1, figsize=(6.4, 6.4), sharex=True)
        n = _jump() + 1
        axes[0].loglog(OVER['Time'][:n], OVER['F_int'][:n], 'C1:', label='lid handed over')
        axes[0].loglog(STAYS['Time'], STAYS['F_int'], 'C0-', label='lid stays')
        axes[0].set(ylabel='Flux [W m$^{-2}$]')
        axes[0].legend(fontsize=9, loc='upper right')
        axes[1].axhspan(-100 * STEP_LIMIT, 0.0, color='0.5', alpha=0.2, lw=0, label='limit')
        axes[1].plot(t, 100.0 * dF, 'C0-', label='lid stays')
        axes[1].set(xlabel='Time [yr]', ylabel='Change [%]', ylim=(-13.0, 6.0))
        axes[1].legend(fontsize=9, loc='upper right', ncols=2)
        axes[1].set_xticks([300, 500, 1000, 2000, 4000], ['300', '500', '1000', '2000', '4000'])
        axes[1].xaxis.set_minor_locator(NullLocator())
        fig.tight_layout()
        return fig

    validation_plot(figure, 'interior_energetics_lid_crust_coupled')


@pytest.mark.physics_invariant
def test_the_page_states_the_numbers_of_the_stored_crust_rows():
    """Each number of the case on the Validation page, in its phrase, comes from the rows."""
    text = PAGE.read_text()
    assert text.count(HEADING) == 1
    section = text.split(HEADING, 1)[1].split('\n## ', 1)[0]
    missing = [f for f in _facts() if not re.search(r'(?<![\d.])' + re.escape(f), section)]
    assert missing == []
