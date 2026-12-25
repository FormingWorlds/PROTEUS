"""Integration test: escape removes a thin atmosphere down to ``params.stop.escape.p_stop``.

Source: ``proteus.escape.wrapper.run_escape`` and the mass threshold
``proteus.escape.common.mass_threshold`` in the main loop. Three runs of ``input/dummy.toml``
with trace volatile budgets, dummy escape at a constant rate and a stop at 0.001 bar:
a frozen mantle, where the atmosphere holds every volatile, a molten mantle, which
dissolves 9/10 of them, and a frozen mantle with little sulfur.

Contract clauses checked:
  - the pressure falls at F g / (4 pi R^2) on each step, also where the step limiter sets the
    length so that the step takes 25 % of the atmosphere
  - the run ends with status 15 at the first row at or below p_stop
  - no step above p_stop deletes more than 1 % of the atmosphere on top of escape
  - reservoirs + escaped mass + deleted mass stay constant
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
from helpers import PROTEUS_ROOT, assert_legend_clear

from proteus import Proteus
from proteus.utils.constants import element_list, secs_per_year
from proteus.utils.helper import ReadStatus

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]

RATE = 3.0e7  # escape rate F [kg s-1]
P_STOP = 1.0e-3  # [bar]
# mantle solidus and liquidus [K], and sulfur budget [ppmw]; the magma starts at 4000 K
CASES = {
    'frozen': (9000.0, 9700.0, 0.01),
    'molten': (1700.0, 2700.0, 0.01),
    'frozen, little S': (9000.0, 9700.0, 1.0e-4),
}


@pytest.fixture(scope='module')
def run(tmp_path_factory):
    """Function that runs a case once and returns its helpfile and status code."""

    @functools.cache
    def _run(name):
        t_sol, t_liq, s_ppmw = CASES[name]
        runner = Proteus(config_path=PROTEUS_ROOT / 'input' / 'dummy.toml')
        config, path = runner.config, tmp_path_factory.mktemp('thin') / 'output'
        config.params.out.path = str(path)
        runner.init_directories()
        config.params.out.plot_mod = 0
        config.params.out.archive_mod = 'none'
        dt, stop = config.params.dt, config.params.stop
        dt.initial = dt.minimum = dt.maximum = 30.0
        stop.time.minimum, stop.time.maximum = 0.0, 2.0e3
        stop.solid.enabled, stop.escape.enabled, stop.escape.p_stop = False, True, P_STOP
        els = config.planet.elements
        els.H_budget, els.C_budget, els.N_budget, els.S_budget = 0.01, 0.03, 0.01, s_ppmw
        config.interior_energetics.dummy.mantle_tsol = t_sol
        config.interior_energetics.dummy.mantle_tliq = t_liq
        config.escape.dummy.rate = RATE
        runner.start(resume=False, offline=True)
        return runner.hf_all, ReadStatus(str(path))

    return _run


@pytest.mark.parametrize('name', CASES)
@pytest.mark.physics_invariant
def test_a_thin_atmosphere_ends_at_the_stop_pressure(run, name):
    """Status 15 on the first row at or below p_stop; the mass in the reservoirs closes, and
    what leaves on top of escape is at most 1 % of the atmosphere in any step."""
    hf, status = run(name)
    p = hf['P_surf'].to_numpy()
    assert status == 15
    assert p[-1] <= P_STOP < p[:-1].min()
    assert p[-1] > 0.7 * P_STOP  # the last step is an escape step, not a deletion
    held = sum(
        hf[f'{e}_kg_{r}'] for e in element_list for r in ('atm', 'liquid', 'solid')
    ).to_numpy()
    deleted = hf['esc_kg_floor_deleted'].to_numpy()
    # The dummy chemistry also drops the O of the SO2 of the deleted sulfur.
    gone = deleted * (1.0 + 2.0 * 15.999 / 32.06)
    closed = held + hf['esc_kg_cumulative'].to_numpy() + gone
    np.testing.assert_allclose(closed, closed[0], rtol=1e-12)
    # Each step credits what it adds to the cumulative loss, no more and no less.
    credit, total = hf['esc_step_kg'].to_numpy(), hf['esc_kg_cumulative'].to_numpy()
    assert credit.max() > 0.0
    np.testing.assert_allclose(np.diff(total), credit[1:], rtol=0, atol=np.spacing(total[-1]))
    m_atm = hf['M_atm'].to_numpy()
    assert (np.diff(gone) / m_atm[:-1]).max() <= 0.01
    if name != 'molten':  # no melt gives gas back
        extra = -np.diff(m_atm) - hf['esc_step_kg'].to_numpy()[1:]
        assert np.abs(extra / m_atm[:-1]).max() <= 0.01
    # Edge case: only the scarce sulfur, 0.05 % of the atmosphere, is deleted.
    assert deleted[-1] == (pytest.approx(4.0e14, rel=0.1) if 'little' in name else 0.0)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_pressure_of_a_frozen_planet_follows_the_loss_law(run, validation_plot):
    """dP/dt = -F g / (4 pi R^2), the weight of the gas that leaves, on each step with escape.

    The step limiter ends the run with steps that each take 1/4 of the atmosphere. Each is as
    long as F needs for that 1/4, so these steps follow the same law, and the pressure gives
    the time of each row.
    """
    hf, _ = run('frozen')
    first = int(np.argmax(hf['esc_step_kg'].to_numpy() > 0.0)) - 1  # last row before escape
    t, p = (hf[k].to_numpy()[first:] for k in ('Time', 'P_surf'))
    g, r = float(hf['gravity'].iloc[-1]), float(hf['R_int'].iloc[-1])
    law = RATE * secs_per_year * g / (4.0 * np.pi * r**2) * 1.0e-5  # [bar yr-1]
    slope = -np.diff(p) / np.diff(t)
    np.testing.assert_allclose(slope, law, rtol=1e-10)
    # Discrimination: the weight over the disc pi R^2 gives 4 times the slope.
    assert np.all(np.abs(slope / (4.0 * law) - 1.0) > 0.7)
    t_law = t[0] + (p[0] - p) / law
    np.testing.assert_allclose(t, t_law, rtol=1e-10)

    # The saved limit is the time in which F removes 1/4 of the gas that is left.
    limit = hf['escape_dt_limit'].to_numpy()[first:]
    np.testing.assert_allclose(limit[1:], 0.25 * p[1:] / law, rtol=1e-9)
    assert limit[0] == 0.0
    limited = np.diff(t)[1:] > (1.0 - 1e-9) * limit[1:-1]
    first_limited = int(np.argmax(limited))
    assert 5 <= first_limited <= len(limited) - 5 and np.all(limited[first_limited:])
    np.testing.assert_allclose(p[2:][limited] / p[1:-1][limited], 0.75, rtol=1e-10)
    assert p[-1] <= P_STOP < p[-2]

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.plot(t_law, p, '-', label='loss law')
        ax.plot(t, p, 'o', mfc='none', label='PROTEUS')
        ax.axhline(P_STOP, ls=':', label='stop pressure')
        ax.set_yscale('log')
        ax.set_xlabel('Time [yr]')
        ax.set_ylabel('Surface pressure [bar]')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'escape_wrapper_loss_law')
