"""Integration test: escape removes a thin atmosphere down to ``params.stop.escape.p_stop``.

Source: ``proteus.escape.wrapper.run_escape`` and the mass threshold
``proteus.escape.common.mass_threshold`` in the main loop. Three runs of ``input/dummy.toml``
with trace volatile budgets, dummy escape at a constant rate and a stop at 0.001 bar:
a frozen mantle, where the atmosphere holds every volatile, a molten mantle, which
dissolves 9/10 of them, and a frozen mantle with little sulfur.

Contract clauses checked:
  - the pressure falls at F g / (4 pi R^2) on each step that the step cap does not limit, by
    25 % on each capped step, and at 0.75 of that rate from the second capped step on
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
    """dP/dt = -F g / (4 pi R^2), the weight of the gas that leaves, on each uncapped step.

    A capped step takes 1/4 of the atmosphere. The step limiter gives the next step the length
    in which F takes 1/4 of the mass before the capped step. That is 1/3 of the mass now, and
    the step takes 1/4 of it: a flux of exactly 0.75 F. The first capped step asks for the
    share ``esc_clamp_frac`` of the mass, so its length is that share of the time to lose all.
    """
    hf, _ = run('frozen')
    first = int(np.argmax(hf['esc_step_kg'].to_numpy() > 0.0)) - 1  # last row before escape
    t, p, clamp = (hf[k].to_numpy()[first:] for k in ('Time', 'P_surf', 'esc_clamp_frac'))
    g, r = float(hf['gravity'].iloc[-1]), float(hf['R_int'].iloc[-1])
    law = RATE * secs_per_year * g / (4.0 * np.pi * r**2) * 1.0e-5  # [bar yr-1]
    slope = -np.diff(p) / np.diff(t)
    capped = clamp[1:] > 0.25
    assert 5 <= np.count_nonzero(~capped) and capped[-1]
    np.testing.assert_allclose(slope[~capped], law, rtol=1e-10)
    # Discrimination: the weight over the disc pi R^2 gives 4 times the slope.
    assert np.all(np.abs(slope[~capped] / (4.0 * law) - 1.0) > 0.7)

    i = int(np.argmax(capped)) + 1  # first capped row
    assert np.all(capped[i - 1 :]) and len(p) - i >= 5
    np.testing.assert_allclose(p[i:] / p[i - 1 : -1], 0.75, rtol=1e-10)
    np.testing.assert_allclose(slope[i:], 0.75 * law, rtol=1e-9)
    # So the pressure and the share of the first capped step give the time of each row.
    t_law = t[0] + (p[0] - p) / law
    t_slow = t_law[i - 1] + clamp[i] * p[i - 1] / law + (p[i] - p) / (0.75 * law)
    np.testing.assert_allclose(t[:i], t_law[:i], rtol=1e-10)
    np.testing.assert_allclose(t[i:], t_slow[i:], rtol=1e-10)
    assert p[-1] <= P_STOP < p[-2]

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.plot(t_law[: i + 1], p[: i + 1], '-', label='law at $F$')
        ax.plot(t_slow[i:], p[i:], '--', label=r'law at $0.75\,F$')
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
