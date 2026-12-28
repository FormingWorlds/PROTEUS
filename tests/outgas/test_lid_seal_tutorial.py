"""The lid seal on the stored rows of its tutorial run.

Invariants checked: replayed on the stored closing rows with escape off, the
leak starts for each species at the step the floor predicts; replayed over the
whole held span with the stored escape and melt fraction, the code gives the
held water, its floor and the atmospheric water of the run on every row, held
water that leaked ends at or above its floor, and the water in the atmosphere
lies between the run that holds it and the open run; with a fast leak it differs
from the open run by the frozen gas alone.
Older runs with PALEOS v1 give the spread in the seal effect over 6 starts.
See ``docs/Validation/outgas/lid_seal.md`` for the comparison.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from proteus.outgas import lid_seal
from proteus.outgas.lid_seal import leak_step
from proteus.outgas.wrapper import run_crystallized
from proteus.utils.helper import eval_gas_mmw

from .test_lid_seal import _assert_legend_clear, _config, _eq_row

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

DATA = Path(__file__).parents[1] / 'data' / 'lid_seal'
CFG = _config(solubility=True, tau_leak=1.0e5)  # the tutorial settings, crust_rate 0


def _read(path):
    """A stored table with every float exactly as written."""
    return pd.read_csv(path, comment='#', float_precision='round_trip')


def _closing_row():
    """The stored closing row as a sealed helpfile row, with the frozen solve temperature."""
    rows = _read(DATA / 'tutorial_closing_rows.csv')
    row = {**_eq_row({}, {}), **rows.iloc[0].to_dict()}
    row['seal_Tmagma_close'] = max(row['T_magma'], CFG.outgas.T_floor)
    return row, rows


@pytest.mark.physics_invariant
def test_the_closing_row_of_the_tutorial_sits_on_its_floor():
    """Without trapping the floor reservoir is the melt, so on the stored closing
    row each held species is the dissolved mass of the closing solve and equals
    its floor (relative 1e-15): closure is a fixed point of the leak. Replayed
    with escape off over the stored melt fractions, H2O, CO2, CO and CH4 leak
    from the first held step, as the falling melt fraction lowers each floor."""
    row, rows = _closing_row()
    at_close = dict(row)
    leak_step(CFG, at_close, 1.0e-9)
    for s in ('H2O', 'CO2', 'CO', 'CH4'):
        assert at_close[f'{s}_kg_eq'] == pytest.approx(row[f'{s}_kg_sealed'], rel=1e-15, abs=0)
    first = {}
    for nxt in rows.iloc[1:].itertuples():
        dt = nxt.Time - row['Time']
        row.update({'Time': nxt.Time, 'Phi_global': nxt.Phi_global, 'M_mantle': nxt.M_mantle})
        before = {s: row[f'{s}_kg_sealed'] for s in ('H2O', 'CO2', 'CO', 'CH4')}
        leak_step(CFG, row, dt)
        for s, m in before.items():
            if row[f'{s}_kg_sealed'] < m:
                first.setdefault(s, int(nxt.row))
    assert first == dict.fromkeys(('H2O', 'CO2', 'CO', 'CH4'), int(rows['row'].iloc[0]) + 1)


def _replay(cfg, held):
    """Held H2O, its floor, the H2O and the hydrogen in the atmosphere [kg] and the mean
    molar mass [kg mol-1] on each row of ``held`` after its closing row, from the escape
    and leak code under the config ``cfg``."""
    row, _ = _closing_row()
    first = held.iloc[0]
    assert (row['Time'], row['H2O_kg_sealed']) == (first['Time'], first['seal_held'])
    assert row['H2O_kg_atm'] == first['seal_atm'] == first['open_atm'] == first['hold_atm']
    out = []
    for r in held.iloc[1:].itertuples():
        dt = r.Time - row['Time']
        row.update({'Time': r.Time, 'Phi_global': r.Phi_global, 'M_mantle': r.M_mantle})
        row.update({'esc_step_kg': r.esc_step_kg, 'esc_rate_total': r.esc_rate_total})
        run_crystallized(cfg, row, dt)
        leak_step(cfg, row, dt)
        water = (row['H2O_kg_sealed'], row['H2O_kg_eq'], row['H2O_kg_atm'])
        out.append((*water, row['H_kg_atm'], row['atm_kg_per_mol']))
    return np.array(out)


def _frozen_gas_miss(held):
    """Distance of the atmospheric H2O from its estimate under a frozen gas [1].

    Replays ``held`` with tau_leak = 100 yr, where the held H2O sits on its floor,
    and returns ``w_s/w_o - 1`` less its estimate on each row after the closing row,
    for the sealed run ``s`` and the open run ``o``. With ``w`` and ``d`` the moles of
    H2O in the atmosphere and in the melt, ``h`` the moles of H2 bound in the other
    gases and ``mu`` the mean molar mass, equal hydrogen in both runs and the square
    root law, ``d ~ (w mu)^0.5``, give to first order

        w_s/w_o - 1 = [h_o - h_s - 0.5 d_o ln(mu_s/mu_o)] / (w_o + 0.5 d_o).
    """
    _, _, atm, hyd, mu = _replay(_config(solubility=True, tau_leak=1.0e2), held).T
    o = held.iloc[1:]
    m_w, m_h2 = eval_gas_mmw('H2O'), eval_gas_mmw('H2')
    w, d = o['open_atm'].values / m_w, o['open_liquid'].values / m_w
    h_o, h_s = o['open_H'].values / m_h2 - w, hyd / m_h2 - atm / m_w
    estimate = (h_o - h_s - 0.5 * d * np.log(mu / o['open_mmw'].values)) / (w + 0.5 * d)
    return atm / o['open_atm'].values - 1.0 - estimate


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_tutorial_atmosphere_lies_between_the_held_run_and_the_open_run(validation_plot):
    """The held span of the stored tutorial run (tau_leak 1e5 yr), replayed from
    its closing row through run_crystallized and leak_step with the stored escape
    and melt fraction of each step, gives the held water, its floor H2O_kg_eq and
    the water in the atmosphere of the run on every later row (relative 1e-12).
    Every row on which the held water fell ends at or above its floor. The water in
    the atmosphere is at or above the run that holds it (tau_leak inf), more than 10
    times it at the end, and below the open run on every step after closure, 1.165 %
    at the end. With tau_leak 100 yr the same path keeps the held water within 1e-5
    of its floor, crosses the open run once and ends 0.278 % above it."""
    w = _read(DATA / 'tutorial_water.csv')
    held = w[w['seal_active'] > 0.5]
    stored = held[['seal_held', 'seal_eq', 'seal_atm']].values[1:]
    np.testing.assert_allclose(_replay(CFG, held)[:, :3], stored, rtol=1e-12, atol=0.0)
    fell = held['seal_held'].diff() < 0.0
    assert fell.sum() > 0.5 * len(held)
    assert np.all(held['seal_held'][fell] >= held['seal_eq'][fell] * (1.0 - 1e-12))
    assert np.all(held['seal_atm'] >= held['hold_atm'])
    assert held['seal_atm'].iloc[-1] > 10.0 * held['hold_atm'].iloc[-1]
    gap = (held['seal_atm'] / held['open_atm']).values[1:] - 1.0
    assert np.all(gap < 0.0)
    assert gap[-1] == pytest.approx(-0.01165, abs=5e-5)
    kept, floor, atm = _replay(_config(solubility=True, tau_leak=1.0e2), held).T[:3]
    assert np.all(np.isfinite([kept, floor])) and np.all(kept > 0.0) and np.all(floor > 0.0)
    np.testing.assert_allclose(kept, floor, rtol=1e-5, atol=0.0)
    fast = atm / held['open_atm'].values[1:] - 1.0
    k = int(np.argmax(fast > 0.0))
    assert k > 0 and np.all(fast[:k] < 0.0) and np.all(fast[k:] > 0.0)
    assert fast[-1] == pytest.approx(0.00278, abs=5e-5)

    def figure():
        import matplotlib.pyplot as plt

        plt.rcParams['svg.fonttype'] = 'none'  # text as SVG text, not glyph paths
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.5, 7), sharex=True)
        t = w['Time'] / 1e3
        ax.plot(t, w['open_atm'] / 1e15, label='open run')
        ax.plot(t, w['seal_atm'] / 1e15, '--', label=r'seal, $\tau$ = 100 kyr')
        ax.plot(t, w['hold_atm'] / 1e15, ':', label=r'seal, $\tau$ infinite')
        ax.set_ylabel('H$_2$O in the atmosphere\n[$10^{15}$ kg]')
        ax.legend(loc='upper left')
        on = held[held['seal_eq'] > 0.0]
        gap = (on['seal_held'] - on['seal_eq']) / on['seal_held']
        ax2.plot(on['Time'] / 1e3, gap, color=ax.lines[1].get_color())
        ax2.axhline(0.0, ls=':', color=plt.rcParams['text.color'], alpha=0.6)
        ax2.set_ylabel('Held H$_2$O above its floor\n[fraction of held]')
        ax2.set_xlabel('Time [kyr]')
        fig.tight_layout()
        _assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'outgas_lid_seal_tutorial_water')


@pytest.mark.physics_invariant
def test_a_fast_leak_differs_from_the_open_run_by_its_frozen_gas_alone(monkeypatch):
    """With tau_leak 100 yr the water in the atmosphere differs from that of the open
    run by the estimate of :func:`_frozen_gas_miss`, within 0.005 percentage points on
    every held row. The estimate has no fitted number. A water law 0.01 % too high
    moves the floor with it, so the held water still sits on its floor, but the
    atmosphere then misses the estimate on every row."""
    w = _read(DATA / 'tutorial_water.csv')
    held = w[w['seal_active'] > 0.5]
    assert len(held) > 400
    assert np.abs(_frozen_gas_miss(held)).max() < 5e-5
    law = lid_seal._LAW['H2O']
    monkeypatch.setitem(lid_seal._LAW, 'H2O', lambda p: 1.0001 * law(p))
    assert np.abs(_frozen_gas_miss(held)).min() > 5e-5


def test_the_seal_effect_of_the_tutorial_lies_in_one_band_over_round_off_starts():
    """The stored end values of an older PALEOS v1 run and of 5 starts whose initial
    superheat differs by up to 2.5e-9 K, each with the seal on and off: the seal
    run holds 1.730 % more water in the atmosphere at 140 kyr than the open run of
    its start in each start; over the 6 starts the water spreads by 7.2e-4 % with
    the seal and 9.6e-4 % without it, and the closing time by 2.5 yr."""
    d = _read(DATA / 'tutorial_ensemble.csv')
    more = 100.0 * (d['seal_atm'] / d['open_atm'] - 1.0)
    printed, starts = d['run'] == 'printed', d[d['run'] != 'printed']
    assert printed.sum() == 1 and len(starts) == 5
    assert starts['dT'].max() < 2.5e-9 * (1 + 1e-6)
    assert (more.min(), more.max()) == pytest.approx((1.730, 1.730), abs=5e-4)
    spread = [100.0 * np.ptp(d[c]) / d[c].mean() for c in ('seal_atm', 'open_atm')]
    assert spread == pytest.approx([7.2e-4, 9.6e-4], abs=5e-5)
    assert np.ptp(d['t_close']) == pytest.approx(2.5, abs=0.05)
