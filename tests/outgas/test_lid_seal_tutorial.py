"""The lid seal on the stored rows of its tutorial run.

Invariants checked: replayed on the stored closing rows with escape off, the
leak starts for each species at the step the floor predicts; replayed over the
whole held span with the stored escape and melt fraction, the code gives the
held water, its floor and the atmospheric water of the run on every row, held
water that leaked ends at or above its floor, and the water in the atmosphere
lies between the run that holds it and the open run; with a fast leak its distance to the
open run follows the first-order estimate for a frozen gas.
Older runs with PALEOS v1 give the spread in the seal effect over 6 starts.
See ``docs/Validation/outgas/lid_seal.md`` for the comparison.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from unittest.mock import patch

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


def _frozen_gas_estimate(w_o, d_o, h_o, h_s, mu_ratio):
    """First-order ``w_s/w_o - 1`` [1] of the H2O in the atmosphere, ``w``, between a sealed
    run ``s`` whose melt keeps its dissolved equilibrium and an open run ``o``.

    ``w_o`` and ``d_o`` are the H2O in the atmosphere and in the melt, ``h`` the H2 bound in
    the other gases [mol], and ``mu_ratio`` the mean molar mass of the gas, sealed over open.
    Follows from equal hydrogen ``w + d + h`` and the square root law of Sossi et al.
    (2023), ``d ~ (w mu)^0.5``; derived in ``docs/Validation/outgas/lid_seal.md``.
    """
    return (h_o - h_s - 0.5 * d_o * np.log(mu_ratio)) / (w_o + 0.5 * d_o)


def _moles(water, hydrogen):
    """H2O and the H2 bound in the other gases [mol] of an atmosphere with ``water`` kg of
    H2O and ``hydrogen`` kg of H in all its gases."""
    w = water / eval_gas_mmw('H2O')
    return w, hydrogen / eval_gas_mmw('H2') - w


def _held_rows():
    """The stored rows of the tutorial run under the seal, closing row first."""
    w = _read(DATA / 'tutorial_water.csv')
    return w[w['seal_active'] > 0.5]


@cache
def _fast_leak(law_factor=1.0):
    """Replay of :func:`_held_rows` with tau_leak = 100 yr and the water law times ``law_factor``.

    Returns, on each row after the closing row, the held H2O and its floor [kg], and
    ``w_s/w_o - 1`` against the open run with its estimate [1]."""
    held, law = _held_rows(), lid_seal._LAW['H2O']
    with patch.dict(lid_seal._LAW, H2O=lambda p: law_factor * law(p)):
        kept, floor, atm, hyd, mu = _replay(_config(solubility=True, tau_leak=1.0e2), held).T
    o = held.iloc[1:]
    w_o, h_o = _moles(o['open_atm'].values, o['open_H'].values)
    d_o, h_s = o['open_liquid'].values / eval_gas_mmw('H2O'), _moles(atm, hyd)[1]
    estimate = _frozen_gas_estimate(w_o, d_o, h_o, h_s, mu / o['open_mmw'].values)
    return kept, floor, atm / o['open_atm'].values - 1.0, estimate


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
    at the end."""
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


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.timeout(60)
def test_a_fast_leak_follows_the_estimate_for_a_frozen_gas(validation_plot):
    """With tau_leak 100 yr the replay of the held span keeps the held water within 1e-5
    of its floor. The water in the atmosphere crosses that of the open run once and ends
    0.278 % above it, and on every row this difference equals the estimate of
    :func:`_frozen_gas_estimate` (square root law of Sossi et al. 2023, no fitted number)
    within 0.005 percentage points."""
    kept, floor, gap, estimate = _fast_leak()
    assert len(gap) > 400
    assert np.all(np.isfinite([kept, floor])) and np.all(kept > 0.0) and np.all(floor > 0.0)
    np.testing.assert_allclose(kept, floor, rtol=1e-5, atol=0.0)
    k = int(np.argmax(gap > 0.0))
    assert k > 0 and np.all(gap[:k] < 0.0) and np.all(gap[k:] > 0.0)
    assert gap[-1] == pytest.approx(0.00278, abs=5e-5)
    np.testing.assert_allclose(gap, estimate, rtol=0.0, atol=5e-5)

    def figure():
        import matplotlib.pyplot as plt

        plt.rcParams['svg.fonttype'] = 'none'  # text as SVG text, not glyph paths
        _, _, bad_gap, bad_estimate = _fast_leak(1.0001)
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.5, 7), sharex=True)
        t = _held_rows()['Time'].values[1:] / 1e3
        ax.plot(t, 100 * gap, label=r'seal, $\tau$ = 100 yr')
        ax.plot(t, 100 * estimate, '--', label='estimate')
        ax.set_ylabel('Atmospheric H$_2$O\nabove the open run [%]')
        ax.legend(loc='upper left')
        ax2.plot(t, 100 * (gap - estimate), label='water law of the code')
        ax2.plot(t, 100 * (bad_gap - bad_estimate), '-.', label='water law 0.01 % too high')
        for y in (-0.005, 0.005):
            ax2.axhline(y, ls=':', color=plt.rcParams['text.color'], alpha=0.6)
        ax2.set_ylim(-0.025, 0.02)
        ax2.set_ylabel('Seal minus estimate\n[percentage points]')
        ax2.set_xlabel('Time [kyr]')
        ax2.legend(loc='upper right')
        fig.tight_layout()
        _assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'outgas_lid_seal_fast_leak')


@pytest.mark.physics_invariant
def test_a_water_law_that_is_slightly_too_high_misses_the_estimate_on_every_row():
    """A water law 0.01 % too high moves the floor and the held water together, so the held
    water still agrees with its floor within 1e-5, but the atmosphere holds less water than
    the estimate by 0.0172 to 0.0201 percentage points, above its tolerance of 0.005."""
    kept, floor, gap, estimate = _fast_leak(1.0001)
    assert np.all(np.isfinite(kept)) and np.all(floor > 0.0)
    np.testing.assert_allclose(kept, floor, rtol=1e-5, atol=0.0)
    miss = gap - estimate
    assert np.all(miss < -5e-5)
    assert (miss.min(), miss.max()) == pytest.approx((-2.006e-4, -1.724e-4), rel=1e-3)


@pytest.mark.physics_invariant
def test_the_frozen_gas_estimate_is_the_first_order_of_the_exact_balance():
    """The root of ``w + d_o (w mu_ratio / w_o)^0.5 + h_s = w_o + d_o + h_o`` differs from
    the estimate by a second-order term: 4 times less at half the difference between the
    runs. An estimate with one changed input misses the root by more than 10 times this
    difference. The hydrogen of the other gases that the estimate reads equals the
    stored H2 on the closing row of the tutorial (relative 1e-3), as CH4 is negligible."""
    w_o, d_o, h_s = 2.0, 3.0, 0.7

    def exact(eps):
        b, c = d_o * np.sqrt(1.0 + eps), w_o + d_o + 2.0 * eps
        root = (np.sqrt(b**2 + 4.0 * w_o * c) - b) / (2.0 * w_o)  # (w_s / w_o)^0.5
        return root**2 - 1.0

    def estimate(eps, w=w_o, d=d_o, h=h_s, mu=1.0):
        return _frozen_gas_estimate(w, d, h_s + 2.0 * eps, h, 1.0 + mu * eps)

    row = _closing_row()[0]
    other = _moles(row['H2O_kg_atm'], row['H_kg_atm'])[1]
    assert other == pytest.approx(row['H2_mol_atm'], rel=1e-3)

    miss = [exact(eps) - estimate(eps) for eps in (1e-3, 5e-4)]
    assert miss[0] / miss[1] == pytest.approx(4.0, rel=0.01)
    for wrong in ({'w': 0.0}, {'d': 0.0}, {'h': 0.0}, {'mu': 0.0}, {'d': 2.0 * d_o}):
        assert abs(exact(1e-3) - estimate(1e-3, **wrong)) > 10.0 * abs(miss[0]), wrong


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
