"""The lid seal on the stored rows of its tutorial run.

Invariants checked: replayed on the stored closing rows with escape off, the
leak starts for each species at the step the floor predicts; replayed over the
whole held span with the stored escape and melt fraction, the code gives the
held water, its floor and the atmospheric water of the run on every row, held
water that leaked ends at or above its floor, and the water in the atmosphere
lies above the run that holds it and above the open run.
The stored runs also give the output printed in the tutorial and the spread in
the seal effect over 6 starts.
See ``docs/Validation/outgas/lid_seal.md`` for the comparison.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from helpers import PROTEUS_ROOT

from proteus.config import read_config_object
from proteus.outgas.lid_seal import leak_step
from proteus.outgas.wrapper import run_crystallized

from .test_lid_seal import _assert_legend_clear, _eq_row

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

DATA = Path(__file__).parents[1] / 'data' / 'lid_seal'
CFG = read_config_object(PROTEUS_ROOT / 'input' / 'tutorials' / 'tutorial_lid_seal.toml')
LEAKING = ('H2O', 'CO2', 'CO', 'CH4')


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
    on every row from 684 on, as the falling melt fraction lowers each floor. They
    leak on these rows in the stored run too, which has escape on."""
    row, rows = _closing_row()
    assert rows['row'].tolist() == list(range(683, 697))
    assert (rows[[f'{s}_kg_sealed' for s in LEAKING]].diff()[1:] < 0.0).all(axis=None)
    at_close = dict(row)
    leak_step(CFG, at_close, 1.0e-9)
    for s in LEAKING:
        assert at_close[f'{s}_kg_eq'] == pytest.approx(row[f'{s}_kg_sealed'], rel=1e-15, abs=0)
    for nxt in rows.iloc[1:].itertuples():
        dt = nxt.Time - row['Time']
        row.update({'Time': nxt.Time, 'Phi_global': nxt.Phi_global, 'M_mantle': nxt.M_mantle})
        before = {s: row[f'{s}_kg_sealed'] for s in LEAKING}
        leak_step(CFG, row, dt)
        assert [s for s, m in before.items() if not row[f'{s}_kg_sealed'] < m] == [], nxt.row


def test_the_tutorial_prints_the_numbers_of_the_stored_runs():
    """The output blocks of docs/Tutorials/lid_seal.md hold the values of the stored rows, and
    the 4 tables of stored rows agree with each other where they overlap. The runs end on the
    first row below the melt fraction at which the tutorial config stops, and have its oxygen
    setting. The sealed atmosphere ends with 1.76 times the CO and 0.86 times the CO2 of the
    open one."""
    rows, end = _read(DATA / 'tutorial_closing_rows.csv'), _read(DATA / 'tutorial_end_rows.csv')
    water, starts = _read(DATA / 'tutorial_water.csv'), _read(DATA / 'tutorial_ensemble.csv')
    held = water[water['seal_active'] > 0.5]
    shared = ['Time', 'Phi_global', 'M_mantle']
    assert np.array_equal(
        rows[[*shared, 'H2O_kg_atm', 'H2O_kg_sealed']],
        held[[*shared, 'seal_atm', 'seal_held']].iloc[: len(rows)],
    )
    assert held['seal_eq'].iloc[0] == 0.0  # the leak acts from the next step on
    assert end['run'].tolist() == ['seal', 'open', 'hold']
    seal, off, hold = (end.iloc[i] for i in range(3))
    for run in (seal, off, hold):
        assert [run.Time, run.Phi_global] == water.iloc[-1][shared[:2]].tolist()
    ends = [run.H2O_kg_atm for run in (seal, off, hold)] + [seal.H2O_kg_sealed, seal.H2O_kg_eq]
    columns = ['seal_atm', 'open_atm', 'hold_atm', 'seal_held', 'seal_eq']
    assert ends == water.iloc[-1][columns].tolist()
    molten = (water['Phi_global'] > CFG.params.stop.solid.phi_crit).tolist()
    assert all(molten[:-1]) and not molten[-1]
    assert seal.Time < CFG.params.stop.time.maximum
    assert (rows['fO2_shift_IW_derived'] == CFG.outgas.fO2_shift_IW).all()
    for name in ('closing_rows', 'water', 'end_rows', 'ensemble'):
        head = (DATA / f'tutorial_{name}.csv').read_text().splitlines()[0]
        assert f'planet.fO2_source = "{CFG.planet.fO2_source}"' in head
    assert starts.iloc[0].tolist() == ['printed', 0.0, rows['Time'][0], *ends[:2]]
    assert seal.CO_kg_atm / off.CO_kg_atm == pytest.approx(1.76, abs=5e-3)
    assert seal.CO2_kg_atm / off.CO2_kg_atm == pytest.approx(0.86, abs=5e-3)

    close, leak = rows.iloc[0], rows.iloc[1]
    seal_cfg = CFG.outgas.lid_seal
    stop = CFG.params.stop
    assert stop.solid.enabled and seal_cfg.enabled and not stop.strict
    assert stop.iters.maximum > rows['row'].iloc[0] + len(held)  # rows of the stored run
    assert close.seal_delta >= max(seal_cfg.delta_close, 65.5e3)  # the largest threshold named
    assert close.seal_phi_top < seal_cfg.phi_close
    ratio = (held['seal_held'] / held['seal_eq'])[held['seal_held'].diff() < 0.0]
    printed = f"""
closed at {close.Time:.0f} yr, crust {close.seal_delta / 1e3:.1f} km, top-cell melt fraction {close.seal_phi_top:.1e}, mantle melt fraction {close.Phi_global:.3f}
held: H2O {close.H2O_kg_sealed:.3e} kg, CO2 {close.CO2_kg_sealed:.3e} kg
floor / held water on the first held step: {1.0 / ratio.iloc[0]:.6f}
CO2 first leaks at {leak.Time:.0f} yr, Phi = {leak.Phi_global:.5f}
H2O first leaks at {leak.Time:.0f} yr, Phi = {leak.Phi_global:.5f}
held / floor of water on the rows where it leaks: at least {ratio.min():.6f}
H2O in the atmosphere at {seal.Time / 1e3:.1f} kyr: seal {seal.H2O_kg_atm:.3e} kg, no seal {off.H2O_kg_atm:.3e} kg
surface pressure: seal {seal.P_surf:.3f} bar, no seal {off.P_surf:.3f} bar
held H2O: {seal.H2O_kg_sealed:.3e} kg, floor {seal.H2O_kg_eq:.3e} kg
H2O in the melt without the seal: {off.H2O_kg_liquid:.3e} kg
mantle melt fraction without the seal: {off.Phi_global:.3f}"""
    page = (PROTEUS_ROOT / 'docs' / 'Tutorials' / 'lid_seal.md').read_text()
    blocks = re.findall(r'```text\n(.*?)\n```', page, flags=re.DOTALL)
    assert '\n'.join(blocks[:3]).split('\n') == printed.split('\n')[1:]


def _replay(cfg, held):
    """Held H2O, its floor and the H2O in the atmosphere [kg] on each row of ``held`` after its
    closing row, from the escape and leak code under the config ``cfg``."""
    row, _ = _closing_row()
    assert row['Time'] == held['Time'].iloc[0]
    out = []
    for r in held.iloc[1:].itertuples():
        dt = r.Time - row['Time']
        row.update({'Time': r.Time, 'Phi_global': r.Phi_global, 'M_mantle': r.M_mantle})
        row.update({'esc_step_kg': r.esc_step_kg, 'esc_rate_total': r.esc_rate_total})
        run_crystallized(cfg, row, dt)
        leak_step(cfg, row, dt)
        out.append((row['H2O_kg_sealed'], row['H2O_kg_eq'], row['H2O_kg_atm']))
    return np.array(out)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_tutorial_atmosphere_lies_above_the_held_run_and_the_open_run(
    validation_plot,
):
    """The held span of the stored tutorial run (tau_leak 1e5 yr), replayed from
    its closing row through run_crystallized and leak_step with the stored escape
    and melt fraction of each step, gives the held water, its floor H2O_kg_eq and
    the water in the atmosphere of the run on every row (relative 1e-12). Every
    row on which the held water fell ends at or above its floor. From the closing
    row on, the water in the atmosphere is at or above the run that holds it
    (tau_leak inf) and more than 10 times it at the end. It equals the open run up
    to the closing row, lies above it on every later row, and ends 2 to 4 % above it. With
    tau_leak 100 yr the held water on the same path lags its floor by 1.62e-6 at the
    most, within 5 %, and the run ends 4.27 % above the open run."""
    w = _read(DATA / 'tutorial_water.csv')
    held = w[w['seal_active'] > 0.5]
    stored = held[['seal_held', 'seal_eq', 'seal_atm']].values[1:]
    np.testing.assert_allclose(_replay(CFG, held), stored, rtol=1e-12, atol=0.0)
    fell = held['seal_held'].diff() < 0.0
    assert fell.sum() > 0.5 * len(held)
    assert np.all(held['seal_held'][fell] >= held['seal_eq'][fell] * (1.0 - 1e-12))
    assert np.all(held['seal_atm'] >= held['hold_atm'])
    to_close = w[w['Time'] <= held['Time'].iloc[0]]
    assert len(to_close) > 100 and np.array_equal(to_close['seal_atm'], to_close['open_atm'])
    gap = (held['seal_atm'] / held['open_atm']).values[1:] - 1.0
    assert np.all(gap > 0.0) and 0.02 < gap[-1] < 0.04
    assert held['seal_atm'].iloc[-1] > 10.0 * held['hold_atm'].iloc[-1]
    fast = copy.deepcopy(CFG)
    fast.outgas.lid_seal.tau_leak = 1.0e2
    kept, floor, atm = _replay(fast, held).T
    lag = np.max(kept / floor - 1.0)  # 4.1e-7 with half of this tau_leak
    assert np.all(kept >= floor) and lag == pytest.approx(1.62e-6, rel=0.05)
    gap = atm / held['open_atm'].values[1:] - 1.0
    assert np.all(gap > 0.0) and gap[-1] == pytest.approx(0.0427, abs=5e-5)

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
def test_the_seal_effect_of_the_tutorial_lies_in_one_band_over_round_off_starts():
    """The stored end values of the printed run and of 5 starts whose initial
    superheat is higher by 0.5 to 2.5e-9 K, each with the seal on and off: the seal
    run ends with 3.5 % more water in the atmosphere than the open run of its
    start in each pair. The test bounds the spread of the water and of the closing
    time over the starts."""
    d = _read(DATA / 'tutorial_ensemble.csv')
    more = 100.0 * (d['seal_atm'] / d['open_atm'] - 1.0)
    assert d['dT'].tolist() == pytest.approx([0.5e-9 * k for k in range(6)], abs=1e-13)
    assert (more.min(), more.max()) == pytest.approx((3.5083, 3.5083), abs=1e-4)
    spread = [100.0 * np.ptp(d[c]) / d[c].mean() for c in ('seal_atm', 'open_atm')]
    assert spread == pytest.approx([5.47e-4, 5.23e-4], abs=1e-6)
    assert np.ptp(d['t_close']) == pytest.approx(0.0153, abs=5e-4)
