"""Slow-tier validation: a coupled run keeps cooling over columns at the AGNI fill value.

The run is ``input/minimal.toml`` with the Proudspire 64-band file, the real AGNI and the real
Aragog interior. After the real AGNI solve of loops 8, 9, 11, 12 and 13, the output is replaced
by the filled steam column of ``test_slow_steam_fill_column.py``: F_atm = -130 W m-2, F_olr equal
to the band count, and every longwave band at the top at the AGNI fill value, read from AGNI.
The filled loops form 2 carry episodes: loops 8 and 9 after the converged solve of loop 7, and
loops 11 to 13 after the converged solve of loop 10. The check must give the filled rows the
fluxes of the last converged solve, hold the time step on them, and stop the run with status 22
at the third such column since the last converged solve (loop 13 on the machine of the stored
plot). The test reads the converged rows and the time-step decisions from the run, so another
convergence pattern of the real AGNI moves the expected rows with it. No Aragog call may fail,
and every call that the CMB closure check covers must keep its miss |r| within the bound of
the check (for a call that Aragog repeats, the refused attempt counts); the test logs
|r|/bound of every call.
A missing AGNI data fetch fails the test: the slow CI shard fetches it, so its absence is a
setup fault, not a reason to skip. Runtime: about 31 minutes on the Linux CI runner and about
35 minutes on an Apple M1 Ultra with other runs on the machine.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

ROOT = Path(__file__).parents[2]
log = logging.getLogger('fwl.' + __name__)  # also into the run log of PROTEUS
FILLED_LOOPS = (8, 9, 11, 12, 13)
F_ATM_FILLED = -130.0  # W m-2, the net flux of the filled steam column


def last_intent_per_loop(log_text: str) -> dict[int, str]:
    """Return the last time-step decision of each coupling loop of a PROTEUS log.

    A loop that keeps its previous interior state after a failed interior step logs a
    second decision; the step takes the last one.
    """
    lines = log_text.splitlines()
    loop, last = None, {}
    for i, line in enumerate(lines):
        if 'Loop counters' in line:
            loop = int(lines[i + 2].split()[-3])  # columns: current, init, maximum
        elif 'Time-stepping intent: ' in line and loop is not None:
            last[loop] = line.split('intent: ')[1]
    return last


def last_converged_row(converged: np.ndarray) -> np.ndarray:
    """Index of the last converged row up to each row, -1 before the first one."""
    return np.maximum.accumulate(np.where(converged, np.arange(len(converged)), -1))


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_coupled_run_carries_the_last_converged_flux_over_filled_columns(
    request, monkeypatch, validation_plot
):
    """Validation: each filled row holds the F_atm of the last converged row before it,
    carries the mark and the count since that row, and holds the time step; T_magma falls
    from row 7 on; no interior step keeps its previous state; the run stops with status 22 at
    the third filled column since the last converged row."""
    from proteus import Proteus
    from proteus.atmos_clim import agni as A
    from proteus.atmos_clim import wrapper as W
    from proteus.interior_energetics.aragog import AragogRunner
    from proteus.utils.coupler import ReadHelpfileFromCSV
    from proteus.utils.data import download_phoenix

    # SOCRATES reads file names of at most 132 bytes, so the output is not under tmp_path
    short = tempfile.TemporaryDirectory(prefix='carry')
    request.addfinalizer(short.cleanup)
    out = Path(short.name) / 'out'

    real_run_agni = A.run_agni
    returned, solved = {}, {}

    def filled(atmos, loops_total, dirs, config, hf_row, write_data=True):
        atmos, res = real_run_agni(atmos, loops_total, dirs, config, hf_row, write_data)
        solved[loops_total] = bool(res['agni_converged']) and loops_total not in FILLED_LOOPS
        if loops_total in FILLED_LOOPS:
            n_band = np.asarray(atmos.band_u_lw).shape[1]
            fill = float(A.jl.AGNI.energy.radtrans.FILL_FINITE_FLUX)
            col = SimpleNamespace(
                band_u_lw=np.full((2, n_band), fill), band_u_sw=np.asarray(atmos.band_u_sw)
            )
            res['F_atm'], res['F_olr'] = F_ATM_FILLED, float(n_band)
            res['atm_nonphysical'] = A.nonphysical_column(
                col, F_ATM_FILLED, float(n_band), float(res['F_sct']), float(res['T_surf'])
            )
            returned[loops_total] = res['atm_nonphysical']
        return atmos, res

    monkeypatch.setattr(A, 'run_agni', filled)

    real_run_solver = AragogRunner.run_solver
    closure, errors = [], []

    def miss_ratio(ledger):
        return abs(ledger['r']) / ledger['bound'] if ledger and 'r' in ledger else None

    def run_solver(self, hf_row, interior_o, *args, **kwargs):
        solver = getattr(interior_o, 'aragog_solver', None)
        if solver is not None:
            solver.cmb_ledger = None  # a call that fails before its check leaves None
        t0 = hf_row['Time']
        try:
            return real_run_solver(self, hf_row, interior_o, *args, **kwargs)
        except Exception as exc:  # PROTEUS keeps the previous interior state or stops the run
            errors.append((t0, repr(exc)[:200]))
            raise
        finally:
            led = getattr(getattr(interior_o, 'aragog_solver', None), 'cmb_ledger', None)
            first = led.get('repeat_of', led) if led else None  # a repeat keeps the refused one
            closure.append(None if not led or led.get('excluded') else miss_ratio(first))
            final = miss_ratio(led)
            what = 'not checked' if final is None else f'|r|/bound = {final:.4g}'
            if led and 'repeat_of' in led:
                what += f', first attempt {miss_ratio(first):.4g}'
            if led and led.get('excluded'):
                what += ' (excluded)'
            log.info('CMB closure: call %d from t = %.6g yr, %s', len(closure), t0, what)

    monkeypatch.setattr(AragogRunner, 'run_solver', run_solver)
    p = Proteus(config_path=str(ROOT / 'input' / 'minimal.toml'))
    p.config.atmos_clim.spectral_group, p.config.atmos_clim.spectral_bands = 'Proudspire', '64'
    p.config.params.out.path = str(out)
    p.config.params.stop.iters.enabled = True
    p.config.params.stop.iters.maximum = 20
    p.init_directories()
    # The AGNI data fetch holds the 64-band file, FWL_DATA need not: the run reads it from AGNI
    sf = Path(p.directories['agni']) / 'res' / 'spectral_files' / 'Proudspire' / '64'
    if not (sf / 'Proudspire.sf').is_file():
        pytest.fail(f'AGNI data not fetched: {sf}')
    monkeypatch.setattr(
        A, 'require_spfile_path', lambda dirs, config: str(sf / 'Proudspire.sf')
    )
    # The default star reads a PHOENIX spectrum and the run starts offline, so fetch it here
    mors = p.config.star.mors
    if p.config.star.module == 'mors' and mors.spectrum_source == 'phoenix':
        if not download_phoenix(alpha=mors.phoenix_alpha, FeH=mors.phoenix_FeH):
            pytest.fail('PHOENIX grid of the default star could not be fetched')

    with pytest.raises(RuntimeError, match='in 3 solves since the last converged'):
        p.start(offline=True)

    assert (out / 'status').read_text().splitlines()[0] == '22'
    hf = ReadHelpfileFromCSV(str(out))
    rows = hf.reset_index(drop=True)
    converged = rows['atm_converged'].to_numpy() == 1
    assert converged.tolist() == [solved[loop] for loop in range(len(rows))]
    # the expected stop: the third filled loop since the last converged row before it
    count, stop = 0, None
    for loop in range(FILLED_LOOPS[-1] + 1):
        if loop in FILLED_LOOPS:
            count += 1
            if count == 3:
                stop = loop
                break
        elif loop < len(rows) and converged[loop]:
            count = 0
    assert stop is not None and len(rows) == stop  # the stop loop writes no row
    assert sorted(returned) == [loop for loop in FILLED_LOOPS if loop <= stop]
    assert all(reason.startswith('64 longwave') for reason in returned.values())

    filled = [r for r in FILLED_LOOPS if r < len(rows)]
    carried = np.flatnonzero(rows['atm_fluxes_carried'] == 1).tolist()
    source = last_converged_row(converged)
    in_a_row = np.arange(len(rows)) - source
    np.testing.assert_array_equal(rows['atm_levels_stale'], in_a_row)
    # the other carried rows: solves in a row that AGNI rejected after a converged one, up to 3, or
    # up to 30 while all rows since it carried and both temperatures are within 1 K of its row
    T, expected = rows[['T_magma', 'T_surf']].to_numpy(), []
    for r in np.flatnonzero(~converged & (source >= 0)):
        start = [T[r, 0], T[r - 1, 1]]  # under a skin, a solve starts from the last T_surf
        near = np.all(np.abs(start - T[source[r]]) <= W.ATMOS_REJECTED_NEAR_DT)
        near = near and set(range(source[r] + 1, r)) <= set(expected)
        limit = W.ATMOS_REJECTED_NEAR_MAX if near else W.ATMOS_REJECTED_CARRY_MAX
        if r in filled or in_a_row[r] <= limit:
            expected.append(r)
    assert carried == expected
    assert np.all(np.isfinite(rows['F_atm']) & (rows['F_atm'] > 0.0))
    dt = np.diff(rows['Time'].to_numpy())
    for r in carried:
        assert rows.at[r, 'atm_converged'] == -1
        for key in ('F_atm', 'F_olr', 'F_sct', 'bond_albedo'):
            assert rows.at[r, key] == pytest.approx(rows.at[source[r], key], rel=1e-12)
        assert rows.at[r, 'atm_nonphysical_iters'] == sum(source[r] < i <= r for i in filled)
    # The step decision that reads row r is the last one of loop r + 1; the stop loop logs one
    log_text = (out / 'proteus_00.log').read_text()
    assert not errors, f'Aragog calls that failed: {errors}'
    checked = [x for x in closure if x is not None]
    assert checked and all(x <= 1.0 for x in checked), f'first-attempt |r|/bound: {checked}'
    last = last_intent_per_loop(log_text)
    reads = {r: last[r + 1] for r in range(len(rows))}
    held = [r for r, intent in reads.items() if intent.startswith('hold')]
    assert held and set(held) <= set(carried)  # holds occur, and only on carried rows
    # the static and the initial steps at the start of the run read no fluxes; after them, the
    # step after a carried row is at most the larger of the previous step and the step floor
    adaptive = [r for r in carried if not reads[r].startswith(('static', 'initial'))]
    assert set(filled) <= set(adaptive)
    assert all(reads[r].startswith(('hold', 'slow down')) for r in adaptive)
    dt_cfg = p.config.params.dt
    for r in (r for r in adaptive if r < len(dt)):
        floor = dt_cfg.minimum + dt_cfg.minimum_rel * rows.at[r, 'Time']
        assert dt[r] <= max(dt[r - 1], floor) * (1.0 + 1e-12)
    # the planet cools on every row from the converged row before the first filled one
    assert np.all(np.diff(T[FILLED_LOOPS[0] - 1 :, 0]) < 0.0)

    # The plot holds only values that are exact by construction: the T_magma of a coupled run
    # differs between platforms by more than the stored-plot tolerance.
    F_atm = rows['F_atm'].to_numpy()
    ratio = np.where(source >= 0, F_atm / F_atm[source], np.nan)
    count = rows['atm_nonphysical_iters'].to_numpy()
    np.testing.assert_array_equal(ratio[carried], np.ones(len(carried)))

    def figure():
        import matplotlib.pyplot as plt

        fig, (top, bot) = plt.subplots(2, 1, figsize=(5.0, 4.6), sharex=True)
        idx = np.arange(len(rows))
        for ax in (top, bot):
            for r in sorted(returned):
                ax.axvspan(r - 0.4, r + 0.4, color='0.5', alpha=0.25, lw=0)
        top.plot(idx, ratio, 'o-', ms=3, lw=1.2)
        top.set(ylabel='$F_\\mathrm{atm}$ ratio', ylim=(0.0, 1.5))
        bot.plot(idx, count, 'o-', ms=3, lw=1.2, label='unusable columns since converged')
        bot.plot([stop], [3], 'x', ms=7, label='stop, status 22')
        bot.axhline(3, ls='--', lw=0.8)
        bot.set(xlabel='Row', ylabel='Count', ylim=(-0.3, 3.4))
        bot.legend(fontsize=8, loc='center left', bbox_to_anchor=(0.0, 0.73))
        fig.tight_layout()
        return fig

    validation_plot(figure, 'atmos_clim_carried_flux_coupled')
