"""
Validation of a coupled run on trace oxygen under ``planet.fO2_source = "from_O_budget"``.

Invariant: in a 1 Earth-mass run with atmodeller, only escape removes oxygen: on each helpfile
row the drop of ``O_kg_total`` equals the O escape share of the log. After the budget crosses
``outgas.mass_thresh`` the IW offset falls at the rate of a fixed atmosphere once the H2 term
of the melt law is taken out, and 5 resumed starts with the O budget changed by k 1e-12 stay
within ``outgas.solver_rtol`` of a control start that repeats the run bit for bit. The run, the
starts and the tool that stores them: ``tools/verification/trace_oxygen/store_run.py``. See
``docs/Validation/outgas/atmodeller.md``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

_ROOT = Path(__file__).parents[2]
_DIR = _ROOT / 'tools' / 'verification' / 'trace_oxygen'
DATA = _ROOT / 'tests' / 'data' / 'trace_oxygen' / 'earth_mass_run.npz'
MASS_THRESH = 1e16  # kg, outgas.mass_thresh of the run config
SOLVER_RTOL = 1e-4  # outgas.solver_rtol of the run config
RATE_BAND = (3.4, 4.0)  # IW units per decade, fixed atmosphere at 3700 K (Sieverts case)
T_LATE = 3000.0  # yr; after it escape removes O only on rows that start above MASS_THRESH


def _tool():
    """Load store_run.py of the tools folder."""
    spec = importlib.util.spec_from_file_location('store_run_uut', _DIR / 'store_run.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


TOOL = _tool()


def _case(case):
    return TOOL.read_case(DATA, case)


def _closure(frame):
    """Relative misfit of the O drop on rows with an escape share, and the O change elsewhere."""
    drop = -np.diff(frame.O_kg_total.to_numpy())
    share = frame.O_share.to_numpy()[1:]
    on = share > 0
    return np.abs(drop[on] - share[on]) / share[on], drop[~on]


def _crossing(run):
    """Index of the first row at or below MASS_THRESH."""
    return int(np.flatnonzero(run.O_kg_total.to_numpy() <= MASS_THRESH)[0])


def _figure(run):
    def figure():
        import matplotlib.pyplot as plt
        from matplotlib.ticker import LogLocator, MaxNLocator, MultipleLocator, NullLocator

        fig, ax = plt.subplots(2, 1, sharex=True, figsize=(7.0, 4.8), layout='constrained')
        colour = plt.rcParams['axes.prop_cycle'].by_key()['color']
        on = run.Time > 0  # the 3 start rows at t = 0 are left out
        t = run.Time[on]
        ax[0].semilogy(t, run.O_kg_total[on], color=colour[0], lw=1.2)
        ax[0].axhline(MASS_THRESH, color=colour[1], ls='--', lw=1)
        ax[0].set_ylabel('O [kg]')
        ax[0].yaxis.set_minor_locator(NullLocator())
        ax[0].yaxis.set_major_locator(LogLocator(numticks=4))
        ax[1].plot(t, run.fO2_shift_IW_derived[on], color=colour[0], lw=1.2)
        ax[1].set_ylabel(r'$\Delta$IW')
        ax[1].set_xlabel('Time [yr]')
        ax[1].yaxis.set_major_locator(MultipleLocator(5))
        for a in ax:
            a.xaxis.set_major_locator(MaxNLocator(4))
        return fig

    return figure


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_only_escape_removes_oxygen_in_the_run_and_in_each_start(validation_plot):
    """Each row with a logged O share drops O_kg_total by exactly that share; no other row
    changes it. The share is the drop the escape step writes, so a step other than escape
    that changes O breaks the equality. Holds for the run and for the 6 resumed starts."""
    for case in TOOL.CASES:
        misfit, other = _closure(_case(case))
        assert misfit.size > 0, case
        assert not np.any(misfit), (case, misfit.max())
        assert not np.any(other), case
    run = _case('run')
    assert _closure(run)[0].size == 448
    validation_plot(_figure(run), 'outgas_trace_oxygen_run')


@pytest.mark.physics_invariant
def test_the_offset_falls_at_the_fixed_atmosphere_rate_once_the_h2_term_is_taken_out():
    """From the crossing to 3000 yr the offset falls by less than 4 units per decade of O,
    because escape also lowers pH2; adding back 2 units per decade of pH2 (the H2O melt law,
    exponent 1/2) gives a rate inside the band of the fixed atmosphere."""
    run = _case('run')
    i = _crossing(run)
    j = int(np.flatnonzero(run.Time.to_numpy() <= T_LATE)[-1])
    assert i == TOOL.FIRST + 1
    p_step = (run.P_surf / run.P_surf.shift() - 1).to_numpy()
    assert p_step[i - 10 : i].min() <= p_step[i] <= p_step[i - 10 : i].max()
    d_o = np.log10(run.O_kg_total[j] / run.O_kg_total[i])
    rate = (run.fO2_shift_IW_derived[j] - run.fO2_shift_IW_derived[i]) / d_o
    corrected = rate + 2 * np.log10(run.H2_bar[j] / run.H2_bar[i]) / d_o
    assert 2.0 < rate < RATE_BAND[0]
    assert RATE_BAND[0] <= corrected <= RATE_BAND[1]


@pytest.mark.physics_invariant
def test_escape_is_capped_on_the_trace_rows_and_stops_below_the_threshold():
    """The escape step cap acts on nearly every trace row to 3000 yr; later, O falls only on
    rows whose atmosphere starts above MASS_THRESH."""
    run = _case('run')
    i = _crossing(run)
    t = run.Time.to_numpy()
    trace = slice(i, int(np.flatnonzero(t <= T_LATE)[-1]) + 1)
    assert (run.esc_clamp_frac[trace] > 0.5).mean() > 0.95
    late = np.flatnonzero(t > T_LATE)
    escaped = run.O_share.to_numpy()[late] > 0
    above = run.M_vol_atm.to_numpy()[late - 1] > MASS_THRESH
    assert escaped.sum() > 0
    assert np.array_equal(escaped, above)


@pytest.mark.physics_invariant
def test_the_resumed_starts_repeat_the_run_and_stay_within_the_solver_tolerance():
    """The control start equals the run on each common row but the last, which the stop time
    cuts; a kicked start differs in O from the first resumed row on and stays within
    SOLVER_RTOL of the control in O, P_surf and the offset."""
    run, control = _case('run'), _case('s0')
    first = TOOL.FIRST
    n = len(control) - 1
    cols = list(TOOL.COLUMNS)
    pd.testing.assert_frame_equal(
        control[cols].iloc[:n].reset_index(drop=True),
        run[cols].iloc[first : first + n].reset_index(drop=True),
        check_exact=True,
    )
    kick = TOOL.read_meta(DATA)['kick']
    for k in range(1, 6):
        start = _case(f's{k}')
        assert start.O_kg_total[0] == control.O_kg_total[0] * (1 + k * kick), k
        m = min(len(start), len(control)) - 1
        assert start.O_kg_total[1] != control.O_kg_total[1], k
        for c in ('O_kg_total', 'P_surf'):
            rel = np.abs(start[c][1:m] / control[c][1:m] - 1)
            assert rel.max() < SOLVER_RTOL, (k, c)
        diw = np.abs(start.fO2_shift_IW_derived[1:m] - control.fO2_shift_IW_derived[1:m])
        assert diw.max() < SOLVER_RTOL, k


def test_the_stored_runs_name_their_commit_and_config():
    """The stored file names an existing config and a 40-character commit for each case."""
    meta = TOOL.read_meta(DATA)
    assert (_ROOT / meta['config']).is_file()
    assert set(meta['commits']) == set(TOOL.CASES)
    assert all(len(c) == 40 for c in meta['commits'].values())


def test_the_tool_stores_every_case_and_reads_it_back(tmp_path):
    """A run of 3 rows and starts of FIRST + 2 rows round-trip with their shares and commit."""
    sha = 'a' * 40

    def write(d, rows, log_name, extends):
        d.mkdir(parents=True)
        frame = pd.DataFrame({c: np.arange(rows, dtype=float) + 0.5 for c in TOOL.COLUMNS})
        frame.to_csv(d / 'runtime_helpfile.csv', sep='\t', index=False)
        lines = [f'PROTEUS git hash  {sha}']
        for e in range(extends):
            lines += [
                f'Escape share of O: {e + 1}.0 kg, floor deleted 0 kg',
                'Extending helpfile with new row',
            ]
        (d / log_name).write_text('\n'.join(lines))

    write(tmp_path / 'run', 3, 'proteus_00.log', 2)
    for case in TOOL.CASES[1:]:
        write(tmp_path / 'starts' / case, TOOL.FIRST + 2, 'proteus_01.log', 1)
    npz = tmp_path / 'out.npz'
    TOOL.main([str(tmp_path / 'run'), str(tmp_path / 'starts'), str(npz)])
    run = TOOL.read_case(npz, 'run')
    assert np.isnan(run.O_share[0])
    np.testing.assert_array_equal(run.O_share[1:], [1, 2])
    start = TOOL.read_case(npz, 's3')
    assert len(start) == 2
    np.testing.assert_array_equal(start.Time, [TOOL.FIRST + 0.5, TOOL.FIRST + 1.5])
    assert np.isnan(start.O_share[0])
    np.testing.assert_array_equal(start.O_share[1:], [1])
    assert TOOL.read_meta(npz)['commits']['s5'] == sha
