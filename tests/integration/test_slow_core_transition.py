"""Slow-tier integration test: the rows of a run while the lowest mantle cell freezes.

A dummy planet of 0.7 Earth masses with the real Aragog entropy solver takes fixed steps of
600 yr, in which the melt fraction of its lowest cell can fall by about 0.1. A call that ends at
each melt level of this cell adds rows with a snapshot in between. The planet loses a fixed heat
flux: a flux that follows the surface would change with each added row, since the atmosphere is
solved again there, and the runs with and without levels would differ by this coupling error.

Design. One run has the default of 32 melt levels, one has 0, and one has 0 and steps 50 times
shorter. A copy of the first run is cut back to a row in the middle of the freezing, where the
last call ended at a level, and resumed.

Invariants asserted:

- The melt fraction of the lowest cell changes by at most 1 level interval between 2 stored
  snapshots, over the whole fall from the liquidus, and every level on the way has a row.
- The levels add rows and move no row of the time-step control.
- The time of each level and the heat flux out of the core between 2 levels are those of the run
  with short steps.
- A resume from a row at a level first ends the step that the level cut, and then follows the
  uninterrupted run.

See also:
- docs/How-to/testing.md
- docs/Explanations/test_framework.md
"""

from __future__ import annotations

import netCDF4 as nc
import numpy as np
import pandas as pd
import pytest

from proteus.config._interior import default_rtol
from tests.integration.test_slow_aragog_resume import (
    _config_with_output_path,
    _cut_back,
    _ensure_aragog_data,
    _snapshot_time,
)

pytestmark = [pytest.mark.slow, pytest.mark.timeout(7200)]

LEVELS = 32  # default of interior_energetics.aragog.cmb_transition_levels
STEP = 6.0e2  # ordinary step [yr]
FLUX = 3.0e5  # heat flux to space [W m-2]
T_END = 4.4e3  # end of the runs [yr]; the fixed flux cools the surface below the tables later
T_FIRST = 2.5e2  # end of the short steps at the start of a run [yr]


def _make_runner(output_dir, levels=None, step=STEP):
    """Runner of the dummy planet with real Aragog and ordinary steps of ``step`` years;
    ``levels`` None keeps the default."""
    from proteus import Proteus

    runner = Proteus(config_path=_config_with_output_path(output_dir))
    cfg = runner.config
    cfg.planet.mass_tot = 0.7
    cfg.planet.temperature_mode = 'isothermal'
    cfg.planet.tsurf_init = 4.0e3
    cfg.atmos_clim.dummy.fixed_flux = FLUX
    cfg.interior_struct.melting_dir = 'Monteux-600'
    cfg.interior_struct.zalmoxis.lookup_nP = 150
    cfg.interior_struct.zalmoxis.lookup_nS = 60
    energetics = cfg.interior_energetics
    energetics.module = 'aragog'
    energetics.rtol = default_rtol('aragog')
    energetics.num_levels = 50
    energetics.heat_tidal = False
    if levels is not None:
        energetics.aragog.cmb_transition_levels = levels
    params = cfg.params
    params.dt.method = 'maximum'
    params.dt.initial = 1.0e2
    params.dt.minimum = 1.0e1
    params.dt.maximum = step
    params.dt.maximum_rel = 0.0
    params.stop.solid.enabled = False
    params.stop.time.minimum = 0.0
    params.stop.time.maximum = T_END
    params.stop.iters.minimum = 1
    params.stop.iters.maximum = 1000
    params.out.write_mod = 1
    params.out.dt_write_rel = 0.0
    params.out.archive_mod = 'none'
    params.out.plot_mod = None
    runner.init_directories()
    return runner


def _run(output_dir, levels=None, step=STEP):
    """Run the planet into ``output_dir`` and return its helpfile."""
    from aragog.parser import _EnergyParameters

    if 'cmb_transition_levels' not in _EnergyParameters.__dataclass_fields__:
        pytest.skip('the installed Aragog has no cmb_transition_levels')
    runner = _make_runner(output_dir, levels, step)
    _ensure_aragog_data(runner)
    runner.start(resume=False, offline=True)
    return runner.hf_all.reset_index(drop=True)


def _stored_melt(run_dir):
    """Times [yr] and melt fractions [1] of the lowest cell in the stored snapshots."""
    paths = sorted((run_dir / 'data').glob('*_int.nc'), key=_snapshot_time)
    melt = []
    for path in paths:
        with nc.Dataset(path) as ds:
            melt.append(float(ds['phi_s'][0]))
    return np.array([_snapshot_time(p) for p in paths]), np.array(melt)


@pytest.fixture(scope='module')
def levels_dir(tmp_path_factory):
    """Folder of the run with the default melt levels."""
    run_dir = tmp_path_factory.mktemp('core_transition') / 'levels'
    _run(run_dir)
    return run_dir


@pytest.mark.slow
@pytest.mark.physics_invariant
def test_the_snapshots_resolve_the_freezing_of_the_lowest_cell(levels_dir):
    """Between 2 stored snapshots the lowest cell loses at most 1 of 32 level intervals of melt, to
    1 % for the level that a call starts on."""
    time, melt = _stored_melt(levels_dir)
    assert melt.max() == pytest.approx(1.0, abs=1e-9)
    assert melt.min() < 0.65, 'the case does not freeze the lowest cell; choose another case'
    assert np.all((melt >= 0.0) & (melt <= 1.0))
    lowest = np.argmin(melt)
    largest = np.abs(np.diff(melt[: lowest + 1])).max()
    assert largest < 1.01 / LEVELS, (
        f'the melt fraction jumps by {largest:.3f} between 2 snapshots'
    )
    in_the_fall = (melt < 1.0) & (time <= time[lowest])
    assert in_the_fall.sum() >= 10


@pytest.fixture(scope='module')
def without_levels(tmp_path_factory):
    """Helpfile of the run with 0 melt levels."""
    return _run(tmp_path_factory.mktemp('core_transition_off') / 'off', levels=0)


@pytest.fixture(scope='module')
def short_steps(tmp_path_factory):
    """Helpfile of the run with 0 melt levels and steps 50 times shorter."""
    return _run(tmp_path_factory.mktemp('core_transition_short') / 'short', 0, STEP / 50.0)


def _rows(run_dir):
    """Helpfile of a run as written to disk."""
    return pd.read_csv(run_dir / 'runtime_helpfile.csv', sep=r'\s+')


def _level_rows(rows):
    """Rows at a melt level, which must be at 32/32, 31/32 and so on, down to the lowest melt
    fraction of the run, with no level left out."""
    level = rows[rows['cmb_cut_step_end'] > 0.0]
    lowest = np.ceil(rows['phi_cmb'].min() * LEVELS - 1e-4)
    expected = np.arange(LEVELS, lowest - 1, -1) / LEVELS
    np.testing.assert_allclose(level['phi_cmb'], expected, rtol=0, atol=1e-3 / LEVELS)
    return level


@pytest.mark.slow
@pytest.mark.physics_invariant
def test_the_levels_add_rows_and_move_no_ordinary_step(levels_dir, without_levels):
    """The ordinary rows of the 2 runs have the same times, and every level has its row.

    With a fixed heat flux the states differ only by the accuracy of the solver, which starts
    again at each level.
    """
    rows = _rows(levels_dir)
    level = _level_rows(rows)
    assert len(level) >= 10
    assert np.all(level['cmb_cut_step_end'] >= level['Time'])
    assert not (without_levels['cmb_cut_step_end'] > 0.0).any()

    ordinary = rows.drop(level.index)
    np.testing.assert_allclose(ordinary['Time'], without_levels['Time'], rtol=1e-9)
    np.testing.assert_allclose(ordinary['phi_cmb'], without_levels['phi_cmb'], atol=2e-5)
    np.testing.assert_allclose(ordinary['T_cmb'], without_levels['T_cmb'], rtol=2e-6)


def _mean_core_flux(rows, times):
    """Mean heat flux out of the core [W m-2] between the ``times`` [yr], from the rows of a run."""
    rows = rows[rows['Time'] >= T_FIRST]
    heat = np.cumsum(rows['F_cmb'] * rows['Time'].diff().fillna(0.0))
    return np.diff(np.interp(times, rows['Time'], heat)) / np.diff(times)


@pytest.mark.slow
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_levels_against_a_run_with_short_steps(
    levels_dir, without_levels, short_steps, validation_plot
):
    """The lowest cell reaches each level at the time of the run with steps of 12 yr, to 1 %, and
    the heat flux out of the core between 2 levels is the same to 2 %.

    Straight lines between the rows of the run without levels miss 1 of these times by more than
    3 tolerances.
    """
    rows = _rows(levels_dir)
    level = _level_rows(rows)
    melt, time = level['phi_cmb'].to_numpy(), level['Time'].to_numpy()
    assert len(level) >= 10

    def times(run):
        """Times [yr] at which the lowest cell of a run falls to the melt fractions ``melt``."""
        run = run[run['Time'] >= T_FIRST]
        return np.interp(-melt[1:], -run['phi_cmb'], run['Time'])

    np.testing.assert_allclose(time[1:], times(short_steps), rtol=1e-2)
    assert np.abs(times(without_levels) / time[1:] - 1.0).max() > 3e-2
    # the short steps meet the liquidus in the step of 12 yr after the last fully molten row
    molten = short_steps.loc[short_steps['phi_cmb'] >= 1.0, 'Time'].max()
    assert 0.999 * molten <= time[0] <= 1.001 * (molten + STEP / 50.0)
    flux = _mean_core_flux(rows, time)
    np.testing.assert_allclose(flux, _mean_core_flux(short_steps, time), rtol=2e-2)
    assert flux[0] < 0.4 * rows.loc[level.index[0], 'F_cmb'], 'no fall at the first freezing'

    def figure():
        """Melt fraction of the lowest cell and heat flux out of the core of the 3 runs."""
        import matplotlib.pyplot as plt

        short, coarse, levels = (
            run[run['Time'] >= T_FIRST] for run in (short_steps, without_levels, rows)
        )
        # the flux of the short steps, as its mean over the time before each row with levels
        ends = np.append(short['Time'].iloc[0], levels['Time'])
        mean = _mean_core_flux(short, ends)
        reference = pd.DataFrame({'Time': ends, 'F_cmb': np.append(mean[0], mean)})
        runs = (
            (short[::3], reference, '-', f'{STEP / 50:.0f} yr steps'),  # 1 row of 3: file size
            (coarse, coarse, 's--', f'{STEP:.0f} yr steps, no levels'),
            (levels, levels, 'o', f'{STEP:.0f} yr steps, {LEVELS} levels'),
        )
        fig, axes = plt.subplots(2, 1, figsize=(6.4, 6.4), sharex=True)
        for melt, flux, style, label in runs:
            axes[0].plot(melt['Time'], melt['phi_cmb'], style, ms=4, label=label)
            # steps of 500 W/m2: single values differ by up to 0.2 % between 2 machines
            axes[1].plot(flux['Time'], np.round(flux['F_cmb'] / 500) / 20, style, ms=4)
        axes[1].lines[0].set_drawstyle('steps-pre')
        axes[0].set_ylabel('Melt fraction,\nlowest cell')
        axes[1].set(xlabel='Time (yr)', ylabel='Core heat flux\n($10^4$ W m$^{-2}$)')
        legend = axes[0].legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=1)
        fig.tight_layout()
        fig.align_ylabels(axes)
        fig.canvas.draw()
        assert legend.get_window_extent().y0 > axes[0].get_window_extent().y1
        upper, lower = (ax.yaxis.label.get_window_extent() for ax in axes)
        assert upper.y0 > lower.y1, 'the axis labels overlap'
        return fig

    validation_plot(figure, 'interior_energetics_core_transition')


@pytest.mark.slow
@pytest.mark.physics_invariant
def test_a_resume_from_a_level_row_ends_the_cut_step(levels_dir, tmp_path):
    """A run that stopped at a level goes on to the end of the cut step and repeats the run."""
    full = _rows(levels_dir)
    level = np.flatnonzero(full['cmb_cut_step_end'] > 0.0)
    seam = int(level[len(level) // 2])
    run_dir = tmp_path / 'resumed'
    _cut_back(levels_dir, run_dir, seam + 1)
    runner = _make_runner(run_dir)
    runner.start(resume=True, offline=True)
    resumed = _rows(run_dir)
    assert len(resumed) == len(full) > seam + 3
    for name in ('Time', 'phi_cmb', 'T_cmb', 'T_magma', 'cmb_cut_step_end'):
        np.testing.assert_allclose(resumed[name], full[name], rtol=1e-5, atol=1e-6)
