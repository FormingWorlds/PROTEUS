"""Slow-tier integration test: the rows of a run while the lowest mantle cell freezes.

A dummy planet of 0.7 Earth masses with the real Aragog entropy solver takes fixed steps of
600 yr, in which the melt fraction of its lowest cell can fall by about 0.1. A call that ends at
each melt level of this cell adds rows with a snapshot in between. The planet loses a fixed heat
flux: a flux that follows the surface would change with each added row, since the atmosphere is
solved again there, and the runs with and without levels would differ by this coupling error.

Design. One run has the default of 32 melt levels and one has 0. A copy of the first run is
cut back to a row in the middle of the freezing, where the last call ended at a level, and
resumed.

Invariants asserted:

- The melt fraction of the lowest cell changes by less than 1.5 level intervals between 2
  stored snapshots, over the whole fall from the liquidus.
- The levels add rows and move no row of the time-step control.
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
T_END = 5.0e3  # end of the runs [yr]


def _make_runner(output_dir, levels=None):
    """Runner of the dummy planet with real Aragog; ``levels`` None keeps the default."""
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
    params.dt.maximum = STEP
    params.dt.maximum_rel = 0.0
    params.stop.solid.enabled = False
    params.stop.time.minimum = 0.0
    params.stop.time.maximum = T_END
    params.stop.iters.minimum = 1
    params.stop.iters.maximum = 200
    params.out.write_mod = 1
    params.out.dt_write_rel = 0.0
    params.out.archive_mod = 'none'
    params.out.plot_mod = None
    runner.init_directories()
    return runner


def _run(output_dir, levels=None):
    """Run the planet into ``output_dir`` and return its helpfile."""
    from aragog.parser import _EnergyParameters

    if 'cmb_transition_levels' not in _EnergyParameters.__dataclass_fields__:
        pytest.skip('the installed Aragog has no cmb_transition_levels')
    runner = _make_runner(output_dir, levels)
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
    """Between 2 stored snapshots the lowest cell loses less than 1.5 of 32 level intervals of melt."""
    time, melt = _stored_melt(levels_dir)
    assert melt.max() == pytest.approx(1.0, abs=1e-9)
    assert melt.min() < 0.65, 'the case does not freeze the lowest cell; choose another case'
    assert np.all((melt >= 0.0) & (melt <= 1.0))
    lowest = np.argmin(melt)
    largest = np.abs(np.diff(melt[: lowest + 1])).max()
    assert largest < 1.5 / LEVELS, (
        f'the melt fraction jumps by {largest:.3f} between 2 snapshots'
    )
    in_the_fall = (melt < 1.0) & (time <= time[lowest])
    assert in_the_fall.sum() >= 10


@pytest.fixture(scope='module')
def without_levels(tmp_path_factory):
    """Helpfile of the run with 0 melt levels."""
    return _run(tmp_path_factory.mktemp('core_transition_off') / 'off', levels=0)


def _rows(run_dir):
    """Helpfile of a run as written to disk."""
    return pd.read_csv(run_dir / 'runtime_helpfile.csv', sep=r'\s+')


@pytest.mark.slow
@pytest.mark.physics_invariant
def test_the_levels_add_rows_and_move_no_ordinary_step(levels_dir, without_levels):
    """The ordinary rows of the 2 runs have the same times, and each level row ends at k/32.

    With a fixed heat flux the states differ only by the accuracy of the solver, which starts
    again at each level.
    """
    rows = _rows(levels_dir)
    level = rows['cmb_transition_t_end'] > 0.0
    assert level.sum() >= 10
    melt = rows.loc[level, 'phi_cmb'] * LEVELS
    np.testing.assert_allclose(melt, np.round(melt), rtol=0, atol=1e-3)
    assert np.all(np.diff(np.round(melt)) <= -1)
    assert np.all(rows['cmb_transition_t_end'][level] > rows['Time'][level])
    assert not (without_levels['cmb_transition_t_end'] > 0.0).any()

    ordinary = rows[~level]
    np.testing.assert_allclose(ordinary['Time'], without_levels['Time'], rtol=1e-9)
    np.testing.assert_allclose(ordinary['phi_cmb'], without_levels['phi_cmb'], atol=2e-5)
    np.testing.assert_allclose(ordinary['T_cmb'], without_levels['T_cmb'], rtol=2e-6)


@pytest.mark.slow
@pytest.mark.physics_invariant
def test_a_resume_from_a_level_row_ends_the_cut_step(levels_dir, tmp_path):
    """A run that stopped at a level goes on to the end of the cut step and repeats the run."""
    full = _rows(levels_dir)
    level = np.flatnonzero(full['cmb_transition_t_end'] > 0.0)
    seam = int(level[len(level) // 2])
    run_dir = tmp_path / 'resumed'
    _cut_back(levels_dir, run_dir, seam + 1)
    runner = _make_runner(run_dir)
    runner.start(resume=True, offline=True)
    resumed = _rows(run_dir)
    assert len(resumed) == len(full) > seam + 3
    for name in ('Time', 'phi_cmb', 'T_cmb', 'T_magma', 'cmb_transition_t_end'):
        np.testing.assert_allclose(resumed[name], full[name], rtol=1e-5, atol=1e-6)
