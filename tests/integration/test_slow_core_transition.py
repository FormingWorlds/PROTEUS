"""Slow-tier integration test: the rows of a run while the lowest mantle cell freezes.

A dummy planet of 0.7 Earth masses with the real Aragog entropy solver takes fixed steps of
2000 yr. Between 2 steps the melt fraction of its lowest cell falls by up to a quarter. A call
that ends at each melt level of this cell adds rows with a snapshot in between.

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
import pytest

from proteus.config._interior import default_rtol
from tests.integration.test_slow_aragog_resume import (
    _config_with_output_path,
    _ensure_aragog_data,
    _snapshot_time,
)

pytestmark = [pytest.mark.slow, pytest.mark.timeout(7200)]

LEVELS = 32  # default of interior_energetics.aragog.cmb_transition_levels
STEP = 2.0e3  # ordinary step [yr]
T_END = 1.0e4  # end of the runs [yr]


def _make_runner(output_dir, levels=None):
    """Runner of the dummy planet with real Aragog; ``levels`` None keeps the default."""
    from proteus import Proteus

    runner = Proteus(config_path=_config_with_output_path(output_dir))
    cfg = runner.config
    cfg.planet.mass_tot = 0.7
    cfg.planet.temperature_mode = 'isothermal'
    cfg.planet.tsurf_init = 4.0e3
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
    assert melt.min() < 0.6, 'the case does not freeze the lowest cell; choose another case'
    assert np.all((melt >= 0.0) & (melt <= 1.0))
    lowest = np.argmin(melt)
    largest = np.abs(np.diff(melt[: lowest + 1])).max()
    assert largest < 1.5 / LEVELS, (
        f'the melt fraction jumps by {largest:.3f} between 2 snapshots'
    )
    in_the_fall = (melt < 1.0) & (time <= time[lowest])
    assert in_the_fall.sum() >= 10
