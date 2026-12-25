"""Slow-tier integration test: a stopped run with a satellite and a layered mantle continues.

The ``ps0d`` orbit writes no orbit snapshot. A restart takes the tidal heating of the next step
from ``data/tides_recent.dat`` (``Interior_t.write_tides``), and the first step length from the
power of that heating (``ps0d_step_limit``). Aragog and SPIDER resolve the mantle, so the dummy
tide heats each layer by its melt fraction.

Invariants asserted:

- Each row after the restart equals the row of the run without a stop, in every column.
- The heating changes between the 2 steps around the stop, and between the layers.
- The limit of ``ps0d`` sets the length of the first step after the restart.

The stop is a copy of the output folder just after a row is written, as after a kill of the
process. SPIDER is not part of the CI installation; its case runs where the binary exists.

See also:
- docs/How-to/testing.md
- docs/Explanations/orbit.md
"""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest
from helpers import PROTEUS_ROOT

from proteus import Proteus
from proteus.config._interior import default_rtol
from proteus.interior_energetics.common import Interior_t
from proteus.utils import coupler

pytestmark = [pytest.mark.slow, pytest.mark.timeout(7200)]

ROWS, STOP = 13, 9  # rows of the run, and rows at the stop


def make_runner(output, module):
    """Build a run of the dummy configuration with this interior module and a satellite."""
    text = (PROTEUS_ROOT / 'input' / 'dummy.toml').read_text()
    file = output.parent / f'{output.name}.toml'
    file.write_text(text.replace('path = "auto"', f'path = "{output}"', 1))
    runner = Proteus(config_path=file)
    config = runner.config
    config.interior_energetics.module = module
    config.interior_energetics.rtol = default_rtol(module)
    config.interior_energetics.heat_tidal = True
    config.interior_struct.melting_dir = 'Monteux-600'
    config.orbit.planet_satellite_model = 'ps0d'
    config.orbit.satellite.include_satellite = True
    config.orbit.dummy.Phi_tide, config.orbit.dummy.H_tide = '<1.0', 1e-7
    config.orbit.solver.max_rel_da = 1e-4  # the orbit limits the step
    config.params.dt.initial, config.params.dt.minimum = 1e2, 1e1
    config.params.stop.time.minimum, config.params.stop.iters.minimum = 0.0, 1
    config.params.stop.solid.enabled = False
    config.params.stop.iters.maximum = ROWS - 1
    config.params.out.write_mod, config.params.out.dt_write_rel = 1, 0.0
    config.params.out.archive_mod, config.params.out.plot_mod = 'none', None
    runner.init_directories()
    return runner


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['aragog', 'spider'])
def test_restart_with_a_satellite_and_a_layered_mantle_is_exact(tmp_path, monkeypatch, module):
    """The rows after a stop equal the rows of the run without a stop to the last bit."""
    if module == 'spider' and not (PROTEUS_ROOT / 'SPIDER' / 'spider').is_file():
        pytest.skip('SPIDER is not installed (tools/get_spider.sh)')
    write = coupler.WriteHelpfileToCSV

    def write_and_stop(output, rows):
        """Keep a copy of the output folder as the process would leave it after this row."""
        write(output, rows)
        if len(rows) == STOP and not (tmp_path / 'stopped').exists():
            shutil.copytree(output, tmp_path / 'stopped')

    run = make_runner(tmp_path / 'run', module)
    with monkeypatch.context() as patch:
        patch.setattr(coupler, 'WriteHelpfileToCSV', write_and_stop)
        run.start(resume=False, offline=True)
    restarted = make_runner(tmp_path / 'stopped', module)
    heat = Interior_t(restarted.config.interior_energetics.num_levels)
    heat.resume_tides(str(tmp_path / 'stopped'))
    assert np.ptp(heat.tides) > 0.01 * heat.tides.max(), 'the layers have equal heating'
    restarted.start(resume=True, offline=True)

    rows, reference = (r.hf_all.drop(columns='runtime') for r in (restarted, run))
    assert len(reference) == ROWS
    change = reference['Q_tidal_W'].pct_change().iloc[STOP - 1 : STOP + 1]
    assert (change.abs() > 1e-3).all(), 'the heating does not change around the stop'
    pd.testing.assert_frame_equal(rows, reference, check_exact=True)
