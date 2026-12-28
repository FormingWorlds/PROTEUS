"""One of the 3 runs of the heat-loss validation: short, held or follow."""

import os
import tempfile
from pathlib import Path

import pytest
from helpers import PROTEUS_ROOT


@pytest.mark.slow
@pytest.mark.timeout(19000)
def test_run():
    from proteus import Proteus
    from proteus.utils.data import download_sufficient_data

    kind = os.environ['PROBE_STATES']
    folder = tempfile.mkdtemp(prefix='law')
    planet = Proteus(config_path=PROTEUS_ROOT / 'input/tutorials/tutorial_heat_loss.toml')
    c = planet.config
    c.params.out.path = str(Path(folder) / 'out')
    c.params.stop.time.maximum = 2.0e4
    if kind != 'follow':
        c.interior_energetics.surface_flux_law = 'held'
    if kind == 'short':
        c.params.dt.initial = c.params.dt.minimum = c.params.dt.maximum = 25.0
        c.params.dt.maximum_rel = 0.0
        c.params.stop.iters.maximum = 850
    planet.init_directories()
    download_sufficient_data(c)
    planet.start(offline=True)
    rows = planet.hf_all[planet.hf_all['Time'] > 0.0]
    rows.to_csv('probe.json', index=False)
    print('PROBE', kind, len(rows), rows['Time'].iloc[-1])
