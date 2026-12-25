"""Coupled run with the thickness of the surface layer from convection, stopped and resumed.

Every module is its dummy version, so the run needs no data. The test follows
``atmos_clim.surface_d = 'convection'`` through the main loop, the helpfile and a resume.
"""

from __future__ import annotations

import numpy as np
import pytest
import tomlkit
from helpers import PROTEUS_ROOT
from scipy.constants import Stefan_Boltzmann

from proteus import Proteus

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]

CHANGES = {
    'atmos_clim': {'surface_d': 'convection', 'surf_state': 'skin'},
    'interior_energetics': {'melt_log10visc': -1.0},
}


def _leg(folder, iterations, resume):
    """Run the all-dummy config to ``iterations`` in ``folder`` and return its rows."""
    config = tomlkit.parse((PROTEUS_ROOT / 'input' / 'dummy.toml').read_text())
    for section, values in CHANGES.items():
        config[section].update(values)
    config['params']['out'].update(
        path=str(folder), plot_mod='none', write_mod=1, archive_mod='none'
    )
    config['params']['stop']['iters'] = {'minimum': 1, 'maximum': iterations}
    config['params']['stop']['time']['minimum'] = 0.0
    path = folder.parent / f'{folder.name}.toml'
    path.write_text(tomlkit.dumps(config))
    runner = Proteus(config_path=path)
    runner.start(resume=resume, offline=True)
    return runner.hf_all


@pytest.mark.physics_invariant
def test_the_layer_of_each_row_follows_the_heat_loss_of_the_row_before(tmp_path):
    """d = [eta k^2 / (C^3 rho^2 cp alpha g F)]^(1/4) with the F_atm of the row before, in
    every row: the first one, which takes the black body at the initial magma temperature,
    and the first one after a resume, which reads F_atm from the file. In each row the skin
    carries F_atm, and the thicker layer of a colder planet shows the trend."""
    first = _leg(tmp_path / 'run', 14, resume=False)
    rows = _leg(tmp_path / 'run', 24, resume=True)
    assert len(rows) > len(first) + 5 > 15

    F = rows['F_atm'].to_numpy()
    before = np.concatenate([[Stefan_Boltzmann * 4000.0**4], F[:-1]])
    scale = 0.1 * 2.0**2 / (0.089**3 * 2400.0**2 * 2400.0 * 7e-5)
    expected = (scale / (rows['gravity'].to_numpy() * before)) ** 0.25  # m
    d = rows['boundary_layer_thickness'].to_numpy()
    np.testing.assert_allclose(d, expected, rtol=1e-9)
    # The heat loss of the same row gives another thickness, so the lag is tested
    assert np.max(abs((before / F) ** 0.25 - 1.0)) > 1e-3

    skin = 2.0 * (rows['T_magma'] - rows['T_surf']).to_numpy() / d
    np.testing.assert_allclose(skin, F, rtol=1e-5)
    assert d[-1] > d[1] and F[-1] < F[1]
    assert np.all(d < 0.01) and np.all(rows['T_surf'] < rows['T_magma'])
