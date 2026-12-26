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
from proteus.interior_energetics.resume_laws import ResumeSeparationLawError

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]

CONDUCTIVITY = 3.7  # W m-1 K-1


def _leg(folder, iterations, resume, **energetics):
    """Run the all-dummy config, with ``energetics`` in its interior table, to ``iterations`` in
    ``folder`` and return its rows."""
    config = tomlkit.parse((PROTEUS_ROOT / 'input' / 'dummy.toml').read_text())
    skin = {'surface_d': 'convection', 'surface_k': CONDUCTIVITY, 'surf_state': 'skin'}
    config['atmos_clim'].update(skin)
    config['interior_energetics'].update(melt_log10visc=-1.0, **energetics)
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
    and the first one after a resume, which reads F_atm from the file. The test doubles the
    last F_atm of the file before the resume, so a run from the start fails. In each solved row
    the skin carries F_atm, and the thicker layer of a colder planet shows the trend."""
    first = _leg(tmp_path / 'run', 14, resume=False)
    last = len(first) - 1
    helpfile = tmp_path / 'run' / 'runtime_helpfile.csv'
    lines = helpfile.read_text().splitlines()
    values = lines[-1].split()
    doubled_flux = 2.0 * first['F_atm'].iloc[-1]  # W m-2
    values[lines[0].split().index('F_atm')] = f'{doubled_flux:.10e}'
    lines[-1] = '\t'.join(values)
    helpfile.write_text('\n'.join(lines) + '\n')
    rows = _leg(tmp_path / 'run', 24, resume=True)
    assert len(rows) > len(first) + 5 > 15

    F = rows['F_atm'].to_numpy()
    assert F[last] == pytest.approx(doubled_flux, rel=1e-9)
    before = np.concatenate([[Stefan_Boltzmann * 4000.0**4], F[:-1]])
    scale = 0.1 * CONDUCTIVITY**2 / (0.089**3 * 2400.0**2 * 2400.0 * 7e-5)
    expected = (scale / (rows['gravity'].to_numpy() * before)) ** 0.25  # m
    d = rows['boundary_layer_thickness'].to_numpy()
    np.testing.assert_allclose(d, expected, rtol=1e-9)
    # The heat loss of the same row gives another thickness, so the lag is tested
    assert np.max(abs((before / F) ** 0.25 - 1.0)) > 1e-3

    skin = CONDUCTIVITY * (rows['T_magma'] - rows['T_surf']).to_numpy() / d
    np.testing.assert_allclose(np.delete(skin, last), np.delete(F, last), rtol=1e-5)
    assert d[-1] > d[1] and F[-1] < F[1]
    assert np.all(d < 0.01) and np.all(rows['T_surf'] < rows['T_magma'])


@pytest.mark.physics_invariant
def test_the_layer_of_each_row_takes_the_law_at_its_magma_temperature(tmp_path):
    """With melt_viscosity = 'mgsio3' the thickness of each row gives back the viscosity of the
    law at T_magma and P_surf of the row. The magma cools, so the melt gets stiffer from the
    first row to the last, and no row has the 0.1 Pa s of the constant. A resume with the
    constant stops."""
    from aragog.rheology_melt import log10_melt_viscosity

    rows = _leg(tmp_path / 'law', 14, resume=False, melt_viscosity='mgsio3')
    F = rows['F_atm'].to_numpy()
    before = np.concatenate([[Stefan_Boltzmann * 4000.0**4], F[:-1]])
    scale = CONDUCTIVITY**2 / (0.089**3 * 2400.0**2 * 2400.0 * 7e-5)
    d = rows['boundary_layer_thickness'].to_numpy()
    eta = d**4 * rows['gravity'].to_numpy() * before / scale  # Pa s
    law = 10.0 ** log10_melt_viscosity(rows['T_magma'].to_numpy(), rows['P_surf'] * 1e5)
    np.testing.assert_allclose(eta, law, rtol=1e-6)
    assert rows['T_magma'].iloc[-1] < rows['T_magma'].iloc[1] and eta[-1] > 1.1 * eta[1]
    assert np.all(np.abs(eta / 0.1 - 1.0) > 0.1)
    with pytest.raises(ResumeSeparationLawError, match='melt_viscosity'):
        _leg(tmp_path / 'law', 24, resume=True)
