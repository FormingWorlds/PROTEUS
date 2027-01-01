"""Coupled run with the thickness of the surface layer from convection, stopped and resumed.

Every module is its dummy version, so the run needs no data. The test follows
``atmos_clim.surface_d = 'convection'`` through the main loop, the helpfile and a resume.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import tomlkit
from helpers import PROTEUS_ROOT
from scipy.constants import Stefan_Boltzmann

from proteus import Proteus
from proteus.atmos_clim import dummy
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
def test_a_rejected_atmosphere_does_not_set_the_layer_live_and_after_a_resume(
    tmp_path, monkeypatch
):
    """Solves 1 and 2 are rejected before any solve converges, and solves 7 to 13 later on, each
    with 0.2 of its flux. The layer of every row follows the F_atm of the last converged row, or
    without one that of the row before. The run stops after solve 12, in the middle of the gap, in
    a row that kept its own flux. The resumed run gives the layer of the run without a stop."""
    solves = []

    def solve(dirs, config, hf_row):
        out = dummy.RunDummyAtm(dirs, config, hf_row)
        solves.append(len(solves) + 1)
        rejected = solves[-1] <= 2 or 7 <= solves[-1] <= 13
        return out | {'F_atm': 0.2 * out['F_atm'], 'agni_converged': False} if rejected else out

    solver = SimpleNamespace(RunDummyAtm=solve)
    monkeypatch.setitem(sys.modules, 'proteus.atmos_clim.dummy', solver)
    whole = _leg(tmp_path / 'whole', 20, resume=False)
    solves.clear()
    first = _leg(tmp_path / 'run', 11, resume=False)
    rows = _leg(tmp_path / 'run', 20, resume=True)
    stop = first[['atm_converged', 'atm_fluxes_carried']].iloc[-1].tolist()
    assert (len(first), stop) == (12, [-1, 0])
    assert len(rows) == len(whole) == len(solves) >= 20

    ok = rows['atm_converged'].to_numpy() == 1
    assert ok.tolist() == [not (n <= 2 or 7 <= n <= 13) for n in range(1, len(rows) + 1)]
    F = rows['F_atm'].to_numpy()
    assert rows['atm_fluxes_carried'].tolist()[6:13] == [1.0] * 3 + [0.0] * 4
    F_layer = [Stefan_Boltzmann * 4000.0**4]
    for i in range(1, len(rows)):
        converged = np.flatnonzero(ok[:i])
        F_layer.append(F[converged[-1]] if converged.size else F[i - 1])
    scale = 0.1 * CONDUCTIVITY**2 / (0.089**3 * 2400.0**2 * 2400.0 * 7e-5)
    expected = (scale / (rows['gravity'].to_numpy() * np.array(F_layer))) ** 0.25  # m
    d = rows['boundary_layer_thickness'].to_numpy()
    np.testing.assert_allclose(d, expected, rtol=1e-9)
    np.testing.assert_allclose(d, whole['boundary_layer_thickness'], rtol=1e-9)
    # The flux of the row before gives a layer 1.4 times as thick after a row with its own flux
    assert np.max((F_layer[1:] / F[:-1]) ** 0.25) > 1.4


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
