"""Copy and restore of a real AGNI column (``proteus.atmos_clim.agni``).

A repeated solve of a row that does not converge must leave no trace. The tests solve one
column, copy it, spoil the struct with the solve of a hotter and heavier atmosphere, restore
the copy, and compare with a struct that never saw the spoiled solve. A thin column becomes
opaque in such a solve, for which PROTEUS builds a new struct.

Invariants: every variable of the snapshot file, the opacity switches and the next solve are
equal bit for bit.
"""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
from netCDF4 import Dataset

from proteus.atmos_clim import run_atmosphere
from proteus.atmos_clim.agni import (
    activate_julia,
    init_agni_atmos,
    keep_column,
    restore_column,
    run_agni,
    update_agni_atmos,
    write_atmos_ncdf,
)
from proteus.atmos_clim.common import Atmos_t
from tests.integration.test_integration_agni_transparent_limit import (
    RUN_NIGHTLY_SMOKE,
    _make_hf_row,
    _make_runner,
    _stellar_spectrum,
    get_spfile_path,
    write_spectrum,
)

pytestmark = [pytest.mark.integration, pytest.mark.timeout(600)]


def _snapshot(atmos, dirs, time):
    """Variables of the snapshot file of ``atmos``, with its opacity switches, which the file
    does not all hold; a new struct would start from the file."""
    write_atmos_ncdf(atmos, dirs, time)
    path = f'{dirs["output/data"]}/{time:.0f}p000_atm.nc'
    with Dataset(path) as data:
        data.set_auto_mask(False)
        variables = {name: np.array(values[:]) for name, values in data.variables.items()}
    os.remove(path)
    names = ('l_gas', 'l_continuum', 'l_cont_gen', 'l_rayleigh', 'l_cloud')
    return variables | {name: np.array(getattr(atmos.control, name)) for name in names}


@pytest.mark.skipif(not RUN_NIGHTLY_SMOKE, reason='needs the Julia and AGNI binaries')
@pytest.mark.parametrize('spectral_file', ['greygas', None], ids=['grey-gas', 'spectral'])
def test_failed_solve_leaves_no_trace_after_the_restore(request, spectral_file):
    """The restored column writes the snapshot of the solve that was copied, and the next solve
    gives the same fluxes and profile as without the failed solve in between."""
    folder = tempfile.TemporaryDirectory()  # SOCRATES reads no path as long as tmp_path
    request.addfinalizer(folder.cleanup)
    runner = _make_runner(folder.name, spectral_file=spectral_file, surf_greyalbedo=0.1)
    dirs, config = runner.directories, runner.config
    # The spectral case tests the flux calculation of SOCRATES at a set profile
    config.atmos_clim.agni.solve_energy = spectral_file == 'greygas'
    if not spectral_file and not os.path.isfile(get_spfile_path(dirs['fwl'], config)):
        pytest.skip('spectral file not present in FWL_DATA')
    os.makedirs(dirs['output/data'], exist_ok=True)
    spectrum_row = {'star_spec_time': 0.0, 'star_spec_age': 4.6e9}  # yr
    write_spectrum(*_stellar_spectrum(), spectrum_row, dirs['output'])
    activate_julia(dirs, 0)

    def new_column():
        row = _make_hf_row(1500.0, 100.0) | {'F_ins': 900.0, 'hill_radius': 1.5e9}
        star_file = f'{dirs["output/data"]}/0p000.sflux'
        atmos_o = SimpleNamespace(converged=True, _atm=None)
        atmos_o._atm = init_agni_atmos(dirs, config, row, star_file, row_times=())
        return atmos_o, row

    def solve(atmos_o, row, p_surf, t_surf):
        row.update(P_surf=p_surf, T_surf=t_surf, T_magma=t_surf)
        atmos_o._atm = update_agni_atmos(atmos_o._atm, row, dirs, config)
        atmos_o._atm, output = run_agni(atmos_o._atm, 1, dirs, config, row, write_data=False)
        return output['F_olr']

    plain, row = new_column()
    first = solve(plain, row, 100.0, 1500.0)
    expected = _snapshot(plain._atm, dirs, 1)
    second = solve(plain, row, 120.0, 1600.0)
    expected_next = _snapshot(plain._atm, dirs, 2)

    column, row = new_column()
    assert solve(column, row, 100.0, 1500.0) == first
    kept = keep_column(column)
    solve(column, row, 400.0, 2400.0)
    column.converged = False
    spoiled = _snapshot(column._atm, dirs, 3)
    restore_column(column, kept)
    assert column.converged
    restored = _snapshot(column._atm, dirs, 4)
    assert solve(column, row, 120.0, 1600.0) == second
    restored_next = _snapshot(column._atm, dirs, 5)

    for name in expected:
        np.testing.assert_array_equal(restored[name], expected[name], err_msg=name)
        np.testing.assert_array_equal(restored_next[name], expected_next[name], err_msg=name)
    assert second != first
    for name in ('p', 'tmp', 'fl_U_LW'):  # the failed solve had changed them
        assert not np.allclose(spoiled[name], expected[name], rtol=0.01)


@pytest.mark.skipif(not RUN_NIGHTLY_SMOKE, reason='needs the Julia and AGNI binaries')
@pytest.mark.parametrize(
    'states, failed',
    [
        (((0.05, 1500.0), (0.06, 1400.0), (0.3, 1450.0)), (0.4, 2400.0)),
        (((0.4, 1500.0), (0.3, 1450.0), (0.05, 1400.0)), (0.05, 2400.0)),
    ],
    ids=['thin-row', 'opaque-row'],
)
def test_failed_solve_on_the_other_side_of_the_limit_leaves_no_trace(request, states, failed):
    """A column below 0.1 bar is transparent: AGNI switches its opacity off, and the atmosphere
    step builds a new struct for the next opaque one. When a repeat of a row fails on the other
    side of this limit, the restored column writes the snapshot of the row, and the next column
    and the one after it, which crosses the limit, are those of a run without the failed solve.
    The states are pairs of surface pressure [bar] and temperature [K]."""
    folder = tempfile.TemporaryDirectory()  # SOCRATES reads no path as long as tmp_path
    request.addfinalizer(folder.cleanup)
    runner = _make_runner(folder.name, spectral_file='greygas', surf_greyalbedo=0.1)
    dirs, config = runner.directories, runner.config
    config.atmos_clim.agni.solve_energy = True
    config.atmos_clim.agni.psurf_thresh = 0.1  # bar
    os.makedirs(dirs['output/data'], exist_ok=True)
    spectrum_row = {'star_spec_time': 0.0, 'star_spec_age': 4.6e9}  # yr
    write_spectrum(*_stellar_spectrum(), spectrum_row, dirs['output'])

    def solve(atmos_o, p_surf, t_surf):
        """Fluxes [W m-2] and the snapshot of the atmosphere step at ``p_surf`` bar."""
        row = _make_hf_row(t_surf, p_surf) | {'F_ins': 900.0, 'hill_radius': 1.5e9}
        row |= {'M_int': 5.97e24, 'M_planet': 5.97e24, 'axial_period': 86400.0}
        row |= {'atm_kg_per_mol': 0.018, 'R_star': 6.957e8, 'semimajorax': 1.496e11}
        run_atmosphere(
            atmos_o, config, dirs, {'total': 1}, None, None, False, None, row, write_data=False
        )
        solve.count += 1
        return row['F_olr'], _snapshot(atmos_o._atm, dirs, solve.count)

    solve.count = 0
    plain, column = Atmos_t(), Atmos_t()
    expected = [solve(plain, *state) for state in states]

    assert solve(column, *states[0])[0] == expected[0][0]
    thin = bool(column._atm.transparent)
    assert thin == (states[0][0] < 0.1)
    kept, struct = keep_column(column), column._atm
    _, spoiled = solve(column, *failed)
    assert (column._atm is not struct) == thin and bool(column._atm.transparent) != thin
    column.converged = False
    restore_column(column, kept)
    assert column.converged and bool(column._atm.transparent) == thin
    restored = [(expected[0][0], _snapshot(column._atm, dirs, 11))]
    restored += [solve(column, *state) for state in states[1:]]

    for (flux, variables), (flux_now, variables_now) in zip(expected, restored):
        assert flux_now == flux
        for name in variables:
            np.testing.assert_array_equal(variables_now[name], variables[name], err_msg=name)
    assert len({flux for flux, _ in expected}) == 3
    assert not np.allclose(spoiled['tmp'], expected[0][1]['tmp'], rtol=0.01)
