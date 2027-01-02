"""Slow-tier integration test: a coupled Aragog run with the supply law of the lid base.

Source: ``AragogRunner.setup_solver`` and ``_build_helpfile_output`` with the real Aragog
``EntropySolver``, ``lid_mush_base`` and ``lid_base_supply`` on the EOS tables.

Design. One short run of a cool dummy planet starts from a config file with the law on, half of
the crystals retained and no diffusivity floor, which only this law allows. The first surface is
open melt. It closes after about 1500 yr, when it cools to the solidus. The loss is then about
4 kW/m2, below the 10 kW/m2 above which the lid cannot form in one jump.

Invariants asserted:

- The solver holds the law and the retained fraction of the config file.
- The initial calls leave the melt open, although the flux guess of the config is 1.45e7 W/m2.
- The lid forms in the run, covers the surface at the end and has then more than 5 times its
  first thickness.
- ``lid_stop_with_melt`` is 0 or 1 in every row, and 0 in a row without cover.
- The heat of the column closes to 1e-4 of its change over the run.

Two starts of a cooler planet close the surface in the first call that covers time, one on each
side of the 10 kW/m2:

- At 80 kW/m2 the run stops at its third failed call. The error gives the surface temperature of
  the lid, the loss and the limit, and the 2 rows before the stop are not converged.
- At 4.5 kW/m2 the lid covers the surface after this call and the energy closes. A resume without
  the stored lid checks the heat of its new lid once and goes on.

Wall time: from 5 to 10 min for each of the 3 runs on a busy Mac (M-series).

See also:
- docs/How-to/testing.md
- docs/Explanations/lid_coupling.md
"""

from __future__ import annotations

import inspect
import math
import re

import netCDF4 as nc
import pandas as pd
import pytest
import tomlkit
from helpers import PROTEUS_ROOT

from proteus import Proteus
from proteus.config._interior import default_rtol
from proteus.interior_energetics.wrapper import _magma_reference

pytestmark = [pytest.mark.slow, pytest.mark.timeout(1800)]

LOOPS = 20  # coupling iterations; the surface closes at about the 17th


@pytest.fixture(autouse=True)
def _supply_law():
    """Skip on an Aragog without the supply law of the lid base."""
    from aragog.parser import _BoundaryConditionsParameters

    if 'lid_base_supply' not in inspect.signature(_BoundaryConditionsParameters).parameters:
        pytest.skip('the installed fwl-aragog has no supply law of the lid base')


def _config_file(folder):
    """The dummy planet with the Aragog lid and the supply law, written as a config file."""
    doc = tomlkit.parse((PROTEUS_ROOT / 'input' / 'dummy.toml').read_text())
    doc['params']['out'].update(path=str(folder / 'run'), plot_mod='none', archive_mod='none')
    doc['params']['dt'].update(initial=450.0, minimum=45.0, maximum=4500.0)
    doc['params']['stop']['iters'] = {'enabled': True, 'minimum': 5, 'maximum': LOOPS}
    doc['planet']['tcmb_init'] = 4300.0  # [K]
    doc['atmos_clim']['surf_state'] = 'skin'
    doc['atmos_clim']['dummy']['gamma'] = 0.65
    doc['interior_struct']['melting_dir'] = 'Monteux-600'
    doc['interior_energetics'].update(
        module='aragog', rtol=default_rtol('aragog'), kappah_floor=0.0, surface_bc_mode='flux'
    )
    doc['interior_energetics']['aragog'] = {
        'lid_mush_base': True,
        'lid_base_supply': True,
        'lid_crystal_retention': 0.5,
        'separation_viscosity': 'melt',
        'rheology': {'enabled': True},
    }
    path = folder / 'supply.toml'
    path.write_text(tomlkit.dumps(doc))
    return path


def test_a_coupled_run_with_the_supply_law_grows_a_lid_and_closes_its_energy(tmp_path):
    """The law of the config file reaches the solver, and the rows keep its invariants."""
    from proteus.interior_energetics.aragog import AragogRunner

    runner = Proteus(config_path=_config_file(tmp_path))
    seen, setup = [], AragogRunner.setup_or_update_solver

    def _record(config, hf_row, interior_o, *args, **kwargs):
        setup(config, hf_row, interior_o, *args, **kwargs)
        seen.append(interior_o.aragog_solver.parameters.boundary_conditions)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(AragogRunner, 'setup_or_update_solver', staticmethod(_record))
        runner.start(resume=False, offline=True)
    assert seen[-1].lid_base_supply is True
    assert seen[-1].lid_crystal_retention == pytest.approx(0.5, rel=1e-15)

    rows = pd.read_csv(tmp_path / 'run' / 'runtime_helpfile.csv', sep=r'\s+')
    start = rows[rows['Time'] <= 1.0]
    assert len(start) >= 3
    assert (start['lid_weight'] < 0.01).all()
    assert (start['lid_lost'] == 0.0).all()
    assert rows['lid_stop_with_melt'].isin([0.0, 1.0]).all()
    assert (rows.loc[rows['lid_weight_max'] == 0.0, 'lid_stop_with_melt'] == 0.0).all()
    # At the cover of a row the reference of the rise limit is the temperature Aragog reports,
    # with the lid base as the floor. The cover of 1 only says that a lid was there before.
    assert rows['lid_weight'].min() == 0.0
    for _, row in rows.iterrows():
        covered = pd.Series(dict(row, T_magma=row['lid_T_base'], lid_weight=1.0))
        assert _magma_reference(covered, row) == pytest.approx(row['T_magma'], rel=1e-12)
    last = rows.iloc[-1]
    assert last['lid_weight'] > 0.99
    assert last['lid_delta'] > 5.0 * rows['lid_delta'].iloc[0]
    assert abs(last['E_residual_cons_frac']) < 1.0e-4


def _cool_start(folder, tcmb, gamma, end):
    """The same planet with a core at ``tcmb`` [K], the grey opacity factor ``gamma`` and steps of
    2e-3 yr up to ``end`` [yr]."""
    path = _config_file(folder)
    doc = tomlkit.parse(path.read_text())
    doc['planet']['tcmb_init'] = tcmb
    doc['atmos_clim']['dummy']['gamma'] = gamma
    doc['params']['dt'].update(initial=1.0e-3, minimum=1.0e-4, maximum=2.0e-3)  # [yr]
    doc['params']['stop']['time'].update(minimum=0.0, maximum=end)
    doc['params']['stop']['solid']['enabled'] = False
    path.write_text(tomlkit.dumps(doc))
    return path


def _rows(folder):
    """Return all rows and those after the initial calls at the start time."""
    rows = pd.read_csv(folder / 'run' / 'runtime_helpfile.csv', sep=r'\s+')
    return rows, rows[rows['Time'] > rows['Time'].iloc[3]]


def _status(folder):
    """The number in the status file of the run."""
    return int((folder / 'run' / 'status').read_text().split()[0])


def test_a_cool_start_above_the_loss_limit_names_its_lid_surface_loss_and_limit(tmp_path):
    """At 80 kW/m2 each call fails: 2 rows are not converged and the third failure stops the run."""
    from aragog.lid_balance import LidFluxError

    with pytest.raises(LidFluxError, match='misses the stored heat') as caught:
        Proteus(config_path=_cool_start(tmp_path, 4000.0, 0.2, 1.0)).start(
            resume=False, offline=True
        )
    rows, calls = _rows(tmp_path)
    loss = rows['F_atm'].iloc[0]
    assert loss == pytest.approx(8.0e4, rel=1e-3)
    base, surface, lost, limit = (
        float(re.search(pattern, str(caught.value)).group(1))
        for pattern in (
            r'base ([\d.]+) K',
            r'lid surface ([\d.]+) K',
            r'would lose ([\d.e+]+) W/m²',
            r'largest loss is about ([\d.e+]+) W/m²',
        )
    )
    # The skin conducts 200 W/m2/K, and a new lid holds a drop of at most 50 K.
    assert base - surface == pytest.approx(loss / 200.0, abs=0.01)
    assert (lost, limit) == pytest.approx((loss, 1.0e4), rel=1e-4)
    assert _status(tmp_path) == 20
    assert len(calls) == 2
    assert (calls['interior_converged'] == -1.0).all()
    assert (calls['step_dE_F_int_J'] == 0.0).all()


def test_a_cool_start_below_the_loss_limit_closes_and_resumes_without_a_stored_lid(tmp_path):
    """At 4.5 kW/m2 the lid closes in the first call. A resume without the lid of the snapshot
    checks the heat of its new lid once and goes on."""
    from aragog.solver.entropy_solver import EntropySolver

    from proteus.utils.coupler import _interior_snapshot_names

    path = _cool_start(tmp_path, 2940.0, 0.635, 2.05e-3)
    checked, check = [], EntropySolver.check_new_lid_heat

    def _record(solver):
        checked.append(solver.parameters.solver.start_time)
        check(solver)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(EntropySolver, 'check_new_lid_heat', _record)
        Proteus(config_path=path).start(resume=False, offline=True)
        rows, calls = _rows(tmp_path)
        assert not checked
        assert (rows['lid_weight'].iloc[:4] == 0.0).all()
        assert rows['T_surf'].iloc[3] < rows['lid_T_base'].iloc[3]
        assert _status(tmp_path) == 13
        assert not calls.empty
        assert (calls['interior_converged'] == 1).all()
        assert (calls['lid_weight'] > 0.99).all()

        end = rows['Time'].iloc[-1]
        name = _interior_snapshot_names(end, 'aragog')[0]
        with nc.Dataset(tmp_path / 'run' / 'data' / name, 'a') as ds:
            ds['lid_delta_state'][...] = ds['lid_E_state'][...] = math.nan
        doc = tomlkit.parse(path.read_text())
        doc['params']['stop']['time']['maximum'] = end + 5.0e-5  # [yr]
        path.write_text(tomlkit.dumps(doc))
        Proteus(config_path=path).start(resume=True, offline=True)
    assert checked == pytest.approx([end], rel=1e-9)
    resumed, calls = _rows(tmp_path)
    assert _status(tmp_path) == 13
    assert len(resumed) > len(rows)
    assert calls['F_atm'].between(1.0e3, 5.0e3).all()
    assert (calls['lid_weight'] > 0.99).all()
    assert (calls['interior_converged'] == 1).all()
    assert (calls['step_dE_F_int_J'] < 0.0).all()
    assert (calls['E_residual_cons_frac'].abs() < 1.0e-4).all()
