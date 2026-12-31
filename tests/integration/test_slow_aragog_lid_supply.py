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

Two short starts of a cooler planet under a grey skin check the limit itself. At 80 kW/m2 the
error gives the ground temperature, the loss and the limit, and the row is not converged. At
4.9 kW/m2 the first real call and a resume without a stored lid both succeed.

Wall time: from 5 to 10 min on a busy Mac (M-series) for the long run.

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

pytestmark = [pytest.mark.slow, pytest.mark.timeout(1800)]

LOOPS = 20  # coupling iterations; the surface closes at about the 17th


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
    from aragog.parser import _BoundaryConditionsParameters

    from proteus.interior_energetics.aragog import AragogRunner

    if 'lid_base_supply' not in inspect.signature(_BoundaryConditionsParameters).parameters:
        pytest.skip('the installed fwl-aragog has no supply law of the lid base')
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
    last = rows.iloc[-1]
    assert last['lid_weight'] > 0.99
    assert last['lid_delta'] > 5.0 * rows['lid_delta'].iloc[0]
    assert abs(last['E_residual_cons_frac']) < 1.0e-4


def _cool_start(folder, gamma):
    """The same planet with a core at 4000 K, whose first atmosphere closes the surface."""
    path = _config_file(folder)
    doc = tomlkit.parse(path.read_text())
    doc['planet']['tcmb_init'] = 4000.0  # [K]
    doc['atmos_clim']['dummy']['gamma'] = gamma
    doc['params']['dt'].update(initial=1.0e-3, minimum=1.0e-4, maximum=2.0e-3)  # [yr]
    doc['params']['stop']['time'].update(minimum=0.0, maximum=4.0e-3)  # [yr]
    path.write_text(tomlkit.dumps(doc))
    return path


def test_a_cool_start_above_the_loss_limit_names_its_ground_loss_and_limit(tmp_path):
    """At 80 kW/m2 the first real call fails with an error, and its row is not converged."""
    from aragog.lid_balance import LidFluxError

    with pytest.raises(LidFluxError, match='misses the stored heat') as caught:
        Proteus(config_path=_cool_start(tmp_path, 0.2)).start(resume=False, offline=True)
    rows = pd.read_csv(tmp_path / 'run' / 'runtime_helpfile.csv', sep=r'\s+')
    loss = rows['F_atm'].iloc[0]
    assert loss == pytest.approx(8.0e4, rel=1e-3)
    base, ground, lost, limit = (
        float(re.search(pattern, str(caught.value)).group(1))
        for pattern in (
            r'base ([\d.]+) K',
            r'lid surface ([\d.]+) K',
            r'would lose ([\d.e+]+) W/m²',
            r'largest loss is about ([\d.e+]+) W/m²',
        )
    )
    # The skin conducts 200 W/m2/K, and a new lid holds a drop of at most 50 K.
    assert base - ground == pytest.approx(loss / 200.0, abs=0.01)
    assert (lost, limit) == pytest.approx((loss, 1.0e4), rel=1e-4)
    calls = rows[rows['Time'] > rows['Time'].iloc[3]]
    assert len(calls) >= 1
    assert (calls['interior_converged'] == -1.0).all()
    assert (calls['step_dE_F_int_J'] == 0.0).all()


def test_a_cool_start_below_the_loss_limit_runs_and_resumes_without_a_stored_lid(tmp_path):
    """At 4.9 kW/m2 the first real call succeeds. A resume without the lid of the snapshot checks
    the heat of its new lid once and goes on."""
    from aragog.solver.entropy_solver import EntropySolver

    from proteus.utils.coupler import _interior_snapshot_names

    path = _cool_start(tmp_path, 0.672)
    checked, check = [], EntropySolver.check_new_lid_heat

    def _record(solver):
        check(solver)
        checked.append(solver.parameters.solver.start_time)

    def _rows():
        return pd.read_csv(tmp_path / 'run' / 'runtime_helpfile.csv', sep=r'\s+')

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(EntropySolver, 'check_new_lid_heat', _record)
        Proteus(config_path=path).start(resume=False, offline=True)
        rows = _rows()
        end = rows['Time'].iloc[-1]
        assert not checked
        name = _interior_snapshot_names(end, 'aragog')[0]
        with nc.Dataset(tmp_path / 'run' / 'data' / name, 'a') as ds:
            ds['lid_delta_state'][...] = ds['lid_E_state'][...] = math.nan
        doc = tomlkit.parse(path.read_text())
        doc['params']['stop']['time']['maximum'] = end + 1.0e-3  # [yr]
        path.write_text(tomlkit.dumps(doc))
        Proteus(config_path=path).start(resume=True, offline=True)
    assert checked == pytest.approx([end], rel=1e-9)
    resumed = _rows()
    assert len(resumed) > len(rows)
    calls = resumed[resumed['Time'] > rows['Time'].iloc[3]]
    assert calls['F_atm'].between(1.0e3, 5.0e3).all()
    assert (calls['interior_converged'] >= 0.0).all()
    assert (calls['step_dE_F_int_J'] < 0.0).all()
