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

Wall time: from 5 to 10 min on a busy Mac (M-series).

See also:
- docs/How-to/testing.md
- docs/Explanations/lid_coupling.md
"""

from __future__ import annotations

import inspect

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
