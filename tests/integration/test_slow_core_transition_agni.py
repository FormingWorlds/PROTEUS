"""Slow-tier integration test: a restart from a row at a melt level under a real AGNI atmosphere.

A planet of 0.7 Earth masses with the real Aragog entropy solver cools under a grey AGNI
atmosphere with ``surface_flux_law = 'follow'``. Its lowest mantle cell freezes, so steps end at
melt levels. A copy of the run is cut back to such a row and resumed.

The row at a level holds the flux of the atmosphere, its slope and the temperature they belong to,
and the end time of the cut step, for the first step of the resumed run.

Invariants asserted:

- The restart row lies on a melt level, and its flux has a positive slope and belongs to the
  magma temperature of the row.
- The resumed run starts from the level row, and its first step ends at the stored end of the
  cut step.
- Every atmosphere solve from the level row on converges, in both runs.
- The resumed run then has the rows of the uninterrupted run, finite and equal to 1e-5: times,
  melt fractions, temperatures, fluxes, slope and the heat ledger.

See also:
- docs/How-to/testing.md
- docs/Explanations/test_framework.md
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from proteus.config._config import surface_flux_law_needs_aragog_and_agni
from tests.integration.test_slow_aragog_resume import _cut_back, _ensure_aragog_data
from tests.integration.test_slow_core_transition import LEVELS, _make_runner

pytestmark = [
    pytest.mark.slow,
    pytest.mark.timeout(3600),
    pytest.mark.skipif(
        os.environ.get('PROTEUS_CI_NIGHTLY', '0') != '1',
        reason='needs the Julia AGNI install (PROTEUS_CI_NIGHTLY=1)',
    ),
]

ROWS = 27  # iterations of the uninterrupted run; 1 cut step ends at its stored end after row 23
COLUMNS = (
    'Time phi_cmb Phi_global T_cmb T_magma T_surf F_cmb F_int F_atm F_atm_slope F_atm_T_magma '
    'E_state_heat_cons_J cmb_cut_step_end'
).split()


def _run(run_dir, iterations, *, resume=False):
    """Run or resume the planet in ``run_dir`` up to ``iterations`` and return its helpfile."""
    runner = _make_runner(run_dir)
    cfg = runner.config
    cfg.interior_energetics.surface_flux_law = 'follow'
    cfg.atmos_clim.module = 'agni'
    cfg.atmos_clim.surf_state = 'skin'
    cfg.atmos_clim.rayleigh = False  # a grey column has no Rayleigh scattering
    cfg.atmos_clim.agni.spectral_file = 'greygas'
    cfg.atmos_clim.agni.solve_energy = True
    cfg.atmos_clim.agni.grey_opacity_lw = 1.0e-6  # [m2/kg]; the base freezes within the run
    cfg.atmos_clim.agni.grey_opacity_sw = 1.0e-8  # [m2/kg]
    cfg.params.stop.iters.maximum = iterations
    cfg.params.stop.time.maximum = 1.0e6
    surface_flux_law_needs_aragog_and_agni(cfg, None, None)
    runner.init_directories()  # again, for the folder of SOCRATES
    if not resume:
        _ensure_aragog_data(runner)
    runner.start(resume=resume, offline=True)
    return pd.read_csv(run_dir / 'runtime_helpfile.csv', sep=r'\s+')


@pytest.mark.physics_invariant
def test_a_restart_from_a_level_row_repeats_the_run():
    """A run that stopped at a level first ends the cut step, with the flux line of the row, and
    then gives the rows of the uninterrupted run."""
    # SOCRATES reads file names of at most 132 bytes, so the output is not under tmp_path
    with tempfile.TemporaryDirectory(prefix='lvl') as folder:
        run_dir, copy = Path(folder) / 'one', Path(folder) / 'two'
        full = _run(run_dir, ROWS)
        time, end = full['Time'].to_numpy(), full['cmb_cut_step_end'].to_numpy()
        # the last row at a level after which the run goes on for 2 rows, 1 of them the rest
        whole_rest = np.isclose(time[1:-1], end[:-2], rtol=1e-9, atol=0.0)
        seams = np.flatnonzero((end[:-2] > time[:-2]) & whole_rest)
        assert seams.size, 'no step after a level row ends at the stored end of the cut step'
        seam = int(seams[-1])
        _cut_back(run_dir, copy, seam + 1)
        kept = {path.name.split('_int')[0] for path in (copy / 'data').glob('*_int.nc')}
        for path in (copy / 'data').glob('*_atm.nc'):
            if path.name.split('_atm')[0] not in kept:
                path.unlink()
        resumed = _run(copy, ROWS, resume=True)
        logs = ''.join(path.read_text() for path in copy.glob('proteus_*.log'))
        assert f'RESUME at helpfile row {seam + 1},' in logs

    assert len(resumed) == len(full) > seam + 2
    row = full.iloc[seam]
    level = row['phi_cmb'] * LEVELS
    assert level == pytest.approx(round(level), abs=1e-3) and 0 <= round(level) <= LEVELS
    assert row['F_atm_slope'] > 0.0
    assert row['F_atm_T_magma'] == pytest.approx(row['T_magma'], rel=1e-9)
    for run in (full, resumed):
        assert (run['atm_converged'].iloc[seam:] == 1.0).all()
    assert resumed['Time'].iloc[seam + 1] == pytest.approx(end[seam], rel=1e-9)
    assert np.isfinite(full[COLUMNS]).all(axis=None)
    for name in COLUMNS:
        np.testing.assert_allclose(
            resumed[name], full[name], rtol=1e-5, atol=1e-6, equal_nan=False, err_msg=name
        )
