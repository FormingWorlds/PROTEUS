"""Slow-tier integration test: a resumed run with the real AGNI continues the run.

Exercises the resume branch of ``Proteus.start()`` with AGNI on the dummy interior and
CALLIOPE. AGNI starts each solve from the temperature profile of the solve before it. That
profile and the spectral file are in the memory of an uninterrupted run; a resumed run reads
the profile from the ``_atm.nc`` file of its row and builds the AGNI struct again.

Invariants asserted:

- Every helpfile column except ``runtime`` is exactly equal to the uninterrupted run,
  and the rows of the first leg stay as they are, with their wall-clock times.
- AGNI converges in every compared row, and the outgoing flux and the surface temperature
  change in each step after the resume, so the comparison is not between frozen states.
- T_surf > 0 K, P_surf > 0 bar.

See also:
- docs/How-to/testing.md
- docs/Explanations/test_framework.md
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from helpers import PROTEUS_ROOT

from proteus import Proteus

pytestmark = [
    pytest.mark.slow,
    pytest.mark.timeout(3600),
    pytest.mark.skipif(sys.platform == 'darwin', reason='CI runs AGNI on Linux only'),
]


def _run(output_dir, iters_max, *, resume=False):
    """Run AGNI on the dummy interior to ``iters_max`` iterations; return the helpfile."""
    from proteus.utils.data import download_sufficient_data

    runner = Proteus(config_path=PROTEUS_ROOT / 'tests' / 'integration' / 'dummy_agni.toml')
    config = runner.config
    config.star.module = 'dummy'
    config.star.dummy.radius = 0.3  # R_sun
    config.star.dummy.Teff = 3400.0  # K
    config.orbit.module = None
    config.interior_energetics.heat_tidal = False
    config.atmos_clim.agni.solve_energy = True
    config.atmos_clim.agni.spectral_file = 'greygas'
    config.atmos_clim.rayleigh = False  # AGNI has no Rayleigh scattering in a grey gas
    config.params.stop.iters.minimum = 1
    config.params.stop.iters.maximum = iters_max
    config.params.stop.time.minimum = 0.0
    config.params.out.path = str(output_dir)
    config.params.out.plot_mod = None
    config.params.out.archive_mod = 'none'
    runner.init_directories()
    config.params.offline = False
    try:
        download_sufficient_data(config)
    except OSError:
        pass  # without a network, the run names the file that is missing
    runner.start(resume=resume, offline=True)
    return runner.hf_all


@pytest.mark.physics_invariant
def test_agni_resume_reproduces_uninterrupted_run():
    """A stop after 7 rows and a resume give the same 10 rows as 1 uninterrupted run."""
    # SOCRATES reads file names of at most 132 bytes, so the output is not under tmp_path
    with tempfile.TemporaryDirectory(prefix='agni') as short:
        reference = _run(Path(short) / 'one', 9)
        first = _run(Path(short) / 'two', 6)
        resumed = _run(Path(short) / 'two', 9, resume=True)

    assert (len(first), len(reference)) == (7, 10)
    assert reference['atm_converged'].eq(1.0).all()  # -1 marks a failed solve
    assert np.isfinite(reference).all(axis=None)
    assert (reference[['T_surf', 'P_surf']] > 0.0).all(axis=None)
    steps = reference[['F_olr', 'T_surf']].iloc[len(first) - 1 :].diff().iloc[1:]
    assert (steps.abs() > 0.0).all(axis=None)
    pd.testing.assert_frame_equal(resumed.iloc[: len(first)], first, check_exact=True)
    pd.testing.assert_frame_equal(
        resumed.drop(columns='runtime'), reference.drop(columns='runtime'), check_exact=True
    )
