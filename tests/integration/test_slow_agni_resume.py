"""Slow-tier integration test: a resumed run with the real AGNI continues the run.

Exercises the resume branch of ``Proteus.start()`` with AGNI on the dummy interior and
CALLIOPE. AGNI starts each solve from the temperature profile of the solve before it. That
profile and the spectral file are in the memory of an uninterrupted run; a resumed run reads
the profile from the ``_atm.nc`` file of its row and builds the AGNI struct again. The second
test uses the default spectral file with Rayleigh scattering and a star spectrum that starts at
300 nm, where PROTEUS sets the coefficients of the bands below with the star temperature.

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

import proteus.atmos_clim.agni as agni
import proteus.star.wrapper as star
from proteus import Proteus
from proteus.config._atmos_clim import AtmosClim

pytestmark = [
    pytest.mark.slow,
    pytest.mark.timeout(3600),
    pytest.mark.skipif(sys.platform == 'darwin', reason='CI runs AGNI on Linux only'),
]


def _run(output_dir, iters_max, *, resume=False, scatter=False):
    """Run AGNI on the dummy interior to ``iters_max`` iterations; return the helpfile.

    The gas is grey, or with `scatter` that of the default spectral file with Rayleigh
    scattering."""
    from proteus.utils.data import download_sufficient_data

    runner = Proteus(config_path=PROTEUS_ROOT / 'tests' / 'integration' / 'dummy_agni.toml')
    config = runner.config
    config.star.module = 'dummy'
    config.star.dummy.radius = 0.3  # R_sun
    config.star.dummy.Teff = 3400.0  # K
    config.orbit.module = None
    config.interior_energetics.heat_tidal = False
    config.atmos_clim.agni.solve_energy = True
    if scatter:
        default = AtmosClim()
        config.atmos_clim.spectral_group = default.spectral_group
        config.atmos_clim.spectral_bands = default.spectral_bands
    else:
        config.atmos_clim.agni.spectral_file = 'greygas'
    config.atmos_clim.rayleigh = scatter  # AGNI has no Rayleigh scattering in a grey gas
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
    resumed, n_first = _assert_resume_equals_one_run()
    assert (len(resumed), n_first) == (10, 7)


@pytest.mark.physics_invariant
def test_agni_resume_keeps_the_scattering_coefficients(monkeypatch):
    """The same for the default spectral file with Rayleigh scattering, below a star that warms
    by 1e-3 K per year while its spectrum, which starts at 300 nm, stays that of the first row.
    The coefficients of the bands below 290 nm belong to that spectrum, so the resumed run
    must not build them with the temperature of its own row."""
    new_spectrum, temperature = star.get_new_spectrum, star.update_stellar_temperature

    def spectrum_from_300_nm(*args, **kwargs):
        wl, fl = (np.asarray(x) for x in new_spectrum(*args, **kwargs))
        return wl[wl >= 300.0], fl[wl >= 300.0]

    def warming_star(hf_row, *args, **kwargs):
        temperature(hf_row, *args, **kwargs)
        hf_row['T_star'] += 1e-3 * hf_row['Time']

    monkeypatch.setattr(star, 'get_new_spectrum', spectrum_from_300_nm)
    monkeypatch.setattr(star, 'update_stellar_temperature', warming_star)
    fill, filled = agni.fill_dark_bands, []
    monkeypatch.setattr(
        agni, 'fill_dark_bands', lambda *args: (filled.append(args[2]), fill(*args))
    )

    resumed, n_first = _assert_resume_equals_one_run(scatter=True)

    built = resumed['star_spec_temp']
    assert built.nunique() == 1 and filled == [built.iloc[0]] * 3
    assert (resumed['T_star'].iloc[n_first:] - built.iloc[n_first:] > 1e-3).all()


def _assert_resume_equals_one_run(**options):
    """Compare a run of 10 rows with a run stopped after 7 rows and resumed.

    Returns the helpfile of the resumed run and the number of rows of its first leg."""
    # SOCRATES reads file names of at most 132 bytes, so the output is not under tmp_path
    with tempfile.TemporaryDirectory(prefix='agni') as short:
        reference = _run(Path(short) / 'one', 9, **options)
        first = _run(Path(short) / 'two', 6, **options)
        resumed = _run(Path(short) / 'two', 9, resume=True, **options)

    assert (len(first), len(reference)) == (7, 10)
    assert reference['atm_converged'].eq(1.0).all()  # -1 marks a failed solve
    assert np.isfinite(reference).all(axis=None)
    assert (reference[['T_surf', 'P_surf']] > 0.0).all(axis=None)
    steps = reference[['F_olr', 'T_surf']].diff().iloc[len(first) :]
    assert (steps.abs() > 0.0).all(axis=None)
    pd.testing.assert_frame_equal(resumed.iloc[: len(first)], first, check_exact=True)
    pd.testing.assert_frame_equal(
        resumed.drop(columns='runtime'), reference.drop(columns='runtime'), check_exact=True
    )
    return resumed, len(first)
