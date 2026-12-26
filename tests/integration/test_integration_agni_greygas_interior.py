# AGNI grey-gas atmosphere coupled to the dummy interior.
#
# Integration tier: this drives the Julia/AGNI solver for a coupled step and
# needs the 300 s budget, where the smoke cases in test_smoke_atmos_interior.py
# finish in under 30 s. A file carries one tier, so that the tier filters
# select every test exactly once.
#
# Documentation: For testing standards, see:
# - docs/How-to/testing.md
# - docs/Explanations/test_framework.md
#
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from _smoke_invariants import assert_smoke_conservation_invariants
from helpers import PROTEUS_ROOT

from proteus import Proteus
from proteus.atmos_clim import agni as agni_mod
from proteus.utils.coupler import ZeroHelpfileRow

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]

# Run the AGNI coupling only in nightly CI (requires compiled binaries)
RUN_NIGHTLY_SMOKE = os.environ.get('PROTEUS_CI_NIGHTLY', '0') == '1'


@pytest.mark.physics_invariant
@pytest.mark.skipif(
    not RUN_NIGHTLY_SMOKE,
    reason='AGNI coupling test requires Julia/AGNI binaries (nightly only)',
)
@pytest.mark.timeout(600)
def test_agni_greygas_dummy_interior_coupling():
    """AGNI (grey gas) + dummy interior coupled step.

    Physical scenario: AGNI solves radiative-convective balance for a
    thick outgassed atmosphere above a magma-ocean surface held by the
    dummy interior. The grey-gas scheme needs no SOCRATES spectral file
    or stellar spectrum, so the test isolates the Julia-Python
    interface and the AGNI solver itself from the data pipeline.

    Validates:
    - AGNI boots and executes without Julia runtime errors
    - No NaN propagation from Julia to Python (F_atm, T_surf)
    - The transit photosphere sits above the surface (0 < p_obs <
      P_surf) and emits cooler than the magma surface (T_obs <
      T_surf); the dummy atmosphere copies the surface values into
      both observables, so the strict inequalities also guard against
      silently running the dummy module instead of AGNI
    - Conservation invariants across the coupled step

    Integration tier: the first AGNI solve dominates the wall time, so it
    starts from the analytic T(p) guess with a 200 K step cap for the first
    3 loops, on 20 levels: most of the solve is rainout, whose cost grows
    with about the square of the level count. The default isothermal start
    and 50 levels run on Linux in test_slow_agni_aragog.py.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = PROTEUS_ROOT / 'input' / 'dummy.toml'

        runner = Proteus(config_path=config_path)

        # AGNI atmosphere over dummy interior modules. Grey-gas mode
        # bypasses the spectral-file and stellar-spectrum machinery.
        # The module must be set before init_directories so the
        # SOCRATES directory (RAD_DIR) is registered for the banner.
        runner.config.atmos_clim.module = 'agni'
        runner.config.atmos_clim.agni.spectral_file = 'greygas'
        runner.config.interior_energetics.module = 'dummy'
        runner.config.interior_struct.module = 'dummy'

        # Override output path via config (proper way - triggers init_directories)
        runner.config.params.out.path = str(Path(tmpdir) / 'output')
        runner.init_directories()

        # Moderate initial temperature to keep AGNI in a convergent regime
        runner.config.planet.tsurf_init = 2000.0
        runner.config.atmos_clim.agni.ini_profile = 'analytic'
        runner.config.atmos_clim.agni.dx_max_ini = 200.0
        runner.config.atmos_clim.num_levels = 20

        # The dummy interior does not advance model time, so cap the
        # iteration count to bound the number of AGNI solves (init
        # loops plus one coupled step) instead of relying on the
        # maximum-time stop.
        runner.config.params.stop.time.minimum = 1.0
        runner.config.params.stop.time.maximum = 2.0
        runner.config.params.stop.iters.minimum = 1
        runner.config.params.stop.iters.maximum = 5

        # Disable plotting/archiving
        runner.config.params.out.plot_mod = 0
        runner.config.params.out.write_mod = 0
        runner.config.params.out.archive_mod = 'none'

        runner.start(resume=False, offline=True)

        # Validate helpfile
        assert runner.hf_all is not None
        assert len(runner.hf_all) > 0

        final_row = runner.hf_all.iloc[-1]

        # F_atm: finite and bounded. Negative values are physical when
        # greenhouse forcing exceeds OLR over a dummy interior.
        f_atm = final_row['F_atm']
        assert not np.isnan(f_atm), 'AGNI should produce valid F_atm (no NaN from Julia)'
        assert not np.isinf(f_atm)
        assert abs(f_atm) < 1e7, f'|F_atm| should be < 1e7 W/m^2, got {f_atm}'

        # F_int: the dummy interior mirrors F_atm, so it must be finite
        # whenever the coupled step completed.
        f_int = final_row['F_int']
        assert not np.isnan(f_int)
        assert abs(f_int) < 1e7

        # The transit photosphere must sit above the surface: AGNI
        # derives p_obs from the optical-depth profile. The dummy
        # atmosphere copies P_surf into p_obs exactly, so the strict
        # upper bound discriminates a real AGNI solve from a silent
        # fallback to the dummy module; the lower bound catches a NaN
        # or unwritten observable.
        p_obs = final_row['p_obs']
        p_surf = final_row['P_surf']
        assert 0.0 < p_obs < p_surf, (
            f'photosphere must sit above the surface, p_obs={p_obs}, P_surf={p_surf} bar'
        )

        # The emitting level is cooler than the magma surface beneath
        # a greenhouse atmosphere; the dummy module copies T_surf.
        assert final_row['T_obs'] < final_row['T_surf']

        # Outgoing longwave is positive for any atmosphere above 0 K.
        assert final_row['F_olr'] > 0.0

        # Surface temperature physical
        t_surf = final_row['T_surf']
        assert not np.isnan(t_surf)
        assert 50 <= t_surf <= 10000

        # Conservation invariants across the coupled step
        assert_smoke_conservation_invariants(runner.hf_all)

        # No AGNI solve was rejected (-1) or skipped (0)
        converged = runner.hf_all['atm_converged']
        assert converged.gt(0.0).all(), f'atm_converged per row: {converged.tolist()}'


@pytest.mark.physics_invariant
@pytest.mark.skipif(
    not RUN_NIGHTLY_SMOKE,
    reason='AGNI solver test requires Julia/AGNI binaries (nightly only)',
)
def test_agni_solve_is_the_same_on_a_clock_that_jumps(monkeypatch, tmp_path):
    """The real AGNI solver gives the same grey-gas column when the clock jumps by 1e6 s.

    AGNI stops a solve when ``runtime > max_runtime``, so a clock that jumps by J at the start
    of a solve acts as a limit that is J shorter; the wrapper below shortens the limit by J.
    A finite limit then ends every attempt on its first step. The last solve shows that this
    stand-in reaches AGNI: with a limit of 900 s, the same jump ends each of the 3 attempts
    without an exception, unconverged.
    """
    runner = Proteus(config_path=PROTEUS_ROOT / 'input' / 'dummy.toml')
    cfg = runner.config
    cfg.atmos_clim.module = 'agni'
    cfg.atmos_clim.surf_state = 'fixed'
    cfg.atmos_clim.agni.spectral_file = 'greygas'
    cfg.atmos_clim.agni.ini_profile = 'analytic'
    cfg.atmos_clim.agni.rainout = False
    cfg.atmos_clim.agni.oceans = False
    cfg.params.out.path = str(tmp_path / 'output')
    cfg.params.out.plot_mod = 0
    runner.init_directories()
    dirs = runner.directories
    hf_row = ZeroHelpfileRow() | {
        'T_surf': 1500.0,
        'T_magma': 1500.0,
        'P_surf': 100.0,
        'gravity': 9.81,
        'R_int': 6.371e6,
        'R_xuv': 6.371e6,
        'p_xuv': 1.0e-5,
        'H2O_vmr': 1.0,
    }
    agni_mod.activate_julia(dirs, 0)
    real_solve = agni_mod.jl.AGNI.solver.solve_energy_b

    def _solve(jump, limit=None):
        """Column and fluxes of a cold start on a clock that jumps by ``jump`` s."""
        ends = []  # what each call of the real solver returns, None after an exception

        def _jumping(atmos, **kwargs):
            ends.append(None)
            kwargs['max_runtime'] = (limit or kwargs['max_runtime']) - jump
            ends[-1] = bool(real_solve(atmos, **kwargs))
            return ends[-1]

        agni = SimpleNamespace(solver=SimpleNamespace(solve_energy_b=_jumping))
        with monkeypatch.context() as patch:
            atmos = agni_mod.init_agni_atmos(dirs, cfg, dict(hf_row), '')
            atmos = agni_mod.update_agni_atmos(atmos, dict(hf_row), dirs, cfg)
            assert not bool(atmos.transparent)
            patch.setattr(agni_mod, 'jl', SimpleNamespace(AGNI=agni))
            atmos, success = agni_mod._solve_energy(atmos, 5, dirs, cfg)
        return success, ends, np.array(atmos.tmp), np.array(atmos.flux_tot)

    still, jump = _solve(0.0), _solve(1e6)
    assert still[:2] == (True, [True])
    assert jump[:2] == still[:2]
    np.testing.assert_array_equal(jump[2], still[2])
    np.testing.assert_array_equal(jump[3], still[3])
    assert np.all(still[2] > 0.0)

    timed = _solve(1e6, limit=900.0)
    assert timed[:2] == (False, [False] * 3)
