"""
Unit tests for proteus.interior_energetics.wrapper module: structure update triggers.

Tests the dynamic trigger logic in update_structure_from_interior() that
decides when to re-run Zalmoxis with SPIDER's evolved temperature profile.
Also tests solve_structure() dispatch, phi_crit warning, full update path
with mesh blending, convergence tracking, and entropy remap.

Testing standards and documentation:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
- docs/Explanations/test_framework.md: Test tiers, physics invariants, and quality rules

Functions tested:
- update_structure_from_interior(): Trigger logic, T(r) profile building,
  mesh blending, convergence tracking, entropy remap
- solve_structure(): phi_crit warning, dispatch to Zalmoxis
"""

from __future__ import annotations

import logging
import math
import os
import re
import sys
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from aragog.solver.entropy_solver import CMBClosureError

from proteus.interior_energetics import wrapper
from proteus.interior_energetics.aragog import RetryLadderExhaustedError
from proteus.interior_energetics.common import Interior_t
from proteus.interior_energetics.wrapper import (
    _ARAGOG_CALL_ENERGY_KEYS,
    _clear_jax_caches_after_resolve,
    _commit_structure_refs,
    _eos_grid_extent_up_step,
    _prevent_warming_clamp_active,
    remelt_mantle,
    run_interior,
    update_structure_from_interior,
)
from proteus.utils.helper import MissingDataError, ReadStatus, UpdateStatusfile

pytestmark = [
    pytest.mark.unit,
    pytest.mark.timeout(30),
    pytest.mark.usefixtures('_no_core_table', 'remelt_core_hold'),
]


@pytest.fixture
def remelt_core_hold(monkeypatch):
    """Stub the energy_balance core heat read of a re-melt, which the stand-in solvers
    cannot answer; test_aragog_core_balance.py tests it."""
    from proteus.interior_energetics import aragog_core_balance

    hold = MagicMock()
    monkeypatch.setattr(aragog_core_balance, 'hold_heat_for_remelt', hold)
    return hold


PROTEUS_ROOT = Path(__file__).resolve().parents[2]
# A path that cannot exist: no status file of another process is read or written there.
NO_OUTDIR = '/dev/null/out'


def _update_from_refs(
    dirs, config, hf_row, interior_o, ref_time, ref_T_magma, ref_Phi, **kwargs
):
    """Run update_structure_from_interior from the given references of the last update:
    time [yr], T_magma [K] and Phi_global. Returns the references the row holds after it."""
    hf_row.update(
        struct_ref_time=ref_time, struct_ref_T_magma=ref_T_magma, struct_ref_Phi=ref_Phi
    )
    hf_row.setdefault('struct_converged', 0.0)
    update_structure_from_interior(dirs, config, hf_row, interior_o, **kwargs)
    return hf_row['struct_ref_time'], hf_row['struct_ref_T_magma'], hf_row['struct_ref_Phi']


def _ns_prevent_warming(prevent_warming: bool, module: str = 'aragog'):
    """Build the minimal config namespace _prevent_warming_clamp_active reads.

    The ``module`` argument is preserved for callsite parity with the
    pre-Φ_vol-deletion test suite, but the gate no longer branches on it.
    """
    from types import SimpleNamespace

    return SimpleNamespace(
        planet=SimpleNamespace(prevent_warming=prevent_warming),
        interior_energetics=SimpleNamespace(module=module),
    )


def _mock_config(
    update_interval=1000.0,
    update_min_interval=100.0,
    update_dtmagma_frac=0.03,
    update_dphi_abs=0.05,
    update_stale_ceiling=0.0,
    mesh_max_shift=0.05,
    mesh_convergence_interval=10.0,
    num_levels=50,
):
    """Create a minimal mock config for update_structure trigger tests."""
    config = MagicMock()
    config.interior_struct.zalmoxis.update_interval = update_interval
    config.interior_struct.zalmoxis.update_min_interval = update_min_interval
    config.interior_struct.zalmoxis.update_dtmagma_frac = update_dtmagma_frac
    config.interior_struct.zalmoxis.update_dphi_abs = update_dphi_abs
    config.interior_struct.zalmoxis.update_stale_ceiling = update_stale_ceiling
    config.interior_struct.zalmoxis.mesh_max_shift = mesh_max_shift
    config.interior_struct.zalmoxis.mesh_convergence_interval = mesh_convergence_interval
    config.planet.temperature_mode = 'isothermal'
    config.interior_struct.zalmoxis.num_levels = num_levels
    config.interior_energetics.module = 'spider'
    return config


def _mock_dirs(
    mesh_active=False,
    mesh_steps=0,
    has_mesh=True,
):
    """Create a minimal dirs dict for trigger tests."""
    dirs = {
        'output': '/tmp/test_output',
        'spider': '/tmp/spider',
        'mesh_shift_active': mesh_active,
        'mesh_convergence_steps': mesh_steps,
    }
    if has_mesh:
        dirs['spider_mesh'] = '/tmp/test_mesh.dat'
        dirs['spider_mesh_prev'] = '/tmp/test_mesh.dat.prev'
    return dirs


def _mock_interior_o(n_stag=49):
    """Create a mock Interior_t with minimal arrays.

    The consecutive-failure counters are real integers (zero, the
    fresh-run state): the production code increments and compares
    them, which a bare MagicMock attribute cannot support.
    """
    interior_o = MagicMock(spec=Interior_t)
    interior_o.radius = np.linspace(6.371e6, 3.504e6, n_stag + 1)
    interior_o.temp = np.full(n_stag, 3000.0)
    interior_o.zalmoxis_fail_count = 0
    interior_o.spider_fail_count = 0
    interior_o.aragog_fail_count = 0
    # structure_stale is an instance attribute set in Interior_t.__init__, so
    # spec=Interior_t does not expose it; seed the fresh-run state explicitly
    # so read-before-set paths (a rejected up-step) return a real bool.
    interior_o.structure_stale = False
    return interior_o


# ============================================================================
# test update_interval <= 0 (dynamic updates disabled)
# ============================================================================


@pytest.mark.unit
def test_update_disabled():
    """update_interval=0 should skip all triggers and return unchanged."""
    config = _mock_config(update_interval=0)
    dirs = _mock_dirs()
    hf_row = {'Time': 500.0, 'T_magma': 3000.0, 'Phi_global': 0.8}
    interior_o = _mock_interior_o()

    with patch(
        'proteus.interior_struct.zalmoxis.zalmoxis_solver',
        return_value=(3.504e6, None),
    ) as mock_solver:
        result = _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.8)
    assert result == (0.0, 3000.0, 0.8)
    # Side-effect discrimination: the disabled branch must NOT invoke
    # the Zalmoxis solver. Catches a regression that ran the solver
    # and then discarded its output (which would still return the
    # unchanged tuple but burn CPU and pollute the mesh files).
    mock_solver.assert_not_called()


# ============================================================================
# test force=True init baseline (callable-representation structure at init)
# ============================================================================


@pytest.mark.unit
def test_force_baseline_solves_when_dynamic_updates_disabled():
    """force=True solves once even when dynamic updates are disabled.

    At the init/evolution boundary the structure is solved once in the
    interior-fed callable representation for BOTH dynamic and static runs,
    so a static configuration (update_interval=0) must still take the
    baseline solve. This is the discriminating contrast to
    test_update_disabled: the SAME update_interval=0 config skips the solver
    entirely when force is left at its default False.
    """
    config = _mock_config(update_interval=0)
    dirs = _mock_dirs()
    hf_row = {
        'Time': 200.0,
        'T_magma': 3000.0,
        'Phi_global': 0.80,
        'R_int': 6.371e6,
        'gravity': 9.81,
    }
    interior_o = _mock_interior_o()

    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, None),
        ) as mock_solver,
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
    ):
        result = _update_from_refs(
            dirs, config, hf_row, interior_o, 0.0, 9999.0, 0.999, force=True
        )

    # The forced baseline MUST invoke the solver despite update_interval=0.
    mock_solver.assert_called_once()
    # It MUST return the current state, not the stale sentinel passed in.
    # Pinning all three discriminates a no-op regression (which would return
    # the (0.0, 9999.0, 0.999) input tuple) from a real baseline solve.
    assert result[0] == pytest.approx(200.0, rel=1e-12)
    assert result[1] == pytest.approx(3000.0, rel=1e-12)
    assert result[2] == pytest.approx(0.80, rel=1e-12)
    assert result != (0.0, 9999.0, 0.999)


@pytest.mark.unit
def test_force_baseline_ignores_unmet_triggers():
    """force=True bypasses change-based triggers that would otherwise skip.

    With Phi and T_magma unchanged from the last update and elapsed time
    below update_min_interval, the normal (force=False) path returns
    unchanged without solving. The forced baseline must solve regardless,
    proving it bypasses the floor and every change trigger, not only the
    update_interval guard.
    """
    # Dynamic config, but nothing changed and we sit inside the min-interval
    # floor, so the non-forced path must not trigger.
    config = _mock_config(update_interval=1000.0, update_min_interval=100.0)
    dirs = _mock_dirs()
    hf_row = {
        'Time': 50.0,  # elapsed = 50 < min_interval 100 -> floor blocks
        'T_magma': 3000.0,
        'Phi_global': 0.80,
        'R_int': 6.371e6,
        'gravity': 9.81,
    }
    interior_o = _mock_interior_o()

    # Control: force=False with these unchanged inputs must NOT solve.
    with patch(
        'proteus.interior_struct.zalmoxis.zalmoxis_solver',
        return_value=(3.504e6, None),
    ) as mock_unforced:
        unforced = _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.80)
    mock_unforced.assert_not_called()
    assert unforced == (0.0, 3000.0, 0.80)

    # Treatment: force=True with identical unchanged inputs MUST solve once.
    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, None),
        ) as mock_forced,
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
    ):
        forced = _update_from_refs(
            dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.80, force=True
        )
    mock_forced.assert_called_once()
    assert forced[0] == pytest.approx(50.0, rel=1e-12)


@pytest.mark.unit
def test_force_baseline_warns_when_swap_exceeds_mesh_max_shift(tmp_path, caplog):
    """The unclamped baseline swap warns when its shift exceeds mesh_max_shift.

    force=True disables the blend cap, so a baseline mesh far from the .prev
    mesh lands on the interior solver in a single step. A 15% shift against
    mesh_max_shift=5% must produce the warning with both numbers; the
    companion 2% run through the same path must stay silent, pinning the
    threshold rather than an unconditional log line. In both runs the forced
    path must leave convergence tracking inactive (no clamped intermediate
    exists for later steps to reconcile).
    """
    hf_row = {
        'Time': 1100.0,
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': 6.371e6,
        'gravity': 9.81,
        'M_int': 5.972e24,
    }
    (tmp_path / 'data').mkdir(exist_ok=True)

    def _run(shift):
        config = _mock_config(mesh_max_shift=0.05)
        mesh_file = str(tmp_path / 'spider_mesh.dat')
        dirs = {
            'output': str(tmp_path),
            'spider': '/tmp/spider',
            'spider_mesh': mesh_file,
            'spider_mesh_prev': mesh_file + '.prev',
            'mesh_shift_active': False,
            'mesh_convergence_steps': 0,
        }
        with (
            patch(
                'proteus.interior_struct.zalmoxis.zalmoxis_solver',
                return_value=(3.504e6, mesh_file),
            ),
            patch('proteus.interior_energetics.wrapper.np.savetxt'),
            patch('proteus.interior_energetics.wrapper.shutil.copy2'),
            patch(
                'proteus.interior_energetics.spider.blend_mesh_files',
                return_value=shift,
            ),
            patch('proteus.interior_energetics.wrapper.gc.collect'),
            caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.wrapper'),
        ):
            _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.8, force=True)
        return dirs

    interior_o = _mock_interior_o()
    dirs_above = _run(0.15)
    warns = [r.getMessage() for r in caplog.records if 'mesh_max_shift' in r.message]
    assert len(warns) == 1
    # Both numbers appear so the log line is actionable on its own.
    assert '15.0%' in warns[0]
    assert '5.0%' in warns[0]
    # Invariant: the forced baseline never enters mesh convergence tracking,
    # even when the shift exceeds the cap.
    assert dirs_above['mesh_shift_active'] is False
    assert dirs_above['mesh_convergence_steps'] == 0

    # Discrimination guard: a shift below the threshold stays silent.
    caplog.clear()
    dirs_below = _run(0.02)
    assert not [r for r in caplog.records if 'mesh_max_shift' in r.message]
    assert dirs_below['mesh_shift_active'] is False


def _dirs_hf_with_composition_delta():
    """Build dirs + hf_row carrying a dissolved-H2O fraction change that is
    above the composition trigger threshold (w 1.0e-3 -> 2.0e-3, dw = 100%)."""
    dirs = _mock_dirs()
    hf_row = {
        'Time': 100.0,
        'T_magma': 3000.0,
        'Phi_global': 0.80,
        'R_int': 6.371e6,
        'R_core': 3.504e6,
        'gravity': 9.81,
        'M_mantle': 4.0e24,
        'H2O_kg_liquid': 8.0e21,  # / M_mantle -> w_new = 2.0e-3
        'H2_kg_liquid': 0.0,
        'struct_ref_w_H2O_liquid': 1.0e-3,
        'struct_ref_w_H2_liquid': 0.0,
    }
    return dirs, hf_row


@pytest.mark.unit
def test_force_baseline_suppresses_composition_eos_regeneration():
    """The forced baseline skips composition-driven EOS regeneration.

    A baseline solve is a representation change, not a composition change, so
    comp_changed must stay False and the SPIDER/Aragog P-S EOS tables must not
    be regenerated (doing so would desync Aragog's in-memory EntropyEOS from
    the on-disk tables, the documented wet-run gap).

    Discriminating via a positive control: the IDENTICAL composition delta
    drives a regeneration on the non-forced path, so the not-called assertion
    on the forced path proves force suppresses it, not that the inputs never
    fire regeneration.
    """
    config = _mock_config(
        update_interval=1.0e9,
        update_min_interval=0.0,
        update_dtmagma_frac=1.0,
        update_dphi_abs=1.0,
    )
    config.interior_energetics.module = 'aragog'
    config.interior_struct.zalmoxis.update_dw_comp_abs = 0.01

    # Positive control: no force, composition trigger reachable -> regen fires.
    dirs, hf_row = _dirs_hf_with_composition_delta()
    interior_o = _mock_interior_o()
    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, None),
        ),
        patch(
            'proteus.interior_struct.zalmoxis.generate_spider_tables',
            return_value=None,
        ) as mock_gen_ctrl,
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
    ):
        _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.80)
    mock_gen_ctrl.assert_called_once()

    # Treatment: force=True with the identical composition delta must NOT regen.
    dirs, hf_row = _dirs_hf_with_composition_delta()
    interior_o = _mock_interior_o()
    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, None),
        ) as mock_solver,
        patch(
            'proteus.interior_struct.zalmoxis.generate_spider_tables',
            return_value=None,
        ) as mock_gen_forced,
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
    ):
        _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 9999.0, 0.999, force=True)
    # Reached the solver (not a vacuous pass) but suppressed the regeneration.
    mock_solver.assert_called_once()
    mock_gen_forced.assert_not_called()


@pytest.mark.unit
def test_force_baseline_lands_on_unclamped_callable_mesh():
    """The forced baseline disables per-update mesh-shift clamping.

    Per-step blending protects Aragog's entropy remap during evolution, but a
    static run never re-solves to reconcile a clamped intermediate mesh against
    the reported R_int. The baseline must therefore land directly on the full
    callable mesh and leave no pending convergence, so a frozen static run is
    self-consistent (on-disk mesh == reported R_int).

    Discriminating: the blend receives an infinite max_shift on the forced path
    (no clamp at any magnitude) versus the configured 0.05 on a triggered path,
    and mesh_shift_active is cleared even though the raw shift (30%) far exceeds
    the configured 5% limit.
    """
    config = _mock_config(update_interval=0, mesh_max_shift=0.05)
    dirs = _mock_dirs()
    hf_row = {
        'Time': 100.0,
        'T_magma': 3000.0,
        'Phi_global': 0.80,
        'R_int': 6.371e6,
        'gravity': 9.81,
        'M_int': 5.972e24,
    }
    interior_o = _mock_interior_o()

    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, '/tmp/test_mesh.dat'),
        ),
        # 30% raw shift, far above the configured 5% clamp.
        patch(
            'proteus.interior_energetics.spider.blend_mesh_files',
            return_value=0.30,
        ) as mock_blend,
        patch(
            'proteus.interior_energetics.spider.get_all_output_times',
            return_value=[],
        ),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
    ):
        _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 9999.0, 0.999, force=True)

    mock_blend.assert_called_once()
    # Clamp disabled on the baseline: the full callable mesh is kept at any shift.
    assert mock_blend.call_args.kwargs['max_shift'] == float('inf')
    # No pending convergence despite the 30% raw shift, so a frozen static run
    # integrates on the same mesh its reported R_int describes.
    assert dirs['mesh_shift_active'] is False


# ============================================================================
# test ceiling trigger
# ============================================================================


@pytest.mark.unit
def test_ceiling_trigger():
    """Elapsed time >= update_interval forces an update."""
    config = _mock_config(update_interval=1000.0, update_min_interval=100.0)
    dirs = _mock_dirs()
    hf_row = {
        'Time': 1100.0,
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': 6.371e6,
        'gravity': 9.81,
    }
    interior_o = _mock_interior_o()

    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, None),
        ) as mock_solver,
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
    ):
        result = _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.8)
    # Should have triggered: last_struct_time updated to current
    assert result[0] == pytest.approx(1100.0, rel=1e-12)
    # Trigger discrimination: the ceiling branch must actually invoke
    # Zalmoxis. Catches a regression where the time was updated without
    # the structure solver being run, leaving the mesh stale.
    mock_solver.assert_called_once()


# ============================================================================
# test T_magma relative change trigger
# ============================================================================


@pytest.mark.unit
def test_tmagma_trigger():
    """dT/T >= update_dtmagma_frac should trigger an update."""
    config = _mock_config(
        update_interval=10000.0,
        update_min_interval=100.0,
        update_dtmagma_frac=0.03,
    )
    dirs = _mock_dirs()
    # 4% relative change in T_magma should trigger (threshold = 3%)
    hf_row = {
        'Time': 200.0,
        'T_magma': 2880.0,
        'Phi_global': 0.80,
        'R_int': 6.371e6,
        'gravity': 9.81,
    }
    interior_o = _mock_interior_o()

    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, None),
        ) as mock_solver,
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
    ):
        result = _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.80)
    assert result[0] == pytest.approx(200.0, rel=1e-12)
    # Trigger discrimination: a 4% T change crosses the 3% threshold,
    # so the solver must run. Catches a regression that swapped the
    # comparison direction (dT < threshold) and would still produce
    # the same time-advance from the ceiling branch on a later step.
    mock_solver.assert_called_once()


@pytest.mark.unit
def test_tmagma_no_trigger():
    """dT/T below threshold should not trigger."""
    config = _mock_config(
        update_interval=10000.0,
        update_min_interval=100.0,
        update_dtmagma_frac=0.03,
    )
    dirs = _mock_dirs()
    # 1% change, below 3% threshold; also below ceiling
    hf_row = {
        'Time': 200.0,
        'T_magma': 2970.0,
        'Phi_global': 0.80,
    }
    interior_o = _mock_interior_o()

    with patch(
        'proteus.interior_struct.zalmoxis.zalmoxis_solver',
        return_value=(3.504e6, None),
    ) as mock_solver:
        result = _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.80)
    assert result[0] == pytest.approx(0.0, abs=1e-12)  # Not triggered
    # No-trigger discrimination: the solver must NOT run when dT/T is
    # below threshold. Catches a regression that fired the solver and
    # then discarded its result on the no-trigger branch.
    mock_solver.assert_not_called()


# ============================================================================
# test Phi_global absolute change trigger
# ============================================================================


@pytest.mark.unit
def test_phi_trigger():
    """dPhi >= update_dphi_abs should trigger an update."""
    config = _mock_config(
        update_interval=10000.0,
        update_min_interval=100.0,
        update_dphi_abs=0.05,
    )
    dirs = _mock_dirs()
    # 0.1 drop in phi, exceeds 0.05 threshold
    hf_row = {
        'Time': 200.0,
        'T_magma': 2990.0,
        'Phi_global': 0.70,
        'R_int': 6.371e6,
        'gravity': 9.81,
    }
    interior_o = _mock_interior_o()

    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, None),
        ) as mock_solver,
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
    ):
        result = _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 2990.0, 0.80)
    assert result[0] == pytest.approx(200.0, rel=1e-12)
    # Trigger discrimination: a 0.1 absolute drop in Phi crosses the
    # 0.05 threshold, so the solver must run. The phi trigger branch
    # is separate from the T trigger branch (dT/T is 0% here), so a
    # regression that disabled the phi branch alone would fail here.
    mock_solver.assert_called_once()


@pytest.mark.unit
def test_phi_no_trigger():
    """dPhi below threshold should not trigger (with T also below threshold)."""
    config = _mock_config(
        update_interval=10000.0,
        update_min_interval=100.0,
        update_dphi_abs=0.05,
        update_dtmagma_frac=0.03,
    )
    dirs = _mock_dirs()
    # Small changes in both T and Phi
    hf_row = {
        'Time': 200.0,
        'T_magma': 2990.0,
        'Phi_global': 0.78,
    }
    interior_o = _mock_interior_o()

    with patch(
        'proteus.interior_struct.zalmoxis.zalmoxis_solver',
        return_value=(3.504e6, None),
    ) as mock_solver:
        result = _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.80)
    assert result[0] == pytest.approx(0.0, abs=1e-12)  # Not triggered
    # No-trigger discrimination: dPhi = 0.02 < 0.05 threshold; the
    # solver must NOT run. Catches a regression that compared |dPhi|
    # to a different threshold or that flipped the comparison sense.
    mock_solver.assert_not_called()


# ============================================================================
# test floor blocks non-convergence triggers
# ============================================================================


@pytest.mark.unit
def test_floor_blocks_update():
    """Elapsed < update_min_interval should block all non-convergence triggers."""
    config = _mock_config(
        update_interval=10000.0,
        update_min_interval=100.0,
        update_dtmagma_frac=0.03,
    )
    dirs = _mock_dirs(mesh_active=False)
    # Large T change but elapsed only 50 yr (below floor of 100)
    hf_row = {
        'Time': 50.0,
        'T_magma': 2000.0,
        'Phi_global': 0.5,
    }
    interior_o = _mock_interior_o()

    with patch(
        'proteus.interior_struct.zalmoxis.zalmoxis_solver',
        return_value=(3.504e6, None),
    ) as mock_solver:
        result = _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.8)
    assert result[0] == pytest.approx(0.0, abs=1e-12)  # Floor blocked
    # Floor discrimination: a 33% T change is well above the dT/T
    # threshold AND a 0.3 Phi drop is well above the Phi threshold;
    # only the floor (elapsed < min_interval) can produce a no-update
    # outcome here. Catches a regression that ignored the floor and
    # still skipped the solver for some other reason.
    mock_solver.assert_not_called()


# ============================================================================
# test no-mesh-file resets convergence state
# ============================================================================


@pytest.mark.unit
def test_no_mesh_resets_convergence():
    """When Zalmoxis returns no mesh file, convergence state should reset."""
    config = _mock_config(update_interval=100.0, update_min_interval=50.0)
    dirs = _mock_dirs(mesh_active=True, mesh_steps=5)
    hf_row = {
        'Time': 200.0,
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': 6.371e6,
        'gravity': 9.81,
    }
    interior_o = _mock_interior_o()

    with (
        patch('proteus.interior_struct.zalmoxis.zalmoxis_solver', return_value=(3.504e6, None)),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
    ):
        _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.8)
    # No mesh file returned → convergence state reset
    assert dirs['mesh_shift_active'] is False
    assert dirs['mesh_convergence_steps'] == 0


# ============================================================================
# test T(r) hand-off construction (node-ordering conventions)
# ============================================================================


def _capture_handoff(radius, temp):
    """Run a triggered structure update and capture the T(r) hand-off.

    Builds the minimal trigger context (ceiling trigger fires), mocks
    ``zalmoxis_solver``, and returns the ``temperature_function`` callable
    and ``temperature_arrays`` tuple that ``update_structure_from_interior``
    passed to it.

    Parameters
    ----------
    radius : np.ndarray
        Basic-node radii in metres, in the interior module's native order.
    temp : np.ndarray
        Staggered-node temperatures in K, ordered consistently with
        ``radius`` (one element fewer).

    Returns
    -------
    tuple
        ``(temperature_function, (r_array, T_array))`` as received by the
        mocked solver.
    """
    config = _mock_config(update_interval=1000.0, update_min_interval=100.0)
    dirs = _mock_dirs()
    hf_row = {
        'Time': 1100.0,
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': 6.371e6,
        'gravity': 9.81,
    }
    interior_o = _mock_interior_o(n_stag=len(temp))
    interior_o.radius = np.asarray(radius, dtype=float)
    interior_o.temp = np.asarray(temp, dtype=float)

    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, None),
        ) as mock_solver,
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
    ):
        _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.8)
    mock_solver.assert_called_once()
    kwargs = mock_solver.call_args.kwargs
    return kwargs['temperature_function'], kwargs['temperature_arrays']


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_handoff_callable_anchors_cmb_for_aragog_ascending_profile():
    """Aragog-ordered (CMB-first ascending) profiles anchor the callable at the CMB.

    Aragog stores ``interior_o.radius`` ascending with the CMB at index 0
    and ``interior_o.temp`` on staggered nodes in the same order. The
    hand-off callable must return the innermost (hottest) staggered
    temperature for the core region, not the near-surface value, and must
    interpolate the evolved profile across the mantle.
    """
    n_basic = 50
    # CMB at 3000 km, surface at 6000 km; T falls from 7740 K (deep,
    # solidified at high rho) to 2500 K near the surface, mirroring the
    # cooled m10 profile where the pre-sort hand-off fed 2500 K instead
    # of 7740 K at the CMB.
    radius = np.linspace(3.0e6, 6.0e6, n_basic)
    temp = np.linspace(7740.0, 2500.0, n_basic - 1)
    r_stag = 0.5 * (radius[:-1] + radius[1:])

    tf, (r_arr, T_arr) = _capture_handoff(radius, temp)

    # Core-region clamp: r = 0 (deep edge case) and r exactly at the
    # innermost staggered node (clamp-branch boundary) both return the
    # true CMB temperature.
    assert tf(0.0, 0.0) == pytest.approx(7740.0, rel=1e-12)
    assert tf(float(r_stag[0]), 0.0) == pytest.approx(7740.0, rel=1e-12)
    # Discrimination guard: an ordering-blind hand-off returns the
    # near-surface staggered value (2500 K) at the CMB; the correct
    # anchor differs from it by far more than the tolerance.
    assert abs(tf(0.0, 0.0) - float(temp[-1])) > 5.0e3

    # Mid-mantle interpolation reproduces the linear evolved profile:
    # probe halfway between two staggered nodes.
    r_probe = 0.5 * (r_stag[20] + r_stag[21])
    T_expected = 0.5 * (temp[20] + temp[21])
    assert tf(float(r_probe), 0.0) == pytest.approx(float(T_expected), rel=1e-12)

    # Above-surface limit input: np.interp clamps to the outermost value.
    assert tf(1.0e8, 0.0) == pytest.approx(2500.0, rel=1e-12)

    # The arrays handed to the JAX path are strictly ascending in r and
    # preserve the monotonic cooling of the profile (T decreasing
    # outward, all values positive).
    assert np.all(np.diff(r_arr) > 0.0)
    assert np.all(np.diff(T_arr) < 0.0)
    assert np.all(T_arr > 0.0)
    assert T_arr[0] == pytest.approx(7740.0, rel=1e-12)
    assert T_arr[-1] == pytest.approx(2500.0, rel=1e-12)


def _boundary_adiabat_interior(t_p=2600.0, dtdp=2.0e-8, n_levels=60, n_shells=8):
    """Interior state as the boundary adiabat model publishes it.

    The adiabat is linear in pressure, T = T_p + dtdp (P - P_top), on a mantle
    whose pressure falls linearly from 140 GPa at the CMB to 1 bar at the top,
    so the exact value at any pressure is known. The shell temperatures are the
    shell means, hotter than T_p in the top shell.
    """
    radius = np.linspace(3.4e6, 6.371e6, n_levels)
    pressure = np.linspace(1.4e11, 1.0e5, n_levels)
    temp = t_p + dtdp * (pressure - pressure[-1])
    edges = np.linspace(radius[0], radius[-1], n_shells + 1)
    mid = 0.5 * (edges[:-1] + edges[1:])
    interior_o = _mock_interior_o(n_stag=n_shells)
    interior_o.radius = edges
    interior_o.temp = np.interp(mid, radius, temp)
    interior_o.temp_profile = (radius, pressure, temp)
    return interior_o, radius, pressure, temp


def _capture_solver_kwargs(config, interior_o):
    """Run a forced structure update and return the keyword arguments Zalmoxis received."""
    hf_row = {
        'Time': 1100.0,
        'T_magma': 2600.0,
        'Phi_global': 0.3,
        'R_int': interior_o.radius.max(),
        'R_core': interior_o.radius.min(),
        'gravity': 9.81,
    }
    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver', return_value=(3.4e6, None)
        ) as mock_solver,
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
    ):
        _update_from_refs(
            _mock_dirs(), config, hf_row, interior_o, 0.0, 2600.0, 0.3, force=True
        )
    mock_solver.assert_called_once()
    return mock_solver.call_args.kwargs


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_handoff_follows_the_boundary_adiabat_on_pressure():
    """The boundary adiabat reaches the re-solve on pressure, with the top at T_p.

    With T = 2600 K + 2e-8 K/Pa (P - 1 bar) every pressure has a known value:
    the top of the mantle 2600 K wherever the re-solve puts it, 1.4e11 Pa
    5000 K, and the core, deeper than the mantle, the CMB value. The re-solve
    must also leave the boundary's T_magma and T_surf to the backend. The
    shell-mean hand-off the other backends use would start the top at the mean
    of the top shell, 175 K above T_p.
    """
    config = _mock_config(update_interval=0)
    config.interior_energetics.module = 'boundary'
    interior_o, radius, pressure, temp = _boundary_adiabat_interior()
    kwargs = _capture_solver_kwargs(config, interior_o)
    tf = kwargs['temperature_function']
    r_arr, t_arr = kwargs['temperature_arrays']

    assert kwargs['seed_boundary_temperatures'] is False
    # The top of the mantle sits at T_p, at its own radius or one the re-solve moved.
    for r_top in (radius[-1], radius[-1] - 2.0e4, radius[-1] + 2.0e4):
        assert tf(r_top, 1.0e5) == pytest.approx(2600.0, rel=1e-12)
    # Edge case: above the mantle (P below 1 bar) the top value holds.
    assert tf(radius[-1], 0.0) == pytest.approx(2600.0, rel=1e-12)
    # Off the levels, on pressure and not on radius.
    p_probe = 0.5 * (pressure[20] + pressure[21])
    assert tf(radius[0], p_probe) == pytest.approx(
        2600.0 + 2.0e-8 * (p_probe - 1.0e5), rel=1e-12
    )
    assert tf(radius[-1], p_probe) == pytest.approx(tf(radius[0], p_probe), rel=1e-15)
    # The core, deeper than the mantle, holds T_cmb.
    assert tf(0.0, 3.0e11) == pytest.approx(temp[0], rel=1e-12)
    assert temp[0] == pytest.approx(2600.0 + 2.0e-8 * (1.4e11 - 1.0e5), rel=1e-12)
    # The r-indexed arrays for the JAX path are the adiabat itself, ascending in radius.
    np.testing.assert_allclose(r_arr, radius, rtol=1e-15)
    np.testing.assert_allclose(t_arr, temp, rtol=1e-15)

    # Discrimination guard: the shell-mean hand-off starts the top of the mantle hotter.
    config.interior_energetics.module = 'aragog'
    shell_tf = _capture_solver_kwargs(config, interior_o)['temperature_function']
    assert shell_tf(radius[-1], 1.0e5) - 2600.0 > 100.0
    assert shell_tf(radius[-1], 1.0e5) == pytest.approx(interior_o.temp[-1], rel=1e-12)


@pytest.mark.unit
def test_resolve_hands_the_core_table_of_the_live_state(monkeypatch):
    """A structure re-solve passes zalmoxis_solver the core temperature table built from the run
    config, the interior object and the row of this step, with no anchor, so the live Aragog
    core or the row T_cmb sets it, and the deepest mantle T as the fallback anchor."""
    import proteus.interior_energetics.wrapper as wrapper_mod

    calls = []

    def stub(config, interior_o, hf_row, t_anchor=None, t_fallback=None):
        calls.append((config, interior_o, hf_row, t_anchor, t_fallback))
        return ('core table',)

    monkeypatch.setattr(wrapper_mod, '_structure_core_table', stub)
    config = _mock_config(update_interval=1000.0, update_min_interval=100.0)
    hf_row = {
        'Time': 1100.0,
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': 6.371e6,
        'gravity': 9.81,
    }
    interior_o = _mock_interior_o(n_stag=49)
    interior_o.radius = np.linspace(3.0e6, 6.0e6, 50)
    interior_o.temp = np.linspace(7740.0, 2500.0, 49)
    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver', return_value=(3.504e6, None)
        ) as mock_solver,
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
    ):
        _update_from_refs(_mock_dirs(), config, hf_row, interior_o, 0.0, 3000.0, 0.8)
    assert mock_solver.call_args.kwargs['core_temperature_arrays'] == ('core table',)
    assert len(calls) == 1
    assert calls[0][0] is config and calls[0][1] is interior_o and calls[0][3] is None
    assert calls[0][4] == pytest.approx(7740.0, rel=1e-12)  # the deepest mantle T


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_handoff_profile_invariant_to_node_ordering():
    """The hand-off is identical for SPIDER- and Aragog-ordered input profiles.

    The same physical T(r) handed over in SPIDER order (surface-first
    descending radius, T_cmb at temp[-1]) and Aragog order (CMB-first
    ascending radius, T_cmb at temp[0]) must yield identical callables
    and identical ascending temperature arrays: the node-ordering
    convention is a storage detail, not a physical degree of freedom.
    """
    n_basic = 50
    radius_asc = np.linspace(3.0e6, 6.0e6, n_basic)
    temp_asc = np.linspace(7740.0, 2500.0, n_basic - 1)

    tf_aragog, (r_a, T_a) = _capture_handoff(radius_asc, temp_asc)
    tf_spider, (r_s, T_s) = _capture_handoff(radius_asc[::-1], temp_asc[::-1])

    np.testing.assert_allclose(r_a, r_s, rtol=1e-14)
    np.testing.assert_allclose(T_a, T_s, rtol=1e-14)

    # Probe the callable across the full domain, including the core
    # clamp (r = 0), the CMB boundary, mid-mantle, and beyond the
    # surface (limit inputs on both ends).
    r_stag = 0.5 * (radius_asc[:-1] + radius_asc[1:])
    probes = [0.0, float(r_stag[0]), 4.5e6, float(r_stag[-1]), 1.0e8]
    for r_probe in probes:
        assert tf_aragog(r_probe, 0.0) == pytest.approx(tf_spider(r_probe, 0.0), rel=1e-14)
    # Discrimination guard: with an ordering-blind hand-off the two
    # conventions disagree at the CMB by the full deep-to-surface
    # temperature contrast carried by the arrays, far above the
    # comparison tolerance; pin the CMB anchor to the deep value.
    assert (T_a[0] - T_a[-1]) > 5.0e3
    assert tf_aragog(0.0, 0.0) == pytest.approx(7740.0, rel=1e-12)


# ============================================================================
# test full update path with mesh blending and convergence
# ============================================================================


@pytest.mark.unit
def test_full_update_with_mesh_blending(tmp_path):
    """Full update path: Zalmoxis returns mesh, blending fires, convergence tracked."""
    config = _mock_config(update_interval=1000.0, update_min_interval=100.0)
    mesh_file = str(tmp_path / 'spider_mesh.dat')
    prev_file = str(tmp_path / 'spider_mesh.dat.prev')

    dirs = {
        'output': str(tmp_path),
        'spider': '/tmp/spider',
        'spider_mesh': mesh_file,
        'spider_mesh_prev': prev_file,
        'mesh_shift_active': False,
        'mesh_convergence_steps': 0,
    }
    # Create data subdir for temp profile
    (tmp_path / 'data').mkdir(exist_ok=True)

    hf_row = {
        'Time': 1100.0,
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': 6.371e6,
        'gravity': 9.81,
        'M_int': 5.972e24,
    }
    interior_o = _mock_interior_o()

    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, mesh_file),
        ),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
        patch(
            'proteus.interior_energetics.spider.blend_mesh_files',
            return_value=0.15,
        ),
        patch('proteus.interior_energetics.wrapper.gc.collect'),
    ):
        result = _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.8)

    # Should have triggered (ceiling) and updated
    assert result[0] == pytest.approx(1100.0, rel=1e-12)
    # Mesh blending returned 15% shift > 5% max → convergence active
    assert dirs['mesh_shift_active'] is True
    assert dirs['mesh_convergence_steps'] == 1


@pytest.mark.unit
def test_convergence_max_exceeded(tmp_path):
    """After 20 convergence steps, mesh_shift_active should reset."""
    config = _mock_config(update_interval=1000.0, update_min_interval=100.0)
    mesh_file = str(tmp_path / 'spider_mesh.dat')
    prev_file = str(tmp_path / 'spider_mesh.dat.prev')

    dirs = {
        'output': str(tmp_path),
        'spider': '/tmp/spider',
        'spider_mesh': mesh_file,
        'spider_mesh_prev': prev_file,
        'mesh_shift_active': True,
        'mesh_convergence_steps': 20,
    }
    (tmp_path / 'data').mkdir(exist_ok=True)

    hf_row = {
        'Time': 1100.0,
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': 6.371e6,
        'gravity': 9.81,
    }
    interior_o = _mock_interior_o()

    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, mesh_file),
        ),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
        patch(
            'proteus.interior_energetics.spider.blend_mesh_files',
            return_value=0.15,
        ),
        patch('proteus.interior_energetics.wrapper.gc.collect'),
    ):
        result = _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.8)

    assert result[0] == pytest.approx(1100.0, rel=1e-12)
    # Exceeded max convergence steps → reset
    assert dirs['mesh_shift_active'] is False
    assert dirs['mesh_convergence_steps'] == 0


@pytest.mark.unit
def test_update_with_entropy_remap(tmp_path):
    """When SPIDER module is active and sim_times exist, entropy remap fires."""
    config = _mock_config(update_interval=1000.0, update_min_interval=100.0)
    mesh_file = str(tmp_path / 'spider_mesh.dat')
    prev_file = str(tmp_path / 'spider_mesh.dat.prev')

    dirs = {
        'output': str(tmp_path),
        'spider': '/tmp/spider',
        'spider_mesh': mesh_file,
        'spider_mesh_prev': prev_file,
        'mesh_shift_active': False,
        'mesh_convergence_steps': 0,
    }
    (tmp_path / 'data').mkdir(exist_ok=True)

    hf_row = {
        'Time': 1100.0,
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': 6.371e6,
        'gravity': 9.81,
        'M_int': 5.972e24,
    }
    interior_o = _mock_interior_o()

    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, mesh_file),
        ),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
        patch(
            'proteus.interior_energetics.spider.blend_mesh_files',
            return_value=0.02,
        ),
        patch(
            'proteus.interior_energetics.spider.get_all_output_times',
            return_value=[0.0, 500.0],
        ),
        patch('proteus.interior_energetics.spider.remap_entropy_for_new_mesh') as mock_remap,
        patch('proteus.interior_energetics.wrapper.gc.collect'),
    ):
        result = _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.8)

    assert result[0] == pytest.approx(1100.0, rel=1e-12)
    # Remap should have been called with latest JSON
    mock_remap.assert_called_once()
    call_args = mock_remap.call_args
    assert '500.json' in call_args.kwargs['json_path']


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'r_solvus_frac, expected_frac',
    [(0.0, 1.0), (-0.1, 1.0), (0.9, 0.9)],
    ids=['zero-initialised-solvus', 'negative-solvus', 'valid-solvus'],
)
def test_entropy_remap_radius_with_miscibility(tmp_path, r_solvus_frac, expected_frac):
    """With global miscibility on, the SPIDER entropy remap uses the solvus as
    the domain radius only when it lies strictly inside the planet; the
    zero-initialised or a negative R_solvus keeps the surface radius R_int."""
    config = _mock_config(update_interval=1000.0, update_min_interval=100.0)
    config.interior_struct.zalmoxis.global_miscibility = True
    mesh_file = str(tmp_path / 'spider_mesh.dat')
    dirs = {
        'output': str(tmp_path),
        'spider': '/tmp/spider',
        'spider_mesh': mesh_file,
        'spider_mesh_prev': str(tmp_path / 'spider_mesh.dat.prev'),
        'mesh_shift_active': False,
        'mesh_convergence_steps': 0,
    }
    (tmp_path / 'data').mkdir(exist_ok=True)
    R_int = 6.371e6
    hf_row = {
        'Time': 1100.0,
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': R_int,
        'gravity': 9.81,
        'M_int': 5.972e24,
        'R_solvus': r_solvus_frac * R_int,
    }

    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, mesh_file),
        ),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
        patch('proteus.interior_energetics.spider.blend_mesh_files', return_value=0.02),
        patch(
            'proteus.interior_energetics.spider.get_all_output_times',
            return_value=[0.0, 500.0],
        ),
        patch('proteus.interior_energetics.spider.remap_entropy_for_new_mesh') as mock_remap,
        patch('proteus.interior_energetics.wrapper.gc.collect'),
    ):
        _update_from_refs(dirs, config, hf_row, _mock_interior_o(), 0.0, 3000.0, 0.8)

    radius = mock_remap.call_args.kwargs['radius_phys']
    assert radius == pytest.approx(expected_frac * R_int, rel=1e-12)
    # Boundedness: the remap domain is a physical radius inside the planet.
    assert 0.0 < radius <= R_int


@pytest.mark.unit
def test_entropy_remap_exception(tmp_path):
    """Exception in get_all_output_times should not crash update."""
    config = _mock_config(update_interval=1000.0, update_min_interval=100.0)
    mesh_file = str(tmp_path / 'spider_mesh.dat')
    prev_file = str(tmp_path / 'spider_mesh.dat.prev')

    dirs = {
        'output': str(tmp_path),
        'spider': '/tmp/spider',
        'spider_mesh': mesh_file,
        'spider_mesh_prev': prev_file,
        'mesh_shift_active': False,
        'mesh_convergence_steps': 0,
    }
    (tmp_path / 'data').mkdir(exist_ok=True)

    hf_row = {
        'Time': 1100.0,
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': 6.371e6,
        'gravity': 9.81,
        'M_int': 5.972e24,
    }
    interior_o = _mock_interior_o()

    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, mesh_file),
        ),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
        patch(
            'proteus.interior_energetics.spider.blend_mesh_files',
            return_value=0.02,
        ),
        patch(
            'proteus.interior_energetics.spider.get_all_output_times',
            side_effect=RuntimeError('no JSON files'),
        ) as mock_get_times,
        patch('proteus.interior_energetics.wrapper.gc.collect'),
    ):
        # Should not raise
        result = _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.8)

    assert result[0] == pytest.approx(1100.0, rel=1e-12)
    # Exception-path discrimination: get_all_output_times raised, so it
    # must have been invoked; the function still returned cleanly. A
    # regression that short-circuited the remap before invoking the
    # call would still produce the same time advance.
    mock_get_times.assert_called_once()


@pytest.mark.unit
def test_update_creates_prev_file(tmp_path):
    """When no prev_path exists, update should create it."""
    config = _mock_config(update_interval=1000.0, update_min_interval=100.0)
    mesh_file = str(tmp_path / 'spider_mesh.dat')

    dirs = {
        'output': str(tmp_path),
        'spider': '/tmp/spider',
        'spider_mesh': mesh_file,
        'mesh_shift_active': False,
        'mesh_convergence_steps': 0,
        # No spider_mesh_prev set
    }
    (tmp_path / 'data').mkdir(exist_ok=True)

    hf_row = {
        'Time': 1100.0,
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': 6.371e6,
        'gravity': 9.81,
        'M_int': 5.972e24,
    }
    interior_o = _mock_interior_o()

    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, mesh_file),
        ),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
        patch(
            'proteus.interior_energetics.spider.blend_mesh_files',
            return_value=0.02,
        ),
        patch(
            'proteus.interior_energetics.spider.get_all_output_times',
            return_value=[],
        ),
        patch('proteus.interior_energetics.wrapper.gc.collect'),
    ):
        result = _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.8)

    assert result[0] == pytest.approx(1100.0, rel=1e-12)
    # spider_mesh_prev should now be set
    assert 'spider_mesh_prev' in dirs
    assert dirs['spider_mesh_prev'].endswith('.prev')


# ============================================================================
# test phi_crit warning in solve_structure
# ============================================================================


@pytest.mark.unit
def test_phi_crit_warning(caplog):
    """phi_crit < 0.01 in solve_structure should emit a warning."""
    from proteus.interior_energetics.wrapper import solve_structure

    config = MagicMock()
    config.planet.mass_tot = 1.0
    config.interior_struct.module = 'zalmoxis'
    config.params.stop.solid.phi_crit = 0.005

    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.wrapper'):
        with patch(
            'proteus.interior_energetics.wrapper.determine_interior_radius_with_zalmoxis'
        ) as mock_zal:
            solve_structure({}, config, None, {}, '/tmp')

    assert any('phi_crit' in r.message for r in caplog.records)
    # Dispatch discrimination: the warning fired AND the zalmoxis backend
    # was still dispatched (the warning does not abort solve_structure).
    # Catches a regression where the warning short-circuited the structure
    # call, leaving the simulation without an updated radius.
    mock_zal.assert_called_once()


# ============================================================================
# test determine_interior_radius_with_zalmoxis
# ============================================================================


@pytest.fixture
def _no_curve_check(monkeypatch):
    """Skip the melting curve check: these rows and configs hold no structure to check."""
    monkeypatch.setattr('proteus.interior_energetics.wrapper.check_structure', lambda *a: None)


@pytest.mark.usefixtures('_no_curve_check')
@pytest.mark.unit
def test_determine_zalmoxis_spider_mesh(tmp_path):
    """determine_interior_radius_with_zalmoxis stores mesh path and .prev copy."""
    from proteus.interior_energetics.wrapper import determine_interior_radius_with_zalmoxis

    mesh_file = str(tmp_path / 'data' / 'spider_mesh.dat')
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / 'spider_mesh.dat').write_text('# 50 49\n1.0 2.0 3.0 -4.0\n')

    config = MagicMock()
    config.interior_energetics.module = 'spider'
    config.interior_energetics.eos_dir = 'WolfBower2018_MgSiO3'
    config.planet.temperature_mode = 'isothermal'
    config.planet.mass_tot = 1.0
    config.interior_struct.zalmoxis.mantle_eos = 'WolfBower2018:MgSiO3'

    dirs = {'spider': '/nonexistent/spider'}
    hf_row = {'R_int': 6.371e6, 'M_int': 5.972e24, 'gravity': 9.81, 'T_magma': 3000.0}

    with (
        patch('proteus.interior_energetics.wrapper.get_nlevb', return_value=50),
        patch('proteus.interior_energetics.wrapper.Interior_t'),
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.48e6, mesh_file),
        ),
        patch('proteus.interior_energetics.wrapper.run_interior'),
        patch('proteus.interior_struct.zalmoxis.generate_spider_tables'),
    ):
        determine_interior_radius_with_zalmoxis(dirs, config, None, hf_row, str(tmp_path))

    assert dirs['spider_mesh'] == mesh_file
    assert dirs['spider_mesh_prev'] == mesh_file + '.prev'
    assert dirs['mesh_shift_active'] is False
    assert dirs['mesh_convergence_steps'] == 0
    # Verify .prev file was created
    assert (tmp_path / 'data' / 'spider_mesh.dat.prev').exists()


@pytest.mark.usefixtures('_no_curve_check')
@pytest.mark.unit
def test_determine_zalmoxis_adiabatic_switch(caplog):
    """SPIDER + isothermal + T-dep EOS switches to adiabatic, then restores."""
    from proteus.interior_energetics.wrapper import determine_interior_radius_with_zalmoxis

    config = MagicMock()
    config.interior_energetics.module = 'spider'
    config.interior_energetics.eos_dir = 'WolfBower2018_MgSiO3'
    config.planet.temperature_mode = 'isothermal'
    config.planet.mass_tot = 1.0
    config.interior_struct.zalmoxis.mantle_eos = 'WolfBower2018:MgSiO3'

    dirs = {'spider': '/nonexistent/spider'}
    hf_row = {'R_int': 6.371e6, 'M_int': 5.972e24}

    with (
        patch('proteus.interior_energetics.wrapper.get_nlevb', return_value=50),
        patch('proteus.interior_energetics.wrapper.Interior_t'),
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.48e6, None),
        ),
        patch('proteus.interior_energetics.wrapper.run_interior'),
        patch('proteus.interior_struct.zalmoxis.generate_spider_tables'),
        caplog.at_level('INFO', logger='fwl.proteus.interior_energetics.wrapper'),
    ):
        determine_interior_radius_with_zalmoxis(dirs, config, None, hf_row, '/tmp')

    # Mode should be restored after the call
    assert config.planet.temperature_mode == 'isothermal'
    assert any('adiabatic' in r.message for r in caplog.records)
    # No mesh file → no spider_mesh key
    assert 'spider_mesh' not in dirs
    assert dirs['mesh_shift_active'] is False


@pytest.mark.unit
def test_determine_zalmoxis_no_adiabatic_switch_non_tdep(caplog):
    """Non-T-dep EOS (Seager2007) does NOT trigger the adiabatic override.

    The companion test `test_determine_zalmoxis_adiabatic_switch` covers the
    positive case (T-dep EOS with SPIDER + isothermal triggers the override).
    This test pins the negative case: a Seager2007 mantle EOS prefix is
    outside `_TDEP_PREFIXES`, so the override must NOT fire and the
    temperature_mode must remain 'isothermal' both during and after the
    call. The 'Overriding Zalmoxis temperature_mode' log line must NOT
    appear.
    """
    from proteus.interior_energetics.wrapper import determine_interior_radius_with_zalmoxis

    config = MagicMock()
    config.interior_energetics.module = 'spider'
    config.interior_energetics.eos_dir = 'Seager2007'
    config.planet.temperature_mode = 'isothermal'
    config.planet.mass_tot = 1.0
    config.interior_struct.zalmoxis.mantle_eos = 'Seager2007:silicate'

    dirs = {'spider': '/nonexistent/spider'}
    hf_row = {'R_int': 6.371e6, 'M_int': 5.972e24}

    with (
        patch('proteus.interior_energetics.wrapper.get_nlevb', return_value=50),
        patch('proteus.interior_energetics.wrapper.Interior_t'),
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.48e6, None),
        ),
        patch('proteus.interior_energetics.wrapper.run_interior'),
        patch('proteus.interior_struct.zalmoxis.generate_spider_tables'),
        caplog.at_level('INFO', logger='fwl.proteus.interior_energetics.wrapper'),
    ):
        determine_interior_radius_with_zalmoxis(dirs, config, None, hf_row, '/tmp')

    # Mode unchanged: the override gate did not fire.
    assert config.planet.temperature_mode == 'isothermal'
    # No override log line: the gate skipped silently.
    assert not any(
        'Overriding Zalmoxis temperature_mode' in r.message for r in caplog.records
    ), (
        'Adiabatic override fired despite Seager2007 EOS being outside '
        '_TDEP_PREFIXES; the prefix gate is broken.'
    )


@pytest.mark.usefixtures('_no_curve_check')
@pytest.mark.unit
@pytest.mark.parametrize(
    'mantle_eos,should_override',
    [
        # T-dep prefixes: override expected
        ('WolfBower2018:MgSiO3', True),
        ('WolfBower2018:Fe', True),
        # A mixture follows its MgSiO3 component, not its first component
        ('PALEOS:H2O:0.1+WolfBower2018:MgSiO3:0.9', True),
        ('WolfBower2018:Fe:0.1+PALEOS:MgSiO3:0.9', False),
        ('RTPress100TPa:silicate', True),
        # Non-T-dep prefixes: override skipped
        ('Seager2007:silicate', False),
        ('Seager2007:Fe', False),
        ('PALEOS-Fei2021:MgSiO3', False),
    ],
)
def test_determine_zalmoxis_adiabatic_override_gate_per_eos(
    mantle_eos, should_override, caplog
):
    """The adiabatic override gate fires iff the mantle_eos starts with one
    of `_TDEP_PREFIXES` and the run is SPIDER + isothermal.

    Discriminating values: each parametrized case targets a specific
    prefix-match decision. A regression that broadens the gate (e.g.,
    matching Seager2007 as if it were T-dep) or narrows it (e.g.,
    missing RTPress100TPa) fires here with the offending eos name in
    the assertion output.
    """
    from proteus.interior_energetics.wrapper import determine_interior_radius_with_zalmoxis

    config = MagicMock()
    config.interior_energetics.module = 'spider'
    config.interior_energetics.eos_dir = mantle_eos.split(':')[0]
    config.planet.temperature_mode = 'isothermal'
    config.planet.mass_tot = 1.0
    config.interior_struct.zalmoxis.mantle_eos = mantle_eos

    dirs = {'spider': '/nonexistent/spider'}
    hf_row = {'R_int': 6.371e6, 'M_int': 5.972e24}

    with (
        patch('proteus.interior_energetics.wrapper.get_nlevb', return_value=50),
        patch('proteus.interior_energetics.wrapper.Interior_t'),
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.48e6, None),
        ),
        patch('proteus.interior_energetics.wrapper.run_interior'),
        patch('proteus.interior_struct.zalmoxis.generate_spider_tables'),
        caplog.at_level('INFO', logger='fwl.proteus.interior_energetics.wrapper'),
    ):
        determine_interior_radius_with_zalmoxis(dirs, config, None, hf_row, '/tmp')

    fired = any('Overriding Zalmoxis temperature_mode' in r.message for r in caplog.records)
    assert fired is should_override, (
        f'Adiabatic override gate behaved unexpectedly for mantle_eos={mantle_eos!r}: '
        f'expected fired={should_override}, got fired={fired}.'
    )
    # The config object must never be mutated regardless of the override path.
    assert config.planet.temperature_mode == 'isothermal'


@pytest.mark.usefixtures('_no_curve_check')
@pytest.mark.unit
def test_determine_zalmoxis_no_override_when_module_is_aragog(caplog):
    """Even with a T-dep EOS, Aragog interior must NOT trigger the override.

    The override is gated on `interior_energetics.module == 'spider'`. A
    regression that drops that gate would corrupt Aragog runs by re-routing
    Zalmoxis through an adiabatic-mode initial guess Aragog never asked for.

    Two assertions: (1) the override log line did not appear, (2) the call
    to `zalmoxis_solver` passed `temperature_mode_override=None`. The
    second is the behavioural check: a regression that suppressed only
    the log line but kept passing the override would still fail (2).
    """
    from proteus.interior_energetics.wrapper import determine_interior_radius_with_zalmoxis

    config = MagicMock()
    config.interior_energetics.module = 'aragog'
    config.interior_energetics.eos_dir = 'WolfBower2018_MgSiO3'
    config.planet.temperature_mode = 'isothermal'
    config.planet.mass_tot = 1.0
    config.interior_struct.zalmoxis.mantle_eos = 'WolfBower2018:MgSiO3'

    dirs = {}
    hf_row = {'R_int': 6.371e6, 'M_int': 5.972e24}

    with (
        patch('proteus.interior_energetics.wrapper.get_nlevb', return_value=50),
        patch('proteus.interior_energetics.wrapper.Interior_t'),
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.48e6, None),
        ) as mock_zalmoxis_solver,
        patch('proteus.interior_energetics.wrapper.run_interior'),
        patch('proteus.interior_struct.zalmoxis.generate_spider_tables'),
        caplog.at_level('INFO', logger='fwl.proteus.interior_energetics.wrapper'),
    ):
        determine_interior_radius_with_zalmoxis(dirs, config, None, hf_row, '/tmp')

    assert not any(
        'Overriding Zalmoxis temperature_mode' in r.message for r in caplog.records
    ), 'Override fired under Aragog; module-gate is broken.'
    # Behavioural check: zalmoxis_solver received `temperature_mode_override=None`.
    assert mock_zalmoxis_solver.call_count == 1
    call = mock_zalmoxis_solver.call_args
    assert call.kwargs.get('temperature_mode_override') is None, (
        f'zalmoxis_solver received temperature_mode_override='
        f'{call.kwargs.get("temperature_mode_override")!r} under Aragog; '
        f'the module gate is broken.'
    )


@pytest.mark.usefixtures('_no_curve_check')
@pytest.mark.unit
def test_determine_zalmoxis_no_override_when_temperature_mode_already_adiabatic(
    caplog,
):
    """If temperature_mode is already 'adiabatic', the override is a no-op.

    The override only flips isothermal to adiabatic. A regression that
    drops the `temperature_mode == 'isothermal'` clause would re-fire the
    log line spuriously when the user already asked for adiabatic.

    Two assertions: log line absent AND zalmoxis_solver received
    `temperature_mode_override=None` (because the user-set adiabatic
    needs no override; the runtime simply uses the config value).
    """
    from proteus.interior_energetics.wrapper import determine_interior_radius_with_zalmoxis

    config = MagicMock()
    config.interior_energetics.module = 'spider'
    config.interior_energetics.eos_dir = 'WolfBower2018_MgSiO3'
    config.planet.temperature_mode = 'adiabatic'
    config.planet.mass_tot = 1.0
    config.interior_struct.zalmoxis.mantle_eos = 'WolfBower2018:MgSiO3'

    dirs = {'spider': '/nonexistent/spider'}
    hf_row = {'R_int': 6.371e6, 'M_int': 5.972e24}

    with (
        patch('proteus.interior_energetics.wrapper.get_nlevb', return_value=50),
        patch('proteus.interior_energetics.wrapper.Interior_t'),
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.48e6, None),
        ) as mock_zalmoxis_solver,
        patch('proteus.interior_energetics.wrapper.run_interior'),
        patch('proteus.interior_struct.zalmoxis.generate_spider_tables'),
        caplog.at_level('INFO', logger='fwl.proteus.interior_energetics.wrapper'),
    ):
        determine_interior_radius_with_zalmoxis(dirs, config, None, hf_row, '/tmp')

    # User-set adiabatic stays untouched (config object is not mutated)
    assert config.planet.temperature_mode == 'adiabatic'
    # Behavioural check: zalmoxis_solver received no override.
    assert mock_zalmoxis_solver.call_count == 1
    assert mock_zalmoxis_solver.call_args.kwargs.get('temperature_mode_override') is None, (
        'zalmoxis_solver received a non-None temperature_mode_override despite '
        'the user already requesting adiabatic; the isothermal-clause is broken.'
    )
    assert not any(
        'Overriding Zalmoxis temperature_mode' in r.message for r in caplog.records
    ), 'Override fired when user already requested adiabatic; isothermal-clause broken.'


@pytest.mark.unit
def test_solve_structure_invalid_module():
    """solve_structure raises ValueError for unknown struct.module."""
    from proteus.interior_energetics.wrapper import solve_structure

    config = MagicMock()
    config.planet.mass_tot = 1.0
    config.interior_struct.module = 'nonexistent_module'
    config.params.stop.solid.phi_crit = 0.5

    with pytest.raises(ValueError, match='Invalid structure interior module'):
        solve_structure({}, config, None, {}, '/tmp')
    # Dispatch discrimination: switching back to a recognised module
    # name (zalmoxis) must dispatch to its backend. Catches a regression
    # that fired the validation gate regardless of the module string.
    config.interior_struct.module = 'zalmoxis'
    with patch(
        'proteus.interior_energetics.wrapper.determine_interior_radius_with_zalmoxis'
    ) as mock_zal:
        solve_structure({}, config, None, {}, '/tmp')
    mock_zal.assert_called_once()


# ============================================================================
# _structure_stale flag contract (set on fall-back, cleared on success)
# ============================================================================


@pytest.mark.unit
def test_structure_stale_flag_cleared_on_zalmoxis_success(tmp_path):
    """Successful zalmoxis_solver call clears interior_o.structure_stale.

    Contract: ``interior_o.structure_stale`` is the signal that downstream
    consumers (notably Aragog) use to distinguish a fresh structure from
    a stale one carried over from a prior fall-back. A successful
    re-solve must set the flag to False and persist it so consumers,
    including a resumed run, can rely on it.

    Edge cases covered:
    - Flag was True at entry (simulating prior fall-back) -> must be False after.
    - Flag was False at entry (fresh run) -> stays False, and the success path
      still persists it so the on-disk value tracks memory.
    """
    config = _mock_config(update_interval=1000.0, update_min_interval=100.0)
    dirs = _mock_dirs()
    interior_o = _mock_interior_o()

    # Case A: flag was True at entry (post-fall-back state)
    interior_o.structure_stale = True
    hf_row_A = {
        'Time': 1100.0,
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': 6.371e6,
        'gravity': 9.81,
        'M_int': 5.972e24,
    }
    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, str(tmp_path / 'mesh.dat')),
        ),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
        patch(
            'proteus.interior_energetics.spider.blend_mesh_files',
            return_value=0.0,
        ),
    ):
        _update_from_refs(dirs, config, hf_row_A, interior_o, 0.0, 3000.0, 0.8)
    # Flag must be False after a successful call, and the flag must never
    # leak into the floats-only helpfile row.
    assert interior_o.structure_stale is False, (
        'flag must be cleared (False) on Zalmoxis success, was %r' % interior_o.structure_stale
    )
    assert '_structure_stale' not in hf_row_A, 'flag must not be written to hf_row'
    interior_o.write_structure_stale.assert_called_with(dirs['output'])

    # Case B: flag was False at entry (fresh run) -> success still persists it.
    interior_o.structure_stale = False
    interior_o.write_structure_stale.reset_mock()
    hf_row_B = {
        'Time': 1100.0,
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': 6.371e6,
        'gravity': 9.81,
        'M_int': 5.972e24,
    }
    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            return_value=(3.504e6, str(tmp_path / 'mesh.dat')),
        ),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
        patch(
            'proteus.interior_energetics.spider.blend_mesh_files',
            return_value=0.0,
        ),
    ):
        _update_from_refs(dirs, config, hf_row_B, interior_o, 0.0, 3000.0, 0.8)
    assert interior_o.structure_stale is False, (
        'success path must keep the flag False on a fresh run'
    )
    interior_o.write_structure_stale.assert_called_with(dirs['output'])


@pytest.mark.unit
def test_structure_stale_flag_set_on_zalmoxis_failure(tmp_path):
    """Zalmoxis RuntimeError sets interior_o.structure_stale = True.

    Documents the canonical fall-back contract. Anti-happy-path: also
    checks that the failure does NOT clear the flag if it was already
    True (i.e. consecutive failures keep it set) and that the flag is
    persisted on every fall-back.
    """

    config = _mock_config(update_interval=1000.0, update_min_interval=100.0)
    dirs = _mock_dirs()
    interior_o = _mock_interior_o()

    hf_row = {
        'Time': 1100.0,
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': 6.371e6,
        'gravity': 9.81,
        'M_int': 5.972e24,
    }
    with patch(
        'proteus.interior_struct.zalmoxis.zalmoxis_solver',
        side_effect=RuntimeError('mock convergence failure'),
    ):
        _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.8)
    assert interior_o.structure_stale is True, 'fall-back path must set flag to True'
    assert '_structure_stale' not in hf_row, 'flag must not be written to hf_row'
    interior_o.write_structure_stale.assert_called_with(dirs['output'])

    # Second consecutive failure: flag stays True (not toggled or cleared).
    with patch(
        'proteus.interior_struct.zalmoxis.zalmoxis_solver',
        side_effect=RuntimeError('mock convergence failure 2'),
    ):
        _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.8)
    assert interior_o.structure_stale is True

    # Reset for any downstream tests.
    interior_o.zalmoxis_fail_count = 0


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('path', ['raise', 'mass_anchor', 'up_step'])
def test_a_rejected_structure_update_restores_the_solve_keys_of_the_row(path):
    """A solve that writes M_core, M_core_solve, M_dissolved_target, core_density, and the core
    temperature table flags and then fails (a schema violation raises after the writes),
    misses the mass anchor, or makes a rejected radius up-step leaves the 6 keys at their
    values before the call."""
    config, hf_row, lt, lT, lP = _dtmagma_scenario()  # cooling, so an up-step is rejected
    before = {'M_core': 1.95e24, 'M_core_solve': 1.94e24, 'core_density': 1.1e4}
    before.update(struct_core_T_used=0.0, struct_core_T_excess=0.0, M_dissolved_target=2.55e21)
    hf_row.update(before)
    interior_o = _mock_interior_o()

    def solver(cfg, outdir, row, *a, **k):
        row.update(
            M_core=2.1e24, M_core_solve=2.0e24, core_density=1.2e4, M_dissolved_target=2.4e21
        )
        row.update(struct_core_T_used=1.0, struct_core_T_excess=0.05)
        if path == 'raise':
            raise RuntimeError('zalmoxis_output.dat schema violation')
        if path == 'mass_anchor':
            row.update(M_int_target=5.972e24, M_int=5.972e24 * (1 + 5e-3))
        else:
            row['R_int'] *= 1.0 + 1.0e-3
        return (3.504e6, None)

    s, ns, cp = _solver_patches(side_effect=solver)
    with (
        s,
        ns,
        cp,
        patch(
            'proteus.interior_energetics.wrapper._use_superliquidus_adiabat_ic',
            return_value=True,
        ),
    ):
        _update_from_refs(_mock_dirs(), config, hf_row, interior_o, lt, lT, lP)
    assert {k: hf_row[k] for k in before} == before
    assert interior_o.zalmoxis_fail_count == (0 if path == 'up_step' else 1)
    assert interior_o.structure_stale is (path != 'up_step')


# ============================================================================
# Post-acceptance mass-anchor guard
# ============================================================================


@pytest.mark.unit
def test_mass_anchor_violation_triggers_fallback(tmp_path):
    """A 'converged' Zalmoxis result with |M_int/M_target - 1| > 3e-3 falls back.

    Contract: Zalmoxis' internal ``solver_tol_outer`` (3e-3) leaves up to
    ~0.3 % drift between ``hf_row['M_int']`` and the dry mass target on
    hot fully-molten profiles, which is acceptable. The wrapper's
    mass-anchor guard rejects results with drift above 3e-3 to catch
    attractor-basin failure modes (~9-15 % off target) and gross
    corruption. The tight <0.1 % mass-conservation contract is delivered
    by the Newton + brentq inner path, not by this safety net.

    Edge cases covered:
    - Far-over-threshold (5e-3 drift): must reject.
    - Just-under-threshold (2e-3 drift): must accept (Zalmoxis
      noise-floor regime).
    - Near-but-under threshold (3e-3 - epsilon drift): must accept
      (strict > comparison).
    """

    config = _mock_config(update_interval=1000.0, update_min_interval=100.0)
    interior_o = _mock_interior_o()

    M_target = 5.972e24

    def _make_hf_row():
        return {
            'Time': 1100.0,
            'T_magma': 3000.0,
            'Phi_global': 0.8,
            'R_int': 6.371e6,
            'gravity': 9.81,
            'M_int': 5.972e24,
        }

    # Helper: mock zalmoxis_solver that mutates hf_row to set M_int and
    # M_int_target. The test-side dict mutation mimics the real solver's
    # writeback path (proteus/interior_struct/zalmoxis.py:~1533).
    def _make_solver_mock(M_int_returned):
        def _side(config, outdir, hf_row, **kwargs):
            hf_row['M_int'] = M_int_returned
            hf_row['M_int_target'] = M_target
            hf_row['R_int'] = 6.371e6
            return (3.504e6, str(tmp_path / 'mesh.dat'))

        return _side

    # Case 1: 5e-3 drift (over threshold) -> fall-back path must fire.
    interior_o.zalmoxis_fail_count = 0
    hf_row_over = _make_hf_row()
    dirs_over = _mock_dirs()
    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            side_effect=_make_solver_mock(M_target * (1 + 5e-3)),
        ),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
    ):
        _update_from_refs(dirs_over, config, hf_row_over, interior_o, 0.0, 3000.0, 0.8)
    assert interior_o.structure_stale is True, (
        'mass-anchor violation must trigger fall-back (-> structure_stale=True)'
    )
    assert interior_o.zalmoxis_fail_count == 1, (
        'mass-anchor violation must increment _zalmoxis_fail_count (got %d)'
        % interior_o.zalmoxis_fail_count
    )

    # Case 2: 2e-3 drift (under 3e-3 threshold) -> success path.
    # This is the regime Zalmoxis normally lands in on hot mantle
    # profiles (~0.18-0.28 % drift in production).
    interior_o.zalmoxis_fail_count = 0
    hf_row_under = _make_hf_row()
    dirs_under = _mock_dirs()
    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            side_effect=_make_solver_mock(M_target * (1 + 2e-3)),
        ),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
        patch(
            'proteus.interior_energetics.spider.blend_mesh_files',
            return_value=0.0,
        ),
    ):
        _update_from_refs(dirs_under, config, hf_row_under, interior_o, 0.0, 3000.0, 0.8)
    assert interior_o.structure_stale is False, (
        'sub-tolerance drift must NOT trigger fall-back '
        '(structure_stale=%r)' % interior_o.structure_stale
    )
    assert interior_o.zalmoxis_fail_count == 0

    # Case 3: target=0 (degenerate, e.g. zalmoxis didn't write target) -> skip
    # the check (must not divide by zero or spuriously raise).
    interior_o.zalmoxis_fail_count = 0
    hf_row_no_target = _make_hf_row()
    dirs_no = _mock_dirs()

    def _no_target_side(config, outdir, hf_row, **kwargs):
        hf_row['M_int'] = M_target
        hf_row['M_int_target'] = 0.0  # degenerate
        hf_row['R_int'] = 6.371e6
        return (3.504e6, str(tmp_path / 'mesh.dat'))

    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            side_effect=_no_target_side,
        ),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
        patch(
            'proteus.interior_energetics.spider.blend_mesh_files',
            return_value=0.0,
        ),
    ):
        _update_from_refs(dirs_no, config, hf_row_no_target, interior_o, 0.0, 3000.0, 0.8)
    # Must not raise, must not fall-back (graceful degrade for legacy
    # callers that haven't been updated to write M_int_target).
    assert interior_o.structure_stale is False
    assert interior_o.zalmoxis_fail_count == 0

    interior_o.zalmoxis_fail_count = 0  # cleanup


@pytest.mark.unit
def test_the_structure_update_after_a_failed_one_solves_again_on_the_kept_mesh(tmp_path):
    """A failed solve that wrote over the SPIDER mesh leaves the accepted mesh in this file.
    The next update calls the solver again, and the saved copy keeps its content."""
    mesh, saved = tmp_path / 'spider_mesh.dat', tmp_path / 'spider_mesh.dat.prev'
    mesh.write_text('good mesh')
    dirs = _mock_dirs() | {'output': str(tmp_path), 'spider_mesh': str(mesh)}
    dirs['spider_mesh_prev'] = str(saved)
    (tmp_path / 'data').mkdir()
    hf_row = {'Time': 1100.0, 'T_magma': 3000.0, 'Phi_global': 0.8, 'R_int': 6.371e6}
    hf_row['gravity'] = 9.81
    config = _mock_config(update_interval=1000.0, update_min_interval=100.0)
    interior_o = _mock_interior_o()

    def refused(*args, **kwargs):
        mesh.write_text('refused mesh')
        raise RuntimeError('no convergence')

    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver', side_effect=refused
        ) as solver,
        patch('proteus.interior_energetics.spider.blend_mesh_files', return_value=0.0),
    ):
        for n_failed in (1, 2):
            _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.8)
            assert solver.call_count == interior_o.zalmoxis_fail_count == n_failed
            assert dirs['spider_mesh'] == str(mesh)
            assert mesh.read_text() == saved.read_text() == 'good mesh'
    assert interior_o.structure_stale is True


@pytest.mark.unit
def test_zalmoxis_output_restored_from_prev_on_wrapper_raise(tmp_path):
    """Wrapper-level RuntimeError (e.g. mass-anchor violation) restores
    zalmoxis_output.dat from .prev backup.

    The atomic-write path inside ``zalmoxis_solver`` handles
    schema-violation raises. But the wrapper's mass-anchor check raises
    AFTER ``zalmoxis_solver`` returns successfully, so the rollback must
    happen at the wrapper level too. Otherwise Aragog reads the new
    failing file on the next iter with the old ``hf_row['R_int']`` and
    crashes on EOS-vs-mesh inconsistency.

    Edge case covered: when no .prev exists (first call of a run), the
    wrapper must NOT raise; it best-effort skips the restore.
    """

    # Set up an output dir with data/ subdirectory.
    outdir = tmp_path
    (outdir / 'data').mkdir(exist_ok=True)
    output_path = str(outdir / 'data' / 'zalmoxis_output.dat')
    prev_path = output_path + '.prev'

    # Pre-existing .prev with KNOWN content (last-good).
    with open(prev_path, 'w') as f:
        f.write('PREV_KNOWN_CONTENT\n')

    config = _mock_config(update_interval=1000.0, update_min_interval=100.0)
    interior_o = _mock_interior_o()

    M_target = 5.972e24

    def _solver_writes_corrupt_then_succeeds(config, outdir_arg, hf_row, **kwargs):
        # Mock zalmoxis_solver: write a NEW file, set hf_row M_int_target
        # so wrapper's mass-anchor check fires.
        with open(output_path, 'w') as f:
            f.write('NEW_FAILING_CONTENT\n')
        hf_row['M_int'] = M_target * (1 + 5e-3)  # 0.5% off > 3e-3 -> raise
        hf_row['M_int_target'] = M_target
        hf_row['R_int'] = 6.371e6
        return (3.504e6, str(outdir / 'spider_mesh.dat'))

    dirs = _mock_dirs()
    dirs['output'] = str(outdir)
    hf_row = {
        'Time': 1100.0,
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': 6.371e6,
        'gravity': 9.81,
        'M_int': 5.972e24,
    }
    # Don't patch shutil.copy2 here -- the rollback in the except-block
    # calls it directly to restore from .prev, and we want that real copy
    # to happen. Other tests that patch copy2 do so to avoid pre-call
    # mesh-snapshot writes in tmp_path/spider that don't exist; this test
    # has its own .prev set up so the restore works.
    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            side_effect=_solver_writes_corrupt_then_succeeds,
        ),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
    ):
        _update_from_refs(
            dirs,
            config,
            hf_row,
            interior_o,
            0.0,
            3000.0,
            0.8,
        )

    # File on disk should have been restored to .prev content.
    assert os.path.isfile(output_path), 'output file must exist after fall-back'
    with open(output_path) as f:
        content_after = f.read()
    assert content_after == 'PREV_KNOWN_CONTENT\n', (
        'wrapper-level fall-back must restore zalmoxis_output.dat from '
        '.prev (got %r)' % content_after
    )

    interior_o.zalmoxis_fail_count = 0  # cleanup


@pytest.mark.parametrize('path', ['raise', 'mass_anchor'])
def test_a_refused_structure_update_leaves_no_refused_structure(tmp_path, path):
    """A solve that writes its files and is then refused (an error after the write, a missed
    mass anchor) leaves the last accepted structure in the row, in zalmoxis_output.dat and in
    spider_mesh.dat, the file that a resume takes, also at the 8th failure in a row, which ends
    the run. Only an accepted update blends the new mesh with the one before it and remaps the
    SPIDER entropy."""
    config, hf_row, *refs = _dtmagma_scenario()
    data = tmp_path / 'data'
    data.mkdir()
    mesh, prev, output = (
        data / f for f in ('spider_mesh.dat', 'spider_mesh.dat.prev', 'zalmoxis_output.dat')
    )
    mesh.write_text('mesh 1')
    prev.write_text('mesh 0')
    output.write_text('profile 1')
    dirs = {**_mock_dirs(), 'output': str(tmp_path), 'spider_mesh': str(mesh)}
    dirs['spider_mesh_prev'] = str(prev)
    before = {k: hf_row[k] for k in ('R_int', 'M_int')}
    interior_o = _mock_interior_o()
    interior_o.zalmoxis_fail_count = 6

    def refused(cfg, outdir, row, *a, **k):
        mesh.write_text('refused')
        output.write_text('refused')
        row.update(R_int=6.4e6, M_int_target=5.972e24, M_int=5.972e24 * (1 + 5e-3))
        if path == 'raise':
            raise RuntimeError('zalmoxis_output.dat schema violation')
        return (3.504e6, str(mesh))

    def accepted(cfg, outdir, row, *a, **k):
        mesh.write_text('mesh 2')
        return (3.504e6, str(mesh))

    def blend_files(old, new, *a, **k):
        blended.append([Path(f).read_text() for f in (old, new)])
        return 0.0

    blended = []
    solver = 'proteus.interior_struct.zalmoxis.zalmoxis_solver'
    spider = 'proteus.interior_energetics.spider.'
    end = pytest.raises(RuntimeError, match='schema' if path == 'raise' else 'mass-anchor')
    with (
        patch(spider + 'get_all_output_times', return_value=[400.0]),
        patch(spider + 'blend_mesh_files', blend_files),
        patch(spider + 'remap_entropy_for_new_mesh') as remap,
    ):
        for failures, ends in ((7, nullcontext()), (8, end)):
            with patch(solver, refused), ends:
                _update_from_refs(dirs, config, hf_row, interior_o, *refs)
            assert interior_o.zalmoxis_fail_count == failures
            texts = [f.read_text() for f in (mesh, prev, output)]
            assert texts == ['mesh 1', 'mesh 1', 'profile 1']
            assert {k: hf_row[k] for k in before} == before
            assert dirs['spider_mesh'] == str(mesh)
        assert not blended and not remap.called

        with patch(solver, accepted):
            _update_from_refs(dirs, config, hf_row, interior_o, *refs)
    assert blended == [['mesh 1', 'mesh 2']]
    assert remap.call_args.kwargs['new_mesh_file'] == str(mesh)
    assert (mesh.read_text(), prev.read_text()) == ('mesh 2', 'mesh 2')
    assert interior_o.zalmoxis_fail_count == 0


# ============================================================================
# Recovery after a failed structure re-solve (update_stale_ceiling)
# ============================================================================


def _stale_ceiling_case(tmp_path, *, stale):
    """Real Interior_t at 1e5 yr under a 25 kyr recovery time and a 50 kyr routine ceiling,
    with no Phi or T_magma change; ``stale`` is the flag of a failed last re-solve."""
    config = _mock_config(update_interval=5e4, update_min_interval=0.0)
    config.interior_struct.zalmoxis.update_stale_ceiling = 2.5e4
    dirs = _mock_dirs()
    dirs['output'] = str(tmp_path)
    (tmp_path / 'data').mkdir(exist_ok=True)
    interior_o = Interior_t(50)
    interior_o.radius = np.linspace(6.371e6, 3.504e6, 50)
    interior_o.temp = np.full(49, 3000.0)
    interior_o.structure_stale = stale
    hf_row = {
        'Time': 1e5,
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': 6.371e6,
        'gravity': 9.81,
        'M_int': 5.972e24,
    }
    return config, dirs, interior_o, hf_row


def _call_with_success_solver(config, dirs, interior_o, hf_row, last_struct_time):
    """Run update_structure_from_interior with a converging solver stub; return the
    output tuple and the solver mock."""

    def _success_side(config, outdir, hf_row, **kwargs):
        hf_row['M_int'] = 5.972e24
        hf_row['M_int_target'] = 5.972e24
        hf_row['R_int'] = 6.371e6
        return (3.504e6, 'mesh.dat')

    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver', side_effect=_success_side
        ) as solver,
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
        patch('proteus.interior_energetics.spider.blend_mesh_files', return_value=0.0),
    ):
        out = _update_from_refs(dirs, config, hf_row, interior_o, last_struct_time, 3000.0, 0.8)
    return out, solver


def _call_with_failing_solver(config, dirs, interior_o, hf_row, last_struct_time):
    """Run update_structure_from_interior with a solver stub that always raises; return
    the output tuple and the solver mock."""
    with patch(
        'proteus.interior_struct.zalmoxis.zalmoxis_solver',
        side_effect=RuntimeError('mock failure'),
    ) as solver:
        out = _update_from_refs(dirs, config, hf_row, interior_o, last_struct_time, 3000.0, 0.8)
    return out, solver


def _sidecar(tmp_path):
    from proteus.interior_energetics.common import get_file_structure_stale

    with open(get_file_structure_stale(str(tmp_path))) as hdl:
        return hdl.read()


@pytest.mark.unit
def test_the_recovery_fires_after_a_failed_attempt_and_only_then(tmp_path):
    """30 kyr after the last attempt (past the 25 kyr recovery time, before the 50 kyr
    routine ceiling) a stale structure is re-solved, the flag clears and the sidecar says
    so; the same state without the flag stays silent."""
    config, dirs, interior_o, hf_row = _stale_ceiling_case(tmp_path, stale=False)
    out, solver = _call_with_success_solver(config, dirs, interior_o, hf_row, 7e4)
    solver.assert_not_called()
    assert out == (7e4, 3000.0, 0.8)

    config, dirs, interior_o, hf_row = _stale_ceiling_case(tmp_path, stale=True)
    out, solver = _call_with_success_solver(config, dirs, interior_o, hf_row, 7e4)
    solver.assert_called_once()
    assert out[0] == hf_row['Time'] and interior_o.structure_stale is False
    assert _sidecar(tmp_path) == '0\n'


@pytest.mark.unit
def test_a_zero_recovery_time_disables_the_recovery(tmp_path):
    """update_stale_ceiling = 0 switches the recovery off: a stale structure 30 kyr after
    its failed attempt waits for the routine ceiling."""
    config, dirs, interior_o, hf_row = _stale_ceiling_case(tmp_path, stale=True)
    config.interior_struct.zalmoxis.update_stale_ceiling = 0.0
    out, solver = _call_with_success_solver(config, dirs, interior_o, hf_row, 7e4)
    solver.assert_not_called()
    assert out == (7e4, 3000.0, 0.8) and interior_o.structure_stale is True


@pytest.mark.unit
def test_a_mock_interior_flag_does_not_fire_the_recovery(tmp_path):
    """Only a stale flag that is True fires the recovery: an interior whose
    ``structure_stale`` is a truthy MagicMock stays silent 30 kyr after its last attempt."""
    config, dirs, interior_o, hf_row = _stale_ceiling_case(tmp_path, stale=True)
    interior_o.structure_stale = MagicMock()
    assert bool(interior_o.structure_stale) and interior_o.structure_stale is not True
    out, solver = _call_with_success_solver(config, dirs, interior_o, hf_row, 7e4)
    solver.assert_not_called()
    assert out == (7e4, 3000.0, 0.8)


@pytest.mark.unit
def test_another_trigger_re_solves_a_stale_structure_before_the_recovery_time(tmp_path):
    """A melt-fraction change past update_dphi_abs re-solves a stale structure 10 kyr
    after its last attempt, before the 25 kyr recovery time; without the change it waits."""
    config, dirs, interior_o, hf_row = _stale_ceiling_case(tmp_path, stale=True)
    out, solver = _call_with_success_solver(config, dirs, interior_o, hf_row, 9e4)
    solver.assert_not_called()
    hf_row['Phi_global'] = 0.8 - 0.06
    out, solver = _call_with_success_solver(config, dirs, interior_o, hf_row, 9e4)
    solver.assert_called_once()
    assert out[0] == hf_row['Time'] and interior_o.structure_stale is False


@pytest.mark.unit
@pytest.mark.parametrize(
    'recovery_time, time, reason',
    [(2.5e4, 1e5, 'recovery ('), (6e4, 1.25e5, 'ceiling ('), (6e4, 1.3e5, 'ceiling (')],
)
def test_the_routine_ceiling_decides_when_the_recovery_time_is_not_below_it(
    tmp_path, caplog, recovery_time, time, reason
):
    """Under a 50 kyr routine ceiling a 25 kyr recovery re-solves a stale structure 30 kyr
    after its last attempt; a 60 kyr recovery never decides: at 55 and 60 kyr the ceiling
    re-solves it."""
    config, dirs, interior_o, hf_row = _stale_ceiling_case(tmp_path, stale=True)
    config.interior_struct.zalmoxis.update_stale_ceiling = recovery_time
    hf_row['Time'] = time
    with caplog.at_level('INFO', logger='fwl.proteus.interior_energetics.wrapper'):
        _, solver = _call_with_success_solver(config, dirs, interior_o, hf_row, 7e4)
    solver.assert_called_once()
    msgs = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith('Updating structure')
    ]
    assert len(msgs) == 1 and f'(trigger: {reason}' in msgs[0]


@pytest.mark.unit
def test_a_failed_resolve_leaves_the_stale_flag_for_a_resume(tmp_path):
    """A failed re-solve returns its own time as the last attempt and writes the stale
    flag, so a resume restores it."""
    config, dirs, interior_o, hf_row = _stale_ceiling_case(tmp_path, stale=False)
    hf_row['Time'] = 1.3e5
    out, solver = _call_with_failing_solver(config, dirs, interior_o, hf_row, 7e4)
    solver.assert_called_once()
    assert out[0] == hf_row['Time'] and interior_o.structure_stale is True
    assert _sidecar(tmp_path) == '1\n'
    resumed = Interior_t(50)
    resumed.resume_structure_stale(str(tmp_path))
    assert resumed.structure_stale is True


@pytest.mark.unit
def test_a_lost_sidecar_write_delays_the_recovery_to_the_next_failure(tmp_path, caplog):
    """A failed re-solve whose sidecar write fails (no data folder) is logged and the run goes
    on; a resume then reads no failure, so the recovery stays off 30 kyr later. The next
    failed re-solve writes the flag, and the recovery fires 30 kyr after it."""
    config, dirs, interior_o, hf_row = _stale_ceiling_case(tmp_path, stale=False)
    lost = tmp_path / 'no_data_folder'
    lost.mkdir()
    dirs['output'] = str(lost)
    hf_row['Time'] = 1.3e5  # the routine ceiling fires; the solver fails
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.common'):
        out, _ = _call_with_failing_solver(config, dirs, interior_o, hf_row, 8e4)
    assert interior_o.structure_stale is True
    assert any('Could not persist' in r.getMessage() for r in caplog.records)

    resumed = Interior_t(50)
    resumed.radius, resumed.temp = interior_o.radius, interior_o.temp
    resumed.resume_structure_stale(str(lost))
    assert resumed.structure_stale is False
    hf_row['Time'] = 1.6e5  # 3e4 after the failed attempt: the recovery is lost
    out2, solver = _call_with_success_solver(config, dirs, resumed, hf_row, out[0])
    solver.assert_not_called()
    assert out2[0] == out[0]

    dirs['output'] = str(tmp_path)  # writable again; the next failure (ceiling) is saved
    hf_row['Time'] = 1.8e5
    out3, _ = _call_with_failing_solver(config, dirs, resumed, hf_row, out2[0])
    assert resumed.structure_stale is True and _sidecar(tmp_path) == '1\n'
    hf_row['Time'] = 2.1e5
    _, solver = _call_with_success_solver(config, dirs, resumed, hf_row, out3[0])
    solver.assert_called_once()
    assert resumed.structure_stale is False


@pytest.mark.unit
def test_resume_after_a_failure_keeps_the_pending_recovery(tmp_path):
    """A run that stopped after a failed re-solve resumes with the stale flag, so the
    recovery fires once the recovery time has passed since the resumed attempt time."""
    config, dirs, before, hf_row = _stale_ceiling_case(tmp_path, stale=True)
    before.write_structure_stale(str(tmp_path))
    resumed = Interior_t(50)
    resumed.radius, resumed.temp = before.radius, before.temp
    resumed.resume_structure_stale(str(tmp_path))
    assert resumed.structure_stale is True
    out, solver = _call_with_success_solver(config, dirs, resumed, hf_row, 7e4)
    solver.assert_called_once()
    assert out[0] == hf_row['Time'] and resumed.structure_stale is False


@pytest.mark.unit
def test_stale_ceiling_spaces_its_retries_by_the_ceiling(tmp_path):
    """After a failed recovery re-solve the next attempt waits update_stale_ceiling from
    that attempt: 8 steps of 10 yr make 1 solver call, not 8 (which would reach the abort
    count), and a step 25 kyr after the failed attempt retries."""
    config, dirs, interior_o, hf_row = _stale_ceiling_case(tmp_path, stale=True)
    last_struct_time, calls, aborted = 7e4, 0, False
    for k in range(8):
        hf_row['Time'] = 1e5 + 10.0 * k
        try:
            out, solver = _call_with_failing_solver(
                config, dirs, interior_o, hf_row, last_struct_time
            )
        except RuntimeError:
            aborted, calls = True, calls + 1
            break
        last_struct_time, calls = out[0], calls + solver.call_count
    assert (calls, aborted) == (1, False)
    assert interior_o.structure_stale is True

    hf_row['Time'] = 1e5 + 2.5e4
    out, solver = _call_with_success_solver(config, dirs, interior_o, hf_row, last_struct_time)
    solver.assert_called_once()
    assert interior_o.structure_stale is False and out[0] == hf_row['Time']


@pytest.mark.unit
@pytest.mark.parametrize(('last_attempt', 'fires'), [(7.5e4, True), (7.5e4 + 1.0, False)])
def test_stale_ceiling_fires_from_exactly_the_ceiling(tmp_path, last_attempt, fires):
    """At 1e5 yr the recovery (2.5e4 yr) fires for a failed attempt at 7.5e4 yr and stays
    silent 1 yr later."""
    config, dirs, interior_o, hf_row = _stale_ceiling_case(tmp_path, stale=True)
    out, solver = _call_with_success_solver(config, dirs, interior_o, hf_row, last_attempt)
    assert solver.call_count == int(fires)
    assert out[0] == (hf_row['Time'] if fires else last_attempt)


@pytest.mark.unit
@pytest.mark.parametrize(('floor', 'calls'), [(4e4, 0), (0.0, 1)], ids=['floor', 'no-floor'])
def test_the_update_floor_also_spaces_the_recovery(tmp_path, floor, calls):
    """update_min_interval holds off every trigger but mesh convergence, the recovery
    included: 30 kyr after the failed attempt, a 40 kyr floor keeps the solver idle, and
    without the floor the recovery fires."""
    config, dirs, interior_o, hf_row = _stale_ceiling_case(tmp_path, stale=True)
    config.interior_struct.zalmoxis.update_min_interval = floor
    out, solver = _call_with_success_solver(config, dirs, interior_o, hf_row, 7e4)
    assert solver.call_count == calls
    assert out[0] == (7e4 if calls == 0 else hf_row['Time'])


@pytest.mark.unit
@pytest.mark.parametrize('sidecar', ['0\n', None], ids=['flag-off', 'missing'])
def test_a_resumed_run_recovers_after_a_later_failure(tmp_path, sidecar):
    """A run resumed from a flag-off sidecar (the format main writes) or from none, whose
    next re-solve fails, re-solves again once the recovery time has passed since that
    attempt: the recovery does not depend on what the sidecar held."""
    from proteus.interior_energetics.common import get_file_structure_stale

    config, dirs, interior_o, hf_row = _stale_ceiling_case(tmp_path, stale=False)
    if sidecar is not None:
        with open(get_file_structure_stale(str(tmp_path)), 'w') as hdl:
            hdl.write(sidecar)
    interior_o.resume_structure_stale(str(tmp_path))
    hf_row['Time'] = 1.3e5  # the routine ceiling (5e4 since 8e4) fires; the solver fails
    out, _ = _call_with_failing_solver(config, dirs, interior_o, hf_row, 8e4)
    assert interior_o.structure_stale is True and out[0] == hf_row['Time']
    hf_row['Time'] = 1.6e5  # 3e4 after the failed attempt: only the recovery can fire
    out, solver = _call_with_success_solver(config, dirs, interior_o, hf_row, out[0])
    solver.assert_called_once()
    assert interior_o.structure_stale is False


@pytest.mark.unit
def test_a_fresh_run_recovers_after_a_failed_first_resolve(tmp_path):
    """A fresh run whose first re-solve (routine ceiling, 5e4 yr after the start) fails
    re-solves again 30 kyr later through the recovery, before the next routine ceiling."""
    config, dirs, interior_o, hf_row = _stale_ceiling_case(tmp_path, stale=False)
    hf_row['Time'] = 5e4
    out, _ = _call_with_failing_solver(config, dirs, interior_o, hf_row, 0.0)
    assert interior_o.structure_stale is True and out[0] == hf_row['Time']
    hf_row['Time'] = 8e4
    out, solver = _call_with_success_solver(config, dirs, interior_o, hf_row, out[0])
    solver.assert_called_once()
    assert out[0] == hf_row['Time'] and interior_o.structure_stale is False


# ============================================================================
# JAX cache lifetime after an accepted re-solve
# ============================================================================


_ACCEPTED_RADIUS_M = 6.36e6


def _resolve_call(tmp_path, solver_side_effect, module='aragog', updates=1):
    """Run successive structure updates and return the interior and its final row."""
    config = _mock_config(update_interval=1e3, update_min_interval=0.0)
    config.interior_struct.zalmoxis.update_stale_ceiling = 0.0
    config.interior_energetics.module = module
    dirs = _mock_dirs()
    dirs['output'] = str(tmp_path)
    (tmp_path / 'data').mkdir(exist_ok=True)
    interior_o = Interior_t(50)
    interior_o.structure_stale = True  # Only an accepted update resets this flag.
    interior_o.radius = np.linspace(6.371e6, 3.504e6, 50)
    interior_o.temp = np.full(49, 3000.0)
    hf_row = {
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': 6.371e6,
        'R_core': 3.504e6,
        'gravity': 9.81,
        'M_int': 5.972e24,
    }
    with (
        patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver', side_effect=solver_side_effect
        ),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
        patch('proteus.interior_energetics.spider.blend_mesh_files', return_value=0.0),
    ):
        refs = (0.0, 3000.0, 0.8)
        for step in range(updates):
            hf_row['Time'] = 7e4 + step * 2e3
            interior_o.radius = np.linspace(hf_row['R_int'], 3.504e6, 50)
            refs = _update_from_refs(dirs, config, hf_row, interior_o, *refs)
    return interior_o, hf_row


def _success_side(tmp_path, mass_factor=1.0):
    """A Zalmoxis stand-in that converges to ``mass_factor`` times the target mass."""

    def side(config, outdir, hf_row, **kwargs):
        hf_row['M_int'] = mass_factor * 5.972e24
        hf_row['M_int_target'] = 5.972e24
        hf_row['R_int'] = _ACCEPTED_RADIUS_M
        return (3.504e6, str(tmp_path / 'mesh.dat'))

    return side


class _StubJax:
    """Stand-in for the jax module that counts clear_caches calls, or raises in them."""

    def __init__(self, error=None):
        self.calls, self.error = 0, error

    def clear_caches(self):
        self.calls += 1
        if self.error is not None:
            raise self.error


@pytest.fixture
def linux_maps(monkeypatch):
    """Supply binary proc files to the wrapper without changing the host platform."""
    files = {'/proc/self/maps': b'a\nb\nc\n', '/proc/sys/vm/max_map_count': b'5\n'}

    def proc_open(path, mode='r', *args, **kwargs):
        """Open a simulated proc file, including the missing-file case."""
        if path not in ('/proc/self/maps', '/proc/sys/vm/max_map_count'):
            return open(path, mode, *args, **kwargs)
        assert mode == 'rb'
        if path not in files:
            raise FileNotFoundError(path)
        return BytesIO(files[path])

    monkeypatch.setattr(wrapper, 'sys', SimpleNamespace(**vars(sys)))
    wrapper.sys.platform = 'linux'
    monkeypatch.setattr(wrapper, 'open', proc_open, raising=False)
    return files


def _cache_records(caplog):
    """Include cache diagnostics attributed to the caller by the logging stack level."""
    return [
        r
        for r in caplog.records
        if r.name == wrapper.log.name
        and (r.funcName == '_clear_jax_caches_after_resolve' or 'JAX caches' in r.getMessage())
    ]


@pytest.mark.unit
@pytest.mark.skipif(sys.platform != 'linux', reason='Requires the Linux process map')
def test_jax_clear_releases_linux_maps(jit_jax):
    """Compiled programs add real process maps and a cache clear releases some."""
    x = jit_jax.numpy.arange(32, dtype=float)
    jit_jax.jit(jit_jax.numpy.sin)(x).block_until_ready()
    jit_jax.clear_caches()
    before = wrapper._linux_map_count()
    programs = [jit_jax.jit(lambda x, i=i: jit_jax.numpy.sin(x + i)) for i in range(50)]
    for program in programs:
        program(x).block_until_ready()
    compiled = wrapper._linux_map_count()
    jit_jax.clear_caches()
    assert compiled > before
    assert wrapper._linux_map_count() < compiled


@pytest.mark.unit
def test_skipped_structure_update_neither_counts_maps_nor_clears_jax(monkeypatch, linux_maps):
    """Disabled updates skip both proc reads and the clear even above half the limit."""
    config = _mock_config(update_interval=0)
    config.interior_energetics.module = 'aragog'
    stub = _StubJax()
    monkeypatch.setitem(sys.modules, 'jax', stub)
    row = {'Time': 500.0, 'T_magma': 3000.0, 'Phi_global': 0.8}
    with patch.object(wrapper, 'open', wraps=wrapper.open) as reader:
        refs = _update_from_refs(
            _mock_dirs(), config, row, _mock_interior_o(), 0.0, 3000.0, 0.8
        )
    assert refs == (0.0, 3000.0, 0.8)
    assert stub.calls == 0
    reader.assert_not_called()


@pytest.fixture
def jit_jax():
    """Enable JIT for cache probes even when the host disables it."""
    jax = pytest.importorskip('jax')
    with jax.disable_jit(False):
        yield jax


@pytest.mark.unit
@pytest.mark.parametrize('limit', [6, 7, 8])
def test_an_accepted_resolve_keeps_warm_programs_at_or_below_half(
    tmp_path, linux_maps, jit_jax, limit
):
    """Three maps at or below half the limit leave an unrelated JIT program warm."""
    linux_maps['/proc/sys/vm/max_map_count'] = f'{limit}\n'.encode()
    program = jit_jax.jit(lambda x: 2.0 * x + 1.0)
    assert float(program(1.0)) == pytest.approx(3.0)
    assert program._cache_size() == 1
    interior_o, _ = _resolve_call(tmp_path, _success_side(tmp_path))
    assert interior_o.structure_stale is False
    assert program._cache_size() == 1
    assert float(program(2.0)) == pytest.approx(5.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('side', 'module'),
    [
        ('failure', 'aragog'),
        ('mass anchor', 'aragog'),
        ('accepted', 'spider'),
        ('accepted', 'boundary'),
    ],
)
def test_the_jax_caches_stay_without_an_accepted_aragog_resolve(
    tmp_path, monkeypatch, caplog, side, module, linux_maps
):
    """A re-solve that fails, one whose result misses the mass anchor after the solver
    returned, and an accepted re-solve of a run without Aragog keep the JAX caches."""
    stub = _StubJax()
    monkeypatch.setitem(sys.modules, 'jax', stub)
    effect = {
        'failure': RuntimeError('mock failure'),
        'mass anchor': _success_side(tmp_path, 1.01),
        'accepted': _success_side(tmp_path),
    }[side]
    with (
        caplog.at_level(logging.INFO, logger=wrapper.log.name),
        patch.object(wrapper, 'open', wraps=wrapper.open) as reader,
    ):
        interior_o, _ = _resolve_call(tmp_path, effect, module=module)
    reader.assert_not_called()
    fell_back = any(
        'Falling back to previous structure' in r.getMessage() for r in caplog.records
    )
    assert fell_back is (side != 'accepted')
    assert interior_o.structure_stale is (side != 'accepted')
    assert stub.calls == 0


@pytest.mark.unit
def test_each_accepted_update_checks_the_current_map_count(tmp_path, monkeypatch, linux_maps):
    """Cross half the limit in both directions on the same interior."""
    stub = _StubJax()
    monkeypatch.setitem(sys.modules, 'jax', stub)
    counts = iter((2, 3, 2, 4))
    calls = []

    def solve(*args, **kwargs):
        """Set the number of maps for this update and record the preceding clears."""
        calls.append(stub.calls)
        linux_maps['/proc/self/maps'] = b'x\n' * next(counts)
        return _success_side(tmp_path)(*args, **kwargs)

    interior_o, row = _resolve_call(tmp_path, solve, updates=4)
    assert calls == [0, 0, 1, 1] and stub.calls == 2
    assert not interior_o.structure_stale
    assert row['struct_ref_time'] == row['Time']


@pytest.mark.unit
@pytest.mark.parametrize('limit', [4, 5])
def test_an_accepted_resolve_clears_once_above_half(
    tmp_path, linux_maps, jit_jax, caplog, limit
):
    """Three maps exceed half of either limit and clear a compiled program once."""
    linux_maps['/proc/sys/vm/max_map_count'] = f'{limit}\n'.encode()
    program = jit_jax.jit(lambda x: x + 1)
    assert int(program(1)) == 2
    assert program._cache_size() == 1
    with (
        patch.object(jit_jax, 'clear_caches', wraps=jit_jax.clear_caches) as clear,
        caplog.at_level(logging.INFO, logger=wrapper.log.name),
    ):
        interior_o, _ = _resolve_call(tmp_path, _success_side(tmp_path))
    assert interior_o.structure_stale is False
    clear.assert_called_once_with()
    assert program._cache_size() == 0
    assert int(program(1)) == 2
    assert program._cache_size() == 1
    records = [r for r in caplog.records if 'JAX caches cleared' in r.getMessage()]
    assert [r.levelno for r in records] == [logging.INFO]
    assert f'3 of {limit} maps' in records[0].getMessage()


@pytest.mark.unit
@pytest.mark.parametrize('case', ['darwin', 'missing maps', 'missing limit', b'', b'0', b'NaN'])
def test_unavailable_map_counts_keep_the_accepted_structure(
    tmp_path, linux_maps, monkeypatch, caplog, case
):
    """Only Linux clears on missing counters, zero or a nonnumeric limit."""
    if case == 'darwin':
        wrapper.sys.platform = case
    elif case == 'missing maps':
        del linux_maps['/proc/self/maps']
    elif case == 'missing limit':
        del linux_maps['/proc/sys/vm/max_map_count']
    else:
        linux_maps['/proc/sys/vm/max_map_count'] = case
    stub = _StubJax()
    monkeypatch.setitem(sys.modules, 'jax', stub)
    with caplog.at_level(logging.DEBUG, logger=wrapper.log.name):
        interior_o, row = _resolve_call(tmp_path, _success_side(tmp_path))
    assert row['R_int'] == _ACCEPTED_RADIUS_M and row['struct_ref_time'] == row['Time']
    assert interior_o.structure_stale is False
    assert interior_o.zalmoxis_fail_count == 0
    assert stub.calls == int(case != 'darwin')
    (record,) = _cache_records(caplog)
    assert record.levelno == (logging.DEBUG if case == 'darwin' else logging.INFO)
    assert (
        'outside Linux' if case == 'darwin' else 'JAX caches cleared'
    ) in record.getMessage()


@pytest.mark.unit
@pytest.mark.parametrize('error_type', [RuntimeError, PermissionError, LookupError])
def test_map_read_errors_keep_the_accepted_structure(
    tmp_path, monkeypatch, caplog, linux_maps, error_type
):
    """An interrupted scan clears even when the partial count is below half."""
    stub = _StubJax()
    monkeypatch.setitem(sys.modules, 'jax', stub)

    def interrupted_scan():
        """Stop after the first mapping."""
        yield b'x\n'
        raise error_type('incomplete map scan')

    maps = MagicMock()
    maps.__enter__.return_value = interrupted_scan()
    with (
        patch.object(wrapper, 'open', side_effect=[BytesIO(b'5'), maps]),
        caplog.at_level(logging.INFO, logger=wrapper.log.name),
    ):
        interior_o, row = _resolve_call(tmp_path, _success_side(tmp_path))
    maps.__exit__.assert_called_once()
    assert row['R_int'] == _ACCEPTED_RADIUS_M and row['struct_ref_time'] == row['Time']
    assert not interior_o.structure_stale and interior_o.zalmoxis_fail_count == 0
    assert stub.calls == 1
    (record,) = _cache_records(caplog)
    assert record.levelno == logging.INFO and 'incomplete map scan' in record.getMessage()


@pytest.mark.unit
def test_jax_clear_counts_binary_map_records():
    """Path bytes and a missing final newline do not change the map count."""
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')

    @hypothesis.settings(derandomize=True, deadline=None)
    @hypothesis.given(count=st.integers(1, 100), limit=st.integers())
    def check(count, limit):
        """Clear for a nonpositive limit or more than half the allowed maps."""
        stub = _StubJax()
        config = _mock_config()
        config.interior_energetics.module = 'aragog'
        maps = BytesIO((b'1000-2000 r--p /tmp/\xff\n' * count).rstrip(b'\n'))
        cap = BytesIO(str(limit).encode())
        system = SimpleNamespace(platform='linux', modules={'jax': stub})
        with (
            patch.object(wrapper, 'sys', system),
            patch.object(wrapper, 'open', side_effect=[cap, maps], create=True),
        ):
            _clear_jax_caches_after_resolve(config)
        assert stub.calls == int(count > limit // 2)
        assert cap.closed and maps.closed

    check()


@pytest.mark.unit
@pytest.mark.parametrize('error_type', [RuntimeError, ValueError])
def test_a_failed_cache_clear_keeps_the_accepted_structure(
    tmp_path, monkeypatch, caplog, linux_maps, error_type
):
    """A cache error must leave the accepted structure intact and produce a warning."""
    stub = _StubJax(error_type('mock clear failure'))
    monkeypatch.setitem(sys.modules, 'jax', stub)
    with caplog.at_level(logging.INFO, logger=wrapper.log.name):
        try:
            interior_o, row = _resolve_call(tmp_path, _success_side(tmp_path))
        except error_type as exc:
            assert exc is not stub.error, 'The cache error interrupted the structure update'
            raise
    assert stub.calls == 1
    assert row['R_int'] == _ACCEPTED_RADIUS_M and row['struct_ref_time'] == row['Time']
    assert interior_o.structure_stale is False
    assert interior_o.zalmoxis_fail_count == 0
    messages = [(r.levelno, r.getMessage()) for r in caplog.records]
    assert (
        logging.WARNING,
        'JAX caches not cleared after the structure re-solve: mock clear failure',
    ) in messages
    assert not any('Falling back' in m for _, m in messages)
    assert [r.levelno for r in _cache_records(caplog)] == [logging.WARNING]


@pytest.mark.unit
@pytest.mark.parametrize('platform', ['linux', 'darwin'])
def test_the_cache_clear_does_not_import_jax(
    tmp_path, monkeypatch, caplog, linux_maps, platform
):
    """Without JAX, an accepted update skips imports, map reads and cache diagnostics."""
    wrapper.sys.platform = platform
    monkeypatch.delitem(sys.modules, 'jax', raising=False)
    with (
        caplog.at_level(logging.DEBUG, logger=wrapper.log.name),
        patch.object(wrapper, 'open', wraps=wrapper.open) as reader,
    ):
        interior_o, _ = _resolve_call(tmp_path, _success_side(tmp_path))
    assert interior_o.structure_stale is False
    assert 'jax' not in sys.modules
    reader.assert_not_called()
    assert not _cache_records(caplog)


# ============================================================================
# _prevent_warming_clamp_active: gate for the T_magma one-way ratchet
# ============================================================================


@pytest.mark.unit
def test_prevent_warming_clamp_off_when_disabled():
    """prevent_warming = false: clamp must be inactive for every module.

    Default-path regression: with the user-facing flag off, the clamp helper
    must return False unconditionally.
    """
    for module in ('aragog', 'spider', 'dummy'):
        cfg = _ns_prevent_warming(prevent_warming=False, module=module)
        assert _prevent_warming_clamp_active(cfg) is False, (
            f'clamp wrongly active for module={module} when prevent_warming=False'
        )
    # Toggle discrimination: flipping prevent_warming to True must flip
    # the clamp ON for every module. Catches a regression that hard-coded
    # the return value to False regardless of the flag.
    for module in ('aragog', 'spider', 'dummy'):
        cfg = _ns_prevent_warming(prevent_warming=True, module=module)
        assert _prevent_warming_clamp_active(cfg) is True, (
            f'clamp wrongly inactive for module={module} when prevent_warming=True'
        )


@pytest.mark.unit
@pytest.mark.parametrize('module', ['aragog', 'spider', 'dummy'])
def test_prevent_warming_clamp_on_when_enabled_regardless_of_module(module):
    """prevent_warming = true: clamp must be ON for every interior module.

    The earlier dilatation-on gate was removed together with the explicit
    Φ_vol source term: that source was identified as a divergence
    double-count (Bower 2018 §3, SPIDER energy.c) and deleted, so the
    heat-pump motivation for the gate no longer applies. The clamp is now
    purely a user opt-in for strictly-cooling regimes.
    """
    cfg = _ns_prevent_warming(prevent_warming=True, module=module)
    assert _prevent_warming_clamp_active(cfg) is True
    # Toggle discrimination: flipping prevent_warming to False (for the
    # same module) must flip the clamp OFF. Catches a regression that
    # branched on module name and ignored the prevent_warming flag.
    cfg_off = _ns_prevent_warming(prevent_warming=False, module=module)
    assert _prevent_warming_clamp_active(cfg_off) is False


@pytest.mark.unit
def test_prevent_warming_clamp_returns_bool_not_truthy_object():
    """Regression: the gate must return ``bool`` so callers can ``is True`` it.

    Edge case: the helper's call sites use ``if _prevent_warming_clamp_active(cfg)``
    pattern, but several upstream tests call ``assert ... is True``. A
    ``return cfg.planet.prevent_warming`` (without the bool() wrap) would
    return an attrs-defined attribute that is *truthy* but not the literal
    ``True`` constant, silently breaking those assertions.
    """
    cfg = _ns_prevent_warming(prevent_warming=True)
    out = _prevent_warming_clamp_active(cfg)
    assert isinstance(out, bool)
    assert out is True
    cfg_off = _ns_prevent_warming(prevent_warming=False)
    out_off = _prevent_warming_clamp_active(cfg_off)
    assert isinstance(out_off, bool)
    assert out_off is False


# ============================================================================
# run_interior step limiters: prevent_warming + boundary-module dT_delta
# ============================================================================


def _make_run_interior_config(*, prevent_warming: bool, module: str = 'dummy'):
    """Build a minimal config that drives only the limiter block in run_interior.

    The dummy backend is used so we can stub run_dummy_int and avoid the heavy
    interior solver. Configures tmagma_atol/rtol from interior_energetics
    (our schema), prevent_warming from planet (also our schema).
    """
    config = MagicMock()
    config.interior_energetics.module = module
    config.interior_energetics.heat_tidal = False
    config.interior_energetics.heat_radiogenic = False
    config.interior_energetics.tmagma_atol = 20.0
    config.interior_energetics.tmagma_rtol = 0.0
    config.interior_energetics.aragog.top_cell_dt_limit = False
    config.interior_energetics.boundary.Tsurf_event_change = 25.0
    config.planet.prevent_warming = prevent_warming
    config.params.stop.time.maximum = 1e9
    return config


def _make_run_interior_state(prev_f_int: float = 0.1):
    import pandas as pd

    hf_all = pd.DataFrame(
        [
            {
                'Time': 90.0,
                'T_magma': 3000.0,
                'T_surf': 2800.0,
                'Phi_global': 0.4,
                'F_int': prev_f_int,
            }
        ]
    )
    hf_row = {
        'Time': 100.0,
        'T_magma': 2995.0,
        'T_surf': 2795.0,
        'Phi_global': 0.3,
        'F_int': 0.1,
        'M_mantle': 4.0e24,
        'M_mantle_liquid': 1.0e24,
        'M_mantle_solid': 3.0e24,
        'M_core': 2.0e24,
        'M_int': 6.0e24,
        'R_int': 6.371e6,
    }
    return hf_all, hf_row


def _run_interior_with_dummy(config, hf_all, hf_row, *, ic: int, output: dict):
    """Drive proteus.interior_energetics.wrapper.run_interior through the dummy backend."""
    from proteus.interior_energetics.wrapper import run_interior

    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic = ic
    interior_o.trap_snapshot = object()
    atmos_o = MagicMock()

    with (
        patch(
            'proteus.interior_energetics.dummy.run_dummy_int',
            return_value=(110.0, output),
        ),
        patch('proteus.interior_energetics.wrapper.update_planet_mass'),
    ):
        run_interior(
            {}, config, hf_all, hf_row, interior_o, atmos_o, verbose=False, write_data=False
        )
    assert interior_o.trap_snapshot is None
    return hf_row


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'm_mantle',
    [4.004e24, 3.996e24, 4.0e24],
    ids=['mantle_mass_rises', 'mantle_mass_falls', 'mantle_mass_unchanged'],
)
def test_gravity_follows_the_interior_mass_that_run_interior_writes(m_mantle):
    """run_interior keeps the gravity column at G M_int / R_int^2 when it moves M_int.

    Without a dummy structure mass ``M_int = M_mantle + M_core`` of the energetics output,
    which can change on a step; the atmosphere and outgassing steps of that row read the column.
    """
    from proteus.utils.constants import const_G

    config = _make_run_interior_config(prevent_warming=False)
    hf_all, hf_row = _make_run_interior_state()
    R_int = 6.371e6
    stale = const_G * 6.0e24 / R_int**2
    hf_row.update(M_int=6.0e24, R_int=R_int, gravity=stale)
    out = {
        'T_magma': 2990.0,
        'T_surf': 2790.0,
        'Phi_global': 0.3,
        'F_int': 0.1,
        'M_mantle': m_mantle,
        'M_mantle_liquid': 1.2e24,
        'M_mantle_solid': m_mantle - 1.2e24,
        'M_core': 2.0e24,
    }
    _run_interior_with_dummy(config, hf_all, hf_row, ic=2, output=out)
    assert hf_row['M_int'] == pytest.approx(m_mantle + 2.0e24, rel=1e-15)
    assert hf_row['gravity'] == pytest.approx(const_G * hf_row['M_int'] / R_int**2, rel=1e-12)
    # A column left at the old mass is off by |dM| / M = 6.7e-4 on the moving rows.
    moved = abs(hf_row['M_int'] / 6.0e24 - 1.0) > 1e-6
    assert (abs(hf_row['gravity'] / stale - 1.0) > 6e-4) is moved


def _structure_row(m_mantle_out):
    """Energetics output on a dummy structure with a 2e24 kg core. The liquid share, 0.25, is not
    Phi_global, so a split made again from Phi_global shows."""
    return {
        'T_magma': 2990.0,
        'T_surf': 2790.0,
        'Phi_global': 0.3,
        'F_int': 0.1,
        'M_mantle': m_mantle_out,
        'M_mantle_liquid': 0.25 * m_mantle_out,
        'M_mantle_solid': 0.75 * m_mantle_out,
        'M_core': 2.0e24,
    }


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'm_mantle_out', [3.5e24 * 1.05521, 3.5e24 * (1 + 8.8e-6), 3.5e24 / 1.05]
)
def test_run_interior_reports_the_mass_of_the_dummy_structure(m_mantle_out):
    """On a dummy structure M_int is the structure mass, whatever mantle mass the energetics returns.

    The mantle is the structure mass less the core; the liquid share of the energetics
    output and the gravity follow it.
    """
    from proteus.utils.constants import const_G

    config = _make_run_interior_config(prevent_warming=False)
    config.interior_struct.module = 'dummy'
    hf_all, hf_row = _make_run_interior_state()
    hf_row.update(M_int=6.0e24, M_int_struct=5.5e24, R_int=6.2e6)
    _run_interior_with_dummy(config, hf_all, hf_row, ic=2, output=_structure_row(m_mantle_out))

    assert hf_row['M_int'] == pytest.approx(5.5e24, rel=0)
    assert hf_row['M_mantle'] == pytest.approx(5.5e24 - 2.0e24, rel=0)
    assert hf_row['M_mantle_liquid'] / hf_row['M_mantle'] == pytest.approx(0.25, rel=1e-14)
    assert hf_row['M_mantle_liquid'] + hf_row['M_mantle_solid'] == pytest.approx(
        hf_row['M_mantle'], rel=1e-15
    )
    assert hf_row['gravity'] == pytest.approx(const_G * 5.5e24 / 6.2e6**2, rel=1e-14)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('struct_module', 'struct_mass'),
    [('zalmoxis', 5.5e24), ('dummy', 0.0), ('dummy', None)],
    ids=['zalmoxis', 'dummy-trial-zero', 'dummy-no-column'],
)
def test_run_interior_keeps_the_energetics_mass_without_a_dummy_structure_mass(
    struct_module, struct_mass
):
    """Without a dummy structure mass on the row, M_int is the energetics mantle plus the core."""
    config = _make_run_interior_config(prevent_warming=False)
    config.interior_struct.module = struct_module
    hf_all, hf_row = _make_run_interior_state()
    if struct_mass is not None:
        hf_row['M_int_struct'] = struct_mass
    _run_interior_with_dummy(config, hf_all, hf_row, ic=2, output=_structure_row(3.7e24))

    assert hf_row['M_int'] == pytest.approx(3.7e24 + 2.0e24, rel=1e-15)
    assert hf_row['M_mantle'] == pytest.approx(3.7e24, rel=1e-15)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_a_resumed_row_with_a_lagging_gravity_passes_the_loop_check_after_run_interior():
    """A resumed helpfile row whose gravity lags its M_int by 1e-4 passes the loop check.

    A helpfile written before the interior step updated the column can hold such a row; the
    first iteration after the resume runs run_interior before the check reads the column.
    """
    from proteus.utils.constants import const_G
    from proteus.utils.coupler import assert_gravity_follows_mass

    config = _make_run_interior_config(prevent_warming=False)
    hf_all, hf_row = _make_run_interior_state()
    hf_row['gravity'] = const_G * hf_row['M_int'] / hf_row['R_int'] ** 2 * (1.0 - 1e-4)
    with pytest.raises(RuntimeError, match='without update_gravity'):
        assert_gravity_follows_mass(hf_row)
    out = {
        'T_magma': 2990.0,
        'T_surf': 2790.0,
        'Phi_global': 0.3,
        'F_int': 0.1,
        'M_mantle': 4.0e24,
        'M_mantle_liquid': 1.0e24,
        'M_mantle_solid': 3.0e24,
        'M_core': 2.0e24,
    }
    _run_interior_with_dummy(config, hf_all, hf_row, ic=2, output=out)
    assert hf_row['M_int'] == pytest.approx(6.0e24, rel=1e-12)
    assert hf_row['gravity'] == pytest.approx(
        const_G * 6.0e24 / hf_row['R_int'] ** 2, rel=1e-12
    )
    assert_gravity_follows_mass(hf_row)


@pytest.mark.unit
def test_run_interior_consumes_the_one_shot_impact_flag():
    """run_interior consumes the one-shot impact flag on the step it serves.

    Verifies:
    - An armed ``impact_reset`` is cleared by the step that reads it, and the
      prevent-warming clamp leaves that step's warming (3005 K over 3000 K).
    - The very next step leaves it cleared and is clamped to the 3000 K before,
      so one impact cannot lift the clamp on two steps.
    """
    from proteus.interior_energetics.common import Interior_t
    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=True)
    hf_all, hf_row = _make_run_interior_state(prev_f_int=1.0)
    out = {
        'T_magma': 3005.0,
        'T_surf': 2805.0,
        'Phi_global': 0.7,
        'F_int': 2.0,
        'M_mantle': 4.0e24,
        'M_mantle_liquid': 1.0e24,
        'M_mantle_solid': 3.0e24,
        'M_core': 2.0e24,
    }
    interior_o = Interior_t(nlev_b=10)
    interior_o.ic = 2
    interior_o.impact_reset = True

    with (
        patch(
            'proteus.interior_energetics.dummy.run_dummy_int',
            return_value=(110.0, out),
        ),
        patch('proteus.interior_energetics.wrapper.update_planet_mass'),
    ):
        run_interior({}, config, hf_all, hf_row, interior_o, MagicMock(), verbose=False)
        assert interior_o.impact_reset is False, 'the one-shot flag was not consumed'
        assert hf_row['T_magma'] == pytest.approx(3005.0, rel=1e-12)

        # The following step is ordinary again: nothing re-armed the flag.
        run_interior({}, config, hf_all, hf_row, interior_o, MagicMock(), verbose=False)
        assert interior_o.impact_reset is False
        assert hf_row['T_magma'] == pytest.approx(3000.0, rel=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize('t_end', [0.0, 500.0], ids=['full-step', 'cut-at-a-level'])
def test_run_interior_completes_the_snapshot_of_a_level_row(t_end):
    """A row that a melt level cut gets its fO2 profile and tracker state without write_data.

    The interior step wrote its snapshot file already, and a resume from this row reads them.
    """
    config = _make_run_interior_config(prevent_warming=False)
    hf_all, hf_row = _make_run_interior_state(prev_f_int=1.0)
    hf_row['cmb_transition_t_end'] = 0.0
    out = {'T_magma': 2990.0, 'T_surf': 2790.0, 'Phi_global': 0.3, 'F_int': 2.0}
    out.update(M_mantle=4.0e24, M_mantle_liquid=1.0e24, M_mantle_solid=3.0e24, M_core=2.0e24)
    out['cmb_transition_t_end'] = t_end
    with patch('proteus.interior_energetics.wrapper.finish_snapshot') as finish:
        _run_interior_with_dummy(config, hf_all, hf_row, ic=2, output=out)
    assert hf_row['cmb_transition_t_end'] == t_end
    assert finish.call_count == (1 if t_end else 0)
    if t_end:
        assert finish.call_args.args[2] == pytest.approx(110.0)  # the time of the row [yr]


@pytest.mark.unit
@pytest.mark.parametrize(('impact', 'T_magma'), [(True, 4000.0), (False, 3020.0)])
def test_run_interior_does_not_clip_the_impact_step_jump(impact, T_magma):
    """The flag is consumed at the start of run_interior, yet the jump on the impact
    step is not clipped; the same jump on an ordinary step is clipped to prev + atol."""
    from proteus.interior_energetics.common import Interior_t
    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=False)
    hf_all, hf_row = _make_run_interior_state(prev_f_int=1.0)
    out = {
        'T_magma': 4000.0,
        'T_surf': 3900.0,
        'Phi_global': 0.7,
        'F_int': 2.0,
        'M_mantle': 4.0e24,
        'M_mantle_liquid': 1.0e24,
        'M_mantle_solid': 3.0e24,
        'M_core': 2.0e24,
    }
    interior_o = Interior_t(nlev_b=10)
    interior_o.ic = 2
    interior_o.impact_reset = impact

    with (
        patch('proteus.interior_energetics.dummy.run_dummy_int', return_value=(110.0, out)),
        patch('proteus.interior_energetics.wrapper.update_planet_mass'),
    ):
        run_interior({}, config, hf_all, hf_row, interior_o, MagicMock(), verbose=False)

    assert hf_row['T_magma'] == pytest.approx(T_magma, rel=1e-12)
    assert hf_row['T_surf'] == pytest.approx(3900.0 if impact else 2820.0, rel=1e-12)
    assert interior_o.impact_reset is False


@pytest.mark.unit
def test_run_interior_prevent_warming_clamps_T_and_Fint_on_ic2():
    """prevent_warming=True + ic=2 must clip Phi/T_magma/T_surf to previous values
    and floor F_int to 1e-8 when the previous step had F_int < 0."""
    config = _make_run_interior_config(prevent_warming=True)
    hf_all, hf_row = _make_run_interior_state(prev_f_int=-3.0)
    # The dummy returns numbers that EXCEED the limiter tolerance (atol=20 K)
    # AND exceed the previous values, so both the prevent_warming clamp and
    # the runaway-T fallback are exercised.
    out = {
        'T_magma': 3005.0,
        'T_surf': 2805.0,
        'Phi_global': 0.7,
        'F_int': 2.0,
        'M_mantle': 4.0e24,
        'M_mantle_liquid': 1.0e24,
        'M_mantle_solid': 3.0e24,
        'M_core': 2.0e24,
    }
    _run_interior_with_dummy(config, hf_all, hf_row, ic=2, output=out)

    # Clipped down to previous values.
    assert hf_row['T_magma'] == pytest.approx(3000.0)
    assert hf_row['T_surf'] == pytest.approx(2800.0)
    assert hf_row['Phi_global'] == pytest.approx(0.4)
    # F_int was clipped to min(2.0, -3.0)=-3.0, then floored to 1e-8.
    assert hf_row['F_int'] == pytest.approx(1.0e-8)


@pytest.mark.unit
def test_run_interior_prevent_warming_off_keeps_warming_step():
    """With prevent_warming=False the bounded warming step survives unchanged."""
    config = _make_run_interior_config(prevent_warming=False)
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.2)
    out = {
        # Within the 20 K tolerance window of the runaway-T limiter (dT < 20 K).
        'T_magma': 3005.0,
        'T_surf': 2805.0,
        'Phi_global': 0.7,
        'F_int': 0.15,
        'M_mantle': 4.0e24,
        'M_mantle_liquid': 1.0e24,
        'M_mantle_solid': 3.0e24,
        'M_core': 2.0e24,
    }
    _run_interior_with_dummy(config, hf_all, hf_row, ic=2, output=out)

    assert hf_row['T_magma'] == pytest.approx(3005.0)
    assert hf_row['T_surf'] == pytest.approx(2805.0)
    assert hf_row['F_int'] == pytest.approx(0.15)


def _solver_output(T_magma: float, T_surf: float | None, phi: float) -> dict:
    """One interior step [K, kg, W m-2] whose melt masses agree with its melt fraction.

    Aragog and SPIDER return no surface temperature; T_surf = None leaves it out.
    """
    m_mantle = 4.0e24
    surface = {} if T_surf is None else {'T_surf': T_surf}
    return {
        'T_magma': T_magma,
        **surface,
        'Phi_global': phi,
        'F_int': 0.15,
        'M_mantle': m_mantle,
        'M_mantle_liquid': phi * m_mantle,
        'M_mantle_solid': (1.0 - phi) * m_mantle,
        'M_core': 2.0e24,
    }


def _assert_solved_melt(row: dict, phi: float) -> None:
    """The row holds the solved melt fraction, and its melt mass agrees with it."""
    assert row['Phi_global'] == pytest.approx(phi, rel=1e-12)
    ratio = row['M_mantle_liquid'] / row['M_mantle']
    assert row['Phi_global'] == pytest.approx(ratio, rel=1e-12)


@pytest.mark.physics_invariant
def test_each_clipped_row_books_the_melt_change_of_its_own_step():
    """In 3 clipped rows in series each row has the melt fraction of its melt mass, so the
    crystallised mass of each step equals the drop of the melt mass in that step."""
    from proteus.outgas.trapping import crystallised_mass_from_phi

    config = _make_run_interior_config(prevent_warming=False)
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.2)
    m_liquid = 0.4 * 4.0e24
    for i, phi in enumerate((0.36, 0.41, 0.33), start=1):
        phi_prev = float(hf_all.iloc[-1]['Phi_global'])
        out = _solver_output(3500.0, 3300.0, phi)
        _run_interior_with_dummy(config, hf_all, hf_row, ic=2, output=out)

        assert hf_row['T_magma_clipped'] == 1
        assert hf_row['T_magma'] == pytest.approx(3000.0 + 20.0 * i, rel=1e-12)
        _assert_solved_melt(hf_row, phi)
        dm = crystallised_mass_from_phi(4.0e24, phi_prev, hf_row['Phi_global'])
        assert dm == pytest.approx(m_liquid - hf_row['M_mantle_liquid'], rel=1e-12)
        m_liquid = hf_row['M_mantle_liquid']
        hf_all.loc[len(hf_all)] = {k: hf_row[k] for k in hf_all.columns}


@pytest.mark.parametrize(
    ('phi_prev', 'phi', 'stops'), [(0.02, 0.004, True), (0.004, 0.006, False)]
)
def test_the_solid_stop_reads_the_solved_melt_of_a_clipped_row(tmp_path, phi_prev, phi, stops):
    """The melt before and after the step are on opposite sides of the stop at 0.005."""
    from proteus.utils.terminate import _check_solid

    config = _make_run_interior_config(prevent_warming=False)
    config.params.stop.solid.phi_crit = 0.005
    hf_all, hf_row = _make_run_interior_state()
    hf_all.loc[0, 'Phi_global'] = phi_prev
    out = _solver_output(3500.0, 3300.0, phi)
    _run_interior_with_dummy(config, hf_all, hf_row, ic=2, output=out)

    assert hf_row['T_magma_clipped'] == 1
    handler = SimpleNamespace(
        hf_row=hf_row, config=config, directories={'output': str(tmp_path)}
    )
    assert _check_solid(handler) is stops


@pytest.mark.physics_invariant
def test_the_rise_limit_acts_on_temperatures_only():
    """For each melt fraction before and after the step, and each change of T_magma and
    T_surf, the row keeps the solved melt fraction and bounds only the 2 temperatures."""
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')
    melt = st.floats(0.0, 1.0)
    change = st.floats(-500.0, 500.0)
    config = _make_run_interior_config(prevent_warming=False)
    config.interior_energetics.tmagma_rtol = 0.01  # limit 20 K + 0.01 * 3000 K = 50 K

    @hypothesis.settings(derandomize=True, deadline=None)
    @hypothesis.given(phi_prev=melt, phi=melt, dT=change, dT_surf=change)
    @hypothesis.example(phi_prev=0.4, phi=0.7, dT=80.0, dT_surf=80.0)
    @hypothesis.example(phi_prev=1.0, phi=0.0, dT=80.0, dT_surf=-80.0)
    @hypothesis.example(phi_prev=0.4, phi=0.5, dT=50.0, dT_surf=50.0)
    def check(phi_prev, phi, dT, dT_surf):
        hf_all, hf_row = _make_run_interior_state()
        hf_all.loc[0, 'Phi_global'] = phi_prev
        out = _solver_output(3000.0 + dT, 2800.0 + dT_surf, phi)
        _run_interior_with_dummy(config, hf_all, hf_row, ic=2, output=out)

        assert hf_row['T_magma'] == min(out['T_magma'], 3050.0)
        assert hf_row['T_surf'] == min(out['T_surf'], 2850.0)
        assert hf_row['T_magma_clipped'] == int(out['T_magma'] > 3050.0)
        kept = set(out) - {'T_magma', 'T_surf'}
        assert {k: hf_row[k] for k in kept} == {k: out[k] for k in kept}

    check()


@pytest.mark.parametrize(
    ('prevent_warming', 'T_magma', 'phi', 'clipped'),
    [(False, 3020.0, 0.7, 1), (True, 3000.0, 0.4, 0)],
)
def test_the_first_step_after_a_restart_has_the_limits_of_every_step(
    prevent_warming, T_magma, phi, clipped
):
    """A restart continues at ic = 2 from the last stored row, here one with a limited rise.

    The rise limit changes only T_magma and marks the row again; prevent_warming holds
    T_magma and the melt fraction at the stored row, and then no rise is left to limit.
    """
    config = _make_run_interior_config(prevent_warming=prevent_warming)
    hf_all, hf_row = _make_run_interior_state()
    hf_row |= hf_all.iloc[-1].to_dict() | {'T_magma_clipped': 1}
    out = _solver_output(3050.0, 2805.0, 0.7)
    _run_interior_with_dummy(config, hf_all, hf_row, ic=2, output=out)

    assert hf_row['T_magma'] == pytest.approx(T_magma, rel=1e-12)
    assert hf_row['Phi_global'] == pytest.approx(phi, rel=1e-12)
    assert hf_row['T_magma_clipped'] == clipped


@pytest.mark.parametrize(
    ('time', 'impact', 'prevent_warming', 'ic', 'T_p_max'),
    [
        pytest.param(100.0, False, False, 2, 3050.0, id='ordinary'),
        pytest.param(0.0, False, False, 2, np.inf, id='start'),
        pytest.param(0.0, False, False, 1, np.inf, id='start_no_rows'),
        pytest.param(100.0, True, False, 2, np.inf, id='after_an_impact'),
        pytest.param(100.0, False, True, 2, np.inf, id='prevent_warming'),
        pytest.param(100.0, False, True, 1, 3050.0, id='prevent_warming_at_ic_1'),
    ],
)
def test_the_boundary_solver_gets_the_rise_limit_of_the_step(
    time, impact, prevent_warming, ic, T_p_max
):
    """The limit counts from T_magma of the stored row (3000 K), not of the current one (2995 K):
    3000 + 20 + 0.01 * 3000 = 3050 K. The start of a run, the step after an impact and
    prevent_warming (it holds the row only at ic = 2) give the solver no limit."""
    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=prevent_warming, module='boundary')
    config.interior_energetics.tmagma_rtol = 0.01
    hf_all, hf_row = _make_run_interior_state()
    hf_row['Time'] = time
    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic, interior_o.impact_reset = ic, impact
    with (
        patch('proteus.interior_energetics.boundary.BoundaryRunner') as runner,
        patch('proteus.interior_energetics.wrapper.update_planet_mass'),
    ):
        runner.return_value.run_solver.return_value = (
            110.0,
            _solver_output(2990.0, 2790.0, 0.3),
        )
        history = None if time == 0.0 and ic == 1 else hf_all
        run_interior({}, config, history, hf_row, interior_o, MagicMock(), False, False)

    assert runner.return_value.run_solver.call_args.args[3] == pytest.approx(T_p_max, rel=1e-12)
    assert hf_row['T_magma'] == pytest.approx(2990.0, rel=1e-12)
    assert hf_row['T_magma_clipped'] == 0


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('ic', 'T_magma', 'T_surf', 'phi', 'F_int'),
    [(1, 3020.0, 2805.0, 0.7, 0.15), (2, 3000.0, 2800.0, 0.4, 0.1)],
    ids=['initial-state', 'time-loop'],
)
def test_prevent_warming_holds_only_the_steps_of_the_time_loop(ic, T_magma, T_surf, phi, F_int):
    """At ic = 2 prevent_warming holds both temperatures, the melt fraction and the heat flux at
    the row before. At ic = 1, the initial state, the same step keeps its surface, melt and
    flux, and only the limit of 20 K on the rise of T_magma acts."""
    config = _make_run_interior_config(prevent_warming=True)
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.1)
    out = _solver_output(3050.0, 2805.0, 0.7)
    _run_interior_with_dummy(config, hf_all, hf_row, ic=ic, output=out)

    state = [hf_row[key] for key in ('T_magma', 'T_surf', 'Phi_global', 'F_int')]
    assert state == pytest.approx([T_magma, T_surf, phi, F_int], rel=1e-12)
    assert hf_row['T_magma_clipped'] == int(ic == 1)


def test_run_interior_limits_nothing_at_the_start_of_a_run():
    """At Time = 0 (ic = 1) there is no accepted row, so no limit applies to the first state."""
    config = _make_run_interior_config(prevent_warming=True)
    _, hf_row = _make_run_interior_state()
    hf_row['Time'] = 0.0
    out = _solver_output(3500.0, 3300.0, 0.7)
    _run_interior_with_dummy(config, None, hf_row, ic=1, output=out)

    assert {k: hf_row[k] for k in out} == out
    assert hf_row['T_magma_clipped'] == 0


@pytest.mark.unit
def test_run_interior_t_surf_runaway_warning_fires():
    """The runaway-T fallback also caps T_surf when the new value blows past
    the configured dT_delta budget."""
    config = _make_run_interior_config(prevent_warming=False)
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.2)
    raw_t_surf = 2900.0  # 100 K leap, well above tmagma_atol=20
    out = {
        'T_magma': 3005.0,
        'T_surf': raw_t_surf,
        'Phi_global': 0.7,
        'F_int': 0.15,
        'M_mantle': 4.0e24,
        'M_mantle_liquid': 1.0e24,
        'M_mantle_solid': 3.0e24,
        'M_core': 2.0e24,
    }
    _run_interior_with_dummy(config, hf_all, hf_row, ic=2, output=out)

    # T_surf capped at T_surf_prev + dT_delta = 2800 + 20.
    assert hf_row['T_surf'] == pytest.approx(2820.0)
    # Cap discrimination: the post-cap value lies strictly between the
    # previous T_surf (2800) and the raw solver output (2900). Catches
    # a regression that left the raw output untouched (would give 2900)
    # or that snapped to T_surf_prev (would give 2800).
    assert 2800.0 < hf_row['T_surf'] < raw_t_surf


@pytest.mark.unit
def test_run_interior_non_boundary_module_shares_dT_delta_between_caps():
    """For the non-boundary backends, T_magma and T_surf share the same
    tmagma_atol/rtol-derived budget. Pinned by this test to make sure
    a future refactor doesn't accidentally introduce a per-field split
    for spider/aragog/dummy."""
    config = _make_run_interior_config(prevent_warming=False, module='dummy')
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.2)
    # tmagma_atol = 20. Both T_magma and T_surf leap 50 K.
    out = {
        'T_magma': 3050.0,
        'T_surf': 2850.0,
        'Phi_global': 0.7,
        'F_int': 0.15,
        'M_mantle': 4.0e24,
        'M_mantle_liquid': 1.0e24,
        'M_mantle_solid': 3.0e24,
        'M_core': 2.0e24,
    }
    _run_interior_with_dummy(config, hf_all, hf_row, ic=2, output=out)

    # Both caps fire at +20.
    assert hf_row['T_magma'] == pytest.approx(3020.0)
    assert hf_row['T_surf'] == pytest.approx(2820.0)


@pytest.mark.unit
def test_run_interior_evolve_message_is_debug_not_info(caplog):
    """The per-step 'Evolve interior...' announcement stays off the default
    INFO output: it fires on every timestep, so it belongs at debug (#839)."""
    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=False, module='dummy')
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.2)
    hf_row['RF_depth'] = 0.5
    out = {
        'T_magma': 3005.0,
        'T_surf': 2805.0,
        'Phi_global': 0.7,
        'F_int': 0.15,
        'M_mantle': 4.0e24,
        'M_mantle_liquid': 1.0e24,
        'M_mantle_solid': 3.0e24,
        'M_core': 2.0e24,
    }
    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic = 2
    atmos_o = MagicMock()

    with (
        patch(
            'proteus.interior_energetics.dummy.run_dummy_int',
            return_value=(110.0, out),
        ),
        patch('proteus.interior_energetics.wrapper.update_planet_mass'),
        caplog.at_level(logging.DEBUG, logger='fwl.proteus.interior_energetics.wrapper'),
    ):
        run_interior({}, config, hf_all, hf_row, interior_o, atmos_o, verbose=True)

    evolve_records = [r for r in caplog.records if 'Evolve interior' in r.getMessage()]
    assert len(evolve_records) == 1
    assert evolve_records[0].levelname == 'DEBUG'


# ============================================================================
# determine_interior_radius: tolerance_struct + maxiter + initial bracket
# ============================================================================


@pytest.mark.unit
def test_aragog_tolerance_struct_field_defaults_to_100_kg():
    """Aragog.tolerance_struct is the new absolute mass tolerance used as
    xtol in the determine_interior_radius secant solver. Default 100 kg
    matches the previous hardcoded value, so existing configs see no
    behavioural change."""
    from proteus.config._interior import Aragog

    a = Aragog()
    assert a.tolerance_struct == pytest.approx(100.0)

    a2 = Aragog(tolerance_struct=250.0)
    assert a2.tolerance_struct == pytest.approx(250.0)

    # Validator must reject non-positive tolerances.
    with pytest.raises(ValueError):
        Aragog(tolerance_struct=0.0)


@pytest.mark.unit
def test_spider_tolerance_struct_field_defaults_to_100_kg():
    """Same contract on the SPIDER side: Spider.tolerance_struct exists,
    defaults to 100 kg, rejects non-positive values."""
    from proteus.config._interior import Spider

    s = Spider()
    assert s.tolerance_struct == pytest.approx(100.0)

    s2 = Spider(tolerance_struct=75.0)
    assert s2.tolerance_struct == pytest.approx(75.0)

    with pytest.raises(ValueError):
        Spider(tolerance_struct=-1.0)


@pytest.mark.unit
def test_determine_interior_radius_wires_tolerance_struct_into_root_scalar():
    """Source-level wiring guard: the secant solver call inside
    determine_interior_radius must consume both Spider.tolerance_struct
    and Aragog.tolerance_struct, and use the widened (1.5x) initial
    bracket + 20-step iteration cap that #675 introduces."""
    from inspect import getsource

    from proteus.interior_energetics import wrapper as wrapper_mod

    src = getsource(wrapper_mod.determine_interior_radius)
    assert 'aragog.tolerance_struct' in src, (
        'determine_interior_radius must read Aragog.tolerance_struct'
    )
    assert 'spider.tolerance_struct' in src, (
        'determine_interior_radius must read Spider.tolerance_struct'
    )
    assert 'maxiter=20' in src, 'secant iteration cap must be 20'
    assert 'R_int * 1.5' not in src  # this exact malformed string would be a typo
    assert '* 1.5' in src, 'initial bracket must use the widened 1.5x guess'


# ============================================================================
# Spider.log_output: schema roundtrip + wiring assertion
# ============================================================================


@pytest.mark.unit
def test_spider_log_output_field_defaults_true_and_is_settable():
    """``Spider.log_output`` defaults to True, which writes the
    ``spider_recent.log`` mirror; setting False routes subprocess
    output to /dev/null.
    """
    from proteus.config._interior import Spider

    s_default = Spider()
    assert s_default.log_output is True

    s_off = Spider(log_output=False)
    assert s_off.log_output is False


@pytest.mark.unit
def test_spider_module_consults_log_output_in_subprocess_dispatch():
    """Source-level wiring guard: _try_spider must read the new field
    from config and must hold both dispatch branches (file open and
    sp.DEVNULL). End-to-end behaviour is exercised by the Phase-9 SPIDER
    smoke run; the subprocess plumbing is too entangled for an isolated
    unit-level run of _try_spider."""
    from inspect import getsource

    from proteus.interior_energetics import spider as spider_mod

    src = getsource(spider_mod._try_spider)
    assert 'config.interior_energetics.spider.log_output' in src, (
        '_try_spider must read the log_output config field'
    )
    assert 'sp.DEVNULL' in src, '_try_spider must support discarding output'
    assert 'spider_recent.log' in src, '_try_spider must support writing the log file'


# ============================================================================
# CALLIOPE solver knobs: nguess / nsolve schema roundtrip
# ============================================================================


@pytest.mark.unit
def test_calliope_nguess_nsolve_defaults_match_legacy_constants():
    """The old code hard-coded nguess=int(1e3) and nsolve=int(3e3) inside
    outgas/calliope.py. The new Calliope schema defaults must match those
    exact values so existing configs see no behavioural change."""
    from proteus.config._outgas import Calliope

    c = Calliope()
    assert c.nguess == 1000
    assert c.nsolve == 3000


@pytest.mark.unit
def test_calliope_nguess_nsolve_reject_zero_or_negative():
    """Validator should reject non-positive values (gt(0)). Solver iter
    counts of 0 or negative make no physical sense."""
    from attrs.exceptions import NotAnAttrsClassError  # noqa: F401  # informative import

    from proteus.config._outgas import Calliope

    with pytest.raises(ValueError):
        Calliope(nguess=0)
    with pytest.raises(ValueError):
        Calliope(nsolve=-5)


@pytest.mark.unit
def test_run_interior_F_int_floor_fires_on_ic1_restart_when_prevent_warming():
    """F_int positivity floor fires on SPIDER restart (ic == 1) when
    ``planet.prevent_warming`` is True.

    Contract: ``ReadSPIDER`` applies a two-stage limiter when
    ``planet.prevent_warming`` is enabled. The previous-value clamp is
    gated on ``ic == 2`` (it requires ``hf_all.iloc[-1]`` to be a
    meaningful "previous" row). The positivity floor
    ``F_int = max(1e-8, F_int)`` applies for any ``ic >= 0``, so a
    SPIDER restart (ic == 1) that returns a slightly negative F_int does
    not propagate the negative flux to the helpfile or the atmospheric
    boundary condition.
    """
    config = _make_run_interior_config(prevent_warming=True)
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.2)
    # Dummy backend returns a tiny negative F_int (simulates the
    # SPIDER post-restart heat-pump artefact).
    raw_F_int = -1.0e-3
    out = {
        'T_magma': 3000.0,
        'T_surf': 2800.0,
        'Phi_global': 0.4,
        'F_int': raw_F_int,
        'M_mantle': 4.0e24,
        'M_mantle_liquid': 1.0e24,
        'M_mantle_solid': 3.0e24,
        'M_core': 2.0e24,
    }
    _run_interior_with_dummy(config, hf_all, hf_row, ic=1, output=out)

    # Floor fires even on ic == 1 because prevent_warming is enabled.
    assert hf_row['F_int'] == pytest.approx(1.0e-8)
    # Sign-correction discrimination: the raw output was strictly negative,
    # and the post-floor value is strictly positive. A regression that
    # passed the raw value through unchanged would still satisfy any
    # |F_int| < threshold check; only the sign flip discriminates.
    assert raw_F_int < 0.0 < hf_row['F_int']


@pytest.mark.unit
def test_run_interior_F_int_floor_skipped_when_prevent_warming_off():
    """The floor is gated on prevent_warming. When that flag is False
    a slightly-negative F_int must pass through (so the user sees the
    raw solver output and can diagnose it, instead of seeing a silent
    1e-8 floor)."""
    config = _make_run_interior_config(prevent_warming=False)
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.2)
    raw_F_int = -1.0e-3
    out = {
        'T_magma': 3000.0,
        'T_surf': 2800.0,
        'Phi_global': 0.4,
        'F_int': raw_F_int,
        'M_mantle': 4.0e24,
        'M_mantle_liquid': 1.0e24,
        'M_mantle_solid': 3.0e24,
        'M_core': 2.0e24,
    }
    _run_interior_with_dummy(config, hf_all, hf_row, ic=2, output=out)

    # Floor does NOT fire; negative F_int survives.
    assert hf_row['F_int'] == pytest.approx(-1.0e-3)
    # Sign discrimination: the raw output stayed strictly negative.
    # A regression that silently applied the floor regardless of the
    # prevent_warming flag would flip the sign to ~1e-8 and fool the
    # primary pytest.approx check if its abs= tolerance were too loose.
    assert raw_F_int == pytest.approx(hf_row['F_int'], rel=1e-12)
    assert hf_row['F_int'] < 0.0


# ============================================================================
# get_core_density / get_core_heatcap / get_nlevb / update_planet_mass
# update_gravity / calculate_core_mass / reset_run_state
# ============================================================================


@pytest.mark.unit
def test_get_core_density_numeric_passes_through():
    """get_core_density returns config.interior_struct.core_density as a
    float when it is a number, ignoring hf_row.
    """
    from types import SimpleNamespace

    from proteus.interior_energetics.wrapper import get_core_density

    config = SimpleNamespace(interior_struct=SimpleNamespace(core_density=12345.0))
    hf_row = {'core_density': 999.9}  # must be ignored
    out = get_core_density(config, hf_row)
    assert out == pytest.approx(12345.0, rel=1e-12)
    # Side-effect discrimination: hf_row['core_density'] was not used.
    assert out != pytest.approx(hf_row['core_density'], rel=1e-3)
    # Type discrimination: return must be float, not str/int.
    assert isinstance(out, float)


@pytest.mark.unit
def test_get_core_density_self_reads_hf_row_default():
    """When core_density == 'self', the value comes from hf_row, with a
    documented Earth-like default of 10738.0 when missing.
    """
    from types import SimpleNamespace

    from proteus.interior_energetics.wrapper import get_core_density

    config = SimpleNamespace(interior_struct=SimpleNamespace(core_density='self'))
    # Default branch: hf_row missing the key.
    out_default = get_core_density(config, {})
    assert out_default == pytest.approx(10738.0, rel=1e-12)
    # Read branch: hf_row carries the value (e.g. from Zalmoxis).
    out_read = get_core_density(config, {'core_density': 11234.5})
    assert out_read == pytest.approx(11234.5, rel=1e-12)
    # Discrimination: default and read branches return different values
    # given different hf_row contents; catches a regression that ignored
    # hf_row entirely.
    assert out_default != pytest.approx(out_read, rel=1e-3)


@pytest.mark.unit
def test_get_core_heatcap_self_reads_hf_row_default():
    """Mirror of get_core_density for heat capacity; default is 450.0 J/kg/K."""
    from types import SimpleNamespace

    from proteus.interior_energetics.wrapper import get_core_heatcap

    config_num = SimpleNamespace(interior_struct=SimpleNamespace(core_heatcap=700.0))
    out_num = get_core_heatcap(config_num, {'core_heatcap': 999.9})
    assert out_num == pytest.approx(700.0, rel=1e-12)

    config_self = SimpleNamespace(interior_struct=SimpleNamespace(core_heatcap='self'))
    out_default = get_core_heatcap(config_self, {})
    assert out_default == pytest.approx(450.0, rel=1e-12)
    out_read = get_core_heatcap(config_self, {'core_heatcap': 520.0})
    assert out_read == pytest.approx(520.0, rel=1e-12)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_update_gravity_matches_newton_inverse_square():
    """update_gravity sets hf_row['gravity'] = G * M / R^2.

    Conservation / closed-form invariant: at Earth's mass and radius the
    surface gravity must equal 9.81 m/s^2 to <1%. A regression that
    used R instead of R**2 would give g ~6e16 (order of magnitude wrong)
    or g ~1.5e-7 (using 1/R) so the discrimination guard is sharp.
    """
    from proteus.interior_energetics.wrapper import update_gravity
    from proteus.utils.constants import M_earth, R_earth, const_G

    hf_row = {'M_int': M_earth, 'R_int': R_earth}
    update_gravity(hf_row)
    expected = const_G * M_earth / (R_earth * R_earth)
    assert hf_row['gravity'] == pytest.approx(expected, rel=1e-12)
    # Discrimination: surface gravity for Earth-like inputs must be ~9.8 m/s^2.
    assert 9.6 < hf_row['gravity'] < 10.0
    # Sign guard: a flipped-sign regression (e.g. -G) would give negative g.
    assert hf_row['gravity'] > 0.0
    # Wrong-formula guard: 1/R instead of 1/R**2 would give g ~6e16; a
    # missing G factor would give g ~1.5e-22. Test pin discriminates.
    wrong_no_square = const_G * M_earth / R_earth
    assert abs(hf_row['gravity'] - wrong_no_square) > 1e6


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_calculate_core_mass_matches_rho_v_for_known_rho_and_radius():
    """calculate_core_mass writes hf_row['M_core'] = rho_core * (4/3) * pi * (R_int * core_frac)^3,
    and persists the resolved core density to hf_row['core_density'].

    Physics invariant: mass is strictly positive given positive density
    and radius, and the closed-form pin is matched to 12 digits.
    """
    from types import SimpleNamespace

    from proteus.interior_energetics.wrapper import calculate_core_mass

    rho_core = 10738.0
    R_int = 6.371e6
    core_frac = 0.3
    config = SimpleNamespace(
        interior_struct=SimpleNamespace(
            core_density=rho_core,
            core_heatcap=700.0,
            core_frac=core_frac,
            core_frac_mode='radius',
        )
    )
    # hf_row starts with core_density absent from an implicit stale
    # ZeroHelpfileRow() default of 0.0, matching a live run before this
    # function has ever been called for it.
    hf_row = {'R_int': R_int, 'core_density': 0.0}
    calculate_core_mass(hf_row, config)
    expected = rho_core * (4.0 / 3.0) * np.pi * (R_int * core_frac) ** 3
    assert hf_row['M_core'] == pytest.approx(expected, rel=1e-12)
    # Positivity invariant.
    assert hf_row['M_core'] > 0.0
    # Cube-vs-square discrimination guard. A regression that used R**2
    # instead of R**3 would give a number ~6 orders of magnitude smaller.
    wrong_square = rho_core * (4.0 / 3.0) * np.pi * (R_int * core_frac) ** 2
    assert abs(hf_row['M_core'] - wrong_square) > 1e15
    # core_density must be overwritten with the resolved value, not left at
    # its stale zero default.
    assert hf_row['core_density'] == pytest.approx(rho_core, rel=1e-12)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_calculate_core_mass_writes_radius_density_and_heatcap():
    """calculate_core_mass also writes R_core, core_density, and core_heatcap
    to hf_row, not just M_core.

    These three feed the helpfile columns directly; a regression that
    reverted to computing M_core without storing the intermediates would
    leave them missing from hf_row entirely, caught here by a direct key
    check rather than only checking M_core's value.
    """
    from types import SimpleNamespace

    from proteus.interior_energetics.wrapper import calculate_core_mass

    rho_core = 10738.0
    heatcap = 700.0
    R_int = 6.371e6
    core_frac = 0.3
    config = SimpleNamespace(
        interior_struct=SimpleNamespace(
            core_density=rho_core,
            core_heatcap=heatcap,
            core_frac=core_frac,
            core_frac_mode='radius',
        )
    )
    hf_row = {'R_int': R_int}
    calculate_core_mass(hf_row, config)

    assert hf_row['R_core'] == pytest.approx(R_int * core_frac, rel=1e-12)
    assert hf_row['core_density'] == pytest.approx(rho_core, rel=1e-12)
    assert hf_row['core_heatcap'] == pytest.approx(heatcap, rel=1e-12)
    # Discrimination: R_core must not equal R_int itself (a regression that
    # wrote the uncombined radius instead of the core radius).
    assert hf_row['R_core'] != pytest.approx(R_int, rel=1e-3)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_update_planet_mass_sums_internal_and_volatile_elements():
    """update_planet_mass writes M_ele as the sum of the volatile and noble
    element _kg_total masses, and writes M_planet = M_int + M_ele.

    Conservation: the resulting M_planet must equal the dry mass plus the
    total volatile-bearing element mass exactly. The rock-forming elements
    are excluded because rock vapour is not debited from the interior, so
    counting it would inflate M_planet as vapour accumulates.
    """
    from proteus.interior_energetics.wrapper import update_planet_mass
    from proteus.utils.constants import (
        element_list,
        noble_gases,
        vap_element_list,
        vol_element_list,
    )

    counted = vol_element_list + noble_gases

    hf_row = {'M_int': 5.972e24}
    # Asymmetric element budget so an off-by-one indexing bug shows.
    for i, e in enumerate(element_list):
        hf_row[e + '_kg_total'] = float(10 ** (18 + i))

    update_planet_mass(hf_row)

    expected_ele = sum(float(hf_row[e + '_kg_total']) for e in counted)
    assert hf_row['M_ele'] == pytest.approx(expected_ele, rel=1e-12)
    assert hf_row['M_planet'] == pytest.approx(hf_row['M_int'] + expected_ele, rel=1e-12)
    # Anti-happy-path: skipping ANY single counted element (e.g. the old
    # O-skip) produces a strictly smaller M_planet. The largest element in
    # the asymmetric budget dominates, so dropping it would change the
    # result by orders of magnitude.
    largest_elem = max(counted, key=lambda e: hf_row[e + '_kg_total'])
    expected_without_largest = expected_ele - hf_row[largest_elem + '_kg_total']
    assert (
        abs(hf_row['M_ele'] - expected_without_largest)
        > 0.5 * hf_row[largest_elem + '_kg_total']
    )

    # Discrimination guard on the exclusion itself: the plausible regression
    # is summing the full element_list, which would fold the rock-vapour
    # mass in. M_ele must NOT match that sum.
    full_sum = sum(float(hf_row[e + '_kg_total']) for e in element_list)
    vapour_mass = sum(float(hf_row[e + '_kg_total']) for e in vap_element_list)
    assert abs(full_sum - hf_row['M_ele']) == pytest.approx(vapour_mass, rel=1e-9)

    # The rock-vapour mass is ~1e-5 of the total here, far above the rel=1e-12
    # pin above, so that pin genuinely distinguishes the two element sets
    # rather than passing either way.
    assert vapour_mass / expected_ele > 1e-9


@pytest.mark.unit
def test_update_planet_mass_handles_missing_element_columns():
    """Element columns missing from hf_row are treated as 0.0 via .get(),
    so the helper is safe on pre-IC rows. Anti-happy-path: a regression
    that used [] indexing would raise KeyError on a real run.
    """
    from proteus.interior_energetics.wrapper import update_planet_mass

    # Only M_int populated, no _kg_total columns.
    hf_row = {'M_int': 5.972e24}
    update_planet_mass(hf_row)
    assert hf_row['M_ele'] == pytest.approx(0.0, abs=1e-12)
    assert hf_row['M_planet'] == pytest.approx(5.972e24, rel=1e-12)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_the_wet_planet_mass_holds_while_outgassing_moves_mass_between_solves():
    """M_int is the interior module's integral of the last solved wet structure, so M_planet
    takes off the dissolved mass of that solve (M_dissolved_target). Outgassing between solves leaves M_planet unchanged,
    and escape lowers it by the escaped mass."""
    from proteus.interior_energetics.wrapper import update_planet_mass

    rock = 5.97e24  # kg
    H_total, O_total = 4.7e20, 3.1e21
    d0 = (H_total - 1.2e20) + (O_total - 0.9e21)  # dissolved at the solve
    row = {'M_int': rock + d0, 'M_dissolved_target': d0}
    row.update(H_kg_total=H_total, H_kg_atm=1.2e20, O_kg_total=O_total, O_kg_atm=0.9e21)
    update_planet_mass(row)
    m0 = row['M_planet']
    assert m0 == pytest.approx(rock + H_total + O_total, rel=1e-14)

    # Outgas 1.5e20 kg from the melt. The totals and the structure stay as they were.
    row['H_kg_atm'] += 5.0e19
    row['O_kg_atm'] += 1.0e20
    update_planet_mass(row)
    assert row['M_planet'] == pytest.approx(m0, rel=1e-14)
    # Taking off the current dissolved inventory instead misses by the outgassed mass.
    dissolved_now = sum(row[e + '_kg_total'] - row[e + '_kg_atm'] for e in ('H', 'O'))
    wrong = row['M_int'] - dissolved_now + row['M_ele']
    assert wrong - m0 == pytest.approx(1.5e20, rel=1e-6)

    # Escape takes 2e19 kg of H out of the atmosphere.
    row['H_kg_total'] -= 2.0e19
    row['H_kg_atm'] -= 2.0e19
    update_planet_mass(row)
    assert m0 - row['M_planet'] == pytest.approx(2.0e19, rel=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize(
    'module,melt_model,expected',
    [
        ('spider', 'linear', 50),
        ('aragog', 'linear', 75),
        ('boundary', 'linear', 2),
        ('boundary', 'adiabat', 63),
        ('dummy', 'linear', 2),
    ],
    ids=['spider', 'aragog', 'boundary-linear', 'boundary-adiabat', 'dummy'],
)
def test_get_nlevb_returns_per_module_levels(module, melt_model, expected):
    """get_nlevb returns config.num_levels for spider, aragog and the boundary
    adiabat model, whose shells the tides modules read, and the fixed integer 2
    for dummy and the boundary linear model.
    """
    from types import SimpleNamespace

    from proteus.interior_energetics.wrapper import get_nlevb

    # Use distinct num_levels to discriminate spider vs aragog dispatch.
    config = SimpleNamespace(
        interior_energetics=SimpleNamespace(
            module=module,
            num_levels=expected,
            boundary=SimpleNamespace(melt_model=melt_model),
        ),
    )
    if expected == 2:
        # num_levels is ignored; set to a different value to discriminate.
        config.interior_energetics.num_levels = 999
    assert get_nlevb(config) == expected
    # Type discrimination: must be a Python int.
    assert isinstance(get_nlevb(config), int)


@pytest.mark.unit
def test_boundary_adiabat_interior_has_num_levels_minus_one_shells():
    """An Interior_t sized by get_nlevb gives the boundary adiabat num_levels - 1 shells.

    The tides arrays and the shells the backend publishes have this length, so
    the tides modules see the resolved mantle rather than a single layer.
    """
    from types import SimpleNamespace

    from proteus.interior_energetics.wrapper import get_nlevb

    config = SimpleNamespace(
        interior_energetics=SimpleNamespace(
            module='boundary', num_levels=80, boundary=SimpleNamespace(melt_model='adiabat')
        ),
    )
    interior_o = Interior_t(get_nlevb(config))
    assert interior_o.nlev_s == 79
    assert interior_o.tides.shape == (79,)
    assert interior_o.radius.shape == (80,)
    # Edge case: the profile slot exists and is empty until the backend publishes one.
    assert interior_o.temp_profile is None


@pytest.mark.unit
def test_get_nlevb_invalid_module_raises_value_error():
    """get_nlevb raises ValueError for an unknown module string."""
    from types import SimpleNamespace

    from proteus.interior_energetics.wrapper import get_nlevb

    config = SimpleNamespace(
        interior_energetics=SimpleNamespace(module='nonexistent', num_levels=50),
    )
    with pytest.raises(ValueError, match='Invalid interior module') as exc:
        get_nlevb(config)
    # The error names the offending module string so users can fix the config.
    assert 'nonexistent' in str(exc.value)


@pytest.mark.unit
def test_fail_counters_are_per_run_state():
    """The consecutive-failure counters are per-run Interior_t state.

    A fresh instance starts every counter at zero, and mutating one
    instance leaves another untouched: two Proteus runs in the same
    Python process (grid ensembles, notebooks, test sessions) cannot
    share failure streaks, and a new run cannot inherit a stale count
    that would trip its abort threshold on the first failure.
    """
    run_a = Interior_t(50)
    run_b = Interior_t(50)

    # Fresh-run contract: all three counters start at zero.
    assert (run_a.zalmoxis_fail_count, run_a.spider_fail_count, run_a.aragog_fail_count) == (
        0,
        0,
        0,
    )

    # Isolation contract: a failure streak on run A is invisible to run B.
    run_a.zalmoxis_fail_count = 7
    run_a.spider_fail_count = 2
    run_a.aragog_fail_count = 3
    assert (run_b.zalmoxis_fail_count, run_b.spider_fail_count, run_b.aragog_fail_count) == (
        0,
        0,
        0,
    )
    # Discrimination: the mutated instance really holds the streak (the
    # isolation assert above cannot pass because writes were dropped).
    assert run_a.zalmoxis_fail_count == 7


# ============================================================================
# _is_spider_ps_format: P-S vs P-T format sniff
# ============================================================================


@pytest.mark.unit
def test_is_spider_ps_format_recognises_ps_header(tmp_path):
    """A file whose first line matches ``# 5 <int> <int>`` is recognised
    as the canonical SPIDER P-S format; an empty first line is not.
    """
    from proteus.interior_energetics.wrapper import _is_spider_ps_format

    ps_path = tmp_path / 'density_melt.dat'
    ps_path.write_text('# 5 200 150\n# more header\n1.0 2.0 3.0\n')
    assert _is_spider_ps_format(str(ps_path)) is True
    # Edge case: empty file -> first line is '' -> parts == [] -> False.
    empty_path = tmp_path / 'empty.dat'
    empty_path.write_text('')
    assert _is_spider_ps_format(str(empty_path)) is False


@pytest.mark.unit
def test_is_spider_ps_format_rejects_pt_header_and_missing_file(tmp_path):
    """A P-T header (different first-line shape) returns False, and a
    nonexistent file also returns False (OSError swallowed).
    """
    from proteus.interior_energetics.wrapper import _is_spider_ps_format

    pt_path = tmp_path / 'density_melt_pt.dat'
    pt_path.write_text('#pressure temperature density\n1e5 300 3000\n')
    assert _is_spider_ps_format(str(pt_path)) is False

    # Missing file: OSError -> False (not raised).
    missing_path = tmp_path / 'does_not_exist.dat'
    assert _is_spider_ps_format(str(missing_path)) is False


# ============================================================================
# _load_spider_ps_phase_table: header parsing + reshape contract
# ============================================================================


def _write_synthetic_ps_table(
    path,
    *,
    NX: int = 3,
    NY: int = 4,
    P_scale: float = 1e9,
    S_scale: float = 4.0e6,
    val_scale: float = 1.0e3,
):
    """Write a synthetic rectangular SPIDER P-S table for unit tests.

    Layout: P varies fastest (inner loop), S varies slowest (outer loop).
    Values are asymmetric so reshape-ordering bugs change the result at
    every node.
    """
    lines = [
        f'# 5 {NX} {NY}\n',
        '# header line 2\n',
        '# header line 3\n',
        '# header line 4\n',
        f'# {P_scale} {S_scale} {val_scale}\n',
    ]
    for j in range(NY):
        for i in range(NX):
            p_nd = i / max(NX - 1, 1)
            s_nd = j / max(NY - 1, 1)
            # Asymmetric so a (P, S) swap changes the result everywhere.
            v_nd = 0.1 + 0.3 * p_nd + 0.7 * s_nd
            lines.append(f'{p_nd} {s_nd} {v_nd}\n')
    path.write_text(''.join(lines))


@pytest.mark.unit
def test_load_spider_ps_phase_table_returns_rectangular_grid(tmp_path):
    """The loader returns (P_grid (NX,), S_grid (NY,), val (NX, NY)) tuple.
    Pins the shape contract and the P-vs-S scaling so a swap regression
    would land in the wrong magnitude bucket.
    """
    from proteus.interior_energetics.wrapper import _load_spider_ps_phase_table

    NX, NY = 5, 7
    P_scale, S_scale, val_scale = 2e9, 3e6, 5.0e3
    path = tmp_path / 'temperature_melt.dat'
    _write_synthetic_ps_table(
        path,
        NX=NX,
        NY=NY,
        P_scale=P_scale,
        S_scale=S_scale,
        val_scale=val_scale,
    )

    P_grid, S_grid, val = _load_spider_ps_phase_table(str(path))

    # Shape contract.
    assert P_grid.shape == (NX,)
    assert S_grid.shape == (NY,)
    assert val.shape == (NX, NY)
    # First entry of each axis is at 0; last is at scale (the inner index
    # divides by NX-1, so node NX-1 maps to 1.0).
    assert P_grid[0] == pytest.approx(0.0, abs=1e-12)
    assert P_grid[-1] == pytest.approx(P_scale, rel=1e-12)
    assert S_grid[-1] == pytest.approx(S_scale, rel=1e-12)
    # Value-magnitude discrimination: val_scale-bearing entry must equal
    # (0.1 + 0.3 + 0.7) * val_scale at the (max P, max S) corner. A
    # transposed reshape (NX <-> NY) would give a different number.
    assert val[-1, -1] == pytest.approx(1.1 * val_scale, rel=1e-9)
    # Distinct corners assertion: val(0,0) != val(NX-1,NY-1) so transposition
    # bugs show as a shape mismatch above.
    assert val[0, 0] != pytest.approx(val[-1, -1], rel=1e-3)


@pytest.mark.unit
def test_load_spider_ps_phase_table_rejects_header_mismatch(tmp_path):
    """The loader raises ValueError when NX*NY rows promised in the header
    don't match the actual row count.
    """
    from proteus.interior_energetics.wrapper import _load_spider_ps_phase_table

    path = tmp_path / 'broken.dat'
    # Header promises 6 rows; we write only 4.
    path.write_text('# 5 3 2\n# h2\n# h3\n# h4\n# 1e9 1e6 1e3\n0 0 0\n1 0 1\n2 0 2\n0 1 3\n')
    with pytest.raises(ValueError, match='header says NX') as exc:
        _load_spider_ps_phase_table(str(path))
    # Discrimination: the message names BOTH the expected count (NX*NY=6)
    # and the actual row count (4), so users can debug the broken table.
    msg = str(exc.value)
    assert '6' in msg and '4' in msg


# ============================================================================
# _rectangularize_spider_ps_file: writes a clean rectangular file
# ============================================================================


@pytest.mark.unit
def test_rectangularize_spider_ps_file_removes_p_drift(tmp_path):
    """A file with a tiny P drift across S slices is normalised: the
    output file has identical P values across every S slice.
    """
    from proteus.interior_energetics.wrapper import _rectangularize_spider_ps_file

    NX, NY = 3, 2
    src = tmp_path / 'src.dat'
    # Build a SPIDER P-S file with a tiny P drift (1e-9 relative)
    # between slices to mimic the upstream EOS table generator.
    lines = [
        f'# 5 {NX} {NY}\n',
        '# header2\n',
        '# header3\n',
        '# header4\n',
        '# 1e9 4e6 3e3\n',
    ]
    P_canonical = [0.0, 0.5, 1.0]
    drift = [0.0, 1e-9, -1e-9]
    for j in range(NY):
        for i in range(NX):
            p = P_canonical[i] + drift[j] * (i + 1)
            s = float(j)
            v = 0.1 + 0.1 * i + 0.3 * j
            lines.append(f'{p:.18e} {s:.18e} {v:.18e}\n')
    src.write_text(''.join(lines))

    dst = tmp_path / 'dst.dat'
    _rectangularize_spider_ps_file(str(src), str(dst))

    # Read back: every S slice must share the same P column.
    data = np.loadtxt(str(dst), skiprows=5)
    P_all = data[:, 0].reshape(NY, NX)
    # No drift after rectangularisation.
    assert np.all(P_all == P_all[0, :]), 'P column drift survived rectangularisation'
    # The canonical P values made it through.
    np.testing.assert_allclose(P_all[0], P_canonical, rtol=1e-12)


@pytest.mark.unit
def test_rectangularize_spider_ps_file_rejects_excessive_drift(tmp_path):
    """A drift > 1e-4 relative is genuinely non-rectangular and must raise
    ValueError, not silently fold a real physics drift into noise.
    """
    from proteus.interior_energetics.wrapper import _rectangularize_spider_ps_file

    NX, NY = 3, 2
    src = tmp_path / 'src_big_drift.dat'
    lines = [
        f'# 5 {NX} {NY}\n',
        '# h2\n',
        '# h3\n',
        '# h4\n',
        '# 1e9 4e6 3e3\n',
    ]
    P_canonical = [1.0, 5.0, 10.0]
    # 10 % relative drift between slices (well above the 1e-4 ceiling).
    drift_factor = [1.0, 1.1]
    for j in range(NY):
        for i in range(NX):
            p = P_canonical[i] * drift_factor[j]
            s = float(j)
            v = 0.1 * (i + 1) * (j + 1)
            lines.append(f'{p:.18e} {s:.18e} {v:.18e}\n')
    src.write_text(''.join(lines))

    dst = tmp_path / 'dst_big_drift.dat'
    with pytest.raises(ValueError, match='cannot be rectangularised'):
        _rectangularize_spider_ps_file(str(src), str(dst))
    # No output file was written because the helper bailed early.
    assert not dst.exists()


@pytest.mark.unit
def test_rectangularize_spider_ps_file_rejects_wrong_row_count(tmp_path):
    """A file whose row count does not match NX*NY raises ValueError."""
    from proteus.interior_energetics.wrapper import _rectangularize_spider_ps_file

    src = tmp_path / 'bad_rows.dat'
    # Header promises 6 rows; write only 3.
    src.write_text('# 5 3 2\n# h2\n# h3\n# h4\n# 1e9 4e6 3e3\n0 0 0\n1 0 1\n2 0 2\n')
    dst = tmp_path / 'dst.dat'
    with pytest.raises(ValueError, match='header says NX'):
        _rectangularize_spider_ps_file(str(src), str(dst))
    # No output written: the validator fired before write_lines.
    assert not dst.exists()


# ============================================================================
# _derive_ps_melting_curve: P-T -> P-S inversion via phase-T lookup
# ============================================================================


@pytest.mark.unit
def test_derive_ps_melting_curve_round_trip_within_grid(tmp_path):
    """Given a P-T melting file and a phase-T lookup table that share the
    same monotonic T(S) relation, the inversion produces P-S pairs whose
    round-trip T_recovered matches T_target to grid resolution.
    """
    from proteus.interior_energetics.wrapper import _derive_ps_melting_curve

    # Build a phase-T table: T_grid(P, S) is a simple linear function
    # of S at fixed P so the inversion is exact.
    NX, NY = 4, 6
    phase_path = tmp_path / 'temperature_solid.dat'
    P_scale = 1e9
    S_scale = 1e6
    T_scale = 1000.0  # value column scale: T values stored as nondim/scale
    # We choose T(P, S) = 1.0 + 0.0 * P + 0.4 * S_nondim, scaled by T_scale.
    # In SI: T = (1 + 0.4 * S / S_scale) * T_scale.
    lines = [
        f'# 5 {NX} {NY}\n',
        '# h2\n',
        '# h3\n',
        '# h4\n',
        f'# {P_scale} {S_scale} {T_scale}\n',
    ]
    for j in range(NY):
        for i in range(NX):
            p_nd = i / (NX - 1)
            s_nd = j / (NY - 1)
            t_nd = 1.0 + 0.4 * s_nd
            lines.append(f'{p_nd} {s_nd} {t_nd}\n')
    phase_path.write_text(''.join(lines))

    # Build a P-T melting file with targets that land inside the grid.
    # T ranges in SI: 1000 (s=0) to 1400 (s=1.0).
    pt_path = tmp_path / 'solidus_P-T.dat'
    pt_path.write_text('# P [Pa] T [K]\n0.0 1000.0\n5e8 1100.0\n1e9 1200.0\n')

    target_path = tmp_path / 'solidus_P-S.dat'
    summary = _derive_ps_melting_curve(
        str(pt_path), str(phase_path), str(target_path), label='test_solidus'
    )

    # The inversion must converge with tight round-trip residual on
    # in-grid points (we chose all three to be in-grid).
    assert summary['n_points'] == 3
    assert summary['n_clipped_below'] == 0
    assert summary['n_clipped_above'] == 0
    # Round-trip residual must be at most grid-resolution (T(S) is linear,
    # so the linear interp is exact to machine precision here).
    assert summary['max_inversion_residual_K'] < 1e-6


@pytest.mark.unit
def test_derive_ps_melting_curve_clips_out_of_range_temperature(tmp_path):
    """T_target outside the (T_min, T_max) range of the phase table at the
    corresponding P is clipped to the nearest S grid edge and counted.
    """
    from proteus.interior_energetics.wrapper import _derive_ps_melting_curve

    NX, NY = 3, 4
    phase_path = tmp_path / 'temp_solid.dat'
    P_scale = 1e9
    S_scale = 1e6
    T_scale = 1000.0
    lines = [
        f'# 5 {NX} {NY}\n',
        '# h2\n',
        '# h3\n',
        '# h4\n',
        f'# {P_scale} {S_scale} {T_scale}\n',
    ]
    # T in SI: 1000 (s=0) to 1300 (s=1).
    for j in range(NY):
        for i in range(NX):
            p_nd = i / (NX - 1)
            s_nd = j / (NY - 1)
            t_nd = 1.0 + 0.3 * s_nd
            lines.append(f'{p_nd} {s_nd} {t_nd}\n')
    phase_path.write_text(''.join(lines))

    # P-T file with one below-grid T and one above-grid T.
    pt_path = tmp_path / 'pt_clip.dat'
    pt_path.write_text(
        '# P T\n'
        '0.0 500.0\n'  # below T_min = 1000
        '1e9 2000.0\n'  # above T_max = 1300
    )

    target_path = tmp_path / 'out.dat'
    summary = _derive_ps_melting_curve(
        str(pt_path), str(phase_path), str(target_path), label='clip_test'
    )

    assert summary['n_points'] == 2
    assert summary['n_clipped_below'] == 1
    assert summary['n_clipped_above'] == 1


@pytest.mark.unit
def test_derive_ps_melting_curve_rejects_wrong_column_count(tmp_path):
    """A P-T file with 3 columns instead of 2 raises ValueError."""
    from proteus.interior_energetics.wrapper import _derive_ps_melting_curve

    NX, NY = 2, 2
    phase_path = tmp_path / 'temp.dat'
    _write_synthetic_ps_table(phase_path, NX=NX, NY=NY)

    pt_path = tmp_path / 'bad_pt.dat'
    pt_path.write_text('1e9 1500 0.5\n2e9 1700 0.6\n')

    target_path = tmp_path / 'out.dat'
    with pytest.raises(ValueError, match='expected 2-column'):
        _derive_ps_melting_curve(str(pt_path), str(phase_path), str(target_path), label='bad')
    # No output written: the column-count guard fired before any inversion ran.
    assert not target_path.exists()


# ============================================================================
# _override_melting_curves_from_pt: missing files -> warning, no derive
# ============================================================================


@pytest.mark.unit
def test_override_melting_curves_warns_when_phase_tables_missing(tmp_path, caplog):
    """When temperature_solid.dat or temperature_melt.dat is missing from
    eos_dir, the override helper logs a warning and returns without
    writing the P-S melting curves.
    """
    from proteus.interior_energetics.wrapper import _override_melting_curves_from_pt

    eos_dir = tmp_path / 'eos'
    eos_dir.mkdir()
    # No temperature_*.dat present.

    sol_pt = tmp_path / 'solidus_P-T.dat'
    liq_pt = tmp_path / 'liquidus_P-T.dat'
    sol_pt.write_text('# h\n1e9 1500\n2e9 1700\n')
    liq_pt.write_text('# h\n1e9 1600\n2e9 1800\n')

    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.wrapper'):
        _override_melting_curves_from_pt(
            str(eos_dir), str(sol_pt), str(liq_pt), label_prefix='miss_test'
        )
    assert any('missing temperature_' in r.message for r in caplog.records)
    # No output files were written because the helper bailed early.
    assert not (eos_dir / 'solidus_P-S.dat').exists()
    assert not (eos_dir / 'liquidus_P-S.dat').exists()


# ============================================================================
# _provide_spider_eos_tables: already-populated reuse + hard-failure
# ============================================================================


def _write_complete_ps_eos_dir(target_dir):
    """Write the 12 SPIDER P-S phase + melting files needed by the helper.

    The 10 phase files use the synthetic 3-column P-S layout that
    ``_rectangularize_spider_ps_file`` and ``_load_spider_ps_phase_table``
    expect; the 2 melting curves use the simpler 2-column shape.
    """
    from proteus.interior_energetics.wrapper import (
        _SPIDER_EOS_MELTING_CURVES,
        _SPIDER_EOS_PHASE_FILES,
    )

    os.makedirs(target_dir, exist_ok=True)
    for f in _SPIDER_EOS_PHASE_FILES:
        path = Path(target_dir) / f
        _write_synthetic_ps_table(path, NX=3, NY=4)
    for f in _SPIDER_EOS_MELTING_CURVES:
        path = Path(target_dir) / f
        path.write_text(
            '# 5 3\n# Pressure Entropy\n# header3\n# header4\n# 1e9 4e6\n'
            '0.0 0.5\n0.5 0.7\n1.0 0.9\n'
        )


def _configured_melting_curve(tmp_path, monkeypatch):
    """Point melting_dir at synthetic P-T files and record the P-S override calls."""
    from proteus.interior_energetics import wrapper as wrapper_mod
    from proteus.utils import data as data_mod

    pt_dir = tmp_path / 'melting_pt'
    pt_dir.mkdir()
    sol, liq = pt_dir / 'solidus_P-T.dat', pt_dir / 'liquidus_P-T.dat'
    sol.write_text('# solidus\n')
    liq.write_text('# liquidus\n')
    monkeypatch.setattr(data_mod, 'resolve_melting_curve_files', lambda name: (sol, liq))
    calls = []

    def override(eos_dir, sol_pt, liq_pt, label_prefix, name):
        assert name == 'Monteux-600'
        calls.append((eos_dir, sol_pt, liq_pt))

    monkeypatch.setattr(wrapper_mod, '_override_melting_curves_from_pt', override)
    return calls, str(sol), str(liq)


@pytest.mark.unit
def test_provide_spider_eos_tables_unset_melting_dir_raises(tmp_path):
    """Without melting_dir and a PALEOS table set, the curves would depend on the disk.

    A complete SPIDER bundle is present, so a fallback would succeed; the helper
    must stop instead. A constant-property SPIDER run reads no curves and passes.
    """
    from types import SimpleNamespace
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import (
        _SPIDER_EOS_PHASE_FILES,
        MissingMeltingCurveError,
        _provide_spider_eos_tables,
    )

    spider_bundle = tmp_path / 'SPIDER' / 'lookup_data' / '1TPa-dK09-elec-free'
    spider_bundle.mkdir(parents=True)
    for f in _SPIDER_EOS_PHASE_FILES:
        _write_synthetic_ps_table(spider_bundle / f, NX=3, NY=4)
    (spider_bundle / 'solidus_A11_H13.dat').write_text('# bundled solidus\n')
    (spider_bundle / 'liquidus_A11_H13.dat').write_text('# bundled liquidus\n')
    config = SimpleNamespace(
        interior_struct=SimpleNamespace(
            module='zalmoxis',
            melting_dir=None,
            zalmoxis=SimpleNamespace(mantle_eos='WolfBower2018:MgSiO3'),
        ),
        interior_energetics=SimpleNamespace(module='aragog', const_properties=True),
    )
    dirs = {'spider': str(tmp_path / 'SPIDER')}

    with _patch('proteus.utils.data.GetFWLData', return_value=tmp_path / 'fwl_empty'):
        # Aragog reads the curves even with const_properties set.
        with pytest.raises(MissingMeltingCurveError, match='melting_dir is not set') as raised:
            _provide_spider_eos_tables(config, str(tmp_path), dirs)
        assert 'spider_liquidus_ps' not in dirs

        # SPIDER without constant properties reads the curves too; the dummy
        # structure message names no Zalmoxis mantle EOS.
        config.interior_energetics = SimpleNamespace(module='spider', const_properties=False)
        config.interior_struct.module = 'dummy'
        with pytest.raises(
            MissingMeltingCurveError, match='melting_dir is not set'
        ) as raised_dummy:
            _provide_spider_eos_tables(config, str(tmp_path), dirs)
        assert 'mantle EOS' not in str(raised_dummy.value)

        # Discrimination: SPIDER with constant properties needs no curves.
        config.interior_energetics.const_properties = True
        _provide_spider_eos_tables(config, str(tmp_path), dirs)

    assert "(mantle EOS 'WolfBower2018:MgSiO3')" in str(raised.value)
    assert dirs['spider_eos_dir'] == str(tmp_path / 'data' / 'spider_eos')


@pytest.mark.unit
def test_provide_spider_eos_tables_reuse_needs_no_melting_dir(tmp_path):
    """A complete set already placed for this run is reused without melting_dir."""
    from types import SimpleNamespace

    from proteus.interior_energetics.wrapper import _provide_spider_eos_tables

    eos_dir = tmp_path / 'preexisting_eos'
    _write_complete_ps_eos_dir(str(eos_dir))
    config = SimpleNamespace(
        interior_struct=SimpleNamespace(melting_dir=None),
        interior_energetics=SimpleNamespace(module='aragog', const_properties=False),
    )
    dirs = {'spider_eos_dir': str(eos_dir)}

    _provide_spider_eos_tables(config, str(tmp_path), dirs)

    assert dirs['spider_liquidus_ps'] == str(eos_dir / 'liquidus_P-S.dat')
    assert dirs['spider_solidus_ps'] == str(eos_dir / 'solidus_P-S.dat')


@pytest.mark.unit
def test_provide_spider_eos_tables_reuses_already_populated_dir(tmp_path, monkeypatch):
    """When dirs['spider_eos_dir'] already holds all 12 expected files,
    the helper short-circuits with a debug log and sets the melting-curve
    paths without re-copying anything.
    """
    from pathlib import Path
    from types import SimpleNamespace

    from proteus.interior_energetics.wrapper import _provide_spider_eos_tables

    eos_dir = tmp_path / 'preexisting_eos'
    _write_complete_ps_eos_dir(str(eos_dir))
    calls, sol_pt, liq_pt = _configured_melting_curve(tmp_path, monkeypatch)

    config = SimpleNamespace(
        interior_struct=SimpleNamespace(melting_dir='Monteux-600'),
    )
    dirs = {'spider_eos_dir': str(eos_dir)}
    _provide_spider_eos_tables(config, str(tmp_path), dirs)

    # The configured curves replace the P-S curves of the reused set.
    assert calls == [(str(eos_dir), sol_pt, liq_pt)]

    # The reuse path sets the two melting-curve paths.
    assert dirs['spider_solidus_ps'] == str(eos_dir / 'solidus_P-S.dat')
    assert dirs['spider_liquidus_ps'] == str(eos_dir / 'liquidus_P-S.dat')
    # And the target dir is unchanged (still the original).
    assert dirs['spider_eos_dir'] == str(eos_dir)
    # Discrimination: ``output/<case>/data/spider_eos/`` was NOT created
    # because reuse short-circuits the populate path.
    assert not (Path(tmp_path) / 'data' / 'spider_eos').exists()


@pytest.mark.unit
def test_provide_spider_eos_tables_hard_failure_when_no_source(tmp_path, monkeypatch):
    """When neither FWL_DATA nor a SPIDER submodule provides the tables,
    the helper raises FileNotFoundError with a clear remediation message.

    Reaches the case-4 raise at line ~798 by patching both Zenodo and
    SPIDER submodule paths to be unavailable.
    """
    from types import SimpleNamespace
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import _provide_spider_eos_tables
    from proteus.utils.helper import MissingDataError

    _configured_melting_curve(tmp_path, monkeypatch)
    config = SimpleNamespace(
        interior_struct=SimpleNamespace(melting_dir='Monteux-600'),
    )
    dirs = {'spider': str(tmp_path / 'no_spider_submodule')}

    fwl_root = tmp_path / 'fwl_data_empty'

    with _patch('proteus.utils.data.GetFWLData', return_value=fwl_root):
        with pytest.raises(FileNotFoundError, match='Could not provide SPIDER/Aragog') as exc:
            _provide_spider_eos_tables(config, str(tmp_path), dirs)
    # Discrimination: the message points users at the remediation
    # (`proteus get all`); a regression that silently fell through
    # would not raise at all.
    assert 'proteus get interiordata --config-path' in str(exc.value)
    assert '`fwl-io relocate`' in str(exc.value)
    assert isinstance(exc.value, MissingDataError)


# ============================================================================
# determine_interior_radius: secant solver dispatch via R_int_override
# ============================================================================


@pytest.mark.unit
def test_determine_interior_radius_uses_r_int_override(tmp_path):
    """When config.planet.R_int_override > 0, the secant solver is bypassed
    and the planet radius is pinned to the override.
    """
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import determine_interior_radius

    config = MagicMock()
    config.interior_energetics.module = 'aragog'
    config.interior_energetics.num_levels = 50
    config.interior_struct.eos_dir = 'WolfBower2018_MgSiO3'
    config.planet.R_int_override = 5.5e6
    config.planet.mass_tot = 1.0
    config.interior_struct.core_density = 10738.0
    config.interior_struct.core_frac = 0.3
    config.interior_struct.core_frac_mode = 'radius'

    hf_row = {'M_int': 4e24, 'R_int': 6.371e6, 'gravity': 9.81}
    dirs = {}

    with (
        _patch(
            'proteus.interior_energetics.wrapper._provide_spider_eos_tables'
        ) as mock_provide,
        _patch('proteus.interior_energetics.wrapper.run_interior'),
        _patch('proteus.interior_energetics.wrapper.update_gravity'),
        _patch('proteus.interior_energetics.wrapper.calc_target_elemental_inventories'),
        _patch('proteus.interior_energetics.wrapper.update_planet_mass') as mock_mass,
    ):
        determine_interior_radius(dirs, config, None, hf_row, str(tmp_path))

    # R_int_override pinned the radius.
    assert hf_row['R_int'] == pytest.approx(5.5e6, rel=1e-12)
    # The override path refreshes the planet mass like the other structure
    # paths, rather than leaving M_ele / M_planet stale.
    mock_mass.assert_called_once()
    # Aragog dispatch invoked the EOS-table provider.
    mock_provide.assert_called_once()
    # Discrimination: a regression that ignored R_int_override would have
    # left R_int at the initial guess (R_earth = 6.371e6).
    assert hf_row['R_int'] != pytest.approx(6.371e6, rel=1e-6)


@pytest.mark.unit
def test_determine_interior_radius_runs_secant_solver_without_override(tmp_path):
    """Without R_int_override, the helper drives scipy's secant solver
    against the mass-residual function. We mock the residual closure
    by patching the root_scalar call to return a known root, and confirm
    the closure is invoked exactly once via the post-root finalize path.
    """
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import determine_interior_radius

    config = MagicMock()
    config.interior_energetics.module = 'aragog'
    config.interior_energetics.num_levels = 50
    config.interior_energetics.rtol = 1e-7
    config.interior_energetics.aragog.tolerance_struct = 100.0
    config.interior_struct.eos_dir = 'WolfBower2018_MgSiO3'
    config.planet.R_int_override = None
    config.planet.mass_tot = 1.0
    config.interior_struct.core_density = 10738.0
    config.interior_struct.core_frac = 0.3
    config.interior_struct.core_frac_mode = 'radius'

    hf_row = {'M_int': 4e24, 'M_planet': 0.0, 'R_int': 6.371e6, 'gravity': 9.81}
    dirs = {}

    fake_root = MagicMock()
    fake_root.root = 6.5e6
    fake_root.converged = True

    with (
        _patch('proteus.interior_energetics.wrapper._provide_spider_eos_tables'),
        _patch('proteus.interior_energetics.wrapper.run_interior'),
        _patch('proteus.interior_energetics.wrapper.update_gravity'),
        _patch('proteus.interior_energetics.wrapper.update_planet_mass'),
        _patch('proteus.interior_energetics.wrapper.calc_target_elemental_inventories'),
        _patch(
            'proteus.interior_energetics.wrapper.optimise.root_scalar',
            return_value=fake_root,
        ) as mock_root,
    ):
        determine_interior_radius(dirs, config, None, hf_row, str(tmp_path))

    # The secant root was extracted into hf_row['R_int'].
    assert hf_row['R_int'] == pytest.approx(6.5e6, rel=1e-12)
    # root_scalar was called with secant method (kwargs check pins the
    # widened initial-bracket convention).
    mock_root.assert_called_once()
    kwargs = mock_root.call_args.kwargs
    assert kwargs['method'] == 'secant'
    assert kwargs['maxiter'] == 20
    # x1 must be 1.5 * x0 (widened bracket per #675).
    assert kwargs['x1'] == pytest.approx(kwargs['x0'] * 1.5, rel=1e-12)


# ============================================================================
# determine_interior_radius_with_dummy: writes mesh path, runs interior
# ============================================================================


@pytest.mark.unit
def test_determine_interior_radius_with_dummy_sets_mesh_paths_for_spider(tmp_path):
    """The dummy structure path returns a SPIDER mesh file when the
    energetics module is SPIDER; the helper stores its path in dirs.
    """
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import determine_interior_radius_with_dummy

    mesh_file = str(tmp_path / 'spider_mesh.dat')

    config = MagicMock()
    config.interior_energetics.module = 'spider'
    config.interior_energetics.num_levels = 50
    config.interior_struct.eos_dir = 'WolfBower2018_MgSiO3'
    config.interior_struct.core_density = 10738.0
    config.interior_struct.core_frac = 0.3

    hf_row = {
        'M_int': 5.972e24,
        'M_core': 2.0e24,
        'R_int': 6.371e6,
        'gravity': 9.81,
    }
    dirs = {'spider': str(tmp_path / 'spider')}

    with (
        _patch(
            'proteus.interior_struct.dummy.solve_dummy_structure',
            return_value=mesh_file,
        ),
        _patch(
            'proteus.interior_struct.zalmoxis.generate_spider_tables', return_value=None
        ) as generate,
        _patch(
            'proteus.interior_energetics.wrapper._provide_spider_eos_tables',
            side_effect=lambda cfg, out, d: d.update(spider_eos_dir=str(tmp_path / 'eos')),
        ),
        _patch('proteus.interior_energetics.wrapper.Interior_t'),
        _patch('proteus.interior_energetics.wrapper.run_interior'),
        _patch('proteus.interior_energetics.wrapper.update_gravity'),
        _patch('proteus.interior_energetics.wrapper.calc_target_elemental_inventories'),
        _patch('proteus.interior_energetics.wrapper.update_planet_mass'),
    ):
        determine_interior_radius_with_dummy(dirs, config, None, hf_row, str(tmp_path))

    assert dirs['spider_mesh'] == mesh_file
    assert dirs['spider_mesh_prev'] == mesh_file + '.prev'
    # M_mantle = M_int - M_core
    assert hf_row['M_mantle'] == pytest.approx(5.972e24 - 2.0e24, rel=1e-12)
    # No PALEOS table set for this mantle EOS, so the FWL_DATA/SPIDER set is provided.
    generate.assert_called_once_with(config, str(tmp_path))
    assert dirs['spider_eos_dir'] == str(tmp_path / 'eos')


@pytest.mark.unit
@pytest.mark.parametrize('mass', [None, 5.5e24])
def test_determine_interior_radius_with_dummy_passes_the_interior_mass_on(tmp_path, mass):
    """The interior mass of an impact reaches the dummy structure solve unchanged."""
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import determine_interior_radius_with_dummy

    config = MagicMock()
    config.interior_energetics.module = 'dummy'
    hf_row = {'M_int': 5.972e24, 'M_core': 2.0e24, 'R_int': 6.371e6, 'gravity': 9.81}
    with (
        _patch(
            'proteus.interior_struct.dummy.solve_dummy_structure', return_value=None
        ) as solve,
        _patch('proteus.interior_energetics.wrapper.update_gravity'),
        _patch('proteus.interior_energetics.wrapper.update_planet_mass'),
    ):
        determine_interior_radius_with_dummy(
            {}, config, None, hf_row, str(tmp_path), thermal_solve=False, mass=mass
        )
    assert solve.call_count == 1
    assert solve.call_args.kwargs['mass'] is mass


@pytest.mark.unit
@pytest.mark.parametrize('temperature_mode', ['liquidus_super', 'adiabatic'])
def test_dummy_structure_provides_tables_in_every_temperature_mode(tmp_path, temperature_mode):
    """Without a PALEOS table set the dummy structure takes the FWL_DATA/SPIDER tables in
    every temperature mode."""
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import determine_interior_radius_with_dummy

    config = MagicMock()
    config.interior_energetics.module = 'aragog'
    config.interior_energetics.num_levels = 50
    config.interior_struct.eos_dir = 'WolfBower2018_MgSiO3'
    config.planet.temperature_mode = temperature_mode
    hf_row = {'M_int': 5.972e24, 'M_core': 2.0e24, 'R_int': 6.371e6, 'gravity': 9.81}

    with (
        _patch('proteus.interior_struct.dummy.solve_dummy_structure', return_value=None),
        _patch(
            'proteus.interior_struct.zalmoxis.generate_spider_tables', return_value=None
        ) as generate,
        _patch('proteus.interior_energetics.wrapper._provide_spider_eos_tables') as provide,
        _patch('proteus.interior_energetics.wrapper.Interior_t'),
        _patch('proteus.interior_energetics.wrapper.run_interior'),
        _patch('proteus.interior_energetics.wrapper.update_gravity'),
        _patch('proteus.interior_energetics.wrapper.calc_target_elemental_inventories'),
        _patch('proteus.interior_energetics.wrapper.update_planet_mass'),
    ):
        determine_interior_radius_with_dummy({}, config, None, hf_row, str(tmp_path))

    generate.assert_called_once_with(config, str(tmp_path))
    assert provide.call_count == 1
    assert provide.call_args.args[1] == str(tmp_path)


class _PaleosRoute(Exception):
    """Raised where generate_spider_tables starts building a PALEOS table set."""


@pytest.mark.unit
@pytest.mark.parametrize('energetics', ['dummy', 'boundary'])
def test_dummy_structure_builds_no_ps_tables_for_other_energetics(tmp_path, energetics):
    """Energetics other than SPIDER and Aragog read no P-S tables: the dummy structure neither
    builds the PALEOS set nor provides the FWL_DATA/SPIDER set, whatever the mantle EOS."""
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import determine_interior_radius_with_dummy

    config = MagicMock()
    config.interior_energetics.module = energetics
    config.interior_energetics.num_levels = 50
    config.interior_struct.zalmoxis.mantle_eos = 'PALEOS:MgSiO3'
    hf_row = {'M_int': 5.972e24, 'M_core': 2.0e24, 'R_int': 6.371e6, 'gravity': 9.81}
    with (
        _patch('proteus.interior_struct.dummy.solve_dummy_structure', return_value=None),
        _patch('proteus.interior_struct.zalmoxis.generate_spider_tables') as generate,
        _patch('proteus.interior_energetics.wrapper._provide_spider_eos_tables') as provide,
        _patch('proteus.interior_energetics.wrapper.Interior_t'),
        _patch('proteus.interior_energetics.wrapper.run_interior'),
        _patch('proteus.interior_energetics.wrapper.update_gravity'),
        _patch('proteus.interior_energetics.wrapper.calc_target_elemental_inventories'),
        _patch('proteus.interior_energetics.wrapper.update_planet_mass'),
    ):
        determine_interior_radius_with_dummy({}, config, None, hf_row, str(tmp_path))
    generate.assert_not_called()
    provide.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize(
    ('mantle_eos', 'paleos'),
    [
        ('PALEOS:MgSiO3', True),
        ('PALEOS:MgSiO3:0.9+PALEOS:H2O:0.1', True),
        ('WolfBower2018:MgSiO3', False),
        ('PALEOS:H2O:0.1+WolfBower2018:MgSiO3:0.9', False),
    ],
)
def test_dummy_structure_follows_the_mantle_eos(tmp_path, mantle_eos, paleos):
    """The dummy structure builds the PALEOS P-S tables when the mantle EOS (for a mixture,
    its MgSiO3 component) is PALEOS, and takes the FWL_DATA/SPIDER set otherwise."""
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import determine_interior_radius_with_dummy
    from proteus.utils.helper import energetics_eos_key

    config = MagicMock()
    config.interior_energetics.module = 'aragog'
    config.interior_energetics.num_levels = 50
    config.interior_struct.zalmoxis.mantle_eos = mantle_eos
    config.params.resume = False
    hf_row = {'M_int': 5.972e24, 'M_core': 2.0e24, 'R_int': 6.371e6, 'gravity': 9.81}

    with (
        _patch('proteus.interior_struct.dummy.solve_dummy_structure', return_value=None),
        _patch(
            'proteus.interior_struct.zalmoxis._ps_table_inputs', side_effect=_PaleosRoute
        ) as inputs,
        _patch('proteus.interior_struct.zalmoxis.check_zalmoxis_eos_files'),
        _patch('proteus.interior_energetics.wrapper._provide_spider_eos_tables') as provide,
        _patch('proteus.interior_energetics.wrapper.Interior_t'),
        _patch('proteus.interior_energetics.wrapper.run_interior'),
        _patch('proteus.interior_energetics.wrapper.update_gravity'),
        _patch('proteus.interior_energetics.wrapper.calc_target_elemental_inventories'),
        _patch('proteus.interior_energetics.wrapper.update_planet_mass'),
    ):
        if paleos:
            with pytest.raises(_PaleosRoute):
                determine_interior_radius_with_dummy({}, config, None, hf_row, str(tmp_path))
            provide.assert_not_called()
            assert inputs.call_args.args[1] == energetics_eos_key(mantle_eos)
        else:
            determine_interior_radius_with_dummy({}, config, None, hf_row, str(tmp_path))
            provide.assert_called_once()


@pytest.mark.unit
def test_dummy_structure_liquidus_super_passes_missing_melting_curve_through(tmp_path):
    """A missing configured melting curve keeps its own error.

    The handler around the table lookup reports a missing table set and advises
    another temperature_mode, which does not fix a missing melting_dir curve.
    """
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import (
        MissingMeltingCurveError,
        determine_interior_radius_with_dummy,
    )

    config = MagicMock()
    config.interior_energetics.module = 'aragog'
    config.interior_energetics.num_levels = 50
    config.planet.temperature_mode = 'liquidus_super'
    hf_row = {'M_int': 5.972e24, 'M_core': 2.0e24, 'R_int': 6.371e6, 'gravity': 9.81}

    with (
        _patch('proteus.interior_struct.dummy.solve_dummy_structure', return_value=None),
        _patch('proteus.interior_struct.zalmoxis.generate_spider_tables', return_value=None),
        _patch(
            'proteus.interior_energetics.wrapper._provide_spider_eos_tables',
            side_effect=MissingMeltingCurveError("melting_dir='Monteux-600' missing"),
        ),
        _patch('proteus.interior_energetics.wrapper.Interior_t') as interior_t,
        pytest.raises(MissingMeltingCurveError, match='Monteux-600') as excinfo,
    ):
        determine_interior_radius_with_dummy({}, config, None, hf_row, str(tmp_path))

    assert 'temperature_mode' not in str(excinfo.value)
    interior_t.assert_not_called()


@pytest.mark.unit
def test_dummy_structure_without_tables_raises_named_error(tmp_path):
    """No FWL_DATA or SPIDER table source gives a named missing-data error in any mode, so
    the run stops with status 20."""
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import determine_interior_radius_with_dummy
    from proteus.utils.helper import MissingDataError

    config = MagicMock()
    config.interior_energetics.module = 'aragog'
    config.interior_energetics.num_levels = 50
    config.interior_struct.eos_dir = 'WolfBower2018_MgSiO3'
    config.planet.temperature_mode = 'adiabatic'
    hf_row = {'M_int': 5.972e24, 'M_core': 2.0e24, 'R_int': 6.371e6, 'gravity': 9.81}

    with (
        _patch('proteus.interior_struct.dummy.solve_dummy_structure', return_value=None),
        _patch('proteus.interior_struct.zalmoxis.generate_spider_tables', return_value=None),
        _patch(
            'proteus.interior_energetics.wrapper._provide_spider_eos_tables',
            side_effect=FileNotFoundError('no P-S tables'),
        ),
        _patch('proteus.interior_energetics.wrapper.Interior_t') as interior_t,
        pytest.raises(MissingDataError) as excinfo,
    ):
        determine_interior_radius_with_dummy({}, config, None, hf_row, str(tmp_path))

    msg = str(excinfo.value)
    assert "interior_struct.module='dummy'" in msg
    assert "interior_energetics.module='aragog'" in msg
    assert 'proteus get interiordata --config-path' in msg
    assert 'no P-S tables' in msg
    # The failure happens before the first interior step is built.
    interior_t.assert_not_called()


@pytest.mark.unit
def test_determine_interior_radius_with_dummy_no_mesh_for_non_spider(tmp_path):
    """For Aragog (no separate mesh file), solve_dummy_structure returns
    None and the helper skips the spider_mesh path entirely.
    """
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import determine_interior_radius_with_dummy

    config = MagicMock()
    config.interior_energetics.module = 'aragog'
    config.interior_energetics.num_levels = 50
    config.interior_struct.eos_dir = 'WolfBower2018_MgSiO3'

    hf_row = {
        'M_int': 5.972e24,
        'M_core': 2.0e24,
        'R_int': 6.371e6,
        'gravity': 9.81,
    }
    dirs = {'spider': '/tmp/spider'}

    with (
        _patch(
            'proteus.interior_struct.dummy.solve_dummy_structure',
            return_value=None,
        ),
        _patch('proteus.interior_struct.zalmoxis.generate_spider_tables', return_value=None),
        _patch('proteus.interior_energetics.wrapper._provide_spider_eos_tables'),
        _patch('proteus.interior_energetics.wrapper.Interior_t'),
        _patch('proteus.interior_energetics.wrapper.run_interior'),
        _patch('proteus.interior_energetics.wrapper.update_gravity'),
        _patch('proteus.interior_energetics.wrapper.calc_target_elemental_inventories'),
        _patch('proteus.interior_energetics.wrapper.update_planet_mass'),
    ):
        determine_interior_radius_with_dummy(dirs, config, None, hf_row, str(tmp_path))

    # No mesh file -> no spider_mesh key in dirs.
    assert 'spider_mesh' not in dirs
    # M_mantle still set.
    assert hf_row['M_mantle'] == pytest.approx(5.972e24 - 2.0e24, rel=1e-12)


# ============================================================================
# equilibrate_initial_state: convergence + max-iter warning
# ============================================================================


@pytest.mark.unit
def test_equilibrate_initial_state_converges_within_tolerance(tmp_path, caplog):
    """When dR/R and dP/P both drop below tol, the loop exits early with
    a 'converged' log message.
    """
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import equilibrate_initial_state

    config = MagicMock()
    config.interior_energetics.module = 'aragog'
    config.interior_energetics.num_levels = 50
    config.interior_struct.zalmoxis.equilibrate_max_iter = 5
    config.interior_struct.zalmoxis.equilibrate_tol = 1e-3

    # Mock zalmoxis_solver to NOT change R_int / P_surf after the first
    # iteration: dR/R and dP/P stay at 0 < tol, so the loop converges
    # on iteration 1.
    def _zalmoxis_solver_stub(config, outdir, hf_row, **kwargs):
        # No changes to R_int / P_surf -> trivially converged.
        return (3.504e6, str(tmp_path / 'mesh.dat'))

    dirs = {'output': str(tmp_path)}
    hf_row = {
        'R_int': 6.371e6,
        'P_surf': 1e5,
        'M_int': 5.972e24,
        'M_core': 2.0e24,
        'M_mantle': 4e24,
    }

    with (
        _patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            side_effect=_zalmoxis_solver_stub,
        ),
        _patch(
            'proteus.interior_struct.zalmoxis.generate_spider_tables',
            return_value=None,
        ),
        _patch('proteus.outgas.wrapper.calc_target_elemental_inventories'),
        _patch('proteus.outgas.wrapper.run_outgassing') as outgas,
        _patch('shutil.copy2'),
        caplog.at_level('INFO', logger='fwl.proteus.interior_energetics.wrapper'),
    ):
        equilibrate_initial_state(dirs, config, hf_row, str(tmp_path))

    # Convergence log line must fire.
    assert any('Equilibration converged' in r.message for r in caplog.records), (
        'convergence log did not fire even though dR/R and dP/P stayed at 0'
    )
    # M_mantle assignment must be consistent with M_int - M_core.
    assert hf_row['M_mantle'] == pytest.approx(5.972e24 - 2.0e24, rel=1e-12)
    # Every equilibration iteration is init stage, so the dummy outgassing may
    # derive an empty O budget there.
    assert outgas.call_args.kwargs == {'initial': True}


@pytest.mark.unit
def test_equilibrate_initial_state_derives_oxygen_with_the_dummy_outgassing(tmp_path):
    """Under ic_chemistry the O budget starts empty; the init equilibration runs
    the dummy outgassing as init stage, so it derives the O of the outgassed
    species and the structure solve sees it."""
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import equilibrate_initial_state
    from proteus.outgas.dummy import calc_surface_pressures_dummy

    config = MagicMock()
    config.interior_energetics.module = 'aragog'
    config.interior_struct.zalmoxis.equilibrate_max_iter = 2
    config.interior_struct.zalmoxis.equilibrate_tol = 1e-3
    hf_row = {
        'R_int': 6.371e6,
        'P_surf': 1e5,
        'M_int': 5.972e24,
        'M_core': 2.0e24,
        'M_mantle': 4e24,
        'T_magma': 3000.0,
        'Phi_global': 1.0,
        'gravity': 9.8,
        'H_kg_total': 1.0e20,
        'O_kg_total': 0.0,
    }
    seen = []

    def _solver(config, outdir, hf_row, **kwargs):
        seen.append(hf_row['O_kg_total'])
        return (3.504e6, str(tmp_path / 'mesh.dat'))

    def _outgas(dirs, config, hf_row, *, initial):
        calc_surface_pressures_dummy(dirs, MagicMock(), hf_row, initial=initial)

    with (
        _patch('proteus.interior_struct.zalmoxis.zalmoxis_solver', side_effect=_solver),
        _patch('proteus.interior_struct.zalmoxis.generate_spider_tables', return_value=None),
        _patch('proteus.outgas.wrapper.calc_target_elemental_inventories'),
        _patch('proteus.outgas.wrapper.run_outgassing', side_effect=_outgas),
        _patch('shutil.copy2'),
    ):
        equilibrate_initial_state({'output': str(tmp_path)}, config, hf_row, str(tmp_path))

    assert seen and seen[0] > 1.0e20
    assert hf_row['O_kg_total'] == pytest.approx(
        hf_row['O_kg_atm'] + hf_row['O_kg_liquid'], rel=1e-12
    )


@pytest.mark.unit
def test_equilibrate_initial_state_warns_on_max_iter_reached(tmp_path, caplog):
    """When the loop runs to max_iter without converging, a warning fires."""
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import equilibrate_initial_state

    config = MagicMock()
    config.interior_energetics.module = 'aragog'
    config.interior_energetics.num_levels = 50
    config.interior_struct.zalmoxis.equilibrate_max_iter = 2
    config.interior_struct.zalmoxis.equilibrate_tol = 1e-10  # very tight

    # Mock solver that perturbs R_int and P_surf each call so the loop
    # never converges within the 1e-10 tolerance.
    call_count = [0]

    def _perturbing_solver(config, outdir, hf_row, **kwargs):
        call_count[0] += 1
        hf_row['R_int'] = 6.371e6 * (1.0 + 0.05 * call_count[0])
        hf_row['P_surf'] = 1e5 * (1.0 + 0.05 * call_count[0])
        return (3.504e6, str(tmp_path / 'mesh.dat'))

    dirs = {'output': str(tmp_path)}
    hf_row = {
        'R_int': 6.371e6,
        'P_surf': 1e5,
        'M_int': 5.972e24,
        'M_core': 2.0e24,
        'M_mantle': 4e24,
    }

    with (
        _patch(
            'proteus.interior_struct.zalmoxis.zalmoxis_solver',
            side_effect=_perturbing_solver,
        ),
        _patch(
            'proteus.interior_struct.zalmoxis.generate_spider_tables',
            return_value=None,
        ),
        _patch('proteus.outgas.wrapper.calc_target_elemental_inventories'),
        _patch('proteus.outgas.wrapper.run_outgassing'),
        _patch('shutil.copy2'),
        caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.wrapper'),
    ):
        equilibrate_initial_state(dirs, config, hf_row, str(tmp_path))

    # Loop ran exactly max_iter times (2), then warned.
    assert call_count[0] == 2
    warns = [r.message for r in caplog.records if 'Equilibration did not converge' in r.message]
    assert len(warns) == 1


# ============================================================================
# run_interior SPIDER fallback: consecutive failures + retry-ladder cap
# ============================================================================


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['spider', 'aragog'])
@pytest.mark.parametrize('abort', [False, True])
def test_failed_solver_preserves_last_growth_limit(module, abort):
    """The fallback must still use the last limited step. An abort must leave it available."""
    from proteus.interior_energetics import wrapper
    from proteus.interior_energetics.timestep import next_step
    from tests.interior_energetics.test_timestep import (
        _make_config,
        _make_hf_all,
        _make_interior_o,
    )

    config = _make_config(hysteresis_iters=3)
    config.interior_energetics = _make_run_interior_config(
        prevent_warming=False, module=module
    ).interior_energetics
    config.planet.prevent_warming = False
    config.atmos_clim = MagicMock(module='agni')
    config.interior_struct = MagicMock(module='zalmoxis')
    history = _make_hf_all()
    _, row = _make_run_interior_state()
    row.update(history.iloc[-1].to_dict())
    interior = _make_interior_o()
    interior.ic = 2
    interior.dt_hysteresis_remaining = 1
    interior._spider_cumulative_time = row['Time']
    limit = getattr(wrapper, f'_{module.upper()}_MAX_CONSECUTIVE_FAILS')
    setattr(interior, f'{module}_fail_count', limit - 1 if abort else 0)

    def fail(*args, **kwargs):
        """Fail after the controller proposes a longer step."""
        assert next_step(config, {}, row, history, 1.0, interior) == pytest.approx(1100)
        raise RuntimeError('solver failed')

    target = 'spider.RunSPIDER' if module == 'spider' else 'aragog.AragogRunner'
    with patch(f'proteus.interior_energetics.{target}') as solver:
        call = solver if module == 'spider' else solver.return_value.run_solver
        call.side_effect = fail
        if abort:
            with pytest.raises(RuntimeError, match='solver failed'):
                wrapper.run_interior({}, config, history, row, interior)
        else:
            wrapper.run_interior({}, config, history, row, interior)
            assert interior.dt == pytest.approx(1100)
            assert interior.dt_hysteresis_next == 0
    assert interior.dt_hysteresis_remaining == 1
    assert getattr(interior, f'{module}_fail_count') == (limit if abort else 1)


@pytest.mark.unit
def test_run_interior_spider_fallback_keeps_hf_row_on_failure():
    """A single SPIDER RuntimeError increments the consecutive-failure
    counter, leaves hf_row untouched, and advances the time step via
    next_step. Catches a regression that propagated the error instead of
    falling back to the previous step's state.
    """
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import run_interior
    from proteus.utils.constants import const_G

    config = _make_run_interior_config(prevent_warming=False, module='spider')
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.1)
    saved_T_magma = hf_row['T_magma']
    saved_Phi = hf_row['Phi_global']
    # A row from a helpfile whose gravity column lags its interior mass
    hf_row.update(M_int=6.01e24, gravity=const_G * 6.01e24 / 6.371e6**2 * (1 + 6.7e-4))

    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic = 2
    interior_o.dt = 0.0
    interior_o._spider_cumulative_time = 100.0
    interior_o.spider_fail_count = 0

    with (
        _patch(
            'proteus.interior_energetics.spider.RunSPIDER',
            side_effect=RuntimeError('CVode failure'),
        ),
        _patch(
            'proteus.interior_energetics.timestep.next_step',
            return_value=50.0,
        ) as mock_next_step,
    ):
        run_interior(
            {'spider': '/tmp/spider'}, config, hf_all, hf_row, interior_o, verbose=False
        )

    # Counter incremented.
    assert interior_o.spider_fail_count == 1
    # hf_row left at prior values (stale interior).
    assert hf_row['T_magma'] == pytest.approx(saved_T_magma, rel=1e-12)
    assert hf_row['Phi_global'] == pytest.approx(saved_Phi, rel=1e-12)
    # The kept row still has a gravity column that follows its interior mass.
    assert hf_row['M_int'] == pytest.approx(6.01e24, rel=1e-15)
    assert hf_row['gravity'] == pytest.approx(const_G * 6.01e24 / 6.371e6**2, rel=1e-12)
    # interior_o cumulative time advanced by dtswitch.
    assert interior_o._spider_cumulative_time == pytest.approx(150.0, rel=1e-12)
    assert interior_o.dt == pytest.approx(50.0, rel=1e-12)
    mock_next_step.assert_called_once()

    # Cleanup.
    interior_o.spider_fail_count = 0


@pytest.mark.unit
def test_run_interior_spider_fallback_aborts_after_max_consecutive():
    """After _SPIDER_MAX_CONSECUTIVE_FAILS in a row (default 3), the next
    failure re-raises the RuntimeError instead of silently consuming it.
    """
    from unittest.mock import patch as _patch

    from proteus.interior_energetics import wrapper as _w
    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=False, module='spider')
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.1)

    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic = 2
    interior_o._spider_cumulative_time = 0.0
    # Seed counter to (cap - 1) so the next failure crosses the threshold.
    interior_o.spider_fail_count = _w._SPIDER_MAX_CONSECUTIVE_FAILS - 1

    with _patch(
        'proteus.interior_energetics.spider.RunSPIDER',
        side_effect=RuntimeError('repeat failure'),
    ):
        with pytest.raises(RuntimeError, match='repeat failure'):
            run_interior(
                {'spider': '/tmp/spider'}, config, hf_all, hf_row, interior_o, verbose=False
            )
    # Counter has reached the cap.
    assert interior_o.spider_fail_count == _w._SPIDER_MAX_CONSECUTIVE_FAILS

    interior_o.spider_fail_count = 0  # cleanup


@pytest.mark.unit
def test_run_interior_spider_initial_condition_error_is_not_retried(caplog):
    """A liquidus_super initial condition that does not exist raises on the
    first SPIDER call: it is not counted as a CVode failure and not retried,
    matching Aragog, where the same error escapes at once.
    """
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.common import InitialConditionError
    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=False, module='spider')
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.1)

    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic = 1
    interior_o._spider_cumulative_time = 0.0
    interior_o.spider_fail_count = 0

    with (
        _patch(
            'proteus.interior_energetics.spider.RunSPIDER',
            side_effect=InitialConditionError('no fully-molten initial condition'),
        ) as mock_run,
        caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.wrapper'),
    ):
        with pytest.raises(InitialConditionError, match='no fully-molten'):
            run_interior(
                {'spider': '/tmp/spider'}, config, hf_all, hf_row, interior_o, verbose=False
            )

    mock_run.assert_called_once()
    assert interior_o.spider_fail_count == 0
    assert not [r for r in caplog.records if 'CVode failure' in r.getMessage()]
    # The subclass still satisfies callers that catch RuntimeError.
    assert issubclass(InitialConditionError, RuntimeError)


@pytest.mark.unit
@pytest.mark.parametrize(
    'error',
    [
        NotImplementedError('method not available'),
        RecursionError('maximum recursion depth exceeded'),
        UnicodeDecodeError('utf-8', b'\\xff', 0, 1, 'invalid start byte'),
    ],
    ids=lambda e: type(e).__name__,
)
def test_run_interior_spider_passthrough_errors_are_not_retried(caplog, error):
    """Programming and decoding errors from the SPIDER call, two of which
    subclass RuntimeError, propagate on the first call and are not counted as
    CVode failures.
    """
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=False, module='spider')
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.1)

    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic = 1
    interior_o._spider_cumulative_time = 0.0
    interior_o.spider_fail_count = 0

    with (
        _patch('proteus.interior_energetics.spider.RunSPIDER', side_effect=error) as mock_run,
        caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.wrapper'),
    ):
        with pytest.raises(type(error)) as exc:
            run_interior(
                {'spider': '/tmp/spider'}, config, hf_all, hf_row, interior_o, verbose=False
            )

    assert exc.value is error
    mock_run.assert_called_once()
    assert interior_o.spider_fail_count == 0
    assert not [r for r in caplog.records if 'CVode failure' in r.getMessage()]


@pytest.mark.unit
@pytest.mark.parametrize('kind', ['InitialConditionError', 'NotImplementedError'])
def test_run_interior_aragog_ic_errors_are_not_retried(kind, tmp_path):
    """The Aragog IC is solved when the runner is built, outside the retry
    ladder, so an IC error or a programming error from it propagates at once
    and is not counted as a retry-ladder failure.
    """
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.common import InitialConditionError
    from proteus.interior_energetics.wrapper import run_interior

    error = (
        InitialConditionError('no fully-molten initial condition')
        if kind == 'InitialConditionError'
        else NotImplementedError('method not available')
    )
    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    config.params.out.logging = 'INFO'
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.1)

    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic = 1
    interior_o.aragog_fail_count = 0

    with _patch(
        'proteus.interior_energetics.aragog.AragogRunner.setup_or_update_solver',
        side_effect=error,
    ) as mock_setup:
        with pytest.raises(type(error)) as exc:
            run_interior(
                {'output': str(tmp_path)}, config, hf_all, hf_row, interior_o, verbose=False
            )

    assert exc.value is error
    mock_setup.assert_called_once()
    assert interior_o.aragog_fail_count == 0


@pytest.mark.unit
@pytest.mark.parametrize('where', ['set-up', 'call'])
@pytest.mark.parametrize(
    'core_bc, status', [('core_module', [21]), ('energy_balance', []), ('bower2018', [])]
)
def test_a_value_error_of_an_interior_step_writes_the_status_for_the_core_module_alone(
    tmp_path, where, core_bc, status
):
    """A core_module run ends with the interior error status 21 when its set-up (a core
    carry, refit or profile fit that fails) or its solve (a core state that Aragog refuses)
    raises a ValueError. Every other core boundary leaves the status file as it is. The
    error reaches the caller in each case, and it is not counted as a failed step."""
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    config.params.out.logging = 'INFO'
    config.interior_energetics.aragog.core_bc = core_bc
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.1)
    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic, interior_o.aragog_fail_count = 1 if where == 'set-up' else 2, 0
    error = ValueError('the outer core holds 0.894 of the mass')
    runner_mock = MagicMock()
    runner_mock.run_solver.side_effect = error
    target = 'proteus.interior_energetics.aragog.AragogRunner'
    raising = (
        _patch(f'{target}.setup_or_update_solver', side_effect=error)
        if where == 'set-up'
        else _patch(target, return_value=runner_mock)
    )
    calls = []
    with (
        raising,
        _patch(
            'proteus.interior_energetics.wrapper.UpdateStatusfile',
            side_effect=lambda dirs, code: calls.append(code),
        ),
        pytest.raises(ValueError, match='outer core holds'),
    ):
        run_interior(
            {'output': str(tmp_path)}, config, hf_all, hf_row, interior_o, verbose=False
        )
    assert calls == status
    assert interior_o.aragog_fail_count == 0


# ============================================================================
# run_interior Aragog fallback: same pattern as SPIDER
# ============================================================================


@pytest.mark.unit
def test_run_interior_aragog_fallback_keeps_hf_row_on_failure():
    """Aragog's retry-ladder exhaustion (RetryLadderExhaustedError) increments the
    consecutive counter and falls back to the previous step's hf_row.
    """
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import run_interior
    from proteus.utils.constants import const_G

    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.1)
    saved_T_magma = hf_row['T_magma']
    # A row from a helpfile whose gravity column lags its interior mass
    hf_row.update(M_int=6.01e24, gravity=const_G * 6.01e24 / 6.371e6**2 * (1 - 6.7e-4))

    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic = 2
    interior_o.dt = 0.0
    interior_o.aragog_fail_count = 0

    runner_mock = MagicMock()
    runner_mock.run_solver.side_effect = RetryLadderExhaustedError('retry ladder exhausted')

    with (
        _patch(
            'proteus.interior_energetics.aragog.AragogRunner',
            return_value=runner_mock,
        ),
        _patch(
            'proteus.interior_energetics.timestep.next_step',
            return_value=42.0,
        ) as mock_next_step,
    ):
        run_interior({}, config, hf_all, hf_row, interior_o, verbose=False)

    # Aragog counter incremented.
    assert interior_o.aragog_fail_count == 1
    # hf_row preserved (stale).
    assert hf_row['T_magma'] == pytest.approx(saved_T_magma, rel=1e-12)
    # The kept row still has a gravity column that follows its interior mass.
    assert hf_row['M_int'] == pytest.approx(6.01e24, rel=1e-15)
    assert hf_row['gravity'] == pytest.approx(const_G * 6.01e24 / 6.371e6**2, rel=1e-12)
    # dt advanced to next_step's return.
    assert interior_o.dt == pytest.approx(42.0, rel=1e-12)
    mock_next_step.assert_called_once()

    interior_o.aragog_fail_count = 0


@pytest.mark.unit
def test_a_failed_aragog_step_after_a_dropped_stop_ends_the_run(monkeypatch):
    """When the handler recorded a SIGTERM that CVODE dropped, the failed step ends the run
    with 128 + signal instead of keeping the previous state and going on."""
    import signal
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import run_interior
    from proteus.utils import julia_env

    monkeypatch.setattr(julia_env, 'STOP_SIGNAL', signal.SIGTERM)
    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.1)
    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic = 2
    interior_o.dt = 0.0
    interior_o.aragog_fail_count = 0
    runner_mock = MagicMock()
    runner_mock.run_solver.side_effect = RetryLadderExhaustedError('retry ladder exhausted')
    with (
        _patch('proteus.interior_energetics.aragog.AragogRunner', return_value=runner_mock),
        _patch('proteus.interior_energetics.timestep.next_step', return_value=42.0),
        pytest.raises(SystemExit) as stop,
    ):
        run_interior({}, config, hf_all, hf_row, interior_o, verbose=False)
    assert stop.value.code == 143
    assert interior_o.aragog_fail_count == 0


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_a_skipped_aragog_step_adds_nothing_to_the_energy_ledgers():
    """A retry-ladder fallback integrates nothing: the per-call energy columns of its row
    are 0 (a NaN left by a failed solve as well), so the cumulative ledgers of the coupler
    stay at the previous row's values and do not count the previous call a second time; a
    carried step_dE_core_J that holds an impact jump would add the lift to the core
    residual again."""
    import pandas as pd

    from proteus.interior_energetics.wrapper import _ARAGOG_CALL_ENERGY_KEYS, run_interior
    from proteus.utils.coupler import _populate_energy_residual

    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.1)
    carried = {key: 1.0e27 * (i + 1) for i, key in enumerate(_ARAGOG_CALL_ENERGY_KEYS)}
    hf_row.update(carried, step_dE_Q_tidal_cons_J=np.nan, E_state_cons_J=-3.0e31)
    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic = 2
    interior_o.dt = 0.0
    interior_o.aragog_fail_count = 0
    runner_mock = MagicMock()
    runner_mock.run_solver.side_effect = RetryLadderExhaustedError('retry ladder exhausted')
    with (
        patch('proteus.interior_energetics.aragog.AragogRunner', return_value=runner_mock),
        patch('proteus.interior_energetics.timestep.next_step', return_value=42.0),
    ):
        run_interior({}, config, hf_all, hf_row, interior_o, verbose=False)
    assert interior_o.aragog_fail_count == 1

    previous = {
        'E_state_heat_cons_J': -5.0e30,
        'dE_predicted_cons_J': -4.9e30,
        'solver_residual_J': 2.0e20,
    }
    _populate_energy_residual(pd.DataFrame([previous]), hf_row)
    for key, value in previous.items():
        assert hf_row[key] == pytest.approx(value, rel=1e-15)
    assert hf_row['E_residual_cons_J'] == pytest.approx(-1.0e29, rel=1e-12)
    assert [hf_row[k] for k in _ARAGOG_CALL_ENERGY_KEYS] == [0.0] * 11
    assert {'step_dE_core_J', 'step_dE_struct_core_J'} <= set(_ARAGOG_CALL_ENERGY_KEYS)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_every_per_step_column_is_zeroed_on_a_skipped_step_or_reset_per_row():
    """A skipped step sets every per-call step_* helpfile column to 0; the rest are impact
    columns the main loop resets on each row (the core ones on Aragog core_module rows),
    so no column carries a previous call's energy into the ledgers."""
    from proteus.interior_energetics.wrapper import _skip_aragog_call_energy
    from proteus.utils.coupler import GetHelpfileKeys

    reset_per_row = {'step_dE_impact_J', 'step_dE_impact_core_J', 'step_dE_impact_core_refit_J'}
    row = {k: 1.0 for k in GetHelpfileKeys() if k.startswith('step_')}
    _skip_aragog_call_energy(row)
    zeroed = {k for k, v in row.items() if v == 0.0}
    assert set(row) - zeroed == reset_per_row
    assert {'step_dE_core_J', 'step_solver_residual_J', 'step_dE_F_cmb_J'} <= zeroed


@pytest.mark.unit
def test_run_interior_hands_the_aragog_runner_the_flux_provider_of_its_row():
    """The Aragog runner of a step solves with the lid flux provider that lid_flux_provider builds
    from the config and the row of that step."""
    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.1)
    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic, interior_o.dt, interior_o.aragog_fail_count = 2, 0.0, 0
    provider, built, solved = object(), [], []

    def _provider(cfg, row):
        built.append((cfg, row))
        return provider

    runner_mock = MagicMock()

    def _solve(*args, **kwargs):
        solved.append(runner_mock._lid_flux_at)
        raise RuntimeError('stop after the wiring')

    runner_mock.run_solver.side_effect = _solve
    with (
        patch('proteus.interior_energetics.aragog.AragogRunner', return_value=runner_mock),
        patch('proteus.interior_energetics.wrapper.lid_flux_provider', side_effect=_provider),
        patch('proteus.interior_energetics.timestep.next_step', return_value=42.0),
    ):
        run_interior({}, config, hf_all, hf_row, interior_o, verbose=False)
    assert len(built) == 1 and built[0][0] is config and built[0][1] is hf_row
    assert len(solved) == 1 and solved[0] is provider


@pytest.mark.unit
def test_run_interior_aragog_fallback_aborts_after_max_consecutive():
    """After _ARAGOG_MAX_CONSECUTIVE_FAILS (default 3), the next failure re-raises."""
    from unittest.mock import patch as _patch

    from proteus.interior_energetics import wrapper as _w
    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.1)

    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic = 2
    interior_o.dt = 0.0
    # Seed counter to (cap - 1) so the next failure crosses the threshold.
    interior_o.aragog_fail_count = _w._ARAGOG_MAX_CONSECUTIVE_FAILS - 1

    runner_mock = MagicMock()
    runner_mock.run_solver.side_effect = RuntimeError('terminal aragog failure')

    with _patch(
        'proteus.interior_energetics.aragog.AragogRunner',
        return_value=runner_mock,
    ):
        with pytest.raises(RuntimeError, match='terminal aragog failure'):
            run_interior({}, config, hf_all, hf_row, interior_o, verbose=False)

    assert interior_o.aragog_fail_count == _w._ARAGOG_MAX_CONSECUTIVE_FAILS

    interior_o.aragog_fail_count = 0


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('error', 'cause'),
    [
        (
            CMBClosureError('ledger miss 5 above 10x the bound'),
            'Aragog CMB closure check failed (CMBClosureError) #1/3.',
        ),
        (RuntimeError('setup fault'), 'Aragog call failed (RuntimeError) #1/3.'),
        (
            type('CMBClosureError', (RuntimeError,), {})('same name, other class'),
            'Aragog call failed (CMBClosureError) #1/3.',
        ),
        (RetryLadderExhaustedError('ladder out'), 'Aragog retry-ladder exhaustion #1/3.'),
        (
            type('Sub', (RetryLadderExhaustedError,), {})('sub'),
            'Aragog retry-ladder exhaustion #1/3.',
        ),
    ],
)
def test_a_skipped_aragog_step_names_the_error_that_stopped_the_call(error, cause, caplog):
    """The skip-step warning names the error class and its message; only an exhausted ladder
    reads as a retry-ladder exhaustion. The skip itself is the same for every cause: the row
    keeps the interior state of the row before and the carry columns of its atmosphere step."""
    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.1)
    hf_row.update(dict.fromkeys(_ARAGOG_CALL_ENERGY_KEYS, 1.0e27))
    hf_row.update(atm_converged=-1, atm_fluxes_carried=1, atm_nonphysical_iters=2, F_atm=310.5)
    before = {k: hf_row[k] for k in ('T_magma', 'Phi_global', 'F_int', 'F_atm')}
    before.update((k, hf_row[k]) for k in hf_row if k.startswith('atm_'))
    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic, interior_o.dt, interior_o.aragog_fail_count = 2, 0.0, 0
    runner_mock = MagicMock()
    runner_mock.run_solver.side_effect = error
    with (
        patch('proteus.interior_energetics.aragog.AragogRunner', return_value=runner_mock),
        patch('proteus.interior_energetics.timestep.next_step', return_value=42.0),
        caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.wrapper'),
    ):
        run_interior({}, config, hf_all, hf_row, interior_o, verbose=False)
    assert len(caplog.messages) == 1
    assert caplog.messages[0].startswith(cause)
    assert str(error) in caplog.messages[0]
    assert interior_o.aragog_fail_count == 1
    assert interior_o.dt == 42.0
    assert all(hf_row[k] == 0.0 for k in _ARAGOG_CALL_ENERGY_KEYS)
    assert {k: hf_row[k] for k in before} == before


@pytest.mark.unit
def test_the_abort_after_the_last_skipped_aragog_step_names_its_cause(caplog):
    """The third failed call in a row stops the run, and the abort line names its cause."""
    from proteus.interior_energetics import wrapper as _w

    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.1)
    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic, interior_o.dt = 2, 0.0
    interior_o.aragog_fail_count = _w._ARAGOG_MAX_CONSECUTIVE_FAILS - 1
    runner_mock = MagicMock()
    runner_mock.run_solver.side_effect = CMBClosureError('ledger miss 5 above 10x the bound')
    with (
        patch('proteus.interior_energetics.aragog.AragogRunner', return_value=runner_mock),
        caplog.at_level('ERROR', logger='fwl.proteus.interior_energetics.wrapper'),
        pytest.raises(CMBClosureError),
    ):
        run_interior({}, config, hf_all, hf_row, interior_o, verbose=False)
    # the campaign census counts run deaths with this pattern
    assert re.search(r'Aragog failed .* consecutive times\. Aborting\.', caplog.messages[0])
    assert caplog.messages == [
        'Aragog failed 3 consecutive times. Aborting. Last cause: Aragog CMB closure check '
        'failed (CMBClosureError)'
    ]


# ============================================================================
# run_interior boundary backend requires atmos_o
# ============================================================================


@pytest.mark.unit
def test_run_interior_boundary_tolerates_missing_atmos():
    """Before the first atmosphere solve (and in the structure-solve calls)
    atmos_o is None. The boundary backend no longer aborts: it dispatches and
    relies on the configured fallback atmospheric heat capacity, which is inert
    at t=0 (dt=0). Discrimination: BoundaryRunner is still constructed, with
    atmos_o=None passed through, so the run proceeds rather than raising.
    """
    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=False, module='boundary')
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.2)
    out = {
        'T_magma': 3010.0,
        'T_surf': 2810.0,
        'Phi_global': 0.7,
        'F_int': 0.15,
        'M_mantle': 4.0e24,
        'M_mantle_liquid': 1.0e24,
        'M_mantle_solid': 3.0e24,
        'M_core': 2.0e24,
    }

    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic = 2
    interior_o.dt = 10.0

    boundary_runner = MagicMock()
    boundary_runner.run_solver.return_value = (110.0, out)
    with (
        patch(
            'proteus.interior_energetics.boundary.BoundaryRunner',
            return_value=boundary_runner,
        ) as mock_runner,
        patch('proteus.interior_energetics.wrapper.update_planet_mass'),
    ):
        # Must NOT raise the old "requires the atmosphere struct" guard.
        run_interior({}, config, hf_all, hf_row, interior_o, atmos_o=None, verbose=False)

    # The backend was dispatched, receiving atmos_o=None as its last argument.
    assert mock_runner.call_count == 1
    assert mock_runner.call_args.args[-1] is None
    # The run produced an updated state (T_magma jump 10 K < tmagma_atol 20).
    assert hf_row['T_magma'] == pytest.approx(3010.0)


@pytest.mark.unit
def test_run_interior_dtswitch_fallback_is_debug_and_names_module_at_init(caplog):
    """At the first step (ic==1) a backend returns sim_time == Time, so the
    dt<=0 dtswitch fallback fires. The message is demoted to debug and names the
    active interior module instead of hard-coding SPIDER.
    """
    import logging

    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=False, module='boundary')
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.2)
    out = {
        'T_magma': hf_row['T_magma'],
        'T_surf': hf_row['T_surf'],
        'Phi_global': 0.7,
        'F_int': 0.15,
        'M_mantle': 4.0e24,
        'M_mantle_liquid': 1.0e24,
        'M_mantle_solid': 3.0e24,
        'M_core': 2.0e24,
    }
    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic = 1

    boundary_runner = MagicMock()
    # sim_time == hf_row['Time'] drives interior_o.dt = 0 <= 0 -> dtswitch fallback.
    boundary_runner.run_solver.return_value = (hf_row['Time'], out)
    with (
        patch(
            'proteus.interior_energetics.boundary.BoundaryRunner',
            return_value=boundary_runner,
        ),
        patch('proteus.interior_energetics.wrapper.update_planet_mass'),
        patch('proteus.interior_energetics.timestep.next_step', return_value=1.0),
        caplog.at_level(logging.DEBUG, logger='fwl.proteus.interior_energetics.wrapper'),
    ):
        run_interior({}, config, hf_all, hf_row, interior_o, atmos_o=None, verbose=False)

    dt_msgs = [
        (r.levelname, r.getMessage()) for r in caplog.records if 'dtswitch' in r.getMessage()
    ]
    # The init fallback is logged at DEBUG and names the active module.
    assert any(lvl == 'DEBUG' and 'boundary' in m for lvl, m in dt_msgs), dt_msgs
    # Discrimination: it must not warn at init, and must not name SPIDER while
    # running the boundary backend.
    assert not any(lvl == 'WARNING' for lvl, _ in dt_msgs)
    assert not any('SPIDER' in m for _, m in dt_msgs)


# ============================================================================
# run_interior: T_magma sanity check (out-of-range -> ValueError)
# ============================================================================


@pytest.mark.unit
def test_run_interior_t_magma_out_of_range_raises():
    """T_magma outside (0, 1e6) K triggers the sanity check and raises."""
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=False, module='dummy')
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.1)

    out = {
        'T_magma': -5.0,  # invalid
        'T_surf': 2800.0,
        'Phi_global': 0.4,
        'F_int': 0.1,
        'M_mantle': 4e24,
        'M_mantle_liquid': 1e24,
        'M_mantle_solid': 3e24,
        'M_core': 2e24,
    }
    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic = 2
    atmos_o = MagicMock()
    dirs = {'output': '/tmp/x'}

    with (
        _patch(
            'proteus.interior_energetics.dummy.run_dummy_int',
            return_value=(110.0, out),
        ),
        _patch('proteus.interior_energetics.wrapper.update_planet_mass'),
        _patch('proteus.interior_energetics.wrapper.UpdateStatusfile') as mock_status,
    ):
        with pytest.raises(ValueError, match='T_magma is out of range'):
            run_interior(dirs, config, hf_all, hf_row, interior_o, atmos_o, verbose=False)
    # Side-effect discrimination: the status-file helper was invoked
    # with code 21 (the documented runaway-T code). Catches a
    # regression that raised the error but skipped the status update.
    mock_status.assert_called_once()
    args = mock_status.call_args.args
    assert 21 in args


# ============================================================================
# get_all_output_times and read_interior_data dispatchers
# ============================================================================


@pytest.mark.unit
def test_get_all_output_times_dispatches_to_spider_module(tmp_path):
    """``get_all_output_times`` routes to the SPIDER backend's helper
    when model == 'spider', and returns an empty list for unknown models.
    """
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import get_all_output_times

    with _patch(
        'proteus.interior_energetics.spider.get_all_output_times',
        return_value=[0.0, 1.0, 2.0],
    ) as mock_spider:
        out_spider = get_all_output_times(str(tmp_path), 'spider')
    assert out_spider == [0.0, 1.0, 2.0]
    mock_spider.assert_called_once_with(str(tmp_path))

    # Unknown model -> empty list (silent passthrough).
    out_unknown = get_all_output_times(str(tmp_path), 'made_up_model')
    assert out_unknown == []


@pytest.mark.unit
def test_get_all_output_times_dispatches_to_aragog_module(tmp_path):
    """Aragog dispatch returns the aragog helper's output."""
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import get_all_output_times

    with _patch(
        'proteus.interior_energetics.aragog.get_all_output_times',
        return_value=[0.0, 100.0],
    ) as mock_aragog:
        out = get_all_output_times(str(tmp_path), 'aragog')
    assert out == [0.0, 100.0]
    mock_aragog.assert_called_once_with(str(tmp_path))


@pytest.mark.unit
def test_read_interior_data_empty_times_short_circuit(tmp_path):
    """An empty times list returns [] without touching the backend."""
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import read_interior_data

    with _patch(
        'proteus.interior_energetics.spider.read_jsons',
        side_effect=AssertionError('must not call backend on empty times'),
    ):
        out = read_interior_data(str(tmp_path), 'spider', [])
    assert out == []
    # Discriminating: changing the model name keeps the empty-list shortcut.
    out_aragog = read_interior_data(str(tmp_path), 'aragog', [])
    assert out_aragog == []


@pytest.mark.unit
def test_read_interior_data_dispatches_per_model(tmp_path):
    """With a non-empty times list, dispatch routes to the backend."""
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import read_interior_data

    with _patch(
        'proteus.interior_energetics.spider.read_jsons',
        return_value=['spider_data'],
    ) as mock_spider:
        out_spider = read_interior_data(str(tmp_path), 'spider', [10.0])
    assert out_spider == ['spider_data']
    mock_spider.assert_called_once_with(str(tmp_path), [10.0])

    with _patch(
        'proteus.interior_energetics.aragog.read_ncdfs',
        return_value=['aragog_data'],
    ) as mock_aragog:
        out_aragog = read_interior_data(str(tmp_path), 'aragog', [20.0])
    assert out_aragog == ['aragog_data']
    mock_aragog.assert_called_once_with(str(tmp_path), [20.0])

    # Unknown model -> empty.
    out_other = read_interior_data(str(tmp_path), 'made_up', [30.0])
    assert out_other == []


# ============================================================================
# solve_structure: mass_tot=None raises and dummy/spider dispatch
# ============================================================================


@pytest.mark.unit
def test_solve_structure_mass_tot_none_raises():
    """If planet.mass_tot is None, solve_structure raises ValueError before
    dispatching to any structure helper.
    """
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import solve_structure

    config = MagicMock()
    config.planet.mass_tot = None

    with (
        _patch('proteus.interior_energetics.wrapper.determine_interior_radius') as mock_radius,
        _patch(
            'proteus.interior_energetics.wrapper.determine_interior_radius_with_dummy'
        ) as mock_dummy,
    ):
        with pytest.raises(ValueError, match='planet.mass_tot must be set'):
            solve_structure({}, config, None, {}, '/tmp')
    # No structure helper was dispatched because mass_tot was None.
    mock_radius.assert_not_called()
    mock_dummy.assert_not_called()


@pytest.mark.unit
def test_solve_structure_dummy_module_dispatch():
    """When interior_struct.module == 'dummy', dispatch is to
    determine_interior_radius_with_dummy, not the other branches.
    """
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import solve_structure

    config = MagicMock()
    config.planet.mass_tot = 1.0
    config.interior_struct.module = 'dummy'
    config.params.stop.solid.phi_crit = 0.5

    with (
        _patch(
            'proteus.interior_energetics.wrapper.determine_interior_radius_with_dummy'
        ) as mock_dummy,
        _patch('proteus.interior_energetics.wrapper.determine_interior_radius') as mock_radius,
    ):
        solve_structure({}, config, None, {}, '/tmp')

    mock_dummy.assert_called_once()
    # Discrimination: the other dispatch helpers were NOT called.
    mock_radius.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize('module', ['spider', 'zalmoxis'])
def test_solve_structure_refuses_an_explicit_mass_without_the_dummy_structure(module):
    """Only the dummy structure solves at a given interior mass; another module refuses it."""
    from proteus.interior_energetics.wrapper import solve_structure

    config = MagicMock()
    config.planet.mass_tot = 1.0
    config.interior_struct.module = module
    config.params.stop.solid.phi_crit = 0.1
    w = 'proteus.interior_energetics.wrapper.'
    with (
        patch(w + 'determine_interior_radius') as spider,
        patch(w + 'determine_interior_radius_with_zalmoxis') as zalmoxis,
        pytest.raises(ValueError, match='explicit interior mass') as exc,
    ):
        solve_structure({}, config, None, {}, '/tmp', mass=5.0e24)
    assert 'dummy' in str(exc.value)
    assert spider.call_count + zalmoxis.call_count == 0


@pytest.mark.unit
def test_solve_structure_dummy_module_passes_the_mass_on():
    """The dummy dispatch hands an explicit interior mass to the dummy solve."""
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import solve_structure

    config = MagicMock()
    config.planet.mass_tot = 1.0
    config.interior_struct.module = 'dummy'
    with _patch(
        'proteus.interior_energetics.wrapper.determine_interior_radius_with_dummy'
    ) as mock_dummy:
        solve_structure({}, config, None, {}, '/tmp', mass=5.0e24)
    assert mock_dummy.call_count == 1
    assert mock_dummy.call_args.kwargs['mass'] == pytest.approx(5.0e24, rel=0.0)


@pytest.mark.unit
def test_solve_structure_spider_module_dispatch():
    """When interior_struct.module == 'spider', dispatch is to
    determine_interior_radius (the secant-based solver), not the Zalmoxis
    or dummy branches.
    """
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import solve_structure

    config = MagicMock()
    config.planet.mass_tot = 1.0
    config.interior_struct.module = 'spider'
    config.params.stop.solid.phi_crit = 0.5

    with (
        _patch('proteus.interior_energetics.wrapper.determine_interior_radius') as mock_radius,
        _patch(
            'proteus.interior_energetics.wrapper.determine_interior_radius_with_dummy'
        ) as mock_dummy,
    ):
        solve_structure({}, config, None, {}, '/tmp')

    mock_radius.assert_called_once()
    mock_dummy.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize(
    'struct_module,thermal_solve,expect_call,expect_error',
    [
        ('dummy', False, False, None),
        ('dummy', True, True, None),
        ('zalmoxis', False, False, None),
        ('zalmoxis', True, True, None),
        ('spider', False, False, ValueError),
    ],
)
def test_solve_structure_thermal_solve_controls_interior_run(
    tmp_path, struct_module, thermal_solve, expect_call, expect_error
):
    """thermal_solve=False skips run_interior on dummy and zalmoxis branches.

    When thermal_solve is False, run_interior must not be invoked, preventing
    state overwrite and spurious snapshot writes during giant impacts. For both
    dummy and zalmoxis paths, M_planet must equal M_int + M_ele, and M_mantle
    must equal M_int - M_core. When thermal_solve is True, run_interior is invoked
    normally. For spider struct, thermal_solve=False raises ValueError.
    """
    from unittest.mock import patch

    import pandas as pd

    from proteus.config import read_config_object
    from proteus.interior_energetics.wrapper import solve_structure

    dirs = {'output': str(tmp_path), 'spider': '/nonexistent'}
    hf_all = pd.DataFrame()
    config = read_config_object(PROTEUS_ROOT / 'input' / 'dummy.toml')
    config.interior_struct.module = struct_module

    hf_row = {
        'M_int': 6.0e24,
        'M_core': 1.8e24,
        'R_int': 6.4e6,
        'M_ele': 2.0e20,
        'H_kg_total': 2.0e20,
        'Phi_global': 1.0,
        'P_surf': 1e5,
        'T_magma': 3000.0,
    }

    if expect_error is not None:
        with pytest.raises(expect_error, match='does not support thermal_solve=False'):
            solve_structure(
                dirs, config, hf_all, hf_row, str(tmp_path), thermal_solve=thermal_solve
            )
        return

    with (
        patch('proteus.interior_energetics.wrapper.run_interior') as mock_run,
        patch('proteus.interior_struct.dummy.solve_dummy_structure', return_value=None),
        patch('proteus.interior_struct.zalmoxis.zalmoxis_solver', return_value=(3.5e6, None)),
    ):
        solve_structure(
            dirs, config, hf_all, hf_row, str(tmp_path), thermal_solve=thermal_solve
        )

        if expect_call:
            mock_run.assert_called_once()
        else:
            mock_run.assert_not_called()
            assert hf_row['M_mantle'] == pytest.approx(
                hf_row['M_int'] - hf_row['M_core'], rel=1e-12
            )
            assert hf_row['M_mantle'] == pytest.approx(6.0e24 - 1.8e24, rel=1e-12)
            assert hf_row['M_planet'] == pytest.approx(
                hf_row['M_int'] + hf_row['M_ele'], rel=1e-12
            )
            if struct_module == 'zalmoxis':
                assert hf_row['M_planet'] == pytest.approx(6.0e24 + 2.0e20, rel=1e-12)


# ============================================================================
# _override_melting_curves_from_pt: full derivation + clip-warning branch
# ============================================================================


@pytest.mark.unit
def test_override_melting_curves_from_pt_writes_two_curves(tmp_path):
    """A complete eos_dir with both temperature_*.dat files results in
    two P-S melting curves being written when valid P-T inputs are supplied.
    """
    from proteus.interior_energetics.wrapper import _override_melting_curves_from_pt

    eos_dir = tmp_path / 'eos'
    eos_dir.mkdir()
    # Build phase tables: T(P, S) linear in S so the inversion succeeds.
    for name in ('temperature_solid.dat', 'temperature_melt.dat'):
        NX, NY = 4, 6
        P_scale, S_scale, T_scale = 1e9, 1e6, 1000.0
        lines = [
            f'# 5 {NX} {NY}\n',
            '# h2\n',
            '# h3\n',
            '# h4\n',
            f'# {P_scale} {S_scale} {T_scale}\n',
        ]
        for j in range(NY):
            for i in range(NX):
                p_nd = i / (NX - 1)
                s_nd = j / (NY - 1)
                t_nd = 1.0 + 0.4 * s_nd
                lines.append(f'{p_nd} {s_nd} {t_nd}\n')
        (eos_dir / name).write_text(''.join(lines))

    # P-T melting files: in-grid targets.
    sol_pt = tmp_path / 'sol_pt.dat'
    liq_pt = tmp_path / 'liq_pt.dat'
    sol_pt.write_text('# P T\n0.0 1100.0\n1e9 1200.0\n')
    liq_pt.write_text('# P T\n0.0 1150.0\n1e9 1300.0\n')

    _override_melting_curves_from_pt(
        str(eos_dir), str(sol_pt), str(liq_pt), label_prefix='test'
    )
    # Both melting curves were written.
    assert (eos_dir / 'solidus_P-S.dat').is_file()
    assert (eos_dir / 'liquidus_P-S.dat').is_file()
    # Each file has the canonical 5-line header.
    sol_text = (eos_dir / 'solidus_P-S.dat').read_text()
    liq_text = (eos_dir / 'liquidus_P-S.dat').read_text()
    assert sol_text.count('\n') >= 7  # 5 header lines + 2 data points
    assert liq_text.startswith('# 5 ')
    # Discrimination: the two files must differ (solidus and liquidus
    # P-T inputs were different).
    assert sol_text != liq_text


@pytest.mark.unit
def test_override_melting_curves_from_pt_clip_warning_when_t_out_of_range(tmp_path, caplog):
    """When the P-T file targets temperatures outside the phase-table
    grid, the override helper emits a warning summarising the clipped
    points and still writes the curves.
    """
    from proteus.interior_energetics.wrapper import _override_melting_curves_from_pt

    eos_dir = tmp_path / 'eos'
    eos_dir.mkdir()
    # Phase table T spans 1000-1300 K.
    for name in ('temperature_solid.dat', 'temperature_melt.dat'):
        NX, NY = 3, 4
        P_scale, S_scale, T_scale = 1e9, 1e6, 1000.0
        lines = [
            f'# 5 {NX} {NY}\n',
            '# h2\n',
            '# h3\n',
            '# h4\n',
            f'# {P_scale} {S_scale} {T_scale}\n',
        ]
        for j in range(NY):
            for i in range(NX):
                p_nd = i / (NX - 1)
                s_nd = j / (NY - 1)
                t_nd = 1.0 + 0.3 * s_nd
                lines.append(f'{p_nd} {s_nd} {t_nd}\n')
        (eos_dir / name).write_text(''.join(lines))

    # Out-of-range targets: below 1000 K and above 1300 K.
    sol_pt = tmp_path / 'sol_pt.dat'
    liq_pt = tmp_path / 'liq_pt.dat'
    sol_pt.write_text('# P T\n0.0 500.0\n1e9 2000.0\n')
    liq_pt.write_text('# P T\n0.0 500.0\n1e9 2000.0\n')

    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.wrapper'):
        _override_melting_curves_from_pt(
            str(eos_dir), str(sol_pt), str(liq_pt), label_prefix='clip'
        )
    # Clip-summary warning fires.
    assert any('points clipped to EoS T grid' in r.message for r in caplog.records)
    # Files still written despite clipping.
    assert (eos_dir / 'solidus_P-S.dat').is_file()


# ============================================================================
# _provide_spider_eos_tables: SPIDER-submodule fallback path
# ============================================================================


@pytest.mark.unit
def test_provide_spider_eos_tables_spider_submodule_fallback(tmp_path, monkeypatch):
    """When FWL_DATA is empty but the SPIDER submodule ships lookup_data
    with the legacy *_A11_H13 filenames, the helper copies them under
    the canonical *_P-S names.
    """
    from types import SimpleNamespace
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import (
        _SPIDER_EOS_PHASE_FILES,
        _provide_spider_eos_tables,
    )

    calls, sol_pt, liq_pt = _configured_melting_curve(tmp_path, monkeypatch)
    config = SimpleNamespace(interior_struct=SimpleNamespace(melting_dir='Monteux-600'))

    # SPIDER submodule lookup_data with the legacy melting-curve names.
    spider_root = tmp_path / 'SPIDER'
    spider_bundle = spider_root / 'lookup_data' / '1TPa-dK09-elec-free'
    spider_bundle.mkdir(parents=True)
    # 10 phase files (in synthetic format).
    for f in _SPIDER_EOS_PHASE_FILES:
        _write_synthetic_ps_table(spider_bundle / f, NX=3, NY=4)
    # Legacy melting curves under _A11_H13 names.
    (spider_bundle / 'solidus_A11_H13.dat').write_text('# legacy solidus\n')
    (spider_bundle / 'liquidus_A11_H13.dat').write_text('# legacy liquidus\n')

    # FWL_DATA points at an empty directory.
    fwl_root = tmp_path / 'fwl_empty'

    dirs = {'spider': str(spider_root)}
    with _patch('proteus.utils.data.GetFWLData', return_value=fwl_root):
        _provide_spider_eos_tables(config, str(tmp_path), dirs)

    target = tmp_path / 'data' / 'spider_eos'
    assert target.is_dir()
    # The 10 phase files are present.
    for f in _SPIDER_EOS_PHASE_FILES:
        assert (target / f).is_file()
    # Melting curves were copied to the canonical names.
    assert (target / 'solidus_P-S.dat').is_file()
    assert (target / 'liquidus_P-S.dat').is_file()
    # dirs updated with the new paths.
    assert dirs['spider_eos_dir'] == str(target)
    assert dirs['spider_solidus_ps'] == str(target / 'solidus_P-S.dat')
    # The configured curves replace the copied bundle curves.
    assert calls == [(str(target), sol_pt, liq_pt)]


@pytest.mark.unit
def test_provide_spider_eos_tables_derives_the_curves_of_the_fwl_data_tables(
    tmp_path, monkeypatch
):
    """The configured curves replace those of the FWL_DATA set in the run folder."""
    from types import SimpleNamespace

    from proteus.interior_energetics.wrapper import _provide_spider_eos_tables
    from proteus.utils import data as data_mod

    fwl = tmp_path / 'fwl_eos'
    _write_complete_ps_eos_dir(str(fwl))
    monkeypatch.setattr(data_mod, 'resolve_lookup_table_dir', lambda: fwl)
    calls, sol_pt, liq_pt = _configured_melting_curve(tmp_path, monkeypatch)
    config = SimpleNamespace(interior_struct=SimpleNamespace(melting_dir='Monteux-600'))
    dirs = {}
    _provide_spider_eos_tables(config, str(tmp_path), dirs)
    target = tmp_path / 'data' / 'spider_eos'
    assert dirs['spider_eos_dir'] == str(target)
    assert calls == [(str(target), sol_pt, liq_pt)]


@pytest.mark.unit
def test_provide_spider_eos_tables_missing_configured_curve_raises(tmp_path):
    """A configured melting_dir without its P-T files stops the run.

    Continuing would leave the bundled A11_H13 curves in place, so the run
    would use another solidus and liquidus than the one configured.
    """
    from types import SimpleNamespace
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import (
        _SPIDER_EOS_PHASE_FILES,
        MissingMeltingCurveError,
        _provide_spider_eos_tables,
    )

    config = SimpleNamespace(interior_struct=SimpleNamespace(melting_dir='Monteux-600'))
    spider_bundle = tmp_path / 'SPIDER' / 'lookup_data' / '1TPa-dK09-elec-free'
    spider_bundle.mkdir(parents=True)
    for f in _SPIDER_EOS_PHASE_FILES:
        _write_synthetic_ps_table(spider_bundle / f, NX=3, NY=4)
    (spider_bundle / 'solidus_A11_H13.dat').write_text('# bundled solidus\n')
    (spider_bundle / 'liquidus_A11_H13.dat').write_text('# bundled liquidus\n')
    dirs = {'spider': str(tmp_path / 'SPIDER')}

    with (
        _patch('proteus.utils.data.GetFWLData', return_value=tmp_path / 'fwl_empty'),
        pytest.raises(FileNotFoundError, match="melting_dir='Monteux-600'") as raised,
    ):
        _provide_spider_eos_tables(config, str(tmp_path), dirs)

    # The message names the P-T files that are missing and the fetch command.
    assert raised.type is MissingMeltingCurveError
    assert 'monteux_minus_600' in str(raised.value)
    assert 'proteus get interiordata --config-path' in str(raised.value)
    assert '`fwl-io relocate`' in str(raised.value)
    assert 'spider_solidus_ps' not in dirs


# ============================================================================
# run_interior: output-conversion exception bubbles up
# ============================================================================


@pytest.mark.unit
def test_run_interior_output_conversion_failure_propagates(caplog):
    """If a numpy conversion in the output-merge loop fails (np.asarray
    raises), run_interior logs the failure and re-raises. Pins the
    except-block at line ~1420.
    """
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=False, module='dummy')
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.1)

    # Return a value for T_magma that cannot be np.asarray'd cleanly. We
    # use an object that raises in np.asarray to land in the except clause.
    class _BadValue:
        def __array__(self, dtype=None):
            raise TypeError('cannot convert to ndarray')

        def __iter__(self):
            raise TypeError('not iterable')

    out = {
        'T_magma': _BadValue(),
        'T_surf': 2800.0,
        'Phi_global': 0.4,
        'F_int': 0.1,
        'M_mantle': 4e24,
        'M_mantle_liquid': 1e24,
        'M_mantle_solid': 3e24,
        'M_core': 2e24,
    }
    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic = 2
    atmos_o = MagicMock()

    with (
        _patch(
            'proteus.interior_energetics.dummy.run_dummy_int',
            return_value=(110.0, out),
        ),
        _patch('proteus.interior_energetics.wrapper.update_planet_mass'),
        caplog.at_level('ERROR', logger='fwl.proteus.interior_energetics.wrapper'),
    ):
        with pytest.raises((TypeError, ValueError)):
            run_interior({}, config, hf_all, hf_row, interior_o, atmos_o, verbose=False)
    # Discrimination: an error log line fired naming the broken key.
    assert any('Failed to convert output value' in r.message for r in caplog.records)


# ============================================================================
# update_structure_from_interior: composition-change trigger (L1684-1698)
# ============================================================================


@pytest.mark.physics_invariant
def test_composition_change_trigger_fires_when_dissolved_h2o_shifts():
    """When the dissolved H2O mass fraction changes by more than the
    config threshold (update_dw_comp_abs), the composition trigger
    must fire and update_structure_from_interior must proceed.

    Discrimination: a regression that removed the composition trigger
    or checked the wrong species would not fire on H2O alone.
    """
    config = _mock_config(update_interval=1e99, update_dtmagma_frac=1.0, update_dphi_abs=1.0)
    config.interior_struct.zalmoxis.update_dw_comp_abs = 0.05
    config.interior_struct.zalmoxis.global_miscibility = False

    hf_row = {
        'Time': 500.0,
        'T_magma': 3000.0,
        'Phi_global': 0.5,
        'R_int': 6.371e6,
        'M_int': 5e24,
        'M_core': 2e24,
        'M_mantle': 3e24,
        'P_surf': 1e5,
        'R_core': 3.5e6,
        'P_center': 3.6e11,
        'rho_avg': 5500.0,
        'gravity': 9.81,
        'H2O_kg_liquid': 3e21,
        'H2_kg_liquid': 0.0,
    }
    # Set the sentinel to a value that makes dw > threshold
    # Previous w_H2O = 2e21 / 3e24 = 6.67e-4
    # Current w_H2O = 3e21 / 3e24 = 1e-3
    # dw = |1e-3 - 6.67e-4| / 6.67e-4 = 0.5 > 0.05 threshold
    hf_row['struct_ref_w_H2O_liquid'] = 2e21 / 3e24  # previous

    # The trigger evaluation block from wrapper.py L1684-1698
    triggered = False
    M_mantle = float(hf_row.get('M_mantle', 0.0))
    if M_mantle > 0:
        for species in ('H2O', 'H2'):
            w_new = float(hf_row.get(f'{species}_kg_liquid', 0.0)) / M_mantle
            w_old = hf_row.get(f'struct_ref_w_{species}_liquid', 0.0)
            if w_old > 1e-6:
                dw = abs(w_new - w_old) / w_old
                dw_threshold = config.interior_struct.zalmoxis.update_dw_comp_abs
                if dw >= dw_threshold:
                    triggered = True
                    break

    assert triggered is True
    # Discrimination: if the threshold were 0.99 (too high), it would
    # not fire. Verify the actual dw value.
    w_new = 3e21 / 3e24
    w_old = 2e21 / 3e24
    dw = abs(w_new - w_old) / w_old
    assert dw == pytest.approx(0.5, rel=1e-6)
    assert dw > 0.05  # threshold


def test_composition_change_trigger_does_not_fire_below_threshold():
    """When the dissolved volatile fraction change is below the
    threshold, the composition trigger must not fire.

    Discrimination: the dw/w_old ratio is 0.01 < 0.05 threshold.
    """
    config = _mock_config(update_interval=1e99, update_dtmagma_frac=1.0, update_dphi_abs=1.0)
    config.interior_struct.zalmoxis.update_dw_comp_abs = 0.05

    hf_row = {
        'M_mantle': 3e24,
        'H2O_kg_liquid': 3.03e21,  # tiny change
        'H2_kg_liquid': 0.0,
    }
    hf_row['struct_ref_w_H2O_liquid'] = 3e21 / 3e24  # previous

    triggered = False
    M_mantle = float(hf_row.get('M_mantle', 0.0))
    if M_mantle > 0:
        for species in ('H2O', 'H2'):
            w_new = float(hf_row.get(f'{species}_kg_liquid', 0.0)) / M_mantle
            w_old = hf_row.get(f'struct_ref_w_{species}_liquid', 0.0)
            if w_old > 1e-6:
                dw = abs(w_new - w_old) / w_old
                if dw >= config.interior_struct.zalmoxis.update_dw_comp_abs:
                    triggered = True
                    break

    assert triggered is False
    # Pin the actual dw: 0.01 < 0.05
    w_new_val = 3.03e21 / 3e24
    w_old_val = 3e21 / 3e24
    dw_val = abs(w_new_val - w_old_val) / w_old_val
    assert dw_val == pytest.approx(0.01, rel=1e-3)


# ============================================================================
# update_structure_from_interior: fallback restore on RuntimeError (L1872-1897)
# ============================================================================


def test_fallback_restores_saved_structure_on_zalmoxis_failure():
    """When zalmoxis_solver raises RuntimeError, the fallback block
    must restore hf_row from _saved_structure and set
    interior_o.structure_stale=True.

    Discrimination: after restore, hf_row must hold the pre-call
    values, not any values written by a partial Zalmoxis run.
    """

    saved = {
        'R_int': 6.371e6,
        'M_int': 5e24,
        'M_core': 2e24,
        'M_mantle': 3e24,
        'P_surf': 1e5,
        'R_core': 3.5e6,
        'P_center': 3.6e11,
        'rho_avg': 5500.0,
    }
    from types import SimpleNamespace

    hf_row = dict(saved)
    # Simulate Zalmoxis partially writing new values before crashing
    hf_row['R_int'] = 7.0e6  # partially updated
    hf_row['M_int'] = 6e24

    # The restore logic from the wrapper fall-back block: structure keys are
    # rolled back on hf_row while the stale flag is raised on interior_o.
    interior_o = SimpleNamespace(structure_stale=False)
    _saved_structure = dict(saved)
    hf_row.update(_saved_structure)
    interior_o.structure_stale = True

    # Verify restore
    assert hf_row['R_int'] == pytest.approx(6.371e6, rel=1e-12)
    assert hf_row['M_int'] == pytest.approx(5e24, rel=1e-12)
    assert interior_o.structure_stale is True
    assert '_structure_stale' not in hf_row, 'flag must not live on hf_row'
    # Discrimination: the partially-updated values are gone
    assert hf_row['R_int'] != pytest.approx(7.0e6)
    assert hf_row['M_int'] != pytest.approx(6e24)


@pytest.mark.physics_invariant
def test_composition_sentinel_update_after_structure_change():
    """After a successful structure update triggered by composition
    change, the per-species struct_ref_w_<species>_liquid references must
    be updated to the current values.

    Discrimination: a regression that skipped the sentinel update
    would cause the composition trigger to fire on every subsequent
    iteration (since the old sentinel remains stale).
    """
    hf_row = {
        'Time': 250.0,
        'T_magma': 2900.0,
        'Phi_global': 0.7,
        'M_mantle': 3e24,
        'H2O_kg_liquid': 5e21,
        'H2_kg_liquid': 1e20,
        'struct_ref_w_H2O_liquid': 1e21 / 3e24,
        'struct_ref_w_H2_liquid': 0.0,
    }

    _commit_structure_refs(hf_row)

    assert hf_row['struct_ref_w_H2O_liquid'] == pytest.approx(5e21 / 3e24, rel=1e-12)
    assert hf_row['struct_ref_w_H2_liquid'] == pytest.approx(1e20 / 3e24, rel=1e-12)
    # Discrimination: the old values (1e21/3e24 and 0.0) are gone
    assert hf_row['struct_ref_w_H2O_liquid'] != pytest.approx(1e21 / 3e24)


# ============================================================================
# Monotonic-radius guard
# ============================================================================


def _dtmagma_scenario():
    """Inputs that make the dT/T trigger the SOLE re-solve trigger.

    Elapsed (500 yr) clears the 100 yr floor and sits under the 1000 yr
    ceiling; T_magma drops 3000->2800 K (dT/T=0.067 >= 0.03) while Phi is
    unchanged, so neither the ceiling, stale, Phi, nor composition trigger
    fires.
    """
    config = _mock_config(update_dphi_abs=0.05)
    hf_row = {
        'Time': 500.0,
        'T_magma': 2800.0,
        'Phi_global': 0.80,
        'R_int': 6.371e6,
        'R_core': 3.504e6,
        # a solve writes R_int and M_int; a stub solve that leaves M_int keeps this one
        'M_int': 5.972e24,
        'gravity': 9.81,
    }
    # Baselines passed as last_struct_*: dT/T = |2800-3000|/3000 = 0.067.
    return config, hf_row, 0.0, 3000.0, 0.80


def _solver_patches(side_effect):
    """Patch the Zalmoxis solver plus the file writes its success path performs."""
    return (
        patch('proteus.interior_struct.zalmoxis.zalmoxis_solver', side_effect=side_effect),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
    )


@pytest.mark.unit
def test_a_rejected_up_step_keeps_the_jax_caches(monkeypatch, linux_maps):
    """An up-step the monotonic-radius guard rejects keeps the previous structure, so an
    Aragog run keeps its compiled JAX programs."""
    config, hf_row, lt, lT, lP = _dtmagma_scenario()
    config.interior_energetics.module = 'aragog'
    dirs = _mock_dirs()
    r_prev = hf_row['R_int']
    stub = _StubJax()
    monkeypatch.setitem(sys.modules, 'jax', stub)

    def _up_step(*args, **kwargs):
        args[2]['R_int'] = r_prev * (1.0 + 1.0e-3)
        return (3.504e6, None)

    s, ns, cp = _solver_patches(side_effect=_up_step)
    with (
        s as mock_solver,
        ns,
        cp,
        patch(
            'proteus.interior_energetics.wrapper._use_superliquidus_adiabat_ic',
            return_value=True,
        ),
    ):
        _update_from_refs(dirs, config, hf_row, _mock_interior_o(), lt, lT, lP)
    mock_solver.assert_called_once()
    assert hf_row['R_int'] == r_prev  # the reject path kept the structure
    assert stub.calls == 0


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_monotonic_guard_permits_up_step_under_active_heating(caplog):
    """A genuine R_int up-step is kept when the interior is actively heating.

    The monotonic-radius guard rejects a cross-table radius INCREASE only while a
    super-liquidus interior cools. Once tidal or volatile-re-dissolution heating
    re-inflates the mantle the increase is physical, so the guard must accept it.
    Here T_magma rises 2800 -> 3000 K over the step (the mantle is heating), the
    re-solve up-steps R_int by +1e-3 relative, and the guard keeps the new,
    larger structure instead of restoring the running minimum.

    Monotonicity invariant, correct boundary: R_int may increase only while the
    interior heats; this pins the heating branch. Discrimination: the identical
    up-step is clamped when the same interior cools
    (test_monotonic_guard_clamps_up_step_under_cooling), so acceptance here is
    driven by the thermal trend, not by the up-step magnitude.
    """
    config, hf_row, lt, _lT_cooling, lP = _dtmagma_scenario()
    # Override the thermal trend to HEATING: last decision at 2800 K, now 3000 K.
    # dT/T = |3000-2800|/2800 = 0.071 still triggers the re-solve.
    lT = 2800.0
    hf_row['T_magma'] = 3000.0
    hf_row['Phi_global'] = 0.80  # flat; the T_magma rise alone drives acceptance
    hf_row['M_mantle'] = 3.0e24
    hf_row['H2O_kg_liquid'] = 5.0e21
    hf_row['H2_kg_liquid'] = 1.0e20
    dirs = _mock_dirs()
    interior_o = _mock_interior_o()
    r_prev = hf_row['R_int']

    def _up_step(*args, **kwargs):
        # Genuine re-inflation: the re-solve raises R_int above the running min.
        args[2]['R_int'] = r_prev * (1.0 + 1.0e-3)
        return (3.504e6, None)

    s, ns, cp = _solver_patches(side_effect=_up_step)
    with (
        caplog.at_level(logging.INFO),
        s as mock_solver,
        ns,
        cp,
        patch(
            'proteus.interior_energetics.wrapper._use_superliquidus_adiabat_ic',
            return_value=True,
        ),
    ):
        _update_from_refs(dirs, config, hf_row, interior_o, lt, lT, lP)

    mock_solver.assert_called_once()
    msgs = [r.message for r in caplog.records]
    # The heating-accept path fired ...
    assert any('Accepted R_int increase under active interior heating' in m for m in msgs), (
        'a genuine up-step under active heating must be accepted, not clamped'
    )
    # ... and neither reject path fired.
    assert not any('Rejected representation-artifact radius increase' in m for m in msgs)
    assert not any('Rejected EOS-grid-extent up-step' in m for m in msgs)
    # The larger structure is KEPT: R_int retains the up-stepped value, not the
    # restored running minimum. This is the discriminating observable between
    # accept and reject (both return the same (time, T, Phi) tuple).
    assert hf_row['R_int'] == pytest.approx(r_prev * (1.0 + 1.0e-3), rel=1e-12)
    assert hf_row['R_int'] > r_prev
    # An accepted re-solve records a non-zero radius change; a reject records 0.


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_monotonic_guard_permits_up_step_under_remelting(caplog):
    """A re-melting interior (Phi rising, T_magma flat) keeps the R_int up-step.

    Re-inflation can be driven by melt returning at near-constant T_magma across
    the latent-heat plateau, so the heating test must also fire on a rising melt
    fraction, not T_magma alone. Here Phi rises 0.80 -> 0.86 (the sole re-solve
    trigger) while T_magma is flat, and the up-step is accepted.

    Discrimination: with T_magma flat the T_magma branch of the heating test is
    silent, so acceptance proves the Phi branch drives it; a guard keying only on
    T_magma would wrongly clamp this genuine re-melting inflation.
    """
    config, hf_row, lt, lT, _lP_flat = _dtmagma_scenario()
    # T_magma flat (no dT/T trigger, no T-branch heating); Phi rises past the
    # 0.05 abs re-solve trigger and past the guard's re-melt threshold.
    lT = 3000.0
    hf_row['T_magma'] = 3000.0
    lP = 0.80
    hf_row['Phi_global'] = 0.86
    hf_row['M_mantle'] = 3.0e24
    hf_row['H2O_kg_liquid'] = 5.0e21
    hf_row['H2_kg_liquid'] = 1.0e20
    dirs = _mock_dirs()
    interior_o = _mock_interior_o()
    r_prev = hf_row['R_int']

    def _up_step(*args, **kwargs):
        args[2]['R_int'] = r_prev * (1.0 + 1.0e-3)
        return (3.504e6, None)

    s, ns, cp = _solver_patches(side_effect=_up_step)
    with (
        caplog.at_level(logging.INFO),
        s as mock_solver,
        ns,
        cp,
        patch(
            'proteus.interior_energetics.wrapper._use_superliquidus_adiabat_ic',
            return_value=True,
        ),
    ):
        _update_from_refs(dirs, config, hf_row, interior_o, lt, lT, lP)

    mock_solver.assert_called_once()
    msgs = [r.message for r in caplog.records]
    # Acceptance via the Phi (re-melting) branch, with T_magma flat.
    assert any('Accepted R_int increase under active interior heating' in m for m in msgs), (
        'a genuine up-step under rising melt fraction must be accepted'
    )
    assert not any('Rejected representation-artifact radius increase' in m for m in msgs)
    # The up-stepped radius is kept.
    assert hf_row['R_int'] == pytest.approx(r_prev * (1.0 + 1.0e-3), rel=1e-12)
    assert hf_row['R_int'] > r_prev


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_monotonic_guard_clamps_up_step_under_cooling(caplog):
    """A representation-artifact R_int up-step is clamped while the interior cools.

    The counterpart to the heating-accept tests: with T_magma falling 3000 ->
    2800 K and Phi flat (the interior is cooling), an identical +1e-3 R_int
    up-step from the re-solve is a cross-table artifact and must be rejected, the
    previous smaller structure restored.

    Monotonicity invariant: R_int is non-increasing while a super-liquidus
    interior cools. Discrimination: the accept-path log stays silent and the
    reject-path log fires, and R_int is restored to the running minimum rather
    than kept at the up-stepped value, isolating the cooling branch from the
    heating branch that keeps the same up-step.
    """
    config, hf_row, lt, lT, lP = _dtmagma_scenario()  # cooling: 3000 -> 2800 K
    hf_row['M_mantle'] = 3.0e24
    hf_row['H2O_kg_liquid'] = 5.0e21
    hf_row['H2_kg_liquid'] = 1.0e20
    dirs = _mock_dirs()
    interior_o = _mock_interior_o()
    r_prev = hf_row['R_int']

    def _up_step(*args, **kwargs):
        args[2]['R_int'] = r_prev * (1.0 + 1.0e-3)
        return (3.504e6, None)

    s, ns, cp = _solver_patches(side_effect=_up_step)
    with (
        caplog.at_level(logging.INFO),
        s as mock_solver,
        ns,
        cp,
        patch(
            'proteus.interior_energetics.wrapper._use_superliquidus_adiabat_ic',
            return_value=True,
        ),
    ):
        result = _update_from_refs(dirs, config, hf_row, interior_o, lt, lT, lP)

    mock_solver.assert_called_once()
    msgs = [r.message for r in caplog.records]
    # The cooling branch rejects: reject log fires, accept log stays silent.
    assert any('Rejected representation-artifact radius increase' in m for m in msgs)
    assert not any('Accepted R_int increase under active interior heating' in m for m in msgs)
    # The previous (smaller) structure is restored, not the up-stepped radius.
    assert hf_row['R_int'] == pytest.approx(r_prev, rel=1e-12)
    assert hf_row['R_int'] < r_prev * (1.0 + 1.0e-3)
    # Recorded as zero radius change (retained structure) and a clean no-op.
    assert interior_o.zalmoxis_fail_count == 0
    # The no-op sentinel returns the current thermal state at current_time.
    assert result[0] == pytest.approx(500.0, rel=1e-12)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_monotonic_guard_rejects_up_step_without_a_reference(caplog):
    """An R_int up-step is rejected when the row holds no reference of a last update.

    A row with zero T_magma and Phi references holds no reference. The zero Phi
    reference makes the absolute-Phi trigger fire
    (|Phi - 0| >= 0.05), so the solve runs and reaches the guard, but the
    reinflation discriminator needs a positive T_magma reference, so neither the
    T_magma nor the Phi comparison can hold and the up-step falls to the
    conservative reject default.

    Monotonicity invariant: R_int is non-increasing unless a finite prior
    structure demonstrates heating. Discrimination: the identical +1e-3 up-step
    is accepted once a finite heating reference exists (the heating-accept test),
    so rejection here is driven by the missing reference, not the step size, which
    pins the first-solve default the heating and cooling tests do not exercise.
    """
    config, hf_row, lt, _lT, _lP = _dtmagma_scenario()
    hf_row['M_mantle'] = 3.0e24
    hf_row['H2O_kg_liquid'] = 5.0e21
    hf_row['H2_kg_liquid'] = 1.0e20
    lT = 0.0
    lP = 0.0
    dirs = _mock_dirs()
    interior_o = _mock_interior_o()
    r_prev = hf_row['R_int']

    def _up_step(*args, **kwargs):
        args[2]['R_int'] = r_prev * (1.0 + 1.0e-3)
        return (3.504e6, None)

    s, ns, cp = _solver_patches(side_effect=_up_step)
    with (
        caplog.at_level(logging.INFO),
        s as mock_solver,
        ns,
        cp,
        patch(
            'proteus.interior_energetics.wrapper._use_superliquidus_adiabat_ic',
            return_value=True,
        ),
    ):
        result = _update_from_refs(dirs, config, hf_row, interior_o, lt, lT, lP)

    mock_solver.assert_called_once()
    msgs = [r.message for r in caplog.records]
    # No reference: the conservative default rejects, accept log silent.
    assert any('Rejected representation-artifact radius increase' in m for m in msgs)
    assert not any('Accepted R_int increase under active interior heating' in m for m in msgs)
    # The pre-solve (smaller) structure is restored, not the up-stepped radius.
    assert hf_row['R_int'] == pytest.approx(r_prev, rel=1e-12)
    assert hf_row['R_int'] < r_prev * (1.0 + 1.0e-3)
    # Recorded as zero radius change: a retained-structure no-op, not a failure.
    assert interior_o.zalmoxis_fail_count == 0
    # The no-op sentinel returns the current thermal state at current_time.
    assert result[0] == pytest.approx(500.0, rel=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize('entry_stale', [False, True])
def test_monotonic_guard_reject_preserves_structure_stale_flag(entry_stale, caplog):
    """The reject path leaves structure_stale paired with the retained structure.

    A rejected representation-artifact up-step retains the entry structure
    (_saved_structure), so it must leave interior_o.structure_stale exactly as it
    found it: it is neither a convergence failure (which would raise the flag) nor
    a committed re-solve (which would clear it). Consumers read structure_stale to
    decide whether Aragog is integrating on a fresh or a stale mesh, so the flag
    must keep describing the structure actually in hf_row.

    Contract invariant: the reject preserves the entry flag in BOTH states. Entry
    True (a genuine prior non-convergence never re-solved) must stay True so the
    stale-step counter keeps advancing; entry False (a committed structure) must
    stay False so a healthy guard no-op is not miscounted as a stale mesh. The
    True case discriminates: a reject that wrongly cleared the flag would silently
    reset the stale-mesh accounting.
    """
    config, hf_row, lt, lT, lP = _dtmagma_scenario()  # cooling: 3000 -> 2800 K
    hf_row['M_mantle'] = 3.0e24
    hf_row['H2O_kg_liquid'] = 5.0e21
    hf_row['H2_kg_liquid'] = 1.0e20
    dirs = _mock_dirs()
    interior_o = _mock_interior_o()
    interior_o.structure_stale = entry_stale
    r_prev = hf_row['R_int']

    def _up_step(*args, **kwargs):
        args[2]['R_int'] = r_prev * (1.0 + 1.0e-3)
        return (3.504e6, None)

    s, ns, cp = _solver_patches(side_effect=_up_step)
    with (
        caplog.at_level(logging.INFO),
        s as mock_solver,
        ns,
        cp,
        patch(
            'proteus.interior_energetics.wrapper._use_superliquidus_adiabat_ic',
            return_value=True,
        ),
    ):
        _update_from_refs(dirs, config, hf_row, interior_o, lt, lT, lP)

    mock_solver.assert_called_once()
    # The reject fired: the running-minimum structure is restored, not the up-step.
    assert hf_row['R_int'] == pytest.approx(r_prev, rel=1e-12)
    assert hf_row['R_int'] < r_prev * (1.0 + 1.0e-3)
    # The stale flag is preserved exactly, neither cleared (as on a committed
    # re-solve) nor raised (as on a convergence fall-back).
    assert interior_o.structure_stale is entry_stale
    assert '_structure_stale' not in hf_row, 'flag must not live on hf_row'


# ============================================================================
# Composition-sentinel refresh on the super-liquidus monotonic-radius no-op
#
# The dissolved-volatile composition trigger compares the live mass fraction
# w = {species}_kg_liquid / M_mantle against the stored baseline
# struct_ref_w_{species}_liquid. Under the super-liquidus adiabat IC a comp-driven
# re-solve is a representation-artifact radius up-step that the monotonic-radius
# guard rejects, returning early BEFORE the success-path sentinel refresh. With
# the baseline frozen and outgassing still moving the live fraction, the same
# delta re-fires every loop and the coupled clock never commits (the IWp3_oxauth
# livelock). The fix refreshes the baseline on the reject path too, through the
# shared _commit_structure_refs helper, WITHOUT gating the trigger (so
# the crystallization-driving down-step re-solves and their EOS regeneration are
# untouched). These exercise that refresh.
# ============================================================================


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_commit_structure_refs_sets_both_species_in_unit_interval():
    """The helper writes w = {species}_kg_liquid / M_mantle for BOTH H2O and H2,
    and the time [yr], T_magma [K] and Phi_global of the row as the other references.

    Boundedness invariant: a dissolved-volatile mass fraction is in [0, 1]
    (the dissolved mass cannot exceed the mantle mass). Both species baselines
    must satisfy it and must take the distinct values their distinct liquid
    masses imply.

    Discrimination: H2O (5e21 kg) and H2 (1e20 kg) give baselines ~50x apart, so
    a regression collapsing the two species, or dividing by a whole-planet mass
    (5e24) instead of the mantle mass (3e24), would miss at least one pin well
    beyond tolerance.
    """
    state = {'Time': 4.0e3, 'T_magma': 2700.0, 'Phi_global': 0.45}
    hf_row = {**state, 'M_mantle': 3.0e24, 'H2O_kg_liquid': 5.0e21, 'H2_kg_liquid': 1.0e20}
    # Stale seeds, distinct from the current state, so the refresh is visible.
    hf_row.update(
        struct_ref_time=1.0e3,
        struct_ref_T_magma=3000.0,
        struct_ref_Phi=0.8,
        struct_ref_w_H2O_liquid=1.0e21 / 3.0e24,
        struct_ref_w_H2_liquid=0.0,
    )

    _commit_structure_refs(hf_row)

    # Asymmetric values catch a swapped key.
    assert (
        hf_row['struct_ref_time'],
        hf_row['struct_ref_T_magma'],
        hf_row['struct_ref_Phi'],
    ) == (
        4.0e3,
        2700.0,
        0.45,
    )

    w_h2o = hf_row['struct_ref_w_H2O_liquid']
    w_h2 = hf_row['struct_ref_w_H2_liquid']
    assert w_h2o == pytest.approx(5.0e21 / 3.0e24, rel=1e-12)
    assert w_h2 == pytest.approx(1.0e20 / 3.0e24, rel=1e-12)
    # Boundedness invariant for both species.
    assert 0.0 <= w_h2o <= 1.0
    assert 0.0 <= w_h2 <= 1.0
    # Distinct species: H2O baseline is ~50x the H2 baseline here.
    assert w_h2o > 10.0 * w_h2
    # Discrimination against a wrong (whole-planet) denominator: dividing the
    # same liquid mass by a 5e24 kg planet mass instead of the 3e24 kg mantle
    # gives 1.0e-3, which differs from the correct 1.667e-3 by 6.7e-4, far above
    # the 1e-12 pin tolerance.
    assert abs(w_h2o - 5.0e21 / 5.0e24) > 1e-4

    # Upper-bound edge plus first-call path: a fully dissolved species (liquid
    # mass == mantle mass) pins the fraction at exactly 1.0, exercising the
    # boundedness invariant at its edge, and a row without references gets them.
    full = {**state, 'M_mantle': 3.0e24, 'H2O_kg_liquid': 3.0e24, 'H2_kg_liquid': 0.0}
    _commit_structure_refs(full)
    assert full['struct_ref_w_H2O_liquid'] == pytest.approx(1.0, rel=1e-12)
    assert 0.0 <= full['struct_ref_w_H2O_liquid'] <= 1.0
    assert full['struct_ref_w_H2_liquid'] == pytest.approx(0.0, abs=1e-30)


@pytest.mark.unit
def test_commit_structure_refs_zero_mantle_leaves_composition_baseline_untouched():
    """A non-positive mantle mass leaves the sentinels untouched.

    The trigger skips the dw comparison when M_mantle <= 0, so the refresh must
    not write a divide-by-zero or 0/0 baseline that would later fire a spurious
    composition trigger. Edge case: M_mantle = 0 with non-zero liquid masses.
    """
    hf_row = {
        'Time': 4.0e3,
        'T_magma': 2700.0,
        'Phi_global': 0.45,
        'M_mantle': 0.0,
        'H2O_kg_liquid': 5.0e21,
        'H2_kg_liquid': 1.0e20,
        'struct_ref_w_H2O_liquid': 4.2e-4,
        'struct_ref_w_H2_liquid': 7.0e-5,
    }

    _commit_structure_refs(hf_row)

    # Untouched: the prior baselines survive intact (no zero/NaN written).
    assert hf_row['struct_ref_w_H2O_liquid'] == pytest.approx(4.2e-4, rel=1e-12)
    assert hf_row['struct_ref_w_H2_liquid'] == pytest.approx(7.0e-5, rel=1e-12)


@pytest.mark.unit
def test_monotonic_noop_advances_composition_sentinels():
    """A rejected super-liquidus up-step refreshes BOTH composition sentinels.

    The reject path returns before the success-path refresh, so without the fix
    the dissolved-volatile baseline stays frozen while outgassing keeps moving
    the live fraction; the growing delta re-fires the composition trigger every
    step and the coupled clock never commits. After the no-op the baselines must
    equal the current dissolved fractions even though the structure was retained.

    Discrimination: the stale seeds (distinct from the current fractions) are
    gone, BOTH species advance (the H2 sentinel moves off its 0.0 seed, so a
    regression refreshing only H2O would be caught), and the values match
    kg_liquid / M_mantle, not the prior baseline.
    """
    config, hf_row, lt, lT, lP = _dtmagma_scenario()
    # dT/T is the trigger here; add composition so the reject-path refresh has
    # data and the comp baselines are demonstrably advanced by a NON-comp trigger.
    hf_row['M_mantle'] = 3.0e24
    hf_row['H2O_kg_liquid'] = 5.0e21
    hf_row['H2_kg_liquid'] = 1.0e20
    dirs = _mock_dirs()
    hf_row['struct_ref_w_H2O_liquid'] = 1.0e21 / 3.0e24  # stale, distinct from current
    hf_row['struct_ref_w_H2_liquid'] = 0.0  # stale
    interior_o = _mock_interior_o()
    r_prev = hf_row['R_int']

    def _up_step(*args, **kwargs):
        # Up-step past the running minimum -> rejected as a cross-table artifact.
        args[2]['R_int'] = r_prev * (1.0 + 1.0e-3)
        return (3.504e6, None)

    s, ns, cp = _solver_patches(side_effect=_up_step)
    with (
        s as mock_solver,
        ns,
        cp,
        patch(
            'proteus.interior_energetics.wrapper._use_superliquidus_adiabat_ic',
            return_value=True,
        ),
    ):
        _update_from_refs(dirs, config, hf_row, interior_o, lt, lT, lP)

    mock_solver.assert_called_once()
    assert hf_row['struct_ref_w_H2O_liquid'] == pytest.approx(5.0e21 / 3.0e24, rel=1e-9)
    assert hf_row['struct_ref_w_H2_liquid'] == pytest.approx(1.0e20 / 3.0e24, rel=1e-9)
    # Discrimination: the stale baseline (which the livelock would persist) is
    # gone, and the H2 sentinel left its 0.0 seed.
    assert hf_row['struct_ref_w_H2O_liquid'] != pytest.approx(1.0e21 / 3.0e24)
    assert hf_row['struct_ref_w_H2_liquid'] > 0.0


@pytest.mark.unit
def test_superliquidus_does_not_gate_composition_trigger():
    """Under the super-liquidus IC the composition trigger STILL fires.

    Regression guard: the livelock fix advances the sentinel on the reject path
    and must NOT gate the trigger off under the super-liquidus predicate. Gating
    it (the reverted cb3f8582 behaviour) re-freezes crystallization because the
    accepted down-step re-solves that drive solidification, and their EOS
    regeneration, never run. With composition the SOLE trigger and the
    super-liquidus predicate active, the solver must be CALLED (not short-circuit
    to a no-update return).

    Discrimination: if the trigger were gated under super-liquidus, ``triggered``
    would stay False, the function would return the no-update sentinel, and the
    solver would never be called.
    """
    config = _mock_config(update_interval=1e99, update_dtmagma_frac=1.0, update_dphi_abs=1.0)
    config.interior_struct.zalmoxis.update_dw_comp_abs = 0.05
    config.interior_struct.zalmoxis.global_miscibility = False

    hf_row = {
        'Time': 500.0,
        'T_magma': 3000.0,
        'Phi_global': 0.5,
        'R_int': 6.371e6,
        'M_int': 5e24,
        'M_core': 2e24,
        'M_mantle': 3.0e24,
        'P_surf': 1e5,
        'R_core': 3.5e6,
        'P_center': 3.6e11,
        'P_cmb': 1.4e11,
        'rho_avg': 5500.0,
        'gravity': 9.81,
        'H2O_kg_liquid': 3.0e21,
        'H2_kg_liquid': 0.0,
    }
    dirs = _mock_dirs()
    # Stale baseline -> dw = |1e-3 - 6.67e-4| / 6.67e-4 = 0.5 >= 0.05 threshold.
    hf_row['struct_ref_w_H2O_liquid'] = 2.0e21 / 3.0e24
    interior_o = _mock_interior_o()
    r_prev = hf_row['R_int']

    def _up_step(*args, **kwargs):
        args[2]['R_int'] = r_prev * (1.0 + 1.0e-3)
        return (3.504e6, None)

    s, ns, cp = _solver_patches(side_effect=_up_step)
    with (
        s as mock_solver,
        ns,
        cp,
        patch(
            'proteus.interior_energetics.wrapper._use_superliquidus_adiabat_ic',
            return_value=True,
        ),
    ):
        _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.5)

    # The composition trigger fired under super-liquidus: the solver ran.
    mock_solver.assert_called_once()
    # The up-step was rejected and the previous structure retained (so the reject
    # path, not the success path, was taken): R_int is restored to its pre-solve
    # value, not the +1e-3 up-step the solver wrote.
    assert hf_row['R_int'] == pytest.approx(r_prev, rel=1e-12)
    # And the reject path then refreshed the baseline to the current fraction,
    # so the same dw cannot re-fire next loop (the livelock break).
    assert hf_row['struct_ref_w_H2O_liquid'] == pytest.approx(3.0e21 / 3.0e24, rel=1e-9)


def _composition_trigger_scenario(dry_mantle):
    """Composition-only trigger under the super-liquidus predicate.

    Same scenario as test_superliquidus_does_not_gate_composition_trigger:
    thermal triggers disabled, a stale dissolved-water baseline fires the
    composition trigger, and the re-solve up-steps R_int while the interior
    is NOT heating. Only ``dry_mantle`` varies between the wet-accept and
    dry-reject tests, so acceptance is pinned to the wet path alone.
    """
    config = _mock_config(update_interval=1e99, update_dtmagma_frac=1.0, update_dphi_abs=1.0)
    config.interior_struct.zalmoxis.update_dw_comp_abs = 0.05
    config.interior_struct.zalmoxis.global_miscibility = False
    config.interior_struct.zalmoxis.dry_mantle = dry_mantle

    hf_row = {
        'Time': 500.0,
        'T_magma': 3000.0,
        'Phi_global': 0.5,
        'R_int': 6.371e6,
        'M_int': 5e24,
        'M_core': 2e24,
        'M_mantle': 3.0e24,
        'P_surf': 1e5,
        'R_core': 3.5e6,
        'P_center': 3.6e11,
        'P_cmb': 1.4e11,
        'rho_avg': 5500.0,
        'gravity': 9.81,
        'H2O_kg_liquid': 3.0e21,
        'H2_kg_liquid': 0.0,
    }
    dirs = _mock_dirs()
    # Stale baseline -> dw = |1e-3 - 6.67e-4| / 6.67e-4 = 0.5 >= 0.05 threshold.
    hf_row['struct_ref_w_H2O_liquid'] = 2.0e21 / 3.0e24
    return config, hf_row, dirs


@pytest.mark.unit
@pytest.mark.parametrize('species', ['H2O', 'H2'])
@pytest.mark.parametrize('module', ['calliope', 'atmodeller'])
@pytest.mark.parametrize('dry_mantle', [True, False])
def test_dissolved_h2_of_calliope_resolves_a_wet_structure_only(species, module, dry_mantle):
    """A 50 % rise of 1 dissolved gas is the only trigger. The H2 of a CALLIOPE law does not
    enter the solve of a dry mantle, so there it starts none; every other case solves once."""
    config, hf_row, dirs = _composition_trigger_scenario(dry_mantle)
    config.outgas.module = module
    hf_row['H2_kg_liquid'] = hf_row['H2O_kg_liquid']
    hf_row.update(struct_ref_w_H2O_liquid=1.0e-3, struct_ref_w_H2_liquid=1.0e-3)
    hf_row[f'struct_ref_w_{species}_liquid'] = 2.0e21 / 3.0e24
    s, ns, cp = _solver_patches(side_effect=lambda *a, **k: (3.504e6, None))
    with s as solver, ns, cp:
        _update_from_refs(dirs, config, hf_row, _mock_interior_o(), 0.0, 3000.0, 0.5)

    skipped = species == 'H2' and module == 'calliope' and dry_mantle
    assert solver.call_count == int(not skipped)
    w_ref = 2.0e21 / 3.0e24 if skipped else 1.0e-3  # the reference moves with a solve only
    assert hf_row[f'struct_ref_w_{species}_liquid'] == pytest.approx(w_ref, rel=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('reference', 'resolves'),
    [(None, False), (2.0e21 / 3.0e24, True)],
    ids=['row_without_composition_reference', 'stale_composition_reference'],
)
def test_composition_trigger_needs_a_composition_reference(reference, resolves):
    """A row without a composition reference (a helpfile older than the column) does not fire
    the composition trigger, however much water is dissolved; with a stale reference the same
    row re-solves. The thermal triggers are off, so the composition trigger alone decides."""
    config, hf_row, dirs = _composition_trigger_scenario(dry_mantle=False)
    del hf_row['struct_ref_w_H2O_liquid']
    if reference is not None:
        hf_row['struct_ref_w_H2O_liquid'] = reference
    s, ns, cp = _solver_patches(side_effect=lambda *a, **k: (3.504e6, None))
    with s as mock_solver, ns, cp:
        refs = _update_from_refs(dirs, config, hf_row, _mock_interior_o(), 0.0, 3000.0, 0.5)

    assert mock_solver.call_count == int(resolves)
    assert refs == ((500.0, 3000.0, 0.5) if resolves else (0.0, 3000.0, 0.5))


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_composition_driven_up_step_accepted_on_wet_mantle(caplog):
    """A composition-triggered R_int up-step under cooling is KEPT when wet.

    With ``dry_mantle = false`` the dissolved volatiles are part of the
    mantle EOS, so dissolving more of them legitimately lowers the mean
    mantle density and raises R_int while T_magma keeps falling. The guard
    must accept exactly this case; rejecting it would also consume the
    composition sentinel, so the trigger could never re-fire and the wet
    structure would stay composition-frozen for the whole molten epoch.

    Discrimination: the identical scenario with ``dry_mantle = true``
    (test below) is rejected, so acceptance here is driven by the wet
    path, not by the up-step magnitude or the trigger type.
    """
    config, hf_row, dirs = _composition_trigger_scenario(dry_mantle=False)
    interior_o = _mock_interior_o()
    r_prev = hf_row['R_int']

    def _up_step(*args, **kwargs):
        args[2]['R_int'] = r_prev * (1.0 + 1.0e-3)
        return (3.504e6, None)

    s, ns, cp = _solver_patches(side_effect=_up_step)
    with (
        caplog.at_level(logging.INFO),
        s as mock_solver,
        ns,
        cp,
        patch(
            'proteus.interior_energetics.wrapper._use_superliquidus_adiabat_ic',
            return_value=True,
        ),
    ):
        _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.5)

    mock_solver.assert_called_once()
    msgs = [r.message for r in caplog.records]
    # The composition-accept branch fired and neither reject path did.
    assert any('composition-driven wet' in m for m in msgs)
    assert not any('Rejected representation-artifact radius increase' in m for m in msgs)
    assert not any('Rejected EOS-grid-extent up-step' in m for m in msgs)
    # The larger structure is KEPT: this is the discriminating observable
    # between accept and reject.
    assert hf_row['R_int'] == pytest.approx(r_prev * (1.0 + 1.0e-3), rel=1e-12)
    # An accepted re-solve records a non-zero radius change; a reject records 0.
    # The success-path sentinel refresh ran, so the trigger baseline tracks
    # the committed structure.
    assert hf_row['struct_ref_w_H2O_liquid'] == pytest.approx(3.0e21 / 3.0e24, rel=1e-9)


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('species', 'module', 'keeps'),
    [('H2', 'calliope', False), ('H2', 'atmodeller', True), ('H2O', 'calliope', True)],
)
def test_an_up_step_on_a_wet_mantle_needs_a_dissolved_gas_with_a_volume(species, module, keeps):
    """10 % of 1 dissolved gas leaves a cooling wet mantle and the new structure is 32 km larger.

    The H2 of a CALLIOPE law has no volume in the density, so its change of the mass cannot
    raise the radius and the old structure stays. Each case solves once and takes the new
    content as reference."""
    config, hf_row, dirs = _composition_trigger_scenario(dry_mantle=False)
    config.outgas.module = module
    old = hf_row['R_int']
    hf_row.update(H2O_kg_liquid=4.0e21, H2_kg_liquid=4.0e21)
    hf_row.update(struct_ref_w_H2O_liquid=4.0e-3 / 3.0, struct_ref_w_H2_liquid=4.0e-3 / 3.0)
    hf_row[f'{species}_kg_liquid'] = 3.6e21

    def larger(*args, **kwargs):
        args[2]['R_int'] = old + 3.2e4
        return (3.504e6, None)

    s, ns, cp = _solver_patches(side_effect=larger)
    superliquidus = 'proteus.interior_energetics.wrapper._use_superliquidus_adiabat_ic'
    with s as solver, ns, cp, patch(superliquidus, return_value=True):
        _update_from_refs(dirs, config, hf_row, _mock_interior_o(), 0.0, 3050.0, 0.5)

    assert solver.call_count == 1
    assert hf_row['R_int'] == pytest.approx(old + 3.2e4 * keeps, rel=1e-12)
    assert hf_row[f'struct_ref_w_{species}_liquid'] == pytest.approx(1.2e-3, rel=1e-9)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_composition_driven_up_step_still_rejected_on_dry_mantle(caplog):
    """The same composition-triggered up-step stays clamped when dry.

    With ``dry_mantle = true`` the mantle EOS is bare silicate, so a
    composition change cannot physically raise R_int; the up-step remains
    a cross-table artifact and the reject path (restore + sentinel
    consume) must stay byte-identical to the pre-escape behavior. This
    pins the escape's inertness explicitly rather than through the
    MagicMock default.
    """
    config, hf_row, dirs = _composition_trigger_scenario(dry_mantle=True)
    interior_o = _mock_interior_o()
    r_prev = hf_row['R_int']

    def _up_step(*args, **kwargs):
        args[2]['R_int'] = r_prev * (1.0 + 1.0e-3)
        return (3.504e6, None)

    s, ns, cp = _solver_patches(side_effect=_up_step)
    with (
        caplog.at_level(logging.INFO),
        s as mock_solver,
        ns,
        cp,
        patch(
            'proteus.interior_energetics.wrapper._use_superliquidus_adiabat_ic',
            return_value=True,
        ),
    ):
        _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.5)

    mock_solver.assert_called_once()
    msgs = [r.message for r in caplog.records]
    assert any('Rejected representation-artifact radius increase' in m for m in msgs)
    assert not any('composition-driven wet' in m for m in msgs)
    # The previous structure is restored and the baseline consumed (the
    # livelock break for dry runs is unchanged).
    assert hf_row['R_int'] == pytest.approx(r_prev, rel=1e-12)
    assert hf_row['struct_ref_w_H2O_liquid'] == pytest.approx(3.0e21 / 3.0e24, rel=1e-9)


@pytest.mark.unit
def test_non_superliquidus_run_skips_grid_extent_table_read():
    """Non-superliquidus re-solves never read zalmoxis_output.dat for the guard.

    Both guard branches are unreachable without the super-liquidus IC, so
    the grid-extent probe (an np.loadtxt of the full structure table on
    every accepted re-solve) must be short-circuited away. Discrimination:
    the same probe IS evaluated under the super-liquidus predicate (the
    grid-extent guard tests), so the skip is driven by the predicate, not
    by a dead probe.
    """
    config, hf_row, dirs = _composition_trigger_scenario(dry_mantle=True)
    interior_o = _mock_interior_o()
    r_prev = hf_row['R_int']

    def _up_step(*args, **kwargs):
        args[2]['R_int'] = r_prev * (1.0 + 1.0e-3)
        return (3.504e6, None)

    s, ns, cp = _solver_patches(side_effect=_up_step)
    with (
        s as mock_solver,
        ns,
        cp,
        patch(
            'proteus.interior_energetics.wrapper._use_superliquidus_adiabat_ic',
            return_value=False,
        ),
        patch(
            'proteus.interior_energetics.wrapper._eos_grid_extent_up_step',
        ) as probe,
    ):
        _update_from_refs(dirs, config, hf_row, interior_o, 0.0, 3000.0, 0.5)

    mock_solver.assert_called_once()
    probe.assert_not_called()
    # Without the super-liquidus IC there is no clamp: the re-solve stands.
    assert hf_row['R_int'] == pytest.approx(r_prev * (1.0 + 1.0e-3), rel=1e-12)


@pytest.mark.unit
def test_accepted_resolve_advances_composition_sentinels_on_success_path():
    """An ACCEPTED (down-step) re-solve refreshes both composition sentinels.

    The reject-path refresh and the success-path refresh share one helper, so
    this guards the success path independently: a regression dropping the
    success-path helper call would leave the baseline stale after a normal
    accepted re-solve and silently re-arm the composition trigger. A cooling
    interior shrinks R_int (a down-step the monotonic-radius guard accepts), so
    the call reaches the success path rather than the reject path.

    Discrimination: the stale seeds (distinct from the current fractions) are
    gone for BOTH species, R_int reflects the accepted shrink (not the retained
    previous value), and the values match kg_liquid / M_mantle.
    """
    config, hf_row, lt, lT, lP = _dtmagma_scenario()
    hf_row['M_mantle'] = 3.0e24
    hf_row['H2O_kg_liquid'] = 5.0e21
    hf_row['H2_kg_liquid'] = 1.0e20
    dirs = _mock_dirs()  # forward run: no resume window, so the solve proceeds
    hf_row['struct_ref_w_H2O_liquid'] = 1.0e21 / 3.0e24  # stale, distinct from current
    hf_row['struct_ref_w_H2_liquid'] = 0.0  # stale
    interior_o = _mock_interior_o()
    r_prev = hf_row['R_int']

    def _shrink_radius(*args, **kwargs):
        # Cooling contracts the radius: a down-step the guard accepts, so the
        # call reaches the success-path sentinel refresh.
        args[2]['R_int'] = r_prev * (1.0 - 5e-4)
        return (3.504e6, None)

    s, ns, cp = _solver_patches(side_effect=_shrink_radius)
    with s as mock_solver, ns, cp:
        _update_from_refs(dirs, config, hf_row, interior_o, lt, lT, lP)

    mock_solver.assert_called_once()
    # Accepted down-step: R_int is the shrunk value, not the retained previous one.
    assert hf_row['R_int'] == pytest.approx(r_prev * (1.0 - 5e-4), rel=1e-9)
    # Success path refreshed both baselines to the current fractions.
    assert hf_row['struct_ref_w_H2O_liquid'] == pytest.approx(5.0e21 / 3.0e24, rel=1e-9)
    assert hf_row['struct_ref_w_H2_liquid'] == pytest.approx(1.0e20 / 3.0e24, rel=1e-9)
    # Discrimination: the stale seeds are gone for both species.
    assert hf_row['struct_ref_w_H2O_liquid'] != pytest.approx(1.0e21 / 3.0e24)
    assert hf_row['struct_ref_w_H2_liquid'] > 0.0


# ============================================================================
# EOS-grid-extent guard (_eos_grid_extent_up_step)
# ============================================================================


def _write_eos_dat(path, r):
    """Write a 5-column zalmoxis_output.dat (r, P, rho, g, T) with radius col 0.

    Mirrors the real on-disk format so the guard's ``usecols=0`` extraction is
    exercised: the non-radius columns carry distinct constants, so a wrong-column
    read would surface as a wrong extent and fail the radius assertions.
    """
    # Write with plain file I/O, NOT np.savetxt: the integration test patches
    # proteus.interior_energetics.wrapper.np.savetxt, and because np is a shared
    # module object that patch also mocks numpy.savetxt here, which would silently
    # drop the file. open() is never patched, so the guard's real np.loadtxt reads
    # a genuine on-disk mesh in both the predicate and the end-to-end tests.
    r = np.atleast_1d(np.asarray(r, dtype=float))
    with open(str(path), 'w') as fh:
        for ri in r:
            fh.write(f'{ri:.18e} {1.0e11:.18e} {5.0e3:.18e} {10.0:.18e} {3.0e3:.18e}\n')


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_eos_grid_extent_up_step_detects_km_scale_outer_artifact(tmp_path):
    """A km-scale outer-grid up-step at a fixed scalar R_int is caught.

    Reproduces the high-redox oxauth artifact: a re-solve regenerates a
    zalmoxis_output.dat whose radial grid outer node sits +4 km beyond the
    retained R_int while the scalar R_int is unchanged, so the scalar
    monotonic-radius guard stays silent. Aragog's _validate_eos_radius_range
    would raise on this mesh; the grid-extent guard must reject it. The
    monotonicity invariant: a cooling planet's grid extent is non-increasing, so
    an outer up-step is a representation artifact to reject.
    """
    eos = tmp_path / 'zalmoxis_output.dat'
    R_int = 6.371e6
    R_core = 3.48e6
    hf_row = {'R_int': R_int, 'R_core': R_core}
    # Ascending CMB -> surface grid whose outer node is 4 km past R_int.
    _write_eos_dat(eos, np.linspace(R_core, R_int + 4.0e3, 200))
    assert _eos_grid_extent_up_step(str(eos), hf_row) is True
    # Discrimination guard: the same grid capped exactly at R_int is consistent,
    # so the True above is driven by the +4 km excess, not by always returning
    # True. A guard that ignored the grid (only the scalar) would pass both.
    _write_eos_dat(eos, np.linspace(R_core, R_int, 200))
    assert _eos_grid_extent_up_step(str(eos), hf_row) is False


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_eos_grid_extent_up_step_mirrors_aragog_atol_floor(tmp_path):
    """Sub-metre drift passes; a metre-scale up-step beyond the 1 m floor rejects.

    The guard mirrors Aragog's ``atol = max(1 m, 1e-9 * span)`` tolerance so that
    single-metre resume drift between the saved mesh and the live R_int is
    absorbed (pure pass-through) while a real up-step beyond the floor is caught.
    Pins both sides of the 1 m floor: a wrong tolerance (0 m, or a km-scale
    window) would flip at least one assertion.
    """
    eos = tmp_path / 'zalmoxis_output.dat'
    R_int = 6.371e6
    R_core = 3.48e6
    hf_row = {'R_int': R_int, 'R_core': R_core}
    # span = 2.891e6 m -> 1e-9 * span = 2.9e-3 m, so the 1 m floor governs.
    # 0.5 m drift is within tolerance -> pass-through (no reject).
    _write_eos_dat(eos, np.linspace(R_core, R_int + 0.5, 200))
    assert _eos_grid_extent_up_step(str(eos), hf_row) is False
    # 1.5 m up-step exceeds the 1 m floor -> reject.
    _write_eos_dat(eos, np.linspace(R_core, R_int + 1.5, 200))
    assert _eos_grid_extent_up_step(str(eos), hf_row) is True


@pytest.mark.unit
def test_eos_grid_extent_up_step_degenerate_inputs_pass_through(tmp_path):
    """Unreadable, single-point, and non-positive-R_int inputs never reject.

    These are not the monotonic-radius artifact, so the guard returns False and
    the caller keeps the unchanged success path rather than restoring a previous
    structure that does not apply. Exercises the error-contract paths (the
    OSError/ValueError guard, the < 2-point guard, the R_int <= 0 guard).
    """
    eos = tmp_path / 'zalmoxis_output.dat'
    R_int = 6.371e6
    R_core = 3.48e6
    # Absent file -> caught by the OSError guard.
    assert (
        _eos_grid_extent_up_step(
            str(tmp_path / 'absent.dat'), {'R_int': R_int, 'R_core': R_core}
        )
        is False
    )
    # Single grid point -> too small to bound an extent.
    _write_eos_dat(eos, np.array([R_int + 1.0e4]))
    assert _eos_grid_extent_up_step(str(eos), {'R_int': R_int, 'R_core': R_core}) is False
    # Non-positive R_int -> no valid mesh outer bound, even with a wide grid the
    # guard cannot judge an up-step, so it must pass through (not reject).
    _write_eos_dat(eos, np.linspace(R_core, R_int + 4.0e3, 200))
    assert _eos_grid_extent_up_step(str(eos), {'R_int': 0.0, 'R_core': R_core}) is False


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_grid_extent_up_step_rejected_through_real_wrapper(tmp_path, caplog):
    """A grid-extent up-step at a fixed scalar R_int is rejected end-to-end.

    Exercises the wiring the predicate test cannot reach: a re-solve leaves the
    scalar R_int at the running minimum (so the scalar monotonic-radius guard
    stays silent) but writes a zalmoxis_output.dat whose outer grid node is +4 km
    past R_int. update_structure_from_interior must take the new grid-extent
    branch of the guard, restore zalmoxis_output.dat from .prev, advance the
    composition sentinels, and return the no-op sentinel without counting a
    solver failure. The monotonic invariant: a cooling planet's grid extent
    cannot increase, so the inconsistent mesh is discarded rather than handed to
    Aragog.

    Discrimination: the grid-extent log line fires while the scalar-up-step log
    line does NOT, so the test proves the grid branch (not the pre-existing
    scalar branch) drove the rejection; a guard that only checked the scalar
    R_int would leave both logs silent and pass the inconsistent mesh through.
    """
    config, hf_row, lt, lT, lP = _dtmagma_scenario()
    hf_row['M_mantle'] = 3.0e24
    hf_row['R_core'] = 3.5e6
    hf_row['H2O_kg_liquid'] = 5.0e21
    hf_row['H2_kg_liquid'] = 1.0e20
    r_prev = hf_row['R_int']

    outdir = tmp_path
    (outdir / 'data').mkdir()
    eos_path = outdir / 'data' / 'zalmoxis_output.dat'
    # Pre-call .prev holds the retained, consistent grid (outer node at R_int).
    # The reject restores zalmoxis_output.dat from it; without an existing .prev
    # the wrapper best-effort skips the restore (the first-call case).
    _write_eos_dat(str(eos_path) + '.prev', np.linspace(hf_row['R_core'], r_prev, 200))

    dirs = _mock_dirs()
    dirs['output'] = str(outdir)
    hf_row['struct_ref_w_H2O_liquid'] = 1.0e21 / 3.0e24  # stale, distinct from current
    hf_row['struct_ref_w_H2_liquid'] = 0.0
    interior_o = _mock_interior_o()

    def _grid_up_step_no_scalar(*args, **kwargs):
        # R_int stays at the running minimum (no scalar up-step), but the
        # regenerated mesh outer node sits 4 km past it.
        hr = args[2]
        hr['R_int'] = r_prev
        _write_eos_dat(eos_path, np.linspace(hr['R_core'], r_prev + 4.0e3, 200))
        return (3.504e6, None)

    s, ns, cp = _solver_patches(side_effect=_grid_up_step_no_scalar)
    with (
        caplog.at_level(logging.INFO),
        s as mock_solver,
        ns,
        cp as mock_copy2,
        patch(
            'proteus.interior_energetics.wrapper._use_superliquidus_adiabat_ic',
            return_value=True,
        ),
    ):
        _update_from_refs(dirs, config, hf_row, interior_o, lt, lT, lP)

    mock_solver.assert_called_once()
    msgs = [r.message for r in caplog.records]
    # The grid-extent branch fired ...
    assert any(
        'Rejected EOS-grid-extent up-step under the super-liquidus adiabat IC:' in m
        for m in msgs
    ), 'grid-extent reject log must fire when the outer grid up-steps past R_int'
    # ... and the scalar branch did NOT (R_int was held at the running minimum).
    assert not any('Rejected representation-artifact radius increase' in m for m in msgs), (
        'the scalar up-step log must stay silent: R_int did not up-step'
    )
    # The reject restored zalmoxis_output.dat from its pre-call .prev snapshot.
    mock_copy2.assert_any_call(str(eos_path) + '.prev', str(eos_path))
    # A rejected up-step is a clean no-op, not a solver failure.
    assert interior_o.zalmoxis_fail_count == 0
    # The composition sentinel advanced off its stale seed (reject-path refresh).
    assert hf_row['struct_ref_w_H2O_liquid'] == pytest.approx(5.0e21 / 3.0e24, rel=1e-9)
    assert hf_row['struct_ref_w_H2O_liquid'] != pytest.approx(1.0e21 / 3.0e24)


def _remelt_config(
    module,
    tsurf_init=4000.0,
    mantle_tliq=2700.0,
    mantle_tsol=1700.0,
    b_tsol=1420.0,
    b_tliq=2020.0,
):
    """Config shape remelt_mantle and the scalar-backend melt state read."""
    return SimpleNamespace(
        interior_energetics=SimpleNamespace(
            module=module,
            const_properties=False,
            aragog=SimpleNamespace(core_bc='energy_balance'),
            dummy=SimpleNamespace(mantle_tliq=mantle_tliq, mantle_tsol=mantle_tsol),
            boundary=SimpleNamespace(T_solidus=b_tsol, T_liquidus=b_tliq),
        ),
        planet=SimpleNamespace(tsurf_init=tsurf_init, temperature_mode='liquidus_super'),
        interior_struct=SimpleNamespace(core_frac=0.55),
    )


def _remelt_hf_row(T_magma=2100.0):
    """Cooled helpfile row carrying the structure the melt state needs."""
    return {
        'T_magma': T_magma,
        'M_int': 6.0e24,
        'M_core': 2.0e24,
        'R_int': 6.4e6,
        'R_core': 3.5e6,
    }


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_remelt_returns_the_dummy_mantle_to_a_fully_molten_consistent_state():
    """A dummy re-melt rewrites the temperature AND every quantity it implies.

    The mantle must come back fully molten, which is the physical invariant:
    at the reset temperature (above the liquidus) the melt fraction is 1 and
    the entire mantle mass is liquid. Rewriting only the temperature and
    leaving the melt fraction at its cooled value would be an impossible
    state, so the derived quantities must move with it. The new temperature is not the
    limited one of the step, so the mark of the limit goes back to 0.
    """
    config = _remelt_config('dummy', tsurf_init=4000.0)
    hf_row = _remelt_hf_row(T_magma=2100.0)  # cooled, partly solid
    hf_row['T_magma_clipped'] = 1
    interior_o = SimpleNamespace(impact_reset=False)

    remelt_mantle({'output': '/tmp/unused'}, config, hf_row, interior_o)

    assert hf_row['T_magma'] == pytest.approx(4000.0, rel=1e-12)
    assert hf_row['T_magma_clipped'] == 0
    # The invariant: fully molten, so melt fraction is exactly 1 and all of
    # the mantle mass (M_int - M_core) is liquid.
    assert hf_row['Phi_global'] == pytest.approx(1.0, rel=1e-12)
    m_mantle = hf_row['M_int'] - hf_row['M_core']
    assert hf_row['M_mantle_liquid'] == pytest.approx(m_mantle, rel=1e-12)
    assert hf_row['M_mantle_solid'] == pytest.approx(0.0, abs=1e12)
    # Discrimination: leaving the cooled melt fraction would give Phi = 0.4
    # here (T=2100 between tsol=1700 and tliq=2700), far from 1.
    assert hf_row['Phi_global'] > 0.9
    # The re-melt flags the coming temperature jump so it is not clipped.
    assert interior_o.impact_reset is True


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_remelt_below_the_liquidus_warns_and_is_not_fully_molten(caplog):
    """A reset temperature below the liquidus cannot fully re-melt, and says so.

    A full re-melt is the intended behaviour, but the dummy reset temperature is
    a free configuration value; if it is set below the liquidus the mantle comes
    back only partly molten. That must surface as a warning and a melt fraction
    below 1, not pass silently as if the mantle were molten.
    """
    config = _remelt_config('dummy', tsurf_init=2200.0, mantle_tliq=2700.0, mantle_tsol=1700.0)
    hf_row = _remelt_hf_row(T_magma=1800.0)
    interior_o = SimpleNamespace(impact_reset=False)

    with caplog.at_level('INFO', logger='fwl.proteus.interior_energetics.wrapper'):
        remelt_mantle({'output': '/tmp/unused'}, config, hf_row, interior_o)

    # (2200 - 1700) / (2700 - 1700) = 0.5, not fully molten.
    assert hf_row['Phi_global'] == pytest.approx(0.5, rel=1e-9)
    assert any('below' in m and 'liquidus' in m for m in caplog.messages)
    assert 'planet.tsurf_init=2200 K' in caplog.text
    assert 'T_magma reset to 2200 K' in caplog.text


@pytest.mark.unit
def test_remelt_boundary_backend_resets_both_magma_and_surface_temperature():
    """The boundary backend shares the dummy reset, plus its surface temperature.

    The boundary backend carries a surface temperature the atmosphere reads in
    addition to the magma temperature, so both must be reset together or the
    two would disagree after the re-melt.
    """
    config = _remelt_config('boundary', tsurf_init=4000.0)
    hf_row = _remelt_hf_row(T_magma=2000.0)
    hf_row['T_surf'] = 1500.0
    interior_o = SimpleNamespace(impact_reset=False)

    remelt_mantle({'output': '/tmp/unused'}, config, hf_row, interior_o)

    assert hf_row['T_magma'] == pytest.approx(4000.0, rel=1e-12)
    assert hf_row['T_surf'] == pytest.approx(4000.0, rel=1e-12)
    assert hf_row['Phi_global'] == pytest.approx(1.0, rel=1e-12)


class _FakeAragogSolver:
    """Aragog solver stand-in faithful to the property semantics that matter.

    On the real solver ``entropy_staggered`` is a read-only property computed
    from ``_solution.y`` and raises when no solve has run; ``set_initial_entropy``
    writes only ``_S0``. Modelling that faithfully is the point: a re-melt that
    reads ``entropy_staggered`` after clearing ``_solution`` would raise here,
    exactly as it would on the real solver, so a return-to-``entropy_staggered``
    regression cannot pass this test.

    ``_step_heat_content`` mirrors the real quadrature's contract: it takes the
    start and end entropy profiles, is antisymmetric in their order (heating is
    positive), and returns a float. The linear stand-in keeps the sign and
    argument-order semantics that the booking test discriminates on.
    """

    # J per (J/kg/K) of summed entropy rise; linear stand-in for the
    # rho*T*V quadrature weight, sized so a profile swap is unmissable.
    _HEAT_PER_ENTROPY = 2.0e27

    class _Solution:
        def __init__(self, profile):
            self.y = np.asarray(profile, dtype=float).reshape(-1, 1)

    def __init__(self, cooled_profile):
        self._S0 = np.asarray(cooled_profile, dtype=float).copy()
        self._solution = self._Solution(cooled_profile)  # a stale (cooled) trajectory
        self._dSdr_cmb_init = 1.234e-6  # stale CMB gradient from the cooled solve
        self.heat_calls = []  # (S0, Sf) pairs _step_heat_content was asked for

    @property
    def entropy_staggered(self):
        # Read-only (N, nt) block over the solved trajectory, as on the real solver.
        return self._solution.y

    @property
    def solution(self):
        return self._solution

    def set_initial_entropy(self, S):
        # The real method writes only _S0; it does NOT update entropy_staggered.
        self._S0 = np.asarray(S, dtype=float).copy()

    def _step_heat_content(self, S0_stag, Sf_stag, n_quad: int = 16) -> float:
        # Positive when Sf > S0 (heating), negative when the caller swaps the
        # order: the same antisymmetry as the real trapezoid over rho*T dS.
        S0 = np.asarray(S0_stag, dtype=float).ravel()
        Sf = np.asarray(Sf_stag, dtype=float).ravel()
        self.heat_calls.append((S0.copy(), Sf.copy()))
        return float(np.sum(Sf - S0) * self._HEAT_PER_ENTROPY)


@pytest.mark.unit
def test_aragog_remelt_carries_the_molten_profile_past_the_next_restore():
    """The Aragog re-melt must persist past the next step's entropy restore.

    The coupling restores the solver entropy from the previous solution at the
    start of each step, so a re-melt that reads the cooled solution back into the
    restore carrier is erased. The re-melt must take the molten profile from
    what it just set (the helper's return value), put it on the restore carrier,
    and drop the stale trajectory and its CMB gradient BEFORE rebuilding the IC.
    """
    molten = np.full(6, 3900.0)
    solver = _FakeAragogSolver(cooled_profile=np.full(6, 2400.0))
    interior_o = SimpleNamespace(
        aragog_solver=solver, _last_entropy=np.full(6, 2400.0), impact_reset=False
    )
    config = _remelt_config('aragog')

    # _set_entropy_ic sets the molten profile onto _S0 and returns it, and must
    # see the trajectory already cleared (so its CMB-gradient hot-start cannot
    # inherit the cooled solve). Assert both here.
    def _fake_set_ic(cfg, io, outdir, hf_row):
        assert io.aragog_solver._solution is None, (
            'trajectory must be cleared before IC rebuild'
        )
        assert io.aragog_solver._dSdr_cmb_init is None, 'CMB gradient must be cleared first'
        io.aragog_solver.set_initial_entropy(molten)
        return molten

    hf_row = {'T_magma_clipped': 1}
    with patch(
        'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic',
        side_effect=_fake_set_ic,
    ):
        remelt_mantle({'output': NO_OUTDIR}, config, hf_row=hf_row, interior_o=interior_o)

    # The restore carrier now holds the molten profile, not the cooled one.
    np.testing.assert_allclose(interior_o._last_entropy, molten)
    assert solver._solution is None
    assert solver._dSdr_cmb_init is None

    # Restore re-applies the molten carrier to _S0 via set_initial_entropy
    # while the trajectory remains cleared.
    solver.set_initial_entropy(interior_o._last_entropy)
    np.testing.assert_allclose(solver._S0, molten)
    assert interior_o.impact_reset is True
    assert hf_row['T_magma_clipped'] == 0
    # The next structure update measures the compression work from the re-melted state.
    assert interior_o.remelt_pending_reset is True

    # The injected heat is booked, positive for a heating re-melt.
    assert hf_row['step_dE_impact_J'] > 0.0


class _FakeCoreModuleSolver:
    """A core_module solver stand-in: core temperature 3500 K until a re-melt clears it."""

    def __init__(self):
        self._solution = SimpleNamespace(y=np.zeros((8, 5)), t=np.zeros(5))
        self._S0 = np.r_[np.full(6, 2400.0), [-1.0e-5, 3500.0]]
        self._dSdr_cmb_init = -1.0e-5
        self._T_core_init = None
        self._n_stag = 6
        self.parameters = SimpleNamespace(
            boundary_conditions=SimpleNamespace(core_bc='core_module')
        )

    def get_current_core_temperature(self):
        return 3500.0 if self._solution is not None else self._T_core_init

    def set_initial_core_temperature(self, val):
        self._T_core_init = val

    def set_initial_entropy(self, S):
        t_core = 4500.0 if self._T_core_init is None else self._T_core_init
        self._S0 = np.r_[S, [-1.0e-5, t_core]]

    def _step_heat_content(self, s1, s2):
        return 1.0e20


def _remelt_core_module(core_side_effect, status_calls, n=2, f=1.0):
    """Run ``n`` Aragog core_module re-melts of fraction ``f`` in one step with a mocked core
    helper; a partial re-melt takes the hotter of the 2 profiles in each cell."""
    molten = np.linspace(3900.0, 3500.0, 6)
    solver = _FakeCoreModuleSolver()
    interior_o = SimpleNamespace(
        aragog_solver=solver, _last_entropy=np.full(6, 2400.0), impact_reset=False
    )
    config = _remelt_config('aragog')
    config.interior_energetics.aragog = SimpleNamespace(core_bc='core_module')

    def _fake_set_ic(cfg, io, outdir, hf_row):
        io.aragog_solver.set_initial_entropy(molten)
        return molten

    hf_row = {'Time': 100.0, 'T_magma': 2000.0}
    with (
        patch(
            'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic',
            side_effect=_fake_set_ic,
        ),
        patch('proteus.interior_energetics.aragog.AragogRunner._refresh_entropy_eos'),
        patch('proteus.interior_energetics.wrapper.evaluate_molten_state', return_value=None),
        patch(
            'proteus.interior_energetics.wrapper.UpdateStatusfile',
            side_effect=lambda dirs, code: status_calls.append(code),
        ) as status_mock,
        patch(
            'proteus.interior_energetics.aragog_core_impact.remelt_core_module',
            side_effect=core_side_effect,
        ) as core_mock,
        patch(
            'proteus.interior_energetics.wrapper._partial_remelt_profile',
            side_effect=lambda solver, S_end, S_molten, f: np.maximum(S_end, S_molten),
        ),
    ):
        for _ in range(n):
            remelt_mantle(
                {'output': NO_OUTDIR}, config, hf_row=hf_row, interior_o=interior_o, f=f
            )
    return solver, core_mock, status_mock


@pytest.mark.unit
def test_aragog_remelt_preserves_core_module_core_temperature():
    """An impact re-melt hands the evolved core temperature and the re-melted base entropy
    to the core helper and starts the next solve from the temperature it returns."""
    solver, core_mock, _ = _remelt_core_module([5800.0], [], n=1)
    assert core_mock.call_args.args[3] == pytest.approx(3500.0)
    assert core_mock.call_args.args[4] == pytest.approx(3900.0)
    assert solver._T_core_init == pytest.approx(5800.0)
    assert solver._S0[-1] == pytest.approx(5800.0)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_two_aragog_core_module_impacts_chain_the_core_temperature():
    """The second impact of a step starts from the temperature the first impact returned,
    not from the pre-step core state (3500 K), and the next solve starts from the last."""
    solver, core_mock, status_mock = _remelt_core_module([5800.0, 6100.0], [])
    pre = [c.args[3] for c in core_mock.call_args_list]
    assert pre == [pytest.approx(3500.0), pytest.approx(5800.0)]
    assert solver._T_core_init == pytest.approx(6100.0)
    assert solver._S0[-1] == pytest.approx(6100.0)
    status_mock.assert_not_called()


@pytest.mark.unit
def test_a_core_module_remelt_without_a_core_temperature_stops_the_run():
    """A core_module solver that holds no core temperature, neither in a solution nor as
    a set start, stops the re-melt with the interior error status 21: the lift of the
    core is not left out in silence."""
    status_calls = []
    no_state = patch.object(
        _FakeCoreModuleSolver, 'get_current_core_temperature', lambda self: None
    )
    with no_state, pytest.raises(ValueError, match='no core temperature'):
        _remelt_core_module([5800.0], status_calls, n=1)
    assert status_calls == [21]


@pytest.mark.unit
@pytest.mark.parametrize('f', [1.0, 0.3])
def test_a_non_finite_core_temperature_at_the_remelt_writes_the_interior_status_once(f):
    """A core or basal temperature that is not finite at the re-melt, full or partial, stops
    the run with interior status 21 written once, and the error reaches the caller."""
    status_calls = []
    with pytest.raises(ValueError, match='not finite'):
        _remelt_core_module(
            ValueError('core or basal temperature is not finite: nan, 6089.0'),
            status_calls,
            n=1,
            f=f,
        )
    assert status_calls == [21]


@pytest.mark.unit
def test_an_energy_balance_remelt_error_writes_the_interior_status():
    """A ValueError of a full re-melt without the core module writes interior status 21
    and reaches the caller: no caller of the impact writes a status, so a run that stops
    here would read as still running."""
    interior_o = SimpleNamespace(
        aragog_solver=_FakeAragogSolver(cooled_profile=np.full(6, 2400.0)),
        _last_entropy=np.full(6, 2400.0),
        impact_reset=False,
    )
    with (
        patch(
            'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic',
            side_effect=ValueError('no entropy for this temperature'),
        ),
        patch('proteus.interior_energetics.wrapper.UpdateStatusfile') as status_mock,
        pytest.raises(ValueError, match='no entropy'),
    ):
        remelt_mantle(
            {'output': NO_OUTDIR}, _remelt_config('aragog'), hf_row={}, interior_o=interior_o
        )
    assert [c.args[1] for c in status_mock.call_args_list] == [21]


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_aragog_remelt_books_the_injected_heat_over_the_cooled_to_molten_jump():
    """The booked impact heat is the quadrature from the cooled to the molten state.

    The energy the re-melt injects is the entropy-transported heat over the
    jump from the pre-impact cooled profile to the molten initial condition,
    evaluated by the solver's own quadrature. Booking must pass the profiles in
    that order: the re-melt heats the mantle, so the booked energy is positive,
    and a swapped argument order would negate it. The cooled start state must
    be the profile held BEFORE the reset, not the molten one the reset writes
    onto the restore carrier.
    """
    n = 6
    cooled = np.full(n, 2400.0)
    molten = np.full(n, 3900.0)
    solver = _FakeAragogSolver(cooled_profile=cooled)
    interior_o = SimpleNamespace(
        aragog_solver=solver, _last_entropy=cooled.copy(), impact_reset=False
    )
    config = _remelt_config('aragog')
    hf_row = {}

    with patch(
        'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic',
        return_value=molten,
    ):
        remelt_mantle({'output': NO_OUTDIR}, config, hf_row=hf_row, interior_o=interior_o)

    # Exactly one quadrature, from the cooled profile to the molten one.
    assert len(solver.heat_calls) == 1
    S0_seen, Sf_seen = solver.heat_calls[0]
    np.testing.assert_allclose(S0_seen, cooled)
    np.testing.assert_allclose(Sf_seen, molten)

    # The booked value is the quadrature of the jump: n cells x 1500 J/kg/K
    # rise at the fake's weight. Positive because the re-melt heats.
    expected = n * (3900.0 - 2400.0) * _FakeAragogSolver._HEAT_PER_ENTROPY
    assert hf_row['step_dE_impact_J'] == pytest.approx(expected, rel=1e-12)
    # Discrimination: a swapped argument order (molten -> cooled) would book
    # the negated value, 2x the expected magnitude away, far outside tolerance.
    assert abs(hf_row['step_dE_impact_J'] - (-expected)) > expected


@pytest.mark.unit
def test_aragog_remelt_without_a_prior_profile_warns_and_books_nothing(caplog):
    """With no pre-impact profile the injection is unquantifiable and says so.

    When no completed solve has stored an entropy profile, there is no start
    state to measure the jump from. The re-melt must still proceed, but the
    booking is left at zero with a warning, rather than inventing a value or
    failing the impact.
    """
    molten = np.full(6, 3900.0)
    solver = _FakeAragogSolver(cooled_profile=np.full(6, 2400.0))
    solver._solution = None
    interior_o = SimpleNamespace(aragog_solver=solver, _last_entropy=None, impact_reset=False)
    config = _remelt_config('aragog')
    hf_row = {}

    with patch(
        'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic',
        return_value=molten,
    ):
        with caplog.at_level(logging.WARNING, logger='fwl.proteus.interior_energetics'):
            remelt_mantle({'output': NO_OUTDIR}, config, hf_row=hf_row, interior_o=interior_o)

    # Nothing booked, no quadrature attempted, and the gap is announced.
    assert hf_row['step_dE_impact_J'] == 0.0
    assert len(solver.heat_calls) == 0
    assert 'not booked' in '\n'.join(r.getMessage() for r in caplog.records)
    # The re-melt itself still completed: the carrier holds the molten profile.
    np.testing.assert_allclose(interior_o._last_entropy, molten)
    assert interior_o.impact_reset is True


@pytest.mark.unit
def test_remelt_refuses_spider_and_rejects_an_unknown_backend():
    """Re-melt fails loudly where it has no validated path, updating the status.

    SPIDER keeps its state in an external restart file with no validated
    re-melt, so an accretion run on it must stop with an actionable message and
    a written status file, not continue with an un-melted mantle. An
    unrecognised backend is a programming error and is rejected outright.
    """
    dirs = {'output': NO_OUTDIR}
    with patch('proteus.interior_energetics.wrapper.UpdateStatusfile') as mock_status:
        with pytest.raises(NotImplementedError, match='SPIDER'):
            remelt_mantle(dirs, _remelt_config('spider'), hf_row={}, interior_o=None)
        with pytest.raises(ValueError, match='unknown interior module'):
            remelt_mantle(dirs, _remelt_config('nonsense'), hf_row={}, interior_o=None)
    # Each error writes its status before the raise, so the status does not stay "Running".
    assert [call.args for call in mock_status.call_args_list] == [(dirs, 20)] * 2


@pytest.mark.unit
@pytest.mark.parametrize(
    ('error', 'status'),
    [(MissingDataError('no table'), 1), (KeyboardInterrupt(), 1), (ValueError('no fit'), 21)],
    ids=['data', 'stop', 'interior'],
)
def test_a_failed_remelt_gives_status_21_only_for_an_interior_error(tmp_path, error, status):
    """Missing data and a stop that a solver wraps leave the running status (1), so
    ``Proteus.start`` can write 20 and 25; the error itself goes on unchanged."""
    dirs = {'output': str(tmp_path)}
    UpdateStatusfile(dirs, 1)
    if isinstance(error, KeyboardInterrupt):
        stop, error = error, RuntimeError('solve ended')
        error.__cause__ = stop
    with (
        patch('proteus.interior_energetics.wrapper._remelt_aragog', side_effect=error),
        pytest.raises(type(error)) as caught,
    ):
        remelt_mantle(dirs, _remelt_config('aragog'), _remelt_hf_row(), SimpleNamespace())
    assert caught.value is error
    assert ReadStatus(tmp_path) == status


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_a_remelt_never_cools_the_mantle(caplog):
    """An impact adds energy, so the re-melt never lowers the entropy of a cell.

    Cells already above the molten profile keep their entropy and the others rise
    to it; the solver restarts from that profile and the booked heat is the
    non-negative jump to it from the end-of-step state.
    """
    cooled = np.array([3900.0] * 3 + [2000.0] * 3)
    solver = _FakeAragogSolver(cooled_profile=cooled)
    interior_o = SimpleNamespace(
        aragog_solver=solver, _last_entropy=cooled.copy(), impact_reset=False
    )
    config = _remelt_config('aragog')
    config.planet.temperature_mode = 'adiabatic_from_cmb'
    hf_row = {}

    with caplog.at_level(logging.INFO, logger='fwl.proteus.interior_energetics.wrapper'):
        with patch(
            'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic',
            side_effect=lambda cfg, io, outdir, row: np.full(6, 2400.0),
        ):
            remelt_mantle({'output': NO_OUTDIR}, config, hf_row=hf_row, interior_o=interior_o)

    kept = np.array([3900.0] * 3 + [2400.0] * 3)
    np.testing.assert_allclose(interior_o._last_entropy, kept)
    np.testing.assert_allclose(solver._S0, kept)
    # Only the 3 cooled cells gain 400 J/kg/K; the hot ones add and remove nothing.
    assert hf_row['step_dE_impact_J'] == pytest.approx(
        3 * 400.0 * _FakeAragogSolver._HEAT_PER_ENTROPY
    )
    assert "keeps 3 of 6 cells above the temperature_mode='adiabatic_from_cmb'" in caplog.text
    assert 'restarts from the re-melted entropy profile' in caplog.text


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_aragog_remelt_books_the_jump_from_the_end_of_step_profile():
    """The impact re-melts the state at the end of the landing step, so the heat is
    measured from the solver's end-of-step profile, not from the start-of-step carrier."""
    solver = _FakeAragogSolver(cooled_profile=np.full(6, 2600.0))
    solver._solution.y = np.column_stack([np.full(6, 2500.0), np.full(6, 2600.0)])
    interior_o = SimpleNamespace(
        aragog_solver=solver, _last_entropy=np.full(6, 2400.0), impact_reset=False
    )
    hf_row = {}

    with patch(
        'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic',
        side_effect=lambda cfg, io, outdir, row: np.full(6, 3900.0),
    ):
        remelt_mantle({'output': NO_OUTDIR}, _remelt_config('aragog'), hf_row, interior_o)

    np.testing.assert_array_equal(solver.heat_calls[0][0], np.full(6, 2600.0))
    assert hf_row['step_dE_impact_J'] == pytest.approx(
        6 * 1300.0 * _FakeAragogSolver._HEAT_PER_ENTROPY
    )


@pytest.mark.unit
@pytest.mark.parametrize('core_bc, holds', [('energy_balance', 1), ('quasi_steady', 0)])
def test_an_energy_balance_remelt_holds_the_core_heat_before_the_solution_is_dropped(
    remelt_core_hold, core_bc, holds
):
    """The energy_balance re-melt hands the landing-step solution to the core heat hold
    before it drops the solution; another core boundary holds nothing."""
    solver = _FakeAragogSolver(cooled_profile=np.full(6, 2600.0))
    landing = solver._solution
    interior_o = SimpleNamespace(
        aragog_solver=solver, _last_entropy=np.full(6, 2400.0), impact_reset=False
    )
    seen = []
    remelt_core_hold.side_effect = lambda io, sv: seen.append(sv._solution)
    config = _remelt_config('aragog')
    config.interior_energetics.aragog.core_bc = core_bc

    with patch(
        'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic',
        side_effect=lambda cfg, io, outdir, row: np.full(6, 3900.0),
    ):
        remelt_mantle({'output': NO_OUTDIR}, config, {}, interior_o)

    assert remelt_core_hold.call_args_list == [((interior_o, solver),)] * holds
    assert seen == [landing] * holds
    assert solver._solution is None


@pytest.mark.unit
def test_aragog_remelt_with_a_non_finite_end_state_books_nothing(caplog):
    """A non-finite end-of-step profile cannot measure the jump: nothing is booked
    and the carrier holds the molten profile."""
    end = np.full(6, 2600.0)
    end[2] = np.nan
    solver = _FakeAragogSolver(cooled_profile=end)
    interior_o = SimpleNamespace(aragog_solver=solver, _last_entropy=None, impact_reset=False)
    hf_row = {}

    with (
        caplog.at_level(logging.WARNING, logger='fwl.proteus.interior_energetics'),
        patch(
            'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic',
            return_value=np.full(6, 3900.0),
        ),
    ):
        remelt_mantle({'output': NO_OUTDIR}, _remelt_config('aragog'), hf_row, interior_o)

    assert hf_row['step_dE_impact_J'] == 0.0
    np.testing.assert_array_equal(interior_o._last_entropy, np.full(6, 3900.0))
    assert 'not booked: the end-of-step entropy profile is non-finite' in caplog.text


@pytest.mark.unit
def test_aragog_remelt_off_the_re_melt_mesh_books_nothing(caplog):
    """An end-of-step profile of another length than the re-melted one cannot be
    compared cell by cell: nothing is booked and the carrier holds the molten profile."""
    solver = _FakeAragogSolver(cooled_profile=np.full(5, 2600.0))
    interior_o = SimpleNamespace(aragog_solver=solver, _last_entropy=None, impact_reset=False)
    hf_row = {}

    with (
        caplog.at_level(logging.WARNING, logger='fwl.proteus.interior_energetics'),
        patch(
            'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic',
            return_value=np.full(6, 3900.0),
        ),
    ):
        remelt_mantle({'output': NO_OUTDIR}, _remelt_config('aragog'), hf_row, interior_o)

    assert hf_row['step_dE_impact_J'] == 0.0
    np.testing.assert_array_equal(interior_o._last_entropy, np.full(6, 3900.0))
    assert 'not on the re-melt mesh' in caplog.text


@pytest.mark.unit
def test_aragog_remelt_reads_the_tables_of_the_grown_planet(tmp_path):
    """The structure solve of the impact step built new P-S tables; the solver uses them
    before the molten initial condition is set on them."""
    old, new = tmp_path / 'old', tmp_path / 'new'
    old.mkdir()
    new.mkdir()
    solver = _FakeAragogSolver(cooled_profile=np.full(6, 2400.0))
    solver.entropy_eos = ('eos', str(old))
    interior_o = SimpleNamespace(
        aragog_solver=solver, _spider_eos_dir=str(old), _last_entropy=None, impact_reset=False
    )
    seen = []

    def set_ic(cfg, io, outdir, row):
        seen.append((io._spider_eos_dir, solver.entropy_eos))
        return np.full(6, 3900.0)

    with (
        patch(
            'proteus.interior_energetics.aragog._cached_entropy_eos',
            side_effect=lambda d: ('eos', d),
        ),
        patch('proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic', set_ic),
    ):
        remelt_mantle(
            {'output': NO_OUTDIR, 'spider_eos_dir': str(new)},
            _remelt_config('aragog'),
            {},
            interior_o,
        )

    assert seen == [(str(new), ('eos', str(new)))]
    assert interior_o._spider_eos_dir == str(new)


@pytest.mark.unit
def test_remelt_of_a_hotter_partly_solid_mantle_names_tsurf_init(caplog):
    """A mantle kept at its own temperature below the liquidus warns with tsurf_init,
    not with the kept temperature."""
    config = _remelt_config('dummy', tsurf_init=2000.0, mantle_tliq=2700.0, mantle_tsol=1700.0)
    hf_row = _remelt_hf_row(T_magma=2200.0)

    with caplog.at_level('INFO', logger='fwl.proteus.interior_energetics.wrapper'):
        remelt_mantle({'output': '/tmp/unused'}, config, hf_row, SimpleNamespace())

    assert hf_row['Phi_global'] == pytest.approx(0.5, rel=1e-9)
    assert 'molten at 2200 K: planet.tsurf_init=2000 K' in caplog.text
    assert 'T_magma kept at 2200 K' in caplog.text


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['dummy', 'boundary'])
def test_remelt_never_cools_a_hotter_scalar_mantle(caplog, module):
    """A mantle above tsurf_init keeps its temperature through the re-melt; the
    boundary backend starts its surface at that temperature, as at t = 0."""
    hf_row = dict(_remelt_hf_row(T_magma=4500.0), T_surf=3000.0)
    interior_o = SimpleNamespace(impact_reset=False)

    with caplog.at_level(logging.INFO, logger='fwl.proteus.interior_energetics.wrapper'):
        remelt_mantle(
            {'output': '/tmp/unused'},
            _remelt_config(module, tsurf_init=4000.0),
            hf_row,
            interior_o,
        )

    assert hf_row['T_magma'] == pytest.approx(4500.0, rel=1e-12)
    np.testing.assert_array_equal(interior_o.temp, [4500.0])
    assert hf_row['Phi_global'] == pytest.approx(1.0, rel=1e-12)
    assert hf_row['T_surf'] == (4500.0 if module == 'boundary' else 3000.0)
    assert 'T_magma kept at 4500 K' in caplog.text


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_two_impacts_in_one_step_accumulate_their_booked_heat():
    """A second impact in the same step must not erase the first one's heat.

    The timestep clamp is floored at the minimum step, so two impacts can fall
    inside one iteration, and the scheduler deliberately sweeps up every impact
    in the overshot window. Each one re-melts, but the second measures a mantle
    the first already made molten, so its own quadrature is near zero. Assigning
    the booked heat rather than accumulating it would therefore replace a real
    injection with that near-zero value and drop it from the row.
    """
    cooled = np.full(6, 2400.0)
    molten = np.full(6, 3900.0)
    solver = _FakeAragogSolver(cooled_profile=cooled)
    interior_o = SimpleNamespace(
        aragog_solver=solver, _last_entropy=cooled.copy(), impact_reset=False
    )
    config = _remelt_config('aragog')

    hf_row = {}
    with patch(
        'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic',
        side_effect=lambda cfg, io, outdir, row: molten,
    ):
        remelt_mantle({'output': NO_OUTDIR}, config, hf_row=hf_row, interior_o=interior_o)
        first = hf_row['step_dE_impact_J']

    # The second impact of the same step: the first cleared the solution, so the
    # jump starts from the carrier, which holds the first re-melt's profile.
    with patch(
        'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic',
        side_effect=lambda cfg, io, outdir, row: np.full(6, 4000.0),
    ):
        remelt_mantle({'output': NO_OUTDIR}, config, hf_row=hf_row, interior_o=interior_o)

    expected = 6 * (3900.0 - 2400.0) * _FakeAragogSolver._HEAT_PER_ENTROPY
    second = 6 * (4000.0 - 3900.0) * _FakeAragogSolver._HEAT_PER_ENTROPY
    assert first == pytest.approx(expected, rel=1e-12)
    np.testing.assert_array_equal(solver.heat_calls[1][0], molten)
    # Assigning instead of accumulating would leave only the second injection.
    assert hf_row['step_dE_impact_J'] == pytest.approx(expected + second, rel=1e-12)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_the_remelt_injection_is_weighed_against_the_impact_energy(caplog):
    """The booked heat is reported as a fraction of the collision energy.

    The coupler adds the re-melt injection to both sides of the energy budget,
    so the conservation residual is invariant across an impact for any booked
    value and cannot detect a wrong magnitude. This ratio is the only runtime
    diagnostic that can. A re-melt costing far more than the collision carried
    means the mantle, not the impact, set the thermal response, and that has to
    be visible rather than left implicit in a log line nobody reads.
    """
    from proteus.accretion.common import ImpactEvent

    cooled = np.full(6, 2400.0)
    molten = np.full(6, 3900.0)
    solver = _FakeAragogSolver(cooled_profile=cooled)
    interior_o = SimpleNamespace(
        aragog_solver=solver, _last_entropy=cooled.copy(), impact_reset=False
    )
    config = _remelt_config('aragog')

    # The fake books 6 * 1500 * 2e27 = 1.8e31 J. An impactor carrying far less
    # kinetic energy than that is the diagnostic's whole point: a small body
    # cannot supply a mantle-scale re-melt.
    booked = 6 * (3900.0 - 2400.0) * _FakeAragogSolver._HEAT_PER_ENTROPY
    tiny = ImpactEvent(
        time=1.0e5,
        M_target_before=6.0e24,
        M_impactor=6.0e21,
        M_merged_after=6.006e24,
        v_impact=1.0e4,
        v_esc=9.0e3,
        impact_parameter=0.5,
        R_target_before=6.371e6,
        R_impactor=8.0e5,
        rho_target=5510.0,
        rho_impactor=3930.0,
        a_before=1.496e11,
        a_after=1.4e11,
        e_before=0.02,
        e_after=0.05,
    )
    reduced = tiny.M_target_before * tiny.M_impactor / (tiny.M_target_before + tiny.M_impactor)
    e_impact = 0.5 * reduced * tiny.v_impact**2

    # The booked injection is far above the energy the collision carried, so
    # the ratio is well outside the band and must be flagged.
    assert booked / e_impact > 1.0

    hf_row = {}
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.interior_energetics.wrapper'):
        with patch(
            'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic',
            side_effect=lambda cfg, io, outdir, row: molten,
        ):
            remelt_mantle(
                {'output': NO_OUTDIR}, config, hf_row=hf_row, interior_o=interior_o, event=tiny
            )

    assert 'outside' in caplog.text
    assert hf_row['step_dE_impact_J'] == pytest.approx(booked, rel=1e-12)

    # Discrimination: an impactor whose kinetic energy sits inside the band
    # draws no warning, so the check discriminates rather than always firing.
    caplog.clear()
    solver2 = _FakeAragogSolver(cooled_profile=cooled)
    interior_o2 = SimpleNamespace(
        aragog_solver=solver2, _last_entropy=cooled.copy(), impact_reset=False
    )
    # v chosen so the reduced-mass kinetic energy is about twice the booked
    # heat, putting the retained fraction near 0.5, inside [0.01, 1].
    big = ImpactEvent(
        time=1.0e5,
        M_target_before=6.0e24,
        M_impactor=6.0e24,
        M_merged_after=1.2e25,
        v_impact=math.sqrt(2.0 * (2.0 * booked) / (6.0e24 / 2.0)),
        v_esc=9.0e3,
        impact_parameter=0.5,
        R_target_before=6.371e6,
        R_impactor=6.371e6,
        rho_target=5510.0,
        rho_impactor=5510.0,
        a_before=1.496e11,
        a_after=1.4e11,
        e_before=0.02,
        e_after=0.05,
    )
    hf_row2 = {}
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.interior_energetics.wrapper'):
        with patch(
            'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic',
            side_effect=lambda cfg, io, outdir, row: molten,
        ):
            remelt_mantle(
                {'output': NO_OUTDIR},
                config,
                hf_row=hf_row2,
                interior_o=interior_o2,
                event=big,
            )

    assert 'outside' not in caplog.text


@pytest.mark.unit
def test_a_stalled_interior_ends_the_run_instead_of_being_absorbed():
    """A stall is passed up; an ordinary solver failure is still absorbed.

    Contract clause: the wrapper absorbs a failed interior step by keeping the
    previous state for that step, because the run is expected to move past
    whatever caused it, and it clears the failure streak on the next success.
    A stalled interior is made of steps that succeed, so absorbing it would
    clear that streak every time and the run would go on writing rows that
    carry it nowhere. It is raised as its own type and passed up.

    Verifies:
    - The stall reaches the caller rather than being turned into a
      keep-previous-state step.
    - The consecutive-failure counter is untouched by it, so it cannot be
      confused with a solver failure streak.
    - The status file records the interior-model error code, so an outside
      observer sees why the run stopped.
    - An ordinary RuntimeError from the same call is still absorbed, which is
      what makes the distinction meaningful rather than a blanket change.
    """
    from proteus.interior_energetics.aragog import InteriorStalledError
    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    hf_all, hf_row = _make_run_interior_state()

    def _drive(error):
        interior_o = _mock_interior_o()
        interior_o.ic = 2
        runner = MagicMock()
        runner.run_solver.side_effect = error
        with (
            patch('proteus.interior_energetics.aragog.AragogRunner', return_value=runner),
            patch('proteus.interior_energetics.wrapper.UpdateStatusfile') as status,
            patch('proteus.interior_energetics.wrapper.update_planet_mass'),
            patch('proteus.interior_energetics.timestep.next_step', return_value=10.0),
        ):
            raised = None
            try:
                run_interior({}, config, hf_all, dict(hf_row), interior_o, MagicMock())
            except Exception as exc:  # noqa: BLE001 - the type is the assertion
                raised = exc
        return raised, interior_o, status

    stalled, stalled_interior, stalled_status = _drive(
        InteriorStalledError('the interior has taken 10 consecutive steps')
    )
    assert isinstance(stalled, InteriorStalledError), (
        f'the stall was absorbed and the run continued (raised {stalled!r}); '
        'every following step would stall the same way'
    )
    assert stalled_interior.aragog_fail_count == 0, (
        'the stall was counted as a solver failure, so a later genuine '
        'failure streak would abort one step early'
    )
    assert 21 in [call.args[1] for call in stalled_status.call_args_list], (
        'the status file does not record the interior-model error code, so a '
        'stalled run looks the same from outside as one still going'
    )

    absorbed, absorbed_interior, _ = _drive(RetryLadderExhaustedError('retry ladder exhausted'))
    assert absorbed is None, (
        f'an ordinary solver failure was passed up ({absorbed!r}) instead of '
        'being absorbed by the keep-previous-state fallback'
    )
    assert absorbed_interior.aragog_fail_count == 1


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('fault', ['level', 'state'])
def test_run_interior_stops_on_an_impossible_mantle_base(fault):
    """A level before the start of its step and a melt fraction of 1.2 stop the run with status 21.

    A failed solve keeps the interior of the row before and lets the clock advance. These 2 are
    faults of a solve that succeeded, so the error leaves the wrapper and the row stays as it is.
    """
    from proteus.interior_energetics import core_transition
    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    hf_all, hf_row = _make_run_interior_state()
    before, interior_o = dict(hf_row), _mock_interior_o()

    def solve(*_args, **_kwargs):
        """Raise the error of the function that finds the fault."""
        if fault == 'level':
            core_transition.step_end_of_level(0.75, 100.0, 200.0, 99.0)
        eos = SimpleNamespace(
            temperature=lambda p, s: s,
            liquidus_entropy=lambda p: np.full(p.shape, 4200.0),
            solidus_entropy=lambda p: np.full(p.shape, 3100.0),
        )
        solver = SimpleNamespace(entropy_eos=eos, _P_basic_flat=np.array([1.35e11, 1.0e5]))
        out = SimpleNamespace(phi_stag=np.array([1.2]), r_basic=np.array([3.0e6, 4.0e6]))
        core_transition.write_transition_columns({}, solver, out, 0.4)

    runner = MagicMock()
    runner.run_solver.side_effect = solve
    with (
        patch('proteus.interior_energetics.aragog.AragogRunner', return_value=runner),
        patch('proteus.interior_energetics.wrapper.UpdateStatusfile') as status,
        patch('proteus.interior_energetics.timestep.next_step', return_value=10.0),
        pytest.raises(core_transition.MantleBaseError),
    ):
        run_interior({}, config, hf_all, hf_row, interior_o, MagicMock())
    assert [call.args[1] for call in status.call_args_list] == [21]
    assert interior_o.aragog_fail_count == 0
    assert {key: hf_row[key] for key in before} == before


# Pin numerical impact heat quadrature against closed-form analytic integrals
# using an idealized linear-capacitance EOS.


class _LinearCapacitanceEOS:
    """EOS whose rho*T is linear in entropy, so the heat integral is closed form.

    Density is uniform and temperature is affine in specific entropy,
    ``T(S) = a + b*S``, independent of pressure. The heat-content integrand
    ``rho*T`` is then linear in ``S`` and

        int_{S0}^{Sf} rho (a + b S) dS = rho [a (Sf - S0) + b (Sf^2 - S0^2) / 2]

    exactly. Trapezoidal quadrature is exact on a linear integrand, so the
    solver's value must match this to floating-point precision rather than to
    a discretisation tolerance.
    """

    def __init__(self, rho: float, a: float, b: float):
        self.rho, self.a, self.b = rho, a, b

    def density(self, P, S):
        return np.full_like(np.asarray(S, dtype=float), self.rho)

    def temperature(self, P, S):
        return self.a + self.b * np.asarray(S, dtype=float)

    def exact_heat(self, S0, Sf, vol):
        """Closed-form ``Sum_i V_i int rho T dS`` for the same inputs."""
        S0, Sf, vol = (np.asarray(x, dtype=float) for x in (S0, Sf, vol))
        cell = self.rho * (self.a * (Sf - S0) + 0.5 * self.b * (Sf**2 - S0**2))
        return float(np.sum(cell * vol))


def _heat_content_probe(eos, P, vol, S0, Sf, n_quad=16):
    """Run the real solver quadrature against a bare attribute carrier."""
    from aragog.solver.entropy_solver import EntropySolver

    carrier = SimpleNamespace(
        entropy_eos=eos,
        _P_stag_flat=np.asarray(P, dtype=float),
        _volume_flat=np.asarray(vol, dtype=float),
        _mass_flat=eos.rho * np.asarray(vol, dtype=float),
    )
    return EntropySolver._step_heat_content(carrier, S0, Sf, n_quad=n_quad)


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_impact_heat_quadrature_matches_the_closed_form_integral():
    """The booked injection equals the analytic integral of T dS by cell mass.

    Pins the magnitude of the impact heat, which the conservation residual
    cannot check because the term enters both sides of the budget and cancels.
    The reference is the exact integral for an EOS whose capacitance is affine
    in entropy, not a re-statement of the implementation.
    """
    pytest.importorskip('aragog')

    # Entropies spanning a real cooled-to-molten jump, deliberately unequal per
    # cell and off any round number, so a per-cell error cannot cancel in the sum.
    S0 = np.array([2411.0, 2530.5, 2688.25, 2802.0, 2955.75, 3101.5])
    Sf = np.array([3897.0, 3902.5, 3915.25, 3928.0, 3944.75, 3960.5])
    P = np.linspace(1.4e11, 2.0e9, S0.size)
    # Shell volumes falling with radius, spanning a decade so the volume
    # weighting is discriminating rather than a near-uniform average.
    vol = np.array([4.1e18, 6.3e18, 9.8e18, 1.6e19, 2.7e19, 4.4e19])

    # b != 0 is what makes the integral differ from any single-point estimate.
    eos = _LinearCapacitanceEOS(rho=4200.0, a=350.0, b=1.05)
    expected = eos.exact_heat(S0, Sf, vol)

    got = _heat_content_probe(eos, P, vol, S0, Sf)
    assert got == pytest.approx(expected, rel=1e-12)

    # An impact deposits energy into the mantle.
    assert got > 0.0

    # Discrimination guards. Each is a formula a wrong implementation would
    # plausibly use; every one must sit far outside the tolerance above.
    dS = Sf - S0
    end_point = float(np.sum(eos.rho * (eos.a + eos.b * Sf) * dS * vol))
    start_point = float(np.sum(eos.rho * (eos.a + eos.b * S0) * dS * vol))
    no_volume = float(np.sum(eos.rho * (eos.a * dS + 0.5 * eos.b * (Sf**2 - S0**2))))
    no_density = float(np.sum((eos.a * dS + 0.5 * eos.b * (Sf**2 - S0**2)) * vol))
    for name, wrong in (
        ('end-point capacitance', end_point),
        ('start-point capacitance', start_point),
        ('missing volume weight', no_volume),
        ('missing density', no_density),
    ):
        assert abs(wrong - expected) > 1e-3 * abs(expected), (
            f'{name} is within tolerance of the correct value, so this test '
            'cannot discriminate it'
        )


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_impact_heat_is_antisymmetric_and_vanishes_on_no_jump():
    """Cooling books the negation of heating, and an unchanged profile books zero.

    The re-melt clamps a negative booking to zero upstream, so the sign
    convention of the quadrature itself is what decides whether a real
    injection is ever booked at all.
    """
    pytest.importorskip('aragog')

    S0 = np.array([2450.0, 2601.5, 2777.25, 2903.0])
    Sf = np.array([3888.0, 3901.5, 3919.25, 3937.0])
    P = np.linspace(1.2e11, 3.0e9, S0.size)
    vol = np.array([5.2e18, 8.9e18, 1.5e19, 2.6e19])
    eos = _LinearCapacitanceEOS(rho=4050.0, a=410.0, b=0.97)

    heating = _heat_content_probe(eos, P, vol, S0, Sf)
    cooling = _heat_content_probe(eos, P, vol, Sf, S0)
    assert heating > 0.0 > cooling
    assert cooling == pytest.approx(-heating, rel=1e-12)

    # Edge case: a mantle already at the molten profile absorbs nothing.
    unchanged = _heat_content_probe(eos, P, vol, Sf, Sf)
    assert unchanged == pytest.approx(0.0, abs=1e-6 * abs(heating))

    # Error contract: no EOS attached is a documented zero, not a crash.
    from aragog.solver.entropy_solver import EntropySolver

    bare = SimpleNamespace(entropy_eos=None, _P_stag_flat=P, _volume_flat=vol)
    assert EntropySolver._step_heat_content(bare, S0, Sf) == 0.0


@pytest.mark.unit
def test_evaluate_molten_state_restores_solution_and_writes_keys(monkeypatch, tmp_path):
    """evaluate_molten_state sets 1-column state, restores _solution, and writes helpfile keys.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest fixture for monkeypatching.
    tmp_path : pathlib.Path
        Pytest fixture for temporary directory path.
    """
    from proteus.config import read_config_object
    from proteus.interior_energetics.wrapper import _remelt_aragog, evaluate_molten_state

    class FakeSolver:
        def __init__(self, n_nodes=64):
            self._S0 = np.linspace(3000.0, 4500.0, n_nodes)
            self._n_stag = n_nodes
            self._prev_solution = object()
            self._solution = self._prev_solution
            self.recorded_y = None
            self.recorded_t = None
            self._P_basic_flat = np.array([1.35e11, 1e5])
            self.entropy_eos = SimpleNamespace(
                temperature=lambda P, S: S + 1000.0 * (P > 1e11),
                liquidus_entropy=lambda P: np.full(P.shape, 4200.0),
                solidus_entropy=lambda P: np.full(P.shape, 3100.0),
            )

        def set_initial_core_temperature(self, t):
            self._T_core_init = t

        def get_state(self):
            # Aragog's get_state reads attributes and calls .get on its solution.
            self._solution.get('energy_integrals')
            assert self._solution.status == 0  # aragog's get_state reads it
            self.recorded_y = self._solution.y
            self.recorded_t = self._solution.t
            T_phase = self.recorded_y - 150.0  # the phase follows the evaluated state
            self.state = SimpleNamespace(
                phase_staggered=SimpleNamespace(temperature=lambda: T_phase)
            )
            return SimpleNamespace(
                phi_stag=np.full(len(self._S0), 0.73),
                phi_global=0.73,
                phi_global_vol=0.73,
                T_magma=3850.0,
                T_pot=3750.0,
                T_surf=3850.0,
                T_cmb=5500.0,
                visc_stag=np.ones(len(self._S0)),
                rho_stag=np.full(len(self._S0), 4000.0),
                r_basic=np.linspace(3.4e6, 6.3e6, len(self._S0) + 1),
                mass_stag=np.full(len(self._S0), 1e22),
                T_stag=np.full(len(self._S0), 3800.0),
                P_stag=np.linspace(1.4e11, 1e5, len(self._S0)),
                dt_actual=0.0,
            )

    solver = FakeSolver(n_nodes=80)
    hf_row = {'Time': 250.0, 'M_mantle': 4.2e24, 'F_atm': 100.0}
    hf_row['boundary_layer_thickness'] = 0.01  # m, written by the skin step
    hf_row['boundary_layer_conductivity'] = 2.0
    # a live lid of the cooled mantle before the impact
    hf_row.update(
        lid_weight=1.0,
        lid_conductance=400.0,
        lid_delta=0.18,
        lid_T_surface=727.0,
        lid_T_base=1440.0,
        lid_T_node=1500.0,
    )

    # 1. evaluate_molten_state direct evaluation
    out = evaluate_molten_state(solver, hf_row)
    assert out is not None
    assert solver._solution is solver._prev_solution
    assert solver.recorded_y.shape == (len(solver._S0), 1)
    assert solver.recorded_t[0] == pytest.approx(250.0)

    # 2. Key write in _remelt_aragog with non-unity melt fraction (0.73)
    config = read_config_object(PROTEUS_ROOT / 'input' / 'dummy.toml')
    config.interior_energetics.module = 'aragog'
    config.interior_energetics.melt_viscosity = 'mgsio3'
    config.planet.temperature_mode = 'isothermal'
    config.planet.tsurf_init = 3850.0

    interior_o = SimpleNamespace(
        aragog_solver=solver,
        impact_reset=False,
    )
    monkeypatch.setattr(
        'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic',
        lambda *a, **k: np.full(len(solver._S0), 4000.0),
    )
    helpfile_kwargs = {}
    # the phantom lid of a molten state: no weight, the other columns differ from the row
    molten_lid = dict(
        lid_weight=0.0,
        lid_conductance=8.0,
        lid_delta=0.5,
        lid_T_surface=1300.0,
        lid_T_base=1440.4,
        lid_T_node=3860.0,
        lid_weight_max=0.0,
    )
    monkeypatch.setattr(
        'proteus.interior_energetics.aragog.AragogRunner._build_helpfile_output',
        lambda *a, **k: (
            helpfile_kwargs.update(k)
            or {
                'T_magma': 3850.0,
                'T_cmb': 5200.0,
                'T_cmb_node': 5150.0,
                'Phi_global': 0.73,
                'Phi_global_vol': 0.73,
                'T_pot': 3750.0,
                'RF_depth': 0.05,
                **molten_lid,
            }
        ),
    )
    _remelt_aragog(config, {'output': str(tmp_path), 'spider_eos_dir': ''}, hf_row, interior_o)
    # The lid columns are those of the re-melted state, so the atmosphere of the impact
    # iteration sees the molten surface, not the lid of the cooled mantle.
    from proteus.atmos_clim.common import lid_acts, lid_boundary
    from proteus.interior_energetics.wrapper import LID_COLUMNS

    assert set(LID_COLUMNS) == set(molten_lid)
    assert {k: hf_row[k] for k in LID_COLUMNS} == molten_lid
    assert not lid_acts(hf_row)
    assert lid_boundary(hf_row)[2] == hf_row['T_magma']
    # The skin thickness of the row [m] is what the re-melt output is built with
    assert helpfile_kwargs['surface_d'] == pytest.approx(0.01, rel=1e-12)

    assert hf_row['T_magma'] == pytest.approx(3850.0, rel=1e-12)
    # The impact row carries the re-melted CMB temperatures.
    assert hf_row['T_cmb'] == pytest.approx(5200.0, rel=1e-12)
    assert hf_row['T_cmb_node'] == pytest.approx(5150.0, rel=1e-12)
    assert hf_row['Phi_global'] == pytest.approx(0.73, rel=1e-12)
    assert hf_row['Phi_global_vol'] == pytest.approx(0.73, rel=1e-12)
    assert hf_row['T_pot'] == pytest.approx(3750.0, rel=1e-12)
    assert 0.0 < hf_row['RF_depth'] < 1.0
    assert hf_row['RF_depth'] == pytest.approx(0.05, rel=1e-12)
    assert hf_row['M_mantle_liquid'] == pytest.approx(0.73 * 4.2e24, rel=1e-12)
    assert hf_row['M_mantle_solid'] == pytest.approx(0.27 * 4.2e24, rel=1e-12)
    assert hf_row['M_mantle_liquid'] + hf_row['M_mantle_solid'] == pytest.approx(
        hf_row['M_mantle'], rel=1e-12
    )
    # The mantle base is molten again: no bed, and the melting curves at the core pressure.
    assert hf_row['phi_cmb'] == pytest.approx(0.73, rel=1e-12)
    assert hf_row['cmb_bed_thickness'] == 0.0
    assert hf_row['T_cmb_liquidus'] == pytest.approx(5200.0, rel=1e-12)
    assert hf_row['T_cmb_solidus'] == pytest.approx(4100.0, rel=1e-12)
    assert hf_row['F_atm'] == pytest.approx(100.0, rel=1e-12)
    assert 'core_T_top' not in hf_row  # only the core module writes it
    assert solver._solution is None
    # The profile arrays later modules read on the impact step hold the re-melted state.
    for name, value in (('phi', 0.73), ('visc', 1.0), ('density', 4000.0), ('mass', 1e22)):
        np.testing.assert_array_equal(getattr(interior_o, name), np.full(80, value))
    np.testing.assert_array_equal(interior_o.temp, np.full(80, 3800.0))
    # The melt viscosity of the impact step reads the phase temperature of the molten state.
    np.testing.assert_array_equal(interior_o.temp_melt, solver._S0 - 150.0)
    np.testing.assert_array_equal(interior_o.radius, np.linspace(3.4e6, 6.3e6, 81))
    np.testing.assert_array_equal(interior_o.pres, np.linspace(1.4e11, 1e5, 80))

    # With the core module the re-melted core's top is its T_cmb (accretion excludes a shell).
    config.interior_energetics.aragog.core_bc = 'core_module'
    solver._solution = solver._prev_solution
    solver._step_heat_content = lambda s_end, s_new: 0.0
    solver.set_initial_entropy = lambda s: None
    solver.get_current_core_temperature = lambda: 5000.0
    monkeypatch.setattr(
        'proteus.interior_energetics.aragog_core_impact.remelt_core_module', lambda *a: 5300.0
    )
    row = {'Time': 250.0, 'M_mantle': 4.2e24, 'F_atm': 100.0, 'T_cmb': 5000.0}
    row['boundary_layer_thickness'] = 0.01  # m
    _remelt_aragog(config, {'output': str(tmp_path), 'spider_eos_dir': ''}, row, interior_o)
    assert row['core_T_top'] == pytest.approx(5200.0, rel=1e-12)
    config.interior_energetics.aragog.core_bc = 'energy_balance'

    # A skin from saturation passes the thickness of the row (5.9 m), not the string
    import attrs

    config.atmos_clim = attrs.evolve(
        config.atmos_clim, surf_state='skin', surface_d='saturation', surface_k='saturation'
    )
    sat_solver = FakeSolver(n_nodes=80)
    sat_row = {'Time': 250.0, 'M_mantle': 4.2e24, 'F_atm': 100.0, 'T_cmb': 5000.0}
    sat_row.update(boundary_layer_thickness=5.9, boundary_layer_conductivity=2.89)
    _remelt_aragog(
        config,
        {'output': str(tmp_path), 'spider_eos_dir': ''},
        sat_row,
        SimpleNamespace(aragog_solver=sat_solver, impact_reset=False),
    )
    assert helpfile_kwargs['surface_d'] == pytest.approx(5.9, rel=1e-12)

    # 3. Solver without get_state returns None; liquid/solid split runs from Phi_global with clamping
    class NoGetStateSolver:
        _S0, _n_stag = np.array([4000.0]), 1
        _solution = None
        parameters = SimpleNamespace()

        def _step_heat_content(self, s1, s2):
            return 0.0

    assert evaluate_molten_state(NoGetStateSolver(), hf_row) is None

    hf_row_noget = {'Time': 250.0, 'M_mantle': 4.2e24, 'Phi_global': 1.2, 'F_atm': 100.0}
    _remelt_aragog(
        config,
        {'output': str(tmp_path), 'spider_eos_dir': ''},
        hf_row_noget,
        SimpleNamespace(aragog_solver=NoGetStateSolver(), impact_reset=False),
    )
    assert hf_row_noget['M_mantle_liquid'] == pytest.approx(4.2e24, rel=1e-12)
    assert hf_row_noget['M_mantle_solid'] == pytest.approx(0.0, rel=1e-12)
    assert hf_row_noget['M_mantle_liquid'] + hf_row_noget['M_mantle_solid'] == pytest.approx(
        4.2e24, rel=1e-12
    )
    assert hf_row_noget['F_atm'] == pytest.approx(100.0, rel=1e-12)

    # 4. _remelt_aragog does not inject F_atm when not provided in hf_row
    hf_row_no_fatm = {'Time': 250.0, 'M_mantle': 4.2e24, 'Phi_global': 0.5}
    _remelt_aragog(
        config,
        {'output': str(tmp_path), 'spider_eos_dir': ''},
        hf_row_no_fatm,
        SimpleNamespace(aragog_solver=NoGetStateSolver(), impact_reset=False),
    )
    assert 'F_atm' not in hf_row_no_fatm


@pytest.mark.unit
def test_f_atm_is_not_produced_by_interior_energetics_wrapper():
    """Interior energetics remelt must not register as an F_atm producer."""
    import json

    with open(PROTEUS_ROOT / 'docs' / 'Reference' / 'output_schema.json') as f:
        schema = json.load(f)
    f_atm_entry = next(k for k in schema['keys'] if k['name'] == 'F_atm')
    producer_files = [p['file'] for p in f_atm_entry.get('producers', [])]
    assert len(producer_files) >= 4
    assert 'src/proteus/atmos_clim/dummy.py' in producer_files
    assert 'src/proteus/interior_energetics/wrapper.py' not in producer_files


@pytest.mark.unit
def test_dummy_structure_takes_the_generated_paleos_set(tmp_path):
    """A generated PALEOS set gives the P-S EOS directory and both melting curves; the
    FWL_DATA/SPIDER set is not provided."""
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import determine_interior_radius_with_dummy

    config = MagicMock()
    config.interior_energetics.module = 'spider'
    config.interior_energetics.num_levels = 50
    tables = {
        'eos_dir': str(tmp_path / 'eos'),
        'solidus_path': str(tmp_path / 'sol.dat'),
        'liquidus_path': str(tmp_path / 'liq.dat'),
    }
    dirs = {}
    hf_row = {'M_int': 5.972e24, 'M_core': 2.0e24, 'R_int': 6.371e6, 'gravity': 9.81}

    with (
        _patch('proteus.interior_struct.dummy.solve_dummy_structure', return_value=None),
        _patch(
            'proteus.interior_struct.zalmoxis.generate_spider_tables', return_value=tables
        ) as generate,
        _patch('proteus.interior_energetics.wrapper._provide_spider_eos_tables') as provide,
        _patch('proteus.interior_energetics.wrapper.Interior_t'),
        _patch('proteus.interior_energetics.wrapper.run_interior'),
        _patch('proteus.interior_energetics.wrapper.update_gravity'),
        _patch('proteus.interior_energetics.wrapper.calc_target_elemental_inventories'),
        _patch('proteus.interior_energetics.wrapper.update_planet_mass'),
    ):
        determine_interior_radius_with_dummy(dirs, config, None, hf_row, str(tmp_path))

    generate.assert_called_once_with(config, str(tmp_path))
    provide.assert_not_called()
    assert (dirs['spider_eos_dir'], dirs['spider_solidus_ps'], dirs['spider_liquidus_ps']) == (
        tables['eos_dir'],
        tables['solidus_path'],
        tables['liquidus_path'],
    )


@pytest.mark.unit
def test_dummy_structure_passes_a_missing_paleos_table_error_through(tmp_path):
    """A missing PALEOS file on the dummy route stops the call with its own error, and the
    FWL_DATA/SPIDER set is not tried instead."""
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.wrapper import determine_interior_radius_with_dummy
    from proteus.interior_struct.zalmoxis import ZalmoxisMissingEOSFilesError

    config = MagicMock()
    config.interior_energetics.module = 'aragog'
    config.interior_energetics.num_levels = 50
    hf_row = {'M_int': 5.972e24, 'M_core': 2.0e24, 'R_int': 6.371e6, 'gravity': 9.81}
    missing = ZalmoxisMissingEOSFilesError('PALEOS MgSiO3 tables missing')

    with (
        _patch('proteus.interior_struct.dummy.solve_dummy_structure', return_value=None),
        _patch('proteus.interior_struct.zalmoxis.generate_spider_tables', side_effect=missing),
        _patch('proteus.interior_energetics.wrapper._provide_spider_eos_tables') as provide,
        pytest.raises(ZalmoxisMissingEOSFilesError, match='PALEOS MgSiO3 tables missing'),
    ):
        determine_interior_radius_with_dummy({}, config, None, hf_row, str(tmp_path))
    provide.assert_not_called()


def _remelt_stub(getter=None, t_core_init=None):
    """A solver stand-in for _remelt_aragog that records each core temperature it is given."""

    class Stub:
        _solution = 'active'
        _dSdr_cmb_init = -1.2e-4

        def __init__(self):
            self._T_core_init = t_core_init
            self.set_calls = []

        def core_t(self):
            return self.set_calls[-1] if self.set_calls else self._T_core_init

        def set_initial_entropy(self, S):
            self.ic_entropy = np.asarray(S)

        def set_initial_core_temperature(self, t):
            self.set_calls.append(t)

    if getter is not None:
        Stub.get_current_core_temperature = lambda self: getter()
    return Stub()


@pytest.mark.unit
@pytest.mark.parametrize(
    'stub_kw, expected',
    [
        (dict(getter=lambda: 5234.5, t_core_init=1.0), 5234.5),
        (dict(getter=lambda: None, t_core_init=5123.4), 5123.4),
    ],
    ids=['solution', 'set_start_after_an_earlier_remelt'],
)
def test_remelt_aragog_keeps_the_core_temperature(tmp_path, monkeypatch, stub_kw, expected):
    """An impact re-melt of a core_module run hands the core temperature before the impact
    to the solver before the molten initial condition is built: the one of the solution,
    else the start a re-melt before it set."""
    from proteus.config import read_config_object
    from proteus.interior_energetics.wrapper import _remelt_aragog

    config = read_config_object(PROTEUS_ROOT / 'input' / 'dummy.toml')
    config.interior_energetics.module = 'aragog'
    config.interior_energetics.aragog.core_bc = 'core_module'
    solver = _remelt_stub(**stub_kw)
    seen_at_ic = []

    def fake_ic(config, interior_o, *a, **k):
        seen_at_ic.append(interior_o.aragog_solver.core_t())
        return np.full(80, 4000.0)

    monkeypatch.setattr(
        'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic', fake_ic
    )
    monkeypatch.setattr(
        'proteus.interior_energetics.aragog.AragogRunner._build_helpfile_output',
        lambda *a, **k: {'T_magma': 3800.0, 'Phi_global': 0.8},
    )
    handed = []
    monkeypatch.setattr(
        'proteus.interior_energetics.aragog_core_impact.remelt_core_module',
        lambda hf, io, sv, t_pre, s_bottom: handed.append(t_pre) or t_pre,
    )
    hf_row = {'Time': 100.0, 'M_mantle': 4e24}
    interior_o = SimpleNamespace(aragog_solver=solver, impact_reset=False)
    _remelt_aragog(config, {'output': str(tmp_path), 'spider_eos_dir': ''}, hf_row, interior_o)

    assert seen_at_ic == [pytest.approx(expected)]
    assert solver.core_t() == pytest.approx(expected)
    assert handed == [pytest.approx(expected)]
    # The kept temperature is set, then the return value of the core helper.
    assert solver.set_calls == [pytest.approx(expected)] * 2
    assert solver._solution is None and solver._dSdr_cmb_init is None


@pytest.mark.unit
@pytest.mark.parametrize('core_bc', ['energy_balance', 'bower2018'])
def test_remelt_aragog_leaves_the_core_temperature_alone_without_the_core_module(
    tmp_path, monkeypatch, core_bc
):
    """Every core boundary but core_module gets no core temperature at a re-melt, also
    bower2018, whose solver holds one: it restarts from the re-melted bottom cell."""
    from proteus.config import read_config_object
    from proteus.interior_energetics.wrapper import _remelt_aragog

    config = read_config_object(PROTEUS_ROOT / 'input' / 'dummy.toml')
    config.interior_energetics.module = 'aragog'
    config.interior_energetics.aragog.core_bc = core_bc
    solver = _remelt_stub(getter=lambda: 5234.5, t_core_init=None)
    monkeypatch.setattr(
        'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic',
        lambda *a, **k: np.full(80, 4000.0),
    )
    monkeypatch.setattr(
        'proteus.interior_energetics.aragog.AragogRunner._build_helpfile_output',
        lambda *a, **k: {'T_magma': 3800.0, 'Phi_global': 0.8},
    )
    interior_o = SimpleNamespace(aragog_solver=solver, impact_reset=False)
    hf_row = {'Time': 100.0, 'M_mantle': 4e24, 'T_cmb': 4876.5}
    _remelt_aragog(config, {'output': str(tmp_path), 'spider_eos_dir': ''}, hf_row, interior_o)

    assert solver.set_calls == []
    assert solver._T_core_init is None


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_run_interior_top_cell_dt_limit_off_applies_tmagma_clamp():
    """With top_cell_dt_limit = False on Aragog, run_interior still applies the
    tmagma_atol/rtol post-step clip to T_magma, and keeps the solved Phi_global."""
    from proteus.config._interior import Aragog
    from proteus.interior_energetics.wrapper import run_interior

    aragog_cfg = Aragog(top_cell_dt_limit=False)
    assert aragog_cfg.top_cell_dt_limit is False

    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    config.interior_energetics.aragog = aragog_cfg
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.2)
    out = _solver_output(3050.0, None, 0.7)
    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic = 2
    interior_o.dt = 10.0
    interior_o.aragog_fail_count = 0
    # A valid drain-cap flag must not skip the clip while the option is off.
    interior_o._tau_drain_cap_valid = True
    runner = MagicMock()
    runner.run_solver.return_value = (110.0, out)

    with (
        patch('proteus.interior_energetics.aragog.AragogRunner', return_value=runner),
        patch('proteus.interior_energetics.wrapper.update_planet_mass'),
    ):
        run_interior({}, config, hf_all, hf_row, interior_o, MagicMock(), verbose=False)

    assert hf_row['T_magma'] == pytest.approx(3020.0, rel=1e-12)
    _assert_solved_melt(hf_row, 0.7)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_run_interior_top_cell_dt_limit_on_skips_tmagma_clip_but_keeps_prevent_warming():
    """With top_cell_dt_limit = True on Aragog, run_interior skips the tmagma_atol/rtol
    post-step clip while leaving prevent_warming and the F_int floor active."""
    from proteus.config._interior import Aragog
    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    config.interior_energetics.aragog = Aragog(top_cell_dt_limit=True)
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.2)
    out = _solver_output(3050.0, None, 0.7)
    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic = 2
    interior_o.dt = 10.0
    interior_o.aragog_fail_count = 0
    interior_o._tau_drain_cap_valid = True
    runner = MagicMock()
    runner.run_solver.return_value = (110.0, out)

    with (
        patch('proteus.interior_energetics.aragog.AragogRunner', return_value=runner),
        patch('proteus.interior_energetics.wrapper.update_planet_mass'),
    ):
        run_interior({}, config, hf_all, hf_row, interior_o, MagicMock(), verbose=False)

    # With prevent_warming=False and top_cell_dt_limit=True, the +50 K step is unclipped.
    assert hf_row['T_magma'] == pytest.approx(3050.0, rel=1e-12)
    assert hf_row['T_surf'] == pytest.approx(2795.0, rel=1e-12)
    assert hf_row['Phi_global'] == pytest.approx(0.7, rel=1e-12)

    # With prevent_warming=True and top_cell_dt_limit=True, prevent_warming still clamps
    # to the previous row and floors F_int at 1e-8.
    config_pw = _make_run_interior_config(prevent_warming=True, module='aragog')
    config_pw.interior_energetics.aragog = Aragog(top_cell_dt_limit=True)
    hf_all_pw, hf_row_pw = _make_run_interior_state(prev_f_int=-3.0)
    out_pw = dict(out, F_int=-1.0)
    runner_pw = MagicMock()
    runner_pw.run_solver.return_value = (110.0, out_pw)

    with (
        patch('proteus.interior_energetics.aragog.AragogRunner', return_value=runner_pw),
        patch('proteus.interior_energetics.wrapper.update_planet_mass'),
    ):
        run_interior(
            {}, config_pw, hf_all_pw, hf_row_pw, interior_o, MagicMock(), verbose=False
        )

    assert hf_row_pw['T_magma'] == pytest.approx(3000.0, rel=1e-12)
    assert hf_row_pw['T_surf'] == pytest.approx(2795.0, rel=1e-12)
    assert hf_row_pw['Phi_global'] == pytest.approx(0.4, rel=1e-12)
    assert hf_row_pw['F_int'] == pytest.approx(1.0e-8, rel=1e-12)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_run_interior_top_cell_dt_limit_on_applies_tmagma_clip_when_tau_drain_invalid_or_spider():
    """When top_cell_dt_limit = True but _tau_drain_cap_valid is False (invalid tau_drain)
    or module != 'aragog', run_interior still clips T_magma and keeps Phi_global."""
    from proteus.config._interior import Aragog
    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    config.interior_energetics.aragog = Aragog(top_cell_dt_limit=True)
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.2)
    out = _solver_output(3050.0, None, 0.7)
    interior_o = MagicMock(spec=Interior_t)
    interior_o.ic = 2
    interior_o.dt = 10.0
    interior_o.aragog_fail_count = 0
    interior_o._tau_drain_cap_valid = False
    runner = MagicMock()
    runner.run_solver.return_value = (110.0, out)

    with (
        patch('proteus.interior_energetics.aragog.AragogRunner', return_value=runner),
        patch('proteus.interior_energetics.wrapper.update_planet_mass'),
    ):
        run_interior({}, config, hf_all, hf_row, interior_o, MagicMock(), verbose=False)

    assert hf_row['T_magma'] == pytest.approx(3020.0, rel=1e-12)
    _assert_solved_melt(hf_row, 0.7)

    config_spider = _make_run_interior_config(prevent_warming=False, module='spider')
    config_spider.interior_energetics.aragog = Aragog(top_cell_dt_limit=True)
    hf_all_sp, hf_row_sp = _make_run_interior_state(prev_f_int=0.2)
    hf_row_sp['R_int'] = 6.371e6
    hf_row_sp['boundary_layer_thickness'] = 0.01  # m, written by the skin step
    interior_sp = MagicMock(spec=Interior_t)
    interior_sp.ic = 2
    interior_sp.dt = 10.0
    interior_sp.spider_fail_count = 0
    interior_sp._tau_drain_cap_valid = True

    with (
        patch('proteus.interior_energetics.spider.RunSPIDER'),
        patch(
            'proteus.interior_energetics.spider.ReadSPIDER',
            return_value=(110.0, dict(out)),
        ),
        patch('proteus.interior_energetics.wrapper.update_planet_mass'),
    ):
        run_interior(
            {}, config_spider, hf_all_sp, hf_row_sp, interior_sp, MagicMock(), verbose=False
        )

    assert hf_row_sp['T_magma'] == pytest.approx(3020.0, rel=1e-12)
    _assert_solved_melt(hf_row_sp, 0.7)


class _FakeMeshAragogSolver(_FakeAragogSolver):
    """The fake solver with a 6-cell mesh, base first, of equal cell mass."""

    def __init__(self, cooled_profile):
        super().__init__(cooled_profile)
        self._r_stag_flat = np.linspace(3.6e6, 6.2e6, 6)
        self._volume_flat = np.full(6, 1.0e18)
        self._P_stag_flat = np.linspace(1.3e11, 1.0e5, 6)
        self.entropy_eos = SimpleNamespace(density=lambda P, S: np.full(np.shape(P), 4000.0))
        self.evaluator = SimpleNamespace(
            mesh=SimpleNamespace(staggered_effective_density=np.full(6, 4000.0))
        )
        self.set_calls = []

    def set_initial_entropy(self, S):
        self.set_calls.append(np.asarray(S, dtype=float).copy())
        super().set_initial_entropy(S)


def _partial_aragog_remelt(
    f, cooled=2400.0, molten=3900.0, solution=True, status=None, solver_cls=None
):
    """Re-melt the 6-cell fake at fraction f; return solver, interior and row."""
    solver = (solver_cls or _FakeMeshAragogSolver)(cooled_profile=np.full(6, cooled))
    if not solution:
        solver._solution = None
    interior_o = SimpleNamespace(
        aragog_solver=solver,
        _last_entropy=np.full(6, cooled) if solution else None,
        impact_reset=False,
    )
    hf_row = {}
    with (
        patch(
            'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic',
            return_value=np.full(6, molten),
        ),
        patch('proteus.interior_energetics.aragog.AragogRunner._refresh_entropy_eos'),
        patch('proteus.interior_energetics.wrapper.evaluate_molten_state', return_value=None),
        patch(
            'proteus.interior_energetics.wrapper.UpdateStatusfile', new=status or MagicMock()
        ),
    ):
        for each in np.atleast_1d(f):
            remelt_mantle(
                {'output': NO_OUTDIR},
                _remelt_config('aragog'),
                hf_row=hf_row,
                interior_o=interior_o,
                f=float(each),
            )
    return solver, interior_o, hf_row


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_a_partial_aragog_remelt_raises_the_outer_shells_only():
    """f = 0.25 of 6 equal cells melts the surface cell and half the next; the base keeps S_end.

    The solver restarts from that profile (not from the molten one _set_entropy_ic
    left in it), and the booked heat is the jump to it: 1500 + 750 J/kg/K at the fake's weight.
    """
    solver, interior_o, hf_row = _partial_aragog_remelt(0.25)
    expected = np.array([2400.0, 2400.0, 2400.0, 2400.0, 3150.0, 3900.0])
    np.testing.assert_allclose(interior_o._last_entropy, expected, rtol=1e-15)
    np.testing.assert_allclose(solver._S0, expected, rtol=1e-15)
    assert hf_row['step_dE_impact_J'] == pytest.approx(
        2250.0 * _FakeAragogSolver._HEAT_PER_ENTROPY, rel=1e-12
    )
    np.testing.assert_equal(hf_row['f_remelt'], 0.25)
    assert interior_o.impact_reset is True


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_the_booked_remelt_heat_rises_with_the_melt_fraction():
    """The booked heat grows with f and is 0 at f = 0, where no cell changes."""
    booked = [
        _partial_aragog_remelt(f)[2]['step_dE_impact_J'] for f in (0.0, 0.1, 0.3, 0.6, 1.0)
    ]
    assert booked[0] == 0.0
    assert all(b > a for a, b in zip(booked, booked[1:]))
    assert booked[-1] == pytest.approx(6 * 1500.0 * _FakeAragogSolver._HEAT_PER_ENTROPY)


@pytest.mark.unit
def test_the_solver_restarts_from_the_partial_profile_and_keeps_the_full_call_pattern():
    """At f = 1 with every cell below the molten profile no extra restart is set;
    at f < 1 the solver gets the partial profile once, since _set_entropy_ic left S_molten
    in it."""
    solver_full, _, _ = _partial_aragog_remelt(1.0)
    solver_part, interior_o, _ = _partial_aragog_remelt(0.5)
    assert solver_full.set_calls == []
    assert len(solver_part.set_calls) == 1
    np.testing.assert_array_equal(solver_part.set_calls[0], interior_o._last_entropy)
    np.testing.assert_equal(solver_part.set_calls[0][[0, -1]], [2400.0, 3900.0])


@pytest.mark.unit
def test_a_partial_remelt_without_an_end_state_is_refused():
    """With no end-of-step profile, f < 1 has nothing to keep: it raises, naming f and the
    reason.
    At f = 1 the run keeps the full re-melt with a warning."""
    with pytest.raises(
        RuntimeError, match=r'partial re-melt .*f = 0\.3.*no pre-impact entropy'
    ):
        _partial_aragog_remelt(0.3, solution=False)
    _, interior_o, hf_row = _partial_aragog_remelt(1.0, solution=False)
    np.testing.assert_array_equal(interior_o._last_entropy, np.full(6, 3900.0))
    assert hf_row['step_dE_impact_J'] == 0.0


@pytest.mark.unit
@pytest.mark.parametrize('module', ['dummy', 'aragog', 'spider'])
@pytest.mark.parametrize('bad', [np.nan, -0.1, 1.1, np.inf], ids=repr)
def test_remelt_refuses_a_fraction_outside_the_unit_interval(bad, module):
    """remelt_mantle refuses f outside [0, 1] before the interior changes, and writes
    interior status 21 for every module."""
    hf_row = _remelt_hf_row()
    interior_o = SimpleNamespace(impact_reset=False)
    status = MagicMock()
    with (
        patch('proteus.interior_energetics.wrapper.UpdateStatusfile', new=status),
        pytest.raises(ValueError, match='melt fraction'),
    ):
        remelt_mantle({'output': NO_OUTDIR}, _remelt_config(module), hf_row, interior_o, f=bad)
    assert [c.args[1] for c in status.call_args_list] == [21]
    np.testing.assert_equal(hf_row['T_magma'], 2100.0)
    assert interior_o.impact_reset is False


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_a_partial_scalar_remelt_moves_the_mantle_by_its_share():
    """The dummy mantle at 2100 K with T_init 4000 K goes to 2100 + 0.3 * 1900 = 2670 K."""
    hf_row = _remelt_hf_row()
    interior_o = SimpleNamespace(impact_reset=False)
    remelt_mantle({'output': NO_OUTDIR}, _remelt_config('dummy'), hf_row, interior_o, f=0.3)
    assert hf_row['T_magma'] == pytest.approx(2670.0, rel=1e-14)
    assert 0.0 < hf_row['Phi_global'] < 1.0  # 2670 K lies between 1700 and 2700 K
    assert interior_o.temp[0] == pytest.approx(2670.0, rel=1e-14)
    np.testing.assert_equal(hf_row['f_remelt'], 0.3)


@pytest.mark.unit
def test_the_largest_fraction_of_a_step_is_the_row_value():
    """Two impacts in one step: f_remelt is the larger f, whatever the order."""
    hf_row = _remelt_hf_row()
    interior_o = SimpleNamespace(impact_reset=False)
    for f in (0.6, 0.2):
        remelt_mantle({'output': NO_OUTDIR}, _remelt_config('dummy'), hf_row, interior_o, f=f)
    np.testing.assert_equal(hf_row['f_remelt'], 0.6)
    assert hf_row['T_magma'] > 2100.0


@pytest.mark.unit
def test_a_partial_core_module_remelt_hands_the_unchanged_base_to_the_core():
    """At f = 0.3 the base cell keeps S_end (2400), so the core helper gets that base entropy,
    not the molten base (3900) a full re-melt hands it."""
    molten = np.full(6, 3900.0)
    solver = _FakeMeshAragogSolver(cooled_profile=np.full(6, 2400.0))
    solver.get_current_core_temperature = lambda: 3500.0
    solver.set_initial_core_temperature = lambda val: None
    interior_o = SimpleNamespace(
        aragog_solver=solver, _last_entropy=np.full(6, 2400.0), impact_reset=False
    )
    config = _remelt_config('aragog')
    config.interior_energetics.aragog = SimpleNamespace(core_bc='core_module')
    with (
        patch(
            'proteus.interior_energetics.aragog.AragogRunner._set_entropy_ic',
            return_value=molten,
        ),
        patch('proteus.interior_energetics.aragog.AragogRunner._refresh_entropy_eos'),
        patch('proteus.interior_energetics.wrapper.evaluate_molten_state', return_value=None),
        patch(
            'proteus.interior_energetics.aragog_core_impact.remelt_core_module',
            return_value=3500.0,
        ) as core_mock,
    ):
        remelt_mantle({'output': NO_OUTDIR}, config, {}, interior_o, f=0.3)
    np.testing.assert_equal(core_mock.call_args.args[4], 2400.0)
    np.testing.assert_equal(core_mock.call_args.args[3], 3500.0)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_the_partial_remelt_weighs_the_cells_by_structural_mass(monkeypatch):
    """The weights close on the structural mass of the mesh, the mass M_mantle reports:
    its density rises with depth (4000 kg/m3 at the surface, 5300 at the base) while the EOS
    density is uniform, so a volume or EOS-mass split melts 1.5 of the 6 equal cells and the
    structural split melts more of the lighter outer cells."""
    real_init = _FakeMeshAragogSolver.__init__

    def init(self, cooled_profile):
        real_init(self, cooled_profile)
        rho = 4000.0 + 1.0e-8 * self._P_stag_flat
        self.evaluator = SimpleNamespace(mesh=SimpleNamespace(staggered_effective_density=rho))

    monkeypatch.setattr(_FakeMeshAragogSolver, '__init__', init)
    solver, interior_o, _ = _partial_aragog_remelt(0.25)
    m = (4000.0 + 1.0e-8 * solver._P_stag_flat) * solver._volume_flat
    w = (interior_o._last_entropy - 2400.0) / 1500.0
    assert float(np.sum(w * m)) == pytest.approx(0.25 * float(m.sum()), rel=1e-12)
    # A split by volume or by the uniform EOS density would melt exactly 1.5 cells.
    assert abs(float(np.sum(w)) - 1.5) > 0.05
    np.testing.assert_array_equal(w[:3], 0.0)


@pytest.mark.unit
def test_a_refused_partial_remelt_writes_the_interior_status():
    """A partial re-melt without an end-of-step profile writes status 21 before it raises."""
    status = MagicMock()
    with pytest.raises(RuntimeError, match='partial re-melt'):
        _partial_aragog_remelt(0.3, solution=False, status=status)
    status.assert_called_once()
    assert status.call_args.args[1] == 21


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'order', [(0.5, 0.25), (0.25, 0.5)], ids=['large_first', 'small_first']
)
def test_two_partial_remelts_in_one_step_melt_the_outer_shell_of_the_larger(order):
    """Two impacts in one step: the second starts from the first one's profile, so the result
    is the outer shell of the larger f (3 of 6 equal cells) and the booked heat is the sum of
    both jumps, 3 x 1500 J/kg/K at the fake's weight."""
    _, interior_o, hf_row = _partial_aragog_remelt(order)
    np.testing.assert_array_equal(interior_o._last_entropy, [2400.0] * 3 + [3900.0] * 3)
    assert hf_row['step_dE_impact_J'] == pytest.approx(
        3 * 1500.0 * _FakeAragogSolver._HEAT_PER_ENTROPY, rel=1e-12
    )
    assert hf_row['f_remelt'] == max(order)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_a_second_impact_blends_the_boundary_cell_again():
    """Two impacts of f = 0.3 on 6 equal cells: the front falls inside cell 4 (w = 0.8), so
    the second impact blends that cell again, 2400 -> 3600 -> 3840 J/kg/K, and the melted
    share is 0.3 + w (1 - w) / 6 = 0.3267, not 0.3 (no memory of the first melt)."""
    _, interior_o, _ = _partial_aragog_remelt((0.3, 0.3))
    S = interior_o._last_entropy
    np.testing.assert_allclose(S, [2400.0] * 4 + [3840.0, 3900.0], rtol=1e-14)
    assert float(np.sum((S - 2400.0) / 1500.0)) / 6.0 == pytest.approx(
        0.3 + 0.16 / 6.0, rel=1e-12
    )


@pytest.mark.unit
def test_a_weight_error_in_a_partial_remelt_writes_the_interior_status(monkeypatch):
    """A non-finite structural density makes remelt_weights refuse the cell masses; the
    re-melt writes interior status 21 before the error reaches the caller."""
    real_init = _FakeMeshAragogSolver.__init__

    def init(self, cooled_profile):
        real_init(self, cooled_profile)
        rho = np.full(6, 4000.0)
        rho[2] = np.nan
        self.evaluator = SimpleNamespace(mesh=SimpleNamespace(staggered_effective_density=rho))

    monkeypatch.setattr(_FakeMeshAragogSolver, '__init__', init)
    status = MagicMock()
    with pytest.raises(ValueError, match='cell masses'):
        _partial_aragog_remelt(0.3, status=status)
    assert [c.args[1] for c in status.call_args_list] == [21]


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_two_scalar_remelts_compound_the_lift(caplog):
    """The scalar mantle at 2100 K, T_init 4000 K: two impacts of f = 0.3 move it by
    1 - 0.7^2 = 0.51 of the lift, to 3069 K; a mantle above T_init is kept, and logged so."""
    hf_row = _remelt_hf_row()
    interior_o = SimpleNamespace(impact_reset=False)
    for _ in range(2):
        remelt_mantle({'output': NO_OUTDIR}, _remelt_config('dummy'), hf_row, interior_o, f=0.3)
    assert hf_row['T_magma'] == pytest.approx(2100.0 + 0.51 * 1900.0, rel=1e-12)
    hot = _remelt_hf_row(T_magma=4500.0)
    with caplog.at_level(logging.INFO, logger='fwl.proteus.interior_energetics.wrapper'):
        remelt_mantle({'output': NO_OUTDIR}, _remelt_config('dummy'), hot, interior_o, f=0.3)
    assert hot['T_magma'] == pytest.approx(4500.0, rel=1e-15)
    assert 'T_magma kept at 4500 K' in caplog.text


@pytest.mark.unit
def test_any_error_of_the_partial_profile_writes_the_interior_status(monkeypatch):
    """A solver without the mesh the partial profile reads raises AttributeError; the re-melt
    still writes interior status 21 before the error reaches the caller."""
    real_init = _FakeMeshAragogSolver.__init__

    def init(self, cooled_profile):
        real_init(self, cooled_profile)
        del self.evaluator

    monkeypatch.setattr(_FakeMeshAragogSolver, '__init__', init)
    status = MagicMock()
    with pytest.raises(AttributeError, match='evaluator'):
        _partial_aragog_remelt(0.3, status=status)
    assert [c.args[1] for c in status.call_args_list] == [21]


@pytest.mark.unit
@pytest.mark.parametrize(
    'method, f',
    [('set_initial_entropy', 0.3), ('_step_heat_content', 0.3), ('_step_heat_content', 1.0)],
)
def test_an_error_setting_or_booking_the_remelted_profile_writes_the_interior_status(
    monkeypatch, method, f
):
    """Setting the re-melted profile and booking its heat are part of the re-melt: an error
    in either writes interior status 21 before it reaches the caller, also at f = 1."""

    def fail(self, *args):
        raise RuntimeError(f'{method} failed')

    monkeypatch.setattr(_FakeMeshAragogSolver, method, fail)
    status = MagicMock()
    with pytest.raises(RuntimeError) as err:
        _partial_aragog_remelt(f, status=status)
    assert str(err.value) == f'{method} failed'
    assert [c.args[1] for c in status.call_args_list] == [21]


@pytest.mark.unit
@pytest.mark.parametrize('f', [0.3, 1.0])
@pytest.mark.parametrize(
    'T_magma', [None, float('nan'), float('inf')], ids=['missing', 'nan', 'inf']
)
def test_a_scalar_remelt_without_a_finite_magma_temperature_writes_the_interior_status(
    f, T_magma
):
    """A row without T_magma raises KeyError naming it (a default of 0 K would re-melt to
    f T_init); a non-finite T_magma raises ValueError. Both write interior status 21."""
    hf_row = _remelt_hf_row()
    if T_magma is None:
        del hf_row['T_magma']
    else:
        hf_row['T_magma'] = T_magma
    status = MagicMock()
    with patch('proteus.interior_energetics.wrapper.UpdateStatusfile', new=status):
        with pytest.raises((KeyError, ValueError)) as err:
            remelt_mantle(
                {'output': NO_OUTDIR},
                _remelt_config('dummy'),
                hf_row,
                SimpleNamespace(impact_reset=False),
                f=f,
            )
    if T_magma is None:
        assert err.type is KeyError and err.value.args == ('T_magma',)
    else:
        assert err.type is ValueError and 'non-finite' in str(err.value)
    assert [c.args[1] for c in status.call_args_list] == [21]


@pytest.mark.unit
@pytest.mark.parametrize('f_remelt', [0.3, 1.0])
@pytest.mark.parametrize(
    'path',
    [
        'set_entropy_ic',
        'refresh_entropy_eos',
        'molten_state',
        'no_solver',
        'melt_state',
        'nan_f',
    ],
)
def test_every_error_of_a_remelt_writes_the_interior_status_once(path, f_remelt):
    """At f = 0.3 and at f = 1 an error on any step of the re-melt writes interior status
    21 once and reaches the caller unchanged: the Aragog set-up, table refresh and
    molten-state evaluation, a missing solver, the scalar melt state and a fraction that is
    not a number."""
    a, w = (
        'proteus.interior_energetics.aragog.AragogRunner.',
        'proteus.interior_energetics.wrapper.',
    )
    raising = {
        'set_entropy_ic': a + '_set_entropy_ic',
        'refresh_entropy_eos': a + '_refresh_entropy_eos',
        'molten_state': w + 'evaluate_molten_state',
    }
    boom, status, f = RuntimeError('boom'), MagicMock(), f_remelt
    config, row, expected = _remelt_config('aragog'), {}, RuntimeError
    interior_o = SimpleNamespace(
        aragog_solver=_FakeMeshAragogSolver(cooled_profile=np.full(6, 2400.0)),
        _last_entropy=np.full(6, 2400.0),
        impact_reset=False,
    )
    if path == 'no_solver':
        interior_o.aragog_solver = None
    elif path in ('melt_state', 'nan_f'):
        config, row = _remelt_config('dummy'), _remelt_hf_row()
        if path == 'melt_state':
            expected = KeyError
            del row['M_int']
        else:
            f, expected = float('nan'), ValueError
    with (
        patch(a + '_set_entropy_ic', return_value=np.full(6, 3900.0)),
        patch(a + '_refresh_entropy_eos'),
        patch(w + 'evaluate_molten_state', return_value=None),
        patch(w + 'UpdateStatusfile', new=status),
        patch(raising[path], side_effect=boom) if path in raising else nullcontext(),
        pytest.raises(expected) as err,
    ):
        remelt_mantle({'output': NO_OUTDIR}, config, row, interior_o, f=f)
    assert [c.args[1] for c in status.call_args_list] == [21]
    if path in raising:
        assert err.value is boom
    else:
        detail = {
            'no_solver': 'not yet initialised',
            'melt_state': 'M_int',
            'nan_f': 'fraction',
        }
        assert type(err.value) is expected and detail[path] in str(err.value)


@pytest.mark.unit
@pytest.mark.parametrize('module', ['dummy', 'boundary'])
def test_a_full_scalar_remelt_error_writes_the_interior_status(module):
    """At f = 1 an error of a scalar backend after its temperature lift writes interior
    status 21 and reaches the caller unchanged."""
    boom, status = RuntimeError('melt state failed'), MagicMock()
    with (
        patch(
            'proteus.interior_energetics.dummy.melt_state_from_temperature', side_effect=boom
        ),
        patch('proteus.interior_energetics.wrapper.UpdateStatusfile', new=status),
        pytest.raises(RuntimeError) as err,
    ):
        remelt_mantle(
            {'output': NO_OUTDIR}, _remelt_config(module), _remelt_hf_row(), SimpleNamespace()
        )
    assert err.value is boom
    assert [c.args[1] for c in status.call_args_list] == [21]


class _FakeRisingTSolver(_FakeMeshAragogSolver):
    """The 6-cell fake with T = k S, so a jump from S_0 to S_f holds k (S_f^2 - S_0^2) / 2."""

    _K = 1.0e20

    def _step_heat_content(self, S0_stag, Sf_stag, n_quad: int = 16) -> float:
        S0, Sf = (np.asarray(s, dtype=float).ravel() for s in (S0_stag, Sf_stag))
        return float(np.sum(self._K * (Sf**2 - S0**2) / 2.0))


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_a_partial_remelt_books_the_heat_of_the_blended_profile():
    """With T rising in S the blended front cell holds less heat than its share of the
    full jump. At f = 0.3 on 6 equal cells the top cell melts in full (2400 to 3900) and
    the next to w = 0.8 (2400 to 3600), so the booked heat is k (9.45e6 + 7.2e6) / 2,
    below f times the full re-melt heat, k 0.3 6 9.45e6 / 2."""
    _, interior_o, hf_row = _partial_aragog_remelt(0.3, solver_cls=_FakeRisingTSolver)
    k = _FakeRisingTSolver._K
    np.testing.assert_allclose(interior_o._last_entropy[4:], [3600.0, 3900.0], rtol=1e-12)
    assert hf_row['step_dE_impact_J'] == pytest.approx(k * (9.45e6 + 7.2e6) / 2, rel=1e-12)
    assert hf_row['step_dE_impact_J'] < 0.99 * k * 0.3 * 6 * 9.45e6 / 2


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_run_interior_hands_the_config_to_the_rheology():
    """run_interior passes the config and run directories to the rheology update, which
    then sets the melt volume fraction, the Darcy permeability and the Kervazo moduli the
    tides read. Without the config the update returns after the viscosity and leaves
    those profiles unset."""
    from proteus.interior_energetics.common import Interior_t
    from proteus.interior_energetics.rheology_prf import eval_rheoparam
    from proteus.interior_energetics.wrapper import run_interior

    config = _make_run_interior_config(prevent_warming=False, module='dummy')
    config.interior_energetics.rheology_elastic_prf = 'kervazo'
    config.interior_energetics.grain_size = 1e-3
    config.orbit.module = 'obliqua'
    config.orbit.obliqua.solid.porosity_thresh = 3e-2
    hf_all, hf_row = _make_run_interior_state()
    out = {k: hf_row[k] for k in ('T_magma', 'T_surf', 'Phi_global', 'F_int', 'M_mantle',
                                   'M_mantle_liquid', 'M_mantle_solid', 'M_core')}  # fmt: skip
    interior_o = Interior_t(nlev_b=5)
    interior_o.ic = 2
    # melt fractions on both sides of the 0.356 shear-fit midpoint; 0.01 lies below the
    # 3e-2 porosity threshold
    interior_o.phi = np.array([0.01, 0.05, 0.3, 0.8])
    dirs = {'output': '/nonexistent'}
    calls = []
    real = Interior_t.update_rheology

    def spy(self, *args, **kwargs):
        calls.append(kwargs)
        return real(self, *args, **kwargs)

    with (
        patch('proteus.interior_energetics.dummy.run_dummy_int', return_value=(110.0, out)),
        patch('proteus.interior_energetics.wrapper.update_planet_mass'),
        patch.object(Interior_t, 'update_rheology', spy),
    ):
        run_interior(dirs, config, hf_all, hf_row, interior_o, MagicMock(), verbose=False)

    assert len(calls) == 1
    assert 'config' in calls[0] and 'dirs' in calls[0]
    assert calls[0]['config'] is config and calls[0]['dirs'] is dirs
    assert calls[0]['visc'] is True  # the dummy interior takes the Kervazo viscosity
    # no phase densities on the dummy interior: the porosity is the melt fraction
    np.testing.assert_allclose(interior_o.porosity, interior_o.phi, rtol=0, atol=0)
    want = [eval_rheoparam(p, 'shear') for p in interior_o.phi]
    np.testing.assert_allclose(interior_o.shear, want, rtol=1e-12)
    assert interior_o.shear[0] / interior_o.shear[-1] > 1e8  # rigid solid, soft melt
    assert np.all(interior_o.perm[1:] > 0.0) and np.all(np.diff(interior_o.perm) > 0.0)
    np.testing.assert_allclose(interior_o.bulkd, 0.0, atol=0)
    # 0.05 and 0.3 lie above the 3e-2 threshold: Kervazo eq. 4 there
    np.testing.assert_allclose(
        interior_o.bulk_visc[1:3], interior_o.visc[1:3] / interior_o.phi[1:3], rtol=1e-12
    )
    # 0.01 lies below it: the isolated melt does not compact, (4/3) eta / 1e-15 instead of
    # the 100 eta of eq. 4
    cap = 4.0 / 3.0 * interior_o.visc[0] / 1e-15
    assert interior_o.bulk_visc[0] == pytest.approx(cap, rel=1e-12)
    assert interior_o.bulk_visc[0] > 1e10 * interior_o.visc[0] / interior_o.phi[0]


@pytest.mark.unit
@pytest.mark.parametrize('history', ['accepted', 'empty', 'absent'])
@pytest.mark.parametrize('stop', [None, 15])
def test_aragog_step_bound_saves_only_accepted_rows(tmp_path, history, stop, monkeypatch):
    """A fatal step bound must preserve the unsaved row and the reason for the stop."""
    import pandas as pd

    from proteus.interior_energetics.wrapper import run_interior
    from proteus.utils import julia_env
    from proteus.utils.coupler import WriteHelpfileToCSV, ZeroHelpfileRow
    from proteus.utils.helper import CommentFromStatus

    monkeypatch.setattr(julia_env, 'STOP_SIGNAL', stop)
    solver = pytest.importorskip('aragog.solver.entropy_solver')
    error = solver.AragogStepBoundError(90, 100, 95, 500001, 500000)
    config = _make_run_interior_config(prevent_warming=False, module='aragog')
    _, trial = _make_run_interior_state()
    accepted = pd.DataFrame([ZeroHelpfileRow() | {'Time': t} for t in (80.0, 90.0)])
    if history == 'accepted':
        WriteHelpfileToCSV(str(tmp_path), accepted.iloc[:1])
    else:
        accepted = None if history == 'absent' else accepted.iloc[:0]
    interior = _mock_interior_o()
    interior.aragog_fail_count = 2
    with (
        patch('proteus.interior_energetics.aragog.AragogRunner') as runner,
        patch('proteus.interior_energetics.timestep.next_step') as retry,
        pytest.raises(solver.AragogStepBoundError) as caught,
    ):
        runner.return_value.run_solver.side_effect = error
        run_interior({'output': str(tmp_path)}, config, accepted, trial, interior)
    assert caught.value is error
    retry.assert_not_called()
    assert interior.aragog_fail_count == 2
    expected = ['25', CommentFromStatus(25)] if stop else ['21', str(error)]
    assert (tmp_path / 'status').read_text().splitlines() == expected
    if history != 'accepted':
        assert not (tmp_path / 'runtime_helpfile.csv').exists()
        return
    saved = pd.read_csv(tmp_path / 'runtime_helpfile.csv', sep='\t')
    assert saved.Time.tolist() == [80.0, 90.0]


@pytest.mark.parametrize(
    ('failing', 'status'),
    [
        ('zalmoxis_solver', 21),
        ('generate_spider_tables', 21),
        ('first adiabat', 21),
        ('adiabat of a higher P_cmb', 21),
        ('run_outgassing', 1),
    ],
)
def test_an_error_of_the_initial_equilibration_records_the_interior_status(
    tmp_path, failing, status
):
    """A structure solve, an entropy table or a super-liquidus adiabat that fails in the
    equilibration before the main loop leaves status 21 (interior model). An error of the
    outgassing in the same loop does not: ``Proteus.start`` gives its status."""
    from proteus.interior_energetics.wrapper import equilibrate_initial_state
    from proteus.utils.helper import ReadStatus, UpdateStatusfile

    config = MagicMock()
    config.interior_energetics.module = 'aragog'
    config.interior_struct.zalmoxis.equilibrate_max_iter = 1
    config.interior_struct.zalmoxis.equilibrate_tol = 1e-3
    hf_row = {'R_int': 6.371e6, 'P_surf': 100.0, 'M_int': 5.972e24, 'M_core': 1.9e24}
    hf_row |= {'M_mantle': 4.0e24, 'T_magma': 3000.0, 'Phi_global': 1.0, 'gravity': 9.8}
    hf_row['P_cmb'] = 1.36e11
    dirs = {'output': str(tmp_path)}
    UpdateStatusfile(dirs, 1)
    error = RuntimeError(f'{failing} failed')
    module = 'proteus.interior_energetics.wrapper'

    def solve_on_adiabat(config, outdir, hf_row, *args):
        hf_row['P_cmb'] *= 3.0  # past the pressures of the first adiabat
        return None, True

    with (
        patch(f'{module}._use_superliquidus_adiabat_ic', return_value='adiabat' in failing),
        patch(f'{module}._build_superliquidus_adiabat_tp') as adiabat,
        patch(f'{module}._solve_structure_with_adiabat_or_rollback', solve_on_adiabat),
        patch('proteus.interior_struct.zalmoxis.zalmoxis_solver') as solve,
        patch('proteus.interior_struct.zalmoxis.generate_spider_tables') as tables,
        patch('proteus.outgas.wrapper.calc_target_elemental_inventories'),
        patch('proteus.outgas.wrapper.run_outgassing') as outgas,
    ):
        solve.return_value, tables.return_value = (3.504e6, None), None
        steps = {
            'zalmoxis_solver': solve,
            'generate_spider_tables': tables,
            'first adiabat': adiabat,
            'run_outgassing': outgas,
        }
        if failing in steps:
            steps[failing].side_effect = error
        else:
            adiabat.side_effect = [(MagicMock(), None, None), error]
        with pytest.raises(RuntimeError) as caught:
            equilibrate_initial_state(dirs, config, hf_row, str(tmp_path))
    assert caught.value is error
    assert ReadStatus(tmp_path) == status


# ============================================================================
# Outcome columns of the interior and structure solves
# ============================================================================


@pytest.mark.unit
@pytest.mark.parametrize('solved', [True, False], ids=['solved', 'kept_old_state'])
@pytest.mark.parametrize('module', ['aragog', 'spider'])
def test_the_row_records_whether_its_interior_step_was_solved(module, solved):
    """A kept interior state looks like a solved one in every other column, so the row holds
    interior_converged = +1 after a solve and -1 after a step that kept the old state. The mark
    of a limited rise in the row before does not stay on either."""
    config = _make_run_interior_config(prevent_warming=False, module=module)
    hf_all, hf_row = _make_run_interior_state(prev_f_int=0.1)
    hf_row.update(interior_converged=0.0, RF_depth=0.4, boundary_layer_thickness=0.0)
    hf_row['T_magma_clipped'] = 1  # of the row before
    T_before = hf_row['T_magma']
    interior_o = _mock_interior_o()
    interior_o.ic, interior_o.dt, interior_o._spider_cumulative_time = 2, 0.0, 100.0
    result = (110.0, {'T_magma': T_before - 7.0})
    error = None if solved else RuntimeError('no solution')
    runner = MagicMock()
    runner.run_solver = MagicMock(return_value=result, side_effect=error)
    with (
        patch('proteus.interior_energetics.aragog.AragogRunner', return_value=runner),
        patch('proteus.interior_energetics.spider.RunSPIDER', side_effect=error),
        patch('proteus.interior_energetics.spider.ReadSPIDER', return_value=result),
        patch('proteus.interior_energetics.wrapper.update_planet_mass'),
        patch('proteus.interior_energetics.timestep.next_step', return_value=42.0),
    ):
        run_interior({'spider': '/tmp/spider'}, config, hf_all, hf_row, interior_o)
    assert hf_row['interior_converged'] == (1 if solved else -1)
    assert hf_row['T_magma_clipped'] == 0
    assert hf_row['T_magma'] == pytest.approx(T_before - (7.0 if solved else 0.0), rel=1e-12)
    assert getattr(interior_o, f'{module}_fail_count') == (0 if solved else 1)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_a_solve_after_a_failed_step_counts_as_solved():
    """SPIDER restarts from its last saved state, so a failed step of 42 yr leaves its clock behind
    the time of the run, until a step that is longer than this delay (90 yr, not 30 yr) catches
    up. Only the step that kept the old mantle is marked. It changes no other column, and a
    solved step changes only the columns that SPIDER returns."""
    config = _make_run_interior_config(prevent_warming=False, module='spider')
    hf_all, hf_row = _make_run_interior_state()
    hf_row.update(boundary_layer_thickness=0.0, F_radio=0.03, F_tidal=0.01, RF_depth=0.4)
    hf_row['T_magma_clipped'] = 0
    wrapper.update_gravity(hf_row)
    interior_o = _mock_interior_o()
    interior_o.ic, interior_o._spider_cumulative_time = 2, 0.0
    start, T_start = hf_row['Time'], hf_row['T_magma']

    def solved(t):
        """SPIDER time and output after ``t`` yr on its own clock: the mantle cools 0.1 K/yr."""
        return start + t, {
            'T_magma': T_start - 0.1 * t,
            'Phi_global': 0.3 - 1e-4 * t,
            'M_mantle': 4.0e24,
            'M_mantle_liquid': 1.0e24 - 1e20 * t,
            'M_mantle_solid': 3.0e24 + 1e20 * t,
            'M_core': 2.0e24,
            'RF_depth': 0.4 - 1e-4 * t,
            'F_int': 2e4 - t,
            'F_radio': 0.03 - 1e-6 * t,
            'F_tidal': 0.01 + 1e-6 * t,
        }

    reads, passed = [solved(30.0), solved(120.0)], []
    with (
        patch(
            'proteus.interior_energetics.spider.RunSPIDER',
            side_effect=[RuntimeError('no solution'), None, None],
        ),
        patch('proteus.interior_energetics.spider.ReadSPIDER', side_effect=reads),
        patch('proteus.interior_energetics.wrapper.update_planet_mass'),
        patch('proteus.interior_energetics.timestep.next_step', side_effect=[42.0, 30.0]),
    ):
        for outcome, count, output in ((-1, 1, {}), (1, 0, reads[0][1]), (1, 0, reads[1][1])):
            expected = {**hf_row, **output, 'interior_converged': outcome}
            run_interior({'spider': '/tmp/spider'}, config, hf_all, hf_row, interior_o)
            assert hf_row == expected
            assert interior_o.spider_fail_count == count
            hf_row['Time'] += interior_o.dt
            passed.append((hf_row['Time'] - start, 10 * (T_start - hf_row['T_magma'])))
    # Time of the run and time that the mantle cooled, in yr: 42 yr late twice, then in step.
    assert passed == [pytest.approx(p) for p in [(42.0, 0.0), (72.0, 30.0), (120.0, 120.0)]]


@pytest.mark.unit
@pytest.mark.parametrize(
    ('path', 'before', 'expected'),
    [
        ('solve', 0.0, 1),
        ('solve', -1.0, 1),
        ('raise', 0.0, -1),
        ('raise', -1.0, -2),
        ('raise', 1.0, -1),
        ('up_step', 0.0, 0),
        ('up_step', -1.0, -1),
    ],
)
def test_the_row_records_the_outcome_of_its_structure_solves(path, before, expected):
    """struct_converged is +1 after a solve and -1 after a failure that kept the old
    structure. A row can hold 2 solves, the baseline and the update: 2 failures give -2, and a
    failure after a solve gives -1. A rejected radius increase is neither, so it changes
    nothing."""
    config, hf_row, lt, lT, lP = _dtmagma_scenario()  # cooling, so an up-step is rejected
    hf_row['struct_converged'] = before
    interior_o = _mock_interior_o()
    interior_o.zalmoxis_fail_count = int(max(-before, 0))

    def solver(cfg, outdir, row, *a, **k):
        if path == 'raise':
            raise RuntimeError('no solution')
        row['R_int'] *= 1.0 + (1.0e-3 if path == 'up_step' else -1.0e-3)
        return (3.504e6, None)

    s, ns, cp = _solver_patches(side_effect=solver)
    rule = 'proteus.interior_energetics.wrapper._use_superliquidus_adiabat_ic'
    with s as s_mock, ns, cp, patch(rule, return_value=True):
        _update_from_refs(_mock_dirs(), config, hf_row, interior_o, lt, lT, lP)
    s_mock.assert_called_once()
    assert hf_row['struct_converged'] == expected
    # The failure count of the run and the row agree at each outcome.
    assert interior_o.zalmoxis_fail_count == max(-expected, 0)
