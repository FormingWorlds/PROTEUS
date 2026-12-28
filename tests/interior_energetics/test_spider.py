"""
Unit tests for proteus.interior_energetics.spider module.

Tests entropy remapping, mesh blending, mesh file I/O, core-size
extraction, EOS range checking, JSON solution rewriting, and the
_try_spider() call-sequence builder (EOS path resolution, mesh handling).

Testing standards and documentation:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
- docs/Explanations/test_framework.md: Test tiers, physics invariants, and quality rules

Functions tested:
- _coresize_from_mesh(): Extract R_cmb/R_surf ratio from mesh file
- _check_eos_table_range(): Warn on EOS table limits
- _read_mesh_file(): Parse SPIDER external mesh file (all 8 columns)
- _write_mesh_file(): Write SPIDER mesh file with full precision
- _rewrite_json_solution(): Overwrite solution vector in SPIDER JSON
- blend_mesh_files(): Clamp mesh shift by linear blending
- remap_entropy_for_new_mesh(): Core remapping logic
- _try_spider(): SPIDER call-sequence building (EOS paths, mesh mode)
- RunSPIDER(): Retry ladder, and the refusal of an impossible entropy or temperature
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from proteus.config import read_config_object
from proteus.interior_energetics.spider import (
    RADIUS0,
    _check_eos_table_range,
    _coresize_from_mesh,
    _read_mesh_file,
    _rewrite_json_solution,
    _write_mesh_file,
    blend_mesh_files,
    get_all_output_times,
    remap_entropy_for_new_mesh,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


# Path to SPIDER output used for testing
SPIDER_JSON = os.path.join(
    os.path.dirname(__file__),
    os.pardir,
    os.pardir,
    'SPIDER',
    'output_standard',
    '0.json',
)


def _make_mesh_file(
    path: str,
    r_b: np.ndarray,
    r_s: np.ndarray,
    P_b: np.ndarray | None = None,
    rho_b: np.ndarray | None = None,
    g_b: np.ndarray | None = None,
    P_s: np.ndarray | None = None,
    rho_s: np.ndarray | None = None,
    g_s: np.ndarray | None = None,
) -> None:
    """Write a SPIDER-format mesh file.

    Optional arrays default to dummy values for backward compatibility.
    """
    nb = len(r_b)
    ns = len(r_s)
    if P_b is None:
        P_b = np.full(nb, 1e9)
    if rho_b is None:
        rho_b = np.full(nb, 4000.0)
    if g_b is None:
        g_b = np.full(nb, -9.81)
    if P_s is None:
        P_s = np.full(ns, 1e9)
    if rho_s is None:
        rho_s = np.full(ns, 4000.0)
    if g_s is None:
        g_s = np.full(ns, -9.81)

    with open(path, 'w') as f:
        f.write(f'# {nb} {ns}\n')
        for i in range(nb):
            f.write(f'{r_b[i]:.6f} {P_b[i]:.6e} {rho_b[i]:.6f} {g_b[i]:.6f}\n')
        for i in range(ns):
            f.write(f'{r_s[i]:.6f} {P_s[i]:.6e} {rho_s[i]:.6f} {g_s[i]:.6f}\n')


@pytest.fixture
def spider_json_dir():
    """Create a temporary directory with a copy of the reference SPIDER JSON."""
    tmp = tempfile.mkdtemp()
    yield tmp
    shutil.rmtree(tmp)


def _copy_json(spider_json_dir: str) -> str:
    """Copy the reference JSON to a temp dir and return the path."""
    dst = os.path.join(spider_json_dir, 'test.json')
    shutil.copy2(SPIDER_JSON, dst)
    return dst


def _get_mesh_arrays_from_json(json_path: str):
    """Extract physical radius and entropy arrays from a SPIDER JSON."""
    with open(json_path) as f:
        d = json.load(f)
    data = d['data']
    r_b = np.array([float(v) for v in data['radius_b']['values']]) * float(
        data['radius_b']['scaling']
    )
    r_s = np.array([float(v) for v in data['radius_s']['values']]) * float(
        data['radius_s']['scaling']
    )
    S_s = np.array([float(v) for v in data['S_s']['values']]) * float(data['S_s']['scaling'])
    return r_b, r_s, S_s


# ============================================================================
# test _read_mesh_file (all 8 columns)
# ============================================================================


@pytest.mark.unit
def test_read_mesh_file_roundtrip(spider_json_dir):
    """Write a mesh file and verify _read_mesh_file parses all 8 arrays back.

    Uses realistic Earth-like radii (6371 km surface, 3504 km CMB) with
    50 basic and 49 staggered nodes to match SPIDER's default grid.
    """
    N_b = 50
    N_s = N_b - 1
    r_b = np.linspace(6.371e6, 3.504e6, N_b)
    r_s = 0.5 * (r_b[:-1] + r_b[1:])
    P_b = np.linspace(1e5, 130e9, N_b)
    rho_b = np.linspace(3500, 5500, N_b)
    g_b = np.linspace(-9.81, -10.5, N_b)
    P_s = 0.5 * (P_b[:-1] + P_b[1:])
    rho_s = 0.5 * (rho_b[:-1] + rho_b[1:])
    g_s = 0.5 * (g_b[:-1] + g_b[1:])

    mesh_path = os.path.join(spider_json_dir, 'mesh.dat')
    _make_mesh_file(mesh_path, r_b, r_s, P_b, rho_b, g_b, P_s, rho_s, g_s)

    result = _read_mesh_file(mesh_path)
    assert len(result) == 8

    r_b_read, P_b_read, rho_b_read, g_b_read = result[:4]
    r_s_read, P_s_read, rho_s_read, g_s_read = result[4:]

    assert len(r_b_read) == N_b
    assert len(r_s_read) == N_s
    np.testing.assert_allclose(r_b_read, r_b, rtol=1e-6)
    np.testing.assert_allclose(r_s_read, r_s, rtol=1e-6)
    np.testing.assert_allclose(P_b_read, P_b, rtol=1e-5)
    np.testing.assert_allclose(rho_b_read, rho_b, rtol=1e-5)
    np.testing.assert_allclose(g_b_read, g_b, rtol=1e-5)
    np.testing.assert_allclose(P_s_read, P_s, rtol=1e-5)
    np.testing.assert_allclose(rho_s_read, rho_s, rtol=1e-5)
    np.testing.assert_allclose(g_s_read, g_s, rtol=1e-5)


@pytest.mark.unit
def test_read_mesh_file_all_columns(spider_json_dir):
    """Verify all 8 returned arrays have correct types and shapes.

    Uses a small 5-node mesh to ensure parsing works for minimal grids.
    """
    N_b = 5
    N_s = 4
    r_b = np.linspace(6.371e6, 3.504e6, N_b)
    r_s = 0.5 * (r_b[:-1] + r_b[1:])

    mesh_path = os.path.join(spider_json_dir, 'mesh.dat')
    _make_mesh_file(mesh_path, r_b, r_s)

    result = _read_mesh_file(mesh_path)
    assert len(result) == 8
    for arr in result[:4]:
        assert isinstance(arr, np.ndarray)
        assert len(arr) == N_b
    for arr in result[4:]:
        assert isinstance(arr, np.ndarray)
        assert len(arr) == N_s


# ============================================================================
# test blend_mesh_files
# ============================================================================


@pytest.mark.unit
def test_blend_mesh_large_shift(spider_json_dir):
    """A 39% radius shift should be clamped to 5% by blending.

    Verifies that the blended file has radii within 5% of the old mesh
    and that the function returns the actual (pre-blend) shift.
    """
    N_b = 20
    r_b_old = np.linspace(6.371e6, 3.504e6, N_b)
    r_s_old = 0.5 * (r_b_old[:-1] + r_b_old[1:])
    r_b_new = r_b_old * 1.39  # 39% shift
    r_s_new = r_s_old * 1.39

    old_path = os.path.join(spider_json_dir, 'old.dat')
    new_path = os.path.join(spider_json_dir, 'new.dat')
    _make_mesh_file(old_path, r_b_old, r_s_old)
    _make_mesh_file(new_path, r_b_new, r_s_new)

    actual_shift = blend_mesh_files(old_path, new_path, max_shift=0.05)
    assert actual_shift == pytest.approx(0.39, rel=1e-3)

    # Read blended mesh and verify shift is clamped
    r_b_blended = _read_mesh_file(new_path)[0]
    blended_shift = np.max(np.abs(r_b_blended - r_b_old) / np.abs(r_b_old))
    assert blended_shift == pytest.approx(0.05, rel=1e-3)


@pytest.mark.unit
def test_blend_mesh_small_shift(spider_json_dir):
    """A 2% shift below the 5% threshold should pass through unchanged.

    The new mesh file should not be modified.
    """
    N_b = 20
    r_b_old = np.linspace(6.371e6, 3.504e6, N_b)
    r_s_old = 0.5 * (r_b_old[:-1] + r_b_old[1:])
    r_b_new = r_b_old * 1.02
    r_s_new = r_s_old * 1.02

    old_path = os.path.join(spider_json_dir, 'old.dat')
    new_path = os.path.join(spider_json_dir, 'new.dat')
    _make_mesh_file(old_path, r_b_old, r_s_old)
    _make_mesh_file(new_path, r_b_new, r_s_new)

    # Record file content before blend
    with open(new_path) as f:
        content_before = f.read()

    actual_shift = blend_mesh_files(old_path, new_path, max_shift=0.05)
    assert actual_shift == pytest.approx(0.02, rel=1e-3)

    # File should be untouched
    with open(new_path) as f:
        content_after = f.read()
    assert content_before == content_after


@pytest.mark.unit
def test_blend_mesh_no_old_file(spider_json_dir):
    """Missing old mesh file should return 0.0 and leave new file untouched."""
    N_b = 10
    r_b_new = np.linspace(6.371e6, 3.504e6, N_b)
    r_s_new = 0.5 * (r_b_new[:-1] + r_b_new[1:])

    old_path = os.path.join(spider_json_dir, 'nonexistent.dat')
    new_path = os.path.join(spider_json_dir, 'new.dat')
    _make_mesh_file(new_path, r_b_new, r_s_new)

    with open(new_path) as f:
        content_before = f.read()

    actual_shift = blend_mesh_files(old_path, new_path, max_shift=0.05)
    assert actual_shift == pytest.approx(0.0, abs=1e-12)

    with open(new_path) as f:
        content_after = f.read()
    assert content_before == content_after


@pytest.mark.unit
def test_blend_mesh_format_correct(spider_json_dir):
    """Blended mesh file should have correct header, descending r, negative g,
    and staggered nodes between basic nodes.
    """
    N_b = 20
    N_s = N_b - 1
    r_b_old = np.linspace(6.371e6, 3.504e6, N_b)
    r_s_old = 0.5 * (r_b_old[:-1] + r_b_old[1:])
    g_b_old = np.linspace(-9.81, -10.5, N_b)
    g_s_old = 0.5 * (g_b_old[:-1] + g_b_old[1:])

    r_b_new = r_b_old * 1.20  # 20% shift
    r_s_new = r_s_old * 1.20
    g_b_new = g_b_old * 1.20
    g_s_new = g_s_old * 1.20

    old_path = os.path.join(spider_json_dir, 'old.dat')
    new_path = os.path.join(spider_json_dir, 'new.dat')
    _make_mesh_file(old_path, r_b_old, r_s_old, g_b=g_b_old, g_s=g_s_old)
    _make_mesh_file(new_path, r_b_new, r_s_new, g_b=g_b_new, g_s=g_s_new)

    blend_mesh_files(old_path, new_path, max_shift=0.05)

    # Parse blended file
    r_b_bl, P_b_bl, rho_b_bl, g_b_bl, r_s_bl, P_s_bl, rho_s_bl, g_s_bl = _read_mesh_file(
        new_path
    )

    # Header: correct counts
    assert len(r_b_bl) == N_b
    assert len(r_s_bl) == N_s

    # Radii should be descending (surface to CMB)
    assert np.all(np.diff(r_b_bl) < 0)
    assert np.all(np.diff(r_s_bl) < 0)

    # Gravity should be negative
    assert np.all(g_b_bl < 0)
    assert np.all(g_s_bl < 0)

    # Staggered nodes should be between adjacent basic nodes
    for i in range(N_s):
        assert r_b_bl[i] > r_s_bl[i] > r_b_bl[i + 1]


# ============================================================================
# test mesh convergence trigger
# ============================================================================


@pytest.mark.unit
def test_mesh_convergence_trigger():
    """Verify the mesh convergence trigger fires at the short interval
    when mesh_shift_active=True, and uses normal triggers when False.

    Tests the early-exit paths of update_structure_from_interior without
    invoking the Zalmoxis solver.  Case 1 (trigger fires) patches the
    solver at its source module since it is imported locally.
    """
    from unittest.mock import MagicMock, patch

    from tests.interior_energetics.test_wrapper import _update_from_refs

    # Create minimal config mock
    config = MagicMock()
    config.interior_struct.zalmoxis.update_interval = 1000.0
    config.interior_struct.zalmoxis.update_min_interval = 100.0
    config.interior_struct.zalmoxis.update_dtmagma_frac = 0.03
    config.interior_struct.zalmoxis.update_dphi_abs = 0.05
    config.interior_struct.zalmoxis.mesh_max_shift = 0.05
    config.interior_struct.zalmoxis.mesh_convergence_interval = 10.0
    config.planet.temperature_mode = 'isothermal'
    config.interior_struct.zalmoxis.num_levels = 50
    config.interior_energetics.module = 'spider'

    dirs = {
        'output': '/tmp/test_output',
        'spider': '/tmp/spider',
        'spider_mesh': '/tmp/test_mesh.dat',
        'spider_mesh_prev': '/tmp/test_mesh.dat.prev',
    }

    hf_row = {
        'Time': 50.0,
        'T_magma': 3000.0,
        'Phi_global': 0.8,
        'R_int': 6.371e6,
        'gravity': 9.81,
    }
    interior_o = MagicMock()
    interior_o.radius = np.linspace(6.371e6, 3.504e6, 50)
    interior_o.temp = np.full(49, 3000.0)
    # Real integer: the per-run failure counter is incremented and
    # compared by the code under test.
    interior_o.zalmoxis_fail_count = 0

    # Case 1: mesh_shift_active=True, elapsed=15 yr (> convergence_interval=10)
    # Should trigger despite being under floor (100 yr)
    dirs['mesh_shift_active'] = True
    last_struct_time = 35.0  # elapsed = 50 - 35 = 15 yr
    last_Tmagma = 3000.0
    last_Phi = 0.8

    # Patch zalmoxis_solver at its source module (locally imported)
    with (
        patch('proteus.interior_struct.zalmoxis.zalmoxis_solver', return_value=(3.504e6, None)),
        patch('proteus.interior_energetics.wrapper._structure_core_table', return_value=None),
        patch('proteus.interior_energetics.wrapper.np.savetxt'),
        patch('proteus.interior_energetics.wrapper.shutil.copy2'),
    ):
        result = _update_from_refs(
            dirs, config, hf_row, interior_o, last_struct_time, last_Tmagma, last_Phi
        )
    # Should have triggered (returned updated values)
    assert result[0] == pytest.approx(50.0, rel=1e-12)  # last_struct_time updated to current

    # Case 2: mesh_shift_active=False, elapsed=15 yr (< floor 100 yr)
    # Should NOT trigger (floor blocks)
    dirs['mesh_shift_active'] = False
    last_struct_time = 35.0
    result = _update_from_refs(
        dirs, config, hf_row, interior_o, last_struct_time, last_Tmagma, last_Phi
    )
    assert result[0] == last_struct_time

    # Case 3: mesh_shift_active=True, elapsed=5 yr (< convergence_interval=10)
    # Should NOT trigger (below convergence interval)
    dirs['mesh_shift_active'] = True
    last_struct_time = 45.0  # elapsed = 50 - 45 = 5 yr
    result = _update_from_refs(
        dirs, config, hf_row, interior_o, last_struct_time, last_Tmagma, last_Phi
    )
    assert result[0] == last_struct_time


# ============================================================================
# test remap_entropy_for_new_mesh
# ============================================================================


@pytest.mark.unit
@pytest.mark.skipif(not os.path.isfile(SPIDER_JSON), reason='SPIDER output not available')
def test_remap_entropy_identity(spider_json_dir):
    """Identical old and new mesh should produce no change.

    When the mesh file has the same radii as the JSON, the max relative
    radius difference is below the 1e-10 threshold, so the function
    should return False and leave the JSON untouched.
    """
    test_json = _copy_json(spider_json_dir)
    r_b, r_s, _ = _get_mesh_arrays_from_json(test_json)

    mesh_path = os.path.join(spider_json_dir, 'mesh.dat')
    _make_mesh_file(mesh_path, r_b, r_s)

    result = remap_entropy_for_new_mesh(test_json, mesh_path, r_b[0])
    assert result is False

    # Solution should be bit-identical to original
    with open(SPIDER_JSON) as f:
        orig = json.load(f)
    with open(test_json) as f:
        after = json.load(f)

    orig_vals = orig['solution']['subdomain data'][0]['values']
    after_vals = after['solution']['subdomain data'][0]['values']
    assert orig_vals == after_vals


@pytest.mark.unit
@pytest.mark.skipif(not os.path.isfile(SPIDER_JSON), reason='SPIDER output not available')
def test_remap_entropy_small_shift(spider_json_dir):
    """A 1% mesh shift should produce a correctly interpolated entropy profile.

    After remapping, the new dS/dxi + S0, when reconstructed on the new xi
    grid, should match the entropy interpolated from old to new positions.
    """
    test_json = _copy_json(spider_json_dir)
    r_b_old, r_s_old, S_s_old = _get_mesh_arrays_from_json(test_json)

    # Create a 1% shifted mesh
    r_b_new = r_b_old * 1.01
    r_s_new = r_s_old * 1.01
    mesh_path = os.path.join(spider_json_dir, 'mesh.dat')
    _make_mesh_file(mesh_path, r_b_new, r_s_new)

    result = remap_entropy_for_new_mesh(test_json, mesh_path, r_b_old[0])
    assert result is True

    # Read back and reconstruct S(xi) using SPIDER's forward algorithm
    with open(test_json) as f:
        jdata = json.load(f)
    sd = jdata['solution']['subdomain data']
    dSdxi = np.array([float(v) for v in sd[0]['values']])
    S0 = float(sd[1]['values'][0])
    S0_scaling = float(sd[1]['scaling'])

    N_b = len(r_b_new)
    N_s = N_b - 1
    R_surf = r_b_new[0]
    R_cmb = r_b_new[-1]
    coresize = R_cmb / R_surf
    radius_nondim = R_surf / RADIUS0
    dx_b = -radius_nondim * (1.0 - coresize) / (N_b - 1)
    xi_s = np.array(
        [radius_nondim * coresize - 0.5 * dx_b - (N_s - 1 - i) * dx_b for i in range(N_s)]
    )

    # Forward reconstruction (from util.c set_entropy_reconstruction_from_ctx)
    S_recon = np.zeros(N_s)
    for i in range(1, N_b - 1):
        S_recon[i] = dSdxi[i] * (xi_s[i] - xi_s[i - 1]) + S_recon[i - 1]
    S_recon += S0
    S_recon_phys = S_recon * S0_scaling

    # Expected: interpolation of old S(r) onto new positions
    S_expected = np.interp(r_s_new[::-1], r_s_old[::-1], S_s_old[::-1])[::-1]

    np.testing.assert_allclose(S_recon_phys, S_expected, rtol=1e-12)


@pytest.mark.unit
@pytest.mark.skipif(not os.path.isfile(SPIDER_JSON), reason='SPIDER output not available')
def test_remap_entropy_preserves_volatiles(spider_json_dir):
    """Subdomains beyond 0 and 1 must be left untouched by the remap.

    Injects a fake subdomain 2 (volatile partial pressures) and verifies
    that it survives the remap unchanged.
    """
    test_json = _copy_json(spider_json_dir)
    r_b_old, r_s_old, _ = _get_mesh_arrays_from_json(test_json)

    # Inject a fake volatile subdomain
    with open(test_json) as f:
        jdata = json.load(f)
    fake_volatile = {
        'subdomain': 2,
        'description': 'volatile partial pressures',
        'units': 'Pa',
        'size': 3,
        'scaling': '1.0e5',
        'scaled': 'false',
        'values': ['0.123456789', '0.987654321', '0.555555555'],
    }
    jdata['solution']['subdomain data'].append(fake_volatile)
    jdata['solution']['subdomains'] = 3
    with open(test_json, 'w') as f:
        json.dump(jdata, f, indent=2)

    # Create shifted mesh and remap
    r_b_new = r_b_old * 1.005
    r_s_new = r_s_old * 1.005
    mesh_path = os.path.join(spider_json_dir, 'mesh.dat')
    _make_mesh_file(mesh_path, r_b_new, r_s_new)

    result = remap_entropy_for_new_mesh(test_json, mesh_path, r_b_old[0])
    assert result is True

    # Verify subdomain 2 is unchanged
    with open(test_json) as f:
        jdata_after = json.load(f)
    sd2 = jdata_after['solution']['subdomain data'][2]
    assert sd2['values'] == fake_volatile['values']
    assert sd2['description'] == fake_volatile['description']


@pytest.mark.unit
@pytest.mark.skipif(not os.path.isfile(SPIDER_JSON), reason='SPIDER output not available')
def test_remap_entropy_node_count_mismatch(spider_json_dir):
    """If the new mesh has different node count, remap should return False."""
    test_json = _copy_json(spider_json_dir)
    r_b_old, _, _ = _get_mesh_arrays_from_json(test_json)

    # Create mesh with wrong node count
    r_b_wrong = np.linspace(6.371e6, 3.504e6, 30)
    r_s_wrong = 0.5 * (r_b_wrong[:-1] + r_b_wrong[1:])
    mesh_path = os.path.join(spider_json_dir, 'mesh.dat')
    _make_mesh_file(mesh_path, r_b_wrong, r_s_wrong)

    # Snapshot JSON content before the call.
    with open(test_json, 'rb') as f:
        before = f.read()

    result = remap_entropy_for_new_mesh(test_json, mesh_path, r_b_old[0])
    assert result is False
    # Discrimination: a node-count mismatch must abort before any
    # write; the JSON must be byte-identical afterwards. A regression
    # that wrote a truncated subdomain vector (the 30-node interpolant
    # into the original-size slot) would still return False but mutate
    # the file.
    with open(test_json, 'rb') as f:
        assert f.read() == before


@pytest.mark.unit
@pytest.mark.skipif(not os.path.isfile(SPIDER_JSON), reason='SPIDER output not available')
def test_remap_entropy_on_blended_mesh(spider_json_dir):
    """Entropy remap on a 5%-clamped (blended) mesh produces correct S(r).

    Simulates the real workflow: Zalmoxis produces a 20% shifted mesh,
    blend_mesh_files clamps it to 5%, then remap_entropy_for_new_mesh
    adjusts the entropy. The result should be a valid interpolation.
    """
    test_json = _copy_json(spider_json_dir)
    r_b_old, r_s_old, S_s_old = _get_mesh_arrays_from_json(test_json)

    # Create old mesh (matching JSON)
    old_mesh = os.path.join(spider_json_dir, 'old.dat')
    _make_mesh_file(old_mesh, r_b_old, r_s_old)

    # Create 20% shifted new mesh
    new_mesh = os.path.join(spider_json_dir, 'new.dat')
    r_b_new = r_b_old * 1.20
    r_s_new = r_s_old * 1.20
    _make_mesh_file(new_mesh, r_b_new, r_s_new)

    # Blend to 5%
    actual_shift = blend_mesh_files(old_mesh, new_mesh, max_shift=0.05)
    assert actual_shift > 0.05  # confirms blending occurred

    # Read blended mesh
    r_b_blended = _read_mesh_file(new_mesh)[0]
    r_s_blended = _read_mesh_file(new_mesh)[4]

    # Remap entropy onto blended mesh
    result = remap_entropy_for_new_mesh(test_json, new_mesh, r_b_old[0])
    assert result is True

    # Verify reconstructed entropy is reasonable
    with open(test_json) as f:
        jdata = json.load(f)
    sd = jdata['solution']['subdomain data']
    S0_scaling = float(sd[1]['scaling'])
    dSdxi = np.array([float(v) for v in sd[0]['values']])
    S0 = float(sd[1]['values'][0])

    N_b = len(r_b_blended)
    N_s = N_b - 1
    R_surf = r_b_blended[0]
    R_cmb = r_b_blended[-1]
    coresize = R_cmb / R_surf
    radius_nondim = R_surf / RADIUS0
    dx_b = -radius_nondim * (1.0 - coresize) / (N_b - 1)
    xi_s = np.array(
        [radius_nondim * coresize - 0.5 * dx_b - (N_s - 1 - i) * dx_b for i in range(N_s)]
    )

    S_recon = np.zeros(N_s)
    for i in range(1, N_b - 1):
        S_recon[i] = dSdxi[i] * (xi_s[i] - xi_s[i - 1]) + S_recon[i - 1]
    S_recon += S0
    S_recon_phys = S_recon * S0_scaling

    # Expected: interpolation of old S(r) onto blended positions
    S_expected = np.interp(r_s_blended[::-1], r_s_old[::-1], S_s_old[::-1])[::-1]

    np.testing.assert_allclose(S_recon_phys, S_expected, rtol=1e-12)


# ============================================================================
# test _coresize_from_mesh
# ============================================================================


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_coresize_from_mesh_earth_like(spider_json_dir):
    """Earth-like mesh (coresize=0.55) should return correct ratio."""
    N_b = 50
    r_b = np.linspace(6.371e6, 6.371e6 * 0.55, N_b)
    r_s = 0.5 * (r_b[:-1] + r_b[1:])
    mesh_path = os.path.join(spider_json_dir, 'mesh.dat')
    _make_mesh_file(mesh_path, r_b, r_s)

    coresize = _coresize_from_mesh(mesh_path)
    assert coresize == pytest.approx(0.55, rel=1e-6)
    # Physics boundedness: a core-to-surface radius ratio must lie
    # strictly inside (0, 1). A regression that swapped surface and CMB
    # nodes would return 1/0.55 ~ 1.818, outside the open interval.
    assert 0.0 < coresize < 1.0


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_coresize_from_mesh_small_core(spider_json_dir):
    """CMF=0.1 (coresize~0.46) returns plausible ratio < 0.5."""
    N_b = 20
    r_b = np.linspace(8.0e6, 8.0e6 * 0.46, N_b)
    r_s = 0.5 * (r_b[:-1] + r_b[1:])
    mesh_path = os.path.join(spider_json_dir, 'mesh.dat')
    _make_mesh_file(mesh_path, r_b, r_s)

    coresize = _coresize_from_mesh(mesh_path)
    assert coresize == pytest.approx(0.46, rel=1e-6)
    # Physics boundedness: the small-core regime must return a ratio
    # strictly below 0.5 (CMF=0.1 implies coresize < 0.5 for any
    # plausible mantle density). A regression that returned an
    # absolute radius (3.68e6 m) or 1 - ratio (0.54) would fail.
    assert coresize < 0.5


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_coresize_from_mesh_minimal(spider_json_dir):
    """Minimal 3-node mesh still returns correct ratio."""
    r_b = np.array([1e7, 7e6, 5e6])
    r_s = np.array([8.5e6, 6e6])
    mesh_path = os.path.join(spider_json_dir, 'mesh.dat')
    _make_mesh_file(mesh_path, r_b, r_s)

    coresize = _coresize_from_mesh(mesh_path)
    assert coresize == pytest.approx(0.5, rel=1e-6)
    # Discrimination: re-pin against the explicit r_cmb / r_surface
    # division to guard against an off-by-one that reads node[nb-2]
    # instead of node[nb-1] as the CMB (that regression would return
    # 7e6 / 1e7 = 0.7, not 0.5).
    assert coresize == pytest.approx(r_b[-1] / r_b[0], rel=1e-12)


# ============================================================================
# test _write_mesh_file and round-trip with _read_mesh_file
# ============================================================================


@pytest.mark.unit
def test_write_mesh_file_roundtrip(spider_json_dir):
    """Write and read back a mesh file, verifying full-precision round-trip."""
    N_b = 50
    r_b = np.linspace(6.371e6, 3.504e6, N_b)
    r_s = 0.5 * (r_b[:-1] + r_b[1:])
    P_b = np.linspace(1e5, 130e9, N_b)
    rho_b = np.linspace(3500, 5500, N_b)
    g_b = np.linspace(-9.81, -10.5, N_b)
    P_s = 0.5 * (P_b[:-1] + P_b[1:])
    rho_s = 0.5 * (rho_b[:-1] + rho_b[1:])
    g_s = 0.5 * (g_b[:-1] + g_b[1:])

    mesh_path = os.path.join(spider_json_dir, 'mesh.dat')
    _write_mesh_file(mesh_path, r_b, P_b, rho_b, g_b, r_s, P_s, rho_s, g_s)

    result = _read_mesh_file(mesh_path)
    np.testing.assert_allclose(result[0], r_b, rtol=1e-14)
    np.testing.assert_allclose(result[1], P_b, rtol=1e-14)
    np.testing.assert_allclose(result[2], rho_b, rtol=1e-14)
    np.testing.assert_allclose(result[3], g_b, rtol=1e-14)
    np.testing.assert_allclose(result[4], r_s, rtol=1e-14)
    np.testing.assert_allclose(result[5], P_s, rtol=1e-14)
    np.testing.assert_allclose(result[6], rho_s, rtol=1e-14)
    np.testing.assert_allclose(result[7], g_s, rtol=1e-14)


@pytest.mark.unit
def test_write_mesh_file_format(spider_json_dir):
    """Verify the output file uses .15e format and correct header."""
    r_b = np.array([6.371e6, 3.504e6])
    r_s = np.array([4.937e6])
    P_b = np.array([0.0, 1.377e11])
    rho_b = np.array([3500.0, 5500.0])
    g_b = np.array([-9.81, -10.5])
    P_s = np.array([6.885e10])
    rho_s = np.array([4500.0])
    g_s = np.array([-10.15])

    mesh_path = os.path.join(spider_json_dir, 'mesh.dat')
    _write_mesh_file(mesh_path, r_b, P_b, rho_b, g_b, r_s, P_s, rho_s, g_s)

    with open(mesh_path) as f:
        header = f.readline()
        first_line = f.readline()

    assert header.strip() == '# 2 1'
    # .15e format produces strings like "6.371000000000000e+06"
    assert 'e+' in first_line or 'e-' in first_line


# ============================================================================
# test _rewrite_json_solution
# ============================================================================


@pytest.mark.unit
@pytest.mark.skipif(not os.path.isfile(SPIDER_JSON), reason='SPIDER output not available')
def test_rewrite_json_solution_updates_values(spider_json_dir):
    """Verify that subdomain 0 and 1 values are correctly overwritten."""
    test_json = _copy_json(spider_json_dir)

    with open(test_json) as f:
        orig = json.load(f)
    n_basic = int(orig['solution']['subdomain data'][0]['size'])

    new_dSdxi = np.linspace(-1.0, -0.5, n_basic)
    new_S0 = 0.42

    _rewrite_json_solution(test_json, new_dSdxi, new_S0)

    with open(test_json) as f:
        modified = json.load(f)
    sd = modified['solution']['subdomain data']

    # Check subdomain 0 updated
    for i, v in enumerate(sd[0]['values']):
        assert pytest.approx(float(v), rel=1e-15) == new_dSdxi[i]

    # Check subdomain 1 updated
    assert pytest.approx(float(sd[1]['values'][0]), rel=1e-15) == new_S0


@pytest.mark.unit
@pytest.mark.skipif(not os.path.isfile(SPIDER_JSON), reason='SPIDER output not available')
def test_rewrite_json_solution_preserves_structure(spider_json_dir):
    """JSON structure and non-solution fields remain intact after rewrite."""
    test_json = _copy_json(spider_json_dir)

    with open(test_json) as f:
        orig = json.load(f)

    n_basic = int(orig['solution']['subdomain data'][0]['size'])
    _rewrite_json_solution(test_json, np.zeros(n_basic), 1.0)

    with open(test_json) as f:
        modified = json.load(f)

    # Non-solution fields preserved
    assert modified['data']['radius_b']['scaling'] == orig['data']['radius_b']['scaling']
    assert modified['step'] == orig['step']


# ============================================================================
# test _check_eos_table_range
# ============================================================================


def _make_eos_table(path, head=5, nx=10, ny=10, x_scale=1e9, y_scale=1.0, y_max=3000.0):
    """Write a minimal fake P-S EOS table for testing."""
    with open(path, 'w') as f:
        f.write(f'# {head} {nx} {ny}\n')
        for _ in range(head - 2):
            f.write('# filler\n')
        f.write(f'# {x_scale} {y_scale} 1.0\n')
        y_min = 1000.0
        dy = (y_max - y_min) / max(ny - 1, 1)
        for j in range(ny):
            y_val = y_min + j * dy
            for i in range(nx):
                f.write(f'{float(i) / nx} {y_val / y_scale} 5000.0\n')


@pytest.mark.unit
def test_check_eos_range_entropy_mismatch(spider_json_dir, caplog):
    """Warn when solid entropy range is narrower than melt."""
    eos_dir = spider_json_dir
    _make_eos_table(os.path.join(eos_dir, 'density_solid.dat'), y_max=2400.0)
    _make_eos_table(os.path.join(eos_dir, 'density_melt.dat'), y_max=3200.0)

    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.spider'):
        _check_eos_table_range(eos_dir, None, 100e9)
    spider_warnings = [r for r in caplog.records if 'spider' in r.name]
    assert any('narrower' in r.message for r in spider_warnings)
    # Discrimination: exactly one entropy-range warning fires (not zero,
    # not two). The rendered message must mention the narrow solid
    # maximum (2400) and the wider melt maximum (3200). A regression
    # that swapped solid/melt argument order would invert which bound
    # appears next to the "narrower" tag.
    assert len(spider_warnings) == 1
    rendered = spider_warnings[0].getMessage()
    assert '2400' in rendered and '3200' in rendered


@pytest.mark.unit
def test_check_eos_range_high_pressure(spider_json_dir, caplog):
    """High CMB pressure still triggers entropy range warning when solid range is narrow."""
    eos_dir = spider_json_dir
    _make_eos_table(os.path.join(eos_dir, 'density_solid.dat'), y_max=2400.0)
    _make_eos_table(os.path.join(eos_dir, 'density_melt.dat'), y_max=3200.0)

    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.spider'):
        _check_eos_table_range(eos_dir, None, 500e9)
    spider_warnings = [r for r in caplog.records if 'spider' in r.name]
    assert any('narrower' in r.message for r in spider_warnings)
    # Discrimination: the entropy-range predicate depends only on the
    # solid vs melt extents, not on P_cmb. A regression that gated the
    # check on a P_cmb threshold (e.g. only warn above 400 GPa) would
    # still fire here but mask the unconditional-warning contract;
    # checking exactly one warning rules out doubled emission too.
    assert len(spider_warnings) == 1


@pytest.mark.unit
def test_check_eos_range_missing_files(spider_json_dir):
    """Missing EOS files should return silently (non-critical check)."""
    # Discriminating pre-check: the EOS files are genuinely absent, so the
    # silent pass exercised the missing-files branch (not a noop wrapper).
    assert not os.path.exists(os.path.join(spider_json_dir, 'density_solid.dat'))
    assert not os.path.exists(os.path.join(spider_json_dir, 'density_melt.dat'))
    result = _check_eos_table_range(spider_json_dir, None, 500e9)
    assert result is None  # contract: missing-files path returns None silently


@pytest.mark.unit
def test_check_eos_range_no_warnings(spider_json_dir, caplog):
    """Safe conditions (equal ranges, P < 400 GPa) produce no warnings."""
    eos_dir = spider_json_dir
    _make_eos_table(os.path.join(eos_dir, 'density_solid.dat'), y_max=3200.0)
    _make_eos_table(os.path.join(eos_dir, 'density_melt.dat'), y_max=3200.0)

    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.spider'):
        result = _check_eos_table_range(eos_dir, None, 100e9)
    spider_warnings = [r for r in caplog.records if 'spider' in r.name]
    assert len(spider_warnings) == 0
    # Discrimination: the safe-conditions path must return None without
    # raising. A regression that tripped the parse-failure except branch
    # on a malformed-but-readable header would also produce zero
    # spider-named warnings; pinning the return value distinguishes
    # the successful-parse-no-warning branch from the silent fail-out.
    assert result is None


@pytest.mark.unit
def test_check_eos_range_parse_failure(spider_json_dir):
    """Malformed EOS tables should return silently (parse failure path)."""
    eos_dir = spider_json_dir
    # Write garbage that will fail to parse
    with open(os.path.join(eos_dir, 'density_solid.dat'), 'w') as f:
        f.write('not a valid header\n')
    with open(os.path.join(eos_dir, 'density_melt.dat'), 'w') as f:
        f.write('also garbage\n')
    # Should not crash; hits the except (ValueError, IndexError, IOError) path
    result = _check_eos_table_range(eos_dir, None, 500e9)
    assert result is None  # contract: parse-failure path returns None silently
    # Discriminating check: the EOS files exist but their content is unparseable;
    # only the except-branch can produce a silent pass on this row.
    assert os.path.exists(os.path.join(eos_dir, 'density_solid.dat'))
    assert os.path.exists(os.path.join(eos_dir, 'density_melt.dat'))


# ============================================================================
# test _try_spider call-sequence building
# ============================================================================


_EOS_FILE_NAMES = [
    'density_melt.dat',
    'density_solid.dat',
    'thermal_exp_melt.dat',
    'thermal_exp_solid.dat',
    'heat_capacity_melt.dat',
    'heat_capacity_solid.dat',
    'adiabat_temp_grad_melt.dat',
    'adiabat_temp_grad_solid.dat',
    'temperature_melt.dat',
    'temperature_solid.dat',
]


def _setup_spider_env(tmp_path, *, with_mesh=False):
    """Create directories, fake files, and config for _try_spider tests.

    Returns (dirs, config, hf_row, eos_base, mc_base, mesh_path_or_None).
    eos_base and mc_base are the parents to patch EOS_DYNAMIC_DIR and
    MELTING_CURVES_DIR module-level constants.
    """
    spider_dir = tmp_path / 'spider'
    spider_dir.mkdir()
    # Fake spider executable
    spider_exec = spider_dir / 'spider'
    spider_exec.write_text('#!/bin/sh\nexit 0')
    spider_exec.chmod(0o755)

    output_dir = tmp_path / 'output'
    output_dir.mkdir()
    data_dir = output_dir / 'data'
    data_dir.mkdir()

    # EOS directory matching config.interior_energetics.eos_dir
    eos_base = tmp_path / 'eos_dynamic'
    eos_dir = eos_base / 'WolfBower2018_MgSiO3' / 'P-S'
    eos_dir.mkdir(parents=True)
    for name in _EOS_FILE_NAMES:
        _make_eos_table(str(eos_dir / name))

    # Melting curves directory matching config.interior_energetics.melting_dir
    mc_base = tmp_path / 'melting_curves'
    mc_dir = mc_base / 'Wolf_Bower+2018'
    mc_dir.mkdir(parents=True)
    (mc_dir / 'liquidus_P-S.dat').write_text('dummy')
    (mc_dir / 'solidus_P-S.dat').write_text('dummy')

    config = MagicMock()
    # Unified tolerance fields (rtol/atol at top level).
    # matprop_smooth_width is SPIDER-specific (spider subsection).
    config.interior_energetics.rtol = 1e-4
    config.interior_energetics.atol = 1e-4
    config.interior_energetics.spider.tolerance_rel = 1e-4
    config.interior_energetics.tmagma_rtol = 0.02
    config.interior_energetics.tmagma_atol = 100.0
    config.interior_energetics.mixing_length = 'nearest'
    config.interior_energetics.spider.solver_type = 'cv_bdf'
    config.interior_energetics.trans_conduction = True
    config.interior_energetics.trans_convection = True
    config.interior_energetics.trans_mixing = True
    config.interior_energetics.trans_grav_sep = False
    config.interior_energetics.spider.matprop_smooth_width = 0.1
    config.interior_energetics.heat_tidal = False
    config.interior_energetics.heat_radiogenic = False
    config.interior_energetics.grain_size = 1e-3
    config.interior_energetics.rfront_loc = 0.4
    config.interior_energetics.rfront_wid = 0.15
    config.interior_energetics.num_levels = 50
    # Physics-constant fields shared across Aragog and SPIDER
    config.interior_energetics.melt_log10visc = 2.0
    config.interior_energetics.solid_log10visc = 22.0
    config.interior_energetics.melt_cond = 4.0
    config.interior_energetics.solid_cond = 4.0
    config.interior_energetics.adams_williamson_rhos = 4078.95095544
    config.interior_energetics.adams_williamson_beta = 1.1115348931e-07
    config.interior_energetics.eddy_diffusivity_thermal = 1.0
    config.interior_energetics.eddy_diffusivity_chemical = 1.0
    config.planet.tsurf_init = 4000.0
    config.interior_energetics.kappah_floor = 0.0
    config.interior_energetics.flux_guess = -1
    config.interior_struct.eos_dir = 'WolfBower2018_MgSiO3'
    config.interior_struct.melting_dir = 'Wolf_Bower+2018'
    config.outgas.fO2_shift_IW = 0.0
    config.interior_struct.core_frac = 0.55
    config.interior_struct.core_density = 12500.0
    config.interior_struct.core_heatcap = 880.0

    dirs = {
        'spider': str(spider_dir),
        'output': str(output_dir) + '/',
        'output/data': str(data_dir),
        'proteus': str(tmp_path),
    }

    hf_row = {
        'Time': 0.0,
        'F_atm': 100.0,
        'T_eqm': 255.0,
        'R_int': 6.371e6,
        'gravity': 9.81,
        'T_magma': 3000.0,
    }

    mesh_path = None
    if with_mesh:
        N_b = 50
        r_b = np.linspace(6.371e6, 6.371e6 * 0.55, N_b)
        r_s = 0.5 * (r_b[:-1] + r_b[1:])
        mesh_path = str(tmp_path / 'mesh.dat')
        _make_mesh_file(mesh_path, r_b, r_s)

    return dirs, config, hf_row, str(eos_base), str(mc_base), mesh_path


@pytest.mark.unit
def test_try_spider_init_with_mesh(tmp_path):
    """_try_spider with IC_INTERIOR=1 and external mesh file.

    Verifies that the EOS path resolution, melting curve validation,
    and -MESH_SOURCE 1 arguments are correctly added to the call sequence.
    """
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, eos_base, mc_base, mesh_path = _setup_spider_env(
        tmp_path, with_mesh=True
    )

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', mc_base),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ),
    ):
        mock_run.return_value = MagicMock(returncode=0)
        result = _try_spider(
            dirs,
            config,
            IC_INTERIOR=1,
            hf_all=None,
            hf_row=hf_row,
            step_sf=1.0,
            atol_sf=1.0,
            mesh_file=mesh_path,
        )

    assert result is True
    call_args = mock_run.call_args[0][0]

    # Verify mesh mode
    assert '-MESH_SOURCE' in call_args
    idx = call_args.index('-MESH_SOURCE')
    assert call_args[idx + 1] == '1'
    assert '-mesh_external_filename' in call_args

    # Verify EOS files
    assert '-melt_rho_filename' in call_args
    assert '-solid_rho_filename' in call_args
    assert '-melt_phase_boundary_filename' in call_args
    assert '-solid_phase_boundary_filename' in call_args

    # Verify coresize extracted from mesh (0.55)
    idx = call_args.index('-coresize')
    coresize_val = float(call_args[idx + 1])
    assert coresize_val == pytest.approx(0.55, rel=1e-3)

    # Without M_core in hf_row, rho_core should fall back to config value
    idx = call_args.index('-rho_core')
    rho_val = float(call_args[idx + 1])
    assert rho_val == pytest.approx(config.interior_struct.core_density, rel=1e-3)


@pytest.mark.unit
def test_try_spider_uses_provisioned_phase_boundaries(tmp_path, caplog):
    """P-S curves derived for the run replace the melting_dir files, logged at DEBUG.

    The run's derived solidus and liquidus in dirs are passed to SPIDER rather
    than the Melting_curves/<melting_dir> pair, and the choice is a debug line
    only, so it adds nothing to an INFO log on each step.
    """
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, eos_base, mc_base, mesh_path = _setup_spider_env(
        tmp_path, with_mesh=True
    )
    derived = tmp_path / 'output' / 'data' / 'spider_eos'
    derived.mkdir(parents=True)
    for name in ('liquidus_P-S.dat', 'solidus_P-S.dat'):
        (derived / name).write_text('dummy')
    dirs['spider_liquidus_ps'] = str(derived / 'liquidus_P-S.dat')
    dirs['spider_solidus_ps'] = str(derived / 'solidus_P-S.dat')

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', mc_base),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ),
        caplog.at_level(logging.DEBUG, logger='fwl.proteus.interior_energetics.spider'),
    ):
        mock_run.return_value = MagicMock(returncode=0)
        _try_spider(
            dirs,
            config,
            IC_INTERIOR=1,
            hf_all=None,
            hf_row=hf_row,
            step_sf=1.0,
            atol_sf=1.0,
            mesh_file=mesh_path,
        )

    call_args = mock_run.call_args[0][0]
    liquidus = call_args[call_args.index('-melt_phase_boundary_filename') + 1]
    solidus = call_args[call_args.index('-solid_phase_boundary_filename') + 1]
    # Discrimination: the melting_dir pair also exists, so a fall-through would pass it.
    assert (liquidus, solidus) == (dirs['spider_liquidus_ps'], dirs['spider_solidus_ps'])
    assert os.path.isfile(os.path.join(mc_base, 'Wolf_Bower+2018', 'liquidus_P-S.dat'))
    levels = [r.levelno for r in caplog.records if r.getMessage().startswith('Using P-S phase')]
    assert levels == [logging.DEBUG]


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'r_solvus_frac, expected_frac',
    [(0.0, 1.0), (-0.1, 1.0), (0.3, 1.0), (0.9, 0.9)],
    ids=[
        'zero-initialised-solvus',
        'negative-solvus',
        'solvus-inside-the-core',
        'valid-solvus',
    ],
)
def test_try_spider_domain_radius_with_miscibility(tmp_path, r_solvus_frac, expected_frac):
    """With global miscibility on, SPIDER's domain moves to the solvus only
    when R_solvus lies between the CMB and the surface. The zero-initialised,
    a negative, or a below-CMB R_solvus keeps the surface radius and gravity,
    instead of a zero-radius domain or one with coresize > 1."""
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, eos_base, mc_base, mesh_path = _setup_spider_env(
        tmp_path, with_mesh=True
    )
    config.interior_struct.zalmoxis.global_miscibility = True
    hf_row['R_solvus'] = r_solvus_frac * hf_row['R_int']

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', mc_base),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ),
    ):
        mock_run.return_value = MagicMock(returncode=0)
        _try_spider(
            dirs,
            config,
            IC_INTERIOR=1,
            hf_all=None,
            hf_row=hf_row,
            step_sf=1.0,
            atol_sf=1.0,
            mesh_file=mesh_path,
        )

    args = mock_run.call_args[0][0]
    radius = float(args[args.index('-radius') + 1])
    gravity = -float(args[args.index('-gravity') + 1])
    coresize = float(args[args.index('-coresize') + 1])
    assert radius == pytest.approx(expected_frac * hf_row['R_int'], rel=1e-6)
    # The CMB stays inside the domain: coresize in (0, 1).
    assert 0.0 < coresize < 1.0
    assert radius > 0.0 and gravity > 0.0
    if not expected_frac < 1.0:
        # No solvus frame: the surface gravity is passed unchanged.
        assert gravity == pytest.approx(hf_row['gravity'], rel=1e-6)


@pytest.mark.unit
def test_try_spider_rho_core_from_zalmoxis(tmp_path):
    """When hf_row contains M_core (set by Zalmoxis), SPIDER receives
    the effective average core density derived from M_core and R_cmb,
    not the static config.interior_struct.core_density value.

    This ensures the core thermal inertia in SPIDER's CMB boundary
    condition is consistent with Zalmoxis's self-consistent structure.
    """
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, eos_base, mc_base, mesh_path = _setup_spider_env(
        tmp_path, with_mesh=True
    )

    # Set M_core as Zalmoxis would (different from config.interior_struct.core_density
    # * 4/3 pi R_cmb^3 to demonstrate the fix)
    R_int = hf_row['R_int']  # 6.371e6 m
    coresize = 0.55  # matches mesh
    R_cmb = coresize * R_int
    M_core_zalmoxis = 1.94e24  # kg, realistic core mass from EOS
    hf_row['M_core'] = M_core_zalmoxis

    expected_rho = M_core_zalmoxis / (4.0 / 3.0 * np.pi * R_cmb**3)

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', mc_base),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ),
    ):
        mock_run.return_value = MagicMock(returncode=0)
        result = _try_spider(
            dirs,
            config,
            IC_INTERIOR=1,
            hf_all=None,
            hf_row=hf_row,
            step_sf=1.0,
            atol_sf=1.0,
            mesh_file=mesh_path,
        )

    assert result is True
    call_args = mock_run.call_args[0][0]

    idx = call_args.index('-rho_core')
    rho_val = float(call_args[idx + 1])
    assert pytest.approx(rho_val, rel=1e-3) == expected_rho
    # Confirm it differs from the static config value
    assert rho_val != pytest.approx(config.interior_struct.core_density, rel=1e-2)


@pytest.mark.unit
def test_try_spider_zalmoxis_eos_dir_logs_at_debug(tmp_path, caplog):
    """_try_spider logs the Zalmoxis-generated EOS table path at debug level.

    This line fires on every timestep when Zalmoxis provides a per-run EOS
    directory, so it must stay off the default INFO output (#839). The
    directory is resolved once per call and serves both the initial-entropy
    computation and the solver's own EOS args, so the line fires once.
    """
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, eos_base, mc_base, mesh_path = _setup_spider_env(
        tmp_path, with_mesh=True
    )
    dirs['spider_eos_dir'] = os.path.join(eos_base, 'WolfBower2018_MgSiO3', 'P-S')

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', mc_base),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ),
        caplog.at_level('DEBUG', logger='fwl.proteus.interior_energetics.spider'),
    ):
        mock_run.return_value = MagicMock(returncode=0)
        _try_spider(
            dirs,
            config,
            IC_INTERIOR=1,
            hf_all=None,
            hf_row=hf_row,
            step_sf=1.0,
            atol_sf=1.0,
            mesh_file=mesh_path,
        )

    zalmoxis_records = [
        r for r in caplog.records if 'Zalmoxis-generated SPIDER EOS tables' in r.message
    ]
    assert len(zalmoxis_records) == 1
    assert all(r.levelname == 'DEBUG' for r in zalmoxis_records)
    resolved_dirs = {r.getMessage().rsplit(' ', 1)[-1] for r in zalmoxis_records}
    assert resolved_dirs == {dirs['spider_eos_dir']}


@pytest.mark.unit
def test_try_spider_ic_reads_the_same_table_dir_as_aragog(tmp_path):
    """SPIDER's t=0 entropy is solved on dirs['spider_eos_dir'], the directory
    Aragog stores for its own IC (aragog.py) and SPIDER's solver runs on, not
    on a stale output/data/spider_eos left by an earlier run. With
    PROTEUS_PS_CACHE_DIR set the two locations differ.
    """
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, eos_base, mc_base, mesh_path = _setup_spider_env(
        tmp_path, with_mesh=True
    )
    shared_cache = tmp_path / 'ps_cache' / 'spider_eos'
    shared_cache.mkdir(parents=True)
    dirs['spider_eos_dir'] = str(shared_cache)
    stale = os.path.join(dirs['output/data'], 'spider_eos')
    os.makedirs(stale)

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', mc_base),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ) as mock_ic,
    ):
        mock_run.return_value = MagicMock(returncode=0)
        _try_spider(
            dirs,
            config,
            IC_INTERIOR=1,
            hf_all=None,
            hf_row=hf_row,
            step_sf=1.0,
            atol_sf=1.0,
            mesh_file=mesh_path,
        )

    aragog_dir = dirs.get('spider_eos_dir', '')  # what AragogRunner stores for its IC
    assert mock_ic.call_args.kwargs['spider_eos_dir'] == aragog_dir == str(shared_cache)
    assert mock_ic.call_args.kwargs['spider_eos_dir'] != stale


@pytest.mark.unit
def test_try_spider_init_aw(tmp_path):
    """_try_spider with IC_INTERIOR=1, no mesh file (Adams-Williamson mode).

    Verifies AW parameters are added instead of -MESH_SOURCE.
    """
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, eos_base, mc_base, _ = _setup_spider_env(tmp_path)

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', mc_base),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ),
    ):
        mock_run.return_value = MagicMock(returncode=0)
        result = _try_spider(
            dirs,
            config,
            IC_INTERIOR=1,
            hf_all=None,
            hf_row=hf_row,
            step_sf=1.0,
            atol_sf=1.0,
        )

    assert result is True
    call_args = mock_run.call_args[0][0]

    # No MESH_SOURCE in AW mode
    assert '-MESH_SOURCE' not in call_args
    assert '-adams_williamson_rhos' in call_args
    assert '-adams_williamson_beta' in call_args


@pytest.mark.unit
def test_try_spider_passes_rfront_loc_as_phi_critical(tmp_path, config_minimal):
    """The rfront_loc default and a non-default value reach SPIDER as -phi_critical.

    input/minimal.toml sets no rfront_loc, so the parsed value is the Interior default
    (0.4). The call sequence carries the configured value once, and a value of 0 is
    rejected by the config before it can reach SPIDER.
    """
    from proteus.interior_energetics.spider import _try_spider

    ie = read_config_object(config_minimal).interior_energetics
    dirs, config, hf_row, eos_base, mc_base, _ = _setup_spider_env(tmp_path)

    for value, expected in ((ie.rfront_loc, 0.4), (0.3, 0.3)):
        config.interior_energetics.rfront_loc = value
        with (
            patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
            patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', mc_base),
            patch('proteus.interior_energetics.spider.sp.run') as mock_run,
            patch(
                'proteus.interior_energetics.common.compute_initial_entropy',
                return_value=3000.0,
            ),
        ):
            mock_run.return_value = MagicMock(returncode=0)
            result = _try_spider(
                dirs,
                config,
                IC_INTERIOR=1,
                hf_all=None,
                hf_row=hf_row,
                step_sf=1.0,
                atol_sf=1.0,
            )

        assert result is True
        call_args = mock_run.call_args[0][0]
        assert call_args.count('-phi_critical') == 1
        phi_critical = float(call_args[call_args.index('-phi_critical') + 1])
        assert phi_critical == pytest.approx(expected, abs=1e-12)
    with pytest.raises(ValueError, match='rfront_loc'):
        ie.rfront_loc = 0.0


@pytest.mark.unit
def test_try_spider_missing_eos_dir(tmp_path):
    """Missing EOS directory raises FileNotFoundError."""
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, _, mc_base, _ = _setup_spider_env(tmp_path)

    # The local EOS path, the fetched lookup dataset and the SPIDER-local fallback are absent
    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', '/nonexistent/eos'),
        patch('proteus.interior_energetics.spider.find_lookup_table_dir', return_value=None),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', mc_base),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ),
    ):
        with pytest.raises(
            FileNotFoundError, match='SPIDER EOS directory not found.*`fwl-io relocate`'
        ):
            _try_spider(
                dirs,
                config,
                IC_INTERIOR=1,
                hf_all=None,
                hf_row=hf_row,
                step_sf=1.0,
                atol_sf=1.0,
            )
        # Discrimination: the EOS lookup must fail BEFORE SPIDER is
        # spawned. A regression that built a degenerate call sequence
        # and then crashed inside subprocess would still raise
        # FileNotFoundError with a similar message, but sp.run would
        # have been invoked.
        mock_run.assert_not_called()


@pytest.mark.unit
def test_try_spider_missing_melting_curves(tmp_path):
    """Missing melting curve files raise FileNotFoundError."""
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, eos_base, _, _ = _setup_spider_env(tmp_path)

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', '/nonexistent/mc'),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ),
    ):
        with pytest.raises(FileNotFoundError, match='melting curves are missing'):
            _try_spider(
                dirs,
                config,
                IC_INTERIOR=1,
                hf_all=None,
                hf_row=hf_row,
                step_sf=1.0,
                atol_sf=1.0,
            )
        # Discrimination: the melting-curves check must fail BEFORE
        # the subprocess is spawned. A regression that deferred the
        # check until inside the spawned SPIDER process would let
        # sp.run be called even though the same exception type is
        # eventually raised.
        mock_run.assert_not_called()


@pytest.mark.unit
def test_try_spider_missing_configured_curve_ignores_bundled_curves(tmp_path):
    """A missing configured melting curve stops the run even when SPIDER bundles others.

    Falling back to the bundled Andrault/Hirschmann curves would run a different
    solidus and liquidus than the configured melting_dir.
    """
    from proteus.interior_energetics.common import MissingMeltingCurveError
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, eos_base, _, _ = _setup_spider_env(tmp_path)
    bundle = Path(dirs['spider']) / 'lookup_data' / '1TPa-dK09-elec-free'
    bundle.mkdir(parents=True)
    (bundle / 'solidus_A11_H13.dat').write_text('# bundled solidus\n')
    (bundle / 'liquidus_A11_H13.dat').write_text('# bundled liquidus\n')

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', str(tmp_path / 'none')),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ),
    ):
        with pytest.raises(
            MissingMeltingCurveError, match="melting_dir='Wolf_Bower\\+2018'"
        ) as raised:
            _try_spider(
                dirs,
                config,
                IC_INTERIOR=1,
                hf_all=None,
                hf_row=hf_row,
                step_sf=1.0,
                atol_sf=1.0,
            )
    mock_run.assert_not_called()
    # P-S curves come from the generate tool; the fetch command only gives P-T files.
    assert 'tools/generate_spider_phase_boundaries.py' in str(raised.value)
    assert 'proteus get interiordata' not in str(raised.value)


@pytest.mark.unit
def test_try_spider_unset_melting_dir_raises(tmp_path):
    """Without melting_dir and derived P-S curves, SPIDER stops with a named error."""
    from proteus.interior_energetics.common import MissingMeltingCurveError
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, eos_base, _, _ = _setup_spider_env(tmp_path)
    config.interior_struct.melting_dir = None
    dirs.pop('spider_liquidus_ps', None)

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', str(tmp_path / 'none')),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ),
    ):
        with pytest.raises(MissingMeltingCurveError, match='melting_dir is not set') as raised:
            _try_spider(
                dirs,
                config,
                IC_INTERIOR=1,
                hf_all=None,
                hf_row=hf_row,
                step_sf=1.0,
                atol_sf=1.0,
            )
    mock_run.assert_not_called()
    assert 'Monteux-600' in str(raised.value)


@pytest.mark.unit
def test_try_spider_const_properties_needs_no_melting_curves(tmp_path):
    """A constant-property run passes no phase boundaries, so missing curves do not stop it."""
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, eos_base, _, _ = _setup_spider_env(tmp_path)
    config.interior_energetics.const_properties = True
    for name in ('rho', 'Cp', 'alpha', 'cond', 'log10visc', 'T_ref', 'S_ref'):
        setattr(config.interior_energetics, f'const_{name}', 1.0)

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', str(tmp_path / 'none')),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ),
    ):
        mock_run.return_value.returncode = 0
        _try_spider(
            dirs,
            config,
            IC_INTERIOR=1,
            hf_all=None,
            hf_row=hf_row,
            step_sf=1.0,
            atol_sf=1.0,
        )

    mock_run.assert_called_once()
    args = mock_run.call_args.args[0]
    assert '-use_const_properties' in args
    assert '-melt_phase_boundary_filename' not in args


@pytest.mark.unit
def test_try_spider_eos_fallback_to_local(tmp_path):
    """EOS dir resolves to the SPIDER local fallback when no other EOS source exists."""
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, _, mc_base, _ = _setup_spider_env(tmp_path)

    # Create fallback EOS in SPIDER local dir
    local_eos = os.path.join(dirs['spider'], 'lookup_data', '1TPa-dK09-elec-free')
    os.makedirs(local_eos)
    for name in _EOS_FILE_NAMES:
        _make_eos_table(os.path.join(local_eos, name))

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', '/nonexistent/eos'),
        patch('proteus.interior_energetics.spider.find_lookup_table_dir', return_value=None),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', mc_base),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ),
    ):
        mock_run.return_value = MagicMock(returncode=0)
        result = _try_spider(
            dirs,
            config,
            IC_INTERIOR=1,
            hf_all=None,
            hf_row=hf_row,
            step_sf=1.0,
            atol_sf=1.0,
        )

    assert result is True
    call_args = mock_run.call_args[0][0]
    # EOS paths should reference the local fallback
    idx = call_args.index('-melt_rho_filename')
    assert '1TPa-dK09-elec-free' in call_args[idx + 1]


@pytest.mark.unit
def test_try_spider_eos_uses_fetched_lookup_dataset(tmp_path):
    """With no local EOS dir, SPIDER receives the fetched lookup dataset directory."""
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, _, mc_base, _ = _setup_spider_env(tmp_path)

    fetched = tmp_path / 'fetched_lookup'
    fetched.mkdir()
    for name in _EOS_FILE_NAMES:
        _make_eos_table(str(fetched / name))

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', '/nonexistent/eos'),
        patch('proteus.interior_energetics.spider.find_lookup_table_dir', return_value=fetched),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', mc_base),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ),
    ):
        mock_run.return_value = MagicMock(returncode=0)
        result = _try_spider(
            dirs,
            config,
            IC_INTERIOR=1,
            hf_all=None,
            hf_row=hf_row,
            step_sf=1.0,
            atol_sf=1.0,
        )

    assert result is True
    call_args = mock_run.call_args[0][0]
    idx = call_args.index('-melt_rho_filename')
    assert call_args[idx + 1] == str(fetched / 'density_melt.dat')


@pytest.mark.unit
def test_try_spider_subprocess_timeout(tmp_path):
    """SPIDER subprocess timeout returns False."""
    import subprocess as sub

    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, eos_base, mc_base, _ = _setup_spider_env(tmp_path)

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', mc_base),
        patch(
            'proteus.interior_energetics.spider.sp.run',
            side_effect=sub.TimeoutExpired(cmd='spider', timeout=60),
        ) as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ),
    ):
        result = _try_spider(
            dirs,
            config,
            IC_INTERIOR=1,
            hf_all=None,
            hf_row=hf_row,
            step_sf=1.0,
            atol_sf=1.0,
        )

    assert result is False
    # Discrimination: the subprocess must actually have been invoked
    # before timing out. A regression that returned False from a
    # pre-spawn validation check would also pass `result is False`
    # but would leave sp.run uncalled, masking that the timeout
    # branch was never exercised.
    mock_run.assert_called_once()


@pytest.mark.unit
def test_blend_mesh_malformed_file(spider_json_dir):
    """Malformed mesh file in blend_mesh_files should return 0.0."""
    old_path = os.path.join(spider_json_dir, 'old.dat')
    new_path = os.path.join(spider_json_dir, 'new.dat')

    # Write malformed files
    with open(old_path, 'w') as f:
        f.write('garbage content\n')
    with open(new_path, 'w') as f:
        f.write('also garbage\n')

    with open(new_path) as f:
        new_content_before = f.read()
    result = blend_mesh_files(old_path, new_path, max_shift=0.05)
    assert result == pytest.approx(0.0, abs=1e-12)
    # Discrimination: the parse-failure branch must abort before any
    # blend/write occurs, so the new file is byte-identical afterwards.
    # A regression that wrote a partially-parsed mesh would change the
    # file even though the return value stayed 0.0.
    with open(new_path) as f:
        assert f.read() == new_content_before


# ============================================================================
# test MyJSON, get_all_output_times, read_jsons, interp_rho_melt
# ============================================================================


def _make_spider_json(filepath, step=0, sim_time=0.0, num_stag=10, num_basic=11):
    """Write a minimal SPIDER-compatible JSON file for testing."""
    import json as json_mod

    n_s = num_stag
    n_b = num_basic

    data = {
        'step': step,
        'time_years': sim_time,
        'atmosphere': {
            'mass_liquid': {'scaling': 1, 'units': 'kg', 'values': [1e23]},
            'mass_solid': {'scaling': 1, 'units': 'kg', 'values': [3e24]},
            'mass_mantle': {'scaling': 1, 'units': 'kg', 'values': [4e24]},
            'mass_core': {'scaling': 1, 'units': 'kg', 'values': [2e24]},
            'temperature_surface': {'scaling': 1, 'units': 'K', 'values': [2500.0]},
            'Fatm': {'scaling': 1, 'units': 'W/m2', 'values': [1e5]},
        },
        'rheological_front_phi': {
            'phi_global': {'scaling': 1, 'units': 'None', 'values': [0.3]},
        },
        'rheological_front_dynamic': {
            'depth': {'scaling': 1, 'units': 'm', 'values': [3e6]},
        },
        'data': {
            'area_b': {'scaling': 1, 'units': 'm2', 'values': [5.1e14] * n_b},
            'Hradio_s': {'scaling': 1, 'units': 'W/kg', 'values': [1e-12] * n_s},
            'Htidal_s': {'scaling': 1, 'units': 'W/kg', 'values': [0.0] * n_s},
            'mass_s': {'scaling': 1, 'units': 'kg', 'values': [4e23] * n_s},
            'phi_s': {'scaling': 1, 'units': 'None', 'values': [0.5] * n_s},
            'phi_b': {'scaling': 1, 'units': 'None', 'values': [0.5] * n_b},
            'rho_s': {'scaling': 1, 'units': 'kg/m3', 'values': [4000.0] * n_s},
            'radius_b': {
                'scaling': 1,
                'units': 'm',
                'values': list(np.linspace(6.371e6, 3.48e6, n_b)),
            },
            'visc_b': {'scaling': 1, 'units': 'Pa.s', 'values': [1e21] * n_b},
            'temp_s': {'scaling': 1, 'units': 'K', 'values': [2500.0] * n_s},
            'temp_b': {
                'scaling': 1,
                'units': 'K',
                'values': list(np.linspace(2400.0, 4200.0, n_b)),
            },
            'pressure_s': {
                'scaling': 1,
                'units': 'Pa',
                'values': list(np.linspace(0, 135e9, n_s)),
            },
            'volume_s': {'scaling': 1, 'units': 'm3', 'values': [1e18] * n_s},
            'S_s': {'scaling': 1, 'units': 'J/(kg.K)', 'values': [2800.0] * n_s},
            'Jconv_b': {'scaling': 1, 'units': 'W/m2', 'values': [1e4] * n_b},
            'Jcond_b': {'scaling': 1, 'units': 'W/m2', 'values': [1e2] * n_b},
            'pressure_b': {
                'scaling': 1,
                'units': 'Pa',
                'values': list(np.linspace(1e5, 150e9, n_b)),
            },
            'Jtot_b': {
                'scaling': 1,
                'units': 'W/m2',
                'values': list(np.linspace(2e5, 3.0, n_b)),
            },
        },
    }

    with open(filepath, 'w') as f:
        json_mod.dump(data, f)


@pytest.mark.unit
def test_myjson_load_and_get(tmp_path):
    """MyJSON loads a JSON file and provides dict access."""
    from proteus.interior_energetics.spider import MyJSON

    fpath = str(tmp_path / '0.json')
    _make_spider_json(fpath, step=5)

    jobj = MyJSON(fpath)
    assert jobj.data_d is not None
    assert jobj.get_dict(['step']) == 5


@pytest.mark.unit
def test_myjson_missing_file(tmp_path):
    """MyJSON sets data_d to None when file doesn't exist."""
    from proteus.interior_energetics.spider import MyJSON

    missing = tmp_path / 'missing.json'
    jobj = MyJSON(str(missing))
    assert jobj.data_d is None  # missing-file branch must clear the data buffer
    # Discriminating check: the file is genuinely absent on disk, so the silent
    # None came from the missing-file branch (not from a default that would
    # also be None for a valid-but-empty file).
    assert not missing.exists()


@pytest.mark.unit
def test_myjson_get_dict_values(tmp_path):
    """MyJSON.get_dict_values returns correctly scaled values."""
    from proteus.interior_energetics.spider import MyJSON

    fpath = str(tmp_path / '0.json')
    _make_spider_json(fpath)

    jobj = MyJSON(fpath)
    # Scalar: temperature_surface (scaling=1, values=[2500.0])
    t_surf = jobj.get_dict_values(('atmosphere', 'temperature_surface'))
    assert t_surf == pytest.approx(2500.0)

    # Array: pressure_s
    p_s = jobj.get_dict_values(['data', 'pressure_s'])
    assert len(p_s) == 10
    assert p_s[0] == pytest.approx(0.0)


@pytest.mark.unit
def test_myjson_phase_boolean_arrays(tmp_path):
    """MyJSON phase boolean arrays work for staggered and basic nodes."""
    from proteus.interior_energetics.spider import MyJSON

    fpath = str(tmp_path / '0.json')
    _make_spider_json(fpath)

    jobj = MyJSON(fpath)
    # phi=0.5 everywhere → all mixed, no pure melt, no pure solid
    mix = jobj.get_mixed_phase_boolean_array(nodes='staggered')
    assert np.all(mix)
    melt = jobj.get_melt_phase_boolean_array(nodes='basic')
    assert not np.any(melt)
    solid = jobj.get_solid_phase_boolean_array(nodes='basic_internal')
    assert not np.any(solid)


@pytest.mark.unit
def test_get_all_output_times(tmp_path):
    """get_all_output_times returns sorted times from JSON filenames."""
    from proteus.interior_energetics.spider import get_all_output_times

    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    # Create fake JSON files (inserted out of order on disk to verify sorting)
    for t in [100, 0, 500]:
        (data_dir / f'{t}.json').write_text('{}')
    # Sprinkle a non-json file in the same directory; the function must
    # filter it out via the .json suffix check, otherwise the int()
    # cast on the stem would raise.
    (data_dir / 'mesh.dat').write_text('not a time')

    times = get_all_output_times(str(tmp_path))
    np.testing.assert_array_equal(times, [0, 100, 500])
    # Discrimination: the return type contract is np.ndarray and the
    # output is strictly monotone ascending. A regression that returned
    # the unsorted Python list (or skipped the sort) would fail the
    # monotone check; a regression that failed to filter mesh.dat
    # would raise inside int().
    assert isinstance(times, np.ndarray)
    assert np.all(np.diff(times) > 0)


@pytest.mark.unit
def test_get_all_output_times_empty(tmp_path):
    """get_all_output_times raises on empty data directory."""
    from proteus.interior_energetics.spider import get_all_output_times

    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    # Discrimination: the data directory is genuinely empty (no JSON,
    # no other files). A regression that raised from a missing
    # parent path or from a stat-failed iteration would also match
    # the broad 'Exception' clause but for the wrong reason; confirming
    # the directory exists and is empty here pins the empty-dir branch.
    assert data_dir.exists()
    assert list(data_dir.iterdir()) == []

    with pytest.raises(Exception, match='no files'):
        get_all_output_times(str(tmp_path))


@pytest.mark.unit
def test_read_jsons(tmp_path):
    """read_jsons loads MyJSON objects for given times."""
    from proteus.interior_energetics.spider import read_jsons

    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    _make_spider_json(str(data_dir / '0.json'), step=0)
    _make_spider_json(str(data_dir / '100.json'), step=1)

    jsons = read_jsons(str(tmp_path), [0, 100, 999])
    # 999 doesn't exist → skipped
    assert len(jsons) == 2
    assert jsons[0].data_d is not None


@pytest.mark.unit
def test_interp_rho_melt():
    """interp_rho_melt returns a density value from a synthetic lookup table."""
    from proteus.interior_energetics.spider import interp_rho_melt

    # Create a 4x3x3 lookup: [nS, nP, 3] with columns (P, S, rho)
    nP, nS = 3, 4
    P_vals = np.linspace(0, 135e9, nP)
    S_vals = np.linspace(2000, 3000, nS)
    lookup = np.zeros((nS, nP, 3))
    for j in range(nS):
        for i in range(nP):
            lookup[j, i, 0] = P_vals[i]
            lookup[j, i, 1] = S_vals[j]
            lookup[j, i, 2] = 3000.0 + 1e-9 * P_vals[i]

    rho = interp_rho_melt(S=2500.0, P=50e9, lookup=lookup)
    assert 3000 < rho < 3200
    assert isinstance(rho, float)


# ============================================================================
# test RunSPIDER (wrapper with retry logic)
# ============================================================================


@pytest.mark.physics_invariant
@pytest.mark.parametrize('remaining,window,expected', [(3, 3, 29.7), (0, 0, 43.2)])
def test_spider_retries_use_the_same_growth_limit(tmp_path, remaining, window, expected):
    """After three failures the growth limit still applies before the factor of 0.3 cubed."""
    from proteus.interior_energetics.spider import RunSPIDER
    from proteus.interior_energetics.timestep import next_step
    from tests.interior_energetics.test_timestep import (
        _make_config,
        _make_hf_all,
        _make_interior_o,
    )

    config = _make_config(hysteresis_iters=window)
    config.interior_energetics = MagicMock(const_properties=True, num_levels=11)
    history = _make_hf_all()
    interior = _make_interior_o()
    interior.ic = 2
    interior.dt_hysteresis_remaining = remaining
    steps = []

    def attempt(dirs, cfg, ic, frame, row, scale, atol, *, mesh_file, interior_o):
        """Use the adaptive controller on each attempt and accept the fourth."""
        steps.append(next_step(cfg, dirs, row, frame, scale, interior_o=interior_o))
        _write_entropy_snapshot(tmp_path / '120.json')
        return len(steps) == 4

    _write_entropy_snapshot(tmp_path / '100.json')
    with patch('proteus.interior_energetics.spider._try_spider', side_effect=attempt):
        RunSPIDER(
            {'output/data': str(tmp_path)},
            config,
            history,
            history.iloc[-1].to_dict(),
            interior,
        )
    assert steps == pytest.approx([expected / 0.3**i for i in (3, 2, 1, 0)], rel=1e-14)
    assert interior.dt_hysteresis_remaining == remaining
    assert interior.dt_hysteresis_next == max(0, remaining - 1)


@pytest.mark.unit
def test_run_spider_success_first_attempt(tmp_path):
    """RunSPIDER returns True when _try_spider succeeds on first attempt."""
    from proteus.interior_energetics.spider import RunSPIDER

    _write_entropy_snapshot(tmp_path / '100.json')
    interior_o = MagicMock()
    interior_o.ic = 1
    interior_o.tides = np.zeros(10)

    config = MagicMock()
    config.interior_energetics.heat_tidal = False
    config.interior_energetics.num_levels = 11

    attempt = _snapshot_attempt(tmp_path / '100.json')
    with patch(
        'proteus.interior_energetics.spider._try_spider', side_effect=attempt
    ) as mock_try:
        result = RunSPIDER(
            dirs={'output': '/tmp', 'output/data': str(tmp_path), 'spider': '/tmp'},
            config=config,
            hf_all=None,
            hf_row={'F_atm': 100.0, 'T_eqm': 255.0},
            interior_o=interior_o,
        )

    assert result is True
    # Discrimination: success on the first attempt must short-circuit
    # the retry loop, so _try_spider runs exactly once. A regression
    # that always exhausted max_attempts (e.g. by ignoring the True
    # return value) would still bottom out at True but with
    # call_count > 1.
    assert mock_try.call_count == 1


@pytest.mark.unit
def test_run_spider_retry_then_success(tmp_path):
    """RunSPIDER retries with relaxed tolerances after first failure."""
    from proteus.interior_energetics.spider import RunSPIDER

    _write_entropy_snapshot(tmp_path / '100.json')
    interior_o = MagicMock()
    interior_o.ic = 2
    interior_o.tides = np.zeros(10)

    config = MagicMock()
    config.interior_energetics.heat_tidal = False
    config.interior_energetics.num_levels = 11

    # Fail first attempt, succeed second
    def attempt(*args, **kwargs):
        success = mock_try.call_count == 2
        if success:
            _write_entropy_snapshot(tmp_path / '120.json')
        return success

    with patch(
        'proteus.interior_energetics.spider._try_spider', side_effect=attempt
    ) as mock_try:
        result = RunSPIDER(
            dirs={'output': '/tmp', 'output/data': str(tmp_path), 'spider': '/tmp'},
            config=config,
            hf_all=None,
            hf_row={'F_atm': 100.0, 'T_eqm': 255.0},
            interior_o=interior_o,
        )

    assert result is True
    assert mock_try.call_count == 2


@pytest.mark.unit
def test_run_spider_all_attempts_fail(tmp_path):
    """RunSPIDER raises RuntimeError after max_attempts failures."""
    from proteus.interior_energetics.spider import RunSPIDER

    interior_o = MagicMock()
    interior_o.ic = 1
    interior_o.tides = np.zeros(10)

    config = MagicMock()
    config.interior_energetics.heat_tidal = False

    with (
        patch('proteus.interior_energetics.spider._try_spider', return_value=False) as mock_try,
        patch('proteus.interior_energetics.spider.UpdateStatusfile') as mock_status,
        pytest.raises(RuntimeError, match='error occurred when executing SPIDER'),
    ):
        RunSPIDER(
            dirs={'output': str(tmp_path), 'output/data': str(tmp_path), 'spider': ''},
            config=config,
            hf_all=None,
            hf_row={'F_atm': 100.0, 'T_eqm': 255.0},
            interior_o=interior_o,
        )
    assert mock_try.call_count == 8
    # The status file update must fire on the failure path so the
    # operator sees the SPIDER failure recorded. A regression that
    # raised without recording status would skip this call.
    assert mock_status.call_args.args[1] == 21
    # Each retry takes 0.3 times the step and 5 times the tolerance
    step, tolerance = np.array([call.args[5:7] for call in mock_try.call_args_list]).T
    np.testing.assert_allclose(step[1:] / step[:-1], 0.3)
    np.testing.assert_allclose(tolerance[1:] / tolerance[:-1], 5.0)


def _entropy_refusal_env(
    tmp_path, *, solid=(1000.0, 2400.0), melt=(1500.0, 3000.0), start='100.json'
):
    """Directories with P-S tables of 2 pressures and 3 entropies, a config, a start snapshot."""
    eos_dir, data_dir = tmp_path / 'tables', tmp_path / 'data'
    eos_dir.mkdir(parents=True)
    data_dir.mkdir()
    for phase, limits in (('solid', solid), ('melt', melt)):
        entropies = (limits[0], 0.5 * sum(limits), limits[1])
        rows = '\n'.join(f'{x} {S / 2993.0:.17g} 1.0' for S in entropies for x in (0.0, 1.0))
        header = '# 5 2 3\n#\n#\n#\n# 1.0 2993.0 1.0\n'
        (eos_dir / f'density_{phase}.dat').write_text(header + rows + '\n')
    _write_entropy_snapshot(data_dir / start)
    dirs = {
        'output': str(tmp_path),
        'output/data': str(data_dir),
        'spider': str(tmp_path),
        'spider_eos_dir': str(eos_dir),
    }
    config = MagicMock()
    config.interior_energetics.const_properties = False
    config.interior_energetics.num_levels = 11
    config.interior_energetics.spider.matprop_smooth_width = 0.01
    return dirs, config


# Pressure of the 10 cells between their 2 basic nodes, away from the middle: 0.25 to 0.7
CELL_FRACTION = 0.25 + 0.05 * np.arange(10)


def _write_entropy_snapshot(
    path, S_b=None, S_s=None, power=1e17, capacity=5e26, lightest=9, years=None, **fields
):
    """Write a snapshot with 11 basic and 10 staggered nodes at 2800 J/kg/K by default. Basic node
    i is at 15 i GPa. ``fields`` replaces the values of further fields.

    The file name gives the time without ``years``, and NaN is written as null, as SPIDER does.
    ``power`` [W] leaves the surface, and
    ``capacity`` [kg K] is the mass times temperature of cell ``lightest``, 1/100 of the others.
    """
    path = Path(path)
    _make_spider_json(str(path), sim_time=float(path.stem) if years is None else years)
    data = json.loads(path.read_text())
    if years != years:
        data['time_years'] = None
    data['data']['Etot_b'] = {'scaling': 0.5, 'values': [2 * power] + [1e30] * 10}
    capacities = [50 * capacity] * 10
    capacities[lightest] = capacity / 2
    data['data']['capacitance_s'] = {'scaling': 2.0, 'values': capacities}
    fields = {
        'S_b': [2800.0] * 11 if S_b is None else S_b,
        'S_s': [2800.0] * 10 if S_s is None else S_s,
        'pressure_b': 15e9 * np.arange(11),
        'pressure_s': 15e9 * (np.arange(10) + CELL_FRACTION),
        **fields,
    }
    for name, values in fields.items():
        data['data'][name] = {'scaling': 2.0, 'values': [v / 2.0 for v in values]}
    data['data'].setdefault('solidus_temp_b', {'scaling': 2.0, 'values': [1000.0] * 11})
    # At 5000 J/kg/K the deepest nodes are below the liquidus, so no check of a liquid base acts
    data['data'].setdefault('liquidus_b', {'scaling': 2.0, 'values': [2500.0] * 11})
    for field in data['data'].values():  # SPIDER writes each number of a field as text
        field.update(scaling=str(field['scaling']), values=[str(v) for v in field['values']])
    path.write_text(json.dumps(data))


def _write_temperature_snapshot(path, T_s=2500.0, T_b=None, solidus=2000.0, **fields):
    """Write a snapshot with these temperatures [K] of the 10 cells, the 11 basic nodes and the
    solidus at the basic nodes. One number stands for all nodes, and the basic nodes are at 4000 K
    by default."""
    _write_entropy_snapshot(
        path,
        temp_s=np.broadcast_to(T_s, 10),
        temp_b=np.broadcast_to(4000.0 if T_b is None else T_b, 11),
        solidus_temp_b=np.broadcast_to(solidus, 11),
        **fields,
    )


def _at(node, value, size=10, rest=4500.0):
    """``size`` temperatures [K] of ``rest``, with ``value`` at ``node``."""
    values = np.full(size, rest)
    values[node] = value
    return values


def _snapshot_attempt(path, **fields):
    """Return a SPIDER call that writes the same snapshot on every attempt and succeeds."""

    def attempt(*args, **kwargs):
        _write_entropy_snapshot(path, **fields)
        return True

    return attempt


def _files(dirs):
    """Name and content of every file in the data folder."""
    return {f.name: f.read_bytes() for f in Path(dirs['output/data']).iterdir()}


def _run_attempts(dirs, config, ic, attempt):
    """Return the SPIDER result or error and the number of attempts."""
    from proteus.interior_energetics.spider import RunSPIDER

    with patch('proteus.interior_energetics.spider._try_spider', side_effect=attempt) as calls:
        try:
            result = RunSPIDER(dirs, config, None, {}, MagicMock(ic=ic))
        except RuntimeError as error:
            result = error
    return result, calls.call_count


def _run_spider_with_states(dirs, config, states, ic=2):
    """Run RunSPIDER with one (file name, S_b, S_s) end state per attempt, the last repeated.

    With ``ic`` 1 SPIDER does not start from the snapshot. A fourth entry False makes SPIDER
    itself report a failure after it wrote the file. Returns the result, or the error, and the
    snapshots that each attempt found.
    """
    data_dir, found = Path(dirs['output/data']), []

    def attempt(*args, **kwargs):
        found.append({f.name: f.read_text() for f in data_dir.glob('*.json')})
        name, S_b, S_s, *success = states[min(len(found), len(states)) - 1]
        # A call can end half a year later in a file of the same name
        years = float(Path(name).stem) + 0.5
        _write_entropy_snapshot(data_dir / name, S_b, S_s, years=years)
        return all(success)

    result, _ = _run_attempts(dirs, config, ic, attempt)
    return result, found


@pytest.mark.parametrize(
    ('start', 'refused'),
    [('100.json', '120.json'), ('100.json', '100.json'), ('90.json', '104.json')],
    ids=['later', 'same-year', 'one-digit-more'],
)
@pytest.mark.parametrize('folder', ['run', 'run[1]'])
def test_run_spider_retries_a_state_outside_the_entropy_tables(
    tmp_path, caplog, folder, start, refused
):
    """A basic node at -4911 J/kg/K fails the attempt, and the retry starts from the old state."""
    dirs, config = _entropy_refusal_env(tmp_path / folder, start=start)
    content = Path(dirs['output/data'], start).read_text()
    bad = [2800.0] * 10 + [-4911.0]

    result, found = _run_spider_with_states(
        dirs, config, [(refused, bad, None), ('106.json', None, None)]
    )

    assert result is True
    # The 2 attempts start from the same file with the same content
    assert found == [{start: content}] * 2
    assert {f.name for f in Path(dirs['output/data']).iterdir()} == {start, '106.json'}
    assert '-4911.0 J/kg/K' in caplog.text


def test_run_spider_retries_a_failed_attempt_from_the_start_state(tmp_path):
    """Each attempt starts from the start state, and a failed call leaves no file."""
    dirs, config = _entropy_refusal_env(tmp_path)
    data_dir = Path(dirs['output/data'])
    _write_entropy_snapshot(data_dir / '90.json', [2700.0] * 11)
    content = {f.name: f.read_text() for f in data_dir.iterdir()}
    # The last state of the list writes over the start file
    states = [
        ('120.json', [-4911.0] * 11, None),
        ('110.json', None, None, False),
        ('100.json', [2900.0] * 11, None, False),
    ]

    error, found = _run_spider_with_states(dirs, config, states)

    assert found == [content] * 8
    assert {f.name: f.read_text() for f in data_dir.iterdir()} == content
    assert set(content) == {'90.json', '100.json'}
    assert 'made 8 attempts' in str(error)


@pytest.mark.parametrize('ic', [1, 2])
@pytest.mark.parametrize('position', [0, 3, 7])
def test_run_spider_reports_an_impossible_state_among_crashes(tmp_path, position, ic):
    """1 impossible state in 8 failed attempts gives the error that stops the run, and the
    status file names the node, although SPIDER itself failed in the other attempts."""
    from proteus.interior_energetics.spider import ImpossibleStateError

    dirs, config = _entropy_refusal_env(tmp_path)
    states = [('110.json', None, None, False)] * 8
    states[position] = ('120.json', [2800.0] * 10 + [-4911.0], None)

    error, found = _run_spider_with_states(dirs, config, states, ic=ic)

    assert isinstance(error, ImpossibleStateError)
    assert len(found) == 8
    status = (tmp_path / 'status').read_text().splitlines()
    assert status[0] == '21'
    for text in ('made 8 attempts', 'basic node 10', '-4911.0 J/kg/K', '500.0 to 5000.0'):
        assert text in str(error)
        assert text in status[1]


@pytest.mark.parametrize('state', ['crash', 'cut'])
def test_run_spider_without_an_impossible_state_raises_no_stop_error(tmp_path, state):
    """8 crashes or 8 cut snapshots are failed attempts, not an impossible state."""
    from proteus.interior_energetics.spider import ImpossibleStateError, RunSPIDER

    dirs, config = _entropy_refusal_env(tmp_path)

    def attempt(*args, **kwargs):
        Path(dirs['output/data'], '120.json').write_text('{"data": ')
        return state == 'cut'

    with (
        patch('proteus.interior_energetics.spider._try_spider', side_effect=attempt) as calls,
        pytest.raises(RuntimeError, match='made 8 attempts') as caught,
    ):
        RunSPIDER(dirs, config, None, {}, MagicMock(ic=2))
    assert calls.call_count == 8
    assert not isinstance(caught.value, ImpossibleStateError)
    assert ('incomplete snapshot' in str(caught.value)) == (state == 'cut')


def test_run_spider_keeps_a_json_file_that_is_not_a_snapshot(tmp_path):
    """Only files named after a time are snapshots: another JSON file is not read or deleted."""
    from proteus.interior_energetics.spider import RunSPIDER

    dirs, config = _entropy_refusal_env(tmp_path)
    data_dir = Path(dirs['output/data'])
    for name in ('meta.json', '100_meta.json'):
        (data_dir / name).write_text('{}')

    def attempt(*args, **kwargs):
        if calls.call_count == 1:
            (data_dir / 'custom.json').write_text('{}')
        _write_entropy_snapshot(data_dir / '100.json', years=100.5)
        return calls.call_count > 1

    with patch('proteus.interior_energetics.spider._try_spider', side_effect=attempt) as calls:
        assert RunSPIDER(dirs, config, None, {}, MagicMock(ic=2)) is True
    assert calls.call_count == 2
    assert get_all_output_times(str(tmp_path)).tolist() == [100]
    for name in ('meta.json', '100_meta.json', 'custom.json'):
        assert (data_dir / name).read_text() == '{}'


def test_run_spider_does_not_write_a_start_snapshot_that_did_not_change(tmp_path):
    """A write that is cut would leave an empty start file, so an unchanged file stays alone."""
    dirs, config = _entropy_refusal_env(tmp_path)
    start = Path(dirs['output/data'], '100.json')
    before = start.stat().st_mtime_ns

    result, found = _run_spider_with_states(
        dirs, config, [('120.json', [-4911.0] * 11, None), ('106.json', None, None)]
    )

    assert result is True
    assert len(found) == 2
    assert start.stat().st_mtime_ns == before


def test_run_spider_restores_a_start_snapshot_that_spider_removed(tmp_path):
    """The next attempt finds the start file again when the failed attempt deleted it."""
    from proteus.interior_energetics.spider import RunSPIDER

    dirs, config = _entropy_refusal_env(tmp_path)
    start = Path(dirs['output/data'], '100.json')
    content, found = start.read_text(), []

    def attempt(*args, **kwargs):
        found.append(start.read_text())
        start.unlink()
        _write_entropy_snapshot(start.with_name('120.json'))
        return len(found) > 1

    with patch('proteus.interior_energetics.spider._try_spider', side_effect=attempt):
        assert RunSPIDER(dirs, config, None, {}, MagicMock(ic=2)) is True
    assert found == [content] * 2


def test_run_spider_stops_and_names_the_node_outside_the_entropy_tables(tmp_path):
    """After the last attempt the error names the node, its pressure, its entropy and the limits."""
    dirs, config = _entropy_refusal_env(tmp_path)
    start = Path(dirs['output/data'], '100.json').read_text()
    # The surface node lies outside too, and the base lies further out
    bad = [400.0] + [2800.0] * 9 + [-4911.0]

    error, found = _run_spider_with_states(dirs, config, [('120.json', bad, None)])

    assert isinstance(error, RuntimeError)
    assert len(found) == 8
    for text in ('basic node 10', '1.500e+11 Pa', '-4911.0 J/kg/K', '500.0 to 5000.0'):
        assert text in str(error)
    # The refused state does not stay on disk as the newest snapshot
    assert {f.name: f.read_text() for f in Path(dirs['output/data']).glob('*.json')} == {
        '100.json': start
    }


def _without_values(name):
    """Return an edit of a snapshot text that empties the values of one field."""
    return lambda text: re.sub(rf'("{name}".*?"values": )\[.*?\]', r'\1[]', text)


@pytest.mark.parametrize(
    'spoil',
    [
        lambda text: '',
        lambda text: text[: len(text) // 2],
        lambda text: 'null',
        lambda text: text.replace('"S_s"', '"other"'),
        lambda text: text.replace('"pressure_b"', '"other"'),
        lambda text: text.replace('"Etot_b"', '"other"'),
        lambda text: text.replace('"time_years"', '"other"'),
        lambda text: text.replace('"capacitance_s"', '"other"'),
        _without_values('S_b'),
        _without_values('S_s'),
        lambda text: _without_values('pressure_b')(_without_values('pressure_s')(text)),
        _without_values('Etot_b'),
        _without_values('capacitance_s'),
    ],
    ids=[
        'empty',
        'cut',
        'null',
        'entropy',
        'pressure',
        'power',
        'time',
        'capacity',
        'no-basic-entropy',
        'no-cell-entropy',
        'no-pressure',
        'no-power',
        'no-capacity',
    ],
)
@pytest.mark.parametrize('const_properties', [False, True])
@pytest.mark.parametrize('ic', [1, 2])
def test_run_spider_retries_after_a_snapshot_that_is_not_complete(
    tmp_path, caplog, spoil, const_properties, ic
):
    """A snapshot that is empty, cut or lacks a field fails the attempt and is removed."""
    from proteus.interior_energetics.spider import RunSPIDER

    dirs, config = _entropy_refusal_env(tmp_path)
    config.interior_energetics.const_properties = const_properties
    data_dir, found = Path(dirs['output/data']), []

    def attempt(*args, **kwargs):
        found.append(sorted(f.name for f in data_dir.iterdir()))
        end = data_dir / ('120.json' if len(found) == 1 else '106.json')
        _write_entropy_snapshot(end)
        if len(found) == 1:
            text = end.read_text()
            end.write_text(spoil(text))
            assert end.read_text() != text
        return True

    with patch('proteus.interior_energetics.spider._try_spider', side_effect=attempt):
        assert RunSPIDER(dirs, config, None, {}, MagicMock(ic=ic)) is True
    # With ic 1 SPIDER does not start from the old snapshot, which is out of the way then
    old = ['100.json'] if ic == 2 else []
    assert found == [old] * 2
    assert sorted(f.name for f in data_dir.iterdir()) == [*old, '106.json']
    assert '120.json' in caplog.text


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'spoil',
    [
        lambda text: text.replace('"capacitance_s"', '"other"'),
        _without_values('capacitance_s'),
        lambda text: re.sub(r'("capacitance_s".*?"values": \[)[^,]*', r'\1 NaN', text),
        lambda text: re.sub(r'("capacitance_s".*?"values": \[)[^,]*', r'\1 0.0', text),
        *(
            lambda text, S=S: re.sub(r'("S_s".*?"values": \[)[^,]*', rf'\1 {S}', text)
            for S in ('NaN', 'Infinity', '-Infinity')
        ),
    ],
    ids=['missing', 'no-values', 'nan', 'zero', 'S-nan', 'S-inf', 'S-minus-inf'],
)
def test_run_spider_uses_the_table_limits_after_a_start_that_gives_no_limit(
    tmp_path, caplog, spoil
):
    """A start snapshot without a usable capacity or entropy moves no limit of the tables."""
    dirs, config = _entropy_refusal_env(tmp_path)
    start = Path(dirs['output/data'], '100.json')
    _write_entropy_snapshot(start, None, [-2900.0] + [2800.0] * 9)
    text = start.read_text()
    start.write_text(spoil(text))
    assert start.read_text() != text

    error, _ = _run_spider_with_states(
        dirs, config, [('1000100.json', [499.0] + [2800.0] * 10, None)]
    )
    assert 'has 499.0 J/kg/K. PROTEUS accepts 500.0 to 5000.0' in str(error)
    assert 'gives no entropy limit' in caplog.text
    result, found = _run_spider_with_states(
        dirs, config, [('1000100.json', [501.0] + [2800.0] * 10, None)]
    )
    assert result is True
    assert len(found) == 1


@pytest.mark.parametrize('const_properties', [False, True])
@pytest.mark.parametrize('other', [None, '-1.json'], ids=['no-file', 'negative-time'])
def test_run_spider_retries_a_first_call_that_wrote_no_snapshot(
    tmp_path, const_properties, other
):
    """SPIDER can end without an error and without a file named after a time."""
    from proteus.interior_energetics.spider import RunSPIDER

    dirs, config = _entropy_refusal_env(tmp_path)
    config.interior_energetics.const_properties = const_properties
    data_dir = Path(dirs['output/data'])
    (data_dir / '100.json').unlink()

    def attempt(*args, **kwargs):
        name = '0.json' if calls.call_count == 10 else other
        if name:
            _write_entropy_snapshot(data_dir / name)
        return True

    with patch('proteus.interior_energetics.spider._try_spider', side_effect=attempt) as calls:
        with pytest.raises(RuntimeError, match='SPIDER wrote no snapshot'):
            RunSPIDER(dirs, config, None, {}, MagicMock(ic=1))
        assert calls.call_count == 8
        # The file of the second attempt of the next call is accepted
        assert RunSPIDER(dirs, config, None, {}, MagicMock(ic=1)) is True
    assert calls.call_count == 10


def test_run_spider_moves_the_whole_start_snapshot_into_place(tmp_path):
    """A stop of PROTEUS during the restore leaves a complete start snapshot."""
    dirs, config = _entropy_refusal_env(tmp_path)
    start = Path(dirs['output/data'], '100.json')
    content, moves, replace = start.read_text(), [], os.replace

    def record(source, target):
        moves.append((Path(source).read_text(), str(target), Path(target).read_text()))
        replace(source, target)

    # The first attempt writes over the start file and fails
    states = [('100.json', [2900.0] * 11, None, False), ('106.json', None, None)]
    with patch('os.replace', side_effect=record):
        result, found = _run_spider_with_states(dirs, config, states)

    assert result is True
    assert found == [{'100.json': content}] * 2
    ((moved, target, overwritten),) = moves
    assert (moved, target) == (content, str(start))
    # The changed file stays whole until the move
    assert json.loads(overwritten)['data']['S_b']['values'] == ['1450.0'] * 11


def test_run_spider_removes_every_snapshot_of_a_failed_attempt(tmp_path):
    """SPIDER can write more than 1 snapshot in a call; none of a failed attempt stays."""
    from proteus.interior_energetics.spider import RunSPIDER

    dirs, config = _entropy_refusal_env(tmp_path)
    data_dir, found = Path(dirs['output/data']), []

    def attempt(*args, **kwargs):
        found.append(sorted(f.name for f in data_dir.iterdir()))
        for name in ('103.json', '110.json', '120.json') if len(found) == 1 else ('106.json',):
            _write_entropy_snapshot(data_dir / name)
        return len(found) > 1

    with patch('proteus.interior_energetics.spider._try_spider', side_effect=attempt):
        assert RunSPIDER(dirs, config, None, {}, MagicMock(ic=2)) is True
    assert found == [['100.json']] * 2


def test_read_entropy_range_takes_the_first_and_the_last_entropy(tmp_path):
    """With 1 pressure per entropy the highest entropy stands only in the last row."""
    from proteus.interior_energetics.spider import _read_entropy_range

    table = tmp_path / 'density.dat'
    table.write_text('# 5 1 3\n#\n#\n#\n# 1.0 2.0 1.0\n0 10 1\n0 20 1\n0 30 1\n')
    assert _read_entropy_range(str(table)) == (20.0, 60.0)
    # 3 pressures and 1 entropy: every row of the block has the same entropy
    table.write_text('# 5 3 1\n#\n#\n#\n# 1.0 2.0 1.0\n0 10 1\n1 10 1\n2 10 1\n')
    assert _read_entropy_range(str(table)) == (20.0, 20.0)


@pytest.mark.parametrize(
    ('S_b', 'S_s', 'named'),
    [
        ([2800.0] * 10 + [float('nan')], None, 'basic node 10'),
        ([float('inf')] + [2800.0] * 10, None, 'basic node 0'),
        (None, [2800.0] * 3 + [499.0] + [2800.0] * 6, 'staggered node 3'),
        (None, [499.0] + [2800.0] * 9, 'staggered node 0'),
        ([2800.0] * 5 + [5001.0] + [2800.0] * 5, None, 'basic node 5'),
    ],
    ids=['nan', 'inf', 'staggered-below', 'first-staggered', 'far-above'],
)
@pytest.mark.parametrize('ic', [1, 2])
def test_run_spider_refuses_each_kind_of_impossible_entropy(tmp_path, S_b, S_s, named, ic):
    """Not finite, more than 1/4 span below the tables, and more than 1 span above them are all
    refused, for a new entropy (ic 1) and for a start inside the tables (ic 2)."""
    dirs, config = _entropy_refusal_env(tmp_path)
    error, found = _run_spider_with_states(dirs, config, [('120.json', S_b, S_s)], ic)
    assert named in str(error)
    assert len(found) == 8


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('S_start', 'S_end', 'end', 'accepted'),
    [
        # The tables hold 1000 to 3000 J/kg/K, so 1/4 span is 500 J/kg/K. In 1 Myr
        # (3.15576e13 s) 2 times the heat of 1e17 W over 5e26 kg K is 12623.0 J/kg/K. The
        # lowest surface on a new mesh is 1.5 * S_start - 0.5 * 2800 J/kg/K.
        (-2900.0, -18872.0, '1000100.json', True),
        (-2900.0, -18874.0, '1000100.json', False),
        (2700.0, -10472.0, '1000100.json', True),
        (2700.0, -10474.0, '1000100.json', False),
        (-2900.0, -6250.1, '120.json', True),
        (-2900.0, -6251.0, '120.json', False),
        (2700.0, 500.1, '120.json', True),
        (2700.0, 499.0, '120.json', False),
        (-2900.0, 4999.0, '120.json', True),
        (-2900.0, 5001.0, '1000100.json', False),
    ],
    ids=[
        'cold-long',
        'cold-long-too-far',
        'warm-long',
        'warm-long-too-far',
        'cold',
        'cold-too-far',
        'just-below-tables',
        'below-tables',
        'back-into-tables',
        'above-tables',
    ],
)
def test_run_spider_lets_the_entropy_fall_with_the_heat_that_leaves_the_surface(
    tmp_path, S_start, S_end, end, accepted
):
    """The surface can fall from the lowest entropy at the start by the heat of the call.

    The entropy of a surface at the cold edge of the tables falls without a limit in time, so
    only the heat that it lost tells it from a fault. Nothing raises the upper limit.
    """
    dirs, config = _entropy_refusal_env(tmp_path)
    start = Path(dirs['output/data'], '100.json')
    _write_entropy_snapshot(start, None, [S_start] + [2800.0] * 9)

    result, found = _run_spider_with_states(
        dirs, config, [(end, [S_end] + [2800.0] * 10, None)]
    )

    if accepted:
        assert result is True
        assert len(found) == 1
    else:
        assert 'basic node 0 at ' in str(result)
        assert f' has {S_end:.1f} J/kg/K' in str(result)


def test_run_spider_does_not_compare_a_new_entropy_with_an_old_snapshot(tmp_path):
    """SPIDER does not start from the snapshot with ic 1, so a cold one widens no limit."""
    dirs, config = _entropy_refusal_env(tmp_path)
    _write_entropy_snapshot(Path(dirs['output/data'], '100.json'), None, [-2900.0] * 10)
    states = [('120.json', [-2900.0] * 11, None)]
    error, _ = _run_spider_with_states(dirs, config, states, ic=1)
    assert 'PROTEUS accepts 500.0 to 5000.0' in str(error)
    assert _run_spider_with_states(dirs, config, states, ic=2)[0] is True


@pytest.mark.physics_invariant
def test_entropy_refusal_counts_the_heat_of_a_part_of_a_year(tmp_path):
    """A call from 100.3 to 100.7 yr writes over its start file and counts for 0.4 yr of heat."""
    from proteus.interior_energetics.spider import _state_refusal

    dirs, config = _entropy_refusal_env(tmp_path)
    path = Path(dirs['output/data'], '100.json')
    _write_entropy_snapshot(path, None, [-2900.0] + [2800.0] * 9, years=100.3)
    start = path.read_bytes()
    # 2 * 1e22 W * 0.4 yr / 5e26 kg K = 504.9 J/kg/K below 1.5 * -2900 - 0.5 * 2800 - 500
    _write_entropy_snapshot(path, [-6754.0] * 11, power=1e22, years=100.7)
    assert _state_refusal(dirs, config, start) is None
    _write_entropy_snapshot(path, [-6756.0] * 11, power=1e22, years=100.7)
    assert '-6754.9 to 5000.0' in str(_state_refusal(dirs, config, start))


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('S_cell', 'lower'), [(2700.0, 500.0), (-2900.0, -6250.0)])
def test_entropy_refusal_gives_no_fall_when_heat_enters_the_surface(tmp_path, S_cell, lower):
    """Heat into the surface raises its entropy, so it moves no limit, however long the call.

    A surface that starts below the tables stays valid while it warms up.
    """
    from proteus.interior_energetics.spider import _state_refusal

    dirs, config = _entropy_refusal_env(tmp_path)
    start, end = (Path(dirs['output/data'], f'{year}.json') for year in (100, 1000100))
    _write_entropy_snapshot(start, None, [S_cell] + [2800.0] * 9)
    _write_entropy_snapshot(end, [lower + 0.1] + [2800.0] * 10, power=-1e17)
    assert _state_refusal(dirs, config, start.read_bytes()) is None
    _write_entropy_snapshot(end, [lower - 1.0] + [2800.0] * 10, power=-1e17)
    refusal = str(_state_refusal(dirs, config, start.read_bytes()))
    assert f'PROTEUS accepts {lower:.1f} to 5000.0' in refusal


@pytest.mark.parametrize(
    ('solid', 'melt'),
    [((1000.0, 2400.0), (1500.0, 3000.0)), ((1500.0, 3000.0), (1000.0, 2400.0))],
    ids=['solid-lowest', 'melt-lowest'],
)
def test_run_spider_names_the_limits_of_both_entropy_tables(tmp_path, solid, melt):
    """The lowest and the highest entropy come from both tables, and the error names the limits."""
    dirs, config = _entropy_refusal_env(tmp_path, solid=solid, melt=melt)
    error, _ = _run_spider_with_states(
        dirs, config, [('120.json', None, [-9.0] + [2800.0] * 9)], ic=1
    )
    assert 'staggered node 0 at 3.750e+09 Pa has -9.0 J/kg/K' in str(error)
    assert '1000.0 to 3000.0 J/kg/K' in str(error)
    assert '500.0 to 5000.0' in str(error)


@pytest.mark.parametrize(
    ('S', 'base', 'const_properties'),
    [
        (1000.0, 1000.0, False),
        (501.0, 501.0, False),
        (3500.0, 3500.0, False),
        (4999.0, 4999.0, False),
        (-4911.0, -4911.0, True),
        (8000.0, 6000.0, True),
    ],
    ids=[
        'table-minimum',
        'cold-rock',
        'hot-start',
        'below-upper-limit',
        'constant-properties',
        'constant-properties-cold-base',
    ],
)
def test_run_spider_accepts_a_state_that_is_not_refused(tmp_path, S, base, const_properties):
    """A new start (ic 1) passes just outside the tables, however far from the old snapshot.
    Constant properties need no table, and no check compares their base with the liquidus."""
    dirs, config = _entropy_refusal_env(tmp_path)
    if const_properties:
        dirs['spider_eos_dir'] = str(tmp_path / 'absent')
    config.interior_energetics.const_properties = const_properties
    states = [('120.json', [S] * 11, [S] * 9 + [base])]
    result, found = _run_spider_with_states(dirs, config, states, ic=1)
    assert result is True
    assert len(found) == 1
    assert Path(dirs['output/data'], '120.json').is_file()


def _run_spider_with_temperatures(dirs, config, start, end, ic=2):
    """Run RunSPIDER from ``start`` with ``end`` after every attempt, both the arguments of
    `_write_temperature_snapshot`. Returns the result, or the error, and the attempts made."""
    data_dir = Path(dirs['output/data'])
    # The end of an earlier call must not be the start of this one
    (data_dir / '120.json').unlink(missing_ok=True)
    _write_temperature_snapshot(data_dir / '100.json', **start)

    def attempt(*args, **kwargs):
        _write_temperature_snapshot(data_dir / '120.json', **end)
        return True

    return _run_attempts(dirs, config, ic, attempt)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('width', 'margin'), [(0.01, 300.0), (0.005, 300.0), (0.05, 1500.0)], ids=str
)
@pytest.mark.parametrize(
    ('start', 'surface', 'solidus', 'limit'),
    [
        ({'T_s': _at(3, 3000.0)}, 4500.0, 4500.0, 3000.0),
        ({'T_s': 4500.0, 'T_b': _at(5, 3000.0, 11)}, 4500.0, 4500.0, 3000.0),
        ({'T_s': 4500.0, 'T_b': _at(10, 3000.0, 11)}, 4500.0, 4500.0, 3000.0),
        ({'T_s': 4500.0, 'T_b': 4500.0}, 3000.0, 4500.0, 3000.0),
        # The solidus rises by 200 K per 15 GPa, so it is 3310 K at the 98.25 GPa of cell 6
        ({'T_s': 4500.0, 'T_b': 4500.0}, 4500.0, 2000.0 + 200.0 * np.arange(11), 3310.0),
    ],
    ids=['start-cell', 'start-interface', 'start-core', 'surface', 'solidus'],
)
def test_run_spider_refuses_a_cell_colder_than_heat_transport_leaves_it(
    tmp_path, width, margin, start, surface, solidus, limit
):
    """A cell can end 1 K less than the margin below the lowest of 3 temperatures, not 1 K more:
    the coldest node at the start, the uppermost cell at the end, the solidus of the cell."""
    from proteus.interior_energetics.spider import ImpossibleStateError

    dirs, config = _entropy_refusal_env(tmp_path)
    config.interior_energetics.spider.matprop_smooth_width = width
    ends = []
    for distance in (margin - 1.0, margin + 1.0):
        cells = _at(6, limit - distance)
        cells[0] = surface
        end = {'T_s': cells, 'solidus': solidus}
        ends.append(_run_spider_with_temperatures(dirs, config, start, end))

    (accepted, attempts), (error, refused_attempts) = ends
    assert accepted is True
    assert attempts == 1
    assert isinstance(error, ImpossibleStateError)
    assert refused_attempts == 8
    for text in (
        'staggered node 6 at 9.825e+10 Pa',
        f'has {limit - margin - 1.0:.1f} K',
        f'{limit - margin:.1f} K',
    ):
        assert text in str(error)
    assert (tmp_path / 'status').read_text().startswith('21\n')


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('start', 'cells', 'solidus', 'accepted'),
    [
        # Melt drains out of a mush at 44 GPa: SPIDER takes the cell 102 K below its solidus
        ({'T_s': 2950.0, 'T_b': 2934.0}, _at(3, 2426.0, rest=3498.0), 2528.0, True),
        # False base of 556 J/kg/K in a molten mantle, inside the tables
        ({'T_s': 3820.0}, _at(9, 1088.0, rest=3916.0), 4163.0, False),
        # A magma ocean over a base that was cold at the start
        ({'T_s': _at(9, 1000.0)}, _at(9, 1000.0), 4500.0, True),
        # A surface at the cold edge of the tables, which holds the temperature at 260 K
        ({'T_s': _at(0, 260.0)}, _at(0, 260.0, rest=1500.0), 2000.0, True),
    ],
    ids=['drained-mush', 'false-base', 'old-cold-base', 'surface-below-tables'],
)
def test_run_spider_tells_a_cold_layer_from_a_false_base(
    tmp_path, start, cells, solidus, accepted
):
    """Separation of melt, an old cold base and a frozen surface pass; a false base does not."""
    dirs, config = _entropy_refusal_env(tmp_path)
    end = {'T_s': cells, 'solidus': solidus}
    result, attempts = _run_spider_with_temperatures(dirs, config, start, end)
    assert attempts == (1 if accepted else 8)
    if accepted:
        assert result is True
    else:
        assert 'staggered node 9 at 1.455e+11 Pa has 1088.0 K' in str(result)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('width', 'margin'), [(0.01, 300.0), (0.02, 600.0)])
def test_run_spider_accepts_a_cell_at_the_temperature_limit(tmp_path, width, margin):
    """A cell exactly at the limit passes, and the next lower temperature does not."""
    from proteus.interior_energetics.spider import ImpossibleStateError

    dirs, config = _entropy_refusal_env(tmp_path)
    config.interior_energetics.spider.matprop_smooth_width = width
    start, limit = {'T_s': 4500.0, 'T_b': 4500.0}, 3000.0 - margin
    end = {'T_s': _at(6, limit), 'solidus': 3000.0}
    assert _run_spider_with_temperatures(dirs, config, start, end) == (True, 1)
    end['T_s'] = _at(6, np.nextafter(limit, 0.0))
    error, attempts = _run_spider_with_temperatures(dirs, config, start, end)
    assert attempts == 8
    assert isinstance(error, ImpossibleStateError)
    assert 'impossible temperature: staggered node 6' in str(error)


def _run_spider_with_base(dirs, config, start, above, base, edge, liquidus, ic=2):
    """Run RunSPIDER with these entropies [J/kg/K]: the lowest cell goes from ``start`` to
    ``base``, below a cell at ``above`` and over a core edge at ``edge``, with this ``liquidus`` at
    the core. The rest of the mantle is 400 J/kg/K hotter or colder than the 2 lowest cells."""
    data_dir = Path(dirs['output/data'])
    (data_dir / '120.json').unlink(missing_ok=True)
    _write_entropy_snapshot(data_dir / '100.json', S_s=[start - 400.0] * 9 + [start])
    attempt = _snapshot_attempt(
        data_dir / '120.json',
        S_b=[above + 400.0] * 10 + [edge],
        S_s=[above - 400.0] * 4 + [above + 400.0] * 4 + [above, base],
        liquidus_b=[above + 400.0] * 5 + [above - 400.0] * 5 + [liquidus],
    )
    return _run_attempts(dirs, config, ic, attempt)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('above', 'base', 'edge', 'accepted'),
    [
        (3323.60, 3143.88, 3520.35, False),
        (3231.37, 2140.05, 3539.04, False),
        (3323.60, 3323.44, 3517.27, True),
    ],
    ids=['false-base-liquid', 'false-base-mush', 'good-base'],
)
def test_run_spider_refuses_a_cold_cell_between_liquids(tmp_path, above, base, edge, accepted):
    """3 states that SPIDER gave for the Earth and Moon tutorial in its first long step. A liquid
    cell cannot lose heat to a hotter liquid above it and a hotter core below it."""
    from proteus.interior_energetics.spider import ImpossibleStateError

    dirs, config = _entropy_refusal_env(tmp_path, melt=(1500.0, 3300.0))
    run = _run_spider_with_base(dirs, config, 3535.78, above, base, edge, 2625.06)
    if accepted:
        assert run == (True, 1)
    else:
        error, attempts = run
        assert attempts == 8
        assert isinstance(error, ImpossibleStateError)
        for text in (
            f'staggered node 9 at 1.455e+11 Pa has {base:.1f} J/kg/K',
            f'accepts {above - 100.0:.1f} or more',
            f'the cell above it ({above:.1f}), the core edge ({edge:.1f}), the node at the start '
            'of the call (3535.8)',
            'liquidus of 2625.1',
        ):
            assert text in str(error)
        assert [f.name for f in Path(dirs['output/data']).iterdir()] == ['100.json']


@pytest.mark.physics_invariant
@pytest.mark.parametrize('lowest', ['start', 'above', 'edge'])
def test_run_spider_judges_a_base_that_was_and_is_between_liquids(tmp_path, lowest):
    """The limit is 100 J/kg/K below the lowest of the cell at the start, the cell above and the
    core edge. It acts only while all 3 are above the liquidus: melt that leaves a mush can cool
    the lowest cell further."""
    dirs, config = _entropy_refusal_env(tmp_path, melt=(1500.0, 3300.0))
    entropies = {'start': 3000.0, 'above': 3000.0, 'edge': 3000.0, lowest: 2900.0}

    def accepted(base, liquidus):
        run = _run_spider_with_base(dirs, config, base=base, liquidus=liquidus, **entropies)
        assert run[0] is True or 'accepts 2800.0 or more' in str(run[0])
        return run[0] is True

    assert accepted(2800.0, 2600.0)
    assert not accepted(np.nextafter(2800.0, 0.0), 2600.0)
    assert not accepted(2000.0, np.nextafter(2900.0, 0.0))
    assert accepted(2000.0, 2900.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('start', 'base'), [(2100.0, 2100.0), (2100.0, 2150.0), (2500.0, 2200.0)], ids=str
)
def test_run_spider_accepts_an_old_cold_base_below_new_melt(tmp_path, start, base):
    """Heat can melt the mantle above a base that is still a mush. Such a base is not judged,
    because melt that leaves it can cool it. Without a start state only the 2 neighbours count."""
    dirs, config = _entropy_refusal_env(tmp_path, melt=(1500.0, 3300.0))
    states = {'start': start, 'above': 3000.0, 'base': base, 'edge': 3100.0, 'liquidus': 2600.0}
    assert _run_spider_with_base(dirs, config, **states) == (True, 1)
    error, attempts = _run_spider_with_base(dirs, config, **states, ic=1)
    assert attempts == 8
    assert 'the cell above it (3000.0), the core edge (3100.0).' in str(error)


def _run_spider_with_field(dirs, config, name, change, ic):
    """Run RunSPIDER with an end state in which ``change`` maps the values [SI] of field ``name``,
    or removes the field when it is None. Returns the result, or the error, and the attempts."""
    end = Path(dirs['output/data'], '120.json')

    def attempt(*args, **kwargs):
        _write_temperature_snapshot(end)
        data = json.loads(end.read_text())
        field = data['data'].pop(name)
        if change is not None:
            values = [float(field['scaling']) * float(value) for value in field['values']]
            data['data'][name] = {'scaling': '1.0', 'values': change(values)}
        end.write_text(json.dumps(data))
        return True

    return _run_attempts(dirs, config, ic, attempt)


def _last(value):
    """Return a change that puts ``value`` at the deepest node."""
    return lambda values: [*values[:-1], value]


# JSON can hold an integer that no float can
TOO_LARGE = pytest.param(10**400, id='too-large')
CHECKED_FIELDS = (
    *('S_b', 'S_s', 'pressure_b', 'pressure_s', 'Etot_b', 'capacitance_s'),
    *('temp_b', 'temp_s', 'solidus_temp_b', 'liquidus_b'),
)
WRONG_SIZES = (lambda v: [], lambda v: v[:-1], lambda v: [*v, v[-1]], lambda v: v[:1])


@pytest.mark.physics_invariant
@pytest.mark.parametrize('ic', [1, 2])
@pytest.mark.parametrize(
    ('name', 'change'),
    [
        *((name, None) for name in ('solidus_temp_b', 'temp_s', 'temp_b', 'liquidus_b')),
        *((name, change) for name in CHECKED_FIELDS for change in WRONG_SIZES),
        *(
            (name, _last(value))
            for name in ('solidus_temp_b', 'liquidus_b', 'capacitance_s')
            for value in (math.nan, math.inf, 0.0, -10.0, 'text')
        ),
        *(
            ('pressure_b', _last(value))
            for value in (math.nan, math.inf, -math.inf, 0.0, 144e9)
        ),
        *(
            ('pressure_s', _last(value))
            for value in (math.nan, math.inf, -2e8, 2e9, 135e9, 150e9, 151e9)
        ),
        ('pressure_s', lambda v: [*v[:4], 75e9, 75e9, *v[6:]]),
        *(('pressure_b', lambda v, p=p: [p, *v[1:]]) for p in (math.nan, -math.inf, -1e9)),
        ('pressure_b', lambda v: v[::-1]),
    ],
)
def test_run_spider_refuses_a_state_that_the_checks_cannot_use(tmp_path, name, change, ic):
    """A field that is missing, has a wrong size or a value without meaning fails the attempt:
    a check that skips it would pass a false base. The state is no impossible state, and the file
    does not stay."""
    from proteus.interior_energetics.spider import ImpossibleStateError

    dirs, config = _entropy_refusal_env(tmp_path)
    assert _run_spider_with_field(dirs, config, name, list, 2) == (True, 1)
    Path(dirs['output/data'], '120.json').unlink()
    error, attempts = _run_spider_with_field(dirs, config, name, change, ic)
    assert attempts == 8
    assert 'incomplete snapshot' in str(error)
    assert name in str(error) or "'text'" in str(error)
    assert not isinstance(error, ImpossibleStateError)
    assert [f.name for f in Path(dirs['output/data']).iterdir()] == ['100.json']


@pytest.mark.physics_invariant
def test_run_spider_refuses_a_cell_without_thickness(tmp_path):
    """The solidus of a cell needs 2 different pressures, also when the cell is between them."""
    dirs, config = _entropy_refusal_env(tmp_path)
    pressure_b = 15e9 * np.minimum(np.arange(11), 9)
    pressure_s = 15e9 * np.minimum(np.arange(10) + CELL_FRACTION, 9)
    end = Path(dirs['output/data'], '120.json')
    attempt = _snapshot_attempt(end, pressure_b=pressure_b, pressure_s=pressure_s)
    error, attempts = _run_attempts(dirs, config, 2, attempt)
    assert attempts == 8
    assert type(error) is RuntimeError
    assert 'pressure_b' in str(error)


@pytest.mark.parametrize('num_levels', [10, 12])
@pytest.mark.parametrize('const_properties', [False, True])
def test_run_spider_refuses_a_state_with_other_levels(tmp_path, num_levels, const_properties):
    """The fields agree with each other, but not with the number of levels of the run. This is a
    failed attempt and no impossible state, so the run goes on."""
    dirs, config = _entropy_refusal_env(tmp_path)
    before = _files(dirs)
    config.interior_energetics.const_properties = const_properties
    states = [('120.json', None, None)]
    assert _run_spider_with_states(dirs, config, states)[0] is True
    Path(dirs['output/data'], '120.json').unlink()
    config.interior_energetics.num_levels = num_levels
    error, found = _run_spider_with_states(dirs, config, states)
    assert len(found) == 8
    assert type(error) is RuntimeError
    assert f'11 levels and not {num_levels}' in str(error)
    assert _files(dirs) == before


@pytest.mark.parametrize('ic', [1, 2])
@pytest.mark.parametrize('phase', ['solid', 'melt'])
@pytest.mark.parametrize('name', ['100.json', '120.json'], ids=['same-name', 'new-name'])
@pytest.mark.parametrize(
    'fault',
    [
        'no-number',
        (1000.0, math.inf),
        (-math.inf, 3000.0),
        (1000.0, math.nan),
        (3000.0, 1000.0),
    ],
    ids=str,
)
def test_run_spider_stops_at_a_broken_table(tmp_path, fault, name, phase, ic):
    """No other time step repairs a table, so its error is no failed attempt. The state that
    PROTEUS cannot check does not stay, and the state of the start stays bit by bit."""
    limits = {} if fault == 'no-number' else {phase: fault}
    dirs, config = _entropy_refusal_env(tmp_path, **limits)
    table = Path(dirs['spider_eos_dir'], f'density_{phase}.dat')
    if fault == 'no-number':
        table.write_text(table.read_text().replace('# 5 2 3', '# 5 two 3'))
    before = _files(dirs)
    attempt = MagicMock(
        side_effect=_snapshot_attempt(Path(dirs['output/data'], name), S_s=[2900.0] * 10)
    )
    match = "'two'" if fault == 'no-number' else f'density_{phase}.dat'
    with pytest.raises(ValueError, match=match) as caught:
        _run_attempts(dirs, config, ic, attempt)
    attempt.assert_called_once()
    assert 'snapshot' not in str(caught.value)
    assert _files(dirs) == before


@pytest.mark.parametrize('ic', [1, 2])
def test_run_spider_keeps_the_start_without_an_executable(tmp_path, ic):
    """SPIDER cannot start, so the state of the start stays bit by bit."""
    from proteus.interior_energetics.spider import RunSPIDER

    dirs, config = _entropy_refusal_env(tmp_path)
    before = _files(dirs)
    with pytest.raises(FileNotFoundError, match='SPIDER executable'):
        RunSPIDER(dirs, config, None, {}, MagicMock(ic=ic))
    assert list(before) == ['100.json']
    assert _files(dirs) == before


def test_run_spider_keeps_the_start_after_an_interrupt_at_its_removal(tmp_path):
    """A first call removes the start snapshot. A stop by the user right after that restores it."""
    dirs, config = _entropy_refusal_env(tmp_path)
    before, unlink = _files(dirs), Path.unlink

    def interrupted(path, *args, **kwargs):
        unlink(path, *args, **kwargs)
        raise KeyboardInterrupt

    with patch.object(Path, 'unlink', interrupted), pytest.raises(KeyboardInterrupt):
        _run_attempts(dirs, config, 1, _snapshot_attempt(Path(dirs['output/data'], '100.json')))
    assert _files(dirs) == before


@pytest.mark.physics_invariant
@pytest.mark.parametrize('ic', [1, 2])
@pytest.mark.parametrize(
    ('name', 'change'),
    [
        ('solidus_temp_b', _last(0.0)),
        ('pressure_b', _last(math.inf)),
        ('capacitance_s', None),
        # SPIDER writes null for a time that is not finite
        ('time_years', math.nan),
        ('time_years', -1.0),
    ],
)
def test_run_spider_stops_at_0_K_beside_another_fault(tmp_path, name, change, ic):
    """A second fault in the file does not turn an impossible state into a failed attempt. Alone,
    the second fault is a failed attempt."""
    from proteus.interior_energetics.spider import ImpossibleStateError

    dirs, config = _entropy_refusal_env(tmp_path)
    end = Path(dirs['output/data'], '120.json')
    fields = {}
    if name == 'time_years':
        fields['years'] = change
    elif change is not None:
        # The values of a good snapshot, so that the change is the only fault
        good = {'solidus_temp_b': [1000.0] * 11, 'pressure_b': 15e9 * np.arange(11)}[name]
        assert (
            _run_attempts(dirs, config, ic, _snapshot_attempt(end, **{name: good}))[0] is True
        )
        end.unlink()
        fields[name] = change(good)

    def attempt(*args, **kwargs):
        _write_entropy_snapshot(end, **fields)
        if name == 'capacitance_s':
            end.write_text(end.read_text().replace(name, 'other'))
        return True

    error, attempts = _run_attempts(dirs, config, ic, attempt)
    assert attempts == 8
    assert type(error) is RuntimeError
    fields['temp_s'] = _at(6, 0.0)
    error, attempts = _run_attempts(dirs, config, ic, attempt)
    assert attempts == 8
    assert isinstance(error, ImpossibleStateError)
    assert 'staggered node 6 at ' in str(error)
    assert 'has 0.0 K' in str(error)


@pytest.mark.parametrize('impossible', [False, True])
def test_run_spider_does_not_accept_the_state_of_an_earlier_first_call(tmp_path, impossible):
    """The search for the radius calls SPIDER with ic 1 again and again. A call that writes
    nothing must not pass with the state of the call before it, which stays after the failure."""
    from proteus.interior_energetics.spider import ImpossibleStateError

    dirs, config = _entropy_refusal_env(tmp_path, start='0.json')
    old = Path(dirs['output/data'], '0.json')
    content, made = old.read_text(), []

    def attempt(*args, **kwargs):
        made.append(1)
        if impossible and len(made) == 1:
            _write_temperature_snapshot(old, T_s=_at(6, 0.0))
        return True

    error, attempts = _run_attempts(dirs, config, 1, attempt)
    assert attempts == 8
    assert isinstance(error, RuntimeError)
    assert isinstance(error, ImpossibleStateError) == impossible
    assert ('has 0.0 K' if impossible else 'wrote no snapshot') in str(error)
    assert old.read_text() == content


@pytest.mark.parametrize('years', [math.nan, math.inf, -math.inf, TOO_LARGE])
def test_run_spider_refuses_a_first_state_without_a_time(tmp_path, years):
    """A first call has no start time to compare with, but its state needs a finite time."""
    dirs, config = _entropy_refusal_env(tmp_path)
    attempt = _snapshot_attempt(Path(dirs['output/data'], '120.json'), years=years)
    error, attempts = _run_attempts(dirs, config, 1, attempt)
    assert attempts == 8
    assert 'incomplete snapshot' in str(error)
    assert [f.name for f in Path(dirs['output/data']).iterdir()] == ['100.json']


def test_run_spider_says_that_the_start_has_no_time(tmp_path):
    """The error does not blame the end state for a time that the start snapshot lacks."""
    dirs, config = _entropy_refusal_env(tmp_path)
    start = Path(dirs['output/data'], '100.json')
    start.write_text(start.read_text().replace('"time_years"', '"other"'))
    error, found = _run_spider_with_states(dirs, config, [('120.json', None, None)])
    assert len(found) == 8
    assert 'from nan to 120.5 yr' in str(error)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('ic', [1, 2])
@pytest.mark.parametrize('value', [0.0, -10.0, math.nan, math.inf])
@pytest.mark.parametrize(
    ('name', 'node'), [('temp_s', 'staggered node 9'), ('temp_b', 'basic node 10')]
)
def test_run_spider_stops_at_a_temperature_that_cannot_be(tmp_path, name, node, value, ic):
    """0 K, a negative and a not finite temperature stop the run, as a cell that is too cold."""
    from proteus.interior_energetics.spider import ImpossibleStateError

    dirs, config = _entropy_refusal_env(tmp_path)
    error, attempts = _run_spider_with_field(dirs, config, name, _last(value), ic)
    assert attempts == 8
    assert isinstance(error, ImpossibleStateError)
    assert f'{node} at ' in str(error)
    assert f'has {value:.1f} K' in str(error)


@pytest.mark.physics_invariant
def test_run_spider_stops_at_a_state_that_is_not_finite(tmp_path):
    """When the solver itself gives NaN, each field that follows from the entropy is NaN: the
    entropy names the fault, and the heat capacity does not make it an incomplete file."""
    from proteus.interior_energetics.spider import ImpossibleStateError

    dirs, config = _entropy_refusal_env(tmp_path)
    nan = {name: np.full(10, np.nan) for name in ('S_s', 'temp_s', 'capacitance_s')}
    nan |= {name: np.full(11, np.nan) for name in ('S_b', 'temp_b', 'Etot_b')}
    attempt = _snapshot_attempt(Path(dirs['output/data'], '120.json'), **nan)
    error, attempts = _run_attempts(dirs, config, 2, attempt)
    assert attempts == 8
    assert isinstance(error, ImpossibleStateError)
    assert 'impossible entropy: basic node 0 at ' in str(error)


@pytest.mark.parametrize('years', [None, 100.0, 99.0, math.nan, math.inf, TOO_LARGE])
@pytest.mark.parametrize('impossible', [False, True])
def test_run_spider_does_not_accept_the_start_state_again(tmp_path, years, impossible):
    """SPIDER can end without an error and without a later state. The start state is then no
    result, and it does not hide the impossible state of an earlier attempt."""
    from proteus.interior_energetics.spider import ImpossibleStateError

    dirs, config = _entropy_refusal_env(tmp_path)
    start = Path(dirs['output/data'], '100.json')
    content, made = start.read_text(), []

    def attempt(*args, **kwargs):
        made.append(1)
        if impossible and len(made) == 1:
            _write_temperature_snapshot(start.with_name('120.json'), T_s=_at(6, 100.0))
        elif years is not None:
            _write_entropy_snapshot(start, years=years)
        return True

    error, attempts = _run_attempts(dirs, config, 2, attempt)
    assert attempts == 8
    assert isinstance(error, RuntimeError)
    assert isinstance(error, ImpossibleStateError) == impossible
    assert start.read_text() == content


@pytest.mark.parametrize('spoil', ['missing', 'nan'])
def test_run_spider_warns_when_the_start_has_no_temperature(tmp_path, caplog, spoil):
    """A start without temperatures gives no limit: a retry would find the same start, so the
    state passes with a warning. The limit of 0 K and the entropy limits stay."""
    from proteus.interior_energetics.spider import ImpossibleStateError, RunSPIDER

    dirs, config = _entropy_refusal_env(tmp_path)
    start = Path(dirs['output/data'], '100.json')
    data = json.loads(start.read_text())
    if spoil == 'missing':
        del data['data']['temp_b']
    else:
        data['data']['temp_b']['values'][-1] = math.nan
    start.write_text(json.dumps(data))

    def attempt(*args, **kwargs):
        _write_temperature_snapshot(Path(dirs['output/data'], '120.json'), T_s=_at(6, 100.0))
        return True

    with patch('proteus.interior_energetics.spider._try_spider', side_effect=attempt) as calls:
        assert RunSPIDER(dirs, config, None, {}, MagicMock(ic=2)) is True
    assert calls.call_count == 1
    assert 'gives no temperature limit' in caplog.text
    start.with_name('120.json').unlink()
    error, attempts = _run_spider_with_field(dirs, config, 'temp_s', _last(0.0), 2)
    assert isinstance(error, ImpossibleStateError)
    assert attempts == 8
    assert 'staggered node 9' in str(error)
    error, found = _run_spider_with_states(dirs, config, [('130.json', [-4911.0] * 11, None)])
    assert 'impossible entropy' in str(error)
    assert found == [{'100.json': json.dumps(data)}] * 8


@pytest.mark.parametrize(('ic', 'const_properties'), [(1, False), (2, True)])
def test_run_spider_sets_no_temperature_limit_without_a_start_or_tables(
    tmp_path, ic, const_properties
):
    """A new entropy (ic 1) has no start temperatures, and constant properties have no solidus."""
    dirs, config = _entropy_refusal_env(tmp_path)
    end = {'T_s': _at(6, 100.0)}
    assert _run_spider_with_temperatures(dirs, config, {}, end)[1] == 8
    config.interior_energetics.const_properties = const_properties
    result, attempts = _run_spider_with_temperatures(dirs, config, {}, end, ic=ic)
    assert result is True
    assert attempts == 1


@pytest.mark.unit
def test_try_spider_heat_tidal_active_limits_poststep_change(tmp_path):
    """_try_spider tightens -tsurf_poststep_change when tidal heating is active."""
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, eos_base, mc_base, _ = _setup_spider_env(tmp_path)

    interior_o = MagicMock()
    interior_o.ic = 1
    interior_o.tides = np.array([1e-5] * 10)  # > 1e-10 tidal-active threshold

    config.interior_energetics.heat_tidal = True
    # Set well below tmagma_atol (100.0, see _setup_spider_env) so the tidal
    # cap is the binding constraint, not the baseline poststep tolerance.
    config.interior_energetics.tmagma_tides_step = 5.0

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', mc_base),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ),
    ):
        mock_run.return_value = MagicMock(returncode=0)
        result = _try_spider(
            dirs,
            config,
            IC_INTERIOR=1,
            hf_all=None,
            hf_row=hf_row,
            step_sf=1.0,
            atol_sf=1.0,
            interior_o=interior_o,
        )

    assert result is True
    call_args = mock_run.call_args[0][0]
    idx = call_args.index('-tsurf_poststep_change')
    poststep_passed = float(call_args[idx + 1])
    assert poststep_passed == pytest.approx(5.0)
    # Discrimination: the tidal limit (5.0) must win over the untidal
    # baseline (tmagma_atol=100.0). A regression that dropped the min()
    # and always used dT_poststep would pass any "< 1000" style check but
    # fail this tight pin against the baseline value.
    assert poststep_passed < config.interior_energetics.tmagma_atol


@pytest.mark.unit
def test_try_spider_heat_tidal_inactive_uses_baseline_poststep_change(tmp_path):
    """_try_spider leaves -tsurf_poststep_change untouched when tides are quiescent."""
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, eos_base, mc_base, _ = _setup_spider_env(tmp_path)

    interior_o = MagicMock()
    interior_o.ic = 1
    interior_o.tides = np.zeros(10)  # below the 1e-10 tidal-active threshold

    config.interior_energetics.heat_tidal = True
    config.interior_energetics.tmagma_tides_step = 5.0

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', mc_base),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ),
    ):
        mock_run.return_value = MagicMock(returncode=0)
        result = _try_spider(
            dirs,
            config,
            IC_INTERIOR=1,
            hf_all=None,
            hf_row=hf_row,
            step_sf=1.0,
            atol_sf=1.0,
            interior_o=interior_o,
        )

    assert result is True
    call_args = mock_run.call_args[0][0]
    idx = call_args.index('-tsurf_poststep_change')
    poststep_passed = float(call_args[idx + 1])
    # hf_row['Time'] == 0.0 in _setup_spider_env, so the baseline value is
    # tmagma_atol (100.0), unaffected by the unused 5.0 K tidal cap.
    assert poststep_passed == pytest.approx(config.interior_energetics.tmagma_atol)


# ============================================================================
# test ReadSPIDER
# ============================================================================


@pytest.mark.unit
def test_read_spider_basic(tmp_path):
    """ReadSPIDER extracts scalars and arrays from a SPIDER JSON file."""
    from proteus.interior_energetics.common import Interior_t
    from proteus.interior_energetics.spider import ReadSPIDER

    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    _make_spider_json(str(data_dir / '0.json'), step=0, num_stag=10, num_basic=11)

    # Create a minimal lookup_rho_melt table
    nP, nS = 3, 4
    P_vals = np.linspace(0, 135e9, nP)
    S_vals = np.linspace(2000, 3200, nS)
    lookup = np.zeros((nS, nP, 3))
    for j in range(nS):
        for i in range(nP):
            lookup[j, i, 0] = P_vals[i]
            lookup[j, i, 1] = S_vals[j]
            lookup[j, i, 2] = 4000.0

    interior_o = Interior_t(11)
    interior_o.lookup_rho_melt = lookup

    config = MagicMock()
    config.planet.prevent_warming = False

    dirs = {
        'output': str(tmp_path),
        'output/data': str(data_dir),
    }

    sim_time, output = ReadSPIDER(dirs, config, R_int=6.371e6, interior_o=interior_o)

    assert sim_time == 0
    assert output['T_magma'] == pytest.approx(2500.0)
    assert output['Phi_global'] == pytest.approx(0.3)
    assert 0 <= output['Phi_global_vol'] <= 1.0
    assert len(interior_o.phi) == 10
    assert len(interior_o.radius) == 11


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_read_spider_solver_power_uses_rho_s_volume_s(tmp_path):
    """Each source heats rho times volume in each shell, with flux at the outer face."""
    import json

    from proteus.interior_energetics.common import Interior_t
    from proteus.interior_energetics.spider import ReadSPIDER

    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    path = data_dir / '0.json'
    _make_spider_json(str(path), step=0, num_stag=10, num_basic=11)
    doc = json.loads(path.read_text())
    n = np.arange(10)
    fields = {
        'mass_s': 4.0e23 * (1.0 + 0.05 * n),
        'rho_s': 3000.0 + 250.0 * n,
        'volume_s': 1.2e20 * (1.0 - 0.04 * n),
        'Hradio_s': 1.0e-12 * (1.0 + 0.1 * n),
        'Htidal_s': 6.0e-9 * (1.0 + 0.3 * n) / (3000.0 + 250.0 * n),  # q_vol / rho_s
        'phi_s': 0.1 + 0.05 * n,
    }
    radius_b = np.linspace(6.4e6, 3.5e6, 11)  # surface to CMB, as SPIDER orders them
    fields_b = {'area_b': 4.0 * np.pi * radius_b**2, 'radius_b': radius_b}
    for key, values in {**fields, **fields_b}.items():
        doc['data'][key]['values'] = values.tolist()
    path.write_text(json.dumps(doc))
    rho_vol = fields['rho_s'] * fields['volume_s']
    assert not np.allclose(rho_vol, fields['mass_s'], rtol=0.05)

    interior_o = Interior_t(11)
    P_vals, S_vals = np.linspace(0, 135e9, 3), np.linspace(2000, 3200, 4)
    lookup = np.zeros((4, 3, 3))
    lookup[:, :, 0], lookup[:, :, 1], lookup[:, :, 2] = P_vals, S_vals[:, None], 4000.0
    interior_o.lookup_rho_melt = lookup
    config = MagicMock()
    config.planet.prevent_warming = False
    dirs = {'output': str(tmp_path), 'output/data': str(data_dir)}
    _, output = ReadSPIDER(dirs, config, R_int=6.371e6, interior_o=interior_o)

    assert output['Q_radio_W'] == pytest.approx(np.dot(fields['Hradio_s'], rho_vol), rel=1e-12)
    assert output['Q_tidal_W'] == pytest.approx(np.dot(fields['Htidal_s'], rho_vol), rel=1e-12)
    area = fields_b['area_b'][0]  # the surface node
    assert output['F_radio'] * area == pytest.approx(output['Q_radio_W'], rel=1e-12)
    assert output['F_tidal'] * area == pytest.approx(output['Q_tidal_W'], rel=1e-12)
    melt_volume = fields['phi_s'] * rho_vol / 4000.0  # the fixture's melt density
    assert output['Phi_global_vol'] == pytest.approx(
        melt_volume.sum() / fields['volume_s'].sum()
    )


@pytest.mark.unit
def test_read_spider_cmb_pressure_and_flux(tmp_path):
    """ReadSPIDER reads P_cmb and F_cmb from the last basic node.

    SPIDER's basic-node arrays run surface-to-CMB, so the core-mantle
    boundary value is the last entry of ``pressure_b`` and ``Jtot_b``, the
    same node ``T_cmb`` already reads from ``temp_s``. The fixture uses
    monotonic, non-degenerate values so a wrong index (e.g. the surface
    node at index 0) is caught rather than accidentally matching.
    """
    from proteus.interior_energetics.common import Interior_t
    from proteus.interior_energetics.spider import ReadSPIDER

    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    _make_spider_json(str(data_dir / '0.json'), step=0, num_stag=10, num_basic=11)

    nP, nS = 3, 4
    P_vals = np.linspace(0, 135e9, nP)
    S_vals = np.linspace(2000, 3200, nS)
    lookup = np.zeros((nS, nP, 3))
    for j in range(nS):
        for i in range(nP):
            lookup[j, i, 0] = P_vals[i]
            lookup[j, i, 1] = S_vals[j]
            lookup[j, i, 2] = 4000.0

    interior_o = Interior_t(11)
    interior_o.lookup_rho_melt = lookup

    config = MagicMock()
    config.planet.prevent_warming = False

    dirs = {'output': str(tmp_path), 'output/data': str(data_dir)}

    sim_time, output = ReadSPIDER(dirs, config, R_int=6.371e6, interior_o=interior_o)

    assert output['P_cmb'] == pytest.approx(150e9)
    assert output['F_cmb'] == pytest.approx(3.0)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_read_spider_t_cmb_node_is_last_basic_node(tmp_path):
    """ReadSPIDER reports ``T_cmb_node`` from the last ``temp_b`` entry.

    SPIDER's basic-node arrays run surface-to-CMB, so the CMB node is
    ``temp_b[-1]`` (4200 K in the fixture). ``T_cmb`` stays the bottom
    staggered cell (2500 K), so the two columns differ, and an index-0
    read (2400 K, the surface node) would also fail the assertion.
    """
    from proteus.interior_energetics.common import Interior_t
    from proteus.interior_energetics.spider import ReadSPIDER

    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    _make_spider_json(str(data_dir / '0.json'), step=0, num_stag=10, num_basic=11)

    nP, nS = 3, 4
    lookup = np.zeros((nS, nP, 3))
    lookup[:, :, 0] = np.linspace(0, 135e9, nP)[None, :]
    lookup[:, :, 1] = np.linspace(2000, 3200, nS)[:, None]
    lookup[:, :, 2] = 4000.0

    interior_o = Interior_t(11)
    interior_o.lookup_rho_melt = lookup

    config = MagicMock()
    config.planet.prevent_warming = False
    dirs = {'output': str(tmp_path), 'output/data': str(data_dir)}

    _, output = ReadSPIDER(dirs, config, R_int=6.371e6, interior_o=interior_o)

    assert output['T_cmb_node'] == pytest.approx(4200.0)
    assert output['T_cmb'] == pytest.approx(2500.0)
    assert output['T_cmb_node'] != pytest.approx(output['T_cmb'])


@pytest.mark.unit
def test_read_spider_returns_precise_time_years(tmp_path):
    """ReadSPIDER returns time_years from JSON, not the integer filename.

    When tsurf_poststep_change terminates SPIDER early, the JSON filename
    (llround of time) can differ from the precise time_years inside the
    file. ReadSPIDER must return the precise value so that the coupling
    loop advances hf_row['Time'] by the actual evolution interval, not
    the requested dtswitch.

    Regression test for the SPIDER time desync bug where PROTEUS's clock
    raced ahead of SPIDER's internal state by thousands of years.
    """
    from proteus.interior_energetics.common import Interior_t
    from proteus.interior_energetics.spider import ReadSPIDER

    data_dir = tmp_path / 'data'
    data_dir.mkdir()

    # Simulate early termination: filename is 175.json (llround),
    # but time_years inside is 100.7 (SPIDER stopped early).
    _make_spider_json(
        str(data_dir / '175.json'),
        step=10,
        sim_time=100.7,
        num_stag=10,
        num_basic=11,
    )

    nP, nS = 3, 4
    P_vals = np.linspace(0, 135e9, nP)
    S_vals = np.linspace(2000, 3200, nS)
    lookup = np.zeros((nS, nP, 3))
    for j in range(nS):
        for i in range(nP):
            lookup[j, i, 0] = P_vals[i]
            lookup[j, i, 1] = S_vals[j]
            lookup[j, i, 2] = 4000.0

    interior_o = Interior_t(11)
    interior_o.lookup_rho_melt = lookup

    config = MagicMock()
    config.planet.prevent_warming = False

    dirs = {'output': str(tmp_path), 'output/data': str(data_dir)}

    sim_time, output = ReadSPIDER(dirs, config, R_int=6.371e6, interior_o=interior_o)

    # sim_time must be the precise time_years (100.7), NOT the filename (175)
    assert sim_time == pytest.approx(100.7), (
        f'ReadSPIDER returned sim_time={sim_time}, expected 100.7 from time_years. '
        f'If this is 175, the code is reading the filename instead of the JSON.'
    )
    # Discrimination: the precise-vs-llround difference is 74.3 yr.
    # A regression reading the filename stem would land at exactly
    # 175.0; the assertion below fails that scenario specifically
    # (the approx-pin alone tolerates ~ 1e-6 of 100.7, far below 74.3).
    assert abs(sim_time - 175.0) > 10.0


@pytest.mark.unit
def test_read_spider_prevent_warming(tmp_path):
    """ReadSPIDER clamps F_int to 1e-8 when prevent_warming is True."""
    from proteus.interior_energetics.common import Interior_t
    from proteus.interior_energetics.spider import ReadSPIDER

    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    _make_spider_json(str(data_dir / '0.json'), step=0, num_stag=10, num_basic=11)

    nP, nS = 3, 4
    P_vals = np.linspace(0, 135e9, nP)
    S_vals = np.linspace(2000, 3200, nS)
    lookup = np.zeros((nS, nP, 3))
    for j in range(nS):
        for i in range(nP):
            lookup[j, i, 0] = P_vals[i]
            lookup[j, i, 1] = S_vals[j]
            lookup[j, i, 2] = 4000.0

    interior_o = Interior_t(11)
    interior_o.lookup_rho_melt = lookup

    config = MagicMock()
    config.planet.prevent_warming = True

    dirs = {'output': str(tmp_path), 'output/data': str(data_dir)}

    sim_time, output = ReadSPIDER(dirs, config, R_int=6.371e6, interior_o=interior_o)

    # F_int is non-negative when prevent_warming is in effect.
    assert output['F_int'] >= 1e-8
    # Discrimination: the prevent_warming clamp lives in the wrapper,
    # not in ReadSPIDER; the read path must pass the raw Fatm=1e5
    # from the JSON through untouched. A regression that collapsed
    # F_int down to the 1e-8 floor at the read site would still
    # satisfy the >=1e-8 line but fail this exact-pin.
    assert output['F_int'] == pytest.approx(1e5, rel=1e-9)


@pytest.mark.unit
def test_read_spider_nan_temperature(tmp_path):
    """ReadSPIDER raises when T_magma is NaN."""
    from proteus.interior_energetics.common import Interior_t
    from proteus.interior_energetics.spider import ReadSPIDER

    data_dir = tmp_path / 'data'
    data_dir.mkdir()

    # Create a JSON with NaN temperature_surface
    fpath = str(data_dir / '0.json')
    _make_spider_json(fpath, step=0, num_stag=10, num_basic=11)

    # Patch the temperature to NaN
    with open(fpath) as f:
        jdata = json.load(f)
    jdata['atmosphere']['temperature_surface']['values'] = [float('nan')]
    with open(fpath, 'w') as f:
        json.dump(jdata, f)

    nP, nS = 3, 4
    lookup = np.zeros((nS, nP, 3))
    for j in range(nS):
        for i in range(nP):
            lookup[j, i, 0] = i * 45e9
            lookup[j, i, 1] = 2000 + j * 400
            lookup[j, i, 2] = 4000.0

    interior_o = Interior_t(11)
    interior_o.lookup_rho_melt = lookup

    config = MagicMock()
    config.planet.prevent_warming = False

    dirs = {'output': str(tmp_path), 'output/data': str(data_dir)}

    with pytest.raises(Exception, match='NaN') as excinfo:
        ReadSPIDER(dirs, config, R_int=6.371e6, interior_o=interior_o)
    # Discrimination: the raised error must name the magma-ocean
    # temperature, not some other downstream NaN (e.g. F_int or
    # T_pot). The Fatm value of 1e5 in the fake JSON is finite, so
    # a regression that raised on a different field would name a
    # different quantity here.
    assert 'temperature' in str(excinfo.value).lower()


# ============================================================================
# Additional MyJSON method coverage
# ============================================================================


@pytest.mark.unit
def test_myjson_get_dict_units(tmp_path):
    """MyJSON.get_dict_units returns units string or None for 'None'."""
    from proteus.interior_energetics.spider import MyJSON

    fpath = str(tmp_path / '0.json')
    _make_spider_json(fpath)

    jobj = MyJSON(fpath)
    # temperature_surface has units='K'
    units = jobj.get_dict_units(('atmosphere', 'temperature_surface'))
    assert units == 'K'

    # Fatm has units='W/m2'
    units = jobj.get_dict_units(('atmosphere', 'Fatm'))
    assert units == 'W/m2'

    # phi_global has units='None' → should return None
    units = jobj.get_dict_units(('rheological_front_phi', 'phi_global'))
    assert units is None


@pytest.mark.unit
def test_myjson_get_dict_values_internal(tmp_path):
    """MyJSON.get_dict_values_internal strips top and bottom nodes."""
    from proteus.interior_energetics.spider import MyJSON

    fpath = str(tmp_path / '0.json')
    _make_spider_json(fpath, num_basic=11)

    jobj = MyJSON(fpath)
    # radius_b has 11 values; internal should strip first and last -> 9
    full = jobj.get_dict_values(['data', 'radius_b'])
    internal = jobj.get_dict_values_internal(['data', 'radius_b'])
    assert len(internal) == 9
    # Discrimination: the stripped values must be the original full[1:-1]
    # array, not the full[:-2] (strip-tail) or full[2:] (strip-head)
    # variants that an off-by-one indexing regression would produce.
    np.testing.assert_array_equal(internal, full[1:-1])


@pytest.mark.unit
def test_myjson_phase_boolean_all_branches(tmp_path):
    """Phase boolean arrays work for basic, basic_internal, and staggered."""
    from proteus.interior_energetics.spider import MyJSON

    fpath = str(tmp_path / '0.json')
    _make_spider_json(fpath, num_stag=10, num_basic=11)

    jobj = MyJSON(fpath)

    # Test all node types for each phase method
    for method_name in (
        'get_mixed_phase_boolean_array',
        'get_melt_phase_boolean_array',
        'get_solid_phase_boolean_array',
    ):
        method = getattr(jobj, method_name)
        for nodes in ('basic', 'basic_internal', 'staggered'):
            result = method(nodes=nodes)
            assert isinstance(result, np.ndarray), f'{method_name}({nodes}) failed'
            if nodes == 'basic':
                assert len(result) == 11
            elif nodes == 'basic_internal':
                assert len(result) == 9
            elif nodes == 'staggered':
                assert len(result) == 10


# ============================================================================
# blend_mesh_files: node count mismatch branch
# ============================================================================


@pytest.mark.unit
def test_blend_mesh_node_count_mismatch(spider_json_dir, caplog):
    """blend_mesh_files returns 0.0 when old and new meshes have different node counts."""
    import logging

    # Create two mesh files with different node counts
    N_b_old = 50
    r_b_old = np.linspace(6.371e6, 3.48e6, N_b_old)
    r_s_old = 0.5 * (r_b_old[:-1] + r_b_old[1:])
    old_path = os.path.join(spider_json_dir, 'old_50.dat')
    _make_mesh_file(old_path, r_b_old, r_s_old)

    N_b_new = 30  # Different count
    r_b_new = np.linspace(6.371e6, 3.48e6, N_b_new)
    r_s_new = 0.5 * (r_b_new[:-1] + r_b_new[1:])
    new_path = os.path.join(spider_json_dir, 'new_30.dat')
    _make_mesh_file(new_path, r_b_new, r_s_new)

    with caplog.at_level(logging.WARNING, logger='fwl.proteus.interior_energetics.spider'):
        result = blend_mesh_files(old_path, new_path, max_shift=0.05)

    assert result == pytest.approx(0.0, abs=1e-12)
    assert 'node count changed' in caplog.text.lower()


# ============================================================================
# _try_spider with IC_INTERIOR=2 (resume path)
# ============================================================================


@pytest.mark.unit
def test_try_spider_resume_ic2(tmp_path):
    """_try_spider with IC_INTERIOR=2 reads JSON to get step number."""
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, eos_base, mc_base, _ = _setup_spider_env(tmp_path)

    # IC_INTERIOR=2 needs a JSON file at the current time
    hf_row['Time'] = 100.0
    _make_spider_json(str(tmp_path / 'output' / 'data' / '100.json'), step=5)
    _make_spider_json(str(tmp_path / 'output' / 'data' / '90.json'), step=4)

    import pandas as pd

    hf_all = pd.DataFrame(
        {
            'Time': [0.0, 50.0, 100.0],
            'T_magma': [3000.0, 2800.0, 2600.0],
        }
    )

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', mc_base),
        patch('proteus.interior_energetics.spider.next_step', return_value=50.0),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
    ):
        mock_run.return_value = MagicMock(returncode=0)
        result = _try_spider(
            dirs,
            config,
            IC_INTERIOR=2,
            hf_all=hf_all,
            hf_row=hf_row,
            step_sf=1.0,
            atol_sf=1.0,
        )

    assert result is True
    call_args = mock_run.call_args[0][0]
    # IC=2 sets nstepsmacro from step + nsteps (step=5, nsteps=1)
    idx = call_args.index('-nstepsmacro')
    assert call_args[idx + 1] == '6'
    start = call_args[call_args.index('-ic_interior_filename') + 1]
    assert os.path.basename(start) == '100.json'


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('remaining', 'expected_dt', 'expected_next'),
    [(3, 1100.0, 2), (0, 1600.0, 0)],
    ids=['after-slow-down', 'no-recent-slow-down'],
)
def test_try_spider_limits_the_growth_after_a_slow_down(
    tmp_path, remaining, expected_dt, expected_next
):
    """SPIDER receives a step that grows by 1.1 while the count of the last slow-down
    is active, and by 1.6 without it. The previous step is 1000 yr."""
    from proteus.interior_energetics.spider import _try_spider
    from tests.interior_energetics.test_timestep import (
        _make_config,
        _make_hf_all,
        _make_interior_o,
    )

    dirs, config, hf_row, eos_base, mc_base, _ = _setup_spider_env(tmp_path)
    controller = _make_config(hysteresis_iters=3, hysteresis_sfinc=1.1)
    for section in ('params', 'star', 'escape', 'planet'):
        setattr(config, section, getattr(controller, section))
    history = _make_hf_all(dt_prev=1000.0)
    hf_row.update(history.iloc[-1].to_dict())
    _make_spider_json(str(tmp_path / 'output' / 'data' / '9000.json'), step=5)
    interior = _make_interior_o()
    interior.dt_hysteresis_remaining = remaining
    interior.dt_hysteresis_next = 9  # stale proposal that this attempt must replace

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', mc_base),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
    ):
        mock_run.return_value = MagicMock(returncode=0)
        assert _try_spider(dirs, config, 2, history, hf_row, 1.0, 1.0, interior_o=interior)

    command = mock_run.call_args[0][0]
    # SPIDER reads the step with 7 significant digits.
    step = float(command[command.index('-dtmacro') + 1])
    assert step == pytest.approx(expected_dt, rel=1e-6)
    assert interior.dt_hysteresis_next == expected_next


# ============================================================================
# _try_spider with heat_radiogen=True
# ============================================================================


@pytest.mark.unit
def test_try_spider_heat_radiogen(tmp_path):
    """_try_spider adds radionuclide flags when heat_radiogenic is True: the Mercury
    inputs at Solar System formation reach SPIDER with 6 significant digits and a
    negative t0, 8 Myr before the model start."""
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, eos_base, mc_base, _ = _setup_spider_env(tmp_path)

    # Enable radiogenic heat
    config.interior_energetics.heat_radiogenic = True
    config.interior_energetics.radio_tref = 0.0  # Gyr
    config.star.age_ini = 0.008  # Gyr
    ie = config.interior_energetics
    ie.radio_Al, ie.radio_Al26_abund = 1.95e4, 0.0  # ppmw, kg/kg: no 26Al
    ie.radio_Fe, ie.radio_Fe60_abund = 0.0, 9.8472e-9  # no Fe: no 60Fe
    # input/planets/mercury.toml: K, Th, U [ppmw] and mass ratios at formation
    ie.radio_K, ie.radio_K40_abund = 403.56, 1.5090e-3
    ie.radio_Th, ie.radio_Th232_abund = 0.061432, 1.0
    ie.radio_U, ie.radio_U235_abund, ie.radio_U238_abund = 0.073836, 0.23515, 0.76485

    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', mc_base),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ),
        patch(
            'proteus.interior_energetics.spider.radnuc_data',
            {
                'k40': {'heatprod': 2.92e-5, 'halflife': 1.25e9},
                'th232': {'heatprod': 2.64e-5, 'halflife': 1.40e10},
                'u235': {'heatprod': 5.69e-4, 'halflife': 7.04e8},
                'u238': {'heatprod': 9.46e-5, 'halflife': 4.47e9},
            },
        ),
    ):
        mock_run.return_value = MagicMock(returncode=0)
        result = _try_spider(
            dirs,
            config,
            IC_INTERIOR=1,
            hf_all=None,
            hf_row=hf_row,
            step_sf=1.0,
            atol_sf=1.0,
        )

    assert result is True
    call_args = mock_run.call_args[0][0]

    # Radionuclide flags should be present
    assert '-radionuclide_names' in call_args
    assert '-k40_t0' in call_args
    assert '-th232_t0' in call_args
    assert '-u235_t0' in call_args
    # Isotopes with a zero element total or a zero ratio are not passed
    assert '-al26_t0' not in call_args
    assert '-fe60_t0' not in call_args

    def _flag(name):
        return float(call_args[call_args.index(name) + 1])

    assert call_args[call_args.index('-radionuclide_names') + 1] == 'k40,th232,u235,u238'
    # Ratios come from the config and concentrations keep their significant digits;
    # '%.5f' would send U as 0.07384, 5e-5 off
    assert _flag('-k40_abundance') == pytest.approx(1.5090e-3, rel=1e-6)
    assert _flag('-th232_abundance') == pytest.approx(1.0, rel=1e-6)
    assert _flag('-u235_abundance') == pytest.approx(0.23515, rel=1e-6)
    assert _flag('-u238_abundance') == pytest.approx(0.76485, rel=1e-6)
    assert _flag('-k40_concentration') == pytest.approx(403.56, rel=1e-6)
    assert _flag('-th232_concentration') == pytest.approx(0.061432, rel=1e-6)
    assert _flag('-u235_concentration') == pytest.approx(0.073836, rel=1e-6)
    assert _flag('-u238_concentration') == pytest.approx(0.073836, rel=1e-6)
    # Model time of the inputs: (0 - 0.008) Gyr, 8 Myr before the start, in yr
    assert _flag('-k40_t0') == pytest.approx(-8.0e6, rel=1e-6)
    assert _flag('-u235_t0') == pytest.approx(-8.0e6, rel=1e-6)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_read_spider_records_the_skin_thickness_in_effect(tmp_path):
    """boundary_layer_thickness is the skin thickness passed in (5.9 m of graphite
    under 'saturation'), and without one it falls back to the numeric config value;
    the config string 'saturation' never reaches the numeric column."""
    from proteus.interior_energetics.common import Interior_t
    from proteus.interior_energetics.spider import ReadSPIDER

    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    _make_spider_json(str(data_dir / '0.json'), step=0, num_stag=10, num_basic=11)
    lookup = np.zeros((4, 3, 3))
    lookup[:, :, 0] = np.linspace(0, 135e9, 3)[None, :]
    lookup[:, :, 1] = np.linspace(2000, 3200, 4)[:, None]
    lookup[:, :, 2] = 4000.0
    dirs = {'output': str(tmp_path), 'output/data': str(data_dir)}

    def _read(surface_d_config, **kwargs):
        interior_o = Interior_t(11)
        interior_o.lookup_rho_melt = lookup
        config = MagicMock()
        config.planet.prevent_warming = False
        config.atmos_clim.surface_d = surface_d_config
        return ReadSPIDER(dirs, config, R_int=6.371e6, interior_o=interior_o, **kwargs)[1]

    passed = _read('saturation', surface_d=5.9)
    assert passed['boundary_layer_thickness'] == pytest.approx(5.9, rel=1e-12)
    fallback = _read(0.01)
    assert fallback['boundary_layer_thickness'] == pytest.approx(0.01, rel=1e-12)
    assert isinstance(passed['boundary_layer_thickness'], float)


@pytest.mark.unit
@pytest.mark.parametrize(
    'mixing_length, flag',
    [(None, '2'), ('constant', '2'), ('nearest', '1')],
    ids=['default', 'constant', 'nearest'],
)
def test_try_spider_passes_the_mixing_length(tmp_path, mixing_length, flag):
    """SPIDER gets -mixing_length 2 (0.25 of the mantle depth) for 'constant', the default,
    and 1 (the distance to the nearest boundary) for 'nearest'."""
    from proteus.config._interior import Interior, Spider
    from proteus.interior_energetics.spider import _try_spider

    dirs, config, hf_row, eos_base, mc_base, _ = _setup_spider_env(tmp_path)
    config.interior_energetics.mixing_length = (
        mixing_length or Interior(module='spider', spider=Spider()).mixing_length
    )
    with (
        patch('proteus.interior_energetics.spider.EOS_DYNAMIC_DIR', eos_base),
        patch('proteus.interior_energetics.spider.MELTING_CURVES_DIR', mc_base),
        patch('proteus.interior_energetics.spider.sp.run') as mock_run,
        patch(
            'proteus.interior_energetics.common.compute_initial_entropy',
            return_value=3000.0,
        ),
    ):
        mock_run.return_value = MagicMock(returncode=0)
        assert _try_spider(
            dirs,
            config,
            IC_INTERIOR=1,
            hf_all=None,
            hf_row=hf_row,
            step_sf=1.0,
            atol_sf=1.0,
        )
    call_args = mock_run.call_args[0][0]
    assert call_args[call_args.index('-mixing_length') + 1] == flag
