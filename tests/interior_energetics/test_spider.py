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
- _layer_viscosity(): Viscosity of each layer (between melt and solid, falls with melting)
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from proteus.config import read_config_object
from proteus.interior_energetics import spider
from proteus.interior_energetics.common import InitialConditionError
from proteus.interior_energetics.spider import (
    RADIUS0,
    _adams_williamson_pressures,
    _check_eos_table_range,
    _check_melting_interval,
    _coresize_from_mesh,
    _melting_interval_is_valid,
    _phase_boundary_states,
    _read_mesh_file,
    _rewrite_json_solution,
    _write_mesh_file,
    blend_mesh_files,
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


# Modification times [s] of the written tables, so that no file system clock merges 2 of them.
_TABLE_TIMES = itertools.count(1_000_000_000)


def _write_melting_tables(
    curve_dir,
    eos_dir,
    pressures=(0, 397, 398, 399),
    S_liquidus=(1959, 3235.99, 3236.04, 3236.04),
    S_solidus=(1192, 2004, 2005, 2006),
    T_liquidus=(1980, 9240, 9257, 9262),
    T_solidus=(1381, 8412, 8428, 8444),
    S_end=3236.04,
    scale=1.0,
):
    """Write melting curves in P [GPa] and S [J/(kg K)] and temperature tables in K.

    The defaults reduce Wolf_Bower+2018 to 4 pressures: the liquidus reaches ``S_end``,
    the last entropy of the melt table, at 398 GPa. The solid table ends 100 J/(kg K)
    lower. ``scale`` moves a factor of the entropy column into the header.
    """
    grid_P = np.arange(pressures[0], pressures[-1] + 1)
    for phase, boundary, entropy, temperature, end in (
        ('melt', 'liquidus', S_liquidus, T_liquidus, S_end),
        ('solid', 'solidus', S_solidus, T_solidus, S_end - 100),
    ):
        files = (
            Path(curve_dir) / f'{boundary}_P-S.dat',
            Path(eos_dir) / f'temperature_{phase}.dat',
        )
        np.savetxt(
            files[0],
            np.c_[pressures, np.divide(entropy, scale)],
            fmt='%.17g',
            header=f'5 {len(pressures)}\nP S\nSI\nscales\n1e9 {scale}',
        )
        # Linear dependence on entropy with slope 1 K per J/(kg K).
        offset = np.interp(grid_P, pressures, np.subtract(temperature, entropy))
        rows = [np.c_[grid_P, np.full(grid_P.size, s / scale), offset + s] for s in (0, end)]
        np.savetxt(
            files[1],
            np.vstack(rows),
            fmt='%.17g',
            header=f'5 {grid_P.size} 2\nP S T\nSI\nscales\n1e9 {scale} 1',
        )
        for file in files:
            os.utime(file, (next(_TABLE_TIMES),) * 2)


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
    _write_melting_tables(mc_dir, eos_dir)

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


def _external_mesh_step(tmp_path, **tables):
    """Write melting tables and return a function that requests a positive step on a mesh."""
    dirs, config, row, _, _, mesh = _setup_spider_env(tmp_path, with_mesh=True)
    _make_spider_json(Path(dirs['output/data']) / '0.json', num_stag=49, num_basic=50)
    dirs['spider_eos_dir'] = str(tmp_path)
    _write_melting_tables(tmp_path, tmp_path, **tables)
    for boundary in ('liquidus', 'solidus'):
        dirs[f'spider_{boundary}_ps'] = str(tmp_path / f'{boundary}_P-S.dat')
    radii = np.linspace(row['R_int'], 0.55 * row['R_int'], 50)

    def step(p_gpa):
        """Replace the mesh by one with 50 basic nodes at ``p_gpa``; return success and launches."""
        p = np.asarray(p_gpa) * 1e9
        centres = [(x[1:] + x[:-1]) / 2 for x in (radii, p)]
        _make_mesh_file(mesh, radii, centres[0], P_b=p, P_s=centres[1])
        with (
            patch.object(spider, 'next_step', return_value=1),
            patch.object(spider.sp, 'run') as run,
        ):
            run.return_value.returncode = 0
            try:
                spider._try_spider(dirs, config, 2, None, row, 1, 1, mesh_file=mesh)
            except InitialConditionError as error:
                return str(error), run.call_count
            return None, run.call_count

    return step


@pytest.mark.physics_invariant
@pytest.mark.parametrize('updated', [False, True], ids=['first-step', 'new-mesh'])
def test_spider_refuses_a_liquidus_at_the_table_end_at_the_last_basic_node(tmp_path, updated):
    """Stop before a positive step even when the curves are valid at all cell centres."""
    step = _external_mesh_step(tmp_path)
    if updated:
        assert step(np.linspace(0, 397, 50)) == (None, 1)
    error, launches = step(np.linspace(0, 398, 50))
    assert launches == 0
    for part in (
        f'melting curves in {tmp_path}',
        "melting_dir = 'Wolf_Bower+2018') at 398.00 GPa",
        'mantle base is at 398.00 GPa',
        'valid down to 397.99 GPa',
        'PALEOS',
    ):
        assert part in error, part


@pytest.mark.physics_invariant
def test_spider_refuses_curves_that_cross_only_at_a_cell_centre(tmp_path):
    """The curves cross between 1.83 and 2.17 GPa, and only one cell centre is there."""
    step = _external_mesh_step(
        tmp_path,
        pressures=(0, 1, 2, 3, 4),
        S_solidus=(2000,) * 5,
        S_liquidus=(2500,) * 5,
        T_solidus=(3000,) * 5,
        T_liquidus=(3500, 3500, 2900, 3500, 3500),
    )
    error, launches = step(np.r_[np.linspace(0, 1, 25), np.linspace(3, 4, 25)])
    assert launches == 0
    assert 'at 2.00 GPa' in error and 'mantle base is at 4.00 GPa' in error
    assert step(np.r_[np.linspace(0, 1, 25), np.linspace(3.5, 4, 25)]) == (None, 1)


def _step_internal_mesh(
    tmp_path, R_int, *, ic=2, const_properties=False, R_solvus=None, launch=None
):
    """Call RunSPIDER on the internal mesh and return the mock of the launch.

    ``launch`` is an exception that a launch of SPIDER raises.
    """
    dirs, config, row, eos_base, curves, _ = _setup_spider_env(tmp_path)
    config.interior_energetics.const_properties = const_properties
    row.update(R_int=R_int, gravity=20.0)
    if R_solvus:
        config.interior_struct.zalmoxis.global_miscibility = True
        row['R_solvus'] = R_solvus
    _make_spider_json(Path(dirs['output/data']) / '0.json')
    with (
        patch.object(spider, 'EOS_DYNAMIC_DIR', eos_base),
        patch.object(spider, 'MELTING_CURVES_DIR', curves),
        patch.object(spider, 'next_step', return_value=1),
        patch.object(spider, '_compute_spider_initial_entropy', return_value=3000.0),
        patch.object(spider.sp, 'run') as run,
    ):
        run.return_value.returncode = 0
        run.side_effect = launch
        interior = MagicMock(ic=ic)
        interior.tides = np.zeros(1)
        spider.RunSPIDER(dirs, config, None, row, interior)
    return run


@pytest.mark.physics_invariant
def test_internal_mesh_beyond_the_curve_stops_without_a_retry(tmp_path):
    """The base pressures are 377 GPa at 1.3 Earth radii and 413 GPa at 1.4."""
    (tmp_path / 'inside').mkdir()
    _step_internal_mesh(tmp_path / 'inside', 1.3 * 6.371e6).assert_called_once()
    (tmp_path / 'beyond').mkdir()
    launch = pytest.fail.Exception('SPIDER started beyond the melting curves')
    with pytest.raises(InitialConditionError, match='valid down to 397.99 GPa'):
        _step_internal_mesh(tmp_path / 'beyond', 1.4 * 6.371e6, launch=launch)


@pytest.mark.physics_invariant
def test_internal_mesh_spans_the_core_to_the_solvus(tmp_path):
    """The base pressure is the integral of rho g from the solvus down to the core."""
    R_int, R_solvus, rhos, beta = 2.4 * 6.371e6, 2.2 * 6.371e6, 4078.95095544, 1.1115348931e-07
    depth = np.linspace(0, R_solvus - 0.55 * R_int, 10001)
    gravity = 20 * (R_solvus / R_int) ** 2
    base = np.trapezoid(rhos * gravity * np.exp(beta * depth), depth) / 1e9
    with pytest.raises(InitialConditionError) as error:
        _step_internal_mesh(tmp_path, R_int, R_solvus=R_solvus)
    assert f'mantle base is at {base:.2f} GPa' in str(error.value)
    assert 'valid down to 397.99 GPa' in str(error.value)


@pytest.mark.parametrize(
    'options', [{'ic': 1}, {'const_properties': True}], ids=['trial-radius', 'constant']
)
def test_spider_starts_on_a_deep_mesh_that_the_check_skips(tmp_path, options):
    """A trial radius of the structure search and a constant-property run start SPIDER."""
    run = _step_internal_mesh(tmp_path, 1.6 * 6.371e6, **options)
    run.assert_called_once()
    assert ('-use_const_properties' in run.call_args[0][0]) == ('const_properties' in options)


@pytest.mark.physics_invariant
def test_adams_williamson_pressures_match_the_mesh_of_spider():
    """Compare with pressure_b and pressure_s that SPIDER c9a3fd43 wrote for 60 nodes."""
    P = _adams_williamson_pressures(6.371e6, 9.81, 0.35, 4078.95095544, 1.1115348931e-07, 60)
    basic, centres = P[::-2], P[-2::-2]
    assert (basic.size, centres.size) == (60, 59)
    # A grid uniform in radius gives 94.93 GPa at basic node 30.
    np.testing.assert_allclose(
        basic[[30, 59]] / 1e9, [105.2650981961717, 210.43567694720682], rtol=1e-6
    )
    np.testing.assert_allclose(
        centres[[0, 29, 58]] / 1e9,
        [1.664067075762247, 103.43421042010541, 208.7667871003023],
        rtol=1e-5,
    )
    assert abs(basic[0]) < 1.0
    assert np.all(np.diff(P) < 0)


def _valid(folder, P_gpa, **tables):
    """Write the tables and evaluate the interval between the melting curves."""
    _write_melting_tables(folder, folder, **tables)
    curves = [str(folder / f'{name}_P-S.dat') for name in ('liquidus', 'solidus')]
    return _melting_interval_is_valid(
        np.asarray(P_gpa, dtype=float) * 1e9, *curves, str(folder)
    )


@pytest.mark.physics_invariant
def test_melting_interval_needs_both_an_entropy_and_a_temperature_gap(tmp_path):
    """Each reversal fails alone; two together give a positive heat capacity and fail too."""
    flat = dict(pressures=(0, 1), S_solidus=(2000, 2000), T_solidus=(3000, 3000))
    for S, T, expected in (
        (2500, 3500, True),
        (2500, 3000, False),
        (2500, 2500, False),
        (1500, 3500, False),
        (1500, 2500, False),
    ):
        got = _valid(tmp_path, [0, 0.5, 1], S_liquidus=(S, S), T_liquidus=(T, T), **flat)
        assert got.tolist() == [expected] * 3, (S, T)
    # A solidus at or below 0 K fails although the heat capacity is positive.
    for T in (-100, 0):
        cold = dict(flat, S_solidus=(0, 0), T_solidus=(T, T))
        got = _valid(tmp_path, [0], S_liquidus=(2500, 2500), T_liquidus=(3000, 3000), **cold)
        assert not got[0], T
    # The surface is above the first pressure of a table that starts at 1 GPa.
    late = dict(flat, pressures=(1, 2), S_liquidus=(2500, 2500), T_liquidus=(3500, 3500))
    assert _valid(tmp_path, [0], **late)[0]


@pytest.mark.physics_invariant
def test_entropy_gap_must_exceed_eight_rounding_units(tmp_path):
    """Eight rounding units of the table end 3236.04 J/(kg K) are 12.6 binary spacings here."""
    base = 2048.0
    fixed = dict(pressures=(0, 1), S_solidus=(base, base), T_solidus=(3000, 3000))
    for spacings, expected in ((0, False), (1, False), (12, False), (13, True)):
        top = base + spacings * np.spacing(base)
        got = _valid(tmp_path, [0], S_liquidus=(top, top), T_liquidus=(3500, 3500), **fixed)
        assert got.tolist() == [expected], spacings
    # A gap of 0.5 J/(kg K) is far above the margin.
    assert _valid(tmp_path, [0], S_liquidus=(2048.5,) * 2, T_liquidus=(3500, 3500), **fixed)[0]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('S_end', [3236.0361307298285, 8605.95970093856])
def test_liquidus_must_stay_eight_rounding_units_below_the_table_end(tmp_path, S_end):
    """Use the last entropies of the Wolf & Bower melt table and of a PALEOS melt table."""
    fixed = dict(pressures=(0, 1), S_solidus=(2000, 2000), T_solidus=(3000, 3000))
    margin = 8 * np.finfo(float).eps * S_end
    for gap, expected in ((-1.0, False), (0.0, False), (0.9, False), (1.2, True)):
        S = S_end - gap * margin
        got = _valid(
            tmp_path, [0], S_liquidus=(S, S), T_liquidus=(9000, 9000), S_end=S_end, **fixed
        )
        assert got.tolist() == [expected], gap
    # The liquidus that the shorter table refuses is valid on a longer one.
    at_end = dict(S_liquidus=(S_end, S_end), T_liquidus=(9000, 9000), S_end=S_end + 10)
    assert _valid(tmp_path, [0], **at_end, **fixed)[0]


@pytest.mark.parametrize(
    'P_mesh, bad, safe',
    [
        ([0, 1, 4], '1.00', '0.83'),
        ([2, 4], '4.00', '0.83'),
        ([0, np.nan], 'nan', None),
        ([0, np.inf], 'inf', None),
        ([-np.inf, 0], '-inf', None),
    ],
    ids=['two-bad-nodes', 'dip-between-nodes', 'nan', 'infinite', 'minus-infinite'],
)
def test_error_names_the_first_pressure_that_fails(tmp_path, P_mesh, bad, safe):
    """The curves cross at 5/6 GPa, return at 2 GPa and cross again before 4 GPa."""
    _write_melting_tables(
        tmp_path,
        tmp_path,
        pressures=(0, 1, 2, 3, 4),
        S_solidus=(2000,) * 5,
        S_liquidus=(2500,) * 5,
        T_solidus=(3000,) * 5,
        T_liquidus=(3500, 2900, 3500, 3500, 2900),
    )
    tables = [str(tmp_path / f'{name}_P-S.dat') for name in ('liquidus', 'solidus')]
    with pytest.raises(InitialConditionError, match=f'at {bad} GPa: ') as error:
        _check_melting_interval(np.array(P_mesh) * 1e9, *tables, str(tmp_path), None)
    assert 'melting_dir' not in str(error.value)
    assert (f'valid down to {safe} GPa' in str(error.value)) == bool(safe)
    assert ('valid down to' in str(error.value)) == bool(safe)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('scale', [1.0, 4824266.84604467])
def test_melting_interval_finds_an_interior_reversal(tmp_path, scale):
    """Pressures around 2 GPa fail for either entropy scale, and so do NaN and infinity."""
    got = _valid(
        tmp_path,
        [0, 1, 2, 3, 4, np.nan, np.inf],
        pressures=(0, 1, 2, 3, 4),
        S_solidus=(2000,) * 5,
        S_liquidus=(2500,) * 5,
        T_solidus=(3000,) * 5,
        T_liquidus=(3500, 3500, 2900, 3500, 3500),
        scale=scale,
    )
    assert got[:5].tolist() == [True, True, False, True, True]
    assert not got[5:].any()
    curves = [str(tmp_path / f'{name}_P-S.dat') for name in ('liquidus', 'solidus')]
    (Sl, _, S_end), (Ss, _, _) = _phase_boundary_states(np.zeros(1), *curves, str(tmp_path))
    np.testing.assert_allclose([Sl[0], Ss[0], S_end], [2500, 2000, 3236.04], rtol=1e-12)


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


# Pa s, of a layer with melt fraction 0.5 at the default viscosity settings
_MUSH_VISCOSITY = 10.0 ** (22.0 - 20.0 * 0.5 * (1.0 + np.tanh((0.5 - 0.4) / 0.2)))


# Viscosity settings by default, with the names of the options of SPIDER
_VISCOSITY = {
    'melt_log10visc': 2.0,
    'solid_log10visc': 22.0,
    'phi_critical': 0.4,
    'phi_width': 0.2,
    'matprop_smooth_width': 0.01,
}


def _spider_config(
    prevent_warming=False, tides=None, const_log10visc=None, viscosity=_VISCOSITY
):
    """Stand-in config with the viscosity settings and a tides module. A value for
    ``const_log10visc`` selects constant properties."""
    config = MagicMock()
    config.planet.prevent_warming = prevent_warming
    config.orbit.module = tides
    ie = config.interior_energetics
    ie.const_properties = const_log10visc is not None
    ie.const_log10visc = const_log10visc
    ie.melt_log10visc = viscosity['melt_log10visc']
    ie.solid_log10visc = viscosity['solid_log10visc']
    ie.rfront_loc, ie.rfront_wid = viscosity['phi_critical'], viscosity['phi_width']
    ie.spider.matprop_smooth_width = viscosity['matprop_smooth_width']
    return config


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
            'visc_b': {'scaling': 1, 'units': 'Pa.s', 'values': [_MUSH_VISCOSITY] * n_b},
            'S_b': {'scaling': 1, 'units': 'J/(kg.K)', 'values': [2800.0] * n_b},
            'solidus_b': {'scaling': 1, 'units': 'J/(kg.K)', 'values': [2600.0] * n_b},
            'liquidus_b': {'scaling': 1, 'units': 'J/(kg.K)', 'values': [3000.0] * n_b},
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
def test_spider_retries_use_the_same_growth_limit(remaining, window, expected):
    """After three failures the growth limit still applies before the factor of 0.3 cubed."""
    from proteus.interior_energetics.spider import RunSPIDER
    from proteus.interior_energetics.timestep import next_step
    from tests.interior_energetics.test_timestep import (
        _make_config,
        _make_hf_all,
        _make_interior_o,
    )

    config = _make_config(hysteresis_iters=window)
    history = _make_hf_all()
    interior = _make_interior_o()
    interior.ic = 2
    interior.dt_hysteresis_remaining = remaining
    steps = []

    def attempt(dirs, cfg, ic, frame, row, scale, atol, *, mesh_file, interior_o):
        """Use the adaptive controller on each attempt and accept the fourth."""
        steps.append(next_step(cfg, dirs, row, frame, scale, interior_o=interior_o))
        return len(steps) == 4

    with patch('proteus.interior_energetics.spider._try_spider', side_effect=attempt):
        RunSPIDER({}, config, history, history.iloc[-1].to_dict(), interior)
    assert steps == pytest.approx([expected / 0.3**i for i in (3, 2, 1, 0)], rel=1e-14)
    assert interior.dt_hysteresis_remaining == remaining
    assert interior.dt_hysteresis_next == max(0, remaining - 1)


@pytest.mark.unit
def test_run_spider_success_first_attempt():
    """RunSPIDER returns True when _try_spider succeeds on first attempt."""
    from proteus.interior_energetics.spider import RunSPIDER

    interior_o = MagicMock()
    interior_o.ic = 1
    interior_o.tides = np.zeros(10)

    config = MagicMock()
    config.interior_energetics.heat_tidal = False

    with patch('proteus.interior_energetics.spider._try_spider', return_value=True) as mock_try:
        result = RunSPIDER(
            dirs={'output': '/tmp', 'output/data': '/tmp/data', 'spider': '/tmp'},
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
def test_run_spider_retry_then_success():
    """RunSPIDER retries with relaxed tolerances after first failure."""
    from proteus.interior_energetics.spider import RunSPIDER

    interior_o = MagicMock()
    interior_o.ic = 2
    interior_o.tides = np.zeros(10)

    config = MagicMock()
    config.interior_energetics.heat_tidal = False

    # Fail first attempt, succeed second
    with patch(
        'proteus.interior_energetics.spider._try_spider', side_effect=[False, True]
    ) as mock_try:
        result = RunSPIDER(
            dirs={'output': '/tmp', 'output/data': '/tmp/data', 'spider': '/tmp'},
            config=config,
            hf_all=None,
            hf_row={'F_atm': 100.0, 'T_eqm': 255.0},
            interior_o=interior_o,
        )

    assert result is True
    assert mock_try.call_count == 2


@pytest.mark.unit
def test_run_spider_all_attempts_fail():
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
            dirs={'output': '/tmp', 'output/data': '/tmp/data', 'spider': '/tmp'},
            config=config,
            hf_all=None,
            hf_row={'F_atm': 100.0, 'T_eqm': 255.0},
            interior_o=interior_o,
        )
    # Discrimination: the retry loop must exhaust all attempts before
    # raising (not bail out on the first False). A regression that
    # raised on the first failure would leave call_count == 1; the
    # retry contract requires at least two attempts.
    assert mock_try.call_count >= 2
    # The status file update must fire on the failure path so the
    # operator sees the SPIDER failure recorded. A regression that
    # raised without recording status would skip this call.
    assert mock_status.called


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

    config = _spider_config()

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
    config = _spider_config()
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

    config = _spider_config()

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

    config = _spider_config()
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

    config = _spider_config()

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

    config = _spider_config(prevent_warming=True)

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

    config = _spider_config()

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
# viscosity of the layers
# ============================================================================


def _read_layers(tmp_path, fields, tides='obliqua', drop=(), **config_kwargs):
    """Interior state that ReadSPIDER fills from a snapshot with the given arrays, without
    the arrays in ``drop``."""
    from proteus.interior_energetics.common import Interior_t
    from proteus.interior_energetics.spider import ReadSPIDER

    n_s = len(fields['phi_s'])
    path = tmp_path / 'data' / '0.json'
    path.parent.mkdir(exist_ok=True)
    _make_spider_json(str(path), num_stag=n_s, num_basic=n_s + 1)
    doc = json.loads(path.read_text())
    for key, values in fields.items():
        doc['data'][key]['values'] = values
    for key in drop:
        del doc['data'][key]
    path.write_text(json.dumps(doc))
    interior_o = Interior_t(n_s + 1)
    P, S = np.meshgrid(np.linspace(0, 150e9, 3), np.linspace(0, 6000, 4))
    interior_o.lookup_rho_melt = np.stack([P, S, np.full_like(P, 4000.0)], axis=-1)
    dirs = {'output': str(tmp_path), 'output/data': str(path.parent)}
    config = _spider_config(tides=tides, **config_kwargs)
    ReadSPIDER(dirs, config, R_int=6.371e6, interior_o=interior_o)
    return interior_o


@pytest.mark.physics_invariant
@pytest.mark.parametrize('tides', ['obliqua', 'lovepy'])
def test_frozen_layer_on_a_molten_core_boundary_keeps_the_solid_viscosity(tmp_path, tides):
    """A layer without melt has the viscosity of the solid, also when its lower edge is
    liquid because the core below is hot. The layer at the surface stays liquid."""
    fields = {  # the solidus is at 2600 and the liquidus at 3000 J/kg/K
        'phi_s': [1.0, 0.0, 0.0],
        'S_s': [3400.0, 2400.0, 2400.0],
        'S_b': [3400.0, 3400.0, 2400.0, 3400.0],
        'visc_b': [1e2, 1e2, 1e22, 1e2],
    }
    interior_o = _read_layers(tmp_path, fields, tides)
    np.testing.assert_allclose(interior_o.visc, [1e2, 1e22, 1e22], rtol=1e-6)
    assert interior_o.visc.shape == interior_o.phi.shape
    assert fields['visc_b'][-1] < 1e-19 * interior_o.visc[-1]  # the edge is out by 20 decades


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'phi, entropy, log10_visc',
    [
        (1.0, 3000.0, 3.192029),  # at the liquidus: half blend, half melt
        (1.0, 3004.0, 2.284187),  # 1 smoothing width above: 11.92 % blend
        (0.0, 2600.0, 21.906840),  # at the solidus: half blend, half solid
        (0.0, 2596.0, 21.977790),  # 1 smoothing width below
        (0.005, 2640.0, 21.859217),  # 0.5 % melt in SPIDER, 10 % by entropy: 73.11 % blend
        (1.0, 2992.0, 3.192029),  # molten in SPIDER, below the interpolated liquidus
        (0.0, 2608.0, 21.906840),  # frozen in SPIDER, above the interpolated solidus
    ],
)
def test_layer_next_to_a_pure_phase_is_smoothed(tmp_path, phi, entropy, log10_visc):
    """SPIDER smooths the step from the blend to the pure phase also in layers that are just
    frozen or just molten. The values follow by hand from 1 / (1 + exp(-2 z)) for each step,
    with a blend of 10^4.384058 at the liquidus, 10^21.813681 at the solidus and 10^21.807426
    Pa s at 0.5 % melt. The melt fraction of SPIDER decides if a layer is in the mush, also
    when the interpolated curves say otherwise, and in the mush it replaces the entropy."""
    viscosity = _VISCOSITY | {'phi_critical': 0.7, 'phi_width': 0.3}
    fields = {'phi_s': [phi] * 3, 'S_s': [entropy] * 3}
    layers = _read_layers(tmp_path, fields, tides=None, viscosity=viscosity).visc
    np.testing.assert_allclose(np.log10(layers), log10_visc, atol=2e-6)
    assert abs(log10_visc - (2.0 if phi > 0.5 else 22.0)) > 0.02  # not the pure phase


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_layer_viscosity_matches_the_layer_value_of_spider(tmp_path, validation_plot):
    """Compare with ``visc_s``, which SPIDER c9a3fd43 wrote as an additional output, at 60,
    20 and 7 percent melt of the Earth-Moon run. The 60 percent state also has a repeat with
    other viscosities and another transition."""
    path = Path(__file__).parents[1] / 'data/spider_layer_viscosity/states.json'
    states = [v for v in json.loads(path.read_text()).values() if isinstance(v, dict)]
    assert len(states) == 4
    profiles = []
    for state in states:
        fields = {k: v for k, v in state.items() if isinstance(v, list) and k != 'visc_s'}
        # Without tides no check at the edges can stop the read before the comparison.
        visc = _read_layers(tmp_path, fields, None, viscosity=state['settings']).visc
        layer = np.log10(visc)
        reference = np.log10(state['visc_s'])
        np.testing.assert_allclose(layer, reference, atol=2e-3)
        with_tides = _read_layers(tmp_path, fields, viscosity=state['settings']).visc
        np.testing.assert_array_equal(with_tides, visc)
        # The lower edge of the bottom layer is liquid at the temperature of the core.
        assert reference[-1] - np.log10(state['visc_b'][-1]) > 17.0
        profiles.append((state, layer, reference))

    def figure():
        """Viscosity against pressure, one panel for each of the first two states."""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(6, 3.8), sharey=True, layout='constrained')
        for ax, (state, layer, reference) in zip(axes, profiles[:2], strict=True):
            p_s, p_b = (np.asarray(state[k]) / 1e9 for k in ('pressure_s', 'pressure_b'))
            ax.plot(layer, p_s, label='PROTEUS, layer')
            # Every fourth node, counted from the core, keeps the file small.
            ax.plot(reference[::-4], p_s[::-4], 'o', mfc='none', label='SPIDER, layer')
            ax.plot(np.log10(state['visc_b'])[::-4], p_b[::-4], 'x', label='SPIDER, edge')
            ax.set_title(f'{100 * state["phi_global"]:.0f} % melt')
            ax.set_xlim(0, 24)
            ax.set_xticks([0, 10, 20])
        axes[0].invert_yaxis()
        axes[0].set_ylabel('Pressure [GPa]')
        fig.supxlabel(r'log$_{10}$ viscosity [Pa s]', fontsize=axes[0].yaxis.label.get_size())
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside upper center', ncol=3)
        return fig

    validation_plot(figure, 'spider_layer_viscosity')


@pytest.mark.physics_invariant
@pytest.mark.parametrize('edge', [0, 1, 3])
@pytest.mark.parametrize('tides', ['obliqua', 'lovepy'])
def test_another_viscosity_law_in_spider_stops_a_run_with_tides(tmp_path, tides, edge):
    """The law must give the viscosity that SPIDER writes to 0.001 decades at every edge. A
    larger difference or a missing value stops a run whose tides read the layers."""
    fields = {'phi_s': [0.5] * 3, 'visc_b': [_MUSH_VISCOSITY] * 4}
    fields['visc_b'][edge] = 10**0.0009 * _MUSH_VISCOSITY
    visc = _read_layers(tmp_path, fields, tides).visc
    np.testing.assert_allclose(visc, _MUSH_VISCOSITY, rtol=1e-12)
    for other in (10**0.0011 * _MUSH_VISCOSITY, np.nan):
        fields['visc_b'][edge] = other
        with pytest.raises(ValueError, match='out by (0.0011|nan) decades'):
            _read_layers(tmp_path, fields, tides)
        assert (tmp_path / 'status').read_text().startswith('21')


@pytest.mark.physics_invariant
def test_run_without_tides_does_not_read_the_edges(tmp_path):
    """Only the tides use the check at the edges, so other runs need no value there."""
    fields = {'phi_s': [0.0, 0.5, 0.0], 'S_s': [2400.0, 2800.0, 2400.0]}
    visc = _read_layers(tmp_path, fields, tides=None, drop=('S_b', 'phi_b', 'visc_b')).visc
    np.testing.assert_allclose(visc, [1e22, _MUSH_VISCOSITY, 1e22], rtol=1e-6)
    np.testing.assert_array_equal(visc, _read_layers(tmp_path, fields, 'obliqua').visc)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('missing', [[0], [1], [2], [0, 2]])
def test_layer_without_a_finite_viscosity_stops_a_run_with_tides(tmp_path, missing):
    """The tides get no profile with a missing value: a layer without entropy stops the run
    with the status of an interior error."""
    entropy = np.full(3, 2400.0)
    entropy[missing] = np.nan
    with pytest.raises(ValueError, match=f'gives {len(missing)} layers no finite'):
        _read_layers(tmp_path, {'phi_s': [0.0] * 3, 'S_s': list(entropy)})
    assert (tmp_path / 'status').read_text().startswith('21')


@pytest.mark.physics_invariant
@pytest.mark.parametrize('log10_visc', [2.0, 18.5])
@pytest.mark.parametrize('tides', ['obliqua', None])
@pytest.mark.parametrize('drop', [(), ('solidus_b', 'liquidus_b', 'visc_b')])
def test_constant_properties_give_every_layer_the_configured_viscosity(
    tmp_path, tides, log10_visc, drop
):
    """A mantle with constant properties needs no melting curves, uses none that the
    snapshot has, and has one viscosity."""
    fields = {'phi_s': [1.0, 0.5, 0.0]}
    interior_o = _read_layers(tmp_path, fields, tides, drop, const_log10visc=log10_visc)
    np.testing.assert_allclose(interior_o.visc, 10.0**log10_visc, rtol=1e-12)
    assert interior_o.visc.shape == (3,)


@pytest.mark.physics_invariant
def test_layer_viscosity_falls_with_entropy_between_solid_and_melt():
    """For any entropy, melting range and transition the viscosity stays between melt and
    solid, falls as the layer melts, and is the pure value away from the melting range."""
    pytest.importorskip('hypothesis')
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from proteus.interior_energetics.spider import _layer_viscosity

    near_solidus, near_liquidus = st.floats(-0.05, 0.05), st.floats(0.95, 1.05)

    @settings(derandomize=True, max_examples=200, deadline=None)
    @given(
        x=st.lists(
            near_solidus | near_liquidus | st.floats(-1.0, 2.0), min_size=2, max_size=20
        ),
        solidus=st.floats(1000.0, 3000.0),
        gap=st.floats(100.0, 2000.0),
        centre=st.floats(0.2, 0.8),
        width=st.floats(0.02, 0.4),
        curve=st.floats(-0.03, 0.03),
    )
    def check(x, solidus, gap, centre, width, curve):
        """Read the layers from a stand-in snapshot. ``curve`` is the difference in melt
        fraction between the solidus of SPIDER at the layer and the mean of its edges."""
        x = np.sort(x)
        n = len(x)
        data = {
            'solidus_b': np.full(n + 1, solidus),
            'liquidus_b': np.full(n + 1, solidus + gap),
            'pressure_b': np.linspace(0.0, 135e9, n + 1),
            'pressure_s': np.linspace(1e9, 134e9, n),
            'S_s': solidus + x * gap,
            'S_b': np.full(n + 1, solidus),
            'phi_s': np.clip(x + curve, 0.0, 1.0),
        }
        json_file = MagicMock()
        json_file.get_dict_values = lambda keys: data[keys[1]]
        config = _spider_config()
        ie = config.interior_energetics
        ie.rfront_loc, ie.rfront_wid = centre, width
        log_visc = np.log10(_layer_viscosity({}, config, json_file))
        assert np.all((log_visc > 2.0 - 1e-9) & (log_visc < 22.0 + 1e-9))
        assert np.all(np.diff(log_visc) < 1e-9)
        np.testing.assert_allclose(log_visc[x < -0.1], 22.0, atol=1e-6)
        np.testing.assert_allclose(log_visc[x > 1.1], 2.0, atol=1e-6)

    check()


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
        config = _spider_config()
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
