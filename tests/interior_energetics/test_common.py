"""
Unit tests for proteus.interior_energetics.common module: Interior_t lookup table loading.

Tests the _load_ps_table() method which loads SPIDER's P-S lookup tables
(density_melt, heat_capacity_solid, heat_capacity_melt) with FWL_DATA
fallback logic, and verifies the loaders are wired by ``Interior_t.__init__``.

Testing standards and documentation:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
- docs/Explanations/test_framework.md: Test tiers, physics invariants, and quality rules

Functions tested:
- Interior_t._load_ps_table(): Load arbitrary P-S table with path fallback
- Interior_t.__init__(): Wires lookup_rho_melt + lookup_cp_solid + lookup_cp_melt
- get_C_planet(): Planet's principal moment of inertia from the interior
  density/radius profile, pinned against the uniform-density-sphere analytic
  value and the SPIDER surface-first array-reversal contract.
- melt_fraction_linear(): Linear-in-temperature melt fraction, clipped to [0, 1]
- solidification_radius(): Position of the crystallisation front
- d_solidification_radius_dT(): Front migration rate with temperature
- Interior_t.write_tides(), resume_tides(): Tidal heating over a stop of the run
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from proteus.interior_energetics.common import (
    Interior_t,
    d_solidification_radius_dT,
    melt_fraction_linear,
    solidification_radius,
)

pytest.importorskip('hypothesis')
from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

# Each test patches FWL_DATA and the import-time constant proteus.utils.data.FWL_DATA_DIR,
# so no table read falls through to the real multi-gigabyte EOS data.
pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _make_ps_table_file(filepath, nP=3, nS=4, val_scale=3000.0):
    """Create a minimal SPIDER-format P-S table file for testing.

    Format: 5-line header with dimensions and scale factors,
    followed by nS*nP lines of (P_nondim, S_nondim, value_nondim).
    """
    head = 5
    P_scale = 1e9
    S_scale = 2600.0
    with open(filepath, 'w') as f:
        f.write(f'# {head} {nP} {nS}\n')
        f.write('# units: Pa J/(kg K) value\n')
        f.write('# SPIDER P-S table\n')
        f.write('# test data\n')
        f.write(f'# {P_scale} {S_scale} {val_scale}\n')
        for j in range(nS):
            for i in range(nP):
                P_nd = float(i) / max(nP - 1, 1)
                S_nd = float(j) / max(nS - 1, 1)
                # Asymmetric formula so off-by-one in (i, j) ordering
                # produces a different value at every node.
                val_nd = 1.0 + 0.1 * P_nd + 0.05 * S_nd + 0.013 * P_nd * S_nd
                f.write(f'{P_nd} {S_nd} {val_nd}\n')


def test_load_ps_table_local_path(tmp_path):
    """Loads density_melt.dat from local SPIDER lookup_data path."""
    spider_dir = str(tmp_path / 'spider')
    eos_subdir = os.path.join(spider_dir, 'lookup_data', '1TPa-dK09-elec-free')
    os.makedirs(eos_subdir)
    _make_ps_table_file(os.path.join(eos_subdir, 'density_melt.dat'), nP=3, nS=4)

    interior_o = Interior_t(50)
    with pytest.MonkeyPatch.context() as mp:
        # Patch BOTH the env var (so the inline ``os.environ.get`` in
        # _load_ps_table cannot resolve to a real FWL_DATA path) AND
        # the module-level FWL_DATA_DIR constant in proteus.utils.data
        # (frozen at import time; not reached by setenv on hosted CI
        # images where FWL_DATA was already populated at process start).
        mp.setenv('FWL_DATA', str(tmp_path / 'nonexistent'))
        mp.setattr('proteus.utils.data.FWL_DATA_DIR', tmp_path / 'nonexistent', raising=False)
        table = interior_o._load_ps_table(
            spider_dir, 'WolfBower2018_MgSiO3', 'density_melt.dat'
        )

    assert table is not None
    assert table.shape == (4, 3, 3)
    # No NaNs introduced by reshaping or scaling
    assert not np.any(np.isnan(table))


def test_load_ps_table_fwl_data_path(tmp_path):
    """FWL_DATA path takes precedence over local path when both exist."""
    fwl_data = str(tmp_path / 'fwl_data')
    eos_path = os.path.join(
        fwl_data,
        'interior_lookup_tables',
        'EOS',
        'dynamic',
        'WolfBower2018_MgSiO3',
        'P-S',
    )
    os.makedirs(eos_path)
    _make_ps_table_file(
        os.path.join(eos_path, 'heat_capacity_melt.dat'),
        nP=5,
        nS=6,
        val_scale=4805046.0,
    )

    # Also create a local copy with a DIFFERENT shape so we can verify
    # which path actually got loaded.
    spider_dir = str(tmp_path / 'spider')
    eos_subdir = os.path.join(spider_dir, 'lookup_data', '1TPa-dK09-elec-free')
    os.makedirs(eos_subdir)
    _make_ps_table_file(os.path.join(eos_subdir, 'heat_capacity_melt.dat'), nP=2, nS=2)

    interior_o = Interior_t(50)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv('FWL_DATA', fwl_data)
        # Mirror the env-var into the module-level constant so any
        # downstream consumer sees the same tmp_path-bound location.
        mp.setattr('proteus.utils.data.FWL_DATA_DIR', Path(fwl_data), raising=False)
        table = interior_o._load_ps_table(
            spider_dir, 'WolfBower2018_MgSiO3', 'heat_capacity_melt.dat'
        )

    assert table is not None
    # Shape from FWL_DATA file (6 nS x 5 nP), not local (2 x 2)
    assert table.shape == (6, 5, 3)


def test_load_ps_table_both_missing(tmp_path):
    """Missing P-S file from both paths returns None (no exception)."""
    interior_o = Interior_t(50)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv('FWL_DATA', str(tmp_path / 'nonexistent'))
        mp.setattr('proteus.utils.data.FWL_DATA_DIR', tmp_path / 'nonexistent', raising=False)
        mp.setattr('proteus.interior_energetics.common.find_lookup_table_dir', lambda: None)
        result = interior_o._load_ps_table(
            str(tmp_path / 'also_nonexistent'),
            'SomeEOS',
            'density_melt.dat',
        )
    assert result is None  # all three sources are missing: None, no exception
    assert not (tmp_path / 'also_nonexistent').exists()


def test_load_ps_table_scaling(tmp_path):
    """Loaded data is scaled by the header scale factors."""
    spider_dir = str(tmp_path / 'spider')
    eos_subdir = os.path.join(spider_dir, 'lookup_data', '1TPa-dK09-elec-free')
    os.makedirs(eos_subdir)
    filepath = os.path.join(eos_subdir, 'density_melt.dat')

    nP, nS = 2, 2
    P_scale, S_scale, val_scale = 1e9, 2600.0, 3000.0
    with open(filepath, 'w') as f:
        f.write(f'# 5 {nP} {nS}\n')
        f.write('# units\n')
        f.write('# info\n')
        f.write('# info\n')
        f.write(f'# {P_scale} {S_scale} {val_scale}\n')
        # Asymmetric values: each node has a unique magnitude.
        f.write('0.1 0.2 0.5\n')
        f.write('0.3 0.2 0.6\n')
        f.write('0.1 0.8 0.7\n')
        f.write('0.3 0.8 0.9\n')

    interior_o = Interior_t(50)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv('FWL_DATA', str(tmp_path / 'nonexistent'))
        mp.setattr('proteus.utils.data.FWL_DATA_DIR', tmp_path / 'nonexistent', raising=False)
        table = interior_o._load_ps_table(
            spider_dir, 'WolfBower2018_MgSiO3', 'density_melt.dat'
        )

    # First entry: P=0.1*1e9, S=0.2*2600, value=0.5*3000
    np.testing.assert_allclose(table[0, 0, 0], 0.1 * P_scale, rtol=1e-10)
    np.testing.assert_allclose(table[0, 0, 1], 0.2 * S_scale, rtol=1e-10)
    np.testing.assert_allclose(table[0, 0, 2], 0.5 * val_scale, rtol=1e-10)
    # Last entry differs from first along both axes; guards against
    # transposition / reshape ordering bugs.
    np.testing.assert_allclose(table[1, 1, 0], 0.3 * P_scale, rtol=1e-10)
    np.testing.assert_allclose(table[1, 1, 1], 0.8 * S_scale, rtol=1e-10)
    np.testing.assert_allclose(table[1, 1, 2], 0.9 * val_scale, rtol=1e-10)


def _load_local_table(tmp_path, filename='density_melt.dat'):
    """Load ``filename`` from a tmp SPIDER lookup_data dir with no FWL_DATA fallback."""
    interior_o = Interior_t(50)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv('FWL_DATA', str(tmp_path / 'nonexistent'))
        mp.setattr('proteus.utils.data.FWL_DATA_DIR', tmp_path / 'nonexistent', raising=False)
        mp.setattr('proteus.interior_energetics.common.find_lookup_table_dir', lambda: None)
        return interior_o._load_ps_table(
            str(tmp_path / 'spider'), 'WolfBower2018_MgSiO3', filename
        )


@pytest.mark.physics_invariant
def test_load_ps_table_non_square_grid_matches_every_scaled_node(tmp_path):
    """A 4 S x 3 P table loads as (nS, nP, 3) with every node scaled by its header factor.

    The grid is not square, so a reshape to (nP, nS) or a transposed read puts the
    wrong P and S at the off-diagonal nodes. P rises along axis 1 and is constant
    along axis 0; S rises along axis 0.
    """
    eos_subdir = tmp_path / 'spider' / 'lookup_data' / '1TPa-dK09-elec-free'
    eos_subdir.mkdir(parents=True)
    nP, nS, P_scale, S_scale, val_scale = 3, 4, 1e9, 2600.0, 3000.0
    _make_ps_table_file(eos_subdir / 'density_melt.dat', nP=nP, nS=nS, val_scale=val_scale)

    table = _load_local_table(tmp_path)

    P_nd = np.linspace(0.0, 1.0, nP)[np.newaxis, :] * np.ones((nS, 1))
    S_nd = np.linspace(0.0, 1.0, nS)[:, np.newaxis] * np.ones((1, nP))
    val_nd = 1.0 + 0.1 * P_nd + 0.05 * S_nd + 0.013 * P_nd * S_nd
    expected = np.stack([P_nd * P_scale, S_nd * S_scale, val_nd * val_scale], axis=-1)
    assert table.shape == (nS, nP, 3)
    np.testing.assert_allclose(table, expected, rtol=1e-12, atol=0.0)
    assert np.all(np.diff(table[:, :, 0], axis=1) > 0.0)
    np.testing.assert_array_equal(table[:, :, 0], np.broadcast_to(table[0, :, 0], (nS, nP)))
    assert np.all(np.diff(table[:, :, 1], axis=0) > 0.0)


def test_load_ps_table_unparsable_token_raises(tmp_path):
    """A token that does not parse as a number (Fortran ``1.0D0``) raises ValueError."""
    eos_subdir = tmp_path / 'spider' / 'lookup_data' / '1TPa-dK09-elec-free'
    eos_subdir.mkdir(parents=True)
    table_text = (
        '# 5 2 1\n# units\n# info\n# info\n# 1e9 2600.0 3000.0\n0.0 0.0 1.0\n1.0 0.0 {}\n'
    )
    (eos_subdir / 'density_melt.dat').write_text(table_text.format('1.0D0'))

    with pytest.raises(ValueError, match=r"'1\.0D0'"):
        _load_local_table(tmp_path)

    # Control: the same table with an E exponent loads, so the token alone raised
    (eos_subdir / 'density_melt.dat').write_text(table_text.format('1.0E0'))
    assert _load_local_table(tmp_path)[0, 1, 2] == pytest.approx(3000.0, rel=1e-12)


def test_interior_t_init_loads_all_three_tables(tmp_path):
    """Interior_t.__init__ wires rho_melt + cp_solid + cp_melt loaders.

    The E_th calculation in spider.py depends on all three tables
    being loaded by ``Interior_t.__init__`` when ``spider_dir`` is
    provided. A regression here would silently re-introduce the
    Cp=1200 fallback that the 2026-04-09 parity work fixed.
    """
    spider_dir = str(tmp_path / 'spider')
    eos_subdir = os.path.join(spider_dir, 'lookup_data', '1TPa-dK09-elec-free')
    os.makedirs(eos_subdir)
    _make_ps_table_file(os.path.join(eos_subdir, 'density_melt.dat'), nP=3, nS=4)
    _make_ps_table_file(
        os.path.join(eos_subdir, 'heat_capacity_solid.dat'),
        nP=3,
        nS=4,
        val_scale=4805046.0,
    )
    _make_ps_table_file(
        os.path.join(eos_subdir, 'heat_capacity_melt.dat'),
        nP=3,
        nS=4,
        val_scale=4805046.0,
    )

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv('FWL_DATA', str(tmp_path / 'nonexistent'))
        mp.setattr('proteus.utils.data.FWL_DATA_DIR', tmp_path / 'nonexistent', raising=False)
        interior_o = Interior_t(50, spider_dir=spider_dir, eos_dir='WolfBower2018_MgSiO3')

    assert interior_o.lookup_rho_melt is not None
    assert interior_o.lookup_cp_solid is not None
    assert interior_o.lookup_cp_melt is not None
    assert interior_o.lookup_rho_melt.shape == (4, 3, 3)
    # Cp tables should be on the same grid as rho_melt
    assert interior_o.lookup_cp_solid.shape == interior_o.lookup_rho_melt.shape
    assert interior_o.lookup_cp_melt.shape == interior_o.lookup_rho_melt.shape


def test_interior_t_init_no_spider_dir_leaves_lookups_none():
    """Without spider_dir, all lookup tables stay None (Aragog path)."""
    interior_o = Interior_t(50)
    assert interior_o.lookup_rho_melt is None
    assert interior_o.lookup_cp_solid is None
    assert interior_o.lookup_cp_melt is None


def test_interior_t_init_partial_table_set(tmp_path):
    """Missing only the Cp tables: rho_melt loads, Cp_* stay None.

    Verifies that an incomplete EOS directory does not abort
    construction. The wrapper falls back to the Cp=1200 default in
    that case (with a warning).
    """
    spider_dir = str(tmp_path / 'spider')
    eos_subdir = os.path.join(spider_dir, 'lookup_data', '1TPa-dK09-elec-free')
    os.makedirs(eos_subdir)
    _make_ps_table_file(os.path.join(eos_subdir, 'density_melt.dat'), nP=3, nS=4)

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv('FWL_DATA', str(tmp_path / 'nonexistent'))
        mp.setattr('proteus.utils.data.FWL_DATA_DIR', tmp_path / 'nonexistent', raising=False)
        interior_o = Interior_t(50, spider_dir=spider_dir, eos_dir='WolfBower2018_MgSiO3')

    assert interior_o.lookup_rho_melt is not None
    assert interior_o.lookup_cp_solid is None
    assert interior_o.lookup_cp_melt is None


def test_load_ps_table_invalid_filename(tmp_path):
    """Reading a nonexistent filename returns None, not raises."""
    spider_dir = str(tmp_path / 'spider')
    eos_subdir = os.path.join(spider_dir, 'lookup_data', '1TPa-dK09-elec-free')
    os.makedirs(eos_subdir)
    interior_o = Interior_t(50)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv('FWL_DATA', str(tmp_path / 'nonexistent'))
        mp.setattr('proteus.utils.data.FWL_DATA_DIR', tmp_path / 'nonexistent', raising=False)
        result = interior_o._load_ps_table(
            spider_dir, 'WolfBower2018_MgSiO3', 'this_file_does_not_exist.dat'
        )
    assert result is None  # missing-filename branch must yield None silently
    # Discriminating check: the EOS subdirectory exists but the requested
    # filename is genuinely absent, so the silent pass came from the
    # filename-not-found branch (not a missing-directory short-circuit).
    assert os.path.isdir(eos_subdir)
    assert not os.path.exists(os.path.join(eos_subdir, 'this_file_does_not_exist.dat'))


@pytest.mark.physics_invariant
def test_new_interior_has_no_hysteresis_limit():
    """A fresh interior starts with zero accepted and proposed hysteresis counts."""
    interior = Interior_t(nlev_b=3)
    assert interior.dt_hysteresis_remaining == 0
    assert interior.dt_hysteresis_next == 0


def test_interior_t_stale_struct_steps_init():
    """Interior_t initialises ``_stale_struct_steps`` to 0.

    The counter tracks consecutive Aragog steps integrated on a stale
    Zalmoxis structure, surfacing the silent-stale-mesh failure mode.

    Anti-happy-path: verifies the counter is mutable (not a property)
    and an integer, guarding against the two most plausible typo
    bugs (cached_property, wrong type).
    """
    interior_o = Interior_t(50)
    assert hasattr(interior_o, '_stale_struct_steps'), (
        'Interior_t must expose _stale_struct_steps for stale-mesh tracking'
    )
    assert interior_o._stale_struct_steps == 0
    assert isinstance(interior_o._stale_struct_steps, int)

    # Mutability: increment / reset cycle (the actual contract of the
    # counter).
    interior_o._stale_struct_steps += 1
    assert interior_o._stale_struct_steps == 1
    interior_o._stale_struct_steps = 0
    assert interior_o._stale_struct_steps == 0

    # Counter init is independent of mesh size (different nlev_b).
    interior_o_small = Interior_t(20)
    interior_o_large = Interior_t(200)
    assert interior_o_small._stale_struct_steps == 0
    assert interior_o_large._stale_struct_steps == 0


# ============================================================================
# get_file_tides / Interior_t.write_tides / Interior_t.resume_tides
# ============================================================================


def test_get_file_tides_returns_expected_subpath(tmp_path):
    """get_file_tides composes ``outdir/data/tides_recent.dat``."""
    from proteus.interior_energetics.common import get_file_tides

    out = get_file_tides(str(tmp_path))
    # Edge case: trailing slash on the outdir must still produce a
    # single-separator join.
    out_slash = get_file_tides(str(tmp_path) + os.sep)
    assert out.endswith(os.path.join('data', 'tides_recent.dat'))
    assert out_slash.endswith(os.path.join('data', 'tides_recent.dat'))
    # The composed path must be inside outdir, not an absolute escape.
    assert str(tmp_path) in out


LAYER = st.tuples(
    st.floats(0, 1), st.floats(0, 1e-3), st.floats(0, 1e25)
)  # melt fraction, tidal heating [W/kg], mass [kg]


@pytest.mark.physics_invariant
def test_write_tides_then_resume_keeps_each_bit(tmp_path):
    """A restart heats the mantle with the numbers of the run that stopped, so the power of
    the tide, the sum of heating times mass, is the same number too."""
    (tmp_path / 'data').mkdir()

    @settings(max_examples=60, deadline=None)
    @given(layers=st.lists(LAYER, min_size=1, max_size=6))
    @example(layers=[(1 / 3, 1.2345678901234567e-7, 1e24 / 3)])
    def check(layers):
        run, restarted = (Interior_t(len(layers) + 1) for _ in range(2))
        run.phi, run.tides, run.mass = np.array(layers).T
        run.write_tides(str(tmp_path))
        # SPIDER takes the number of layers from line 1 and skips 2 more lines
        lines = (tmp_path / 'data' / 'tides_recent.dat').read_text().splitlines()
        assert lines[0] == f'# 3 {len(layers)}'
        assert [line[0] == '#' for line in lines] == [True] * 3 + [False] * len(layers)
        restarted.resume_tides(str(tmp_path))
        for key in ('phi', 'tides', 'mass'):
            assert getattr(restarted, key).tobytes() == getattr(run, key).tobytes(), key

    check()


@pytest.mark.physics_invariant
@pytest.mark.parametrize('layer', [-1e-12, -np.inf, np.nan, np.inf])
def test_write_tides_refuses_heat_that_cools_a_layer(tmp_path, layer):
    """A tide only dissipates. SPIDER and a restart read the file, so the last valid one stays
    when a layer has a negative or unlimited heat, also when the total is positive."""
    interior = Interior_t(4)
    interior.tides = np.array([0.0, 2e-8, 2e-8])
    (tmp_path / 'data').mkdir()
    interior.write_tides(str(tmp_path))
    interior.tides[0] = layer
    with pytest.raises(ValueError, match='Tidal heating'):
        interior.write_tides(str(tmp_path))
    restarted = Interior_t(4)
    restarted.resume_tides(str(tmp_path))
    np.testing.assert_allclose(restarted.tides, [0.0, 2e-8, 2e-8], rtol=1e-6)


def test_resume_tides_reads_a_file_without_masses(tmp_path):
    """The file of an older run holds the melt fraction and the heating only."""
    (tmp_path / 'data').mkdir()
    text = '# 3 2\n# Melt fraction, Tidal heating [W/kg]\n# 1.0 1.0\n0.4 1e-9 \n0.7 3e-9 \n'
    (tmp_path / 'data' / 'tides_recent.dat').write_text(text)
    interior = Interior_t(3)
    interior.resume_tides(str(tmp_path))
    np.testing.assert_array_equal(interior.phi, [0.4, 0.7])
    np.testing.assert_array_equal(interior.tides, [1e-9, 3e-9])
    np.testing.assert_array_equal(interior.mass, [0, 0])


def test_failed_write_of_the_tides_leaves_the_last_file(tmp_path, monkeypatch):
    """A run that ends within the write leaves the complete file of the step before."""
    (tmp_path / 'data').mkdir()
    interior, restarted = Interior_t(3), Interior_t(3)
    interior.tides = np.array([1e-9, 3e-9])
    interior.write_tides(str(tmp_path))
    interior.phi = np.array([0.5, 'killed'], dtype=object)
    with pytest.raises((TypeError, ValueError)):
        interior.write_tides(str(tmp_path))
    restarted.resume_tides(str(tmp_path))
    np.testing.assert_array_equal(restarted.tides, [1e-9, 3e-9])
    assert [path.name for path in (tmp_path / 'data').iterdir()] == ['tides_recent.dat']


@pytest.mark.parametrize('layers', [1, 3])
def test_resume_tides_refuses_a_cut_file(tmp_path, layers):
    """A file that lost its end, at any byte, stops the restart and leaves the arrays."""
    (tmp_path / 'data').mkdir()
    run, restarted = Interior_t(layers + 1), Interior_t(layers + 1)
    run.phi, run.tides, run.mass = (np.linspace(x, 2 * x, layers) for x in (0.3, 1e-9, 1e24))
    run.write_tides(str(tmp_path))
    file = tmp_path / 'data' / 'tides_recent.dat'
    whole = file.read_bytes()
    for cut in range(len(whole)):
        file.write_bytes(whole[:cut])
        with pytest.raises(ValueError, match='tides_recent.dat'):
            restarted.resume_tides(str(tmp_path))
        assert not restarted.tides.any()
    file.write_bytes(whole)
    restarted.resume_tides(str(tmp_path))
    np.testing.assert_array_equal(restarted.tides, run.tides)


def test_resume_tides_missing_file_emits_warning_and_does_not_mutate_state(tmp_path, caplog):
    """When no tides file exists, resume_tides logs a warning and leaves
    self.phi / self.tides as the constructor defaults (zeros)."""
    interior = Interior_t(5)
    interior.phi = np.zeros(4)
    interior.tides = np.zeros(4)
    (tmp_path / 'data').mkdir()
    # No file written.

    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.common'):
        interior.resume_tides(str(tmp_path))
    assert any('Cannot find tides file' in r.message for r in caplog.records)
    # State unchanged: zeros preserved (no array growth, no NaN injection).
    np.testing.assert_allclose(interior.phi, 0.0, atol=1e-12)
    np.testing.assert_allclose(interior.tides, 0.0, atol=1e-12)


def test_get_file_structure_stale_returns_expected_subpath(tmp_path):
    """get_file_structure_stale composes ``outdir/data/structure_stale.dat``."""
    from proteus.interior_energetics.common import get_file_structure_stale

    out = get_file_structure_stale(str(tmp_path))
    # Edge case: a trailing separator on the outdir must still join cleanly.
    out_slash = get_file_structure_stale(str(tmp_path) + os.sep)
    assert out.endswith(os.path.join('data', 'structure_stale.dat'))
    assert out_slash.endswith(os.path.join('data', 'structure_stale.dat'))
    # The composed path stays inside outdir, not an absolute escape, and is
    # distinct from the tides sidecar so the two records never collide.
    from proteus.interior_energetics.common import get_file_tides

    assert str(tmp_path) in out
    assert out != get_file_tides(str(tmp_path))


def test_write_structure_stale_survives_resume_roundtrip(tmp_path):
    """A raised stale flag survives a simulated resume through the sidecar.

    Contract: ``structure_stale`` records that the interior is running on a
    fall-back (previous-step) mesh. It lives on ``interior_o`` rather than the
    floats-only helpfile row, so it would be lost on resume (which rebuilds
    ``hf_row`` from the last CSV row) unless it is persisted separately. The
    write/resume pair is that persistence path.

    The resume target is a FRESH ``Interior_t``, whose constructor default is
    ``False``; that is the discrimination. If ``resume_structure_stale`` were a
    no-op, the fresh object would read ``False`` and the assertion would fail.
    The recovered ``True`` therefore proves the bit crossed the disk boundary.
    """
    (tmp_path / 'data').mkdir()

    # Direction 1 (the critical case): a crash right after a fall-back must resume
    # knowing the mesh is stale.
    stale = Interior_t(5)
    stale.structure_stale = True
    stale.write_structure_stale(str(tmp_path))

    resumed = Interior_t(5)
    assert resumed.structure_stale is False, 'fresh interior must default to not-stale'
    resumed.resume_structure_stale(str(tmp_path))
    assert resumed.structure_stale is True, 'raised flag must survive the resume'

    # Direction 2: a cleared flag persists too, so a resume after a successful
    # re-solve does not spuriously read stale. Discrimination: seed the resume
    # target True at entry so a no-op resume would leave it True; the recovered
    # False proves the on-disk 0 overrode the pre-resume state.
    fresh = Interior_t(5)
    fresh.structure_stale = False
    fresh.write_structure_stale(str(tmp_path))

    resumed_false = Interior_t(5)
    resumed_false.structure_stale = True
    resumed_false.resume_structure_stale(str(tmp_path))
    assert resumed_false.structure_stale is False, 'cleared flag must survive the resume'


def test_resume_structure_stale_missing_or_malformed_file_defaults_fresh(tmp_path, caplog):
    """resume_structure_stale degrades to not-stale on an absent or corrupt file.

    Edge case (absent file): a run with no sidecar, or one that never fell back,
    must assume the mesh is fresh rather than abort.
    Discrimination: the target is seeded ``True`` at entry, so the absent-file
    branch must actively reset it to ``False``, not merely leave a default.

    Error contract (malformed file): a non-integer payload must be swallowed with
    a warning and treated as fresh, so an unparseable visibility bit never blocks
    a resume.
    """
    from proteus.interior_energetics.common import get_file_structure_stale

    (tmp_path / 'data').mkdir()

    # Absent file: no sidecar written.
    missing = Interior_t(5)
    missing.structure_stale = True  # seed non-default so the reset is observable
    missing.resume_structure_stale(str(tmp_path))
    assert missing.structure_stale is False, 'absent file must reset to not-stale'

    # Malformed file: unparseable content must warn and fall back to False.
    with open(get_file_structure_stale(str(tmp_path)), 'w') as hdl:
        hdl.write('not-an-int\n')
    corrupt = Interior_t(5)
    corrupt.structure_stale = True
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.common'):
        corrupt.resume_structure_stale(str(tmp_path))
    assert corrupt.structure_stale is False, 'malformed file must fall back to not-stale'
    assert any('stale-structure flag' in r.message for r in caplog.records), (
        'the malformed-file branch must emit a warning for provenance'
    )


def test_write_structure_stale_swallows_oserror_without_propagating(
    tmp_path, caplog, monkeypatch
):
    """A failed stale-flag write is logged and swallowed, never propagated.

    Contract: ``write_structure_stale`` is called on the Zalmoxis fall-back path
    in ``wrapper.py`` immediately before the mesh and ``zalmoxis_output.dat``
    rollback. The flag is only a resume-visibility bit, so a write failure (an
    absent ``data/`` directory, a full disk) must not abort the run; propagating
    the error here would skip the rollback that follows the call and strand the
    run on a half-committed structure. The guard logs and returns instead.

    Two directions, both of which would raise out of the call if the
    ``except OSError`` guard were removed:
    """
    from proteus.interior_energetics.common import get_file_structure_stale

    # Direction 1 (absent data/ dir): the realistic failure. ``tmp_path`` has no
    # ``data/`` subdirectory, so the underlying ``open(..., 'w')`` raises
    # ``FileNotFoundError`` (an ``OSError`` subclass). Discrimination: assert the
    # directory really is missing, then assert the guarded call still returns.
    target = get_file_structure_stale(str(tmp_path))
    assert not os.path.exists(os.path.dirname(target)), 'data/ must be absent for this branch'
    interior = Interior_t(5)
    interior.structure_stale = True
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.common'):
        result = interior.write_structure_stale(str(tmp_path))
    assert result is None, 'the call must return normally, not propagate the write error'
    assert not os.path.exists(target), 'a failed write must not leave a partial flag file'
    assert any('stale-structure flag' in r.message for r in caplog.records), (
        'a swallowed write failure must still emit a warning for provenance'
    )

    # Direction 2 (generic OSError): the ``data/`` directory now exists, so the
    # only failure source is a patched ``open`` that raises a bare ``OSError``
    # (the disk-full case named in the source comment). This discriminates that
    # the guard catches ``OSError`` broadly, not merely the missing-dir subclass.
    (tmp_path / 'data').mkdir()

    def _raise_oserror(*args, **kwargs):
        raise OSError('simulated disk-full')

    monkeypatch.setattr('builtins.open', _raise_oserror)
    caplog.clear()
    disk_full = Interior_t(5)
    disk_full.structure_stale = False
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.common'):
        assert disk_full.write_structure_stale(str(tmp_path)) is None
    assert any('stale-structure flag' in r.message for r in caplog.records), (
        'a bare OSError must be caught and logged, not only FileNotFoundError'
    )


def test_resume_tides_refuses_another_number_of_layers(tmp_path):
    """The heating of 3 layers cannot go to a mantle of 4 layers or 2 layers."""
    run = Interior_t(4)
    (tmp_path / 'data').mkdir()
    run.write_tides(str(tmp_path))
    for edges in (5, 3):
        interior = Interior_t(edges)
        with pytest.raises(ValueError, match=f'3 layers.*{edges - 1}'):
            interior.resume_tides(str(tmp_path))
        assert interior.tides.shape == (edges - 1,)


# ============================================================================
# Interior_t.update_rheology: elastic profile dispatch + optional viscosity
# ============================================================================


def _obliqua_orbit(tides, porosity_thresh=3e-2):
    """Orbit config with the tides module and Obliqua's percolation threshold (default)."""
    from types import SimpleNamespace

    solid = SimpleNamespace(porosity_thresh=porosity_thresh)
    return SimpleNamespace(module=tides, obliqua=SimpleNamespace(solid=solid))


def _rheology_cfg(prf, grain_size=1e-3, tides='obliqua'):
    """Minimal config for update_rheology: the elastic profile, grain size and tides module."""
    from types import SimpleNamespace

    return SimpleNamespace(
        interior_energetics=SimpleNamespace(rheology_elastic_prf=prf, grain_size=grain_size),
        orbit=_obliqua_orbit(tides),
    )


@pytest.mark.physics_invariant
def test_update_rheology_kervazo_fills_shear_and_bulk_skip_viscosity_by_default():
    """The 'kervazo' profile fills shear and bulk from phi, sets zero drained and
    melt bulk moduli (one-phase fits), and leaves the viscosity.

    visc=False is the SPIDER/Aragog path where the viscosity comes from the interior
    module; the shear modulus falls with melt fraction. The two-phase profiles start unset
    (None) and come out as zero arrays of one value per layer, which Obliqua's array
    interface takes.
    """
    interior = Interior_t(5)  # nlev_s = 4
    interior.phi = np.array([0.0, 0.3, 0.6, 0.9])
    assert interior.bulkd is None and interior.bulk_liq is None

    interior.update_rheology(visc=False, config=_rheology_cfg('kervazo'))

    assert np.all(interior.shear > 0.0)
    assert np.all(interior.bulk > 0.0)
    assert np.all(np.diff(interior.shear) <= 0.0)
    for name in ('bulkd', 'bulk_liq'):
        profile = getattr(interior, name)
        assert profile is not None and np.shape(profile) == (4,), name
        np.testing.assert_array_equal(profile, 0.0, err_msg=name)
    np.testing.assert_allclose(interior.visc, 0.0, atol=1e-12)


@pytest.mark.physics_invariant
def test_update_rheology_visc_true_sets_viscosity_for_every_profile():
    """visc=True (dummy interior) sets the viscosity whatever the elastic profile.

    With 'none' and without a config the elastic arrays keep their values, so a dummy run
    without an elastic profile still has a viscosity spanning many decades.
    """
    for cfg in (None, _rheology_cfg('none'), _rheology_cfg('kervazo')):
        interior = Interior_t(4)  # nlev_s = 3
        interior.phi = np.array([0.05, 0.5, 0.95])
        interior.update_rheology(visc=True, config=cfg)
        assert np.all(interior.visc > 0.0)
        assert interior.visc[0] / interior.visc[-1] > 1e3
        if cfg is None or cfg.interior_energetics.rheology_elastic_prf == 'none':
            np.testing.assert_allclose(interior.shear, 0.0)
            np.testing.assert_allclose(interior.bulk_visc, 0.0)
        else:
            assert np.all(interior.shear > 0.0)
            np.testing.assert_allclose(
                interior.bulk_visc, interior.visc / interior.phi, rtol=1e-12
            )


def test_update_rheology_dispatches_on_elastic_profile(monkeypatch):
    """'nur' hands the arrays to the Nur model, 'kervazo' to the fits, 'none' to neither."""
    from proteus.interior_energetics import rheology_prf

    calls = []
    monkeypatch.setattr(
        rheology_prf, 'update_rheology_nur', lambda io, cfg, dirs: calls.append(('nur', cfg))
    )
    monkeypatch.setattr(
        rheology_prf,
        'update_rheology_kervazo',
        lambda io, dirs: calls.append(('kervazo', dirs)),
    )
    interior = Interior_t(4)
    interior.phi = np.array([0.05, 0.5, 0.95])
    nur = _rheology_cfg('nur')
    interior.update_rheology(config=nur)
    interior.update_rheology(config=_rheology_cfg('kervazo'))
    interior.update_rheology(config=_rheology_cfg('none'))
    assert calls == [('nur', nur), ('kervazo', None)]
    np.testing.assert_allclose(interior.shear, 0.0)  # no real law ran
    assert np.all(interior.perm > 0.0)  # the permeability is set for every profile


@pytest.mark.parametrize('tides', ['none', 'dummy'])
def test_update_rheology_skips_the_moduli_without_a_tides_module_that_reads_them(
    monkeypatch, tides
):
    """Without Obliqua or LovePy the elastic profile is not evaluated (so 'nur' needs no
    PALEOS moduli), the moduli keep their unset values, and the permeability is still set.
    """
    from aragog.eos import mobility_function

    from proteus.interior_energetics import rheology_prf

    def _fail(*args):
        raise AssertionError('elastic profile evaluated without a tides module')

    monkeypatch.setattr(rheology_prf, 'update_rheology_nur', _fail)
    monkeypatch.setattr(rheology_prf, 'update_rheology_kervazo', _fail)
    for prf in ('nur', 'kervazo'):
        interior = Interior_t(4)
        interior.phi = np.array([0.0, 0.2, 0.9])
        interior.update_rheology(config=_rheology_cfg(prf, tides=tides))
        assert interior.bulkd is None and interior.bulk_liq is None
        np.testing.assert_array_equal(interior.shear, 0.0)
        np.testing.assert_array_equal(interior.bulk, 0.0)
        k = interior.phi * mobility_function(interior.phi, 1e-3)
        np.testing.assert_allclose(interior.perm, k)
        assert np.all(np.diff(interior.perm) > 0.0)


@pytest.mark.physics_invariant
def test_update_rheology_stores_permeability_from_grain_size():
    """With a config the Darcy permeability is k = phi F, F Aragog's three-regime mobility
    (k / phi), rising with phi.

    At phi = 0.01 it is the Blake-Kozeny-Carman k = d^2 phi^3 / (1000 (1 - phi)^2) to the
    0.12 % of the tanh blend, the mobility F alone is 100 times larger. Doubling the grain
    size multiplies k by 4 (k scales with d^2, not d), without a config the array is left
    as it was.
    """
    from types import SimpleNamespace

    from aragog.eos import mobility_function

    interior = Interior_t(5)
    interior.phi = np.array([0.01, 0.1, 0.5, 0.9])
    interior.update_rheology()
    np.testing.assert_allclose(interior.perm, 0.0)
    cfg = SimpleNamespace(
        interior_energetics=SimpleNamespace(rheology_elastic_prf='none', grain_size=1e-3),
        orbit=_obliqua_orbit('obliqua'),
    )
    interior.update_rheology(config=cfg)
    phi = interior.phi
    np.testing.assert_allclose(interior.perm, phi * mobility_function(phi, 1e-3), rtol=1e-12)
    bkc = 1e-6 * phi[0] ** 3 / (1000.0 * (1.0 - phi[0]) ** 2)
    assert interior.perm[0] == pytest.approx(bkc, rel=2e-3)
    assert mobility_function(phi[0], 1e-3) / bkc > 90.0  # k / phi is excluded
    assert np.all(np.diff(interior.perm) > 0)
    small = interior.perm.copy()
    cfg.interior_energetics.grain_size = 2e-3
    interior.update_rheology(config=cfg)
    np.testing.assert_allclose(interior.perm / small, 4.0, rtol=1e-12)


@pytest.mark.physics_invariant
def test_update_rheology_permeability_follows_the_melt_volume_fraction(monkeypatch):
    """The porosity handed to the tides, and the permeability built from it, are the melt
    volume fraction: the 'nur' profile sets it from its PALEOS phase densities, and
    'kervazo' and 'none' from the interior's phase-boundary densities (Aragog). Without
    those densities (SPIDER, dummy) the mass fraction phi stands in.

    With a melt 20 % lighter than the crystals the volume fraction is 0.122 at phi = 0.1,
    and the permeability, which rises steeply with porosity, is more than 10 % higher
    than the one built from the mass fraction.
    """

    from aragog.eos import mobility_function

    from proteus.interior_energetics import rheology_prf

    def _nur(io, cfg, dirs):
        io.porosity = rheology_prf.volume_fraction(io.phi, 1.0, 0.8)

    monkeypatch.setattr(rheology_prf, 'update_rheology_nur', _nur)
    monkeypatch.setattr(rheology_prf, 'update_rheology_kervazo', lambda io, dirs: None)
    phi = np.array([0.0, 0.1, 0.3, 0.6])

    def _run(prf, densities=False):
        interior = Interior_t(5)
        interior.phi = phi.copy()
        if densities:  # Aragog's phase-boundary densities at the basic nodes
            interior.rho_solid_b = np.full(5, 1.0)
            interior.rho_melt_b = np.full(5, 0.8)
        interior.update_rheology(config=_rheology_cfg(prf))
        return interior

    nur = _run('nur')
    v = phi / (phi + (1.0 - phi) * 0.8)
    np.testing.assert_allclose(nur.porosity, v, rtol=1e-12)
    np.testing.assert_allclose(nur.perm, v * mobility_function(v, 1e-3), rtol=1e-12)
    assert nur.perm[1] > 1.1 * phi[1] * mobility_function(phi, 1e-3)[1]
    np.testing.assert_allclose(nur.phi, phi)  # the mass fraction itself is unchanged
    for prf in ('kervazo', 'none'):
        other = _run(prf)
        np.testing.assert_allclose(other.porosity, phi, rtol=1e-12)
        k_mass = phi * mobility_function(phi, 1e-3)
        np.testing.assert_allclose(other.perm, k_mass, rtol=1e-12)
        aragog = _run(prf, densities=True)
        np.testing.assert_allclose(aragog.porosity, v, rtol=1e-12)
        np.testing.assert_allclose(aragog.perm, v * mobility_function(v, 1e-3), rtol=1e-12)


# ============================================================================
# compute_initial_entropy: isentropic mode + Zalmoxis-unavailable fallback
# ============================================================================


def test_compute_initial_entropy_isentropic_mode_returns_user_value():
    """In isentropic mode compute_initial_entropy returns the user-set
    ini_entropy without any EOS lookup. This is the CHILI-compatible path.
    """
    from types import SimpleNamespace

    from proteus.interior_energetics.common import compute_initial_entropy

    config = SimpleNamespace(
        planet=SimpleNamespace(
            temperature_mode='isentropic',
            ini_entropy=2500.0,
        )
    )
    S = compute_initial_entropy(config)
    assert S == pytest.approx(2500.0, rel=1e-12)
    # Discrimination: the fallback default (3200.0) and a typical Earth
    # surface adiabat (~2700 J/kg/K) are both far from 2500.0; the test
    # would fail under a regression that ignored the isentropic branch
    # and dropped to either of those.
    assert S < 2700.0
    assert S != pytest.approx(3200.0, rel=1e-3)


def test_compute_initial_entropy_isentropic_does_not_call_eos(monkeypatch):
    """Isentropic mode must not invoke any EOS lookup. Guard against a
    regression that re-evaluated the EOS even when temperature_mode was
    'isentropic' and would silently load ~30 MB of PALEOS tables.
    """
    from types import SimpleNamespace

    from proteus.interior_energetics.common import compute_initial_entropy

    # Patch the EOS entry points to raise if reached.
    def _raise(*args, **kwargs):
        raise AssertionError('compute_initial_entropy must not load EOS in isentropic mode')

    monkeypatch.setattr('proteus.interior_energetics.common.os.path.isdir', _raise)

    config = SimpleNamespace(
        planet=SimpleNamespace(
            temperature_mode='isentropic',
            ini_entropy=2900.0,
        )
    )
    # Even with spider_eos_dir set, the isentropic branch must short-circuit
    # before the os.path.isdir check.
    S = compute_initial_entropy(config, spider_eos_dir='/nonexistent/eos')
    assert S == pytest.approx(2900.0, rel=1e-12)
    # Sign / range discrimination: the user value is the only plausible
    # source of this exact number.
    assert 1e2 < S < 1e4


def test_compute_initial_entropy_fallback_when_zalmoxis_missing(monkeypatch, caplog):
    """When Zalmoxis is unavailable and no spider_eos_dir is supplied, the
    routine returns the fallback entropy and logs a warning. Tests the
    ModuleNotFoundError handling path at line ~465.
    """
    import sys
    from types import SimpleNamespace

    from proteus.interior_energetics.common import compute_initial_entropy

    # Pretend zalmoxis is uninstalled by shadowing the import.
    monkeypatch.setitem(sys.modules, 'zalmoxis.eos_export', None)
    monkeypatch.setitem(sys.modules, 'proteus.interior_struct.zalmoxis', None)

    config = SimpleNamespace(
        planet=SimpleNamespace(
            temperature_mode='adiabatic',
            tsurf_init=2400.0,
        )
    )
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.common'):
        S = compute_initial_entropy(config, fallback=3300.0)

    assert S == pytest.approx(3300.0, rel=1e-12)
    # Warning must explain the fallback so users can debug.
    assert any('Zalmoxis not installed' in r.message for r in caplog.records)
    # Discrimination: the explicit fallback kwarg (3300.0) must override
    # the function default (3200.0); a regression that hardcoded the
    # default would fail this.
    assert S != pytest.approx(3200.0, rel=1e-6)


def test_compute_initial_entropy_uses_t_surface_initial_override(monkeypatch, caplog):
    """When hf_row['T_surface_initial'] > 0, the helper overrides
    config.planet.tsurf_init with the accretion-derived value before any
    EOS lookup. The Zalmoxis-fallback path logs the override message.
    """
    import sys
    from types import SimpleNamespace

    from proteus.interior_energetics.common import compute_initial_entropy

    # Force the Zalmoxis-unavailable path so we can intercept the log
    # message without needing a real EOS install.
    monkeypatch.setitem(sys.modules, 'zalmoxis.eos_export', None)
    monkeypatch.setitem(sys.modules, 'proteus.interior_struct.zalmoxis', None)

    config = SimpleNamespace(
        planet=SimpleNamespace(
            temperature_mode='adiabatic',
            tsurf_init=2400.0,
        )
    )
    hf_row = {'T_surface_initial': 3100.0}  # accretion-derived override
    with caplog.at_level('INFO', logger='fwl.proteus.interior_energetics.common'):
        compute_initial_entropy(config, hf_row=hf_row, fallback=3300.0)

    # Override log message must mention both the old and the new tsurf so
    # users can confirm the accretion override fired.
    override_msgs = [r.message for r in caplog.records if 'Overriding tsurf_init' in r.message]
    assert len(override_msgs) == 1, (
        f'override log must fire exactly once on positive T_surface_initial; '
        f'got {len(override_msgs)} occurrences'
    )
    # Negative / zero override must NOT fire (anti-happy-path: the gate
    # is `T_computed > 0`, not just truthy).
    caplog.clear()
    hf_row_zero = {'T_surface_initial': 0.0}
    with caplog.at_level('INFO', logger='fwl.proteus.interior_energetics.common'):
        compute_initial_entropy(config, hf_row=hf_row_zero, fallback=3300.0)
    assert not any('Overriding tsurf_init' in r.message for r in caplog.records)


def test_compute_initial_entropy_adiabatic_from_cmb_uses_pcmb_fallback(monkeypatch, caplog):
    """When P_cmb is missing from hf_row, adiabatic_from_cmb mode falls back
    to a Noack & Lasbleis (2020) mass-aware estimate and logs a warning.

    Forces the Zalmoxis-unavailable branch so the routine reaches the
    fallback return without needing a real EOS install.
    """
    import sys
    from types import SimpleNamespace

    from proteus.interior_energetics.common import compute_initial_entropy

    # Force the Zalmoxis-fallback path so the test does not need a real
    # PALEOS EOS file.
    monkeypatch.setitem(sys.modules, 'zalmoxis.eos_export', None)
    monkeypatch.setitem(sys.modules, 'proteus.interior_struct.zalmoxis', None)

    config = SimpleNamespace(
        planet=SimpleNamespace(
            temperature_mode='adiabatic_from_cmb',
            tcmb_init=4500.0,
            mass_tot=1.0,
        ),
        interior_struct=SimpleNamespace(
            module='dummy',
            core_frac=0.3,
            core_frac_mode='mass',
            zalmoxis=None,
        ),
    )
    hf_row = {}  # P_cmb missing -> triggers NL20 fallback

    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.common'):
        S = compute_initial_entropy(config, hf_row=hf_row, fallback=3300.0)

    # Zalmoxis-unavailable -> fallback entropy.
    assert S == pytest.approx(3300.0, rel=1e-12)
    # NL20 warning must fire because P_cmb was missing; the message names
    # both the fallback strategy and the mass.
    nl20_msgs = [r.message for r in caplog.records if 'Noack & Lasbleis (2020)' in r.message]
    assert len(nl20_msgs) == 1
    # The warning lists the mode by name so users can identify the
    # branch that landed here.
    assert 'adiabatic_from_cmb' in nl20_msgs[0]


def test_solve_superliquidus_adiabat_missing_melting_curves_import_raises_runtime_error(
    monkeypatch,
):
    """The Zalmoxis-structure liquidus_super adiabat (the structure solve's
    CMB temperature anchor) needs the zalmoxis melting_curves import for
    paleos_liquidus; a missing import raises RuntimeError with a clear message.
    """
    import sys
    from types import SimpleNamespace

    from proteus.interior_struct.zalmoxis import solve_superliquidus_adiabat

    # Force the paleos_liquidus import to fail.
    monkeypatch.setitem(sys.modules, 'zalmoxis.melting_curves', None)

    config = SimpleNamespace(
        planet=SimpleNamespace(
            temperature_mode='liquidus_super',
            mass_tot=1.0,
            delta_T_super=200.0,
        ),
        interior_struct=SimpleNamespace(
            module='zalmoxis',
            core_frac=0.3,
            core_frac_mode='mass',
            zalmoxis=None,
        ),
    )
    hf_row = {'P_cmb': 1.35e11}  # valid CMB pressure, ~135 GPa

    with pytest.raises(RuntimeError, match='liquidus_super mode requires Zalmoxis') as exc:
        solve_superliquidus_adiabat(config, hf_row)
    # Discrimination: the message names BOTH the mode and the module that
    # would have provided the curve. A regression that swallowed the import
    # error and silently fell back to the user fallback would not raise at all.
    msg = str(exc.value)
    assert 'paleos_liquidus' in msg


def test_compute_initial_entropy_adiabatic_from_cmb_uses_provided_pcmb_no_fallback_warning(
    monkeypatch, caplog
):
    """When P_cmb IS supplied in hf_row, the NL20 fallback warning must NOT
    fire. Anti-happy-path: this pins ``resolve_P_cmb``'s use of a populated
    P_cmb, catching a regression that always fell to the NL20 path regardless of
    user input.
    """
    import sys
    from types import SimpleNamespace

    from proteus.interior_energetics.common import compute_initial_entropy

    monkeypatch.setitem(sys.modules, 'zalmoxis.eos_export', None)
    monkeypatch.setitem(sys.modules, 'proteus.interior_struct.zalmoxis', None)

    config = SimpleNamespace(
        planet=SimpleNamespace(
            temperature_mode='adiabatic_from_cmb',
            tcmb_init=4500.0,
            mass_tot=1.0,
        ),
        interior_struct=SimpleNamespace(
            module='dummy',
            core_frac=0.3,
            core_frac_mode='mass',
            zalmoxis=None,
        ),
    )
    hf_row = {'P_cmb': 1.35e11}

    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.common'):
        S = compute_initial_entropy(config, hf_row=hf_row, fallback=3300.0)

    # Zalmoxis-unavailable -> still fallback, but no NL20 warning.
    assert S == pytest.approx(3300.0, rel=1e-12)
    assert not any('Noack & Lasbleis (2020)' in r.message for r in caplog.records), (
        'NL20 fallback fired even though P_cmb was supplied; gate broken'
    )


def test_compute_initial_entropy_adiabatic_from_cmb_negative_pcmb_falls_back(
    monkeypatch, caplog
):
    """A non-positive P_cmb in hf_row also triggers the NL20 fallback. This
    pins the ``float(P_cmb) > 0`` check in ``resolve_P_cmb``.
    """
    import sys
    from types import SimpleNamespace

    from proteus.interior_energetics.common import compute_initial_entropy

    monkeypatch.setitem(sys.modules, 'zalmoxis.eos_export', None)
    monkeypatch.setitem(sys.modules, 'proteus.interior_struct.zalmoxis', None)

    config = SimpleNamespace(
        planet=SimpleNamespace(
            temperature_mode='adiabatic_from_cmb',
            tcmb_init=4500.0,
            mass_tot=1.0,
        ),
        interior_struct=SimpleNamespace(
            module='dummy',
            core_frac=0.3,
            core_frac_mode='mass',
            zalmoxis=None,
        ),
    )
    hf_row = {'P_cmb': -1.0}  # invalid: negative

    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.common'):
        S = compute_initial_entropy(config, hf_row=hf_row, fallback=3300.0)

    # Negative P_cmb routes through the NL20 fallback just like missing P_cmb.
    assert any('Noack & Lasbleis (2020)' in r.message for r in caplog.records), (
        'NL20 fallback did not fire on negative P_cmb; gate accepts negatives'
    )
    # Zalmoxis-unavailable + adiabatic_from_cmb returns the fallback entropy,
    # not the function default; discriminates against a regression that
    # ignored the kwarg.
    assert S == pytest.approx(3300.0, rel=1e-12)


def test_compute_initial_entropy_adiabatic_from_cmb_nan_pcmb_falls_back(monkeypatch, caplog):
    """A NaN P_cmb in hf_row also triggers the NL20 fallback. This pins the
    ``np.isfinite`` check in ``resolve_P_cmb``: a NaN is truthy and passes
    no comparison, so only the finite check catches it.
    """
    import math
    import sys
    from types import SimpleNamespace

    from proteus.interior_energetics.common import compute_initial_entropy

    monkeypatch.setitem(sys.modules, 'zalmoxis.eos_export', None)
    monkeypatch.setitem(sys.modules, 'proteus.interior_struct.zalmoxis', None)

    config = SimpleNamespace(
        planet=SimpleNamespace(
            temperature_mode='adiabatic_from_cmb',
            tcmb_init=4500.0,
            mass_tot=1.0,
        ),
        interior_struct=SimpleNamespace(
            module='dummy',
            core_frac=0.3,
            core_frac_mode='mass',
            zalmoxis=None,
        ),
    )
    hf_row = {'P_cmb': math.nan}  # invalid: NaN

    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.common'):
        S = compute_initial_entropy(config, hf_row=hf_row, fallback=3300.0)

    # NaN P_cmb routes through the NL20 fallback just like missing or negative P_cmb.
    assert any('Noack & Lasbleis (2020)' in r.message for r in caplog.records), (
        'NL20 fallback did not fire on NaN P_cmb; gate accepts NaN'
    )
    assert S == pytest.approx(3300.0, rel=1e-12)


def test_compute_initial_entropy_adiabatic_from_cmb_no_zalmoxis_cfg(monkeypatch, caplog):
    """In adiabatic_from_cmb mode, when zalmoxis is installed but no
    zalmoxis sub-config exists, the routine falls back with a clear
    warning rather than crashing.
    """
    pytest.importorskip('zalmoxis')
    from types import SimpleNamespace

    from proteus.interior_energetics.common import compute_initial_entropy

    config = SimpleNamespace(
        planet=SimpleNamespace(
            temperature_mode='adiabatic_from_cmb',
            tcmb_init=4500.0,
            mass_tot=1.0,
        ),
        interior_struct=SimpleNamespace(
            module='dummy',
            core_frac=0.3,
            core_frac_mode='mass',
            zalmoxis=None,  # explicitly missing
        ),
    )
    hf_row = {'P_cmb': 1.35e11}

    with caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.common'):
        S = compute_initial_entropy(config, hf_row=hf_row, fallback=3300.0)

    assert S == pytest.approx(3300.0, rel=1e-12)
    # Warning names the mode and the requirement so users can fix the config.
    msgs = [
        r.message
        for r in caplog.records
        if 'requires interior_struct.module="zalmoxis"' in r.message
    ]
    assert len(msgs) >= 1


def test_compute_initial_entropy_paleos_failure_logs_warning_and_falls_back(
    monkeypatch, caplog
):
    """When the PALEOS path raises FileNotFoundError (missing table), the
    helper logs a warning and returns the fallback entropy. Pins the
    except-clause at line ~516.
    """
    pytest.importorskip('zalmoxis')
    from types import SimpleNamespace
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.common import compute_initial_entropy

    config = SimpleNamespace(
        planet=SimpleNamespace(
            temperature_mode='adiabatic',
            tsurf_init=2400.0,
        ),
        interior_struct=SimpleNamespace(
            zalmoxis=SimpleNamespace(mantle_eos='WolfBower2018:MgSiO3'),
        ),
    )

    with (
        _patch(
            'proteus.interior_struct.zalmoxis.load_zalmoxis_material_dictionaries',
            return_value={'WolfBower2018:MgSiO3': {'eos_file': '/tmp/missing_eos.dat'}},
        ),
        _patch(
            'proteus.interior_struct.zalmoxis.resolve_2phase_mgsio3_paths',
            return_value=(None, None),
        ),
        _patch(
            'proteus.interior_struct.zalmoxis.load_zalmoxis_solidus_liquidus_functions',
            return_value=None,
        ),
        caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.common'),
    ):
        S = compute_initial_entropy(config, fallback=3175.0)

    # The PALEOS path raised FileNotFoundError on the missing eos_file;
    # routine falls back to the user-supplied default.
    assert S == pytest.approx(3175.0, rel=1e-12)
    # Anti-happy-path: a discrimination guard against the function default
    # (3200.0): the user-supplied 3175.0 must propagate, not the bare
    # default. Catches a regression that ignored the kwarg.
    assert S != pytest.approx(3200.0, rel=1e-4)
    # Warning fired with a PALEOS-failure phrasing.
    assert any('Could not compute entropy from PALEOS' in r.message for r in caplog.records)


@pytest.mark.unit
@pytest.mark.parametrize(
    'mode, mantle',
    [
        ('adiabatic', 'PALEOS:MgSiO3'),
        ('adiabatic_from_cmb', 'PALEOS:MgSiO3'),
        ('adiabatic_from_cmb', 'WolfBower2018:MgSiO3'),
    ],
)
def test_compute_initial_entropy_stops_on_a_missing_pair_with_a_paleos_set(mode, mantle):
    """A missing MgSiO3 pair stops the initial entropy, from the surface with a generated
    PALEOS set and from the CMB anchor for any mantle, instead of a fallback entropy."""
    pytest.importorskip('zalmoxis')
    from types import SimpleNamespace
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.common import compute_initial_entropy
    from proteus.interior_struct.zalmoxis import ZalmoxisMissingEOSFilesError

    config = SimpleNamespace(
        planet=SimpleNamespace(
            temperature_mode=mode, tsurf_init=2400.0, tcmb_init=4000.0, mass_tot=1.0
        ),
        interior_struct=SimpleNamespace(
            module='zalmoxis', zalmoxis=SimpleNamespace(mantle_eos=mantle)
        ),
    )
    with (
        _patch(
            'proteus.interior_struct.zalmoxis.load_zalmoxis_material_dictionaries',
            return_value={'PALEOS-2phase:MgSiO3': {}},
        ),
        pytest.raises(ZalmoxisMissingEOSFilesError, match='PALEOS-2phase:MgSiO3'),
    ):
        compute_initial_entropy(config, {'P_cmb': 1.2e11}, fallback=3175.0)


# ============================================================================
# compute_initial_entropy success paths via spider_eos_dir + Zalmoxis adiabat
# ============================================================================


def test_compute_initial_entropy_ps_inversion_returns_eos_value_and_verifies(tmp_path):
    """Happy path: spider_eos_dir is set and points at a directory.
    EntropyEOS.invert_temperature returns a S value that is then
    cross-checked. The verify call must run with the same tsurf so the
    cross-check has access to the right context.
    """
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.common import compute_initial_entropy

    # spider_eos_dir must exist on disk (os.path.isdir gate at line 427).
    eos_dir = tmp_path / 'spider_eos'
    eos_dir.mkdir()

    eos_mock = MagicMock()
    eos_mock.invert_temperature.return_value = 2750.0

    config = SimpleNamespace(
        planet=SimpleNamespace(
            temperature_mode='adiabatic',
            tsurf_init=2400.0,
        ),
        interior_struct=SimpleNamespace(zalmoxis=None),
    )

    with (
        _patch('aragog.eos.entropy.EntropyEOS', return_value=eos_mock),
        # Verify helper is a no-op (already tested separately).
        _patch('proteus.interior_energetics.common._verify_initial_entropy'),
    ):
        S = compute_initial_entropy(config, spider_eos_dir=str(eos_dir))

    assert S == pytest.approx(2750.0, rel=1e-12)
    # Discriminating side-effect check: the EOS invert call must have
    # been at (1 bar, tsurf_init), not some swapped order.
    eos_mock.invert_temperature.assert_called_once()
    args = eos_mock.invert_temperature.call_args
    pressure_arg, temp_arg = args[0]
    assert pressure_arg == pytest.approx(1e5, rel=1e-12)
    assert temp_arg == pytest.approx(2400.0, rel=1e-12)


def test_compute_initial_entropy_ps_inversion_value_error_falls_through_to_paleos(
    tmp_path, caplog
):
    """When EntropyEOS.invert_temperature raises ValueError (target T
    out of range), the routine logs a warning and falls through to the
    Zalmoxis-adiabat path. The fallback also fails here because we
    short-circuit Zalmoxis, so the final return is the safe-fallback.
    """
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from unittest.mock import patch as _patch

    from proteus.interior_energetics.common import compute_initial_entropy

    eos_dir = tmp_path / 'spider_eos'
    eos_dir.mkdir()

    eos_mock = MagicMock()
    eos_mock.invert_temperature.side_effect = ValueError('tsurf out of grid')

    monkeypatch_modules = sys.modules.copy()
    try:
        # Force the Zalmoxis-adiabat fallback to ALSO be unavailable.
        sys.modules['zalmoxis.eos_export'] = None
        sys.modules['proteus.interior_struct.zalmoxis'] = None

        config = SimpleNamespace(
            planet=SimpleNamespace(
                temperature_mode='adiabatic',
                tsurf_init=2400.0,
            ),
            interior_struct=SimpleNamespace(zalmoxis=None),
        )

        with (
            _patch('aragog.eos.entropy.EntropyEOS', return_value=eos_mock),
            caplog.at_level('WARNING', logger='fwl.proteus.interior_energetics.common'),
        ):
            S = compute_initial_entropy(config, spider_eos_dir=str(eos_dir), fallback=3275.0)
    finally:
        sys.modules.clear()
        sys.modules.update(monkeypatch_modules)

    # Both paths failed, so the user-supplied fallback wins.
    assert S == pytest.approx(3275.0, rel=1e-12)
    assert any('P-S inversion failed' in r.message for r in caplog.records)
    # Discrimination: the fallback wins over the function default (3200).
    assert S != pytest.approx(3200.0, rel=1e-4)


# ============================================================================
# get_C_planet: planet's principal moment of inertia from the interior
# density/radius profile. Moved here from proteus.orbit.common, whose
# adaptive-substep controller (run_adaptive_orbit_substeps) is still the
# only caller; see tests/orbit/test_common.py for that controller's own
# (mocked) coverage of the refresh call.
# ============================================================================


def _uniform_sphere_interior(R: float, rho0: float, nlev_b: int):
    interior = Interior_t(nlev_b=nlev_b)
    interior.radius = np.linspace(0.0, R, nlev_b)
    interior.density = np.full(nlev_b - 1, rho0)
    M = (4.0 / 3.0) * np.pi * R**3 * rho0
    return interior, M


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_get_c_planet_matches_uniform_density_sphere_analytic_value():
    """For a spatially uniform density, the shell-sum in ``get_C_planet``
    reduces to the exact textbook moment of inertia of a solid sphere,
    ``C = (2/5) M R^2`` -- exactly, not just approximately, because the
    per-shell integral ``rho * (r1^5 - r0^5) / 5`` is exact for constant
    rho regardless of how finely the shells are spaced.
    """
    from types import SimpleNamespace

    from proteus.interior_energetics.common import get_C_planet

    R, rho0 = 6.371e6, 5500.0
    interior, M = _uniform_sphere_interior(R, rho0, nlev_b=8)
    # interior.radius already starts at r=0 (a whole uniform sphere, no
    # separate core), so the [0.0, radius[0]=0.0] segment get_C_planet
    # injects for the core is zero-width and core_density's value is
    # inert here -- set regardless so the core_density fallback path
    # (which needs config.interior_struct, absent from this minimal cfg)
    # is never reached.
    hf_row: dict = {'M_int': M, 'R_int': R, 'core_density': 0.0}
    cfg = SimpleNamespace(interior_energetics=SimpleNamespace(module='aragog'))

    get_C_planet(hf_row, cfg, interior)

    expected = (2.0 / 5.0) * M * R**2
    assert hf_row['C_int'] == pytest.approx(expected, rel=1e-12)
    # Discrimination guard: the classic wrong-prefactor bugs for a solid
    # sphere are 1/3 (thin shell) and 1/2 (disk); both are far outside a
    # 1e-6 relative window around 2/5.
    assert abs(hf_row['C_int'] / (M * R**2) - 1.0 / 3.0) > 0.05
    assert abs(hf_row['C_int'] / (M * R**2) - 1.0 / 2.0) > 0.1
    # Sanity/scale guard: C_factor for a uniform sphere is exactly 0.4,
    # comfortably inside the physically reasonable [0.2, 0.4] range for
    # real (centrally condensed) planets quoted in the source's own log
    # message.
    assert 0.2 < hf_row['C_int'] / (M * R**2) <= 0.4


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_get_c_planet_spider_reversal_recovers_cmb_first_ordering():
    """SPIDER emits interior arrays surface-first; ``get_C_planet``
    reverses them when ``config.interior_energetics.module == 'spider'``
    so that index 0 lines up with the CMB, matching the ordering every
    other caller uses. This test pins that the reversal branch produces
    the SAME value as directly supplying CMB-first arrays, using a
    non-uniform (core-mantle-crust) density profile so that reversal
    order actually matters (a uniform profile would pass even with a
    silently broken reversal).
    """
    from types import SimpleNamespace

    from proteus.interior_energetics.common import get_C_planet

    R = 6.371e6
    r_edges_cmb_first = np.array([0.0, 0.5 * R, 0.8 * R, R])
    rho_cmb_first = np.array([9000.0, 5000.0, 3000.0])  # core -> mantle -> crust

    r0, r1 = r_edges_cmb_first[:-1], r_edges_cmb_first[1:]
    expected_C = (8 * np.pi / 3.0) * np.sum(rho_cmb_first * (r1**5 - r0**5) / 5.0)
    M = np.sum(rho_cmb_first * (4.0 / 3.0 * np.pi * (r1**3 - r0**3)))

    def run(radius, density, module):
        interior = Interior_t(nlev_b=4)
        interior.radius = radius.copy()
        interior.density = density.copy()
        # r_edges_cmb_first starts at r=0, so the core segment
        # get_C_planet injects is zero-width; core_density's value is
        # inert here, just needs to be set to avoid the config.interior_struct
        # fallback (absent from this minimal cfg).
        hf_row: dict = {'M_int': M, 'R_int': R, 'core_density': 0.0}
        cfg = SimpleNamespace(interior_energetics=SimpleNamespace(module=module))
        get_C_planet(hf_row, cfg, interior)
        return hf_row['C_int']

    # Non-SPIDER caller supplying already CMB-first arrays: no reversal
    # needed, must match the independently hand-summed expected value.
    c_direct = run(r_edges_cmb_first, rho_cmb_first, module='aragog')
    assert c_direct == pytest.approx(expected_C, rel=1e-12)

    # SPIDER caller supplying surface-first arrays: the reversal branch
    # must recover the identical physical answer.
    c_spider = run(r_edges_cmb_first[::-1], rho_cmb_first[::-1], module='spider')
    assert c_spider == pytest.approx(expected_C, rel=1e-12)

    # Sign guard: a positive density profile must give a positive moment
    # of inertia under the correct (CMB-first) pairing.
    assert expected_C > 0.0


@pytest.mark.physics_invariant
def test_get_c_planet_without_reversal_flag_flips_sign_on_surface_first_input():
    """Discriminating negative case for the reversal branch above: if
    surface-first arrays are supplied WITHOUT setting
    ``module == 'spider'``, the shell pairing ``(r0, r1) = (r_edges[:-1],
    r_edges[1:])`` sees a descending radius array, so ``r1 < r0`` for
    every shell and ``(r1**5 - r0**5)`` is negative throughout. The
    result is not a small numerical drift -- it is the exact negative of
    the physically correct value, which is what makes this bug loud
    rather than silent, and is the reason a caller mismatching the
    module flag would be caught immediately rather than producing a
    plausible-looking wrong answer.
    """
    from types import SimpleNamespace

    from proteus.interior_energetics.common import get_C_planet

    R = 6.371e6
    r_edges_cmb_first = np.array([0.0, 0.5 * R, 0.8 * R, R])
    rho_cmb_first = np.array([9000.0, 5000.0, 3000.0])
    r0, r1 = r_edges_cmb_first[:-1], r_edges_cmb_first[1:]
    expected_C = (8 * np.pi / 3.0) * np.sum(rho_cmb_first * (r1**5 - r0**5) / 5.0)
    M = np.sum(rho_cmb_first * (4.0 / 3.0 * np.pi * (r1**3 - r0**3)))

    interior = Interior_t(nlev_b=4)
    interior.radius = r_edges_cmb_first[::-1].copy()
    interior.density = rho_cmb_first[::-1].copy()
    # Zero-width injected core segment (see the two tests above); set so
    # the config.interior_struct fallback is never reached.
    hf_row: dict = {'M_int': M, 'R_int': R, 'core_density': 0.0}
    cfg = SimpleNamespace(interior_energetics=SimpleNamespace(module='dummy'))

    get_C_planet(hf_row, cfg, interior)

    assert hf_row['C_int'] == pytest.approx(-expected_C, rel=1e-12)
    assert hf_row['C_int'] < 0.0


@pytest.mark.physics_invariant
def test_get_c_planet_falls_back_to_config_core_density_when_hf_row_lacks_it(caplog):
    """When hf_row carries no ``'core_density'`` key at all (e.g. no
    interior_struct backend has written one yet), ``get_C_planet`` falls
    back to ``config.interior_struct.core_density`` and logs a warning
    naming the substitution, rather than raising a ``KeyError`` or silently
    treating the core as massless.

    Here the injected core segment has real width (``interior.radius``
    starts above 0), so the fallback density actually enters the integral
    and is not the inert edge case the other ``get_C_planet`` tests pin to.
    """
    from types import SimpleNamespace

    from proteus.interior_energetics.common import get_C_planet

    R_core, R = 3.0e6, 6.371e6
    rho_core, rho_mantle = 9000.0, 4500.0
    interior = Interior_t(nlev_b=2)
    interior.radius = np.array([R_core, R])
    interior.density = np.array([rho_mantle])

    M_core = (4.0 / 3.0) * np.pi * R_core**3 * rho_core
    M_mantle = (4.0 / 3.0) * np.pi * (R**3 - R_core**3) * rho_mantle
    hf_row: dict = {'M_int': M_core + M_mantle, 'R_int': R}  # no 'core_density' key
    cfg = SimpleNamespace(
        interior_energetics=SimpleNamespace(module='aragog'),
        interior_struct=SimpleNamespace(core_density=rho_core),
    )

    with caplog.at_level('WARNING'):
        get_C_planet(hf_row, cfg, interior)

    expected = (8.0 * np.pi / 15.0) * (rho_core * R_core**5 + rho_mantle * (R**5 - R_core**5))
    assert hf_row['C_int'] == pytest.approx(expected, rel=1e-12)
    assert any('core_density not found' in rec.message for rec in caplog.records)
    # Discrimination: treating the core as massless (rho_core = 0) instead
    # of using the config fallback moves C_int well outside tolerance.
    massless_core = (8.0 * np.pi / 15.0) * (0.0 + rho_mantle * (R**5 - R_core**5))
    assert abs(hf_row['C_int'] - massless_core) > 1e-6 * expected


def test_interior_t_starts_with_tau_drain_cap_invalid():
    """A new Interior_t has no valid Aragog top-cell drain cap, so run_interior keeps the
    tmagma post-step clip until next_step sets the flag."""
    first = Interior_t(50)
    assert first._tau_drain_cap_valid is False
    first._tau_drain_cap_valid = True
    assert Interior_t(50)._tau_drain_cap_valid is False


# ============================================================================
# Shared interior physics helpers
# ============================================================================
# Earth-scale mantle shell and melting curve reused by the melting-curve tests.
_R_INT = 6.371e6  # m
_R_CORE = 3.4e6  # m
_TMP_SOL = 1500.0  # K
_TMP_LIQ = 2500.0  # K


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_solidification_radius_retreats_monotonically_as_the_mantle_warms():
    """The crystallisation front sweeps from the surface to the core with heat.

    Boundedness: the front never leaves the mantle shell. Monotonicity: it
    moves inward with rising temperature, with no reversal anywhere across the
    mushy zone.
    """
    temps = np.linspace(_TMP_SOL - 100.0, _TMP_LIQ + 100.0, 25)
    radii = [solidification_radius(t, _TMP_SOL, _TMP_LIQ, _R_INT, _R_CORE) for t in temps]

    assert radii[0] == pytest.approx(_R_INT, rel=1e-12)
    assert radii[-1] == pytest.approx(_R_CORE, rel=1e-12)
    assert all(_R_CORE - 1e-6 <= r <= _R_INT + 1e-6 for r in radii)
    assert all(later <= earlier for earlier, later in zip(radii, radii[1:]))

    # Discrimination against a front linear in radius rather than volume: at the
    # midpoint of the melting curve 4.89e6 m rather than 5.13e6 m.
    midpoint = solidification_radius(2000.0, _TMP_SOL, _TMP_LIQ, _R_INT, _R_CORE)
    linear_guess = _R_INT - 0.5 * (_R_INT - _R_CORE)
    assert midpoint == pytest.approx(
        (_R_INT**3 - 0.5 * (_R_INT**3 - _R_CORE**3)) ** (1.0 / 3.0), rel=1e-12
    )
    assert abs(midpoint - linear_guess) > 1.0e5


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_d_solidification_radius_dT_matches_a_finite_difference():
    """The analytic front derivative agrees with a central difference.

    Cross-checks the chain rule against a numerical derivative of
    solidification_radius itself, at three points inside the mushy zone. The
    derivative is negative everywhere: heating retreats the front inward.
    """
    for tmp in (1700.0, 2000.0, 2300.0):
        analytic = d_solidification_radius_dT(tmp, _TMP_SOL, _TMP_LIQ, _R_INT, _R_CORE)
        step = 1e-3
        numeric = (
            solidification_radius(tmp + step, _TMP_SOL, _TMP_LIQ, _R_INT, _R_CORE)
            - solidification_radius(tmp - step, _TMP_SOL, _TMP_LIQ, _R_INT, _R_CORE)
        ) / (2.0 * step)

        assert analytic == pytest.approx(numeric, rel=1e-6)
        # Sign guard: the finite difference alone misses a sign flipped in both
        # implementations, which would move the front outward on heating.
        assert analytic < 0.0

    # Degenerate melting curve has no gradient to report.
    assert d_solidification_radius_dT(2000.0, 2500.0, 2500.0, _R_INT, _R_CORE) == pytest.approx(
        0.0, abs=1e-30
    )


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_melt_fraction_linear_is_bounded_and_handles_a_degenerate_curve():
    """Melt fraction stays within [0, 1] and never divides by a zero range.

    A solidus equal to the liquidus is a legal post-construction state (the
    config validator guards the constructor, not later mutation), so the
    helper must fall back to a step function rather than raising.
    """
    assert melt_fraction_linear(1000.0, _TMP_SOL, _TMP_LIQ) == pytest.approx(0.0, abs=1e-12)
    assert melt_fraction_linear(3000.0, _TMP_SOL, _TMP_LIQ) == pytest.approx(1.0, rel=1e-12)
    assert melt_fraction_linear(2000.0, _TMP_SOL, _TMP_LIQ) == pytest.approx(0.5, rel=1e-12)

    # Degenerate curve: a step at the shared temperature, still bounded.
    assert melt_fraction_linear(2600.0, 2500.0, 2500.0) == pytest.approx(1.0, rel=1e-12)
    assert melt_fraction_linear(2400.0, 2500.0, 2500.0) == pytest.approx(0.0, abs=1e-12)


def test_layer_snapshot_uses_the_file_after_the_redox_append(tmp_path, caplog):
    """The layer record belongs to the file with the redox profile already in it."""
    from proteus.interior_chem.redox import update_melt_redox
    from proteus.interior_energetics.common import finish_snapshot
    from tests.interior_chem.test_redox import (
        _make_int_snapshot,
        _make_interior,
        _snapshot_config,
    )

    config = _snapshot_config('aragog')
    config.outgas.trap_mode = 'layers'
    interior = _make_interior()
    row = {'T_magma': 2200.0, 'Time': 884.7}
    dirs = {'output': str(tmp_path)}
    path = tmp_path / 'data' / '884p700_int.nc'
    path.parent.mkdir()
    _make_int_snapshot(str(path), interior.phi.size)
    size = path.stat().st_size
    update_melt_redox(interior, row, config)
    finish_snapshot(config, dirs, row['Time'], interior, row)
    st = path.stat()
    assert st.st_size > size
    assert interior.trap_snapshot[2:4] == (st.st_size, st.st_mtime_ns)

    path.unlink()
    config.planet.fO2_source = 'user_constant'
    finish_snapshot(config, dirs, row['Time'], interior, row)
    assert interior.trap_snapshot is None
    assert str(path) in caplog.text
