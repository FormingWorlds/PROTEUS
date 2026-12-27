"""
Unit tests for proteus.atmos_chem.dummy module.

Parameterized atmospheric chemistry without a kinetics solver. Generates
vertical mixing ratio profiles for ~17 species with altitude-dependent
structure (cold trap, photolysis layer, well-mixed background).

Physics tested:
- Well-mixed parent species below photolysis level
- H2O cold trap via Clausius-Clapeyron
- Photolysis product increase toward TOA
- VMR normalization (sum to 1 at each level)
- CSV output format matches VULCAN convention
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from proteus.atmos_chem.dummy import _ALL_SPECIES, _build_profiles, run_dummy_chem

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _make_hf_row(
    T_magma=3000.0,
    P_surf=100.0,
    gravity=9.81,
    H2O_vmr=0.9,
    CO2_vmr=0.08,
    N2_vmr=0.01,
    H2_vmr=0.005,
    CH4_vmr=0.005,
):
    """Build a minimal hf_row for dummy chemistry tests."""
    hf_row = {
        'T_magma': T_magma,
        'T_surf': T_magma,
        'P_surf': P_surf,
        'gravity': gravity,
        'atm_kg_per_mol': 0.018,
        'Time': 1e6,
        'H2O_vmr': H2O_vmr,
        'CO2_vmr': CO2_vmr,
        'N2_vmr': N2_vmr,
        'H2_vmr': H2_vmr,
        'CO_vmr': 0.0,
        'CH4_vmr': CH4_vmr,
        'SO2_vmr': 0.0,
        'S2_vmr': 0.0,
        'H2S_vmr': 0.0,
        'NH3_vmr': 0.0,
        'O2_vmr': 0.0,
    }
    return hf_row


def _make_config():
    config = MagicMock()
    config.atmos_clim.p_top = 1e-6
    return config


@pytest.mark.unit
def test_dummy_chem_profile_shape():
    """Output has correct number of levels and species."""
    hf_row = _make_hf_row()
    config = _make_config()
    result = _build_profiles(hf_row, config, num_levels=50)

    assert result['tmp'].shape == (50,)
    assert result['p'].shape == (50,)
    assert result['z'].shape == (50,)
    assert result['Kzz'].shape == (50,)
    for sp in _ALL_SPECIES:
        assert sp in result, f'Missing species {sp}'
        assert result[sp].shape == (50,)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_dummy_chem_vmr_normalization():
    """VMRs sum to 1.0 at every level (mass-fraction closure)."""
    hf_row = _make_hf_row()
    config = _make_config()
    result = _build_profiles(hf_row, config, num_levels=50)

    total = np.zeros(50)
    for sp in _ALL_SPECIES:
        total += result[sp]

    np.testing.assert_allclose(total, 1.0, atol=1e-10)
    # Boundedness invariant: every species VMR must lie in [0, 1] at every
    # level. A regression that produced a normalised total of 1 via a
    # negative-and-positive cancellation (e.g. signed photolysis product)
    # would pass the closure check above but fail this bound.
    for sp in _ALL_SPECIES:
        assert np.all(result[sp] >= 0.0), f'{sp} went negative'
        assert np.all(result[sp] <= 1.0 + 1e-12), f'{sp} exceeded unit fraction'


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_dummy_chem_h2o_cold_trap():
    """H2O VMR limited by Clausius-Clapeyron in the cold stratosphere.

    Use low T_surf (300 K) so the stratosphere (~200 K) has P_sat
    much smaller than P_total at intermediate pressures, and the
    cold trap suppresses H2O by orders of magnitude.
    """
    hf_row = _make_hf_row(
        T_magma=300.0,
        P_surf=1.0,
        H2O_vmr=0.5,
        CO2_vmr=0.3,
        N2_vmr=0.1,
        H2_vmr=0.05,
        CH4_vmr=0.05,
    )
    config = _make_config()
    result = _build_profiles(hf_row, config, num_levels=50)

    h2o = result['H2O']
    # Find minimum H2O in the column (cold trap minimum, not at TOA/surface)
    h2o_min = np.min(h2o)
    h2o_surf = h2o[-1]
    # Cold trap should suppress H2O by at least 10x relative to surface
    assert h2o_min < 0.1 * h2o_surf, (
        f'Cold trap should suppress H2O: min={h2o_min:.4e} vs surface={h2o_surf:.4e}'
    )
    # Boundedness invariant: the minimum H2O must occur strictly above the
    # surface index (the cold trap is in the upper troposphere, not at
    # ground level). A regression that applied saturation TO the surface
    # (broken Clausius-Clapeyron threshold) would put the minimum at
    # index -1 and fail this discriminator.
    h2o_min_idx = int(np.argmin(h2o))
    assert h2o_min_idx < len(h2o) - 1, (
        f'Cold trap minimum at surface index ({h2o_min_idx}); should be above'
    )


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_dummy_chem_photolysis_products():
    """Photolysis products (O, OH, H) increase toward TOA. The exponential
    factor exp(-P/P_photo) damps to ~0 at the surface (high P) and rises
    toward 1 at TOA (low P), so the TOA-vs-surface ratio must be large.
    """
    hf_row = _make_hf_row()
    config = _make_config()
    result = _build_profiles(hf_row, config, num_levels=50)

    for product in ('O', 'OH', 'H'):
        vmr = result[product]
        # Should be higher at TOA than at surface
        assert vmr[0] > vmr[-1], f'{product} should increase toward TOA'
        # Positivity + scale invariant: the photolysis factor is
        # exp(-P_surf / P_photo) where P_surf >> P_photo, so the surface
        # VMR must be many orders of magnitude smaller than the TOA value.
        # A regression that swapped the sign of the exponent (decreasing
        # with altitude) would also satisfy vmr[0] > vmr[-1] only if the
        # parent surface VMR happened to dominate; pin a large ratio so
        # that bug class is rejected.
        assert vmr[0] > 0.0, f'{product} must be positive at TOA'
        assert vmr[0] > 100.0 * max(vmr[-1], 1e-300), (
            f'{product} TOA/surface ratio too small for exp(-P/P_photo) law'
        )


@pytest.mark.unit
def test_dummy_chem_pressure_ordering():
    """Pressure increases from TOA (index 0) to surface (index -1)."""
    hf_row = _make_hf_row()
    config = _make_config()
    result = _build_profiles(hf_row, config, num_levels=50)

    p = result['p']
    assert p[0] < p[-1], 'TOA pressure should be less than surface'
    assert np.all(np.diff(p) > 0), 'Pressure must increase monotonically'


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_dummy_chem_altitude_ordering():
    """Altitude decreases monotonically from TOA (index 0) to surface
    (index -1). Monotonicity is the discriminating property: an endpoint
    check alone would also pass for an oscillating altitude profile that
    happens to satisfy z[0] > z[-1].
    """
    hf_row = _make_hf_row()
    config = _make_config()
    result = _build_profiles(hf_row, config, num_levels=50)

    z = result['z']
    assert z[0] > z[-1], 'TOA altitude should be greater than surface'
    # Monotonicity invariant: hydrostatic integration must give z strictly
    # decreasing with index. A regression that reversed only the endpoints
    # (or that produced a non-monotonic profile from a sign error in
    # `dz = H * log(p[i+1]/p[i])`) would fail this stricter check.
    assert np.all(np.diff(z) < 0), 'altitude must decrease monotonically'


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_dummy_chem_no_negative_vmrs():
    """No species should have negative VMR at any level (positivity
    invariant on a volume mixing ratio).
    """
    hf_row = _make_hf_row()
    config = _make_config()
    result = _build_profiles(hf_row, config, num_levels=50)

    for sp in _ALL_SPECIES:
        assert np.all(result[sp] >= 0), f'{sp} has negative VMR'
    # Discrimination: a regression that returned an all-zero profile would
    # trivially satisfy the >= 0 bound; pin the sum-of-all-species at the
    # surface to ~1 so an empty-profile bug is caught here.
    surface_sum = sum(result[sp][-1] for sp in _ALL_SPECIES)
    assert surface_sum == pytest.approx(1.0, abs=1e-10), (
        f'normalization should give surface sum 1, got {surface_sum}'
    )


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_dummy_chem_zero_atmosphere():
    """Zero surface VMRs should produce zero profiles without crashing.

    Edge case: a divide-by-zero in the normalization step (total == 0) is
    the most likely regression. The function under test guards against
    that with `np.where(total > 0, ...)`, so the species profiles must
    be cleanly zero AND the temperature / pressure grids must still be
    populated at the requested resolution.
    """
    hf_row = _make_hf_row(H2O_vmr=0, CO2_vmr=0, N2_vmr=0, H2_vmr=0, CH4_vmr=0)
    config = _make_config()
    result = _build_profiles(hf_row, config, num_levels=30)

    for sp in _ALL_SPECIES:
        np.testing.assert_allclose(result[sp], 0.0, atol=1e-12, err_msg=f'{sp} should be zero')
    # Discrimination: a regression that returned early (or short-circuited
    # the whole function) on all-zero VMR input would also pass the
    # species-zero check above by producing empty arrays. Pin that the
    # T / P / z / Kzz grids are still populated at the requested length
    # and that T and P are strictly positive everywhere.
    assert result['tmp'].shape == (30,) and result['p'].shape == (30,)
    assert np.all(result['tmp'] > 0.0) and np.all(result['p'] > 0.0)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_dummy_chem_writes_subyear_named_csv(tmp_path):
    """run_dummy_chem writes offchem/dummy_<time>.csv with the sub-year time
    token, in the VULCAN-compatible column layout, with positive pressures
    and mixing ratios that sum to 1 on every level.

    t = 12.32 yr resolves the sub-year token ('12p320') against the old
    whole-year name ('dummy_12.csv') and the fixed name ('dummy.csv').
    """
    import pandas as pd

    hf_row = _make_hf_row()
    hf_row['Time'] = 12.32
    dirs = {'output': str(tmp_path)}

    assert run_dummy_chem(dirs, _make_config(), hf_row) is True

    offchem = tmp_path / 'offchem'
    assert sorted(f.name for f in offchem.iterdir()) == ['dummy_12p320.csv']
    df = pd.read_csv(offchem / 'dummy_12p320.csv', delimiter=r'\s+')
    assert list(df.columns[:4]) == ['tmp', 'p', 'z', 'Kzz']
    assert len(df) == 50
    assert np.all(df['p'] > 0.0) and np.all(df['tmp'] > 0.0)
    vmr_sum = df[[sp for sp in _ALL_SPECIES]].sum(axis=1).to_numpy()
    np.testing.assert_allclose(vmr_sum, 1.0, rtol=1e-6)  # file holds 9 significant digits


@pytest.mark.unit
def test_dummy_chem_keeps_other_snapshots_in_offchem(tmp_path):
    """Two snapshots in a row both stay on disk: the backend no longer clears
    the offchem folder, which the wrapper does once per sequence.

    A file left by another snapshot must survive, and the first call must
    create the folder when it does not exist yet.
    """
    dirs = {'output': str(tmp_path)}
    config = _make_config()
    assert not (tmp_path / 'offchem').exists()

    for time in (0.5, 2000.0):
        hf_row = _make_hf_row()
        hf_row['Time'] = time
        assert run_dummy_chem(dirs, config, hf_row) is True

    names = sorted(f.name for f in (tmp_path / 'offchem').iterdir())
    assert names == ['dummy_0p500.csv', 'dummy_2000p000.csv']


@pytest.mark.physics_invariant
def test_the_cold_trap_limits_the_true_pressure_of_water_in_sulfur_vapour():
    """With S3 to S8, less water fits into the gas: its true pressure counts all molecules.

    The gas has 0.4 model moles of S2 per mole. In the cold trap at 350 K all sulfur is S8, and
    0.7 true moles are left; at the magma temperature of 1500 K, 0.98. The mixing ratio of water
    to S2 falls by the factor of its own level, not by that of the outgassing.
    """
    pytest.importorskip('calliope.sulfur')
    from proteus.outgas.sulfur_vapour import split

    row = _make_hf_row(
        T_magma=1500.0,
        P_surf=100.0,
        H2O_vmr=0.5,
        CO2_vmr=0.0,
        N2_vmr=0.1,
        H2_vmr=0.0,
        CH4_vmr=0.0,
    ) | {'S2_vmr': 0.4, 'T_surf': 700.0}
    config = _make_config()
    config.outgas.sulfur_vapour = False
    off = _build_profiles(row, config)
    config.outgas.sulfur_vapour = True
    on = _build_profiles(row, config)
    n = np.array([split(0.4, p / 1e5, T)[0] for p, T in zip(off['p'], off['tmp'])])
    trap = np.flatnonzero(np.isclose(off['tmp'], 350.0) & (off['H2O'] < 0.4) & (off['p'] > 1e4))
    assert len(trap) > 2 and split(0.4, 100.0, 1500.0)[0] > 0.95
    ratio = (on['H2O'] / on['S2'])[trap] / (off['H2O'] / off['S2'])[trap]
    np.testing.assert_allclose(ratio, n[trap], rtol=1e-3)  # photolysis takes from both alike
    assert np.max(ratio) < 0.75
    np.testing.assert_allclose(sum(on[s] for s in _ALL_SPECIES), 1.0, rtol=1e-12)
