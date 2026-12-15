"""
Unit tests for proteus.observe.common module

This module provides utilities for reading transit and eclipse spectra:
- get_transit_fpath(): Construct filepath to transit spectrum file
- get_eclipse_fpath(): Construct filepath to eclipse spectrum file
- read_transit(): Load transit spectrum data from CSV
- read_eclipse(): Load eclipse spectrum data from CSV

Physics tested:
- File path construction for observation output files
- CSV reading with whitespace-delimited format
- Error handling for missing spectrum files
- Data structure validation (column presence, data types)

Related documentation:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
- docs/Explanations/test_framework.md: Test tiers, physics invariants, and quality rules

Mocking strategy:
- Use tmp_path fixture for temporary file creation
- Mock file I/O with actual CSV creation in temp directories
"""

from __future__ import annotations

import pandas as pd
import pytest

from proteus.observe.common import (
    OBS_SOURCES,
    get_eclipse_fpath,
    get_transit_fpath,
    read_eclipse,
    read_transit,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.unit
def test_get_transit_fpath_outgas():
    """
    Test get_transit_fpath constructs correct filepath for outgas source.

    Physics: Transit spectra from volatile outgassing calculations stored
    with 'outgas' label in filename for traceability.
    """
    outdir = '/tmp/output'
    source = 'outgas'
    stage = 'initial'

    fpath = get_transit_fpath(outdir, source, stage)

    assert fpath == '/tmp/output/observe/transit_outgas_initial.csv'
    assert 'transit' in fpath
    assert source in fpath
    assert stage in fpath


@pytest.mark.unit
def test_get_transit_fpath_profile():
    """
    Test get_transit_fpath constructs correct filepath for profile source.

    Physics: Transit spectra from atmospheric profiles (e.g., JANUS output)
    stored with 'profile' label in filename.
    """
    outdir = '/tmp/output'
    source = 'profile'
    stage = 'final'

    fpath = get_transit_fpath(outdir, source, stage)

    assert fpath == '/tmp/output/observe/transit_profile_final.csv'
    assert 'profile' in fpath


@pytest.mark.unit
def test_get_eclipse_fpath_offchem():
    """
    Test get_eclipse_fpath constructs correct filepath for offchem source.

    Physics: Eclipse spectra from offline chemistry calculations stored
    with 'offchem' label in filename.
    """
    outdir = '/tmp/output'
    source = 'offchem'
    stage = 'composition'

    fpath = get_eclipse_fpath(outdir, source, stage)

    assert fpath == '/tmp/output/observe/eclipse_offchem_composition.csv'
    assert 'eclipse' in fpath
    assert 'offchem' in fpath


@pytest.mark.unit
def test_read_transit_success(tmp_path):
    """
    Test read_transit successfully reads transit spectrum CSV.

    Physics: Transit spectra contain wavelength vs. transmission data
    used for atmospheric characterization and exoplanet detection.
    Earth-like example: transmission features from H2O and O2.
    """
    # Create fake transit spectrum file
    outdir = str(tmp_path / 'output')
    observe_dir = tmp_path / 'output' / 'observe'
    observe_dir.mkdir(parents=True)

    csv_file = observe_dir / 'transit_outgas_initial.csv'
    # Match real PRT output format: tab-delimited, columns are
    # Wavelength/um, None/ppm, then per-gas contributions in ppm.
    csv_content = 'Wavelength/um\tNone/ppm\tH2O/ppm\n'
    csv_content += '5.00000000e-01\t1.20000000e+02\t1.10000000e+02\n'
    csv_content += '1.00000000e+00\t1.50000000e+02\t1.40000000e+02\n'
    csv_content += '2.00000000e+00\t1.80000000e+02\t1.70000000e+02\n'
    csv_content += '5.00000000e+00\t2.00000000e+02\t1.90000000e+02\n'
    csv_file.write_text(csv_content)

    # Read transit spectrum
    result = read_transit(outdir, 'outgas', 'initial')

    # Verify DataFrame structure
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 4  # 4 wavelength points
    assert 'Wavelength/um' in result.columns
    assert 'None/ppm' in result.columns
    assert 'H2O/ppm' in result.columns
    assert result['Wavelength/um'].iloc[0] == pytest.approx(0.5, rel=1e-5)


@pytest.mark.unit
def test_read_eclipse_success(tmp_path):
    """
    Test read_eclipse successfully reads eclipse spectrum CSV.

    Physics: Eclipse spectra contain wavelength vs. brightness data
    capturing thermal emission and reflected light from exoplanet.
    Venus-like example: strong thermal continuum in infrared.
    """
    # Create fake eclipse spectrum file
    outdir = str(tmp_path / 'output')
    observe_dir = tmp_path / 'output' / 'observe'
    observe_dir.mkdir(parents=True)

    csv_file = observe_dir / 'eclipse_profile_final.csv'
    # Match real PRT output format: tab-delimited, columns are
    # Wavelength/um, None/ppm, then per-gas contributions in ppm.
    csv_content = 'Wavelength/um\tNone/ppm\tCO2/ppm\n'
    csv_content += '1.00000000e+00\t1.50000000e+01\t1.40000000e+01\n'
    csv_content += '2.00000000e+00\t2.50000000e+01\t2.30000000e+01\n'
    csv_content += '5.00000000e+00\t3.50000000e+01\t3.20000000e+01\n'
    csv_content += '1.00000000e+01\t3.00000000e+01\t2.80000000e+01\n'
    csv_file.write_text(csv_content)

    # Read eclipse spectrum
    result = read_eclipse(outdir, 'profile', 'final')

    # Verify DataFrame structure
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 4
    assert 'Wavelength/um' in result.columns
    assert 'None/ppm' in result.columns
    assert 'CO2/ppm' in result.columns


@pytest.mark.unit
def test_read_transit_file_not_found(tmp_path):
    """
    Test read_transit raises FileNotFoundError when file doesn't exist.

    Physics: If observation module is disabled or hasn't been run yet,
    transit spectrum files will not exist in output directory.
    """
    outdir = str(tmp_path / 'empty_output')  # Non-existent directory

    with pytest.raises(FileNotFoundError, match='Transit spectrum file') as excinfo:
        read_transit(outdir, 'outgas', 'initial')
    # Identity guard: the error message must name the missing file path
    # so the operator can find the gap. A regression that emitted a
    # generic 'Transit spectrum file' literal without interpolation
    # would match the regex but lose the diagnostic.
    assert 'outgas' in str(excinfo.value)
    assert 'initial' in str(excinfo.value)
    # Discrimination: writing the expected file with a single row must
    # let the read complete normally on the same source/stage. This
    # rules out a regression that hard-raises FileNotFoundError on
    # every input.
    observe_dir = tmp_path / 'empty_output' / 'observe'
    observe_dir.mkdir(parents=True)
    csv_file = observe_dir / 'transit_outgas_initial.csv'
    csv_file.write_text('Wavelength/um\tNone/ppm\n1.0\t100.0\n')
    result = read_transit(outdir, 'outgas', 'initial')
    assert len(result) == 1


@pytest.mark.unit
def test_read_eclipse_file_not_found(tmp_path):
    """
    Test read_eclipse raises FileNotFoundError when file doesn't exist.

    Physics: Eclipse spectra depend on successful observation calculation;
    missing file indicates module not run or calculation failed.
    """
    outdir = str(tmp_path / 'empty_output')  # Non-existent directory

    with pytest.raises(FileNotFoundError, match='Eclipse spectrum file') as excinfo:
        read_eclipse(outdir, 'offchem', 'composition')
    # Identity guard: the error message must name source+stage so the
    # operator can identify which spectrum file is missing.
    assert 'offchem' in str(excinfo.value)
    assert 'composition' in str(excinfo.value)
    # Discrimination: writing the expected file lets the read complete
    # normally. Rules out a regression that hard-raises on every input.
    observe_dir = tmp_path / 'empty_output' / 'observe'
    observe_dir.mkdir(parents=True)
    csv_file = observe_dir / 'eclipse_offchem_composition.csv'
    csv_file.write_text('Wavelength/um\tNone/ppm\n1.0\t10.0\n')
    result = read_eclipse(outdir, 'offchem', 'composition')
    assert len(result) == 1


@pytest.mark.unit
def test_obs_sources_constant():
    """
    Test OBS_SOURCES constant contains expected observation source types.

    Physics: Three standard sources of atmospheric/spectral data:
    - outgas: Volatile composition from outgassing module
    - profile: Atmospheric structure from climate/convection modules
    - offchem: Chemical composition from offline chemistry module
    """
    assert OBS_SOURCES == ('outgas', 'profile', 'offchem')
    assert len(OBS_SOURCES) == 3
    assert 'outgas' in OBS_SOURCES
    assert 'profile' in OBS_SOURCES
    assert 'offchem' in OBS_SOURCES


# ============================================================================
# Test proteus.observe.wrapper module
# ============================================================================


@pytest.mark.unit
def test_calc_synthetic_spectra_dummy_atmos_skips_profile():
    """
    Test calc_synthetic_spectra skips 'profile' source when atmosphere is dummy.

    Physics: Dummy atmospheric model has no detailed structure, so
    'profile' based spectra cannot be computed. Only outgas and offchem
    are available.
    """
    from unittest.mock import MagicMock, patch

    from proteus.observe.wrapper import calc_synthetic_spectra

    # Create mock config with dummy atmos_clim but valid other modules
    config = MagicMock()
    config.observe.module = 'petitRADTRANS'
    config.observe.source = 'all'
    config.observe.spectrum_type = 'both'
    config.atmos_clim.module = 'dummy'  # Use dummy atmospheric model
    config.atmos_chem.module = 'vulcan'  # Chemistry enabled

    hf_row = {'Time': 0.0}

    with (
        patch('proteus.observe.petitRADTRANS.transit_depth') as mock_transit,
        patch('proteus.observe.petitRADTRANS.eclipse_depth') as mock_eclipse,
    ):
        calc_synthetic_spectra(hf_row, config, {'fwl': '/tmp/fwl/', 'output': '/tmp/output'})

        # Should process 'outgas' and 'offchem' but skip 'profile'
        # Two sources processed: outgas and offchem
        # Each gets transit and eclipse calculations
        assert mock_transit.call_count == 2  # outgas, offchem
        assert mock_eclipse.call_count == 2  # outgas, offchem


@pytest.mark.unit
def test_calc_synthetic_spectra_no_chemistry_skips_offchem():
    """
    Test calc_synthetic_spectra skips 'offchem' source when chemistry is disabled.

    Physics: Offline chemistry module is disabled (None), so 'offchem'
    based spectra cannot be computed. Only outgas and profile sources
    are processed.
    """
    from unittest.mock import MagicMock, patch

    from proteus.observe.wrapper import calc_synthetic_spectra

    # Create mock config with chemistry disabled
    config = MagicMock()
    config.observe.module = 'petitRADTRANS'
    config.observe.source = 'all'
    config.observe.spectrum_type = 'both'
    config.atmos_clim.module = 'janus'  # Detailed atmospheric model
    config.atmos_chem.module = None  # Chemistry disabled

    hf_row = {'Time': 0.0}

    with (
        patch('proteus.observe.petitRADTRANS.transit_depth') as mock_transit,
        patch('proteus.observe.petitRADTRANS.eclipse_depth') as mock_eclipse,
    ):
        calc_synthetic_spectra(hf_row, config, {'fwl': '/tmp/fwl/', 'output': '/tmp/output'})

        # Should process 'outgas' and 'profile' but skip 'offchem'
        assert mock_transit.call_count == 2  # outgas, profile
        assert mock_eclipse.call_count == 2  # outgas, profile


@pytest.mark.unit
def test_calc_synthetic_spectra_all_sources_available():
    """
    Test calc_synthetic_spectra processes all sources when all modules enabled.

    Physics: All three sources (outgas, profile, offchem) available when
    detailed atmosphere model and offline chemistry are both enabled.
    """
    from unittest.mock import MagicMock, patch

    from proteus.observe.wrapper import calc_synthetic_spectra

    # Create mock config with all modules enabled
    config = MagicMock()
    config.observe.module = 'petitRADTRANS'
    config.observe.source = 'all'
    config.observe.spectrum_type = 'both'
    config.atmos_clim.module = 'janus'  # Detailed model
    config.atmos_chem.module = 'vulcan'  # Chemistry enabled

    hf_row = {'Time': 100.0}

    with (
        patch('proteus.observe.petitRADTRANS.transit_depth') as mock_transit,
        patch('proteus.observe.petitRADTRANS.eclipse_depth') as mock_eclipse,
    ):
        calc_synthetic_spectra(hf_row, config, {'fwl': '/tmp/fwl/', 'output': '/tmp/output'})

        # All three sources: outgas, profile, offchem
        assert mock_transit.call_count == 3
        assert mock_eclipse.call_count == 3


@pytest.mark.unit
def test_calc_synthetic_spectra_single_selected_source_only():
    """
    Test calc_synthetic_spectra runs only the explicitly selected source.

    Physics: Users can request one source (e.g., offchem) instead of
    synthesizing all three source types.
    """
    from unittest.mock import MagicMock, patch

    from proteus.observe.wrapper import calc_synthetic_spectra

    config = MagicMock()
    config.observe.module = 'petitRADTRANS'
    config.observe.source = 'offchem'
    config.observe.spectrum_type = 'both'
    config.atmos_clim.module = 'janus'
    config.atmos_chem.module = 'vulcan'

    hf_row = {'Time': 100.0}

    with (
        patch('proteus.observe.petitRADTRANS.transit_depth') as mock_transit,
        patch('proteus.observe.petitRADTRANS.eclipse_depth') as mock_eclipse,
    ):
        calc_synthetic_spectra(hf_row, config, {'fwl': '/tmp/fwl/', 'output': '/tmp/output'})

        assert mock_transit.call_count == 1
        assert mock_eclipse.call_count == 1
        assert mock_transit.call_args.args[2] == 'offchem'
        assert mock_eclipse.call_args.args[2] == 'offchem'


@pytest.mark.unit
def test_calc_synthetic_spectra_transit_only_selected_source():
    """
    Test calc_synthetic_spectra can generate transit-only spectra.

    Physics: observe.spectrum_type='transit' should compute only transit
    depth for the configured source and skip eclipse synthesis.
    """
    from unittest.mock import MagicMock, patch

    from proteus.observe.wrapper import calc_synthetic_spectra

    config = MagicMock()
    config.observe.module = 'petitRADTRANS'
    config.observe.source = 'profile'
    config.observe.spectrum_type = 'transit'
    config.atmos_clim.module = 'janus'
    config.atmos_chem.module = 'vulcan'

    hf_row = {'Time': 100.0}

    with (
        patch('proteus.observe.petitRADTRANS.transit_depth') as mock_transit,
        patch('proteus.observe.petitRADTRANS.eclipse_depth') as mock_eclipse,
    ):
        calc_synthetic_spectra(hf_row, config, {'fwl': '/tmp/fwl/', 'output': '/tmp/output'})

        assert mock_transit.call_count == 1
        assert mock_eclipse.call_count == 0
        assert mock_transit.call_args.args[2] == 'profile'


@pytest.mark.unit
def test_calc_synthetic_spectra_eclipse_only_selected_source():
    """
    Test calc_synthetic_spectra can generate eclipse-only spectra.

    Physics: observe.spectrum_type='eclipse' should compute only eclipse
    depth for the configured source and skip transit synthesis.
    """
    from unittest.mock import MagicMock, patch

    from proteus.observe.wrapper import calc_synthetic_spectra

    config = MagicMock()
    config.observe.module = 'petitRADTRANS'
    config.observe.source = 'outgas'
    config.observe.spectrum_type = 'eclipse'
    config.atmos_clim.module = 'janus'
    config.atmos_chem.module = 'vulcan'

    hf_row = {'Time': 100.0}

    with (
        patch('proteus.observe.petitRADTRANS.transit_depth') as mock_transit,
        patch('proteus.observe.petitRADTRANS.eclipse_depth') as mock_eclipse,
    ):
        calc_synthetic_spectra(hf_row, config, {'fwl': '/tmp/fwl/', 'output': '/tmp/output'})

        assert mock_transit.call_count == 0
        assert mock_eclipse.call_count == 1
        assert mock_eclipse.call_args.args[2] == 'outgas'


@pytest.mark.unit
def test_calc_synthetic_spectra_invalid_synthesis_module():
    """
    Test calc_synthetic_spectra raises ValueError for invalid synthesis module.

    Physics: Only 'petitRADTRANS' is currently supported for synthetic spectrum
    generation. Invalid module names should fail gracefully.
    """
    from unittest.mock import MagicMock, patch

    from proteus.observe.wrapper import calc_synthetic_spectra

    config = MagicMock()
    config.observe.module = 'unknown_module'  # Invalid
    config.observe.source = 'outgas'
    config.observe.spectrum_type = 'both'
    config.atmos_clim.module = 'janus'
    config.atmos_chem.module = 'vulcan'

    hf_row = {'Time': 0.0}

    with pytest.raises(ValueError, match='Unknown synthesis module') as excinfo:
        calc_synthetic_spectra(hf_row, config, {'fwl': '/tmp/fwl/', 'output': '/tmp/output'})
    # Identity guard: the error message must name the offending module
    # name so the operator sees the typo, not a generic message.
    assert 'unknown_module' in str(excinfo.value)
    # Discrimination: switching to the supported 'petitRADTRANS' module on
    # the same hf_row + config must let the call complete (with the
    # synthesis functions mocked). This rules out a regression that
    # hard-raises ValueError independent of the synthesis field.
    config.observe.module = 'petitRADTRANS'
    with (
        patch('proteus.observe.petitRADTRANS.transit_depth'),
        patch('proteus.observe.petitRADTRANS.eclipse_depth'),
    ):
        calc_synthetic_spectra(hf_row, config, {'fwl': '/tmp/fwl/', 'output': '/tmp/output'})


@pytest.mark.unit
def test_run_observe_calls_synthetic_spectra():
    """
    Test run_observe orchestrates synthetic spectrum calculation.

    Physics: run_observe is the main entry point for computing observation
    predictions. It delegates to calc_synthetic_spectra for spectrum generation.
    """
    from unittest.mock import MagicMock, patch

    from proteus.observe.wrapper import run_observe

    config = MagicMock()
    config.observe.module = 'petitRADTRANS'
    config.observe.stellar_spectrum = None
    config.atmos_clim.module = 'janus'
    config.atmos_chem.module = 'vulcan'

    hf_row = {'Time': 50.0}

    with patch('proteus.observe.wrapper.calc_synthetic_spectra') as mock_calc:
        dirs = {'fwl': '/tmp/fwl/', 'output': '/tmp/output'}
        run_observe(hf_row, config, dirs)

        # Verify calc_synthetic_spectra was called with correct arguments
        mock_calc.assert_called_once_with(hf_row, config, dirs)
        # Argument-identity guard: the call must pass through the same
        # hf_row dict object (not a copy) so downstream side effects on
        # hf_row are visible to the caller. A regression that copied
        # hf_row before dispatch would still satisfy assert_called_once_with
        # by value-equality but break the in-place mutation contract.
        passed_hf_row = mock_calc.call_args.args[0]
        assert passed_hf_row is hf_row
        # The Time field must survive the call unchanged (the orchestrator
        # does not mutate the simulation clock).
        assert passed_hf_row['Time'] == pytest.approx(50.0)


# ============================================================================
# Physics invariant: transit spectrum wavelength and depth constraints
# ============================================================================


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_read_transit_wavelengths_positive_and_monotonic(tmp_path):
    """Wavelengths in a transit spectrum must be strictly positive and
    monotonically increasing. Transit depths (in ppm) must be bounded
    in [0, 1e6] (0 to 100% of stellar disk area).

    These are physical invariants of any valid observation output:
    negative wavelength is unphysical, non-monotonic grids break
    interpolation, and transit depth > 100% is geometrically impossible.
    """
    import numpy as np

    outdir = str(tmp_path / 'output')
    observe_dir = tmp_path / 'output' / 'observe'
    observe_dir.mkdir(parents=True)

    # Realistic wavelength grid spanning UV to mid-IR
    csv_file = observe_dir / 'transit_outgas_initial.csv'
    csv_content = 'Wavelength/um\tNone/ppm\n'
    csv_content += '3.00000000e-01\t5.00000000e+01\n'
    csv_content += '5.00000000e-01\t1.20000000e+02\n'
    csv_content += '1.00000000e+00\t1.50000000e+02\n'
    csv_content += '2.00000000e+00\t1.80000000e+02\n'
    csv_content += '5.00000000e+00\t2.00000000e+02\n'
    csv_content += '1.00000000e+01\t1.60000000e+02\n'
    csv_file.write_text(csv_content)

    result = read_transit(outdir, 'outgas', 'initial')

    wl = result['Wavelength/um'].values
    depth = result['None/ppm'].values

    # Positivity: all wavelengths must be strictly positive
    assert np.all(wl > 0), 'wavelengths must be positive'
    # Monotonicity: wavelength grid must be strictly increasing
    assert np.all(np.diff(wl) > 0), 'wavelengths must be monotonically increasing'
    # Boundedness: transit depth must be non-negative and below 1e6 ppm (100%)
    assert np.all(depth >= 0), 'transit depth must be non-negative'
    assert np.all(depth <= 1e6), 'transit depth must not exceed 100% of stellar disk'
    # Scale guard: realistic hot-Jupiter depths are O(100) ppm, not O(1e5).
    # The test data spans 50-200 ppm; verify no value exceeds 1000 ppm.
    assert np.max(depth) < 1e3
