"""
Tests for proteus.utils.coupler module

This module contains comprehensive unit tests for PROTEUS coupler utility functions,
including helpfile management, state printing, lock file operations, and helper
functions for module version checking and system diagnostics.

**Test Categories**:
- Helpfile operations (creation, row extension, CSV I/O)
- Current state printing and diagnostics
- Lock file management
- Time formatting utilities
- Version validation and system information

All tests use mocked external dependencies (file I/O, subprocess calls) to ensure
fast execution (target: <100ms per test). See docs/How-to/testing.md for test
infrastructure guidelines.

Fixtures from conftest.py:
- earth_params, ultra_hot_params, intermediate_params: Physical test scenarios
- tmp_config_paths: Temporary configuration file paths
"""

from __future__ import annotations

import contextlib
import errno
import io
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback
import types
from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

import proteus.utils.coupler as coupler_mod
from proteus.utils import archive
from proteus.utils.constants import element_list, vol_list
from proteus.utils.coupler import (
    _DRIFT_REPORT_LIMIT,
    _POSTPROCESSING_FIXED_KEYS,
    CreateHelpfileFromDict,
    CreateLockFile,
    ExtendHelpfile,
    GetHelpfileCoreKeys,
    GetHelpfileDiagnosticKeys,
    GetHelpfileKeys,
    GetHelpfileTrappingKeys,
    GetPostprocessingKeys,
    HelpfileFormatError,
    HelpfileRow,
    HelpfileSchemaDriftError,
    PrintCurrentState,
    ReadHelpfileFromCSV,
    WriteHelpfileToCSV,
    ZeroHelpfileRow,
    _atm_snapshot_names,
    _describe_missing_columns,
    _get_current_time,
    _interior_snapshot_names,
    _netcdf_readable,
    _populate_energy_residual,
    _snapshot_belongs_to,
    _snapshot_readable,
    _snapshot_time,
    get_proteus_directories,
    print_citation,
    print_module_configuration,
    read_helpfile_table,
    remove_excess_files,
    select_profile_plot_times,
    select_resumable_snapshot,
    set_directories,
    variable_is_logarithmic,
)
from proteus.utils.helper import format_subyear_time

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# =============================================================================
# Test: Helpfile Key Generation
# =============================================================================


@pytest.mark.unit
def test_get_helpfile_keys_returns_list():
    """Test that GetHelpfileKeys returns a non-empty list."""
    keys = GetHelpfileKeys()
    assert isinstance(keys, list)
    assert len(keys) > 0


@pytest.mark.unit
def test_get_helpfile_keys_contains_required_keys():
    """Test that GetHelpfileKeys includes all required output variables."""
    keys = GetHelpfileKeys()

    # Basic tracking
    assert 'Time' in keys

    # Orbital parameters
    assert 'semimajorax' in keys
    assert 'orbital_period' in keys
    assert 'eccentricity' in keys

    # Temperatures
    assert 'T_surf' in keys
    assert 'T_magma' in keys
    assert 'T_eqm' in keys

    # Pressures and fluxes
    assert 'P_surf' in keys
    assert 'F_int' in keys
    assert 'F_atm' in keys
    assert 'F_net' in keys

    # Stellar fluxes
    assert 'bol_scale' in keys
    assert 'F_ins' in keys
    assert 'F_xuv' in keys


@pytest.mark.unit
def test_get_helpfile_keys_includes_gas_species():
    """Test that GetHelpfileKeys includes species from gas_list."""
    keys = GetHelpfileKeys()

    # Check for at least H2O and CO2
    for species in ['H2O', 'CO2']:
        assert f'{species}_mol_atm' in keys
        assert f'{species}_kg_atm' in keys
        assert f'{species}_vmr' in keys
        assert f'{species}_bar' in keys


@pytest.mark.unit
def test_get_helpfile_keys_includes_element_masses():
    """Test that GetHelpfileKeys includes element masses from element_list."""
    keys = GetHelpfileKeys()

    # Check for at least C, H, O
    for element in ['C', 'H', 'O', 'N', 'S']:
        if element in element_list:
            assert f'{element}_kg_atm' in keys
            assert f'{element}_kg_solid' in keys
            assert f'{element}_kg_total' in keys


@pytest.mark.unit
def test_get_helpfile_keys_no_duplicates():
    """Test that GetHelpfileKeys contains no duplicate keys."""
    keys = GetHelpfileKeys()
    assert len(keys) == len(set(keys)), 'Duplicate keys found in helpfile'
    # Discrimination: a regression that returned an empty list would also
    # trivially satisfy the no-duplicate check; pin a substantial lower
    # bound on the schema size so an accidental truncation is caught.
    assert len(keys) > 50


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_helpfile_has_t_cmb_node_column_distinct_from_t_cmb():
    """``T_cmb_node`` is a helpfile column placed directly after ``T_cmb``."""
    keys = GetHelpfileKeys()
    assert 'T_cmb_node' in keys
    assert 'T_cmb' in keys
    assert keys.index('T_cmb_node') == keys.index('T_cmb') + 1
    assert ZeroHelpfileRow()['T_cmb_node'] == 0.0


# =============================================================================
# Test: Helpfile Row Creation and Initialization
# =============================================================================


@pytest.mark.unit
def test_zero_helpfile_row_returns_dict():
    """Test that ZeroHelpfileRow returns a dictionary."""
    row = ZeroHelpfileRow()
    assert isinstance(row, dict)
    # Discriminating check: the row is non-empty (carries every helpfile column
    # zeroed out) and includes the canonical Time scalar; an empty-dict regression
    # would pass isinstance alone.
    assert len(row) > 0
    assert 'Time' in row


@pytest.mark.unit
def test_zero_helpfile_row_all_values_are_zero():
    """Test that ZeroHelpfileRow initializes all values to 0.0."""
    row = ZeroHelpfileRow()
    for key, value in row.items():
        assert value == 0.0, f'Key {key} has value {value}, expected 0.0'
    # Discrimination: every value must be a Python float (not int 0 or
    # numpy zero), so a regression that initialised values to integer 0
    # would be caught even though `0 == 0.0` is True.
    for key, value in row.items():
        assert isinstance(value, float), f'Key {key} is {type(value).__name__}, expected float'


@pytest.mark.unit
def test_zero_helpfile_row_has_correct_keys():
    """Test that ZeroHelpfileRow has all keys from GetHelpfileKeys."""
    row = ZeroHelpfileRow()
    keys = GetHelpfileKeys()

    assert set(row.keys()) == set(keys), 'ZeroHelpfileRow keys do not match GetHelpfileKeys'
    # Discrimination: equal set sizes corroborate the equality above;
    # a regression that emitted duplicate keys via the loop would make
    # set(row.keys()) lossy and len(row) != len(keys).
    assert len(row) == len(keys)


@pytest.mark.unit
def test_create_helpfile_from_dict_creates_dataframe():
    """Test that CreateHelpfileFromDict creates a pandas DataFrame."""
    row = ZeroHelpfileRow()
    row['Time'] = 1.0
    row['T_surf'] = 300.0

    hf = CreateHelpfileFromDict(row)
    assert isinstance(hf, pd.DataFrame)
    assert len(hf) == 1


@pytest.mark.unit
def test_create_helpfile_from_dict_preserves_values():
    """Test that CreateHelpfileFromDict preserves input values."""
    row = ZeroHelpfileRow()
    row['Time'] = 1.5e9
    row['T_surf'] = 350.0
    row['P_surf'] = 100.0

    hf = CreateHelpfileFromDict(row)

    assert hf['Time'].iloc[0] == pytest.approx(1.5e9, rel=1e-12)
    assert hf['T_surf'].iloc[0] == pytest.approx(350.0, rel=1e-12)
    assert hf['P_surf'].iloc[0] == pytest.approx(100.0, rel=1e-12)


@pytest.mark.unit
def test_create_helpfile_from_dict_has_all_keys():
    """Test that CreateHelpfileFromDict includes all helpfile keys."""
    row = ZeroHelpfileRow()
    hf = CreateHelpfileFromDict(row)

    keys = GetHelpfileKeys()
    for key in keys:
        assert key in hf.columns
    # Discrimination: the DataFrame must carry exactly the schema columns
    # in schema order (no extras leaking in from the dict, no reordering);
    # CSV writers downstream rely on the column order being canonical.
    assert list(hf.columns) == keys


# =============================================================================
# Test: Helpfile Row Extension
# =============================================================================


@pytest.mark.unit
def test_extend_helpfile_appends_row():
    """Test that ExtendHelpfile appends a new row to helpfile."""
    # Create initial helpfile
    row1 = ZeroHelpfileRow()
    row1['Time'] = 0.0
    hf = CreateHelpfileFromDict(row1)

    # Extend with new row
    row2 = ZeroHelpfileRow()
    row2['Time'] = 1.0
    row2['T_surf'] = 300.0
    hf_extended = ExtendHelpfile(hf, row2)

    assert len(hf_extended) == 2
    assert hf_extended['Time'].iloc[0] == pytest.approx(0.0)
    assert hf_extended['Time'].iloc[1] == pytest.approx(1.0)
    assert hf_extended['T_surf'].iloc[1] == pytest.approx(300.0)


@pytest.mark.unit
def test_extend_helpfile_multiple_rows():
    """Test that ExtendHelpfile works with multiple sequential extensions."""
    row1 = ZeroHelpfileRow()
    row1['Time'] = 0.0
    hf = CreateHelpfileFromDict(row1)

    # Add 5 more rows
    for i in range(1, 6):
        row = ZeroHelpfileRow()
        row['Time'] = float(i)
        row['T_surf'] = 250.0 + i * 10.0
        hf = ExtendHelpfile(hf, row)

    assert len(hf) == 6
    assert hf['Time'].iloc[-1] == pytest.approx(5.0)
    assert hf['T_surf'].iloc[-1] == pytest.approx(300.0)


@pytest.mark.unit
def test_extend_helpfile_validates_keys():
    """Test that ExtendHelpfile raises error for missing keys."""
    row1 = ZeroHelpfileRow()
    hf = CreateHelpfileFromDict(row1)

    # Create a row with missing keys
    row2 = {'Time': 1.0}  # Missing other keys

    with pytest.raises(Exception, match='missing expected keys'):
        ExtendHelpfile(hf, row2)
    # Discrimination: the raise must happen BEFORE the helpfile gets a new
    # row appended. A regression that appended first and then raised would
    # leave the helpfile growing on every failed call.
    assert len(hf) == 1


@pytest.mark.unit
def test_extend_helpfile_warns_on_unknown_keys(caplog):
    """ExtendHelpfile should WARN (not raise) on unknown keys so the CSV
    silently-drop-key bug is surfaced in logs. Private (underscore-prefixed)
    keys are intentionally skipped. Explicitly-allowlisted non-schema keys
    like ``core_state_initial`` are also skipped."""
    import logging

    row = ZeroHelpfileRow()
    row['_transient_scratch'] = 3000.0  # private transient key: must not warn
    row['core_state_initial'] = 'liquid'  # allowlisted string key: must not warn
    row['M_int_target'] = 5.9e24  # allowlisted structure mass target [kg]: must not warn
    row['O_kg_user_ic'] = 1.0e21  # allowlisted oxygen budget [kg]: must not warn
    row['M_int_target_prev'] = 1.0  # allowlisted name plus a suffix: must warn
    row['nonsense_future_key'] = 1.0  # genuine drift: must warn
    hf = CreateHelpfileFromDict(ZeroHelpfileRow())

    with caplog.at_level(logging.WARNING, logger='fwl.proteus.utils.coupler'):
        extended = ExtendHelpfile(hf, row)

    warns = [r for r in caplog.records if r.levelno >= logging.WARNING]
    joined = '\n'.join(r.message for r in warns)
    assert 'nonsense_future_key' in joined, f'Expected unknown-key warning, got: {joined!r}'
    assert '_transient_scratch' not in joined, 'Private key leaked into warning'
    # The warning lists exactly the two undeclared keys, so no allowlisted key is in it.
    assert "['M_int_target_prev', 'nonsense_future_key']" in joined
    assert list(extended.columns) == GetHelpfileKeys()


@pytest.mark.unit
def test_extend_helpfile_preserves_dataframe_order():
    """Test that ExtendHelpfile preserves row order."""
    row1 = ZeroHelpfileRow()
    row1['Time'] = 0.0
    hf = CreateHelpfileFromDict(row1)

    times = [1.0, 2.0, 3.0, 4.0]
    for t in times:
        row = ZeroHelpfileRow()
        row['Time'] = t
        hf = ExtendHelpfile(hf, row)

    expected_times = [0.0] + times
    for i, expected_t in enumerate(expected_times):
        assert hf['Time'].iloc[i] == pytest.approx(expected_t)
    # Discrimination: the helpfile must be strictly monotonic in Time so
    # a regression that reversed insertion order or shuffled rows would
    # produce a non-sorted column.
    times_seq = hf['Time'].tolist()
    assert times_seq == sorted(times_seq)


# =============================================================================
# Test: Helpfile CSV I/O
# =============================================================================


@pytest.mark.unit
def test_write_helpfile_to_csv_creates_file():
    """Test that WriteHelpfileToCSV creates a CSV file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create helpfile
        row = ZeroHelpfileRow()
        row['Time'] = 1.0
        row['T_surf'] = 300.0
        hf = CreateHelpfileFromDict(row)

        # Write to CSV
        fpath = WriteHelpfileToCSV(tmpdir, hf)

        # Verify file exists
        assert os.path.exists(fpath)
        assert fpath.endswith('runtime_helpfile.csv')
        assert 'runtime_helpfile.csv' in os.listdir(tmpdir)


@pytest.mark.unit
def test_write_helpfile_to_csv_contains_data():
    """Test that WriteHelpfileToCSV writes correct data to file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        row = ZeroHelpfileRow()
        row['Time'] = 1.5
        row['T_surf'] = 350.5
        hf = CreateHelpfileFromDict(row)

        WriteHelpfileToCSV(tmpdir, hf)

        # Read back and verify
        fpath = os.path.join(tmpdir, 'runtime_helpfile.csv')
        df = pd.read_csv(fpath, sep=r'\s+')

        assert df['Time'].iloc[0] == pytest.approx(1.5)
        assert df['T_surf'].iloc[0] == pytest.approx(350.5)


@pytest.mark.unit
def test_write_helpfile_to_csv_overwrites_existing():
    """Test that WriteHelpfileToCSV overwrites existing file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Write first helpfile
        row1 = ZeroHelpfileRow()
        row1['Time'] = 1.0
        hf1 = CreateHelpfileFromDict(row1)
        WriteHelpfileToCSV(tmpdir, hf1)

        # Write second helpfile (should overwrite)
        row2 = ZeroHelpfileRow()
        row2['Time'] = 2.0
        hf2 = CreateHelpfileFromDict(row2)
        WriteHelpfileToCSV(tmpdir, hf2)

        # Verify only latest data is in file
        fpath = os.path.join(tmpdir, 'runtime_helpfile.csv')
        df = pd.read_csv(fpath, sep=r'\s+')

        assert len(df) == 1
        assert df['Time'].iloc[0] == pytest.approx(2.0)


@pytest.mark.unit
def test_write_and_read_helpfile_roundtrip():
    """Test that helpfile survives write and read cycle."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create and write
        row = ZeroHelpfileRow()
        row['Time'] = 1.0e8
        row['T_surf'] = 287.5
        row['T_magma'] = 2500.0
        row['P_surf'] = 1.0
        row['F_int'] = 50.0
        hf_original = CreateHelpfileFromDict(row)
        WriteHelpfileToCSV(tmpdir, hf_original)

        # Read back
        hf_read = ReadHelpfileFromCSV(tmpdir)

        # Compare
        assert hf_read['Time'].iloc[0] == pytest.approx(1.0e8)
        assert hf_read['T_surf'].iloc[0] == pytest.approx(287.5)
        assert hf_read['T_magma'].iloc[0] == pytest.approx(2500.0)
        assert hf_read['P_surf'].iloc[0] == pytest.approx(1.0)
        assert hf_read['F_int'].iloc[0] == pytest.approx(50.0)


@pytest.mark.unit
def test_helpfile_round_trip_is_exact(tmp_path):
    """Every helpfile float reads back as the same double.

    A resume rebuilds the solver mesh and boundary values from the last row, so
    a value rounded on its way through the file moves a resumed run off the run
    it continues. The values span 60 decades, and a quarter of them need all 17
    significant digits, which a format one digit shorter does not reproduce.
    """
    rng = np.random.default_rng(3)
    row = ZeroHelpfileRow()
    for key in row:
        row[key] = float(rng.uniform(-1.0, 1.0) * 10.0 ** rng.integers(-30, 31))
    row['E_state_heat_cons_J'] = -4.524433010726972e30
    # Discrimination: these values do not survive the 11-digit format.
    assert sum(float('%.10e' % v) != v for v in row.values()) > 0.9 * len(row)
    # Discrimination: over a fifth of them do not survive 16 significant digits.
    assert sum(float('%.16g' % v) != v for v in row.values()) > 0.2 * len(row)
    WriteHelpfileToCSV(str(tmp_path), CreateHelpfileFromDict(row))

    back = ReadHelpfileFromCSV(str(tmp_path)).iloc[0]

    assert [key for key in row if back[key] != row[key]] == []


@pytest.mark.unit
@pytest.mark.parametrize('nan_key', ['Time', 'semimajorax', 'runtime'])
def test_helpfile_keeps_a_nan_in_its_column(tmp_path, nan_key):
    """A NaN reads back in its own column; an empty field would shift the later columns.

    The NaN sits in the first, a middle or the last column of the middle row of three.
    """
    rows = [
        {key: float(10 * r + i + 1) for i, key in enumerate(ZeroHelpfileRow())}
        for r in range(3)
    ]
    rows[1][nan_key] = float('nan')
    WriteHelpfileToCSV(str(tmp_path), pd.concat([CreateHelpfileFromDict(r) for r in rows]))

    back = ReadHelpfileFromCSV(str(tmp_path))

    expected = pd.DataFrame(rows, columns=GetHelpfileKeys())
    pd.testing.assert_frame_equal(back[expected.columns], expected, check_exact=True)
    assert math.isnan(back[nan_key].iloc[1])
    assert back['runtime'].iloc[2] == rows[2]['runtime']


@pytest.mark.unit
def test_helpfile_writes_nan_as_a_token(tmp_path):
    """The writer puts the token nan in a NaN's field and leaves no field empty, which the
    plot readers that split on whitespace rely on (na_rep='nan')."""
    row = ZeroHelpfileRow()
    row['R_xuv'] = float('nan')
    WriteHelpfileToCSV(str(tmp_path), CreateHelpfileFromDict(row))

    fields = (tmp_path / 'runtime_helpfile.csv').read_text().splitlines()[1].split('\t')

    assert fields[list(row).index('R_xuv')] == 'nan'
    assert '' not in fields


@pytest.mark.unit
@pytest.mark.parametrize(
    'value',
    [np.inf, -np.inf, -0.0, 5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, 1e22],
)
def test_helpfile_round_trip_keeps_edge_values(tmp_path, value):
    """Infinities, a signed zero, subnormal and extreme doubles read back bit for bit."""
    row = ZeroHelpfileRow()
    row['T_magma'] = value
    WriteHelpfileToCSV(str(tmp_path), CreateHelpfileFromDict(row))

    back = ReadHelpfileFromCSV(str(tmp_path)).iloc[0]['T_magma']

    assert back == value
    assert np.signbit(back) == np.signbit(value)


@pytest.mark.unit
def test_helpfile_from_an_11_digit_writer_still_reads(tmp_path):
    """An 11-digit helpfile, as runs that wrote fewer digits left it, reads within 5e-11."""
    rng = np.random.default_rng(5)
    row = {
        key: float(rng.uniform(1.0, 10.0) * 10.0 ** rng.integers(-20, 21))
        for key in ZeroHelpfileRow()
    }
    CreateHelpfileFromDict(row).to_csv(
        tmp_path / 'runtime_helpfile.csv', index=False, sep='\t', float_format='%.10e'
    )

    back = ReadHelpfileFromCSV(str(tmp_path)).iloc[0]

    relative = [abs(back[key] / row[key] - 1.0) for key in row]
    assert max(relative) <= 5e-11
    assert max(relative) > 0.0  # the file really holds rounded values


@pytest.mark.unit
@pytest.mark.parametrize(
    ('body', 'refused'),
    [
        ('1 2 3 4\n', True),  # one field more than the header
        ('1 2\n', True),  # one field fewer
        ('\t2\t3\n', True),  # an empty first field
        ('1 2 3\n4 5\n', True),  # a short second row
        ('1 2 3\n4 5 6 7\n', True),  # a long second row
        ('1 2 3\n\n4 5 6\n', False),  # a blank line between rows
        ('1 2 3\r\n4 5 6\r\n', False),  # CRLF line ends
    ],
)
def test_helpfile_table_checks_each_row_against_the_header(tmp_path, body, refused):
    """A row with a field count other than the header's is refused; blank lines and
    CRLF line ends read normally."""
    path = tmp_path / 'runtime_helpfile.csv'
    path.write_text('\na b c\n' + body, encoding='utf-8', newline='')

    if refused:
        with pytest.raises(HelpfileFormatError, match='fields against 3 columns'):
            read_helpfile_table(str(path))
    else:
        table = read_helpfile_table(str(path))
        assert table['c'].tolist() == [3.0, 6.0]
        assert table['a'].tolist() == [1.0, 4.0]


@pytest.mark.unit
def test_helpfile_with_empty_nan_fields_reads_in_place(tmp_path):
    """A tab-separated helpfile whose NaN values are empty fields, as files written
    with fewer digits hold them, reads with every NaN in its own column."""
    rows = [{key: float(i + 1) for i, key in enumerate(ZeroHelpfileRow())} for _ in range(3)]
    rows[0]['Time'] = rows[1]['R_xuv'] = rows[2]['runtime'] = float('nan')
    pd.concat([CreateHelpfileFromDict(r) for r in rows]).to_csv(
        tmp_path / 'runtime_helpfile.csv', index=False, sep='\t', float_format='%.10e'
    )
    assert '\t\t' in (tmp_path / 'runtime_helpfile.csv').read_text()

    back = ReadHelpfileFromCSV(str(tmp_path))

    expected = pd.DataFrame(rows, columns=GetHelpfileKeys())
    pd.testing.assert_frame_equal(back[expected.columns], expected, rtol=5e-11)
    assert back['R_xuv'].isna().tolist() == [False, True, False]


@pytest.mark.unit
def test_helpfile_is_read_once_and_too_few_rows_names_the_last_line(tmp_path, monkeypatch):
    """pandas parses the bytes the check read, not the path again, and a short file
    is reported at its last line."""
    path = tmp_path / 'runtime_helpfile.csv'
    path.write_bytes(b'a\tb\n1\t2\n3\t4\n')
    sources = []
    real = pd.read_csv
    monkeypatch.setattr(
        pd, 'read_csv', lambda src, **kw: sources.append(src) or real(src, **kw)
    )

    assert read_helpfile_table(path)['b'].tolist() == [2, 4]
    with pytest.raises(HelpfileFormatError, match=r'line 3: 2 data rows, 3 needed'):
        read_helpfile_table(path, min_rows=3)
    assert [type(s).__name__ for s in sources] == ['BytesIO']


@pytest.mark.unit
@pytest.mark.parametrize(
    'data',
    [
        b'a\tb\tc\n1.0\t2.5\t6.25e10\n4.0\t5.5\t6.25e1',
        b'a\tb\tc\n1.0\t2.5\t6.25e10\n4.0\t5.5\t',
    ],
    ids=['inside-last-field', 'after-last-tab'],
)
def test_helpfile_with_a_cut_last_row_is_refused(tmp_path, data):
    """A last row without its newline was cut short, though its fields still count."""
    path = tmp_path / 'runtime_helpfile.csv'
    path.write_bytes(data)

    with pytest.raises(
        HelpfileFormatError, match='line 3: the file does not end with a newline'
    ) as excinfo:
        read_helpfile_table(path)

    assert str(path) in str(excinfo.value)
    assert 'remove an incomplete last line' in str(excinfo.value)


@pytest.mark.unit
@pytest.mark.parametrize('line_end', ['\n', '\r\n'], ids=['lf', 'crlf'])
def test_helpfile_cut_at_any_byte_reads_whole_rows_or_refuses(tmp_path, line_end):
    """A file cut at a line end reads its whole rows unchanged; a cut anywhere else is
    refused at the line it falls in. Every last field changes under any truncation."""
    rows = pd.DataFrame(
        {'a': [1.0, 4.0, 7.25], 'b': [2.5, np.nan, -0.0], 'c': [6.25e10, 1.5e-300, 7.25e-05]}
    )
    full = tmp_path / 'full.csv'
    rows.to_csv(full, index=False, sep='\t', na_rep='nan', lineterminator=line_end)
    data = full.read_bytes()
    cut = tmp_path / 'runtime_helpfile.csv'

    read = []
    for k in range(len(data) + 1):
        cut.write_bytes(data[:k])
        if k and data[k - 1 : k] == b'\n':
            table = read_helpfile_table(cut)
            # A header-only prefix gives empty columns of object dtype.
            expected = rows.iloc[: len(table)]
            pd.testing.assert_frame_equal(
                table, expected, check_exact=True, check_dtype=len(table) > 0
            )
            read.append(len(table))
            continue
        with pytest.raises(HelpfileFormatError) as excinfo:
            read_helpfile_table(cut)
        assert f'line {data[:k].count(b"\n") + 1}' in str(excinfo.value), k

    assert read == [0, 1, 2, 3]


@pytest.mark.unit
def test_header_only_helpfile_reads_as_an_empty_table(tmp_path):
    """A header with no rows is an empty table when the caller needs no row."""
    path = tmp_path / 'runtime_helpfile.csv'
    path.write_bytes(b'a\tb\n')

    table = read_helpfile_table(path)

    assert table.shape == (0, 2)
    assert list(table.columns) == ['a', 'b']


@pytest.mark.unit
def test_tab_only_line_reads_as_a_row_of_nan(tmp_path):
    """In a tab file a line of one tab is a row of two empty fields, as pandas reads it."""
    path = tmp_path / 'runtime_helpfile.csv'
    path.write_bytes(b'a\tb\n1\t2\n\t\n5\t6\n')

    table = read_helpfile_table(path, min_rows=3)

    assert table['a'].isna().tolist() == [False, True, False]
    assert table['b'].iloc[2] == 6


@pytest.mark.unit
@pytest.mark.parametrize(
    ('data', 'min_rows', 'where'),
    [
        (b'', 0, 'line 1: no header'),
        (b'  \n\t\n', 0, 'line 2: no header'),
        (b'a\tb\n', 1, 'line 1: 0 data rows'),
        (b'a b c\n"x 3 4\n5 6 7\n', 0, None),
        (b'a b\n1 2\n3 \xff\n', 0, 'line 3: not UTF-8'),
        (b'a\tb\n\t\t\n1\t2\n', 0, 'line 2: 3 fields'),
        (b'a\tb\n1\t2\n \t \n', 0, 'lines 1 to 3'),
        (b'a\tb\n"1\t2\n3\t4"\t5\n', 0, 'line 3: 3 fields'),
        (b'a\tb\n1\t2\n3\t4\n', 3, 'line 3: 2 data rows'),
        (b'a\tb\r1\t2\r', 0, 'line 1: a NUL'),
        (b'a\tb\tc\n1\t2\t3\n\r\t2\t3\n', 0, 'line 3: a NUL'),
        (b'a\tb\n1\t2\n2.5\x007\t1\n', 0, 'line 3: a NUL'),
        (b'a\tb\r\n1\t2\r\n3\x00\t4\r\n', 0, 'line 3: a NUL'),
        (b'a\tb\n1\t2\n1\x00\t2\n\r3\t4\n', 0, 'line 3: a NUL'),
        (b'\xef\xbb\xbf\n', 0, 'line 1: no columns to parse'),
        (b'a\tb\n1\t2\t3\n4\t5\n6\x007\t8\n', 0, 'line 4: a NUL'),
        (b'a\tb\n1\t2\t3\n4\t5', 0, 'line 2: 3 fields'),
        (b'a\tb', 0, 'line 1: the file does not end with a newline'),
    ],
    ids=[
        'empty',
        'whitespace',
        'header-only',
        'unbalanced-quote',
        'not-utf8',
        'tab-row-too-long',
        'tab-text',
        'quoted-lines',
        'too-few-rows',
        'lone-cr',
        'lone-cr-in-row',
        'nul-byte',
        'pin-crlf-then-nul',
        'pin-nul-before-cr',
        'bom-only',
        'nul-after-ragged',
        'ragged-before-cut',
        'header-without-newline',
    ],
)
def test_unreadable_helpfile_raises_one_error_naming_file_and_line(
    tmp_path, data, min_rows, where
):
    """Every unreadable helpfile raises HelpfileFormatError naming the file and the line of
    its first defect; a NUL byte or lone carriage return is reported before anything else."""
    path = tmp_path / 'runtime_helpfile.csv'
    path.write_bytes(data)

    with pytest.raises(HelpfileFormatError) as excinfo:
        read_helpfile_table(path, min_rows=min_rows)

    assert str(path) in str(excinfo.value)
    # pandas words its own tokenising error; only the type and the file are pinned there.
    assert where is None or where in str(excinfo.value)


# Readers that only display the values; every other helpfile reader uses read_helpfile_table.
_PLAIN_HELPFILE_READERS = {
    'src/proteus/plot/cpl_bolometry.py',
    'src/proteus/plot/cpl_escape.py',
    'src/proteus/plot/cpl_fluxes_global.py',
    'src/proteus/plot/cpl_global.py',
    'src/proteus/plot/cpl_orbit.py',
    'src/proteus/plot/cpl_population.py',
    'src/proteus/plot/cpl_structure.py',
    'src/proteus/plot/cpl_visual.py',
    'src/proteus/utils/coupler.py',
    'tools/make_docs_figures.py',
    'tools/plot_chili_comparison.py',
    'tools/plot_energy_balance.py',
    'tools/plot_grid_tutorial.py',
    'tools/plot_tutorial.py',
}


def _helpfile_readers(root):
    """Files under ``root``/src and ``root``/tools that read a table with pandas or numpy
    where the path or the enclosing scope names a helpfile. A heuristic: a path passed
    in from another module is not traced."""
    import ast

    found = set()
    for path in sorted([*(root / 'src').rglob('*.py'), *(root / 'tools').rglob('*.py')]):
        text = path.read_text()
        tree = ast.parse(text)
        aliases = {
            a.asname
            for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom)
            for a in n.names
            if a.name in _TABLE_READERS and a.asname
        }
        scopes = [
            n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        constants = {
            t.id
            for n in tree.body
            if isinstance(n, ast.Assign)
            and 'runtime_helpfile' in str(getattr(n.value, 'value', ''))
            for t in n.targets
            if isinstance(t, ast.Name)
        }
        for call in ast.walk(tree):
            func = getattr(call, 'func', None)
            name = getattr(func, 'attr', getattr(func, 'id', None))
            if not isinstance(call, ast.Call) or name not in _TABLE_READERS | aliases:
                continue
            keys = ('filepath_or_buffer', 'fname')
            arg = (
                call.args[0]
                if call.args
                else next((k.value for k in call.keywords if k.arg in keys), None)
            )
            inner = [s for s in scopes if s.lineno <= call.lineno <= s.end_lineno]
            scope = min(inner, key=lambda s: s.end_lineno - s.lineno) if inner else tree
            names = ast.get_source_segment(text, arg) or '' if arg else ''
            body = ast.get_source_segment(text, scope) or text
            if (
                re.search(r'helpfile|(?:\b|_)hf', names, re.I)
                or any(c in names for c in constants)
                or re.search(r'runtime_helpfile|helpfile_path\(', body, re.I)
            ):
                found.add(path.relative_to(root).as_posix())
    return found


_TABLE_READERS = {'read_csv', 'read_table', 'loadtxt', 'genfromtxt'}


@pytest.mark.unit
def test_helpfile_is_read_with_read_csv_only_by_display_code(tmp_path):
    """A table read of the helpfile outside the display readers would skip the exact
    parser and the field-count check; the scan also finds module-level reads, bare
    read_csv names and keyword paths."""
    from pathlib import Path

    readers = _helpfile_readers(Path(__file__).resolve().parents[2])

    assert readers - _PLAIN_HELPFILE_READERS == set()
    # Guard the guard: the scan finds the forms a new reader could take.
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'a.py').write_text(
        "from pandas import read_csv\nt = read_csv(filepath_or_buffer='o/runtime_helpfile.csv')\n"
    )
    (tmp_path / 'src' / 'b.py').write_text(
        "import numpy as np\ndef f(p):\n    q = p + '/runtime_helpfile.csv'\n    return np.loadtxt(q)\n"
    )
    (tmp_path / 'src' / 'c.py').write_text(
        'from pandas import read_csv as rc\nfrom m import helpfile_path\n'
        'def f(d):\n    p = helpfile_path(d)\n    return rc(p)\n'
    )
    (tmp_path / 'src' / 'd.py').write_text(
        "import pandas as pd\nOUT = 'runtime_helpfile.csv'\ndef f(d):\n    return pd.read_csv(d / OUT)\n"
    )
    (tmp_path / 'src' / 'e.py').write_text(
        'import pandas as pd\ndef f(hf_path):\n    return pd.read_csv(hf_path)\n'
    )
    assert _helpfile_readers(tmp_path) == {
        'src/a.py',
        'src/b.py',
        'src/c.py',
        'src/d.py',
        'src/e.py',
    }


@pytest.mark.unit
def test_write_helpfile_preserves_prior_file_on_failed_write():
    """A crash or full disk mid-write must not destroy the existing helpfile.

    The atomic write serialises to a temporary file and renames it into
    place, so a failed serialisation leaves the previous complete file
    untouched and a later resume can still read a full row history. A
    direct remove-then-write would have left the helpfile missing, which
    is the empty-CSV state that blocks resume.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        row1 = ZeroHelpfileRow()
        row1['Time'] = 111.0
        row1['T_surf'] = 301.0
        WriteHelpfileToCSV(tmpdir, CreateHelpfileFromDict(row1))

        fpath = os.path.join(tmpdir, 'runtime_helpfile.csv')
        with open(fpath) as fh:
            before = fh.read()

        # Simulate a disk-full / killed process during the next write.
        row2 = ZeroHelpfileRow()
        row2['Time'] = 222.0
        hf2 = CreateHelpfileFromDict(row2)
        with patch.object(
            pd.DataFrame,
            'to_csv',
            side_effect=OSError('[Errno 28] No space left on device'),
        ):
            with pytest.raises(OSError):
                WriteHelpfileToCSV(tmpdir, hf2)

        # The prior complete file survives byte-for-byte, and no temp
        # artefact is left behind.
        assert os.path.exists(fpath)
        with open(fpath) as fh:
            assert fh.read() == before
        assert not os.path.exists(fpath + '.tmp')

        # Discrimination guard: the surviving file is the v1 row (Time=111),
        # not the failed v2 row (Time=222) and not an empty file.
        df = pd.read_csv(fpath, sep=r'\s+')
        assert len(df) == 1
        assert df['Time'].iloc[0] == pytest.approx(111.0)


@pytest.mark.unit
def test_write_helpfile_leaves_no_temp_file_on_success():
    """A successful atomic write leaves only the final CSV, no .tmp artefact."""
    with tempfile.TemporaryDirectory() as tmpdir:
        row = ZeroHelpfileRow()
        row['Time'] = 5.0
        WriteHelpfileToCSV(tmpdir, CreateHelpfileFromDict(row))

        entries = os.listdir(tmpdir)
        assert 'runtime_helpfile.csv' in entries
        assert not any(e.endswith('.tmp') for e in entries)


@pytest.mark.unit
def test_read_helpfile_from_csv_missing_file():
    """Test that ReadHelpfileFromCSV raises error for missing file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Precondition: confirm no helpfile is present so the missing-file
        # branch is what gets exercised (not a tmpdir leftover).
        assert not os.path.exists(os.path.join(tmpdir, 'runtime_helpfile.csv'))
        with pytest.raises(Exception, match='Cannot find helpfile'):
            ReadHelpfileFromCSV(tmpdir)
        # Discrimination: the error path must not have created a stub file
        # as a side effect. A regression that wrote an empty CSV before
        # raising would silently corrupt resume.
        assert not os.path.exists(os.path.join(tmpdir, 'runtime_helpfile.csv'))


@pytest.mark.unit
def test_write_helpfile_multiple_rows_roundtrip():
    """Test that multiple rows survive write and read cycle."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create helpfile with multiple rows
        row1 = ZeroHelpfileRow()
        row1['Time'] = 0.0
        hf = CreateHelpfileFromDict(row1)

        for i in range(1, 5):
            row = ZeroHelpfileRow()
            row['Time'] = float(i) * 1.0e7
            row['T_surf'] = 300.0 + i * 10.0
            hf = ExtendHelpfile(hf, row)

        # Write and read
        WriteHelpfileToCSV(tmpdir, hf)
        hf_read = ReadHelpfileFromCSV(tmpdir)

        # Verify
        assert len(hf_read) == 5
        assert hf_read['Time'].iloc[-1] == pytest.approx(4.0e7)
        assert hf_read['T_surf'].iloc[-1] == pytest.approx(340.0)


# =============================================================================
# Test: Helpfile Schema Drift
# =============================================================================


def _write_drifted_helpfile(tmpdir: str, dropped: list[str], n_rows: int = 3) -> None:
    """Write a helpfile carrying every schema column except ``dropped``.

    Stands in for a run whose CSV was written before those columns joined
    the output schema. Every written column gets a distinct positive value,
    so an assertion about what survived is not satisfied by zeros.
    """
    keys = [k for k in GetHelpfileKeys() if k not in set(dropped)]
    row = {k: float(i + 1) for i, k in enumerate(keys)}
    pd.DataFrame([row] * n_rows, columns=keys, dtype=float).to_csv(
        os.path.join(tmpdir, 'runtime_helpfile.csv'),
        index=False,
        sep='\t',
        float_format='%.10e',
    )


@pytest.mark.unit
def test_read_helpfile_refuses_a_file_that_predates_schema_columns():
    """A helpfile short of schema columns is refused, not completed.

    An older run holds no value for a column added since. The refusal names
    the columns and the file, which is what a user needs in order to decide
    what to do with the run.
    """
    dropped = ['M_atm', 'eccentricity', 'solver_residual_J']
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_drifted_helpfile(tmpdir, dropped)

        with pytest.raises(HelpfileSchemaDriftError) as excinfo:
            ReadHelpfileFromCSV(tmpdir)

        message = str(excinfo.value)
        for col in dropped:
            assert col in message
        assert 'runtime_helpfile.csv' in message
        assert 't=0' in message

        # Discrimination: a column the file does carry must not be named, or
        # the message is reciting the schema instead of the shortfall.
        assert 'T_surf' not in message

        # The refusal reads only. A regression that rewrote or truncated the
        # file would cost the user the run it just declined to resume.
        recovered = pd.read_csv(os.path.join(tmpdir, 'runtime_helpfile.csv'), sep=r'\s+')
        assert len(recovered) == 3
        assert not set(dropped) & set(recovered.columns)


@pytest.mark.unit
def test_orbital_energy_rate_column_is_a_diagnostic_zero_filled_on_resume():
    """``dEdt_orb`` is a derived diagnostic that nothing reads back, so a run
    written before the column existed resumes with it zeroed, while every
    other column keeps the value the file holds."""
    assert 'dEdt_orb' in GetHelpfileKeys()
    assert 'dEdt_orb' in GetHelpfileDiagnosticKeys()
    assert 'dEdt_orb' not in GetHelpfileCoreKeys()
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_drifted_helpfile(tmpdir, ['dEdt_orb'], n_rows=2)
        hf = ReadHelpfileFromCSV(tmpdir)

        assert (hf['dEdt_orb'] == 0.0).all()
        # Discrimination: the neighbouring orbit columns keep their written values.
        assert (hf['eccentricity'] > 0.0).all()
        assert (hf['T_cmb_node'] > 0.0).all()


@pytest.mark.unit
def test_condensate_mass_is_resumable_state_and_its_activity_a_diagnostic():
    """A helpfile written before the condensate columns resumes with them zeroed.

    ``{X}_cd_kg`` is read back by prevent_desaturation to hold a layer, so it is
    core state rather than a diagnostic; ``{X}_cd_activity`` is written each solve
    and never read back. A run from before both existed resumes with the mass
    zeroed together with ``{e}_kg_condensed``, so no layer is held, and every
    other column keeps its value.
    """
    from proteus.utils.constants import condensate_density, vol_element_list

    assert 'C_cd_activity' in GetHelpfileDiagnosticKeys()
    assert 'C_cd_kg' not in GetHelpfileDiagnosticKeys()
    assert 'C_cd_kg' in GetHelpfileCoreKeys()
    dropped = [f'{c}_cd_{q}' for c in condensate_density for q in ('activity', 'kg')]
    dropped += [f'{e}_kg_condensed' for e in vol_element_list]
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_drifted_helpfile(tmpdir, dropped, n_rows=2)
        hf = ReadHelpfileFromCSV(tmpdir)

        assert all((hf[k] == 0.0).all() for k in dropped)
        # Discrimination: the carbon total the condensed columns sat beside keeps its value.
        assert (hf['C_kg_total'] > 0.0).all()


@pytest.mark.unit
def test_helpfile_without_diagnostic_column_resumes_with_zero_fill(caplog):
    """A helpfile short only of a diagnostic column loads, with that column zeroed.

    ``T_cmb_node`` is derived output that nothing reads back, so a run written
    before it existed must still resume. The backfill is logged and every
    other column keeps the value the file holds.
    """
    diagnostic = GetHelpfileDiagnosticKeys()
    assert 'T_cmb_node' in diagnostic
    assert 'T_cmb_node' not in GetHelpfileCoreKeys()
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_drifted_helpfile(tmpdir, diagnostic, n_rows=3)
        raw = pd.read_csv(os.path.join(tmpdir, 'runtime_helpfile.csv'), sep=r'\s+')
        assert 'T_cmb_node' not in raw.columns

        with caplog.at_level(logging.INFO, logger='fwl.proteus.utils.coupler'):
            hf = ReadHelpfileFromCSV(tmpdir)

        assert len(hf) == 3
        assert (hf['T_cmb_node'] == 0.0).all()
        assert any('T_cmb_node' in r.getMessage() for r in caplog.records)
        # Discrimination: real columns are not zeroed by the backfill.
        assert hf['T_cmb'].iloc[-1] > 0.0
        assert set(GetHelpfileKeys()) <= set(hf.columns)
        # The reader does not rewrite the file it completes.
        assert (
            'T_cmb_node'
            not in pd.read_csv(os.path.join(tmpdir, 'runtime_helpfile.csv'), sep=r'\s+').columns
        )

        # A row appended after resume is a full-schema row, so the backfilled
        # frame extends without a key gap.
        extended = ExtendHelpfile(hf, {**hf.iloc[-1].to_dict(), 'T_cmb_node': 4321.0})
        assert extended['T_cmb_node'].iloc[-1] == pytest.approx(4321.0)


@pytest.mark.unit
def test_helpfile_without_the_o_seed_columns_resumes_with_no_seed():
    """A helpfile without the fO2 start-mode seed columns resumes with both at zero, which
    reads as no seed, so the start mode refuses that resume instead of seeding a later state."""
    seed_cols = ['O_kg_seed', 'T_O_seed']
    assert set(seed_cols) <= set(GetHelpfileKeys())
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_drifted_helpfile(tmpdir, seed_cols, n_rows=2)
        try:
            hf = ReadHelpfileFromCSV(tmpdir)
        except HelpfileSchemaDriftError as err:
            pytest.fail(f'a helpfile without the seed columns was refused: {err}')
    assert (hf[seed_cols] == 0.0).all().all()
    assert hf['T_cmb'].iloc[-1] > 0.0


@pytest.mark.unit
def test_helpfile_written_before_trapping_resumes_with_nothing_trapped(caplog):
    """A run written before the solid-phase trapping columns existed resumes.

    Such a run trapped nothing, and zero is the value every trapping column
    holds in a run that never trapped, so the reader fills them with zeros
    through the same path as ``RESUMABLE_ZERO_FILL_KEYS`` and says so, and the
    run continues whatever ``trap_mode`` it resumes under. Every other column
    keeps the value the file holds.
    """
    from proteus.utils.constants import noble_gases, vol_element_list, vol_list

    trapping = GetHelpfileTrappingKeys()
    reservoirs = {f'{n}_kg_trapped' for n in (*vol_list, *vol_element_list, *noble_gases)}
    assert reservoirs <= set(trapping)
    assert {'trap_F_tl', 'trap_kg_cumulative', 'trap_branch'} <= set(trapping)
    # Discrimination: the reservoirs trapping moves mass between stay core.
    for core in ('H2O_kg_solid', 'H_kg_total', 'Phi_global', 'T_cmb_node'):
        assert core not in trapping
    # They are core columns that may be read as zero, not optional ones.
    assert set(trapping) <= set(GetHelpfileCoreKeys())

    with tempfile.TemporaryDirectory() as tmpdir:
        _write_drifted_helpfile(tmpdir, trapping, n_rows=3)
        with caplog.at_level(logging.INFO, logger='fwl.proteus.utils.coupler'):
            hf = ReadHelpfileFromCSV(tmpdir)

        assert len(hf) == 3
        assert set(GetHelpfileKeys()) <= set(hf.columns)
        for key in trapping:
            assert (hf[key] == 0.0).all(), key
        assert hf['H2O_kg_solid'].iloc[-1] > 0.0
        messages = [r.getMessage() for r in caplog.records]
        assert any(f'predates {len(trapping)} column(s)' in m for m in messages)

        # A row appended on resume carries the full schema.
        extended = ExtendHelpfile(hf, {**hf.iloc[-1].to_dict(), 'H2O_kg_trapped': 1.0e18})
        assert extended['H2O_kg_trapped'].iloc[-1] == pytest.approx(1.0e18, rel=1e-12)

    # Error contract: the zero-fill never excuses a missing core column.
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_drifted_helpfile(tmpdir, [*trapping, 'H2O_kg_solid'])
        with pytest.raises(HelpfileSchemaDriftError) as excinfo:
            ReadHelpfileFromCSV(tmpdir)
        assert 'H2O_kg_solid' in str(excinfo.value)
        assert 'before 1 column(s)' in str(excinfo.value)


@pytest.mark.unit
def test_diagnostic_backfill_does_not_excuse_a_missing_core_column():
    """A file missing a diagnostic and a core column is still refused, naming only the core one."""
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_drifted_helpfile(tmpdir, ['T_cmb_node', 'M_atm'])

        with pytest.raises(HelpfileSchemaDriftError) as excinfo:
            ReadHelpfileFromCSV(tmpdir)

        message = str(excinfo.value)
        assert 'M_atm' in message
        assert 'before 1 column(s)' in message
        assert 'T_cmb_node' not in message


@pytest.mark.unit
def test_explicit_required_columns_still_demand_a_diagnostic_column():
    """A caller that names a diagnostic column in ``required_columns`` gets the refusal."""
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_drifted_helpfile(tmpdir, ['T_cmb_node'])

        with pytest.raises(HelpfileSchemaDriftError, match='T_cmb_node'):
            ReadHelpfileFromCSV(tmpdir, required_columns=['Time', 'T_cmb_node'])


@pytest.mark.unit
def test_absent_columns_are_never_seeded_into_the_returned_table():
    """The loader hands back what the file holds, never a fabricated value.

    Modules decide what to do by testing whether a key is present at all:
    CALLIOPE refuses a run whose oxygen budget is absent, the dummy and
    boundary interiors fall back to a configured core size, and the
    atmosphere lower boundary moves to the solvus only when a solvus radius
    exists. Seeding an absent column would satisfy every one of those tests
    and pass a zero to the solver behind it.
    """
    guarded = ['O_kg_total', 'M_int', 'M_core', 'R_core', 'R_solvus', 'T_solvus', 'P_solvus']
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_drifted_helpfile(tmpdir, guarded)

        # No table is returned at all, so no consumer can read a seeded key.
        with pytest.raises(HelpfileSchemaDriftError):
            ReadHelpfileFromCSV(tmpdir)

        # Discrimination: with the same columns present the load succeeds and
        # their values are exactly what the file holds, so the refusal above
        # is caused by absence and not by the column names themselves.
        _write_drifted_helpfile(tmpdir, [])
        hf = ReadHelpfileFromCSV(tmpdir)
        for col in guarded:
            assert hf[col].iloc[-1] > 0.0
        assert set(GetHelpfileKeys()) <= set(hf.columns)


@pytest.mark.unit
def test_describe_missing_columns_truncates_beyond_the_limit():
    """Long column lists are truncated with the full count kept visible.

    A run from many schema additions ago can be short hundreds of columns.
    The summary stays readable while still reporting how many are absent, so
    truncation never hides the scale of the drift.
    """
    names = ['col_%02d' % i for i in range(_DRIFT_REPORT_LIMIT + 8)]
    rendered = _describe_missing_columns(names)

    for col in names[:_DRIFT_REPORT_LIMIT]:
        assert col in rendered
    assert names[_DRIFT_REPORT_LIMIT] not in rendered
    assert '(+8 more)' in rendered

    # Edge case: a list exactly at the limit is shown whole, with no
    # remainder marker claiming columns that are already listed.
    exact = _describe_missing_columns(names[:_DRIFT_REPORT_LIMIT])
    assert 'more)' not in exact
    assert exact.count(', ') == _DRIFT_REPORT_LIMIT - 1

    # Edge case: a single column renders as a bare name.
    assert _describe_missing_columns(['only_one']) == 'only_one'


@pytest.mark.unit
def test_helpfile_drift_message_states_the_full_column_count():
    """The refusal reports how many columns are absent, not just the listed ones."""
    dropped = sorted(GetHelpfileKeys())[: _DRIFT_REPORT_LIMIT + 8]
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_drifted_helpfile(tmpdir, dropped)

        with pytest.raises(HelpfileSchemaDriftError) as excinfo:
            ReadHelpfileFromCSV(tmpdir)

        message = str(excinfo.value)
        assert 'before %d column(s)' % len(dropped) in message
        assert '(+8 more)' in message
        # Discrimination: the count is the true shortfall, so a message that
        # counted only the listed names would fail here.
        assert str(_DRIFT_REPORT_LIMIT) + ' column(s)' not in message


@pytest.mark.unit
def test_refusal_precedes_the_key_gap_it_exists_to_prevent():
    """The load stops before the row gap reaches the first completed iteration.

    Resume seeds its working row from the last line of the table, so a file
    predating a schema addition hands every later consumer a row short of
    those keys. Catching it at the load turns a failure one iteration deep
    into a refusal that names the cause.
    """
    dropped = ['M_atm', 'eccentricity', 'runtime']
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_drifted_helpfile(tmpdir, dropped)

        with pytest.raises(HelpfileSchemaDriftError):
            ReadHelpfileFromCSV(tmpdir)

        # What the run would have hit instead, one iteration later: the same
        # three columns, reported as a key gap with no cause attached.
        raw = pd.read_csv(os.path.join(tmpdir, 'runtime_helpfile.csv'), sep=r'\s+')
        with pytest.raises(Exception, match='missing expected keys') as excinfo:
            ExtendHelpfile(raw, raw.iloc[-1].to_dict())
        for col in dropped:
            assert col in str(excinfo.value)


@pytest.mark.unit
def test_read_helpfile_with_the_current_schema_is_unchanged(caplog):
    """A current-schema helpfile loads untouched and says nothing.

    The check must be inert when there is nothing to report, so an ordinary
    resume neither warns nor alters the table it read.
    """
    import logging

    with tempfile.TemporaryDirectory() as tmpdir:
        row = ZeroHelpfileRow()
        row['Time'] = 3.0e6
        row['T_surf'] = 1450.0
        WriteHelpfileToCSV(tmpdir, CreateHelpfileFromDict(row))

        with caplog.at_level(logging.WARNING, logger='fwl.proteus.utils.coupler'):
            hf = ReadHelpfileFromCSV(tmpdir)

        assert list(hf.columns) == list(GetHelpfileKeys())
        assert hf['T_surf'].iloc[0] == pytest.approx(1450.0)
        assert len(hf) == 1

        joined = '\n'.join(r.getMessage() for r in caplog.records)
        assert 'schema' not in joined


# =============================================================================
# Test: Postprocessing Column Requirement
# =============================================================================


@pytest.mark.unit
def test_helpfile_row_reports_an_absent_column_it_is_asked_for():
    """A column outside the postprocessing set still reports itself when read.

    The set of columns postprocessing needs is enumerated by hand, so it can
    fall behind the code it describes. The row itself carries the report, so
    a read the list did not anticipate says what is wrong instead of raising
    a bare KeyError from inside a synthesis routine.
    """
    source = '/run/output/runtime_helpfile.csv'
    row = HelpfileRow({'T_surf': 1450.0, 'R_int': 6.371e6}, source)

    assert row['T_surf'] == pytest.approx(1450.0)

    with pytest.raises(HelpfileSchemaDriftError) as excinfo:
        row['R_xuv']
    message = str(excinfo.value)
    assert 'R_xuv' in message
    assert source in message
    # Discrimination: the report names the column asked for, not a column
    # that happens to be present.
    assert 'T_surf' not in message


@pytest.mark.unit
def test_helpfile_row_leaves_the_tolerant_reads_alone():
    """Code that already handles an absent column keeps working unchanged.

    Several postprocessing reads test membership or pass a default precisely
    because a column may be absent. Reporting those as a shortfall would
    turn a handled case into a refusal.
    """
    row = HelpfileRow({'H2O_vmr': 0.4}, '/run/output/runtime_helpfile.csv')

    assert 'CO2_vmr' not in row
    assert row.get('CO2_vmr', 0.0) == pytest.approx(0.0)
    assert row.get('H2O_vmr', 0.0) == pytest.approx(0.4)
    # Discrimination: membership is false rather than raising, which is what
    # `if key in hf_row` in the synthesis code depends on.
    assert 'H2O_vmr' in row


@pytest.mark.unit
def test_helpfile_row_survives_copying_but_not_rebuilding():
    """Pin which ways of duplicating the row keep the report and which lose it.

    The class docstring tells a reader that rebuilding the row as a plain
    dict drops the report while copying it does not. That distinction is not
    obvious from the code, so it is pinned here rather than left as a claim.
    """
    import copy

    row = HelpfileRow({'T_surf': 1450.0}, '/run/output/runtime_helpfile.csv')

    for label, kept in (
        ('copy.copy', copy.copy(row)),
        ('copy.deepcopy', copy.deepcopy(row)),
    ):
        assert isinstance(kept, HelpfileRow), label
        assert kept.source == row.source, label
        with pytest.raises(HelpfileSchemaDriftError, match='R_xuv'):
            kept['R_xuv']

    for label, rebuilt in (
        ('dict()', dict(row)),
        ('unpacking', {**row}),
        ('dict.copy', row.copy()),
    ):
        assert not isinstance(rebuilt, HelpfileRow), label
        # Discrimination: the values survive, so what is lost is the report
        # and not the data. A plain KeyError is what a reader is warned about.
        assert rebuilt['T_surf'] == pytest.approx(1450.0), label
        with pytest.raises(KeyError):
            rebuilt['R_xuv']


@pytest.mark.unit
def test_helpfile_row_reports_through_any_reference_to_it():
    """The report follows the row, not the name it is read through.

    A read reached after the row is assigned to a local, stored on an
    object, or put in a container is the same object, so the column is
    reported wherever the read happens.
    """
    source = '/run/output/runtime_helpfile.csv'
    row = HelpfileRow({'T_surf': 1450.0}, source)

    local = row
    holder = types.SimpleNamespace(hf_row=row)
    container = {'row': row}

    for label, reference in (
        ('local', local),
        ('attribute', holder.hf_row),
        ('container', container['row']),
    ):
        with pytest.raises(HelpfileSchemaDriftError, match='P_solvus'):
            reference['P_solvus']
        assert reference['T_surf'] == pytest.approx(1450.0), label


@pytest.mark.unit
def test_postprocessing_keys_are_a_strict_subset_of_the_schema():
    """The postprocessing set is drawn from the schema and is smaller than it.

    A key outside the schema could never be satisfied by any helpfile, and a
    set equal to the schema would be the blanket check it exists to replace.
    """
    schema = set(GetHelpfileKeys())
    keys = GetPostprocessingKeys()

    assert set(keys) < schema
    assert len(keys) == len(set(keys)), 'duplicate entries would over-report a shortfall'
    # The set is fixed rather than config-derived, so two calls agree and no
    # run can be refused for a requirement another run would not have had.
    assert GetPostprocessingKeys() == keys


@pytest.mark.unit
def test_postprocessing_ignores_a_column_it_never_reads():
    """A run short of a column postprocessing does not read still loads.

    This is the whole point of the narrower set: a diagnostic added after an
    archived run finished must not stop that run being postprocessed.
    """
    unread = 'struct_mass_desync_frac'
    assert unread in GetHelpfileKeys()
    assert unread not in GetPostprocessingKeys()

    with tempfile.TemporaryDirectory() as tmpdir:
        _write_drifted_helpfile(tmpdir, [unread])

        hf = ReadHelpfileFromCSV(tmpdir, required_columns=GetPostprocessingKeys())
        assert len(hf) == 3
        assert set(GetPostprocessingKeys()) <= set(hf.columns)

        # Discrimination: the same file is refused for a resume, so the two
        # requirements are genuinely different and not both wide open.
        with pytest.raises(HelpfileSchemaDriftError, match=unread):
            ReadHelpfileFromCSV(tmpdir)


@pytest.mark.unit
def test_postprocessing_set_does_not_lose_a_key():
    """No column drops out of the postprocessing requirement unnoticed.

    The requirement is written by hand from the reads in ``observe/`` and
    ``atmos_chem/``. Naming the members again here does not prove the list is
    complete, since both are written by the same reading; it catches a member
    being dropped, which would move that column's report from the load, which
    happens before the run archive is unpacked, into a synthesis routine.
    """
    required = set(GetPostprocessingKeys())
    named = {
        'Time',
        'T_surf',
        'P_surf',
        'R_int',
        'gravity',
        'atm_kg_per_mol',
        'R_star',
        'T_star',
        'semimajorax',
        'eccentricity',
    }
    assert named <= required, 'dropped from the requirement: %s' % sorted(named - required)

    # The computed read expands over a fixed list, so every member counts.
    assert {g + '_vmr' for g in vol_list} <= required
    # The per-element atmospheric masses are read by no postprocessing code,
    # so an archived run without them is not refused.
    assert not ({e + '_kg_atm' for e in element_list} & required)

    # Discrimination: the requirement is not simply the whole schema, so the
    # assertions above are not satisfied by a set that covers everything.
    assert 'struct_mass_desync_frac' not in required


@pytest.mark.unit
def test_postprocessing_still_refuses_a_column_it_does_read():
    """A run short of a column postprocessing indexes is refused.

    The narrower requirement is not a way of proceeding regardless: a key
    the synthesis code reads without a fallback still has to be there.
    """
    probes = list(_POSTPROCESSING_FIXED_KEYS) + ['H2O_vmr']
    assert len(probes) == 11, 'expected every fixed key plus one of the expansion'
    for needed in probes:
        assert needed in GetPostprocessingKeys()
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_drifted_helpfile(tmpdir, [needed])
            with pytest.raises(HelpfileSchemaDriftError, match=needed) as excinfo:
                ReadHelpfileFromCSV(tmpdir, required_columns=GetPostprocessingKeys())
            # Discrimination: exactly the absent column is reported, not the
            # whole requirement, so the count reflects the real shortfall.
            assert 'before 1 column(s)' in str(excinfo.value)


# =============================================================================
# Test: Lock File Operations
# =============================================================================


@pytest.mark.unit
def test_create_lock_file_creates_file():
    """Test that CreateLockFile creates a lock file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        lockfile_path = CreateLockFile(tmpdir)

        assert os.path.exists(lockfile_path)
        assert 'keepalive' in lockfile_path


@pytest.mark.unit
def test_create_lock_file_returns_path():
    """Test that CreateLockFile returns the correct file path."""
    with tempfile.TemporaryDirectory() as tmpdir:
        lockfile_path = CreateLockFile(tmpdir)

        expected_path = os.path.join(tmpdir, 'keepalive')
        assert lockfile_path == expected_path
        # Discrimination: the returned path is not just a string; the file
        # must actually exist on disk. A regression that returned the
        # expected path string without writing the file would still pass
        # the equality check above but leave the loop unable to find it.
        assert os.path.isfile(lockfile_path)


@pytest.mark.unit
def test_create_lock_file_overwrites_existing():
    """Test that CreateLockFile removes existing file before creating new one."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create first lock file
        lockfile_path1 = CreateLockFile(tmpdir)

        # Create second lock file (should overwrite)
        lockfile_path2 = CreateLockFile(tmpdir)

        assert lockfile_path1 == lockfile_path2
        # Verify it's still a valid file
        assert os.path.exists(lockfile_path2)


@pytest.mark.unit
def test_lock_file_contains_message():
    """Test that lock file contains descriptive message."""
    with tempfile.TemporaryDirectory() as tmpdir:
        lockfile_path = CreateLockFile(tmpdir)

        with open(lockfile_path, 'r') as f:
            content = f.read()

        assert 'stop' in content.lower() or 'remove' in content.lower()
        # Discrimination: the message must reference PROTEUS by name so an
        # operator who finds the file in an unfamiliar directory can tell
        # which simulator owns it. A regression that wrote a generic
        # placeholder ("delete me") would lose that traceability.
        assert 'proteus' in content.lower()


# =============================================================================
# Test: Current State Printing
# =============================================================================


@pytest.mark.unit
def test_print_current_state_with_valid_row():
    """Test that PrintCurrentState accepts valid helpfile row."""
    hf_row = ZeroHelpfileRow()
    hf_row['Time'] = 1.0e8
    hf_row['T_surf'] = 287.0
    hf_row['T_magma'] = 3000.0
    hf_row['P_surf'] = 1.0
    hf_row['Phi_global'] = 0.5
    hf_row['F_atm'] = 100.0
    hf_row['F_int'] = 50.0

    with patch('proteus.utils.coupler.log') as mock_log:
        PrintCurrentState(hf_row)

        # Verify logger was called
        assert mock_log.info.called
        # Discrimination: every populated quantity must produce its own
        # log.info call. The source emits 9 lines (header + Wall time +
        # Time + T_surf + T_magma + P_surf + Phi_global + F_atm + F_int);
        # a regression that fused lines or dropped one would land below 9.
        assert mock_log.info.call_count >= 9


@pytest.mark.unit
def test_print_current_state_includes_time():
    """Test that PrintCurrentState includes Time in output."""
    hf_row = ZeroHelpfileRow()
    hf_row['Time'] = 1.5e8

    with patch('proteus.utils.coupler.log') as mock_log:
        PrintCurrentState(hf_row)

        # Check if Time was in any log call
        log_calls = [str(call) for call in mock_log.info.call_args_list]
        assert any('Model time' in str(call) for call in log_calls)
        # Discrimination: the numeric Time value must appear in the log
        # in %.2e format. A regression that printed the label but dropped
        # the substitution (e.g. broken %-format) would still match
        # 'Model time' but lose the 1.50e+08 fingerprint.
        assert any('1.50e+08' in str(call) for call in log_calls)


@pytest.mark.unit
def test_print_current_state_includes_temperatures():
    """Test that PrintCurrentState includes T_surf and T_magma."""
    hf_row = ZeroHelpfileRow()
    hf_row['T_surf'] = 300.5
    hf_row['T_magma'] = 2500.3

    with patch('proteus.utils.coupler.log') as mock_log:
        PrintCurrentState(hf_row)

        # Verify temperatures were formatted in output
        # (exact matching is difficult due to formatting)
        assert mock_log.info.called
        # Discrimination: the 8.3f-formatted T_surf and T_magma numeric
        # values must appear in the captured log output. A regression that
        # swapped the two labels or dropped the values would surface here.
        log_calls = [str(call) for call in mock_log.info.call_args_list]
        assert any('300.500' in str(call) for call in log_calls)
        assert any('2500.300' in str(call) for call in log_calls)


@pytest.mark.unit
def test_print_current_state_reports_the_vapour_budget_when_rock_vapour_is_present():
    """A row carrying rock vapour reports the pressure split and both masses.

    Whole-planet mass conservation is deliberately relaxed while rock vapour is
    in the atmosphere, so the quantities that let a reader judge the size of the
    imbalance have to reach the log on every iteration rather than only at
    post-processing.
    """
    hf_row = ZeroHelpfileRow()
    hf_row['Time'] = 1.0e8
    hf_row['T_surf'] = 2500.0
    hf_row['T_magma'] = 3000.0
    # P_vol and P_vap are deliberately unequal, and neither equals P_surf, so a
    # regression that printed the same quantity three times cannot pass.
    hf_row['P_surf'] = 3.0e2
    hf_row['P_vol'] = 2.6e2
    hf_row['P_vap'] = 4.0e1
    hf_row['M_atm'] = 7.0e20
    hf_row['M_vaps'] = 1.2e20
    hf_row['Phi_global'] = 0.9
    hf_row['F_atm'] = 1.0e4
    hf_row['F_int'] = 5.0e3

    with patch('proteus.utils.coupler.log') as mock_log:
        PrintCurrentState(hf_row)

    log_calls = [str(call) for call in mock_log.info.call_args_list]
    for label in ('P_vol', 'P_vap', 'M_atm', 'M_vaps'):
        assert any(label in call for call in log_calls), f'{label} missing from the state print'
    # The values, not only the labels: a regression that emitted the labels
    # against the wrong hf_row keys would keep every assertion above.
    for value in ('2.60e+02', '4.00e+01', '7.00e+20', '1.20e+20'):
        assert any(value in call for call in log_calls), f'{value} missing from the state print'


@pytest.mark.unit
def test_print_current_state_omits_the_vapour_budget_without_rock_vapour():
    """With no vapour column the extra lines stay out of the log.

    Edge case: `M_vaps` exactly zero is the default path, where the strict mass
    invariant is enforced and the vapour split carries no information. A stale
    `P_vap` left in the row must not resurrect the block either, since the
    presence of vapour mass is what the relaxation is keyed to.
    """
    hf_row = ZeroHelpfileRow()
    hf_row['Time'] = 1.0e8
    hf_row['T_surf'] = 287.0
    hf_row['T_magma'] = 3000.0
    hf_row['P_surf'] = 1.0
    hf_row['P_vol'] = 1.0
    hf_row['P_vap'] = 5.0  # stale, and must not be enough on its own
    hf_row['M_vaps'] = 0.0
    hf_row['Phi_global'] = 0.5
    hf_row['F_atm'] = 100.0
    hf_row['F_int'] = 50.0

    with patch('proteus.utils.coupler.log') as mock_log:
        PrintCurrentState(hf_row)

    log_calls = [str(call) for call in mock_log.info.call_args_list]
    for label in ('P_vap', 'M_vaps'):
        assert not any(label in call for call in log_calls), f'{label} printed without vapour'
    # Discrimination: the ordinary lines are still there, so the assertions
    # above cannot be satisfied by a print that emitted nothing at all.
    assert any('P_surf' in call for call in log_calls)
    assert any('Phi_global' in call for call in log_calls)


# =============================================================================
# Test: Time Formatting
# =============================================================================


@pytest.mark.unit
def test_get_current_time_returns_string():
    """Test that _get_current_time returns a string."""
    result = _get_current_time()
    assert isinstance(result, str)
    # Discriminating check: the returned string is non-empty and looks like a
    # timestamp (contains a digit and a separator). The sibling test below pins
    # the YYYY-MM-DD shape; this minimal guard rejects an empty string slipping
    # past the isinstance check.
    assert len(result) > 0


@pytest.mark.unit
def test_get_current_time_includes_date():
    """Test that _get_current_time includes date components."""
    result = _get_current_time()

    # Should contain year-month-day pattern
    assert len(result) > 0
    # Check for date-like components
    assert any(c.isdigit() for c in result)


@pytest.mark.unit
def test_get_current_time_is_recent():
    """Test that _get_current_time returns recent timestamp."""
    result = _get_current_time()

    # Should contain current year
    current_year = datetime.now().year
    assert str(current_year) in result
    # Discrimination: the result must NOT contain a future year (e.g. a
    # regression to a hardcoded future date or off-by-one year handling).
    assert str(current_year + 1) not in result


@pytest.mark.unit
def test_get_current_time_format_consistency():
    """Test that _get_current_time returns consistent format."""
    result1 = _get_current_time()
    result2 = _get_current_time()

    # Both should have same length (allowing for second differences)
    assert abs(len(result1) - len(result2)) <= 1
    # Discrimination: the format is '%Y-%m-%d %H:%M:%S %Z'. Pin the YYYY-MM-DD
    # date-separator shape so a regression that switched to a localized
    # format (e.g. 'MM/DD/YYYY') is caught even if it kept the same length.
    assert result1[4] == '-' and result1[7] == '-' and result1[10] == ' '


# =============================================================================
# Test: Edge Cases and Physics Validation
# =============================================================================


@pytest.mark.unit
def test_helpfile_with_realistic_earth_values():
    """Test helpfile with realistic modern Earth values."""
    row = ZeroHelpfileRow()

    # Modern Earth parameters
    row['Time'] = 4.567e9  # age in years
    row['T_surf'] = 288.0  # K, current surface temp
    row['T_magma'] = 1600.0  # K, upper mantle potential temperature (see #466)
    row['P_surf'] = 1.01325  # bar, 1 atm
    row['R_int'] = 3.480e6  # m, dry core radius
    row['M_planet'] = 5.972e24  # kg
    row['F_int'] = 47.0  # W/m2, internal heat flow
    row['F_atm'] = 170.0  # W/m2, net atmospheric heat flux

    hf = CreateHelpfileFromDict(row)

    assert hf['T_surf'].iloc[0] == pytest.approx(288.0)
    assert hf['P_surf'].iloc[0] == pytest.approx(1.01325, rel=1e-4)
    assert hf['M_planet'].iloc[0] == pytest.approx(5.972e24)


@pytest.mark.unit
def test_helpfile_with_extreme_values():
    """Test helpfile with extreme but physically valid values."""
    row = ZeroHelpfileRow()

    # Ultra-hot planet
    row['T_surf'] = 1500.0  # K, dayside temp
    row['P_surf'] = 10000.0  # bar, high pressure
    row['T_magma'] = 6000.0  # K, hot interior

    # Low-mass planet
    row['M_planet'] = 1.0e23  # kg, ~2 Earth masses

    hf = CreateHelpfileFromDict(row)

    assert hf['T_surf'].iloc[0] == pytest.approx(1500.0)
    assert hf['P_surf'].iloc[0] == pytest.approx(10000.0)


@pytest.mark.unit
def test_helpfile_float_precision():
    """Test that helpfile preserves floating-point precision."""
    row = ZeroHelpfileRow()

    # Use a value with many significant figures
    precise_value = 1.23456789e12

    row['M_planet'] = precise_value

    hf = CreateHelpfileFromDict(row)

    assert hf['M_planet'].iloc[0] == pytest.approx(precise_value, rel=1e-8)
    # Discrimination: the stored value must NOT have been truncated to
    # single precision (~7 digits). 1.23456789e12 keeps 9 digits in
    # float64 but only 7 in float32; assert at tighter rel-tol than the
    # primary to surface a regression that downcasted columns.
    assert hf['M_planet'].iloc[0] == pytest.approx(precise_value, rel=1e-12)


@pytest.mark.unit
def test_helpfile_scientific_notation_consistency():
    """Test that scientific notation values are consistent."""
    with tempfile.TemporaryDirectory() as tmpdir:
        row = ZeroHelpfileRow()
        row['Time'] = 1.234e8  # yr
        row['M_planet'] = 5.972e24  # kg
        hf = CreateHelpfileFromDict(row)

        # Write and read back
        WriteHelpfileToCSV(tmpdir, hf)
        hf_read = ReadHelpfileFromCSV(tmpdir)

        assert hf_read['Time'].iloc[0] == pytest.approx(1.234e8, rel=1e-5)
        assert hf_read['M_planet'].iloc[0] == pytest.approx(5.972e24, rel=1e-5)


# =============================================================================
# Test: Version Getter Functions
# =============================================================================


@pytest.mark.unit
def test_get_spider_version():
    """Test that _get_spider_version returns expected version string."""
    from proteus.utils.coupler import _get_spider_version

    version = _get_spider_version()
    assert isinstance(version, str)
    assert version == '0.2.0'


@pytest.mark.unit
def test_get_petsc_version():
    """Test that _get_petsc_version returns expected version string."""
    from proteus.utils.coupler import _get_petsc_version

    version = _get_petsc_version()
    assert isinstance(version, str)
    assert version == '1.3.19.0'


@pytest.mark.unit
def test_get_git_revision_with_mock():
    """Test that _get_git_revision returns git hash."""
    import subprocess

    from proteus.utils.coupler import _get_git_revision

    with patch('subprocess.check_output') as mock_check_output:
        mock_check_output.return_value = b'abc123def456789\n'

        with tempfile.TemporaryDirectory() as tmpdir:
            result = _get_git_revision(tmpdir)

            assert result == 'abc123def456789'
            # Return value must be a plain string, not bytes.
            assert isinstance(result, str)
            mock_check_output.assert_called_once_with(
                ['git', 'rev-parse', 'HEAD'],
                cwd=tmpdir,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )


@pytest.mark.unit
def test_get_socrates_version_with_mock():
    """Test that _get_socrates_version reads version file."""
    from proteus.utils.coupler import _get_socrates_version

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create mock version file
        version_file = os.path.join(tmpdir, 'version')
        with open(version_file, 'w') as f:
            f.write('24.1.0\n')

        # Mock environment variable
        with patch.dict(os.environ, {'RAD_DIR': tmpdir}):
            version = _get_socrates_version()
            assert version == '24.1.0'
            # Discrimination: the trailing newline from the file must be
            # stripped. A regression that returned the raw read would equal
            # '24.1.0\n' and fail downstream version-parse logic that
            # splits on '.' expecting clean numeric components.
            assert '\n' not in version


@pytest.mark.unit
def test_get_socrates_version_raises_without_rad_dir():
    """Test that _get_socrates_version errors when RAD_DIR is missing."""
    from proteus.utils.coupler import _get_socrates_version

    with patch.dict(os.environ, {}, clear=True):
        # Precondition: confirm RAD_DIR is actually absent in the clean
        # env so the missing-env branch is what gets exercised (rather
        # than a leaked outer-process value).
        assert 'RAD_DIR' not in os.environ
        with pytest.raises(EnvironmentError, match='RAD_DIR environment variable is not set'):
            _get_socrates_version()


@pytest.mark.unit
def test_get_agni_version_with_mock():
    """Test that _get_agni_version reads TOML file."""
    from proteus.utils.coupler import _get_agni_version

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create mock Project.toml (AGNI format: top-level version)
        toml_content = b'name = "AGNI"\nversion = "1.8.0"\n'
        toml_path = os.path.join(tmpdir, 'Project.toml')
        with open(toml_path, 'wb') as f:
            f.write(toml_content)

        dirs = {'agni': tmpdir}
        version = _get_agni_version(dirs)

        assert version == '1.8.0'
        # Discrimination: a regression that returned the 'name' field
        # ('AGNI') instead of the version key would still be a non-empty
        # string. Pin the dotted-version shape explicitly.
        assert version.count('.') == 2
        assert version != 'AGNI'


@pytest.mark.unit
def test_get_obliqua_version_with_mock():
    """Test that _get_obliqua_version reads TOML file (mirrors
    _get_agni_version: Obliqua is Julia-backed and cloned/instantiated by
    tools/get_obliqua.sh, so its version is read from the checkout's own
    Project.toml, not from Python package metadata).
    """
    from proteus.utils.coupler import _get_obliqua_version

    with tempfile.TemporaryDirectory() as tmpdir:
        toml_content = b'name = "Obliqua"\nversion = "0.1.0"\n'
        toml_path = os.path.join(tmpdir, 'Project.toml')
        with open(toml_path, 'wb') as f:
            f.write(toml_content)

        dirs = {'obliqua': tmpdir}
        version = _get_obliqua_version(dirs)

        assert version == '0.1.0'
        # Discrimination: a regression that returned the 'name' field
        # ('Obliqua') instead of the version key would still be a
        # non-empty string. Pin the dotted-version shape explicitly.
        assert version.count('.') == 2
        assert version != 'Obliqua'


@pytest.mark.unit
def test_get_lavatmos_version_with_mock():
    """Test that _get_lavatmos_version reports the LAVA_DIR checkout's git hash."""
    from proteus.utils.coupler import _get_lavatmos_version

    with (
        patch.dict(os.environ, {'LAVA_DIR': '/fake/lava'}),
        patch('proteus.utils.coupler._get_git_revision', return_value='abc123def') as mock_rev,
    ):
        version = _get_lavatmos_version()

    assert version == 'abc123def'
    # Discrimination: the hash must come from the LAVA_DIR checkout, not
    # some other directory a regression might pass by mistake.
    mock_rev.assert_called_once_with('/fake/lava')


@pytest.mark.unit
def test_get_lavatmos_version_returns_unknown_without_lava_dir():
    """Test that _get_lavatmos_version handles missing LAVA_DIR."""
    from proteus.utils.coupler import _get_lavatmos_version

    with patch.dict(os.environ, {}, clear=True):
        assert 'LAVA_DIR' not in os.environ

        version = _get_lavatmos_version()

        assert version == 'unknown (LAVA_DIR not set)'


@pytest.mark.unit
def test_get_petitradtrans_version_reads_installed_package_metadata(monkeypatch):
    """_get_petitradtrans_version reads the installed package version without
    importing petitRADTRANS itself."""
    from proteus.utils.coupler import _get_petitradtrans_version

    # Start without the package in sys.modules, whatever ran before this test.
    monkeypatch.delitem(sys.modules, 'petitRADTRANS', raising=False)
    with patch('importlib.metadata.version', return_value='2.7.7') as mock_version:
        version = _get_petitradtrans_version()

    assert version == '2.7.7'
    # Discrimination: the lookup must target petitRADTRANS specifically, not
    # some other distribution name a regression might substitute.
    mock_version.assert_called_once_with('petitRADTRANS')
    assert 'petitRADTRANS' not in sys.modules


@pytest.mark.unit
def test_get_petitradtrans_version_returns_unknown_without_package():
    """_get_petitradtrans_version degrades to an 'unknown' string, rather than
    raising, when petitRADTRANS is not installed."""
    from importlib.metadata import PackageNotFoundError

    from proteus.utils.coupler import _get_petitradtrans_version

    with patch(
        'importlib.metadata.version',
        side_effect=PackageNotFoundError('petitRADTRANS'),
    ) as mock_version:
        version = _get_petitradtrans_version()

    assert version == 'unknown (petitRADTRANS not installed)'
    assert [c.args for c in mock_version.call_args_list] == [('petitRADTRANS',)]


@pytest.mark.unit
def test_get_julia_version_with_mock(monkeypatch):
    """Test that _get_julia_version parses julia --version output."""
    from proteus.utils.coupler import _get_julia_version

    monkeypatch.delenv('PYTHON_JULIAPKG_EXE', raising=False)
    with patch('subprocess.check_output') as mock_check_output:
        mock_check_output.return_value = b'julia version 1.9.3\n'

        version = _get_julia_version()

        assert version == '1.9.3'
        assert isinstance(version, str)
        mock_check_output.assert_called_once_with(['julia', '--version'])


def _julia_version_stub(directory, version: str):
    """Write an executable ``julia`` in ``directory`` that prints ``julia version <version>``."""
    directory.mkdir(parents=True)
    exe = directory / 'julia'
    exe.write_text(f'#!/bin/sh\necho "julia version {version}"\n')
    exe.chmod(0o755)
    return exe


@pytest.mark.unit
@pytest.mark.parametrize(
    ('bound', 'expected'),
    [
        ('executable', '1.13.1'),
        ('unset', '1.12.6'),
        ('not-executable', 'unknown (PYTHON_JULIAPKG_EXE=<bound> is not an executable file)'),
    ],
    ids=['bound-1.13-beside-path-1.12', 'path-1.12-only', 'bound-not-executable'],
)
def test_get_julia_version_names_the_julia_proteus_uses(monkeypatch, tmp_path, bound, expected):
    """The run log names the Julia of PYTHON_JULIAPKG_EXE when it is set, else the PATH one.

    The 2 stubs differ in the minor version, the field PROTEUS checks, so
    a function that asks the default Julia gives 1.12.6 in the first case. A
    set variable that names no executable file is reported as such, not as the
    PATH version, because juliacall does not fall back to PATH.
    """
    from proteus.utils.coupler import _get_julia_version

    path_julia = _julia_version_stub(tmp_path / 'default' / 'bin', '1.12.6')
    bound_julia = _julia_version_stub(tmp_path / 'julia-1.13.1' / 'bin', '1.13.1')
    monkeypatch.setenv('PATH', os.pathsep.join([str(path_julia.parent), '/usr/bin', '/bin']))
    if bound == 'unset':
        monkeypatch.delenv('PYTHON_JULIAPKG_EXE', raising=False)
    else:
        if bound == 'not-executable':
            bound_julia.chmod(0o644)
        monkeypatch.setenv('PYTHON_JULIAPKG_EXE', str(bound_julia))

    version = _get_julia_version()

    assert version == expected.replace('<bound>', str(bound_julia))
    # The default Julia stays first on PATH, so 1.13.1 can only come from the variable.
    assert shutil.which('julia') == str(path_julia)


@pytest.mark.unit
@pytest.mark.parametrize(
    'script',
    ['#!/bin/sh\nexit 3\n', '#!/bin/sh\n', 'no program, no interpreter line\n'],
    ids=['exits-non-zero', 'prints-nothing', 'cannot-execute'],
)
def test_get_julia_version_of_a_broken_bound_binary_is_a_note(monkeypatch, tmp_path, script):
    """A bound binary that fails, prints nothing or cannot run gives the unknown note, no exception.

    These raise CalledProcessError, IndexError and OSError; the run log's
    system line must not stop ``proteus start``.
    """
    from proteus.utils.coupler import _get_julia_version

    exe = tmp_path / 'bin' / 'julia'
    exe.parent.mkdir()
    exe.write_text(script)
    exe.chmod(0o755)
    monkeypatch.setenv('PYTHON_JULIAPKG_EXE', str(exe))

    version = _get_julia_version()

    assert version == f'unknown ({exe} --version reported no version)'
    assert not version[0].isdigit()


@pytest.mark.unit
@pytest.mark.parametrize('bound', ['unset', 'missing-file'])
def test_get_julia_version_without_any_julia_names_what_is_missing(
    monkeypatch, tmp_path, bound
):
    """With no julia on PATH the log says Julia is not installed, or names the unusable variable."""
    from proteus.utils.coupler import _get_julia_version

    empty = tmp_path / 'empty-bin'
    empty.mkdir()
    monkeypatch.setenv('PATH', str(empty))
    missing = tmp_path / 'no-such' / 'julia'
    if bound == 'unset':
        monkeypatch.delenv('PYTHON_JULIAPKG_EXE', raising=False)
    else:
        monkeypatch.setenv('PYTHON_JULIAPKG_EXE', str(missing))

    version = _get_julia_version()

    assert version == (
        'unknown (julia not installed)'
        if bound == 'unset'
        else f'unknown (PYTHON_JULIAPKG_EXE={missing} is not an executable file)'
    )
    assert shutil.which('julia') is None


# =============================================================================
# Test: Print Functions
# =============================================================================


@pytest.mark.unit
def test_print_header():
    """Test that print_header logs header information."""
    from proteus.utils.coupler import print_header

    with patch('proteus.utils.coupler.log') as mock_log:
        print_header()

        # Verify logger was called with header content
        assert mock_log.info.called
        # Check that PROTEUS and copyright year are mentioned
        log_calls = [str(call) for call in mock_log.info.call_args_list]
        assert any('PROTEUS' in str(call) for call in log_calls)


@pytest.mark.unit
def test_print_stoptime_seconds():
    """Test that print_stoptime formats runtime in seconds."""
    from proteus.utils.coupler import print_stoptime

    start_time = datetime.now() - pd.Timedelta(seconds=45)

    with patch('proteus.utils.coupler.log') as mock_log:
        print_stoptime(start_time)

        # Verify logger was called
        assert mock_log.info.called
        # Check that seconds formatting was used
        log_calls = [str(call) for call in mock_log.info.call_args_list]
        assert any('seconds' in str(call) for call in log_calls)


@pytest.mark.unit
def test_print_stoptime_minutes():
    """Test that print_stoptime formats runtime in minutes."""
    from proteus.utils.coupler import print_stoptime

    start_time = datetime.now() - pd.Timedelta(minutes=5, seconds=30)

    with patch('proteus.utils.coupler.log') as mock_log:
        print_stoptime(start_time)

        # Verify minutes formatting was used
        log_calls = [str(call) for call in mock_log.info.call_args_list]
        assert any('minutes' in str(call) for call in log_calls)
        # Discrimination: the minutes branch must NOT also report hours.
        # A regression that dropped the elif and fell through to the
        # hours branch (or printed both labels) would surface here.
        assert not any('hours' in str(call) for call in log_calls)


@pytest.mark.unit
def test_print_stoptime_hours():
    """Test that print_stoptime formats runtime in hours."""
    from proteus.utils.coupler import print_stoptime

    start_time = datetime.now() - pd.Timedelta(hours=2, minutes=15)

    with patch('proteus.utils.coupler.log') as mock_log:
        print_stoptime(start_time)

        # Verify hours formatting was used
        log_calls = [str(call) for call in mock_log.info.call_args_list]
        assert any('hours' in str(call) for call in log_calls)
        # Discrimination: exactly one 'Total runtime' line should land.
        # A regression that printed both 'hours' and the minutes
        # fallback would emit two such lines.
        runtime_lines = [c for c in log_calls if 'Total runtime' in str(c)]
        assert len(runtime_lines) == 1


@pytest.mark.unit
def test_print_system_configuration():
    """Test that print_system_configuration logs system info."""
    from proteus.utils.coupler import print_system_configuration

    dirs = {'fwl': '/path/to/fwl'}

    with patch('proteus.utils.coupler.log') as mock_log:
        with patch('os.getlogin', return_value='testuser'):
            print_system_configuration(dirs)

            # Verify logger was called
            assert mock_log.info.called
            # Check that key system info was logged
            log_calls = [str(call) for call in mock_log.info.call_args_list]
            assert any('Python version' in str(call) for call in log_calls)
            assert any('testuser' in str(call) for call in log_calls)


@pytest.mark.unit
def test_print_system_configuration_fallback_username():
    """Test that print_system_configuration handles OSError for username."""
    from proteus.utils.coupler import print_system_configuration

    dirs = {'fwl': '/path/to/fwl'}

    with patch('proteus.utils.coupler.log') as mock_log:
        with patch('os.getlogin', side_effect=OSError):
            with patch('pwd.getpwuid') as mock_getpwuid:
                mock_getpwuid.return_value.pw_name = 'fallback_user'

                print_system_configuration(dirs)

                # Verify fallback username was used
                assert mock_log.info.called
                # Discrimination: the pwd fallback path must have been
                # taken (a regression that re-raised the OSError instead
                # of falling back would not call pwd.getpwuid). Also pin
                # the fallback username actually appears in the log.
                mock_getpwuid.assert_called_once()
                log_calls = [str(call) for call in mock_log.info.call_args_list]
                assert any('fallback_user' in str(call) for call in log_calls)


# =============================================================================
# Test: Edge Cases and Error Handling
# =============================================================================


@pytest.mark.unit
def test_write_helpfile_validates_missing_keys():
    """Test that WriteHelpfileToCSV raises error for missing keys."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a DataFrame with missing keys
        df = pd.DataFrame({'Time': [1.0]})  # Missing all other required keys

        with pytest.raises(Exception, match='mismatched keys'):
            WriteHelpfileToCSV(tmpdir, df)
        # Discrimination: the validation must short-circuit BEFORE writing
        # the CSV. A regression that wrote first and then raised would
        # leave a corrupted stub file on disk that resume would consume.
        assert not os.path.exists(os.path.join(tmpdir, 'runtime_helpfile.csv'))


@pytest.mark.unit
def test_zero_helpfile_row_is_immutable_structure():
    """Test that ZeroHelpfileRow returns new dict each time."""
    row1 = ZeroHelpfileRow()
    row2 = ZeroHelpfileRow()

    # Modify first row
    row1['Time'] = 100.0

    # Second row should still be zero
    assert row2['Time'] == 0.0
    # Discrimination: the two dicts must be distinct objects (no shared
    # cached singleton). A regression that returned a cached module-level
    # dict would have id(row1) == id(row2) and the mutation above would
    # also alter row2.
    assert row1 is not row2
    assert row1['Time'] == pytest.approx(100.0)


@pytest.mark.unit
def test_helpfile_preserves_column_order():
    """Test that helpfile operations preserve column order."""
    keys = GetHelpfileKeys()
    row = ZeroHelpfileRow()
    hf = CreateHelpfileFromDict(row)

    # Verify column order matches GetHelpfileKeys
    assert list(hf.columns) == keys
    # Discrimination: 'Time' must be the first column. The CSV format
    # used downstream relies on Time leading the row; a regression that
    # alphabetised the schema would still equal-compare key-set but put
    # 'C_kg_atm' or similar at index 0.
    assert hf.columns[0] == 'Time'


@pytest.mark.unit
def test_create_lock_file_with_absolute_path():
    """Test that CreateLockFile works with absolute paths."""
    with tempfile.TemporaryDirectory() as tmpdir:
        abs_path = os.path.abspath(tmpdir)
        lockfile_path = CreateLockFile(abs_path)

        assert os.path.isabs(lockfile_path)
        assert os.path.exists(lockfile_path)


@pytest.mark.unit
def test_extend_helpfile_preserves_dtype():
    """Test that ExtendHelpfile preserves float dtype."""
    row1 = ZeroHelpfileRow()
    row1['Time'] = 1.0
    hf = CreateHelpfileFromDict(row1)

    row2 = ZeroHelpfileRow()
    row2['Time'] = 2.0
    hf_extended = ExtendHelpfile(hf, row2)

    # All columns should be float
    assert hf_extended['Time'].dtype == float
    # Discrimination: every numeric column must stay float64 after extend.
    # A regression that introduced an object dtype (e.g. via mixed-type
    # coercion on a string-valued private key) would surface here.
    assert hf_extended['T_surf'].dtype == float
    assert hf_extended['M_planet'].dtype == float


@pytest.mark.unit
def test_helpfile_handles_large_time_values():
    """Test that helpfile handles large time values (Gyr scale)."""
    row = ZeroHelpfileRow()
    row['Time'] = 4.567e9  # 4.567 Gyr (age of Earth)
    hf = CreateHelpfileFromDict(row)

    assert hf['Time'].iloc[0] == pytest.approx(4.567e9)
    # Discrimination: the Time column must stay float64 so a Gyr-scale
    # value retains its full precision. A regression that coerced Time
    # to int (truncating to 4567000000) would still equal-compare the
    # nominal value at approx() tolerance but lose sub-Myr resolution.
    assert hf['Time'].dtype == float
    assert hf['Time'].iloc[0] == pytest.approx(4.567e9, rel=1e-12)


@pytest.mark.unit
def test_helpfile_handles_negative_fluxes():
    """Test that helpfile handles negative flux values (heat loss)."""
    row = ZeroHelpfileRow()
    row['F_int'] = -50.0  # negative = heat loss from interior
    row['F_atm'] = -100.0  # negative = net radiative cooling
    hf = CreateHelpfileFromDict(row)

    assert hf['F_int'].iloc[0] == pytest.approx(-50.0)
    assert hf['F_atm'].iloc[0] == pytest.approx(-100.0)


# =============================================================================
# Test: Energy-conservation bookkeeping (_populate_energy_residual)
# =============================================================================
#
# The conservation primitive is the per-call energy integral set computed by
# Aragog over its CVODE sub-step trajectory and exposed in helpfile columns
# step_dE_F_int_J / step_dE_F_cmb_J / step_dE_Q_radio_cons_J /
# step_dE_Q_tidal_cons_J / step_solver_residual_J. PROTEUS just cumulatively
# sums these; no helpfile-side trapezoidal interpolation between
# possibly-transient F_cmb snapshots. The cons (frozen-mass) variants of the
# Q sources pair with the frozen-mass E_state_cons_J state variable; the
# legacy state-mass step_dE_Q_radio_J / step_dE_Q_tidal_J columns are kept
# in the schema as instrumentation only and are NOT read by the residual.


def _aragog_row(
    *,
    time_yr: float,
    E_state_cons_J: float,
    step_dE_F_int_J: float = 0.0,
    step_dE_F_cmb_J: float = 0.0,
    step_dE_Q_radio_cons_J: float = 0.0,
    step_dE_Q_tidal_cons_J: float = 0.0,
    step_dE_Q_radio_J: float = 0.0,
    step_dE_Q_tidal_J: float = 0.0,
    step_solver_residual_J: float = 0.0,
    step_dE_state_heat_J: float = 0.0,
    step_dE_impact_J: float = 0.0,
    F_cmb: float = 0.0,
    R_int: float = 6.371e6,
    R_core: float = 3.481e6,
    T_magma: float = 3000.0,
) -> dict:
    """Helper: build a ZeroHelpfileRow populated with the columns the
    energy-residual helper reads. The predicted side is the boundary-flux
    and source increments; the state side is ``step_dE_state_heat_J`` (the
    entropy-transported heat). Uses Earth-like radii by default. The
    instantaneous F_cmb keyword is supported only so the discrimination
    test can prove it is IGNORED by the cumulative-sum logic; it has no
    effect on dE_predicted_cons_J."""
    row = ZeroHelpfileRow()
    row['Time'] = time_yr
    row['E_state_cons_J'] = E_state_cons_J
    row['step_dE_F_int_J'] = step_dE_F_int_J
    row['step_dE_F_cmb_J'] = step_dE_F_cmb_J
    row['step_dE_Q_radio_cons_J'] = step_dE_Q_radio_cons_J
    row['step_dE_Q_tidal_cons_J'] = step_dE_Q_tidal_cons_J
    row['step_dE_Q_radio_J'] = step_dE_Q_radio_J
    row['step_dE_Q_tidal_J'] = step_dE_Q_tidal_J
    row['step_solver_residual_J'] = step_solver_residual_J
    row['step_dE_state_heat_J'] = step_dE_state_heat_J
    row['step_dE_impact_J'] = step_dE_impact_J
    row['F_cmb'] = F_cmb
    row['R_int'] = R_int
    row['R_core'] = R_core
    row['T_magma'] = T_magma
    return row


@pytest.mark.unit
def test_helpfile_keys_include_energy_conservation_columns():
    """Schema must expose the per-call step-delta columns AND the cumulative
    bookkeeping columns. Catches accidental drift if a future cleanup
    removes one. Each step delta is a separate source so the breakdown can
    be reconstructed downstream."""
    keys = GetHelpfileKeys()
    expected = {
        # Predicted-side primitives (boundary + source, frozen-mass).
        'step_dE_F_int_J',
        'step_dE_F_cmb_J',
        'step_dE_Q_radio_cons_J',
        'step_dE_Q_tidal_cons_J',
        'step_solver_residual_J',
        # State-side primitive: the entropy-transported heat content change.
        'step_dE_state_heat_J',
        # Giant-impact re-melt heat injection (enters both residual sides).
        'step_dE_impact_J',
        # Cumulative columns derived from the primitives above.
        'E_state_heat_cons_J',
        'dE_predicted_cons_J',
        'E_residual_cons_J',
        'E_residual_cons_frac',
        'solver_residual_J',
        # Enthalpy columns kept as diagnostics (NOT used for residuals).
        'E_state_cons_J',
        'E_state_J',
        'step_dE_Q_radio_J',
        'step_dE_Q_tidal_J',
        'step_dE_compression_J',
    }
    missing = expected - set(keys)
    assert not missing, f'Energy-conservation keys missing from schema: {missing}'
    assert len(keys) == len(set(keys)), 'Helpfile schema contains duplicate keys'
    # Negative regression: the deprecated state-mass residual columns must
    # stay removed. They masked real signal because the state-dependent
    # rho(P,S)*V mass weighting introduced a non-conservation cross term
    # that grew with mantle cooling.
    deprecated_state_mass = {'dE_predicted_J', 'E_residual_J', 'E_residual_frac'}
    leaked_dep = deprecated_state_mass & set(keys)
    assert not leaked_dep, (
        f'Deprecated state-mass residual columns reappeared in schema: {leaked_dep}'
    )
    # Negative regression: the historical Q_dil/F_dil columns must stay
    # deleted. If a future cleanup adds them back, this test fails loudly.
    forbidden = {'F_dil', 'Q_dil_W', 'step_dE_Q_dil_J'}
    leaked = forbidden & set(keys)
    assert not leaked, f'Deleted dilatation columns reappeared in schema: {leaked}'


@pytest.mark.unit
def test_populate_energy_residual_inactive_when_E_state_cons_zero():
    """Non-Aragog modules leave E_state_cons_J at 0. The bookkeeping
    helper must short-circuit: cons residual + solver_residual columns
    stay at 0.0, NEVER NaN, even when step deltas happen to be non-zero.
    NaN would propagate into cumulative sums and silently corrupt
    downstream rows."""
    hf = CreateHelpfileFromDict(_aragog_row(time_yr=0.0, E_state_cons_J=0.0))
    new_row = _aragog_row(
        time_yr=1.0,
        E_state_cons_J=0.0,
        step_dE_F_int_J=-1.0e25,
        step_dE_F_cmb_J=+1.0e25,
        step_solver_residual_J=+1.0e10,
    )

    _populate_energy_residual(hf, new_row)

    assert new_row['dE_predicted_cons_J'] == pytest.approx(0.0)
    assert new_row['E_residual_cons_J'] == pytest.approx(0.0)
    assert new_row['E_residual_cons_frac'] == pytest.approx(0.0)
    assert new_row['solver_residual_J'] == pytest.approx(0.0)


@pytest.mark.unit
def test_populate_energy_residual_anchor_row_is_zero():
    """Row 0 of an Aragog run is the anchor: by definition there is no
    prior state to integrate against. dE_predicted_cons, the cons
    residual, AND solver_residual_J must all be exactly 0 even when
    E_state_cons_J is large (~1e31 J for Earth) AND the per-call step
    deltas + step_solver_residual_J happen to be populated (Aragog
    reports them on the first call too, but they are conventionally
    ignored at the anchor)."""
    empty_hf = pd.DataFrame(columns=GetHelpfileKeys())
    new_row = _aragog_row(
        time_yr=0.0,
        E_state_cons_J=1.234e31,
        step_dE_F_int_J=-9.99e30,  # large but must be ignored at anchor
        step_dE_F_cmb_J=+5.55e30,
        step_solver_residual_J=+1.0e15,  # also ignored at anchor
    )

    _populate_energy_residual(empty_hf, new_row)

    assert new_row['dE_predicted_cons_J'] == pytest.approx(0.0)
    assert new_row['E_residual_cons_J'] == pytest.approx(0.0)
    assert new_row['E_residual_cons_frac'] == pytest.approx(0.0)
    assert new_row['solver_residual_J'] == pytest.approx(0.0)


@pytest.mark.unit
def test_populate_energy_residual_cumulative_sum_across_three_rows():
    """Synthetic 3-row trajectory with asymmetric step deltas. Cumulative
    dE_predicted_cons at row N must equal the sum of step deltas for
    rows 1..N (using the cons sources). The asymmetry (different
    magnitudes per row) catches an off-by-one in which the prior row's
    dE_predicted_cons_J is being used as the running total. Also
    asserts solver_residual_J accumulates linearly: a regression that
    used the prior-row value as the starting point would miss the
    fact that step_solver_residual_J is itself the per-call increment.
    """

    E0 = 1.0e31
    # Three asymmetric increments, all sources active.
    row0 = _aragog_row(time_yr=0.0, E_state_cons_J=E0)
    hf = CreateHelpfileFromDict(row0)

    # Step 1: cooling dominates.
    delta_1_F_int = -3.0e29
    delta_1_Q_radio = +1.0e29
    expected_dE_pred_1 = delta_1_F_int + delta_1_Q_radio  # = -2.0e29
    E1 = E0 + expected_dE_pred_1
    solver_inc_1 = +2.0e22  # tiny solver residual increment, machine-precision-like
    row1 = _aragog_row(
        time_yr=10.0,
        E_state_cons_J=E1,
        step_dE_F_int_J=delta_1_F_int,
        step_dE_Q_radio_J=delta_1_Q_radio,
        step_solver_residual_J=solver_inc_1,
        # Self-consistent run: the entropy-transported heat per step equals
        # the predicted boundary+source increment, so the residual is zero.
        step_dE_state_heat_J=delta_1_F_int + delta_1_Q_radio,
    )
    _populate_energy_residual(hf, row1)
    hf = ExtendHelpfile(hf, row1)

    # Step 2: F_cmb heat input > cooling, net warming.
    delta_2_F_int = -2.0e29
    delta_2_F_cmb = +5.0e29
    expected_dE_pred_2 = expected_dE_pred_1 + delta_2_F_int + delta_2_F_cmb  # = +1e29
    E2 = E0 + expected_dE_pred_2
    solver_inc_2 = -3.0e22  # negative increment to discriminate sum-vs-overwrite
    row2 = _aragog_row(
        time_yr=25.0,
        E_state_cons_J=E2,
        step_dE_F_int_J=delta_2_F_int,
        step_dE_F_cmb_J=delta_2_F_cmb,
        step_solver_residual_J=solver_inc_2,
        step_dE_state_heat_J=delta_2_F_int + delta_2_F_cmb,
    )
    _populate_energy_residual(hf, row2)
    hf = ExtendHelpfile(hf, row2)

    # Step 3: F_cmb adds energy from below.
    delta_3_F_cmb = +1.0e29
    delta_3_F_int = -4.0e29
    expected_dE_pred_3 = expected_dE_pred_2 + delta_3_F_cmb + delta_3_F_int  # = -2e29
    E3 = E0 + expected_dE_pred_3
    solver_inc_3 = +5.0e22
    row3 = _aragog_row(
        time_yr=50.0,
        E_state_cons_J=E3,
        step_dE_F_cmb_J=delta_3_F_cmb,
        step_dE_F_int_J=delta_3_F_int,
        step_solver_residual_J=solver_inc_3,
        step_dE_state_heat_J=delta_3_F_cmb + delta_3_F_int,
    )
    _populate_energy_residual(hf, row3)

    assert row1['dE_predicted_cons_J'] == pytest.approx(expected_dE_pred_1, rel=1e-12)
    assert row2['dE_predicted_cons_J'] == pytest.approx(expected_dE_pred_2, rel=1e-12)
    assert row3['dE_predicted_cons_J'] == pytest.approx(expected_dE_pred_3, rel=1e-12)

    # Self-consistent trajectory => zero cons residual at every row.
    assert abs(row1['E_residual_cons_J']) < 1e-3 * abs(E1 - E0)
    assert abs(row3['E_residual_cons_frac']) < 1e-10

    # solver_residual_J is the running sum of step_solver_residual_J;
    # ExtendHelpfile only persists row1 and row2 to hf at this point
    # (row3 is still in flight), so row3's value is row2-cumulative
    # plus its own increment.
    assert row1['solver_residual_J'] == pytest.approx(solver_inc_1, rel=1e-12)
    assert row2['solver_residual_J'] == pytest.approx(solver_inc_1 + solver_inc_2, rel=1e-12)
    assert row3['solver_residual_J'] == pytest.approx(
        solver_inc_1 + solver_inc_2 + solver_inc_3, rel=1e-12
    )


@pytest.mark.unit
def test_populate_energy_residual_ignores_instantaneous_F_cmb_spike():
    """Discriminating test for the bug that motivated the per-call
    integral rewrite: a single transient spike in the instantaneous
    F_cmb column (which Aragog can report at a CVODE phase-boundary
    moment) must NOT contaminate dE_predicted_cons_J. Only the
    integrated step deltas contribute. We construct a row where
    instantaneous F_cmb is set to an absurd 1e23 W/m^2 (the historical
    bug pattern) but the per-call step delta is physical; assert the
    cumulative is governed by the step delta alone."""
    E0 = 1.0e31
    row0 = _aragog_row(time_yr=0.0, E_state_cons_J=E0)
    hf = CreateHelpfileFromDict(row0)

    # Physical step delta: -1e29 J (mild cooling), matched on both sides.
    physical_delta = -1.0e29
    row1 = _aragog_row(
        time_yr=10.0,
        E_state_cons_J=E0 + physical_delta,
        step_dE_F_int_J=physical_delta,
        step_dE_state_heat_J=physical_delta,
        # Catastrophic instantaneous spike; must be IGNORED.
        F_cmb=1.0e23,
    )
    _populate_energy_residual(hf, row1)

    # If the helper used the instantaneous spike, dE_predicted_cons
    # would be wildly different from -1e29 (the spike-driven
    # trapezoid would give something like ~1e30 over a 10 yr step).
    # With step-delta logic the result is exactly the physical delta
    # to FP precision.
    assert row1['dE_predicted_cons_J'] == pytest.approx(physical_delta, rel=1e-12)
    assert abs(row1['E_residual_cons_J']) < 1e-3 * abs(physical_delta)


@pytest.mark.unit
def test_populate_energy_residual_frac_normalises_safely_when_dE_tiny():
    """At quiescent steady state, dE_actual_cons can be much smaller
    than 1 J in absolute value. Naive division would amplify
    bookkeeping noise to arbitrarily large fractions. The helper
    floors the divisor at 1 J, so for a tiny dE_actual_cons the
    fractional residual stays bounded and interpretable. We use
    E_state_cons_J = 100 J (small but non-zero so the inactive-path
    guard does NOT trigger) so the 0.5 J perturbation survives
    float64 cancellation; the floor logic itself is the quantity
    under test, not the realistic E magnitude."""
    E0 = 100.0  # J (not realistic; chosen so 0.5 J survives FP)
    row0 = _aragog_row(time_yr=0.0, E_state_cons_J=E0)
    hf = CreateHelpfileFromDict(row0)

    # State-heat increment = +0.5 J, predicted = 0 (no step deltas set), so
    # the residual is +0.5 J against a cumulative state heat of +0.5 J.
    row1 = _aragog_row(time_yr=1.0, E_state_cons_J=E0, step_dE_state_heat_J=0.5)
    _populate_energy_residual(hf, row1)

    # Without flooring this would be 0.5 / 0.5 = 1.0; with floor at 1 J
    # the divisor stays >= 1 and the fraction stays within [-1, 1].
    assert row1['E_residual_cons_J'] == pytest.approx(0.5)
    assert abs(row1['E_residual_cons_frac']) <= 1.0
    # Specifically: 0.5 / max(0.5, 1.0) = 0.5.
    assert row1['E_residual_cons_frac'] == pytest.approx(0.5)


@pytest.mark.unit
def test_populate_energy_residual_residual_detects_missing_source():
    """Conservation residual must surface a missing source. We construct a
    'real' planet whose entropy-transported heat content actually ROSE by
    5e29 J because of a fictional unreported source, but Aragog (in this
    scenario) only reported the cooling boundary-flux delta (-3e29 J). The
    residual is the state-heat side minus the predicted side, +8e29 J, sign
    and magnitude both meaningful. Catches a regression where the helper
    would silently zero residuals or apply the wrong sign convention."""
    E0 = 1.0e31
    row0 = _aragog_row(time_yr=0.0, E_state_cons_J=E0)
    hf = CreateHelpfileFromDict(row0)

    # Hold the enthalpy snapshot E_state_cons_J fixed at E0 and let the
    # entropy-transported heat carry the true rise. The reverted enthalpy-
    # anchor logic would read zero state change and report only +3e29; the
    # state-heat logic reports +8e29. The two regimes therefore disagree, so
    # this assertion fails on a revert rather than passing for both.
    actual_dE = +5.0e29  # true heat content rise (state side)
    reported_step_delta = -3.0e29  # Aragog only reported the cooling flux
    row1 = _aragog_row(
        time_yr=100.0,
        E_state_cons_J=E0,
        step_dE_F_int_J=reported_step_delta,
        step_dE_state_heat_J=actual_dE,
    )
    _populate_energy_residual(hf, row1)

    expected_residual = actual_dE - reported_step_delta  # = +8e29 J
    assert row1['dE_predicted_cons_J'] == pytest.approx(reported_step_delta, rel=1e-12)
    assert row1['E_state_heat_cons_J'] == pytest.approx(actual_dE, rel=1e-12)
    assert row1['E_residual_cons_J'] == pytest.approx(expected_residual, rel=1e-12)
    # Reverted enthalpy-anchor logic would give actual_dE=0 -> residual +3e29.
    enthalpy_anchor_residual = 0.0 - reported_step_delta
    assert abs(expected_residual - enthalpy_anchor_residual) > 1e29
    # E_residual_cons_frac should be O(1); residual is comparable to actual.
    assert abs(row1['E_residual_cons_frac']) > 0.5


@pytest.mark.unit
def test_populate_energy_residual_excludes_compression_from_predicted():
    """The compression term must NOT enter the predicted side.

    ``step_dE_compression_J`` is an enthalpy-framed quantity retained only
    as a diagnostic; the entropy-transported heat already carries the full
    thermodynamic content. We set a large compression value alongside a
    physical boundary-flux delta and assert the predicted increment equals
    the flux delta alone. If compression leaked back into the sum (the
    behaviour being reverted) the predicted value would shift by the
    compression magnitude, which the discrimination guard rules out.
    """
    E0 = 1.0e31
    row0 = _aragog_row(time_yr=0.0, E_state_cons_J=E0)
    hf = CreateHelpfileFromDict(row0)

    flux_delta = -2.0e29
    compression = +7.0e29  # large, opposite sign; must be ignored
    row1 = _aragog_row(
        time_yr=10.0,
        E_state_cons_J=E0 + flux_delta,
        step_dE_F_int_J=flux_delta,
        step_dE_state_heat_J=flux_delta,
    )
    row1['step_dE_compression_J'] = compression
    _populate_energy_residual(hf, row1)

    assert row1['dE_predicted_cons_J'] == pytest.approx(flux_delta, rel=1e-12)
    # Compression excluded on both sides => residual stays at zero, not at
    # the compression magnitude.
    assert abs(row1['E_residual_cons_J']) < 1e-3 * abs(compression)


@pytest.mark.unit
def test_populate_energy_residual_predicted_uses_live_mass_heating():
    """The predicted side uses the live-density heating variants, matching the
    live-density state side.

    The state side integrates rho(P,S) (live EOS density), so the heating
    sources on the predicted side must use the same mass frame: the live
    step_dE_Q_radio_J / step_dE_Q_tidal_J, not the frozen-mass *_cons
    variants. We give the live and frozen radiogenic increments different
    values and assert the predicted side tracks the live one. If the residual
    reverted to the frozen-mass variant the predicted increment would differ
    by the live-minus-frozen gap, which the discrimination guard rejects.
    """
    E0 = 1.0e31
    row0 = _aragog_row(time_yr=0.0, E_state_cons_J=E0)
    hf = CreateHelpfileFromDict(row0)

    live_radio = +1.0e29
    frozen_radio = +4.0e29  # deliberately different; must be IGNORED
    row1 = _aragog_row(
        time_yr=10.0,
        E_state_cons_J=E0 + live_radio,
        step_dE_Q_radio_J=live_radio,
        step_dE_Q_radio_cons_J=frozen_radio,
        step_dE_state_heat_J=live_radio,
    )
    _populate_energy_residual(hf, row1)

    assert row1['dE_predicted_cons_J'] == pytest.approx(live_radio, rel=1e-12)
    # Frozen-mass variant would have given +4e29; guard the gap.
    assert abs(row1['dE_predicted_cons_J'] - frozen_radio) > 1e29
    assert abs(row1['E_residual_cons_J']) < 1e-3 * abs(live_radio)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_populate_energy_residual_is_invariant_across_a_giant_impact():
    """A giant-impact re-melt is booked on both sides, leaving the residual closed.

    The re-melt injects mantle-scale heat as an entropy jump between solver
    calls, so no per-call state integral carries it. The booking enters the
    impact heat on BOTH cumulatives: the state side gains the heat that was
    actually added, the predicted side gains the impact as an energy source,
    and the residual is unchanged across the impact. A one-sided booking would
    shift the residual by the full injection, which dwarfs every physical
    increment here, so closure is the discriminating signature.
    """
    E0 = 1.0e31
    row0 = _aragog_row(time_yr=0.0, E_state_cons_J=E0)
    hf = CreateHelpfileFromDict(row0)

    # Ordinary cooling step before the impact.
    cool = -2.0e29
    row1 = _aragog_row(
        time_yr=10.0,
        E_state_cons_J=E0 + cool,
        step_dE_F_int_J=cool,
        step_dE_state_heat_J=cool,
    )
    _populate_energy_residual(hf, row1)
    hf = ExtendHelpfile(hf, row1)
    residual_before = row1['E_residual_cons_J']

    # Impact row: the solve itself cooled a little more, then the re-melt
    # injected mantle-scale heat (two orders above the step increments).
    dE_impact = +5.0e30
    row2 = _aragog_row(
        time_yr=20.0,
        E_state_cons_J=E0 + 2 * cool + dE_impact,
        step_dE_F_int_J=cool,
        step_dE_state_heat_J=cool,
        step_dE_impact_J=dE_impact,
    )
    _populate_energy_residual(hf, row2)

    # Both cumulatives carry the injection.
    assert row2['dE_predicted_cons_J'] == pytest.approx(2 * cool + dE_impact, rel=1e-12)
    assert row2['E_state_heat_cons_J'] == pytest.approx(2 * cool + dE_impact, rel=1e-12)
    # The residual is invariant across the impact: booked, not leaked.
    assert row2['E_residual_cons_J'] == pytest.approx(residual_before, abs=1e-3 * abs(cool))
    # Discrimination: booking on only one side would shift the residual by the
    # full 5e30 J injection, twenty-five times the physical step increment.
    assert abs(dE_impact) > 20 * abs(cool)

    # Boundary case: a zero-impact row must reduce to the ordinary bookkeeping,
    # so the column's default cannot perturb quiet steps.
    row3 = _aragog_row(
        time_yr=30.0,
        E_state_cons_J=E0 + 3 * cool + dE_impact,
        step_dE_F_int_J=cool,
        step_dE_state_heat_J=cool,
        step_dE_impact_J=0.0,
    )
    hf = ExtendHelpfile(hf, row2)
    _populate_energy_residual(hf, row3)
    assert row3['E_residual_cons_J'] == pytest.approx(
        row2['E_residual_cons_J'], abs=1e-3 * abs(cool)
    )


@pytest.mark.unit
def test_get_proteus_directories_has_required_keys():
    """Sanity: the directory dict exposes the keys the runtime depends on."""
    dirs = get_proteus_directories(outdir='unit-test')
    # Module-source paths still referenced at runtime.
    required_keys = (
        'proteus',
        'agni',
        'spider',
        'aragog',
        'zalmoxis',
        'vulcan',
        'obliqua',
        'tools',
        'utils',
        'input',
    )
    for required in required_keys:
        assert required in dirs, f"missing required directory key '{required}'"
    # Per-run output subtree.
    for required in (
        'output',
        'output/data',
        'output/offchem',
        'output/observe',
        'output/plots',
    ):
        assert required in dirs


@pytest.mark.unit
def test_get_proteus_directories_editable_submodule_paths():
    """Each editable FWL submodule maps to its on-disk sibling directory.

    Aragog / Zalmoxis / VULCAN / Obliqua are installed via the
    ``tools/get_*.sh`` scripts as editable sibling checkouts inside the
    PROTEUS root. The paths are case-sensitive on Linux: Aragog clones to
    ``aragog/``, Zalmoxis to ``Zalmoxis/``, VULCAN to ``VULCAN/``, Obliqua
    to ``Obliqua/`` (per ``tools/get_obliqua.sh``'s own default ``dest``).
    Pin the case here so a doctor command or runtime path-resolver does
    not silently look in the wrong directory.
    """
    dirs = get_proteus_directories(outdir='unit-test')
    # Path basename must match the on-disk casing the get_*.sh scripts use.
    assert os.path.basename(dirs['aragog']) == 'aragog'
    assert os.path.basename(dirs['zalmoxis']) == 'Zalmoxis'
    assert os.path.basename(dirs['vulcan']) == 'VULCAN'
    assert os.path.basename(dirs['obliqua']) == 'Obliqua'
    # Each path is anchored at the PROTEUS root (the parent of the
    # editable checkout), not somewhere else like /tmp or site-packages.
    assert os.path.dirname(dirs['aragog']) == dirs['proteus']
    assert os.path.dirname(dirs['zalmoxis']) == dirs['proteus']
    assert os.path.dirname(dirs['vulcan']) == dirs['proteus']
    assert os.path.dirname(dirs['obliqua']) == dirs['proteus']


# ============================================================================
# Configurable output root (PROTEUS_OUTPUT_PATH)
# ============================================================================


@pytest.mark.unit
def test_get_output_root_defaults_to_output_under_root_when_env_unset(monkeypatch):
    """With PROTEUS_OUTPUT_PATH unset, output stays at <root>/output.

    This is the historical default; nothing may change for users who never
    set the variable, so the resolved root must be exactly the ``output``
    subdirectory of the installation root.
    """
    monkeypatch.delenv('PROTEUS_OUTPUT_PATH', raising=False)
    root = '/some/proteus/root'
    result = coupler_mod.get_output_root(root)
    assert result == os.path.join(root, 'output')
    # A regression that dropped the join and returned the bare root, or one
    # that appended a doubled 'output/output', would both fail this.
    assert os.path.basename(result) == 'output'
    assert os.path.dirname(result) == root


@pytest.mark.unit
def test_get_output_root_uses_env_var_verbatim_when_set(monkeypatch):
    """A set PROTEUS_OUTPUT_PATH overrides the default, ignoring <root>.

    The override must win regardless of the installation root, and the
    installation root must NOT appear anywhere in the resolved path: the
    whole point is to relocate output off the code tree.
    """
    override = '/scratch/user/proteus_output'
    monkeypatch.setenv('PROTEUS_OUTPUT_PATH', override)
    root = '/opt/PROTEUS'
    result = coupler_mod.get_output_root(root)
    assert result == override
    # Precedence guard: the code root must not be spliced in front of or
    # behind the override (a naive os.path.join(root, env) bug would do this).
    assert root not in result


@pytest.mark.unit
@pytest.mark.parametrize(
    'blank',
    ['', '   ', '\t', '\n'],
    ids=['empty', 'spaces', 'tab', 'newline'],
)
def test_get_output_root_treats_blank_env_as_unset(monkeypatch, blank):
    """An empty or whitespace-only value falls back to the default.

    Edge case: shell scripts frequently export ``PROTEUS_OUTPUT_PATH=""``.
    Honouring that literally would send all output to a path rooted at the
    empty string (cwd), silently scattering results; it must instead behave
    as if the variable were never set.
    """
    monkeypatch.setenv('PROTEUS_OUTPUT_PATH', blank)
    root = '/opt/PROTEUS'
    result = coupler_mod.get_output_root(root)
    assert result == os.path.join(root, 'output')
    # Discrimination guard: a literal-empty-string bug would yield 'output'
    # relative to cwd (dirname == '' or cwd), not anchored at the code root.
    assert os.path.dirname(result) == root


@pytest.mark.unit
def test_get_output_root_expands_user_and_env_references(monkeypatch):
    """~ and $VAR references in the override are expanded, not left literal.

    Cluster users set values like ``$TMPDIR/proteus`` or ``~/runs``; passing
    those through unexpanded would create directories with literal ``~`` or
    ``$TMPDIR`` names.
    """
    monkeypatch.setenv('HOME', '/home/tester')
    monkeypatch.setenv('MY_SCRATCH', '/scratch/tester')
    monkeypatch.setenv('PROTEUS_OUTPUT_PATH', '~/runs')
    assert coupler_mod.get_output_root('/opt/PROTEUS') == '/home/tester/runs'
    # Environment-variable reference in the value must also expand.
    monkeypatch.setenv('PROTEUS_OUTPUT_PATH', '$MY_SCRATCH/proteus')
    result = coupler_mod.get_output_root('/opt/PROTEUS')
    assert result == '/scratch/tester/proteus'
    # Guard: the raw sentinel must not survive expansion.
    assert '$MY_SCRATCH' not in result and '~' not in result


@pytest.mark.unit
def test_get_proteus_directories_routes_all_output_subdirs_through_env(monkeypatch):
    """Every output* key is rooted at PROTEUS_OUTPUT_PATH, code keys are not.

    Verifies the wiring end to end: when the override is set, the run
    directory and each of its data/observe/offchem/plots subdirectories must
    live under the override joined with the run name, while source-tree keys
    (proteus, input, ...) stay anchored at the installation root.
    """
    override = '/scratch/user/out'
    monkeypatch.setenv('PROTEUS_OUTPUT_PATH', override)
    dirs = get_proteus_directories(outdir='run-42')

    run_dir = os.path.join(override, 'run-42')
    assert dirs['output'] == run_dir
    # Each subdirectory is the run dir plus its fixed leaf name; a swapped or
    # dropped leaf (e.g. plots written under data) would fail here.
    assert dirs['output/data'] == os.path.join(run_dir, 'data')
    assert dirs['output/observe'] == os.path.join(run_dir, 'observe')
    assert dirs['output/offchem'] == os.path.join(run_dir, 'offchem')
    assert dirs['output/plots'] == os.path.join(run_dir, 'plots')
    # Code-tree keys are unaffected by the output override.
    assert dirs['output'].startswith(override)
    assert not dirs['proteus'].startswith(override)
    assert not dirs['input'].startswith(override)
    assert dirs['input'] == os.path.join(dirs['proteus'], 'input')


@pytest.mark.unit
def test_get_proteus_directories_unset_env_matches_legacy_layout(monkeypatch):
    """With the override unset, output* keys keep the <root>/output/<run> layout.

    Back-compatibility contract: the presence of the new code path must not
    perturb the default paths that existing runs and resume logic depend on.
    """
    monkeypatch.delenv('PROTEUS_OUTPUT_PATH', raising=False)
    dirs = get_proteus_directories(outdir='run-legacy')

    expected_root = os.path.join(dirs['proteus'], 'output')
    assert dirs['output'] == os.path.join(expected_root, 'run-legacy')
    assert dirs['output/data'] == os.path.join(expected_root, 'run-legacy', 'data')
    # The run subtree is nested exactly one 'output' level under the code root,
    # not doubled (a '<root>/output/output/<run>' regression would fail).
    assert dirs['output'].count(os.sep + 'output' + os.sep) == 1


# ============================================================================
# Issue #677 mass-conservation invariant tests
# ============================================================================


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_assert_mass_conservation_passes_when_invariants_hold():
    """assert_mass_conservation accepts a row where the atmosphere fits inside
    the planet and M_vol_atm agrees with the species masses it is summed from.

    Physical scenario: post-outgas state with a non-trivial volatile-only
    atmosphere. M_atm = 4.6e24 kg (close to Earth's mantle), M_planet = 5.97e24
    kg (1 M_earth). M_vol_atm is set from the species sum so the bookkeeping
    half is exercised rather than skipped by its zero guard, and the species are
    split asymmetrically (one dominant plus traces) so a summation regression
    moves the total instead of cancelling out.
    """
    from proteus.utils.constants import vol_gas_list
    from proteus.utils.coupler import assert_mass_conservation

    hf_row = {'M_planet': 5.97e24}
    # Asymmetric split of a 4.6e24 kg atmosphere over the volatile and noble
    # species. Rock vapours are absent: this is the vapourise = false path.
    weights = [1.0] + [0.01] * (len(vol_gas_list) - 1)
    norm = sum(weights)
    for s, w in zip(vol_gas_list, weights):
        hf_row[s + '_kg_atm'] = 4.6e24 * w / norm
    hf_row['M_vol_atm'] = sum(hf_row[s + '_kg_atm'] for s in vol_gas_list)
    hf_row['M_atm'] = hf_row['M_vol_atm']

    assert assert_mass_conservation(hf_row) is None
    # The same row is accepted with the planet-mass half switched off, so that
    # keyword relaxes an invariant rather than changing what a valid row means.
    assert assert_mass_conservation(hf_row, require_atm_le_planet=False) is None
    # Discriminating checks: the atmosphere is strictly inside the planet (not
    # vacuously zero), the bookkeeping half really ran (M_vol_atm > 0 opens its
    # guard), and the species sum closes exactly.
    assert 0.0 < hf_row['M_atm'] < hf_row['M_planet']
    assert hf_row['M_vol_atm'] > 0.0
    species_sum = sum(hf_row[s + '_kg_atm'] for s in vol_gas_list)
    assert math.isclose(species_sum, hf_row['M_vol_atm'], rel_tol=1e-12)
    # The split is asymmetric, so the sum is order-sensitive in a way an
    # all-equal split would hide.
    masses = [hf_row[s + '_kg_atm'] for s in vol_gas_list]
    assert max(masses) > 10.0 * min(masses)


@pytest.mark.unit
def test_assert_mass_conservation_fails_when_M_atm_exceeds_M_planet():
    """assert_mass_conservation hard-fails when M_atm > M_planet (the issue #677 symptom).

    Discriminating: M_atm = 7.2e24 vs M_planet = 5.97e24, a 21 percent
    excess, well above the 1e-6 tolerance. Must raise RuntimeError with
    a message naming the M_atm and M_planet values.
    """
    from proteus.utils.coupler import assert_mass_conservation

    hf_row = {
        'M_atm': 7.2e24,  # Atmosphere exceeds planet (the issue #677 symptom)
        'M_planet': 5.97e24,
    }
    # The row carries no M_vol_atm, so the bookkeeping half is skipped by its
    # zero guard and the planet-mass half is the only one that can fire.
    with pytest.raises(RuntimeError, match='Mass conservation violation'):
        assert_mass_conservation(hf_row)
    # Discrimination: confirm the excess is well above the 1e-6 tolerance
    # so the test is exercising the violation branch, not riding the
    # numerical edge. M_atm/M_planet should exceed 1.0 by ~21 percent.
    assert hf_row['M_atm'] / hf_row['M_planet'] > 1.2
    # And the hf_row dict must NOT be mutated by the failed call (so
    # downstream callers can inspect the row that triggered the raise).
    assert hf_row['M_atm'] == pytest.approx(7.2e24)


@pytest.mark.unit
def test_assert_mass_conservation_fails_when_species_sum_disagrees():
    """assert_mass_conservation hard-fails when sum(s_kg_atm) != M_vol_atm.

    Edge case: per-species kg_atm values are stale or a species is missing
    from the M_vol_atm sum loop. Discriminating: the species sum is only
    87 percent of the declared M_vol_atm, a 13 percent disagreement that is
    five orders above the 1e-6 tolerance.
    """
    from proteus.utils.constants import vol_gas_list
    from proteus.utils.coupler import assert_mass_conservation

    hf_row = {
        'M_atm': 4.6e24,
        'M_vol_atm': 4.6e24,
        'M_planet': 5.97e24,
    }
    # Intentionally under-report: per-species sum is only ~87 percent of M_vol_atm.
    per_species = (0.87 * 4.6e24) / len(vol_gas_list)
    for s in vol_gas_list:
        hf_row[s + '_kg_atm'] = per_species
    with pytest.raises(RuntimeError, match='M_vol_atm bookkeeping inconsistency'):
        assert_mass_conservation(hf_row)
    # Discrimination: the M_atm <= M_planet invariant must HOLD here so
    # the failure must come from the per-species bookkeeping path, not
    # from the M_atm > M_planet path. Pin both legs.
    assert hf_row['M_atm'] < hf_row['M_planet']
    species_sum = sum(hf_row[s + '_kg_atm'] for s in vol_gas_list)
    assert species_sum < 0.9 * hf_row['M_vol_atm']


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_assert_mass_conservation_accepts_noble_gas_inventory():
    """A trace noble-gas inventory must not trip M_vol_atm check.

    M_vol_atm is defined as the atmospheric mass of volatiles AND noble gases,
    with rock vapour excluded. Summing the check over the reactive volatiles
    alone would omit the noble gases and raise.

    Discriminating: the noble gases hold 5e16 kg against 1.1e19 kg of reactive
    volatiles, a 0.45 percent contribution.
    """
    from proteus.utils.constants import noble_gases, vol_gas_list
    from proteus.utils.coupler import assert_mass_conservation

    hf_row = {'M_planet': 5.97e24}
    for s in vol_gas_list:
        hf_row[s + '_kg_atm'] = 0.0
    for s in vol_list:
        hf_row[s + '_kg_atm'] = 1e18
    for s in noble_gases:
        hf_row[s + '_kg_atm'] = 1e16
    hf_row['M_vol_atm'] = sum(hf_row[s + '_kg_atm'] for s in vol_gas_list)
    hf_row['M_atm'] = hf_row['M_vol_atm']

    # Must not raise: the row is internally consistent by construction.
    assert assert_mass_conservation(hf_row) is None

    # Discrimination guard: confirm the noble contribution really is large
    # enough to have tripped a vol_list-only check at the default tolerance.
    reactive_only = sum(hf_row[s + '_kg_atm'] for s in vol_list)
    noble_frac = abs(hf_row['M_vol_atm'] - reactive_only) / hf_row['M_vol_atm']
    assert noble_frac > 1e-6 * 1e3

    # And the healthy row must still satisfy the primary mass invariant.
    assert hf_row['M_atm'] < hf_row['M_planet']


@pytest.mark.unit
def test_assert_mass_conservation_skips_when_M_planet_zero():
    """assert_mass_conservation gracefully handles pre-IC state where M_planet=0.

    Edge case: at the very first call site M_planet may not yet be set
    (still 0 from ZeroHelpfileRow). The assertion must not false-positive
    in that regime.
    """
    from proteus.utils.coupler import assert_mass_conservation

    hf_row = {
        'M_atm': 1e10,  # something
        'M_planet': 0.0,  # not yet computed
    }
    # Must not raise; the M_planet=0 short-circuit handles the pre-IC case.
    result = assert_mass_conservation(hf_row)
    assert result is None  # contract: M_planet=0 short-circuits the conservation check
    # Discriminating check: M_atm is non-zero, so only the M_planet=0 skip branch
    # can produce a silent pass on this row.
    assert hf_row['M_atm'] > 0.0
    assert hf_row['M_planet'] == 0.0


def _condensed_row(condensed_C: float, total_C: float = 1.6e20) -> dict:
    """Post-outgas row that passes every other invariant, with carbon holding
    ``condensed_C`` kg in condensates out of a ``total_C`` kg budget."""
    return {
        'M_planet': 3.3e23,
        'M_atm': 1.0e19,
        'M_vol_atm': 1.0e19,
        'CO_kg_atm': 1.0e19,
        'C_kg_total': total_C,
        'C_kg_condensed': condensed_C,
    }


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_condensed_mass_above_the_element_total_is_refused_on_every_row():
    """A condensate takes its mass from the element budget, so no element can hold
    more condensed mass than its total. A row breaking that is refused with trapping
    off as well, the default, since a non-solution written by the chemistry would
    otherwise be kept by a layer held by prevent_desaturation.

    Edge cases: the whole budget condensed, and an excess within the solver's
    relative tolerance, are accepted; an excess twice that tolerance is refused.
    """
    from proteus.utils.coupler import assert_mass_conservation

    total = 1.6e20
    assert assert_mass_conservation(_condensed_row(total)) is None
    within = _condensed_row(total * (1.0 + 0.5e-4))
    assert assert_mass_conservation(within, closure_rtol=1e-4) is None

    with pytest.raises(RuntimeError, match='Condensed mass of C exceeds its total'):
        assert_mass_conservation(_condensed_row(2.07 * total))
    # Discrimination: the bound has a tolerance, but only the solver's.
    with pytest.raises(RuntimeError, match='Condensed mass of C exceeds its total'):
        assert_mass_conservation(_condensed_row(total * (1.0 + 2e-4)), closure_rtol=1e-4)


@pytest.mark.unit
def test_condensed_mass_bound_admits_the_solver_floor_and_refuses_a_non_finite_mass():
    """Edge cases: the solver's floor of order 1e-6 kg condensed, of an element with
    no budget, sits within the 1 kg absolute tolerance; a non-finite condensed mass
    cannot be checked and is refused."""
    from proteus.utils.coupler import assert_mass_conservation

    assert assert_mass_conservation(_condensed_row(1.0e-6, total_C=0.0)) is None
    with pytest.raises(RuntimeError, match='Condensed mass of C cannot be checked'):
        assert_mass_conservation(_condensed_row(float('nan')))


def _vapourising_row(m_vaps=4.0e20, perturb_species=None):
    """Row from a vapourising outgas step: volatiles plus a rock-vapour column.

    ``m_vaps`` is added to M_atm without being taken from M_planet, which is the
    whole content of the relaxed invariant. ``perturb_species`` scales one
    species mass to break the M_vol_atm bookkeeping without touching the totals.
    """
    from proteus.utils.constants import vol_gas_list

    hf_row = {'M_planet': 5.97e24, 'P_vol': 260.0, 'P_vap': 40.0}
    weights = [1.0] + [0.01] * (len(vol_gas_list) - 1)
    norm = sum(weights)
    for s, w in zip(vol_gas_list, weights):
        hf_row[s + '_kg_atm'] = 6.0e20 * w / norm
    hf_row['M_vol_atm'] = sum(hf_row[s + '_kg_atm'] for s in vol_gas_list)
    hf_row['M_vaps'] = m_vaps
    hf_row['M_atm'] = hf_row['M_vol_atm'] + m_vaps
    if perturb_species is not None:
        hf_row[perturb_species + '_kg_atm'] *= 1.01
    return hf_row


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_species_sum_stays_enforced_without_the_planet_mass_leg():
    """Switching off the M_atm <= M_planet half leaves the M_vol_atm bookkeeping
    half fully enforced at the strict tolerance.

    Rock vapourisation breaks only the relation between the atmosphere and the
    planet mass. The volatile-only atmospheric mass is still the sum of the
    species masses it is built from, so a stale species mass must still be
    reported. Edge case: the row used here has M_atm above M_planet, so the
    disabled half would have fired first had it still been active.
    """
    from proteus.utils.constants import vol_gas_list
    from proteus.utils.coupler import assert_mass_conservation

    # An extreme vapour column, so M_atm exceeds M_planet outright.
    hf_row = _vapourising_row(m_vaps=6.0e24)
    assert assert_mass_conservation(hf_row, require_atm_le_planet=False) is None

    # Perturbing one species by 1 percent still raises, four orders above the
    # 1e-6 tolerance.
    stale = _vapourising_row(m_vaps=6.0e24, perturb_species='H2O')
    with pytest.raises(RuntimeError, match='M_vol_atm bookkeeping inconsistency'):
        assert_mass_conservation(stale, require_atm_le_planet=False)

    # Discrimination: the very same row aborts when the planet-mass half is left
    # on, so the raise above cannot have come from that half and the keyword is
    # really the thing selecting between them.
    with pytest.raises(RuntimeError, match='Mass conservation violation'):
        assert_mass_conservation(hf_row)
    assert hf_row['M_atm'] > hf_row['M_planet'] * (1.0 + 1.0e-6)
    # The breach is three orders above the tolerance, not a rounding edge.
    assert hf_row['M_atm'] / hf_row['M_planet'] - 1.0 > 1.0e-3
    # And the species perturbation is far outside the tolerance it must beat.
    summed = sum(stale[s + '_kg_atm'] for s in vol_gas_list)
    rel = abs(summed - stale['M_vol_atm']) / stale['M_vol_atm']
    assert rel > 1.0e3 * 1.0e-6


@pytest.mark.unit
def test_relaxed_planet_mass_leg_warns_only_on_an_unexplained_excess(caplog):
    """With the planet-mass half relaxed, an excess the rock vapour accounts for
    passes quietly and one it cannot is warned about.

    Vapourised rock is the only mass the relaxation exists to excuse, so the
    warning is what keeps a deliberately disabled invariant safe to run with: it
    separates "the atmosphere is heavier than the planet because of rock vapour",
    which is the accepted simplification, from "the atmosphere is heavier than
    rock vapour explains", which is a bookkeeping fault.

    Edge case: with no vapour column there is nothing for the relaxation to
    excuse, so the invariant is enforced regardless of the keyword. That covers
    the crystallised and desiccated states of a vapourising run.
    """
    import logging

    from proteus.utils.coupler import assert_mass_conservation

    def _warnings():
        return [r for r in caplog.records if 'larger than vapourisation' in r.getMessage()]

    caplog.set_level(logging.INFO, logger='fwl.proteus.utils.coupler')

    # Rows whose atmosphere sits far inside the planet mass pass silently, at any
    # vapour column size.
    for m_vaps in (1.0e20, 2.0e20, 4.0e20):
        row = _vapourising_row(m_vaps=m_vaps)
        assert assert_mass_conservation(row, require_atm_le_planet=False) is None
    assert _warnings() == []

    # Limit input: vapourisation skipped for a crystallised mantle leaves no
    # vapour column, so the invariant is enforced rather than relaxed. This row
    # satisfies it, so it passes silently.
    caplog.clear()
    dry = _vapourising_row(m_vaps=0.0)
    dry['P_vap'] = 0.0
    assert assert_mass_conservation(dry, require_atm_le_planet=False) is None
    assert _warnings() == []
    assert dry['M_atm'] == pytest.approx(dry['M_vol_atm'], rel=1e-12)
    assert dry['M_atm'] < dry['M_planet']

    # The same empty-vapour row breaching the planet mass must raise, because
    # with no rock vapour present there is nothing the relaxation can excuse.
    caplog.clear()
    dry_breach = _vapourising_row(m_vaps=0.0)
    dry_breach['M_planet'] = 0.5 * dry_breach['M_atm']
    with pytest.raises(RuntimeError, match='Mass conservation violation'):
        assert_mass_conservation(dry_breach, require_atm_le_planet=False)
    # Discrimination: the breach is a factor of two, far outside the tolerance.
    assert dry_breach['M_atm'] / dry_breach['M_planet'] == pytest.approx(2.0, rel=1e-12)

    # An excess the vapour column cannot account for warns, naming both the
    # excess and the vapour mass it was measured against. Values are read from
    # the log arguments so a wrong value in the right slot cannot pass.
    caplog.clear()
    unexplained = _vapourising_row(m_vaps=1.0e20)
    unexplained['M_atm'] = 7.0e24  # far past M_planet, only 1e20 kg of vapour
    assert assert_mass_conservation(unexplained, require_atm_le_planet=False) is None
    warned = _warnings()
    assert len(warned) == 1
    assert warned[0].levelno == logging.WARNING
    assert warned[0].args[0] == pytest.approx(
        unexplained['M_atm'] - unexplained['M_planet'], rel=1e-12
    )
    assert warned[0].args[1] == pytest.approx(unexplained['M_vaps'], rel=1e-12)
    assert unexplained['M_atm'] - unexplained['M_planet'] > 10.0 * unexplained['M_vaps']

    # A vapour column large enough to explain the same excess does not warn, so
    # the decision keys on the comparison and not on the breach alone.
    caplog.clear()
    explained = _vapourising_row(m_vaps=2.0e24)
    explained['M_atm'] = explained['M_vol_atm'] + explained['M_vaps']
    explained['M_planet'] = explained['M_vol_atm']
    assert assert_mass_conservation(explained, require_atm_le_planet=False) is None
    assert _warnings() == []
    assert explained['M_atm'] > explained['M_planet']


# ============================================================================
# P_surf = P_vol + P_vap surface-pressure invariant tests
# ============================================================================


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_assert_surface_pressure_consistency_passes_when_vapourise_disabled():
    """P_surf == P_vol with P_vap == 0 is accepted when rock vapour is off.

    Physical scenario: an ordinary CALLIOPE/atmodeller outgas step with
    outgas.vapourise = False. P_vol mirrors P_surf exactly (no vapour
    contribution), which is the state run_outgassing leaves hf_row in.
    """
    from proteus.utils.coupler import assert_surface_pressure_consistency

    config = MagicMock()
    config.outgas.vapourise = False

    hf_row = {'P_surf': 120.0, 'P_vol': 120.0, 'P_vap': 0.0}

    result = assert_surface_pressure_consistency(config, hf_row)
    assert result is None  # contract: silent pass when the invariant holds
    # Discriminating check: P_vol is non-trivially large (not a vacuous 0/0
    # pass) and exactly equals P_surf, isolating the "vapourise off" branch.
    assert hf_row['P_vol'] == pytest.approx(hf_row['P_surf'])
    assert hf_row['P_vap'] == 0.0


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_assert_surface_pressure_consistency_passes_when_vapourise_enabled():
    """P_surf == P_vol + P_vap is accepted with a nonzero rock-vapour term.

    Physical scenario: LavAtmos has run (outgas.vapourise = True) and added
    a rock-vapour partial pressure on top of the volatile total, mirroring
    run_vapourisation's P_vol/P_vap/P_surf bookkeeping.
    """
    from proteus.utils.coupler import assert_surface_pressure_consistency

    config = MagicMock()
    config.outgas.vapourise = True

    # Asymmetric split (not a 50/50 coincidence) so the sum genuinely
    # exercises both terms rather than passing via a degenerate value.
    hf_row = {'P_surf': 137.5, 'P_vol': 90.0, 'P_vap': 47.5}

    result = assert_surface_pressure_consistency(config, hf_row)
    assert result is None
    assert hf_row['P_vap'] > 0.0
    assert hf_row['P_vol'] + hf_row['P_vap'] == pytest.approx(hf_row['P_surf'])


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_assert_surface_pressure_consistency_rejects_nonzero_P_vap_when_disabled():
    """P_vap must be exactly zero whenever outgas.vapourise is False.

    Regression scenario this guards against: a stale rock-vapour pressure
    (e.g. left over from a prior iteration, or written by a code path that
    forgot to gate on the config flag) surviving into an iteration where
    vapourise is disabled. Must raise before the P_surf==P_vol+P_vap check
    even runs, since that check alone (100.0 == 95.0 + 5.0) would otherwise
    pass and mask the real bug.
    """
    from proteus.utils.coupler import assert_surface_pressure_consistency

    config = MagicMock()
    config.outgas.vapourise = False

    hf_row = {'P_surf': 100.0, 'P_vol': 95.0, 'P_vap': 5.0}

    with pytest.raises(RuntimeError, match='outgas.vapourise=False'):
        assert_surface_pressure_consistency(config, hf_row)
    # Discrimination: P_surf == P_vol + P_vap holds exactly here (100 == 95 + 5),
    # so a weaker implementation that only checked the sum would wrongly pass
    # this row. Pin that the sum-consistent row is exactly what makes this a
    # useful regression test, not an artifact of an already-broken sum.
    assert hf_row['P_vol'] + hf_row['P_vap'] == pytest.approx(hf_row['P_surf'])


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_assert_surface_pressure_consistency_rejects_mismatched_total():
    """P_surf disagreeing with P_vol + P_vap by more than the tolerance raises.

    Discriminating: P_surf=150.0 but P_vol+P_vap=100.0, a 33 percent
    disagreement, far above the default 1e-6 relative tolerance. Models a
    code path (e.g. run_crystallized's escape scaling) that rescaled
    P_surf without rescaling P_vol/P_vap in step.
    """
    from proteus.utils.coupler import assert_surface_pressure_consistency

    config = MagicMock()
    config.outgas.vapourise = True

    hf_row = {'P_surf': 150.0, 'P_vol': 80.0, 'P_vap': 20.0}

    with pytest.raises(RuntimeError, match='Surface pressure inconsistency'):
        assert_surface_pressure_consistency(config, hf_row)
    # Discrimination: the mismatch (50.0) is far above what float rounding
    # could produce, confirming the raise is the real bookkeeping check and
    # not a numerical-noise false positive.
    assert abs(hf_row['P_surf'] - (hf_row['P_vol'] + hf_row['P_vap'])) > 1.0


@pytest.mark.unit
def test_assert_surface_pressure_consistency_skips_pre_ic():
    """No atmosphere yet (all pressures zero) short-circuits without raising.

    Edge case: at the very first call, before any outgassing has run,
    P_surf/P_vol/P_vap are all still at their ZeroHelpfileRow default.
    """
    from proteus.utils.coupler import assert_surface_pressure_consistency

    config = MagicMock()
    config.outgas.vapourise = True

    hf_row = {'P_surf': 0.0, 'P_vol': 0.0, 'P_vap': 0.0}

    result = assert_surface_pressure_consistency(config, hf_row)
    assert result is None
    assert hf_row['P_surf'] == 0.0


# ---------------------------------------------------------------------------
# Edge / error paths in the git-revision and version-validation helpers.
# ---------------------------------------------------------------------------


def test_get_git_revision_returns_unknown_when_dir_is_missing():
    """When the target directory does not exist, _get_git_revision must
    return the literal 'unknown' string and the caller's CWD must be preserved.

    Discriminating: assert the returned value is exactly 'unknown'
    (not None, not the empty string, not a partial git hash). A
    regression that propagated the OSError up would raise here.
    """
    from proteus.utils.coupler import _get_git_revision

    cwd_before = os.getcwd()
    bogus_dir = '/totally/does/not/exist/this/path/has/no/chance'
    result = _get_git_revision(bogus_dir)
    cwd_after = os.getcwd()
    assert result == 'unknown'
    # Side-effect guard: the helper must not strand the caller in a different directory.
    assert cwd_after == cwd_before


def test_get_git_revision_works_when_the_working_directory_is_gone(tmp_path):
    """A process whose working directory was removed (os.getcwd raises
    FileNotFoundError) still gets the hash of a repository named by path.
    This stopped a grid case at start-up before it wrote a status file (#778)."""
    from proteus.utils.coupler import _get_git_revision

    gone = tmp_path / 'gone'
    gone.mkdir()
    cwd_before = os.getcwd()
    os.chdir(gone)
    gone.rmdir()
    try:
        with pytest.raises(FileNotFoundError):
            os.getcwd()
        with patch('subprocess.check_output', return_value=b'0123abcd\n') as git:
            result = _get_git_revision(str(tmp_path))
    finally:
        os.chdir(cwd_before)
    assert result == '0123abcd'
    assert git.call_args.kwargs['cwd'] == str(tmp_path)


def test_get_git_revision_returns_unknown_on_subprocess_failure():
    """A missing git executable or a directory that is not a repository
    returns 'unknown' rather than raising."""
    from proteus.utils.coupler import _get_git_revision

    with tempfile.TemporaryDirectory() as tmpdir:
        with patch('subprocess.check_output', side_effect=FileNotFoundError('git not found')):
            result = _get_git_revision(tmpdir)
    assert result == 'unknown'
    assert isinstance(result, str)


def test_get_git_revision_returns_unknown_on_subprocess_timeout():
    """A hanging git process that exceeds the 5 s timeout must surface
    as 'unknown'. Pin the TimeoutExpired exception path specifically.
    """
    import subprocess as sp

    from proteus.utils.coupler import _get_git_revision

    with tempfile.TemporaryDirectory() as tmpdir:
        with patch(
            'subprocess.check_output',
            side_effect=sp.TimeoutExpired(cmd='git', timeout=5),
        ):
            result = _get_git_revision(tmpdir)
    assert result == 'unknown'
    assert isinstance(result, str)


def _all_dummy_modules_config():
    """Config with every coupling slot set to 'dummy' except for
    interior_energetics, which is wired to the module under test.
    Lets validate_module_versions walk a single branch deterministically.
    """
    from unittest.mock import MagicMock

    config = MagicMock()
    config.interior_energetics.module = 'aragog'
    config.interior_struct.module = 'dummy'
    config.atmos_clim.module = 'dummy'
    config.outgas.module = 'dummy'
    config.escape.module = 'dummy'
    config.star.module = 'dummy'
    return config


@pytest.mark.usefixtures('fwl_io_current')
def test_validate_module_versions_raises_when_module_out_of_date(tmp_path):
    """A required module at a version older than the pinned minimum
    triggers an EnvironmentError pointing at the troubleshooting URL.

    Discriminating: pin both the exception type AND the side-effect
    (UpdateStatusfile called once with status code 20). A regression
    that swapped the order (raise before write) or that downgraded to
    a log-only warning would fail one of the two assertions.
    """
    from unittest.mock import MagicMock

    from proteus.utils.coupler import validate_module_versions

    config = _all_dummy_modules_config()
    with (
        patch.dict(
            'sys.modules',
            {'aragog': MagicMock(__version__='0.0.1')},
            clear=False,
        ),
        # importlib.metadata.requires is what the closure _get_expver
        # consults; pinning it lets us drive the comparison from
        # outside the validate_module_versions function.
        patch(
            'importlib.metadata.requires',
            return_value=['fwl-aragog>=99.99.99'],
        ),
        patch('proteus.utils.coupler.UpdateStatusfile') as mock_update,
    ):
        with pytest.raises(EnvironmentError, match='Out-of-date modules'):
            validate_module_versions({'rad': str(tmp_path)}, config)
    mock_update.assert_called_once()
    args, _ = mock_update.call_args
    assert args[1] == 20


@pytest.mark.usefixtures('fwl_io_current')
def test_validate_module_versions_accepts_compatible_versions(tmp_path):
    """Installed version above the expected minimum: no raise, no
    status-file write.

    Edge: limit-input compatible setup. Discriminating: a regression
    that always wrote status would fail the mock_update assertion.
    """
    from unittest.mock import MagicMock

    from proteus.utils.coupler import validate_module_versions

    config = _all_dummy_modules_config()
    with (
        patch.dict(
            'sys.modules',
            {'aragog': MagicMock(__version__='99.99.99')},
            clear=False,
        ),
        patch('importlib.metadata.requires', return_value=['fwl-aragog>=1.0.0']),
        patch('proteus.utils.coupler.UpdateStatusfile') as mock_update,
    ):
        result = validate_module_versions({'rad': str(tmp_path)}, config)
    assert result is None
    assert mock_update.call_count == 0


@pytest.mark.usefixtures('fwl_io_current')
@pytest.mark.parametrize(
    ('agni_version', 'accepted'), [('1.13.2', False), ('1.14.0', False), ('1.15.0', True)]
)
def test_validate_module_versions_requires_agni_with_load_all_opacities(
    tmp_path, agni_version, accepted
):
    """AGNI older than 1.15.0 is refused before the run starts.

    PROTEUS passes the `load_all_opacities` keyword to every `setup_b` call
    and the `broyden` keyword (AGNI 1.14.0) to every `solve_energy_b` call,
    and an AGNI without them raises on the keyword. Edge: 1.14.0, the release
    before, is refused, and 1.15.0 itself is accepted.
    """
    from proteus.utils.coupler import validate_module_versions

    config = _all_dummy_modules_config()
    config.interior_energetics.module = 'spider'
    config.atmos_clim.module = 'agni'
    with (
        patch('proteus.utils.coupler._get_agni_version', return_value=agni_version),
        patch('importlib.metadata.requires', return_value=[]),
        patch('proteus.utils.coupler.UpdateStatusfile') as mock_update,
    ):
        if accepted:
            validate_module_versions({'rad': str(tmp_path)}, config)
        else:
            with pytest.raises(EnvironmentError, match='Out-of-date modules'):
                validate_module_versions({'rad': str(tmp_path)}, config)
    assert mock_update.call_count == (0 if accepted else 1)


@pytest.mark.parametrize(
    ('installed', 'fix'),
    [
        ('26.4.22', 'Fix: pip install -U "fwl-vulcan>=26.10.14"'),
        (None, '&& bash tools/get_vulcan.sh'),
        ('26.10.14', None),
        ('26.10.15', None),
    ],
)
@pytest.mark.usefixtures('fwl_io_current', 'vulcan_with_networks')
def test_validate_module_versions_checks_vulcan_floor(tmp_path, caplog, installed, fix):
    """With atmos_chem.module = 'vulcan', a VULCAN missing or below the floor stops the start.

    Discrimination: the floor is read from the vulcan extra through the doctor, so the
    stop logs its fix command once; at the floor (>=) and above, the start goes on.
    """
    from importlib.metadata import PackageNotFoundError

    from packaging.requirements import Requirement

    from proteus.utils.coupler import validate_module_versions

    config = _all_dummy_modules_config()
    config.interior_energetics.module = 'dummy'
    config.atmos_chem.module = 'vulcan'
    config.atmos_chem.mode = 'offline'
    spec = {'fwl-vulcan': Requirement('fwl-vulcan>=26.10.14')}
    version = PackageNotFoundError('fwl-vulcan') if installed is None else None
    with (
        patch('proteus.doctor._dependency_specs', return_value=spec),
        patch(
            'proteus.doctor.importlib.metadata.version',
            return_value=installed,
            side_effect=version,
        ),
        patch('proteus.doctor._editable_checkout_path', return_value=None),
        patch('proteus.utils.coupler.UpdateStatusfile') as mock_update,
        caplog.at_level('ERROR', logger='fwl.proteus.utils.coupler'),
    ):
        if fix:
            with pytest.raises(EnvironmentError, match='Out-of-date modules'):
                validate_module_versions({'rad': str(tmp_path)}, config)
        else:
            validate_module_versions({'rad': str(tmp_path)}, config)
    assert mock_update.call_count == int(fix is not None)
    logged = [r.getMessage() for r in caplog.records if 'VULCAN' in r.getMessage()]
    assert len(logged) == int(fix is not None)
    assert fix is None or fix in logged[0]


@pytest.mark.parametrize('installed', ['unknown', None], ids=['word', 'no-field'])
@pytest.mark.usefixtures('fwl_io_current')
def test_an_unreadable_vulcan_version_stops_the_start(tmp_path, caplog, installed):
    """An installed VULCAN whose version does not parse stops the start with the doctor's text;
    only fwl-io goes on with a warning (docs/How-to/troubleshooting.md)."""
    from packaging.requirements import Requirement

    from proteus.utils.coupler import validate_module_versions

    config = _all_dummy_modules_config()
    config.interior_energetics.module = 'dummy'
    config.atmos_chem = _real_atmos_chem('vulcan', 'offline')
    with (
        patch(
            'proteus.doctor._dependency_specs',
            return_value={'fwl-vulcan': Requirement('fwl-vulcan>=26.10.14')},
        ),
        patch('proteus.doctor.importlib.metadata.version', return_value=installed),
        patch('proteus.utils.coupler.UpdateStatusfile') as mock_update,
        caplog.at_level('ERROR', logger='fwl.proteus.utils.coupler'),
        pytest.raises(EnvironmentError, match='Out-of-date modules'),
    ):
        validate_module_versions({'rad': str(tmp_path)}, config)
    assert mock_update.call_count == 1
    logged = [r.getMessage() for r in caplog.records if 'VULCAN' in r.getMessage()]
    assert logged == [
        f'VULCAN module is missing or out of date: installed version {installed!r} does not parse. '
        'Fix: pip install -U "fwl-vulcan>=26.10.14"'
    ]


@pytest.mark.usefixtures('fwl_io_current')
def test_validate_module_versions_skips_check_when_no_pinned_minimum(tmp_path):
    """When the resolver finds no pinned minimum (the dep string does
    not name the module), the inner _valid_ver helper short-circuits
    via the 'return True if expected is None' guard.

    Edge: the closure _get_expver returns None for a module that
    doesn't appear in requires(). Discriminating: even an obviously
    ancient __version__='0.0.1' must NOT trip the check when no
    expected minimum is available.
    """
    from unittest.mock import MagicMock

    from proteus.utils.coupler import validate_module_versions

    config = _all_dummy_modules_config()
    with (
        patch.dict(
            'sys.modules',
            {'aragog': MagicMock(__version__='0.0.1')},
            clear=False,
        ),
        patch(
            'importlib.metadata.requires',
            return_value=['fwl-something-else>=1.0.0'],
        ),
        patch('proteus.utils.coupler.UpdateStatusfile') as mock_update,
    ):
        result = validate_module_versions({'rad': str(tmp_path)}, config)
    assert result is None
    assert mock_update.call_count == 0


@pytest.mark.unit
def test_print_module_configuration_logs_versions_for_spider_agni_stack(monkeypatch):
    """Cover print_module_configuration branches for spider/agni/calliope/boreas/mors/lovepy."""
    config = types.SimpleNamespace(
        interior_energetics=types.SimpleNamespace(module='spider'),
        atmos_clim=types.SimpleNamespace(module='agni'),
        outgas=types.SimpleNamespace(module='calliope', vapourise=False),
        escape=types.SimpleNamespace(module='boreas'),
        star=types.SimpleNamespace(module='mors'),
        orbit=types.SimpleNamespace(module='lovepy'),
        accretion=types.SimpleNamespace(module='dummy'),
        atmos_chem=types.SimpleNamespace(module='vulcan'),
        observe=types.SimpleNamespace(module='petitRADTRANS'),
    )
    dirs = {
        'proteus': '/tmp/proteus',
        'output': '/tmp/out',
        'rad': '/tmp/rad',
        'temp': '/tmp/tmpdir',
    }

    monkeypatch.setattr(coupler_mod, '_get_git_revision', lambda _d: 'abc123')
    monkeypatch.setattr(coupler_mod, '_get_agni_version', lambda _d: '1.8.0')
    monkeypatch.setattr(coupler_mod, '_get_socrates_version', lambda: '24.1.0')
    monkeypatch.setattr(coupler_mod, '_get_julia_version', lambda: '1.9.3')
    monkeypatch.setitem(sys.modules, 'calliope', types.SimpleNamespace(__version__='1.2.3'))
    monkeypatch.setitem(sys.modules, 'boreas', types.SimpleNamespace(__version__='2.3.4'))
    monkeypatch.setitem(sys.modules, 'mors', types.SimpleNamespace(__version__='3.4.5'))
    # VULCAN is an optional module and the atmos_chem branch under test imports
    # it by name, so the stub belongs here rather than being inherited from
    # whichever other test file happened to import first.
    monkeypatch.setitem(sys.modules, 'vulcan', types.SimpleNamespace(__version__='5.6.7'))

    # petitRADTRANS version is read via importlib.metadata.version rather than
    # importing the package (importing it triggers a meson-python build step
    # that races between parallel runs), so it is stubbed at that layer.
    def _fake_petitradtrans_version(name):
        assert name == 'petitRADTRANS'
        return '4.5.6'

    monkeypatch.setattr('importlib.metadata.version', _fake_petitradtrans_version)
    # A None entry makes any `import petitRADTRANS` raise ImportError.
    monkeypatch.setitem(sys.modules, 'petitRADTRANS', None)

    with patch('proteus.utils.coupler.log') as mock_log:
        print_module_configuration(dirs, config, '/tmp/cfg.toml')
        messages = [str(call) for call in mock_log.info.call_args_list]
        assert any('PROTEUS version' in m for m in messages)
        assert any('Temporary path    /tmp/tmpdir' in m for m in messages)
        assert any('Interior module   spider version' in m for m in messages)
        assert any('PETSc' in m for m in messages)
        assert any('Atmos_clim module agni version' in m for m in messages)
        assert any('Outgas module     calliope version' in m for m in messages)
        assert any('Escape module     boreas version' in m for m in messages)
        assert any('Star module       mors version' in m for m in messages)
        assert any('Atmos_chem module vulcan version 5.6.7' in m for m in messages)
        assert any('Observe module    petitRADTRANS version 4.5.6' in m for m in messages)
        # Discrimination: rock vapourisation is disabled here
        # (vapourise=False), so LavAtmos must not be reported at all.
        assert not any('LavAtmos' in m for m in messages)


@pytest.mark.unit
def test_print_module_configuration_logs_versions_for_aragog_janus_zephyrus(monkeypatch):
    """Cover print_module_configuration branches for aragog/janus/zephyrus."""
    config = types.SimpleNamespace(
        interior_energetics=types.SimpleNamespace(module='aragog'),
        atmos_clim=types.SimpleNamespace(module='janus'),
        outgas=types.SimpleNamespace(module='dummy', vapourise=True),
        escape=types.SimpleNamespace(module='zephyrus'),
        star=types.SimpleNamespace(module='dummy'),
        orbit=types.SimpleNamespace(module='dummy'),
        accretion=types.SimpleNamespace(module='dummy'),
        atmos_chem=types.SimpleNamespace(module='dummy'),
        observe=types.SimpleNamespace(module='dummy'),
    )
    dirs = {
        'proteus': '/tmp/proteus',
        'output': '/tmp/out',
        'rad': '/tmp/rad',
        'temp': '/tmp/tmpdir',
    }

    monkeypatch.setattr(coupler_mod, '_get_git_revision', lambda _d: 'def456')
    monkeypatch.setattr(coupler_mod, '_get_socrates_version', lambda: '24.1.0')
    monkeypatch.setattr(coupler_mod, '_get_lavatmos_version', lambda: 'ghi789')
    monkeypatch.setitem(sys.modules, 'aragog', types.SimpleNamespace(__version__='0.7.0'))
    monkeypatch.setitem(sys.modules, 'janus', types.SimpleNamespace(__version__='0.5.0'))
    monkeypatch.setitem(sys.modules, 'zephyrus', types.SimpleNamespace(__version__='0.6.0'))

    with patch('proteus.utils.coupler.log') as mock_log:
        print_module_configuration(dirs, config, '/tmp/cfg.toml')
        messages = [str(call) for call in mock_log.info.call_args_list]
        assert any('Interior module   aragog version' in m for m in messages)
        assert any('Atmos_clim module janus version' in m for m in messages)
        assert any('Escape module     zephyrus version' in m for m in messages)
        # Rock vapourisation (config.outgas.vapourise=True) must print the
        # LavAtmos checkout version regardless of the outgas.module setting.
        assert any('LavAtmos' in m and 'ghi789' in m for m in messages)


@pytest.mark.unit
def test_print_citation_covers_module_specific_citations(monkeypatch):
    """Cover print_citation branches for module-specific citations."""
    config = types.SimpleNamespace(
        atmos_clim=types.SimpleNamespace(module='janus'),
        interior_energetics=types.SimpleNamespace(module='spider'),
        outgas=types.SimpleNamespace(module='calliope'),
        escape=types.SimpleNamespace(module='zephyrus'),
        star=types.SimpleNamespace(module='mors'),
        orbit=types.SimpleNamespace(module='lovepy'),
        accretion=types.SimpleNamespace(module='dummy'),
        observe=types.SimpleNamespace(module='petitRADTRANS'),
        atmos_chem=types.SimpleNamespace(module='vulcan'),
    )

    with patch('proteus.utils.coupler.log') as mock_log:
        print_citation(config)
        messages = [str(call) for call in mock_log.info.call_args_list]
        assert any('Lichtenberg et al. (2021)' in m for m in messages)
        assert any('Graham et al. (2021)' in m for m in messages)
        assert any('Bower et al. (2021)' in m for m in messages)
        assert any('Johnstone et al. (2021)' in m for m in messages)
        assert any('Hay & Matsuyama (2019)' in m for m in messages)
        assert any('Mollière et al. (2019)' in m for m in messages)
        assert any('Tsai et al. (2021)' in m for m in messages)


@pytest.mark.unit
@pytest.mark.parametrize(
    'name,expected,near_miss',
    [
        # Exact membership: the name list is matched whole, so a longer name
        # built on the same stem falls through to the linear default.
        ('P_surf', True, 'P_surface'),
        # Element budgets, set as X/H, ppmw, kg or FeO wt%, span orders of magnitude
        ('planet.elements.C_budget', True, 'planet.elements.C_budgets'),
        ('planet.elements.N_budget', True, 'planet.elements.N_budgets'),
        ('planet.elements.O_budget', True, 'planet.elements.O_budgets'),
        ('planet.elements.S_budget', True, 'planet.elements.S_budgets'),
        # Composition suffix: the deciding token is the '_vmr' substring.
        ('X_vmr', True, 'X_vmol'),
        # Partial-pressure suffix: the deciding token is the '_bar' substring.
        ('CO2_bar', True, 'CO2_bat'),
        # Linear default, taken the other way round: a name that is neither
        # listed nor suffixed stays linear until it gains the substring.
        ('T_surf', False, 'T_surf_vmr'),
    ],
)
def test_variable_is_logarithmic_covers_membership_and_suffix_branches(
    name, expected, near_miss
):
    """Log scaling is chosen by exact name membership or a _vmr / _bar substring.

    Each case pairs a name with a near-miss differing only in the deciding
    token, so the pair separates the branch under test from a classifier that
    keys off the general shape of the name. Inference reads this convention to
    decide which parameters it optimises in log10: a misclassified variable
    silently changes the objective it fits, or trips the transform's
    non-positive-bound check, well before anyone notices a wrong plot axis.
    """
    assert variable_is_logarithmic(name) is expected
    assert variable_is_logarithmic(near_miss) is not expected


@pytest.mark.unit
def test_extend_helpfile_replaces_nan_values_with_zero(caplog):
    """Cover NaN sanitization branch in ExtendHelpfile."""
    import logging

    hf = CreateHelpfileFromDict(ZeroHelpfileRow())
    row = ZeroHelpfileRow()
    row['Time'] = np.nan
    row['T_surf'] = np.nan

    with caplog.at_level(logging.WARNING, logger='fwl.proteus.utils.coupler'):
        out = ExtendHelpfile(hf, row)

    assert out['Time'].iloc[-1] == pytest.approx(0.0)
    assert out['T_surf'].iloc[-1] == pytest.approx(0.0)
    assert any('setting to zero' in rec.message for rec in caplog.records)


@pytest.mark.unit
def test_remove_excess_files_includes_spectral_files_when_requested(monkeypatch):
    """Cover remove_excess_files branch that optionally removes spectral files."""
    removed = []
    monkeypatch.setattr('proteus.utils.coupler.safe_rm', lambda p: removed.append(p))

    remove_excess_files('/tmp/out', rm_spectralfiles=True)

    assert any(p.endswith('/keepalive') for p in removed)
    assert any(p.endswith('/runtime.sf') for p in removed)
    assert any(p.endswith('/runtime.sf_k') for p in removed)


def _install_updateplots_fakes(monkeypatch, calls):
    """Install fake modules imported by UpdatePlots and record function calls."""

    def rec(name):
        return lambda *a, **k: calls.append((name, len(a), tuple(sorted(k.keys()))))

    # Utility modules imported inside UpdatePlots
    atm_common = types.ModuleType('proteus.atmos_clim.common')
    atm_common.read_atmosphere_data = lambda *_a, **_k: [{'ok': True}]
    int_wrap = types.ModuleType('proteus.interior_energetics.wrapper')
    int_wrap.read_interior_data = lambda *_a, **_k: {'int': True}
    int_wrap.run_interior = lambda *_a, **_k: None
    monkeypatch.setitem(sys.modules, 'proteus.atmos_clim.common', atm_common)
    monkeypatch.setitem(sys.modules, 'proteus.interior_energetics.wrapper', int_wrap)

    # Output-time providers
    aragog_mod = types.ModuleType('proteus.interior_energetics.aragog')
    aragog_mod.get_all_output_times = lambda _o: [1000, 2000, 3000]
    spider_mod = types.ModuleType('proteus.interior_energetics.spider')
    spider_mod.get_all_output_times = lambda _o: [1000, 2000, 3000]
    monkeypatch.setitem(sys.modules, 'proteus.interior_energetics.aragog', aragog_mod)
    monkeypatch.setitem(sys.modules, 'proteus.interior_energetics.spider', spider_mod)

    # Plot modules
    plot_map = {
        'proteus.plot.cpl_atmosphere': 'plot_atmosphere',
        'proteus.plot.cpl_bolometry': 'plot_bolometry',
        'proteus.plot.cpl_chem_atmosphere': 'plot_chem_atmosphere',
        'proteus.plot.cpl_emission': 'plot_emission',
        'proteus.plot.cpl_escape': 'plot_escape',
        'proteus.plot.cpl_fluxes_atmosphere': 'plot_fluxes_atmosphere',
        'proteus.plot.cpl_fluxes_global': 'plot_fluxes_global',
        'proteus.plot.cpl_global': 'plot_global',
        'proteus.plot.cpl_interior': 'plot_interior',
        'proteus.plot.cpl_interior_cmesh': 'plot_interior_cmesh',
        'proteus.plot.cpl_observed': 'plot_observed',
        'proteus.plot.cpl_orbit': ('plot_orbit', 'plot_orbit_system', 'plot_lovenumber'),
        'proteus.plot.cpl_saturated': 'plot_saturated',
        'proteus.plot.cpl_sflux': 'plot_sflux',
        'proteus.plot.cpl_sflux_cross': 'plot_sflux_cross',
        'proteus.plot.cpl_spectra': 'plot_spectra',
        'proteus.plot.cpl_structure': 'plot_structure',
        'proteus.plot.cpl_visual': 'plot_visual',
    }
    for mod_name, fn_names in plot_map.items():
        mod = types.ModuleType(mod_name)
        for fn_name in (fn_names,) if isinstance(fn_names, str) else fn_names:
            setattr(mod, fn_name, rec(fn_name))
        monkeypatch.setitem(sys.modules, mod_name, mod)

    pop_mod = types.ModuleType('proteus.plot.cpl_population')
    pop_mod.plot_population_mass_radius = rec('plot_population_mass_radius')
    pop_mod.plot_population_time_density = rec('plot_population_time_density')
    monkeypatch.setitem(sys.modules, 'proteus.plot.cpl_population', pop_mod)


@pytest.mark.unit
def test_update_plots_covers_runtime_and_end_branches(monkeypatch, tmp_path):
    """Cover the large UpdatePlots path with mocked plotting backends."""
    calls = []
    _install_updateplots_fakes(monkeypatch, calls)

    monkeypatch.setattr(
        'proteus.utils.coupler.sample_times', lambda *_a, **_k: ([1000, 2000], None)
    )
    monkeypatch.setattr(
        'proteus.utils.coupler.glob.glob',
        lambda _p: [
            str(tmp_path / 'data' / '1000_atm.nc'),
            str(tmp_path / 'data' / '2000_atm.nc'),
            str(tmp_path / 'data' / '3000_atm.nc'),
        ],
    )

    cfg = types.SimpleNamespace(
        atmos_clim=types.SimpleNamespace(module='agni'),
        interior_energetics=types.SimpleNamespace(module='aragog'),
        observe=types.SimpleNamespace(
            module='petitRADTRANS',
            noise='pandexo',
            pandexo=types.SimpleNamespace(instruments=('MIRI LRS',), n_occultations=2),
        ),
        orbit=types.SimpleNamespace(
            module='dummy',
            star_planet_model='sp0d',
            planet_satellite_model=None,
            satellite=types.SimpleNamespace(include_satellite=False),
        ),
        star=types.SimpleNamespace(module='mors', mors=types.SimpleNamespace(age_now=4.5)),
        atmos_chem=types.SimpleNamespace(module='vulcan'),
        params=types.SimpleNamespace(out=types.SimpleNamespace(plot_fmt='png')),
    )
    hf_all = pd.DataFrame({'Time': [1.0, 2.0, 3.0, 4.0]})
    dirs = {'output': str(tmp_path), 'fwl': str(tmp_path / 'fwl')}

    from proteus.utils.coupler import UpdatePlots

    UpdatePlots(hf_all, dirs, cfg, end=True, num_snapshots=2)

    called_names = [c[0] for c in calls]
    assert 'plot_global' in called_names
    assert 'plot_escape' in called_names
    assert 'plot_orbit' in called_names
    assert 'plot_orbit_system' in called_names
    assert 'plot_interior' in called_names
    assert 'plot_atmosphere' in called_names
    assert 'plot_structure' in called_names
    assert 'plot_fluxes_global' in called_names
    assert 'plot_spectra' in called_names
    assert called_names.count('plot_observed') == 3  # one per composition source
    assert 'plot_visual' in called_names
    assert 'plot_emission' in called_names


@pytest.mark.unit
def test_update_plots_obliqua_module_calls_lovenumber_plot(monkeypatch, tmp_path):
    """When the tidal-response module is Obliqua, UpdatePlots must glob the
    per-time ``*_obliqua.nc`` snapshots, load their tidal data, and dispatch
    to ``plot_lovenumber`` -- the branch this PR's Obliqua integration added,
    previously untested (dummy_atm/orbit.module='dummy' in the other
    UpdatePlots tests never reaches it).
    """
    calls = []
    _install_updateplots_fakes(monkeypatch, calls)

    wrapper_mod = types.ModuleType('proteus.orbit.wrapper')
    wrapper_mod.read_tides_data = lambda *_a, **_k: [{'ok': True}, {'ok': True}]
    monkeypatch.setitem(sys.modules, 'proteus.orbit.wrapper', wrapper_mod)

    monkeypatch.setattr(
        'proteus.utils.coupler.glob.glob',
        lambda _p: [
            str(tmp_path / 'data' / '1000_obliqua.nc'),
            str(tmp_path / 'data' / '2000_obliqua.nc'),
        ],
    )

    cfg = types.SimpleNamespace(
        atmos_clim=types.SimpleNamespace(module='dummy'),
        interior_energetics=types.SimpleNamespace(module='dummy'),
        observe=types.SimpleNamespace(module=None),
        orbit=types.SimpleNamespace(
            module='obliqua', star_planet_model=None, planet_satellite_model=None
        ),
        star=types.SimpleNamespace(module='dummy', mors=types.SimpleNamespace(age_now=4.5)),
        atmos_chem=types.SimpleNamespace(module='dummy'),
        params=types.SimpleNamespace(out=types.SimpleNamespace(plot_fmt='png')),
    )
    hf_all = pd.DataFrame({'Time': [1.0, 2.0]})
    dirs = {'output': str(tmp_path), 'fwl': str(tmp_path / 'fwl')}

    from proteus.utils.coupler import UpdatePlots

    UpdatePlots(hf_all, dirs, cfg, end=True, num_snapshots=1)

    called_names = [c[0] for c in calls]
    assert 'plot_lovenumber' in called_names
    # Discrimination: a regression that skipped the glob/parse step (e.g.
    # passed the raw '*_obliqua.nc' pattern through unparsed) would still
    # call plot_lovenumber, but with zero times -- pin that real nc_times
    # were parsed and threaded through.
    lovenumber_call = next(c for c in calls if c[0] == 'plot_lovenumber')
    assert lovenumber_call[2] == ('data', 'output_dir', 'plot_format', 'times')


@pytest.mark.unit
def test_set_directories_errors_without_fwl_data(monkeypatch):
    """Cover set_directories failure when FWL_DATA is absent."""
    cfg = types.SimpleNamespace(
        params=types.SimpleNamespace(out=types.SimpleNamespace(path='run1', logging='INFO')),
        atmos_clim=types.SimpleNamespace(module='dummy'),
    )
    monkeypatch.setattr('proteus.utils.coupler.get_proteus_dir', lambda: '/tmp/proteus')
    monkeypatch.delenv('FWL_DATA', raising=False)

    with patch('proteus.utils.coupler.UpdateStatusfile') as mock_update:
        with pytest.raises(EnvironmentError, match='FWL_DATA'):
            set_directories(cfg)
        mock_update.assert_called_once()


@pytest.mark.unit
def test_set_directories_auto_path(monkeypatch):
    """An 'auto' output path resolves to a timestamped run name."""
    cfg = types.SimpleNamespace(
        params=types.SimpleNamespace(out=types.SimpleNamespace(path='auto', logging='DEBUG')),
        atmos_clim=types.SimpleNamespace(module='dummy'),
    )
    monkeypatch.setattr('proteus.utils.coupler.get_proteus_dir', lambda: '/tmp/proteus')
    monkeypatch.setenv('FWL_DATA', '/tmp/fwl_data')
    monkeypatch.setattr('secrets.token_hex', lambda _n: 'beef')

    dirs = set_directories(cfg)

    assert cfg.params.out.path.startswith('run_')
    assert cfg.params.out.path.endswith('_beef')
    assert dirs['output'].endswith(f'/output/{cfg.params.out.path}/')
    assert dirs['fwl'].endswith('/tmp/fwl_data/')


@pytest.mark.unit
def test_set_directories_requires_rad_dir_for_agni(monkeypatch):
    """Cover set_directories AGNI/JANUS RAD_DIR required branch."""
    cfg = types.SimpleNamespace(
        params=types.SimpleNamespace(out=types.SimpleNamespace(path='run2', logging='INFO')),
        atmos_clim=types.SimpleNamespace(module='agni'),
    )
    monkeypatch.setattr('proteus.utils.coupler.get_proteus_dir', lambda: '/tmp/proteus')
    monkeypatch.setenv('FWL_DATA', '/tmp/fwl_data')
    monkeypatch.delenv('RAD_DIR', raising=False)

    with patch('proteus.utils.coupler.UpdateStatusfile') as mock_update:
        with pytest.raises(EnvironmentError, match='RAD_DIR'):
            set_directories(cfg)
        mock_update.assert_called_once()


@pytest.mark.unit
def test_set_directories_sets_rad_and_creates_no_temp_folder(monkeypatch, system_tmp):
    """Resolving directories for AGNI sets RAD_DIR and allocates no temporary folder.

    The temporary folder belongs to a run (`Proteus.start`), so a runner that is
    only constructed, or whose config is refused, leaves nothing in TMPDIR. A
    script that calls a module outside a run gets the output folder as 'temp'.
    """
    cfg = types.SimpleNamespace(
        params=types.SimpleNamespace(out=types.SimpleNamespace(path='run3', logging='INFO')),
        atmos_clim=types.SimpleNamespace(module='agni'),
    )
    monkeypatch.setattr('proteus.utils.coupler.get_proteus_dir', lambda: '/tmp/proteus')
    monkeypatch.setenv('FWL_DATA', '/tmp/fwl_data')
    monkeypatch.setenv('RAD_DIR', '/tmp/rad_dir')

    dirs = set_directories(cfg)

    assert dirs['rad'].endswith('/tmp/rad_dir/')
    assert dirs['temp'] == dirs['output']
    assert os.listdir(system_tmp) == []
    assert dirs['output'].endswith('/tmp/proteus/output/run3/')


@pytest.mark.unit
@pytest.mark.usefixtures('fwl_io_current')
def test_validate_module_versions_spider_stack_passes_with_unpinned_dep(monkeypatch, tmp_path):
    """A spider stack above its pins passes, and the pin itself is inclusive.

    'numpy' carries no version specifier and must be skipped rather than parsed.
    The second block is the boundary: an installed version exactly equal to the
    required minimum satisfies a '>=' pin, so a regression to a strict '>'
    comparison would reject a correctly-pinned environment and abort the run.
    """
    from proteus.utils.coupler import validate_module_versions

    config = types.SimpleNamespace(
        interior_energetics=types.SimpleNamespace(module='spider'),
        interior_struct=types.SimpleNamespace(module='zalmoxis'),
        atmos_clim=types.SimpleNamespace(module='janus'),
        outgas=types.SimpleNamespace(module='calliope'),
        escape=types.SimpleNamespace(module='zephyrus'),
        star=types.SimpleNamespace(module='mors'),
        orbit=types.SimpleNamespace(module='dummy'),
        atmos_chem=types.SimpleNamespace(module=None, mode=None),
    )
    requires = [
        'numpy',
        'fwl-zalmoxis>=1.0',
        'fwl-janus>=1.0',
        'fwl-calliope>=1.0',
        'fwl-zephyrus>=1.0',
        'fwl-mors>=1.0',
    ]
    installed = ('zalmoxis', 'janus', 'calliope', 'zephyrus', 'mors')

    for name in installed:
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(__version__='1.2'))

    with (
        patch('importlib.metadata.requires', return_value=requires),
        patch('proteus.utils.coupler.UpdateStatusfile') as mock_update,
    ):
        validate_module_versions({'rad': str(tmp_path)}, config)
    assert mock_update.call_count == 0

    # Boundary: installed == required minimum. '>=' admits equality.
    for name in installed:
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(__version__='1.0'))

    with (
        patch('importlib.metadata.requires', return_value=requires),
        patch('proteus.utils.coupler.UpdateStatusfile') as mock_update_eq,
    ):
        validate_module_versions({'rad': str(tmp_path)}, config)
    assert mock_update_eq.call_count == 0


@pytest.mark.unit
@pytest.mark.usefixtures('fwl_io_current')
def test_validate_module_versions_raises_for_old_janus_in_spider_stack(monkeypatch, tmp_path):
    """Cover out-of-date log/raise path with spider interior and old janus."""
    from proteus.utils.coupler import validate_module_versions

    config = types.SimpleNamespace(
        interior_energetics=types.SimpleNamespace(module='spider'),
        interior_struct=types.SimpleNamespace(module='dummy'),
        atmos_clim=types.SimpleNamespace(module='janus'),
        outgas=types.SimpleNamespace(module='dummy'),
        escape=types.SimpleNamespace(module='dummy'),
        star=types.SimpleNamespace(module='dummy'),
        orbit=types.SimpleNamespace(module='dummy'),
        atmos_chem=types.SimpleNamespace(module=None, mode=None),
    )
    monkeypatch.setitem(sys.modules, 'janus', types.SimpleNamespace(__version__='0.1.0'))

    with (
        patch('importlib.metadata.requires', return_value=['fwl-janus>=1.0.0']),
        patch('proteus.utils.coupler.UpdateStatusfile') as mock_update,
    ):
        with pytest.raises(EnvironmentError, match='Out-of-date modules'):
            validate_module_versions({'rad': str(tmp_path)}, config)
    mock_update.assert_called_once()


@pytest.mark.unit
@pytest.mark.usefixtures('fwl_io_current')
def test_validate_module_versions_raises_for_old_obliqua(tmp_path):
    """Obliqua is Julia-backed (no pip package metadata), so its check
    mirrors AGNI's: version read from the checkout's own Project.toml via
    ``_get_obliqua_version``, compared against the hardcoded
    ``OBLIQUA_MIN_VERSION`` rather than a ``requires()`` pin.
    """
    from proteus.utils.coupler import validate_module_versions

    config = types.SimpleNamespace(
        interior_energetics=types.SimpleNamespace(module='dummy'),
        interior_struct=types.SimpleNamespace(module='dummy'),
        atmos_clim=types.SimpleNamespace(module='dummy'),
        outgas=types.SimpleNamespace(module='dummy'),
        escape=types.SimpleNamespace(module='dummy'),
        star=types.SimpleNamespace(module='dummy'),
        orbit=types.SimpleNamespace(module='obliqua'),
        atmos_chem=types.SimpleNamespace(module=None, mode=None),
    )
    obliqua_dir = tmp_path / 'Obliqua'
    obliqua_dir.mkdir()
    (obliqua_dir / 'Project.toml').write_text('name = "Obliqua"\nversion = "0.0.1"\n')

    with (
        patch('importlib.metadata.requires', return_value=[]),
        patch('proteus.utils.coupler.UpdateStatusfile') as mock_update,
    ):
        with pytest.raises(EnvironmentError, match='Out-of-date modules'):
            validate_module_versions(
                {'rad': str(tmp_path), 'obliqua': str(obliqua_dir)}, config
            )
    mock_update.assert_called_once()


@pytest.mark.unit
@pytest.mark.usefixtures('fwl_io_current')
def test_validate_module_versions_accepts_current_obliqua(tmp_path):
    """The boundary case: an installed Obliqua exactly at
    ``OBLIQUA_MIN_VERSION`` passes (the comparison is inclusive), and no
    other module's check must be disturbed by the addition of the orbit
    branch.
    """
    from proteus.utils.coupler import OBLIQUA_MIN_VERSION, validate_module_versions

    config = types.SimpleNamespace(
        interior_energetics=types.SimpleNamespace(module='dummy'),
        interior_struct=types.SimpleNamespace(module='dummy'),
        atmos_clim=types.SimpleNamespace(module='dummy'),
        outgas=types.SimpleNamespace(module='dummy'),
        escape=types.SimpleNamespace(module='dummy'),
        star=types.SimpleNamespace(module='dummy'),
        orbit=types.SimpleNamespace(module='obliqua'),
        atmos_chem=types.SimpleNamespace(module=None, mode=None),
    )
    obliqua_dir = tmp_path / 'Obliqua'
    obliqua_dir.mkdir()
    (obliqua_dir / 'Project.toml').write_text(
        f'name = "Obliqua"\nversion = "{OBLIQUA_MIN_VERSION}"\n'
    )

    with (
        patch('importlib.metadata.requires', return_value=[]),
        patch('proteus.utils.coupler.UpdateStatusfile') as mock_update,
    ):
        result = validate_module_versions(
            {'rad': str(tmp_path), 'obliqua': str(obliqua_dir)}, config
        )
    assert result is None
    assert mock_update.call_count == 0


@pytest.mark.unit
def test_print_module_configuration_logs_obliqua_version_and_julia(monkeypatch):
    """orbit.module == 'obliqua' must print Obliqua's own version (read
    via _get_obliqua_version) on the 'Orbit module' line, plus the Julia
    sub-line -- the same treatment 'lovepy' already gets, since Obliqua is
    equally Julia-backed.
    """
    config = types.SimpleNamespace(
        interior_energetics=types.SimpleNamespace(module='dummy'),
        atmos_clim=types.SimpleNamespace(module='dummy'),
        outgas=types.SimpleNamespace(module='dummy', vapourise=False),
        escape=types.SimpleNamespace(module='dummy'),
        star=types.SimpleNamespace(module='dummy'),
        orbit=types.SimpleNamespace(module='obliqua'),
        accretion=types.SimpleNamespace(module='dummy'),
        atmos_chem=types.SimpleNamespace(module='dummy'),
        observe=types.SimpleNamespace(module='dummy'),
    )
    dirs = {
        'proteus': '/tmp/proteus',
        'output': '/tmp/out',
        'rad': '/tmp/rad',
        'temp': '/tmp/tmpdir',
    }

    monkeypatch.setattr(coupler_mod, '_get_git_revision', lambda _d: 'abc123')
    monkeypatch.setattr(coupler_mod, '_get_obliqua_version', lambda _d: '0.1.0')
    monkeypatch.setattr(coupler_mod, '_get_julia_version', lambda: '1.10.3')

    with patch('proteus.utils.coupler.log') as mock_log:
        print_module_configuration(dirs, config, '/tmp/cfg.toml')
        messages = [str(call) for call in mock_log.info.call_args_list]
        assert any('Orbit module      obliqua version 0.1.0' in m for m in messages)
        assert any('Julia' in m and '1.10.3' in m for m in messages)


@pytest.mark.unit
def test_print_citation_agni_and_mode_none_cover_noop_cases():
    """Cover print_citation match-case no-op arms; VULCAN is cited with mode none,
    because the user runs the selected chemistry module on the output afterwards."""
    config = types.SimpleNamespace(
        atmos_clim=types.SimpleNamespace(module='agni'),
        interior_energetics=types.SimpleNamespace(module='aragog'),
        outgas=types.SimpleNamespace(module='atmodeller'),
        escape=types.SimpleNamespace(module=None),
        star=types.SimpleNamespace(module='dummy'),
        orbit=types.SimpleNamespace(module='dummy'),
        accretion=types.SimpleNamespace(module='dummy'),
        observe=types.SimpleNamespace(module='dummy'),
        atmos_chem=types.SimpleNamespace(module='vulcan', mode=None),
    )

    with patch('proteus.utils.coupler.log') as mock_log:
        print_citation(config)
        messages = [str(call) for call in mock_log.info.call_args_list]
        assert any('Nicholls et al. (2025)' in m for m in messages)
        assert not any('Mollière et al. (2019)' in m for m in messages)
        assert any('Tsai et al. (2021)' in m for m in messages)


@pytest.mark.unit
def test_update_plots_spider_dummy_atm_covers_skip_branches(monkeypatch, tmp_path):
    """Cover UpdatePlots branches when atmosphere is dummy and orbit is not evolving."""
    calls = []
    _install_updateplots_fakes(monkeypatch, calls)
    monkeypatch.setattr('proteus.utils.coupler.sample_times', lambda *_a, **_k: ([500], None))

    cfg = types.SimpleNamespace(
        atmos_clim=types.SimpleNamespace(module='dummy'),
        interior_energetics=types.SimpleNamespace(module='spider'),
        observe=types.SimpleNamespace(module=None),
        orbit=types.SimpleNamespace(
            module='dummy', star_planet_model=None, planet_satellite_model=None
        ),
        star=types.SimpleNamespace(module='dummy', mors=types.SimpleNamespace(age_now=4.5)),
        atmos_chem=types.SimpleNamespace(module='dummy'),
        params=types.SimpleNamespace(out=types.SimpleNamespace(plot_fmt='png')),
    )
    hf_all = pd.DataFrame({'Time': [1.0, 2.0]})
    dirs = {'output': str(tmp_path), 'fwl': str(tmp_path / 'fwl')}

    from proteus.utils.coupler import UpdatePlots

    UpdatePlots(hf_all, dirs, cfg, end=True, num_snapshots=1)

    called_names = [c[0] for c in calls]
    assert 'plot_global' in called_names
    assert 'plot_escape' in called_names
    assert 'plot_interior' in called_names
    assert 'plot_orbit' not in called_names
    assert 'plot_orbit_system' not in called_names
    assert 'plot_atmosphere' not in called_names
    assert 'plot_spectra' not in called_names


@pytest.mark.unit
def test_remove_excess_files_without_spectra(monkeypatch):
    """With spectra kept, only the three run-scratch files are removed.

    Those are the AGNI log, the SPIDER scratch directory, and the lockfile. The
    spectral files are the expensive ones to regenerate and are kept unless
    rm_spectralfiles is set, so the count pins that nothing else was swept in
    and the suffix check pins which files were spared.
    """
    removed = []
    monkeypatch.setattr('proteus.utils.coupler.safe_rm', lambda p: removed.append(p))

    remove_excess_files('/tmp/out', rm_spectralfiles=False)

    assert len(removed) == 3
    assert all('runtime.sf' not in p for p in removed)


# =============================================================================
# Test: resume snapshot-pair validation
# =============================================================================


@pytest.fixture(autouse=True)
def _snapshot_check_in_process(monkeypatch):
    """Each test starts and ends with an empty cache of snapshot check results, and the check
    script runs in this process (exit code and printed lines as from the child), with the
    command and options of the child asserted; every other command runs as usual. The
    stand-in is the fixture value, and its ``last`` holds the result of the last check. The
    real child is tested in test_snapshot_check_child.py, and so is every real truncated
    HDF5 file: netCDF4 can abort the process that opens one."""
    real_run = subprocess.run
    options = {'capture_output': True, 'stdin': subprocess.DEVNULL}

    def run(cmd, *args, **kwargs):
        if coupler_mod._NETCDF_PROBE not in cmd:
            return real_run(cmd, *args, **kwargs)
        run.env = kwargs.pop('env', None)
        assert list(cmd[:4]) == [sys.executable, '-P', '-c', coupler_mod._NETCDF_PROBE], cmd
        assert len(cmd) == 5 and not args, (cmd, args)
        assert kwargs == {**options, 'timeout': coupler_mod._PROBE_TIMEOUT}, kwargs
        out, err = io.StringIO(), io.StringIO()
        with monkeypatch.context() as m:
            m.setattr(sys, 'argv', ['-c', *cmd[4:]])
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    exec(cmd[3], {'__name__': '__main__'})
                    code = 0
                except SystemExit as exc:
                    code = exc.code or 0
                except Exception as exc:
                    err.write(''.join(traceback.format_exception_only(exc)))
                    code = 1
        run.last = subprocess.CompletedProcess(
            cmd, code, out.getvalue().encode(), err.getvalue().encode()
        )
        return run.last

    monkeypatch.setattr(coupler_mod.subprocess, 'run', run)
    coupler_mod._probe_netcdf.cache_clear()
    yield run
    coupler_mod._probe_netcdf.cache_clear()


def _write_valid_nc(path: str) -> str:
    """Create a minimal, valid netCDF file at ``path``."""
    from netCDF4 import Dataset

    with Dataset(path, 'w') as ds:
        ds.createDimension('x', 1)
    return path


def _write_corrupt_nc(path: str) -> str:
    """Create a file that exists but does not open as netCDF (truncated write)."""
    with open(path, 'wb') as fh:
        fh.write(b'not a valid netcdf file')
    return path


def _hf_times(times):
    """Minimal helpfile DataFrame carrying just the columns the selector reads."""
    return pd.DataFrame({'Time': [float(t) for t in times], 'Phi_global': [0.9] * len(times)})


@pytest.mark.unit
def test_netcdf_readable_distinguishes_valid_corrupt_missing(tmp_path):
    """_netcdf_readable is True only for a file that opens as netCDF.

    Covers the three states the resume selector must tell apart: a complete
    file, a file present but truncated mid-write, and an absent file.
    """
    valid = _write_valid_nc(str(tmp_path / 'ok.nc'))
    corrupt = _write_corrupt_nc(str(tmp_path / 'bad.nc'))

    assert _netcdf_readable(valid) is True
    assert _netcdf_readable(corrupt) is False
    assert _netcdf_readable(str(tmp_path / 'missing.nc')) is False


@pytest.mark.unit
def test_select_resumable_snapshot_keeps_complete_latest(tmp_path):
    """A complete latest pair leaves the helpfile and the data dir untouched."""
    data = tmp_path / 'data'
    data.mkdir()
    for t in (10, 20, 30):
        _write_valid_nc(str(data / f'{t}_int.nc'))
        _write_valid_nc(str(data / f'{t}_atm.nc'))

    out, dropped = select_resumable_snapshot(str(tmp_path), _hf_times([10, 20, 30]))

    assert dropped == []
    assert len(out) == 3
    assert int(out.iloc[-1]['Time']) == 30
    # Discrimination guard: nothing was quarantined on the all-complete path.
    assert not list(data.glob('*.incomplete'))


@pytest.mark.unit
def test_select_resumable_snapshot_falls_back_on_corrupt_atm(tmp_path):
    """A truncated latest _atm.nc trims to the prior pair; the truncated half is kept aside.

    The interior half being intact must not save the step: the atmosphere
    half is required, so the row is dropped. Neither 30_*.nc name is left for
    the modules' latest-file globs: the readable interior half is deleted and
    the truncated atmosphere half keeps its bytes as ``.incomplete``.
    """
    data = tmp_path / 'data'
    data.mkdir()
    for t in (10, 20):
        _write_valid_nc(str(data / f'{t}_int.nc'))
        _write_valid_nc(str(data / f'{t}_atm.nc'))
    _write_valid_nc(str(data / '30_int.nc'))
    _write_corrupt_nc(str(data / '30_atm.nc'))

    out, dropped = select_resumable_snapshot(str(tmp_path), _hf_times([10, 20, 30]))

    assert dropped == [30]
    assert int(out.iloc[-1]['Time']) == 20
    assert (data / '30_atm.nc.incomplete').read_bytes() == b'not a valid netcdf file'
    assert not (data / '30_int.nc.incomplete').exists()
    assert not (data / '30_atm.nc').exists()
    assert not (data / '30_int.nc').exists()


@pytest.mark.unit
def test_select_resumable_snapshot_falls_back_on_corrupt_int(tmp_path):
    """A truncated latest _int.nc (atmosphere intact) also triggers the fallback."""
    data = tmp_path / 'data'
    data.mkdir()
    for t in (10, 20):
        _write_valid_nc(str(data / f'{t}_int.nc'))
        _write_valid_nc(str(data / f'{t}_atm.nc'))
    _write_corrupt_nc(str(data / '30_int.nc'))
    _write_valid_nc(str(data / '30_atm.nc'))
    for t in (10, 20, 30):
        (data / f'{t}p000_zalmoxis.dat').write_text('3.4e6\n6.4e6\n')

    out, dropped = select_resumable_snapshot(str(tmp_path), _hf_times([10, 20, 30]))

    assert dropped == [30]
    assert int(out.iloc[-1]['Time']) == 20
    # Only the dropped row's structure copy goes; the kept and earlier rows keep theirs.
    assert not (data / '30p000_zalmoxis.dat').exists()
    assert (data / '20p000_zalmoxis.dat').exists()
    assert (data / '10p000_zalmoxis.dat').exists()
    # Neither half keeps its name: the valid 30_atm.nc is deleted, so the latest-file
    # glob cannot pick it up, and the truncated 30_int.nc keeps its bytes aside.
    assert (data / '30_int.nc.incomplete').read_bytes() == b'not a valid netcdf file'
    assert not (data / '30_atm.nc.incomplete').exists()
    assert not (data / '30_int.nc').exists()
    assert not (data / '30_atm.nc').exists()


@pytest.mark.unit
def test_dropped_row_sharing_the_kept_rows_name_keeps_the_structure_copy(tmp_path):
    """Two rows under 1e-3 yr apart share one copy name. Without an atmosphere
    half, dropping the later row leaves the copy of the earlier, kept row, while a
    dropped row with a name of its own loses its copy."""
    data = tmp_path / 'data'
    data.mkdir()
    _write_valid_nc(str(data / '10_int.nc'))
    _write_timed_nc(str(data / '20p000_int.nc'), 20.0002)
    _write_corrupt_nc(str(data / '30_int.nc'))
    for name in ('20p000', '30p000'):
        (data / f'{name}_zalmoxis.dat').write_text('3.4e6\n6.4e6\n')

    out, dropped = select_resumable_snapshot(
        str(tmp_path), _hf_times([10, 20.0002, 20.0004, 30]), require_atm=False
    )

    assert out.iloc[-1]['Time'] == pytest.approx(20.0002, rel=1e-12)
    assert dropped == [20, 30]
    assert (data / '20p000_zalmoxis.dat').exists()
    assert not (data / '30p000_zalmoxis.dat').exists()


@pytest.mark.unit
def test_rows_dropped_with_their_shared_atmosphere_lose_every_copy(tmp_path):
    """An atmosphere file records no time, so a dropped row takes the shared
    _atm.nc down with it and the earlier row of that name is dropped too; every
    dropped name, not only one, loses its structure copy."""
    data = tmp_path / 'data'
    data.mkdir()
    for half in ('int', 'atm'):
        _write_valid_nc(str(data / f'10_{half}.nc'))
    _write_timed_nc(str(data / '20p000_int.nc'), 20.0002)
    _write_valid_nc(str(data / '20p000_atm.nc'))
    _write_corrupt_nc(str(data / '30_int.nc'))
    _write_valid_nc(str(data / '30_atm.nc'))
    for name in ('10p000', '20p000', '30p000'):
        (data / f'{name}_zalmoxis.dat').write_text('3.4e6\n6.4e6\n')

    out, dropped = select_resumable_snapshot(
        str(tmp_path), _hf_times([10, 20.0002, 20.0004, 30])
    )

    assert out.iloc[-1]['Time'] == pytest.approx(10.0)
    assert dropped == [20, 20, 30]
    assert (data / '10p000_zalmoxis.dat').exists()
    assert not (data / '20p000_zalmoxis.dat').exists()
    assert not (data / '30p000_zalmoxis.dat').exists()


@pytest.mark.unit
def test_select_resumable_snapshot_matches_writer_filename_conventions(tmp_path):
    """Interior and atmosphere (rounded %.0f) names match."""
    data = tmp_path / 'data'
    data.mkdir()
    for t in (10, 20):
        _write_valid_nc(str(data / f'{t}_int.nc'))
        _write_valid_nc(str(data / f'{t}_atm.nc'))

    # Time 30.7: interior and atmosphere round to 31.
    _write_valid_nc(str(data / '31_int.nc'))
    _write_valid_nc(str(data / '31_atm.nc'))

    out, dropped = select_resumable_snapshot(str(tmp_path), _hf_times([10, 20, 30.7]))

    # The offset pair is recognised as complete: nothing dropped, latest kept.
    assert dropped == []
    assert len(out) == 3
    assert out.iloc[-1]['Time'] == pytest.approx(30.7)
    assert not list(data.glob('*.incomplete'))


@pytest.mark.unit
def test_select_resumable_snapshot_dummy_atm_requires_only_interior(tmp_path):
    """With require_atm=False the selector ignores the (absent) atmosphere half."""
    data = tmp_path / 'data'
    data.mkdir()
    for t in (10, 20, 30):
        _write_valid_nc(str(data / f'{t}_int.nc'))  # no _atm.nc written at all

    out, dropped = select_resumable_snapshot(
        str(tmp_path), _hf_times([10, 20, 30]), require_atm=False
    )

    assert dropped == []
    assert int(out.iloc[-1]['Time']) == 30


@pytest.mark.unit
def test_select_resumable_snapshot_raises_when_no_complete_pair(tmp_path):
    """No resumable row raises, so the caller can restart fresh.

    Two ways to reach it: the scan walks every row and finds none backed by a
    readable pair, or there is no row to walk at all. The empty helpfile is the
    boundary case where the loop body never runs, so the raise has to come from
    the post-loop check rather than from a failed probe inside it.
    """
    data = tmp_path / 'data'
    data.mkdir()
    for t in (10, 20):
        _write_corrupt_nc(str(data / f'{t}_int.nc'))
        _write_corrupt_nc(str(data / f'{t}_atm.nc'))
    (data / '20p000_zalmoxis.dat').write_text('3.4e6\n6.4e6\n')

    with pytest.raises(RuntimeError, match='No complete'):
        select_resumable_snapshot(str(tmp_path), _hf_times([10, 20]))
    assert (data / '20p000_zalmoxis.dat').exists(), 'a failed selection deletes nothing'

    # Boundary: a helpfile with no rows has nothing to resume from either.
    with pytest.raises(RuntimeError, match='No complete'):
        select_resumable_snapshot(str(tmp_path), _hf_times([]))


@pytest.mark.unit
def test_failed_selection_restores_quarantined_files(tmp_path):
    """A failed selection restores every quarantined file and deletes none.

    A successful selection deletes the quarantined trailing files, which are
    unusable once the helpfile is truncated below them; a FAILED selection
    must do the opposite and put every file back under its original name, so
    a failed resume attempt stays lossless and a later retry or manual
    inspection sees the run directory exactly as it was. Discrimination:
    each file carries unique bytes and the restored files must match them,
    so a re-created placeholder or a cross-file swap cannot pass.
    """
    data = tmp_path / 'data'
    data.mkdir()
    payloads = {}
    for t in (10, 20):
        for half in ('int', 'atm'):
            p = data / f'{t}_{half}.nc'
            _write_corrupt_nc(str(p))
            # Make each corrupt file unique so restore is distinguishable
            # from recreation; appending keeps the file corrupt.
            p.write_bytes(p.read_bytes() + p.name.encode())
            payloads[p.name] = p.read_bytes()

    with pytest.raises(RuntimeError, match='No complete'):
        select_resumable_snapshot(str(tmp_path), _hf_times([10, 20]))

    leftovers = sorted(f.name for f in data.iterdir())
    assert leftovers == sorted(payloads), (
        'originals must be back under their exact names with no .incomplete strays'
    )
    for name, blob in payloads.items():
        assert (data / name).read_bytes() == blob


def _write_valid_json(path: str) -> str:
    """Create a minimal, valid SPIDER-style interior JSON snapshot."""
    with open(path, 'w') as fh:
        json.dump({'data': {'S': [1.0, 2.0]}}, fh)
    return path


def _write_corrupt_json(path: str) -> str:
    """Create a truncated JSON file (present but not parseable)."""
    with open(path, 'w') as fh:
        fh.write('{"data": {"S": [1.0, 2.')  # cut off mid-write
    return path


def _write_timed_json(path: str, time: float) -> str:
    """Create a valid SPIDER-style JSON snapshot recording ``time_years``."""
    with open(path, 'w') as fh:
        json.dump({'time_years': float(time), 'data': {'S': [1.0, 2.0]}}, fh)
    return path


@pytest.mark.unit
def test_interior_snapshot_names_track_each_writer_convention():
    """Each interior module's probe uses that writer's own filename format.

    Aragog names its snapshot with the sub-year form ``'884p700_int.nc'`` and
    also answers to the dot-decimal and whole-year forms, so a directory
    carrying any of them resumes. SPIDER writes the rounded year. The dummy
    and boundary interiors write no snapshot at all.
    """
    # Aragog: p-form first, dot-form second, whole-year last.
    assert _interior_snapshot_names(30.7, 'aragog') == [
        '30p700_int.nc',
        '30.700_int.nc',
        '31_int.nc',
    ]
    assert _interior_snapshot_names(30.0, 'aragog') == [
        '30p000_int.nc',
        '30.000_int.nc',
        '30_int.nc',
    ]

    # SPIDER keeps the whole-year JSON name (the SPIDER binary owns the file).
    assert _interior_snapshot_names(30.7, 'spider') == ['31.json']
    # The binary rounds a half year up with llround, also to an odd year.
    assert _interior_snapshot_names(30.5, 'spider') == ['31.json']
    assert _interior_snapshot_names(0.49999999999999994, 'spider') == ['0.json']
    # A row without a finite time names a file that does not exist, for each module.
    assert _interior_snapshot_names(np.nan, 'spider') == ['nan.json']
    assert _interior_snapshot_names(np.inf, 'spider') == ['inf.json']

    # Dummy and boundary write no interior snapshot: empty constraint.
    assert _interior_snapshot_names(30.7, 'dummy') == []
    assert _interior_snapshot_names(30.7, 'boundary') == []

    # Unknown module falls back to the Aragog default rather than crashing.
    assert _interior_snapshot_names(30.7, 'other') == [
        '30p700_int.nc',
        '30.700_int.nc',
        '31_int.nc',
    ]


@pytest.mark.unit
def test_atm_snapshot_names_floating_convention():
    """The atmosphere probe names the p-form, dot-form, and whole-year form."""
    # p-form first, dot-form second, whole-year last.
    assert _atm_snapshot_names(30.7) == [
        '30p700_atm.nc',
        '30.700_atm.nc',
        '31_atm.nc',
    ]
    assert _atm_snapshot_names(30.0) == [
        '30p000_atm.nc',
        '30.000_atm.nc',
        '30_atm.nc',
    ]

    # Zero time
    assert _atm_snapshot_names(0.0) == [
        '0p000_atm.nc',
        '0.000_atm.nc',
        '0_atm.nc',
    ]

    # Negative time: raises ValueError
    with pytest.raises(ValueError, match='Negative time'):
        _atm_snapshot_names(-1.0)


@pytest.mark.unit
def test_snapshot_readable_dispatches_json_and_netcdf(tmp_path):
    """_snapshot_readable validates a .json half by parse and an .nc half by open.

    SPIDER's interior half is JSON; a truncated write parses as invalid. The
    netCDF halves keep the existing open-check. Covers valid, corrupt, and
    absent for both extensions.
    """
    good_json = _write_valid_json(str(tmp_path / 'ok.json'))
    bad_json = _write_corrupt_json(str(tmp_path / 'bad.json'))
    good_nc = _write_valid_nc(str(tmp_path / 'ok.nc'))

    assert _snapshot_readable(good_json) is True
    assert _snapshot_readable(bad_json) is False
    assert _snapshot_time(bad_json) is None
    assert _snapshot_readable(str(tmp_path / 'missing.json')) is False
    # netCDF dispatch unchanged.
    assert _snapshot_readable(good_nc) is True
    assert _snapshot_readable(str(tmp_path / 'missing.nc')) is False


@pytest.mark.unit
def test_select_resumable_snapshot_resumes_spider_json_history(tmp_path):
    """A SPIDER interior (JSON snapshots) resumes; the Aragog-only probe would not.

    SPIDER writes ``'%.0f.json'`` interior snapshots and no ``_int.nc``. With
    ``interior_module='spider'`` the selector must recognise the JSON half and
    keep the latest row; a probe hard-coded to the Aragog ``_int.nc`` name
    would find no interior half on any row and raise the no-complete-pair
    error, a regression against a SPIDER resume that worked before.
    """
    data = tmp_path / 'data'
    data.mkdir()
    for t in (10, 20, 30):
        _write_valid_json(str(data / f'{t:.0f}.json'))

    out, dropped = select_resumable_snapshot(
        str(tmp_path), _hf_times([10, 20, 30]), require_atm=False, interior_module='spider'
    )

    assert dropped == []
    assert int(out.iloc[-1]['Time']) == 30
    # Discrimination guard: the Aragog-name probe sees no interior half here,
    # so it would raise rather than return the valid latest row.
    with pytest.raises(RuntimeError, match='No complete'):
        select_resumable_snapshot(
            str(tmp_path), _hf_times([10, 20, 30]), require_atm=False, interior_module='aragog'
        )


@pytest.mark.unit
def test_select_resumable_snapshot_falls_back_on_corrupt_spider_json(tmp_path):
    """A truncated latest SPIDER JSON trims to the prior complete snapshot."""
    data = tmp_path / 'data'
    data.mkdir()
    for t in (10, 20):
        _write_valid_json(str(data / f'{t:.0f}.json'))
    _write_corrupt_json(str(data / '30.json'))

    out, dropped = select_resumable_snapshot(
        str(tmp_path), _hf_times([10, 20, 30]), require_atm=False, interior_module='spider'
    )

    assert dropped == [30]
    assert int(out.iloc[-1]['Time']) == 20
    # The truncated latest half keeps its bytes under a name SPIDER's latest-json
    # glob does not match, so the glob lands on time 20.
    assert (data / '30.json.incomplete').read_bytes() == b'{"data": {"S": [1.0, 2.'
    assert not (data / '30.json').exists()


@pytest.mark.unit
def test_select_resumable_snapshot_dummy_interior_trusts_helpfile(tmp_path):
    """Dummy/boundary interiors write no snapshot, so resume trusts the helpfile.

    With ``interior_module='dummy'`` and no atmosphere half, no snapshot file
    exists on disk at all; the selector must impose no interior constraint and
    keep the latest helpfile row rather than raise for a missing ``_int.nc``.
    """
    data = tmp_path / 'data'
    data.mkdir()  # deliberately empty: dummy interior + dummy atm write nothing

    out, dropped = select_resumable_snapshot(
        str(tmp_path), _hf_times([10, 20, 30]), require_atm=False, interior_module='dummy'
    )

    assert dropped == []
    assert int(out.iloc[-1]['Time']) == 30
    assert not list(data.glob('*.incomplete'))


@pytest.mark.unit
def test_select_resumable_snapshot_accepts_both_atm(tmp_path):
    """A fractional-Time atmosphere is recognised, not quarantined.

    JANUS and AGNI use a floating point rounding convention to look for
    ``31_atm.nc`` given time 30.7  - both modules now round in the same way.
    """
    data = tmp_path / 'data'
    data.mkdir()
    for t in (10, 20):
        _write_valid_nc(str(data / f'{t}_int.nc'))
        _write_valid_nc(str(data / f'{t}_atm.nc'))

    # Time 30.7: interior rounds to 31
    _write_valid_nc(str(data / '31_int.nc'))
    _write_valid_nc(str(data / '31_atm.nc'))

    out, dropped = select_resumable_snapshot(str(tmp_path), _hf_times([10, 20, 30.7]))

    assert dropped == []
    assert len(out) == 3
    assert out.iloc[-1]['Time'] == pytest.approx(30.7)

    # Discrimination guard: nothing quarantined
    assert not list(data.glob('*.incomplete'))
    assert (data / '31_atm.nc').exists()


@pytest.mark.unit
def test_select_resumable_snapshot_rejects_cross_row_atm_collision(tmp_path):
    """A row's missing atmosphere is not satisfied by an adjacent row's file.

    SPIDER writes rounded ``'%.0f.json'`` interiors and AGNI writes rounded
    ``'%.0f_atm.nc'`` atmospheres. Time 30.2 rounds to 30 for both halves and
    Time 30.7 rounds to 31. If Time 30.7's own ``31_atm.nc`` never landed while
    Time 30.2's ``30_atm.nc`` is on disk, a probe that also accepted the
    truncated ``30_atm.nc`` for Time 30.7 would pair 30.7's interior with
    30.2's atmosphere and resume from a mismatched state. The single AGNI
    convention probes only ``31_atm.nc`` for 30.7, so the row is dropped and
    30.2's valid pair is left in place.
    """
    data = tmp_path / 'data'
    data.mkdir()
    # Time 30.2: complete SPIDER-JSON + AGNI pair (both round to 30).
    _write_valid_json(str(data / '30.json'))
    _write_valid_nc(str(data / '30_atm.nc'))
    # Time 30.7: interior present (rounds to 31); its own atmosphere is absent.
    _write_valid_json(str(data / '31.json'))
    # 31_atm.nc deliberately not written.

    out, dropped = select_resumable_snapshot(
        str(tmp_path),
        _hf_times([30.2, 30.7]),
        interior_module='spider',
    )

    # 30.7 is rejected (its own atmosphere is missing); resume falls to 30.2.
    assert dropped == [30]
    assert len(out) == 1
    assert out.iloc[-1]['Time'] == pytest.approx(30.2)
    # 30.2's valid pair must survive untouched: neither file is a candidate for
    # 30.7 under the single rounded convention, so the collision cannot consume
    # them.
    assert (data / '30_atm.nc').exists()
    assert (data / '30.json').exists()
    # 30.7's orphaned interior is deleted so SPIDER's latest-json glob
    # cannot load it against the 30.2-trimmed helpfile.
    assert not (data / '31.json.incomplete').exists()
    assert not (data / '31.json').exists()


@pytest.mark.unit
def test_a_helpfile_predating_a_schema_column_still_resumes(tmp_path):
    """A run in flight when a column is added must survive its own resume.

    The helpfile a run writes carries the schema in force when it started.
    Adding a column and resuming feeds that file's last row straight back into
    ExtendHelpfile, which rejects a row missing any schema key, so without a
    backfill every in-flight run in the fleet dies on its next restart, whether
    or not it uses the feature the column belongs to. The backfill is zero:
    exact for a column that resets every step, and the best available value,
    though not lossless, for one that accumulates over the whole run. See
    ReadHelpfileFromCSV for which of the three columns below is which.
    """
    from proteus.utils.coupler import (
        ExtendHelpfile,
        GetHelpfileKeys,
        ReadHelpfileFromCSV,
        ZeroHelpfileRow,
    )

    absent = (
        'M_accreted_rock',
        'esc_kg_cumulative',
        'n_impacts_applied',
        'step_dE_impact_J',
    )
    row = ZeroHelpfileRow()
    for key in absent:
        assert key in row, f'{key} must be in the current schema for this test to mean anything'
        del row[key]

    pd.DataFrame([row]).to_csv(tmp_path / 'runtime_helpfile.csv', sep='\t', index=False)

    loaded = ReadHelpfileFromCSV(str(tmp_path))

    # Every schema column is present, and the ones that were absent read zero
    # rather than NaN, which would poison any later arithmetic on them.
    for key in GetHelpfileKeys():
        assert key in loaded.columns, f'{key} missing after backfill'
    for key in absent:
        assert loaded[key].iloc[-1] == pytest.approx(0.0, abs=1e-30)
        assert np.isfinite(loaded[key].iloc[-1])

    # The resume path itself: the restored row is accepted.
    ExtendHelpfile(loaded, loaded.iloc[-1].to_dict())

    # Columns the file did carry are untouched, so the backfill does not
    # overwrite real data with zeros.
    original = ZeroHelpfileRow()
    original['T_surf'] = 1234.5
    for key in absent:
        del original[key]
    pd.DataFrame([original]).to_csv(tmp_path / 'runtime_helpfile.csv', sep='\t', index=False)
    reloaded = ReadHelpfileFromCSV(str(tmp_path))
    assert reloaded['T_surf'].iloc[-1] == pytest.approx(1234.5, rel=1e-9)


@pytest.mark.unit
def test_a_helpfile_missing_physical_state_is_refused_not_zero_filled():
    """Only declared zero-fill columns may be read as zero; state columns must fail.

    The declared columns are safe to zero-fill for the two reasons explained in
    ReadHelpfileFromCSV. Every other column holds instantaneous physical state,
    where zero is a specific and wrong value, not an unknown one. A zero-filled
    surface temperature or planet mass would be read as real by everything
    downstream and would quietly poison a resumed run, which is worse than the
    loud failure this function gave before the backfill existed. So the backfill
    is scoped to a declared set, and anything outside it still stops the run.
    """
    from proteus.utils.coupler import (
        RESUMABLE_ZERO_FILL_KEYS,
        GetHelpfileKeys,
        ReadHelpfileFromCSV,
    )

    # Every fillable key is in the schema, so the set cannot drift into naming
    # columns that no longer exist.
    assert RESUMABLE_ZERO_FILL_KEYS <= set(GetHelpfileKeys())

    with tempfile.TemporaryDirectory() as tmpdir:
        row = ZeroHelpfileRow()
        row['T_surf'] = 1500.0
        del row['T_surf']  # a state column, not a ledger
        pd.DataFrame([row]).to_csv(
            os.path.join(tmpdir, 'runtime_helpfile.csv'), sep='\t', index=False
        )

        with pytest.raises(Exception, match='physical state'):
            ReadHelpfileFromCSV(tmpdir)

    # The same function still fills a ledger column, so the guard discriminates
    # between the two rather than refusing every schema change.
    with tempfile.TemporaryDirectory() as tmpdir:
        row = ZeroHelpfileRow()
        del row['M_accreted_rock']
        pd.DataFrame([row]).to_csv(
            os.path.join(tmpdir, 'runtime_helpfile.csv'), sep='\t', index=False
        )

        loaded = ReadHelpfileFromCSV(tmpdir)
        assert loaded['M_accreted_rock'].iloc[-1] == pytest.approx(0.0, abs=1e-30)


@pytest.mark.unit
def test_a_helpfile_without_the_escape_diagnostics_resumes_them_as_not_evaluated(tmp_path):
    """A run written before the dispatcher columns resumes them as "not evaluated".

    The six diagnostics that write -1 when the dispatcher did not evaluate them
    read back as -1, not as a zero that would look like a value; the codes and
    the flag bits read back as 0, which is their "not set".
    """
    from proteus.utils.coupler import (
        ESCAPE_NOT_EVALUATED_KEYS,
        RESUMABLE_ZERO_FILL_KEYS,
        ReadHelpfileFromCSV,
    )

    assert ESCAPE_NOT_EVALUATED_KEYS <= RESUMABLE_ZERO_FILL_KEYS
    row = ZeroHelpfileRow()
    escape_keys = [k for k in row if k.startswith('esc_') and k in RESUMABLE_ZERO_FILL_KEYS]
    for key in escape_keys:
        del row[key]
    pd.DataFrame([row]).to_csv(tmp_path / 'runtime_helpfile.csv', sep='\t', index=False)

    loaded = ReadHelpfileFromCSV(str(tmp_path)).iloc[-1]
    for key in escape_keys:
        want = -1.0 if key in ESCAPE_NOT_EVALUATED_KEYS else 0.0
        assert loaded[key] == pytest.approx(want, abs=0.0), key
    assert {'esc_regime', 'esc_flags', 'esc_kn_sonic'} <= set(escape_keys)


@pytest.mark.unit
def test_a_helpfile_without_m_desiccated_resumes_with_nothing_booked(tmp_path):
    """M_desiccated is a ledger: a helpfile written before the column resumes with it at zero."""
    from proteus.utils.coupler import GetHelpfileKeys, ReadHelpfileFromCSV

    row = ZeroHelpfileRow()
    del row['M_desiccated']
    pd.DataFrame([row]).to_csv(tmp_path / 'runtime_helpfile.csv', sep='\t', index=False)

    loaded = ReadHelpfileFromCSV(str(tmp_path))
    assert loaded['M_desiccated'].iloc[-1] == pytest.approx(0.0, abs=1e-30)
    assert set(loaded.columns) == set(GetHelpfileKeys())


@pytest.mark.unit
def test_a_helpfile_without_m_core_solve_resumes_with_zero(tmp_path):
    """M_core_solve records the core mass of the last structure solve: a helpfile written
    before the column resumes with it at zero and keeps M_core as written."""
    from proteus.utils.coupler import GetHelpfileKeys, ReadHelpfileFromCSV

    row = ZeroHelpfileRow()
    row['M_core'] = 1.95e24  # kg
    del row['M_core_solve']
    pd.DataFrame([row]).to_csv(tmp_path / 'runtime_helpfile.csv', sep='\t', index=False)

    loaded = ReadHelpfileFromCSV(str(tmp_path))
    assert loaded['M_core_solve'].iloc[-1] == pytest.approx(0.0, abs=1e-30)
    assert loaded['M_core'].iloc[-1] == pytest.approx(1.95e24, rel=1e-15)
    assert set(loaded.columns) == set(GetHelpfileKeys())


@pytest.mark.unit
def test_m_dissolved_target_survives_a_resume_and_an_older_helpfile_reads_zero(tmp_path):
    """M_dissolved_target is read back from the helpfile, so a resumed wet run keeps the
    dissolved mass of its last solve. A helpfile written before the column reads it as zero,
    which restore_dissolved_target then rebuilds for a wet mantle."""
    from proteus.utils.coupler import GetHelpfileKeys, ReadHelpfileFromCSV

    row = ZeroHelpfileRow()
    row['M_dissolved_target'] = 2.55e21  # kg
    pd.DataFrame([row]).to_csv(tmp_path / 'runtime_helpfile.csv', sep='\t', index=False)
    loaded = ReadHelpfileFromCSV(str(tmp_path))
    assert loaded['M_dissolved_target'].iloc[-1] == pytest.approx(2.55e21, rel=1e-12)

    del row['M_dissolved_target']
    pd.DataFrame([row]).to_csv(tmp_path / 'runtime_helpfile.csv', sep='\t', index=False)
    loaded = ReadHelpfileFromCSV(str(tmp_path))
    assert loaded['M_dissolved_target'].iloc[-1] == pytest.approx(0.0, abs=1e-30)
    assert set(loaded.columns) == set(GetHelpfileKeys())


@pytest.mark.unit
def test_a_helpfile_without_the_skin_conductivity_resumes_with_zero(tmp_path):
    """boundary_layer_conductivity is zero-filled for a helpfile that predates it, so an
    older run resumes; boundary_layer_thickness is kept, and the skin step writes both
    again after the first outgassing step."""
    from proteus.utils.coupler import (
        RESUMABLE_ZERO_FILL_KEYS,
        GetHelpfileKeys,
        ReadHelpfileFromCSV,
    )

    assert 'boundary_layer_conductivity' in RESUMABLE_ZERO_FILL_KEYS
    assert 'boundary_layer_thickness' not in RESUMABLE_ZERO_FILL_KEYS
    row = ZeroHelpfileRow()
    row['boundary_layer_thickness'] = 0.01  # m
    del row['boundary_layer_conductivity']
    pd.DataFrame([row, row]).to_csv(tmp_path / 'runtime_helpfile.csv', sep='\t', index=False)

    loaded = ReadHelpfileFromCSV(str(tmp_path))
    assert loaded['boundary_layer_conductivity'].tolist() == [0.0, 0.0]
    assert loaded['boundary_layer_thickness'].tolist() == pytest.approx([0.01, 0.01])
    assert set(loaded.columns) == set(GetHelpfileKeys())


@pytest.mark.unit
def test_a_helpfile_without_f_remelt_resumes_with_no_remelt_recorded(tmp_path):
    """f_remelt is in the schema and zero-filled: an older helpfile resumes with 0 on every row."""
    from proteus.utils.coupler import (
        RESUMABLE_ZERO_FILL_KEYS,
        GetHelpfileKeys,
        ReadHelpfileFromCSV,
    )

    assert 'f_remelt' in GetHelpfileKeys()
    assert 'f_remelt' in RESUMABLE_ZERO_FILL_KEYS
    row = ZeroHelpfileRow()
    del row['f_remelt']
    pd.DataFrame([row, row]).to_csv(tmp_path / 'runtime_helpfile.csv', sep='\t', index=False)
    loaded = ReadHelpfileFromCSV(str(tmp_path))
    assert loaded['f_remelt'].tolist() == [0.0, 0.0]


@pytest.mark.unit
def test_the_core_table_flags_resume_as_zero_or_as_stored():
    """Hypothesis over helpfiles with or without struct_core_T_used and struct_core_T_excess:
    an absent column resumes as 0.0 on every row (no core temperature table), a present column
    keeps its stored values bit for bit."""
    pytest.importorskip('hypothesis')
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from proteus.utils.coupler import ReadHelpfileFromCSV

    keys = ('struct_core_T_used', 'struct_core_T_excess')
    values = {
        'struct_core_T_used': st.sampled_from([0.0, 1.0]),
        'struct_core_T_excess': st.floats(0.0, 0.1, allow_nan=False),
    }

    @settings(max_examples=40, deadline=None)
    @given(
        present=st.sets(st.sampled_from(keys)),
        rows=st.integers(1, 4).flatmap(
            lambda n: st.lists(st.fixed_dictionaries(values), min_size=n, max_size=n)
        ),
    )
    def check(present, rows):
        table = []
        for stored in rows:
            row = ZeroHelpfileRow()
            for key in keys:
                if key in present:
                    row[key] = stored[key]
                else:
                    del row[key]
            table.append(row)
        with tempfile.TemporaryDirectory() as tmp:
            pd.DataFrame(table).to_csv(
                os.path.join(tmp, 'runtime_helpfile.csv'), sep='\t', index=False
            )
            try:
                loaded = ReadHelpfileFromCSV(tmp)
            except Exception as exc:
                pytest.fail(
                    f'a helpfile with columns {sorted(present)} did not resume: {exc!r}'
                )
        for key in keys:
            want = [r[key] for r in rows] if key in present else [0.0] * len(rows)
            assert loaded[key].tolist() == want, key

    check()


@pytest.mark.unit
def test_read_helpfile_from_csv_loads_legacy_helpfile_with_zero_filled_columns(tmp_path):
    """A legacy helpfile without n_impacts_applied loads successfully with zero backfill."""
    import shutil
    from pathlib import Path

    from proteus.utils.coupler import ReadHelpfileFromCSV

    fixture_path = (
        Path(__file__).parent / 'fixtures' / 'legacy_helpfile_without_impact_counter.csv'
    )
    dest_path = tmp_path / 'runtime_helpfile.csv'
    shutil.copyfile(fixture_path, dest_path)

    loaded = ReadHelpfileFromCSV(str(tmp_path))
    assert 'n_impacts_applied' in loaded.columns
    assert (loaded['n_impacts_applied'] == 0.0).all()
    # written before the count of columns that could not set the energy balance
    assert 'atm_nonphysical_iters' not in open(fixture_path).readline().split()
    assert (loaded['atm_nonphysical_iters'] == 0.0).all()
    assert 'atm_fluxes_carried' not in open(fixture_path).readline().split()
    assert (loaded['atm_fluxes_carried'] == 0.0).all()


def _write_timed_nc(path: str, time: float | None) -> str:
    """Create a valid interior snapshot recording ``time``, or none at all."""
    from netCDF4 import Dataset

    with Dataset(path, 'w') as ds:
        ds.createDimension('x', 1)
        if time is not None:
            ds.createVariable('time', 'f8')
            ds['time'][...] = float(time)
    return path


@pytest.mark.unit
def test_snapshot_time_reads_what_the_writer_recorded(tmp_path):
    """The recorded time is read back from either writer, or reported absent.

    Contract clause: the snapshot filenames are keyed on a whole year, so the
    name cannot tell two steps inside one year apart. Both interior writers
    record the time they wrote, and reading it back is what lets a resume
    tell a row's own state from one a neighbouring step left behind. A file
    that records nothing has to be reported as such rather than guessed at,
    because that is what every directory written before the field existed
    looks like.

    Verifies:
    - The netCDF ``time`` variable and SPIDER's ``time_years`` entry are both
      read, including a fractional time the filename cannot express.
    - A file of either kind without the field reports None rather than zero,
      which would otherwise read as a snapshot from the start of the run.
    - A corrupt file and a missing one report None instead of raising, so the
      readability probe stays the one place that judges those.
    """
    assert _snapshot_time(_write_timed_nc(str(tmp_path / 'a_int.nc'), 70.8)) == pytest.approx(
        70.8, rel=1e-12
    )
    assert _snapshot_time(_write_timed_nc(str(tmp_path / 'b_int.nc'), None)) is None

    spider = str(tmp_path / 'c.json')
    with open(spider, 'w') as fh:
        json.dump({'time_years': 70.2, 'data': {}}, fh)
    assert _snapshot_time(spider) == pytest.approx(70.2, rel=1e-12)
    assert _snapshot_time(_write_valid_json(str(tmp_path / 'd.json'))) is None

    assert _snapshot_time(_write_corrupt_nc(str(tmp_path / 'e_int.nc'))) is None
    assert _snapshot_time(str(tmp_path / 'missing_int.nc')) is None


@pytest.mark.unit
def test_snapshot_belongs_to_matches_the_row_it_was_written_for(tmp_path):
    """A file counts as a row's own only when it records that row's time.

    Contract clause: a step less than a year from its neighbour writes to the
    same filename, so a file found under a row's name may be another step's.
    Matching on the recorded time is what separates them, and a file that
    records nothing keeps the old behaviour of being accepted on its name.

    Verifies:
    - The row's own time matches and a neighbouring step's does not, at a
      separation the filename itself cannot resolve.
    - A file with no recorded time is accepted, so directories written before
      the field existed still resume.
    - The tolerance admits the round trip of an 11-digit helpfile and
      still rejects a step a thousandth of a year away.
    """
    own = _write_timed_nc(str(tmp_path / 'own_int.nc'), 70.2)
    other = _write_timed_nc(str(tmp_path / 'other_int.nc'), 70.8)
    legacy = _write_timed_nc(str(tmp_path / 'legacy_int.nc'), None)

    assert _snapshot_belongs_to(own, 70.2) is True
    assert _snapshot_belongs_to(other, 70.2) is False, (
        'a snapshot written 0.6 yr later was accepted as this row, which is '
        'the mismatch the whole-year filename cannot rule out'
    )
    assert _snapshot_belongs_to(legacy, 70.2) is True

    # An 11-digit helpfile moves Time in about the eleventh digit; that row must match.
    assert _snapshot_belongs_to(own, float('%.10e' % 70.2)) is True
    # A step a thousandth of a year away is a different step, not a round trip.
    assert _snapshot_belongs_to(own, 70.201) is False

    # At 1 Gyr an 11-digit helpfile moves the row by about 0.05 yr, which must match;
    # a step 0.7 yr away shares the filename and must not.
    gyr = 1.0e9
    far = _write_timed_nc(str(tmp_path / 'gyr_int.nc'), gyr)
    assert _snapshot_belongs_to(far, float('%.10e' % gyr)) is True
    assert _snapshot_belongs_to(far, gyr + 0.7) is False
    assert _snapshot_belongs_to(far, gyr + 0.2) is False

    # Past a few Gyr the helpfile cannot resolve two rows inside one filename
    # at all, so the file is accepted on its name rather than a row that is
    # perfectly resumable being refused.
    beyond = 1.0e10
    unresolvable = _write_timed_nc(str(tmp_path / 'beyond_int.nc'), beyond)
    assert _snapshot_belongs_to(unresolvable, beyond + 0.7) is True


@pytest.mark.unit
def test_snapshot_time_margin_is_four_times_the_11_digit_shift(tmp_path):
    """At 1e8 yr the margin is 4 x 5e-11 x 1e8 = 0.02 yr: an offset of 0.015 yr
    matches, which a margin of one shift (0.005 yr) would reject, and 0.025 yr does not."""
    snap = _write_timed_nc(str(tmp_path / 'snap_int.nc'), 1.0e8)

    assert _snapshot_belongs_to(snap, 1.0e8 + 0.015) is True
    assert _snapshot_belongs_to(snap, 1.0e8 + 0.025) is False


@pytest.mark.unit
def test_select_resumable_snapshot_rejects_a_later_steps_snapshot(tmp_path):
    """A snapshot left by a step the helpfile never recorded is not resumed from.

    Physical scenario: the interior writes its snapshot during a step and the
    helpfile row is written at the end of it, so a run killed in between
    leaves a file whose name rounds onto the previous row while its contents
    are the next step's mantle. Resuming there would continue from a state
    the helpfile has no row for, and nothing in the filename says so.

    Verifies:
    - The row is rejected and the walk continues to an earlier complete one.
    - The same directory with the file recording the row's own time resumes at
      that row, so the rejection is the recorded time doing its work rather
      than the row being unusable for another reason.
    """
    data = tmp_path / 'data'
    data.mkdir()
    for t in (0, 1, 2):
        _write_timed_nc(str(data / f'{t}_int.nc'), float(t))
    # Named for the 70.2 row, holding the state written at 70.8.
    _write_timed_nc(str(data / '70_int.nc'), 70.8)

    out, dropped = select_resumable_snapshot(
        str(tmp_path), _hf_times([0, 1, 2, 70.2]), require_atm=False, interior_module='aragog'
    )
    assert dropped == [70]
    assert out.iloc[-1]['Time'] == pytest.approx(2.0), (
        f'resumed at {out.iloc[-1]["Time"]} from a snapshot written 0.6 yr later, '
        'so the interior would continue from a state the helpfile has no row for'
    )

    # Discrimination: the same row with its own snapshot is resumable.
    _write_timed_nc(str(data / '70_int.nc'), 70.2)
    kept, none_dropped = select_resumable_snapshot(
        str(tmp_path), _hf_times([0, 1, 2, 70.2]), require_atm=False, interior_module='aragog'
    )
    assert none_dropped == []
    assert kept.iloc[-1]['Time'] == pytest.approx(70.2)


@pytest.mark.unit
def test_select_resumable_snapshot_leaves_another_steps_file_in_place(tmp_path):
    """Dropping a row does not take a file that belongs to a different step.

    Contract clause: a row without a complete pair has its own snapshot halves
    moved aside so the modules' latest-file globs cannot pick them up. A file
    that records a different time is not one of those halves, whatever its
    name suggests, and removing it would destroy state the run may still need.

    Verifies:
    - The dropped row's own atmosphere half is quarantined and swept, as
      before.
    - The interior file recording another step's time survives untouched, and
      still holds that step's time afterwards.
    """
    data = tmp_path / 'data'
    data.mkdir()
    for t in (0, 1, 2):
        _write_timed_nc(str(data / f'{t}_int.nc'), float(t))
        _write_timed_nc(str(data / f'{t}_atm.nc'), float(t))
    _write_timed_nc(str(data / '70_int.nc'), 70.8)  # a later step's interior
    _write_timed_nc(str(data / '70_atm.nc'), 70.2)  # the dropped row's own half

    out, dropped = select_resumable_snapshot(
        str(tmp_path),
        _hf_times([0, 1, 2, 70.2]),
        require_atm=True,
        interior_module='aragog',
    )

    assert dropped == [70]
    assert out.iloc[-1]['Time'] == pytest.approx(2.0)
    assert not (data / '70_atm.nc').exists(), (
        "the dropped row's own atmosphere half was left where a latest-file "
        'glob can still reach it'
    )
    assert (data / '70_int.nc').is_file(), (
        'dropping the row removed a snapshot belonging to a different step, '
        'which is state no other file carries'
    )
    assert _snapshot_time(str(data / '70_int.nc')) == pytest.approx(70.8, rel=1e-12)


def _write_spider_json(path: str, time: float | str | None) -> str:
    """Create a SPIDER-shaped interior snapshot recording ``time_years``.

    SPIDER writes the achieved time at the top level of its JSON, which is
    what ``ReadSPIDER`` reads back in place of the rounded filename. Passing
    None omits the field, which is what an older output directory looks like.
    """
    payload: dict = {'step': 7, 'data': {'S': [1.0, 2.0]}}
    if time is not None:
        payload['time_years'] = time
    with open(path, 'w') as fh:
        json.dump(payload, fh)
    return path


@pytest.mark.unit
def test_snapshot_time_reads_a_spider_json_however_it_stores_the_number(tmp_path):
    """SPIDER's recorded time is read whether it is a number or a string.

    Contract clause: the interior half of a SPIDER resume is a JSON file, and
    the field the resume matches on is the same one ``ReadSPIDER`` uses for
    the coupling clock, where it is read through a ``float`` for the same
    reason. SPIDER writes it as a JSON number today; the surrounding file
    carries other quantities as strings, so the reader takes either and a run
    does not fall back to matching on the filename if that ever changes.

    Verifies:
    - A numeric and a string ``time_years`` both read back as the same float.
    - A file without the field reports None, so it is accepted on its name
      rather than being read as a snapshot from time zero.
    """
    numeric = _write_spider_json(str(tmp_path / 'a.json'), 70.2)
    stringy = _write_spider_json(str(tmp_path / 'b.json'), '70.2')
    legacy = _write_spider_json(str(tmp_path / 'c.json'), None)

    assert _snapshot_time(numeric) == pytest.approx(70.2, rel=1e-12)
    assert _snapshot_time(stringy) == pytest.approx(70.2, rel=1e-12)
    assert _snapshot_time(legacy) is None


@pytest.mark.unit
def test_select_resumable_snapshot_matches_a_spider_row_to_its_own_json(tmp_path):
    """A SPIDER row resumes from the JSON written for it, not a neighbour's.

    Physical scenario: SPIDER names its snapshot for the time rounded to a
    whole year and records the time it achieved inside, so two steps rounding
    into the same year land on one file and the later one overwrites it. A
    run killed between a write and the helpfile row it belongs to leaves that
    file under a row whose state it does not hold, and resuming on the name
    alone hands the run a mantle from a step the helpfile has no row for.

    Verifies:
    - A JSON recording another step's time is not accepted for this row, and
      the walk continues to a row whose own snapshot is there.
    - The same directory with the JSON recording the row's own time resumes at
      that row, so the rejection is the recorded time and not the row being
      unusable.
    - A JSON with no recorded time is accepted on its name, so output written
      before the field was read still resumes.
    """
    data = tmp_path / 'data'
    data.mkdir()
    for t in (0, 1, 2):
        _write_spider_json(str(data / f'{t}.json'), float(t))
    # Named for the 70.2 row, holding the step SPIDER achieved at 70.4.
    _write_spider_json(str(data / '70.json'), 70.4)

    out, dropped = select_resumable_snapshot(
        str(tmp_path), _hf_times([0, 1, 2, 70.2]), require_atm=False, interior_module='spider'
    )
    assert dropped == [70]
    assert out.iloc[-1]['Time'] == pytest.approx(2.0), (
        f'resumed at {out.iloc[-1]["Time"]} from a JSON recording 70.4, so SPIDER '
        'would restart from a state the helpfile has no row for'
    )

    _write_spider_json(str(data / '70.json'), 70.2)
    kept, none_dropped = select_resumable_snapshot(
        str(tmp_path), _hf_times([0, 1, 2, 70.2]), require_atm=False, interior_module='spider'
    )
    assert none_dropped == []
    assert kept.iloc[-1]['Time'] == pytest.approx(70.2)

    _write_spider_json(str(data / '70.json'), None)
    legacy, legacy_dropped = select_resumable_snapshot(
        str(tmp_path), _hf_times([0, 1, 2, 70.2]), require_atm=False, interior_module='spider'
    )
    assert legacy_dropped == []
    assert legacy.iloc[-1]['Time'] == pytest.approx(70.2)


@pytest.mark.unit
def test_select_resumable_snapshot_keeps_the_state_of_another_spider_step(tmp_path):
    """Dropping a SPIDER row does not delete a JSON written for another step.

    Contract clause: a row without a complete pair has its own halves moved
    aside so the module's latest-file glob cannot pick them up. A JSON that
    records a different time is another step's, however closely its rounded
    name fits this row, and deleting it would destroy the only copy of that
    step's interior state. SPIDER restarts from the latest name, so a state after
    the kept row moves aside.

    Verifies:
    - The row is dropped and its own atmosphere half is swept.
    - The JSON recording another step's time is still on disk afterwards, out of
      the reach of the restart, and still records that step.
    """
    data = tmp_path / 'data'
    data.mkdir()
    for t in (0, 1, 2):
        _write_spider_json(str(data / f'{t}.json'), float(t))
        _write_timed_nc(str(data / f'{t}_atm.nc'), float(t))
    _write_spider_json(str(data / '70.json'), 70.4)  # another step's interior
    _write_timed_nc(str(data / '70_atm.nc'), 70.2)  # the dropped row's own half

    out, dropped = select_resumable_snapshot(
        str(tmp_path),
        _hf_times([0, 1, 2, 70.2]),
        require_atm=True,
        interior_module='spider',
    )

    assert dropped == [70]
    assert out.iloc[-1]['Time'] == pytest.approx(2.0)
    assert not (data / '70_atm.nc').exists()
    aside = data / '70.json.incomplete'
    assert aside.is_file(), (
        'dropping the row deleted a SPIDER snapshot belonging to a different '
        'step, which is state no other file carries'
    )
    assert json.loads(aside.read_text())['time_years'] == pytest.approx(70.4, rel=1e-12)
    assert max(int(p.stem) for p in data.glob('*.json')) == 2


# =============================================================================
# Test: select_profile_plot_times() - atmosphere/interior profile-time selection
# =============================================================================


def test_select_profile_plot_times_boundary_uses_atmosphere_times():
    """When the interior writes no snapshots (dummy/boundary), the atmosphere
    NetCDF times are used directly rather than intersected away.

    Regression guard: the previous logic special-cased only 'dummy', so a
    'boundary' interior produced an empty interior time list and the
    intersection wiped out every atmosphere time (empty plot). Here the
    interior list is empty but atmosphere times survive.
    """
    result = select_profile_plot_times([], [10, 30, 20], no_int_snapshots=True)
    assert result == [10, 20, 30]
    # A regression that intersected against the empty interior list would
    # return [] here; assert non-empty and the full atmosphere set.
    assert result != []
    assert set(result) == {10, 20, 30}


def test_select_profile_plot_times_intersects_for_snapshot_interiors():
    """For spider/aragog, profiles are plotted only at times present in BOTH
    the interior and atmosphere outputs (the intersection).

    Discrimination: an atmosphere-only time (30) must be excluded AND a shared
    time (10) must be included - a discriminating pair, not a single check. An
    interior-only time (5) must also be excluded.
    """
    result = select_profile_plot_times([5, 10, 20], [10, 20, 30], no_int_snapshots=False)
    assert result == [10, 20]
    assert 30 not in result  # atmosphere-only time excluded
    assert 5 not in result  # interior-only time excluded
    assert 10 in result  # shared time included


def test_select_profile_plot_times_matches_spider_snapshots_named_by_the_rounded_year():
    """SPIDER names a snapshot by the time rounded to a year (309.json for 309.47 yr),
    so with interior_rounds_to_year the sub-year atmosphere times of a long run match
    and the run is plotted to its end; exact matching keeps only whole-year times."""
    interior = [0, 1, 31, 61, 309, 644, 1110]
    nc = [1.0, 2.0, 31.0, 61.0, 309.47, 643.733, 1110.493]
    rounded = select_profile_plot_times(
        interior, nc, no_int_snapshots=False, interior_rounds_to_year=True
    )
    assert rounded == [1.0, 31.0, 61.0, 309.47, 643.733, 1110.493]
    exact = select_profile_plot_times(interior, nc, no_int_snapshots=False)
    assert exact == [1.0, 31.0, 61.0]  # the earlier behaviour for SPIDER
    assert max(rounded) > 10 * max(exact)


def test_select_profile_plot_times_keeps_one_time_per_rounded_snapshot():
    """Of several atmosphere times that round to one SPIDER snapshot the nearest is kept,
    and a time exactly half a year away, which the two roundings may name differently,
    is left out."""
    result = select_profile_plot_times(
        [10, 20], [9.7, 10.2, 19.5, 20.4], no_int_snapshots=False, interior_rounds_to_year=True
    )
    assert result == [10.2, 20.4]
    assert 19.5 not in result and 9.7 not in result


def test_select_profile_plot_times_empty_atmosphere_returns_empty():
    """With no atmosphere NetCDF times, no profiles can be plotted regardless
    of interior module.

    Edge case: empty atmosphere list under both branches yields an empty
    result (and never raises).
    """
    assert select_profile_plot_times([1, 2, 3], [], no_int_snapshots=False) == []
    assert select_profile_plot_times([], [], no_int_snapshots=True) == []


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_assert_mass_conservation_refuses_a_non_finite_mass():
    """A non-finite mass is refused rather than silently reported as clean.

    Both comparisons the invariant relies on are False for NaN, so without an
    explicit check a row carrying an atmosphere five times its own interior
    passes, which is the opposite of what the invariant exists to say.
    """
    from proteus.utils.coupler import assert_mass_conservation

    # Textbook violation: 5e23 kg of atmosphere over a 1e23 kg interior.
    broken = {
        'M_atm': 5.0e23,
        'M_int': 1.0e23,
        'M_ele': float('nan'),
        'M_planet': float('nan'),
        'M_vol_atm': 0.0,
        'M_vaps': 0.0,
    }
    with pytest.raises(RuntimeError, match='not finite'):
        assert_mass_conservation(broken)

    # The mechanism the check replaces: neither comparison fires on NaN.
    assert not (float('nan') <= 0.0)
    assert not (float('nan') > float('nan') * 1.000001)

    # Each mass is covered, not just the one that happened to be checked first.
    for key in ('M_atm', 'M_planet', 'M_vol_atm'):
        row = {'M_atm': 1.0e20, 'M_planet': 6.0e24, 'M_vol_atm': 1.0e20, 'M_vaps': 0.0}
        row[key] = float('inf')
        with pytest.raises(RuntimeError, match=key):
            assert_mass_conservation(row)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_assert_mass_conservation_still_passes_a_finite_row():
    """Finite rows are unaffected, including the pre-IC row of zeros.

    A guard that refused ordinary rows would stop every run, so the healthy
    paths are pinned alongside the rejection above.
    """
    from proteus.utils.coupler import assert_mass_conservation

    # Ordinary row: a thin atmosphere on an Earth-mass planet.
    assert (
        assert_mass_conservation(
            {'M_atm': 5.0e18, 'M_planet': 5.97e24, 'M_vol_atm': 0.0, 'M_vaps': 0.0}
        )
        is None
    )
    # Pre-IC row, before the structure solve has written a planet mass.
    assert assert_mass_conservation({'M_atm': 0.0, 'M_planet': 0.0, 'M_vol_atm': 0.0}) is None
    # Discrimination: a genuine breach on finite values must still raise, so
    # the two passes above reflect healthy rows and not a disabled check.
    with pytest.raises(RuntimeError, match='exceeds M_planet'):
        assert_mass_conservation(
            {'M_atm': 9.0e24, 'M_planet': 5.97e24, 'M_vol_atm': 0.0, 'M_vaps': 0.0}
        )


@pytest.mark.unit
def test_select_resumable_snapshot_rejects_a_mismatched_spider_json(tmp_path):
    """A SPIDER row whose JSON records another step's time is not resumed from.

    SPIDER keeps the whole-year ``'%.0f.json'`` name because the SPIDER binary
    writes it, so two steps inside one year name the same file and the later
    one overwrites the earlier. The recorded ``time_years`` is the only thing
    that tells the two apart, so it is SPIDER's sole guard against resuming a
    row from a colliding run's state. A ``70.json`` that records 70.4 must not
    satisfy the 70.2 row.

    Verifies:
    - The 70.2 row is rejected and resume falls back to an earlier complete
      row, driven by the recorded time rather than the filename.
    - The same directory with the JSON recording 70.2 resumes at that row, so
      the rejection is the recorded time doing its work.
    """
    data = tmp_path / 'data'
    data.mkdir()
    for t in (10, 20):
        _write_timed_json(str(data / f'{t:.0f}.json'), float(t))
    # Named for the 70.2 row, holding the state a colliding step wrote at 70.4.
    _write_timed_json(str(data / '70.json'), 70.4)

    out, dropped = select_resumable_snapshot(
        str(tmp_path), _hf_times([10, 20, 70.2]), require_atm=False, interior_module='spider'
    )
    assert dropped == [70]
    assert out.iloc[-1]['Time'] == pytest.approx(20.0), (
        f'resumed at {out.iloc[-1]["Time"]} from a JSON recording 70.4, so SPIDER '
        'would continue from a colliding step the helpfile has no row for'
    )

    # Discrimination: the same row with its own recorded time is resumable.
    _write_timed_json(str(data / '70.json'), 70.2)
    kept, none_dropped = select_resumable_snapshot(
        str(tmp_path), _hf_times([10, 20, 70.2]), require_atm=False, interior_module='spider'
    )
    assert none_dropped == []
    assert kept.iloc[-1]['Time'] == pytest.approx(70.2)


@pytest.mark.unit
def test_snapshot_path_for_time_prefers_subyear_then_wholeyear(tmp_path):
    """The resolver probes the sub-year name first, then the whole-year name.

    Writers name a snapshot with the sub-year form ``'884p700' + suffix`` so two
    steps inside one year keep distinct files. A directory written before the
    sub-year name existed carries only the whole-year form ``'%.0f' + suffix``.
    The resolver has to answer to both, sub-year first, and report a consistent
    name when neither is present.

    Verifies:
    - A present sub-year file is returned even when the whole-year file for the
      same time also exists, so the distinct-file resolution is not lost.
    - With only the whole-year file present, that path is returned.
    - With neither present, the sub-year path is returned as the reported name.
    """
    from proteus.utils.helper import snapshot_path_for_time

    data = str(tmp_path)
    subyear = os.path.join(data, '30p200_atm.nc')
    wholeyear = os.path.join(data, '30_atm.nc')

    open(subyear, 'w').close()
    open(wholeyear, 'w').close()
    assert snapshot_path_for_time(data, 30.2, '_atm.nc') == subyear

    os.remove(subyear)
    assert snapshot_path_for_time(data, 30.2, '_atm.nc') == wholeyear

    os.remove(wholeyear)
    assert snapshot_path_for_time(data, 30.2, '_atm.nc') == subyear


@pytest.mark.unit
def test_select_resumable_snapshot_resolves_sub_year_rows_to_distinct_files(tmp_path):
    """Two steps inside one year keep separate snapshot files, and old names still resume.

    Physical scenario: a run takes more than one step inside a single year, so
    two helpfile rows sit less than a year apart. The whole-year filename keys
    both on the same year, so under it the second step overwrites the first and
    a resume that has to drop the second finds the first step's file already
    replaced. The sub-year name gives each row its own file, so the earlier row
    stays intact and resumable when the later one is dropped.

    Verifies:
    - The two sub-year rows resolve to distinct files, so dropping the later
      row (its atmosphere half truncated) resumes the earlier row from its own
      interior half, which still records the earlier row's own time.
    - A directory written under the whole-year name alone, before the sub-year
      name existed, still resumes: the probe answers to that name and the time
      recorded inside the file confirms the row.
    """
    # Two rows 0.2 yr apart: '30.200' and '30.400', not the shared '30'.
    data = tmp_path / 'data'
    data.mkdir()
    _write_timed_nc(str(data / '30p200_int.nc'), 30.2)
    _write_timed_nc(str(data / '30p200_atm.nc'), 30.2)
    _write_timed_nc(str(data / '30p400_int.nc'), 30.4)
    _write_corrupt_nc(str(data / '30p400_atm.nc'))  # later row's atmosphere truncated

    out, dropped = select_resumable_snapshot(
        str(tmp_path),
        _hf_times([30.2, 30.4]),
        require_atm=True,
        interior_module='aragog',
    )

    assert dropped == [30]
    assert out.iloc[-1]['Time'] == pytest.approx(30.2)
    # The earlier row's own interior half is intact and still its own: the
    # later step never wrote over it because the names are distinct.
    assert (data / '30p200_int.nc').is_file()
    assert _snapshot_time(str(data / '30p200_int.nc')) == pytest.approx(30.2, rel=1e-12)

    # Discrimination: a directory carrying only the whole-year name still
    # resumes, so runs written before the sub-year name are not stranded.
    legacy = tmp_path / 'legacy'
    (legacy / 'data').mkdir(parents=True)
    _write_timed_nc(str(legacy / 'data' / '30_int.nc'), 30.2)
    _write_timed_nc(str(legacy / 'data' / '30_atm.nc'), 30.2)

    kept, none_dropped = select_resumable_snapshot(
        str(legacy),
        _hf_times([30.2]),
        require_atm=True,
        interior_module='aragog',
    )
    assert none_dropped == []
    assert kept.iloc[-1]['Time'] == pytest.approx(30.2)


CORE_COLUMNS = (
    'core_r_icb',
    'core_C_eff',
    'core_dynamo_margin',
    'core_B_rms',
    'core_regime',
    'core_strat_depth',
    'core_T_top',
    'step_dE_impact_core_J',
    'step_dE_impact_core_refit_J',
    'step_dE_struct_core_J',
    'step_dE_core_J',
    'E_core_residual_J',
    'E_core_residual_frac',
)


@pytest.mark.unit
def test_core_module_columns_registered_and_zero_seeded():
    """The core_module columns are registered once and start at 0.0 like every other
    column; they are written only with core_bc = core_module."""
    from proteus.utils.coupler import GetHelpfileKeys, ZeroHelpfileRow

    keys = GetHelpfileKeys()
    assert [keys.count(col) for col in CORE_COLUMNS] == [1] * len(CORE_COLUMNS)
    row = ZeroHelpfileRow()
    assert [row[col] for col in CORE_COLUMNS] == [0.0] * len(CORE_COLUMNS)


@pytest.mark.unit
def test_helpfile_without_core_evolution_diagnostic_columns_resumes():
    """A helpfile written before the core diagnostic columns resumes with them filled
    with zeros, as for every other diagnostic column."""
    core_cols = list(CORE_COLUMNS[:6])
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_drifted_helpfile(tmpdir, core_cols + ['T_cmb_node'], n_rows=3)
        raw = pd.read_csv(os.path.join(tmpdir, 'runtime_helpfile.csv'), sep=r'\s+')
        assert [col in raw.columns for col in core_cols] == [False] * 6

        hf = ReadHelpfileFromCSV(tmpdir)
        assert len(hf) == 3
        assert (hf[core_cols + ['T_cmb_node']] == 0.0).all().all()


@pytest.mark.unit
def test_snapshot_belongs_to_rejects_non_numeric_time_years(tmp_path):
    """A snapshot recording a non-numeric time is rejected by _snapshot_belongs_to.

    When time_years is present but non-numeric (string, list, or non-finite),
    _snapshot_time returns NaN and _snapshot_belongs_to rejects the file rather
    than treating it as an unversioned legacy file.
    """
    stringy_bad = tmp_path / 'bad_str.json'
    stringy_bad.write_text(json.dumps({'time_years': 'non_numeric_garbage'}))

    list_bad = tmp_path / 'bad_list.json'
    list_bad.write_text(json.dumps({'time_years': [100.0, 200.0]}))

    nan_bad = tmp_path / 'bad_nan.json'
    nan_bad.write_text(json.dumps({'time_years': 'nan'}))

    assert _snapshot_belongs_to(str(stringy_bad), 100.0) is False
    assert _snapshot_belongs_to(str(list_bad), 100.0) is False
    assert _snapshot_belongs_to(str(nan_bad), 100.0) is False


@pytest.mark.unit
def test_snapshot_time_rejects_empty_nc_and_non_dict_json(tmp_path):
    """An empty netCDF time variable or non-dict JSON returns NaN and is rejected."""
    from netCDF4 import Dataset

    # 1. Empty netCDF time variable
    nc_empty = tmp_path / 'empty_time.nc'
    with Dataset(str(nc_empty), 'w') as ds:
        ds.createDimension('time', 0)
        ds.createVariable('time', 'f8', ('time',))

    time_empty = _snapshot_time(str(nc_empty))
    assert time_empty is not None and math.isnan(time_empty)
    assert _snapshot_belongs_to(str(nc_empty), 100.0) is False

    # 2. JSON top level that is not a dict
    json_list = tmp_path / 'not_a_dict.json'
    json_list.write_text(json.dumps([1, 2, 3]))

    time_json = _snapshot_time(str(json_list))
    assert time_json is not None and math.isnan(time_json)
    assert _snapshot_belongs_to(str(json_list), 100.0) is False


@pytest.mark.unit
def test_core_columns_of_a_run_without_the_core_module_stay_zero(tmp_path, caplog):
    """Without the core module the core columns stay 0.0 through ExtendHelpfile, the CSV
    and the reader, with no NaN warning; a NaN elsewhere is still set to zero with one."""
    row = ZeroHelpfileRow()
    row['Time'] = 1.0
    row['T_magma'] = np.nan
    row['step_dE_F_cmb_J'] = 4.0e28
    with caplog.at_level('WARNING', logger='fwl.proteus.utils.coupler'):
        hf = ExtendHelpfile(pd.DataFrame(columns=GetHelpfileKeys()), row)
    warned = [r.getMessage() for r in caplog.records if 'is NaN' in r.getMessage()]
    assert warned == ['hf_row[T_magma] is NaN at t=1.00e+00 years; setting to zero.']
    WriteHelpfileToCSV(str(tmp_path), hf)
    back = ReadHelpfileFromCSV(str(tmp_path))
    assert [back[col].iloc[0] for col in CORE_COLUMNS] == [0.0] * len(CORE_COLUMNS)


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('booked', [True, False], ids=['booked', 'booking_removed'])
@pytest.mark.parametrize(
    'column',
    ['step_dE_impact_core_J', 'step_dE_impact_core_refit_J', 'step_dE_struct_core_J'],
)
def test_core_ledger_closes_across_a_booked_jump_and_shows_a_missing_booking(booked, column):
    """Row 2 carries a solve that cooled the core by 1e29 J into the mantle and a
    3e29 J jump of the core heat content between calls, which cancels the core's
    cumulative cooling. With the jump booked in the column of its cause (the lift or the
    refit of an impact, or a structure update) the residual stays at the prior row's
    value, without it it grows by exactly the jump; the fraction is normalised by the
    summed CMB and booked magnitudes, so it stays bounded where the summed core heat
    change is zero."""
    from proteus.utils.coupler import _populate_core_residual

    hf = pd.DataFrame(
        [
            {
                'core_C_eff': 1.6e27,
                'step_dE_core_J': -2.0e29,
                'step_dE_F_cmb_J': 2.0e29,
                'E_core_residual_J': 3.0e24,
            }
        ]
    )
    row = {
        'core_C_eff': 1.6e27,
        'step_dE_core_J': -1.0e29 + 3.0e29,
        'step_dE_F_cmb_J': 1.0e29,
        column: 3.0e29 if booked else 0.0,
    }
    _populate_core_residual(hf, row)
    expected = 3.0e24 + (0.0 if booked else 3.0e29)
    scale = 3.0e29 + (3.0e29 if booked else 0.0)
    assert row['E_core_residual_J'] == pytest.approx(expected, rel=1e-9)
    assert row['E_core_residual_frac'] == pytest.approx(expected / scale, rel=1e-9)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_a_core_row_through_the_helpfile_extension_gets_its_ledger_columns():
    """A core_module row that is appended to the helpfile gets the core ledger: the first
    row cools the core by 2e29 J against 1.99e29 J of CMB heat, so its residual is -1e27 J
    on a scale of 1.99e29 J; the second row books a structure term of 3e29 J and closes to
    +2e26 J, which adds to the first residual on the summed scale of both rows."""
    row = ZeroHelpfileRow()
    row.update(Time=0.0)
    hf = CreateHelpfileFromDict(row)
    first = ZeroHelpfileRow()
    first.update(Time=100.0, core_C_eff=1.6e27, step_dE_core_J=-2.0e29, step_dE_F_cmb_J=1.99e29)
    hf = ExtendHelpfile(hf, first)
    assert hf['E_core_residual_J'].iloc[-1] == pytest.approx(-1.0e27, rel=1e-9)
    assert hf['E_core_residual_frac'].iloc[-1] == pytest.approx(-1.0e27 / 1.99e29, rel=1e-9)

    second = ZeroHelpfileRow()
    second.update(
        Time=200.0,
        core_C_eff=1.6e27,
        step_dE_core_J=2.0e29,
        step_dE_F_cmb_J=1.002e29,
        step_dE_struct_core_J=3.0e29,
    )
    hf = ExtendHelpfile(hf, second)
    assert hf['E_core_residual_J'].iloc[-1] == pytest.approx(-0.8e27, rel=1e-9)
    scale = 1.99e29 + 1.002e29 + 3.0e29
    assert hf['E_core_residual_frac'].iloc[-1] == pytest.approx(-0.8e27 / scale, rel=1e-9)


@pytest.mark.unit
def test_core_ledger_scale_sums_the_history_of_core_rows_only():
    """The fraction's scale adds |step_dE_F_cmb_J| and the magnitudes of the 3 booked
    terms of every earlier core row (a lift of 2e29 J, a refit of 5e28 J and a structure
    update that took 1e29 J out), and leaves out rows without the core budget
    (core_C_eff 0), whose CMB flux is not core heat."""
    from proteus.utils.coupler import _populate_core_residual

    hf = pd.DataFrame(
        {
            'core_C_eff': [0.0, 1.6e27, 1.6e27],
            'step_dE_core_J': [0.0, -1.0e29, 1.6e29],
            'step_dE_F_cmb_J': [9.0e30, 1.0e29, 4.0e28],
            'step_dE_impact_core_J': [0.0, 0.0, 2.0e29],
            'step_dE_impact_core_refit_J': [0.0, 5.0e28, 0.0],
            'step_dE_struct_core_J': [7.0e30, -1.0e29, 0.0],
            'E_core_residual_J': [0.0, 0.0, 2.0e24],
        }
    )
    row = {
        'core_C_eff': 1.6e27,
        'step_dE_core_J': -5.0e28,
        'step_dE_F_cmb_J': 5.0e28,
        'step_dE_impact_core_J': 0.0,
    }
    _populate_core_residual(hf, row)
    assert row['E_core_residual_J'] == pytest.approx(2.0e24, rel=1e-9)
    assert row['E_core_residual_frac'] == pytest.approx(2.0e24 / 5.4e29, rel=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('bad', 'value'),
    [
        ('core_C_eff', np.nan),
        ('step_dE_F_cmb_J', np.nan),
        ('step_dE_F_cmb_J', np.inf),
        ('previous', np.nan),
        ('earlier_row', np.inf),
    ],
)
def test_a_non_finite_core_ledger_input_never_resets_the_ledger(bad, value, caplog):
    """A NaN capacity still marks a core row, a NaN or infinite term carries the previous
    residual with a warning instead of feeding the NaN-to-zero fill, a NaN previous residual
    (an older helpfile) starts from 0, and an infinite term of an earlier row stays out of
    the scale; in no case is the cumulative 2e24 J residual or its scale erased."""
    from proteus.utils.coupler import _populate_core_residual

    hf = pd.DataFrame(
        {
            'core_C_eff': [1.6e27, 1.6e27],
            'step_dE_F_cmb_J': [value if bad == 'earlier_row' else 0.0, 1.0e29],
            'step_dE_impact_core_J': [0.0, 0.0],
            'E_core_residual_J': [0.0, value if bad == 'previous' else 2.0e24],
        }
    )
    row = {
        'Time': 300.0,
        'core_C_eff': value if bad == 'core_C_eff' else 1.6e27,
        'step_dE_core_J': -5.0e28 + 1.0e24,
        'step_dE_F_cmb_J': value if bad == 'step_dE_F_cmb_J' else 5.0e28,
        'step_dE_impact_core_J': 0.0,
    }
    with caplog.at_level('WARNING', logger='fwl.proteus.utils.coupler'):
        _populate_core_residual(hf, row)
    expected = {'step_dE_F_cmb_J': 2.0e24, 'previous': 1.0e24}.get(bad, 3.0e24)
    assert row['E_core_residual_J'] == pytest.approx(expected, rel=1e-6)
    # The scale keeps the CMB heat of the earlier rows; a bad term of this row adds nothing.
    scale = 1.0e29 + (0.0 if bad == 'step_dE_F_cmb_J' else 5.0e28)
    assert row['E_core_residual_frac'] == pytest.approx(expected / scale, rel=1e-6)
    assert ('residual carried' in caplog.text) == (bad == 'step_dE_F_cmb_J')


@pytest.mark.unit
def test_core_ledger_is_zero_without_the_core_module():
    """Without the core module (core_C_eff 0) the ledger stays 0 even where the CMB carries
    heat into an energy_balance reservoir, which is not the core budget's heat."""
    from proteus.utils.coupler import _populate_core_residual

    hf = pd.DataFrame(
        {'core_C_eff': [0.0], 'step_dE_F_cmb_J': [2.0e29], 'E_core_residual_J': [0.0]}
    )
    row = {'core_C_eff': 0.0, 'step_dE_core_J': 0.0, 'step_dE_F_cmb_J': 1.0e29}
    _populate_core_residual(hf, row)
    assert row['E_core_residual_J'] == 0.0
    assert row['E_core_residual_frac'] == 0.0


@pytest.fixture
def fwl_io_current(monkeypatch):
    """Keep the fwl-io floor check out of a module-version test that is not about it."""
    monkeypatch.setattr('proteus.utils.coupler.fwl_io_problem', lambda: None)


@pytest.fixture
def vulcan_with_networks(tmp_path_factory, monkeypatch):
    """A VULCAN whose thermo folder holds the network file, for a start check not about it."""
    thermo = tmp_path_factory.mktemp('thermo')
    (thermo / 'CHO_photo_network.txt').touch()
    paths = types.SimpleNamespace(THERMO_DIR=str(thermo))
    monkeypatch.setitem(sys.modules, 'vulcan', types.SimpleNamespace(paths=paths))
    monkeypatch.setitem(sys.modules, 'vulcan.paths', paths)


_MISSING = object()


def _fwl_io_installed(installed):
    """Patch the installed fwl-io version; ``_MISSING`` means the package is absent."""
    from importlib.metadata import PackageNotFoundError

    def fake(name):
        if name != 'fwl-io':
            raise AssertionError(f'unexpected package {name}')
        if installed is _MISSING:
            raise PackageNotFoundError(name)
        if isinstance(installed, Exception):
            raise installed
        return installed

    return patch('importlib.metadata.version', side_effect=fake)


_BELOW = {
    'older-release': '26.10.7.1',
    'floor-rc': '{floor}rc1',
    'floor-dev': '{floor}.dev3',
    'dev-build': '0.0.0.dev0',
    # Serves the Monteux+600 record with the exchanged file names.
    'exchanged-monteux-curves': '26.12.19',
}
_AT_OR_ABOVE = {
    'floor': '{floor}',
    'floor-patch': '{floor}.1',
    'floor-post': '{floor}.post1',
    'floor-post-dev': '{floor}.post1.dev8',
    'floor-local': '{floor}+local',
    'later': '99.1.1',
}


def _versions(table):
    """The versions of ``table`` with FWL_IO_FLOOR filled in, as pytest params with ids."""
    from proteus.data import FWL_IO_FLOOR

    return [pytest.param(v.format(floor=FWL_IO_FLOOR), id=k) for k, v in table.items()]


@pytest.mark.parametrize('installed', _versions(_BELOW))
def test_fwl_io_problem_names_the_upgrade_below_the_floor(installed):
    """An fwl-io below FWL_IO_FLOOR gives a problem that names both versions and the upgrade command."""
    from proteus.data import FWL_IO_FLOOR
    from proteus.doctor import FAIL, CheckResult
    from proteus.utils.coupler import fwl_io_problem

    seen = []

    def doctor(name, spec):
        seen.append((name, str(spec)))
        return CheckResult(
            name=name, category='versions', status=FAIL, message='', fix_cmd='FIX'
        )

    with _fwl_io_installed(installed), patch('proteus.doctor.check_python_package', doctor):
        problem = fwl_io_problem()
    assert (
        problem
        == f'fwl-io {installed} is below the version PROTEUS needs ({FWL_IO_FLOOR}). Fix: FIX'
    )
    assert seen == [('fwl-io', f'fwl-io>={FWL_IO_FLOOR}')]


def test_fwl_io_problem_falls_back_to_pip_when_the_doctor_fails(caplog):
    """If the doctor cannot build its fix, the message names the pip upgrade and a warning
    names the doctor's error."""
    from proteus.data import FWL_IO_FLOOR
    from proteus.utils.coupler import fwl_io_problem

    def doctor(name, spec):
        raise RuntimeError('no metadata')

    with (
        caplog.at_level(logging.DEBUG, logger='fwl'),
        _fwl_io_installed('26.10.7.1'),
        patch('proteus.doctor.check_python_package', doctor),
    ):
        problem = fwl_io_problem()
    assert problem.endswith(f'Fix: pip install -U "fwl-io>={FWL_IO_FLOOR}"')
    assert '26.10.7.1' in problem
    levels = [r.levelno for r in caplog.records if 'no metadata' in r.getMessage()]
    assert levels == [logging.WARNING]


def test_fwl_io_problem_names_pip_when_the_doctor_gives_no_fix():
    """A doctor result without a fix command leaves the pip upgrade, never 'Fix: None'."""
    from proteus.data import FWL_IO_FLOOR
    from proteus.doctor import PASS, CheckResult
    from proteus.utils.coupler import fwl_io_problem

    result = CheckResult(
        name='fwl-io', category='versions', status=PASS, message='', fix_cmd=None
    )
    with (
        _fwl_io_installed('26.10.7.1'),
        patch('proteus.doctor.check_python_package', return_value=result),
    ):
        problem = fwl_io_problem()
    assert problem.endswith(f'Fix: pip install -U "fwl-io>={FWL_IO_FLOOR}"')
    assert 'None' not in problem


@pytest.mark.parametrize('installed', _versions(_AT_OR_ABOVE))
def test_fwl_io_problem_is_none_at_or_above_the_floor(installed):
    """An fwl-io at or above FWL_IO_FLOOR passes; the floor itself is the limit input."""
    from proteus.utils.coupler import fwl_io_problem

    with _fwl_io_installed(installed) as fake:
        problem = fwl_io_problem()
    assert problem is None
    assert fake.call_count == 1


def test_fwl_io_problem_reports_a_missing_package():
    """Without fwl-io installed, the problem says so and names the install command."""
    from proteus.data import FWL_IO_FLOOR
    from proteus.utils.coupler import fwl_io_problem

    with _fwl_io_installed(_MISSING):
        problem = fwl_io_problem()
    assert problem == f'fwl-io is not installed. Fix: pip install "fwl-io>={FWL_IO_FLOOR}"'
    assert 'git pull' not in problem


@pytest.mark.parametrize(
    'installed',
    ['unknown', '', 'twenty-six', None, KeyError('Version')],
    ids=['word', 'empty', 'spelled', 'none', 'no-field'],
)
def test_fwl_io_problem_warns_on_an_unparsable_version(installed, caplog):
    """A version that does not parse, or a dist-info without one, only warns, and the
    warning names the version found and the floor."""
    from proteus.data import FWL_IO_FLOOR
    from proteus.utils.coupler import fwl_io_problem

    with caplog.at_level(logging.WARNING, logger='fwl'), _fwl_io_installed(installed):
        problem = fwl_io_problem()
    assert problem is None
    found = [r for r in caplog.records if 'cannot parse the installed' in r.getMessage()]
    assert [r.levelno for r in found] == [logging.WARNING]
    shown = None if isinstance(installed, Exception) else installed
    assert f'version {shown!r};' in found[0].getMessage()
    assert f'fwl-io>={FWL_IO_FLOOR}' in found[0].getMessage()


@pytest.mark.parametrize(
    'installed, line, fix',
    [
        ('26.10.7.1', 'is below the version PROTEUS needs', 'Fix: FIX'),
        (_MISSING, 'fwl-io is not installed', 'Fix: pip install "fwl-io>='),
    ],
    ids=['old', 'missing'],
)
def test_validate_module_versions_stops_on_an_old_or_missing_fwl_io(
    tmp_path, caplog, installed, line, fix
):
    """At start an old or missing fwl-io stops with status 20 and one ERROR line with the fix."""
    from proteus.doctor import FAIL, CheckResult
    from proteus.utils.coupler import validate_module_versions

    config = _all_dummy_modules_config()
    config.interior_energetics.module = 'dummy'
    doctor = CheckResult(
        name='fwl-io', category='versions', status=FAIL, message='', fix_cmd='FIX'
    )
    with (
        _fwl_io_installed(installed),
        patch('proteus.doctor.check_python_package', return_value=doctor),
        patch('proteus.utils.coupler.UpdateStatusfile') as mock_update,
        caplog.at_level(logging.WARNING, logger='fwl'),
    ):
        with pytest.raises(EnvironmentError, match='Out-of-date modules'):
            validate_module_versions({'rad': str(tmp_path)}, config)
    mock_update.assert_called_once_with({'rad': str(tmp_path)}, 20)
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and line in errors[0] and fix in errors[0]


def test_validate_module_versions_goes_on_with_an_unparsable_fwl_io(tmp_path, caplog):
    """An fwl-io version that does not parse warns once and the start goes on."""
    from proteus.utils.coupler import validate_module_versions

    config = _all_dummy_modules_config()
    config.interior_energetics.module = 'dummy'
    with (
        _fwl_io_installed('unknown'),
        patch('proteus.utils.coupler.UpdateStatusfile') as mock_update,
        caplog.at_level(logging.WARNING, logger='fwl'),
    ):
        assert validate_module_versions({'rad': str(tmp_path)}, config) is None
    assert mock_update.call_count == 0
    levels = [
        r.levelno for r in caplog.records if 'cannot parse the installed' in r.getMessage()
    ]
    assert levels == [logging.WARNING]


def _real_atmos_chem(module, mode):
    """The atmos_chem section of input/all_options.toml, read by the checked reader."""
    from pathlib import Path

    from proteus.config import read_config_object

    config = read_config_object(Path(__file__).parents[2] / 'input' / 'all_options.toml')
    config.atmos_chem.module = module
    config.atmos_chem.mode = mode
    return config.atmos_chem


@pytest.mark.unit
@pytest.mark.parametrize('mode', [None, 'offline'])
def test_vulcan_problem_reads_a_real_config_in_every_mode(mode):
    """vulcan_problem reads a real AtmosChem and names the fix of a VULCAN below its floor in
    every mode, because proteus offchem runs VULCAN whatever the mode is."""
    from packaging.requirements import Requirement

    from proteus.utils.coupler import vulcan_problem

    config = MagicMock()
    config.atmos_chem = _real_atmos_chem('vulcan', mode)
    with (
        patch(
            'proteus.doctor._dependency_specs',
            return_value={'fwl-vulcan': Requirement('fwl-vulcan>=26.10.14')},
        ),
        patch('proteus.doctor.importlib.metadata.version', return_value='26.4.22'),
        patch('proteus.doctor._editable_checkout_path', return_value=None),
    ):
        problem = vulcan_problem(config)
    assert problem is not None and 'fwl-vulcan>=26.10.14' in problem


@pytest.mark.unit
@pytest.mark.parametrize('has_network', [False, True])
@pytest.mark.usefixtures('vulcan_with_networks')
def test_vulcan_problem_names_the_clone_install_without_network_files(has_network):
    """A VULCAN at its floor but without its thermo data (the PyPI wheel) fails the start
    check with the network path and tools/get_vulcan.sh; with the data it passes."""
    from proteus.doctor import PASS
    from proteus.utils.coupler import vulcan_problem

    network = os.path.join(sys.modules['vulcan.paths'].THERMO_DIR, 'CHO_photo_network.txt')
    if not has_network:
        os.remove(network)
    config = MagicMock()
    config.atmos_chem = _real_atmos_chem('vulcan', 'offline')
    with patch(
        'proteus.doctor.check_python_package',
        return_value=types.SimpleNamespace(status=PASS),
    ):
        problem = vulcan_problem(config)
    if has_network:
        assert problem is None
    else:
        assert problem is not None, 'a VULCAN without network files passed the start check'
        assert network in problem and 'bash tools/get_vulcan.sh' in problem


@pytest.mark.unit
def test_online_chemistry_is_still_refused():
    """The start check covers only mode 'offline'; once 'online' is valid it must check that too."""
    import attrs

    with pytest.raises(ValueError, match='not yet implemented'):
        attrs.evolve(_real_atmos_chem('vulcan', 'offline'), mode='online')


@pytest.mark.unit
@pytest.mark.usefixtures('fwl_io_current', 'vulcan_with_networks')
@pytest.mark.parametrize(
    ('module', 'mode', 'checked'),
    [('vulcan', None, 0), ('vulcan', 'offline', 1), (None, None, 0)],
)
def test_the_start_checks_vulcan_only_when_the_run_calls_it(tmp_path, module, mode, checked):
    """With a real AtmosChem, proteus start checks VULCAN only when mode = 'offline' runs it."""
    from proteus.utils.coupler import validate_module_versions

    config = _all_dummy_modules_config()
    config.interior_energetics.module = 'dummy'
    config.atmos_chem = _real_atmos_chem(module, mode)
    with (
        patch('proteus.doctor.check_python_package') as mock_check,
        patch('proteus.utils.coupler.UpdateStatusfile'),
    ):
        mock_check.return_value.status = 'pass'
        validate_module_versions({'rad': str(tmp_path)}, config)
    assert mock_check.call_count == checked


@pytest.mark.physics_invariant
def test_element_closure_counts_the_sealed_reservoir_and_not_the_core():
    """The per-element closure is total == atm + liquid + solid + condensed +
    sealed. A row with the melt inventory sealed passes, the same row without
    its sealed column fails, and a core column does not enter either side."""
    from proteus.utils.coupler import assert_mass_conservation

    row = {'M_atm': 1e20, 'M_planet': 6e24, 'M_vol_atm': 1e20, 'H2O_kg_atm': 1e20}
    row.update({'H_kg_total': 4e19, 'H_kg_atm': 1e19, 'H_kg_sealed': 3e19, 'H_kg_core': 7e19})
    assert assert_mass_conservation(row, check_element_closure=True) is None
    with pytest.raises(RuntimeError, match='sealed=0.000e\\+00'):
        assert_mass_conservation(dict(row, H_kg_sealed=0.0), check_element_closure=True)
    with pytest.raises(RuntimeError, match='closure failed for H'):
        assert_mass_conservation(dict(row, H_kg_sealed=3.1e19), check_element_closure=True)


def test_lid_seal_columns_read_as_zero_on_resume_of_an_older_run(tmp_path):
    """A helpfile written before the seal columns existed resumes open, with
    nothing sealed: every seal column reads as zero, and the core columns keep
    their values."""
    from proteus.utils.coupler import GetHelpfileLidSealKeys

    seal = GetHelpfileLidSealKeys()
    assert {'seal_active', 'H2O_kg_sealed', 'H_kg_leak_volc', 'Xe_kg_leak_tau'} <= set(seal)
    assert set(seal) <= set(GetHelpfileKeys())
    for core in ('H2O_kg_liquid', 'H_kg_total', 'lid_weight'):
        assert core not in seal
    _write_drifted_helpfile(str(tmp_path), seal, n_rows=3)
    hf = ReadHelpfileFromCSV(str(tmp_path))
    assert len(hf) == 3
    for key in seal:
        assert (hf[key] == 0.0).all(), key
    assert hf['H2O_kg_solid'].iloc[-1] > 0.0


# --- snapshot files after the kept row (a crash after the last helpfile row) ---


def _snapshot_dir(tmp_path, row_times):
    """Data dir with a complete Aragog/AGNI snapshot pair for each helpfile row."""
    data = tmp_path / 'data'
    data.mkdir(exist_ok=True)
    for t in row_times:
        _write_valid_nc(str(data / f'{t}_int.nc'))
        _write_valid_nc(str(data / f'{t}_atm.nc'))
    return data


@pytest.mark.parametrize('ledger', ['n_impacts_applied', 'M_accreted_rock'])
def test_aragog_skips_impact_snapshot(tmp_path, caplog, ledger):
    """Walk past a torn pair and two impacts to the last complete pre-impact pair."""
    data = _snapshot_dir(tmp_path, (10, 20, '30p125', 40))
    _write_corrupt_nc(str(data / '50_atm.nc'))
    _write_valid_nc(str(data / '50_int.nc'))
    history = _hf_times([10, 20, 30.125, 40, 50])
    history[['n_impacts_applied', 'M_accreted_rock']] = 0
    history[ledger] = [1, 1, 2, 4, 4]

    with caplog.at_level(logging.WARNING, logger='fwl'):
        kept, dropped = select_resumable_snapshot(str(tmp_path), history)
    assert kept['Time'].tolist() == [10, 20]
    assert dropped == [30, 40, 50]
    assert (data / '20_int.nc').is_file()
    assert not (data / '30p125_int.nc').exists()
    assert not (data / '40_atm.nc').exists()
    assert [m for m in caplog.messages if 'replay' in m] == [
        'Resume from 20.0 yr to replay impacts at 30.125, 40.0 yr.'
    ]


@pytest.mark.parametrize('bad', [math.nan, math.inf])
@pytest.mark.parametrize('ledger', ['n_impacts_applied', 'M_accreted_rock'])
@pytest.mark.parametrize('torn', [True, False])
def test_aragog_ignores_unvisited_ledger_cells(tmp_path, torn, ledger, bad):
    """An older gap cannot affect the last complete pair or its predecessor."""
    data = _snapshot_dir(tmp_path, (40, 50))
    history = _hf_times([10, 20, 30, 40, 50])
    history[ledger] = [0, bad, 0, 0, 0] if torn else [bad, 0, 0, 0, 0]
    if torn:
        _write_corrupt_nc(str(data / '50_atm.nc'))

    kept, dropped = select_resumable_snapshot(str(tmp_path), history)
    assert kept['Time'].iloc[-1] == (40 if torn else 50)
    assert dropped == ([50] if torn else [])


def test_short_complete_history_keeps_last_pair(tmp_path):
    """The minimum for a trimmed history does not apply to an intact pair."""
    _snapshot_dir(tmp_path, (10,))
    history = _hf_times([10])
    kept, dropped = select_resumable_snapshot(str(tmp_path), history, min_rows=2)
    assert kept is history
    assert dropped == []


def test_aragog_keeps_archive_closed_without_impacts(tmp_path):
    """A missing final pair alone does not trigger extraction of an older pair."""
    data = _snapshot_dir(tmp_path, (20,))
    archive.create(str(data))
    _snapshot_dir(tmp_path, (10,))
    history = _hf_times([10, 20, 30])
    history['n_impacts_applied'] = 0

    kept, dropped = select_resumable_snapshot(str(tmp_path), history)

    assert kept['Time'].tolist() == [10]
    assert dropped == [20, 30]
    assert not (data / '20_int.nc').exists()
    assert not (data / '20_atm.nc').exists()


def test_aragog_skips_absent_archive_members(tmp_path):
    """A sparse archive needs one extraction for the earlier pair."""
    data = _snapshot_dir(tmp_path, (10,))
    archive.create(str(data))
    history = _hf_times([10, 20, 30, 40])
    history['n_impacts_applied'] = [0, 0, 0, 1]
    with (
        patch.object(archive, 'member_names', wraps=archive.member_names) as index,
        patch.object(archive, 'extract_names', wraps=archive.extract_names) as extract,
    ):
        kept, dropped = select_resumable_snapshot(str(tmp_path), history)
    assert index.call_count == 1
    assert kept['Time'].tolist() == [10]
    assert dropped == [20, 30, 40]
    assert extract.call_count == 1


def test_aragog_refuses_lone_impact_snapshot(tmp_path):
    """A refusal restores a torn later file and leaves the only interior intact."""
    data = _snapshot_dir(tmp_path, (20,))
    _write_corrupt_nc(str(data / '30_int.nc'))
    history = _hf_times([10, 20, 30])
    history['n_impacts_applied'] = [0, 1, 1]
    before = {p.name: p.read_bytes() for p in data.iterdir()}
    with pytest.raises(RuntimeError, match='20.*re-melt.*earlier'):
        select_resumable_snapshot(str(tmp_path), history, require_atm=False)
    assert {p.name: p.read_bytes() for p in data.iterdir()} == before


@pytest.mark.parametrize('module', ['dummy', 'boundary', 'spider'])
def test_other_interiors_keep_impact_row(tmp_path, module):
    """The Aragog re-melt check does not apply to scalar state or SPIDER JSON."""
    data = _snapshot_dir(tmp_path, ())
    if module == 'spider':
        _write_valid_json(str(data / '20.json'))
    history = _hf_times([10, 20])
    history['n_impacts_applied'] = [0, 1]
    kept, dropped = select_resumable_snapshot(
        str(tmp_path), history, require_atm=False, interior_module=module
    )
    assert kept is history
    assert dropped == []


def test_aragog_impact_snapshot_depends_on_new_rock(tmp_path):
    """An unchanged positive rock mass permits restart after an earlier impact."""
    pytest.importorskip('hypothesis')
    from hypothesis import given, settings
    from hypothesis import strategies as st

    @settings(max_examples=12, deadline=None, derandomize=True)
    @given(mass=st.floats(1e18, 1e24), landed=st.booleans())
    def check(mass, landed):
        """Keep the later row exactly when its mass matches the preceding one."""
        _snapshot_dir(tmp_path, (10, 20, 30))
        history = _hf_times([10, 20, 30])
        last = math.nextafter(mass, math.inf) if landed else mass
        history['M_accreted_rock'] = [0, mass, last]
        kept, dropped = select_resumable_snapshot(str(tmp_path), history, require_atm=False)
        assert kept['Time'].tolist() == ([10] if landed else [10, 20, 30])
        assert dropped == ([20, 30] if landed else [])

    check()


@pytest.mark.parametrize(
    ('snapshots', 'enabled', 'minimum', 'reason'),
    [
        ((10, 20, 30), False, 2, 'Enable accretion'),
        ((10, 20), False, 2, 'Enable accretion'),
        ((10, 20, 30), True, 3, 'earlier.*3 rows'),
    ],
)
def test_aragog_impact_snapshot_requires_replay(tmp_path, snapshots, enabled, minimum, reason):
    """Keep all available pairs if the history is too short or accretion is off."""
    data = _snapshot_dir(tmp_path, snapshots)
    history = _hf_times([10, 20, 30])
    history['n_impacts_applied'] = [0, 0, 1]
    with pytest.raises(RuntimeError, match=reason):
        select_resumable_snapshot(
            str(tmp_path), history, min_rows=minimum, replay_impacts=enabled
        )
    for time in snapshots:
        assert (data / f'{time}_int.nc').is_file()
        assert (data / f'{time}_atm.nc').is_file()

    kept, dropped = select_resumable_snapshot(str(tmp_path), history, min_rows=2)
    assert kept['Time'].tolist() == [10, 20]
    assert dropped == [30]


def test_aragog_impact_snapshot_beyond_archive_window(tmp_path, caplog):
    """Replay consecutive impacts from the first pair outside the extracted times."""
    times = list(range(1, archive.RESUME_SNAPSHOT_TIMES + 2))
    data = _snapshot_dir(tmp_path, times)
    history = _hf_times(times)
    history['n_impacts_applied'] = range(len(times))
    mesh = data / '1p000_zalmoxis.dat'
    mesh.write_text('structure at 1 yr')
    orbit = data / '1p000_orbit.nc'
    orbit.write_bytes(b'orbital response at 1 yr')
    archive.create(str(data))
    archive.extract_latest(str(data))
    assert not (data / '1_int.nc').exists()
    assert (data / '2_int.nc').is_file()

    assert not mesh.exists()
    assert not orbit.exists()
    caplog.clear()
    with caplog.at_level(logging.INFO, logger='fwl'):
        kept, dropped = select_resumable_snapshot(str(tmp_path), history)
    assert mesh.read_text() == 'structure at 1 yr'
    assert orbit.is_file()
    assert orbit.read_bytes() == b'orbital response at 1 yr'
    assert sum('archived files in' in m for m in caplog.messages) == 1
    assert kept['Time'].tolist() == [1]
    assert dropped == times[1:]
    assert (data / '1_int.nc').is_file()
    assert (data / '1_atm.nc').is_file()


@pytest.mark.parametrize(
    'values',
    [[0, math.nan, 1], [0, math.inf, 1], [0, -1, 1], [0, 0, math.inf], [0, -1, -1]],
    ids=['previous-nan', 'previous-inf', 'previous-negative', 'final-inf', 'both-negative'],
)
@pytest.mark.parametrize('ledger', ['n_impacts_applied', 'M_accreted_rock'])
def test_aragog_impact_snapshot_invalid_ledger(tmp_path, ledger, values):
    """Refuse an invalid count or rock mass before either snapshot file changes."""
    data = _snapshot_dir(tmp_path, (10, 20, 30))
    history = _hf_times([10, 20, 30])
    history[ledger] = values
    with pytest.raises(RuntimeError, match='Invalid impact ledger'):
        select_resumable_snapshot(str(tmp_path), history)
    assert (data / '30_int.nc').is_file()
    assert (data / '30_atm.nc').is_file()


def test_select_resumable_snapshot_quarantines_a_truncated_atm_after_the_last_row(tmp_path):
    """A write that failed one step after the last row leaves a truncated _atm.nc with no row; the
    resume repeats that step and would open it. The selector moves it aside with its bytes, keeps
    the complete interior file of that step and every row."""
    data = _snapshot_dir(tmp_path, (10, 20))
    _write_corrupt_nc(str(data / '30_atm.nc'))
    _write_valid_nc(str(data / '30_int.nc'))

    out, dropped = select_resumable_snapshot(str(tmp_path), _hf_times([10, 20]))

    assert dropped == []
    assert out['Time'].tolist() == [10.0, 20.0]
    assert not (data / '30_atm.nc').exists()
    assert (data / '30_atm.nc.incomplete').read_bytes() == b'not a valid netcdf file'
    assert _netcdf_readable(str(data / '30_int.nc'))
    assert _netcdf_readable(str(data / '20_atm.nc'))


@pytest.mark.parametrize(
    ('module', 'name'),
    [('aragog', '30p500_int.nc'), ('spider', '31.json')],
    ids=['aragog_netcdf', 'spider_json'],
)
def test_select_resumable_snapshot_quarantines_a_truncated_interior_after_the_last_row(
    tmp_path, module, name
):
    """An unreadable interior snapshot after the last row is moved aside for either writer, and a
    truncated file of the same name before the kept row stays where it is."""
    data = tmp_path / 'data'
    data.mkdir()
    for t in (10, 20):
        _write_valid_nc(str(data / f'{t}_atm.nc'))
        if module == 'spider':
            (data / f'{t}.json').write_text(json.dumps({'time_years': float(t)}))
        else:
            _write_valid_nc(str(data / f'{t}_int.nc'))
    (data / name).write_bytes(b'{"trunc')
    before = '15.json' if module == 'spider' else '15_int.nc'
    (data / before).write_bytes(b'{"trunc')

    out, dropped = select_resumable_snapshot(
        str(tmp_path), _hf_times([10, 20]), interior_module=module
    )

    assert (dropped, out['Time'].tolist()) == ([], [10.0, 20.0])
    assert not (data / name).exists()
    assert (data / f'{name}.incomplete').read_bytes() == b'{"trunc'
    assert (data / before).read_bytes() == b'{"trunc'


def test_select_resumable_snapshot_keeps_files_of_the_kept_row_and_readable_orphans(tmp_path):
    """The scan leaves the kept row's readable files, a readable file after the last row and a
    non-snapshot file alone, and moves the unreadable whole-year form of a kept-row name. The
    kept row 32253599.41785 yr names its files 32253599p418, which parse 1.5e-4 yr later."""
    t_row = 32253599.41785314
    data = tmp_path / 'data'
    data.mkdir()
    _write_valid_nc(str(data / '10_int.nc'))
    _write_valid_nc(str(data / '10_atm.nc'))
    _write_valid_nc(str(data / '32253599p418_int.nc'))
    _write_valid_nc(str(data / '32253599p418_atm.nc'))
    _write_corrupt_nc(str(data / '32253599_atm.nc'))
    _write_valid_nc(str(data / '32257599p418_int.nc'))
    (data / 'notes_atm.nc').write_bytes(b'x')

    out, dropped = select_resumable_snapshot(str(tmp_path), _hf_times([10, t_row]))

    assert dropped == []
    assert out['Time'].tolist() == [10.0, t_row]
    assert sorted(p.name for p in data.iterdir()) == [
        '10_atm.nc',
        '10_int.nc',
        '32253599_atm.nc.incomplete',
        '32253599p418_atm.nc',
        '32253599p418_int.nc',
        '32257599p418_int.nc',
        'notes_atm.nc',
    ]


def test_select_resumable_snapshot_quarantines_orphans_after_a_dropped_row(tmp_path):
    """When the last row is dropped (truncated atmosphere), its readable half is deleted, its
    truncated half and an unreadable file further on are moved aside, measured from the row
    that is kept."""
    data = _snapshot_dir(tmp_path, (10, 20))
    _write_valid_nc(str(data / '30_int.nc'))
    _write_corrupt_nc(str(data / '30_atm.nc'))
    _write_corrupt_nc(str(data / '35_atm.nc'))

    out, dropped = select_resumable_snapshot(str(tmp_path), _hf_times([10, 20, 30]))

    assert dropped == [30]
    assert out['Time'].tolist() == [10.0, 20.0]
    assert not (data / '30_atm.nc').exists() and not (data / '30_int.nc').exists()
    assert (data / '30_atm.nc.incomplete').read_bytes() == b'not a valid netcdf file'
    assert not (data / '30_int.nc.incomplete').exists()
    assert (data / '35_atm.nc.incomplete').read_bytes() == b'not a valid netcdf file'


def test_resume_atmosphere_file_for_the_repeated_step_is_not_the_truncated_one(tmp_path):
    """After the selector, the atmosphere file AGNI looks up for the repeated step (the first step
    after the kept row) does not exist, so init_agni_atmos falls back to a complete file."""
    from proteus.utils.helper import list_snapshot_times, snapshot_path_for_time

    data = _snapshot_dir(tmp_path, (10, 20))
    _write_corrupt_nc(str(data / '24p500_atm.nc'))

    select_resumable_snapshot(str(tmp_path), _hf_times([10, 20]))

    assert not os.path.exists(snapshot_path_for_time(str(data), 24.5, '_atm.nc'))
    assert list_snapshot_times(str(data), '_atm.nc') == [10.0, 20.0]
    latest = snapshot_path_for_time(str(data), 20.0, '_atm.nc')
    assert _netcdf_readable(latest)


def _run_that(fail, suffix='', before=None):
    """subprocess.run stand-in that raises ``fail`` for a command whose last argument ends in
    ``suffix`` (every command by default), after calling ``before``; other commands run as
    usual. It records the timeout it was given."""
    real_run = subprocess.run

    def run(cmd, *args, **kwargs):
        run.timeout = kwargs.get('timeout')
        if not cmd[-1].endswith(suffix):
            return real_run(cmd, *args, **kwargs)
        if before:
            before()
        raise fail

    return run


@pytest.mark.parametrize(
    ('how', 'cause'),
    [('timeout', 'did not finish'), ('launch', 'could not start'), ('import', 'exited with 1')],
    ids=['probe_times_out', 'probe_cannot_start', 'probe_cannot_import_netcdf4'],
)
def test_a_snapshot_check_that_cannot_answer_stops_the_resume(
    tmp_path, monkeypatch, how, cause
):
    """A check that times out, cannot start its child or ends with another exit code (here a
    failed import) raises an error that names the file and the cause, instead of reading a
    good snapshot as unreadable."""
    valid = _write_valid_nc(str(tmp_path / 'ok.nc'))
    if how == 'timeout':
        run = _run_that(subprocess.TimeoutExpired(cmd='python', timeout=120))
        monkeypatch.setattr(coupler_mod.subprocess, 'run', run)
    elif how == 'launch':
        monkeypatch.setattr(coupler_mod.subprocess, 'run', _run_that(OSError('fork failed')))
    else:
        monkeypatch.setattr(coupler_mod, '_NETCDF_PROBE', 'import no_such_module_for_the_probe')

    with pytest.raises(coupler_mod.SnapshotCheckError, match=cause) as err:
        _netcdf_readable(valid)
    assert valid in str(err.value)
    if how == 'timeout':
        assert run.timeout == 120
        assert 'try again' in str(err.value)


def test_a_failed_snapshot_check_moves_and_deletes_nothing(tmp_path, monkeypatch):
    """When the check of a good row times out, the resume stops; the files of the dropped newer
    row and the truncated file after the last row keep their names and bytes."""
    data = _snapshot_dir(tmp_path, (10, 20))
    _write_valid_nc(str(data / '30_int.nc'))
    _write_corrupt_nc(str(data / '30_atm.nc'))
    _write_corrupt_nc(str(data / '35_atm.nc'))
    before = {p.name: p.read_bytes() for p in data.iterdir()}
    run = _run_that(subprocess.TimeoutExpired(cmd='python', timeout=120), '20_atm.nc')
    monkeypatch.setattr(coupler_mod.subprocess, 'run', run)
    with pytest.raises(coupler_mod.SnapshotCheckError, match='20_atm.nc'):
        select_resumable_snapshot(str(tmp_path), _hf_times([10, 20, 30]))
    assert {p.name: p.read_bytes() for p in data.iterdir()} == before


def test_a_second_quarantine_of_the_same_name_keeps_the_earlier_bytes(tmp_path):
    """A run that stops twice at the same step leaves a truncated file of the same name twice; the
    second quarantine takes the next free name, so the bytes of both crashes are kept."""
    data = _snapshot_dir(tmp_path, (10, 20))
    (data / '30_atm.nc.incomplete').write_bytes(b'first crash')
    (data / '30_atm.nc.incomplete.1').write_bytes(b'second crash')
    _write_corrupt_nc(str(data / '30_atm.nc'))

    select_resumable_snapshot(str(tmp_path), _hf_times([10, 20]))

    assert not (data / '30_atm.nc').exists()
    assert (data / '30_atm.nc.incomplete').read_bytes() == b'first crash'
    assert (data / '30_atm.nc.incomplete.1').read_bytes() == b'second crash'
    assert (data / '30_atm.nc.incomplete.2').read_bytes() == b'not a valid netcdf file'


def test_a_failed_check_of_an_unprobed_candidate_still_moves_nothing(tmp_path, monkeypatch):
    """The walk keeps row 20 on 20_int.nc and 20_atm.nc after row 20.5 fails; a check that cannot
    answer on 20_int.nc, met first when the quarantine asks for its recorded time, stops the
    resume with every file in place instead of reading the file as belonging to row 20.5."""
    from netCDF4 import Dataset

    data = tmp_path / 'data'
    data.mkdir()
    for name in ('10_int.nc', '10_atm.nc', '20_atm.nc', '20p500_int.nc'):
        _write_valid_nc(str(data / name))
    with Dataset(str(data / '20_int.nc'), 'w') as ds:
        ds.createVariable('time', 'f8', ())
        ds.variables['time'].assignValue(20.0)
    _write_corrupt_nc(str(data / '20p500_atm.nc'))
    before = {p.name: p.read_bytes() for p in data.iterdir()}
    run = _run_that(subprocess.TimeoutExpired(cmd='python', timeout=120), '/20_int.nc')
    monkeypatch.setattr(coupler_mod.subprocess, 'run', run)
    with pytest.raises(coupler_mod.SnapshotCheckError, match='20_int.nc'):
        select_resumable_snapshot(str(tmp_path), _hf_times([10, 20.0, 20.5]))
    assert {p.name: p.read_bytes() for p in data.iterdir()} == before


def test_a_failed_check_in_the_orphan_scan_puts_back_the_dropped_row(tmp_path, monkeypatch):
    """Row 30 is dropped (truncated atmosphere) and its halves are moved by the walk; a check that
    cannot answer on the orphan 35_atm.nc puts them back and moves nothing."""
    data = _snapshot_dir(tmp_path, (10, 20))
    _write_valid_nc(str(data / '30_int.nc'))
    _write_corrupt_nc(str(data / '30_atm.nc'))
    _write_corrupt_nc(str(data / '35_atm.nc'))
    before = {p.name: p.read_bytes() for p in data.iterdir()}
    run = _run_that(subprocess.TimeoutExpired(cmd='python', timeout=120), '35_atm.nc')
    monkeypatch.setattr(coupler_mod.subprocess, 'run', run)
    with pytest.raises(coupler_mod.SnapshotCheckError, match='35_atm.nc'):
        select_resumable_snapshot(str(tmp_path), _hf_times([10, 20, 30]))
    assert {p.name: p.read_bytes() for p in data.iterdir()} == before


_CRASH_NAMES = [
    n for n in ('SIGABRT', 'SIGSEGV', 'SIGBUS', 'SIGILL', 'SIGFPE') if hasattr(signal, n)
]


@pytest.mark.parametrize(
    ('sig', 'unreadable'),
    [(name, True) for name in _CRASH_NAMES] + [('SIGKILL', False), ('SIGTERM', False)],
)
def test_only_a_crash_of_the_check_reads_as_unreadable(tmp_path, monkeypatch, sig, unreadable):
    """A child that aborts or crashes on the file (each crash signal the platform defines) reads
    it as unreadable; a child killed from outside (out of memory, a scheduler) says nothing about
    the file, so the resume stops. The child's exit status is given directly: a child that
    signals itself depends on the signal handling it inherits (an ignored SIGTERM lets it exit
    0)."""
    valid = _write_valid_nc(str(tmp_path / 'ok.nc'))

    def run(cmd, *args, **kwargs):
        out = b'snapshot check: netCDF4 imported\n'
        return subprocess.CompletedProcess(cmd, -getattr(signal, sig), out, b'')

    monkeypatch.setattr(coupler_mod.subprocess, 'run', run)
    if unreadable:
        try:
            answer = _netcdf_readable(valid)
        except coupler_mod.SnapshotCheckError as exc:
            pytest.fail(f'a crash on the file gave no answer: {exc}')
        assert answer is False
    else:
        with pytest.raises(coupler_mod.SnapshotCheckError, match='signal'):
            _netcdf_readable(valid)


@pytest.mark.parametrize(
    ('printed', 'readable'),
    [
        (b'', None),
        (b'snapshot check: netCDF4 imported\n', False),
        (b'snapshot check: netCDF4 imported\nsnapshot check: file opened\n', True),
    ],
    ids=['before_the_import', 'while_opening', 'after_the_open'],
)
def test_the_lines_of_an_aborted_check_decide_the_answer(
    tmp_path, monkeypatch, printed, readable
):
    """A check child that aborts (SIGABRT) after a clean open has read the file, one that aborts
    after the import only reads it as unreadable, and one that printed nothing gives no answer,
    so the resume stops."""

    def run(cmd, *args, **kwargs):
        return subprocess.CompletedProcess(cmd, -signal.SIGABRT, printed, b'')

    monkeypatch.setattr(coupler_mod.subprocess, 'run', run)
    valid = _write_valid_nc(str(tmp_path / 'ok.nc'))
    if readable is None:
        with pytest.raises(coupler_mod.SnapshotCheckError, match='before netCDF4 was imported'):
            _netcdf_readable(valid)
    else:
        assert _netcdf_readable(valid) is readable


@pytest.mark.parametrize(
    't_row', [32253599.41785314, 32253599.40041], ids=['rounds_up', 'rounds_down']
)
def test_an_unreadable_file_under_a_kept_row_name_is_moved_aside(tmp_path, caplog, t_row):
    """An unreadable atmosphere file under the kept row's own sub-year name is moved aside whether
    the name rounds up or down from the row time, with the kept-row-name warning; the readable
    whole-year files keep the row."""
    data = tmp_path / 'data'
    data.mkdir()
    sub = format_subyear_time(t_row)
    for name in ('10_int.nc', '10_atm.nc', '32253599_atm.nc', f'{sub}_int.nc'):
        _write_valid_nc(str(data / name))
    _write_corrupt_nc(str(data / f'{sub}_atm.nc'))

    with caplog.at_level(logging.WARNING, logger='fwl.proteus.utils.coupler'):
        out, dropped = select_resumable_snapshot(str(tmp_path), _hf_times([10, t_row]))

    assert (dropped, out['Time'].tolist()) == ([], [10.0, t_row])
    assert not (data / f'{sub}_atm.nc').exists()
    assert (data / f'{sub}_atm.nc.incomplete').read_bytes() == b'not a valid netcdf file'
    moved = [r.getMessage() for r in caplog.records if 'moved the unreadable' in r.getMessage()]
    assert len(moved) == 1
    assert f'written under a name of the kept snapshot at t = {t_row:.6e} yr' in moved[0]
    assert 'after the kept snapshot' not in moved[0]


def test_an_interrupt_during_the_walk_puts_back_the_dropped_row(tmp_path, monkeypatch):
    """A Ctrl-C while the walk checks an older row, after it moved the halves of a dropped newer
    row aside, puts those halves back before the interrupt propagates."""
    data = _snapshot_dir(tmp_path, (10, 20))
    _write_valid_nc(str(data / '30_int.nc'))
    _write_corrupt_nc(str(data / '30_atm.nc'))
    before = {p.name: p.read_bytes() for p in data.iterdir()}
    monkeypatch.setattr(
        coupler_mod.subprocess, 'run', _run_that(KeyboardInterrupt(), '20_int.nc')
    )
    with pytest.raises(KeyboardInterrupt):
        select_resumable_snapshot(str(tmp_path), _hf_times([10, 20, 30]))
    assert {p.name: p.read_bytes() for p in data.iterdir()} == before


def test_a_dropped_row_keeps_an_earlier_quarantined_file_and_its_unreadable_half(tmp_path):
    """A resume that drops row 30 meets a 30_atm.nc.incomplete kept by an earlier resume. The
    walk moves the row's halves to free names, keeps the unreadable interior half with its
    bytes and deletes only the readable atmosphere half; the earlier file is untouched."""
    data = _snapshot_dir(tmp_path, (10, 20))
    (data / '30_atm.nc.incomplete').write_bytes(b'first crash')
    _write_valid_nc(str(data / '30_atm.nc'))
    _write_corrupt_nc(str(data / '30_int.nc'))

    out, dropped = select_resumable_snapshot(str(tmp_path), _hf_times([10, 20, 30]))

    assert (dropped, out['Time'].tolist()) == ([30], [10.0, 20.0])
    assert (data / '30_atm.nc.incomplete').read_bytes() == b'first crash'
    assert (data / '30_int.nc.incomplete').read_bytes() == b'not a valid netcdf file'
    assert sorted(p.name for p in data.glob('30*')) == [
        '30_atm.nc.incomplete',
        '30_int.nc.incomplete',
    ]


def test_a_failed_selection_keeps_an_earlier_quarantined_file(tmp_path):
    """With no resumable row the walk puts back what it moved; a 30_atm.nc.incomplete kept by an
    earlier resume keeps its bytes, and both halves of row 30 are back under their names."""
    data = tmp_path / 'data'
    data.mkdir()
    (data / '30_atm.nc.incomplete').write_bytes(b'first crash')
    _write_valid_nc(str(data / '30_atm.nc'))
    _write_corrupt_nc(str(data / '30_int.nc'))
    before = {p.name: p.read_bytes() for p in data.iterdir()}

    with pytest.raises(RuntimeError, match='No complete'):
        select_resumable_snapshot(str(tmp_path), _hf_times([30]))

    assert {p.name: p.read_bytes() for p in data.iterdir()} == before


def test_a_rollback_does_not_overwrite_a_file_that_took_the_original_name(
    tmp_path, monkeypatch, caplog
):
    """The walk moved the halves of row 30 aside; a check that cannot answer on the orphan
    35_atm.nc rolls back after a new 30_int.nc appeared. The rollback leaves the new file and
    keeps the moved one under its .incomplete name, so no bytes are lost."""
    data = _snapshot_dir(tmp_path, (10, 20))
    _write_valid_nc(str(data / '30_atm.nc'))
    _write_corrupt_nc(str(data / '30_int.nc'))
    _write_corrupt_nc(str(data / '35_atm.nc'))

    def write_meanwhile():
        (data / '30_int.nc').write_bytes(b'written meanwhile')

    run = _run_that(
        subprocess.TimeoutExpired(cmd='python', timeout=120), '35_atm.nc', write_meanwhile
    )
    monkeypatch.setattr(coupler_mod.subprocess, 'run', run)
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.utils.coupler'):
        with pytest.raises(coupler_mod.SnapshotCheckError, match='35_atm.nc'):
            select_resumable_snapshot(str(tmp_path), _hf_times([10, 20, 30]))

    warning = 'Resume: 30_int.nc exists again; kept the moved file as 30_int.nc.incomplete'
    assert warning in [r.getMessage() for r in caplog.records]
    assert (data / '30_int.nc').read_bytes() == b'written meanwhile'
    assert (data / '30_int.nc.incomplete').read_bytes() == b'not a valid netcdf file'
    assert _netcdf_readable(str(data / '30_atm.nc'))
    assert (data / '35_atm.nc').read_bytes() == b'not a valid netcdf file'


def test_a_rewritten_snapshot_is_checked_again(
    tmp_path, monkeypatch, _snapshot_check_in_process
):
    """The check result is cached per file version. A second check of the same version takes the
    cached answer; a file rewritten in place with garbage of the same size, inode and
    modification time, whose status-change time differs by 1 ns, is checked again."""
    path = _write_valid_nc(str(tmp_path / '30_atm.nc'))
    real_stat = os.stat
    first = real_stat(path)
    assert _netcdf_readable(path) is True
    probe = _snapshot_check_in_process.last
    assert _netcdf_readable(path) is True
    assert _snapshot_check_in_process.last is probe
    with open(path, 'wb') as fh:
        fh.write(b'x' * first.st_size)

    def stat(p, *args, **kwargs):
        st = real_stat(p, *args, **kwargs)
        if str(p) != path:
            return st
        return types.SimpleNamespace(
            st_mode=st.st_mode,
            st_size=first.st_size,
            st_mtime_ns=first.st_mtime_ns,
            st_ctime_ns=first.st_ctime_ns + 1,
            st_ino=first.st_ino,
        )

    monkeypatch.setattr(coupler_mod.os, 'stat', stat)
    assert _netcdf_readable(path) is False


def test_the_resume_warnings_name_why_each_file_moved(tmp_path, caplog):
    """Row 30 is dropped: its readable interior half is deleted (one info line) and its
    truncated atmosphere half is kept with the dropped-row warning; the truncated 35_atm.nc
    after the kept row gets the after-the-kept-row warning."""
    data = _snapshot_dir(tmp_path, (10, 20))
    _write_valid_nc(str(data / '30_int.nc'))
    _write_corrupt_nc(str(data / '30_atm.nc'))
    _write_corrupt_nc(str(data / '35_atm.nc'))

    with caplog.at_level(logging.INFO, logger='fwl.proteus.utils.coupler'):
        select_resumable_snapshot(str(tmp_path), _hf_times([10, 20, 30]))

    text = [r.getMessage() for r in caplog.records if 'Resume:' in r.getMessage()]
    assert (
        'Resume: kept the unreadable snapshot 30_atm.nc of a dropped row as 30_atm.nc.incomplete'
        in text
    )
    assert 'Resume: deleted 1 readable snapshot file(s) of the dropped rows' in text
    after = [m for m in text if m.startswith('Resume: moved the unreadable snapshot 35_atm.nc')]
    assert len(after) == 1
    assert 'written after the kept snapshot at t = 2.000000e+01 yr' in after[0]
    assert 'under a name of the kept snapshot' not in after[0]


@pytest.mark.parametrize(
    ('module', 'suffix'),
    [
        ('aragog', '_int.nc'),
        ('spider', '.json'),
        ('SPIDER', '.json'),
        ('dummy', None),
        (' Dummy ', None),
        ('boundary', None),
        ('unknown_module', '_int.nc'),
    ],
)
def test_interior_snapshot_suffix_of_each_module(module, suffix):
    """Each interior module maps to its snapshot suffix, whatever the case and spaces of the
    name; the dummy and boundary interiors write none and an unknown name takes Aragog's. The
    candidate names of a row carry that suffix."""
    assert coupler_mod._interior_snapshot_suffix(module) == suffix
    netcdf = ['10p000_int.nc', '10.000_int.nc', '10_int.nc']
    expected = {None: [], '.json': ['10.json'], '_int.nc': netcdf}[suffix]
    assert coupler_mod._interior_snapshot_names(10.0, module) == expected


@pytest.mark.parametrize(
    ('stderr', 'tail'),
    [
        ('first line\nthe real error\n\n', 'exited with 5: the real error'),
        ('', 'exited with 5'),
    ],
    ids=['last_line_with_text', 'no_stderr'],
)
def test_a_failed_check_names_the_last_error_line_of_the_child(
    tmp_path, monkeypatch, stderr, tail
):
    """A check child that exits with an unexpected code is reported with the last line of its
    error output that holds text, and with nothing after the code when it printed none."""
    probe = f'import sys\nsys.stderr.write({stderr!r})\nsys.exit(5)\n'
    monkeypatch.setattr(coupler_mod, '_NETCDF_PROBE', probe)
    with pytest.raises(coupler_mod.SnapshotCheckError) as err:
        _netcdf_readable(_write_valid_nc(str(tmp_path / 'ok.nc')))
    assert str(err.value).endswith(tail)


def test_a_replaced_snapshot_with_the_same_times_is_checked_again(tmp_path, monkeypatch):
    """A file replaced by another one (a new inode) with the same size, modification and status
    times is checked again instead of taking the cached answer of the earlier file."""
    path = _write_valid_nc(str(tmp_path / '30_atm.nc'))
    real_stat = os.stat
    first = real_stat(path)
    assert _netcdf_readable(path) is True
    with open(path, 'wb') as fh:
        fh.write(b'x' * first.st_size)

    def stat(p, *args, **kwargs):
        st = real_stat(p, *args, **kwargs)
        if str(p) != path:
            return st
        return types.SimpleNamespace(
            st_mode=st.st_mode,
            st_size=first.st_size,
            st_mtime_ns=first.st_mtime_ns,
            st_ctime_ns=first.st_ctime_ns,
            st_ino=first.st_ino + 1,
        )

    monkeypatch.setattr(coupler_mod.os, 'stat', stat)
    assert _netcdf_readable(path) is False


@pytest.mark.parametrize(
    ('module', 'locked_name'),
    [('aragog', '20_atm.nc'), ('spider', '20.json')],
    ids=['netcdf_snapshot', 'spider_json'],
)
def test_a_file_the_system_refuses_to_read_stops_the_resume(tmp_path, module, locked_name):
    """A complete snapshot that the run may not read (a permission error, a positive errno) says
    nothing about its content, for a netCDF file and for SPIDER's JSON: the check and the
    recorded-time lookup raise instead of reading it as unreadable, so the resume stops with
    every file in place instead of dropping the row and deleting its readable other half."""
    data = tmp_path / 'data'
    data.mkdir()
    for t in (10, 20):
        _write_valid_nc(str(data / f'{t}_atm.nc'))
        if module == 'spider':
            (data / f'{t}.json').write_text(json.dumps({'time_years': float(t)}))
        else:
            _write_valid_nc(str(data / f'{t}_int.nc'))
    locked = data / locked_name
    before = {p.name: p.read_bytes() for p in data.iterdir()}
    locked.chmod(0)
    try:
        if os.access(locked, os.R_OK):
            pytest.skip('this user or file system reads a file of mode 0')
        for check in (_snapshot_readable, _snapshot_time):
            with pytest.raises(coupler_mod.SnapshotCheckError, match='Permission denied'):
                check(str(locked))
        with pytest.raises(coupler_mod.SnapshotCheckError, match=locked_name):
            select_resumable_snapshot(
                str(tmp_path), _hf_times([10, 20]), interior_module=module
            )
    finally:
        locked.chmod(0o644)
    assert {p.name: p.read_bytes() for p in data.iterdir()} == before


def test_an_unreadable_file_is_found_in_a_run_folder_with_a_bracket_in_its_name(tmp_path):
    """A run folder named run[1] (a glob character class) holds a truncated atmosphere file after
    the kept row; the scan finds it and moves it aside like in any other folder."""
    root = tmp_path / 'run[1]'
    root.mkdir()
    data = _snapshot_dir(root, (10, 20))
    _write_corrupt_nc(str(data / '30_atm.nc'))

    select_resumable_snapshot(str(root), _hf_times([10, 20]))

    assert not (data / '30_atm.nc').exists()
    assert (data / '30_atm.nc.incomplete').read_bytes() == b'not a valid netcdf file'


def _check_with_stub(monkeypatch, tmp_path, exc):
    """Check a snapshot whose netCDF4 open raises ``exc`` (a stub module); return the stub."""
    dataset = MagicMock(side_effect=exc)
    monkeypatch.setitem(sys.modules, 'netCDF4', types.SimpleNamespace(Dataset=dataset))
    (tmp_path / '30_atm.nc').write_bytes(b'x')
    return dataset


@pytest.mark.parametrize(
    'exc',
    [
        OSError(-101, 'NetCDF: HDF error'),
        OSError(-51, 'NetCDF: Unknown file format'),
        OSError('no errno'),
        RuntimeError('NetCDF: Not a valid ID'),
        ValueError('bad header'),
        UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'invalid start byte'),
    ],
    ids=[
        'hdf5_error',
        'unknown_format',
        'oserror_without_errno',
        'netcdf_runtime',
        'value',
        'name_in_the_file_does_not_decode',
    ],
)
def test_the_check_script_reads_a_file_error_as_unreadable(
    monkeypatch, tmp_path, _snapshot_check_in_process, exc
):
    """An error netCDF4 raises for the content of a file (a negative or no errno, a RuntimeError
    or ValueError, a name in the file that does not decode) ends the check script with the
    unreadable exit code, after the import line and without the open line."""
    dataset = _check_with_stub(monkeypatch, tmp_path, exc)
    try:
        answer = _netcdf_readable(str(tmp_path / '30_atm.nc'))
    except coupler_mod.SnapshotCheckError as err:
        pytest.fail(f'a content error gave no answer: {err}')
    assert answer is False
    dataset.assert_called_once_with(str(tmp_path / '30_atm.nc'))
    printed = _snapshot_check_in_process.last.stdout.decode().splitlines()
    assert printed == [coupler_mod._PROBE_IMPORTED]


def test_the_check_script_prints_both_lines_after_a_clean_open(
    monkeypatch, tmp_path, _snapshot_check_in_process
):
    """A file that opens and closes cleanly ends the check script with exit 0 after the import
    line and the open line, in that order."""
    _check_with_stub(monkeypatch, tmp_path, None)
    assert _netcdf_readable(str(tmp_path / '30_atm.nc')) is True
    printed = _snapshot_check_in_process.last.stdout.decode().splitlines()
    assert printed == [coupler_mod._PROBE_IMPORTED, coupler_mod._PROBE_OPENED]


@pytest.mark.parametrize(
    'exc',
    [
        OSError(errno.EACCES, 'Permission denied'),
        MemoryError(),
        UnicodeEncodeError('utf-8', 'x', 0, 1, 'surrogates not allowed'),
        RecursionError('maximum recursion depth exceeded'),
        KeyError('x'),
    ],
    ids=['permission', 'memory', 'path_encoding', 'recursion', 'other'],
)
def test_the_check_script_raises_an_error_that_says_nothing_about_the_file(
    monkeypatch, tmp_path, _snapshot_check_in_process, exc
):
    """A system refusal, a lack of memory, a path that does not encode, a recursion error or
    any other error says nothing about the content of the file: the check script raises it
    (exit 1 with the error named, so the resume stops) instead of reading the file as
    unreadable."""
    dataset = _check_with_stub(monkeypatch, tmp_path, exc)
    with pytest.raises(
        coupler_mod.SnapshotCheckError, match=f'exited with 1: {type(exc).__name__}'
    ):
        _netcdf_readable(str(tmp_path / '30_atm.nc'))
    dataset.assert_called_once_with(str(tmp_path / '30_atm.nc'))
    printed = _snapshot_check_in_process.last.stdout.decode().splitlines()
    assert printed == [coupler_mod._PROBE_IMPORTED]


def test_an_interior_file_of_a_dropped_row_does_not_back_an_earlier_row(tmp_path):
    """Rows 20.0001 and 20.0004 share the interior name 20p000_int.nc (no recorded time); the
    atmosphere file 20p000_atm.nc records 20.0001, so row 20.0004 is dropped and takes the
    interior file with it. Row 20.0001 may not keep that file, which is deleted with the
    dropped row; the resume goes back to row 10 and its files stay."""
    data = _snapshot_dir(tmp_path, (10,))
    _write_valid_nc(str(data / '20p000_int.nc'))
    _write_timed_nc(str(data / '20p000_atm.nc'), 20.0001)

    out, dropped = select_resumable_snapshot(str(tmp_path), _hf_times([10, 20.0001, 20.0004]))

    assert (out['Time'].tolist(), dropped) == ([10.0], [20, 20])
    assert sorted(p.name for p in data.iterdir()) == ['10_atm.nc', '10_int.nc']


def _fault_scene(root):
    """Rows 10, 20 and 30 in ``root``: row 30 holds a readable interior and a truncated
    atmosphere half and keeps a 30_atm.nc.incomplete of an earlier resume, a truncated
    35_atm.nc follows, and rows 20 and 30 have a Zalmoxis structure copy."""
    root.mkdir()
    data = _snapshot_dir(root, (10, 20))
    (data / '20p000_zalmoxis.dat').write_bytes(b'kept structure')
    (data / '30p000_zalmoxis.dat').write_bytes(b'dropped structure')
    _write_valid_nc(str(data / '30_int.nc'))
    _write_corrupt_nc(str(data / '30_atm.nc'))
    (data / '30_atm.nc.incomplete').write_bytes(b'first crash')
    _write_corrupt_nc(str(data / '35_atm.nc'))
    return data


def _files(data):
    """Name and bytes of each file in ``data``."""
    return {p.name: p.read_bytes() for p in data.iterdir()}


def _resume_counting(monkeypatch, root, name, calls=(), after=False):
    """Resume ``root`` with ``coupler_mod.<name>`` failing on the given call numbers (from 1):
    an OSError instead of the call, or with ``after`` the call and then a KeyboardInterrupt.
    Return the stand-in, which counts the calls."""
    module = coupler_mod.os if name == 'replace' else coupler_mod
    real = getattr(module, name)

    def fake(*args, **kwargs):
        fake.n += 1
        if fake.n not in calls:
            return real(*args, **kwargs)
        if after:
            real(*args, **kwargs)
            raise KeyboardInterrupt
        raise OSError(errno.EIO, f'injected fault at call {fake.n}')

    fake.n = 0
    with monkeypatch.context() as m:
        m.setattr(module, name, fake)
        select_resumable_snapshot(str(root), _hf_times([10, 20, 30]))
    return fake


@pytest.mark.parametrize('after', [False, True], ids=['rename_fails', 'interrupt_after_rename'])
def test_a_rename_fault_at_any_point_of_the_resume_leaves_the_start_state(
    tmp_path, monkeypatch, caplog, after
):
    """A rename that fails at any point of the walk or of the moves after the kept row (a full
    disk), or an interrupt just after a rename, stops the resume with every file under its
    first name and bytes: the renames before it, and the one done, are put back and nothing is
    deleted."""
    renames = _resume_counting(monkeypatch, _fault_scene(tmp_path / 'ref').parent, 'replace').n
    assert renames >= 2  # 30_atm.nc in the walk and the orphan 35_atm.nc

    for k in range(1, renames + 1):
        data = _fault_scene(tmp_path / f'k{k}')
        start = _files(data)
        fault = pytest.raises(OSError, match=f'injected fault at call {k}$')
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger='fwl.proteus.utils.coupler'):
            with pytest.raises(KeyboardInterrupt) if after else fault:
                _resume_counting(monkeypatch, data.parent, 'replace', {k}, after)
        assert _files(data) == start, f'fault at rename {k} of {renames}'
        assert not [r.getMessage() for r in caplog.records if 'Resume:' in r.getMessage()]


def test_a_failed_rename_back_keeps_the_file_under_its_incomplete_name(
    tmp_path, monkeypatch, caplog
):
    """A rename fault starts the put-back; when a rename back fails as well, that file keeps its
    .incomplete name and bytes with a warning, the other files go back and the first fault is
    raised."""
    renames = _resume_counting(monkeypatch, _fault_scene(tmp_path / 'ref').parent, 'replace').n
    cases = [(k, j) for k in range(2, renames + 1) for j in range(k + 1, 2 * k)]
    assert cases

    for k, j in cases:
        data = _fault_scene(tmp_path / f'k{k}j{j}')
        start = _files(data)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger='fwl.proteus.utils.coupler'):
            with pytest.raises(OSError, match=f'injected fault at call {k}$'):
                _resume_counting(monkeypatch, data.parent, 'replace', {k, j})
        after = _files(data)
        stuck = [n for n in start if n not in after]
        assert len(stuck) == 1, (k, j, stuck)
        kept = [n for n in after if n not in start]
        assert len(kept) == 1 and kept[0].startswith(stuck[0] + '.incomplete')
        assert after[kept[0]] == start[stuck[0]]
        assert any('could not put back' in r.getMessage() for r in caplog.records)


def test_a_delete_fault_leaves_a_state_a_second_resume_completes(tmp_path, monkeypatch):
    """A delete that fails at any point leaves the kept rows and every unreadable file untouched,
    and a second resume without a fault ends in the same folder as one clean resume."""
    clean = _fault_scene(tmp_path / 'ref')
    deletes = _resume_counting(monkeypatch, clean.parent, 'safe_rm').n
    end = _files(clean)
    assert deletes >= 2  # the readable 30_int.nc and 30p000_zalmoxis.dat

    for k in range(1, deletes + 1):
        data = _fault_scene(tmp_path / f'k{k}')
        start = _files(data)
        with pytest.raises(OSError, match=f'injected fault at call {k}$'):
            _resume_counting(monkeypatch, data.parent, 'safe_rm', {k})
        after = _files(data)
        for name in ('10_int.nc', '10_atm.nc', '20_int.nc', '20_atm.nc', '20p000_zalmoxis.dat'):
            assert after[name] == start[name], (k, name)
        for name in ('30_atm.nc', '30_atm.nc.incomplete', '35_atm.nc'):
            held = [after[n] for n in after if n == name or n.startswith(name + '.incomplete')]
            assert start[name] in held, (k, name)

        _resume_counting(monkeypatch, data.parent, 'safe_rm')
        assert _files(data) == end, f'fault at delete {k} of {deletes}'


def test_the_check_child_runs_without_hdf5_file_locking(
    tmp_path, monkeypatch, _snapshot_check_in_process
):
    """The check child gets the environment of the run with HDF5 file locking off, also when the
    run sets locking on, so a complete file that another process holds open is read, not refused
    as unreadable."""
    monkeypatch.setenv('HDF5_USE_FILE_LOCKING', 'TRUE')
    monkeypatch.setenv('PROTEUS_TEST_MARKER', 'kept')
    assert _netcdf_readable(_write_valid_nc(str(tmp_path / 'ok.nc'))) is True
    assert _snapshot_check_in_process.env == {**os.environ, 'HDF5_USE_FILE_LOCKING': 'FALSE'}
    assert _snapshot_check_in_process.env['PROTEUS_TEST_MARKER'] == 'kept'


@pytest.mark.parametrize(
    'exc',
    [FileNotFoundError(errno.ENOENT, 'gone'), OSError(errno.ESTALE, 'stale file handle')],
    ids=['vanished', 'stale_mount'],
)
def test_a_snapshot_whose_stat_fails_gives_no_answer(tmp_path, monkeypatch, exc):
    """A file that passes the existence test but whose stat fails (removed meanwhile, a stale
    network mount) gives no answer: the check raises SnapshotCheckError naming the file."""
    path = str(tmp_path / '30_atm.nc')
    monkeypatch.setattr(coupler_mod.os.path, 'isfile', lambda p: True)
    monkeypatch.setattr(coupler_mod.os, 'stat', MagicMock(side_effect=exc))
    try:
        _netcdf_readable(path)
    except coupler_mod.SnapshotCheckError as err:
        assert path in str(err)
    except OSError as err:
        pytest.fail(f'the stat failure left the check as a raw OSError: {err!r}')
    else:
        pytest.fail('the check answered for a file it could not stat')


def test_a_snapshot_the_run_cannot_open_after_the_check_gives_no_answer(tmp_path, monkeypatch):
    """A file the check child reads but this process cannot open (another process holds an HDF5
    lock on it) gives no answer when its recorded time is read, instead of counting as a file
    that records no time and so belongs to any row."""
    path = str(tmp_path / '100_int.nc')
    monkeypatch.setattr(coupler_mod, '_netcdf_readable', lambda p: True)
    monkeypatch.setattr(
        'netCDF4.Dataset', MagicMock(side_effect=OSError(-101, 'NetCDF: HDF error'))
    )
    try:
        recorded = _snapshot_time(path)
    except coupler_mod.SnapshotCheckError as err:
        assert path in str(err)
    else:
        pytest.fail(f'the failed open read as a recorded time of {recorded!r}')


@pytest.mark.unit
@pytest.mark.parametrize(
    ('module', 'kept_time', 'kept_name', 'later'),
    [
        ('aragog', 2.0006, '2p001_int.nc', '2p999_int.nc'),
        ('spider', 1000.6, '1001.json', '1002.json'),
    ],
)
def test_set_aside_keeps_the_kept_row_and_names_without_a_time(
    tmp_path, module, kept_time, kept_name, later
):
    """A kept-row name that rounds above the kept time stays, a later snapshot moves to the
    first free .incomplete name, and names without a finite time stay."""
    from proteus.utils.coupler import set_aside_interior_after

    suffix = '_int.nc' if module == 'aragog' else '.json'
    others = [f'inf{suffix}', f'nan{suffix}', f'recent{suffix}', later + '.incomplete']
    for name in [kept_name, later, *others]:
        (tmp_path / name).write_text(name)
    set_aside_interior_after(str(tmp_path), kept_time, module)
    moved = later + '.incomplete.1'
    assert sorted(os.listdir(tmp_path)) == sorted([kept_name, *others, moved])
    assert (tmp_path / moved).read_text() == later


@pytest.mark.unit
def test_set_aside_leaves_a_module_without_snapshots_alone(tmp_path):
    """The dummy interior writes no snapshot, so nothing is moved."""
    from proteus.utils.coupler import set_aside_interior_after

    (tmp_path / '5_int.nc').write_text('x')
    set_aside_interior_after(str(tmp_path), 1.0, 'dummy')
    assert os.listdir(tmp_path) == ['5_int.nc']
    assert (tmp_path / '5_int.nc').read_text() == 'x'


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'rows,states,atm,kept,left',
    [
        # Equal steps of a SPIDER that lags 1 step: the state at 1200 yr belongs to no row.
        ([(1100, 1000), (1200, 1100)], {1000: 1000, 1100: 1100, 1200: 1200}, 2, 1200, 1100),
        # A skipped solve: 2 rows share a state, and the last atmosphere file is torn.
        ([(1000, 1000), (1100, 1000)], {1000: 1000}, 1, 1000, 1000),
        # Above 2.5 Gyr the loose time match of a dropped row accepts the shared state.
        ([(3e9, 3e9), (3e9 + 100, 3e9)], {3000000000: 3e9}, 1, 3e9, 3000000000),
        # A lost state: the walk goes back to the state before it.
        ([(1100, 1000), (1200, 1100)], {1000: 1000, 1200: 1200}, 2, 1100, 1000),
        # The state of a later step under the same name, far above the rounding of the time.
        ([(9e8, 9e8), (1e9, 1e9)], {900000000: 9e8, 1000000000: 1e9 + 0.1}, 2, 9e8, 900000000),
        # A file without a recorded time backs no row.
        ([(900, 900), (1000, 1000)], {900: 900, 1000: None}, 2, 900, 900),
        ([(900, 900), (1000, 1000)], {900: 900.1, 1000: 1000.1}, 2, None, None),
    ],
)
def test_a_ps0d_resume_starts_spider_at_the_time_of_the_orbit(
    tmp_path, rows, states, atm, kept, left
):
    """The kept row holds the state whose heat the orbit has lost, and no later state stays.

    ``rows`` are (Time, ps0d_time_yr) [yr], ``states`` maps a JSON name to the time it
    records [yr], ``atm`` counts the rows with a readable atmosphere file, ``kept`` is the
    ``Time`` of the kept row [yr] and ``left`` the largest JSON name that stays.
    """
    data = tmp_path / 'data'
    data.mkdir()
    for name, time in states.items():
        _write_spider_json(str(data / f'{name}.json'), time)
    for i, (time, _) in enumerate(rows):
        write = _write_valid_nc if i < atm else _write_corrupt_nc
        write(str(data / (format_subyear_time(time) + '_atm.nc')))
    table = _hf_times([time for time, _ in rows])
    table = table.assign(ps0d_law=1.0, ps0d_time_yr=[float(paid) for _, paid in rows])
    if kept is None:
        before = sorted(os.listdir(data))
        with pytest.raises(RuntimeError, match='No complete interior'):
            select_resumable_snapshot(str(tmp_path), table, interior_module='spider')
        assert sorted(os.listdir(data)) == before
        return
    out, _ = select_resumable_snapshot(str(tmp_path), table, interior_module='spider')
    assert out.iloc[-1]['Time'] == kept
    # SPIDER starts from the largest name. The later states are kept under another name.
    assert max(int(p.stem) for p in data.glob('*.json')) == left
    assert len(list(data.glob('*.json*'))) == len(states)
    assert _snapshot_time(str(data / f'{left}.json')) == out.iloc[-1]['ps0d_time_yr']


@pytest.mark.unit
@pytest.mark.parametrize('blocked', [False, True])
def test_a_ps0d_resume_moves_a_torn_state_after_the_kept_state(
    tmp_path, monkeypatch, caplog, blocked
):
    """Torn 1100.json and 1200.json are newer than the 1000 yr state of the kept row at 1200 yr.

    They move aside with the files of the dropped row. If the move fails, no file changes.
    The torn atmosphere file of the row at 1100 yr is older than the kept row, so it stays,
    but a torn file under a second name of the kept row moves.
    """
    data = tmp_path / 'data'
    data.mkdir()
    _write_spider_json(str(data / '1000.json'), 1000)
    for name in ('1100.json', '1200.json', '1100p000_atm.nc', '1200_atm.nc'):
        _write_corrupt_nc(str(data / name))
    for time in (1000.0, 1200.0, 1300.0):
        _write_valid_nc(str(data / (format_subyear_time(time) + '_atm.nc')))
    table = _hf_times([1000, 1100, 1200, 1300])
    table = table.assign(ps0d_law=1.0, ps0d_time_yr=[1000.0, 1000.0, 1000.0, 1100.0])
    if blocked:
        before, move = sorted(os.listdir(data)), os.replace

        def refuse(source, target):
            if os.path.basename(source) == '1100.json':
                raise PermissionError('read-only')
            move(source, target)

        monkeypatch.setattr(os, 'replace', refuse)
        with pytest.raises(PermissionError):
            select_resumable_snapshot(str(tmp_path), table, interior_module='spider')
        assert sorted(os.listdir(data)) == before
        return
    interior_only = coupler_mod._unreadable_orphans(str(data), 1200.0, 1000.0, False, 'spider')
    assert [os.path.basename(path) for path, _ in interior_only] == ['1100.json', '1200.json']
    out, _ = select_resumable_snapshot(str(tmp_path), table, interior_module='spider')
    after = sorted(os.listdir(data))
    assert out.iloc[-1]['Time'] == 1200
    for name, place in (
        ('1100.json', 'after the kept snapshot at t = 1.000000e+03 yr'),
        ('1200.json', 'after the kept snapshot at t = 1.000000e+03 yr'),
        ('1200_atm.nc', 'under a name of the kept snapshot at t = 1.200000e+03 yr'),
    ):
        moved = [m for m in caplog.messages if f'moved the unreadable snapshot {name}' in m]
        assert len(moved) == 1 and f'written {place}, to' in moved[0]
        assert f'{name}.incomplete' in after and name not in after
    assert '1100p000_atm.nc' in after and '1300p000_atm.nc' not in after
    assert '1200p000_atm.nc' in after


@pytest.mark.unit
def test_a_ps0d_resume_unpacks_the_state_of_a_lagging_spider(tmp_path):
    """A lag of 10 steps keeps the state of the last row out of the latest snapshot times."""
    from proteus.utils import archive

    data = tmp_path / 'data'
    data.mkdir()
    times = np.arange(1000.0, 1200.0, 10.0)
    for time in times:
        _write_spider_json(str(data / f'{time - 100:.0f}.json'), time - 100)
        _write_valid_nc(str(data / (format_subyear_time(time - 100) + '_redox.nc')))
        _write_valid_nc(str(data / (format_subyear_time(time) + '_atm.nc')))
    archive.create(str(data))
    archive.extract_latest(str(data))
    assert not list(data.glob('*.json'))
    table = _hf_times(times).assign(ps0d_law=1.0, ps0d_time_yr=times - 100)
    out, dropped = select_resumable_snapshot(str(tmp_path), table, interior_module='spider')
    assert dropped == [] and out.iloc[-1]['Time'] == 1190
    assert [p.name for p in data.glob('*.json')] == ['1090.json']
    # The melt-redox tracker stores its state at the time of SPIDER.
    assert (data / '1090p000_redox.nc').is_file()


@pytest.mark.unit
@pytest.mark.parametrize(
    'module,law,own',
    [
        ('spider', 1.0, True),
        ('spider', 2.0, True),
        ('spider', 0.0, False),
        ('spider', None, False),
        ('aragog', 1.0, False),
        ('aragog', 2.0, False),
        ('dummy', 1.0, False),
    ],
)
def test_only_spider_with_an_orbit_that_follows_it_has_its_own_clock(module, law, own):
    """The other modules restart at the model time of the row. The law of the row decides, not
    the time: SPIDER can still be at 0 yr, and a time without a law belongs to no orbit."""
    from proteus.utils.coupler import has_solver_clock

    row = {} if law is None else {'ps0d_law': law}
    assert has_solver_clock(row, module) == own
    assert has_solver_clock(pd.Series(row, dtype=float), module) == own
    for time in (0.0, 12.5):
        assert has_solver_clock(row | {'ps0d_time_yr': time}, module) == own


@pytest.mark.unit
@pytest.mark.parametrize(
    'laws', [(0, 2), (2, 0), (2, 2), (0, 0), (0, 2, 0), (2, 0, 0), (2, 0, 2), (0, 2, 2)]
)
def test_each_row_of_a_resume_decides_which_clock_it_uses(tmp_path, laws):
    """A run can switch the tidal heat of the orbit step on and off at each restart. A row with
    the law belongs to the SPIDER state of its own, earlier time. A row without it has a time of
    0 yr and belongs to the state of the model time."""
    data = tmp_path / 'data'
    data.mkdir()
    times = 1000.0 + 100 * np.arange(len(laws))
    laws = np.array(laws, dtype=float)
    own_clock = laws > 0
    states = times - 50 * own_clock
    for state in (0.0, *states):
        _write_spider_json(str(data / f'{state:.0f}.json'), state)
    _write_valid_nc(str(data / (format_subyear_time(times[0]) + '_atm.nc')))
    for time in times[1:]:
        _write_corrupt_nc(str(data / (format_subyear_time(time) + '_atm.nc')))
    table = _hf_times(times).assign(ps0d_law=laws, ps0d_time_yr=states * own_clock)
    out, dropped = select_resumable_snapshot(str(tmp_path), table, interior_module='spider')
    assert out['Time'].tolist() == [1000.0] and dropped == times[1:].tolist()
    # SPIDER starts from the largest name
    assert max(int(p.stem) for p in data.glob('*.json')) == states[0]


@pytest.mark.unit
@pytest.mark.parametrize('law', [None, 0.0, 2.0])
def test_a_resume_sets_aside_a_spider_state_that_no_row_records(tmp_path, law):
    """A run that ends before it writes its row leaves a later, readable state. SPIDER starts
    from the largest name, so it would run ahead of the orbit of the last row."""
    data = tmp_path / 'data'
    data.mkdir()
    for time in (900.0, 1000.0, 1050.0):
        _write_spider_json(str(data / f'{time:.0f}.json'), time)
    _write_valid_nc(str(data / (format_subyear_time(1000.0) + '_atm.nc')))
    table = _hf_times([900.0, 1000.0])
    if law is not None:
        table = table.assign(ps0d_law=law, ps0d_time_yr=table['Time'] * (law > 0))
    out, dropped = select_resumable_snapshot(str(tmp_path), table, interior_module='spider')
    assert out['Time'].tolist() == [900.0, 1000.0] and dropped == []
    names = sorted(p.name for p in data.glob('*.json*'))
    assert names == ['1000.json', '1050.json.incomplete', '900.json']


@pytest.mark.unit
def test_a_resume_keeps_the_rows_of_a_spider_that_never_advanced(tmp_path):
    """After a failed first solve SPIDER is still at 0 yr, and the later rows are valid."""
    data = tmp_path / 'data'
    data.mkdir()
    _write_spider_json(str(data / '0.json'), 0.0)
    times = [0.0, 1.0, 2.0]
    for time in times:
        _write_valid_nc(str(data / (format_subyear_time(time) + '_atm.nc')))
    table = _hf_times(times).assign(ps0d_law=2.0, ps0d_time_yr=0.0)
    out, dropped = select_resumable_snapshot(str(tmp_path), table, interior_module='spider')
    assert out['Time'].tolist() == times and dropped == []
    assert [p.name for p in data.glob('*.json*')] == ['0.json']


@pytest.mark.unit
@pytest.mark.parametrize('age', [0.0, 1.0, 1000.25, 1e9, 4.5e9])
def test_an_exact_snapshot_match_allows_one_rounding_unit(tmp_path, age):
    """The strict comparison holds at any age, and needs a recorded time."""
    path = str(tmp_path / 'a.json')
    unit = np.spacing(age)
    for time, match in [
        (age, True),
        (age + unit, True),
        (age + 2 * unit, False),
        (age - 2 * unit, False),
        (None, False),
    ]:
        _write_spider_json(path, time)
        assert _snapshot_belongs_to(path, age, exact=True) == match
    _write_spider_json(path, 'nan')
    assert not _snapshot_belongs_to(path, age, exact=True)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('module', 'rows', 'snaps', 'kept'),
    [
        ('aragog', (1.0, 2.0), (1.0, 2.0), 2.0),
        ('aragog', (1.0, 2.0), (1.0,), 1.0),
        ('spider', (1.2, 2.2), (1.2, 2.2), 1.2),
    ],
)
def test_a_run_stopped_with_status_19_resumes_from_a_row_with_a_snapshot(
    tmp_path, monkeypatch, module, rows, snaps, kept
):
    """After the status 19 stop of the step at 2.4 yr, the resume walk keeps the last row with
    a snapshot of its own time. With Aragog the snapshot of the dropped step is moved aside:
    the last row is kept, or the row before when the last row wrote no interior snapshot.
    With SPIDER the dropped step wrote over 2.json, so the row before is kept."""
    import proteus.utils.terminate as terminate
    from proteus.outgas.common import OxygenTraceSpent

    data = tmp_path / 'data'
    data.mkdir()
    for t in (*snaps, 2.4):
        if module == 'aragog':
            _write_timed_nc(str(data / (format_subyear_time(t) + '_int.nc')), t)
        else:
            _write_spider_json(str(data / ('%.0f.json' % t)), t)
    for t in rows:
        _write_valid_nc(str(data / (format_subyear_time(t) + '_atm.nc')))
    handler = types.SimpleNamespace(
        config=types.SimpleNamespace(interior_energetics=types.SimpleNamespace(module=module)),
        hf_all=_hf_times(rows),
        hf_row={'Time': 2.4},
        directories={'output': str(tmp_path), 'output/data': str(data)},
        finished_prev=False,
        finished_both=False,
    )
    monkeypatch.setattr(terminate, 'UpdateStatusfile', lambda *a: None)
    terminate.stop_o_trace_spent(handler, OxygenTraceSpent(9.99e5, 1e6))
    out, _ = select_resumable_snapshot(str(tmp_path), handler.hf_all, interior_module=module)
    assert out.iloc[-1]['Time'] == kept
    assert (module == 'aragog') == (data / '2p400_int.nc.incomplete').exists()


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_gravity_check_accepts_the_newtonian_column_and_an_all_zero_row():
    """A row with gravity = G M_int / R_int^2 passes, and so does the all-zero row before the IC."""
    from proteus.utils.constants import M_earth, R_earth, const_G
    from proteus.utils.coupler import ZeroHelpfileRow, assert_gravity_follows_mass

    row = {'M_int': M_earth, 'R_int': R_earth, 'gravity': const_G * M_earth / R_earth**2}
    assert assert_gravity_follows_mass(row) is None
    assert assert_gravity_follows_mass({**row, 'gravity': row['gravity'] * (1 + 5e-10)}) is None
    assert 9.6 < row['gravity'] < 10.0  # Earth scale, not a vacuous pass
    zero = ZeroHelpfileRow()
    assert (zero['gravity'], zero['M_int'], zero['R_int']) == (0.0, 0.0, 0.0)
    assert assert_gravity_follows_mass(zero) is None


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'field, factor',
    [
        ('gravity', 1 + 6.7e-4),
        ('gravity', 1 + 2e-9),
        ('gravity', float('nan')),
        ('gravity', float('inf')),
        ('M_int', float('nan')),
        ('M_int', float('inf')),
        ('gravity+M_int', float('inf')),
        ('R_int', 0.0),
        ('gravity', -1.0),
    ],
    ids=[
        'lagging_mass',
        'just_above_tolerance',
        'nan_gravity',
        'inf_gravity',
        'nan_mass',
        'inf_mass',
        'inf_gravity_and_mass',
        'zero_radius',
        'sign',
    ],
)
def test_gravity_check_rejects_a_column_that_does_not_follow_mass_or_radius(field, factor):
    """A column off by 6.7e-4 (the mass step of the run_interior gravity test), a non-finite
    gravity or mass, both infinite, a zero radius or a flipped sign raises and names the
    three values."""
    from proteus.utils.constants import const_G
    from proteus.utils.coupler import assert_gravity_follows_mass

    M, R = 5.97e24, 6.371e6
    row = {'M_int': M, 'R_int': R, 'gravity': const_G * M / R**2}
    for name in field.split('+'):
        row[name] *= factor
    with pytest.raises(RuntimeError, match='without update_gravity') as err:
        assert_gravity_follows_mass(row)
    assert f'R_int={row["R_int"]!r}' in str(err.value)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_gravity_check_tolerance_separates_round_off_from_a_lag():
    """Hypothesis over planets of 0.01 to 20 Earth masses and 0.2 to 4 Earth radii: a relative
    error of the column up to 1e-10 passes, one of 1e-8 or more raises."""
    pytest.importorskip('hypothesis')
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from proteus.utils.constants import const_G
    from proteus.utils.coupler import assert_gravity_follows_mass

    seen = {'passed': 0, 'raised': 0}

    @settings(max_examples=200, deadline=None)
    @given(
        m=st.floats(6e22, 1.2e26),
        r=st.floats(1.3e6, 2.6e7),
        small=st.floats(-1e-10, 1e-10),
        big=st.floats(1e-8, 1.0),
        sign=st.sampled_from([-1.0, 1.0]),
    )
    def _check(m, r, small, big, sign):
        g = const_G * m / r**2
        assert_gravity_follows_mass({'M_int': m, 'R_int': r, 'gravity': g * (1 + small)})
        seen['passed'] += 1
        with pytest.raises(RuntimeError):
            assert_gravity_follows_mass(
                {'M_int': m, 'R_int': r, 'gravity': g * (1 + sign * big)}
            )
        seen['raised'] += 1

    _check()
    assert seen['passed'] == seen['raised']
    assert seen['passed'] >= 50  # Hypothesis ran the examples, not a vacuous pass


def test_the_floor_ledger_is_restored_on_resume(tmp_path_factory):
    """A resumed run reads <E>_kg_floor_deleted and esc_kg_floor_deleted back from its
    helpfile; a helpfile written before the columns resumes with them at 0."""
    pytest.importorskip('hypothesis')
    import pandas as pd
    from hypothesis import example, given, settings
    from hypothesis import strategies as st

    from proteus.utils.coupler import GetHelpfileKeys, ReadHelpfileFromCSV, ZeroHelpfileRow

    @settings(max_examples=40, deadline=None, derandomize=True)
    @given(booked=st.floats(min_value=0.0, max_value=1e22), older=st.booleans())
    @example(booked=0.0, older=False)
    @example(booked=9.201782685508326e15, older=True)
    def check(booked, older):
        out = tmp_path_factory.mktemp('resume')
        row = ZeroHelpfileRow()
        row['O_kg_floor_deleted'] = row['S_kg_floor_deleted'] = booked
        row['esc_kg_floor_deleted'] = 2.0 * booked
        if older:
            for e in 'HOCNS':
                del row[f'{e}_kg_floor_deleted']
            del row['esc_kg_floor_deleted']
        pd.DataFrame([row]).to_csv(out / 'runtime_helpfile.csv', sep='\t', index=False)

        loaded = ReadHelpfileFromCSV(str(out)).iloc[-1]
        expect = 0.0 if older else booked
        assert loaded['O_kg_floor_deleted'] == pytest.approx(expect, rel=1e-15, abs=0.0)
        assert loaded['S_kg_floor_deleted'] == pytest.approx(expect, rel=1e-15, abs=0.0)
        assert loaded['H_kg_floor_deleted'] == 0.0
        assert loaded['esc_kg_floor_deleted'] == pytest.approx(2.0 * expect, rel=1e-15, abs=0.0)
        assert set(ReadHelpfileFromCSV(str(out)).columns) == set(GetHelpfileKeys())

    check()


@pytest.mark.unit
def test_a_file_at_the_kept_time_stays(tmp_path):
    """set_aside_after moves only files after the kept time; one at that time stays, also
    when it is not among the kept names."""
    from proteus.utils.coupler import set_aside_after

    for t in (2, 3):
        (tmp_path / f'{t}.sflux').write_text(str(t))
    set_aside_after(str(tmp_path), 2.0, '.sflux')
    assert sorted(f.name for f in tmp_path.iterdir()) == ['2.sflux', '3.sflux.incomplete']
    assert (tmp_path / '2.sflux').read_text() == '2'


@pytest.mark.parametrize('key', ['dt_hysteresis_remaining', 'escape_dt_limit'])
def test_helpfile_without_timestep_state_warns_once(tmp_path, caplog, key):
    """An absent controller column starts at zero on every possible resume row."""
    from proteus.utils.coupler import ReadHelpfileFromCSV

    row = ZeroHelpfileRow()
    row.pop(key, None)
    pd.DataFrame([row, row]).to_csv(tmp_path / 'runtime_helpfile.csv', sep='\t', index=False)
    with caplog.at_level(logging.WARNING):
        loaded = ReadHelpfileFromCSV(str(tmp_path))
    assert loaded[key].tolist() == [0, 0]
    assert len([r for r in caplog.records if key in r.getMessage()]) == 1
