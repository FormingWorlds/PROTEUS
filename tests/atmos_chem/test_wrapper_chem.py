"""Unit tests for ``proteus.atmos_chem.wrapper``.

Exercises ``run_chemistry``, which post-processes the snapshots set by
``atmos_chem.times`` with the configured chemistry backend after the
simulation, whatever ``atmos_chem.mode`` is.

Invariants tested:
  - Guard: no module returns None without touching the output folder
  - Error contract: unknown module raises ValueError and records status 20
  - Sequence: snapshots run in ascending time, and each run gets the
    helpfile row of its time; the VULCAN runs of one call share one
    network-compilation state
  - Output: the last snapshot is copied to '<module>.csv'
  - Error contract: a failed snapshot raises RuntimeError and stops the
    sequence; the earlier results stay, and no '<module>.csv' is written
  - Desiccation: snapshots without an atmosphere (P_surf <= 0 or NaN) are
    left out; with none left, nothing runs
  - The offchem folder is cleared once, at the start
  - One network: a stored VULCAN result of another network stops the call before the
    folder is cleared, unless this call computes that time again
  - The real dummy backend gives mixing ratios that sum to 1 on every level

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from proteus.atmos_chem.common import chem_csv_name
from proteus.atmos_chem.dummy import _ALL_SPECIES
from proteus.atmos_chem.vulcan_network import stored_networks
from proteus.atmos_chem.wrapper import run_chemistry
from proteus.utils.helper import format_subyear_time
from tests.helpers._vulcan_netcdf import write_network_result

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _make_config(module: str | None = 'dummy', times='end') -> MagicMock:
    """Build a minimal mock config for run_chemistry."""
    config = MagicMock()
    config.atmos_chem.module = module
    config.atmos_chem.times = times
    config.atmos_chem.vulcan.network = 'SNCHO'
    config.atmos_chem.photo_on = True
    config.atmos_clim.p_top = 1e-6  # bar, read by the dummy backend
    return config


def _dirs(tmp_path) -> dict:
    """Output directories as PROTEUS sets them up."""
    return {'output': str(tmp_path), 'output/offchem': str(tmp_path / 'offchem')}


def _helpfile(times) -> pd.DataFrame:
    """Helpfile rows with a physically plausible surface state at each time [yr].

    T_surf falls with time, so each row is told apart by its temperature.
    """
    n = len(times)
    return pd.DataFrame(
        {
            'Time': times,
            'T_surf': np.linspace(3000.0, 1500.0, n),
            'P_surf': np.full(n, 100.0),  # bar
            'gravity': np.full(n, 9.81),
            'atm_kg_per_mol': np.full(n, 0.018),
            'H2O_vmr': np.full(n, 0.9),
            'CO2_vmr': np.full(n, 0.1),
        }
    )


def _fake_backend(tmp_path, fail_at=()):
    """A backend that writes one CSV per snapshot, holding T_surf of its row.

    Returns False, writing nothing, at the times in `fail_at`.
    """
    calls = []

    def run(dirs, config, hf_row):
        calls.append((float(hf_row['Time']), float(hf_row['T_surf'])))
        if hf_row['Time'] in fail_at:
            return False
        os.makedirs(dirs['output/offchem'], exist_ok=True)
        fpath = os.path.join(
            dirs['output/offchem'], chem_csv_name(config.atmos_chem.module, hf_row['Time'])
        )
        pd.DataFrame({'tmp': [hf_row['T_surf']], 'p': [1.0e5]}).to_csv(
            fpath, sep='\t', index=False
        )
        return True

    return run, calls


# -----------------------------------------------------------------------
# Guards and error contract
# -----------------------------------------------------------------------


@pytest.mark.parametrize('module', [None, ''], ids=['module_none', 'module_empty'])
def test_run_chemistry_without_module_returns_none(tmp_path, module):
    """With no chemistry module, run_chemistry returns None and leaves the
    output folder alone: no offchem folder is created or cleared."""
    stale = tmp_path / 'offchem' / 'keep.csv'
    stale.parent.mkdir()
    stale.write_text('x')

    result = run_chemistry(_dirs(tmp_path), _make_config(module=module), _helpfile([0.0]))

    assert result is None
    assert stale.read_text() == 'x'


def test_run_chemistry_unknown_module_raises_and_records_status(tmp_path):
    """An unrecognised module raises ValueError naming it, records error
    status 20 in the run's status file, and runs nothing."""
    with pytest.raises(ValueError, match='nonexistent_chem'):
        run_chemistry(
            _dirs(tmp_path), _make_config(module='nonexistent_chem'), _helpfile([0.0])
        )
    status = (tmp_path / 'status').read_text()
    assert status.splitlines()[0].strip() == '20'
    assert not (tmp_path / 'offchem').exists()


# -----------------------------------------------------------------------
# Sequence of snapshots
# -----------------------------------------------------------------------


def test_run_chemistry_end_runs_the_backend_once(tmp_path):
    """times = 'end' runs the backend once, on the final helpfile row, and
    returns that result, also copied to '<module>.csv'."""
    run, calls = _fake_backend(tmp_path)
    hf_all = _helpfile([0.0, 10.0, 250.0])

    with patch('proteus.atmos_chem.dummy.run_dummy_chem', side_effect=run):
        result = run_chemistry(_dirs(tmp_path), _make_config(times='end'), hf_all)

    assert calls == [(250.0, pytest.approx(1500.0))]
    assert result['tmp'].iloc[0] == pytest.approx(1500.0)
    assert (tmp_path / 'offchem' / 'dummy.csv').exists()


def test_run_chemistry_all_runs_in_ascending_time(tmp_path):
    """times = 'all' runs every snapshot in ascending time, and each call gets
    the helpfile row of its own time, not the final one."""
    run, calls = _fake_backend(tmp_path)
    hf_all = _helpfile([0.0, 10.0, 250.0])  # T_surf 3000, 2250, 1500 K

    with patch('proteus.atmos_chem.dummy.run_dummy_chem', side_effect=run):
        run_chemistry(_dirs(tmp_path), _make_config(times='all'), hf_all)

    assert [c[0] for c in calls] == [0.0, 10.0, 250.0]
    assert [c[1] for c in calls] == pytest.approx([3000.0, 2250.0, 1500.0])


def test_run_chemistry_vulcan_compiles_the_network_on_the_first_snapshot_only(tmp_path):
    """Only the first VULCAN run of a call compiles the network: a failed run
    stops the sequence, so every later run follows a run that compiled it.
    A second call compiles it again, a call given network_compiled=True compiles it on
    no snapshot, and the dummy backend gets no such flag."""
    compiled = []

    def run(dirs, config, hf_row, **kwargs):
        compiled.append(kwargs)
        os.makedirs(dirs['output/offchem'], exist_ok=True)
        fpath = os.path.join(dirs['output/offchem'], chem_csv_name('vulcan', hf_row['Time']))
        pd.DataFrame({'tmp': [hf_row['T_surf']], 'p': [1.0e5]}).to_csv(
            fpath, sep='\t', index=False
        )
        return True

    config = _make_config(module='vulcan', times='all')
    with patch('proteus.atmos_chem.vulcan.run_vulcan', side_effect=run):
        run_chemistry(_dirs(tmp_path), config, _helpfile([0.0, 10.0, 250.0]))
        run_chemistry(_dirs(tmp_path), config, _helpfile([0.0, 10.0]))

    flags = [kw['network_compiled'] for kw in compiled]
    assert flags == [False, True, True, False, True]

    # With the network compiled before the call, as `proteus offchem --grid` does,
    # the first snapshot skips compiling too
    compiled.clear()
    with patch('proteus.atmos_chem.vulcan.run_vulcan', side_effect=run):
        run_chemistry(_dirs(tmp_path), config, _helpfile([0.0, 10.0]), network_compiled=True)
    assert [kw['network_compiled'] for kw in compiled] == [True, True]

    run_dummy, _ = _fake_backend(tmp_path)
    with patch('proteus.atmos_chem.dummy.run_dummy_chem', side_effect=run_dummy) as dummy:
        run_chemistry(_dirs(tmp_path), _make_config(times='all'), _helpfile([0.0, 10.0]))
    assert all(call.kwargs == {} for call in dummy.call_args_list)
    assert dummy.call_count == 2


def test_run_chemistry_keeps_the_results_of_one_network_in_a_run_folder(tmp_path):
    """A stored result of the 2024 network at 10 yr stops a call with the 2025 network at
    250 yr, before offchem is cleared or VULCAN runs; the same call at 10 and 250 yr
    replaces that result, so it runs both times."""
    (tmp_path / 'data').mkdir()
    write_network_result(tmp_path / 'data' / '10p000_chem.nc', 'SNCHO_photo_network.txt')
    old = tmp_path / 'offchem' / 'vulcan_10p000.csv'
    old.parent.mkdir()
    old.write_text('x')
    run, calls = _fake_backend(tmp_path)
    hf_all = _helpfile([0.0, 10.0, 250.0])

    with patch(
        'proteus.atmos_chem.vulcan.run_vulcan',
        side_effect=lambda dirs, config, row, network_compiled: run(dirs, config, row),
    ):
        with pytest.raises(ValueError, match="network = 'SNCHO_2024'"):
            run_chemistry(_dirs(tmp_path), _make_config('vulcan', [250.0]), hf_all)
        assert (calls, old.is_file()) == ([], True)
        run_chemistry(_dirs(tmp_path), _make_config('vulcan', [10.0, 250.0]), hf_all)

    assert [time for time, _ in calls] == [10.0, 250.0]


def test_the_same_call_finishes_a_change_of_network_that_failed_half_way(tmp_path):
    """A change from the 2024 to the 2025 network at 10 and 250 yr fails at 250 yr, so the
    folder holds both networks. A call at another time then stops and names no option, since
    none fits both results; the first call again replaces them all."""
    data = tmp_path / 'data'
    data.mkdir()
    for name in ('10p000_chem.nc', '250p000_chem.nc'):
        write_network_result(data / name, 'SNCHO_photo_network.txt')
    fail_at = [250.0]
    run, _ = _fake_backend(tmp_path, fail_at)

    def run_vulcan(dirs, config, row, network_compiled):
        if not run(dirs, config, row):
            return False
        name = f'{format_subyear_time(row["Time"])}_chem.nc'
        write_network_result(data / name, 'SNCHO_photo_network_2025.txt')
        return True

    def call(*times):
        run_chemistry(_dirs(tmp_path), _make_config('vulcan', list(times)), hf_all)

    hf_all = _helpfile([0.0, 10.0, 100.0, 250.0])
    with patch('proteus.atmos_chem.vulcan.run_vulcan', side_effect=run_vulcan):
        with pytest.raises(RuntimeError, match='failed at t=2.500e'):
            call(10.0, 250.0)
        assert len(set(stored_networks(str(data)).values())) == 2
        with pytest.raises(ValueError, match='from 2 networks') as err:
            call(100.0)
        assert 'network = ' not in str(err.value)
        fail_at.clear()
        call(10.0, 250.0)
    assert set(stored_networks(str(data)).values()) == {'SNCHO_photo_network_2025.txt'}


def test_run_chemistry_failed_snapshot_stops_the_sequence(tmp_path):
    """A snapshot whose backend fails raises RuntimeError naming the module
    and time, and the later snapshots do not run. The earlier result stays
    on disk, and no '<module>.csv' copy is written.

    The middle snapshot (10 yr) fails, so 250 yr must not run.
    """
    run, calls = _fake_backend(tmp_path, fail_at=(10.0,))
    hf_all = _helpfile([0.0, 10.0, 250.0])

    with patch('proteus.atmos_chem.dummy.run_dummy_chem', side_effect=run):
        with pytest.raises(RuntimeError, match=r'dummy chemistry failed at t=1\.000e\+01 yr'):
            run_chemistry(_dirs(tmp_path), _make_config(times='all'), hf_all)

    assert [c[0] for c in calls] == [0.0, 10.0]
    assert (tmp_path / 'offchem' / 'dummy_0p000.csv').exists()
    assert not (tmp_path / 'offchem' / 'dummy_250p000.csv').exists()
    assert not (tmp_path / 'offchem' / 'dummy.csv').exists()


def test_run_chemistry_leaves_out_snapshots_without_an_atmosphere(tmp_path):
    """Snapshots whose helpfile row has no atmosphere (P_surf <= 0, as after
    desiccation, or NaN) are left out; the others run, and the last of them
    is copied to '<module>.csv'.

    The rows at 10 yr (P_surf 0) and 250 yr (NaN) are left out, so the copy
    must come from 100 yr (T_surf 2000 K) and not the final 250 yr row.
    """
    run, calls = _fake_backend(tmp_path)
    hf_all = _helpfile([0.0, 10.0, 100.0, 250.0])  # T_surf 3000, 2500, 2000, 1500 K
    hf_all['P_surf'] = [100.0, 0.0, 50.0, np.nan]

    with patch('proteus.atmos_chem.dummy.run_dummy_chem', side_effect=run):
        result = run_chemistry(_dirs(tmp_path), _make_config(times='all'), hf_all)

    assert [c[0] for c in calls] == [0.0, 100.0]
    assert result['tmp'].iloc[0] == pytest.approx(2000.0)
    assert not (tmp_path / 'offchem' / 'dummy_10p000.csv').exists()


@pytest.mark.parametrize(
    ('climate', 'expected'),
    [('agni', [0.0, 250.0]), ('janus', [0.0, 100.0, 250.0])],
    ids=['agni-skips-transparent', 'janus-has-no-transparent-regime'],
)
def test_run_chemistry_leaves_out_transparent_agni_snapshots(
    tmp_path, caplog, climate, expected
):
    """With AGNI, a snapshot below `agni.psurf_thresh` (0.1 bar here) is the transparent
    column AGNI solves instead of the atmosphere, so it is left out with a warning: the
    row at 100 yr (0.05 bar) is skipped, the row at 250 yr (0.1 bar, at the threshold)
    runs. Other climate modules have no such regime and run every snapshot."""
    run, calls = _fake_backend(tmp_path)
    hf_all = _helpfile([0.0, 100.0, 250.0])
    hf_all['P_surf'] = [100.0, 0.05, 0.1]
    config = _make_config(times='all')
    config.atmos_clim.module = climate
    config.atmos_clim.agni.psurf_thresh = 0.1  # bar

    with (
        patch('proteus.atmos_chem.dummy.run_dummy_chem', side_effect=run),
        caplog.at_level('WARNING'),
    ):
        run_chemistry(_dirs(tmp_path), config, hf_all)

    assert [c[0] for c in calls] == expected
    assert ('transparent regime' in caplog.text) is (climate == 'agni')


def test_run_chemistry_all_snapshots_desiccated_runs_nothing(tmp_path):
    """When every snapshot is desiccated (P_surf = 0), run_chemistry returns
    None without calling the backend or writing '<module>.csv'."""
    run, calls = _fake_backend(tmp_path)
    hf_all = _helpfile([0.0, 10.0])
    hf_all['P_surf'] = 0.0

    with patch('proteus.atmos_chem.dummy.run_dummy_chem', side_effect=run):
        result = run_chemistry(_dirs(tmp_path), _make_config(times='all'), hf_all)

    assert result is None
    assert calls == []
    assert not (tmp_path / 'offchem' / 'dummy.csv').exists()


def test_run_chemistry_clears_offchem_once_at_the_start(tmp_path):
    """A file left in offchem by an earlier call is removed, while the files
    of this call's earlier snapshots survive its later ones."""
    stale = tmp_path / 'offchem' / 'dummy_999p000.csv'
    stale.parent.mkdir()
    stale.write_text('stale')
    run, _ = _fake_backend(tmp_path)

    with patch('proteus.atmos_chem.dummy.run_dummy_chem', side_effect=run):
        run_chemistry(_dirs(tmp_path), _make_config(times='all'), _helpfile([0.0, 10.0]))

    names = sorted(f.name for f in (tmp_path / 'offchem').iterdir())
    assert names == ['dummy.csv', 'dummy_0p000.csv', 'dummy_10p000.csv']
    assert not stale.exists()


# -----------------------------------------------------------------------
# Real dummy backend
# -----------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_run_chemistry_with_dummy_backend_at_listed_times(tmp_path):
    """With the real dummy backend and a list of times, each requested time
    maps to the nearest helpfile time (no atmosphere snapshots exist), the
    duplicates collapse, and the returned profile has positive pressures and
    mixing ratios summing to 1 on every level.

    Requests 4 and 6 yr both map to 5 yr; 90 yr maps to 100 yr.
    """
    hf_all = _helpfile([0.0, 5.0, 100.0])
    config = _make_config(times=[4.0, 6.0, 90.0])

    result = run_chemistry(_dirs(tmp_path), config, hf_all)

    names = sorted(f.name for f in (tmp_path / 'offchem').iterdir())
    assert names == ['dummy.csv', 'dummy_100p000.csv', 'dummy_5p000.csv']
    assert np.all(result['p'] > 0.0)
    vmr_sum = result[list(_ALL_SPECIES)].sum(axis=1).to_numpy()
    np.testing.assert_allclose(vmr_sum, 1.0, rtol=1e-6)  # file holds 9 significant digits
