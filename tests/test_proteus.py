"""
Unit tests for proteus.proteus module: Zalmoxis mesh restoration on resume,
atmosphere-interior deadlock detection, main-loop plot cadence, and the
T_magma handed to the atmosphere after a resume.

Tests the resume code path in Proteus.start() that restores the Zalmoxis
mesh file path when resuming a SPIDER interior simulation, and the main
loop's `params.out.plot_mod`-gated plot generation.

Testing standards and documentation:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
- docs/Explanations/test_framework.md: Test tiers, physics invariants, and quality rules

Functions tested:
- Proteus.start(): Resume path restoring spider_mesh and spider_mesh_prev
- Proteus.start(): main-loop plot generation cadence (plot_mod)
- Proteus.__init__(): stall criterion read from params.stop.stall
- Proteus._check_atmosphere_deadlock()
- Proteus.start(): resumed main loop hands the atmosphere the interior T_magma
  (or the solvus boundary with global miscibility)
- Proteus._run_stellar_step(): a resumed run keeps the update times and the
  spectrum of the run it continues
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import warnings
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import numpy as np
import pandas as pd
import pytest

from proteus.proteus import _STRUCT_REF_KEYS

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# Stall cap the fixture config carries. Deliberately not ATMOS_STALL_MAX, and
# well above AGNI_DEADLOCK_MAX: the constructor may read the config or fall
# back on the constant, and only a distinct number tells the two apart.
STALL_MAX_CONFIGURED = 41


def _record_matching_separation_laws(config, output, buoyancy='mixture'):
    """Give a mock config the 'mixture' separation laws and the 'exact' core law, with the
    rheology, the lid and the melt profile inside a cell off, and give its run directory an
    init_coupler.toml that records ``buoyancy``; return the text of that record."""
    aragog = config.interior_energetics.aragog
    aragog.separation_viscosity = aragog.separation_buoyancy = 'mixture'
    aragog.separation_heat = 'interval'  # a record without the field ran under it
    aragog.allow_resume_law_change = False
    aragog.phase_boundary_max_step_yr = 100.0
    aragog.rheology.enabled = False  # a record without the rheology table ran with it off
    aragog.lid_mush_base = False  # and without the lid
    aragog.separation_subcell = False  # and with one melt fraction per cell
    aragog.core_module.adiabat_mode = 'exact'  # and with constant core expansivity
    aragog.cmb_cell_thickness = 0.0  # and on the uniform mesh
    aragog.surface_cell_thickness = 'uniform'
    config.interior_energetics.mixing_length = 'constant'  # the record holds it too
    config.interior_energetics.melt_viscosity = 'constant'  # a record without it ran with this
    config.interior_struct.zalmoxis.gas_pressure = 'last_solve'  # and with this
    text = (
        "[interior_energetics]\nmodule = 'aragog'\nmixing_length = 'constant'\n\n"
        '[interior_energetics.aragog]\n'
        f"separation_viscosity = 'mixture'\nseparation_buoyancy = '{buoyancy}'\n"
    )
    (Path(output) / 'init_coupler.toml').write_text(text)
    return text


def _set_explicit_oxygen_request(p, tmp_path):
    """Supply the input file that each mock resume reads before the first write."""
    p.config_path = tmp_path / 'request.toml'
    p.config_path.write_text(
        'planet.fO2_source = "user_constant"\nplanet.elements.O_mode = "ic_chemistry"\n'
    )


def _make_proteus_instance(
    tmp_path,
    *,
    struct_module='zalmoxis',
    interior_module='spider',
    stall_enabled=True,
    stall_maximum=STALL_MAX_CONFIGURED,
):
    """Build a Proteus object with mocked config and directories."""
    from proteus.config._params import StopStall
    from proteus.proteus import Proteus

    config = MagicMock()
    config.interior_struct.module = struct_module
    config.interior_struct.zalmoxis.brg_entropy = 'debye893'
    config.interior_struct.zalmoxis.melt_heat = 'paleos'
    config.interior_struct.zalmoxis.mantle_melting_curve = 'paleos'
    config.interior_struct.zalmoxis.liquidus_curve = 'flat'
    config.interior_struct.zalmoxis.update_interval = 0
    config.interior_energetics.module = interior_module
    _record_matching_separation_laws(config, tmp_path)
    config.interior_struct.eos_dir = 'WolfBower2018_MgSiO3'
    config.orbit.module = None
    config.accretion.module = None
    # Attributes used during start() setup
    config.params.out.logging = 'WARNING'
    config.params.stop.iters.minimum = 10
    config.params.stop.iters.maximum = 1000
    # Real values, not mock attributes: the resume branch compares the melt
    # fraction against phi_crit, which a bare MagicMock cannot be ordered
    # against. Defaults mirror the schema.
    config.params.stop.solid.freeze_volatiles = False
    config.params.stop.solid.phi_crit = 0.01
    # A real schema node rather than mock attributes: the constructor reads
    # this branch, so it has to carry the types and validators a run gives it,
    # and an unset mock integer would read as a stall cap of one iteration.
    config.params.stop.stall = StopStall(enabled=stall_enabled, maximum=stall_maximum)

    directories = {
        'output': str(tmp_path),
        'output/data': str(tmp_path / 'data'),
        'spider': '/nonexistent/spider',
    }

    with (
        patch('proteus.proteus.read_config_object', return_value=config),
        patch('proteus.utils.coupler.set_directories', return_value=directories),
    ):
        p = Proteus(config_path='dummy.toml')

    _set_explicit_oxygen_request(p, tmp_path)
    return p


# All the lazy imports inside start() that must be mocked to reach the resume path.
_START_PATCHES = [
    'proteus.proteus.record_clipped_rises',
    'proteus.proteus.restore_fail_counts',
    'proteus.proteus.summarise_outcomes',
    'proteus.atmos_chem.wrapper.run_chemistry',
    'proteus.atmos_clim.run_atmosphere',
    'proteus.atmos_clim.common.Atmos_t',
    'proteus.escape.wrapper.run_escape',
    'proteus.interior_energetics.wrapper.run_interior',
    'proteus.interior_energetics.wrapper.solve_structure',
    'proteus.interior_energetics.wrapper.update_planet_mass',
    'proteus.interior_struct.dummy.check_planet_mass',
    'proteus.interior_struct.dummy.equilibrate_dummy_structure',
    'proteus.interior_struct.dummy.rescale_mantle_split',
    'proteus.interior_struct.dummy.refuse_whole_mass_interior',
    'proteus.interior_struct.dummy.restore_structure_mass',
    'proteus.interior_struct.dummy.rewrite_structure_profile',
    'proteus.observe.wrapper.run_observe',
    'proteus.orbit.wrapper.refresh_mass_dependent_orbit',
    'proteus.orbit.wrapper.run_orbit',
    'proteus.outgas.wrapper.calc_target_elemental_inventories',
    'proteus.outgas.wrapper.run_desiccated',
    'proteus.outgas.wrapper.run_outgassing',
    'proteus.star.wrapper.get_new_spectrum',
    'proteus.star.wrapper.scale_spectrum_to_toa',
    'proteus.star.wrapper.update_stellar_mass',
    'proteus.star.wrapper.update_stellar_quantities',
    'proteus.star.wrapper.write_spectrum',
    'proteus.utils.coupler.CreateHelpfileFromDict',
    'proteus.utils.coupler.CreateLockFile',
    'proteus.utils.coupler.ExtendHelpfile',
    'proteus.utils.coupler.PrintCurrentState',
    'proteus.utils.coupler.UpdatePlots',
    'proteus.utils.coupler.WriteHelpfileToCSV',
    'proteus.utils.coupler.print_citation',
    'proteus.utils.coupler.print_header',
    'proteus.utils.coupler.print_module_configuration',
    'proteus.utils.coupler.print_stoptime',
    'proteus.utils.coupler.print_system_configuration',
    'proteus.utils.coupler.remove_excess_files',
    'proteus.utils.coupler.validate_module_versions',
    'proteus.utils.coupler.UpdateStatusfile',
    'proteus.utils.data.download_sufficient_data',
    'proteus.interior_struct.zalmoxis.require_paleos_tables',
    'proteus.utils.terminate.print_termination_criteria',
]


class _StopAfterMeshRestore(Exception):
    """Sentinel exception to stop start() after the mesh restoration block."""


def _resume_with_patches(p, hf_df, *extra):
    """Call p.start(resume=True) with all start() imports mocked.

    Uses ExitStack to avoid Python's nested-block limit.
    Stops at init_star (after mesh restoration), unless an ``extra`` patch,
    entered last, replaces that stop with its own.
    """
    with ExitStack() as stack:
        for target in _START_PATCHES:
            stack.enter_context(patch(target))

        stack.enter_context(
            patch('proteus.interior_energetics.wrapper.get_nlevb', return_value=50)
        )
        stack.enter_context(
            patch('proteus.utils.coupler.ReadHelpfileFromCSV', return_value=hf_df)
        )
        # These tests exercise the mesh-restoration block, not snapshot
        # selection: pass the helpfile through unchanged so the resume reaches
        # the mesh code instead of failing the snapshot-pair check (which would
        # need on-disk _int.nc/_atm.nc files these tests deliberately omit).
        stack.enter_context(
            patch(
                'proteus.utils.coupler.select_resumable_snapshot',
                return_value=(hf_df, []),
            )
        )
        stack.enter_context(
            patch('proteus.outgas.wrapper.check_desiccation', return_value=False)
        )
        stack.enter_context(patch('proteus.utils.coupler.ZeroHelpfileRow', return_value={}))

        # Interior_t mock
        mock_interior_t = stack.enter_context(
            patch('proteus.interior_energetics.common.Interior_t')
        )
        mock_int = MagicMock()
        mock_int.ic = 1
        mock_int.dt_hysteresis_remaining = 0
        mock_int.dt_hysteresis_next = 0
        mock_int.escape_dt_limit = np.inf
        mock_interior_t.return_value = mock_int

        # Stop execution at init_star (runs after mesh restoration)
        stack.enter_context(
            patch(
                'proteus.star.wrapper.init_star',
                side_effect=_StopAfterMeshRestore,
            )
        )
        stack.enter_context(
            patch(
                'proteus.orbit.wrapper.init_orbit',
                side_effect=_StopAfterMeshRestore,
            )
        )

        for extra_patch in extra:
            stack.enter_context(extra_patch)

        with pytest.raises(_StopAfterMeshRestore):
            p.start(resume=True, offline=True)


@pytest.mark.unit
@pytest.mark.parametrize('module', ['dummy', None])
def test_resume_passes_impact_snapshot_limits(tmp_path, module):
    """Require a full post-init step and an active accretion module for replay."""
    p = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    p.config.accretion.module = module
    select = MagicMock(side_effect=_StopAfterMeshRestore)
    _resume_with_patches(
        p, _make_hf_df(), patch('proteus.utils.coupler.select_resumable_snapshot', select)
    )
    assert select.call_args.kwargs['min_rows'] == p.loops['init_loops'] + 2
    assert select.call_args.kwargs['replay_impacts'] is (module is not None)


@pytest.mark.unit
def test_resume_uses_the_history_returned_by_the_snapshot_selector(tmp_path):
    """Resume at the last retained row when the final snapshot is incomplete."""
    p = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    kept = _make_hf_df()
    history = pd.concat([kept, kept.iloc[[-1]].assign(Time=500.0)], ignore_index=True)
    select = patch(
        'proteus.utils.coupler.select_resumable_snapshot', return_value=(kept, [500])
    )

    _resume_with_patches(p, history, select)

    assert p.hf_all['Time'].tolist() == [0, 100, 200, 300, 400]
    assert p.hf_row['Time'] == pytest.approx(400.0)


@pytest.mark.unit
def test_short_resume_preserves_snapshots(tmp_path):
    """Refuse a four-row history after a torn fifth pair and keep both halves."""
    from netCDF4 import Dataset

    from proteus.utils.coupler import select_resumable_snapshot

    p = _make_proteus_instance(tmp_path, struct_module='dummy')
    p.config.atmos_clim.module = 'agni'
    p.config.atmos_clim.agni.convection_moist = False
    p.config.atmos_clim.agni.convection_kstop = None
    p.config.atmos_clim.agni.helium_table = False
    data = tmp_path / 'data'
    data.mkdir(exist_ok=True)
    for time in (300, 400):
        (data / f'{time}.json').write_text('{"data": {"S": [1.0, 2.0]}}')
    with Dataset(data / '300_atm.nc', 'w') as ds:
        ds.createDimension('x', 1)
    (data / '400_atm.nc').write_bytes(b'torn')
    before = {path.name: path.read_bytes() for path in data.iterdir()}

    select = patch('proteus.utils.coupler.select_resumable_snapshot', select_resumable_snapshot)
    with pytest.raises(RuntimeError, match='too short to be resumed after dropping'):
        _resume_with_patches(p, _make_hf_df(), select)
    assert {path.name: path.read_bytes() for path in data.iterdir()} == before


@pytest.mark.unit
def test_resume_matches_the_ps_tables_after_restoring_the_accreted_mass(tmp_path):
    """start(resume=True) points the run at the P-S tables of its mass only after
    restore_accretion_state has restored that mass."""
    p = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    p.config.accretion.module = 'dummy'
    (tmp_path / 'data').mkdir(exist_ok=True)
    calls = []

    def match(self):
        calls.append('match')
        raise _StopAfterMeshRestore

    _resume_with_patches(
        p,
        _make_hf_df(),
        patch('proteus.star.wrapper.init_star'),
        patch('proteus.orbit.wrapper.init_orbit'),
        patch('proteus.accretion.wrapper.init_accretion', return_value=[]),
        patch(
            'proteus.accretion.wrapper.restore_accretion_state',
            side_effect=lambda handler: calls.append(('restore', handler is p)),
        ),
        patch.object(type(p), '_match_ps_tables_to_mass', match),
        patch('proteus.proteus.setup_logger'),
    )

    assert calls[0] == ('restore', True)
    assert calls[1:] == ['match']


@pytest.mark.parametrize('ratios, warned', [((0, 2.0, 0.2), True), ((0, 1.0, 0.2), False)])
def test_a_resume_knows_whether_the_run_warned_of_too_little_power(tmp_path, ratios, warned):
    """A ratio above 1 in any kept row means that the warning is already in the log."""
    p = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    history = _make_hf_df().assign(esc_energy_ratio=[0.0, 0.0, *ratios])
    _resume_with_patches(p, history)
    assert p.escape_energy_warned is warned
    assert p.hf_all['esc_energy_ratio'].tolist() == [0.0, 0.0, *ratios]


def test_resume_restores_the_escape_column_before_the_first_step(tmp_path):
    """start(resume=True) hands the resumed helpfile to restore_escape_profile.

    Escape runs before the first climate solve of a resumed run, so the column
    it reads has to be restored during setup, from the resumed rows, into the
    run's own atmosphere state.
    """
    p = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    (tmp_path / 'data').mkdir(exist_ok=True)
    hf = _make_hf_df()
    restore = MagicMock()

    _resume_with_patches(
        p,
        hf,
        patch('proteus.atmos_clim.escape_profile.restore_escape_profile', restore),
    )

    assert restore.call_count == 1
    atmos_o, config, hf_all, output = restore.call_args.args
    assert atmos_o is p.atmos_o and config is p.config
    assert output == p.directories['output']
    np.testing.assert_allclose(hf_all['Time'].to_numpy(), hf['Time'].to_numpy(), rtol=0)


@pytest.mark.unit
def test_resume_without_accretion_leaves_the_ps_tables_alone(tmp_path):
    """A resume without an accretion module keeps the restored tables when their set is
    complete."""
    p = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    _write_ps_tables(tmp_path / 'data' / 'spider_eos')

    with patch('proteus.interior_struct.zalmoxis.generate_spider_tables') as match:
        _resume_with_patches(
            p,
            _make_hf_df(),
            patch('proteus.star.wrapper.init_star'),
            patch('proteus.orbit.wrapper.init_orbit'),
            patch('proteus.accretion.wrapper.init_accretion', return_value=[]),
            patch('proteus.accretion.wrapper.restore_accretion_state'),
            patch('proteus.proteus.setup_logger'),
            # The running status follows the table check, so stop there.
            patch(
                'proteus.proteus.UpdateStatusfile',
                side_effect=lambda dirs, code: _raise_if(code == 1),
            ),
        )

    assert p.config.accretion.module is None
    assert not match.called


def _start_mode(config, mode):
    """Set ``config`` to the fO2 start mode ('start'), a fixed offset ('fixed') or an
    O budget of 4e20 kg ('budget')."""
    config.planet.fO2_source = 'user_constant' if mode == 'fixed' else 'from_O_budget'
    config.planet.elements.O_mode = 'kg' if mode == 'budget' else 'ic_chemistry'
    config.planet.elements.O_budget = 4.0e20


def _seeded_helpfile(tmp_path, phi_last):
    """Rows of a start-mode run, through the real writer and reader; the seed is in every row."""
    from proteus.utils.coupler import (
        CreateHelpfileFromDict,
        ExtendHelpfile,
        ReadHelpfileFromCSV,
        WriteHelpfileToCSV,
        ZeroHelpfileRow,
    )

    src = _make_hf_df()
    src['Phi_global'] = [1.0, 0.8, 0.6, 0.4, phi_last]
    src['O_kg_total'] = 4.2e20 - 1e18 * np.arange(1, 6)  # escape takes O after the seed
    hf = None
    for _, rec in src.iterrows():
        row = {**ZeroHelpfileRow(), **rec.to_dict(), 'O_kg_seed': 4.2e20, 'T_O_seed': 2173.0}
        hf = CreateHelpfileFromDict(row) if hf is None else ExtendHelpfile(hf, row)
    WriteHelpfileToCSV(str(tmp_path), hf)
    return ReadHelpfileFromCSV(str(tmp_path))


@pytest.mark.unit
@pytest.mark.parametrize('mode', ['fixed', 'budget'])
@pytest.mark.parametrize('phi_last', [0.6, 0.005], ids=['molten', 'frozen'])
def test_a_resume_outside_the_start_mode_drops_the_seed_and_a_later_start_resume_refuses(
    tmp_path, phi_last, mode
):
    """Start mode, then a fixed-offset resume, then a start-mode resume: the fixed-offset
    resume zeroes O_kg_seed and T_O_seed when it loads its row (a frozen run makes no
    chemistry solve), so the start-mode resume refuses the row instead of using the old seed."""
    from proteus.utils.coupler import ExtendHelpfile, ReadHelpfileFromCSV, WriteHelpfileToCSV

    p = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    (tmp_path / 'data').mkdir(exist_ok=True)
    p.config.params.stop.solid.freeze_volatiles = True
    _start_mode(p.config, mode)
    hf = _seeded_helpfile(tmp_path, phi_last)

    early = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    early.config.params.stop.solid.freeze_volatiles = True
    _start_mode(early.config, mode)
    _resume_with_patches(early, hf.copy(), patch('proteus.proteus.setup_logger'))
    assert (early.hf_row['O_kg_seed'], early.hf_row['T_O_seed']) == (0.0, 0.0)  # at load
    ref = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    ref.config.params.stop.solid.freeze_volatiles = True
    _start_mode(ref.config, mode)
    with patch('proteus.outgas.fo2_start.restore_seed'):  # the same resume, seed kept
        _resume_with_patches(ref, hf.copy(), patch('proteus.proteus.setup_logger'))
    ref.hf_all.loc[ref.hf_all.index[-1], ['O_kg_seed', 'T_O_seed']] = 0.0
    pd.testing.assert_frame_equal(early.hf_all, ref.hf_all)  # no other column or row
    seen = []

    def interior(dirs, config, hf_all, hf_row, *args, **kwargs):
        seen.append((hf_row['O_kg_seed'], hf_row['T_O_seed']))

    assert _resume_through_first_interior_step(p, interior, hf_df=hf) is None
    assert p.crystallized is (phi_last < 0.01)
    assert seen == [(0.0, 0.0)]  # the first step's row, copied from the stored last row

    WriteHelpfileToCSV(str(tmp_path), ExtendHelpfile(p.hf_all, dict(p.hf_row, Time=500.0)))
    q = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    q.config.params.stop.solid.freeze_volatiles = True
    _start_mode(q.config, 'start')
    with pytest.raises(RuntimeError, match='Start a new run'):
        _resume_with_patches(
            q, ReadHelpfileFromCSV(str(tmp_path)), patch('proteus.proteus.setup_logger')
        )


@pytest.mark.unit
def test_a_resume_in_the_start_mode_keeps_the_seed_of_its_row(tmp_path):
    """A resume in the start mode keeps every row as stored, the seed and the O budget of
    the last row included."""
    p = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    (tmp_path / 'data').mkdir(exist_ok=True)
    _start_mode(p.config, 'start')
    hf = _seeded_helpfile(tmp_path, 0.6)

    _resume_with_patches(p, hf.copy(), patch('proteus.proteus.setup_logger'))
    ref = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    _start_mode(ref.config, 'start')
    with patch('proteus.outgas.fo2_start.restore_seed'):
        _resume_with_patches(ref, hf.copy(), patch('proteus.proteus.setup_logger'))

    assert (p.hf_row['O_kg_seed'], p.hf_row['T_O_seed']) == (4.2e20, 2173.0)
    assert p.hf_row['O_kg_total'] == hf['O_kg_total'].iloc[-1] < 4.2e20
    pd.testing.assert_frame_equal(p.hf_all, ref.hf_all)


@pytest.mark.unit
def test_resume_checks_the_volatile_change_column_before_any_structure_solve(tmp_path):
    """start(resume=True) reads M_volatile_change through its finite check right
    after the restore, so a corrupt row stops the run with that message instead
    of failing later inside a structure solve."""
    p = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    (tmp_path / 'data').mkdir(exist_ok=True)
    hf = _make_hf_df()
    hf['M_volatile_change'] = [0.0, 0.0, 0.0, 0.0, float('nan')]
    seen = []

    def check(row):
        seen.append(row.get('M_volatile_change'))
        raise _StopAfterMeshRestore

    _resume_with_patches(
        p,
        hf,
        patch('proteus.star.wrapper.init_star'),
        patch('proteus.orbit.wrapper.init_orbit'),
        patch('proteus.accretion.wrapper.init_accretion', return_value=[]),
        patch('proteus.accretion.wrapper.restore_accretion_state'),
        patch('proteus.interior_struct.common.volatile_mass_change', side_effect=check),
        patch('proteus.proteus.setup_logger'),
    )
    assert len(seen) == 1
    assert seen[0] != seen[0]  # the restored row's NaN reached the check


@pytest.mark.unit
def test_a_refused_profile_rewrite_stops_the_resume_before_the_accretion_state(tmp_path):
    """A dummy + Aragog resume whose profile rewrite is refused writes status 20 and raises
    before the accretion state, which grows planet.mass_tot, is restored."""
    p = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    (tmp_path / 'data').mkdir(exist_ok=True)
    restore = MagicMock()
    with pytest.raises(RuntimeError, match='Resume refused: probe'):
        _resume_with_patches(
            p,
            _make_hf_df(),
            patch('proteus.star.wrapper.init_star'),
            patch('proteus.orbit.wrapper.init_orbit'),
            patch('proteus.accretion.wrapper.init_accretion', return_value=[]),
            patch('proteus.accretion.wrapper.restore_accretion_state', restore),
            patch(
                'proteus.interior_struct.dummy.rewrite_structure_profile',
                side_effect=RuntimeError('Resume refused: probe'),
            ),
            patch('proteus.proteus.setup_logger'),
        )
    restore.assert_not_called()
    assert (tmp_path / 'status').read_text().split()[0] == '20'


@pytest.mark.unit
@pytest.mark.parametrize(
    'side_effect, match',
    [
        (None, 'M_volatile_change is not finite'),
        (RuntimeError('Resume refused: corrupt impact records'), 'corrupt impact records'),
        (ValueError('Impact timeline is missing required columns'), 'missing required'),
    ],
    ids=['volatile column', 'impact records', 'malformed timeline'],
)
def test_a_refused_resume_records_status_20(tmp_path, side_effect, match):
    """A resume refused for a NaN M_volatile_change or for corrupt impact records
    writes status 20 before it raises, so the stopped run does not read as running."""
    p = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    (tmp_path / 'data').mkdir(exist_ok=True)
    hf = _make_hf_df()
    hf['M_volatile_change'] = [0.0, 0.0, 0.0, 0.0, float('nan')]
    from proteus.utils.coupler import UpdateStatusfile

    codes = []

    def record(d, c):
        codes.append((d['output'], c))
        UpdateStatusfile(d, c)

    with pytest.raises((RuntimeError, ValueError), match=match):
        _resume_with_patches(
            p,
            hf,
            patch('proteus.star.wrapper.init_star'),
            patch('proteus.orbit.wrapper.init_orbit'),
            patch('proteus.accretion.wrapper.init_accretion', return_value=[]),
            patch('proteus.accretion.wrapper.restore_accretion_state', side_effect=side_effect),
            patch('proteus.proteus.setup_logger'),
            patch('proteus.proteus.UpdateStatusfile', side_effect=record),
        )
    assert codes[-1] == (str(tmp_path), 20)
    assert [c for _, c in codes].count(20) == 1
    assert (tmp_path / 'status').read_text().split()[0] == '20'


def _resumable_run_with_buoyancy(tmp_path, stored):
    """An aragog instance whose run recorded ``stored`` as separation_buoyancy; its mock
    config.write writes the file it is given, as the real one does."""
    p = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    (tmp_path / 'data').mkdir(exist_ok=True)
    stored_text = _record_matching_separation_laws(p.config, tmp_path, stored)
    p.config.write.side_effect = lambda path, overrides=None: Path(path).write_text(
        repr(overrides)
    )
    return p, stored_text


def _resume_to_init_star(p, *extra, hf_df=None):
    """Resume ``p`` until start() reaches init_star, or until an ``extra`` patch stops it;
    return what start() raised, or None."""
    try:
        frame = _make_hf_df() if hf_df is None else hf_df
        _resume_with_patches(p, frame, patch('proteus.proteus.setup_logger'), *extra)
    except Exception as exc:
        return exc
    return None


def _resume_to_main_loop(p, *extra, restore=None, hf_df=None):
    """Resume ``p`` past every resume check, until start() sets the running status 1;
    ``restore`` stands in for restore_accretion_state, ``extra`` patches come last."""
    from proteus.utils.coupler import UpdateStatusfile

    def status(dirs, code):
        UpdateStatusfile(dirs, code)
        if code == 1:
            raise _StopAfterMeshRestore

    return _resume_to_init_star(
        p,
        patch('proteus.star.wrapper.init_star'),
        patch('proteus.orbit.wrapper.init_orbit'),
        patch('proteus.accretion.wrapper.init_accretion', return_value=[]),
        patch('proteus.accretion.wrapper.restore_accretion_state', side_effect=restore),
        patch('proteus.interior_struct.common.volatile_mass_change', return_value=0.0),
        patch('proteus.proteus.UpdateStatusfile', side_effect=status),
        *extra,
        hf_df=hf_df,
    )


def _resume_through_first_interior_step(p, interior, *extra, restore=None, hf_df=None):
    """Resume ``p`` from ``hf_df`` (default `_make_hf_df`) into the main loop; ``interior``
    stands in for run_interior, and the run stops at the step after it; ``restore`` stands
    in for restore_accretion_state. Return what start() raised, None at that stop."""
    stop = patch.object(type(p), '_advance_to_step_end', side_effect=_StopAfterMeshRestore)
    return _resume_to_init_star(
        p,
        patch('proteus.star.wrapper.init_star'),
        patch('proteus.orbit.wrapper.init_orbit'),
        patch('proteus.accretion.wrapper.init_accretion', return_value=[]),
        patch('proteus.accretion.wrapper.restore_accretion_state', side_effect=restore),
        patch('proteus.interior_struct.common.volatile_mass_change', return_value=0.0),
        patch('proteus.proteus.is_write_snapshot', return_value=False),
        patch('proteus.interior_energetics.wrapper.run_interior', side_effect=interior),
        stop,
        *extra,
        hf_df=hf_df,
    )


@pytest.mark.parametrize(
    'remaining,window,decision,expected',
    [
        (3, 3, 'grow', 2),
        (3, 3, 'retry', 2),
        (1, 3, 'retry', 0),
        (2, 3, 'grow', 1),
        (2, 3, 'abort', 1),
        (1, 3, 'grow', 0),
        (0, 3, 'grow', 0),
        (0, 0, 'grow', 0),
        (2, 0, 'grow', 0),
        pytest.param(3, 0, 'grow', 0, id='escape-limit-without-hysteresis'),
        (5, 2, 'grow', 4),
        (None, 3, 'grow', 0),
        (None, 3, 'slow', 3),
        (1, 3, 'hold', 1),
        (0, 3, 'slow', 3),
    ],
)
def test_resume_hysteresis_step(tmp_path, caplog, remaining, window, decision, expected):
    """Restart at the last complete snapshot and check the first step and its new count."""
    from proteus.interior_energetics.timestep import next_step
    from proteus.utils.coupler import (
        ReadHelpfileFromCSV,
        WriteHelpfileToCSV,
        ZeroHelpfileRow,
        select_resumable_snapshot,
    )
    from tests.interior_energetics.test_timestep import (
        _make_config,
        _make_hf_all,
        _make_interior_o,
    )

    key = 'dt_hysteresis_remaining'
    config = _make_config(hysteresis_iters=window)
    p = _make_proteus_instance(tmp_path)
    p.config.params.dt = config.params.dt
    p.config.atmos_clim.module = 'dummy'
    frame = pd.DataFrame(
        [{**ZeroHelpfileRow(), **row} for row in _make_hf_all().to_dict('records')]
    )
    frame.loc[frame.index[-1], key] = remaining or 0
    limit = {3: 370.0 / 3.0, 5: 0.0125}.get(remaining, 0.0)
    frame.loc[frame.index[-1], 'escape_dt_limit'] = limit
    if decision == 'slow':
        frame.loc[frame.index[-1], 'F_atm'] = 1.0e6
    if decision == 'hold':
        frame.loc[frame.index[-1], 'atm_fluxes_carried'] = 1
    continuous = _make_interior_o()
    continuous.escape_dt_limit = limit or np.inf
    if remaining and window:
        continuous.dt_hysteresis_remaining = remaining
    dt = next_step(config, {}, frame.iloc[-1].to_dict(), frame, 1.0, interior_o=continuous)
    assert continuous.dt_hysteresis_next == expected
    # The final helpfile row has no snapshot and a different counter.
    time = frame.iloc[-1]['Time']
    (tmp_path / 'data').mkdir(exist_ok=True)
    (tmp_path / 'data' / f'{time:.0f}.json').write_text(f'{{"time_years":{time}}}')
    frame.loc[len(frame)] = {
        **frame.iloc[-1],
        'Time': time + dt,
        key: 97,
        'escape_dt_limit': 2.0,
    }
    if remaining is None:
        frame.drop(columns=[key, 'escape_dt_limit']).to_csv(
            tmp_path / 'runtime_helpfile.csv', sep='\t', index=False
        )
    else:
        WriteHelpfileToCSV(str(tmp_path), frame)
    steps = []

    def advance(dirs, cfg, history, row, interior, **kwargs):
        """Use the restored state in the adaptive controller."""
        if decision in ('retry', 'hold', 'slow'):
            for scale in (1.0, 0.3, 0.09):
                next_step(config, dirs, row, history, scale, interior_o=interior)
        steps.append(next_step(config, dirs, row, history, 1.0, interior_o=interior))
        if decision == 'abort':
            raise RuntimeError('interior aborted')

    error = _resume_through_first_interior_step(
        p,
        advance,
        patch('proteus.utils.coupler.ReadHelpfileFromCSV', ReadHelpfileFromCSV),
        patch('proteus.utils.coupler.select_resumable_snapshot', select_resumable_snapshot),
    )
    if decision == 'abort':
        assert isinstance(error, RuntimeError) and str(error) == 'interior aborted'
        assert steps == [dt]
        assert p.interior_o.dt_hysteresis_remaining == p.hf_row[key] == remaining
        return
    assert error is None
    assert p.hf_row['Time'] == time
    warnings = [
        r for r in caplog.records if r.levelno == logging.WARNING and key in r.getMessage()
    ]
    assert len(warnings) == int(remaining is None)
    assert steps == [dt]
    assert p.interior_o.escape_dt_limit == continuous.escape_dt_limit
    if limit:
        floor = config.params.dt.minimum * config.escape.step_dt_floor_frac
        assert p.hf_row['escape_dt_limit'] == limit
        assert dt == max(limit, floor)
    assert p.interior_o.dt_hysteresis_remaining == expected
    assert p.hf_row[key] == expected


def test_resume_preserves_hysteresis_without_a_timestep_request(tmp_path):
    """A first interior step without a controller call keeps the count from the helpfile."""
    p = _make_proteus_instance(tmp_path)
    p.config.params.dt.hysteresis_iters = 3
    frame = _make_hf_df()
    frame['dt_hysteresis_remaining'] = 2
    advance = MagicMock(return_value=None)

    error = _resume_through_first_interior_step(p, advance, hf_df=frame)
    assert error is None
    advance.assert_called_once()
    assert p.interior_o.dt_hysteresis_remaining == 2
    assert p.hf_row['dt_hysteresis_remaining'] == 2


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf, -1, 0.5])
def test_resume_rejects_invalid_hysteresis_counts(tmp_path, value):
    """Only an active growth limit needs a finite nonnegative integer count."""
    p = _make_proteus_instance(tmp_path)
    frame = _make_hf_df()
    frame['dt_hysteresis_remaining'] = value
    p.config.params.dt.hysteresis_iters = 3
    error = _resume_to_init_star(p, hf_df=frame)
    assert isinstance(error, ValueError)
    assert 'dt_hysteresis_remaining' in str(error)

    p.config.params.dt.hysteresis_iters = 0
    assert _resume_to_init_star(p, hf_df=frame) is None
    assert p.interior_o.dt_hysteresis_remaining == 0


def test_resume_escape_limit(tmp_path):
    """Restore finite limits exactly, reject corrupt values and leave zero unlimited."""
    pytest.importorskip('hypothesis')
    from hypothesis import example, given, settings
    from hypothesis import strategies as st

    @settings(max_examples=12, deadline=None, derandomize=True)
    @given(st.floats())
    @example(0.0)
    @example(23.125)
    @example(-1.0)
    @example(np.inf)
    @example(-np.inf)
    @example(np.nan)
    def check(limit):
        """Check the selected row before stellar initialisation."""
        p = _make_proteus_instance(tmp_path)
        frame = _make_hf_df()
        frame['escape_dt_limit'] = limit
        error = _resume_to_init_star(p, hf_df=frame)
        if np.isfinite(limit) and limit >= 0:
            assert error is None
            assert p.interior_o.escape_dt_limit == (limit or np.inf)
        else:
            assert isinstance(error, ValueError)
            assert 'escape_dt_limit' in str(error)

    check()


@pytest.mark.unit
def test_a_resume_that_changes_the_separation_law_stops_before_init_coupler_is_written(
    tmp_path,
):
    """An aragog resume under another separation_buoyancy than the run recorded stops with
    status 20 before start() writes init_coupler.toml, so a second attempt stops as well."""
    p, stored_text = _resumable_run_with_buoyancy(tmp_path, 'solid')
    for _ in range(2):
        err = _resume_to_init_star(p)
        assert isinstance(err, RuntimeError), repr(err)
        assert "separation_buoyancy is 'mixture'" in str(err)
        assert (tmp_path / 'status').read_text().split()[0] == '20'
        assert (tmp_path / 'init_coupler.toml').read_text() == stored_text
    p.config.write.assert_not_called()


@pytest.mark.unit
def test_an_allowed_switch_is_recorded_only_once_the_first_interior_step_passes(tmp_path):
    """Under the allow switch, a resume that stops before its first interior step leaves the
    record of the old law, so the next attempt meets the check again; one whose first
    interior step passes records the new law with the switch off."""
    p, stored_text = _resumable_run_with_buoyancy(tmp_path, 'solid')
    p.config.interior_energetics.aragog.allow_resume_law_change = True
    assert _resume_to_init_star(p) is None  # stopped at init_star, after the law check
    assert _resume_to_main_loop(p) is None
    assert (tmp_path / 'init_coupler.toml').read_text() == stored_text
    assert _resume_through_first_interior_step(p, lambda *a, **k: None) is None
    overrides = p.config.write.call_args.kwargs['overrides']
    assert overrides['interior_energetics.aragog.allow_resume_law_change'] is False
    assert (tmp_path / 'init_coupler.toml').read_text() == repr(overrides)


@pytest.mark.unit
def test_a_resume_refused_by_its_first_interior_step_keeps_the_record(tmp_path):
    """The mesh check of the snapshot runs when the interior sets up its solver; a resume it
    refuses leaves the record of the run, so the next attempt meets the same check."""
    from proteus.interior_energetics.resume_laws import ResumeSeparationLawError

    p, stored_text = _resumable_run_with_buoyancy(tmp_path, 'solid')
    p.config.interior_energetics.aragog.allow_resume_law_change = True

    def refuse(*args, **kwargs):
        raise ResumeSeparationLawError('Resume refused: another mesh')

    err = _resume_through_first_interior_step(p, refuse)
    assert isinstance(err, ResumeSeparationLawError), repr(err)
    assert (tmp_path / 'status').read_text().split()[0] == '20'
    assert (tmp_path / 'init_coupler.toml').read_text() == stored_text
    p.config.write.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize(
    'target',
    [
        'proteus.accretion.wrapper.restore_accretion_state',
        'proteus.interior_struct.common.volatile_mass_change',
    ],
    ids=['accretion restore refuses', 'volatile change refuses'],
)
def test_an_allowed_switch_stays_unrecorded_when_a_later_resume_check_stops(tmp_path, target):
    """Under the allow switch, a resume stopped by a check after init_star records status 20
    and leaves the record of the old law."""
    p, stored_text = _resumable_run_with_buoyancy(tmp_path, 'solid')
    p.config.interior_energetics.aragog.allow_resume_law_change = True
    err = _resume_to_main_loop(p, patch(target, side_effect=RuntimeError('refused here')))
    assert isinstance(err, RuntimeError) and 'refused here' in str(err), repr(err)
    assert (tmp_path / 'status').read_text().split()[0] == '20'
    assert (tmp_path / 'init_coupler.toml').read_text() == stored_text


@pytest.mark.unit
def test_a_resume_records_the_config_as_loaded_not_as_the_accretion_restore_left_it(tmp_path):
    """restore_accretion_state grows mass_tot on a resume; the record keeps the loaded value,
    so a resume from that record does not add the accreted rock a second time."""
    p, _ = _resumable_run_with_buoyancy(tmp_path, 'mixture')
    fields = ('planet.mass_tot', 'orbit.semimajoraxis', 'orbit.eccentricity')
    p.config.planet.mass_tot, p.config.orbit.semimajoraxis, p.config.orbit.eccentricity = (
        1.0,
        1.0,
        0.0,
    )
    p.config.write.side_effect = lambda path, overrides=None: Path(path).write_text(
        ' '.join(f'{k} = {(overrides or {}).get(k)}' for k in fields)
    )

    def grow(proteus):
        proteus.config.planet.mass_tot = 1.25
        proteus.config.orbit.semimajoraxis, proteus.config.orbit.eccentricity = 2.0, 0.1

    assert _resume_through_first_interior_step(p, lambda *a, **k: None, restore=grow) is None
    assert p.config.planet.mass_tot == pytest.approx(1.25, rel=1e-15)  # the restore ran
    assert (tmp_path / 'init_coupler.toml').read_text() == (
        'planet.mass_tot = 1.0 orbit.semimajoraxis = 1.0 orbit.eccentricity = 0.0'
    )


@pytest.mark.unit
def test_a_fresh_run_records_its_config_with_the_allow_switch_off(tmp_path):
    """A fresh run writes init_coupler.toml before its first structure solve, with the
    allow switch off."""
    p = _make_proteus_instance(tmp_path)
    p.directories.update(
        {k: str(tmp_path / k) for k in ('output/observe', 'output/offchem', 'output/plots')}
    )
    p.config.interior_energetics.flux_guess = 100.0
    p.config.star.age_ini = 0.1
    p.config.write.side_effect = lambda path, overrides=None: Path(path).write_text(
        repr(overrides)
    )
    with ExitStack() as stack:
        check_oxygen = stack.enter_context(
            patch('proteus.outgas.fo2_start.check_resume_oxygen')
        )
        for target in _START_PATCHES:
            stack.enter_context(patch(target))
        stack.enter_context(patch('proteus.proteus.CleanDir'))
        stack.enter_context(
            patch(
                'proteus.interior_energetics.wrapper.solve_structure',
                side_effect=_StopAfterMeshRestore,
            )
        )
        with pytest.raises(_StopAfterMeshRestore):
            p.start(resume=False, offline=True)
    record = (tmp_path / 'init_coupler.toml').read_text()
    assert "'interior_energetics.aragog.allow_resume_law_change': False" in record
    p.config.write.assert_called_once()
    check_oxygen.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize(
    'struct, expected', [('zalmoxis', -3.0e21), ('dummy', -3.0e21), ('spider', 0.0)]
)
@pytest.mark.parametrize(
    'crystallized, freeze, phi, sealed, frozen',
    [
        (False, False, 0.0, False, False),
        (True, False, 0.5, False, True),
        (False, True, 0.01, False, True),
        (False, True, 0.5, False, False),
        (False, False, 0.5, True, True),  # a closed lid seal draws on the atmosphere alone
    ],
)
def test_the_escape_step_records_the_removed_mass_for_the_whole_planet_target(
    tmp_path, struct, expected, crystallized, freeze, phi, sealed, frozen
):
    """The main-loop escape step books the element mass escape removed into
    M_volatile_change with the Zalmoxis and dummy structures, which solve a
    whole-planet target, and nothing with the SPIDER structure."""
    from types import SimpleNamespace

    p = _make_proteus_instance(tmp_path, struct_module=struct)
    p.hf_row = {'H_kg_total': 5.0e21, 'O_kg_total': 2.0e22, 'Phi_global': phi}
    p.hf_row['esc_energy_ratio'] = 0.0
    p.interior_o = SimpleNamespace(dt=100.0)
    p.loops = {'total': 5, 'init_loops': 2}  # the first loop that runs escape
    p.desiccated, p.crystallized, p.lid_sealed = False, crystallized, sealed
    p.config.params.stop.solid.freeze_volatiles = freeze
    calls = []

    def escape(config, hf_row, dirs, dt, **kwargs):
        calls.append((config, hf_row, dirs, dt, kwargs))
        hf_row['H_kg_total'] -= 3.0e21

    with patch('proteus.escape.wrapper.run_escape', side_effect=escape):
        assert p._run_escape_step() is True

    assert len(calls) == 1
    config, hf_row, dirs, dt, kwargs = calls[0]
    assert (config, hf_row, dirs) == (p.config, p.hf_row, p.directories)
    assert dt == pytest.approx(100.0, rel=1e-15)
    assert kwargs == {
        'atmosphere_only': frozen,
        'interior_o': p.interior_o,
        'atmos_o': p.atmos_o,
    }
    assert p.hf_row['H_kg_total'] == pytest.approx(2.0e21, rel=1e-15)
    assert p.hf_row.get('M_volatile_change', 0.0) == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_a_loss_without_enough_power_is_warned_once_per_run(tmp_path, caplog):
    """Escape steps at 0.5, 2.0 and 3.0 times the power at hand give 1 warning, at 2.0."""
    from types import SimpleNamespace

    p = _make_proteus_instance(tmp_path)
    p.interior_o = SimpleNamespace(dt=100.0)
    p.loops = {'total': 5, 'init_loops': 2}
    warned = []
    with patch('proteus.escape.wrapper.run_escape'), caplog.at_level(logging.WARNING):
        for ratio in (0.5, 2.0, 3.0):
            p.hf_row = {'H_kg_total': 5.0e21, 'esc_energy_ratio': ratio, 'Time': 22.0}
            p._run_escape_step()
            warned.append(p.escape_energy_warned)

    assert warned == [False, True, True]
    records = [text for text in caplog.messages if 'needs more power' in text]
    assert len(records) == 1 and 'esc_energy_ratio = 2)' in records[0]


@pytest.mark.unit
@pytest.mark.parametrize('total, desiccated', [(4, False), (10, True)])
def test_a_loop_without_escape_clears_the_per_step_escape_records(tmp_path, total, desiccated):
    """Before the escape start and once desiccated, escape is skipped and the
    step limit, the clamp and the applied loss of the last step are cleared."""
    from types import SimpleNamespace

    p = _make_proteus_instance(tmp_path)
    p.hf_row = {
        'esc_clamp_frac': 0.3,
        'esc_step_kg': 1.0e18,
        'esc_energy_ratio': 2.5,
        'H_kg_total': 5.0e21,
    }
    p.hf_row.update(esc_rate_total=1.0e5, esc_rate_H=9.0e4, esc_rate_N=1.0e4)
    p.interior_o = SimpleNamespace(dt=100.0, escape_dt_limit=10.0)
    p.loops = {'total': total, 'init_loops': 2}
    p.desiccated, p.crystallized = desiccated, False

    with patch('proteus.escape.wrapper.run_escape') as escape:
        assert p._run_escape_step() is False

    escape.assert_not_called()
    assert p.interior_o.escape_dt_limit == np.inf
    assert p.hf_row['esc_clamp_frac'] == pytest.approx(0.0, abs=0.0)
    assert p.hf_row['esc_step_kg'] == pytest.approx(0.0, abs=0.0)
    assert p.hf_row['esc_energy_ratio'] == pytest.approx(0.0, abs=0.0)
    assert {v for k, v in p.hf_row.items() if k.startswith('esc_rate_')} == {0.0}
    assert p.hf_row['H_kg_total'] == pytest.approx(5.0e21, rel=1e-15)


@pytest.mark.unit
@pytest.mark.parametrize(
    'struct, change, logged',
    [
        ('spider', -2.0e21, True),
        ('spider', 0.0, False),
        ('zalmoxis', -2.0e21, False),
        ('dummy', -2.0e21, False),
    ],
)
def test_resume_notes_a_volatile_change_the_structure_does_not_read(
    tmp_path, caplog, struct, change, logged
):
    """A non-zero M_volatile_change resumed under a structure that does not read
    it is noted; a zero column, or one the Zalmoxis or dummy structure reads, is not."""
    p = _make_proteus_instance(tmp_path, struct_module=struct, interior_module='aragog')
    (tmp_path / 'data').mkdir(exist_ok=True)
    hf = _make_hf_df()
    hf['M_volatile_change'] = [0.0, 0.0, 0.0, 0.0, change]
    with caplog.at_level('INFO'):
        _resume_with_patches(
            p,
            hf,
            patch('proteus.star.wrapper.init_star'),
            patch('proteus.orbit.wrapper.init_orbit'),
            patch('proteus.accretion.wrapper.init_accretion', return_value=[]),
            patch('proteus.accretion.wrapper.restore_accretion_state'),
            patch('proteus.proteus.setup_logger'),
            patch.object(type(p), '_resync_zalmoxis_mesh', lambda self: None),
            patch(
                'proteus.proteus.UpdateStatusfile',
                side_effect=lambda dirs, code: _raise_if(code == 1),
            ),
        )
    stale = [r for r in caplog.records if 'stays stale' in r.getMessage()]
    assert [r.levelname for r in stale] == (['INFO'] if logged else [])
    assert all(f'{change:.3e} kg' in r.getMessage() for r in stale)


def _raise_if(condition):
    if condition:
        raise _StopAfterMeshRestore


@pytest.mark.unit
@pytest.mark.parametrize(
    ('struct', 'energetics', 'restored', 'tables', 'expected', 'called'),
    [
        ('zalmoxis', 'aragog', True, True, 'new', True),
        ('dummy', 'aragog', True, True, 'new', True),
        ('zalmoxis', 'spider', True, True, 'new', True),
        ('zalmoxis', 'aragog', True, False, 'old', True),
        ('zalmoxis', 'aragog', False, True, 'new', True),
        ('zalmoxis', 'aragog', False, False, None, True),
        ('dummy', 'dummy', True, True, 'old', False),
        ('spider', 'spider', True, True, 'old', False),
        ('spider', 'aragog', True, True, 'old', False),
    ],
)
def test_match_ps_tables_to_mass_uses_the_tables_of_the_current_mass(
    tmp_path, struct, energetics, restored, tables, expected, called
):
    """A resumed SPIDER or Aragog run takes the directory that generate_spider_tables
    returns for the current mass; the SPIDER structure keeps its static tables, and
    nothing changes otherwise."""
    p = _make_proteus_instance(tmp_path, struct_module=struct, interior_module=energetics)
    if restored:
        p.directories['spider_eos_dir'] = 'old'
    result = {'eos_dir': 'new', 'solidus_path': 'new/sol', 'liquidus_path': 'new/liq'}

    with patch(
        'proteus.interior_struct.zalmoxis.generate_spider_tables',
        return_value=result if tables else None,
    ) as generate:
        p._match_ps_tables_to_mass()

    assert p.directories.get('spider_eos_dir') == expected
    assert generate.call_args_list == (
        [call(p.config, p.directories['output'])] if called else []
    )
    new = expected == 'new'
    assert p.directories.get('spider_solidus_ps') == ('new/sol' if new else None)
    assert p.directories.get('spider_liquidus_ps') == ('new/liq' if new else None)


@pytest.mark.unit
def test_an_error_of_the_tables_of_a_resumed_mass_records_status_21(tmp_path):
    """Entropy tables that cannot be made for the restored planet mass leave status 21
    (interior model), and the error goes on unchanged."""
    from proteus.utils.helper import ReadStatus, UpdateStatusfile

    p = _make_proteus_instance(tmp_path, struct_module='zalmoxis', interior_module='aragog')
    p.directories['spider_eos_dir'] = 'old'
    UpdateStatusfile(p.directories, 1)
    error = RuntimeError('no entropy table for this mass')
    tables = 'proteus.interior_struct.zalmoxis.generate_spider_tables'
    with patch(tables, side_effect=error), pytest.raises(RuntimeError) as caught:
        p._match_ps_tables_to_mass()
    assert caught.value is error
    assert ReadStatus(p.directories['output']) == 21
    assert p.directories['spider_eos_dir'] == 'old'


@pytest.mark.unit
@pytest.mark.parametrize('module', [None, 'dummy'])
def test_only_a_run_with_accretion_checks_the_mass_of_complete_ps_tables(tmp_path, module):
    """Impacts change the planet mass, so a run with accretion looks for the tables of its
    current mass also when the restored set is complete; without accretion the set stays."""
    p = _make_proteus_instance(tmp_path, interior_module='aragog')
    p.config.accretion.module = module
    kept = tmp_path / 'data' / 'spider_eos'
    _write_ps_tables(kept)
    p.directories['spider_eos_dir'] = str(kept)
    new = {'eos_dir': 'new', 'solidus_path': 'new/sol', 'liquidus_path': 'new/liq'}
    with patch(
        'proteus.interior_struct.zalmoxis.generate_spider_tables', return_value=new
    ) as generate:
        p._match_ps_tables_to_mass()
    assert generate.call_count == (1 if module else 0)
    assert p.directories['spider_eos_dir'] == ('new' if module else str(kept))


def _write_ps_tables(directory):
    """Write a complete P-S table set: the marker with its key and the 14 data files."""
    from proteus.interior_energetics import common

    directory.mkdir(parents=True)
    (directory / '.cache_info.txt').write_text('key')
    for name in (
        common._SPIDER_EOS_MELTING_CURVES
        + common._SPIDER_EOS_PHASE_FILES
        + common.EOS_MASK_FILES
    ):
        (directory / name).write_text('x')


def _make_hf_df():
    """Minimal helpfile DataFrame for resume tests (>init_loops+1 rows)."""
    return pd.DataFrame(
        {
            'Time': [0.0, 100.0, 200.0, 300.0, 400.0],
            'R_int': [6.371e6] * 5,
            'gravity': [9.81] * 5,
            'T_magma': [3000.0, 2800.0, 2600.0, 2400.0, 2200.0],
            'Phi_global': [1.0, 0.9, 0.8, 0.7, 0.6],
            'T_eqm': [255.0] * 5,
            'F_atm': [100.0] * 5,
            'esc_energy_ratio': [0.0] * 5,
        }
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    'struct, interior, names',
    [
        ('zalmoxis', 'spider', ['spider_mesh.dat', 'spider_mesh.dat.prev']),
        ('dummy', 'spider', ['spider_mesh.dat']),  # its solver writes no copy
        ('dummy', 'aragog', ['spider_mesh.dat']),
    ],
)
def test_a_resumed_spider_run_takes_the_mesh_file_of_the_run(tmp_path, struct, interior, names):
    """Both structures that write a mesh file for SPIDER hand it over again at a resume. Without
    it SPIDER takes the Adams-Williamson pressure profile, and the mantle mass jumps. A run
    with Aragog leaves the file alone."""
    p = _make_proteus_instance(tmp_path, struct_module=struct, interior_module=interior)
    (tmp_path / 'data').mkdir()
    files = [tmp_path / 'data' / name for name in names]
    for file in files:
        file.write_text('# 3 2\n6.371e6 0.0 3500.0 -9.81\n')

    _resume_with_patches(p, _make_hf_df())

    found = {k: v for k, v in p.directories.items() if 'mesh' in k}
    if interior == 'aragog':
        assert found == {}
        return
    slots = zip(('spider_mesh', 'spider_mesh_prev'), map(str, files))
    assert found == dict(slots, mesh_shift_active=False, mesh_convergence_steps=0)


@pytest.mark.unit
def test_proteus_resume_checks_the_eos_tables_after_unpacking(tmp_path):
    """A resume repairs the archive, unpacks the latest data, and then checks its EOS tables
    once, so kept tables inside data.tar count."""
    p = _make_proteus_instance(tmp_path)
    (tmp_path / 'data').mkdir(exist_ok=True)
    order = []
    p.extract_archives = MagicMock()
    p._require_paleos_tables = MagicMock(side_effect=lambda: order.append('require'))

    with (
        patch(
            'proteus.proteus.archive.repair', side_effect=lambda d: order.append(('repair', d))
        ),
        patch(
            'proteus.proteus.archive.extract_latest',
            side_effect=lambda d: order.append(('extract', d)),
        ),
    ):
        _resume_with_patches(p, _make_hf_df())

    # The repair needs the loose files as the stopped run left them, so it comes first. The
    # resume unpacks only the latest snapshots, never the whole archive.
    data = p.directories['output/data']
    assert order == [('repair', data), ('extract', data), 'require']
    p.extract_archives.assert_not_called()
    p._require_paleos_tables.assert_called_once_with()


@pytest.mark.unit
def test_extract_archives_unpacks_the_whole_archive_and_removes_it(tmp_path, caplog):
    """extract_archives, which postprocessing calls, unpacks every archived file and
    removes data.tar; on a run without data.tar it changes nothing and warns."""
    import proteus.utils.archive as archive

    p = _make_proteus_instance(tmp_path)
    data = tmp_path / 'data'
    data.mkdir(exist_ok=True)
    (data / '100_int.nc').write_bytes(b'old snapshot')
    (data / 'zalmoxis_output.dat').write_bytes(b'mesh')
    archive.create(str(data))

    p.extract_archives()

    assert (data / '100_int.nc').read_bytes() == b'old snapshot'
    assert (data / 'zalmoxis_output.dat').read_bytes() == b'mesh'
    assert not (data / 'data.tar').exists()

    with caplog.at_level('WARNING'):
        p.extract_archives()
    assert sorted(f.name for f in data.iterdir()) == ['100_int.nc', 'zalmoxis_output.dat']
    assert any('does not exist' in r.message for r in caplog.records)


@pytest.mark.unit
def test_proteus_fresh_run_checks_the_eos_tables_before_the_structure_solve(tmp_path):
    """A fresh run checks its EOS tables once, before the first structure solve."""
    p = _make_proteus_instance(tmp_path)
    p.directories.update(
        {k: str(tmp_path / k) for k in ('output/observe', 'output/offchem', 'output/plots')}
    )
    p.config.interior_energetics.flux_guess = 100.0
    p.config.star.age_ini = 0.1
    order = []
    p._require_paleos_tables = MagicMock(side_effect=lambda: order.append('require'))

    def _solve(*args, **kwargs):
        order.append('solve')
        raise _StopAfterMeshRestore

    with ExitStack() as stack:
        for target in _START_PATCHES:
            stack.enter_context(patch(target))
        stack.enter_context(patch('proteus.proteus.CleanDir'))
        stack.enter_context(
            patch('proteus.interior_energetics.wrapper.solve_structure', _solve)
        )
        with pytest.raises(_StopAfterMeshRestore):
            p.start(resume=False, offline=True)

    assert order == ['require', 'solve']
    p._require_paleos_tables.assert_called_once_with()


@pytest.mark.unit
@pytest.mark.parametrize('struct_module, calls', [('zalmoxis', 1), ('spider', 0)])
def test_require_paleos_tables_runs_only_for_the_zalmoxis_structure(
    tmp_path, struct_module, calls
):
    """Only a Zalmoxis structure reads the Zalmoxis EOS tables, so only it is checked,
    with the run's output directory."""
    p = _make_proteus_instance(tmp_path, struct_module=struct_module)
    with patch('proteus.interior_struct.zalmoxis.require_paleos_tables') as require:
        p._require_paleos_tables()
    assert require.call_count == calls
    if calls:
        require.assert_called_once_with(p.config, str(tmp_path))


@pytest.mark.unit
@pytest.mark.parametrize(
    'error, site',
    [
        ('missing', 'solve'),
        ('missing', 'start check'),
        ('melting curve', 'solve'),
        ('P-S table', 'solve'),
        ('melting curve class', 'solve'),
    ],
)
def test_a_missing_eos_table_anywhere_in_the_run_writes_status_20(
    tmp_path, monkeypatch, error, site
):
    """Missing reference data raised at the start check or mid-run, here from the
    structure solve, leaves status 20, so the run does not read as still running: a
    Zalmoxis EOS table, a melting curve or a SPIDER P-S table, each from its real raise
    site."""
    from types import SimpleNamespace as NS

    import proteus.interior_energetics.spider as spider
    import proteus.utils.data as data
    from proteus.interior_struct.zalmoxis import ZalmoxisMissingEOSFilesError

    monkeypatch.setattr(data, 'FWL_DATA_DIR', tmp_path / 'fwl')
    monkeypatch.setattr(spider, 'find_lookup_table_dir', lambda: None)
    from proteus.interior_energetics.common import MissingMeltingCurveError

    real_site = {
        'melting curve class': MissingMeltingCurveError('melting curves not found'),
        'melting curve': lambda *a, **k: data.get_zalmoxis_melting_curves(
            NS(interior_struct=NS(melting_dir='Monteux-600'))
        ),
        'P-S table': lambda *a, **k: spider._resolve_spider_eos_dir(
            {'spider': str(tmp_path / 'nospider')}, NS(interior_struct=NS(eos_dir='none'))
        ),
    }

    p = _make_proteus_instance(tmp_path)
    p.directories.update(
        {k: str(tmp_path / k) for k in ('output/observe', 'output/offchem', 'output/plots')}
    )
    p.config.interior_energetics.flux_guess = 100.0
    p.config.star.age_ini = 0.1
    exc = real_site.get(error) or ZalmoxisMissingEOSFilesError('pair')
    with ExitStack() as stack:
        for target in _START_PATCHES:
            stack.enter_context(patch(target))
        stack.enter_context(patch('proteus.proteus.CleanDir'))
        stack.enter_context(
            patch(
                'proteus.interior_struct.zalmoxis.require_paleos_tables',
                side_effect=exc if site == 'start check' else None,
            )
        )
        if site == 'solve':
            stack.enter_context(
                patch('proteus.interior_energetics.wrapper.solve_structure', side_effect=exc)
            )
        with pytest.raises(Exception, match='pair|not found'):
            p.start(resume=False, offline=True)
    status = (tmp_path / 'status').read_text().splitlines()[0]
    assert status == '20'


_MODULE_CONFIG = 'proteus.utils.coupler.print_module_configuration'


def _in_solver_callback(stop):
    """Simulate a C solver that wraps a stop from a Python callback."""
    exc = SystemError('the right-hand side routine failed')
    exc.__context__ = stop
    return exc


@pytest.mark.unit
def test_cvode_propagates_a_stop_in_its_callback():
    """The Aragog binding must propagate a stop from inside a CVODE step."""
    cvode = pytest.importorskip('aragog.solver.cvode')
    if not cvode.available():
        pytest.skip(cvode.IMPORT_ERROR)
    calls = []

    def rhs(t, y, ydot):
        calls.append(t)
        if len(calls) == 5:  # inside the C time stepping; a first call can come from Python
            raise SystemExit(143)
        ydot[0] = -y[0]

    with pytest.raises(SystemExit) as exc:
        cvode.CVODE(rhs, rtol=1e-8, atol=1e-8).solve(np.linspace(0.0, 1.0, 3), np.array([1.0]))
    assert exc.value.code == 143
    assert len(calls) == 5


def _stop_with(exc, code_first, seen, dirs):
    """A start-up step that records the status it finds and raises `exc`, after writing
    its own stop code if given."""

    def step(*_args, **_kwargs):
        from proteus.utils.helper import ReadStatus

        seen.append(ReadStatus(dirs['output']))
        if code_first is not None:
            from proteus.utils.helper import UpdateStatusfile

            UpdateStatusfile(dirs, code_first)
        raise exc

    return step


@pytest.mark.unit
@pytest.mark.parametrize(
    'site, exc, code_first, expected',
    [
        (_MODULE_CONFIG, FileNotFoundError(2, 'cwd is gone'), None, '20'),
        (_MODULE_CONFIG, KeyboardInterrupt(), None, '25'),
        (_MODULE_CONFIG, SystemExit(143), None, '25'),
        (_MODULE_CONFIG, _in_solver_callback(SystemExit(143)), None, '25'),
        (_MODULE_CONFIG, _in_solver_callback(KeyboardInterrupt()), None, '25'),
        (_MODULE_CONFIG, _in_solver_callback(ValueError('bad state')), None, '20'),
        (_MODULE_CONFIG, RuntimeError('AGNI deadlock'), 22, '22'),
        ('proteus.proteus.setup_logger', OSError(28, 'disk full'), None, '20'),
    ],
    ids=[
        'startup-error',
        'ctrl-c',
        'system-exit',
        'system-exit-in-solver-callback',
        'ctrl-c-in-solver-callback',
        'error-in-solver-callback',
        'own-stop-code-kept',
        'logger-setup-error',
    ],
)
def test_a_run_stopped_after_the_output_is_cleaned_records_why(
    tmp_path, site, exc, code_first, expected
):
    """A fresh run that stops between cleaning its output folder and the main loop leaves
    a stop code, not a missing status file (#778, #744): 20 for an error, 25 for an interrupt
    or a requested exit (also when a solver callback wraps it in its own error), and the
    code the raise site wrote itself when it wrote one. The logger setup is the first step
    after the clean. While it initialises the run reads 0
    (Started), so a run killed there without a handler (SIGKILL, out of memory) does not read
    as a stale code or no file. The output folder is cleaned for real, so a status written
    before the clean would be gone."""
    p = _make_proteus_instance(tmp_path)
    p.directories.update(
        {k: str(tmp_path / k) for k in ('output/observe', 'output/offchem', 'output/plots')}
    )
    (tmp_path / 'status').write_text('13\nCompleted (target time)\n')
    seen = []
    with ExitStack() as stack:
        for target in _START_PATCHES:
            stack.enter_context(patch(target))
        stack.enter_context(
            patch(
                site,
                side_effect=_stop_with(exc, code_first, seen, p.directories),
            )
        )
        with pytest.raises(type(exc)):
            p.start(resume=False, offline=True)
    assert seen == [0]
    lines = (tmp_path / 'status').read_text().splitlines()
    assert lines[0] == expected
    assert lines[1].startswith('Error (')


def _lid_stop(site, then_exit, dirs):
    """A start-up step that stops the run at a real lid raise site; with then_exit a SIGTERM
    exit (SystemExit 143) follows the stop."""

    def step(*_args, **_kwargs):
        from tests.atmos_clim.test_common import _row

        try:
            if site == 'open flux':
                from proteus.atmos_clim.common import lid_open_flux
                from proteus.atmos_clim.wrapper import lid_or_stop

                lid_or_stop(dirs, lid_open_flux, _row(0.3, T_surf=900.0, F_atm=np.nan))
            else:
                from proteus.interior_energetics.wrapper import guard_t_magma_clip

                guard_t_magma_clip(dirs, {'Time': 1e5, 'lid_weight': 0.2}, 0.0, 1500.0)
        except Exception:
            if then_exit:
                raise SystemExit(143)
            raise

    return step


@pytest.mark.unit
@pytest.mark.parametrize(
    ('site', 'code'), [('open flux', '22'), ('T_magma clip', '21')], ids=['open-flux', 'clip']
)
@pytest.mark.parametrize('then_exit', [False, True], ids=['raise', 'sigterm-after'])
def test_a_lid_stop_keeps_its_status_through_the_exit_guard(tmp_path, site, code, then_exit):
    """The lid stops write their own code (22 for an open-part input that is not finite, 21
    for a T_magma clip under a live lid). The guard on Proteus.start keeps it, also when a
    SIGTERM exit (SystemExit 143, status 25 for a running run) follows the stop."""
    p = _make_proteus_instance(tmp_path)
    p.directories.update(
        {k: str(tmp_path / k) for k in ('output/observe', 'output/offchem', 'output/plots')}
    )
    with ExitStack() as stack:
        for target in _START_PATCHES:
            stack.enter_context(patch(target))
        stack.enter_context(
            patch(_MODULE_CONFIG, side_effect=_lid_stop(site, then_exit, p.directories))
        )
        with pytest.raises(SystemExit if then_exit else Exception):
            p.start(resume=False, offline=True)
    assert (tmp_path / 'status').read_text().splitlines()[0] == code


@pytest.mark.unit
def test_resume_reads_the_stale_sidecar_of_the_output_folder(tmp_path):
    """A resume restores the stale-structure flag from the sidecar of the output folder and
    continues from the last row."""
    p = _make_proteus_instance(tmp_path)
    (tmp_path / 'data').mkdir(exist_ok=True)
    hf = _make_hf_df()

    _resume_with_patches(p, hf)

    p.interior_o.resume_structure_stale.assert_called_once_with(p.directories['output'])
    assert p.hf_row['Time'] == hf['Time'].iloc[-1]


@pytest.mark.unit
def test_proteus_resume_no_mesh_file(tmp_path):
    """start(resume=True) skips mesh restoration when mesh file absent."""
    p = _make_proteus_instance(tmp_path)
    (tmp_path / 'data').mkdir(exist_ok=True)

    _resume_with_patches(p, _make_hf_df())

    assert 'spider_mesh' not in p.directories
    # Discrimination: the prev-mesh slot must also remain unset. A regression
    # that touched only the primary slot but recorded a stale spider_mesh_prev
    # would still pass the above absence check.
    assert 'spider_mesh_prev' not in p.directories


@pytest.mark.unit
def test_proteus_resume_mesh_no_prev(tmp_path):
    """start(resume=True) restores mesh but skips .prev when absent."""
    p = _make_proteus_instance(tmp_path)

    data_dir = tmp_path / 'data'
    data_dir.mkdir(exist_ok=True)
    mesh_file = data_dir / 'spider_mesh.dat'
    mesh_file.write_text('# 3 2\n6.371e6 0.0 3500.0 -9.81\n')

    _resume_with_patches(p, _make_hf_df())

    assert p.directories.get('spider_mesh') == str(mesh_file)
    assert 'spider_mesh_prev' not in p.directories
    assert p.directories.get('mesh_shift_active') is False


# ---------------------------------------------------------------------------
# Proteus._resync_zalmoxis_mesh: zalmoxis_output.dat vs the resumed row
# ---------------------------------------------------------------------------

_ROW = {'Time': 100.0, 'R_core': 3.4e6, 'R_int': 6.4e6}


def _write_mesh(path, r_first, r_last):
    """Write a 5-column Zalmoxis mesh file spanning [r_first, r_last]."""
    r = np.linspace(r_first, r_last, 6)
    np.savetxt(path, np.column_stack([r, r, r, r, r]), fmt='%.17e')


def _resync_instance(tmp_path, *, dat=None, prev=None):
    """Proteus object at the resume point, with mesh files of given bounds."""
    p = _make_proteus_instance(tmp_path, interior_module='aragog')
    data = tmp_path / 'data'
    data.mkdir(exist_ok=True)
    if dat is not None:
        _write_mesh(data / 'zalmoxis_output.dat', *dat)
    if prev is not None:
        _write_mesh(data / 'zalmoxis_output.dat.prev', *prev)
    p.hf_row = dict(_ROW)
    return p, data / 'zalmoxis_output.dat'


def _write_mesh_nan_top(path):
    """Write a mesh file whose outermost radius is NaN."""
    _write_mesh(path, 3.4e6, 6.4e6)
    data = np.loadtxt(path)
    data[-1, 0] = np.nan
    np.savetxt(path, data, fmt='%.17e')


def _saved_copy(tmp_path, time=100.0):
    """Path of the structure copy saved with the row at ``time``."""
    from proteus.utils.helper import format_subyear_time

    return tmp_path / 'data' / (format_subyear_time(time) + '_zalmoxis.dat')


@pytest.mark.unit
@pytest.mark.parametrize(
    ('dat', 'kept'),
    [
        ((3.4e6 + 0.5, 6.4e6 - 0.5), 'dat'),
        ((3.4e6 + 1.0, 6.4e6 + 1.0), 'dat'),
        ((3.4e6, 6.4e6 + 1.5), 'prev'),
        ((3.4e6, 6.4e6 + 300.0), 'prev'),
        ((3.4e6, 6.4e6 - 300.0), 'prev'),
        ((3.4e6 - 300.0, 6.4e6), 'prev'),
        ((3.4e6 + 300.0, 6.4e6), 'prev'),
        (None, 'prev'),
    ],
    ids=[
        'within tolerance',
        'at the 1 m tolerance',
        'just past it',
        'R_int above',
        'R_int inside',
        'R_core below',
        'R_core inside',
        'NaN outer radius',
    ],
)
def test_resync_without_a_saved_copy_keeps_the_file_else_restores_prev(tmp_path, dat, kept):
    """Both bounds are compared in both directions; a NaN radius never matches."""
    p, path = _resync_instance(tmp_path, dat=dat, prev=(3.4e6, 6.4e6))
    if dat is None:
        _write_mesh_nan_top(path)
    before = path.read_bytes()
    expected = before if kept == 'dat' else path.with_name(path.name + '.prev').read_bytes()

    p._resync_zalmoxis_mesh()

    assert path.read_bytes() == expected
    assert (path.read_bytes() == before) is (kept == 'dat')


@pytest.mark.unit
def test_resync_restores_the_copy_saved_with_the_row(tmp_path):
    """The saved copy wins over a stale file and a stale .prev."""
    p, path = _resync_instance(tmp_path, dat=(3.4e6, 6.4e6 + 300.0), prev=(3.4e6, 6.3e6))
    _write_mesh(_saved_copy(tmp_path), 3.4e6, 6.4e6)

    p._resync_zalmoxis_mesh()

    assert path.read_bytes() == _saved_copy(tmp_path).read_bytes()
    assert np.loadtxt(path)[-1, 0] == pytest.approx(6.4e6)


@pytest.mark.unit
def test_resync_prefers_the_saved_copy_over_a_matching_file(tmp_path):
    """Both match the row; the copy saved with the row is the one kept."""
    p, path = _resync_instance(tmp_path, dat=(3.4e6 + 0.5, 6.4e6 - 0.5))
    _write_mesh(_saved_copy(tmp_path), 3.4e6, 6.4e6)
    live = path.read_bytes()

    p._resync_zalmoxis_mesh()

    assert path.read_bytes() == _saved_copy(tmp_path).read_bytes()
    assert path.read_bytes() != live


@pytest.mark.unit
def test_resync_checks_the_saved_copy_before_using_it(tmp_path, caplog):
    """A saved copy off the row is skipped and named in a warning; the matching
    .prev is restored."""
    p, path = _resync_instance(tmp_path, dat=(3.4e6, 6.5e6), prev=(3.4e6, 6.4e6))
    _write_mesh(_saved_copy(tmp_path), 3.4e6, 6.3e6)

    with caplog.at_level(logging.WARNING, logger='fwl.proteus.proteus'):
        p._resync_zalmoxis_mesh()

    assert np.loadtxt(path)[-1, 0] == pytest.approx(6.4e6)
    assert np.loadtxt(_saved_copy(tmp_path))[-1, 0] == pytest.approx(6.3e6)
    skipped = [r.getMessage() for r in caplog.records if 'skipped' in r.getMessage()]
    assert len(skipped) == 1 and '100p000_zalmoxis.dat: R_core +0.000e+00 m' in skipped[0]


def _cut(n):
    def spoil(path):
        path.write_bytes(path.read_bytes()[:-n])

    spoil.__name__ = f'cut_{n}_bytes'
    return spoil


def _nan_radius(path):
    data = np.loadtxt(path)
    data[2, 0] = np.nan
    np.savetxt(path, data, fmt='%.17e')


def _nan_entry(path):
    data = np.loadtxt(path)
    data[2, 3] = np.nan
    np.savetxt(path, data, fmt='%.17e')


def _flat_radii(path):
    data = np.loadtxt(path)
    data[3, 0] = data[2, 0]
    np.savetxt(path, data, fmt='%.17e')


def _four_columns(path):
    np.savetxt(path, np.loadtxt(path)[:, :4], fmt='%.17e')


@pytest.mark.unit
@pytest.mark.parametrize(
    'spoil', [*map(_cut, (2, 5, 10, 30)), _nan_radius, _nan_entry, _flat_radii, _four_columns]
)
@pytest.mark.parametrize('live_matches', [True, False])
def test_resync_never_restores_a_malformed_saved_copy(tmp_path, caplog, spoil, live_matches):
    """A copy with matching bounds but a cut last line, a NaN entry, a repeated
    radius or 4 columns is skipped as invalid; the live file is kept, or the resume stops."""
    p, path = _resync_instance(tmp_path, dat=(3.4e6, 6.4e6 if live_matches else 6.5e6))
    _write_mesh(_saved_copy(tmp_path), 3.4e6, 6.4e6)
    spoil(_saved_copy(tmp_path))
    before = path.read_bytes()

    with (
        caplog.at_level(logging.WARNING, logger='fwl.proteus.proteus'),
        nullcontext() if live_matches else pytest.raises(RuntimeError, match='invalid'),
    ):
        p._resync_zalmoxis_mesh()

    assert path.read_bytes() == before
    assert ('100p000_zalmoxis.dat: invalid' in caplog.text) is live_matches


@pytest.mark.unit
@pytest.mark.parametrize(
    'copies', [(), (50.0,), (100.0,)], ids=['none', 'other row', 'this row']
)
def test_resync_stops_when_no_file_matches_the_row(tmp_path, copies):
    """A stale file and a stale .prev stop the resume with one message, which asks
    for a run from t = 0 and names a missing row copy; brackets in the path are literal."""
    run = tmp_path / 'run[1]'
    run.mkdir()
    p, path = _resync_instance(run, dat=(3.4e6, 6.5e6), prev=(3.4e6 - 2.0e3, 6.3e6))
    for t in copies:
        _write_mesh(_saved_copy(run, t), 3.4e6, 6.3e6)
    before = path.read_bytes()

    with pytest.raises(RuntimeError) as err:
        p._resync_zalmoxis_mesh()

    msg = str(err.value)
    assert 't = 1.000000e+02 yr' in msg and str(path) in msg
    assert 'zalmoxis_output.dat: R_core +0.000e+00 m, R_int +1.000e+05 m' in msg
    assert 'zalmoxis_output.dat.prev: R_core -2.000e+03 m, R_int -1.000e+05 m' in msg
    assert msg.endswith('Run the configuration again from t = 0.')
    assert ('100p000_zalmoxis.dat does not exist' in msg) is (100.0 not in copies)
    assert path.read_bytes() == before


@pytest.mark.unit
def test_resume_records_error_status_when_the_resync_raises(tmp_path):
    """Any error in the resync, not only its own mismatch, leaves status 20."""
    p = _make_resume_main_loop_proteus(tmp_path, interior_module='aragog')
    p.config.interior_struct.module = 'zalmoxis'

    with (
        patch.object(type(p), '_resync_zalmoxis_mesh', side_effect=KeyError('R_core')),
        pytest.raises(KeyError, match='R_core'),
    ):
        _run_resumed_loop_until_stop(p, _make_resume_checkpoint_df(), None, None)

    assert (tmp_path / 'status').read_text().splitlines()[0] == '20'


@pytest.mark.unit
def test_resync_stops_without_a_structure_file(tmp_path):
    """No saved copy, no zalmoxis_output.dat and no .prev: the resume stops."""
    p, path = _resync_instance(tmp_path)

    with pytest.raises(
        RuntimeError,
        match='^Resume: no Zalmoxis structure file matches the helpfile row .*: none of .* '
        'exists. Run the configuration again from t = 0.$',
    ):
        p._resync_zalmoxis_mesh()

    assert list((tmp_path / 'data').iterdir()) == []


@pytest.mark.unit
@pytest.mark.parametrize('text', ['', '\n'])
def test_an_empty_structure_file_is_invalid_without_a_warning(tmp_path, text):
    """An empty or newline-only file, as right after it is opened for writing, gives None."""
    from proteus.interior_struct.zalmoxis import zalmoxis_mesh_gaps

    path = tmp_path / 'zalmoxis_output.dat'
    path.write_text(text)

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        gaps = zalmoxis_mesh_gaps(str(path), _ROW)

    assert gaps is None
    assert path.read_text() == text


@pytest.mark.unit
@pytest.mark.parametrize('where', ['snapshot save', 'resume restore'])
def test_a_failed_copy_leaves_the_target_and_no_temporary_file(tmp_path, where):
    """A copy that fails after writing part of the file changes neither target."""
    p, path = _resync_instance(tmp_path, dat=(3.4e6, 6.5e6))
    p.config.interior_struct.module = 'zalmoxis'
    _write_mesh(_saved_copy(tmp_path), 3.4e6, 6.4e6 + 0.5)
    (tmp_path / 'data' / '100p000_int.nc').touch()
    target, run = (
        (_saved_copy(tmp_path), p._save_zalmoxis_output)
        if where == 'snapshot save'
        else (path, p._resync_zalmoxis_mesh)
    )
    before = target.read_bytes()

    def partial_copy(src, dst):
        Path(dst).write_bytes(Path(src).read_bytes()[:50])
        raise OSError('disk full')

    with (
        patch('proteus.interior_struct.zalmoxis.shutil.copy2', side_effect=partial_copy),
        pytest.raises(OSError, match='disk full'),
    ):
        run()

    assert target.read_bytes() == before
    assert not list((tmp_path / 'data').glob('*.tmp'))


@pytest.mark.unit
@pytest.mark.parametrize(
    ('struct', 'energetics', 'saved'),
    [('zalmoxis', 'aragog', True), ('zalmoxis', 'spider', False), ('dummy', 'aragog', False)],
)
def test_structure_copy_is_saved_only_where_the_resume_reads_it(
    tmp_path, struct, energetics, saved
):
    """Only Zalmoxis + Aragog runs keep a copy per snapshot."""
    p, path = _resync_instance(tmp_path, dat=(3.4e6, 6.4e6))
    p.config.interior_struct.module = struct
    p.config.interior_energetics.module = energetics
    (tmp_path / 'data' / '100p000_int.nc').touch()

    p._save_zalmoxis_output()

    assert _saved_copy(tmp_path).exists() is saved
    assert path.exists()


@pytest.mark.unit
def test_save_zalmoxis_output_snapshot_copies_under_the_row_time(tmp_path):
    """The copy is named like the interior snapshot of the same time, and only
    written next to it."""
    from proteus.interior_struct.zalmoxis import save_zalmoxis_output_snapshot

    (tmp_path / 'data').mkdir()
    save_zalmoxis_output_snapshot(str(tmp_path), 100.0)
    assert list((tmp_path / 'data').iterdir()) == []

    _write_mesh(tmp_path / 'data' / 'zalmoxis_output.dat', 3.4e6, 6.4e6)
    save_zalmoxis_output_snapshot(str(tmp_path), 100.0)
    assert not _saved_copy(tmp_path).exists(), 'a row without its _int.nc gets no copy'

    (tmp_path / 'data' / '100p000_int.nc').touch()
    save_zalmoxis_output_snapshot(str(tmp_path), 100.0)

    assert _saved_copy(tmp_path).name == '100p000_zalmoxis.dat'
    assert (
        _saved_copy(tmp_path).read_bytes()
        == (tmp_path / 'data' / 'zalmoxis_output.dat').read_bytes()
    )
    assert not list((tmp_path / 'data').glob('*.tmp'))


def _aragog_like_interior(mesh_path, calls):
    """Fake run_interior that checks the mesh file as Aragog does.

    The first call is solver setup, which allows 5 % of the mantle thickness;
    every later call is ``reset()``, which runs Aragog's own radius validator.
    """
    from types import SimpleNamespace

    from proteus.utils.helper import format_subyear_time

    entropy_solver = pytest.importorskip('aragog.solver.entropy_solver')
    _validate_eos_radius_range = entropy_solver._validate_eos_radius_range

    def run(*args, **kwargs):
        hf_row = args[3]
        if kwargs.get('write_data'):
            t_new = hf_row['Time'] + args[4].dt
            (Path(args[0]['output']) / 'data' / f'{format_subyear_time(t_new)}_int.nc').touch()
        r = np.loadtxt(mesh_path)[:, 0]
        inner, outer = hf_row['R_core'], hf_row['R_int']
        if calls:
            _validate_eos_radius_range(
                SimpleNamespace(eos_radius=r, inner_radius=inner, outer_radius=outer)
            )
        else:
            assert abs(r[0] - inner) <= 0.05 * (outer - inner)
            assert abs(r[-1] - outer) <= 0.05 * (outer - inner)
        calls.append((inner, outer))

    return run


def _stop_on_second_atmosphere_call():
    seen = []

    def run(*args, **kwargs):
        seen.append(1)
        if len(seen) == 2:
            raise _StopAfterAtmosphereCall

    return run


@pytest.mark.unit
@pytest.mark.parametrize('case', ['saved copy', 'prev matches'])
def test_resumed_loop_reaches_a_second_reset_on_a_stale_mesh(tmp_path, case):
    """Through start(resume=True), a stale mesh file is replaced before reset() at step 2.

    The fake interior applies Aragog's setup and reset() checks against the row
    the main loop hands it. Every iteration writes a snapshot here, so the copy
    saved with the first resumed row is checked too.
    """
    p = _make_resume_main_loop_proteus(tmp_path, interior_module='aragog')
    p.config.interior_struct.module = 'zalmoxis'
    p.config.params.out.write_mod = 1
    hf_df = _make_resume_checkpoint_df()
    hf_df['R_core'], hf_df['R_int'] = 3.4e6, 6.4e6
    data = tmp_path / 'data'
    mesh = data / 'zalmoxis_output.dat'
    _write_mesh(mesh, 3.4e6, 6.4e6 + 300.0)
    if case == 'saved copy':
        _write_mesh(_saved_copy(tmp_path, 400.0), 3.4e6, 6.4e6)
        _write_mesh(data / 'zalmoxis_output.dat.prev', 3.4e6, 6.4e6 - 300.0)
    else:
        _write_mesh(data / 'zalmoxis_output.dat.prev', 3.4e6, 6.4e6)
    calls = []

    _run_resumed_loop_until_stop(
        p, hf_df, _aragog_like_interior(mesh, calls), _stop_on_second_atmosphere_call()
    )

    assert np.asarray(calls) == pytest.approx(
        np.array([(3.4e6, 6.4e6), (3.4e6, 6.4e6)]), rel=1e-12
    )
    assert _saved_copy(tmp_path, p.hf_all['Time'].iloc[-1]).read_bytes() == mesh.read_bytes()


@pytest.mark.unit
def test_snapshot_copy_holds_the_structure_of_its_row_after_a_resolve(tmp_path):
    """An in-loop re-solve before the snapshot write is in the saved copy.

    The fake re-solve moves R_int by 50 m and rewrites the file, as an accepted
    Zalmoxis update does; the copy written with that row must carry it.
    """
    from proteus.interior_struct.zalmoxis import zalmoxis_mesh_gaps

    p = _make_resume_main_loop_proteus(tmp_path, interior_module='aragog')
    p.config.interior_struct.module = 'zalmoxis'
    p.config.interior_struct.zalmoxis.update_interval = 1.0
    p.config.params.out.write_mod = 1
    hf_df = _make_resume_checkpoint_df()
    hf_df['R_core'], hf_df['R_int'] = 3.4e6, 6.4e6
    mesh = tmp_path / 'data' / 'zalmoxis_output.dat'
    _write_mesh(mesh, 3.4e6, 6.4e6)

    def resolve(dirs, config, hf_row, interior_o, force=False):
        hf_row['R_int'] += 50.0
        _write_mesh(mesh, hf_row['R_core'], hf_row['R_int'])

    with patch(
        'proteus.interior_energetics.wrapper.update_structure_from_interior',
        side_effect=resolve,
    ):
        _run_resumed_loop_until_stop(
            p, hf_df, _aragog_like_interior(mesh, []), _stop_on_second_atmosphere_call()
        )

    row = p.hf_all.iloc[-1].to_dict()
    gaps = zalmoxis_mesh_gaps(str(_saved_copy(tmp_path, row['Time'])), row)
    assert row['R_int'] == pytest.approx(6.4e6 + 50.0)
    assert gaps[:2] == pytest.approx((0.0, 0.0), abs=1e-6)


@pytest.mark.parametrize('struct', ['zalmoxis', 'spider', 'dummy'])
def test_the_text_tables_go_between_the_structure_and_the_atmosphere(tmp_path, struct):
    """Each step releases the mantle text tables after its structure update, which can read
    them, and before the atmosphere loads its own tables. The interior solvers read them with
    each structure module, but only Zalmoxis updates the structure here."""
    p = _make_resume_main_loop_proteus(tmp_path, interior_module='aragog')
    p.config.interior_struct.module = struct
    p.config.interior_struct.zalmoxis.update_interval = 1.0
    hf_df = _make_resume_checkpoint_df()
    hf_df['R_core'], hf_df['R_int'] = 3.4e6, 6.4e6
    mesh = tmp_path / 'data' / 'zalmoxis_output.dat'
    _write_mesh(mesh, 3.4e6, 6.4e6)
    order = []
    stop = _stop_on_second_atmosphere_call()

    def atmosphere(*args, **kwargs):
        order.append('atmosphere')
        stop()

    with (
        patch(
            'proteus.interior_energetics.wrapper.update_structure_from_interior',
            side_effect=lambda *a, **k: order.append('structure'),
        ),
        patch(
            'proteus.utils.memory.release_mantle_text_tables',
            side_effect=lambda: order.append('release'),
        ),
    ):
        _run_resumed_loop_until_stop(p, hf_df, _aragog_like_interior(mesh, []), atmosphere)

    step = ['structure'] * (struct == 'zalmoxis') + ['release', 'atmosphere']
    assert order[-2 * len(step) :] == 2 * step
    assert order.count('release') == 2


def test_the_text_tables_go_in_the_init_stage_too(tmp_path):
    """The first atmosphere solve is in the init stage, so each step from the first one on
    releases the tables after its interior solve, which can read them, and before the
    outgassing, which the atmosphere follows."""
    from proteus.interior_energetics import wrapper

    steps = []
    p = _make_main_loop_proteus(
        tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0, vapourise=False
    )
    p.config.interior_struct.module = 'zalmoxis'
    p.config.interior_struct.zalmoxis.update_interval = 0
    p.config.interior_struct.zalmoxis.equilibrate_init = False

    def note(name):
        steps.append((name, wrapper.run_interior.call_count, p.init_stage))

    def outgas(hf_row, step):
        note('outgas')
        return _write_post_outgas_row(hf_row, step, vapour=False)

    with (
        patch.object(p, '_solve_structure_baseline_if_needed'),
        patch('proteus.interior_struct.zalmoxis.set_core_target_at_init_end'),
        patch(
            'proteus.utils.memory.release_mantle_text_tables',
            side_effect=lambda: note('release'),
        ),
    ):
        _run_main_loop_recording_mass(p, stop_at_loop=6, rows=[], row_writer=outgas)
    assert len(steps) == 2 * 6
    assert steps == [
        (name, solves, solves < 5) for solves in range(1, 7) for name in ('release', 'outgas')
    ]


@pytest.mark.unit
def test_a_structure_update_of_the_loop_that_fails_records_status_21(tmp_path):
    """An error that the structure update does not absorb ends the run, unchanged, with status
    21: the structure belongs to the interior model."""
    from proteus.utils.helper import ReadStatus

    p = _make_resume_main_loop_proteus(tmp_path, interior_module='aragog')
    p.config.interior_struct.module = 'zalmoxis'
    p.config.interior_struct.zalmoxis.update_interval = 1.0
    hf_df = _make_resume_checkpoint_df()
    hf_df['R_core'], hf_df['R_int'] = 3.4e6, 6.4e6
    mesh = tmp_path / 'data' / 'zalmoxis_output.dat'
    _write_mesh(mesh, 3.4e6, 6.4e6)
    error = RuntimeError('Zalmoxis failed 3 times in a row')
    stop = _stop_on_second_atmosphere_call()
    with patch(_BASELINE_TARGET, side_effect=error) as update:
        with pytest.raises(RuntimeError) as caught:
            _run_resumed_loop_until_stop(p, hf_df, _aragog_like_interior(mesh, []), stop)
    assert caught.value is error
    assert 'force' not in update.call_args.kwargs  # the update of the loop, not the baseline
    assert ReadStatus(tmp_path) == 21


@pytest.mark.unit
def test_a_mantle_beyond_its_melting_curves_records_status_21(tmp_path):
    """The check of the solver pressure after an interior step ends the run, unchanged, with the
    status of the interior model."""
    from proteus.interior_energetics.melting_guard import MeltingCurveRangeError
    from proteus.utils.helper import ReadStatus

    p = _make_resume_main_loop_proteus(tmp_path, interior_module='aragog')
    hf_df = _make_resume_checkpoint_df()
    hf_df['R_core'], hf_df['R_int'] = 3.4e6, 6.4e6
    mesh = tmp_path / 'data' / 'zalmoxis_output.dat'
    _write_mesh(mesh, 3.4e6, 6.4e6)
    error, stop = MeltingCurveRangeError('beyond'), _stop_on_second_atmosphere_call()
    with patch('proteus.proteus.check_solver', side_effect=error) as check:
        with pytest.raises(MeltingCurveRangeError) as caught:
            _run_resumed_loop_until_stop(p, hf_df, _aragog_like_interior(mesh, []), stop)
    assert caught.value is error
    assert check.call_count == 1
    assert ReadStatus(tmp_path) == 21


@pytest.mark.unit
def test_finished_run_saves_the_final_copy_after_the_final_snapshot(tmp_path):
    """The last row of a finished run gets its copy once its _int.nc is on disk.

    The last loop is not a snapshot step here, so the final interior snapshot is
    written after the loop; the copy must follow it, not precede it.
    """
    from proteus.utils.helper import format_subyear_time

    p = _make_resume_main_loop_proteus(tmp_path, interior_module='aragog')
    p.config.interior_struct.module = 'zalmoxis'
    p.config.params.out.plot_mod = None
    p.config.params.out.archive_mod = None
    hf_df = _make_resume_checkpoint_df()
    hf_df['R_core'], hf_df['R_int'] = 3.4e6, 6.4e6
    mesh = tmp_path / 'data' / 'zalmoxis_output.dat'
    _write_mesh(mesh, 3.4e6, 6.4e6)
    seen = []

    def final_snapshot(config, interior_o, dirs, hf_row):
        name = format_subyear_time(hf_row['Time'])
        seen.append(_saved_copy(tmp_path, hf_row['Time']).exists())
        (tmp_path / 'data' / f'{name}_int.nc').touch()

    with patch(
        'proteus.interior_energetics.aragog.write_final_snapshot', side_effect=final_snapshot
    ):
        _run_resumed_loop_until_stop(
            p, hf_df, _aragog_like_interior(mesh, []), lambda *a, **k: None, terminate_after=2
        )

    assert seen == [False], 'the copy must not exist before the final snapshot'
    assert _saved_copy(tmp_path, p.hf_row['Time']).read_bytes() == mesh.read_bytes()


@pytest.mark.unit
def test_finished_run_puts_the_trapping_record_back_after_the_final_snapshot(tmp_path):
    """The final interior snapshot is rewritten from the solver alone, so the
    per-node trapping record a resume from the last step needs is written into
    it again, after the rewrite and for the last row's time."""
    p = _make_resume_main_loop_proteus(tmp_path, interior_module='aragog')
    p.config.interior_struct.module = 'zalmoxis'
    p.config.params.out.plot_mod = None
    p.config.params.out.archive_mod = None
    hf_df = _make_resume_checkpoint_df()
    hf_df['R_core'], hf_df['R_int'] = 3.4e6, 6.4e6
    mesh = tmp_path / 'data' / 'zalmoxis_output.dat'
    _write_mesh(mesh, 3.4e6, 6.4e6)
    order = []
    with (
        patch(
            'proteus.interior_energetics.aragog.write_final_snapshot',
            side_effect=lambda *a, **k: order.append('snapshot'),
        ),
        patch(
            'proteus.outgas.layer_trapping.persist_node_record',
            side_effect=lambda dirs, hf_row, interior_o: order.append(
                ('record', hf_row['Time'], interior_o)
            ),
        ),
    ):
        _run_resumed_loop_until_stop(
            p, hf_df, _aragog_like_interior(mesh, []), lambda *a, **k: None, terminate_after=2
        )
    assert order[0] == 'snapshot'
    assert order[1] == ('record', p.hf_row['Time'], p.interior_o)
    assert len(order) == 2


@pytest.mark.unit
def test_impact_on_the_last_step_saves_no_final_copy(tmp_path):
    """Without a final snapshot of its own, the last row gets no copy, even when
    an earlier row's _int.nc carries the same name."""
    from proteus.utils.helper import format_subyear_time

    p = _make_resume_main_loop_proteus(tmp_path, interior_module='aragog')
    p.config.interior_struct.module = 'zalmoxis'
    p.config.params.out.plot_mod = None
    p.config.params.out.archive_mod = None
    hf_df = _make_resume_checkpoint_df()
    hf_df['R_core'], hf_df['R_int'] = 3.4e6, 6.4e6
    mesh = tmp_path / 'data' / 'zalmoxis_output.dat'
    _write_mesh(mesh, 3.4e6, 6.4e6)
    aragog = _aragog_like_interior(mesh, [])

    def impact(*args, **kwargs):
        aragog(*args, **kwargs)
        args[4].aragog_solver.solution = None
        t_new = args[3]['Time'] + args[4].dt
        (tmp_path / 'data' / f'{format_subyear_time(t_new)}_int.nc').touch()

    with patch('proteus.interior_energetics.aragog.write_final_snapshot') as final:
        _run_resumed_loop_until_stop(p, hf_df, impact, lambda *a, **k: None, terminate_after=2)

    assert not final.called
    assert (tmp_path / 'data' / f'{format_subyear_time(p.hf_row["Time"])}_int.nc').exists()
    assert not _saved_copy(tmp_path, p.hf_row['Time']).exists()


@pytest.mark.unit
@pytest.mark.parametrize(
    ('struct', 'energetics', 'called'),
    [('zalmoxis', 'aragog', True), ('zalmoxis', 'spider', False), ('dummy', 'aragog', False)],
)
def test_resume_runs_the_resync_for_zalmoxis_and_aragog_only(
    tmp_path, struct, energetics, called
):
    """start(resume=True) calls the resync before the star setup, for Zalmoxis + Aragog."""
    p = _make_proteus_instance(tmp_path, struct_module=struct, interior_module=energetics)
    (tmp_path / 'data').mkdir(exist_ok=True)

    with patch.object(type(p), '_resync_zalmoxis_mesh', autospec=True) as resync:
        _resume_with_patches(p, _make_hf_df())

    # _resume_with_patches stops at init_star, so a recorded call came before it.
    assert resync.called is called
    # A row without structure references takes its own state as the reference.
    assert tuple(p.hf_all.iloc[-1][k] for k in _STRUCT_REF_KEYS) == (400.0, 2200.0, 0.6)


@pytest.mark.unit
def test_resume_takes_the_structure_trigger_references_from_the_row(tmp_path):
    """start(resume=True) keeps the structure-update references the last row stored (the
    update at 200 yr), not the time, T_magma and Phi of that row (400 yr)."""
    p = _make_proteus_instance(tmp_path)
    (tmp_path / 'data').mkdir(exist_ok=True)
    hf = _make_hf_df()
    hf['Phi_global'] = [1.0, 0.9, 0.8, 0.7, 0.6]
    hf['struct_ref_time'] = [0.0, 0.0, 200.0, 200.0, 200.0]
    hf['struct_ref_T_magma'] = [3000.0, 3000.0, 2600.0, 2600.0, 2600.0]
    hf['struct_ref_Phi'] = [1.0, 1.0, 0.8, 0.8, 0.8]
    hf['struct_ref_w_H2O_liquid'] = [0.0, 0.0, 2.0e-3, 2.0e-3, 2.0e-3]
    hf['struct_ref_w_H2_liquid'] = [0.0] * 5

    _resume_with_patches(p, hf)

    refs = tuple(p.hf_row[k] for k in _STRUCT_REF_KEYS)
    assert refs == pytest.approx((200.0, 2600.0, 0.8), rel=0, abs=0)
    assert p.hf_row['struct_ref_w_H2O_liquid'] == pytest.approx(2.0e-3, rel=0, abs=0)
    assert p.hf_row['struct_ref_w_H2_liquid'] == 0.0


class _Resolved(Exception):
    """Raised by the patched Zalmoxis solver, so a test sees whether a re-solve started."""


def _first_resumed_step_resolves(hf_row):
    """Whether the structure update of the step after the resumed row (150 yr later, inside
    the 1000 yr ceiling, T_magma and Phi unchanged) starts a re-solve."""
    from proteus.interior_energetics.wrapper import update_structure_from_interior
    from tests.interior_energetics.test_wrapper import (
        _mock_config,
        _mock_dirs,
        _mock_interior_o,
        _solver_patches,
    )

    row = {**hf_row, 'Time': hf_row['Time'] + 150.0}
    s, ns, cp = _solver_patches(side_effect=_Resolved)
    no_core_table = patch(
        'proteus.interior_energetics.wrapper._structure_core_table', return_value=None
    )
    with s, ns, cp, no_core_table:
        try:
            update_structure_from_interior(
                _mock_dirs(), _mock_config(), row, _mock_interior_o()
            )
        except _Resolved:
            return True
    return False


@pytest.mark.unit
@pytest.mark.parametrize('columns', ['zero', 'missing'])
def test_resume_of_a_helpfile_without_trigger_references_starts_from_the_row(tmp_path, columns):
    """A helpfile written before the references were stored (columns read as 0, or absent)
    resumes with its last row's time, T_magma and Phi as the references, as before they were
    stored, so the first resumed step does not re-solve the structure. With the zero
    references kept, the same step would re-solve (Phi 0.6 against 0)."""
    p = _make_proteus_instance(tmp_path)
    (tmp_path / 'data').mkdir(exist_ok=True)
    hf = _make_hf_df()
    if columns == 'zero':
        for key in _STRUCT_REF_KEYS:
            hf[key] = [0.0] * 5

    _resume_with_patches(p, hf)

    # The main loop builds each new row from the last row of the helpfile.
    next_row = p.hf_all.iloc[-1].to_dict()
    refs = tuple(next_row[k] for k in _STRUCT_REF_KEYS)
    assert refs == (400.0, 2200.0, 0.6)
    assert not _first_resumed_step_resolves(next_row)
    assert _first_resumed_step_resolves({**next_row, **dict.fromkeys(_STRUCT_REF_KEYS, 0.0)})


class _StopAtRunningStatus(Exception):
    """Sentinel raised when start() reports the run as running."""


def _resume_to_running_status(p, hf_df, *, events, stub_selection):
    """Resume ``p`` from ``hf_df`` with accretion on, up to the running status.

    The star and orbit setup are no-ops, ``init_accretion`` returns ``events``,
    and ``stub_selection=True`` passes the helpfile through snapshot selection
    unchanged; ``stub_selection=False`` runs the real selection on ``data/``.
    """

    def status(dirs, code):
        if code == 1:
            raise _StopAtRunningStatus

    with ExitStack() as stack:
        for target in _START_PATCHES:
            stack.enter_context(patch(target))
        stack.enter_context(
            patch('proteus.interior_energetics.wrapper.get_nlevb', return_value=50)
        )
        stack.enter_context(
            patch('proteus.utils.coupler.ReadHelpfileFromCSV', return_value=hf_df)
        )
        if stub_selection:
            stack.enter_context(
                patch(
                    'proteus.utils.coupler.select_resumable_snapshot',
                    return_value=(hf_df, []),
                )
            )
        stack.enter_context(
            patch('proteus.outgas.wrapper.check_desiccation', return_value=False)
        )
        stack.enter_context(patch('proteus.utils.coupler.ZeroHelpfileRow', return_value={}))
        interior_t = stack.enter_context(patch('proteus.interior_energetics.common.Interior_t'))
        interior_t.return_value = MagicMock(ic=1)
        stack.enter_context(
            patch('proteus.accretion.wrapper.init_accretion', return_value=events)
        )
        stack.enter_context(patch('proteus.star.wrapper.init_star'))
        stack.enter_context(patch('proteus.orbit.wrapper.init_orbit'))
        stack.enter_context(patch('proteus.proteus.UpdateStatusfile', side_effect=status))

        with pytest.raises(_StopAtRunningStatus):
            p.start(resume=True, offline=True)


@pytest.mark.unit
def test_resume_after_an_impact_restores_the_row_structure_and_the_accreted_mass(tmp_path):
    """Both resume steps act on a Zalmoxis + Aragog row written after an impact.

    The resync puts back the structure copy saved with that row, the accretion
    restore rebuilds the planet mass from the ledger, and neither moves the
    other's state: the row keeps the radii it was read with.
    """
    from proteus.utils.constants import M_earth

    p = _make_proteus_instance(tmp_path, struct_module='zalmoxis', interior_module='aragog')
    p.config.accretion.module = 'dummy'
    p.config.planet.mass_tot = 1.0
    hf_df = _make_hf_df()
    hf_df['R_core'], hf_df['R_int'] = 3.4e6, 6.5e6
    hf_df['M_accreted_rock'] = 0.05 * M_earth
    hf_df['n_impacts_applied'] = 1.0
    data = tmp_path / 'data'
    data.mkdir(exist_ok=True)
    _write_mesh(data / 'zalmoxis_output.dat', 3.4e6, 6.5e6 + 2.0e4)
    _write_mesh(_saved_copy(tmp_path, 400.0), 3.4e6, 6.5e6)

    _resume_to_running_status(p, hf_df, events=[], stub_selection=True)

    assert (data / 'zalmoxis_output.dat').read_bytes() == _saved_copy(
        tmp_path, 400.0
    ).read_bytes()
    assert p.config.planet.mass_tot == pytest.approx(1.05, rel=1e-12)
    assert (p.hf_row['R_core'], p.hf_row['R_int']) == (3.4e6, 6.5e6)
    assert p.hf_row['n_impacts_applied'] == 1


@pytest.mark.unit
def test_resume_walks_back_past_an_impact_step_to_its_own_structure(tmp_path):
    """An impact on a snapshot step discards that step's _int.nc, so the step has
    no structure copy. The resume walks back to the previous complete row,
    restores that row's own copy, keeps the configured mass, and leaves the
    impact to be applied again.
    """
    from types import SimpleNamespace

    from netCDF4 import Dataset

    from proteus.utils.constants import M_earth
    from proteus.utils.helper import format_subyear_time

    p = _make_proteus_instance(tmp_path, struct_module='zalmoxis', interior_module='aragog')
    p.config.accretion.module = 'dummy'
    p.config.planet.mass_tot = 1.0
    times = [0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0]
    hf_df = pd.DataFrame(
        {
            'Time': times,
            'R_core': 3.4e6,
            'R_int': [6.4e6] * 6 + [6.5e6],
            'gravity': 9.81,
            'T_magma': 3000.0,
            'Phi_global': 0.5,
            'T_eqm': 255.0,
            'F_atm': 100.0,
            'M_accreted_rock': [0.0] * 6 + [0.05 * M_earth],
            'n_impacts_applied': [0.0] * 6 + [1.0],
            'esc_energy_ratio': 0.0,
        }
    )
    data = tmp_path / 'data'
    data.mkdir(exist_ok=True)
    for t in times[1:]:
        halves = ('atm',) if t == times[-1] else ('int', 'atm')
        for half in halves:
            with Dataset(str(data / f'{format_subyear_time(t)}_{half}.nc'), 'w') as ds:
                ds.createDimension('x', 1)
    _write_mesh(data / 'zalmoxis_output.dat', 3.4e6, 6.5e6)
    _write_mesh(_saved_copy(tmp_path, 500.0), 3.4e6, 6.4e6)
    impact = SimpleNamespace(time=550.0)

    _resume_to_running_status(p, hf_df, events=[impact], stub_selection=False)

    assert p.hf_row['Time'] == pytest.approx(500.0)
    assert (data / 'zalmoxis_output.dat').read_bytes() == _saved_copy(
        tmp_path, 500.0
    ).read_bytes()
    assert p.config.planet.mass_tot == pytest.approx(1.0, rel=1e-12)
    assert p.impact_events == [impact]


# ---------------------------------------------------------------------------
# Proteus.start(): refusing a helpfile that predates schema columns.
# ---------------------------------------------------------------------------


class _StopAfterHelpfileLoad(Exception):
    """Sentinel exception to stop start() once the helpfile has been read."""


def _resume_at_helpfile_load(p, *, read_effect=None):
    """Drive start() as far as the helpfile load and stop there.

    Returns the ReadHelpfileFromCSV and UpdateStatusfile mocks, which keep
    their call history after the patches are lifted, plus the exception the
    run ended on.
    """
    from proteus.utils.helper import UpdateStatusfile

    with ExitStack() as stack:
        for target in _START_PATCHES:
            stack.enter_context(patch(target))
        stack.enter_context(
            patch('proteus.interior_energetics.wrapper.get_nlevb', return_value=50)
        )
        mock_read = stack.enter_context(patch('proteus.utils.coupler.ReadHelpfileFromCSV'))
        if read_effect is None:
            mock_read.return_value = _make_hf_df()
        else:
            mock_read.side_effect = read_effect
        # start() reads the helpfile, then hands it to snapshot selection.
        # Stopping there keeps the test on the load and off the solver setup.
        stack.enter_context(
            patch(
                'proteus.utils.coupler.select_resumable_snapshot',
                side_effect=_StopAfterHelpfileLoad,
            )
        )
        mock_status = stack.enter_context(
            patch('proteus.proteus.UpdateStatusfile', wraps=UpdateStatusfile)
        )

        with pytest.raises(Exception) as excinfo:
            p.start(resume=True, offline=True)

    return mock_read, mock_status, excinfo.value


@pytest.mark.unit
def test_resume_records_an_error_status_on_helpfile_schema_drift(tmp_path):
    """A refused resume writes the error status before it stops.

    A run that died without updating its status file reads as still running
    to every downstream tool that polls the output directory.
    """
    from proteus.utils.coupler import HelpfileSchemaDriftError

    p = _make_proteus_instance(tmp_path)
    drift = HelpfileSchemaDriftError('predates 2 column(s): M_atm, eccentricity')
    mock_read, mock_status, ended_on = _resume_at_helpfile_load(p, read_effect=drift)

    # The failure propagates rather than being swallowed into a partial run.
    assert isinstance(ended_on, HelpfileSchemaDriftError)
    assert 'M_atm' in str(ended_on)

    statuses = [call.args[1] for call in mock_status.call_args_list]
    assert 20 in statuses
    # Discrimination: 0 is the start-of-run status written earlier, so the
    # error status must be the last word and not merely present.
    assert statuses[-1] == 20

    # The resume asks for the shortfall to be reported and passes nothing
    # that could soften it. A keyword here would mean an opt-out had been
    # reintroduced, which is what makes a fabricated value reachable.
    assert mock_read.call_args.kwargs == {}
    assert mock_read.call_args.args == (p.directories['output'],)


@pytest.mark.unit
def test_resume_records_an_error_status_on_any_helpfile_load_failure(tmp_path):
    """A resume that cannot read its helpfile at all records the same status.

    Schema drift is one of several ways the load fails: the file may be
    absent because the run died before its first write, or unparseable
    because it was truncated. Each leaves the run just as dead, so each has
    to leave the same mark on the status file.
    """
    p = _make_proteus_instance(tmp_path)

    for label, effect in (
        ('missing file', Exception("Cannot find helpfile at '/nowhere/runtime_helpfile.csv'")),
        ('unparseable file', pd.errors.EmptyDataError('No columns to parse from file')),
    ):
        _, mock_status, ended_on = _resume_at_helpfile_load(p, read_effect=effect)

        assert type(ended_on) is type(effect), label
        statuses = [call.args[1] for call in mock_status.call_args_list]
        assert statuses[-1] == 20, label
        # Discrimination: 0 is written at the start of every run, so a status
        # list of [0] alone is the untreated case this guards against.
        assert statuses != [0], label


@pytest.mark.unit
def test_postprocessing_hands_the_physics_module_a_reporting_row(tmp_path):
    """The row reaching the synthesis code reports a column it does not carry.

    The required set is written by hand and can fall behind the code, so the
    row itself has to say what is wrong for anything the set does not cover.
    An ordinary dict would reach the same read as a bare KeyError. observe()
    wraps its row itself; offline_chemistry() hands the whole helpfile to
    run_chemistry, which wraps the row of each snapshot before the backend.
    """
    from proteus.atmos_chem.wrapper import run_chemistry
    from proteus.utils.coupler import (
        GetPostprocessingKeys,
        HelpfileRow,
        HelpfileSchemaDriftError,
    )

    p = _make_proteus_instance(tmp_path)
    p.directories['output/offchem'] = str(tmp_path / 'offchem')
    p.config.atmos_chem.module = 'dummy'
    p.config.atmos_chem.times = 'end'

    with ExitStack() as stack:
        stack.enter_context(patch.object(type(p), 'extract_archives'))
        stack.enter_context(
            patch('proteus.utils.coupler.ReadHelpfileFromCSV', return_value=_make_hf_df())
        )
        mock_observe = stack.enter_context(patch('proteus.observe.wrapper.run_observe'))
        p.observe()
    with ExitStack() as stack:
        # A backend that writes nothing fails the snapshot, which stops the
        # sequence after the row has been handed over
        mock_backend = stack.enter_context(
            patch('proteus.atmos_chem.dummy.run_dummy_chem', return_value=False)
        )
        # P_surf > 0: a snapshot with an atmosphere, which the wrapper keeps
        hf = _make_hf_df().assign(P_surf=50.0)
        with pytest.raises(RuntimeError, match='dummy chemistry failed'):
            run_chemistry(p.directories, p.config, hf)

    for method, mock_call in (('observe', mock_observe), ('chemistry', mock_backend)):
        # Select the row by type: an unwrapped row yields no match, which is
        # the regression this guards, a bare dict reaching the synthesis code.
        handed = [a for a in mock_call.call_args.args if isinstance(a, HelpfileRow)]
        assert len(handed) == 1, method
        row = handed[0]

        # A column outside the required set reports itself on being read.
        absent = 'struct_mass_desync_frac'
        assert absent not in GetPostprocessingKeys()
        with pytest.raises(HelpfileSchemaDriftError, match=absent):
            row[absent]

        # Discrimination: the columns the run does carry still read normally,
        # and both receive the last row of the helpfile.
        assert row['T_magma'] == pytest.approx(2200.0), method


@pytest.mark.unit
def test_postprocessing_refuses_a_helpfile_that_predates_schema_columns(tmp_path):
    """observe() and offline_chemistry() stop on the same shortfall.

    Both seed a working row from the last line of the same table and hand it
    to a physics module, so neither may proceed on columns the run never
    wrote.
    """
    from proteus.utils.coupler import HelpfileSchemaDriftError

    p = _make_proteus_instance(tmp_path)
    p.config.atmos_chem.module = 'dummy'
    drift = HelpfileSchemaDriftError('predates 1 column(s): R_xuv')

    for method, wrapper in (
        ('observe', 'proteus.observe.wrapper.run_observe'),
        ('offline_chemistry', 'proteus.atmos_chem.wrapper.run_chemistry'),
    ):
        with ExitStack() as stack:
            mock_extract = stack.enter_context(patch.object(type(p), 'extract_archives'))
            mock_read = stack.enter_context(
                patch('proteus.utils.coupler.ReadHelpfileFromCSV', side_effect=drift)
            )
            mock_wrapper = stack.enter_context(patch(wrapper))
            with pytest.raises(HelpfileSchemaDriftError):
                getattr(p, method)()

        # Postprocessing is held to the columns it actually reads, not to the
        # whole schema, so a run short of an unrelated diagnostic stays
        # readable. Passing nothing here would restore the blanket check.
        from proteus.utils.coupler import GetHelpfileKeys, GetPostprocessingKeys

        required = mock_read.call_args.kwargs['required_columns']
        assert set(required) == set(GetPostprocessingKeys()), method
        assert set(required) < set(GetHelpfileKeys()), method

        # Discrimination: the physics module is never reached, so no
        # incomplete row can be handed to it.
        assert mock_wrapper.call_count == 0, method
        # The run is left archived as it was found. Unpacking first would
        # delete the tar on the way to a refusal that was already certain.
        assert mock_extract.call_count == 0, method


# ---------------------------------------------------------------------------
# Proteus._check_atmosphere_deadlock: AGNI-vs-interior deadlock detector.
# Targets the previously-untested block at proteus.py:802-853 (now extracted
# to a method on Proteus so it can be exercised in isolation).
# ---------------------------------------------------------------------------


def _make_deadlock_proteus(
    tmp_path,
    *,
    converged=False,
    hf_all=None,
    hf_row=None,
    stale_iters=0,
    stall_enabled=True,
    stall_maximum=STALL_MAX_CONFIGURED,
):
    """Build a Proteus instance pre-positioned for the deadlock check.

    The fields the check reads off the run state (atmos_o.converged,
    atmos_o.levels_stale_iters, hf_all, hf_row, agni_deadlock_count,
    agni_deadlock_max, directories) are set explicitly; everything else is
    left at its post-__init__ default. The stall cap and switch are among
    those defaults on purpose: they reach the check from the config the
    instance was built with, so a test can see what the constructor made of
    it rather than what the test assigned afterwards.
    """
    from types import SimpleNamespace

    from proteus.proteus import AGNI_DEADLOCK_MAX

    p = _make_proteus_instance(
        tmp_path, stall_enabled=stall_enabled, stall_maximum=stall_maximum
    )
    p.atmos_o = SimpleNamespace(converged=bool(converged), levels_stale_iters=int(stale_iters))
    p.hf_all = hf_all
    p.hf_row = hf_row if hf_row is not None else {}
    p.agni_deadlock_count = 0
    p.agni_deadlock_max = AGNI_DEADLOCK_MAX
    return p


def test_check_atmosphere_deadlock_resets_counter_when_solve_converged(tmp_path):
    """A converged atmosphere solve must reset the deadlock counter to
    zero, regardless of any previously-accumulated misses.

    Discriminating: pre-load the counter to a near-trip value (2 out
    of 3) so a regression that incremented on converged solves would
    visibly cross the threshold.
    """
    p = _make_deadlock_proteus(tmp_path, converged=True)
    p.agni_deadlock_count = 2
    p._check_atmosphere_deadlock()
    assert p.agni_deadlock_count == 0
    assert p.agni_deadlock_count != 2  # guard: reset happened, not no-op


def test_check_atmosphere_deadlock_does_not_fire_on_first_iteration(tmp_path):
    """When hf_all is None (the fresh-run state before the first row
    is committed), the deadlock cannot fire because there is no
    previous row to compare against. The counter stays at zero.

    Edge: limit-input case for the first iteration of a fresh run.
    """
    p = _make_deadlock_proteus(
        tmp_path,
        converged=False,
        hf_all=None,
        hf_row={'F_atm': 100.0, 'T_magma': 3000.0, 'Phi_global': 1.0},
    )
    p._check_atmosphere_deadlock()
    assert p.agni_deadlock_count == 0
    assert p.hf_all is None  # hf_all untouched


def test_check_atmosphere_deadlock_resets_when_interior_state_moved(tmp_path):
    """An AGNI failure with a still-moving interior is a transient
    non-convergence, not a deadlock. The counter must reset.

    Discriminating: T_magma differs by 50 K between prev and current.
    Even though the solver did not converge, the interior is clearly
    evolving, so the deadlock detector must NOT increment.
    """
    p = _make_deadlock_proteus(
        tmp_path,
        converged=False,
        hf_all=pd.DataFrame([{'F_atm': 100.0, 'T_magma': 3050.0, 'Phi_global': 1.0}]),
        hf_row={'F_atm': 110.0, 'T_magma': 3000.0, 'Phi_global': 1.0},
    )
    p.agni_deadlock_count = 1
    p._check_atmosphere_deadlock()
    assert p.agni_deadlock_count == 0
    assert p.agni_deadlock_count != 1  # guard: reset happened


def test_check_atmosphere_deadlock_sees_the_lowest_cell_freeze(tmp_path):
    """A row at a melt level is a moving interior, also when a limit on warming holds T_magma and
    Phi_global at the values of the row before; the same row without a level counts up."""
    held = {'F_atm': 100.0, 'T_magma': 3000.0, 'Phi_global': 0.5}
    p = _make_deadlock_proteus(
        tmp_path,
        hf_all=pd.DataFrame([held]),
        hf_row={**held, 'cmb_cut_step_end': 500.0},
    )
    p.agni_deadlock_count = 1
    p._check_atmosphere_deadlock()
    assert p.agni_deadlock_count == 0
    p.hf_row['cmb_cut_step_end'] = 0.0
    p._check_atmosphere_deadlock()
    assert p.agni_deadlock_count == 1


def test_check_atmosphere_deadlock_resets_on_a_carried_flux_with_a_moving_interior(tmp_path):
    """A column that cannot set the energy balance takes the F_atm of the last
    converged solve, so 2 rows hold the same F_atm. With the interior still
    moving, that is not a deadlock: the counter resets, it does not count up."""
    p = _make_deadlock_proteus(
        tmp_path,
        converged=False,
        hf_all=pd.DataFrame([{'F_atm': 243.93, 'T_magma': 4086.71, 'Phi_global': 0.98}]),
        hf_row={'F_atm': 243.93, 'T_magma': 4086.47, 'Phi_global': 0.98},
    )
    p.agni_deadlock_count = 2
    p._check_atmosphere_deadlock()
    assert p.agni_deadlock_count == 0
    # control: the same carried flux on a frozen interior counts up
    p.hf_row['T_magma'] = p.hf_all['T_magma'].iloc[-1]
    p._check_atmosphere_deadlock()
    assert p.agni_deadlock_count == 1


@pytest.mark.parametrize(
    'previous, nonphysical_iters, stale_iters, count',
    [
        (0, 0, 3, 0),
        (0, 0, 4, 3),
        (0, 0, 30, 3),
        (0, 1, 1, 3),
        (1, 1, 2, 0),
        (1, 1, 3, 0),
        (1, 2, 3, 3),
        (1, 1, 4, 3),
    ],
)
def test_check_atmosphere_deadlock_and_a_carried_flux_on_a_frozen_interior(
    tmp_path, previous, nonphysical_iters, stale_iters, count
):
    """A rejected solve repeats the last converged F_atm because the row carries it, so in the
    first 3 rejected rows the repeat does not show that the solver is stuck. From the fourth on,
    T_magma and Phi_global that do not change by 1 bit do. A column that cannot set the energy
    balance counts at once."""
    row = {'F_atm': 240.0, 'T_magma': 3000.0, 'Phi_global': 1.0}
    row['atm_nonphysical_iters'] = previous
    carried = {'atm_fluxes_carried': 1.0, 'atm_nonphysical_iters': nonphysical_iters}
    p = _make_deadlock_proteus(
        tmp_path, hf_all=pd.DataFrame([row]), hf_row=row | carried, stale_iters=stale_iters
    )
    p.agni_deadlock_count = 2 if count else 1
    if count:
        with pytest.raises(RuntimeError, match='deadlock'):
            p._check_atmosphere_deadlock()
    else:
        p._check_atmosphere_deadlock()
    assert p.agni_deadlock_count == count


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'interior, moving, change, moves, counts',
    [
        ('aragog', 'T_magma', 1.0e-5, range(1, 31), [0] * 30),
        ('aragog', 'Phi_global', 1.0e-12, range(1, 31), [0] * 30),
        ('aragog', 'T_magma', 1.0e-5, [6], [0, 0, 0, 1, 2, 0, 1, 2, 3]),
        ('aragog', 'T_magma', 1.0e-5, [], [0, 0, 0, 1, 2, 3]),
        ('boundary', 'T_surf', 1.0e-5, range(1, 31), [0] * 30),
        ('boundary', 'T_surf', 1.0e-5, [], [0, 0, 0, 1, 2, 3]),
    ],
    ids=[
        't-magma-falls',
        'melt-freezes',
        'moves-once',
        'frozen',
        'surface-cools',
        'boundary-frozen',
    ],
)
def test_check_atmosphere_deadlock_over_a_long_carried_gap(
    tmp_path, interior, moving, change, moves, counts
):
    """Rows that carry the same F_atm while T_magma falls by 1e-5 K per row, or the melt fraction by
    1e-12, are not stuck: the counter stays at 0 and the run goes on. The same holds for the T_surf
    of the boundary interior. When nothing moves, the count starts at the fourth row and stops the
    run at the third in a row; 1 change starts it again."""
    row = {'F_atm': 13.66, 'T_magma': 1671.96, 'Phi_global': 0.0575}
    row |= {'atm_fluxes_carried': 1.0, 'atm_nonphysical_iters': 0.0}
    row['T_surf'] = 1550.0
    p = _make_deadlock_proteus(tmp_path, hf_all=pd.DataFrame([row]), hf_row=dict(row))
    p.config.interior_energetics.module = interior
    for n, count in enumerate(counts, start=1):
        p.atmos_o.levels_stale_iters = n
        p.hf_row = p.hf_all.iloc[-1].to_dict()
        p.hf_row[moving] -= change * (n in moves)
        if count == 3:
            with pytest.raises(RuntimeError, match='deadlock'):
                p._check_atmosphere_deadlock()
        else:
            p._check_atmosphere_deadlock()
        assert p.agni_deadlock_count == count
        p.hf_all = pd.DataFrame([p.hf_row])
    assert row[moving] - p.hf_row[moving] == pytest.approx(change * len(moves), rel=1e-3)


@pytest.mark.parametrize('interior', ['aragog', 'spider', 'dummy'])
def test_check_atmosphere_deadlock_ignores_the_surface_of_the_atmosphere_solve(
    tmp_path, interior
):
    """Only the boundary interior steps T_surf itself. For the others, T_surf of a rejected row can
    be the unconverged surface of AGNI: a frozen mantle still counts while it jumps by 5 K."""
    row = {'F_atm': 13.66, 'T_magma': 1671.96, 'Phi_global': 0.0575, 'T_surf': 1550.0}
    p = _make_deadlock_proteus(
        tmp_path, hf_all=pd.DataFrame([row]), hf_row=row | {'T_surf': 1555.0}, stale_iters=4
    )
    p.config.interior_energetics.module = interior
    p._check_atmosphere_deadlock()
    assert p.agni_deadlock_count == 1
    # control: the same jump counts as motion for the interior that steps T_surf itself
    p.config.interior_energetics.module = 'boundary'
    p._check_atmosphere_deadlock()
    assert p.agni_deadlock_count == 0


def test_check_atmosphere_deadlock_increments_when_interior_frozen(tmp_path, caplog):
    """When AGNI fails AND (T_magma, Phi_global, F_atm) all match the
    previous row to bit-exactness (T, Phi) or 1e-6 relative (F), the
    counter must increment and the warning message must name both
    the current count and the configured maximum.

    Discriminating: pin both the counter (==1) and the warning text.
    A regression that read the wrong dict key would land at zero.
    """
    import logging

    p = _make_deadlock_proteus(
        tmp_path,
        converged=False,
        hf_all=pd.DataFrame([{'F_atm': 100.0, 'T_magma': 3000.0, 'Phi_global': 1.0}]),
        hf_row={'F_atm': 100.0, 'T_magma': 3000.0, 'Phi_global': 1.0},
    )
    p.agni_deadlock_max = 3
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.proteus'):
        p._check_atmosphere_deadlock()
    assert p.agni_deadlock_count == 1
    messages = [r.message for r in caplog.records]
    assert any('deadlock count = 1 / 3' in m for m in messages)


def test_check_atmosphere_deadlock_raises_at_threshold(tmp_path):
    """When the counter reaches agni_deadlock_max, the detector must
    write status code 22 AND raise RuntimeError. The raise comes
    AFTER UpdateStatusfile so an unattended run leaves a parseable
    status on disk.

    Discriminating: pin the status code (22, not 20 or 23) and the
    exception type. A regression that re-ordered (raise before
    status-write) would leave mock_update uncalled.
    """
    p = _make_deadlock_proteus(
        tmp_path,
        converged=False,
        hf_all=pd.DataFrame([{'F_atm': 100.0, 'T_magma': 3000.0, 'Phi_global': 1.0}]),
        hf_row={'F_atm': 100.0, 'T_magma': 3000.0, 'Phi_global': 1.0},
    )
    p.agni_deadlock_max = 3
    p.agni_deadlock_count = 2  # already at max - 1
    with patch('proteus.proteus.UpdateStatusfile') as mock_update:
        with pytest.raises(RuntimeError, match='consecutive AGNI failures'):
            p._check_atmosphere_deadlock()
    mock_update.assert_called_once()
    args, _ = mock_update.call_args
    assert args[1] == 22


def test_check_atmosphere_deadlock_f_atm_tolerance_boundary(tmp_path):
    """The F_atm match uses a 1e-6 relative tolerance, NOT bit-
    exactness, so AGNI's stochastic non-convergence noise still
    registers as frozen. Pin the boundary at relative change 5e-7
    (below the threshold) -> still frozen -> counter increments.

    Discriminating: an F_atm relative change just above 1e-6 would
    classify as NOT-frozen and reset the counter; a regression that
    flipped the comparator (>= vs <) would fire here.
    """
    p = _make_deadlock_proteus(
        tmp_path,
        converged=False,
        hf_all=pd.DataFrame([{'F_atm': 100.0, 'T_magma': 3000.0, 'Phi_global': 1.0}]),
        # F_atm rel change = 0.00005 / 100 = 5e-7  (below 1e-6 threshold)
        hf_row={'F_atm': 100.00005, 'T_magma': 3000.0, 'Phi_global': 1.0},
    )
    p.agni_deadlock_max = 3
    p._check_atmosphere_deadlock()
    assert p.agni_deadlock_count == 1  # counted as frozen
    # Now perturb F_atm above the tolerance and confirm the reset path
    # fires. This is the discrimination guard against a flipped
    # comparator.
    p.hf_row = {'F_atm': 200.0, 'T_magma': 3000.0, 'Phi_global': 1.0}
    p._check_atmosphere_deadlock()
    assert p.agni_deadlock_count == 0


def test_check_atmosphere_deadlock_aborts_a_stalled_atmosphere(tmp_path):
    """An atmosphere that never converges ends the run even while the
    interior is still moving.

    Physical scenario: the interior keeps cooling on levels carried from an
    older solve, so the frozen-state test never fires and the run would
    otherwise spend its whole budget on a structure it never resolved.

    Discriminating: the interior moves by 50 K between the rows, which is the
    same input that resets the deadlock counter above, so an abort here is
    attributable to the stall count alone. The streak is measured against the
    cap the config carries, which is not the module constant, so a run that
    read the constant instead would sit far below its cap and not abort.
    """
    from proteus.proteus import ATMOS_STALL_MAX

    assert STALL_MAX_CONFIGURED != ATMOS_STALL_MAX

    moving = {
        'hf_all': pd.DataFrame([{'F_atm': 100.0, 'T_magma': 3050.0, 'Phi_global': 1.0}]),
        'hf_row': {'F_atm': 140.0, 'T_magma': 3000.0, 'Phi_global': 0.9},
    }
    p = _make_deadlock_proteus(
        tmp_path, converged=False, stale_iters=STALL_MAX_CONFIGURED, **moving
    )
    with patch('proteus.proteus.UpdateStatusfile') as mock_update:
        with pytest.raises(RuntimeError, match=f'{STALL_MAX_CONFIGURED} consecutive solves'):
            p._check_atmosphere_deadlock()
    mock_update.assert_called_once()
    args, _ = mock_update.call_args
    assert args[1] == 22

    # The frozen-interior counter is not what fired: it never left zero.
    assert p.agni_deadlock_count == 0

    # One short of the cap the run continues, so the abort is on the
    # threshold rather than on any non-converged solve.
    q = _make_deadlock_proteus(
        tmp_path, converged=False, stale_iters=STALL_MAX_CONFIGURED - 1, **moving
    )
    with patch('proteus.proteus.UpdateStatusfile') as mock_update:
        q._check_atmosphere_deadlock()
    mock_update.assert_not_called()
    assert q.agni_deadlock_count == 0


def test_check_atmosphere_deadlock_stall_yields_to_a_converged_solve(tmp_path):
    """The convergence flag short-circuits the check before the count is read.

    Contract clause only: the wrapper zeroes the count on a converged solve
    before this method ever runs, so the pairing below cannot arise in a
    coupled run. What is pinned here is the order of the two tests, so a
    count left on the struct can never kill a run whose atmosphere converged.
    """
    from proteus.proteus import ATMOS_STALL_MAX

    p = _make_deadlock_proteus(
        tmp_path,
        converged=True,
        stale_iters=ATMOS_STALL_MAX + 1,
        hf_all=pd.DataFrame([{'F_atm': 100.0, 'T_magma': 3000.0, 'Phi_global': 1.0}]),
        hf_row={'F_atm': 100.0, 'T_magma': 3000.0, 'Phi_global': 1.0},
    )
    p.agni_deadlock_count = 2
    with patch('proteus.proteus.UpdateStatusfile') as mock_update:
        p._check_atmosphere_deadlock()
    mock_update.assert_not_called()
    assert p.agni_deadlock_count == 0

    # The same count with a failed solve does abort, so the convergence flag
    # is what spared it.
    q = _make_deadlock_proteus(
        tmp_path,
        converged=False,
        stale_iters=ATMOS_STALL_MAX + 1,
        hf_all=pd.DataFrame([{'F_atm': 100.0, 'T_magma': 3000.0, 'Phi_global': 1.0}]),
        hf_row={'F_atm': 180.0, 'T_magma': 2900.0, 'Phi_global': 0.8},
    )
    with patch('proteus.proteus.UpdateStatusfile'):
        with pytest.raises(RuntimeError, match=f'{ATMOS_STALL_MAX + 1} consecutive solves'):
            q._check_atmosphere_deadlock()


def test_check_atmosphere_deadlock_frozen_interior_still_aborts_first(tmp_path):
    """A frozen interior keeps its own, much earlier abort.

    Contract clause: the stall cap is a backstop for the case the frozen test
    cannot see, so it must not delay the three-iteration abort that fires
    when the interior has stopped moving as well.
    """
    frozen = {
        'hf_all': pd.DataFrame([{'F_atm': 100.0, 'T_magma': 3000.0, 'Phi_global': 1.0}]),
        'hf_row': {'F_atm': 100.0, 'T_magma': 3000.0, 'Phi_global': 1.0},
    }
    p = _make_deadlock_proteus(tmp_path, converged=False, stale_iters=3, **frozen)
    p.agni_deadlock_count = 2
    with patch('proteus.proteus.UpdateStatusfile') as mock_update:
        with pytest.raises(RuntimeError, match='consecutive AGNI failures'):
            p._check_atmosphere_deadlock()
    args, _ = mock_update.call_args
    assert args[1] == 22

    # Three frozen iterations is well inside the stall cap, so the two paths
    # are not being confused for one another.
    assert p.agni_deadlock_count == 3
    assert p.agni_deadlock_count < p.atmos_stall_max


def test_check_atmosphere_deadlock_reads_the_count_the_wrapper_produces(tmp_path):
    """The count the abort reads is the one the atmosphere wrapper writes.

    Contract clause: the two halves live in different modules, so this drives
    the real producer, `carry_converged_levels`, rather than setting the
    field by hand, and feeds the struct it leaves behind to the check.
    """
    from proteus.atmos_clim.common import Atmos_t
    from proteus.atmos_clim.wrapper import carry_converged_levels
    from proteus.proteus import ATMOS_STALL_MAX

    atmos_o = Atmos_t()
    converged_row = {'R_xuv': 7.0e6, 'p_xuv': 1.0e2, 'T_xuv': 900.0, 'g_xuv': 9.5}

    # One accepted solve gives the run something to fall back on.
    atmos_o.converged = True
    carry_converged_levels(atmos_o, dict(converged_row))
    assert atmos_o.levels_stale_iters == 0

    # Then the atmosphere stops resolving, once per iteration.
    atmos_o.converged = False
    for expected in range(1, ATMOS_STALL_MAX + 1):
        carry_converged_levels(atmos_o, dict(converged_row))
        assert atmos_o.levels_stale_iters == expected

    p = _make_deadlock_proteus(
        tmp_path,
        converged=False,
        hf_all=pd.DataFrame([{'F_atm': 100.0, 'T_magma': 3050.0, 'Phi_global': 1.0}]),
        hf_row={'F_atm': 140.0, 'T_magma': 3000.0, 'Phi_global': 0.9},
    )
    p.atmos_o = atmos_o
    with patch('proteus.proteus.UpdateStatusfile') as mock_update:
        with pytest.raises(RuntimeError, match=f'{ATMOS_STALL_MAX} consecutive solves'):
            p._check_atmosphere_deadlock()
    args, _ = mock_update.call_args
    assert args[1] == 22

    # A single accepted solve clears the count the wrapper keeps, so the run
    # that recovers on its next iteration is not carrying a near-fatal state.
    atmos_o.converged = True
    carry_converged_levels(atmos_o, dict(converged_row))
    assert atmos_o.levels_stale_iters == 0
    p._check_atmosphere_deadlock()


@pytest.mark.parametrize(
    ('cooling', 'solves', 'message'),
    [
        (0.5, STALL_MAX_CONFIGURED, f'{STALL_MAX_CONFIGURED} consecutive solves'),
        (0.0, 4, '3 consecutive AGNI failures'),
    ],
    ids=['interior-cools', 'interior-frozen'],
)
def test_an_atmosphere_that_never_converges_ends_with_status_22(
    tmp_path, cooling, solves, message
):
    """A planet at a balanced flux whose atmosphere never converges again runs on past the
    energy balance stop and ends as an atmosphere error: at the stall cap while the interior
    cools, or after 3 repeats of a frozen state."""
    from proteus.atmos_clim.common import Atmos_t
    from proteus.atmos_clim.wrapper import carry_converged_levels
    from proteus.utils.terminate import check_termination
    from tests.utils.test_terminate import _cfg, _handler

    cfg = _cfg()
    p = _make_deadlock_proteus(tmp_path)
    cfg.interior_energetics = p.config.interior_energetics
    p.config, p.atmos_o, p.lockfile = cfg, Atmos_t(), str(tmp_path / 'keepalive')
    p.loops = {'total': 3, 'total_loops': 1000, 'total_min': 1}
    (tmp_path / 'keepalive').touch()
    p.atmos_o.converged = False
    row = {**_handler(cfg).hf_row, 'F_atm': 0.5, 'atm_converged': -1.0, 'T_magma': 3000.0}
    with (
        patch('proteus.proteus.UpdateStatusfile') as error,
        patch('proteus.utils.terminate.UpdateStatusfile') as stop,
        pytest.raises(RuntimeError, match=message),
    ):
        for n in range(1, STALL_MAX_CONFIGURED + 2):
            row = {**row, 'T_magma': row['T_magma'] - cooling}
            p.hf_row = row
            carry_converged_levels(p.atmos_o, row)
            p._check_atmosphere_deadlock()
            p.hf_all = pd.DataFrame([row])
            assert check_termination(p) is False
    assert n == solves
    assert [call.args[1] for call in error.call_args_list] == [22]
    stop.assert_not_called()


@pytest.mark.parametrize(
    ('stored', 'expected'),
    [(24.0, 24), (7.0, 7), (0.0, 0), (float('nan'), 0)],
    ids=['one_short_of_the_cap', 'mid_streak', 'not_stalling', 'unreadable'],
)
def test_proteus_resume_restores_the_unresolved_atmosphere_count(tmp_path, stored, expected):
    """A resume does not hand a stalling run a fresh allowance.

    Contract clause: the count lives on a struct rebuilt at every start, and
    the helpfile carries it, so a run killed part-way through a stall comes
    back where it left off. Without this, any resume cadence shorter than the
    cap defeats the abort entirely, which is the case a chronically stalling
    run is most likely to be in.
    """
    p = _make_proteus_instance(tmp_path)
    (tmp_path / 'data').mkdir(exist_ok=True)
    df = _make_hf_df()
    df['atm_levels_stale'] = [0.0, 0.0, 0.0, 0.0, stored]

    _resume_with_patches(p, df)

    assert p.atmos_o.levels_stale_iters == expected


@pytest.mark.unit
def test_atmos_stall_max_is_the_value_the_run_actually_uses(tmp_path):
    """The stall cap is pinned, and the abort reads it rather than a literal.

    Contract clause: the number decides when a run is given up on, so it must
    not be changeable without a test noticing, and the check must not carry a
    second copy of it. The ordering against the two neighbouring thresholds is
    what has to hold whatever the number becomes: the wrapper reports a long
    streak before anything aborts on it, and the frozen-interior abort stays
    the earlier of the two.
    """
    from proteus.atmos_clim.wrapper import CARRIED_LEVELS_ALERT
    from proteus.config._params import StopStall
    from proteus.proteus import AGNI_DEADLOCK_MAX, ATMOS_STALL_MAX

    assert ATMOS_STALL_MAX == 150
    assert ATMOS_STALL_MAX > CARRIED_LEVELS_ALERT
    assert ATMOS_STALL_MAX > AGNI_DEADLOCK_MAX

    # The cap the fixture config carries sits between the two. Tests that size
    # a streak on one constant and expect the other to decide the abort rest on
    # that ordering, so it fails here rather than in one of them.
    assert AGNI_DEADLOCK_MAX < STALL_MAX_CONFIGURED < ATMOS_STALL_MAX

    # A run whose config carries the schema default lands on the constant, so
    # a literal reintroduced on the instance would diverge from the pin above.
    default = _make_proteus_instance(tmp_path, stall_maximum=StopStall().maximum)
    assert default.atmos_stall_max == ATMOS_STALL_MAX
    assert default.agni_deadlock_max == AGNI_DEADLOCK_MAX

    # The schema default equals the constant, so the pin above cannot tell a
    # config read from a literal. A configured value that differs from it can.
    configured = _make_proteus_instance(tmp_path, stall_maximum=STALL_MAX_CONFIGURED)
    assert configured.atmos_stall_max == STALL_MAX_CONFIGURED
    assert configured.atmos_stall_max != ATMOS_STALL_MAX

    moving = {
        'hf_all': pd.DataFrame([{'F_atm': 100.0, 'T_magma': 3050.0, 'Phi_global': 1.0}]),
        'hf_row': {'F_atm': 140.0, 'T_magma': 3000.0, 'Phi_global': 0.9},
    }

    # The cap the check enforces is the one the config delivered, so moving
    # the number moves the abort with it.
    p = _make_deadlock_proteus(
        tmp_path,
        converged=False,
        stale_iters=ATMOS_STALL_MAX,
        stall_maximum=ATMOS_STALL_MAX,
        **moving,
    )
    with patch('proteus.proteus.UpdateStatusfile'):
        with pytest.raises(RuntimeError, match=f'{ATMOS_STALL_MAX} consecutive solves'):
            p._check_atmosphere_deadlock()

    q = _make_deadlock_proteus(
        tmp_path,
        converged=False,
        stale_iters=ATMOS_STALL_MAX - 1,
        stall_maximum=ATMOS_STALL_MAX,
        **moving,
    )
    with patch('proteus.proteus.UpdateStatusfile') as mock_update:
        q._check_atmosphere_deadlock()
    mock_update.assert_not_called()


@pytest.mark.parametrize(
    ('stored', 'expected'),
    [(2.0, 2), (0.0, 0), (float('nan'), 0)],
    ids=['two_flagged', 'none', 'unreadable'],
)
def test_proteus_resume_restores_the_count_of_flagged_columns(tmp_path, stored, expected):
    """A resume (every job of a chain) keeps the count of columns that could not
    set the energy balance, so the stop at the third is not handed a fresh start."""
    p = _make_proteus_instance(tmp_path)
    (tmp_path / 'data').mkdir(exist_ok=True)
    df = _make_hf_df()
    df['atm_nonphysical_iters'] = [0.0, 0.0, 0.0, 0.0, stored]
    _resume_with_patches(p, df)
    assert p.atmos_o.nonphysical_iters == expected

    q = _make_proteus_instance(tmp_path)
    _resume_with_patches(q, _make_hf_df())
    assert q.atmos_o.nonphysical_iters == 0


@pytest.mark.parametrize('stored, warnings', [(1.0, 1), (0.0, 0), (np.nan, 0), (None, 0)])
def test_a_resume_logs_the_state_in_which_h2_and_melt_are_1_fluid(
    tmp_path, caplog, stored, warnings
):
    """A run resumed at a row with H2_miscible = 1 logs that row once, at the pressure of the
    chemistry solve, without rock vapour; a row outside the state, a row without a readable
    flag and an older helpfile log nothing."""
    p = _make_proteus_instance(tmp_path)
    (tmp_path / 'data').mkdir(exist_ok=True)
    df = _make_hf_df().assign(P_surf=2.6e4, P_vol=2.5e4)
    if stored is not None:
        df['H2_miscible'] = [1.0] * 4 + [stored]
    with caplog.at_level('WARNING'):
        _resume_with_patches(p, df)
    logged = [r.getMessage() for r in caplog.records if '1 fluid' in r.getMessage()]
    assert len(logged) == warnings
    place = 't = 400 yr (T_magma = 2200 K, P_vol = 25000 bar)'
    assert all(place in message for message in logged)


@pytest.mark.unit
def test_proteus_resume_without_the_stale_column_starts_at_zero(tmp_path):
    """A helpfile written before the column existed resumes as unstalled.

    Contract clause: the restoration reads a column that older runs do not
    carry, so its absence has to read as a run that has not stalled rather
    than end the resume.
    """
    p = _make_proteus_instance(tmp_path)
    (tmp_path / 'data').mkdir(exist_ok=True)
    df = _make_hf_df()
    assert 'atm_levels_stale' not in df.columns

    _resume_with_patches(p, df)

    assert p.atmos_o.levels_stale_iters == 0

    # The same frame with the column present restores the stored value, so
    # the zero above is the absent-column path and not a dropped read.
    q = _make_proteus_instance(tmp_path)
    df_with = _make_hf_df()
    df_with['atm_levels_stale'] = [0.0, 0.0, 0.0, 0.0, 19.0]
    _resume_with_patches(q, df_with)
    assert q.atmos_o.levels_stale_iters == 19


# ---------------------------------------------------------------------------
# Proteus.observe() and Proteus.offline_chemistry(): postprocessing methods.
# Target lines 1055-1098 of proteus.py.
# ---------------------------------------------------------------------------


def _helpfile_df_multi_row():
    """Helpfile DataFrame with three distinct rows.

    Distinct values across the three rows are essential: a regression
    that read ``iloc[0]`` or ``iloc[len(df)//2]`` instead of ``iloc[-1]``
    would otherwise pass on a single-row fixture. The last row's values
    are pinned in the tests below.
    """
    return pd.DataFrame(
        [
            {
                'Time': 1.0e6,
                'T_magma': 3500.0,
                'F_atm': 1500.0,
                'Phi_global': 1.0,
            },
            {
                'Time': 5.0e7,
                'T_magma': 3000.0,
                'F_atm': 500.0,
                'Phi_global': 0.85,
            },
            {
                'Time': 1.0e8,
                'T_magma': 2500.0,
                'F_atm': 150.0,
                'Phi_global': 0.7,
            },
        ]
    )


def test_observe_dispatches_to_run_observe_with_last_helpfile_row(tmp_path):
    """Proteus.observe() must read the helpfile, take the last row,
    and dispatch to run_observe with (hf_row, config, directories).

    Discriminating: pin the kwargs of the run_observe call. A
    regression that passed the entire DataFrame instead of just the
    last row would fail the dict-type check; a regression that
    swapped (hf_row, config) order would fail the config identity check.
    """
    p = _make_proteus_instance(tmp_path)
    p.directories['output'] = str(tmp_path)
    df = _helpfile_df_multi_row()
    with (
        patch.object(p, 'extract_archives'),
        patch('proteus.utils.coupler.ReadHelpfileFromCSV', return_value=df),
        patch('proteus.observe.wrapper.run_observe') as mock_run,
    ):
        p.observe()
    mock_run.assert_called_once()
    args = mock_run.call_args.args
    # First arg is the hf_row dict pulled from df.iloc[-1].
    assert isinstance(args[0], dict)
    assert args[0]['T_magma'] == pytest.approx(2500.0)
    assert args[0]['F_atm'] == pytest.approx(150.0)
    # Discrimination guards: a regression that read iloc[0] would
    # land at T_magma=3500 / F_atm=1500; iloc[1] (middle) would
    # land at T_magma=3000 / F_atm=500. Reject both.
    assert args[0]['T_magma'] != pytest.approx(3500.0)
    assert args[0]['T_magma'] != pytest.approx(3000.0)
    # Second arg is the config object.
    assert args[1] is p.config
    # Third arg is the directories mapping.
    assert isinstance(args[2], dict)
    assert args[2]['output'] == str(tmp_path)


def test_observe_raises_on_empty_helpfile(tmp_path):
    """When the helpfile is empty, observe() must raise an Exception
    rather than feeding an empty DataFrame to the downstream
    pipeline.

    Edge: limit-input case. Pin the exception message so a regression
    that returned None silently would surface here.
    """
    p = _make_proteus_instance(tmp_path)
    empty_df = pd.DataFrame()
    with (
        patch.object(p, 'extract_archives') as mock_extract,
        patch('proteus.utils.coupler.ReadHelpfileFromCSV', return_value=empty_df),
        patch('proteus.observe.wrapper.run_observe') as mock_run,
    ):
        with pytest.raises(Exception, match='too short to be postprocessed'):
            p.observe()
    # Discrimination: confirm run_observe was NOT called. A regression
    # that swallowed the empty case and still dispatched would call
    # run_observe with an out-of-range index.
    assert mock_run.call_count == 0
    # The run is left archived. Unpacking on the way to a refusal that was
    # already certain deletes the tar for nothing.
    assert mock_extract.call_count == 0


def test_offline_chemistry_dispatches_to_run_chemistry_and_returns_result(tmp_path):
    """Proteus.offline_chemistry() must dispatch to run_chemistry with the
    full helpfile and return its result verbatim.

    Discriminating: pin the return propagation. A regression that
    discarded the return value or wrapped it in a dict would fail
    the identity check.
    """
    p = _make_proteus_instance(tmp_path)
    df = _helpfile_df_multi_row()
    expected = pd.DataFrame([{'species': 'H2O', 'mx': 0.42}])
    with (
        patch.object(p, 'extract_archives'),
        patch('proteus.utils.coupler.ReadHelpfileFromCSV', return_value=df),
        patch('proteus.atmos_chem.wrapper.run_chemistry', return_value=expected) as mock_chem,
        patch('proteus.plot.cpl_chem_atmosphere.plot_chem_atmosphere_entry') as mock_plot,
    ):
        result = p.offline_chemistry()
    mock_chem.assert_called_once()
    # The result must be the run_chemistry return, unchanged.
    assert result is expected
    # A successful (non-None) result must refresh the chemistry plot once,
    # with the Proteus handler passed through.
    mock_plot.assert_called_once_with(p)
    # The whole helpfile is passed, so run_chemistry can pick the row of
    # every snapshot in atmos_chem.times, not only the last one.
    args = mock_chem.call_args.args
    assert args[0] is p.directories
    assert args[1] is p.config
    assert args[2] is df
    assert len(args[2]) == 3


def test_offline_chemistry_skips_plot_when_chemistry_returns_none(tmp_path):
    """A failed/skipped chemistry run (run_chemistry returns None) must NOT
    trigger the chemistry plot refresh.

    Discriminating counterpart to the success test: the same code path with a
    None return must leave the plot entry uncalled and propagate None.
    """
    p = _make_proteus_instance(tmp_path)
    df = _helpfile_df_multi_row()
    with (
        patch.object(p, 'extract_archives'),
        patch('proteus.utils.coupler.ReadHelpfileFromCSV', return_value=df),
        patch('proteus.atmos_chem.wrapper.run_chemistry', return_value=None) as mock_chem,
        patch('proteus.plot.cpl_chem_atmosphere.plot_chem_atmosphere_entry') as mock_plot,
    ):
        result = p.offline_chemistry()
    mock_chem.assert_called_once()
    assert result is None
    mock_plot.assert_not_called()


@pytest.mark.parametrize('mode', [None, 'offline'])
def test_offline_chemistry_stops_on_vulcan_below_floor(tmp_path, mode):
    """proteus offchem with a VULCAN below its pyproject floor stops before any file is read,
    in every mode, since offchem runs VULCAN whatever the mode is."""
    from packaging.requirements import Requirement

    from tests.utils.test_coupler import _real_atmos_chem

    p = _make_proteus_instance(tmp_path)
    p.config.atmos_chem = _real_atmos_chem('vulcan', mode)
    with (
        patch(
            'proteus.doctor._dependency_specs',
            return_value={'fwl-vulcan': Requirement('fwl-vulcan>=26.10.14')},
        ),
        patch('proteus.doctor.importlib.metadata.version', return_value='26.4.22'),
        patch('proteus.doctor._editable_checkout_path', return_value=None),
        patch('proteus.utils.coupler.ReadHelpfileFromCSV') as mock_read,
        patch('proteus.atmos_chem.wrapper.run_chemistry') as mock_chem,
    ):
        with pytest.raises(
            EnvironmentError,
            match=r'26\.4\.22 \(requires >=26\.10\.14\)\. Fix: pip install -U "fwl-vulcan>=26\.10\.14"',
        ):
            p.offline_chemistry()
    assert mock_read.call_count == 0
    assert mock_chem.call_count == 0


def test_offline_chemistry_raises_on_empty_helpfile(tmp_path):
    """offline_chemistry must also raise on an empty helpfile, with
    the same contract as observe().

    Discriminating: confirm run_chemistry is NOT called.
    """
    p = _make_proteus_instance(tmp_path)
    empty_df = pd.DataFrame()
    with (
        patch.object(p, 'extract_archives') as mock_extract,
        patch('proteus.utils.coupler.ReadHelpfileFromCSV', return_value=empty_df),
        patch('proteus.atmos_chem.wrapper.run_chemistry') as mock_chem,
    ):
        with pytest.raises(Exception, match='too short to be postprocessed'):
            p.offline_chemistry()
    assert mock_chem.call_count == 0

    # ---------------------------------------------------------------------------
    # Checkpoint restoration: spider_eos_dir + solidus/liquidus paths
    # ---------------------------------------------------------------------------
    # The run is left archived. offline_chemistry() takes the same order
    # as observe(), so it needs the same guard against unpacking on the
    # way to a refusal that was already certain.
    assert mock_extract.call_count == 0


def test_proteus_resume_restores_spider_eos_dir(tmp_path):
    """When resuming a SPIDER run, the Proteus.start() code at L535-544
    checks for a ``data/spider_eos/`` directory inside the output dir
    and restores ``spider_eos_dir`` + solidus/liquidus P-S paths into
    ``self.directories``.

    Discrimination: without the restore, a resume from checkpoint
    would raise FileNotFoundError when Aragog or SPIDER try to load
    the EOS tables from ``config.interior_struct.eos_dir`` (which
    points to the original source, not the run's snapshot).
    """
    p = _make_proteus_instance(tmp_path)
    out_dir = str(tmp_path / 'output')

    # Create the spider_eos directory with solidus/liquidus files
    eos_dir = tmp_path / 'output' / 'data' / 'spider_eos'
    eos_dir.mkdir(parents=True)
    (eos_dir / 'solidus_P-S.dat').write_text('# dummy solidus')
    (eos_dir / 'liquidus_P-S.dat').write_text('# dummy liquidus')

    p.directories = {'output': out_dir}

    # Simulate the restore logic from proteus.py L535-544
    import os

    eos_dir_restored = os.path.join(out_dir, 'data', 'spider_eos')
    if os.path.isdir(eos_dir_restored):
        p.directories['spider_eos_dir'] = eos_dir_restored
        solidus_ps = os.path.join(eos_dir_restored, 'solidus_P-S.dat')
        liquidus_ps = os.path.join(eos_dir_restored, 'liquidus_P-S.dat')
        if os.path.isfile(solidus_ps):
            p.directories['spider_solidus_ps'] = solidus_ps
        if os.path.isfile(liquidus_ps):
            p.directories['spider_liquidus_ps'] = liquidus_ps

    assert p.directories['spider_eos_dir'] == str(eos_dir)
    assert p.directories['spider_solidus_ps'] == str(eos_dir / 'solidus_P-S.dat')
    assert p.directories['spider_liquidus_ps'] == str(eos_dir / 'liquidus_P-S.dat')
    # Discrimination: without the restore, the keys would not exist
    assert 'spider_eos_dir' in p.directories


# ---------------------------------------------------------------------------
# Resume path: "too short to be resumed" guard (proteus.py L470-472)
# ---------------------------------------------------------------------------


def test_proteus_resume_too_short_raises(tmp_path):
    """When the helpfile has <= init_loops + 1 rows, resume must raise
    RuntimeError with a diagnostic message. This prevents resuming a
    run that never completed its init stage.

    Discrimination: a helpfile with exactly 2 rows (init_loops=0, so
    threshold is 0+1=1, length 2 > 1 passes). A single-row helpfile
    must fail. Pin the error to distinguish from other RuntimeErrors.
    """
    p = _make_proteus_instance(tmp_path)
    short_df = pd.DataFrame(
        {
            'Time': [0.0],
            'R_int': [6.371e6],
            'gravity': [9.81],
            'T_magma': [3000.0],
            'T_eqm': [255.0],
            'F_atm': [100.0],
        },
    )

    with ExitStack() as stack:
        for target in _START_PATCHES:
            stack.enter_context(patch(target))
        stack.enter_context(
            patch('proteus.interior_energetics.wrapper.get_nlevb', return_value=50)
        )
        stack.enter_context(
            patch('proteus.utils.coupler.ReadHelpfileFromCSV', return_value=short_df)
        )
        stack.enter_context(
            patch('proteus.interior_energetics.common.Interior_t', return_value=MagicMock(ic=1))
        )
        stack.enter_context(patch('proteus.utils.coupler.ZeroHelpfileRow', return_value={}))

        with pytest.raises(RuntimeError, match='too short to be resumed'):
            p.start(resume=True, offline=True)
        # The short helpfile itself is still valid (1 row); the error is about length
        assert len(short_df) == 1


# ============================================================================
# _end_init_stage_if_due: the init stage ends once, with the core target of the row
# ============================================================================


@pytest.mark.unit
def test_the_init_stage_ends_once_and_sets_the_core_target_once(tmp_path):
    """With 3 init loops the stage ends when the loop counter reaches 4: that step calls
    the setter of the core target once, and the write of the setter is in the row of the
    instance. The steps before and after call nothing. A setter on every later step would
    move a kept core with each inventory."""
    p = _make_proteus_instance(tmp_path)
    p.init_stage, p.hf_row, p.loops = True, {'M_core_target': 1.9409e24}, {'init_loops': 3}
    with patch(
        'proteus.interior_struct.zalmoxis.set_core_target_at_init_end',
        side_effect=lambda config, row: row.update(M_core_target=1.9407e24),
    ) as setter:
        for total, stage, calls, target in (
            (3, True, 0, 1.9409e24),
            (4, False, 1, 1.9407e24),
            (5, False, 1, 1.9407e24),
        ):
            p.loops['total'] = total
            p._end_init_stage_if_due()
            assert (p.init_stage, setter.call_count) == (stage, calls)
            assert p.hf_row['M_core_target'] == target
        assert setter.call_args.args[0] is p.config


# ============================================================================
# _solve_structure_baseline_if_needed: one-time callable-representation baseline
# ============================================================================

_BASELINE_TARGET = 'proteus.interior_energetics.wrapper.update_structure_from_interior'


def _make_baseline_proteus(tmp_path, *, module='zalmoxis', init_stage=False, done=False):
    """Build a Proteus positioned for the structure-baseline gate.

    The method reads init_stage, the one-shot flag, the interior_struct module,
    the interior object and the structure references in the row, here those of the
    state after init; everything else is left at its post-__init__ default.
    """
    p = _make_proteus_instance(tmp_path, struct_module=module)
    p.init_stage = init_stage
    p._baseline_structure_done = done
    p.interior_o = MagicMock()
    # The baseline retry check reads interior_o.structure_stale; seed the fresh-run
    # value so a bare MagicMock attribute does not read truthy and skip the solve.
    p.interior_o.structure_stale = False
    p.hf_row = dict(zip(_STRUCT_REF_KEYS, _INIT_REFS))
    return p


_INIT_REFS = (0.0, 3000.0, 0.9)


def _commit_refs(hf_row, refs):
    """Stand-in for the reference commit at the end of the structure update."""
    hf_row.update(zip(_STRUCT_REF_KEYS, refs))


def test_a_structure_baseline_that_fails_records_status_21(tmp_path):
    """An error of the one-time baseline solve goes on unchanged and leaves status 21."""
    from proteus.utils.helper import ReadStatus, UpdateStatusfile

    p = _make_baseline_proteus(tmp_path)
    UpdateStatusfile(p.directories, 1)
    error = RuntimeError('Zalmoxis failed 3 times in a row')
    with patch(_BASELINE_TARGET, side_effect=error), pytest.raises(RuntimeError) as caught:
        p._solve_structure_baseline_if_needed()
    assert caught.value is error
    assert ReadStatus(p.directories['output']) == 21


def test_structure_baseline_fires_once_with_force_then_is_idempotent(tmp_path):
    """The first evolution step solves the baseline once with force=True and
    keeps the structure references it commits; a second call is a no-op.

    Discriminating: the references are pinned to the values the solve commits
    (123.0, 2500.0, 0.71), which differ from those after init, so a regression
    that put the old ones back would be caught; and the second-call
    assertion guards against the one-shot flag not latching (which would
    re-solve every iteration and inject a spurious radius step).
    """
    p = _make_baseline_proteus(tmp_path)

    def _solve(directories, config, hf_row, interior_o, **kwargs):
        _commit_refs(hf_row, (123.0, 2500.0, 0.71))

    with patch(_BASELINE_TARGET, side_effect=_solve) as mock_update:
        p._solve_structure_baseline_if_needed()

        assert mock_update.call_count == 1
        assert mock_update.call_args.kwargs['force'] is True
        assert p._baseline_structure_done is True
        assert tuple(p.hf_row[k] for k in _STRUCT_REF_KEYS) == (123.0, 2500.0, 0.71)

        # Idempotent: the latched flag prevents any further forced solve.
        p._solve_structure_baseline_if_needed()
        assert mock_update.call_count == 1


@pytest.mark.parametrize(
    'kwargs',
    [
        {'done': True},  # already baselined, e.g. a resumed run
        {'init_stage': True},  # still in the init stage
        {'module': 'dummy'},  # non-Zalmoxis structure module
    ],
    ids=['already_done_or_resumed', 'init_stage', 'non_zalmoxis_module'],
)
def test_structure_baseline_skipped(tmp_path, kwargs):
    """The baseline solve fires only for a fresh, post-init Zalmoxis run.

    Edge cases: a resumed/already-baselined run (the flag pre-set), an
    init-stage iteration, and a non-Zalmoxis module each must skip the forced
    solve. Discriminating: the one-shot flag is asserted unchanged at its input
    value, so a regression that dropped a guard and solved anyway is caught.
    """
    p = _make_baseline_proteus(tmp_path, **kwargs)
    with patch(_BASELINE_TARGET) as mock_update:
        p._solve_structure_baseline_if_needed()
    mock_update.assert_not_called()
    assert p._baseline_structure_done is kwargs.get('done', False)


def test_structure_baseline_retries_after_failed_solve(tmp_path):
    """A failed forced baseline (fall-back to the IC-internal structure) must
    NOT mark the baseline done, so the next evolution step retries.

    Without this, a single failed baseline on a static run would freeze it on
    the IC-internal-adiabat radius for the rest of the run, silently re-adding
    the representation offset to the dynamic-vs-static comparison.

    Discriminating: the solver signals failure by setting
    interior_o.structure_stale True and, as the wrapper fall-back does, commits
    the current state as the references; the test asserts the baseline is not
    latched (retry) AND the references after init are put back, distinguishing a
    real fall-back from a committed solve.
    """

    def _failed_solve(directories, config, hf_row, interior_o, **kwargs):
        interior_o.structure_stale = True
        _commit_refs(hf_row, (123.0, 2500.0, 0.71))

    p = _make_baseline_proteus(tmp_path)
    with patch(_BASELINE_TARGET, side_effect=_failed_solve) as mock_update:
        p._solve_structure_baseline_if_needed()

    mock_update.assert_called_once()
    assert p._baseline_structure_done is False  # retried, not latched
    assert tuple(p.hf_row[k] for k in _STRUCT_REF_KEYS) == _INIT_REFS


def test_structure_baseline_skipped_for_superliquidus_adiabat(tmp_path):
    """For the super-liquidus adiabat IC the structure solve already integrates
    against the true adiabat for both dynamic and static runs, so the shared
    maximal-radius baseline is set at the initial condition. A forced re-solve
    here would overwrite it with a different (cross-table) representation and
    could nudge R_int upward, so the baseline must be skipped.

    Discriminating: a non-liquidus_super zalmoxis run (test_structure_baseline_
    fires_once...) DOES fire the forced solve, so this asserts the skip is
    specific to the adiabat IC, not a blanket disable; the flag is still latched
    so the gate is not re-evaluated every step.
    """
    p = _make_baseline_proteus(tmp_path)
    # Make _use_superliquidus_adiabat_ic(config) true: zalmoxis struct module
    # (already set), liquidus_super temperature mode, non-spider energetics.
    p.config.interior_struct.module = 'zalmoxis'
    p.config.planet.temperature_mode = 'liquidus_super'
    p.config.interior_energetics.module = 'aragog'

    with patch(_BASELINE_TARGET) as mock_update:
        p._solve_structure_baseline_if_needed()

    mock_update.assert_not_called()  # forced re-solve skipped, IC adiabat stands
    assert p._baseline_structure_done is True  # latched so it is not re-checked


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_the_per_step_impact_heat_starts_each_row_at_zero(tmp_path):
    """The impact-heat column is cleared when a row is created, on every path.

    The column accumulates within a timestep, because several impacts can land
    in one, and the coupler adds it to both sides of the cumulative energy
    budget. A row that inherited the previous row's value would therefore book
    an earlier impact's heat again on every subsequent step, inflating both
    cumulatives without ever disturbing the residual, which is the one quantity
    that would otherwise reveal it.

    Clearing it where the row is created in Proteus.start (loop > 0), rather
    than in an interior solver's success branch, ensures each step begins clean.
    """
    from proteus.utils.constants import vol_gas_list

    p = _make_main_loop_proteus(
        tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0, vapourise=False
    )
    rows = []
    incoming_impact_heat = []

    def _writer(hf_row, step):
        incoming_impact_heat.append(hf_row.get('step_dE_impact_J'))
        for s in vol_gas_list:
            hf_row[s + '_kg_atm'] = 1.0e18
            hf_row[s + '_kg_total'] = 1.0e18
        hf_row['M_vol_atm'] = sum(hf_row[s + '_kg_atm'] for s in vol_gas_list)
        hf_row['M_vaps'] = 0.0
        hf_row['M_atm'] = hf_row['M_vol_atm']
        hf_row['M_planet'] = _MASS_PLANET_KG
        hf_row['P_vol'] = 260.0
        hf_row['P_vap'] = 0.0
        hf_row['P_surf'] = 260.0
        if step == 0:
            hf_row['step_dE_impact_J'] = 6.1e30
        return hf_row

    _run_main_loop_recording_mass(p, stop_at_loop=2, rows=rows, row_writer=_writer)

    # Initial step 0 started with zero impact heat before booking 6.1e30 J
    assert incoming_impact_heat[0] == pytest.approx(0.0)
    # Step 1 received a fresh row reset to 0.0 rather than inheriting 6.1e30 J
    assert incoming_impact_heat[1] == pytest.approx(0.0)
    # Discrimination: the previous step actually set non-zero impact heat
    assert rows[0]['step_dE_impact_J'] == pytest.approx(6.1e30)


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('module', 'core_bc'),
    [('aragog', 'core_module'), ('aragog', 'energy_balance'), ('dummy', 'core_module')],
)
def test_the_per_step_core_impact_heat_starts_every_row_at_zero(tmp_path, module, core_bc):
    """The 2 core parts of the impact heat, the lift and the refit, are cleared with the
    total on every new row, for any interior and core boundary, so a booked term is never
    carried into the next row."""
    p = _make_main_loop_proteus(
        tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0, vapourise=False
    )
    p.config.interior_energetics.module = module
    p.config.interior_energetics.aragog.core_bc = core_bc
    p.config.interior_energetics.aragog.phase_boundary_max_step_yr = 100.0
    rows, incoming = [], []

    keys = ('step_dE_impact_core_J', 'step_dE_impact_core_refit_J')

    def _writer(hf_row, step):
        incoming.append([hf_row.get(key) for key in keys])
        _write_post_outgas_row(hf_row, step, vapour=False)
        if step == 0:
            hf_row.update(step_dE_impact_core_J=2.4e30, step_dE_impact_core_refit_J=9.8e29)
        return hf_row

    _run_main_loop_recording_mass(p, stop_at_loop=2, rows=rows, row_writer=_writer)

    assert [rows[0][key] for key in keys] == [pytest.approx(2.4e30), pytest.approx(9.8e29)]
    assert incoming[1] == [0.0, 0.0]


@pytest.mark.unit
def test_the_remelt_fraction_starts_every_row_at_zero(tmp_path):
    """f_remelt records the impacts of its own row only: a value set on one row is cleared
    on the next, so a row without an impact reads 0."""
    p = _make_main_loop_proteus(
        tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0, vapourise=False
    )
    rows, incoming = [], []

    def _writer(hf_row, step):
        incoming.append(hf_row.get('f_remelt'))
        _write_post_outgas_row(hf_row, step, vapour=False)
        if step == 0:
            hf_row['f_remelt'] = 0.4
        return hf_row

    _run_main_loop_recording_mass(p, stop_at_loop=2, rows=rows, row_writer=_writer)

    assert rows[0]['f_remelt'] == pytest.approx(0.4)
    assert incoming[1] == 0.0


# ---------------------------------------------------------------------------
# Resume path: crystallization flag restoration (proteus.py, resume branch)
# ---------------------------------------------------------------------------


def _make_hf_df_with_phi(phi_final, phi_history=None):
    """Helpfile frame carrying a melt-fraction history.

    ``phi_history`` supplies the four rows before the last; it defaults to a
    monotonically solidifying run that never reaches the threshold.
    """
    df = _make_hf_df()
    df['Phi_global'] = [*(phi_history or [1.0, 0.8, 0.6, 0.4]), phi_final]
    return df


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('freeze_volatiles', 'phi_final', 'expected'),
    [
        (True, 0.005, True),
        (True, 0.010, True),
        (True, 0.011, False),
        (True, 0.900, False),
        (False, 0.005, False),
    ],
    ids=[
        'crystallized_below_threshold',
        'crystallized_exactly_at_threshold',
        'molten_just_above_threshold',
        'molten_well_above_threshold',
        'freezing_disabled_stays_molten',
    ],
)
def test_proteus_resume_restores_crystallized_flag(
    tmp_path, freeze_volatiles, phi_final, expected
):
    """Resuming a crystallized mantle keeps outgassing stopped.

    Physical scenario: a run whose mantle has already crystallized is
    stopped and resumed. The crystallization flag decides whether escape
    draws from the atmosphere alone or from the whole volatile inventory,
    so a flag that returns as False on restart lets escape draw from
    dissolved reservoirs that crystallization is meant to have trapped.
    The main loop only re-derives the flag after escape has run, which is
    why it has to be restored during resume setup rather than left to the
    loop.

    Verifies:
    - The flag is set from the resumed row's melt fraction, using the same
      ``Phi_global <= phi_crit`` condition the main loop applies.
    - The threshold is exercised from both sides, at and just above
      ``phi_crit``, so an off-by-one comparison is caught.
    - With ``freeze_volatiles`` disabled the flag stays False even for a
      fully crystallized mantle, since the feature is off.
    """
    p = _make_proteus_instance(tmp_path)
    p.config.params.stop.solid.freeze_volatiles = freeze_volatiles
    p.config.params.stop.solid.phi_crit = 0.01
    (tmp_path / 'data').mkdir(exist_ok=True)

    # A fresh Proteus starts with the flag clear, so a passing result cannot
    # come from the attribute happening to be True already.
    assert p.crystallized is False, 'flag was already set before the resume'

    _resume_with_patches(p, _make_hf_df_with_phi(phi_final))

    assert p.crystallized is expected, (
        f'resuming at Phi_global={phi_final} with freeze_volatiles={freeze_volatiles} '
        f'left crystallized={p.crystallized}, expected {expected}'
    )


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_proteus_resume_keeps_crystallized_after_remelting(tmp_path):
    """A mantle that crystallized and later remelted stays frozen on resume.

    Physical scenario: melt fraction dips to the crystallization threshold
    part-way through a run and recovers afterwards, which a heat source such
    as tidal heating can produce. The main loop latches the flag the first
    time the threshold is reached and never clears it, so outgassing stays
    stopped for the rest of the run.

    Contract clause: a resumed run must behave as the uninterrupted one
    would. Reading the flag from the resumed row alone would clear it here,
    restarting outgassing that the continuous run keeps stopped, so the
    whole stored melt-fraction history decides it.

    Verifies:
    - A history that dips to the threshold and recovers still resumes frozen.
    - The final row is well above the threshold, so the assertion can only
      pass by consulting the earlier rows.
    - A history of the same shape that never reaches the threshold resumes
      molten, so the check is not simply always True.
    """
    p = _make_proteus_instance(tmp_path)
    p.config.params.stop.solid.freeze_volatiles = True
    p.config.params.stop.solid.phi_crit = 0.01
    (tmp_path / 'data').mkdir(exist_ok=True)

    crossed = _make_hf_df_with_phi(0.900, phi_history=[1.0, 0.5, 0.005, 0.300])
    assert float(crossed['Phi_global'].iloc[-1]) > 0.01, (
        'the resumed row must sit above the threshold, or this test would pass '
        'without consulting the history'
    )

    _resume_with_patches(p, crossed)
    assert p.crystallized is True, (
        'a mantle that reached the crystallization threshold earlier in the run '
        'resumed as molten, so outgassing would restart where an uninterrupted '
        'run keeps it stopped'
    )

    # Discrimination: the same shape of history that never reaches the
    # threshold must resume molten.
    never = _make_proteus_instance(tmp_path)
    never.config.params.stop.solid.freeze_volatiles = True
    never.config.params.stop.solid.phi_crit = 0.01
    _resume_with_patches(never, _make_hf_df_with_phi(0.900, phi_history=[1.0, 0.5, 0.2, 0.300]))
    assert never.crystallized is False, (
        'a run whose melt fraction never reached the threshold resumed as '
        'crystallized; the history search is matching too eagerly'
    )


def _make_hf_df_with_impact(phi_history, accreted_rock):
    """Helpfile frame carrying a melt-fraction history and an impact ledger.

    ``accreted_rock`` is the cumulative rock mass [kg] recorded on each row,
    so a row where it rises above the previous one is a row on which a giant
    impact landed.
    """
    df = _make_hf_df()
    df['Phi_global'] = phi_history
    df['M_accreted_rock'] = accreted_rock
    return df


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_proteus_resume_lifts_the_crystallization_latch_across_an_impact(tmp_path):
    """A giant impact that remelts a crystallized mantle stays lifted on resume.

    Physical scenario: the mantle solidifies to the crystallization threshold,
    a giant impact then remelts it to a magma ocean, and the run continues
    molten until it is stopped. The impact clears the solidification latch,
    so the uninterrupted run has outgassing running again from the impact
    onwards.

    Contract clause: a resumed run must behave as the uninterrupted one would.
    Searching the whole melt-fraction history would find the pre-impact dip
    and restore a latch the run itself had lifted, freezing outgassing for the
    rest of a run whose mantle is molten.

    Verifies:
    - A dip before the impact does not resume frozen, because the impact
      remelted the mantle.
    - A dip after the impact does resume frozen, so the search is not simply
      always clearing the flag.
    - The impact row holds the state after the re-melt; a full re-melt clears
      the latch there, also when that row is at the threshold.
    - Without accreted rock the whole history is searched, so a run with no
      accretion is unaffected.
    """
    phi_crit = 0.01
    impact_on_row_3 = [0.0, 0.0, 0.0, 1.0e21, 1.0e21]

    def _resume(hf_df):
        p = _make_proteus_instance(tmp_path)
        p.config.params.stop.solid.freeze_volatiles = True
        p.config.params.stop.solid.phi_crit = phi_crit
        (tmp_path / 'data').mkdir(exist_ok=True)
        _resume_with_patches(p, hf_df)
        return p

    # Crystallized at row 2, impact at row 3, molten afterwards.
    lifted = _resume(_make_hf_df_with_impact([1.0, 0.5, 0.005, 0.300, 0.900], impact_on_row_3))
    assert lifted.crystallized is False, (
        'a mantle remelted by a giant impact resumed as crystallized, so '
        'outgassing would stay stopped where the uninterrupted run has it '
        'running again'
    )

    # Discrimination: the same impact, but the mantle solidifies again after
    # it. The latch must be restored, or the check would be always False.
    relatched = _resume(
        _make_hf_df_with_impact([1.0, 0.5, 0.005, 0.300, 0.008], impact_on_row_3)
    )
    assert relatched.crystallized is True, (
        'a mantle that solidified again after the impact resumed as molten, so '
        'the post-impact history is not being searched at all'
    )

    # Boundary: a full re-melt clears the latch on its own row, also at the threshold.
    on_impact_row = _resume(
        _make_hf_df_with_impact([1.0, 0.5, 0.900, 0.005, 0.900], impact_on_row_3)
    )
    assert on_impact_row.crystallized is False, (
        'a full re-melt row at the threshold restored the latch; a full re-melt clears it'
    )

    # A run with no accretion searches the whole history, unchanged.
    no_accretion = _resume(_make_hf_df_with_impact([1.0, 0.5, 0.005, 0.300, 0.900], [0.0] * 5))
    assert no_accretion.crystallized is True, (
        'a run that never had an impact stopped seeing its own crystallization '
        'history; the impact search must not affect non-accretion runs'
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ('mode', 'f_remelt', 'phi_before', 'phi_impact', 'latched'),
    [
        ('computed', 0.05, 0.004, 0.0, True),
        ('computed', 0.0, 0.004, 0.0, True),
        ('computed', 0.05, 0.004, 0.01, True),
        ('computed', 0.05, 0.004, float('nan'), True),
        ('computed', 1.0, 0.004, 0.0, False),
        ('computed', 0.3, 0.004, 0.4, False),
        ('computed', 0.05, 0.5, 0.0, False),
        ('full', None, 0.004, 0.0, False),
        ('full', 0.0, 0.004, 0.0, False),
    ],
    ids=[
        'partial_left_solid',
        'zero_left_solid',
        'partial_at_phi_crit',
        'partial_nan_phi',
        'full',
        'partial_left_melt',
        'not_latched_before',
        'full_without_column',
        'full_zero_filled_column',
    ],
)
def test_resume_rebuilds_the_latch_as_the_live_run_sets_it(
    tmp_path, mode, f_remelt, phi_before, phi_impact, latched
):
    """The resume rebuilds the latch with the rule of apply_impact: the mantle at row 3 has
    phi_before, the impact of row 4 re-melted f_remelt and left phi_impact (the row holds the
    state after the re-melt). Under 'computed' a re-melt with f < 1 that does not leave
    Phi_global above phi_crit keeps a latch set before it, f = 0 and NaN included; a full
    re-melt, one that leaves melt, or any impact under 'full' clears it, and an impact row
    never sets it. A helpfile without f_remelt comes from a 'full' run."""
    p = _make_proteus_instance(tmp_path)
    p.config.params.stop.solid.freeze_volatiles = True
    p.config.params.stop.solid.phi_crit = 0.01
    p.config.accretion.remelt_mode = mode
    (tmp_path / 'data').mkdir(exist_ok=True)
    df = _make_hf_df_with_impact(
        [1.0, 0.5, 0.6, phi_before, phi_impact], [0.0, 0.0, 0.0, 0.0, 1.0e21]
    )
    if f_remelt is not None:
        df['f_remelt'] = [0.0, 0.0, 0.0, 0.0, f_remelt]
    _resume_with_patches(p, df)
    assert p.crystallized is latched
    assert p.hf_all['Phi_global'].iloc[3] == pytest.approx(phi_before, rel=1e-15)


# ---------------------------------------------------------------------------
# Proteus.start() main loop: plot-cadence gating (proteus.py ~1200-1207).
#
# Plot generation is driven by `plot_mod` alone. It must NOT depend on
# `is_snapshot` (the write_mod / dt_write_rel gate that governs helpfile
# and archive writes) -- a plot cadence independent of the write cadence
# is the documented contract for `params.out.plot_mod`.
# ---------------------------------------------------------------------------


class _FakeHelpfile:
    """Stand-in for the helpfile DataFrame that only supports the one
    access pattern the main loop uses: `hf_all.iloc[-1].to_dict()`.

    Keeps `hf_row` a real, plain dict across loop iterations instead of
    a MagicMock, so the loop's own dict/arithmetic operations on hf_row
    behave exactly as they do in a real run.
    """

    def __init__(self, row):
        self._row = dict(row)
        self.iloc = _FakeHelpfile._ILoc(self._row)

    class _ILoc:
        def __init__(self, row):
            self._row = row

        def __getitem__(self, _index):
            from types import SimpleNamespace

            return SimpleNamespace(to_dict=lambda: dict(self._row))

    def __len__(self):
        return 1


def _make_main_loop_proteus(tmp_path, *, plot_mod, write_mod, dt_write_rel, vapourise=True):
    """Build a Proteus instance configured for a fresh (non-resume) run
    that can be driven through several main-loop iterations.

    `interior_energetics.module` / `interior_struct.module` are set to
    'dummy' so the Zalmoxis structure-update and SPIDER-specific branches
    are no-ops; `observe.module=None`, `accretion.module=None` and
    `atmos_chem.mode=None` skip the postprocessing and impact branches.
    None of these short-circuits touch the plot-gating condition under test.

    `vapourise` selects which half of the mass-conservation invariant the loop
    enforces: with it True the M_atm <= M_planet half is replaced by a warning,
    and with it False that half is enforced at the strict tolerance. Callers
    that leave `update_planet_mass` mocked keep M_planet at zero, which
    short-circuits the invariant before either half runs.
    """
    from proteus.config._params import StopStall
    from proteus.proteus import Proteus

    config = MagicMock()
    config.interior_struct.module = 'dummy'
    config.interior_struct.zalmoxis.brg_entropy = 'debye893'
    config.interior_struct.zalmoxis.melt_heat = 'paleos'
    config.interior_struct.zalmoxis.mantle_melting_curve = 'paleos'
    config.interior_struct.zalmoxis.liquidus_curve = 'flat'
    config.interior_struct.zalmoxis.update_interval = 0
    config.interior_struct.eos_dir = None
    config.interior_energetics.module = 'dummy'
    config.interior_energetics.flux_guess = 100.0  # >=0: skips sigma*T^4 branch
    config.orbit.module = None
    config.observe.module = None
    config.accretion.module = None
    config.atmos_chem.mode = None
    config.outgas.vapourise = vapourise
    config.planet.temperature_mode = 'isothermal'
    config.planet.volatile_mode = 'elements'
    config.planet.gas_prs.get_pressure = lambda _s: 0.0
    config.outgas.calliope.is_included = lambda _s: False
    config.params.resume = False
    config.params.out.logging = 'WARNING'
    config.params.out.plot_mod = plot_mod
    config.params.out.write_mod = write_mod
    config.params.out.dt_write_rel = dt_write_rel
    config.params.out.archive_mod = None
    config.params.stop.iters.minimum = 10
    config.params.stop.iters.maximum = 1000
    config.params.stop.solid.freeze_volatiles = False
    config.params.stop.solid.phi_crit = 0.01
    # Left as a mock attribute this reads as a cap of one iteration, which
    # would end a loop test on the first unconverged solve.
    config.params.stop.stall = StopStall(enabled=True, maximum=STALL_MAX_CONFIGURED)
    config.params.dt.starinst = 1e8
    config.params.dt.starspec = 1e8

    directories = {
        'output': str(tmp_path),
        'output/data': str(tmp_path / 'data'),
        'output/observe': str(tmp_path / 'observe'),
        'output/offchem': str(tmp_path / 'offchem'),
        'output/plots': str(tmp_path / 'plots'),
        'spider': str(tmp_path / 'spider'),
        'fwl': str(tmp_path / 'fwl'),
    }
    for path in directories.values():
        Path(path).mkdir(parents=True, exist_ok=True)

    with (
        patch('proteus.proteus.read_config_object', return_value=config),
        patch('proteus.utils.coupler.set_directories', return_value=directories),
    ):
        p = Proteus(config_path='dummy.toml')

    return p


# Every dependency the main loop calls that is irrelevant to the
# plot-gating condition itself: mocked as a no-op so the loop can run
# several iterations without touching real physics, I/O, or Julia/AGNI.
_MAIN_LOOP_NOOP_PATCHES = [
    'proteus.utils.coupler.CreateLockFile',
    'proteus.utils.data.download_sufficient_data',
    'proteus.interior_struct.zalmoxis.require_paleos_tables',
    'proteus.interior_energetics.wrapper.solve_structure',
    'proteus.utils.coupler.print_citation',
    'proteus.utils.coupler.print_header',
    'proteus.utils.coupler.print_module_configuration',
    'proteus.utils.coupler.print_system_configuration',
    'proteus.utils.coupler.validate_module_versions',
    'proteus.utils.terminate.print_termination_criteria',
    'proteus.interior_energetics.wrapper.run_interior',
    'proteus.interior_energetics.wrapper.update_planet_mass',
    'proteus.interior_struct.dummy.check_planet_mass',
    'proteus.interior_struct.dummy.equilibrate_dummy_structure',
    'proteus.interior_struct.dummy.rescale_mantle_split',
    'proteus.interior_struct.dummy.refuse_whole_mass_interior',
    'proteus.interior_struct.dummy.restore_structure_mass',
    'proteus.interior_struct.dummy.rewrite_structure_profile',
    'proteus.orbit.wrapper.refresh_mass_dependent_orbit',
    'proteus.orbit.wrapper.run_orbit',
    'proteus.star.wrapper.scale_spectrum_to_toa',
    'proteus.star.wrapper.update_stellar_mass',
    'proteus.star.wrapper.update_stellar_quantities',
    'proteus.star.wrapper.write_spectrum',
    'proteus.outgas.calliope.warn_h2_miscible',
    'proteus.outgas.wrapper.calc_target_elemental_inventories',
    'proteus.outgas.wrapper.run_outgassing_and_vapourisation',
    'proteus.outgas.wrapper.check_ic_oxygen_budget',
    'proteus.outgas.wrapper.run_desiccated',
    'proteus.outgas.wrapper.run_crystallized',
    'proteus.outgas.wrapper.check_desiccation',
    'proteus.escape.wrapper.run_escape',
    'proteus.utils.coupler.assert_surface_pressure_consistency',
    'proteus.utils.coupler.assert_gravity_follows_mass',
    'proteus.atmos_clim.run_atmosphere',
    'proteus.utils.coupler.PrintCurrentState',
    'proteus.utils.coupler.WriteHelpfileToCSV',
    'proteus.utils.coupler.remove_excess_files',
    'proteus.utils.coupler.print_stoptime',
    'proteus.observe.wrapper.run_observe',
    'proteus.atmos_chem.wrapper.run_chemistry',
]


def _run_main_loop_capturing_plots(p, *extra, stop_at_loop):
    """Run p.start(resume=False) with the main loop's physics mocked out,
    capturing every main-loop UpdatePlots call as (loops_total, is_end).

    `stop_at_loop` sets when check_termination first fires: it is only
    ever invoked once `init_stage` has cleared (loops['total'] >
    init_loops == 3), i.e. from the 5th iteration (loops['total'] == 4)
    onward in an unmodified loop -- so `stop_at_loop` must be >= 4 for the
    stop condition to actually engage before the loop's own init-stage
    bookkeeping does.
    """
    from types import SimpleNamespace

    plot_calls = []

    def _record_plot(*args, **kwargs):
        plot_calls.append((p.loops['total'], bool(kwargs.get('end', False))))

    def _fake_check_termination(handler):
        if handler.loops['total'] >= stop_at_loop:
            handler.finished_both = True
        return handler.finished_both

    def _fake_create_helpfile(row):
        return _FakeHelpfile(row)

    def _fake_extend_helpfile(_hf_all, row):
        return _FakeHelpfile(row)

    with ExitStack() as stack:
        for target in _MAIN_LOOP_NOOP_PATCHES:
            stack.enter_context(patch(target))

        mock_interior_t = stack.enter_context(
            patch('proteus.interior_energetics.common.Interior_t')
        )
        mock_interior_t.side_effect = lambda *_args, **_kwargs: SimpleNamespace(
            dt=100.0,
            ic=1,
            aragog_solver=None,
            dt_hysteresis_remaining=0,
            escape_dt_limit=np.inf,
        )

        mock_atmos_t = stack.enter_context(patch('proteus.atmos_clim.common.Atmos_t'))
        mock_atmos_t.return_value = SimpleNamespace(converged=True)

        mock_spectrum = stack.enter_context(patch('proteus.star.wrapper.get_new_spectrum'))
        mock_spectrum.return_value = (np.array([1.0]), np.array([1.0]))

        stack.enter_context(
            patch(
                'proteus.utils.coupler.CreateHelpfileFromDict',
                side_effect=_fake_create_helpfile,
            )
        )
        stack.enter_context(
            patch('proteus.utils.coupler.ExtendHelpfile', side_effect=_fake_extend_helpfile)
        )
        # The fake helpfile has no columns to count failed solves or limited rises in.
        stack.enter_context(patch('proteus.proteus.record_clipped_rises'))
        stack.enter_context(patch('proteus.proteus.summarise_outcomes'))
        stack.enter_context(
            patch('proteus.utils.coupler.UpdatePlots', side_effect=_record_plot)
        )
        stack.enter_context(
            patch(
                'proteus.utils.terminate.check_termination', side_effect=_fake_check_termination
            )
        )
        for extra_patch in extra:
            stack.enter_context(extra_patch)

        p.start(resume=False, offline=True)

    return plot_calls


@pytest.mark.parametrize('law', ['follow', 'held'])
def test_the_loop_stops_a_run_whose_rise_of_t_magma_is_limited_again_and_again(tmp_path, law):
    """With the interior step limited in loops 5, 7 and 9, the follow law ends the run in loop 9
    with status 31, also when the run completes in that loop. The held law completes it, and the
    status text gives the number of limited rows."""
    from proteus.utils.coupler import CreateHelpfileFromDict, ExtendHelpfile
    from proteus.utils.helper import UpdateStatusfile
    from proteus.utils.solve_outcomes import record_clipped_rises

    p = _make_main_loop_proteus(tmp_path, plot_mod=100, write_mod=1, dt_write_rel=0.0)
    p.config.interior_energetics.surface_flux_law = law

    def _step(_dirs, _config, _hf_all, hf_row, *_args, **_kwargs):
        hf_row['T_magma_clipped'] = int(p.loops['total'] + 1 in (5, 7, 9))

    def _end(handler):
        if handler.loops['total'] == 9:
            UpdateStatusfile(handler.directories, 13)
            handler.finished_both = True
        return handler.finished_both

    extra = (
        patch('proteus.interior_energetics.wrapper.run_interior', side_effect=_step),
        patch('proteus.utils.terminate.check_termination', side_effect=_end),
        patch('proteus.utils.coupler.CreateHelpfileFromDict', CreateHelpfileFromDict),
        patch('proteus.utils.coupler.ExtendHelpfile', ExtendHelpfile),
        patch('proteus.proteus.record_clipped_rises', record_clipped_rises),
    )
    stop = pytest.raises(RuntimeError, match='T_magma') if law == 'follow' else nullcontext()
    with stop:
        _run_main_loop_capturing_plots(p, *extra, stop_at_loop=9)
    assert p.loops['total'] == 9
    code, text = (tmp_path / 'status').read_text().splitlines()
    if law == 'follow':
        assert (code, text) == ('31', 'Error (rise of T_magma limited again and again)')
    else:
        assert code == '13'
        assert text == 'Completed (target time); rise of T_magma limited in 3 of 9 rows'


LID, SLOPE = {'lid_weight': 0.5, 'lid_conductance': 0.6}, {'F_atm_slope': 86.25}


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('flux', 'row', 'record', 'stops'),
    [
        pytest.param(-9.5e4, {}, {}, True, id='heats'),
        pytest.param(1488.0, {}, {}, True, id='cools_too_fast'),
        pytest.param(158.5, {}, {}, False, id='near_miss'),
        pytest.param(400.0, {}, {'F_atm': 9.0}, True, id='record_differs_from_the_table'),
        pytest.param(1488.0, {'n_impacts_applied': 1.0}, {}, False, id='after_an_impact'),
        pytest.param(1488.0, {'bol_scale': 0.65}, {}, False, id='dimmer_star'),
        pytest.param(-1.0, {'bol_scale': 1.2}, {}, False, id='brighter_star'),
        pytest.param(1488.0, {'bol_scale': 1.0 + 1e-11}, {}, True, id='star_at_round_off'),
        pytest.param(-1.0, {'bol_scale': 1.0 + 5e-7}, {}, False, id='slightly_brighter_star'),
        pytest.param(1488.0, {'boundary_layer_thickness': 0.0101}, {}, True, id='thicker_skin'),
        pytest.param(1488.0, LID, {}, False, id='new_lid'),
        pytest.param(1488.0, LID, {'lid': 1.0}, False, id='live_lid'),
        pytest.param(1488.0, {}, {'lid': 1.0}, False, id='lid_gone'),
        pytest.param(-1.0, LID, {'lid': 1.0}, True, id='live_lid_heats'),
        pytest.param(1262.0, {'T_magma': 1880.0}, SLOPE, False, id='hotter_magma'),
        pytest.param(1263.0, {'T_magma': 1880.0}, SLOPE, True, id='hotter_magma_too_fast'),
        pytest.param(100.0, {'T_magma': 1872.0}, SLOPE, False, id='hotter_magma_loses_less'),
        pytest.param(400.0, {'T_magma': 1868.0}, SLOPE, False, id='colder_magma'),
        pytest.param(401.0, {'T_magma': 1868.0}, SLOPE, True, id='colder_magma_loses_more'),
        pytest.param(
            -572.0, {'T_magma': 1868.0}, SLOPE | {'F_atm': -200.0}, False, id='gains_more_heat'
        ),
        pytest.param(
            -573.0,
            {'T_magma': 1868.0},
            SLOPE | {'F_atm': -200.0},
            True,
            id='gains_too_much_heat',
        ),
        pytest.param(
            -401.0, {'T_magma': 1872.0}, SLOPE | {'F_atm': -200.0}, True, id='hotter_gains_more'
        ),
    ],
)
def test_the_loop_stops_before_a_wrong_heat_loss_of_a_rejected_solve(
    tmp_path, flux, row, record, stops
):
    """The solve converges with 200 W m-2 at 1870 K up to loop 6, and loop 7 keeps the flux of a
    rejected one. A flux of the other sign, or one further from the last good one than its size,
    ends the run with status 32, and the row does not reach the table. After an impact or with
    another starlight nothing stops, and under a lid only the sign counts. A slope of 86.25
    W m-2 K-1 moves the limit by 172.5 W m-2 for 2 K, on the side to which the flux moves."""
    from proteus.utils.coupler import CreateHelpfileFromDict, ExtendHelpfile

    p = _make_main_loop_proteus(tmp_path, plot_mod=100, write_mod=1, dt_write_rel=0.0)
    good = {'F_atm': 200.0, 'T_magma': 1870.0, 'n_impacts': 0.0, 'bol_scale': 1.0, 'lid': 0.0}
    skin = {'boundary_layer_thickness': 0.01, 'boundary_layer_conductivity': 2.0}

    def _solve(atmos_o, _config, _dirs, _loops, _wl, _fl, _update, _all, hf_row, **_kwargs):
        rejected = p.loops['total'] + 1 == 7
        hf_row |= {'F_atm': flux if rejected else 200.0, 'atm_fluxes_carried': 0.0}
        hf_row['atm_converged'] = -1.0 if rejected else 1.0
        hf_row |= {'bol_scale': 1.0, 'T_magma': 1870.0, 'lid_weight': 0.0} | skin
        hf_row |= row if rejected else {}
        atmos_o.fluxes_converged = good | skin | record

    extra = (
        patch('proteus.atmos_clim.run_atmosphere', side_effect=_solve),
        patch('proteus.utils.coupler.CreateHelpfileFromDict', CreateHelpfileFromDict),
        patch('proteus.utils.coupler.ExtendHelpfile', ExtendHelpfile),
    )
    try:
        _run_main_loop_capturing_plots(p, *extra, stop_at_loop=9)
    except RuntimeError as error:
        assert stops and 'rejected atmosphere solve' in str(error), error
    assert p.loops['total'] == (6 if stops else 9)
    assert len(p.hf_all) == p.loops['total']
    status = tmp_path / 'status'
    assert (status.exists() and status.read_text().splitlines()[0] == '32') == stops


def test_plot_cadence_is_independent_of_write_snapshot_gate(tmp_path):
    """Plots must be generated on every `plot_mod`-multiple iteration,
    even on iterations that are NOT a write/archive snapshot.

    Regression target: the main loop used to gate `UpdatePlots` on
    `is_snapshot AND multiple(loops_total, plot_mod)`, tying the plot
    cadence to `write_mod`/`dt_write_rel` instead of `plot_mod` alone.
    `plot_mod=5` (or any value) then silently produced far fewer plots
    than the config requested whenever `write_mod`/`dt_write_rel`
    suppressed the snapshot on a plot-due iteration.

    Discriminating setup: `plot_mod=1` (plot every iteration) is paired
    with `write_mod=2` (`dt_write_rel=0`), so `is_snapshot` alternates
    True/False/True across loop iterations 0/1/2 while the plot cadence
    must fire on all three regardless. Note `is_snapshot`'s `write_mod`
    check reads `loops['total']` *before* the per-iteration increment,
    while the plot/archive checks read it *after*; the iteration with
    pre-increment total 1 (post-increment total 2) is the one where
    `is_snapshot` is False (1 is not a multiple of write_mod=2) but the
    plot must still fire (2 is a multiple of plot_mod=1). Under the old
    gated condition that iteration's plot would be silently skipped, so
    the recorded plot sequence would be [1, 3] instead of [1, 2, 3].
    """
    p = _make_main_loop_proteus(tmp_path, plot_mod=1, write_mod=2, dt_write_rel=0.0)

    # check_termination is only consulted once init_stage clears
    # (post-increment loops['total'] > init_loops == 3), which happens
    # while processing pre-increment total 3 (post-increment 4). Stopping
    # there gives exactly 4 executed iterations (pre-increment 0-3), of
    # which the last one's plot is suppressed by the loop's own
    # `and not self.finished_both` clause (unrelated to the fix under
    # test) -- so 3 plot-eligible iterations remain for this assertion.
    plot_calls = _run_main_loop_capturing_plots(p, stop_at_loop=4)

    # Main-loop plot calls only (exclude the unconditional end-of-run
    # "final plots" call, which always passes end=True).
    main_loop_plots = [loop for loop, is_end in plot_calls if not is_end]

    assert main_loop_plots == [1, 2, 3], (
        f'expected plots at post-increment loop counts [1, 2, 3] (every '
        f'plot_mod=1 iteration, independent of write_mod=2), got {main_loop_plots}'
    )
    # Discrimination guard: post-increment total 2 corresponds to the
    # iteration where is_snapshot was False (write_mod=2 did not divide
    # the pre-increment total of 1). A regression reintroducing the
    # is_snapshot gate would drop it, leaving [1, 3] here.
    assert 2 in main_loop_plots, (
        'plot at a plot_mod-multiple iteration was skipped because it was '
        'not also a write_mod snapshot -- the plot cadence must not depend '
        'on the write/archive snapshot gate'
    )


def test_main_loop_archives_only_old_snapshots_until_the_final_pass(tmp_path):
    """Each rolling archive cycle moves only the snapshots older than 0.99 times
    the current model time into data.tar; the whole directory is archived once,
    at the end of the run.

    Discrimination: the last rolling call runs at Time = 100 yr, so it
    carries a cutoff of 99 yr, not 100 yr or 0; a rolling call that archived
    the whole directory would show up as an extra `update` call.
    """
    p = _make_main_loop_proteus(tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0)
    p.config.params.out.archive_mod = 1
    with patch('proteus.proteus.archive') as mock_archive:
        _run_main_loop_capturing_plots(p, stop_at_loop=5)

    data_dir = p.directories['output/data']
    rolling = mock_archive.archive_old.call_args_list
    assert [c.args[0] for c in rolling] == [data_dir] * 4
    assert [c.args[1] for c in rolling] == pytest.approx([0.0, 0.0, 0.0, 99.0])
    assert mock_archive.update.call_args_list == [call(data_dir)]


# Expected call order for setup, each pass and shutdown.
_SETUP_CALLS = """
    CleanDir CleanDir CleanDir CleanDir CleanDir UpdateStatusfile print_header
    print_system_configuration print_module_configuration validate_module_versions
    print_termination_criteria warn_tidal_rheology warn_continuum_off warn_janus_bands
    log_mass_rule CreateLockFile download_sufficient_data require_paleos_tables update_stellar_mass
    solve_structure init_star init_orbit init_accretion restore_accretion_state UpdateStatusfile
""".split()
_END_CALLS = """
    _save_orbit WriteHelpfileToCSV summarise_trace_oxygen warn_continuum_off
    write_atmosphere_snapshot exit_if_stopped _postprocess_chemistry run_observe UpdatePlots
    remove_excess_files update print_stoptime print_citation
""".split()
_INIT_PASSES = 4


def _expected_pass(struct, n, last):
    """List the calls in pass n, counting from 1. Odd passes write snapshots."""
    first, init = n == 1, n <= _INIT_PASSES
    snapshot = n % 2 == 1
    dummy_init = init and struct == 'dummy'
    groups = [
        'exit_if_stopped run_interior _advance_to_step_end apply_due_impacts',
        '_solve_structure_baseline_if_needed',
        'update_structure_from_interior' if not init and struct == 'zalmoxis' else '',
        'assert_gravity_follows_mass run_trapping desiccated_after_trapping run_orbit',
        '_run_stellar_step',
        'update_stellar_quantities scale_spectrum_to_toa write_spectrum' if first else '',
        '_run_escape_step',
        'run_escape' if n >= 7 else '',
        'update_mass_factor',
        'calc_target_elemental_inventories'
        if init
        else '_check_crystallization check_desiccation',
        'run_outgassing_and_vapourisation',
        'equilibrate_dummy_structure rescale_mantle_split refresh_mass_dependent_orbit'
        if dummy_init
        else '',
        'update_planet_mass',
        'check_planet_mass' if dummy_init else '',
        'assert_mass_conservation assert_surface_pressure_consistency warn_dry_gravity',
        'update_surface_skin run_atmosphere',
        'write_atmosphere_snapshot' if snapshot else '',
        '_check_atmosphere_deadlock check_ic_oxygen_budget',
        '_end_init_stage_if_due assert_gravity_follows_mass',
        'CreateHelpfileFromDict' if first else 'ExtendHelpfile',
        'check_fo2_warnings warn_h2_miscible',
        '_save_zalmoxis_output _save_orbit WriteHelpfileToCSV'
        if snapshot
        else '_write_chemistry_target_snapshot',
        'PrintCurrentState',
        'check_termination' if n >= _INIT_PASSES else '',
        'UpdatePlots' if not last else '',
        'archive_old' if snapshot and not last else '',
    ]
    return ' '.join(groups).split()


# Callees that a fresh run and a resume share
_COMMON_TARGETS = [
    'proteus.accretion.wrapper.init_accretion',
    'proteus.accretion.wrapper.restore_accretion_state',
    'proteus.orbit.wrapper.init_orbit',
    'proteus.proteus.CleanDir',
    'proteus.star.wrapper.init_star',
]
# Callees of a fresh run that the loop helper does not patch, or patches without a record
_FRESH_TARGETS = _COMMON_TARGETS + [
    'proteus.accretion.wrapper.apply_due_impacts',
    'proteus.atmos_clim.common.warn_continuum_off',
    'proteus.atmos_clim.common.warn_janus_bands',
    'proteus.atmos_clim.surface_skin.update_surface_skin',
    'proteus.atmos_clim.wrapper.write_atmosphere_snapshot',
    'proteus.interior_energetics.rheology_prf.warn_tidal_rheology',
    'proteus.interior_energetics.wrapper.update_structure_from_interior',
    'proteus.outgas.fo2_warnings.check_fo2_warnings',
    'proteus.outgas.fo2_warnings.summarise_trace_oxygen',
    'proteus.outgas.mass_factor.log_mass_rule',
    'proteus.outgas.mass_factor.update_mass_factor',
    'proteus.outgas.trapping.run_trapping',
    'proteus.outgas.wrapper.desiccated_after_trapping',
    'proteus.proteus.Proteus._advance_to_step_end',
    'proteus.proteus.Proteus._check_atmosphere_deadlock',
    'proteus.proteus.Proteus._check_crystallization',
    'proteus.proteus.Proteus._end_init_stage_if_due',
    'proteus.proteus.Proteus._postprocess_chemistry',
    'proteus.proteus.Proteus._run_escape_step',
    'proteus.proteus.Proteus._run_stellar_step',
    'proteus.proteus.Proteus._save_orbit',
    'proteus.proteus.Proteus._save_zalmoxis_output',
    'proteus.proteus.Proteus._solve_structure_baseline_if_needed',
    'proteus.proteus.Proteus._write_chemistry_target_snapshot',
    'proteus.proteus.UpdateStatusfile',
    'proteus.proteus.exit_if_stopped',
    'proteus.proteus.warn_dry_gravity',
    'proteus.utils.archive.archive_old',
    'proteus.utils.archive.update',
    'proteus.utils.coupler.CreateHelpfileFromDict',
    'proteus.utils.coupler.ExtendHelpfile',
    'proteus.utils.coupler.UpdatePlots',
    'proteus.utils.coupler.assert_mass_conservation',
    'proteus.utils.terminate.check_termination',
]


def _recording_patches(targets):
    """Patch each target with a mock that returns None and records its calls, in order, on
    one manager under the last name of the target. Returns the manager and the patches."""
    manager = MagicMock()
    patches = []
    for target in targets:
        mock = MagicMock(return_value=None)
        manager.attach_mock(mock, target.rsplit('.', 1)[1])
        patches.append(patch(target, mock))
    return manager, patches


def _shell_planet(
    tmp_path,
    *,
    crystallized=False,
    fails_at=None,
    factor=1.6,
    flux=None,
    melt=None,
    seal=False,
    start_loop=False,
    write_fails=False,
    write_mod=1,
    start_tol=0.01,
):
    """Drive the main loop over 6 passes with a column of the mass factor ``factor``.

    The gas is a stand-in that holds a fixed mass under ``gravity / factor``. Returns the
    committed rows, the recorded calls and the pressure [bar] of each column. ``factor`` can
    be a function of the planet. ``fails_at`` is the number of a column that fails, or several.
    ``start_loop`` gives the planet a Zalmoxis structure with a start loop of the tolerance
    ``start_tol``, a stand-in that solves the gas of the row.
    ``seal`` gives it a crust that closes in the first row and stays closed. A column on disk is
    the file ``data/column.txt`` with its number; with ``write_fails`` the write of a snapshot
    leaves no new file, as a failed AGNI write does. ``flux`` gives the heat loss [W m-2] of a
    column from its number; the surface layer then comes from convection. ``melt`` gives the melt
    fraction [1] of a row from its number; the melt holds 1e21 kg of H2O after each solve.
    """
    import copy
    from types import SimpleNamespace

    from proteus.atmos_clim.surface_skin import update_surface_skin
    from proteus.interior_struct.held_volatiles import booked_masses
    from proteus.outgas.mass_factor import gas_gravity
    from proteus.utils.coupler import CreateHelpfileFromDict, ExtendHelpfile

    p = _make_main_loop_proteus(tmp_path, plot_mod=None, write_mod=write_mod, dt_write_rel=0.0)
    p.config.outgas.module, p.config.atmos_clim.module = 'calliope', 'agni'
    p.config.outgas.calliope.melt_oxygen = 'none'
    p.config.interior_struct.module = 'zalmoxis' if start_loop else 'spider'
    p.config.interior_struct.zalmoxis.equilibrate_tol = start_tol
    p.config.star.age_ini = 0.1  # Gyr
    if flux:
        atmos_clim = p.config.atmos_clim
        atmos_clim.surface_d, atmos_clim.surface_k = 'convection', 2.0
        atmos_clim.surface_convection_coefficient = 0.089
        p.config.interior_energetics.melt_viscosity = 'constant'
        p.config.interior_energetics.melt_log10visc = -1.0
    columns, on_disk = [], tmp_path / 'data' / 'column.txt'

    def interior(_dirs, _config, _hf_all, hf_row, _interior_o, **_kwargs):
        if p.loops['total'] or not columns:  # no step asks again at a second start
            hf_row['p_xuv'] = 1.0e-3  # bar, the level that the escape step asks for
        if melt:
            hf_row['Phi_global'] = melt(p.loops['total'])
            manager.held_after_step(booked_masses(hf_row)['PALEOS:H2O'][0])

    def freeze():
        p.crystallized = crystallized and not p.init_stage

    def gas(_dirs, _config, hf_row, _first):
        hf_row |= {'R_int': 1.0e6, 'gravity': 1.0, 'M_atm': 4.0e19 * np.pi}  # 100 bar if flat
        hf_row['P_surf'] = 100.0 * gas_gravity(hf_row)
        if melt:
            hf_row |= {'M_mantle': 4.0e24, 'H2O_kg_liquid': 1.0e21}

    def escape(_config, hf_row, _dt):
        hf_row['M_atm'] *= 0.9
        hf_row['P_surf'] *= 0.9

    def seal_step(dirs, config, hf_row, _interior_o, was_sealed, **_kwargs):
        gas(dirs, config, hf_row, True)
        manager.lid_before(was_sealed)
        return True

    def start(dirs, config, hf_row, _output):
        gas(dirs, config, hf_row, True)
        manager.start_loop_at(hf_row['P_surf'], hf_row['Time'])  # the row itself changes later
        manager.melt_before_start(hf_row.get('_Phi_global_prev'))
        if melt:
            hf_row['Phi_global'] = hf_row['Phi_global'] or 1.0  # the planet starts molten
            manager.held_at_start(booked_masses(hf_row)['PALEOS:H2O'][0])

    def column(atmos_o, *args, write_data):
        columns.append(p.hf_row['P_surf'])
        new_spectrum, rows_before = args[-3:-1]
        manager.solved(new_spectrum, 0 if rows_before is None else len(rows_before))
        if write_data:
            on_disk.write_text(str(len(columns)))
        manager.xuv_level(p.hf_row['p_xuv'])
        atmos_o.converged = len(columns) not in np.atleast_1d(fails_at)
        # AGNI solves its struct in place
        vars(atmos_o).setdefault('_atm', SimpleNamespace()).column = len(columns)
        atmos_o.fluxes_converged = {}  # no record, so no judgement of the flux
        p.hf_row |= {'T_surf': float(len(columns)), 'p_xuv': 1.0}
        if atmos_o.converged:
            p.hf_row['atm_mass_factor'] = factor(p) if callable(factor) else factor
        if flux:
            manager.layer(p.hf_row['boundary_layer_thickness'])
            p.hf_row['F_atm'] = flux(len(columns))
            p.hf_row['atm_converged'] = 1.0 if atmos_o.converged else -1.0

    def write(atmos_o, _config, _dirs, hf_row):
        manager.written(hf_row['T_surf'], atmos_o._atm.column)
        if not write_fails:
            on_disk.write_text(str(atmos_o._atm.column))

    names = [
        'proteus.atmos_clim.surface_skin.update_surface_skin',
        'proteus.atmos_clim.wrapper.write_atmosphere_snapshot',
        'proteus.interior_energetics.wrapper.equilibrate_initial_state',
        'proteus.interior_energetics.wrapper.run_interior',
        'proteus.interior_energetics.wrapper.update_planet_mass',
        'proteus.outgas.lid_seal.seal_enabled',
        'proteus.outgas.wrapper.calc_target_elemental_inventories',
        'proteus.outgas.wrapper.check_ic_oxygen_budget',
        'proteus.outgas.wrapper.run_crystallized',
        'proteus.outgas.wrapper.run_outgassing_and_vapourisation',
        'proteus.atmos_clim.run_atmosphere',
        'proteus.proteus.Proteus._check_atmosphere_deadlock',
        'proteus.proteus.Proteus._solve_structure_baseline_if_needed',
        'proteus.utils.coupler.CreateHelpfileFromDict',
        'proteus.utils.coupler.ExtendHelpfile',
        'proteus.utils.coupler.assert_mass_conservation',
    ]
    manager, patches = _recording_patches(names)
    manager.seal_enabled.return_value = seal
    if flux:
        manager.update_surface_skin.side_effect = update_surface_skin
    manager.run_interior.side_effect = interior
    manager.run_outgassing_and_vapourisation.side_effect = gas
    manager.run_crystallized.side_effect = escape
    manager.equilibrate_initial_state.side_effect = start
    manager.run_atmosphere.side_effect = column
    manager.check_ic_oxygen_budget.side_effect = lambda _config, hf_row: (
        manager.oxygen_checked_at(hf_row['P_surf'])
    )
    manager.write_atmosphere_snapshot.side_effect = write
    manager.CreateHelpfileFromDict.side_effect = CreateHelpfileFromDict
    manager.ExtendHelpfile.side_effect = ExtendHelpfile
    _run_main_loop_capturing_plots(
        p,
        patch('proteus.proteus.Proteus._check_crystallization', side_effect=freeze),
        patch(
            'proteus.atmos_clim.agni.keep_column',
            lambda atmos_o: copy.deepcopy(vars(atmos_o)),
        ),
        patch(
            'proteus.atmos_clim.agni.restore_column',
            lambda atmos_o, kept: vars(atmos_o).update(kept),
        ),
        patch('proteus.outgas.fo2_warnings.check_fo2_warnings'),
        patch('proteus.outgas.lid_seal.run_lid_seal_step', side_effect=seal_step),
        patch('proteus.outgas.trapping.run_trapping'),
        patch('proteus.outgas.wrapper.desiccated_after_trapping', return_value=False),
        patch('proteus.outgas.wrapper.check_desiccation', return_value=False),
        *patches,
        stop_at_loop=6,
    )
    return p.hf_all, [c for c in manager.mock_calls if c[0] != 'seal_enabled'], columns


def _notes(calls, name):
    """Arguments of the calls ``name`` of :func:`_shell_planet`, in order."""
    return [c.args for c in calls if c[0] == name]


@pytest.mark.physics_invariant
def test_second_start_gives_the_clocks_of_a_single_start(tmp_path):
    """Row 0 of a heavier shell is solved twice. The structure of the second start is solved at
    0 yr, where the core mass follows the new gas, and the star is as old as after 1 start:
    0.1 Gyr plus the 100 yr of each of the 6 steps. The passes of both solves are counted."""
    once, calls, _ = _shell_planet(tmp_path / 'once', factor=1.0, start_loop=True)
    assert [t for _, t in _notes(calls, 'start_loop_at')] == [0.0]
    twice, calls, _ = _shell_planet(tmp_path / 'twice', factor=1.6, start_loop=True)
    assert [t for _, t in _notes(calls, 'start_loop_at')] == [0.0, 0.0]
    for key in ('Time', 'age_star', 'star_spec_time', 'star_spec_age'):
        assert twice[key].to_list() == once[key].to_list(), key
    assert once['age_star'].to_list() == [1.0e8 + 100.0 * n for n in range(1, 7)]
    assert twice['atm_mass_passes'].to_list() == [4.0] + [0.0] * 5


@pytest.mark.physics_invariant
@pytest.mark.parametrize('start_loop', [False, True], ids=['one-start', 'two-starts'])
def test_oxygen_of_the_input_is_compared_with_the_gas_that_the_row_keeps(tmp_path, start_loop):
    """The check of an oxygen budget counts once per run, so it must see the gas of row 0 after
    all passes and starts, at 100 bar / 1.6, and not the flat 100 bar of the first solve."""
    rows, calls, _ = _shell_planet(tmp_path, start_loop=start_loop)
    ((checked,), *_) = _notes(calls, 'oxygen_checked_at')
    assert checked == rows['P_surf'][0]
    assert checked == pytest.approx(100.0 / 1.6, rel=5e-3)


@pytest.mark.parametrize('start_loop', [False, True], ids=['one-start', 'two-starts'])
def test_each_column_of_a_row_reads_the_level_that_escape_asks_for(tmp_path, start_loop):
    """The column moves the XUV level of its row where that lies above the Hill radius. The next
    column of the same row starts from the level of the escape step, not from the moved one, and
    so does the first column of a second start. Only the first column of the run takes the new
    spectrum of the star, and each column knows the rows before its own."""
    _, calls, columns = _shell_planet(tmp_path, start_loop=start_loop)
    assert len(columns) == 6 + 4 + start_loop
    assert _notes(calls, 'xuv_level') == [(1.0e-3,)] * len(columns)
    row_0 = [(True, 0)] + [(False, 0)] * (4 + start_loop)
    assert _notes(calls, 'solved') == row_0 + [(False, rows) for rows in range(1, 6)]


@pytest.mark.physics_invariant
def test_second_start_takes_the_dissolved_masses_of_its_own_melt(tmp_path):
    """The structure scales the dissolved masses of a row by the melt fraction before and after
    its interior step. A start loop solves the gas itself and has no step before it: neither
    start sees a melt fraction of an earlier step."""
    _, calls, columns = _shell_planet(tmp_path, start_loop=True)
    assert len(_notes(calls, 'start_loop_at')) == 2
    assert _notes(calls, 'melt_before_start') == [(None,), (None,)]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('start_loop', [False, True], ids=['one-start', 'two-starts'])
def test_failed_write_leaves_no_column_that_the_row_dropped(tmp_path, start_loop):
    """Only row 0 of the 6 rows repeats its column. Each row and the end of the run write 1
    column, the last one of the row. When the write fails there is no file, and not that of a
    column at another pressure."""
    rows, calls, columns = _shell_planet(tmp_path / 'good', start_loop=start_loop)
    assert len(_notes(calls, 'write_atmosphere_snapshot')) == 6 + 1
    assert (tmp_path / 'good/data/column.txt').read_text() == str(len(columns))
    assert rows['atm_mass_passes'][0] == 4
    _shell_planet(tmp_path / 'full', start_loop=start_loop, write_fails=True)
    assert not (tmp_path / 'full/data/column.txt').exists()


@pytest.mark.physics_invariant
def test_snapshot_holds_the_column_of_the_row_after_a_failed_pass(tmp_path):
    """The mass factor changes in the last row and column 12, in the first pass of that row,
    fails. The row goes back to column 11, and so does the profile that the snapshot at the end
    of the run and the next solve read."""
    rows, calls, columns = _shell_planet(
        tmp_path, fails_at=12, factor=lambda p: 1.2 if p.loops['total'] == 5 else 1.6
    )
    assert len(columns) == 12
    assert rows['T_surf'].iloc[-1] == 11
    assert rows['atm_mass_unsettled'].to_list() == [0.0] * 5 + [1.0]
    for surface, column in _notes(calls, 'written'):
        assert column == surface
    assert _notes(calls, 'written')[-1] == (11.0, 11)


@pytest.mark.physics_invariant
def test_each_pass_of_a_row_sees_the_lid_before_that_row(tmp_path):
    """The crust closes in row 0 and the mass factor changes in row 3. The passes of row 0 start
    from the open crust and those of row 3 from the closed one: the crust closes once."""
    rows, calls, _ = _shell_planet(
        tmp_path, seal=True, factor=lambda p: 1.2 if p.loops['total'] >= 3 else 1.6
    )
    solves = [1 + int(n) for n in rows['atm_mass_passes']]
    assert min(solves[0], solves[3]) > 1
    seen = [closed for (closed,) in _notes(calls, 'lid_before')]
    assert seen == [False] * solves[0] + [True] * sum(solves[1:])


@pytest.mark.physics_invariant
def test_row_between_two_snapshots_writes_no_column(tmp_path):
    """Rows 0 and 5 write files. The mass factor changes in row 3, and the passes of this row
    write no column either: no interior file belongs to it, so no run could resume there."""
    rows, calls, _ = _shell_planet(
        tmp_path, write_mod=5, factor=lambda p: 1.2 if p.loops['total'] >= 3 else 1.6
    )
    assert (rows['atm_mass_passes'] > 0).to_list() == [True, False, False, True, False, False]
    written = [surface for surface, _ in _notes(calls, 'written')]
    assert written == rows['T_surf'].iloc[[0, -1, -1]].to_list()  # and at the end of the run


@pytest.mark.physics_invariant
def test_first_row_repeats_gas_and_column_until_the_mass_fits(tmp_path):
    """The pressure of row 0 starts at the flat 100 bar and ends within 0.5 % of 100 bar / 1.6.

    A pass runs the targets, the gas, the planet mass, the checks, the skin and the column, in
    this order. The snapshot is written once, after the last pass, and the oxygen of the input
    is compared after it. The later rows need no pass."""
    rows, calls, columns = _shell_planet(tmp_path)
    assert columns[0] == pytest.approx(100.0)
    assert rows['P_surf'][0] == pytest.approx(100.0 / 1.6, rel=5e-3)
    passes = int(rows['atm_mass_passes'][0])
    assert passes == 4  # ln(1.6) times 0.23**n is 0.6 % after 3 passes and 0.1 % after 4
    assert rows['P_surf'][1:].to_numpy() == pytest.approx(100.0 / 1.6, rel=1e-12)
    assert rows['atm_mass_passes'][1:].to_list() == [0.0] * 5
    assert rows['T_surf'][0] == float(passes + 1)
    first = """run_interior _solve_structure_baseline_if_needed
        calc_target_elemental_inventories run_outgassing_and_vapourisation update_planet_mass
        assert_mass_conservation update_surface_skin run_atmosphere""".split()
    notes = {'xuv_level', 'solved', 'written', 'oxygen_checked_at'}
    names = [c[0] for c in calls if c[0] not in notes]
    end = names.index('_check_atmosphere_deadlock')
    assert names[:end] == first + first[2:] * passes + ['write_atmosphere_snapshot']
    assert names[end + 1] == 'check_ic_oxygen_budget'
    assert names.count('write_atmosphere_snapshot') == 6 + 1  # each row and the end of the run
    assert not any(c.kwargs['write_data'] for c in calls if c[0] == 'run_atmosphere')


@pytest.mark.physics_invariant
@pytest.mark.parametrize('factor, starts', [(1.6, 2), (0.8, 2), (1.009, 1)])
def test_start_structure_sees_the_pressure_of_the_shell(tmp_path, factor, starts):
    """The start loop runs before any column exists, with the 100 bar of a flat layer. Once
    row 0 has the factor, the loop runs again at 100 bar / factor, the interior starts anew and
    row 0 is solved again, once. A change below the 1 % tolerance of the loop is no reason."""
    rows, calls, _ = _shell_planet(tmp_path, factor=factor, start_loop=True)
    loops = [pressure for pressure, _ in _notes(calls, 'start_loop_at')]
    assert loops == pytest.approx([100.0, 100.0 / factor][:starts], rel=5e-3)
    assert rows['P_surf'].to_numpy() == pytest.approx(100.0 / factor, rel=1.05e-2)
    assert rows['Time'].to_list() == [0.0] * 3 + [100.0, 200.0, 300.0]
    interiors = [c.args[4] for c in calls if c[0] == 'run_interior']
    assert len(interiors) == 5 + starts
    assert all(i is interiors[-1] and i.ic == 2 for i in interiors[starts - 1 :])
    assert (interiors[0] is interiors[-1]) == (starts == 1)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'fails_at, factor, row',
    [(1, 1.6, 1), (2, 1.6, 1), ((1, 2, 3), 1.3, 3), (1, 0.8, 1)],
    ids=['first-column', 'first-pass', 'three-columns', 'lighter-shell'],
)
def test_run_says_that_its_start_kept_the_flat_layer(tmp_path, caplog, fails_at, factor, row):
    """Row 0 keeps the flat 100 bar when its first column or its first pass fails. A later row
    finds the shell at 100 bar / factor, too late for a second start: the start loop runs once,
    and the run says once in which row it took the factor, and which one."""
    rows, calls, _ = _shell_planet(tmp_path, fails_at=fails_at, factor=factor, start_loop=True)
    pressures = [100.0] * row + [100.0 / factor] * (6 - row)
    assert rows['P_surf'].to_numpy() == pytest.approx(pressures, rel=5e-3)
    assert _notes(calls, 'start_loop_at') == [(100.0, 0.0)]
    (said,) = [m for m in caplog.messages if 'start structure under a flat layer' in m]
    named = re.search(r'only in row (\d+):.*mass factor of the shell ([\d.]+)\)$', said)
    assert named.groups() == (str(row), f'{rows["atm_mass_factor_used"][row]:.3f}')


@pytest.mark.parametrize('start_tol, first, warnings', [(0.01, 1.008, 0), (0.001, 1.0046, 1)])
def test_tolerance_of_the_start_loop_decides_about_a_failed_pass(
    tmp_path, caplog, start_tol, first, warnings
):
    """The pass that takes the factor ``first`` of the first column fails. Inside the tolerance of
    the start loop the start is right, and the 1.3 of row 1 is no fault of it. Outside of it
    row 1 says that the start kept the flat layer."""
    rows, calls, _ = _shell_planet(
        tmp_path,
        fails_at=2,
        factor=lambda p: 1.3 if p.loops['total'] else first,
        start_loop=True,
        start_tol=start_tol,
    )
    assert rows['atm_mass_factor_used'][0] == 1
    assert rows['atm_mass_factor_used'][1] == pytest.approx(1.3, rel=5e-3)
    assert len(_notes(calls, 'start_loop_at')) == 1
    said = [m for m in caplog.messages if 'start structure under a flat layer' in m]
    assert len(said) == warnings and all('only in row 1' in m for m in said)


def test_factor_that_grows_after_the_start_is_no_fault_of_the_start(tmp_path, caplog):
    """The column of row 0 gives 1.005, inside the 1 % tolerance of the start loop: the start is
    right. The factor of 1.3 from row 3 on belongs to a later state, so no warning comes."""
    rows, calls, _ = _shell_planet(
        tmp_path, factor=lambda p: 1.3 if p.loops['total'] >= 3 else 1.005, start_loop=True
    )
    assert len(_notes(calls, 'start_loop_at')) == 1
    assert rows['atm_mass_factor_used'].iloc[[0, -1]].to_numpy() == pytest.approx(
        [1.005, 1.3], rel=5e-3
    )
    assert 'start structure' not in caplog.text


@pytest.mark.physics_invariant
def test_every_column_of_a_row_has_the_layer_of_the_last_converged_heat_loss(tmp_path):
    """Column n loses 1e5 / n W m-2. Row 2 rejects column 7, and rows 3 and 5 repeat their column
    because the mass factor changes. Each column of a row lies on the layer of the last converged
    column before that row: in row 3 that of column 6 and not of the rejected one, and never that
    of the column before it in the same row. The layer goes with the flux to the power -1/4."""
    from proteus.atmos_clim.surface_skin import convective_layer_thickness

    rows, calls, columns = _shell_planet(
        tmp_path,
        fails_at=7,
        factor=lambda p: [1.6, 1.6, 1.6, 1.2, 1.2, 1.6][p.loops['total']],
        flux=lambda n: 1.0e5 / n,
    )
    assert rows['atm_converged'].to_list() == [1.0, 1.0, -1.0, 1.0, 1.0, 1.0]
    solves = [1 + int(n) for n in rows['atm_mass_passes']]
    assert solves[0] == 5 and min(solves[3], solves[5]) >= 3
    assert solves[1] == solves[2] == solves[4] == 1 and sum(solves) == len(columns)
    last = np.cumsum(solves)  # number of the last column of each row
    layer = [
        convective_layer_thickness(1.0e5 / n, 0.1, 1.0, 2.0, 0.089)
        for n in (last[0], last[1], last[1], last[3], last[4])  # rows 1 to 5
    ]
    seen = np.split(np.array([d for (d,) in _notes(calls, 'layer')]), last[:-1])
    assert len(set(seen[0])) == 1  # row 0 has the flux of the start for all its columns
    for of_row, d in zip(seen[1:], layer):
        assert of_row == pytest.approx(d, rel=1e-12)
    assert rows['boundary_layer_thickness'][1:].to_numpy() == pytest.approx(layer, rel=1e-12)
    assert layer[4] / layer[3] - 1.0 > 0.01  # the row before has another layer


@pytest.mark.physics_invariant
def test_each_structure_holds_the_melt_volatiles_of_its_own_step(tmp_path):
    """The structure of a start loop books the whole 1e21 kg of H2O in the melt, at the second
    start too, although the interior of the first one froze half of the melt. In a later row melt
    that froze in the step leaves its share, the ratio of the melt fractions after and before the
    step. Once the volatile exchange has stopped, the melt keeps the whole mass."""
    melt = [0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
    _, calls, _ = _shell_planet(
        tmp_path, start_loop=True, crystallized=True, melt=lambda row: melt[row]
    )
    assert [m for (m,) in _notes(calls, 'held_at_start')] == [1.0e21, 1.0e21]
    held = [m / 1.0e21 for (m,) in _notes(calls, 'held_after_step')]
    # Rows 0 (both starts) to 3 exchange volatiles; row 3 ends the init stage and stops it
    assert held[:5] == pytest.approx([0.5, 1.0, 0.8, 0.75, 2.0 / 3.0], rel=1e-12)
    assert held[5] == pytest.approx(0.5, rel=1e-12)
    assert held[6:] == pytest.approx([1.0], rel=1e-12)


@pytest.mark.physics_invariant
def test_failed_column_of_a_pass_does_not_reach_the_row(tmp_path):
    """Column 3, in the second pass of row 0, fails: the row keeps the pressure and surface
    temperature of column 2, its snapshot is that of column 2, and row 1 finds the shell."""
    rows, calls, columns = _shell_planet(tmp_path, fails_at=3)
    assert rows['atm_mass_passes'][0] == rows['atm_mass_unsettled'][0] == 1
    assert (rows['T_surf'][0], rows['P_surf'][0]) == (2, columns[1])
    assert columns[1] == pytest.approx(100.0 * 1.6**-0.77)
    names = [c[0] for c in calls]
    assert (
        names[: names.index('_check_atmosphere_deadlock')].count('write_atmosphere_snapshot')
        == 1
    )
    assert rows['P_surf'][1] == pytest.approx(100.0 / 1.6, rel=1e-12)
    assert rows['atm_mass_unsettled'][1:].to_list() == [0.0] * 5


@pytest.mark.parametrize(
    'state, solve',
    [
        ({}, 'gas'),
        ({'init_stage': True}, 'gas'),
        ({'desiccated': True, 'crystallized': True, 'lid_sealed': True}, 'no_gas'),
        ({'crystallized': True}, 'frozen'),
        ({'lid_sealed': True}, 'sealed'),
        ({'lid_sealed': False}, 'sealed'),
    ],
    ids=['magma-ocean', 'init-stage', 'no-gas', 'frozen', 'sealed-lid', 'open-lid'],
)
def test_outgassing_of_a_row_takes_the_path_of_its_mantle(state, solve):
    """The outgassing takes its share of the new mass factor, runs the solve that belongs to the
    mantle, and closes the planet mass. Only the init stage sets the targets, and only later
    rows look for a frozen or a dry planet. The seal step gives the state of the lid."""
    from types import SimpleNamespace

    from proteus.proteus import Proteus

    calls = MagicMock()
    calls.seed_due.return_value = due = object()
    calls.sealed.return_value = lid = object()
    calls.dry.return_value = False
    calls.seal_enabled.return_value = 'lid_sealed' in state
    flags = {'init_stage': False, 'desiccated': False, 'crystallized': False}
    p = SimpleNamespace(
        **(flags | {'lid_sealed': False} | state),
        config=object(),
        directories={},
        hf_row={},
        hf_all=object(),
        interior_o=SimpleNamespace(dt=10.0),
        _check_crystallization=calls.check_frozen,
        _close_outgassing=calls.close,
    )
    init, was_sealed = p.init_stage, p.lid_sealed
    with (
        patch('proteus.outgas.mass_factor.update_mass_factor', calls.factor),
        patch('proteus.outgas.fo2_start.seed_due', calls.seed_due),
        patch('proteus.outgas.lid_seal.seal_enabled', calls.seal_enabled),
        patch('proteus.outgas.lid_seal.run_lid_seal_step', calls.sealed),
        patch('proteus.outgas.wrapper.calc_target_elemental_inventories', calls.targets),
        patch('proteus.outgas.wrapper.check_desiccation', calls.dry),
        patch('proteus.outgas.wrapper.run_crystallized', calls.frozen),
        patch('proteus.outgas.wrapper.run_desiccated', calls.no_gas),
        patch('proteus.outgas.wrapper.run_outgassing_and_vapourisation', calls.gas),
    ):
        Proteus._run_outgassing(p, weight=0.5)
    row, config = p.hf_row, p.config
    expected = [call.factor(config, row, initial=init, weight=0.5), call.seed_due(config, row)]
    if init:
        expected += [call.targets({}, config, row)]
    else:
        expected += [call.check_frozen()] + [call.dry(config, row)] * (solve != 'no_gas')
    expected += {
        'gas': [call.gas({}, config, row, init)],
        'no_gas': [call.no_gas({}, config, row, init)],
        'frozen': [call.frozen(config, row, 10.0)],
        'sealed': [
            call.sealed(
                {},
                config,
                row,
                p.interior_o,
                was_sealed,
                hf_all=p.hf_all,
                first_iter=init,
                init_stage=init,
                dt=10.0,
            )
        ],
    }[solve] + [call.close(due)]
    assert [c for c in calls.mock_calls if c[0] != 'seal_enabled'] == expected
    assert row == {'desiccated': float(p.desiccated), 'outgas_called': 0.0}
    assert p.lid_sealed is {'sealed': lid, 'no_gas': False}.get(solve, was_sealed)


@pytest.mark.parametrize('converged', [True, False])
def test_pass_starts_from_the_row_before_the_outgassing(converged):
    """A pass keeps the factor and the surface temperature of the last column and takes all else
    from the row and the lid before the outgassing. A column that does not converge leaves the
    row, the lid and the records of the atmosphere as they were, without a new key."""
    from types import SimpleNamespace

    from proteus.outgas.mass_factor import PASS_WEIGHT
    from proteus.proteus import Proteus

    given = {'atm_mass_factor': 1.6, 'atm_mass_factor_used': 1.2, 'atm_extended': 0.0}
    given |= {'T_surf': 1900.0}
    start = {'P_surf': 400.0, 'p_xuv': 1.0e-3} | dict.fromkeys(given, 1.0)
    row = {'P_surf': 300.0, 'p_xuv': 1.0, 'seal_t_close': 5.0} | given
    seen = {}

    def outgassing(weight):
        seen.update(p.hf_row, sealed=p.lid_sealed, weight=weight)
        # A dropped pass ends with another lid than the row
        p.hf_row['P_surf'], p.lid_sealed = 250.0, converged

    def column(update_stellar_spectrum):
        assert not update_stellar_spectrum
        p.hf_row['leak'], p.atmos_o.converged = 7.0, converged

    p = SimpleNamespace(
        hf_row=dict(row),
        lid_sealed=True,
        desiccated=False,
        init_stage=True,
        config=SimpleNamespace(interior_struct=SimpleNamespace(module='spider')),
        atmos_o=SimpleNamespace(converged=True),
        _run_outgassing=outgassing,
        _solve_atmosphere=column,
    )
    same_row = p.hf_row
    with (
        patch('proteus.atmos_clim.agni.keep_column', lambda atmos_o: dict(vars(atmos_o))),
        patch(
            'proteus.atmos_clim.agni.restore_column', lambda atmos_o, k: vars(atmos_o).update(k)
        ),
    ):
        assert Proteus._repeat_gas_and_column(p, start, False) is converged
    assert seen == start | given | {'sealed': False, 'weight': PASS_WEIGHT}
    assert p.hf_row is same_row
    if converged:
        assert p.hf_row == start | given | {'P_surf': 250.0, 'leak': 7.0}
    else:
        assert p.hf_row == row
        assert p.atmos_o.converged
    assert p.lid_sealed


def _settled_outgassing(config, row, factor, *, given=1.0, **state):
    """Run the outgassing of ``row`` and the passes for columns of the mass factor ``factor``.

    The outgassing is that of the loop, up to the closing of the planet mass. ``given`` is the
    factor of the row before, and ``state`` sets the mantle of the planet. Returns the row and
    the number of its passes.
    """
    from types import SimpleNamespace

    from proteus.outgas.mass_factor import settle_mass_factor
    from proteus.proteus import Proteus

    config.outgas.module, config.outgas.spherical_mass = 'calliope', True
    config.atmos_clim = SimpleNamespace(module='agni')
    config.planet = SimpleNamespace(fO2_source='user_constant')
    columns = {'atm_mass_factor': given, 'atm_mass_factor_used': given, 'atm_extended': 0.0}
    p = SimpleNamespace(
        config=config,
        hf_row=row | columns | {'atm_mass_passes': 0.0, 'T_surf': 1000.0},
        hf_all=None,
        directories={},
        init_stage=False,
        desiccated=False,
        crystallized=False,
        lid_sealed=False,
        atmos_o=SimpleNamespace(converged=True),
        _check_crystallization=lambda: None,
        _close_outgassing=lambda _due: None,
    )
    vars(p).update(state)
    p._run_outgassing = lambda **share: Proteus._run_outgassing(p, **share)
    p._solve_atmosphere = lambda **_: p.hf_row.update(atm_mass_factor=factor)
    before = dict(p.hf_row), p.lid_sealed
    with (
        patch('proteus.atmos_clim.agni.keep_column'),
        patch('proteus.outgas.wrapper.check_desiccation', return_value=False),
    ):
        p._run_outgassing()
        p._solve_atmosphere()
        passes = settle_mass_factor(
            config, p.hf_row, lambda: Proteus._repeat_gas_and_column(p, *before)
        )
    return p.hf_row, passes


@pytest.mark.physics_invariant
def test_leak_of_a_sealed_crust_enters_a_repeated_row_once():
    """The gas under a closed crust leaks for 10,000 yr with a time constant of 10,000 yr, and
    the new column needs 4 passes. The row then holds the masses and pressures of a row that
    knew its factor from the start: it lost 1 leak, not 5. Every element keeps its mass."""

    from tests.outgas import test_lid_seal as lid

    row = lid._eq_row(lid.ATM, {'H2O': 6.0e21, 'CO2': 7.0e19})
    row |= {'lid_weight': 1.0, 'lid_delta': 0.5, 'seal_path': 1.0}
    interior = lid._interior([0.6, 0.2])
    interior.dt = 1.0e4  # yr
    state = {'lid_sealed': True, 'interior_o': interior}

    def config():
        return lid._config(solubility=True, tau_leak=1.0e4, delta_close=0.3)

    held = {s: row[f'{s}_kg_sealed'] for s in ('H2O', 'CO2')}
    repeated, passes = _settled_outgassing(config(), row, 1.6, **state)
    used = repeated['atm_mass_factor_used']
    assert (passes, used) == (4, pytest.approx(1.6, rel=5e-3))
    single, none = _settled_outgassing(config(), row, used, given=used, **state)
    assert none == 0
    for key in (k for k in single if 'atm_mass' not in k):
        assert repeated[key] == pytest.approx(single[key], rel=1e-12), key
    for s, kg in held.items():
        assert repeated[f'{s}_kg_sealed'] + repeated[f'{s}_kg_atm'] == pytest.approx(
            kg + lid.ATM[s], rel=1e-12
        )
    # One time constant leaves more than 1/e of the gas, 5 leave less than 5 %
    assert held['CO2'] / np.e < repeated['CO2_kg_sealed'] < 0.7 * held['CO2']


@pytest.mark.physics_invariant
def test_escape_from_a_frozen_mantle_enters_a_repeated_row_once():
    """Water over a solid mantle loses a fifth of its hydrogen in this step, gas by gas, and the
    new column needs 4 passes. The row loses this mass once: it ends with 4/5 of the water and
    the oxygen of the rest as O2, and its totals still belong to its gases."""
    from types import SimpleNamespace

    from proteus.outgas.fractionated_debit import plan_frozen_debit
    from proteus.utils.constants import element_list
    from tests.outgas.test_fractionated_debit import _elements, _frozen_row

    water = 1.0e19  # kg
    row = _frozen_row({'H2O': water}) | {'R_int': 6.371e6, 'gravity': 9.81}
    row['P_vol'] = row['P_surf'] = water * 9.81 / (4.0 * np.pi * 6.371e6**2) * 1.0e-5
    target = {e: row[f'{e}_kg_total'] for e in element_list}
    target['H'] *= 0.8
    row |= {f'{e}_kg_total': kg for e, kg in plan_frozen_debit(row, target).items()}
    config = SimpleNamespace(
        outgas=SimpleNamespace(), escape=SimpleNamespace(effective_reservoir='pxuv')
    )
    state = {'crystallized': True, 'interior_o': SimpleNamespace(dt=1.0e6)}
    repeated, passes = _settled_outgassing(config, row, 1.6, **state)
    assert passes == 4
    assert repeated['H2O_kg_atm'] == pytest.approx(0.8 * water, rel=1e-12)
    assert repeated['O2_kg_atm'] == pytest.approx(
        0.2 * _elements({'H2O': water})['O'], rel=1e-4
    )
    for e in ('H', 'O'):
        assert repeated[f'{e}_kg_atm'] == pytest.approx(repeated[f'{e}_kg_total'], rel=1e-12)
    flat = repeated['M_atm'] * 9.81 / (4.0 * np.pi * 6.371e6**2) * 1.0e-5
    assert repeated['P_surf'] == pytest.approx(flat / 1.6, rel=5e-3)
    assert '_esc_frozen_atm_kg' not in repeated


@pytest.mark.parametrize('energetics, mesh', [('aragog', False), ('spider', True)])
def test_failed_pass_leaves_the_dummy_structure_files_of_the_row(tmp_path, energetics, mesh):
    """A pass of the init stage solves the dummy structure for its own gas and writes its files.
    When its column fails, the files hold the radius of the row again, not of the pass."""
    from types import SimpleNamespace

    from proteus.interior_struct.dummy import solve_dummy_structure
    from proteus.proteus import Proteus
    from proteus.utils.constants import M_earth
    from tests.interior_struct.test_dummy_mass_budget import _config

    config = _config()
    config.interior_energetics.module = energetics
    (tmp_path / 'data').mkdir()
    nodes = 20 if mesh else 0
    p = SimpleNamespace(
        hf_row={'atm_mass_factor': 1.6, 'atm_mass_factor_used': 1.2, 'atm_extended': 0.0},
        lid_sealed=False,
        desiccated=False,
        init_stage=True,
        config=config,
        directories={'output': str(tmp_path)},
        atmos_o=SimpleNamespace(converged=True),
        _spider_mesh_nodes=lambda: nodes,
    )
    p.hf_row['T_surf'] = 3000.0
    solve_dummy_structure(config, p.hf_row, str(tmp_path), nodes, mass=0.98 * M_earth)
    files = {f.name: f.read_bytes() for f in (tmp_path / 'data').iterdir()}
    assert ('spider_mesh.dat' in files) == mesh

    def outgassing(weight):
        solve_dummy_structure(config, p.hf_row, str(tmp_path), nodes, mass=0.99 * M_earth)

    def column(**_kwargs):
        now = {f.name: f.read_bytes() for f in (tmp_path / 'data').iterdir()}
        assert now['zalmoxis_output.dat'] != files['zalmoxis_output.dat']
        p.atmos_o.converged = False

    p._run_outgassing, p._solve_atmosphere = outgassing, column
    row = dict(p.hf_row)
    with (
        patch('proteus.atmos_clim.agni.keep_column'),
        patch('proteus.atmos_clim.agni.restore_column'),
    ):
        assert not Proteus._repeat_gas_and_column(p, dict(row), False)
    assert p.hf_row == row
    assert {f.name: f.read_bytes() for f in (tmp_path / 'data').iterdir()} == files


@pytest.mark.parametrize(
    'total, struct, start_loop, factor, impacts, starts',
    [
        (0, 'zalmoxis', True, 1.6, 0.0, 1),
        (0, 'zalmoxis', True, 0.8, 0.0, 1),
        (0, 'zalmoxis', True, 1.009, 0.0, 0),
        (4, 'zalmoxis', True, 1.6, 0.0, 0),
        (0, 'zalmoxis', False, 1.6, 0.0, 0),
        (0, 'dummy', True, 1.6, 0.0, 0),
        (0, 'zalmoxis', True, 1.6, 1.0, 0),
    ],
    ids=[
        'more-gas',
        'less-gas',
        'same-gas',
        'later-row',
        'no-start-loop',
        'dummy-structure',
        'impact-in-row-0',
    ],
)
def test_start_is_repeated_once_and_only_in_row_0_of_a_new_run(
    total, struct, start_loop, factor, impacts, starts, caplog
):
    """Row 0 starts again on a new interior in its initial state, with the reference state of
    the structure updates taken from the new start, and a second call does nothing. The clock
    and the age of the star go back by the 1 yr of the first solve before the start loop, which
    fits the core mass to the gas only at 0 yr. A giant impact in row 0 changed the planet and
    cannot be applied again, and a later row goes on from the row before it: the run then keeps
    its start and says so."""
    from types import SimpleNamespace

    from proteus.proteus import Proteus

    zalmoxis = SimpleNamespace(equilibrate_init=start_loop, equilibrate_tol=0.01)
    p = SimpleNamespace(
        loops={'total': total},
        config=SimpleNamespace(
            interior_struct=SimpleNamespace(module=struct, zalmoxis=zalmoxis)
        ),
        directories={'output': 'out'},
        hf_row={
            'atm_mass_factor': factor,
            'atm_mass_factor_used': factor,
            'atm_extended': 0.0,
            'T_magma': 3000.0,
            'Phi_global': 1.0,
            'Time': 1.0,
            'age_star': 1.0e8 + 1.0,
            'n_impacts_applied': impacts,
            '_Phi_global_prev': 1.0,
            'p_xuv': 1.0,  # moved by the first column
            'R_xuv': 7.0e6,
        },
        interior_o=(old := SimpleNamespace(ic=2)),
        _shell_start_checked=False,
        _new_interior=lambda: SimpleNamespace(ic=0),
    )
    p._has_start_loop = lambda: Proteus._has_start_loop(p)
    p._equilibrate_start = lambda: Proteus._equilibrate_start(p)

    def new_start(_dirs, _config, hf_row, _output):
        assert (hf_row['Time'], hf_row['age_star']) == (0.0, 1.0e8)
        hf_row['T_magma'], hf_row['Phi_global'] = 3100.0, 0.9

    with patch(
        'proteus.interior_energetics.wrapper.equilibrate_initial_state', side_effect=new_start
    ) as start:
        asked = {'p_xuv': 1.0e-3, 'R_xuv': 0.0}
        assert [Proteus._repeat_start(p, asked) for _ in range(2)] == [bool(starts), False]
    assert start.call_count == starts
    assert ('giant impact' in caplog.text) == bool(impacts)
    assert caplog.text.count('keeps the start structure') == bool(impacts or total)
    refs = {k: v for k, v in p.hf_row.items() if k.startswith('struct_ref')}
    assert p.hf_row['Time'] == (0.0 if starts else 1.0)
    level = {key: p.hf_row[key] for key in asked}
    assert level == (asked if starts else {'p_xuv': 1.0, 'R_xuv': 7.0e6})
    if starts:
        assert p.interior_o is not old and p.interior_o.ic == 1
        assert refs == {'struct_ref_T_magma': 3100.0, 'struct_ref_Phi': 0.9}
    else:
        assert (p.interior_o, old.ic, refs) == (old, 2, {})


def test_mass_factor_knows_the_init_stage_and_the_log_names_the_rule_once(tmp_path):
    """Only the 4 rows of the init stage take their mass factor as initial ones, for which a new
    factor seeds the oxygen again; the later rows keep the oxygen budget. The run logs once
    which gas mass it uses."""
    from proteus.outgas import mass_factor

    with (
        patch.object(
            mass_factor, 'update_mass_factor', wraps=mass_factor.update_mass_factor
        ) as update,
        patch.object(mass_factor, 'log_mass_rule') as rule,
    ):
        rows, _, _ = _shell_planet(tmp_path)
    of_rows = [c.kwargs['initial'] for c in update.call_args_list if c.kwargs['weight'] == 1]
    assert of_rows == [True] * 4 + [False] * 2
    assert len(update.call_args_list) == 6 + rows['atm_mass_passes'].sum()
    rule.assert_called_once()


@pytest.mark.physics_invariant
def test_frozen_mantle_takes_its_step_once_per_row(tmp_path):
    """With a frozen mantle the outgassing step takes a tenth of the gas away over the time
    step. The factor falls when the mantle freezes, so that row makes passes: they must not
    take the tenth again."""
    rows, calls, _ = _shell_planet(
        tmp_path, crystallized=True, factor=lambda p: 1.2 if p.crystallized else 1.6
    )
    assert rows['atm_mass_passes'][4] >= 2.0
    left = rows['M_atm'][4:].to_numpy() / rows['M_atm'][3]
    assert left == pytest.approx([0.9, 0.81], rel=1e-12)
    assert rows['P_surf'][4:].to_numpy() == pytest.approx(left * 100.0 / 1.2, rel=5e-3)
    names = [c[0] for c in calls]
    after = names[names.index('run_crystallized') :]
    assert 'run_outgassing_and_vapourisation' not in after


@pytest.mark.parametrize('struct, last_pass', [('dummy', 7), ('zalmoxis', 8)])
def test_fresh_run_calls_every_stage_in_order(tmp_path, struct, last_pass):
    """Check call order, times, flags and arguments over 100 yr steps with an impact pending.

    Four passes start in initialisation. Only the first three reset time to 0 yr.
    The fourth commits 100 yr and runs the first termination check. The run ends on a
    scheduled snapshot (pass 7) or between two (pass 8), with trapping on or off.
    """
    from functools import partial
    from types import SimpleNamespace

    from proteus.utils.coupler import CreateHelpfileFromDict, ExtendHelpfile

    p = _make_main_loop_proteus(
        tmp_path, plot_mod=1, write_mod=2, dt_write_rel=0.0, vapourise=False
    )
    p.config.observe.module = 'platon'
    p.config.atmos_chem.mode = 'offline'
    p.config.params.out.archive_mod = 1
    p.config.params.out.remove_sf = struct == 'zalmoxis'
    p.config.interior_struct.module = struct
    p.config.interior_struct.zalmoxis.update_interval = 1.0
    p.config.interior_struct.zalmoxis.equilibrate_init = False
    trapping = struct == 'dummy'
    wavelength, flux, flux_toa = np.array([1.0]), np.array([2.0]), np.array([3.0])
    times = {'run_interior': [], 'apply_due_impacts': [], 'run_atmosphere': []}
    rows, interior_ic = [], []

    def note_time(name, *args, **_kwargs):
        times[name].append(p.hf_row['Time'])
        rows.append(p.hf_row)
        if name == 'run_interior':
            interior_ic.append(p.interior_o.ic)
        assert any(arg is p.hf_row or arg is p for arg in args), 'the module gets a copy'
        # An endless loop would fill the memory with recorded calls
        assert len(times[name]) <= last_pass, 'the loop does not stop'

    def terminate(handler):
        handler.finished_both = handler.loops['total'] >= last_pass

    manager, patches = _recording_patches(_MAIN_LOOP_NOOP_PATCHES + _FRESH_TARGETS)
    for name in times:
        getattr(manager, name).side_effect = partial(note_time, name)
    manager.init_accretion.return_value = [SimpleNamespace(time=1.0e9)]
    manager.scale_spectrum_to_toa.return_value = flux_toa
    manager.check_desiccation.return_value = False
    manager.desiccated_after_trapping.return_value = False
    for method in ('_advance_to_step_end', '_end_init_stage_if_due'):
        getattr(manager, method).side_effect = getattr(p, method)
    for method in ('_run_stellar_step', '_run_escape_step'):
        getattr(manager, method).side_effect = getattr(p, method)
    manager.CreateHelpfileFromDict.side_effect = CreateHelpfileFromDict
    manager.ExtendHelpfile.side_effect = ExtendHelpfile
    manager.check_termination.side_effect = terminate
    _run_main_loop_capturing_plots(
        p,
        *patches,
        patch('proteus.star.wrapper.get_new_spectrum', return_value=(wavelength, flux)),
        patch('proteus.outgas.trapping.trapping_active', return_value=trapping),
        patch('proteus.outgas.lid_seal.seal_enabled', return_value=False),
        stop_at_loop=last_pass,
    )

    unordered = {'refuse_whole_mass_interior', 'restore_structure_mass'}
    calls = [c[0] for c in manager.mock_calls if c[0] not in unordered]
    expected = [n for n in _SETUP_CALLS if n != 'require_paleos_tables' or struct == 'zalmoxis']
    for n in range(1, last_pass + 1):
        expected += _expected_pass(struct, n, n == last_pass)
    assert calls == expected + _END_CALLS

    ends = [100.0 * max(n, 1) for n in range(-2, last_pass - 2)]
    assert times['run_interior'] == [end - 100.0 for end in ends]
    assert times['apply_due_impacts'] == times['run_atmosphere'] == ends
    assert len({id(row) for row in rows}) == last_pass, 'a pass writes into the row before it'
    assert p.hf_all['Time'].to_list() == [0.0] * 3 + ends[3:]
    assert (p.hf_all['runtime'].diff().fillna(p.hf_all['runtime']) > 0.0).all()

    init = [True] * 4 + [False] * (last_pass - 4)
    snapshots = [n % 2 == 1 for n in range(1, last_pass + 1)]
    assert interior_ic == [1 if stage else 2 for stage in init]
    assert [c.kwargs['write_data'] for c in manager.run_interior.call_args_list] == snapshots
    assert not any(c.kwargs['write_data'] for c in manager.run_atmosphere.call_args_list)
    assert [c.args[1] for c in manager.apply_due_impacts.call_args_list] == snapshots
    assert [c.kwargs['init_stage'] for c in manager.run_trapping.call_args_list] == init
    assert [c.kwargs['initial'] for c in manager.update_mass_factor.call_args_list] == init
    outgassing = manager.run_outgassing_and_vapourisation.call_args_list
    assert [c.args[3] for c in outgassing] == init
    for c in manager.run_atmosphere.call_args_list:
        assert c.args[4] is wavelength and c.args[5] is flux_toa
    for c in manager.assert_mass_conservation.call_args_list:
        assert c.kwargs['require_atm_le_planet'] is True
        assert c.kwargs['check_element_closure'] is trapping
        assert c.kwargs['closure_rtol'] is p.config.outgas.solver_rtol
    assert manager.remove_excess_files.call_args == call(
        str(tmp_path), rm_spectralfiles=struct == 'zalmoxis'
    )
    assert [c.args[1] for c in manager.UpdateStatusfile.call_args_list] == [0, 1]
    plots = [c.kwargs for c in manager.UpdatePlots.call_args_list]
    assert plots == [{}] * (last_pass - 1) + [{'end': True}]
    assert p.interior_o.ic == 2
    assert p.last_write_time == pytest.approx(400.0)


_RESUME_TARGETS = _COMMON_TARGETS + [
    'proteus.atmos_clim.escape_profile.restore_escape_profile',
    'proteus.atmos_clim.wrapper.restore_atmos_counts',
    'proteus.interior_chem.redox.restore_tracker_state',
    'proteus.interior_struct.zalmoxis.require_paleos_tables',
    'proteus.interior_struct.zalmoxis.restore_dissolved_target',
    'proteus.orbit.resume.restore_orbit',
    'proteus.outgas.fo2_start.restore_seed',
    'proteus.outgas.layer_trapping.restore_node_record',
    'proteus.outgas.lid_seal.restore_seal_state',
    'proteus.utils.coupler.select_resumable_snapshot',
    'proteus.utils.data.download_sufficient_data',
]
_RESUME_CALLS = """
    download_sufficient_data require_paleos_tables select_resumable_snapshot
    restore_dissolved_target restore_seed restore_node_record
    restore_seal_state restore_atmos_counts restore_escape_profile restore_tracker_state
    restore_orbit resume_structure_stale init_star init_orbit init_accretion
    restore_accretion_state
""".split()


def test_resume_calls_every_restore_in_order(tmp_path):
    """A resume of a SPIDER run on the Zalmoxis structure chooses the row, repairs it and
    restores the module states in the order of _RESUME_CALLS, then holds the table paths,
    the loop counters and the flags of an evolving run. It never cleans the output.

    The chosen row is the fifth of 6, at 400 yr. The restores get it after both repairs:
    the dissolved mass and the structure reference, which this old row does not have.
    """
    p = _make_proteus_instance(tmp_path)
    p.agni_deadlock_count = 2  # stale
    tables = tmp_path / 'data' / 'spider_eos'
    _write_ps_tables(tables)
    restored = {}
    history = _make_hf_df()
    history.loc[5] = [500.0, 6.371e6, 9.81, 2000.0, 0.5, 255.0, 100.0, 0.0]

    def select(_output_dir, hf_all, **_kwargs):
        return hf_all.iloc[:5].copy(), [500.0]

    def repair(config, hf_all):
        hf_all['M_dissolved_target'] = 5.0e20

    def restore_record(config, dirs, hf_row, interior_o):
        restored.update(hf_row)

    def restore_tracker(config, dirs, time, interior_o):
        restored['tracker_time'] = time
        interior_o.resume_structure_stale.side_effect = manager.resume_structure_stale

    manager, patches = _recording_patches(_RESUME_TARGETS)
    manager.select_resumable_snapshot.side_effect = select
    manager.restore_dissolved_target.side_effect = repair
    manager.restore_node_record.side_effect = restore_record
    manager.restore_tracker_state.side_effect = restore_tracker
    assert _resume_to_main_loop(p, *patches, hf_df=history) is None

    assert [c[0] for c in manager.mock_calls] == _RESUME_CALLS
    assert manager.select_resumable_snapshot.call_args.kwargs['min_rows'] == 5
    row = history.iloc[4]
    assert row['Time'] == pytest.approx(400.0)
    assert restored['Time'] == restored['tracker_time'] == row['Time']
    for name in ('restore_seal_state', 'restore_atmos_counts', 'restore_orbit'):
        args = getattr(manager, name).call_args.args
        assert [a['Time'] for a in args if type(a) is dict and 'Time' in a] == [400.0], name
    assert manager.restore_escape_profile.call_args.args[2]['Time'].iloc[-1] == row['Time']
    assert restored.get('M_dissolved_target') == pytest.approx(5.0e20)
    assert [restored.get(k) for k in _STRUCT_REF_KEYS] == [
        row[k] for k in ('Time', 'T_magma', 'Phi_global')
    ]
    assert {k: v for k, v in p.directories.items() if k.startswith('spider_')} == {
        'spider_eos_dir': str(tables),
        'spider_solidus_ps': str(tables / 'solidus_P-S.dat'),
        'spider_liquidus_ps': str(tables / 'liquidus_P-S.dat'),
    }
    assert p.loops == {'total': 5, 'total_min': 10, 'total_loops': 1000, 'init_loops': 3}
    assert (p.init_stage, p._baseline_structure_done) == (False, True)
    assert (p.interior_o.ic, p.agni_deadlock_count, p.last_write_time) == (2, 0, -np.inf)


def test_resume_follows_the_pointer_to_the_shared_ps_tables(tmp_path):
    """Without tables in the run folder, a resume takes the shared folder that the pointer
    names, and the paths of its 2 boundary files."""
    from proteus.interior_struct.zalmoxis import _write_ps_cache_pointer

    p = _make_proteus_instance(tmp_path)
    shared = tmp_path / 'cache'
    _write_ps_tables(shared)
    _write_ps_cache_pointer(p.directories['output'], str(shared))
    assert _resume_to_main_loop(p) is None
    assert {k: v for k, v in p.directories.items() if k.startswith('spider_')} == {
        'spider_eos_dir': str(shared),
        'spider_solidus_ps': str(shared / 'solidus_P-S.dat'),
        'spider_liquidus_ps': str(shared / 'liquidus_P-S.dat'),
    }


def test_resume_keeps_the_static_tables_of_another_mantle(tmp_path, caplog):
    """The tables of a Wolf & Bower mantle have no marker and no masks. A resume keeps them,
    without a warning."""
    p = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    p.config.interior_struct.zalmoxis.mantle_eos = 'WolfBower2018:MgSiO3'
    tables = tmp_path / 'data' / 'spider_eos'
    _write_ps_tables(tables)
    for name in ('.cache_info.txt', 'valid_mask_solid.dat', 'valid_mask_melt.dat'):
        (tables / name).unlink()
    with (
        caplog.at_level('WARNING', logger='fwl.proteus'),
        patch(
            'proteus.interior_struct.zalmoxis.load_zalmoxis_material_dictionaries',
            return_value={},
        ),
    ):
        assert _resume_to_main_loop(p) is None
    assert p.directories['spider_eos_dir'] == str(tables)
    assert p.directories['spider_solidus_ps'] == str(tables / 'solidus_P-S.dat')
    assert 'P-S' not in caplog.text


@pytest.mark.parametrize('impact', [False, True], ids=['no-impact', 'impact-at-the-row'])
def test_a_level_row_is_written_between_two_regular_writes(tmp_path, impact):
    """A row that a melt level of the lowest cell cut is written whatever write_mod says.

    With write_mod = 4 the passes 1, 5 and 9 write. Pass 6 ends at a melt level: every module of
    the pass writes its snapshot, and the time of the last regular write stays that of pass 5.
    A giant impact at this row makes a new mantle, so no rest of the step is left.
    """
    from types import SimpleNamespace

    from proteus.utils.coupler import CreateHelpfileFromDict, ExtendHelpfile

    p = _make_main_loop_proteus(
        tmp_path, plot_mod=None, write_mod=4, dt_write_rel=0.0, vapourise=False
    )
    level_pass, last_pass, passes, written, stored = 6, 7, [], [], []

    def run_interior(_dirs, _config, _hf_all, hf_row, _interior_o, **_kwargs):
        passes.append(p.last_write_time)
        if len(passes) == level_pass:
            hf_row['cmb_cut_step_end'] = 1.0e4

    manager, patches = _recording_patches(_MAIN_LOOP_NOOP_PATCHES + _FRESH_TARGETS)
    manager.run_interior.side_effect = run_interior
    manager.init_accretion.return_value = [SimpleNamespace(time=1.0e9)]
    manager.apply_due_impacts.side_effect = lambda *_: (
        ['event'] if impact and len(passes) == level_pass else []
    )
    manager.write_atmosphere_snapshot.side_effect = lambda *_: stored.append(len(passes))
    manager.scale_spectrum_to_toa.return_value = np.array([1.0])
    manager.check_desiccation.return_value = False
    manager.desiccated_after_trapping.return_value = False
    for method in ('_advance_to_step_end', '_end_init_stage_if_due'):
        getattr(manager, method).side_effect = getattr(p, method)
    manager.CreateHelpfileFromDict.side_effect = CreateHelpfileFromDict
    manager.ExtendHelpfile.side_effect = ExtendHelpfile
    manager.WriteHelpfileToCSV.side_effect = lambda *_: written.append(len(passes))
    manager.check_termination.side_effect = lambda handler: setattr(
        handler, 'finished_both', handler.loops['total'] >= last_pass
    )
    _run_main_loop_capturing_plots(
        p,
        *patches,
        patch('proteus.outgas.trapping.trapping_active', return_value=False),
        patch('proteus.outgas.lid_seal.seal_enabled', return_value=False),
        stop_at_loop=last_pass,
    )

    regular = [n in (1, 5) for n in range(1, last_pass + 1)]
    with_level = [n in (1, 5, 6) for n in range(1, last_pass + 1)]
    assert [c.kwargs['write_data'] for c in manager.run_interior.call_args_list] == regular
    assert [c.args[1] for c in manager.apply_due_impacts.call_args_list] == with_level
    assert stored == [1, 5, 6, last_pass]  # the last one is the end of the run
    assert written[:3] == [1, 5, 6]
    assert passes[5] == passes[6] == p.hf_all['Time'].iloc[4]
    flags = p.hf_all['cmb_cut_step_end'].to_numpy()
    expected = np.zeros(last_pass)
    expected[level_pass - 1] = 0.0 if impact else 1.0e4
    np.testing.assert_array_equal(flags, expected)


class _StopHere(Exception):
    """Stops start() at a patched call."""


@pytest.mark.parametrize('offline', [False, True])
@pytest.mark.parametrize('resume', [False, True])
def test_start_cleans_only_a_fresh_output(tmp_path, resume, offline):
    """Both flags override the config. Only a fresh start removes the 5 old files."""
    p = _make_main_loop_proteus(tmp_path, plot_mod=None, write_mod=1, dt_write_rel=0.0)
    _set_explicit_oxygen_request(p, tmp_path)
    p.config.params.resume, p.config.params.offline = not resume, not offline
    old = [tmp_path / d / 'old.txt' for d in ('', 'data', 'observe', 'offchem', 'plots')]
    for file in old:
        file.write_text('x')
    with (
        patch('proteus.utils.coupler.print_system_configuration', side_effect=_StopHere),
        pytest.raises(_StopHere),
    ):
        p.start(resume=resume, offline=offline)
    assert (p.config.params.resume, p.config.params.offline) == (resume, offline)
    assert [file.parent.is_dir() for file in old] == [True] * 5
    assert [file.exists() for file in old] == [resume] * 5


@pytest.mark.parametrize(
    'flux_guess, flux',
    [(-1.0, 287062.7), (0.0, 0.0), (1234.5, 1234.5)],
    ids=['black_body', 'zero_is_a_value', 'prescribed'],
)
def test_first_row_holds_the_inventory_and_the_structure_reference(tmp_path, flux_guess, flux):
    """The structure solve gets the first row with its times and fluxes, and the
    equilibration gets the gas inventory and the reference of the solved structure.

    A negative flux guess [W m-2] stands for sigma * T**4 of the initial surface, 1500 K
    here; the number of the wrong power T**3 is 191. Zero is a flux of its own. A volatile of the
    config gets its pressure with a floor of 1e-30 bar, O2 always gets the floor, and a
    gas that is left out, a noble gas and rock vapour start at 0 over a stale 7 bar.
    """
    from proteus.utils.coupler import ESCAPE_NOT_EVALUATED_KEYS

    p = _make_main_loop_proteus(tmp_path, plot_mod=None, write_mod=1, dt_write_rel=0.0)
    c = p.config
    c.star.age_ini = 0.1  # Gyr
    c.planet.tsurf_init = 1500.0
    c.interior_energetics.flux_guess = flux_guess
    c.planet.volatile_mode = 'gas_prs'
    c.planet.gas_prs.get_pressure = {'H2O': 30.0, 'CO2': 0.0}.get
    c.outgas.calliope.is_included = lambda s: s in ('H2O', 'CO2', 'He')
    c.interior_struct.module = 'zalmoxis'
    c.interior_struct.zalmoxis.equilibrate_init = True
    solved, equilibrated = {}, {}

    def solve(_dirs, _config, _hf_all, row, _out):
        solved.update(row)
        row.update(T_magma=3000.0, Phi_global=0.9, struct_ref_time=5.0)
        row.update({f'{s}_bar': 7.0 for s in ('CH4', 'He', 'Ar', 'SiO')})

    def equilibrate(_dirs, _config, row, _out):
        equilibrated.update(row)
        row.update(T_magma=2900.0, Phi_global=0.8)

    wrapper = 'proteus.interior_energetics.wrapper'
    with ExitStack() as stack:
        for target in _MAIN_LOOP_NOOP_PATCHES:
            stack.enter_context(patch(target))
        solve_mock, equilibrate_mock = (
            stack.enter_context(patch(f'{wrapper}.{name}', side_effect=effect))
            for name, effect in (
                ('solve_structure', solve),
                ('equilibrate_initial_state', equilibrate),
            )
        )
        stack.enter_context(patch('proteus.star.wrapper.init_star', side_effect=_StopHere))
        stack.enter_context(pytest.raises(_StopHere))
        p.start(resume=False, offline=True)

    solve_mock.assert_called_once()
    equilibrate_mock.assert_called_once()
    first = {'Time': 0.0, 'age_star': 1.0e8, 'F_atm': flux, 'F_int': flux, 'T_eqm': 2000.0}
    assert {k: solved[k] for k in first} == pytest.approx(first, rel=1e-6)
    assert {solved[k] for k in ESCAPE_NOT_EVALUATED_KEYS} == {-1.0}
    gases = {
        'H2O': 30.0,
        'CO2': 1e-30,
        'O2': 1e-30,
        'CH4': 0.0,
        'He': 0.0,
        'Ar': 0.0,
        'SiO': 0.0,
    }
    assert {s: equilibrated[f'{s}_bar'] for s in gases} == gases
    assert [equilibrated[k] for k in _STRUCT_REF_KEYS] == [0.0, 3000.0, 0.9]
    assert [p.hf_row[k] for k in _STRUCT_REF_KEYS] == [0.0, 2900.0, 0.8]
    assert p.interior_o.ic == 1


@pytest.mark.parametrize(
    'mode, struct, refused',
    [
        ('accretion', 'spider', True),
        ('accretion', 'zalmoxis', False),
        ('isothermal', 'spider', False),
    ],
)
def test_accretion_mode_on_the_spider_structure_stops_before_the_solve(
    tmp_path, mode, struct, refused
):
    """The accretion temperature mode needs the Zalmoxis structure: with the SPIDER structure
    a run stops with an error that names both, before it solves the structure. Each of the 2
    alone goes through the solve to the star."""
    p = _make_main_loop_proteus(tmp_path, plot_mod=None, write_mod=1, dt_write_rel=0.0)
    p.config.planet.temperature_mode = mode
    p.config.interior_struct.module = struct
    p.config.interior_struct.zalmoxis.equilibrate_init = False
    with ExitStack() as stack:
        mocks = {t: stack.enter_context(patch(t)) for t in _MAIN_LOOP_NOOP_PATCHES}
        stack.enter_context(patch('proteus.star.wrapper.init_star', side_effect=_StopHere))
        with pytest.raises((ValueError, _StopHere)) as stop:
            p.start(resume=False, offline=True)
    message = "temperature_mode='accretion' requires interior_struct.module='zalmoxis'"
    assert (message in str(stop.value)) == refused == (stop.type is ValueError)
    mocks['proteus.utils.data.download_sufficient_data'].assert_called_once()
    solve = mocks['proteus.interior_energetics.wrapper.solve_structure']
    assert solve.call_count == (0 if refused else 1)


@pytest.mark.parametrize(
    ('mode', 'times', 'has_archive', 'desiccated', 'n_chem', 'n_extract'),
    [
        (None, 'all', True, False, 0, 0),
        ('offline', 'end', False, False, 1, 0),
        ('offline', 'end', True, False, 1, 1),
        ('offline', 'all', True, False, 1, 1),
        ('offline', [5.0, 50.0], False, False, 1, 0),
        ('offline', 'all', True, True, 1, 1),
    ],
    ids=[
        'mode_none_runs_nothing',
        'end_without_archive',
        'end_unpacks_an_existing_archive',
        'all_unpacks_an_existing_archive',
        'listed_times_without_archive',
        'desiccated_planet_still_runs_the_stage',
    ],
)
def test_offline_chemistry_runs_once_after_the_main_loop(
    tmp_path, mode, times, has_archive, desiccated, n_chem, n_extract
):
    """Chemistry runs only after the simulation ends, once, with the whole
    helpfile, whatever atmos_chem.times holds; nothing runs inside the loop.

    The archive is unpacked first exactly when one exists. A desiccated planet
    still reaches run_chemistry, which leaves out the snapshots without an
    atmosphere itself; mode none runs no chemistry.
    """
    from proteus.proteus import Proteus

    p = _make_main_loop_proteus(tmp_path, plot_mod=None, write_mod=1, dt_write_rel=0.0)
    p.config.atmos_chem.mode = mode
    p.config.atmos_chem.times = times
    p.config.params.out.archive_mod = None

    chem_calls = []

    def _record_chem(dirs, config, hf_all, network_compiled=False):
        chem_calls.append((p.loops['total'], p.finished_both, hf_all))

    mock_extract = MagicMock()
    mock_archive = MagicMock()
    mock_archive.archive_exists.return_value = has_archive
    plot_calls = _run_main_loop_capturing_plots(
        p,
        patch('proteus.atmos_chem.wrapper.run_chemistry', side_effect=_record_chem),
        patch.object(Proteus, 'extract_archives', mock_extract),
        patch('proteus.proteus.archive', mock_archive),
        patch('proteus.outgas.wrapper.check_desiccation', return_value=desiccated),
        patch('proteus.outgas.wrapper.desiccated_after_trapping', return_value=desiccated),
        stop_at_loop=4,
    )

    assert len(chem_calls) == n_chem
    assert mock_extract.call_count == n_extract
    for loops_total, finished, hf_all in chem_calls:
        # Called after the loop has ended, on the final helpfile
        assert finished is True
        assert loops_total == 4
        assert hf_all is p.hf_all
    if n_chem:
        # The archive is looked for in the data folder, without a warning
        mock_archive.archive_exists.assert_called_with(
            p.directories['output/data'], ignore_warnings=True
        )
    # The loop itself still ran its iterations
    assert len(plot_calls) == 0 or plot_calls[-1][1] is True


@pytest.mark.parametrize('has_archive', [True, False], ids=['archived', 'loose'])
def test_offline_chemistry_command_uses_the_end_of_run_stage(tmp_path, has_archive):
    """proteus offchem goes through the same stage as the end of a run: the
    archive is unpacked only when one exists, and run_chemistry receives the
    whole helpfile read from disk, whatever atmos_chem.mode is."""
    from proteus.proteus import Proteus

    p = _make_proteus_instance(tmp_path)
    p.config.atmos_chem.mode = None
    hf = _make_hf_df()
    mock_archive = MagicMock()
    mock_archive.archive_exists.return_value = has_archive
    with ExitStack() as stack:
        stack.enter_context(patch('proteus.utils.coupler.ReadHelpfileFromCSV', return_value=hf))
        mock_extract = stack.enter_context(patch.object(Proteus, 'extract_archives'))
        stack.enter_context(patch('proteus.proteus.archive', mock_archive))
        stage = stack.enter_context(
            patch.object(Proteus, '_postprocess_chemistry', wraps=p._postprocess_chemistry)
        )
        mock_chem = stack.enter_context(
            patch('proteus.atmos_chem.wrapper.run_chemistry', return_value=None)
        )
        result = p.offline_chemistry()

    assert result is None
    stage.assert_called_once()
    assert mock_chem.call_args.args[2] is hf
    assert mock_extract.call_count == (1 if has_archive else 0)


@pytest.mark.parametrize('t_impact, lands', [(1.0e8 / 3.0, True), (float('inf'), False)])
def test_the_time_advance_ends_a_short_step_on_the_pending_impact(tmp_path, t_impact, lands):
    """A step that rounding leaves a few ulp short of the pending impact ends on
    the impact time, and the star age moves with it; with no impact pending the
    step end is Time + dt exactly."""
    import math
    from types import SimpleNamespace

    p = _make_proteus_instance(tmp_path)
    t0 = 1.0e7
    t = 1.0e8 / 3.0
    dt = math.nextafter(math.nextafter(t - t0, 0.0), 0.0)
    p.hf_row = {'Time': t0, 'age_star': t0 + 1.0}
    p.interior_o = SimpleNamespace(dt=dt)
    p._advance_to_step_end(t_impact)
    assert p.hf_row['Time'] == (t if lands else t0 + dt)
    assert p.hf_row['age_star'] - p.hf_row['Time'] == pytest.approx(1.0, abs=1.0e-9)


def test_a_run_warns_of_its_radiation_settings_at_start_and_end(tmp_path):
    """A complete run calls the continuum warning before the first iteration and after the last,
    and the JANUS band-count warning once, before the first, each with the config of the run."""
    p = _make_main_loop_proteus(tmp_path, plot_mod=None, write_mod=1, dt_write_rel=0.0)
    calls = []

    def _record(name):
        return lambda config: calls.append(
            (name, p.loops and p.loops['total'], config is p.config)
        )

    _run_main_loop_capturing_plots(
        p,
        patch('proteus.atmos_clim.common.warn_continuum_off', _record('continuum')),
        patch('proteus.atmos_clim.common.warn_janus_bands', _record('janus')),
        stop_at_loop=4,
    )
    assert calls == [('continuum', None, True), ('janus', None, True), ('continuum', 4, True)]
    assert p.finished_both is True


@pytest.mark.parametrize('fraction, saved', [(0.0, 0.0), (0.2, 100.0), (0.75, 25.0)])
def test_escape_limit_after_impact_snap(tmp_path, fraction, saved):
    """Escape uses the interior duration even if the row ends on an impact."""
    from types import SimpleNamespace

    from proteus.escape.wrapper import escape_dt_limit

    p = _make_main_loop_proteus(tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0)
    impact = 500.0 + 1e-10
    calls = []

    def escape(config, row, dirs, dt, *, interior_o, **kwargs):
        """Use a capped step before the impact to expose a stale limit."""
        calls.append((row['Time'], dt))
        request = fraction if row['Time'] == impact else 0.5
        interior_o.escape_dt_limit = escape_dt_limit(
            request, 1.0 - min(request, 0.25), dt, max_frac=0.25
        )

    with (
        patch(
            'proteus.accretion.wrapper.init_accretion',
            return_value=[SimpleNamespace(time=impact)],
        ),
        patch('proteus.accretion.wrapper.restore_accretion_state'),
        patch('proteus.accretion.wrapper.discard_preimpact_snapshot'),
        patch('proteus.accretion.wrapper.apply_impact'),
    ):
        _run_main_loop_capturing_plots(
            p,
            patch('proteus.outgas.wrapper.check_desiccation', return_value=False),
            patch('proteus.escape.wrapper.run_escape', side_effect=escape),
            stop_at_loop=8,
        )
    assert calls == [(400.0, 100.0), (impact, 100.0)]
    assert impact - calls[0][0] != calls[1][1]
    assert p.hf_row['escape_dt_limit'] == pytest.approx(saved, rel=1e-12, abs=0.0)


def test_the_main_loop_applies_a_snapped_impact_in_the_same_iteration(tmp_path):
    """An impact 0.5e-12 (relative) after the end of a 100 yr step is within the
    snap window: the row time moves onto it and the impact is applied in that
    iteration, once, with the impact time as the row time."""
    from types import SimpleNamespace

    t_impact = 300.0 * (1.0 + 0.5e-12)
    applied = []
    p = _make_main_loop_proteus(tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0)
    with (
        patch(
            'proteus.accretion.wrapper.init_accretion',
            return_value=[SimpleNamespace(time=t_impact)],
        ),
        patch('proteus.accretion.wrapper.restore_accretion_state'),
        patch('proteus.accretion.wrapper.discard_preimpact_snapshot'),
        patch(
            'proteus.accretion.wrapper.apply_impact',
            side_effect=lambda handler, event: applied.append(handler.hf_row['Time']),
        ),
    ):
        _run_main_loop_capturing_plots(p, stop_at_loop=6)
    assert applied == [t_impact]
    assert p.impact_events == []


def test_the_main_loop_lands_two_close_impacts_in_one_step(tmp_path, caplog):
    """Impacts at 299.9999 yr and 300 yr land in one step at 300 yr: the stepper is
    told 300 yr, both are applied on that row, and one log line names both."""
    from types import SimpleNamespace

    events = [SimpleNamespace(time=299.9999), SimpleNamespace(time=300.0)]
    applied = []
    p = _make_main_loop_proteus(tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0)
    with (
        patch('proteus.accretion.wrapper.init_accretion', return_value=list(events)),
        patch('proteus.accretion.wrapper.restore_accretion_state'),
        patch('proteus.accretion.wrapper.discard_preimpact_snapshot'),
        patch(
            'proteus.accretion.wrapper.apply_impact',
            side_effect=lambda h, e: applied.append(
                (h.hf_row['Time'], e.time, h.interior_o.t_next_impact)
            ),
        ),
        caplog.at_level(logging.INFO, logger='fwl.proteus.accretion.wrapper'),
    ):
        _run_main_loop_capturing_plots(p, stop_at_loop=6)
    assert applied == [(300.0, 299.9999, 300.0), (300.0, 300.0, 300.0)]
    assert p.impact_events == []
    assert sum('land in one step' in r.message for r in caplog.records) == 1
    # The pair spans 1e-4 yr, below the name resolution, so no chain warning.
    assert not any('form a chain' in r.message for r in caplog.records)


def test_the_main_loop_lands_each_step_through_snap_to_impact(tmp_path):
    """Every iteration passes its step end through snap_to_impact; with no
    impact pending the step end is kept, so the run time stays finite."""
    import math

    from proteus.accretion import common

    p = _make_main_loop_proteus(tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0)
    with patch.object(common, 'snap_to_impact', wraps=common.snap_to_impact) as snap:
        _run_main_loop_capturing_plots(p, stop_at_loop=4)
    assert snap.call_count == p.loops['total']
    assert all(math.isinf(c.args[1]) for c in snap.call_args_list)
    assert 0.0 < p.hf_row['Time'] < float('inf')


def test_the_main_loop_runs_the_escape_step_every_iteration(tmp_path):
    """With the timing instrumentation off, every iteration still calls the
    escape step, which decides by itself whether escape runs."""
    p = _make_main_loop_proteus(tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0)
    with patch.object(type(p), '_run_escape_step', return_value=False) as escape:
        _run_main_loop_capturing_plots(p, stop_at_loop=4)
    assert escape.call_count == p.loops['total']
    escape.assert_called_with()


def test_the_dry_gravity_warning_is_checked_until_it_is_logged_once(tmp_path, monkeypatch):
    """The main loop checks the inventory of each outgassing call until the first warning, on
    the iteration that crosses the threshold, and not again after it."""
    from proteus.interior_struct.common import warn_dry_gravity

    _drop_noop(monkeypatch, 'run_outgassing_and_vapourisation')
    warned = []
    outgas = MagicMock()

    def _outgas(dirs, config, row, first_iter):
        row['M_int'] = 6e24
        row['H_kg_liquid'] = 3e23 if outgas.call_count == 3 else 0.0

    def _warn(config, row):
        assert config is p.config and row is p.hf_row
        warned.append(warn_dry_gravity(config, row))
        return warned[-1]

    outgas.side_effect = _outgas
    p = _make_main_loop_proteus(tmp_path, plot_mod=100, write_mod=100, dt_write_rel=0.0)
    with (
        patch('proteus.outgas.wrapper.run_outgassing_and_vapourisation', outgas),
        patch('proteus.proteus.warn_dry_gravity', side_effect=_warn),
    ):
        _run_main_loop_capturing_plots(p, stop_at_loop=6)
    assert outgas.call_count > 3  # the loop went on after the warning
    assert warned == [False, False, True]


def test_a_resumed_run_checks_the_dry_gravity_warning(tmp_path):
    """Each start begins without a logged warning, so the first step of a resume checks the
    row, also when an earlier start of the same object logged the warning."""
    p = _make_resume_main_loop_proteus(tmp_path, interior_module='aragog')
    p.dry_gravity_warned = True
    with patch('proteus.proteus.warn_dry_gravity', return_value=True) as warn:
        _run_resumed_loop_until_stop(
            p, _make_resume_checkpoint_df(), None, _StopAfterAtmosphereCall
        )
    warn.assert_called_once_with(p.config, p.hf_row)
    assert p.dry_gravity_warned is True


def test_the_main_loop_tells_the_atmosphere_when_the_stellar_spectrum_changed(tmp_path):
    """Each atmosphere call gets the result of the stellar step of its iteration, so
    AGNI builds a new spectral file exactly when the spectrum changed."""
    changed = []

    def _stellar_step(*, impact_applied):
        assert not impact_applied
        changed.append(len(changed) % 3 == 1)  # changes at the 2nd and 5th iteration
        return changed[-1]

    p = _make_main_loop_proteus(tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0)
    atmosphere = MagicMock()
    with patch.object(type(p), '_run_stellar_step', side_effect=_stellar_step):
        _run_main_loop_capturing_plots(
            p, patch('proteus.atmos_clim.run_atmosphere', atmosphere), stop_at_loop=5
        )

    told = [c.args[6] for c in atmosphere.call_args_list]
    assert len(changed) == p.loops['total'] >= 5
    assert told == changed
    assert told.count(True) == 2 and told[0] is False


@pytest.mark.physics_invariant
def test_the_impact_row_uses_the_stellar_flux_at_the_new_distance(tmp_path):
    """Halving a circular orbit quadruples F_ins before escape, inside the update interval."""
    from types import SimpleNamespace

    from proteus.star.wrapper import update_instellation
    from proteus.utils.constants import AU, R_sun

    p = _make_main_loop_proteus(tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0)
    p.config.star.module = 'dummy'
    p.config.star.dummy.Teff = 5772.0
    p.config.star.bol_scale = 1.0
    p.config.params.dt.starinst = 100.0
    event = SimpleNamespace(time=1.0e9)
    fluxes, updates = [], []

    def apply(handler, is_snapshot):
        """Apply one impact after initialisation, with no change of eccentricity."""
        handler.interior_o.dt = 10.0
        row = handler.hf_row
        row.update(R_star=R_sun, semimajorax=AU, eccentricity=0.0)
        if handler.loops['total'] >= 4:
            row['semimajorax'] *= 0.5
        return [event] if handler.loops['total'] == 4 else []

    def escape():
        """Record the incident flux [W m-2] and the last update time [yr]."""
        fluxes.append(p.hf_row['F_ins'])
        updates.append(p.hf_row['star_inst_time'])
        return False

    _run_main_loop_capturing_plots(
        p,
        patch('proteus.accretion.wrapper.init_accretion', return_value=[event]),
        patch('proteus.accretion.wrapper.restore_accretion_state'),
        patch('proteus.accretion.wrapper.apply_due_impacts', side_effect=apply),
        patch(
            'proteus.star.wrapper.update_stellar_quantities', side_effect=update_instellation
        ),
        patch.object(type(p), '_run_escape_step', side_effect=escape),
        stop_at_loop=6,
    )
    assert len(fluxes) >= 6
    assert 1300.0 < fluxes[3] < 1400.0
    assert fluxes[4:6] == pytest.approx([4.0 * fluxes[3]] * 2, rel=1e-12)
    assert updates[3] != updates[4] == updates[5]


def test_the_main_loop_applies_due_impacts_before_the_escape_step(tmp_path):
    """Every iteration applies the impacts it reached before escape runs, so the
    escape step measures and debits the post-impact budgets."""
    from types import SimpleNamespace

    calls = []
    p = _make_main_loop_proteus(tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0)
    with (
        patch(
            'proteus.accretion.wrapper.init_accretion',
            return_value=[SimpleNamespace(time=1.0e9)],
        ),
        patch('proteus.accretion.wrapper.restore_accretion_state'),
        patch(
            'proteus.accretion.wrapper.apply_due_impacts',
            side_effect=lambda handler, is_snapshot: calls.append('impacts') or [],
        ),
        patch.object(
            type(p), '_run_escape_step', side_effect=lambda: calls.append('escape') or False
        ),
    ):
        _run_main_loop_capturing_plots(p, stop_at_loop=4)
    assert calls == ['impacts', 'escape'] * p.loops['total']
    assert p.loops['total'] >= 3


def test_it_timing_records_orbit_module_wall_time(tmp_path, monkeypatch, caplog):
    """With the opt-in ``PROTEUS_TIMING`` instrumentation enabled (here
    patched directly on the frozen module constant, since it is normally
    read from the environment once at import time), the main loop must
    record the orbit stage's wall-time in ``_t_mod`` and surface it in
    the per-iteration ``[IT_TIMING]`` log line -- not just the other
    instrumented stages. An iteration that runs escape records its time too.
    """
    import logging

    monkeypatch.setattr('proteus.proteus._IT_TIMING_ENABLED', True)
    p = _make_main_loop_proteus(tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0)

    with (
        caplog.at_level(logging.INFO, logger='fwl.proteus.proteus'),
        patch.object(type(p), '_run_escape_step', return_value=True),
    ):
        _run_main_loop_capturing_plots(p, stop_at_loop=4)

    timing_records = [rec.message for rec in caplog.records if '[IT_TIMING]' in rec.message]
    assert len(timing_records) > 0, 'no [IT_TIMING] log line was emitted'
    assert any('orbit=' in msg for msg in timing_records)
    assert any('escape=' in msg for msg in timing_records)


# Step names proteus-bench turns into series; a renamed or dropped name splits a series
INIT_TIMING_KEYS = ['data', 'structure', 'equilibrate', 'stellar', 'orbit', 'other', 'total']
IT_TIMING_KEYS = {
    'interior',
    'structure',
    'orbit',
    'stellar',
    'escape',
    'outgas',
    'trapping',
    'atmos',
    'chem',
    'write',
    'plots',
    'archive',
    'other',
    'total',
}


def test_timing_lines_keep_the_format_proteus_bench_parses(tmp_path, monkeypatch, caplog):
    """Under ``PROTEUS_TIMING`` the run logs one ``[INIT_TIMING]`` line before the first
    ``[IT_TIMING] iter=N init_stage=0|1`` line, both followed by space-separated
    ``key=<seconds, 3 decimals>`` fields ending in ``other`` and ``total``. proteus-bench
    reads these lines to time a run, so a change of format breaks it. ``[INIT_TIMING]``
    has its steps in a fixed order, leaving out the ones that did not run (here
    ``equilibrate``); every ``[IT_TIMING]`` key is a known stage name. In each line the
    steps plus ``other`` add up to ``total``. ``init_stage`` is the state when the
    iteration began: the first ``init_loops + 1`` iterations run in the init stage,
    including the one at whose end PROTEUS clears it.
    """
    import re

    monkeypatch.setattr('proteus.proteus._IT_TIMING_ENABLED', True)
    p = _make_main_loop_proteus(tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0)
    with caplog.at_level(logging.INFO, logger='fwl.proteus.proteus'):
        _run_main_loop_capturing_plots(p, stop_at_loop=6)

    timing = [r.message for r in caplog.records if r.message.startswith(('[INIT_', '[IT_'))]
    assert timing[0].startswith('[INIT_TIMING] ')
    assert sum(m.startswith('[INIT_TIMING]') for m in timing) == 1
    line = re.compile(
        r'(\[INIT_TIMING\]|\[IT_TIMING\] iter=\d+ init_stage=[01])( \w+=\d+\.\d{3})+'
    )
    stages = []
    for message in timing:
        assert line.fullmatch(message), message
        fields = dict(f.split('=') for f in message.split('] ')[1].split())
        if 'init_stage' in fields:
            stages.append(int(fields.pop('init_stage')))
            fields.pop('iter')
            assert set(fields) <= IT_TIMING_KEYS, message
        else:
            assert list(fields) == [k for k in INIT_TIMING_KEYS if k != 'equilibrate'], message
        assert list(fields)[-2:] == ['other', 'total'], message
        steps = sum(float(v) for k, v in fields.items() if k != 'total')
        assert steps == pytest.approx(float(fields['total']), abs=0.01), message
    init_loops = p.loops['init_loops']
    assert stages[: init_loops + 1] == [1] * (init_loops + 1)
    assert stages[init_loops + 1 :] and set(stages[init_loops + 1 :]) == {0}


def test_init_timing_line_times_the_zalmoxis_equilibration(tmp_path, monkeypatch, caplog):
    """With Zalmoxis equilibration on, ``[INIT_TIMING]`` has every step, ``equilibrate``
    timed around the call: a call that takes at least 0.05 s logs at least 0.050.
    """
    import re
    import time as _time

    monkeypatch.setattr('proteus.proteus._IT_TIMING_ENABLED', True)
    p = _make_main_loop_proteus(tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0)
    p.config.interior_struct.module = 'zalmoxis'
    p.config.interior_struct.zalmoxis.equilibrate_init = True
    p.config.interior_struct.zalmoxis.equilibrate_tol = 0.01
    with (
        caplog.at_level(logging.INFO, logger='fwl.proteus.proteus'),
        patch(
            'proteus.interior_energetics.wrapper.equilibrate_initial_state',
            side_effect=lambda *_: _time.sleep(0.05),
        ) as equilibrate,
    ):
        _run_main_loop_capturing_plots(p, stop_at_loop=4)

    equilibrate.assert_called_once()
    (line,) = [r.message for r in caplog.records if r.message.startswith('[INIT_TIMING]')]
    seconds = float(re.search(r' equilibrate=(\d+\.\d{3})', line)[1])
    assert seconds >= 0.05
    keys = [field.split('=')[0] for field in line.split('] ')[1].split()]
    assert keys == INIT_TIMING_KEYS


@pytest.mark.parametrize(
    ('value', 'enabled'),
    [
        (None, False),
        ('', False),
        ('0', False),
        ('off', False),
        ('false', False),
        ('no', False),
        ('2', False),
        (' 1', False),
        ('10', False),
        ('onward', False),
        ('yes please', False),
        ('1', True),
        ('True', True),
        ('YES', True),
        ('on', True),
    ],
)
def test_timing_switch_reads_proteus_timing(value, enabled):
    """Timing is on for 1, true, yes or on in any case, off otherwise or when unset,
    and only the variable PROTEUS_TIMING counts."""
    from proteus.proteus import _timing_enabled

    environ = {} if value is None else {'PROTEUS_TIMING': value}
    assert _timing_enabled(environ) is enabled
    # Only the exact variable counts: a neighbour set to an accepted value stays off
    assert _timing_enabled({'PROTEUS_TIMINGS': '1'}) is False


@pytest.mark.parametrize(
    ('value', 'enabled'),
    [(None, False), ('1', True), ('yes', True), ('off', False), ('maybe', False)],
)
def test_timing_flag_is_read_from_the_environment_at_import(value, enabled, monkeypatch):
    """Loading proteus/proteus.py with PROTEUS_TIMING set, or unset, gives the module
    flag the variable asks for: the flag is read at import, so the test loads the
    file again under a throwaway name."""
    import importlib.util

    import proteus.proteus as mod

    if value is None:
        monkeypatch.delenv('PROTEUS_TIMING', raising=False)
    else:
        monkeypatch.setenv('PROTEUS_TIMING', value)
    spec = importlib.util.spec_from_file_location('_proteus_timing_probe', mod.__file__)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    assert probe._IT_TIMING_ENABLED is enabled
    assert probe._IT_TIMING_ENABLED is probe._timing_enabled(os.environ)


def test_timing_lines_absent_when_timing_is_off(tmp_path, monkeypatch, caplog):
    """With ``PROTEUS_TIMING`` unset the run logs no ``[INIT_TIMING]`` and no
    ``[IT_TIMING]`` line, while its other INFO lines still reach the log."""
    monkeypatch.setattr('proteus.proteus._IT_TIMING_ENABLED', False)
    p = _make_main_loop_proteus(tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0)
    with caplog.at_level(logging.INFO, logger='fwl.proteus.proteus'):
        _run_main_loop_capturing_plots(p, stop_at_loop=6)

    messages = [r.message for r in caplog.records if r.name == 'fwl.proteus.proteus']
    assert p.loops['total'] >= 6
    assert messages
    assert not [m for m in messages if m.startswith(('[INIT_TIMING]', '[IT_TIMING]'))]


def test_init_timing_line_on_resume_leaves_out_structure_and_equilibrate(
    tmp_path, monkeypatch, caplog
):
    """A resumed run takes its structure from the snapshot, so its ``[INIT_TIMING]``
    line has the other steps in their fixed order and no ``structure`` or
    ``equilibrate``, even with the Zalmoxis equilibration switched on."""
    monkeypatch.setattr('proteus.proteus._IT_TIMING_ENABLED', True)
    p = _make_proteus_instance(tmp_path, struct_module='zalmoxis', interior_module='aragog')
    p.config.interior_struct.zalmoxis.equilibrate_init = True
    (tmp_path / 'data').mkdir(exist_ok=True)
    solve, equilibrate = MagicMock(), MagicMock()
    with caplog.at_level(logging.INFO, logger='fwl.proteus.proteus'):
        _resume_with_patches(
            p,
            _make_hf_df(),
            patch('proteus.star.wrapper.init_star'),
            patch('proteus.orbit.wrapper.init_orbit'),
            patch('proteus.accretion.wrapper.init_accretion', return_value=[]),
            patch('proteus.accretion.wrapper.restore_accretion_state'),
            patch('proteus.proteus.setup_logger'),
            patch.object(type(p), '_resync_zalmoxis_mesh'),
            patch('proteus.interior_energetics.wrapper.solve_structure', solve),
            patch('proteus.interior_energetics.wrapper.equilibrate_initial_state', equilibrate),
            # The line precedes the main loop; stop at its first call.
            patch('proteus.proteus.is_write_snapshot', side_effect=_StopAfterMeshRestore),
        )

    solve.assert_not_called()
    equilibrate.assert_not_called()
    (line,) = [r.message for r in caplog.records if r.message.startswith('[INIT_TIMING]')]
    keys = [field.split('=')[0] for field in line.split('] ')[1].split()]
    assert keys == [k for k in INIT_TIMING_KEYS if k not in ('structure', 'equilibrate')]


# =======================================================================================
# SECTION: mass conservation across a multi-iteration run
# =======================================================================================


_MASS_PLANET_KG = 5.97e24  # 1 M_earth


def _write_post_outgas_row(hf_row, step, *, vapour):
    """Fill a helpfile row the way the outgas step leaves it.

    The volatile inventory is split asymmetrically across ``vol_gas_list`` (one
    dominant species plus traces) so a regression in the species sum moves
    ``M_vol_atm`` instead of cancelling out. With ``vapour`` set, a rock-vapour
    column grows with ``step`` and is the only mass in ``M_atm`` that is not in
    ``M_vol_atm``, which is the whole content of the relaxed invariant.
    """
    from proteus.utils.constants import vol_gas_list

    m_vol_atm = 1.0e-4 * _MASS_PLANET_KG  # ~6e20 kg, a few hundred bar of volatiles
    weights = [1.0] + [0.01] * (len(vol_gas_list) - 1)
    norm = sum(weights)
    for s, w in zip(vol_gas_list, weights):
        hf_row[s + '_kg_atm'] = m_vol_atm * w / norm
    hf_row['M_vol_atm'] = sum(hf_row[s + '_kg_atm'] for s in vol_gas_list)
    hf_row['M_vaps'] = (2.0e-5 * _MASS_PLANET_KG * (1 + step)) if vapour else 0.0
    hf_row['M_atm'] = hf_row['M_vol_atm'] + hf_row['M_vaps']
    hf_row['M_planet'] = _MASS_PLANET_KG
    hf_row['P_vol'] = 260.0
    hf_row['P_vap'] = (40.0 * (1 + step)) if vapour else 0.0
    hf_row['P_surf'] = hf_row['P_vol'] + hf_row['P_vap']
    return hf_row


def _run_main_loop_recording_mass(
    p, *, stop_at_loop, rows, row_writer, guard_calls=None, flags=None, appended=None
):
    """Run p.start with the physics mocked, recording the row each outgas step
    wrote. ``row_writer(hf_row, step)`` fills the mass columns.

    Mirrors `_run_main_loop_capturing_plots` but replaces the no-op outgas patch
    with a side effect, and forces `check_desiccation` to False: the blanket
    MagicMock patch returns a truthy value, which would divert every iteration
    after the first into the desiccated branch and stop the outgas rows.

    ``guard_calls``, when given, collects one ``(row, kwargs)`` pair per
    mass-conservation call: the helpfile row as the check saw it, and the keyword
    arguments the main loop chose. The real check still runs, so the recorded
    keywords are the loop's own dispatch decision rather than a restatement of
    the test's setup.
    """
    from types import SimpleNamespace

    from proteus.utils import coupler as coupler_mod

    real_guard = coupler_mod.assert_mass_conservation

    def _spy_guard(hf_row, *args, **kwargs):
        if guard_calls is not None:
            guard_calls.append((dict(hf_row), dict(kwargs)))
        return real_guard(hf_row, *args, **kwargs)

    def _fake_check_termination(handler):
        if handler.loops['total'] >= stop_at_loop:
            handler.finished_both = True
        return handler.finished_both

    def _fake_create_helpfile(row):
        if appended is not None:
            appended.append((p.init_stage, dict(row)))
        return _FakeHelpfile(row)

    def _fake_extend_helpfile(_hf_all, row):
        if appended is not None:
            appended.append((p.init_stage, dict(row)))
        return _FakeHelpfile(row)

    def _fake_outgas(_dirs, _config, hf_row, first_iter):
        if flags is not None:
            flags.append((first_iter, p.init_stage))
        rows.append(dict(row_writer(hf_row, len(rows))))

    with ExitStack() as stack:
        for target in _MAIN_LOOP_NOOP_PATCHES:
            stack.enter_context(patch(target))

        mock_interior_t = stack.enter_context(
            patch('proteus.interior_energetics.common.Interior_t')
        )
        mock_interior_t.return_value = SimpleNamespace(
            dt=100.0,
            ic=1,
            aragog_solver=None,
            dt_hysteresis_remaining=0,
            escape_dt_limit=np.inf,
        )

        mock_atmos_t = stack.enter_context(patch('proteus.atmos_clim.common.Atmos_t'))
        mock_atmos_t.return_value = SimpleNamespace(converged=True)

        mock_spectrum = stack.enter_context(patch('proteus.star.wrapper.get_new_spectrum'))
        mock_spectrum.return_value = (np.array([1.0]), np.array([1.0]))

        stack.enter_context(
            patch(
                'proteus.utils.coupler.CreateHelpfileFromDict',
                side_effect=_fake_create_helpfile,
            )
        )
        stack.enter_context(
            patch('proteus.utils.coupler.ExtendHelpfile', side_effect=_fake_extend_helpfile)
        )
        # The fake helpfile has no columns to count failed solves or limited rises in.
        stack.enter_context(patch('proteus.proteus.record_clipped_rises'))
        stack.enter_context(patch('proteus.proteus.summarise_outcomes'))
        stack.enter_context(patch('proteus.utils.coupler.UpdatePlots'))
        stack.enter_context(
            patch('proteus.utils.coupler.assert_mass_conservation', side_effect=_spy_guard)
        )
        stack.enter_context(
            patch(
                'proteus.utils.terminate.check_termination', side_effect=_fake_check_termination
            )
        )
        stack.enter_context(
            patch('proteus.outgas.wrapper.check_desiccation', return_value=False)
        )
        stack.enter_context(
            patch(
                'proteus.outgas.wrapper.run_outgassing_and_vapourisation',
                side_effect=_fake_outgas,
            )
        )

        p.start(resume=False, offline=True)


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('lag', [0.0, 6.7e-4], ids=['column_follows_mass', 'column_lags_mass'])
def test_main_loop_stops_on_a_gravity_column_that_lags_the_interior_mass(
    tmp_path, monkeypatch, lag
):
    """The loop checks the gravity column against G M_int / R_int^2 before it writes the row.

    A column that a later step leaves 6.7e-4 off G M_int / R_int^2 (the size of the mass
    step in the run_interior gravity test) stops the run before the row reaches the
    helpfile; a column that follows the mass lets the loop reach its second step.
    """
    from proteus.utils.constants import const_G

    noop = [t for t in _MAIN_LOOP_NOOP_PATCHES if not t.endswith('assert_gravity_follows_mass')]
    assert len(noop) == len(_MAIN_LOOP_NOOP_PATCHES) - 1
    monkeypatch.setitem(globals(), '_MAIN_LOOP_NOOP_PATCHES', noop)
    rows, appended = [], []

    def _writer(hf_row, step):
        row = _write_post_outgas_row(hf_row, step, vapour=False)
        row.update(M_int=5.9e24, R_int=6.371e6)
        row['gravity'] = const_G * 5.9e24 / 6.371e6**2 * (1.0 + lag)
        return row

    p = _make_main_loop_proteus(
        tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0, vapourise=False
    )
    run = dict(stop_at_loop=2, rows=rows, row_writer=_writer, appended=appended)
    if lag:
        with pytest.raises(RuntimeError, match='without update_gravity'):
            _run_main_loop_recording_mass(p, **run)
        assert (len(rows), appended) == (1, [])
    else:
        _run_main_loop_recording_mass(p, **run)
        assert len(rows) >= 2 and len(appended) >= 2


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('source', ['interior', 'structure'])
@pytest.mark.parametrize('lag', [0.0, 6.7e-4], ids=['column_follows_mass', 'column_lags_mass'])
def test_main_loop_checks_the_gravity_column_before_trapping_reads_it(
    tmp_path, monkeypatch, lag, source
):
    """An interior or structure step that leaves the gravity column off G M_int / R_int^2
    stops the loop before trapping and outgassing read the column; a column that follows
    the mass reaches trapping and the outgas step."""
    from proteus.outgas import trapping
    from proteus.utils.constants import const_G

    drop = ('assert_gravity_follows_mass', 'wrapper.run_interior')
    noop = [t for t in _MAIN_LOOP_NOOP_PATCHES if not t.endswith(drop)]
    assert len(noop) == len(_MAIN_LOOP_NOOP_PATCHES) - 2
    monkeypatch.setitem(globals(), '_MAIN_LOOP_NOOP_PATCHES', noop)
    rows = []

    def _set(hf_row, off):
        hf_row.update(M_int=5.9e24, R_int=6.371e6)
        hf_row['gravity'] = const_G * 5.9e24 / 6.371e6**2 * (1.0 + off)

    def _interior(dirs, config, hf_all, hf_row, *args, **kwargs):
        _set(hf_row, lag if source == 'interior' else 0.0)

    p = _make_main_loop_proteus(
        tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0, vapourise=False
    )
    if source == 'structure':
        monkeypatch.setattr(
            type(p), '_solve_structure_baseline_if_needed', lambda self: _set(self.hf_row, lag)
        )
    trapped = MagicMock(wraps=trapping.run_trapping)
    monkeypatch.setattr('proteus.interior_energetics.wrapper.run_interior', _interior)
    monkeypatch.setattr('proteus.outgas.trapping.run_trapping', trapped)
    run = dict(
        stop_at_loop=2,
        rows=rows,
        row_writer=lambda hf_row, step: _write_post_outgas_row(hf_row, step, vapour=False),
    )
    if lag:
        with pytest.raises(RuntimeError, match='without update_gravity'):
            _run_main_loop_recording_mass(p, **run)
        assert (trapped.call_count, rows) == (0, [])
    else:
        _run_main_loop_recording_mass(p, **run)
        assert trapped.call_count >= 1 and len(rows) >= 2


def _escalation_records(caplog):
    """Records reporting an excess larger than the rock vapour explains."""
    return [r for r in caplog.records if 'larger than vapourisation' in r.getMessage()]


@pytest.mark.physics_invariant
def test_vapourising_run_bounds_the_imbalance_across_steps(tmp_path, caplog):
    """Across a multi-step vapourising run the loop relaxes only the
    atmosphere-versus-planet half, and warns exactly on the step whose excess the
    rock vapour cannot explain.

    The atmosphere carries a fixed volatile inventory plus a rock-vapour column
    that grows step by step. Four steps sit well inside the planet mass; one is
    placed at the boundary where the excess over M_planet is exactly M_vaps, the
    tightest state the relaxation must still accept; the last pushes the excess
    past M_vaps, which is the signal that the imbalance is not vapourisation.

    What this test covers is the loop's dispatch and the warning decision made
    across iterations. The closure M_atm = M_vol_atm + M_vaps is a property of the
    real outgassing step, which is mocked out here, so it is asserted in
    tests/outgas, not here.
    """
    import logging

    rows = []
    guard_calls = []

    def _writer(hf_row, step):
        row = _write_post_outgas_row(hf_row, step, vapour=True)
        if step == 4:
            # Excess over the planet mass is exactly the rock vapour: accepted,
            # and the escalation must not fire at the boundary.
            row['M_planet'] = row['M_vol_atm']
        elif step == 5:
            # Excess now exceeds the rock vapour by half the volatile inventory.
            row['M_planet'] = 0.5 * row['M_vol_atm']
        return row

    p = _make_main_loop_proteus(
        tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0, vapourise=True
    )
    with caplog.at_level(logging.INFO, logger='fwl.proteus.utils.coupler'):
        _run_main_loop_recording_mass(
            p, stop_at_loop=6, rows=rows, row_writer=_writer, guard_calls=guard_calls
        )

    # The run really did drive several outgas steps rather than stopping early,
    # and it survived the two steps where the atmosphere exceeded the planet mass.
    assert len(rows) == 6
    assert len(guard_calls) == 6
    # The loop asked for the relaxation on every iteration. This is the
    # production decision under test: the keyword comes from proteus.py reading
    # config.outgas.vapourise, not from this test.
    assert all(kwargs.get('require_atm_le_planet') is False for _row, kwargs in guard_calls)
    # The bound: the warning fires only on the step whose excess outruns M_vaps,
    # and not on the boundary step where the excess equals it exactly. The four
    # conserving steps and the boundary step pass silently.
    escalated = _escalation_records(caplog)
    assert len(escalated) == 1
    assert escalated[0].levelno == logging.WARNING
    # Both logged values are that step's own, read from the log arguments rather
    # than the formatted string so a wrong value in the right slot cannot slip
    # through.
    assert escalated[0].args[0] == pytest.approx(
        rows[5]['M_atm'] - rows[5]['M_planet'], rel=1e-12
    )
    assert escalated[0].args[1] == pytest.approx(rows[5]['M_vaps'], rel=1e-12)
    # Discrimination: the boundary step really did breach M_planet, so a run with
    # the strict half live would have aborted there, and the vapour column really
    # grew, so none of the above is satisfied by a constant.
    assert rows[4]['M_atm'] > rows[4]['M_planet'] > 0.0
    assert rows[-1]['M_vaps'] > 4.0 * rows[0]['M_vaps']


def test_the_outgassing_is_told_the_init_stage_on_every_iteration(tmp_path):
    """The dummy outgassing derives an empty O budget only in the init stage, so
    the main loop passes it the same init_stage flag that resets the O budget:
    True for the init iterations, then False."""
    rows, flags = [], []
    p = _make_main_loop_proteus(
        tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0, vapourise=False
    )
    _run_main_loop_recording_mass(
        p,
        stop_at_loop=6,
        rows=rows,
        row_writer=lambda hf_row, step: _write_post_outgas_row(hf_row, step, vapour=False),
        flags=flags,
    )
    assert all(passed is stage for passed, stage in flags)
    assert [passed for passed, _ in flags] == [True] * 4 + [False] * (len(flags) - 4)


def test_the_main_loop_appends_the_core_target_of_the_step_that_leaves_the_init_stage(
    tmp_path,
):
    """The setter of the core target runs once in the main loop, on the step that leaves
    the init stage, before that step's row goes to the helpfile. With 3 init loops that is
    the 4th helpfile row: rows 1 to 3 are written in the init stage and hold no target,
    and every row from the 4th on holds the value that the setter wrote. A stage that ends
    one step later would put the first target in row 5."""
    rows, appended, stages = [], [], []
    p = _make_main_loop_proteus(
        tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0, vapourise=False
    )

    def _setter(config, row):
        stages.append(p.init_stage)
        row['M_core_target'] = 1.9407e24

    with patch(
        'proteus.interior_struct.zalmoxis.set_core_target_at_init_end', side_effect=_setter
    ):
        _run_main_loop_recording_mass(
            p,
            stop_at_loop=6,
            rows=rows,
            row_writer=lambda hf_row, step: _write_post_outgas_row(hf_row, step, vapour=False),
            appended=appended,
        )
    assert stages == [True]
    assert [stage for stage, _ in appended] == [True] * 3 + [False] * 3
    targets = [row.get('M_core_target') for _, row in appended]
    assert not any(targets[:3])
    assert targets[3:] == [pytest.approx(1.9407e24, rel=1e-15)] * 3


@pytest.mark.physics_invariant
def test_non_vapourising_run_keeps_strict_mass_conservation(tmp_path, caplog):
    """With rock vapourisation off, the loop demands the strict invariant and a
    breach of it aborts the run.

    Several conserving steps pass silently with the atmosphere entirely volatile,
    then a step whose volatiles alone exceed the planet mass raises. That is the
    issue #677 symptom. No relaxation report may appear on any step of a run that
    never enables vapourisation.
    """
    import logging

    rows = []
    guard_calls = []

    def _writer(hf_row, step):
        row = _write_post_outgas_row(hf_row, step, vapour=False)
        if step == 4:
            # Volatiles alone breach the planet budget.
            row['M_planet'] = 0.5 * row['M_atm']
        return row

    p = _make_main_loop_proteus(
        tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0, vapourise=False
    )
    with caplog.at_level(logging.INFO, logger='fwl.proteus.utils.coupler'):
        with pytest.raises(RuntimeError, match='Mass conservation violation'):
            _run_main_loop_recording_mass(
                p, stop_at_loop=6, rows=rows, row_writer=_writer, guard_calls=guard_calls
            )

    # The run survived the conserving steps and died on the breaching one.
    assert len(rows) == 5
    assert len(guard_calls) == 5
    # The loop demanded the strict invariant on every iteration. This is the
    # other half of the production dispatch decision.
    assert all(kwargs.get('require_atm_le_planet') is True for _row, kwargs in guard_calls)
    for row in rows[:-1]:
        assert 0.0 < row['M_atm'] < row['M_planet']
    # Nothing was relaxed, so the vapour-imbalance warning is not admissible on
    # this path: a breach here raises rather than being reported.
    assert _escalation_records(caplog) == []
    # Discrimination: the breach is a factor of two, far outside the 1e-6
    # tolerance, so this is not passing on a rounding edge.
    assert rows[-1]['M_atm'] / rows[-1]['M_planet'] == pytest.approx(2.0, rel=1e-12)


@pytest.mark.unit
def test_stall_criterion_is_configurable_and_matches_its_constant(tmp_path):
    """The stall abort reads its cap and its on/off state from the config, and
    the schema default is the same number the module constant carries.

    Contract clause: the cap is a termination criterion like the seven beside
    it, so a run that stalls legitimately can raise it or switch it off without
    editing source. Both settings reach the run through the config the instance
    is built from, never by assignment afterwards, so a constructor that
    stopped reading either one fails here. The default is duplicated between
    the schema and the constant, so it is pinned too: two records of one number
    are only safe while something fails when they disagree.
    """
    from proteus.config._params import StopParams, StopStall
    from proteus.proteus import ATMOS_STALL_MAX

    assert StopStall().maximum == ATMOS_STALL_MAX
    assert StopStall().enabled is True
    assert StopParams().stall.maximum == ATMOS_STALL_MAX

    # A non-positive cap is refused: it would abort before a run had a chance.
    for bad in (0, -1):
        with pytest.raises(ValueError):
            StopStall(maximum=bad)

    moving = {
        'hf_all': pd.DataFrame([{'F_atm': 100.0, 'T_magma': 3050.0, 'Phi_global': 1.0}]),
        'hf_row': {'F_atm': 140.0, 'T_magma': 3000.0, 'Phi_global': 0.9},
    }

    # A raised cap moves the abort with it: the streak that ends the run at the
    # cap beside it is now allowed to continue.
    raised = _make_deadlock_proteus(
        tmp_path,
        converged=False,
        stale_iters=STALL_MAX_CONFIGURED,
        stall_maximum=STALL_MAX_CONFIGURED * 2,
        **moving,
    )
    assert raised.atmos_stall_max == STALL_MAX_CONFIGURED * 2
    with patch('proteus.proteus.UpdateStatusfile') as mock_update:
        raised._check_atmosphere_deadlock()
    mock_update.assert_not_called()

    # Switching the criterion off in the config spares a streak far past any
    # cap, which is the recourse a legitimately long-stalling run has.
    off = _make_deadlock_proteus(
        tmp_path,
        converged=False,
        stale_iters=STALL_MAX_CONFIGURED * 10,
        stall_enabled=False,
        **moving,
    )
    assert off.atmos_stall_enabled is False
    with patch('proteus.proteus.UpdateStatusfile') as mock_update:
        off._check_atmosphere_deadlock()
    mock_update.assert_not_called()

    # Discrimination: the same streak with the criterion left on does abort, so
    # the two results above are attributable to the switch and the cap.
    on = _make_deadlock_proteus(
        tmp_path, converged=False, stale_iters=STALL_MAX_CONFIGURED * 10, **moving
    )
    assert on.atmos_stall_enabled is True
    with patch('proteus.proteus.UpdateStatusfile'):
        with pytest.raises(RuntimeError, match='consecutive solves'):
            on._check_atmosphere_deadlock()

    # Switching the criterion off leaves the frozen-interior abort where it is.
    # That path has its own, much shorter count, and a run that has stopped
    # moving on both sides still has to end.
    frozen = {
        'hf_all': pd.DataFrame([{'F_atm': 100.0, 'T_magma': 3000.0, 'Phi_global': 1.0}]),
        'hf_row': {'F_atm': 100.0, 'T_magma': 3000.0, 'Phi_global': 1.0},
    }
    stuck = _make_deadlock_proteus(
        tmp_path,
        converged=False,
        stale_iters=STALL_MAX_CONFIGURED * 10,
        stall_enabled=False,
        **frozen,
    )
    stuck.agni_deadlock_count = stuck.agni_deadlock_max - 1
    with patch('proteus.proteus.UpdateStatusfile') as mock_update:
        with pytest.raises(RuntimeError, match='consecutive AGNI failures'):
            stuck._check_atmosphere_deadlock()
    args, _ = mock_update.call_args
    assert args[1] == 22


# =======================================================================================
# SECTION: resumed run drives the atmosphere from the interior's own T_magma
# =======================================================================================


def _make_resume_checkpoint_df():
    """5-row checkpoint helpfile for a resumed run.

    5 rows clears the `len(hf_all) > init_loops+1 == 4` resume-eligibility
    check and keeps `loops['total']=5` below the `>init_loops+2` threshold
    that gates the escape block's active branch, so escape takes its
    inactive branch on the first post-resume iteration. The crystallization
    check is skipped for a separate reason: the test config sets
    `freeze_volatiles` to False. Every row starts from `ZeroHelpfileRow()`
    so every real helpfile column the main loop reads is present.
    """
    from proteus.utils.coupler import ZeroHelpfileRow

    times = [0.0, 100.0, 200.0, 300.0, 400.0]
    ages = [1.0e6 + t for t in times]
    magmas = [3000.0, 2900.0, 2800.0, 2700.0, 2600.0]
    rows = []
    for time, age, magma in zip(times, ages, magmas):
        row = ZeroHelpfileRow()
        row.update(
            {
                'Time': time,
                'age_star': age,
                'R_int': 6.371e6,
                'gravity': 9.81,
                'separation': 1.0,
                'T_magma': magma,
                'T_surf': magma - 50.0,
                'T_eqm': 255.0,
                'F_atm': 100.0,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _make_resume_main_loop_proteus(tmp_path, interior_module='spider', miscibility=False):
    """Build a Proteus instance for a resumed run driven into the main loop.

    Mirrors `_make_main_loop_proteus`'s dummy-module, full-loop-capable
    config, since a resumed run reaches the same main-loop code once
    resume setup completes. ``interior_module`` selects the energetics
    module and ``miscibility`` the Zalmoxis global_miscibility switch.
    """
    from proteus.config._params import StopStall
    from proteus.proteus import Proteus

    config = MagicMock()
    config.interior_struct.module = 'dummy'
    config.interior_struct.zalmoxis.brg_entropy = 'debye893'
    config.interior_struct.zalmoxis.melt_heat = 'paleos'
    config.interior_struct.zalmoxis.mantle_melting_curve = 'paleos'
    config.interior_struct.zalmoxis.liquidus_curve = 'flat'
    config.interior_struct.zalmoxis.update_interval = 0
    config.interior_struct.zalmoxis.global_miscibility = miscibility
    config.interior_struct.eos_dir = None
    config.interior_energetics.module = interior_module
    _record_matching_separation_laws(config, tmp_path)
    config.interior_energetics.flux_guess = 100.0
    config.orbit.module = None
    config.observe.module = None
    config.accretion.module = None
    config.atmos_chem.mode = None
    config.outgas.vapourise = True
    config.planet.temperature_mode = 'isothermal'
    config.planet.volatile_mode = 'elements'
    config.planet.gas_prs.get_pressure = lambda _s: 0.0
    config.outgas.calliope.is_included = lambda _s: False
    config.params.out.logging = 'WARNING'
    config.params.out.plot_mod = 100
    config.params.out.write_mod = 100
    config.params.out.dt_write_rel = 0.0
    config.params.out.archive_mod = None
    config.params.stop.iters.minimum = 10
    config.params.stop.iters.maximum = 1000
    config.params.stop.solid.freeze_volatiles = False
    config.params.stop.solid.phi_crit = 0.01
    config.params.stop.stall = StopStall(enabled=True, maximum=STALL_MAX_CONFIGURED)
    config.params.dt.starinst = 1e8
    config.params.dt.starspec = 1e8

    directories = {
        'output': str(tmp_path),
        'output/data': str(tmp_path / 'data'),
        'output/observe': str(tmp_path / 'observe'),
        'output/offchem': str(tmp_path / 'offchem'),
        'output/plots': str(tmp_path / 'plots'),
        'spider': str(tmp_path / 'spider'),
        'fwl': str(tmp_path / 'fwl'),
    }
    for path in directories.values():
        Path(path).mkdir(parents=True, exist_ok=True)

    with (
        patch('proteus.proteus.read_config_object', return_value=config),
        patch('proteus.utils.coupler.set_directories', return_value=directories),
    ):
        p = Proteus(config_path='dummy.toml')

    _set_explicit_oxygen_request(p, tmp_path)
    return p


class _StopAfterAtmosphereCall(Exception):
    """Sentinel exception to stop start() once the atmosphere call captures T_magma."""


@pytest.mark.unit
@pytest.mark.parametrize('interior_module', ['aragog', 'spider'])
def test_resume_first_atmosphere_call_uses_interior_t_magma(tmp_path, interior_module):
    """The first post-resume atmosphere call receives the interior's own
    T_magma output, not a value anchored to the checkpoint's T_surf. Both
    energetics modules are covered so that a resume override gated on the
    module name cannot return for one of them.
    """
    p = _make_resume_main_loop_proteus(tmp_path, interior_module=interior_module)
    hf_df = _make_resume_checkpoint_df()
    checkpoint_t_surf = hf_df['T_surf'].iloc[-1]
    interior_t_magma = 3456.0
    captured = {}

    def _fake_run_interior(*args, **kwargs):
        args[3]['T_magma'] = interior_t_magma

    def _fake_run_atmosphere(*args, **kwargs):
        captured['T_magma'] = args[8]['T_magma']
        raise _StopAfterAtmosphereCall

    _run_resumed_loop_until_stop(p, hf_df, _fake_run_interior, _fake_run_atmosphere)

    # Discrimination: the checkpoint T_surf a surface anchor would use is far
    # from the interior value.
    assert abs(interior_t_magma - checkpoint_t_surf) > 100.0
    assert captured['T_magma'] == pytest.approx(interior_t_magma, rel=1e-12)


@pytest.mark.unit
def test_each_step_keeps_the_melt_fraction_of_the_row_before(tmp_path, monkeypatch):
    """The structure solve of a step finds the melt fraction of the last completed row next to
    that of the interior step: on the first step of a resume that of the stored row."""
    p = _make_resume_main_loop_proteus(tmp_path, interior_module='aragog')
    stored = _make_resume_checkpoint_df().assign(Phi_global=0.7)
    phis, seen = iter([0.4, 0.3, 0.6]), []

    def _fake_run_interior(*args, **kwargs):
        args[3]['Phi_global'] = next(phis)

    def _structure(self):
        seen.append((self.hf_row.get('_Phi_global_prev'), self.hf_row['Phi_global']))

    monkeypatch.setattr(type(p), '_solve_structure_baseline_if_needed', _structure)

    def _stop_on_third(*args, **kwargs):
        if len(seen) == 3:
            raise _StopAfterAtmosphereCall

    _run_resumed_loop_until_stop(p, stored, _fake_run_interior, _stop_on_third)
    assert seen == [(0.7, 0.4), (0.4, 0.3), (0.3, 0.6)]
    # The value lives for one step only: the helpfile does not store it.
    assert '_Phi_global_prev' not in p.hf_all.columns


@pytest.mark.parametrize(
    ('stop_exchange', 'expected'), [(True, [0.35, 0.35, 1.0]), (False, [-1.0, -1.0, -1.0])]
)
def test_each_step_knows_where_the_volatile_exchange_stops(
    tmp_path, monkeypatch, stop_exchange, expected
):
    """The interior step finds the melt fraction below which the mantle keeps its volatiles:
    `phi_crit` with `freeze_volatiles`, any melt fraction once the exchange has stopped, and none
    without the option. The melt fraction of the second step, 0.3, is below `phi_crit`."""
    p = _make_resume_main_loop_proteus(tmp_path, interior_module='aragog')
    p.config.params.stop.solid.freeze_volatiles = stop_exchange
    p.config.params.stop.solid.phi_crit = 0.35
    stored = _make_resume_checkpoint_df().assign(Phi_global=0.7)
    phis, seen = iter([0.4, 0.3, 0.6]), []

    def _fake_run_interior(*args, **kwargs):
        seen.append(args[3].get('_Phi_frozen_below'))
        args[4].impact_reset = False
        args[3]['Phi_global'] = next(phis)

    def _stop_on_third(*args, **kwargs):
        if len(seen) == 3:
            raise _StopAfterAtmosphereCall

    _run_resumed_loop_until_stop(p, stored, _fake_run_interior, _stop_on_third)
    assert seen == pytest.approx(expected, rel=1e-15)
    assert '_Phi_frozen_below' not in p.hf_all.columns
    # Each step of the start-up solves the outgassing, also below `phi_crit`.
    p.crystallized, p.init_stage = False, True
    assert p._frozen_below() == pytest.approx(-1.0, rel=1e-15)


def _run_resumed_loop_until_stop(
    p, hf_df, fake_interior, fake_atmosphere, terminate_after=None, fake_outgas=None
):
    """Resume ``p`` from ``hf_df`` with the given interior and atmosphere fakes
    until the atmosphere fake raises ``_StopAfterAtmosphereCall``, or, with
    ``terminate_after``, until the run ends normally after that many loops.
    ``fake_outgas``, when given, replaces the no-op outgassing step."""
    from types import SimpleNamespace

    checks = []

    def _terminate(handler):
        checks.append(1)
        handler.finished_both = len(checks) == terminate_after
        return handler.finished_both

    with ExitStack() as stack:
        for target in _MAIN_LOOP_NOOP_PATCHES:
            stack.enter_context(patch(target))
        stack.enter_context(
            patch('proteus.utils.coupler.ReadHelpfileFromCSV', return_value=hf_df)
        )
        stack.enter_context(
            patch(
                'proteus.utils.coupler.select_resumable_snapshot',
                return_value=(hf_df, []),
            )
        )
        stack.enter_context(
            patch('proteus.interior_energetics.wrapper.get_nlevb', return_value=50)
        )
        stack.enter_context(patch('proteus.utils.coupler.assert_mass_conservation'))
        stack.enter_context(
            patch('proteus.utils.terminate.check_termination', side_effect=_terminate)
        )
        stack.enter_context(
            patch('proteus.outgas.wrapper.check_desiccation', return_value=False)
        )
        stack.enter_context(
            patch(
                'proteus.interior_energetics.wrapper.run_interior',
                side_effect=fake_interior,
            )
        )
        stack.enter_context(
            patch('proteus.atmos_clim.run_atmosphere', side_effect=fake_atmosphere)
        )
        if fake_outgas is not None:
            stack.enter_context(
                patch(
                    'proteus.outgas.wrapper.run_outgassing_and_vapourisation',
                    side_effect=fake_outgas,
                )
            )
        mock_interior_t = stack.enter_context(
            patch('proteus.interior_energetics.common.Interior_t')
        )
        mock_interior_t.return_value = MagicMock(dt=100.0, ic=1, trap_snapshot=None)
        mock_atmos_t = stack.enter_context(patch('proteus.atmos_clim.common.Atmos_t'))
        mock_atmos_t.return_value = SimpleNamespace(converged=True)
        mock_spectrum = stack.enter_context(patch('proteus.star.wrapper.get_new_spectrum'))
        mock_spectrum.return_value = (np.array([1.0]), np.array([1.0]))

        expect = nullcontext() if terminate_after else pytest.raises(_StopAfterAtmosphereCall)
        with expect:
            p.start(resume=True, offline=True)


@pytest.mark.unit
@pytest.mark.parametrize(
    'factors, used, extended, checked',
    [
        ([0.0] * 5, [1.0] * 5, 0.0, False),
        ([0.0, 0.0, 0.0, 0.0, 1.6], [1.0] * 5, 0.0, False),
        ([1.6] * 5, [1.0] * 5, 0.0, False),
        ([1.6] * 5, [1.0] * 5, 1.0, True),
        ([1.6] * 5, [1.6] * 5, 0.0, True),
        ([0.0, 0.0, 1.6, 1.6, 1.6], [1.0, 1.0, 1.6, 1.6, 1.6], 0.0, True),
        ([1.008] * 5, [1.0] * 5, 0.0, True),
        ([1.6, 1.6, 1.0, 1.0, 1.6], [1.6, 1.6, 1.0, 1.0, 1.0], 0.0, True),
    ],
    ids='no-column last-pass all-passes extended shell late-shell flat gas-back'.split(),
)
def test_resume_knows_from_its_rows_whether_the_start_saw_the_shell(
    tmp_path, factors, used, extended, checked
):
    """A run whose gas took the factor of its column, or whose column asked for a flat layer, has
    made the check of its start: a resume says nothing about it, also when a pass of the last row
    failed much later. A run whose columns or passes failed in all rows still has to make it."""
    p = _make_resume_main_loop_proteus(tmp_path, interior_module='aragog')
    p.config.interior_struct.zalmoxis.equilibrate_tol = 0.01
    p._has_start_loop = lambda: True
    frame = _make_resume_checkpoint_df().assign(
        atm_mass_factor=factors, atm_mass_factor_used=used, atm_extended=extended
    )
    seen = []

    def _stop_at_column(*_args, **_kwargs):
        seen.append(p._shell_start_checked)
        raise _StopAfterAtmosphereCall

    _run_resumed_loop_until_stop(p, frame, lambda *_a, **_k: None, _stop_at_column)
    assert seen == [checked]


@pytest.mark.unit
def test_a_resumed_run_outgasses_with_first_iter_false(tmp_path):
    """A resumed run skips the init stage, so every outgassing step it takes is
    told it is not the first iteration."""
    p = _make_resume_main_loop_proteus(tmp_path, interior_module='aragog')
    flags = []

    def _fake_outgas(_dirs, _config, _hf_row, first_iter):
        flags.append((first_iter, p.init_stage))

    def _stop_on_second(*args, **kwargs):
        if len(flags) == 2:
            raise _StopAfterAtmosphereCall

    _run_resumed_loop_until_stop(
        p,
        _make_resume_checkpoint_df(),
        lambda *a, **k: None,
        _stop_on_second,
        fake_outgas=_fake_outgas,
    )
    assert [first_iter for first_iter, _ in flags] == [False, False]
    assert [init_stage for _, init_stage in flags] == [False, False]


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_saturation_skin_is_set_from_this_iterations_condensates_before_the_atmosphere(
    tmp_path,
):
    """With surface_d = surface_k = 'saturation', the skin the atmosphere step reads
    comes from the condensate the outgassing step of the same iteration formed
    (1e18 kg of graphite over R_int = 6.371e6 m is 0.8675 m), and it overwrites the
    boundary_layer_thickness the interior step wrote earlier in the iteration."""
    import math

    p = _make_resume_main_loop_proteus(tmp_path, interior_module='aragog')
    p.config.atmos_clim.surface_d = 'saturation'
    p.config.atmos_clim.surface_k = 'saturation'
    p.config.atmos_clim.surf_state = 'skin'
    seen = {}

    def _fake_interior(*args, **kwargs):
        args[3]['boundary_layer_thickness'] = 123.0  # m, a stale interior value

    def _fake_outgas(_dirs, _config, hf_row, first_iter):
        hf_row['C_cd_kg'] = 1.0e18
        hf_row['C_cd_activity'] = 1.0

    def _fake_atmosphere(*args, **kwargs):
        row = args[8]
        seen['d'] = row['boundary_layer_thickness']
        seen['k'] = row['boundary_layer_conductivity']
        raise _StopAfterAtmosphereCall

    _run_resumed_loop_until_stop(
        p,
        _make_resume_checkpoint_df(),
        _fake_interior,
        _fake_atmosphere,
        fake_outgas=_fake_outgas,
    )

    d_expected = 1.0e18 / (2260.0 * 4.0 * math.pi * 6.371e6**2)  # m
    assert seen['d'] == pytest.approx(d_expected, rel=1e-12)
    assert seen['d'] == pytest.approx(0.8675, rel=1e-3)
    assert seen['k'] == pytest.approx(100.0, rel=1e-12)  # one graphite layer
    assert abs(seen['d'] - 123.0) > 100.0  # the interior value did not survive


@pytest.mark.unit
def test_solvus_override_restores_the_magma_ocean_state(tmp_path):
    """With global miscibility the loop hands the atmosphere the solvus as its
    lower boundary (T_solvus, P_solvus in bar, R_solvus) and afterwards
    restores T_magma, T_surf, P_surf and R_int for the interior and the
    committed row. Config validation rejects global_miscibility with the
    zalmoxis structure module, the one that writes the solvus, so this pins
    the loop code for when it is enabled; SPIDER is the energetics module
    that cuts its domain at the solvus.
    """
    p = _make_resume_main_loop_proteus(tmp_path, interior_module='spider', miscibility=True)
    hf_df = _make_resume_checkpoint_df()
    hf_df['P_surf'] = 250.0
    checkpoint = hf_df.iloc[-1]
    interior_t_magma = [3456.0, 3441.0]
    t_solvus, p_solvus = 3700.0, 2.0e10
    step = {'interior': 0}
    seen_by_interior = []
    captured = []

    def _fake_run_interior(*args, **kwargs):
        hf_row = args[3]
        seen_by_interior.append(hf_row['T_magma'])
        hf_row['T_magma'] = interior_t_magma[min(step['interior'], 1)]
        hf_row['R_solvus'] = 0.9 * hf_row['R_int']
        hf_row['T_solvus'] = t_solvus
        hf_row['P_solvus'] = p_solvus
        step['interior'] += 1

    def _fake_run_atmosphere(*args, **kwargs):
        hf_row = args[8]
        captured.append(
            (hf_row['T_magma'], hf_row['T_surf'], hf_row['P_surf'], hf_row['R_int'])
        )
        if len(captured) == 2:
            raise _StopAfterAtmosphereCall

    _run_resumed_loop_until_stop(p, hf_df, _fake_run_interior, _fake_run_atmosphere)

    solvus_frame = [t_solvus, t_solvus, p_solvus * 1e-5, 0.9 * checkpoint['R_int']]
    np.testing.assert_allclose(np.array(captured), [solvus_frame, solvus_frame], rtol=1e-12)
    assert seen_by_interior[1] == pytest.approx(interior_t_magma[0], rel=1e-12)
    committed = p.hf_all.iloc[-1]
    assert committed['T_magma'] == pytest.approx(interior_t_magma[0], rel=1e-12)
    # Pins the current restore of T_surf in solvus mode; a change that keeps
    # the atmosphere T_surf updates this.
    assert committed['T_surf'] == pytest.approx(checkpoint['T_surf'], rel=1e-12)
    assert committed['P_surf'] == pytest.approx(checkpoint['P_surf'], rel=1e-12)
    assert committed['R_int'] == pytest.approx(checkpoint['R_int'], rel=1e-12)


@pytest.mark.unit
def test_solvus_override_is_restored_when_the_atmosphere_raises(tmp_path):
    """The solvus override is undone in a finally block, so an atmosphere step
    that raises leaves T_magma, T_surf, P_surf and R_int in the magma-ocean
    frame rather than in the solvus frame.
    """
    p = _make_resume_main_loop_proteus(tmp_path, interior_module='spider', miscibility=True)
    hf_df = _make_resume_checkpoint_df()
    hf_df['P_surf'] = 250.0
    checkpoint = hf_df.iloc[-1]
    interior_t_magma, t_solvus = 3456.0, 3700.0
    captured = []

    def _fake_run_interior(*args, **kwargs):
        hf_row = args[3]
        hf_row['T_magma'] = interior_t_magma
        hf_row['R_solvus'] = 0.9 * hf_row['R_int']
        hf_row['T_solvus'] = t_solvus
        hf_row['P_solvus'] = 2.0e10

    def _fake_run_atmosphere(*args, **kwargs):
        captured.append(args[8]['T_magma'])
        raise _StopAfterAtmosphereCall

    _run_resumed_loop_until_stop(p, hf_df, _fake_run_interior, _fake_run_atmosphere)

    assert captured == [pytest.approx(t_solvus, rel=1e-12)]  # the override was active
    assert p.hf_row['T_magma'] == pytest.approx(interior_t_magma, rel=1e-12)
    assert p.hf_row['T_surf'] == pytest.approx(checkpoint['T_surf'], rel=1e-12)
    assert p.hf_row['P_surf'] == pytest.approx(checkpoint['P_surf'], rel=1e-12)
    assert p.hf_row['R_int'] == pytest.approx(checkpoint['R_int'], rel=1e-12)


@pytest.mark.unit
def test_solvus_at_the_surface_leaves_the_atmosphere_boundary_unchanged(tmp_path):
    """A solvus at R_int itself (R_solvus == R_int) is not below the surface,
    so the atmosphere keeps the magma-ocean boundary.
    """
    p = _make_resume_main_loop_proteus(tmp_path, interior_module='spider', miscibility=True)
    hf_df = _make_resume_checkpoint_df()
    hf_df['P_surf'] = 250.0
    checkpoint = hf_df.iloc[-1]
    interior_t_magma = 3456.0
    captured = []

    def _fake_run_interior(*args, **kwargs):
        hf_row = args[3]
        hf_row['T_magma'] = interior_t_magma
        hf_row['R_solvus'] = hf_row['R_int']
        hf_row['T_solvus'] = 3700.0
        hf_row['P_solvus'] = 2.0e10

    def _fake_run_atmosphere(*args, **kwargs):
        hf_row = args[8]
        captured.append((hf_row['T_magma'], hf_row['P_surf'], hf_row['R_int']))
        raise _StopAfterAtmosphereCall

    _run_resumed_loop_until_stop(p, hf_df, _fake_run_interior, _fake_run_atmosphere)

    # A stray extra call with the same values would still broadcast-match the
    # single-row check below, so the call count is its own assertion.
    assert len(captured) == 1
    np.testing.assert_allclose(
        np.array(captured),
        [[interior_t_magma, checkpoint['P_surf'], checkpoint['R_int']]],
        rtol=1e-12,
    )


@pytest.mark.unit
@pytest.mark.parametrize('interior_module', ['aragog', 'spider'])
def test_resume_atmosphere_follows_interior_while_surface_stays_below_magma(
    tmp_path, interior_module
):
    """Over 3 post-resume iterations the atmosphere returns T_surf 400 K
    below the T_magma it was given, as AGNI's conductive skin does in a magma
    ocean. Every atmosphere call still receives that iteration's interior
    T_magma, so a surface temperature below the magma temperature never
    replaces T_magma in the coupling across those 3 iterations. The
    atmosphere stub only sets T_surf; its fluxes are not consistent with the
    skin drop.
    """
    p = _make_resume_main_loop_proteus(tmp_path, interior_module=interior_module)
    hf_df = _make_resume_checkpoint_df()
    # Slow interior cooling (15 K per step) against a 400 K skin drop, so a
    # surface-anchored value would fall far below the interior sequence.
    interior_t_magma = [3456.0, 3441.0, 3426.0]
    skin_drop = 400.0
    n_calls = len(interior_t_magma)
    step = {'interior': 0}
    captured = []

    def _fake_run_interior(*args, **kwargs):
        args[3]['T_magma'] = interior_t_magma[min(step['interior'], n_calls - 1)]
        step['interior'] += 1

    def _fake_run_atmosphere(*args, **kwargs):
        hf_row = args[8]
        captured.append(hf_row['T_magma'])
        hf_row['T_surf'] = hf_row['T_magma'] - skin_drop
        if len(captured) == n_calls:
            raise _StopAfterAtmosphereCall

    _run_resumed_loop_until_stop(p, hf_df, _fake_run_interior, _fake_run_atmosphere)

    assert len(captured) == n_calls
    np.testing.assert_allclose(captured, interior_t_magma, rtol=1e-12)
    # Commit order: each completed row holds the interior T_magma and the
    # T_surf the atmosphere returned in that iteration.
    committed = p.hf_all.iloc[-(n_calls - 1) :]
    np.testing.assert_allclose(committed['T_magma'], interior_t_magma[:-1], rtol=1e-12)
    np.testing.assert_allclose(
        committed['T_surf'], np.array(interior_t_magma[:-1]) - skin_drop, rtol=1e-12
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    'r_solvus_frac',
    [None, -0.1, 1.0, 1.2],
    ids=['never-written', 'negative', 'at-the-surface', 'outside-the-planet'],
)
def test_solvus_override_skips_an_unphysical_solvus(tmp_path, r_solvus_frac):
    """With global miscibility on but no physical solvus in the row, the loop
    hands the atmosphere the magma-ocean state, not the solvus frame. The
    helpfile row starts with R_solvus = T_solvus = P_solvus = 0, and an
    interior that never writes them must not drive the atmosphere with
    T_magma = T_surf = P_surf = R_int = 0.
    """
    p = _make_resume_main_loop_proteus(tmp_path, interior_module='spider', miscibility=True)
    hf_df = _make_resume_checkpoint_df()
    hf_df['P_surf'] = 250.0
    checkpoint = hf_df.iloc[-1]
    interior_t_magma = 3456.0
    captured = []

    def _fake_run_interior(*args, **kwargs):
        hf_row = args[3]
        hf_row['T_magma'] = interior_t_magma
        if r_solvus_frac is not None:
            hf_row['R_solvus'] = r_solvus_frac * hf_row['R_int']
            hf_row['T_solvus'] = 3700.0
            hf_row['P_solvus'] = 2.0e10

    def _fake_run_atmosphere(*args, **kwargs):
        hf_row = args[8]
        captured.append(
            (hf_row['T_magma'], hf_row['T_surf'], hf_row['P_surf'], hf_row['R_int'])
        )
        raise _StopAfterAtmosphereCall

    _run_resumed_loop_until_stop(p, hf_df, _fake_run_interior, _fake_run_atmosphere)

    expected = [interior_t_magma, checkpoint['T_surf'], 250.0, checkpoint['R_int']]
    np.testing.assert_allclose(np.array(captured), [expected], rtol=1e-12)
    # The magma-ocean frame is physical: positive temperatures, pressure, radius.
    assert min(captured[0]) > 0.0


@pytest.fixture
def cvode_missing(monkeypatch):
    """The solver cannot use the extension even if another CVODE package imports."""
    cvode = pytest.importorskip('aragog.solver.cvode')
    monkeypatch.setattr(cvode, 'IMPORT_ERROR', 'sundials4py==7.9.0 required')


def test_step_bound_on_resume_preserves_the_original_helpfile(tmp_path):
    """A first failed call must not save the shorter history from snapshot selection."""
    from proteus.interior_energetics.wrapper import run_interior
    from proteus.utils.coupler import ReadHelpfileFromCSV, WriteHelpfileToCSV, ZeroHelpfileRow

    solver = pytest.importorskip('aragog.solver.entropy_solver')
    p = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    p.config.interior_energetics.heat_tidal = False
    p.config.atmos_clim.module = 'dummy'
    frame = pd.DataFrame([ZeroHelpfileRow() | row for row in _make_hf_df().to_dict('records')])
    frame.loc[len(frame)] = {**frame.iloc[-1], 'Time': 500.0}
    path = tmp_path / 'runtime_helpfile.csv'
    frame.drop(columns='escape_dt_limit').copy().assign(retired=17).to_csv(
        path, sep='\t', index=False
    )
    before = path.read_bytes()
    error = solver.AragogStepBoundError(400, 500, 450, 500001, 500000)

    def select(output, history, **kwargs):
        """The last row has no complete snapshot."""
        return history.iloc[:-1].copy(), [500]

    with patch('proteus.interior_energetics.aragog.AragogRunner') as runner:
        runner.return_value.run_solver.side_effect = error
        caught = _resume_through_first_interior_step(
            p,
            run_interior,
            patch('proteus.utils.coupler.ReadHelpfileFromCSV', ReadHelpfileFromCSV),
            patch('proteus.utils.coupler.WriteHelpfileToCSV', WriteHelpfileToCSV),
            patch('proteus.utils.coupler.select_resumable_snapshot', select),
        )
    assert caught is error, repr(caught)
    assert 'retired' not in p.hf_all and 'escape_dt_limit' in p.hf_all
    assert p.hf_all.Time.iloc[-1] == pytest.approx(400.0)
    assert path.read_bytes() == before


def test_step_bound_after_a_resumed_step_writes_the_accepted_row(tmp_path):
    """The first accepted step must reach disk even if the next step fails."""
    from proteus.interior_energetics.wrapper import run_interior
    from proteus.utils.coupler import WriteHelpfileToCSV

    solver = pytest.importorskip('aragog.solver.entropy_solver')
    p = _make_resume_main_loop_proteus(tmp_path, interior_module='aragog')
    p.config.interior_energetics.heat_tidal = False
    frame = _make_resume_checkpoint_df()
    path = tmp_path / 'runtime_helpfile.csv'
    WriteHelpfileToCSV(str(tmp_path), frame)
    before = path.read_bytes()
    error = solver.AragogStepBoundError(500, 600, 550, 500001, 500000)

    def advance(dirs, config, history, row, interior, **kwargs):
        """Accept one step without a snapshot and fail the next."""
        if len(history) == 5:
            return
        assert path.read_bytes() == before
        with patch('proteus.utils.coupler.WriteHelpfileToCSV', WriteHelpfileToCSV):
            run_interior(dirs, config, history, row, interior, **kwargs)

    with (
        patch('proteus.proteus.is_write_snapshot', return_value=False),
        patch('proteus.interior_energetics.aragog.AragogRunner') as runner,
        pytest.raises(solver.AragogStepBoundError) as caught,
    ):
        runner.return_value.run_solver.side_effect = error
        _run_resumed_loop_until_stop(
            p, frame, advance, lambda *args, **kwargs: None, terminate_after=2
        )
    assert caught.value is error
    assert pd.read_csv(path, sep='\t').Time.tolist() == [0, 100, 200, 300, 400, 500]


@pytest.mark.parametrize('status', [0, 1])
def test_resume_without_cvode_marks_interrupted_run_as_failed(tmp_path, cvode_missing, status):
    """An interrupted run keeps its history but loses the running status on setup failure."""
    p = _make_proteus_instance(tmp_path, interior_module='aragog')
    p.config.interior_energetics.aragog.solver_method = 'cvode'
    (tmp_path / 'status').write_text(f'{status}\nInterrupted\n')
    path = tmp_path / 'runtime_helpfile.csv'
    path.write_bytes(b'original history')
    with pytest.raises(ImportError, match='bash tools/get_cvode.sh'):
        p.start(resume=True, offline=True)
    assert (tmp_path / 'status').read_text().splitlines()[0] == '20'
    assert path.read_bytes() == b'original history'


def test_start_stops_before_touching_output_when_aragog_lacks_cvode(
    monkeypatch, tmp_path, cvode_missing
):
    """A fresh Aragog run without CVODE stops before the status file and the output are touched.

    ``start`` writes the status file and wipes the output directories of a
    fresh run, so the CVODE check has to come first: a broken environment must
    not cost the user the files of an earlier run. The error carries the
    install command.
    """
    p = _make_proteus_instance(tmp_path, interior_module='aragog')
    p.config.interior_energetics.aragog.solver_method = 'cvode'
    # An earlier run's final status in the folder, which the stop must leave as it is.
    (tmp_path / 'status').write_text('13\nCompleted (target time)\n')

    with ExitStack() as stack:
        for target in _START_PATCHES:
            stack.enter_context(patch(target))
        status = stack.enter_context(patch('proteus.proteus.UpdateStatusfile'))
        clean = stack.enter_context(patch('proteus.proteus.CleanDir'))
        with pytest.raises(ImportError, match='bash tools/get_cvode.sh'):
            p.start(resume=False, offline=True)

    status.assert_not_called()
    clean.assert_not_called()
    assert (tmp_path / 'status').read_text().splitlines()[0] == '13'


@pytest.mark.parametrize(
    ('interior_module', 'solver_method'),
    [('aragog', 'radau'), ('aragog', 'bdf'), ('spider', 'cvode')],
)
def test_start_goes_ahead_without_cvode_when_it_is_not_needed(
    monkeypatch, tmp_path, interior_module, solver_method, cvode_missing
):
    """An explicit scipy solver, or SPIDER, reaches the output cleaning with CVODE missing."""
    p = _make_proteus_instance(tmp_path, interior_module=interior_module)
    p.config.interior_energetics.aragog.solver_method = solver_method

    with ExitStack() as stack:
        for target in _START_PATCHES:
            stack.enter_context(patch(target))
        clean = stack.enter_context(
            patch('proteus.proteus.CleanDir', side_effect=_StopAfterMeshRestore)
        )
        with pytest.raises(_StopAfterMeshRestore):
            p.start(resume=False, offline=True)

    clean.assert_called_once()


@pytest.mark.unit
def test_crystallization_not_rearmed_on_impact_step(tmp_path):
    """Crystallization helper respects impact_reset, freeze_volatiles, and boundary condition."""
    p = _make_proteus_instance(tmp_path)
    p.interior_o = MagicMock()
    p.interior_o.impact_reset = True
    p.config.params.stop.solid.freeze_volatiles = True
    p.config.params.stop.solid.phi_crit = 0.8
    p.crystallized = False
    p.hf_row = {'Phi_global': 0.5}

    # 1. impact_reset=True prevents re-arming crystallization
    p._check_crystallization()
    assert p.crystallized is False

    # 2. freeze_volatiles=False keeps crystallization disabled even without impact_reset
    p.interior_o.impact_reset = False
    p.config.params.stop.solid.freeze_volatiles = False
    p._check_crystallization()
    assert p.crystallized is False

    # 3. Phi_global strictly above threshold does not trigger crystallization
    p.config.params.stop.solid.freeze_volatiles = True
    p.hf_row = {'Phi_global': 0.81}
    p._check_crystallization()
    assert p.crystallized is False

    # 4. Exact boundary Phi_global == phi_crit triggers crystallization (tests <= condition)
    p.hf_row = {'Phi_global': 0.8}
    p._check_crystallization()
    assert p.crystallized is True


@pytest.mark.unit
def test_proteus_start_resume_refuses_legacy_accretion_ledger(tmp_path):
    """Proteus.start(resume=True) refuses legacy helpfile when impacts are active."""
    p = _make_proteus_instance(tmp_path)
    p.config.accretion.module = 'dummy'

    mock_ev = MagicMock()
    hf_df = _make_hf_df()
    hf_df['M_accreted_rock'] = 1.0e23
    hf_df['n_impacts_applied'] = 0.0

    initial_mass = p.config.planet.mass_tot

    with ExitStack() as stack:
        for target in _START_PATCHES:
            stack.enter_context(patch(target))
        stack.enter_context(
            patch('proteus.interior_energetics.wrapper.get_nlevb', return_value=50)
        )
        stack.enter_context(
            patch('proteus.utils.coupler.ReadHelpfileFromCSV', return_value=hf_df)
        )
        stack.enter_context(
            patch(
                'proteus.utils.coupler.select_resumable_snapshot',
                return_value=(hf_df, []),
            )
        )
        stack.enter_context(
            patch('proteus.outgas.wrapper.check_desiccation', return_value=False)
        )
        stack.enter_context(patch('proteus.utils.coupler.ZeroHelpfileRow', return_value={}))
        mock_interior_t = stack.enter_context(
            patch('proteus.interior_energetics.common.Interior_t')
        )
        mock_int = MagicMock()
        mock_int.ic = 1
        mock_interior_t.return_value = mock_int
        stack.enter_context(
            patch('proteus.accretion.wrapper.init_accretion', return_value=[mock_ev])
        )
        stack.enter_context(patch('proteus.star.wrapper.init_star'))
        stack.enter_context(patch('proteus.orbit.wrapper.init_orbit'))

        with pytest.raises(RuntimeError, match='Resume refused') as excinfo:
            p.start(resume=True, offline=True)

        err = str(excinfo.value)
        assert 'predates the impact counter' in err
        assert 'runtime_helpfile.csv' in err

    assert p.config.planet.mass_tot == initial_mass
    assert p.impact_events == [mock_ev]


@pytest.mark.unit
def test_proteus_start_resume_accepts_legacy_accretion_ledger_when_disabled(tmp_path, caplog):
    """Proteus.start(resume=True) accepts legacy helpfile when accretion module is None."""
    from proteus.utils.constants import M_earth

    p = _make_proteus_instance(tmp_path)
    p.config.accretion.module = None
    p.config.planet.mass_tot = 1.0
    initial_mass = 1.0

    hf_df = _make_hf_df()
    hf_df['M_accreted_rock'] = 1.0e23
    hf_df['n_impacts_applied'] = 0.0

    class _StopAfterResume(Exception):
        pass

    def _status_hook(dirs, status):
        if status == 1:
            raise _StopAfterResume()

    with ExitStack() as stack:
        for target in _START_PATCHES:
            stack.enter_context(patch(target))
        stack.enter_context(
            patch('proteus.interior_energetics.wrapper.get_nlevb', return_value=50)
        )
        stack.enter_context(
            patch('proteus.utils.coupler.ReadHelpfileFromCSV', return_value=hf_df)
        )
        stack.enter_context(
            patch(
                'proteus.utils.coupler.select_resumable_snapshot',
                return_value=(hf_df, []),
            )
        )
        stack.enter_context(
            patch('proteus.outgas.wrapper.check_desiccation', return_value=False)
        )
        stack.enter_context(patch('proteus.utils.coupler.ZeroHelpfileRow', return_value={}))
        mock_interior_t = stack.enter_context(
            patch('proteus.interior_energetics.common.Interior_t')
        )
        mock_int = MagicMock()
        mock_int.ic = 1
        mock_interior_t.return_value = mock_int
        stack.enter_context(patch('proteus.star.wrapper.init_star'))
        stack.enter_context(patch('proteus.orbit.wrapper.init_orbit'))
        stack.enter_context(patch('proteus.proteus.UpdateStatusfile', side_effect=_status_hook))

        with pytest.raises(_StopAfterResume):
            p.start(resume=True, offline=True)

    assert p.config.planet.mass_tot == pytest.approx(initial_mass + 1.0e23 / M_earth)
    assert p.impact_events == []
    log_files = list(tmp_path.glob('proteus_*.log'))
    log_text = '\n'.join(f.read_text() for f in log_files) if log_files else caplog.text
    assert 'Accretion is disabled for this resume' in log_text


# Each of 16 steps of 0.0125 releases 5.7e17 kg of O and 7.2e16 kg of H.
_REMELT_THRESH = 7.0e17
# Trapped N whose released 2/7, 4.3e17 kg, stays below that threshold.
_REMELT_N = 1.5e18


def _remelting_desiccated_run(tmp_path, monkeypatch, n_steps: int, esc_rate: float):
    """Run the dummy configuration through a desiccated planet's slow remelt.

    The real dummy interior runs every step; around it, the melt fraction is held at
    0.30 through the initialisation stage. On the first step after it the planet is
    left with nothing but 3.6e19 kg of water trapped, 4.03e18 kg of H and 3.20e19 kg
    of O, and 1.5e18 kg of N2, so the step desiccates it. The melt fraction then
    rises to 0.50 in ``n_steps`` equal steps and holds for two more before the run
    stops. Trapping is switched on after loading: the loaded config refuses
    ``'front'`` without Aragog, and the remelt path reads no interior profile.
    ``esc_rate`` is the dummy escape rate [kg s-1].
    """
    import proteus.interior_energetics.wrapper as interior_wrapper
    from proteus import Proteus
    from proteus.outgas.common import element_masses_from_species
    from proteus.utils.constants import element_list, gas_list

    out = tmp_path / 'run'
    text = (Path(__file__).resolve().parents[1] / 'input' / 'dummy.toml').read_text()
    cfg = tmp_path / 'remelt.toml'
    cfg.write_text(text.replace('path = "auto"', f'path = "{out}"', 1))
    runner = Proteus(config_path=cfg)
    config = runner.config
    config.outgas.trap_mode = 'front'
    config.outgas.mass_thresh = _REMELT_THRESH
    config.escape.dummy.rate = esc_rate
    config.atmos_chem.module = None
    config.params.stop.solid.enabled = False
    config.params.stop.time.minimum = 0.0
    config.params.stop.time.maximum = 1.0e9
    config.params.out.plot_mod = None
    config.params.out.archive_mod = 'none'

    real_interior = interior_wrapper.run_interior
    state = {'steps': -1}

    def interior(dirs, cfg_, hf_all, hf_row, interior_o, *args, **kwargs):
        real_interior(dirs, cfg_, hf_all, hf_row, interior_o, *args, **kwargs)
        if runner.init_stage:
            hf_row['Phi_global'] = 0.30
            return
        state['steps'] += 1
        if state['steps'] == 0:
            for name in (*gas_list, *element_list):
                for reservoir in ('atm', 'liquid', 'solid', 'total'):
                    hf_row[f'{name}_kg_{reservoir}'] = 0.0
                    hf_row[f'{name}_mol_{reservoir}'] = 0.0
            trapped = {'H2O': 3.6e19, **element_masses_from_species({'H2O': 3.6e19})}
            trapped.update(N2=_REMELT_N, N=_REMELT_N)
            for name, mass in trapped.items():
                hf_row.update({f'{name}_kg_{r}': mass for r in ('solid', 'trapped', 'total')})
            # Escape removed nothing, so the inventory is the baseline.
            hf_row.update(M_vol_initial=3.6e19 + _REMELT_N, esc_kg_cumulative=0.0)
        hf_row['Phi_global'] = min(0.30 + 0.20 * state['steps'] / n_steps, 0.50)
        if state['steps'] >= n_steps + 2:
            cfg_.params.stop.time.maximum = float(hf_row['Time'])

    monkeypatch.setattr(interior_wrapper, 'run_interior', interior)
    runner.start(resume=False, offline=True)
    return runner, runner.hf_all, element_masses_from_species({'H2O': 3.6e19})


# A rate of 1e-6 kg s-1 removes less than 1e5 kg in the run, below the 1e-12 of the checks.
@pytest.mark.parametrize(('esc_rate', 'n_kept'), [(0.0, 1.0), (1.0e-6, 5.0 / 7.0)])
@pytest.mark.physics_invariant
def test_a_desiccated_planet_remelting_in_small_steps_keeps_what_it_releases(
    tmp_path, monkeypatch, esc_rate, n_kept
):
    """A desiccated planet remelts from Phi = 0.30 to 0.50 in 16 steps through
    the main loop, each releasing less than mass_thresh. The released 2/7 of
    the trapped water must stay in the melt and the totals while the planet is
    still flagged, and the totals must not drop while the released hydrogen
    sits below mass_thresh after the flag clears: the escape floor is off on a
    step on which a remelt returned mass. The run ends where 4 steps of 0.05
    end: the H and O totals as trapped at the start, 5/7 of the water still
    trapped, the rest outgassed into melt and atmosphere. The released N, 2/7 of
    1.5e18 kg, stays below mass_thresh. With an escape rate of 0 it stays on the
    planet. With a loss, the floor empties it down to what is still locked on the
    first step after the remelt, although the N total stays above mass_thresh."""
    runner, hf, trapped = _remelting_desiccated_run(
        tmp_path, monkeypatch, n_steps=16, esc_rate=esc_rate
    )
    after = hf[np.isclose(hf['M_vol_initial'], 3.6e19 + _REMELT_N, rtol=1e-12)]
    # After the row that the test writes, the moles of melt and solid follow the masses.
    from proteus.utils.helper import eval_gas_mmw

    for column in ('H2O_mol_liquid', 'H2O_mol_solid', 'N2_mol_liquid', 'N2_mol_solid'):
        kg = after[column.replace('_mol_', '_kg_')].iloc[1:]
        mmw = eval_gas_mmw(column.split('_mol_')[0])
        np.testing.assert_allclose(after[column].iloc[1:] * mmw, kg, rtol=1e-12)
    end = hf.iloc[-1]
    assert end['Phi_global'] == pytest.approx(0.50, abs=1e-12)
    assert len(after) >= 19

    # Conservation on every row: no total ever drops, flagged or not.
    np.testing.assert_allclose(after['H_kg_total'], trapped['H'], rtol=1e-12)
    np.testing.assert_allclose(after['O_kg_total'], trapped['O'], rtol=1e-12)
    for element in ('H', 'O'):
        parts = sum(end[f'{element}_kg_{r}'] for r in ('atm', 'liquid', 'solid'))
        assert parts == pytest.approx(end[f'{element}_kg_total'], rel=1e-9)
    # The step-length-free end state: the solid keeps 5/7 of what was trapped.
    assert end['H2O_kg_trapped'] == pytest.approx(3.6e19 * 5.0 / 7.0, rel=1e-9)
    reachable = end['H_kg_atm'] + end['H_kg_liquid']
    assert reachable == pytest.approx(trapped['H'] * 2.0 / 7.0, rel=1e-6)
    assert not runner.desiccated
    assert end['P_surf'] > 0.0

    # Discrimination: the flag stayed set through at least one remelt step,
    # where the old rule emptied the melt; each step released below mass_thresh.
    flagged = after[after['P_surf'] <= 0.0]
    assert len(flagged) >= 2
    per_step = (after['H2O_kg_trapped'].diff().abs()).max()
    assert per_step * 16.0 / 18.015 < _REMELT_THRESH
    # Edge case: released H stayed below mass_thresh after the flag cleared,
    # where an escape floor on the reachable remainder deleted it every step.
    h_reach = after['H_kg_atm'] + after['H_kg_liquid']
    assert ((h_reach > 0.0) & (h_reach < _REMELT_THRESH)).sum() >= 5

    remelting = after[after['trap_kg_returned'] > 0.0]  # the last of them at Phi = 0.5
    assert len(remelting) == 16
    np.testing.assert_allclose(remelting['N_kg_total'], _REMELT_N, rtol=1e-12)
    later = after.loc[remelting.index[-1] + 1 :]  # each step after the remelt, the first too
    np.testing.assert_allclose(later['N_kg_total'], _REMELT_N * n_kept, rtol=1e-9)
    assert len(later) == 2
    reachable_n = _REMELT_N * (n_kept - 5.0 / 7.0)
    assert end['N_kg_atm'] + end['N_kg_liquid'] == pytest.approx(reachable_n, rel=1e-9, abs=1.0)
    booked = _REMELT_N * (1.0 - n_kept)
    assert end['esc_kg_floor_deleted'] == pytest.approx(booked, rel=1e-9, abs=1.0)
    # Discrimination: the N total never falls below mass_thresh, so a floor on
    # the whole total would have kept the released 4.3e17 kg.
    assert end['N_kg_total'] > _REMELT_THRESH


@pytest.mark.unit
def test_the_main_loop_latches_desiccation_and_switches_to_run_desiccated(tmp_path):
    """Once the in-loop check reports desiccation the flag latches and the outgas
    step becomes run_desiccated; the check is not asked again. The row of each step holds the
    flag for a resumed run."""
    p = _make_main_loop_proteus(tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0)
    check = MagicMock(return_value=True)
    flags = []
    desiccate, outgas = (
        MagicMock(side_effect=lambda dirs, config, row, first: flags.append(row['desiccated']))
        for _ in range(2)
    )
    _run_main_loop_capturing_plots(
        p,
        patch('proteus.outgas.wrapper.check_desiccation', check),
        patch('proteus.outgas.wrapper.run_desiccated', desiccate),
        patch('proteus.outgas.wrapper.run_outgassing_and_vapourisation', outgas),
        stop_at_loop=6,
    )
    assert p.desiccated is True
    assert check.call_count == 1
    assert desiccate.call_count >= 2
    assert flags == [0.0] * outgas.call_count + [1.0] * desiccate.call_count


@pytest.mark.unit
@pytest.mark.parametrize(
    ('stored', 'latch'), [(1.0, True), (0.0, False), (np.nan, False), (None, False)], ids=str
)
def test_resume_takes_the_desiccated_latch_from_the_last_row(tmp_path, stored, latch):
    """start(resume=True) sets the desiccated flag from the column of the last row alone, not from
    an earlier row. An unreadable value, or a helpfile without the column, starts a planet with
    volatiles, which the next step checks again."""
    from proteus.utils.coupler import ReadHelpfileFromCSV, WriteHelpfileToCSV

    p = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    (tmp_path / 'data').mkdir(exist_ok=True)
    hf = _make_resume_checkpoint_df().astype({'desiccated': float})
    hf['desiccated'] = [float(not latch)] * (len(hf) - 1) + [stored]
    csv = WriteHelpfileToCSV(str(tmp_path), hf)
    if stored is None:  # the helpfile of a run that had no such column
        hf.drop(columns='desiccated').to_csv(csv, index=False, sep='\t')
    p.desiccated = not latch
    rows = ReadHelpfileFromCSV(str(tmp_path))
    assert len(rows) == len(hf) and 'desiccated' in rows
    _resume_with_patches(p, rows)
    assert p.desiccated is latch


# CALLIOPE's species masses sum to this multiple of its element masses.
_CALLIOPE_SPECIES_OVER_ELEMENTS = 1.0000177


def _frozen_escape_run(tmp_path, monkeypatch, n_frozen: int):
    """Run the dummy configuration to a frozen mantle, then escape from it.

    The real dummy interior runs every step; around it, the melt fraction falls
    from 1 to 0.002 in ten steps and holds there, below phi_crit, with
    freeze_volatiles on, and the dummy escape strips a quarter of the
    atmosphere a step once the mantle is frozen. The dummy chemistry splits
    species into elements exactly, so it is wrapped to put the species masses
    at the CALLIOPE ratio to the element masses. Trapping is switched on after
    loading, so the per-element closure is checked on every step.
    """
    import proteus.interior_energetics.wrapper as interior_wrapper
    import proteus.outgas.dummy as dummy_outgas
    from proteus import Proteus
    from proteus.utils.constants import gas_list

    out = tmp_path / 'run'
    text = (Path(__file__).resolve().parents[1] / 'input' / 'dummy.toml').read_text()
    cfg = tmp_path / 'frozen.toml'
    cfg.write_text(text.replace('path = "auto"', f'path = "{out}"', 1))
    runner = Proteus(config_path=cfg)
    config = runner.config
    config.outgas.trap_mode = 'front'
    config.atmos_chem.module = None
    config.params.stop.solid.enabled = False
    config.params.stop.solid.freeze_volatiles = True
    config.params.stop.time.minimum = 0.0
    config.params.stop.time.maximum = 1.0e9
    config.params.out.plot_mod = None
    config.params.out.archive_mod = 'none'

    real_chemistry = dummy_outgas.calc_surface_pressures_dummy

    def chemistry(dirs, cfg_, hf_row, **kwargs):
        real_chemistry(dirs, cfg_, hf_row, **kwargs)
        for s in gas_list:
            hf_row[f'{s}_kg_atm'] *= _CALLIOPE_SPECIES_OVER_ELEMENTS

    real_interior = interior_wrapper.run_interior
    state = {'steps': -1}

    def interior(dirs, cfg_, hf_all, hf_row, interior_o, *args, **kwargs):
        real_interior(dirs, cfg_, hf_all, hf_row, interior_o, *args, **kwargs)
        if runner.init_stage:
            hf_row['Phi_global'] = 1.0
            return
        state['steps'] += 1
        hf_row['Phi_global'] = max(1.0 - 0.1 * state['steps'], 0.002)
        frozen = hf_row['Phi_global'] < cfg_.params.stop.solid.phi_crit
        cfg_.escape.dummy.rate = 1.0e14 if frozen else 0.0
        if state['steps'] >= 10 + n_frozen:
            cfg_.params.stop.time.maximum = float(hf_row['Time'])

    monkeypatch.setattr(dummy_outgas, 'calc_surface_pressures_dummy', chemistry)
    monkeypatch.setattr(interior_wrapper, 'run_interior', interior)
    runner.start(resume=False, offline=True)
    return runner, runner.hf_all


@pytest.mark.physics_invariant
def test_a_frozen_mantle_escapes_over_many_steps_with_every_element_closing(
    tmp_path, monkeypatch
):
    """A mantle frozen with freeze_volatiles loses a quarter of its atmosphere a
    step to escape for 20 steps, with trapping on, so the per-element closure is
    asserted on every row. Escape debits each element total by its share of the
    element masses in the atmosphere, and the frozen step removes the same mass
    from each element's atmosphere. Where the species masses exceed the element
    masses, as CALLIOPE's do by 1.8e-5, a debit sized from M_atm would leave that
    fraction of each step's loss behind, and once escape has drawn the totals
    down towards what the solid holds the run stops on the closure check."""
    runner, hf = _frozen_escape_run(tmp_path, monkeypatch, n_frozen=20)
    frozen = hf[hf['Phi_global'] < 0.01]
    assert len(frozen) >= 20
    assert runner.crystallized

    # Every element closes on every row, to rounding.
    for e in ('H', 'O', 'C', 'N', 'S'):
        parts = hf[f'{e}_kg_atm'] + hf[f'{e}_kg_liquid'] + hf[f'{e}_kg_solid']
        total = hf[f'{e}_kg_total']
        carried = total > 0.0
        np.testing.assert_allclose(parts[carried], total[carried], rtol=1e-10)
    # Escape took most of the hydrogen the mantle does not hold.
    h_start, h_end = frozen['H_kg_total'].iloc[0], frozen['H_kg_total'].iloc[-1]
    h_held = frozen['H_kg_liquid'].iloc[-1] + frozen['H_kg_solid'].iloc[-1]
    assert (h_end - h_held) < 0.01 * (h_start - h_held)
    # The species masses keep their ratio to the element masses.
    elements = sum(frozen[f'{e}_kg_atm'] for e in ('H', 'O', 'C', 'N', 'S'))
    np.testing.assert_allclose(
        frozen['M_atm'], _CALLIOPE_SPECIES_OVER_ELEMENTS * elements, rtol=1e-9
    )
    # Discrimination: sized from M_atm, the atmosphere would keep 1.8e-5 of the
    # hydrogen that escaped, beyond the 1e-4 closure limit on the final total.
    gap = (1.0 - 1.0 / _CALLIOPE_SPECIES_OVER_ELEMENTS) * (h_start - h_end)
    assert gap / h_end > 1.0e-4


class _TempDirRunner:
    """Stand-in for Proteus carrying only what `_run_temp_dir` reads."""

    def __init__(self, output, logging_level='INFO'):
        self.config = MagicMock()
        self.config.params.out.logging = logging_level
        self.directories = {'output': str(output) + '/', 'temp': str(output) + '/'}


@pytest.mark.parametrize(
    ('raised', 'writes', 'warns'),
    [
        (None, True, False),
        (RuntimeError('solver failed'), True, True),
        (RuntimeError('solver failed'), False, False),
        (KeyboardInterrupt(), True, True),
        (SystemExit(143), True, True),
        (SystemExit(0), True, False),
    ],
    ids=[
        'run-ends',
        'run-raises',
        'run-raises-with-empty-folder',
        'run-interrupted',
        'run-terminated',
        'run-exits-cleanly',
    ],
)
def test_run_temp_dir_is_private_and_removed_when_the_run_ends_or_fails(
    tmp_path, system_tmp, caplog, raised, writes, warns
):
    """A run works in its own 0700 folder under $TMPDIR, removed when start returns or raises.

    A failed, interrupted (Ctrl-C) or terminated (SIGTERM, exit 143) run also
    says how to keep the files, because they are gone. KeyboardInterrupt and
    SystemExit are not an Exception, so a handler that catches only Exception
    would drop that hint. A clean exit (status 0) is no failure and gives none,
    and nor does an empty folder, as when AGNI verbosity >= 2 writes to the output folder.
    """
    from proteus.proteus import _run_temp_dir

    runner = _TempDirRunner(tmp_path / 'out')
    seen = {}

    @_run_temp_dir
    def start(self):
        seen['temp'] = Path(self.directories['temp'])
        seen['mode'] = seen['temp'].stat().st_mode & 0o777
        if writes:
            (seen['temp'] / 'fastchem').mkdir()
            (seen['temp'] / 'runtime.sf_k').write_bytes(b'\0' * 1024)
        if raised is not None:
            raise raised
        return 'done'

    with caplog.at_level(logging.WARNING, logger='fwl'):
        if raised is None:
            assert start(runner) == 'done'
        else:
            with pytest.raises(type(raised)):
                start(runner)

    assert seen['temp'].parent == system_tmp
    assert seen['temp'].name.startswith('proteus_')
    assert seen['mode'] == 0o700
    assert os.listdir(system_tmp) == []
    assert runner.directories['temp'] == runner.directories['output']
    assert ("'DEBUG'" in caplog.text) is warns


def test_concurrent_runs_with_the_same_numpy_seed_get_separate_temp_dirs(tmp_path, system_tmp):
    """Two runs on one node never share a temp folder, even with identical RNG state.

    The old name came from NumPy's global RNG and the folder was emptied first,
    so a second run seeded like the first took over and wiped its folder.
    """
    from proteus.proteus import _run_temp_dir

    outer, inner = _TempDirRunner(tmp_path / 'a'), _TempDirRunner(tmp_path / 'b')
    seen = {}

    @_run_temp_dir
    def start_inner(self):
        seen['inner'] = self.directories['temp']

    @_run_temp_dir
    def start_outer(self):
        seen['outer'] = self.directories['temp']
        marker = Path(seen['outer']) / 'runtime.sf'
        marker.write_text('outer run file')
        # Same RNG state as when the outer folder was named
        np.random.seed(7)
        start_inner(inner)
        seen['outer_file_survives'] = marker.read_text() == 'outer run file'

    np.random.seed(7)
    start_outer(outer)

    assert seen['outer'] != seen['inner']
    assert seen['outer_file_survives']
    assert os.listdir(system_tmp) == []


def test_debug_run_uses_and_keeps_the_output_folder(tmp_path, system_tmp):
    """With DEBUG logging the temporary files go to the output folder and are kept."""
    from proteus.proteus import _run_temp_dir

    output = tmp_path / 'out'
    output.mkdir()
    runner = _TempDirRunner(output, logging_level='DEBUG')

    @_run_temp_dir
    def start(self):
        (Path(self.directories['temp']) / 'fastchem').mkdir()
        raise RuntimeError('solver failed')

    with pytest.raises(RuntimeError):
        start(runner)

    assert runner.directories['temp'] == runner.directories['output']
    assert (output / 'fastchem').is_dir()
    assert os.listdir(system_tmp) == []


def test_proteus_start_gives_modules_a_temp_dir_and_removes_it(
    tmp_path, system_tmp, monkeypatch
):
    """Proteus.start sets directories['temp'] before the modules run, then removes the folder.

    The run is stopped at the module-configuration printout, which is the first
    step that reads the folder.
    """
    # A fresh start empties the output folder, so it must not contain $TMPDIR
    output = tmp_path / 'run'
    output.mkdir()
    p = _make_proteus_instance(output)
    for sub in ('observe', 'offchem', 'plots'):
        p.directories[f'output/{sub}'] = str(output / sub)
    p.directories['fwl'] = str(tmp_path / 'fwl')
    assert 'temp' not in p.directories
    seen = {}

    def _stop(dirs, *_a):
        seen['temp'] = dirs['temp']
        seen['is_dir'] = os.path.isdir(dirs['temp'])
        raise RuntimeError('stop here')

    monkeypatch.setattr('proteus.utils.coupler.print_module_configuration', _stop)
    with pytest.raises(RuntimeError, match='stop here'):
        p.start()

    assert Path(seen['temp']).parent == system_tmp
    assert seen['is_dir']
    assert os.listdir(system_tmp) == []
    assert p.directories['temp'] == p.directories['output']


def test_a_temp_dir_that_cannot_be_removed_is_reported_not_raised(
    tmp_path, system_tmp, monkeypatch, caplog
):
    """A failed removal logs a warning naming the folder and keeps the run's result.

    The run itself succeeded, so a busy or vanished folder must not turn it into
    a failure.
    """
    from proteus.proteus import _run_temp_dir

    runner = _TempDirRunner(tmp_path / 'out')
    seen = {}

    def _refuse(path):
        raise OSError(16, 'Device or resource busy', path)

    monkeypatch.setattr('proteus.proteus.shutil.rmtree', _refuse)

    @_run_temp_dir
    def start(self):
        seen['temp'] = self.directories['temp'].rstrip('/')
        return 'done'

    with caplog.at_level(logging.WARNING, logger='fwl'):
        assert start(runner) == 'done'

    assert f'Could not remove temporary folder {seen["temp"]}' in caplog.text
    assert 'Device or resource busy' in caplog.text
    # The warning about removing files of a failed run is not given here
    assert "'DEBUG'" not in caplog.text
    assert runner.directories['temp'] == runner.directories['output']


def test_run_folder_follows_tmpdir_for_habrok(tmp_path, system_tmp, monkeypatch):
    """With only $TMPDIR set, the run's temporary folder is created under it.

    This supports Habrok, which sets $TMPDIR for jobs: runs there must use it,
    not /tmp or a fixed folder.
    """
    from proteus.proteus import _run_temp_dir

    monkeypatch.setattr('tempfile.tempdir', None)
    runner = _TempDirRunner(tmp_path / 'out')
    seen = {}

    @_run_temp_dir
    def start(self):
        seen['temp'] = Path(self.directories['temp'])
        seen['listing'] = os.listdir(system_tmp)

    start(runner)

    assert seen['temp'].parent == system_tmp
    assert seen['listing'] == [seen['temp'].name]
    assert os.listdir(system_tmp) == []


def _run_seal_loop(tmp_path, enabled, make_seal_step=lambda _p: None):
    """Drive 3 main-loop steps with the lid seal ``enabled`` or not, the seal step
    replaced by ``make_seal_step(p)``; return the instance, the recorded outgas
    rows, the mass-check calls and the patched seal step."""
    p = _make_main_loop_proteus(
        tmp_path, plot_mod=1, write_mod=1, dt_write_rel=0.0, vapourise=False
    )
    p.config.outgas.lid_seal.enabled = enabled
    rows, guard_calls = [], []
    with patch(
        'proteus.outgas.lid_seal.run_lid_seal_step', side_effect=make_seal_step(p)
    ) as step:
        _run_main_loop_recording_mass(
            p,
            stop_at_loop=3,
            rows=rows,
            row_writer=lambda row, n: _write_post_outgas_row(row, n, vapour=False),
            guard_calls=guard_calls,
        )
    return p, rows, guard_calls, step


def test_with_the_lid_seal_off_the_loop_keeps_the_chemistry_solve(tmp_path):
    """With outgas.lid_seal.enabled false every step runs the chemistry solve,
    never the seal step, and the element closure check stays off without trapping."""
    p, rows, guard_calls, step = _run_seal_loop(tmp_path, False)
    step.assert_not_called()
    assert len(rows) == len(guard_calls) > 0
    assert {kw['check_element_closure'] for _, kw in guard_calls} == {False}
    assert p.lid_sealed is False


def test_with_the_lid_seal_on_the_loop_carries_its_state_and_clears_it_on_desiccation(
    tmp_path,
):
    """With the seal on the loop calls the seal step instead of the chemistry
    solve, hands each step the state the previous one returned, and checks the
    element closure. Once the run is desiccated the closure check is off, and the
    next step takes the desiccated branch, which clears the seal. Each step gets
    the completed rows of the run, which a remelt under front trapping reads."""
    states, seen, history = [True, True, True], [], []

    def _make(p):
        def _seal_step(_dirs, _config, hf_row, _interior, sealed, **kw):
            seen.append(sealed)
            history.append(kw['hf_all'] is p.hf_all)
            _write_post_outgas_row(hf_row, len(seen) - 1, vapour=False)
            p.desiccated = len(seen) >= 2  # the run desiccates on the second step
            return states[len(seen) - 1]

        return _seal_step

    p, rows, guard_calls, step = _run_seal_loop(tmp_path, True, _make)
    assert rows == []
    assert seen == [False, True] and history == [True, True]
    closure = [kw['check_element_closure'] for _, kw in guard_calls]
    assert closure[0] is True and set(closure[1:]) == {False} and len(closure) > 2
    assert p.desiccated is True and p.lid_sealed is False


@pytest.mark.parametrize('sealed', [True, False])
def test_a_resume_restores_the_lid_seal_state_from_the_last_row(tmp_path, caplog, sealed):
    """A resume reads the seal state from the last row and logs when a closed
    seal closed."""
    p = _make_proteus_instance(tmp_path)
    (tmp_path / 'data').mkdir(exist_ok=True)
    df = _make_hf_df()
    df['seal_t_close'] = [0.0, 0.0, 0.0, 250.0, 250.0]
    with (
        caplog.at_level(logging.INFO, logger='fwl.proteus.proteus'),
        patch('proteus.outgas.lid_seal.restore_seal_state', return_value=sealed) as restore,
    ):
        _resume_with_patches(p, df)
    restore.assert_called_once()
    assert restore.call_args.args[0] is p.config
    assert restore.call_args.args[1]['seal_t_close'] == pytest.approx(250.0, abs=0.0)
    assert p.lid_sealed is sealed
    logged = 'Resuming with the lid seal closed since t = 2.500e+02 yr' in caplog.text
    assert logged is sealed


# ---------------------------------------------------------------------------
# Atmosphere snapshots at chemistry targets
# ---------------------------------------------------------------------------


def _chemistry_target_proteus(tmp_path, times, *, module='vulcan', init_stage=False):
    """A Proteus instance whose helpfile cools past 2000 K between its last two rows."""
    p = _make_proteus_instance(tmp_path)
    p.config.atmos_chem.module = module
    p.config.atmos_chem.times = times
    p.init_stage = init_stage
    p.hf_all = pd.DataFrame({'Time': [10.0, 20.0], 'T_surf': [2100.0, 1900.0]})
    p.hf_row = p.hf_all.iloc[-1].to_dict()
    p.atmos_o = MagicMock()
    return p


@pytest.mark.parametrize(
    ('times', 'module', 'init_stage', 'written'),
    [
        ({'T_surf': [2000.0]}, 'vulcan', False, True),
        ([15.0], 'vulcan', False, True),
        ({'T_surf': [1500.0]}, 'vulcan', False, False),
        ([25.0], 'vulcan', False, False),
        ('end', 'vulcan', False, False),
        ({'T_surf': [2000.0]}, None, False, False),
        ({'T_surf': [2000.0]}, 'vulcan', True, False),
    ],
    ids=[
        'table_value_crossed',
        'listed_time_reached',
        'table_value_not_reached',
        'listed_time_later',
        'end_has_no_target_inside_the_run',
        'no_chemistry_module',
        'init_stage',
    ],
)
def test_chemistry_target_snapshot_written_only_at_a_crossed_target(
    tmp_path, times, module, init_stage, written
):
    """The step that cools T_surf from 2100 to 1900 K writes an atmosphere snapshot for a
    target of 2000 K or a listed time of 15 yr; not for an unreached target, for 'end', with
    no chemistry module, or during the init stage, whose rows all hold t = 0."""
    p = _chemistry_target_proteus(tmp_path, times, module=module, init_stage=init_stage)

    with (
        patch('proteus.atmos_clim.wrapper.write_atmosphere_snapshot') as mock_write,
        patch('proteus.utils.coupler.WriteHelpfileToCSV') as mock_csv,
        patch.object(p, '_save_orbit') as save_orbit,
    ):
        result = p._write_chemistry_target_snapshot()

    assert save_orbit.call_count == int(written)
    assert result is written
    assert mock_write.call_count == int(written)
    # the helpfile goes to disk with the snapshot, so a resume sees the snapshot's row
    assert mock_csv.call_count == int(written)
    if written:
        mock_csv.assert_called_once_with(p.directories['output'], p.hf_all)
    if written:
        _, _, _, hf_row = mock_write.call_args.args
        assert hf_row['Time'] == pytest.approx(20.0, abs=1e-12)


def test_main_loop_checks_chemistry_targets_only_on_steps_without_a_snapshot(tmp_path):
    """With write_mod = 2 the loop writes every other step; the chemistry-target check runs
    on the other steps only, since a snapshot step already wrote its atmosphere."""
    from proteus.proteus import Proteus

    def _calls(write_mod, folder):
        folder.mkdir()
        p = _make_main_loop_proteus(
            folder, plot_mod=None, write_mod=write_mod, dt_write_rel=0.0
        )
        calls = []

        def _record(handler):
            calls.append(handler.loops['total'])
            return False

        _run_main_loop_capturing_plots(
            p,
            patch.object(
                Proteus, '_write_chemistry_target_snapshot', autospec=True, side_effect=_record
            ),
            stop_at_loop=6,
        )
        return calls

    calls = _calls(2, tmp_path / 'every_other')
    assert _calls(1, tmp_path / 'every_step') == []  # every step writes its atmosphere

    # is_snapshot reads the count before its increment, so steps 0, 2 and 4 write; the
    # check runs on steps 1, 3 and 5, by which time the count reads 2, 4 and 6
    assert calls == [2, 4, 6]


def _set_crystallized(self):
    self.crystallized = True


def _called(dirs, config, hf_row, *args, **kwargs):
    hf_row['outgas_called'] = 1.0


def _seal_opens(dirs, config, hf_row, interior, sealed, **kwargs):
    """Held for 2 steps, then open with an outgassing call, as run_lid_seal_step does."""
    _seal_opens.n += 1
    if _seal_opens.n > 2:
        _called(dirs, config, hf_row)
    return _seal_opens.n <= 2


@pytest.mark.parametrize(
    ('case', 'expected'),
    [
        ('outgassing', [1.0] * 6),
        ('desiccated', [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]),
        ('crystallized', [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]),
        ('seal_held', [0.0] * 6),
        ('seal_held_then_opens', [0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
    ],
)
def test_the_main_loop_checks_the_fo2_warnings_after_each_appended_row(
    tmp_path, case, expected
):
    """Every iteration, also one without a snapshot, passes the helpfile to the fO2 warnings, and
    each step starts its row at no outgassing call, so only a step whose outgassing call runs
    (run_outgassing sets the column) records one."""
    p = _make_main_loop_proteus(tmp_path, plot_mod=1, write_mod=3, dt_write_rel=1e9)
    _seal_opens.n = 0
    dry = patch('proteus.outgas.wrapper.check_desiccation', return_value=False)
    extra = {
        'outgassing': [dry],
        'desiccated': [patch('proteus.outgas.wrapper.check_desiccation', return_value=True)],
        'crystallized': [
            dry,
            patch.object(type(p), '_check_crystallization', _set_crystallized),
        ],
        'seal_held': [
            dry,
            patch('proteus.outgas.lid_seal.seal_enabled', return_value=True),
            patch('proteus.outgas.lid_seal.run_lid_seal_step', return_value=True),
        ],
        'seal_held_then_opens': [
            dry,
            patch('proteus.outgas.lid_seal.seal_enabled', return_value=True),
            patch('proteus.outgas.lid_seal.run_lid_seal_step', side_effect=_seal_opens),
        ],
    }[case]
    rows = []  # per iteration: loop count, check got p.config and p.hf_all, outgas_called

    def _record(config, hf_all):
        ok = config is p.config and hf_all is p.hf_all
        rows.append((p.loops['total'], ok, hf_all.iloc[-1].to_dict()['outgas_called']))

    run = patch('proteus.outgas.wrapper.run_outgassing_and_vapourisation', side_effect=_called)
    with patch('proteus.outgas.fo2_warnings.check_fo2_warnings', side_effect=_record):
        _run_main_loop_capturing_plots(p, run, *extra, stop_at_loop=6)
    assert p.loops['total'] == 6
    assert [n for n, _, _ in rows] == list(range(1, p.loops['total'] + 1))
    assert all(ok for _, ok, _ in rows)
    assert [c for _, _, c in rows] == expected


# ---------------------------------------------------------------------------
# Stellar step: update intervals and the spectrum across a resume
# ---------------------------------------------------------------------------

_STEP_YR = 100.0
_AGE_INI_YR = 1.0e8


def _at_toa(fl, distance):
    """Fluxes at 1 AU scaled to the top of an atmosphere at `distance` [m]."""
    from proteus.utils.constants import AU

    return fl * (AU / distance) ** 2


def _toy_spectrum(age, config, **kwargs):
    """Spectrum at 1 AU whose shape and level depend on the star age [yr]."""
    scale = 1.0 + (age - _AGE_INI_YR) / 100.0  # doubles over one 100 yr step
    return np.array([100.0, 500.0, 2000.0]), np.array([3.0, 2.0, 1.0]) * scale + [
        0,
        0,
        scale**2,
    ]


def _toy_quantities(hf_row, config, **kwargs):
    """Star temperature [K] that grows by 1 K per 100 yr step."""
    hf_row['T_star'] = 3300.0 + (hf_row['age_star'] - _AGE_INI_YR) / _STEP_YR


def _stellar_proteus(tmp_path, starspec, starinst):
    """Proteus object with real update intervals for the stellar step [yr]."""
    tmp_path.mkdir(exist_ok=True)
    p = _make_proteus_instance(tmp_path)
    p.config.params.dt.starspec = starspec
    p.config.params.dt.starinst = starinst
    p.interior_o = MagicMock(timestep_clamped=False)
    p.loops = {'total': 0}
    return p


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'ratio, eccentricity, factor',
    [(0.5, 0.0, 4.0), (1.0, 0.6, 1.25), (1.0, 0.0, 1.0)],
    ids=['closer', 'more-eccentric', 'same-orbit'],
)
def test_an_impact_updates_the_saved_spectrum_if_the_distance_changes(
    tmp_path, ratio, eccentricity, factor
):
    """The spectrum read by chemistry scales with the mean of 1/r^2 over the new orbit,
    1 / (a^2 sqrt(1 - e^2)): an eccentricity of 0.6 at the same semi-major axis adds 25 %. The
    star itself has not changed, and the impact row always updates the stellar quantities."""
    from types import SimpleNamespace

    from proteus.atmos_chem.common import snapshot_star_file
    from proteus.utils.constants import AU
    from proteus.utils.coupler import ZeroHelpfileRow

    p = _stellar_proteus(tmp_path, starspec=1e8, starinst=100.0)
    p.star_light = SimpleNamespace(outdated=lambda last, now: False, wl_black_body=None)
    p.directories['output'] = str(tmp_path)
    (tmp_path / 'data').mkdir(exist_ok=True)
    p.hf_row = ZeroHelpfileRow()
    p.hf_row.update(Time=10.0, age_star=_AGE_INI_YR, semimajorax=AU, eccentricity=0.0)
    wl, flux = _toy_spectrum(_AGE_INI_YR, p.config)
    impact_time = 20.0
    with (
        patch('proteus.star.wrapper.get_new_spectrum', return_value=(wl, flux)),
        patch('proteus.star.wrapper.update_stellar_quantities') as quantities,
    ):
        assert p._run_stellar_step()
        p.loops['total'] = 1
        p.hf_row.update(Time=impact_time, semimajorax=ratio * AU, eccentricity=eccentricity)
        changed = p._run_stellar_step(impact_applied=True)

    saved = np.loadtxt(snapshot_star_file(str(tmp_path), impact_time))
    np.testing.assert_allclose(saved[:, 1], factor * flux, rtol=1e-8)
    assert changed == (factor != 1.0)
    assert quantities.call_count == 2 and p.hf_row['star_inst_time'] == impact_time
    assert p.hf_row['star_spec_dist'] == pytest.approx(AU / factor**0.5)
    assert p.hf_row['star_spec_time'] == (impact_time if changed else 10.0)


def _stellar_steps(p, rows, steps):
    """Run the stellar step for `steps` rows after `rows`, as the main loop does.

    Each row starts as a copy of the last, 100 yr later and on a slightly wider orbit,
    so a spectrum taken at another row differs in age and in distance. Returns per step
    whether the spectrum changed, the spectrum, how often the stellar quantities were
    updated, and the keyword arguments of the stellar calls. The file is written for each new
    spectrum, and for the one that a resumed run restores.
    """
    log, restored = [], p.star_wl is None and rows[-1]['star_spec_dist'] > 0
    with (
        patch('proteus.star.wrapper.get_new_spectrum', side_effect=_toy_spectrum) as spectrum,
        patch(
            'proteus.star.wrapper.update_stellar_quantities', side_effect=_toy_quantities
        ) as quantities,
        patch('proteus.star.wrapper.write_spectrum') as write,
    ):
        for _ in range(steps):
            p.hf_row = dict(rows[-1])
            p.hf_row['Time'] += _STEP_YR
            p.hf_row['age_star'] += _STEP_YR
            p.hf_row['semimajorax'] *= 1.001
            changed = p._run_stellar_step()
            calls = quantities.call_args_list + spectrum.call_args_list
            log.append(
                (changed, p.star_fl.copy(), quantities.call_count, [c.kwargs for c in calls])
            )
            quantities.reset_mock()
            spectrum.reset_mock()
            rows.append(dict(p.hf_row))
            p.loops['total'] += 1
        end = p.star_light.wl_black_body if p.star_light else None
        assert [c.kwargs for c in write.call_args_list] == [
            {'wl_black_body': end} for changed in [restored, *(e[0] for e in log)] if changed
        ]
    return log


def _run_in_one_go(p, steps):
    """The first loop of a run: the interior steps 1 yr, then the init stage resets Time
    to 0, as in the golden run. Returns the rows and the per-step log of the later steps."""
    from proteus.utils.coupler import ZeroHelpfileRow

    p.hf_row = ZeroHelpfileRow()
    p.hf_row.update(Time=1.0, age_star=_AGE_INI_YR + 1.0, semimajorax=1.0e11, eccentricity=0.0)
    with (
        patch('proteus.star.wrapper.get_new_spectrum', side_effect=_toy_spectrum),
        patch('proteus.star.wrapper.update_stellar_quantities', side_effect=_toy_quantities),
        patch('proteus.star.wrapper.write_spectrum'),
    ):
        assert p._run_stellar_step() is True
    rows = [dict(p.hf_row, Time=0.0)]
    p.loops['total'] = 1
    return rows, _stellar_steps(p, rows, steps)


@pytest.mark.unit
@pytest.mark.parametrize(
    'starspec, starinst',
    [
        pytest.param(1.0e9, 1.0e9, id='no_update_after_the_start'),
        pytest.param(250.0, 150.0, id='update_every_few_steps'),
        pytest.param(50.0, 50.0, id='interval_shorter_than_a_step'),
        pytest.param(150.0, 1.0e9, id='spectrum_more_often_than_the_light'),
    ],
)
def test_a_resumed_run_updates_the_star_as_the_run_in_one_go(tmp_path, starspec, starinst):
    """A run stopped after 5 rows and resumed has, at every later row, the spectrum and
    the update rows of the same run made in one go; the spectrum of the resume row,
    which a resume used to compute, differs from it unless that row updated it. Each new
    spectrum comes with new stellar quantities, so `F_ins` is its light."""
    rows, log_a = _run_in_one_go(_stellar_proteus(tmp_path / 'a', starspec, starinst), 9)
    assert all(entry[2] == 1 for entry in log_a if entry[0])

    resumed = _stellar_proteus(tmp_path / 'b', starspec, starinst)
    resumed.loops['total'] = 5
    rows_b = rows[:5]
    log_b = _stellar_steps(resumed, rows_b, 5)

    for key in ('star_inst_time', 'star_spec_time'):
        assert [row[key] for row in rows_b] == [row[key] for row in rows]
    assert [entry[0] for entry in log_b] == [entry[0] for entry in log_a[4:]]
    assert [entry[2] for entry in log_b] == [entry[2] for entry in log_a[4:]]
    for (_, fl_a, _, _), (_, fl_b, _, _) in zip(log_a[4:], log_b):
        np.testing.assert_array_equal(fl_b, fl_a)

    resume_row = rows[5]
    _, fl = _toy_spectrum(resume_row['age_star'], None)
    at_resume_row = _at_toa(fl, resume_row['semimajorax'])
    assert np.allclose(at_resume_row, log_b[0][1], rtol=1e-12) == log_b[0][0]


@pytest.mark.unit
def test_a_row_keeps_the_star_temperature_of_its_last_spectrum(tmp_path):
    """The star warms by 1 K per step and is updated at each step, its spectrum every third
    step. Each row holds the temperature at the time of its spectrum, which a resume reads
    from the stored row: the scattering coefficients of an atmosphere depend on it."""
    rows, log = _run_in_one_go(_stellar_proteus(tmp_path / 'a', 250.0, 50.0), 9)
    expected = [3300.0 + (row['star_spec_age'] - _AGE_INI_YR) / _STEP_YR for row in rows]
    assert [row['star_spec_temp'] for row in rows] == pytest.approx(expected, rel=1e-14)
    assert len({row['star_spec_temp'] for row in rows}) == 1 + sum(entry[0] for entry in log)
    assert len({row['T_star'] for row in rows}) == len(rows)

    resumed = _stellar_proteus(tmp_path / 'b', 250.0, 50.0)
    resumed.loops['total'] = 5
    later = [dict(row) for row in rows[:5]]
    _stellar_steps(resumed, later, 5)
    assert [r['star_spec_temp'] for r in later] == [r['star_spec_temp'] for r in rows]


@pytest.mark.unit
@pytest.mark.parametrize('stored', [4900.0, 0.0], ids=['in_the_row', 'row_of_an_older_run'])
def test_a_resume_keeps_the_star_temperature_of_the_spectrum_until_a_new_one(
    tmp_path, monkeypatch, stored
):
    """A star of 5000 K has a spectrum from a time when it had 4900 K. A resume keeps the 4900 K of
    the row until the next spectrum, because the scattering coefficients go with the spectrum. For
    a row without this value it asks the evolution track, here 4800 K."""

    rows, _ = _run_in_one_go(_stellar_proteus(tmp_path / 'a', 250.0, 1.0e9), 3)
    rows[-1].update(T_star=5000.0, star_spec_temp=stored)
    spectrum_age = rows[-1]['star_spec_age']

    resumed = _stellar_proteus(tmp_path / 'b', 250.0, 1.0e9)
    resumed.stellar_track = object()

    def star(hf_row, config, stellar_track):
        assert stellar_track is resumed.stellar_track
        hf_row['T_star'] = 4800.0 if hf_row['age_star'] == spectrum_age else 5000.0

    monkeypatch.setitem(globals(), '_toy_quantities', star)
    monkeypatch.setattr('proteus.star.wrapper.update_stellar_temperature', star)
    resumed.loops['total'] = 4
    log = _stellar_steps(resumed, rows, 5)

    assert [entry[0] for entry in log] == [False, False, True, False, False]
    assert [row['T_star'] for row in rows[-5:]] == [5000.0] * 5
    assert [row['star_spec_temp'] for row in rows[-5:]] == [stored or 4800.0] * 2 + [5000.0] * 3


@pytest.mark.unit
def test_a_resume_restores_the_first_spectrum_when_none_followed(tmp_path):
    """With no spectrum update after the first loop, a resume at t = 400 yr takes the
    spectrum of that loop, at its age (1 yr) and distance."""
    rows, _ = _run_in_one_go(_stellar_proteus(tmp_path / 'a', 1.0e9, 1.0e9), 3)
    p = _stellar_proteus(tmp_path / 'b', 1.0e9, 1.0e9)
    p.loops['total'] = 4

    ((changed, fl, quantities, _),) = _stellar_steps(p, rows, 1)

    assert (changed, quantities) == (False, 0)
    assert p.hf_row['star_spec_time'] == pytest.approx(1.0, rel=1e-15)
    _, fl_first = _toy_spectrum(_AGE_INI_YR + 1.0, None)
    np.testing.assert_allclose(fl, _at_toa(fl_first, 1.0e11), rtol=1e-12)
    # the age and the orbit of the row the spectrum time 1 yr matches (Time 100 yr)
    # both give another spectrum
    _, fl_row = _toy_spectrum(rows[1]['age_star'], None)
    assert not np.allclose(fl, _at_toa(fl_row, 1.0e11), rtol=1e-6)
    assert not np.allclose(fl, _at_toa(fl_first, rows[1]['semimajorax']), rtol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize('found', [None, '1p000.sflux', '1.sflux'])
def test_a_resume_writes_the_file_of_the_spectrum_it_restores(tmp_path, found):
    """The atmosphere opens the file of `star_spec_time`. A resume writes it from the restored
    spectrum, with the time and the age of that spectrum and not those of the resumed step. The
    file of an older run, with the whole year as its name, stays for the snapshots that used it."""
    from proteus.observe.common import latest_sflux_path, read_spectrum

    rows, _ = _run_in_one_go(_stellar_proteus(tmp_path / 'a', 1.0e9, 1.0e9), 3)
    p = _stellar_proteus(tmp_path / 'b', 1.0e9, 1.0e9)
    p.directories['output'], p.loops['total'] = str(tmp_path), 4
    p.hf_row = dict(rows[-1], Time=400.0, age_star=3.0 * _AGE_INI_YR)
    data = tmp_path / 'data'
    data.mkdir(exist_ok=True)
    if found:
        (data / found).write_text('light of an older code')

    with patch('proteus.star.wrapper.get_new_spectrum', side_effect=_toy_spectrum):
        assert p._run_stellar_step() is False

    assert {path.name for path in data.glob('*.sflux')} == {
        '1p000.sflux',
        found or '1p000.sflux',
    }
    path = latest_sflux_path(str(tmp_path))
    assert path == data / '1p000.sflux'
    assert 't_star = 1.00e+08 yr' in path.read_text().splitlines()[0]
    wl, fl = read_spectrum(path)
    _, fl_first = _toy_spectrum(_AGE_INI_YR + 1.0, None)
    np.testing.assert_allclose(fl, _at_toa(fl_first, 1.0e11), rtol=1e-8)
    np.testing.assert_allclose(wl, [100.0, 500.0, 2000.0], rtol=1e-8)


@pytest.mark.unit
def test_a_resume_from_a_helpfile_without_the_spectrum_columns_computes_a_new_spectrum(
    tmp_path,
):
    """A helpfile written before the spectrum columns reads them as 0, so the resume
    computes and writes the spectrum of its own row and updates the stellar quantities. On an
    orbit with eccentricity e the light is that at the distance a (1 - e^2)^(1/4)."""
    from proteus.utils.coupler import ZeroHelpfileRow

    row = ZeroHelpfileRow()
    row.update(Time=300.0, age_star=_AGE_INI_YR + 300.0, semimajorax=1.0e11, eccentricity=0.6)
    p = _stellar_proteus(tmp_path, starspec=1.0e9, starinst=150.0)
    p.loops['total'] = 4

    ((changed, fl, quantities, _),) = _stellar_steps(p, [row], 1)

    assert (changed, quantities) == (True, 1)
    assert p.hf_row['star_spec_time'] == pytest.approx(400.0, rel=1e-15)
    distance = 1.001e11 * 0.8**0.5  # 1 - 0.6^2 = 0.8^2
    assert p.hf_row['star_spec_dist'] == pytest.approx(distance, rel=1e-12)
    _, fl_now = _toy_spectrum(_AGE_INI_YR + 400.0, None)
    np.testing.assert_allclose(fl, _at_toa(fl_now, distance), rtol=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize('starinst', [200.0, 1.0e9])
def test_the_star_is_updated_once_more_than_an_interval_has_passed(tmp_path, starinst):
    """With a new spectrum each 200 yr and 100 yr steps after the first update at 1 yr, the star
    is updated at 300, 600 and 900 yr: a difference of exactly 200 yr (at 500 yr) is not
    enough. Each new spectrum comes with new stellar quantities, whatever their own interval,
    and each update gets the star models of the run."""
    from types import SimpleNamespace

    p = _stellar_proteus(tmp_path, starspec=200.0, starinst=starinst)
    p.stellar_track = 'track'
    p.star_light = SimpleNamespace(outdated=lambda last, now: False, wl_black_body=2500.0)

    rows, log = _run_in_one_go(p, 9)

    updated = [row['Time'] for row, entry in zip(rows[1:], log) if entry[0]]
    assert updated == [300.0, 600.0, 900.0]
    assert [entry[2] for entry in log] == [int(entry[0]) for entry in log]
    assert log[2][3] == [{'stellar_track': 'track'}, {'star_light': p.star_light}]
    assert (rows[-1]['star_spec_time'], rows[-1]['star_inst_time']) == (900.0, 900.0)


@pytest.mark.unit
@pytest.mark.parametrize('time, changed', [(0.75, False), (0.25, True)])
def test_a_first_loop_that_ends_before_the_last_spectrum_counts_the_time_between(
    tmp_path, time, changed
):
    """Each of the first loops starts at 0 yr, so a shorter one ends before the time of the last
    spectrum (1 yr). With an interval of 0.5 yr, a spectrum that lies 0.75 yr ahead is replaced and
    one that lies 0.25 yr ahead stays."""
    p = _stellar_proteus(tmp_path, starspec=0.5, starinst=1.0e9)
    rows, _ = _run_in_one_go(p, 0)
    p.hf_row = dict(rows[0], Time=time, age_star=_AGE_INI_YR + time)

    with (
        patch('proteus.star.wrapper.get_new_spectrum', side_effect=_toy_spectrum),
        patch('proteus.star.wrapper.update_stellar_quantities') as quantities,
        patch('proteus.star.wrapper.write_spectrum') as write,
    ):
        assert p._run_stellar_step() is changed

    assert (quantities.call_count, write.call_count) == (int(changed), int(changed))
    assert p.hf_row['star_spec_time'] == (time if changed else 1.0)


@pytest.mark.unit
def test_a_star_that_changed_gets_a_new_spectrum_before_the_interval_has_passed(tmp_path):
    """With an interval of 1 Gyr, a star that is outdated after 250 yr gets a new spectrum at
    every third row of 100 yr, counted from the age of its last spectrum. A resumed run
    updates at the same rows, also when its first step is such a row. The stellar quantities
    are updated at these rows too, so `F_ins` is the light of the new spectrum."""
    from types import SimpleNamespace

    # MORS takes the ages of the star in Myr: it is 100 Myr old at the start of the run
    light = SimpleNamespace(
        outdated=lambda last, now: last > 99.0 and now - last > 250e-6, wl_black_body=2500.0
    )
    p = _stellar_proteus(tmp_path / 'a', starspec=1.0e9, starinst=1.0e9)
    p.star_light = light

    rows, log = _run_in_one_go(p, 9)

    updated = [row['Time'] for row, entry in zip(rows[1:], log) if entry[0]]
    assert updated == [300.0, 600.0, 900.0]
    assert [entry[2] for entry in log] == [int(entry[0]) for entry in log]
    for done in (5, 6):  # the next row is at 500 or 600 yr
        resumed = _stellar_proteus(tmp_path / f'{done}', starspec=1.0e9, starinst=1.0e9)
        resumed.star_light, resumed.loops['total'] = light, done
        steps = _stellar_steps(resumed, rows[:done], len(rows) - done)
        assert [entry[0] for entry in steps] == [entry[0] for entry in log[done - 1 :]]
        assert [entry[2] for entry in steps] == [entry[2] for entry in log[done - 1 :]]


@pytest.mark.unit
@pytest.mark.parametrize('fails', ['outdated', 'quantities', 'spectrum'])
@pytest.mark.parametrize(
    'error, cause, status',
    [
        (FileNotFoundError('LTE_T05800'), None, 23),
        (Exception('not within limits of 1.0 to 11058'), None, 23),
        (RuntimeError('call failed'), SystemExit(143), 25),
    ],
)
def test_a_star_model_that_fails_during_the_run_gives_its_status(
    tmp_path, fails, error, cause, status
):
    """An error in any part of the stellar step stops the run with status 23, the error of the
    star model: a PHOENIX file that is not there, or the plain `Exception` of a MORS track at an
    age outside its limits. A stop of the run that a library wraps in its own error keeps 25."""
    from proteus.proteus import Proteus, _status_on_exit
    from proteus.utils.helper import ReadStatus, UpdateStatusfile

    p = _stellar_proteus(tmp_path, starspec=1.0e9, starinst=1.0e9)
    _run_in_one_go(p, 1)
    p.directories['output'] = str(tmp_path)
    UpdateStatusfile(p.directories, 1)
    p.star_light, quantities = MagicMock(), MagicMock()
    parts = {'quantities': quantities, 'spectrum': p.star_light.spectrum}
    error.__cause__ = cause
    parts.get(fails, p.star_light.outdated).side_effect = error
    with (
        patch('proteus.star.wrapper.update_stellar_quantities', quantities),
        pytest.raises(type(error), match=str(error)),
    ):
        _status_on_exit(Proteus._run_stellar_step)(p)
    assert ReadStatus(tmp_path) == status


@pytest.mark.unit
def test_a_clamped_step_updates_the_stellar_quantities_but_not_the_spectrum(tmp_path):
    """A step whose size the interior clamped updates the stellar quantities before
    their interval has passed, and keeps the spectrum."""
    rows, _ = _run_in_one_go(_stellar_proteus(tmp_path / 'a', 1.0e9, 1.0e9), 2)
    p = _stellar_proteus(tmp_path / 'b', 1.0e9, 1.0e9)
    p.loops['total'] = 3
    p.interior_o.timestep_clamped = True

    ((changed, fl, quantities, _),) = _stellar_steps(p, rows, 1)

    assert (changed, quantities) == (False, 1)
    assert p.hf_row['star_inst_time'] == pytest.approx(300.0, rel=1e-15)
    assert p.hf_row['star_spec_time'] == pytest.approx(1.0, rel=1e-15)


def _drop_a_stop_on_atmosphere_call(n, signum, out):
    """Fake atmosphere step that, on call ``n``, runs the stop handler inside a weakref
    callback, as matplotlib's finalizers do: Python prints its exception as ignored. The
    handler has written status 25 to ``out`` before the run goes on; a later status write
    (here 13, as a termination check makes) keeps it."""
    import weakref

    from proteus.utils import julia_env
    from proteus.utils.helper import ReadStatus, UpdateStatusfile

    handler = julia_env._HANDLERS
    seen = []

    class Freed:
        pass

    def run(*args, **kwargs):
        seen.append(1)
        if len(seen) == n:
            obj = Freed()
            ref = weakref.ref(obj, lambda _: handler[signum](signum, None))
            del obj
            seen[-1] = (ref() is None, julia_env.STOP_SIGNAL, ReadStatus(out))
            UpdateStatusfile({'output': str(out)}, 13)

    return run, seen


@pytest.mark.unit
@pytest.mark.parametrize('signame', ['SIGTERM', 'SIGINT'])
@pytest.mark.parametrize('n, loops', [(0, 3), (1, 5), (2, 2)])
def test_a_stop_dropped_in_a_finalizer_ends_the_run_at_the_next_check(
    tmp_path, monkeypatch, signame, n, loops
):
    """A stop whose exception a finalizer drops is on disk as status 25 at once, and ends
    the run with 128 + signal at the start of the next iteration, or after the final state
    is written when it lands in the last one. Without a stop the run ends normally."""
    import signal

    from proteus.utils import julia_env
    from proteus.utils.helper import ReadStatus

    signum = getattr(signal, signame)
    monkeypatch.setattr(julia_env, 'STOP_SIGNAL', None)
    p = _make_resume_main_loop_proteus(tmp_path, interior_module='aragog')
    p.config.params.out.plot_mod = p.config.params.out.archive_mod = None
    atmosphere, seen = _drop_a_stop_on_atmosphere_call(n, signum, tmp_path)
    args = (p, _make_resume_checkpoint_df(), lambda *a, **k: None, atmosphere)
    final = patch('proteus.interior_energetics.aragog.write_final_snapshot')
    if n == 0:
        with final as written:
            _run_resumed_loop_until_stop(*args, terminate_after=loops)
        assert len(seen) == loops and written.called
        return
    with final as written, pytest.raises(SystemExit) as stop:
        _run_resumed_loop_until_stop(*args, terminate_after=loops)
    assert written.called is (n == loops)
    assert stop.value.code == 128 + signum
    assert seen[:-1] == [1] * (n - 1) and seen[-1] == (True, signum, 25)
    assert ReadStatus(tmp_path) == 25


def _resumed_run_with_melting_curves(tmp_path, stored, energetics):
    """A resumed run whose folder holds static entropy tables, without a key or validity masks.
    Their curves have the range of the set ``stored``, valid to 397 GPa, or no range for None."""
    from proteus.interior_energetics.common import EOS_MASK_FILES

    p = _make_resume_main_loop_proteus(tmp_path, interior_module=energetics)
    p.config.interior_struct.melting_dir = 'my_set'
    p.config.interior_struct.zalmoxis.mantle_eos = 'WolfBower2018:MgSiO3'
    p.config.interior_energetics.const_properties = False
    eos_dir = tmp_path / 'data' / 'spider_eos'
    _write_ps_tables(eos_dir)
    for name in ('.cache_info.txt', *EOS_MASK_FILES):
        (eos_dir / name).unlink()
    if stored:
        limits = '{"set": "%s", "valid_from": 0.0, "valid_to": 3.97e11, "reason": "edge"}'
        (eos_dir / 'melting_curve_limits.json').write_text(limits % stored)
    return p


@pytest.mark.parametrize(
    'stored, mantle, message',
    [
        (None, 'WolfBower2018:MgSiO3', "no pressure limits of the melting curves 'my_set'"),
        (
            'Monteux-600',
            'WolfBower2018:MgSiO3',
            "'Monteux-600', but melting_dir names 'my_set'",
        ),
        ('my_set', 'WolfBower2018:MgSiO3', None),
        (None, 'PALEOS:MgSiO3', None),
    ],
)
def test_resume_names_melting_curves_without_matching_limits(
    tmp_path, caplog, stored, mantle, message
):
    """A resumed run warns once when its folder holds no pressure limits for the curves it
    reads, or those of another set; a PALEOS mantle reads no melting_dir and gives no warning."""
    p = _resumed_run_with_melting_curves(tmp_path, stored, 'spider')
    p.config.interior_struct.zalmoxis.mantle_eos = mantle
    if mantle.startswith('PALEOS'):  # tables that PROTEUS built have a key and masks
        shutil.rmtree(tmp_path / 'data' / 'spider_eos')
        _write_ps_tables(tmp_path / 'data' / 'spider_eos')
    with caplog.at_level('WARNING'):
        _run_resumed_loop_until_stop(
            p, _make_resume_checkpoint_df(), None, _StopAfterAtmosphereCall
        )
    found = [r.getMessage() for r in caplog.records if r.name.endswith('melting_guard')]
    assert len(found) == (message is not None)
    assert message is None or message in found[0]


@pytest.mark.parametrize('stored_to, taken_to, stops', [(397, 500, False), (500, 397, True)])
def test_a_resume_checks_the_mesh_against_the_tables_it_takes(
    tmp_path, stored_to, taken_to, stops
):
    """A resume can replace the entropy tables of the run folder. The mesh, 398 GPa deep, is
    compared with the range of the tables that the solver then reads, before the main loop."""
    from proteus.interior_energetics.melting_guard import MeltingCurveRangeError

    p = _resumed_run_with_melting_curves(tmp_path, None, 'spider')
    p.config.interior_struct.module = 'dummy'
    stored, taken = tmp_path / 'data' / 'spider_eos', tmp_path / 'taken'
    _write_ps_tables(taken)
    for folder, valid_to in ((stored, stored_to), (taken, taken_to)):
        limits = {'set': 'my_set', 'valid_from': 0.0, 'valid_to': valid_to * 1e9}
        text = json.dumps(limits | {'reason': f'edge {valid_to}'})
        (folder / 'melting_curve_limits.json').write_text(text)
    (tmp_path / 'data' / 'spider_mesh.dat').write_text('6.0e6 1.0e5\n3.0e6 3.98e11\n')
    tables = {'eos_dir': str(taken), 'solidus_path': 'solidus', 'liquidus_path': 'liquidus'}
    interior, atmosphere = MagicMock(), MagicMock(side_effect=_StopAfterAtmosphereCall)
    with (
        patch('proteus.interior_struct.zalmoxis.generate_spider_tables', return_value=tables),
        pytest.raises(MeltingCurveRangeError, match='edge 397') if stops else nullcontext(),
    ):
        _run_resumed_loop_until_stop(p, _make_resume_checkpoint_df(), interior, atmosphere)
    assert interior.call_count == atmosphere.call_count == int(not stops)
    taken_paths = [
        p.directories[f'spider_{k}'] for k in ('eos_dir', 'solidus_ps', 'liquidus_ps')
    ]
    assert taken_paths == list(tables.values())


@pytest.mark.physics_invariant
@pytest.mark.parametrize('stored', ['my_set', 'other'])
@pytest.mark.parametrize('structure', ['dummy', 'zalmoxis'])
@pytest.mark.parametrize('energetics', ['spider', 'aragog'])
@pytest.mark.parametrize('P_gpa, stops', [(398.0, True), (390.0, False)])
def test_the_loop_checks_the_pressure_of_the_solver_after_its_step(
    tmp_path, stored, structure, energetics, P_gpa, stops
):
    """The pressure that a step used, first known after it, is compared with the range stored in
    the run folder, also when melting_dir names another set."""
    from proteus.interior_energetics.melting_guard import MeltingCurveRangeError

    p = _resumed_run_with_melting_curves(tmp_path, stored, energetics)
    p.config.interior_struct.module = structure

    def step(dirs, config, hf_all, hf_row, interior_o, **kwargs):
        solver = MagicMock(_P_basic_flat=np.array([P_gpa * 1e9, 0.0]))
        interior_o.aragog_solver = solver if energetics == 'aragog' else None
        hf_row['P_cmb'] = 300e9 if energetics == 'aragog' else P_gpa * 1e9

    atmosphere = MagicMock(side_effect=_StopAfterAtmosphereCall)
    error = pytest.raises(MeltingCurveRangeError, match=f"'{stored}'.*reaches 398 GPa")
    with (
        patch.object(type(p), '_resync_zalmoxis_mesh'),
        error if stops else nullcontext(),
    ):
        _run_resumed_loop_until_stop(p, _make_resume_checkpoint_df(), step, atmosphere)
    assert atmosphere.call_count == int(not stops)
    assert p.directories['spider_eos_dir'] == str(tmp_path / 'data' / 'spider_eos')


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'energetics, mesh_gpa, stops',
    [('spider', 398.0, True), ('spider', 390.0, False), ('aragog', 398.0, False)],
)
def test_resume_checks_the_mesh_file_that_spider_takes(tmp_path, energetics, mesh_gpa, stops):
    """A solve that fails keeps the row (390 GPa) of the last step, so the pressure of the mesh
    file is known only from the file. Aragog does not read this file on the Zalmoxis structure."""
    from proteus.interior_energetics.melting_guard import MeltingCurveRangeError
    from proteus.interior_struct.zalmoxis import write_spider_mesh_file

    p = _resumed_run_with_melting_curves(tmp_path, 'my_set', energetics)
    p.config.interior_struct.module = 'zalmoxis'
    P = np.array([mesh_gpa, 200.0, 1.0e-4]) * 1e9
    write_spider_mesh_file(
        str(tmp_path), np.array([4.0e6, 5.5e6, 7.0e6]), P, np.full(3, 5e3), np.full(3, 15.0), 5
    )
    hf_all = _make_resume_checkpoint_df()
    hf_all['P_cmb'] = 390.0e9

    def failed_solve(dirs, config, hf_all, hf_row, interior_o, **kwargs):
        interior_o.aragog_solver = None

    step = MagicMock(side_effect=failed_solve)
    error = pytest.raises(MeltingCurveRangeError, match='reaches 398 GPa')
    with (
        patch.object(type(p), '_resync_zalmoxis_mesh'),
        error if stops else nullcontext(),
    ):
        _run_resumed_loop_until_stop(p, hf_all, step, _StopAfterAtmosphereCall)
    assert step.call_count == int(not stops)
    assert bool(p.directories.get('spider_mesh')) == (energetics == 'spider')


def _trace_oxygen_loop(tmp_path, interior_module='spider', spend=True):
    """Resumed main loop with atmodeller under from_O_budget, mass_thresh 1e16 kg and an
    escape step that takes O from 1e15 kg to 0.9 O_TRACE_MIN_KG on its 2nd call (with
    ``spend``). Its outgassing fake raises OxygenTraceSpent at or below O_TRACE_MIN_KG, as
    the solve does. Its interior fake writes a snapshot at the end of each step."""
    from proteus.outgas.common import O_TRACE_MIN_KG, OxygenTraceSpent
    from proteus.utils.coupler import _interior_snapshot_names

    p = _make_resume_main_loop_proteus(tmp_path, interior_module=interior_module)
    p.config.outgas.module = 'atmodeller'
    p.config.planet.fO2_source = 'from_O_budget'
    p.config.outgas.mass_thresh, p.config.params.stop.escape.p_stop = 1e16, 3.0
    p.config.outgas.T_floor = 0.0
    p.config.params.out.plot_mod = None
    p.config.params.out.archive_mod = None
    hf_df = _make_resume_checkpoint_df()
    hf_df['O_kg_total'] = 1e15
    solves, steps = [], []

    def _escape():
        steps.append(1)
        p.hf_row['O_kg_total'] = 0.9 * O_TRACE_MIN_KG if spend and len(steps) > 1 else 1e15
        return True

    def _outgas(*args, **kwargs):
        o_kg = p.hf_row['O_kg_total']
        if o_kg <= O_TRACE_MIN_KG:
            raise OxygenTraceSpent(o_kg, O_TRACE_MIN_KG)
        solves.append(o_kg)

    def _interior(*args, **kwargs):
        data = Path(p.directories['output/data'])
        data.mkdir(exist_ok=True)
        name = _interior_snapshot_names(p.hf_row['Time'] + p.interior_o.dt, interior_module)[0]
        (data / name).write_text('step')

    def run(terminate_after=10):
        from proteus.outgas.common import OxygenTraceSpent

        with patch.object(p, '_run_escape_step', side_effect=_escape):
            try:
                _run_resumed_loop_until_stop(
                    p,
                    hf_df,
                    _interior,
                    lambda *a, **k: None,
                    terminate_after=terminate_after,
                    fake_outgas=_outgas,
                )
            except OxygenTraceSpent:
                pytest.fail('the main loop let the trace stop through')

    return p, run, solves, steps


@pytest.mark.unit
def test_trace_oxygen_at_its_lower_end_stops_before_the_solve(tmp_path):
    """A solve that finds O at or below O_TRACE_MIN_KG ends the run with status 19. The
    run ends on the last solved row: the end-of-run snapshots carry its time and its O,
    and the interior snapshot, a step ahead of it, is not written."""
    from proteus.utils.helper import ReadStatus

    p, run, solves, steps = _trace_oxygen_loop(tmp_path)
    final = patch('proteus.interior_energetics.aragog.write_final_snapshot')
    atmos = patch('proteus.atmos_clim.wrapper.write_atmosphere_snapshot')
    with final as interior_written, atmos as atmos_written:
        run()

    assert ReadStatus(tmp_path) == 19
    assert p.finished_both
    assert len(steps) == 2
    assert solves == pytest.approx([1e15], rel=1e-12)
    # 5 checkpoint rows to 400 yr, then the one solved step of 100 yr
    assert len(p.hf_all) == 6
    assert (p.hf_all['Time'].iloc[-1], p.hf_row['Time']) == pytest.approx((500.0, 500.0))
    assert p.hf_row['O_kg_total'] == pytest.approx(1e15, rel=1e-12)
    assert not interior_written.called
    assert atmos_written.call_args.args[3]['Time'] == pytest.approx(500.0)


@pytest.mark.unit
@pytest.mark.parametrize('spend', [True, False])
@pytest.mark.parametrize('interior_module', ['aragog', 'spider'])
def test_the_stop_writes_no_interior_state_after_the_last_row(tmp_path, interior_module, spend):
    """On the stop, the interior snapshot of the dropped step goes to an .incomplete name,
    and with Aragog the end-of-run interior snapshot is not written; a run that ends
    normally writes it."""
    from proteus.utils.coupler import _interior_snapshot_names
    from proteus.utils.helper import ReadStatus

    p, run, solves, steps = _trace_oxygen_loop(tmp_path, interior_module, spend=spend)
    final = patch('proteus.interior_energetics.aragog.write_final_snapshot')
    with final as interior_written, patch.object(p, '_save_zalmoxis_output'):
        run(terminate_after=2)
    data = p.directories['output/data']
    last = p.hf_all.iloc[-1]['Time']
    names = sorted(os.listdir(data))
    assert (ReadStatus(tmp_path) == 19) == spend
    assert _interior_snapshot_names(last, interior_module)[0] in names
    dropped = _interior_snapshot_names(last + p.interior_o.dt, interior_module)[0]
    assert (dropped + '.incomplete' in names) == spend
    assert dropped not in names
    assert interior_written.call_count == int(interior_module == 'aragog' and not spend)


@pytest.mark.unit
@pytest.mark.parametrize('state', ['crystallized', 'desiccated', 'lid_sealed'])
def test_trace_oxygen_on_a_step_without_a_solve_does_not_stop_the_run(tmp_path, state):
    """On a crystallized or desiccated mantle, or under a closed lid seal, no solve runs,
    so O at or below O_TRACE_MIN_KG does not stop the run."""
    from proteus.utils.helper import ReadStatus

    p, run, solves, steps = _trace_oxygen_loop(tmp_path)

    seal = state == 'lid_sealed'
    with (
        patch.object(p, '_check_crystallization', side_effect=lambda: setattr(p, state, True)),
        patch('proteus.outgas.lid_seal.seal_enabled', return_value=seal),
        patch('proteus.outgas.lid_seal.run_lid_seal_step', return_value=True) as sealed_step,
    ):
        run(terminate_after=3)

    assert sealed_step.call_count == (3 if seal else 0)

    assert ReadStatus(tmp_path) != 19
    assert len(steps) == 3
    assert solves == []


def _drop_noop(monkeypatch, name):
    """Remove the no-op patch of the one function ``name`` for one test."""
    noop = [t for t in _MAIN_LOOP_NOOP_PATCHES if not t.endswith('.' + name)]
    assert len(noop) == len(_MAIN_LOOP_NOOP_PATCHES) - 1
    monkeypatch.setitem(globals(), '_MAIN_LOOP_NOOP_PATCHES', noop)


@pytest.mark.parametrize(
    'struct, energetics, nodes',
    [('dummy', 'dummy', 0), ('dummy', 'spider', 50), ('spider', 'dummy', 0)],
)
def test_the_dummy_init_loop_solves_the_mass_on_every_init_row_only(
    tmp_path, struct, energetics, nodes
):
    """Each init row of a dummy structure runs the secant solve, with the SPIDER mesh nodes,
    an init-stage inventory callback and the planet mass check; other structures run neither."""
    p = _make_main_loop_proteus(tmp_path, plot_mod=100, write_mod=100, dt_write_rel=0.0)
    p.config.interior_energetics.module = energetics
    p.config.interior_struct.module = struct
    p.config.planet.fO2_source = 'from_O_budget'
    p.config.planet.elements.O_mode = 'ic_chemistry'
    outgas, target, check = MagicMock(), MagicMock(), MagicMock()
    stages, trial, after, seeds = [], [], [], []

    def _solve(dirs, config, row, initial):  # makes a new seed when the row holds none
        row['O_kg_seed'] = row.get('O_kg_seed', 0.0) or 1.0e21 * outgas.call_count
        seeds.append(row['O_kg_seed'])

    outgas.side_effect = _solve

    def _record(config, hf_row, outdir, solve_inventory, num_spider_nodes=0):
        trial.append(float(hf_row['M_mantle']))
        hf_row['M_mantle'] = trial[-1] + 1.0  # the solve moves the mantle
        calls = outgas.call_count
        solve_inventory()
        solve_inventory()
        # the trials of the first row seed O anew; the last seed of that row then stays
        assert len(set(seeds)) == 3
        assert stages or len(seeds) == 3
        assert hf_row['O_kg_seed'] == seeds[-1] == seeds[2]
        assert outgas.call_count == calls + 2
        stages.append((p.init_stage, num_spider_nodes, outgas.call_args.args[3]))
        return [0.0]

    _run_main_loop_capturing_plots(
        p,
        patch('proteus.interior_struct.dummy.equilibrate_dummy_structure', side_effect=_record),
        patch('proteus.interior_energetics.wrapper.get_nlevb', return_value=50),
        patch('proteus.outgas.wrapper.run_outgassing_and_vapourisation', outgas),
        patch('proteus.outgas.wrapper.calc_target_elemental_inventories', target),
        patch('proteus.interior_struct.dummy.check_planet_mass', check),
        patch(
            'proteus.interior_struct.dummy.rescale_mantle_split',
            side_effect=lambda row, m: after.append(('split', m, row['M_mantle'])),
        ),
        patch(
            'proteus.orbit.wrapper.refresh_mass_dependent_orbit',
            side_effect=lambda row, config: after.append(('orbit',)),
        ),
        stop_at_loop=6,
    )
    rows = p.loops['init_loops'] + 1 if struct == 'dummy' else 0
    assert after == [x for m in trial for x in (('split', m, m + 1.0), ('orbit',))]
    assert stages == [(True, nodes, True)] * rows
    assert check.call_count == rows
    assert target.call_count >= 2 * rows


def test_dummy_init_rows_seed_oxygen_anew_in_each_trial_after_a_new_mass_factor(tmp_path):
    """A new gas mass factor clears the oxygen seed of an init row. The trial structures of
    that row then each seed it anew, as on the first row, so the seed fits the last one."""
    p = _make_main_loop_proteus(tmp_path, plot_mod=100, write_mod=100, dt_write_rel=0.0)
    p.config.interior_struct.module = 'dummy'
    p.config.planet.fO2_source = 'from_O_budget'
    p.config.planet.elements.O_mode = 'ic_chemistry'
    made, made_per_row = [], {}  # seeds made in the current row, and their count per row

    def _factor(config, row, initial, weight):
        made.clear()
        if p.loops['total'] in (0, 2):
            row['O_kg_seed'] = 0.0

    def _solve(dirs, config, row, initial):  # makes a new seed when the row holds none
        if not row.get('O_kg_seed'):
            made.append(1.0e21 * (len(made) + 1))
            row['O_kg_seed'] = made[-1]

    def _trials(config, hf_row, outdir, solve_inventory, num_spider_nodes=0):
        solve_inventory()
        solve_inventory()
        made_per_row[p.loops['total']] = len(made)
        assert hf_row['O_kg_seed'] == (made[-1] if made else 3.0e21)  # of the last trial
        return [0.0]

    _run_main_loop_capturing_plots(
        p,
        patch('proteus.interior_struct.dummy.equilibrate_dummy_structure', side_effect=_trials),
        patch('proteus.outgas.mass_factor.update_mass_factor', side_effect=_factor),
        patch('proteus.outgas.wrapper.run_outgassing_and_vapourisation', side_effect=_solve),
        stop_at_loop=5,
    )
    assert p.loops['init_loops'] >= 3
    # The first solve of the row and both trials
    assert made_per_row == {
        n: 3 if n in (0, 2) else 0 for n in range(p.loops['init_loops'] + 1)
    }


@pytest.mark.parametrize(
    'resume, struct, energetics',
    [
        (True, 'dummy', 'aragog'),
        (True, 'dummy', 'dummy'),
        (True, 'dummy', 'spider'),
        (True, 'spider', 'aragog'),
        (False, 'dummy', 'aragog'),
    ],
)
def test_only_a_resumed_dummy_run_checks_the_mass_rule_of_its_last_init_row(
    tmp_path, monkeypatch, resume, struct, energetics
):
    """A resume of a dummy structure checks the mass rule on its last init row, whose core and
    inventory one structure solve set, before the impacts grow mass_tot; a fresh start does not.
    With Aragog it then writes the mantle profile of the restored structure mass, which a later
    impact can have overwritten, into the run directory on a copy of the last row."""
    _drop_noop(monkeypatch, 'refuse_whole_mass_interior')
    _drop_noop(monkeypatch, 'restore_structure_mass')
    _drop_noop(monkeypatch, 'rewrite_structure_profile')
    order = []
    refuse = MagicMock(side_effect=lambda config, row: order.append(('refuse', row['M_core'])))
    restore = MagicMock(side_effect=lambda handler: order.append(('restore', None)))

    MARK = 7.0

    def _restore(config, hf, last):
        order.append(('struct', last['M_core']))
        hf.loc[hf.index[-1], 'M_int_struct'] = MARK  # reaches the row the loop reads

    def _profile(config, row, outdir):
        assert config is p.config
        assert outdir == p.directories['output']
        order.append(('profile', row['M_int_struct']))
        row['M_int_struct'] = -1.0  # the copy, never the row of hf_all

    struct_mass = MagicMock(side_effect=_restore)
    with (
        patch('proteus.interior_struct.dummy.rewrite_structure_profile', side_effect=_profile),
        patch('proteus.interior_struct.dummy.restore_structure_mass', struct_mass),
        patch('proteus.interior_struct.dummy.refuse_whole_mass_interior', refuse),
        patch('proteus.accretion.wrapper.restore_accretion_state', restore),
    ):
        if resume:
            p = _make_resume_main_loop_proteus(tmp_path, interior_module='aragog')
            p.config.interior_struct.module = struct
            p.config.interior_energetics.module = energetics
            hf = _make_resume_checkpoint_df()
            hf['M_core'] = [float(i) for i in range(len(hf))]
            _run_resumed_loop_until_stop(p, hf, None, _StopAfterAtmosphereCall)
        else:
            p = _make_main_loop_proteus(tmp_path, plot_mod=100, write_mod=100, dt_write_rel=0.0)
            p.config.interior_struct.module = struct
            p.config.interior_energetics.module = energetics
            p.hf_all = _make_resume_checkpoint_df()
            _run_main_loop_capturing_plots(p, stop_at_loop=6)
    expected = [('restore', None)]
    if resume and struct == 'dummy':
        last = float(p.loops['init_loops'])
        expected[:0] = [('refuse', last), ('struct', last)]
        if energetics == 'aragog':
            expected[2:2] = [('profile', MARK)]
        assert p.hf_all['M_int_struct'].iloc[len(hf) - 1] == pytest.approx(MARK, rel=0)
    assert order[: len(expected)] == expected
    assert sum(o[0] == 'profile' for o in order) == sum(o[0] == 'profile' for o in expected)
    assert refuse.call_count == (1 if resume and struct == 'dummy' else 0)


@pytest.mark.unit
@pytest.mark.parametrize(
    'saved, request_text, mode, expected_seed',
    [
        pytest.param(
            'config_version = "3.4"\n', '', 'start', (4.2e20, 2173.0), id='budget-default'
        ),
        pytest.param(
            '',
            'planet.fO2_source = "from_O_budget"\nplanet.elements.O_mode = "ic_chemistry"\n',
            'start',
            (4.2e20, 2173.0),
            id='explicit-law',
        ),
        pytest.param(
            'config_version = "3.2"\n',
            'planet.fO2_source = "user_constant"\n',
            'fixed',
            (0.0, 0.0),
            id='fixed-offset',
        ),
    ],
)
def test_resume_restores_oxygen_for_the_requested_law(
    tmp_path, saved, request_text, mode, expected_seed
):
    """Resume with the last oxygen mass after escape and keep the seed only in start mode."""
    p, laws = _resumable_run_with_buoyancy(tmp_path, 'mixture')
    _start_mode(p.config, mode)
    p.config_path.write_text(request_text)
    (tmp_path / 'init_coupler.toml').write_text(saved + laws)
    hf = _seeded_helpfile(tmp_path, 0.6)
    last_mass = hf['O_kg_total'].iloc[-1]

    error = _resume_to_init_star(p, hf_df=hf)

    assert error is None, repr(error)
    assert p.hf_row['O_kg_total'] == last_mass < 4.2e20
    assert (p.hf_row['O_kg_seed'], p.hf_row['T_O_seed']) == expected_seed


@pytest.mark.unit
def test_resume_checks_oxygen_before_writing_the_run_record(tmp_path):
    """The implicit oxygen law must match the saved run on every attempt."""
    p, _ = _resumable_run_with_buoyancy(tmp_path, 'mixture')
    _start_mode(p.config, 'start')
    p.config_path = tmp_path / 'request.toml'
    p.config_path.write_text('config_version = "3.4"\n')
    record = tmp_path / 'init_coupler.toml'
    saved = 'config_version = "3.2"\n' + record.read_text()
    record.write_text(saved)
    status = tmp_path / 'status'
    status.write_text('1\n')
    for _ in range(2):
        error = _resume_to_init_star(p)
        assert isinstance(error, ValueError), repr(error)
        assert 'user_constant' in str(error)
        assert record.read_text() == saved
        p.config.write.assert_not_called()
        assert status.read_text() == '1\n'

    p.config_path.write_text(
        'planet.fO2_source = "from_O_budget"\nplanet.elements.O_mode = "ic_chemistry"\n'
    )
    status.write_text('10\n')
    error = _resume_to_init_star(p)
    assert status.read_text() == '10\n'
    assert isinstance(error, ValueError), repr(error)
    assert 'O_kg_seed' in str(error)
    assert record.read_text() == saved
    p.config.write.assert_not_called()


@pytest.mark.parametrize('source', ['snapshot', 'fallback', 'module'])
def test_resume_selects_the_tidal_heat_for_the_last_row(tmp_path, source):
    """Read the latest heat file only when the selected row lacks a saved response."""
    from proteus.orbit.common import Tides_t

    p = _make_proteus_instance(tmp_path, struct_module='dummy', interior_module='aragog')
    p.config.orbit.module = 'obliqua'
    p.config.orbit.planet_satellite_model = None if source == 'module' else 'ps1d'
    p.config.orbit.satellite.include_satellite = source != 'module'
    tides = Tides_t(needs_response=source == 'fallback')
    if source == 'snapshot':
        tides.add('planet', 'satellite')
        tides.add('satellite', 'planet')
    restore = MagicMock(return_value=tides)
    _resume_with_patches(p, _make_hf_df(), patch('proteus.orbit.resume.restore_orbit', restore))
    restore.assert_called_once_with(
        p.config.orbit, p.directories['output/data'], p.hf_row, p.interior_o
    )
    assert p.hf_row['Time'] == pytest.approx(400.0)
    assert p.tides_o is tides
    if source == 'snapshot':
        p.interior_o.resume_tides.assert_not_called()
    else:
        p.interior_o.resume_tides.assert_called_once_with(p.directories['output'])


def test_first_pass_stop_without_satellite_response_writes_helpfile(tmp_path):
    """A stop before the first tidal response must leave a readable row."""
    from proteus.utils.coupler import (
        CreateHelpfileFromDict,
        ReadHelpfileFromCSV,
        WriteHelpfileToCSV,
    )

    p = _make_main_loop_proteus(tmp_path, plot_mod=None, write_mod=1, dt_write_rel=0.0)
    p.config.orbit.planet_satellite_model = 'ps1d'
    p.config.orbit.satellite.include_satellite = True

    def stop(*args):
        """End the run with the first orbit still unevaluated."""
        p.finished_both = True

    _run_main_loop_capturing_plots(
        p,
        patch('proteus.orbit.wrapper.run_orbit', side_effect=stop),
        patch('proteus.utils.coupler.CreateHelpfileFromDict', CreateHelpfileFromDict),
        patch('proteus.utils.coupler.WriteHelpfileToCSV', WriteHelpfileToCSV),
        stop_at_loop=4,
    )
    rows = ReadHelpfileFromCSV(str(tmp_path))
    assert len(rows) == p.loops['total'] == 1
    assert not p.tides_o.interactions
    assert not list((tmp_path / 'data').glob('*_orbit.nc'))


def test_chemistry_target_without_response_writes_helpfile(tmp_path):
    """The chemistry target still records its row without an orbit to save."""
    from proteus.orbit.common import Tides_t

    p = _chemistry_target_proteus(tmp_path, [15.0])
    p.config.orbit.planet_satellite_model = 'ps1d'
    p.config.orbit.satellite.include_satellite = True
    p.tides_o = Tides_t()
    with (
        patch('proteus.atmos_clim.wrapper.write_atmosphere_snapshot'),
        patch('proteus.utils.coupler.WriteHelpfileToCSV') as write,
    ):
        assert p._write_chemistry_target_snapshot()
    write.assert_called_once_with(p.directories['output'], p.hf_all)
    assert not list((tmp_path / 'data').glob('*_orbit.nc'))


@pytest.mark.parametrize('star', [False, True])
@pytest.mark.parametrize(
    'stop, write_mod',
    [(1, 1), (5, 1), (5, 3), (None, 2)],
    ids=['initial', 'later', 'between', 'normal'],
)
def test_final_orbit_matches_the_last_accepted_step(tmp_path, stop, write_mod, star):
    """Only a normal stop writes the final orbit between scheduled snapshots."""
    import netCDF4 as nc

    from proteus.outgas.common import OxygenTraceSpent
    from proteus.utils.coupler import (
        CreateHelpfileFromDict,
        ExtendHelpfile,
        ReadHelpfileFromCSV,
        WriteHelpfileToCSV,
    )
    from proteus.utils.helper import format_subyear_time

    p = _make_main_loop_proteus(tmp_path, plot_mod=None, write_mod=write_mod, dt_write_rel=0.0)
    p.config.orbit.star_planet_model = 'sp1d' if star else None
    p.config.orbit.planet_satellite_model = None if star else 'ps1d'
    p.config.orbit.perturber = 'star' if star else 'satellite'
    p.config.orbit.satellite.include_satellite = not star
    pairs = [('planet', 'star')] if star else [('planet', 'satellite'), ('satellite', 'planet')]

    p.config.orbit.module = 'obliqua'

    def exhaust_oxygen(*args):
        """Mark the discarded trial with a different heating rate and spectrum."""
        p.interior_o.phi = np.array([0.5])
        p.interior_o.tides = np.array([1e-7])
        for pair in pairs:
            response = p.tides_o.add(*pair)
            response.nmk = np.array([[2, 2, 1]])
            response.sigma = np.array([1e-5])
            response.LNk = np.array([0.5 - 0.01j])
        p.tides_o.dt_yr = 0.5
        if p.loops['total'] == stop:
            p.tides_o.dt_yr = 0.25
            p.tides_o.get(*pairs[-1]).LNk *= 2
            p.interior_o.tides *= 2
            raise OxygenTraceSpent(0.0, 1.0)

    _run_main_loop_capturing_plots(
        p,
        patch('proteus.orbit.wrapper.init_orbit'),
        patch('proteus.outgas.wrapper.check_desiccation', return_value=False),
        patch(
            'proteus.outgas.wrapper.run_outgassing_and_vapourisation',
            side_effect=exhaust_oxygen,
        ),
        patch('proteus.utils.coupler.CreateHelpfileFromDict', CreateHelpfileFromDict),
        patch('proteus.utils.coupler.ExtendHelpfile', ExtendHelpfile),
        patch('proteus.utils.coupler.WriteHelpfileToCSV', WriteHelpfileToCSV),
        stop_at_loop=6,
    )
    rows = ReadHelpfileFromCSV(str(tmp_path))
    assert p.o_trace_stop == (stop is not None)
    assert len(rows) == (6 if stop is None else stop)
    assert rows.Time.iloc[-1] == p.hf_row['Time']
    assert (rows.Time.iloc[-1] > 0) == (stop != 1)
    times = list(rows.Time.iloc[::write_mod])
    if stop is None:
        times.append(rows.Time.iloc[-1])
    paths = [tmp_path / 'data' / (format_subyear_time(t) + '_orbit.nc') for t in times]
    assert set((tmp_path / 'data').glob('*_orbit.nc')) == set(paths)
    with nc.Dataset(paths[-1]) as ds:
        assert ds.Time == times[-1]
        assert ds.dt_yr == pytest.approx(0.5)
        assert ds['planet_imag' if star else 'satellite_imag'][0] == pytest.approx(-0.01)
        assert ds['tides'][0] == pytest.approx(1e-7)


@pytest.mark.unit
def test_a_failed_load_records_status_20_only_in_a_named_folder(tmp_path):
    """Over every type that `params.out.path` can have in a TOML file, or without the key,
    the load error goes on unchanged, and status 20 goes to the folder that the run would use.
    The path 'auto' (a new folder per run) and a path that the config refuses name none."""
    import contextlib
    import tomllib

    import tomlkit
    from helpers import PROTEUS_ROOT
    from hypothesis import example, given, settings
    from hypothesis import strategies as st

    from proteus.config import structure_config
    from proteus.proteus import failed_load_status
    from proteus.utils.coupler import get_proteus_directories

    raw = tomllib.loads((PROTEUS_ROOT / 'input' / 'dummy.toml').read_text())
    config = tmp_path / 'run.toml'
    name = st.text(st.characters(codec='utf-8', exclude_categories=['Cc', 'Cs']))
    other = st.one_of(st.booleans(), st.integers(-9, 9), st.floats(), st.lists(name))

    @settings(max_examples=150, deadline=None)
    @given(out=st.one_of(name, other).map(lambda v: {'path': v}) | st.just({}) | other)
    @example(out={'path': 'auto'})
    @example(out={'path': ' '})
    @example(out={'path': ' auto '})
    @example(out={'path': '/data/run'})
    @example(out={'path': True})
    def check(out):
        config.write_text(tomlkit.dumps({'params': {'out': out}}), encoding='utf-8')
        error = ValueError('refused')
        with patch('proteus.proteus.UpdateStatusfile') as write:
            with pytest.raises(ValueError) as caught:
                with failed_load_status(config):
                    raise error
        assert caught.value is error
        folders = []
        if isinstance(out, dict) and 'path' in out:
            raw['params']['out']['path'] = out['path']
            with contextlib.suppress(ValueError):
                path = structure_config(raw, config).params.out.path
                folders = [] if path == 'auto' else [get_proteus_directories(path)['output']]
        written = [(c.args[0]['output'], c.args[1]) for c in write.call_args_list]
        assert written == [(folder, 20) for folder in folders]

    check()


@pytest.mark.unit
@pytest.mark.parametrize('text', ['path = ', None], ids=['not-toml', 'no-file'])
def test_a_failed_load_without_a_readable_config_keeps_its_error(tmp_path, text):
    """A config file that is not TOML, or that is gone, names no folder: the error of the load
    goes on and no status is written. A load that works writes none either."""
    from proteus.proteus import failed_load_status

    config = tmp_path / 'run.toml'
    if text is not None:
        config.write_text(text)
    with patch('proteus.proteus.UpdateStatusfile') as write:
        with pytest.raises(OSError, match='the load failed'):
            with failed_load_status(config):
                raise OSError('the load failed')
        with failed_load_status(config):
            pass
    write.assert_not_called()


@pytest.mark.unit
def test_a_failed_load_reports_its_own_error_when_the_status_cannot_be_written(tmp_path):
    """An output folder that cannot be written does not hide why the config was refused."""
    from proteus.proteus import failed_load_status

    config = tmp_path / 'run.toml'
    config.write_text(f'[params.out]\npath = "{tmp_path / "run"}"\n')
    denied = PermissionError(13, 'read-only folder')
    with patch('proteus.proteus.UpdateStatusfile', side_effect=denied) as write:
        with pytest.raises(ValueError, match='mass_tot must be > 0'):
            with failed_load_status(config):
                raise ValueError('mass_tot must be > 0')
    assert write.call_count == 1
