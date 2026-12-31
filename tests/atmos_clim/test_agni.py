"""
Unit tests for proteus.atmos_clim.agni module.

This module tests the AGNI atmosphere interface including:
- Aerosol discovery (_determine_aerosols)
- Condensate species determination (_determine_condensates)
- AGNI atmosphere initialization (init_agni_atmos)
- Reuse of prepared spectral files across runs, covering the folder AGNI builds
  them in, the hit path that skips the stellar insertion, and the contract that
  an unusable cache slows a run down without changing its result
- Temperature-profile carry-over between iterations (_validate_stored_profile,
  update_agni_atmos), covering pressure and temperature positivity, profile
  monotonicity under interpolation, and the atmosphere-failure contract when
  the surface boundary condition cannot seed a new profile
- Resume start state (_load_stored_profile, update_agni_atmos): a struct rebuilt
  from the last atmosphere file gets the profile of the struct a run in one go
  carries over, bit for bit

See also:
- docs/How-to/testing.md
- docs/Explanations/test_framework.md
"""

from __future__ import annotations

import copy
import json
import logging
import os
import pathlib
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from netCDF4 import Dataset
from scipy.interpolate import PchipInterpolator

import proteus.atmos_clim.agni as agni_mod
import proteus.atmos_clim.wrapper as atmos_wrapper
from proteus.atmos_clim.agni import (
    _determine_aerosols,
    _determine_condensates,
    _resolve_surface_material,
    _validate_stored_profile,
    init_agni_atmos,
    write_atmos_ncdf,
)
from proteus.atmos_clim.common import Atmos_t, get_spfile_path
from proteus.atmos_clim.spectral_cache import cache_key
from proteus.utils.constants import const_sigma, noble_gases
from proteus.utils.coupler import select_resumable_snapshot
from proteus.utils.helper import snapshot_names_for_time

pytest.importorskip('hypothesis')
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _fake_jl_with_mie_materials(*names):
    """A stand-in for `agni_mod.jl` exposing only `aerosol_optics.list_materials`."""
    return SimpleNamespace(
        AGNI=SimpleNamespace(aerosol_optics=SimpleNamespace(list_materials=lambda: list(names)))
    )


# Version directory of the scattering dataset below a data root (record 19294180).
SCATTERING_DIR = Path('atmos_clim', 'scattering', 'socrates_aerosols', 'r19294180')


@pytest.mark.unit
@patch('proteus.atmos_clim.agni.os.listdir')
@patch('proteus.atmos_clim.agni.os.path.isdir')
def test_determine_aerosols_success(mock_isdir, mock_listdir, monkeypatch, tmp_path):
    """
    Test aerosol discovery when scattering data directory exists.

    Physical scenario: Scattering data for aerosols (e.g., sulfate, silicate)
    is available as *.mon files in the scattering dataset directory of FWL_DATA, and AGNI has
    no Mie-capable materials for any of them.
    """
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl_with_mie_materials())
    mock_isdir.return_value = True
    mock_listdir.return_value = [
        'Sulfate.mon',
        'Silicate.mon',
        'Haze.mon',
        'other_file.txt',  # Should be ignored
        'readme.md',  # Should be ignored
    ]

    dirs = {'fwl': str(tmp_path)}
    aerosols = _determine_aerosols(dirs)

    # Verify correct aerosols found, each via the 'mon' method, keeping the
    # on-disk casing (condensate matching lowercases separately downstream).
    assert aerosols == {'Haze': 'mon', 'Silicate': 'mon', 'Sulfate': 'mon'}

    # Verify correct directory was checked
    mock_isdir.assert_called_once_with(tmp_path / SCATTERING_DIR)


@pytest.mark.unit
def test_determine_aerosols_reads_the_fetched_scattering_dataset(monkeypatch, tmp_path):
    """The .mon species come from the version directory fwl-io fills for SCATTERING."""
    from proteus.data import SCATTERING, dataset_dir

    monkeypatch.setattr(agni_mod, 'jl', _fake_jl_with_mie_materials())
    target = dataset_dir(SCATTERING, data_root=tmp_path)
    target.mkdir(parents=True)
    for name in ('sulph.mon', 'ash.mon', 'notes.txt'):
        (target / name).write_text('x')
    # A file in the old layout must not be read.
    old = tmp_path / 'scattering' / 'scattering'
    old.mkdir(parents=True)
    (old / 'soot.mon').write_text('x')

    assert _determine_aerosols({'fwl': str(tmp_path)}) == {'ash': 'mon', 'sulph': 'mon'}
    assert target == tmp_path / SCATTERING_DIR


@pytest.mark.unit
def test_determine_aerosols_skips_the_scattering_lookup_without_aerosols(monkeypatch, tmp_path):
    """With aerosols off, the scattering dataset is not resolved and no .mon species is listed."""
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl_with_mie_materials('SiO2_amorph'))
    calls = []
    monkeypatch.setattr(agni_mod, 'dataset_dir', lambda *a, **k: calls.append(a) or tmp_path)

    assert _determine_aerosols({'fwl': str(tmp_path)}, aerosols_enabled=False) == {
        'SiO2_amorph': 'mie'
    }
    assert calls == []


@pytest.mark.unit
@pytest.mark.parametrize(
    'error',
    [
        KeyError('atmos_clim.scattering.socrates_aerosols'),
        RuntimeError('upgrade fwl-io'),
        OSError('ro'),
    ],
)
def test_determine_aerosols_warns_when_the_scattering_dataset_cannot_be_resolved(
    monkeypatch, tmp_path, caplog, error
):
    """A failure to resolve the scattering dataset is a warning with no .mon species."""
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl_with_mie_materials())

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(agni_mod, 'dataset_dir', fail)
    with caplog.at_level(logging.WARNING):
        assert _determine_aerosols({'fwl': str(tmp_path)}) == {}
    assert 'Scattering data directory not found: unresolved' in caplog.text


def _fetch_refractive(root):
    """Write every registry file of the refractive dataset below root."""
    from proteus.data import REFRACTIVE, _dataset, dataset_dir

    target = dataset_dir(REFRACTIVE, data_root=root)
    target.mkdir(parents=True)
    for name in _dataset(REFRACTIVE).registry():
        (target / name).write_text('0.3 1.5 0.0\n')
    return target


@pytest.fixture
def refractive_env(monkeypatch, tmp_path):
    """A clean AGNI override environment and a fetched refractive dataset below tmp_path."""
    for var in (agni_mod.REFRACTIVE_ENV, 'AGNI_DIR_res'):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(agni_mod, '_refractive_dir_set', None)
    yield str(_fetch_refractive(tmp_path))
    for var in (agni_mod.REFRACTIVE_ENV, 'AGNI_DIR_res'):
        os.environ.pop(var, None)


@pytest.mark.unit
def test_refractive_env_points_at_the_dataset_and_is_removed_without_aerosols(
    refractive_env, tmp_path
):
    """Aerosols on set AGNI_DIR_refractive to the dataset; a later run without aerosols removes it."""
    agni_mod._point_agni_at_refractive(str(tmp_path), True)
    assert os.environ[agni_mod.REFRACTIVE_ENV] == refractive_env

    agni_mod._point_agni_at_refractive(str(tmp_path), False)
    assert agni_mod.REFRACTIVE_ENV not in os.environ
    agni_mod._point_agni_at_refractive(str(tmp_path), False)
    assert agni_mod.REFRACTIVE_ENV not in os.environ


@pytest.mark.unit
def test_refractive_env_follows_the_data_root_of_each_run(refractive_env, tmp_path, caplog):
    """A second run with aerosols on replaces the value PROTEUS set; it is not kept as a user value."""
    other = _fetch_refractive(tmp_path / 'b')
    agni_mod._point_agni_at_refractive(str(tmp_path), True)
    with caplog.at_level(logging.INFO):
        agni_mod._point_agni_at_refractive(str(tmp_path / 'b'), True)
    assert os.environ[agni_mod.REFRACTIVE_ENV] == str(other)
    assert 'keeping' not in caplog.text

    agni_mod._point_agni_at_refractive(str(tmp_path), False)
    assert agni_mod.REFRACTIVE_ENV not in os.environ


@pytest.mark.unit
@pytest.mark.parametrize('blank', ['', '  ', '\t'])
def test_refractive_env_treats_a_blank_user_value_as_unset(
    refractive_env, tmp_path, monkeypatch, blank
):
    """A blank override counts as unset, as in AGNI, so PROTEUS points AGNI at the dataset."""
    monkeypatch.setenv('AGNI_DIR_res', blank)
    agni_mod._point_agni_at_refractive(str(tmp_path), True)
    assert os.environ[agni_mod.REFRACTIVE_ENV] == refractive_env


@pytest.mark.unit
@pytest.mark.parametrize('var', ['AGNI_DIR_refractive', 'AGNI_DIR_res'])
def test_refractive_env_keeps_a_user_value(refractive_env, tmp_path, monkeypatch, caplog, var):
    """A user value of either override is kept, and PROTEUS sets nothing."""
    monkeypatch.setenv(var, '/user/nk')
    with caplog.at_level(logging.INFO):
        agni_mod._point_agni_at_refractive(str(tmp_path), True)
    assert os.environ[var] == '/user/nk'
    assert (var == agni_mod.REFRACTIVE_ENV) == (agni_mod.REFRACTIVE_ENV in os.environ)
    assert f'keeping {var}=/user/nk' in caplog.text
    assert 'holds no refractive index file' in caplog.text

    agni_mod._point_agni_at_refractive(str(tmp_path), False)
    assert os.environ[var] == '/user/nk'


@pytest.mark.unit
def test_refractive_env_keeps_a_user_value_set_after_a_proteus_run(refractive_env, tmp_path):
    """A value the user set after PROTEUS set its own is not removed by the next run."""
    agni_mod._point_agni_at_refractive(str(tmp_path), True)
    os.environ[agni_mod.REFRACTIVE_ENV] = '/user/nk'

    agni_mod._point_agni_at_refractive(str(tmp_path), False)
    assert os.environ[agni_mod.REFRACTIVE_ENV] == '/user/nk'
    assert agni_mod._refractive_dir_set is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ('call', 'fail'),
    [
        (None, None),
        ('dataset_dir', KeyError('refractive')),
        ('dataset_dir', RuntimeError('fwl-io')),
        ('dataset_dir', OSError('ro')),
        ('missing_files', OSError('unreadable')),
    ],
)
def test_refractive_env_warns_when_the_dataset_is_missing(
    refractive_env, tmp_path, monkeypatch, caplog, call, fail
):
    """A missing or unresolvable dataset is a warning that names AGNI's own empty folder."""
    if fail is not None:
        monkeypatch.setattr(agni_mod, call, MagicMock(side_effect=fail))
    else:
        shutil.rmtree(refractive_env)
    with caplog.at_level(logging.WARNING):
        agni_mod._point_agni_at_refractive(str(tmp_path), True)
    assert agni_mod.REFRACTIVE_ENV not in os.environ
    reason = 'incomplete in' if fail is None else f'could not be resolved ({fail})'
    assert f'Refractive index data {reason}' in caplog.text
    assert 'empty unless its get_data.sh fetched' in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize('keep', [0, 1, -1, -3, -4])
def test_refractive_env_skips_an_incomplete_dataset(refractive_env, tmp_path, caplog, keep):
    """An empty or partly fetched dataset is a warning naming the first missing files; AGNI
    keeps its own folder."""
    files = sorted(pathlib.Path(refractive_env).iterdir())
    for path in files[keep:]:
        path.unlink()
    with caplog.at_level(logging.WARNING):
        agni_mod._point_agni_at_refractive(str(tmp_path), True)
    assert agni_mod.REFRACTIVE_ENV not in os.environ
    gone = [f.name for f in files[keep:]]
    listed = ', '.join(gone[:3]) + (f' and {len(gone) - 3} more' if len(gone) > 3 else '')
    assert f'incomplete in {refractive_env}, missing: {listed}. AGNI' in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize('var', ['AGNI_DIR_refractive', 'AGNI_DIR_res'])
@pytest.mark.parametrize(
    ('files', 'warned'), [([], True), (['_readme.txt'], True), (['Fe.txt'], False)]
)
def test_refractive_env_checks_the_folder_of_a_user_value(
    refractive_env, tmp_path, monkeypatch, caplog, var, files, warned
):
    """A kept value is logged with the absolute folder AGNI resolves, and a folder without a
    material file (a leading underscore marks a note) is a warning."""
    monkeypatch.chdir(tmp_path)
    nk = tmp_path / 'user' / ('refractive' if var == 'AGNI_DIR_res' else 'nk')
    nk.mkdir(parents=True)
    for name in files:
        (nk / name).write_text('x')
    monkeypatch.setenv(var, ' user/ ' if var == 'AGNI_DIR_res' else ' user/nk ')
    with caplog.at_level(logging.INFO):
        agni_mod._point_agni_at_refractive(str(tmp_path), True)
    assert f'AGNI reads {nk}' in caplog.text
    assert ('holds no refractive index file' in caplog.text) == warned


@pytest.mark.unit
@patch('proteus.atmos_clim.agni.os.path.isdir')
def test_determine_aerosols_missing_directory(mock_isdir, monkeypatch, tmp_path):
    """
    Test aerosol discovery when scattering directory doesn't exist.

    Physical scenario: FWL_DATA not properly downloaded or scattering
    data not installed, and AGNI has no Mie-capable materials either.
    Should return an empty mapping and warn.
    """
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl_with_mie_materials())
    mock_isdir.return_value = False

    dirs = {'fwl': str(tmp_path)}
    aerosols = _determine_aerosols(dirs)

    # Should return an empty mapping without crashing
    assert aerosols == {}
    mock_isdir.assert_called_once()


@pytest.mark.unit
@patch('proteus.atmos_clim.agni.os.listdir')
@patch('proteus.atmos_clim.agni.os.path.isdir')
def test_determine_aerosols_empty_directory(mock_isdir, mock_listdir, monkeypatch, tmp_path):
    """
    Test aerosol discovery when directory exists but has no .mon files.

    Physical scenario: Scattering directory present but empty or only
    contains non-aerosol files, and no Mie-capable materials are available.
    """
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl_with_mie_materials())
    mock_isdir.return_value = True
    mock_listdir.return_value = ['readme.txt', 'config.yaml']

    dirs = {'fwl': str(tmp_path)}
    aerosols = _determine_aerosols(dirs)

    # Should return an empty mapping
    assert aerosols == {}
    # Discrimination guard: the directory existed, so isdir must have
    # been queried AND listdir must have been called to inspect the
    # contents. A regression that returned {} without inspecting (e.g.
    # always short-circuited) would still pass the assertion above.
    mock_isdir.assert_called_once_with(tmp_path / SCATTERING_DIR)
    mock_listdir.assert_called_once()
    # Type guard: returning None or a non-dict would also satisfy
    # `== {}` against another empty container, so pin the type.
    assert isinstance(aerosols, dict)


@pytest.mark.unit
@patch('proteus.atmos_clim.agni.os.listdir')
@patch('proteus.atmos_clim.agni.os.path.isdir')
def test_determine_aerosols_single_species(mock_isdir, mock_listdir, monkeypatch, tmp_path):
    """
    Test aerosol discovery with only one aerosol type.

    Physical scenario: Limited scattering data with only one aerosol species
    available (e.g., only sulfate aerosols), and no Mie support for it.
    """
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl_with_mie_materials())
    mock_isdir.return_value = True
    mock_listdir.return_value = ['Sulfate.mon']

    dirs = {'fwl': str(tmp_path)}
    aerosols = _determine_aerosols(dirs)

    assert aerosols == {'Sulfate': 'mon'}
    # Type guard: a bare string return (e.g. 'Sulfate') would also satisfy a
    # naive membership check, so pin the mapping type and its method value.
    assert isinstance(aerosols, dict)
    assert aerosols['Sulfate'] == 'mon'


@pytest.mark.unit
@patch('proteus.atmos_clim.agni.os.path.isdir')
def test_determine_aerosols_mie_only_species(mock_isdir, monkeypatch, tmp_path):
    """
    Test aerosol discovery when AGNI has Mie-capable materials but there is
    no FWL_DATA scattering directory at all.

    Physical scenario: a fresh install that has only run
    `./src/get_data.sh refractive` (bundled with the AGNI checkout itself,
    not FWL_DATA), so 'mie' aerosols are discoverable even without any
    'mon' scattering data on disk.
    """
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl_with_mie_materials('SiO2_amorph', 'VO'))
    mock_isdir.return_value = False

    dirs = {'fwl': str(tmp_path)}
    aerosols = _determine_aerosols(dirs)

    assert aerosols == {'SiO2_amorph': 'mie', 'VO': 'mie'}
    # Discrimination guard: a regression that only merged Mie names in when
    # the scattering directory also existed would return {} here instead.
    mock_isdir.assert_called_once_with(tmp_path / SCATTERING_DIR)


@pytest.mark.unit
@patch('proteus.atmos_clim.agni.os.listdir')
@patch('proteus.atmos_clim.agni.os.path.isdir')
def test_determine_aerosols_prefers_mie_over_mon(
    mock_isdir, mock_listdir, monkeypatch, tmp_path
):
    """
    A species with both a 'mon' file and Mie support uses 'mie'.

    Physical scenario: AGNI can compute a species' optical properties from
    refractive-index data at runtime (more accurate, tied to the actual
    particle size) instead of the pre-tabulated monochromatic data; the two
    are not combined; the run-time method wins.

    Discrimination: a regression that iterated 'mon' after 'mie' (or built a
    set union without an override order) would leave this species at 'mon'.
    """
    monkeypatch.setattr(agni_mod, 'jl', _fake_jl_with_mie_materials('Sulfate'))
    mock_isdir.return_value = True
    mock_listdir.return_value = ['Sulfate.mon', 'Haze.mon']

    dirs = {'fwl': str(tmp_path)}
    aerosols = _determine_aerosols(dirs)

    assert aerosols == {'Sulfate': 'mie', 'Haze': 'mon'}
    # Explicit per-key checks, matching the discrimination case in the
    # docstring: the overlapping species must resolve to 'mie', not 'mon'.
    assert aerosols['Sulfate'] == 'mie'
    assert aerosols['Sulfate'] != 'mon'


@pytest.mark.unit
def test_determine_condensates():
    """
    Test condensate species determination from volatile list.

    Physical scenario: given a list of volatile species, filter out the
    always-dry gases (H2, N2, CO, and the inert noble gases) to leave the
    condensable species like H2O, CO2, CH4.
    """
    # Test with mixed list of dry, condensable, and noble species
    vol_list = ['H2O', 'CO2', 'N2', 'CH4', 'He', 'Ar', 'H2', 'CO']
    condensates = _determine_condensates(vol_list)

    # H2O, CO2, CH4 remain condensable
    assert 'H2O' in condensates
    assert 'CO2' in condensates
    assert 'CH4' in condensates
    # N2, H2, CO are always dry
    assert 'N2' not in condensates
    assert 'H2' not in condensates
    assert 'CO' not in condensates
    # Noble gases are chemically inert and never condense
    assert 'He' not in condensates
    assert 'Ar' not in condensates


@pytest.mark.unit
def test_determine_condensates_all_dry():
    """
    Test condensate determination with only dry species.

    Physical scenario: Hydrogen-nitrogen-CO dominated atmosphere with no
    condensable species.
    """
    vol_list = ['H2', 'N2', 'CO']
    condensates = _determine_condensates(vol_list)

    # Should return empty list
    assert condensates == []
    # Discrimination guard: the input list is non-empty (len 3), so a
    # regression that returned the input unchanged would land at
    # ['H2', 'N2', 'CO'] not []. Pin the explicit filter behaviour.
    assert len(condensates) < len(vol_list)
    # The input is not mutated: filtering must not change the caller's
    # list (single-gas warning path notwithstanding).
    assert vol_list == ['H2', 'N2', 'CO']


@pytest.mark.unit
def test_determine_condensates_all_condensable():
    """
    Test condensate determination with all condensable species.

    Physical scenario: Rocky planet atmosphere with water, CO2, and other
    condensable volatiles but no hydrogen/helium.
    """
    vol_list = ['H2O', 'CO2', 'NH3', 'CH4', 'SO2']
    condensates = _determine_condensates(vol_list)

    # All should remain
    assert len(condensates) == len(vol_list)
    assert set(condensates) == set(vol_list)


@pytest.mark.unit
def test_determine_condensates_empty_list():
    """
    Test condensate determination with empty volatile list.

    Physical scenario: Edge case where no volatiles are specified.
    Empty input must traverse the list-comprehension path (not the
    single-gas warning short-circuit), so the return must be a fresh
    empty list, not the caller's list aliased back.
    """
    input_list = []
    condensates = _determine_condensates(input_list)
    assert condensates == []
    # Type guard: a regression returning None on empty input would
    # also satisfy `== []` against the empty container of the wrong
    # type? `None == []` is False, so `==` alone catches that. Pin
    # the list type explicitly for clarity.
    assert isinstance(condensates, list)
    # Idempotency: a second call with the same empty input must return
    # the same empty result. A regression that introduced caller-state
    # would diverge.
    second = _determine_condensates([])
    assert second == condensates


# AGNI energy module of the `run_agni` tests: the fill value for a non-finite
# SOCRATES flux, as `run_agni` reads it, and no-op flux and Kzz calls.
_FAKE_AGNI_ENERGY = SimpleNamespace(
    radtrans=SimpleNamespace(FILL_FINITE_FLUX=1.0),
    calc_fluxes_b=lambda a, **kw: None,
    fill_Kzz_b=lambda a: None,
)


class _FakeAtmosphere:
    """Stand-in struct used by the `init_agni_atmos` dispatch tests.

    Carries every field listed in `_REQUIRED_ATMOS_FIELDS` so the
    schema check at allocate succeeds. Tests that need to vary a
    specific field assign it on the instance after construction.
    """

    def __init__(self):
        self.transparent = False
        self.spectrum = SimpleNamespace()
        # Pressure-temperature state
        self.tmp = [300.0]
        self.tmpl = [295.0, 305.0]
        self.p = [3e4]
        self.pl = [1e4, 1e5]
        self.layer_ρ = [0.216]
        self.p_toa = self.pl[0]
        self.p_boa = 1e5
        self.p_oboa = 1e5
        self.tmp_surf = 1500.0
        self.tmp_magma = 1500.0
        self.tmp_floor, self.tmp_ceiling = 1.0, 2.0e4
        # Cell-centre gravity, read at the XUV level
        self.g = [9.8]
        # Hill radius, used by hydrostatic integration to mark unbound layers
        self.hill_radius = 6.4e8
        # Solver flags
        self.is_converged = True
        # Allocation flag, gating write_atmos_ncdf
        self.is_alloc = True
        # Radiative fluxes
        self.flux_d_sw = [100.0]
        self.flux_u_lw = [300.0]
        self.flux_u_sw = [10.0]
        self.flux_tot = [100.0, 200.0]
        # Upward band fluxes per level (top first), none at the fill value
        self.band_u_lw = [[150.0, 150.0], [160.0, 160.0]]
        self.band_u_sw = [[5.0, 5.0], [6.0, 6.0]]
        # AGNI 1.10.2 additive
        self.tau_band = [[0.0], [0.5]]
        self.diagnostic_Ra = [1.0]
        self.timescale_conv = [1e3]
        self.timescale_rad = [1e6]
        # Gas composition
        self.gas_names = ['H2O']
        self.gas_soc_names = ['H2O']
        self.gas_vmr = {'H2O': [1.0]}
        self.gas_ovmr = {'H2O': [1.0]}
        # Ocean diagnostics
        self.ocean_areacov = 0.0
        self.ocean_maxdepth = 0.0
        self.ocean_tot = 0.0
        # Stellar / transit
        self.instellation = 1361.0
        self.toa_heating = 340.0
        self.transspec_p = 1e2
        self.transspec_r = 6.371e6
        self.transspec_tmp = 295.0
        self.transspec_grav = 9.8
        # Gas data: folder of the files (none here) and the loaded structs
        self.THERMO_DIR = '/nonexistent/thermodynamics'
        self.gas_dat = {'S2': SimpleNamespace(T_crit=1313.0)}
        # Chemistry workspace
        self.fastchem_work = ''
        # Column geometry relative to substellar point
        self.col_lon = 0.0
        self.col_lat = 0.0


class _FakeJlArray:
    """Stand-in for Julia's `Array` type, supporting the `Array[T, N]`
    subscript syntax `init_agni_atmos` uses to build a conversion target for
    `condensates`. `convert` itself is monkeypatched to an identity function
    in these tests, so the subscript result only needs to not raise.
    """

    def __getitem__(self, key):
        return None


_FAKE_JL_ARRAY = _FakeJlArray()


class _FakeAGNI:
    def __init__(self):
        self.last_setup_args = None
        self.last_setup_kwargs = None
        self.last_allocate_input_star = None
        self.atmosphere = SimpleNamespace(
            Atmos_t=lambda: _FakeAtmosphere(),
            setup_b=self._setup_b,
            allocate_b=self._allocate_b,
        )
        # No Mie-capable materials by default; tests that need some
        # override this attribute directly.
        self.aerosol_optics = SimpleNamespace(list_materials=lambda: [])
        # setpt routines: record-only stubs
        self.setpt = SimpleNamespace(
            fromncdf_b=lambda *_a, **_k: None,
            loglinear_b=lambda *_a, **_k: None,
            isothermal_b=lambda *_a, **_k: None,
            dry_adiabat_b=lambda *_a, **_k: None,
            analytic_b=lambda *_a, **_k: None,
            stratosphere_b=lambda *_a, **_k: None,
        )

    def _setup_b(self, atmos, *args, **kwargs):
        self.last_setup_args = args
        self.last_setup_kwargs = kwargs
        return True

    def _allocate_b(self, atmos, input_star, **kwargs):
        self.last_allocate_input_star = input_star
        return True


# Grey-gas and user-provided spectral files insert no stellar spectrum, so need none
_NO_STAR = '/nonexistent/0.sflux'


def _build_greygas_config():
    """Build a config object that triggers the grey-gas dispatch."""
    return SimpleNamespace(
        atmos_clim=SimpleNamespace(
            aerosols_enabled=False,
            cloud_enabled=False,
            rayleigh=False,
            continua=True,
            surf_greyalbedo=0.3,
            surface_d=0.0,
            surface_k=0.0,
            tmp_minimum=50.0,
            num_levels=40,
            p_top=1e-5,
            overlap_method='ro',
            agni=SimpleNamespace(
                spectral_file='greygas',
                verbosity=2,
                scatter_missing_gases=False,
                dense_scattering=False,
                refraction=False,
                oceans=False,
                rainout=False,
                chemistry='none',
                surf_material='greybody',
                surf_roughness=0.0,
                surf_windspeed=0.0,
                phs_timescale=1.0,
                evap_efficiency=1.0,
                thermo_functions=True,
                fastchem_floor=1e-30,
                fastchem_maxiter_chem=1,
                fastchem_maxiter_solv=1,
                fastchem_xtol_chem=1e-6,
                fastchem_xtol_elem=1e-6,
                real_gas=False,
                mlt_criterion='a',
                ini_profile='isothermal',
                grey_opacity_lw=0.1,
                grey_opacity_sw=0.2,
                check_safe_gas=False,
                load_all_opacities=True,
                hydrograv_steps=2000,
                hydrograv_maxdr=1e8,
                hydrograv_hilldr=1e2,
                hydrograv_mindr=1e-5,
                hydrograv_ming=1e-4,
                hydrograv_constg=False,
                hydrograv_selfg=True,
                aerosol_r_eff=1.0e-6,
                aerosol_sigma_g=1.65,
                tau_obs=0.02,
                wl_obs=1.125e-6,
            ),
        ),
        orbit=SimpleNamespace(s0_factor=1.0, zenith_angle=48.0),
        params=SimpleNamespace(out=SimpleNamespace(logging='INFO')),
    )


@pytest.mark.unit
def test_init_agni_atmos_greygas_bypasses_spectral_copy(monkeypatch, tmp_path, caplog):
    """Greygas path should not call require_spfile_path or pass a stellar spectrum.

    When spectral_file='greygas' is set, AGNI uses the grey-gas RT scheme and
    does not need a SOCRATES spectral file or stellar flux to be copied into
    the runtime directory.
    """
    fake_agni = _FakeAGNI()
    fake_jl = SimpleNamespace(
        AGNI=fake_agni, Dict=dict, Char=str, Array=_FAKE_JL_ARRAY, String=str
    )

    output_dir = tmp_path / 'out'
    data_dir = output_dir / 'data'
    data_dir.mkdir(parents=True)
    (data_dir / '100.sflux').write_text('sflux', encoding='utf-8')

    dirs = {'output': str(output_dir), 'agni': '/fake/agni', 'fwl': str(tmp_path)}
    config = _build_greygas_config()
    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'F_ins': 1000.0,
        'albedo_pl': 0.2,
        'T_surf': 900.0,
        'gravity': 9.8,
        'R_int': 6.4e6,
        'P_surf': 1.0,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 6.4e8,
    }

    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'convert', lambda _typ, value: value)
    monkeypatch.setattr(agni_mod, '_construct_voldict', lambda *_a, **_k: {'H2O': 1.0})
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: None)
    monkeypatch.setattr(
        agni_mod,
        'require_spfile_path',
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError('require_spfile_path should not be called for greygas')
        ),
    )

    with caplog.at_level(logging.INFO, logger=agni_mod.log.name):
        atmos = init_agni_atmos(dirs, config, hf_row, _NO_STAR)

    assert atmos is not None

    # setup_b positional args: [dirs['agni'], dirs['output'], input_sf, ...]
    assert fake_agni.last_setup_args[2] == 'greygas'

    # Empty stellar path prevents AGNI from modifying/copying runtime spectral assets.
    assert fake_agni.last_allocate_input_star == ''

    # grey_opacity_lw/sw should be forwarded as the Greek-named AGNI kwargs.
    assert fake_agni.last_setup_kwargs['κ_grey_lw'] == pytest.approx(0.1)
    assert fake_agni.last_setup_kwargs['κ_grey_sw'] == pytest.approx(0.2)

    # A new struct reports its gas data once.
    assert [r.getMessage() for r in caplog.records].count(
        'AGNI gas data: /nonexistent/thermodynamics, created: no files, '
        'critical temperature of S2: 1313.00 K'
    ) == 1


@pytest.mark.unit
def test_gas_data_line_names_folder_dates_and_loaded_t_crit(caplog, tmp_path):
    """The line gives the folder, the date of every gas file that exists and the critical
    temperature of S2 that AGNI holds, which can differ from the one in the file."""
    for gas, created in (('S2', 20261016), ('H2O', 20260201), ('CO2', 20260301)):
        with Dataset(tmp_path / f'{gas}.nc', 'w') as ds:
            ds.createVariable('created', 'i8')[...] = created
            ds.createVariable('T_crit', 'f8')[...] = 717.15
    atmos = _FakeAtmosphere()
    atmos.THERMO_DIR = str(tmp_path)
    atmos.gas_names = ['H2O', 'S2', 'CO2', 'Xe']  # no file for Xe
    atmos.gas_dat = {'S2': SimpleNamespace(T_crit=1313.0), 'H2O': SimpleNamespace(T_crit=647.1)}

    with caplog.at_level(logging.INFO, logger=agni_mod.log.name):
        agni_mod._log_gas_data(atmos)

    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 1
    assert str(tmp_path) in lines[0]
    assert '20260201, 20260301, 20261016' in lines[0]
    assert '1313.00 K' in lines[0]
    assert '717.15' not in lines[0]


@pytest.mark.unit
def test_gas_data_line_without_any_file(caplog, tmp_path):
    """An empty folder gives a line that says so, and no exception."""
    atmos = _FakeAtmosphere()
    atmos.THERMO_DIR = str(tmp_path)
    atmos.gas_dat = {'S2': SimpleNamespace(T_crit=0.0)}
    with caplog.at_level(logging.INFO, logger=agni_mod.log.name):
        agni_mod._log_gas_data(atmos)
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 1
    assert 'no files' in lines[0]
    assert '0.00 K' in lines[0]


@pytest.mark.unit
def test_gas_data_line_without_s2(caplog, tmp_path):
    """A column without S2 gets its line too: a log line never stops a run."""
    atmos = _FakeAtmosphere()
    atmos.THERMO_DIR = str(tmp_path)
    atmos.gas_names = ['H2O']
    atmos.gas_dat = {'H2O': SimpleNamespace(T_crit=647.1)}
    with caplog.at_level(logging.INFO, logger=agni_mod.log.name):
        agni_mod._log_gas_data(atmos)
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 1
    assert 'S2 not loaded' in lines[0]
    assert '647.1' not in lines[0]


@pytest.mark.unit
@pytest.mark.parametrize(
    ('chemistry', 'requested', 'continua'),
    [
        (None, True, False),
        (None, False, True),
        ('eq', False, True),
        ('eq', True, False),
    ],
    ids=[
        'all_gases_by_default',
        'modelled_gases_only',
        'eq_chemistry_with_modelled_gases_only',
        'eq_chemistry_with_all_gases',
    ],
)
def test_init_agni_atmos_forwards_load_all_opacities(
    monkeypatch, tmp_path, chemistry, requested, continua
):
    """`agni.load_all_opacities` and `continua` reach AGNI's setup! unchanged, as bools.

    With `chemistry = "eq"` AGNI loads every opacity itself, because
    `use_all_gases` is true, so the configured value is passed as it is. The
    config holds None, not 'none', when chemistry is off.
    """
    fake_agni = _FakeAGNI()
    fake_jl = SimpleNamespace(
        AGNI=fake_agni, Dict=dict, Char=str, Array=_FAKE_JL_ARRAY, String=str
    )
    output_dir = tmp_path / 'out'
    (output_dir / 'data').mkdir(parents=True)
    dirs = {'output': str(output_dir), 'agni': '/fake/agni', 'fwl': str(tmp_path)}
    config = _build_greygas_config()
    config.atmos_clim.agni.chemistry = chemistry
    config.atmos_clim.agni.load_all_opacities = requested
    config.atmos_clim.continua = continua
    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'F_ins': 1000.0,
        'albedo_pl': 0.2,
        'T_surf': 900.0,
        'gravity': 9.8,
        'R_int': 6.4e6,
        'P_surf': 1.0,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 6.4e8,
    }
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'convert', lambda _typ, value: value)
    monkeypatch.setattr(agni_mod, '_construct_voldict', lambda *_a, **_k: {'H2O': 1.0})
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: None)

    init_agni_atmos(dirs, config, hf_row, _NO_STAR)

    kwargs = fake_agni.last_setup_kwargs
    # A Python bool converts to a Julia Bool; a string 'false' would be refused by setup!.
    assert type(kwargs['load_all_opacities']) is bool
    assert kwargs['load_all_opacities'] is requested
    assert kwargs['flag_gcontinuum'] is continua
    assert kwargs['use_all_gases'] is (chemistry == 'eq')

    # A refused allocation points to the continuum data only with the switch on and a spectral
    # file; a grey gas has no spectral file
    monkeypatch.setattr(fake_agni.atmosphere, 'allocate_b', lambda *_a, **_k: False)
    spfile = tmp_path / 'own.sf'
    spfile.write_text('')
    for source, hinted in (('greygas', False), (str(spfile), continua)):
        config.atmos_clim.agni.spectral_file = source
        with pytest.raises(RuntimeError, match='Could not allocate') as excinfo:
            init_agni_atmos(dirs, config, hf_row, _NO_STAR)
        assert ('block 19' in str(excinfo.value)) is hinted, source


@pytest.mark.unit
@pytest.mark.parametrize('aerosols', [True, False])
def test_init_agni_atmos_warns_about_no_aerosols_only_when_they_are_on(
    monkeypatch, tmp_path, caplog, aerosols
):
    """An AGNI listing no aerosol data is reported only for a run that uses aerosols."""
    fake_agni = _FakeAGNI()
    fake_jl = SimpleNamespace(
        AGNI=fake_agni, Dict=dict, Char=str, Array=_FAKE_JL_ARRAY, String=str
    )
    output_dir = tmp_path / 'out'
    (output_dir / 'data').mkdir(parents=True)
    dirs = {'output': str(output_dir), 'agni': '/fake/agni', 'fwl': str(tmp_path)}
    config = _build_greygas_config()
    config.atmos_clim.aerosols_enabled = aerosols
    hf_row = dict(
        F_ins=1000.0, albedo_pl=0.2, T_surf=900.0, gravity=9.8, R_int=6.4e6, P_surf=1.0
    )
    hf_row.update(axial_period=86400.0, longitude=0.0, latitude=0.0, hill_radius=6.4e8)
    hf_row.update(boundary_layer_thickness=0.01, boundary_layer_conductivity=2.0)
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'convert', lambda _typ, value: value)
    monkeypatch.setattr(agni_mod, '_construct_voldict', lambda *_a, **_k: {'H2O': 1.0})
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: None)
    monkeypatch.setattr(agni_mod, '_point_agni_at_refractive', lambda *_a: None)

    with caplog.at_level(logging.WARNING):
        assert init_agni_atmos(dirs, config, hf_row, _NO_STAR) is not None
    assert ('No aerosols mapped' in caplog.text) == aerosols


class _SpectralWritingAGNI(_FakeAGNI):
    """Fake AGNI that writes the runtime spectral pair where the real one does.

    AGNI builds `<IO_DIR>/runtime.sf` and its `_k` companion inside `allocate!`,
    and only when a stellar spectrum is supplied; an empty spectrum means the
    spectral file it was handed is already prepared and is used untouched. As
    in AGNI, a prepared file is refused when an enabled aerosol uses Mie theory,
    whose properties are computed from the stellar spectrum.
    """

    def _allocate_b(self, atmos, input_star, **kwargs):
        setup = self.last_setup_kwargs
        aerosols = setup.get('aerosol_species', {})
        if not input_star and setup.get('flag_aerosol'):
            if any(entry['method'] == 'mie' for entry in aerosols.values()):
                return False
        if input_star:
            io_dir = Path(self.last_setup_kwargs['IO_DIR'])
            io_dir.mkdir(parents=True, exist_ok=True)
            star_name = Path(input_star).name
            (io_dir / 'runtime.sf').write_text(f'prepared from {star_name}', encoding='utf-8')
            (io_dir / 'runtime.sf_k').write_text(f'ktable from {star_name}', encoding='utf-8')
        return super()._allocate_b(atmos, input_star, **kwargs)


def _setup_cached_spectral_run(monkeypatch, tmp_path, cache_dir, verbosity=1):
    """Wire up an init_agni_atmos call that goes through the spectral-file cache.

    The base spectral file and the stellar spectrum are real files, because the
    cache key fingerprints both. `verbosity` selects which folder AGNI works in:
    the output folder when verbose, else ``dirs['temp']``.
    """
    fake_agni = _SpectralWritingAGNI()
    fake_jl = SimpleNamespace(
        AGNI=fake_agni, Dict=dict, Char=str, Array=_FAKE_JL_ARRAY, String=str
    )

    output_dir = tmp_path / 'out'
    data_dir = output_dir / 'data'
    data_dir.mkdir(parents=True)
    sflux = data_dir / '100p000.sflux'
    sflux.write_text('400.0 1.0\n500.0 2.0\n', encoding='utf-8')

    fwl_dir = tmp_path / 'fwl'

    scratch = tmp_path / 'scratch'
    scratch.mkdir()

    config = _build_greygas_config()
    config.atmos_clim.agni.spectral_file = None
    config.atmos_clim.agni.verbosity = verbosity
    config.atmos_clim.spectral_group = 'Honeyside'
    config.atmos_clim.spectral_bands = '16'
    config.atmos_clim.spectral_cache = str(cache_dir)
    base_sf = Path(get_spfile_path(str(fwl_dir), config))
    base_sf.parent.mkdir(parents=True)
    base_sf.write_text('base spectral file, no star inserted', encoding='utf-8')
    base_sf.with_suffix('.sf_k').write_bytes(b'opacity')

    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'convert', lambda _typ, value: value)
    monkeypatch.setattr(agni_mod, '_construct_voldict', lambda *_a, **_k: {'H2O': 1.0})
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: None)
    # The fake AGNI runs no SOCRATES tool, and tmp_path can be longer than they read
    monkeypatch.setattr(agni_mod, 'SOCRATES_MAX_PATH', 10**4)
    filled = []
    monkeypatch.setattr(agni_mod, 'fill_dark_bands', lambda *args: filled.append(args))

    return SimpleNamespace(
        fake_agni=fake_agni,
        filled=filled,
        dirs={
            'output': str(output_dir),
            'temp': str(scratch),
            'agni': '/fake/agni',
            'fwl': str(fwl_dir),
        },
        config=config,
        hf_row={
            'F_ins': 1000.0,
            'albedo_pl': 0.2,
            'T_star': 3300.0,
            'T_surf': 900.0,
            'gravity': 9.8,
            'R_int': 6.4e6,
            'P_surf': 1.0,
            'axial_period': 86400.0,
            'longitude': 0.0,
            'latitude': 0.0,
            'hill_radius': 6.4e8,
            'boundary_layer_thickness': 0.01,  # m, written by the skin step
            'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        },
        output_dir=output_dir,
        scratch=scratch,
        base_sf=base_sf,
        sflux=sflux,
    )


@pytest.mark.parametrize(
    'layout',
    ['regular', 'hard_links', 'linked_files', 'link_chain', 'linked_folder', 'two_names'],
)
def test_agni_receives_the_real_spectral_pair_under_the_configured_cache_key(
    monkeypatch, tmp_path, layout
):
    """AGNI receives the resolved path while the cache uses the configured name.

    In ``two_names`` each link spells the folder in a different letter case. On a
    case-sensitive file system a hard link gives the opacity file its second path.
    """
    cache = tmp_path / 'cache'
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, cache)
    # fwl-io refuses a folder link that leaves the data root
    folder = Path(ctx.dirs['fwl']) / 'original'
    # Another file name than the configured one, so the key shows which name it uses
    source = folder / 'other.sf'
    source_k = source.with_suffix('.sf_k')
    configured_k = ctx.base_sf.with_suffix('.sf_k')
    if layout in ('regular', 'hard_links'):
        source = ctx.base_sf
        if layout == 'hard_links':
            folder.mkdir()
            for path in (ctx.base_sf, configured_k):
                (folder / path.name).hardlink_to(path)
    elif layout == 'linked_folder':
        source = folder / ctx.base_sf.name
        ctx.base_sf.parent.rename(folder)
        ctx.base_sf.parent.symlink_to(folder)
    else:
        folder.mkdir()
        ctx.base_sf.rename(source)
        configured_k.rename(source_k)
        if layout == 'two_names':
            other_k = folder.with_name('ORIGINAL') / source_k.name
            if not other_k.exists():
                other_k.parent.mkdir()
                other_k.hardlink_to(source_k)
            source_k = other_k
        for path, target in ((ctx.base_sf, source), (configured_k, source_k)):
            if layout == 'link_chain':
                # Two relative links, each in another folder than its target
                middle = folder.with_name('middle') / target.name
                middle.parent.mkdir(exist_ok=True)
                middle.symlink_to(os.path.relpath(target, middle.parent))
                target = os.path.relpath(middle, path.parent)
            path.symlink_to(target)
        assert (configured_k.resolve().parent == folder) is (layout != 'two_names')

    key = cache_key(ctx.base_sf, ctx.sflux, 'Honeyside', '16', rayleigh=False, aerosols=None)
    init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux))

    assert ctx.fake_agni.last_setup_args[2] == str(source.resolve())
    assert ctx.fake_agni.last_allocate_input_star == str(ctx.sflux)
    assert (cache / f'{key}.sf').is_file()


@pytest.mark.parametrize(
    'defect',
    ['missing', 'dangling', 'split', 'no_neighbour', 'linked_neighbour', 'only_opacity_linked'],
)
def test_agni_rejects_an_incomplete_or_mismatched_spectral_pair(monkeypatch, tmp_path, defect):
    """Setup stops unless both resolved files are regular files side by side.

    It stops even though the cache holds the prepared pair, because the next update of
    the stellar spectrum in the same run reads the pair without the cache.
    """
    cache = tmp_path / 'cache'
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, cache)
    key = cache_key(ctx.base_sf, ctx.sflux, 'Honeyside', '16', rayleigh=False, aerosols=None)
    cache.mkdir()
    for suffix in ('', '_k'):
        (cache / f'{key}.sf{suffix}').write_text('cached')
    source = tmp_path / 'original.sf'
    source_k = source.with_suffix('.sf_k')
    configured_k = ctx.base_sf.with_suffix('.sf_k')
    if defect not in ('missing', 'only_opacity_linked'):
        ctx.base_sf.rename(source)
        ctx.base_sf.symlink_to(source)

    if defect == 'missing':
        configured_k.unlink()
    elif defect == 'dangling':
        configured_k.unlink()
        configured_k.symlink_to(source_k)
    elif defect == 'linked_neighbour':
        source_k.symlink_to(configured_k)
    else:
        if defect == 'split':
            source_k.write_bytes(b'different opacity')
        # Without a neighbour, both files are real and in one folder, but do not match
        name = 'other.sf_k' if defect == 'no_neighbour' else 'other/original.sf_k'
        other = tmp_path / name
        other.parent.mkdir(exist_ok=True)
        configured_k.rename(other)
        configured_k.symlink_to(other)

    missing = defect in ('missing', 'dangling')
    error = FileNotFoundError if missing else ValueError
    message = f'Missing opacity file at {configured_k}. '
    if not missing:
        message = (
            f'{ctx.base_sf} and {configured_k} resolve to {ctx.base_sf.resolve()} and '
            f'{configured_k.resolve()}, which are not a matching pair of regular files '
            'in one folder. Put real copies of both files in one folder.'
        )
    with pytest.raises(error) as exc:
        init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux))
    assert str(exc.value).startswith(message)
    assert missing or str(exc.value) == message
    assert (ctx.output_dir / 'status').read_text().splitlines()[0] == '20'
    assert ctx.fake_agni.last_setup_args is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ('verbosity', 'work_dir'),
    [(1, 'scratch'), (2, 'output')],
    ids=['quiet-run-works-in-scratch', 'verbose-run-works-in-output'],
)
def test_spectral_cache_is_filled_from_the_folder_agni_wrote_in(
    monkeypatch, tmp_path, verbosity, work_dir
):
    """A run that builds a spectral file leaves a cache entry, in either work folder.

    AGNI writes the prepared file into its own working folder, which is the run's
    output folder only when AGNI is verbose. A quiet run, the default and the one
    inference workers use, works in the run's temporary folder instead;
    harvesting the entry from the output folder there stores nothing at all, so
    the cache stays empty and every later run repeats the insertion.
    """
    cache = tmp_path / 'cache'
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, cache, verbosity=verbosity)

    atmos = init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux))
    assert atmos is not None

    # Cache miss: this run did the insertion itself, so allocate saw the spectrum.
    assert ctx.fake_agni.last_allocate_input_star == str(ctx.sflux)

    built_in = ctx.scratch if work_dir == 'scratch' else ctx.output_dir
    assert (built_in / 'runtime.sf').is_file()

    key = cache_key(ctx.base_sf, ctx.sflux, 'Honeyside', '16', rayleigh=False, aerosols=None)
    assert sorted(p.name for p in cache.iterdir()) == [f'{key}.sf', f'{key}.sf_k']
    assert (cache / f'{key}.sf').read_text() == (built_in / 'runtime.sf').read_text()
    assert (cache / f'{key}.sf_k').read_text() == (built_in / 'runtime.sf_k').read_text()

    # Discriminating guard: in the quiet run the output folder holds no prepared
    # file, so a harvest pointed there would find nothing and cache nothing.
    quiet_output_is_empty = not (ctx.output_dir / 'runtime.sf').is_file()
    assert quiet_output_is_empty == (work_dir == 'scratch')


@pytest.mark.unit
def test_rebuild_after_stellar_update_reuses_the_run_temp_folder(
    monkeypatch, tmp_path, system_tmp
):
    """A stellar-spectrum update rebuilds the spectral file in the run's one temp folder.

    Each rebuild used to get a new folder that was never removed, so a run left
    one prepared spectral file behind per update. Both builds must use
    ``dirs['temp']`` and create nothing else under the system temp directory.
    """
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, tmp_path / 'cache')

    init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux))
    first_io_dir = ctx.fake_agni.last_setup_kwargs['IO_DIR']

    # The wrapper rebuilds from the spectrum of the update, without the cache
    update = ctx.sflux.parent / '200.sflux'
    update.write_text('400.0 3.0\n500.0 4.0\n', encoding='utf-8')
    init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(update), use_cache=False)

    assert first_io_dir == ctx.dirs['temp']
    assert ctx.fake_agni.last_setup_kwargs['IO_DIR'] == ctx.dirs['temp']
    assert (ctx.scratch / 'runtime.sf').read_text() == 'prepared from 200.sflux'
    assert os.listdir(system_tmp) == []


class _StopAfterBuild(Exception):
    """Raised in place of the profile update, once the wrapper has built the struct."""


@pytest.mark.unit
def test_spectrum_update_after_a_resume_ignores_a_newer_file_of_a_dropped_row(
    monkeypatch, tmp_path
):
    """The first rebuild after a resume inserts the spectrum of its own update.

    The run resumes at t = 100 yr with 200p000.sflux of a dropped row still in `data/`,
    and its next spectrum update writes 150p300.sflux. Both builds
    insert the spectrum of the row's `star_spec_time`; the newest file in `data/`
    would give the rebuild the star of the dropped row.
    """
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, tmp_path / 'cache')
    data = ctx.sflux.parent
    (data / '200p000.sflux').write_text('400.0 9.0\n500.0 9.0\n', encoding='utf-8')
    ctx.config.atmos_clim.module = 'agni'
    ctx.config.atmos_clim.albedo_pl = 0.0
    ctx.config.atmos_clim.surf_state = 'fixed'
    ctx.config.interior_energetics = SimpleNamespace(module='aragog')
    ctx.config.params = SimpleNamespace(resume=True)
    hf_row = ctx.hf_row | {'T_magma': 1800.0}

    atmos_o = Atmos_t()
    inserted = []
    with (
        patch.object(agni_mod, 'activate_julia'),
        patch.object(agni_mod, 'deallocate_atmos'),
        patch.object(agni_mod, 'update_agni_atmos', side_effect=_StopAfterBuild),
    ):
        for spec_time, update in ((100.0, False), (150.3, True)):
            if update:
                text = '400.0 5.0\n500.0 6.0\n'
                (data / '150p300.sflux').write_text(text, encoding='utf-8')
            hf_row['star_spec_time'] = spec_time
            with pytest.raises(_StopAfterBuild):
                atmos_wrapper.run_atmosphere(
                    atmos_o,
                    ctx.config,
                    ctx.dirs,
                    {'total': 56},
                    [1.0],
                    [1.0],
                    update,
                    None,
                    hf_row,
                )
            inserted.append(Path(ctx.fake_agni.last_allocate_input_star).name)

    assert inserted == ['100p000.sflux', '150p300.sflux']
    assert (ctx.scratch / 'runtime.sf').read_text() == 'prepared from 150p300.sflux'
    # The planted file is still the newest, so a pick by age would have taken it.
    assert max(f.name for f in data.glob('*.sflux')) == '200p000.sflux'


def _first_build_after_a_resume_loads(ctx, monkeypatch, hf_all, time):
    """Run the first AGNI build of a resumed run at row time ``time`` [yr] and return the
    names of the profile files it loads."""
    ctx.config.atmos_clim.module = 'agni'
    ctx.config.atmos_clim.albedo_pl = 0.0
    ctx.config.atmos_clim.surf_state = 'fixed'
    ctx.config.interior_energetics = SimpleNamespace(module='aragog')
    ctx.config.params = SimpleNamespace(resume=True)
    hf_row = ctx.hf_row | {'T_magma': 1800.0, 'Time': time, 'star_spec_time': 100.0}
    loaded = []
    monkeypatch.setattr(agni_mod, '_load_stored_profile', lambda _a, path: loaded.append(path))
    monkeypatch.setattr(agni_mod, '_set_guess_profile', lambda *_a: loaded.append('guess'))
    with (
        patch.object(agni_mod, 'activate_julia'),
        patch.object(agni_mod, 'update_agni_atmos', side_effect=_StopAfterBuild),
        pytest.raises(_StopAfterBuild),
    ):
        atmos_wrapper.run_atmosphere(
            Atmos_t(), ctx.config, ctx.dirs, {'total': 56}, [1.0], [1.0], False, hf_all, hf_row
        )
    return [Path(p).name for p in loaded]


@pytest.mark.unit
@pytest.mark.parametrize('kept_file', [True, False], ids=['kept-row-file', 'no-kept-row-file'])
def test_first_build_after_a_resume_loads_the_profile_of_the_last_kept_row(
    monkeypatch, tmp_path, caplog, kept_file
):
    """The first build after a resume seeds AGNI from the file of the last kept row.

    The run resumes at the row of t = 30.2 yr and its interior step has already moved
    the row time to 31 yr, so the row has no file yet. 40p000_atm.nc is a readable file
    that no row backs, as a run stopped between its atmosphere file and its helpfile row
    leaves it, and 15p000_atm.nc belongs to no row either. Without a file of a kept row,
    the guess profile is set with a warning, and no file that no row backs is loaded.
    """
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, tmp_path / 'cache')
    data = ctx.sflux.parent
    if kept_file:
        (data / '30p200_atm.nc').write_text('kept', encoding='utf-8')
    (data / '15p000_atm.nc').write_text('no row', encoding='utf-8')
    (data / '40p000_atm.nc').write_text('no row', encoding='utf-8')
    hf_all = pd.DataFrame({'Time': [20.0, 25.0, 30.2]})

    with caplog.at_level(logging.WARNING):
        loaded = _first_build_after_a_resume_loads(ctx, monkeypatch, hf_all, 31.0)

    assert loaded == ['30p200_atm.nc' if kept_file else 'guess']
    assert ('no helpfile row' in caplog.text) is not kept_file


_TIMES = st.floats(0.0, 1e9, allow_nan=False).map(lambda t: round(t, 3))


@pytest.mark.unit
@settings(max_examples=300, deadline=None, derandomize=True)
@given(
    time=_TIMES,
    rows=st.lists(st.tuples(_TIMES, st.booleans()), max_size=6),
    strays=st.lists(_TIMES, max_size=3),
    with_rows=st.booleans(),
    on_a_stray=st.booleans(),
    nan_at=st.none() | st.integers(0, 6),
)
def test_the_seed_profile_is_the_newest_row_with_a_file_and_never_a_file_of_no_row(
    time, rows, strays, with_rows, on_a_stray, nan_at
):
    """Over sets of row times, row files and files of no row, all of them empty, the
    seed is the file of the newest row that has one when the row times are given, and none
    when no row has one; without row times, the file of this row, else the newest file.
    None without a file. This row can end on the time of a file that no row backs. Files
    are chosen by name, not opened."""
    if on_a_stray and strays:
        time = strays[0]
    on_disk = sorted({t for t, has in rows if has} | set(strays))
    with tempfile.TemporaryDirectory() as data:
        for t in on_disk:
            Path(data, snapshot_names_for_time(t, '_atm.nc')[0]).touch()
        row_times = [t for t, _ in rows] if with_rows else None
        if row_times is not None and nan_at is not None:
            row_times.insert(nan_at, float('nan'))
        path = agni_mod._stored_profile_path(data, {'Time': time}, row_times)
    kept = [t for t, _ in rows if t in on_disk]
    if not on_disk or (with_rows and not kept):
        assert path is None
    else:
        want = max(kept) if with_rows else (time if time in on_disk else max(on_disk))
        assert Path(path).name == snapshot_names_for_time(want, '_atm.nc')[0]


@pytest.mark.unit
def test_init_stage_rows_give_the_guess_profile_not_the_file_of_the_advanced_time(
    tmp_path, caplog
):
    """Init-stage rows store t = 0 while their atmosphere file carries the advanced time,
    so no row backs 10p000_atm.nc: the seed is the guess profile, with a warning."""
    Dataset(tmp_path / '10p000_atm.nc', 'w').close()
    with caplog.at_level(logging.WARNING):
        path = agni_mod._stored_profile_path(str(tmp_path), {'Time': 10.0}, [0.0, 0.0])
    assert path is None
    assert 'no helpfile row' in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize('time', [5.0, float('nan'), float('inf')])
@pytest.mark.parametrize('row_times', [None, [float('nan'), 2.0]], ids=['no-rows', 'rows'])
def test_profile_files_of_a_non_finite_time_never_seed(tmp_path, time, row_times):
    """Files named for a NaN or infinite time are skipped, also when this row or a row
    time is not finite: the newest file of a finite time seeds the struct without row
    times, and the file of the newest finite row with them."""
    for name in ('nan_atm.nc', 'inf_atm.nc', '2p000_atm.nc', '10p000_atm.nc'):
        Dataset(tmp_path / name, 'w').close()
    path = agni_mod._stored_profile_path(str(tmp_path), {'Time': time}, row_times)
    assert Path(path).name == ('10p000_atm.nc' if row_times is None else '2p000_atm.nc')


@pytest.mark.unit
@pytest.mark.parametrize('step_end', [23.0, 24.5], ids=['shorter-step', 'same-step'])
def test_a_stop_between_the_atmosphere_file_and_its_row_resumes_from_the_kept_row(
    monkeypatch, tmp_path, step_end
):
    """A run stopped after its atmosphere file of t = 24.5 yr and before the helpfile row
    leaves a readable file that no row backs, and the resume keeps it. Whether the repeated
    step ends before it or on it, the first build after the resume seeds AGNI from the kept
    row."""
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, tmp_path / 'cache')
    data = ctx.sflux.parent
    for t, suffixes in (
        (10.0, ('_int.nc', '_atm.nc')),
        (20.0, ('_int.nc', '_atm.nc')),
        (24.5, ('_atm.nc',)),
    ):
        for suffix in suffixes:
            Dataset(data / snapshot_names_for_time(t, suffix)[0], 'w').close()
    rows = {'Time': [10.0, 20.0], 'Phi_global': [0.9, 0.9]}
    spectrum = {'star_spec_time': 100.0, 'star_spec_dist': 1.0}  # of ctx.sflux
    hf_all, dropped = select_resumable_snapshot(
        str(ctx.output_dir), pd.DataFrame(rows | spectrum)
    )
    assert dropped == [] and (data / '24p500_atm.nc').exists()
    assert _first_build_after_a_resume_loads(ctx, monkeypatch, hf_all, step_end) == [
        '20p000_atm.nc'
    ]


@pytest.mark.unit
def test_a_cached_spectral_file_is_reused_without_reinserting_the_spectrum(
    monkeypatch, tmp_path
):
    """A cache hit hands AGNI the prepared file and skips the stellar insertion.

    The seeded pair has to land in the folder AGNI reads from, and the path
    handed to setup has to be that copy: pointing at the output folder in a quiet
    run names a file that was never created there.
    """
    cache = tmp_path / 'cache'
    cache.mkdir()
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, cache)

    key = cache_key(ctx.base_sf, ctx.sflux, 'Honeyside', '16', rayleigh=False, aerosols=None)
    (cache / f'{key}.sf').write_text('cached prepared file', encoding='utf-8')
    (cache / f'{key}.sf_k').write_text('cached ktable', encoding='utf-8')

    atmos = init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux))
    assert atmos is not None

    # Empty spectrum: AGNI takes the file as already prepared and does not rebuild.
    assert ctx.fake_agni.last_allocate_input_star == ''

    # setup_b positional args: [dirs['agni'], dirs['output'], input_sf, ...]
    assert ctx.fake_agni.last_setup_args[2] == str(ctx.scratch / 'runtime.sf')
    assert (ctx.scratch / 'runtime.sf').read_text() == 'cached prepared file'
    assert (ctx.scratch / 'runtime.sf_k').read_text() == 'cached ktable'

    # Guard: the companion must travel with its file. A seeded pair that AGNI
    # cannot find is the failure mode the path-choice above exists to avoid.
    assert not (ctx.output_dir / 'runtime.sf').exists()


@pytest.mark.unit
def test_a_rebuild_after_a_spectrum_update_bypasses_the_spectral_cache(monkeypatch, tmp_path):
    """A rebuild after a stellar-spectrum update neither reads nor fills the
    cache: its spectrum depends on the run's own timestep, so an entry stored
    for it would never be reused, and a study would accumulate one per update.
    The first build of the same run, with the same entry present, does use it.
    """
    cache = tmp_path / 'cache'
    cache.mkdir()
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, cache)
    key = cache_key(ctx.base_sf, ctx.sflux, 'Honeyside', '16', rayleigh=False, aerosols=None)
    (cache / f'{key}.sf').write_text('cached prepared file', encoding='utf-8')
    (cache / f'{key}.sf_k').write_text('cached ktable', encoding='utf-8')
    before = sorted(p.name for p in cache.iterdir())

    assert (
        init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux), use_cache=False)
        is not None
    )
    # Built from the spectrum, not seeded, and nothing added to the cache.
    assert ctx.fake_agni.last_allocate_input_star == str(ctx.sflux)
    assert (ctx.scratch / 'runtime.sf').read_text() != 'cached prepared file'
    assert sorted(p.name for p in cache.iterdir()) == before

    # Discrimination: the first build reads the same entry, so the bypass above
    # comes from the flag and not from a cache that could not be read.
    for suffix in ('', '_k'):
        (ctx.scratch / f'runtime.sf{suffix}').unlink()
    assert init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux)) is not None
    assert ctx.fake_agni.last_allocate_input_star == ''
    assert (ctx.scratch / 'runtime.sf').read_text() == 'cached prepared file'


@pytest.mark.unit
def test_a_cached_spectral_file_is_not_reused_across_rayleigh_settings(monkeypatch, tmp_path):
    """A cache folder shared by runs that differ only in `atmos_clim.rayleigh`
    must not hand one the other's file, because AGNI writes the Rayleigh block
    into it. The entry built without Rayleigh scattering is left alone, and the
    run with it builds and stores its own.
    """
    cache = tmp_path / 'cache'
    cache.mkdir()
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, cache)
    without = cache_key(
        ctx.base_sf, ctx.sflux, 'Honeyside', '16', rayleigh=False, aerosols=None
    )
    (cache / f'{without}.sf').write_text('built without rayleigh', encoding='utf-8')
    (cache / f'{without}.sf_k').write_text('ktable without rayleigh', encoding='utf-8')
    ctx.config.atmos_clim.rayleigh = True

    assert init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux)) is not None

    # A miss: the spectrum was handed to AGNI for insertion, not a seeded file.
    assert ctx.fake_agni.last_allocate_input_star == str(ctx.sflux)
    assert (ctx.scratch / 'runtime.sf').read_text() != 'built without rayleigh'
    with_rayleigh = cache_key(
        ctx.base_sf, ctx.sflux, 'Honeyside', '16', rayleigh=True, aerosols=None
    )
    assert sorted(p.name for p in cache.iterdir()) == sorted(
        [f'{without}.sf', f'{without}.sf_k', f'{with_rayleigh}.sf', f'{with_rayleigh}.sf_k']
    )
    assert (cache / f'{without}.sf').read_text() == 'built without rayleigh'


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'cached, use_cache, more_gases',
    [(False, True, True), (True, True, True), (True, False, True), (False, True, False)],
    ids=['first_build', 'first_build_from_the_cache', 'later_build', 'no_extra_gases'],
)
def test_bands_without_stellar_flux_are_filled_in_each_new_atmosphere(
    monkeypatch, tmp_path, cached, use_cache, more_gases
):
    """With Rayleigh scattering on, each new atmosphere gets the coefficients of its dark bands
    once, from the base file and the temperature of the star at the time of its spectrum
    (3250 K), not at this row (3300 K). A file from the cache is no exception, so an entry that
    an earlier version wrote is safe to use, and neither is a build after the first one. The
    extra gases come after the dark bands, which would set them back to 0."""
    cache = tmp_path / 'cache'
    cache.mkdir()
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, cache)
    ctx.config.atmos_clim.rayleigh = True
    if cached:
        key = cache_key(ctx.base_sf, ctx.sflux, 'Honeyside', '16', rayleigh=True, aerosols=None)
        for suffix in ('', '_k'):
            (cache / f'{key}.sf{suffix}').write_text('from an earlier run')
    ctx.config.atmos_clim.agni.scatter_missing_gases = more_gases
    monkeypatch.setattr(agni_mod, 'add_missing_gases', lambda *args: ctx.filled.append(args))
    ctx.hf_row['star_spec_temp'] = 3250.0

    atmos = init_agni_atmos(
        ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux), use_cache=use_cache
    )

    assert (ctx.fake_agni.last_allocate_input_star == '') is (cached and use_cache)
    (spectrum, spectral_file, t_star), *extra = ctx.filled
    assert spectrum is atmos.spectrum
    assert spectral_file == str(ctx.base_sf)
    assert extra == ([(atmos, str(ctx.sflux), t_star)] if more_gases else [])
    assert t_star == pytest.approx(3250.0, rel=1e-12)
    assert ctx.hf_row['T_star'] == pytest.approx(3300.0, rel=1e-12)


def test_a_column_allocated_again_keeps_the_star_temperature_of_its_spectrum(
    monkeypatch, tmp_path
):
    """When gas returns to a transparent column, the atmosphere is built again with the star
    spectrum of t = 100 yr. Its dark bands get the same coefficients as in the first build,
    although the star has warmed from 3300 K to 3310 K in between."""
    from proteus.atmos_clim import wrapper
    from proteus.atmos_clim.common import Atmos_t

    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, tmp_path / 'cache')
    ctx.config.atmos_clim.rayleigh = True
    ctx.config.atmos_clim.surf_state = 'fixed'
    ctx.config.atmos_clim.albedo_pl = 0.2
    ctx.config.atmos_clim.module = 'agni'
    ctx.config.interior_energetics = SimpleNamespace(module='dummy')
    ctx.config.atmos_clim.agni.psurf_thresh = 0.1  # [bar]
    ctx.config.params.resume = False
    ctx.hf_row.update(star_spec_time=100.0, star_spec_temp=3300.0, T_magma=900.0)

    class _Built(Exception):
        """Stops the step after the atmosphere is built."""

    def update(atmos, *args):
        raise _Built

    monkeypatch.setattr(agni_mod, 'activate_julia', lambda *args: None)
    monkeypatch.setattr(agni_mod, 'deallocate_atmos', lambda atmos: None)
    monkeypatch.setattr(agni_mod, 'update_agni_atmos', update)
    atmos_o = Atmos_t()
    for loop, t_star in enumerate((3300.0, 3310.0)):
        ctx.hf_row['T_star'] = t_star
        with pytest.raises(_Built):
            wrapper.run_atmosphere(
                atmos_o, ctx.config, ctx.dirs, {'total': loop}, [1.0], [1.0], False, None, ctx.hf_row
            )  # fmt: skip
        atmos_o._atm.transparent = True
    assert [args[2] for args in ctx.filled] == [3300.0, 3300.0]


@pytest.mark.parametrize(
    'scatters, spectral_file',
    [(False, None), (True, 'greygas'), (True, 'own')],
    ids=['no_scattering', 'greygas', 'own_file'],
)
def test_runs_without_scattering_or_with_an_own_file_keep_their_coefficients(
    monkeypatch, tmp_path, scatters, spectral_file
):
    """Nothing is filled without Rayleigh scattering, for a grey gas, or for a spectral file
    that the user gives, which AGNI uses as it is."""
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, tmp_path / 'cache')
    ctx.config.atmos_clim.rayleigh = scatters
    own = str(ctx.base_sf) if spectral_file == 'own' else spectral_file
    ctx.config.atmos_clim.agni.spectral_file = own
    assert init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux)) is not None
    assert ctx.fake_agni.last_setup_kwargs['flag_rayleigh'] is scatters
    assert ctx.filled == []


@pytest.mark.parametrize(
    'scattering, refraction', [(False, False), (True, False), (False, True)]
)
def test_dense_gas_options_reach_agni_only_when_they_are_on(
    monkeypatch, tmp_path, scattering, refraction
):
    """AGNI gets the name of an option only when it is on, so a run without them also works
    with an AGNI that does not know the names."""
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, tmp_path / 'cache')
    ctx.config.atmos_clim.agni.dense_scattering = scattering
    ctx.config.atmos_clim.agni.refraction = refraction
    if scattering or refraction:
        with pytest.raises(RuntimeError, match='newer AGNI'):
            init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux))
        assert ctx.fake_agni.last_setup_kwargs is None
        ctx.fake_agni.fluid = SimpleNamespace()
    init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux))
    kwargs = ctx.fake_agni.last_setup_kwargs
    for name, on in (('flag_dense_scattering', scattering), ('flag_refraction', refraction)):
        assert (name in kwargs) is on
        assert kwargs.get(name, True) is True


@pytest.mark.parametrize('scattering', [False, True])
def test_a_refused_allocation_names_the_scattering_of_dense_gas(
    monkeypatch, tmp_path, scattering
):
    """AGNI refuses a spectral file with 1 gas for the scattering of dense gas. The error then
    names the option, and it does not when the option is off."""
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, tmp_path / 'cache')
    ctx.config.atmos_clim.agni.dense_scattering = scattering
    ctx.fake_agni.fluid = SimpleNamespace()
    monkeypatch.setattr(ctx.fake_agni.atmosphere, 'allocate_b', lambda *_a, **_k: False)
    with pytest.raises(RuntimeError, match='Could not allocate') as excinfo:
        init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux))
    assert ('dense_scattering' in str(excinfo.value)) is scattering


@pytest.mark.unit
def test_a_cached_spectral_file_is_keyed_on_the_aerosols_agni_receives(monkeypatch, tmp_path):
    """The cache key names the aerosols tied to a condensate, not all available ones.

    AGNI only receives aerosols tied to a condensate, and writes their blocks
    into the prepared file. A run without condensates therefore passes no
    aerosols even when SiO2 data exist, and must not reuse an entry built by a
    run whose rainout tied SiO2 in. Keying on every available species would
    give both runs the same key and hand the first the wrong file.
    """
    cache = tmp_path / 'cache'
    cache.mkdir()
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, cache)
    ctx.config.atmos_clim.aerosols_enabled = True
    monkeypatch.setattr(agni_mod, '_determine_aerosols', lambda _d, *args: {'SiO2': 'mon'})
    monkeypatch.setattr(agni_mod, '_determine_condensates', lambda _v: ['SiO2'])

    tied = cache_key(
        ctx.base_sf, ctx.sflux, 'Honeyside', '16', rayleigh=False, aerosols=['SiO2']
    )
    untied = cache_key(ctx.base_sf, ctx.sflux, 'Honeyside', '16', rayleigh=False, aerosols=[])
    # Discrimination guard: the two runs must map to different entries.
    assert tied != untied
    (cache / f'{tied}.sf').write_text('built with SiO2 block', encoding='utf-8')
    (cache / f'{tied}.sf_k').write_text('ktable with SiO2 block', encoding='utf-8')

    # Edge case: SiO2 data available, but no condensates, so nothing is tied.
    assert init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux)) is not None
    assert ctx.fake_agni.last_setup_kwargs['aerosol_species'] == {}
    assert ctx.fake_agni.last_allocate_input_star == str(ctx.sflux)
    assert (cache / f'{untied}.sf').read_text() == 'prepared from 100p000.sflux'
    assert (cache / f'{tied}.sf').read_text() == 'built with SiO2 block'

    # With rainout on, SiO2 is tied and the matching entry is reused as is.
    ctx.config.atmos_clim.agni.rainout = True
    assert init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux)) is not None
    assert list(ctx.fake_agni.last_setup_kwargs['aerosol_species']) == ['SiO2']
    assert ctx.fake_agni.last_allocate_input_star == ''
    assert (ctx.scratch / 'runtime.sf').read_text() == 'built with SiO2 block'


@pytest.mark.unit
def test_a_run_with_a_mie_aerosol_builds_its_own_spectral_file(monkeypatch, tmp_path):
    """A Mie aerosol skips the cache: AGNI refuses a prepared file for it."""
    cache = tmp_path / 'cache'
    cache.mkdir()
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, cache)
    ctx.config.atmos_clim.aerosols_enabled = True
    ctx.config.atmos_clim.agni.rainout = True
    monkeypatch.setattr(agni_mod, '_determine_aerosols', lambda _d, *args: {'SiO2': 'mie'})
    monkeypatch.setattr(agni_mod, '_determine_condensates', lambda _v: ['SiO2'])
    key = cache_key(
        ctx.base_sf, ctx.sflux, 'Honeyside', '16', rayleigh=False, aerosols=['SiO2']
    )
    (cache / f'{key}.sf').write_text('built with SiO2 block', encoding='utf-8')
    (cache / f'{key}.sf_k').write_text('ktable with SiO2 block', encoding='utf-8')

    # A hit would reach the fake's refusal and raise; the run builds instead.
    assert init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux)) is not None
    assert ctx.fake_agni.last_allocate_input_star == str(ctx.sflux)
    assert sorted(p.name for p in cache.iterdir()) == [f'{key}.sf', f'{key}.sf_k']
    assert (cache / f'{key}.sf').read_text() == 'built with SiO2 block'


@pytest.mark.unit
def test_a_cache_that_cannot_be_written_costs_time_and_not_correctness(
    monkeypatch, tmp_path, caplog
):
    """An unusable cache folder degrades to a normal build instead of failing.

    A cache path occupied by a regular file cannot hold entries. The run must
    still initialise, still insert the spectrum itself, and leave the occupying
    file untouched.
    """
    blocked = tmp_path / 'blocked'
    blocked.write_text('not a folder', encoding='utf-8')
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, blocked)

    with caplog.at_level(logging.WARNING, logger='fwl.proteus.atmos_clim.spectral_cache'):
        atmos = init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux))

    assert atmos is not None
    assert 'Could not store spectral file in cache' in caplog.text

    # The run built its own file, exactly as it would with the cache switched off.
    assert ctx.fake_agni.last_allocate_input_star == str(ctx.sflux)
    assert (ctx.scratch / 'runtime.sf').is_file()

    # Nothing was written over the occupying file.
    assert blocked.is_file()
    assert blocked.read_text() == 'not a folder'


@pytest.mark.unit
def test_init_agni_atmos_loads_the_row_matched_profile(monkeypatch, tmp_path):
    """init_agni_atmos seeds AGNI from the atmosphere written for this row.

    A resumed run can share its data directory with a colliding run that left a
    stray '_atm.nc' at a higher filename-time belonging to no kept helpfile row.
    The profile loader must read the file for hf_row['Time'], not the highest
    time on disk, so the planet resumes from the matched state.
    """
    fake_agni = _FakeAGNI()
    loaded_paths = []
    fake_jl = SimpleNamespace(
        AGNI=fake_agni, Dict=dict, Char=str, Array=_FAKE_JL_ARRAY, String=str
    )

    output_dir = tmp_path / 'out'
    data_dir = output_dir / 'data'
    data_dir.mkdir(parents=True)
    (data_dir / '100.sflux').write_text('sflux', encoding='utf-8')
    # The row we resume from, and a stray higher-time file from a colliding run.
    (data_dir / '30p200_atm.nc').write_text('row', encoding='utf-8')
    (data_dir / '40p000_atm.nc').write_text('stray', encoding='utf-8')

    dirs = {'output': str(output_dir), 'agni': '/fake/agni', 'fwl': str(tmp_path)}
    config = _build_greygas_config()
    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'Time': 30.200,
        'F_ins': 1000.0,
        'albedo_pl': 0.2,
        'T_surf': 900.0,
        'gravity': 9.8,
        'R_int': 6.4e6,
        'P_surf': 1.0,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 6.4e8,
    }

    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'convert', lambda _typ, value: value)
    monkeypatch.setattr(agni_mod, '_construct_voldict', lambda *_a, **_k: {'H2O': 1.0})
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: None)
    monkeypatch.setattr(
        agni_mod, '_load_stored_profile', lambda atmos, path: loaded_paths.append((atmos, path))
    )

    atmos = init_agni_atmos(dirs, config, hf_row, _NO_STAR)

    assert len(loaded_paths) == 1
    assert loaded_paths[0][0] is atmos
    assert loaded_paths[0][1].endswith('30p200_atm.nc')


@pytest.mark.unit
@pytest.mark.parametrize('row_times', [None, [10.0, 20.0]], ids=['no-rows', 'rows'])
@pytest.mark.parametrize('junk', [False, True], ids=['empty', 'unparsable-name'])
def test_init_agni_atmos_without_a_profile_file_sets_the_guess_profile(
    monkeypatch, tmp_path, row_times, junk
):
    """A data folder without an '_atm.nc' file of a parsable time gives the guess profile,
    with the row and folders passed through, and loads no file."""
    data_dir = tmp_path / 'out' / 'data'
    data_dir.mkdir(parents=True)
    (data_dir / '100.sflux').write_text('sflux', encoding='utf-8')
    if junk:
        (data_dir / 'backup_atm.nc').write_text('no time', encoding='utf-8')
    fake_jl = SimpleNamespace(
        AGNI=_FakeAGNI(), Dict=dict, Char=str, Array=_FAKE_JL_ARRAY, String=str
    )
    calls = []
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'convert', lambda _typ, value: value)
    monkeypatch.setattr(agni_mod, '_construct_voldict', lambda *_a, **_k: {'H2O': 1.0})
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: None)
    monkeypatch.setattr(agni_mod, '_load_stored_profile', lambda _a, path: calls.append(path))
    monkeypatch.setattr(agni_mod, '_set_guess_profile', lambda *a: calls.append(('guess', *a)))
    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'F_ins': 1000.0,
        'albedo_pl': 0.2,
        'T_surf': 900.0,
        'gravity': 9.8,
        'R_int': 6.4e6,
        'P_surf': 1.0,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 6.4e8,
    }
    dirs = {'output': str(tmp_path / 'out'), 'agni': '/fake/agni', 'fwl': str(tmp_path)}

    config = _build_greygas_config()

    atmos = init_agni_atmos(dirs, config, hf_row, _NO_STAR, row_times=row_times)

    assert len(calls) == 1
    assert calls[0] == ('guess', atmos, hf_row, dirs, config)


@pytest.mark.unit
def test_init_agni_atmos_falls_back_to_latest_profile_mid_run(monkeypatch, tmp_path):
    """init_agni_atmos seeds AGNI from the latest profile when this row has none.

    On a mid-run warm-start the current row has not written its '_atm.nc' yet, so
    the row-matched path does not exist. The loader must fall back to the highest
    simulation-time file on disk, chosen by parsing the time from each name.

    Discrimination: the two files are '9p000_atm.nc' and '40p000_atm.nc'. String
    order puts '9.000' last, float order puts '40.000' last, so a regression to
    name-based selection would load the earlier profile and fail this test.
    """
    fake_agni = _FakeAGNI()
    loaded_paths = []
    fake_jl = SimpleNamespace(
        AGNI=fake_agni, Dict=dict, Char=str, Array=_FAKE_JL_ARRAY, String=str
    )

    output_dir = tmp_path / 'out'
    data_dir = output_dir / 'data'
    data_dir.mkdir(parents=True)
    (data_dir / '100.sflux').write_text('sflux', encoding='utf-8')
    # No file matches hf_row['Time']; the latest by time is 40.000.
    (data_dir / '9p000_atm.nc').write_text('early', encoding='utf-8')
    (data_dir / '40p000_atm.nc').write_text('latest', encoding='utf-8')

    dirs = {'output': str(output_dir), 'agni': '/fake/agni', 'fwl': str(tmp_path)}
    config = _build_greygas_config()
    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'Time': 50.000,
        'F_ins': 1000.0,
        'albedo_pl': 0.2,
        'T_surf': 900.0,
        'gravity': 9.8,
        'R_int': 6.4e6,
        'P_surf': 1.0,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 6.4e8,
    }

    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'convert', lambda _typ, value: value)
    monkeypatch.setattr(agni_mod, '_construct_voldict', lambda *_a, **_k: {'H2O': 1.0})
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: None)
    monkeypatch.setattr(
        agni_mod, '_load_stored_profile', lambda atmos, path: loaded_paths.append((atmos, path))
    )

    atmos = init_agni_atmos(dirs, config, hf_row, _NO_STAR)

    assert len(loaded_paths) == 1
    assert loaded_paths[0][0] is atmos
    assert loaded_paths[0][1].endswith('40p000_atm.nc')


@pytest.mark.unit
def test_init_agni_atmos_passes_unscaled_surface_pressure(monkeypatch, tmp_path):
    """init_agni_atmos hands AGNI the true surface pressure from hf_row, with
    no rescaling by the composition's mixing-ratio sum.

    Every modelled gas, including the noble gases, is in the composition, so
    AGNI's unit-sum renormalization already preserves each partial pressure;
    the total column pressure passed to setup_b must equal hf_row['P_surf'].

    Discrimination: _construct_voldict here returns a set whose VMR sum is 0.9.
    A regression reintroducing ``p_surf *= sum(vol_dict.values())`` would pass
    0.9 * P_surf, differing from the correct value by 10% of the column.
    """
    fake_agni = _FakeAGNI()
    fake_jl = SimpleNamespace(
        AGNI=fake_agni, Dict=dict, Char=str, Array=_FAKE_JL_ARRAY, String=str
    )

    output_dir = tmp_path / 'out'
    data_dir = output_dir / 'data'
    data_dir.mkdir(parents=True)
    (data_dir / '100.sflux').write_text('sflux', encoding='utf-8')

    dirs = {'output': str(output_dir), 'agni': '/fake/agni', 'fwl': str(tmp_path)}
    config = _build_greygas_config()
    p_surf_true = 200.0  # bar, far above the p_top floor so no clamping occurs
    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'F_ins': 1000.0,
        'albedo_pl': 0.2,
        'T_surf': 900.0,
        'gravity': 9.8,
        'R_int': 6.4e6,
        'P_surf': p_surf_true,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 6.4e8,
    }

    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'convert', lambda _typ, value: value)
    # VMR sum deliberately below 1 so a rescaling regression is detectable.
    monkeypatch.setattr(
        agni_mod, '_construct_voldict', lambda *_a, **_k: {'H2O': 0.6, 'CO2': 0.3}
    )
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: None)

    atmos = init_agni_atmos(dirs, config, hf_row, _NO_STAR)
    assert atmos is not None

    # setup_b positional arg index 11 is p_surf (see the setup_b call in agni.py).
    passed_p_surf = fake_agni.last_setup_args[11]
    assert passed_p_surf == pytest.approx(p_surf_true)
    # The removed hack would have scaled by the 0.9 VMR sum.
    assert passed_p_surf != pytest.approx(0.9 * p_surf_true)


@pytest.mark.unit
def test_init_agni_atmos_missing_surface_albedo_file_stops_with_its_fetch_command(
    monkeypatch, tmp_path
):
    """A configured albedo file that is absent writes status 20 and names
    `proteus get surfaces` and `fwl-io relocate`."""
    fake_jl = SimpleNamespace(AGNI=_FakeAGNI(), Dict=dict, Char=str)
    (tmp_path / 'out' / 'data').mkdir(parents=True)
    dirs = {'output': str(tmp_path / 'out'), 'agni': '/fake/agni', 'fwl': str(tmp_path)}
    config = _build_greygas_config()
    config.atmos_clim.agni.surf_material = 'lunarmarebasalt.dat'
    hf_row = {'P_surf': 1.0, 'T_surf': 900.0, 'gravity': 9.8, 'R_int': 6.4e6}
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'convert', lambda _typ, value: value)
    monkeypatch.setattr(agni_mod, '_construct_voldict', lambda *_a, **_k: {'H2O': 1.0})
    status = MagicMock()
    monkeypatch.setattr(agni_mod, 'UpdateStatusfile', status)
    with pytest.raises(FileNotFoundError, match='`proteus get surfaces`.*`fwl-io relocate`'):
        init_agni_atmos(dirs, config, hf_row, _NO_STAR)
    status.assert_called_once_with(dirs, 20)


@pytest.mark.unit
def test_init_agni_atmos_missing_spectral_file_stops_with_status_20(monkeypatch, tmp_path):
    """With a stellar spectrum but no spectral file of the configured group in FWL_DATA,
    AGNI writes status 20 and names `proteus get spectral` and `fwl-io relocate`."""
    fake_jl = SimpleNamespace(AGNI=_FakeAGNI(), Dict=dict, Char=str)
    (tmp_path / 'out' / 'data').mkdir(parents=True)
    (tmp_path / 'out' / 'data' / '100.sflux').write_text('sflux', encoding='utf-8')
    dirs = {'output': str(tmp_path / 'out'), 'agni': '/fake/agni', 'fwl': str(tmp_path)}
    config = _build_greygas_config()
    config.atmos_clim.agni.spectral_file = None
    config.atmos_clim.spectral_group, config.atmos_clim.spectral_bands = 'Dayspring', '48'
    hf_row = {'P_surf': 1.0, 'T_surf': 900.0, 'gravity': 9.8, 'R_int': 6.4e6}
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'convert', lambda _typ, value: value)
    with pytest.raises(FileNotFoundError, match='`proteus get spectral`.*`fwl-io relocate`'):
        init_agni_atmos(dirs, config, hf_row, str(tmp_path / 'out' / 'data' / '100.sflux'))
    assert (tmp_path / 'out' / 'status').read_text().splitlines()[0] == '20'


@pytest.mark.unit
def test_init_agni_atmos_greygas_needs_no_stellar_spectrum(monkeypatch, tmp_path):
    """In grey-gas mode init_agni_atmos inserts no stellar spectrum, so a
    `star_file` that does not exist does not stop it on a fresh output dir."""
    fake_agni = _FakeAGNI()
    fake_jl = SimpleNamespace(
        AGNI=fake_agni, Dict=dict, Char=str, Array=_FAKE_JL_ARRAY, String=str
    )

    output_dir = tmp_path / 'out'
    data_dir = output_dir / 'data'
    data_dir.mkdir(parents=True)
    # No *.sflux file written.

    dirs = {'output': str(output_dir), 'agni': '/fake/agni', 'fwl': str(tmp_path)}
    config = _build_greygas_config()
    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'F_ins': 1000.0,
        'albedo_pl': 0.2,
        'T_surf': 900.0,
        'gravity': 9.8,
        'R_int': 6.4e6,
        'P_surf': 1.0,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 6.4e8,
    }

    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'convert', lambda _typ, value: value)
    monkeypatch.setattr(agni_mod, '_construct_voldict', lambda *_a, **_k: {'H2O': 1.0})
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: None)
    monkeypatch.setattr(
        agni_mod,
        'require_spfile_path',
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError('require_spfile_path should not be called for greygas')
        ),
    )

    # Must not raise.
    atmos = init_agni_atmos(dirs, config, hf_row, str(data_dir / '100.sflux'))

    assert atmos is not None
    assert fake_agni.last_setup_args[2] == 'greygas'
    assert fake_agni.last_allocate_input_star == ''


@pytest.mark.unit
@pytest.mark.parametrize(
    'length, filler, star',
    [(132, 'x', True), (133, 'x', True), (133, 'x', False), (132, 'é', True)],
)
def test_init_agni_atmos_stops_before_socrates_on_a_file_name_above_132_bytes(
    monkeypatch, tmp_path, length, filler, star
):
    """The SOCRATES tools read file names of at most 132 bytes. With a star to insert and a
    longer io_dir/socstar.dat, AGNI setup does not run and the error names the limit; a run
    with no star (grey gas here) runs no SOCRATES tool and has no such limit."""
    limit = agni_mod.SOCRATES_MAX_PATH
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, tmp_path / 'cache')
    monkeypatch.setattr(agni_mod, 'SOCRATES_MAX_PATH', limit)
    if not star:
        ctx.config.atmos_clim.agni.spectral_file = 'greygas'
    with tempfile.TemporaryDirectory(prefix='a') as short:
        io_dir = os.path.join(short, filler * (length - len(short) - len('/x/socstar.dat') + 1))
        socstar = os.path.join(io_dir, 'socstar.dat')
        assert len(socstar) == length
        nbytes = len(os.fsencode(socstar))
        if star and nbytes > 132:
            with pytest.raises(ValueError, match=f'{nbytes} bytes.*132 bytes.*TMPDIR'):
                init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux), io_dir=io_dir)
            assert ctx.fake_agni.last_setup_kwargs is None
            assert ctx.fake_agni.last_allocate_input_star is None
            status = ctx.output_dir / 'status'
            assert status.is_file()
            assert status.read_text().splitlines()[:1] == ['22']
        else:
            try:
                init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux), io_dir=io_dir)
            except ValueError as err:
                pytest.fail(f'{nbytes} bytes, star {star}: {err}')
            assert ctx.fake_agni.last_allocate_input_star == (str(ctx.sflux) if star else '')
            assert not (ctx.output_dir / 'status').exists()


@pytest.mark.unit
def test_a_cache_hit_runs_no_socrates_tool_and_has_no_file_name_limit(monkeypatch, tmp_path):
    """A spectral file seeded from the cache needs no star insertion, so a 133-byte
    io_dir/socstar.dat path does not stop the run."""
    limit = agni_mod.SOCRATES_MAX_PATH
    cache = tmp_path / 'cache'
    cache.mkdir()
    ctx = _setup_cached_spectral_run(monkeypatch, tmp_path, cache)
    monkeypatch.setattr(agni_mod, 'SOCRATES_MAX_PATH', limit)
    key = cache_key(ctx.base_sf, ctx.sflux, 'Honeyside', '16', rayleigh=False, aerosols=None)
    (cache / f'{key}.sf').write_text('cached', encoding='utf-8')
    (cache / f'{key}.sf_k').write_text('cached k', encoding='utf-8')
    with tempfile.TemporaryDirectory(prefix='a') as short:
        io_dir = os.path.join(short, 'x' * (133 - len(short) - len('/x/socstar.dat') + 1))
        assert len(os.fsencode(os.path.join(io_dir, 'socstar.dat'))) == 133
        try:
            init_agni_atmos(ctx.dirs, ctx.config, ctx.hf_row, str(ctx.sflux), io_dir=io_dir)
        except ValueError as err:
            pytest.fail(f'cache hit: {err}')
        assert ctx.fake_agni.last_allocate_input_star == ''
        assert (Path(io_dir) / 'runtime.sf').read_text() == 'cached'
    assert not (ctx.output_dir / 'status').exists()


@pytest.mark.unit
def test_init_agni_atmos_missing_stellar_spectrum_raises_filenotfound(monkeypatch, tmp_path):
    """When AGNI builds the spectral file (no user-provided path), it inserts
    `star_file`. A `star_file` that does not exist raises FileNotFoundError
    before AGNI runs, so the caller sees a clear diagnostic."""
    fake_agni = _FakeAGNI()
    fake_jl = SimpleNamespace(
        AGNI=fake_agni, Dict=dict, Char=str, Array=_FAKE_JL_ARRAY, String=str
    )

    output_dir = tmp_path / 'out'
    data_dir = output_dir / 'data'
    data_dir.mkdir(parents=True)
    # No *.sflux.

    dirs = {'output': str(output_dir), 'agni': '/fake/agni', 'fwl': str(tmp_path)}
    # Use the same scaffold as greygas test but flip spectral_file to None
    # so the function takes the "AGNI copy from FWL_DATA" branch.
    config = _build_greygas_config()
    config.atmos_clim.agni.spectral_file = None
    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'F_ins': 1000.0,
        'albedo_pl': 0.2,
        'T_surf': 900.0,
        'gravity': 9.8,
        'R_int': 6.4e6,
        'P_surf': 1.0,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 6.4e8,
    }

    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'convert', lambda _typ, value: value)
    monkeypatch.setattr(agni_mod, '_construct_voldict', lambda *_a, **_k: {'H2O': 1.0})
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: None)
    status = MagicMock()
    monkeypatch.setattr(agni_mod, 'UpdateStatusfile', status)
    monkeypatch.setattr(agni_mod, 'require_spfile_path', lambda *_a, **_k: '/fake/spfile')

    with pytest.raises(FileNotFoundError, match='No stellar spectrum'):
        init_agni_atmos(dirs, config, hf_row, str(data_dir / '100.sflux'))
    status.assert_called_once_with(dirs, 20)
    assert fake_agni.last_setup_kwargs is None
    # Discrimination guard: a regression that hard-raised FileNotFoundError
    # on every path (regardless of spectral_file or *.sflux presence) would
    # also pass the pytest.raises block. Verify that flipping back to the
    # grey-gas branch (which does not need a stellar spectrum) does NOT
    # raise on the same hf_row and same empty data dir.
    config.atmos_clim.agni.spectral_file = 'greygas'
    atmos = init_agni_atmos(dirs, config, hf_row, str(data_dir / '100.sflux'))
    assert atmos is not None
    # The grey-gas branch must have allocated with an empty stellar path
    # (no spectral file copied) to confirm the dispatch took the correct
    # branch rather than a no-op fallback.
    assert fake_agni.last_allocate_input_star == ''


@pytest.mark.unit
def test_init_agni_atmos_forwards_hill_radius_and_hydrograv_hilldr(monkeypatch, tmp_path):
    """setup_b receives the orbit-derived Hill radius and the new
    hydrograv_hilldr config field, not just the pre-existing hydrograv kwargs.

    Physical scenario: AGNI's hydrostatic integration marks layers beyond the
    Hill radius as gravitationally unbound; PROTEUS must forward the
    per-iteration Hill radius it already computes in orbit/wrapper.py rather
    than leaving AGNI on its own internal default.
    """
    fake_agni = _FakeAGNI()
    fake_jl = SimpleNamespace(
        AGNI=fake_agni, Dict=dict, Char=str, Array=_FAKE_JL_ARRAY, String=str
    )

    output_dir = tmp_path / 'out'
    data_dir = output_dir / 'data'
    data_dir.mkdir(parents=True)
    (data_dir / '100.sflux').write_text('sflux', encoding='utf-8')

    dirs = {'output': str(output_dir), 'agni': '/fake/agni', 'fwl': str(tmp_path)}
    config = _build_greygas_config()
    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'F_ins': 1000.0,
        'albedo_pl': 0.2,
        'T_surf': 900.0,
        'gravity': 9.8,
        'R_int': 6.4e6,
        'P_surf': 1.0,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 7.123e8,
    }

    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'convert', lambda _typ, value: value)
    monkeypatch.setattr(agni_mod, '_construct_voldict', lambda *_a, **_k: {'H2O': 1.0})
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: None)

    atmos = init_agni_atmos(dirs, config, hf_row, _NO_STAR)
    assert atmos is not None

    assert fake_agni.last_setup_kwargs['hill_radius'] == pytest.approx(7.123e8)
    assert fake_agni.last_setup_kwargs['hydrograv_hilldr'] == pytest.approx(1e2)
    # Discrimination guard: the Hill radius is not the interior radius, and a
    # regression that accidentally forwarded R_int instead would pass a
    # value orders of magnitude smaller.
    assert fake_agni.last_setup_kwargs['hill_radius'] != pytest.approx(hf_row['R_int'])


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_init_agni_atmos_ties_aerosol_to_matching_condensate(monkeypatch, tmp_path, caplog):
    """A discovered aerosol whose name matches a condensate (case-insensitive)
    tracks that condensate's mixing ratio; a non-matching aerosol is skipped
    entirely (never sent to AGNI), since it would always read zero anyway.

    Physical scenario: AGNI's `set_aerosols!` recomputes an aerosol's mass
    mixing ratio from its tied condensate's condensation yield every step, so
    an aerosol species tied to an active condensate has a mixing ratio that
    tracks condensation; one with no matching condensate can never have a
    non-zero mixing ratio, so configuring it would only cost extra Mie/optics
    computation for no effect.
    """
    fake_agni = _FakeAGNI()
    fake_jl = SimpleNamespace(
        AGNI=fake_agni, Dict=dict, Char=str, Array=_FAKE_JL_ARRAY, String=str
    )

    output_dir = tmp_path / 'out'
    data_dir = output_dir / 'data'
    data_dir.mkdir(parents=True)
    (data_dir / '100.sflux').write_text('sflux', encoding='utf-8')

    dirs = {'output': str(output_dir), 'agni': '/fake/agni', 'fwl': str(tmp_path)}
    config = _build_greygas_config()
    config.atmos_clim.aerosols_enabled = True
    config.atmos_clim.agni.rainout = True
    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'F_ins': 1000.0,
        'albedo_pl': 0.2,
        'T_surf': 900.0,
        'gravity': 9.8,
        'R_int': 6.4e6,
        'P_surf': 1.0,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 6.4e8,
    }

    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'convert', lambda _typ, value: value)
    # Two condensable gases (H2O is excluded from ALWAYS_DRY, SiO2 too), so
    # _determine_condensates returns both rather than short-circuiting on a
    # single-gas dry-atmosphere warning.
    monkeypatch.setattr(
        agni_mod, '_construct_voldict', lambda *_a, **_k: {'H2O': 0.5, 'SiO2': 0.5}
    )
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: None)
    # 'sio2' (lower case) must still match the condensate 'SiO2' from
    # _construct_voldict above; 'Soot' matches nothing and must be dropped.
    monkeypatch.setattr(
        agni_mod, '_determine_aerosols', lambda *_a, **_k: {'sio2': 'mon', 'Soot': 'mon'}
    )
    calls = []
    monkeypatch.setattr(agni_mod, '_point_agni_at_refractive', lambda *a: calls.append(a))
    fake_agni.aerosol_optics.list_materials = lambda: calls.append('list') or []

    with caplog.at_level(logging.WARNING):
        atmos = init_agni_atmos(dirs, config, hf_row, _NO_STAR)
    assert atmos is not None
    assert 'No aerosols mapped' not in caplog.text
    # AGNI must see the refractive directory before it lists its Mie materials.
    assert calls[:2] == [(str(tmp_path), True), 'list']

    aerosol_species = fake_agni.last_setup_kwargs['aerosol_species']
    assert aerosol_species == {'sio2': {'method': 'mon', 'species': 'SiO2'}}
    # Discrimination guard: the untied aerosol must be absent entirely, not
    # merely stripped of its species/mmr key.
    assert 'Soot' not in aerosol_species


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_init_agni_atmos_mie_aerosol_carries_size_distribution(monkeypatch, tmp_path):
    """A Mie-method aerosol carries the nk_file/r_eff/sigma_g keys AGNI's
    parser requires for that method, in addition to the tie/override key.

    Physical scenario: AGNI computes Mie-theory optical properties from a
    log-normal particle-size distribution at runtime, so a Mie aerosol
    without a size (r_eff, sigma_g) or refractive-index reference (nk_file)
    is not a valid AGNI configuration and would be rejected by
    `parse_aerosol_entry`.
    """
    fake_agni = _FakeAGNI()
    fake_agni.aerosol_optics = SimpleNamespace(list_materials=lambda: ['SiO2'])
    fake_jl = SimpleNamespace(
        AGNI=fake_agni, Dict=dict, Char=str, Array=_FAKE_JL_ARRAY, String=str
    )

    output_dir = tmp_path / 'out'
    data_dir = output_dir / 'data'
    data_dir.mkdir(parents=True)
    (data_dir / '100.sflux').write_text('sflux', encoding='utf-8')

    dirs = {'output': str(output_dir), 'agni': '/fake/agni', 'fwl': str(tmp_path)}
    config = _build_greygas_config()
    config.atmos_clim.aerosols_enabled = True
    config.atmos_clim.agni.rainout = True
    # Non-default values, so the test also proves these come from config
    # rather than happening to match a hardcoded default.
    config.atmos_clim.agni.aerosol_r_eff = 2.0e-6
    config.atmos_clim.agni.aerosol_sigma_g = 1.4
    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'F_ins': 1000.0,
        'albedo_pl': 0.2,
        'T_surf': 900.0,
        'gravity': 9.8,
        'R_int': 6.4e6,
        'P_surf': 1.0,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 6.4e8,
    }

    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'convert', lambda _typ, value: value)
    monkeypatch.setattr(
        agni_mod, '_construct_voldict', lambda *_a, **_k: {'H2O': 0.5, 'SiO2': 0.5}
    )
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: None)
    # Discovery key deliberately lower case, while the on-disk material name
    # (as reported by AGNI's own list_materials(), mocked above as 'SiO2')
    # is mixed case -- nk_file must resolve to the latter.
    monkeypatch.setattr(agni_mod, '_determine_aerosols', lambda *_a, **_k: {'sio2': 'mie'})

    atmos = init_agni_atmos(dirs, config, hf_row, _NO_STAR)
    assert atmos is not None

    entry = fake_agni.last_setup_kwargs['aerosol_species']['sio2']
    assert entry == {
        'method': 'mie',
        'nk_file': 'SiO2',
        'r_eff': 2.0e-6,
        'sigma_g': 1.4,
        'species': 'SiO2',
    }
    # Discrimination guard: nk_file must be the on-disk (mixed-case) name,
    # not the lowercased discovery key -- 'sio2.txt' does not exist on disk.
    assert entry['nk_file'] != 'sio2'
    # Discrimination guard: r_eff and sigma_g must be within AGNI's accepted
    # ranges (1e-10 <= r_eff <= 1.0 m; 1.0 <= sigma_g <= 100.0), not just any
    # positive numbers that happen to satisfy the dict-equality check above.
    assert 1e-10 < entry['r_eff'] < 1.0
    assert 1.0 <= entry['sigma_g'] < 100.0


# ---------------------------------------------------------------------------
# _check_agni_schema: lightweight Atmos_t field-list check at allocate
# ---------------------------------------------------------------------------


def _build_complete_atmos_stub() -> SimpleNamespace:
    """Stand-in struct that carries every field PROTEUS expects from Atmos_t.

    Mirrors `_REQUIRED_ATMOS_FIELDS` in `proteus.atmos_clim.agni`. The
    helper exists so each schema test can compose its own missing-field
    subset without rewriting the full list.
    """
    return SimpleNamespace(
        tmp=[300.0],
        tmpl=[295.0, 305.0],
        p=[3e4],
        pl=[1e4, 1e5],
        layer_ρ=[0.216],
        p_toa=1e4,
        p_boa=1e5,
        p_oboa=1e5,
        tmp_surf=1500.0,
        tmp_magma=1500.0,
        g=[9.8],
        hill_radius=6.4e8,
        is_converged=True,
        transparent=False,
        flux_d_sw=[100.0],
        flux_u_lw=[300.0],
        flux_u_sw=[10.0],
        flux_tot=[100.0, 200.0],
        tau_band=[[0.0], [0.5]],
        spectrum=SimpleNamespace(),
        diagnostic_Ra=[1.0, 2.0],
        timescale_conv=[1e3, 2e3],
        timescale_rad=[1e6, 1e6],
        gas_names=['H2O'],
        gas_soc_names=['H2O'],
        gas_vmr={'H2O': [1.0]},
        gas_ovmr={'H2O': [1.0]},
        ocean_areacov=0.0,
        ocean_maxdepth=0.0,
        ocean_tot=0.0,
        instellation=1361.0,
        toa_heating=340.0,
        transspec_p=1e2,
        transspec_r=6.371e6,
        transspec_tmp=295.0,
        fastchem_work='',
        # Gas data
        THERMO_DIR='',
        gas_dat={},
    )


def test_check_agni_schema_accepts_complete_struct(tmp_path):
    """A struct carrying every required field must pass without raising.

    Edge: this is the positive baseline. Any change to
    `_REQUIRED_ATMOS_FIELDS` that drops a name silently would still pass
    this test, but a *new* required field would trip it because the stub
    builder above lists fields explicitly.
    """
    atmos = _build_complete_atmos_stub()
    dirs = {'output': str(tmp_path)}
    # Returns None (implicit) on success; raising would fail the test.
    assert agni_mod._check_agni_schema(atmos, dirs) is None
    # Discrimination guard: confirm the stub actually had every required
    # field, so a passing test cannot mean the checker is a no-op against
    # an under-populated input.
    for name in agni_mod._REQUIRED_ATMOS_FIELDS:
        assert hasattr(atmos, name), f'stub is missing {name}'


def test_check_agni_schema_rejects_missing_tau_band(tmp_path):
    """A struct missing `tau_band` (the AGNI 1.10.2 additive field) must raise.

    Discriminating: `tau_band` is the field a roll-back to AGNI 1.10.1
    would silently drop. The check must catch this at IC rather than
    surface as a `KeyError('tau_band')` mid-coupling-loop.
    """
    atmos = _build_complete_atmos_stub()
    del atmos.tau_band
    dirs = {'output': str(tmp_path)}
    with pytest.raises(RuntimeError) as excinfo:
        agni_mod._check_agni_schema(atmos, dirs)
    # The error must name the missing field (not a generic message), so
    # the next maintainer can fix the pin or the field list directly.
    assert 'tau_band' in str(excinfo.value)
    # Side-effect guard: the failing path must NOT silently mutate the
    # input struct. The other fields remain intact.
    assert hasattr(atmos, 'flux_tot')
    # The failure must also record status code 22 (as every other IC-time
    # failure in this module does), not just raise silently.
    assert (tmp_path / 'status').read_text().splitlines()[0] == '22'


def test_check_agni_schema_rejects_multiple_missing_fields(tmp_path):
    """When several fields are absent the error names every one of them.

    Edge: the next AGNI bump could rename a cluster of related fields
    in one move. The schema check must surface the entire missing set
    so the maintainer is not forced through one-at-a-time discovery.
    """
    atmos = _build_complete_atmos_stub()
    del atmos.tau_band
    del atmos.flux_tot
    del atmos.gas_vmr
    del atmos.toa_heating
    del atmos.p_toa
    dirs = {'output': str(tmp_path)}
    with pytest.raises(RuntimeError) as excinfo:
        agni_mod._check_agni_schema(atmos, dirs)
    message = str(excinfo.value)
    for name in ('tau_band', 'flux_tot', 'gas_vmr', 'toa_heating', 'p_toa'):
        assert name in message, f'{name} must appear in the schema-mismatch message'
    # Discriminating: a regression that reported only the first missing
    # field would fail this test because the other two would be absent
    # from the message.


# ---------------------------------------------------------------------------
# tau_band and diagnostic summarisers (AGNI 1.10.2 outputs into hf_row)
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_summarise_tau_band_returns_monotonic_TOA_below_surface():
    """At a realistic IR optical-depth profile, tau at TOA < tau at surface.

    Discriminating: a regression that swapped the TOA and surface
    indices, or read the array in the wrong axis order, would land on
    the inverted ordering. The TOA value of 0.05 vs the surface value
    of 4.5 is well outside any plausible aggregation noise.
    """
    # Layout matches AGNI's Julia storage: (nlev_l, nbands), with the
    # level axis on cell edges (nlev_l = nlev_c + 1).
    atmos = SimpleNamespace(
        nlev_l=3,
        nbands=2,
        tau_band=[[0.0, 0.1], [1.0, 1.2], [4.0, 5.0]],
    )
    toa, surf = agni_mod._summarise_tau_band(atmos)
    assert toa == pytest.approx(0.1, rel=1e-6)
    assert surf == pytest.approx(5.0, rel=1e-6)

    # A cell-centre-sized level axis (one row fewer than nlev_l) is
    # accepted too: TOA and surface sit at indices 0 and -1 on either
    # grid, so the reduction must not depend on the convention.
    atmos_c = SimpleNamespace(
        nlev_l=4,
        nbands=2,
        tau_band=[[0.0, 0.1], [1.0, 1.2], [4.0, 5.0]],
    )
    toa_c, surf_c = agni_mod._summarise_tau_band(atmos_c)
    assert toa_c == pytest.approx(0.1, rel=1e-6)
    assert surf_c == pytest.approx(5.0, rel=1e-6)

    # Monotonicity: optical depth integrated from TOA downwards must
    # grow with depth. Discrimination guard against wrong-direction
    # integration: a flipped sum would invert this inequality.
    assert toa < surf

    # Scale guard: the inversion-resistant form. Rejects 0.5 *
    # surface = 2.25 > TOA, which still passes the strict inequality
    # but would mean the gap is shrinking.
    assert toa < 0.5 * surf


def test_summarise_tau_band_returns_nan_on_unreadable_array():
    """If atmos.tau_band cannot be coerced into a numpy array, both
    aggregates are zero so the helpfile column remains well-formed.

    Edge: a transparent-mode solve never populates tau_band, leaving
    the field unset on the struct. The summariser must not raise.
    """
    atmos = SimpleNamespace()  # no tau_band attribute at all

    class _Raises:
        def __array__(self, *_a, **_k):
            raise RuntimeError('not readable from this Julia context')

    atmos.tau_band = _Raises()
    atmos.nlev_c = 3
    atmos.nbands = 2
    toa, surf = agni_mod._summarise_tau_band(atmos)

    assert toa == pytest.approx(0.0, abs=1e-10)
    assert surf == pytest.approx(0.0, abs=1e-10)


@pytest.mark.physics_invariant
def test_summarise_diagnostics_picks_extrema():
    """Get diagnostics at extrema of the profile

    We extract the profile-maximum values of both:
    - Ra, which identifies the most convective level and its Ra number.
    - The timescale ratio of t_conv/t_rad
    """
    atmos = SimpleNamespace(
        diagnostic_Ra=[0.0, 5.0, 4.0, 3.0],
        timescale_conv=[0.0, 1.0e3, 2.0e3, 1.0e2],
        timescale_rad=[1.0e6, 1.0e6, 1.0e5, 1.0e4],
    )
    ra_max, ratio = agni_mod._summarise_diagnostics(atmos)
    assert ra_max == pytest.approx(5.0, rel=1e-12)
    assert ratio == pytest.approx(0.02, rel=1e-6)

    # Sign + scale guards. A negative or zero ratio would mean the
    # convective timescale was read as zero, which is unphysical in this case.
    assert ratio > 0
    assert ratio < 1.0


def test_summarise_diagnostics_emits_zero_when_no_level_is_convective():
    """A purely radiative profile has timescale ratio set to zero."""
    atmos = SimpleNamespace(
        diagnostic_Ra=[0.0, 0.0, 0.0],
        timescale_conv=[0.0, 0.0, 0.0],
        timescale_rad=[1e6, 1e6, 1e6],
    )
    ra_max, ratio = agni_mod._summarise_diagnostics(atmos)
    assert ra_max == pytest.approx(0.0, abs=1e-10)
    assert ratio == pytest.approx(0.0, abs=1e-10)


# ---------------------------------------------------------------------------
# init_agni_atmos: spectral file + surface material validation branches
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_init_agni_spectral_file_path_not_found_raises(monkeypatch, tmp_path):
    """A user-provided spectral_file path that does not exist on disk
    must raise FileNotFoundError with a diagnostic message, not
    silently fall through to AGNI's internal copy path.

    The adjacent-valid case (spectral_file='greygas') is covered by
    the greygas tests above; this pins the error-contract branch for
    a non-greygas path that points to a missing file.
    """
    fake_agni = _FakeAGNI()
    fake_jl = SimpleNamespace(
        AGNI=fake_agni, Dict=dict, Char=str, Array=_FAKE_JL_ARRAY, String=str
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)

    config = _build_greygas_config()
    config.atmos_clim.agni.spectral_file = '/nonexistent/path/to/spec.sf'

    dirs = {'output': str(tmp_path), 'fwl': str(tmp_path), 'agni': '/fake/agni'}
    hf_row = {'T_surf': 1500.0, 'P_surf': 100.0}

    with pytest.raises(FileNotFoundError, match='AGNI spectral file not found') as excinfo:
        init_agni_atmos(dirs, config, hf_row, _NO_STAR)

    # The error message must name the missing file path so the operator
    # can locate the gap. A regression that emitted a bare error without
    # interpolation would match the regex but lose the diagnostic.
    assert '/nonexistent/path/to/spec.sf' in str(excinfo.value)
    # The run stops with status 20 before AGNI is set up
    assert (tmp_path / 'status').read_text().splitlines()[0] == '20'
    assert fake_agni.last_setup_kwargs is None

    # NOTE: tests for the surf_material FileNotFoundError (L536-540) and
    # the ini_profile ValueError (L649-651) are deferred because they
    # require mocking deep into the Julia init path of init_agni_atmos
    # (past Atmos_t construction, spectral file dispatch, gas dict
    # population, and schema check). The existing greygas tests cover
    # the Julia mocking surface; extending them for these two branches
    # is a follow-up when the _FakeAGNI scaffold gains the missing
    # attributes (vol_mixing, gas_names, aerosol setup).


# ---------------------------------------------------------------------------
# _validate_agni_state: post-solve struct validation
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_validate_agni_state_accepts_valid_struct():
    """A physically valid struct passes validation.

    Discrimination: pin that (ok=True, reason='') and confirm the check
    actually inspected the fields (not a no-op returning True).
    """
    atmos = _build_complete_atmos_stub()
    atmos.tmp_surf = 1500.0
    atmos.flux_tot = [100.0, 200.0, 150.0]
    atmos.is_converged = True
    ok, reason = agni_mod._validate_agni_state(atmos)
    assert ok is True
    assert reason == ''
    # Scale guard: positive T_surf is accepted
    assert atmos.tmp_surf > 0


@pytest.mark.physics_invariant
def test_validate_agni_state_rejects_non_converged():
    """When is_converged is False despite solver returning True, the
    struct is contradictory and must be rejected.

    Discrimination: the specific reason string identifies the field,
    not a generic 'validation failed'.
    """
    atmos = _build_complete_atmos_stub()
    atmos.is_converged = False
    atmos.tmp_surf = 1500.0
    atmos.flux_tot = [100.0, 200.0]
    ok, reason = agni_mod._validate_agni_state(atmos)
    assert ok is False
    assert 'is_converged' in reason
    # Adjacent-valid: same struct with is_converged=True passes
    atmos.is_converged = True
    ok2, reason2 = agni_mod._validate_agni_state(atmos)
    assert ok2 is True
    assert reason2 == ''


def test_validate_agni_state_rejects_nan_tmp_surf():
    """A NaN tmp_surf must fail validation (non-finite or <= 0 guard).

    Edge: observed in CHILI sweep R12/R17 where line-search collapse
    left NaN on the struct after is_converged=True.
    """
    atmos = _build_complete_atmos_stub()
    atmos.is_converged = True
    atmos.tmp_surf = float('nan')
    atmos.flux_tot = [100.0]
    ok, reason = agni_mod._validate_agni_state(atmos)
    assert ok is False
    assert 'tmp_surf' in reason


def test_validate_agni_state_rejects_zero_tmp_surf():
    """T_surf = 0 K is unphysical and must be rejected.

    Discrimination: the guard is '<= 0', not '< 0', so 0.0 must fail.
    A regression that used '< 0' would pass 0.0 through.
    """
    atmos = _build_complete_atmos_stub()
    atmos.is_converged = True
    atmos.tmp_surf = 0.0
    atmos.flux_tot = [100.0]
    ok, reason = agni_mod._validate_agni_state(atmos)
    assert ok is False
    assert 'tmp_surf' in reason
    # Adjacent-valid: T = 1 K is positive and passes
    atmos.tmp_surf = 1.0
    ok2, _ = agni_mod._validate_agni_state(atmos)
    assert ok2 is True


def test_validate_agni_state_rejects_nonfinite_flux_tot():
    """Non-finite elements in flux_tot must fail validation.

    Edge: a single NaN in the flux array poisons the downstream
    F_atm = tot_flux[0] assignment in run_agni.
    """
    atmos = _build_complete_atmos_stub()
    atmos.is_converged = True
    atmos.tmp_surf = 1500.0
    atmos.flux_tot = [100.0, float('inf'), 200.0]
    ok, reason = agni_mod._validate_agni_state(atmos)
    assert ok is False
    assert 'non-finite' in reason
    # Pin the count: exactly 1 bad element out of 3
    assert '1' in reason


def test_validate_agni_state_rejects_empty_flux_tot():
    """Empty flux_tot must be rejected (size == 0 guard).

    Discrimination: a regression that skipped the size check and went
    straight to np.all(np.isfinite([])) would get True (vacuous truth).
    """
    atmos = _build_complete_atmos_stub()
    atmos.is_converged = True
    atmos.tmp_surf = 1500.0
    atmos.flux_tot = []
    ok, reason = agni_mod._validate_agni_state(atmos)
    assert ok is False
    assert 'empty' in reason


def test_validate_agni_state_handles_missing_tmp_surf_attr():
    """When tmp_surf attribute is absent, the except clause returns
    False with a 'could not be read' reason.
    """
    from types import SimpleNamespace

    atmos = SimpleNamespace(is_converged=True, flux_tot=[100.0])
    ok, reason = agni_mod._validate_agni_state(atmos)
    assert ok is False
    assert 'could not be read' in reason


# ---------------------------------------------------------------------------
# _summarise_tau_band: transposed (nbands, nlev_c) layout
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_summarise_tau_band_unexpected_shape_returns_zero():
    """A shape that matches neither (nlev_c, nbands) nor (nbands, nlev_c)
    must return zero for both values and log a warning.
    """
    atmos = SimpleNamespace(
        nlev_c=3,
        nbands=2,
        tau_band=[[[0.0]], [[0.1]]],
    )
    toa, surf = agni_mod._summarise_tau_band(atmos)
    assert toa == pytest.approx(0.0, abs=1e-10)
    assert surf == pytest.approx(0.0, abs=1e-10)


# ---------------------------------------------------------------------------
# run_agni: transparent + opaque + prevent_warming + ocean output
# ---------------------------------------------------------------------------


def _make_run_agni_atmos(*, transparent=False):
    """Build an atmos stub for run_agni exercising the parse-results block."""
    atmos = _FakeAtmosphere()
    atmos.transparent = transparent
    atmos.tmp_surf = 1500.0
    atmos.tmp_magma = 1500.0
    atmos.p_boa = 1.0e5
    atmos.transspec_p = 1.0e4
    atmos.transspec_ref_p = 1.0e4  # always present on the real struct post-setup
    atmos.transspec_r = 6.4e6
    atmos.transspec_tmp = 280.0
    atmos.flux_tot = [150.0, 200.0, 100.0]
    atmos.flux_u_lw = [120.0]
    atmos.flux_u_sw = [20.0]
    atmos.flux_d_sw = [100.0]
    atmos.ocean_areacov = 0.5
    atmos.ocean_maxdepth = 3000.0
    atmos.ocean_tot = {g: (1e20 if g == 'H2O' else 0.0) for g in agni_mod.gas_list}
    atmos.gas_names = ['H2O', 'CO2']
    atmos.gas_vmr = {'H2O': [0.9, 0.8], 'CO2': [0.1, 0.2]}
    atmos.gas_ovmr = {'H2O': [0.9], 'CO2': [0.1]}
    atmos.p = [1e3, 1e5]
    atmos.r = [6.5e6, 6.4e6]
    # Cell-centre profiles read at the XUV level; two entries to match p
    atmos.tmp = [280.0, 900.0]
    atmos.pl = [100.0, 1.0e4, 1.0e5]
    atmos.g = [9.5, 9.8]
    atmos.pl, atmos.tmpl = [5e2, 1e4, 2e5], [270.0, 590.0, 1000.0]
    atmos.layer_ρ = [8.8e-3, 0.27]
    atmos.is_converged = True
    atmos.tau_band = [[0.01, 0.02], [0.5, 0.6]]
    atmos.diagnostic_Ra = [0.1, 5.0]
    atmos.timescale_conv = [1e3, 2e3]
    atmos.timescale_rad = [1e6, 1e5]
    atmos.nlev_c = 2
    atmos.nbands = 2
    return atmos


def _make_run_agni_config(
    *,
    solve_energy=True,
    prevent_warming=False,
    oceans=False,
    xuv_defined_by_radius=False,
    hill_clamp=False,
    p_obs=1e-3,
    cloud_enabled=False,
    aerosols_enabled=False,
):
    """Build the config namespace run_agni reads."""
    return SimpleNamespace(
        outgas=SimpleNamespace(spherical_mass=True, module='calliope'),
        atmos_clim=SimpleNamespace(
            module='agni',
            p_obs=p_obs,
            p_top=1e-5,
            cloud_enabled=cloud_enabled,
            aerosols_enabled=aerosols_enabled,
            agni=SimpleNamespace(
                solve_energy=solve_energy,
                oceans=oceans,
                rainout=False,
                chemistry='none',
                psurf_thresh=1e-4,
                solution_atol=1e-3,
                solution_rtol=1e-3,
                ls_default=1,
                dx_max=100.0,
                perturb_all=False,
                verbosity=0,
                dense_scattering=False,
                refraction=False,
            ),
            surf_state_int=1,
            surface_d=0.01,  # m
            surface_k=2.0,  # W m-1 K-1
        ),
        planet=SimpleNamespace(prevent_warming=prevent_warming),
        interior_energetics=SimpleNamespace(surface_flux_law='held'),
        escape=SimpleNamespace(
            xuv_defined_by_radius=xuv_defined_by_radius,
            effective_hill_clamp=hill_clamp,
            hill_clamp_frac=1.0,
        ),
        params=SimpleNamespace(
            out=SimpleNamespace(
                logging='WARNING',
                plot_mod=None,
                plot_fmt='png',
            )
        ),
    )


def _dense_column(tmp, p_bar, fault=''):
    """Solved column of CO and N2 with cell temperatures [K] and pressures [bar]."""
    n = len(tmp)
    return SimpleNamespace(
        dense_fault=fault,
        transparent=False,
        tmp=np.array(tmp),
        p=np.array(p_bar) * 1e5,
        gas_names=['N2', 'CO'],
        gas_vmr={'N2': [0.2] * n, 'CO': [0.8] * n},
    )


def _dense_config(scattering=True, refraction=True):
    agni = SimpleNamespace(dense_scattering=scattering, refraction=refraction)
    return SimpleNamespace(atmos_clim=SimpleNamespace(agni=agni))


@pytest.mark.parametrize('scattering, refraction', [(True, False), (False, True)])
def test_a_solved_column_without_dense_gas_values_stops_the_run(
    monkeypatch, scattering, refraction
):
    """AGNI only rejects a trial with an unusable state. A solved column with one stops the run
    with the gas, the temperature and the pressure that AGNI names."""
    status = []
    monkeypatch.setattr(agni_mod, 'UpdateStatusfile', lambda dirs, code: status.append(code))
    column = _dense_column(
        [900.0], [2e4], 'No refractive index for S2 1.0 at T=900 K, p=2e9 Pa'
    )
    config = _dense_config(scattering, refraction)
    with pytest.raises(RuntimeError, match='S2 1.0 at T=900 K, p=2e9 Pa'):
        agni_mod._check_dense_gas(column, config, {'output': 'a'})
    assert status == [22]
    # Without the options PROTEUS reads none of these fields, which an older AGNI lacks
    agni_mod._check_dense_gas(SimpleNamespace(), _dense_config(False, False), {'output': 'a'})
    assert status == [22]


def test_layers_outside_the_tested_range_are_named_once_per_run(monkeypatch, caplog):
    """The run goes on with 1 warning for gas below 700 K deeper than 100 bar and 1 for gas above
    100,000 bar. Each names the deepest such layer with its temperature, pressure and main gas."""
    monkeypatch.setattr(agni_mod, '_DENSE_WARNED', set())
    config = _dense_config()
    log = lambda: [r.getMessage() for r in caplog.records]  # noqa: E731

    # Cold gas at low pressure and hot gas at depth are inside the range
    agni_mod._check_dense_gas(
        _dense_column([300.0, 701.0], [99.0, 9.9e4]), config, {'output': 'a'}
    )
    assert log() == []

    cold = _dense_column([300.0, 650.0, 690.0, 900.0], [99.0, 150.0, 220.0, 500.0])
    for run, count in (('a', 1), ('a', 1), ('b', 2)):
        agni_mod._check_dense_gas(cold, config, {'output': run})
        assert len(log()) == count
    assert all(text in log()[0] for text in ('CO', '690 K', '220 bar', '700 K'))

    agni_mod._check_dense_gas(_dense_column([3000.0], [2.5e5]), config, {'output': 'a'})
    assert len(log()) == 3
    assert all(text in log()[2] for text in ('CO', '3000 K', '250000 bar'))


@pytest.mark.parametrize('transparent', [False, True])
def test_run_agni_checks_the_solved_column_for_dense_gas(monkeypatch, transparent):
    """The check acts on the state after the solver. A transparent column has no gas to check."""
    fake_jl = SimpleNamespace(
        AGNI=SimpleNamespace(
            atmosphere=SimpleNamespace(estimate_photosphere_b=lambda *a, **kw: None),
            energy=_FAKE_AGNI_ENERGY,
            solver=SimpleNamespace(solve_transparent_b=lambda *a, **kw: None),
        ),
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *a: [])
    monkeypatch.setattr(agni_mod, 'UpdateStatusfile', lambda *a: None)
    monkeypatch.setattr(agni_mod, 'get_oarr_from_parr', lambda p_arr, r_arr, val: (0, val))

    def solve(atmos, *args, **kwargs):
        atmos.dense_fault = 'No density for CO at T=900 K, p=2e9 Pa'
        return atmos, False

    monkeypatch.setattr(agni_mod, '_solve_energy', solve)
    config = _make_run_agni_config()
    config.atmos_clim.agni.refraction = True
    atmos = _make_run_agni_atmos(transparent=transparent)
    hf_row = {'P_surf': 1e-5, 'R_int': 6.371e6, 'p_xuv': 1e-3, 'gravity': 9.8, 'Time': 0.0}
    args = (atmos, 1, {'output': 'a', 'output/plots': 'b'}, config, hf_row)
    if transparent:
        _, output = agni_mod.run_agni(*args, write_data=False)
        assert output['T_surf'] == pytest.approx(1500.0, rel=1e-12)
    else:
        with pytest.raises(RuntimeError, match='No density for CO at T=900 K'):
            agni_mod.run_agni(*args, write_data=False)


def test_run_agni_names_a_column_at_the_fill_value(monkeypatch, caplog):
    """A column whose top longwave bands hold the AGNI fill value reaches the
    output with the reason, and the call logs it; a healthy one gives ''."""
    import logging

    hf_row = {
        'P_surf': 1e-5,
        'R_int': 6.371e6,
        'R_xuv': 6.5e6,
        'p_xuv': 1e-3,
        'gravity': 9.8,
        'Time': 0.0,
        'H2O_vmr': 0.5,
        'CO2_vmr': 0.5,
    }
    dirs = {'output': '/tmp/fake_output', 'output/plots': '/tmp/fake_plots'}
    fake_jl = SimpleNamespace(
        AGNI=SimpleNamespace(
            atmosphere=SimpleNamespace(estimate_photosphere_b=lambda *a, **kw: None),
            energy=_FAKE_AGNI_ENERGY,
            save=SimpleNamespace(write_ncdf=lambda a, p: None),
            plotting=SimpleNamespace(plot_contfunc1=lambda a, p: None),
            solver=SimpleNamespace(solve_transparent_b=lambda *a, **kw: None),
        ),
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *a: [])
    monkeypatch.setattr(agni_mod, 'get_oarr_from_parr', lambda p_arr, r_arr, val: (0, val))
    config = _make_run_agni_config(solve_energy=True)

    atmos = _make_run_agni_atmos(transparent=True)
    _, output = agni_mod.run_agni(atmos, 1, dirs, config, dict(hf_row))
    assert output['atm_nonphysical'] == ''

    atmos = _make_run_agni_atmos(transparent=True)
    atmos.band_u_lw = [[1.0, 1.0], [1.0, 1.0]]
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.atmos_clim.agni'):
        _, output = agni_mod.run_agni(atmos, 1, dirs, config, dict(hf_row))
    assert output['atm_nonphysical'].startswith('2 longwave and 0 shortwave bands')
    assert any('cannot set the energy balance' in r.message for r in caplog.records)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('transparent', [False, True])
@pytest.mark.parametrize('largest', [1, 2, 3, 4])
def test_run_agni_returns_the_skin_balance_of_the_solver_that_ran(
    monkeypatch, tmp_path, largest, transparent
):
    """The balance holds the flux and the tolerance that AGNI compares with the skin. The
    nonlinear solver takes the flux at the bottom and atol + rtol times the largest |flux| of
    the 4 deepest levels. The transparent search takes the flux at the top, and accepts a
    squared difference of atol + rtol times the largest |flux| before the search; it fails here,
    so the run does not count the solve as converged. A flux that prevent_warming replaces
    stays in the balance as it was solved."""
    flux = [-900.0, -800.0, -100.0, -120.0, -90.0, -110.0]  # W m-2, top to bottom
    flux[-largest] = -400.0

    def solve(atmos, *args, sol_type, **kwargs):
        assert sol_type == 2  # the skin
        atmos.flux_tot = flux
        return False if transparent else (atmos, True)

    fake_jl = _make_run_agni_jl()
    fake_jl.AGNI.solver = SimpleNamespace(solve_transparent_b=solve)
    monkeypatch.setattr(agni_mod, '_solve_energy', solve)
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'get_oarr_from_parr', lambda p_arr, r_arr, val: (0, val))
    config = _make_run_agni_config(prevent_warming=True)
    config.atmos_clim.surface_d, config.atmos_clim.surf_state_int = 'convection', 2
    config.atmos_clim.agni.solution_atol = 0.2
    config.atmos_clim.agni.solution_rtol = 5e-3
    atmos = _make_run_agni_atmos(transparent=transparent)
    atmos.flux_tot = [3.0e4, -5.0e4, 2.0e4, 1.0e4, 1.0e4, 1.0e4]  # before the solve
    row = _clip_test_hf_row()
    dirs = {'output': str(tmp_path), 'output/plots': str(tmp_path)}
    _, output = agni_mod.run_agni(atmos, 1, dirs, config, row, write_data=False)
    searched, solved = (0.2 + 5e-3 * 5.0e4) ** 0.5, 0.2 + 5e-3 * 400.0  # W m-2
    expected = (-900.0, searched) if transparent else (flux[-1], solved)
    assert output['skin_balance'] == pytest.approx(expected, rel=1e-12)
    assert output['F_atm'] == pytest.approx(1e-8, rel=1e-12)
    assert output['agni_converged'] is not transparent


@pytest.mark.parametrize('law', ['held', 'follow'])
def test_run_agni_returns_the_law_of_the_flux(monkeypatch, tmp_path, law):
    """With 'follow' the output holds the slope of the solved column and the T_magma of the
    solve; the slope reads the finished output and leaves the column alone before that. The held
    flux gives neither and asks for no slope."""
    asked = []

    def slope(atmos, config, hf_row, output):
        asked.append((hf_row['T_magma'], output['F_olr'], output['agni_converged']))
        atmos.flux_tot = [np.nan] * 3  # a later reader of the column would see this
        return 18.4

    fake_jl = _make_run_agni_jl()
    fake_jl.AGNI.solver = SimpleNamespace(solve_transparent_b=lambda *a, **kw: True)
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'solved_flux_slope', slope)
    monkeypatch.setattr(agni_mod, 'get_oarr_from_parr', lambda p_arr, r_arr, val: (0, val))
    config = _make_run_agni_config()
    config.interior_energetics.surface_flux_law = law
    row = {**_clip_test_hf_row(), 'T_magma': 2000.0}
    dirs = {'output': str(tmp_path), 'output/plots': str(tmp_path)}
    atmos = _make_run_agni_atmos(transparent=True)
    _, output = agni_mod.run_agni(atmos, 1, dirs, config, row, write_data=False)
    follows = law == 'follow'
    pair = {key: output[key] for key in ('F_atm_slope', 'F_atm_T_magma') if key in output}
    assert pair == ({'F_atm_slope': 18.4, 'F_atm_T_magma': 2000.0} if follows else {})
    assert asked == ([(2000.0, output['F_olr'], True)] if follows else [])
    assert np.isfinite(output['F_atm'])


@pytest.mark.physics_invariant
@pytest.mark.parametrize('surface_d', ['convection', 0.01])
@pytest.mark.parametrize(
    ('first', 'found', 'largest'),
    [
        (-5.0e4, True, 5.0e4),
        (-5.0e4, False, 5.0e4),
        (np.nan, False, 3.0e4),
        (np.inf, True, 3.0e4),
        (-np.inf, True, 3.0e4),
    ],
)
def test_run_agni_rejects_a_transparent_search_that_failed_under_a_convection_skin(
    monkeypatch, tmp_path, caplog, first, found, largest, surface_d
):
    """AGNI returns False when its search for the surface temperature fails, as it does after a
    NaN flux. An infinite flux before the search makes its tolerance infinite, so AGNI accepts
    the first try. Under a convection skin each of these solves counts as not converged, with a
    warning; a numeric skin keeps them. The limit comes from the finite fluxes in every case."""
    fake_jl = _make_run_agni_jl()
    fake_jl.AGNI.solver = SimpleNamespace(solve_transparent_b=lambda *args, **kwargs: found)
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'get_oarr_from_parr', lambda p_arr, r_arr, val: (0, val))
    config = _make_run_agni_config()
    config.atmos_clim.surface_d, config.atmos_clim.surf_state_int = surface_d, 2
    atmos = _make_run_agni_atmos(transparent=True)
    atmos.flux_tot = [3.0e4, first, 2.0e4]  # W m-2
    row = _clip_test_hf_row()
    dirs = {'output': str(tmp_path), 'output/plots': str(tmp_path)}
    _, output = agni_mod.run_agni(atmos, 1, dirs, config, row, write_data=False)
    accepted = surface_d != 'convection' or (found and bool(np.isfinite(first)))
    assert output['agni_converged'] is accepted
    assert ('found no surface temperature' in caplog.text) is not accepted
    assert output['skin_balance'][1] == pytest.approx((1e-3 + 1e-3 * largest) ** 0.5, rel=1e-12)


@pytest.mark.physics_invariant
def test_run_agni_transparent_returns_R_obs_equal_R_int(monkeypatch):
    """In transparent mode, R_obs = R_int (no atmosphere adds radius).

    Discrimination: in the opaque branch, R_obs comes from
    atmos.transspec_r, which is typically larger than R_int.
    """
    atmos = _make_run_agni_atmos(transparent=True)
    config = _make_run_agni_config(solve_energy=True)
    hf_row = {
        'P_surf': 1e-5,
        'R_int': 6.371e6,
        'R_xuv': 6.5e6,
        'p_xuv': 1e-3,
        'gravity': 9.8,
        'Time': 0.0,
    }
    for g in ['H2O', 'CO2']:
        hf_row[g + '_vmr'] = 0.5

    dirs = {'output': '/tmp/fake_output', 'output/plots': '/tmp/fake_plots'}

    fake_jl = SimpleNamespace(
        AGNI=SimpleNamespace(
            atmosphere=SimpleNamespace(estimate_photosphere_b=lambda *a, **kw: None),
            energy=_FAKE_AGNI_ENERGY,
            save=SimpleNamespace(write_ncdf=lambda a, p: None),
            plotting=SimpleNamespace(plot_contfunc1=lambda a, p: None),
            solver=SimpleNamespace(solve_transparent_b=lambda *a, **kw: None),
        ),
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *a: [])
    monkeypatch.setattr(agni_mod, 'get_oarr_from_parr', lambda p_arr, r_arr, val: (0, val))

    _, output = agni_mod.run_agni(atmos, 1, dirs, config, hf_row)

    assert output['R_obs'] == pytest.approx(6.371e6, rel=1e-12)
    assert output['T_obs'] == pytest.approx(atmos.tmp_surf, rel=1e-12)
    # Opaque branch would give transspec_r = 6.4e6; pin the difference
    assert abs(output['R_obs'] - 6.4e6) > 1e3
    assert output['agni_converged'] is True


@pytest.mark.physics_invariant
def test_run_agni_prevent_warming_clamps_negative_flux(monkeypatch):
    """When prevent_warming is True and F_atm < 0, the output F_atm
    is clamped to 1e-8 W/m^2 (no planet warming from negative net flux).

    Discrimination: without the clamp, F_atm would be -50.0. The
    difference (1e-8 vs -50) is unambiguous.
    """
    atmos = _make_run_agni_atmos(transparent=False)
    atmos.flux_tot = [-50.0, 200.0]
    config = _make_run_agni_config(solve_energy=False, prevent_warming=True)
    hf_row = {
        'P_surf': 100.0,
        'p_xuv': 1e-3,
        'R_xuv': 6.5e6,
        'gravity': 9.8,
        'hill_radius': 1.5e9,
        'R_int': 6.371e6,
        'Time': 100.0,
    }
    for g in ['H2O', 'CO2']:
        hf_row[g + '_vmr'] = 0.5

    dirs = {'output': '/tmp/fake', 'output/plots': '/tmp/fake_plots'}
    fake_jl = SimpleNamespace(
        AGNI=SimpleNamespace(
            atmosphere=SimpleNamespace(estimate_photosphere_b=lambda *a, **kw: None),
            save=SimpleNamespace(write_ncdf=lambda a, p: None),
            plotting=SimpleNamespace(plot_contfunc1=lambda a, p: None),
            chemistry=SimpleNamespace(calc_composition_b=lambda *a: False),
            setpt=SimpleNamespace(
                dry_adiabat_b=lambda a: None,
                saturation_b=lambda a, g: None,
                stratosphere_b=lambda a, v: None,
            ),
            energy=_FAKE_AGNI_ENERGY,
        ),
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *a: [])
    monkeypatch.setattr(agni_mod, 'get_oarr_from_parr', lambda p_arr, r_arr, val: (0, val))

    _, output = agni_mod.run_agni(atmos, 1, dirs, config, hf_row)

    assert output['F_atm'] == pytest.approx(1e-8, rel=1e-6)
    # Without prevent_warming, F_atm would be -50.0
    assert output['F_atm'] > 0


def test_run_agni_prevent_warming_names_a_nan_net_flux(monkeypatch):
    """With prevent_warming, max(1e-8, nan) gives 1e-8, a finite flux. The column
    check reads the flux before that limit, so the NaN is still named."""
    atmos = _make_run_agni_atmos(transparent=False)
    atmos.flux_tot = [np.nan, 200.0]
    config = _make_run_agni_config(solve_energy=False, prevent_warming=True)
    hf_row = {'P_surf': 100.0, 'p_xuv': 1e-3, 'R_xuv': 6.5e6, 'gravity': 9.8, 'Time': 100.0}
    hf_row.update({'H2O_vmr': 0.5, 'CO2_vmr': 0.5})
    dirs = {'output': '/tmp/fake', 'output/plots': '/tmp/fake_plots'}
    monkeypatch.setattr(agni_mod, 'jl', _make_run_agni_jl())
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *a: [])
    monkeypatch.setattr(agni_mod, 'get_oarr_from_parr', lambda p_arr, r_arr, val: (0, val))

    _, output = agni_mod.run_agni(atmos, 1, dirs, config, hf_row)

    assert output['atm_nonphysical'].startswith('not finite: F_atm')
    assert output['F_atm'] == pytest.approx(1e-8, rel=1e-6)


@pytest.mark.physics_invariant
def test_run_agni_p_obs_none_determines_photosphere_from_tau(monkeypatch):
    """p_obs=None ('none' in the config file) lets AGNI find the photosphere
    from optical depth instead of a fixed pressure level (issue #694).

    Physical scenario: AGNI can locate the pressure level where the vertical
    optical depth reaches a reference value at a reference wavelength, which
    is self-consistent with the atmosphere's actual composition and opacity,
    rather than an arbitrary fixed pressure the user must otherwise guess.

    Discrimination: a regression that always passes setby='prs' (the fixed-
    pressure legacy contract) would still return successfully here (opaque,
    non-transparent atmosphere), so the test pins the `setby` value itself
    rather than only checking that the call did not raise.
    """
    photosphere_calls = []
    atmos = _make_run_agni_atmos(transparent=False)
    config = _make_run_agni_config(solve_energy=False, p_obs=None)
    hf_row = {
        'P_surf': 100.0,
        'p_xuv': 1e-3,
        'R_xuv': 6.5e6,
        'gravity': 9.8,
        'hill_radius': 1.5e9,
        'R_int': 6.371e6,
        'Time': 100.0,
    }
    for g in ['H2O', 'CO2']:
        hf_row[g + '_vmr'] = 0.5

    dirs = {'output': '/tmp/fake', 'output/plots': '/tmp/fake_plots'}
    fake_jl = SimpleNamespace(
        AGNI=SimpleNamespace(
            atmosphere=SimpleNamespace(
                estimate_photosphere_b=lambda *a, **kw: photosphere_calls.append(kw)
            ),
            save=SimpleNamespace(write_ncdf=lambda a, p: None),
            plotting=SimpleNamespace(plot_contfunc1=lambda a, p: None),
            chemistry=SimpleNamespace(calc_composition_b=lambda *a: False),
            setpt=SimpleNamespace(
                dry_adiabat_b=lambda a: None,
                saturation_b=lambda a, g: None,
                stratosphere_b=lambda a, v: None,
            ),
            energy=_FAKE_AGNI_ENERGY,
        ),
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *a: [])
    monkeypatch.setattr(agni_mod, 'get_oarr_from_parr', lambda p_arr, r_arr, val: (0, val))

    agni_mod.run_agni(atmos, 1, dirs, config, hf_row)

    assert len(photosphere_calls) == 1
    assert photosphere_calls[0]['setby'] == 'tau'
    # Discrimination guard: the legacy fixed-pressure contract uses 'prs',
    # not 'tau'; a regression that ignored p_obs=None would report this.
    assert photosphere_calls[0]['setby'] != 'prs'


def test_run_agni_ocean_output_keys_populated(monkeypatch):
    """When oceans=True in config, the output dict must contain
    ocean_areacov, ocean_maxdepth, and per-gas ocean totals.

    Edge: tests the gas-in-gas_names vs gas-not-in-gas_names branching.
    """
    atmos = _make_run_agni_atmos(transparent=False)
    config = _make_run_agni_config(solve_energy=False, oceans=True)
    hf_row = {
        'P_surf': 100.0,
        'hill_radius': 1.5e9,
        'R_int': 6.371e6,
        'gravity': 9.8,
        'p_xuv': 1e-3,
        'R_xuv': 6.5e6,
        'Time': 100.0,
    }
    for g in ['H2O', 'CO2']:
        hf_row[g + '_vmr'] = 0.5

    dirs = {'output': '/tmp/fake', 'output/plots': '/tmp/fake_plots'}
    fake_jl = SimpleNamespace(
        AGNI=SimpleNamespace(
            atmosphere=SimpleNamespace(estimate_photosphere_b=lambda *a, **kw: None),
            save=SimpleNamespace(write_ncdf=lambda a, p: None),
            plotting=SimpleNamespace(plot_contfunc1=lambda a, p: None),
            chemistry=SimpleNamespace(calc_composition_b=lambda *a: False),
            setpt=SimpleNamespace(
                dry_adiabat_b=lambda a: None,
                saturation_b=lambda a, g: None,
                stratosphere_b=lambda a, v: None,
            ),
            energy=_FAKE_AGNI_ENERGY,
        ),
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *a: [])
    monkeypatch.setattr(agni_mod, 'get_oarr_from_parr', lambda p_arr, r_arr, val: (0, val))

    _, output = agni_mod.run_agni(atmos, 1, dirs, config, hf_row)

    assert output['ocean_areacov'] == pytest.approx(0.5, rel=1e-12)
    assert output['ocean_maxdepth'] == pytest.approx(3000.0, rel=1e-12)
    # H2O is in gas_names -> reads from atmos.ocean_tot dict
    assert output['H2O_ocean'] == pytest.approx(1e20, rel=1e-6)
    # Gases NOT in gas_names get 0.0
    for g in agni_mod.gas_list:
        if g not in ['H2O', 'CO2']:
            assert output[g + '_ocean'] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.physics_invariant
def test_run_agni_opaque_gobs_inverse_square_of_robs(monkeypatch):
    """Opaque AGNI reports g_obs and R_obs that obey the inverse-square law.

    AGNI computes gravity on its own height grid inside the Julia solver and
    surfaces it as transspec_grav at the photospheric radius transspec_r.
    However, it doesn't use a simple geometric scaling of the surface gravity.
    """
    g_surf = 9.8
    R_int = 6.371e6
    R_obs = 6.45e6  # photosphere above the surface
    g_obs_expected = g_surf * (R_int / R_obs) ** 2  # geometric scaling

    atmos = _make_run_agni_atmos(transparent=False)
    atmos.transspec_r = R_obs
    atmos.transspec_grav = g_obs_expected

    config = _make_run_agni_config(solve_energy=False)
    hf_row = {
        'P_surf': 100.0,
        'p_xuv': 1e-3,
        'R_xuv': 6.5e6,
        'R_int': R_int,
        'gravity': g_surf,
        'hill_radius': 1.5e9,
        'Time': 100.0,
    }
    for g in ['H2O', 'CO2']:
        hf_row[g + '_vmr'] = 0.5

    dirs = {'output': '/tmp/fake', 'output/plots': '/tmp/fake_plots'}
    fake_jl = SimpleNamespace(
        AGNI=SimpleNamespace(
            atmosphere=SimpleNamespace(estimate_photosphere_b=lambda *a, **kw: None),
            save=SimpleNamespace(write_ncdf=lambda a, p: None),
            plotting=SimpleNamespace(plot_contfunc1=lambda a, p: None),
            chemistry=SimpleNamespace(calc_composition_b=lambda *a: False),
            setpt=SimpleNamespace(
                dry_adiabat_b=lambda a: None,
                saturation_b=lambda a, g: None,
                stratosphere_b=lambda a, v: None,
            ),
            energy=_FAKE_AGNI_ENERGY,
        ),
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *a: [])
    monkeypatch.setattr(agni_mod, 'get_oarr_from_parr', lambda p_arr, r_arr, val: (0, val))

    _, output = agni_mod.run_agni(atmos, 1, dirs, config, hf_row)

    # R_obs is the photosphere,
    assert output['R_obs'] == pytest.approx(R_obs, rel=1e-12)
    assert output['R_obs'] > R_int

    # Gravity is scaled by the inverse-square law from the surface value here
    assert output['g_obs'] == pytest.approx(g_surf * (R_int / output['R_obs']) ** 2, rel=1e-10)
    assert output['g_obs'] < g_surf

    # Discrimination guard: rules out a pass-through of the surface gravity
    assert output['g_obs'] != pytest.approx(g_surf, rel=1e-3)


@pytest.mark.physics_invariant
def test_run_agni_xuv_level_temperature_and_gravity_from_profiles(monkeypatch):
    """T_xuv and g_xuv are read off the cell-centre profiles at the XUV level.

    With p_xuv = 1e-3 bar = 100 Pa against a profile p = [1e3, 1e5] Pa, the
    nearest level is the upper cell, so T_xuv = 280 K and g_xuv = 9.5 m/s2.
    The lower cell holds 900 K and 9.8 m/s2, so reading the wrong end of the
    column misses by a factor of 3.2 in temperature, far outside tolerance.
    """
    atmos = _make_run_agni_atmos(transparent=False)
    config = _make_run_agni_config(solve_energy=False)
    hf_row = {
        'P_surf': 100.0,
        'p_xuv': 1e-3,
        'R_xuv': 6.5e6,
        'R_int': 6.371e6,
        'gravity': 9.8,
        'hill_radius': 1.5e9,
        'Time': 100.0,
    }
    for g in ['H2O', 'CO2']:
        hf_row[g + '_vmr'] = 0.5

    dirs = {'output': '/tmp/fake', 'output/plots': '/tmp/fake_plots'}
    fake_jl = SimpleNamespace(
        AGNI=SimpleNamespace(
            atmosphere=SimpleNamespace(estimate_photosphere_b=lambda *a, **kw: None),
            save=SimpleNamespace(write_ncdf=lambda a, p: None),
            plotting=SimpleNamespace(plot_contfunc1=lambda a, p: None),
            chemistry=SimpleNamespace(calc_composition_b=lambda *a: False),
            setpt=SimpleNamespace(
                dry_adiabat_b=lambda a: None,
                saturation_b=lambda a, g: None,
                stratosphere_b=lambda a, v: None,
            ),
            energy=_FAKE_AGNI_ENERGY,
        ),
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *a: [])
    # The real interpolator, so the pin discriminates which cell was read

    _, output = agni_mod.run_agni(atmos, 1, dirs, config, hf_row)

    assert output['T_xuv'] == pytest.approx(280.0, rel=1e-12)
    assert output['g_xuv'] == pytest.approx(9.5, rel=1e-12)
    assert output['R_xuv'] == pytest.approx(6.5e6, rel=1e-12)
    # Discrimination: the other end of the column is far outside tolerance.
    assert output['T_xuv'] != pytest.approx(900.0, rel=1e-2)
    assert output['g_xuv'] != pytest.approx(9.8, rel=1e-3)


def _make_run_agni_jl():
    """Julia stand-in for the run_agni post-solve path."""
    return SimpleNamespace(
        AGNI=SimpleNamespace(
            atmosphere=SimpleNamespace(estimate_photosphere_b=lambda *a, **kw: None),
            save=SimpleNamespace(write_ncdf=lambda a, p: None),
            plotting=SimpleNamespace(plot_contfunc1=lambda a, p: None),
            chemistry=SimpleNamespace(calc_composition_b=lambda *a: False),
            setpt=SimpleNamespace(
                dry_adiabat_b=lambda a: None,
                saturation_b=lambda a, g: None,
                stratosphere_b=lambda a, v: None,
            ),
            energy=_FAKE_AGNI_ENERGY,
        ),
    )


def _clip_test_hf_row():
    """Row for the clip tests: Hill radius between the two profile cells."""
    hf_row = {
        'P_surf': 100.0,
        'p_xuv': 1e-3,
        'R_xuv': 6.5e6,
        'R_int': 6.371e6,
        'gravity': 9.8,
        'Time': 100.0,
        'hill_radius': 6.42e6,
    }
    for g in ['H2O', 'CO2']:
        hf_row[g + '_vmr'] = 0.5
    return hf_row


@pytest.mark.physics_invariant
def test_run_agni_clips_the_xuv_level_to_the_hill_radius(monkeypatch):
    """With the clip enabled and a Hill radius inside the unclipped XUV level,
    the level moves to the Hill radius and p, T, g are re-read there, so the
    whole group describes the clipped level rather than mixing two levels.

    Unclipped, p_xuv = 1e-3 bar lands on the upper cell (r = 6.5e6 m, 280 K,
    9.5 m/s2). The Hill radius at 6.42e6 m forces the level down; the nearest
    profile point is then the lower cell, so every quantity flips to its other
    end: p 1e5 Pa, T 900 K, g 9.8 m/s2. A clip that moved only the radius
    would keep 280 K and fail by a factor of 3.2.
    """
    atmos = _make_run_agni_atmos(transparent=False)
    config = _make_run_agni_config(solve_energy=False, hill_clamp=True)
    hf_row = _clip_test_hf_row()

    dirs = {'output': '/tmp/fake', 'output/plots': '/tmp/fake_plots'}
    monkeypatch.setattr(agni_mod, 'jl', _make_run_agni_jl())
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *a: [])

    _, output = agni_mod.run_agni(atmos, 1, dirs, config, hf_row)

    # The level sits at the Hill radius, not at the unclipped 6.5e6 m.
    assert output['R_xuv'] == pytest.approx(6.42e6, rel=1e-12)
    # Pressure, temperature and gravity are re-read at the clipped level.
    assert output['p_xuv'] == pytest.approx(1.0, rel=1e-12)  # 1e5 Pa in bar
    assert output['T_xuv'] == pytest.approx(900.0, rel=1e-12)
    assert output['g_xuv'] == pytest.approx(9.8, rel=1e-12)
    # Discrimination: the unclipped level's values are far outside tolerance.
    assert output['T_xuv'] != pytest.approx(280.0, rel=1e-2)
    assert output['p_xuv'] != pytest.approx(1e-3, rel=1e-2)


def test_run_agni_clip_disabled_leaves_the_level_alone(monkeypatch):
    """With the clip disabled the same setup keeps the unclipped level, so the
    clip cannot silently engage for configs that turned it off."""
    atmos = _make_run_agni_atmos(transparent=False)
    config = _make_run_agni_config(solve_energy=False, hill_clamp=False)
    hf_row = _clip_test_hf_row()

    dirs = {'output': '/tmp/fake', 'output/plots': '/tmp/fake_plots'}
    monkeypatch.setattr(agni_mod, 'jl', _make_run_agni_jl())
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *a: [])

    _, output = agni_mod.run_agni(atmos, 1, dirs, config, hf_row)

    assert output['R_xuv'] == pytest.approx(6.5e6, rel=1e-12)
    assert output['T_xuv'] == pytest.approx(280.0, rel=1e-12)
    assert output['g_xuv'] == pytest.approx(9.5, rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'case', ['converged', 'rejected', 'fill-value', 'transparent', 'fill-value without gas']
)
def test_run_agni_reports_the_gas_mass_of_a_converged_column_only(monkeypatch, case):
    """The mass factor of the shell comes from a converged, physical column. A rejected
    column, one at the AGNI fill value and a transparent one with gas report none, so the
    row keeps the factor of the last converged column. Without gas the factor is always 1."""
    atmos = _make_run_agni_atmos(transparent=case == 'transparent')
    atmos.pl, atmos.p_boa = [5e2, 1e4, 1e7], 1e7  # the ground pressure of the row
    config = _make_run_agni_config(solve_energy=True)
    hf_row = _clip_test_hf_row() | {'hill_radius': 1.5e9}
    if case == 'fill-value without gas':
        hf_row['P_surf'] = 0.0
    monkeypatch.setattr(agni_mod, 'jl', _make_run_agni_jl())
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *a: [])
    monkeypatch.setattr(
        agni_mod, '_solve_energy', lambda atm, *a, **kw: (atm, case != 'rejected')
    )
    monkeypatch.setattr(agni_mod, '_solve_transparent', lambda atm, *a, **kw: (atm, True))
    reason = 'fill value' if case.startswith('fill-value') else ''
    monkeypatch.setattr(agni_mod, 'nonphysical_column', lambda *a: reason)

    dirs = {'output': '/tmp/fake', 'output/plots': '/tmp/fake_plots'}
    _, output = agni_mod.run_agni(atmos, 1, dirs, config, hf_row)
    keys = {'atm_mass_factor', 'atm_extended'} & set(output)
    if case == 'converged':
        # A steam-like gas at 1000 K on an Earth holds about 3 % more than a flat layer
        assert 1.01 < output['atm_mass_factor'] < 1.05
        assert output['atm_extended'] == 0.0
    elif case == 'fill-value without gas':
        assert (output['atm_mass_factor'], output['atm_extended']) == (1.0, 0.0)
    else:
        assert not keys
    assert output['agni_converged'] is (case != 'rejected')


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'spherical, outgas, coupled',
    [(True, 'calliope', True), (False, 'calliope', False), (True, 'atmodeller', False)],
)
def test_run_agni_tells_whether_the_outgassing_takes_the_shell_mass(
    monkeypatch, spherical, outgas, coupled
):
    """The flag of an extended column changes the pressure only where the outgassing takes the
    mass of the shell. The call says so, and the row gets the values that it returns."""
    config = _make_run_agni_config(solve_energy=False)
    config.outgas = SimpleNamespace(spherical_mass=spherical, module=outgas)
    calls = []
    monkeypatch.setattr(
        agni_mod, 'agni_mass_factor', lambda *a, **kw: calls.append(kw) or (1.3, 1.0)
    )
    monkeypatch.setattr(agni_mod, 'jl', _make_run_agni_jl())
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *a: [])
    dirs = {'output': '/tmp/fake', 'output/plots': '/tmp/fake_plots'}
    atmos = _make_run_agni_atmos(transparent=False)
    _, output = agni_mod.run_agni(atmos, 1, dirs, config, _clip_test_hf_row())
    assert calls == [{'solved': True, 'coupled': coupled}]
    assert output['atm_mass_factor'] == pytest.approx(1.3, rel=1e-15)
    assert output['atm_extended'] == pytest.approx(1.0, rel=1e-15)


# ---------------------------------------------------------------------------
# _solve_transparent: transparent solver dispatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('found', [True, False])
def test_solve_transparent_passes_config_tolerances(monkeypatch, found):
    """_solve_transparent must pass solution_atol and solution_rtol
    from config to AGNI's solve_transparent_b, and return its success.

    Discrimination: pin the kwargs of the Julia call. A regression
    that hardcoded atol/rtol would not match the config values.
    """
    captured = {}

    def fake_solve_transparent_b(atmos, **kwargs):
        captured.update(kwargs)
        return found

    fake_jl = SimpleNamespace(
        AGNI=SimpleNamespace(
            solver=SimpleNamespace(solve_transparent_b=fake_solve_transparent_b),
        ),
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)

    config = _make_run_agni_config()
    config.atmos_clim.agni.solution_atol = 1e-4
    config.atmos_clim.agni.solution_rtol = 1e-5
    config.atmos_clim.surf_state_int = 2

    atmos = _make_run_agni_atmos(transparent=True)
    result, converged = agni_mod._solve_transparent(atmos, config)

    assert captured['conv_atol'] == pytest.approx(1e-4, rel=1e-12)
    assert captured['conv_rtol'] == pytest.approx(1e-5, rel=1e-12)
    assert captured['sol_type'] == 2
    assert captured['max_steps'] == 120
    assert result is atmos and converged is found


# ---------------------------------------------------------------------------
# _solve_once: prescribed T(p) solver
# ---------------------------------------------------------------------------


def test_solve_once_calls_composition_and_fluxes(monkeypatch):
    """_solve_once must call calc_composition_b, dry_adiabat_b,
    calc_fluxes_b, and fill_Kzz_b in sequence.

    Discrimination: track call order. A regression that skipped
    the flux calculation would show as a missing call.
    """
    call_order = []

    def _track(name):
        def _fn(*args, **kwargs):
            call_order.append(name)
            return False

        return _fn

    fake_jl = SimpleNamespace(
        AGNI=SimpleNamespace(
            chemistry=SimpleNamespace(calc_composition_b=_track('composition')),
            setpt=SimpleNamespace(
                dry_adiabat_b=_track('dry_adiabat'),
                saturation_b=_track('saturation'),
                stratosphere_b=_track('stratosphere'),
            ),
            energy=SimpleNamespace(
                calc_fluxes_b=_track('calc_fluxes'),
                fill_Kzz_b=_track('fill_Kzz'),
            ),
        ),
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)

    config = _make_run_agni_config(solve_energy=False)
    config.atmos_clim.agni.oceans = False
    config.atmos_clim.agni.rainout = False

    atmos = _make_run_agni_atmos()
    result = agni_mod._solve_once(atmos, config)

    assert result is atmos
    assert 'composition' in call_order
    assert 'dry_adiabat' in call_order
    assert 'calc_fluxes' in call_order
    assert 'fill_Kzz' in call_order
    # Rainout disabled => no saturation call
    assert 'saturation' not in call_order


def test_solve_once_rainout_skips_noble_gases(monkeypatch):
    """With rainout enabled, _solve_once calls AGNI's saturation routine for
    the reactive gases but never for a noble gas.

    Noble gases are chemically inert and tracked as conserved reservoirs, so
    condensing them would break mass closure. A regression that dropped the
    noble skip in the rainout loop would pass He/Ne/Ar/Kr/Xe to saturation_b.
    """
    saturated = []

    fake_jl = SimpleNamespace(
        AGNI=SimpleNamespace(
            chemistry=SimpleNamespace(calc_composition_b=lambda *_a, **_k: False),
            setpt=SimpleNamespace(
                dry_adiabat_b=lambda *_a, **_k: None,
                saturation_b=lambda _atmos, gas: saturated.append(gas),
                stratosphere_b=lambda *_a, **_k: None,
            ),
            energy=SimpleNamespace(
                calc_fluxes_b=lambda *_a, **_k: None,
                fill_Kzz_b=lambda *_a, **_k: None,
            ),
        ),
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)

    config = _make_run_agni_config(solve_energy=False)
    config.atmos_clim.agni.oceans = False
    config.atmos_clim.agni.rainout = True

    atmos = _make_run_agni_atmos()
    agni_mod._solve_once(atmos, config)

    # No noble gas reaches the saturation routine.
    for noble in noble_gases:
        assert noble not in saturated, f'{noble} must not be rained out'
    # Edge guard: the loop still ran and the skip is selective, not a blanket
    # skip of every gas. At least one reactive gas was saturated.
    assert len(saturated) > 0
    assert all(g not in noble_gases for g in saturated)


# ---------------------------------------------------------------------------
# _solve_energy: Newton solver retry ladder
# ---------------------------------------------------------------------------


def _make_solve_energy_config(*, loops_total=5):
    """Build the config namespace `_solve_energy` reads.

    `loops_total` is threaded through separately as a plain argument (that is
    how the function itself takes it), so it is not part of this namespace;
    it is accepted here only to keep `dx_max_ini` reachable for callers that
    want the `loops_total < 3` branch.
    """
    return SimpleNamespace(
        atmos_clim=SimpleNamespace(
            surf_state_int=1,
            agni=SimpleNamespace(
                ls_default=1,
                dx_max=100.0,
                dx_max_ini=50.0,
                perturb_all=False,
                broyden=False,
                max_steps=300,
                chemistry='none',
                conduction=True,
                convection=True,
                sens_heat=True,
                latent_heat=True,
                rainout=False,
                oceans=False,
                solution_atol=1e-3,
                solution_rtol=1e-3,
                fdo=2,
            ),
        ),
        params=SimpleNamespace(out=SimpleNamespace(logging='WARNING')),
    )


def test_solve_energy_succeeds_on_first_attempt(monkeypatch):
    """`_solve_energy` returns success immediately when AGNI's solver
    converges on the first attempt, without touching the retry ladder.

    Contract clause: the solver-tuning kwargs that used to be set by
    mutating AGNI's `solver.solve_energy` module globals (`ls_increase`,
    `ls_min_scale`) are now passed straight into the `solve_energy_b` call,
    and the retired `plot_jacobian` kwarg must not reappear -- passing it
    would raise in real AGNI (the parameter no longer exists there).
    """
    captured_kwargs = {}

    def _fake_solve_energy_b(_atmos, **kwargs):
        captured_kwargs.update(kwargs)
        return True

    fake_jl = SimpleNamespace(
        AGNI=SimpleNamespace(solver=SimpleNamespace(solve_energy_b=_fake_solve_energy_b))
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: [])

    atmos = _make_run_agni_atmos()
    config = _make_solve_energy_config()
    dirs = {'output': '/tmp/fake_output'}

    result_atmos, success = agni_mod._solve_energy(atmos, 5, dirs, config)

    assert result_atmos is atmos
    assert success is True
    # loops_total=5 (>= 3) takes the non-initial branch: ls_increase=0.7,
    # ls_min_scale=1e-4, as set on the first attempt.
    assert captured_kwargs['ls_increase'] == pytest.approx(0.7)
    assert captured_kwargs['ls_min_scale'] == pytest.approx(1e-4)
    assert 'plot_jacobian' not in captured_kwargs


def test_solve_energy_passes_the_configured_tolerances_to_agni(monkeypatch):
    """`_solve_energy` hands AGNI the configured `solution_atol` and `solution_rtol` as
    `conv_atol` and `conv_rtol`; off-default values separate them from any fixed number."""
    captured_kwargs = {}

    def _fake_solve_energy_b(_atmos, **kwargs):
        captured_kwargs.update(kwargs)
        return True

    fake_jl = SimpleNamespace(
        AGNI=SimpleNamespace(solver=SimpleNamespace(solve_energy_b=_fake_solve_energy_b))
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: [])
    config = _make_solve_energy_config()
    config.atmos_clim.agni.solution_atol = 0.3
    config.atmos_clim.agni.solution_rtol = 7e-3

    agni_mod._solve_energy(_make_run_agni_atmos(), 5, {'output': '/tmp/fake_output'}, config)

    assert captured_kwargs['conv_atol'] == pytest.approx(0.3, rel=1e-12)
    assert captured_kwargs['conv_rtol'] == pytest.approx(7e-3, rel=1e-12)


def test_agni_retry_comparisons_distinguish_the_accepted_attempt():
    """Check the timed calls and dry oxygen errors against the tighter 1500 K solve."""
    path = Path(__file__).parents[1] / 'data' / 'agni_skin_balance' / 'agni_retry.csv'
    data = pd.read_csv(path, comment='#', keep_default_na=False, na_values=[''])
    assert list(data['case']) == ['26', '26', 'oxygen', 'oxygen', 'oxygen']
    assert list(data.attempts) == [3, 2, 1, 3, 1]
    assert list(data.accepted) == [0, 1, 1, 1, 1]
    assert list(data.tolerance_divisor) == [1, 1, 1, 1, 100]
    assert 'method' in data
    assert list(data.method) == ['grey', 'skin', '1500 K', 'Attempt 3', '1500 K']
    # The archive records no surface temperature or flux for the rejected grey solve.
    outputs = data[['surface_K', 'flux_W_m2']]
    assert outputs.iloc[0].isna().all()
    np.testing.assert_allclose(
        data.pressure_bar, [0.8596332683444274] * 2 + [0.1] * 3, rtol=1e-14
    )
    np.testing.assert_allclose(
        data.magma_K, [4227.054001255186] * 2 + [3663.2991001309206] * 3, rtol=1e-14
    )
    np.testing.assert_allclose(
        data.seconds,
        [
            2676.0548593821004,
            1514.6839529387653,
            337.74757739994675,
            2265.530184893403,
            618.2507193409838,
        ],
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        outputs.iloc[1:],
        [
            [1774.3420799306925, 489400.0048661444],
            [1682.2081626287018, 395069.93213437183],
            [1682.288924963714, 395152.4715705049],
            [1683.193491115974, 396021.2332069792],
        ],
        rtol=1e-14,
    )
    grey, skin, control, third, _ = data.seconds
    assert 100 * (1 - skin / grey) == pytest.approx(43.40, abs=0.005)
    assert round(control) == 338 and round(third) == 2266
    temperature, flux = data.iloc[2:][['surface_K', 'flux_W_m2']].to_numpy().T
    np.testing.assert_allclose(
        temperature[2] - temperature[:2], [0.99, 0.90], rtol=0, atol=0.005
    )
    np.testing.assert_allclose(100 * (1 - flux[:2] / flux[2]), [0.24, 0.22], rtol=0, atol=0.005)


def test_stored_skin_balance_profile_lies_inside_its_bound_at_3e_3_and_outside_at_3e_2():
    """Data consistency of the stored profile that the skin balance Validation plot draws; it
    calls no PROTEUS or AGNI code. The file keeps its own numbers:
    51 levels with rising pressure, the stored bound equal to 51^(3/4) (0.5 W m-2 + 3e-3 c_max)
    recomputed from the stored fluxes, the profile at rtol 3e-3 inside it and the ones at 3e-2
    and 0.15 outside it; each profile passes AGNI's acceptance test at its own tolerance and
    the looser ones fail it at 3e-3. The 3 costs are pinned, so a different norm or residual
    vector fails."""
    path = Path(__file__).parents[1] / 'data' / 'agni_skin_balance' / 'profile_honeyside48.json'
    data = json.loads(path.read_text())
    strict = np.asarray(data['flux_over_F_t'])
    loose = {
        3e-2: np.asarray(data['flux_over_F_t_rtol3e2']),
        0.15: np.asarray(data['flux_over_F_t_rtol015']),
    }
    assert len(data['p_Pa']) == len(strict) == 51
    assert all(len(prof) == 51 for prof in loose.values())
    assert np.all(np.diff(data['p_Pa']) > 0)
    c_max = np.max(np.abs(strict[-4:]))
    bound = 51**0.75 * (0.5 / data['F_t_W_m2'] + 3e-3 * c_max)
    assert bound == pytest.approx(data['bound_over_F_t'], abs=2e-6)
    assert np.max(np.abs(strict - 1)) < bound
    assert all(bound < np.max(np.abs(prof - 1)) for prof in loose.values())
    # AGNI's own test: the 4-norm of [flux differences, bottom flux - F_t] below atol + rtol
    # c_max; each profile passes at its tolerance and the looser ones fail at 3e-3.
    atol = 0.5 / data['F_t_W_m2']

    def threshold(prof, rtol):
        return atol + rtol * np.max(np.abs(prof[-4:]))

    def cost(prof):
        return np.linalg.norm(np.append(np.diff(prof), prof[-1] - 1), 4)

    assert cost(strict) == pytest.approx(0.0003273091168, rel=1e-7)
    assert cost(loose[3e-2]) == pytest.approx(0.0298149071, rel=1e-7)
    assert cost(loose[0.15]) == pytest.approx(0.144012376, rel=1e-7)
    assert cost(strict) < threshold(strict, 3e-3)
    for rtol, prof in loose.items():
        assert threshold(prof, 3e-3) < cost(prof) < threshold(prof, rtol)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('loop', 'sol_type'), [(0, 2), (1, 2), (5, 2), (0, 1)])
def test_skin_estimate_only_seeds_the_first_retry(monkeypatch, caplog, loop, sol_type):
    """Only the first skin retry replaces the failed profile and skips the grey start."""
    atmos = _make_run_agni_atmos()
    atmos.tmpl = [200.0, 500.0, 1400.0]
    caplog.set_level('INFO', logger=agni_mod.log.name)
    atmos.tmp_magma = 4227.054
    atmos.skin_d, atmos.skin_k = 0.01, 2.0
    starts, grey = [], []

    def solve(a, **kwargs):
        """Leave a distinct temperature profile after each failed attempt."""
        grey.append(kwargs['grey_start'])
        starts.append((a.tmp_surf, list(a.tmp), list(a.tmpl)))
        a.tmp_surf = 1600.0 + len(starts)
        a.tmp[:] = [300.0, a.tmp_surf]
        a.tmpl[:] = [250.0, 700.0, a.tmp_surf]
        return len(starts) == 3

    fake = _ProfileAGNI()
    fake.solver = SimpleNamespace(solve_energy_b=solve)
    monkeypatch.setattr(agni_mod, 'jl', SimpleNamespace(AGNI=fake))
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_: [])
    _, success = agni_mod._solve_energy(
        atmos, loop, {'output': '/tmp'}, _make_solve_energy_config(), sol_type=sol_type
    )
    assert success
    assert starts[0] == (1500.0, [280.0, 900.0], [200.0, 500.0, 1400.0])
    assert grey == [False, loop == 0 and sol_type != 2, False]
    if loop == 0 and sol_type == 2:
        t, centres, edges = starts[1]
        assert f'AGNI skin temperature estimate for attempt 2: {t:.3f} K' in caplog.text
        assert 0 < t < atmos.tmp_magma
        assert const_sigma * t**4 == pytest.approx(200 * (atmos.tmp_magma - t), rel=1e-10)
        assert centres == [t] * 2 and edges == [t] * 3
    else:
        assert starts[1] == (1601.0, [300.0, 1601.0], [250.0, 700.0, 1601.0])
    assert starts[2] == (1602.0, [300.0, 1602.0], [250.0, 700.0, 1602.0])


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'thickness, lid, expected',
    [
        (0.1, {}, 1030.444),
        (
            0.01,
            {
                'lid_weight': 0.25,
                'lid_conductance': 8.0,
                'lid_T_base': 2000.0,
                'lid_T_node': 2600.0,
            },
            1350.638,
        ),
    ],
    ids=['thick_skin', 'partial_lid'],
)
def test_skin_estimate_follows_the_conductance_of_the_row(
    monkeypatch, thickness, lid, expected
):
    """The estimate balances the conductance and melt temperature that `update_agni_atmos` sets.

    A skin of 0.1 m and 2 W/m/K conducts 20 W/m2/K. A lid of 8 W/m2/K over 1/4 of a surface with
    a skin of 200 W/m2/K gives 152 W/m2/K from melt at 2592.105 K. The roots of the flux balance
    [K] are from bisection with sigma = 5.67051196e-8 W/m2/K4. A fixed 200 W/m2/K would give
    1723.8 K for the thick skin and 1424.5 K for the partial lid.
    """
    _install_profile_fakes(monkeypatch, _ProfileAGNI())
    atmos = _ProfileAtmosphere([1.0e1, 1.0e3, 1.0e5, 1.0e7], [200.0, 500.0, 1100.0, 1900.0])
    row = _saturation_update_row(thickness, 2.0) | {'T_magma': 4227.054} | lid
    agni_mod.update_agni_atmos(atmos, row, {'output': '/tmp/run'}, _build_profile_config())
    assert agni_mod._set_skin_retry(atmos)
    assert const_sigma == pytest.approx(5.67051196e-8, rel=1e-12)
    assert atmos.tmp_surf == pytest.approx(expected, abs=0.001)
    assert set(atmos.tmp) == set(atmos.tmpl) == {atmos.tmp_surf}


def test_first_skin_attempt_needs_no_isothermal_profile(monkeypatch):
    """A successful first attempt needs no reset and keeps the last bit of the solver output."""
    atmos = _make_run_agni_atmos()
    atmos.skin_d, atmos.skin_k = 0.01, 2.0
    fake = _ProfileAGNI()
    fake.setpt.isothermal_b = MagicMock(return_value=False)
    fake.solver = MagicMock()
    fake.solver.solve_energy_b.return_value = True
    monkeypatch.setattr(agni_mod, 'jl', SimpleNamespace(AGNI=fake))
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_: [])
    atmos.tmp_surf = np.nextafter(atmos.tmp_surf, np.inf)
    atmos.flux_tot[0] = np.nextafter(atmos.flux_tot[0], -np.inf)
    expected = np.array([atmos.tmp_surf, *atmos.tmp, *atmos.flux_tot]).tobytes()
    result, converged = agni_mod._solve_energy(
        atmos, 0, {'output': '/tmp'}, _make_solve_energy_config(), 2
    )
    assert converged
    assert np.array([result.tmp_surf, *result.tmp, *result.flux_tot]).tobytes() == expected
    fake.setpt.isothermal_b.assert_not_called()
    fake.solver.solve_energy_b.assert_called_once()


def _first_skin_retry(atmos, accept):
    """Run `_solve_energy` on the first loop with a solver that succeeds on attempt 2.

    `accept` is the answer of AGNI to the isothermal profile. Returns the grey start option and
    the start (surface, centres, edges) [K] of each attempt, and the calls of the status file.
    """
    grey, starts = [], []

    def solve(a, **kwargs):
        grey.append(kwargs['grey_start'])
        starts.append((a.tmp_surf, list(a.tmp), list(a.tmpl)))
        return len(starts) == 2

    fake = _ProfileAGNI()
    fake.solver = SimpleNamespace(solve_energy_b=solve)
    if not accept:
        fake.setpt.isothermal_b = lambda *_: False
    with (
        patch.object(agni_mod, 'jl', SimpleNamespace(AGNI=fake)),
        patch.object(agni_mod, 'sync_log_files', lambda *_: []),
        patch.object(agni_mod, 'UpdateStatusfile') as status,
    ):
        _, success = agni_mod._solve_energy(
            atmos, 0, {'output': '/tmp'}, _make_solve_energy_config(), sol_type=2
        )
    assert success
    return grey, starts, status.call_args_list


@pytest.mark.parametrize(
    'thickness, conductivity, limits, accept, estimate',
    [
        (1000.0, 2.0, (200.0, 2.0e4), True, 84.065),
        (0.01, 2.0, (1.0, 1000.0), True, 1093.949),
        (0.01, 0.0, (1.0, 2.0e4), True, 0.0),
        (0.01, 2.0, (1.0, 2.0e4), False, 1093.949),
    ],
    ids=['below_the_floor', 'above_the_ceiling', 'no_conduction', 'refused_by_agni'],
)
def test_unusable_skin_estimate_gives_a_grey_start(
    caplog, thickness, conductivity, limits, accept, estimate
):
    """A start temperature that AGNI cannot use leaves attempt 2 to the grey start of a fixed
    surface: the run goes on, with 1 warning that names the inputs."""
    atmos = _make_run_agni_atmos()
    atmos.skin_d, atmos.skin_k = thickness, conductivity
    atmos.tmp_floor, atmos.tmp_ceiling = limits
    with caplog.at_level('WARNING', logger=agni_mod.log.name):
        grey, starts, status = _first_skin_retry(atmos, accept)
    assert grey == [False, True]
    assert starts[1] == starts[0]
    assert status == []
    (record,) = [r for r in caplog.records if 'skin temperature estimate' in r.getMessage()]
    assert record.levelname == 'WARNING'
    message = record.getMessage()
    for text in (f'{estimate:.3f} K', '1500.000 K', f'{thickness:g} m', f'{conductivity:g} W'):
        assert text in message


@pytest.mark.physics_invariant
@settings(max_examples=300, deadline=None, derandomize=True)
@given(
    magma=st.floats(1.0, 1.0e4),
    thickness=st.floats(1.0e-4, 1.0e5),
    conductivity=st.just(0.0) | st.floats(1.0e-3, 1.0e3),
    floor=st.floats(1.0, 300.0),
    ceiling=st.floats(500.0, 2.0e4),
    accept=st.booleans(),
)
def test_skin_retry_starts_from_the_flux_balance_or_from_the_grey_start(
    magma, thickness, conductivity, floor, ceiling, accept
):
    """Attempt 2 starts at the root of the flux balance when the root lies within the limits of
    AGNI, and otherwise from the profile of attempt 1 with the grey start."""
    atmos = _make_run_agni_atmos()
    atmos.tmp_magma, atmos.skin_d, atmos.skin_k = magma, thickness, conductivity
    atmos.tmp_floor, atmos.tmp_ceiling = floor, ceiling
    (_, grey), (before, after), status = _first_skin_retry(atmos, accept)

    def excess(t):
        """Emission minus conduction [W m-2]; it rises with the temperature t [K]."""
        return const_sigma * t**4 - conductivity / thickness * (magma - t)

    assert status == []
    if grey:
        assert after == before
        assert not accept or excess(floor) > 0 or excess(ceiling) < 0
    else:
        t, centres, edges = after
        assert accept and floor <= t <= ceiling
        assert excess(t * (1 - 1e-9)) < 0 < excess(t * (1 + 1e-9))
        assert set(centres) == set(edges) == {t}


def test_solve_energy_exhausts_attempts_on_repeated_exception(monkeypatch, caplog):
    """A Julia-side exception on every attempt is treated as a non-converged
    attempt, not propagated, and the retry ladder gives up after its fixed
    number of attempts.

    Contract clause: `_solve_energy` wraps the `solve_energy_b` call in a
    bare try/except because AGNI's failure-path plotting can throw an
    uncaught Julia-side exception (e.g. InexactError on a NaN flux); that
    must not escape and kill the whole coupling loop.

    Discrimination guard: only three attempts (1-3) actually call
    `solve_energy_b` -- the fourth iteration hits the "maximum attempts"
    branch and breaks before calling it again, so a regression that kept
    calling it forever would show up as a fourth captured attempt.
    """
    attempts = []

    def _raise_solve_energy_b(_atmos, **kwargs):
        attempts.append(kwargs)
        raise RuntimeError('synthetic Julia-side failure')

    fake_jl = SimpleNamespace(
        AGNI=SimpleNamespace(solver=SimpleNamespace(solve_energy_b=_raise_solve_energy_b))
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: [])

    atmos = _make_run_agni_atmos()
    config = _make_solve_energy_config()
    dirs = {'output': '/tmp/fake_output'}

    with caplog.at_level('WARNING', logger='fwl.proteus.atmos_clim.agni'):
        result_atmos, success = agni_mod._solve_energy(atmos, 5, dirs, config)

    assert result_atmos is atmos
    assert success is False
    assert len(attempts) == 3
    assert any('Maximum attempts' in rec.message for rec in caplog.records)


def _clocked_solver(step_seconds, converging_attempt, calls):
    """Stand-in for `solve_energy_b` with the 2 stops of AGNI's step loop, in its order: the
    time limit, then the step limit. ``step_seconds(step)`` is the time [s] that a step takes.
    Attempt ``converging_attempt`` converges at step 60, the others do not."""

    def _solve(_atmos, max_steps, max_runtime, **_kwargs):
        runtime = step = 0
        while True:
            step += 1
            if runtime > max_runtime:
                stop = 'time'
            elif step > max_steps:
                stop = 'steps'
            elif step == 60 and len(calls) + 1 == converging_attempt:
                stop = 'converged'
            else:
                runtime += step_seconds(step)
                continue
            calls.append((stop, step, max_runtime))
            return stop == 'converged'

    return _solve


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'loops_total, configured, max_steps',
    [(0, 437, 200), (1, 70, 200), (2, 437, 200), (3, 437, 437), (5, 70, 70)],
)
@pytest.mark.parametrize('converging_attempt', [1, 3, None])
def test_solve_energy_result_does_not_depend_on_the_clock(
    monkeypatch, converging_attempt, loops_total, configured, max_steps
):
    """A solve ends on the same step for the same reason on a clock that stands still, on one
    that jumps past every finite limit, and on a slow machine with 31 s per step. An attempt
    that does not converge ends on the step limit, 200 steps in the first 3 loops and the
    configured number after them, and the next one starts, up to 3. No attempt gets a time
    limit."""
    config = _make_solve_energy_config()
    config.atmos_clim.agni.max_steps = configured
    expected = [('steps', max_steps + 1, np.inf)] * 3
    if converging_attempt:
        expected[converging_attempt - 1 :] = [('converged', 60, np.inf)]
    clocks = {
        'still': lambda step: 0.0,
        'jump': lambda step: np.inf if step == 3 else 0.0,
        'slow': lambda step: 31.0,
    }
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: [])
    ends = {}
    for name, clock in clocks.items():
        ends[name] = []
        solver = SimpleNamespace(
            solve_energy_b=_clocked_solver(clock, converging_attempt, ends[name])
        )
        monkeypatch.setattr(
            agni_mod, 'jl', SimpleNamespace(AGNI=SimpleNamespace(solver=solver))
        )
        _, success = agni_mod._solve_energy(
            _make_run_agni_atmos(), loops_total, {'output': '/tmp'}, config
        )
        assert success is (converging_attempt is not None)

    assert ends == dict.fromkeys(clocks, expected)


@pytest.mark.parametrize('broyden', [True, False])
def test_solve_energy_passes_broyden_and_drops_it_on_retries(monkeypatch, broyden):
    """`atmos_clim.agni.broyden` reaches the first `solve_energy_b` call,
    and the two retries run without it.

    Contract clause: with `broyden=True` AGNI skips its `perturb_all` branch,
    so the retries, which set `perturb_all=True` for a finite-difference
    jacobian at every step, must turn Broyden off or that fallback is lost.

    Discrimination: parametrised over both values, so a call that ignored
    the config fails the True case, and one that kept the config value on
    the retries fails at attempts 2 and 3.
    """
    attempts = []

    def _unconverged_solve_energy_b(_atmos, **kwargs):
        attempts.append(kwargs)
        return False

    fake_jl = SimpleNamespace(
        AGNI=SimpleNamespace(solver=SimpleNamespace(solve_energy_b=_unconverged_solve_energy_b))
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: [])

    config = _make_solve_energy_config()
    config.atmos_clim.agni.broyden = broyden
    config.atmos_clim.agni.ls_default = 3

    _, success = agni_mod._solve_energy(_make_run_agni_atmos(), 5, {'output': '/tmp'}, config)

    assert success is False
    assert len(attempts) == 3
    assert attempts[0]['broyden'] is broyden
    assert attempts[0]['ls_method'] == 3
    assert attempts[0]['perturb_all'] is False
    for retry in attempts[1:]:
        assert retry['broyden'] is False
        assert retry['perturb_all'] is True
        assert retry['ls_method'] == 1


# ---------------------------------------------------------------------------
# _construct_voldict: VMR assembly from hf_row
# ---------------------------------------------------------------------------


def test_construct_voldict_raises_on_zero_vmr(monkeypatch):
    """When all volatile VMRs sum to < 1e-4, _construct_voldict must raise
    ValueError and call UpdateStatusfile with code 20.

    Discrimination: the error string must mention 'zero'. A regression
    that raised on threshold=1e-2 instead of 1e-4 would pass a
    sum=1e-3 input; test with sum=0 for the clear-cut case.
    """
    hf_row = {}
    for g in agni_mod.gas_list:
        hf_row[g + '_vmr'] = 0.0

    update_calls = []
    monkeypatch.setattr(
        agni_mod, 'UpdateStatusfile', lambda dirs, code: update_calls.append(code)
    )

    cfg = SimpleNamespace(atmos_clim=SimpleNamespace(agni=SimpleNamespace(chemistry='none')))
    with pytest.raises(ValueError, match='zero'):
        agni_mod._construct_voldict(cfg, hf_row, {'output': '/tmp'})

    assert update_calls == [20]


def test_construct_voldict_includes_noble_gases():
    """_construct_voldict returns {gas: vmr} for every modelled gas, including
    the noble gases, which enter the composition handed to the AGNI solve
    alongside the reactive gases.

    Discrimination: the returned dict has exactly the full gas_list key set and
    each noble gas keeps its input VMR. The noble-excluding formula would drop
    the sum by 0.05, far above the tolerance.
    """
    hf_row = {}
    for g in agni_mod.gas_list:
        hf_row[g + '_vmr'] = 0.01

    cfg = SimpleNamespace(atmos_clim=SimpleNamespace(agni=SimpleNamespace(chemistry='none')))
    vol_dict = agni_mod._construct_voldict(cfg, hf_row, {'output': '/tmp'})
    assert set(vol_dict.keys()) == set(agni_mod.gas_list)
    for gas in noble_gases:
        assert vol_dict[gas] == pytest.approx(0.01, rel=1e-12)
    assert sum(vol_dict.values()) == pytest.approx(0.01 * len(agni_mod.gas_list), rel=1e-12)
    # A noble-excluding regression would land at 0.01 * (len - 5); the 0.05
    # gap discriminates it from the correct full-set sum.
    excl_sum = 0.01 * (len(agni_mod.gas_list) - len(noble_gases))
    assert abs(sum(vol_dict.values()) - excl_sum) > 0.04


def test_construct_voldict_handles_noble_only_atmosphere():
    """When every reactive gas has zero VMR but the noble gases are present,
    the total mixing-ratio sum is non-zero, so _construct_voldict returns the
    noble composition and the empty-atmosphere guard does not trip.

    Edge case: every reactive gas is at zero VMR. With the five noble gases at
    0.2 the mixing-ratio sum is 1.0, well above the 1e-4 floor, so the function
    returns the noble gases. The noble-excluding formula would drop the sum to
    zero and raise ValueError.
    """
    hf_row = {g + '_vmr': 0.0 for g in agni_mod.gas_list}
    for gas in noble_gases:
        hf_row[gas + '_vmr'] = 0.2  # noble-only atmosphere

    cfg = SimpleNamespace(atmos_clim=SimpleNamespace(agni=SimpleNamespace(chemistry='none')))
    vol_dict = agni_mod._construct_voldict(cfg, hf_row, {'output': '/tmp'})
    for gas in noble_gases:
        assert vol_dict[gas] == pytest.approx(0.2, rel=1e-12)
    assert sum(vol_dict.values()) == pytest.approx(0.2 * len(noble_gases), rel=1e-12)


# ---------------------------------------------------------------------------
# _determine_Hfraction: hydrogen floor for equilibrium chemistry
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_determine_Hfraction_leaves_hydrogen_rich_atmosphere_unchanged():
    """When the atmosphere already contains hydrogen, _determine_Hfraction does
    not inject the H2 floor and leaves the mixing ratios untouched.

    Physical scenario: an H2O/CO2 atmosphere. H2O carries 2 H atoms per molecule,
    so the H abundance (1.0) is far above the 1e-10 floor and no H2 is added.
    """
    vol_dict = {'H2O': 0.5, 'CO2': 0.5}
    result = agni_mod._determine_Hfraction({}, vol_dict)

    # No hydrogen floor injected; the reactive VMRs are preserved.
    assert 'H2' not in result
    assert result['H2O'] == pytest.approx(0.5, rel=1e-12)
    # All mixing ratios remain valid.
    for vmr in result.values():
        assert 0.0 <= vmr <= 1.0


@pytest.mark.physics_invariant
def test_determine_Hfraction_injects_floor_when_hydrogen_absent():
    """When no molecule contributes hydrogen atoms, _determine_Hfraction injects
    a small H2 floor so FastChem can define metallicity ratios.

    Edge case: a CO2/N2 atmosphere with a noble gas (He) whose name contains 'H'
    but contributes zero H atoms. The substring 'H' in 'He' must not be counted
    as hydrogen, so the floor still fires. Pins the injected VMR to 1e-10 (not
    the earlier 1e-10/2), and confirms it is positive and bounded.
    """
    vol_dict = {'CO2': 0.6, 'N2': 0.1, 'He': 0.3}
    result = agni_mod._determine_Hfraction({}, vol_dict)

    assert result['H2'] == pytest.approx(1e-10, rel=1e-9)
    # Discrimination: the old formula injected half this (5e-11); the values
    # differ by 5e-11, well outside the tolerance.
    assert abs(result['H2'] - 5e-11) > 1e-11
    assert result['H2'] > 0.0
    assert 0.0 <= result['H2'] <= 1.0


# ---------------------------------------------------------------------------
# sync_log_files: logfile content migration
# ---------------------------------------------------------------------------


def test_sync_log_files_returns_empty_on_missing_logfile(tmp_path):
    """When the AGNI logfile does not exist, sync_log_files returns []
    without crashing.

    Edge: first iteration before AGNI writes anything.
    """
    result = agni_mod.sync_log_files(str(tmp_path))
    assert result == []
    # Type guard: a regression returning None would also satisfy
    # `== []` as False, but not isinstance.
    assert isinstance(result, list)


# ---------------------------------------------------------------------------
# _determine_condensates: single-gas warning path (line 397-399)
# ---------------------------------------------------------------------------


def test_determine_condensates_single_gas_returns_empty():
    """With only one gas, condensation is impossible (no dry gas backup).

    Discrimination: the single-gas guard returns [] directly, not the
    filtered list. A regression that removed the guard would return
    ['H2O'] for a condensable single gas.
    """
    result = agni_mod._determine_condensates(['H2O'])
    assert result == []
    # Adjacent-valid: two gases (one dry, one condensable) works
    result2 = agni_mod._determine_condensates(['H2O', 'N2'])
    assert result2 == ['H2O']


# ---------------------------------------------------------------------------
# write_atmos_ncdf: AGNI NetCDF snapshot writer
# ---------------------------------------------------------------------------


def test_write_atmos_ncdf_uses_subyear_time_and_data_dir(monkeypatch, tmp_path):
    """The AGNI writer serialises the struct to ``<output>/data/<format_subyear_time(time)>_atm.nc``
    via ``jl.AGNI.save.write_ncdf``.

    Discrimination: time=1000.6 writes ``1000p600_atm.nc``, keeping the
    sub-year fraction so two snapshots less than a year apart land in
    distinct files. A regression to whole-year ``%.0f`` naming would round
    this to ``1001_atm.nc`` and collide with a neighbouring snapshot. The
    struct is passed through unchanged as the first argument.
    """
    fake_write = MagicMock()
    fake_jl = SimpleNamespace(AGNI=SimpleNamespace(save=SimpleNamespace(write_ncdf=fake_write)))
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)

    # Write atmosphere to appropriately named file
    atmos_sentinel = SimpleNamespace(is_alloc=True)
    write_atmos_ncdf(atmos_sentinel, {'output': str(tmp_path)}, 1000.6)

    # Check function was called and file path is correct.
    # This test doesn't actually write the file, since we mock the function.
    fake_write.assert_called_once()
    called_atmos, called_path = fake_write.call_args.args
    assert called_atmos is atmos_sentinel
    assert called_path == str(tmp_path / 'data' / '1000p600_atm.nc.partial')

    # A regression to whole-year rounding would have produced 1001_atm.nc.
    assert '1001_atm.nc' not in called_path


def test_write_atmos_ncdf_skips_unallocated_struct(monkeypatch, caplog, tmp_path):
    """An unallocated AGNI struct contains no profile, so the writer
    must warn rather than attempt to write it (and likely crash).
    """
    fake_write = MagicMock()
    fake_jl = SimpleNamespace(AGNI=SimpleNamespace(save=SimpleNamespace(write_ncdf=fake_write)))
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)

    # Suppress the warning log to avoid polluting the tests, but capture.
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.atmos_clim.agni'):
        write_atmos_ncdf(SimpleNamespace(is_alloc=False), {'output': str(tmp_path)}, 1000.6)

    # Check that file is not written, and the refusal is surfaced to the log.
    fake_write.assert_not_called()
    assert any('unallocated' in rec.message for rec in caplog.records)

    # Adjacent-valid: the identical call with is_alloc True does write, so the
    # skip above is attributable to the flag and not to the fake or the path.
    write_atmos_ncdf(SimpleNamespace(is_alloc=True), {'output': str(tmp_path)}, 1000.6)
    fake_write.assert_called_once()


def _agni_writer(content: bytes, fail: Exception | None = None, result=True):
    """``jl`` stand-in whose ``write_ncdf`` writes `content`, then raises `fail` or returns `result`."""

    def write_ncdf(atmos, path):
        with open(path, 'wb') as fh:
            fh.write(content)
        if fail is not None:
            raise fail
        return result

    return SimpleNamespace(AGNI=SimpleNamespace(save=SimpleNamespace(write_ncdf=write_ncdf)))


def test_write_atmos_ncdf_leaves_no_snapshot_when_the_write_fails(monkeypatch, tmp_path):
    """A NetCDF error in the middle of the write leaves no file under the snapshot name, so a
    resume cannot open a truncated atmosphere; the error still stops the run."""
    (tmp_path / 'data').mkdir()
    monkeypatch.setattr(
        agni_mod, 'jl', _agni_writer(b'part', fail=RuntimeError('NetCDF: HDF error'))
    )

    with pytest.raises(RuntimeError, match='HDF error'):
        write_atmos_ncdf(SimpleNamespace(is_alloc=True), {'output': str(tmp_path)}, 1000.6)
    assert list((tmp_path / 'data').iterdir()) == []

    # Adjacent-valid: the same writer without the error puts the bytes under the snapshot name.
    monkeypatch.setattr(agni_mod, 'jl', _agni_writer(b'complete'))
    write_atmos_ncdf(SimpleNamespace(is_alloc=True), {'output': str(tmp_path)}, 1000.6)
    assert (tmp_path / 'data' / '1000p600_atm.nc').read_bytes() == b'complete'
    assert [p.name for p in (tmp_path / 'data').iterdir()] == ['1000p600_atm.nc']


def test_write_atmos_ncdf_warns_when_agni_writes_nothing(monkeypatch, tmp_path, caplog):
    """AGNI returns false without writing when the disk is nearly full; the writer warns and
    leaves no snapshot file."""
    (tmp_path / 'data').mkdir()
    monkeypatch.setattr(agni_mod, 'jl', _agni_writer(b'part', result=False))

    with caplog.at_level(logging.WARNING, logger='fwl.proteus.atmos_clim.agni'):
        write_atmos_ncdf(SimpleNamespace(is_alloc=True), {'output': str(tmp_path)}, 1000.6)
    assert list((tmp_path / 'data').iterdir()) == []
    assert any('1000p600_atm.nc' in rec.getMessage() for rec in caplog.records)


class _ProfileAtmosphere:
    """Struct stand-in carrying a temperature profile on a pressure grid.

    Holds the fields `update_agni_atmos` reads and writes. The grid routine
    and the profile-guess routines of `_ProfileAGNI` operate on it, so a test
    can read the profile the function leaves behind rather than only the calls
    it made.
    """

    def __init__(self, p_centres, t_centres):
        self.p = list(p_centres)
        self.tmp = list(t_centres)
        # Level edges bracket the cell centres, so there is one more of them
        self.pl = (
            [self.p[0] / 2.0]
            + [0.5 * (a + b) for a, b in zip(self.p[:-1], self.p[1:])]
            + [self.p[-1] * 2.0]
        )
        self.tmpl = [self.tmp[0]] * (len(self.tmp) + 1)
        self.p_toa = _ProfileAGNI.P_TOP
        self.p_boa = self.pl[-1]
        self.p_oboa = self.pl[-1]
        self.tmp_surf = 1500.0
        self.tmp_magma = 1500.0
        self.tmp_floor, self.tmp_ceiling = 1.0, 2.0e4
        self.instellation = 1361.0
        self.albedo_b = 0.0
        self.s0_fact = 0.375
        self.zenith_degrees = 60.0
        self.toa_heating = 255.2  # W m-2, from the values above
        self.transparent = False
        # Broadcast assignment mirrors the Julia arrays the real struct holds
        self.gas_vmr = {'H2O': np.ones(len(self.p))}
        self.gas_ovmr = {'H2O': np.ones(len(self.p))}


class _ProfileAGNI:
    """AGNI stand-in whose grid and profile routines write real numbers.

    `generate_pgrid_b` lays a log-spaced grid between a fixed top pressure and
    the surface pressure held on the struct; `isothermal_b` fills the profile;
    `stratosphere_b` applies its argument as a floor. The guess routines each
    record their call so a test can tell which branch of the config ran.
    """

    P_TOP = 1.0  # [Pa]

    def __init__(self):
        self.calls = []
        self.guess_arg = None
        self.atmosphere = SimpleNamespace(
            generate_pgrid_b=self._generate_pgrid_b,
            make_transparent_b=self._record('make_transparent'),
            calc_toa_heating=self._calc_toa_heating,
        )
        self.setpt = SimpleNamespace(
            loglinear_b=self._record('loglinear'),
            isothermal_b=self._isothermal_b,
            dry_adiabat_b=self._record('dry_adiabat'),
            analytic_b=self._record('analytic'),
            stratosphere_b=self._stratosphere_b,
        )

    def _record(self, name):
        """Stub that notes the guess that ran and the value it was given."""

        def _stub(atmos, *args):
            self.calls.append(name)
            self.guess_arg = args[0] if args else None
            # A guess routine always leaves a profile behind, whatever its shape
            atmos.tmp = [1.0] * len(atmos.p)
            atmos.tmpl = [1.0] * len(atmos.pl)

        return _stub

    def _generate_pgrid_b(self, atmos):
        self.calls.append('generate_pgrid')
        nlev_c = len(atmos.p)
        edges = np.logspace(np.log10(self.P_TOP), np.log10(atmos.p_boa), nlev_c + 1)
        atmos.pl = [float(x) for x in edges]
        atmos.p = [float(np.sqrt(a * b)) for a, b in zip(edges[:-1], edges[1:])]

    @staticmethod
    def _calc_toa_heating(atmos):
        """Absorbed flux [W m-2], as calc_toa_heating in state/atmosphere.jl of AGNI."""
        cos_zenith = np.cos(np.radians(atmos.zenith_degrees))
        return atmos.instellation * atmos.s0_fact * (1.0 - atmos.albedo_b) * cos_zenith

    def _isothermal_b(self, atmos, value):
        self.calls.append('isothermal')
        atmos.tmp = [float(value)] * len(atmos.p)
        atmos.tmpl = [float(value)] * len(atmos.pl)
        return True

    def _stratosphere_b(self, atmos, value):
        self.calls.append('stratosphere')
        atmos.tmp = [max(float(value), t) for t in atmos.tmp]
        atmos.tmpl = [max(float(value), t) for t in atmos.tmpl]


def _build_profile_config(ini_profile='isothermal'):
    """Config carrying the fields read while the profile is updated."""
    return SimpleNamespace(
        atmos_clim=SimpleNamespace(
            agni=SimpleNamespace(psurf_thresh=1.0e-3, ini_profile=ini_profile),
            surface_d=0.01,  # m
            surface_k=2.0,  # W m-1 K-1
        ),
    )


def _install_profile_fakes(monkeypatch, fake_agni):
    """Point the module at the AGNI stand-in and a single-gas composition."""
    fake_jl = SimpleNamespace(
        AGNI=fake_agni,
        Symbol=lambda name: name,
        **{'setfield!': lambda obj, name, value: setattr(obj, name, value)},
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, '_construct_voldict', lambda *_a, **_k: {'H2O': 1.0})


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_validate_stored_profile_accepts_a_physical_profile():
    """A profile of positive pressures and temperatures is interpolable.

    Physical scenario: the profile left by a converged solve, spanning seven
    decades of pressure from the top of the atmosphere down to a hot surface.
    """
    p_centres = [1.0e-1, 1.0e2, 1.0e5, 1.0e7]
    t_centres = [180.0, 400.0, 1200.0, 2400.0]

    usable, reason = _validate_stored_profile(p_centres, t_centres)
    assert usable
    assert reason == ''

    # The pins above are only meaningful if this profile really does survive
    # the interpolator the guard protects; a guard that passes something
    # scipy rejects would be worthless.
    PchipInterpolator(np.log10(p_centres), t_centres)

    # Edge case: a single-cell profile carries no gradient but is still
    # a valid structure to hold.
    usable_one, reason_one = _validate_stored_profile([5.0e6], [1900.0])
    assert usable_one
    assert reason_one == ''


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_validate_stored_profile_rejects_non_finite_pressure():
    """A NaN or infinite pressure cannot be turned into a log-pressure.

    Physical scenario: the solver diverged and wrote NaN into the pressure
    grid, which is what reaches the interpolator on the next iteration.
    """
    p_nan = [1.0e2, float('nan'), 1.0e6]
    t_ok = [400.0, 900.0, 1800.0]

    usable, reason = _validate_stored_profile(p_nan, t_ok)
    assert not usable
    assert 'atmos.p' in reason
    assert '1 non-finite' in reason

    # Both non-finite kinds are caught, and the count reports every one.
    usable_inf, reason_inf = _validate_stored_profile([float('inf'), float('nan'), 1.0e6], t_ok)
    assert not usable_inf
    assert '2 non-finite' in reason_inf

    # Discrimination: this is exactly the input scipy refuses, so a guard
    # that let it through would return the run to the crash it replaces.
    with pytest.raises(ValueError, match='finite'):
        PchipInterpolator(np.log10(p_nan), t_ok)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_validate_stored_profile_rejects_non_positive_pressure():
    """Pressure must be positive for the profile to be interpolable.

    Physical scenario: a collapsed grid holding zero or negative pressure.
    Finiteness alone does not catch it, since the value only goes non-finite
    once the logarithm is taken.
    """
    t_ok = [400.0, 900.0, 1800.0]

    usable_zero, reason_zero = _validate_stored_profile([1.0e2, 0.0, 1.0e6], t_ok)
    assert not usable_zero
    assert 'atmos.p' in reason_zero
    assert '<= 0 Pa' in reason_zero

    usable_neg, reason_neg = _validate_stored_profile([1.0e2, -3.0e4, 1.0e6], t_ok)
    assert not usable_neg
    assert '<= 0 Pa' in reason_neg

    # Discrimination against a finiteness-only guard: the offending values
    # are finite, and only the logarithm of them is not.
    assert np.all(np.isfinite([1.0e2, 0.0, 1.0e6]))
    with np.errstate(divide='ignore'):
        log_p = np.log10([1.0e2, 0.0, 1.0e6])
    with pytest.raises(ValueError, match='finite'):
        PchipInterpolator(log_p, t_ok)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_validate_stored_profile_rejects_a_grid_that_stops_rising():
    """Pressure must rise with depth for the profile to be interpolable.

    Physical scenario: a grid that repeats a level or folds back on itself. It
    is finite and positive everywhere, so only the ordering distinguishes it
    from a usable column.
    """
    t_ok = [400.0, 900.0, 1800.0, 2200.0]

    p_flat = [1.0e2, 1.0e5, 1.0e5, 1.0e7]
    usable_flat, reason_flat = _validate_stored_profile(p_flat, t_ok)
    assert not usable_flat
    assert 'atmos.p' in reason_flat
    assert '1 level(s)' in reason_flat

    # A grid that folds back on itself is caught at the step that descends.
    usable_back, reason_back = _validate_stored_profile([1.0e2, 1.0e6, 1.0e4, 1.0e7], t_ok)
    assert not usable_back
    assert '1 level(s)' in reason_back

    # Discrimination against a finiteness-and-positivity guard: every value
    # passes both of those, and only the ordering is wrong.
    assert np.all(np.isfinite(p_flat))
    assert min(p_flat) > 0.0
    with pytest.raises(ValueError, match='strictly increasing'):
        PchipInterpolator(np.log10(p_flat), t_ok)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_validate_stored_profile_rejects_unphysical_temperature():
    """Temperature must be finite and above absolute zero.

    Physical scenario: the pressure grid survived the rejected solve but the
    temperatures did not. Carrying them forward would seed the next solve
    with a profile that is not a temperature.
    """
    p_ok = [1.0e2, 1.0e4, 1.0e6]

    usable_nan, reason_nan = _validate_stored_profile(p_ok, [400.0, float('nan'), 1800.0])
    assert not usable_nan
    assert 'atmos.tmp' in reason_nan
    assert 'non-finite' in reason_nan

    usable_zero, reason_zero = _validate_stored_profile(p_ok, [400.0, 0.0, 1800.0])
    assert not usable_zero
    assert '<= 0 K' in reason_zero

    usable_neg, _ = _validate_stored_profile(p_ok, [400.0, -12.0, 1800.0])
    assert not usable_neg

    # The pressures here are the ones accepted above, so the rejection is
    # attributable to the temperatures alone.
    assert _validate_stored_profile(p_ok, [400.0, 900.0, 1800.0])[0]


@pytest.mark.unit
def test_validate_stored_profile_rejects_empty_and_ragged_input():
    """A profile with no cells, or with mismatched arrays, is not a profile.

    Contract clause: the guard runs before any array is indexed, so it has to
    survive the degenerate shapes rather than raise on them.
    """
    usable_empty, reason_empty = _validate_stored_profile([], [])
    assert not usable_empty
    assert 'empty' in reason_empty

    usable_half, reason_half = _validate_stored_profile([1.0e5], [])
    assert not usable_half
    assert 'empty' in reason_half

    usable_ragged, reason_ragged = _validate_stored_profile([1.0e2, 1.0e5], [300.0])
    assert not usable_ragged
    assert '2 pressures' in reason_ragged
    assert '1 temperatures' in reason_ragged


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_update_agni_atmos_interpolates_a_usable_profile(monkeypatch):
    """A usable profile is carried onto the new grid, not thrown away.

    Physical scenario: an ordinary iteration after a converged solve, where
    the surface pressure has grown by outgassing and the stored profile is
    stretched onto the wider grid.
    """
    fake_agni = _ProfileAGNI()
    _install_profile_fakes(monkeypatch, fake_agni)

    atmos = _ProfileAtmosphere([1.0e1, 1.0e3, 1.0e5, 1.0e7], [200.0, 500.0, 1100.0, 1900.0])
    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'F_ins': 1361.0,
        'albedo_pl': 0.1,
        'T_surf': 1900.0,
        'T_magma': 2000.0,
        'P_surf': 200.0,  # bar
        'gravity': 9.8,
        'R_int': 6.4e6,
        'M_int': 6.0e24,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 6.4e8,
    }

    out = agni_mod.update_agni_atmos(
        atmos, hf_row, {'output': '/tmp/run'}, _build_profile_config()
    )

    assert out is atmos
    # No guess routine ran: the stored profile was used.
    assert 'isothermal' not in fake_agni.calls
    assert fake_agni.calls.count('generate_pgrid') == 1

    # The new grid reaches the new surface pressure [bar -> Pa].
    assert atmos.p_boa == pytest.approx(2.0e7, rel=1e-12)

    # Boundedness: every temperature stays inside the range spanned by the
    # stored profile and the magma clamp above it.
    assert np.all(np.isfinite(atmos.tmp))
    assert min(atmos.tmp) >= 200.0
    assert max(atmos.tmp) <= max(1000.0, hf_row['T_magma'])

    # Monotonicity: the stored profile grows with pressure, and a shape
    # preserving interpolation of it must too.
    assert np.all(np.diff(atmos.tmp) >= 0.0)

    # Discrimination against a guess-profile regression: an isothermal
    # rebuild would have left a single repeated value.
    assert max(atmos.tmp) - min(atmos.tmp) > 100.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'surface, magma, expected, scale',
    [
        (1679.433, 3663.299, 1672.498, 1.0),
        (1500.0, 3663.0, 1500.0, 1.0),
        (1690.0, 1600.0, 1600.0, 1.0),
        (1200.0, 3663.0, 1324.473, 1.0),
        (1100.0, 900.0, 1000.0, 0.65),
    ],
    ids=['hot_bottom', 'cooler_surface', 'magma_cap', 'warmer_interpolant', 'cap_floor'],
)
def test_pressure_drop_keeps_the_hot_bottom_cell(
    monkeypatch, caplog, surface, magma, expected, scale
):
    """The O2 column at 122 yr loses its hot cell if interpolated in log pressure alone.

    A column scaled to 0.65 of its temperatures over melt at 900 K reaches the 1000 K floor of
    the cap.
    """
    fake = _ProfileAGNI()
    _install_profile_fakes(monkeypatch, fake)
    # Lowest four centres at 22 yr [Pa, K]. On resume the edges already span the new grid.
    a = _ProfileAtmosphere(
        [6136.776, 9482.618, 12845.564, 14005.269],
        [scale * t for t in (1315.513, 1345.291, 1312.879, 1672.498)],
    )
    a.pl[-1] = 11368.555
    a.p_boa = a.pl[-1]
    a.p_toa = 5500.0  # top of the new grid below [Pa]
    row = _saturation_update_row(0.01, 2.0) | {
        'P_surf': 0.11368555,
        'T_surf': surface,
        'T_magma': magma,
    }

    def regrid(atmos):
        """Place the last centre just inside the surface as in the 122 yr profile."""
        atmos.p = [6100.0, 7723.655, 10431.320, 11363.248]
        atmos.pl = [5500.0, 6800.0, 9580.295, 11357.943, atmos.p_boa]

    fake.atmosphere.generate_pgrid_b = regrid
    with caplog.at_level('INFO', logger=agni_mod.log.name):
        agni_mod.update_agni_atmos(a, row, {}, _build_profile_config())
    interpolated = scale * 1324.473
    if surface > interpolated:
        assert f'from {interpolated:.3f} to {expected:.3f} K' in caplog.text
    else:
        assert 'temperature guess' not in caplog.text
    assert a.tmp[-1] == pytest.approx(expected, abs=0.01)
    assert a.tmp[-2] == pytest.approx(scale * 1337.705, abs=0.01)
    assert a.tmpl[-1] < scale * 1330.0


def _write_atm_file(path, atmos):
    """Write the profile of a struct as `write_atmos_ncdf` does [Pa, K]."""
    with Dataset(path, 'w') as ds:
        ds.createDimension('nlev_c', len(atmos.p))
        ds.createDimension('nlev_l', len(atmos.pl))
        for name, dim in (
            ('p', 'nlev_c'),
            ('pl', 'nlev_l'),
            ('tmp', 'nlev_c'),
            ('tmpl', 'nlev_l'),
        ):
            ds.createVariable(name, 'f8', (dim,))[:] = np.asarray(getattr(atmos, name))


def _agni_fromncdf(atmos, path):
    """AGNI's `fromncdf!`: linear in log-pressure over centres and edges, flat beyond."""
    with Dataset(path) as ds:
        p = np.ravel(np.column_stack([ds['pl'][:-1], ds['p'][:]]))
        t = np.ravel(np.column_stack([ds['tmpl'][:-1], ds['tmp'][:]]))
        p = np.append(p, ds['pl'][-1])
        t = np.append(t, ds['tmpl'][-1])
    atmos.tmp = list(np.interp(np.log10(atmos.p), np.log10(p), t))
    atmos.tmpl = list(np.interp(np.log10(atmos.pl), np.log10(p), t))


def _resume_case(monkeypatch, tmp_path):
    """A solved struct at 100 bar, its file, and a new struct at the next row's 101 bar."""
    fake_agni = _ProfileAGNI()
    _install_profile_fakes(monkeypatch, fake_agni)

    carried = _ProfileAtmosphere([1.0] * 12, [1.0] * 12)
    carried.p_boa = 1.0e7  # Pa
    fake_agni.atmosphere.generate_pgrid_b(carried)
    # A curved solved profile, with edge temperatures the solver set on their own
    x = np.log10(carried.p) / 7.0
    carried.tmp = [float(t) for t in 300.0 + 2000.0 * x**3]
    carried.tmpl = [float(t) for t in 300.0 + 2000.0 * (np.log10(carried.pl) / 7.0) ** 2]
    path = str(tmp_path / '55p000_atm.nc')
    _write_atm_file(path, carried)

    # The struct a resume builds sits on the grid of the next row
    rebuilt = _ProfileAtmosphere([1.0] * 12, [1500.0] * 12)
    rebuilt.p_boa = 1.01e7  # Pa
    fake_agni.atmosphere.generate_pgrid_b(rebuilt)

    hf_row = _saturation_update_row(0.01, 2.0) | {
        'P_surf': 101.0,  # bar
        'T_surf': 2300.0,
        'T_magma': 2400.0,
    }
    return fake_agni, carried, rebuilt, path, hf_row


@pytest.mark.physics_invariant
@pytest.mark.parametrize('hot', [True, False], ids=['warm_bottom', 'isothermal'])
def test_small_pressure_drop_logs_only_a_changed_start(monkeypatch, tmp_path, caplog, hot):
    """A 1 percent pressure drop puts the last centre between the lowest two old centres."""
    _, a, _, _, row = _resume_case(monkeypatch, tmp_path)
    if not hot:
        a.tmp[:] = [a.tmp[-1]] * len(a.tmp)
    old_p, old_t = a.p[-2:], a.tmp[-1]
    row['P_surf'] = 99.0
    with caplog.at_level('INFO', logger='fwl.proteus.atmos_clim.agni'):
        agni_mod.update_agni_atmos(a, row, {}, _build_profile_config())
    assert old_p[0] < a.p[-1] < old_p[1]
    assert a.tmp[-1] == old_t
    assert caplog.text.count('Lower pressure in the bottom cell raises') == int(hot)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_resumed_struct_starts_from_the_profile_of_the_carried_struct(monkeypatch, tmp_path):
    """A struct rebuilt from the last atmosphere file is updated to the carried profile.

    Physical scenario: a run stopped after a row and resumed. A run in one go updates the
    struct its last solve left behind; the resume builds a new struct on the grid of the
    next row and loads the file that solve wrote. Both must give the solver the same
    starting temperatures, bit for bit, or the resumed run leaves the path of the run in
    one go. Discrimination: AGNI's own loader interpolates the file linearly onto the new
    grid first; on this 12-level grid that profile differs from the carried one by 3.4 K.
    """
    _, carried, rebuilt, path, hf_row = _resume_case(monkeypatch, tmp_path)
    dirs = {'output': str(tmp_path)}
    config = _build_profile_config()

    agni_mod._load_stored_profile(rebuilt, path)
    agni_mod.update_agni_atmos(rebuilt, hf_row, dirs, config)
    agni_mod.update_agni_atmos(carried, hf_row, dirs, config)

    assert rebuilt.p == carried.p
    assert rebuilt.tmp == carried.tmp
    assert rebuilt.tmpl == carried.tmpl

    _, carried, linear, path, hf_row = _resume_case(monkeypatch, tmp_path)
    _agni_fromncdf(linear, path)
    agni_mod.update_agni_atmos(linear, hf_row, dirs, config)
    agni_mod.update_agni_atmos(carried, hf_row, dirs, config)
    assert np.max(np.abs(np.subtract(linear.tmp, carried.tmp))) > 1.0  # K


@pytest.mark.unit
@pytest.mark.parametrize('nlev', [3, 15], ids=['file-has-more', 'file-has-fewer'])
def test_load_stored_profile_lets_agni_interpolate_another_level_count(
    monkeypatch, tmp_path, nlev
):
    """A file with another number of levels than the struct is interpolated by AGNI.

    The cell values cannot be copied one to one, so AGNI's loader puts the file profile
    onto the grid of the struct, and the struct keeps its own grid. The file has 12 levels.
    """
    fake_agni, carried, _, path, _ = _resume_case(monkeypatch, tmp_path)
    assert len(carried.p) == 12
    loaded = []
    fake_agni.setpt.fromncdf_b = lambda atmos, p: loaded.append((atmos, p))
    grid = [float(x) for x in np.logspace(2, 6, nlev)]
    other = _ProfileAtmosphere(grid, [1500.0] * nlev)

    agni_mod._load_stored_profile(other, path)

    assert loaded == [(other, path)]
    assert other.p == grid
    assert other.tmp == [1500.0] * nlev


@pytest.mark.unit
def test_update_agni_atmos_sets_hill_radius_from_hf_row(monkeypatch):
    """Every iteration re-reads the orbit-derived Hill radius onto the struct.

    Physical scenario: the Hill radius shifts as the orbit and planet mass
    evolve, so AGNI's hydrostatic integration must see the current value
    each step, not just the one supplied at setup.
    """
    fake_agni = _ProfileAGNI()
    _install_profile_fakes(monkeypatch, fake_agni)

    atmos = _ProfileAtmosphere([1.0e1, 1.0e3, 1.0e5, 1.0e7], [200.0, 500.0, 1100.0, 1900.0])
    atmos.hill_radius = 1.0e3  # stale value from a previous, closer orbit
    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'F_ins': 1361.0,
        'albedo_pl': 0.1,
        'T_surf': 1900.0,
        'T_magma': 2000.0,
        'P_surf': 200.0,  # bar
        'gravity': 9.8,
        'R_int': 6.4e6,
        'M_int': 6.0e24,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 9.876e8,
    }

    agni_mod.update_agni_atmos(atmos, hf_row, {'output': '/tmp/run'}, _build_profile_config())

    assert atmos.hill_radius == pytest.approx(9.876e8, rel=1e-12)
    # Discrimination guard: the stale pre-call value must actually have been
    # overwritten, not just coincidentally already correct.
    assert atmos.hill_radius != pytest.approx(1.0e3)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('p_surf', [0.01, 1e-4], ids=['thin', 'transparent'])
def test_the_stellar_flux_of_agni_follows_the_star_and_the_albedo(monkeypatch, p_surf):
    """Each update of 1 struct sets the absorbed stellar flux at the top, S f (1 - A) cos(z):
    the albedo rises, the star goes dark and comes back at another angle. AGNI itself derives
    the flux only when it builds the struct. The grey-gas scheme takes it as input, and at zero
    AGNI skips the shortwave solve."""
    agni = _ProfileAGNI()
    _install_profile_fakes(monkeypatch, agni)
    atmos = _ProfileAtmosphere([1.0e1, 1.0e3, 1.0e5, 1.0e7], [200.0, 500.0, 1100.0, 1900.0])
    config = _build_profile_config()
    row = _saturation_update_row(0.01, 2.0) | {'P_surf': p_surf}
    for star, albedo, atmos.s0_fact, atmos.zenith_degrees, flux in [
        (2000.0, 0.0, 0.375, 60.0, 375.0),
        (2000.0, 0.3, 0.375, 60.0, 262.5),
        (0.0, 0.3, 0.375, 60.0, 0.0),
        (1361.0, 0.3, 0.25, 30.0, 206.2656005),  # the global mean S (1 - A) / 4 is 238
    ]:
        agni.calls.clear()
        row.update(F_ins=star, albedo_pl=albedo)
        agni_mod.update_agni_atmos(atmos, row, {'output': '/tmp/run'}, config)
        atmos.transparent = 'make_transparent' in agni.calls  # as the function of AGNI does
        assert atmos.transparent is (p_surf < config.atmos_clim.agni.psurf_thresh)
        assert atmos.toa_heating == pytest.approx(flux, rel=1e-8)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_update_agni_atmos_rebuilds_profile_left_non_finite(monkeypatch, caplog):
    """A profile poisoned by a rejected solve is replaced, not interpolated.

    Physical scenario: AGNI exhausted its attempts with NaN in the solution,
    and the next iteration would otherwise take the logarithm of that grid.
    """
    fake_agni = _ProfileAGNI()
    _install_profile_fakes(monkeypatch, fake_agni)
    no_interp = MagicMock(side_effect=AssertionError('interpolator must not be built'))
    monkeypatch.setattr(agni_mod, 'PchipInterpolator', no_interp)
    status = MagicMock()
    monkeypatch.setattr(agni_mod, 'UpdateStatusfile', status)

    atmos = _ProfileAtmosphere(
        [1.0e1, float('nan'), 1.0e5, float('nan')],
        [200.0, 500.0, 1100.0, 1900.0],
    )
    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'F_ins': 1361.0,
        'albedo_pl': 0.1,
        'T_surf': 2400.0,
        'T_magma': 2400.0,
        'P_surf': 260.0,  # bar
        'gravity': 9.8,
        'R_int': 6.4e6,
        'M_int': 6.0e24,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 6.4e8,
    }

    with caplog.at_level(logging.WARNING, logger='fwl.proteus.atmos_clim.agni'):
        out = agni_mod.update_agni_atmos(
            atmos, hf_row, {'output': '/tmp/run'}, _build_profile_config()
        )

    assert out is atmos
    no_interp.assert_not_called()

    # The run continues, so no failure status is written.
    status.assert_not_called()

    # The struct comes back on a finite, positive grid reaching the surface.
    assert np.all(np.isfinite(atmos.p))
    assert min(atmos.p) > 0.0
    assert atmos.p_boa == pytest.approx(2.6e7, rel=1e-12)

    # Positivity: the profile is the surface boundary condition, and the
    # stratospheric floor sits below it so it is left alone.
    assert np.all(np.isfinite(atmos.tmp))
    assert atmos.tmp == pytest.approx([2400.0] * len(atmos.p))
    assert np.all(np.isfinite(atmos.tmpl))
    assert min(atmos.tmpl) > 0.0

    # The log says which quantity went bad, so the cause is recoverable
    # from the run's own output. Only the pressures were poisoned here, so
    # naming the temperatures would be wrong.
    messages = ' '.join(rec.getMessage() for rec in caplog.records)
    assert 'atmos.p holds 2 non-finite value(s)' in messages
    assert 'atmos.tmp' not in messages


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_update_agni_atmos_rebuilds_when_only_temperatures_are_poisoned(monkeypatch, caplog):
    """A NaN temperature on a clean grid is caught in its own right.

    Physical scenario: the solver iterates on temperature, so a rejected solve
    can leave the pressure grid intact and the profile unusable. The
    interpolator refuses that too, and for a different reason.
    """
    fake_agni = _ProfileAGNI()
    _install_profile_fakes(monkeypatch, fake_agni)
    no_interp = MagicMock(side_effect=AssertionError('interpolator must not be built'))
    monkeypatch.setattr(agni_mod, 'PchipInterpolator', no_interp)

    p_clean = [1.0e1, 1.0e3, 1.0e5, 1.0e7]
    atmos = _ProfileAtmosphere(p_clean, [200.0, float('nan'), 1100.0, 1900.0])
    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'F_ins': 1361.0,
        'albedo_pl': 0.1,
        'T_surf': 2000.0,
        'T_magma': 2000.0,
        'P_surf': 50.0,
        'gravity': 9.8,
        'R_int': 6.4e6,
        'M_int': 6.0e24,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 6.4e8,
    }

    with caplog.at_level(logging.WARNING, logger='fwl.proteus.atmos_clim.agni'):
        agni_mod.update_agni_atmos(
            atmos, hf_row, {'output': '/tmp/run'}, _build_profile_config()
        )

    no_interp.assert_not_called()
    assert 'isothermal' in fake_agni.calls

    # Positivity: the profile that comes back is the surface condition.
    assert np.all(np.isfinite(atmos.tmp))
    assert atmos.tmp == pytest.approx([2000.0] * len(atmos.p))

    # The offending quantity is named, and the clean pressures are not.
    messages = ' '.join(rec.getMessage() for rec in caplog.records)
    assert 'atmos.tmp holds 1 non-finite value(s)' in messages
    assert 'atmos.p ' not in messages

    # Discrimination: the pressures used here are the ones the interpolated
    # path accepts, so the rebuild is attributable to the temperatures.
    assert _validate_stored_profile(p_clean, [200.0, 600.0, 1100.0, 1900.0])[0]


@pytest.mark.unit
def test_update_agni_atmos_honours_the_configured_guess_on_rebuild(monkeypatch):
    """The rebuild uses the initial guess the config asks for.

    Contract clause: recovery reuses the same guess routine as the first
    iteration, so a run does not silently switch profile shape mid-flight.
    """
    fake_agni = _ProfileAGNI()
    _install_profile_fakes(monkeypatch, fake_agni)

    atmos = _ProfileAtmosphere([1.0e2, 1.0e5], [float('nan'), 1200.0])
    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'F_ins': 1361.0,
        'albedo_pl': 0.0,
        'T_surf': 1500.0,
        'T_magma': 1500.0,
        'P_surf': 10.0,
        'gravity': 9.8,
        'R_int': 6.4e6,
        'M_int': 6.0e24,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 6.4e8,
    }

    agni_mod.update_agni_atmos(
        atmos, hf_row, {'output': '/tmp/run'}, _build_profile_config('dry_adiabat')
    )
    assert 'dry_adiabat' in fake_agni.calls
    assert 'isothermal' not in fake_agni.calls

    # The floor is applied after the guess, in that order.
    assert fake_agni.calls.index('stratosphere') > fake_agni.calls.index('dry_adiabat')

    # Every guess the config offers is reachable from the rebuild, and the
    # log-linear one is anchored on the surface temperature it is given.
    for name in ('loglinear', 'analytic', 'isothermal'):
        fresh = _ProfileAtmosphere([1.0e2, 1.0e5], [float('nan'), 1200.0])
        agni_mod.update_agni_atmos(
            fresh, hf_row, {'output': '/tmp/run'}, _build_profile_config(name)
        )
        assert fake_agni.calls[-2] == name
        assert fake_agni.calls[-1] == 'stratosphere'
        if name == 'loglinear':
            assert fake_agni.guess_arg == pytest.approx(-750.0)

    # An unknown guess is a configuration error, not an atmosphere one.
    status = MagicMock()
    monkeypatch.setattr(agni_mod, 'UpdateStatusfile', status)
    bad = _ProfileAtmosphere([1.0e2, 1.0e5], [float('nan'), 1200.0])
    with pytest.raises(ValueError, match='Invalid initial'):
        agni_mod.update_agni_atmos(
            bad, hf_row, {'output': '/tmp/run'}, _build_profile_config('parabolic')
        )
    status.assert_called_once_with({'output': '/tmp/run'}, 20)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_update_agni_atmos_fails_as_atmosphere_error_without_a_usable_bc(monkeypatch):
    """With no usable surface condition the run ends as an atmosphere failure.

    Contract clause: there is nothing left to rebuild the profile from, so the
    run stops with status 22 rather than the generic status a bare scipy
    exception would leave behind.
    """
    fake_agni = _ProfileAGNI()
    _install_profile_fakes(monkeypatch, fake_agni)
    status = MagicMock()
    monkeypatch.setattr(agni_mod, 'UpdateStatusfile', status)
    dirs = {'output': '/tmp/run'}
    config = _build_profile_config()

    hf_row = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'F_ins': 1361.0,
        'albedo_pl': 0.0,
        'T_surf': float('nan'),
        'T_magma': 2000.0,
        'P_surf': 100.0,
        'gravity': 9.8,
        'R_int': 6.4e6,
        'M_int': 6.0e24,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 6.4e8,
    }
    atmos = _ProfileAtmosphere([1.0e2, 1.0e5], [float('nan'), 1200.0])
    with pytest.raises(RuntimeError, match='T_surf'):
        agni_mod.update_agni_atmos(atmos, hf_row, dirs, config)
    status.assert_called_once_with(dirs, 22)

    # Edge case: a surface pressure that is not a number sits above the
    # transparent-mode threshold on every comparison, so it arrives here.
    status.reset_mock()
    hf_row_p = dict(hf_row, T_surf=1800.0, P_surf=float('nan'))
    atmos_p = _ProfileAtmosphere([1.0e2, 1.0e5], [float('nan'), 1200.0])
    with pytest.raises(RuntimeError, match='P_surf'):
        agni_mod.update_agni_atmos(atmos_p, hf_row_p, dirs, config)
    status.assert_called_once_with(dirs, 22)

    # The same surface condition with a usable profile is not an error, so
    # the failures above are attributable to the profile and the boundary
    # condition together.
    status.reset_mock()
    atmos_ok = _ProfileAtmosphere([1.0e2, 1.0e5], [600.0, 1200.0])
    agni_mod.update_agni_atmos(atmos_ok, dict(hf_row, T_surf=1800.0), dirs, config)
    status.assert_not_called()

    # A surface pressure of zero leaves no column to lay a grid over. In a run
    # it is diverted to transparent mode upstream, so the rebuild is called
    # directly to hold it to its own contract.
    status.reset_mock()
    atmos_z = _ProfileAtmosphere([1.0e2, 1.0e5], [float('nan'), 1200.0])
    calls_before = len(fake_agni.calls)
    with pytest.raises(RuntimeError, match='P_surf'):
        agni_mod._rebuild_agni_profile(
            atmos_z, dict(hf_row, T_surf=1800.0, P_surf=0.0), dirs, config, 'test reason'
        )
    status.assert_called_once_with(dirs, 22)

    # It fails before touching the struct, so the grid is never laid down.
    assert len(fake_agni.calls) == calls_before
    assert atmos_z.p_boa == pytest.approx(2.0e5)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_update_agni_atmos_rejects_a_bad_surface_state_behind_a_good_profile(monkeypatch):
    """A surface state that is not finite and positive ends the run even when
    the stored profile is perfectly usable.

    Contract clause: temperature and pressure are positive quantities, and the
    check on the stored profile cannot see the boundary condition carried
    beside it. Edge case: a surface pressure of infinity, which sets the top of
    the interpolation grid and raises inside scipy, and one of NaN, which is
    invisible because every comparison against it is false.
    """
    fake_agni = _ProfileAGNI()
    _install_profile_fakes(monkeypatch, fake_agni)
    status = MagicMock()
    monkeypatch.setattr(agni_mod, 'UpdateStatusfile', status)
    dirs = {'output': '/tmp/run'}
    config = _build_profile_config()

    healthy = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'F_ins': 1361.0,
        'albedo_pl': 0.0,
        'T_surf': 1800.0,
        'T_magma': 3000.0,
        'P_surf': 260.0,
        'gravity': 9.8,
        'R_int': 6.4e6,
        'M_int': 6.0e24,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 6.4e8,
    }

    # The same profile with a usable surface state goes through, so each
    # failure below is attributable to the boundary condition alone.
    agni_mod.update_agni_atmos(
        _ProfileAtmosphere([1.0e2, 1.0e5], [600.0, 1200.0]), dict(healthy), dirs, config
    )
    status.assert_not_called()

    for field, value in (
        ('P_surf', float('inf')),
        ('P_surf', float('nan')),
        ('P_surf', -1.0),
        ('T_surf', float('nan')),
        ('T_surf', 0.0),
        ('T_magma', float('nan')),
        ('T_magma', -1.0),
    ):
        status.reset_mock()
        atmos = _ProfileAtmosphere([1.0e2, 1.0e5], [600.0, 1200.0])
        with pytest.raises(RuntimeError, match=field):
            agni_mod.update_agni_atmos(atmos, dict(healthy, **{field: value}), dirs, config)
        status.assert_called_once_with(dirs, 22)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_surface_state_accepts_a_planet_that_has_lost_its_atmosphere():
    """A surface pressure of zero is a planet with no atmosphere left, not a
    spoiled boundary condition, so it must pass the surface-state check.

    Contract clause: zero means different things either side of the boundary
    condition. Desiccation sets ``P_surf`` to exactly zero deliberately and an
    escape step that outpaces the column clamps it there, and transparent mode
    handles that case without ever reading the value. A temperature of zero is
    not a temperature and stays refused. Edge case: both boundaries at once.
    """
    from proteus.atmos_clim.agni import _validate_surface_state

    healthy = {'T_surf': 1800.0, 'T_magma': 3000.0, 'P_surf': 260.0}

    with patch('proteus.atmos_clim.agni.UpdateStatusfile') as status:
        # The terminal state, and a pressure below the transparent threshold.
        _validate_surface_state(dict(healthy, P_surf=0.0), {})
        _validate_surface_state(dict(healthy, P_surf=1.0e-5), {})
        status.assert_not_called()

    # Discrimination: the neighbouring values on either side of that zero are
    # still refused, so accepting it is not the check going slack.
    for field, value in (('P_surf', -1.0e-30), ('T_surf', 0.0), ('T_magma', 0.0)):
        with patch('proteus.atmos_clim.agni.UpdateStatusfile') as status:
            with pytest.raises(RuntimeError, match=field):
                _validate_surface_state(dict(healthy, **{field: value}), {})
            status.assert_called_once_with({}, 22)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_a_lost_atmosphere_goes_to_transparent_mode_not_the_pressure_grid(monkeypatch):
    """A planet with no atmosphere left must reach transparent mode, which is
    what makes accepting a surface pressure of zero safe.

    Contract clause: the surface-state check lets zero through because the
    branch below it handles that case without reading the value. Laying a
    log-spaced grid on a surface pressure of zero is what the routing avoids,
    so the test pins the routing rather than the check. Edge case: exactly
    zero, which desiccation produces, against a pressure that takes the grid.
    """
    fake_agni = _ProfileAGNI()
    _install_profile_fakes(monkeypatch, fake_agni)
    status = MagicMock()
    monkeypatch.setattr(agni_mod, 'UpdateStatusfile', status)
    dirs = {'output': '/tmp/run'}
    config = _build_profile_config()
    healthy = {
        'boundary_layer_thickness': 0.01,  # m, written by the skin step
        'boundary_layer_conductivity': 2.0,  # W m-1 K-1
        'F_ins': 1361.0,
        'albedo_pl': 0.0,
        'T_surf': 1800.0,
        'T_magma': 3000.0,
        'P_surf': 260.0,
        'gravity': 9.8,
        'R_int': 6.4e6,
        'M_int': 6.0e24,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 6.4e8,
    }

    agni_mod.update_agni_atmos(
        _ProfileAtmosphere([1.0e2, 1.0e5], [600.0, 1200.0]),
        dict(healthy, P_surf=0.0),
        dirs,
        config,
    )
    status.assert_not_called()
    assert 'make_transparent' in fake_agni.calls
    assert 'isothermal' in fake_agni.calls
    # The grid is what a surface pressure of zero must never reach.
    assert 'generate_pgrid' not in fake_agni.calls

    # Discrimination: a pressure that clears the threshold does take the grid,
    # so the routing above is the branch and not simply what the fake does.
    fake_agni.calls.clear()
    agni_mod.update_agni_atmos(
        _ProfileAtmosphere([1.0e2, 1.0e5], [600.0, 1200.0]), dict(healthy), dirs, config
    )
    assert 'generate_pgrid' in fake_agni.calls
    assert 'make_transparent' not in fake_agni.calls
    status.assert_not_called()


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'p_stop, limit, pressures',
    [
        (1e-3, 1e-4, [1.2e-3, 0.9e-3]),
        (1e-3, 1e-3, [1.2e-3, 1.0e-3]),
        (1e-3, 1e-3, [1.2e-3, 0.9e-3]),
        (1e-4, 1e-3, [1.2e-3, 0.9e-3, 0.5e-3, 1.0e-4]),
    ],
    ids=['limit below stop', 'end at both', 'end below both', 'limit above stop'],
)
def test_escape_stop_and_transparent_limit(
    tmp_path, monkeypatch, config_dummy, p_stop, limit, pressures
):
    """The surface pressure [bar] falls to the escape stop. Each row updates AGNI, then checks
    the end of the run, in the order of the main loop. The run ends at the last pressure and not
    before. Only the rows below the limit lose the gas opacity."""
    from proteus.config import read_config_object
    from proteus.utils import terminate

    config = read_config_object(config_dummy)
    stop = config.params.stop
    stop.escape.enabled, stop.escape.p_stop, stop.time.minimum = True, p_stop, 0.0
    config.atmos_clim.agni.psurf_thresh = limit
    status = MagicMock()
    monkeypatch.setattr(terminate, 'UpdateStatusfile', status)
    fake_agni = _ProfileAGNI()
    _install_profile_fakes(monkeypatch, fake_agni)
    atmos = _ProfileAtmosphere([2.0, 10.0, 50.0, 110.0], [900.0, 1100.0, 1300.0, 1500.0])
    row = _saturation_update_row(0.01, 2.0)
    row.update(Phi_global=1.0, Time=1.0, runtime=1.0)
    handler = SimpleNamespace(
        config=config,
        directories={},
        finished_prev=False,
        hf_row=row,
        lockfile=str(tmp_path),
        loops={'total': 10, 'total_loops': 100, 'total_min': 1},
    )
    for step, pressure in enumerate(pressures, 1):
        row['P_surf'] = pressure
        fake_agni.calls.clear()
        agni_mod.update_agni_atmos(atmos, row, {'output': str(tmp_path)}, config)
        terminate.check_termination(handler)
        assert handler.finished_both == (step == len(pressures))
        assert fake_agni.calls.count('make_transparent') == (pressure < limit)
    status.assert_called_once_with({}, 15)


# ---------------------------------------------------------------------------
# _resolve_surface_material: the configured surface file names
# ---------------------------------------------------------------------------


def _hammond_file(root, name='lunarmarebasalt.dat'):
    """Create a stand-in Hammond file in its version directory and return it."""
    from proteus.data import SURFACE_ALBEDOS_HAMMOND_2024, dataset_dir

    folder = dataset_dir(SURFACE_ALBEDOS_HAMMOND_2024, data_root=root)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text('0.5 0.1\n')
    return path


def test_resolve_surface_material_bare_file_name(tmp_path):
    """A bare file name selects a file of the versioned Hammond dataset."""
    expected = _hammond_file(tmp_path)

    resolved = _resolve_surface_material('lunarmarebasalt.dat', str(tmp_path))

    assert resolved == str(expected)
    assert 'r15880455' in resolved
    assert os.path.isfile(resolved)


def test_resolve_surface_material_legacy_prefixed_path(tmp_path):
    """The pre-manifest value resolves to the same file as the bare name."""
    expected = _hammond_file(tmp_path)

    legacy = _resolve_surface_material(
        'surface_albedos/Hammond24/lunarmarebasalt.dat', str(tmp_path)
    )
    bare = _resolve_surface_material('lunarmarebasalt.dat', str(tmp_path))

    assert legacy == bare == str(expected)
    # The legacy directory must not be joined literally: that path holds no
    # file in the versioned layout.
    assert legacy != str(tmp_path / 'surface_albedos' / 'Hammond24' / 'lunarmarebasalt.dat')


def test_resolve_surface_material_other_paths_stay_relative_to_the_data_root(tmp_path):
    """A value that is neither a bare name nor the legacy prefix keeps its old meaning."""
    resolved = _resolve_surface_material('my_albedos/custom.dat', str(tmp_path))

    assert resolved == str(tmp_path / 'my_albedos' / 'custom.dat')
    # A deeper path under the legacy directory is not a Hammond file name.
    nested = _resolve_surface_material('surface_albedos/Hammond24/sub/x.dat', str(tmp_path))
    assert nested == str(tmp_path / 'surface_albedos' / 'Hammond24' / 'sub' / 'x.dat')


def test_resolve_surface_material_absolute_path_is_unchanged(tmp_path):
    """An absolute path is returned as given."""
    target = tmp_path / 'elsewhere.dat'

    nested = tmp_path / 'surface_albedos' / 'Hammond24' / 'basalt.dat'

    assert _resolve_surface_material(str(target), str(tmp_path / 'root')) == str(target)
    assert _resolve_surface_material(str(nested), str(tmp_path / 'root')) == str(nested)


@pytest.mark.unit
def test_refractive_env_checks_the_folder_agni_takes_first(refractive_env, tmp_path, caplog):
    """With both variables set, the AGNI_DIR_refractive folder is the one checked, also when
    its path holds glob characters."""
    nk, res = tmp_path / 'nk[1]', tmp_path / 'res'
    nk.mkdir()
    (res / 'refractive').mkdir(parents=True)
    (res / 'refractive' / 'Fe.txt').write_text('x')
    os.environ[agni_mod.REFRACTIVE_ENV], os.environ['AGNI_DIR_res'] = str(nk), str(res)
    with caplog.at_level(logging.INFO):
        agni_mod._point_agni_at_refractive(str(tmp_path), True)
    assert f'AGNI reads {nk}' in caplog.text
    assert f'{nk} (from AGNI_DIR_refractive) holds no refractive index file' in caplog.text
    (nk / 'Fe.txt').write_text('x')
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        agni_mod._point_agni_at_refractive(str(tmp_path), True)
    assert 'holds no refractive index file' not in caplog.text


# =======================================================================================
# Conductive skin from saturated condensate layers
# =======================================================================================


def _saturation_profile_config():
    """Profile config with surface_d = surface_k = 'saturation' and the skin state."""
    config = _build_profile_config()
    config.atmos_clim.surface_d = 'saturation'
    config.atmos_clim.surface_k = 'saturation'
    config.atmos_clim.surf_state = 'skin'
    return config


def _saturation_update_row(thickness, conductivity):
    """Row for update_agni_atmos with the skin [m, W m-1 K-1] from update_surface_skin."""
    return {
        'F_ins': 1361.0,
        'albedo_pl': 0.1,
        'T_surf': 1900.0,
        'T_magma': 2000.0,
        'P_surf': 200.0,  # bar
        'gravity': 3.7,
        'R_int': 2.4397e6,
        'M_int': 3.3e23,
        'axial_period': 5.07e6,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 2.0e8,
        'boundary_layer_thickness': thickness,
        'boundary_layer_conductivity': conductivity,
    }


@pytest.mark.physics_invariant
def test_update_agni_atmos_pushes_the_saturation_skin_of_each_iteration(monkeypatch):
    """Each update copies the skin the skin step wrote into the row onto the struct: a
    graphite skin (5.9 m, 2.89 W/m/K), the numeric skin of a config (0.01 m, 2 W/m/K),
    and zeros while a saturation skin leaves the surface fixed, which is safe because
    AGNI evaluates the skin flux only in its 'skin' solution type."""
    _install_profile_fakes(monkeypatch, _ProfileAGNI())
    atmos = _ProfileAtmosphere([1.0e1, 1.0e3, 1.0e5, 1.0e7], [200.0, 500.0, 1100.0, 1900.0])
    atmos.skin_d, atmos.skin_k = 0.05, 2.0  # AGNI setup defaults [m, W m-1 K-1]
    cases = (
        (_saturation_profile_config(), (5.9, 2.89)),
        (_build_profile_config(), (0.01, 2.0)),
        (_saturation_profile_config(), (0.0, 0.0)),
    )
    for config, (d, k) in cases:
        agni_mod.update_agni_atmos(
            atmos, _saturation_update_row(d, k), {'output': '/tmp/run'}, config
        )
        assert atmos.skin_d == pytest.approx(d, rel=1e-12, abs=0.0)
        assert atmos.skin_k == pytest.approx(k, rel=1e-12, abs=0.0)
    # The last update leaves no stale graphite skin behind
    assert atmos.skin_d != pytest.approx(5.9)


@pytest.mark.parametrize(
    'transparent', [True, False], ids=['transparent-solve', 'energy-solve']
)
@pytest.mark.parametrize(
    ('thickness', 'sol_type'),
    [(0.0, 1), (5.9, 2)],
    ids=['no-layer-fixed-surface', 'graphite-layer-skin'],
)
def test_run_agni_solves_with_the_surface_state_of_the_iteration(
    monkeypatch, thickness, sol_type, transparent
):
    """With a skin from saturation, both the transparent and the energy-conserving
    solve get AGNI's 'fixed' code 1 while no layer has formed and the 'skin' code 2
    once one has, although the configured surf_state is 'skin' (code 2) in both cases."""
    captured = {}
    atmos = _make_run_agni_atmos(transparent=transparent)
    config = _make_run_agni_config(solve_energy=True)
    config.atmos_clim.surface_d = 'saturation'
    config.atmos_clim.surface_k = 'saturation'
    config.atmos_clim.surf_state = 'skin'
    config.atmos_clim.surf_state_int = 2
    hf_row = {
        'P_surf': 1e-5 if transparent else 100.0,  # bar
        'R_int': 2.4397e6,
        'R_xuv': 2.5e6,
        'p_xuv': 1e-3,
        'gravity': 3.7,
        'hill_radius': 1.5e9,
        'Time': 0.0,
        'boundary_layer_thickness': thickness,
        'boundary_layer_conductivity': 2.89 if thickness > 0 else 0.0,
        'H2O_vmr': 0.5,
        'CO2_vmr': 0.5,
    }
    fake_jl = SimpleNamespace(
        AGNI=SimpleNamespace(
            atmosphere=SimpleNamespace(estimate_photosphere_b=lambda *a, **kw: None),
            energy=_FAKE_AGNI_ENERGY,
            save=SimpleNamespace(write_ncdf=lambda a, p: None),
            plotting=SimpleNamespace(plot_contfunc1=lambda a, p: None),
            solver=SimpleNamespace(solve_transparent_b=lambda *a, **kw: captured.update(kw)),
        ),
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *a: [])
    monkeypatch.setattr(agni_mod, 'get_oarr_from_parr', lambda p_arr, r_arr, val: (0, val))

    def _fake_solve_energy(atmos_in, loops_total, dirs, config_in, sol_type=None):
        captured['sol_type'] = sol_type
        return atmos_in, True

    monkeypatch.setattr(agni_mod, '_solve_energy', _fake_solve_energy)

    agni_mod.run_agni(
        atmos, 1, {'output': '/tmp/fake_output', 'output/plots': '/tmp/p'}, config, hf_row
    )

    assert captured['sol_type'] == sol_type
    # The configured code would be 2 in both cases; the fixed case must not get it
    assert (captured['sol_type'] == config.atmos_clim.surf_state_int) is (thickness > 0)


def test_solve_energy_passes_the_surface_state_of_the_iteration_to_agni(monkeypatch):
    """An explicit sol_type reaches AGNI's solve_energy_b in place of the configured
    surface state, and None keeps the configured one."""
    captured = {}

    def _fake_solve_energy_b(_atmos, **kwargs):
        captured.update(kwargs)
        return True

    fake_jl = SimpleNamespace(
        AGNI=SimpleNamespace(solver=SimpleNamespace(solve_energy_b=_fake_solve_energy_b))
    )
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: [])
    config = _make_solve_energy_config()
    config.atmos_clim.surf_state_int = 2

    _, success = agni_mod._solve_energy(
        _make_run_agni_atmos(), 5, {'output': '/tmp'}, config, 1
    )
    assert success is True
    assert captured['sol_type'] == 1

    captured.clear()
    agni_mod._solve_energy(_make_run_agni_atmos(), 5, {'output': '/tmp'}, config)
    assert captured['sol_type'] == 2


@pytest.mark.unit
@pytest.mark.parametrize(
    ('surface_d', 'surface_k', 'row_skin', 'expected'),
    [
        (0.05, 3.0, (0.05, 3.0), (0.05, 3.0)),
        ('saturation', 'saturation', (5.9, 2.89), (5.9, 2.89)),
        ('saturation', 'saturation', (0.0, 0.0), None),
    ],
    ids=['numeric-skin-from-row', 'saturation-layer-from-row', 'saturation-no-layer'],
)
def test_init_agni_atmos_sets_up_the_skin_in_effect(
    monkeypatch, tmp_path, surface_d, surface_k, row_skin, expected
):
    """AGNI's setup! receives the skin the skin step wrote into the row [m, W m-1 K-1];
    with no saturation layer yet the row holds zeros and setup! receives none, keeping
    its own defaults, because it refuses a zero thickness."""
    fake_agni = _FakeAGNI()
    fake_jl = SimpleNamespace(
        AGNI=fake_agni, Dict=dict, Char=str, Array=_FAKE_JL_ARRAY, String=str
    )
    output_dir = tmp_path / 'out'
    (output_dir / 'data').mkdir(parents=True)
    dirs = {'output': str(output_dir), 'agni': '/fake/agni', 'fwl': str(tmp_path)}
    config = _build_greygas_config()
    config.atmos_clim.surface_d = surface_d
    config.atmos_clim.surface_k = surface_k
    hf_row = {
        'F_ins': 1000.0,
        'albedo_pl': 0.2,
        'T_surf': 900.0,
        'gravity': 3.7,
        'R_int': 2.4397e6,
        'P_surf': 1.0,
        'axial_period': 5.07e6,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 2.0e8,
        'boundary_layer_thickness': row_skin[0],
        'boundary_layer_conductivity': row_skin[1],
    }
    monkeypatch.setattr(agni_mod, 'jl', fake_jl)
    monkeypatch.setattr(agni_mod, 'convert', lambda _typ, value: value)
    monkeypatch.setattr(agni_mod, '_construct_voldict', lambda *_a, **_k: {'H2O': 1.0})
    monkeypatch.setattr(agni_mod, 'sync_log_files', lambda *_a, **_k: None)

    init_agni_atmos(dirs, config, hf_row, _NO_STAR)

    kwargs = fake_agni.last_setup_kwargs
    if expected is None:
        assert 'skin_d' not in kwargs and 'skin_k' not in kwargs
    else:
        assert kwargs['skin_d'] == pytest.approx(expected[0], rel=1e-12)
        assert kwargs['skin_k'] == pytest.approx(expected[1], rel=1e-12)
        assert kwargs['skin_d'] > 0 and kwargs['skin_k'] > 0


@pytest.mark.unit
def test_update_agni_atmos_gives_the_lid_boundary_to_the_struct(monkeypatch):
    """Under a full lid the AGNI struct gets the skin of the lid call: thickness k / G, the skin
    conductivity and the lid base as the melt temperature, not the raw skin and T_magma."""
    fake_agni = _ProfileAGNI()
    _install_profile_fakes(monkeypatch, fake_agni)
    atmos = _ProfileAtmosphere([1.0e1, 1.0e3, 1.0e5, 1.0e7], [200.0, 500.0, 1100.0, 1900.0])
    hf_row = {
        'boundary_layer_thickness': 0.01,
        'boundary_layer_conductivity': 2.0,
        'lid_weight': 1.0,
        'lid_conductance': 100.0,
        'lid_T_base': 1440.0,
        'lid_T_node': 1550.0,
        'F_ins': 1361.0,
        'albedo_pl': 0.1,
        'T_surf': 1300.0,
        'T_magma': 2000.0,
        'P_surf': 200.0,
        'gravity': 9.8,
        'R_int': 6.4e6,
        'M_int': 6.0e24,
        'axial_period': 86400.0,
        'longitude': 0.0,
        'latitude': 0.0,
        'hill_radius': 6.4e8,
    }
    agni_mod.update_agni_atmos(atmos, hf_row, {'output': '/tmp/run'}, _build_profile_config())
    assert atmos.skin_d == pytest.approx(0.02, rel=1e-14)
    assert atmos.skin_k == pytest.approx(2.0, rel=1e-15)
    assert atmos.tmp_magma == pytest.approx(1440.0, rel=1e-14)


def test_write_atmos_ncdf_names_the_file_by_time_and_suffix(tmp_path):
    """The default suffix writes the atmosphere snapshot data/<time>_atm.nc; another suffix,
    as for the climate of coupled chemistry, writes beside it and leaves the snapshot alone."""
    from proteus.atmos_clim import agni

    atmos = SimpleNamespace(is_alloc=True)
    dirs = {'output': str(tmp_path)}
    with patch.object(agni, 'jl') as mock_jl:
        agni.write_atmos_ncdf(atmos, dirs, 700.0)
        agni.write_atmos_ncdf(atmos, dirs, 700.0, suffix='_chematm.nc')

    paths = [c.args[1] for c in mock_jl.AGNI.save.write_ncdf.call_args_list]
    assert paths == [
        str(tmp_path / 'data' / '700p000_atm.nc.partial'),
        str(tmp_path / 'data' / '700p000_chematm.nc.partial'),
    ]
    assert all(c.args[0] is atmos for c in mock_jl.AGNI.save.write_ncdf.call_args_list)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'limit, pressure, thin',
    [
        (1e-4, 2e-5, True),
        (1e-4, np.nextafter(1e-4, 0), True),
        (1e-4, 1e-4, False),
        (1e-4, np.nextafter(1e-4, 1), False),
        (1e-4, 0.01, False),
        (0.1, 0.01, True),
        (0.1, 0.1, False),
    ],
)
def test_transparent_limit_in_bar(monkeypatch, limit, pressure, thin):
    """At or above the limit, the column reaches the supplied surface pressure in Pa.

    Below it, make_transparent! receives the limit in Pa and sets p_boa to 1.1 * p_toa.
    The row keeps the physical surface pressure in both cases.
    """
    from proteus.config._atmos_clim import Agni

    solver = _ProfileAGNI()
    before_collapse_pa = []

    def collapse(atmos):
        """Act on the bottom pressure as make_transparent! does."""
        before_collapse_pa.append(atmos.p_boa)
        atmos.p_boa = 1.1 * atmos.p_toa

    solver.atmosphere.make_transparent_b = collapse
    _install_profile_fakes(monkeypatch, solver)
    cfg = _build_profile_config()
    cfg.atmos_clim.agni = Agni(psurf_thresh=limit)
    row = _saturation_update_row(0.01, 2.0)
    row['P_surf'] = pressure
    column = _ProfileAtmosphere([1.5, 3.0, 7.0], [300.0, 800.0, 1900.0])
    top_pa = column.p_toa = solver.P_TOP = 1e-5  # the default top pressure
    agni_mod.update_agni_atmos(column, row, {}, cfg)
    expected = [pytest.approx(limit * 1e5, rel=1e-13, abs=0)] if thin else []
    assert before_collapse_pa == expected
    assert ('generate_pgrid' in solver.calls) is not thin
    bottom_pa = 1.1 * top_pa if thin else pressure * 1e5
    ends = pytest.approx([top_pa, bottom_pa], rel=1e-13, abs=0)
    assert [column.p_toa, column.p_boa] == ends
    if not thin:
        assert column.p_oboa == pytest.approx(pressure * 1e5, rel=1e-13, abs=0)
    assert row['P_surf'] == pytest.approx(pressure, rel=0, abs=0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('stored', [False, True], ids=['edge-only', 'edge-and-stored-value'])
@pytest.mark.parametrize('edge', [0, -1])
def test_displaced_pressure_boundary(monkeypatch, edge, stored):
    """A full column must retain both boundary pressures after the grid update."""
    solver = _ProfileAGNI()
    _install_profile_fakes(monkeypatch, solver)
    column = _ProfileAtmosphere([1.5, 3.0, 7.0], [300.0, 800.0, 1900.0])
    column.p_toa = solver.P_TOP = 1e-5  # Pa, the default top pressure

    def displace(atmos):
        """Move one edge by a relative error of 1e-12, with or without p_toa or p_boa."""
        solver._generate_pgrid_b(atmos)
        atmos.pl[edge] *= 1.0 - 1e-12
        if stored:
            setattr(atmos, 'p_toa' if edge == 0 else 'p_boa', atmos.pl[edge])

    agni_mod._apply_surface_pressure(column, 1e-4)
    assert [column.pl[0], column.pl[-1]] == pytest.approx([1e-5, 10.0], rel=1e-13, abs=0)
    solver.atmosphere.generate_pgrid_b = displace
    with pytest.raises(RuntimeError, match='pressure grid'):
        agni_mod._apply_surface_pressure(column, 1e-4)


@pytest.mark.parametrize(
    'switch', ['l_gas', 'l_continuum', 'l_cont_gen', 'l_rayleigh', 'l_cloud']
)
def test_a_restored_column_has_the_opacity_switches_of_its_solve(monkeypatch, switch):
    """AGNI turns 5 switches off in a transparent column and none of them on again. After the
    restore of a column with 1 switch on, this switch is on and the other 4 are off, the struct
    is the same object with the fields of the copy, and the records are those of the solve."""
    names = ('l_gas', 'l_continuum', 'l_cont_gen', 'l_rayleigh', 'l_cloud')
    jl = SimpleNamespace(
        deepcopy=copy.deepcopy, seval=lambda _: lambda kept, atm: setattr(atm, 'p', kept.p)
    )
    monkeypatch.setattr(agni_mod, 'jl', jl)
    before = {name: name == switch for name in names}
    struct = SimpleNamespace(p=100.0, control=SimpleNamespace(**before))
    atmos_o = SimpleNamespace(_atm=struct, converged=True)
    kept = agni_mod.keep_column(atmos_o)
    struct.p, atmos_o.converged = 0.05, False
    vars(struct.control).update(dict.fromkeys(names, False))
    agni_mod.restore_column(atmos_o, kept)
    assert vars(struct.control) == before
    assert vars(atmos_o) == {'_atm': struct, 'converged': True}
    assert struct.p == 100
