"""
Unit tests for the CHILI postprocessing helper script.

These tests cover the scalar postprocessing path in
``tools/chili_postproc.py`` without invoking heavy atmosphere/profile
readers or plotting. Running them requires a PROTEUS environment on the
path, because ``chili_postproc.py`` imports ``proteus``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _load_chili_postproc_module():
    """Load the co-located ``chili_postproc.py`` as a module for direct tests."""
    script_path = Path(__file__).resolve().parents[2] / 'tools' / 'chili_postproc.py'
    spec = importlib.util.spec_from_file_location('chili_postproc_under_test', script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _make_runtime_helpfile(path: Path, gas_list: list[str]):
    """Create a minimal runtime helpfile with physically valid positive values."""
    data = {
        'Time': [1.0],
        'T_surf': [300.0],
        'T_pot': [1500.0],
        'F_int': [100.0],
        'F_olr': [220.0],
        'F_ins': [340.0],
        'F_sct': [5.0],
        'Phi_global_vol': [0.2],
        'O2_bar': [1.0e-3],
        'C_kg_solid': [1.0e17],
        'C_kg_liquid': [2.0e17],
        'C_kg_atm': [3.0e17],
        'H_kg_solid': [4.0e17],
        'H_kg_liquid': [5.0e17],
        'H_kg_atm': [6.0e17],
        'O_kg_atm': [7.0e17],
        'P_surf': [1.0],
        'atm_kg_per_mol': [2.8e-2],
        'R_obs': [6.5e6],
        'R_int': [6.3e6],
        'RF_depth': [0.01],
        'Phi_global': [0.15],
    }
    for gas in gas_list:
        data[f'{gas}_bar'] = [1.0e-6]

    df = pd.DataFrame(data)
    df.to_csv(path, sep=' ', index=False)


@pytest.mark.unit
def test_postproc_once_raises_when_helpfile_missing(tmp_path):
    """Raises ``FileNotFoundError`` when runtime helpfile is absent."""
    chili_postproc = _load_chili_postproc_module()

    simdir = tmp_path / 'case_no_helpfile'
    simdir.mkdir()

    with pytest.raises(FileNotFoundError, match='runtime_helpfile.csv'):
        chili_postproc.postproc_once(str(simdir), plot=False)
    # Discrimination: confirm the helpfile genuinely is absent at the time
    # of the raise so the FileNotFoundError above can only have come from
    # the missing-helpfile guard, not from some other I/O on a different
    # path.
    assert not (simdir / 'runtime_helpfile.csv').exists()
    # The guard runs before any output is touched: a failed call must
    # leave no chili/ folder behind.
    assert not (simdir / 'chili').exists()


@pytest.mark.unit
def test_postproc_once_keeps_old_output_when_the_helpfile_has_no_rows(tmp_path):
    """A header-only helpfile is refused before the previous chili/ folder is removed."""
    from proteus.utils.coupler import HelpfileFormatError

    chili_postproc = _load_chili_postproc_module()
    simdir = tmp_path / 'case_header_only'
    (simdir / 'chili').mkdir(parents=True)
    (simdir / 'chili' / 'previous.csv').write_text('kept\n')
    (simdir / 'runtime_helpfile.csv').write_text('Time\tT_surf\n', encoding='utf-8')
    (simdir / 'init_coupler.toml').write_text('[params]\n')

    with pytest.raises(HelpfileFormatError, match='0 data rows'):
        chili_postproc.postproc_once(str(simdir), plot=False)

    assert (simdir / 'chili' / 'previous.csv').read_text() == 'kept\n'


@pytest.mark.unit
def test_postproc_once_writes_protocol_scalars(tmp_path, monkeypatch):
    """The scalar path writes the CHILI-MIP evolution CSV from a helpfile.

    Heavy pieces (the Proteus handler, config read, profile sampling,
    plotting) are stubbed; the contract under test is the column
    mapping from the runtime helpfile to the protocol schema, including
    the derived absorbed-flux and solid-radius columns.
    """
    import types

    import numpy as np

    chili_postproc = _load_chili_postproc_module()

    simdir = tmp_path / 'chili_earth'
    (simdir / 'data').mkdir(parents=True)
    _make_runtime_helpfile(simdir / 'runtime_helpfile.csv', chili_postproc.vol_list)
    (simdir / 'init_coupler.toml').write_text('unused')

    fake_config = types.SimpleNamespace(
        orbit=types.SimpleNamespace(s0_factor=0.375, zenith_angle=48.19),
        atmos_clim=types.SimpleNamespace(albedo_pl=0.1, surface_d=0.01),
    )
    handler = types.SimpleNamespace(
        extract_archives=lambda: None,
        create_archives=lambda: None,
    )
    monkeypatch.setattr(chili_postproc, 'read_config_object', lambda path: fake_config)
    monkeypatch.setattr(chili_postproc, 'Proteus', lambda config_path: handler)

    chili_postproc.postproc_once(str(simdir), plot=False)

    csvs = list((simdir / 'chili').glob('evolution-proteus-earth-data.csv'))
    assert len(csvs) == 1
    out = pd.read_csv(csvs[0])
    # Column mapping: helpfile values land under the protocol names.
    assert out['T_surf(K)'].iloc[0] == pytest.approx(300.0, rel=1e-12)
    assert out['p_surf(bar)'].iloc[0] == pytest.approx(1.0, rel=1e-12)
    # Derived absorbed flux: F_ins * s0_factor * cos(zenith_angle) * (1 - albedo) - F_sct = 71.5.
    # A dropped cosine gives 109.75, a dropped albedo 80.0, a dropped s0_factor 199.0.
    assert out['flux_ASR(W/m2)'].iloc[0] == pytest.approx(
        340.0 * 0.375 * np.cos(np.radians(48.19)) * 0.9 - 5.0, rel=1e-9
    )
    # Derived solid radius: R_int * (1 - RF_depth) = 6.3e6 * 0.99.
    assert out['R_solid(m)'].iloc[0] == pytest.approx(6.237e6, rel=1e-9)
    # Missing interior snapshots produce a NaN viscosity, not a crash.
    assert np.isnan(out['viscosity(Pa.s)'].iloc[0])


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('s0_factor', 'zenith_angle', 'albedo', 'scattered', 'expected'),
    [
        (0.375, 48.19, 0.0, 0.0, 340.25),
        (0.375, 48.19, 0.3, 0.0, 238.175),
        (0.375, 48.19, 0.0, 68.05, 272.2),
        (0.5, 60.0, 0.3, 0.0, 238.175),
        (1.0, 60.0, 0.2, 50.0, 494.4),
        (1.0, 60.0, 1.0, 0.0, 0.0),
    ],
    ids=[
        'sphere-mean',
        'sphere-mean-albedo',
        'sphere-mean-bare-rock',
        'quarter-at-sixty-degrees-albedo',
        'sixty-degrees-albedo-and-scattering',
        'all-reflected',
    ],
)
def test_postproc_once_writes_the_absorbed_flux_of_the_known_geometries(
    tmp_path, monkeypatch, s0_factor, zenith_angle, albedo, scattered, expected
):
    """For the solar constant of the Earth, 1361 W m-2, the CHILI column holds the flux that the
    planet absorbs: a quarter of it, 340 W m-2, for the mean over the planet, less the light
    that the albedo and the atmosphere module (``F_sct``) reflect."""
    import types

    chili_postproc = _load_chili_postproc_module()
    simdir = tmp_path / 'chili_earth'
    (simdir / 'data').mkdir(parents=True)
    helpfile = simdir / 'runtime_helpfile.csv'
    _make_runtime_helpfile(helpfile, chili_postproc.vol_list)
    df = pd.read_csv(helpfile, sep=' ')
    df['F_ins'] = [1361.0]  # W m-2
    df['F_sct'] = [scattered]
    df.to_csv(helpfile, sep=' ', index=False)
    (simdir / 'init_coupler.toml').write_text('unused')
    fake_config = types.SimpleNamespace(
        orbit=types.SimpleNamespace(s0_factor=s0_factor, zenith_angle=zenith_angle),
        atmos_clim=types.SimpleNamespace(albedo_pl=albedo, surface_d=0.01),
    )
    handler = types.SimpleNamespace(extract_archives=lambda: None, create_archives=lambda: None)
    monkeypatch.setattr(chili_postproc, 'read_config_object', lambda path: fake_config)
    monkeypatch.setattr(chili_postproc, 'Proteus', lambda config_path: handler)

    chili_postproc.postproc_once(str(simdir), plot=False)

    absorbed = pd.read_csv(simdir / 'chili' / 'evolution-proteus-earth-data.csv')[
        'flux_ASR(W/m2)'
    ]
    # 48.19 deg is rounded: 4 * 0.375 * cos(48.19 deg) = 0.999994
    assert absorbed.iloc[0] == pytest.approx(expected, rel=1e-5, abs=1e-9)
    assert 0.0 <= absorbed.iloc[0] <= 1361.0


@pytest.mark.unit
@pytest.mark.parametrize(
    ('surface_d', 'expected'),
    [(0.01, 0.01), ('saturation', 5.9)],
    ids=['numeric-skin-from-config', 'saturation-skin-from-helpfile'],
)
def test_postproc_once_reports_the_skin_thickness_in_effect(
    tmp_path, monkeypatch, surface_d, expected
):
    """A skin from saturation is read from the helpfile `boundary_layer_thickness`
    column (5.9 m); a numeric skin is the config value, whatever that column holds."""
    import types

    chili_postproc = _load_chili_postproc_module()
    simdir = tmp_path / 'chili_earth'
    (simdir / 'data').mkdir(parents=True)
    helpfile = simdir / 'runtime_helpfile.csv'
    _make_runtime_helpfile(helpfile, chili_postproc.vol_list)
    df = pd.read_csv(helpfile, sep=' ')
    df['boundary_layer_thickness'] = [5.9]  # m
    df.to_csv(helpfile, sep=' ', index=False)
    (simdir / 'init_coupler.toml').write_text('unused')
    fake_config = types.SimpleNamespace(
        orbit=types.SimpleNamespace(s0_factor=0.375, zenith_angle=48.19),
        atmos_clim=types.SimpleNamespace(albedo_pl=0.1, surface_d=surface_d),
    )
    handler = types.SimpleNamespace(extract_archives=lambda: None, create_archives=lambda: None)
    monkeypatch.setattr(chili_postproc, 'read_config_object', lambda path: fake_config)
    monkeypatch.setattr(chili_postproc, 'Proteus', lambda config_path: handler)

    chili_postproc.postproc_once(str(simdir), plot=False)

    out = pd.read_csv(simdir / 'chili' / 'evolution-proteus-earth-data.csv')
    assert out['thick_surf_bl(m)'].iloc[0] == pytest.approx(expected, rel=1e-12)
    assert out['thick_surf_bl(m)'].dtype.kind == 'f'
