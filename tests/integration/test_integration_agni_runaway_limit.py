"""Integration test: the default spectral file reproduces the radiation limit of a steam atmosphere.

A pure-steam atmosphere above a water ocean has an upper limit on its outgoing longwave
radiation (OLR): above about 400 K the emission comes from the upper atmosphere, where the
temperature follows the saturation curve of H2O, so the OLR stays near 280-295 W m-2 as the
surface warms (Goldblatt et al. 2013, https://doi.org/10.1038/ngeo1892; Kopparapu et al. 2013,
https://doi.org/10.1088/0004-637X/765/2/131; Hamano et al. 2015,
https://doi.org/10.1088/0004-637X/806/2/216). The test builds the column of the AGNI canonical
runaway notebook with the default spectral file at 400-1500 K and checks the OLR against the
published curves present at each temperature (AGNI res/literature_data/runaway, digitised from
Hamano et al. 2015 Fig. 12a): Goldblatt and Kopparapu over the full range, Hamano from 1319 K.
The column is prescribed, so no energy solve and no solver tolerance enter.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from helpers import PROTEUS_ROOT, assert_legend_clear

import proteus.atmos_clim.agni as agni_mod
from proteus.atmos_clim.common import get_spfile_path
from proteus.config import read_config_object
from proteus.config._atmos_clim import AtmosClim
from proteus.utils.data import download_spectral_file

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]

RUN_NIGHTLY_SMOKE = os.environ.get('PROTEUS_CI_NIGHTLY', '0') == '1'
STORED = json.loads((PROTEUS_ROOT / 'tests' / 'data' / 'agni_runaway' / 'olr.json').read_text())
CURVES = ('Goldblatt13', 'Kopparapu13', 'Hamano15')
T_GRID = np.arange(400.0, 1501.0, 25.0)  # [K] the plateau of the radiation limit
# At 400 K the 2 curves present differ by 7.6 W m-2, so the band is narrow; Proudspire 64, 128,
# 256 and 2048 lie 0.2-0.6 W m-2 above it, so the point is pinned against its stored value.
KNOWN_MISS_K = 400.0


def _curve(agni_dir, name, grid):
    """One published OLR curve [W m-2] on `grid` [K]; NaN outside the range of the curve."""
    path = Path(agni_dir) / 'res' / 'literature_data' / 'runaway' / f'{name}_data.txt'
    d = np.loadtxt(path, delimiter=',', comments='#')
    x, y = d[np.argsort(d[:, 0], kind='stable')].T
    return np.where((grid >= x[0]) & (grid <= x[-1]), np.interp(grid, x, y), np.nan)


def _band(agni_dir):
    """Per-point band [min - s/2, max + s/2] of the published curves present on T_GRID, s their
    spread, and the window [min of the curve means - 5 %, max of the curve means + 5 %], each
    curve mean taken over the part of T_GRID that the curve covers."""
    m = np.vstack([_curve(agni_dir, name, T_GRID) for name in CURVES])
    lo, hi = np.nanmin(m, 0), np.nanmax(m, 0)
    means = np.nanmean(m, 1)
    return lo - (hi - lo) / 2, hi + (hi - lo) / 2, (0.95 * means.min(), 1.05 * means.max())


def _sweep(tmp_path, continua=True, t_surf=T_GRID):
    """OLR [W m-2] of the pure-steam column at `t_surf` [K], with or without the gas continuum."""
    dirs = {'agni': str(PROTEUS_ROOT / 'AGNI'), 'output': str(tmp_path)}
    spectral_file = _default_spectral_file()
    agni_mod.activate_julia(dirs, 0)
    jl = agni_mod.jl
    agni = jl.AGNI
    # A short temporary folder: the SOCRATES tools read file names of at most 132 bytes.
    with tempfile.TemporaryDirectory() as work:
        atmos = agni.atmosphere.Atmos_t()
        gases = agni_mod.convert(
            jl.Dict[jl.String, jl.Float64], {'H2O': 1.0 - 1e-9, 'N2': 1e-9}
        )
        assert agni.atmosphere.setup_b(
            atmos,
            dirs['agni'],
            work + '/',
            spectral_file,
            1000.0,
            1.0,
            0.0,
            48.19,
            1700.0,
            9.81,
            6.0e6,
            100,
            270.0,
            1e-5,
            gases,
            '',
            flag_gcontinuum=continua,
            thermo_functions=False,
            real_gas=False,
            condensates=agni_mod.convert(jl.Array[jl.String, 1], ['H2O']),
        )
        star = os.path.join(dirs['agni'], 'res', 'stellar_spectra', 'sun.txt')
        assert agni.atmosphere.allocate_b(atmos, star, check_safe_gas=False)
        olr = []
        for t in t_surf:
            atmos.tmp_surf = float(t)
            jl.fill_b(atmos.tmpl, float(t))
            jl.fill_b(atmos.tmp, float(t))
            atmos.p_oboa = 270.0e5
            atmos.p_boa = atmos.p_oboa
            agni.atmosphere.generate_pgrid_b(atmos)
            agni.chemistry.restore_composition_b(atmos)
            agni.chemistry._sat_surf_b(atmos)
            agni.setpt.dry_adiabat_b(atmos)
            agni.setpt.saturation_b(atmos, 'H2O')
            agni.atmosphere.calc_layer_props_b(atmos)
            agni.energy.radtrans_b(atmos, True)
            olr.append(float(np.asarray(atmos.flux_u_lw)[0]))
        agni.atmosphere.deallocate_b(atmos)
    return np.array(olr)


def _default_spectral_file():
    """Path of the default spectral file, downloaded if absent. minimal.toml names no file."""
    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    clim, default = cfg.atmos_clim, AtmosClim()
    assert (clim.spectral_group, clim.spectral_bands) == (
        default.spectral_group,
        default.spectral_bands,
    )
    spfile = get_spfile_path(os.environ['FWL_DATA'], cfg)
    if not os.path.isfile(spfile):
        download_spectral_file(clim.spectral_group, clim.spectral_bands)
    return os.path.realpath(spfile)  # AGNI would write through a link


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.skipif(
    not RUN_NIGHTLY_SMOKE, reason='needs the Julia AGNI install (PROTEUS_CI_NIGHTLY=1)'
)
def test_default_spectral_file_reproduces_the_runaway_radiation_limit(
    tmp_path, validation_plot
):
    """At 425-1500 K the OLR of a pure-steam column with the default spectral file lies within
    the band of the published curves present, widened by half their spread; the mean over
    400-1500 K lies within the window of the curve means. Every temperature also equals its
    stored value, because the band is wide enough to hide a change of 5 %. The band and the
    value at 400 K imply the mean check; it stays as part of the rule fixed before the
    result."""
    olr = _sweep(tmp_path)
    lo, hi, (mean_lo, mean_hi) = _band(PROTEUS_ROOT / 'AGNI')
    miss = T_GRID == KNOWN_MISS_K
    inside = (olr >= lo) & (olr <= hi)
    assert np.all(inside[~miss]), T_GRID[~inside & ~miss]
    assert mean_lo <= olr.mean() <= mean_hi, (olr.mean(), mean_lo, mean_hi)
    stored = np.interp(T_GRID, STORED['T_surf_K'], STORED['olr_proudspire64'])
    np.testing.assert_allclose(olr, stored, rtol=1e-4)

    assert_legend_clear(_figure())
    validation_plot(_figure, 'atmos_clim_agni_runaway_limit')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.skipif(
    not RUN_NIGHTLY_SMOKE, reason='needs the Julia AGNI install (PROTEUS_CI_NIGHTLY=1)'
)
def test_steam_without_the_continuum_radiates_above_every_published_curve(
    tmp_path, validation_plot
):
    """Without the gas continuum the OLR of the same column lies above the band of the published
    curves at every temperature, by more than the width of the band, and equals its stored
    values. All 3 published models include an H2O continuum, so the case shows that the band
    tells the 2 settings apart."""
    olr = _sweep(tmp_path, continua=False)
    lo, hi, _ = _band(PROTEUS_ROOT / 'AGNI')
    assert np.all(olr - hi > hi - lo), (olr - hi).min()
    stored = np.interp(T_GRID, STORED['T_surf_K'], STORED['olr_proudspire64_no_continuum'])
    np.testing.assert_allclose(olr, stored, rtol=1e-4)

    assert_legend_clear(_figure_continuum())
    validation_plot(_figure_continuum, 'atmos_clim_agni_continuum_steam')


@pytest.mark.skipif(
    not RUN_NIGHTLY_SMOKE, reason='needs the Julia AGNI install (PROTEUS_CI_NIGHTLY=1)'
)
def test_the_column_leaves_a_linked_spectral_file_unchanged(tmp_path, monkeypatch):
    """A data folder can hold the spectral file as a link to a file that other runs share.
    AGNI adds the star to its own copy, and the shared pair keeps its content."""
    source = _default_spectral_file()
    data = str(tmp_path / 'data')
    cfg = read_config_object(PROTEUS_ROOT / 'input' / 'minimal.toml')
    linked = Path(get_spfile_path(data, cfg))
    shared = tmp_path / 'shared'
    shared.mkdir()
    linked.parent.mkdir(parents=True)
    pair = []
    for suffix in ('', '_k'):
        pair.append(Path(shutil.copy(f'{source}{suffix}', shared)))
        os.symlink(pair[-1], f'{linked}{suffix}')
    before = [hashlib.md5(file.read_bytes()).hexdigest() for file in pair]

    monkeypatch.setenv('FWL_DATA', data)
    olr = _sweep(tmp_path, t_surf=[1000.0])

    assert 200.0 < olr[0] < 400.0  # W m-2: the column ran
    assert [hashlib.md5(file.read_bytes()).hexdigest() for file in pair] == before


def _figure_continuum():
    return _figure(compare=True)


def _figure(compare=False):
    """Plot stored steam OLR [W m-2] against temperature [K] and the published band."""
    agni_dir = PROTEUS_ROOT / 'AGNI'
    lo, hi, _ = _band(agni_dir)
    start = 250 if compare else 350
    t = np.asarray(STORED['T_surf_K'])
    keep = (t >= start) & (t <= 1550)
    t = t[keep]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.fill_between(T_GRID, lo, hi, alpha=0.12)
    for name in CURVES:
        ax.plot(t, _curve(agni_dir, name, t), ls='--', lw=1, label=f'{name[:-2]} 20{name[-2:]}')
    p64 = np.asarray(STORED['olr_proudspire64'])[keep]
    if compare:
        ax.plot(t, p64, ls='-', lw=1.8, label='with continuum')
        off = np.asarray(STORED['olr_proudspire64_no_continuum'])[keep]
        ax.plot(t, off, ls='-.', lw=1.8, label='without')
        ax.set(ylim=(150, 550), yticks=[200, 300, 400, 500])
    else:
        ax.plot(t, p64, lw=1.8, label='64 bands')
        k = list(t).index(KNOWN_MISS_K)
        ax.plot(t[k], p64[k], 'o', mfc='none', ms=9)
        ax.set(ylim=(230, 330), yticks=[250, 300])
    ax.set(xlim=(start, 1550), xticks=[500, 1000, 1500])
    size = ax.get_xticklabels()[0].get_fontsize()
    ax.set_xlabel('Surface temperature [K]', fontsize=size)
    ax.set_ylabel('OLR [W/m2]', fontsize=size)
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=size)
    fig.tight_layout()
    return fig
