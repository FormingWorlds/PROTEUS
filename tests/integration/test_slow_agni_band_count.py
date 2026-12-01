"""Slow test: the default spectral file keeps its stored band-count error at 9 atmosphere states.

At each stored state AGNI solves the atmosphere with Proudspire 64, the default spectral file,
at solution_rtol 1e-3 and solution_atol 0.5 W m-2, starting from its stored solution. The net
upward flux F_atm is compared with a stored solve of the same state with Proudspire 2048, the
same k-table set with 32 times more bands, at the same tolerance. Both files share their line
data, so dev = F_atm(64) / F_atm(2048) - 1 measures the band-count error of 64 bands, not the
accuracy of the line data. The test pins dev within 1 percentage point of its stored value,
and asserts that each solve converges and carries the skin flux within 5e-3.

Data in tests/data/agni_band_count: states.json holds per state the helpfile values that the
AGNI path reads, the stored Proudspire 64 cell-centre pressures and temperatures, the
Proudspire 2048 flux and the stored dev; star_*.npz the stellar spectra; config_*.toml the
resolved run configurations.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

import proteus.atmos_clim.agni as agni_mod
from proteus.atmos_clim.common import get_spfile_path
from proteus.config import read_config_object
from proteus.config._atmos_clim import AtmosClim
from proteus.utils.coupler import set_directories
from proteus.utils.data import download_spectral_file

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

RUN_NIGHTLY = os.environ.get('PROTEUS_CI_NIGHTLY', '0') == '1'
DATA = Path(__file__).parents[1] / 'data' / 'agni_band_count'
STORE = json.loads((DATA / 'states.json').read_text())

DEV_PIN = 1e-2  # [1] regression pin of dev, about 5 times the round-off floor of 0.18 points
SKIN_TOL = 5e-3  # [1] |F_atm / F_skin - 1| of a converged solve at rtol 1e-3
THRESHOLD = 0.10  # [1] band-count error accepted for the default file (plotted, not asserted)


def _resolve(rec):
    """Re-solve one stored state with the default spectral file from its stored solution.

    Parameters
    ----------
        rec : dict
            One entry of `states` in states.json.

    Returns
    ----------
        out : dict
            `converged`, `F_atm` and the skin flux `F_skin` [W m-2] of the solve.
    """
    meta = STORE['meta']
    # A short temporary folder: the SOCRATES tools read file names of at most 132 bytes.
    with tempfile.TemporaryDirectory() as tmp:
        cfg = read_config_object(DATA / rec['config'])
        cfg.params.out.path = str(Path(tmp) / 'out')
        default = AtmosClim()  # the default file, not the file the stored runs used
        cfg.atmos_clim.spectral_group = default.spectral_group
        cfg.atmos_clim.spectral_bands = default.spectral_bands
        cfg.atmos_clim.spectral_cache = 'none'
        cfg.atmos_clim.agni.load_all_opacities = True
        cfg.atmos_clim.agni.solution_rtol = meta['rtol']
        cfg.atmos_clim.agni.solution_atol = meta['atol']
        dirs = set_directories(cfg)
        os.makedirs(os.path.join(dirs['output'], 'data'))
        if not os.path.isfile(get_spfile_path(dirs['fwl'], cfg)):
            download_spectral_file(default.spectral_group, default.spectral_bands)

        star = os.path.join(dirs['output'], 'data', rec['star_file'])
        spec = np.load(DATA / f'{rec["star"]}.npz')
        lines = ''.join('%.8e\t%.8e\n' % wf for wf in zip(spec['wl'], spec['fl']))
        Path(star).write_text(meta['stars'][rec['star']] + '\n' + lines)

        hf_row = dict(rec['hf_row'])
        agni_mod.activate_julia(dirs, 0)
        atmos = agni_mod.init_agni_atmos(dirs, cfg, hf_row, use_cache=False, star_file=star)
        # The stored solution goes on the struct as a resume puts a stored file there.
        assert len(atmos.p) == len(rec['p'])
        for i, (p, t) in enumerate(zip(rec['p'], rec['tmp'])):
            atmos.p[i], atmos.tmp[i] = p, t
        atmos = agni_mod.update_agni_atmos(atmos, hf_row, dirs, cfg)
        atmos, output = agni_mod.run_agni(
            atmos, rec['loops_total'], dirs, cfg, hf_row, write_data=False
        )
        agni_mod.deallocate_atmos(atmos)

    k, d = hf_row['boundary_layer_conductivity'], hf_row['boundary_layer_thickness']
    return {
        'converged': bool(output['agni_converged']),
        'F_atm': float(output['F_atm']),
        'F_skin': k / d * (hf_row['T_magma'] - float(output['T_surf'])),
    }


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.skipif(
    not RUN_NIGHTLY, reason='needs the Julia AGNI install (PROTEUS_CI_NIGHTLY=1)'
)
def test_proudspire_64_keeps_its_stored_band_count_error_at_9_states(validation_plot):
    """At 9 states of magma-ocean atmospheres, F_atm of Proudspire 64 differs from that of
    Proudspire 2048 by its stored dev within 1 percentage point, on converged solves that
    carry the skin flux."""
    found = {}
    for rec in STORE['states']:
        out = _resolve(rec)
        dev = out['F_atm'] / rec['F_2048'] - 1
        found[rec['name']] = dev
        assert out['converged'], rec['name']
        assert abs(out['F_atm'] / out['F_skin'] - 1) <= SKIN_TOL, (rec['name'], out)
        assert abs(dev - rec['dev']) <= DEV_PIN, (rec['name'], dev, rec['dev'])
    assert len(found) == 9

    _assert_legend_clear(_figure())
    validation_plot(_figure, 'atmos_clim_agni_band_count')


def _figure():
    """Stored dev of Proudspire 64, 128 and 256 against Proudspire 2048 at each state; the states
    are numbered in the order of states.json."""
    states = STORE['states']
    x = np.arange(1, len(states) + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axhline(0.0, lw=0.8, alpha=0.5, color=plt.rcParams['axes.edgecolor'])
    for sign in (-1, 1):
        ax.axhline(
            sign * 100 * THRESHOLD,
            ls='--',
            lw=1,
            color='C3',
            label='$\\pm$10 %' if sign > 0 else None,
        )
    ax.errorbar(
        x,
        [100 * s['dev'] for s in states],
        yerr=100 * DEV_PIN,
        fmt='o',
        capsize=3,
        label='64 bands',
    )
    for f, m in (('Proudspire128', 's'), ('Proudspire256', '^')):
        ax.plot(
            x,
            [100 * s['dev_context'][f] for s in states],
            m,
            mfc='none',
            label=f'{f[10:]} bands',
        )
    ax.set_xticks(x)
    ax.grid(axis='x', visible=False)
    ax.set(xlim=(0.4, len(states) + 0.6), ylim=(-17, 13))
    size = ax.get_xticklabels()[0].get_fontsize()
    ax.set_xlabel('State', fontsize=size)
    ax.set_ylabel('$\\delta$ [%]', fontsize=size)
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=size)
    fig.tight_layout()
    return fig


def _assert_legend_clear(fig):
    """Assert that the legend overlaps neither the axes nor a tick label, and that no 2 tick
    labels overlap; close the figure."""
    fig.canvas.draw()
    ax = fig.axes[0]
    box = ax.get_legend().get_window_extent()
    ticks = [t.get_window_extent() for t in ax.get_xticklabels()]
    for artist in (ax.get_window_extent(), *ticks):
        assert not box.overlaps(artist), artist
    for a, b in zip(ticks, ticks[1:]):
        assert not a.overlaps(b), (a, b)
    plt.close(fig)
