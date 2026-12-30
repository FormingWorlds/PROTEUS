"""Slow-tier validation: a real AGNI column at the AGNI fill value does not set the energy balance.

The state is pure H2O at 270 bar from the ``input/minimal.toml`` trajectory. A full AGNI solve
there fails in the first 3 attempts and takes from about 2 to over 30 minutes, so the test
stores the column that a failed solve left (temperatures and mixing ratios,
``tests/data/atmos_clim/``) and runs ``run_atmosphere`` with the real AGNI, SOCRATES and the Proudspire 64-band file, with
the Newton iteration replaced by that column and 1 radiative-transfer call. With the mixing
ratios of the failed solve, SOCRATES returns non-finite fluxes and AGNI stores its fill value
in every band; the same temperatures with the starting mixing ratios give finite fluxes. A
missing AGNI data fetch fails the test: the slow CI shard fetches it, so its absence is a setup
fault, not a reason to skip.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.timeout(1200)]

DATA = Path(__file__).parents[1] / 'data' / 'atmos_clim' / 'steam270_failed_column.json'
ROOT = Path(__file__).parents[2]


def _set_column(A, atmos, col):
    """Put the stored temperatures and mixing ratios into the AGNI struct and compute fluxes."""
    jl = A.jl
    vec = jl.Vector[jl.Float64]
    atmos.tmpl[:] = jl.convert(vec, col['tmpl'])
    atmos.tmp[:] = jl.convert(vec, col['tmp'])
    atmos.tmp_surf = col['tmp_surf']
    names = list(atmos.gas_names)
    for gas in col['others']:
        if gas in names:
            atmos.gas_vmr[gas][:] = jl.convert(vec, col['vmr_others'])
    atmos.gas_vmr['H2O'][:] = jl.convert(vec, col['vmr_H2O'])
    jl.AGNI.atmosphere.calc_layer_props_b(atmos)
    jl.AGNI.energy.calc_fluxes_b(atmos, radiative=True)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_filled_steam_column_takes_the_last_converged_fluxes(
    request, monkeypatch, validation_plot
):
    """Validation: the failed steam column through the real AGNI gives the fill value in all 64
    longwave bands at the top; the row takes F_atm, F_olr, F_sct and the albedo of the last
    converged solve and is marked not converged. Control: the same temperatures with the
    mixing ratios the call started from have no band at the fill value."""
    from proteus.atmos_clim import agni as A
    from proteus.atmos_clim import wrapper as W
    from proteus.atmos_clim.common import Atmos_t
    from proteus.config import read_config_object
    from proteus.utils.coupler import set_directories

    # SOCRATES reads file names of at most 132 bytes, so the output is not under tmp_path
    short = tempfile.TemporaryDirectory(prefix='steam')
    request.addfinalizer(short.cleanup)
    out = Path(short.name) / 'out'
    data = json.loads(DATA.read_text())
    col, record = data['column'], data['record']
    cfg = read_config_object(str(ROOT / 'input' / 'minimal.toml'))
    cfg.atmos_clim.spectral_group, cfg.atmos_clim.spectral_bands = 'Proudspire', '64'
    cfg.atmos_clim.spectral_cache = 'none'
    cfg.params.out.path = str(out)
    dirs = set_directories(cfg)
    res = Path(dirs['agni']) / 'res'
    sf = res / 'spectral_files' / 'Proudspire' / '64' / 'Proudspire.sf'
    if not sf.is_file():
        pytest.fail(f'AGNI data not fetched: {sf}')
    os.makedirs(out / 'data')
    shutil.copy(res / 'stellar_spectra' / 'sun.txt', out / 'data' / '0.sflux')
    monkeypatch.setattr(A, 'require_spfile_path', lambda dirs, config: str(sf))

    bands = {}
    start_vmr = {}

    def replay(atmos, loops_total, dirs, config, sol_type=None):
        start_vmr.update({g: list(np.asarray(atmos.gas_vmr[g])) for g in atmos.gas_names})
        _set_column(A, atmos, col)
        bands['failed'] = np.asarray(atmos.band_u_lw)[0, :].copy()
        return atmos, False

    monkeypatch.setattr(A, '_solve_energy', replay)
    atmos_o = Atmos_t()
    atmos_o.fluxes_converged = dict(record)
    hf_row = dict(data['hf_row'])
    # 3 K below the state the record came from, so the carried and input surfaces differ
    hf_row['T_magma'] -= 3.0
    hf_row['star_spec_time'] = 0.0  # the spectrum copied to data/0.sflux above
    W.run_atmosphere(atmos_o, cfg, dirs, {'total': 60}, [1.0], [1.0], False, None, hf_row)

    fill = float(A.jl.AGNI.energy.radtrans.FILL_FINITE_FLUX)
    assert bands['failed'].size == 64
    assert np.all(bands['failed'] == fill)
    for key, rec in (
        ('F_atm', 'F_atm'),
        ('F_olr', 'F_olr'),
        ('F_sct', 'F_sct'),
        ('bond_albedo', 'albedo'),
    ):
        assert hf_row[key] == pytest.approx(record[rec], rel=1e-12), key
    assert hf_row['atm_converged'] == -1
    assert hf_row['atm_fluxes_carried'] == 1
    assert atmos_o.nonphysical_iters == 1
    # skin surface (input/minimal.toml): the recorded offset at this step's T_magma
    assert hf_row['T_surf'] == pytest.approx(
        hf_row['T_magma'] - record['surface_offset'], rel=1e-12
    )
    assert abs(hf_row['T_surf'] - data['hf_row']['T_surf']) > 1.0
    assert all(math.isfinite(hf_row[k]) for k in ('F_atm', 'F_olr', 'F_sct', 'T_surf'))

    # control: the same temperatures with the mixing ratios the call started from
    col_start = dict(col, vmr_H2O=start_vmr['H2O'], others=[])
    for gas, vmr in start_vmr.items():
        atmos_o._atm.gas_vmr[gas][:] = A.jl.convert(A.jl.Vector[A.jl.Float64], vmr)
    _set_column(A, atmos_o._atm, col_start)
    bands['control'] = np.asarray(atmos_o._atm.band_u_lw)[0, :].copy()
    assert not np.any(bands['control'] == fill)
    assert np.all(np.isfinite(bands['control']))

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.0, 3.4))
        idx = np.arange(1, 65)
        ax.semilogy(idx, bands['control'], lw=1.2, label='starting mixing ratios')
        ax.semilogy(idx, bands['failed'], lw=2.0, label='failed column (fill value)')
        ax.set(xlabel='Band (Proudspire 64)', ylabel='Top LW up [W m$^{-2}$]')
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'atmos_clim_steam_fill_column')
