"""Slow-tier validation: the light that an atmosphere reflects follows the colour of a young star.

Rayleigh scattering reflects blue light more than red light, so the reflected share tests that
SOCRATES receives the spectrum of ``mors.StarLight``, with the light above 2.5 um. The
test runs the stellar step, sets a fixed temperature profile in the real AGNI (Proudspire, 64
bands) and makes 1 radiative transfer call for each of 4 gas mixtures. A missing AGNI data fetch
fails the test: the slow CI shard fetches it.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.timeout(1800)]

ROOT = Path(__file__).parents[2]
TOLERANCE = 0.015  # the PHOENIX file next to the star is up to 0.010 off

# Volume mixing ratios, and the reflected share of the same column under the PHOENIX file next to
# the star (LTE_T03700_logg4.00 for 3698 K and log g 4.25), with a black body above 2.5 um
COLUMNS = {
    'H2': ({'H2': 0.9, 'N2': 0.1}, 0.2748),
    'H2O': ({'H2O': 0.9, 'N2': 0.1}, 0.0206),
    'CO2': ({'CO2': 0.9, 'N2': 0.1}, 0.2231),
    'CH4 and H2': (
        {'CH4': 0.387, 'H2': 0.3848, 'He': 0.2218, 'CO': 0.0047, 'H2O': 0.0011},
        0.102,
    ),
}


def _star_run(folder, ages):
    """PROTEUS object with a star of 0.6 solar masses, and its spectrum file at each of `ages` [yr]."""
    from proteus import Proteus
    from proteus.star.wrapper import init_star
    from proteus.utils.coupler import ZeroHelpfileRow

    run = Proteus(config_path=str(ROOT / 'input' / 'dummy.toml'))
    cfg, clim = run.config, run.config.atmos_clim
    cfg.params.out.path, cfg.params.offline = f'{folder}/out', True
    cfg.params.dt.starspec = 0.0
    cfg.star.module, cfg.star.mass, cfg.star.mors.spectrum_source = 'mors', 0.6, 'phoenix'
    clim.module, clim.surf_state, clim.surf_greyalbedo = 'agni', 'fixed', 0.1
    clim.spectral_group, clim.spectral_bands, clim.spectral_cache = 'Proudspire', '64', 'none'
    clim.rayleigh, clim.num_levels, clim.p_top, clim.albedo_pl = True, 50, 1e-10, 0.0
    run.init_directories()
    data = Path(run.directories['output/data'])
    data.mkdir(parents=True, exist_ok=True)
    run.loops, run.hf_row = {'total': 0}, ZeroHelpfileRow()
    run.hf_row.update(semimajorax=1.496e11, M_int=5.97e24, M_planet=5.97e24, R_int=6.371e6)
    run.hf_row.update(gravity=9.81, axial_period=86400.0, hill_radius=1.5e9)
    run.hf_row.update(P_surf=100.0, T_surf=1700.0, T_magma=1700.0)
    init_star(run)
    for age in ages:
        run.hf_row.update(Time=age, age_star=age)
        assert run._run_stellar_step()
    return run, [str(data / f'{age:.0f}p000.sflux') for age in ages]


def _reflected_shares(run, star_file):
    """Reflected share of the light of `star_file` in each of COLUMNS, for a dry adiabat from
    100 bar and 1700 K with a stratosphere of 200 K."""
    from proteus.atmos_clim import agni

    row, shares, atmos = run.hf_row, [], None
    for vmr, _ in COLUMNS.values():
        row.update({key: 0.0 for key in row if key.endswith('_vmr')})
        row.update({f'{gas}_vmr': x for gas, x in vmr.items()})
        if atmos is None:
            atmos = agni.init_agni_atmos(run.directories, run.config, row, star_file)
        atmos = agni.update_agni_atmos(atmos, row, run.directories, run.config)
        jl = agni.jl.AGNI
        jl.chemistry.calc_composition_b(atmos, True, False, False)
        jl.setpt.dry_adiabat_b(atmos)
        for gas in vmr.keys() - {'He'}:
            jl.setpt.saturation_b(atmos, gas)
        jl.setpt.stratosphere_b(atmos, 200.0)
        jl.chemistry.calc_composition_b(atmos, True, False, True)
        assert jl.energy.radtrans_b(atmos, False)
        shares.append(float(atmos.flux_u_sw[0]) / float(atmos.flux_d_sw[0]))
    agni.deallocate_atmos(atmos)
    return np.array(shares)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_an_atmosphere_reflects_the_light_of_a_young_star(
    request, monkeypatch, validation_plot
):
    """The reflected share of 4 columns under a star of 0.6 solar masses and 10 Myr agrees within
    0.015 with the same columns under the PHOENIX file of that star. The star of today is hotter,
    so every column reflects more of its light, the column of H2 more than 0.05 more."""
    from proteus.atmos_clim import agni

    # SOCRATES reads file names of at most 132 bytes, so the output is not under tmp_path
    short = tempfile.TemporaryDirectory(prefix='star')
    request.addfinalizer(short.cleanup)
    run, (young, today) = _star_run(short.name, (1e7, 4.567e9))
    sf = Path(run.directories['agni']) / 'res/spectral_files/Proudspire/64/Proudspire.sf'
    if not sf.is_file():
        pytest.fail(f'AGNI data not fetched: {sf}')
    monkeypatch.setattr(agni, 'require_spfile_path', lambda dirs, config: str(sf))
    agni.activate_julia(run.directories, 1)

    share, old = _reflected_shares(run, young), _reflected_shares(run, today)
    reference = np.array([ref for _, ref in COLUMNS.values()])
    np.testing.assert_allclose(share, reference, atol=TOLERANCE, rtol=0)
    assert np.all((0 < share) & (share < old) & (old < 1))
    assert old[0] - share[0] > 0.05

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.0, 4.8))
        x = np.arange(len(COLUMNS))
        ax.errorbar(
            x, reference, TOLERANCE, fmt='s', ms=9, mfc='none', capsize=4, label='PHOENIX file'
        )
        # SOCRATES differs by 1e-6 between platforms; the stored plot must not
        ax.plot(x, share.round(3), 'o', ms=4, label='10 Myr')
        ax.plot(x, old.round(3), 'x', ms=7, label='4.6 Gyr')
        ax.set_xticks(x, COLUMNS)
        ax.set(xlabel='Main gas', ylabel='Reflected share of the light', ylim=(0, None))
        ax.set_xlim(-0.5, len(x) - 0.5)
        fig.tight_layout()
        legend = ax.legend(loc='lower center', bbox_to_anchor=(0.45, 1.01), ncols=3)
        fig.tight_layout()
        fig.canvas.draw()
        boxes = [ax.get_window_extent(), ax.xaxis.get_tightbbox(), ax.yaxis.get_tightbbox()]
        assert not legend.get_window_extent().count_overlaps(boxes)
        return fig

    validation_plot(figure, 'atmos_clim_star_colour_reflection')
