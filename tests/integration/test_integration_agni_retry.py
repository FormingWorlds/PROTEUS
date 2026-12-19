"""Check the isothermal retry in atmos_clim/agni.py against the skin flux balance.

The temperatures and conductance come from the case 26 and dry oxygen columns.
The timing and accuracy panels use recorded banded solves, not the test runtime.
"""

from __future__ import annotations

import os

import attrs
import matplotlib.pyplot as plt
import numpy as np
import pytest

from proteus.atmos_clim import agni
from proteus.utils.constants import const_sigma
from tests.integration.test_integration_agni_transparent_limit import _make_hf_row, _make_runner

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]


def _retry_figure(starts):
    """Compare the retry temperatures (K), call times (s) and errors (K and per cent)."""
    # Case 26, first call, including failed attempts. The grey start failed all three.
    seconds = (2676.0548593821004, 1514.6839529387653)
    # Dry oxygen at 0.1 bar. The reference starts at 1500 K with both tolerances / 100.
    reference_t, reference_flux = 1683.193491115974, 396021.2332069792
    temperatures = np.array([1682.2081626287018, 1682.288924963714])
    fluxes = np.array([395069.93213437183, 395152.4715705049])
    errors = abs(temperatures - reference_t), 100 * abs(fluxes / reference_flux - 1)
    plt.rcParams['svg.fonttype'] = 'none'
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6), layout='constrained')
    seed, time, surface, flux = axes.flat
    seed.bar(['Case 26', 'Dry oxygen'], starts, color='C1', width=0.6)
    seed.set(title='(a) Skin estimate', ylabel='Temperature [K]')
    oxygen = ['1500 K', 'Skin']
    for ax, title, label, values, names, target in (
        (time, '(b) Case 26', 'Time [s]', seconds, ['Grey', 'Skin'], seconds[0] / 2),
        (surface, '(c) Dry oxygen', 'Surface error [K]', errors[0], oxygen, 0.1),
        (flux, '(d) Dry oxygen', 'Flux error [%]', errors[1], oxygen, 0.1),
    ):
        ax.bar(names, values, color=['C3', 'C1'], width=0.6)
        ax.axhline(target, color=plt.rcParams['text.color'], ls='--')
        ax.set(title=title, ylabel=label)
    for ax in axes.flat:
        ax.minorticks_off()
        ax.locator_params(axis='y', nbins=4)
    fig.canvas.draw()
    for ax in axes.flat:
        for text in (ax.title, ax.yaxis.label, *ax.get_xticklabels()):
            assert not text.get_window_extent().overlaps(ax.get_window_extent())
    return fig


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.skipif(
    os.environ.get('PROTEUS_CI_NIGHTLY') != '1', reason='Requires Julia and AGNI'
)
def test_skin_retry_balances_emission_and_conduction(tmp_path, validation_plot):
    """The Stefan-Boltzmann flux equals conduction through the skin at the retry temperature.

    Use a real grey AGNI column to check the surface, centres and edges without
    repeating the timed solves. Logged retry temperatures have three decimal places.
    """
    runner = _make_runner(tmp_path, spectral_file='greygas', surf_greyalbedo=0.0)
    cfg, dirs = runner.config, runner.directories
    cfg.atmos_clim.surf_state = 'skin'
    attrs.validate(cfg.atmos_clim)
    agni.activate_julia(dirs, 0)
    starts = []
    for magma, pressure, logged in (
        (4227.054001255186, 0.8596332683444274, 1723.770),
        (3663.2991001309206, 0.1, 1635.367),
    ):
        row = _make_hf_row(magma, pressure)
        row.update(boundary_layer_thickness=0.01, boundary_layer_conductivity=2.0)
        atmos = agni.init_agni_atmos(dirs, cfg, row, '')
        try:
            atmos = agni.update_agni_atmos(atmos, row, dirs, cfg)
            agni._set_skin_retry(atmos)
            temperature = float(atmos.tmp_surf)
            assert temperature == pytest.approx(logged, abs=0.0005)
            starts.append(temperature)
            emission = const_sigma * temperature**4
            assert emission == pytest.approx(200 * (magma - temperature), rel=1e-12)
            assert emission != pytest.approx(2 * (magma - temperature), rel=1e-12)
            for profile in (atmos.tmp, atmos.tmpl):
                np.testing.assert_array_equal(np.asarray(profile), temperature)
        finally:
            agni.deallocate_atmos(atmos)
    validation_plot(lambda: _retry_figure(starts), 'atmos_clim_agni_retry')
