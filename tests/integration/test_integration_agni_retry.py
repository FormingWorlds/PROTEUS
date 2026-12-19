"""Check the isothermal retry in atmos_clim/agni.py against the skin flux balance.

The temperatures and conductance come from the case 26 and dry oxygen columns.
The timing and accuracy panels use recorded banded solves, not the test runtime.
"""

from __future__ import annotations

import os

import attrs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from helpers import PROTEUS_ROOT
from scipy.optimize import bisect

from proteus.atmos_clim import agni
from proteus.utils.constants import const_sigma
from tests.integration.test_integration_agni_transparent_limit import (
    SIGMA_SB,
    _make_hf_row,
    _make_runner,
)

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]


def _retry_figure(starts, logged_starts):
    """Compare the retry temperatures (K), call times (s) and errors (K and per cent)."""
    data = pd.read_csv(PROTEUS_ROOT / 'tests/data/agni_skin_balance/agni_retry.csv')
    planet = data[data['case'] == '26']
    oxygen = data[data['case'] == 'oxygen']
    assert list(planet.start) == ['grey', 'skin']
    assert list(planet.accepted) == [0, 1] and list(planet.attempts) == [3, 2]
    assert list(oxygen.start) == ['1500K', 'skin', '1500K']
    assert list(oxygen.tolerance_divisor) == [1, 1, 100] and oxygen.accepted.all()
    seconds = planet.seconds.to_numpy()
    temperatures = oxygen.surface_K.to_numpy()
    fluxes = oxygen.flux_W_m2.to_numpy()
    errors = abs(temperatures[:2] - temperatures[2]), 100 * abs(fluxes[:2] / fluxes[2] - 1)
    assert 100 * (1 - seconds[1] / seconds[0]) == pytest.approx(43.40, abs=0.005)
    np.testing.assert_allclose(errors, [[0.99, 0.90], [0.24, 0.22]], rtol=0, atol=0.005)
    plt.rcParams['svg.fonttype'] = 'none'
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6), layout='constrained')
    seed, time, surface, flux = axes.flat
    seed.bar(['Case 26', 'Dry oxygen'], starts, color='C1', width=0.6)
    seed.scatter([0, 1], logged_starts, marker='_', s=420, color=plt.rcParams['text.color'])
    seed.set(title='(a) Skin estimate', ylabel='Temperature [K]')
    labels = ['1500 K', 'Skin']
    for ax, title, label, values, names, target in (
        (time, '(b) Case 26', 'Time [s]', seconds, ['Grey (failed)', 'Skin'], seconds[0] / 2),
        (surface, '(c) Dry oxygen', 'Surface error [K]', errors[0], labels, 0.1),
        (flux, '(d) Dry oxygen', 'Flux error [%]', errors[1], labels, 0.1),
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
    cfg.atmos_clim.agni.solve_energy = True
    attrs.validate(cfg.atmos_clim)
    agni.activate_julia(dirs, 0)
    starts, logged_starts = [], []
    for magma, pressure, logged in (
        (4227.054001255186, 0.8596332683444274, 1723.770),
        (3663.2991001309206, 0.1, 1635.367),
    ):
        row = _make_hf_row(magma, pressure)
        row.update(boundary_layer_thickness=0.01, boundary_layer_conductivity=2.0)
        atmos = agni.init_agni_atmos(dirs, cfg, row, '')
        try:
            atmos = agni.update_agni_atmos(atmos, row, dirs, cfg)
            assert not atmos.transparent
            agni._set_skin_retry(atmos)
            temperature = float(atmos.tmp_surf)
            assert temperature == pytest.approx(logged, abs=0.0005)
            starts.append(temperature)
            logged_starts.append(logged)
            emission = const_sigma * temperature**4
            assert emission == pytest.approx(200 * (magma - temperature), rel=1e-12)
            # AGNI uses the CODATA constant. Omitting the 1 cm thickness gives a much colder start.
            target = bisect(lambda t: SIGMA_SB * t**4 - 200 * (magma - t), 0, magma)
            wrong = bisect(lambda t: SIGMA_SB * t**4 - 2 * (magma - t), 0, magma)
            assert temperature == pytest.approx(target, abs=0.01)
            assert abs(wrong - target) > 0.01
            for profile in (atmos.tmp, atmos.tmpl):
                np.testing.assert_array_equal(np.asarray(profile), temperature)
        finally:
            agni.deallocate_atmos(atmos)
    validation_plot(lambda: _retry_figure(starts, logged_starts), 'atmos_clim_agni_retry')
