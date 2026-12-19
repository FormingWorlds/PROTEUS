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


def _retry_figure(data, differences):
    """Compare the log differences (mK), call times (s) and errors (K and per cent)."""
    seconds = data[data['case'] == '26'].seconds.to_numpy()
    oxygen = data[data['case'] == 'oxygen']
    temperatures, fluxes = oxygen[['surface_K', 'flux_W_m2']].to_numpy().T
    errors = abs(temperatures[:2] - temperatures[2]), 100 * abs(fluxes[:2] / fluxes[2] - 1)
    plt.rcParams['svg.fonttype'] = 'none'
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6), layout='constrained')
    seed, time, surface, flux = axes.flat
    labels = oxygen.method.iloc[:2].tolist()
    for ax, title, label, values, names, target in (
        (
            seed,
            '(a) Skin estimate',
            'Log difference [mK]',
            differences,
            ['Case 26', 'Dry oxygen'],
            0.5,
        ),
        (time, '(b) Case 26', 'Time [s]', seconds, ['Grey (failed)', 'Skin'], seconds[0] / 2),
        (surface, '(c) Dry oxygen', 'Surface error [K]', errors[0], labels, 0.1),
        (flux, '(d) Dry oxygen', 'Flux error [%]', errors[1], labels, 0.1),
    ):
        ax.bar(names, values, color='C1' if ax is seed else ['C3', 'C1'], width=0.6)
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
    data = pd.read_csv(
        PROTEUS_ROOT / 'tests/data/agni_skin_balance/agni_retry.csv', comment='#'
    )
    assert cfg.atmos_clim.agni.psurf_thresh == pytest.approx(0.1)
    differences = []
    for case, logged in (('26', 1723.770), ('oxygen', 1635.367)):
        inputs = data.loc[data['case'] == case, ['magma_K', 'pressure_bar']].drop_duplicates()
        ((magma, pressure),) = inputs.to_numpy()
        row = _make_hf_row(magma, pressure)
        row.update(boundary_layer_thickness=0.01, boundary_layer_conductivity=2.0)
        atmos = agni.init_agni_atmos(dirs, cfg, row, '')
        try:
            atmos = agni.update_agni_atmos(atmos, row, dirs, cfg)
            assert not atmos.transparent
            agni._set_skin_retry(atmos)
            temperature = float(atmos.tmp_surf)
            assert temperature == pytest.approx(logged, abs=0.0005)
            differences.append(1000 * abs(temperature - logged))
            emission = const_sigma * temperature**4
            assert emission == pytest.approx(200 * (magma - temperature), rel=1e-12)
            # AGNI uses the CODATA constant. Omitting the 1 cm thickness gives a much colder start.
            target = bisect(lambda t: SIGMA_SB * t**4 - 200 * (magma - t), 0, magma)
            wrong = bisect(lambda t: SIGMA_SB * t**4 - 2 * (magma - t), 0, magma)
            # The hotter root conducts less heat, so the ratio of temperatures is
            # bounded by the fourth root of the inverse ratio of the two constants.
            ratio = max(const_sigma, SIGMA_SB) / min(const_sigma, SIGMA_SB)
            bound = min(temperature, target) * (ratio**0.25 - 1) + 1e-8
            assert abs(temperature - target) <= bound
            assert abs(temperature - wrong) > bound
            for profile in (atmos.tmp, atmos.tmpl):
                np.testing.assert_array_equal(np.asarray(profile), temperature)
        finally:
            agni.deallocate_atmos(atmos)
    validation_plot(lambda: _retry_figure(data, differences), 'atmos_clim_agni_retry')
