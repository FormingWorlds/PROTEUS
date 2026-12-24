"""Reference columns for the transition between full and transparent AGNI."""

from __future__ import annotations

import importlib.util
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from proteus.config._atmos_clim import Agni

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]

# Largest accepted mismatch of top and skin flux: 51**0.75 * 5.0 [W/m2] (Hoelder bound)
FLUX_ATOL = 96.0
PAIRS = Path(__file__).parents[1] / 'data' / 'atmos_clim' / 'agni_transparency.csv'
SOLVER = Path(__file__).parents[2] / 'tools/verification/agni_transparency/solve_pairs.py'
GASES = ('H2O', 'CO2', 'H2')
PRESSURES = (0.1, 0.03, 0.01, 0.001, 0.0001)


def _plot_pairs(pairs):
    """Plot the signed flux and temperature differences at matched pressures."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey='row')
    for column, temperature in enumerate((800, 1680)):
        ax, lower = axes[:, column]
        ax.set_title(f'{temperature} K')
        for gas, marker in zip(GASES, 'os^', strict=True):
            rows = pairs[(pairs.reference_K == temperature) & (pairs.gas == gas)]
            x = rows.pressure_bar
            style = dict(marker=marker, markersize=5, fillstyle='none')
            ax.plot(x, rows.flux_change, label=gas if column == 0 else None, **style)
            lower.plot(x, rows.temperature_change, **style)
        ax.set_yscale('symlog', linthresh=0.25)
        lower.set_yscale('symlog', linthresh=1)
        lower.set_xscale('log')
        ax.set_yticks([-100, -1, 0, 0.2], ['-100', '-1', '0', '0.2'])
        lower.set_yticks([0, 1, 10, 100], ['0', '1', '10', '100'])
        lower.set_xticks([1e-4, 1e-3, 1e-2, 1e-1], ['0.0001', '0.001', '0.01', '0.1'])
        lower.set_xlabel('Pressure [bar]')
        for panel in (ax, lower):
            panel.minorticks_off()
            panel.grid(False)
            panel.tick_params(top=False, right=False)
            panel.axhline(0, color=panel.spines['left'].get_edgecolor(), alpha=0.4, lw=0.7)
    axes[0, 0].set_ylabel('Flux change [%]')
    axes[1, 0].set_ylabel('Change [K]')
    legend = fig.legend(loc='lower center', ncol=3)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.canvas.draw()
    for ax in axes.flat:
        for artist in (ax, ax.xaxis.label, *ax.get_xticklabels()):
            assert not legend.get_window_extent().overlaps(artist.get_window_extent())
        for line in ax.lines:
            points = line.get_transform().transform(line.get_xydata())
            for label in (ax.title, ax.yaxis.label, ax.xaxis.label):
                assert not any(label.get_window_extent().contains(*point) for point in points)
    return fig


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_agni_transparency_pairs(validation_plot):
    """The skin flux constrains the flux at the top for each of 60 stored solves."""
    pairs = pd.read_csv(PAIRS)
    keys = ['gas', 'reference_K', 'pressure_bar']
    expected = pd.MultiIndex.from_product([GASES, (800, 1680), PRESSURES], names=keys)
    indexed = pairs.set_index(keys)
    assert indexed.index.equals(expected)
    for mode in ('full', 'transparent'):
        cost = pairs['residual_Wm2_' + mode]
        tolerance = pairs['tolerance_Wm2_' + mode]
        assert ((cost >= 0) & (cost < tolerance)).all()
        surface = pairs['T_K_' + mode]
        assert (surface > 0).all()
        # Conduction through a 0.01 m skin of conductivity 2 W/(m K).
        skin = 200 * (pairs.magma_K - surface)
        mismatch = abs(pairs['F_Wm2_' + mode] - skin)
        if mode == 'transparent':  # the residual is the mismatch itself
            assert np.allclose(mismatch, cost, rtol=0, atol=1e-6)
            # solution_atol and solution_rtol of these solves
            exact = 0.5 + 0.003 * abs(pairs.F_Wm2_transparent)
            assert np.allclose(tolerance, exact, rtol=0, atol=1e-6)
        else:  # Hoelder bound on the sum of 51 residuals from their fourth norm
            assert (mismatch <= 51**0.75 * cost).all()
            # Largest flux of the deepest 4 levels: 1 to 4 residuals from the skin flux.
            largest = (tolerance - 0.5) / 0.003
            assert (largest <= abs(skin) + 4**0.75 * cost).all()
            assert (largest >= abs(skin) - cost).all()

    hot_hydrogen = (pairs.gas == 'H2') & (pairs.reference_K == 1680)
    assert (~pairs.bound_full == (hot_hydrogen & pairs.pressure_bar.isin([0.03, 0.01]))).all()
    stale = (pairs.gas == 'H2') & pairs.pressure_bar.eq(0.1)
    assert (~pairs.bound_transparent == stale).all()
    assert np.allclose(pairs.T_K_transparent, pairs.reference_K, rtol=0, atol=0.001)
    assert (pairs.F_Wm2_transparent > 0).all()
    pairs['flux_change'] = 100 * (pairs.F_Wm2_full / pairs.F_Wm2_transparent - 1)
    pairs['temperature_change'] = pairs.T_K_full - pairs.T_K_transparent
    limit = Agni().psurf_thresh
    assert limit == min(PRESSURES)
    assert indexed.at[('H2O', 800, limit), 'F_Wm2_full'] > 0
    assert indexed.at[('H2O', 800, 0.1), 'F_Wm2_full'] < 0
    validation_plot(lambda: _plot_pairs(pairs), 'atmos_clim_agni_transparency')


@pytest.mark.reference_pinned
@pytest.mark.skipif(
    os.environ.get('PROTEUS_CI_NIGHTLY') != '1', reason='AGNI needs its Julia build (nightly)'
)
@pytest.mark.skipif(
    os.environ.get('RUNNER_OS') == 'macOS', reason='The macOS runners hold no PHOENIX spectrum'
)
def test_live_steam_column_matches_its_stored_row():
    """AGNI solves steam at 0.01 bar above an 800 K reference with the default limit and gives
    the stored flux of the full column, 1501.6 W/m2. Without opacity it is 7805.1 W/m2."""
    spec = importlib.util.spec_from_file_location('solve_pairs', SOLVER)
    pairs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pairs)
    stored = pd.read_csv(PAIRS).set_index(['gas', 'reference_K', 'pressure_bar'])
    stored = stored.loc[('H2O', 800, 0.01)]
    with tempfile.TemporaryDirectory() as out:  # SOCRATES reads paths of at most 132 bytes
        run, star = pairs.prepare('H2O', 800.0, out, offline=True)
        run.hf_row['T_magma'] = stored.magma_K
        solved = pairs.solve(run, star, 0.01, Agni().psurf_thresh)
    T_surf, flux, residual, tolerance, bound = solved
    assert residual < tolerance and bound
    assert flux == pytest.approx(stored.F_Wm2_full, abs=FLUX_ATOL)
    # The skin conducts 200 W/m2 per K of difference between the magma and the surface.
    assert T_surf == pytest.approx(stored.T_K_full, abs=FLUX_ATOL / 200)
