"""Cooling times and core heat from eight coupled runs with two atmosphere masses."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

RUNS = Path(__file__).parents[1] / 'validation' / 'data' / 'gas_pressure' / 'coupled_runs.csv'
WINDOW = 5  # A change in melt fraction of 0.02, sampled every 0.005 with both ends included.
# Atmosphere, melt step, final melt fraction, peak absolute time difference for follow [%].
CASES = (
    ('thick', 0.02, 0.28, 0.0351),
    ('thick', 0.05, 0.28, 0.0380),
    ('thin', 0.02, 0.15, 0.2705),
)


def _errors(runs, mode, step, end):
    """Return mean age differences [%] by melt window and net core heat difference [%]."""
    fine = runs.query("gas_pressure == 'follow' and step == 0.01")
    run = runs.query('gas_pressure == @mode and step == @step')
    melt = np.arange(120, round(200 * end) - 1, -1) / 200
    for series in (run, fine):
        np.testing.assert_array_equal(series['melt'], melt)
        assert np.all(np.diff(series['time_yr']) > 0)
    error = 100.0 * (run['time_yr'].to_numpy() / fine['time_yr'].to_numpy() - 1.0)
    mean = np.convolve(error, np.ones(WINDOW) / WINDOW, mode='valid')
    heat = 100.0 * (run['core_heat_J'].iloc[-1] / fine['core_heat_J'].iloc[-1] - 1.0)
    return melt[WINDOW - 1 :], mean, heat


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_cooling_time_does_not_depend_on_the_melt_step(validation_plot):
    """Compare the runs in coupled_runs.csv with the 0.01 melt step for each planet.

    For follow, the time limit is 0.5% and the net core heat limit at step 0.02 is 1%.
    The separate checks of the measured peaks allow half the last reported decimal place.
    """
    runs = pd.read_csv(RUNS, comment='#')
    shown = {}
    for planet, step, end, peak in CASES:
        case = runs[runs['planet'] == planet]
        melt, follow, heat = _errors(case, 'follow', step, end)
        assert np.all(np.abs(follow) < 0.5), (planet, step, np.abs(follow).max())
        assert np.abs(follow).max() == pytest.approx(peak, abs=0.00005)
        if step == 0.02:
            assert abs(heat) < 1.0
        held = _errors(case, 'last_solve', step, end)[1]
        shown[planet, step] = melt, follow, held

    delay = shown['thick', 0.02][2]
    assert delay.max() == pytest.approx(0.804, abs=0.0005)
    assert delay[-2] < delay[-1] == delay.max()
    assert shown['thick', 0.05][2].max() > 1.0

    def figure():
        """Plot relative age differences at the lower end of each melt window."""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.6), sharey=True)
        for ax, ((planet, step), (melt, follow, held)) in zip(axes, shown.items(), strict=True):
            ax.axhspan(-0.5, 0.5, alpha=0.15, color='C0', lw=0, label='limit for follow')
            ax.plot(100.0 * melt, held, '--', color='C1', label='last_solve')
            ax.plot(100.0 * melt, follow, '-', color='C2', label='follow')
            ax.set(xlabel='Melt [%]', title=f'{planet.capitalize()}, {step:.0%}')
            ax.set_xlim(60, 10)
            ax.set_xticks([60, 40, 20])
        axes[0].set(ylabel='Age error [%]', ylim=(-0.7, 1.85))
        handles = axes[0].get_legend_handles_labels()
        legend = fig.legend(*handles, loc='lower center', ncol=3, frameon=False)
        fig.tight_layout(rect=(0.0, 0.12, 1.0, 1.0))
        fig.canvas.draw()
        labels = [
            legend,
            *(text for ax in axes for text in (ax.title, ax.xaxis.label, ax.yaxis.label)),
        ]
        for ax in axes:
            for line in ax.lines:
                for label in labels:
                    assert (
                        not line.get_path()
                        .transformed(line.get_transform())
                        .intersects_bbox(label.get_window_extent(), filled=False)
                    )
        return fig

    validation_plot(figure, 'interior_struct_gas_pressure_runs')
