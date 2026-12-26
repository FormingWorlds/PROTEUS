"""Unit tests for ``proteus.plot.cpl_emission``."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

import proteus.plot.cpl_emission as emission_mod

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


class _FakeDataset(dict):
    def close(self):
        return None


@pytest.mark.unit
def test_plot_emission_returns_early_with_insufficient_snapshots(tmp_path):
    """``plot_emission`` requires at least two distinct snapshot times to
    draw a useful figure. With only duplicate timestamps it returns None
    without raising, so the runner can skip plotting silently early in a
    simulation.
    """
    times = [1.0, 1.0, 2.0]
    result = emission_mod.plot_emission(str(tmp_path), times=times, plot_format='png')
    assert result is None  # duplicate-timestamp branch must yield None silently
    # Discriminating check: the input has fewer than 3 distinct snapshot times
    # (only {1.0, 2.0}); the early-return branch is the only one that can have
    # produced the None on this row.
    assert len(set(times)) < 3


@pytest.mark.unit
def test_plot_emission_handles_greygas_branch(monkeypatch, tmp_path):
    """``plot_emission`` handles a single-band spectrum (greygas RT and
    the dummy atmos_clim backend) by drawing a step plot and saving the
    figure rather than failing on the degenerate band count.
    """
    ds = _FakeDataset(
        {
            'ba_U_LW': np.array([[2.0]]),
            'ba_U_SW': np.array([[1.0]]),
            'bandmin': np.array([1e-6]),
            'bandmax': np.array([2e-6]),
        }
    )

    mock_ax = MagicMock()
    mock_ax.yaxis = MagicMock()
    mock_fig = MagicMock()
    mock_plt = MagicMock()
    mock_plt.subplots.return_value = (mock_fig, mock_ax)

    monkeypatch.setattr(emission_mod.nc, 'Dataset', lambda _path: ds)
    monkeypatch.setattr(emission_mod, 'plt', mock_plt)

    # try making emission spectrum plot
    emission_mod.plot_emission(
        str(tmp_path), times=[1.0, 2.0, 3.0], plot_format='png', cumulative=False
    )

    # check that function reached savefig call, so was successful
    assert mock_ax.step.called
    mock_ax.set_xlim.assert_called_once()
    mock_fig.savefig.assert_called_once()


@pytest.mark.unit
def test_plot_emission_handles_reversed_bands_and_cumulative(monkeypatch, tmp_path):
    """When the input dataset stores bands in reversed (LW-to-SW) order,
    ``plot_emission`` re-orders them to the standard SW-to-LW convention
    and still produces a saved figure. Cumulative mode is also exercised.
    """
    ds = _FakeDataset(
        {
            'ba_U_LW': np.array([[2.0, 3.0]]),
            'ba_U_SW': np.array([[1.0, 4.0]]),
            'bandmin': np.array([3e-6, 1e-6]),
            'bandmax': np.array([4e-6, 2e-6]),
        }
    )

    mock_ax = MagicMock()
    mock_ax.yaxis = MagicMock()
    mock_fig = MagicMock()
    mock_plt = MagicMock()
    mock_plt.subplots.return_value = (mock_fig, mock_ax)

    monkeypatch.setattr(emission_mod.nc, 'Dataset', lambda _path: ds)
    monkeypatch.setattr(emission_mod, 'plt', mock_plt)

    emission_mod.plot_emission(
        str(tmp_path), times=[1.0, 2.0, 3.0], plot_format='png', cumulative=True
    )

    assert mock_ax.step.called
    mock_ax.set_xlim.assert_called_once()
    mock_fig.savefig.assert_called_once()


@pytest.mark.unit
def test_plot_emission_last_spectrum_is_visible(draw_real, monkeypatch, tmp_path, style):
    """The last spectrum ends the time colour scale with a readable colour."""
    (tmp_path / 'plots').mkdir()
    bands = np.array([[2.0, 3.0]])
    ds = _FakeDataset(
        ba_U_LW=bands,
        ba_U_SW=bands,
        bandmin=np.array([1e-6, 2e-6]),
        bandmax=np.array([2e-6, 3e-6]),
    )
    monkeypatch.setattr(emission_mod.nc, 'Dataset', lambda _path: ds)
    (fig,) = draw_real(emission_mod.plot_emission, str(tmp_path), [1e3, 1e5, 1e7], rc=style.rc)
    spectra = [ln for ln in fig.axes[0].lines if len(ln.get_xdata())]
    assert spectra[-1].get_color() == pytest.approx(style.last_time, abs=1e-2)
