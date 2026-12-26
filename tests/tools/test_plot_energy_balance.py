"""Check the heat balance against the coupler output."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from proteus.utils.coupler import _populate_energy_residual

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import plot_energy_balance as energy  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def test_balance_uses_cumulative_heat(tmp_path, monkeypatch):
    """The curves give the stored fraction with a divisor of at least 1 J."""
    rows = []
    for state, heat, prediction in [(100, 0, 0), (111, 0.5, 0.25), (150, -4.5, -3.25)]:
        row = dict.fromkeys(energy._REQUIRED, 1.0)
        row.update(
            Time=len(rows),
            E_state_cons_J=state,
            step_dE_state_heat_J=heat,
            step_dE_Q_radio_J=prediction,
        )
        _populate_energy_residual(pd.DataFrame(rows), row)
        rows.append(row)
    data = pd.DataFrame(rows)
    np.testing.assert_array_equal(data.E_residual_cons_frac, [0.0, 0.25, -0.25])
    figures = []
    monkeypatch.setattr(plt.Figure, 'savefig', lambda fig, *a, **kw: figures.append(fig))
    energy._plot_balance(data, str(tmp_path / 'balance.pdf'), 'test')
    top, mid, _ = figures[0].axes
    assert top.get_ylabel() == 'Cumulative heat [J]'
    np.testing.assert_array_equal(top.lines[0].get_ydata(), [0.0, 0.5, -4.0])
    np.testing.assert_array_equal(top.lines[1].get_ydata(), [0.0, 0.25, -3.0])
    np.testing.assert_array_equal(mid.lines[0].get_ydata(), data.E_residual_cons_frac)
    assert 'heat' in mid.get_ylabel() and 'max' in mid.get_ylabel()


def test_missing_heat_column(tmp_path):
    """A file with only the enthalpy cannot supply the plotted heat."""
    data = pd.DataFrame([dict.fromkeys(energy._REQUIRED, 1.0)])
    data = data.drop(columns='E_state_heat_cons_J', errors='ignore')
    data.to_csv(tmp_path / 'runtime_helpfile.csv', sep=' ', index=False)
    with pytest.raises(KeyError, match='E_state_heat_cons_J') as exc:
        energy._load(tmp_path)
    assert 'E_state_cons_J' not in str(exc.value)
