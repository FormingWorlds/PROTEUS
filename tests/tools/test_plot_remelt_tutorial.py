"""Check the time grids, impact time and labels of tools/plot_remelt_tutorial.py."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import proteus_mpl
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.parametrize('style', ['light', 'dark'])
def test_each_run_keeps_its_time_grid(tmp_path, monkeypatch, style):
    """The partial run takes an extra step after the impact at 17 yr."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'tools'))
    import _figure_geometry
    from plot_remelt_tutorial import make_figure

    runs, expected = [], []
    for name, fraction, rows in (
        ('full', 1, [(17, 4000, 1), (39, 3900, 1)]),
        ('f03', 0.3, [(17, 4000, 0.8), (24, 3800, 0.77), (39, 3400, 0.72)]),
        ('f00', 0, [(17, 2300, 0.7), (39, 2200, 0.65)]),
    ):
        folder = tmp_path / name
        folder.mkdir()
        table = pd.DataFrame([(0, 3000, 0.9), *rows], columns=['Time', 'T_magma', 'Phi_global'])
        table['f_remelt'] = np.where(table.Time == 17, fraction, 0)
        if name == 'f03':
            table.insert(1, 'T_surf', [3000, 4000, np.nan, 3400])
        table.to_csv(folder / 'runtime_helpfile.csv', sep='\t', index=False)
        runs.append(folder)
        expected.append(table)

    with plt.rc_context():
        proteus_mpl.use(style)
        make_figure(runs, tmp_path / 'impact.png')
        fig = plt.gcf()
        try:
            temp, melt = fig.axes
            for ax, key in ((temp, 'T_magma'), (melt, 'Phi_global')):
                assert ax.get_xlabel() == 'Time (yr)'
                for line, table in zip(ax.lines[:-1], expected, strict=True):
                    np.testing.assert_array_equal(line.get_xdata(), table['Time'])
                    np.testing.assert_array_equal(line.get_ydata(), table[key])
                np.testing.assert_array_equal(ax.lines[-1].get_xdata(), [17, 17])
            assert temp.get_ylabel() == 'Temperature (K)'
            assert melt.get_ylabel() == 'Liquid fraction'
            assert [t.get_text() for t in fig.legends[0].texts] == ['Full', 'Partial', 'None']
            geometry = _figure_geometry.measure(fig)
            assert not geometry['cut_off'] and not geometry['covered']
            assert fig.legends[0].get_window_extent().y1 < min(ax.bbox.y0 for ax in fig.axes)
        finally:
            plt.close(fig)
