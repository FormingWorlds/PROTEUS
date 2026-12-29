"""Check the time grids, impact time and labels of tools/plot_remelt_tutorial.py."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import proteus_mpl
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.fixture
def histories(tmp_path, monkeypatch):
    """Write three histories with a common impact and different time grids."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'tools'))
    runs, expected = [], []
    for name, fraction, rows in (
        ('full', 1, [(9, 2600, 0.8), (17, 4000, 1), (39, 3900, 1)]),
        ('f03', 0.3, [(17, 4000, 0.8), (24, 3800, 0.77), (39, 3400, 0.72)]),
        ('f00', 0.0, [(17, 2300, 0.7), (39, 2200, 0.65)]),
    ):
        folder = tmp_path / name
        folder.mkdir()
        table = pd.DataFrame([(0, 3000, 0.9), *rows], columns=['Time', 'T_magma', 'Phi_global'])
        table['n_impacts_applied'] = (table.Time >= 17).astype(int)
        table['f_remelt'] = np.where(table.Time == 17, fraction, 0)
        if name == 'f03':
            # A blank field must not shift the temperature and melt columns.
            table.insert(1, 'T_surf', [3000, 4000, np.nan, 3400])
        table.to_csv(folder / 'runtime_helpfile.csv', sep='\t', index=False)
        runs.append(folder)
        expected.append(table)

    return runs, expected


@pytest.mark.parametrize('style', ['light', 'dark'])
def test_each_run_keeps_its_time_grid(tmp_path, histories, style, monkeypatch):
    """The full run samples 9 yr and the partial run samples 24 yr around the impact at 17 yr."""
    import _figure_geometry
    from plot_remelt_tutorial import make_figure

    from proteus.utils.plot import FADE_MID_GREY, style_neutral

    savefig = plt.Figure.savefig

    def save_with_curves(fig, *args, **kwargs):
        """Check both panels before the image leaves Matplotlib."""
        assert [len(ax.lines) for ax in fig.axes] == [4, 4]
        return savefig(fig, *args, **kwargs)

    monkeypatch.setattr(plt.Figure, 'savefig', save_with_curves)
    runs, expected = histories
    with plt.rc_context():
        proteus_mpl.use(style)
        make_figure(runs, tmp_path / 'impact.png')
        fig = plt.gcf()
        try:
            assert (tmp_path / 'impact.png').is_file()
            assert (tmp_path / 'impact.png').read_bytes().startswith(b'\x89PNG')
            temp, melt = fig.axes
            loc = plt.rcParams['axes.titlelocation']
            assert temp.get_title(loc=loc) == '(a) Top of the mantle'
            assert melt.get_title(loc=loc) == '(b) Whole mantle'
            assert len({line.get_color() for line in temp.lines[:-1]}) == 3
            assert [line.get_color() for line in temp.lines] == [
                line.get_color() for line in melt.lines
            ]
            for ax, key in ((temp, 'T_magma'), (melt, 'Phi_global')):
                assert [line.get_linestyle() for line in ax.lines] == ['-', '--', '-.', ':']
                assert ax.lines[-1].get_color() == style_neutral(FADE_MID_GREY)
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


@pytest.mark.parametrize(
    'case, message',
    [
        ('short', 'Expected three runs'),
        ('extra', 'Expected three runs'),
        ('swapped', 'f00: f_remelt=.*does not match Full'),
        ('partial instead of full', 'f03: f_remelt=.*does not match Full'),
        ('no impact', 'f00: expected one impact'),
        ('second impact', 'f00: expected one impact'),
        ('decreasing count', 'f00: expected one impact'),
        ('later impact', 'f00: expected the impact at 17'),
        ('full instead of partial', 'f03: f_remelt=.*does not match Partial'),
        ('none instead of partial', 'f03: f_remelt=.*does not match Partial'),
        ('partial instead of none', 'f00: f_remelt=.*does not match None'),
        ('missing temperature', 'f00: non-finite'),
        ('infinite melt fraction', 'f00: non-finite'),
        ('missing time', 'f00: non-finite'),
    ],
)
def test_incompatible_histories(tmp_path, histories, case, message):
    """Reject invalid histories before opening a figure or writing a file."""
    from plot_remelt_tutorial import make_figure

    runs, (_, partial, none) = histories
    if case == 'full instead of partial':
        partial.loc[1, 'f_remelt'] = 1
    elif case == 'none instead of partial':
        partial.loc[1, 'f_remelt'] = 0
    elif case == 'partial instead of none':
        none.loc[1, 'f_remelt'] = 0.3
    elif case == 'later impact':
        none.loc[1, 'Time'] = 18
    elif case == 'no impact':
        none['n_impacts_applied'] = 0
    elif case == 'second impact':
        none.loc[2, 'n_impacts_applied'] = 2
    elif case == 'decreasing count':
        none.loc[2, 'n_impacts_applied'] = 0
    elif case == 'missing temperature':
        none.loc[2, 'T_magma'] = np.nan
    elif case == 'infinite melt fraction':
        none.loc[2, 'Phi_global'] = np.inf
    elif case == 'missing time':
        none.loc[2, 'Time'] = np.nan
    for folder, table in zip(runs[1:], (partial, none), strict=True):
        table.to_csv(folder / 'runtime_helpfile.csv', sep='\t', index=False)
    if case == 'short':
        runs.pop()
    elif case == 'extra':
        runs.append(runs[0])
    elif case == 'swapped':
        runs.reverse()
    elif case == 'partial instead of full':
        runs[0] = runs[1]

    output = tmp_path / 'impact.png'
    before = plt.get_fignums()
    with pytest.raises(ValueError, match=message):
        make_figure(runs, output)
    assert not output.exists()
    assert plt.get_fignums() == before


def test_missing_fraction_column(tmp_path, histories):
    """A missing fraction column cannot identify the run without re-melt."""
    from plot_remelt_tutorial import make_figure

    runs, tables = histories
    tables[2].drop(columns='f_remelt').to_csv(
        runs[2] / 'runtime_helpfile.csv', sep='\t', index=False
    )
    output = tmp_path / 'impact.png'
    with pytest.raises(KeyError, match='f_remelt'):
        make_figure(runs, output)
    assert not output.exists()
