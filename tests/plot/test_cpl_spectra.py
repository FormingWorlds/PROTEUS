"""Unit tests for ``proteus.plot.cpl_spectra``.

Covers ``plot_spectra`` (both-files-missing skip, single-file fallbacks, the
three-panel layout, the y range taken from the plotted wavelengths, the per-gas
contributions and their styles) and ``plot_spectra_entry``. The spectrum readers
are mocked; matplotlib draws for real on the Agg backend.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

from unittest.mock import MagicMock

import matplotlib
import numpy as np
import pandas as pd
import pytest

import proteus.plot.cpl_spectra as spectra_mod

matplotlib.use('Agg')

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _spectrum(wl, removed: dict[str, float] | None = None, far_ir: float = 0.0) -> pd.DataFrame:
    """Build a spectrum table in the output format of ``observe``.

    The baseline is ``None/ppm``; each entry of ``removed`` adds a column
    ``<gas>_removed/ppm`` that lies that many ppm below the baseline. ``far_ir``
    is added to the baseline past 30 um, outside the default plot range.
    """
    wl = np.asarray(wl, dtype=float)
    base = 100.0 + 50.0 * np.sin(2 * np.pi * np.log(wl)) + np.where(wl > 30.0, far_ir, 0.0)
    df = pd.DataFrame({'Wavelength/um': wl, 'None/ppm': base})
    for gas, drop in (removed or {}).items():
        df[f'{gas}_removed/ppm'] = base - drop
    return df


def _readers(monkeypatch, transit=None, eclipse=None):
    """Make the readers return the given tables, or raise FileNotFoundError for None."""
    for name, df in [('read_transit', transit), ('read_eclipse', eclipse)]:
        mock = (
            MagicMock(return_value=df)
            if df is not None
            else MagicMock(side_effect=FileNotFoundError())
        )
        monkeypatch.setattr(spectra_mod, name, mock)


def _draw(monkeypatch, tmp_path, **kwargs):
    """Run ``plot_spectra`` in ``tmp_path``; return the saved path and the open figure."""
    (tmp_path / 'plots').mkdir(exist_ok=True)
    kept = []
    monkeypatch.setattr(spectra_mod.plt, 'close', kept.append)
    kwargs.setdefault('style', None)
    path = spectra_mod.plot_spectra(output_dir=str(tmp_path), plot_format='png', **kwargs)
    return path, (kept[0] if kept else None)


WL = np.logspace(np.log10(0.3), np.log10(100.0), 400)


# ---------------------------------------------------------------------------
# plot_spectra
# ---------------------------------------------------------------------------


def test_plot_spectra_returns_early_when_both_files_absent(monkeypatch, tmp_path):
    """Without a transit and an eclipse file no figure is drawn or saved.

    Discrimination: the function returns None and the plots folder stays empty.
    """
    _readers(monkeypatch)
    path, fig = _draw(monkeypatch, tmp_path)

    assert path is None
    assert fig is None
    assert list((tmp_path / 'plots').iterdir()) == []


def test_plot_spectra_draws_three_panels_and_saves_under_the_source_name(monkeypatch, tmp_path):
    """Transit and eclipse give three stacked panels and one file named after the source.

    The top two panels carry only the full-atmosphere spectrum, drawn in the
    neutral colour of the style; the gases appear only in the bottom panel.
    """
    df = _spectrum(WL, {'H2O': 30.0, 'CO2': 5.0})
    _readers(monkeypatch, transit=df, eclipse=df)
    path, fig = _draw(monkeypatch, tmp_path, source='offchem')

    assert path.endswith('plot_spectra_offchem.png')
    assert (tmp_path / 'plots' / 'plot_spectra_offchem.png').is_file()
    axs = fig.axes
    assert len(axs) == 3
    assert [len(ax.lines) for ax in axs[:2]] == [1, 1]
    neutral = spectra_mod.style_neutral()
    assert matplotlib.colors.to_rgb(axs[0].lines[0].get_color()) == pytest.approx(neutral)
    labels = [t.get_text() for t in axs[2].get_legend().get_texts()]
    assert labels == ['H$_2$O', 'CO$_2$']


def test_plot_spectra_y_range_follows_the_plotted_wavelengths(monkeypatch, tmp_path):
    """Each panel scales its y axis to the data between wlmin and wlmax.

    The baseline rises by 1e6 ppm past 30 um, outside the default 0.5 to 20 um.
    Discrimination: autoscaling over the whole table would put the upper limit
    near 1e6 ppm; the drawn range stays below 200 ppm and needs no offset text.
    """
    df = _spectrum(WL, {'H2O': 30.0}, far_ir=1.0e6)
    _readers(monkeypatch, transit=df, eclipse=df)
    _, fig = _draw(monkeypatch, tmp_path)
    fig.canvas.draw()

    for ax in fig.axes[:2]:
        lo, hi = ax.get_ylim()
        assert 40.0 < lo < 60.0
        assert 140.0 < hi < 200.0
        assert ax.yaxis.get_offset_text().get_text() == ''
    xdata = fig.axes[0].lines[0].get_xdata()
    assert xdata.min() >= 0.5
    assert xdata.max() <= 20.0


def test_plot_spectra_contributions_are_full_minus_removed_and_ordered(monkeypatch, tmp_path):
    """The bottom panel shows the full depth minus the depth without each gas.

    Gases sit at 5, 30 and -8 ppm (a gas whose removal deepens the transit, as a
    heavy gas does through the scale height). Discrimination: plotting the removed
    spectrum itself would give values near 100 ppm; the order follows the largest
    absolute contribution, so the negative gas comes before the 5 ppm one.
    """
    df = _spectrum(WL, {'CO2': 5.0, 'H2O': 30.0, 'N2': -8.0})
    _readers(monkeypatch, transit=df)
    _, fig = _draw(monkeypatch, tmp_path)

    ax = fig.axes[2]
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ['H$_2$O', 'N$_2$', 'CO$_2$']
    gas_lines = [line for line in ax.lines if line.get_label() in labels]
    for line, expected in zip(gas_lines, [30.0, -8.0, 5.0]):
        np.testing.assert_allclose(line.get_ydata(), expected, rtol=1e-12)
    assert 'transit' in ax.get_ylabel().lower()


def test_plot_spectra_without_transit_uses_the_eclipse_for_contributions(monkeypatch, tmp_path):
    """Without a transit file the top panel says so and the gas panel uses the eclipse.

    Discrimination: the top panel has no line, and the bottom label names the eclipse.
    """
    _readers(monkeypatch, eclipse=_spectrum(WL, {'H2O': 3.0}))
    _, fig = _draw(monkeypatch, tmp_path)

    top, _, bottom = fig.axes
    assert len(top.lines) == 0
    assert [t.get_text() for t in top.texts] == ['No transit spectrum']
    assert 'eclipse' in bottom.get_ylabel().lower()
    assert len(bottom.get_legend().get_texts()) == 1


def test_plot_spectra_without_removed_columns_notes_the_empty_gas_panel(monkeypatch, tmp_path):
    """A table with only the baseline leaves the gas panel empty with a note, not a crash."""
    _readers(monkeypatch, transit=_spectrum(WL))
    _, fig = _draw(monkeypatch, tmp_path)

    bottom = fig.axes[2]
    assert bottom.get_legend() is None
    assert [t.get_text() for t in bottom.texts] == ['No spectra with a gas removed']
    assert len(fig.axes[0].lines) == 1


def test_gas_styles_use_the_fixed_colour_of_each_gas_for_the_background():
    """A gas in GAS_COLOURS keeps its colour whatever its rank, light or dark per background.

    Discrimination: H2O is blue (ocean on light, azure on dark) even when it is not
    first, and the dark value differs from the light one.
    """
    light = {'text.color': 'black', 'axes.facecolor': 'white'}
    dark = {'text.color': 'white', 'axes.facecolor': 'black'}
    with matplotlib.rc_context(light):
        on_light = dict(zip(['CO2', 'H2O'], spectra_mod._gas_styles(['CO2', 'H2O'])))
    with matplotlib.rc_context(dark):
        on_dark = dict(zip(['CO2', 'H2O'], spectra_mod._gas_styles(['CO2', 'H2O'])))

    to_rgb = matplotlib.colors.to_rgb
    assert on_light['H2O'] == (to_rgb('#1B6FA8'), '-')
    assert on_dark['H2O'] == (to_rgb('#4FA3D9'), '-')
    assert on_light['CO2'][0] == to_rgb('#E23D28')
    assert on_light['H2O'][0][2] > on_light['H2O'][0][0]


def test_gas_styles_give_unknown_gases_free_hues_then_dashes():
    """Gases without a fixed colour take cycle hues that are neither neutral nor in use.

    With the cycle black, red, blue and H2O drawn in its fixed blue, three unknown
    gases get red and blue dashed, then red dotted: black is the neutral of the
    style, and blue differs enough from the H2O colour to stay available.
    """
    rc = {
        'axes.prop_cycle': matplotlib.cycler(color=['black', 'red', 'blue']),
        'text.color': 'black',
        'axes.facecolor': 'white',
    }
    with matplotlib.rc_context(rc):
        styles = spectra_mod._gas_styles(['H2O', 'Xa', 'Xb', 'Xc'])

    assert styles[0] == (matplotlib.colors.to_rgb('#1B6FA8'), '-')
    assert styles[1:] == [
        ((1.0, 0.0, 0.0), '--'),
        ((0.0, 0.0, 1.0), '--'),
        ((1.0, 0.0, 0.0), ':'),
    ]
    assert spectra_mod._gas_styles([]) == []


def test_spectra_style_applies_proteus_mpl_and_restores_the_settings():
    """The style context draws in proteus-mpl when installed and restores matplotlib after.

    None keeps the active style. Discrimination: the proteus-mpl light background is
    the Paper colour, not the white of the default style.
    """
    pytest.importorskip('proteus_mpl')
    before = matplotlib.rcParams['axes.facecolor']
    with spectra_mod._spectra_style('light'):
        inside = matplotlib.colors.to_hex(matplotlib.rcParams['axes.facecolor'])
    with spectra_mod._spectra_style(None):
        kept = matplotlib.rcParams['axes.facecolor']

    assert inside.lower() == '#f2f5f7'
    assert matplotlib.rcParams['axes.facecolor'] == before
    assert kept == before


def test_spectra_style_without_proteus_mpl_keeps_the_active_style(monkeypatch, caplog):
    """Without proteus-mpl the plot is drawn in the active style and the fall-back is logged."""
    monkeypatch.setitem(__import__('sys').modules, 'proteus_mpl', None)
    before = matplotlib.rcParams['axes.facecolor']
    with caplog.at_level('INFO'), spectra_mod._spectra_style('dark'):
        inside = matplotlib.rcParams['axes.facecolor']

    assert inside == before
    assert 'proteus-mpl is not installed' in caplog.text


# ---------------------------------------------------------------------------
# plot_spectra_entry: wrapper
# ---------------------------------------------------------------------------


def test_plot_spectra_entry_forwards_handler_attributes(monkeypatch):
    """The entry wrapper extracts output dir + plot_fmt from the handler
    and forwards them to plot_spectra. A regression that dropped the
    plot_format would default to 'pdf' instead of the configured value.
    """
    captured = {}

    def fake_plot(
        output_dir, plot_format='pdf', wlmin=0.5, wlmax=20.0, source='profile', style='light'
    ):
        captured['output_dir'] = output_dir
        captured['plot_format'] = plot_format

    monkeypatch.setattr(spectra_mod, 'plot_spectra', fake_plot)

    handler = MagicMock()
    handler.directories = {'output': '/some/output/dir'}
    handler.config.params.out.plot_fmt = 'png'

    spectra_mod.plot_spectra_entry(handler)

    assert captured['output_dir'] == '/some/output/dir'
    assert captured['plot_format'] == 'png'
