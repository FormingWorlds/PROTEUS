"""Unit tests for ``proteus.plot.cpl_observed``.

Covers ``bin_spectrum`` (inverse-variance weights, bin edges at constant
resolving power, invalid points), ``y_range``, ``plot_observed`` (no files, the
two panels with their legend, a missing geometry) and ``plot_observed_entry``.
The PandExo file readers are mocked; matplotlib draws for real on the Agg backend.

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

import proteus.plot.cpl_observed as obs_mod

matplotlib.use('Agg')

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _pandexo_table(
    wl_lo: float, wl_hi: float, n: int, depth: float, error: float, seed: int = 0
):
    """Build a PandExo output table: flat model depth, constant error, one seeded noisy draw [ppm]."""
    rng = np.random.default_rng(seed)
    wl = np.linspace(wl_lo, wl_hi, n)
    noisy = depth + error * rng.standard_normal(n)
    return pd.DataFrame(
        {'Wavelength/um': wl, 'Depth/ppm': depth, 'Error/ppm': error, 'Noisy/ppm': noisy}
    )


def _readers(monkeypatch, tables: dict):
    """Make the readers return ``tables[(kind, slug)]`` or raise FileNotFoundError."""

    def reader(kind):
        def read(outdir, source, slug):
            if (kind, slug) not in tables:
                raise FileNotFoundError(slug)
            return tables[(kind, slug)]

        return read

    monkeypatch.setattr(obs_mod, 'read_transit', reader('transit'))
    monkeypatch.setattr(obs_mod, 'read_eclipse', reader('eclipse'))


def _draw(monkeypatch, tmp_path, instruments, **kwargs):
    """Run ``plot_observed`` in ``tmp_path``; return the saved path and the open figure."""
    (tmp_path / 'plots').mkdir(exist_ok=True)
    kept = []
    monkeypatch.setattr(obs_mod.plt, 'close', kept.append)
    kwargs.setdefault('style', None)
    path = obs_mod.plot_observed(str(tmp_path), instruments, plot_format='png', **kwargs)
    return path, (kept[0] if kept else None)


def test_bin_spectrum_weights_points_by_inverse_variance():
    """Two points in one bin average with weights 1/error**2, not equally.

    Values 0 (error 1) and 10 (error 2) give (0 * 1 + 10 * 0.25) / 1.25 = 2 with
    error 1.25**-0.5. Discrimination: the plain mean would be 5.
    """
    w, v, e = obs_mod.bin_spectrum(
        np.array([1.0, 1.001]), np.array([0.0, 10.0]), np.array([1.0, 2.0]), resolution=10
    )

    assert len(w) == 1
    assert v[0] == pytest.approx(2.0, rel=1e-12)
    assert e[0] == pytest.approx(1.25**-0.5, rel=1e-12)
    assert abs(v[0] - 5.0) > 1.0


def test_bin_spectrum_edges_follow_the_resolving_power_and_errors_fall_as_root_n():
    """Bins are 1/R wide in log wavelength, and N equal errors bin to error / sqrt(N).

    At R = 10, 1.0 and 1.05 um share a bin (ln 1.05 * 10 = 0.49) and 1.2 um does
    not (ln 1.2 * 10 = 1.82). Four points of error 30 in one bin give 15, not 30.
    """
    w, v, e = obs_mod.bin_spectrum(
        np.array([1.0, 1.01, 1.03, 1.05, 1.2]),
        np.array([1.0, 1.0, 1.0, 1.0, 7.0]),
        np.full(5, 30.0),
        resolution=10,
    )

    assert len(w) == 2
    np.testing.assert_allclose(e, [15.0, 30.0], rtol=1e-12)
    np.testing.assert_allclose(v, [1.0, 7.0], rtol=1e-12)
    assert w[0] == pytest.approx(np.mean([1.0, 1.01, 1.03, 1.05]), rel=1e-12)


def test_bin_spectrum_skips_invalid_points_and_handles_empty_input():
    """NaN values and non-positive errors are dropped; nothing valid gives empty arrays."""
    w, v, e = obs_mod.bin_spectrum(
        np.array([1.0, 1.0, 1.0]), np.array([np.nan, 4.0, 9.0]), np.array([1.0, 0.0, 1.0]), 10
    )
    empty = obs_mod.bin_spectrum(np.array([1.0]), np.array([np.nan]), np.array([1.0]), 10)

    assert v.tolist() == [9.0]
    assert e.tolist() == [1.0]
    assert all(a.size == 0 for a in empty)


def test_y_range_ignores_points_with_large_errors_but_keeps_the_model():
    """A point with an error far above the median does not stretch the axis.

    Discrimination: including the 1000 ppm error bar would put the upper limit above
    1000; the range stays near the 100 +/- 10 ppm points and includes a model at 150.
    """
    noisy = np.array([100.0, 101.0, 99.0, 100.0, 50.0])
    error = np.array([10.0, 10.0, 10.0, 10.0, 1000.0])
    model = np.array([100.0, 150.0])
    lo, hi = obs_mod.y_range(noisy, error, model)

    assert hi < 200.0
    assert hi > 150.0
    assert 80.0 < lo < 90.0


def test_plot_observed_returns_none_without_files(monkeypatch, tmp_path):
    """Without any PandExo file no figure is drawn or saved."""
    _readers(monkeypatch, {})
    path, fig = _draw(monkeypatch, tmp_path, ['MIRI LRS'])

    assert path is None
    assert fig is None
    assert list((tmp_path / 'plots').iterdir()) == []


def test_plot_observed_draws_both_modes_binned_with_one_legend(monkeypatch, tmp_path):
    """Two modes give two panels, points binned at each mode's resolution, one legend.

    The legend names each mode with its display resolution and the number of
    occultations. Discrimination: G395H at R = 100 over 2.9 to 5.2 um has about
    ln(5.2 / 2.9) * 100 = 58 bins, far fewer than the 400 input points.
    """
    tables = {
        (kind, slug): _pandexo_table(lo, hi, 400, 2000.0 if kind == 'transit' else 50.0, 100.0)
        for kind in ('transit', 'eclipse')
        for slug, lo, hi in [('nirspec_g395h', 2.9, 5.2), ('miri_lrs', 5.0, 12.0)]
    }
    _readers(monkeypatch, tables)
    path, fig = _draw(monkeypatch, tmp_path, ['NIRSpec G395H', 'MIRI LRS'], n_occultations=2)

    assert path.endswith('plot_observed_profile.png')
    top, bottom = fig.axes
    labels = [t.get_text() for t in top.get_legend().get_texts()]
    assert labels == ['NIRSpec G395H (R = 100)', 'MIRI LRS (R = 50)']
    assert top.get_legend().get_title().get_text() == '2 transits and 2 eclipses'
    assert bottom.get_legend() is None
    g395h_points = top.containers[0].lines[0].get_xdata()
    assert 55 <= len(g395h_points) <= 60
    lo, hi = top.get_ylim()
    assert lo < 2000.0 < hi


def test_plot_observed_notes_a_missing_geometry(monkeypatch, tmp_path):
    """With only transit files the eclipse panel says so instead of staying blank."""
    _readers(
        monkeypatch, {('transit', 'miri_lrs'): _pandexo_table(5.0, 12.0, 200, 2000.0, 80.0)}
    )
    _, fig = _draw(monkeypatch, tmp_path, ['MIRI LRS'])

    top, bottom = fig.axes
    assert len(top.containers) == 1
    assert [t.get_text() for t in bottom.texts] == ['No simulated eclipse spectrum']


@pytest.mark.parametrize(
    'kinds, n, expected',
    [
        (('transit',), 1, '1 transit'),
        (('eclipse',), 3, '3 eclipses'),
        (('transit', 'eclipse'), 1, '1 transit and 1 eclipse'),
    ],
    ids=['one_transit_only', 'eclipses_only', 'one_of_each'],
)
def test_plot_observed_legend_names_only_the_simulated_kinds(
    monkeypatch, tmp_path, kinds, n, expected
):
    """With spectrum_type = 'transit' or 'eclipse' the legend title names only that kind,
    in the singular for one occultation."""
    tables = {(k, 'miri_lrs'): _pandexo_table(5.0, 12.0, 200, 2000.0, 80.0) for k in kinds}
    _readers(monkeypatch, tables)
    _, fig = _draw(monkeypatch, tmp_path, ['MIRI LRS'], n_occultations=n)

    title = fig.axes[0].get_legend().get_title().get_text()
    assert title == expected
    assert ('eclipse' in title) == ('eclipse' in kinds)
    assert ('transit' in title) == ('transit' in kinds)


def test_plot_observed_entry_draws_one_figure_per_source(monkeypatch):
    """The entry passes the configured modes and occultations, once per composition source."""
    calls = []
    monkeypatch.setattr(obs_mod, 'plot_observed', lambda *a, **k: calls.append((a, k)))
    handler = MagicMock()
    handler.directories = {'output': '/run'}
    handler.config.params.out.plot_fmt = 'png'
    handler.config.observe.pandexo.instruments = ('MIRI LRS',)
    handler.config.observe.pandexo.n_occultations = 3

    obs_mod.plot_observed_entry(handler)

    assert [k['source'] for _, k in calls] == list(obs_mod.OBS_SOURCES)
    assert calls[0][0] == ('/run', ['MIRI LRS'])
    assert calls[0][1]['n_occultations'] == 3


def test_scaled_fonts_shrink_every_text_size_of_the_style():
    """Each text size becomes ``scale`` times its style value, named sizes included.

    With font.size 20 and the tick labels at 'small' (0.833 of it), a scale of 0.5
    gives 10 and 8.33 pt; an unset legend title follows font.size.
    """
    rc = {
        'font.size': 20.0,
        'axes.labelsize': 'large',
        'xtick.labelsize': 'small',
        'legend.title_fontsize': None,
    }
    with matplotlib.rc_context(rc):
        sizes = obs_mod._scaled_fonts(0.5)

    assert sizes['font.size'] == pytest.approx(10.0)
    assert sizes['xtick.labelsize'] == pytest.approx(0.5 * 20.0 * 0.833, rel=1e-3)
    assert sizes['axes.labelsize'] == pytest.approx(0.5 * 20.0 * 1.2, rel=1e-3)
    assert sizes['legend.title_fontsize'] == pytest.approx(10.0)


def test_plot_observed_resolution_overrides_the_default_for_named_modes(monkeypatch, tmp_path):
    """A ``resolution`` entry rebins only the mode it names.

    MIRI LRS at R = 30 over 5 to 12 um has about ln(12 / 5) * 30 = 26 bins, against
    44 at the default R = 50; the legend shows the resolution used.
    """
    _readers(
        monkeypatch, {('transit', 'miri_lrs'): _pandexo_table(5.0, 12.0, 400, 2000.0, 80.0)}
    )
    _, fig = _draw(monkeypatch, tmp_path, ['MIRI LRS'], resolution={'MIRI LRS': 30})

    top = fig.axes[0]
    assert [t.get_text() for t in top.get_legend().get_texts()] == ['MIRI LRS (R = 30)']
    assert 25 <= len(top.containers[0].lines[0].get_xdata()) <= 28


def test_plot_observed_leaves_out_a_fully_saturated_mode(monkeypatch, tmp_path):
    """A mode whose errors are all NaN (saturated) is left out; the other mode still sets the axis.

    Discrimination: without the guard the saturated mode gets a legend entry, and when it
    is the only mode ``y_range`` takes ``np.min`` of an empty array and raises ValueError.
    """
    saturated = _pandexo_table(0.6, 5.3, 200, 2000.0, 80.0)
    saturated['Error/ppm'] = np.nan
    tables = {
        ('transit', 'nirspec_prism'): saturated,
        ('transit', 'miri_lrs'): _pandexo_table(5.0, 12.0, 200, 2000.0, 80.0),
    }
    _readers(monkeypatch, tables)
    path, fig = _draw(monkeypatch, tmp_path, ['NIRSpec Prism', 'MIRI LRS'])

    assert path.endswith('plot_observed_profile.png')
    top = fig.axes[0]
    labels = [t.get_text() for t in top.get_legend().get_texts()]
    assert labels == ['MIRI LRS (R = 50)']
    lo, hi = top.get_ylim()
    assert lo < 2000.0 < hi

    # With the saturated mode alone the panel says there is nothing to show.
    _readers(monkeypatch, {('transit', 'nirspec_prism'): saturated})
    _, fig_alone = _draw(monkeypatch, tmp_path, ['NIRSpec Prism'])
    texts = [t.get_text() for t in fig_alone.axes[0].texts]
    assert texts == ['No simulated transit spectrum']
