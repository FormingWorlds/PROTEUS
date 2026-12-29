"""Unit tests for ``proteus.plot.cpl_global``.

Covers the early-return guard and the entry-wrapper dispatch for
``plot_global``. The full plot path uses ~25 hf columns (gas_list +
fluxes + temperatures + radii) and is exercised by integration tests
in nightly tier; this unit test scope is the lightweight branches.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import importlib
from unittest.mock import MagicMock

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

import proteus.plot.cpl_global as global_mod

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _install_mock_plt(monkeypatch):
    mock_plt = MagicMock()
    mock_fig = MagicMock()
    mock_plt.subplots.return_value = (mock_fig, MagicMock())
    monkeypatch.setattr(global_mod, 'plt', mock_plt)
    return mock_plt, mock_fig


def _make_config():
    cfg = MagicMock()
    cfg.orbit.s0_factor = 0.375
    cfg.orbit.zenith_angle = 48.2
    cfg.params.out.plot_fmt = 'pdf'
    # Must be a real number, not a MagicMock: the x-axis label formats it
    # with ':g', which raises TypeError on a mock.
    cfg.star.age_ini = 4.5
    return cfg


def test_plot_global_returns_early_when_max_time_below_three(monkeypatch, tmp_path):
    """A helpfile whose maximum Time is < 3 yr triggers the early-return
    log message and the function returns without creating a figure.
    Discrimination: subplots not called.
    """
    mock_plt, _ = _install_mock_plt(monkeypatch)
    hf = pd.DataFrame({'Time': np.linspace(0.1, 2.5, 5)})

    global_mod.plot_global(hf, str(tmp_path), config=_make_config())

    assert mock_plt.subplots.call_count == 0
    assert mock_plt.savefig.call_count == 0


def test_plot_global_entry_invokes_plot_global_twice_for_log_and_linear_axes(
    monkeypatch, tmp_path
):
    """The entry wrapper reads runtime_helpfile.csv and calls plot_global
    twice, once with logt=True and once with logt=False. A regression
    that dropped the second call would lose the linear-time variant.
    Discrimination: two calls, with logt values [True, False] in order.
    """
    captured_calls = []

    def fake_plot(hf_all, output_dir, config, logt=True, tmin=1e3):
        captured_calls.append({'logt': logt, 'output_dir': output_dir, 'config': config})

    monkeypatch.setattr(global_mod, 'plot_global', fake_plot)
    monkeypatch.setattr(
        pd, 'read_csv', lambda *_a, **_kw: pd.DataFrame({'Time': np.linspace(1, 1e8, 5)})
    )

    handler = MagicMock()
    handler.directories = {'output': str(tmp_path)}
    handler.config = _make_config()

    global_mod.plot_global_entry(handler)

    # Discrimination: exactly two calls in [True, False] order
    assert len(captured_calls) == 2
    assert captured_calls[0]['logt'] is True
    assert captured_calls[1]['logt'] is False
    assert captured_calls[0]['output_dir'] == str(tmp_path)
    assert captured_calls[0]['config'] is handler.config


def _full_helpfile(n=8, n_gases=1):
    """A synthetic runtime_helpfile.csv with every column ``plot_global``
    reads. The first ``n_gases`` gases are present (vmr >= 1e-10), each at
    its own level, so the per-volatile branch is exercised; the others sit
    below the presence threshold.
    """
    from proteus.utils.constants import gas_list

    time = np.logspace(2, 8, n)
    base = {
        'Time': time,
        'F_ins': np.full(n, 1366.0),
        'albedo_pl': np.full(n, 0.3),
        'F_radio': np.linspace(0.01, 0.1, n),
        'F_tidal': np.linspace(0.0, 0.05, n),
        'F_int': np.linspace(120.0, 50.0, n),
        'F_atm': np.linspace(115.0, 48.0, n),
        'F_olr': np.linspace(250.0, 240.0, n),
        'T_surf': np.linspace(3000.0, 1500.0, n),
        'T_magma': np.linspace(3200.0, 1800.0, n),
        'RF_depth': np.linspace(0.0, 0.4, n),
        'Phi_global': np.linspace(1.0, 0.0, n),
        'P_surf': np.linspace(300.0, 100.0, n),
    }
    for i, vol in enumerate(gas_list):
        is_present = i < n_gases
        base[f'{vol}_vmr'] = np.full(n, 0.5 if is_present else 1e-12)
        base[f'{vol}_bar'] = np.full(n, 50.0 / 2**i if is_present else 0.0)
        base[f'{vol}_mol_atm'] = np.full(n, 1.0e22 if is_present else 0.0)
        base[f'{vol}_mol_total'] = np.full(n, (2.0 + i) * 1.0e22 if is_present else 0.0)
    return pd.DataFrame(base)


def test_plot_global_writes_log_axes_figure(monkeypatch, tmp_path):
    """With a full helpfile, ``plot_global`` reaches savefig. Discrimination:
    the log-axis branch sets xscale='log' on every panel via ax.set_xscale;
    the saved filename includes ``_log`` and the configured plot format.
    """
    mock_plt, fig = _install_mock_plt(monkeypatch)
    # subplots returns (fig, 2D-array-of-axes); build a real ndarray of
    # MagicMock axes that supports [i][j] indexing.
    axes = np.empty((3, 2), dtype=object)
    for i in range(3):
        for j in range(2):
            axes[i, j] = MagicMock()
    mock_plt.subplots.return_value = (fig, axes)
    (tmp_path / 'plots').mkdir()

    config = _make_config()
    config.interior_struct = MagicMock()
    config.interior_struct.core_frac = 0.325
    config.params.out.plot_fmt = 'pdf'

    global_mod.plot_global(_full_helpfile(), str(tmp_path), config, logt=True)

    assert fig.savefig.call_count == 1
    saved_path = fig.savefig.call_args.args[0]
    assert saved_path.endswith('plot_global_log.pdf')
    # Discriminator: every panel had xscale set to 'log' in the logt
    # branch. ax_tl is axes[0,0]; check it received set_xscale('log').
    axes[0, 0].set_xscale.assert_any_call('log')


def test_plot_global_writes_linear_axes_figure(monkeypatch, tmp_path):
    """``logt=False`` skips the log-xscale loop and saves with ``_lin``
    in the filename. Discrimination: set_xscale is not called with
    'log' on the top-left axis.
    """
    mock_plt, fig = _install_mock_plt(monkeypatch)
    axes = np.empty((3, 2), dtype=object)
    for i in range(3):
        for j in range(2):
            axes[i, j] = MagicMock()
    mock_plt.subplots.return_value = (fig, axes)
    (tmp_path / 'plots').mkdir()

    config = _make_config()
    config.interior_struct = MagicMock()
    config.interior_struct.core_frac = 0.325
    config.star.age_ini = 4.5
    config.params.out.plot_fmt = 'png'

    global_mod.plot_global(_full_helpfile(), str(tmp_path), config, logt=False)

    saved_path = fig.savefig.call_args.args[0]
    assert saved_path.endswith('plot_global_lin.png')
    # Discriminator: the top-left axis never receives set_xscale('log');
    # it still receives set_yscale('symlog', ...) which lives outside
    # the logt block.
    log_calls = [
        c for c in axes[0, 0].set_xscale.call_args_list if c.args and c.args[0] == 'log'
    ]
    assert log_calls == []


def test_plot_global_takes_its_neutral_colours_from_the_style(draw_real, tmp_path, style):
    """On real axes the total pressure line has the text colour of the style, the
    net atmosphere flux, surface temperature and melt fraction curves its dark
    grey: black and '#444444' in the default style."""
    (tmp_path / 'plots').mkdir()
    config = _make_config()
    config.interior_struct.core_frac = 0.325

    (fig,) = draw_real(
        global_mod.plot_global, _full_helpfile(), str(tmp_path), config, rc=style.rc
    )

    panel = {ax.get_title(loc='left')[:3]: ax for ax in fig.axes}
    assert sorted(panel) == ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']
    line = {ln.get_label(): ln for ax in fig.axes for ln in ax.lines}
    assert to_rgb(line['Total'].get_color()) == pytest.approx(to_rgb(style.text))
    curves = [line['Net (atm.)'], line['Melt fraction'], panel['(c)'].lines[1]]
    for curve in curves:
        assert to_rgb(curve.get_color()) == pytest.approx(to_rgb(style.dark_grey))
    for ax in fig.axes:
        assert to_rgb(ax._left_title.get_color()) == pytest.approx(to_rgb(style.text))
    # Module and species colours do not follow the style.
    assert to_rgb(panel['(c)'].lines[0].get_color()) == pytest.approx(to_rgb('#ff7f0e'))


def test_plot_global_keeps_a_big_gas_legend_below_its_panel(draw_real, tmp_path):
    """The legend of 13 gases is taller than a panel, so it hangs below the panel at its right
    edge, while the legends of the fluxes and the mantle stay inside their panels."""
    (tmp_path / 'plots').mkdir()
    config = _make_config()
    config.interior_struct.core_frac = 0.325
    config.params.out.plot_fmt = 'png'
    (fig,) = draw_real(
        global_mod.plot_global, _full_helpfile(n_gases=13), str(tmp_path), config
    )
    renderer = fig.canvas.get_renderer()
    flux, mantle, gas = (fig.axes[i] for i in (0, 4, 5))
    box = gas.get_legend().get_window_extent(renderer)
    assert (len(gas.get_legend().get_texts()), gas.get_legend()._ncols) == (13, 3)
    assert box.y1 < gas.bbox.y0
    assert box.x1 == pytest.approx(gas.bbox.x1, abs=10)
    for ax in (flux, mantle):
        inside = ax.get_legend().get_window_extent(renderer)
        assert ax.bbox.x0 <= inside.x0 < inside.x1 <= ax.bbox.x1
        assert ax.bbox.y0 <= inside.y0 < inside.y1 <= ax.bbox.y1


@pytest.mark.parametrize(('n_gases', 'panels'), [(1, 'aef'), (12, 'aef'), (13, 'ae')])
def test_each_legend_inside_a_panel_moves(draw_real, tmp_path, monkeypatch, n_gases, panels):
    """The legends of the fluxes (a), the mantle (e) and up to 12 gases (f) move off the curves,
    after the final spacing of the panels is set. The legend of 13 gases stays below its panel."""
    place, moved = global_mod.move_legend_off_curves, []

    def move(ax):
        """Note the panel and the column spacing at the call, then place the legend."""
        moved.append((ax, ax.figure.subplotpars.wspace))
        place(ax)

    monkeypatch.setattr(global_mod, 'move_legend_off_curves', move)
    (tmp_path / 'plots').mkdir()
    config = _make_config()
    config.interior_struct.core_frac = 0.325
    config.params.out.plot_fmt = 'png'
    (fig,) = draw_real(
        global_mod.plot_global, _full_helpfile(n_gases=n_gases), str(tmp_path), config
    )
    assert len(fig.axes[5].get_legend().get_texts()) == n_gases
    assert moved == [(fig.axes['abcdef'.index(panel)], 0.05) for panel in panels]


# Font sizes of a presentation style, larger than the matplotlib defaults.
_LARGE_FONTS = {'font.size': 14.5, 'axes.labelsize': 18, 'legend.fontsize': 14.5}


@pytest.mark.parametrize('logt', [True, False], ids=['log_time', 'linear_time'])
@pytest.mark.parametrize('rc', [None, _LARGE_FONTS], ids=['default_fonts', 'large_fonts'])
@pytest.mark.parametrize('n_gases', [1, 6, 7], ids=['one_gas', 'six_gases', 'seven_gases'])
def test_plot_global_text_boxes_do_not_collide(draw_real, tmp_path, logt, rc, n_gases):
    """Text geometry of the drawn figure, for both time axes, two font sizes and
    1, 6 and 7 gases (the gas legend has 1 column up to 6 gases). No tick labels of
    different panels intersect and none lies in a data area; only the x tick labels
    at the inner column edges are turned; each panel label is outside every data
    area and clear of every legend, tick label and other panel label; no two axis
    labels intersect; the y label of the top row is no taller than its panel; and
    each legend lies on no more curves than its best place needs."""
    (tmp_path / 'plots').mkdir()
    config = _make_config()
    config.interior_struct.core_frac = 0.325
    config.params.out.plot_fmt = 'png'

    (fig,) = draw_real(
        global_mod.plot_global,
        _full_helpfile(n_gases=n_gases),
        str(tmp_path),
        config,
        logt=logt,
        rc=rc,
    )
    # Measure the figure as savefig draws it.
    fig.set_dpi(200)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    ticks = []
    for i, ax in enumerate(fig.axes):
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            for tick in axis.get_major_ticks():
                if not min(lim) <= tick.get_loc() <= max(lim):
                    continue
                for label in (tick.label1, tick.label2):
                    if label.get_visible() and label.get_text():
                        ticks.append((i, label.get_text(), label.get_window_extent(renderer)))
    # Guard: the labels were found, so an empty list of collisions means something.
    assert len({i for i, _, _ in ticks}) == 6
    legends = [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    assert len(legends) == 3
    assert legends[2]._ncols == (1 if n_gases <= 6 else 2)
    titles = [ax._left_title for ax in fig.axes]
    boxes = [t.get_window_extent(renderer) for t in titles]
    top_left = fig.axes[0]
    under = [
        sum(
            line.get_transform()
            .transform_path(line.get_path())
            .intersects_bbox(ax.get_legend().get_window_extent(renderer), filled=False)
            for line in ax.lines
        )
        for ax in (fig.axes[0], fig.axes[4], fig.axes[5])
    ]
    # Curves under each legend at its best place: in log time the curves of the mantle leave no
    # free place, and 1 of the 6 horizontal gas curves stays under the 1-column gas legend.
    bounds = (0, 1 if logt else 0, 1 if n_gases == 6 else 0)
    # Alignment of every x tick label in view of the bottom row, left to right.
    aligned = [
        [
            label.get_horizontalalignment()
            for label in ax.get_xticklabels()
            if min(ax.get_xlim()) <= label.get_position()[0] <= max(ax.get_xlim())
        ]
        for ax in (fig.axes[4], fig.axes[5])
    ]
    tick_boxes = [box for _, _, box in ticks]
    label_boxes = [
        axis.label.get_window_extent(renderer)
        for ax in fig.axes
        for axis in (ax.xaxis, ax.yaxis)
        if axis.label.get_text()
    ]

    found = {
        'panel labels': [t.get_text()[:3] for t in titles],
        'tick labels that intersect': [
            (a[1], b[1])
            for n, a in enumerate(ticks)
            for b in ticks[n + 1 :]
            if a[0] != b[0] and a[2].overlaps(b[2])
        ],
        'x label alignments that differ from the centre': [
            (col, n - len(row), ha)
            for col, row in enumerate(aligned)
            for n, ha in enumerate(row)
            if ha != 'center'
        ],
        'panel labels on a tick label or on each other': sum(
            a.overlaps(b) for n, a in enumerate(boxes) for b in boxes[n + 1 :] + tick_boxes
        ),
        'panel labels in a data area': sum(
            b.overlaps(ax.bbox) for b in boxes for ax in fig.axes
        ),
        'tick labels in a data area': sum(
            b.overlaps(ax.bbox) for b in tick_boxes for ax in fig.axes
        ),
        'axis labels on each other': sum(
            a.overlaps(b) for n, a in enumerate(label_boxes) for b in label_boxes[n + 1 :]
        ),
        'panel labels under a legend': sum(
            b.overlaps(leg.get_window_extent(renderer)) for b in boxes for leg in legends
        ),
        'top y label taller than its panel': bool(
            top_left.yaxis.label.get_window_extent(renderer).height > top_left.bbox.height
        ),
        'legends on more curves than their best place needs': [
            (n, bound) for n, bound in zip(under, bounds) if n > bound
        ],
    }
    assert found == {
        'panel labels': ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)'],
        'tick labels that intersect': [],
        # Last label of the left column; first of the right column in log time only.
        'x label alignments that differ from the centre': [(0, -1, 'right')]
        + ([(1, -len(aligned[1]), 'left')] if logt else []),
        'panel labels on a tick label or on each other': 0,
        'panel labels in a data area': 0,
        'tick labels in a data area': 0,
        'axis labels on each other': 0,
        'panel labels under a legend': 0,
        'top y label taller than its panel': False,
        'legends on more curves than their best place needs': [],
    }


@pytest.mark.parametrize('level', [0.2, 0.5, 0.8], ids=['low', 'middle', 'high'])
def test_the_legend_leaves_a_line_that_crosses_the_panel(level):
    """A legend that lies on a horizontal line of 2 points and on a curve with a step moves to a
    place inside the panel that is at least 5 pixels from both."""
    fig, ax = plt.subplots(figsize=(4, 3))
    try:
        ax.plot([0.0, 1.0], [level, level], label='boundary')
        ax.plot([0.0, 0.45, 0.45, 1.0], [0.97, 0.97, 0.03, 0.03], label='front')
        ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        legend = ax.legend(loc='best')
        renderer = fig.canvas.get_renderer()

        def covered(margin=0):
            box = legend.get_window_extent(renderer).padded(margin)
            return sum(
                line.get_transform().transform_path(line.get_path()).intersects_bbox(box, False)
                for line in ax.lines
            )

        legend.set_loc('center')
        legend.set_bbox_to_anchor((0.5, level), transform=ax.transAxes)
        assert covered() == 2
        global_mod.move_legend_off_curves(ax)
        box, panel = legend.get_window_extent(renderer), ax.get_window_extent()
        assert covered(margin=5) == 0
        assert panel.x0 <= box.x0 < box.x1 <= panel.x1
        assert panel.y0 <= box.y0 < box.y1 <= panel.y1
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    ('levels', 'best'),
    [((0.1, 0.5, 0.9), 1), ((0.29, 0.65, 0.85), 0), ((0.13, 0.36, 0.64, 0.87), 2)],
    ids=['wide_gaps', 'uneven_gaps', 'narrow_gaps'],
)
def test_the_legend_moves_into_the_gap_between_curves(levels, best):
    """The legend goes to a gap between level curves with at least 5 pixels on each side.
    The default placement of matplotlib leaves it on ``best`` curves. With 4 curves no gap is high
    enough, and the legend lies on 1 curve."""
    fig, ax = plt.subplots(figsize=(4, 3))
    try:
        for level in levels:
            ax.plot(np.linspace(0, 1, 400), np.full(400, level), label=f'{level:.2f}')
        ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        legend = ax.legend(loc='best')

        def covered(margin=0):
            box = legend.get_window_extent().padded(margin)
            heights = [ax.transData.transform((0.0, level))[1] for level in levels]
            return sum(box.y0 <= y <= box.y1 for y in heights)

        assert covered() == best
        global_mod.move_legend_off_curves(ax)
        box, panel = legend.get_window_extent(), ax.get_window_extent()
        assert covered(margin=5) == (1 if len(levels) == 4 else 0)
        assert panel.x0 <= box.x0 < box.x1 <= panel.x1
        assert panel.y0 <= box.y0 < box.y1 <= panel.y1
    finally:
        plt.close(fig)


def test_a_legend_in_the_valley_of_a_curve_is_free():
    """The only free place lies between the 2 walls of a curve. The area that the curve encloses
    does not count as covered, so the legend goes there and not onto the zigzag at the left."""
    fig, ax = plt.subplots(figsize=(4, 3))
    try:
        ax.plot([0.4, 0.4, 0.98, 0.98], [0.99, 0.02, 0.02, 0.99], label='valley')
        ax.plot(np.tile([0.0, 0.38], 10), np.linspace(0.0, 1.0, 20), label='zigzag')
        ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        legend = ax.legend(loc='center left')
        global_mod.move_legend_off_curves(ax)
        box = legend.get_window_extent().transformed(ax.transData.inverted())
        assert 0.4 < box.x0 < box.x1 < 0.98
        assert 0.02 < box.y0 < box.y1 <= 1.0
    finally:
        plt.close(fig)


@pytest.mark.parametrize('backend', ['agg', 'pdf', 'svg'])
def test_the_legend_moves_the_same_way_on_each_canvas(backend):
    """A vector canvas has no renderer of its own; the legend still leaves the curve, in pixels of
    the figure and inside the panel."""
    fig = Figure(figsize=(4, 3), dpi=72)
    importlib.import_module(f'matplotlib.backends.backend_{backend}').FigureCanvas(fig)
    ax = fig.subplots()
    ax.plot([0.0, 1.0], [0.9, 0.9], label='boundary')
    ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    legend = ax.legend(loc='upper center')
    y_line = ax.transData.transform((0.0, 0.9))[1]
    before = legend.get_window_extent()
    assert before.y0 < y_line < before.y1
    global_mod.move_legend_off_curves(ax)
    box, panel = legend.get_window_extent(), ax.get_window_extent()
    assert box.y1 < y_line - 5 or box.y0 > y_line + 5
    assert panel.y0 <= box.y0 < box.y1 <= panel.y1


@pytest.mark.parametrize('style', ['default', 'dark_background'], ids=['light', 'dark'])
@pytest.mark.parametrize('n_failed', [0, 1, 400])
def test_failed_rows_are_marked_behind_the_curves(draw_real, tmp_path, style, n_failed):
    """Each failed row is 1 line in all 6 panels, behind the curves and fainter in a crowd. The
    counts stand above the panels, on no curve, panel or other text. Without a failure the
    figure has the artists of a helpfile that has no outcome columns."""
    (tmp_path / 'plots').mkdir()
    config = _make_config()
    config.interior_struct.core_frac = 0.325
    config.params.out.plot_fmt = 'png'
    bare = _full_helpfile(n=600, n_gases=6)
    rows = bare.assign(interior_converged=1.0, atm_converged=1.0)
    rows.loc[rows.index[100 : 100 + n_failed], 'interior_converged'] = -1.0
    if n_failed:  # the same row fails twice: still 1 line
        rows.loc[100, 'atm_converged'] = -1.0

    rc = {} if style == 'default' else mpl.style.library[style]
    if not n_failed:
        (plain,) = draw_real(global_mod.plot_global, bare, str(tmp_path), config, rc=rc)
    (fig,) = draw_real(global_mod.plot_global, rows, str(tmp_path), config, rc=rc)
    marks = [ax.collections for ax in fig.axes]
    assert len(fig.axes) == 6
    if not n_failed:
        assert not any(len(m) for m in marks) and not fig.texts
        assert [len(ax.get_children()) for ax in fig.axes] == [
            len(ax.get_children()) for ax in plain.axes
        ]
        return

    assert [len(m) for m in marks] == [1] * 6
    failed = rows['Time'].iloc[100 : 100 + n_failed]
    for ax, (lines,) in zip(fig.axes, marks):
        assert [seg[0][0] for seg in lines.get_segments()] == pytest.approx(list(failed))
        assert lines.get_zorder() < min(line.get_zorder() for line in ax.lines)
        assert lines.get_alpha() == pytest.approx(0.7 if n_failed == 1 else 0.12)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    (key,) = fig.texts
    box = key.get_window_extent(renderer)
    assert key.get_text().endswith(f'(interior {n_failed}, atmosphere 1)')
    others = [ax.bbox for ax in fig.axes]
    others += [ax._left_title.get_window_extent(renderer) for ax in fig.axes]
    assert not any(box.overlaps(other) for other in others)


def test_failures_before_the_time_axis_are_named_in_the_text():
    """The global plot starts at 1000 yr by default, so a line before it is not in the panels.
    The text then says how many of the rows are outside, each once: 2 rows at 0 yr count as 2,
    and a row in which 2 modules fail counts as 1."""
    fig, ax = plt.subplots()
    ax.set_xlim(1e3, 1e6)
    rows = pd.DataFrame({'Time': [0.0, 0.0, 100.0, 5e3, 7e3]})
    rows['interior_converged'] = [-1.0, -1.0, -1.0, -1.0, 1.0]
    rows['struct_converged'] = [1.0, -1.0, 1.0, 1.0, -1.0]
    global_mod.mark_failed_rows(fig, rows)
    assert fig.texts[0].get_text() == (
        'Red lines: rows with a failed solve (interior 4, structure 2), 3 before the time axis'
    )
    times = [segment[0][0] for segment in ax.collections[0].get_segments()]
    assert sorted(times) == [0.0, 100.0, 5e3, 7e3]
    ax.set_xlim(0.0, 1e6)
    global_mod.mark_failed_rows(fig, rows)
    assert fig.texts[1].get_text() == (
        'Red lines: rows with a failed solve (interior 4, structure 2)'
    )
    plt.close(fig)


def test_a_failed_row_without_a_time_is_counted_and_draws_no_line():
    """A damaged row has no time to draw at. The figure is still made and names the failure."""
    fig, ax = plt.subplots()
    rows = pd.DataFrame({'Time': [1.0, float('nan')], 'interior_converged': [1.0, -1.0]})
    global_mod.mark_failed_rows(fig, rows)
    assert fig.texts[0].get_text() == 'Red lines: rows with a failed solve (interior 1)'
    assert not any(len(segment) for segment in ax.collections[0].get_segments())
    plt.close(fig)
