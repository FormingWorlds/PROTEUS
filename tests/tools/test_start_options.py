"""Check the area and the profiles that the initial mantle figure exports to AVIF."""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib as mpl
import numpy as np
import proteus_mpl
import pytest
from matplotlib.figure import Figure
from PIL import Image
from tools.figures import start_options

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.fixture
def mantle(tmp_path, monkeypatch):
    """Provide two cells at the melt fraction limits and simple phase boundaries."""
    monkeypatch.setattr(start_options, 'ROOT', tmp_path)
    assets = tmp_path / 'docs/assets'
    assets.mkdir(parents=True)
    pressure = np.array([1e11, 1e5])
    profiles = {
        mode: (pressure, np.array([4400, 3000]) + 50 * i, np.array([i / 10, 1 - i / 20]), 4000)
        for i, mode in enumerate(start_options.MODES)
    }
    eos = SimpleNamespace(
        solidus_entropy=lambda p: np.full_like(p, 3000),
        liquidus_entropy=lambda p: np.full_like(p, 4000),
        temperature=lambda p, s: s + p / 1e8,
    )
    return profiles, eos, assets


@pytest.mark.parametrize('variant', ['light', 'dark'])
@pytest.mark.parametrize('fault', ['cut_off', 'covered'])
def test_clipped_legend_text(mantle, monkeypatch, variant, fault):
    """Reject text outside the canvas or on the melt fraction curve."""
    profiles, eos, assets = mantle
    legend, bbox = Figure.legend, mpl.rcParams['savefig.bbox']

    def add_label(fig, *args, **kwargs):
        """Place a label below the canvas or at the midpoint of a profile."""
        mpl.rcParams['savefig.bbox'] = 'tight'
        if fault == 'cut_off':
            fig.text(0.5, -0.05, 'Surface anchor')
        else:
            fig.axes[1].text(0.55, 50, 'Surface anchor', ha='center', va='center')
        return legend(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, 'legend', add_label)
    message = ''
    try:
        start_options.draw(profiles, eos, variant)
    except AssertionError as error:
        message = str(error)
    assert message.startswith(fault) and 'Surface anchor' in message
    assert mpl.rcParams['savefig.bbox'] == bbox
    assert not list(assets.iterdir())


@pytest.mark.parametrize(('variant', 'suffix'), [('light', ''), ('dark', '_dark')])
def test_export_profiles(mantle, monkeypatch, variant, suffix):
    """Show every start and both melt fraction limits in the exported figure."""
    profiles, eos, assets = mantle
    figures = []
    legend = Figure.legend

    def record_figure(fig, *args, **kwargs):
        """Keep the figure for the axis and legend checks."""
        figures.append(fig)
        return legend(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, 'legend', record_figure)
    start_options.draw(profiles, eos, variant)
    target = assets / f'start_options{suffix}.avif'
    assert list(assets.iterdir()) == [target]
    with Image.open(target) as image:
        image.load()
        assert image.format == 'AVIF' and image.size == (1800, 1368)
        with mpl.rc_context():
            proteus_mpl.use(variant)
            rgb = mpl.colors.to_rgb(mpl.rcParams['figure.facecolor'])
        assert image.convert('RGB').getpixel((2, 2)) == pytest.approx(
            np.array(rgb) * 255, abs=6
        )

    (figure,) = figures
    temperature, melt = figure.axes
    low, high = melt.get_xlim()
    assert low < 0 and high > 1
    modes = {
        'adiabatic, isothermal, linear',
        'adiabatic_from_cmb',
        'liquidus_super',
        'accretion',
        'isentropic',
    }
    assert set(profiles) == {mode for group in modes for mode in group.split(', ')}
    labels = [text.get_text() for text in figure.legends[0].get_texts()]
    for names in (labels, temperature.get_legend_handles_labels()[1]):
        assert {name.splitlines()[0] for name in names} == modes | {'Solidus', 'Liquidus'}
    assert {line.get_label().splitlines()[0] for line in melt.lines} == modes
    for column, axis in enumerate((temperature, melt), 1):
        assert axis.yaxis_inverted()
        assert len(axis.lines) == len(modes) + (2 if axis is temperature else 0)
        for line in axis.lines:
            name = line.get_label().splitlines()[0].split(', ')[0]
            if name in ('Solidus', 'Liquidus'):
                pressure = np.linspace(1e5, 1e11, 500)
                expected = (3000 if name == 'Solidus' else 4000) + pressure / 1e8
            else:
                pressure, expected = profiles[name][0], profiles[name][column]
            np.testing.assert_array_equal(line.get_xdata(), expected)
            np.testing.assert_array_equal(line.get_ydata(), pressure / 1e9)


@pytest.mark.parametrize('change', [-0.002, 0.002, 0.0])
def test_mass_change_above_limit(monkeypatch, capsys, change):
    """Reject either sign of excessive mass change and a stale structure at constant mass."""
    config = SimpleNamespace(planet=SimpleNamespace(temperature_mode='linear'))
    row = dict(R_int=6e6, M_int=6e24, T_magma=3000, Phi_global=1, struct_core_T_excess=0)

    def update(dirs, config, row, interior, force):
        """Return a stale structure or twice the allowed mass change."""
        row['M_int'] *= 1 + change
        interior.structure_stale = change == 0

    monkeypatch.setattr(start_options, 'update_structure_from_interior', update)
    interior = SimpleNamespace(structure_stale=False)
    message = None
    try:
        start_options.report_structure_update({}, config, row, interior)
    except AssertionError as error:
        message = str(error)
    assert message is not None
    if change:
        assert message == f'linear: mass change {change:+.4%}'
    assert capsys.readouterr().out == ''
