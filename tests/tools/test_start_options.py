"""Check the area and the profiles that the initial mantle figure exports to AVIF."""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib as mpl
import numpy as np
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
    profile = (pressure, np.array([4400, 3000]), np.array([0, 1]), 4000)
    profiles = dict.fromkeys(start_options.MODES, profile)
    eos = SimpleNamespace(
        solidus_entropy=lambda p: np.full_like(p, 3000),
        liquidus_entropy=lambda p: np.full_like(p, 4000),
        temperature=lambda p, s: s + p / 1e8,
    )
    return profiles, eos, assets


@pytest.mark.parametrize('variant', ['light', 'dark'])
def test_clipped_legend_text(mantle, monkeypatch, variant):
    """Reject text below the canvas even if a tight save would include it."""
    profiles, eos, assets = mantle
    legend = Figure.legend

    def add_label(fig, *args, **kwargs):
        """Place a label outside the raw pixel buffer."""
        mpl.rcParams['savefig.bbox'] = 'tight'
        fig.text(0.5, -0.05, 'Surface anchor')
        return legend(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, 'legend', add_label)
    with pytest.raises(AssertionError, match='cut_off.*Surface anchor'):
        start_options.draw(profiles, eos, variant)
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


def test_mass_change_above_limit(monkeypatch, capsys):
    """Report the mode and mass error before a large change can enter the figure."""
    config = SimpleNamespace(planet=SimpleNamespace(temperature_mode='linear'))
    row = dict(R_int=6e6, M_int=6e24, T_magma=3000, Phi_global=1)

    def update(dirs, config, row, interior, force):
        """Increase the interior mass by twice the allowed fraction."""
        row['M_int'] *= 1.002

    monkeypatch.setattr(start_options, 'update_structure_from_interior', update)
    interior = SimpleNamespace(structure_stale=False)
    with pytest.raises(AssertionError, match=r'linear: mass change \+0\.2000%'):
        start_options.report_structure_update({}, config, row, interior)
    assert capsys.readouterr().out == ''
