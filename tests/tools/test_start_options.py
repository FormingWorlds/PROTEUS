"""Check the area that the initial mantle figure exports to AVIF."""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib.figure import Figure
from tools.figures import start_options

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.parametrize('variant', ['light', 'dark'])
def test_clipped_legend_text(tmp_path, monkeypatch, variant):
    """Reject text below the canvas even if a tight save would include it."""
    monkeypatch.setattr(start_options, 'ROOT', tmp_path)
    assets = tmp_path / 'docs/assets'
    assets.mkdir(parents=True)
    pressure = np.array([1e11, 1e5])
    profile = (pressure, np.array([4400, 3000]), np.array([0.6, 1]), 4000)
    profiles = dict.fromkeys(start_options.MODES, profile)
    eos = SimpleNamespace(
        solidus_entropy=lambda p: np.full_like(p, 3000),
        liquidus_entropy=lambda p: np.full_like(p, 4000),
        temperature=lambda p, s: s + p / 1e8,
    )
    legend = Figure.legend

    def add_label(fig, *args, **kwargs):
        """Place a label outside the raw pixel buffer."""
        fig.text(0.5, -0.05, 'Surface anchor')
        return legend(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, 'legend', add_label)
    with (
        mpl.rc_context({'savefig.bbox': 'tight'}),
        pytest.raises(AssertionError, match='Surface anchor'),
    ):
        start_options.draw(profiles, eos, variant)
    assert not list(assets.iterdir())
