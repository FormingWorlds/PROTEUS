"""Recalculate the fine steps for the thin surface cell convergence plot."""

from __future__ import annotations

import pytest

from tests.outgas.test_layer_trapping import _FINE_STEPS, _thin_convergence

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]


@pytest.mark.physics_invariant
def test_fine_steps_match_the_trapped_water_reference(monkeypatch):
    """Check the coupled drainage and volatile stores at all six resolutions."""
    fractions, water, worst, repeats, _ = _thin_convergence(monkeypatch, use_reference=False)
    for fraction, kg, gap, count in zip(fractions, water, worst, repeats, strict=True):
        if fraction in _FINE_STEPS:
            print(f'{fraction}: ({kg!r}, {float(gap)!r}, {count}),')
    for fraction, kg, count in zip(fractions, water, repeats, strict=True):
        if fraction in _FINE_STEPS:
            expected, _, retries = _FINE_STEPS[fraction]
            assert kg == pytest.approx(expected, rel=1e-12)
            assert count == retries
