"""Shared fixtures for orbit tests."""

from __future__ import annotations

import pytest

from proteus.orbit import hansen


@pytest.fixture(scope='module')
def snapshot_hansen_limits():
    """Snapshots need only the widest harmonic range, at the largest grid eccentricity."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hansen, '_k_range_table', None)
        hansen.init_k_range_table(e_grid=hansen._DEFAULT_E_GRID[-1:])
        yield
