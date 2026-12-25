"""Property tests of the entropy limits that PROTEUS sets for a SPIDER state.

See also docs/How-to/testing.md and docs/Explanations/test_framework.md.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from proteus.interior_energetics.spider import _entropy_refusal
from tests.interior_energetics.test_spider import (
    _entropy_refusal_env,
    _write_entropy_snapshot,
)

pytest.importorskip('hypothesis')
from hypothesis import assume, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@settings(max_examples=60, deadline=None)
@given(
    S_min=st.floats(-1e3, 1e3),
    span=st.floats(10.0, 1e4),
    node=st.integers(0, 10),
    S=st.one_of(st.floats(), st.floats(-3e4, 3e4)),
)
def test_entropy_refusal_follows_the_tables_of_the_run(S_min, span, node, S):
    """After a new start, one node is refused exactly when it is not finite or outside the limits
    of the tables."""
    S_max = S_min + span
    lower, upper = S_min - 0.25 * span, S_max + span
    # Writing the tables rounds the limits, so a value on a limit has no defined answer
    assume(all(abs(S - limit) > 1e-6 for limit in (lower, upper)) or not np.isfinite(S))
    with tempfile.TemporaryDirectory() as folder:
        dirs, config = _entropy_refusal_env(
            Path(folder), solid=(S_min, S_min + 0.7 * span), melt=(S_min + 0.2 * span, S_max)
        )
        S_b = [S_min + 0.5 * span] * 11
        S_b[node] = S
        snapshot = Path(dirs['output/data'], '120.json')
        _write_entropy_snapshot(snapshot, S_b, [S_min + 0.5 * span] * 10)
        refusal = _entropy_refusal(dirs, config)

    if lower < S < upper:
        assert refusal is None
    else:
        assert f'basic node {node} ' in refusal


@pytest.mark.physics_invariant
@settings(max_examples=150, deadline=None)
@given(
    S_start=st.floats(-1e5, 4e3),
    node=st.integers(0, 10),
    capacity=st.floats(1e24, 1e28),
    power=st.floats(-1e20, 1e20),
    years=st.integers(0, 10**7),
    share=st.one_of(st.floats(0.0, 1.5), st.floats(2.01, 10.0)),
)
def test_entropy_refusal_allows_the_fall_that_the_surface_heat_explains(
    S_start, node, capacity, power, years, share
):
    """A node passes when it falls by up to 1.5 times the heat over the capacity of the start.

    SPIDER extrapolates the surface node from the 2 cells below it, so it falls by up to 1.5
    times the fall of the uppermost cell. A fall above 2 times is refused below the tables.
    """
    # Julian year of 3.15576e7 s
    fall = share * abs(power) * years * 3.15576e7 / capacity
    S = min(S_start, 500.0) - fall
    room = 1e-6 * max(1.0, abs(S))  # round-off of the tables and of the snapshot
    with tempfile.TemporaryDirectory() as folder:
        dirs, config = _entropy_refusal_env(Path(folder))
        data_dir = Path(dirs['output/data'])
        start, end = data_dir / '100.json', data_dir / f'{100 + years}.json'
        _write_entropy_snapshot(start, [S_start] * 11, [S_start] * 10, 7e21, capacity)
        content = start.read_bytes()
        S_b = [S_start] * 11
        S_b[node] = S + room if share <= 1.5 else S
        # A fault can lower the capacity of the end state, which must not widen the limit
        _write_entropy_snapshot(end, S_b, [S_start] * 10, power, 1e-3 * capacity)
        refusal = _entropy_refusal(dirs, config, content)

    if share <= 1.5:
        assert refusal is None
    else:
        assume(fall > 1e3 * room)
        assert f'basic node {node} ' in refusal


@pytest.mark.parametrize('power', [np.nan, np.inf, -np.inf])
def test_entropy_refusal_needs_a_finite_surface_heat(tmp_path, power):
    """Without a finite heat there is no limit, so the state is refused and not accepted."""
    dirs, config = _entropy_refusal_env(tmp_path)
    start = Path(dirs['output/data'], '100.json')
    end = Path(dirs['output/data'], '120.json')
    _write_entropy_snapshot(end)
    assert _entropy_refusal(dirs, config, start.read_bytes()) is None
    _write_entropy_snapshot(end, power=power)
    assert 'impossible entropy' in _entropy_refusal(dirs, config, start.read_bytes())
