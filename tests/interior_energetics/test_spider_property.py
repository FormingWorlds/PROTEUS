"""Property test of the entropy limits that PROTEUS sets for a SPIDER state.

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
    """One node is refused exactly when it is not finite or outside the limits of the tables."""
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
        refusal = _entropy_refusal(str(snapshot), dirs, config)

    if lower < S < upper:
        assert refusal is None
    else:
        assert f'basic node {node} ' in refusal
