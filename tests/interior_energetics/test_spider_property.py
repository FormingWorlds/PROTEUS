"""Property tests of the entropy limits that PROTEUS sets for a SPIDER state.

See also docs/How-to/testing.md and docs/Explanations/test_framework.md.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from proteus.interior_energetics.spider import _entropy_limits, _entropy_refusal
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
@settings(max_examples=200, deadline=None)
@given(
    S_start=st.lists(st.floats(-1e5, 1e4), min_size=5, max_size=5),
    mass=st.lists(st.floats(1e20, 1e25), min_size=2, max_size=2),
    temperature=st.lists(st.floats(200.0, 1e4), min_size=2, max_size=2),
    power=st.lists(st.floats(-1e22, 1e22), min_size=2, max_size=2),
    years=st.floats(0.0, 1e8),
    share=st.floats(0.0, 1.0),
    cell=st.integers(0, 1),
)
def test_entropy_limits_hold_for_every_cell_that_gives_the_surface_heat(
    S_start, mass, temperature, power, years, share, cell
):
    """A cell that gives any share of the heat of the surface stays inside the limits, and with
    no heat and no time the limits are 1 span on both sides of the start."""
    span = 3000.0

    def state(time, surface_power, mass):
        fields = {
            'S_b': S_start[:3],
            'S_s': S_start[3:],
            'mass_s': mass,
            'temp_s': temperature,
            'Etot_b': [surface_power, 1e30, 1e30],
        }
        data = {name: {'scaling': '1.0', 'values': values} for name, values in fields.items()}
        return {'time_years': 5.0 + time, 'data': data}

    # The masses of the end state must not matter
    start, end = state(0.0, power[0], mass), state(years, power[1], [1.0, 1.0])
    lower, upper = _entropy_limits(0.0, span, end, start)

    # Julian year of 3.15576e7 s
    heat = share * max(abs(power[0]), abs(power[1])) * years * 3.15576e7
    change = heat / (mass[cell] * temperature[cell])
    room = np.array(S_start) - lower
    np.testing.assert_allclose(upper - np.array(S_start), room, rtol=1e-6)
    assert room.min() >= (span + change) * (1 - 1e-9) - 1e-6
    if years == 0.0:
        np.testing.assert_allclose(room, span)
    # The heat term does not exceed the whole heat in the lightest cell
    whole = max(abs(power[0]), abs(power[1])) * years * 3.15576e7
    lightest = min(m * T for m, T in zip(mass, temperature))
    assert room.max() <= (span + whole / lightest) * (1 + 1e-6) + 1e-6
