"""Property tests of the entropy and temperature limits that PROTEUS sets for a SPIDER state.

See also docs/How-to/testing.md and docs/Explanations/test_framework.md.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from proteus.interior_energetics.spider import ImpossibleStateError, _state_refusal
from tests.interior_energetics.test_spider import (
    CELL_FRACTION,
    _entropy_refusal_env,
    _write_entropy_snapshot,
    _write_temperature_snapshot,
)

pytest.importorskip('hypothesis')
from hypothesis import assume, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.physics_invariant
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
        refusal = _state_refusal(dirs, config)

    if lower < S < upper:
        assert refusal is None
    else:
        assert f'basic node {node} ' in str(refusal)


def _entropies(node, S):
    """S_b and S_s at 2800 J/kg/K, with ``S`` at node 0 to 10 (basic) or 11 to 20 (staggered)."""
    values = [2800.0] * 21
    values[node] = S
    return values[:11], values[11:]


@pytest.mark.physics_invariant
@settings(max_examples=150, deadline=None)
@given(
    S_start=st.floats(-1e5, 2800.0),
    coldest=st.integers(0, 9),
    node=st.integers(0, 20),
    capacity=st.floats(1e24, 1e28),
    lightest=st.integers(0, 9),
    power=st.floats(-1e20, 1e20),
    years=st.integers(1, 10**7),
    share=st.one_of(st.floats(0.0, 1.5), st.floats(2.01, 10.0)),
)
def test_entropy_refusal_allows_the_fall_that_the_surface_heat_explains(
    S_start, coldest, node, capacity, lightest, power, years, share
):
    """A node can fall by up to 1.5 times the heat over the mass times temperature of the lightest
    cell, wherever the node, the coldest node and the lightest cell are. Heat into the surface
    explains no fall.

    SPIDER extrapolates the surface node from the 2 uppermost cells, so a loss of heat lowers it
    by up to 1.5 times the fall of the uppermost cell. A fall above 2 times is refused below the
    tables. Both come on top of 1/4 of the span of the tables (500 J/kg/K).
    """
    # Julian year of 3.15576e7 s
    unit_fall = abs(power) * years * 3.15576e7 / capacity
    explained = 2.0 if power > 0 else 0.0
    valid = share <= (1.5 if power > 0 else 0.0)
    S = min(1.5 * S_start - 0.5 * 2800.0 - share * unit_fall, 1000.0) - 500.0
    room = 1e-6 * max(1.0, abs(S))  # round-off of the tables and of the snapshot
    with tempfile.TemporaryDirectory() as folder:
        dirs, config = _entropy_refusal_env(Path(folder))
        data_dir = Path(dirs['output/data'])
        start, end = data_dir / '100.json', data_dir / f'{100 + years}.json'
        _write_entropy_snapshot(
            start, *_entropies(11 + coldest, S_start), 7e21, capacity, lightest
        )
        content = start.read_bytes()
        # A fault can lower the capacity of the end state, which must not widen the limit
        S_end = _entropies(node, S + room if valid else S)
        _write_entropy_snapshot(end, *S_end, power, 1e-3 * capacity)
        refusal = _state_refusal(dirs, config, content)

    if valid:
        assert refusal is None
    else:
        assume((share - explained) * unit_fall > 10 * room and S < 499.0)
        name = f'basic node {node} ' if node < 11 else f'staggered node {node - 11} '
        assert name in str(refusal)


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None)
@given(
    S_s=st.lists(st.floats(-1e5, 2800.0), min_size=10, max_size=10),
    shift=st.floats(-3.0, 3.0),
    stretch=st.floats(0.5, 1.5),
)
def test_entropy_refusal_accepts_the_start_entropy_on_each_new_mesh(S_s, shift, stretch):
    """A new mesh interpolates the entropy of the cells, and SPIDER extrapolates the 2 end nodes."""

    def basic(cells):
        ends = 1.5 * cells[[0, -1]] - 0.5 * cells[[1, -2]]
        return [ends[0], *(0.5 * (cells[1:] + cells[:-1])), ends[1]]

    S_s = np.array(S_s)
    moved = np.interp(stretch * np.arange(10) + shift, np.arange(10), S_s)
    with tempfile.TemporaryDirectory() as folder:
        dirs, config = _entropy_refusal_env(Path(folder))
        start, end = (Path(dirs['output/data'], f'{year}.json') for year in (100, 101))
        _write_entropy_snapshot(start, basic(S_s), list(S_s))
        _write_entropy_snapshot(end, basic(moved), list(moved))
        refusal = _state_refusal(dirs, config, start.read_bytes())
        # The lowest surface on a mesh, the tables (1000 J/kg/K) and 1/4 span (500 J/kg/K)
        lowest = min(1.5 * S_s.min() - 0.5 * S_s.max(), 1000.0) - 500.0
        _write_entropy_snapshot(end, None, [lowest - 1.0] + [2800.0] * 9)
        too_low = _state_refusal(dirs, config, start.read_bytes())
    assume(max(basic(moved)) < 5000.0)
    assert refusal is None
    assert 'staggered node 0 ' in str(too_low)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('power', [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('new_entropy', [False, True])
@pytest.mark.parametrize('node', [0, 5, 10])
def test_entropy_refusal_needs_a_finite_heat_flow(tmp_path, power, new_entropy, node):
    """A heat flow that is not finite stops the run under its own name, at the surface, inside
    the mantle and at the core. An entropy that is impossible too is named first."""
    dirs, config = _entropy_refusal_env(tmp_path)
    start = None if new_entropy else Path(dirs['output/data'], '100.json').read_bytes()
    end = Path(dirs['output/data'], '120.json')
    _write_entropy_snapshot(end)
    assert _state_refusal(dirs, config, start) is None
    flow = [1e17] * 11
    flow[node] = power
    _write_entropy_snapshot(end, Etot_b=flow)
    refusal = _state_refusal(dirs, config, start)
    assert isinstance(refusal, ImpossibleStateError)
    assert f'impossible heat flow of {power} W at basic node {node}.' in str(refusal)
    _write_entropy_snapshot(end, *_entropies(13, -5000.0), Etot_b=flow)
    refusal = _state_refusal(dirs, config, start)
    assert isinstance(refusal, ImpossibleStateError)
    assert 'staggered node 2 ' in str(refusal)


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None)
@given(power=st.floats(1e290, 1e307), S=st.floats(-1e300, 499.0))
def test_entropy_refusal_keeps_the_table_limits_when_the_heat_overflows(power, S):
    """A finite heat flow can give a heat above the largest float. It explains no fall then."""
    with tempfile.TemporaryDirectory() as folder:
        dirs, config = _entropy_refusal_env(Path(folder))
        start, end = (Path(dirs['output/data'], f'{year}.json') for year in (100, 10**7))
        _write_entropy_snapshot(start, capacity=1e-10)
        _write_entropy_snapshot(end, *_entropies(0, S), power)
        refusal = _state_refusal(dirs, config, start.read_bytes())
    assert isinstance(refusal, ImpossibleStateError)
    assert 'basic node 0 ' in str(refusal)
    assert 'PROTEUS accepts 500.0 to 5000.0' in str(refusal)


def _temperatures(size):
    """``size`` temperatures [K] of a mantle, or 1 value for all nodes."""
    kelvin = st.floats(260.0, 8000.0)
    return st.one_of(kelvin, st.lists(kelvin, min_size=size, max_size=size).map(np.array))


@pytest.mark.physics_invariant
@settings(max_examples=150, deadline=None)
@given(
    start=_temperatures(10),
    interfaces=_temperatures(11),
    end=_temperatures(10),
    solidus=_temperatures(11),
    width=st.floats(0.0, 0.1, exclude_min=True),
    steps=st.lists(st.floats(1e8, 40e9), min_size=11, max_size=11),
)
def test_cold_refusal_needs_a_cell_below_every_limit(
    start, interfaces, end, solidus, width, steps
):
    """A state is refused exactly when a cell lies more than the margin below the coldest start
    node, the uppermost cell and its own solidus, and the error names the cell furthest below. The
    pressure rises by another step [Pa] in each cell, as in a mesh with equal steps in radius."""
    end, solidus = np.broadcast_to(end, 10), np.broadcast_to(solidus, 11)
    margin = 300.0 if width <= 0.01 else 30000.0 * width
    coldest = min(np.min(start), np.min(interfaces), end[0])
    cell_solidus = (1 - CELL_FRACTION) * solidus[:-1] + CELL_FRACTION * solidus[1:]
    limits = np.minimum(coldest, cell_solidus) - margin
    depth = np.maximum(limits, 0.0) - end
    deepest = depth.max()
    assume(abs(deepest) > 1e-6)
    with tempfile.TemporaryDirectory() as folder:
        dirs, config = _entropy_refusal_env(Path(folder))
        config.interior_energetics.spider.matprop_smooth_width = width
        before, after = (Path(dirs['output/data'], f'{year}.json') for year in (100, 120))
        _write_temperature_snapshot(before, start, interfaces)
        pressure_b = np.cumsum(steps)
        pressure_s = pressure_b[:-1] + CELL_FRACTION * np.diff(pressure_b)
        mesh = {'pressure_b': pressure_b, 'pressure_s': pressure_s}
        _write_temperature_snapshot(after, end, 4000.0, solidus, **mesh)
        refusal = _state_refusal(dirs, config, before.read_bytes())

    if deepest < 0:
        assert refusal is None
    else:
        named = int(str(refusal).split('staggered node ')[1].split()[0])
        assert depth[named] == pytest.approx(deepest, abs=1e-6)


@pytest.mark.physics_invariant
@settings(max_examples=100, deadline=None)
@given(
    value=st.one_of(
        st.floats(max_value=0.0), st.sampled_from([np.nan, np.inf, 'text', None, [1.0]])
    ),
    node=st.integers(0, 9),
    name=st.sampled_from(['temp_s', 'temp_b', 'solidus_temp_b']),
)
def test_cold_refusal_never_passes_a_state_with_a_wrong_temperature(value, node, name):
    """A temperature that is not finite or not above 0 K is an impossible state, at each node. A
    value that is no number, and a wrong solidus, make the snapshot incomplete."""
    with tempfile.TemporaryDirectory() as folder:
        dirs, config = _entropy_refusal_env(Path(folder))
        before, after = (Path(dirs['output/data'], f'{year}.json') for year in (100, 120))
        _write_temperature_snapshot(before)
        _write_temperature_snapshot(after)
        assert _state_refusal(dirs, config, before.read_bytes()) is None
        data = json.loads(after.read_text())
        data['data'][name]['values'][node] = value
        after.write_text(json.dumps(data))
        refusal = _state_refusal(dirs, config, before.read_bytes())
    # None becomes NaN when the values become an array of floats
    number = value is None or isinstance(value, float)
    if number and name != 'solidus_temp_b':
        assert isinstance(refusal, ImpossibleStateError)
        grid = 'basic' if name == 'temp_b' else 'staggered'
        assert f'{grid} node {node} ' in str(refusal)
    else:
        assert 'incomplete snapshot' in str(refusal)
        assert not isinstance(refusal, ImpossibleStateError)
