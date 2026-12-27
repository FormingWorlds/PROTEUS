"""Tests of ``proteus.interior_energetics.core_transition``: rows while the lowest cell freezes.

Invariants asserted:

- Without the level rows the time-step control gives the same step, for any place of these rows.
- A cut step and its rest cover the step that was given, for any place of the cut.
- The bound on the level rows holds between 2 giant impacts and starts again after each of them.
- The melting temperatures, the melt fraction and the thickness of the bed stay in their ranges.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from proteus.interior_energetics.common import Interior_t
from proteus.interior_energetics.core_transition import (
    REST_MIN,
    MantleBaseError,
    is_level_row,
    levels_of_call,
    split_level_rows,
    step_end_of_level,
    write_transition_columns,
)
from proteus.interior_energetics.timestep import next_step
from tests.interior_energetics.test_timestep_branches import _build_config, _long_hf

hypothesis = pytest.importorskip('hypothesis')
st = pytest.importorskip('hypothesis.strategies')

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

R_BASIC = np.array([3.0e6, 3.1e6, 3.3e6, 3.6e6, 4.0e6])  # m


def _history(ends, times=None, impacts=None):
    """Helpfile rows with the given ``cmb_cut_step_end`` [yr]."""
    rows = {'Time': times or [100.0 * (i + 1) for i in range(len(ends))]}
    rows['cmb_cut_step_end'] = ends
    if impacts is not None:
        rows['n_impacts_applied'] = impacts
    return pd.DataFrame(rows)


def _levels_config(n):
    """Config with ``n`` melt levels."""
    aragog = SimpleNamespace(cmb_transition_levels=n)
    return SimpleNamespace(interior_energetics=SimpleNamespace(aragog=aragog))


@pytest.mark.parametrize(
    ('row', 'expected'),
    [
        ({}, False),
        ({'cmb_cut_step_end': None}, False),
        ({'cmb_cut_step_end': 0.0}, False),
        ({'cmb_cut_step_end': np.nan}, False),
        ({'cmb_cut_step_end': 1.5}, True),
    ],
    ids=['no-column', 'none', 'full-step', 'nan', 'level'],
)
def test_only_a_positive_end_time_marks_a_level_row(row, expected):
    """A row without the column, as in an older helpfile, is a row at the end of a full step."""
    assert is_level_row(row) is expected
    assert is_level_row(pd.Series(row, dtype=float)) is expected


@pytest.mark.physics_invariant
def test_level_rows_leave_the_history_and_give_the_rest_of_the_step():
    """The rest is the end of the cut step less the time of the row, and is at least 1 yr."""
    rows, rest = split_level_rows(_history([0.0, 230.0, 0.0, 580.0]), 400.0)
    assert list(rows['Time']) == [100.0, 300.0]
    assert rest == pytest.approx(180.0, rel=1e-12)
    assert split_level_rows(_history([0.0, 230.0]), 229.75)[1] == REST_MIN
    # A level row in the past is not a step to end.
    assert split_level_rows(_history([0.0, 230.0, 0.0]), 300.0)[1] == 0.0


def test_a_history_without_level_rows_passes_unchanged():
    """No history, an older helpfile and a run without levels give the same object and no rest."""
    assert split_level_rows(None, 1.0) == (None, 0.0)
    for hf_all in (_history([0.0, 0.0]), pd.DataFrame({'Time': [100.0]}), _history([])):
        rows, rest = split_level_rows(hf_all, 100.0)
        assert rows is hf_all
        assert rest == 0.0


@pytest.mark.physics_invariant
@hypothesis.settings(max_examples=60, deadline=None)
@hypothesis.given(
    places=st.sets(st.integers(min_value=0, max_value=11), max_size=11),
    method=st.sampled_from(['adaptive', 'maximum', 'proportional']),
)
def test_the_ordinary_step_does_not_depend_on_the_level_rows(places, method):
    """Level rows at any place before the last ordinary row leave the next step as it is.

    The level rows hold a flux and a melt fraction that would slow the adaptive control down.
    """
    config = _build_config(method=method)
    plain = _long_hf(n_rows=12, dt_prev=1.0e3)
    plain['cmb_cut_step_end'] = 0.0
    parts = []
    for i in range(len(plain)):
        if i in places:
            level = plain.iloc[[i]].copy()
            level['Time'] -= 400.0
            level[['F_atm', 'Phi_global']] = 9.0e6, 0.1
            level['cmb_cut_step_end'] = plain['Time'].iloc[i]
            parts.append(level)
        parts.append(plain.iloc[[i]])
    with_levels = pd.concat(parts, ignore_index=True)
    row = plain.iloc[-1].to_dict()
    expected = next_step(config, {}, row, plain, 1.0)
    assert next_step(config, {}, row, with_levels, 1.0) == expected
    assert expected > 0.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('method', ['adaptive', 'maximum', 'proportional'])
def test_the_step_after_a_level_row_ends_the_cut_step(method):
    """After a row at a level the step is the rest, below the smallest ordinary step of 100 yr too."""
    config = _build_config(method=method)
    hf_all = _long_hf(n_rows=12, dt_prev=1.0e3)
    hf_all['cmb_cut_step_end'] = 0.0
    time = float(hf_all['Time'].iloc[-1])
    ordinary = next_step(config, {}, hf_all.iloc[-1].to_dict(), hf_all, 1.0)
    hf_all.loc[hf_all.index[-1], 'cmb_cut_step_end'] = time + 37.0
    row = hf_all.iloc[-1].to_dict()
    assert next_step(config, {}, row, hf_all, 1.0) == pytest.approx(37.0, rel=1e-9)
    assert ordinary >= config.params.dt.minimum > 37.0
    # A rest of 0.2 yr gives the shortest rest, 1 yr.
    short = hf_all.assign(cmb_cut_step_end=[0.0] * (len(hf_all) - 1) + [time + 0.2])
    assert next_step(config, {}, row, short, 1.0) == pytest.approx(1.0, rel=1e-12)
    # The limits that follow the control still hold for the rest.
    config.params.dt.maximum, config.params.dt.maximum_rel = 20.0, 0.0
    assert next_step(config, {}, row, hf_all, 1.0) == pytest.approx(20.0, rel=1e-12)


@pytest.mark.physics_invariant
def test_a_step_cut_in_the_first_2_yr_still_runs_to_its_end():
    """A level at 1.5 yr cut a step to 9.5 yr: the rest is 8 yr, not the 1 yr step of the start."""
    hf_all = _long_hf(n_rows=4, dt_prev=0.5)
    hf_all['cmb_cut_step_end'] = [0.0, 0.0, 0.0, 9.5]
    row = hf_all.iloc[-1].to_dict()
    assert next_step(_build_config(), {}, row, hf_all, 1.0) == pytest.approx(8.0, rel=1e-12)
    row['cmb_cut_step_end'] = hf_all.loc[3, 'cmb_cut_step_end'] = 0.0
    assert next_step(_build_config(), {}, row, hf_all, 1.0) == pytest.approx(1.0, rel=1e-12)


@pytest.mark.physics_invariant
def test_the_rest_of_a_cut_step_ends_where_the_scaling_of_the_star_starts():
    """The limit reads the age of the star at the level row, 20 yr before the start of the scaling
    at 1 Gyr. The full step before it ended 420 yr before the start."""
    config = _build_config()
    config.star = SimpleNamespace(bol_scale=2.0, bol_scale_start=1.0, bol_scale_duration=0.1)
    hf_all = _long_hf(n_rows=3, dt_prev=400.0)
    hf_all['cmb_cut_step_end'] = [0.0, 0.0, 1400.0]
    hf_all['age_star'] = 1.0e9 - np.array([820.0, 420.0, 20.0])
    row = hf_all.iloc[-1].to_dict()
    assert next_step(config, {}, row, hf_all, 1.0) == pytest.approx(20.0, rel=1e-9)
    config.star.bol_scale = 1.0  # no scaling: the step takes the whole rest
    assert next_step(config, {}, row, hf_all, 1.0) == pytest.approx(600.0, rel=1e-12)


@pytest.mark.physics_invariant
def test_a_cut_step_under_a_flux_that_follows_the_surface():
    """A step of 1000 yr that a level cuts at 900 yr goes on for 100 yr. The step after it equals
    the step of the same run without the level row, although the flux and its slope differ there."""
    config = _build_config()
    config.interior_energetics.surface_flux_law = 'follow'
    plain = _long_hf(n_rows=12, dt_prev=1.0e3).assign(F_atm_slope=150.0, cmb_cut_step_end=0.0)
    # the last flux changes by 100 W/m2: less than its slope times 1 K, more than dt.rtol allows
    plain.loc[plain.index[-1], 'F_atm'] = 1.01e4
    config.params.dt.rtol = 0.005
    level = plain.iloc[[-1]].assign(F_atm=2.0e4, F_atm_slope=0.0)
    level['Time'], level['cmb_cut_step_end'] = 1.09e4, 1.1e4
    cut = pd.concat([plain.iloc[:-1], level], ignore_index=True)
    assert next_step(config, {}, cut.iloc[-1].to_dict(), cut, 1.0) == pytest.approx(100.0)

    done = pd.concat([cut, plain.iloc[[-1]]], ignore_index=True)
    expected = next_step(config, {}, plain.iloc[-1].to_dict(), plain, 1.0)
    assert next_step(config, {}, done.iloc[-1].to_dict(), done, 1.0) == expected
    assert expected == pytest.approx(1600.0)  # 1.6 times the whole step, not its last 100 yr


@pytest.mark.physics_invariant
def test_the_rest_of_a_cut_step_keeps_the_hysteresis_of_the_control():
    """The rest is no speed-up of the control, so it uses none of the remaining gentle speed-ups."""
    hf_all = _long_hf(n_rows=12, dt_prev=1.0e3)
    hf_all['cmb_cut_step_end'] = 0.0
    last = hf_all.index[-1]
    row = hf_all.iloc[-1].to_dict()
    interior_o = SimpleNamespace(
        dt_hysteresis_remaining=3, dt_hysteresis_next=0, t_next_impact=np.inf
    )
    next_step(_build_config(), {}, row, hf_all, 1.0, interior_o=interior_o)
    assert interior_o.dt_hysteresis_next == 2
    hf_all.loc[last, 'cmb_cut_step_end'] = row['Time'] + 500.0
    row = hf_all.iloc[-1].to_dict()
    next_step(_build_config(), {}, row, hf_all, 1.0, interior_o=interior_o)
    assert interior_o.dt_hysteresis_next == 3


@pytest.mark.parametrize('n', [2, 32])
def test_the_bound_turns_the_levels_off_with_one_warning(n, caplog):
    """The call after 2 (n + 1) level rows gets 0 levels. The warning comes once, and once more
    when the run is resumed from such a row, with a new interior state."""
    config, interior_o = _levels_config(n), Interior_t(4)
    bound = 2 * (n + 1)
    below = _history([1.0e9] * (bound - 1) + [0.0] * 5)
    reached = _history([1.0e9] * bound + [0.0] * 5)
    with caplog.at_level(logging.WARNING, logger='fwl'):
        assert levels_of_call(config, below, interior_o) == n
        assert not caplog.records
        assert levels_of_call(config, reached, interior_o) == 0
        assert levels_of_call(config, reached, interior_o) == 0
        assert [f'ended {bound} calls' in r.getMessage() for r in caplog.records] == [True]
        assert levels_of_call(config, reached, Interior_t(4)) == 0
    assert len(caplog.records) == 2


def test_a_giant_impact_starts_the_count_of_level_rows_again(caplog):
    """Only the level rows since the last impact count, and a second passage can warn again."""
    config, interior_o = _levels_config(2), SimpleNamespace(cmb_levels_off=False)
    first = _history([1.0e9] * 6, impacts=[0.0] * 6)
    after = _history([1.0e9] * 6 + [0.0], impacts=[0.0] * 6 + [1.0])
    second = _history([1.0e9] * 12, impacts=[0.0] * 6 + [1.0] * 6)
    with caplog.at_level(logging.WARNING, logger='fwl'):
        assert levels_of_call(config, first, interior_o) == 0
        assert levels_of_call(config, after, interior_o) == 2
        assert levels_of_call(config, second, interior_o) == 0
    assert len(caplog.records) == 2


def test_levels_without_a_history_or_the_column_are_those_of_the_config():
    """The first call and the first call after an older helpfile get the configured number."""
    interior_o = SimpleNamespace(cmb_levels_off=False)
    old = pd.DataFrame({'Time': [1.0] * 100})
    assert levels_of_call(_levels_config(32), None, interior_o) == 32
    assert levels_of_call(_levels_config(32), old, interior_o) == 32
    assert levels_of_call(_levels_config(0), _history([1.0e9] * 100), interior_o) == 0


@pytest.mark.physics_invariant
@hypothesis.settings(max_examples=200, deadline=None)
@hypothesis.given(
    start=st.floats(min_value=0.0, max_value=1.0e10),
    step=st.floats(min_value=1.0, max_value=1.0e7),
    part=st.floats(min_value=1.0e-3, max_value=1.0),
)
def test_the_cut_and_its_rest_cover_the_given_step(start, step, part):
    """The time of the row and the rest add up to the end of the step, or pass it by at most 1 yr.

    The flag goes through the 6 decimals and the exponent of a helpfile value, as on a resume.
    """
    target, end = start + step, start + part * step
    flag = step_end_of_level(0.5, start, target, end)
    assert flag >= end > 0.0
    stored, now = float(f'{flag:.10e}'), float(f'{end:.10e}')
    _, rest = split_level_rows(_history([stored], times=[now]), now)
    assert rest >= REST_MIN
    assert target * (1 - 1e-9) <= now + rest <= max(target, end + REST_MIN) * (1 + 1e-9)


@pytest.mark.physics_invariant
def test_fast_levels_move_the_end_of_a_step_by_at_most_1_yr_each():
    """5 levels 0.8 yr apart, the first 0.5 yr before the planned end of 100 yr: every level lies
    inside its call, and the step ends 1 yr after the last level."""
    start, end = 0.0, 100.0
    for level in 99.5 + 0.8 * np.arange(5):
        flag = step_end_of_level(0.5, start, end, level)
        _, rest = split_level_rows(_history([flag], times=[level]), level)
        start, end = level, level + rest
    assert end == pytest.approx(99.5 + 4 * 0.8 + REST_MIN, rel=1e-12)
    assert 100.0 < end <= 100.0 + 5 * REST_MIN


def test_a_call_that_ended_elsewhere_has_no_rest():
    """A call without a level gives 0 also when it ended early, for example at the solidus."""
    assert step_end_of_level(math.nan, 100.0, 200.0, 150.0) == 0.0
    assert step_end_of_level(math.nan, 100.0, 200.0, 100.0) == 0.0


@pytest.mark.parametrize('end', [100.0, 99.0, 200.1, math.nan])
def test_a_level_outside_the_step_raises(end):
    """The end of a call at a level lies after the start of the step and not after its end."""
    with pytest.raises(MantleBaseError, match='melt level 0.7500'):
        step_end_of_level(0.75, 100.0, 200.0, end)
    # Round-off of the sum of start and length is inside the step, and the flag is not before it.
    just_after = 200.0 * (1 + 4e-16)
    assert step_end_of_level(0.75, 100.0, 200.0, just_after) == just_after


def _solver(solidus=3100.0):
    """Solver stub with a liquidus of 4200 J/kg/K; T = S + 1000 K at the base, S at the surface."""
    eos = SimpleNamespace(
        temperature=lambda p, s: s + 1000.0 * (p > 1.0e11),
        liquidus_entropy=lambda p: np.full(p.shape, 4200.0),
        solidus_entropy=lambda p: np.full(p.shape, solidus),
    )
    return SimpleNamespace(entropy_eos=eos, _P_basic_flat=np.array([1.35e11, 9.0e10, 1.0e5]))


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('phi', 'bed'),
    [
        ([1.0, 1.0, 1.0, 1.0], 0.0),
        ([0.2, 0.3, 0.9, 0.1], 3.0e5),
        ([0.2, 0.4, 0.3, 0.3], 1.0e5),
        ([0.1, 0.1, 0.1, 0.1], 1.0e6),
    ],
    ids=['molten', 'bed-below-melt', 'cell-at-the-transition', 'solid'],
)
def test_the_columns_of_the_mantle_base(phi, bed):
    """The bed is the connected layer above the core below the rheological transition at 0.4.

    A solid cell above a molten one is not part of it, and a cell at the transition ends it. The
    melting temperatures are those at the pressure of the lowest node, 1000 K above the surface.
    """
    out = SimpleNamespace(phi_stag=np.array(phi), r_basic=R_BASIC)
    columns = {'Time': 5.0}
    write_transition_columns(columns, _solver(), out, 0.4)
    assert columns == {
        'Time': 5.0,
        'phi_cmb': phi[0],
        'T_cmb_liquidus': pytest.approx(5200.0, rel=1e-12),
        'T_cmb_solidus': pytest.approx(4100.0, rel=1e-12),
        'cmb_bed_thickness': pytest.approx(bed, rel=1e-12, abs=1e-6),
    }
    assert 0.0 <= columns['cmb_bed_thickness'] <= R_BASIC[-1] - R_BASIC[0]


@pytest.mark.parametrize(
    ('phi', 'solidus'),
    [
        ([1.2, 1.0, 1.0, 1.0], 3100.0),
        ([-0.1, 1.0, 1.0, 1.0], 3100.0),
        ([math.nan, 1.0, 1.0, 1.0], 3100.0),
        ([0.2, math.nan, 1.0, 1.0], 3100.0),
        ([0.2, 0.3, 1.0, 1.2], 3100.0),
        ([0.5, 1.0, 1.0, 1.0], 4200.0),
        ([0.5, 1.0, 1.0, 1.0], math.nan),
        ([0.5, 1.0, 1.0, 1.0], -1001.0),
    ],
    ids=[
        'above-1',
        'below-0',
        'nan-melt',
        'nan-above-the-base',
        'above-1-at-the-top',
        'no-melting-interval',
        'nan-solidus',
        'solidus-below-0-K',
    ],
)
def test_an_impossible_state_of_the_mantle_base_raises(phi, solidus):
    """A melt fraction outside 0 to 1 in any cell and a solidus not between 0 K and the liquidus
    raise the error that stops a run, and the row keeps its values."""
    out = SimpleNamespace(phi_stag=np.array(phi), r_basic=R_BASIC)
    row = {}
    with pytest.raises(MantleBaseError, match='state of the mantle base out of range'):
        write_transition_columns(row, _solver(solidus), out, 0.4)
    assert row == {}


@pytest.mark.parametrize(
    ('second_node', 'bed'),
    [(2.9e6, r'-1e\+05'), (4.1e6, r'1.1e\+06')],
    ids=['below-the-core', 'above-the-surface'],
)
def test_a_bed_outside_the_mantle_raises(second_node, bed):
    """Nodes out of order give a bed of negative thickness or one thicker than the mantle [m]."""
    r_basic = np.array([3.0e6, second_node, 4.0e6])
    out, row = SimpleNamespace(phi_stag=np.array([0.2, 0.9]), r_basic=r_basic), {}
    with pytest.raises(MantleBaseError, match=f'bed {bed} m'):
        write_transition_columns(row, _solver(), out, 0.4)
    assert row == {}


def test_constant_properties_write_no_columns():
    """Without entropy tables there is no melting interval, and the row stays as it was; the same
    call with tables writes the 4 columns."""
    out = SimpleNamespace(phi_stag=np.ones(4), r_basic=R_BASIC)
    row, with_tables = {'phi_cmb': 0.0}, {'phi_cmb': 0.0}
    write_transition_columns(row, SimpleNamespace(entropy_eos=None), out, 0.4)
    write_transition_columns(with_tables, _solver(), out, 0.4)
    assert row == {'phi_cmb': 0.0}
    assert len(with_tables) == 4 and with_tables['phi_cmb'] == pytest.approx(1.0)
