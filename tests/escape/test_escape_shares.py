"""Tests for the check of the escape shares of a step against its capped loss.

Module under test: ``proteus.escape.wrapper`` (``check_escape_shares`` in ``run_escape``).
The case is the last row of a 1 Earth-mass run (``tests/data/escape/o_trace_case32``).

Related documentation:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
"""

from __future__ import annotations

import copy

import pytest

from tests.helpers._o_trace_cases import CASE32_DT_YR, dummy_escape_case, o_trace_case

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]


@pytest.fixture(scope='module')
def case32():
    return o_trace_case()


def _scaled_fractions(monkeypatch, factor):
    import proteus.escape.wrapper as wrapper

    real = wrapper.escaping_fractions
    monkeypatch.setattr(
        wrapper,
        'escaping_fractions',
        lambda *a: {e: factor * f for e, f in real(*a).items()},
    )


@pytest.mark.physics_invariant
def test_shares_three_times_the_cap_stop_the_step(case32, monkeypatch):
    """Escaping fractions that sum to 3 remove 3 times the capped loss: run_escape raises
    before it writes any element total, floor-ledger column or credit."""
    from proteus.escape.wrapper import run_escape

    config, hf = dummy_escape_case(case32)
    keys = [k for k in hf if k.endswith(('_kg_total', '_kg_floor_deleted'))]
    keys.append('esc_kg_cumulative')
    old = {k: hf[k] for k in keys}
    _scaled_fractions(monkeypatch, 3.0)
    with pytest.raises(RuntimeError, match='more than its capped loss'):
        run_escape(config, hf, dt=CASE32_DT_YR)
    assert len(keys) > 10
    assert {k: hf[k] for k in keys} == old


@pytest.mark.physics_invariant
def test_a_credit_below_the_escaped_mass_stops_the_step(case32, monkeypatch):
    """With the share check off, escaping fractions that sum to 3 drop the totals by 3 times
    the capped loss; the credit, held to the cap, differs from that mass and the step raises."""
    import proteus.escape.wrapper as wrapper

    config, hf = dummy_escape_case(case32)
    _scaled_fractions(monkeypatch, 3.0)
    monkeypatch.setattr(wrapper, 'check_escape_shares', lambda *a: None)
    cum = hf['esc_kg_cumulative']
    with pytest.raises(RuntimeError, match='Escape credit'):
        wrapper.run_escape(config, hf, dt=CASE32_DT_YR)
    assert hf['esc_kg_cumulative'] == cum


def test_shares_below_the_cap_pass_and_the_credit_follows_the_drop(case32, monkeypatch):
    """Escaping fractions that sum to 0.3 are not caught; the step removes 0.3 of the
    capped loss and the credit is the mass that left, not the cap."""
    from proteus.escape.wrapper import limit_escape_step, run_escape
    from proteus.utils.constants import element_list

    config, hf = dummy_escape_case(case32)
    _scaled_fractions(monkeypatch, 0.3)
    before = sum(hf[f'{e}_kg_total'] for e in element_list)
    cum0 = hf['esc_kg_cumulative']
    run_escape(config, hf, dt=CASE32_DT_YR)
    drop = before - sum(hf[f'{e}_kg_total'] for e in element_list)
    assert hf['esc_kg_cumulative'] - cum0 == pytest.approx(drop, rel=1e-9)
    cap = limit_escape_step(
        copy.deepcopy(case32[1]),
        CASE32_DT_YR,
        config.escape.effective_reservoir,
        max_frac=config.escape.step_max_frac,
        min_thresh=config.outgas.mass_thresh,
        config=config,
    )
    assert drop == pytest.approx(0.3 * cap, rel=1e-6)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('share', 'raises'), [(6.0, False), (7.0, False), (7.01, True)])
def test_a_share_above_the_reachable_mass_stops_the_step(share, raises):
    """10 kg of H with 4 kg unreachable: a share up to 6 kg plus the 1 kg tolerance passes."""
    from proteus.escape.wrapper import check_escape_shares

    args = ({'H': 10.0}, {'H': 4.0}, {'H': (share, 0.0)}, 100.0)
    if raises:
        with pytest.raises(RuntimeError, match='that escape can reach') as err:
            check_escape_shares(*args)
        assert 'share of H' in str(err.value)
    else:
        check_escape_shares(*args)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('sum_kg', 'raises'), [(100.0, False), (101.0, False), (101.5, True)])
def test_the_sum_check_allows_one_kilogram(sum_kg, raises):
    """Shares of 2 elements with small totals: their sum may pass the cap by 1 kg."""
    from proteus.escape.wrapper import check_escape_shares

    before = {'H': 1.0e3, 'C': 1.0e3}
    args = (before, {'H': 0.0, 'C': 0.0}, {'H': (50.0, 0.0), 'C': (sum_kg - 50.0, 0.0)}, 100.0)
    if raises:
        with pytest.raises(RuntimeError, match='more than its capped loss') as err:
            check_escape_shares(*args)
        assert '1.015000e+02 kg' in str(err.value)
    else:
        check_escape_shares(*args)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('h_share', 'raises'), [(0.9e15, False), (1.5e15, True)])
def test_a_negative_share_does_not_hide_a_share_over_the_cap(h_share, raises):
    """C rises from 1e15 kg to its unreachable 2e15 kg (share -1e15 kg) in the step in which
    H loses h_share: only the positive shares count against the cap of 1e15 kg."""
    from proteus.escape.wrapper import check_escape_shares

    before, locked = {'H': 1.0e18, 'C': 1.0e15}, {'H': 0.0, 'C': 2.0e15}
    args = (before, locked, {'H': (h_share, 0.0), 'C': (-1.0e15, 0.0)}, 1.0e15)
    if raises:
        with pytest.raises(RuntimeError, match='more than its capped loss') as err:
            check_escape_shares(*args)
        assert '1.500000e+15 kg' in str(err.value)
    else:
        check_escape_shares(*args)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('excess', 'raises'), [(2.9e7, False), (3.1e7, True)])
def test_the_sum_check_scales_with_the_cap_and_the_totals(excess, raises):
    """Cap 1e19 kg and 2 totals of 1e19 kg: the slack is 1e-12 of the cap plus 1e-12 of
    each total, 3e7 kg."""
    from proteus.escape.wrapper import check_escape_shares

    shares = {'H': (5.0e18, 0.0), 'C': (5.0e18 + excess, 0.0)}
    args = ({'H': 1.0e19, 'C': 1.0e19}, {'H': 0.0, 'C': 0.0}, shares, 1.0e19)
    if raises:
        with pytest.raises(RuntimeError, match='more than its capped loss'):
            check_escape_shares(*args)
    else:
        check_escape_shares(*args)
    assert sum(sh for sh, _ in shares.values()) > 1.0e19


@pytest.mark.parametrize('bad', ['share', 'cap'])
def test_non_finite_shares_and_caps_skip_their_check(bad):
    """A non-finite share is left out of both checks and a non-finite cap skips the sum
    check; the split check of the floor ledger and the mass checks of the run cover them."""
    from proteus.escape.wrapper import check_escape_shares

    nan = float('nan')
    parts = {'H': (nan if bad == 'share' else 1.0e3, 0.0), 'C': (1.0e3, 0.0)}
    cap = nan if bad == 'cap' else 1.0e4
    assert check_escape_shares({'H': 1e4, 'C': 1e4}, {'H': 0.0, 'C': 0.0}, parts, cap) is None
    with pytest.raises(RuntimeError, match='that escape can reach'):
        check_escape_shares({'H': 1e4, 'C': 1e2}, {'H': 0.0, 'C': 0.0}, parts, nan)


@pytest.mark.physics_invariant
def test_the_share_check_bounds_each_share_by_the_reachable_mass(case32, monkeypatch):
    """run_escape passes the unreachable mass of each element to the share check, so a share
    is bounded by the reachable mass: with 1e15 kg of trapped O the check gets 1e15 kg for O."""
    import proteus.escape.wrapper as wrapper
    from proteus.outgas.trapping import unreachable_mass

    config, hf = dummy_escape_case(case32)
    hf['O_kg_trapped'] = 1.0e15
    seen = []
    real = wrapper.check_escape_shares
    monkeypatch.setattr(
        wrapper, 'check_escape_shares', lambda *a: (seen.append(a[1]), real(*a))[1]
    )
    wrapper.run_escape(config, copy.deepcopy(hf), dt=CASE32_DT_YR)
    assert len(seen) == 1
    assert seen[0]['O'] == unreachable_mass(hf, 'O', config) == pytest.approx(1.0e15, rel=1e-12)
