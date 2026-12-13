"""Tests for the check of the escape shares of a step against its capped loss.

Module under test: ``proteus.escape.wrapper`` (``check_escape_shares`` in ``run_escape``).
The case is the last row of a 1 Earth-mass run (``tests/data/escape/o_trace_case32``).

Related documentation:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
"""

from __future__ import annotations

import copy

import pytest

from tests.helpers._o_trace_cases import CASE32_DT_YR, o_trace_case

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]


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


def _dummy_step(case32):
    config, row = case32
    config = copy.deepcopy(config)
    config.escape.module = 'dummy'
    config.escape.dummy.rate = row['esc_rate_total']
    return config, copy.deepcopy(row)


@pytest.mark.physics_invariant
def test_shares_three_times_the_cap_stop_the_step(case32, monkeypatch):
    """Escaping fractions that sum to 3 remove 3 times the capped loss: run_escape raises
    before it writes any element total, floor-ledger column or credit."""
    from proteus.escape.wrapper import run_escape

    config, hf = _dummy_step(case32)
    keys = [k for k in hf if k.endswith(('_kg_total', '_kg_floor_deleted'))]
    keys.append('esc_kg_cumulative')
    old = {k: hf[k] for k in keys}
    _scaled_fractions(monkeypatch, 3.0)
    with pytest.raises(RuntimeError, match='more than its capped loss'):
        run_escape(config, hf, dt=CASE32_DT_YR)
    assert len(keys) > 10
    assert {k: hf[k] for k in keys} == old


def test_shares_below_the_cap_pass_and_the_credit_follows_the_drop(case32, monkeypatch):
    """Escaping fractions that sum to 0.3 are not caught; the step removes 0.3 of the
    capped loss and the credit is the mass that left, not the cap."""
    from proteus.escape.wrapper import limit_escape_step, run_escape
    from proteus.utils.constants import element_list

    config, hf = _dummy_step(case32)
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


pytest.importorskip('hypothesis')
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

_KG = st.floats(min_value=0.0, max_value=1.0e19)
_RATE = st.floats(min_value=0.0, max_value=1.0e6)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    reservoir=st.sampled_from(['outgas', 'bulk', 'pxuv']),
    vapourise=st.booleans(),
    frozen=st.booleans(),
    noble=st.fixed_dictionaries({'He': _KG, 'Ar': _KG}),
    vapour=st.fixed_dictionaries({'Si': _KG, 'Mg': _KG}),
    rates=st.fixed_dictionaries({e: _RATE for e in ('H', 'O', 'C', 'N', 'S', 'He', 'Si')}),
    trapped=st.floats(min_value=0.0, max_value=0.5),
    dt=st.floats(min_value=1.0, max_value=1.0e5),
)
def test_real_steps_pass_the_share_check(
    case32, reservoir, vapourise, frozen, noble, vapour, rates, trapped, dt
):
    """run_escape on the case row passes the share check over the 3 reservoirs, with and
    without rock vapour, with noble gases, on a molten and a frozen mantle, and with
    trapped H and O."""
    import attrs

    import proteus.escape.wrapper as wrapper
    from proteus.utils.constants import element_list

    base, row = case32
    scheme = 'dispatcher' if reservoir == 'pxuv' else 'el'
    zeph = attrs.evolve(base.escape.zephyrus, scheme=scheme)
    config = attrs.evolve(
        base,
        escape=attrs.evolve(base.escape, zephyrus=zeph, reservoir=reservoir),
        outgas=attrs.evolve(base.outgas, vapourise=vapourise),
    )
    hf = {k: (0.0 if v is None else v) for k, v in row.items()}
    for g, kg in {**noble, **(vapour if vapourise else {})}.items():
        hf[f'{g}_kg_total'] = hf[f'{g}_kg_atm'] = kg
    for e in ('H', 'O'):
        hf[f'{e}_kg_trapped'] = trapped * (hf[f'{e}_kg_total'] - hf[f'{e}_kg_atm'])

    def set_rates(*args, **kwargs):
        hf.update({f'esc_rate_{e}': rates.get(e, 0.0) for e in element_list})
        hf['esc_rate_total'] = sum(rates.values())

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(wrapper, 'run_escape_module', set_rates)
        wrapper.run_escape(config, hf, dt=dt, atmosphere_only=frozen)
    assert hf['esc_step_kg'] >= 0.0
    assert all(hf[f'{e}_kg_total'] >= 0.0 for e in element_list)
