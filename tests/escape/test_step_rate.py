"""Tests of the escape rate that sizes the loss of one step (``escape.step_rate``).

Source: ``proteus.escape.step_rate`` and its use in ``proteus.escape.wrapper.run_escape``.
The planet is ``input/dummy.toml`` with a given escape rate at the end of each step.

Contract clauses checked:
  - ``mean`` books dt (r_start + r_end) / 2: exact for a linear rate, order 2 in the step
  - the booked mass lies between dt min(r) and dt max(r), scaled by the step cap
  - element shares, ledger and atmosphere agree with the booked mass
  - the end rate counts alone when the row before has no rate of the same atmosphere
  - ``end`` books dt r_end, whatever the row before reports
"""

from __future__ import annotations

import copy
import functools
import json
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from helpers import PROTEUS_ROOT, assert_legend_clear

from proteus.config import read_config_object
from proteus.escape.step_rate import (
    NO_RATE,
    RATE_EXCHANGING,
    RATE_FROZEN,
    RATE_KEYS,
    check_mean_loss,
)
from proteus.escape.wrapper import run_escape
from proteus.outgas.common import element_masses_from_species
from proteus.outgas.wrapper import run_crystallized, run_desiccated
from proteus.utils.constants import element_list, secs_per_year

pytest.importorskip('hypothesis')
from hypothesis import HealthCheck, example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

SHARES = {'H': 0.1, 'O': 0.7, 'C': 0.15, 'N': 0.05}  # element mass fractions of the atmosphere


@functools.cache
def _base():
    return read_config_object(PROTEUS_ROOT / 'input' / 'dummy.toml')


def _planet(step_rate='mean', atm_kg=1.0e21, dissolved=4.0, **row):
    """Config and row of a planet with ``atm_kg`` in the air and ``dissolved`` times that in
    the melt."""
    config = copy.deepcopy(_base())
    config.escape.step_rate = step_rate
    config.escape.reservoir = 'outgas'
    hf = {f'{e}_kg_{r}': 0.0 for e in element_list for r in ('atm', 'total', 'solid')}
    for e, share in SHARES.items():
        hf[f'{e}_kg_atm'] = share * atm_kg
        hf[f'{e}_kg_total'] = (1.0 + dissolved) * share * atm_kg
    hf.update(M_atm=atm_kg, R_int=6.4e6, gravity=9.8, P_surf=200.0, Time=0.0)
    return config, hf | row


def _step(config, hf, rate, dt, **kwargs):
    """Run escape over ``dt`` [yr] with ``rate`` [kg s-1] at the end; return the booked mass."""
    config.escape.dummy.rate = rate
    run_escape(config, hf, dt=dt, **kwargs)
    return hf['esc_step_kg']


def _seed(hf, rate, state=RATE_EXCHANGING, shares=SHARES):
    """Let the row before report ``rate`` [kg s-1], split by ``shares``, for the atmosphere
    ``state``."""
    hf.update({f'esc_rate_{e}': rate * shares.get(e, 0.0) for e in element_list})
    hf.update(esc_rate_total=rate, esc_rate_state=state)


def _set_module_rates(monkeypatch, rates, columns=None):
    """Replace the escape module by one that gives ``rates`` {element: kg s-1}, then sets
    ``columns``."""

    def module(config, hf_row, *args, **kwargs):
        hf_row.update({f'esc_rate_{e}': rates.get(e, 0.0) for e in element_list})
        hf_row['esc_rate_total'] = sum(rates.values())
        hf_row.update(columns or {})

    monkeypatch.setattr('proteus.escape.wrapper.run_escape_module', module)


def _total(hf):
    return sum(hf[f'{e}_kg_total'] for e in element_list)


def _escaped(step_rate, rate, times):
    """Escaped mass [kg] over ``times`` [yr] for ``rate(t)``, from a row with ``rate(times[0])``."""
    config, hf = _planet(step_rate)
    _seed(hf, rate(times[0]))
    for t0, t1 in zip(times[:-1], times[1:]):
        _step(config, hf, rate(t1), t1 - t0)
    return hf['esc_kg_cumulative']


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_rate_that_falls_linearly_to_zero_is_booked_exactly(validation_plot):
    """A rate r0 (1 - t/T) over uneven steps loses r0 T / 2 (analytical) to 1e-12.

    The last step ends at a rate of 0 and still books half of its first rate. The end rate
    alone misses by more than 10 %.
    """
    r0, span = 1.0e6, 1.0e5
    times = span * np.array([0.0, 0.05, 0.3, 0.42, 0.8, 1.0])
    exact = 0.5 * r0 * span * secs_per_year

    def rate(t):
        return r0 * (1.0 - t / span)

    assert _escaped('mean', rate, times) == pytest.approx(exact, rel=1e-12)
    assert _escaped('end', rate, times) < 0.9 * exact

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.plot(times / 1e6, rate(times) / 1e6, '-', label='prescribed rate')
        for step_rate, style in (('mean', '--'), ('end', ':')):
            mass = [_escaped(step_rate, rate, times[: i + 1]) for i in range(1, len(times))]
            used = np.diff(mass, prepend=0.0) / (np.diff(times) * secs_per_year)
            ax.stairs(
                used / 1e6,
                times / 1e6,
                baseline=None,
                ls=style,
                lw=2,
                label=f'{step_rate} rate',
            )
        ax.set_xlabel('Time [Myr]')
        ax.set_ylabel(r'Escape rate [$10^6$ kg s$^{-1}$]')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'escape_step_rate_linear')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_error_of_the_escaped_mass_has_order_two_in_the_step(validation_plot):
    """A rate r0 exp(-t/tau) over 1 step of 0.01 to 1 tau against its integral.

    The trapezoid rule errs by dt^2 / (12 tau^2), within 1 % up to 0.3 tau, with slope 2 in
    dt; the end rate errs by dt / (2 tau) with slope 1. Both slopes hold within 0.05. A step
    of 5 tau does not resolve the rate: +153.39 % for the mean, -96.61 % for the end rate.
    """
    r0, tau = 1.0e6, 1.0e6
    x = np.geomspace(0.01, 1.0, 9)

    def error(step_rate, x=x):
        exact = r0 * tau * -np.expm1(-x) * secs_per_year
        lost = [_escaped(step_rate, lambda t: r0 * np.exp(-t / tau), [0.0, d * tau]) for d in x]
        return np.array(lost) / exact - 1.0

    mean, end = error('mean'), error('end')
    assert np.all(mean > 0.0) and np.all(end < 0.0)  # convex rate: chord above, end below
    short = x <= 0.3
    np.testing.assert_allclose(mean[short], x[short] ** 2 / 12.0, rtol=1e-2)
    assert np.polyfit(np.log(x), np.log(mean), 1)[0] == pytest.approx(2.0, abs=0.05)
    assert np.polyfit(np.log(x), np.log(-end), 1)[0] == pytest.approx(1.0, abs=0.05)
    coarse = np.array([5.0])
    assert error('mean', coarse)[0] == pytest.approx(1.5339, abs=1e-4)
    assert error('end', coarse)[0] == pytest.approx(-0.9661, abs=1e-4)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.plot(x, x / 2.0, '-', label=r'$\Delta t / (2\tau)$')
        ax.plot(x, x**2 / 12.0, '--', label=r'$\Delta t^2 / (12\tau^2)$')
        ax.plot(x, -end, 'o', mfc='none', label='end rate')
        ax.plot(x, mean, 's', mfc='none', label='mean rate')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(r'Step length $\Delta t / \tau$')
        ax.set_ylabel('Error of escaped mass')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'escape_step_rate_order')


@pytest.mark.parametrize('ratio', [1.0, 4.0, 0.25])
@pytest.mark.parametrize(
    'star, air', [(1.0, 0.0), (0.8, 0.2), (0.7, 0.3), (0.5, 0.5), (0.0, 1.0)]
)
@pytest.mark.physics_invariant
def test_the_mean_enlarges_the_error_of_the_one_row_delay_of_the_atmosphere(star, air, ratio):
    """A rate exp(-star t - air t'), t' the time of the row before, over a step h = 1e-4 that
    follows a step p = ratio h; star + air = 1, and all times are in units of tau.

    To first order the end rate errs by (air - star) h / 2 and the mean by air (h + p) / 2,
    both within 2e-3 h. The mean is the better one only for star > (2 + p / h) air.
    """
    r0, tau, h = 1.0e6, 1.0e6, 1.0e-4
    rates = {0.0: r0 * np.exp(air * ratio * h), h * tau: r0 * np.exp(-star * h)}
    exact = r0 * tau * -np.expm1(-h) * secs_per_year
    end, mean = (_escaped(s, rates.get, [0.0, h * tau]) / exact - 1.0 for s in ('end', 'mean'))
    assert end == pytest.approx(0.5 * h * (air - star), abs=2e-3 * h)
    assert mean == pytest.approx(0.5 * h * air * (1.0 + ratio), abs=2e-3 * h)
    assert (abs(mean) < abs(end)) == (star > (2.0 + ratio) * air)


_RATE = st.one_of(st.just(0.0), st.floats(min_value=1.0e-3, max_value=1.0e12))


@pytest.mark.physics_invariant
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    start=_RATE,
    end=_RATE,
    dt=st.floats(min_value=1.0, max_value=1.0e8),
    frozen=st.booleans(),
    reservoir=st.sampled_from(['outgas', 'bulk']),
)
@example(start=0.0, end=0.0, dt=1.0e5, frozen=False, reservoir='outgas')
@example(start=1.0e6, end=1.0e6, dt=1.0e5, frozen=False, reservoir='outgas')
@example(start=1.0e6, end=0.0, dt=1.0e5, frozen=True, reservoir='outgas')
@example(start=1.0e12, end=1.0e11, dt=1.0e8, frozen=False, reservoir='outgas')
def test_the_booked_mass_lies_between_the_two_rates(start, end, dt, frozen, reservoir):
    """Over all rates and steps: dt min(r) <= booked <= dt max(r), or the step cap; the
    element totals lose the booked mass; the row reports the end rate."""
    config, hf = _planet()
    config.escape.reservoir = reservoir
    _seed(hf, start, RATE_FROZEN if frozen else RATE_EXCHANGING)
    before = _total(hf)
    booked = _step(config, hf, end, dt, atmosphere_only=frozen)

    held = before if reservoir == 'bulk' and not frozen else 1.0e21
    cap, low, high = 0.25 * held, *sorted((start, end))
    span = dt * secs_per_year
    slack = 2.0 + 1e-12 * before
    assert min(low * span, cap) - slack <= booked <= min(high * span, cap) + slack
    assert booked == pytest.approx(min(0.5 * (start + end) * span, cap), rel=1e-12, abs=slack)
    assert before - _total(hf) == pytest.approx(booked, abs=slack)
    assert hf['esc_kg_cumulative'] == booked
    assert hf['esc_rate_total'] == end
    assert hf['esc_rate_state'] == (RATE_FROZEN if frozen else RATE_EXCHANGING)


@pytest.mark.physics_invariant
def test_each_element_loses_its_own_mean_rate_under_the_dispatcher(monkeypatch):
    """With the composition of the wind base (pxuv), each element loses dt (r0 + r1) / 2 of its
    own rate, not the end shares of the bulk loss."""
    config, hf = _planet()
    config.escape.module = 'zephyrus'
    config.escape.reservoir = 'pxuv'
    start, end = {'H': 3.0e5, 'O': 1.0e5}, {'H': 1.0e5, 'O': 5.0e5}

    _seed(hf, 4.0e5, shares={e: r / 4.0e5 for e, r in start.items()})
    before = {e: hf[f'{e}_kg_total'] for e in element_list}
    _set_module_rates(monkeypatch, end)
    run_escape(config, hf, dt=1.0e5)
    lost = {e: before[e] - hf[f'{e}_kg_total'] for e in element_list}
    span = 1.0e5 * secs_per_year
    assert lost['H'] == pytest.approx(2.0e5 * span, rel=1e-9)
    assert lost['O'] == pytest.approx(3.0e5 * span, rel=1e-9)
    assert abs(lost['H'] - 5.0e5 / 6.0 * span) > 0.5 * lost['H']  # end shares of the mean bulk
    assert lost['C'] == lost['N'] == 0.0


@pytest.mark.parametrize(
    ('reservoir', 'frozen'), [('outgas', False), ('bulk', False), ('bulk', True)]
)
@pytest.mark.physics_invariant
def test_the_mean_loss_has_the_composition_of_the_present_reservoir(reservoir, frozen):
    """Each element loses its share of the mean bulk loss in the reservoir of this step, not in
    the gas of the row before; the row reports the rates at the end."""
    config, hf = _planet()
    config.escape.reservoir = reservoir
    whole = {'H': 0.3, 'O': 0.4, 'C': 0.1, 'N': 0.2}  # the melt differs from the air
    hf.update({f'{e}_kg_total': x * 5.0e21 for e, x in whole.items()})
    old = {'H': 0.55, 'O': 0.2, 'C': 0.18, 'N': 0.07}
    _seed(hf, 3.0e6, RATE_FROZEN if frozen else RATE_EXCHANGING, old)
    before = {e: hf[f'{e}_kg_total'] for e in SHARES}
    booked = _step(config, hf, 1.0e6, 1.0e5, atmosphere_only=frozen)
    shares = whole if reservoir == 'bulk' and not frozen else SHARES
    span = 1.0e5 * secs_per_year
    assert booked == pytest.approx(2.0e6 * span, rel=1e-9)
    for e, share in shares.items():
        lost = before[e] - hf[f'{e}_kg_total']
        assert lost == pytest.approx(share * 2.0e6 * span, rel=1e-6), e
        assert abs(share - (0.75 * old[e] + 0.25 * share)) > 1e-2 * share, e  # averaged rates
        assert hf[f'esc_rate_{e}'] == pytest.approx(share * 1.0e6, rel=1e-9), e


@pytest.mark.physics_invariant
def test_an_element_that_runs_out_bounds_the_mean_loss(monkeypatch):
    """The air holds less H than the mean H rate asks for: the step takes all of that H and the
    mean of O, which is less than the loss at either rate, and does not stop the run."""
    config, hf = _gas_planet()
    h_air = 1.0e17
    hf['H_kg_atm'] = h_air
    start, end = {'H': 2.0e6, 'O': 1.0e6}, {'H': 1.0e6, 'O': 3.0e6}
    _seed(hf, 3.0e6, shares={e: r / 3.0e6 for e, r in start.items()})
    before = {e: hf[f'{e}_kg_total'] for e in SHARES}
    _set_module_rates(monkeypatch, end)
    run_escape(config, hf, dt=1.0e4)
    span = 1.0e4 * secs_per_year
    assert before['H'] - hf['H_kg_total'] == pytest.approx(h_air, rel=1e-6)
    assert before['O'] - hf['O_kg_total'] == pytest.approx(2.0e6 * span, rel=1e-6)
    assert hf['esc_step_kg'] == pytest.approx(h_air + 2.0e6 * span, rel=1e-6)
    assert hf['esc_step_kg'] < 0.9 * 3.0e6 * span


@pytest.mark.physics_invariant
def test_the_cap_follows_the_mean_request_and_the_next_step_the_end_rate():
    """The mean asks for more than the cap, the end rate alone for less: the loss is capped,
    the row keeps the uncapped request, and the limit of the next step takes the end rate."""
    config, hf = _planet()
    air, span = 1.0e21, 1.0e5 * secs_per_year
    start, end = 0.8 * air / span, 0.2 * air / span
    _seed(hf, start)
    interior_o = SimpleNamespace(escape_dt_limit=np.inf)
    assert _step(config, hf, end, 1.0e5, interior_o=interior_o) == pytest.approx(0.25 * air)
    assert hf['esc_clamp_frac'] == pytest.approx(0.5, rel=1e-9)
    assert interior_o.escape_dt_limit == pytest.approx(1.0e5 * 0.25 * 0.75 / 0.2, rel=1e-6)


@pytest.mark.physics_invariant
def test_the_atmosphere_of_a_frozen_mantle_loses_what_a_rate_falling_to_zero_books():
    """Escape stops within the step (end rate 0): the frozen atmosphere shrinks by the booked
    mass, as the element totals do."""
    config, hf = _planet()
    _seed(hf, 2.0e7, RATE_FROZEN)
    before = _total(hf)
    booked = _step(config, hf, 0.0, 1.0e5, atmosphere_only=True)
    assert booked == pytest.approx(1.0e7 * 1.0e5 * secs_per_year, rel=1e-12)
    run_crystallized(config, hf, 1.0e5)
    air = sum(hf[f'{e}_kg_atm'] for e in element_list)
    assert 1.0e21 - air == pytest.approx(booked, rel=1e-9)
    assert before - _total(hf) == pytest.approx(booked, rel=1e-9)
    assert hf['P_surf'] == pytest.approx(200.0 * (1.0 - booked / 1.0e21), rel=1e-12)


@pytest.mark.parametrize(
    ('state', 'frozen'),
    [(NO_RATE, False), (RATE_EXCHANGING, True), (RATE_FROZEN, False), (None, False)],
    ids=['no_rate_before', 'mantle_froze', 'mantle_remelted', 'older_file'],
)
@pytest.mark.physics_invariant
def test_the_end_rate_counts_alone_without_a_rate_of_the_same_atmosphere(state, frozen):
    """After a row with no rate, or with the rate of another atmosphere, the step books
    dt r_end; the next step books the mean."""
    config, hf = _planet(esc_rate_total=9.0e6, **{f'esc_rate_{e}': 1.0e6 for e in SHARES})
    if state is not None:
        hf['esc_rate_state'] = state
    span = 1.0e4 * secs_per_year
    booked = _step(config, hf, 1.0e6, 1.0e4, atmosphere_only=frozen)
    assert booked == pytest.approx(1.0e6 * span, rel=1e-9)
    booked = _step(config, hf, 3.0e6, 1.0e4, atmosphere_only=frozen)
    assert booked == pytest.approx(2.0e6 * span, rel=1e-9)


@pytest.mark.parametrize('bare_rate', [1.0e10, 0.0], ids=['rate_refused', 'rate_zero'])
@pytest.mark.parametrize('bare_kg', [9.0e15, 0.0, np.nan], ids=['thin', 'empty', 'unreadable'])
@pytest.mark.physics_invariant
def test_gas_that_returns_after_a_bare_step_escapes_at_its_end_rate(bare_rate, bare_kg):
    """A capped step empties the air below the mass threshold, the next step finds a reservoir
    that is thin, empty or unreadable and reports no rate, whether the module asks for a loss
    or not; gas that returns later escapes at dt r_end, not at half of it."""
    # The threshold is 1e16 kg with the default stop at 3 bar; the melt keeps every element.
    config, hf = _planet(atm_kg=1.2e16, dissolved=1.0e3)
    _seed(hf, 1.0e10)
    booked = _step(config, hf, 1.0e10, 1.0e3)
    assert booked == pytest.approx(0.25 * 1.2e16, rel=1e-6)
    for e, share in SHARES.items():
        hf[f'{e}_kg_atm'] = share * bare_kg
    before = _total(hf)
    for _ in range(2):  # the row before the second step has no rate
        assert _step(config, hf, bare_rate, 1.0e3) == 0.0
    assert _total(hf) == before
    assert hf['esc_rate_total'] == hf['esc_rate_state'] == 0.0
    for e, share in SHARES.items():
        hf[f'{e}_kg_atm'] = share * 1.0e21
        hf[f'{e}_kg_total'] = share * 5.0e21
    booked = _step(config, hf, 1.0e6, 1.0e3)
    assert booked == pytest.approx(1.0e9 * secs_per_year, rel=1e-4)


@pytest.mark.parametrize('bare_rate', [2.0e6, 0.0], ids=['rate', 'rate_zero'])
@pytest.mark.parametrize(
    'air_kg',
    [{f'{e}_kg_atm': s * kg for e, s in SHARES.items()} for kg in (9e14, 0.0, np.nan, np.inf)]
    + [{'H_kg_atm': -1.0e18}],
    ids=['thin', 'empty', 'nan', 'inf', 'negative_h'],
)
@pytest.mark.physics_invariant
def test_a_melt_that_feeds_escape_gives_no_start_rate_without_an_atmosphere(bare_rate, air_kg):
    """With ``reservoir = "bulk"`` the melt covers the loss of a planet without valid air. Such
    a step books dt r_end, and so does the step after the gas returns."""
    config, hf = _planet()
    config.escape.reservoir = 'bulk'
    _seed(hf, 1.0e7)
    hf.update(air_kg)
    span = 1.0e4 * secs_per_year
    assert _step(config, hf, bare_rate, 1.0e4) == pytest.approx(bare_rate * span, rel=1e-9)
    assert hf['esc_rate_total'] == bare_rate
    assert hf['esc_rate_state'] == NO_RATE
    hf.update({f'{e}_kg_atm': share * 1.0e21 for e, share in SHARES.items()})
    assert _step(config, hf, 1.0e6, 1.0e4) == pytest.approx(1.0e6 * span, rel=1e-9)
    assert _step(config, hf, 3.0e6, 1.0e4) == pytest.approx(2.0e6 * span, rel=1e-9)


@pytest.mark.parametrize(
    ('air_kg', 'state'),
    [((6000000000000000, 3099999999999997, 100000000000001, 100000000000000), RATE_EXCHANGING)]
    + [((9999999999999994, 1, 1, 1, 1), NO_RATE), ((1e308, 1e308), NO_RATE)],
    ids=['at_the_threshold', 'below_it', 'sum_overflows'],
)
@pytest.mark.physics_invariant
def test_the_atmosphere_has_the_mass_that_escape_draws_on(air_kg, state):
    """An atmosphere of 1e16 kg, the threshold, keeps its start rate, and one 2 kg lighter has
    none: the state follows the same sum as the reservoir, to the last digit."""
    config, hf = _planet()
    config.escape.reservoir = 'bulk'
    if state == RATE_EXCHANGING:
        air_kg = (*air_kg, 700000000000002)
        assert sum(air_kg) == 10**16
    _seed(hf, 1.0e3)
    hf.update({f'{e}_kg_atm': float(kg) for e, kg in zip(('H', 'O', 'C', 'N', 'S'), air_kg)})
    mean = 2.0e3 if state == RATE_EXCHANGING else 3.0e3
    assert _step(config, hf, 3.0e3, 1.0e3) == pytest.approx(
        mean * 1e3 * secs_per_year, rel=1e-6
    )
    assert hf['esc_rate_state'] == state


@pytest.mark.physics_invariant
def test_a_step_of_length_zero_gives_no_start_rate():
    """Such a step books nothing and reports no rate; the next step uses its end rate alone."""
    config, hf = _planet()
    _seed(hf, 5.0e6)
    assert _step(config, hf, 4.0e6, 0.0) == 0.0
    assert hf['esc_rate_state'] == NO_RATE
    assert _step(config, hf, 1.0e6, 1.0e4) == pytest.approx(1.0e10 * secs_per_year, rel=1e-9)


@pytest.mark.physics_invariant
def test_the_floor_and_the_trapped_mass_stay_outside_the_mean_loss():
    """N falls below the mass threshold and the floor deletes the rest of it; the C total is
    below its trapped mass and rises to it. The booked loss holds only what escape took."""
    config, hf = _planet(dissolved=0.0)
    hf.update(N_kg_atm=1.1e16, N_kg_total=1.1e16, C_kg_trapped=1.6e20, C_kg_total=1.5e20)
    air = {e: hf[f'{e}_kg_atm'] for e in SHARES}
    _seed(hf, 2.0e8)
    booked = _step(config, hf, 1.0e8, 5.0e4)
    asked = 1.5e8 * 5.0e4 * secs_per_year
    lost = {e: asked * kg / sum(air.values()) for e, kg in air.items()}
    assert lost['N'] > 1.0e15  # leaves less than the threshold of 1e16 kg
    assert hf['N_kg_total'] == 0.0
    assert hf['N_kg_floor_deleted'] == pytest.approx(1.1e16 - lost['N'], rel=1e-6)
    assert hf['C_kg_total'] == pytest.approx(1.6e20, rel=1e-12)
    assert booked == pytest.approx(lost['H'] + lost['O'] + lost['N'] - 1.0e19, rel=1e-9)


@pytest.mark.physics_invariant
def test_a_rate_of_zero_from_a_filled_atmosphere_is_a_start_rate():
    """Escape that is off for one step and then starts books dt (0 + r_end) / 2."""
    config, hf = _planet()
    _seed(hf, 5.0e6)
    assert _step(config, hf, 0.0, 1.0e4) == pytest.approx(2.5e10 * secs_per_year, rel=1e-9)
    assert _step(config, hf, 0.0, 1.0e4) == 0.0
    assert hf['esc_rate_state'] == RATE_EXCHANGING
    assert _step(config, hf, 1.0e6, 1.0e4) == pytest.approx(0.5e10 * secs_per_year, rel=1e-9)


@pytest.mark.physics_invariant
def test_gas_that_returns_right_after_desiccation_escapes_at_its_end_rate():
    """Outgassing empties the planet and trapped gas returns before the next escape step: the
    rate from before desiccation, 10 times higher, does not enter the mean."""
    config, hf = _planet()
    _seed(hf, 1.0e7)
    returned = {k: v for k, v in hf.items() if k.endswith(('_kg_atm', '_kg_total'))}
    run_desiccated({}, config, hf, False)
    assert hf['esc_rate_state'] == NO_RATE
    hf.update(returned, M_atm=1.0e21, P_surf=200.0)
    assert _step(config, hf, 1.0e6, 1.0e4) == pytest.approx(1.0e10 * secs_per_year, rel=1e-9)


@pytest.mark.parametrize('bad', [np.nan, np.inf])
@pytest.mark.physics_invariant
def test_an_end_rate_that_is_not_finite_never_enters_the_mean(monkeypatch, bad):
    """Such a step books nothing and marks its row as without a rate, so the next step uses
    its end rate alone."""
    config, hf = _planet()
    _seed(hf, 1.0e6, shares={'H': 1.0})
    before = _total(hf)
    _set_module_rates(monkeypatch, {'H': bad})
    run_escape(config, hf, dt=1.0e4)
    assert hf['esc_step_kg'] == 0.0
    assert _total(hf) == before
    assert hf['esc_rate_state'] == NO_RATE
    _set_module_rates(monkeypatch, {'H': 1.0e6})
    run_escape(config, hf, dt=1.0e4)
    assert hf['esc_step_kg'] == pytest.approx(1.0e10 * secs_per_year, rel=1e-9)


def _gas_planet(reservoir='pxuv'):
    """A planet with its gases, whose escape draws on ``reservoir``; ``pxuv`` takes the
    composition of the wind base."""
    config, hf = _planet()
    config.escape.zephyrus.scheme = 'dispatcher' if reservoir == 'pxuv' else 'el'
    config.escape.module, config.escape.reservoir = 'zephyrus', reservoir
    gases = {'H2O': 6.0e20, 'CO2': 3.0e20, 'N2': 1.0e20}
    air = element_masses_from_species(gases)
    hf.update({f'{g}_kg_atm': kg for g, kg in gases.items()})
    for e in SHARES:
        hf.update({f'{e}_kg_atm': air[e], f'{e}_kg_total': 5.0 * air[e]})
    return config, hf


@pytest.mark.physics_invariant
def test_a_rate_of_zero_from_rock_vapour_alone_is_no_start_rate(monkeypatch):
    """Escape over a frozen mantle cannot take the iron, 1e20 kg, that is left in the air. Its
    rate of 0 gives no start rate, so the step after the gas returns uses its end rate alone."""
    config, hf = _gas_planet()
    gas = {k: kg for k, kg in hf.items() if k.endswith('_kg_atm') and kg > 0.0}
    hf.update({k: 1.0e-8 * kg for k, kg in gas.items()}, Fe_kg_atm=1.0e20, Fe_kg_total=1.0e20)
    _seed(hf, 0.0, RATE_FROZEN)
    _set_module_rates(monkeypatch, {})
    run_escape(config, hf, dt=1.0e4, atmosphere_only=True)
    assert hf['esc_step_kg'] == 0.0
    assert hf['esc_rate_state'] == NO_RATE
    hf.update(gas)
    _set_module_rates(monkeypatch, {'O': 1.0e6})
    run_escape(config, hf, dt=1.0e4, atmosphere_only=True)
    assert hf['esc_step_kg'] == pytest.approx(1.0e10 * secs_per_year, rel=1e-6)


@pytest.mark.parametrize('frozen', [False, True], ids=['exchanging', 'frozen'])
@pytest.mark.parametrize('start_state', ['same', 'none'])
@pytest.mark.parametrize(
    ('n_start', 'n_end'), [(-5.0e4, -5.0e4), (-5.0e4, 3.0e5), (3.0e5, -5.0e4)]
)
@pytest.mark.physics_invariant
def test_a_negative_element_rate_counts_as_zero_in_the_mean(
    monkeypatch, n_start, n_end, start_state, frozen
):
    """Each N rate is held at 0 before the mean, and the other elements lose the mean of their
    own rates although the bulk rate holds the negative N rate; a step without a start rate
    takes the end rates in the same way."""
    config, hf = _gas_planet()
    start = {'H': 3.0e5, 'O': 1.0e5, 'N': n_start}
    end = {'H': 1.0e5, 'O': 5.0e5, 'N': n_end}
    state = RATE_FROZEN if frozen else RATE_EXCHANGING
    _seed(hf, 1.0, state if start_state == 'same' else NO_RATE, start)
    hf['esc_rate_total'] = sum(start.values())
    before = {e: hf[f'{e}_kg_total'] for e in SHARES}
    _set_module_rates(monkeypatch, end)
    held = sum(hf[f'{e}_kg_atm'] for e in SHARES)
    interior_o = SimpleNamespace(escape_dt_limit=np.inf)
    run_escape(config, hf, dt=1.0e5, atmosphere_only=frozen, interior_o=interior_o)
    lost = {e: before[e] - hf[f'{e}_kg_total'] for e in SHARES}
    first = start if start_state == 'same' else end
    span = 0.5e5 * secs_per_year
    due = {e: span * (max(0.0, first.get(e, 0.0)) + max(0.0, end.get(e, 0.0))) for e in SHARES}
    assert lost == pytest.approx(due, abs=1e10)
    taken, end_rate = sum(due.values()), sum(max(0.0, r) for r in end.values())
    assert hf['esc_clamp_frac'] == pytest.approx(taken / held, rel=1e-9)
    limit = 0.25 * (held - taken) / (end_rate * secs_per_year)
    assert interior_o.escape_dt_limit == pytest.approx(limit, rel=1e-9)
    assert hf['esc_rate_N'] == n_end
    assert hf['esc_rate_total'] == sum(end.values())


@pytest.mark.parametrize('frozen', [False, True], ids=['exchanging', 'frozen'])
@pytest.mark.physics_invariant
def test_one_unreadable_element_rate_debits_no_element(monkeypatch, frozen):
    """With a NaN rate of H beside a finite bulk rate and a rate of O the step takes nothing,
    and the next step uses its end rate alone."""
    config, hf = _gas_planet()
    _seed(hf, 4.0e5, RATE_FROZEN if frozen else RATE_EXCHANGING, {'H': 0.75, 'O': 0.25})
    before = _total(hf)
    _set_module_rates(monkeypatch, {'O': 1.0e6}, {'esc_rate_H': np.nan})
    run_escape(config, hf, dt=1.0e4, atmosphere_only=frozen)
    assert hf['esc_step_kg'] == 0.0
    assert _total(hf) == before
    assert hf['esc_rate_state'] == NO_RATE
    _set_module_rates(monkeypatch, {'O': 1.0e6})
    run_escape(config, hf, dt=1.0e4, atmosphere_only=frozen)
    assert hf['esc_step_kg'] == pytest.approx(1.0e10 * secs_per_year, rel=1e-9)


@pytest.mark.parametrize('frozen', [False, True], ids=['exchanging', 'frozen'])
@pytest.mark.parametrize('case', ['rock', 'light_o_total'])
@pytest.mark.physics_invariant
def test_the_round_off_of_a_large_inventory_does_not_stop_a_small_loss(
    monkeypatch, case, frozen
):
    """A loss of 3e11 kg of O passes from an air of 1e17 kg beside 2e24 kg of iron, and from an
    air that holds 4e4 times more O than the O total, as the dummy outgassing can give. The
    run stops if the ledger misses this loss, or the O total a loss of 3e8 kg."""
    from proteus.escape import wrapper

    config, hf = _gas_planet()
    state = RATE_FROZEN if frozen else RATE_EXCHANGING
    if case == 'rock':
        hf.update({k: 1.0e-4 * kg for k, kg in hf.items() if k.endswith(('_atm', '_total'))})
        hf['Fe_kg_total'] = 2.0e24
    else:
        hf['O_kg_total'] = 2.0e16
    _seed(hf, 100.0, state, {'O': 1.0})
    before = hf['O_kg_total']
    _set_module_rates(monkeypatch, {'O': 100.0})
    run_escape(config, hf, dt=100.0, atmosphere_only=frozen)
    asked = 1.0e4 * secs_per_year
    assert before - hf['O_kg_total'] == pytest.approx(asked, rel=1e-5)
    assert hf['esc_step_kg'] == pytest.approx(asked, rel=2e-3)  # 2e24 kg has steps of 3e8 kg
    assert hf['esc_rate_state'] == state

    calc = wrapper.calc_new_elements

    def nothing(row, *args, parts, **kwargs):
        calc(row, *args, parts=parts, **kwargs)
        parts['O'] = (0.0, 0.0)
        return {e: row[f'{e}_kg_total'] for e in parts}

    if case == 'rock':  # the planet total stays as it was, so the ledger books nothing
        monkeypatch.setattr(wrapper, 'readable_total', lambda row: 2.0e24)
    else:
        monkeypatch.setattr(wrapper, 'calc_new_elements', nothing)
    message = 'but the elements lost' if case == 'rock' else 'but the mean of'
    with pytest.raises(RuntimeError, match=message):
        run_escape(config, hf, dt=100.0 if case == 'rock' else 0.1, atmosphere_only=frozen)


@pytest.mark.parametrize('frozen', [False, True], ids=['exchanging', 'frozen'])
@pytest.mark.parametrize('reservoir', ['outgas', 'pxuv'])
@pytest.mark.physics_invariant
def test_an_unreadable_total_of_one_element_leaves_the_mean_of_the_others(
    monkeypatch, reservoir, frozen
):
    """A NaN total of N stays as it is, and H still loses its own share of the mean loss."""
    config, hf = _gas_planet(reservoir)
    shares = {e: hf[f'{e}_kg_atm'] / hf['M_atm'] for e in SHARES}
    _seed(hf, 1.0e6, RATE_FROZEN if frozen else RATE_EXCHANGING, shares)
    _set_module_rates(monkeypatch, {e: 3.0e6 * share for e, share in shares.items()})
    hf['N_kg_total'], before = np.nan, hf['H_kg_total']
    run_escape(config, hf, dt=1.0e5, atmosphere_only=frozen)
    lost = 2.0e6 * shares['H'] * 1.0e5 * secs_per_year
    assert before - hf['H_kg_total'] == pytest.approx(lost, rel=1e-6)
    assert np.isnan(hf['N_kg_total'])


@pytest.mark.parametrize('bad', [np.nan, np.inf, -1.0e6])
@pytest.mark.physics_invariant
def test_a_row_before_that_claims_an_invalid_rate_is_refused(bad):
    """A row marked with a rate of the same atmosphere that is not finite, or negative, stops
    the run before anything changes."""
    config, hf = _planet()
    _seed(hf, 1.0e6)
    hf['esc_rate_total'] = bad
    row = dict(hf)
    with pytest.raises(ValueError, match='esc_rate_total'):
        run_escape(config, hf, dt=1.0e4)
    np.testing.assert_equal(hf, row)


@pytest.mark.physics_invariant
def test_the_end_setting_ignores_the_row_before():
    """With ``end`` every step books dt r_end for any rate of the row before."""
    config, hf = _planet('end')
    for before, after in ((0.0, 4.0e6), (4.0e6, 1.0e6), (1.0e6, 0.0)):
        assert hf.get('esc_rate_total', 0.0) == before
        booked = _step(config, hf, after, 1.0e4)
        assert booked == pytest.approx(after * 1.0e4 * secs_per_year, rel=1e-9)
        assert hf['esc_rate_state'] == RATE_EXCHANGING


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'column', ['esc_rate_state', 'esc_rate_total', 'esc_rate_H', 'esc_rate_Si']
)
def test_a_resume_between_two_rows_books_the_same_mass(tmp_path, caplog, column):
    """The step after a resume books the mean, bit for bit as the run without a stop. A helpfile
    without ``column`` gives 1 warning and the end rate for the first step only."""
    from proteus.utils.coupler import (
        CreateHelpfileFromDict,
        ReadHelpfileFromCSV,
        WriteHelpfileToCSV,
        ZeroHelpfileRow,
        helpfile_path,
    )

    config, planet = _planet()
    hf = ZeroHelpfileRow() | planet
    _step(config, hf, 1.0e7 / 3.0, 1.0e4)
    WriteHelpfileToCSV(str(tmp_path), CreateHelpfileFromDict(hf))
    resumed = ReadHelpfileFromCSV(str(tmp_path)).iloc[-1].to_dict()
    span = 1.0e4 * secs_per_year
    booked = _step(config, hf, 7.0e6, 1.0e4)
    assert booked == pytest.approx(0.5 * (1.0e7 / 3.0 + 7.0e6) * span, rel=1e-9)
    assert _step(config, resumed, 7.0e6, 1.0e4) == booked
    np.testing.assert_equal({k: resumed[k] for k in hf}, hf)

    path = helpfile_path(str(tmp_path))
    pd.read_csv(path, sep='\t').drop(columns=column).to_csv(path, sep='\t', index=False)
    with caplog.at_level(logging.WARNING):
        older = ReadHelpfileFromCSV(str(tmp_path)).iloc[-1].to_dict()
        assert older['esc_rate_state'] == older[column] == 0.0
        assert _step(config, older, 7.0e6, 1.0e4) == pytest.approx(7.0e6 * span, rel=1e-9)
        assert _step(config, older, 1.0e6, 1.0e4) == pytest.approx(4.0e6 * span, rel=1e-9)
    assert sum(column in r.getMessage() for r in caplog.records) == 1


@pytest.mark.physics_invariant
def test_a_refused_row_keeps_its_ledger():
    """An invalid rate in the row before stops the run before the ledger starts anew."""
    config, hf = _planet()
    _seed(hf, np.nan)
    hf.update(esc_kg_cumulative=200.0, M_desiccated=7.0)
    row = dict(hf)
    with pytest.raises(ValueError, match='esc_rate_total'):
        run_escape(config, hf, dt=1.0e4)
    np.testing.assert_equal(hf, row)


# Bulk rate [kg s-1] and length [yr] of each step; the third one meets the cap, and before the
# last one the air is thinned below the mass threshold.
END_STEPS = (
    (2.0e6, 1.0e4),
    (3.1e6, 3.3e4),
    (1.0e9, 1.0e6),
    (0.0, 1.0e4),
    (5.0e5, 7.0e3),
    (1.0e6, 1.0e3),
)
END_FILE = PROTEUS_ROOT / 'tests' / 'data' / 'escape' / 'step_rate_end.json'


def _end_run(reservoir, frozen):
    """Escape columns, element masses and step limit that are not 0 after each of
    ``END_STEPS`` with the default setting, for escaping gas whose H share rises from step to step."""
    config, hf = _gas_planet(reservoir)
    config.escape.step_rate = _base().escape.step_rate
    interior_o, rows = SimpleNamespace(escape_dt_limit=np.inf), []
    for i, (rate, dt) in enumerate(END_STEPS):
        if i == len(END_STEPS) - 1:
            hf.update({f'{e}_kg_atm': 1.0e-6 * hf[f'{e}_kg_atm'] for e in SHARES})
            hf['M_atm'] *= 1.0e-6
        x_h = 0.1 + 0.1 * i
        rates = {'H': x_h * rate, 'O': (1.0 - x_h) * rate}
        with pytest.MonkeyPatch.context() as mp:
            _set_module_rates(mp, rates, {'esc_rate_total': rate})
            run_escape(config, hf, dt=dt, atmosphere_only=frozen, interior_o=interior_o)
        if frozen:
            run_crystallized(config, hf, dt)
        keys = [f'{e}_kg_{r}' for e in SHARES for r in ('atm', 'total')]
        keys += [k for k in sorted(hf) if k.startswith('esc_') and k != 'esc_rate_state']
        row = {k: float(hf[k]) for k in [*keys, 'M_vol_initial']}
        rows.append({k: v for k, v in row.items() if v != 0.0})
        limit = interior_o.escape_dt_limit
        rows[-1]['dt_limit'] = 'none' if limit == np.inf else limit
    return rows


@pytest.mark.parametrize('frozen', [False, True], ids=['exchanging', 'frozen'])
@pytest.mark.parametrize('reservoir', ['outgas', 'bulk', 'pxuv'])
@pytest.mark.physics_invariant
def test_the_default_gives_the_stored_values_bit_for_bit(reservoir, frozen):
    """Without ``step_rate`` the escape step gives the numbers stored from the code that has
    only the end rate: normal, capped, zero and refused steps, in every escape column."""
    stored = json.loads(END_FILE.read_text())[
        f'{reservoir}-{"frozen" if frozen else "exchanging"}'
    ]
    rows = _end_run(reservoir, frozen)
    assert len(rows) == len(stored) == len(END_STEPS)
    for i, (row, ref) in enumerate(zip(rows, stored)):
        assert row == ref, i
    assert stored[2]['esc_clamp_frac'] > 0.25 and stored[1]['esc_step_kg'] > 0.0
    assert 'esc_step_kg' not in stored[3]
    assert ('esc_rate_total' in stored[-1]) == (reservoir == 'bulk' and not frozen)  # refused


RIGHT_LOSS = {'H': 3.0e9, 'O': 1.0e9, 'C': 7.0e9}


def _check(lost, booked=None, cap=1.0e13, reach_n=0.0, si_kg=1.0e12):
    """The check for elements that ask for 3e9, 1e9, 9e9 and 0 kg, with 7e9 kg of C in reach."""
    start = {'H': 2.0e9, 'O': 1.0e9, 'C': 10.0e9, 'N': 0.0}
    end = {'H': 4.0e9, 'O': 1.0e9, 'C': 8.0e9, 'N': 0.0}
    reach = {'H': 1.0e12, 'O': 1.0e12, 'C': 7.0e9, 'N': reach_n}
    booked = sum(lost.values()) if booked is None else booked
    size = dict.fromkeys(start, 1.0e12) | {'Si': si_kg}
    return check_mean_loss(booked, lost, (start, end), reach, size, cap)


@pytest.mark.physics_invariant
def test_the_mean_loss_passes_with_the_cap_the_reach_and_a_raised_total():
    """The loss of each element is the capped mean request or all it can reach; a total that
    rises to its trapped mass counts as a negative loss and lowers the booked mass."""
    assert _check(RIGHT_LOSS) is None
    assert _check({'H': 1.5e9, 'O': 0.5e9, 'C': 4.5e9, 'N': 0.0}, cap=6.5e9) is None
    assert _check(RIGHT_LOSS | {'N': -2.0e9}, reach_n=-2.0e9) is None
    assert _check({'H': 3.0e9 + 4.0, 'O': 1.0e9 - 1.0, 'C': 7.0e9}) is None  # round-off


@pytest.mark.parametrize(
    'wrong',
    [{'H': 2.9e9}, {'H': 3.1e9}, {'H': 1.0e9, 'O': 3.0e9}, {'C': 9.0e9}, {'O': 1.0e9 - 10.0}]
    + [{'N': n} for n in (10.0, -2.0e9, np.nan, -np.inf)]
    + [{'Si': kg} for kg in (2.0e9, -2.0e9, np.inf, np.nan)],
)
@pytest.mark.physics_invariant
def test_a_loss_other_than_the_mean_stops_the_run(wrong):
    """1 element with a wrong loss, a gain or a loss that is not a number stops the run, also
    when the booked mass follows it, and also for Si, which escape cannot take."""
    with pytest.raises(RuntimeError, match='but the mean of'):
        _check(RIGHT_LOSS | wrong)
    with pytest.raises(RuntimeError, match='but the mean of'):
        _check(RIGHT_LOSS | wrong, booked=sum(RIGHT_LOSS.values()))


@pytest.mark.parametrize('reservoir', ['outgas', 'bulk', 'pxuv'])
@pytest.mark.physics_invariant
def test_a_mean_that_drops_the_end_rate_stops_the_run(monkeypatch, reservoir):
    """After a true rate of 0, a mean that holds the start rate alone asks for no mass and clears
    the rates of the row; the check still knows the end rate and stops the step."""
    config, hf = _gas_planet(reservoir)
    _seed(hf, 0.0)
    _set_module_rates(monkeypatch, {'H': 1.0e6})
    row = copy.deepcopy(hf)
    run_escape(config, row, dt=1.0e3)
    assert row['esc_step_kg'] == pytest.approx(0.5e9 * secs_per_year, rel=1e-6)
    monkeypatch.setattr('proteus.escape.wrapper.mean_rates', lambda row, start: start)
    with pytest.raises(RuntimeError, match='but the mean of'):
        run_escape(config, hf, dt=1.0e3)


@pytest.mark.physics_invariant
def test_the_mean_of_2_requests_near_the_largest_float_is_finite():
    """2 finite requests whose sum overflows give the capped loss."""
    ends = ({'H': 1.5e308}, {'H': 1.5e308})
    assert check_mean_loss(1e13, {'H': 1e13}, ends, {'H': 1e20}, {'H': 1e20}, 1e13) is None
    with pytest.raises(RuntimeError, match='but the mean of'):
        check_mean_loss(9e12, {'H': 9e12}, ends, {'H': 1e20}, {'H': 1e20}, 1e13)


@pytest.mark.physics_invariant
def test_a_missing_element_or_a_wrong_booked_mass_stops_the_run():
    """The check wants a loss for each element that asks for one, and their sum in the ledger."""
    with pytest.raises(RuntimeError, match='but the mean of'):
        _check({'H': 3.0e9, 'C': 7.0e9})
    with pytest.raises(RuntimeError, match='but the mean of'):  # also beside much rock
        _check({'H': 3.0e9, 'C': 7.0e9}, si_kg=2.0e24)
    for booked in (0.0, 1.0e10, 1.2e10, np.nan):
        with pytest.raises(RuntimeError, match='but the elements lost'):
            _check(RIGHT_LOSS, booked)


@pytest.mark.parametrize('frozen', [False, True], ids=['exchanging', 'frozen'])
@pytest.mark.parametrize('reservoir', ['outgas', 'pxuv'])
@pytest.mark.physics_invariant
def test_the_escape_step_stops_when_the_booked_mass_is_outside_the_two_rates(
    monkeypatch, reservoir, frozen
):
    """The check reads the mass that left, not the request: fractions that hand out half of the
    loss, or the loss of O to H, stop the step."""
    from proteus.escape import wrapper

    config, hf = _gas_planet(reservoir)
    _seed(hf, 2.0e6, RATE_FROZEN if frozen else RATE_EXCHANGING, {'H': 0.2, 'O': 0.8})
    _set_module_rates(monkeypatch, {'H': 1.0e5, 'O': 9.0e5})
    row = copy.deepcopy(hf)
    run_escape(config, row, dt=1.0e4, atmosphere_only=frozen)
    assert row['esc_step_kg'] == pytest.approx(1.5e10 * secs_per_year, rel=1e-9)
    calc = wrapper.calc_new_elements
    for scale, swap in ((0.5, False), (1.0, True)):

        def broken(row, *args, esc_mass, parts, scale=scale, swap=swap, **kwargs):
            tgt = calc(row, *args, esc_mass=esc_mass * scale, parts=parts, **kwargs)
            if swap:
                h, o = parts['H'][0], parts['O'][0]
                parts.update(H=(o, 0.0), O=(h, 0.0))
                tgt.update(H=tgt['H'] + h - o, O=tgt['O'] + o - h)
            return tgt

        monkeypatch.setattr(wrapper, 'calc_new_elements', broken)
        with pytest.raises(RuntimeError, match='mean of'):
            run_escape(config, row := copy.deepcopy(hf), dt=1.0e4, atmosphere_only=frozen)
        assert row['esc_kg_cumulative'] == 0.0


@pytest.mark.parametrize('wrong', ['a_tenth', 'no_n', 'gain_of_c', 'no_loss', 'end_rates'])
@pytest.mark.physics_invariant
def test_the_escape_step_stops_when_the_composition_hides_a_wrong_loss(monkeypatch, wrong):
    """The escaping gas turns from H to O in the step, with a trace of N in a planet of 4e24 kg:
    a loss of 0.1 or 0 of the mean, no loss of N, a gain of C, or the loss at the end rates alone
    stops the step."""
    from proteus.escape import wrapper

    config, hf = _gas_planet()
    hf.update({f'O_kg_{r}': 1.0e3 * hf[f'O_kg_{r}'] for r in ('atm', 'total')})
    _seed(hf, 1.0e6, shares={'H': 1.0, 'N': 2.0e-6})
    _set_module_rates(monkeypatch, {'O': 1.0e6, 'N': 4.0})
    row = copy.deepcopy(hf)
    run_escape(config, row, dt=1.0e4)
    assert row['esc_step_kg'] == pytest.approx(1.0e10 * secs_per_year, rel=1e-5)
    calc, limit = wrapper.calc_new_elements, wrapper.limit_escape_step

    def debit(row, *args, esc_mass, parts, **kwargs):
        scale = 0.1 if wrong == 'a_tenth' else 1.0
        tgt = calc(row, *args, esc_mass=scale * esc_mass, parts=parts, **kwargs)
        if wrong == 'no_n':
            parts['N'], tgt['N'] = (0.0, 0.0), row['N_kg_total']
        if wrong == 'gain_of_c':
            parts['C'], tgt['C'] = (-1.0e17, 0.0), row['C_kg_total'] + 1.0e17
        return tgt

    monkeypatch.setattr(wrapper, 'calc_new_elements', debit)
    if wrong == 'no_loss':
        monkeypatch.setattr(wrapper, 'limit_escape_step', lambda *a, **k: 0.0 * limit(*a, **k))
    if wrong == 'end_rates':
        monkeypatch.setattr(
            wrapper, 'mean_rates', lambda row, start: {k: row[k] for k in RATE_KEYS}
        )
    with pytest.raises(RuntimeError, match='mean of'):
        run_escape(config, copy.deepcopy(hf), dt=1.0e4)


@pytest.mark.parametrize(
    ('rate', 'stops'), [(1.5e6, False), (1.4e6, True), (0.5e6, True), (1.9e6, True)]
)
@pytest.mark.physics_invariant
def test_the_escape_step_stops_when_it_takes_another_loss_than_the_mean(
    monkeypatch, rate, stops
):
    """Rates of 2e6 and 1e6 kg s-1 ask for 1.5e6. A loss at another rate, also at one between
    the two, stops the step; the cumulative loss stays as it was."""
    config, hf = _planet()
    _seed(hf, 2.0e6)
    hf['esc_kg_cumulative'] = 5.0
    hf['M_vol_initial'] = before = _total(hf)
    lost = rate * 1.0e3 * secs_per_year

    def limit(row, *args, **kwargs):
        row['esc_clamp_frac'] = 1.0e-4
        return lost

    monkeypatch.setattr('proteus.escape.wrapper.limit_escape_step', limit)
    if stops:
        with pytest.raises(RuntimeError, match='mean of'):
            _step(config, hf, 1.0e6, 1.0e3)
        assert hf['esc_kg_cumulative'] == pytest.approx(5.0, abs=1e-12)
    else:
        assert _step(config, hf, 1.0e6, 1.0e3) == pytest.approx(lost, rel=1e-9)
        assert before - _total(hf) == pytest.approx(lost, rel=1e-6)
