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

import numpy as np
import pytest
from helpers import PROTEUS_ROOT, assert_legend_clear

from proteus.config import read_config_object
from proteus.escape.step_rate import NO_RATE, RATE_EXCHANGING, RATE_FROZEN, check_mean_loss
from proteus.escape.wrapper import run_escape
from proteus.outgas.wrapper import run_crystallized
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


def _set_module_rates(monkeypatch, rates):
    """Replace the escape module by one that gives ``rates`` {element: kg s-1}."""

    def module(config, hf_row, *args, **kwargs):
        hf_row.update({f'esc_rate_{e}': rates.get(e, 0.0) for e in element_list})
        hf_row['esc_rate_total'] = sum(rates.values())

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
def test_a_rate_that_falls_linearly_to_zero_is_booked_exactly():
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


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_error_of_the_escaped_mass_has_order_two_in_the_step(validation_plot):
    """A rate r0 exp(-t/tau) over 1 step of 0.01 to 1 tau against its integral.

    The trapezoid rule errs by dt^2 / (12 tau^2), within 1 % up to 0.3 tau, with slope 2 in
    dt; the end rate errs by dt / (2 tau) with slope 1. Both slopes hold within 0.05.
    """
    r0, tau = 1.0e6, 1.0e6
    x = np.geomspace(0.01, 1.0, 9)
    exact = r0 * tau * -np.expm1(-x) * secs_per_year

    def error(step_rate):
        lost = [_escaped(step_rate, lambda t: r0 * np.exp(-t / tau), [0.0, d * tau]) for d in x]
        return np.array(lost) / exact - 1.0

    mean, end = error('mean'), error('end')
    assert np.all(mean > 0.0) and np.all(end < 0.0)  # convex rate: chord above, end below
    short = x <= 0.3
    np.testing.assert_allclose(mean[short], x[short] ** 2 / 12.0, rtol=1e-2)
    assert np.polyfit(np.log(x), np.log(mean), 1)[0] == pytest.approx(2.0, abs=0.05)
    assert np.polyfit(np.log(x), np.log(-end), 1)[0] == pytest.approx(1.0, abs=0.05)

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


@pytest.mark.physics_invariant
def test_gas_that_returns_after_a_bare_step_escapes_at_its_end_rate():
    """A capped step empties the air below the mass threshold, the next step is refused and
    reports no rate, and gas that returns later escapes at dt r_end, not at half of it."""
    # The threshold is 1e16 kg with the default stop at 3 bar; the melt keeps every element.
    config, hf = _planet(atm_kg=1.2e16, dissolved=1.0e3)
    _seed(hf, 1.0e10)
    booked = _step(config, hf, 1.0e10, 1.0e3)
    assert booked == pytest.approx(0.25 * 1.2e16, rel=1e-6)
    for e, share in SHARES.items():
        hf[f'{e}_kg_atm'] = share * 9.0e15
    before = _total(hf)
    assert _step(config, hf, 1.0e10, 1.0e3) == 0.0
    assert _total(hf) == before
    assert hf['esc_rate_total'] == hf['esc_rate_state'] == 0.0
    for e, share in SHARES.items():
        hf[f'{e}_kg_atm'] = share * 1.0e21
        hf[f'{e}_kg_total'] = share * 5.0e21
    booked = _step(config, hf, 1.0e6, 1.0e3)
    assert booked == pytest.approx(1.0e9 * secs_per_year, rel=1e-4)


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
def test_a_resume_between_two_rows_books_the_same_mass(tmp_path):
    """The step after a resume from the helpfile equals the step of the run without a stop,
    bit for bit; without the state column it books the end rate alone."""
    from proteus.utils.coupler import (
        CreateHelpfileFromDict,
        ReadHelpfileFromCSV,
        WriteHelpfileToCSV,
        ZeroHelpfileRow,
    )

    config, planet = _planet()
    hf = ZeroHelpfileRow() | planet
    _step(config, hf, 1.0e7 / 3.0, 1.0e4)
    WriteHelpfileToCSV(str(tmp_path), CreateHelpfileFromDict(hf))
    resumed = ReadHelpfileFromCSV(str(tmp_path)).iloc[-1].to_dict()
    older = {k: v for k, v in resumed.items() if k != 'esc_rate_state'}
    booked = _step(config, hf, 7.0e6, 1.0e4)
    assert _step(config, resumed, 7.0e6, 1.0e4) == booked
    np.testing.assert_equal({k: resumed[k] for k in hf}, hf)
    assert _step(config, older, 7.0e6, 1.0e4) == pytest.approx(7.0e10 * secs_per_year, rel=1e-9)


@pytest.mark.parametrize(
    ('loss', 'start', 'end', 'clamp', 'ok'),
    [
        (3.0, 2.0, 4.0, 0.1, True),
        (2.0, 2.0, 4.0, 0.1, True),
        (1.9, 2.0, 4.0, 0.1, False),
        (4.1, 4.0, 2.0, 0.1, False),
        (1.5, 2.0, 4.0, 0.5, True),  # the cap lets half of the request through
        (3.0, 2.0, 4.0, 0.5, False),
        (0.0, 2.0, 0.0, 0.0, True),  # refused step: its end rate is cleared
        (np.nan, 2.0, 4.0, 0.1, False),
    ],
)
@pytest.mark.physics_invariant
def test_a_loss_outside_the_two_rates_stops_the_run(loss, start, end, clamp, ok):
    """The loss of a step lies between the losses at its start and end rate, times the share
    of the request that the cap of 0.25 lets through."""
    if ok:
        assert check_mean_loss(loss, start, end, clamp, 0.25) is None
    else:
        with pytest.raises(RuntimeError, match='outside the losses'):
            check_mean_loss(loss, start, end, clamp, 0.25)


def test_the_escape_step_stops_when_its_loss_is_outside_the_two_rates(monkeypatch):
    """A capped loss replaced by one below both rates stops the step; one between them passes."""
    config, hf = _planet()
    _step(config, hf, 2.0e6, 1.0e3)
    before = _total(hf)
    asked = 1.0e3 * secs_per_year
    for rate, ok in ((1.4e6, True), (0.5e6, False)):  # the two rates are 2e6 and 1e6 kg s-1
        monkeypatch.setattr(
            'proteus.escape.wrapper.limit_escape_step',
            lambda *a, _loss=rate * asked, **k: _loss,
        )
        row = copy.deepcopy(hf)
        if ok:
            assert _step(config, row, 1.0e6, 1.0e3) == pytest.approx(rate * asked, rel=1e-9)
            assert before - _total(row) == pytest.approx(rate * asked, rel=1e-6)
        else:
            with pytest.raises(RuntimeError, match='outside the losses'):
                _step(config, row, 1.0e6, 1.0e3)
