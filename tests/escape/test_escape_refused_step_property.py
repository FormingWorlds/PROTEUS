"""Property tests of the escape floor on refused steps and on steps with a rate above 0.

Module under test: ``proteus.escape.wrapper`` (``run_escape`` and its element floor).
Invariants: a step whose capped loss is 0 keeps every element total and books no mass; a
step with a rate above 0 empties an element below the mass threshold, and its drop
is its escape share plus its floor-deleted mass.

Related documentation:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
- docs/Explanations/outgas.md: Mass that the escape floor removes
"""

from __future__ import annotations

from math import isfinite, ulp

import pytest
from helpers import PROTEUS_ROOT

import proteus.escape.wrapper as wrapper
from proteus.config import read_config_object
from proteus.utils.constants import element_list, secs_per_year, vol_element_list
from proteus.utils.coupler import ZeroHelpfileRow

pytest.importorskip('hypothesis')
from hypothesis import assume, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

THRESH_KG = 1.0e16  # outgas.mass_thresh, which applies with the escape stop at 3 bar
BOOKED = ('esc_kg_cumulative', 'esc_kg_floor_deleted') + tuple(
    f'{e}_kg_floor_deleted' for e in vol_element_list
)
_RESERVOIR = st.sampled_from(['bulk', 'outgas', 'pxuv'])
_DT = st.floats(min_value=1.0, max_value=1.0e6)  # yr
# Mass in the gas [kg]: H keeps the reservoir above the threshold, S is always below it.
_GAS = st.fixed_dictionaries(
    {
        'H': st.floats(min_value=1.0e17, max_value=1.0e21),
        'C': st.floats(min_value=0.0, max_value=1.0e21),
        'S': st.floats(min_value=1.0e6, max_value=4.0e15),
    }
)
_SHARE = st.floats(min_value=0.0, max_value=1.0)  # dissolved or trapped mass over gas mass


def _case(reservoir, gas, dissolved, trapped):
    """Config with the reservoir and a row [kg] with mass booked by earlier steps."""
    config = read_config_object(PROTEUS_ROOT / 'input' / 'dummy.toml')
    config.params.stop.escape.p_stop = 3.0
    config.outgas.mass_thresh = THRESH_KG
    if reservoir == 'pxuv':  # only the dispatcher accepts this reservoir
        config.escape.module = 'zephyrus'
        config.escape.zephyrus.scheme = 'dispatcher'
    config.escape.reservoir = reservoir
    row = ZeroHelpfileRow()
    for e, kg in gas.items():
        row[f'{e}_kg_atm'] = kg
        row[f'{e}_kg_liquid'] = dissolved * kg
        row[f'{e}_kg_solid'] = row[f'{e}_kg_trapped'] = trapped * kg
        row[f'{e}_kg_total'] = kg + dissolved * kg + trapped * kg
    row.update(M_atm=sum(gas.values()), R_int=6.3e6, gravity=10.0, P_surf=1.0)
    row.update(M_vol_initial=1.0e22, esc_kg_cumulative=3.0e18)
    row.update(S_kg_floor_deleted=2.0e15, esc_kg_floor_deleted=5.0e15)
    return config, row


def _step(config, row, rates, dt, frozen=False):
    """Run one escape step [yr] whose module reports ``rates`` [kg s-1]; None removes the key."""

    def report(c, hf, *args):
        hf.update(rates)
        for key in [k for k, rate in rates.items() if rate is None]:
            del hf[key]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(wrapper, 'run_escape_module', report)
        wrapper.run_escape(config, row, dt=dt, atmosphere_only=frozen)


_NO_LOSS = st.one_of(
    st.sampled_from([0.0, float('nan'), float('inf'), float('-inf'), None]),
    st.floats(min_value=-1.0e9, max_value=0.0),
)


@pytest.mark.physics_invariant
@settings(max_examples=150, deadline=None)
@given(
    reservoir=_RESERVOIR,
    gas=_GAS,
    dissolved=_SHARE,
    trapped=_SHARE,
    rate=_NO_LOSS,
    bad=st.sampled_from(['bulk', 'H', 'both']),
    frozen=st.booleans(),
    dt=_DT,
)
def test_a_refused_step_keeps_every_element_and_books_nothing(
    reservoir, gas, dissolved, trapped, rate, bad, frozen, dt
):
    """A rate of 0, below 0 or not finite removes nothing, so an element below the mass
    threshold keeps its total too. ``bad`` names the rate that is not finite: the bulk rate,
    that of H, or both. A missing bulk rate stops the run before any debit."""
    config, row = _case(reservoir, gas, dissolved, trapped)
    keys = tuple(f'{e}_kg_total' for e in element_list) + BOOKED
    before = {k: row[k] for k in keys}
    if rate is None:
        with pytest.raises(KeyError, match='esc_rate_total'):
            _step(config, row, {'esc_rate_total': None}, dt, frozen)
    else:
        rates = {'esc_rate_total': rate, 'esc_rate_H': rate}
        if not isfinite(rate) and bad != 'both':
            rates['esc_rate_H' if bad == 'bulk' else 'esc_rate_total'] = 1.0e5
        _step(config, row, rates, dt, frozen)
        assert row['esc_step_kg'] == row['esc_clamp_frac'] == 0.0
        assert row['esc_rate_total'] == 0.0
    assert {k: row[k] for k in keys} == before


@pytest.mark.physics_invariant
@settings(max_examples=150, deadline=None)
@given(
    reservoir=_RESERVOIR,
    gas=_GAS,
    dissolved=_SHARE,
    trapped=_SHARE,
    rate=st.floats(min_value=1.0e-6, max_value=1.0e9),
    dt=_DT,
)
def test_a_step_with_a_loss_empties_an_element_below_the_threshold(
    reservoir, gas, dissolved, trapped, rate, dt
):
    """Any rate above 0 leaves of S, below the threshold in gas and melt, only its trapped
    mass. Escape takes at most ``step_max_frac`` of the S in the reservoir, and the floor
    columns book the rest. C goes the same way where it is below the threshold after its
    share, and H loses its share only."""
    config, row = _case(reservoir, gas, dissolved, trapped)
    before = row.copy()
    rates = {f'esc_rate_{e}': rate * kg / before['M_atm'] for e, kg in gas.items()}
    _step(config, row, {'esc_rate_total': rate, **rates}, dt)
    # Only the bulk reservoir holds the dissolved mass, with the element shares of the gas.
    reach = before['M_atm'] * (1.0 + dissolved if reservoir == 'bulk' else 1.0)
    loss = min(rate * secs_per_year * dt, config.escape.step_max_frac * reach)
    share = {e: loss * kg / before['M_atm'] for e, kg in gas.items()}
    left = {e: (1.0 + dissolved) * gas[e] - share[e] for e in ('S', 'C')}
    # At the threshold itself, round-off decides.
    assume(abs(left['C'] - THRESH_KG) > 1.0e-6 * THRESH_KG)
    deleted = {e: kg if kg < THRESH_KG else 0.0 for e, kg in left.items()}
    planet = sum(before[f'{e}_kg_total'] for e in gas)
    assert row['S_kg_total'] == pytest.approx(trapped * gas['S'], rel=1.0e-12, abs=1.0)
    assert row['H_kg_total'] == pytest.approx(before['H_kg_total'] - share['H'], rel=1.0e-12)
    assert row['esc_step_kg'] == pytest.approx(loss, rel=1.0e-12, abs=8.0 * ulp(planet))
    booked = {k: row[k] - before[k] for k in BOOKED}
    for key, kg in {
        'S_kg_floor_deleted': deleted['S'],
        'C_kg_floor_deleted': deleted['C'],
        'esc_kg_floor_deleted': deleted['S'] + deleted['C'],
        'esc_kg_cumulative': row['esc_step_kg'],
    }.items():
        assert booked[key] == pytest.approx(kg, rel=1.0e-12, abs=8.0 * ulp(row[key]) + 1.0), key
