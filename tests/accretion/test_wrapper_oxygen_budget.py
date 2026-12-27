"""Tests for the oxygen budget of a giant impact (``accretion/wrapper.py``).

A planet conserves ``O_kg_total - O_kg_from_silicate`` [kg]. An impactor with the composition of
the planet holds the same two masses in proportion, so it brings this difference and not the
whole ``O_kg_total``. Invariants:

- the budget rises by the budget of the impactor less the O of its atmosphere that is lost, also
  where the budget of the impactor is below 0,
- the planet mass rises by the impact mass less the lost gas, with each kg of O counted once,
- the structure solve of the impact leaves both O masses as they were.

See also:
- docs/Explanations/melt_oxygen.md: The oxygen that sulfur and nitrogen set free
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from proteus.accretion.wrapper import apply_impact
from proteus.outgas.melt_oxygen import oxygen_budget
from tests.accretion.test_wrapper import (
    _history,
    _impact_accretion,
    _impact_event,
    _impact_handler,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30), pytest.mark.physics_invariant]

SOLVE = 'proteus.interior_energetics.wrapper.solve_structure'
M_PLANET = 6.0e24
GIVEN = 2.0e21


def _planet(O_kg, source='from_O_budget', frac=0.0, **row):
    """Handler of a molten planet at its formation state, struck by a planet-like impactor."""
    accretion = _impact_accretion(
        impactor_volatiles='match_planet', atmloss_module='constant', atmloss_frac=frac
    )
    handler = _impact_handler(accretion=accretion)
    handler.config.planet.fO2_source = source
    handler.config.outgas = SimpleNamespace(module='calliope', mass_thresh=1.0)
    state = {'Time': 0.0, 'M_planet': M_PLANET, 'S_kg_total': 4.0e21, 'S_kg_atm': 1.0e19}
    state |= {'O_kg_total': O_kg, 'O_kg_atm': 0.25 * O_kg, 'O_kg_from_silicate': GIVEN} | row
    handler.hf_all = _history([state])
    handler.hf_row.update(state)
    return handler


@pytest.mark.parametrize('frac', [0.0, 0.6])
@pytest.mark.parametrize('O_kg', [3.0e21, 1.2e21, 2.0e20], ids=['above', 'below', 'far-below'])
def test_a_planet_like_impactor_brings_its_own_oxygen_budget(monkeypatch, O_kg, frac):
    """The budget of the impactor is below 0 where its silicate gave more O than its volatiles
    hold. The strip takes the O of the gas of both bodies."""
    monkeypatch.setattr(SOLVE, lambda *a, **k: None)
    handler = _planet(O_kg, frac=frac)
    event = _impact_event(M_impactor=0.1 * M_PLANET, M_merged_after=6.0e24 + 0.1 * M_PLANET)
    before = oxygen_budget(handler.hf_row)
    apply_impact(handler, event)
    lost = frac * 0.25 * O_kg
    after = oxygen_budget(handler.hf_row)
    assert after == pytest.approx(1.1 * (before - lost), rel=1e-12)
    # With the whole O of the impactor, the O from its silicate comes in twice: 2e20 kg more.
    assert abs(after - 1.1 * (O_kg - lost) + GIVEN) > 1.9e20
    assert handler.hf_row['O_kg_total'] >= handler.hf_row['O_kg_atm'] >= 0.0


@pytest.mark.parametrize(
    'O_kg, stops', [(3.0e21, False), (1.2e21, True)], ids=['above', 'below']
)
def test_an_impactor_with_a_budget_below_0_needs_melt(monkeypatch, O_kg, stops):
    """A mantle that stays solid takes up none of the S that arrives. The row check then stops
    the run where the silicate of the impactor gave more O than its volatiles hold."""
    from proteus.outgas.melt_oxygen import assert_silicate_oxygen, oxygen_per_kg

    monkeypatch.setattr(SOLVE, lambda *a, **k: None)
    handler = _planet(O_kg, O_kg_from_silicate_trapped=GIVEN)
    handler.config.outgas.calliope = SimpleNamespace(melt_oxygen='sulfide')
    per_s, _ = oxygen_per_kg(handler.config)
    handler.hf_row['S2_kg_trapped'] = GIVEN / per_s
    assert_silicate_oxygen(handler.config, handler.hf_row)
    apply_impact(
        handler, _impact_event(M_impactor=0.1 * M_PLANET, M_merged_after=1.1 * M_PLANET)
    )
    owed = handler.hf_row['O_kg_from_silicate'] - GIVEN
    assert owed == pytest.approx(0.1 * max(GIVEN - O_kg, 0.0), rel=1e-6)
    if stops:
        with pytest.raises(RuntimeError, match='moved S or N without its O'):
            assert_silicate_oxygen(handler.config, handler.hf_row)
    else:
        assert_silicate_oxygen(handler.config, handler.hf_row)


@pytest.mark.parametrize('source', ['from_O_budget', 'user_constant'])
@pytest.mark.parametrize('O_kg', [3.0e21, 1.2e21])
def test_the_impact_mass_closes_with_the_oxygen_of_the_silicate(monkeypatch, O_kg, source):
    """Rock plus the change of the volatiles is the impact mass less the gas that is lost.

    The rock of the impactor still counts the O that its silicate gave up. With a held fO2 the
    next solve sets the O of the planet, so all O that arrives joins the rock."""
    from proteus.utils.constants import M_earth

    monkeypatch.setattr(SOLVE, lambda *a, **k: None)
    handler = _planet(O_kg, source=source, frac=0.6, M_vol_initial=5.0e21)
    event = _impact_event(M_impactor=0.1 * M_PLANET, M_merged_after=6.0e24 + 0.1 * M_PLANET)
    ele = {k: handler.hf_row[k] for k in ('S_kg_total', 'O_kg_total', 'O_kg_from_silicate')}
    apply_impact(handler, event)
    row = handler.hf_row
    strip = 0.6 * (0.25 * O_kg + 1.0e19)
    rock = (handler.config.planet.mass_tot - 1.0) * M_earth
    assert rock + row['M_volatile_change'] == pytest.approx(
        event.mass_delta - 1.1 * strip, rel=1e-12
    )
    grown = {k: row[k] - ele[k] for k in ele}
    net = grown['S_kg_total'] + grown['O_kg_total'] - grown['O_kg_from_silicate']
    assert row['M_volatile_change'] == pytest.approx(net, rel=1e-9)
    assert row['M_vol_initial'] == pytest.approx(5.0e21 + net + strip, rel=1e-12)
    if source == 'user_constant':
        assert grown['O_kg_total'] == pytest.approx(-0.6 * 0.25 * O_kg, rel=1e-12)
        assert grown['O_kg_from_silicate'] == pytest.approx(0.0, abs=1.0)


def test_the_structure_solve_of_an_impact_keeps_both_oxygen_masses(monkeypatch):
    """A structure solve that sets the inventory from the config writes both O columns again.
    A dry impactor leaves the budget of the planet as it was."""

    def solve(dirs, config, hf_all, hf_row, *args, **kwargs):
        hf_row.update(O_kg_total=9.0e21, O_kg_from_silicate=5.0e21, S_kg_total=8.0e21)

    monkeypatch.setattr(SOLVE, solve)
    handler = _planet(3.0e21)
    handler.config.accretion.impactor_volatiles = 'dry'
    apply_impact(handler, _impact_event())
    assert handler.hf_row['O_kg_total'] == pytest.approx(3.0e21, rel=1e-15)
    assert handler.hf_row['O_kg_from_silicate'] == pytest.approx(GIVEN, rel=1e-15)
    assert oxygen_budget(handler.hf_row) == pytest.approx(1.0e21, rel=1e-12)
    assert handler.hf_row['S_kg_total'] == pytest.approx(4.0e21, rel=1e-15)


@pytest.mark.timeout(120)
@pytest.mark.parametrize('name', ['oxygen_poor', 'rich_in_both'])
def test_the_gas_of_a_grown_planet_holds_the_budget_of_both_bodies(monkeypatch, tmp_path, name):
    """CALLIOPE solves the planet, the impact adds 10 % of its composition, CALLIOPE solves again.

    Two bodies of 1 composition that merge without loss have 1.1 times each inventory. In the
    same melt at the same temperature, the fO2 then moves only because the pressure rises."""
    from proteus.outgas.melt_oxygen import assert_silicate_oxygen
    from proteus.outgas.wrapper import run_outgassing
    from tests.outgas._melt_oxygen_path import CASES, PLANETS, Planet

    planet = Planet(PLANETS[CASES[name]], tmp_path)
    first = planet.rows[0]
    handler = _planet(1.0)
    handler.hf_all, handler.hf_row = _history([first]), dict(first, semimajorax=7.5e10)
    handler.config.planet.mass_tot = first['M_planet'] / 5.9722e24
    monkeypatch.setattr(SOLVE, lambda *a, **k: None)
    m = first['M_planet']
    event = _impact_event(M_target_before=m, M_impactor=0.1 * m, M_merged_after=1.1 * m)
    apply_impact(handler, event)
    row = handler.hf_row
    budget = oxygen_budget(first)
    assert oxygen_budget(row) == pytest.approx(1.1 * budget, rel=1e-9)
    # both bodies are molten at the temperature of the first solve
    row |= {'M_mantle': 1.1 * first['M_mantle'], 'T_magma': first['T_magma'], 'Phi_global': 1.0}
    run_outgassing(planet.dirs, planet.config, row, initial=False)
    assert_silicate_oxygen(planet.config, row)
    assert oxygen_budget(row) == pytest.approx(1.1 * budget, rel=1e-9)
    assert row['O_kg_from_silicate'] == pytest.approx(
        1.1 * first['O_kg_from_silicate'], rel=0.02
    )
    shift = row['fO2_shift_IW_derived'] - first['fO2_shift_IW_derived']
    assert abs(shift) < 0.1
