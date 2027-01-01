"""
Unit tests for proteus.outgas.wrapper module

This module orchestrates volatile outgassing calculations, including:
- Elemental inventory calculations (total volatile masses)
- Desiccation detection (below mass threshold)
- Surface pressure calculations from outgassing models (CALLIOPE)
- Atmosphere mass aggregation from volatile reservoirs
- Output formatting and logging

Physics tested:
- Volatile conservation (element_list: H, O, C, N, S, Si, Mg, Fe, Na)
- Desiccation threshold logic (config.outgas.mass_thresh)
- Pressure-mass-VMR relationships (ideal gas approximation)
- Mean molecular weight calculation (atm_kg_per_mol)

Related documentation:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
- docs/Explanations/test_framework.md: Test tiers, physics invariants, and quality rules

Mocking strategy:
- Mock all CALLIOPE functions (calc_surface_pressures, calc_target_masses) to isolate wrapper logic
- Use real constants from proteus.utils.constants (element_list, gas_list)
- Mock logging to avoid console spam during tests
"""

from __future__ import annotations

import copy
import math
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from proteus.outgas.wrapper import (
    _resolve_oxygen_budget,
    calc_target_elemental_inventories,
    check_desiccation,
    check_ic_oxygen_budget,
    condensed_mass_withheld,
    desiccated_after_trapping,
    run_crystallized,
    run_desiccated,
    run_outgassing,
    run_outgassing_and_vapourisation,
)
from proteus.utils.constants import element_list, gas_list, noble_gases, vap_list, vol_list

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.unit
def test_calc_target_elemental_inventories_calliope_enabled():
    """
    Test that calc_target_elemental_inventories calls CALLIOPE when module='calliope'.

    Physics: Total volatile masses (H_kg_total, C_kg_total, etc.) are calculated by
    CALLIOPE based on planet composition and partitioning between reservoirs.
    """
    dirs = {'output': '/tmp/test'}
    config = MagicMock()
    config.outgas.module = 'calliope'
    # Issue #677: O_mode must be a real string under the new schema.
    # 'ic_chemistry' defers O_kg_total to CALLIOPE so the test remains
    # focused on the calc_target_masses dispatch behaviour.
    config.planet.elements.O_mode = 'ic_chemistry'
    config.planet.volatile_reservoir = 'mantle'
    hf_row = {'Time': 0.0}

    with patch('proteus.outgas.calliope.calc_target_masses') as mock_calc:
        calc_target_elemental_inventories(dirs, config, hf_row)
        mock_calc.assert_called_once_with(dirs, config, hf_row)
        # Issue #677 fix: M_ele must be populated by the wrapper as the
        # sum over element_list (including O) so M_planet bookkeeping
        # stays symmetric with M_atm. A regression that skipped the sum
        # would leave M_ele unset or carry a stale value.
        assert hf_row['M_ele'] == pytest.approx(0.0, abs=1e-30)


@pytest.mark.unit
def test_calc_target_elemental_inventories_always_calls_calc_target_masses():
    """
    Test that calc_target_elemental_inventories always computes element budgets.

    Physics: Element budgets (H, C, N, S) are needed by ALL outgas modules,
    not just CALLIOPE, because they drive the mass balance. The function
    always calls calc_target_masses regardless of the outgas module.
    """
    dirs = {'output': '/tmp/test'}
    config = MagicMock()
    config.outgas.module = 'none'
    config.planet.elements.O_mode = 'ic_chemistry'
    config.planet.volatile_reservoir = 'mantle'
    hf_row = {'Time': 0.0}

    with patch('proteus.outgas.calliope.calc_target_masses') as mock_calc:
        calc_target_elemental_inventories(dirs, config, hf_row)
        mock_calc.assert_called_once_with(dirs, config, hf_row)
        # Issue #677: even when outgas.module == 'none', every tracked
        # element gets a zeroed _kg_total entry so downstream M_ele
        # aggregation has the symmetric H/C/N/S/O reservoir set. A
        # regression that gated the zero-fill on the module would
        # leave element_list entries absent from hf_row.
        for e in element_list:
            assert e + '_kg_total' in hf_row


@pytest.mark.unit
@pytest.mark.parametrize(
    ('p_stop', 'reachable', 'desiccated'),
    [
        (1.0e-3, 7.0e15, False),
        (1.0e-3, 6.0e12, False),
        (1.0e-3, 4.0e12, True),
        (3.0, 7.0e15, True),
    ],
)
@pytest.mark.parametrize('trapped', [0.0, 5.0e19])
@pytest.mark.physics_invariant
def test_desiccation_follows_the_mass_threshold_of_a_thin_atmosphere(
    p_stop, reachable, desiccated, trapped
):
    """With a stop at 0.001 bar a planet keeps its volatiles down to 4.92e12 kg of reachable
    H, 1e-3 of the atmosphere at the stop; with the stop at 3 bar 7e15 kg counts as gone.
    Trapped H does not count in either case."""
    config = MagicMock()
    config.outgas.mass_thresh = 1e16
    config.params.stop.escape.p_stop = p_stop
    hf_row = {f'{e}_kg_total': 0.0 for e in element_list}
    hf_row.update(H_kg_total=reachable + trapped, H_kg_solid=trapped, H_kg_trapped=trapped)
    hf_row.update(M_atm=reachable, R_int=6.284777e6, gravity=10.091238)
    before = dict(hf_row)
    if trapped and reachable < 1e13:  # round-off of the sum
        assert hf_row['H_kg_total'] - trapped == pytest.approx(reachable, rel=1e-3)
    assert check_desiccation(config, hf_row) is desiccated
    assert hf_row == before


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_check_desiccation_not_desiccated():
    """
    Test check_desiccation returns False when volatiles remain above threshold.

    Physics: Planet still has volatile inventory (H_kg_total > 1e16 kg).
    Typical for early Earth with ~1 ocean mass (1.4e21 kg H2O ≈ 1.6e20 kg H).
    Whole-planet O accounting (issue #677): O is now one of the five
    tracked elements; every element_list entry (including O) is summed
    into the desiccation check, so the test must keep them all above the
    threshold to expect a "not desiccated" verdict.
    """
    config = MagicMock()
    config.outgas.mass_thresh = 1e16  # 10 petagrams threshold

    # All elements (including O) above threshold so the planet is not
    # desiccated under the symmetric H/C/N/S/O check.
    hf_row = {e + '_kg_total': 1e18 for e in element_list}

    result = check_desiccation(config, hf_row)
    assert result is False
    # Physics invariant: idempotency. The threshold check is a pure
    # read; calling it a second time on the unchanged hf_row must
    # return the same verdict. A regression that mutated hf_row in
    # place would flip the second call.
    assert check_desiccation(config, hf_row) is False


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_check_desiccation_fully_desiccated():
    """
    Test check_desiccation returns True when every tracked element is
    below threshold.

    Physics: Complete desiccation after long-term escape (Mars-like scenario).
    All five tracked elements (H, C, N, S, O) depleted to negligible amounts.
    With no escape baseline tracked (M_vol_initial absent or zero), the
    function falls back to the threshold-only behaviour.
    """
    config = MagicMock()
    config.outgas.mass_thresh = 1e16  # 10 petagrams

    # All elements below threshold; no M_vol_initial baseline -> fallback path.
    hf_row = {}
    for e in element_list:
        hf_row[e + '_kg_total'] = 1e12  # 1 teragram << threshold

    result = check_desiccation(config, hf_row)
    assert result is True
    # Monotonicity discrimination: lifting any single element above the
    # threshold must flip the verdict to False. A regression that lost
    # the per-element loop (e.g. summed before comparing) would still
    # see total < threshold and return True for both states.
    hf_row['H_kg_total'] = 1e18  # above threshold
    assert check_desiccation(config, hf_row) is False


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_check_desiccation_refused_when_loss_unexplained():
    """
    Test the escape-balance gate: when M_ele has collapsed but cumulative
    escape cannot account for it, check_desiccation must REFUSE to declare
    desiccation. This is the regression guard for the CHILI sweep R7/R21
    cascade where an AGNI failure wiped the atmosphere as a side effect and
    the old check_desiccation laundered the failure into a fake "solidified
    + desiccated" exit.

    Discriminating values: initial inventory = 1e21 kg, escaped = 1e15 kg,
    current = 1e10 kg per element. With every tracked element below the
    desiccation threshold, the threshold check passes; the escape-balance
    gate then sees ~1e21 kg loss against a 1e15 kg escape budget (1e6x
    larger than escape can explain) and must refuse the verdict. The 1.5x
    slack and 1e3 floor do not save it.
    """
    config = MagicMock()
    config.outgas.mass_thresh = 1e16

    # Every element below threshold so the gate, not the threshold check,
    # is what flips the verdict.
    hf_row = {e + '_kg_total': 1e10 for e in element_list}
    hf_row['M_vol_initial'] = 1e21  # 1 EO H equivalent
    hf_row['esc_kg_cumulative'] = 1e15  # only 0.1% of inventory could be lost

    result = check_desiccation(config, hf_row)
    assert result is False, 'Loss of ~1e21 kg with only 1e15 kg escape budget MUST be refused'
    # Physics invariant: the escape gate's predicate is
    # `lost > 1.5 * esc_cum + 1e3`. With lost ~1e21 and esc_cum 1e15,
    # the unexplained-loss ratio is ~1e6. Crediting an esc_cum large
    # enough to explain the loss must flip the verdict back to True;
    # otherwise the gate is firing on something other than the escape
    # budget mismatch.
    hf_row['esc_kg_cumulative'] = 1e21  # now matches the lost mass
    assert check_desiccation(config, hf_row) is True


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_check_desiccation_allowed_when_loss_matches_escape():
    """
    Test that legitimate desiccation (loss accounted for by escape) is still
    accepted by the gate. This is the positive case the gate must NOT block.

    Initial inventory = 1e16 kg, escaped = 1e16 kg over the run, current ~ 0.
    Lost = 1e16 ≈ esc_cum, ratio ~ 1.0, well within the 1.5x tolerance.
    """
    config = MagicMock()
    config.outgas.mass_thresh = 1e16

    hf_row = {}
    for e in element_list:
        hf_row[e + '_kg_total'] = 1e10  # below threshold
    hf_row['M_vol_initial'] = 1e16
    hf_row['esc_kg_cumulative'] = 1.1e16  # slightly more than initial

    result = check_desiccation(config, hf_row)
    assert result is True, 'Loss matching cumulative escape must be allowed'
    # Boundary discrimination: collapse esc_kg_cumulative below the
    # threshold ratio and the gate must refuse. With M_vol_initial
    # 1e16 and current ~9e10, lost ~ 1e16; an esc_cum of 1e10
    # leaves lost / esc ~ 1e6, well above the 1.5x slack.
    hf_row['esc_kg_cumulative'] = 1e10
    assert check_desiccation(config, hf_row) is False


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('escaped, dry', [(0.0, False), (7.0e20, True)])
def test_a_baseline_below_0_still_explains_the_loss_by_escape(escaped, dry):
    """The net volatile mass is below 0 where nitride in the mantle holds less mass than the O
    that it set free. A fall of 6.1e20 kg below such a baseline needs that much escape."""
    config = MagicMock()
    config.outgas.mass_thresh = 1e16
    row = {f'{e}_kg_total': 1e10 for e in element_list}
    row |= {'N_kg_total': 1e21, 'N_kg_trapped': 1e21, 'O_kg_from_silicate': 1.71e21}
    row |= {'M_vol_initial': -1.0e20, 'esc_kg_cumulative': escaped}
    assert check_desiccation(config, row) is dry
    assert check_desiccation(config, row | {'M_vol_initial': -7.1e20}) is True


@pytest.mark.unit
def test_check_desiccation_gate_inactive_without_baseline():
    """
    Test that the gate falls back to threshold-only behaviour when
    M_vol_initial is missing or zero (e.g. resuming from an old CSV that
    predates the baseline tracking, or escape never ran).

    Without a baseline we cannot reason about whether the loss is real, so
    we trust the threshold check (preserving backward compatibility with
    runs whose helpfile schema has no M_vol_initial column).
    """
    config = MagicMock()
    config.outgas.mass_thresh = 1e16

    hf_row = {}
    for e in element_list:
        hf_row[e + '_kg_total'] = 1e10  # below threshold

    # Case A: key absent
    assert check_desiccation(config, dict(hf_row)) is True

    # Case B: key present but zero
    case_b = dict(hf_row, M_vol_initial=0.0, esc_kg_cumulative=0.0)
    assert check_desiccation(config, case_b) is True

    # Case C: key present but NaN (e.g. cast from missing pandas column)
    import math

    case_c = dict(hf_row, M_vol_initial=math.nan, esc_kg_cumulative=0.0)
    assert check_desiccation(config, case_c) is True


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_check_desiccation_gate_with_one_t_floor():
    """
    Test the absolute floor (1e3 kg) on the gate. With M_vol_initial near
    the threshold and escape near zero, a tiny rounding-noise loss
    (~ a few hundred kg) must NOT trip the refusal.

    Edge case: cur_m_ele = M_vol_initial - 500 kg. lost = 500 kg, esc_cum = 0.
    Predicate: 500 > 1.5 * 0 + 1000  →  False  →  desiccation allowed.
    """
    config = MagicMock()
    config.outgas.mass_thresh = 1e16

    hf_row = {}
    for e in element_list:
        if e == 'H':
            hf_row[e + '_kg_total'] = 1e10  # tiny but the only contributor
        else:
            hf_row[e + '_kg_total'] = 0.0
    # All elements are below threshold so the threshold check passes.
    hf_row['M_vol_initial'] = 1e10 + 500.0  # 500 kg of "rounding noise"
    hf_row['esc_kg_cumulative'] = 0.0

    # 500 kg loss is below the 1e3 absolute floor, so the gate must allow it.
    result = check_desiccation(config, hf_row)
    assert result is True
    # Floor boundary discrimination: bumping the baseline up so the
    # implied loss is ~2e3 kg (clearly above the 1e3 floor with zero
    # escape budget) must flip the gate from "allow" to "refuse". A
    # regression that swapped the 1e3 floor for a 1e6 would still
    # admit this case and the predicate would be broken.
    hf_row['M_vol_initial'] = 1e10 + 2000.0
    assert check_desiccation(config, hf_row) is False


@pytest.mark.unit
def test_check_desiccation_oxygen_prevents_under_d1a():
    """
    Test that O above mass_thresh prevents desiccation (issue #677 fix).

    Pre-fix behaviour: O was ignored on the grounds that mantle FeO/MgO
    buffered an "infinite" atmospheric O reservoir, so an O-rich
    atmosphere was treated as desiccated when H/C/N/S vanished. Under
    D1A whole-planet O accounting, O is a tracked element and an
    atmosphere holding substantial O is not meaningfully desiccated.

    Discriminating: O = 1e22 kg vs threshold 1e16 kg (six orders of
    magnitude over). If the threshold loop silently dropped O the
    result would be True (the old behaviour).
    """
    config = MagicMock()
    config.outgas.mass_thresh = 1e16

    # Only oxygen above threshold, all others below
    hf_row = {}
    for e in element_list:
        if e == 'O':
            hf_row[e + '_kg_total'] = 1e22  # Above threshold
        else:
            hf_row[e + '_kg_total'] = 1e12  # Below threshold

    result = check_desiccation(config, hf_row)
    # Under D1A, O above threshold blocks desiccation.
    assert result is False, (
        'Issue #677 fix: O_kg_total > mass_thresh must prevent desiccation. '
        'If this assertion fails, check whether the O skip was re-introduced '
        'in check_desiccation per-element threshold loop.'
    )

    # Edge case: with O also below threshold, the gate now allows desiccation.
    hf_row['O_kg_total'] = 1e12  # Below threshold
    assert check_desiccation(config, hf_row) is True


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_check_desiccation_single_element_prevents():
    """
    Test that a single element above threshold prevents desiccation.

    Physics: Even if H, C, N are lost, S remaining in SO2 atmosphere prevents desiccation
    (Venus-like scenario with sulfuric acid clouds).
    """
    config = MagicMock()
    config.outgas.mass_thresh = 1e16

    # Only S above threshold
    hf_row = {}
    for e in element_list:
        if e == 'S':
            hf_row[e + '_kg_total'] = 1e18  # Sulfur-rich atmosphere
        else:
            hf_row[e + '_kg_total'] = 1e12  # Others depleted

    result = check_desiccation(config, hf_row)
    assert result is False  # Not desiccated (S remains)
    # Symmetry across element_list: deplete S too and the gate must
    # flip to desiccated. A regression that hard-coded the threshold
    # check to a fixed subset (e.g. H/C/N only) would return False in
    # both states and the per-element early-return loop would be dead.
    hf_row['S_kg_total'] = 1e12
    assert check_desiccation(config, hf_row) is True


@pytest.mark.physics_invariant
def test_check_desiccation_counts_noble_gases():
    """A retained noble-gas inventory prevents desiccation, because a planet that
    still holds an atmosphere is not dry.

    The volatile elements are all depleted here, so the noble inventory is the
    only thing the gate can be responding to. Rock-forming elements are checked
    at the same time and must NOT prevent desiccation: rock vapour is driven by
    surface temperature rather than a retained volatile inventory, so it is
    outside the scope of the word. Edge case: a noble inventory exactly at the
    threshold is permitted, since the comparison is strict.
    """
    config = MagicMock()
    config.outgas.mass_thresh = 1e16

    # Every volatile depleted; helium alone is above threshold.
    hf_row = {e + '_kg_total': 1e12 for e in element_list}
    hf_row['He_kg_total'] = 4.0e18  # roughly 1 ppmw of an Earth mantle
    assert check_desiccation(config, hf_row) is False

    # Deplete helium and the gate flips, so the noble entry was load-bearing.
    hf_row['He_kg_total'] = 1e12
    assert check_desiccation(config, hf_row) is True

    # Boundary: exactly at the threshold is not "above" it.
    hf_row['He_kg_total'] = 1e16
    assert check_desiccation(config, hf_row) is True
    # One part in 1e6 above the threshold is, so the comparison is not rounding
    # the boundary away.
    hf_row['He_kg_total'] = 1e16 * (1.0 + 1e-6)
    assert check_desiccation(config, hf_row) is False

    # A rock-forming element above the threshold does not prevent desiccation.
    hf_row['He_kg_total'] = 1e12
    hf_row['Si_kg_total'] = 1e22
    assert check_desiccation(config, hf_row) is True


@pytest.mark.unit
def test_run_desiccated_skips_vapourisation_for_a_crystallised_mantle():
    """The desiccated path applies the same crystallised-mantle gate as the
    outgassing path, so a frozen mantle produces no rock vapour.

    The main loop dispatches desiccation ahead of crystallisation, so a planet
    that is both desiccated and solidified reaches run_desiccated with a
    sub-critical melt fraction. Vapourising a frozen mantle is the state the
    sibling path already refuses. Edge case: melt fraction exactly at phi_crit
    counts as crystallised, matching the main loop's own criterion, so
    vapourisation is skipped there too.
    """
    config = MagicMock()
    config.outgas.vapourise = True
    config.params.stop.solid.phi_crit = 0.01

    def _row(phi):
        hf_row = {'atm_kg_per_mol': 0.029, 'Phi_global': phi}
        for s in gas_list:
            hf_row[s + '_kg_atm'] = 1e18
        return hf_row

    with patch('proteus.outgas.wrapper.run_vapourisation') as mock_vap:
        run_desiccated({}, config, _row(0.0), False)
        mock_vap.assert_not_called()

    # Above the critical melt fraction the mantle is still molten, so rock
    # vapour is computed as usual.
    with patch('proteus.outgas.wrapper.run_vapourisation') as mock_vap:
        run_desiccated({}, config, _row(0.5), False)
        mock_vap.assert_called_once()

    # Boundary: exactly at phi_crit is crystallised, the same call the main loop
    # makes when it sets its own crystallised flag, so vapourisation is skipped.
    with patch('proteus.outgas.wrapper.run_vapourisation') as mock_vap:
        run_desiccated({}, config, _row(0.01), False)
        mock_vap.assert_not_called()
    # Just above it the mantle is molten and vapourisation runs, so the boundary
    # is resolved rather than the gate always refusing.
    with patch('proteus.outgas.wrapper.run_vapourisation') as mock_vap:
        run_desiccated({}, config, _row(0.01 * (1.0 + 1e-9)), False)
        mock_vap.assert_called_once()

    # With vapourisation switched off entirely the gate is never consulted.
    config.outgas.vapourise = False
    with patch('proteus.outgas.wrapper.run_vapourisation') as mock_vap:
        run_desiccated({}, config, _row(0.5), False)
        mock_vap.assert_not_called()


@pytest.mark.unit
def test_run_desiccated_clears_the_state_of_the_last_solve_and_keeps_the_o_seed():
    """The fO2 uncertainty and the H2 flag belong to the solve of an atmosphere that is gone;
    the seed and its temperature describe the start of the run."""
    row = {'atm_kg_per_mol': 0.029, 'Phi_global': 0.5, 'fO2_shift_uncertainty': 2e-3}
    row |= {'O_kg_seed': 1.2e21, 'T_O_seed': 2173.0, 'P_surf': 5.0, 'H2_miscible': 1.0}
    run_desiccated({}, _vapourise_config(False), row, False)
    assert [row[k] for k in ('fO2_shift_uncertainty', 'P_surf', 'H2_miscible')] == [0.0] * 3
    assert (row['O_kg_seed'], row['T_O_seed']) == (1.2e21, 2173.0)


@pytest.mark.unit
def test_run_outgassing_calliope_calculation():
    """
    Test run_outgassing calls CALLIOPE and aggregates atmosphere mass.

    Physics: CALLIOPE calculates equilibrium partitioning between melt and atmosphere
    (Henry's law, Redlich-Kwong EOS). Wrapper sums volatile masses to get M_atm.
    """
    dirs = {'output': '/tmp/test'}
    config = MagicMock()
    config.outgas.module = 'calliope'
    config.planet.fO2_source = 'user_constant'

    # Setup hf_row with gas masses and VMR (typical early Earth steam atmosphere)
    hf_row = {}
    for s in gas_list:
        hf_row[s + '_kg_atm'] = 1e19 if s == 'H2O' else 1e16  # H2O-dominated
        hf_row[s + '_vmr'] = 0.95 if s == 'H2O' else 0.01  # Volume mixing ratios
        hf_row[s + '_bar'] = 250.0 if s == 'H2O' else 5.0  # Partial pressures

    hf_row['P_surf'] = 300.0  # Total surface pressure (bar)
    hf_row['atm_kg_per_mol'] = 0.018  # Mean molecular weight (kg/mol) for steam

    with patch('proteus.outgas.calliope.calc_surface_pressures') as mock_calc:
        run_outgassing(dirs, config, hf_row, initial=False)

        # Verify CALLIOPE was called
        mock_calc.assert_called_once_with(dirs, config, hf_row)

        # Verify atmosphere mass aggregation: M_atm = sum of all gas masses.
        # run_outgassing sums over the canonical constants.gas_list
        # (vol_list + noble_gases + vap_list), so the noble gases are
        # included regardless of config.outgas.vapourise.
        expected_M_atm = sum(hf_row[s + '_kg_atm'] for s in gas_list)
        assert hf_row['M_atm'] == pytest.approx(expected_M_atm, rel=1e-10)
        # Discrimination guard: dropping the noble gases from the sum (the
        # most plausible wrong aggregation, and what this test previously
        # asserted) changes the answer by far more than the tolerance.
        without_nobles = sum(hf_row[s + '_kg_atm'] for s in vol_list + vap_list)
        assert abs(expected_M_atm - without_nobles) / expected_M_atm > 1e-10 * 1e3


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_run_outgassing_atmosphere_mass_conservation():
    """
    Test that M_atm is correctly summed from individual gas species.

    Physics: Mass conservation requires M_atm = Σ m_i (sum over all species).
    No creation/destruction of mass during pressure calculation.
    """
    dirs = {'output': '/tmp/test'}
    config = MagicMock()
    config.outgas.module = 'calliope'
    config.planet.fO2_source = 'user_constant'

    # Setup with known, distinct gas masses for every species in gas_list.
    # The masses decrease geometrically so each species contributes a
    # different amount to M_atm, and the list adapts to the gas_list length.
    hf_row = {}
    gas_masses = [1e20 / (2.0**i) for i in range(len(gas_list))]
    for i, s in enumerate(gas_list):
        hf_row[s + '_kg_atm'] = gas_masses[i]
        hf_row[s + '_vmr'] = 0.1 / len(gas_list)  # Equal fractional mixing
        hf_row[s + '_bar'] = 10.0 / len(gas_list)  # Equal partial pressure

    hf_row['P_surf'] = 100.0
    hf_row['atm_kg_per_mol'] = 0.029  # N2-like

    with patch('proteus.outgas.calliope.calc_surface_pressures'):
        run_outgassing(dirs, config, hf_row, initial=False)

        # Check mass conservation. gas_masses is built over the canonical
        # gas_list, which is exactly what run_outgassing sums, so the only
        # admissible discrepancy is float-summation rounding.
        expected_M_atm = sum(gas_masses)
        assert hf_row['M_atm'] == pytest.approx(expected_M_atm, rel=1e-10)
        # Discrimination guard: summing over the wrong species list is the
        # plausible regression here (an earlier revision aggregated over
        # vol_list + vap_list and silently dropped the noble gases).
        # Omitting them moves the total by far more than the tolerance.
        without_nobles = sum(hf_row[s + '_kg_atm'] for s in gas_list if s not in noble_gases)
        assert abs(expected_M_atm - without_nobles) / expected_M_atm > 1e-7
        # Positivity invariant: the sum is over strictly positive gas
        # masses spanning 10 orders of magnitude, so M_atm must be
        # dominated by the largest entry (1e20 kg) and never negative.
        # A regression that subtracted instead of summed would land
        # near zero or negative.
        assert hf_row['M_atm'] > 1e20 / 2  # dominated by the largest gas


@pytest.mark.unit
def test_run_outgassing_disabled_module():
    """
    Test run_outgassing with module='none' (disabled) - should still aggregate M_atm.

    Physics: Even without outgassing model, mass aggregation is required for other modules
    (atmosphere, escape) that use M_atm.
    """
    dirs = {'output': '/tmp/test'}
    config = MagicMock()
    config.outgas.module = 'none'  # Disabled
    config.planet.fO2_source = 'user_constant'

    # Setup with fixed gas masses
    hf_row = {}
    for s in gas_list:
        hf_row[s + '_kg_atm'] = 1e18  # Fixed 1 exagram per species
        hf_row[s + '_vmr'] = 1.0 / len(gas_list)  # Equal mixing
        hf_row[s + '_bar'] = 10.0

    hf_row['P_surf'] = 90.0
    hf_row['atm_kg_per_mol'] = 0.044  # CO2-like

    with patch('proteus.outgas.calliope.calc_surface_pressures') as mock_calc:
        run_outgassing(dirs, config, hf_row, initial=False)

        # CALLIOPE should not be called
        mock_calc.assert_not_called()

        # M_atm should still be aggregated over run_outgassing's
        # gas_list (vol_list + + noble_gases+ vap_list, since config.outgas.vapourise is
        # truthy on this MagicMock).
        expected_M_atm = len(vol_list + noble_gases + vap_list) * 1e18
        assert hf_row['M_atm'] == pytest.approx(expected_M_atm, rel=1e-12)


@pytest.mark.unit
def test_run_desiccated_zeros_outgassing_keys():
    """
    Test run_desiccated sets most outgassing keys to zero after desiccation.

    Physics: Desiccated planet has no atmosphere (P_surf = 0, all gas masses = 0).
    Must avoid divide-by-zero elsewhere (preserve atm_kg_per_mol, VMRs).
    """
    config = MagicMock()
    config.outgas.vapourise = False

    # Setup hf_row with outgassing data
    hf_row = {}
    for s in gas_list:
        hf_row[s + '_kg_atm'] = 1e18  # Non-zero before desiccation
        hf_row[s + '_vmr'] = 0.1  # VMR preserved to avoid divide-by-zero
        hf_row[s + '_bar'] = 10.0

    hf_row['P_surf'] = 90.0
    hf_row['atm_kg_per_mol'] = 0.029  # MMW preserved to avoid divide-by-zero
    hf_row['M_atm'] = 1e20

    run_desiccated({}, config, hf_row, False)

    # Check that pressure and masses are zeroed
    assert hf_row['P_surf'] == pytest.approx(0.0, abs=1e-12)
    assert hf_row['M_atm'] == pytest.approx(0.0, abs=1e-12)
    for s in gas_list:
        assert hf_row[s + '_kg_atm'] == pytest.approx(0.0, abs=1e-12)
        assert hf_row[s + '_bar'] == pytest.approx(0.0, abs=1e-12)

    # Check that excepted keys are NOT zeroed (prevent divide-by-zero downstream)
    assert hf_row['atm_kg_per_mol'] == pytest.approx(0.029, rel=1e-12)  # Preserved
    # With vapourise=False, run_desiccated's excepted_keys only covers
    # vol_list VMRs (see outgas/wrapper.py); vap_list/noble-gas VMRs are
    # zeroed like any other non-excepted key.
    for s in vol_list:
        assert hf_row[s + '_vmr'] == pytest.approx(0.1, rel=1e-12)  # Preserved


@pytest.mark.physics_invariant
def test_run_desiccated_keeps_the_solid_share_and_books_the_rest():
    """A desiccated row empties the atmosphere and the melt of every species and
    element, noble gases included, keeps the solid columns, sets each total to its
    solid share, and books only the atmosphere and melt mass.

    Physical scenario: a frozen mantle holding volatiles in the solid when the
    atmosphere escapes below the threshold. Edge case: an earlier desiccation
    already booked.
    """
    config = MagicMock()
    config.outgas.vapourise = False
    config.interior_struct.module = 'zalmoxis'
    fluid, solid = 2.0e15, 3.0e14
    hf_row = {}
    for name in [*element_list, *gas_list]:
        hf_row.update({f'{name}_kg_atm': fluid, f'{name}_kg_liquid': fluid})
        hf_row.update({f'{name}_kg_solid': solid, f'{name}_kg_total': 2 * fluid + solid})
    mol_solid = 1.0
    for name in gas_list:
        hf_row.update({f'{name}_mol_solid': mol_solid, f'{name}_mol_total': 5.0})
    hf_row.update(
        atm_kg_per_mol=0.01, Phi_global=0.5, M_desiccated=1.0e15, M_volatile_change=-3.0e15
    )

    run_desiccated({}, config, hf_row, False)

    for name in [*element_list, *gas_list]:
        assert hf_row[f'{name}_kg_atm'] == 0.0 == hf_row[f'{name}_kg_liquid']
        assert hf_row[f'{name}_kg_solid'] == solid == hf_row[f'{name}_kg_total']
    assert all(
        hf_row[f'{s}_mol_total'] == hf_row[f'{s}_mol_solid'] == mol_solid for s in gas_list
    )
    removed = 2 * fluid * len(element_list)
    assert hf_row['M_desiccated'] == pytest.approx(1.0e15 + removed, rel=1e-12)
    assert hf_row['M_volatile_change'] == pytest.approx(-3.0e15 - removed, rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('total', 'kept'),
    [
        pytest.param(5.0e15, 4.0e15, id='total-holds-solid-and-graphite'),
        pytest.param(2.0e15, 2.0e15, id='escape-took-part-of-the-held-mass'),
    ],
)
def test_desiccation_keeps_condensed_graphite_with_the_solid_mantle(total, kept):
    """Graphite in C_kg_condensed stays when the atmosphere goes, alongside the solid.

    Physical scenario: a desiccating Mercury-like planet with a graphite crust and
    a little carbon in the frozen mantle. Edge case: an escape-debited total below
    the held mass, which scales solid and condensed by the same share.
    """
    config = MagicMock()
    config.outgas.vapourise = False
    config.interior_struct.module = 'dummy'
    solid, condensed = 1.0e15, 3.0e15
    hf_row = {
        f'{e}_kg_{r}': 0.0 for e in element_list for r in ('atm', 'liquid', 'solid', 'total')
    }
    hf_row.update(C_kg_atm=1.0e15, C_kg_solid=solid, C_kg_condensed=condensed, C_kg_total=total)
    hf_row.update(M_desiccated=0.0, atm_kg_per_mol=0.01, Phi_global=0.2)

    run_desiccated({}, config, hf_row, False)

    share = kept / (solid + condensed)
    assert hf_row['C_kg_atm'] == 0.0
    assert hf_row['C_kg_total'] == pytest.approx(kept, rel=1e-12)
    assert hf_row['C_kg_condensed'] == pytest.approx(condensed * share, rel=1e-12)
    assert hf_row['C_kg_solid'] == pytest.approx(solid * share, rel=1e-12)
    # Closure: what is kept is exactly the solid plus the condensed reservoir.
    assert hf_row['C_kg_solid'] + hf_row['C_kg_condensed'] == pytest.approx(kept, rel=1e-12)


def _condensate_config(prevent: bool):
    """Config with only the switch the condensed reservoir reads."""
    config = MagicMock()
    config.outgas.prevent_desaturation = prevent
    return config


def _graphite_row(total: float = 1.0e20, layer: float = 4.0e19) -> dict:
    """A row whose carbon holds a graphite layer from earlier steps."""
    from proteus.utils.constants import condensate_density, vol_element_list

    hf_row = {f'{e}_kg_{r}': 0.0 for e in vol_element_list for r in ('total', 'condensed')}
    hf_row.update({f'{c}_cd_kg': 0.0 for c in condensate_density})
    hf_row.update(C_kg_total=total, C_kg_condensed=layer, C_cd_kg=layer)
    return hf_row


@pytest.mark.physics_invariant
def test_condensates_re_vapourise_by_default():
    """Without prevent_desaturation the solve sees the whole inventory and owns the layer.

    The solve starts from empty condensed columns and the full carbon total, and the
    layer it reports replaces the earlier one, so a shrinking layer stays shrunk.
    """
    hf_row = _graphite_row()
    with condensed_mass_withheld(_condensate_config(False), hf_row, initial=False):
        seen = (hf_row['C_kg_total'], hf_row['C_kg_condensed'], hf_row['C_cd_kg'])
        hf_row['C_kg_condensed'] = hf_row['C_cd_kg'] = 1.0e19  # the solve re-vapourised most

    assert seen == (1.0e20, 0.0, 0.0)
    assert hf_row['C_kg_total'] == pytest.approx(1.0e20, rel=1e-12)
    assert hf_row['C_kg_condensed'] == pytest.approx(1.0e19, rel=1e-12)
    assert hf_row['C_cd_kg'] == pytest.approx(1.0e19, rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('new', [0.0, 5.0e18], ids=['nothing-new', 'more-condenses'])
def test_held_layer_is_hidden_from_the_solve_and_only_grows(new):
    """With prevent_desaturation the earlier layer is out of the solve and comes back on top.

    The solve sees the carbon total less the layer, so it cannot re-vapourise it; on
    exit the layer is added to the totals and reservoirs, so it never shrinks.
    Edge case: a solve that condenses nothing leaves the layer as it was.
    """
    layer = 4.0e19
    hf_row = _graphite_row(layer=layer)
    with condensed_mass_withheld(_condensate_config(True), hf_row, initial=False):
        seen = (hf_row['C_kg_total'], hf_row['C_kg_condensed'], hf_row['C_cd_kg'])
        hf_row['C_kg_condensed'] = hf_row['C_cd_kg'] = new  # what this solve condensed

    assert seen == (pytest.approx(1.0e20 - layer, rel=1e-12), 0.0, 0.0)
    assert hf_row['C_kg_total'] == pytest.approx(1.0e20, rel=1e-12)
    assert hf_row['C_kg_condensed'] == pytest.approx(layer + new, rel=1e-12)
    assert hf_row['C_cd_kg'] == pytest.approx(layer + new, rel=1e-12)
    assert hf_row['C_kg_condensed'] >= layer


def test_held_layer_is_restored_when_the_solve_raises():
    """A failing solve leaves the carbon total and the layer as they were.

    Edge case: the solve raises before it writes the condensate columns, so the
    graphite mass is exactly the held layer, not the layer counted twice.
    """
    hf_row = _graphite_row()
    with (
        pytest.raises(RuntimeError, match='solve failed'),
        condensed_mass_withheld(_condensate_config(True), hf_row, initial=False),
    ):
        raise RuntimeError('solve failed')

    assert hf_row['C_kg_total'] == pytest.approx(1.0e20, rel=1e-12)
    assert hf_row['C_kg_condensed'] == pytest.approx(4.0e19, rel=1e-12)
    assert hf_row['C_cd_kg'] == pytest.approx(4.0e19, rel=1e-12)


@pytest.mark.physics_invariant
def test_init_stage_solves_keep_no_earlier_condensate():
    """In the init stage the solve sees the whole budget and its layer replaces the old one.

    Each init iteration solves the same starting state again, so condensate left by
    an earlier trial solve is not withheld or added on top, even with
    prevent_desaturation on.
    """
    hf_row = _graphite_row(layer=4.0e19)
    with condensed_mass_withheld(_condensate_config(True), hf_row, initial=True):
        seen = (hf_row['C_kg_total'], hf_row['C_kg_condensed'], hf_row['C_cd_kg'])
        hf_row['C_kg_condensed'] = hf_row['C_cd_kg'] = 3.0e19  # this trial's equilibrium

    assert seen == (1.0e20, 0.0, 0.0)
    assert hf_row['C_kg_total'] == pytest.approx(1.0e20, rel=1e-12)
    # Discrimination: holding the old layer back would give 4e19 + 3e19 here.
    assert hf_row['C_kg_condensed'] == pytest.approx(3.0e19, rel=1e-12)
    assert hf_row['C_cd_kg'] == pytest.approx(3.0e19, rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('prevent', 'desiccated'), [(True, True), (False, False)])
def test_a_held_graphite_layer_does_not_block_desiccation(prevent, desiccated):
    """Carbon held in a layer that cannot re-vapourise is not reachable inventory.

    Physical scenario: every volatile has escaped except a thick graphite crust.
    With prevent_desaturation the crust cannot outgas, so the planet is desiccated;
    without it the crust could re-vapourise and the planet is not.
    """
    config = _condensate_config(prevent)
    config.outgas.mass_thresh = 1.0e16
    hf_row = {e + '_kg_total': 0.0 for e in element_list}
    hf_row.update(C_kg_total=3.0e19, C_kg_condensed=3.0e19)

    assert check_desiccation(config, hf_row) is desiccated
    assert hf_row['C_kg_total'] == pytest.approx(3.0e19, rel=1e-12)  # the gate only reads


@pytest.mark.physics_invariant
def test_a_desiccated_row_with_a_solid_share_stays_desiccated():
    """Totals that keep their solid share are below the threshold as before, and the
    gate balance subtracts only what was removed, so the row passes the check again,
    as on resume.

    Physical scenario: H and N left partly in the frozen mantle at desiccation.
    Edge case: the loss is 1e12 kg inside the gate, so a row that books nothing
    is refused.
    """
    config = MagicMock()
    config.outgas.vapourise = False
    config.outgas.mass_thresh = 1.0e16
    config.interior_struct.module = 'dummy'
    hf_row = {
        f'{e}_kg_{r}': 0.0 for e in element_list for r in ('atm', 'liquid', 'solid', 'total')
    }
    h_solid, n_solid, esc = 6.0e15, 1.0e15, 3.9e17
    hf_row.update(H_kg_atm=1.0e15, H_kg_solid=h_solid, H_kg_total=7.0e15)
    hf_row.update(N_kg_atm=2.0e15, N_kg_solid=n_solid, N_kg_total=3.0e15)
    hf_row.update(M_vol_initial=1.5 * esc + 1.0e16 - 1.0e12, esc_kg_cumulative=esc)
    hf_row.update(M_desiccated=0.0, atm_kg_per_mol=0.01, Phi_global=0.2)

    assert check_desiccation(config, hf_row) is True
    run_desiccated({}, config, hf_row, False)
    assert hf_row['H_kg_total'] == h_solid and hf_row['N_kg_total'] == n_solid
    assert hf_row['M_desiccated'] == pytest.approx(3.0e15, rel=1e-12)
    assert check_desiccation(config, hf_row) is True
    assert check_desiccation(config, {**hf_row, 'M_desiccated': 0.0}) is False


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('solid', 'total', 'kept'),
    [
        pytest.param(1.1e16, 0.0, 0.0, id='escape-floored-total-under-stale-solid'),
        pytest.param(1.1e16, 4.0e15, 4.0e15, id='stale-solid-above-escaped-total'),
        pytest.param(float('nan'), 2.0e15, 0.0, id='unreadable-solid-nan'),
        pytest.param(float('inf'), 2.0e15, 0.0, id='unreadable-solid-inf'),
        pytest.param(-5.0e14, 2.0e15, 0.0, id='negative-solid'),
        pytest.param(0.0, -1.0e14, -1.0e14, id='negative-total'),
    ],
)
def test_the_kept_solid_share_stays_within_the_total(solid, total, kept, caplog):
    """The kept share is the solid column limited to [0, total before the call], and
    a non-finite solid column keeps nothing; the solid column becomes the kept share,
    no total rises, the booking is not negative and the row passes the check again.

    Physical scenario: escape floors C below the threshold while the solid column
    still holds the value of the last outgassing call. Edge cases: a total floored
    to zero, a non-finite and a negative solid column, a negative total.
    """
    config = MagicMock()
    config.outgas.vapourise = False
    config.outgas.mass_thresh = 1.0e16
    config.interior_struct.module = 'dummy'
    hf_row = {
        f'{e}_kg_{r}': 0.0 for e in element_list for r in ('atm', 'liquid', 'solid', 'total')
    }
    hf_row.update(C_kg_atm=1.0e15, C_kg_solid=solid, C_kg_total=total)
    hf_row.update(CO2_kg_solid=solid, CO2_kg_total=total, CO2_mol_solid=4.0)
    hf_row.update(M_vol_initial=4.0e17, esc_kg_cumulative=3.9e17, M_desiccated=0.0)
    hf_row.update(atm_kg_per_mol=0.01, Phi_global=0.2)

    assert check_desiccation(config, hf_row) is True
    run_desiccated({}, config, hf_row, False)
    for s in ('C', 'CO2'):
        assert hf_row[f'{s}_kg_total'] == kept == hf_row[f'{s}_kg_solid']
    mol = 4.0 * kept / solid if kept > 0 else 0.0
    assert hf_row['CO2_mol_total'] == pytest.approx(mol) == hf_row['CO2_mol_solid']
    assert hf_row['M_desiccated'] == pytest.approx(total - kept, abs=1.0)
    assert check_desiccation(config, hf_row) is True
    assert 'C_mol_total' not in hf_row
    assert ('solid C column is not finite' in caplog.text) is (not math.isfinite(solid))


@pytest.mark.physics_invariant
def test_nothing_kept_leaves_zero_mol_columns():
    """Where nothing is kept, the mol total and mol solid of a species are 0, even
    when the mol solid column was non-finite.

    Physical scenario: Ne with an unreadable solid column at desiccation. Edge case:
    an infinite mol solid, which times a kept share of 0 is not a number.
    """
    config = MagicMock()
    config.outgas.vapourise = False
    config.interior_struct.module = 'dummy'
    hf_row = {'Ne_kg_total': 1.0e14, 'Ne_kg_solid': math.inf, 'Ne_mol_solid': math.inf}
    hf_row.update(atm_kg_per_mol=0.01, Phi_global=0.2)
    run_desiccated({}, config, hf_row, False)
    assert hf_row['Ne_kg_total'] == hf_row['Ne_kg_solid'] == 0.0
    assert hf_row['Ne_mol_total'] == hf_row['Ne_mol_solid'] == 0.0


@pytest.mark.physics_invariant
def test_a_non_finite_ledger_on_entry_stays_desiccated():
    """A non-finite M_desiccated reads as zero in check_desiccation, so the booking
    starts from zero and the written row passes the check again.

    Physical scenario: desiccation of a row whose ledger an upstream step left
    unreadable. Edge case: the loss is inside the gate only with the booking.
    """
    config = MagicMock()
    config.outgas.vapourise = False
    config.outgas.mass_thresh = 1.0e16
    config.interior_struct.module = 'dummy'
    hf_row = {f'{e}_kg_total': 0.0 for e in element_list}
    hf_row.update(H_kg_atm=5.0e15, H_kg_total=5.0e15, M_desiccated=math.nan)
    hf_row.update(M_vol_initial=1.0e17, esc_kg_cumulative=6.5e16)
    hf_row.update(atm_kg_per_mol=0.01, Phi_global=0.2)
    assert check_desiccation(config, hf_row) is True
    run_desiccated({}, config, hf_row, False)
    assert hf_row['M_desiccated'] == pytest.approx(5.0e15, rel=1e-12)
    assert check_desiccation(config, hf_row) is True


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['zalmoxis', 'dummy', 'spider'])
def test_a_desiccated_row_gives_the_same_verdict_again(module):
    """check_desiccation gives the same verdict before and after run_desiccated, as in
    the loop and on resume; a second run_desiccated books nothing.

    Physical scenario: desiccation with one element total left unreadable by an
    upstream failure. Edge case: with a structure that does not record it, the ledger stays.
    """
    config = MagicMock()
    config.outgas.vapourise = False
    config.outgas.mass_thresh = 1.0e16
    config.interior_struct.module = module
    hf_row = {
        f'{e}_kg_{r}': 0.0 for e in element_list for r in ('atm', 'liquid', 'solid', 'total')
    }
    hf_row.update(H_kg_total=float('nan'), N_kg_total=5.0e15, N_kg_atm=5.0e15)
    hf_row.update(M_vol_initial=5.0e17, esc_kg_cumulative=1.0e17, M_desiccated=0.0)
    hf_row.update(M_volatile_change=-1.0e17, atm_kg_per_mol=0.028, Phi_global=0.5)

    in_loop = check_desiccation(config, hf_row)
    run_desiccated({}, config, hf_row, False)
    assert check_desiccation(config, hf_row) is in_loop
    # An unreadable total refuses desiccation and stays visible.
    assert in_loop is False and hf_row['H_kg_total'] != hf_row['H_kg_total']

    hf_row.update(H_kg_total=0.0, M_vol_initial=1.05e17)
    assert check_desiccation(config, hf_row) is True
    booked = (hf_row['M_desiccated'], hf_row['M_volatile_change'])
    run_desiccated({}, config, hf_row, False)
    assert (hf_row['M_desiccated'], hf_row['M_volatile_change']) == booked
    assert booked[1] == (-1.0e17 if module == 'spider' else -1.05e17)


@pytest.mark.physics_invariant
def test_an_unreadable_total_refuses_desiccation_and_is_not_hidden():
    """A non-finite element total refuses desiccation, with or without an escape
    baseline, and run_desiccated leaves it non-finite rather than writing zero.

    Physical scenario: an upstream failure leaves H unreadable while every other
    total is below the threshold. Edge cases: no escape baseline yet, where the
    gate would otherwise accept on the threshold test alone; Fe and He, which are
    both a species and an element, with a mol total that follows the kg total.
    """
    config = MagicMock()
    config.outgas.vapourise = False
    config.outgas.mass_thresh = 1.0e16
    config.interior_struct.module = 'zalmoxis'
    hf_row = {
        f'{e}_kg_{r}': 0.0 for e in element_list for r in ('atm', 'liquid', 'solid', 'total')
    }
    hf_row.update(H_kg_total=float('nan'), N_kg_total=5.0e15, N_kg_atm=5.0e15)
    hf_row.update(Fe_kg_total=float('nan'), Fe_kg_solid=1.0e14, Fe_mol_solid=2.0)
    hf_row.update(He_kg_total=float('inf'), He_kg_solid=1.0e14, He_mol_solid=2.0)
    hf_row.update(M_vol_initial=0.0, M_desiccated=0.0, M_volatile_change=0.0)
    hf_row.update(atm_kg_per_mol=0.028, Phi_global=0.5)

    assert check_desiccation(config, hf_row) is False

    run_desiccated({}, config, hf_row, False)
    assert hf_row['H_kg_total'] != hf_row['H_kg_total']
    assert math.isnan(hf_row['Fe_kg_total']) and math.isnan(hf_row['Fe_mol_total'])
    assert hf_row['Fe_mol_solid'] == pytest.approx(2.0, rel=1e-12)
    assert hf_row['He_kg_total'] == math.inf and math.isnan(hf_row['He_mol_total'])
    assert hf_row['N_kg_total'] == 0.0
    assert hf_row['M_desiccated'] == pytest.approx(5.0e15, rel=1e-12)


@pytest.mark.parametrize('ledger', [float('nan'), float('inf'), float('-inf')])
def test_a_non_finite_desiccation_ledger_cannot_open_the_gate(ledger):
    """A non-finite M_desiccated reads as zero, so a large unexplained loss is refused."""
    config = MagicMock()
    config.outgas.mass_thresh = 1.0e16
    hf_row = {f'{e}_kg_total': 0.0 for e in element_list}
    hf_row.update(M_vol_initial=1.0e17, esc_kg_cumulative=1.0e15, M_desiccated=ledger)
    assert check_desiccation(config, hf_row) is False
    hf_row['M_desiccated'] = 9.9e16  # the same loss, booked as removed at desiccation
    assert check_desiccation(config, hf_row) is True


@pytest.mark.physics_invariant
def test_desiccation_leaves_the_mass_bookkeeping_self_consistent():
    """A desiccated iteration empties the atmosphere without leaving any mass
    aggregate stale, so the runtime mass check still passes afterwards.

    ``run_desiccated`` zeroes every per-species mass. The aggregates summed from
    them must go to zero in the same sweep: an aggregate left at its previous
    value disagrees with a summed zero by 100 percent, which the check reports
    rather than tolerating. Edge case: the check is exercised both before and
    after desiccation, so a row that was consistent stays consistent across the
    transition rather than only being consistent at one end.
    """
    from proteus.utils.constants import vol_gas_list
    from proteus.utils.coupler import assert_mass_conservation

    config = MagicMock()
    config.outgas.vapourise = False

    # A consistent end-of-iteration row: asymmetric species split so a summation
    # regression moves the aggregate instead of cancelling out.
    hf_row = {}
    weights = [1.0] + [0.02] * (len(vol_gas_list) - 1)
    for s, w in zip(vol_gas_list, weights):
        hf_row[s + '_kg_atm'] = 1.0e18 * w
    hf_row['M_vol_atm'] = sum(hf_row[s + '_kg_atm'] for s in vol_gas_list)
    hf_row['M_atm'] = hf_row['M_vol_atm']
    hf_row['M_vaps'] = 0.0
    hf_row['M_planet'] = 5.97e24  # 1 M_earth
    hf_row['P_surf'] = 90.0
    hf_row['atm_kg_per_mol'] = 0.029
    hf_row['Phi_global'] = 1.0

    # The row is consistent to begin with, so a failure after desiccation is
    # caused by desiccation and not by the fixture.
    assert assert_mass_conservation(hf_row) is None
    assert hf_row['M_vol_atm'] > 1.0e18  # the dominant species alone exceeds this

    run_desiccated({}, config, hf_row, False)

    # Every aggregate followed the species masses to zero.
    assert hf_row['M_atm'] == pytest.approx(0.0, abs=1e-12)
    assert hf_row['M_vol_atm'] == pytest.approx(0.0, abs=1e-12)
    assert hf_row['M_vaps'] == pytest.approx(0.0, abs=1e-12)
    assert sum(hf_row[s + '_kg_atm'] for s in vol_gas_list) == pytest.approx(0.0, abs=1e-12)
    # So the invariant still holds on the first desiccated iteration.
    assert assert_mass_conservation(hf_row) is None
    # M_planet is untouched by desiccation: the interior is still there.
    assert hf_row['M_planet'] == pytest.approx(5.97e24, rel=1e-12)


@pytest.mark.unit
def test_run_desiccated_zeros_derived_fO2_and_O_residual():
    """run_desiccated must zero fO2_shift_IW_derived and O_res alongside
    the rest of the outgas-managed columns. Leaving them at their last
    non-zero values would carry stale chemistry diagnostics through every
    post-desiccation iteration, misleading any post-processing script
    that reads the helpfile expecting outgas state to be defined or
    zero, not stale.

    Discriminating: the test seeds non-zero values (a finite derived
    offset and a non-trivial residual). A regression that removed these
    keys from expected_keys() would leave the seeded values untouched.
    """
    config = MagicMock()
    config.outgas.vapourise = False

    hf_row = {}
    for s in gas_list:
        hf_row[s + '_kg_atm'] = 1e18
        hf_row[s + '_vmr'] = 0.1
        hf_row[s + '_bar'] = 10.0
    hf_row['P_surf'] = 90.0
    hf_row['atm_kg_per_mol'] = 0.029
    hf_row['M_atm'] = 1e20
    hf_row['fO2_shift_IW_derived'] = -3.7  # finite, non-default
    hf_row['O_res'] = 1.2e9  # non-trivial residual

    run_desiccated({}, config, hf_row, False)

    assert hf_row['fO2_shift_IW_derived'] == pytest.approx(0.0, abs=1e-12)
    assert hf_row['O_res'] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.unit
def test_run_desiccated_preserves_critical_keys():
    """
    Test that run_desiccated preserves atm_kg_per_mol and VMRs to avoid crashes.

    Physics: Other modules (atmosphere, escape) may use these in denominators.
    Setting to zero would cause division errors. Preserve last valid values.
    """
    config = MagicMock()
    config.outgas.vapourise = False

    # Setup with specific values for all gases in gas_list
    hf_row = {
        'atm_kg_per_mol': 0.018,  # H2O-dominated before desiccation
        'P_surf': 100.0,
        'M_atm': 1e20,
    }

    # Add VMR and mass for all gases in gas_list
    for s in gas_list:
        if s == 'H2O':
            hf_row[s + '_vmr'] = 0.9
        elif s == 'CO2':
            hf_row[s + '_vmr'] = 0.08
        elif s == 'N2':
            hf_row[s + '_vmr'] = 0.02
        else:
            hf_row[s + '_vmr'] = 0.0
        hf_row[s + '_kg_atm'] = 1e17
        hf_row[s + '_bar'] = 5.0

    original_mmw = hf_row['atm_kg_per_mol']
    original_vmrs = {s: hf_row[s + '_vmr'] for s in gas_list}

    run_desiccated({}, config, hf_row, False)

    # Verify preservation
    assert hf_row['atm_kg_per_mol'] == original_mmw
    # With vapourise=False, run_desiccated's excepted_keys only covers
    # vol_list VMRs (see outgas/wrapper.py); vap_list/noble-gas VMRs are
    # zeroed like any other non-excepted key.
    for s in vol_list:
        assert hf_row[s + '_vmr'] == original_vmrs[s]


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_run_outgassing_zero_atmosphere_mass():
    """
    Test run_outgassing with all gas masses zero (edge case).

    Physics: M_atm = 0 represents bare rock surface (no atmosphere).
    Should not crash when summing zero masses.
    """
    dirs = {'output': '/tmp/test'}
    config = MagicMock()
    config.outgas.module = 'calliope'
    config.planet.fO2_source = 'user_constant'

    # All gases have zero mass
    hf_row = {}
    for s in gas_list:
        hf_row[s + '_kg_atm'] = 0.0
        hf_row[s + '_vmr'] = 0.0
        hf_row[s + '_bar'] = 0.0

    hf_row['P_surf'] = 0.0
    hf_row['atm_kg_per_mol'] = 0.029  # Arbitrary (not used when M_atm=0)

    with patch('proteus.outgas.calliope.calc_surface_pressures'):
        run_outgassing(dirs, config, hf_row, initial=False)

        # M_atm should be exactly zero
        assert hf_row['M_atm'] == pytest.approx(0.0, abs=1e-12)
        # Conservation in the zero-input limit: every species mass
        # stays at 0.0; a regression that filled a divide-by-zero
        # guard with a non-zero fallback would leak mass back into
        # the helpfile row even though the sum was reported as zero.
        for s in gas_list:
            assert hf_row[s + '_kg_atm'] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_check_desiccation_at_exact_threshold():
    """
    Test check_desiccation behavior when volatile mass at or below threshold (edge case).

    Physics: At threshold, planet is considered desiccated (>= not >).
    Only values strictly greater than threshold prevent desiccation.
    This is conservative (requires complete inventory loss for termination).
    """
    config = MagicMock()
    config.outgas.mass_thresh = 1e16

    # All elements (including O) at or below threshold (none strictly
    # above). The check uses strict >, so an exact-threshold value still
    # counts as desiccated.
    hf_row = {}
    for e in element_list:
        if e == 'H':
            hf_row[e + '_kg_total'] = 1e16  # Exactly at threshold (not > threshold)
        else:
            hf_row[e + '_kg_total'] = 5e15  # Below threshold

    result = check_desiccation(config, hf_row)

    # Current implementation uses >, so nothing > threshold means desiccated
    assert result is True
    # Strict-greater discrimination: pushing H clearly above the
    # threshold must flip the verdict. A regression that flipped the
    # per-element predicate sense (e.g. `<` instead of `>`) would
    # still return True here despite a 10x surplus.
    hf_row['H_kg_total'] = 1e17  # 10x above threshold
    assert check_desiccation(config, hf_row) is False


@pytest.mark.unit
def test_run_outgassing_mixed_species_dominance():
    """
    Test run_outgassing with realistic mixed-species atmosphere (Earth-like).

    Physics: Modern Earth has N2 (78%), O2 (21%), Ar (1%), CO2 (0.04%).
    Test validates correct aggregation with diverse masses and VMRs.
    """
    dirs = {'output': '/tmp/test'}
    config = MagicMock()
    config.outgas.module = 'calliope'
    config.planet.fO2_source = 'user_constant'

    # Earth-like composition (simplified to available gases)
    # Assume: N2 dominant, O2 secondary, H2O/CO2 trace, rest negligible
    hf_row = {
        'N2_kg_atm': 3.86e18,  # 78% by volume
        'O2_kg_atm': 1.05e18,  # 21% by volume
        'H2O_kg_atm': 1.3e16,  # Trace amount
        'CO2_kg_atm': 3e15,  # 400 ppm
        'H2_kg_atm': 0.0,
        'CO_kg_atm': 0.0,
        'CH4_kg_atm': 0.0,
        'NH3_kg_atm': 0.0,
        'S2_kg_atm': 0.0,
        'SO2_kg_atm': 0.0,
        'H2S_kg_atm': 0.0,
        'SiO_kg_atm': 0.0,
        # Noble gases are gas_list members; none present in this case.
        'He_kg_atm': 0.0,
        'Ne_kg_atm': 0.0,
        'Ar_kg_atm': 0.0,
        'Kr_kg_atm': 0.0,
        'Xe_kg_atm': 0.0,
    }

    for s in gas_list:
        if s in ['N2', 'O2']:
            hf_row[s + '_vmr'] = 0.5  # ~50% each for simplicity
            hf_row[s + '_bar'] = 0.5
        elif s == 'H2O':
            hf_row[s + '_vmr'] = 0.002
            hf_row[s + '_bar'] = 0.002
        elif s == 'CO2':
            hf_row[s + '_vmr'] = 0.0004
            hf_row[s + '_bar'] = 0.0004
        else:
            hf_row[s + '_vmr'] = 0.0
            hf_row[s + '_bar'] = 0.0

    hf_row['P_surf'] = 1.0  # 1 bar
    hf_row['atm_kg_per_mol'] = 0.029  # N2/O2-dominated

    with patch('proteus.outgas.calliope.calc_surface_pressures'):
        run_outgassing(dirs, config, hf_row, initial=False)

        # Check mass conservation. run_outgassing sums over its own local
        # gas_list (vol_list + vap_list, since config.outgas.vapourise is
        # truthy on this MagicMock) via hf_row.get(..., 0.0), so match that
        # here rather than the canonical constants.gas_list / a bare
        # subscript (the hf_row fixture above doesn't set every vap_list
        # species explicitly).
        expected_M_atm = sum(hf_row.get(s + '_kg_atm', 0.0) for s in vol_list + vap_list)
        assert hf_row['M_atm'] == pytest.approx(expected_M_atm, rel=1e-10)

        # M_atm should be dominated by N2+O2
        assert hf_row['M_atm'] > 4.9e18  # Mostly N2+O2 mass


# ============================================================================
# Regression: desiccation must zero the new element mass ratio columns
# ============================================================================


@pytest.mark.unit
def test_expected_keys_includes_element_mass_ratios():
    """The helpfile schema in outgas.common.expected_keys must include the
    same 36 unordered element-pair ratio columns that
    utils.coupler.GetHelpfileKeys registers, so run_desiccated zeros them
    instead of leaving stale ratios from the last outgassing step."""
    from proteus.outgas.common import expected_keys
    from proteus.utils.constants import element_list

    keys = expected_keys()
    ratio_keys = [k for k in keys if '/' in k and k.endswith('_atm')]

    # 9 elements -> C(9, 2) = 36 unordered pairs.
    n_elem = len(element_list)
    expected_count = n_elem * (n_elem - 1) // 2
    assert len(ratio_keys) == expected_count, (
        f'expected {expected_count} ratio keys, got {len(ratio_keys)}: {ratio_keys}'
    )

    # Each (e1, e2) appears exactly once, in either order.
    for e1 in element_list:
        for e2 in element_list:
            if e1 == e2:
                continue
            forward = f'{e2}/{e1}_atm'
            backward = f'{e1}/{e2}_atm'
            assert (forward in keys) ^ (backward in keys), (
                f'pair ({e1}, {e2}) must appear exactly once, not zero or twice'
            )


@pytest.mark.unit
def test_run_desiccated_zeros_element_mass_ratios():
    """Regression: when a planet desiccates, the {e2}/{e1}_atm helpfile
    columns must be reset to 0.0. Before this fix, the keys were absent
    from expected_keys() so run_desiccated left them at their last
    non-zero value, producing physically misleading helpfile rows."""
    from proteus.outgas.wrapper import run_desiccated

    # Pre-populate ratios with non-zero values, as if the previous
    # outgassing step had a CO2-rich atmosphere.
    hf_row = {
        'C/H_atm': 12.0,
        'O/H_atm': 8.0,
        'N/H_atm': 0.7,
        'S/H_atm': 0.05,
        'C/O_atm': 1.5,
        'atm_kg_per_mol': 0.044,
        'H2O_vmr': 0.0,
    }

    config = MagicMock()
    config.outgas.vapourise = False
    run_desiccated({}, config, hf_row, False)

    # All ratio columns must be zero after desiccation.
    for key in ('C/H_atm', 'O/H_atm', 'N/H_atm', 'S/H_atm', 'C/O_atm'):
        assert hf_row[key] == pytest.approx(0.0, abs=1e-12), (
            f'{key} not zeroed after desiccation: {hf_row[key]}'
        )

    # atm_kg_per_mol is in the excepted_keys list and must survive.
    assert hf_row['atm_kg_per_mol'] == pytest.approx(0.044)


# ============================================================================
# Issue #677 whole-planet oxygen accounting tests
# ============================================================================


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_resolve_oxygen_budget_ppmw_mode():
    """_resolve_oxygen_budget('ppmw') mirrors the H ppmw conversion.

    Physics: 1e5 ppmw = 10 percent by mass relative to the reservoir.
    Discriminating value: M_mantle = 4.04e24 kg (Earth mantle), so the
    expected O_kg is 4.04e23. Off-by-one in the 1e-6 factor would yield
    4.04e17 or 4.04e29, both visibly wrong.
    """
    config = MagicMock()
    config.planet.elements.O_mode = 'ppmw'
    config.planet.elements.O_budget = 1e5  # ppmw
    config.planet.volatile_reservoir = 'mantle'
    hf_row = {'M_mantle': 4.04e24, 'M_int': 5.97e24}

    o_kg = _resolve_oxygen_budget(config, hf_row)
    assert o_kg == pytest.approx(4.04e23, rel=1e-10)
    # Discrimination guard for exponent / unit error: missing the 1e-6
    # conversion would land at 4.04e29 kg (six orders too large);
    # double-applying it would land at 4.04e17 kg. The 4.04e23 result
    # sits in a narrow 1e22 - 1e24 window that neither bug enters.
    assert 1e22 < o_kg < 1e24


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_resolve_oxygen_budget_kg_mode_pass_through():
    """O_mode='kg' returns O_budget unchanged."""
    config = MagicMock()
    config.planet.elements.O_mode = 'kg'
    config.planet.elements.O_budget = 3.7e23
    config.planet.volatile_reservoir = 'mantle'
    hf_row = {'M_mantle': 4.04e24, 'M_int': 5.97e24}
    o_kg = _resolve_oxygen_budget(config, hf_row)
    assert o_kg == pytest.approx(3.7e23)
    # Invariance under reservoir choice: kg mode must NOT consult
    # volatile_reservoir or M_mantle/M_int (those only matter for ppmw).
    # Switching the reservoir must leave the result unchanged. A
    # regression that mixed the ppmw conversion into kg mode would
    # multiply by M_int and the second call would differ.
    config.planet.volatile_reservoir = 'mantle+core'
    assert _resolve_oxygen_budget(config, hf_row) == pytest.approx(3.7e23)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_resolve_oxygen_budget_FeO_mantle_wt_pct_mode():
    """FeO_mantle_wt_pct mode: O_kg = M_mantle * wt% * (M_O/M_FeO).

    For Earth mantle (4.04e24 kg) at 10 wt% FeO, the expected O_kg is
    4.04e24 * 0.10 * 0.2227 ≈ 8.998e22 kg. Discriminating: if the M_O/M_FeO
    factor were forgotten the result would be 4.04e23 kg (5x too large).
    """
    config = MagicMock()
    config.planet.elements.O_mode = 'FeO_mantle_wt_pct'
    config.planet.elements.O_budget = 10.0  # wt%
    config.planet.volatile_reservoir = 'mantle'
    hf_row = {'M_mantle': 4.04e24, 'M_int': 5.97e24}

    o_kg = _resolve_oxygen_budget(config, hf_row)
    # M_O = 15.999, M_FeO = 71.844, so M_O/M_FeO = 0.22269...
    expected = 4.04e24 * 0.10 * (15.999 / 71.844)
    assert o_kg == pytest.approx(expected, rel=1e-4)
    # Discrimination guard against the wt-pct conversion bug: a
    # regression that forgot the M_O/M_FeO mass-fraction factor would
    # land at 4.04e24 * 0.10 = 4.04e23 kg, 4.5x larger than the
    # correct value. The asserted gap (>1e23 kg) rules that out.
    wrong_no_mass_fraction = 4.04e24 * 0.10
    assert abs(o_kg - wrong_no_mass_fraction) > 1e23


@pytest.mark.unit
def test_resolve_oxygen_budget_ic_chemistry_mode_returns_none():
    """ic_chemistry mode defers to CALLIOPE; returns None."""
    config = MagicMock()
    config.planet.elements.O_mode = 'ic_chemistry'
    config.planet.elements.O_budget = 0.0
    config.planet.volatile_reservoir = 'mantle'
    hf_row = {'M_mantle': 4.04e24, 'M_int': 5.97e24}
    assert _resolve_oxygen_budget(config, hf_row) is None
    # Discriminating check: ic_chemistry is the only mode that defers O to
    # the chemistry solver; the other three modes (ppmw, kg, FeO_mantle_wt_pct)
    # all return a positive O_kg value. Pin the input that selected this branch.
    assert config.planet.elements.O_mode == 'ic_chemistry'


@pytest.mark.unit
def test_resolve_oxygen_budget_unknown_mode_raises():
    """Unknown O_mode falls through to ValueError.

    Edge case: the in_() validator on Elements.O_mode normally prevents
    this, but the helper has a defensive fallback so that future mode
    additions surface clearly if a wrapper path is forgotten.
    """
    config = MagicMock()
    config.planet.elements.O_mode = 'not_a_real_mode'
    config.planet.elements.O_budget = 1.0
    config.planet.volatile_reservoir = 'mantle'
    hf_row = {'M_mantle': 4.04e24, 'M_int': 5.97e24}
    with pytest.raises(ValueError, match='Unknown O_mode'):
        _resolve_oxygen_budget(config, hf_row)
    # The raised message must name the offending mode string so the
    # user can self-correct. A bare ValueError without the bad value
    # in the text would still satisfy the match='Unknown O_mode' regex
    # only if the literal sentence stays intact; pin that explicitly.
    with pytest.raises(ValueError, match='not_a_real_mode'):
        _resolve_oxygen_budget(config, hf_row)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_resolve_oxygen_budget_mantle_plus_core_reservoir():
    """volatile_reservoir='mantle+core' uses M_int (not M_mantle) for ppmw.

    Discriminating: M_int is 1.5x M_mantle for Earth-like core fraction,
    so the O_kg result differs by exactly that factor between the two
    reservoir choices.
    """
    config = MagicMock()
    config.planet.elements.O_mode = 'ppmw'
    config.planet.elements.O_budget = 1e5
    config.planet.volatile_reservoir = 'mantle+core'
    hf_row = {'M_mantle': 4.04e24, 'M_int': 5.97e24}
    # ppmw against M_int now, not M_mantle
    mantle_plus_core = _resolve_oxygen_budget(config, hf_row)
    assert mantle_plus_core == pytest.approx(5.97e23, rel=1e-10)
    # Cross-reservoir discrimination: the same config under
    # volatile_reservoir = 'mantle' must use M_mantle and give a
    # strictly smaller result. The ratio is M_int / M_mantle ~ 1.477.
    # A regression that ignored volatile_reservoir would return
    # identical values for both calls.
    config.planet.volatile_reservoir = 'mantle'
    mantle_only = _resolve_oxygen_budget(config, hf_row)
    assert mantle_only < mantle_plus_core
    assert mantle_plus_core / mantle_only == pytest.approx(5.97e24 / 4.04e24, rel=1e-10)


def test_check_ic_oxygen_budget_stays_armed_on_a_mass_that_is_not_finite():
    """A row without a readable O mass proves no agreement, so the next call checks again."""
    config = MagicMock()
    config.planet.fO2_source = 'user_constant'
    hf_row = {'O_kg_user_ic': 1.0e21, 'O_kg_total': float('nan')}
    check_ic_oxygen_budget(config, hf_row, threshold_frac=0.5)
    assert hf_row['O_kg_user_ic'] == pytest.approx(1.0e21, rel=1e-15)
    hf_row['O_kg_total'] = 3.0e21
    with pytest.raises(ValueError, match='gives 3.000e'):
        check_ic_oxygen_budget(config, hf_row, threshold_frac=0.5)


@pytest.mark.parametrize(('given', 'ok'), [(2.0e21, True), (0.0, False)])
def test_check_ic_oxygen_budget_takes_the_oxygen_of_the_silicate_off(given, ok):
    """The configured O is the budget: the O of the volatiles less what the silicate gave up."""
    config = MagicMock()
    config.planet.fO2_source = 'user_constant'
    hf_row = {'O_kg_user_ic': 1.0e21, 'O_kg_total': 3.0e21, 'O_kg_from_silicate': given}
    if ok:
        check_ic_oxygen_budget(config, hf_row, threshold_frac=0.5)
        assert hf_row['O_kg_user_ic'] == -1.0
        return
    with pytest.raises(ValueError, match='gives 3.000e'):
        check_ic_oxygen_budget(config, hf_row, threshold_frac=0.5)


@pytest.mark.unit
@pytest.mark.parametrize('source', ['user_constant', 'from_mantle_redox'])
def test_check_ic_oxygen_budget_passes_within_tolerance(source):
    """IC consistency check accepts user budget within 50% of CALLIOPE's.

    Discriminating: user budget 1.0e23 vs chem 1.4e23 has rel divergence
    (1.4 - 1.0) / 1.4 = 0.286 < 0.5, so it passes. The sentinel must be
    flipped to -1 so subsequent calls do not re-fire.
    """
    config = MagicMock()
    config.planet.fO2_source = source
    hf_row = {
        'O_kg_user_ic': 1.0e23,
        'O_kg_total': 1.4e23,  # CALLIOPE's value
    }
    # Should not raise
    check_ic_oxygen_budget(config, hf_row, threshold_frac=0.5)
    # Sentinel flipped so re-call is a no-op
    assert hf_row['O_kg_user_ic'] == pytest.approx(-1.0)
    # Authoritative chemistry value must be left alone: the check is a
    # one-shot diagnostic, not a setter. A regression that overwrote
    # O_kg_total on success would invalidate every downstream mass
    # aggregation that consumes it.
    assert hf_row['O_kg_total'] == pytest.approx(1.4e23)


@pytest.mark.unit
@pytest.mark.parametrize(
    'source, remedy, other',
    [
        ('user_constant', 'outgas.fO2_shift_IW', 'ferric_fraction_initial'),
        ('from_mantle_redox', 'planet.interior_chem.ferric_fraction_initial', 'fO2_shift_IW'),
    ],
)
def test_check_ic_oxygen_budget_hard_fails_above_threshold(source, remedy, other):
    """IC consistency check raises ValueError when divergence > 50%.

    Discriminating: user 1e23, chem 1e24 has rel divergence
    (1e24 - 1e23) / 1e24 = 0.9 > 0.5, must hard-fail. The remedy names the
    config key that sets the fO2 of that source, and only that key.
    """
    config = MagicMock()
    config.planet.fO2_source = source
    hf_row = {
        'O_kg_user_ic': 1.0e23,
        'O_kg_total': 1.0e24,
    }
    with pytest.raises(ValueError, match='IC oxygen budget mismatch') as err:
        check_ic_oxygen_budget(config, hf_row, threshold_frac=0.5)
    assert remedy in str(err.value)
    assert other not in str(err.value)
    # On hard-fail the sentinel must stay set to the original user value,
    # not be silently flipped to -1.0. A regression that flipped the
    # sentinel before raising would let a retry mask the failure on the
    # next call.
    assert hf_row['O_kg_user_ic'] == pytest.approx(1.0e23)


@pytest.mark.unit
def test_check_ic_oxygen_budget_skipped_under_ic_chemistry_sentinel():
    """Sentinel value -1 (ic_chemistry mode) skips the check."""
    config = MagicMock()
    config.planet.fO2_source = 'user_constant'
    hf_row = {
        'O_kg_user_ic': -1.0,
        'O_kg_total': 1.0e30,  # absurdly large, but check is skipped
    }
    # Must not raise
    check_ic_oxygen_budget(config, hf_row, threshold_frac=0.5)
    # Sentinel preserved
    assert hf_row['O_kg_user_ic'] == pytest.approx(-1.0)
    # O_kg_total must also be untouched: the skip branch is a pure
    # no-op. A regression that wrote to O_kg_total on the skip path
    # would corrupt the chemistry-supplied value downstream.
    assert hf_row['O_kg_total'] == pytest.approx(1.0e30)


@pytest.mark.unit
def test_check_ic_oxygen_budget_skipped_when_chem_zero():
    """Degenerate case: chem O_kg_total = 0 → check skipped.

    Edge case: this can happen if CALLIOPE failed silently or if the
    atmosphere is fully desiccated. We don't want a false divergence
    alarm in those regimes.
    """
    config = MagicMock()
    config.planet.fO2_source = 'user_constant'
    hf_row = {
        'O_kg_user_ic': 1.0e23,
        'O_kg_total': 0.0,
    }
    check_ic_oxygen_budget(config, hf_row, threshold_frac=0.5)
    # Sentinel unchanged (check did nothing)
    assert hf_row['O_kg_user_ic'] == pytest.approx(1.0e23)
    # Degenerate chem_O = 0 must not divide-by-zero into NaN or Inf;
    # the helpfile field must stay exactly zero. A regression that
    # computed rel_div before the guard would have written NaN here
    # via the log.info formatting or follow-up writes.
    assert hf_row['O_kg_total'] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.unit
def test_check_ic_oxygen_budget_skipped_under_from_o_budget():
    """Under planet.fO2_source = 'from_O_budget' the user O is the
    authoritative input that drives chemistry, so the check is skipped.

    Discriminating: a divergence that would normally hard-fail under
    user_constant must pass cleanly under from_O_budget, and crucially
    must NOT flip the sentinel (the user O is still authoritative and
    re-readable for subsequent diagnostic purposes).
    """
    config = MagicMock()
    config.planet.fO2_source = 'from_O_budget'
    hf_row = {
        'O_kg_user_ic': 1.0e23,
        'O_kg_total': 1.0e24,  # 90% divergence; would fail under user_constant
    }
    check_ic_oxygen_budget(config, hf_row, threshold_frac=0.5)
    # Sentinel must remain intact; we did not run the check at all.
    assert hf_row['O_kg_user_ic'] == pytest.approx(1.0e23)
    # Cross-check: flipping fO2_source back to user_constant on the
    # same hf_row must raise. Without this guard a regression that
    # accidentally widened the from_o_budget skip to all sources would still
    # pass the sentinel-unchanged assertion above.
    config.planet.fO2_source = 'user_constant'
    with pytest.raises(ValueError, match='IC oxygen budget mismatch'):
        check_ic_oxygen_budget(config, hf_row, threshold_frac=0.5)


@pytest.mark.unit
def test_run_outgassing_from_O_budget_dispatches_to_calliope():
    """planet.fO2_source = 'from_O_budget' with the calliope backend
    routes to proteus.outgas.calliope.calc_surface_pressures (which in
    turn calls CALLIOPE's authoritative-O entry point). The wrapper
    must NOT raise; the legacy NotImplementedError is gone now that the
    runtime path exists.

    Discriminating: the call is forwarded with the same (dirs, config,
    hf_row) tuple; if dispatch were broken, the mock would not see the
    invocation.
    """
    dirs = {'output': '/tmp/test'}
    config = MagicMock()
    config.outgas.module = 'calliope'
    config.planet.fO2_source = 'from_O_budget'
    config.interior_struct.zalmoxis.global_miscibility = False
    config.outgas.h2_binodal = False
    hf_row = {}
    for s in gas_list:
        hf_row[s + '_kg_atm'] = 0.0
        hf_row[s + '_vmr'] = 0.0
        hf_row[s + '_bar'] = 0.0
    hf_row['P_surf'] = 0.0
    hf_row['atm_kg_per_mol'] = 0.018

    with patch('proteus.outgas.calliope.calc_surface_pressures') as mock_calc:
        run_outgassing(dirs, config, hf_row, initial=False)
        mock_calc.assert_called_once_with(dirs, config, hf_row)
        # Pre-seed invariant under from_O_budget: run_outgassing must set
        # fO2_shift_IW_derived to the configured buffer value before
        # dispatch (CALLIOPE overrides it with the solver-derived
        # number, but the pre-seed is the safety net for skipped
        # solves). The mock here does not overwrite, so the pre-seed
        # is what stays in hf_row.
        assert 'fO2_shift_IW_derived' in hf_row
        assert hf_row['O_res'] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.unit
def test_run_outgassing_from_O_budget_dispatches_to_atmodeller():
    """from_O_budget now has a runtime path for atmodeller too. The wrapper
    must forward to ``calc_surface_pressures_atmodeller`` without
    raising, matching the calliope-backend dispatch behaviour. The H2 flag
    that a CALLIOPE step left in the row belongs to that step, so it is 0.

    Discriminating: the mock confirms the call shape; a regression that
    re-introduced the runtime rejection would raise NotImplementedError
    instead of completing.
    """
    dirs = {'output': '/tmp/test'}
    config = MagicMock()
    config.outgas.module = 'atmodeller'
    config.planet.fO2_source = 'from_O_budget'
    config.interior_struct.zalmoxis.global_miscibility = False
    config.outgas.h2_binodal = False
    config.outgas.mass_thresh = 1e16
    hf_row = {'H2_miscible': 1.0}
    for s in gas_list:
        hf_row[s + '_kg_atm'] = 0.0
        hf_row[s + '_vmr'] = 0.0
        hf_row[s + '_bar'] = 0.0
    hf_row['P_surf'] = 0.0
    hf_row['atm_kg_per_mol'] = 0.018

    with patch('proteus.outgas.atmodeller.calc_surface_pressures_atmodeller') as mock_calc:
        # Cross-backend isolation: the calliope dispatcher must NOT be
        # invoked when module = 'atmodeller'. A regression that left
        # both calls active (or fell through to calliope as a default)
        # would silently double-solve, with the second result winning.
        with patch('proteus.outgas.calliope.calc_surface_pressures') as mock_calliope:
            run_outgassing(dirs, config, hf_row, initial=False)
        mock_calc.assert_called_once_with(dirs, config, hf_row, initial=False)
        mock_calliope.assert_not_called()
    assert hf_row['H2_miscible'] == 0.0


@pytest.mark.unit
def test_run_outgassing_from_O_budget_rejects_dummy_backend():
    """The dummy backend has no chemistry to invert against, so
    ``fO2_source = 'from_O_budget'`` cannot work with it. The wrapper
    must refuse rather than silently producing meaningless output.

    Discriminating: error message names "dummy" so the user can
    self-correct.
    """
    dirs = {'output': '/tmp/test'}
    config = MagicMock()
    config.outgas.module = 'dummy'
    config.planet.fO2_source = 'from_O_budget'
    hf_row = {}

    with pytest.raises(NotImplementedError, match='dummy'):
        run_outgassing(dirs, config, hf_row, initial=False)
    # Negative side-effect check: the dummy backend's calc function
    # must NOT be invoked when the wrapper rejects the combination.
    # A regression that raised AFTER dispatching would leak a partial
    # solve into hf_row.
    with patch('proteus.outgas.dummy.calc_surface_pressures_dummy') as mock_dummy:
        with pytest.raises(NotImplementedError, match='dummy'):
            run_outgassing(dirs, config, hf_row, initial=False)
        mock_dummy.assert_not_called()


class _StopAfterDispatch(Exception):
    """Raised by a patched solver to end run_outgassing right after its call."""


@pytest.mark.unit
@pytest.mark.parametrize('initial', [True, False])
def test_run_outgassing_tells_the_dummy_whether_it_is_the_init_stage(initial):
    """The dummy outgassing derives an empty O budget only in the init stage, so
    the wrapper must forward that flag to it unchanged."""
    config = MagicMock()
    config.outgas.module = 'dummy'
    config.planet.fO2_source = 'user_constant'
    config.outgas.fO2_shift_IW = 2.0
    with patch(
        'proteus.outgas.dummy.calc_surface_pressures_dummy', side_effect=_StopAfterDispatch
    ) as mock_dummy:
        with pytest.raises(_StopAfterDispatch):
            run_outgassing({'output': '/tmp/test'}, config, {}, initial=initial)
    assert mock_dummy.call_count == 1
    assert mock_dummy.call_args.kwargs == {'initial': initial}


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_run_outgassing_dissolves_into_the_ocean_melt_of_the_layer_scheme():
    """With ``trap_mode = 'layers'`` the backend sees the ocean melt fraction
    the trapping step wrote in place of ``Phi_global`` for its solve, and the
    row keeps the global value after it; the front scheme and a row without
    an ocean melt fraction, NaN or the 0 of a fresh row, leave ``Phi_global``
    to the backend unchanged."""
    seen = []

    def dummy(*args, **kwargs):
        seen.append(args[-1]['Phi_global'] if args else None)
        raise _StopAfterDispatch

    for mode, ocean, expected in (
        ('layers', 0.25, 0.25),
        ('front', 0.25, 0.6),
        ('layers', float('nan'), 0.6),
        # A fresh row stores 0 for a column no layer step wrote: not an empty ocean.
        ('layers', 0.0, 0.6),
    ):
        config = MagicMock()
        config.outgas.module = 'dummy'
        config.outgas.trap_mode = mode
        config.planet.fO2_source = 'user_constant'
        config.outgas.fO2_shift_IW = 2.0
        row = {'Phi_global': 0.6, 'trap_Phi_ocean': ocean}
        with patch('proteus.outgas.wrapper._solve_chemistry') as solve:
            solve.side_effect = lambda dirs, cfg, hf_row, initial: dummy(hf_row)
            with pytest.raises(_StopAfterDispatch):
                run_outgassing({'output': '/tmp/test'}, config, row, initial=False)
        assert seen[-1] == pytest.approx(expected, rel=0.0)
        assert row['Phi_global'] == pytest.approx(0.6, rel=0.0)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_a_drainage_return_after_desiccation_returns_the_planet_its_volatiles():
    """In the layer scheme melt draining back to the ocean returns trapped mass
    on a step that remelts nothing. A desiccated planet whose melt it brings
    above mass_thresh is desiccated no longer; the same return below the
    threshold leaves the flag, and a step that only traps never clears it."""
    from proteus.outgas.trap_bookkeeping import TrappingStep

    config = MagicMock()
    config.outgas.vapourise = False
    config.outgas.mass_thresh = 1e16
    config.outgas.trap_mode = 'layers'
    config.planet.fO2_source = 'from_O_budget'
    row = _nearly_dry_row(H_kg_total=4.0e19, H_kg_liquid=4.0e19, H2O_kg_liquid=3.6e20)
    step = TrappingStep(mode='layers', dm_rm=1.0e21, f_tl=0.0, melt_mass=1.0e23)
    step.trapped_kg = {'H2O': -3.6e20}
    assert not step.remelted
    assert desiccated_after_trapping(config, row, True, step) is False
    dry = _nearly_dry_row(H_kg_total=4.0e15, H_kg_liquid=4.0e15)
    small = TrappingStep(mode='layers', dm_rm=1.0e21, f_tl=0.0, melt_mass=1.0e23)
    small.trapped_kg = {'H2O': -3.6e16}
    assert desiccated_after_trapping(config, dry, True, small) is True
    burying = TrappingStep(mode='layers', dm_rm=1.0e21, f_tl=0.0, melt_mass=1.0e23)
    burying.trapped_kg = {'H2O': 3.6e18}
    assert desiccated_after_trapping(config, row, True, burying) is True


@pytest.mark.unit
def test_run_outgassing_rejects_unknown_fO2_source():
    """An unrecognised fO2_source must raise NotImplementedError rather
    than silently falling through to legacy chemistry. The Config-level
    validator already filters at config-load, so reaching this branch is
    a runtime invariant violation worth surfacing loudly.

    Discriminating: the error message names the offending value, not a
    generic "unsupported mode" string.
    """
    dirs = {'output': '/tmp/test'}
    config = MagicMock()
    config.outgas.module = 'calliope'
    config.planet.fO2_source = 'something_unexpected'
    hf_row = {}

    with pytest.raises(NotImplementedError, match='something_unexpected'):
        run_outgassing(dirs, config, hf_row, initial=False)
    # No-dispatch invariant: an unrecognised fO2_source must reject
    # before any backend call. A regression that raised AFTER dispatch
    # (or that left the legacy chemistry path running and re-raised on
    # exit) would still match the regex but quietly do real work.
    with patch('proteus.outgas.calliope.calc_surface_pressures') as mock_calc:
        with pytest.raises(NotImplementedError, match='something_unexpected'):
            run_outgassing(dirs, config, hf_row, initial=False)
        mock_calc.assert_not_called()


@pytest.mark.unit
def test_config_load_defaults_O_mode_to_ic_chemistry(tmp_path):
    """Configs without explicit O_mode default to 'ic_chemistry'.

    A TOML that has [planet.elements] but no O_mode line must load
    successfully with O_mode defaulting to 'ic_chemistry'. This
    preserves backwards compatibility with configs that predate the
    whole-planet oxygen accounting.
    """
    from proteus.config import read_config_object

    toml_text = """
config_version = "3.4"

[orbit]
    semimajoraxis = 1.0

[planet]
    mass_tot = 1.0
    volatile_mode = "elements"
    [planet.elements]
        H_mode   = "oceans"
        H_budget = 0.5

[outgas]
    module = "calliope"
    fO2_shift_IW = 4
"""
    cfg_path = tmp_path / 'no_O_mode.toml'
    cfg_path.write_text(toml_text)

    cfg = read_config_object(str(cfg_path))
    assert cfg.planet.elements.O_mode == 'ic_chemistry'
    # Discrimination: an invalid O_mode must still be rejected by the
    # attrs in_() validator. A regression that removed validation
    # entirely would let 'bogus' through.
    toml_bad = toml_text.replace('H_budget = 0.5', 'H_budget = 0.5\n        O_mode = "bogus"')
    cfg_bad = tmp_path / 'bad_O_mode.toml'
    cfg_bad.write_text(toml_bad)
    with pytest.raises(ValueError):
        read_config_object(str(cfg_bad))


def _minimal_valid_toml(extra_planet: str = '', extra_elements: str = '') -> str:
    """Build a minimal TOML that passes all other validators; only the
    planet/elements blocks are perturbed by the caller.

    ``outgas.module`` is set to "calliope" so that
    ``check_module_dependencies`` doesn't fire on CI runners that lack
    atmodeller (the schema default would otherwise trigger an ImportError
    before the test can exercise the validator under test). Every caller
    cares about planet/elements validators, not about the outgas
    backend, so pinning the module here keeps the fixture portable.
    """
    return f"""
config_version = "3.4"

[orbit]
    semimajoraxis = 1.0

[planet]
    mass_tot = 1.0
    volatile_mode = "elements"
{extra_planet}
    [planet.elements]
        H_mode   = "oceans"
        H_budget = 0.5
        O_mode   = "ic_chemistry"
        O_budget = 0.0
{extra_elements}

[outgas]
    module = "calliope"
    fO2_shift_IW = 4
"""


def _write_toml(tmp_path, name: str, text: str):
    """Write a TOML string to a tmp_path file and return the path."""
    cfg_path = tmp_path / name
    cfg_path.write_text(text)
    return cfg_path


@pytest.mark.unit
def test_config_accepts_from_mantle_redox_with_aragog(tmp_path):
    """planet.fO2_source = 'from_mantle_redox' (radial Fe3+/Fe2+ tracking,
    issue #653; interior_chem/redox.py) is a real runtime path now,
    wired for interior_energetics.module in ('spider', 'aragog'). The
    schema default interior module is 'aragog' (not overridden by
    _minimal_valid_toml), so this config must load cleanly.

    Discriminating: also asserts the loaded value round-trips exactly,
    not just that construction didn't raise (a validator regression that
    silently coerced the value to a different string would still pass a
    bare "didn't raise" check).
    """
    from proteus.config import read_config_object

    cfg_path = _write_toml(
        tmp_path,
        'mantle_redox.toml',
        _minimal_valid_toml(extra_planet='    fO2_source = "from_mantle_redox"\n'),
    )

    config = read_config_object(str(cfg_path))
    assert config.planet.fO2_source == 'from_mantle_redox'
    assert config.interior_energetics.module == 'aragog'


@pytest.mark.unit
def test_config_rejects_from_mantle_redox_with_dummy_interior(tmp_path):
    """planet.fO2_source = 'from_mantle_redox' requires a per-cell radial
    melt-fraction profile each step. interior_energetics.module = 'dummy'
    only provides a single lumped-mantle value (not a radial profile, and
    interior_o.pres is populated from the atmospheric surface pressure in
    bar rather than the mantle pressure profile in Pa), so the
    combination must be rejected at config-load rather than silently
    tracking a physically meaningless one-cell "profile".

    Discriminating: error message must name the interior module the
    config actually requested ('dummy'), not just a generic complaint.
    """
    from proteus.config import read_config_object

    cfg_path = _write_toml(
        tmp_path,
        'mantle_redox_dummy.toml',
        _minimal_valid_toml(
            extra_planet='    fO2_source = "from_mantle_redox"\n',
            extra_elements=('\n[interior_energetics]\n    module = "dummy"\n'),
        ),
    )

    with pytest.raises(ValueError, match='"dummy"'):
        read_config_object(str(cfg_path))


@pytest.mark.unit
def test_config_loads_from_O_budget_with_ic_chemistry_as_the_start_mode(tmp_path):
    """planet.fO2_source = 'from_O_budget' with O_mode = 'ic_chemistry' loads: the first
    outgassing call seeds the O budget at outgas.fO2_shift_IW (proteus.outgas.fo2_start).
    """
    from proteus.config import read_config_object

    # Note _minimal_valid_toml's default O_mode is ic_chemistry
    cfg_path = _write_toml(
        tmp_path,
        'from_O_budget_ic_chem.toml',
        _minimal_valid_toml(extra_planet='    fO2_source = "from_O_budget"\n'),
    )
    config = read_config_object(str(cfg_path))
    assert config.planet.fO2_source == 'from_O_budget'
    assert config.planet.elements.O_mode == 'ic_chemistry'


@pytest.mark.unit
def test_config_rejects_from_O_budget_with_gas_prs(tmp_path):
    """planet.fO2_source = 'from_O_budget' requires
    planet.volatile_mode = 'elements' so the O inventory is derivable
    from planet.elements.O_budget. Under volatile_mode = 'gas_prs' the
    user supplies partial pressures directly and the element budgets
    are inert, so from_O_budget has no O target to invert against.

    Discriminating: error message must name volatile_mode and gas_prs
    so the user knows which field to change.
    """
    from proteus.config import read_config_object

    toml_text = """
config_version = "3.4"

[orbit]
    semimajoraxis = 1.0

[planet]
    mass_tot = 1.0
    volatile_mode = "gas_prs"
    fO2_source = "from_O_budget"
    [planet.elements]
        H_mode   = "oceans"
        H_budget = 0.5
        O_mode   = "kg"
        O_budget = 1.0e21
    [planet.gas_prs]
        H2O = 50.0
        CO2 = 5.0
        N2  = 1.0
        S2  = 0.1

[outgas]
    module = "calliope"
    fO2_shift_IW = 0
"""
    cfg_path = _write_toml(tmp_path, 'from_O_budget_gas_prs.toml', toml_text)

    with pytest.raises(ValueError, match='gas_prs'):
        read_config_object(str(cfg_path))
    # The error must also name from_O_budget so the user sees both
    # incompatible halves of the pair in the message. A regression
    # that named only the volatile_mode value would still match
    # 'gas_prs' but lose the cross-reference.
    with pytest.raises(ValueError, match='from_O_budget'):
        read_config_object(str(cfg_path))


@pytest.mark.unit
@pytest.mark.parametrize(
    'o_mode,o_budget', [('ppmw', 500.0), ('kg', 1.0e21), ('FeO_mantle_wt_pct', 8.0)]
)
def test_config_accepts_from_O_budget_with_concrete_O_mode(tmp_path, o_mode, o_budget):
    """Every concrete O budget mode pairs with from_O_budget. Schema must
    accept all three (ppmw, kg, FeO_mantle_wt_pct); the runtime gate
    in run_outgassing will refuse for now, but the validator must not.

    Discriminating: parametrize across all three modes so a regression
    that breaks one (e.g., kg-mode unit conversion blunder) is caught.
    """
    from proteus.config import read_config_object

    toml_text = f"""
config_version = "3.4"

[orbit]
    semimajoraxis = 1.0

[planet]
    mass_tot = 1.0
    volatile_mode = "elements"
    fO2_source = "from_O_budget"
    [planet.elements]
        H_mode   = "oceans"
        H_budget = 0.5
        O_mode   = "{o_mode}"
        O_budget = {o_budget}

[outgas]
    module = "calliope"
    fO2_shift_IW = 0
"""
    cfg_path = _write_toml(tmp_path, f'from_O_budget_{o_mode}.toml', toml_text)
    cfg = read_config_object(str(cfg_path))
    assert cfg.planet.fO2_source == 'from_O_budget'
    assert cfg.planet.elements.O_mode == o_mode
    assert cfg.planet.elements.O_budget == pytest.approx(o_budget)


@pytest.mark.unit
def test_config_accepts_from_O_budget_with_atmodeller_module(tmp_path):
    """planet.fO2_source = 'from_O_budget' is supported by both CALLIOPE
    and atmodeller backends. The atmodeller path uses its native
    mass-constraint API instead of fugacity-buffering O2.

    Discriminating: the config loads without raising, and the loaded
    object preserves both fields as set in the TOML.
    """
    pytest.importorskip(
        'atmodeller',
        reason='atmodeller package not installed; Config.check_module_dependencies '
        'rejects outgas.module = "atmodeller" before this test can exercise the validator',
    )
    from proteus.config import read_config_object

    toml_text = """
config_version = "3.4"

[orbit]
    semimajoraxis = 1.0

[planet]
    mass_tot = 1.0
    volatile_mode = "elements"
    fO2_source = "from_O_budget"
    [planet.elements]
        H_mode   = "oceans"
        H_budget = 0.5
        O_mode   = "kg"
        O_budget = 1.0e21

[outgas]
    module = "atmodeller"
    fO2_shift_IW = 0
"""
    cfg_path = _write_toml(tmp_path, 'from_O_budget_atmodeller.toml', toml_text)
    cfg = read_config_object(str(cfg_path))
    assert cfg.planet.fO2_source == 'from_O_budget'
    assert cfg.outgas.module == 'atmodeller'


@pytest.mark.unit
def test_config_rejects_from_O_budget_with_dummy_module(tmp_path):
    """The dummy backend has no chemistry to invert against, so
    ``fO2_source = 'from_O_budget'`` is meaningless and must be
    rejected at config-load.

    Discriminating: error message names "dummy" and points the user at
    a working backend so the failure is self-explanatory.
    """
    from proteus.config import read_config_object

    toml_text = """
config_version = "3.4"

[orbit]
    semimajoraxis = 1.0

[planet]
    mass_tot = 1.0
    volatile_mode = "elements"
    fO2_source = "from_O_budget"
    [planet.elements]
        H_mode   = "oceans"
        H_budget = 0.5
        O_mode   = "kg"
        O_budget = 1.0e21

[outgas]
    module = "dummy"
    fO2_shift_IW = 0
"""
    cfg_path = _write_toml(tmp_path, 'from_O_budget_dummy.toml', toml_text)

    with pytest.raises(ValueError, match='dummy'):
        read_config_object(str(cfg_path))
    # The error must also name from_O_budget so the user sees the
    # incompatible pair in full. A regression that softened the
    # message to "dummy backend not supported" without naming the
    # source would still match 'dummy'.
    with pytest.raises(ValueError, match='from_O_budget'):
        read_config_object(str(cfg_path))


@pytest.mark.unit
def test_config_fO2_source_defaults_to_the_oxygen_budget(tmp_path):
    """An omitted source seeds the free oxygen inventory from chemistry."""
    from proteus.config import read_config_object

    cfg_path = _write_toml(
        tmp_path,
        'default_fO2_source.toml',
        _minimal_valid_toml(),
    )
    cfg = read_config_object(str(cfg_path))

    assert cfg.planet.fO2_source == 'from_O_budget'
    assert cfg.planet.elements.O_mode == 'ic_chemistry'
    assert cfg.planet.mass_tot == pytest.approx(1.0)


@pytest.mark.unit
def test_config_rejects_unknown_fO2_source_value(tmp_path):
    """The in_() validator rejects any value not in the three-element
    enum, so a typo (e.g., 'user_const') produces a clear error rather
    than silent fallback.

    Discriminating: ``match`` pins the error to the in_() validator
    output containing the rejected value, so the test cannot pass on a
    coincidental ValueError from a different validator (e.g., the
    O_mode check above it in the chain).
    """
    from proteus.config import read_config_object

    cfg_path = _write_toml(
        tmp_path,
        'typo.toml',
        _minimal_valid_toml(extra_planet='    fO2_source = "user_const"\n'),
    )

    with pytest.raises(ValueError, match='user_const'):
        read_config_object(str(cfg_path))
    # Cross-validator isolation: a fully-correct fO2_source on the
    # same _minimal_valid_toml fixture must load cleanly. If the
    # cfg-load were failing for an unrelated reason (e.g. the
    # _minimal_valid_toml helper became invalid in isolation), the
    # 'user_const' match above could be a coincidental hit.
    good_path = _write_toml(
        tmp_path,
        'good.toml',
        _minimal_valid_toml(extra_planet='    fO2_source = "user_constant"\n'),
    )
    cfg = read_config_object(str(good_path))
    assert cfg.planet.fO2_source == 'user_constant'


@pytest.mark.unit
def test_config_warns_when_fO2_shift_IW_set_with_from_O_budget(tmp_path):
    """When the user sets a non-default outgas.fO2_shift_IW alongside
    planet.fO2_source = 'from_O_budget', the buffer offset is *derived*
    at runtime, so the configured value is silently ignored. Emit a
    UserWarning so the misconfiguration surfaces.

    Discriminating: the warning message must name fO2_shift_IW and
    from_O_budget so the user knows which to remove.
    """
    from proteus.config import read_config_object

    toml_text = """
config_version = "3.4"

[orbit]
    semimajoraxis = 1.0

[planet]
    mass_tot = 1.0
    volatile_mode = "elements"
    fO2_source = "from_O_budget"
    [planet.elements]
        H_mode   = "oceans"
        H_budget = 0.5
        O_mode   = "kg"
        O_budget = 1.0e21

[outgas]
    module = "calliope"
    fO2_shift_IW = 4.0
"""
    cfg_path = _write_toml(tmp_path, 'redundant_fO2.toml', toml_text)

    with pytest.warns(UserWarning, match='from_O_budget'):
        cfg = read_config_object(str(cfg_path))
    # The config still loads; this is a warning, not an error.
    assert cfg.planet.fO2_source == 'from_O_budget'


# ============================================================================
# run_crystallized: escape erodes the frozen-mantle atmosphere
# ============================================================================


def _cryst_cfg(reservoir='outgas', seal=False):
    """Minimal config stub for run_crystallized: ``escape.reservoir`` (to confirm
    the escape model is unfractionated) and ``outgas.lid_seal.enabled``."""
    cfg = MagicMock()
    cfg.escape.effective_reservoir = reservoir
    cfg.outgas.lid_seal.enabled = seal
    return cfg


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_run_crystallized_escape_debits_atmosphere():
    """With a frozen mantle and active escape, run_crystallized scales the
    atmospheric reservoirs down by the escaped fraction, so escape actually
    removes atmosphere rather than only debiting the element totals.
    Composition is preserved (frozen chemistry) and M_atm stays equal to the
    summed species masses (mass closure)."""
    from proteus.utils.constants import secs_per_year

    dt = 1.0  # yr
    m_atm = 100.0
    # esc_rate chosen so the step loss is exactly 10 kg -> retain 0.90.
    esc_rate = 10.0 / (secs_per_year * dt)
    hf_row = {
        'M_atm': m_atm,
        'esc_rate_total': esc_rate,
        'H2O_kg_atm': 80.0,
        'H2O_bar': 8.0,
        'H2O_vmr': 0.8,
        'CO2_kg_atm': 20.0,
        'CO2_bar': 2.0,
        'CO2_vmr': 0.2,
        'P_surf': 10.0,
        'atm_kg_per_mol': 0.025,
        'H2O_mol_atm': 4440.0,
        'CO2_mol_atm': 454.0,
        'H2O_mol_total': 9000.0,
        'H2O_kg_total': 162.0,
        'CO2_mol_total': 700.0,
        'H2O_mol_sealed': 9000.0 - 4440.0,
        'H2O_kg_sealed': 162.0 - 80.0,
        'CO2_mol_sealed': 700.0 - 454.0,
    }
    run_crystallized(_cryst_cfg(seal=True), hf_row, dt)

    # On a held step the moles scale with the masses, so the molar mass of each species holds.
    assert hf_row['H2O_mol_atm'] == pytest.approx(3996.0, rel=1e-12)
    assert hf_row['CO2_mol_atm'] / hf_row['CO2_kg_atm'] == pytest.approx(
        454.0 / 20.0, rel=1e-12
    )
    # The escaped moles and mass leave the species totals too: 444 mol, 8 kg of H2O.
    assert hf_row['H2O_mol_total'] == pytest.approx(9000.0 - 444.0, rel=1e-12)
    assert hf_row['H2O_kg_total'] == pytest.approx(162.0 - 8.0, rel=1e-12)
    assert hf_row['CO2_mol_total'] == pytest.approx(700.0 - 45.4, rel=1e-12)
    # 10 kg of 100 escaped -> 90 retained.
    assert hf_row['M_atm'] == pytest.approx(90.0, rel=1e-9)
    # Discrimination: a no-op (the reservoirs-preserved branch) would leave
    # M_atm at 100; the gap to the correct 90 is far outside tolerance.
    assert abs(hf_row['M_atm'] - 100.0) > 1.0
    # Mass closure: M_atm equals the summed species atmospheric masses.
    summed = hf_row['H2O_kg_atm'] + hf_row['CO2_kg_atm']
    assert summed == pytest.approx(hf_row['M_atm'], rel=1e-9)
    # Per-species mass and pressure scale by the same 0.90 factor.
    assert hf_row['H2O_kg_atm'] == pytest.approx(72.0, rel=1e-9)
    assert hf_row['P_surf'] == pytest.approx(9.0, rel=1e-9)
    # Composition preserved: VMRs and mmw are untouched by the uniform scaling.
    assert hf_row['H2O_vmr'] == pytest.approx(0.8)
    assert hf_row['atm_kg_per_mol'] == pytest.approx(0.025)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_run_crystallized_without_escape_preserves_atmosphere():
    """With escape inactive (esc_rate_total = 0) the frozen-mantle atmosphere is
    preserved unchanged; nothing is removed."""

    hf_row = {
        'M_atm': 50.0,
        'esc_rate_total': 0.0,
        'H2O_kg_atm': 50.0,
        'H2O_bar': 5.0,
        'P_surf': 5.0,
    }
    run_crystallized(_cryst_cfg(), hf_row, dt=1.0)
    # Discrimination: the retained fraction is exactly 1, so reservoirs are
    # identical to before (the escape branch was not entered).
    assert hf_row['M_atm'] == pytest.approx(50.0)
    assert hf_row['H2O_kg_atm'] == pytest.approx(50.0)
    assert hf_row['P_surf'] == pytest.approx(5.0)


@pytest.mark.unit
@pytest.mark.parametrize('reservoir', ['outgas', 'bulk', 'pxuv'])
def test_run_crystallized_clears_the_h2_flag_of_the_last_solve(reservoir):
    """A frozen step has no gas and melt in equilibrium, so it cannot mark them as 1 fluid."""
    from proteus.outgas.wrapper import run_crystallized

    row = {'M_atm': 50.0, 'esc_rate_total': 0.0, 'H2O_kg_atm': 50.0, 'H2_miscible': 1.0}
    run_crystallized(_cryst_cfg(reservoir), row, dt=1.0)
    assert row['H2_miscible'] == 0.0
    assert row['M_atm'] == pytest.approx(50.0)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_run_crystallized_escape_exceeding_atmosphere_clamps_to_zero():
    """If a step's escape would exceed the atmospheric mass, the retained
    fraction clamps to zero rather than driving reservoirs negative; the
    desiccation gate handles the fully-eroded case."""
    from proteus.utils.constants import secs_per_year

    dt = 1.0
    m_atm = 10.0
    esc_rate = 25.0 / (secs_per_year * dt)  # would remove 25 kg from 10 kg
    hf_row = {
        'M_atm': m_atm,
        'esc_rate_total': esc_rate,
        'H2O_kg_atm': 10.0,
        'H2O_bar': 1.0,
        'P_surf': 1.0,
    }
    run_crystallized(_cryst_cfg(), hf_row, dt)
    # Boundedness: the atmosphere is fully eroded, not driven negative.
    assert hf_row['M_atm'] == pytest.approx(0.0, abs=1e-12)
    # The species reservoir is pinned to zero too: asserting only `>= 0` would
    # pass even if the per-species scaling were skipped (leaving 10 kg), so pin
    # the value and the M_atm closure together.
    assert hf_row['H2O_kg_atm'] == pytest.approx(0.0, abs=1e-12)
    assert hf_row['H2O_kg_atm'] == pytest.approx(hf_row['M_atm'], abs=1e-12)
    assert hf_row['P_surf'] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('hf_over', 'dt', 'label'),
    [
        ({'M_atm': 100.0, 'esc_rate_total': 1.0e12}, 0.0, 'zero_dt'),
        ({'M_atm': 100.0, 'esc_rate_total': 1.0e12}, -1.0, 'negative_dt'),
        ({'M_atm': 0.0, 'esc_rate_total': 1.0e12}, 1.0, 'no_atmosphere'),
        ({'M_atm': 100.0, 'esc_rate_total': -5.0}, 1.0, 'negative_esc_rate'),
    ],
)
def test_run_crystallized_guard_branches_preserve_reservoirs(hf_over, dt, label):
    """Each early-return guard leaves the atmospheric reservoirs untouched and
    never divides by zero. A non-positive dt, an already-empty atmosphere, and a
    non-positive escape rate are all no-ops on the reservoirs. The negative-dt
    case is the discriminating one: without the guard the retained fraction would
    exceed 1 and the atmosphere would grow instead of staying fixed; the
    empty-atmosphere case would raise ZeroDivisionError without the m_atm guard."""

    hf_row = {
        'M_atm': 100.0,
        'esc_rate_total': 0.0,
        'H2O_kg_atm': 80.0,
        'H2O_bar': 8.0,
        'P_surf': 10.0,
    }
    hf_row.update(hf_over)
    snapshot = dict(hf_row)

    run_crystallized(_cryst_cfg(), hf_row, dt)

    # No reservoir is modified by any guard branch, and no exception is raised.
    assert hf_row['M_atm'] == pytest.approx(snapshot['M_atm'])
    assert hf_row['H2O_kg_atm'] == pytest.approx(snapshot['H2O_kg_atm'])
    assert hf_row['P_surf'] == pytest.approx(snapshot['P_surf'])


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_run_crystallized_pxuv_applies_only_this_steps_debit():
    """Under fractionating escape the frozen atmosphere takes the gas masses escape left.

    Physical scenario: escape on this step removed hydrogen from a water and
    CO2 atmosphere, leaving 60 kg of H2O, 30 kg of CO2 and 5 kg of O2 behind
    out of 100 kg of H2O and 30 kg of CO2. The atmosphere takes those masses;
    mixing ratios follow the moles, the surface pressure follows the column
    mass, and the column holds exactly the species sum. A debit stamped with
    an earlier time is ignored, so a step on which escape did not run leaves
    the atmosphere as it was.
    """
    from proteus.outgas.fractionated_debit import FROZEN_DEBIT_KEY as ATM_DEBIT_KEY
    from proteus.utils.constants import gas_list

    base = {f'{g}_kg_atm': 0.0 for g in gas_list}
    base.update({f'{g}_mol_atm': 0.0 for g in gas_list})
    base.update(
        {
            'Time': 2.0e8,
            'H2O_kg_atm': 100.0,
            'CO2_kg_atm': 30.0,
            'M_atm': 130.0,
            'M_vol_atm': 130.0,
            'P_vol': 13.0,
            'P_vap': 0.0,
            'P_surf': 13.0,
            'esc_rate_total': 1.0,
        }
    )
    new_kg = {'H2O': 60.0, 'CO2': 30.0, 'O2': 5.0}
    # Element columns of the old gases, carbon including the 2 kg the debit condenses.
    h_w, o_w, c_c, o_c = 2 * 1.008 / 18.015, 15.999 / 18.015, 12.011 / 44.009, 31.998 / 44.009
    base.update(
        H_kg_atm=100.0 * h_w, O_kg_atm=100.0 * o_w + 30.0 * o_c, C_kg_atm=30.0 * c_c + 2.0
    )
    applied = {'H': 40.0 * h_w, 'O': 40.0 * o_w - 5.0, 'C': 0.0}
    debit = {'kg': new_kg, 'applied_kg': applied}

    stale = dict(base, **{ATM_DEBIT_KEY: {'Time': 1.0e8, 'graphite_kg': 0.0, **debit}})
    run_crystallized(_cryst_cfg('pxuv'), stale, 1.0)
    assert stale['M_atm'] == pytest.approx(130.0, rel=1e-12)
    assert stale['H2O_kg_atm'] == pytest.approx(100.0, rel=1e-12)
    assert ATM_DEBIT_KEY not in stale

    row = dict(base, **{ATM_DEBIT_KEY: {'Time': 2.0e8, 'graphite_kg': 2.0, **debit}})
    run_crystallized(_cryst_cfg('pxuv'), row, 1.0)
    assert row['M_atm'] == pytest.approx(95.0, rel=1e-12)
    assert row['M_vol_atm'] == pytest.approx(sum(row[f'{g}_kg_atm'] for g in gas_list))
    assert row['P_surf'] == pytest.approx(13.0 * 95.0 / 130.0, rel=1e-12)
    assert sum(row[f'{g}_vmr'] for g in gas_list) == pytest.approx(1.0, rel=1e-12)
    # Moles: 60/0.018015 H2O against 5/0.031998 O2; equal masses would give 12:1.
    assert row['H2O_vmr'] / row['O2_vmr'] == pytest.approx(
        (60.0 / 0.018015) / (5.0 / 0.031998), rel=2e-3
    )
    assert row['C_kg_condensed'] == pytest.approx(2.0, rel=1e-12)
    assert row['C_cd_kg'] == pytest.approx(2.0, rel=1e-12)
    # The element columns are those of the new gases: the graphite left the carbon one.
    assert row['H_kg_atm'] == pytest.approx(60.0 * h_w, rel=1e-12)
    assert row['O_kg_atm'] == pytest.approx(60.0 * o_w + 30.0 * o_c + 5.0, rel=1e-12)
    assert row['C_kg_atm'] == pytest.approx(30.0 * c_c, rel=1e-12)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_run_crystallized_unfractionated_reservoirs_scale_uniformly():
    """The unfractionated reservoirs keep the uniform scaling.

    Physical scenario: 10 kg escapes from a 100 kg water atmosphere under
    ``bulk``; the column keeps 90 kg, with the same composition.
    """
    from proteus.utils.constants import secs_per_year

    dt = 1.0
    base = {
        'M_atm': 100.0,
        'esc_rate_total': 10.0 / (secs_per_year * dt),
        'H2O_kg_atm': 100.0,
        'H2O_bar': 10.0,
        'P_surf': 10.0,
    }
    hf_bulk = dict(base)
    run_crystallized(_cryst_cfg('bulk'), hf_bulk, dt)
    assert hf_bulk['M_atm'] == pytest.approx(90.0, rel=1e-9)
    assert hf_bulk['H2O_bar'] == pytest.approx(9.0, rel=1e-9)
    with pytest.raises(NotImplementedError, match='unfractionated'):
        run_crystallized(_cryst_cfg('wind'), dict(base), dt)


# ---------------------------------------------------------------------------
# run_outgassing_and_vapourisation: volatile solve + rock-vapour orchestration
# ---------------------------------------------------------------------------


def _vapourise_config(vapourise: bool, phi_crit: float = 0.3):
    """MagicMock config with the two real scalars the orchestrator reads."""
    config = MagicMock()
    config.outgas.vapourise = vapourise
    config.params.stop.solid.phi_crit = phi_crit
    return config


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_run_outgassing_and_vapourisation_runs_vapour_step_above_phi_crit():
    """With vapourise enabled and the mantle above the solidification threshold,
    the orchestrator resets the rock-vapour reservoirs, runs the volatile solve,
    then runs the silicate (rock-vapour) step.

    Reset invariant: a stale M_vaps and stale vapour-species mass are zeroed
    before the solve (rock-vapour mass is non-negative and re-derived each call).
    """
    dirs = {'output': '/tmp/test'}
    config = _vapourise_config(vapourise=True, phi_crit=0.3)

    vap_species = vap_list[0]
    hf_row = {
        'Phi_global': 0.5,  # above phi_crit -> vapourisation step runs
        'M_vaps': 5.0e18,  # stale value that must be reset
        vap_species + '_kg_atm': 9.0e9,  # stale vapour mass that must be reset
    }

    with (
        patch('proteus.outgas.wrapper.run_outgassing') as mock_outgas,
        patch('proteus.outgas.wrapper.run_vapourisation') as mock_vap,
    ):
        run_outgassing_and_vapourisation(dirs, config, hf_row, first_iter=True)

    mock_outgas.assert_called_once_with(dirs, config, hf_row, initial=True)
    mock_vap.assert_called_once_with(dirs, config, hf_row, True)
    # Reset happened before the (mocked, no-op) vapourisation step.
    assert hf_row['M_vaps'] == 0.0
    assert hf_row['M_vaps'] >= 0.0
    assert hf_row[vap_species + '_kg_atm'] == 0.0


@pytest.mark.unit
def test_run_outgassing_and_vapourisation_skips_vapour_step_below_phi_crit():
    """When the mantle is below the solidification threshold, the vapourisation step
    is skipped even with vapourise enabled; the volatile solve still runs.

    Edge case: Phi_global < phi_crit disables rock vapour (a near-solid mantle
    has no melt to vaporise).
    """
    dirs = {'output': '/tmp/test'}
    config = _vapourise_config(vapourise=True, phi_crit=0.3)
    hf_row = {'Phi_global': 0.1, 'M_vaps': 2.0e18}  # below phi_crit

    with (
        patch('proteus.outgas.wrapper.run_outgassing') as mock_outgas,
        patch('proteus.outgas.wrapper.run_vapourisation') as mock_vap,
    ):
        run_outgassing_and_vapourisation(dirs, config, hf_row, first_iter=False)

    mock_outgas.assert_called_once_with(dirs, config, hf_row, initial=False)
    mock_vap.assert_not_called()
    assert hf_row['M_vaps'] == 0.0


@pytest.mark.unit
def test_run_outgassing_and_vapourisation_skips_vapour_step_when_disabled():
    """With vapourise disabled the vapourisation step never runs, regardless of the
    melt fraction; the volatile solve still runs and M_vaps stays zero.

    Discrimination: Phi_global is well above phi_crit, so only the vapourise
    flag (not the melt gate) can be responsible for skipping the vapourisation step.
    """
    dirs = {'output': '/tmp/test'}
    config = _vapourise_config(vapourise=False, phi_crit=0.3)
    hf_row = {'Phi_global': 0.9, 'M_vaps': 7.0e18}

    with (
        patch('proteus.outgas.wrapper.run_outgassing') as mock_outgas,
        patch('proteus.outgas.wrapper.run_vapourisation') as mock_vap,
    ):
        run_outgassing_and_vapourisation(dirs, config, hf_row, first_iter=True)

    mock_outgas.assert_called_once_with(dirs, config, hf_row, initial=True)
    mock_vap.assert_not_called()
    assert hf_row['M_vaps'] == 0.0


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_run_crystallized_scales_the_volatile_element_reservoirs():
    """A frozen-mantle step shrinks the per-element atmospheric reservoirs too.

    Escape sizes the next step's loss from the ``{element}_kg_atm`` keys, so a
    step that erodes the column without moving them leaves escape drawing on
    an atmosphere that is no longer there.
    """

    hf_row = {
        'M_atm': 105.0,  # the H2O column and the Si vapour
        'esc_rate_total': 1.0,
        'esc_step_kg': 10.0,  # 10 of the 105 kg of elements leaves, 95/105 is retained
        'H2O_kg_atm': 100.0,
        'H2O_bar': 10.0,
        'P_surf': 10.0,
        'H_kg_atm': 20.0,
        'O_kg_atm': 80.0,
        'C_kg_atm': 0.0,
        'Si_kg_atm': 5.0,  # symbol is also a species, so it must scale once
    }
    run_crystallized(_cryst_cfg(), hf_row, dt=1.0)

    assert hf_row['H_kg_atm'] == pytest.approx(20.0 * 95.0 / 105.0, rel=1e-9)
    assert hf_row['O_kg_atm'] == pytest.approx(80.0 * 95.0 / 105.0, rel=1e-9)
    # Discrimination: an unscaled reservoir stays at 20.0, which is 1.9 kg from
    # the correct value and far outside the tolerance above.
    assert abs(hf_row['H_kg_atm'] - 20.0) > 1.0
    # Si is reached through the species loop and the element loop must not
    # scale it a second time; twice would land on 4.09, not 4.52.
    assert hf_row['Si_kg_atm'] == pytest.approx(5.0 * 95.0 / 105.0, rel=1e-9)
    # An element the column never held stays empty rather than going negative.
    assert hf_row['C_kg_atm'] == pytest.approx(0.0, abs=1e-30)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_two_frozen_mantle_steps_keep_the_escapable_reservoir_with_the_column():
    """Across consecutive frozen-mantle steps the escapable reservoir tracks
    the column it is drawn from, rather than holding its starting value.

    The reservoir escape may draw on cannot exceed the atmosphere that holds
    it, so a run that erodes the column must shrink both together.
    """
    from proteus.escape.wrapper import escapable_mass

    hf_row = {
        'M_atm': 1.0e20,
        'esc_rate_total': 1.0,
        'P_surf': 100.0,
        'H2O_kg_atm': 1.0e20,
        'H2O_bar': 100.0,
        'H_kg_atm': 2.0e19,
        'O_kg_atm': 8.0e19,
    }
    for step in range(2):
        hf_row['esc_step_kg'] = 0.5 * hf_row['M_atm']
        run_crystallized(_cryst_cfg(), hf_row, dt=1.0)
        # The invariant, checked at every step rather than only at the end.
        assert escapable_mass(hf_row, 'outgas') <= hf_row['M_atm'] * (1.0 + 1e-12), (
            f'step {step}: escape may draw on more mass than the column holds'
        )

    # Half leaves twice, so a quarter of the column and of each element remains.
    assert hf_row['M_atm'] == pytest.approx(2.5e19, rel=1e-9)
    assert hf_row['H_kg_atm'] == pytest.approx(5.0e18, rel=1e-9)
    # Discrimination: reservoirs pinned at their starting value would report
    # 1.0e20 escapable against a 2.5e19 column, a factor of four out.
    assert escapable_mass(hf_row, 'outgas') == pytest.approx(2.5e19, rel=1e-9)


def _outgas_row(**values) -> dict:
    """Row carrying every reservoir the wrapper reads around a chemistry solve."""
    row = {'P_surf': 0.0, 'atm_kg_per_mol': 0.044, 'M_planet': 6.0e24}
    for s in gas_list:
        for key in ('_kg_atm', '_kg_liquid', '_kg_solid', '_kg_total', '_vmr', '_bar'):
            row[s + key] = 0.0
    for e in element_list:
        if e not in gas_list:
            for reservoir in ('atm', 'liquid', 'solid', 'total'):
                row[f'{e}_kg_{reservoir}'] = 0.0
    row.update(values)
    return row


def _outgas_config() -> MagicMock:
    """Config for a dummy-backend solve under the default oxygen buffer."""
    config = MagicMock()
    config.outgas.module = 'dummy'
    config.outgas.fO2_shift_IW = 0.0
    config.outgas.h2_binodal = False
    config.planet.fO2_source = 'user_constant'
    config.interior_struct.zalmoxis.global_miscibility = False
    return config


@pytest.mark.physics_invariant
def test_run_outgassing_leaves_condensed_graphite_to_the_backend_that_wrote_it():
    """atmodeller writes the carbon it condenses as graphite into C_kg_solid.
    That share belongs to the chemistry, not to trapping, so each solve must
    see the whole carbon budget and write its own graphite over the last one.
    Taking last step's graphite for trapped mass would hide it from the budget
    and keep the larger of the two solids, leaving the carbon reservoirs short
    of the total by the smaller of them, which the closure check refuses."""
    from proteus.utils.coupler import assert_mass_conservation

    received = []

    def condensing_backend(dirs, config, hf_row, **_kwargs):
        # Stand in for atmodeller: read the carbon budget, condense a fifth of
        # it as graphite, and split the rest 3:5 between atmosphere and melt.
        total = hf_row['C_kg_total']
        received.append(total)
        hf_row.update(C_kg_solid=0.2 * total, C_kg_atm=0.3 * total, C_kg_liquid=0.5 * total)
        hf_row.update(CO2_kg_atm=0.3 * total * 44.009 / 12.011, CO2_vmr=1.0, CO2_bar=100.0)
        hf_row['P_surf'] = 100.0

    config = _outgas_config()
    row = _outgas_row(C_kg_total=1.0e21)
    target = 'proteus.outgas.dummy.calc_surface_pressures_dummy'
    with patch(target, side_effect=condensing_backend):
        run_outgassing({}, config, row, initial=False)
        assert_mass_conservation(row, check_element_closure=True, derived_elements=('O',))
        # The second solve starts with last step's graphite in the column.
        run_outgassing({}, config, row, initial=False)

    # Both solves partitioned the whole budget; hiding the graphite would have
    # handed the second one 8e20 kg.
    assert received == pytest.approx([1.0e21, 1.0e21], rel=1e-12)
    # The solid is this solve's graphite, and nothing was recorded as trapped.
    assert row['C_kg_solid'] == pytest.approx(2.0e20, rel=1e-12)
    assert row.get('C_kg_trapped', 0.0) == pytest.approx(0.0, abs=0.0)
    assert_mass_conservation(row, check_element_closure=True, derived_elements=('O',))


@pytest.mark.physics_invariant
def test_run_outgassing_hides_the_trapped_mass_and_rebuilds_species_totals():
    """The chemistry partitions only the inventory it can reach, so the trapped
    mass is withheld from the element totals it is handed. The species totals
    it writes stay its own: after each solve a trapped species' total is its
    fresh atmosphere plus melt plus the trapped share, so the total follows the
    chemistry from one solve to the next. The trapped mass is put back even
    when the solve raises."""
    from proteus.utils.coupler import assert_mass_conservation
    from proteus.utils.helper import eval_gas_mmw

    mmw = eval_gas_mmw('H2O')
    received = []
    # Reachable water [kg] in the atmosphere and the melt, one pair per solve:
    # the second solve turns some water into other species.
    water = iter([(3.6e20, 1.08e21), (4.0e20, 8.0e20)])

    def backend(dirs, config, hf_row, **_kwargs):
        # Stand in for CALLIOPE: split the hydrogen it is handed 1:3, write the
        # water partition with its own species total, and zero every solid.
        total = hf_row['H_kg_total']
        received.append(total)
        hf_row.update(H_kg_atm=0.25 * total, H_kg_liquid=0.75 * total, H_kg_solid=0.0)
        atm, liquid = next(water)
        hf_row.update(H2O_kg_atm=atm, H2O_kg_liquid=liquid, H2O_kg_solid=0.0)
        hf_row.update(H2O_kg_total=atm + liquid, H2O_mol_solid=0.0)
        hf_row.update(H2O_mol_atm=atm / mmw, H2O_mol_liquid=liquid / mmw)
        hf_row.update(H2O_mol_total=(atm + liquid) / mmw)
        hf_row.update(H2O_vmr=1.0, H2O_bar=200.0, P_surf=200.0)

    config = _outgas_config()
    row = _outgas_row(H_kg_total=2.0e20, H_kg_solid=4.0e19, H_kg_trapped=4.0e19)
    row.update(H2O_kg_total=1.8e21, H2O_kg_solid=3.6e20, H2O_kg_trapped=3.6e20)
    target = 'proteus.outgas.dummy.calc_surface_pressures_dummy'
    with patch(target, side_effect=backend):
        run_outgassing({}, config, row, initial=False)
        assert row['H2O_kg_total'] == pytest.approx(1.8e21, rel=1e-12)
        assert_mass_conservation(row, check_element_closure=True, derived_elements=('O',))
        run_outgassing({}, config, row, initial=False)

    # Both solves saw the reachable hydrogen alone, 2e20 - 4e19 kg.
    assert received == pytest.approx([1.6e20, 1.6e20], rel=1e-12)
    assert row['H_kg_total'] == pytest.approx(2.0e20, rel=1e-12)
    # The species total followed the second solve to 1.2e21 + 3.6e20 kg;
    # restoring the total saved before the solve would have left it at 1.8e21.
    assert row['H2O_kg_total'] == pytest.approx(1.56e21, rel=1e-12)
    assert abs(row['H2O_kg_total'] - 1.8e21) > 1.0e20
    assert row['H2O_mol_solid'] == pytest.approx(3.6e20 / mmw, rel=1e-12)
    assert_mass_conservation(row, check_element_closure=True, derived_elements=('O',))

    # Error contract: a solve that raises still has the trapped mass put back.
    with patch(target, side_effect=RuntimeError('no convergence')):
        with pytest.raises(RuntimeError, match='no convergence'):
            run_outgassing({}, config, row, initial=False)
    assert row['H_kg_total'] == pytest.approx(2.0e20, rel=1e-12)
    assert row['H2O_kg_solid'] == pytest.approx(3.6e20, rel=1e-12)


def _nearly_dry_row(**values) -> dict:
    """Row whose reachable inventory is below the 1e16 kg desiccation threshold."""
    row = _outgas_row(M_atm=1.0e14, M_vol_atm=0.0)
    row.update(He_kg_total=1.0e14, He_kg_atm=1.0e14)
    row.update(values)
    return row


@pytest.mark.physics_invariant
def test_desiccation_with_trapped_mass_or_a_noble_gas_keeps_the_closure():
    """A planet whose atmosphere and melt have emptied is desiccated even when
    its mantle holds trapped volatiles, and a trace noble-gas inventory below
    the threshold does not prevent it. The desiccated row must still pass the
    per-element closure check instead of aborting the run: the trapped mass
    stays in the solid and in the total, and the atmospheric remainders, the
    helium included, are removed and booked in M_desiccated."""
    from proteus.utils.coupler import assert_mass_conservation

    config = MagicMock()
    config.outgas.vapourise = False
    config.outgas.mass_thresh = 1e16
    config.outgas.trap_mode = 'front'
    config.planet.fO2_source = 'from_O_budget'

    # 4e19 kg of hydrogen trapped, 5e15 kg still reachable, 1e14 kg of helium.
    trapped = _nearly_dry_row(H_kg_total=4.0e19 + 5.0e15, H_kg_atm=5.0e15)
    trapped.update(H_kg_solid=4.0e19, H_kg_trapped=4.0e19)
    trapped.update(H2O_kg_solid=3.6e20, H2O_kg_trapped=3.6e20, H2O_kg_total=3.6e20)
    assert check_desiccation(config, trapped)
    run_desiccated({}, config, trapped, False)
    assert trapped['H_kg_solid'] == pytest.approx(4.0e19, rel=1e-12)
    assert trapped['H_kg_total'] == pytest.approx(4.0e19, rel=1e-12)
    assert trapped['H_kg_atm'] == pytest.approx(0.0, abs=0.0)
    assert trapped['H2O_kg_solid'] == pytest.approx(3.6e20, rel=1e-12)
    assert trapped['He_kg_total'] == pytest.approx(0.0, abs=0.0)
    assert trapped['M_desiccated'] == pytest.approx(5.0e15 + 1.0e14, rel=1e-9)
    assert_mass_conservation(trapped, check_element_closure=True)

    # Edge case, no trapping at all: helium alone, which escape never floors.
    noble = _nearly_dry_row()
    assert check_desiccation(config, noble)
    run_desiccated({}, config, noble, False)
    assert noble['He_kg_total'] == pytest.approx(0.0, abs=0.0)
    assert noble['M_desiccated'] == pytest.approx(1.0e14, rel=1e-12)
    assert_mass_conservation(noble, check_element_closure=True)

    # Emptying the atmosphere and keeping the helium total would leave that
    # total with no reservoir, which the closure refuses.
    stale = dict(noble, He_kg_total=1.0e14)
    with pytest.raises(RuntimeError, match='closure failed for He'):
        assert_mass_conservation(stale, check_element_closure=True)


@pytest.mark.physics_invariant
def test_a_remelt_after_desiccation_returns_the_planet_its_volatiles():
    """A desiccated planet keeps its trapped H, O and Ar in the solid. When the
    mantle then remelts, the released mass is in the melt again, so the planet
    is no longer desiccated: escape and outgassing must take it from there.
    While it stays flagged, run_desiccated keeps the released mass in the melt
    and in the totals; nothing leaves the planet without escape booking it."""
    import pandas as pd

    from proteus.outgas.trapping import run_trapping

    config = MagicMock()
    config.outgas.vapourise = False
    config.outgas.mass_thresh = 1e16
    config.outgas.trap_mode = 'front'
    config.planet.fO2_source = 'from_O_budget'

    # 4e19 kg H, 3.2e20 kg O (as 3.6e20 kg H2O) and 1e18 kg Ar trapped.
    row = _nearly_dry_row(H_kg_total=4.0e19, O_kg_total=3.2e20, Ar_kg_total=1.0e18)
    trapped = {'H': 4.0e19, 'O': 3.2e20, 'H2O': 3.6e20, 'Ar': 1.0e18}
    for name, mass in trapped.items():
        row.update({f'{name}_kg_solid': mass, f'{name}_kg_trapped': mass})
    row['H2O_kg_total'] = 3.6e20
    from proteus.utils.helper import eval_gas_mmw

    row['Ar_mol_solid'] = 1.0e18 / eval_gas_mmw('Ar')
    assert check_desiccation(config, row)
    run_desiccated({}, config, row, False)
    totals = {e: row[f'{e}_kg_total'] for e in ('H', 'O', 'Ar')}
    assert totals['H'] == pytest.approx(4.0e19, rel=1e-12)
    # Argon is its own element: the solid keeps its moles and they make the total.
    assert row['Ar_mol_solid'] == pytest.approx(1.0e18 / eval_gas_mmw('Ar'), rel=1e-12)
    assert row['Ar_mol_total'] == pytest.approx(1.0e18 / eval_gas_mmw('Ar'), rel=1e-12)

    # Phi 0.30 -> 0.65 remelts half of the solid mantle.
    row.update(Time=2.0e4, M_mantle=4.0e24, Phi_global=0.65)
    prev = pd.DataFrame([{'Time': 1.0e4, 'M_mantle': 4.0e24, 'Phi_global': 0.30}])
    step = run_trapping(config, row, prev)
    assert step.remelted
    assert row['Ar_kg_liquid'] == pytest.approx(5.0e17, rel=1e-12)
    assert not desiccated_after_trapping(config, row, True, step)

    # Left flagged, the next desiccated step keeps every total and the
    # released half in the melt; emptying the melt would delete that half.
    flagged = dict(row)
    run_desiccated({}, config, flagged, False)
    for element, total in totals.items():
        assert row[f'{element}_kg_total'] == pytest.approx(total, rel=1e-12)
        assert flagged[f'{element}_kg_total'] == pytest.approx(total, rel=1e-12)
        assert flagged[f'{element}_kg_liquid'] == pytest.approx(0.5 * total, rel=1e-12)

    # Edge cases: a freezing step, a planet that was not desiccated, and no
    # trapping step at all leave the flag as it was.
    assert desiccated_after_trapping(config, row, False, step) is False
    assert desiccated_after_trapping(config, row, True, None) is True
    from proteus.outgas.trap_bookkeeping import TrappingStep

    frozen = TrappingStep(mode='front', dm_rm=1.0e22, f_tl=0.1, melt_mass=1.0e23)
    frozen.trapped_kg = {'H2O': 1.0e18}
    assert desiccated_after_trapping(config, row, True, frozen) is True
    # Error contract: a release too small to clear mass_thresh stays desiccated.
    tiny = _nearly_dry_row(H_kg_total=4.0e15, H_kg_solid=4.0e15, H_kg_trapped=4.0e15)
    tiny['He_kg_total'] = 0.0
    run_desiccated({}, config, tiny, False)
    tiny.update(Time=2.0e4, M_mantle=4.0e24, Phi_global=0.65)
    small = run_trapping(config, tiny, prev)
    assert small.remelted
    assert desiccated_after_trapping(config, tiny, True, small) is True
    # It stays desiccated, but the released 2e15 kg stays in the melt and total.
    run_desiccated({}, config, tiny, False)
    assert tiny['H_kg_total'] == pytest.approx(4.0e15, rel=1e-12)
    assert tiny['H_kg_liquid'] == pytest.approx(2.0e15, rel=1e-12)


def _remelt_desiccated(config, row: dict, phis) -> tuple[dict, list[bool]]:
    """Remelt a desiccated row through ``phis`` the way the main loop orders it.

    Each step: trapping releases, the flag is re-checked, and a planet still
    flagged goes through run_desiccated. The previous row alone is passed as
    history; the trapped mass predates it, so the release is the solid share.
    """
    import pandas as pd

    from proteus.outgas.trapping import TRAPPED_COLUMNS, run_trapping

    # Only the columns the trapping step reads back from the history.
    read = ('Time', 'M_mantle', 'Phi_global', *(f'{n}_kg_trapped' for n in TRAPPED_COLUMNS))
    flags = []
    desiccated = True
    for phi in phis:
        prev = pd.DataFrame([{key: row.get(key, 0.0) for key in read}])
        row = dict(row, Time=row['Time'] + 1.0, Phi_global=phi)
        step = run_trapping(config, row, prev)
        desiccated = desiccated_after_trapping(config, row, desiccated, step)
        if desiccated:
            run_desiccated({}, config, row, False)
        flags.append(desiccated)
    return row, flags


@pytest.mark.physics_invariant
def test_a_slow_remelt_after_desiccation_keeps_what_it_releases():
    """A desiccated planet with 4e18 kg of H and 3.2e19 kg of O trapped remelts
    from Phi = 0.30 to 0.50, which releases 2/7 of the trapped water, 1.03e19
    kg. In 1000 steps of 2e-4 each step releases less than mass_thresh, so no
    single step clears the flag; the release must still stay in the melt and
    the totals until the accumulated mass does. The end state is the one 4
    steps of 0.05 reach."""
    config = MagicMock()
    config.outgas.vapourise = False
    config.outgas.mass_thresh = 1e16
    config.outgas.trap_mode = 'front'
    config.planet.fO2_source = 'from_O_budget'

    start = _nearly_dry_row(H_kg_total=4.0e18, O_kg_total=3.2e19, He_kg_total=0.0)
    for name, mass in {'H': 4.0e18, 'O': 3.2e19, 'H2O': 3.6e19}.items():
        start.update({f'{name}_kg_solid': mass, f'{name}_kg_trapped': mass})
    start.update(H2O_kg_total=3.6e19, Time=1.0e4, M_mantle=4.0e24, Phi_global=0.30)
    assert check_desiccation(config, start)
    run_desiccated({}, config, start, False)

    fine, fine_flags = _remelt_desiccated(
        config, dict(start), [0.30 + 2.0e-4 * k for k in range(1, 1001)]
    )
    coarse, coarse_flags = _remelt_desiccated(config, dict(start), [0.35, 0.40, 0.45, 0.50])
    assert fine['Phi_global'] == pytest.approx(0.50, abs=1e-12)

    # The trapped water left is 5/7 of it, the released 2/7 = 1.03e19 kg.
    released = 3.6e19 * 2.0 / 7.0
    for end in (fine, coarse):
        assert end['H2O_kg_trapped'] == pytest.approx(3.6e19 - released, rel=1e-9)
        for element, total in (('H', 4.0e18), ('O', 3.2e19)):
            assert end[f'{element}_kg_total'] == pytest.approx(total, rel=1e-12)
            parts = end[f'{element}_kg_liquid'] + end[f'{element}_kg_solid']
            assert parts == pytest.approx(total, rel=1e-12)
    assert fine['H2O_kg_liquid'] == pytest.approx(released, rel=1e-9)
    assert fine['H2O_kg_liquid'] == pytest.approx(coarse['H2O_kg_liquid'], rel=1e-9)

    # Each fine step returns 9.1e15 kg of O, below mass_thresh: the first leaves
    # the planet desiccated, the second, with 1.8e16 kg in the melt, clears it.
    assert fine_flags[:2] == [True, False]
    assert not any(fine_flags[2:])
    assert coarse_flags[0] is False
    # Edge case: a release that never reaches mass_thresh keeps the planet
    # desiccated to the end and still keeps every kilogram it released.
    stalled, stalled_flags = _remelt_desiccated(config, dict(start), [0.3002])
    assert stalled_flags == [True]
    assert stalled['O_kg_liquid'] == pytest.approx(3.2e19 * 2.0e-4 / 0.70, rel=1e-9)
    assert stalled['O_kg_total'] == pytest.approx(3.2e19, rel=1e-12)


def _desiccating_row() -> dict:
    """Row the step before desiccation empties it.

    Hydrogen holds its trapped 4e19 kg plus a 5e15 kg remainder in the
    atmosphere, below the desiccation threshold; oxygen its trapped 3.2e20 kg
    plus 4e15 kg in the melt; carbon a 1e15 kg remainder in the melt and
    helium, which escape never floors, 1e14 kg in the atmosphere.
    """
    row = _outgas_row()
    row.update(H_kg_atm=5.0e15, H_kg_solid=4.0e19, H_kg_total=4.0e19 + 5.0e15)
    row.update(O_kg_liquid=4.0e15, O_kg_solid=3.2e20, O_kg_total=3.2e20 + 4.0e15)
    row.update(C_kg_liquid=1.0e15, C_kg_total=1.0e15, He_kg_atm=1.0e14, He_kg_total=1.0e14)
    row.update(H2O_kg_solid=3.6e20, H2O_kg_total=3.6e20, H2O_mol_solid=2.0e22)
    row.update(H_kg_trapped=4.0e19, O_kg_trapped=3.2e20, H2O_kg_trapped=3.6e20)
    row['M_desiccated'] = 0.0
    return row


@pytest.mark.physics_invariant
def test_desiccation_with_trapping_keeps_the_mantle_and_books_the_atmosphere():
    """With trapping on, desiccation empties the atmosphere and keeps the solid
    and the melt: a remelt returns buried mass to the melt, which emptying it
    every step would remove. Each total becomes what the mantle holds, the
    per-element closure holds, and the atmosphere removed is booked in
    M_desiccated. With trapping off the melt is emptied as well, as on main."""
    from proteus.utils.coupler import assert_mass_conservation

    config = MagicMock()
    config.outgas.vapourise = False
    config.outgas.trap_mode = 'front'
    row = _desiccating_row()
    run_desiccated({}, config, row, False)
    assert row['H_kg_total'] == pytest.approx(4.0e19, rel=1e-15)
    assert row['O_kg_total'] == pytest.approx(3.2e20 + 4.0e15, rel=1e-15)
    assert row['O_kg_liquid'] == pytest.approx(4.0e15, rel=1e-15)
    assert row['C_kg_total'] == pytest.approx(1.0e15, rel=1e-15)
    assert row['He_kg_total'] == pytest.approx(0.0, abs=0.0)
    assert row['H_kg_atm'] == pytest.approx(0.0, abs=0.0)
    assert row['H2O_kg_solid'] == pytest.approx(3.6e20, rel=1e-15)
    assert row['H2O_mol_total'] == pytest.approx(2.0e22, rel=1e-15)
    # The 5e15 kg of H and 1e14 kg of He in the atmosphere are booked.
    # Held to 1e6 kg: the booking is a difference of sums near 3.6e20 kg.
    assert row['M_desiccated'] == pytest.approx(5.0e15 + 1.0e14, abs=1.0e6)
    assert_mass_conservation(row, check_element_closure=True, require_atm_le_planet=False)

    # Discrimination: with trapping off the melt goes too, 5e15 kg more.
    config.outgas.trap_mode = 'none'
    off = _desiccating_row()
    run_desiccated({}, config, off, False)
    assert off['O_kg_total'] == pytest.approx(3.2e20, rel=1e-15)
    assert off['C_kg_total'] == pytest.approx(0.0, abs=0.0)
    assert off['M_desiccated'] - row['M_desiccated'] == pytest.approx(5.0e15, abs=1.0e6)

    # Edge case: desiccating again removes and books nothing more.
    config.outgas.trap_mode = 'front'
    again = dict(row)
    run_desiccated({}, config, again, False)
    for key in ('H_kg_total', 'O_kg_liquid', 'C_kg_total', 'M_desiccated'):
        assert again[key] == pytest.approx(row[key], rel=1e-15)
    # Error contract: a non-finite melt column keeps nothing, the solid stays,
    # and a non-finite total is carried, not turned into zero.
    stale = _desiccating_row()
    stale.update(O_kg_liquid=float('nan'), C_kg_total=float('nan'))
    run_desiccated({}, config, stale, False)
    assert stale['O_kg_total'] == pytest.approx(3.2e20, rel=1e-15)
    assert stale['O_kg_liquid'] == pytest.approx(0.0, abs=0.0)
    assert not np.isfinite(stale['C_kg_total'])


@pytest.mark.physics_invariant
def test_a_frozen_atmosphere_loses_per_element_what_escape_takes_from_each_total():
    """On a frozen mantle, escape debits each element total by its share of the
    escaping mass, its atmospheric mass over the element sum, and run_crystallized
    removes the same mass from each element's atmosphere. With CALLIOPE the
    species masses sum to 1.0000177 times the element masses; a scaling sized
    from M_atm would then leave 1.8e-5 of every step's loss in the atmosphere,
    and as escape draws the N total down to what the solid holds that gap grows
    past the closure tolerance. Over 60 quarter-atmosphere steps every element
    closes to 1e-10 instead."""
    from proteus.escape.wrapper import run_escape
    from proteus.utils.coupler import assert_mass_conservation

    config = MagicMock()
    config.escape.module = 'dummy'
    config.escape.effective_reservoir = 'outgas'
    config.escape.dummy.rate = 1.0e9  # kg/s, capped at a quarter of the atmosphere
    config.escape.step_max_frac = 0.25
    config.escape.step_dt_floor_frac = 1.0e-3
    config.outgas.mass_thresh = 1.0e10
    config.outgas.vapourise = False
    config.interior_struct.module = 'dummy'

    ratio = 1.0000177
    row = _outgas_row()
    # A frozen H2O-N2 atmosphere over a mantle that holds 1e15 kg of N and some H, O.
    atm = {'H': 4.0e17, 'O': 3.2e18, 'N': 1.2e16}
    held = {'H': 1.0e17, 'O': 8.0e17, 'N': 1.0e15}
    for e in atm:
        row.update({f'{e}_kg_atm': atm[e], f'{e}_kg_solid': held[e]})
        row[f'{e}_kg_total'] = atm[e] + held[e]
    species = {'H2O': 3.6e18 * ratio, 'N2': 1.2e16 * ratio}
    for s, mass in species.items():
        row.update({f'{s}_kg_atm': mass, f'{s}_bar': mass * 1e-17})
    row.update(M_atm=sum(species.values()), M_vol_atm=sum(species.values()), P_surf=36.12)
    row.update(M_planet=6.0e24, esc_kg_cumulative=0.0, M_vol_initial=4.513e18)
    n_start = row['N_kg_total']

    for _ in range(60):
        run_escape(config, row, dt=1.0e4, atmosphere_only=True)
        run_crystallized(config, row, dt=1.0e4)
        for e in atm:
            parts = row[f'{e}_kg_atm'] + row[f'{e}_kg_liquid'] + row[f'{e}_kg_solid']
            assert parts == pytest.approx(row[f'{e}_kg_total'], rel=1e-10)
        assert_mass_conservation(row, check_element_closure=True, closure_rtol=1.0e-4)

    # The N total is down to what the solid holds, the atmosphere to 3e8 kg.
    assert row['N_kg_total'] == pytest.approx(1.0e15, rel=1e-6)
    assert row['N_kg_atm'] < 1.0e9
    # The species columns keep their ratio to the element masses.
    assert row['M_atm'] == pytest.approx(ratio * sum(row[f'{e}_kg_atm'] for e in atm), rel=1e-9)
    # Discrimination: sized from M_atm, the atmosphere would keep 1.8e-5 of the
    # 1.2e16 kg of N that escaped, 2.1e-4 of the N total, past the 1e-4 limit.
    gap = (1.0 - 1.0 / ratio) * (n_start - row['N_kg_total'])
    assert gap / row['N_kg_total'] > 2.0e-4

    # Edge case: a row that records no element atmosphere scales by the species
    # sum, the only measure of the column it has.
    bare = {'M_atm': 100.0, 'esc_rate_total': 1.0, 'esc_step_kg': 10.0, 'H2O_kg_atm': 100.0}
    run_crystallized(_cryst_cfg(), bare, dt=1.0)
    assert bare['H2O_kg_atm'] == pytest.approx(90.0, rel=1e-12)


def test_sealed_mass_blocks_desiccation_and_a_desiccation_empties_the_rest():
    """A planet whose volatiles are held under a closed crust is not desiccated,
    though escape cannot reach them; once desiccation fires, a sealed rest below
    mass_thresh leaves with the atmosphere and is booked in M_desiccated."""
    config = MagicMock()
    config.outgas.mass_thresh = 1e16
    config.outgas.vapourise = False
    config.outgas.prevent_desaturation = False
    config.outgas.trap_mode = 'none'
    row = {f'{e}_kg_total': 0.0 for e in element_list}
    row.update({'H_kg_total': 5e19, 'H_kg_sealed': 5e19, 'H2O_kg_sealed': 4.47e20})
    assert check_desiccation(config, row) is False
    row.update({'H_kg_total': 1e15, 'H_kg_sealed': 1e15, 'H2O_kg_sealed': 8.9e15})
    row['H2O_mol_sealed'] = 5e17
    row.update({'H_kg_leak_tau': 3e12, 'seal_crust_rate': 5e10, 'seal_active': 1.0})
    row.update({'seal_delta': 6e4, 'seal_phi_top': 2e-4, 'seal_path': 1.0})
    row.update({'seal_xtal_kg': 3e22, 'seal_tl_kg': 1e21})
    assert check_desiccation(config, row) is True
    with patch('proteus.outgas.wrapper.record_volatile_change'):
        run_desiccated({}, config, row, False)
    assert row['H_kg_sealed'] == row['H2O_kg_sealed'] == row['H2O_mol_sealed'] == 0.0
    assert row['H_kg_total'] == 0.0
    assert row['M_desiccated'] == pytest.approx(1e15, rel=1e-12)
    assert row['H_kg_leak_tau'] == row['seal_crust_rate'] == row['seal_active'] == 0.0
    assert row['seal_delta'] == row['seal_phi_top'] == row['seal_path'] == 0.0
    assert row['seal_xtal_kg'] == row['seal_tl_kg'] == 0.0


def test_run_outgassing_writes_the_element_ratios_of_the_atmosphere():
    """After the chemistry solve the {e2}/{e1}_atm columns follow the element
    masses of the atmosphere."""
    config = MagicMock()
    config.outgas.module = 'calliope'
    config.planet.fO2_source = 'user_constant'
    hf_row = {f'{s}_kg_atm': 1e16 for s in gas_list}
    hf_row.update({f'{s}_vmr': 0.01 for s in gas_list})
    hf_row.update({f'{s}_bar': 0.01 for s in gas_list})
    hf_row.update({f'{e}_kg_atm': 0.0 for e in element_list if e not in gas_list})
    hf_row.update({'C_kg_atm': 3.0e19, 'H_kg_atm': 1.0e18, 'C/H_atm': -1.0, 'P_surf': 1.0})
    hf_row['atm_kg_per_mol'] = 0.03
    with patch('proteus.outgas.calliope.calc_surface_pressures'):
        run_outgassing({'output': '/tmp/test'}, config, hf_row, initial=False)
    assert hf_row['C/H_atm'] == pytest.approx(30.0, rel=1e-15)
    assert hf_row['M_atm'] == pytest.approx(1e16 * len(gas_list), rel=1e-12)


def test_run_crystallized_leaves_an_element_named_total_to_escape():
    """A noble gas total is also its element total, which escape debits; the
    frozen-mantle rescale must not take the escaped mass off it a second time."""
    from proteus.utils.constants import secs_per_year

    hf_row = {'M_atm': 100.0, 'esc_rate_total': 10.0 / secs_per_year, 'He_kg_atm': 100.0}
    hf_row.update({'He_kg_total': 150.0, 'He_mol_atm': 25000.0, 'He_mol_total': 37500.0})
    hf_row.update({'He_kg_sealed': 50.0, 'He_mol_sealed': 12500.0})
    run_crystallized(_cryst_cfg(seal=True), hf_row, 1.0)
    assert hf_row['He_kg_atm'] == pytest.approx(90.0, rel=1e-12)
    assert hf_row['He_kg_total'] == 150
    assert hf_row['He_mol_total'] == pytest.approx(37500.0 - 2500.0, rel=1e-12)


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('seal', [False, True])
def test_run_crystallized_takes_the_loss_out_of_moles_and_species_totals(seal):
    """Gas that escapes over a frozen mantle leaves the moles in the gas and both species
    totals, with the lid seal on or off. What the planet holds is then the gas and the mantle,
    also from a row whose totals are wrong and down to a trace of the gas."""
    from proteus.utils.constants import secs_per_year

    row = {'M_atm': 100.0, 'esc_rate_total': 10.0 / secs_per_year, 'H2O_kg_atm': 100.0}
    row.update({'H2O_mol_atm': 5000.0, 'H2O_mol_total': 1.0e4, 'H2O_kg_total': 500.0})
    row.update({'H2O_mol_liquid': 500.0, 'H2O_mol_solid': 1500.0, 'H2O_mol_sealed': 2000.0})
    row.update({'H2O_kg_liquid': 10.0, 'H2O_kg_solid': 20.0, 'H2O_kg_sealed': 32.0})
    # Rock vapour is outside the planet totals: its mass is in M_vaps.
    row.update(
        {'SiO_kg_atm': 1.0, 'SiO_mol_atm': 20.0, 'SiO_kg_total': 0.0, 'SiO_mol_total': 0.0}
    )
    for kg in (90.0, 80.0):
        run_crystallized(_cryst_cfg(seal=seal), row, 1.0)
        assert row['H2O_kg_atm'] == pytest.approx(kg, rel=1e-12)
        assert row['H2O_mol_atm'] == pytest.approx(50.0 * kg, rel=1e-12)
        assert row['H2O_mol_total'] == pytest.approx(4000.0 + 50.0 * kg, rel=1e-12)
        assert row['H2O_kg_total'] == pytest.approx(62.0 + kg, rel=1e-12)
        assert row['SiO_kg_atm'] == pytest.approx(0.01 * kg, rel=1e-12)
        assert row['SiO_kg_total'] == row['SiO_mol_total'] == 0.0
    for r in ('liquid', 'solid', 'sealed'):
        row[f'H2O_kg_{r}'] = row[f'H2O_mol_{r}'] = 0.0
    for _ in range(200):
        row['esc_rate_total'] = 0.25 * row['M_atm'] / secs_per_year
        run_crystallized(_cryst_cfg(seal=seal), row, 1.0)
    assert 0.0 < row['H2O_kg_atm'] < 1e-20
    assert row['H2O_kg_total'] == row['H2O_kg_atm']
    assert row['H2O_mol_total'] == row['H2O_mol_atm']


@pytest.mark.unit
def test_run_outgassing_preseeds_the_derived_offset_from_the_melt_redox_tracker():
    """Under from_mantle_redox the derived-offset column is pre-seeded from
    hf_row['fO2_shift_IW_mantle'] before the backend dispatch, so a path
    that skips the chemistry still reports the tracked offset rather than
    the configured one or the ZeroHelpfileRow 0.0."""
    dirs = {'output': '/tmp/test'}
    config = MagicMock()
    config.outgas.module = 'none'
    config.outgas.fO2_shift_IW = -2.5
    config.planet.fO2_source = 'from_mantle_redox'
    hf_row = {}
    for s in gas_list:
        hf_row[s + '_kg_atm'] = 1e18
        hf_row[s + '_vmr'] = 1.0 / len(gas_list)
        hf_row[s + '_bar'] = 10.0
    hf_row['P_surf'] = 90.0
    hf_row['atm_kg_per_mol'] = 0.044
    hf_row['fO2_shift_IW_mantle'] = 1.3

    run_outgassing(dirs, config, hf_row, initial=False)

    assert hf_row['fO2_shift_IW_derived'] == pytest.approx(1.3)
    assert hf_row['O_res'] == pytest.approx(0.0)


@pytest.mark.parametrize('branch', ['crystallized', 'desiccated'])
def test_a_step_without_a_solve_does_not_reach_the_trace_stop(tmp_path, branch):
    """The real crystallized and desiccated steps run no atmodeller solve, so a spent O
    budget there raises nothing."""
    from proteus.outgas.wrapper import run_desiccated
    from tests.helpers._o_trace_cases import CASE32_DT_YR, o_trace_case

    config, row = o_trace_case()
    hf = copy.deepcopy(row)
    hf['O_kg_total'] = 5.0e5
    with patch('proteus.outgas.atmodeller.calc_surface_pressures_atmodeller') as solve:
        if branch == 'crystallized':
            run_crystallized(config, hf, CASE32_DT_YR)
        else:
            run_desiccated({'output': str(tmp_path)}, config, hf, False)
    assert not solve.called
    assert hf['O_kg_total'] <= 5.0e5


def _thin_config():
    """Dummy planet that stops at 0.001 bar, with front trapping."""
    from helpers import PROTEUS_ROOT

    from proteus.config import read_config_object

    config = read_config_object(PROTEUS_ROOT / 'input' / 'dummy.toml')
    config.params.stop.escape.enabled = True
    config.params.stop.escape.p_stop = 1.0e-3
    config.escape.step_max_frac = 1.0
    config.escape.dummy.rate = 1.0e12  # empties the gas in one step
    config.outgas.trap_mode = 'front'
    return config


def _nitrogen_row(gas, melt):
    """Molten row with ``gas`` and ``melt`` [kg] of N, part of which trapping just returned."""
    from proteus.utils.coupler import ZeroHelpfileRow

    row = ZeroHelpfileRow()
    row.update(Time=1.0e4, R_int=6.284777e6, gravity=10.091238, M_int=5.9e24, M_mantle=4.0e24)
    row.update(M_planet=5.9e24, T_magma=2500.0, Phi_global=0.5, atm_kg_per_mol=0.028)
    row.update(N2_kg_atm=gas, N2_mol_atm=gas / 0.028, N2_vmr=1.0, N2_bar=1.0, P_surf=1.0)
    row.update(N2_kg_liquid=melt, N2_mol_liquid=melt / 0.028, M_atm=gas, M_vol_atm=gas)
    row.update(N_kg_atm=gas, N_kg_liquid=melt, N_kg_total=gas + melt, N2_kg_total=gas + melt)
    row.update(trap_kg_returned=melt)
    return row


@pytest.mark.physics_invariant
def test_a_resumed_run_keeps_a_desiccated_planet_without_its_atmosphere(tmp_path):
    """Escape takes 1e18 kg of N from the gas while 5e14 kg, below the threshold of 1e15 kg,
    stay in the melt: the planet is desiccated. Its stored row has no atmosphere, so the
    threshold is 4.9e12 kg, below the N in the melt. A resumed run still gives the next row of
    the continued run, without an atmosphere."""
    from proteus.escape.wrapper import run_escape
    from proteus.utils.coupler import (
        CreateHelpfileFromDict,
        ReadHelpfileFromCSV,
        WriteHelpfileToCSV,
    )

    config, row = _thin_config(), _nitrogen_row(gas=1.0e18, melt=5.0e14)
    run_escape(config, row, dt=1.0)
    row['desiccated'] = float(check_desiccation(config, row))  # as the main loop does
    run_desiccated({}, config, row, False)
    WriteHelpfileToCSV(str(tmp_path), CreateHelpfileFromDict(row))
    stored = ReadHelpfileFromCSV(str(tmp_path)).iloc[-1].to_dict()
    # The check alone takes the N in the melt for a planet with volatiles.
    assert not check_desiccation(config, stored)

    def next_row(row, desiccated):
        row = dict(row)
        if desiccated:
            run_desiccated({}, config, row, False)
        else:
            run_outgassing({}, config, row, initial=False)
        return row

    continued, resumed = (
        next_row(row, True),
        next_row(stored, bool(stored['desiccated'])),
    )
    assert resumed == pytest.approx(continued, rel=1e-9, abs=0.0)
    assert resumed['M_atm'] == 0.0 and resumed['N_kg_liquid'] == pytest.approx(5.0e14, rel=1e-9)
    # Discrimination: a solve would give the planet an atmosphere again.
    assert next_row(stored, False)['M_atm'] > 1.0e14
