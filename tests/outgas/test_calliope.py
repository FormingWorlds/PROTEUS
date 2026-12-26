"""Unit tests for ``proteus.outgas.calliope``.

Exercises the CALLIOPE wrapper helper functions with mocked CALLIOPE
solves: ``_resolve_element`` (element mode-to-mass conversion),
``construct_guess`` (initial-guess construction for the solver),
``flag_included_volatiles`` (volatile inclusion logic) and
``calc_surface_pressures`` (the target and the seeded solve). One test
calls CALLIOPE's real ``get_initial_pressures``.

Invariants tested:
  - _resolve_element: correct unit conversion for 'X/H', 'ppmw', 'kg' modes
  - _resolve_element: unknown mode raises ValueError
  - construct_guess: returns None at Time < 1 (IC phase)
  - construct_guess: zeros guess for depleted elements
  - flag_included_volatiles: O2 is always included; element budgets decide, not the last pressures
  - calc_surface_pressures: the result does not depend on the caller's RNG state
  - calc_surface_pressures: the caller's RNG stream is restored, also when CALLIOPE raises
  - calc_surface_pressures: the from_O_budget path gets the seed and leaves the global RNG alone

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# calliope is an optional dependency; skip if not installed
pytest.importorskip('calliope')

from proteus.outgas.calliope import (
    RANDOM_SEED,
    _resolve_element,
    absent_elements,
    calc_surface_pressures,
    calc_target_masses,
    construct_guess,
    construct_options,
    flag_included_volatiles,
    warn_h2_miscible,
)
from proteus.outgas.common import RETURN_FACTOR
from proteus.outgas.wrapper import run_outgassing
from proteus.utils.constants import (
    element_list,
    noble_gases,
    noble_solar_mass_ratio,
    vol_list,
)
from proteus.utils.coupler import ZeroHelpfileRow
from tests.outgas._calliope_helpers import (  # noqa: F401
    _HF_ROW,
    _cold_start_config,
    _element_mode_config,
    _restore_global_rng,
    _surface_pressure_hf_row,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


# -----------------------------------------------------------------------
# _resolve_element
# -----------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_resolve_element_ratio_mode():
    """In 'C/H' mode, element mass = budget * H_kg.

    For C with budget=0.5 and H_kg=1e20, result is 5e19 kg.
    Discrimination: 'ppmw' mode with the same budget would give
    0.5e-6 * M_reservoir, orders of magnitude different.
    """
    result = _resolve_element(mode='C/H', budget=0.5, H_kg=1e20, M_reservoir=4e24, name='C')
    assert result == pytest.approx(5e19, rel=1e-12)
    # Scale guard: ratio mode gives ~5e19, ppmw would give ~2e18
    assert result > 1e19
    assert result < 1e20


@pytest.mark.physics_invariant
def test_resolve_element_ppmw_mode():
    """In 'ppmw' mode, element mass = budget * 1e-6 * M_reservoir.

    For budget=100 ppmw and M_reservoir=4e24 kg, result is 4e20 kg.
    Discrimination: 'kg' mode with budget=100 would give 100 kg,
    20 orders of magnitude off.
    """
    result = _resolve_element(mode='ppmw', budget=100.0, H_kg=1e20, M_reservoir=4e24, name='N')
    expected = 100.0 * 1e-6 * 4e24  # = 4e20
    assert result == pytest.approx(expected, rel=1e-12)
    # Scale guard: 4e20, not 100 (kg mode) or 5e-5 (ratio mode)
    assert 1e20 < result < 1e21


@pytest.mark.physics_invariant
def test_resolve_element_kg_mode():
    """In 'kg' mode, element mass = budget directly.

    The budget value is returned without any conversion.
    """
    result = _resolve_element(mode='kg', budget=1.5e18, H_kg=1e20, M_reservoir=4e24, name='S')
    assert result == pytest.approx(1.5e18, rel=1e-12)
    # Pass-through invariant: changing H_kg or M_reservoir must NOT
    # affect the result in 'kg' mode
    result2 = _resolve_element(mode='kg', budget=1.5e18, H_kg=9e99, M_reservoir=9e99, name='S')
    assert result2 == pytest.approx(1.5e18, rel=1e-12)


def test_resolve_element_unknown_mode_raises():
    """An unrecognised mode raises ValueError with a message naming
    the element and listing valid modes.

    Edge case: typo in config ('ppb' instead of 'ppmw').
    """
    with pytest.raises(ValueError, match='Unknown C_mode'):
        _resolve_element(mode='ppb', budget=100.0, H_kg=1e20, M_reservoir=4e24, name='C')

    # Adjacent-valid: all three valid modes must NOT raise
    for mode, budget in [('C/H', 0.5), ('ppmw', 100.0), ('kg', 1e18)]:
        result = _resolve_element(
            mode=mode, budget=budget, H_kg=1e20, M_reservoir=4e24, name='C'
        )
        assert result > 0


# -----------------------------------------------------------------------
# construct_guess
# -----------------------------------------------------------------------


def test_construct_guess_returns_none_at_time_zero():
    """At Time < 1 (initial phase), construct_guess returns None to
    let CALLIOPE construct its own initial guess.

    Edge case: the very first outgassing call.
    """
    hf_row = {'Time': 0.0}
    target = {e: (1e20 if e not in noble_gases else 0.0) for e in element_list}
    result = construct_guess(hf_row, target, absent_elements(hf_row, target, 1.0))
    assert result is None
    assert hf_row['Time'] == pytest.approx(0.0, abs=1e-12)  # hf_row untouched


def test_construct_guess_uses_previous_pressures():
    """After the IC phase (Time >= 1), construct_guess reads the
    previous partial pressures from hf_row and returns them as the
    guess dictionary.

    Discrimination: at Time < 1 the function returns None (tested above).
    """
    hf_row = {'Time': 100.0}
    for s in vol_list:
        hf_row[f'{s}_bar'] = 10.0
    target = {e: (1e20 if e not in noble_gases else 0.0) for e in element_list}

    result = construct_guess(hf_row, target, absent_elements(hf_row, target, 1.0))
    assert result is not None
    assert isinstance(result, dict)
    # All volatiles should have the previous pressure
    for s in vol_list:
        assert result[s] == pytest.approx(10.0, rel=1e-12)


@pytest.mark.physics_invariant
def test_construct_guess_zeros_depleted_element():
    """When an element's target mass is below mass_thresh, the guess
    pressure for all volatiles containing that element is set to zero.

    Edge case: hydrogen is fully escaped, so H2O and H2 and H2S and
    NH3 and CH4 guess pressures should be zero.
    """
    hf_row = {'Time': 100.0}
    for s in vol_list:
        hf_row[f'{s}_bar'] = 10.0

    # H is depleted below threshold
    target = {e: (1e20 if e not in noble_gases else 0.0) for e in element_list}
    target['H'] = 0.1  # below mass_thresh=1.0

    result = construct_guess(hf_row, target, absent_elements(hf_row, target, 1.0))
    assert result is not None
    # H-bearing volatiles must have zero guess
    for s in ('H2O', 'H2', 'H2S', 'NH3', 'CH4'):
        assert result[s] == pytest.approx(0.0, abs=1e-30), (
            f'{s} guess should be zero when H is depleted'
        )
    # Non-H volatiles with non-depleted elements keep their guess
    assert result['CO2'] == pytest.approx(10.0, rel=1e-12)
    assert result['N2'] == pytest.approx(10.0, rel=1e-12)


# -----------------------------------------------------------------------
# flag_included_volatiles
# -----------------------------------------------------------------------


def test_flag_included_volatiles_o2_always_included():
    """O2 is always included regardless of config settings.

    This is a hard-coded invariant in the CALLIOPE wrapper.
    """
    config = MagicMock()
    # Set all include_X to False
    for s in vol_list:
        if s != 'O2':
            setattr(config.outgas.calliope, f'include_{s}', False)

    result = flag_included_volatiles(None, set(), config)
    assert result['O2'] is True
    # Other volatiles should be excluded
    assert result['H2O'] is False


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('empty', 'left_out'),
    [
        (None, []),
        ('H', ['H2O', 'H2', 'CH4', 'H2S', 'NH3']),
        ('C', ['CO2', 'CH4']),
        ('N', ['N2', 'NH3']),
        ('S', ['S2', 'SO2', 'H2S']),
        ('O', []),  # the solve sets the O of a fixed offset
    ],
)
def test_flag_included_volatiles_follows_the_element_budgets(empty, left_out):
    """A gas is in the solve when the config includes it and each of its elements besides O
    has a budget above ``mass_thresh``. Its pressure in the row before does not count."""
    config = MagicMock()
    for s in vol_list:
        setattr(config.outgas.calliope, f'include_{s}', s != 'CO')
    target = {e: 1.1e16 for e in 'HCNSO'} | ({empty: 1.0e16} if empty else {})
    absent = absent_elements(dict.fromkeys([f'{s}_bar' for s in vol_list], 1.0), target, 1.0e16)
    for bar in (0.0, 10.0):
        result = flag_included_volatiles(dict.fromkeys(vol_list, bar), absent, config)
        assert {s for s in vol_list if not result[s]} == {'CO', *left_out}
    # Without a guess the solve has no earlier state, and the config alone decides.
    assert flag_included_volatiles(None, absent, config) == {s: s != 'CO' for s in vol_list}


# -----------------------------------------------------------------------
# _resolve_element (noble gas modes)
# -----------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_resolve_noble_kg_mode_is_pass_through():
    """In 'kg' mode the noble gas mass is the budget itself, independent of
    the hydrogen inventory or the reservoir mass.
    """
    result = _resolve_element(
        mode='kg', budget=3.0e16, H_kg=1.5e20, M_reservoir=4e24, name='He'
    )
    assert result == pytest.approx(3.0e16, rel=1e-12)
    # Pass-through: changing H_kg and M_reservoir must not change the result.
    result2 = _resolve_element(mode='kg', budget=3.0e16, H_kg=9e99, M_reservoir=9e99, name='He')
    assert result2 == pytest.approx(3.0e16, rel=1e-12)


@pytest.mark.physics_invariant
def test_resolve_noble_ppmw_mode_scales_with_reservoir():
    """In 'ppmw' mode the mass is budget * 1e-6 * M_reservoir.

    For 5 ppmw and a 4e24 kg reservoir the mass is 2e19 kg. Discrimination:
    the 'kg' mode with the same budget would give 5 kg, and the 'solar' mode
    would scale by the protosolar Ar/H ratio instead, both far from 2e19.
    """
    result = _resolve_element(mode='ppmw', budget=5.0, H_kg=1.5e20, M_reservoir=4e24, name='Ar')
    assert result == pytest.approx(5.0 * 1e-6 * 4e24, rel=1e-12)
    assert 1e19 < result < 1e20
    # Wrong-mode guard: kg mode would return 5.0, off by ~19 orders.
    assert abs(result - 5.0) > 1e18


@pytest.mark.physics_invariant
def test_resolve_noble_solar_mode_uses_protosolar_ratio():
    """In 'solar' mode the mass is budget * (X/H)_solar * H_kg, so a budget
    of 1.0 gives exactly the protosolar noble gas complement for the given
    hydrogen inventory.
    """
    H_kg = 1.5e20
    result = _resolve_element(mode='solar', budget=1.0, H_kg=H_kg, M_reservoir=4e24, name='He')
    expected = noble_solar_mass_ratio['He'] * H_kg
    assert result == pytest.approx(expected, rel=1e-12)
    # A budget of 0.5 is half solar, and the mode is linear in the budget.
    half = _resolve_element(mode='solar', budget=0.5, H_kg=H_kg, M_reservoir=4e24, name='He')
    assert half == pytest.approx(0.5 * expected, rel=1e-12)
    # Discrimination: the solar mass ratios are distinct per gas, so Xe must
    # give a far smaller inventory than He at the same budget and H.
    xe = _resolve_element(mode='solar', budget=1.0, H_kg=H_kg, M_reservoir=4e24, name='Xe')
    assert xe < 1e-4 * result


def test_resolve_noble_unknown_mode_raises():
    """An unrecognised noble gas mode raises ValueError naming the gas and
    the valid modes, so a config typo fails loudly rather than silently.
    """
    with pytest.raises(ValueError, match='Unknown He_mode'):
        _resolve_element(mode='oceans', budget=1.0, H_kg=1e20, M_reservoir=4e24, name='He')
    # Adjacent-valid: all three real modes return a non-negative mass.
    for mode, budget in [('kg', 1e16), ('ppmw', 5.0), ('solar', 1.0)]:
        assert (
            _resolve_element(mode=mode, budget=budget, H_kg=1e20, M_reservoir=4e24, name='He')
            >= 0
        )


# -----------------------------------------------------------------------
# construct_options :: noble gas wiring
# -----------------------------------------------------------------------


def test_construct_options_includes_noble_gas_with_budget():
    """A noble gas that is switched on and carries a positive budget reaches
    the CALLIOPE options as an inclusion flag and a ppmw budget relative to
    the mantle mass. This is the element-mode path a PROTEUS config uses.
    """
    config = _element_mode_config({'He': True}, He_mode='kg', He_budget=3.0e16)
    opts = construct_options({}, config, dict(_HF_ROW))

    assert opts['He_included'] == 1
    # He_ppmw is the mantle-relative ppmw of the 3e16 kg budget.
    expected_ppmw = 1e6 * 3.0e16 / _HF_ROW['M_mantle']
    assert opts['He_ppmw'] == pytest.approx(expected_ppmw, rel=1e-9)
    # The other noble gases stay off with a zero budget.
    for gas in ('Ne', 'Ar', 'Kr', 'Xe'):
        assert opts[f'{gas}_included'] == 0
        assert opts[f'{gas}_ppmw'] == 0.0
    # Discrimination guard: forgetting the 1e6 ppmw factor would make He_ppmw
    # a mass fraction (~7.5e-9) rather than a ppmw (~7.5e-3).
    assert opts['He_ppmw'] > 1e-4


def test_construct_options_excludes_noble_gas_off_or_zero_budget():
    """A noble gas that is switched off, or on but with a zero budget, does
    not enter the solve: its inclusion flag stays zero and its ppmw is zero.
    """
    # He switched off entirely.
    off = construct_options(
        {}, _element_mode_config({'He': False}, He_budget=3.0e16), dict(_HF_ROW)
    )
    assert off['He_included'] == 0
    assert off['He_ppmw'] == 0.0

    # He switched on but with no budget: still excluded from the solve.
    zero = construct_options(
        {}, _element_mode_config({'He': True}, He_budget=0.0), dict(_HF_ROW)
    )
    assert zero['He_included'] == 0
    assert zero['He_ppmw'] == 0.0


def test_construct_options_solar_mode_scales_with_hydrogen():
    """The 'solar' noble gas mode reaches CALLIOPE as a ppmw budget derived
    from the protosolar He/H ratio and the hydrogen inventory, so it tracks
    the hydrogen budget rather than being an absolute mass.
    """
    config = _element_mode_config({'He': True}, He_mode='solar', He_budget=1.0)
    opts = construct_options({}, config, dict(_HF_ROW))

    H_kg = 1.5e20  # matches the config H_budget in kg mode
    He_kg = noble_solar_mass_ratio['He'] * H_kg
    expected_ppmw = 1e6 * He_kg / _HF_ROW['M_mantle']
    assert opts['He_included'] == 1
    assert opts['He_ppmw'] == pytest.approx(expected_ppmw, rel=1e-9)


def test_construct_options_ppmw_mode_uses_selected_reservoir():
    """In 'ppmw' mode with volatile_reservoir='mantle+core', the He budget is
    ppmw relative to the mantle-plus-core mass, then re-expressed as a
    mantle-relative ppmw for CALLIOPE. This exercises the reservoir-selection
    branch that the kg and solar tests bypass.
    """
    config = _element_mode_config(
        {'He': True}, He_mode='ppmw', He_budget=10.0, reservoir='mantle+core'
    )
    opts = construct_options({}, config, dict(_HF_ROW))

    # He_kg = 10 ppmw of M_int; the mantle-relative ppmw CALLIOPE receives is
    # 1e6 * He_kg / M_mantle, which equals the input ppmw scaled by M_int/M_mantle.
    he_kg = 10.0 * 1e-6 * _HF_ROW['M_int']
    expected = 1e6 * he_kg / _HF_ROW['M_mantle']
    assert opts['He_included'] == 1
    assert opts['He_ppmw'] == pytest.approx(expected, rel=1e-9)
    assert opts['He_ppmw'] == pytest.approx(
        10.0 * _HF_ROW['M_int'] / _HF_ROW['M_mantle'], rel=1e-9
    )
    # Discrimination: a reservoir swap that used M_mantle instead of M_int
    # would give exactly the input 10.0 ppmw (the mantle factors cancel), so
    # the mantle-plus-core result must differ from 10.0 by the M_int/M_mantle
    # ratio (about 12.5 percent here).
    assert opts['He_ppmw'] != pytest.approx(10.0, rel=1e-3)


def test_construct_guess_defers_to_cold_start_when_noble_active():
    """When a noble gas has a positive target, construct_guess returns None
    so CALLIOPE runs its own cold start, because the helpfile does not carry
    a noble partial pressure to warm-start from.
    """
    hf_row = {'Time': 100.0}
    for s in vol_list:
        hf_row[f'{s}_bar'] = 10.0
    target = {e: (1e20 if e not in noble_gases else 0.0) for e in element_list}
    target['He'] = 3.0e16  # He is active

    assert construct_guess(hf_row, target, absent_elements(hf_row, target, 1.0)) is None

    # A trace noble inventory, far below the major-volatile mass threshold,
    # still defers to the cold start. This is the realistic regime (Earth-like
    # helium is orders of magnitude below the 1e16 kg threshold); a condition
    # that keyed on mass_thresh would miss it and hand CALLIOPE a warm guess
    # with no helium pressure.
    target['He'] = 3.0e12
    assert construct_guess(hf_row, target, absent_elements(hf_row, target, 1.0e16)) is None

    # Discrimination: with no active noble gas the same call returns a dict.
    target['He'] = 0.0
    result = construct_guess(hf_row, target, absent_elements(hf_row, target, 1.0))
    assert isinstance(result, dict)
    assert result['CO2'] == pytest.approx(10.0, rel=1e-12)


# -----------------------------------------------------------------------
# solubility_H2: the law in the options, the CALLIOPE version, the flag column
# -----------------------------------------------------------------------


@pytest.mark.parametrize('law', ['none', 'basalt_chaudhari25', 'basalt_gilmore26'])
@pytest.mark.parametrize('volatile_mode', ['elements', 'gas_prs'])
def test_construct_options_carries_the_h2_law_in_both_volatile_modes(law, volatile_mode):
    """The law reaches CALLIOPE from an element budget and from start pressures."""
    config = _element_mode_config({})
    config.planet.volatile_mode = volatile_mode
    config.outgas.calliope.solubility_H2 = law
    opts = construct_options({}, config, dict(_HF_ROW))
    assert opts['solubility_H2'] == law
    assert opts['Phi_global'] == _HF_ROW['Phi_global']  # the melt that dissolves the H2


@pytest.mark.parametrize('laws', [None, ('none',), ('none', 'basalt_chaudhari25')])
def test_a_calliope_without_the_h2_law_is_refused(monkeypatch, laws):
    """An older CALLIOPE ignores the option, so a law it lacks stops the run; 'none' does not."""
    from calliope import solubility

    if laws is None:
        monkeypatch.delattr(solubility, 'H2_LAWS', raising=False)
    else:
        monkeypatch.setattr(solubility, 'H2_LAWS', laws, raising=False)
    config = _element_mode_config({})
    config.outgas.calliope.solubility_H2 = 'basalt_gilmore26'
    with pytest.raises(
        RuntimeError, match=r'basalt_gilmore26.*fwl-calliope 26\.12\.23 or newer'
    ):
        construct_options({}, config, dict(_HF_ROW))
    config.outgas.module = 'atmodeller'  # the law of a CALLIOPE run does not act there
    assert construct_options({}, config, dict(_HF_ROW))['solubility_H2'] == 'none'
    config.outgas.module, config.outgas.calliope.solubility_H2 = 'calliope', 'none'
    assert construct_options({}, config, dict(_HF_ROW))['solubility_H2'] == 'none'


@pytest.mark.parametrize(
    'result, flag', [({'H2_miscible': 1}, 1.0), ({'H2_miscible': 0}, 0.0), ({}, 0.0)]
)
def test_h2_miscible_follows_the_last_solve(result, flag):
    """The flag of a solve replaces that of the step before, also where CALLIOPE gives none."""
    for before in (0.0, 1.0):
        hf_row = _surface_pressure_hf_row() | {'H2_miscible': before}
        hf_row |= {'P_surf': 2.5e4, 'H2_vmr': 0.03}
        with patch('proteus.outgas.calliope.equilibrium_atmosphere', return_value=result):
            calc_surface_pressures({'output': '/tmp/test'}, _cold_start_config(), hf_row)
        assert hf_row['H2_miscible'] == flag
        assert isinstance(hf_row['H2_miscible'], float)


def _miscible_logs(caplog):
    """Return the 1-fluid warnings logged since the last call."""
    messages = [r.getMessage() for r in caplog.records if '1 fluid' in r.getMessage()]
    caplog.clear()
    return messages


def test_each_begin_of_the_miscible_state_logs_1_warning(caplog):
    """The helpfile after each row of 1 run: a row that starts in the state, or enters it from a
    row outside it or without a readable flag, logs its own time, temperature and pressure."""
    flags = [1.0, 1.0, 0.0, 1.0, 1.0, np.nan, 1.0]
    hf_all = pd.DataFrame({'Time': 10.0 * np.arange(7), 'H2_miscible': flags})
    hf_all = hf_all.assign(T_magma=3500.0 + hf_all['Time'], P_vol=2.5e4 + hf_all['Time'])
    logged = []
    for n in range(1, len(flags) + 1):
        warn_h2_miscible(hf_all.iloc[:n])
        logged.append(_miscible_logs(caplog))
    assert [len(messages) for messages in logged] == [1, 0, 0, 1, 0, 0, 1]
    assert 't = 30 yr (T_magma = 3530 K, P_vol = 25030 bar)' in logged[3][0]
    assert 't = 60 yr' in logged[6][0]


def test_a_helpfile_without_a_row_or_a_flag_logs_no_miscible_state(caplog):
    """An empty helpfile, with or without the column, and rows of an older run log nothing."""
    column = {'H2_miscible': [], 'Time': []}
    for hf_all in (pd.DataFrame(), pd.DataFrame(column), pd.DataFrame({'Time': [0.0, 1.0]})):
        assert warn_h2_miscible(hf_all) is None
    assert _miscible_logs(caplog) == []


def test_an_outgassing_solve_logs_no_miscible_state(caplog):
    """A solve of the structure loops or of the oxygen seed is not a row, so run_outgassing sets
    the flag of its last solve and leaves the warning to the helpfile."""
    config = _cold_start_config()
    config.params.resume = config.outgas.h2_binodal = False
    config.planet.fO2_source = 'from_O_budget'
    elements = config.planet.elements
    elements.O_mode, elements.O_seed_at, elements.O_seed_T = 'ic_chemistry', 'reference', 3000.0
    result = {'O_kg_total': 7e21, 'O_res': 0.0, 'fO2_shift_derived': 4.0, 'P_surf': 2.5e4}
    for flags in ([1, 1, 0], [0, 0, 1]):  # seed, its check, the start row
        solve = MagicMock(side_effect=[result | {'H2_miscible': flag} for flag in flags])
        hf_row = ZeroHelpfileRow() | _surface_pressure_hf_row()
        with (
            patch('proteus.outgas.calliope.equilibrium_atmosphere', solve),
            patch('proteus.outgas.calliope.equilibrium_atmosphere_authoritative_O', solve),
        ):
            run_outgassing({}, config, hf_row, initial=True)
        assert solve.call_count == 3
        assert hf_row['H2_miscible'] == flags[-1]
        assert _miscible_logs(caplog) == []


# -----------------------------------------------------------------------
# calc_surface_pressures :: element target passed to CALLIOPE
# -----------------------------------------------------------------------


def _captured_target(config, hf_row):
    """Run calc_surface_pressures with CALLIOPE mocked and return the target."""
    # A minimal output dict: the wrapper only copies keys it recognises, so an
    # empty result leaves hf_row untouched and keeps the test on the target.
    with patch('proteus.outgas.calliope.equilibrium_atmosphere', return_value={}) as mock_solve:
        calc_surface_pressures({'output': '/tmp/test'}, config, hf_row)
    return mock_solve.call_args.args[0]


@pytest.mark.physics_invariant
def test_calliope_target_carries_every_element_calliope_can_solve():
    """The target handed to CALLIOPE holds the volatile elements and the noble
    gases, and excludes the rock-forming elements.

    CALLIOPE decides which noble gases are active from the inclusion flags
    construct_options sets, then indexes the target by name, so a noble gas
    that is switched on but absent from the target raises KeyError inside the
    solver. The rock-forming elements of vap_element_list have no CALLIOPE
    analogue and must stay out.
    """
    config = _element_mode_config({'He': True}, He_mode='kg', He_budget=3.0e16)
    config.outgas.T_floor = 1200.0
    config.outgas.mass_thresh = 1.0e16
    config.outgas.solver_atol = 1e-8
    config.outgas.solver_rtol = 1e-5
    config.outgas.calliope.nguess = 100
    config.outgas.calliope.nsolve = 500
    config.outgas.calliope.p_guess_max = 5.0e6
    config.planet.fO2_source = 'user_constant'
    hf_row = _surface_pressure_hf_row()

    target = _captured_target(config, hf_row)

    # Every element CALLIOPE can partition is present, keyed by symbol.
    for e in ('H', 'O', 'C', 'N', 'S', 'He', 'Ne', 'Ar', 'Kr', 'Xe'):
        assert e in target, f'target missing {e!r}, which CALLIOPE indexes by name'
    # The rock-forming elements are outgassed by LavAtmos, not CALLIOPE.
    for e in ('Si', 'Mg', 'Fe', 'Na', 'Al', 'Ti', 'Ca', 'K'):
        assert e not in target, f'rock-forming {e!r} has no CALLIOPE analogue'
    # Values come from the running whole-planet totals, not from the config
    # budgets. The fixture sets both a volatile and a noble total away from their
    # configured budget, so a target populated from the config, which would
    # discard every escape debit, fails here.
    assert target['H'] == pytest.approx(1.2e20, rel=1e-12)
    assert target['He'] == pytest.approx(2.0e16, rel=1e-12)
    assert target['H'] != pytest.approx(config.planet.elements.H_budget, rel=1e-3)
    assert target['He'] != pytest.approx(config.planet.elements.He_budget, rel=1e-3)
    # Scale guard: the noble entry is trace against hydrogen by four orders of
    # magnitude, so a target that had swapped the two would fail here.
    assert target['He'] < 1e-3 * target['H']


@pytest.mark.physics_invariant
def test_calliope_target_reaches_the_solver_for_an_active_noble_gas():
    """With helium switched on, the inclusion flag and the target agree, so the
    solver is handed a self-consistent problem.

    The failure this guards against is asymmetric rather than absent data: the
    options say helium is a primary unknown while the target does not name it.
    Also covers the limit case of a noble gas that is configured off, where the
    target still carries a zero entry rather than dropping the key.
    """
    config = _element_mode_config({'He': True}, He_mode='kg', He_budget=3.0e16)
    config.outgas.T_floor = 1200.0
    config.outgas.mass_thresh = 1.0e16
    config.outgas.solver_atol = 1e-8
    config.outgas.solver_rtol = 1e-5
    config.outgas.calliope.nguess = 100
    config.outgas.calliope.nsolve = 500
    config.outgas.calliope.p_guess_max = 5.0e6
    config.planet.fO2_source = 'user_constant'
    hf_row = _surface_pressure_hf_row()

    opts = construct_options({}, config, dict(hf_row))
    target = _captured_target(config, hf_row)

    # Every noble gas the options mark active must be a target key.
    active = [g for g in noble_gases if opts[f'{g}_included'] == 1]
    assert active == ['He']
    for gas in active:
        assert gas in target
        assert target[gas] > 0.0

    # Limit input: the nobles that are switched off still hold a target entry,
    # so a later config change that switches one on cannot desynchronise the
    # two. Their inventories are the trace values from the helpfile row.
    for gas in ('Ne', 'Ar', 'Kr', 'Xe'):
        assert opts[f'{gas}_included'] == 0
        assert target[gas] == pytest.approx(1.0e16, rel=1e-12)


# -----------------------------------------------------------------------
# calc_surface_pressures :: reproducible CALLIOPE cold start
# -----------------------------------------------------------------------


def _drawing_solver(target, opts, **kwargs):
    """CALLIOPE stand-in whose root moves with the global RNG, as from a random start."""
    x0 = np.random.uniform(low=-1.0, high=1.0)
    return {'P_surf': 250.0 * (1.0 + 1e-9 * x0), 'H2O_bar': 200.0 * (1.0 + 1e-9 * x0)}


def _warm_start_hf_row():
    """Row past the start with previous pressures and no noble gas, so CALLIOPE gets a warm guess."""
    hf_row = _surface_pressure_hf_row()
    hf_row['Time'] = 10.0
    for gas in noble_gases:
        hf_row[f'{gas}_kg_total'] = 0.0
    for s in vol_list:
        hf_row[f'{s}_bar'] = 1.0
    return hf_row


@pytest.mark.physics_invariant
@pytest.mark.parametrize('warm', [False, True], ids=['cold_start', 'warm_start'])
def test_calliope_result_does_not_depend_on_the_caller_rng(warm):
    """Two CALLIOPE solves from the same helpfile row give the same surface
    pressure whatever state the caller left the global RNG in.

    CALLIOPE draws random starts from the global ``np.random`` when its root
    search finds no start or the solve from that start does not converge. The
    root moves within the solver tolerance with the draw, so the wrapper seeds
    the stream.
    """
    config, rows = _cold_start_config(), []
    with (
        patch(
            'proteus.outgas.calliope.equilibrium_atmosphere', side_effect=_drawing_solver
        ) as solve,
        patch('proteus.outgas.calliope.np.random.seed', wraps=np.random.seed) as seed,
    ):
        for caller_seed in (1, 2):
            hf_row = _warm_start_hf_row() if warm else _surface_pressure_hf_row()
            np.random.set_state(np.random.RandomState(caller_seed).get_state())
            calc_surface_pressures({'output': '/tmp/test'}, config, hf_row)
            rows.append(hf_row)

    assert [c.args for c in seed.call_args_list] == [(RANDOM_SEED,), (RANDOM_SEED,)]
    assert (solve.call_args.kwargs['p_guess'] is not None) == warm
    assert rows[0] == rows[1]
    # The stand-in does reach hf_row: a bounded, positive pressure near its root.
    assert abs(rows[0]['P_surf'] - 250.0) < 1e-6


@pytest.mark.parametrize('error', [None, RuntimeError, ValueError])
def test_calliope_call_restores_the_caller_rng_stream(error):
    """The caller's global RNG stream continues after the CALLIOPE call as if
    the call had not drawn from it, also when CALLIOPE raises."""

    def _failing_solver(target, opts, **kwargs):
        np.random.uniform()
        raise error('Could not find solution for volatile abundances')

    expected = np.random.RandomState(7).uniform()
    np.random.seed(7)
    with (
        patch(
            'proteus.outgas.calliope.equilibrium_atmosphere',
            side_effect=_failing_solver if error else _drawing_solver,
        ),
        patch('proteus.outgas.calliope.UpdateStatusfile') as status,
        pytest.raises(error, match='Could not find solution') if error else nullcontext(),
    ):
        calc_surface_pressures(
            {'output': '/tmp/test'}, _cold_start_config(), _surface_pressure_hf_row()
        )
    assert np.random.uniform() == expected
    assert status.call_count == int(error is RuntimeError)


def test_from_o_budget_solve_gets_the_same_fixed_seed():
    """The from_O_budget path passes RANDOM_SEED to CALLIOPE, which seeds its
    own generator with it, and does not seed the global RNG."""
    config = _cold_start_config()
    config.planet.fO2_source = 'from_O_budget'
    with (
        patch(
            'proteus.outgas.calliope.equilibrium_atmosphere_authoritative_O',
            return_value={'fO2_shift_derived': 4.0, 'O_res': 0.0},
        ) as solve,
        patch('proteus.outgas.calliope.np.random.seed') as global_seed,
    ):
        calc_surface_pressures({'output': '/tmp/test'}, config, _surface_pressure_hf_row())
    assert solve.call_args.kwargs['random_seed'] == RANDOM_SEED == 42
    assert global_seed.call_count == 0


@pytest.mark.parametrize(
    'source, solver',
    [
        ('from_O_budget', 'equilibrium_atmosphere_authoritative_O'),
        ('user_constant', 'equilibrium_atmosphere'),
    ],
)
def test_each_solve_path_passes_the_iw_buffer_name(source, solver, tmp_path):
    """Both CALLIOPE solve paths get the IW buffer name as fO2_model; without it CALLIOPE takes its
    own default buffer, which gives the same fO2 at 1 bar, so only the name tells the two apart."""
    config = _cold_start_config()
    config.planet.fO2_source = source
    with (
        patch(f'proteus.outgas.calliope.{solver}', side_effect=RuntimeError('stop')) as solve,
        pytest.raises(RuntimeError, match='stop'),
    ):
        calc_surface_pressures({'output': str(tmp_path)}, config, _surface_pressure_hf_row())
    assert solve.call_args.args[1].get('fO2_model') == 'sastre27'


@pytest.mark.physics_invariant
def test_pressure_targets_use_the_iw_buffer_of_proteus(monkeypatch):
    """The element masses [kg] from initial partial pressures do not depend on the default
    buffer of CALLIOPE, which gets the buffer name and the configured IW offset. Guard: the
    Fischer buffer gives 18% more S at 1800 K and IW+1.5."""
    import calliope.solve as solve

    config = _element_mode_config({})
    config.planet.fO2_source = 'user_constant'
    config.outgas.fO2_shift_IW = 1.5
    config.planet.volatile_mode = 'gas_prs'
    pressures = {'H2O': 20.0, 'CO2': 30.0, 'N2': 1.0, 'S2': 1.0}  # bar
    config.planet.gas_prs.get_pressure = lambda s: pressures.get(s, 0.0)

    def masses():
        row = dict(_HF_ROW)
        calc_target_masses({}, config, row)
        return {e: row[f'{e}_kg_total'] for e in 'HCNS'}

    expected = masses()
    monkeypatch.setattr(solve, 'DEFAULT_FO2_MODEL', 'fischer')
    target = 'proteus.outgas.calliope.get_target_from_pressures'
    with patch(target, wraps=solve.get_target_from_pressures) as pressure_targets:
        assert masses() == expected
    opts = pressure_targets.call_args.args[0]
    assert (opts['fO2_model'], opts['fO2_shift_IW']) == ('sastre27', 1.5)

    fischer = solve.get_target_from_pressures(opts | {'fO2_model': 'fischer'})
    assert fischer['S'] > 1.1 * expected['S'] > 0


@pytest.mark.parametrize('law', ['none', 'basalt_gilmore26'])
@pytest.mark.parametrize('key', ['M_mantle', 'gravity', 'R_int', 'Phi_global', 'T_magma'])
def test_pressure_targets_refuse_a_planet_that_is_not_finite(law, key):
    """NaN or infinity in the row stops the element masses [kg] from initial pressures, with the
    name of the option; CALLIOPE alone would drop the gas or the melt from them in silence."""
    config = _element_mode_config({})
    config.planet.fO2_source, config.planet.volatile_mode = 'user_constant', 'gas_prs'
    config.outgas.fO2_shift_IW = 1.5
    config.outgas.calliope.solubility_H2 = law
    config.planet.gas_prs.get_pressure = lambda s: {'H2O': 100.0}.get(s, 0.0)
    name = {'R_int': 'radius'}.get(key, key)
    for bad in (np.nan, np.inf):  # outgas.T_floor replaces a T_magma of -inf
        with pytest.raises(ValueError, match=rf'gas_prs.*not finite.*{name}'):
            calc_target_masses({}, config, dict(_HF_ROW) | {key: bad})
    row = dict(_HF_ROW)
    calc_target_masses({}, config, row)
    assert row['H_kg_total'] > 1.0e19


def test_calliope_cold_start_guess_draws_from_the_global_rng():
    """The random starts of CALLIOPE consume the global NumPy stream, which the
    seed in calc_surface_pressures controls. CALLIOPE draws them when its root
    search finds no start or the solve from that start does not converge. The
    smoke test switches that search off to reach them in a real solve."""
    from calliope.solve import get_initial_pressures

    target = {'H': 1.2e20, 'C': 1.0e20, 'N': 1.0e18, 'S': 1.0e18}
    np.random.seed(5)
    first = get_initial_pressures(target)
    np.random.seed(5)
    again = get_initial_pressures(target)
    other = get_initial_pressures(target)
    assert first == again
    assert first != other
    assert all(p > 0.0 for p in first)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'T_magma',
    [900.0, 3500.0, 9000.0],
    ids=['cold melt 900 K', 'hot melt 3500 K', 'super-Earth melt 9000 K'],
)
def test_mantle_redox_offset_gives_calliope_the_tracked_absolute_fo2(T_magma, tmp_path):
    """Under from_mantle_redox the tracker writes Delta-IW against Hirschmann
    (2021) at 1 bar, and CALLIOPE turns it back into an absolute fO2 with the
    buffer it is given. That absolute fO2 equals the tracker's Eq 13 value at
    T_magma (above the 700 K floor). 9000 K lies above 8148 K, where the
    fcc-hcp boundary of Hirschmann (2021) Eq 18, evaluated at T unheld, falls
    below 1 bar: a 1 bar buffer on the hcp branch there is 47.6 dex below
    CALLIOPE's. Guard: the Fischer buffer, CALLIOPE's default before 26.11.8,
    misses by 0.48 dex at 900 K, 0.21 dex at 3500 K and 1.36 dex at 9000 K."""
    from calliope.oxygen_fugacity import OxygenFugacity

    from proteus.interior_chem import redox
    from tests.outgas._from_o_budget_helpers import (
        _earth_hf_row,
        _make_from_o_budget_config,
    )

    # Fe3+/FeT = 0.05: an asymmetric ratio, so Eq 13 is not at its ratio-1 point.
    log10_fO2 = redox._log10_fO2_surface(0.05 / 0.95, T_magma, redox._compute_mole_fractions())
    iw = float(redox._iw_buffer(T_magma, redox.P_1BAR_GPA))
    config = _make_from_o_budget_config(fO2_shift_IW=-2.5)
    config.planet.fO2_source = 'from_mantle_redox'
    config.outgas.T_floor = 700.0
    hf_row = _earth_hf_row()
    hf_row['T_magma'] = T_magma
    hf_row['fO2_shift_IW_mantle'] = log10_fO2 - iw

    with patch('proteus.outgas.calliope.equilibrium_atmosphere') as solve:
        solve.side_effect = RuntimeError('stop after the call')
        with pytest.raises(RuntimeError, match='stop after the call'):
            calc_surface_pressures({'output': str(tmp_path)}, config, hf_row)

    opts = solve.call_args.args[1]
    fO2_calliope = OxygenFugacity(opts['fO2_model'])(opts['T_magma'], opts['fO2_shift_IW'])
    fO2_fischer = OxygenFugacity('fischer')(opts['T_magma'], opts['fO2_shift_IW'])

    assert opts['T_magma'] == pytest.approx(T_magma)
    assert fO2_calliope == pytest.approx(log10_fO2, abs=1e-9)
    assert abs(fO2_fischer - log10_fO2) > 0.15
    assert -40.0 < log10_fO2 < 5.0  # scale guard: a log10 fO2 [bar], not a ratio


def _exhaustion(source, limit):
    """Return the CALLIOPE failure for an exhausted search."""
    message = 'Could not find solution for volatile abundances'
    if source == 'from_O_budget':
        return RuntimeError(
            f'{message} + fO2 under authoritative-O mode (max attempts: {limit}). '
            'Final attempt: pH2O=1.000e+00 bar'
        )
    return RuntimeError(f'{message} (max attempts, {limit})')


_SOLVERS = [
    ('user_constant', 'equilibrium_atmosphere'),
    ('from_mantle_redox', 'equilibrium_atmosphere'),
    ('from_O_budget', 'equilibrium_atmosphere_authoritative_O'),
]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('source,solver', _SOLVERS)
def test_retry_repeats_the_start_and_preserves_the_budget(source, solver):
    """An exhausted search repeats the same guesses with the same element budgets."""
    hypothesis = pytest.importorskip('hypothesis')

    @hypothesis.given(limit=hypothesis.strategies.integers(min_value=1))
    @hypothesis.settings(max_examples=15, deadline=None)
    def check(limit):
        """Check both calls for any positive attempt limit."""
        cfg = _cold_start_config()
        cfg.planet.fO2_source = source
        cfg.outgas.calliope.nguess = limit
        row = _warm_start_hf_row()
        oxygen = 7e21
        row.update(
            P_surf=143.25,
            Phi_global=0.25,
            O_kg_total=oxygen,
            fO2_shift_IW_derived=3.0,
            fO2_shift_IW_mantle=-2.0,
        )
        calls = []

        def solve(target, opts, **kwargs):
            """Consume a guess and change the input dictionaries on failure."""
            if source == 'from_O_budget':
                assert kwargs['random_seed'] == 42
                assert target['O'] == oxygen
                assert kwargs['p_guess'].get('fO2_shift_IW') == row['fO2_shift_IW_derived']
                if not calls:
                    target['O'] = kwargs['p_guess']['fO2_shift_IW'] = 0.0
            else:
                if source == 'from_mantle_redox':
                    assert opts['fO2_shift_IW'] == row['fO2_shift_IW_mantle']
                assert 'random_seed' not in kwargs
                assert np.random.uniform() == np.random.RandomState(42).uniform()
            calls.append(kwargs.pop('nguess'))
            assert target['H'] == row['H_kg_total']
            assert opts['Phi_global'] == row['Phi_global']
            assert kwargs['p_guess']['N2'] == row['N2_bar']
            if len(calls) == 1:
                target['H'] = opts['Phi_global'] = kwargs['p_guess']['N2'] = 0.0
                raise _exhaustion(source, limit)
            return {
                'P_surf': 85.25,
                'O_kg_total': np.nextafter(oxygen, 0.0),
                'O_res': 0.0,
                'fO2_shift_derived': 2.0,
            }

        np.random.seed(17)
        with (
            patch(f'proteus.outgas.calliope.{solver}', side_effect=solve),
            patch('proteus.outgas.calliope.UpdateStatusfile') as status,
            patch('proteus.outgas.calliope.log.warning') as warn,
        ):
            calc_surface_pressures({}, cfg, row)
        if source == 'from_O_budget':
            assert row['O_kg_total'] == oxygen
        assert calls == [limit, 10 * limit]
        assert cfg.outgas.calliope.nguess == limit
        assert row['P_surf'] == pytest.approx(85.25)
        assert np.random.uniform() == np.random.RandomState(17).uniform()
        status.assert_not_called()
        warn.assert_called_once()
        fmt, *args = warn.call_args.args
        assert fmt % tuple(args) == (
            f'CALLIOPE exhausted {limit} guesses at T_magma=1800 K, Phi_global=0.25, '
            f'P_surf=143.25 bar. Retry with a limit of {10 * limit} guesses.'
        )

    check()


@pytest.mark.parametrize('source,solver', _SOLVERS)
@pytest.mark.parametrize('retry_fails', [True, False])
def test_final_error_keeps_diagnostics_and_writes_status_once(source, solver, retry_fails):
    """Only exhaustion at the configured limit warrants a second call."""
    cfg = _cold_start_config()
    cfg.planet.fO2_source = source
    cfg.outgas.calliope.nguess = 13
    errors = [_exhaustion(source, 13), _exhaustion(source, 130)]
    if not retry_fails:
        errors = [_exhaustion(source, 130)]
    row = _surface_pressure_hf_row()
    row['fO2_shift_IW_mantle'] = -2.0
    row.pop('P_surf', None)
    before = row.copy()
    np.random.seed(19)
    with (
        patch(f'proteus.outgas.calliope.{solver}', side_effect=[*errors, errors[-1]]) as solve,
        patch('proteus.outgas.calliope.UpdateStatusfile') as status,
        patch('proteus.outgas.calliope.log.warning') as warn,
        pytest.raises(RuntimeError) as error,
    ):
        calc_surface_pressures({}, cfg, row)
    assert [c.kwargs['nguess'] for c in solve.call_args_list] == (
        [13, 130] if retry_fails else [13]
    )
    assert str(errors[-1]) in str(error.value)
    if retry_fails:
        assert '13' in str(error.value).replace('130', '')
        assert error.value.__cause__ is errors[-1]
        fmt, *args = warn.call_args.args
        assert 'P_surf=unknown bar' in fmt % tuple(args)
    else:
        assert error.value is errors[0]
    assert warn.call_count == int(retry_fails)
    status.assert_called_once_with({}, 27)
    assert row == before
    assert np.random.uniform() == np.random.RandomState(19).uniform()


@pytest.mark.parametrize(
    'source,solver,fallback',
    [
        ('user_constant', 'equilibrium_atmosphere', False),
        ('user_constant', 'equilibrium_atmosphere', True),
        ('from_O_budget', 'equilibrium_atmosphere_authoritative_O', None),
    ],
)
def test_keep_first_pressure_bit_for_bit(source, solver, fallback):
    """Keep the first pressure, including a fixed-offset fallback, without a second solve."""
    cfg = _cold_start_config()
    cfg.planet.fO2_source = source
    row = _surface_pressure_hf_row()
    first = np.nextafter(250.0, 0.0)
    result = {'P_surf': first, 'O_res': 0.0, 'fO2_shift_derived': 2.0}
    if fallback is not None:
        result['fallback'] = fallback
    with (
        patch(
            f'proteus.outgas.calliope.{solver}',
            side_effect=[result, dict(result, P_surf=250.0)],
        ) as solve,
        patch('proteus.outgas.calliope.log.warning') as warn,
    ):
        calc_surface_pressures({}, cfg, row)
    solve.assert_called_once()
    assert solve.call_args.kwargs['nguess'] == cfg.outgas.calliope.nguess
    assert row['P_surf'].hex() == first.hex()
    assert row['outgas_converged'] == (-1 if fallback else 1)
    warn.assert_not_called()


@pytest.mark.parametrize(
    'source,error',
    [
        ('user_constant', RuntimeError('Solver diverged')),
        ('user_constant', RuntimeError(str(_exhaustion('user_constant', 100)) + ' elsewhere')),
        ('user_constant', _exhaustion('from_O_budget', 100)),
        ('from_O_budget', _exhaustion('user_constant', 100)),
        (
            'from_O_budget',
            RuntimeError(
                str(_exhaustion('from_O_budget', 100)).replace(
                    'Final attempt:', 'Other search:'
                )
            ),
        ),
    ],
)
def test_unrelated_error_stops_the_search(source, error):
    """Only the active solver's exhaustion diagnostic permits a retry."""
    cfg = _cold_start_config()
    cfg.planet.fO2_source = source
    with (
        patch(f'proteus.outgas.calliope.{dict(_SOLVERS)[source]}', side_effect=error) as solve,
        patch('proteus.outgas.calliope.UpdateStatusfile') as status,
        pytest.raises(RuntimeError) as caught,
    ):
        calc_surface_pressures({}, cfg, _surface_pressure_hf_row())
    solve.assert_called_once()
    assert caught.value is error
    status.assert_called_once_with({}, 27)


@pytest.mark.parametrize('error_type', [ValueError, FloatingPointError, RecursionError])
def test_retry_preserves_solver_error(error_type):
    """Report both limits without changing the type of a solver failure."""
    error = error_type('solver failed')
    with (
        patch(
            'proteus.outgas.calliope.equilibrium_atmosphere',
            side_effect=[_exhaustion('user_constant', 100), error],
        ),
        patch('proteus.outgas.calliope.UpdateStatusfile') as status,
        pytest.raises((ValueError, FloatingPointError, RuntimeError)) as caught,
    ):
        calc_surface_pressures({}, _cold_start_config(), _surface_pressure_hf_row())
    status.assert_called_once_with({}, 27)
    assert caught.value is error
    assert 'guess limits 100 and 1000' in getattr(caught.value, '__notes__', ())


def test_retry_reports_fallback():
    """Identify a fallback after the longer search and keep its pressure."""
    row = _surface_pressure_hf_row()
    with (
        patch(
            'proteus.outgas.calliope.equilibrium_atmosphere',
            side_effect=[
                _exhaustion('user_constant', 100),
                {'fallback': True, 'P_surf': 85.25},
            ],
        ) as solve,
        patch('proteus.outgas.calliope.log.warning') as warn,
    ):
        calc_surface_pressures({}, _cold_start_config(), row)
    assert row['P_surf'] == pytest.approx(85.25)
    assert row['outgas_converged'] == -1
    assert solve.call_count == 2
    assert 'fallback' in warn.call_args.args[0]
    assert warn.call_args.args[1] == 1000


def test_temperature_floor_warns_once_before_the_first_guess():
    """A retry uses the same clipped temperature without a second clip warning."""
    cfg = _cold_start_config()
    row = _surface_pressure_hf_row()
    cfg.outgas.calliope.solubility = False
    row['T_magma'] = cfg.outgas.T_floor - 1
    row['Phi_global'] = 0.75
    clip = f'Outgassing temperature clipped to {cfg.outgas.T_floor:.1f} K'

    def solve(target, opts, **kwargs):
        """Check the clip at both calls and exhaust the first search."""
        assert opts['T_magma'] == cfg.outgas.T_floor
        assert opts['Phi_global'] == 0.0
        assert sum(c.args[0] == clip for c in warn.call_args_list) == 1
        if kwargs['nguess'] == cfg.outgas.calliope.nguess:
            raise _exhaustion('user_constant', kwargs['nguess'])
        return {'P_surf': 85.25, 'O_res': 0.0}

    with (
        patch('proteus.outgas.calliope.log.warning') as warn,
        patch('proteus.outgas.calliope.equilibrium_atmosphere', side_effect=solve),
    ):
        calc_surface_pressures({}, cfg, row)
    assert row['P_surf'] == pytest.approx(85.25)
    fmt, *args = warn.call_args.args
    assert f'T_magma={cfg.outgas.T_floor:g} K, Phi_global=0,' in fmt % tuple(args)


@pytest.mark.physics_invariant
def test_reference_oxygen_start_retries_each_search():
    """The seed, inverse check and first atmosphere each get the full search."""
    from proteus.outgas.wrapper import run_outgassing
    from proteus.utils.coupler import ZeroHelpfileRow

    cfg = _cold_start_config()
    cfg.params.resume = False
    cfg.outgas.module = 'calliope'
    cfg.outgas.h2_binodal = False
    cfg.planet.fO2_source = 'from_O_budget'
    cfg.planet.elements.O_mode = 'ic_chemistry'
    cfg.planet.elements.O_seed_at = 'reference'
    cfg.planet.elements.O_seed_T = 2173.0
    row = ZeroHelpfileRow()
    row.update(_surface_pressure_hf_row())
    seed_kg = 7e21
    calls = []

    def solve(target, opts, **kwargs):
        """Exhaust the first search for each temperature and oxygen source."""
        source = 'from_O_budget' if 'fO2_hint' in kwargs else 'user_constant'
        limit = kwargs['nguess']
        calls.append((source, opts['T_magma'], limit))
        if source == 'from_O_budget':
            assert target['O'] == seed_kg
        if limit == 100:
            raise _exhaustion(source, limit)
        return {'O_kg_total': seed_kg, 'O_res': 0.0, 'fO2_shift_derived': 4.0, 'P_surf': 85.25}

    with (
        patch('proteus.outgas.calliope.equilibrium_atmosphere', solve),
        patch('proteus.outgas.calliope.equilibrium_atmosphere_authoritative_O', solve),
        patch('proteus.outgas.calliope.UpdateStatusfile') as status,
    ):
        try:
            run_outgassing({}, cfg, row, initial=True)
        finally:
            status.assert_not_called()
    assert calls == [
        ('user_constant', 2173, 100),
        ('user_constant', 2173, 1000),
        ('from_O_budget', 2173, 100),
        ('from_O_budget', 2173, 1000),
        ('from_O_budget', 1800, 100),
        ('from_O_budget', 1800, 1000),
    ]
    assert row['T_O_seed'] == 2173
    assert row['O_kg_total'] == row['O_kg_seed'] == seed_kg


@pytest.mark.physics_invariant
def test_a_species_returns_to_the_solve_with_its_element():
    """S below the mass threshold takes S2, SO2 and H2S out of the solve. When the threshold
    falls below the S mass they come back, except a species the config leaves out."""
    row = {'Time': 100.0} | {f'{s}_bar': 10.0 for s in vol_list}
    target = {e: (1e20 if e not in noble_gases else 0.0) for e in element_list} | {'S': 8e12}
    config = MagicMock()
    config.outgas.calliope.include_H2S = False

    absent = absent_elements(row, target, 9e12)
    guess = construct_guess(row, target, absent)
    assert absent == {'S'} and {guess[s] for s in ('S2', 'SO2', 'H2S')} == {0.0}
    assert not flag_included_volatiles(guess, absent, config)['SO2']
    row.update({f'{s}_bar': p for s, p in guess.items()})  # the pressures of that solve
    absent = absent_elements(row, target, 7e12)
    included = flag_included_volatiles(construct_guess(row, target, absent), absent, config)
    assert included['SO2'] and included['S2'] and not included['H2S']
    # An unreadable pressure is not taken for an absent species.
    assert np.isnan(construct_guess(row | {'SO2_bar': np.nan}, target, absent)['SO2'])


@pytest.mark.parametrize(
    ('gas', 'absent'),
    [('H2O', 'HCNS'), ('S2', 'HCNS'), ('SO2', 'HCN'), ('H2S', 'CN'), ('CH4', 'NS')],
)
def test_a_gas_that_calliope_always_solves_does_not_show_its_element(gas, absent):
    """H, C, N and S lie 1 % above the threshold, below the mass at which a left-out element
    returns. A last row with one gas shows its elements as solved, but H2O and S2 show none."""
    row = {f'{s}_bar': float(s == gas) for s in vol_list}
    target = dict.fromkeys('HCNSO', 1.01e12)
    assert absent_elements(row, target, 1.0e12) == set(absent)
    assert absent_elements(row, target, 1.02e12) == set('HCNS')  # below the threshold itself


@pytest.mark.parametrize(
    ('m_atm', 'factor'),
    [(0.0, 1.0), (10.0, 1.0), (1.0e12, 1.0), (1.1e12, RETURN_FACTOR)],
)
def test_an_element_at_its_limit_is_absent(m_atm, factor):
    """H, C, N and S at exactly their limit are left out, as atmodeller and the desiccation
    check do, and take part one float above it. Without a gas in the row the limit is the
    threshold of 1e12 kg itself, unless the atmosphere is heavier than it."""
    row = {f'{s}_bar': 0.0 for s in vol_list} | {'M_atm': m_atm}
    limit = factor * 1.0e12
    above = np.nextafter(limit, np.inf)
    assert absent_elements(row, dict.fromkeys('HCNSO', limit), 1.0e12) == set('HCNS')
    assert absent_elements(row, dict.fromkeys('HCNSO', above), 1.0e12) == set()


@pytest.mark.parametrize(('p_stop', 'included'), [(1.0e-3, 1), (3.0, 0)])
def test_the_solve_takes_the_mass_threshold_of_a_thin_atmosphere(p_stop, included):
    """1e13 kg of S beside 7e15 kg of gas stays in the solve with a stop at 0.001 bar
    (threshold 7e12 kg) and is left out with the stop at 3 bar (1e16 kg). The absolute
    mass tolerance of CALLIOPE is mass_thresh in both cases."""
    config = _cold_start_config()
    config.outgas.mass_thresh = 1.0e16
    config.params.stop.escape.p_stop = p_stop
    row = dict(_surface_pressure_hf_row(), Time=1e3, M_atm=7e15, R_int=6.284777e6)
    row.update({f'{s}_bar': 1e-4 for s in vol_list}, gravity=10.091238)
    row.update({f'{e}_kg_total': 0.0 for e in element_list})
    row.update({f'{e}_kg_total': 2e16 for e in 'HCN'}, S_kg_total=1e13)
    with patch('proteus.outgas.calliope.equilibrium_atmosphere', return_value={}) as solve:
        calc_surface_pressures({'output': '/tmp/test'}, config, row)
    opts, kwargs = solve.call_args.args[1], solve.call_args.kwargs
    assert opts['SO2_included'] == opts['S2_included'] == included
    assert kwargs['p_guess']['S2'] == 1e-4 * included
    assert opts['CO2_included'] == 1 and kwargs['atol'] == config.outgas.mass_thresh
