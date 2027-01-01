"""Unit tests of the oxygen budget with dissolved sulfide and nitride.

Sources under test: ``proteus.outgas.melt_oxygen``,
``proteus.outgas.calliope``, ``proteus.outgas.fo2_start``, ``proteus.outgas.wrapper`` and the mass
sums of ``proteus.interior_energetics.wrapper``, ``proteus.interior_struct`` and
``proteus.escape.wrapper``. A stand-in replaces the CALLIOPE solve.

Invariants: the budget ``O_kg_total - O_kg_from_silicate`` changes by escape only; the oxygen that
the silicate gave up counts once in the planet; ``O_kg_total`` is the O of the volatiles.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip('calliope')

from proteus.outgas import calliope as wrapper_calliope  # noqa: E402
from proteus.outgas import fo2_start, melt_oxygen  # noqa: E402
from proteus.outgas.common import expected_keys  # noqa: E402
from proteus.outgas.wrapper import (  # noqa: E402
    calc_target_elemental_inventories,
    run_desiccated,
    run_outgassing,
)
from proteus.utils.constants import element_list, gas_list, vol_list  # noqa: E402

from ._from_o_budget_helpers import _earth_hf_row, _make_from_o_budget_config  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# O that S(2-) and N(3-) replace [kg/kg]: 1 O per S, 1.5 O per N
O_PER_S, O_PER_N = 15.999 / 32.06, 1.5 * 15.999 / 14.007
S_MELT, N_MELT = 7.0e20, 6.0e18  # sulfide S and nitride N of the stand-in melt [kg]
GIVEN = O_PER_S * S_MELT + O_PER_N * N_MELT  # O from the silicate [kg]


def _config(law='sulfide_nitride', source='from_O_budget', O_mode='kg'):
    """The config of the budget tests with the setting ``law``; the seed is made at the start."""
    config = _make_from_o_budget_config()
    config.outgas.calliope.melt_oxygen = law
    config.outgas.prevent_desaturation = False
    config.outgas.h2_binodal = config.outgas.vapourise = False
    config.outgas.trap_mode = 'none'
    config.interior_struct.zalmoxis.global_miscibility = False
    config.interior_struct.module = 'spider'
    config.planet.fO2_source = source
    config.planet.elements.O_mode = O_mode
    config.planet.elements.O_seed_at = 'start'
    config.params.resume = False
    return config


def _row(O_kg=1.0e22, **extra):
    """Helpfile row before an outgassing call, all gas columns 0."""
    row = {k: 0.0 for k in expected_keys()} | _earth_hf_row(O_kg)
    return row | {'M_core': 1.94e24} | extra


class _Solver:
    """Stand-in for both CALLIOPE solves: the melt always holds S_MELT and N_MELT, a buffered solve
    puts 5e21 kg of O into the volatiles, and ``O_kg_total`` is the signed budget of CALLIOPE."""

    def __init__(self, off=0.0):
        self.targets, self.options, self.off = [], [], off

    def __call__(self, target, opts, **kwargs):
        self.targets.append(dict(target))
        self.options.append(dict(opts))
        out = {f'{s}_{k}': 0.0 for s in gas_list for k in ('bar', 'vmr', 'kg_atm', 'kg_liquid')}
        conserving = 'fO2_hint' in kwargs
        budget = target['O'] * (1.0 + self.off) if conserving else 5.0e21 - GIVEN
        out |= {
            'P_surf': 100.0,
            'M_atm': budget + GIVEN,
            'atm_kg_per_mol': 0.02,
            'O_res': 1.0e6,
        }
        out |= {'O_kg_total': budget, 'O_kg_from_silicate': GIVEN, 'N_kg_nitride': N_MELT}
        out |= {'O2_kg_atm': budget + GIVEN, 'O_kg_atm': budget + GIVEN, 'O_kg_liquid': 0.0}
        out |= {'S2_kg_liquid': S_MELT, 'S_kg_liquid': S_MELT, 'N2_kg_liquid': 1.2 * N_MELT}
        out |= {'S_ppmw_melt': 1.7e2, 'N_ppmw_melt': 2.0, 'S_ppmw_limit': 1.0e3}
        return out | {'N_ppmw_limit': 9.5e4, 'melt_overfull': 0, 'fO2_shift_derived': -1.0}


@pytest.fixture
def solver(monkeypatch):
    """The stand-in under both entry points of CALLIOPE."""
    chem = _Solver(off=3.0e-7)
    monkeypatch.setattr(wrapper_calliope, 'equilibrium_atmosphere', chem)
    monkeypatch.setattr(wrapper_calliope, 'equilibrium_atmosphere_authoritative_O', chem)
    return chem


@pytest.mark.physics_invariant
def test_the_budget_is_the_volatile_o_less_the_o_of_the_silicate():
    """A melt rich in S and N below a gas poor in H and C: 8e19 kg of O in the volatiles and
    2.2e22 kg from the silicate leave a budget below 0; a row without the columns keeps its O."""
    row = {'O_kg_total': 8.0e19, 'O_kg_from_silicate': 6.0e21 + 1.6e22}
    assert melt_oxygen.oxygen_budget(row) == pytest.approx(-2.192e22, rel=1e-6)
    assert melt_oxygen.oxygen_budget(row) < 0.0
    # Discrimination: the wrong sign gives +2.21e22
    assert (
        abs(melt_oxygen.oxygen_budget(row) - (row['O_kg_total'] + row['O_kg_from_silicate']))
        > 4e22
    )
    assert melt_oxygen.oxygen_budget({'O_kg_total': 3.0e21}) == pytest.approx(3.0e21, rel=1e-15)
    assert melt_oxygen.oxygen_budget({}) == pytest.approx(0.0, abs=0.0)


@pytest.mark.physics_invariant
def test_the_law_counts_1_o_per_s_and_3_o_per_2_n_and_only_with_calliope():
    """The 3 settings give 0, 1 O per S and also 1.5 O per N; another outgassing module has no
    such terms, whatever the CALLIOPE table of the config says."""
    config = _config('sulfide_nitride')
    assert melt_oxygen.oxygen_per_kg(config) == pytest.approx((O_PER_S, O_PER_N), rel=1e-4)
    # Discrimination: 1 O per N gives 1.142, and mol for kg gives 1 and 1.5
    assert abs(melt_oxygen.oxygen_per_kg(config)[1] - O_PER_N / 1.5) > 0.5
    assert melt_oxygen.oxygen_per_kg(_config('sulfide')) == pytest.approx(
        (O_PER_S, 0.0), rel=1e-4
    )
    assert melt_oxygen.oxygen_per_kg(_config('none')) == (0.0, 0.0)
    config.outgas.module = 'atmodeller'
    assert melt_oxygen.oxygen_per_kg(config) == (0.0, 0.0)


@pytest.mark.parametrize('law', ['none', 'sulfide', 'sulfide_nitride'])
def test_the_setting_reaches_calliope_and_an_old_calliope_is_refused(monkeypatch, law):
    """The options hold the setting. A CALLIOPE without the terms ignores the option without an
    error, so the run stops there, except with 'none'."""
    config, row = _config(law), _row()
    assert wrapper_calliope.construct_options({}, config, row)['melt_oxygen'] == law
    monkeypatch.setitem(__import__('sys').modules, 'calliope.melt_oxygen', None)
    if law == 'none':
        assert wrapper_calliope.construct_options({}, config, row)['melt_oxygen'] == 'none'
    else:
        with pytest.raises(RuntimeError, match='melt_oxygen'):
            wrapper_calliope.construct_options({}, config, row)
    config.outgas.module = 'atmodeller'
    assert wrapper_calliope.construct_options({}, config, row)['melt_oxygen'] == 'none'


@pytest.mark.physics_invariant
@pytest.mark.parametrize('O_kg', [1.0e22, 2.0e20], ids=['budget-above-0', 'budget-below-0'])
def test_a_solve_takes_the_budget_and_gives_back_the_volatile_o(solver, O_kg):
    """The target is the budget of the row, also below 0. After the solve the budget is the same
    to round-off, although the solver misses it by 3e-7, and the total is the O of the volatiles."""
    row = _row(O_kg, O_kg_from_silicate=0.6 * GIVEN)
    before = melt_oxygen.oxygen_budget(row)
    assert (before < 0.0) == (O_kg < 1.0e21)
    wrapper_calliope.calc_surface_pressures({}, _config(), row)
    assert solver.targets[-1]['O'] == pytest.approx(before, rel=1e-15)
    assert melt_oxygen.oxygen_budget(row) == pytest.approx(before, rel=1e-14, abs=1e-15 * GIVEN)
    assert row['O_kg_from_silicate'] == pytest.approx(GIVEN, rel=1e-15)
    assert row['O_kg_total'] == pytest.approx(O_kg + 0.4 * GIVEN, rel=1e-14)
    assert row['N_kg_nitride'] == pytest.approx(N_MELT, rel=1e-15)
    assert abs(solver.targets[-1]['O'] - O_kg) > 1e20  # the volatile O is not the target


@pytest.mark.physics_invariant
def test_a_solve_at_a_held_offset_adds_the_o_of_the_silicate(solver):
    """At a held fO2 the solver gives its signed budget; the row holds the 5e21 kg of O that the
    volatiles have, not the 4.6e21 kg of the budget."""
    row = _row()
    wrapper_calliope.calc_surface_pressures({}, _config(source='user_constant'), row)
    assert row['O_kg_total'] == pytest.approx(5.0e21, rel=1e-14)
    assert row['O_kg_total'] - row['O_kg_atm'] - row['O_kg_liquid'] == pytest.approx(
        0.0, abs=1e7
    )
    assert abs(5.0e21 - GIVEN - row['O_kg_total']) > 1e20


@pytest.mark.physics_invariant
def test_the_seed_stores_both_masses_and_a_reset_restores_them(solver):
    """The seed keeps the O of the volatiles and the O from the silicate. A reset of the
    element totals puts both back, so the next solve takes the budget of the seed; without a seed
    or with a budget of the user the second mass starts at 0."""
    config, row = _config(O_mode='ic_chemistry'), _row()
    run_outgassing({}, config, row, initial=True)
    assert row['O_kg_seed'] == pytest.approx(5.0e21, rel=1e-14)
    assert row['O_kg_seed_from_silicate'] == pytest.approx(GIVEN, rel=1e-14)
    row['O_kg_from_silicate'] *= 0.3  # as after a colder solve
    calc_target_elemental_inventories({}, config, row)
    assert melt_oxygen.oxygen_budget(row) == pytest.approx(5.0e21 - GIVEN, rel=1e-14)
    inventory = sum(row[f'{e}_kg_total'] for e in 'HCNSO')
    assert row['M_ele'] == pytest.approx(inventory - GIVEN, rel=1e-14)
    run_outgassing({}, config, row, initial=True)
    assert solver.targets[-1]['O'] == pytest.approx(5.0e21 - GIVEN, rel=1e-14)
    fo2_start.drop_seed(row)
    calc_target_elemental_inventories({}, config, row)
    assert row['O_kg_total'] == row['O_kg_from_silicate'] == 0.0
    user = _config(O_mode='kg')
    row['O_kg_from_silicate'] = GIVEN
    calc_target_elemental_inventories({}, user, row)
    assert melt_oxygen.oxygen_budget(row) == pytest.approx(
        user.planet.elements.O_budget, rel=1e-15
    )


@pytest.mark.physics_invariant
def test_the_reference_seed_conserves_the_budget_of_its_molten_copy(solver):
    """The seed at the reference temperature hands its budget, not its volatile O, to the check
    solve and to the solve of the start row."""
    config, row = _config(O_mode='ic_chemistry'), _row()
    config.planet.elements.O_seed_at, config.planet.elements.O_seed_T = 'reference', 2173.0
    config.outgas.fO2_shift_IW = -1.0
    run_outgassing({}, config, row, initial=True)
    assert [t['O'] for t in solver.targets[1:]] == pytest.approx(
        [5.0e21 - GIVEN] * 2, rel=1e-14
    )
    assert [o['T_magma'] for o in solver.options] == [2173.0, 2173.0, 1800.0]
    assert row['T_O_seed'] == config.planet.elements.O_seed_T
    assert row['O_kg_seed_from_silicate'] == pytest.approx(GIVEN, rel=1e-14)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('failing', [2173.0, 1800.0], ids=['check', 'start-row'])
def test_a_failed_reference_seed_leaves_no_oxygen_of_its_molten_copy(
    monkeypatch, tmp_path, failing
):
    """The molten copy takes 1.5 times the O of the start state from the silicate. When a later
    solve of the reference seed fails, the start state makes the seed and keeps its own O."""

    class Chem(_Solver):
        def __call__(self, target, opts, **kwargs):
            if 'fO2_hint' in kwargs and opts['T_magma'] == failing:
                raise RuntimeError('no solution')
            out = super().__call__(target, opts, **kwargs)
            if opts['T_magma'] > 2000.0:  # the molten copy
                for key in ('S2_kg_liquid', 'N2_kg_liquid', 'N_kg_nitride'):
                    out[key] *= 1.5
                out['O_kg_from_silicate'] *= 1.5
            return out

    chem = Chem()
    for name in ('equilibrium_atmosphere', 'equilibrium_atmosphere_authoritative_O'):
        monkeypatch.setattr(wrapper_calliope, name, chem)
    config, row = _config(O_mode='ic_chemistry'), _row()
    config.planet.elements.O_seed_at, config.planet.elements.O_seed_T = 'reference', 2173.0
    config.outgas.fO2_shift_IW = -1.0
    run_outgassing({'output': str(tmp_path)}, config, row, initial=True)
    assert row['T_O_seed'] == pytest.approx(1800.0, rel=1e-15)
    assert row['O_kg_seed'] == row['O_kg_total'] == pytest.approx(5.0e21, rel=1e-14)
    for key in ('O_kg_from_silicate', 'O_kg_seed_from_silicate'):
        assert row[key] == pytest.approx(GIVEN, rel=1e-14)


@pytest.mark.physics_invariant
def test_the_closure_warning_takes_the_o_scale_of_the_solver(caplog):
    """CALLIOPE accepts an O residual relative to the O from the silicate plus a budget above 0.
    For a budget near 0 the bound of the warning rests on the first part, so a residual that
    CALLIOPE accepts gives no warning, and one 20 times above its bound does."""
    config = _config(O_mode='ic_chemistry')
    config.outgas.solver_rtol = 1e-4
    row = {'O_kg_total': 1.0e21, 'O_kg_from_silicate': 1.0e21, 'fO2_shift_uncertainty': 0.0}
    row |= {'Time': 1.0, 'fO2_shift_IW_derived': -1.0}
    for res, count in ((9.0e17, 0), (2.0e18, 1)):
        caplog.clear()
        with caplog.at_level('WARNING'):
            fo2_start.check_conserving_call(
                config, row | {'O_res': res}, initial=False, prev_uncertainty=0.0, O_budget=0.0
            )
        warnings = [r for r in caplog.records if 'O closure' in r.message]
        assert len(warnings) == count, res
        if count:
            assert warnings[0].args == pytest.approx((res, 1.0e18), rel=1e-14)


@pytest.mark.physics_invariant
def test_the_planet_counts_the_o_of_the_silicate_once():
    """The rock mass still holds the O that sulfide and nitride replaced, so the element mass, the
    escape baseline and the structure target leave it out: with and without the terms, the planet
    and the interior keep their mass."""
    from proteus.escape.wrapper import readable_total
    from proteus.interior_energetics.wrapper import update_planet_mass
    from proteus.interior_struct.dummy import inventory_mass
    from proteus.interior_struct.zalmoxis import _structure_target_masses

    plain = _row(6.0e21, M_int=5.9e24)
    terms = plain | {'O_kg_total': 6.0e21 + GIVEN, 'O_kg_from_silicate': GIVEN}
    for row in (plain, terms):
        for e in 'HCNSO':
            row[f'{e}_kg_atm'] = 0.7 * row[f'{e}_kg_total']
    terms['O_kg_atm'] = plain['O_kg_atm'] + GIVEN
    config = _config()
    config.planet.mass_tot = 1.0
    config.interior_struct.zalmoxis.dry_mantle = True
    masses = []
    for row in (plain, terms):
        update_planet_mass(row)
        masses.append((row['M_ele'], row['M_planet'], readable_total(row), inventory_mass(row)))
        masses[-1] += _structure_target_masses(config, row)[1:3]
    assert masses[1] == pytest.approx(masses[0], rel=1e-14)
    assert GIVEN > 1e-2 * masses[0][0]  # counted 2 times it would show
    # An O inventory that each solve derives is not kept, so neither is its part of the silicate
    config.planet.fO2_source = 'user_constant'
    _, volatiles, kept, _ = _structure_target_masses(config, terms)
    assert kept == pytest.approx(sum(terms[f'{e}_kg_total'] for e in 'HCNS'), rel=1e-14)
    assert volatiles == pytest.approx(masses[0][-2], rel=1e-14)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('melt', ['mixed', 'nitride'])
def test_a_wet_interior_loses_the_o_that_it_gives_to_the_gas(melt):
    """A wet structure holds what is in the mantle, so its target is the planet less the gas, and
    the O of the silicate that is in the gas is not in it. The dissolved mass is then net of
    that O. It is below 0 for a melt with nitride alone, which holds 14 kg of N for 24 kg of O
    that left, and the planet still keeps its mass."""
    from proteus.interior_energetics.wrapper import update_planet_mass
    from proteus.interior_struct.zalmoxis import _structure_target_masses
    from proteus.utils.constants import M_earth

    if melt == 'mixed':
        row = _row(6.0e21 + GIVEN, O_kg_from_silicate=GIVEN)
        for e in 'HCNSO':
            row[f'{e}_kg_atm'] = 0.7 * row[f'{e}_kg_total']
    else:
        row = {f'{e}_kg_{r}': 0.0 for e in element_list for r in ('atm', 'total')}
        row |= {'N_kg_total': 1.4e21, 'O_kg_total': 2.4e21, 'O_kg_atm': 2.4e21}
        row['O_kg_from_silicate'] = 2.4e21
    config = _config()
    config.planet.mass_tot = 1.0
    config.interior_struct.zalmoxis.dry_mantle = False
    planet, gas, kept, net = _structure_target_masses(config, row)
    atmosphere = sum(row[f'{e}_kg_atm'] for e in 'HCNSO')
    assert gas == kept == pytest.approx(atmosphere, rel=1e-14)
    dissolved = sum(row[f'{e}_kg_total'] - row[f'{e}_kg_atm'] for e in 'HCNSO')
    assert net == pytest.approx(dissolved - row['O_kg_from_silicate'], rel=1e-12)
    assert (net < 0.0) == (melt == 'nitride')
    row |= {'M_int': planet - gas, 'M_dissolved_target': net}
    update_planet_mass(row)
    assert row['M_planet'] == pytest.approx(M_earth, rel=1e-14)


@pytest.mark.physics_invariant
def test_escape_leaves_o_that_the_melt_supplies_again():
    """O of a very reduced gas is below the mass threshold while the melt holds 1e4 times more
    behind its sulfide. The floor would delete it at each step and the melt would give it again,
    so O keeps what escape leaves; with a melt without such O the floor empties it."""
    from proteus.escape.wrapper import calc_new_elements

    row = {f'{e}_kg_{r}': 0.0 for e in element_list for r in ('atm', 'total')}
    row |= {'H_kg_atm': 1.0e20, 'H_kg_total': 1.0e20, 'O_kg_atm': 4.0e15, 'O_kg_total': 4.0e15}
    row['O_kg_from_silicate'] = 1.0e20
    kwargs = {'min_thresh': 1.0e16, 'esc_mass': 1.0e17, 'floor': True, 'config': _config()}
    parts = {}
    left = calc_new_elements(row, 1.0, 'outgas', parts=parts, **kwargs)
    assert left['O'] == pytest.approx(4.0e15 * (1.0 - 1.0e17 / 1.00004e20), rel=1e-12)
    assert parts['O'][1] == 0.0
    row['O_kg_from_silicate'] = 1.0e15
    assert calc_new_elements(row, 1.0, 'outgas', parts=parts, **kwargs)['O'] == 0.0
    assert parts['O'][1] > 0.99 * 4.0e15


@pytest.mark.physics_invariant
@pytest.mark.parametrize('trap_mode', ['none', 'front'])
def test_a_desiccated_row_books_the_net_mass(trap_mode):
    """Desiccation empties the gas and, without trapping, the melt with its sulfide, nitride and
    their O; the mass it books is the drop of the element mass that counts this O once. With
    trapping the melt stays with its O."""
    config = _config()
    config.outgas.trap_mode = trap_mode
    row = _row(0.0, O_kg_from_silicate=GIVEN, N_kg_nitride=N_MELT, M_desiccated=0.0)
    row |= {'S_kg_liquid': S_MELT, 'S2_kg_liquid': S_MELT, 'S_kg_total': S_MELT + 1e15}
    row |= {'N_kg_liquid': N_MELT, 'N2_kg_liquid': N_MELT, 'N_kg_total': N_MELT + 1e15}
    row |= {'H_kg_total': 1e15, 'C_kg_total': 0.0, 'O_kg_total': 5e14, 'O_kg_atm': 5e14}
    row |= {'S_kg_atm': 1e15, 'N_kg_atm': 1e15, 'H_kg_atm': 1e15}
    row |= {'S2_kg_total': S_MELT, 'N2_kg_total': N_MELT}
    run_desiccated({}, config, row, False)
    kept = trap_mode == 'front'
    assert row['O_kg_from_silicate'] == pytest.approx(GIVEN if kept else 0.0, rel=1e-15)
    assert row['N_kg_nitride'] == pytest.approx(N_MELT if kept else 0.0, rel=1e-15)
    held = 0.0 if kept else S_MELT + N_MELT - GIVEN
    assert row['M_desiccated'] == pytest.approx(3.5e15 + held, rel=1e-9)
    assert row['O_kg_total'] == 0.0


@pytest.mark.parametrize('left', [1.0, 0.25])
def test_a_desiccated_row_keeps_the_nitride_of_its_melt_with_each_setting(left):
    """The nitride column describes the melt also where no O is counted for it."""
    config = _config('none')
    config.outgas.trap_mode = 'front'
    row = _row(0.0, N_kg_nitride=N_MELT, N_kg_liquid=1.5 * N_MELT, N2_kg_liquid=1.5 * N_MELT)
    row |= {'N_kg_total': 1.5 * left * N_MELT, 'N2_kg_total': 1.5 * left * N_MELT}
    run_desiccated({}, config, row, False)
    assert row['N2_kg_liquid'] == pytest.approx(1.5 * left * N_MELT, rel=1e-12)
    assert row['N_kg_nitride'] == pytest.approx(left * N_MELT, rel=1e-12)
    assert row['O_kg_from_silicate'] == 0.0


@pytest.mark.parametrize('trap_mode', ['none', 'front'])
@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf')])
def test_a_desiccated_row_keeps_no_nitride_that_is_not_finite(trap_mode, bad):
    """Desiccation reads a mass that is not finite as 0, as for the other masses of the melt."""
    config = _config()
    config.outgas.trap_mode = trap_mode
    row = _row(0.0, O_kg_from_silicate=GIVEN, N_kg_nitride=bad)
    row |= {'S2_kg_liquid': S_MELT, 'S2_kg_total': S_MELT, 'S_kg_total': S_MELT}
    row |= {'N2_kg_liquid': N_MELT, 'N2_kg_total': N_MELT, 'N_kg_total': N_MELT}
    run_desiccated({}, config, row, False)
    kept = O_PER_S * S_MELT if trap_mode == 'front' else 0.0
    assert row['N_kg_nitride'] == 0.0
    assert row['O_kg_from_silicate'] == pytest.approx(kept, rel=1e-14)


RECORD = 'config_version = "3.4"\n[outgas]\nmodule = "calliope"\n[outgas.calliope]\n'


def _stored_run(folder, law, record, dry=False):
    """Folder of a run with the setting ``law``: its record and its rows, first and last without S and N."""
    import pandas as pd

    per_s = 0.0 if law == 'none' else O_PER_S
    per_n = O_PER_N if law == 'sulfide_nitride' else 0.0
    rows = []
    for time, held in enumerate((0.0,) if dry else (0.0, 1.0, 0.4, 0.0)):
        row = {'S2_kg_liquid': S_MELT * held, 'N2_kg_liquid': 1.2 * N_MELT * held}
        row |= {'N_kg_nitride': N_MELT * held, 'Time': float(time)}
        rows.append(row | {'O_kg_from_silicate': held * (per_s * S_MELT + per_n * N_MELT)})
    pd.DataFrame(rows).to_csv(folder / 'runtime_helpfile.csv', sep='\t', index=False)
    if record is not None:
        (folder / 'init_coupler.toml').write_text(record)


@pytest.mark.parametrize(
    ('stored', 'requested', 'refused'),
    [
        ('sulfide_nitride', 'sulfide_nitride', None),
        ('none', 'none', None),
        (None, 'none', None),
        (None, 'sulfide_nitride', 'none'),
        ('sulfide', 'sulfide_nitride', 'sulfide'),
        ('sulfide_nitride', 'none', 'sulfide_nitride'),
        (3, 'sulfide', 'none'),
    ],
)
def test_a_resume_keeps_the_setting_of_the_run(tmp_path, stored, requested, refused):
    """The O columns of a run rest on 1 setting. A record without the key is a run without the
    terms. The error names the setting that continues the run."""
    line = '' if stored is None else f'melt_oxygen = {stored!r}\n'
    law = stored if isinstance(stored, str) else 'none'
    _stored_run(tmp_path, law, RECORD + line)
    config = _config(requested)
    if refused is None:
        fo2_start.check_resume_melt_oxygen(config, tmp_path)
        assert (tmp_path / 'init_coupler.toml').read_text() == RECORD + line
        return
    with pytest.raises(ValueError, match=f'melt_oxygen = "{refused}"'):
        fo2_start.check_resume_melt_oxygen(config, tmp_path)
    config.outgas.module = 'atmodeller'  # no terms there
    if refused == 'none':
        fo2_start.check_resume_melt_oxygen(config, tmp_path)


@pytest.mark.parametrize('law', ['none', 'sulfide', 'sulfide_nitride'])
@pytest.mark.parametrize(
    'record',
    [None, 'outgas = [', RECORD, RECORD + 'melt_oxygen = "sulf"\n', 'config_version = "3.4"\n'],
    ids=['absent', 'unreadable', 'cut-before-the-key', 'cut-value', 'cut-before-the-table'],
)
def test_a_damaged_record_leaves_the_choice_to_the_rows(tmp_path, record, law):
    """The rows of a run show its setting: the O from the silicate is that of their S and nitride.
    The setting that fits them continues the run, and each other one is refused with its name."""
    _stored_run(tmp_path, law, record)
    for requested in ('none', 'sulfide', 'sulfide_nitride'):
        if requested == law:
            fo2_start.check_resume_melt_oxygen(_config(requested), tmp_path)
            continue
        with pytest.raises(ValueError, match=f'melt_oxygen = "{law}"') as error:
            fo2_start.check_resume_melt_oxygen(_config(requested), tmp_path)
        assert f'set melt_oxygen = "{requested}"' not in str(error.value)


def test_a_resume_names_each_setting_that_fits_the_rows(tmp_path):
    """Rows with S and no nitride in the melt fit both settings with the O of the sulfide, here
    to half of the tolerance."""
    import pandas as pd

    row = {'S2_kg_liquid': S_MELT, 'O_kg_from_silicate': O_PER_S * S_MELT * (1 + 5e-10)}
    path = tmp_path / 'runtime_helpfile.csv'
    pd.DataFrame([row]).to_csv(path, sep='\t', index=False)
    assert melt_oxygen.settings_of_rows([row]) == ['sulfide', 'sulfide_nitride']
    for requested in ('sulfide', 'sulfide_nitride'):
        fo2_start.check_resume_melt_oxygen(_config(requested), tmp_path)
    with pytest.raises(ValueError, match='"sulfide" or "sulfide_nitride"'):
        fo2_start.check_resume_melt_oxygen(_config('none'), tmp_path)


@pytest.mark.parametrize('record', [RECORD, None], ids=['no-key', 'absent'])
def test_rows_without_the_oxygen_column_continue_with_none(tmp_path, record):
    """A helpfile without ``O_kg_from_silicate`` is a run without the terms, also where the melt
    holds N alone, whose nitride the rows cannot show."""
    import pandas as pd

    _stored_run(tmp_path, 'none', record)
    row = {'S2_kg_liquid': 0.0, 'N2_kg_liquid': N_MELT, 'Time': 1.0}
    pd.DataFrame([row]).to_csv(tmp_path / 'runtime_helpfile.csv', sep='\t', index=False)
    fo2_start.check_resume_melt_oxygen(_config('none'), tmp_path)
    for requested in ('sulfide', 'sulfide_nitride'):
        with pytest.raises(ValueError, match='set melt_oxygen = "none"') as error:
            fo2_start.check_resume_melt_oxygen(_config(requested), tmp_path)
        assert '"sulfide" or' not in str(error.value)


def test_a_damaged_record_and_rows_of_no_setting_stop_the_resume(tmp_path):
    """Rows without S and N in the mantle fit each setting. Rows that fit none have no advice,
    also where the O is off by 1.5 times the tolerance."""
    import pandas as pd

    _stored_run(tmp_path, 'none', None, dry=True)
    for requested in ('none', 'sulfide', 'sulfide_nitride'):
        fo2_start.check_resume_melt_oxygen(_config(requested), tmp_path)
    path = tmp_path / 'runtime_helpfile.csv'
    for bad in (1.0e21, float('nan'), O_PER_S * S_MELT * (1 + 1.5e-9)):
        row = {'S2_kg_liquid': S_MELT, 'O_kg_from_silicate': bad}
        pd.DataFrame([row]).to_csv(path, sep='\t', index=False)
        for requested in ('none', 'sulfide_nitride'):
            with pytest.raises(ValueError, match='Start a new run') as error:
                fo2_start.check_resume_melt_oxygen(_config(requested), tmp_path)
            assert 'set melt_oxygen' not in str(error.value)


def test_a_resume_outside_the_start_mode_drops_both_seed_masses():
    """A resume with a budget in kg follows its last row, so no seed column stays behind."""
    import pandas as pd

    rows = pd.DataFrame(
        [{'O_kg_seed': 5e21, 'T_O_seed': 2173.0, 'O_kg_seed_from_silicate': GIVEN, 'Time': t}
         for t in (0.0, 1.0)]
    )  # fmt: skip
    fo2_start.restore_seed(_config(O_mode='kg'), rows)
    assert rows.loc[1, list(fo2_start.SEED_COLUMNS)].tolist() == [0.0, 0.0, 0.0]
    assert rows.loc[0, 'O_kg_seed_from_silicate'] == pytest.approx(GIVEN, rel=1e-15)


def test_the_new_columns_are_in_the_schema_and_an_older_run_reads_them_as_0(tmp_path):
    """Every column of the terms has its place in the helpfile; a file of a run without them
    resumes with zeros, which is what the setting 'none' writes."""
    from proteus.utils.coupler import GetHelpfileKeys, ReadHelpfileFromCSV, ZeroHelpfileRow

    new = ['O_kg_from_silicate', 'O_kg_from_silicate_trapped', 'O_kg_seed_from_silicate']
    new += ['N_kg_nitride', 'N_kg_nitride_trapped', 'melt_overfull']
    new += [f'{e}_ppmw_{k}' for e in 'SN' for k in ('melt', 'limit')]
    assert set(new) <= set(GetHelpfileKeys())
    import pandas as pd

    old = pd.DataFrame([ZeroHelpfileRow() | {'O_kg_total': 3e21}]).drop(columns=new)
    old.to_csv(tmp_path / 'runtime_helpfile.csv', sep='\t', index=False)
    read = ReadHelpfileFromCSV(str(tmp_path))
    assert (read[new] == 0.0).all(axis=None)
    assert melt_oxygen.oxygen_budget(read.iloc[0].to_dict()) == pytest.approx(3e21, rel=1e-12)


def test_the_config_refuses_an_unknown_setting_and_the_lid_seal():
    """The setting takes 3 names, and its default counts both terms. The lid seal moves sulfur and
    nitrogen without a chemistry solve, so it runs without the terms only."""
    from proteus.config._config import lid_seal_requirements
    from proteus.config._outgas import Calliope

    assert Calliope().melt_oxygen == 'sulfide_nitride'
    assert Calliope(melt_oxygen='sulfide').melt_oxygen == 'sulfide'
    for bad in ('nitride', '', None, True, 1.0):
        with pytest.raises(ValueError, match='melt_oxygen'):
            Calliope(melt_oxygen=bad)
    config = SimpleNamespace(
        outgas=SimpleNamespace(
            lid_seal=SimpleNamespace(enabled=True), trap_mode='none', vapourise=False,
            module='calliope', calliope=Calliope(),
        ),
        interior_energetics=SimpleNamespace(module='aragog'),
        params=SimpleNamespace(
            stop=SimpleNamespace(solid=SimpleNamespace(freeze_volatiles=False))
        ),
        escape=SimpleNamespace(effective_reservoir='outgas'),
        interior_struct=SimpleNamespace(module='spider'),
    )  # fmt: skip
    with pytest.raises(ValueError, match='melt_oxygen'):
        lid_seal_requirements(config, None, None)
    config = copy.deepcopy(config)
    config.outgas.calliope.melt_oxygen = 'none'
    assert lid_seal_requirements(config, None, None) is None


@pytest.mark.physics_invariant
def test_without_the_terms_a_solve_leaves_the_row_of_before(monkeypatch):
    """With 'none' CALLIOPE gives 0 for both masses; the O target and the O total are then the
    same numbers, bit for bit, as without the columns."""
    chem = _Solver()
    monkeypatch.setitem(globals(), 'GIVEN', 0.0)
    config = _config('none')
    oxygen = 3.3e21
    row = _row(oxygen)
    with patch.object(wrapper_calliope, 'equilibrium_atmosphere_authoritative_O', chem):
        wrapper_calliope.calc_surface_pressures({}, config, row)
    assert chem.targets[0]['O'] == row['O_kg_total'] == oxygen
    assert row['O_kg_from_silicate'] == 0.0
    assert set(vol_list) <= {k.split('_')[0] for k in row}


def _mantle_row(**extra):
    """Row whose melt and solid hold S and nitride N with the O that they set free."""
    row = {'S2_kg_liquid': S_MELT, 'S2_kg_trapped': 0.5 * S_MELT, 'N_kg_nitride': N_MELT}
    row |= {'N2_kg_liquid': 1.2 * N_MELT, 'N2_kg_trapped': N_MELT}
    row['N_kg_nitride_trapped'] = 0.2 * N_MELT
    per_s, per_n = melt_oxygen.oxygen_per_kg(_config())
    row['O_kg_from_silicate_trapped'] = 0.5 * per_s * S_MELT + 0.2 * per_n * N_MELT
    row['O_kg_from_silicate'] = 1.5 * per_s * S_MELT + 1.2 * per_n * N_MELT
    return row | extra


@pytest.mark.physics_invariant
def test_every_row_holds_the_silicate_o_of_its_own_sulfur_and_nitrogen():
    """The run stops on a row whose O from the silicate is not that of its dissolved and trapped
    S and nitride N: a relative error of 1e-8, a trapped part of its own, a nitride above its N2
    or a mass that is not finite. A run without the terms has no such O."""
    check, config, good = melt_oxygen.assert_silicate_oxygen, _config(), _mantle_row()
    check(config, good)
    check(_config('none'), _row())
    per_s, per_n = melt_oxygen.oxygen_per_kg(config)
    whole, part = good['O_kg_from_silicate'], good['O_kg_from_silicate_trapped']
    faults = {
        'off by 1e-8': {'O_kg_from_silicate': whole * (1.0 + 1e-8)},
        'S only': {'O_kg_from_silicate': 1.5 * per_s * S_MELT},
        '1 O per N': {'O_kg_from_silicate': whole - 0.4 * per_n * N_MELT},
        'trap without its O': {'O_kg_from_silicate_trapped': 0.0},
        'trapped nitride left out': {'O_kg_from_silicate_trapped': 0.5 * per_s * S_MELT},
        'trapped part too large': {'O_kg_from_silicate_trapped': part * (1.0 + 1e-8)},
        'below 0': {'N_kg_nitride': -N_MELT},
        'nitride above its N2': {'N2_kg_liquid': 0.9 * N_MELT},
        'not finite': {'O_kg_from_silicate': float('nan')},
    }
    # a full return can leave the round-off of the whole nitride beside a trapped N2 of 0
    back = {'S2_kg_trapped': 0.0, 'N2_kg_trapped': 0.0, 'O_kg_from_silicate_trapped': 0.0}
    back |= {'O_kg_from_silicate': whole - part}
    check(config, good | back | {'N_kg_nitride_trapped': 1e-15 * N_MELT})
    # a gas-only planet can keep 0.9 kg of S or nitride in a column, and no more than 1 kg
    empty = dict.fromkeys(good, 0.0)
    for column, per_kg in (('S2_kg_liquid', per_s), ('N_kg_nitride', per_n)):
        check(config, empty | {column: 0.9 / max(per_kg, 1.0)})
        faults[f'{column} without its O'] = empty | {column: 1.1 / min(per_kg, 1.0)}
    faults['nitride without N2'] = empty | {
        'N_kg_nitride': 1.1,
        'O_kg_from_silicate': 1.1 * per_n,
    }
    for name, fault in faults.items():
        with pytest.raises(RuntimeError, match='silicate'):
            check(config, good | fault)
            pytest.fail(name)
    with pytest.raises(RuntimeError, match='silicate'):
        check(_config('none'), good)


@pytest.mark.physics_invariant
def test_the_o_closure_takes_the_scale_that_the_solver_balances():
    """CALLIOPE balances O to its tolerance times the O that silicate and volatiles exchange. For
    2.2e22 kg from the silicate and 8e19 kg in the volatiles, a residual of 1e18 kg is inside a
    tolerance of 1e-4 and 3e18 kg is not. Trapped O is no part of a solve."""
    from proteus.utils.coupler import assert_mass_conservation

    row = _row(8.0e19) | {f'{e}_kg_{r}': 0.0 for e in 'HCNSO' for r in ('atm', 'liquid')}
    row |= {'M_planet': 5e24, 'O_kg_from_silicate': 2.2e22}
    row |= {f'{e}_kg_atm': row[f'{e}_kg_total'] for e in 'HCNS'}

    def check(miss, **extra):
        kwargs = {'check_element_closure': True, 'closure_rtol': 1e-4}
        assert_mass_conservation(row | {'O_kg_atm': 8.0e19 - miss} | extra, **kwargs)

    check(1.0e18)
    for miss, extra in (
        (3.0e18, {}),
        (1.0e18, {'O_kg_from_silicate': 0.0}),
        (1.0e18, {'O_kg_from_silicate_trapped': 2.0e22}),
    ):
        with pytest.raises(RuntimeError, match='closure failed for O') as error:
            check(miss, **extra)
        assert f'atm={8.0e19 - miss:.3e}' in str(error.value)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'melt, O_kg, dilute, stops',
    [
        (0.0, 0.5 * GIVEN, False, True),
        (0.0, 2.0 * GIVEN, False, False),
        (0.7, 1.0e20, True, True),
        (0.7, 0.5 * GIVEN, False, False),
    ],
    ids=['no-melt-no-o', 'no-melt-with-o', 'melt-below-its-limit', 'melt'],
)
def test_a_budget_that_no_state_holds_stops_with_its_cause(
    solver, tmp_path, melt, O_kg, dilute, stops
):
    """S and N without melt need their O back; a budget below the reach of the melt has no state.

    The lowest budget is 0 kg without melt, and the O of all S and N of the planet with melt.
    """
    # the third case has less S and N than the O that its melt gave up
    few = {'S_kg_total': 1.0e19, 'N_kg_total': 1.0e19} if dilute else {}
    row = _row(O_kg, O_kg_from_silicate=GIVEN, Phi_global=melt, **few)
    config = _config()
    if not stops:
        wrapper_calliope.calc_surface_pressures({'output': str(tmp_path)}, config, row)
        assert solver.targets[0]['O'] == pytest.approx(O_kg - GIVEN, rel=1e-14)
        assert row['O_kg_total'] == pytest.approx(O_kg, rel=1e-14)
        return
    cause = 'no melt' if melt == 0.0 else 'all S and N'
    with pytest.raises(RuntimeError, match=f'{cause}.*melt_oxygen'):
        wrapper_calliope.calc_surface_pressures({'output': str(tmp_path)}, config, row)
    assert not solver.targets  # the solver was not asked


@pytest.mark.physics_invariant
def test_no_row_holds_less_than_0_kg_of_oxygen(solver, tmp_path):
    """CALLIOPE accepts an error of its O balance that can exceed the O of a gas poor in it.
    Volatiles with less than 0 kg of O stop the run, before the solve where all S and N in the
    melt cannot hold the budget, and after it where the melt that was found cannot."""
    config, row = _config(), _row(0.0, Phi_global=0.7)
    config.outgas.solver_rtol = 1e-4
    lowest = O_PER_S * row['S_kg_total'] + O_PER_N * row['N_kg_total']
    for budget, cause, calls in (
        (-lowest * (1.0 + 0.5e-4), 'all S and N', 0),
        (-GIVEN * (1.0 + 0.5e-4), 'solver_rtol', 1),
        (-GIVEN * (1.0 - 0.5e-4), None, 1),
    ):
        solver.targets.clear()
        trial = row | {'O_kg_from_silicate': -budget}
        if cause:
            with pytest.raises(melt_oxygen.OxygenShortfall, match=f'kg of O.*{cause}|{cause}'):
                wrapper_calliope.calc_surface_pressures(
                    {'output': str(tmp_path)}, config, trial
                )
        else:
            wrapper_calliope.calc_surface_pressures({'output': str(tmp_path)}, config, trial)
            assert trial['O_kg_total'] == pytest.approx(0.5e-4 * GIVEN, rel=1e-9)
        assert len(solver.targets) == calls


def _layer_step(tmp_path, oxygen):
    """Make a layer with trapped melt and no ocean above it."""
    from proteus.proteus import Proteus

    p = object.__new__(Proteus)
    p.config = _config()
    p.config.outgas.trap_mode = 'layers'
    p.config.outgas.lid_seal.enabled = False
    p.config.outgas.spherical_mass = False
    p.config.params.stop.solid.freeze_volatiles = False
    p.config.escape.effective_reservoir = 'bulk'
    p.init_stage = p.desiccated = p.crystallized = p.lid_sealed = False
    p.directories = {'output': str(tmp_path)}
    p.interior_o = SimpleNamespace(dt=10.0, escape_dt_limit=float('inf'))
    p.hf_row = _row(
        oxygen,
        O_kg_from_silicate=GIVEN,
        S2_kg_liquid=S_MELT,
        N_kg_nitride=N_MELT,
        N2_kg_liquid=N_MELT,
        trap_Phi_ocean=0.0,
        trap_n_mush=3.0,
        Phi_global=0.03,
        fO2_shift_IW_derived=-4.5,
        gas_melt_exchange_ended=0.0,
        O2_kg_atm=oxygen,
        M_atm=oxygen,
        P_surf=10.0,
        P_vol=10.0,
        O_res=2.5e9,
        outgas_converged=1.0,
    )
    return p


@pytest.mark.physics_invariant
@pytest.mark.parametrize('negative', [True, False], ids=['negative-budget', 'no-offset'])
def test_exchange_ends_only_after_the_ocean_loses_its_oxygen_solution(tmp_path, negative):
    """Keep the gas and dissolved inventory [kg] until new ocean melt permits exchange."""
    from calliope.solve import NoOffsetHoldsO

    oxygen = GIVEN * (0.75 if negative else 2.0)
    p = _layer_step(tmp_path, oxygen)
    row = p.hf_row
    target = 'proteus.outgas.calliope.equilibrium_atmosphere_authoritative_O'
    with (
        patch.object(p, '_close_outgassing') as close,
        patch('proteus.outgas.calliope.UpdateStatusfile') as status,
        patch(target, side_effect=NoOffsetHoldsO('no offset')) as solve,
    ):
        p._run_outgassing()
        assert solve.call_count == int(not negative)
        status.assert_not_called()
        close.assert_called_once_with(False)
        assert row['gas_melt_exchange_ended'] == 1
        assert row['outgas_called'] == row['outgas_converged'] == 0
        assert row['O_res'] == pytest.approx(2.5e9)
        assert row['fO2_shift_IW_derived'] == pytest.approx(-4.5)
        assert row['M_atm'] == row['O2_kg_atm'] == oxygen
        assert row['S2_kg_liquid'] == S_MELT
        assert row['Phi_global'] == pytest.approx(0.03)

        row['trap_Phi_ocean'] = 0.02
        solve.side_effect = _Solver()
        p._run_outgassing()
        assert row['gas_melt_exchange_ended'] == 0
        assert row['outgas_called'] == 1
        assert row['fO2_shift_IW_derived'] == pytest.approx(-1)
        assert solve.call_args.args[1]['Phi_global'] == pytest.approx(0.02)
        assert melt_oxygen.oxygen_budget(row) == pytest.approx(oxygen - GIVEN, rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'mode, ocean, mush, other_error',
    [
        ('layers', 0.0, 3, True),
        ('front', 0.0, 3, False),
        ('layers', 0.0, 0, False),
        ('layers', 1e-12, 3, False),
    ],
)
def test_a_failed_solve_or_an_ocean_with_melt_stops_the_run(
    tmp_path, mode, ocean, mush, other_error
):
    """Only a successful search of the whole offset range can rule out a gas state."""
    from calliope.solve import NoOffsetHoldsO

    p = _layer_step(tmp_path, 2.0 * GIVEN)
    p.config.outgas.trap_mode = mode
    p.hf_row.update(trap_Phi_ocean=ocean, trap_n_mush=mush)
    error = RuntimeError if other_error else NoOffsetHoldsO
    with (
        patch('proteus.outgas.calliope.UpdateStatusfile') as status,
        patch(
            'proteus.outgas.calliope.equilibrium_atmosphere_authoritative_O',
            side_effect=error('no offset'),
        ),
        pytest.raises(error, match='no offset'),
    ):
        p._run_outgassing()
    status.assert_called_once_with(p.directories, 27)
    assert p.hf_row['gas_melt_exchange_ended'] == 0
    assert p.hf_row['Phi_global'] == pytest.approx(0.03)


@pytest.mark.parametrize('saved', [None, 0, 1])
def test_escape_reads_the_exchange_mark_on_resume(tmp_path, saved):
    """Only a row with an explicit end of exchange draws escape from the gas alone."""
    import pandas as pd

    from proteus.utils.coupler import ReadHelpfileFromCSV, ZeroHelpfileRow

    p = _layer_step(tmp_path, 2.0 * GIVEN)
    row = ZeroHelpfileRow()
    key = 'gas_melt_exchange_ended'
    if saved is None:
        del row[key]
    else:
        row[key] = saved
    pd.DataFrame([row]).to_csv(tmp_path / 'runtime_helpfile.csv', sep='\t', index=False)
    p.hf_row = ReadHelpfileFromCSV(str(tmp_path)).iloc[-1].to_dict()
    assert p.hf_row[key] == (saved or 0)
    p.loops = {'total': 5, 'init_loops': 2}
    p.escape_energy_warned = True
    p.atmos_o = None
    with patch('proteus.escape.wrapper.run_escape') as escape:
        assert p._run_escape_step()
    escape.assert_called_once()
    assert escape.call_args.kwargs['atmosphere_only'] is bool(saved)
    assert (p._escape_start is None) is bool(saved)


@pytest.mark.parametrize(
    'ocean, mush, phi, ended',
    [(0.02, 3.0, 0.03, False), (0.0, 3.0, 0.03, True), (0.0, 0.0, 0.008, True)],
    ids=['ocean', 'mush', 'pore-melt-of-solid-nodes'],
)
def test_escape_and_chemistry_agree_on_the_end_of_exchange(tmp_path, ocean, mush, phi, ended):
    """A marked row stays closed until a layer step writes ocean melt, also once the last mush
    node is solid with a little melt in its pores. Escape then takes the gas alone, and the
    chemistry of the same step asks for no solve."""
    p = _layer_step(tmp_path, 0.5 * GIVEN)
    p.hf_row.update(gas_melt_exchange_ended=1.0, Phi_global=phi)
    p.hf_row.update(trap_Phi_ocean=ocean, trap_n_mush=mush)
    p.loops = {'total': 5, 'init_loops': 2}
    p.escape_energy_warned = True
    p.atmos_o = None
    target = 'proteus.outgas.calliope.equilibrium_atmosphere_authoritative_O'
    with (
        patch('proteus.escape.wrapper.run_escape') as escape,
        patch.object(p, '_close_outgassing'),
        patch(target, side_effect=_Solver()) as solve,
    ):
        assert p._run_escape_step()
        p._run_outgassing()
    assert escape.call_args.kwargs['atmosphere_only'] is ended
    assert solve.call_count == int(not ended)
    assert p.hf_row['gas_melt_exchange_ended'] == int(ended)


@pytest.mark.parametrize(
    ('ocean', 'mush', 'phi', 'expected'),
    [
        (0.0, 3, 0.03, True),
        (0.0, 1, 0.03, True),
        (0.0, 0, 0.0, True),
        (0.0, 0, 0.03, False),
        (0.02, 3, 0.03, False),
    ],
)
def test_no_ocean_needs_a_mush_node_or_a_solid_mantle(ocean, mush, phi, expected):
    """An ocean of 0 without a mush node is an unset column while the mantle has melt."""
    from proteus.outgas.melt_oxygen import no_ocean_melt

    config = _config()
    row = {'trap_Phi_ocean': ocean, 'trap_n_mush': mush, 'Phi_global': phi}
    for mode in ('layers', 'front'):
        config.outgas.trap_mode = mode
        assert no_ocean_melt(config, row) is (expected and mode == 'layers')
        assert no_ocean_melt(config, {'Phi_global': phi}) is False  # no layer columns
        marked = row | {'gas_melt_exchange_ended': 1.0}
        assert no_ocean_melt(config, marked) is (ocean == 0.0 and mode == 'layers')


@pytest.mark.parametrize('melt_kg', [0.0, 1.0e24])
def test_the_lowest_budget_is_the_last_one_in_reach(melt_kg):
    """A melt holds all S and N at the lowest budget, and a planet without melt holds 0 kg of O.
    A budget that is 1e-9 of the O of S and N lower stops the run."""
    config = _config()
    target = {'S': 3.0e20, 'N': 2.0e19}
    per_s, per_n = melt_oxygen.oxygen_per_kg(config)
    given = per_s * target['S'] + per_n * target['N']
    assert given == pytest.approx(3.0e20 * 0.499 + 2.0e19 * 1.713, rel=1e-3)
    lowest = -given if melt_kg > 0.0 else 0.0
    assert melt_oxygen.check_oxygen_reach(config, target | {'O': lowest}, melt_kg) is None
    with pytest.raises(melt_oxygen.OxygenShortfall, match='lacks'):
        melt_oxygen.check_oxygen_reach(config, target | {'O': lowest - 1e-9 * given}, melt_kg)


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf')])
def test_an_invalid_oxygen_budget_cannot_end_exchange(tmp_path, bad):
    """An invalid inventory is no proof of an oxygen shortfall."""
    from calliope.solve import NoOffsetHoldsO

    p = _layer_step(tmp_path, GIVEN)
    p.hf_row['O_kg_from_silicate'] = bad
    with (
        patch('proteus.outgas.calliope.UpdateStatusfile') as status,
        patch(
            'proteus.outgas.calliope.equilibrium_atmosphere_authoritative_O',
            side_effect=NoOffsetHoldsO('no offset'),
        ),
        pytest.raises(RuntimeError) as error,
    ):
        p._run_outgassing()
    assert not isinstance(error.value, melt_oxygen.ExchangeEnded)
    status.assert_called_once_with(p.directories, 27)
    assert p.hf_row['gas_melt_exchange_ended'] == 0


def _methane_step(tmp_path, reservoir, marked):
    """Methane above a layer with all S and N still in the mantle."""
    from .test_fractionated_debit import _frozen_row

    p = _layer_step(tmp_path, 0.0)
    p.hf_all = None
    p.hf_row.update(_frozen_row({'CH4': 1.0e18}))
    p.hf_row.update(
        S_kg_total=S_MELT,
        S_kg_liquid=S_MELT,
        N_kg_total=N_MELT,
        N_kg_liquid=N_MELT,
        gas_melt_exchange_ended=float(marked),
        esc_kg_cumulative=2.0e17,
        M_vol_initial=1.0e21,
        escape_dt_limit=37.0,
        T_surf=1500.0,
        atm_extended=0.0,
        atm_mass_factor=1.2,
        atm_mass_factor_used=1.1,
    )
    p.config.escape.module = 'zephyrus'
    p.config.escape.effective_reservoir = reservoir
    p.config.escape.step_max_frac = 0.25
    # The ordinary escape floor would delete the remaining hydrogen.
    p.config.outgas.mass_thresh = 2.4e17
    p.config.params.stop.escape.enabled = False
    p.interior_o.escape_dt_limit = 37.0
    p.atmos_o = SimpleNamespace(converged=True)
    p.loops = {'total': 5, 'init_loops': 2}
    p.escape_energy_warned = p.dry_gravity_warned = True
    p.config.outgas.spherical_mass = True
    p.config.atmos_clim.module = 'agni'
    return p


@pytest.mark.physics_invariant
@pytest.mark.parametrize('reservoir', ['pxuv', 'bulk', 'outgas'])
def test_first_loss_without_exchange_matches_a_frozen_atmosphere(tmp_path, reservoir):
    """The first loss without exchange draws on gas alone, once for all mass passes."""
    from proteus.escape.wrapper import run_escape
    from proteus.utils.constants import element_mmw, secs_per_year

    loss = 1.0e17  # kg, below a quarter of the gas mass
    for marked in (True, False):
        p = _methane_step(tmp_path, reservoir, marked)
        p.escape_energy_warned = False
        row = p.hf_row
        row['esc_rate_total'] = row['esc_rate_H'] = loss / (p.interior_o.dt * secs_per_year)
        with (
            patch('proteus.escape.wrapper.run_escape_module'),
            patch('proteus.escape.wrapper.run_escape', wraps=run_escape) as escape,
            patch('proteus.atmos_clim.agni.keep_column'),
            patch.object(p, '_solve_atmosphere'),
        ):
            assert p._run_escape_step()
            row['escape_dt_limit'] = p.interior_o.escape_dt_limit
            start = dict(row)
            p.escape_energy_warned = not marked  # the warning of the loss that is dropped
            if reservoir != 'bulk' and not marked:
                assert row['H_kg_total'] == 0
                assert row['esc_kg_floor_deleted'] > 0
            p._run_outgassing()
            assert p.escape_energy_warned is False
            assert row['H_kg_total'] > 0
            assert row.get('esc_kg_floor_deleted', 0) == 0
            if marked:
                reference = dict(row)
            else:
                assert row == reference
            assert row['gas_melt_exchange_ended'] == 1
            assert row['escape_dt_limit'] == p.interior_o.escape_dt_limit
            assert row['esc_kg_cumulative'] == pytest.approx(2.0e17 + loss, rel=1e-11)
            if reservoir == 'pxuv':
                graphite = loss * element_mmw['C'] / (4 * element_mmw['H'])
                assert row['C_kg_condensed'] == pytest.approx(graphite, rel=1e-11)
                assert row['C_kg_atm'] + row['C_kg_condensed'] == pytest.approx(
                    row['C_kg_total']
                )
            for factor in (1.4, 1.5):
                row['atm_mass_factor'] = factor
                assert p._repeat_gas_and_column(start, False)
                for key in (
                    'esc_step_kg',
                    'esc_kg_cumulative',
                    'M_atm',
                    'H_kg_total',
                    'S_kg_total',
                ):
                    assert row[key] == reference[key]
            assert [c.kwargs['atmosphere_only'] for c in escape.call_args_list] == (
                [True] if marked else [False, True]
            )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('converged', [False, True])
def test_a_late_end_of_exchange_uses_the_escape_profile_before_the_first_pass(
    tmp_path, converged
):
    """A later mass pass can end exchange. Only an accepted pass changes the next step [yr]."""
    from proteus.utils.constants import secs_per_year

    p = _methane_step(tmp_path, 'pxuv', False)
    p.atmos_o.escape_profile = {'T': [900.0]}
    row = p.hf_row
    row['esc_rate_total'] = row['esc_rate_H'] = 1.0e17 / (p.interior_o.dt * secs_per_year)
    with (
        patch('proteus.escape.wrapper.run_escape_module') as rates,
        patch('proteus.atmos_clim.agni.keep_column'),
        patch('proteus.atmos_clim.agni.restore_column'),
        patch.object(p, '_solve_atmosphere'),
    ):
        assert p._run_escape_step()
        row['escape_dt_limit'] = p.interior_o.escape_dt_limit
        start = dict(row)
        p.atmos_o.converged = converged
        p.atmos_o.escape_profile = {'T': [1100.0]}
        row.update(atm_mass_factor=1.6, T_surf=1800.0)
        accepted = dict(row)
        assert p._repeat_gas_and_column(start, False) is converged
        assert p.desiccated is False
        assert rates.call_count == 2
        assert rates.call_args.args[-1].escape_profile['T'] == pytest.approx([900.0])
        assert row['escape_dt_limit'] == p.interior_o.escape_dt_limit
        if converged:
            assert row['gas_melt_exchange_ended'] == 1
            assert (row['atm_mass_factor'], row['T_surf']) == (
                1.6,
                1800.0,
            )  # of the last column
            assert row['escape_dt_limit'] != start['escape_dt_limit']
            assert row['esc_graphite_kg'] > 0
        else:
            assert row == accepted


def test_a_rejected_pass_keeps_the_desiccation_of_the_accepted_row(tmp_path):
    """A pass can find the volatiles gone. Where its column fails, the row before the pass stays,
    and the state of the planet with it."""
    p = _methane_step(tmp_path, 'pxuv', True)
    p.atmos_o.converged = False
    start, accepted = dict(p.hf_row), dict(p.hf_row)
    with (
        patch('proteus.outgas.wrapper.check_desiccation', return_value=True) as check,
        patch('proteus.outgas.wrapper.run_desiccated'),
        patch('proteus.atmos_clim.agni.keep_column'),
        patch('proteus.atmos_clim.agni.restore_column'),
        patch.object(p, '_close_outgassing'),
        patch.object(p, '_solve_atmosphere'),
    ):
        assert p._repeat_gas_and_column(start, False) is False
    check.assert_called_once()
    assert p.desiccated is False
    assert p.hf_row == accepted


@pytest.mark.physics_invariant
@pytest.mark.parametrize('marked', [False, True])
def test_the_last_mush_node_freezes_without_an_ocean(tmp_path, marked):
    """At zero global melt no ocean remains, even once the mush count falls to zero."""
    from proteus.escape.wrapper import run_escape
    from proteus.utils.constants import secs_per_year

    p = _methane_step(tmp_path, 'pxuv', marked)
    row = p.hf_row
    row.update(Phi_global=0.0, trap_n_mush=0.0)
    row['esc_rate_total'] = row['esc_rate_H'] = 1.0e17 / (p.interior_o.dt * secs_per_year)
    with (
        patch('proteus.escape.wrapper.run_escape_module'),
        patch('proteus.escape.wrapper.run_escape', wraps=run_escape) as escape,
        patch('proteus.outgas.calliope.UpdateStatusfile') as status,
    ):
        assert p._run_escape_step()
        p._run_outgassing()
        status.assert_not_called()
        assert [c.kwargs['atmosphere_only'] for c in escape.call_args_list] == (
            [True] if marked else [False, True]
        )
        assert row['gas_melt_exchange_ended'] == 1
        assert row['outgas_called'] == 0
        assert row['S_kg_liquid'] == S_MELT
        assert row['C_kg_condensed'] > 0
        assert row['esc_kg_cumulative'] == pytest.approx(3.0e17, rel=1e-11)
