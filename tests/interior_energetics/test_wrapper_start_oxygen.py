"""Check that ``equilibrate_initial_state`` seeds the O budget on the mantle that row 0 has.

The loop of ``proteus.interior_energetics.wrapper`` takes the gas mass out of the planet, so the
mantle and every budget in ppmw of it shrink. Invariants: O per H of row 0 is that of a solve at
the start offset on the final mantle; the offset at ``O_seed_T`` is the start offset; an unchanged
mantle keeps its seed; a budget of the user and a fixed offset are never seeded.
"""

from __future__ import annotations

import math
from unittest.mock import patch

import pytest
from scipy.optimize import brentq

pytest.importorskip('hypothesis')

from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.config import read_config_object
from proteus.interior_energetics.wrapper import equilibrate_initial_state
from proteus.outgas import fo2_start
from proteus.outgas.wrapper import calc_target_elemental_inventories, run_outgassing
from proteus.utils.constants import M_earth, noble_gases, vol_element_list
from proteus.utils.coupler import ZeroHelpfileRow
from proteus.utils.helper import recursive_setattr

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

T_REF, T_START = 2173.0, 4200.0  # reference and start temperature of the seed [K]
FREE_O2 = 1.8e-11  # free O2 at IW+0 as a share of the O of H2O and CO2; 1.8e-5 at IW+6
INTERIOR_SHIFT = -2.76e-5  # relative change of the mantle mass by the interior module [1]


class _Gas:
    """Stand-in module: H and C share their O with H2 and CO by the offset, and free O2 adds to it.

    O = base * (1 / (1 + 10**(-x / 2)) + FREE_O2 * 10**x), with base the O of the budgets as H2O
    and CO2, and x [dex] the offset at T_REF, or the offset plus 1 at T_START. It only has to rise
    with the offset; it is no equilibrium law. A solve listed in ``fail`` (1 is the first) raises.
    """

    def __init__(self):
        self.sources, self.fail = [], set()

    @staticmethod
    def oxygen(row, offset):
        """O mass [kg] that the budgets of ``row`` hold at ``offset`` [dex]."""
        x = offset + (row['T_magma'] - T_REF) / (T_START - T_REF)
        # O per H of H2O is M(O) / (2 M(H)), O per C of CO2 is 2 M(O) / M(C)
        base = 7.94 * row['H_kg_total'] + 2.66 * row['C_kg_total']
        return base * (1.0 / (1.0 + 10.0 ** (-x / 2.0)) + FREE_O2 * 10.0**x)

    def offset(self, row):
        """Offset [dex] at which the budgets of ``row`` hold its O mass."""
        return brentq(
            lambda x: math.log(self.oxygen(row, x) / row['O_kg_total']), -30.0, 30.0, xtol=1e-13
        )

    def __call__(self, dirs, config, row, *, initial):
        self.sources.append(fo2_start.call_fO2_source(config, row))
        if len(self.sources) in self.fail:
            raise RuntimeError('no solution')
        if self.sources[-1] != 'from_O_budget':
            row['O_kg_total'] = self.oxygen(row, config.outgas.fO2_shift_IW)
        assert row['O_kg_total'] > 1e-9 * row['H_kg_total'], 'the solve has no O budget'
        row['fO2_shift_IW_derived'] = self.offset(row)
        row['O_res'], row['fO2_shift_uncertainty'] = 0.0, 1e-4
        row['P_surf'] = 1e-20 * _gas_mass(row)


def _gas_mass(row):
    return sum(row[f'{e}_kg_total'] for e in vol_element_list + noble_gases)


def _structure(config, outdir, row, **_):
    """Stand-in structure solve: the rock and iron of the planet are its mass less the gas."""
    row['M_int'] = config.planet.mass_tot * M_earth - _gas_mass(row)
    row['M_core'] = config.interior_struct.core_frac * row['M_int']
    row['R_int'] = 6.4e6 * (row['M_int'] / M_earth) ** 0.27
    return 3.0e6, None


def _config(path, **changes):
    """Minimal config at IW+6 with the reference seed; ``changes`` set elements and planet keys."""
    config = read_config_object(path)
    config.planet.temperature_mode = 'isothermal'  # no adiabat between the solves
    config.outgas.module, config.outgas.fO2_shift_IW = 'calliope', 6.0
    config.interior_struct.core_frac = 0.1
    elements = config.planet.elements
    elements.H_mode = elements.C_mode = 'ppmw'
    elements.H_budget, elements.C_budget = 4.0e4, 10.0  # the gas takes a quarter of the planet
    elements.O_seed_T, elements.O_seed_at = T_REF, 'reference'
    for key, value in changes.items():
        recursive_setattr(config, f'planet.{key.replace("__", ".")}', value)
    return config


def _start(config, gas=None, structure=_structure):
    """Row after the first structure solve and, with ``gas``, the equilibration loop."""
    row = ZeroHelpfileRow() | {'T_magma': T_START, 'Phi_global': 1.0, 'gravity': 9.8}
    structure(config, '', row)
    row['M_mantle'] = row['M_int'] - row['M_core']
    if gas is not None:
        with (
            patch('proteus.outgas.wrapper._solve_chemistry', gas),
            patch('proteus.interior_struct.zalmoxis.zalmoxis_solver', structure),
            patch('proteus.interior_struct.zalmoxis.generate_spider_tables', return_value=None),
        ):
            equilibrate_initial_state({}, config, row, '')
    return row


def _init_row(config, gas, row, shift=INTERIOR_SHIFT):
    """The interior and chemistry steps of an output row of the initialisation stage."""
    row['M_mantle'] *= 1.0 + shift  # the interior module integrates the mantle on its own mesh
    row['M_int'] = row['M_mantle'] + row['M_core']
    calc_target_elemental_inventories({}, config, row)
    with patch('proteus.outgas.wrapper._solve_chemistry', gas):
        run_outgassing({}, config, row, initial=True)
    return row


def _seed_state(row, T=T_REF):
    return row | {'T_magma': T, 'Phi_global': 1.0}


@pytest.mark.physics_invariant
def test_row_zero_holds_the_oxygen_of_a_fixed_offset_solve_on_its_own_mantle(config_minimal):
    """A steam planet loses a quarter of its mass to the gas; O per H of row 0 is that of a solve
    at IW+6, 2173 K on the final mantle to 1e-12, and the offset there is IW+6 to 1e-3 dex."""
    config, gas = _config(config_minimal), _Gas()
    row = _init_row(config, gas, _start(config, gas))
    assert row['M_mantle'] < 0.9 * _start(config)['M_mantle']
    assert row['H_kg_total'] == pytest.approx(4.0e-2 * row['M_mantle'], rel=1e-12)
    state = _seed_state(row)
    exact, H = gas.oxygen(state, 6.0), row['H_kg_total']
    assert row['O_kg_total'] / H == pytest.approx(exact / H, rel=1e-12)
    assert row['O_kg_seed'] == row['O_kg_total'] and row['T_O_seed'] == T_REF
    limit = fo2_start.start_shift_limit(0.0)
    assert gas.offset(state) == pytest.approx(6.0, abs=limit)
    # A seed on the mantle of the last structure solve lies outside that limit
    late = state | {'O_kg_total': row['O_kg_total'] / (1.0 + INTERIOR_SHIFT)}
    assert gas.offset(late) - 6.0 > 10.0 * limit


@pytest.mark.physics_invariant
def test_each_structure_solve_takes_out_the_oxygen_of_its_own_mantle(config_minimal):
    """Every structure solve of the loop sees the H and O of a solve at IW+6 on the mantle that the
    solve before gave, so the loop does not run on an O budget of an older mantle."""
    config, gas, seen = _config(config_minimal), _Gas(), []

    def recorded(config, outdir, row, **_):
        seen.append(dict(row))
        return _structure(config, outdir, row)

    _start(config, gas, recorded)
    passes = seen[1:]  # the first solve comes before the loop
    assert len({row['M_mantle'] for row in passes}) == len(passes) >= 4
    for row in passes:
        assert row['M_mantle'] == pytest.approx(row['M_int'] - row['M_core'], rel=1e-12)
        assert row['H_kg_total'] == pytest.approx(4.0e-2 * row['M_mantle'], rel=1e-12)
        exact = gas.oxygen(_seed_state(row), 6.0)
        assert row['O_kg_total'] == pytest.approx(exact, rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('seed_at, T', [('reference', T_REF), ('start', T_START)])
@pytest.mark.parametrize(
    'before, after',
    [((5.0e24, 0.5e24), (4.0e24, 0.4e24)), ((5.0e24, 1.4e24), (5.0e24, 1.0e24))],
    ids=['lighter-planet', 'smaller-core'],
)
def test_a_loop_that_ends_on_a_fixed_mantle_still_seeds_row_zero(
    config_minimal, before, after, seed_at, T
):
    """The first pass changes the mantle and the last one does not; row 0 still makes the seed,
    since the mesh of the interior module moves the mantle once more. ``before`` and ``after`` are
    the planet and core mass [kg]: the mantle gets lighter, or heavier in a planet of fixed mass."""
    config, gas, masses = _config(config_minimal, elements__O_seed_at=seed_at), _Gas(), []

    def stepped(config, outdir, row, **_):
        row['M_int'], row['M_core'] = after if gas.sources else before
        row['R_int'] = 6.0e6
        masses.append(row['M_int'] - row['M_core'])
        return 3.0e6, None

    row = _start(config, gas, stepped)
    assert masses[0] != masses[1] and len(set(masses[1:])) == 1 and len(masses) >= 3
    assert (row['O_kg_seed'], row['T_O_seed']) == (0.0, 0.0)
    _init_row(config, gas, row)
    assert row['M_mantle'] == pytest.approx(masses[-1] * (1.0 + INTERIOR_SHIFT), rel=1e-12)
    assert row['H_kg_total'] == pytest.approx(4.0e-2 * row['M_mantle'], rel=1e-12)
    state = _seed_state(row, T)
    assert row['O_kg_seed'] == pytest.approx(gas.oxygen(state, 6.0), rel=1e-12)
    assert row['T_O_seed'] == T
    assert gas.offset(state) == pytest.approx(6.0, abs=1e-6)


@pytest.mark.physics_invariant
def test_a_loop_without_convergence_still_seeds_row_zero(config_minimal, caplog):
    """A loop that uses all its passes warns, and row 0 seeds O on its own mantle all the same."""
    config, gas = _config(config_minimal), _Gas()
    config.interior_struct.zalmoxis.equilibrate_max_iter = 1
    row = _start(config, gas)
    assert 'Equilibration did not converge after 1 iterations' in caplog.text
    assert (row['O_kg_seed'], row['T_O_seed']) == (0.0, 0.0)
    _init_row(config, gas, row)
    assert row['O_kg_seed'] == pytest.approx(gas.oxygen(_seed_state(row), 6.0), rel=1e-12)


@pytest.mark.physics_invariant
def test_later_rows_of_the_initialisation_keep_the_seed_of_row_zero(config_minimal):
    """Rows 1 and 2 of the initialisation solve from the O budget that row 0 seeded."""
    config, gas = _config(config_minimal), _Gas()
    row = _init_row(config, gas, _start(config, gas))
    seed = row['O_kg_seed']
    gas.sources.clear()
    for _ in range(2):
        _init_row(config, gas, row, shift=0.0)
    assert gas.sources == ['from_O_budget'] * 2
    assert row['O_kg_total'] == row['O_kg_seed'] == seed > 1e23


@pytest.mark.physics_invariant
def test_a_loop_that_leaves_the_mantle_alone_seeds_once(config_minimal):
    """With an unchanged mantle mass the first seed stays, bit for bit, through loop and row 0."""

    def rigid(config, outdir, row, **_):
        row['M_int'], row['M_core'], row['R_int'] = 5.0e24, 1.6e24, 6.2e6
        return 3.0e6, None

    config, gas = _config(config_minimal), _Gas()
    row = _start(config, gas, rigid)
    seed = row['O_kg_seed']
    assert seed == gas.oxygen(_seed_state(row), 6.0) > 1e23
    assert row['T_O_seed'] == T_REF
    _init_row(config, gas, row, shift=0.0)
    assert gas.sources.count('user_constant') == 1
    assert row['O_kg_seed'] == row['O_kg_total'] == seed


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'changes',
    [
        {'elements__O_mode': 'kg', 'elements__O_budget': 1.1e24},
        {'elements__O_mode': 'ppmw', 'elements__O_budget': 3.3e5},
        {'elements__O_mode': 'FeO_mantle_wt_pct', 'elements__O_budget': 8.0},
        {'fO2_source': 'user_constant'},
        {'fO2_source': 'from_mantle_redox'},
    ],
    ids=['kg', 'ppmw', 'FeO', 'fixed-offset', 'mantle-redox'],
)
def test_a_user_budget_or_a_buffered_run_is_never_seeded(config_minimal, changes):
    """Outside the start mode the loop leaves the seed columns as they are and seeds nothing; row 0
    holds the budget of the user, or the O of a solve at the fixed offset."""
    config, gas = _config(config_minimal, **changes), _Gas()

    def marked(config, outdir, row, **_):
        if not gas.sources:  # before the loop
            row['O_kg_seed'], row['T_O_seed'] = 7.0, 8.0
        return _structure(config, outdir, row)

    row = _init_row(config, gas, _start(config, gas, marked))
    assert (row['O_kg_seed'], row['T_O_seed']) == pytest.approx((7.0, 8.0), rel=0.0, abs=0.0)
    O_kg = {  # FeO holds 15.999 g of O in 71.844 g
        'kg': 1.1e24,
        'ppmw': 0.33 * row['M_mantle'],
        'FeO_mantle_wt_pct': 0.08 * 15.999 / 71.844 * row['M_mantle'],
    }.get(config.planet.elements.O_mode, gas.oxygen(row, 6.0))
    assert row['O_kg_total'] == pytest.approx(O_kg, rel=1e-5)
    source = config.planet.fO2_source
    assert len(gas.sources) >= 3 and set(gas.sources) == {source}


@pytest.mark.physics_invariant
def test_a_failed_last_seed_leaves_no_oxygen_of_the_old_mantle(config_minimal):
    """When no solve of row 0 converges the run stops, and the row holds no seed to go on with."""
    config, gas = _config(config_minimal), _Gas()
    row = _start(config, gas)
    n = len(gas.sources)
    gas.fail = {n + 1, n + 2}  # the seed at the reference state, then that at the start state
    with pytest.raises(RuntimeError, match='failed at T_ref'):
        _init_row(config, gas, row)
    assert fo2_start.seed_due(config, row)
    assert row['O_kg_total'] == pytest.approx(0.0, abs=0.0)
    assert row['T_O_seed'] == pytest.approx(0.0, abs=0.0)
    with pytest.raises(RuntimeError, match='no finite positive O seed'):
        run_outgassing({}, config, row, initial=False)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('solve', [1, 2, 3])
def test_a_failed_reference_seed_of_row_zero_falls_back_on_the_final_mantle(
    config_minimal, solve
):
    """A failed reference seed of row 0 falls back to the start state, on the mantle of row 0."""
    config, gas = _config(config_minimal), _Gas()
    row = _start(config, gas)
    gas.fail = {len(gas.sources) + solve}
    _init_row(config, gas, row)
    assert row['T_O_seed'] == T_START
    assert row['O_kg_seed'] == pytest.approx(gas.oxygen(row, 6.0), rel=1e-12)
    assert abs(row['O_kg_seed'] / gas.oxygen(_seed_state(row), 6.0) - 1.0) > 1e-5


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None)
@given(
    H=st.floats(0.1, 6.0e4),
    C=st.floats(0.0, 6.0e4),
    core=st.floats(0.01, 0.8),
    offset=st.floats(-6.0, 6.0),
    shift=st.floats(-1e-2, 1e-2),
    reservoir=st.sampled_from(['mantle', 'mantle+core']),
    seed_at=st.sampled_from(['reference', 'start']),
)
def test_oxygen_per_hydrogen_of_row_zero_holds_for_every_planet(
    config_minimal, H, C, core, offset, shift, reservoir, seed_at
):
    """For any volatile budget, core size, offset, reservoir and place of the seed, the O of row 0
    is that of a solve at the start offset on the mantle of row 0."""
    config = _config(
        config_minimal,
        elements__H_budget=H,
        elements__C_budget=C,
        elements__O_seed_at=seed_at,
        volatile_reservoir=reservoir,
    )
    config.interior_struct.core_frac, config.outgas.fO2_shift_IW = core, offset
    gas = _Gas()
    row = _init_row(config, gas, _start(config, gas), shift)
    T = T_REF if seed_at == 'reference' else T_START
    assert row['T_O_seed'] == T
    state = _seed_state(row, T)
    mass = row['M_mantle'] if reservoir == 'mantle' else row['M_int']
    assert row['H_kg_total'] == pytest.approx(1e-6 * H * mass, rel=1e-12)
    assert row['O_kg_seed'] == pytest.approx(gas.oxygen(state, offset), rel=1e-12)
    assert gas.offset(state) == pytest.approx(offset, abs=1e-6)


class _ShellGas(_Gas):
    """The stand-in gas under a shell: its pressure is that of a flat layer over the mass factor."""

    def __call__(self, dirs, config, row, *, initial):
        super().__call__(dirs, config, row, initial=initial)
        row['P_surf'] /= row['atm_mass_factor_used'] or 1.0


def _pressed_structure(config, outdir, row, **_):
    """Stand-in structure whose core grows by 1 part in 1e5 per bar of gas."""
    row['M_int'] = config.planet.mass_tot * M_earth - _gas_mass(row)
    row['M_core'] = 0.1 * row['M_int'] * (1.0 + 1.0e-5 * row['P_surf'])
    row['R_int'] = 6.4e6 * (row['M_int'] / M_earth) ** 0.27
    return 3.0e6, None


def _start_again(config, gas, row, structure, dirs):
    """The second start of row 0, for a column with the mass factor 1.6 of the row."""
    from types import SimpleNamespace

    from proteus.proteus import Proteus

    p = SimpleNamespace(
        loops={'total': 0},
        config=config,
        directories=dirs,
        hf_row=row,
        _shell_start_checked=False,
        _new_interior=lambda: SimpleNamespace(ic=0),
    )
    p._has_start_loop = lambda: Proteus._has_start_loop(p)
    p._equilibrate_start = lambda: Proteus._equilibrate_start(p)
    with (
        patch('proteus.outgas.wrapper._solve_chemistry', gas),
        patch('proteus.interior_struct.zalmoxis.zalmoxis_solver', structure),
        patch('proteus.interior_struct.zalmoxis.generate_spider_tables', return_value=None),
    ):
        return Proteus._repeat_start(p, {'p_xuv': 0.0, 'R_xuv': 0.0})


@pytest.mark.physics_invariant
def test_second_start_seeds_the_oxygen_on_the_mantle_under_the_shell(config_minimal, tmp_path):
    """Row 0 starts again at 1 / 1.6 of the flat pressure: the core is lighter, the mantle heavier,
    and row 0 makes a new O seed on that mantle, at IW+6. A structure solve that fails in the second
    start stops the run with the status of the interior (21), as one of the first start does."""
    from proteus.utils.helper import CleanDir, ReadStatus, UpdateStatusfile

    config, gas = _config(config_minimal), _ShellGas()
    config.interior_struct.module = 'zalmoxis'
    dirs = {'output': str(tmp_path / 'run')}
    row = _init_row(config, gas, _start(config, gas, _pressed_structure), shift=0.0)
    first = {key: row[key] for key in ('O_kg_seed', 'M_mantle', 'M_core', 'P_surf')}
    assert first['O_kg_seed'] == pytest.approx(gas.oxygen(_seed_state(row), 6.0), rel=1e-12)
    row |= dict.fromkeys(('atm_mass_factor', 'atm_mass_factor_used'), 1.6)
    row |= {'atm_mass_unsettled': 0.0, '_Phi_global_prev': 1.0}
    failed = dict(row)
    assert _start_again(config, gas, row, _pressed_structure, dirs)
    _init_row(config, gas, row, shift=0.0)
    assert row['P_surf'] == pytest.approx(first['P_surf'] / 1.6, rel=1e-2)
    assert row['M_core'] < first['M_core'] and row['M_mantle'] > first['M_mantle']
    assert row['O_kg_seed'] == pytest.approx(gas.oxygen(_seed_state(row), 6.0), rel=1e-12)
    assert row['O_kg_seed'] / first['O_kg_seed'] - 1.0 > 1.0e-5  # the seed of the first start
    assert gas.offset(_seed_state(row)) == pytest.approx(
        6.0, abs=fo2_start.start_shift_limit(0.0)
    )

    def refused(config, outdir, row, **_):
        raise RuntimeError('no structure')

    CleanDir(dirs['output'])
    UpdateStatusfile(dirs, 1)
    with pytest.raises(RuntimeError, match='no structure'):
        _start_again(config, gas, failed, refused, dirs)
    assert ReadStatus(dirs['output']) == 21
