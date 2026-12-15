"""The dummy structure holds the planet mass without the volatile inventory.

``planet.mass_tot`` is the total planet mass; the dummy interior holds it less
the element inventory that ``M_ele`` sums, so ``M_planet = mass_tot + M_volatile_change``.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from proteus.utils.constants import M_earth

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _config(mass_tot=1.0):
    return SimpleNamespace(
        planet=SimpleNamespace(
            mass_tot=mass_tot,
            temperature_mode='adiabatic',
            tsurf_init=4000.0,
            tcenter_init=6000.0,
            f_accretion=0.04,
            f_differentiation=0.50,
        ),
        interior_struct=SimpleNamespace(
            module='dummy',
            core_frac=0.325,
            core_frac_mode='mass',
            core_heatcap='self',
            eos_dir='PALEOS_MgSiO3',
        ),
        interior_energetics=SimpleNamespace(num_levels=50, module='aragog'),
    )


def _solve(config, hf_row, tmp_path):
    from proteus.interior_struct.dummy import solve_dummy_structure

    (tmp_path / 'data').mkdir(exist_ok=True)
    solve_dummy_structure(config, hf_row, str(tmp_path))
    return hf_row


@pytest.mark.physics_invariant
def test_the_dummy_interior_holds_the_planet_mass_without_the_inventory(tmp_path):
    hf_row = {'H_kg_total': 3.0e22, 'C_kg_total': 1.0e22, 'Ar_kg_total': 2.0e19}
    hf_row['M_volatile_change'] = -4.0e20
    _solve(_config(1.0), hf_row, tmp_path)
    expected = M_earth - 4.0e20 - (3.0e22 + 1.0e22 + 2.0e19)
    assert hf_row['M_int'] == pytest.approx(expected, rel=1e-12)


@pytest.mark.physics_invariant
def test_the_planet_mass_is_mass_tot_plus_the_ledger_with_rock_vapour_present(tmp_path):
    from proteus.interior_energetics.wrapper import update_planet_mass

    hf_row = {'H_kg_total': 3.0e22, 'O_kg_total': 5.0e21, 'Ne_kg_total': 1.0e18}
    hf_row |= {'Si_kg_total': 2.0e21, 'Mg_kg_total': 1.5e21, 'Na_kg_total': 4.0e20}
    hf_row['M_volatile_change'] = 7.0e19
    _solve(_config(1.3), hf_row, tmp_path)
    update_planet_mass(hf_row)
    assert hf_row['M_planet'] == pytest.approx(1.3 * M_earth + 7.0e19, rel=1e-12)


def test_the_dummy_structure_records_the_volatile_ledger():
    from proteus.interior_struct.common import tracks_volatile_mass

    assert tracks_volatile_mass(_config()) is True
    spider = _config()
    spider.interior_struct.module = 'spider'
    assert tracks_volatile_mass(spider) is False


def _linear_inventory(hf_row, a, b):
    """Inventory A + B M_mantle, set as H (B part) and Ar (A part)."""

    def solve():
        hf_row['H_kg_total'] = b * hf_row['M_mantle']
        hf_row['Ar_kg_total'] = a

    return solve


@pytest.mark.physics_invariant
def test_the_secant_solve_reaches_the_closed_form_of_a_linear_inventory(tmp_path):
    from proteus.interior_struct.dummy import equilibrate_dummy_structure

    config, a, b = _config(1.0), 2.0e21, 0.2
    hf_row = {'M_volatile_change': 0.0}
    _solve(config, hf_row, tmp_path)
    history = equilibrate_dummy_structure(
        config, hf_row, str(tmp_path), _linear_inventory(hf_row, a, b)
    )
    x = hf_row['M_core'] / hf_row['M_int']
    assert hf_row['M_int'] == pytest.approx((M_earth - a) / (1 + b * (1 - x)), rel=1e-10)
    assert 1 <= len(history) <= 6
    assert abs(history[-1]) <= 1e-10 < abs(history[0])


def test_the_secant_solve_stops_when_it_does_not_converge(tmp_path):
    from proteus.interior_struct.dummy import equilibrate_dummy_structure

    config = _config(1.0)
    hf_row = {'M_volatile_change': 0.0}
    _solve(config, hf_row, tmp_path)
    with pytest.raises(RuntimeError, match='did not converge in 2 solves'):
        equilibrate_dummy_structure(
            config, hf_row, str(tmp_path), _linear_inventory(hf_row, 0.0, 0.5), max_solves=2
        )


@pytest.mark.parametrize('inventory', [M_earth, 2.0 * M_earth, float('nan'), float('inf')])
def test_the_dummy_structure_refuses_an_inventory_at_or_above_the_planet_mass(
    tmp_path, inventory
):
    with pytest.raises(RuntimeError, match='not finite and positive'):
        _solve(_config(1.0), {'H_kg_total': inventory}, tmp_path)


def test_the_planet_mass_check_raises_off_the_target():
    from proteus.interior_struct.dummy import check_planet_mass

    hf_row = {'M_volatile_change': 1.0e20, 'M_planet': M_earth + 1.0e20}
    check_planet_mass(_config(1.0), hf_row)
    hf_row['M_planet'] *= 1 + 2e-9
    with pytest.raises(RuntimeError, match='differs from planet.mass_tot'):
        check_planet_mass(_config(1.0), hf_row)


def test_the_secant_solve_warns_outside_the_noack_lasbleis_mass_range(tmp_path, caplog):
    from proteus.interior_struct.dummy import equilibrate_dummy_structure

    config = _config(1.0)
    hf_row = {'M_volatile_change': 0.0}
    _solve(config, hf_row, tmp_path)
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_struct.dummy'):
        equilibrate_dummy_structure(
            config, hf_row, str(tmp_path), _linear_inventory(hf_row, 0.0, 0.7)
        )
    assert hf_row['M_int'] < 0.8 * M_earth
    assert 'outside the 0.8-2.0 M_earth range' in caplog.text
    caplog.clear()
    hf_row = {'M_volatile_change': 0.0}
    _solve(config, hf_row, tmp_path)
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_struct.dummy'):
        equilibrate_dummy_structure(
            config, hf_row, str(tmp_path), _linear_inventory(hf_row, 0.0, 0.01)
        )
    assert 'outside' not in caplog.text


def test_the_secant_solve_refuses_a_non_finite_inventory(tmp_path):
    """A NaN inventory on a later solve stops the secant solve with an error."""
    from proteus.interior_struct.dummy import equilibrate_dummy_structure

    config = _config(1.0)
    hf_row = {'M_volatile_change': 0.0}
    _solve(config, hf_row, tmp_path)

    def nan_inventory():
        hf_row['H_kg_total'] = float('nan')

    with pytest.raises(RuntimeError, match='inventory is not finite'):
        equilibrate_dummy_structure(config, hf_row, str(tmp_path), nan_inventory)


@pytest.mark.physics_invariant
def test_the_secant_solve_moves_off_a_zero_first_residual(tmp_path):
    """A zero first residual with a noisy inventory still converges on the closed form."""
    import numpy as np

    from proteus.interior_struct.dummy import equilibrate_dummy_structure

    config, b = _config(1.0), 0.2
    hf_row = {'M_volatile_change': 0.0, 'H_kg_total': 3.0e23}
    _solve(config, hf_row, tmp_path)
    assert M_earth - hf_row['H_kg_total'] - hf_row['M_int'] == 0.0
    rng = np.random.default_rng(7)

    def noisy():
        hf_row['H_kg_total'] = b * hf_row['M_mantle'] * (1 + 1e-12 * rng.standard_normal())

    history = equilibrate_dummy_structure(config, hf_row, str(tmp_path), noisy)
    x = hf_row['M_core'] / hf_row['M_int']
    assert hf_row['M_int'] == pytest.approx(M_earth / (1 + b * (1 - x)), rel=1e-9)
    assert abs(history[-1]) <= 1e-10


def test_the_dummy_structure_names_the_cause_of_a_bad_interior_mass(tmp_path):
    """A non-finite inventory and a non-positive trial mass get their own messages."""
    with pytest.raises(RuntimeError, match='inventory is not finite'):
        _solve(_config(1.0), {'H_kg_total': float('nan')}, tmp_path)
    from proteus.interior_struct.dummy import solve_dummy_structure

    with pytest.raises(RuntimeError, match='trial interior mass'):
        solve_dummy_structure(_config(1.0), {}, str(tmp_path), mass=-1.0)


def _row_of_rule(config, tmp_path, inventory, old):
    """A row whose core comes from the dummy interior of one mass rule."""
    from proteus.interior_struct.dummy import solve_dummy_structure

    hf_row = {'H_kg_total': inventory, 'M_volatile_change': 0.0}
    mass = config.planet.mass_tot * M_earth - (0.0 if old else inventory)
    solve_dummy_structure(config, hf_row, str(tmp_path), mass=mass)
    return hf_row


@pytest.mark.parametrize('shift', [0.0, 3.5e-7, -1.1e-7])
def test_a_resumed_row_of_the_whole_mass_interior_is_refused(tmp_path, shift):
    from proteus.interior_struct.dummy import refuse_old_mass_rule

    config = _config(1.0)
    old = _row_of_rule(config, tmp_path, 3.6e23, old=True)
    old['M_core'] *= 1 + shift
    with pytest.raises(RuntimeError, match='Start the run again from t = 0'):
        refuse_old_mass_rule(config, old)
    new = _row_of_rule(config, tmp_path, 3.6e23, old=False)
    new['M_core'] *= 1 + shift
    refuse_old_mass_rule(config, new)


def test_a_resumed_row_with_a_negligible_inventory_resumes(tmp_path):
    from proteus.interior_struct.dummy import refuse_old_mass_rule

    config = _config(1.0)
    refuse_old_mass_rule(config, _row_of_rule(config, tmp_path, 1.0e-7 * M_earth, old=True))


@pytest.mark.parametrize(
    'fraction, old, refused',
    [(3e-6, True, True), (3e-6, False, False), (1e-3, True, True), (1e-3, False, False)]
    + [(5e-7, True, False)],
)
def test_the_resume_refusal_starts_at_an_inventory_of_1e_6_of_the_planet(
    tmp_path, fraction, old, refused
):
    """Rows above 1e-6 of the planet mass are refused only with the whole-mass core."""
    from proteus.interior_struct.dummy import refuse_old_mass_rule

    config = _config(1.0)
    hf_row = _row_of_rule(config, tmp_path, fraction * M_earth, old=old)
    if refused:
        with pytest.raises(RuntimeError, match='Cannot resume'):
            refuse_old_mass_rule(config, hf_row)
    else:
        refuse_old_mass_rule(config, hf_row)


_SPECIAL = st.sampled_from([0.0, -0.0, float('nan'), float('inf'), float('-inf')])


@settings(max_examples=200, deadline=None)
@given(
    mass_tot=st.floats(0.1, 10.0),
    inventory=_SPECIAL | st.floats(-0.5, 1.5),
    ledger=_SPECIAL | st.floats(-0.1, 0.1),
)
def test_the_interior_mass_is_the_planet_mass_less_the_inventory_or_the_solve_stops(
    tmp_path_factory, mass_tot, inventory, ledger
):
    from proteus.interior_struct.dummy import solve_dummy_structure

    total = mass_tot * M_earth
    hf_row = {'H_kg_total': inventory * total, 'M_volatile_change': ledger * total}
    expected = total + hf_row['M_volatile_change'] - hf_row['H_kg_total']
    tmp = tmp_path_factory.mktemp('dummy')
    if math.isfinite(expected) and expected > 0 and math.isfinite(hf_row['M_volatile_change']):
        solve_dummy_structure(_config(mass_tot), hf_row, str(tmp))
        assert hf_row['M_int'] == pytest.approx(expected, rel=1e-12)
        assert 0 < hf_row['M_core'] < hf_row['M_int']
    else:
        with pytest.raises(RuntimeError):
            solve_dummy_structure(_config(mass_tot), hf_row, str(tmp))


# Last rows of input/dummy.toml runs to 3 yr (M_core, inventory [kg]): on main
# (whole-mass interior) and on this rule, with dummy, Aragog and SPIDER energetics.
_RUN_ROWS = [
    ('main-dummy', 2.1265577187058409e24, 3.6348354851879045e23, True),
    ('main-aragog', 2.1265577187058409e24, 3.811375951417069e23, True),
    ('main-spider', 2.1265584596423236e24, 3.6348354851879045e23, True),
    ('new-dummy', 1.999942579840143e24, 3.430275524870107e23, False),
    ('new-aragog', 1.999942579840143e24, 3.430275524870107e23, False),
    ('new-spider', 1.9999423544914068e24, 3.430275524870107e23, False),
]


@pytest.mark.parametrize('name, core, inventory, refused', _RUN_ROWS)
def test_a_resumed_run_row_is_refused_only_under_the_whole_mass_interior(
    name, core, inventory, refused
):
    from proteus.interior_struct.dummy import refuse_old_mass_rule

    config = _config(1.0)
    config.interior_struct.core_frac, config.interior_struct.core_frac_mode = 0.55, 'radius'
    hf_row = {'M_core': core, 'H_kg_total': inventory, 'M_volatile_change': 0.0}
    if refused:
        with pytest.raises(RuntimeError, match='Cannot resume'):
            refuse_old_mass_rule(config, hf_row)
    else:
        refuse_old_mass_rule(config, hf_row)
