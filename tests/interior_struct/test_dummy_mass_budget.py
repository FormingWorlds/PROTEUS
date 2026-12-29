"""The dummy structure holds the planet mass without the volatile inventory.

``planet.mass_tot`` is the total planet mass; the dummy interior holds it less
the element inventory that ``M_ele`` sums, so ``M_planet = mass_tot + M_volatile_change``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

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
    """M_int is mass_tot plus the ledger less the element inventory, to 1e-12."""
    hf_row = {'H_kg_total': 3.0e22, 'C_kg_total': 1.0e22, 'Ar_kg_total': 2.0e19}
    hf_row['M_volatile_change'] = -4.0e20
    _solve(_config(1.0), hf_row, tmp_path)
    expected = M_earth - 4.0e20 - (3.0e22 + 1.0e22 + 2.0e19)
    assert hf_row['M_int'] == pytest.approx(expected, rel=1e-12)
    assert hf_row['M_core'] == pytest.approx(0.325 * expected, rel=1e-12)


@pytest.mark.physics_invariant
def test_the_planet_mass_is_mass_tot_plus_the_ledger_with_rock_vapour_present(tmp_path):
    """Rock vapour elements stay in M_int, so M_planet is mass_tot plus the ledger."""
    from proteus.interior_energetics.wrapper import update_planet_mass

    hf_row = {'H_kg_total': 3.0e22, 'O_kg_total': 5.0e21, 'Ne_kg_total': 1.0e18}
    hf_row |= {'Si_kg_total': 2.0e21, 'Mg_kg_total': 1.5e21, 'Na_kg_total': 4.0e20}
    hf_row['M_volatile_change'] = 7.0e19
    _solve(_config(1.3), hf_row, tmp_path)
    update_planet_mass(hf_row)
    assert hf_row['M_planet'] == pytest.approx(1.3 * M_earth + 7.0e19, rel=1e-12)
    # Si, Mg and Na stay in the interior: only H, O and Ne leave it
    assert hf_row['M_int'] == pytest.approx(1.3 * M_earth + 7.0e19 - 3.5001e22, rel=1e-12)


def test_the_dummy_structure_records_the_volatile_ledger():
    """The dummy structure records M_volatile_change; the SPIDER structure does not."""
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
@pytest.mark.parametrize('b', [0.2, 3.0])
def test_the_secant_solve_reaches_the_closed_form_of_a_linear_inventory(tmp_path, b):
    """An inventory linear in the mantle mass gives the closed-form M_int in at most 6 solves,
    also when the inventory of the first trial mass is above the planet mass (b = 3)."""
    from proteus.interior_struct.dummy import equilibrate_dummy_structure

    config, a = _config(1.0), 2.0e21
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
    """The solve raises when it does not converge within max_solves."""
    from proteus.interior_struct.dummy import equilibrate_dummy_structure

    config = _config(1.0)
    hf_row = {'M_volatile_change': 0.0}
    _solve(config, hf_row, tmp_path)
    with pytest.raises(RuntimeError, match='did not converge in 2 solves'):
        equilibrate_dummy_structure(
            config, hf_row, str(tmp_path), _linear_inventory(hf_row, 0.0, 0.5), max_solves=2
        )
    assert hf_row['H_kg_total'] == pytest.approx(0.5 * hf_row['M_mantle'], rel=1e-12)


@pytest.mark.parametrize('inventory', [M_earth, 2.0 * M_earth, float('nan'), float('inf')])
def test_the_dummy_structure_refuses_an_inventory_at_or_above_the_planet_mass(
    tmp_path, inventory
):
    """An inventory at or above the planet mass, or not finite, stops the solve."""
    hf_row = {'H_kg_total': inventory}
    with pytest.raises(RuntimeError, match='not finite'):
        _solve(_config(1.0), hf_row, tmp_path)
    assert 'M_int' not in hf_row


@pytest.mark.parametrize('fraction', [1.0, 1.0 + 1e-12])
def test_the_secant_solve_refuses_an_inventory_at_the_planet_mass(tmp_path, fraction):
    """An inventory at the planet mass leaves no interior: the solve raises, not converges."""
    from proteus.interior_struct.dummy import equilibrate_dummy_structure

    config = _config(1.0)
    hf_row = _solve(config, {'M_volatile_change': 0.0}, tmp_path)

    def inventory():
        hf_row['H_kg_total'] = fraction * M_earth

    inventory()
    with pytest.raises(RuntimeError, match='must stay below planet.mass_tot'):
        equilibrate_dummy_structure(config, hf_row, str(tmp_path), inventory)
    assert hf_row['H_kg_total'] == fraction * M_earth


def test_the_planet_mass_check_raises_off_the_target():
    """check_planet_mass passes on the target and raises 2e-9 off it."""
    from proteus.interior_struct.dummy import check_planet_mass

    hf_row = {'M_volatile_change': 1.0e20, 'M_planet': M_earth + 1.0e20}
    check_planet_mass(_config(1.0), hf_row)
    hf_row['M_planet'] = (M_earth + 1.0e20) * (1 + 2e-9)
    with pytest.raises(RuntimeError, match='differs from planet.mass_tot'):
        check_planet_mass(_config(1.0), hf_row)
    hf_row['M_planet'] = (M_earth + 1.0e20) * (1 - 2e-9)
    with pytest.raises(RuntimeError, match='by -2.000e-09'):
        check_planet_mass(_config(1.0), hf_row)


def test_the_secant_solve_warns_outside_the_noack_lasbleis_mass_range(tmp_path, caplog):
    """An interior mass below 0.8 Earth masses warns; one inside the fit range does not."""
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
    hf_row = _solve(config, {'M_volatile_change': 0.0}, tmp_path)
    with pytest.raises(RuntimeError, match='volatile inventory or M_int is not finite'):
        equilibrate_dummy_structure(
            config, hf_row, str(tmp_path), lambda: hf_row.update(H_kg_total=float('nan'))
        )
    assert hf_row['H_kg_total'] != hf_row['H_kg_total']


def test_the_secant_solve_refuses_a_non_finite_inventory_at_entry(tmp_path):
    """A NaN inventory in the row the solve starts from stops it before any structure solve."""
    from proteus.interior_struct.dummy import equilibrate_dummy_structure

    config = _config(1.0)
    hf_row = _solve(config, {'M_volatile_change': 0.0}, tmp_path)
    m_int = hf_row['M_int']
    hf_row['H_kg_total'] = float('nan')
    with pytest.raises(RuntimeError, match='volatile inventory or M_int is not finite'):
        equilibrate_dummy_structure(config, hf_row, str(tmp_path), lambda: None)
    assert hf_row['M_int'] == m_int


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


def _row_of_rule(config, tmp_path, inventory, whole_mass):
    """A row whose core is that of a whole-mass interior or of the interior less the inventory."""
    from proteus.interior_struct.dummy import solve_dummy_structure

    hf_row = {'H_kg_total': inventory, 'M_volatile_change': 0.0}
    mass = config.planet.mass_tot * M_earth - (0.0 if whole_mass else inventory)
    solve_dummy_structure(config, hf_row, str(tmp_path), mass=mass)
    return hf_row


@pytest.mark.parametrize('shift', [0.0, 3.5e-7, -1.1e-7])
def test_a_resumed_row_of_the_whole_mass_interior_is_refused(tmp_path, shift):
    """A whole-mass core is refused and a less-inventory core resumes, under SPIDER core shifts."""
    from proteus.interior_struct.dummy import refuse_whole_mass_interior

    config = _config(1.0)
    whole = _row_of_rule(config, tmp_path, 3.6e23, whole_mass=True)
    whole['M_core'] *= 1 + shift
    with pytest.raises(RuntimeError, match='Start the run again from t = 0'):
        refuse_whole_mass_interior(config, whole)
    less = _row_of_rule(config, tmp_path, 3.6e23, whole_mass=False)
    less['M_core'] *= 1 + shift
    refuse_whole_mass_interior(config, less)
    # the 2 cores differ by far more than the shift an energetics module makes
    assert whole['M_core'] - less['M_core'] > 1e3 * abs(shift) * less['M_core']


def test_a_resumed_row_with_an_inventory_below_0_is_checked_too(tmp_path):
    """The O of the silicate can outweigh the volatiles. The interior is then heavier than the
    planet, and a core of the whole mass is as wrong as with an inventory above 0."""
    from proteus.interior_struct.dummy import refuse_whole_mass_interior, solve_dummy_structure

    config, rows = _config(1.0), []
    for mass in (M_earth, M_earth + 1.0e22):
        row = {'O_kg_from_silicate': 1.0e22, 'M_volatile_change': 0.0}
        solve_dummy_structure(config, row, str(tmp_path), mass=mass)
        rows.append(row)
    assert rows[1]['M_core'] > rows[0]['M_core']
    refuse_whole_mass_interior(config, rows[1])
    with pytest.raises(RuntimeError, match='Cannot resume'):
        refuse_whole_mass_interior(config, rows[0])


def test_a_resumed_row_with_a_negligible_inventory_resumes(tmp_path):
    """A whole-mass row resumes at an inventory of 1e-7 of the planet mass, not at 1e-5."""
    from proteus.interior_struct.dummy import refuse_whole_mass_interior

    config = _config(1.0)
    small = _row_of_rule(config, tmp_path, 1e-7 * M_earth, True)
    refuse_whole_mass_interior(config, small)
    assert small['M_core'] > 0.0 and small['H_kg_total'] < 1e-6 * M_earth
    with pytest.raises(RuntimeError, match='Cannot resume'):
        refuse_whole_mass_interior(config, _row_of_rule(config, tmp_path, 1e-5 * M_earth, True))


@pytest.mark.physics_invariant
def test_the_resume_check_takes_the_rock_an_impact_added_before_the_row(tmp_path):
    """A row solved at mass_tot plus accreted rock less the inventory resumes; a row of an
    interior at mass_tot plus that rock is refused."""
    from proteus.interior_struct.dummy import refuse_whole_mass_interior, solve_dummy_structure

    config, rock, inventory = _config(1.0), 0.1 * M_earth, 1e-3 * M_earth
    rows = []
    for mass in (M_earth + rock - inventory, M_earth + rock):
        row = {'H_kg_total': inventory, 'M_volatile_change': 0.0, 'M_accreted_rock': rock}
        solve_dummy_structure(config, row, str(tmp_path), mass=mass)
        rows.append(row)
    assert rows[1]['M_core'] > rows[0]['M_core']
    refuse_whole_mass_interior(config, rows[0])
    with pytest.raises(RuntimeError, match='Cannot resume'):
        refuse_whole_mass_interior(config, rows[1])


@pytest.mark.parametrize('fraction', [5e-7, 3e-6, 1e-3])
def test_the_resume_refusal_starts_at_an_inventory_of_1e_6_of_the_planet(tmp_path, fraction):
    """Rows above 1e-6 of the planet mass are refused only with the whole-mass core."""
    from proteus.interior_struct.dummy import refuse_whole_mass_interior

    config = _config(1.0)
    less = _row_of_rule(config, tmp_path, fraction * M_earth, whole_mass=False)
    refuse_whole_mass_interior(config, less)
    whole = _row_of_rule(config, tmp_path, fraction * M_earth, whole_mass=True)
    assert whole['M_core'] > less['M_core']
    if fraction > 1e-6:
        with pytest.raises(RuntimeError, match='Cannot resume'):
            refuse_whole_mass_interior(config, whole)
    else:
        refuse_whole_mass_interior(config, whole)


# Last rows of input/dummy.toml runs to 3 yr (M_core, inventory [kg]) with a whole-mass
# interior and with the interior less the inventory, for dummy, Aragog and SPIDER energetics.
_RUN_ROWS = [
    ('whole-mass-dummy', 2.1265577187058409e24, 3.6348354851879045e23, True),
    ('whole-mass-aragog', 2.1265577187058409e24, 3.811375951417069e23, True),
    ('whole-mass-spider', 2.1265584596423236e24, 3.6348354851879045e23, True),
    ('less-inventory-dummy', 1.999942579840143e24, 3.430275524870107e23, False),
    ('less-inventory-aragog', 1.999942579840143e24, 3.430275524870107e23, False),
    ('less-inventory-spider', 1.9999423544914068e24, 3.430275524870107e23, False),
]


@pytest.mark.parametrize('name, core, inventory, refused', _RUN_ROWS)
def test_a_resumed_run_row_is_refused_only_under_the_whole_mass_interior(
    name, core, inventory, refused
):
    """Stored run rows are refused only when their core is that of a whole-mass interior."""
    from proteus.interior_struct.dummy import refuse_whole_mass_interior

    config = _config(1.0)
    config.interior_struct.core_frac, config.interior_struct.core_frac_mode = 0.55, 'radius'
    hf_row = {'M_core': core, 'H_kg_total': inventory, 'M_volatile_change': 0.0}
    assert inventory > 1e-6 * M_earth, 'every stored row is above the resume threshold'
    if refused:
        with pytest.raises(RuntimeError, match='Cannot resume'):
            refuse_whole_mass_interior(config, hf_row)
    else:
        refuse_whole_mass_interior(config, hf_row)


@pytest.mark.parametrize('fraction', [1.0, 1.2])
@pytest.mark.parametrize('mode', ['mass', 'radius'])
def test_the_resume_check_refuses_an_inventory_that_leaves_no_interior(fraction, mode):
    """An inventory at or above mass_tot plus the accreted rock leaves no interior to resume."""
    from proteus.interior_struct.dummy import refuse_whole_mass_interior

    config = _config(1.0)
    config.interior_struct.core_frac = 0.325 if mode == 'mass' else 0.55
    config.interior_struct.core_frac_mode = mode
    rock = 0.1 * M_earth
    hf_row = {
        'M_core': 1e24,
        'H_kg_total': fraction * (M_earth + rock),
        'M_volatile_change': 0.0,
        'M_accreted_rock': rock,
    }
    assert hf_row['H_kg_total'] >= M_earth + rock
    with pytest.raises(RuntimeError, match='leaves no interior'):
        refuse_whole_mass_interior(config, hf_row)


@pytest.mark.parametrize('column', ['M_accreted_rock', 'H_kg_total', 'M_core'])
def test_the_resume_check_refuses_a_non_finite_last_init_row(tmp_path, column):
    """A NaN in the rock, the inventory or the core of the last init row is refused."""
    from proteus.interior_struct.dummy import refuse_whole_mass_interior, solve_dummy_structure

    config, inventory = _config(1.0), 1e-3 * M_earth
    hf_row = {'H_kg_total': inventory, 'M_volatile_change': 0.0, 'M_accreted_rock': 0.0}
    solve_dummy_structure(config, hf_row, str(tmp_path), mass=M_earth - inventory)
    assert hf_row['M_core'] > 0.0
    refuse_whole_mass_interior(config, dict(hf_row))
    hf_row[column] = float('nan')
    with pytest.raises(RuntimeError, match='Cannot resume'):
        refuse_whole_mass_interior(config, hf_row)


@pytest.mark.physics_invariant
def test_the_resume_check_takes_the_ledger_of_the_row(tmp_path):
    """With 0.2 Earth masses removed from the ledger, a row solved at mass_tot plus the ledger
    less the inventory resumes, and a row solved without the ledger is refused."""
    from proteus.interior_struct.dummy import refuse_whole_mass_interior, solve_dummy_structure

    config, change, inventory = _config(1.0), -0.2 * M_earth, 1e-3 * M_earth
    rows = []
    for mass in (M_earth + change - inventory, M_earth - inventory):
        row = {'H_kg_total': inventory, 'M_volatile_change': change, 'M_accreted_rock': 0.0}
        solve_dummy_structure(config, row, str(tmp_path), mass=mass)
        rows.append(row)
    assert rows[1]['M_core'] > rows[0]['M_core']
    refuse_whole_mass_interior(config, rows[0])
    with pytest.raises(RuntimeError, match='Cannot resume'):
        refuse_whole_mass_interior(config, rows[1])


@pytest.mark.parametrize('m', [2.1, 0.79])
def test_a_dummy_solve_outside_the_noack_lasbleis_range_warns(tmp_path, caplog, m):
    """A structure solve outside the 0.8-2.0 Earth-mass fit range warns, also after the init stage."""
    from proteus.interior_struct.dummy import solve_dummy_structure

    hf_row = {}
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_struct.dummy'):
        solve_dummy_structure(_config(m), hf_row, str(tmp_path), mass=m * M_earth)
    assert 'outside the 0.8-2.0 M_earth range' in caplog.text
    assert hf_row['M_int'] == pytest.approx(m * M_earth, rel=1e-15)  # warned, still solved


@pytest.mark.parametrize('m', [2.0, 0.8, 0.8 * (1 + 1e-12), 1.0])
def test_a_dummy_solve_inside_the_noack_lasbleis_range_does_not_warn(tmp_path, caplog, m):
    """The range ends belong to the fit range."""
    from proteus.interior_struct.dummy import solve_dummy_structure

    hf_row = {}
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_struct.dummy'):
        solve_dummy_structure(_config(m), hf_row, str(tmp_path), mass=m * M_earth)
    assert 'outside' not in caplog.text
    assert hf_row['M_int'] == pytest.approx(m * M_earth, rel=1e-15)


def test_a_run_outside_the_noack_lasbleis_range_warns_once(tmp_path, caplog):
    """A row already outside the fit range does not warn again: 4 solves above 2 Earth masses
    and one secant solve below 0.8 give one warning each time the mass leaves the range."""
    from proteus.interior_struct.dummy import equilibrate_dummy_structure, solve_dummy_structure

    config, hf_row = _config(2.1), {'M_volatile_change': 0.0}
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_struct.dummy'):
        for m in (2.1, 2.2, 2.3, 2.4):
            solve_dummy_structure(config, hf_row, str(tmp_path), mass=m * M_earth)
        above = caplog.text.count('outside the 0.8-2.0 M_earth range')
        config, hf_row = _config(1.0), {'M_volatile_change': 0.0}
        _solve(config, hf_row, tmp_path)
        for _ in range(4):
            equilibrate_dummy_structure(
                config, hf_row, str(tmp_path), _linear_inventory(hf_row, 0.0, 0.7)
            )
    assert above == 1
    assert caplog.text.count('outside the 0.8-2.0 M_earth range') == 2


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mode', ['mass', 'radius'])
@pytest.mark.parametrize('m', [0.7, 2.4])
def test_the_dummy_core_density_closes_on_the_core_mass(tmp_path, mode, m):
    """4/3 pi R_core^3 core_density equals M_core, also outside the fit range."""
    import numpy as np

    from proteus.interior_struct.dummy import solve_dummy_structure

    config = _config(m)
    config.interior_struct.core_frac_mode = mode
    config.interior_struct.core_frac = 0.325 if mode == 'mass' else 0.55
    hf_row = {}
    solve_dummy_structure(config, hf_row, str(tmp_path), mass=m * M_earth)
    core = 4.0 / 3.0 * np.pi * hf_row['R_core'] ** 3 * hf_row['core_density']
    assert 0.0 < hf_row['R_core'] < hf_row['R_int']
    assert core == pytest.approx(hf_row['M_core'], rel=1e-12)


@pytest.mark.parametrize('mass_tot, warns', [(2.03, False), (2.2, True)])
def test_a_fresh_run_warns_on_the_solved_mass_only(tmp_path, caplog, mass_tot, warns):
    """The first solve of a fresh run, at the whole planet mass, neither warns nor records
    M_int_struct; the secant solve warns only when its own mass is outside the fit range."""
    from proteus.interior_struct.dummy import equilibrate_dummy_structure

    config, hf_row = _config(mass_tot), {'M_volatile_change': 0.0}
    with caplog.at_level('WARNING', logger='fwl.proteus.interior_struct.dummy'):
        _solve(config, hf_row, tmp_path)
        assert hf_row.get('M_int_struct', 0.0) == 0.0
        assert 'outside the 0.8-2.0' not in caplog.text
        equilibrate_dummy_structure(
            config, hf_row, str(tmp_path), _linear_inventory(hf_row, 0.0, 0.05)
        )
    assert hf_row['M_int_struct'] == hf_row['M_int']
    solved = f'interior mass {hf_row["M_int"] / M_earth:.3f} M_earth is outside'
    assert caplog.text.count('outside the 0.8-2.0') == caplog.text.count(solved) == int(warns)


def _resumed_helpfile(stored, init_inventory=1.0e22, last_rock=4.0e22):
    """A helpfile of 2 init rows and 1 later row; the init M_int is an Aragog mass."""
    import pandas as pd

    init = {'H_kg_total': init_inventory, 'M_volatile_change': -1.0e20}
    init |= {'M_accreted_rock': 1.5e22, 'M_int': 1.034 * M_earth, 'M_int_struct': 0.9 * M_earth}
    last = {'H_kg_total': 2.0e22, 'M_volatile_change': -2.0e20, 'M_int_struct': stored}
    last |= {'M_accreted_rock': last_rock, 'M_int': 1.1 * M_earth}
    hf_all = pd.DataFrame([init, init, last])
    return hf_all, hf_all.iloc[1].to_dict()


@pytest.mark.physics_invariant
@pytest.mark.parametrize('stored', [0.0, float('nan')])
def test_a_resumed_run_without_the_structure_mass_takes_it_from_the_mass_rule(stored):
    """A run saved without M_int_struct (zero fill) resumes with the mass rule of its last init
    row, not its M_int (an Aragog mass here), plus all the rock accreted up to the last row, in
    the row the loop reads; planet.mass_tot of the configuration holds none of that rock."""
    from proteus.interior_struct.dummy import restore_structure_mass

    hf_all, last_init = _resumed_helpfile(stored)
    restore_structure_mass(_config(1.0), hf_all, last_init)
    expected = M_earth + 4.0e22 - 1.0e20 - 1.0e22
    assert hf_all['M_int_struct'].iloc[-1] == pytest.approx(expected, rel=1e-15)
    assert hf_all['M_int'].iloc[-1] == 1.1 * M_earth


@pytest.mark.parametrize('stored', [-1.0, float('inf'), 0.95 * M_earth])
def test_a_resumed_run_keeps_a_stored_structure_mass(stored):
    """Only the zero fill is restored; a stored value stays, and a post-init impact refuses a
    negative or infinite one."""
    from proteus.interior_struct.dummy import restore_structure_mass

    hf_all, last_init = _resumed_helpfile(stored)
    restore_structure_mass(_config(1.0), hf_all, last_init)
    assert hf_all['M_int_struct'].iloc[-1] == stored
    assert hf_all['M_int_struct'].iloc[1] == 0.9 * M_earth


@pytest.mark.parametrize(
    'init_inventory, last_rock',
    [(2.0 * M_earth, 4.0e22), (1.0e22, float('inf')), (1.0e22, float('nan'))],
    ids=['no_interior', 'inf_rock', 'nan_rock'],
)
def test_a_resumed_run_whose_mass_rule_is_not_a_mass_is_refused(init_inventory, last_rock):
    """A rule that leaves no interior, or a non-finite rock on the last row, refuses the resume
    and names both rows; in a real resume refuse_whole_mass_interior and the accretion restore
    refuse the first and the NaN case earlier."""
    from proteus.interior_struct.dummy import restore_structure_mass

    hf_all, last_init = _resumed_helpfile(0.0, init_inventory, last_rock)
    with pytest.raises(RuntimeError, match='Cannot resume') as exc:
        restore_structure_mass(_config(1.0), hf_all, last_init)
    assert 'M_accreted_rock of the last row' in str(exc.value)


@pytest.mark.physics_invariant
def test_the_dummy_structure_records_the_mass_it_solved_for(tmp_path):
    """M_int_struct is the interior mass of the solve, which the Aragog energetics does not overwrite."""
    from proteus.interior_struct.dummy import solve_dummy_structure

    hf_row = {}
    solve_dummy_structure(_config(1.0), hf_row, str(tmp_path), mass=0.9 * M_earth)
    assert hf_row.get('M_int_struct') == pytest.approx(0.9 * M_earth, rel=1e-15)
    assert hf_row['M_int_struct'] == hf_row['M_int']


def test_another_structure_module_leaves_the_structure_mass_at_zero():
    """M_int_struct is a helpfile column, zero in a new row and zero-filled on resume, so a
    structure module other than the dummy leaves it at 0."""
    from proteus.utils.coupler import (
        RESUMABLE_ZERO_FILL_KEYS,
        GetHelpfileKeys,
        ZeroHelpfileRow,
    )

    assert 'M_int_struct' in GetHelpfileKeys()
    assert 'M_int_struct' in RESUMABLE_ZERO_FILL_KEYS
    assert ZeroHelpfileRow()['M_int_struct'] == 0.0


@pytest.mark.parametrize(
    'column, name',
    [
        ('M_accreted_rock', 'planet.mass_tot plus M_accreted_rock'),
        ('H_kg_total', 'volatile inventory'),
        ('M_core', 'M_core'),
        ('M_volatile_change', 'M_volatile_change'),
    ],
)
def test_the_resume_check_names_a_non_finite_input(tmp_path, column, name):
    """A NaN in the last init row is named in the refusal, not read as an inventory that
    leaves no interior."""
    from proteus.interior_struct.dummy import refuse_whole_mass_interior, solve_dummy_structure

    config, inventory = _config(1.0), 1e-3 * M_earth
    hf_row = {'H_kg_total': inventory, 'M_volatile_change': 0.0, 'M_accreted_rock': 0.0}
    solve_dummy_structure(config, hf_row, str(tmp_path), mass=M_earth - inventory)
    refuse_whole_mass_interior(config, dict(hf_row))  # the finite row resumes
    hf_row[column] = float('nan')
    with pytest.raises(RuntimeError, match=f'{name} of the last init row is not finite') as exc:
        refuse_whole_mass_interior(config, hf_row)
    assert 'leaves no interior' not in str(exc.value)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('trial, scale', [(2.0e24, 1.5), (0.0, 1.0)])
def test_the_mantle_split_takes_the_solved_mantle(trial, scale):
    """Melt and solid scale by the solved over the trial mantle, which keeps the melt
    fraction; a zero trial mantle leaves the split alone."""
    from proteus.interior_struct.dummy import rescale_mantle_split

    row = {'M_mantle': 3.0e24, 'M_mantle_liquid': 1.5e24, 'M_mantle_solid': 0.5e24}
    rescale_mantle_split(row, trial)
    assert row['M_mantle_liquid'] == pytest.approx(1.5e24 * scale, rel=1e-15)
    assert row['M_mantle_solid'] == pytest.approx(0.5e24 * scale, rel=1e-15)


@pytest.mark.parametrize('key', ['M_mantle_liquid', 'M_mantle_solid'])
def test_a_split_without_one_part_is_left_as_it_was(key):
    """A row that lacks the liquid or the solid mantle raises before the other part changes."""
    from proteus.interior_struct.dummy import rescale_mantle_split

    row = {'M_mantle': 3.0e24, 'M_mantle_liquid': 1.5e24, 'M_mantle_solid': 0.5e24}
    del row[key]
    before = dict(row)
    with pytest.raises(KeyError, match=key):
        rescale_mantle_split(row, 2.0e24)
    assert row == before
