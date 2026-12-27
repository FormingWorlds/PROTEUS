"""Tests of the dissolved volatiles that a wet structure holds against the booked masses."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

hypothesis = pytest.importorskip('hypothesis')
from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.interior_struct.held_volatiles import (  # noqa: E402
    HELD_RTOL,
    MAX_VOLATILE_FRACTION,
    booked_masses,
    expected_melt_share,
    held_error,
    melt_share,
    row_phases,
    spread,
)
from proteus.interior_struct.zalmoxis import build_volatile_profile  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

M_MANTLE = 4.0e24  # mantle mass of the row [kg]
WATER = 'PALEOS:H2O'
STATE = Path(__file__).parents[1] / 'data' / 'structure_melt' / 'thin_melt_layer.json'
CURVES = (lambda P: 2000.0, lambda P: 3000.0)  # solidus and liquidus, constant in P [K]


def _row(phi, w_melt=0.02, w_solid=0.001):
    """Row whose melt and solid hold the given water mass fractions [1]."""
    return {
        'M_mantle': M_MANTLE,
        'Phi_global': phi,
        'H2O_kg_liquid': w_melt * phi * M_MANTLE,
        'H2O_kg_solid': w_solid * (1.0 - phi) * M_MANTLE,
    }


def _held(profile, mantle, share, name=WATER):
    """Mass [kg] of a species in ``mantle`` kg with the melt ``share`` [1]."""
    return (share * profile.w_liquid[name] + (1.0 - share) * profile.w_solid[name]) * mantle


@pytest.mark.physics_invariant
@settings(max_examples=300, deadline=None)
@given(
    phi=st.floats(0.05, 1.0),
    share=st.floats(0.0, 1.0),
    growth=st.floats(0.05, 1.0),
    w_melt=st.floats(1.0e-5, 0.95),
    w_solid=st.floats(0.0, 0.95),
)
@example(phi=1.0, share=2.0**-52, growth=1.0, w_melt=0.0625, w_solid=0.0)
@example(phi=1.0, share=5e-324, growth=0.05, w_melt=0.1, w_solid=0.0)
@example(phi=1.0, share=1.0 - 2.0**-53, growth=0.05, w_melt=0.95, w_solid=0.0)
@example(phi=0.5, share=1.0e-16, growth=0.05, w_melt=0.95, w_solid=0.95)
def test_a_grown_mantle_holds_the_booked_water(phi, share, growth, w_melt, w_solid):
    """Mass conservation: a structure whose mantle grew by 5 to 100 % and that has any melt share
    holds the water that the row books, within 1e-9, and no phase has more than 0.95 of it. The
    fractions of the row alone hold the booked mass times the growth."""
    row = _row(phi, w_melt, w_solid)
    profile = build_volatile_profile(row, 'PALEOS:MgSiO3')
    grown = (1.0 + growth) * M_MANTLE
    booked = row['H2O_kg_liquid'] + row['H2O_kg_solid']
    assert _held(profile, grown, phi) / booked - 1.0 == pytest.approx(growth, rel=1e-6)

    masses = booked_masses(row)
    spread(profile, masses, grown, share)
    assert _held(profile, grown, share) == pytest.approx(booked, rel=1e-9)
    assert held_error(profile, masses, grown, share) < 1e-9
    for fractions in (profile.w_liquid, profile.w_solid):
        assert 0.0 <= fractions[WATER] <= MAX_VOLATILE_FRACTION * (1.0 + 1e-9)


def test_an_unchanged_structure_keeps_the_mass_fractions():
    """With the mantle mass and melt share of the row the fractions stay those of the row."""
    row = _row(0.4)
    profile = build_volatile_profile(row, 'PALEOS:MgSiO3')
    spread(profile, booked_masses(row), M_MANTLE, 0.4)
    assert profile.w_liquid[WATER] == pytest.approx(0.02, rel=1e-12)
    assert profile.w_solid[WATER] == pytest.approx(0.001, rel=1e-12)


def test_melt_that_shrinks_in_the_step_keeps_its_mass_fraction():
    """The melt share falls from 0.5 to 0.4 in the step: the booked mass is the fraction of the
    melt before times the melt now, 20 % below the mass that the row still lists."""
    row = _row(0.5, w_solid=0.0) | {'Phi_global': 0.4, '_Phi_global_prev': 0.5}
    melt, solid = booked_masses(row)[WATER]
    assert melt == pytest.approx(0.02 * 0.4 * M_MANTLE, rel=1e-12)
    assert melt == pytest.approx(0.8 * row['H2O_kg_liquid'], rel=1e-12)
    assert solid == pytest.approx(0.0, abs=1.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('full', [0, 1], ids=['full_melt', 'full_solid'])
def test_a_phase_without_room_gives_the_rest_to_the_other(full, caplog):
    """A phase of 0.005 of the mantle has room for 0.95 of its mass; the other phase takes the rest.
    2 species keep their mass ratio of 3 in the full phase and their total mass, also with a
    booked mass in the other phase, and a warning names the share that moves."""
    booked = {WATER: [3.0e22, 2.0e21], 'Chabrier:H': [1.0e22, 5.0e20]}
    share = 0.005 if full == 0 else 0.995
    masses = {name: tuple(m if full == 0 else m[::-1]) for name, m in booked.items()}
    profile = SimpleNamespace(w_liquid={}, w_solid={})
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.interior_struct.held_volatiles'):
        spread(profile, masses, M_MANTLE, share)
    small, large = (profile.w_liquid, profile.w_solid)[:: 1 if full == 0 else -1]
    assert sum(small.values()) == pytest.approx(MAX_VOLATILE_FRACTION, rel=1e-12)
    assert small[WATER] / small['Chabrier:H'] == pytest.approx(3.0, rel=1e-12)
    kept = 0.95 * 0.005 * M_MANTLE * np.array([0.75, 0.25])  # water and hydrogen [kg]
    rest = np.array([3.2e22, 1.05e22]) - kept
    assert [large[name] for name in booked] == pytest.approx(
        rest / (0.995 * M_MANTLE), rel=1e-9
    )
    moved = (4.0e22 - kept.sum()) / 4.25e22
    assert f'{moved:.2g} of the dissolved volatiles' in caplog.text


def test_volatiles_that_fit_move_nothing_and_give_no_warning(caplog):
    """With room in both phases each one holds its booked mass, without a warning."""
    profile = SimpleNamespace(w_liquid={}, w_solid={})
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.interior_struct.held_volatiles'):
        spread(profile, {WATER: (2.0e22, 1.0e22)}, M_MANTLE, 0.25)
    assert profile.w_liquid[WATER] == pytest.approx(0.02, rel=1e-12)
    assert profile.w_solid[WATER] == pytest.approx(1.0 / 300.0, rel=1e-12)
    assert caplog.text == ''


@pytest.mark.parametrize(
    ('booked', 'share'),
    [
        ((M_MANTLE, 0.0), 0.5),
        ((1e22, 0.0), float('nan')),
        ((float('nan'), 0.0), 0.5),
        ((0.0, float('nan')), 0.5),
        ((float('inf'), 0.0), 0.5),
        ((3e22, -1e22), 0.5),
        ((-1e21, 2e21), 0.5),
        ((1e22, 0.0), -0.1),
        ((1e22, 0.0), 1.1),
    ],
    ids=[
        'more_than_the_mantle',
        'share_nan',
        'melt_nan',
        'solid_nan',
        'melt_inf',
        'solid_negative',
        'melt_negative',
        'share_negative',
        'share_above_1',
    ],
)
def test_masses_that_do_not_fit_are_refused(booked, share):
    """A booked mass above the room of the mantle, below 0 or not finite, or a share off 0 to 1
    raises the error that a structure update answers with the structure before."""
    profile = SimpleNamespace(w_liquid={WATER: 0.3}, w_solid={WATER: 0.1})
    with pytest.raises(RuntimeError, match='do not fit'):
        spread(profile, {WATER: booked}, M_MANTLE, share)
    kept = [profile.w_liquid[WATER], profile.w_solid[WATER]]
    assert kept == pytest.approx([0.3, 0.1], rel=1e-15)


@pytest.mark.physics_invariant
def test_melt_share_weights_the_shells_by_mass():
    """Levels at enclosed masses 1, 2 and 5 with melt fractions 0, 1 and 1: the shells have the
    means 0.5 and 1 and the masses 1 and 3, so the share is 0.875; the mean over the levels,
    0.667, and equal shell weights, 0.75, fall outside."""
    T = np.array([1000.0, 3500.0, 3500.0])
    P = np.array([3.0e10, 2.0e10, 1.0e10])
    assert melt_share([1.0, 2.0, 5.0], P, T, CURVES) == pytest.approx(0.875, rel=1e-12)
    rising = (lambda p: 1.0e-7 * p, lambda p: 2.0e-7 * p)  # melt fractions 0, 0.75 and 1
    assert melt_share([1.0, 2.0, 5.0], P, T, rising) == pytest.approx(0.75, rel=1e-12)


@pytest.mark.parametrize('curves', [None, (None, None)], ids=['no_curves', 'empty_curves'])
def test_melt_share_without_melting_curves_is_one_half(curves):
    """Without melting curves Zalmoxis takes a melt fraction of 0.5 in every shell."""
    share = melt_share([1.0, 2.0, 4.0], [2e10, 1e10, 1e9], [5e3, 4e3, 1e3], curves)
    assert share == pytest.approx(0.5, rel=1e-15)
    assert melt_share([1.0, 2.0, 4.0], [2e10, 1e10, 1e9], [5e3, 4e3, 1e3], CURVES) > 0.6


@pytest.mark.parametrize('column', [0, 1, 2], ids=['mass', 'pressure', 'temperature'])
@pytest.mark.parametrize('bad', [float('nan'), float('inf')])
def test_a_level_that_is_not_finite_gives_no_melt_share(column, bad):
    """A level without a finite mass, pressure or temperature raises; the lever rule alone would
    give it a melt fraction of 0, 0.5 or 1."""
    levels = [[1.0, 2.0, 5.0], [3e10, 2e10, 1e10], [2500.0, 2400.0, 2300.0]]
    assert 0.3 < melt_share(*levels, CURVES) < 0.5
    levels[column][1] = bad
    with pytest.raises(RuntimeError, match='not finite'):
        melt_share(*levels, CURVES)


@pytest.mark.parametrize(
    ('row', 'expected'),
    [
        ({'M_mantle': 4e24, 'Phi_global': 0.3, 'M_mantle_liquid': 9e24}, (4e24, 0.3)),
        ({'M_mantle': 4e24, 'Phi_global': 1.2}, (4e24, 1.0)),
        ({'M_mantle': 4e24, 'Phi_global': -0.1}, (4e24, 0.0)),
        ({'M_mantle_liquid': 1e24, 'M_mantle_solid': 3e24}, (4e24, 0.25)),
        ({'M_mantle': 0.0, 'Phi_global': 0.5}, (0.0, 0.0)),
    ],
    ids=['global_melt', 'above_1', 'below_0', 'phase_masses', 'no_mantle'],
)
def test_row_phases_follow_the_fields_of_the_volatile_profile(row, expected):
    """The melt fraction of the row comes before the phase masses, clipped to 0 and 1."""
    mantle, share = row_phases(row)
    assert mantle == pytest.approx(expected[0], rel=1e-12)
    assert share == pytest.approx(expected[1], rel=1e-12)


@pytest.mark.parametrize(
    'row',
    [{'M_mantle': 4e24}, {'M_mantle': 0.0, 'Phi_global': 0.2}, {'Phi_global': 0.2}],
    ids=['no_melt_fraction', 'empty_mantle', 'no_mantle'],
)
def test_booked_masses_are_those_of_a_row_without_a_melt_fraction_or_a_mantle(row):
    """No melt fraction of a mantle: no step of freezing or melting moves the masses."""
    row = row | {'_Phi_global_prev': 0.8, 'H2O_kg_liquid': 3e21, 'H2O_kg_solid': 1e21}
    assert booked_masses(row)[WATER] == (3e21, 1e21)
    # With both, the melt that shrank to a quarter keeps a quarter of its water.
    melt = booked_masses(row | {'M_mantle': 4e24, 'Phi_global': 0.2})[WATER][0]
    assert melt == pytest.approx(0.75e21, rel=1e-12)


@pytest.mark.parametrize('field', ['H2O_kg_liquid', 'H2O_kg_solid'])
def test_a_water_mass_that_is_not_a_number_is_refused(field):
    """Without this check the structure would be solved as a dry one."""
    row = _row(0.5) | {field: np.nan}
    with pytest.raises(RuntimeError, match='do not fit'):
        build_volatile_profile(row, 'PALEOS:MgSiO3')


def _write_structure(outdir):
    """Structure file with 3 mantle levels; the outer shell has 1.5 times the mass of the inner."""
    r = np.cbrt([1.0, 2.0, 3.0]) * 3.0e6
    (outdir / 'data').mkdir()
    table = np.column_stack([r, [3e10, 2e10, 1e10], [2e3, 4e3, 5e3], [9.0] * 3, [2e3] * 3])
    np.savetxt(outdir / 'data' / 'zalmoxis_output.dat', table)
    return r


def test_expected_share_takes_the_temperature_that_is_handed_over(tmp_path):
    """The levels of the last structure have the melt fractions 0, 0.206 and 1 at their pressure
    and the temperature of the arrays, and the outer shell has 1.5 times the mass of the inner
    one; a function of the pressure gives 0.5 at each level. The row, 0.9, serves without a
    temperature source."""
    r = _write_structure(tmp_path)
    curves = (lambda P: 1.0e-7 * P, lambda P: 2.0e-7 * P)
    grid = np.array([r[0], r[2]])  # the temperature between its 2 points is interpolated
    arrays = (grid, np.array([3000.0, 2000.0]))
    middle = np.interp(r[1], *arrays)
    x = (middle - 2000.0) / 2000.0
    expected = (0.5 * x + 1.5 * 0.5 * (1.0 + x)) / 2.5
    outdir, row = str(tmp_path), _row(0.9)
    share = expected_melt_share(outdir, row, curves, None, arrays)
    assert share == pytest.approx(expected, rel=1e-9)
    assert share - 0.25 * (1.0 + 2.0 * x) > 0.02  # the share of equal shells
    share = expected_melt_share(outdir, row, curves, lambda ri, Pi: 1.5e-7 * Pi)
    assert share == pytest.approx(0.5, rel=1e-9)
    share = expected_melt_share(outdir, row, curves, lambda ri, Pi: 1.5e-7 * Pi, arrays)
    assert share == pytest.approx(expected, rel=1e-9)  # the arrays go first
    assert expected_melt_share(outdir, row, curves) == pytest.approx(0.9, rel=1e-15)


def _thin_layer_share(outdir, shift=0.0):
    """Melt share [1] of the stored structure with a melt layer thinner than its outer cell.

    ``shift`` [m] moves the surface, and the levels in proportion to their radius, against the
    temperature profile. Returns the share and the state.
    """
    from zalmoxis.melting_curves import (
        derive_solidus_from_liquidus,
        get_solidus_liquidus_functions,
    )

    state = json.loads(STATE.read_text())
    r = np.array(state['r']) * (1.0 + shift / state['r'][-1])
    liquidus = get_solidus_liquidus_functions('Stixrude14-solidus', 'PALEOS-liquidus')[1]
    curves = (derive_solidus_from_liquidus(liquidus, 0.8), liquidus)
    (outdir / 'data').mkdir(exist_ok=True)
    table = np.column_stack([r, state['P'], state['rho']])
    np.savetxt(outdir / 'data' / 'zalmoxis_output.dat', table)
    arrays = (np.array(state['r_T']), np.array(state['T']))
    share = expected_melt_share(
        str(outdir), _row(0.9), curves, None, arrays, state['surface_pressure']
    )
    return share, state


@pytest.mark.physics_invariant
def test_a_melt_layer_thinner_than_a_cell_has_the_melt_of_the_interior(tmp_path):
    """The outer cell is 54 km thick and the melt layer 53 km. The interior solver, with a mesh of
    its own, has a melt share of 0.01254; the trapezoid over the levels gives 0.0141."""
    pytest.importorskip('zalmoxis')
    share, state = _thin_layer_share(tmp_path)
    assert np.diff(state['r'])[-1] == pytest.approx(5.4e4, rel=0.01)
    assert share == pytest.approx(state['melt_share'], rel=0.02)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('shift', [-1000.0, 1000.0])
def test_the_melt_share_moves_with_the_radius_and_does_not_jump(tmp_path, shift):
    """1 km is 1.9 % of the melt layer. A radius that moves by it, as between 2 solves with
    another water content, moves the melt share by less than 2 %; at the levels alone it moves
    by 11 %, as 1 level changes between melt and solid."""
    pytest.importorskip('zalmoxis')
    moved, _ = _thin_layer_share(tmp_path, shift)
    share, _ = _thin_layer_share(tmp_path)
    assert moved == pytest.approx(share, rel=0.02)
    assert abs(moved / share - 1.0) > 0.005  # the share does follow the radius


def test_a_structure_without_a_mantle_has_no_melt_share():
    """Levels that enclose no mass between them have no mean melt fraction. The structure update
    catches a RuntimeError and keeps the last structure, a ZeroDivisionError ends the run."""
    P, T = [3e10, 2e10], [2500.0, 2500.0]
    with pytest.raises(RuntimeError, match='no mantle'):
        melt_share([2.0, 2.0], P, T, CURVES)
    assert melt_share([2.0, 2.1], P, T, CURVES) == pytest.approx(0.5, rel=1e-9)


def test_expected_share_takes_a_level_without_pressure_at_the_surface_pressure(tmp_path):
    """Melting curves of 0 K at zero pressure would make the cold outer level molten."""
    r = _write_structure(tmp_path)
    path = tmp_path / 'data' / 'zalmoxis_output.dat'
    table = np.loadtxt(path)
    table[-1, 1] = 0.0
    np.savetxt(path, table)
    curves = (lambda P: 2.0e-7 * P, lambda P: 3.0e-7 * P)
    source = (str(tmp_path), _row(0.9), curves, None, (r, np.full(3, 1500.0)))
    assert expected_melt_share(*source, surface_pressure=1.0e10) == pytest.approx(
        0.0, abs=1e-15
    )
    assert expected_melt_share(*source) == pytest.approx(0.3, rel=1e-9)


@pytest.mark.parametrize(
    'text',
    [
        None,
        '',
        '# header\n',
        '3.0e6 3e10 4e3 9.0 2e3\n',
        '3.0e6 3e10 4e3 9.0 2e3\n3.5e6 2e10\n',
        '3.0e6 3e10 4e3 9.0 2e3\n3.5e6 nan 4e3 9.0 2e3\n',
    ],
    ids=['no_file', 'empty', 'header_only', 'one_level', 'cut_line', 'nan'],
)
@pytest.mark.filterwarnings('ignore:loadtxt')
def test_without_a_usable_structure_file_the_row_gives_the_share(tmp_path, text):
    """No file, or one without 2 complete levels, is no earlier structure: the melt share of the
    row, 0.7, is the estimate, from arrays and from a function."""
    (tmp_path / 'data').mkdir()
    if text is not None:
        (tmp_path / 'data' / 'zalmoxis_output.dat').write_text(text)
    arrays = (np.array([1.0e6, 9.0e6]), np.array([3000.0, 3000.0]))
    share = expected_melt_share(str(tmp_path), _row(0.7), CURVES, None, arrays)
    assert share == pytest.approx(0.7, rel=1e-15)
    share = expected_melt_share(str(tmp_path), _row(0.7), CURVES, lambda r, P: 3000.0)
    assert share == pytest.approx(0.7, rel=1e-15)


@pytest.mark.physics_invariant
def test_held_error_counts_melt_and_solid_apart():
    """Water spread for a melt share of 0.5 in a structure of share 0.8: with equal fractions the
    total is right, but the melt holds 1.6 and the solid 0.4 times its booked mass, 0.3 of the
    total each. The error of a share of 0.505 with all water in the melt is 0.01."""
    booked = {WATER: (4.0e22, 4.0e22)}
    profile = SimpleNamespace(w_liquid={}, w_solid={})
    spread(profile, booked, M_MANTLE, 0.5)
    assert _held(profile, M_MANTLE, 0.8) == pytest.approx(8.0e22, rel=1e-12)
    assert held_error(profile, booked, M_MANTLE, 0.8) == pytest.approx(0.3, rel=1e-9)
    booked = {WATER: (4.0e22, 0.0), 'Chabrier:H': (0.0, 0.0)}
    spread(profile, booked, M_MANTLE, 0.5)
    assert held_error(profile, booked, M_MANTLE, 0.505) == pytest.approx(0.01, rel=1e-9)
    assert held_error(profile, booked, 1.02 * M_MANTLE, 0.5) == pytest.approx(0.02, rel=1e-9)
    assert HELD_RTOL == pytest.approx(0.01, rel=1e-15)


@pytest.mark.physics_invariant
def test_held_error_counts_the_mass_of_both_phases_together():
    """A melt share of 0.01033 in place of 0.01000 and 0.2 % more mantle: the melt holds 0.98 %
    and the solid 0.12 % too much of 1e21 kg of water. Each is below the limit of 1 %, and the
    mantle holds 1.10 % too much."""
    booked = {WATER: (2.8e20, 7.2e20), 'Chabrier:H': (1.0e20, 1.0e18)}
    profile = SimpleNamespace(w_liquid={}, w_solid={})
    spread(profile, booked, M_MANTLE, 0.01)
    mantle, share = 1.002 * M_MANTLE, 0.01033
    phases = np.array([share, 1.0 - share]) * mantle
    held = phases * [profile.w_liquid[WATER], profile.w_solid[WATER]]
    apart = np.abs(held - booked[WATER]) / 1.0e21
    assert np.max(apart) < HELD_RTOL < held.sum() / 1.0e21 - 1.0
    water = {WATER: booked[WATER]}
    assert held_error(profile, water, mantle, share) == pytest.approx(0.0110, abs=5e-5)
