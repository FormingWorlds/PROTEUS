"""Tests of the dissolved volatiles that a wet structure holds against the booked masses."""

from __future__ import annotations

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
    held_masses,
    melt_share,
    row_phases,
    spread,
)
from proteus.interior_struct.zalmoxis import build_volatile_profile  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

M_MANTLE = 4.0e24  # mantle mass of the row [kg]
WATER = 'PALEOS:H2O'


def _row(phi, w_melt=0.02, w_solid=0.001, **extra):
    """Row whose melt and solid hold the given water mass fractions [1]."""
    return {
        'M_mantle': M_MANTLE,
        'Phi_global': phi,
        'H2O_kg_liquid': w_melt * phi * M_MANTLE,
        'H2O_kg_solid': w_solid * (1.0 - phi) * M_MANTLE,
    } | extra


def _curves(solidus=2000.0, liquidus=3000.0):
    """Melting curves that do not depend on the pressure [K]."""
    return (lambda P: solidus, lambda P: liquidus)


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None)
@given(
    phi=st.floats(0.05, 1.0),
    share=st.floats(0.0, 1.0),
    growth=st.floats(0.05, 1.0),
    w_melt=st.floats(1.0e-5, 0.1),
    w_solid=st.floats(0.0, 0.05),
)
@example(phi=1.0, share=2.0**-52, growth=1.0, w_melt=0.0625, w_solid=0.0)
def test_a_grown_mantle_holds_the_booked_water(phi, share, growth, w_melt, w_solid):
    """Mass conservation: a structure whose mantle grew by 5 to 100 % and that has any melt share
    holds the water that the row books, within 1e-9. The fractions of the row alone hold the
    booked mass times the growth, more than 4 % off for the same melt share."""
    row = _row(phi, w_melt, w_solid)
    profile = build_volatile_profile(row, 'PALEOS:MgSiO3')
    grown = (1.0 + growth) * M_MANTLE
    old = held_masses(profile, grown, phi)[WATER]
    booked = row['H2O_kg_liquid'] + row['H2O_kg_solid']
    assert old / booked - 1.0 == pytest.approx(growth, rel=1e-6)

    target = spread(profile, booked_masses(profile, row), grown, share)
    held = held_masses(profile, grown, share)[WATER]
    assert held == pytest.approx(booked, rel=1e-9)
    assert target[WATER] == pytest.approx(booked, rel=1e-9)
    for fractions in (profile.w_liquid, profile.w_solid):
        assert 0.0 <= fractions[WATER] <= MAX_VOLATILE_FRACTION * (1.0 + 1e-9)


def test_an_unchanged_structure_keeps_the_mass_fractions():
    """With the mantle mass and melt share of the row the fractions stay those of the row."""
    row = _row(0.4)
    profile = build_volatile_profile(row, 'PALEOS:MgSiO3')
    spread(profile, booked_masses(profile, row), M_MANTLE, 0.4)
    assert profile.w_liquid[WATER] == pytest.approx(0.02, rel=1e-12)
    assert profile.w_solid[WATER] == pytest.approx(0.001, rel=1e-12)


def test_melt_that_shrinks_in_the_step_keeps_its_mass_fraction():
    """The melt share falls from 0.5 to 0.4 in the step: the booked mass is the fraction of the
    melt before times the melt now, 20 % below the mass that the row still lists."""
    row = _row(0.5, w_solid=0.0) | {'Phi_global': 0.4, '_Phi_global_prev': 0.5}
    profile = build_volatile_profile(row, 'PALEOS:MgSiO3')
    melt, solid = booked_masses(profile, row)[WATER]
    assert melt == pytest.approx(0.02 * 0.4 * M_MANTLE, rel=1e-12)
    assert melt == pytest.approx(0.8 * row['H2O_kg_liquid'], rel=1e-12)
    assert solid == 0.0


def test_a_phase_without_room_gives_the_rest_to_the_other():
    """A melt share of 0.001 has room for 0.95 of its mass; the solid takes the rest, and the
    warning names it."""
    profile = SimpleNamespace(w_liquid={WATER: 0.0}, w_solid={WATER: 0.0})
    target = spread(profile, {WATER: (0.05 * M_MANTLE, 0.0)}, M_MANTLE, 0.001)
    assert profile.w_liquid[WATER] == pytest.approx(MAX_VOLATILE_FRACTION, rel=1e-12)
    rest = 0.05 - 0.001 * MAX_VOLATILE_FRACTION
    assert profile.w_solid[WATER] == pytest.approx(rest / 0.999, rel=1e-12)
    assert target[WATER] == pytest.approx(0.05 * M_MANTLE, rel=1e-12)


def test_the_species_share_the_room_in_proportion():
    """Two species in a melt that is too small keep their mass ratio in both phases."""
    names = {WATER: (3.0e22, 0.0), 'Chabrier:H': (1.0e22, 0.0)}
    profile = SimpleNamespace(w_liquid=dict.fromkeys(names, 0.0), w_solid={})
    spread(profile, names, M_MANTLE, 0.005)
    assert sum(profile.w_liquid.values()) == pytest.approx(MAX_VOLATILE_FRACTION, rel=1e-12)
    for fractions in (profile.w_liquid, profile.w_solid):
        assert fractions[WATER] / fractions['Chabrier:H'] == pytest.approx(3.0, rel=1e-12)


@pytest.mark.parametrize(
    ('booked', 'share'),
    [
        ((M_MANTLE, 0.0), 0.5),
        ((1e22, 0.0), float('nan')),
        ((float('nan'), 0.0), 0.5),
        ((1e22, 0.0), -0.1),
        ((1e22, 0.0), 1.1),
    ],
    ids=['more_than_the_mantle', 'share_nan', 'mass_nan', 'share_negative', 'share_above_1'],
)
def test_masses_that_do_not_fit_are_refused(booked, share):
    """A booked mass above the room of the mantle, or a value that is not a number, raises."""
    profile = SimpleNamespace(w_liquid={WATER: 0.3}, w_solid={WATER: 0.1})
    with pytest.raises(ValueError, match='do not fit'):
        spread(profile, {WATER: booked}, M_MANTLE, share)
    assert (profile.w_liquid[WATER], profile.w_solid[WATER]) == (0.3, 0.1)


@pytest.mark.physics_invariant
def test_melt_share_weights_the_shells_by_mass():
    """Levels at enclosed masses 1, 2 and 5 with melt fractions 0, 1 and 1 above a core of mass
    1: the shells have the means 0.5 and 1 and the masses 1 and 3, so the share is 0.875; the
    mean over the levels, 0.667, falls outside. Levels inside the core do not count."""
    T = np.array([1000.0, 3500.0, 3500.0])
    P = np.array([3.0e10, 2.0e10, 1.0e10])
    assert melt_share([1.0, 2.0, 5.0], P, T, _curves()) == pytest.approx(0.875, rel=1e-12)
    core = melt_share([0.0, 1.0, 2.0, 5.0], [9e10, *P], [6000.0, *T], _curves(), cmb_mass=1.0)
    assert core == pytest.approx(0.875, rel=1e-12)


def test_melt_share_without_melting_curves_is_one_half():
    """Without melting curves Zalmoxis takes a melt fraction of 0.5 in every shell."""
    assert melt_share([1.0, 2.0], [2e10, 1e10], [5e3, 4e3], None) == pytest.approx(0.5)
    assert melt_share([1.0, 2.0], [2e10, 1e10], [5e3, 4e3], (None, None)) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ('row', 'expected'),
    [
        ({'M_mantle': 4e24, 'Phi_global': 0.3, 'M_mantle_liquid': 9e24}, (4e24, 0.3)),
        ({'M_mantle': 4e24, 'Phi_global': 1.2}, (4e24, 1.0)),
        ({'M_mantle_liquid': 1e24, 'M_mantle_solid': 3e24}, (4e24, 0.25)),
    ],
    ids=['global_melt_fraction', 'fraction_above_1', 'phase_masses'],
)
def test_row_phases_follow_the_fields_of_the_volatile_profile(row, expected):
    """The melt fraction of the row comes before the phase masses, clipped to 0 and 1."""
    assert row_phases(row) == pytest.approx(expected, rel=1e-12)


def _write_structure(outdir):
    """Structure file with 3 mantle levels of equal density; the shells have equal volume."""
    r = np.cbrt([1.0, 2.0, 3.0]) * 3.0e6
    (outdir / 'data').mkdir()
    table = np.column_stack([r, [3e10, 2e10, 1e10], [4e3] * 3, [9.0] * 3, [2e3] * 3])
    np.savetxt(outdir / 'data' / 'zalmoxis_output.dat', table)
    return r


def test_expected_share_takes_the_temperature_that_is_handed_over(tmp_path):
    """Melt fractions 0, 0 and 1 at 3 levels with equal shells give 0.25, from arrays and from a
    function; the melt share of the row (0.9) serves only without an earlier structure."""
    row = _row(0.9)
    arrays = (np.array([1.0e6, 9.0e6]), np.array([3000.0, 3000.0]))
    assert expected_melt_share(str(tmp_path), row, _curves(), None, arrays) == 0.9
    r = _write_structure(tmp_path)
    T = np.array([1500.0, 2000.0, 3000.0])
    from_arrays = expected_melt_share(str(tmp_path), row, _curves(), None, (r, T))
    from_function = expected_melt_share(
        str(tmp_path), row, _curves(), lambda ri, Pi: np.interp(ri, r, T)
    )
    assert from_arrays == pytest.approx(0.25, rel=1e-6)
    assert from_function == pytest.approx(0.25, rel=1e-6)
    assert expected_melt_share(str(tmp_path), row, _curves()) == 0.9


def test_an_empty_structure_file_gives_the_share_of_the_row(tmp_path):
    """A structure file without rows is no earlier structure."""
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / 'zalmoxis_output.dat').write_text('')
    arrays = (np.array([1.0e6, 9.0e6]), np.array([3000.0, 3000.0]))
    assert expected_melt_share(str(tmp_path), _row(0.7), _curves(), None, arrays) == 0.7
    assert (tmp_path / 'data' / 'zalmoxis_output.dat').stat().st_size == 0


def test_held_error_is_the_largest_miss_of_a_booked_species():
    """The largest relative miss counts; a species without booked mass does not."""
    target = {'a': 2.0, 'b': 1.0, 'c': 0.0}
    assert held_error(target, {'a': 2.02, 'b': 0.97, 'c': 1.0}) == pytest.approx(0.03)
    assert held_error({'c': 0.0}, {'c': 1.0}) == 0.0
    assert HELD_RTOL == 1.0e-2
