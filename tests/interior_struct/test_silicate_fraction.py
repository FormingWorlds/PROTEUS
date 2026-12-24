"""Silicate mass fraction of a mantle that holds dissolved volatiles.

Source under test: ``proteus.interior_struct.silicate_fraction``. Invariants: the fraction lies in
(0, 1], it is 1 minus the volatile fractions that the density takes, and the density times the
fraction integrates to the silicate mass.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

pytest.importorskip('hypothesis')
pytest.importorskip('zalmoxis')

from hypothesis import given, settings
from hypothesis import strategies as st
from zalmoxis.mixing import VolatileProfile, parse_layer_components

from proteus.interior_struct.silicate_fraction import (
    check_silicate_mass,
    silicate_mass_fraction,
)
from proteus.interior_struct.zalmoxis import (
    build_volatile_profile,
    extend_mantle_eos_with_volatiles,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

MANTLE = 'PALEOS:MgSiO3'
CURVES = (lambda P: 3000.0, lambda P: 5000.0)  # solidus and liquidus [K]


def _profile(melt, solid):
    return VolatileProfile(w_liquid=melt, w_solid=solid, primary_component=MANTLE)


@pytest.mark.physics_invariant
def test_the_fraction_follows_the_melt_fraction_of_the_node():
    """4.21 % of water in the melt and 0.1 % in the solid: a molten, a half molten and a solid
    node hold 0.9579, the mean of the 2, and 0.999 of silicate."""
    profile = _profile({'PALEOS:H2O': 0.0421}, {'PALEOS:H2O': 0.001})
    f = silicate_mass_fraction(profile, [5e10] * 3, [6000.0, 4000.0, 2000.0], CURVES)
    np.testing.assert_allclose(f, [0.9579, 0.97845, 0.999], rtol=0, atol=1e-12)
    # The melt value on every node, or the melt fraction swapped with the solid one, fails.
    assert abs(f[1] - 0.9579) > 0.01
    assert f[2] > f[1] > f[0]


@pytest.mark.physics_invariant
def test_a_mantle_without_dissolved_volatiles_is_all_silicate():
    """No profile (a dry mantle) and a profile of zero fractions both give exactly 1."""
    pressure, temperature = np.linspace(1e11, 0.0, 7), np.linspace(6000.0, 2000.0, 7)
    dry = silicate_mass_fraction(None, pressure, temperature, None)
    empty = silicate_mass_fraction(
        _profile({'PALEOS:H2O': 0.0}, {'PALEOS:H2O': 0.0}), pressure, temperature, CURVES
    )
    np.testing.assert_array_equal(dry, np.ones(7))
    np.testing.assert_array_equal(empty, np.ones(7))


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'species', [('H2O',), ('H2',), ('H2O', 'H2')], ids=['water', 'hydrogen', 'both']
)
def test_the_species_are_those_of_the_density(species):
    """1 minus the fraction is the sum of the volatile fractions of the mixture whose density
    Zalmoxis takes, for each set of dissolved species; a list that lacks one species fails."""
    masses = {'H2O': (6.0e22, 2.0e21), 'H2': (9.0e21, 1.0e20)}
    row = {'M_mantle': 4.0e24, 'Phi_global': 0.6}
    for s in species:
        row[f'{s}_kg_liquid'], row[f'{s}_kg_solid'] = masses[s]
    profile = build_volatile_profile(row, MANTLE)
    mixture = parse_layer_components(extend_mantle_eos_with_volatiles(MANTLE, profile))
    assert len(mixture.components) == 1 + len(species)

    for temperature, phi in ((6000.0, 1.0), (3500.0, 0.25), (2000.0, 0.0)):
        f = silicate_mass_fraction(profile, [5e10], [temperature], CURVES)[0]
        parts = dict(zip(mixture.components, profile.apply_to_mixture(mixture, phi)))
        assert f == pytest.approx(parts.pop(MANTLE), abs=1e-14)
        assert 1.0 - f == pytest.approx(sum(parts.values()), abs=1e-14)


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None)
@given(
    melt=st.floats(0.0, 0.95),
    solid=st.floats(0.0, 0.95),
    temperature=st.floats(1.0, 2.0e4),
    pressure=st.floats(0.0, 1.0e13),
)
def test_the_fraction_stays_between_its_end_members(melt, solid, temperature, pressure):
    """For any water content up to the 95 % limit, the fraction is finite, in (0, 1], and
    between the values of the melt and of the solid."""
    profile = _profile({'PALEOS:H2O': melt}, {'PALEOS:H2O': solid})
    f = silicate_mass_fraction(profile, [pressure], [temperature], CURVES)
    assert np.all((f > 0.0) & (f <= 1.0))
    assert 1 - max(melt, solid) - 1e-12 <= f[0] <= 1 - min(melt, solid) + 1e-12


def _shell(water):
    """Radius, density and silicate fraction of a uniform shell with this water fraction, and
    its mass [kg]."""
    r = np.linspace(3.5e6, 6.4e6, 400)
    mass = 4.0 / 3.0 * np.pi * 4500.0 * (r[-1] ** 3 - r[0] ** 3)
    return r, np.full_like(r, 4500.0), np.full_like(r, 1.0 - water), mass


@pytest.mark.physics_invariant
def test_the_column_integrates_to_the_silicate_mass(caplog):
    """A uniform shell with 6 % of water, 5/6 of it in the melt, holds 94 % of its mass as
    silicate. Dissolved H2 that the density leaves out stays in the silicate; without the
    fraction the silicate mass is 6 / 94 too large, and a dry mantle subtracts nothing."""
    r, rho, f, mass = _shell(0.06)
    profile = _profile({'PALEOS:H2O': 0.06}, {'PALEOS:H2O': 0.06})
    row = {'H2O_kg_liquid': 0.05 * mass, 'H2O_kg_solid': 0.01 * mass}
    row |= {'H2_kg_liquid': 0.02 * mass, 'H2_kg_solid': 0.01 * mass}
    with caplog.at_level(logging.WARNING):
        excess = check_silicate_mass(r, rho, f, mass, profile, row)
        dry = check_silicate_mass(r, rho, np.ones_like(f), mass, None, row)
    assert (excess, dry) == pytest.approx((0.0, 0.0), abs=1e-5)
    assert not caplog.records
    without = check_silicate_mass(r, rho, np.ones_like(f), mass, profile, row)
    assert without == pytest.approx(0.06 / 0.94, rel=1e-4)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('sign', [-1.0, 1.0], ids=['too little', 'too much'])
def test_a_silicate_mass_beyond_the_tolerance_is_logged(sign, caplog):
    """The warning starts between 0.45 % and 0.55 %, on both sides, and gives the difference in
    percent."""
    r, rho, f, mass = _shell(0.0)
    with caplog.at_level(logging.WARNING):
        check_silicate_mass(r, rho, f, mass / (1.0 + sign * 4.5e-3), None, {})
        assert not caplog.records
        excess = check_silicate_mass(r, rho, f, mass / (1.0 + sign * 5.5e-3), None, {})
    assert excess == pytest.approx(sign * 5.5e-3, rel=0.01)
    assert len(caplog.records) == 1
    assert f'{100 * excess:+.2f} %' in caplog.text


def test_a_budget_that_is_not_a_number_is_logged(caplog):
    """A dissolved mass of NaN gives no difference to compare, which is logged as one beyond
    the tolerance."""
    r, rho, f, mass = _shell(0.06)
    profile = _profile({'PALEOS:H2O': 0.06}, {'PALEOS:H2O': 0.06})
    with caplog.at_level(logging.WARNING):
        excess = check_silicate_mass(r, rho, f, mass, profile, {'H2O_kg_liquid': np.nan})
    assert np.isnan(excess)
    assert len(caplog.records) == 1
