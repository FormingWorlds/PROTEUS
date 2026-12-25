"""Unit tests for ``proteus.utils.constants``.

Validates that physical constants are consistent with their reference
values (CODATA 2018 / IAU 2015 / IUPAC). These are reference-pinned
tests: each constant is compared against its published value with a
tolerance that covers known inter-source variation (e.g. truncation in
different published tables).

Invariants tested:
  - Positivity: all physical constants are strictly positive
  - Magnitude: each constant is within 0.1% of the CODATA/IAU/IUPAC value
  - Internal consistency: derived constants match their definitions
  - Structural: gas_list, vol_list, element_list are non-empty and contain
    expected species

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import pytest

from proteus.utils.constants import (
    AU,
    L_sun,
    M_earth,
    M_sun,
    R_earth,
    R_sun,
    const_c,
    const_G,
    const_h,
    const_k,
    const_Nav,
    const_R,
    const_sigma,
    element_list,
    element_mmw,
    gas_list,
    noble_gases,
    noble_solar_mass_ratio,
    secs_per_year,
    vap_element_list,
    vap_list,
    vol_element_list,
    vol_gas_list,
    vol_list,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


# -----------------------------------------------------------------------
# Fundamental constants (CODATA 2018)
# -----------------------------------------------------------------------


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_gravitational_constant():
    """G = 6.674e-11 m^3 kg^-1 s^-2 (CODATA 2018: 6.67430e-11).

    Discrimination: a CGS-vs-SI slip would give 6.674e-8 (factor 1000).
    A missing factor of 4*pi (Gaussian units) would give ~8.38e-10.
    """
    assert const_G == pytest.approx(6.674e-11, rel=1e-3)
    assert const_G > 0
    # Scale guard: SI, not CGS
    assert 1e-12 < const_G < 1e-10


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_stefan_boltzmann_constant():
    """sigma = 5.670e-8 W m^-2 K^-4 (CODATA 2018: 5.670374419e-8).

    Discrimination: a CGS slip (erg cm^-2 s^-1 K^-4) gives 5.67e-5.
    """
    assert const_sigma == pytest.approx(5.670e-8, rel=1e-3)
    assert const_sigma > 0
    assert 1e-9 < const_sigma < 1e-7


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_speed_of_light():
    """c = 2.998e8 m/s (exact: 299792458 m/s).

    Discrimination: km/s (2.998e5) or cm/s (2.998e10) are orders of
    magnitude off.
    """
    assert const_c == pytest.approx(2.99792458e8, rel=1e-9)
    assert const_c > 0
    assert 1e8 < const_c < 1e9


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_planck_constant():
    """h = 6.626e-34 J s (CODATA 2018: 6.62607015e-34, exact).

    Discrimination: erg-s (CGS) gives 6.626e-27.
    """
    assert const_h == pytest.approx(6.626e-34, rel=1e-3)
    assert const_h > 0
    assert 1e-35 < const_h < 1e-33


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_boltzmann_constant():
    """k_B = 1.381e-23 J/K (CODATA 2018: 1.380649e-23, exact).

    Discrimination: erg/K (CGS) gives 1.381e-16.
    """
    assert const_k == pytest.approx(1.381e-23, rel=1e-3)
    assert const_k > 0
    assert 1e-24 < const_k < 1e-22


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_gas_constant():
    """R = 8.314 J K^-1 mol^-1 (CODATA 2018: 8.314462618...).

    Discrimination: cal-based constant gives ~1.987 cal/(K mol).
    """
    assert const_R == pytest.approx(8.314, rel=1e-3)
    assert const_R > 0
    assert 5.0 < const_R < 15.0


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_avogadro_constant():
    """N_A = 6.022e23 mol^-1 (CODATA 2018: 6.02214076e23, exact).

    Discrimination: wrong exponent (6.022e22 or 6.022e24) is 10x off.
    """
    assert const_Nav == pytest.approx(6.022e23, rel=1e-3)
    assert const_Nav > 0
    assert 1e23 < const_Nav < 1e24


# -----------------------------------------------------------------------
# Astronomical constants (IAU 2015)
# -----------------------------------------------------------------------


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_solar_luminosity():
    """L_sun = 3.828e26 W (IAU 2015 Resolution B3 nominal).

    Discrimination: erg/s (CGS) gives 3.828e33, 7 orders off.
    """
    assert L_sun == pytest.approx(3.828e26, rel=1e-3)
    assert L_sun > 0
    assert 1e26 < L_sun < 1e27


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_solar_radius():
    """R_sun = 6.957e8 m (IAU 2015 Resolution B3 nominal).

    Discrimination: km (6.957e5) or cm (6.957e10) are orders off.
    """
    assert R_sun == pytest.approx(6.957e8, rel=1e-3)
    assert R_sun > 0
    assert 1e8 < R_sun < 1e9


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_solar_mass():
    """M_sun = 1.989e30 kg (IAU 2015: 1.98892e30 from GM_sun).

    Discrimination: grams (1.989e33) or Earth masses (3.0e-6) are
    orders of magnitude off.
    """
    assert M_sun == pytest.approx(1.989e30, rel=1e-3)
    assert M_sun > 0
    assert 1e30 < M_sun < 1e31


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_astronomical_unit():
    """1 AU = 1.496e11 m (IAU 2012 Resolution B2, exact: 149597870700 m).

    Discrimination: km (1.496e8) or cm (1.496e13) are orders off.
    """
    assert AU == pytest.approx(1.496e11, rel=1e-3)
    assert AU > 0
    assert 1e11 < AU < 1e12


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_earth_mass():
    """M_earth = 5.972e24 kg (IAU nominal).

    Discrimination: grams (5.972e27) or solar masses (~3e-6) are
    obviously wrong.
    """
    assert M_earth == pytest.approx(5.972e24, rel=1e-3)
    assert M_earth > 0
    assert 1e24 < M_earth < 1e25


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_earth_radius():
    """``R_earth`` is the mean radius of the GRS 80 ellipsoid to 0.1 km, for both definitions:
    the arithmetic mean (2a + b)/3 = 6371.009 km and the radius of the sphere of equal volume,
    (a^2 b)^(1/3) = 6371.001 km.

    The equatorial radius a is 1.1e-3 higher and the radius of curvature of the meridian at the
    equator, b^2/a = 6335.4 km, 5.6e-3 lower: both are far outside the limits.

    Reference: Moritz (2000), Geodetic Reference System 1980, J. Geod. 74, 128,
    https://doi.org/10.1007/s001900050278.
    """
    a = 6378137.0  # semi-major axis [m]
    b = a * (1.0 - 1.0 / 298.257222101)  # semi-minor axis [m]
    assert R_earth == pytest.approx((2.0 * a + b) / 3.0, rel=2e-6)
    assert R_earth**3 == pytest.approx(a**2 * b, rel=1e-6)
    assert abs(b**2 / a / R_earth - 1.0) > 5e-3


def test_proteus_and_zalmoxis_use_one_earth_radius():
    """A radius in Earth radii is the same length in the config, the logs and the plots of
    PROTEUS and of Zalmoxis. No tolerance: 2 values that differ at round-off are 2 sources."""
    from zalmoxis.constants import earth_radius

    assert R_earth == earth_radius
    assert R_earth > 0.0


# -----------------------------------------------------------------------
# Derived constants: internal consistency
# -----------------------------------------------------------------------


def test_secs_per_year_internal_consistency():
    """secs_per_year = 365.25 * 24 * 3600 = 31557600.

    Discrimination: a Julian year (365.25 d) vs a Gregorian year
    (365.2425 d) vs a tropical year (365.2422 d) differ by < 0.01%,
    but using 365 days flat gives 31536000 (0.07% low).
    """
    expected = 365.25 * 24.0 * 3600.0
    assert secs_per_year == pytest.approx(expected, rel=1e-12)
    # Scale guard: ~3.16e7, not 3.16e4 (hours) or 3.16e10
    assert 3e7 < secs_per_year < 4e7


# -----------------------------------------------------------------------
# Structural: species lists
# -----------------------------------------------------------------------


def test_vol_list_contains_expected_species():
    """vol_list contains the 11 volatile species tracked by PROTEUS.

    At minimum: H2O, CO2, H2, N2, O2.
    """
    assert len(vol_list) == 11
    for species in ('H2O', 'CO2', 'H2', 'N2', 'O2'):
        assert species in vol_list, f'Missing volatile: {species}'


def test_gas_list_extends_vol_list():
    """gas_list is built from vol_list, vap_list, and noble_gases, so it must
    be a superset of vol_list.
    """

    # check lengths
    assert len(gas_list) >= len(vol_list)

    # check presence of volatiles
    for species in vol_list:
        assert species in gas_list


def test_gas_list_extends_vap_list():
    """gas_list is built from vol_list, vap_list, and noble_gases, so it must
    be a superset of vap_list and of the noble gases.
    """

    # check lengths
    assert len(gas_list) >= len(vap_list)

    # check presence of vapour species
    for species in vap_list:
        assert species in gas_list

    # noble gases are full members of gas_list
    for species in noble_gases:
        assert species in gas_list


def test_gas_list_is_deduplicated_union_of_sources():
    """gas_list is the order-preserving, duplicate-free concatenation of
    vol_list, noble_gases, and vap_list, in that order.
    """
    sources = vol_list + noble_gases + vap_list

    # Set-equality: gas_list covers every source species and nothing extra.
    assert set(gas_list) == set(sources)

    # Deduplicated: no species repeats even though the raw concatenation may.
    assert len(gas_list) == len(set(gas_list))

    # Order-preserving: first-seen order of the concatenation is retained, so
    # the volatile block precedes the noble block precedes the vapour block.
    expected_order = list(dict.fromkeys(sources))
    assert gas_list == expected_order

    # Discrimination guard against a plain `set(...)` build, which would drop
    # ordering: the first species must be the first volatile, not whatever a
    # set happens to hash first, and the rock vapours must close the list.
    assert gas_list[0] == vol_list[0]
    assert gas_list[-len(vap_list) :] == vap_list
    # The noble block sits between the two, which pins all three positions
    # rather than only the ends.
    assert gas_list[len(vol_list) : len(vol_list) + len(noble_gases)] == noble_gases

    # Adversarial edge: injecting a cross-list duplicate collapses to one entry
    # and does not lengthen the result.
    seeded = [vol_list[0]] + vol_list + noble_gases + vap_list
    assert list(dict.fromkeys(seeded)) == gas_list


def test_vol_list_excludes_vap_list():
    """
    vol_list and vap_list are disjoint: volatiles vs vapour species.
    """

    # check lengths are both >0
    assert len(vol_list) > 0
    assert len(vap_list) > 0

    # check no overlap
    assert set(vol_list).isdisjoint(set(vap_list)), 'vol_list and vap_list should be disjoint'


def test_vol_gas_list_is_gas_list_without_rock_vapours():
    """vol_gas_list carries the volatiles and noble gases but no rock vapour.

    This is the species set summed into the M_vol_atm helpfile column, which is
    defined as the atmospheric mass of volatiles with vapours excluded. Getting
    the set wrong makes the M_vol_atm bookkeeping check in
    utils.coupler.assert_mass_conservation compare mismatched species sets.
    """
    # Exactly the non-vapour members of gas_list, order preserved.
    assert vol_gas_list == [s for s in gas_list if s not in vap_list]

    # The rock vapours are excluded and the noble gases are retained. These are
    # the two ways the set is plausibly built wrong.
    assert set(vol_gas_list).isdisjoint(set(vap_list))
    assert set(noble_gases) <= set(vol_gas_list)
    assert set(vol_list) <= set(vol_gas_list)

    # Boundedness: a strict, non-empty subset of gas_list. The strictness
    # matters because vol_gas_list == gas_list would silently fold rock vapour
    # into every M_vol_atm comparison.
    assert 0 < len(vol_gas_list) < len(gas_list)
    assert len(vol_gas_list) == len(gas_list) - len(vap_list)


def test_element_list_contains_expected_elements():
    """element_list contains the volatile-forming elements, the refractory
    elements, and the five noble gases tracked by PROTEUS.
    """
    for elem in (
        'H',
        'O',
        'C',
        'N',
        'S',
        'Si',
        'Mg',
        'Fe',
        'Na',
        'Al',
        'Ti',
        'Ca',
        'K',
        'He',
        'Ne',
        'Ar',
        'Kr',
        'Xe',
    ):
        assert elem in element_list
    # Noble gases are tracked as elements for the whole-planet mass balance.
    for gas in ('He', 'Ne', 'Ar', 'Kr', 'Xe'):
        assert gas in element_list

    # Discrimination guard: no accidental duplicates in the element list.
    assert len(set(element_list)) == len(element_list)


def test_element_list_is_deduplicated_union_of_sources():
    """element_list is the order-preserving, duplicate-free concatenation of
    vol_element_list, vap_element_list, and noble_gases.
    """
    sources = vol_element_list + vap_element_list + noble_gases

    # Set-equality: element_list covers every source element and nothing extra.
    assert set(element_list) == set(sources)

    # Deduplicated: no element repeats even though the raw concatenation may.
    assert len(element_list) == len(set(element_list))

    # Order-preserving: first-seen order of the concatenation is retained, so
    # the volatile block precedes the refractory block precedes the nobles.
    expected_order = list(dict.fromkeys(sources))
    assert element_list == expected_order

    # Discrimination guard against a plain `set(...)` build, which would drop
    # ordering: the first element must be the first volatile, not whatever a
    # set happens to hash first.
    assert element_list[0] == vol_element_list[0]
    assert element_list[-len(noble_gases) :] == noble_gases

    # Adversarial edge: injecting a cross-list duplicate collapses to one entry
    # and does not lengthen the result.
    seeded = ['H'] + vol_element_list + vap_element_list + noble_gases
    assert list(dict.fromkeys(seeded)) == element_list


def test_vap_list_includes_agni_species_with_thermo_support():
    """vap_list includes the AGNI refractory species PROTEUS has adopted.

    Only species AGNI itself ships thermodynamic data for were added (V, Mg2,
    VO, AlO, Na2, NaO); AGNI's `vaps_standard` list has further species
    (e.g. Cr, Li, NaCl) with no such data behind them, and those were
    deliberately excluded, so this pins the adopted set rather than the
    full AGNI list.
    """
    for species in ('V', 'Mg2', 'VO', 'AlO', 'Na2', 'NaO'):
        assert species in vap_list, f'Missing adopted refractory species: {species}'
        assert species in gas_list

    assert 'V' in vap_element_list
    assert 'V' in element_list
    assert 'Cl' not in vap_element_list
    assert 'Cl' not in element_list


def test_element_mmw_all_positive():
    """All molar masses in element_mmw are strictly positive.

    Positivity invariant: a zero or negative molar mass would cause
    division-by-zero in mole-to-mass conversions.
    """
    for elem, mmw in element_mmw.items():
        assert mmw > 0, f'Molar mass for {elem} is not positive: {mmw}'
        assert mmw < 1.0, f'Molar mass for {elem} implausibly large: {mmw} kg/mol'


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_noble_solar_mass_ratios_match_protosolar_abundances():
    """Pin the protosolar noble gas X/H mass ratios against Lodders (2003).

    The ratios are derived from the Lodders (2003) protosolar log abundances
    (H = 12): He 10.98, Ne 8.05, Ar 6.50, Kr 3.25, Xe 2.25, converted to X/H
    mass ratios via `10**(log - 12) * M_X / M_H`. Pinning each to a literal
    locks the constant so a later transcription or units slip fails here.

    Discrimination: the ratios span seven orders of magnitude (He of order
    0.1 down to Xe of order 1e-8), so a wrong-gas copy or a number-vs-mass
    ratio confusion (a factor of M_X/M_H, tens to over a hundred) lands far
    outside the per-gas scale guards below.
    """
    expected = {
        'He': 3.79e-1,
        'Ne': 2.25e-3,
        'Ar': 1.25e-4,
        'Kr': 1.48e-7,
        'Xe': 2.32e-8,
    }
    assert set(noble_solar_mass_ratio) == set(noble_gases)
    for gas, ref in expected.items():
        assert noble_solar_mass_ratio[gas] == pytest.approx(ref, rel=1e-2)

    # Independent order-of-magnitude guards per gas (helium is a major solar
    # constituent; xenon is a trace element ~7 orders below it). A wrong
    # exponent or a number-vs-mass slip fails these bounds.
    assert 3.0e-1 < noble_solar_mass_ratio['He'] < 4.5e-1
    assert 1.5e-3 < noble_solar_mass_ratio['Ne'] < 3.5e-3
    assert 8.0e-5 < noble_solar_mass_ratio['Ar'] < 2.0e-4
    assert 1.0e-7 < noble_solar_mass_ratio['Kr'] < 2.5e-7
    assert 1.0e-8 < noble_solar_mass_ratio['Xe'] < 4.0e-8
    # Ordering invariant: solar noble abundances fall monotonically from He to
    # Xe by mass, so a swapped pair would break the descent.
    ordered = [noble_solar_mass_ratio[g] for g in ('He', 'Ne', 'Ar', 'Kr', 'Xe')]
    assert ordered[0] > ordered[1] > ordered[2] > ordered[3] > ordered[4]


@pytest.mark.reference_pinned
def test_element_mmw_hydrogen():
    """Hydrogen molar mass = 1.008e-3 kg/mol (IUPAC: 1.008 g/mol).

    Discrimination: if stored in g/mol instead of kg/mol, the value
    would be 1.008 (3 orders of magnitude off).
    """
    assert element_mmw['H'] == pytest.approx(1.008e-3, rel=1e-3)
    # Scale guard: kg/mol, not g/mol
    assert element_mmw['H'] < 0.01
    assert element_mmw['H'] > 1e-4
