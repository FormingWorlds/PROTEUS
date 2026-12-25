"""
Unit tests for proteus.outgas.dummy module.

Parameterized volatile partitioning without thermodynamic solver.
Splits elemental budgets between atmosphere and melt using melt-fraction-
dependent partition coefficient: f_dissolved = Phi_global, f_atm = 1 - Phi_global.

Physics tested:
- Melt fraction partitioning (Phi_global -> f_dissolved/f_atm)
- Element to species conversion (H->H2O, C->CO2, N->N2, S->SO2)
- Thin-atmosphere pressure: P = m*g / (4*pi*R^2)
- VMR = P_species / P_total
- Mean molecular weight from VMRs
- Mass conservation across reservoirs
- Edge cases: fully molten, fully solid, zero inventory, zero gravity, clamping
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

pytest.importorskip('hypothesis')
from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.outgas.common import expected_keys  # noqa: E402
from proteus.outgas.dummy import _ELEMENT_TO_SPECIES, calc_surface_pressures_dummy  # noqa: E402
from proteus.utils.constants import element_list, gas_list  # noqa: E402
from proteus.utils.helper import eval_gas_mmw  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


# Default planet parameters for tests
_R = 6.371e6
_g = 9.81
_area = 4.0 * np.pi * _R**2


def _make_hf_row(
    H_kg=1e20,
    C_kg=1e19,
    N_kg=1e18,
    S_kg=1e17,
    Phi_global=0.5,
    T_magma=3000.0,
    gravity=_g,
    R_int=_R,
):
    """Build a minimal hf_row for dummy outgas tests."""
    hf_row = {
        'T_magma': T_magma,
        'Phi_global': Phi_global,
        'gravity': gravity,
        'R_int': R_int,
        'H_kg_total': H_kg,
        'C_kg_total': C_kg,
        'N_kg_total': N_kg,
        'S_kg_total': S_kg,
    }
    for e in element_list:
        hf_row.setdefault(f'{e}_kg_total', 0.0)
    return hf_row


def _run(hf_row, initial=True):
    """Call dummy outgas with a mock config, in the init stage by default."""
    dirs = {'output': '/tmp/test'}
    config = MagicMock()
    calc_surface_pressures_dummy(dirs, config, hf_row, initial=initial)


def _expected_species_kg(element_kg, element):
    """Compute expected species kg from element kg using _ELEMENT_TO_SPECIES."""
    species, mass_frac = _ELEMENT_TO_SPECIES[element]
    return species, element_kg / mass_frac


# ---------------------------------------------------------------------------
# Key completeness
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_dummy_outgas_sets_all_expected_keys():
    """All keys from expected_keys() except M_atm must be present after the call.

    M_atm is set by the wrapper, not by the dummy module.
    """
    hf_row = _make_hf_row(H_kg=1e20, C_kg=1e19, N_kg=1e18, S_kg=1e17, Phi_global=0.3)
    _run(hf_row)

    missing = [k for k in expected_keys() if k != 'M_atm' and k not in hf_row]
    assert missing == [], f'Missing keys after dummy outgas: {missing}'
    # Discrimination guard: M_atm itself must remain absent, since the
    # dummy module's contract is to leave it for the wrapper. A regression
    # that started writing M_atm would also pass the missing-list check.
    assert 'M_atm' not in hf_row
    # Sanity: at least one canonical key actually got populated with a
    # nonzero value (a regression that wrote zeros for all expected_keys
    # would pass the presence check but break the contract).
    assert hf_row['P_surf'] > 0.0


# ---------------------------------------------------------------------------
# Partitioning
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_dummy_outgas_partitioning_half_molten():
    """Phi_global=0.5: f_atm = 0.1 + 0.9*(1-0.5) = 0.55."""
    H_kg = 1e20
    hf_row = _make_hf_row(H_kg=H_kg, Phi_global=0.5)
    _run(hf_row)

    _, H2O_kg = _expected_species_kg(H_kg, 'H')
    f_atm = 0.1 + 0.9 * 0.5
    assert hf_row['H2O_kg_atm'] == pytest.approx(f_atm * H2O_kg, rel=1e-10)
    assert hf_row['H2O_kg_liquid'] == pytest.approx((1.0 - f_atm) * H2O_kg, rel=1e-10)


@pytest.mark.unit
def test_dummy_outgas_fully_molten():
    """Phi_global=1.0: f_atm_floor=0.1, so 10% of volatiles in atmosphere."""
    hf_row = _make_hf_row(H_kg=1e20, C_kg=1e19, Phi_global=1.0)
    _run(hf_row)

    assert hf_row['P_surf'] > 0.0
    for s in gas_list:
        kg_total = hf_row.get(f'{s}_kg_total', 0.0)
        if kg_total > 0:
            assert hf_row[f'{s}_kg_atm'] == pytest.approx(0.1 * kg_total, rel=1e-10)
            assert hf_row[f'{s}_bar'] > 0.0


@pytest.mark.unit
def test_dummy_outgas_fully_solid():
    """Phi_global=0.0: all volatiles outgassed, zero dissolved."""
    hf_row = _make_hf_row(H_kg=1e20, C_kg=1e19, N_kg=1e18, S_kg=1e17, Phi_global=0.0)
    _run(hf_row)

    assert hf_row['P_surf'] > 0.0
    for s in ('H2O', 'CO2', 'N2', 'SO2'):
        assert hf_row[f'{s}_kg_liquid'] == pytest.approx(0.0, abs=1e-30)
        assert hf_row[f'{s}_kg_atm'] > 0.0


# ---------------------------------------------------------------------------
# Species mapping
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_dummy_outgas_species_mapping():
    """H->H2O, C->CO2, N->N2, S->SO2; unmapped species should be zero."""
    hf_row = _make_hf_row(H_kg=1e20, C_kg=1e19, N_kg=1e18, S_kg=1e17, Phi_global=0.0)
    _run(hf_row)

    for s in ('H2O', 'CO2', 'N2', 'SO2'):
        assert hf_row[f'{s}_kg_atm'] > 0.0

    unmapped = [s for s in gas_list if s not in ('H2O', 'CO2', 'N2', 'SO2')]
    for s in unmapped:
        assert hf_row[f'{s}_kg_atm'] == pytest.approx(0.0, abs=1e-30)


@pytest.mark.unit
def test_dummy_outgas_single_element_zero():
    """One element zero while others nonzero: only that species is absent."""
    hf_row = _make_hf_row(H_kg=1e20, C_kg=0, N_kg=1e18, S_kg=1e17, Phi_global=0.0)
    _run(hf_row)

    assert hf_row['CO2_kg_atm'] == pytest.approx(0.0, abs=1e-30)
    assert hf_row['CO2_bar'] == pytest.approx(0.0, abs=1e-30)
    assert hf_row['H2O_kg_atm'] > 0.0
    assert hf_row['N2_kg_atm'] > 0.0
    assert hf_row['SO2_kg_atm'] > 0.0


# ---------------------------------------------------------------------------
# Pressure calculation (exact values for all four elements)
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    'element,element_kg',
    [('H', 1e20), ('C', 1e19), ('N', 1e18), ('S', 1e17)],
)
def test_dummy_outgas_pressure_per_element(element, element_kg):
    """Verify P = m*g / (4*pi*R^2) for each element independently."""
    kwargs = {'H_kg': 0, 'C_kg': 0, 'N_kg': 0, 'S_kg': 0, 'Phi_global': 0.0}
    kwargs[f'{element[0]}_kg'] = element_kg
    hf_row = _make_hf_row(**kwargs)
    _run(hf_row)

    species, mass_frac = _ELEMENT_TO_SPECIES[element]
    species_kg = element_kg / mass_frac
    expected_P = species_kg * _g / _area * 1e-5
    assert hf_row['P_surf'] == pytest.approx(expected_P, rel=1e-8)
    assert hf_row[f'{species}_bar'] == pytest.approx(expected_P, rel=1e-8)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_dummy_outgas_pressure_sum():
    """P_surf = sum of all partial pressures.

    Dalton's law for partial pressures: total surface pressure is the
    additive sum of each species' contribution.
    """
    hf_row = _make_hf_row(H_kg=1e20, C_kg=1e19, N_kg=1e18, S_kg=1e17, Phi_global=0.3)
    _run(hf_row)

    p_sum = sum(hf_row[f'{s}_bar'] for s in gas_list)
    assert hf_row['P_surf'] == pytest.approx(p_sum, rel=1e-10)
    # Positivity guard: with nonzero H, C, N, S inventories at Phi=0.3,
    # the outgassed atmosphere must have strictly positive pressure.
    # A regression that left P_surf at zero would still pass the sum
    # equality above (0 == sum of zeros).
    assert hf_row['P_surf'] > 0.0
    # Scale guard: order of magnitude is ~10^1 bar at this inventory.
    # H_kg=1e20 partitioned 70% to atm gives ~7e19 kg H -> ~6.3e20 kg
    # H2O over a 5.1e14 m^2 surface at g=9.81 m/s^2: P_H2O ~ 12 bar.
    # A unit-conversion bug (Pa vs bar) would land at ~1.2e6 or ~1e-5.
    assert 1.0 < hf_row['P_surf'] < 1.0e3


# ---------------------------------------------------------------------------
# VMR
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_dummy_outgas_vmr_single_species():
    """Single-species atmosphere: VMR=1.0 for that species, 0 for others."""
    hf_row = _make_hf_row(H_kg=1e20, C_kg=0, N_kg=0, S_kg=0, Phi_global=0.0)
    _run(hf_row)

    assert hf_row['H2O_vmr'] == pytest.approx(1.0, abs=1e-10)
    for s in gas_list:
        if s != 'H2O':
            assert hf_row[f'{s}_vmr'] == pytest.approx(0.0, abs=1e-30)


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('melt', [0.0, 0.3, 1.0])
def test_dummy_outgas_mixing_ratios_are_mole_shares(melt):
    """Each mixing ratio is the share of the moles, and the pressures follow Dalton's law.

    5 mol of H per mol of C, 0.5 of N and 0.25 of S make 2.5 : 1 : 0.25 : 0.25 mol of
    H2O, CO2, N2 and SO2. The share of the mass would give CO2 0.39 in place of 0.25.
    """
    c_mol = 1.0e21
    budget = {'H': 5 * 1.008e-3, 'C': 12.011e-3, 'N': 0.5 * 14.007e-3, 'S': 0.25 * 32.060e-3}
    hf_row = _make_hf_row(
        **{f'{e}_kg': kg * c_mol for e, kg in budget.items()}, Phi_global=melt
    )
    _run(hf_row)

    moles = {'H2O': 2.5, 'CO2': 1.0, 'N2': 0.25, 'SO2': 0.25}
    column = sum(hf_row[f'{s}_kg_atm'] for s in moles)
    assert hf_row['P_surf'] == pytest.approx(column * _g / _area * 1e-5, rel=1e-12)
    for s, n in moles.items():
        assert hf_row[f'{s}_vmr'] == pytest.approx(n / 4.0, rel=1e-4), s
        assert hf_row[f'{s}_bar'] == pytest.approx(n / 4.0 * hf_row['P_surf'], rel=1e-4), s
    assert hf_row['atm_kg_per_mol'] == pytest.approx(
        column / sum(hf_row[f'{s}_mol_atm'] for s in moles), rel=1e-12
    )


_MASS = st.just(0.0) | st.floats(1.0e-3, 1.0e27)


@pytest.mark.unit
@pytest.mark.physics_invariant
@settings(max_examples=300, deadline=None, derandomize=True)
@given(H=_MASS, C=_MASS, N=_MASS, S=_MASS, melt=st.floats(-0.5, 1.5))
@example(H=0.0, C=0.0, N=0.0, S=0.0, melt=0.5)
@example(H=1.0e20, C=1.0e19, N=1.0e18, S=1.0e17, melt=0.5)
def test_dummy_outgas_shares_and_mean_molar_mass_follow_the_moles(H, C, N, S, melt):
    """For any element masses [kg] the shares and the mean molar mass are those of the moles,
    which the test makes from the mass of each gas and its molar mass."""
    hf_row = _make_hf_row(H_kg=H, C_kg=C, N_kg=N, S_kg=S, Phi_global=melt)
    _run(hf_row)

    kg = {s: hf_row[f'{s}_kg_atm'] for s in gas_list}
    mol = {s: m / eval_gas_mmw(s) if m > 0.0 else 0.0 for s, m in kg.items()}
    column, moles = sum(kg.values()), sum(mol.values())
    assert (moles > 0.0) == (H + C + N + S > 0.0)
    assert hf_row['P_surf'] == pytest.approx(column * _g / _area * 1e-5, rel=1e-12)
    assert hf_row['atm_kg_per_mol'] == pytest.approx(column / (moles or 1.0), rel=1e-12)
    for s, n in mol.items():
        share = n / (moles or 1.0)
        assert hf_row[f'{s}_vmr'] == pytest.approx(share, rel=1e-12), s
        assert hf_row[f'{s}_bar'] == pytest.approx(share * hf_row['P_surf'], rel=1e-12), s


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_dummy_outgas_vmr_sum_to_one():
    """VMRs must sum to 1.0 when P_surf > 0.

    Volume mixing ratio normalisation: VMRs sum to unity. Each individual
    VMR must lie in [0, 1].
    """
    hf_row = _make_hf_row(H_kg=1e20, C_kg=1e19, N_kg=1e18, S_kg=1e17, Phi_global=0.3)
    _run(hf_row)

    vmr_sum = sum(hf_row[f'{s}_vmr'] for s in gas_list)
    assert vmr_sum == pytest.approx(1.0, abs=1e-10)
    # Boundedness guard: every individual VMR must lie in [0, 1]. A
    # regression that produced a negative VMR for one species and a
    # compensating overshoot for another would still sum to 1.0 and
    # pass the closure above.
    for s in gas_list:
        vmr = hf_row[f'{s}_vmr']
        assert 0.0 <= vmr <= 1.0, f'{s}_vmr out of [0, 1]: {vmr}'
    # H2O dominates the inventory by mass (1e20 H_kg vs 1e19 C_kg). Its
    # VMR must be the largest of the four mapped species. A regression
    # that swapped element->species mapping would invert the ordering.
    assert hf_row['H2O_vmr'] > hf_row['CO2_vmr']
    assert hf_row['H2O_vmr'] > hf_row['N2_vmr']
    assert hf_row['H2O_vmr'] > hf_row['SO2_vmr']


# ---------------------------------------------------------------------------
# Mean molecular weight
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_dummy_outgas_mmw_single_species():
    """Pure H2O atmosphere: MMW = 18.015e-3 kg/mol.

    Limit case: with only H present and fully outgassed atmosphere,
    the mean molecular weight equals the H2O molar mass exactly.
    """
    hf_row = _make_hf_row(H_kg=1e20, C_kg=0, N_kg=0, S_kg=0, Phi_global=0.0)
    _run(hf_row)

    assert hf_row['atm_kg_per_mol'] == pytest.approx(18.015e-3, rel=1e-8)
    # Discrimination guard: a regression that returned the CO2 molar
    # mass (44.009e-3) or N2 (28.014e-3) would differ by more than a
    # factor of 1.5 from the H2O value. Pin the absolute scale.
    assert abs(hf_row['atm_kg_per_mol'] - 44.009e-3) > 1.0e-3
    assert abs(hf_row['atm_kg_per_mol'] - 28.014e-3) > 1.0e-3
    # Unit guard: a g/mol vs kg/mol mix-up would land at ~18.015
    # (three orders of magnitude off). Pin the order of magnitude.
    assert 1.0e-3 < hf_row['atm_kg_per_mol'] < 1.0e-1


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_dummy_outgas_mmw_multi_species():
    """Multi-species atmosphere: MMW = mass of the gas over its moles.

    Two-species mixture, worked out from the element budgets. The result must lie
    between the lightest and heaviest component (boundedness invariant).
    """
    hf_row = _make_hf_row(H_kg=1e20, C_kg=1e19, N_kg=0, S_kg=0, Phi_global=0.0)
    _run(hf_row)

    # With H and C only (Phi=0): the mass of H2O + CO2 over their moles
    _, H2O_kg = _expected_species_kg(1e20, 'H')
    _, CO2_kg = _expected_species_kg(1e19, 'C')
    n_H2O, n_CO2 = H2O_kg / eval_gas_mmw('H2O'), CO2_kg / eval_gas_mmw('CO2')
    expected_mmw = (H2O_kg + CO2_kg) / (n_H2O + n_CO2)
    assert hf_row['atm_kg_per_mol'] == pytest.approx(expected_mmw, rel=1e-8)
    # Boundedness invariant: the MMW of a mixture is bracketed by the
    # endmember molar masses. A regression that summed without weighting
    # by VMR (sum of all species molar masses) would exceed the upper bound.
    assert eval_gas_mmw('H2O') < hf_row['atm_kg_per_mol'] < eval_gas_mmw('CO2')
    # H2O dominates by VMR (H_kg/C_kg = 10), so the mixture MMW must
    # land closer to H2O than to CO2. A regression that inverted the
    # VMR weighting would land near CO2 instead.
    midpoint = 0.5 * (eval_gas_mmw('H2O') + eval_gas_mmw('CO2'))
    assert hf_row['atm_kg_per_mol'] < midpoint


# ---------------------------------------------------------------------------
# Mass conservation
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_dummy_outgas_species_mass_conservation():
    """Total = atm + liquid + solid for each active species."""
    hf_row = _make_hf_row(H_kg=1e20, C_kg=1e19, N_kg=1e18, S_kg=1e17, Phi_global=0.4)
    _run(hf_row)

    for s in ('H2O', 'CO2', 'N2', 'SO2'):
        total = hf_row[f'{s}_kg_total']
        parts = hf_row[f'{s}_kg_atm'] + hf_row[f'{s}_kg_liquid'] + hf_row[f'{s}_kg_solid']
        assert total == pytest.approx(parts, rel=1e-10), f'{s} mass not conserved'

        # Also verify the total matches the element-derived value
        for elem, (species, mass_frac) in _ELEMENT_TO_SPECIES.items():
            if species == s:
                expected_total = float(hf_row.get(f'{elem}_kg_total', 0.0)) / mass_frac
                assert total == pytest.approx(expected_total, rel=1e-10), (
                    f'{s} total does not match element budget'
                )


@pytest.mark.unit
def test_dummy_outgas_element_reservoir_consistency():
    """Element reservoir masses: atm + liquid should equal total for each element."""
    hf_row = _make_hf_row(H_kg=1e20, C_kg=1e19, N_kg=1e18, S_kg=1e17, Phi_global=0.3)
    _run(hf_row)

    for elem in ('H', 'C', 'N', 'S'):
        e_atm = hf_row[f'{elem}_kg_atm']
        e_liquid = hf_row[f'{elem}_kg_liquid']
        e_total = hf_row[f'{elem}_kg_total']
        assert e_atm + e_liquid == pytest.approx(e_total, rel=1e-10), (
            f'{elem} element reservoir not conserved'
        )
        assert e_atm > 0.0
        assert e_liquid > 0.0


@pytest.mark.unit
def test_dummy_outgas_mol_keys_set():
    """Molar amounts should be consistent with mass and molar mass."""
    hf_row = _make_hf_row(H_kg=1e20, C_kg=0, N_kg=0, S_kg=0, Phi_global=0.5)
    _run(hf_row)

    _, H2O_kg = _expected_species_kg(1e20, 'H')
    expected_mol = H2O_kg / eval_gas_mmw('H2O')
    f_atm = 0.1 + 0.9 * 0.5
    assert hf_row['H2O_mol_total'] == pytest.approx(expected_mol, rel=1e-8)
    assert hf_row['H2O_mol_atm'] == pytest.approx(f_atm * expected_mol, rel=1e-8)
    assert hf_row['H2O_mol_liquid'] == pytest.approx((1.0 - f_atm) * expected_mol, rel=1e-8)
    assert hf_row['H2O_mol_solid'] == pytest.approx(0.0, abs=1e-30)


# ---------------------------------------------------------------------------
# Oxygen accounting
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_dummy_outgas_oxygen_total():
    """O_kg_total = O_kg_atm + O_kg_liquid, with correct physical value."""
    hf_row = _make_hf_row(H_kg=1e20, C_kg=1e19, N_kg=0, S_kg=0, Phi_global=0.5)
    _run(hf_row)

    O_total = hf_row['O_kg_total']
    O_atm = hf_row['O_kg_atm']
    O_liquid = hf_row['O_kg_liquid']
    assert O_total == pytest.approx(O_atm + O_liquid, rel=1e-10)

    # Verify physical value: O from H2O + O from CO2
    _, H2O_kg = _expected_species_kg(1e20, 'H')
    _, CO2_kg = _expected_species_kg(1e19, 'C')
    O_from_H2O = H2O_kg * (15.999 / 18.015)
    O_from_CO2 = CO2_kg * (2 * 15.999 / 44.009)
    assert O_total == pytest.approx(O_from_H2O + O_from_CO2, rel=1e-6)


@pytest.mark.unit
def test_dummy_outgas_keeps_a_positive_oxygen_budget():
    """A positive saved O budget is an input and is kept as given, whatever O
    the outgassed species carry; only an empty one is derived from them."""
    hf_row = _make_hf_row(H_kg=1e20, C_kg=1e19, N_kg=0, S_kg=0, Phi_global=0.5)
    hf_row['O_kg_total'] = 7.0e21
    _run(hf_row)
    assert hf_row['O_kg_total'] == pytest.approx(7.0e21, rel=1e-15)
    assert hf_row['O_kg_atm'] + hf_row['O_kg_liquid'] < 1.0e21


@pytest.mark.unit
def test_dummy_outgas_derives_an_empty_oxygen_budget_only_in_the_init_stage():
    """In the init stage an empty O budget is derived from the outgassed species;
    an O budget that escape or a strip emptied later stays at 0. The atmosphere
    and melt still hold the stoichiometric O of the H2O, CO2 and SO2 built from
    H, C and S, which O_kg_total does not bound with the dummy outgassing."""
    initial = _make_hf_row(H_kg=1e20, C_kg=1e19, N_kg=0, S_kg=0, Phi_global=0.5)
    _run(initial)
    later = _make_hf_row(H_kg=1e20, C_kg=1e19, N_kg=0, S_kg=0, Phi_global=0.5)
    _run(later, initial=False)
    assert initial['O_kg_total'] == pytest.approx(
        initial['O_kg_atm'] + initial['O_kg_liquid'], rel=1e-12
    )
    assert initial['O_kg_total'] > 0.0
    assert later['O_kg_total'] == pytest.approx(0.0, abs=0.0)


@pytest.mark.unit
def test_an_impact_stripped_dummy_oxygen_budget_stays_empty_while_the_species_keep_their_o():
    """Known limit of the dummy outgassing: an impact that strips the whole O
    budget derived in the init stage leaves it 0, while the atmosphere and melt
    keep the stoichiometric O of the H2O and CO2 built from H and C."""
    from proteus.accretion.wrapper import _apply_volatile_consequences

    _, H2O_kg = _expected_species_kg(1e20, 'H')
    _, CO2_kg = _expected_species_kg(1e19, 'C')
    species_O = H2O_kg * (15.999 / 18.015) + CO2_kg * (2 * 15.999 / 44.009)
    hf_row = _make_hf_row(H_kg=1e20, C_kg=1e19, N_kg=0, S_kg=0, Phi_global=0.5)
    _run(hf_row)
    assert hf_row['O_kg_total'] == pytest.approx(species_O, rel=1e-6)
    hf_row['M_int'] = 4.0e24
    _apply_volatile_consequences(hf_row, {'O': hf_row['O_kg_total']}, {}, {}, 1.0)
    assert hf_row['O_kg_total'] == 0.0
    _run(hf_row, initial=False)
    assert hf_row['O_kg_total'] == pytest.approx(0.0, abs=0.0)
    assert hf_row['O_kg_atm'] + hf_row['O_kg_liquid'] == pytest.approx(species_O, rel=1e-6)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_dummy_outgas_zero_inventory():
    """Zero elemental inventory: zero pressures, zero species masses."""
    hf_row = _make_hf_row(H_kg=0, C_kg=0, N_kg=0, S_kg=0, Phi_global=0.5)
    _run(hf_row)

    assert hf_row['P_surf'] == pytest.approx(0.0, abs=1e-30)
    for s in gas_list:
        assert hf_row[f'{s}_kg_atm'] == pytest.approx(0.0, abs=1e-30)
        assert hf_row[f'{s}_bar'] == pytest.approx(0.0, abs=1e-30)


@pytest.mark.unit
def test_dummy_outgas_zero_gravity_rejected():
    """A non-positive gravity is rejected instead of silently zeroing pressures.

    Zero gravity is not a physical planet state; the previous graceful
    fallback hid upstream wiring bugs behind an all-zero pressure field.
    The error must name the offending value, and no partial output may
    leak: the inputs are rejected before any partitioning runs.
    """
    hf_row = _make_hf_row(H_kg=1e20, gravity=0.0, Phi_global=0.0)
    with pytest.raises(ValueError, match='gravity=0.0'):
        _run(hf_row)
    # Edge case just above the boundary: a tiny positive gravity is
    # accepted and produces finite, positive pressure.
    hf_row_ok = _make_hf_row(H_kg=1e20, gravity=1e-3, Phi_global=0.0)
    _run(hf_row_ok)
    assert hf_row_ok['P_surf'] > 0


@pytest.mark.unit
def test_dummy_outgas_phi_clamped_above():
    """Phi_global > 1 is clamped to 1: equivalent to fully molten."""
    hf_row_clamped = _make_hf_row(H_kg=1e20, Phi_global=1.5)
    hf_row_exact = _make_hf_row(H_kg=1e20, Phi_global=1.0)
    _run(hf_row_clamped)
    _run(hf_row_exact)

    assert hf_row_clamped['P_surf'] == pytest.approx(hf_row_exact['P_surf'], abs=1e-30)
    assert hf_row_clamped['H2O_kg_atm'] == pytest.approx(hf_row_exact['H2O_kg_atm'], abs=1e-30)


@pytest.mark.unit
def test_dummy_outgas_phi_clamped_below():
    """Phi_global < 0 is clamped to 0: equivalent to fully solid."""
    hf_row_clamped = _make_hf_row(H_kg=1e20, Phi_global=-0.5)
    hf_row_exact = _make_hf_row(H_kg=1e20, Phi_global=0.0)
    _run(hf_row_clamped)
    _run(hf_row_exact)

    assert hf_row_clamped['P_surf'] == pytest.approx(hf_row_exact['P_surf'], rel=1e-10)
    assert hf_row_clamped['H2O_kg_atm'] == pytest.approx(hf_row_exact['H2O_kg_atm'], rel=1e-10)
