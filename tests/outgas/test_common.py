"""Unit tests for ``proteus.outgas.common``.

Exercises the ``expected_keys`` function, which constructs the list of
helpfile keys that the outgassing wrapper copies from the solver result
into hf_row.

Invariants tested:
  - Key completeness: all gas/element/reservoir combinations are present
  - Key uniqueness: no duplicates in the returned list
  - Structural: O2 and O follow distinct inclusion rules (issue #677)
  - Structural: element mass-ratio keys are symmetric-pair unique

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from proteus.escape.common import mass_threshold
from proteus.outgas.common import (
    RETURN_FACTOR,
    VOLATILE_ELEMENT_STOICH,
    expected_keys,
    set_element_ratios,
    solve_threshold,
)
from proteus.utils.constants import element_list, element_mmw, gas_list, noble_gases

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# -----------------------------------------------------------------------
# Key completeness
# -----------------------------------------------------------------------


def test_expected_keys_contains_gas_bar_and_vmr():
    """Every gas in gas_list has both a '_bar' and '_vmr' key.

    These hold the surface partial pressure [bar] and volume mixing
    ratio for each gas species.
    """
    keys = expected_keys()
    for gas in gas_list:
        assert f'{gas}_bar' in keys, f'Missing {gas}_bar key'
        assert f'{gas}_vmr' in keys, f'Missing {gas}_vmr key'
    # Discrimination: every gas_list species contributes exactly one _bar and
    # one _vmr key, so the counts match the species list one for one.
    bar_keys = [k for k in keys if k.endswith('_bar')]
    vmr_keys = [k for k in keys if k.endswith('_vmr')]
    assert len(bar_keys) == len(gas_list)
    assert len(vmr_keys) == len(gas_list)


def test_expected_keys_contains_gas_reservoir_keys():
    """Every gas has '_mol_<reservoir>' keys for all four reservoirs and
    '_kg_<reservoir>' for atm, liquid and solid. A reactive species also
    carries '_kg_total', but a noble gas does not: a noble gas is also an
    element, so its '_kg_total' is escape-owned rather than copied from the
    outgassing backend.
    """
    keys = expected_keys()
    reservoirs = ('atm', 'liquid', 'solid', 'total')
    for gas in gas_list:
        for res in reservoirs:
            assert f'{gas}_mol_{res}' in keys, f'Missing {gas}_mol_{res}'
            if res == 'total' and gas in noble_gases:
                assert f'{gas}_kg_{res}' not in keys, (
                    f'{gas}_kg_total is escape-owned and must not be copied'
                )
            else:
                assert f'{gas}_kg_{res}' in keys, f'Missing {gas}_kg_{res}'


def test_expected_keys_contains_element_reservoir_keys():
    """Element keys follow the issue #677 convention: atm, liquid,
    solid reservoirs for all elements, plus _kg_total only for O.

    Under the O-accounting fix, O_kg_total is written by the chemistry
    solver (from_O_budget restores it to the authoritative value after copy);
    other elements' _kg_total is owned by escape and must NOT be in
    this list.
    """
    keys = expected_keys()
    for e in element_list:
        for res in ('atm', 'liquid', 'solid'):
            assert f'{e}_kg_{res}' in keys, f'Missing {e}_kg_{res}'

    # O_kg_total IS in the list (issue #677: O is tracked by chemistry)
    assert 'O_kg_total' in keys
    # H_kg_total is NOT in the list (owned by escape)
    assert 'H_kg_total' not in keys
    assert 'C_kg_total' not in keys
    assert 'N_kg_total' not in keys


# -----------------------------------------------------------------------
# Key uniqueness
# -----------------------------------------------------------------------


def test_expected_keys_no_duplicates():
    """The returned key list has no duplicates.

    A duplicate would cause the copy loop to overwrite a value with
    itself (harmless but wasteful) and could mask a naming collision
    between gas and element keys.
    """
    keys = expected_keys()
    assert len(keys) == len(set(keys)), (
        f'Duplicate keys found: {[k for k in keys if keys.count(k) > 1]}'
    )
    assert len(keys) > 10  # structural: key set is non-trivial


# -----------------------------------------------------------------------
# Structural: scalar keys
# -----------------------------------------------------------------------


def test_expected_keys_contains_scalar_diagnostics():
    """The scalar diagnostic keys (P_surf, P_vol, P_vap, M_atm,
    atm_kg_per_mol, fO2_shift_IW_derived, O_res) are present.

    These are critical coupling variables between the outgassing
    solver and the main loop. P_vol/P_vap must be listed alongside
    P_surf so that run_desiccated (which zeroes every expected_keys()
    entry) resets the volatile/vapour partial-pressure split together
    with the total, instead of leaving one of the three stale.
    """
    keys = expected_keys()
    for k in (
        'P_surf',
        'P_vol',
        'P_vap',
        'M_atm',
        'atm_kg_per_mol',
        'fO2_shift_IW_derived',
        'O_res',
    ):
        assert k in keys, f'Missing scalar key: {k}'
    assert len(keys) > len(('P_surf', 'M_atm', 'atm_kg_per_mol'))  # more than just scalars


# -----------------------------------------------------------------------
# Structural: element mass-ratio keys
# -----------------------------------------------------------------------


def test_expected_keys_contains_element_ratio_keys():
    """Element mass-ratio keys (e.g. 'H/O_atm', 'C/N_atm') are
    present for all unordered pairs of distinct elements.

    The function generates one key per unordered pair (not both
    orderings), so the total count is C(n, 2) = n*(n-1)/2.
    """
    keys = expected_keys()
    n = len(element_list)
    expected_pair_count = n * (n - 1) // 2
    ratio_keys = [k for k in keys if k.endswith('_atm') and '/' in k]
    assert len(ratio_keys) == expected_pair_count, (
        f'Expected {expected_pair_count} ratio keys, got {len(ratio_keys)}'
    )
    # Each pair appears exactly once (not both A/B and B/A)
    pairs_seen = set()
    for k in ratio_keys:
        pair_str = k.replace('_atm', '')
        e1, e2 = pair_str.split('/')
        canonical = tuple(sorted([e1, e2]))
        assert canonical not in pairs_seen, f'Duplicate pair: {canonical}'
        pairs_seen.add(canonical)


def test_expected_keys_contains_every_atmosphere_mass_column():
    """The three atmosphere-mass columns are all listed, so a caller that zeroes
    ``expected_keys()`` empties the atmosphere consistently.

    ``M_atm`` sums every gas species, ``M_vol_atm`` sums the volatiles and noble
    gases only, and ``M_vaps`` holds the rock vapour. Leaving any of them out
    lets it go stale against the per-species masses it is derived from, which the
    runtime mass check reports as a bookkeeping inconsistency. Edge case: the
    per-species masses these are summed from must be listed too, or zeroing the
    aggregate alone would produce the mirror-image inconsistency.
    """
    keys = expected_keys()
    for key in ('M_atm', 'M_vol_atm', 'M_vaps'):
        assert key in keys, f'Missing atmosphere-mass column {key}'
    # The columns the aggregates are summed from are present, so the aggregate
    # and its parts can never be zeroed independently.
    for gas in gas_list:
        assert f'{gas}_kg_atm' in keys, f'Missing {gas}_kg_atm'
    # The partial pressures that split P_surf are listed for the same reason.
    for key in ('P_surf', 'P_vol', 'P_vap'):
        assert key in keys, f'Missing pressure column {key}'
    # No duplicates were introduced by adding the aggregates.
    assert len(keys) == len(set(keys))


def test_set_element_ratios_orients_and_floors_the_atmospheric_ratios():
    """{e2}/{e1}_atm is the mass of e2 over that of e1; a ratio with a side below
    1e-30 kg is 0; a ratio column absent from the row stays absent."""
    row = {f'{e}_kg_atm': 0.0 for e in element_list}
    row.update(
        {'C_kg_atm': 3.0e19, 'H_kg_atm': 1.0e18, 'N_kg_atm': 1.0e-31, 'S_kg_atm': 1.0e-20}
    )
    row.update(
        {'C/H_atm': -1.0, 'H/C_atm': -1.0, 'N/H_atm': -1.0, 'H/N_atm': -1.0, 'S/H_atm': -1.0}
    )
    set_element_ratios(row)
    assert row['C/H_atm'] == pytest.approx(30.0, rel=1e-15)
    assert row['H/C_atm'] == pytest.approx(1.0 / 30.0, rel=1e-15)
    assert row['N/H_atm'] == 0.0 and row['H/N_atm'] == 0.0
    assert row['S/H_atm'] == pytest.approx(
        1.0e-38, rel=1e-12, abs=0.0
    )  # 1e-20 kg is above the floor
    assert 'O/H_atm' not in row


def test_stoich_table_covers_exactly_the_volatile_species():
    """The composition table matches constants.vol_list exactly, and SiO vapour is not in it.

    A species of ``vol_list`` absent from the table would drop its element mass; an extra
    species would track an element the rest of the pipeline ignores.
    """
    from proteus.outgas.common import VOLATILE_ELEMENT_STOICH
    from proteus.utils.constants import element_mmw, vol_list

    assert set(VOLATILE_ELEMENT_STOICH) == set(vol_list)
    assert 'SiO' not in VOLATILE_ELEMENT_STOICH
    for comp in VOLATILE_ELEMENT_STOICH.values():
        assert all(element_mmw[el] > 0.0 for el in comp)


def test_the_trace_rule_holds_only_for_atmodeller_with_the_o_budget():
    """The predicate is a bool, true only for (atmodeller, from_O_budget), for any value."""
    pytest.importorskip('hypothesis')
    from hypothesis import example, given, settings
    from hypothesis import strategies as st

    from proteus.outgas.common import o_is_trace_constraint

    values = st.one_of(
        st.sampled_from(['atmodeller', 'calliope', 'dummy', 'from_O_budget', 'user_constant']),
        st.sampled_from(['Atmodeller', 'from_O_budget ', '']),
        st.text(max_size=20),
        st.none(),
        st.booleans(),
        st.floats(allow_nan=True),
    )

    @settings(max_examples=300, deadline=None, derandomize=True)
    @given(module=values, source=values)
    @example(module='atmodeller', source='from_O_budget')
    @example(module='calliope', source='from_O_budget')
    @example(module='atmodeller', source='user_constant')
    def check(module, source):
        cfg = SimpleNamespace(
            outgas=SimpleNamespace(module=module), planet=SimpleNamespace(fO2_source=source)
        )
        got = o_is_trace_constraint(cfg)
        assert type(got) is bool
        assert got == (module == 'atmodeller' and source == 'from_O_budget')

    check()


@pytest.mark.parametrize('element', 'HCNSO')
def test_an_element_returns_above_a_higher_threshold_than_it_leaves(element):
    """An element with any gas in the last row leaves at the threshold itself; without one it
    returns above ``RETURN_FACTOR`` times the threshold. A gas of another element does not
    count, nor does a gas that the caller names as no sign of the element."""
    gases = [s for s, atoms in VOLATILE_ELEMENT_STOICH.items() if element in atoms]
    row = {f'{s}_bar': 0.0 if s in gases else 10.0 for s in VOLATILE_ELEMENT_STOICH}
    limit = 1.0e15  # [kg]
    assert solve_threshold(row, element, limit) == RETURN_FACTOR * limit
    assert solve_threshold({}, element, limit) == RETURN_FACTOR * limit
    for s in gases:
        for bar in (1.0e-300, 5.0, float('nan')):  # an unreadable pressure is no absence
            assert solve_threshold(row | {f'{s}_bar': bar}, element, limit) == limit
        assert solve_threshold(row | {f'{s}_bar': 5.0}, element, limit, skip=(s,)) > limit


@pytest.mark.parametrize('element', 'HCNSO')
def test_the_higher_threshold_needs_an_atmosphere_above_the_threshold(element):
    """Without a gas of it in the last row, an element returns above the threshold itself up to
    an atmosphere of that mass, and above ``RETURN_FACTOR`` times it beside a heavier one or an
    unreadable mass."""
    limit = 1.0e15  # [kg]
    for m_atm in (0.0, 10.0, limit):
        assert solve_threshold({'M_atm': m_atm}, element, limit) == limit
    for m_atm in (math.nextafter(limit, math.inf), 1.0e18, math.nan):
        assert solve_threshold({'M_atm': m_atm}, element, limit) == RETURN_FACTOR * limit


@pytest.mark.physics_invariant
def test_an_element_beside_a_fixed_gas_mass_does_not_alternate():
    """At constant masses, an element that adds up to 23.8 kg of gas per kg is in every solve or in
    none, from both start states. Beside other gas of at most the threshold it is in the solve
    exactly when it is above the threshold, as the desiccation check counts it."""
    pytest.importorskip('hypothesis')
    from hypothesis import example, given, settings
    from hypothesis import strategies as st

    @settings(max_examples=500, deadline=None)
    @given(
        other=st.one_of(st.just(0.0), st.floats(1.0, 1.0e20)),
        share=st.one_of(st.floats(0.9, 1.1), st.floats(0.01, 1.0e4)),
        r=st.floats(0.0, 23.8),
        p_stop=st.sampled_from([1.0e-3, 0.1, 3.0]),
        inside=st.booleans(),
    )
    @example(other=2.361518e18, share=1.0005, r=1.0, p_stop=1.0e-3, inside=False)
    @example(other=10.0, share=1.0125, r=8.94, p_stop=1.0e-3, inside=False)
    @example(other=4.9e15, share=1.0001, r=23.8, p_stop=1.0e-3, inside=False)
    def check(other, share, r, p_stop, inside):
        stop = SimpleNamespace(enabled=True, p_stop=p_stop)
        config = SimpleNamespace(
            outgas=SimpleNamespace(mass_thresh=1.0e16),
            params=SimpleNamespace(stop=SimpleNamespace(escape=stop)),
        )
        planet = {'R_int': 6.284777e6, 'gravity': 10.091238}
        alone = mass_threshold(config, planet | {'M_atm': other})
        mass, states = share * alone, []
        for _ in range(6):
            row = planet | {'M_atm': other + mass * r * inside, 'SO2_bar': float(inside)}
            inside = mass > solve_threshold(row, 'S', mass_threshold(config, row))
            states.append(inside)
        assert len(set(states)) == 1, states
        if other <= alone:
            assert states[0] == (mass > alone)

    check()


@pytest.mark.physics_invariant
def test_the_return_factor_covers_the_gas_that_a_returning_element_adds():
    """An element of 1e-3 F of the atmosphere returns in the gas that holds the most mass per kg
    of it, with every other atom of that gas from the melt. F must exceed the rise of the
    threshold: for the worst element, H in H2S, and for H, C, N and S that return together."""
    from proteus.escape.common import THIN_THRESHOLD_FRAC

    def gas_per_kg(element):
        return max(
            sum(n * element_mmw[e] for e, n in atoms.items())
            / (atoms[element] * element_mmw[element])
            for atoms in VOLATILE_ELEMENT_STOICH.values()
            if element in atoms
        )

    worst = {e: gas_per_kg(e) for e in 'HCNS'}
    assert max(worst, key=worst.get) == 'H'
    assert worst['H'] == pytest.approx(16.9, abs=0.05)  # H2S
    for share in (worst['H'], sum(worst.values())):
        assert RETURN_FACTOR > 1.0 + THIN_THRESHOLD_FRAC * RETURN_FACTOR * share
    assert RETURN_FACTOR < 1.05  # an element is not held back for long
