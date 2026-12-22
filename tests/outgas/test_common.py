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

from types import SimpleNamespace

import numpy as np
import pytest

from proteus.outgas.common import expected_keys, set_element_ratios
from proteus.utils.constants import element_list, gas_list, noble_gases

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


# -----------------------------------------------------------------------
# element_floor: element mass below which an element counts as absent
# -----------------------------------------------------------------------

# Radius [m] and gravity [m s-2] of a 1 Earth-mass planet: 0.001 bar holds 4.92e15 kg.
_PLANET = {'R_int': 6.284777e6, 'gravity': 10.091238}
_M_STOP_1E3 = 4.918641387e15


def _stop_config(p_stop=1.0e-3, enabled=True, thresh=1.0e16):
    return SimpleNamespace(
        outgas=SimpleNamespace(mass_thresh=thresh),
        params=SimpleNamespace(
            stop=SimpleNamespace(escape=SimpleNamespace(enabled=enabled, p_stop=p_stop))
        ),
    )


@pytest.mark.parametrize(
    ('m_atm', 'expected'),
    [
        (5.0e20, 1.0e16),  # thick: mass_thresh
        (1.0e18, 1.0e15),  # thin: 1e-3 of the atmosphere
        (1.0e15, 1.0e-3 * _M_STOP_1E3),  # below the stop: 1e-3 of the mass at p_stop
        (0.0, 1.0e-3 * _M_STOP_1E3),
    ],
)
@pytest.mark.physics_invariant
def test_the_element_limit_follows_a_thin_atmosphere(m_atm, expected):
    """With a stop at 0.001 bar the limit is 1e-3 of the atmosphere mass, at most
    mass_thresh and at least 1e-3 of the mass 4 pi R^2 p / g at the stop pressure."""
    from proteus.outgas.common import element_floor

    got = element_floor(_stop_config(), _PLANET | {'M_atm': m_atm})
    assert got == pytest.approx(expected, rel=1e-9)
    # Discrimination: a stop pressure left in bar puts the lower end 1e5 times lower.
    assert got > 1.0e-3 * _M_STOP_1E3 * 0.999


@pytest.mark.parametrize(
    ('stop', 'planet'),
    [
        ({'p_stop': 3.0}, {}),  # default stop pressure
        ({'p_stop': 3.0}, {'R_int': 2.44e6, 'gravity': 3.7}),  # Mercury: 6.1e18 kg at 3 bar
        ({'enabled': False}, {}),
        ({}, {'gravity': 0.0}),  # a row without a structure
        ({}, {'R_int': 0.0}),
        ({}, {'gravity': float('nan')}),
        ({}, {'R_int': float('nan')}),
        ({}, {'M_atm': float('nan')}),
        ({}, {'M_atm': float('inf')}),
    ],
)
def test_the_element_limit_stays_at_mass_thresh(stop, planet):
    """The default stop pressure, a disabled stop and an unreadable planet keep mass_thresh
    exactly, so those runs do not change."""
    from proteus.outgas.common import element_floor

    row = _PLANET | {'M_atm': 1.0e16} | planet
    assert element_floor(_stop_config(**stop), row) == 1.0e16
    # Control: the same atmosphere on the reference planet lowers the limit.
    assert element_floor(_stop_config(), _PLANET | {'M_atm': 1.0e16}) < 1.0e14


@pytest.mark.physics_invariant
def test_five_elements_at_the_limit_hold_less_than_one_percent_of_the_atmosphere():
    """Over the config domain and any row, the limit is in (0, mass_thresh]; below
    mass_thresh, 5 elements at it hold at most 0.5 % of the atmosphere above p_stop."""
    pytest.importorskip('hypothesis')
    from hypothesis import example, given, settings
    from hypothesis import strategies as st

    from proteus.outgas.common import element_floor

    anything = st.floats(allow_nan=True, allow_infinity=True)
    mass = st.one_of(anything, st.floats(1.0e10, 1.0e23))

    @settings(max_examples=400, deadline=None, derandomize=True)
    @given(
        m_atm=mass,
        r=st.one_of(anything, st.floats(1.0e6, 2.0e7)),
        g=st.one_of(anything, st.floats(1.0, 50.0)),
        p_stop=st.floats(0.0, 1.0e6, exclude_min=True, exclude_max=True),
        thresh=st.floats(1.0e4, 1.0e20),
        enabled=st.booleans(),
    )
    @example(m_atm=1e17, r=6.3e6, g=10.0, p_stop=1e-3, thresh=1e16, enabled=True)
    def check(m_atm, r, g, p_stop, thresh, enabled):
        row = {'M_atm': m_atm, 'R_int': r, 'gravity': g}
        limit = element_floor(_stop_config(p_stop, enabled, thresh), row)
        assert 0.0 < limit <= thresh
        if limit < thresh:
            m_stop = 4.0e5 * np.pi * r**2 * p_stop / g
            assert enabled and m_stop < 100.0 * thresh
            assert 5.0 * limit <= 0.0050001 * max(m_atm, m_stop)

    check()
