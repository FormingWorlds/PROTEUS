"""Property tests of ``apply_structure_mass``, the interior mass of a dummy structure after an
energetics step.

Source: ``proteus.interior_energetics.wrapper.apply_structure_mass``.

Invariants checked:
  - M_int is the structure mass M_int_struct and M_mantle that mass less the core, for every
    energetics module, and the melt share of the energetics output holds
  - an Aragog mantle mass within 1 / (N - 1)^2 of the structure mantle passes, equality
    included; a positive one outside it stops the run with the bound message, and the row is
    left as it was
  - a row without the liquid or the solid mantle raises and is left as it was
  - a structure mantle or an energetics mantle that is not finite and positive stops the run
    with every energetics module, and the row is left as it was
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

pytest.importorskip('hypothesis')

import numpy as np  # noqa: E402
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.interior_energetics.wrapper import (  # noqa: E402
    StructureMassError,
    apply_structure_mass,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

M_STRUCT, M_CORE = 5.5e24, 2.0e24
MODULES = ['aragog', 'spider', 'dummy', 'boundary']


def _config(energetics='aragog', num_levels=40):
    return SimpleNamespace(
        interior_struct=SimpleNamespace(module='dummy'),
        interior_energetics=SimpleNamespace(module=energetics, num_levels=num_levels),
    )


def _row(m_out, *, m_struct=M_STRUCT, phi=0.3):
    """A dummy-structure row after an energetics step that returned the mantle mass m_out."""
    return {
        'M_int_struct': m_struct,
        'M_int': 6.0e24,
        'M_core': M_CORE,
        'Phi_global': phi,
        'M_mantle': m_out,
        'M_mantle_liquid': phi * m_out,
        'M_mantle_solid': (1.0 - phi) * m_out,
    }


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None, derandomize=True)
@given(
    num_levels=st.sampled_from([40, 80, 160]),
    frac=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False),
)
def test_an_aragog_mesh_within_the_bound_takes_the_structure_mass(num_levels, frac):
    """An Aragog mantle within 1 / (N - 1)^2 of the structure mantle passes and is set to it."""
    rel = frac * (1.0 - 1e-9) / (num_levels - 1) ** 2
    row = _row((M_STRUCT - M_CORE) * (1.0 + rel))
    apply_structure_mass(_config('aragog', num_levels), row)
    assert row['M_int'] == pytest.approx(M_STRUCT, rel=0)
    assert row['M_mantle'] == pytest.approx(M_STRUCT - M_CORE, rel=0)
    assert row['M_mantle_liquid'] / row['M_mantle'] == pytest.approx(0.3, rel=1e-13)
    assert row['M_mantle_solid'] / row['M_mantle'] == pytest.approx(0.7, rel=1e-13)


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None, derandomize=True)
@given(
    num_levels=st.sampled_from([40, 80, 160]),
    factor=st.one_of(st.floats(1.0001, 1e20), st.floats(-1e3, -1.0001)),
)
def test_an_aragog_mesh_off_the_structure_mantle_stops_the_run(num_levels, factor):
    """A positive Aragog mantle beyond 1.0001 / (N - 1)^2 on either side raises the bound
    error and leaves the row as it was."""
    row = _row((M_STRUCT - M_CORE) * (1.0 + factor / (num_levels - 1) ** 2))
    before = dict(row)
    with pytest.raises(StructureMassError, match='differs from the dummy structure'):
        apply_structure_mass(_config('aragog', num_levels), row)
    assert row == before


def _mantle_at_the_bound(num_levels, side):
    """Structure mass, core mass and Aragog mantle mass [kg] whose difference is exactly
    1 / (N - 1)^2 of the structure mantle: multiples of 2^68 kg, without round-off."""
    k, unit = (num_levels - 1) ** 2, 2.0**68
    core = 16384 * unit
    return k * unit + core, core, (k + side) * unit


@pytest.mark.physics_invariant
@pytest.mark.parametrize('num_levels', [40, 65, 80, 160])
@pytest.mark.parametrize('side', [-1, 1], ids=['below', 'above'])
def test_the_bound_holds_at_equality_and_not_one_float_beyond(num_levels, side):
    """An Aragog mantle exactly at the bound passes; the next float beyond it raises and
    leaves the row as it was."""
    m_struct, m_core, m_out = _mantle_at_the_bound(num_levels, side)
    row = _row(m_out, m_struct=m_struct) | {'M_core': m_core}
    apply_structure_mass(_config('aragog', num_levels), row)
    assert row['M_mantle'] == pytest.approx(m_struct - m_core, rel=0)
    assert row['M_mantle_liquid'] == pytest.approx(0.3 * (m_struct - m_core), rel=1e-14)

    beyond = float(np.nextafter(m_out, side * np.inf))
    row = _row(beyond, m_struct=m_struct) | {'M_core': m_core}
    before = dict(row)
    bound = re.escape(f'by more than 1 / (N - 1)^2 = {1.0 / (num_levels - 1) ** 2:.3e}.')
    with pytest.raises(StructureMassError, match=bound):
        apply_structure_mass(_config('aragog', num_levels), row)
    assert row == before


@pytest.mark.parametrize('key', ['M_mantle_liquid', 'M_mantle_solid'])
def test_a_row_without_a_mantle_part_is_left_as_it_was(key):
    """A row that lacks the liquid or the solid mantle raises before any value is written."""
    row = _row((M_STRUCT - M_CORE) * 1.5)
    del row[key]
    before = dict(row)
    with pytest.raises(KeyError, match=key):
        apply_structure_mass(_config('dummy'), row)
    assert row == before


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None, derandomize=True)
@given(
    energetics=st.sampled_from(['spider', 'dummy', 'boundary']),
    ratio=st.floats(min_value=1e-3, max_value=1e3),
    phi=st.floats(min_value=0.0, max_value=1.0),
)
def test_other_energetics_take_the_structure_mass_and_keep_the_melt_share(
    energetics, ratio, phi
):
    """Without Aragog any finite positive mantle passes; the melt share of the output holds."""
    row = _row((M_STRUCT - M_CORE) * ratio, phi=phi)
    apply_structure_mass(_config(energetics), row)
    assert row['M_int'] == pytest.approx(M_STRUCT, rel=0)
    assert row['M_mantle'] == pytest.approx(M_STRUCT - M_CORE, rel=0)
    assert row['M_mantle_liquid'] == pytest.approx(
        phi * (M_STRUCT - M_CORE), rel=1e-13, abs=1.0
    )
    assert row['M_mantle_liquid'] + row['M_mantle_solid'] == pytest.approx(
        row['M_mantle'], rel=1e-13
    )


_ENERGETICS_MANTLE = r'mantle mass .* kg is not finite and positive\.$'
_STRUCTURE_MANTLE = 'M_int_struct - M_core'


@pytest.mark.physics_invariant
@pytest.mark.parametrize('energetics', MODULES)
@pytest.mark.parametrize(
    ('m_out', 'm_struct', 'match'),
    [(m, M_STRUCT, _ENERGETICS_MANTLE) for m in (0.0, -0.0, -1.0e24, np.nan, np.inf, -np.inf)]
    + [
        (M_STRUCT - M_CORE, m, _STRUCTURE_MANTLE)
        for m in (M_CORE, 0.9 * M_CORE, -1.0e24, np.nan, np.inf)
    ],
    ids=[
        f'energetics_{i}' for i in ('zero', 'minus_zero', 'negative', 'nan', 'inf', 'minus_inf')
    ]
    + [f'structure_{i}' for i in ('core_only', 'below_core', 'negative', 'nan', 'inf')],
)
def test_a_mantle_that_is_not_finite_and_positive_stops_the_run(
    energetics, m_out, m_struct, match
):
    """A zero, negative or non-finite energetics mantle, or a structure mass at or below the
    core or not finite, raises its own error with every module and leaves the row as it was."""
    row = _row(m_out, m_struct=m_struct)
    before = {k: repr(v) for k, v in row.items()}
    with pytest.raises(StructureMassError, match=match):
        apply_structure_mass(_config(energetics), row)
    assert {k: repr(v) for k, v in row.items()} == before
