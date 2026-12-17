"""Property tests of ``apply_structure_mass``, the interior mass of a dummy structure after an
energetics step.

Source: ``proteus.interior_energetics.wrapper.apply_structure_mass``.

Invariants checked:
  - M_int is the structure mass M_int_struct and M_mantle that mass less the core, for every
    energetics module, and the melt share of the energetics output holds
  - an Aragog mantle mass within 1 / (N - 1)^2 of the structure mantle passes, one outside it
    stops the run, and the row is left as it was
  - a structure mantle or an energetics mantle that is not finite and positive stops the run
    with every energetics module, and the row is left as it was
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip('hypothesis')

import numpy as np  # noqa: E402
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.interior_energetics.wrapper import (  # noqa: E402
    StructureMeshMassError,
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
    assert row['M_int'] == pytest.approx(M_STRUCT, rel=1e-15)
    assert row['M_mantle'] == pytest.approx(M_STRUCT - M_CORE, rel=1e-15)
    assert row['M_mantle_liquid'] / row['M_mantle'] == pytest.approx(0.3, rel=1e-13)


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None, derandomize=True)
@given(
    num_levels=st.sampled_from([40, 80, 160]),
    frac=st.floats(min_value=1.0001, max_value=1e20),
    sign=st.sampled_from([1.0, -1.0]),
)
def test_an_aragog_mesh_off_the_structure_mantle_stops_the_run(num_levels, frac, sign):
    """An Aragog mantle beyond 1.0001 / (N - 1)^2 of the structure mantle raises, row unchanged."""
    row = _row((M_STRUCT - M_CORE) * (1.0 + sign * frac / (num_levels - 1) ** 2))
    before = dict(row)
    with pytest.raises(StructureMeshMassError, match='mantle mass'):
        apply_structure_mass(_config('aragog', num_levels), row)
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
    assert row['M_int'] == pytest.approx(M_STRUCT, rel=1e-15)
    assert row['M_mantle'] == pytest.approx(M_STRUCT - M_CORE, rel=1e-15)
    assert row['M_mantle_liquid'] == pytest.approx(
        phi * (M_STRUCT - M_CORE), rel=1e-13, abs=1.0
    )
    assert row['M_mantle_liquid'] + row['M_mantle_solid'] == pytest.approx(
        row['M_mantle'], rel=1e-13
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('energetics', MODULES)
@pytest.mark.parametrize(
    'm_out',
    [0.0, -0.0, -1.0e24, np.nan, np.inf, -np.inf],
    ids=['zero', 'minus_zero', 'negative', 'nan', 'inf', 'minus_inf'],
)
def test_an_energetics_mantle_that_is_not_finite_and_positive_stops_the_run(energetics, m_out):
    """A zero, negative or non-finite energetics mantle raises with every module, row unchanged."""
    row = _row(m_out)
    before = {k: repr(v) for k, v in row.items()}
    with pytest.raises(StructureMeshMassError, match='mantle mass'):
        apply_structure_mass(_config(energetics), row)
    assert {k: repr(v) for k, v in row.items()} == before


@pytest.mark.physics_invariant
@pytest.mark.parametrize('energetics', MODULES)
@pytest.mark.parametrize(
    'm_struct',
    [M_CORE, 0.9 * M_CORE, -1.0e24, np.nan, np.inf],
    ids=['core_only', 'below_core', 'negative', 'nan', 'inf'],
)
def test_a_structure_mantle_that_is_not_finite_and_positive_stops_the_run(energetics, m_struct):
    """A structure mass at or below the core, or not finite, raises with every module."""
    row = _row(M_STRUCT - M_CORE, m_struct=m_struct)
    before = {k: repr(v) for k, v in row.items()}
    with pytest.raises(StructureMeshMassError, match='structure mantle'):
        apply_structure_mass(_config(energetics), row)
    assert {k: repr(v) for k, v in row.items()} == before
