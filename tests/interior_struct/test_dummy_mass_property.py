"""Property test of the dummy interior mass over its input domain.

Module under test: ``proteus.interior_struct.dummy`` (``solve_dummy_structure``). The
interior is the planet mass plus the ledger less the inventory, or the solve stops.
"""

from __future__ import annotations

import math

import pytest

from proteus.utils.constants import M_earth
from tests.interior_struct.test_dummy_mass_budget import _config

pytest.importorskip('hypothesis')
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


_SPECIAL = st.sampled_from([0.0, -0.0, float('nan'), float('inf'), float('-inf')])


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None)
@given(
    mass_tot=st.floats(0.1, 10.0),
    inventory=_SPECIAL | st.floats(-0.5, 1.5),
    ledger=_SPECIAL | st.floats(-0.1, 0.1),
)
def test_the_interior_mass_is_the_planet_mass_less_the_inventory_or_the_solve_stops(
    tmp_path_factory, mass_tot, inventory, ledger
):
    """Over the input domain, M_int is the planet mass less the inventory or the solve raises."""
    from proteus.interior_struct.dummy import solve_dummy_structure

    total = mass_tot * M_earth
    hf_row = {'H_kg_total': inventory * total, 'M_volatile_change': ledger * total}
    expected = total + hf_row['M_volatile_change'] - hf_row['H_kg_total']
    tmp = tmp_path_factory.mktemp('dummy')
    if math.isfinite(expected) and expected > 0 and math.isfinite(hf_row['M_volatile_change']):
        solve_dummy_structure(_config(mass_tot), hf_row, str(tmp))
        assert hf_row['M_int'] == pytest.approx(expected, rel=1e-12)
        assert 0 < hf_row['M_core'] < hf_row['M_int']
    else:
        with pytest.raises(RuntimeError):
            solve_dummy_structure(_config(mass_tot), hf_row, str(tmp))
        assert 'M_int' not in hf_row and not any(tmp.rglob('*.dat'))
