"""Property test of ``rewrite_structure_profile``, the mantle profile of a resumed dummy
structure with Aragog energetics.

Source: ``proteus.interior_struct.dummy.rewrite_structure_profile``.

Invariants checked:
  - after a heavier solve replaced the profile file, the resume writes the profile of the
    row again, bitwise
  - the row is left as it was
"""

from __future__ import annotations

import pytest

pytest.importorskip('hypothesis')

from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.utils.constants import M_earth  # noqa: E402
from tests.interior_struct.test_dummy_aragog_profile_mass import _config, _files  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]


@pytest.mark.physics_invariant
@settings(max_examples=10, deadline=None, derandomize=True)
@given(
    mass=st.floats(min_value=0.8, max_value=2.0),
    rock=st.floats(min_value=1e-6, max_value=0.5),
    mode=st.sampled_from(['mass', 'radius']),
)
def test_a_resumed_row_gets_its_own_profile_back_after_an_impact(
    tmp_path_factory, mass, rock, mode
):
    """After a solve at mass + rock replaced the profile, the profile of the row comes back
    bitwise, and the row stays as it was."""
    from proteus.interior_struct.dummy import rewrite_structure_profile, solve_dummy_structure

    config = _config(80)
    config.interior_struct.core_frac_mode = mode
    out = tmp_path_factory.mktemp('resume')
    row = {'Time': 1500.0}
    solve_dummy_structure(config, row, str(out), mass=mass * M_earth)
    saved = _files(out)
    solve_dummy_structure(config, {}, str(out), mass=(mass + rock) * M_earth)
    assert _files(out) != saved
    before = dict(row)
    rewrite_structure_profile(config, row, str(out))
    assert _files(out) == saved
    assert row == before
