"""Property test of ``proteus.outgas.wrapper.outgassing_derives_o_kg_total``.

Invariant tested:
  - the O budget is derived exactly when CALLIOPE or atmodeller runs at a fixed fO2
    (``user_constant`` or ``from_mantle_redox``), for any value of either setting
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip('hypothesis')

from hypothesis import given, settings
from hypothesis import strategies as st

from proteus.outgas.wrapper import outgassing_derives_o_kg_total

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_SOLVERS = ('calliope', 'atmodeller')
_FIXED_FO2 = ('user_constant', 'from_mantle_redox')
_VALUES = st.one_of(
    st.sampled_from(_SOLVERS + _FIXED_FO2 + ('dummy', 'from_O_budget')),
    st.sampled_from(['Calliope', 'from_mantle_redox ', '']),
    st.text(max_size=20),
    st.none(),
    st.booleans(),
    st.floats(allow_nan=True),
)


@pytest.mark.physics_invariant
@settings(max_examples=300, deadline=None)
@given(module=_VALUES, source=_VALUES)
def test_the_oxygen_rule_holds_for_any_module_and_source_value(module, source):
    """The O budget is derived exactly when an outgassing solver fixes the fO2. Any other
    value of either setting, a near-miss spelling, None, a TOML boolean or a NaN, gives
    False and never raises."""
    cfg = SimpleNamespace(
        outgas=SimpleNamespace(module=module), planet=SimpleNamespace(fO2_source=source)
    )
    got = outgassing_derives_o_kg_total(cfg)
    assert type(got) is bool
    assert got == (module in _SOLVERS and source in _FIXED_FO2)
