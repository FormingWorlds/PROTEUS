"""Property test of ``proteus.outgas.wrapper.outgassing_derives_o_kg_total``.

Invariant tested:
  - the O budget is derived exactly when CALLIOPE or atmodeller runs at a held fO2
    (``user_constant`` or ``from_mantle_redox``), for any value of either setting
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip('hypothesis')

from hypothesis import example, given, settings
from hypothesis import strategies as st

from proteus.outgas.wrapper import outgassing_derives_o_kg_total

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# The 4 (module, source) pairs that derive the O budget, written out as the expected values.
_DERIVES = {
    ('calliope', 'user_constant'),
    ('calliope', 'from_mantle_redox'),
    ('atmodeller', 'user_constant'),
    ('atmodeller', 'from_mantle_redox'),
}
_VALUES = st.one_of(
    st.sampled_from(
        [
            'calliope',
            'atmodeller',
            'dummy',
            'user_constant',
            'from_mantle_redox',
            'from_O_budget',
        ]
    ),
    st.sampled_from(['Calliope', 'from_mantle_redox ', '']),
    st.text(max_size=20),
    st.none(),
    st.booleans(),
    st.floats(allow_nan=True),
)


@pytest.mark.physics_invariant
@settings(max_examples=300, deadline=None, derandomize=True)
@given(module=_VALUES, source=_VALUES)
@example(module='calliope', source='user_constant')
@example(module='calliope', source='from_mantle_redox')
@example(module='atmodeller', source='user_constant')
@example(module='atmodeller', source='from_mantle_redox')
@example(module='dummy', source='user_constant')
@example(module='calliope', source='from_O_budget')
def test_the_oxygen_rule_holds_for_any_module_and_source_value(module, source):
    """The O budget is derived exactly when an outgassing solver fixes the fO2. Any other
    value of either setting, a near-miss spelling, None, a TOML boolean or a NaN, gives
    False and never raises."""
    cfg = SimpleNamespace(
        outgas=SimpleNamespace(module=module), planet=SimpleNamespace(fO2_source=source)
    )
    got = outgassing_derives_o_kg_total(cfg)
    assert type(got) is bool
    assert got is ((module, source) in _DERIVES)
