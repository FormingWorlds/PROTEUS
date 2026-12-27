"""Property tests of the sulfur split and of its setting over their full input domain.

Modules under test: ``proteus.outgas.sulfur_vapour`` (``split``) and the config field
``outgas.sulfur_vapour``. Invariants: the pressures of S2 to S8 and of the other gases add up to
the total pressure; the gas has between a quarter of its model moles and all of them.

Related documentation:
- docs/How-to/testing.md
"""

from __future__ import annotations

import math

import cattrs
import numpy as np
import pytest

pytest.importorskip('hypothesis')
pytest.importorskip('calliope.sulfur')
from calliope.sulfur import allotrope_pressures  # noqa: E402
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.config import converter  # noqa: E402
from proteus.config._outgas import Outgas  # noqa: E402
from proteus.outgas.sulfur_vapour import split  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

_X = st.one_of(st.floats(0.0, 1.0), st.sampled_from([0.0, 1e-300, 1e-12, 1.0 - 1e-15, 1.0]))
_LOG_P = st.floats(-12.0, 6.0)
_TEMP = st.floats(150.0, 1e4)


@pytest.mark.physics_invariant
@settings(max_examples=300, deadline=None)
@given(x=_X, log_p=_LOG_P, temp=_TEMP)
def test_the_split_fills_the_pressure_with_the_atoms_of_the_gas(x, log_p, temp):
    """The molecules add up to the pressure and hold the share x of the atoms, at any state."""
    p = 10.0**log_p
    n, p_sulfur = split(x, p, temp)
    p_s2 = p_sulfur[0]
    assert 0.25 * (1.0 - 1e-9) <= n <= 1.0
    assert 0.0 <= p_s2 <= p * (1.0 + 1e-9)
    if x < 1e-250:  # the pressure of S2 leaves the range of a float
        return
    large = np.array(list(allotrope_pressures(p_s2, temp).values()))
    others = (1.0 - x) * p / n
    assert others + p_s2 + np.sum(large) == pytest.approx(p, rel=1e-8)
    atoms = p_s2 + np.sum(np.arange(3, 9) / 2.0 * large)
    assert atoms * n / p == pytest.approx(x, rel=1e-8)


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None)
@given(x=_X, log_p=_LOG_P, temp=_TEMP, name=st.sampled_from(['x', 'p', 'temp']), data=st.data())
def test_a_state_outside_the_domain_raises(x, log_p, temp, name, data):
    """NaN, an infinite value, a negative value or a share above 1 never gives a number."""
    state = {'x': x, 'p': 10.0**log_p, 'temp': temp}
    bad = [math.nan, math.inf, -math.inf]
    limit = {'x': 1.0 + 1e-6, 'p': math.inf, 'temp': math.inf}[name]
    state[name] = data.draw(
        st.one_of(
            st.sampled_from(bad + ([0.0] if name == 'temp' else [])),
            st.floats(max_value=-1e-300),
            st.floats(min_value=limit) if name == 'x' else st.sampled_from(bad),
        )
    )
    with pytest.raises(ValueError, match='No sulfur vapour at') as info:
        split(**state)
    assert str(state[name]) in str(info.value)


@settings(max_examples=100, deadline=None)
@given(
    value=st.one_of(
        st.booleans(), st.integers(), st.floats(), st.text(max_size=8), st.none(), st.lists(_X)
    )
)
def test_the_setting_takes_a_boolean_only(value):
    """A number, a text or a list in the TOML file is refused, so 1 does not switch it on."""
    if isinstance(value, bool):
        loaded = converter.structure({'sulfur_vapour': value}, Outgas)
        assert loaded.sulfur_vapour is value
        return
    with pytest.raises(cattrs.ClassValidationError) as info:
        converter.structure({'sulfur_vapour': value}, Outgas)
    assert 'must be true or false' in str(info.value.exceptions[0])
