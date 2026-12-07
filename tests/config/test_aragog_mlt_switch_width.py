"""The aragog options mlt_switch_width and max_steps_per_call over their input domains.

Source: ``proteus.config._interior.Aragog``. Contract: the defaults equal those of aragog, a
value outside the domain is refused at construction and by assignment with the field named,
and every value inside it is kept.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from proteus.config._interior import Aragog

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]


def test_defaults_equal_those_of_aragog():
    """1e-8 and 500000, the defaults of the aragog energy and solver parameters."""
    from aragog.config.energy import MLT_SWITCH_WIDTH_DEFAULT
    from aragog.parser import _SolverParameters

    a = Aragog()
    assert a.mlt_switch_width == MLT_SWITCH_WIDTH_DEFAULT == 1.0e-8
    assert a.max_steps_per_call == _SolverParameters.max_steps_per_call == 500000


_BAD_WIDTH = st.one_of(
    st.booleans(),
    st.none(),
    st.text(max_size=3),
    st.floats(max_value=-1e-300),
    st.sampled_from([float('nan'), float('inf'), float('-inf')]),
    st.integers(max_value=-1),
)
_BAD_BOUND = st.one_of(
    st.booleans(),
    st.none(),
    st.text(max_size=3),
    st.floats(allow_nan=True, allow_infinity=True),
    st.integers(max_value=0),
)


@settings(max_examples=60, deadline=None)
@given(width=_BAD_WIDTH)
def test_width_outside_its_domain_is_refused(width):
    """A bool (a TOML true), None, a string, a negative, NaN or +-inf is refused."""
    with pytest.raises((TypeError, ValueError), match='mlt_switch_width'):
        Aragog(mlt_switch_width=width)
    a = Aragog()
    with pytest.raises((TypeError, ValueError), match='mlt_switch_width'):
        a.mlt_switch_width = width


@settings(max_examples=60, deadline=None)
@given(bound=_BAD_BOUND)
def test_step_bound_outside_its_domain_is_refused(bound):
    """A bool, None, a string, a float (also NaN, inf) or an int below 1 is refused."""
    with pytest.raises((TypeError, ValueError), match='max_steps_per_call'):
        Aragog(max_steps_per_call=bound)
    a = Aragog()
    with pytest.raises((TypeError, ValueError), match='max_steps_per_call'):
        a.max_steps_per_call = bound


@settings(max_examples=40, deadline=None)
@given(
    width=st.one_of(st.just(0.0), st.just(0), st.just(5e-324), st.floats(1e-300, 1e300)),
    bound=st.integers(1, 10**12),
)
def test_values_inside_the_domains_are_kept(width, bound):
    """0 (also the int 0), the smallest subnormal, finite positives and ints from 1 are kept."""
    a = Aragog(mlt_switch_width=width, max_steps_per_call=bound)
    assert (a.mlt_switch_width, a.max_steps_per_call) == (width, bound)
