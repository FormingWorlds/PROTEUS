"""The aragog options mlt_switch_width and max_steps_per_call over their input domains.

Source: ``proteus.config._interior.Aragog``. Contract: the defaults equal those of aragog, a
value outside the domain is refused at construction and by assignment with the field named,
and every value inside it is kept.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip('hypothesis')
from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.config import _interior  # noqa: E402
from proteus.config._interior import Aragog  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def test_defaults_equal_those_of_aragog():
    """1e-8 (the smooth switch) and 500000, the defaults of the aragog energy and solver parameters."""
    from aragog.config.energy import MLT_SWITCH_WIDTH_DEFAULT
    from aragog.parser import _SolverParameters

    a = Aragog()
    assert a.mlt_switch_width == pytest.approx(1.0e-8, rel=0)
    assert a.mlt_switch_width == MLT_SWITCH_WIDTH_DEFAULT
    assert a.max_steps_per_call == _SolverParameters.max_steps_per_call == 500000


def test_width_limits_equal_those_of_aragog():
    """The width limits of the PROTEUS check are the limits of the aragog check."""
    from aragog.config import energy

    assert _interior.MLT_SWITCH_WIDTH_MIN == energy.MLT_SWITCH_WIDTH_MIN
    assert _interior.MLT_SWITCH_WIDTH_MAX == energy.MLT_SWITCH_WIDTH_MAX


_BAD_WIDTH = st.one_of(
    st.booleans(),
    st.none(),
    st.text(max_size=3),
    st.floats(max_value=-1e-300),
    st.floats(5e-324, 1e-30, exclude_max=True),
    st.floats(1e3, 1e308, exclude_min=True),
    st.sampled_from([float('nan'), float('inf'), float('-inf'), 10**400]),
    st.integers(max_value=-1),
    st.integers(min_value=1001),
)
_BAD_BOUND = st.one_of(
    st.booleans(),
    st.none(),
    st.text(max_size=3),
    st.floats(allow_nan=True, allow_infinity=True),
    st.integers(max_value=0),
)


@settings(max_examples=60, deadline=None, derandomize=True)
@given(width=_BAD_WIDTH)
def test_width_outside_its_domain_is_refused(width):
    """A bool (a TOML true), None, a string, a negative, a width in (0, 1e-30) or above 1e3
    (also an int too large for a float), NaN or +-inf is refused."""
    with pytest.raises((TypeError, ValueError), match='mlt_switch_width'):
        Aragog(mlt_switch_width=width)
    a = Aragog()
    with pytest.raises((TypeError, ValueError), match='mlt_switch_width'):
        a.mlt_switch_width = width


@settings(max_examples=60, deadline=None, derandomize=True)
@given(bound=_BAD_BOUND)
def test_step_bound_outside_its_domain_is_refused(bound):
    """A bool, None, a string, a float (also NaN, inf) or an int below 1 is refused."""
    with pytest.raises((TypeError, ValueError), match='max_steps_per_call'):
        Aragog(max_steps_per_call=bound)
    a = Aragog()
    with pytest.raises((TypeError, ValueError), match='max_steps_per_call'):
        a.max_steps_per_call = bound


@settings(max_examples=40, deadline=None, derandomize=True)
@given(
    width=st.one_of(st.just(0.0), st.just(0), st.floats(1e-30, 1e3)),
    bound=st.one_of(
        st.integers(1, 10**12),
        st.integers(1, 2**63 - 1).map(np.int64),
        st.integers(1, 2**31 - 1).map(np.int32),
    ),
)
@example(width=1e3, bound=np.int32(2**31 - 1))
@example(width=1e-30, bound=np.int64(2**63 - 1))
def test_values_inside_the_domains_are_kept(width, bound):
    """0 (also the int 0), widths from 1e-30 to 1e3, and ints from 1 (also numpy ints up to
    their maxima) are kept; the bound is stored as a Python int."""
    a = Aragog(mlt_switch_width=width, max_steps_per_call=bound)
    assert (a.mlt_switch_width, a.max_steps_per_call) == (width, bound)
    assert type(a.max_steps_per_call) is int


@pytest.mark.parametrize(
    'extra, logged',
    [
        ('', 1),
        ('\n[interior_energetics.aragog]\n    mlt_switch_width = 1e-8\n', 0),
        ('\n[interior_energetics.aragog]\n    mlt_switch_width = 0\n', 0),
        ("\n[interior_energetics]\n    module = 'dummy'\n", 0),
    ],
    ids=['unset', 'set to the default', 'set to 0', 'another module'],
)
def test_an_unset_width_is_noted_once_at_load(tmp_path, caplog, extra, logged):
    """An Aragog config that leaves the width unset logs one INFO line naming the smooth
    switch and how to keep the hard one; a set width or another module logs none."""
    import logging
    from pathlib import Path

    from proteus.config import read_config_object

    minimal = Path(__file__).resolve().parents[2] / 'input' / 'minimal.toml'
    path = tmp_path / 'c.toml'
    path.write_text(minimal.read_text() + extra)
    with caplog.at_level(logging.DEBUG, logger='fwl.proteus.config'):
        config = read_config_object(path)
    lines = [r for r in caplog.records if 'mlt_switch_width not set' in r.getMessage()]
    assert len(lines) == logged
    assert all(r.levelno == logging.INFO for r in lines)
    if logged:
        assert 'w = 1e-08' in lines[0].getMessage() and 'set 0' in lines[0].getMessage()
        assert 'onset law' in lines[0].getMessage() and 'law B' not in lines[0].getMessage()
        assert config.interior_energetics.aragog.mlt_switch_width == pytest.approx(1e-8, rel=0)
