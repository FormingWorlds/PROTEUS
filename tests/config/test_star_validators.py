"""Unit tests for star config fields (config/_star.py).

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import math
import traceback

import cattrs
import pytest

from proteus.config import converter
from proteus.config._star import Mors, Star

pytest.importorskip('hypothesis')
from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.unit
def test_star_bol_scale_window_defaults_disabled():
    """By default the bolometric-scaling window is disabled: no start age
    and zero duration, matching the pre-existing (unwindowed) behaviour
    when a config only sets ``bol_scale``."""
    star = Star()
    assert star.bol_scale_start is None
    assert star.bol_scale_duration == pytest.approx(0.0)
    assert star.bol_scale == pytest.approx(1.0)


@pytest.mark.unit
def test_star_bol_scale_start_accepts_numeric_gyr_value():
    """A numeric ``bol_scale_start`` (Gyr) round-trips through both the
    direct attrs constructor and cattrs structuring (the TOML path)
    without being coerced or clamped."""
    star_direct = Star(bol_scale_start=0.5)
    assert star_direct.bol_scale_start == pytest.approx(0.5)

    star_cattrs = cattrs.structure({'bol_scale_start': 0.5, 'bol_scale_duration': 0.2}, Star)
    assert star_cattrs.bol_scale_start == pytest.approx(0.5)
    assert star_cattrs.bol_scale_duration == pytest.approx(0.2)
    assert star_direct.bol_scale_start == pytest.approx(star_cattrs.bol_scale_start)


@pytest.mark.unit
def test_star_bol_scale_duration_rejects_negative():
    """``bol_scale_duration`` uses the ``ge(0.0)`` validator: a negative
    window length is physically meaningless (time does not run backwards)
    and must raise rather than silently clamp."""
    with pytest.raises(Exception, match='bol_scale_duration'):
        Star(bol_scale_duration=-1.0)
    star = Star(bol_scale_duration=1.0)
    assert star.bol_scale_duration == pytest.approx(1.0)


@pytest.mark.unit
def test_star_bol_scale_duration_accepts_zero_boundary():
    """Exactly zero is the inclusive lower boundary of ``ge(0.0)`` and is
    also the default; it must be accepted, not rejected as a degenerate
    (zero-width) window. What makes the boundary inclusive rather than the
    field simply unchecked is that the value just below it is refused."""
    star = Star(bol_scale_duration=0.0)
    assert star.bol_scale_duration == pytest.approx(0.0, abs=1e-15)

    # Discrimination: the bound is ge(0.0), so the first value under it fails.
    # Without this, a field carrying no bound at all would pass the check above.
    with pytest.raises(Exception, match='bol_scale_duration'):
        Star(bol_scale_duration=-1.0e-9)


@pytest.mark.unit
def test_star_bol_scale_nonunity_requires_start():
    """A non-unity ``bol_scale`` with no ``bol_scale_start`` would silently
    apply nowhere (the window is undefined), so the combination is rejected
    outright rather than left as a config that quietly does nothing."""
    with pytest.raises(Exception, match='bol_scale_start'):
        Star(bol_scale=2.0, bol_scale_start=None)

    # The default bol_scale=1.0 is exempt: no window is needed for a no-op.
    star_default = Star(bol_scale_start=None)
    assert star_default.bol_scale == pytest.approx(1.0)

    # Providing a start and a positive duration with a non-unity scale is
    # accepted.
    star_windowed = Star(bol_scale=2.0, bol_scale_start=0.5, bol_scale_duration=0.1)
    assert star_windowed.bol_scale_start == pytest.approx(0.5)


@pytest.mark.unit
def test_star_bol_scale_nonunity_requires_positive_duration():
    """A non-unity ``bol_scale`` with ``bol_scale_start`` set but
    ``bol_scale_duration`` left at its zero default would define a window
    that never opens (start == end), silently scaling nothing anywhere.
    That combination must be rejected, not just the missing-start case."""
    with pytest.raises(Exception, match='bol_scale_duration'):
        Star(bol_scale=2.0, bol_scale_start=0.5)

    with pytest.raises(Exception, match='bol_scale_duration'):
        Star(bol_scale=2.0, bol_scale_start=0.5, bol_scale_duration=0.0)

    # The default bol_scale=1.0 is exempt: a zero duration is a real no-op.
    star_default = Star(bol_scale_duration=0.0)
    assert star_default.bol_scale == pytest.approx(1.0)


LIBRARY = pytest.mark.parametrize(
    'name, low, high', [('phoenix_FeH', -4.0, 1.0), ('phoenix_alpha', -0.2, 1.2)]
)


@LIBRARY
def test_the_composition_of_the_star_lies_in_the_phoenix_library(name, low, high):
    """A composition from the lowest to the highest one of the library is accepted. One outside,
    NaN or infinity is refused, as its nearest grid point is not the composition of the star."""
    for value in (low, 0.0, high):
        assert getattr(Mors(**{name: value}), name) == pytest.approx(value)
    for value in (low - 0.01, high + 0.01, float('nan'), float('inf'), -float('inf')):
        with pytest.raises(ValueError, match=name):
            Mors(**{name: value})


@LIBRARY
def test_a_config_file_accepts_only_a_number_in_the_phoenix_library(name, low, high):
    """Of all values that a config file can hold, only a number from the lowest to the highest
    composition of the library is accepted, unchanged; `true` is not the number 1."""
    values = st.one_of(
        st.floats(),
        st.floats(low - 1.0, high + 1.0),
        st.integers(),
        st.booleans(),
        st.text(),
        st.lists(st.floats(), max_size=2),
    )

    @settings(deadline=None)
    @given(values)
    @example(True)
    @example(low)
    @example(high)
    @example(math.nextafter(low, -math.inf))
    @example(math.nextafter(high, math.inf))
    @example(10**400)
    def check(value):
        """Structure one value as the config loader does."""
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if number and low <= value <= high:
            assert getattr(converter.structure({name: value}, Mors), name) == value
        else:
            with pytest.raises(cattrs.ClassValidationError) as error:
                converter.structure({name: value}, Mors)
            assert name in ''.join(traceback.format_exception(error.value))

    check()
