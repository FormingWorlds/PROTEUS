"""CMB boundary-layer law by phase: the 'phase' setting and the transitions it takes."""

from __future__ import annotations

import math

import pytest

from proteus.config._interior import Aragog, AragogCoreModule, Interior

pytest.importorskip('hypothesis')
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _interior(ra='phase', loc=0.4, wid=0.2, core_bc='core_module', module='aragog'):
    return Interior(
        module=module,
        rfront_loc=loc,
        rfront_wid=wid,
        aragog=Aragog(core_bc=core_bc, core_module=AragogCoreModule(ra_crit_cmb=ra)),
    )


@pytest.mark.unit
def test_the_default_law_is_the_law_by_phase():
    """'phase' is the default; 'phase' and 'eq16' are kept; other strings are refused."""
    assert AragogCoreModule().ra_crit_cmb == 'phase'
    for value in ('phase', 'eq16'):
        assert AragogCoreModule(ra_crit_cmb=value).ra_crit_cmb == value
    for bad in ('Phase', 'phase ', 'eq17'):
        with pytest.raises(ValueError, match='ra_crit_cmb'):
            AragogCoreModule(ra_crit_cmb=bad)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('loc', 'wid'), [(0.4, 0.2), (0.2, 0.2), (0.05, 0.2), (0.95, 0.2), (0.15, 0.2), (0.3, 0.8)]
)
def test_the_law_by_phase_takes_every_transition_of_the_viscosity(loc, wid):
    """The CMB weight is the melt weight of the viscosity blend, so 'phase' takes a transition
    whose band rfront_loc -+ rfront_wid leaves [0, 1] as the viscosity does."""
    ie = _interior(loc=loc, wid=wid)
    assert ie.aragog.core_module.ra_crit_cmb == 'phase'
    assert (ie.rfront_loc, ie.rfront_wid) == pytest.approx((loc, wid))


@pytest.mark.unit
def test_the_law_by_phase_reaches_aragog_as_phase():
    """'phase' reaches the aragog core parameters unchanged."""
    from types import SimpleNamespace

    from proteus.interior_energetics.aragog_core import core_module_params

    config = SimpleNamespace(
        interior_energetics=SimpleNamespace(
            aragog=SimpleNamespace(core_module=AragogCoreModule(ra_crit_cmb='phase'))
        ),
        params=SimpleNamespace(resume=False),
    )
    params = core_module_params(
        config, {'M_core': 1.93e24, 'P_center': 3.6e11}, SimpleNamespace(), '.'
    )
    assert params['ra_crit_cmb'] == 'phase'
    # eq. 16 reaches aragog as its selector None, so 'phase' is not mapped the same way
    config.interior_energetics.aragog.core_module = AragogCoreModule(ra_crit_cmb='eq16')
    eq16 = core_module_params(
        config, {'M_core': 1.93e24, 'P_center': 3.6e11}, SimpleNamespace(), '.'
    )
    assert eq16['ra_crit_cmb'] is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ('field', 'loc', 'wid'),
    [('rfront_wid', 0.4, w) for w in (float('nan'), float('inf'), 0.0, -0.1, 1.0)]
    + [('rfront_loc', c, 0.2) for c in (0.0, 1.0, -0.2, float('nan'))],
)
def test_the_law_by_phase_refuses_a_transition_outside_the_open_unit_range(field, loc, wid):
    """Under 'phase' a centre or width outside (0, 1), NaN and inf included, is refused."""
    with pytest.raises(ValueError, match=field):
        _interior(loc=loc, wid=wid)


@pytest.mark.unit
@pytest.mark.parametrize(('loc', 'wid'), [(0.4, 0.2), (0.05, 0.2)])
def test_the_law_by_phase_builds_inside_and_across_the_band_edge(loc, wid):
    """A transition inside the range builds, also when rfront_loc -+ rfront_wid leaves [0, 1]."""
    ie = _interior(loc=loc, wid=wid)
    assert (ie.rfront_loc, ie.rfront_wid) == (loc, wid)


_VALUES = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True), st.booleans(), st.integers(-2, 2)
)


def _in_range(x):
    return not isinstance(x, bool) and not math.isnan(x) and 0 < x < 1


@pytest.mark.unit
@settings(max_examples=300, deadline=None)
@given(loc=_VALUES, wid=_VALUES)
def test_the_law_by_phase_builds_exactly_inside_the_open_unit_range(loc, wid):
    """Over NaN, inf, a TOML bool and integers, 'phase' builds when both values lie in (0, 1)
    and otherwise refuses with a ValueError that names a field out of range."""
    if _in_range(loc) and _in_range(wid):
        ie = _interior(loc=loc, wid=wid)
        assert (ie.rfront_loc, ie.rfront_wid) == (loc, wid)
        return
    with pytest.raises(ValueError) as err:
        _interior(loc=loc, wid=wid)
    bad = [n for n, x in (('rfront_loc', loc), ('rfront_wid', wid)) if not _in_range(x)]
    assert any(n in str(err.value) for n in bad)
