"""CMB boundary-layer law by phase: the 'phase' setting and the transitions it takes."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from proteus.config._interior import Aragog, AragogCoreModule, Interior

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


_NUMBERS = st.one_of(
    st.floats(0.0, 1.0),
    st.floats(allow_nan=True, allow_infinity=True),
    st.booleans(),
    st.integers(-2, 2),
)


def _built(**kw):
    try:
        return _interior(**kw)
    except (ValueError, TypeError):
        return None


@pytest.mark.unit
@settings(max_examples=300, deadline=None)
@given(loc=_NUMBERS, wid=_NUMBERS)
def test_the_law_by_phase_refuses_exactly_what_eq16_refuses(loc, wid):
    """Over the whole input domain (NaN, inf, zero, negative, a TOML bool) the PROTEUS config
    of the law by phase adds no refusal of rfront_loc and rfront_wid: a config builds under
    'phase' exactly when it builds under 'eq16'. Aragog's own setup checks are not covered."""
    phase, eq16 = _built(loc=loc, wid=wid), _built(ra='eq16', loc=loc, wid=wid)
    assert (phase is None) == (eq16 is None)
    if phase is not None:
        assert (phase.rfront_loc, phase.rfront_wid) == (eq16.rfront_loc, eq16.rfront_wid)
