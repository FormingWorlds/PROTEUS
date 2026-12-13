"""CMB boundary-layer law by phase: the 'phase' setting and its transition band."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from proteus.config._interior import (
    Aragog,
    AragogCoreModule,
    Interior,
    _check_aragog_cmb_phase_band,
)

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
@pytest.mark.parametrize(('loc', 'wid'), [(0.4, 0.2), (0.5, 0.1), (0.1, 0.2), (0.9, 0.2)])
def test_a_band_inside_zero_to_one_is_accepted(loc, wid):
    """A band inside [0, 1], its edges included, is accepted."""
    ie = _interior(loc=loc, wid=wid)
    assert ie.aragog.core_module.ra_crit_cmb == 'phase'
    assert (ie.rfront_loc, ie.rfront_wid) == pytest.approx((loc, wid))


@pytest.mark.unit
@pytest.mark.parametrize(('loc', 'wid'), [(0.05, 0.2), (0.95, 0.2), (0.3, 0.8)])
def test_a_band_that_leaves_zero_to_one_is_refused(loc, wid):
    """The law by phase blends across [rfront_loc - rfront_wid/2, rfront_loc + rfront_wid/2];
    that band must lie inside [0, 1]."""
    with pytest.raises(ValueError, match='rfront_wid') as err:
        _interior(loc=loc, wid=wid)
    assert f'[{loc - 0.5 * wid:g}, {loc + 0.5 * wid:g}]' in str(err.value)


@pytest.mark.unit
@pytest.mark.parametrize(
    'kw',
    [
        dict(ra='eq16'),
        dict(ra=450.0),
        dict(core_bc='energy_balance'),
        dict(module='spider'),
    ],
)
def test_the_band_is_checked_only_where_the_law_by_phase_acts(kw):
    """A band outside [0, 1] passes where the law by phase does not act."""
    ie = _interior(loc=0.05, wid=0.2, **kw)
    assert ie.rfront_loc - 0.5 * ie.rfront_wid < 0.0
    # the same band is refused once the law by phase acts on this object
    ie.module, ie.aragog.core_bc, ie.aragog.core_module.ra_crit_cmb = (
        'aragog',
        'core_module',
        'phase',
    )
    with pytest.raises(ValueError, match='rfront_wid'):
        _check_aragog_cmb_phase_band(ie)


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
@pytest.mark.parametrize(('loc', 'wid'), [(0.1, 0.2), (0.9, 0.2), (0.15, 0.2), (0.4, 0.45)])
def test_a_band_of_one_width_each_side_that_leaves_zero_to_one_is_refused(loc, wid):
    """The law by phase takes the melt weight of the viscosity blend, a tanh of scale
    rfront_wid: the band [rfront_loc - rfront_wid, rfront_loc + rfront_wid] must lie in [0, 1]."""
    with pytest.raises(ValueError, match='rfront_wid') as err:
        _interior(loc=loc, wid=wid)
    assert f'[{loc - wid:g}, {loc + wid:g}]' in str(err.value)


@pytest.mark.unit
@pytest.mark.parametrize(('loc', 'wid'), [(0.2, 0.2), (0.8, 0.2), (0.4, 0.2), (0.5, 0.5)])
def test_a_band_of_one_width_each_side_inside_zero_to_one_is_accepted(loc, wid):
    ie = _interior(loc=loc, wid=wid)
    assert (ie.rfront_loc, ie.rfront_wid) == pytest.approx((loc, wid))


_NUMBERS = st.one_of(
    st.floats(0.0, 1.0),
    st.floats(allow_nan=True, allow_infinity=True),
    st.booleans(),
    st.integers(-2, 2),
)


@pytest.mark.unit
@settings(max_examples=300, deadline=None)
@given(loc=_NUMBERS, wid=_NUMBERS)
def test_the_band_check_accepts_exactly_the_bands_inside_zero_to_one(loc, wid):
    """Over the whole input domain (NaN, inf, zero, negative, a TOML bool) a config with the
    law by phase is built only for 0 < rfront_wid, rfront_loc < 1 and a band
    [rfront_loc - rfront_wid, rfront_loc + rfront_wid] inside [0, 1]."""
    try:
        ie = _interior(loc=loc, wid=wid)
    except (ValueError, TypeError):
        return
    assert 0.0 < ie.rfront_wid < 1.0 and 0.0 < ie.rfront_loc < 1.0
    assert ie.rfront_loc - ie.rfront_wid >= 0.0 and ie.rfront_loc + ie.rfront_wid <= 1.0
