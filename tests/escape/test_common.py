"""Unit tests for ``proteus.escape.common``.

Exercises the unfractionated escape-rate distribution function
``calc_unfract_fluxes``, which partitions a bulk escape rate across
elements proportional to their mass fractions in a chosen reservoir.

Invariants tested:
  - Conservation: sum of per-element rates equals the total escape rate
  - Positivity: per-element rates are non-negative when inputs are non-negative
  - Boundedness: no single element rate exceeds the total
  - Error contract: invalid reservoir string raises ValueError

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from proteus.escape.common import calc_unfract_fluxes
from proteus.utils.constants import element_list

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _make_hf_row(
    *,
    reservoir: str = 'bulk',
    esc_rate_total: float = 1e6,
    element_masses: dict | None = None,
) -> dict:
    """Build a minimal hf_row dict for calc_unfract_fluxes.

    Parameters
    ----------
    reservoir : str
        'bulk' uses '_kg_total' keys; 'outgas' uses '_kg_atm' keys.
    esc_rate_total : float
        Total escape rate [kg/s].
    element_masses : dict or None
        Per-element masses [kg]. Defaults to an asymmetric mix
        dominated by H with trace C, N, S, O.
    """
    if element_masses is None:
        element_masses = {
            'H': 1.0e20,
            'O': 5.0e19,
            'C': 1.0e18,
            'N': 5.0e17,
            'S': 1.0e16,
            'Si': 0.0,
            'Mg': 0.0,
            'Fe': 0.0,
            'Na': 0.0,
        }

    key_suffix = '_kg_total' if reservoir == 'bulk' else '_kg_atm'
    hf_row: dict = {'esc_rate_total': esc_rate_total}
    for e in element_list:
        hf_row[e + key_suffix] = element_masses.get(e, 0.0)
    return hf_row


# -----------------------------------------------------------------------
# Conservation
# -----------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_unfract_fluxes_mass_conservation_bulk():
    """Sum of per-element escape rates equals the total escape rate.

    Uses the 'bulk' reservoir with an asymmetric composition
    (H-dominated with traces) so the test discriminates against
    regressions that omit one element from the sum. An equal-mass
    composition would mask a single-element skip.
    """
    hf_row = _make_hf_row(reservoir='bulk', esc_rate_total=1e6)
    calc_unfract_fluxes(hf_row, reservoir='bulk', min_thresh=1.0)

    rate_sum = sum(hf_row.get(f'esc_rate_{e}', 0.0) for e in element_list)
    # Conservation: sum equals total to within floating-point rounding
    assert rate_sum == pytest.approx(1e6, rel=1e-12)
    # Sign guard: total is positive, so the sum must be too
    assert rate_sum > 0


@pytest.mark.physics_invariant
def test_unfract_fluxes_mass_conservation_outgas():
    """Conservation holds for the 'outgas' (atmospheric) reservoir.

    The reservoir key switches from '_kg_total' to '_kg_atm'; the
    proportional arithmetic is the same, but this test catches a
    regression that hard-codes the wrong suffix.
    """
    hf_row = _make_hf_row(reservoir='outgas', esc_rate_total=5e5)
    calc_unfract_fluxes(hf_row, reservoir='outgas', min_thresh=1.0)

    rate_sum = sum(hf_row.get(f'esc_rate_{e}', 0.0) for e in element_list)
    assert rate_sum == pytest.approx(5e5, rel=1e-12)
    # Scale guard: order of magnitude is 5e5, not 5e2 or 5e8
    assert 1e5 < rate_sum < 1e6


# -----------------------------------------------------------------------
# Proportionality and boundedness
# -----------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_unfract_fluxes_proportional_to_mass_fraction():
    """Per-element rate is proportional to the element's mass fraction.

    H holds ~65% of the total volatile mass in the default mix, so
    its escape rate should be ~65% of the total. A regression that
    distributed equally (1/N_elements) would give ~11% instead.
    """
    hf_row = _make_hf_row(reservoir='bulk', esc_rate_total=1e6)
    calc_unfract_fluxes(hf_row, reservoir='bulk', min_thresh=1.0)

    # H mass fraction: 1e20 / (1e20 + 5e19 + 1e18 + 5e17 + 1e16) ~ 0.659
    total_mass = 1e20 + 5e19 + 1e18 + 5e17 + 1e16
    expected_h_frac = 1e20 / total_mass
    actual_h_rate = hf_row['esc_rate_H']

    assert actual_h_rate == pytest.approx(expected_h_frac * 1e6, rel=1e-12)
    # Discrimination: equal distribution would give 1e6/9 ~ 1.11e5;
    # the correct H rate is ~6.59e5. The gap is > 5e5.
    assert abs(actual_h_rate - 1e6 / len(element_list)) > 5e5
    # Boundedness: no element rate exceeds the total
    for e in element_list:
        assert hf_row.get(f'esc_rate_{e}', 0.0) <= hf_row['esc_rate_total']


# -----------------------------------------------------------------------
# Edge cases
# -----------------------------------------------------------------------


def test_unfract_fluxes_below_threshold_does_not_set_rates():
    """When total volatile mass is below min_thresh, the function
    returns early without setting per-element rates.

    Edge case: desiccated planet with negligible volatiles.
    """
    hf_row = _make_hf_row(reservoir='bulk', esc_rate_total=1e6)
    # Set all masses to near-zero (below any reasonable threshold)
    for e in element_list:
        hf_row[e + '_kg_total'] = 1e-30

    calc_unfract_fluxes(hf_row, reservoir='bulk', min_thresh=1.0)

    # No esc_rate_<element> keys should be written
    for e in element_list:
        assert f'esc_rate_{e}' not in hf_row
    # esc_rate_total remains unchanged (not zeroed by early return)
    assert hf_row['esc_rate_total'] == pytest.approx(1e6, rel=1e-12)


def test_unfract_fluxes_zero_element_gets_zero_rate():
    """An element with zero mass in the reservoir gets zero escape rate,
    even when other elements have large masses.

    Edge case: Si, Mg, Fe, Na are zero in the default volatile mix.
    """
    hf_row = _make_hf_row(reservoir='bulk', esc_rate_total=1e6)
    calc_unfract_fluxes(hf_row, reservoir='bulk', min_thresh=1.0)

    # Zero-mass elements must have zero rates
    for e in ('Si', 'Mg', 'Fe', 'Na'):
        assert hf_row[f'esc_rate_{e}'] == pytest.approx(0.0, abs=1e-30)
    # Non-zero elements must have positive rates
    assert hf_row['esc_rate_H'] > 0
    assert hf_row['esc_rate_O'] > 0


# -----------------------------------------------------------------------
# Error contract
# -----------------------------------------------------------------------


def test_unfract_fluxes_invalid_reservoir_raises():
    """Invalid reservoir string raises ValueError.

    The function uses a match/case dispatch on reservoir; an
    unrecognised value must raise, not silently return.
    """
    hf_row = _make_hf_row(reservoir='bulk', esc_rate_total=1e6)
    with pytest.raises(ValueError, match='Invalid escape reservoir'):
        calc_unfract_fluxes(hf_row, reservoir='invalid', min_thresh=1.0)

    # Adjacent-valid: 'bulk' and 'outgas' must NOT raise
    hf_bulk = _make_hf_row(reservoir='bulk', esc_rate_total=1e3)
    calc_unfract_fluxes(hf_bulk, reservoir='bulk', min_thresh=1.0)
    assert 'esc_rate_H' in hf_bulk


# -----------------------------------------------------------------------
# mass_threshold: element mass below which an element counts as absent
# -----------------------------------------------------------------------

# Radius [m] and gravity [m s-2] of a 1 Earth-mass planet: 0.001 bar holds 4.92e15 kg.
_PLANET = {'R_int': 6.284777e6, 'gravity': 10.091238}
_M_STOP_AT_1_MBAR_KG = 4.918641387e15


def _stop_config(p_stop=1.0e-3, enabled=True, thresh=1.0e16):
    return SimpleNamespace(
        outgas=SimpleNamespace(mass_thresh=thresh),
        params=SimpleNamespace(
            stop=SimpleNamespace(escape=SimpleNamespace(enabled=enabled, p_stop=p_stop))
        ),
    )


@pytest.mark.parametrize(
    ('m_atm', 'expected'),
    [
        (5.0e20, 1.0e16),  # thick: mass_thresh
        (1.0e18, 1.0e15),  # thin: 1e-3 of the atmosphere
        (1.0e15, 1.0e-3 * _M_STOP_AT_1_MBAR_KG),  # below the stop: 1e-3 of the mass at p_stop
        (0.0, 1.0e-3 * _M_STOP_AT_1_MBAR_KG),
    ],
)
@pytest.mark.physics_invariant
def test_the_mass_threshold_follows_a_thin_atmosphere(m_atm, expected):
    """With a stop at 0.001 bar the threshold is 1e-3 of the atmosphere mass, at most
    mass_thresh and at least 1e-3 of the mass 4 pi R^2 p / g at the stop pressure."""
    from proteus.escape.common import mass_threshold

    got = mass_threshold(_stop_config(), _PLANET | {'M_atm': m_atm})
    assert got == pytest.approx(expected, rel=1e-9)
    # Discrimination: a stop pressure left in bar puts the lower end 1e5 times lower.
    assert got > 1.0e-3 * _M_STOP_AT_1_MBAR_KG * 0.999


@pytest.mark.parametrize(
    ('stop', 'planet'),
    [
        ({'p_stop': 3.0}, {}),  # default stop pressure
        ({'p_stop': 3.0}, {'R_int': 2.44e6, 'gravity': 3.7}),  # Mercury: 6.1e18 kg at 3 bar
        ({'enabled': False}, {}),
        ({}, {'gravity': 0.0}),  # a row without a structure
        ({}, {'R_int': 0.0}),
        ({}, {'R_int': -6.284777e6}),
        ({}, {'R_int': 1.0e200}),
        ({}, {'gravity': float('nan')}),
        ({}, {'R_int': float('nan')}),
        ({}, {'M_atm': float('nan')}),
        ({}, {'M_atm': float('inf')}),
    ],
)
def test_the_mass_threshold_stays_at_mass_thresh(stop, planet):
    """The default stop pressure, a disabled stop and an unreadable planet keep mass_thresh
    exactly, so those runs do not change."""
    from proteus.escape.common import mass_threshold

    row = _PLANET | {'M_atm': 1.0e16} | planet
    config = _stop_config(**stop)
    assert mass_threshold(config, row) == config.outgas.mass_thresh
    # Control: the same atmosphere on the reference planet lowers the threshold.
    assert mass_threshold(_stop_config(), _PLANET | {'M_atm': 1.0e16}) < 1.0e14


@pytest.mark.parametrize('missing', ['M_atm', 'R_int', 'gravity'])
def test_a_row_without_a_planet_or_atmosphere_mass_keeps_mass_thresh(missing):
    """A partial row, as before the first structure solve, gives mass_thresh."""
    from proteus.escape.common import mass_threshold

    row = _PLANET | {'M_atm': 1.0e16}
    del row[missing]
    assert mass_threshold(_stop_config(), row) == pytest.approx(1.0e16, rel=1e-15)
    row[missing] = float('nan')
    assert mass_threshold(_stop_config(), row) == pytest.approx(1.0e16, rel=1e-15)


@pytest.mark.parametrize(
    ('ratio', 'share'),
    [(1.0, 1e-3), (50.0, 1e-3), (99.999, 1e-3), (100.001, 1e-2), (1e3, 1e-3)],
)
@pytest.mark.physics_invariant
def test_the_rule_changes_where_the_stop_holds_100_times_mass_thresh(ratio, share):
    """An atmosphere at the stop pressure that weighs ``ratio`` times mass_thresh: below 100
    the threshold is 0.1 % of it, from 100 on it is mass_thresh, at most 1 % of it."""
    from proteus.escape.common import mass_threshold

    m_stop = ratio * 1.0e16
    p_stop = 1.0e-3 * m_stop / _M_STOP_AT_1_MBAR_KG
    config = _stop_config(p_stop)
    got = mass_threshold(config, _PLANET | {'M_atm': m_stop})
    assert got == pytest.approx(share * m_stop, rel=1e-4)
    assert (got == config.outgas.mass_thresh) is (ratio > 100.0)


@pytest.mark.physics_invariant
def test_five_elements_at_the_limit_hold_a_bounded_share_of_the_atmosphere():
    """Over the config domain and any row, the threshold is in (0, mass_thresh]. Above p_stop,
    5 elements at it hold at most 0.5 % of the atmosphere below the switch at 100 times
    mass_thresh, and at most 5 % from the switch on."""
    pytest.importorskip('hypothesis')
    from hypothesis import example, given, settings
    from hypothesis import strategies as st

    from proteus.escape.common import mass_threshold

    anything = st.floats(allow_nan=True, allow_infinity=True)
    mass = st.one_of(anything, st.floats(1.0e10, 1.0e23))

    @settings(max_examples=400, deadline=None, derandomize=True)
    @given(
        m_atm=mass,
        r=st.one_of(anything, st.floats(1.0e5, 1.0e9)),
        g=st.one_of(anything, st.floats(1.0, 50.0)),
        p_stop=st.floats(0.0, 1.0e6, exclude_min=True, exclude_max=True),
        thresh=st.floats(1.0e4, 1.0e20),
        enabled=st.booleans(),
    )
    @example(m_atm=1e17, r=6.3e6, g=10.0, p_stop=1e-3, thresh=1e16, enabled=True)
    def check(m_atm, r, g, p_stop, thresh, enabled):
        row = {'M_atm': m_atm, 'R_int': r, 'gravity': g}
        limit = mass_threshold(_stop_config(p_stop, enabled, thresh), row)
        assert 0.0 < limit <= thresh
        m_stop = 4.0e5 * np.pi * r * r * p_stop / g if g > 0.0 and r > 0.0 else 0.0
        if limit < thresh:
            assert enabled and 0.0 < m_stop < 100.0 * thresh
        if enabled and m_stop > 0.0 and 0.0 <= m_atm < np.inf:
            share = 0.0050001 if m_stop < 100.0 * thresh else 0.050001
            assert 5.0 * limit <= share * max(m_atm, m_stop)

    check()
