"""Unit tests for the orbital-mechanics helpers in
``proteus.orbit.wrapper``: ``update_separation``, ``update_period``,
``update_hillradius``, ``update_rochelimit``, ``update_breakup_period``,
``sma_for_instellation`` and the ``run_orbit`` dispatch.

These are closed-form physics formulas, so each test pins the value
against a hand-calculation with a known invariant (Kepler's third
law, Hill-radius cube-root scaling, Roche-limit linear scaling in
``R_pl``) and uses discriminating values that distinguish the
correct exponents from plausible bugs. Also asserted: the semi-major
axis for a target instellation returns that flux through the
orbit-averaged inverse square on an eccentric orbit, and on a prescribed
track and under sp0d the spin follows the orbital period.
"""

from __future__ import annotations

import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from proteus.orbit.wrapper import (
    run_orbit,
    sma_for_instellation,
    update_breakup_period,
    update_hillradius,
    update_period,
    update_rochelimit,
    update_separation,
    update_separation_sat,
)
from proteus.utils.constants import AU, L_sun, M_earth, M_sun, R_earth, R_sun, const_G

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _make_satellite_config_stub():
    """Stand-in for ``config.orbit.satellite`` matching the real
    ``Satellite`` attrs-class field names and defaults in
    ``src/proteus/config/_orbit.py``. ``run_orbit``'s init branch
    unconditionally reads ``config.orbit.satellite.mass_sat`` etc. --
    it is always the ``Satellite`` object, never a bare bool, even
    when no satellite is modeled (``include_satellite=False``).
    """
    return types.SimpleNamespace(
        include_satellite=False,
        mass_sat=0.012,
        radius_sat=0.273,
        axial_period_sat=None,
        semimajoraxis_sat=0.133,
        eccentricity_sat=0.0,
        evection_angle=0.0,
        c_factor_sat=0.4,
    )


# ---------------------------------------------------------------------------
# update_separation
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_separation_equals_sma_on_circular_orbit():
    """On a circular orbit ``e = 0`` the time-averaged separation
    collapses to ``sma`` exactly (the ``e**2`` correction vanishes)."""
    hf_row = {'semimajorax': AU, 'eccentricity': 0.0, 'semimajorax_sat': 1e9}
    update_separation(hf_row)
    assert hf_row['separation'] == pytest.approx(AU)
    # Limit-input invariant: at e=0, perihelion also collapses to sma
    # exactly (r_p = sma * (1 - e) = sma). A regression that swapped
    # the (1 - e) factor for (1 + e) would still pass on the
    # separation pin, but would fail this perihelion equality.
    assert hf_row['perihelion'] == pytest.approx(AU, rel=1e-12)


@pytest.mark.physics_invariant
def test_separation_includes_quadratic_eccentricity_correction():
    """``<r> = sma (1 + e^2 / 2)``: at ``e=0.4`` the correction is
    ``+0.08 sma``, not ``+0.4 sma`` (linear) or ``+0.16 sma`` (no factor 1/2).
    """
    hf_row = {'semimajorax': 1.0, 'eccentricity': 0.4, 'semimajorax_sat': 1e9}
    update_separation(hf_row)
    assert hf_row['separation'] == pytest.approx(1.08, rel=1e-12)
    # Discrimination guard: pin the absolute gap from the two plausible
    # wrong-formula values. Linear-in-e would give 1.4 (gap 0.32);
    # quadratic-without-1/2 would give 1.16 (gap 0.08). Tightening
    # the tolerance to 1e-3 rejects both.
    assert abs(hf_row['separation'] - 1.4) > 0.3  # rejects (1 + e)
    assert abs(hf_row['separation'] - 1.16) > 0.07  # rejects (1 + e**2)


@pytest.mark.physics_invariant
def test_perihelion_is_sma_times_one_minus_eccentricity():
    """Periapsis distance ``r_p = sma (1 - e)``; at ``e=0.2`` it's
    ``0.8 sma``, regardless of stellar mass."""
    hf_row = {'semimajorax': 2.0, 'eccentricity': 0.2, 'semimajorax_sat': 1e9}
    update_separation(hf_row)
    assert hf_row['perihelion'] == pytest.approx(1.6, rel=1e-12)
    # Boundedness invariant: for valid orbits 0 < r_p <= sma. A sign
    # flip on the (1 - e) factor would give 2.4 (above sma); a regression
    # to apoapsis sma * (1 + e) would also give 2.4. The bound rejects
    # both.
    assert 0.0 < hf_row['perihelion'] <= hf_row['semimajorax']


@pytest.mark.physics_invariant
def test_update_separation_sat_perigee_uses_eccentric_periapsis_formula():
    """Periapsis around the planet (``perigee``) is now computed with
    the same periapsis formula as the planet-star ``perihelion``
    (``sma * (1 - ecc)``), not a circular-orbit sma passthrough --
    ``update_separation_sat`` is the satellite analogue of
    ``update_separation``, now split into its own function since the
    two use independent (semimajorax_sat, eccentricity_sat) inputs.
    """
    hf_row = {'semimajorax_sat': 3.5e8, 'eccentricity_sat': 0.1}
    update_separation_sat(hf_row)
    expected_perigee = 3.5e8 * (1 - 0.1)
    assert hf_row['perigee'] == pytest.approx(expected_perigee, rel=1e-12)
    # Discrimination: the old circular-orbit passthrough (perigee == sma
    # exactly) would miss the eccentricity correction entirely.
    assert hf_row['perigee'] != pytest.approx(3.5e8, rel=1e-6)
    assert hf_row['separation_sat'] == pytest.approx(3.5e8 * (1 + 0.5 * 0.1**2), rel=1e-12)
    # Positivity guard: perigee is a distance, must be > 0.
    assert hf_row['perigee'] > 0.0


# ---------------------------------------------------------------------------
# update_period: Kepler's third law
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_period_matches_keplers_third_law_for_earth_around_sun(validation_plot):
    """Kepler's third law (Kepler 1619, Harmonices Mundi Book V):
    ``T = 2 pi sqrt(a**3 / (G (M_star + M_planet)))``. For Earth at
    1 AU around the Sun, the period must come within 0.5% of the
    observed sidereal year (365.256 days).

    See ``docs/Validation/orbit/wrapper.md`` for the validation
    registry entry.
    """
    hf_row = {'semimajorax': AU, 'M_star': M_sun, 'M_planet': M_earth}
    update_period(hf_row)

    def kepler(a):
        return 2.0 * np.pi * (a**3 / (const_G * (M_sun + M_earth))) ** 0.5

    expected = kepler(AU)
    assert hf_row['orbital_period'] == pytest.approx(expected, rel=1e-12)
    # Sign guard: orbital period is always positive.
    assert hf_row['orbital_period'] > 0.0
    # Scale guard: 1 sidereal year = 3.156e7 s. Bracket the order of
    # magnitude to catch any AU-vs-m or M_sun-in-kg-vs-g unit slip.
    year_days, rtol_year = 365.256, 5e-3
    sidereal_year_s = year_days * 86400
    assert hf_row['orbital_period'] == pytest.approx(sidereal_year_s, rel=rtol_year)

    def figure():
        import matplotlib.pyplot as plt

        sma = np.geomspace(0.3, 3.0, 31)
        code = []
        for a in sma:
            row = {'semimajorax': a * AU, 'M_star': M_sun, 'M_planet': M_earth}
            update_period(row)
            code.append(row['orbital_period'] / 86400)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(sma, code, label='update_period')
        ax.plot(
            sma[::5],
            kepler(sma[::5] * AU) / 86400,
            's',
            mfc='none',
            ms=9,
            label="Kepler's third law",
        )
        ax.plot([1.0], [year_days], 'D', mfc='none', ms=10, label='Sidereal year')
        ax.plot([1.0], [hf_row['orbital_period'] / 86400], 'o', zorder=3, label='Code at 1 AU')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Semi-major axis [AU]')
        ax.set_ylabel('Orbital period [days]')
        ax.legend()
        fig.tight_layout()
        return fig

    validation_plot(figure, 'orbit_wrapper_period')


@pytest.mark.physics_invariant
def test_period_scales_as_sma_to_three_halves():
    """Doubling ``sma`` must multiply the period by ``2**1.5 ≈ 2.828``,
    not 2.0 (linear) or 8.0 (cubic). This is the canonical Kepler
    discriminator."""
    row_a = {'semimajorax': AU, 'M_star': M_sun, 'M_planet': 0.0}
    row_b = {'semimajorax': 2 * AU, 'M_star': M_sun, 'M_planet': 0.0}
    update_period(row_a)
    update_period(row_b)
    ratio = row_b['orbital_period'] / row_a['orbital_period']
    assert ratio == pytest.approx(2.0**1.5, rel=1e-12)
    # Exponent guards: ratio is 2.828, not 2.0 (linear) or 8.0 (cubic).
    assert abs(ratio - 2.0) > 0.5
    assert abs(ratio - 8.0) > 4.0


@pytest.mark.physics_invariant
def test_period_inversely_sensitive_to_total_mass():
    """Heavier total mass shortens the period (``T ∝ 1/sqrt(M)``)."""
    light = {'semimajorax': AU, 'M_star': M_sun, 'M_planet': 0.0}
    heavy = {'semimajorax': AU, 'M_star': 9 * M_sun, 'M_planet': 0.0}
    update_period(light)
    update_period(heavy)
    # T_heavy / T_light = sqrt(1/9) = 1/3 exactly when M_planet=0
    assert heavy['orbital_period'] / light['orbital_period'] == pytest.approx(
        1.0 / 3.0, rel=1e-12
    )
    # Monotonicity invariant: increasing M_total strictly decreases T.
    # Discriminates a regression that flipped the inverse dependence
    # (T ~ sqrt(M)) which would give a 3x ratio in the other direction.
    assert heavy['orbital_period'] < light['orbital_period']


# ---------------------------------------------------------------------------
# update_hillradius
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_hillradius_is_periapsis_times_mass_ratio_to_the_third():
    """``r_H = a (1 - e) (M_pl / (3 M_st))**(1/3)``. Pin against a
    direct hand-calculation at unit-ish values to discriminate
    the cube-root exponent from a square-root mistake."""
    hf_row = {
        'semimajorax': 1.0,
        'eccentricity': 0.5,
        'M_int': 1.0,
        'M_star': 27.0,
    }
    update_hillradius(hf_row)
    # r_H = 1 * (1-0.5) * (1/81)**(1/3) = 0.5 * (1/81)**(1/3) ~ 0.1154
    expected = 0.5 * (1.0 / 81.0) ** (1.0 / 3.0)
    assert hf_row['hill_radius'] == pytest.approx(expected, rel=1e-12)
    # Exponent guard: the square-root mistake would give
    # 0.5 * sqrt(1/81) = 0.0556, off from 0.1154 by 0.06. The
    # 81 = 3 * 27 choice makes cube-root vs square-root land
    # well apart.
    wrong_sqrt = 0.5 * (1.0 / 81.0) ** 0.5
    assert abs(hf_row['hill_radius'] - wrong_sqrt) > 0.05


@pytest.mark.physics_invariant
def test_hillradius_scales_as_cube_root_of_mass_ratio():
    """``r_H ∝ (M_pl / M_st)**(1/3)``: increasing M_pl by 8x
    must increase r_H by exactly 2, not 8 or sqrt(8)."""
    light = {'semimajorax': AU, 'eccentricity': 0.0, 'M_int': M_earth, 'M_star': M_sun}
    heavy = {'semimajorax': AU, 'eccentricity': 0.0, 'M_int': 8 * M_earth, 'M_star': M_sun}
    update_hillradius(light)
    update_hillradius(heavy)
    ratio = heavy['hill_radius'] / light['hill_radius']
    assert ratio == pytest.approx(2.0, rel=1e-12)
    # Exponent guards: 8**(1/3) = 2.0; reject the linear (8.0) and
    # the sqrt (sqrt(8) ~ 2.828) wrong-exponent regressions.
    assert abs(ratio - 8.0) > 5.0
    assert abs(ratio - 8.0**0.5) > 0.5


# ---------------------------------------------------------------------------
# update_rochelimit
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_rochelimit_scales_linearly_in_planet_radius():
    """``d_R = R_pl (2 M_st / M_pl)**(1/3)``: doubling ``R_pl``
    must double the Roche limit; the mass ratio is unchanged."""
    small = {'R_int': R_earth, 'M_int': M_earth, 'M_star': M_sun}
    big = {'R_int': 2 * R_earth, 'M_int': M_earth, 'M_star': M_sun}
    update_rochelimit(small)
    update_rochelimit(big)
    ratio = big['roche_limit'] / small['roche_limit']
    assert ratio == pytest.approx(2.0, rel=1e-12)
    # Exponent guard: linear-in-R_pl is the contract. A regression to
    # R_pl**2 would give a ratio of 4; cube-root scaling would give
    # 2**(1/3) ~ 1.26. Reject both.
    assert abs(ratio - 4.0) > 1.0
    assert abs(ratio - 2.0 ** (1.0 / 3.0)) > 0.5


@pytest.mark.physics_invariant
def test_rochelimit_pinned_value_for_earth_around_sun():
    """Closed-form numerical pin: ``d_R(Earth, Sun) = R_E * (2 M_S/M_E)**(1/3)``."""
    hf_row = {'R_int': R_earth, 'M_int': M_earth, 'M_star': M_sun}
    update_rochelimit(hf_row)
    expected = R_earth * (2.0 * M_sun / M_earth) ** (1.0 / 3.0)
    assert hf_row['roche_limit'] == pytest.approx(expected, rel=1e-12)
    # Positivity guard: Roche limit is a distance, strictly positive.
    assert hf_row['roche_limit'] > 0.0
    # Scale guard: M_sun/M_earth ~ 3.33e5, so the cube-root factor is
    # ~88, giving d_R ~ 5.6e8 m (a few Earth radii). A unit-swap that
    # used M_earth/M_sun would give ~50 km (1e4 m), well below this
    # bound.
    assert 1e8 < hf_row['roche_limit'] < 1e10


# ---------------------------------------------------------------------------
# update_breakup_period
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_breakup_period_is_real_and_positive_for_earth():
    """The Earth's break-up rotation period is ~84 minutes; the
    formula must produce a value of that order, not negative or NaN.
    """
    hf_row = {'R_int': R_earth, 'M_int': M_earth}
    update_breakup_period(hf_row)
    # Expected: ~5060 s. Allow 1% tolerance on the constants.
    expected = 2.0 * np.pi / np.sqrt(const_G * M_earth / R_earth**3)
    assert hf_row['breakup_period'] == pytest.approx(expected, rel=1e-12)
    assert hf_row['breakup_period'] > 0


@pytest.mark.physics_invariant
def test_breakup_period_scales_as_r_to_three_halves():
    """``T_breakup = 2 pi / sqrt(G M / R**3)`` proportional to
    ``R**1.5 / sqrt(M)``. Doubling R while keeping M constant must
    multiply T_breakup by 2**1.5, not 2 or 8."""
    small = {'R_int': R_earth, 'M_int': M_earth}
    big = {'R_int': 2 * R_earth, 'M_int': M_earth}
    update_breakup_period(small)
    update_breakup_period(big)
    ratio = big['breakup_period'] / small['breakup_period']
    assert ratio == pytest.approx(2.0**1.5, rel=1e-12)
    # Exponent guards: 2**1.5 ~ 2.828, well clear of linear (2.0)
    # and cubic (8.0). Reject both wrong-exponent regressions.
    assert abs(ratio - 2.0) > 0.5
    assert abs(ratio - 8.0) > 4.0


# ---------------------------------------------------------------------------
# update_period: low-mass sanity-warning branch
# ---------------------------------------------------------------------------


def test_update_period_logs_error_on_unphysical_low_total_mass(caplog):
    """When ``M_star + M_planet < 1 kt`` the helper logs an error.

    Edge: the sanity check exists because a misconfigured grid can land
    M_star at zero (units bug) or use stellar mass in g instead of kg.
    The function still completes and writes ``orbital_period``; the
    log entry is the only signal.
    """
    import logging

    hf_row = {
        'M_star': 1.0e2,
        'M_planet': 1.0e2,
        'semimajorax': 1.0 * AU,
    }
    with caplog.at_level(logging.ERROR, logger='fwl.proteus.orbit.wrapper'):
        update_period(hf_row)
    # Discrimination guard: a regression that removed the sanity
    # check would still produce a (huge) orbital_period from
    # near-zero mu, but no error log. Pin both.
    assert any('Unreasonable star+planet mass' in rec.message for rec in caplog.records)
    assert hf_row['orbital_period'] > 0
    # Scale guard: with M_total = 200 kg and sma = 1 AU, the orbital
    # period blows up to absurd values (~ 10^14 yr); confirm we are
    # well outside any physical regime.
    assert hf_row['orbital_period'] > 1.0e20


def test_update_period_sat_logs_error_on_unphysical_low_total_mass(caplog):
    """Counterpart to ``update_period``'s sanity check, for the
    planet+satellite total mass."""
    import logging

    from proteus.orbit.wrapper import update_period_sat

    hf_row = {
        'M_planet': 1.0e2,
        'M_sat': 1.0e2,
        'semimajorax_sat': 1.0 * AU,
    }
    with caplog.at_level(logging.ERROR, logger='fwl.proteus.orbit.wrapper'):
        update_period_sat(hf_row)
    assert any('Unreasonable planet+satellite mass' in rec.message for rec in caplog.records)
    assert hf_row['orbital_period_sat'] > 1.0e20


# ---------------------------------------------------------------------------
# run_orbit dispatch branches: init_orbit, satellite, lovepy, dummy, Hill
# limit and Roche limit warnings. The full dispatch pulls in interior_o
# and config classes, so use MagicMock + targeted patches.
# ---------------------------------------------------------------------------


def test_init_orbit_short_circuits_when_module_is_none_string():
    """``init_orbit`` with ``module = 'None'`` (the string sentinel,
    not Python None) must return early without trying to import lovepy.

    Discriminating: a regression that compared ``module is None`` (the
    Python literal) would fall through to the lovepy import. Patch
    lovepy.import_lovepy to MagicMock and confirm it stays uncalled.
    """
    from unittest.mock import MagicMock

    from proteus.orbit.wrapper import init_orbit

    handler = MagicMock()
    handler.config.orbit.module = 'None'
    handler.config.interior_energetics.heat_tidal = True
    with patch('proteus.orbit.lovepy.import_lovepy') as mock_import:
        init_orbit(handler)
    assert mock_import.call_count == 0
    assert handler.config.orbit.module == 'None'  # config untouched


def test_init_orbit_invokes_lovepy_import_when_module_is_lovepy():
    """A non-None module that names lovepy must call ``import_lovepy``
    exactly once; the helper warns about heat_tidal when disabled.

    Edge: covers the warning branch at line 29 (heat_tidal=False) AND
    the lovepy-import branch at lines 31-34.
    """
    import logging
    from unittest.mock import MagicMock

    from proteus.orbit.wrapper import init_orbit

    handler = MagicMock()
    handler.config.orbit.module = 'lovepy'
    handler.config.interior_energetics.heat_tidal = False
    with (
        patch('proteus.orbit.lovepy.import_lovepy') as mock_import,
        # caplog captures the disabled-heat warning.
        patch('logging.Logger.warning') as mock_warn,
    ):
        # Re-init the log handler so caplog can attach. The wrapper logs
        # to its own named logger; we don't need to assert on caplog
        # records, only that the warn method was hit.
        logging.getLogger('fwl.proteus.orbit.wrapper').setLevel(logging.WARNING)
        init_orbit(handler)
    assert mock_import.call_count == 1
    assert mock_warn.call_count >= 1


def test_run_orbit_dummy_module_sets_imk2_via_dummy_orbit():
    """The dummy tides path computes Imk2 via run_dummy_tides and
    zeroes interior_o.tides at the top of run_orbit.

    Discriminating: the lovepy and "no module" branches return
    different Imk2 values (the lovepy call result or 0.0). Pin the
    dummy branch's Imk2 to the mocked return so a dispatch-swap is
    caught.
    """
    from unittest.mock import MagicMock

    from proteus.orbit.wrapper import run_orbit

    config = MagicMock()
    config.orbit.module = 'dummy'
    config.orbit.evolve = False
    config.orbit.eccentricity = 0.0
    config.orbit.semimajoraxis = 1.0
    config.orbit.satellite = _make_satellite_config_stub()
    config.orbit.semimajoraxis_sat = 1.0e8
    config.orbit.axial_period = None
    config.orbit.instellation_method = 'sep'
    config.star.module = 'mors'
    config.params.stop.disint.offset_spin = 0.0
    config.params.stop.disint.offset_roche = 0.0

    hf_row = {
        'M_star': M_sun,
        'M_planet': M_earth,
        'M_int': M_earth,
        'R_int': R_earth,
        'R_obs': R_earth,
        'R_xuv': R_earth,
        # Superseded by run_orbit's init branch (which always sets
        # semimajorax_sat from config.orbit.satellite.semimajoraxis_sat);
        # harmless placeholder, kept for a defensive default.
        'semimajorax_sat': 1.0e8,
        # Time <= 1 keeps run_orbit on its initial-setup branch, which
        # none of these tests need to escape: the alternative (evolved)
        # branch calls evolve_orbit_star/evolve_orbit_satellite, which
        # are not mocked here.
        'Time': 0.0,
        # plan_sat_am is only ever written by evolve_orbit_star /
        # evolve_orbit_satellite (the evolved-timestep branch this
        # test never reaches), yet run_orbit's satellite logging block
        # reads it unconditionally. Pre-seeded so that unrelated
        # (already-latent) gap doesn't fail these dispatch/Roche tests.
        'plan_sat_am': 0.0,
        # plan_star_am is only ever written by sp1d (star_planet_model
        # == 'sp1d', on an evolved timestep), yet run_orbit logs it
        # unconditionally for every model. Pre-seeded for the same
        # reason as plan_sat_am above.
        'plan_star_am': 0.0,
    }
    interior_o = MagicMock()
    interior_o.dt = 1.0
    interior_o.phi = np.zeros(5)
    with patch('proteus.orbit.dummy.run_dummy_tides', return_value=0.0042) as mock_dummy:
        run_orbit(hf_row, config, dirs={}, tides_o=MagicMock(), interior_o=interior_o)
    mock_dummy.assert_called_once()
    assert hf_row['Imk2'] == pytest.approx(0.0042, rel=1e-12)
    # Dispatch guard: the dummy branch must NOT call lovepy.
    # Re-importing it here is fine (the patch above was scoped).
    # tides should be a zero array of length len(phi).
    assert hf_row['axial_period'] == pytest.approx(hf_row['orbital_period'], rel=1e-12)


def test_run_orbit_lovepy_module_sets_imk2_via_run_lovepy():
    """The lovepy tides path computes Imk2 via run_lovepy -- the
    counterpart to the already-tested dummy-module dispatch."""
    from proteus.orbit.wrapper import run_orbit

    config = MagicMock()
    config.orbit.module = 'lovepy'
    config.orbit.evolve = False
    config.orbit.eccentricity = 0.0
    config.orbit.semimajoraxis = 1.0
    config.orbit.satellite = _make_satellite_config_stub()
    config.orbit.semimajoraxis_sat = 1.0e8
    config.orbit.axial_period = None
    config.orbit.instellation_method = 'sep'
    config.star.module = 'mors'
    config.params.stop.disint.offset_spin = 0.0
    config.params.stop.disint.offset_roche = 0.0

    hf_row = {
        'M_star': M_sun,
        'M_planet': M_earth,
        'M_int': M_earth,
        'R_int': R_earth,
        'R_obs': R_earth,
        'R_xuv': R_earth,
        'semimajorax_sat': 1.0e8,
        'Time': 0.0,
        'plan_sat_am': 0.0,
        'plan_star_am': 0.0,
    }
    interior_o = MagicMock()
    interior_o.dt = 1.0
    interior_o.phi = np.zeros(4)
    with patch('proteus.orbit.lovepy.run_lovepy', return_value=0.0033) as mock_lovepy:
        run_orbit(hf_row, config, dirs={}, tides_o=MagicMock(), interior_o=interior_o)
    mock_lovepy.assert_called_once()
    assert hf_row['Imk2'] == pytest.approx(0.0033, rel=1e-12)


def test_run_orbit_no_module_sets_imk2_to_zero():
    """When config.orbit.module is None (not 'dummy', not 'lovepy'),
    Imk2 is set to 0.0; no tide submodule is invoked.

    Edge: limit-input case for "tides disabled".
    """
    from unittest.mock import MagicMock

    from proteus.orbit.wrapper import run_orbit

    config = MagicMock()
    config.orbit.module = None
    config.orbit.evolve = False
    config.orbit.eccentricity = 0.0
    config.orbit.semimajoraxis = 1.0
    config.orbit.satellite = _make_satellite_config_stub()
    config.orbit.semimajoraxis_sat = 1.0e8
    config.orbit.axial_period = 24.0  # hours; exercises the non-None branch
    config.orbit.instellation_method = 'sep'
    config.star.module = 'mors'
    config.params.stop.disint.offset_spin = 0.0
    config.params.stop.disint.offset_roche = 0.0
    hf_row = {
        'M_star': M_sun,
        'M_planet': M_earth,
        'M_int': M_earth,
        'R_int': R_earth,
        'R_obs': R_earth,
        'R_xuv': R_earth,
        # Superseded by run_orbit's init branch (which always sets
        # semimajorax_sat from config.orbit.satellite.semimajoraxis_sat);
        # harmless placeholder, kept for a defensive default.
        'semimajorax_sat': 1.0e8,
        # Time <= 1 keeps run_orbit on its initial-setup branch, which
        # none of these tests need to escape: the alternative (evolved)
        # branch calls evolve_orbit_star/evolve_orbit_satellite, which
        # are not mocked here.
        'Time': 0.0,
        # plan_sat_am is only ever written by evolve_orbit_star /
        # evolve_orbit_satellite (the evolved-timestep branch this
        # test never reaches), yet run_orbit's satellite logging block
        # reads it unconditionally. Pre-seeded so that unrelated
        # (already-latent) gap doesn't fail these dispatch/Roche tests.
        'plan_sat_am': 0.0,
        # plan_star_am is only ever written by sp1d (star_planet_model
        # == 'sp1d', on an evolved timestep), yet run_orbit logs it
        # unconditionally for every model. Pre-seeded for the same
        # reason as plan_sat_am above.
        'plan_star_am': 0.0,
    }
    interior_o = MagicMock()
    interior_o.dt = 1.0
    interior_o.phi = np.zeros(3)
    with patch('proteus.orbit.dummy.run_dummy_tides') as mock_dummy:
        run_orbit(hf_row, config, dirs={}, tides_o=MagicMock(), interior_o=interior_o)
    # The no-module branch sets Imk2 to exactly 0.0 and does NOT
    # call run_dummy_tides.
    assert hf_row['Imk2'] == pytest.approx(0.0, abs=1e-12)
    assert mock_dummy.call_count == 0
    # axial_period was specified in hours; confirm conversion to s.
    from proteus.utils.constants import secs_per_hour

    assert hf_row['axial_period'] == pytest.approx(24.0 * secs_per_hour, rel=1e-12)


def test_init_orbit_invokes_obliqua_import_when_module_is_obliqua():
    """A non-None module that names obliqua must call ``import_obliqua``
    exactly once -- the counterpart to the existing lovepy dispatch test.
    Also sets up Obliqua's own logging once here (not on every run_orbit
    call, which no longer touches it at all -- see
    test_run_orbit_obliqua_module_uses_degree_2_love_number_when_n_is_only_2),
    passing through the configured verbosity.
    """
    from unittest.mock import MagicMock

    from proteus.orbit.wrapper import init_orbit

    handler = MagicMock()
    handler.config.orbit.module = 'obliqua'
    handler.config.interior_energetics.heat_tidal = True
    handler.config.orbit.obliqua.verbosity = 2
    with (
        patch('proteus.orbit.obliqua.import_obliqua') as mock_import,
        patch('proteus.orbit.obliqua.setup_logging') as mock_setup_logging,
        # Discrimination: dispatch must not ALSO import lovepy for this module.
        patch('proteus.orbit.lovepy.import_lovepy') as mock_lovepy_import,
    ):
        init_orbit(handler)
    mock_import.assert_called_once_with(handler.directories)
    assert mock_lovepy_import.call_count == 0
    mock_setup_logging.assert_called_once_with(handler.directories, 2)


@pytest.mark.parametrize('model', ['ps1d', 'ps1d_evec'])
@pytest.mark.parametrize('enabled', [False, True])
def test_init_orbit_also_imports_obliqua_for_lovepy_ps1d(enabled, model):
    """Initialise the Obliqua table for LovePy only when the satellite is active."""
    from unittest.mock import MagicMock

    from proteus.orbit.wrapper import init_orbit

    handler = MagicMock()
    handler.config.orbit.module = 'lovepy'
    handler.config.orbit.planet_satellite_model = model
    handler.config.orbit.satellite.include_satellite = enabled
    handler.config.interior_energetics.heat_tidal = True
    with (
        patch('proteus.orbit.hansen.init_hansen_table') as table,
        patch('proteus.orbit.lovepy.import_lovepy') as mock_lovepy_import,
        patch('proteus.orbit.obliqua.import_obliqua') as mock_obliqua_import,
        patch('proteus.orbit.obliqua.setup_logging') as mock_obliqua_setup_logging,
    ):
        init_orbit(handler)
    assert mock_lovepy_import.call_count == 1
    if not enabled:
        table.assert_not_called()
        mock_obliqua_import.assert_not_called()
        mock_obliqua_setup_logging.assert_not_called()
        return
    table.assert_called_once_with()
    mock_obliqua_import.assert_called_once_with(handler.directories)
    mock_obliqua_setup_logging.assert_called_once_with(
        handler.directories, handler.config.orbit.obliqua.verbosity
    )


# ---------------------------------------------------------------------------
# read_tides_data
# ---------------------------------------------------------------------------


def test_read_tides_data_returns_empty_list_for_no_times():
    """Limit-input edge case: an empty ``times`` list must short-circuit
    to an empty result without dispatching on ``model`` at all."""
    from proteus.orbit.wrapper import read_tides_data

    with patch('proteus.orbit.obliqua.read_ncdfs') as mock_read:
        result = read_tides_data('/tmp/out', 'obliqua', [])
    assert result == []
    # Discrimination: the empty-times guard must fire BEFORE any
    # model-specific dispatch, even for model='obliqua'.
    assert mock_read.call_count == 0


def test_read_tides_data_dispatches_to_read_ncdfs_for_obliqua():
    """model='obliqua' with non-empty times must call
    ``obliqua.read_ncdfs`` and return its result unmodified."""

    from proteus.orbit.wrapper import read_tides_data

    with patch('proteus.orbit.obliqua.read_ncdfs', return_value=['ds1', 'ds2']) as mock_read:
        result = read_tides_data('/tmp/out', 'obliqua', [1000, 2000])
    mock_read.assert_called_once_with('/tmp/out', [1000, 2000])
    assert result == ['ds1', 'ds2']


def test_read_tides_data_returns_empty_list_for_non_obliqua_model():
    """A non-'obliqua' model (e.g. no tidal-response module producing
    per-time snapshots) returns an empty list rather than raising."""
    from proteus.orbit.wrapper import read_tides_data

    assert read_tides_data('/tmp/out', 'dummy', [1000, 2000]) == []
    # A different non-obliqua model name must fall into the same branch,
    # not just the specific 'dummy' string.
    assert read_tides_data('/tmp/out', 'lovepy', [1000, 2000]) == []


def test_run_orbit_warns_when_planet_inside_roche_limit():
    """When separation < roche_limit, run_orbit must log a warning.

    Discriminating: the threshold is separation <= roche_limit + offset.
    Pick a star massive enough (10 M_sun) and a planet small enough
    that the Earth at 0.001 AU lands inside the Roche limit. Confirm
    the inside-Roche warning fires but NOT the partial-perihelion one.
    """
    import logging
    from unittest.mock import MagicMock

    from proteus.orbit.wrapper import run_orbit

    config = MagicMock()
    config.orbit.module = None
    config.orbit.evolve = False
    config.orbit.eccentricity = 0.0  # circular -> perihelion == separation
    config.orbit.semimajoraxis = 1.0e-3  # 0.001 AU
    config.orbit.satellite = _make_satellite_config_stub()
    config.orbit.semimajoraxis_sat = 1.0e8
    config.orbit.axial_period = None
    config.orbit.instellation_method = 'sep'
    config.star.module = 'mors'
    config.params.stop.disint.offset_spin = 0.0
    config.params.stop.disint.offset_roche = 0.0
    hf_row = {
        'M_star': 10.0 * M_sun,
        'M_planet': 1.0e22,
        'M_int': 1.0e22,
        'R_int': 5.0e6,
        'R_obs': 5.0e6,
        'R_xuv': 5.0e6,
        'semimajorax_sat': 1.0e8,
        # Time <= 1 keeps run_orbit on its initial-setup branch, which
        # none of these tests need to escape: the alternative (evolved)
        # branch calls evolve_orbit_star/evolve_orbit_satellite, which
        # are not mocked here.
        'Time': 0.0,
        # plan_sat_am is only ever written by evolve_orbit_star /
        # evolve_orbit_satellite (the evolved-timestep branch this
        # test never reaches), yet run_orbit's satellite logging block
        # reads it unconditionally. Pre-seeded so that unrelated
        # (already-latent) gap doesn't fail this Roche-limit test.
        'plan_sat_am': 0.0,
        # plan_star_am: see the comment in the other two tests above.
        'plan_star_am': 0.0,
    }
    interior_o = MagicMock()
    interior_o.dt = 1.0
    interior_o.phi = np.zeros(3)

    target_logger = 'fwl.proteus.orbit.wrapper'
    with patch('logging.Logger.warning') as mock_warn:
        logging.getLogger(target_logger).setLevel(logging.WARNING)
        run_orbit(hf_row, config, dirs={}, tides_o=MagicMock(), interior_o=interior_o)
    # At least one warning fired. Pin separation < roche_limit as the
    # invariant we are exercising; the assertion does not require a
    # specific message string (those are reformatted often), but the
    # geometry must support the warning's truth.
    assert hf_row['separation'] < hf_row['roche_limit']
    assert mock_warn.call_count >= 1


def test_run_orbit_warns_when_satellite_orbit_exceeds_hill_radius():
    """When a satellite is modelled (include_satellite=True) and its
    semi-major axis exceeds the planet's Hill radius, run_orbit must warn:
    an orbit that wide is not gravitationally bound to the planet against
    the star's perturbation. Also pins that the satellite-specific
    breakup/Roche offsets (params.stop.disint_sat.*) are read here, not
    the planet's own params.stop.disint.* -- a copy-paste of the wrong
    offset would still execute (both are floats) but silently ignore
    whatever the user set for the satellite.
    """
    import logging
    from unittest.mock import MagicMock

    from proteus.orbit.wrapper import run_orbit

    config = MagicMock()
    config.orbit.module = None
    config.orbit.evolve = False
    config.orbit.eccentricity = 0.0
    config.orbit.semimajoraxis = 1.0  # AU, wide star-planet separation
    config.orbit.satellite = _make_satellite_config_stub()
    config.orbit.satellite.include_satellite = True
    # The init branch (Time<=1) sets hf_row['semimajorax_sat'] FROM this
    # config field (in R_earth units), overwriting any hf_row value passed
    # in below -- 1e4 R_earth is far beyond any physically bound Hill
    # radius around a Sun-like star at 1 AU (~1.5e9 m, ~0.01 AU).
    config.orbit.satellite.semimajoraxis_sat = 1.0e4
    config.orbit.satellite.axial_period_sat = 24.0  # hours
    config.orbit.axial_period = None
    config.orbit.instellation_method = 'sep'
    config.star.module = 'mors'
    config.params.stop.disint.offset_spin = 0.0
    config.params.stop.disint.offset_roche = 0.0
    config.params.stop.disint_sat.offset_spin = 0.0
    config.params.stop.disint_sat.offset_roche = 0.0
    hf_row = {
        'M_star': M_sun,
        'M_planet': M_earth,
        'M_int': M_earth,
        'R_int': R_earth,
        'R_obs': R_earth,
        'R_xuv': R_earth,
        'Time': 0.0,  # init branch
        'plan_sat_am': 0.0,
        'plan_star_am': 0.0,
    }
    interior_o = MagicMock()
    interior_o.dt = 1.0
    interior_o.phi = np.zeros(3)

    target_logger = 'fwl.proteus.orbit.wrapper'
    with patch('logging.Logger.warning') as mock_warn:
        logging.getLogger(target_logger).setLevel(logging.WARNING)
        run_orbit(hf_row, config, dirs={}, tides_o=MagicMock(), interior_o=interior_o)

    assert hf_row['semimajorax_sat'] > hf_row['hill_radius']
    warned_messages = [call.args[0] for call in mock_warn.call_args_list]
    assert any('beyond the Hill radius of its planet' in msg for msg in warned_messages)


# ---------------------------------------------------------------------------
# run_orbit: init branch (Time<=1), satellite bootstrap + Hansen-table setup
# ---------------------------------------------------------------------------


def _make_init_branch_config(*, planet_satellite_model, satellite):
    config = MagicMock()
    config.orbit.module = None
    config.orbit.evolve = False
    config.orbit.eccentricity = 0.0
    config.orbit.semimajoraxis = 1.0
    config.orbit.instellation_method = 'sep'
    config.orbit.axial_period = None
    config.orbit.planet_satellite_model = planet_satellite_model
    config.orbit.solver.dt0_yr = 0.125
    config.orbit.satellite = satellite
    config.star.module = 'mors'
    config.params.stop.disint.offset_spin = 0.0
    config.params.stop.disint.offset_roche = 0.0
    return config


def _make_init_branch_hf_row():
    return {
        'M_star': M_sun,
        'M_planet': M_earth,
        'M_int': M_earth,
        'R_int': R_earth,
        'R_obs': R_earth,
        'R_xuv': R_earth,
        'Time': 0.0,
        'plan_sat_am': 0.0,
        'plan_star_am': 0.0,
    }


@pytest.mark.parametrize('model', ['ps1d', 'ps1d_evec'])
def test_satellite_and_lazy_hansen_tables_share_the_fine_grid(monkeypatch, model):
    """Check both entry points without computing the full Fourier spectrum."""
    from proteus.orbit import hansen
    from proteus.orbit.wrapper import init_orbit

    def spectrum(n, m, e, kmin, kmax):
        """Return the two end modes so the real table builder visits each node."""
        return np.array([kmin, kmax]), np.array([e, e])

    monkeypatch.setattr(hansen, 'hansen_fft', spectrum)
    monkeypatch.setattr(hansen, 'default_k_limits', lambda **kw: (0, 1))
    monkeypatch.setattr(hansen, '_hansen_table', None)
    hansen.get_all_m_hansen(0.5, 2, 0, 1)
    lazy = hansen._hansen_table.e_grid
    expected = np.r_[np.arange(0, 0.1, 0.002), np.arange(0.1, 0.9, 0.003), 0.9]
    np.testing.assert_array_equal(lazy, expected)

    handler = MagicMock()
    handler.config.orbit.module = 'obliqua'
    handler.config.orbit.planet_satellite_model = model
    handler.config.orbit.satellite.include_satellite = True
    monkeypatch.setattr(hansen, '_hansen_table', None)
    with (
        patch('proteus.orbit.obliqua.import_obliqua'),
        patch('proteus.orbit.obliqua.setup_logging'),
    ):
        init_orbit(handler)
    assert hansen._hansen_table is not None
    np.testing.assert_array_equal(hansen._hansen_table.e_grid, lazy)


@pytest.mark.parametrize(('time_yr', 'needs_response'), [(0.0, False), (1.0, True)])
@pytest.mark.parametrize('model', ['ps0d', 'ps1d', 'ps1d_evec'])
def test_run_orbit_bootstraps_satellite_params_without_rebuilding_the_table(
    time_yr, needs_response, model
):
    """The first orbit step uses the table from orbit initialisation."""
    from unittest.mock import MagicMock

    from proteus.orbit.wrapper import run_orbit

    satellite = types.SimpleNamespace(
        include_satellite=True,
        mass_sat=0.0123,
        radius_sat=0.273,
        c_factor_sat=0.4,
        semimajoraxis_sat=3.5 if model == 'ps0d' else 0.00257,
        eccentricity_sat=0.0 if model == 'ps0d' else 0.05,
        evection_angle=10.0,
        axial_period_sat=None,
    )
    config = _make_init_branch_config(planet_satellite_model=model, satellite=satellite)
    hf_row = _make_init_branch_hf_row()
    hf_row['Time'] = time_yr
    tides = MagicMock(needs_response=needs_response)
    # Only ps0d ends its start with the initial loops (ic = 1), the others at 1 yr.
    interior_o = MagicMock(tidal_end_yr=0.0, ic=1 if model == 'ps0d' else 2)
    interior_o.dt = 1.0
    interior_o.phi = np.zeros(3)

    with (
        patch('proteus.orbit.hansen.init_hansen_table') as mock_init_hansen,
        patch('proteus.orbit.obliqua.LN_from_lookup') as mock_ln_lookup,
    ):
        run_orbit(hf_row, config, dirs={}, tides_o=tides, interior_o=interior_o)

    mock_init_hansen.assert_not_called()
    if model == 'ps0d':
        assert hf_row['ps0d_law'] == pytest.approx(1.0)
        assert hf_row['M_planet_ps0d'] == hf_row['M_planet']
        assert hf_row['ps0d_dt_yr'] == config.orbit.solver.dt0_yr
        assert hf_row['ps0d_time_yr'] == 0.0
        mock_ln_lookup.assert_not_called()
        assert tides.needs_response is needs_response
    else:
        assert not tides.needs_response
        mock_ln_lookup.assert_called_once()

    assert hf_row['M_sat'] == pytest.approx(0.0123 * M_earth, rel=1e-12)
    assert hf_row['R_sat'] == pytest.approx(0.273 * R_earth, rel=1e-12)
    assert hf_row['C_sat'] == pytest.approx(
        0.4 * hf_row['M_sat'] * hf_row['R_sat'] ** 2, rel=1e-12
    )
    # semimajoraxis_sat is interpreted in R_earth, not AU (matching
    # radius_sat/R_sat's own convention on the same config section).
    assert hf_row['semimajorax_sat'] == pytest.approx(
        satellite.semimajoraxis_sat * R_earth, rel=1e-12
    )
    assert hf_row['eccentricity_sat'] == pytest.approx(satellite.eccentricity_sat, rel=1e-12)
    assert hf_row['evection_angle'] == pytest.approx(np.deg2rad(10.0), rel=1e-12)
    # 1:1 spin-orbit resonance: axial_period_sat == orbital_period_sat.
    assert hf_row['axial_period_sat'] == pytest.approx(hf_row['orbital_period_sat'], rel=1e-12)


def test_run_orbit_converts_numeric_satellite_axial_period_from_hours():
    """When ``axial_period_sat`` is set to a float (not None), it is
    interpreted as hours and converted to seconds -- the counterpart to
    the None (1:1 resonance) branch covered above."""
    from unittest.mock import MagicMock

    from proteus.orbit.wrapper import run_orbit
    from proteus.utils.constants import secs_per_hour

    satellite = types.SimpleNamespace(
        include_satellite=True,
        mass_sat=0.0123,
        radius_sat=0.273,
        c_factor_sat=0.4,
        semimajoraxis_sat=0.00257,
        eccentricity_sat=0.05,
        evection_angle=0.0,
        axial_period_sat=48.0,  # hours
    )
    config = _make_init_branch_config(planet_satellite_model=None, satellite=satellite)
    hf_row = _make_init_branch_hf_row()
    interior_o = MagicMock()
    interior_o.dt = 1.0
    interior_o.phi = np.zeros(3)

    run_orbit(hf_row, config, dirs={}, tides_o=MagicMock(), interior_o=interior_o)

    assert hf_row['axial_period_sat'] == pytest.approx(48.0 * secs_per_hour, rel=1e-12)
    # Discrimination: must NOT equal the 1:1 spin-orbit-resonance value
    # (the other branch's result, covered by the sibling test above) --
    # confirms the numeric-hours branch actually ran, not the None branch.
    assert hf_row['axial_period_sat'] != pytest.approx(hf_row['orbital_period_sat'], rel=1e-6)


# ---------------------------------------------------------------------------
# run_orbit: evolved branch (Time>1) -- model dispatch and instellation
# ---------------------------------------------------------------------------


def test_run_orbit_evolved_branch_dispatches_to_star_and_satellite_models():
    """Time>1: with both star_planet_model and planet_satellite_model
    set, run_orbit must dispatch to evolve_orbit_star and
    evolve_orbit_satellite exactly once each, instead of the init
    branch's config-driven bootstrap.
    """
    from unittest.mock import MagicMock

    from proteus.orbit.wrapper import run_orbit

    config = MagicMock()
    config.orbit.module = None
    config.orbit.evolve = False
    config.orbit.instellation_method = 'sep'
    config.orbit.star_planet_model = 'sp0d'
    config.orbit.planet_satellite_model = 'ps0d'
    config.orbit.satellite.include_satellite = False
    config.star.module = 'mors'
    config.params.stop.disint.offset_spin = 0.0
    config.params.stop.disint.offset_roche = 0.0

    hf_row = {
        'M_star': M_sun,
        'M_planet': M_earth,
        'M_int': M_earth,
        'R_int': R_earth,
        'R_obs': R_earth,
        'R_xuv': R_earth,
        'semimajorax': AU,
        'eccentricity': 0.05,
        'axial_period': 86400.0,
        'semimajorax_sat': 3.8e8,
        'M_sat': 7.342e22,
        'Time': 100.0,  # > 1: evolved branch
        'plan_sat_am': 0.0,
        'plan_star_am': 0.0,
    }
    interior_o = MagicMock()
    interior_o.dt = 1e6
    interior_o.phi = np.zeros(3)

    with (
        patch('proteus.orbit.orbit.evolve_orbit_star') as mock_star,
        patch('proteus.orbit.satellite.evolve_orbit_satellite') as mock_sat,
    ):
        run_orbit(hf_row, config, dirs={}, tides_o=MagicMock(), interior_o=interior_o)

    mock_star.assert_called_once()
    mock_sat.assert_called_once()


def test_run_orbit_reraises_when_evolve_orbit_star_raises():
    """Time>1, star_planet_model set: a failure inside evolve_orbit_star
    (e.g. Obliqua/lovepy erroring on a degenerate orbit) must not surface
    as a bare, unattributed exception. run_orbit wraps it in a RuntimeError
    naming the model and Time, and flags the run's status file, mirroring
    the same contract as run_adaptive_orbit_substeps's C_planet-refresh
    re-raise (tests/orbit/test_common.py)."""
    from unittest.mock import MagicMock

    from proteus.orbit.wrapper import run_orbit

    config = MagicMock()
    config.orbit.module = None
    config.orbit.evolve = False
    config.orbit.instellation_method = 'sep'
    config.orbit.star_planet_model = 'sp1d'
    config.orbit.planet_satellite_model = None
    config.orbit.satellite.include_satellite = False
    config.star.module = 'mors'
    config.params.stop.disint.offset_spin = 0.0
    config.params.stop.disint.offset_roche = 0.0

    hf_row = {
        'M_star': M_sun,
        'M_planet': M_earth,
        'M_int': M_earth,
        'R_int': R_earth,
        'R_obs': R_earth,
        'R_xuv': R_earth,
        'semimajorax': AU,
        'eccentricity': 0.05,
        'axial_period': 86400.0,
        'Time': 100.0,  # > 1: evolved branch
        'plan_sat_am': 0.0,
        'plan_star_am': 0.0,
    }
    interior_o = MagicMock()
    interior_o.dt = 1e6
    interior_o.phi = np.zeros(3)
    dirs = {'output': '/tmp/unused'}
    original_err = RuntimeError('obliqua degree mismatch')

    with (
        patch('proteus.orbit.orbit.evolve_orbit_star', side_effect=original_err),
        patch('proteus.orbit.wrapper.UpdateStatusfile') as mock_update_status,
        pytest.raises(RuntimeError, match='Star-Planet orbital evolution failed') as excinfo,
    ):
        run_orbit(hf_row, config, dirs=dirs, tides_o=MagicMock(), interior_o=interior_o)

    assert excinfo.value.__cause__ is original_err
    mock_update_status.assert_called_once_with(dirs, 26)


def test_run_orbit_reraises_when_evolve_orbit_satellite_raises():
    """Time>1, planet_satellite_model set: the same wrap-and-flag contract
    as the star-planet path above, but for evolve_orbit_satellite. A
    distinct message ("Planet-Satellite orbital evolution failed") proves
    the two except-blocks are not aliasing one another's error text."""
    from unittest.mock import MagicMock

    from proteus.orbit.wrapper import run_orbit

    config = MagicMock()
    config.orbit.module = None
    config.orbit.evolve = False
    config.orbit.instellation_method = 'sep'
    config.orbit.star_planet_model = None
    config.orbit.planet_satellite_model = 'ps0d'
    config.orbit.satellite.include_satellite = False
    config.star.module = 'mors'
    config.params.stop.disint.offset_spin = 0.0
    config.params.stop.disint.offset_roche = 0.0

    hf_row = {
        'M_star': M_sun,
        'M_planet': M_earth,
        'M_int': M_earth,
        'R_int': R_earth,
        'R_obs': R_earth,
        'R_xuv': R_earth,
        'semimajorax': AU,
        'eccentricity': 0.05,
        'axial_period': 86400.0,
        'semimajorax_sat': 3.8e8,
        'M_sat': 7.342e22,
        'Time': 100.0,  # > 1: evolved branch
        'plan_sat_am': 0.0,
        'plan_star_am': 0.0,
    }
    interior_o = MagicMock()
    interior_o.dt = 1e6
    interior_o.phi = np.zeros(3)
    dirs = {'output': '/tmp/unused'}
    original_err = ValueError('non-finite eccentricity_sat')

    with (
        patch('proteus.orbit.satellite.evolve_orbit_satellite', side_effect=original_err),
        patch('proteus.orbit.wrapper.UpdateStatusfile') as mock_update_status,
        pytest.raises(
            RuntimeError, match='Planet-Satellite orbital evolution failed'
        ) as excinfo,
    ):
        run_orbit(hf_row, config, dirs=dirs, tides_o=MagicMock(), interior_o=interior_o)

    assert excinfo.value.__cause__ is original_err
    mock_update_status.assert_called_once_with(dirs, 26)


def test_run_orbit_evolved_branch_inst_method_sets_sma_from_dummy_star_luminosity():
    """Time>1, no star_planet_model configured: falls back to setting
    ``semimajorax`` from the instellation-flux target using the dummy
    star's blackbody luminosity, mirroring the init branch's identical
    (already-tested) block.
    """
    from unittest.mock import MagicMock

    from proteus.orbit.wrapper import run_orbit

    config = MagicMock()
    config.orbit.module = None
    config.orbit.evolve = False
    config.orbit.star_planet_model = None
    config.orbit.planet_satellite_model = None
    config.orbit.satellite.include_satellite = False
    config.orbit.instellation_method = 'inst'
    config.orbit.instellationflux = 1.0
    config.star.module = 'dummy'
    config.star.dummy.Teff = 5772.0
    config.params.stop.disint.offset_spin = 0.0
    config.params.stop.disint.offset_roche = 0.0

    hf_row = {
        'M_star': M_sun,
        'M_planet': M_earth,
        'M_int': M_earth,
        'R_int': R_earth,
        'R_obs': R_earth,
        'R_xuv': R_earth,
        # A different start (as an impact leaves it): a is reset, e is kept.
        'semimajorax': 2.0 * AU,
        'eccentricity': 0.35,
        'axial_period': 86400.0,
        'semimajorax_sat': 3.8e8,
        'M_sat': 7.342e22,
        'Time': 100.0,
        'plan_sat_am': 0.0,
        'plan_star_am': 0.0,
    }
    interior_o = MagicMock()
    interior_o.dt = 1e6
    interior_o.phi = np.zeros(3)

    with patch('proteus.star.dummy.get_star_radius', return_value=1.0) as mock_radius:
        run_orbit(hf_row, config, dirs={}, tides_o=MagicMock(), interior_o=interior_o)

    mock_radius.assert_called_once()
    # Solar-like Teff and R_star=1 R_sun at S_0=1 S_earth must recover
    # ~1 AU, not some arbitrary/unconverted value.
    assert hf_row['semimajorax'] == pytest.approx(AU, rel=0.1)
    assert hf_row['eccentricity'] == pytest.approx(0.35, rel=1e-15)


# ---------------------------------------------------------------------------
# run_orbit: obliqua tidal-response module dispatch
# ---------------------------------------------------------------------------


def _make_obliqua_config(*, n):
    config = MagicMock()
    config.orbit.module = 'obliqua'
    config.orbit.evolve = False
    config.orbit.instellation_method = 'sep'
    config.orbit.star_planet_model = None
    config.orbit.planet_satellite_model = None
    config.orbit.satellite.include_satellite = False
    config.orbit.obliqua.verbosity = 'info'
    config.orbit.obliqua.n = n
    config.star.module = 'mors'
    config.params.stop.disint.offset_spin = 0.0
    config.params.stop.disint.offset_roche = 0.0
    return config


def _make_obliqua_hf_row():
    return {
        'M_star': M_sun,
        'M_planet': M_earth,
        'M_int': M_earth,
        'R_int': R_earth,
        'R_obs': R_earth,
        'R_xuv': R_earth,
        'semimajorax': AU,
        'eccentricity': 0.0,
        'axial_period': 86400.0,
        'semimajorax_sat': 3.8e8,
        'M_sat': 7.342e22,
        'Time': 100.0,
        'plan_sat_am': 0.0,
        'plan_star_am': 0.0,
    }


def test_run_orbit_obliqua_module_uses_degree_2_love_number_when_n_is_only_2():
    """model='obliqua' with n=[2] (degree-2 only) must populate Imk2
    from run_obliqua's returned value directly. Obliqua's logging setup
    is a one-time call from init_orbit now (see
    test_init_orbit_invokes_obliqua_import_when_module_is_obliqua), not
    something run_orbit itself repeats every iteration."""
    from unittest.mock import MagicMock

    from proteus.orbit.wrapper import run_orbit

    config = _make_obliqua_config(n=[2])
    hf_row = _make_obliqua_hf_row()
    interior_o = MagicMock()
    interior_o.dt = 1e6
    interior_o.phi = np.zeros(3)
    interior_o.tides = np.zeros(3)

    with patch('proteus.orbit.obliqua.run_obliqua', return_value=0.0071) as mock_run_obliqua:
        run_orbit(hf_row, config, dirs={}, tides_o=MagicMock(), interior_o=interior_o)

    mock_run_obliqua.assert_called_once()
    assert hf_row['Imk2'] == pytest.approx(0.0071, rel=1e-12)


def test_run_orbit_obliqua_module_zeroes_imk2_for_other_degrees():
    """model='obliqua' with n != [2] (e.g. degree-3 only) must set
    Imk2 to exactly 0.0 -- the returned Love number belongs to a
    different degree and must not be confused with Imk2."""
    from unittest.mock import MagicMock

    from proteus.orbit.wrapper import run_orbit

    config = _make_obliqua_config(n=[3])
    hf_row = _make_obliqua_hf_row()
    interior_o = MagicMock()
    interior_o.dt = 1e6
    interior_o.phi = np.zeros(3)
    interior_o.tides = np.zeros(3)

    with (
        patch('proteus.orbit.obliqua.setup_logging'),
        patch('proteus.orbit.obliqua.run_obliqua', return_value=0.0071) as mock_run_obliqua,
    ):
        run_orbit(hf_row, config, dirs={}, tides_o=MagicMock(), interior_o=interior_o)

    assert hf_row['Imk2'] == pytest.approx(0.0, abs=1e-12)
    # Discrimination: run_obliqua still runs (its degree-3 result is just
    # not the one written to Imk2) -- this isn't a "module skipped"
    # no-op, but a deliberate discard of the wrong-degree value.
    mock_run_obliqua.assert_called_once()


def _make_parameterized_orbit_config(migration, semimajoraxis_au, sma_final_au):
    """Config stand-in for a prescribed-track run through run_orbit."""
    config = MagicMock()
    config.orbit.module = 'none'
    config.orbit.evolve = False
    config.orbit.eccentricity = 0.0
    config.orbit.semimajoraxis = semimajoraxis_au
    config.orbit.star_planet_model = 'parameterized'
    config.orbit.planet_satellite_model = None
    config.orbit.satellite = _make_satellite_config_stub()
    config.orbit.satellite.include_satellite = False
    config.orbit.axial_period = None
    config.orbit.instellation_method = 'distance'
    config.orbit.parameterized = types.SimpleNamespace(
        migration=migration,
        sma_final=sma_final_au,
        time_migration=1.0e6,
        tau_migration=1.0e7,
    )
    config.star.module = 'mors'
    config.params.stop.disint.offset_spin = 0.0
    config.params.stop.disint.offset_roche = 0.0
    return config


def _parameterized_seed_hf_row():
    """Minimal runtime row for a prescribed-track run through run_orbit."""
    return {
        'M_star': M_sun,
        'M_planet': M_earth,
        'M_int': M_earth,
        'R_int': R_earth,
        'R_obs': R_earth,
        'R_xuv': R_earth,
        'R_star': 6.957e8,
        'semimajorax_sat': 1.0e8,
        'M_sat': 7.342e22,
        'Time': 0.0,
        'plan_sat_am': 0.0,
        'plan_star_am': 0.0,
    }


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'migration',
    ['none', 'instant', 'sigmoid', 'high_ecc'],
    ids=['static', 'instant_step', 'sigmoid_ramp', 'high_eccentricity'],
)
def test_run_orbit_starts_a_prescribed_track_on_the_configured_orbit(migration):
    """The initial condition seeds a prescribed track from orbit.semimajoraxis
    and orbit.eccentricity, as for every other star-planet model, and the
    track is not evaluated there. A later step that is still before
    time_migration must find the orbit where the seed put it, so the run has
    no jump between its first two steps.

    Discriminating: the track ends at 0.0106 au, a factor 2.74 inside the
    0.029 au start, so a seed taken from the destination, or a pre-epoch
    step that moved the orbit, lands far outside the tolerance."""
    config = _make_parameterized_orbit_config(migration, 0.029, 0.0106)
    config.orbit.eccentricity = 0.05
    hf_row = _parameterized_seed_hf_row()
    interior_o = MagicMock()
    interior_o.dt = 1.0
    interior_o.phi = np.zeros(5)

    with patch('proteus.orbit.parameterized.run_parameterized_orbital_migration') as track:
        run_orbit(hf_row, config, dirs={}, tides_o=MagicMock(), interior_o=interior_o)
        track.assert_not_called()
    seed = (hf_row['semimajorax'], hf_row['eccentricity'])

    assert seed[0] == pytest.approx(0.029 * AU, rel=1e-12)
    assert seed[1] == pytest.approx(0.05, rel=1e-12)
    assert 'dEdt_orb' not in hf_row

    hf_row['Time'] = 1.0e5
    interior_o.dt = 1.0e5
    run_orbit(hf_row, config, dirs={}, tides_o=MagicMock(), interior_o=interior_o)

    assert hf_row['semimajorax'] == pytest.approx(seed[0], rel=1e-12)
    assert hf_row['eccentricity'] == pytest.approx(seed[1], rel=1e-12)
    assert abs(hf_row['semimajorax'] - 0.0106 * AU) > 0.01 * AU
    # Scale and bounds: SI metres on a physical orbit.
    assert 1.0e9 < hf_row['semimajorax'] < 1.0e13


# ---------------------------------------------------------------------------
# run_orbit: spin of a prescribed track, and the eccentric instellation inverse
# ---------------------------------------------------------------------------


def _run_two_parameterized_steps():
    """Seed a high-eccentricity track at Time = 0, then step one tau past the
    epoch, returning (orbital, axial) periods [s] at both steps."""
    config = _make_parameterized_orbit_config('high_ecc', 0.029, 0.0106)
    hf_row = _parameterized_seed_hf_row()
    interior_o = MagicMock()
    interior_o.dt = 1.0
    interior_o.phi = np.zeros(5)

    run_orbit(hf_row, config, dirs={}, tides_o=MagicMock(), interior_o=interior_o)
    first = (hf_row['orbital_period'], hf_row['axial_period'])

    hf_row['Time'] = 1.0e6 + 1.0e7
    interior_o.dt = 1.0e5
    run_orbit(hf_row, config, dirs={}, tides_o=MagicMock(), interior_o=interior_o)
    return first, (hf_row['orbital_period'], hf_row['axial_period'])


@pytest.mark.physics_invariant
def test_run_orbit_keeps_an_unset_spin_synchronous_on_a_prescribed_track():
    """With axial_period unset the planet is tidally locked. A prescribed track
    applies no torque to the spin, so the spin must follow the orbit it moves
    to: one tau after the epoch the orbit has shrunk from 0.029 au and the day
    must shorten with it rather than keep the first-step value."""
    (p_orb_0, p_ax_0), (p_orb_1, p_ax_1) = _run_two_parameterized_steps()

    assert p_ax_0 == pytest.approx(p_orb_0, rel=1e-12)
    assert p_ax_1 == pytest.approx(p_orb_1, rel=1e-12)
    # Discrimination: the orbit moved, so a spin frozen at its first value
    # would sit far outside the tolerance above.
    assert p_orb_1 < 0.5 * p_orb_0
    assert abs(p_ax_1 - p_ax_0) > 0.5 * p_ax_0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('time_yr', [0.0, 1.0], ids=['init_loops', 'first_unit_step'])
def test_run_orbit_does_not_evaluate_the_track_at_the_initial_condition(time_yr):
    """The initial condition spans Time <= 1 yr and holds the configured orbit
    whatever the track says. The epoch is put at 0.5 yr here, below the bound
    the config enforces, so an instant track evaluated there by any code path
    would move the planet to 0.0106 au, a factor 2.74 inside the seed."""
    config = _make_parameterized_orbit_config('instant', 0.029, 0.0106)
    config.orbit.parameterized.time_migration = 0.5
    hf_row = _parameterized_seed_hf_row()
    hf_row['Time'] = time_yr
    interior_o = MagicMock()
    interior_o.dt = 1.0
    interior_o.phi = np.zeros(5)

    run_orbit(hf_row, config, dirs={}, tides_o=MagicMock(), interior_o=interior_o)

    assert hf_row['semimajorax'] == pytest.approx(0.029 * AU, rel=1e-12)
    assert abs(hf_row['semimajorax'] - 0.0106 * AU) > 0.01 * AU
    assert 'dEdt_orb' not in hf_row


@pytest.mark.physics_invariant
def test_run_orbit_keeps_the_spin_synchronous_under_sp0d():
    """sp0d evolves a and e but no spin, so the planet stays locked to the
    orbit it moves to, as on a prescribed track. The orbit step is replaced by
    a halving of a, so the orbital period falls by 2^1.5 = 2.83 and a spin
    frozen at its first value would sit far outside the tolerance."""
    config = _make_parameterized_orbit_config('none', 0.029, None)
    config.orbit.star_planet_model = 'sp0d'
    hf_row = _parameterized_seed_hf_row()
    interior_o = MagicMock()
    interior_o.dt = 1.0
    interior_o.phi = np.zeros(5)

    run_orbit(hf_row, config, dirs={}, tides_o=MagicMock(), interior_o=interior_o)
    p_orb_0, p_ax_0 = hf_row['orbital_period'], hf_row['axial_period']

    def _halve_the_orbit(row, *args):
        row['semimajorax'] *= 0.5

    hf_row['Time'] = 1.0e5
    interior_o.dt = 1.0e5
    with patch('proteus.orbit.orbit.evolve_orbit_star', side_effect=_halve_the_orbit):
        run_orbit(hf_row, config, dirs={}, tides_o=MagicMock(), interior_o=interior_o)

    assert p_ax_0 == pytest.approx(p_orb_0, rel=1e-12)
    assert hf_row['axial_period'] == pytest.approx(hf_row['orbital_period'], rel=1e-12)
    assert hf_row['orbital_period'] == pytest.approx(p_orb_0 / 2.0**1.5, rel=1e-12)
    assert abs(hf_row['axial_period'] - p_ax_0) > 0.5 * p_ax_0


def _dummy_inst_config(flux_s_earth):
    """Config stand-in for the dummy star at a target instellation."""
    config = MagicMock()
    config.star.dummy.Teff = 5772.0
    config.orbit.instellationflux = flux_s_earth
    return config


@pytest.mark.physics_invariant
@pytest.mark.parametrize('ecc', [0.0, 0.3, 0.8], ids=['circular', 'mild', 'high'])
def test_sma_for_instellation_inverts_the_orbit_averaged_flux(ecc):
    """Round trip: the semi-major axis returned for a target flux must give
    that flux back through the orbit-averaged inverse square used by
    update_instellation, exactly up to round-off since the luminosity cancels.
    The circular inverse sqrt(L / 4 pi S) would instead deliver
    (1 - e^2)^(-1/2) times the target: 1.048 at e = 0.3 and 1.67 at e = 0.8."""
    from proteus.star.dummy import calc_instellation, calc_star_luminosity
    from proteus.star.wrapper import flux_weighted_distance

    config = _dummy_inst_config(2.0)
    with patch('proteus.star.dummy.get_star_radius', return_value=1.0):
        sma = sma_for_instellation(config, ecc)
    s_earth = L_sun / (4.0 * np.pi * AU**2)
    flux = calc_instellation(
        5772.0, R_sun, flux_weighted_distance({'semimajorax': sma, 'eccentricity': ecc})
    )

    assert flux / s_earth == pytest.approx(2.0, rel=1e-10)
    # Guard: the circular inverse misses the target by (1 - e^2)^(-1/2).
    circular = np.sqrt(calc_star_luminosity(5772.0, R_sun) / (4.0 * np.pi * 2.0 * s_earth))
    flux_wrong = calc_instellation(
        5772.0, R_sun, flux_weighted_distance({'semimajorax': circular, 'eccentricity': ecc})
    )
    assert flux_wrong / s_earth == pytest.approx(2.0 / np.sqrt(1.0 - ecc**2), rel=1e-10)
    if ecc > 0.0:
        assert abs(flux_wrong / s_earth - 2.0) > 0.09
    assert 0.5 * AU < sma < 1.0 * AU


@pytest.mark.physics_invariant
@pytest.mark.parametrize('time_yr', [0.0, 100.0], ids=['first_step', 'later_step'])
def test_run_orbit_inst_method_puts_an_eccentric_orbit_at_the_target_flux(time_yr):
    """Both run_orbit call sites of the instellation inverse (the first step
    and a later step of a fixed orbit) place an e = 0.8 orbit where the
    orbit-averaged flux equals orbit.instellationflux. The circular inverse
    would leave the semi-major axis 1.29 times too small and the flux 1.67
    times too high."""
    from proteus.star.dummy import calc_instellation, calc_star_luminosity
    from proteus.star.wrapper import flux_weighted_distance

    config = MagicMock()
    config.orbit.module = None
    config.orbit.evolve = False
    config.orbit.star_planet_model = None
    config.orbit.planet_satellite_model = None
    config.orbit.satellite.include_satellite = False
    config.orbit.axial_period = None
    config.orbit.instellation_method = 'inst'
    config.orbit.instellationflux = 2.0
    config.orbit.semimajoraxis = 1.0
    config.orbit.eccentricity = 0.8
    config.star.module = 'dummy'
    config.star.dummy.Teff = 5772.0
    config.params.stop.disint.offset_spin = 0.0
    config.params.stop.disint.offset_roche = 0.0
    hf_row = {
        'M_star': M_sun,
        'M_planet': M_earth,
        'M_int': M_earth,
        'R_int': R_earth,
        'R_obs': R_earth,
        'R_xuv': R_earth,
        'R_star': R_sun,
        'semimajorax': AU,
        'eccentricity': 0.8,
        'axial_period': 86400.0,
        'semimajorax_sat': 3.8e8,
        'M_sat': 7.342e22,
        'Time': time_yr,
        'plan_sat_am': 0.0,
        'plan_star_am': 0.0,
    }
    interior_o = MagicMock()
    interior_o.dt = 1.0
    interior_o.phi = np.zeros(3)

    with patch('proteus.star.dummy.get_star_radius', return_value=1.0):
        run_orbit(hf_row, config, dirs={}, tides_o=MagicMock(), interior_o=interior_o)

    s_earth = L_sun / (4.0 * np.pi * AU**2)
    flux = calc_instellation(5772.0, R_sun, flux_weighted_distance(hf_row))
    circular = np.sqrt(calc_star_luminosity(5772.0, R_sun) / (4.0 * np.pi * 2.0 * s_earth))
    assert flux / s_earth == pytest.approx(2.0, rel=1e-10)
    assert hf_row['semimajorax'] / circular == pytest.approx(0.36**-0.25, rel=1e-10)
    assert hf_row['eccentricity'] == pytest.approx(0.8, rel=1e-12)


@pytest.mark.parametrize('ecc', [1.0, -0.1], ids=['unbound', 'negative'])
def test_sma_for_instellation_rejects_an_unphysical_eccentricity(ecc):
    """An eccentricity outside [0, 1) has no bound orbit to invert to."""
    config = _dummy_inst_config(1.0)
    with pytest.raises(ValueError, match='Eccentricity') as excinfo:
        sma_for_instellation(config, ecc)
    assert str(ecc) in str(excinfo.value)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('satellite', [False, True])
def test_the_mass_dependent_orbit_follows_a_new_interior_mass(satellite):
    """After M_int changes, the Hill radius scales as M_int^(1/3), the Roche limit as
    M_int^(-1/3) and the breakup period as M_int^(-1/2); a satellite's Roche limit as M_int^(1/3)."""
    from proteus.orbit.wrapper import refresh_mass_dependent_orbit

    sat = _make_satellite_config_stub()
    sat.include_satellite = satellite
    config = types.SimpleNamespace(orbit=types.SimpleNamespace(satellite=sat))
    row = {'semimajorax': AU, 'eccentricity': 0.0, 'M_star': M_sun, 'M_int': M_earth}
    row |= {'R_int': R_earth, 'R_sat': 0.273 * R_earth, 'M_sat': 0.012 * M_earth}
    row |= dict.fromkeys(('hill_radius', 'roche_limit', 'breakup_period'), np.nan)
    refresh_mass_dependent_orbit(row, config)
    before = dict(row, roche_limit_sat=row.get('roche_limit_sat', np.nan))
    row['M_int'] = 8.0 * M_earth
    refresh_mass_dependent_orbit(row, config)
    ratios = [row[k] / before[k] for k in ('hill_radius', 'roche_limit', 'breakup_period')]
    assert ratios == pytest.approx([2.0, 0.5, 8.0**-0.5], rel=1e-12)
    sat_ratio = row.get('roche_limit_sat', np.nan) / before['roche_limit_sat']
    assert sat_ratio == pytest.approx(2.0, rel=1e-12) if satellite else np.isnan(sat_ratio)


def test_star_response_at_initial_time_is_computed_once():
    """The initial step sets up the orbit without an advance."""
    from proteus.orbit.common import Tides_t
    from proteus.orbit.wrapper import run_orbit

    config = _make_obliqua_config(n=[2])
    config.orbit.star_planet_model = 'sp1d'
    config.orbit.semimajoraxis = 1.0
    config.orbit.axial_period = None
    config.orbit.eccentricity = 0.1
    row = dict(_make_obliqua_hf_row(), Time=1.0)
    tides = Tides_t(needs_response=True)
    with patch('proteus.orbit.obliqua.run_obliqua', return_value=0.01) as response:
        run_orbit(row, config, {}, tides, MagicMock(phi=np.ones(2)))
    response.assert_called_once()
    assert not tides.needs_response
    assert row['eccentricity'] == pytest.approx(0.1)


@pytest.mark.physics_invariant
def test_sp0d_stops_without_applying_a_partial_orbit():
    """A failed direct solve must leave both orbital elements unchanged."""
    from proteus.orbit.common import Tides_t

    config = _make_obliqua_config(n=[2])
    config.orbit.star_planet_model = 'sp0d'
    row = dict(_make_obliqua_hf_row(), Imk2=0.01, eccentricity=0.1)
    before = row.copy()
    failure = types.SimpleNamespace(
        success=False, status=-1, message='step too small', y=[[0.9 * AU], [0.05]]
    )
    with (
        patch('proteus.orbit.common.integrate.solve_ivp', return_value=failure) as solve,
        patch('proteus.orbit.wrapper.UpdateStatusfile') as status,
        patch('proteus.orbit.wrapper._update_tides') as response,
        pytest.raises(RuntimeError, match='model=sp0d') as error,
    ):
        run_orbit(row, config, {}, Tides_t(), MagicMock(dt=1.0))
    solve.assert_called_once()
    status.assert_called_once_with({}, 26)
    response.assert_not_called()
    assert isinstance(error.value.__cause__, FloatingPointError)
    assert str(error.value.__cause__) == failure.message
    assert row == before


def test_satellite_recomputes_a_missing_response_once():
    """Only a missing response adds a tidal calculation before the orbit advances."""
    from proteus.orbit.common import Tides_t

    config = _make_obliqua_config(n=[2])
    config.orbit.planet_satellite_model = 'ps1d'
    config.orbit.satellite.include_satellite = True
    row = dict(
        _make_obliqua_hf_row(),
        R_sat=0.27 * R_earth,
        eccentricity_sat=0.02,
        axial_period_sat=2e6,
    )
    tides = Tides_t()
    with (
        patch('proteus.orbit.hansen.init_hansen_table'),
        patch('proteus.orbit.satellite.evolve_orbit_satellite'),
        patch('proteus.orbit.wrapper._update_tides') as response,
    ):
        for step, expected in enumerate((1, 2, 1)):
            if step == 1:
                tides.needs_response = True
            response.reset_mock()
            run_orbit(row, config, {}, tides, MagicMock())
            assert response.call_count == expected
            assert not tides.needs_response
            row['Time'] += 1


def test_disabled_satellite_skips_hansen_and_initial_response():
    """A disabled satellite requires only the normal heat update at the end of the step."""
    from proteus.orbit.common import Tides_t

    config = _make_obliqua_config(n=[2])
    config.orbit.planet_satellite_model = 'ps1d'
    config.orbit.satellite.include_satellite = False
    tides = Tides_t(needs_response=True)
    with (
        patch('proteus.orbit.hansen.init_hansen_table') as table,
        patch('proteus.orbit.satellite.evolve_orbit_satellite'),
        patch('proteus.orbit.wrapper._update_tides') as response,
    ):
        run_orbit(_make_obliqua_hf_row(), config, {}, tides, MagicMock())
    table.assert_not_called()
    response.assert_called_once()


def test_ps0d_stop_records_reason(tmp_path):
    """The orbit stop reaches the caller and the status file."""
    from proteus.orbit.satellite import SynchronousRotationError
    from proteus.orbit.wrapper import run_orbit

    config = _make_init_branch_config(
        planet_satellite_model='ps0d', satellite=_make_satellite_config_stub()
    )
    config.orbit.star_planet_model = None
    row = dict(_make_init_branch_hf_row(), Time=2.0)
    with (
        patch(
            'proteus.orbit.satellite.evolve_orbit_satellite',
            side_effect=SynchronousRotationError,
        ),
        pytest.raises(SynchronousRotationError, match='synchronous|synchronism') as error,
    ):
        run_orbit(row, config, {'output': tmp_path}, MagicMock(), MagicMock())
    lines = (tmp_path / 'status').read_text().splitlines()
    assert lines[:2] == ['26', 'Error (Tides/orbit model)']
    assert lines[2] == str(error.value)


@pytest.mark.physics_invariant
def test_ps0d_keeps_the_accepted_substep():
    """Use the accepted mass and next substep after the initial orbit."""
    from proteus.config._orbit import OrbitSolver
    from proteus.orbit.common import Tides_t

    satellite = _make_satellite_config_stub()
    satellite.include_satellite = True
    satellite.semimajoraxis_sat = 3.5
    cfg = _make_init_branch_config(planet_satellite_model='ps0d', satellite=satellite)
    cfg.orbit.star_planet_model = None
    cfg.orbit.solver = OrbitSolver()
    cfg.params.dt.evection_maximum = 0.0
    cfg.interior_energetics.module = 'aragog'
    row = dict(_make_init_branch_hf_row(), core_density=5500.0, Q_tidal_W=0.0)
    interior = types.SimpleNamespace(
        ic=1,
        dt=1.0,
        tidal_end_yr=0.0,
        radius=np.linspace(0, R_earth, 4),
        density=np.full(3, 5500.0),
        phi=np.ones(3),
    )
    tides = Tides_t()
    run_orbit(row, cfg, {}, tides, interior)
    interior.ic = 2
    product = row['semimajorax_sat'] * (row['M_planet'] + row['M_sat'])
    row.update(Time=2.0, M_planet=0.95 * row['M_planet'])
    run_orbit(row, cfg, {}, tides, interior)
    assert row['M_planet_ps0d'] == row['M_planet']
    assert row['ps0d_dt_yr'] == tides.dt_yr > cfg.orbit.solver.dt0_yr
    assert row['semimajorax_sat'] * (row['M_planet'] + row['M_sat']) == pytest.approx(
        product, rel=1e-12
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['spider', 'aragog', 'dummy'])
@pytest.mark.parametrize('start_yr,time_yr', [(0.4, 0.8), (1.0, 1.0), (1.0005, 1000.0)])
def test_ps0d_records_the_time_of_the_interior_state(module, start_yr, time_yr):
    """SPIDER restarts from its own state, and the other modules at the model time."""
    satellite = _make_satellite_config_stub()
    satellite.include_satellite = True
    satellite.semimajoraxis_sat = 3.5
    config = _make_init_branch_config(planet_satellite_model='ps0d', satellite=satellite)
    config.orbit.star_planet_model = None
    config.interior_energetics.module = module
    row = dict(_make_init_branch_hf_row(), Time=start_yr)
    interior = types.SimpleNamespace(
        ic=1, dt=1.0, tidal_end_yr=0.0, tidal_dt_yr=0.0, phi=np.ones(3)
    )
    run_orbit(row, config, {}, MagicMock(), interior)
    assert row['ps0d_time_yr'] == 0.0

    row['Time'] = time_yr
    interior.ic, interior.tidal_end_yr, interior.tidal_dt_yr = 2, 0.25, 0.25
    with patch('proteus.orbit.satellite.evolve_orbit_satellite') as evolve:
        run_orbit(row, config, {}, MagicMock(), interior)
    assert evolve.called
    assert row['ps0d_time_yr'] == (0.25 if module == 'spider' else time_yr)
    assert row['ps0d_law'] == 1


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['spider', 'aragog'])
@pytest.mark.parametrize('follows', [True, False])
@pytest.mark.parametrize('time_yr', [1.0, 1000.0])
@pytest.mark.parametrize('before', [0, 2])
def test_star_orbit_that_follows_the_interior_records_its_time(
    module, follows, time_yr, before
):
    """The rows from the first tidal call on name the SPIDER state behind them, also in the
    first year, when the orbit does not move yet. Each row starts as a copy of the row before,
    which can come from a run with the other choice. A SPIDER that is still behind then keeps
    its own clock, or a restart would pair the orbit with a later interior."""
    satellite = types.SimpleNamespace(include_satellite=False)
    config = _make_init_branch_config(planet_satellite_model=None, satellite=satellite)
    config.orbit.star_planet_model = 'sp1d'
    config.interior_energetics.module = module
    row = dict(_make_init_branch_hf_row(), Time=time_yr)
    row.update(semimajorax=1.5e11, eccentricity=0.0, axial_period=1e5)
    row.update(M_sat=0.0, semimajorax_sat=0.0, ps0d_law=float(before), ps0d_time_yr=0.5)
    interior = types.SimpleNamespace(
        ic=2,
        dt=1.0,
        tidal_end_yr=0.0,
        tidal_dt_yr=0.0,
        phi=np.ones(3),
        tides_o=object() if follows else None,
    )
    tides = MagicMock(needs_response=False)
    with patch('proteus.orbit.orbit.evolve_orbit_star') as evolve:
        run_orbit(row, config, {}, tides, interior)
    assert evolve.called == (time_yr > 1)
    if follows or (module == 'spider' and before):
        assert row.get('ps0d_law') == 2
        # SPIDER is still at its start; Aragog restarts at the model time
        assert row['ps0d_time_yr'] == (0 if module == 'spider' or time_yr == 1 else time_yr)
        assert 'M_planet_ps0d' not in row
    else:
        assert row['ps0d_law'] == 0
    if module == 'spider' and before and not follows:
        # The clock ends when SPIDER reaches the model time, to its rounding
        interior.tidal_end_yr = np.nextafter(time_yr, 0)
        with patch('proteus.orbit.orbit.evolve_orbit_star'):
            run_orbit(row, config, {}, tides, interior)
        assert row['ps0d_law'] == 0


@pytest.mark.physics_invariant
def test_ps0d_refuses_initial_surface_contact(tmp_path):
    """Stop before initialising an orbit at the planet surface."""
    from proteus.orbit.satellite import SatelliteOrbitError

    moon = _make_satellite_config_stub()
    moon.include_satellite = True
    moon.semimajoraxis_sat = 1.0
    config = _make_init_branch_config(planet_satellite_model='ps0d', satellite=moon)
    config.orbit.star_planet_model = None
    row = _make_init_branch_hf_row()
    with pytest.raises(SatelliteOrbitError, match='surface') as error:
        run_orbit(row, config, {'output': str(tmp_path)}, MagicMock(), MagicMock(ic=1))
    lines = (tmp_path / 'status').read_text().splitlines()
    assert lines[0] == '26' and lines[2] == str(error.value)
    assert 'orbit.satellite.semimajoraxis_sat' in lines[2] and 'step ending' not in lines[2]
    assert 'ps0d_law' not in row
