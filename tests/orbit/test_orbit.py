"""Unit tests for the star-planet tidal orbit evolution module
(``proteus.orbit.orbit``).

``sp0d``'s ODE right-hand sides (the Driscoll & Barnes 2015 ``de/dt``
and ``da/dt``) are private closures nested inside ``sp0d`` -- kept
that way deliberately (each orbital model has its own, differently
shaped right-hand side, so hoisting them to module scope would
require per-model name prefixes purely to satisfy testing, at the
cost of the module's readability). They are therefore tested here
as a black box, through the public ``sp0d(hf_row, dt)`` entry point:
calling ``sp0d`` with a very small ``dt`` and finite-differencing the
resulting change in ``semimajorax``/``eccentricity`` recovers the
instantaneous right-hand side to high precision (``solve_ivp``'s
default adaptive RK45 tracks the true derivative closely over a
sub-second time span; empirically, relative error is ~1e-4 at
``dt_yr=1e-6``), which is tight enough to reproduce the same
exponent- and sign-discrimination guards a direct closure call would
give.

Also exercises the public ``sp0d`` integrator over realistic step
sizes, and ``evolve_orbit_star``'s dispatch by
``config.orbit.star_planet_model``.

Anti-happy-path coverage (sp0d):

- The eccentricity derivative is linear in ``e`` and vanishes at
  ``e=0`` so the zero-eccentricity orbit is a fixed point.
- The semi-major axis derivative satisfies the kinematic relation
  ``da_dt = 2 a e * de_dt`` and is identically zero on circular
  orbits.
- Discriminating numeric values pin the exponents (``a**6.5``,
  ``Rpl**5``) so that a bugged ``a**5`` or ``Rpl**4`` is caught.
- Adversarial ``hf_row`` inputs (zero ``Imk2``, near-unity ``e``)
  are exercised to confirm ``sp0d`` does not crash or return
  non-finite results.
- ``evolve_orbit_star`` dispatch is exercised both for the
  recognized ``'sp0d'`` model and for an unrecognized model (no-op,
  the current source has no ``else`` branch).
- The ``'parameterized'`` branch returns before the shared substep
  controller, so both the prescribed track it writes and the validity
  warning it raises on an orbit inside the star are exercised here.

``sp1d`` (planet spin + orbit, Hansen-coefficient-based) is tested the
same way, black-box through the public ``sp1d(hf_row, tides_o, dt)``
entry point, since its ODE closures are also private and per-model.
Unlike ``sp0d``, ``sp1d`` DOES track planetary spin as a state
variable, and its ``domega_dt``/``da_dt``/``de_dt`` are constructed so
that total angular momentum (``C_planet*Omega_p + L_orbital``) is
actually conserved -- verified here as a genuine physics invariant,
not assumed.

Anti-happy-path coverage (sp1d):

- Zero dissipation (all Love numbers 0) is an exact fixed point of
  ``(Omega_p, a, e)``.
- Total angular momentum is conserved to solver tolerance across a
  real, non-trivial evolution step.
- Adversarial near-unity eccentricity does not produce NaN/inf, and
  eccentricity is clamped at 0 rather than going negative.
- ``evolve_orbit_star`` dispatch to the ``'sp1d'`` branch is exercised
  through the public entry point, including its ``get_C_planet`` call.

Design note, not a bug: ``orbitals`` (the actual ODE right-hand side)
computes ``K_p0``/``K_p2`` from
``abs(Love_number.imag) * smooth_sign(forcing_frequency)`` rather than
using the Love number's raw signed imaginary part. This is necessary,
not incidental: the Love number is frozen for the whole
``solve_ivp`` call, but the actual forcing frequency (a function of
the solver's current trial ``Omega_p``/``a``/``e``) varies
continuously across the integration and can cross zero -- re-deriving
the dissipation sign from the CURRENT forcing frequency at every
evaluation is what keeps the response physically consistent (always
opposing relative motion) rather than risking an unphysical
sign/pumping artifact if the forcing frequency's sign flips mid-step.
``dE_dt`` (used only for a one-off debug-log power estimate at the
initial state, not for the dynamics) instead uses the raw signed
value directly (``-Love_number.imag``); that shortcut is reasonable
for a single-point snapshot at a known state, but would not be
correct if reused across a varying trajectory the way ``orbitals`` is.
A Love number carrying an unexpected raw sign therefore evolves the
orbit exactly the same way (by design), but can log a debug-only
tidal power estimate with the wrong sign.

See also:
- docs/How-to/test_infrastructure.md
- docs/How-to/test_building.md
- docs/How-to/test_categorization.md
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
import pytest

import proteus.orbit.hansen as hansen_mod
from proteus.config._orbit import OrbitSolver
from proteus.orbit.common import OBLIQUA_PROFILES, Tides_t
from proteus.orbit.orbit import (
    _state_is_valid_star,
    evolve_orbit_star,
    sp0d,
    sp1d,
)
from proteus.orbit.response import ResponseTable
from proteus.utils.constants import AU, M_sun, const_G, secs_per_year

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# Minimal config stand-in exposing only config.orbit.solver, for tests that
# call sp0d/sp1d directly (not through evolve_orbit_star's dispatch).
_SOLVER_CONFIG = cast(
    Any, SimpleNamespace(orbit=SimpleNamespace(solver=OrbitSolver(), module=None))
)

# Finite-difference step for probing sp0d's instantaneous ODE right-hand
# side. Must be small enough that even a ~32x-faster-evolving case (e.g.
# the Rpl**5 scaling test, Rpl doubled) still has negligible bias from the
# rate itself changing across the step: empirically, the naive
# ratio-of-differences estimate for that 32x case is only accurate to
# ~3% at dt_yr=1e-6, but ~1e-5 relative at dt_yr=1e-9. Still far above
# float cancellation noise at the SI-unit magnitudes used here.
_FD_DT_YR = 1e-9


def _sp0d_instantaneous_rates(sma, ecc, Imk2, Mst, Rpl, Mpl, dt_yr=_FD_DT_YR):
    """Probe sp0d's private ODE right-hand side via finite difference:
    run one very short integration and divide the resulting change by
    the elapsed time. Returns ``(da_dt, de_dt)`` in SI units (m/s,
    1/s).
    """
    hf_row = {
        'semimajorax': sma,
        'eccentricity': ecc,
        'Imk2': Imk2,
        'M_star': Mst,
        'R_int': Rpl,
        'M_int': Mpl,
    }
    sp0d(hf_row, dt=dt_yr, config=_SOLVER_CONFIG)
    dt_s = dt_yr * secs_per_year
    da_dt = (hf_row['semimajorax'] - sma) / dt_s
    de_dt = (hf_row['eccentricity'] - ecc) / dt_s
    return da_dt, de_dt


# Reusable "unit" system: Mst = Rpl = Mpl = Imk2 = 1 (SI units), so
# algebra is easy to verify by hand. G is always the real physical
# const_G (sp0d has no way to receive a substitute), so every
# "expected" value below uses const_G explicitly rather than 1.0.
_UNIT_SYS = dict(Imk2=1.0, Mst=1.0, Rpl=1.0, Mpl=1.0)


# ---------------------------------------------------------------------------
# sp0d's de/dt: eccentricity derivative (probed via finite difference)
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_sp0d_de_dt_vanishes_at_zero_eccentricity():
    """A circular orbit (e=0) is a fixed point of the tidal evolution.
    Holds for any semi-major axis: e=0 zeros the prefactor regardless
    of a, so we exercise two values of a to confirm the fixed point is
    a property of the eccentricity factor, not an accidental zero at
    one a value."""
    _, de1 = _sp0d_instantaneous_rates(sma=1.0, ecc=0.0, **_UNIT_SYS)
    assert de1 == pytest.approx(0.0, abs=1e-20)
    # Limit-input invariant: a must drop out of the e=0 result; a
    # regression that introduced a stray a-dependent additive term
    # would only show at a != 1.
    _, de5 = _sp0d_instantaneous_rates(sma=5.0, ecc=0.0, **_UNIT_SYS)
    assert de5 == pytest.approx(0.0, abs=1e-20)


@pytest.mark.physics_invariant
def test_sp0d_de_dt_is_linear_in_eccentricity():
    """sp0d's de/dt scales linearly in ``e`` per Driscoll and Barnes
    (2015) Eq. 16."""
    _, base = _sp0d_instantaneous_rates(sma=1.0, ecc=0.01, **_UNIT_SYS)
    _, scaled = _sp0d_instantaneous_rates(sma=1.0, ecc=0.05, **_UNIT_SYS)
    # 5x e -> 5x de/dt within finite-difference precision.
    assert scaled == pytest.approx(5.0 * base, rel=1e-3)
    # Linearity guard: a quadratic-in-e regression would give a ratio
    # of 25, not 5. The absolute gap discriminates.
    assert abs(scaled / base - 25.0) > 10.0


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_sp0d_de_dt_matches_driscoll_barnes_2015_eq16(validation_plot):
    """Pin sp0d's de/dt against Driscoll and Barnes (2015)
    Astrobiology 15, 739, DOI 10.1089/ast.2015.1325, Eq. 16.
    (arXiv:1509.07452.)

    The paper writes the formula as

        de/dt = (21/2) Im(k2) M_*^(3/2) G^(1/2) R_p^5 / M_p * e / a^(13/2)

    with the paper convention Im(k2) < 0 for tidal dissipation (the
    paper's Eq. 4 makes -Im(k2) the positive dissipation efficiency).
    This test supplies ``Imk2 = +1`` directly to ``sp0d``, so Eq. 16
    gives a positive rate. No tidal module supplies the test input.

    Discriminating evaluation point: Imk2 = Mst = Rpl = Mpl = 1 (SI
    units), a = 2, e = 0.5, with the real ``const_G`` (sp0d always
    uses the physical constant, not a caller-supplied value):

        de/dt = (21/2) * const_G**0.5 * 0.5 / 2**6.5

    See ``docs/Validation/orbit/orbit.md`` for the validation registry
    entry.
    """
    a_case, e_case = 2.0, 0.5

    def eq16(a, power=6.5):
        return (21.0 / 2.0) * const_G**0.5 * e_case / a**power

    _, val = _sp0d_instantaneous_rates(sma=a_case, ecc=e_case, **_UNIT_SYS)
    expected = eq16(a_case)
    assert val == pytest.approx(expected, rel=1e-3)
    # Exponent-error guard: an off-by-one in the semi-major-axis
    # exponent puts the result far outside the finite-difference noise
    # floor. Check a**5 (way too big) AND a**7 (too small), the two
    # closest neighbouring exponents.
    wrong_a5 = eq16(a_case, 5)
    wrong_a7 = eq16(a_case, 7)
    assert abs(val - wrong_a5) / expected > 1.0
    assert abs(val - wrong_a7) / expected > 0.1
    # For the test input Imk2 = +1, Eq. 16 gives a positive rate.
    assert val > 0.0

    def figure():
        import matplotlib.pyplot as plt

        sma = np.linspace(1.0, 4.0, 13)
        code = [_sp0d_instantaneous_rates(sma=a, ecc=e_case, **_UNIT_SYS)[1] for a in sma]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(sma, code, label='sp0d, finite difference')
        ax.plot(sma[::3], eq16(sma[::3]), 's', mfc='none', ms=9, label='Eq. 16, $a^{-13/2}$')
        ax.plot(sma, eq16(sma, 5), '--', label='$a^{-5}$')
        ax.plot(sma, eq16(sma, 7), ':', label='$a^{-7}$')
        ax.plot([a_case], [val], 'o', zorder=3, label='Asserted value at $a$ = 2')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('$a$ [m], unit system of the test')
        ax.set_ylabel('$de/dt$ [s$^{-1}$]')
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'orbit_sp0d_de_dt')


@pytest.mark.physics_invariant
def test_sp0d_de_dt_scales_as_radius_to_the_fifth_power():
    """Doubling ``Rpl`` should multiply sp0d's de/dt by 32, not 16 or
    64."""
    _, small = _sp0d_instantaneous_rates(
        sma=1.0, ecc=0.1, Rpl=1.0, **{k: v for k, v in _UNIT_SYS.items() if k != 'Rpl'}
    )
    _, big = _sp0d_instantaneous_rates(
        sma=1.0, ecc=0.1, Rpl=2.0, **{k: v for k, v in _UNIT_SYS.items() if k != 'Rpl'}
    )
    ratio = big / small
    assert ratio == pytest.approx(32.0, rel=1e-3)
    # Exponent guards: 2**5 = 32; reject the neighbours 2**4 = 16 and
    # 2**6 = 64. The base 2 choice makes adjacent-exponent regressions
    # land at well-separated values.
    assert abs(ratio - 16.0) > 10.0
    assert abs(ratio - 64.0) > 20.0


@pytest.mark.physics_invariant
def test_sp0d_de_dt_inverse_planet_mass_dependence():
    """sp0d's de/dt is inversely proportional to planet mass
    ``Mpl``."""
    _, val_light = _sp0d_instantaneous_rates(
        sma=1.0, ecc=0.1, Mpl=1.0, **{k: v for k, v in _UNIT_SYS.items() if k != 'Mpl'}
    )
    _, val_heavy = _sp0d_instantaneous_rates(
        sma=1.0, ecc=0.1, Mpl=3.0, **{k: v for k, v in _UNIT_SYS.items() if k != 'Mpl'}
    )
    ratio = val_light / val_heavy
    assert ratio == pytest.approx(3.0, rel=1e-3)
    # With Imk2 = +1, eccentricity grows more slowly for the heavier planet.
    assert val_heavy < val_light


# ---------------------------------------------------------------------------
# sp0d's da/dt: semi-major axis derivative (probed via finite difference)
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_sp0d_da_dt_is_zero_for_circular_orbit():
    """At ``e=0``, ``da_dt = 2 a e de_dt = 0`` regardless of ``a`` or
    params.

    A bug that dropped the ``e`` factor (``da_dt = 2 a de_dt``) would
    return a nonzero value here.
    """
    da10, _ = _sp0d_instantaneous_rates(sma=10.0, ecc=0.0, **_UNIT_SYS)
    assert da10 == pytest.approx(0.0, abs=1e-20)
    # Limit-input invariant: the fixed point is independent of a. A
    # regression that recovered an a-dependent constant term at e=0
    # would only show at a different a value.
    da_half, _ = _sp0d_instantaneous_rates(sma=0.5, ecc=0.0, **_UNIT_SYS)
    assert da_half == pytest.approx(0.0, abs=1e-20)


@pytest.mark.physics_invariant
def test_sp0d_da_dt_obeys_kinematic_identity():
    """``da_dt = 2 a e * de_dt`` must hold (mathematical identity;
    finite-difference precision, not exact machine precision, since
    both sides are independently probed from the same short
    integration)."""
    a, e = 1.5, 0.3
    da, de = _sp0d_instantaneous_rates(sma=a, ecc=e, **_UNIT_SYS)
    rhs = 2.0 * a * e * de
    assert da == pytest.approx(rhs, rel=1e-2)
    # Identity guard at a different (a, e): the relation must hold
    # everywhere, not at one accidentally-coincidental point.
    a2, e2 = 3.0, 0.7
    da2, de2 = _sp0d_instantaneous_rates(sma=a2, ecc=e2, **_UNIT_SYS)
    rhs2 = 2.0 * a2 * e2 * de2
    assert da2 == pytest.approx(rhs2, rel=1e-2)


@pytest.mark.physics_invariant
def test_sp0d_da_dt_quadratic_in_eccentricity():
    """Together with the de/dt linearity, sp0d's da/dt is quadratic in
    ``e``."""
    da_base, _ = _sp0d_instantaneous_rates(sma=1.0, ecc=0.01, **_UNIT_SYS)
    da_scaled, _ = _sp0d_instantaneous_rates(sma=1.0, ecc=0.04, **_UNIT_SYS)
    # (0.04 / 0.01)**2 = 16
    assert da_scaled == pytest.approx(16.0 * da_base, rel=1e-2)
    # Exponent guard: linear-in-e (ratio 4) and cubic (ratio 64) are
    # both rejected by the absolute gap from 16.
    assert abs(da_scaled / da_base - 4.0) > 5.0
    assert abs(da_scaled / da_base - 64.0) > 20.0


# ---------------------------------------------------------------------------
# sp0d: public integrator that mutates hf_row in place
# ---------------------------------------------------------------------------


def _make_hf_row(
    *,
    sma_m: float = 1.5e11,
    ecc: float = 0.1,
    Imk2: float = 1e-3,
    M_star: float = 1.989e30,
    R_int: float = 6.371e6,
    M_int: float = 5.972e24,
) -> dict:
    return {
        'semimajorax': sma_m,
        'eccentricity': ecc,
        'Imk2': Imk2,
        'M_star': M_star,
        'R_int': R_int,
        'M_int': M_int,
        # Read by the orbital energy rate of the prescribed track.
        'M_planet': M_int,
        # Only read by evolve_orbit_star's adaptive-substep controller
        # (for log messages), not by sp0d/sp1d directly.
        'Time': 0.0,
        # get_C_planet's fallback for a missing hf_row entry reads
        # config.interior_struct.core_density; set directly here so
        # these tests don't need a full config.interior_struct stand-in.
        'core_density': 5500.0,
    }


@pytest.mark.physics_invariant
def test_sp0d_negative_imk2_reduces_eccentricity_and_semimajor_axis():
    """A negative Imk2 damps eccentricity and shrinks the orbit of a close-in planet."""
    a0, e0 = 0.02 * AU, 0.1
    hf_row = _make_hf_row(sma_m=a0, ecc=e0, Imk2=-1e-3, M_star=0.1 * M_sun)

    sp0d(hf_row, dt=1e3, config=_SOLVER_CONFIG)

    assert 0 < hf_row['eccentricity'] < e0
    assert 0 < hf_row['semimajorax'] < a0


@pytest.mark.physics_invariant
def test_sp0d_zero_imk2_preserves_sma_and_eccentricity():
    """With ``Imk2 = 0`` the right-hand sides vanish identically; the
    integrator must leave ``sma`` and ``ecc`` unchanged regardless of
    the step length.
    """
    hf_row = _make_hf_row(sma_m=2.0 * 1.5e11, ecc=0.4, Imk2=0.0)
    sp0d(hf_row, dt=1e5, config=_SOLVER_CONFIG)
    assert hf_row['semimajorax'] == pytest.approx(2.0 * 1.5e11)
    assert hf_row['eccentricity'] == pytest.approx(0.4)


@pytest.mark.physics_invariant
def test_sp0d_zero_eccentricity_is_a_fixed_point():
    """``e = 0`` is a fixed point of the system; with positive
    ``Imk2`` the integrator must keep the orbit circular and ``sma``
    unchanged.
    """
    hf_row = _make_hf_row(sma_m=1.5e11, ecc=0.0, Imk2=1e-2)
    sp0d(hf_row, dt=1e3, config=_SOLVER_CONFIG)
    assert hf_row['eccentricity'] == pytest.approx(0.0, abs=1e-30)
    assert hf_row['semimajorax'] == pytest.approx(1.5e11)


@pytest.mark.physics_invariant
def test_sp0d_returns_finite_for_high_eccentricity():
    """Adversarial near-unity eccentricity: the integrator must not
    emit NaN or inf for an aggressive but physically valid input.
    """
    hf_row = _make_hf_row(ecc=0.95, Imk2=1e-6)
    sp0d(hf_row, dt=1.0, config=_SOLVER_CONFIG)
    assert np.isfinite(hf_row['semimajorax'])
    assert np.isfinite(hf_row['eccentricity'])


def test_sp0d_mutates_hf_row_in_place():
    """``sp0d`` mutates ``hf_row`` and returns ``None``; it must not
    silently return a new dict.
    """
    hf_row = _make_hf_row(sma_m=0.7 * 1.5e11)
    assert sp0d(hf_row, dt=1.0, config=_SOLVER_CONFIG) is None
    assert hf_row['semimajorax'] == pytest.approx(0.7 * 1.5e11)


# ---------------------------------------------------------------------------
# _state_is_valid_star
# ---------------------------------------------------------------------------


def test_state_is_valid_star_accepts_a_physically_sane_state():
    """A normal, finite state well clear of every rejection boundary
    must be accepted -- the baseline every rejection test below is
    contrasted against."""
    hf_row = {
        'semimajorax': 1.496e11,
        'eccentricity': 0.05,
        'R_star': 6.96e8,
        'axial_period': 86400.0,
    }
    assert _state_is_valid_star(hf_row) is True
    # Discrimination: a state failing only one of the three checks
    # (eccentricity here) must be rejected -- confirms this isn't a
    # function that always returns True regardless of input.
    assert _state_is_valid_star({**hf_row, 'eccentricity': 1.5}) is False


def test_state_is_valid_star_rejects_semimajorax_inside_stellar_surface():
    """``a <= 1.05 R_star`` (spiralled into the star) must reject,
    including the non-finite-``a`` edge case that trips the same
    branch via the ``np.nan`` default."""
    hf_row = {'semimajorax': 1.0e8, 'eccentricity': 0.05, 'R_star': 6.96e8}
    assert _state_is_valid_star(hf_row) is False
    # Edge case: semimajorax entirely absent defaults to np.nan, which
    # must also reject (not raise or silently pass).
    hf_row_missing = {'eccentricity': 0.05, 'R_star': 6.96e8}
    assert _state_is_valid_star(hf_row_missing) is False


def test_state_is_valid_star_rejects_unphysical_eccentricity():
    """Eccentricity outside ``[0, 0.999)`` must reject -- both a
    negative value and one at/above the near-parabolic ceiling."""
    base = {'semimajorax': 1.496e11, 'R_star': 6.96e8}
    assert _state_is_valid_star({**base, 'eccentricity': -0.01}) is False
    assert _state_is_valid_star({**base, 'eccentricity': 0.999}) is False
    assert _state_is_valid_star({**base, 'eccentricity': float('nan')}) is False


def test_state_is_valid_star_rejects_nonfinite_axial_period_when_present():
    """``axial_period`` (only tracked by sp1d, absent for sp0d) must
    reject when present but non-finite; absent entirely is fine (sp0d
    has no spin state to check)."""
    base = {'semimajorax': 1.496e11, 'eccentricity': 0.05, 'R_star': 6.96e8}
    assert _state_is_valid_star({**base, 'axial_period': float('inf')}) is False
    # Absent axial_period (sp0d) must NOT be treated as invalid.
    assert _state_is_valid_star(base) is True


# ---------------------------------------------------------------------------
# evolve_orbit_star: dispatch by config.orbit.star_planet_model
# ---------------------------------------------------------------------------


def _make_star_planet_config(model) -> Any:
    return cast(
        Any,
        SimpleNamespace(
            orbit=SimpleNamespace(
                star_planet_model=model, module='lovepy', solver=OrbitSolver()
            )
        ),
    )


def test_evolve_orbit_star_sp0d_model_evolves_hf_row():
    """``config.orbit.star_planet_model == 'sp0d'`` dispatches to
    ``sp0d``, which must actually change ``hf_row`` (nonzero Imk2, so
    the orbit is not a fixed point).

    ``tides_o`` is unused on this branch (only ``sp1d`` reads it), so
    a bare object stands in for it without needing a real ``Tides_t``.
    """
    hf_row = _make_hf_row(ecc=0.2, Imk2=1e-2)
    sma_before = hf_row['semimajorax']
    config = _make_star_planet_config('sp0d')
    interior_o = SimpleNamespace(dt=1e7)

    evolve_orbit_star(hf_row, config, dirs={}, tides_o=object(), interior_o=interior_o)

    # Discrimination: the orbit actually evolved (not a silent no-op).
    # An absolute (not relative-tolerance) gap avoids a false negative
    # from a real-but-tiny change at a short step: pytest.approx's
    # default rel window can otherwise swallow a genuine, if small,
    # displacement.
    assert abs(hf_row['semimajorax'] - sma_before) > 1e-3


def test_evolve_orbit_star_unrecognized_model_raises_immediately(monkeypatch):
    """An unrecognized (or ``None``) ``star_planet_model`` is rejected
    up-front by the dispatch, before the shared adaptive-substep
    controller ever starts. Also records status code 26 (via
    ``UpdateStatusfile``) before raising, so a crashed run is recorded
    as such rather than left unexplained.
    """
    from proteus.orbit import orbit as orbit_mod

    hf_row = _make_hf_row(ecc=0.2, Imk2=1e-2)
    hf_row_before = dict(hf_row)
    config = _make_star_planet_config(None)
    interior_o = SimpleNamespace(dt=1e4)
    dirs = {'output': '/tmp/unused'}

    mock_update_status = MagicMock()
    monkeypatch.setattr(orbit_mod, 'UpdateStatusfile', mock_update_status)

    with pytest.raises(ValueError, match='None'):
        evolve_orbit_star(hf_row, config, dirs=dirs, tides_o=object(), interior_o=interior_o)

    # No side effect: the raise happens before any substep runs.
    assert hf_row == hf_row_before
    mock_update_status.assert_called_once_with(dirs, 26)


def test_evolve_orbit_star_skips_domega_p_when_axial_period_hits_zero(monkeypatch):
    """``rel_change_fn``'s ``dOmega_p`` gradient check must be skipped
    (not raise a ZeroDivisionError) when the planet's spin period comes
    back exactly zero -- a degenerate but ``np.isfinite`` value that
    ``_state_is_valid_star`` does not itself reject (unlike
    ``semimajorax``, spin period has no explicit positivity/range
    check, only a finiteness one).

    ``sp1d`` is replaced with a controlled stand-in here because no
    real tidal model actually drives spin to exactly zero -- this
    isolates the shared controller's own gradient-check robustness
    from whether real physics would ever produce this input.
    """
    from proteus.orbit import orbit as orbit_mod

    def fake_sp1d(hf_row, tides_o, dt_yr, config, *_):
        hf_row['axial_period'] = 0.0

    monkeypatch.setattr(orbit_mod, 'sp1d', fake_sp1d)

    hf_row = _make_sp1d_hf_row()
    interior_o = SimpleNamespace(
        dt=0.5, radius=np.array([0.0, 3.0e6, 6.371e6]), density=np.array([5500.0, 5000.0])
    )
    config = _make_star_planet_config('sp1d')
    config.interior_energetics = SimpleNamespace(module='aragog')
    config.orbit.solver.dt0_yr = 0.5  # completes in exactly one substep
    tides_o = Tides_t()

    orbit_mod.evolve_orbit_star(hf_row, config, dirs={}, tides_o=tides_o, interior_o=interior_o)

    assert hf_row['axial_period'] == 0.0
    # Discrimination: the substep was actually ACCEPTED, not stuck
    # retrying/rejecting forever -- a broken guard that raised
    # ZeroDivisionError inside rel_change_fn would be caught by the
    # substep's own try/except and masquerade as an ordinary rejection.
    assert tides_o.dt_yr is not None


# ---------------------------------------------------------------------------
# sp1d: planet spin + orbit (Hansen-coefficient-based), black-box tested
# through the public sp1d(hf_row, tides_o, dt) entry point.
# ---------------------------------------------------------------------------

# sp1d calls proteus.orbit.common.get_all_m_hansen, which lazily builds a
# module-level cache (_hansen_table) via a full FFT sweep over a ~100-point
# eccentricity grid on first use -- on the order of a minute of wall time
# (the same trap fixed in tests/orbit/test_common.py). Every sp1d test
# force-builds a tiny, fast table instead, and monkeypatch restores the
# prior (possibly None) module state afterward so this can never leak into
# other tests sharing the same pytest process.
_FAST_E_GRID = np.array([0.0, 0.1, 0.3, 0.5, 0.7, 0.9])
_FAST_KMIN, _FAST_KMAX = -6, 6

_SP1D_MST = 1.989e30  # 1 M_sun
_SP1D_MPL = 5.972e24  # 1 M_earth
_SP1D_RST = 6.957e8  # 1 R_sun
_SP1D_RPL = 6.371e6  # 1 R_earth
_SP1D_CPL = 0.33 * _SP1D_MPL * _SP1D_RPL**2  # Earth-like moment-of-inertia factor


@pytest.fixture
def _fast_hansen_table(monkeypatch):
    """Force-build a small, fast Hansen table for the duration of one
    test, restoring whatever module-level table (if any) existed
    before, so this cannot bleed into other tests.
    """
    monkeypatch.setattr(hansen_mod, '_hansen_table', None)
    hansen_mod.init_hansen_table(
        e_grid=_FAST_E_GRID, kmin=_FAST_KMIN, kmax=_FAST_KMAX, n_deg=2, force=True
    )


def _make_planet_star_tides(lnk_value: complex) -> Tides_t:
    """Build a ``Tides_t`` with a ``('planet', 'star')`` mode table
    covering ``m in {0, 2}`` over the fast Hansen table's k-range, all
    modes carrying the same Love number (sp1d only reads the m=0 and
    m=2, degree-2 rows).
    """
    nmk = [(2, 0, k) for k in range(_FAST_KMIN, _FAST_KMAX + 1)] + [
        (2, 2, k) for k in range(_FAST_KMIN, _FAST_KMAX + 1)
    ]
    tides_o = Tides_t()
    entry = tides_o.add(primary='planet', perturber='star')
    entry.nmk = np.array(nmk, dtype=int)
    entry.LNk = np.full(len(nmk), lnk_value, dtype=complex)
    return tides_o


def _make_sp1d_hf_row(*, axial_period=86400.0, sma=0.02 * 1.496e11, ecc=0.3):
    return {
        'axial_period': axial_period,
        'semimajorax': sma,
        'eccentricity': ecc,
        'M_int': _SP1D_MPL,
        'M_star': _SP1D_MST,
        'R_int': _SP1D_RPL,
        'R_star': _SP1D_RST,
        'C_int': _SP1D_CPL,
        # Only read by evolve_orbit_star's adaptive-substep controller
        # (for log messages), not by sp1d directly.
        'Time': 0.0,
        # get_C_planet's fallback for a missing hf_row entry
        'core_density': 5500.0,
    }


def _sp1d_spin_and_orbital_am(hf_row: dict) -> tuple[float, float]:
    """Angular momentum components under sp1d's own bookkeeping:
    ``(planet spin AM, orbital AM)`` -- planet spin is
    ``C_planet * Omega_p``, orbital AM is the two-body reduced-mass
    form.
    """
    a, e, axial_period = hf_row['semimajorax'], hf_row['eccentricity'], hf_row['axial_period']
    omega_p = 2 * np.pi / axial_period
    mu = _SP1D_MST * _SP1D_MPL / (_SP1D_MST + _SP1D_MPL)
    l_orb = mu * np.sqrt(const_G * (_SP1D_MST + _SP1D_MPL) * a * (1 - e**2))
    return hf_row['C_int'] * omega_p, l_orb


def _sp1d_total_am(hf_row: dict) -> float:
    """Total angular momentum: sum of the two components above."""
    spin, orb = _sp1d_spin_and_orbital_am(hf_row)
    return spin + orb


@pytest.mark.physics_invariant
def test_sp1d_zero_dissipation_is_an_exact_fixed_point(_fast_hansen_table):
    """With every Love number exactly 0 (no tidal response), spin,
    semimajor axis, and eccentricity must all be left exactly
    unchanged: every term in ``orbitals`` is proportional to
    ``K_p0``/``K_p2``, both zero.
    """
    hf_row = _make_sp1d_hf_row()
    axial_before, sma_before, ecc_before = (
        hf_row['axial_period'],
        hf_row['semimajorax'],
        hf_row['eccentricity'],
    )
    tides_o = _make_planet_star_tides(0.0 + 0.0j)

    sp1d(hf_row, tides_o, dt=1e5, config=_SOLVER_CONFIG)

    assert hf_row['axial_period'] == pytest.approx(axial_before, rel=1e-12)
    assert hf_row['semimajorax'] == pytest.approx(sma_before, rel=1e-12)
    assert hf_row['eccentricity'] == pytest.approx(ecc_before, rel=1e-12)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_sp1d_conserves_total_angular_momentum(_fast_hansen_table, validation_plot):
    """Physical law (not specific to Driscoll & Barnes or any single
    paper): for an isolated two-body system with only internal tidal
    torques, total angular momentum (planet spin + orbital) is
    conserved. sp1d's ``domega_dt``/``da_dt``/``de_dt`` are
    constructed to respect this -- checked here across a real,
    non-trivial step (eccentricity drops from 0.3 to well below 0.1,
    semimajor axis shrinks by several percent), not a near-zero
    finite-difference probe.

    Tolerance rel=1e-6 matches ``solve_ivp``'s configured ``rtol``.
    """
    hf_row = _make_sp1d_hf_row(ecc=0.3)
    am_before = _sp1d_total_am(hf_row)
    parts_before = _sp1d_spin_and_orbital_am(hf_row)
    tides_o = _make_planet_star_tides(-0.01 - 0.02j)

    sp1d(hf_row, tides_o, dt=1e5, config=_SOLVER_CONFIG)

    # Discrimination: the step must have actually done something
    # substantial, or a bug that silently no-oped would trivially
    # "conserve" AM too.
    assert hf_row['eccentricity'] < 0.2
    am_after = _sp1d_total_am(hf_row)
    assert am_after == pytest.approx(am_before, rel=1e-6)

    def figure():
        import matplotlib.pyplot as plt

        parts_after = _sp1d_spin_and_orbital_am(hf_row)
        x = np.arange(3)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(
            x - 0.2,
            [parts_before[0], parts_before[1], am_before],
            width=0.4,
            label='Before the step',
        )
        ax.bar(
            x + 0.2, [parts_after[0], parts_after[1], am_after], width=0.4, label='After 1e5 yr'
        )
        ax.set_xticks(x, ['Spin', 'Orbit', 'Total'])
        ax.set_yscale('log')
        ax.set_ylim(1e33, 1e42)
        ax.set_ylabel('$L$ [kg m$^2$ s$^{-1}$]')
        ax.legend(loc='upper left')
        fig.tight_layout()
        return fig

    validation_plot(figure, 'orbit_sp1d_total_angular_momentum')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_sp1d_spin_am_gain_matches_orbital_am_loss(_fast_hansen_table, validation_plot):
    """A more targeted phrasing of the same conservation law above,
    needed because the planet's spin AM is ~1e-6 of the total system
    AM at these masses (Earth-like planet, Sun-like star): a bug
    confined entirely to ``domega_dt`` changes the spin term by a
    large relative amount while barely moving the SUM (total AM),
    since the sum is completely dominated by the orbital term.
    Comparing the two individually-sized deltas directly
    (``Delta(spin AM) == -Delta(orbital AM)``) is sensitive to
    exactly this class of bug, which the raw total-AM check above is
    not (verified by injecting a 17% error into ``domega_dt``'s
    coupling coefficient: the total-AM check above still passed, but
    this delta comparison failed by the same ~17%).

    Tolerance rel=5e-2: looser than the raw total-AM check because
    differencing two close orbital-AM values before comparing to the
    much smaller spin delta amplifies relative solver-tolerance and
    Hansen-table interpolation-grid noise; still tight enough to
    reject a double-digit-percent coupling error with a wide margin.
    """
    hf_row = _make_sp1d_hf_row(ecc=0.3)
    spin_before, orb_before = _sp1d_spin_and_orbital_am(hf_row)
    tides_o = _make_planet_star_tides(-0.01 - 0.02j)

    sp1d(hf_row, tides_o, dt=1e5, config=_SOLVER_CONFIG)

    spin_after, orb_after = _sp1d_spin_and_orbital_am(hf_row)
    d_spin = spin_after - spin_before
    d_orb = orb_after - orb_before
    # Discrimination: both deltas must be substantial, not near-zero
    # (a near-zero step would make the ratio numerically meaningless).
    assert abs(d_spin) > 1e30
    assert abs(d_orb) > 1e30
    rtol = 5e-2
    assert d_spin == pytest.approx(-d_orb, rel=rtol)
    # Sign guard: spin gains AM (planet spins up) exactly as the
    # orbit loses it during circularization.
    assert d_spin > 0.0
    assert d_orb < 0.0

    def figure():
        import matplotlib.pyplot as plt

        # The orbital loss is not drawn: it is 1.7e-7 of the orbital AM, so the
        # solver tolerance moves it by about 0.4 %, above the stale-check limit.
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.axhspan(
            d_spin / (1.0 + rtol),
            d_spin / (1.0 - rtol),
            alpha=0.15,
            label='window for the orbital loss',
        )
        ax.bar(['Spin gain'], [d_spin], width=0.4)
        ax.set_ylim(0.0, 1.4 * d_spin)
        ax.set_ylabel('$\\Delta L$ [kg m$^2$ s$^{-1}$]')
        ax.legend(loc='upper center')
        fig.tight_layout()
        return fig

    validation_plot(figure, 'orbit_sp1d_spin_orbit_exchange')


@pytest.mark.physics_invariant
def test_sp1d_dissipation_circularizes_regardless_of_input_love_number_sign(
    _fast_hansen_table,
):
    """``orbitals`` derives the dissipation direction from the sign of
    the CURRENT forcing frequency alone (``smooth_sign``), using only
    the magnitude of the Love number's imaginary part
    (``abs(LNk.imag)``) -- necessary because the Love number is fixed
    for the whole integration while the forcing frequency varies as
    the solver explores trial states (see module docstring). Pins
    that a positive- and a negative-imaginary-part Love number of the
    same magnitude produce IDENTICAL evolution: the raw sign carried
    by the input is not part of the dynamics' contract, unlike
    ``dE_dt``'s debug-only power estimate.
    """
    hf_row_neg = _make_sp1d_hf_row(ecc=0.3)
    hf_row_pos = _make_sp1d_hf_row(ecc=0.3)
    tides_neg = _make_planet_star_tides(-0.01 - 0.02j)
    tides_pos = _make_planet_star_tides(-0.01 + 0.02j)

    sp1d(hf_row_neg, tides_neg, dt=1e5, config=_SOLVER_CONFIG)
    sp1d(hf_row_pos, tides_pos, dt=1e5, config=_SOLVER_CONFIG)

    assert hf_row_neg['eccentricity'] == pytest.approx(hf_row_pos['eccentricity'], rel=1e-10)
    assert hf_row_neg['semimajorax'] == pytest.approx(hf_row_pos['semimajorax'], rel=1e-10)
    # Discrimination: this is circularization, not a coincidental
    # no-op -- eccentricity actually dropped from the 0.3 IC.
    assert hf_row_neg['eccentricity'] < 0.3


@pytest.mark.physics_invariant
def test_sp1d_eccentricity_clamped_at_zero_not_negative(_fast_hansen_table):
    """Aggressive dissipation at high initial eccentricity can drive
    the raw ODE solution for ``e`` slightly negative within a step;
    the source clamps this to exactly 0.0 rather than reporting an
    unphysical negative eccentricity, and the output must stay
    finite.
    """
    hf_row = _make_sp1d_hf_row(ecc=0.9)
    tides_o = _make_planet_star_tides(-0.01 - 0.02j)

    sp1d(hf_row, tides_o, dt=1e4, config=_SOLVER_CONFIG)

    assert np.isfinite(hf_row['eccentricity'])
    assert np.isfinite(hf_row['semimajorax'])
    assert hf_row['eccentricity'] >= 0.0


def test_sp1d_sma_dot_matches_bookkeeping_identity(_fast_hansen_table):
    """``hf_row['sma_dot_planet']`` must equal the actual change in
    ``semimajorax`` over the step divided by the elapsed time in
    seconds -- pins the bookkeeping identity so a regression that
    used the wrong ``sol.y`` row/index would be caught even though
    ``semimajorax`` itself might still look plausible.
    """
    hf_row = _make_sp1d_hf_row(ecc=0.3)
    sma_before = hf_row['semimajorax']
    tides_o = _make_planet_star_tides(-0.01 - 0.02j)
    dt_yr = 1e5

    sp1d(hf_row, tides_o, dt=dt_yr, config=_SOLVER_CONFIG)

    expected_sma_dot = (hf_row['semimajorax'] - sma_before) / (dt_yr * secs_per_year)
    assert hf_row['sma_dot_planet'] == pytest.approx(expected_sma_dot, rel=1e-9)


def _uniform_sphere_interior_for_c_planet(nlev_b: int = 20):
    """Minimal Interior_t-like stand-in for ``get_C_planet``: a
    uniform-density sphere so its own moment of inertia has a known
    closed form, mirroring the fixture in tests/orbit/test_common.py.
    """
    radius = np.linspace(0.0, _SP1D_RPL, nlev_b)
    density = np.full(nlev_b - 1, 5500.0)
    interior_o = SimpleNamespace(radius=radius, density=density)
    return interior_o


def test_evolve_orbit_star_sp1d_model_calls_get_c_planet_and_evolves_hf_row(
    _fast_hansen_table,
):
    """``config.orbit.star_planet_model == 'sp1d'`` dispatches through
    ``get_C_planet`` (populating ``hf_row['C_int']`` from the
    interior profile) and then ``sp1d``, via the public
    ``evolve_orbit_star`` entry point.
    """
    hf_row = _make_sp1d_hf_row(ecc=0.3)
    del hf_row['C_int']  # get_C_planet must populate this itself
    hf_row['M_int'] = _SP1D_MPL
    hf_row['R_int'] = _SP1D_RPL
    tides_o = _make_planet_star_tides(-0.01 - 0.02j)
    interior_o = _uniform_sphere_interior_for_c_planet()
    interior_o.dt = 1e5
    config = cast(
        Any,
        SimpleNamespace(
            orbit=SimpleNamespace(
                star_planet_model='sp1d', module='lovepy', solver=OrbitSolver()
            ),
            interior_energetics=SimpleNamespace(module='aragog'),
        ),
    )

    evolve_orbit_star(hf_row, config, dirs={}, tides_o=tides_o, interior_o=interior_o)

    assert 'C_int' in hf_row
    assert hf_row['C_int'] > 0.0
    # Discrimination: the orbit actually evolved under sp1d, not a
    # silent no-op.
    assert hf_row['eccentricity'] < 0.3


# ---------------------------------------------------------------------------
# evolve_orbit_star: prescribed migration track
# ---------------------------------------------------------------------------


def _make_parameterized_config(
    migration, sma_init_au, sma_final_au, ecc=0.0, time_migration=1.0e5, tau_migration=1.0e4
) -> Any:
    """Config stand-in carrying only what the prescribed-track branch of
    the dispatch reads."""
    return cast(
        Any,
        SimpleNamespace(
            orbit=SimpleNamespace(
                star_planet_model='parameterized',
                semimajoraxis=sma_init_au,
                eccentricity=ecc,
                solver=OrbitSolver(),
                parameterized=SimpleNamespace(
                    migration=migration,
                    sma_final=sma_final_au,
                    time_migration=time_migration,
                    tau_migration=tau_migration,
                ),
            )
        ),
    )


@pytest.mark.physics_invariant
def test_evolve_orbit_star_parameterized_writes_the_prescribed_track(monkeypatch):
    """A prescribed high-eccentricity track is written straight into
    hf_row, and the shared adaptive-substep controller is never entered
    because the orbit is a closed-form function of time rather than an
    ODE.

    Probed at the half-decay time ``t_mig + (tau / 2) ln 2``, where the
    decay factor is exactly 1/2 and the orbit sits at
    ``a = a_f / (1 - e_mig^2 / 2) = 0.8 / 0.7 au`` with
    ``e = sqrt(0.3)``. Pinning those two values is what makes the
    dispatch test discriminating: a factor of two lost from the exponent
    lands at 1.38951 au instead, while the semi-latus rectum is
    conserved either way and so cannot tell the two apart.
    """
    from proteus.orbit import orbit as orbit_mod

    mock_substeps = MagicMock()
    monkeypatch.setattr(orbit_mod, 'run_adaptive_orbit_substeps', mock_substeps)

    hf_row = _make_hf_row(ecc=0.0)
    hf_row['Time'] = 1.0e5 + 0.5 * 1.0e4 * np.log(2.0)
    hf_row['R_star'] = 6.957e8
    config = _make_parameterized_config('high_ecc', 2.0, 0.8)

    evolve_orbit_star(
        hf_row, config, dirs={}, tides_o=object(), interior_o=SimpleNamespace(dt=1e7)
    )

    assert mock_substeps.call_count == 0
    sma = hf_row['semimajorax']
    ecc = hf_row['eccentricity']
    assert sma == pytest.approx(0.8 / 0.7 * AU, rel=1e-10)
    assert ecc == pytest.approx(np.sqrt(0.3), rel=1e-10)
    # Exponent guard: without the factor of two the orbit would sit at
    # 1.38951 au, which the tolerance above cannot absorb.
    wrong_no_two = 0.8 / (1.0 - 0.6 * np.exp(-0.5 * np.log(2.0))) * AU
    assert abs(sma - wrong_no_two) > 0.1 * AU
    # Conservation of orbital angular momentum survives the unit change.
    assert sma * (1.0 - ecc**2) == pytest.approx(0.8 * AU, rel=1e-10)
    assert 0.0 < ecc < 1.0
    # The energy rate is written alongside the orbit and is negative while
    # the orbit shrinks.
    assert hf_row['dEdt_orb'] < 0.0


def _run_parameterized_track(
    monkeypatch, migration, sma_init_au, sma_final_au, r_star, time_yr=1.0e6
):
    """Drive the prescribed-track branch with the status-file write stubbed
    out, and return the hf_row it produced."""
    from proteus.orbit import orbit as orbit_mod

    monkeypatch.setattr(orbit_mod, 'UpdateStatusfile', MagicMock())

    hf_row = _make_hf_row(ecc=0.0)
    hf_row['Time'] = time_yr
    hf_row['R_star'] = r_star
    config = _make_parameterized_config(migration, sma_init_au, sma_final_au)

    evolve_orbit_star(
        hf_row,
        config,
        dirs={'output': '/tmp/unused'},
        tides_o=object(),
        interior_o=SimpleNamespace(dt=1e7),
    )
    return hf_row


def test_evolve_orbit_star_parameterized_brackets_the_spiral_in_threshold(monkeypatch):
    """Edge case: a prescribed track is not screened by the substep
    controller, so there is no step to reject and shrink. An orbit inside
    1.05 stellar radii stops the run rather than being carried into the
    flux and escape modules. The two probes sit either side of that
    multiple rather than orders of magnitude away, so a regression that
    moved the threshold would change the outcome of one of them. This is
    an error-contract test rather than a physical invariant.
    """
    r_star = 1.0e9
    inside_au = 1.04 * r_star / AU
    outside_au = 1.06 * r_star / AU

    with pytest.raises(ValueError, match='unphysical') as excinfo:
        _run_parameterized_track(monkeypatch, 'instant', 2.0, inside_au, r_star)

    # The reported state, not just the phrase: a guard reading the wrong
    # key or dropping the eccentricity would not print these values.
    assert '%.6e' % (1.04 * r_star) in str(excinfo.value)
    assert 'e = 0.000000' in str(excinfo.value)

    hf_outside = _run_parameterized_track(monkeypatch, 'instant', 2.0, outside_au, r_star)
    assert hf_outside['semimajorax'] == pytest.approx(1.06 * r_star, rel=1e-12)


def test_evolve_orbit_star_parameterized_brackets_the_periapsis_threshold(monkeypatch):
    """An eccentric orbit approaches its star at ``a (1 - e)``, so a track
    can hold a comfortable semi-major axis while grazing the star once per
    orbit. Both probes keep ``a`` at 2 au, which is four thousand stellar
    radii, and keep the excited eccentricity below the 0.999 bound, so the
    semi-major-axis and eccentricity halves of the guard cannot fire and
    only the periapsis test decides.

    ``high_ecc`` excites ``e`` to ``sqrt(1 - a_f / a_0)`` at the epoch, so
    the periapsis there is ``a_0 (1 - sqrt(1 - a_f / a_0))``. With
    ``a_0 = 2`` au that is 0.00400 au for ``a_f = 0.008`` au and 0.00601 au
    for ``a_f = 0.012`` au, bracketing ``1.05 R_star = 0.004883`` au.
    """
    r_star = 6.957e8
    epoch = 1.0e5

    # Periapsis 0.00400 au, inside 1.05 R_star; e = 0.99800, below 0.999.
    with pytest.raises(ValueError, match='unphysical') as excinfo:
        _run_parameterized_track(monkeypatch, 'high_ecc', 2.0, 8.0e-3, r_star, time_yr=epoch)

    assert 'periapsis' in str(excinfo.value)
    # The excited eccentricity is sqrt(1 - 0.008 / 2) = 0.997998, derived
    # here rather than pinned as a literal.
    assert 'e = %.6f' % np.sqrt(1.0 - 4.0e-3) in str(excinfo.value)
    # A semi-major-axis-only guard would have passed this orbit: a is 2 au,
    # which is four thousand stellar radii.
    assert '%.6e' % (2.0 * AU) in str(excinfo.value)

    # Periapsis 0.00601 au, outside it; e = 0.99700, also below 0.999.
    hf_row = _run_parameterized_track(
        monkeypatch, 'high_ecc', 2.0, 1.2e-2, r_star, time_yr=epoch
    )
    assert hf_row['semimajorax'] == pytest.approx(2.0 * AU, rel=1e-10)
    assert hf_row['eccentricity'] == pytest.approx(np.sqrt(1.0 - 6.0e-3), rel=1e-10)
    assert hf_row['semimajorax'] * (1.0 - hf_row['eccentricity']) > 1.05 * r_star


def test_evolve_orbit_star_parameterized_rejects_a_near_radial_orbit(monkeypatch):
    """The validity guard has a second half, rejecting an eccentricity at
    or above 0.999. A high-eccentricity track reaches that whenever the
    destination is a thousandth of the starting orbit, since it excites
    the eccentricity to ``sqrt(1 - a_f / a_0)``. Probed just inside and
    just outside that bound so the test pins the threshold rather than
    the fact that the guard fires at all, and at the migration epoch
    itself, which is where that peak excitation occurs.
    """
    r_star = 6.957e8
    epoch = 1.0e5

    # e_mig = sqrt(1 - 1e-3) = 0.99950, above the 0.999 bound.
    with pytest.raises(ValueError, match='unphysical') as excinfo:
        _run_parameterized_track(monkeypatch, 'high_ecc', 2.0, 2.0e-3, r_star, time_yr=epoch)

    assert 'e = 0.999500' in str(excinfo.value)

    # e_mig = sqrt(1 - 0.01) = 0.99499, below it, and its periapsis of
    # 0.01002 au clears 1.05 R_star, so neither half of the guard fires.
    hf_row = _run_parameterized_track(
        monkeypatch, 'high_ecc', 2.0, 2.0e-2, r_star, time_yr=epoch
    )
    assert hf_row['eccentricity'] == pytest.approx(np.sqrt(1.0 - 0.01), rel=1e-10)


# ---------------------------------------------------------------------------
# evolve_orbit_star: undersampled migration window
# ---------------------------------------------------------------------------


def _capture_undersampling_warnings(caplog, migration, dt_yr, time_yr, tau_yr=1.0e4):
    """Drive the prescribed-track branch and return the undersampling
    warnings it emitted."""
    hf_row = _make_hf_row(ecc=0.0)
    hf_row['Time'] = time_yr
    hf_row['R_star'] = 6.957e8
    config = _make_parameterized_config(
        migration, 2.0, 0.8, time_migration=1.0e5, tau_migration=tau_yr
    )

    with caplog.at_level(logging.WARNING, logger='fwl.proteus.orbit.orbit'):
        evolve_orbit_star(
            hf_row, config, dirs={}, tides_o=object(), interior_o=SimpleNamespace(dt=dt_yr)
        )

    return [r.getMessage() for r in caplog.records if 'undersampled' in r.getMessage()]


@pytest.mark.parametrize(
    'migration, dt_yr, expect_warning',
    [
        ('sigmoid', 1.0e4, True),
        ('sigmoid', 3.4e3, True),
        ('sigmoid', 1.0e4 / 3.0, False),
        ('sigmoid', 1.0e3, False),
        ('high_ecc', 1.0e4, True),
        ('instant', 1.0e4, False),
        ('none', 1.0e4, False),
    ],
    ids=[
        'sigmoid_one_sample_warns',
        'sigmoid_just_under_three_samples_warns',
        'sigmoid_exactly_three_samples_silent',
        'sigmoid_ten_samples_silent',
        'high_ecc_one_sample_warns',
        'instant_step_is_abrupt_by_design',
        'static_track_has_no_window',
    ],
)
def test_parameterized_warns_when_the_migration_window_is_undersampled(
    caplog, migration, dt_yr, expect_warning
):
    """A smooth migration law sampled at little more than its endpoints
    silently degenerates to an instant step, so the run reports a track
    it did not take.

    The threshold is three samples across the window. The boundary is
    bracketed rather than probed on one side: dt = tau / 3 gives exactly
    three samples and stays silent, while dt = 3400 yr gives 2.94 and
    warns. The instant and static regimes are asserted silent alongside,
    so a check that warned unconditionally would also fail.
    """
    warnings = _capture_undersampling_warnings(caplog, migration, dt_yr, time_yr=1.0e5)

    assert bool(warnings) is expect_warning
    if expect_warning:
        assert len(warnings) == 1
        assert migration in warnings[0]


@pytest.mark.parametrize(
    'time_yr',
    [1.0e5, 1.05e5, 1.0e5 + 1.0e4 + 1.0, 1.0e5 + 2.0e4],
    ids=[
        'step_ends_at_the_window_start',
        'step_ends_inside_the_window',
        'step_crosses_the_window_end',
        'step_starts_exactly_at_the_window_end',
    ],
)
def test_parameterized_undersampling_warning_fires_for_steps_overlapping_the_window(
    caplog, time_yr
):
    """With the window [1e5, 1.1e5] yr and dt = 1e4 yr, every step whose
    interval [Time - dt, Time] overlaps the window warns once. That
    includes the step that ends past the window but started inside it,
    since it jumps over the last part of the track, and the step that
    starts exactly on the window end, where the overlap is a single
    point and the closed comparison still counts it."""
    warnings = _capture_undersampling_warnings(caplog, 'sigmoid', dt_yr=1.0e4, time_yr=time_yr)
    assert len(warnings) == 1
    assert f'Time = {time_yr:.6e} yr' in warnings[0]


@pytest.mark.parametrize(
    'time_yr',
    [1.0e5 - 1.0, 1.0e5 + 2.0e4 + 1.0],
    ids=['step_ends_before_the_window', 'step_starts_after_the_window'],
)
def test_parameterized_undersampling_warning_is_confined_to_the_window(caplog, time_yr):
    """A step that does not overlap the migration window stays silent, so
    a coarse timestep cannot spam a whole run. Each case sits one year
    beyond an edge that warns in the overlap test above, and the same
    timestep is then driven inside the window to show the check is live
    rather than disabled."""
    warnings = _capture_undersampling_warnings(caplog, 'sigmoid', dt_yr=1.0e4, time_yr=time_yr)
    assert warnings == []
    caplog.clear()
    inside = _capture_undersampling_warnings(caplog, 'sigmoid', dt_yr=1.0e4, time_yr=1.05e5)
    assert len(inside) == 1


@pytest.mark.physics_invariant
@pytest.mark.usefixtures('snapshot_hansen_limits')
@pytest.mark.parametrize('saved', [False, True])
def test_sp1d_resume_advances_with_the_planet_response(
    tmp_path, monkeypatch, _fast_hansen_table, saved
):
    """Use the planet response before the first resumed star orbit step."""
    from proteus.orbit.resume import restore_orbit, save_orbit
    from proteus.orbit.wrapper import run_orbit

    config = _make_star_planet_config('sp1d')
    # The heat of the interior is the subject of test_heat.py
    config.interior_energetics = SimpleNamespace(module='aragog', heat_tidal=False)
    config.orbit.perturber = 'star'
    config.orbit.planet_satellite_model = None
    config.orbit.satellite = SimpleNamespace(include_satellite=False)
    config.orbit.module = 'obliqua'
    config.orbit.obliqua = SimpleNamespace(n=[2])
    # The call mocks the tidal model, so there is no loss at other frequencies
    monkeypatch.setattr('proteus.orbit.orbit.planet_response', lambda *_: None)
    config.params = SimpleNamespace(
        stop=SimpleNamespace(disint=SimpleNamespace(offset_spin=0, offset_roche=0))
    )
    row = dict(
        _make_sp1d_hf_row(),
        Time=5000.0,
        orbital_period=86400.0,
        M_planet=_SP1D_MPL,
        M_sat=0.0,
        semimajorax_sat=0.0,
        plan_sat_am=0.0,
        R_obs=_SP1D_RPL,
        R_xuv=_SP1D_RPL,
    )
    interior = _uniform_sphere_interior_for_c_planet()
    interior.dt = 100.0
    for key in ('phi', 'porosity', *OBLIQUA_PROFILES):
        if key not in ('density', 'radius'):
            setattr(interior, key, np.ones(len(interior.density)))
    interior.nlev_s, interior.tides_o = len(interior.phi), None
    interior.impact_reset = False
    interior.tides = np.full_like(interior.phi, 1e-8)
    expected = row.copy()
    reference = _make_planet_star_tides(-0.01 - 0.02j)
    if saved:
        reference.dt_yr = 0.25
        response = reference.get('planet', 'star')
        response.sigma = np.arange(len(response.nmk), dtype=float)
        save_orbit(config.orbit, tmp_path, row, reference, interior)
    evolve_orbit_star(expected, config, {}, reference, interior)
    calls = []

    def respond(state, dirs, interior, tides, config):
        """Supply a known spectrum at each call to the external tidal model."""
        calls.append((state['eccentricity'], state['orbital_period']))
        tides.interactions[:] = reference.interactions
        return 0.02

    monkeypatch.setattr('proteus.orbit.obliqua.run_obliqua', respond)
    trials = []

    def advance(state, responses, step, cfg, *present):
        """Record the first trial before the controller adjusts its step."""
        trials.append(step)
        return sp1d(state, responses, step, cfg, *present)

    monkeypatch.setattr('proteus.orbit.orbit.sp1d', advance)
    tides = restore_orbit(config.orbit, tmp_path, row, interior)
    before = row.copy()
    run_orbit(row, config, {'output': str(tmp_path)}, tides, interior)
    assert trials[0] == pytest.approx(0.25 if saved else config.orbit.solver.dt0_yr)
    for key in ('eccentricity', 'semimajorax', 'axial_period'):
        assert expected[key] != before[key]
        assert row[key] - before[key] == pytest.approx(
            expected[key] - before[key], rel=1e-12, abs=0
        )
    period = (
        2 * np.pi * np.sqrt(before['semimajorax'] ** 3 / (const_G * (_SP1D_MST + _SP1D_MPL)))
    )
    if not saved:
        assert calls.pop(0) == pytest.approx((before['eccentricity'], period), rel=1e-12)
    assert calls == [(row['eccentricity'], row['orbital_period'])]
    assert not tides.needs_response


@pytest.mark.physics_invariant
def test_sp1d_synchronous_spin_derivative(_fast_hansen_table, monkeypatch):
    """At synchronism the k = 2 torque slope is its amplitude times -2/scale."""
    from scipy.integrate import Radau

    n = np.sqrt(const_G * (_SP1D_MPL + _SP1D_MST) / AU**3)
    row = _make_sp1d_hf_row(axial_period=2 * np.pi / n, sma=AU, ecc=0.9)
    tides = Tides_t()
    mode = tides.add('planet', 'star')
    mode.nmk = np.array([[2, 2, 2]])
    mode.LNk = np.array([0.3 - 0.02j])
    _, coeff = hansen_mod.get_all_m_hansen(0.9, 2, 2, 2)
    amplitude = 1.5 * const_G * _SP1D_MST**2 * _SP1D_RPL**5 / (AU**6 * _SP1D_CPL)
    expected = -2 * amplitude * 0.02 * coeff[2][0] ** 2 / (1e-4 * n)
    slopes = []
    initialise = Radau.__init__

    def record_slope(solver, *args, **kwargs):
        """Read the spin derivative in s^-1 from the initial Radau Jacobian."""
        initialise(solver, *args, **kwargs)
        slopes.append(solver.J[0, 0])

    monkeypatch.setattr(Radau, '__init__', record_slope)
    sp1d(row, tides, dt=1e-5, config=_SOLVER_CONFIG)
    assert expected < 0
    np.testing.assert_allclose(slopes, [expected], rtol=1e-6, atol=0)


@pytest.mark.physics_invariant
def test_sp1d_rate_budget_preserves_stationary_orbit(_fast_hansen_table, monkeypatch, caplog):
    """A star tide with zero lag stays stationary when Radau exhausts its budget."""
    from proteus.orbit import common

    row = _make_sp1d_hf_row()
    before = row.copy()
    monkeypatch.setattr(common, '_MAX_RATE_CALLS', 8)
    sp1d(row, _make_planet_star_tides(0j), dt=1e5, config=_SOLVER_CONFIG)
    assert any('sp1d' in s and 'LSODA' in s for s in caplog.messages)
    for key in ('eccentricity', 'semimajorax', 'axial_period'):
        assert row[key] == pytest.approx(before[key], rel=1e-14)


@pytest.mark.parametrize('follow', [False, True])
def test_sp1d_requires_both_obliqua_orders_above_090(monkeypatch, follow):
    """Above e = 0.9 sp1d rejects an Obliqua response without the order-two modes.

    The planet orbit gets the same coverage check as a satellite orbit, so a
    missing harmonic raises instead of truncating the Hansen sum, with the kept Love
    numbers and with the response at the present rotation.
    """
    monkeypatch.setattr(hansen_mod, '_k_range_table', None)
    monkeypatch.setattr(hansen_mod, '_hansen_table', None)
    hansen_mod.init_k_range_table(np.array([0.91, 0.95]))
    n = np.sqrt(const_G * (_SP1D_MPL + _SP1D_MST) / AU**3)
    row = _make_sp1d_hf_row(axial_period=2 * np.pi / n, sma=AU, ecc=0.92)
    before = dict(row)
    tides = Tides_t()
    mode = tides.add('planet', 'star')
    mode.nmk = np.array([(2, 0, k) for k in range(1433)])
    mode.LNk = np.full(len(mode.nmk), -1.0e-3j)
    config = cast(
        Any,
        SimpleNamespace(
            orbit=SimpleNamespace(
                solver=OrbitSolver(), module='obliqua', obliqua=SimpleNamespace(m=[0, 2])
            )
        ),
    )
    with pytest.raises(
        hansen_mod.HansenResponseError, match='Incomplete tidal response at eccentricity 0.92'
    ):
        if follow:
            table = ResponseTable([1e-12, 1e-3], [1e-9, 1.0])
            sp1d(row, tides, 1e-5, config, table, const_G * (_SP1D_MPL + _SP1D_MST))
        else:
            sp1d(row, tides, dt=1e-5, config=config)
    assert row == before
    checked = set()
    # Without order two in the configuration the same spectrum is complete.
    config.orbit.obliqua.m = [0]
    hansen_mod.check_tidal_response(0.92, [(mode.nmk, checked)], config.orbit)
    assert len(checked) == 1  # the covered grid interval is cached


@pytest.mark.physics_invariant
def test_sp1d_restart_above_090_repeats_the_run(tmp_path, monkeypatch, caplog):
    """A stop and a restart at eccentricity 0.92 give the same second step to the last bit.

    The spectrum follows the pinned Obliqua: without bounds it returns k = 0 to 391
    for order 0 and -121 to 540 for order 2, too few for the orbit step.
    """
    pytest.importorskip('juliacall')
    from copy import deepcopy

    from proteus.config._orbit import Obliqua
    from proteus.orbit import obliqua
    from proteus.orbit.resume import restore_orbit, save_orbit
    from proteus.orbit.wrapper import _update_tides, run_orbit

    grid = np.array([0.9, 0.92, 0.95])
    monkeypatch.setattr(hansen_mod, '_k_range_table', None)
    monkeypatch.setattr(hansen_mod, '_hansen_table', None)
    hansen_mod.init_k_range_table(grid)
    hansen_mod.init_hansen_table(grid, -1432, 1432)
    config = _make_star_planet_config('sp1d')
    config.orbit.perturber, config.orbit.module = 'star', 'obliqua'
    config.orbit.obliqua = Obliqua()
    config.orbit.planet_satellite_model = None
    config.orbit.satellite = SimpleNamespace(include_satellite=False)
    config.params = SimpleNamespace(
        stop=SimpleNamespace(disint=SimpleNamespace(offset_spin=0, offset_roche=0))
    )
    config.interior_energetics = SimpleNamespace(
        module='aragog',
        heat_tidal=False,
        grain_size=1e-3,
        melt_log10visc=2.0,
        solid_log10visc=22.0,
        boundary=SimpleNamespace(core_shear=8e10, core_bulk=1.4e11),
    )
    config.interior_struct = SimpleNamespace(core_density=5500.0)
    interior = _uniform_sphere_interior_for_c_planet()
    interior.dt = 0.01
    interior.phi = np.linspace(0.2, 0.7, len(interior.density))
    interior.nlev_s = len(interior.phi)
    interior.tides_o, interior.impact_reset = None, False
    for key in ('porosity', *OBLIQUA_PROFILES):
        if key not in ('density', 'radius'):
            setattr(interior, key, np.ones(interior.nlev_s))
    calls = []

    def run_tides(omega, axial, e, *args):
        """Return a lag that grows with frequency on the requested harmonics."""
        options = args[-1]['orbit']['obliqua']
        low, high = options['s_min'], options['s_max']
        calls.append((options['spectrum'], low, high))
        if options['spectrum'] == 'full':
            # The range is the log10 of the period in kyr
            periods = np.logspace(options['p_min'], options['p_max'], options['N_sigma'])
            sigma = 2 * np.pi / (periods * 1e3 * secs_per_year)
            return None, None, None, sigma, -0.01 - 20.0j * sigma
        limits = {0: (0, 391), 2: (-121, 540)}
        modes = []
        for m, (first, last) in limits.items():
            first, last = first if low == 'none' else low, last if high == 'none' else high
            modes += [(2, m, k) for k in range(first, last + 1)]
        sigma = np.array([m * axial - k * omega for _, m, k in modes])
        return interior.phi * 1e-8 * e, 1.0, modes, sigma, -0.01 - 20.0j * sigma

    monkeypatch.setattr(
        obliqua,
        'jl',
        SimpleNamespace(
            Obliqua=SimpleNamespace(
                interior=SimpleNamespace(limit_porosity=lambda perm, phi, cfg: (perm, phi)),
                run_tides=run_tides,
            )
        ),
    )
    for key in ('_jlarr', '_jlsca_prec', '_jlsca_float', 'to_julia_dict'):
        monkeypatch.setattr(obliqua, key, lambda value: value)
    monkeypatch.setattr(obliqua, 'sync_log_files', lambda folder: [])
    dirs = {'output': str(tmp_path), 'output/data': str(tmp_path)}
    row = dict(
        _make_sp1d_hf_row(sma=0.2 * AU, ecc=0.92),
        Time=30.0,
        M_planet=_SP1D_MPL,
        M_sat=0.0,
        semimajorax_sat=0.0,
        plan_sat_am=0.0,
        R_obs=_SP1D_RPL,
        R_xuv=_SP1D_RPL,
    )
    row['orbital_period'] = (
        2 * np.pi * np.sqrt(row['semimajorax'] ** 3 / (const_G * (_SP1D_MST + _SP1D_MPL)))
    )
    tides = Tides_t()
    _update_tides(row, config, dirs, tides, interior)
    run_orbit(row, config, dirs, tides, interior)
    # The first response covers the step, so Obliqua runs 1 time for each accepted orbit. One
    # of the harmonics is close to zero frequency, so the step samples the response as well.
    tide = ('adaptive', -485, 664)
    assert calls == [tide, ('full', 'none', 'none'), tide]
    assert 0.9 < row['eccentricity'] < 0.92

    save_orbit(config.orbit, tmp_path, row, tides, interior)
    resumed_row, resumed = dict(row), deepcopy(interior)
    resumed.tides = np.full_like(interior.tides, -1.0)
    restored = restore_orbit(config.orbit, tmp_path, resumed_row, resumed)
    assert not restored.needs_response and not caplog.messages
    assert restored.dt_yr == tides.dt_yr
    np.testing.assert_array_equal(resumed.tides, interior.tides)
    first = row['eccentricity']
    run_orbit(row, config, dirs, tides, interior)
    run_orbit(resumed_row, config, dirs, restored, resumed)
    assert row['eccentricity'] < first
    assert resumed_row == row
    np.testing.assert_array_equal(resumed.tides, interior.tides)
