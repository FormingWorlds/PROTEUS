"""Unit tests for ``proteus.orbit.hansen``: the Kepler solver and the
cached, FFT-backed Hansen coefficients shared by the star-planet and
planet-satellite tidal evolution models (``sp1d``/``ps1d``/``ps1d_evec``).

Exercises:

- ``kepler_newton``: reduction to the mean anomaly at zero eccentricity,
  a forward-map round trip (Kepler's equation solved for E, then
  independently re-evaluated to check M is recovered), and the equation
  residual at several (M, e) pairs.
- ``hansen_fft`` / ``get_all_m_hansen``: the exact Kronecker-delta limit
  at zero eccentricity (an orbit at e=0 has zero radial variation, so
  ``(r/a)^n`` is unity and the Fourier decomposition of
  ``exp(i m v) = exp(i m M)`` collapses to a single mode at k=m for any
  n), and the classical closed-form time average
  ``<(a/r)^3> = (1-e^2)^(-3/2)``, cross-checked against an independent
  numerical quadrature (not the analytic formula alone).
- ``nextpow2_int``: the FFT-size rounding helper used internally by
  ``hansen_fft``.
- ``padded_k_range_for_evection``: the look-ahead eccentricity padding
  used by ``orbit/obliqua.py`` while the evection resonance band is
  active, including its reduction to the unpadded ``kmin_kmax_for_e``
  result at zero rate and the optional forecast cap.

Anti-happy-path coverage:

- Kepler solver exercised at e=0 (degenerate/edge case) and at e up to
  0.8 (near-parabolic regime for this application).
- ``nextpow2_int`` pinned at exact powers of two and their neighbours.

See also:
- docs/How-to/test_infrastructure.md
- docs/How-to/test_building.md
- docs/How-to/test_categorization.md
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy import integrate

import proteus.orbit.hansen as hansen_mod
from proteus.orbit.hansen import (
    _HansenTable,
    _KRangeTable,
    _select_k_range,
    get_all_m_hansen,
    hansen_fft,
    init_hansen_table,
    init_k_range_table,
    kepler_newton,
    kmin_kmax_for_e,
    nextpow2_int,
    padded_k_range_for_evection,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


# ---------------------------------------------------------------------------
# kepler_newton
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_kepler_newton_reduces_to_mean_anomaly_at_zero_eccentricity():
    """At e=0 the orbit is circular: Kepler's equation E - e sin(E) = M
    degenerates to E = M identically, for any M.

    Limit-input invariant, checked at several M values so a regression
    that added a stray e-independent offset would not go unnoticed at
    a single accidentally-zero M.
    """
    M = np.array([0.0, 0.3, 1.5, 3.0, 5.5])
    E = kepler_newton(M, 0.0)
    np.testing.assert_allclose(E, np.mod(M, 2 * np.pi), atol=1e-12)
    # Boundedness guard: eccentric anomaly must stay within [0, 2*pi) per
    # the function's own np.mod wrap-around convention.
    assert np.all(E >= 0.0) and np.all(E < 2 * np.pi)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('E0,e', [(1.234, 0.3), (0.5, 0.05), (5.9, 0.8), (2.9, 0.65)])
def test_kepler_newton_recovers_eccentric_anomaly_via_forward_map(E0, e):
    """Round-trip check against the forward Kepler map, not the solver
    under test.

    Given a chosen eccentric anomaly ``E0``, the mean anomaly it
    generates is ``M0 = E0 - e sin(E0)`` -- this is Kepler's equation
    itself, evaluated in the forward (non-iterative) direction and
    computed independently of ``kepler_newton``. Feeding ``M0`` back
    into ``kepler_newton`` must recover ``E0`` to within the solver's
    documented Newton-iteration tolerance (1e-13 on the step size).
    """
    M0 = E0 - e * np.sin(E0)
    E_back = float(kepler_newton(np.array([M0]), e)[0])
    assert E_back == pytest.approx(E0, abs=1e-10)
    # Scale/sanity guard: for e < 1 the eccentric and mean anomalies at
    # the same point on the orbit cannot differ by more than ~e radians
    # (E - M = e sin E). A regression that returned M unchanged (e.g. a
    # disabled Newton loop) would still coincidentally pass at small e,
    # so also assert the *equation* is satisfied, independent of E0.
    assert abs(E_back - e * np.sin(E_back) - M0) < 1e-10


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'M,e',
    [(0.1, 0.01), (2.0, 0.4), (4.5, 0.7), (0.9, 0.8), (6.0, 0.2)],
)
def test_kepler_newton_satisfies_equation_residual(M, e):
    """The returned E must satisfy E - e sin(E) = M (mod 2*pi) to near
    machine precision, independent of whether E itself is "correct" in
    an absolute sense -- this is the defining equation the Newton loop
    is supposed to converge on.
    """
    E = float(kepler_newton(np.array([M]), e)[0])
    residual = E - e * np.sin(E) - np.mod(M, 2 * np.pi)
    # Newton's method here is documented to stop once |dE| < 1e-13;
    # the equation residual itself is well within 1e-10 for all tested
    # (M, e). A regression that broke convergence (e.g. wrong fp
    # derivative sign) would blow this up to O(1).
    assert abs(np.mod(residual + np.pi, 2 * np.pi) - np.pi) < 1e-9


@pytest.mark.physics_invariant
@pytest.mark.parametrize('e', [0.9, 0.92, 0.95, 0.99, 0.999])
def test_kepler_near_periapsis(e):
    """Check both sides of periapsis on a uniform grid in mean anomaly."""
    M = np.arange(8192) * (2 * np.pi / 8192)
    E = kepler_newton(M, e)
    assert np.all((0 <= E) & (E < 2 * np.pi))
    np.testing.assert_allclose(E - e * np.sin(E), M, rtol=0, atol=2e-14)


# ---------------------------------------------------------------------------
# hansen_fft / get_all_m_hansen
# ---------------------------------------------------------------------------


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('n,m', [(-3, 0), (-3, 2), (-3, -2), (-4, 1)])
def test_hansen_fft_reduces_to_kronecker_delta_at_zero_eccentricity(n, m):
    """At e=0, r/a = 1 and the true anomaly equals the mean anomaly
    (v = M), so the Hansen integrand ``(r/a)^n exp(i m v)`` collapses to
    the pure tone ``exp(i m M))`` for ANY degree n. Its Fourier
    decomposition in M is therefore the Kronecker delta X_k^{n,m}(0) =
    1 if k=m else 0 -- independent of n, which is what makes this a
    genuine test of the FFT/indexing machinery rather than of the
    integrand itself.
    """
    k, X = hansen_fft(n=n, m=m, e=0.0, kmin=-4, kmax=4)
    expected = np.where(k == m, 1.0, 0.0)
    np.testing.assert_allclose(X, expected, atol=1e-9)
    # Discrimination guard: an off-by-one in the k-index bookkeeping
    # (e.g. an fftshift/index convention bug) would place the spike at
    # k = m +/- 1 instead, which the elementwise comparison above
    # already catches; this restates the peak location explicitly so a
    # reader sees the failure mode without re-deriving it.
    assert X[list(k).index(m)] == pytest.approx(1.0, abs=1e-9)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('e', [0.1, 0.3, 0.6, 0.8])
def test_hansen_fft_dc_term_matches_kepler_orbit_time_average(e):
    """The k=0 (DC) component of the n=-3, m=0 Hansen coefficient is the
    orbit-averaged ``<(a/r)^3>``, which has the classical closed form
    ``(1 - e^2)^(-3/2)`` (the identity underlying the eccentricity-tide
    torque in tidal theory). Rather than trust that formula on its own,
    this test re-derives it independently via the standard Kepler
    change of variables ``dM = (1 - e cos E) dE = (r/a) dE``:

        <(a/r)^3>_M = (1/2*pi) integral_0^{2*pi} (a/r)^3 dM
                    = (1/2*pi) integral_0^{2*pi} (1 - e cos E)^(-2) dE

    evaluated here by numerical quadrature (``scipy.integrate.quad``),
    which never calls ``hansen_fft`` or the closed-form expression. All
    three (analytic formula, independent quadrature, and the function
    under test) are compared.
    """
    analytic = (1.0 - e**2) ** -1.5
    quad_val, quad_err = integrate.quad(lambda E: (1.0 - e * np.cos(E)) ** -2, 0.0, 2 * np.pi)
    quad_avg = quad_val / (2 * np.pi)
    assert quad_avg == pytest.approx(analytic, rel=1e-8)
    # quad's absolute error estimate scales with the integral's raw
    # magnitude (~2*pi * analytic, up to ~30 at e=0.8); compare it in
    # relative terms instead of a fixed absolute bound.
    assert quad_err / abs(quad_val) < 1e-6

    k, X = hansen_fft(n=-3, m=0, e=e, kmin=-1, kmax=1)
    dc = X[list(k).index(0)]
    assert dc == pytest.approx(analytic, rel=1e-6)
    assert dc == pytest.approx(quad_avg, rel=1e-6)
    # Sign/scale guard: <(a/r)^3> >= 1 always (r <= a on average weighted
    # this way is not the claim; the claim is the prefactor grows with e).
    # A regression that dropped the exponent (e.g. computed (1-e^2)^-0.5,
    # the n=-1 average) would give 1.0206 instead of 1.0152 at e=0.1 --
    # close enough to require the tighter e=0.8 point to discriminate,
    # where (1-e^2)^-0.5 = 1.667 vs the correct (1-e^2)^-1.5 = 4.630.
    assert dc > 1.0


def test_hansen_fft_explicit_n_calls_nextpow2_int_to_round_up(monkeypatch):
    """When ``N`` is given explicitly, ``hansen_fft`` must round it up to
    the next power of two via ``nextpow2_int`` before running the FFT.
    Spies on ``nextpow2_int`` directly (rather than comparing FFT outputs,
    which converge to the same value regardless of N at these low k's,
    so would not actually discriminate a broken/bypassed rounding step)
    to pin the exact code path: called once with the raw N on the
    explicit-N branch, and never on the adaptive (N=None) branch.
    """
    calls = []
    original = hansen_mod.nextpow2_int

    def spy(x):
        calls.append(x)
        return original(x)

    monkeypatch.setattr(hansen_mod, 'nextpow2_int', spy)

    hansen_fft(n=-3, m=0, e=0.3, kmin=-3, kmax=3, N=100)
    assert calls == [100]

    calls.clear()
    hansen_fft(n=-3, m=0, e=0.3, kmin=-3, kmax=3)  # N=None: adaptive branch
    assert calls == []


# ---------------------------------------------------------------------------
# _select_k_range / init_k_range_table / kmin_kmax_for_e: the eccentricity ->
# [kmin, kmax] window logic, independent of the Hansen-value table above.
# ---------------------------------------------------------------------------


@pytest.mark.physics_invariant
def test_select_k_range_widens_with_eccentricity():
    """The mode window must always cover at least the [-2, 4] floor (padded),
    and must widen at higher eccentricity -- pins the module docstring's
    claim that the number of non-negligible modes 'grows sharply with e'.
    """
    kmin_lo, kmax_lo = _select_k_range(0.05, k_search_max=80)
    kmin_hi, kmax_hi = _select_k_range(0.6, k_search_max=80)
    assert kmin_lo <= -2 and kmax_lo >= 4
    assert kmin_hi <= -2 and kmax_hi >= 4
    # Discriminating: the e=0.6 window must be strictly wider than e=0.05's,
    # not merely equal to the floor at both.
    assert (kmax_hi - kmin_hi) > (kmax_lo - kmin_lo)


def test_select_k_range_falls_back_to_padded_default_when_threshold_unreachable():
    """An unreachably high threshold means no k in the search window has
    |X_k| >= threshold for either the m=0 or m=2 branch -- the function
    must fall back to its documented default window ([-2, 4]) plus pad,
    not an empty or undefined range.
    """
    kmin, kmax = _select_k_range(0.3, threshold=2.0, k_search_max=50, pad=2)
    assert kmin == -2 - 2
    assert kmax == 4 + 2


def test_init_k_range_table_builds_once_and_is_a_noop_on_repeat_call(monkeypatch):
    """Mirrors ``init_hansen_table``'s own force/no-op contract: a repeat
    call without ``force=True`` must leave the existing table (same
    object) untouched, even if given different arguments.
    """
    monkeypatch.setattr(hansen_mod, '_k_range_table', None)
    e_grid = np.array([0.0, 0.3])
    init_k_range_table(e_grid=e_grid, force=True)
    table_after_first = hansen_mod._k_range_table
    assert table_after_first is not None
    np.testing.assert_allclose(table_after_first.e_grid, e_grid)
    assert table_after_first.kmin.shape == (2,)
    assert table_after_first.kmax.shape == (2,)
    # Every entry must cover the [-2, 4] floor (see _select_k_range).
    assert np.all(table_after_first.kmin <= -2)
    assert np.all(table_after_first.kmax >= 4)

    # Repeat call without force=True, with different arguments: no-op.
    init_k_range_table(e_grid=np.array([0.5, 0.9]))
    assert hansen_mod._k_range_table is table_after_first


def test_kmin_kmax_for_e_builds_once_and_rejects_outside_grid(monkeypatch):
    """An invalid eccentricity must not select the outermost mode window."""
    monkeypatch.setattr(hansen_mod, '_k_range_table', None)
    built = {'n_calls': 0}

    def fake_init(e_grid=None, force=False):
        built['n_calls'] += 1
        hansen_mod._k_range_table = _KRangeTable(
            e_grid=np.array([0.0, 0.5]), kmin=np.array([-6, -10]), kmax=np.array([14, 12])
        )

    monkeypatch.setattr(hansen_mod, 'init_k_range_table', fake_init)

    kmin, kmax = kmin_kmax_for_e(0.05)
    assert built['n_calls'] == 1
    assert (kmin, kmax) == (-10, 14)
    assert kmin_kmax_for_e(0.0) == (-6, 14)

    assert kmin_kmax_for_e(0.5) == (-10, 12)
    assert issubclass(hansen_mod.HansenRangeError, ValueError)
    for e in (-0.01, np.nextafter(0.5, 1), np.nan, np.inf):
        with pytest.raises(hansen_mod.HansenEccentricityError, match='eccentricity'):
            kmin_kmax_for_e(e)
    assert built['n_calls'] == 1


@pytest.mark.physics_invariant
def test_harmonic_window_includes_the_lower_nodes_negative_modes(monkeypatch):
    """A negative mode can set both the lower bound and its positive mirror."""
    table = _KRangeTable(
        e_grid=np.array([0.0, 0.5]), kmin=np.array([-16, -10]), kmax=np.array([8, 12])
    )
    monkeypatch.setattr(hansen_mod, '_k_range_table', table)
    assert kmin_kmax_for_e(0.25) == (-16, 12)
    assert hansen_mod.default_k_limits() == (-16, 16)


def test_init_hansen_table_is_a_noop_on_repeat_call_without_force(monkeypatch):
    """A second call without ``force=True`` must leave the existing table
    (same object, same window) untouched, even when given a completely
    different e_grid/kmin/kmax -- discriminates a regression that
    rebuilt on every call regardless of the guard.
    """
    monkeypatch.setattr(hansen_mod, '_hansen_table', None)
    init_hansen_table(e_grid=np.array([0.0, 0.1]), kmin=-3, kmax=3, n_deg=1, force=True)
    table_after_first = hansen_mod._hansen_table
    assert table_after_first.kmin == -3
    assert table_after_first.kmax == 3

    init_hansen_table(e_grid=np.array([0.5]), kmin=-1, kmax=1, n_deg=1)  # no force
    assert hansen_mod._hansen_table is table_after_first
    # Discrimination: a broken no-op guard would have rebuilt with the
    # second call's kmin=-1/kmax=1 window instead of keeping the first.
    assert hansen_mod._hansen_table.kmin == -3
    assert hansen_mod._hansen_table.kmax == 3


def test_init_hansen_table_derives_kmin_kmax_from_k_range_table_when_omitted(monkeypatch):
    """The default limits cover both signs of every selected harmonic."""
    monkeypatch.setattr(hansen_mod, '_hansen_table', None)
    monkeypatch.setattr(
        hansen_mod,
        '_k_range_table',
        _KRangeTable(
            e_grid=np.array([0.0, 0.5]), kmin=np.array([-6, -10]), kmax=np.array([6, 12])
        ),
    )
    init_hansen_table(e_grid=np.array([0.0, 0.2]), n_deg=1, force=True)
    table = hansen_mod._hansen_table
    assert table.kmin == -12
    assert table.kmax == 12


def test_get_all_m_hansen_lazily_builds_table_when_absent(monkeypatch):
    """The hot-path entry point must build the table itself on first use
    if no setup call happened first (patched to a fast fake here; the
    real default sweep is a one-time ~minute cost, out of the unit
    tier's budget).
    """
    monkeypatch.setattr(hansen_mod, '_hansen_table', None)

    def fake_init(n_deg=2, **_kw):
        hansen_mod._hansen_table = _HansenTable(
            e_grid=np.array([0.0, 0.5]),
            kmin=-3,
            kmax=3,
            n_deg=n_deg,
            values={m: np.zeros((2, 7)) for m in range(-n_deg, n_deg + 1)},
        )

    monkeypatch.setattr(hansen_mod, 'init_hansen_table', fake_init)

    k_range, results = get_all_m_hansen(e=0.1, n_deg=2, kmin=-3, kmax=3)
    assert hansen_mod._hansen_table is not None
    assert set(results.keys()) == {-2, -1, 0, 1, 2}
    np.testing.assert_array_equal(k_range, np.arange(-3, 4))


@pytest.mark.physics_invariant
def test_hansen_lookup_rejects_requests_outside_the_table(monkeypatch):
    """Both grid endpoints are valid. A partial response would lose tidal modes."""
    monkeypatch.setattr(hansen_mod, '_hansen_table', None)
    init_hansen_table(e_grid=np.array([0.0, 0.1]), kmin=-4, kmax=4)
    for e in (0.0, 0.1):
        modes, values = get_all_m_hansen(e, 2, -4, 4)
        np.testing.assert_array_equal(modes, np.arange(-4, 5))
        assert values[0][4] == pytest.approx((1 - e**2) ** -1.5, rel=1e-12)
    for e in (-0.01, np.nextafter(0.1, 1), np.nan, np.inf):
        with pytest.raises(hansen_mod.HansenRangeError, match='eccentricity'):
            get_all_m_hansen(e, 2, -4, 4)
    for bounds in ((-5, 4), (-4, 5), (1, 0)):
        with pytest.raises(hansen_mod.HansenRangeError, match='k'):
            get_all_m_hansen(0.05, 2, *bounds)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('e', [1e-5, 1e-4, 1e-3, 1.9e-3])
def test_coefficients_keep_their_leading_power_below_the_first_node(monkeypatch, e):
    """The part that grows from a circular orbit, as e^|k-m| or e^2 for k = m, stays accurate."""
    monkeypatch.setattr(hansen_mod, '_hansen_table', None)
    init_hansen_table(hansen_mod._DEFAULT_E_GRID[:3], -6, 6)
    k, values = get_all_m_hansen(e, 2, -6, 6)
    for m in range(-2, 3):
        circular = k == m
        expected = _hansen_integral(e, m, k, 256) - circular
        # The quadrature itself has a round-off error of about 1e-16.
        np.testing.assert_allclose(values[m] - circular, expected, rtol=1e-4, atol=1e-15)
    # A straight line from the node at zero is 0.002/e times too large for this mode.
    linear = e / 0.002 * get_all_m_hansen(0.002, 2, 2, 2)[1][0][0]
    assert abs(linear / (9 / 4 * e**2) - 1) > 0.05


@pytest.mark.physics_invariant
def test_first_node_after_a_circular_orbit_returns_its_stored_coefficients(monkeypatch):
    """The node gives the finite table values exactly; below it the leading power sets each mode."""
    # 1 + (stored - 1) differs from this value in the last bit.
    stored = -0.5757887666171194
    nodes = {m: np.array([[0.0] * 5, [stored] * 5]) for m in range(-2, 3)}
    table = _HansenTable(np.array([0.0, 0.9]), -2, 2, 2, nodes)
    monkeypatch.setattr(hansen_mod, '_hansen_table', table)
    at_node = get_all_m_hansen(0.9, 2, -2, 2)[1]
    k, halfway = get_all_m_hansen(0.45, 2, -2, 2)
    np.testing.assert_array_equal(k, np.arange(-2, 3))
    for m in range(-2, 3):
        np.testing.assert_array_equal(at_node[m], nodes[m][1])
        expected = np.where(k == m, 1 + (stored - 1) / 4, stored / 2.0 ** abs(k - m))
        np.testing.assert_allclose(halfway[m], expected, rtol=1e-14)


def test_get_all_m_hansen_all_m_are_delta_functions_at_zero_eccentricity(monkeypatch):
    """``get_all_m_hansen`` must reproduce the e=0 Kronecker-delta limit
    (see the ``hansen_fft`` test above) for every m from -n to n
    simultaneously, confirming the dictionary assembly loop does not
    mix up m indices.

    A minimal 2-point e-grid is force-built here instead of relying
    on the lazy default: ``init_hansen_table``'s one-time FFT sweep
    over the production ~100-point ``_DEFAULT_E_GRID`` takes on the
    order of a minute of wall time, which the unit tier's budget
    cannot absorb, and the table it builds is cached in a
    process-global (``proteus.orbit.hansen._hansen_table``) --
    building it here with a narrow ad hoc range would silently limit
    or corrupt interpolation for any other test in the same pytest
    process that calls ``get_all_m_hansen`` afterward. Resetting the
    global via ``monkeypatch`` (auto-restored after this test) keeps
    the fast, minimal table scoped to this test only.
    """

    n = 2
    monkeypatch.setattr('proteus.orbit.hansen._hansen_table', None)
    init_hansen_table(e_grid=np.array([0.0, 0.1]), kmin=-4, kmax=4, n_deg=n, force=True)

    k_range, results = get_all_m_hansen(e=0.0, n_deg=n, kmin=-4, kmax=4)
    assert set(results.keys()) == {-2, -1, 0, 1, 2}
    for m in range(-n, n + 1):
        expected = np.where(k_range == m, 1.0, 0.0)
        np.testing.assert_allclose(results[m], expected, atol=1e-9)


# ---------------------------------------------------------------------------
# nextpow2_int
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'x,expected',
    [(0, 0), (1, 0), (2, 1), (3, 2), (4, 2), (5, 3), (1023, 10), (1024, 10), (1025, 11)],
)
def test_nextpow2_int_matches_smallest_covering_power(x, expected):
    """``2**nextpow2_int(x) >= x`` and no smaller power of two covers x;
    pinned at exact powers of two and their neighbours, where off-by-one
    boundary bugs in ``ceil(log2(x))`` are most likely to surface.
    """
    p = nextpow2_int(x)
    assert p == expected
    if x > 0:
        assert 2**p >= x
        assert 2 ** (p - 1) < x or p == 0


# ---------------------------------------------------------------------------
# padded_k_range_for_evection
# ---------------------------------------------------------------------------


@pytest.fixture
def _fast_k_range_table(monkeypatch):
    """A narrow, fast eccentricity grid for the [kmin, kmax] table, reset
    after the test via monkeypatch. Building the default table
    (``init_k_range_table()`` with no arguments) costs on the order of a
    minute of wall time -- a real FFT-based search at every one of ~100+
    grid points -- far outside the unit tier's budget. Mirrors the
    ``_hansen_table`` reset pattern used above for
    ``test_get_all_m_hansen_matches_hand_built_delta_at_e_zero``.
    """
    monkeypatch.setattr('proteus.orbit.hansen._k_range_table', None)
    init_k_range_table(e_grid=np.array([0.0, 0.2, 0.4, 0.6, 0.8]), force=True)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('dt, cap', [(-1.0, None), (1.0, 0.0)])
def test_evection_forecast_keeps_the_current_window(_fast_k_range_table, dt, cap):
    """A backward interval or a zero cap leaves the current orbit in the window."""
    current = kmin_kmax_for_e(0.4)
    assert kmin_kmax_for_e(0.2) != current != kmin_kmax_for_e(0.6)
    assert padded_k_range_for_evection(0.4, 0.2, dt, e_cap=cap) == current


@pytest.mark.physics_invariant
def test_padded_k_range_for_evection_reduces_to_unpadded_at_zero_rate(_fast_k_range_table):
    """At de_dt_yr=0 (or padding_factor=0), the padded lookup must be
    IDENTICAL to calling ``kmin_kmax_for_e(e_now)`` directly: the padding
    is meant to vanish once outside the regime it exists for (rate small
    relative to eccentricity), and this is the exact-zero limit of that.
    """
    e_now = 0.4
    unpadded = kmin_kmax_for_e(e_now)

    assert (
        padded_k_range_for_evection(e_now, de_dt_yr=0.0, dt_next_yr=100.0, padding_factor=2.0)
        == unpadded
    )
    assert (
        padded_k_range_for_evection(e_now, de_dt_yr=0.05, dt_next_yr=100.0, padding_factor=0.0)
        == unpadded
    )


@pytest.mark.physics_invariant
def test_padded_k_range_for_evection_widens_with_faster_expected_growth(_fast_k_range_table):
    """A nonzero de/dt over a real look-ahead window must widen the window
    relative to the unpadded (current-e) one -- the entire point of the
    padding: cover where e is headed over the upcoming step, not just
    where it is now.
    """
    e_now = 0.2
    unpadded_kmin, unpadded_kmax = kmin_kmax_for_e(e_now)

    # de/dt=0.01/yr over a 20 yr look-ahead pads e by 2*0.01*20=0.4,
    # landing near e=0.6 -- comfortably into a wider table bucket.
    kmin_pad, kmax_pad = padded_k_range_for_evection(
        e_now, de_dt_yr=0.01, dt_next_yr=20.0, padding_factor=2.0
    )
    assert kmax_pad >= unpadded_kmax
    assert kmin_pad <= unpadded_kmin
    # Discrimination: the padded window must be a genuinely DIFFERENT
    # (strictly wider) bucket, not merely the same one by coincidence --
    # otherwise this test would pass even if the padding were a no-op.
    assert (kmin_pad, kmax_pad) != (unpadded_kmin, unpadded_kmax)


@pytest.mark.physics_invariant
def test_padded_k_range_for_evection_ignores_the_sign_of_de_dt(_fast_k_range_table):
    """A DECREASING eccentricity (post-peak decay, de_dt_yr < 0) must pad
    outward exactly as a growing one would: the failure mode this padding
    guards against is only ever "needed modes excluded", so erring wide is
    the deliberately safe direction regardless of which way e is moving.
    """
    e_now = 0.2
    growing = padded_k_range_for_evection(
        e_now, de_dt_yr=0.01, dt_next_yr=20.0, padding_factor=2.0
    )
    decaying = padded_k_range_for_evection(
        e_now, de_dt_yr=-0.01, dt_next_yr=20.0, padding_factor=2.0
    )
    assert growing == decaying
    # Discrimination: this is not simply because both are no-ops -- the
    # padded window is still strictly wider than the unpadded one.
    assert growing != kmin_kmax_for_e(e_now)


@pytest.mark.physics_invariant
def test_padded_k_range_for_evection_clips_to_e_cap(_fast_k_range_table):
    """Neither sign of the rate can carry the forecast beyond the active grid."""
    edge = kmin_kmax_for_e(0.8)
    for rate in (-10.0, 10.0):
        assert padded_k_range_for_evection(0.2, rate, 1000.0) == edge
        assert padded_k_range_for_evection(0.2, rate, 1000.0, e_cap=0.9) == edge
        assert padded_k_range_for_evection(0.2, rate, 1000.0, e_cap=0.5) == kmin_kmax_for_e(0.5)
    assert edge != kmin_kmax_for_e(0.5)
    assert padded_k_range_for_evection(0.8, -0.1, 1.0, e_cap=0.5) == edge


def test_forecast_cap_cannot_mask_an_invalid_orbit(_fast_k_range_table):
    """Report the actual eccentricity and the active grid limit even with a lower cap."""
    for e in (0.81, -0.1, np.nan, np.inf):
        with pytest.raises(hansen_mod.HansenRangeError) as error:
            padded_k_range_for_evection(e, 0.1, 1.0, e_cap=0.5)
        assert f'eccentricity {e} ' in str(error.value)
        assert '[0.0, 0.8]' in str(error.value)


def test_default_hansen_limits_cover_every_tabulated_range(monkeypatch):
    """The snapshot reader needs the full table limits, including interior maxima."""
    limits = hansen_mod._KRangeTable(
        e_grid=np.array([0.0, 0.1, 0.2]),
        kmin=np.array([-2, -5, -4]),
        kmax=np.array([2, 4, 6]),
    )
    monkeypatch.setattr(hansen_mod, '_k_range_table', limits)
    low, high = hansen_mod.default_k_limits()
    assert low == -6
    assert high == 6


@pytest.mark.physics_invariant
def test_harmonic_window_at_nominal_grid_node(monkeypatch):
    """Retain the sectoral harmonic k = 327 above the cutoff just below e = 0.88."""

    def window(e, **kwargs):
        """Compute the windows at the node and its two neighbours."""
        return _select_k_range(e) if 0.876 < e < 0.884 else (-2, 4)

    monkeypatch.setattr(hansen_mod, '_select_k_range', window)
    monkeypatch.setattr(hansen_mod, '_k_range_table', None)
    assert kmin_kmax_for_e(0.877) == (-235, 326)
    amplitude = _hansen_integral(0.8799, 2, np.array([327]), 65536).item()
    assert abs(amplitude) > 0.001
    assert kmin_kmax_for_e(0.8799) == (-245, 340)
    assert kmin_kmax_for_e(0.88) == (-245, 340)
    assert kmin_kmax_for_e(np.nextafter(0.88, 1)) == _select_k_range(0.883)
    assert padded_k_range_for_evection(0.87, 0.01, 1.0) == (-245, 340)

    init_k_range_table(np.array([0.877, 0.8801, 0.9]), force=True)
    assert kmin_kmax_for_e(0.88) == _select_k_range(0.8801)
    assert kmin_kmax_for_e(0.8801) == _select_k_range(0.8801)


@pytest.mark.physics_invariant
def test_evection_prediction_includes_the_zonal_mirror(monkeypatch):
    """A prediction of 0.88 needs both signs of k = 340 for the zonal tide."""
    from proteus.orbit.common import kmin_kmax_for_m0_mirror

    grid = np.array([0.87, 0.88, 0.9])
    monkeypatch.setattr(hansen_mod, '_k_range_table', None)
    monkeypatch.setattr(hansen_mod, '_hansen_table', None)
    init_k_range_table(grid)
    init_hansen_table(grid)
    low, high = padded_k_range_for_evection(0.87, 0.01, 1.0)
    assert (low, high) == (-245, 340)
    for k in (high, 334, 460):
        bounds = kmin_kmax_for_m0_mirror(np.array([[2, 0, k], [2, 2, low]]))
        modes, values = get_all_m_hansen(0.88, 2, *bounds)
        np.testing.assert_array_equal(modes, np.arange(-k, k + 1))
        assert values[0][0] == pytest.approx(values[0][-1], abs=1e-14)
    assert kmin_kmax_for_e(0.9) == (-333, 460)
    assert hansen_mod.default_k_limits() == (-460, 460)
    for bounds in ((-461, 460), (-460, 461)):
        with pytest.raises(hansen_mod.HansenRangeError, match='k'):
            get_all_m_hansen(0.9, 2, *bounds)


def _hansen_integral(e, m, modes, samples):
    """Integrate over eccentric anomaly in radians with the periodic trapezoidal rule.

    The Jacobian dM/dE = r/a changes the power of r/a from -3 to -2.
    """
    E = np.arange(-samples // 2, samples // 2) * (2 * np.pi / samples)
    M = E - e * np.sin(E)
    v = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    phase = m * v - modes[:, None] * M
    return np.mean(np.cos(phase) / ((1 - e) + 2 * e * np.sin(E / 2) ** 2) ** 2, axis=1)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_hansen_table_matches_eccentric_anomaly_integral(monkeypatch, validation_plot):
    """Compare grid nodes with Correia & Valente (2022), Eq. 49, for all five tidal orders."""
    grid = np.array([0.05, 0.74, 0.88, 0.9])
    modes = np.unique(np.r_[np.arange(-460, 461, 23), -340, -334, -2, 2, 334, 340])
    monkeypatch.setattr(hansen_mod, '_hansen_table', None)
    init_hansen_table(grid, -460, 460)
    for e in grid:
        k, values = get_all_m_hansen(e, 2, -460, 460)
        reference = {}
        for m in range(-2, 3):
            expected = _hansen_integral(e, m, modes, 4096)
            coarse = _hansen_integral(e, m, modes, 2048)
            np.testing.assert_allclose(coarse, expected, atol=1e-12, rtol=0)
            if m == 2:
                assert np.max(np.abs(expected - expected[::-1])) > 1e-2
            np.testing.assert_allclose(values[m][modes + 460], expected, atol=1e-12, rtol=0)
            reference[m] = expected
        if e == grid[2]:
            plotted_values, plotted_reference = values, reference

    def figure():
        """Show the zonal and sectoral harmonics at eccentricity 0.88."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4), layout='constrained')
        for m in (0, 2):
            (line,) = ax.plot(k, plotted_values[m], label=f'm = {m}')
            ax.plot(modes, plotted_reference[m], 'o', mfc='none', color=line.get_color())
        ax.set_xlim(-120, 200)
        ax.set_xlabel('Harmonic index k')
        ax.set_ylabel('Hansen coefficient')
        legend = ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2)
        fig.canvas.draw()
        assert legend.get_window_extent().y0 > ax.get_window_extent().y1
        return fig

    validation_plot(figure, 'orbit_hansen_integral')


@pytest.mark.physics_invariant
def test_evection_forecast_spans_the_high_eccentricity_spectrum(monkeypatch):
    """Exercise the real high nodes and both signed ends of the spectrum."""
    select = hansen_mod._select_k_range
    monkeypatch.setattr(hansen_mod, '_k_range_table', None)
    monkeypatch.setattr(
        hansen_mod, '_select_k_range', lambda e, **kw: select(e, **kw) if e >= 0.9 else (-4, 6)
    )
    assert kmin_kmax_for_e(0.9) == (-333, 460)
    assert kmin_kmax_for_e(0.92) == (-485, 664)
    assert padded_k_range_for_evection(0.89, 0.2, 1) == (-1062, 1432)
    assert padded_k_range_for_evection(0.89, 0.2, 1, e_cap=0.92) == (-485, 664)
    assert hansen_mod.default_k_limits() == (-1432, 1432)
    with pytest.raises(hansen_mod.HansenEccentricityError, match='Hansen limit 0.95'):
        padded_k_range_for_evection(np.nextafter(0.95, 1), 0, 0, e_cap=0.9)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.timeout(60)
def test_hansen_extension_matches_eccentric_anomaly_integral(monkeypatch, validation_plot):
    """Use Eq. 49 at the outer nodes and test interpolation against a direct FFT."""
    monkeypatch.setattr(hansen_mod, '_hansen_table', None)
    monkeypatch.setattr(hansen_mod, '_k_range_table', None)
    monkeypatch.setattr(hansen_mod, '_FULL_GRID', np.array([0.0, 0.9, 0.92, 0.95]))
    monkeypatch.setattr(hansen_mod, '_DEFAULT_K_BOUNDARIES', hansen_mod._FULL_GRID)
    init_k_range_table()
    # Keep one full low node to compare its coefficients before and after extension.
    monkeypatch.setattr(hansen_mod, '_DEFAULT_E_GRID', np.array([0.0, 0.9]))
    init_hansen_table()
    prior = get_all_m_hansen(0.9, 2, -460, 460)[1]
    k, wide = get_all_m_hansen(0.9, 2, -461, 461)
    np.testing.assert_array_equal(k[[0, -1]], [-461, 461])
    np.testing.assert_array_equal(wide[2][1:-1], prior[2])
    modes = np.array(
        [-1432, -1062, -592, -485, -258, -40, -2, 0, 2, 40, 258, 485, 592, 664, 1062, 1432]
    )
    outer_nodes = (0.92, 0.95)
    for e in outer_nodes:
        k, values = get_all_m_hansen(e, 2, -1432, 1432)
        for m, coefficients in values.items():
            direct = _hansen_integral(e, m, modes, 32768)
            coarse = _hansen_integral(e, m, modes, 16384)
            np.testing.assert_allclose(coarse, direct, atol=1e-12, rtol=0)
            np.testing.assert_allclose(coefficients[modes - k[0]], direct, atol=1e-12, rtol=0)
            if e == outer_nodes[-1] and m == 2:
                peak_curve, integral = coefficients, direct
    grid = hansen_mod._hansen_table.e_grid
    midpoints, fractions = [], []
    for mid in (grid[1:] + grid[:-1]) / 2:
        if mid <= 0.9:
            continue
        _, interpolated = get_all_m_hansen(mid, 2, -1432, 1432)
        reference = np.array([hansen_fft(-3, m, mid, -1432, 1432)[1] for m in range(-2, 3)])
        difference = np.array([interpolated[m] for m in range(-2, 3)]) - reference
        midpoints.append(mid)
        fractions.append(np.max(abs(difference)) / np.max(abs(reference)))
    assert len(midpoints) == len(hansen_mod._EXTENSION) and max(fractions) < 4e-5
    for m, old in prior.items():
        np.testing.assert_array_equal(get_all_m_hansen(0.9, 2, -460, 460)[1][m], old)
    with pytest.raises(hansen_mod.HansenEccentricityError, match='Hansen limit 0.95'):
        get_all_m_hansen(np.nextafter(0.95, 1), 2, 0, 0)

    def figure():
        """Compare coefficients with quadrature and show the interpolation error."""
        import matplotlib.pyplot as plt

        fig, (left, right) = plt.subplots(1, 2, figsize=(7, 3.2), layout='constrained')
        (line,) = left.plot(k, peak_curve)
        left.plot(modes, integral, 'o', mfc='none', color=line.get_color())
        left.set_xlabel('Harmonic index k')
        left.set_ylabel('Hansen coefficient (m = 2)')
        right.plot(midpoints, np.array(fractions) * 1e6)
        right.set_xlabel('Eccentricity')
        right.set_ylabel('Midpoint error (ppm of peak)')
        right.set_ylim(bottom=0)
        return fig

    validation_plot(figure, 'orbit_hansen_errors')


def test_order_two_sets_independent_harmonic_bounds(monkeypatch):
    """Neither end of the asymmetric spectrum can supply the other by reflection."""

    def spectrum(n, m, e, minimum=0):
        """Give order two a wider range on each side than order zero."""
        return np.array([-49, 0, 73]), np.array([m, 1, m], dtype=float)

    monkeypatch.setattr(hansen_mod, '_resolved_spectrum', spectrum)
    assert _select_k_range(0.95) == (-51, 75)
    assert _select_k_range(0.95, pad=0) == (-49, 73)


def test_custom_harmonic_grid_limits_implicit_table(monkeypatch):
    """A custom range cannot silently serve a wider eccentricity interval."""
    monkeypatch.setattr(hansen_mod, '_k_range_table', None)
    monkeypatch.setattr(hansen_mod, '_hansen_table', None)
    init_k_range_table(np.array([0.0, 0.1]))
    init_hansen_table()
    with pytest.raises(hansen_mod.HansenEccentricityError, match='0.1'):
        get_all_m_hansen(0.2, 2, -1, 1)
    assert not hansen_mod._hansen_table.expandable


def test_bracketed_kepler_returns_a_finite_wrapped_angle():
    """The upper endpoint of a full revolution maps to zero."""
    assert kepler_newton(-1e-25, 0.95) == 0
    with pytest.raises(ValueError, match='anomaly'):
        kepler_newton(np.nan, 0.95)
    with pytest.raises(ValueError, match='anomaly'):
        kepler_newton(np.nan, 0.9)


@pytest.mark.parametrize('bad', [-0.001, 1.0, np.nan, np.inf])
def test_invalid_elliptic_orbit(bad):
    """Only finite elliptic eccentricities define the Fourier spectrum."""
    with pytest.raises(ValueError, match='eccentricity'):
        kepler_newton(0.0, bad)
    with pytest.raises(ValueError, match='eccentricity'):
        hansen_fft(-3, 2, bad, -2, 4)
    with pytest.raises(ValueError, match='eccentricity'):
        hansen_mod._resolved_spectrum(-3, 2, bad)


def test_single_eccentricity_grid(monkeypatch):
    """Use one custom node only at its own eccentricity."""
    monkeypatch.setattr(hansen_mod, '_hansen_table', None)
    init_hansen_table(np.array([0.5]), -4, 4)
    k, values = get_all_m_hansen(0.5, 2, -2, 3)
    np.testing.assert_array_equal(k, np.arange(-2, 4))
    np.testing.assert_allclose(values[2], hansen_fft(-3, 2, 0.5, -4, 4)[1][2:8])
    with pytest.raises(hansen_mod.HansenEccentricityError):
        get_all_m_hansen(0.49, 2, -2, 3)


def test_response_across_custom_hansen_interval(monkeypatch):
    """The order-zero mirror cannot set the negative limit for order two."""
    monkeypatch.setattr(hansen_mod, '_k_range_table', None)
    init_k_range_table(np.array([0.89, 0.905]))
    modes = np.array([(2, 0, k) for k in range(365)] + [(2, 2, k) for k in range(-189, 501)])
    assert hansen_mod.response_covers(0.902, modes, [0, 2])
    assert not hansen_mod.response_covers(0.902, modes[:-1], [0, 2])
    modes[modes[:, 2] == -189, 0] = 3
    assert not hansen_mod.response_covers(0.902, modes, [0, 2])


@pytest.mark.parametrize('builder', [init_k_range_table, init_hansen_table])
def test_invalid_hansen_grid(builder, monkeypatch):
    """Interpolation requires at least one node and strictly increasing eccentricities."""
    monkeypatch.setattr(hansen_mod, '_k_range_table', None)
    monkeypatch.setattr(hansen_mod, '_hansen_table', None)
    for grid in ([], [0.4, 0.3], [0.8, 0.8], [np.nan]):
        with pytest.raises(ValueError, match='grid'):
            builder(np.array(grid))
    assert hansen_mod._hansen_table is None
    assert hansen_mod._k_range_table is None


def test_explicit_modes_keep_custom_eccentricity_grid(monkeypatch):
    """The harmonic window does not widen a custom grid in eccentricity."""
    monkeypatch.setattr(hansen_mod, '_k_range_table', None)
    monkeypatch.setattr(hansen_mod, '_hansen_table', None)
    init_k_range_table(np.array([0.0, 0.1]))
    init_hansen_table(kmin=-4, kmax=4)
    with pytest.raises(hansen_mod.HansenEccentricityError, match='0.1'):
        get_all_m_hansen(0.2, 2, -1, 1)
    np.testing.assert_array_equal(hansen_mod._hansen_table.e_grid, [0.0, 0.1])


def test_invalid_hansen_interval(monkeypatch):
    """An empty harmonic table or a node beyond the supported limit cannot be installed."""
    monkeypatch.setattr(hansen_mod, '_hansen_table', None)
    for grid, low, high in [([0.0, 0.1], 1, 0), ([0.0, np.nextafter(0.95, 1)], 0, 1)]:
        with pytest.raises(ValueError, match='Hansen'):
            init_hansen_table(np.array(grid), low, high)
        assert hansen_mod._hansen_table is None


def test_hansen_brackets_keep_separate_response_checks(monkeypatch):
    """A successful check at one node cannot cover a wider interval or another body."""
    monkeypatch.setattr(hansen_mod, '_k_range_table', None)
    init_k_range_table(np.array([0.92, 0.95]))
    modes = np.array([(2, 2, k) for k in range(-258, 665)])
    checked = set()
    assert hansen_mod.response_covers(0.92, modes, [2], checked)
    assert checked == {(0, 0)}
    assert hansen_mod.response_covers(0.92, modes, [2], checked)
    assert not hansen_mod.response_covers(0.93, modes, [2], checked)
    assert not hansen_mod.response_covers(0.92, modes[:-1], [2], set())
    assert not hansen_mod.response_covers(0.92, modes.astype(float) + [0, 0, 0.5], [2])


@pytest.mark.physics_invariant
def test_harmonic_search_at_eccentricity_threshold():
    """At 0.9 the fixed search interval and Newton iteration still apply."""
    h = hansen_mod
    with (
        patch.object(h, '_bracketed_kepler', wraps=h._bracketed_kepler) as bisect,
        patch.object(h, '_resolved_spectrum', wraps=h._resolved_spectrum) as resolve,
    ):
        assert h._select_k_range(0.9, k_search_max=50) == (-52, 52)
    assert not bisect.called and not resolve.called


@pytest.mark.physics_invariant
@pytest.mark.parametrize('eccentricity, max_transforms', [(0.93, 2), (0.95, 1)])
def test_periapsis_spectrum_energy(eccentricity, max_transforms):
    """Resolve the order-two tail with one transform at the upper limit."""
    with patch.object(hansen_mod, 'fft', wraps=hansen_mod.fft) as transform:
        k, x = hansen_mod._resolved_spectrum(-3, 2, eccentricity)
    energy = abs(x) ** 2
    assert energy[abs(k) > len(k) // 4].sum() <= 1e-13 * energy.sum()
    assert len(k) <= 8192
    assert 1 <= transform.call_count <= max_transforms


@pytest.mark.physics_invariant
@pytest.mark.parametrize('perturber', ['star', 'satellite'])
def test_tidal_response_orders_at_hansen_limit(monkeypatch, perturber):
    """At the Hansen limit only Obliqua needs every configured order, for either orbit."""
    monkeypatch.setattr(hansen_mod, '_k_range_table', None)
    monkeypatch.setattr(hansen_mod, '_hansen_table', None)
    grid = np.array([0.94, 0.95])
    init_k_range_table(grid)
    init_hansen_table(grid, -1062, 1062)
    modes = np.array([(2, 0, k) for k in range(1063)])

    def covered(module, orders):
        """Try an order-zero spectrum at e = 0.95."""
        orbit = SimpleNamespace(
            module=module, perturber=perturber, obliqua=SimpleNamespace(m=orders)
        )
        try:
            k, coefficients = hansen_mod.hansen_for_response(
                0.95, -1062, 1062, [(modes, set())], orbit
            )
        except hansen_mod.HansenResponseError:
            return False
        # A covered response returns the full window of every order.
        assert (k[0], k[-1]) == (-1062, 1062)
        assert set(coefficients) == {-2, -1, 0, 1, 2}
        return True

    assert not covered('obliqua', [0, 2])
    assert covered('obliqua', [0])
    assert covered('lovepy', [0, 2])
    # At e = 0.9 the check does not apply, so a missing order two passes.
    orbit = SimpleNamespace(module='obliqua', obliqua=SimpleNamespace(m=[0, 2]))
    hansen_mod.check_tidal_response(0.9, [(modes, set())], orbit)
