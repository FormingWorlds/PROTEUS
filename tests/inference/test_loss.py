"""
Unit tests for the fit quality of simulated observables in ``src/proteus/inference/loss.py``.

Covers ``log_warp``, the comparison space of each observable, the chi-squared, correlated,
Student-t and Huber losses, upper limits, ``observable_row`` and ``validate_sigma``.
"""

from __future__ import annotations

import copy
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('botorch')
pytest.importorskip('gpytorch')
pytest.importorskip('hypothesis')

from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

import proteus.inference.loss as loss_mod  # noqa: E402
from proteus.inference.correlation import CorrelationWhitener  # noqa: E402
from proteus.inference.inference import validate_objective  # noqa: E402
from proteus.inference.objective import BAD_OBJ_VALUE  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _chi2(sim, tru, sigma, correlation=None):
    """Chi-squared from `eval_obj`, undoing its -log10 warp (exact while chi2 >> 1e-10)."""
    whitener = None if correlation is None else CorrelationWhitener(list(tru), correlation)
    return 10 ** (-loss_mod.eval_obj(sim, tru, sigma, whitener).item())


def _deviance(sim, tru, sigma, loss):
    """Invert `log_warp` to recover the `loss` sum that `eval_obj` minimises."""
    return 10 ** (-loss_mod.eval_obj(sim, tru, sigma, None, loss).item())


def _correlated_deviance(sim, tru, sigma, correlation, loss):
    """The `loss` sum of `eval_obj` with the observables correlated as in `correlation`."""
    whitener = CorrelationWhitener(list(tru), correlation)
    return 10 ** (-loss_mod.eval_obj(sim, tru, sigma, whitener, loss).item())


def test_log_warp_monotonic_decreasing_in_squared_distance():
    """``log_warp(sq_dist)`` returns -log10(sq_dist + 1e-10): values
    closer to the target (sq_dist near 0) score higher than distant
    ones. Discrimination: a regression that flipped the sign would
    invert the ranking; a regression that dropped the offset 1e-10
    would diverge at sq_dist=0.
    """
    near = torch.tensor([1e-4], dtype=torch.double)
    far = torch.tensor([1.0], dtype=torch.double)
    score_near = loss_mod.log_warp(near)
    score_far = loss_mod.log_warp(far)
    # Closer (smaller sq_dist) -> larger score
    assert score_near.item() > score_far.item()
    # Scale guards: -log10(1e-4) ~ 4, -log10(1.0) ~ 0
    assert 3 < score_near.item() < 5
    assert -0.5 < score_far.item() < 0.5


def test_log_warp_finite_at_exact_zero():
    """``log_warp(0.0)`` does not diverge: the 1e-10 offset guarantees
    finite output. Discrimination: a regression that removed the offset
    would emit -inf, which would NaN-poison downstream BO maths.
    """
    val = loss_mod.log_warp(torch.tensor([0.0], dtype=torch.double))
    assert torch.isfinite(val).all()
    # Expected ~ -log10(1e-10) = 10
    assert 9 < val.item() < 11


@pytest.mark.physics_invariant
def test_eval_obj_mixes_log_and_linear_variables():
    """Without sigma, a pressure and an element ratio enter as ln(sim/true) and a radius as
    sim/true - 1, and the result is ``-log10(sum_sq + 1e-10)``."""
    sim = {'P_surf': 1e-6, 'R_obs': 2.0, 'C/O_atm': 0.25}
    tru = {'P_surf': 1e-5, 'R_obs': 1.0, 'C/O_atm': 0.5}

    chi2 = _chi2(sim, tru, None)

    # ln(0.1)^2 + 1^2 + ln(0.5)^2
    assert chi2 == pytest.approx(5.301898 + 1.0 + 0.480453, rel=1e-6)
    # Wrong forms: the ratio of two log10 values (0.04 for the pressure), plain ratios (0.81)
    assert abs(chi2 - (0.04 + 1.0 + 0.25)) > 1.0
    assert abs(chi2 - (0.81 + 1.0 + 0.25)) > 1.0
    assert loss_mod.eval_obj(sim, tru).shape == (1, 1)
    # An exact match gives -log10(1e-10) = 10
    assert loss_mod.eval_obj(sim, sim).item() == pytest.approx(10.0, rel=1e-6)


def test_eval_obj_divides_by_the_target_or_eps_clip_at_zero():
    """A linear target gives (sim - true) / |true| however small it is. A target of 0, which
    only a direct call can pass, is divided by EPS_CLIP and gives a finite score."""
    for tru in (1e-12, -1e-12):
        assert _chi2({'R_obs': 2.0 * tru}, {'R_obs': tru}, None) == pytest.approx(1.0, rel=1e-9)
    # A denominator of 1e-10 would give 1e-4 for the targets above
    assert _chi2({'R_obs': 1e-10}, {'R_obs': 0.0}, None) == pytest.approx(1.0, rel=1e-9)
    assert loss_mod.eval_obj({'R_obs': 0.0}, {'R_obs': 0.0}).item() == pytest.approx(10.0)


@pytest.mark.physics_invariant
def test_eval_obj_sigma_matched_by_key_not_order(monkeypatch):
    """With ``sigma``, each residual is divided by the uncertainty of the
    same observable, looked up by name, so a ``sigma`` dict listed in a
    different order than the observables gives the same chi-squared.
    A missing entry is rejected rather than silently misaligned.
    """
    monkeypatch.setattr(loss_mod, 'variable_is_logarithmic', lambda key: False)

    sim = {'R_obs': 7.0e6, 'T_obs': 450.0}
    tru = {'R_obs': 6.0e6, 'T_obs': 400.0}
    # Listed in the reverse order of `sim`. The two sigmas differ by 2e4, so
    # pairing them by position instead of by name changes the result.
    sigma = {'T_obs': 25.0, 'R_obs': 5.0e5}

    value = loss_mod.eval_obj(sim, tru, sigma)

    # (1e6 / 5e5)^2 + (50 / 25)^2 = 4 + 4 = 8
    expected_sq = 8.0
    assert value.item() == pytest.approx(-math.log10(expected_sq + 1e-10))
    # Order guard: pairing by position gives (1e6/25)^2 + (50/5e5)^2 = 1.6e9,
    # an objective about 8.3 lower.
    wrong_sq = (1.0e6 / 25.0) ** 2 + (50.0 / 5.0e5) ** 2
    assert abs(value.item() + math.log10(wrong_sq)) > 5.0
    # Relative-error guard: the default objective gives (1/6)^2 + (1/8)^2,
    # which differs from the chi-squared result.
    assert abs(value.item() - loss_mod.eval_obj(sim, tru).item()) > 1.0

    # Limit input: sim == tru gives zero chi-squared, hence -log10(1e-10) = 10.
    assert loss_mod.eval_obj(tru, tru, sigma).item() == pytest.approx(10.0, rel=1e-6)

    # Error contract: an observable without a sigma is named in the error.
    with pytest.raises(KeyError, match='T_obs'):
        loss_mod.eval_obj(sim, tru, {'R_obs': 5.0e5})


@pytest.mark.physics_invariant
def test_eval_obj_sigma_converted_to_dex_for_log_observables():
    """For an observable compared in log space, ``sigma`` is given in the
    observable's own units and converted to dex as sigma / (x ln 10). A
    model one sigma above the target then scores chi-squared of about one,
    as it does for a linear observable.
    """
    # atm_kg_per_mol is log-scaled, R_obs linear (utils.coupler).
    tru = {'atm_kg_per_mol': 0.02, 'R_obs': 6.0e6}
    sigma = {'atm_kg_per_mol': 0.002, 'R_obs': 1.0e5}
    # A factor-of-two miss on the log observable, sim exact on the linear one,
    # so the log term is the whole chi-squared.
    sim = {'atm_kg_per_mol': 0.04, 'R_obs': 6.0e6}

    value = loss_mod.eval_obj(sim, tru, sigma)

    sig_dex = 0.002 / (0.02 * math.log(10.0))
    expected_sq = (math.log10(2.0) / sig_dex) ** 2  # ~48.0
    assert value.item() == pytest.approx(-math.log10(expected_sq + 1e-10), rel=1e-9)
    # Unit guard: using sigma unconverted (as if already in dex) gives
    # (0.301 / 0.002)^2 ~ 2.3e4, an objective ~2.7 lower.
    wrong_raw = (math.log10(2.0) / 0.002) ** 2
    assert abs(value.item() + math.log10(wrong_raw)) > 2.0
    # Space guard: a linear comparison gives (0.02 / 0.002)^2 = 100, ~0.3 lower.
    wrong_lin = (0.02 / 0.002) ** 2
    assert abs(value.item() + math.log10(wrong_lin)) > 0.2

    # Small-sigma limit, where the first-order conversion is accurate: one
    # sigma above the target on each observable gives chi-squared of 2.
    small = {'atm_kg_per_mol': 2.0e-5, 'R_obs': 1.0e5}
    one_up = {k: tru[k] + small[k] for k in tru}
    chi2 = 10 ** (-loss_mod.eval_obj(one_up, tru, small).item())
    # Exact for R_obs; ln(1.001)/0.001 = 0.9995 for the log term, hence 2e-3 rel.
    assert chi2 == pytest.approx(2.0, rel=2e-3)
    assert chi2 < 2.0  # a symmetric dex sigma overstates the upward distance


@pytest.mark.physics_invariant
def test_eval_obj_correlation_matches_bivariate_chi_squared(monkeypatch):
    """Two correlated observables give (u1^2 - 2 rho u1 u2 + u2^2) / (1 - rho^2),
    with u = (sim - true) / sigma, whatever order they are listed in.
    """
    monkeypatch.setattr(loss_mod, 'variable_is_logarithmic', lambda key: False)
    tru = {'R_obs': 6.0e6, 'T_obs': 400.0}
    sigma = {'R_obs': 5.0e5, 'T_obs': 25.0}
    sim = {'R_obs': 7.0e6, 'T_obs': 450.0}  # u = (2, 2)
    corr = {'R_obs': {'T_obs': 0.6}}

    # (4 - 4.8 + 4) / 0.64 = 5; ignoring rho gives 8, flipping its sign 20.
    assert _chi2(sim, tru, sigma, corr) == pytest.approx(5.0, rel=1e-9)
    assert _chi2(sim, tru, sigma) == pytest.approx(8.0, rel=1e-9)
    # Residuals and pair listed in reverse order.
    sim_rev = {'T_obs': 450.0, 'R_obs': 7.0e6}
    assert _chi2(sim_rev, tru, sigma, {'T_obs': {'R_obs': 0.6}}) == pytest.approx(5.0, rel=1e-9)
    # rho = 0 reproduces the independent chi-squared.
    assert _chi2(sim, tru, sigma, {'R_obs': {'T_obs': 0.0}}) == pytest.approx(8.0, rel=1e-9)
    # A residual against the correlation, u = (2, -2), costs more: (4 + 4.8 + 4) / 0.64.
    anti = {'R_obs': 7.0e6, 'T_obs': 350.0}
    assert _chi2(anti, tru, sigma, corr) == pytest.approx(20.0, rel=1e-9)

    with pytest.raises(ValueError, match='needs sigma'):
        loss_mod.eval_obj(sim, tru, None, CorrelationWhitener(list(tru), corr))


@pytest.mark.physics_invariant
def test_eval_obj_correlation_kept_for_log_observables():
    """A log-space observable's sigma is converted to dex, its correlation used unchanged."""
    # atm_kg_per_mol is log-scaled, R_obs linear (utils.coupler).
    tru = {'atm_kg_per_mol': 0.02, 'R_obs': 6.0e6}
    sigma = {'atm_kg_per_mol': 2.0e-5, 'R_obs': 1.0e5}
    # One sigma above the target on both, so u = (1, 1) exactly.
    sim = {'atm_kg_per_mol': 0.02 * 10 ** (2.0e-5 / (0.02 * math.log(10.0))), 'R_obs': 6.1e6}

    chi2 = _chi2(sim, tru, sigma, {'atm_kg_per_mol': {'R_obs': -0.5}})

    assert chi2 == pytest.approx((1 + 1 + 1) / (1 - 0.25), rel=1e-9)  # 4
    assert abs(chi2 - 2.0) > 0.5  # rho ignored


@pytest.mark.physics_invariant
def test_eval_obj_student_t_matches_closed_form_and_tends_to_chi_squared(monkeypatch):
    """Each residual u adds (nu + 1) ln(1 + u^2 / nu); as nu grows this tends to u^2."""
    monkeypatch.setattr(loss_mod, 'variable_is_logarithmic', lambda key: False)
    tru = {'R_obs': 6.0e6, 'T_obs': 400.0}
    sigma = {'R_obs': 5.0e5, 'T_obs': 25.0}
    sim = {'R_obs': 7.0e6, 'T_obs': 400.0}  # u = (2, 0)

    # 4 ln(7/3) = 3.389; the Gaussian chi-squared is 4.
    expected = 4.0 * math.log(7.0 / 3.0)
    assert _deviance(sim, tru, sigma, ('student-t', 3.0)) == pytest.approx(expected, rel=1e-9)
    assert abs(expected - 4.0) > 0.5
    # Without the (nu + 1) factor the sum would be ln(7/3) = 0.85.
    assert abs(expected - math.log(7.0 / 3.0)) > 2.0
    assert _deviance(sim, tru, sigma, ('student-t', 1.0e8)) == pytest.approx(4.0, rel=1e-6)


@pytest.mark.physics_invariant
def test_eval_obj_student_t_prefers_one_outlier_over_a_spread_misfit(monkeypatch):
    """u = (10, 0, 0) loses to u = (3, 3, 3) under chi-squared (100 vs 27) and wins
    under Student-t with nu = 3 (4 ln(103/3) = 14.1 vs 12 ln 4 = 16.6).
    """
    monkeypatch.setattr(loss_mod, 'variable_is_logarithmic', lambda key: False)
    tru = {'R_obs': 0.0, 'T_obs': 0.0, 'g_obs': 0.0}
    sigma = {'R_obs': 1.0, 'T_obs': 1.0, 'g_obs': 1.0}
    outlier = {'R_obs': 10.0, 'T_obs': 0.0, 'g_obs': 0.0}
    spread = {'R_obs': 3.0, 'T_obs': 3.0, 'g_obs': 3.0}

    def J(sim, loss):
        return loss_mod.eval_obj(sim, tru, sigma, None, loss).item()

    assert J(spread, None) > J(outlier, None)
    assert J(outlier, ('student-t', 3.0)) > J(spread, ('student-t', 3.0))
    assert _deviance(outlier, tru, sigma, ('student-t', 3.0)) == pytest.approx(
        4.0 * math.log(103.0 / 3.0), rel=1e-9
    )
    assert _deviance(spread, tru, sigma, ('student-t', 3.0)) == pytest.approx(
        12.0 * math.log(4.0), rel=1e-9
    )


@pytest.mark.parametrize('loss', [('student-t', 4.0), ('huber', 1.345)])
def test_eval_obj_robust_loss_needs_sigma_and_accepts_a_whitener(loss):
    """Student-t and Huber errors are scaled by sigma, so a missing sigma raises. A whitener
    with no correlations is accepted and leaves the robust objective exactly as without one.
    """
    tru, sim = {'R_obs': 6.0e6, 'T_obs': 400.0}, {'R_obs': 7.0e6, 'T_obs': 450.0}
    sigma = {'R_obs': 5.0e5, 'T_obs': 25.0}

    with pytest.raises(ValueError, match=f'objective {loss[0]!r} needs sigma'):
        loss_mod.eval_obj(sim, tru, None, None, loss)
    identity = CorrelationWhitener(list(tru), {})
    assert loss_mod.eval_obj(sim, tru, sigma, identity, loss).item() == pytest.approx(
        loss_mod.eval_obj(sim, tru, sigma, None, loss).item(), rel=1e-12
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('loss', [('huber', 1.0e6), ('student-t', 1.0e9)])
def test_eval_obj_correlated_robust_loss_tends_to_correlated_chi_squared(monkeypatch, loss):
    """With a huge Huber k or Student-t nu the loss is u^2 on the whitened residuals, so the
    sum is the correlated chi-squared u^T R^-1 u: 4 for u = (1, 1) and rho = -0.5, where the
    loss on the raw residuals (correlation dropped) gives 2.
    """
    monkeypatch.setattr(loss_mod, 'variable_is_logarithmic', lambda key: False)
    tru, sigma = {'R_obs': 0.0, 'T_obs': 0.0}, {'R_obs': 1.0, 'T_obs': 1.0}
    sim = {'R_obs': 1.0, 'T_obs': 1.0}

    dev = _correlated_deviance(sim, tru, sigma, {'R_obs': {'T_obs': -0.5}}, loss)
    assert dev == pytest.approx(4.0, rel=1e-6)
    assert abs(dev - 2.0) > 1.0


@pytest.mark.physics_invariant
def test_eval_obj_correlated_huber_keeps_an_uncorrelated_outlier_linear(monkeypatch):
    """An outlier in an observable correlated with none (T) passes the whitening unchanged,
    so with k = 1 its u = 5 adds 2 k |u| - k^2 = 9, not 25 as under chi-squared. The
    correlated pair at zero residual adds nothing.
    """
    monkeypatch.setattr(loss_mod, 'variable_is_logarithmic', lambda key: False)
    tru = {'C/O_atm': 0.0, 'T_obs': 0.0, 'O/H_atm': 0.0}
    sigma = {k: 1.0 for k in tru}
    sim = {'C/O_atm': 0.0, 'T_obs': 5.0, 'O/H_atm': 0.0}
    corr = {'C/O_atm': {'O/H_atm': -0.5}}

    assert _correlated_deviance(sim, tru, sigma, corr, ('huber', 1.0)) == pytest.approx(9.0)
    assert _correlated_deviance(sim, tru, sigma, corr, None) == pytest.approx(25.0)


@pytest.mark.physics_invariant
def test_eval_obj_correlated_huber_does_not_depend_on_observable_order(monkeypatch):
    """The symmetric whitening makes the Huber sum independent of the order in which the
    observables are listed, while a Cholesky whitening of the same residuals is not.
    """
    monkeypatch.setattr(loss_mod, 'variable_is_logarithmic', lambda key: False)
    sim = {'R_obs': 2.0, 'T_obs': -0.5, 'g_obs': 1.5}
    corr = {'R_obs': {'T_obs': 0.6, 'g_obs': 0.3}}
    huber = ('huber', 1.0)
    devs, chol = [], []
    for order in (['R_obs', 'T_obs', 'g_obs'], ['g_obs', 'R_obs', 'T_obs']):
        tru = {k: 0.0 for k in order}
        sigma = {k: 1.0 for k in order}
        devs.append(_correlated_deviance(sim, tru, sigma, corr, huber))
        w = CorrelationWhitener(order, corr)
        u = torch.tensor([[sim[k] for k in order]], dtype=torch.double)
        z = torch.linalg.solve_triangular(w._chol, u.T, upper=False).T
        chol.append(loss_mod.squared_distance(z, order, None, huber).item())
    assert devs[0] == pytest.approx(devs[1], rel=1e-12)
    assert abs(chol[0] - chol[1]) > 0.05


@pytest.mark.physics_invariant
def test_eval_obj_huber_is_chi_squared_inside_k_and_linear_beyond(monkeypatch):
    """|u| <= k adds u^2; |u| > k adds 2 k |u| - k^2, so u = 2, k = 1 adds 3, not 4
    (chi-squared) nor 1.5 (Huber's rho without the factor 2 that matches chi-squared).
    """
    monkeypatch.setattr(loss_mod, 'variable_is_logarithmic', lambda key: False)
    tru = {'R_obs': 0.0, 'T_obs': 0.0}
    sigma = {'R_obs': 1.0, 'T_obs': 1.0}

    core = _deviance({'R_obs': 0.5, 'T_obs': 0.0}, tru, sigma, ('huber', 1.0))
    assert core == pytest.approx(0.25, rel=1e-9)
    tail = _deviance({'R_obs': 2.0, 'T_obs': 0.0}, tru, sigma, ('huber', 1.0))
    assert tail == pytest.approx(3.0, rel=1e-9)
    assert abs(tail - 4.0) > 0.5
    assert abs(tail - 1.5) > 0.5


@pytest.mark.physics_invariant
def test_eval_obj_huber_prefers_one_outlier_over_a_spread_misfit(monkeypatch):
    """u = (5, 0, 0) loses to u = (2.2, 2.2, 2.2) under chi-squared (25 vs 14.5) and
    wins under Huber with k = 1 (9 vs 10.2).
    """
    monkeypatch.setattr(loss_mod, 'variable_is_logarithmic', lambda key: False)
    tru = {'R_obs': 0.0, 'T_obs': 0.0, 'g_obs': 0.0}
    sigma = {'R_obs': 1.0, 'T_obs': 1.0, 'g_obs': 1.0}
    outlier = {'R_obs': 5.0, 'T_obs': 0.0, 'g_obs': 0.0}
    spread = {'R_obs': 2.2, 'T_obs': 2.2, 'g_obs': 2.2}

    def J(sim, loss):
        return loss_mod.eval_obj(sim, tru, sigma, None, loss).item()

    assert J(spread, None) > J(outlier, None)
    assert J(outlier, ('huber', 1.0)) > J(spread, ('huber', 1.0))
    assert _deviance(spread, tru, sigma, ('huber', 1.0)) == pytest.approx(10.2, rel=1e-9)


def test_eval_obj_compares_element_ratios_in_log():
    """C/O_atm is compared in log10 with and without sigma."""
    tru, sim = {'C/O_atm': 0.5}, {'C/O_atm': 0.25}

    # ln(0.25/0.5)^2; the plain relative residual 1 - 0.25/0.5 gives 0.25
    assert _chi2(sim, tru, None) == pytest.approx(math.log(2.0) ** 2, rel=1e-9)

    # Log: (log10 0.5) / (0.05 / (0.5 ln 10)) = 6.93, so chi2 = 48.0; linear would give 25.
    expected = (math.log10(2.0) * 0.5 * math.log(10.0) / 0.05) ** 2
    chi2 = _chi2(sim, tru, {'C/O_atm': 0.05})
    assert chi2 == pytest.approx(expected, rel=1e-9)
    assert abs(chi2 - 25.0) > 20.0


def test_validate_sigma_accepts_complete_table_and_rejects_bad_entries():
    """``validate_sigma`` returns the uncertainties as floats when every
    observable has one, passes None through, and refuses a table with a
    missing, unknown, non-positive or non-finite entry, or a log-scaled
    observable whose value cannot be converted to dex.
    """
    obs = {'R_obs': 6.0e6, 'atm_kg_per_mol': 0.02}

    out = loss_mod.validate_sigma(obs, {'atm_kg_per_mol': 1, 'R_obs': 1.0e5})
    assert out == {'atm_kg_per_mol': pytest.approx(1.0), 'R_obs': pytest.approx(1.0e5)}
    assert all(isinstance(v, float) for v in out.values())
    # No table selects the relative-difference objective.
    assert loss_mod.validate_sigma(obs, None) is None

    with pytest.raises(ValueError, match='atm_kg_per_mol'):
        loss_mod.validate_sigma(obs, {'R_obs': 1.0e5})
    with pytest.raises(ValueError, match='not observables.*T_obs'):
        loss_mod.validate_sigma(obs, {'R_obs': 1.0e5, 'atm_kg_per_mol': 1e-3, 'T_obs': 5})
    for bad in (0.0, -1.0e5, float('nan'), float('inf')):
        with pytest.raises(ValueError, match="sigma for 'R_obs'"):
            loss_mod.validate_sigma(obs, {'R_obs': bad, 'atm_kg_per_mol': 1e-3})
    # A zero target on a log-scaled observable has no finite dex conversion.
    with pytest.raises(ValueError, match='log space'):
        loss_mod.validate_sigma(
            {'R_obs': 6.0e6, 'atm_kg_per_mol': 0.0}, {'R_obs': 1.0e5, 'atm_kg_per_mol': 1e-3}
        )
    # The same zero on a linear observable is fine: no conversion is made.
    lin = loss_mod.validate_sigma({'R_obs': 0.0}, {'R_obs': 1.0e5})
    assert lin['R_obs'] == pytest.approx(1.0e5)


def test_validate_sigma_takes_dex_strings_for_log_compared_observables():
    """'0.1 dex' is used as exactly 0.1 dex: a simulated C/O 0.1 dex above the
    target gives chi2 = 1 (J = 0) and 0.2 dex below gives chi2 = 4. Strings that are
    not '<number> dex' are refused."""
    obs = {'R_obs': 6.0e6, 'C/O_atm': 0.33}
    out = loss_mod.validate_sigma(obs, {'R_obs': 1.0e5, 'C/O_atm': ' 0.1 dex '})
    assert out['C/O_atm'] == pytest.approx(0.1 * 0.33 * math.log(10.0))
    sim = {'R_obs': 6.0e6, 'C/O_atm': 0.33 * 10**0.1}
    J = loss_mod.eval_obj(sim, obs, sigma=out).item()
    assert J == pytest.approx(0.0, abs=1e-9)
    # Two sigma off in dex gives chi2 = 4, not 2 (a missing square) or 1 (no scaling)
    sim['C/O_atm'] = 0.33 * 10**-0.2
    J = loss_mod.eval_obj(sim, obs, sigma=out).item()
    assert J == pytest.approx(-math.log10(4.0), abs=1e-9)

    for bad in ('abc dex', '0.1 bar', '-0.1 dex', '0 dex', 'nan dex'):
        with pytest.raises(ValueError, match="sigma for 'C/O_atm'"):
            loss_mod.validate_sigma(obs, {'R_obs': 1.0e5, 'C/O_atm': bad})


@pytest.mark.physics_invariant
def test_dex_sigma_puts_a_linear_observable_in_log10():
    """T_obs with '0.1 dex' is compared in log10: 0.1 dex above the target gives chi2 = 1
    and 0.2 dex below gives chi2 = 4, where linear residuals with the same sigma give 1.26
    and 2.57. A plain sigma keeps T_obs linear, and a dex sigma needs a positive target."""
    obs = {'T_obs': 400.0, 'C/O_atm': 0.33}
    out = loss_mod.validate_sigma(obs, {'T_obs': '0.1 dex', 'C/O_atm': '0.1 dex'})
    # Only T_obs is listed: C/O_atm is compared in log10 with any sigma
    assert out.log == {'T_obs'}
    assert loss_mod.compared_in_log('T_obs', out)
    assert not loss_mod.compared_in_log('T_obs', {'T_obs': 1.0})
    sim = {'T_obs': 400.0 * 10**0.1, 'C/O_atm': 0.33}
    assert _chi2(sim, obs, out) == pytest.approx(1.0, rel=1e-9)
    sim['T_obs'] = 400.0 * 10**-0.2
    chi2 = _chi2(sim, obs, out)
    assert chi2 == pytest.approx(4.0, rel=1e-9)
    assert abs(chi2 - ((1 - 10**-0.2) / (0.1 * math.log(10.0))) ** 2) > 1.0  # linear residual

    lin = loss_mod.validate_sigma(obs, {'T_obs': 20.0, 'C/O_atm': '0.1 dex'})
    assert lin.log == frozenset() and lin['T_obs'] == pytest.approx(20.0)
    with pytest.raises(ValueError, match='log space'):
        loss_mod.validate_sigma({'T_obs': -1.0}, {'T_obs': '0.1 dex'})


def test_sigma_keeps_its_log_set_through_copies():
    """The workers get sigma through deepcopy and pickling; both keep which observables a dex
    sigma put in log10, so the workers score as the main process does."""
    out = loss_mod.validate_sigma({'g_obs': 9.8}, {'g_obs': '0.05 dex'})
    for c in (copy.deepcopy(out), pickle.loads(pickle.dumps(out))):
        assert c.log == {'g_obs'}
        assert c['g_obs'] == pytest.approx(0.05 * 9.8 * math.log(10.0), rel=1e-12)


def test_validate_sigma_warns_when_a_linear_sigma_converts_poorly_to_dex(caplog):
    """A linear sigma above 30 % of a log-compared value logs a warning that suggests
    dex; 20 %, a dex entry and a large sigma on a linear observable do not."""
    obs = {'R_obs': 6.0e6, 'C/O_atm': 0.5}
    logger = 'fwl.proteus.inference.loss'
    with caplog.at_level('WARNING', logger=logger):
        loss_mod.validate_sigma(obs, {'R_obs': 4.0e6, 'C/O_atm': 0.1})
        loss_mod.validate_sigma(obs, {'R_obs': 1.0e5, 'C/O_atm': '0.3 dex'})
    assert caplog.records == []
    with caplog.at_level('WARNING', logger=logger):
        loss_mod.validate_sigma(obs, {'R_obs': 1.0e5, 'C/O_atm': 0.2})
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 1
    assert "sigma for 'C/O_atm' is 40% of its value" in messages[0]


@pytest.mark.physics_invariant
def test_observable_row_floors_log_values_and_keeps_the_compared_space():
    """A log10-compared observable that is zero (an escaped species) or far below its target
    enters at LOG_FLOOR_DEX below the target, a non-finite one is NaN, and usable values sit in
    the space eval_obj compares them in."""
    tru = {'R_obs': 9.25e6, 'H2O_vmr': 0.3, 'P_surf': 100.0}
    floor = math.log10(0.3) - loss_mod.LOG_FLOOR_DEX
    row = loss_mod.observable_row({'R_obs': 9.0e6, 'H2O_vmr': 0.0, 'P_surf': 50.0}, tru)
    assert row.shape == (1, 3)
    # R_obs linear, P_surf in log10 (a logarithmic variable), H2O_vmr zero
    assert row[0, 0].item() == pytest.approx(9.0e6, rel=1e-12)
    assert row[0, 2].item() == pytest.approx(math.log10(50.0), rel=1e-12)
    assert row[0, 1].item() == pytest.approx(floor, rel=1e-12)
    # Not the clipped log10 that eval_obj uses for the objective itself
    assert loss_mod.observable_space({'H2O_vmr': 0.0}, tru)[0][0] == pytest.approx(-20.0)
    tiny = loss_mod.observable_row({'R_obs': 9.0e6, 'H2O_vmr': 1e-9, 'P_surf': 50.0}, tru)
    assert tiny[0, 1].item() == pytest.approx(floor, rel=1e-12)
    # Just above the floor the value is kept, so the floor only cuts off the far tail
    above = 0.3 * 10 ** (-loss_mod.LOG_FLOOR_DEX + 0.5)
    kept = loss_mod.observable_row({'R_obs': 9.0e6, 'H2O_vmr': above, 'P_surf': 50.0}, tru)
    assert kept[0, 1].item() == pytest.approx(math.log10(above), rel=1e-12)
    bad = loss_mod.observable_row({'R_obs': float('inf'), 'H2O_vmr': 0.1, 'P_surf': 1.0}, tru)
    assert math.isnan(bad[0, 0].item()) and math.isfinite(bad[0, 1].item())


@pytest.mark.physics_invariant
def test_upper_limit_term_is_the_censored_gaussian():
    """An upper limit adds -2 ln Phi(-u): 0 far below the limit, 2 ln 2 at it and about u^2 far
    above. A two-sided u^2 (100 at u = -10) or a hinge max(u, 0)^2 (0 at u = 0) both miss."""
    from scipy.stats import norm

    u = torch.tensor([[-10.0], [-1.0], [0.0], [1.0], [5.0]], dtype=torch.double)
    upper = torch.tensor([True])
    got = loss_mod.squared_distance(u, ['C/O_atm'], None, None, upper)[:, 0].numpy()
    ref = -2.0 * norm.logcdf(-u[:, 0].numpy())
    assert got == pytest.approx(ref, rel=1e-10)
    assert got[0] < 1e-20
    assert got[2] == pytest.approx(2.0 * math.log(2.0), rel=1e-12)
    assert got[4] > 25.0  # above the limit it costs at least the two-sided u^2
    # The other observables keep their loss: a two-column row adds the plain u^2 of the first
    both = loss_mod.squared_distance(
        torch.tensor([[2.0, -10.0]], dtype=torch.double),
        ['R_obs', 'C/O_atm'],
        None,
        ('huber', 1.5),
        torch.tensor([False, True]),
    )
    assert both.item() == pytest.approx(2 * 1.5 * 2.0 - 1.5**2, rel=1e-10)


def test_robust_loss_with_upper_limits_under_a_correlation():
    """With Huber, an uncorrelated limit keeps its censored term beside the whitened loss of the
    detections; a correlated limit is refused, as only chi-squared has an exact censored form."""
    from scipy.stats import norm

    names = ['R_obs', 'T_obs', 'C/O_atm']
    w = CorrelationWhitener(names, {'R_obs': {'T_obs': 0.5}})
    diff = torch.tensor([[2.0, -1.0, 0.7]], dtype=torch.double)
    upper = torch.tensor([False, False, True])
    got = loss_mod.squared_distance(diff, names, w, ('huber', 1.0), upper).item()
    z = w.whiten(names[:2] + ['C/O_atm'], diff)[0, :2]
    huber = torch.where(z.abs() <= 1.0, z**2, 2.0 * z.abs() - 1.0).sum().item()
    assert got == pytest.approx(huber - 2.0 * norm.logcdf(-0.7), rel=1e-12)
    assert got != pytest.approx(huber + 0.7**2, rel=1e-3)  # not the two-sided term

    paired = CorrelationWhitener(names, {'T_obs': {'C/O_atm': 0.5}})
    with pytest.raises(ValueError, match='no correlated upper limit'):
        loss_mod.squared_distance(diff, names, paired, ('huber', 1.0), upper)
    chi2 = loss_mod.squared_distance(diff, names, paired, None, upper).item()
    assert chi2 == pytest.approx(paired.chi_squared(names, diff, {'C/O_atm'}).item())


def test_eval_obj_scores_values_below_an_upper_limit_as_a_match():
    """With C/O an upper limit of 0.1 at 0.1 dex, any C/O well below it scores as a perfect
    match, while the same distance above the limit is a poor fit."""
    obs = {'R_obs': 7.0e6, 'C/O_atm': 0.1}
    sigma = loss_mod.validate_sigma(
        obs, {'R_obs': 1.0e5, 'C/O_atm': '0.1 dex'}, upper_limits=['C/O_atm']
    )
    assert sigma.upper == {'C/O_atm'}

    def chi2(co):
        return 10 ** -loss_mod.eval_obj({'R_obs': 7.0e6, 'C/O_atm': co}, obs, sigma).item()

    assert chi2(1e-4) < 1e-9 and chi2(1e-8) < 1e-9
    assert chi2(0.1) == pytest.approx(2.0 * math.log(2.0), rel=1e-6)
    assert chi2(0.1 * 10**0.5) > 25.0


def test_validate_sigma_checks_upper_limits():
    """upper_limits must be a list of distinct observables and needs [sigma]."""
    obs = {'R_obs': 7.0e6, 'C/O_atm': 0.1}
    sig = {'R_obs': 1.0e5, 'C/O_atm': '0.1 dex'}
    assert loss_mod.validate_sigma(obs, sig).upper == frozenset()
    for bad, match in (
        (['S/O_atm'], 'not observables'),
        ('C/O_atm', 'must be a list'),
        (['C/O_atm', 'C/O_atm'], 'twice'),
    ):
        with pytest.raises(ValueError, match=match):
            loss_mod.validate_sigma(obs, sig, upper_limits=bad)
    with pytest.raises(ValueError, match='need \\[sigma\\]'):
        loss_mod.validate_sigma(obs, None, upper_limits=['C/O_atm'])


# ---------------------------------------------------------------------------
# Score without [sigma]: ln(sim/true) for log-compared observables
# ---------------------------------------------------------------------------

PUBLISHED = (
    Path(__file__).parents[1] / 'validation/data/inference_published_runs/final_observables.csv'
)


def _ratio_of_logs(sim, tru):
    """Residual of Nicholls et al. (2026), Eq. 1, for log10 values, as their code has it."""
    log_t = math.log10(tru)
    return 1.0 - np.log10(sim) / (log_t + math.copysign(1e-10, log_t))


def _summed_square(sim, tru):
    """Sum of squared residuals of the score without sigma, one entry per row of `sim`."""
    return np.array([_chi2(dict(zip(tru, row, strict=True)), tru, None) for row in sim])


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_two_targets_of_one_pressure_give_their_geometric_mean(validation_plot):
    """Least squares of ln(sim/true) gives the geometric mean of the targets (Tofallis 2015,
    J. Oper. Res. Soc. 66, 1352, section 3.1): 10 bar for 1 and 100 bar. The ratio of two
    log10 values gives 1.0 bar, where its denominator is 0 but for the offset of 1e-10, and the
    plain ratio 1.01 bar."""
    tru = {'P_surf': 1.0, 'P_surf_clim': 100.0}
    P = np.logspace(-0.5, 2.5, 3001)  # 0.001 dex
    code = _summed_square(np.stack([P, P], axis=1), tru)
    of_logs = sum(_ratio_of_logs(P, t) ** 2 for t in tru.values())
    plain = sum((1.0 - P / t) ** 2 for t in tru.values())
    best = {
        n: P[np.argmin(sq)] for n, sq in (('code', code), ('logs', of_logs), ('plain', plain))
    }
    assert best['code'] == pytest.approx(10.0, rel=0.01)
    # 2 ln(10)^2 is left at the best value: neither target is matched
    assert code.min() == pytest.approx(2.0 * math.log(10.0) ** 2, rel=1e-6)
    assert best['logs'] == pytest.approx(1.0, abs=0.01)
    assert best['plain'] == pytest.approx(1.01, abs=0.01)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(P[::30], -np.log10(code[::30]), '-', label='ln(sim/true) (code)')
        ax.plot([best['code']], [-math.log10(code.min())], 'o', label='geometric mean')
        ax.plot(P[::30], -np.log10(plain[::30]), ':', label='plain ratio')
        ax.plot([best['logs']], [-math.log10(of_logs.min())], 's', label='best, ratio of logs')
        ax.set_xscale('log')
        ax.set_ylim(-3.0, 0.5)
        ax.set_xlabel('Simulated pressure [bar]')
        ax.set_ylabel('Score J')
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncols=2)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'inference_two_targets')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_a_miss_of_one_percent_counts_the_same_for_every_target(validation_plot):
    """ln(1 + e) = e - e^2/2 + ..., so a miss of 1 % gives the squared term 1e-4 to 1 % for
    every target, log-compared or linear. The ratio of two log10 values gives 1e-4/ln(true)^2."""
    targets = np.logspace(-6, 5, 45)
    weight = {
        k: np.array([_chi2({k: 1.01 * t}, {k: t}, None) for t in targets]) / 1e-4
        for k in ('P_surf', 'C/O_atm', 'R_obs')
    }
    # eval_obj adds 1e-10 to the sum of squares, 1e-6 of the term
    for w in weight.values():
        assert w == pytest.approx(1.0, abs=0.02)
    assert weight['P_surf'] == pytest.approx((math.log(1.01) / 0.01) ** 2, rel=1e-5)
    logs = np.array([_ratio_of_logs(1.01 * t, t) ** 2 for t in targets]) / 1e-4
    away = np.abs(np.log(targets)) > 1.5
    assert np.all(logs[away] < 0.5) and logs.max() > 1e10

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(targets, weight['P_surf'], 'o-', label='ln(sim/true) (code)')
        gap = np.where(np.abs(np.log(targets)) > 0.1, logs, np.nan)  # diverges at 1 bar
        ax.plot(targets, gap, 's--', label='ratio of log10 values')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Target pressure [bar]')
        ax.set_ylabel('Weight of a 1 % miss')
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncols=2)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'inference_miss_weight')


@pytest.mark.physics_invariant
def test_the_score_without_sigma_does_not_depend_on_the_unit():
    """Bar and Pa, and kg/mol and g/mol, give the same sum of squares; the ratio of two log10
    values changes by a factor above 1e5 for a target of 1.013 bar."""
    tru, sim = (
        {'P_surf': 1.013, 'atm_kg_per_mol': 0.029},
        {'P_surf': 1.2, 'atm_kg_per_mol': 0.02},
    )
    unit = {'P_surf': 1e5, 'atm_kg_per_mol': 1e3}
    chi2 = _chi2(*({k: v * unit[k] for k, v in d.items()} for d in (sim, tru)), None)
    assert chi2 == pytest.approx(_chi2(sim, tru, None), rel=1e-12)
    assert chi2 == pytest.approx(math.log(1.2 / 1.013) ** 2 + math.log(20 / 29) ** 2, rel=1e-8)
    logs = [_ratio_of_logs(1.2 * u, 1.013 * u) ** 2 for u in (1.0, 1e5)]
    assert logs[0] / logs[1] > 1e5


@pytest.mark.physics_invariant
def test_the_score_without_sigma_is_the_chi_squared_with_the_target_as_sigma():
    """A sigma of 1/ln(10) dex on log-compared observables and of the size of the target on
    linear ones gives the same score, negative targets included."""
    tru = {'P_surf': 92.0, 'C/O_atm': 0.87, 'T_obs': 400.0, 'F_atm': -3.0}
    sim = {'P_surf': 30.0, 'C/O_atm': 0.1, 'T_obs': 520.0, 'F_atm': 1.5}
    dex = f'{1.0 / math.log(10.0):.16g} dex'
    sigma = loss_mod.validate_sigma(
        tru, {'P_surf': dex, 'C/O_atm': dex, 'T_obs': 400.0, 'F_atm': 3.0}
    )
    chi2 = _chi2(sim, tru, sigma)
    assert _chi2(sim, tru, None) == pytest.approx(chi2, rel=1e-9)
    # ln(30/92)^2 + ln(0.1/0.87)^2 + 0.3^2 + 1.5^2
    assert chi2 == pytest.approx(1.255725 + 4.679967 + 0.09 + 2.25, rel=1e-6)


@given(st.one_of(st.booleans(), st.integers(), st.floats(), st.lists(st.text(), max_size=2)))
def test_an_objective_name_must_be_text(value):
    """Reject non-string TOML values even when Python treats them as numbers."""
    with pytest.raises(ValueError, match='objective must be one of') as error:
        validate_objective(value, {}, None)
    assert 'nicholls2026' in str(error.value)


def test_nicholls2026_compares_element_ratios_in_linear_space():
    """A C/O ratio 35 times too low has a relative error below one in Eq. 1."""
    loss = validate_objective('nicholls2026', {}, None)
    sim, target = {'C/O_atm': 1 / 35}, {'C/O_atm': 1.0}
    assert loss_mod.eval_obj(sim, target, loss=loss).item() == pytest.approx(0.02517825456746)
    assert loss_mod.eval_obj(sim, target).item() == pytest.approx(-1.10176424742602)
    with pytest.raises(ValueError, match='sigma'):
        loss_mod.eval_obj(sim, target, sigma={'C/O_atm': 0.1}, loss=loss)
    with pytest.raises(ValueError, match='nicholls2026 takes neither sigma nor correlation'):
        loss_mod.eval_obj(sim, target, whitener=object(), loss=loss)


def test_nicholls2026_requires_raw_observables():
    """The composite objective must not silently use the default C/O score."""
    from proteus.inference.composite import ObservableObjective

    target = {'C/O_atm': 1.0}
    simulated = loss_mod.observable_row({'C/O_atm': 1 / 35}, target)
    assert ObservableObjective(target)(simulated).item() == pytest.approx(-1.10176424742602)
    with pytest.raises(ValueError, match='nicholls2026 requires raw observables'):
        ObservableObjective(target, loss=loss_mod.NICHOLLS2026)(simulated)


def test_nicholls2026_regularises_the_transformed_target_away_from_zero():
    """Check the sign at 0.1 bar and the offset at 1 bar.

    A direct eval_obj call clips a zero pressure target. Study validation refuses it.
    """
    loss = validate_objective('nicholls2026', {}, None)
    below = loss_mod.eval_obj({'P_surf': 0.01}, {'P_surf': 0.1}, loss=loss)
    absent = loss_mod.eval_obj({'P_surf': 0.0}, {'P_surf': 1.0}, loss=loss)
    assert below.item() == pytest.approx(1.30288355370625e-10, abs=1e-15)
    assert absent.item() == pytest.approx(-22.6020599913323, abs=1e-12)
    clipped = loss_mod.eval_obj({'P_surf': 1e-20}, {'P_surf': 0.0}, loss=loss)
    assert clipped.item() == pytest.approx(10.0, abs=1e-12)


def test_nicholls2026_keeps_the_sign_of_a_linear_observable():
    """A net flux can be negative, so the lower bound of the logarithms must not apply to it.

    By hand from r = 1 - sim/true in W m-2: r = 1 - 150/200 = 0.25 for -150 against -200, and
    r = 1 + 50/200 = 1.25 for +50. The offset of 1e-10 on the target changes J by about 1e-12.
    """
    loss = validate_objective('nicholls2026', {}, None)
    target = {'F_atm': -200.0}
    same_sign = loss_mod.eval_obj({'F_atm': -150.0}, target, loss=loss).item()
    other_sign = loss_mod.eval_obj({'F_atm': 50.0}, target, loss=loss).item()
    assert same_sign == pytest.approx(-math.log10(0.25**2 + 1e-10), abs=1e-10)
    assert other_sign == pytest.approx(-math.log10(1.25**2 + 1e-10), abs=1e-10)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_published_runs_scored_again(validation_plot):
    """Compare 309 runs with the scores archived by Nicholls et al. (2026).

    The archive (Zenodo 10.5281/zenodo.24947951) supplies J. The double precision
    scores and the best runs with ln(sim/true) serve as regression checks.
    """
    data = pd.read_csv(PUBLISHED, comment='#', float_precision='round_trip')
    names = list(data.columns[4:])
    ranks, top = {}, {}
    for study in ('sub-neptune', 'super-earth', 'terrestrial'):
        rows = data[data['study'] == study]
        tru, rows = (
            rows.iloc[0][names].to_dict(),
            rows.iloc[1:],
        )  # the first row has the targets
        runs, stored, sim = (rows[c].to_numpy() for c in ('run', 'J', names))
        assert len(runs) == 103
        loss = validate_objective('nicholls2026', {}, None)
        published = np.array(
            [
                loss_mod.eval_obj(dict(zip(names, row, strict=True)), tru, loss=loss).item()
                for row in sim
            ]
        )
        np.testing.assert_allclose(published, stored, rtol=1e-11, atol=0)
        # The same build differs by one ulp between x86 processors on two of the runs.
        np.testing.assert_allclose(published, rows['J_reference'], rtol=0, atol=1e-15)
        new = -np.log10(_summed_square(sim, tru))
        ranks[study] = [np.argsort(np.argsort(-J)) + 1 for J in (published, new)]
        top[study] = (runs[np.argmax(published)], runs[np.argmax(new)])
    assert top == {
        'sub-neptune': ('w_4/i_19', 'w_4/i_19'),
        'super-earth': ('w_0/i_14', 'w_3/i_19'),
        'terrestrial': ('w_4/i_13', 'w_4/i_13'),
    }

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([1, 103], [1, 103], '-', lw=1, label='same rank')
        for mark, (study, (old, new)) in zip('osd', ranks.items(), strict=True):
            shown = np.minimum(old, new) <= 20
            (line,) = ax.plot(old[shown], new[shown], mark, ms=4, label=study)
            ax.plot(old[new == 1], [1], mark, mfc='none', ms=12, color=line.get_color())
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Rank with the archived score')
        ax.set_ylabel('Rank with ln(sim/true)')
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncols=2)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'inference_published_runs')


@pytest.mark.physics_invariant
def test_a_lost_atmosphere_scores_below_a_thin_one_and_above_a_failed_run():
    """Zero pressure, molecular weight and element ratio (a planet without atmosphere) give a
    finite score, below that of a run 1000 times off in each and above BAD_OBJ_VALUE; the
    observable GPs take the zeros at LOG_FLOOR_DEX below the target. A missing value (NaN)
    gives NaN, which no GP takes."""
    tru = {'R_obs': 6.4e6, 'P_surf': 1.013, 'atm_kg_per_mol': 0.029, 'O/H_atm': 8.0}
    lost = {'R_obs': 6.4e6, 'P_surf': 0.0, 'atm_kg_per_mol': 0.0, 'O/H_atm': 0.0}
    far = {k: v if k == 'R_obs' else 1e-3 * v for k, v in tru.items()}
    J_lost, J_far = (loss_mod.eval_obj(s, tru).item() for s in (lost, far))
    # ln(1e-20/true)^2 summed over the 3 zeros
    expected = sum(math.log(1e-20 / tru[k]) ** 2 for k in list(tru)[1:])
    assert J_lost == pytest.approx(-math.log10(expected), rel=1e-9)
    assert BAD_OBJ_VALUE < J_lost < J_far - 1.0
    row = loss_mod.observable_row(lost, tru)
    floors = [math.log10(tru[k]) - loss_mod.LOG_FLOOR_DEX for k in list(tru)[1:]]
    assert row[0, 1:].tolist() == pytest.approx(floors, rel=1e-12)

    missing = dict(tru, P_surf=float('nan'))
    assert math.isnan(loss_mod.eval_obj(missing, tru).item())
    assert math.isnan(loss_mod.observable_row(missing, tru)[0, 1].item())


@pytest.mark.parametrize('name', ['P_surf', 'H2O_vmr', 'atm_kg_per_mol', 'C/O_atm', 'R_obs'])
def test_targets_without_sigma_must_allow_a_relative_difference(name):
    """Without [sigma], a target of 0 or below LOG_CLIP in size is refused, and so is a negative one
    of an observable compared in log10; other linear targets are kept. The message names the
    observable."""
    log_space = name != 'R_obs'
    with pytest.raises(ValueError, match=f"'{name}'.*(positive|\\[sigma\\])") as exc:
        loss_mod.validate_sigma({name: 0.0}, None)
    assert 'ln(' not in str(exc.value)
    if log_space:
        assert 'default objective' not in str(exc.value)
        assert str(exc.value).count('[sigma]') == 1
        with pytest.raises(ValueError, match='positive when a sigma is given'):
            loss_mod.validate_sigma({name: 0.0}, {name: 1.0})
        for bad in (-2.0, 1e-25):
            with pytest.raises(ValueError, match=f"'{name}'.*positive"):
                loss_mod.validate_sigma({name: bad}, None)
    else:
        assert 'default objective' in str(exc.value)
        assert loss_mod.validate_sigma({name: 0.0}, {name: 1.0})[name] == pytest.approx(1.0)
        assert loss_mod.validate_sigma({name: -2.0}, None) is None
        assert loss_mod.validate_sigma({name: 1e-12}, None) is None
        with pytest.raises(ValueError, match=f"'{name}'.*sigma"):
            loss_mod.validate_sigma({name: -1e-25}, None)
    assert loss_mod.validate_sigma({name: 0.5}, None) is None


@pytest.mark.parametrize(
    ('name', 'message'),
    [('P_surf', 'be positive and at least 1e-20'), ('R_obs', 'have magnitude at least 1e-20')],
    ids=['logarithmic', 'linear'],
)
def test_the_smallest_target_without_sigma_is_1e_20(name, message):
    """A target of exactly 1e-20 is accepted and 9e-21 is refused. The message tells the two
    checks apart: the one on the magnitude alone would also refuse 9e-21 bar."""
    assert loss_mod.validate_sigma({name: 1e-20}, None) is None
    with pytest.raises(ValueError, match=f"'{name}' must {message}.*got 9e-21"):
        loss_mod.validate_sigma({name: 9e-21}, None)


@pytest.mark.parametrize('sigma', [None, {'P_surf': 0.1}], ids=['relative', 'chi2'])
@pytest.mark.parametrize(
    'bad',
    [True, 'x', None, [1.0], float('nan'), float('inf'), 10**400],
    ids=['true', 'text', 'none', 'list', 'nan', 'inf', 'huge_integer'],
)
def test_a_target_must_be_a_finite_number(bad, sigma):
    """A TOML true, a string, a list, NaN, inf or an integer above the largest float as a target
    stops the study at start, and so does an empty table."""
    with pytest.raises(ValueError, match="of 'P_surf' must be a finite number"):
        loss_mod.validate_sigma({'P_surf': bad}, sigma)
    with pytest.raises(ValueError, match='at least one observable'):
        loss_mod.validate_sigma({}, sigma)
    # An integer from TOML is a number
    assert not loss_mod.validate_sigma({'P_surf': 1}, None)


positive = st.floats(1e-15, 1e15)


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None)
@given(sim=positive, tru=positive, scale=st.floats(1e-4, 1e4))
def test_the_log_ratio_is_symmetric_and_free_of_the_unit(sim, tru, scale):
    """For any positive pair, the term of a log-compared observable is ln(sim/true)^2, the same
    for (true, sim) and after a change of the unit by any factor."""
    J = loss_mod.eval_obj({'P_surf': sim}, {'P_surf': tru}).item()
    assert J == pytest.approx(-math.log10(math.log(sim / tru) ** 2 + 1e-10), abs=1e-6)
    for s, t in ((tru, sim), (sim * scale, tru * scale)):
        assert loss_mod.eval_obj({'P_surf': s}, {'P_surf': t}).item() == pytest.approx(
            J, abs=1e-6
        )


@settings(max_examples=200, deadline=None)
@given(
    name=st.sampled_from(['P_surf', 'C/O_atm', 'T_obs']),
    target=st.one_of(st.floats(), st.booleans(), st.integers(), st.none(), st.text(max_size=3)),
    sim=st.floats(0.0, 1e12),
)
@example(name='P_surf', target=sys.float_info.max, sim=0.0)
@example(name='P_surf', target=sys.float_info.max, sim=sys.float_info.max)
@example(name='T_obs', target=10**400, sim=1.0)
def test_every_target_is_refused_or_gives_a_finite_score(name, target, sim):
    """Over all types and values of a target, the study is refused at start or every simulated
    value from 0 up gives a finite score."""
    try:
        loss_mod.validate_sigma({name: target}, None)
    except ValueError as err:
        assert name in str(err)
        return
    assert math.isfinite(loss_mod.eval_obj({name: sim}, {name: target}).item())
    assert target != 0 and (name == 'T_obs' or target > 0)
