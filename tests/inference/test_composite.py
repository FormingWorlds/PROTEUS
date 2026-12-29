"""
Unit tests for ``src/proteus/inference/composite.py``: the optimisation with one GP per
observable.

Checks that the objective of the observables reproduces eval_obj in every objective form,
that each observable GP leaves out unscored runs and its own unusable values, that the
acquisition through the objective ranks the target above a poor fit, and the config checks.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('botorch')
pytest.importorskip('gpytorch')

import proteus.inference.composite as comp  # noqa: E402
from proteus.inference.correlation import CorrelationWhitener  # noqa: E402
from proteus.inference.loss import Sigma, eval_obj, observable_row  # noqa: E402
from proteus.inference.objective import BAD_OBJ_VALUE  # noqa: E402
from proteus.inference.utils import ACQFS  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# o3 is compared in log10 because its sigma was given in dex
TARGET = {'o1': 1.4, 'o2': -0.3, 'o3': 250.0}
SIGMA = Sigma({'o1': 0.02, 'o2': 0.05, 'o3': 0.1 * 250.0 * math.log(10)}, log=['o3'])


def _observables(u):
    """Smooth observables of points u in [0, 1]^2, equal to TARGET at (0.4, 0.6)."""
    u = np.atleast_2d(u)
    return {
        'o1': 1.0 + u[:, 0],
        'o2': -0.3 + 2.0 * (u[:, 1] - 0.6) * (1 + u[:, 0]),
        'o3': 250.0 * 10 ** (1.5 * (u[:, 0] - 0.4) - (u[:, 1] - 0.6)),
    }


def _rows(u):
    """Observables of points u as `observable_row` gives them, shape (n, 3)."""
    obs = _observables(u)
    return torch.cat(
        [
            observable_row({k: v[i] for k, v in obs.items()}, TARGET, SIGMA)
            for i in range(len(u))
        ]
    )


@pytest.mark.parametrize(
    'sigma, correlation, loss',
    [
        (SIGMA, None, None),
        (SIGMA, {'o1': {'o2': 0.6}}, None),
        (SIGMA, {'o1': {'o3': -0.4}}, ('student-t', 4.0)),
        (SIGMA, None, ('huber', 1.5)),
        (None, None, None),
    ],
    ids=['chi2', 'correlated', 'correlated_student_t', 'huber', 'relative'],
)
def test_observable_objective_reproduces_eval_obj(sigma, correlation, loss):
    """J of the observables in the compared space equals eval_obj of the raw observables, for
    every objective form, at points from a near-perfect to a poor fit."""
    objective = comp.ObservableObjective(TARGET, sigma, correlation, loss)
    whitener = None if correlation is None else CorrelationWhitener(list(TARGET), correlation)
    u = np.array([[0.4, 0.6], [0.42, 0.55], [0.1, 0.9], [0.8, 0.2]])
    obs = _observables(u)
    raw = [{k: v[i] for k, v in obs.items()} for i in range(len(u))]
    rows = torch.cat([observable_row(r, TARGET, sigma) for r in raw])
    ref = torch.tensor(
        [float(eval_obj(r, TARGET, sigma, whitener, loss)) for r in raw], dtype=torch.double
    )
    got = objective(rows)
    assert got.shape == (4,)
    # The exact match scores above both poor fits in every objective form
    assert got[0] > got[2:].max() + 1
    torch.testing.assert_close(got, ref, rtol=1e-12, atol=1e-12)
    # Batched samples (sample, batch, q, m) give the same values as rows
    torch.testing.assert_close(objective(rows.reshape(2, 2, 1, 3))[..., 0].reshape(-1), got)


@pytest.mark.physics_invariant
def test_observable_objective_without_sigma_takes_the_log_of_each_ratio():
    """Without sigma, a pressure and an element ratio enter as ln(sim/true) and a radius as
    sim/true - 1, as in eval_obj."""
    tru = {'P_surf': 1.013, 'C/O_atm': 0.87, 'R_obs': 6.4e6}
    sim = {'P_surf': 3.0, 'C/O_atm': 0.2, 'R_obs': 7.0e6}
    got = comp.ObservableObjective(tru)(observable_row(sim, tru)).item()
    chi2 = math.log(3.0 / 1.013) ** 2 + math.log(0.2 / 0.87) ** 2 + (0.6 / 6.4) ** 2
    assert got == pytest.approx(-math.log10(chi2), rel=1e-9)
    assert got == pytest.approx(eval_obj(sim, tru).item(), rel=1e-12)


def test_observable_objective_compares_dex_observables_in_log():
    """o3, with a sigma in dex, enters through its log10: comparing it linearly instead moves
    J by far more than round-off at a point 0.1 dex off the target."""
    objective = comp.ObservableObjective(TARGET, SIGMA)
    off = dict(TARGET, o3=TARGET['o3'] * 10**0.1)
    J = objective(observable_row(off, TARGET, SIGMA))
    # 0.1 dex off with a 0.1 dex sigma is chi2 = 1, so J = -log10(1 + 1e-10)
    assert J.item() == pytest.approx(0.0, abs=1e-9)
    linear = (off['o3'] - TARGET['o3']) ** 2 / SIGMA['o3'] ** 2
    assert abs(-math.log10(linear) - J.item()) > 0.1


def test_surrogate_fits_each_observable_to_its_own_usable_runs(monkeypatch):
    """Unscored runs are left out of every GP; a NaN observable only out of its own GP."""
    torch.manual_seed(0)
    np.random.seed(0)
    monkeypatch.setattr(comp, 'fit_gpytorch_mll', lambda *a, **kw: None)
    U = torch.rand(20, 2, dtype=torch.double)
    S = _rows(U.numpy())
    Y = comp.ObservableObjective(TARGET, SIGMA)(S).reshape(-1, 1)
    Y[0] = BAD_OBJ_VALUE  # a failed run with garbage observables
    S[0] = 1e9
    S[1, 2] = float('nan')  # an escaped atmosphere with no usable o3
    model = comp.ObservableSurrogate(comp.ObservableObjective(TARGET, SIGMA), 'MAT3/2').fit(
        U, Y, S
    )
    sizes = [m.train_inputs[0].shape[0] for m in model.models]
    assert sizes == [19, 19, 18]
    # The garbage value of the failed run reaches no GP
    assert all(m.train_targets.abs().max() < 1e3 for m in model.models)


def test_surrogate_refuses_too_few_usable_runs(monkeypatch):
    """With fewer usable runs than d + 1 for one observable the fit raises, as fit_gp does."""
    monkeypatch.setattr(comp, 'fit_gpytorch_mll', lambda *a, **kw: None)
    torch.manual_seed(0)
    U = torch.rand(6, 2, dtype=torch.double)
    S = _rows(U.numpy())
    S[2:, 1] = float('nan')
    Y = torch.zeros(6, 1, dtype=torch.double)
    surrogate = comp.ObservableSurrogate(comp.ObservableObjective(TARGET, SIGMA), 'RBF')
    with pytest.raises(ValueError, match="observable 'o2': 2 scored evaluations"):
        surrogate.fit(U, Y, S)
    assert surrogate.attempts == comp.OBSERVABLE_GP_ATTEMPTS


def test_short_observables_counts_scored_finite_runs_against_d_plus_1():
    """For d = 2 each GP needs 3 usable runs: a failed run counts for no observable and a NaN
    only against its own, so 4 runs with one failed and one NaN o3 leave o3 short with 2."""
    torch.manual_seed(1)
    U = torch.rand(4, 2, dtype=torch.double)
    S = _rows(U.numpy())
    Y = torch.zeros(4, 1, dtype=torch.double)
    surrogate = comp.ObservableSurrogate(comp.ObservableObjective(TARGET, SIGMA), 'RBF')
    assert surrogate.short_observables(U, Y, S) == {}
    Y[0] = BAD_OBJ_VALUE
    # Exactly d + 1 usable runs is enough: the boundary of fit_gp
    assert surrogate.short_observables(U, Y, S) == {}
    S[1, 2] = float('nan')
    assert surrogate.short_observables(U, Y, S) == {'o3': 2}
    # Counting samples instead of usable runs would report nothing here
    assert len(U) >= U.shape[-1] + 1
    with pytest.raises(ValueError, match="observable 'o3'"):
        surrogate.fit(U, Y, S)


@pytest.mark.parametrize('acqf', ['LogEI', 'LogPI', 'UCB'])
def test_acquisition_through_the_objective_prefers_the_target(acqf):
    """Fitted to a grid that misses the target, each acquisition scores the target above a
    poor fit, with and without a pending point far from both."""
    torch.manual_seed(1)
    np.random.seed(1)
    g = torch.linspace(0.05, 0.95, 6, dtype=torch.double)
    U = torch.cartesian_prod(g, g)
    S = _rows(U.numpy())
    objective = comp.ObservableObjective(TARGET, SIGMA)
    Y = objective(S).reshape(-1, 1)
    surrogate = comp.ObservableSurrogate(objective, 'MAT5/2', attempts=1)
    model = surrogate.fit(U, Y, S)
    target = torch.tensor([[[0.4, 0.6]]], dtype=torch.double)
    poor = torch.tensor([[[0.9, 0.1]]], dtype=torch.double)
    pending = torch.tensor([[0.05, 0.95]], dtype=torch.double)
    for X_pending in (None, pending):
        a = surrogate.acqf(acqf, model, Y.max().item(), X_pending)
        assert a(target).item() > a(poor).item()
    # The best grid point is a poor fit, so the target improves on it by a wide margin
    assert Y.max().item() < objective(_rows(np.array([[0.4, 0.6]]))).item() - 1


def test_surrogate_acquisition_refuses_an_unknown_name():
    """An acquisition name outside ACQFS is refused by name, as get_acqf refuses it."""
    surrogate = comp.ObservableSurrogate(comp.ObservableObjective(TARGET, SIGMA), 'RBF')
    with pytest.raises(ValueError, match='Unsupported acquisition function: TS'):
        surrogate.acqf('TS', None, 0.0)
    assert 'TS' not in ACQFS


def test_validate_bo_per_observable():
    """Absent is false; a bool passes; anything else raises."""
    assert comp.validate_bo_per_observable(None) is False
    assert comp.validate_bo_per_observable(True) is True
    assert comp.validate_bo_per_observable(False) is False
    with pytest.raises(ValueError, match='true or false'):
        comp.validate_bo_per_observable('yes')


def test_validate_bo_per_observable_needs_more_initial_samples_than_parameters():
    """Each observable GP needs d + 1 scored runs: 6 initial samples pass for 5 parameters, 5 do
    not; a grid (n_init None) and the flag off are not checked here."""
    assert comp.validate_bo_per_observable(True, 6, 5) is True
    with pytest.raises(ValueError, match='at least 6 for 5 parameters, got 5'):
        comp.validate_bo_per_observable(True, 5, 5)
    assert comp.validate_bo_per_observable(True, None, 5) is True
    assert comp.validate_bo_per_observable(False, 3, 5) is False


def test_observable_objective_reproduces_eval_obj_with_a_correlated_upper_limit():
    """The GP path scores a correlated upper limit as eval_obj does, and the correlation
    changes J."""
    sigma = Sigma(dict(SIGMA), log=SIGMA.log, upper=['o3'])
    corr = {'o1': {'o3': 0.5}, 'o2': {'o1': -0.3}}
    objective = comp.ObservableObjective(TARGET, sigma, corr)
    u = np.array([[0.4, 0.6], [0.45, 0.5], [0.1, 0.9], [0.8, 0.2]])
    obs = _observables(u)
    raw = [{k: v[i] for k, v in obs.items()} for i in range(len(u))]
    rows = torch.cat([observable_row(r, TARGET, sigma) for r in raw])
    whitener = CorrelationWhitener(list(TARGET), corr)
    ref = [float(eval_obj(r, TARGET, sigma, whitener)) for r in raw]
    torch.testing.assert_close(objective(rows), torch.tensor(ref, dtype=torch.double))
    # At the target the detections match and o3 sits on its limit: chi2 = 2 ln 2
    assert objective(rows)[0].item() == pytest.approx(-math.log10(2 * math.log(2)), rel=1e-6)
    uncorrelated = comp.ObservableObjective(TARGET, sigma)(rows)
    assert (objective(rows) - uncorrelated).abs().max() > 0.01


def test_observable_objective_reproduces_eval_obj_with_an_upper_limit():
    """With o3 an upper limit, J of the observable rows equals eval_obj of the raw observables,
    and points below the limit differ from the two-sided objective."""
    sigma = Sigma(dict(SIGMA), log=SIGMA.log, upper=['o3'])
    objective = comp.ObservableObjective(TARGET, sigma)
    u = np.array([[0.4, 0.6], [0.42, 0.55], [0.1, 0.9], [0.8, 0.2]])
    obs = _observables(u)
    raw = [{k: v[i] for k, v in obs.items()} for i in range(len(u))]
    rows = torch.cat([observable_row(r, TARGET, sigma) for r in raw])
    ref = torch.tensor([float(eval_obj(r, TARGET, sigma)) for r in raw], dtype=torch.double)
    torch.testing.assert_close(objective(rows), ref, rtol=1e-12, atol=1e-12)
    assert objective(rows)[0] > objective(rows)[2] + 1
    two_sided = comp.ObservableObjective(TARGET, SIGMA)(rows)
    assert (objective(rows) - two_sided).abs().max() > 0.1


@pytest.mark.parametrize('attempts', [1, 3, 10])
def test_fit_gp_passes_its_attempts_to_botorch(monkeypatch, attempts):
    """botorch makes exactly `attempts` hyperparameter fits; a settings dict passed as
    `kwargs=` is ignored by botorch and gives its default of 5 for every value here."""
    from botorch.exceptions.errors import ModelFittingError
    from linear_operator.utils.errors import NotPSDError

    calls = []

    def failing_optimizer(mll, **kwargs):
        calls.append(1)
        raise NotPSDError('forced failure')

    real_fit = comp.fit_gpytorch_mll
    monkeypatch.setattr(
        comp,
        'fit_gpytorch_mll',
        lambda mll, **kw: real_fit(mll, optimizer=failing_optimizer, **kw),
    )
    X = torch.rand(8, 2, generator=torch.Generator().manual_seed(0), dtype=torch.double)
    Y = (X**2).sum(dim=1, keepdim=True)
    with pytest.raises(ModelFittingError):
        comp.fit_gp(X, Y, comp.get_kernel('RBF', 2), None, attempts)
    assert len(calls) == attempts
