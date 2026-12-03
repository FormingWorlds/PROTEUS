"""Bayesian optimisation steps: fit a GP, optimise the acquisition function, and
evaluate the objective at the chosen point.
"""

from __future__ import annotations

import logging
import os
import re
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize, Standardize
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood

from proteus.inference.objective import BAD_OBJ_VALUE
from proteus.inference.utils import get_acqf, get_kernel

# Set tensor dtype for consistent precision
dtype = torch.double
log = logging.getLogger('fwl.' + __name__)

# Warnings already passed on by this process. catch_warnings clears the warnings
# registry, so the default once-per-location filter would repeat them every step.
_PASSED_ON: set[tuple] = set()

# Above this fitted lengthscale (inputs scaled to [0, 1]) the GP is near linear in a
# parameter, so the acquisition peaks on one of its bounds; that parameter is drawn instead.
IRRELEVANT_LENGTHSCALE = 1.5

# A proposal closer than this (unit cube) to an evaluated or pending point adds almost nothing
MIN_SEPARATION = 0.005

# Fixed noise variance of the standardised objective GP; the simulator is deterministic
GP_NOISE = 1e-4


def scored_evaluations(X: torch.Tensor, Y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The evaluations the GP is fitted to: failed and excluded runs, scored BAD_OBJ_VALUE, are dropped.

    BAD_OBJ_VALUE sits far below every scored value, so one such run inflates the
    standardised spread of Y and forces the GP through a deep spike. The dropped points
    stay in the acquisition's `avoid` set, so the same point is not proposed again.

    Parameters
    ----------
    - X (torch.Tensor): Evaluated inputs, shape (n, d).
    - Y (torch.Tensor): Objective values, shape (n, 1).

    Returns
    ----------
    - tuple: (X, Y) of the scored evaluations.

    Raises:
        ValueError: No evaluation is scored.
    """
    scored = Y[:, 0] > BAD_OBJ_VALUE
    if not scored.any():
        raise ValueError(f'None of the {len(Y)} evaluations is scored; the GP has no data')
    return X[scored], Y[scored]


def unit_bounds(d):
    """Generate unit hypercube bounds for d-dimensional input.

    Parameters
    ----------
    - d (int): Dimensionality of the input space.

    Returns
    ----------
    - torch.Tensor: Tensor of shape (2, d) where row 0 is zeros and row 1 is ones.
    """
    return torch.tensor([[0] * d, [1] * d], dtype=dtype)


def random_irrelevant(gp, d: int, who: str) -> dict[int, float] | None:
    """Random values, as `fixed_features`, for the parameters whose fitted lengthscale
    exceeds IRRELEVANT_LENGTHSCALE, in every GP of a model list; None when there are none."""
    models = getattr(gp, 'models', [gp])
    ls = torch.stack([m.covar_module.lengthscale.detach().reshape(-1) for m in models])
    ls = ls.min(dim=0).values
    fixed = {i: torch.rand(1).item() for i in range(d) if ls[i] > IRRELEVANT_LENGTHSCALE}
    if fixed:
        log.debug(
            f'{who}: GP lengthscale above {IRRELEVANT_LENGTHSCALE} for x_{list(fixed)}; '
            'drawing them at random'
        )
    return fixed or None


def optimize_acqf_logged(
    acq_function,
    d: int,
    who: str,
    fixed_features: dict[int, float] | None = None,
    avoid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Maximise the acquisition, logging botorch's L-BFGS-B retry warnings as one line.

    The proposal is the best restart at least MIN_SEPARATION from every point in `avoid`,
    or a uniform random point when every restart is closer. botorch keeps the best
    candidate even when the retry fails. Other warnings pass through.

    Parameters
    ----------
    - acq_function (AcquisitionFunction): Acquisition function to maximise.
    - d (int): Number of parameters.
    - who (str): Caller named in the log line, e.g. 'worker 3'.
    - fixed_features (dict | None): Parameters held at the given values, by index.
    - avoid (torch.Tensor | None): Evaluated and pending points, shape (n, d).

    Returns
    ----------
    - torch.Tensor: The candidate, shape (1, d), in [0, 1]^d.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        starts, values = optimize_acqf(
            acq_function=acq_function,
            bounds=unit_bounds(d),
            q=1,
            num_restarts=10,
            raw_samples=1000 * d,
            options={'maxiter': 1000},
            fixed_features=fixed_features,
            return_best_only=False,
        )
    starts = starts.reshape(-1, d)[torch.argsort(values.reshape(-1), descending=True)]
    if avoid is not None:
        starts = starts[torch.cdist(starts, avoid).min(dim=1).values >= MIN_SEPARATION]
    if len(starts):
        x = starts[:1]
    else:
        x = torch.rand(1, d, dtype=dtype)
        log.debug(
            f'{who}: every restart within {MIN_SEPARATION} of a point; proposing at random'
        )

    failed, second = None, False
    for w in caught:
        text = str(w.message)
        if text.startswith('Optimization failed in `gen_candidates_scipy`'):
            failed = text
        elif text.startswith('Optimization failed on the second try'):
            second = True
        else:
            key = (w.category, text, w.filename, w.lineno)
            if key not in _PASSED_ON:
                _PASSED_ON.add(key)
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)

    if failed is not None:
        (log.warning if second else log.info)(
            f'Acquisition optimiser ({who}): L-BFGS-B stopped early{_failed_starts(failed)}, '
            f'{"failed again after a retry" if second else "the retry succeeded"}; '
            f'proposing x = {[round(v, 3) for v in x[0].tolist()]}'
        )
    return x


def _failed_starts(text: str) -> str:
    """Count and reasons of the failed starts in botorch's first-try warning; '' if none parse."""
    reasons = {
        f'status {c} ({m.strip(" :.")})'
        for c, m in re.findall(r'status (\d+) and message ([^\']*)', text)
    }
    if 'with no status returned' in text:
        reasons.add('no status returned')
    if not reasons:
        return ''
    starts = text.count('Optimization failed within')
    return f' in {starts} start(s) [{", ".join(sorted(reasons))}]'


def active_surrogate(X, Y, S, surrogate, who: str):
    """`surrogate`, or None (the GP of the objective) while an observable has fewer usable runs
    than its GP needs, as when initial runs failed or were excluded."""
    if surrogate is None:
        return None
    short = surrogate.short_observables(X, Y, S)
    if not short:
        return surrogate
    counts = ', '.join(f'{name} {n}' for name, n in short.items())
    log.info(
        f'{who}: one GP of the objective, as the GP of each observable needs '
        f'{X.shape[-1] + 1} scored runs with a finite value ({counts})'
    )
    return None


def fit_model(X, Y, k, surrogate=None, S=None):
    """The GP of the objective, fitted to the scored evaluations, or with `surrogate`
    (ObservableSurrogate) its GPs of the observables S, shape (n, m)."""
    if surrogate is not None:
        return surrogate.fit(X, Y, S)
    X_fit, Y_fit = scored_evaluations(X, Y)
    d = X.shape[-1]
    gp = SingleTaskGP(
        train_X=X_fit,
        train_Y=Y_fit,
        covar_module=k,
        train_Yvar=torch.full_like(Y_fit, GP_NOISE),
        input_transform=Normalize(d=d),
        outcome_transform=Standardize(m=1),
    )
    fit_gpytorch_mll(
        ExactMarginalLogLikelihood(gp.likelihood, gp),
        # Retries on failure only: keeping the best of all attempts made a fit at
        # 400 to 500 points 5 to 60 times slower
        max_attempts=10,
    )
    return gp


def build_acqf(name, model, best, X_pending=None, surrogate=None):
    """`get_acqf` for the GP of the objective, or the surrogate's acquisition for its GPs."""
    if surrogate is not None:
        return surrogate.acqf(name, model, best, X_pending=X_pending)
    return get_acqf(name, model, best, X_pending=X_pending)


def BO_step(D, B, f, k, acqf, lock, worker_id, x_in=None, surrogate=None):
    """Perform a single Bayesian optimization step.

    Fits a GP to the scored evaluations, optimizes an acquisition function,
    updates busy points, evaluates the objective, and logs timing.

    Parameters
    ----------
    - D (dict): Shared dict containing 'X' and 'Y' lists of data.
    - B (dict): Shared dict mapping worker IDs to busy input points.
    - f (callable): Objective function to evaluate.
    - k (Kernel): GPyTorch kernel for the GP covariance.
    - acqf (str): Acquisition function.
    - lock (multiprocessing.Lock): Lock for synchronizing shared state.
    - worker_id (int): ID of the calling worker.
    - x_in (torch.Tensor, optional): Initial input for the first iteration.
    - surrogate (ObservableSurrogate, optional): Fit one GP per observable, read from D['S'],
      instead of one GP of the objective once each has enough usable runs
      (`active_surrogate`); f then returns the observables after y.

    Returns
    ----------
    - tuple: (x_next, y_next, bo_duration, eval_duration, lock_duration, fit_duration, acq_duration, min_dist)
    """

    t_0_bo = time.perf_counter()

    if x_in is None:
        t_0_lock = time.perf_counter()
        with lock:
            X = D['X']
            Y = D['Y']
            S = D['S'] if surrogate is not None else None
            # Select by key, not by position: a worker that has finished or
            # stopped is absent from B, so the position of an entry in the
            # values list does not identify the worker that owns it.
            busys = [v for wid, v in B.items() if wid != worker_id]

        t_1_lock = time.perf_counter()

        d = X.shape[-1]
        X_fit, Y_fit = scored_evaluations(X, Y)

        best = Y_fit.max().item()
        who = f'worker {worker_id}'
        step_surrogate = active_surrogate(X, Y, S, surrogate, who)

        t_0_fit = time.perf_counter()
        gp = fit_model(X, Y, k, step_surrogate, S)
        t_1_fit = time.perf_counter()

        t_0_ac = time.perf_counter()

        # Other workers' points, so this one is proposed away from them
        b = torch.cat(busys, dim=0) if busys else torch.zeros((0, d), dtype=dtype)
        acqf_f = build_acqf(acqf, gp, best, b if busys else None, step_surrogate)

        x = optimize_acqf_logged(
            acqf_f, d, who, random_irrelevant(gp, d, who), avoid=torch.cat([X, b])
        )

        t_1_ac = time.perf_counter()

        # Distance to the nearest point another worker is currently evaluating.
        # Undefined when no other worker is busy
        dist = torch.min(torch.cdist(b, x)).item() if busys else None

        if d == 1 and step_surrogate is None:
            plot_iter(
                gp=gp,
                acqf=acqf,
                X=X_fit,
                Y=Y_fit,
                next_x=x,
                busys=b,
                dir='plots/iters/',
                name=f'BO_{len(X)}_.png',
            )

    else:
        x = x_in

        dist = None

        t_0_lock = 0
        t_1_lock = 0
        t_0_fit = 0
        t_1_fit = 0
        t_0_ac = 0
        t_1_ac = 0

    t_1_bo = time.perf_counter()

    t_2_lock = time.perf_counter()
    with lock:
        B[worker_id] = x
    t_3_lock = time.perf_counter()

    t_0_ev = time.perf_counter()
    y = f(x)
    t_1_ev = time.perf_counter()

    return (
        x,
        y,
        t_1_bo - t_0_bo,
        t_1_ev - t_0_ev,
        t_3_lock - t_2_lock + t_1_lock - t_0_lock,
        t_1_fit - t_0_fit,
        t_1_ac - t_0_ac,
        dist,
    )


def init_locs(
    n_workers: int, D: dict, acqf: str = 'LogEI', kernel: str = 'RBF', surrogate=None
) -> torch.Tensor:
    """Generate initial sample locations for each worker using the configured acqf.

    Calls optimize_acqf_logged once per worker with q=1, passing the candidates chosen so
    far as pending points, so the workers start from different points.

    Parameters
    ----------
    - n_workers (int): Number of workers; one candidate is generated per worker.
    - D (dict): Shared dict with keys 'X' and 'Y' containing observed data.
    - acqf (str): Name of the acquisition function to use.
    - kernel (str): Kernel type ('RBF', 'MAT1/2', 'MAT3/2', 'MAT5/2').
    - surrogate (ObservableSurrogate, optional): One GP per observable, from D['S'], once
      each has enough usable runs (`active_surrogate`).

    Returns
    ----------
    - torch.Tensor: Tensor of shape (n_workers, d) in [0, 1]^d.
    """

    X = D['X']

    d = X.shape[-1]
    X_fit, Y_fit = scored_evaluations(X, D['Y'])

    best = Y_fit.max().item()
    S = D['S'] if surrogate is not None else None
    surrogate = active_surrogate(X, D['Y'], S, surrogate, 'initial points')
    gp = fit_model(X, D['Y'], get_kernel(kernel, d), surrogate, S)

    candidates = []
    for _ in range(n_workers):
        pending = torch.cat(candidates, dim=0) if candidates else None
        acqf_f = build_acqf(acqf, gp, best, pending, surrogate)
        who = f'initial point {len(candidates)}'
        avoid = torch.cat([X, *candidates])
        candidates.append(
            optimize_acqf_logged(acqf_f, d, who, random_irrelevant(gp, d, who), avoid=avoid)
        )

    return torch.cat(candidates, dim=0)  # (n_workers, d)


def plot_iter(gp, acqf, X, Y, next_x, busys, dir, name):
    """Plot the GP posterior and acquisition function for the current iteration.

    Parameters
    ----------
    - gp (SingleTaskGP): Fitted Gaussian Process model.
    - acqf (AcquisitionFunction): Acquisition function instance.
    - X (torch.Tensor): Observed inputs, shape (n, 1).
    - Y (torch.Tensor): Observed outputs, shape (n, 1).
    - next_x (torch.Tensor): Next query point, shape (1, 1).
    - busys (list[torch.Tensor]): Busy points to overlay on acquisition plot.
    - dir (str): Directory to save the plot.
    - name (str): Filename for the saved plot.

    Returns
    ----------
    - None
    """

    fig, ax = plt.subplots(2, 1)

    xs = (torch.linspace(0, 1, 400)).reshape(-1, 1, 1)  # batch_shape x q=1 x d for acqf

    post = gp.posterior(xs)
    mu = post.mean.detach().flatten()
    sig = post.variance.sqrt().detach().flatten()

    ac = acqf(xs).detach().flatten()

    ax[0].plot(xs.detach().flatten(), mu, color='black', linewidth=0.5, label='post mean')
    ax[0].fill_between(xs.detach().flatten(), mu - 2 * sig, mu + 2 * sig, alpha=0.25)
    ax[0].scatter(X.flatten(), Y.flatten(), s=5, label='data', color='blue')

    ax[1].plot(xs.detach().flatten(), ac, color='cornflowerblue', label='acqf')
    a = acqf(next_x).detach().flatten()
    ax[1].scatter(next_x, a, label='next query', color='green', marker='*')
    if busys is not None:
        y_min, y_max = ax[1].get_ylim()
        ax[1].scatter(
            busys, torch.full_like(busys, y_min), label='busy', color='orange', marker='*'
        )

    ax[0].legend(loc='upper left')
    ax[1].legend(loc='upper left')

    last_x = float(X.flatten()[-1])
    last_y = float(Y.flatten()[-1])

    ax[0].text(
        0.98,
        0.98,
        f'({last_x:.2f}, {last_y:.2f})',
        va='top',
        ha='right',
        transform=ax[0].transAxes,
        fontsize=10,
        bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'),
    )

    ax[1].text(
        0.98,
        0.98,
        f'({float(next_x):.2f}, {float(a):.2f})',
        va='top',
        ha='right',
        transform=ax[1].transAxes,
        fontsize=10,
        bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'),
    )

    out_dir = Path(dir)
    out_path = out_dir / name
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
