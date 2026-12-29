"""Fit quality of simulated observables against their targets: the comparison space of
each observable, the chi-squared, correlated and robust losses, upper limits, and the
check of the configured sigmas.
"""

from __future__ import annotations

import logging
import math
import sys

import numpy as np
import torch

from proteus.inference.correlation import is_element_ratio
from proteus.utils.coupler import variable_is_logarithmic

dtype = torch.double
EPS_CLIP = 1e-10
NICHOLLS2026 = ('nicholls2026', EPS_CLIP)
LOG_CLIP = 1e-20
# Lowest value, in dex below the target, at which the observable GPs fit an observable compared in log10
LOG_FLOOR_DEX = 3.0
# Above this fraction of the value, a linear sigma converts poorly to dex
SIGMA_LINEAR_MAX_FRAC = 0.3
log = logging.getLogger('fwl.' + __name__)


def log_warp(sq_dist):
    """Map squared distances to the optimization objective scale.

    Parameters
    ----------
    - sq_dist (torch.Tensor): Non-negative squared distance tensor.

    Returns
    ----------
    - torch.Tensor: Warped score, larger for closer matches.
    """
    warped_dist = -torch.log10(sq_dist + EPS_CLIP)
    return warped_dist


class Sigma(dict):
    """Sigma of each observable in its own units, as `validate_sigma` returns it. `log` names
    the observables compared in log10 only because their sigma was given in dex, and `upper`
    those whose value is an upper limit."""

    def __init__(self, values=(), log=(), upper=()):
        super().__init__(values)
        self.log = frozenset(log)
        self.upper = frozenset(upper)


def upper_mask(names, sigma) -> torch.Tensor | None:
    """Which of the observables `names` are upper limits, shape (m,), or None if none is."""
    upper = getattr(sigma, 'upper', frozenset())
    if not upper:
        return None
    return torch.tensor([k in upper for k in names])


def compared_in_log(k: str, sigma=None) -> bool:
    """Whether eval_obj compares observable k in log10."""
    return variable_is_logarithmic(k) or is_element_ratio(k) or k in getattr(sigma, 'log', ())


def observable_space(sim_dict, tru_dict, sigma=None):
    """Simulated values, targets and sigmas, keyed like sim_dict, in the space eval_obj compares
    them in: log10 for logarithmic variables and element ratios; linear otherwise.

    Without sigma, the sigma of each observable is the size of its target. The normalised
    difference is then exactly ln(sim / true) in log10 space and (sim - true) / |true| in
    linear space, both dimensionless."""
    sim_vals = []
    tru_vals = []
    sig_vals = []
    for k, sim in sim_dict.items():
        tru = tru_dict[k]
        if compared_in_log(k, sigma):
            tru = max(tru, LOG_CLIP)
            sim_vals.append(math.log10(max(sim, LOG_CLIP)))
            tru_vals.append(math.log10(tru))
            # With sigma, a first-order conversion to dex, only accurate while sigma << tru.
            sig_vals.append(
                1 / math.log(10) if sigma is None else sigma[k] / (tru * math.log(10))
            )
        else:
            sim_vals.append(sim)
            tru_vals.append(tru)
            sig_vals.append((abs(tru) or EPS_CLIP) if sigma is None else sigma[k])

    return sim_vals, tru_vals, sig_vals


def _loss_terms(diff, name, param):
    """Loss of each normalised difference: squared, Student-t or Huber."""
    if name == 'student-t':
        return (param + 1.0) * torch.log1p(diff**2 / param)
    if name == 'huber':
        return torch.where(diff.abs() <= param, diff**2, 2.0 * param * diff.abs() - param**2)
    return diff**2


def squared_distance(diff, names, whitener=None, loss=None, upper=None):
    """Sum over observables `names` of the loss of each row of normalised differences diff
    (m, len(names)), shape (m, 1): squared, correlated through whitener, or robust `loss`.
    With both, the robust loss applies to the whitened residuals, so it keeps the correlation.

    An observable in the boolean mask `upper` (shape (len(names),)) is an upper limit: its term
    is -2 ln Phi(-diff), the censored Gaussian, which is 0 far below the limit, 2 ln 2 at it,
    and tends to diff**2 above it. With chi-squared, a limit can be correlated
    (`CorrelationWhitener.chi_squared`); with a robust loss it must be correlated with none.
    """
    name, param = loss if loss is not None else (None, None)
    if name == 'nicholls2026':
        raise ValueError('nicholls2026 requires raw observables in eval_obj')
    limits = {k for k, f in zip(names, upper.tolist()) if f} if upper is not None else set()
    if whitener is not None and name is None:
        return whitener.chi_squared(names, diff, limits)
    if whitener is not None:
        # A limit correlated with none keeps its own residual under the symmetric root
        if limits & whitener.correlated:
            raise ValueError(f'objective {name!r} takes no correlated upper limit')
        diff = whitener.whiten(names, diff)
        upper = torch.tensor([k in limits for k in whitener.names])
    terms = _loss_terms(diff, name, param)
    if limits:
        terms = torch.where(upper, -2.0 * torch.special.log_ndtr(-diff), terms)
    return terms.sum(dim=1, keepdim=True)


def _nicholls2026(sim_dict, tru_dict):
    """Score one simulation with the archived code convention of Nicholls et al. (2026).

    Both mappings use the same units per observable. The published code takes
    NumPy log10 values before the ratio, except for linear quantities such as
    element ratios. Its offset moves the denominator away from zero even when
    the target in log space is negative.
    """
    simulated, targets = [], []
    for name, value in sim_dict.items():
        target = tru_dict[name]
        if variable_is_logarithmic(name):
            value = np.log10(max(value, LOG_CLIP))
            target = np.log10(max(target, LOG_CLIP))
        simulated.append(value)
        targets.append(target)
    sim = torch.tensor(simulated, dtype=dtype).reshape(1, -1)
    tru = torch.tensor(targets, dtype=dtype)
    denom = torch.where(tru >= 0, tru + EPS_CLIP, tru - EPS_CLIP)
    return log_warp(((1.0 - sim / denom) ** 2).sum(dim=1, keepdim=True))


def eval_obj(sim_dict, tru_dict, sigma=None, whitener=None, loss=None):
    """Evaluate objective value from simulated and target observables.

    The metric compares each observable in either linear or log space
    (`observable_space`), accumulates squared normalized differences, and applies `log_warp`.

    With `whitener`, the sum of squares becomes the correlated chi-squared
    u^T R^-1 u; R applies unchanged to log-space observables.

    `NICHOLLS2026` selects the published relative score without uncertainties.
    Student-t and Huber losses require uncertainties.
    With `loss` and `whitener` together, the loss applies to the whitened residuals
    R^(-1/2) u, which is minus twice the log-likelihood of correlated robust errors.

    Parameters
    ----------
    - sim_dict (dict): Simulated observable values.
    - tru_dict (dict): Target (reference) observable values.
    - sigma (dict, optional): 1-sigma uncertainty of each observable, keyed
      like `sim_dict` and in the same units as the observable. If None, the
      relative-difference objective is used: ln(sim/true) or (sim - true)/|true|.
    - whitener (CorrelationWhitener, optional): Observable correlations; needs `sigma`.
    - loss (tuple[str, float], optional): Loss function to use. If None, the
      squared-error loss is used. Supported options are:
        - NICHOLLS2026: archived score of Nicholls et al. (2026), without sigma.
        - ('student-t', nu): Student-t loss with degrees of freedom nu.
        - ('huber', delta): Huber loss with threshold delta.

    Returns
    ----------
    - torch.Tensor: Objective tensor of shape (1, 1).
    """

    if loss == NICHOLLS2026:
        if sigma is not None or whitener is not None:
            raise ValueError('nicholls2026 takes neither sigma nor correlation')
        return _nicholls2026(sim_dict, tru_dict)

    # Looked up by name, so the order of `sigma` does not have to match `sim_dict`
    if sigma is not None:
        missing = [k for k in sim_dict.keys() if k not in sigma]
        if missing:
            raise KeyError(f'No sigma given for observables: {missing}')
    if whitener is not None and sigma is None:
        raise ValueError('correlation needs sigma: the correlation matrix scales sigma')
    if loss is not None and sigma is None:
        raise ValueError(f'objective {loss[0]!r} needs sigma: sigma is the scale of each error')

    sim_vals, tru_vals, sig_vals = observable_space(sim_dict, tru_dict, sigma)
    sim = torch.tensor(sim_vals, dtype=dtype).reshape(1, -1)
    true_y = torch.tensor(tru_vals, dtype=dtype)
    sig = torch.tensor(sig_vals, dtype=dtype)
    names = list(sim_dict.keys())
    return objective_from_observables(
        sim, true_y, sig, names, whitener, loss, upper_mask(names, sigma)
    )


def objective_from_observables(sim, tru, sig, names, whitener=None, loss=None, upper=None):
    """Objective of each row of simulated observables, in the space `observable_space` gives.

    Parameters
    ----------
    - sim (torch.Tensor): Simulated observables, shape (..., m), log10 or linear per observable.
    - tru (torch.Tensor): Targets in the same space, shape (m,).
    - sig (torch.Tensor): Sigmas in the same space, shape (m,).
    - names (list[str]): Observable names, in column order.
    - whitener (CorrelationWhitener | None): Observable correlations.
    - loss (tuple[str, float] | None): Robust loss; None for chi-squared.
    - upper (torch.Tensor | None): Boolean mask (m,) of the observables that are upper limits.

    Returns
    ----------
    - torch.Tensor: Objective, shape (..., 1).
    """
    diff = (sim - tru) / sig
    flat = diff.reshape(-1, diff.shape[-1])
    sq_dist = squared_distance(flat, names, whitener, loss, upper)
    return log_warp(sq_dist).reshape(*diff.shape[:-1], 1)


def observable_values(sim_dict, tru_dict, sigma=None) -> list[float]:
    """Simulated observables in the space eval_obj compares them in, as the observable GPs fit them.

    An observable compared in log10 enters at no less than LOG_FLOOR_DEX below its target, so a
    run without that species (a ratio of 0) counts as far off rather than as missing; the clip
    value LOG_CLIP would dominate the GP fit. A non-finite value is NaN, and the GP leaves it out.
    """
    sim_vals, tru_vals, _ = observable_space(sim_dict, tru_dict, sigma)
    out = []
    for k, s, t in zip(sim_dict.keys(), sim_vals, tru_vals, strict=True):
        if not math.isfinite(float(sim_dict[k])):
            out.append(float('nan'))
        elif compared_in_log(k, sigma):
            out.append(max(s, t - LOG_FLOOR_DEX))
        else:
            out.append(s)
    return out


def observable_row(sim_dict, tru_dict, sigma=None) -> torch.Tensor:
    """observable_values of one run, shape (1, m)."""
    return torch.tensor(observable_values(sim_dict, tru_dict, sigma), dtype=dtype).reshape(
        1, -1
    )


def validate_sigma(observables: dict, sigma: dict | None, upper_limits=None) -> dict | None:
    """Check the targets and the observable uncertainties given in the inference config.

    Parameters
    ----------
    - observables (dict): Target observable values.
    - sigma (dict | None): 1-sigma uncertainty of each observable, in the same
      units as the observable, or None to use the relative-difference objective.
      Any observable also takes a string such as '0.1 dex', which makes the
      objective compare it in log10.
    - upper_limits (list[str] | None): Observables whose value in `observables` is an upper
      limit, with sigma the 1-sigma uncertainty of that limit.

    Returns
    ----------
    - Sigma | None: The uncertainties in the observables' units, or None. A dex
      entry becomes dex * true * ln 10, which `eval_obj` converts back exactly.

    Raises:
        ValueError: If there is no observable; if a target is not a finite number or, without
            sigma, allows no relative difference (its size, or its value for a log-compared
            observable, is below LOG_CLIP); if an entry is missing,
            names no observable, is not a positive finite number or '<number> dex', or
            belongs to a log-compared observable whose value is not positive; or if
            `upper_limits` is not a list of distinct observable names or is given without sigma.
    """
    _validate_targets(observables, sigma)
    upper = _validate_upper_limits(observables, upper_limits, sigma)
    if sigma is None:
        return None

    missing = sorted(set(observables) - set(sigma))
    if missing:
        raise ValueError(f'No sigma given for observables: {missing}')
    unknown = sorted(set(sigma) - set(observables))
    if unknown:
        raise ValueError(f'sigma given for names that are not observables: {unknown}')

    out, dex_log = {}, set()
    for k, given in sigma.items():
        dex = isinstance(given, str) and given.strip().endswith('dex')
        try:
            v = float(given.strip().removesuffix('dex') if dex else given)
        except (TypeError, ValueError):
            raise ValueError(
                f"sigma for '{k}' must be a number, or a string such as '0.1 dex', "
                f'got {given!r}'
            ) from None
        if not (math.isfinite(v) and v > 0):
            raise ValueError(f"sigma for '{k}' must be a positive finite number, got {given!r}")
        log_space = compared_in_log(k)
        if dex and not log_space:
            dex_log.add(k)
        if log_space or dex:
            x = float(observables[k])
            if x <= 0:
                raise ValueError(
                    f"Observable '{k}' is compared in log space, so its value must be "
                    f'positive when a sigma is given, got {x!r}'
                )
            if dex:
                v *= x * math.log(10.0)
            elif v > SIGMA_LINEAR_MAX_FRAC * x:
                log.warning(
                    f"sigma for '{k}' is {v / x:.0%} of its value; the conversion to dex "
                    "is first order, so give it in dex instead (e.g. '0.1 dex')"
                )
        out[k] = v
    return Sigma(out, dex_log, upper)


def _validate_targets(observables: dict, sigma) -> None:
    """Refuse a target that is not a finite number or, without sigma, has no relative difference."""
    if not observables:
        raise ValueError('[observables] must name at least one observable')
    for k, v in observables.items():
        # bool is an int subclass, and TOML `true` is never a target
        if (
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not abs(v) <= sys.float_info.max
        ):
            raise ValueError(f"Target of '{k}' must be a finite number, got {v!r}")
        if sigma is not None:
            continue
        if compared_in_log(k) and v < LOG_CLIP:
            raise ValueError(
                f"Without [sigma], the target of '{k}' must be positive and at least "
                f'{LOG_CLIP:g}, got {v!r}'
            )
        if abs(v) < LOG_CLIP:
            raise ValueError(
                f"The target of '{k}' must have magnitude at least {LOG_CLIP:g} "
                f'without [sigma], got {v!r}. The default objective with [sigma] takes any '
                'finite target of a linear observable'
            )


def _validate_upper_limits(observables: dict, upper_limits, sigma) -> list[str]:
    """Names in the config's `upper_limits` list, checked against the observables and sigma."""
    if upper_limits is None:
        return []
    if not isinstance(upper_limits, list) or not all(isinstance(k, str) for k in upper_limits):
        raise ValueError(
            f'upper_limits must be a list of observable names, got {upper_limits!r}'
        )
    unknown = sorted(set(upper_limits) - set(observables))
    if unknown:
        raise ValueError(f'upper_limits names that are not observables: {unknown}')
    if len(set(upper_limits)) != len(upper_limits):
        raise ValueError(f'upper_limits names an observable twice: {upper_limits}')
    if upper_limits and sigma is None:
        raise ValueError('upper_limits need [sigma]: sigma sets how sharply a limit cuts off')
    return list(upper_limits)
