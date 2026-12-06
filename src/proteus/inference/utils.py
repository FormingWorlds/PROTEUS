"""Helpers for inference: nested-config access, dataset files, GP kernels and
acquisition functions, and the end-of-study results report.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime
from functools import partial
from math import log as math_log
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import toml
import torch
from botorch.models import SingleTaskGP
from gpytorch.constraints.constraints import GreaterThan
from gpytorch.kernels import MaternKernel, RBFKernel
from gpytorch.priors.torch_priors import LogNormalPrior

from proteus.inference.loss import EPS_CLIP, eval_obj
from proteus.inference.objective import BAD_OBJ_VALUE
from proteus.inference.transforms import unnormalize_parameters
from proteus.utils.constants import gas_list
from proteus.utils.coupler import read_helpfile_table
from proteus.utils.helper import recursive_get

# Use double precision for tensor computations
dtype = torch.double
log = logging.getLogger('fwl.' + __name__)


def str_time():
    """Current local time, with its timezone, for log and file headers."""
    return datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')


def get_nested(config: dict, key: str, sep: str = '.'):
    """Retrieve a value from a nested dictionary using a dot-separated key path.

    Parameters
    ----------
    - config (dict): A potentially nested dictionary.
    - key (str): Dot-separated path to the target value (e.g., "planet.mass_tot").
    - sep (str): Separator for key segments. Defaults to '.'.

    Returns
    ----------
    - object: Value located at the specified nested key.

    Raises:
        KeyError: If any segment in the path is not found.
    """
    val = config
    for part in key.split(sep):
        val = val[part]  # Drill down into nested dictionary
    return val


def flatten(d, parent_key: str = '', sep: str = '.'):
    """Flatten a nested dictionary to a single-level dict with dot-separated keys.

    Parameters
    ----------
    - d (dict): The nested dictionary to flatten.
    - parent_key (str): Prefix for keys during recursion (used internally).
    - sep (str): Separator to use between key segments.

    Returns
    ----------
    - dict: Flattened dictionary where nested keys are joined by `sep`.
    """
    items = []
    for k, v in d.items():
        new_key = f'{parent_key}{sep}{k}' if parent_key else k
        if isinstance(v, dict):
            # Recurse into sub-dictionary
            items.extend(flatten(v, new_key, sep=sep).items())
        else:
            # Leaf node: record the value
            items.append((new_key, v))
    return dict(items)


def save_dataset_csv(
    X: torch.Tensor,
    Y: torch.Tensor,
    fpath: str,
    S: torch.Tensor | None = None,
) -> None:
    """Persist BO dataset tensors to a plain-text CSV file.

    The file contains one row per sample with columns `x_0...x_(d-1)` and `y`, then with S
    `s_0...s_(m-1)`.

    Parameters
    ----------
    - X (torch.Tensor): Input samples, shape (n, d).
    - Y (torch.Tensor): Objective values, shape (n, 1).
    - fpath (str): Output CSV path.
    - S (torch.Tensor | None): Observables in the space the objective compares them in,
      shape (n, m), NaN where a run has no usable value.

    Returns
    ----------
    - None
    """
    if X.ndim != 2:
        raise ValueError(f'Expected X to be 2D, got shape {tuple(X.shape)}')
    if Y.ndim != 2 or Y.shape[1] != 1:
        raise ValueError(f'Expected Y shape (n, 1), got {tuple(Y.shape)}')
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f'X and Y row counts differ: {X.shape[0]} != {Y.shape[0]}')

    data: dict[str, np.ndarray] = {f'x_{i}': X[:, i].cpu().numpy() for i in range(X.shape[1])}
    data['y'] = Y[:, 0].cpu().numpy()
    if S is not None:
        if S.ndim != 2 or S.shape[0] != X.shape[0]:
            raise ValueError(f'Expected S shape ({X.shape[0]}, m), got {tuple(S.shape)}')
        data.update({f's_{j}': S[:, j].cpu().numpy() for j in range(S.shape[1])})
    pd.DataFrame(data).to_csv(fpath, index=False)


def load_dataset_csv(fpath: str) -> dict[str, torch.Tensor]:
    """Load BO dataset tensors from a CSV created by `save_dataset_csv`.

    Parameters
    ----------
    - fpath (str): Path to a dataset CSV containing `x_*` columns and `y`.

    Returns
    ----------
    - dict[str, torch.Tensor]: Dictionary with `X` (n, d) and `Y` (n, 1), and `S` (n, m)
      when the file has `s_*` columns.
    """
    df = pd.read_csv(fpath)
    x_cols = sorted(
        [c for c in df.columns if c.startswith('x_')], key=lambda col: int(col.split('_', 1)[1])
    )
    if not x_cols:
        raise ValueError(f"No 'x_<index>' columns found in dataset: {fpath}")
    if 'y' not in df.columns:
        raise ValueError(f"Missing 'y' column in dataset: {fpath}")

    X = torch.tensor(df[x_cols].to_numpy(), dtype=dtype)
    Y = torch.tensor(df[['y']].to_numpy(), dtype=dtype)
    s_cols = sorted(
        [c for c in df.columns if c.startswith('s_')], key=lambda col: int(col.split('_', 1)[1])
    )
    if not s_cols:
        return {'X': X, 'Y': Y}
    return {'X': X, 'Y': Y, 'S': torch.tensor(df[s_cols].to_numpy(), dtype=dtype)}


def print_results(D, logs, config, output, n_init):
    """Identify the best evaluation and log its observables and inferred parameters.

    Finds the index of the maximum objective value in D['Y'], then:
      1. Reads the corresponding runtime_helpfile.csv to get simulated observables.
      2. Loads and flattens the input TOML to recover parameter values.
      3. Logs true observables, simulated outputs, and inferred inputs.

    Parameters
    ----------
    - D (dict): Contains 'X' and 'Y', lists of inputs and objective values.
    - logs (list[dict]): Log entries with keys 'worker', 'task_id', etc.
    - config (dict): Original config with observables and parameter mappings.
    - output (str): Path to output directory for this inference run.
    - n_init (int): Number of initial guess data points.

    Returns
    ----------
    - str: Path to the input TOML of the best fitting case.
    """
    # Convert list of objective values to tensor
    X = D['X']
    Y = D['Y']

    # Evaluations with no fit quality, so a study built mostly on them is not
    # read as converged. The score cannot tell a failure from an excluded
    # outcome, so the wording covers both; the tally above splits them.
    optim_Y = Y[n_init:]
    n_optim = len(optim_Y)
    n_unscored = int((optim_Y == BAD_OBJ_VALUE).sum().item())
    if n_unscored:
        log.warning(
            f'{n_unscored} of {n_optim} optimisation evaluations carry the failure '
            'score rather than a fit quality, because they failed or completed on an '
            'excluded status; the per-run reports above name each one.'
        )

    # No evaluation was scored, so the best of them is still a run with no fit
    # to report. Say so rather than failing later on its missing helpfile.
    if n_optim and n_unscored == n_optim:
        raise RuntimeError(
            f'None of the {n_optim} optimisation evaluations produced a fit quality, '
            'so there is no best fit to report. The per-run reports above name the '
            'cause of each; the most common causes are a parameter range that leaves the model unphysical, '
            'and a `failure_codes` list that excludes the outcome most runs reach.'
        )

    # Find best index, ignoring the initial points
    i_opt: int = optim_Y.argmax() + n_init
    log_opt = logs[i_opt]
    J_opt: float = Y[i_opt].item()

    # Extract identifiers of the best run
    w = log_opt['worker']
    id = log_opt['task_id']  # iteration index

    # Read simulator output for this run
    out_path = Path(output) / 'workers' / f'w_{w}' / f'i_{id}' / 'runtime_helpfile.csv'
    df = read_helpfile_table(out_path, min_rows=1)

    # True observables from config
    true_y = pd.Series(config['observables'])
    observables = list(true_y.keys())

    # Simulated observables: last row of the CSV
    sim_opt = list(df.iloc[-1][observables].T)

    # Load and flatten the input TOML for this run
    in_path = Path(output) / 'workers' / f'w_{w}' / f'i_{id}' / 'init_coupler.toml'
    with open(in_path, 'r') as f:
        input = toml.load(f)
    input = flatten(input)  # flatten nested config

    # Extract inferred parameter values in original order
    param_keys = list(config['parameters'].keys())

    # Log summary, account for python index vs step index and n_init
    log.info(f'Best case was step {i_opt + 1 - n_init}, with J={J_opt:+.4f}')
    log.info(f'    config: {in_path}')
    log.info(' ')

    log.info(f'{"Observable":28s} |    True     |  Best fit   | Diff %')
    for i, k in enumerate(observables):
        tru = true_y[k]
        obs = sim_opt[i]
        denom = tru + EPS_CLIP if tru >= 0 else tru - EPS_CLIP
        dif = 100 * (obs - tru) / denom
        log.info(f'{k:28s}   {tru:8.4e}    {obs:8.4e}    {dif:+.3f}')
    log.info(' ')

    # True parameters are known when the observables came from a known simulation
    truth = config.get('truth')
    if truth is None:
        log.info(f'{"Parameter":28s} | Best fitting value')
        for k in param_keys:
            log.info(f'{k:28s}   {input[k]:g}')
    else:
        log.info(f'{"Parameter":28s} |    True     |  Best fit')
        for k in param_keys:
            log.info(f'{k:28s}   {truth[k]:8.4e}    {input[k]:8.4e}')
    log.info(' ')

    # Log parameter statistics
    bounds = torch.tensor(list(config['parameters'].values())).T
    # remove intial data
    X_samp = np.array(unnormalize_parameters(X, bounds, param_keys), copy=None, dtype=float)[
        n_init:, :
    ]
    log.info(f'Ensemble statistics (N={len(X_samp)})')
    log.info(f'{"Parameter":28s} |   Median  ±  stderr')
    for i, k in enumerate(param_keys):
        x_med = np.median(X_samp[:, i])
        x_err = np.std(X_samp[:, i]) / len(X_samp) ** 0.5
        log.info(f'{k:28s}   {x_med:g} ± {x_err:g}')
    log.info('-----------------------------------')

    return in_path


# Acquisition functions, each with a version for one GP per observable
ACQFS = ('LogEI', 'LogPI', 'UCB')


def validate_acqf(name) -> str:
    """Check `acqf` at start, so a wrong name does not stop the study after its initial runs.

    Raises:
        ValueError: If it is not one of ACQFS.
    """
    if name not in ACQFS:
        raise ValueError(f'acqf must be one of {ACQFS}, got {name!r}')
    return name


def get_acqf(name: str, gp: SingleTaskGP, best: float, X_pending: torch.Tensor | None = None):
    """Build the acquisition function.

    Supports the acquisition functions of ACQFS.
    See docs: https://botorch.readthedocs.io/en/latest/acquisition.html

    With `X_pending`, each becomes its Monte Carlo version, which scores a
    candidate jointly with the points other workers are still evaluating, so a
    candidate next to one of them gains little. For LogPI that version is
    qProbabilityOfImprovement, the probability itself rather than its log.

    Parameters
    ----------
    - name (str): Name of the acquisition function.
    - gp (SingleTaskGP): Fitted Gaussian Process model.
    - best (float): Current best observed value for EI/PI.
    - X_pending (torch.Tensor | None): Points being evaluated, shape (n, d).

    Returns
    ----------
    - AcquisitionFunction: The constructed acquisition function.
    """
    if name == 'UCB':
        if X_pending is not None:
            from botorch.acquisition.monte_carlo import qUpperConfidenceBound

            return qUpperConfidenceBound(gp, beta=2.0, X_pending=X_pending)
        from botorch.acquisition.analytic import UpperConfidenceBound

        return UpperConfidenceBound(gp, beta=2.0)
    elif name == 'LogEI':
        if X_pending is not None:
            from botorch.acquisition.logei import qLogExpectedImprovement

            return qLogExpectedImprovement(gp, best_f=best, X_pending=X_pending)
        from botorch.acquisition.analytic import LogExpectedImprovement

        return LogExpectedImprovement(gp, best_f=best)
    elif name == 'LogPI':
        if X_pending is not None:
            from botorch.acquisition.monte_carlo import qProbabilityOfImprovement

            return qProbabilityOfImprovement(gp, best_f=best, X_pending=X_pending)
        from botorch.acquisition.analytic import LogProbabilityOfImprovement

        return LogProbabilityOfImprovement(gp, best_f=best)
    else:
        raise ValueError(f'Unsupported acquisition function: {name}')


def get_kernel_w_prior(
    ard_num_dims: int,
    batch_shape: torch.Size | None = None,
    use_rbf_kernel: bool = True,
    active_dims: Sequence[int] | None = None,
    nu: float | None = None,
) -> MaternKernel | RBFKernel:
    """Returns an RBF or Matern kernel with priors
    from  [Hvarfner2024vanilla]_.

    Parameters
    ----------
    - ard_num_dims (int): Number of feature dimensions for ARD.
    - batch_shape (torch.Size | None): Batch shape for the covariance module.
    - use_rbf_kernel (bool): Whether to use an RBF kernel.
    - active_dims (Sequence[int] | None): Input dimensions to compute covariances on.
    - nu (float | None): Smoothness parameter for Matern kernels.

    Returns
    ----------
    - MaternKernel | RBFKernel: Kernel configured with priors and constraints.
    """
    base_class = RBFKernel if use_rbf_kernel else partial(MaternKernel, nu=nu)
    lengthscale_prior = LogNormalPrior(
        loc=sqrt(2) + math_log(ard_num_dims) * 0.5, scale=sqrt(3)
    )
    base_kernel = base_class(
        ard_num_dims=ard_num_dims,
        batch_shape=batch_shape,
        lengthscale_prior=lengthscale_prior,
        lengthscale_constraint=GreaterThan(
            2.5e-2, transform=None, initial_value=lengthscale_prior.mode
        ),
        # pyre-ignore[6] GPyTorch type is unnecessarily restrictive.
        active_dims=active_dims,
    )
    return base_kernel


def get_kernel(kernel: str, d: int) -> MaternKernel | RBFKernel:
    """Return a kernel with priors based on the specified type.

    Parameters
    ----------
    - kernel (str): Kernel type ('RBF', 'MAT1/2', 'MAT3/2', 'MAT5/2').
    - d (int): Number of input dimensions.

    Returns
    ----------
    - MaternKernel | RBFKernel: Configured kernel instance.
    """
    # Matern smoothness per kernel name; None selects the RBF kernel
    nus = {'RBF': None, 'MAT1/2': 0.5, 'MAT3/2': 1.5, 'MAT5/2': 2.5}
    if kernel not in nus:
        raise ValueError('Unknown kernel, choices are RBF or MAT{1/2, 3/2, 5/2}')
    return get_kernel_w_prior(
        ard_num_dims=d, use_rbf_kernel=nus[kernel] is None, nu=nus[kernel]
    )


def get_obs(out_csv, observables: list[str]):
    """Read the final simulated observables from a runtime helpfile.

    Applies an atmosphere-escaped fallback (zero VMR/MMW) when surface pressure
    has effectively collapsed.

    Parameters
    ----------
    - out_csv (str | Path): Path to `runtime_helpfile.csv`.
    - observables (list[str]): Observable columns to extract.

    Returns
    ----------
    - pandas.Series: Final-row observable values keyed by observable name.
    """
    df_row = read_helpfile_table(out_csv, min_rows=1).iloc[-1]

    # Handle case where atmosphere has escaped
    #   Set VMRs and MMW to zero
    if df_row['P_surf'] < 1e-30:
        df_row['atm_kg_per_mol'] = 0.0
        for g in gas_list:
            df_row[g + '_vmr'] = 0.0

    return df_row[observables].T


def get_obj(true_obs: dict, n, path):
    """Assemble a 2D objective map from a square grid of precomputed runs.

    Parameters
    ----------
    - true_obs (dict): Target observables used in objective evaluation.
    - n (int): Grid side length; expects `n**2` worker outputs.
    - path (str | Path): Base path containing `workers/w_-1/i_<idx>/` runs.

    Returns
    ----------
    - torch.Tensor: Objective matrix of shape (n, n).
    """
    obs_names = true_obs.keys()
    base_path = Path(path)
    results = []
    for i in range(n**2):
        obs_path = base_path / 'workers' / 'w_-1' / f'i_{i}' / 'runtime_helpfile.csv'
        results.append(eval_obj(get_obs(obs_path, obs_names), true_obs))
    Y = torch.vstack(results).reshape(n, n)

    return Y


def case_parameters(directory, cases: pd.DataFrame, keys: list) -> np.ndarray:
    """Parameter values, one row per case and one column per key, each case actually ran with.

    A row with a `path` (a grid case) reads its config there; any other row is the worker
    case `workers/w_<worker>/i_<iter>` of `directory`.
    """
    workers = Path(directory) / 'workers'
    paths = cases['path'] if 'path' in cases else [None] * len(cases)
    confs = [
        toml.load(
            Path(p) / 'init_coupler.toml'
            if isinstance(p, str)
            else workers / f'w_{w}' / f'i_{i}' / 'init_coupler.toml'
        )
        for w, i, p in zip(cases['worker'], cases['iter'], paths, strict=True)
    ]
    return np.array([[float(recursive_get(c, k.split('.'))) for k in keys] for c in confs])
