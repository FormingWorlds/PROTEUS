"""Plots comparing the best fit with the targets and, if known, the true parameters.

`collect_case_observables` reads each case's helpfile once; both best-fit plots take its frame.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from proteus.inference.correlation import CorrelationWhitener
from proteus.inference.failures import read_failure_records
from proteus.inference.loss import EPS_CLIP, eval_obj
from proteus.inference.objective import unscored_status
from proteus.inference.plot import dpi, fmt
from proteus.inference.utils import case_parameters, get_obs
from proteus.utils.coupler import variable_is_logarithmic
from proteus.utils.helper import ReadStatus

log = logging.getLogger('fwl.' + __name__)

# Colourblind-friendly palette (Wong).
WONG = {
    'orange': '#E69F00',
    'blue': '#0072B2',
    'vermillion': '#D55E00',
}

# Plot standards for the observable comparison
OBS_STYLE = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'axes.axisbelow': True,
}

# Range of the simulated/target ratio axis.
RATIO_CLIP = (1e-2, 1e2)


def collect_case_observables(
    directory,
    obs: dict,
    sigma: dict | None = None,
    correlation: dict | None = None,
    loss: tuple[str, float] | None = None,
) -> pd.DataFrame:
    """Read the final observables and fit quality of every case on disk.

    The objective is recomputed from the stored helpfile rather than read back
    from the optimiser.

    Returns one row per readable case, with `worker`, `iter`, `case`,
    `excluded`, one column per observable, and `J`.
    """
    whitener = None if correlation is None else CorrelationWhitener(list(obs), correlation)

    excluded = {
        (int(rec['worker']), int(rec['iter'])) for rec in read_failure_records(directory)
    }

    # Filtered to directories only
    cases = sorted(p for p in (Path(directory) / 'workers').glob('w_*/i_*') if p.is_dir())

    rows = []
    for case in cases:
        scored = _score_case(case, obs, sigma, whitener, loss)
        if scored is None:
            continue
        w, i = int(case.parent.name.split('_')[1]), int(case.name.split('_')[1])
        rows.append(
            {
                'worker': w,
                'iter': i,
                'case': f'w{w}_i{i}',
                'excluded': (w, i) in excluded,
                **scored,
            }
        )

    return pd.DataFrame(rows)


def collect_grid_observables(
    grid_dir,
    obs: dict,
    sigma: dict | None = None,
    correlation: dict | None = None,
    loss: tuple[str, float] | None = None,
    failure_codes=(),
) -> pd.DataFrame:
    """The rows of `collect_case_observables` for the `case_*` runs of an initial grid.

    Each row has worker -1, its position among the readable cases as `iter`, the folder name
    as `case`, and the folder as `path`, where `case_parameters` reads its config. A case is
    `excluded` when its status file gives no fit quality under the rule of `J`
    (`unscored_status` with `failure_codes`).
    """
    whitener = None if correlation is None else CorrelationWhitener(list(obs), correlation)
    rows = []
    for case in sorted(p for p in Path(grid_dir).glob('case_*') if p.is_dir()):
        scored = _score_case(case, obs, sigma, whitener, loss)
        if scored is not None:
            rows.append(
                {
                    'worker': -1,
                    'iter': len(rows),
                    'case': case.name,
                    'excluded': unscored_status(ReadStatus(case), failure_codes) is not None,
                    'path': str(case),
                    **scored,
                }
            )
    return pd.DataFrame(rows)


def _score_case(case: Path, obs: dict, sigma, whitener, loss) -> dict | None:
    """Final observables of one case and their objective J; None without a helpfile."""
    hf_path = case / 'runtime_helpfile.csv'
    if not hf_path.is_file():
        log.warning(f'Missing helpfile for {case}')
        return None
    sim = get_obs(hf_path, list(obs))
    sim = {k: float(sim[k]) for k in obs}
    return {**sim, 'J': float(eval_obj(sim, obs, sigma, whitener, loss))}


def _best_case(ok: pd.DataFrame, best_config=None) -> pd.Series:
    """Pick the row of the case the results summary reported as the best fit."""
    if best_config is not None:
        case = Path(best_config).parent
        try:
            w, i = int(case.parent.name.split('_')[1]), int(case.name.split('_')[1])
        except (IndexError, ValueError):
            log.warning(f'Cannot read case indices from {best_config}; using the best J')
        else:
            match = ok[(ok['worker'] == w) & (ok['iter'] == i)]
            if len(match):
                return match.iloc[0]
            log.warning(f'Case w_{w}/i_{i} is not among the scored cases; using the best J')
    return ok.loc[ok['J'].idxmax()]


def _panel_ratio(ax, ok: pd.DataFrame, obs: dict, fit: np.ndarray, best_case: str) -> None:
    """Draw every scored case as its ratio to the target observable.

    A target of zero or below has no meaningful ratio so such a row is left empty.
    """
    obs_keys = list(obs.keys())
    y = np.arange(len(obs_keys))[::-1]
    lo, hi = RATIO_CLIP
    # One generator for the whole panel
    rng = np.random.default_rng(42)
    drawn: set = set()

    for j, k in enumerate(obs_keys):
        with np.errstate(divide='ignore', invalid='ignore'):
            r = ok[k].to_numpy(dtype=float) / float(obs[k])
        yy = np.full(r.shape, float(y[j])) + rng.normal(0, 0.07, r.size)
        finite = np.isfinite(r)
        # Three groups per row.
        # Each group takes its legend entry from the first row to populate it.
        for sel, edge, marker, size, shade, text in (
            (finite & (r >= lo) & (r <= hi), None, 'o', 10, '0.72', 'completed cases'),
            (finite & (r < lo), lo * 1.12, '<', 26, '0.45', f'below {lo:g}x target'),
            (finite & (r > hi), hi / 1.12, '>', 26, '0.45', f'above {hi:g}x target'),
        ):
            if not sel.any():
                continue
            ax.scatter(
                r[sel] if edge is None else np.full(int(sel.sum()), edge),
                yy[sel],
                s=size,
                marker=marker,
                color=shade,
                edgecolors='none',
                zorder=2,
                label=None if text in drawn else text,
            )
            drawn.add(text)

    with np.errstate(divide='ignore', invalid='ignore'):
        ratio_best = fit / np.array([obs[k] for k in obs_keys], dtype=float)

    ax.axvline(1.0, color='k', lw=1.3, zorder=3, label='target')
    ax.scatter(
        ratio_best,
        y,
        s=100,
        marker='D',
        color=WONG['vermillion'],
        edgecolors='k',
        linewidths=0.6,
        zorder=4,
        label=f'best fit ({best_case})',
    )
    ax.set_xscale('log')
    ax.set_xlim(lo, hi)
    ax.set_ylim(y.min() - 0.7, y.max() + 0.7)
    ax.set_yticks(y, obs_keys)
    ax.set_xlabel('simulated / target  (dimensionless)')
    ax.set_title('Final observables normalised by target', fontsize=11)
    ax.grid(axis='x', color='0.9', lw=0.6)
    ax.legend(fontsize=8, loc='upper left', framealpha=0.92)


def _panel_residual(ax, obs_keys: list[str], pct: np.ndarray, best_J: float) -> None:
    """Draw the signed percent residual of the best-fit case, one bar per row."""
    y = np.arange(len(obs_keys))[::-1]
    ax.barh(
        y,
        pct,
        color=[WONG['blue'] if p < 0 else WONG['orange'] for p in pct],
        edgecolor='k',
        linewidth=0.5,
        height=0.6,
        zorder=3,
    )
    ax.axvline(0.0, color='k', lw=1.3, zorder=4)

    # A single observable leaves no spread to scale the label offsets and the axis limits by.
    span = float(pct.max() - pct.min())
    if span <= 0.0:
        span = max(float(np.abs(pct).max()), 1.0)

    for j, p in enumerate(pct):
        ax.text(
            p + np.sign(p) * 0.025 * span,
            y[j],
            f'{p:+.1f}%',
            va='center',
            ha='left' if p >= 0 else 'right',
            fontsize=9,
            zorder=5,
        )

    ax.set_xlim(pct.min() - 0.30 * span, pct.max() + 0.22 * span)
    ax.set_ylim(y.min() - 0.7, y.max() + 0.7)
    ax.set_yticks(y, obs_keys)
    ax.set_xlabel('(best fit - target) / target  [%]')
    ax.set_title(f'Best-fit residuals, J = {best_J:+.4f}', fontsize=11)
    ax.grid(axis='x', color='0.9', lw=0.6)


def plot_result_observables(cases: pd.DataFrame, obs: dict, directory, best_config=None):
    """Plot the best-fit final observables against the target observables.

    Two panels share the observable rows: every scored case as its ratio to
    the target, and the signed percent residual of the best-fit case.

    Parameters
    ----------
    - cases (pd.DataFrame): Scored cases from `collect_case_observables`.
    - obs (dict): Observable names and target values.
    - directory (str): Base dir where the inference was performed.
    - best_config (str | Path | None): Path to the best fitting case's config
      TOML.

    Returns
    ----------
    - None
    """
    obs_keys = list(obs.keys())

    if cases.empty:
        log.warning('No case produced observables; skipping the observable comparison')
        return

    ok = cases[~cases['excluded']].copy()
    if ok.empty:
        log.warning('Every case carries the failure score; skipping the observable comparison')
        return

    best = _best_case(ok, best_config)

    tgt = np.array([obs[k] for k in obs_keys], dtype=float)
    fit = np.array([best[k] for k in obs_keys], dtype=float)

    # Same denominator convention as the printed results table
    denom = np.where(tgt >= 0, tgt + EPS_CLIP, tgt - EPS_CLIP)
    pct = 100.0 * (fit - tgt) / denom

    height = max(3.2, 0.7 * len(obs_keys) + 1.4)
    with plt.rc_context(OBS_STYLE):
        fig, axs = plt.subplots(1, 2, figsize=(12.0, height), width_ratios=[1.15, 1.0])

        _panel_ratio(axs[0], ok, obs, fit, str(best['case']))
        _panel_residual(axs[1], obs_keys, pct, float(best['J']))

        fig.suptitle(f'{Path(directory).name}: best-fit vs target observables', fontsize=12.5)
        fig.tight_layout()

    fig.savefig(
        os.path.join(directory, 'plots', f'result_observables.{fmt}'),
        dpi=dpi,
        bbox_inches='tight',
    )
    plt.close(fig)


def _position_in_range(x, key: str, bounds) -> np.ndarray:
    """Place values of parameter `key` within `bounds`, 0 at the lower and 1 at the upper.

    Log-scaled parameters are placed in log10, as the optimiser normalises them.
    """
    f = np.log10 if variable_is_logarithmic(key) else np.asarray
    lo, hi = f(float(bounds[0])), f(float(bounds[1]))
    with np.errstate(divide='ignore', invalid='ignore'):
        return (f(np.asarray(x, dtype=float)) - lo) / (hi - lo)


def _panel_position(ax, pos, truth_pos, best_pos, labels, best_case: str) -> None:
    """Draw every scored case (one column of `pos` per row), the truth and the best fit."""
    y = np.arange(len(labels))[::-1]
    jitter = np.random.default_rng(42).normal(0, 0.07, pos.shape)
    ax.scatter(
        pos,
        y + jitter,
        s=10,
        color='0.72',
        edgecolors='none',
        zorder=2,
        label='completed cases',
    )
    ax.scatter(
        truth_pos, y, s=300, marker='|', color='k', linewidths=2.2, zorder=3, label='truth'
    )
    ax.scatter(
        best_pos,
        y,
        s=100,
        marker='D',
        color=WONG['vermillion'],
        edgecolors='k',
        linewidths=0.6,
        zorder=4,
        label=f'best fit ({best_case})',
    )

    # Widen past [0, 1] only as far as an out-of-range truth needs
    ax.set_xlim(min(0.0, truth_pos.min()) - 0.04, max(1.0, truth_pos.max()) + 0.04)
    for edge in (0.0, 1.0):
        ax.axvline(edge, color='0.5', lw=0.8, ls='--', zorder=1)
    ax.set_ylim(y.min() - 0.7, y.max() + 0.7)
    ax.set_yticks(y, labels)
    ax.set_xlabel('position within sampled range  (log10 for log-scaled parameters)')
    ax.set_title('Parameters within their sampled range', fontsize=11)
    ax.grid(axis='x', color='0.9', lw=0.6)
    # Below the axis, since every row spans the full width and would be covered
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=3)


def plot_result_parameters(
    cases: pd.DataFrame, pars: dict, truth: dict, directory, best_config=None
):
    """Plot the best-fit parameters against the true parameters, if known.

    Parameters
    ----------
    - cases (pd.DataFrame): Scored cases from `collect_case_observables`.
    - pars (dict): Parameter names and bounds.
    - truth (dict): True value of each parameter.
    - directory (str): Base dir where the inference was performed.
    - best_config (str | Path | None): Path to the best fitting case's config TOML.

    Returns
    ----------
    - None
    """
    par_keys = list(pars.keys())

    ok = cases[~cases['excluded']].copy() if not cases.empty else cases
    if ok.empty:
        log.warning('No scored case to compare with the true parameters; skipping')
        return

    ok[par_keys] = case_parameters(directory, ok, par_keys)
    best = _best_case(ok, best_config)

    pos = np.column_stack([_position_in_range(ok[k], k, pars[k]) for k in par_keys])
    truth_pos = np.array([_position_in_range(truth[k], k, pars[k]) for k in par_keys])
    best_pos = np.array([_position_in_range(best[k], k, pars[k]) for k in par_keys])
    labels = [
        f'{k}\n[{pars[k][0]:g}, {pars[k][1]:g}]'
        + ('  log' if variable_is_logarithmic(k) else '')
        for k in par_keys
    ]

    with plt.rc_context(OBS_STYLE):
        fig, axs = plt.subplots(
            1, 2, figsize=(12.0, max(3.2, 0.8 * len(par_keys) + 1.4)), width_ratios=[1.15, 1.0]
        )
        _panel_position(axs[0], pos, truth_pos, best_pos, labels, str(best['case']))
        _panel_residual(axs[1], labels, 100.0 * (best_pos - truth_pos), float(best['J']))
        axs[1].set_xlabel('(best fit - truth) / sampled range  [%]')
        axs[1].set_title(f'Best-fit parameter error, J = {best["J"]:+.4f}', fontsize=11)
        fig.suptitle(f'{Path(directory).name}: best-fit vs true parameters', fontsize=12.5)
        fig.tight_layout()

    fig.savefig(
        os.path.join(directory, 'plots', f'result_parameters.{fmt}'),
        dpi=dpi,
        bbox_inches='tight',
    )
    plt.close(fig)
