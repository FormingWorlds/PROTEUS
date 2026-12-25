"""Posterior corner plot: 68 and 95% credible regions from a reflected KDE of the posterior
samples, with every scored evaluation, the best fit and, if known, the truth drawn on top.
"""

from __future__ import annotations

import itertools
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde

from proteus.inference.objective import BAD_OBJ_VALUE
from proteus.inference.plot import dpi, fmt
from proteus.inference.plot_fit import OBS_STYLE, WONG
from proteus.inference.transforms import normalize_parameters, unnormalize_parameters
from proteus.utils.coupler import variable_is_logarithmic
from proteus.utils.plot import get_label

log = logging.getLogger('fwl.' + __name__)

# Posterior corner plot: fills of the 95 and 68% regions, and KDE grid points per axis
POST_FILLS = ['#cfe3f1', '#7fb3d9']
POST_GRID = 120


def _reflected_kde(U: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Gaussian KDE of unit-cube samples U (n, k) at points G (m, k), reflected at 0 and 1
    in every dimension so that mass against a bound stays inside the cube."""
    kde = gaussian_kde(U.T)
    maps = (lambda x: x, lambda x: -x, lambda x: 2 - x)
    return sum(
        kde(np.column_stack([f(G[:, i]) for i, f in enumerate(fs)]).T)
        for fs in itertools.product(maps, repeat=U.shape[1])
    )


def _mass_levels(Z: np.ndarray, masses=(0.95, 0.68)) -> list[float]:
    """Density thresholds that enclose the given probability masses of a gridded density."""
    z = np.sort(Z.ravel())[::-1]
    c = np.cumsum(z) / z.sum()
    return [z[np.searchsorted(c, m)] for m in masses]


def _density_1d(U: np.ndarray, g: np.ndarray) -> np.ndarray | None:
    """Reflected KDE of U (n, 1) on the grid g, or None where the grid cannot resolve it:
    a posterior narrower than the grid spacing, or one that gaussian_kde rejects."""
    try:
        dens = _reflected_kde(U, g[:, None])
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not np.isfinite(dens).all() or (dens > 0.05 * dens.max()).sum() < 3:
        return None
    return dens


def _density_2d(U: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, list[float]] | None:
    """Reflected KDE of U (n, 2) on the g x g grid and its 95 and 68% levels, or None where
    the grid cannot resolve the posterior, so that the two levels coincide."""
    G0, G1 = np.meshgrid(g, g)
    try:
        Z = _reflected_kde(U, np.column_stack([G0.ravel(), G1.ravel()])).reshape(G0.shape)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not np.isfinite(Z).all() or Z.max() <= 0:
        return None
    l95, l68 = _mass_levels(Z)
    return (Z, [l95, l68]) if l95 < l68 else None


def _padded(bounds, log_axis: bool, frac: float = 0.03) -> tuple[float, float]:
    """Axis limits a few percent beyond the bounds, so points on a bound stay visible."""
    lo, hi = bounds
    if log_axis:
        f = (hi / lo) ** frac
        return lo / f, hi * f
    return lo - frac * (hi - lo), hi + frac * (hi - lo)


def _posterior_axes(ax, i: int, j: int, keys: list, pars: dict):
    """Limits a little past the bounds (dotted), scales, ticks and labels of one corner panel."""
    n = len(keys)
    for k, a in [(keys[j], 'x')] + ([(keys[i], 'y')] if i != j else []):
        log_axis = variable_is_logarithmic(k)
        getattr(ax, f'set_{a}lim')(*_padded(pars[k], log_axis))
        for v in pars[k]:
            (ax.axvline if a == 'x' else ax.axhline)(v, color='0.75', lw=0.5, ls=':', zorder=0)
        if log_axis:
            getattr(ax, f'set_{a}scale')('log')
        else:
            getattr(ax, f'{a}axis').set_major_locator(MaxNLocator(4, prune='both'))
    if i == n - 1:
        ax.set_xlabel(get_label(keys[j]))
    else:
        ax.tick_params(labelbottom=False)
    if j == 0 and i > 0:
        ax.set_ylabel(get_label(keys[i]))
    elif i != j:
        ax.tick_params(labelleft=False)


def _posterior_legend(
    fig, n_init: int, n_bo: int, S_best: float, truth: bool, loss: tuple | None = None
):
    """Legend of the posterior corner plot; S_best is labelled chi-squared, or -2 ln L for `loss`."""
    S_label = 'χ²' if loss is None else '−2 ln L'
    blue = WONG['blue']
    handles = [
        plt.Rectangle((0, 0), 1, 1, fc=POST_FILLS[1], ec=blue, label='posterior, 68% region'),
        plt.Rectangle(
            (0, 0), 1, 1, fc=POST_FILLS[0], ec=blue, lw=0.6, label='posterior, 95% region'
        ),
        plt.Line2D(
            [],
            [],
            marker='s',
            ls='',
            mfc='none',
            mec='0.55',
            label=f'initial samples ({n_init})',
        ),
        plt.Line2D(
            [], [], marker='o', ls='', ms=3, color='0.15', alpha=0.6, label=f'BO steps ({n_bo})'
        ),
        plt.Line2D(
            [],
            [],
            marker='D',
            ls='',
            ms=6,
            mfc='white',
            mec='k',
            label=f'best fit ({S_label} = {S_best:.3g}), dotted on diagonal',
        ),
    ]
    if truth:
        handles.append(
            plt.Line2D(
                [],
                [],
                marker='*',
                ls='',
                ms=12,
                color=WONG['vermillion'],
                mec='k',
                label='truth',
            )
        )
    fig.legend(
        handles=handles,
        loc='upper right',
        bbox_to_anchor=(0.95, 0.93),
        frameon=False,
        fontsize=10,
    )


def plot_result_posterior(
    samples: pd.DataFrame,
    D: dict,
    n_init: int,
    pars: dict,
    truth: dict | None,
    directory,
    loss: tuple[str, float] | None = None,
):
    """Corner plot of the posterior as 68 and 95% credible regions, with every scored
    evaluation, the best fit and, if known, the truth drawn on top.

    Parameters
    ----------
    - samples (pd.DataFrame): Posterior samples in config units, one column per parameter.
    - D (dict): Study data, 'X' in the unit cube and 'Y'; the first n_init rows are initial.
    - n_init (int): Number of initial samples.
    - pars (dict): Parameter names and bounds.
    - truth (dict | None): True value of each parameter.
    - directory (str): Base dir where the inference was performed.
    - loss (tuple[str, float] | None): Objective name and parameter; None for chi-squared.
    """
    keys = list(pars)
    n = len(keys)
    bounds = torch.tensor([pars[k] for k in keys], dtype=torch.double).T
    Up = normalize_parameters(torch.tensor(samples[keys].to_numpy()), bounds, keys).numpy()
    X = unnormalize_parameters(D['X'], bounds, keys).numpy()
    y = D['Y'].numpy().ravel()
    scored = y > BAD_OBJ_VALUE
    init = np.arange(len(y)) < n_init
    best = X[np.argmax(y)]
    g = np.linspace(0, 1, POST_GRID)
    grid = unnormalize_parameters(
        torch.tensor(np.tile(g[:, None], (1, n))), bounds, keys
    ).numpy()
    tv = [truth[k] for k in keys] if truth is not None else None
    red = WONG['vermillion']
    lo, med, hi = np.percentile(samples[keys].to_numpy(), [2.5, 50, 97.5], axis=0)
    unresolved = []

    with plt.rc_context(OBS_STYLE | {'font.size': 9}):
        fig, axs = plt.subplots(n, n, figsize=(11, 11), squeeze=False)
        for i, j in itertools.product(range(n), range(n)):
            ax = axs[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            if i == j:
                dens = _density_1d(Up[:, [j]], g)
                if dens is None:
                    unresolved.append(keys[j])
                    ax.axvline(med[j], color=WONG['blue'], lw=1.2)
                else:
                    ax.fill_between(grid[:, j], dens, color=POST_FILLS[1], lw=0)
                    ax.plot(grid[:, j], dens, color=WONG['blue'], lw=1.2)
                    ax.set_ylim(0, dens.max() * 1.1)
                ax.axvline(best[j], color='k', lw=0.8, ls=':')
                if tv is not None:
                    ax.axvline(tv[j], color=red, lw=1.2)
                ax.set_yticks([])
            else:
                density = _density_2d(Up[:, [j, i]], g)
                if density is None:
                    unresolved.append(f'{keys[j]} vs {keys[i]}')
                    err = [[[med[k] - lo[k]], [hi[k] - med[k]]] for k in (j, i)]
                    ax.errorbar(
                        med[j],
                        med[i],
                        xerr=err[0],
                        yerr=err[1],
                        fmt='o',
                        ms=3,
                        color=WONG['blue'],
                        lw=0.9,
                        zorder=2,
                    )
                else:
                    Z, levels = density
                    RX, RY = np.meshgrid(grid[:, j], grid[:, i])
                    ax.contourf(
                        RX, RY, Z, levels=[*levels, Z.max() * 1.01], colors=POST_FILLS, zorder=1
                    )
                    ax.contour(
                        RX,
                        RY,
                        Z,
                        levels=levels,
                        colors=WONG['blue'],
                        linewidths=[0.6, 0.9],
                        zorder=2,
                    )
                s = scored & init
                ax.scatter(
                    X[s, j], X[s, i], s=10, marker='s', fc='none', ec='0.55', lw=0.5, zorder=3
                )
                s = scored & ~init
                ax.scatter(X[s, j], X[s, i], s=4, color='0.15', alpha=0.45, lw=0, zorder=3)
                if tv is not None:
                    ax.axvline(tv[j], color=red, lw=0.7, ls='--', zorder=4)
                    ax.axhline(tv[i], color=red, lw=0.7, ls='--', zorder=4)
                    ax.scatter(
                        tv[j], tv[i], marker='*', s=150, color=red, ec='k', lw=0.6, zorder=6
                    )
                ax.scatter(
                    best[j], best[i], marker='D', s=30, fc='white', ec='k', lw=0.9, zorder=7
                )
            _posterior_axes(ax, i, j, keys, pars)

        if unresolved:
            log.warning(
                f'Posterior too narrow for the {POST_GRID}-point density grid in '
                f'{", ".join(unresolved)}; drawn as its median and 95% range'
            )
        _posterior_legend(fig, n_init, len(y) - n_init, 10 ** -y.max(), tv is not None, loss)
        fig.subplots_adjust(
            left=0.08, right=0.97, bottom=0.07, top=0.97, wspace=0.07, hspace=0.07
        )
        fig.savefig(os.path.join(directory, 'plots', f'result_posterior.{fmt}'), dpi=dpi)
        plt.close(fig)
