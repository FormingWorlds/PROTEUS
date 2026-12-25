"""
Unit tests for the posterior corner plot in ``src/proteus/inference/plot_posterior.py``.

A utility module (see ``tests/AGENTS.md``, "Physics modules"), so exempt from
the physics-invariant requirement. Covers the reflected density estimate, the
credible-region levels, the panels the density grid cannot resolve, the legend,
and the written plot.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('torch')
pytest.importorskip('botorch')
pytest.importorskip('gpytorch')

import proteus.inference.plot_posterior as plot_posterior_mod  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


# ---------------------------------------------------------------------------
# plot_result_posterior
# ---------------------------------------------------------------------------


def test_reflected_kde_keeps_uniform_mass_inside_the_cube():
    """Uniform samples give density about 1 everywhere, bounds included; an unreflected
    KDE drops to about half at a bound, and the reflected one integrates to 1.
    """
    from scipy.stats import gaussian_kde

    rng = np.random.default_rng(0)
    U = rng.random((4000, 1))
    g = np.linspace(0, 1, 201)[:, None]
    dens = plot_posterior_mod._reflected_kde(U, g)

    np.testing.assert_allclose(dens[[0, 100, -1]], 1.0, atol=0.15)
    assert gaussian_kde(U.T)(np.array([[0.0]]))[0] < 0.65  # unreflected
    assert np.trapezoid(dens, g[:, 0]) == pytest.approx(1.0, abs=0.02)


def test_reflected_kde_keeps_uniform_mass_in_a_corner_of_the_square():
    """Uniform samples in the unit square give density about 1 at the corner (0, 0), the edge
    midpoint (0.5, 0) and the centre. At the corner the unreflected kernel and each single-axis
    reflection hold a quarter of the mass, so leaving out the corner term gives about 0.75.
    """
    import itertools

    from scipy.stats import gaussian_kde

    rng = np.random.default_rng(0)
    U = rng.random((4000, 2))
    pts = np.array([[0.0, 0.0], [0.5, 0.0], [0.5, 0.5]])
    dens = plot_posterior_mod._reflected_kde(U, pts)
    np.testing.assert_allclose(dens, 1.0, atol=0.12)

    # The plausible wrong version: reflections in one axis at a time, no corner terms
    kde = gaussian_kde(U.T)
    maps = (lambda x: x, lambda x: -x, lambda x: 2 - x)
    no_corner = sum(
        kde(np.column_stack([f(pts[:, i]) for i, f in enumerate(fs)]).T)
        for fs in itertools.product(maps, repeat=2)
        if sum(f is not maps[0] for f in fs) <= 1
    )
    assert no_corner[0] == pytest.approx(0.75, abs=0.1)
    assert dens[0] - no_corner[0] > 0.15
    # Away from the corners both agree, so the difference is the corner term alone
    assert no_corner[2] == pytest.approx(dens[2], rel=1e-6)


def test_mass_levels_enclose_the_requested_probability():
    """On a gridded 2-D standard normal, the region above each level holds 95 and 68%
    of the mass; the 68% region is the 1.515-sigma circle, not the 1-sigma one (39%).
    """
    x = np.linspace(-5, 5, 401)
    XX, YY = np.meshgrid(x, x)
    Z = np.exp(-0.5 * (XX**2 + YY**2))
    l95, l68 = plot_posterior_mod._mass_levels(Z)

    for level, mass in ((l95, 0.95), (l68, 0.68)):
        assert Z[Z >= level].sum() / Z.sum() == pytest.approx(mass, abs=0.005)
    r68 = np.sqrt(-2 * np.log(l68))
    assert r68 == pytest.approx(np.sqrt(-2 * np.log(0.32)), rel=0.01)
    assert abs(r68 - 1.0) > 0.4


@pytest.mark.parametrize(
    'truth',
    [{'interior_struct.core_frac': 0.4, 'planet.elements.H_budget': 5e3}, None],
    ids=['with-truth', 'without-truth'],
)
def test_plot_result_posterior_writes_the_corner_plot(tmp_path, monkeypatch, truth):
    """The corner plot is written with and without a truth, including a log-scaled
    parameter and evaluations on a bound.
    """
    import torch

    monkeypatch.setattr(plot_posterior_mod, 'POST_GRID', 30)
    (tmp_path / 'plots').mkdir()
    pars = {'interior_struct.core_frac': [0.3, 0.7], 'planet.elements.H_budget': [1e3, 2e4]}
    rng = np.random.default_rng(1)
    samples = pd.DataFrame(
        {
            'interior_struct.core_frac': rng.uniform(0.35, 0.45, 300),
            'planet.elements.H_budget': rng.uniform(4e3, 6e3, 300),
        }
    )
    X = torch.tensor(np.vstack([rng.random((20, 2)), [[0.0, 1.0]]]), dtype=torch.double)
    Y = torch.tensor(-rng.random((21, 1)), dtype=torch.double)

    figs = []
    monkeypatch.setattr(plot_posterior_mod.plt, 'close', figs.append)
    plot_posterior_mod.plot_result_posterior(
        samples, {'X': X, 'Y': Y}, 10, pars, truth, tmp_path
    )

    out = tmp_path / 'plots' / f'result_posterior.{plot_posterior_mod.fmt}'
    assert out.stat().st_size > 10_000
    # Lower triangle only, and H (log-scaled) on a log axis in its row and column
    visible = [ax for ax in figs[0].axes if ax.get_visible()]
    assert len(visible) == 3
    assert [ax.get_xscale() for ax in visible] == ['linear', 'linear', 'log']
    assert visible[1].get_yscale() == 'log'
    figs[0].clf()


@pytest.mark.parametrize(
    'loss, label',
    [
        (None, 'χ² = 4.2'),
        (('huber', 1.345), '−2 ln L = 4.2'),
        (('student-t', 4.0), '−2 ln L = 4.2'),
    ],
    ids=['chi-squared', 'huber', 'student-t'],
)
def test_posterior_legend_names_the_best_fit_sum_by_objective(loss, label):
    """The best-fit entry calls the sum chi-squared only for the chi-2 objective; under
    Huber or Student-t it is -2 ln L, which a chi-squared label would misreport.
    """
    from matplotlib.figure import Figure

    fig = Figure()
    plot_posterior_mod._posterior_legend(fig, 10, 5, 4.2, False, loss)
    texts = [t.get_text() for t in fig.legends[0].get_texts()]

    best = [t for t in texts if t.startswith('best fit')]
    assert best == [f'best fit ({label}), dotted on diagonal']
    assert ('χ²' in best[0]) == (loss is None)


@pytest.mark.parametrize(
    'narrow, expected',
    [('both', 'a, a vs b, b'), ('b', 'a vs b, b')],
    ids=['narrow-posterior', 'constant-parameter'],
)
def test_plot_result_posterior_draws_unresolved_panels_without_contours(
    tmp_path, monkeypatch, caplog, narrow, expected
):
    """A posterior narrower than the density grid, or constant in one parameter, made the
    95 and 68% levels coincide and matplotlib raise; such a panel is drawn as the median and
    named in one warning, while a resolved parameter keeps its density."""
    import torch

    monkeypatch.setattr(plot_posterior_mod, 'POST_GRID', 30)
    (tmp_path / 'plots').mkdir()
    rng = np.random.default_rng(0)
    pars = {'a': [0.0, 1.0], 'b': [0.0, 1.0]}
    wide = 0.5 + 0.1 * rng.standard_normal(2000)
    samples = pd.DataFrame(
        {
            'a': 0.7 + 1e-4 * rng.standard_normal(2000) if narrow == 'both' else wide,
            'b': 0.25 + 1e-4 * rng.standard_normal(2000) if narrow == 'both' else 0.3,
        }
    )
    X = torch.tensor(rng.random((20, 2)), dtype=torch.double)
    Y = torch.tensor(-rng.random((20, 1)), dtype=torch.double)
    with caplog.at_level('WARNING', logger='fwl.proteus.inference.plot_posterior'):
        plot_posterior_mod.plot_result_posterior(
            samples, {'X': X, 'Y': Y}, 10, pars, None, tmp_path
        )
    assert (
        tmp_path / 'plots' / f'result_posterior.{plot_posterior_mod.fmt}'
    ).stat().st_size > 10_000
    warnings = [r.getMessage() for r in caplog.records if 'too narrow' in r.getMessage()]
    assert warnings == [
        f'Posterior too narrow for the {plot_posterior_mod.POST_GRID}-point density grid in '
        f'{expected}; drawn as its median and 95% range'
    ]


def test_density_2d_resolves_a_wide_posterior_and_not_a_narrow_one():
    """The levels of a posterior of sd 0.1 are distinct; at sd 1e-4 the grid cannot hold
    them apart and _density_2d returns None instead of levels that make contourf raise."""
    rng = np.random.default_rng(0)
    g = np.linspace(0, 1, 60)
    wide = plot_posterior_mod._density_2d(0.5 + 0.1 * rng.standard_normal((2000, 2)), g)
    assert wide is not None and wide[1][0] < wide[1][1]
    assert (
        plot_posterior_mod._density_2d(0.5 + 1e-4 * rng.standard_normal((2000, 2)), g) is None
    )
