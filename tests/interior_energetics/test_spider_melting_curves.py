"""Pressure range of the melting curves in SPIDER, against SPIDER's own table lookups.

Source under test: ``_melting_interval_is_valid`` and ``_check_melting_interval`` in
``proteus.interior_energetics.spider``, on the full tables that
``_provide_spider_eos_tables`` writes for a run.

See ``docs/Validation/interior_energetics/spider.md``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from helpers import PROTEUS_ROOT

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

REFERENCE = PROTEUS_ROOT / 'tests/validation/data/spider_melting_curves/spider_7c120115.csv'
# Highest pressure [GPa], on a grid of 0.01 GPa, with a positive heat capacity in SPIDER.
HIGHEST_GPA = {'Wolf_Bower+2018': 474.05, 'Monteux+600': 616.86, 'Monteux-600': 862.07}


@pytest.fixture(scope='module')
def tables(tmp_path_factory):
    """Return a function that puts one melting curve on the tables of a run."""
    from proteus.data import LOOKUP_WOLF_BOWER_2018_1TPA, fetch_dataset
    from proteus.interior_energetics.wrapper import _provide_spider_eos_tables
    from proteus.utils.data import GetFWLData, download_melting_curves

    fetch_dataset(LOOKUP_WOLF_BOWER_2018_1TPA, data_root=GetFWLData())
    out, dirs = str(tmp_path_factory.mktemp('spider')), {}

    def provide(curve):
        """Derive the entropy curves of ``curve`` and return the 3 table paths."""
        config = SimpleNamespace(interior_struct=SimpleNamespace(melting_dir=curve))
        download_melting_curves(config)
        _provide_spider_eos_tables(config, out, dirs)
        return dirs['spider_liquidus_ps'], dirs['spider_solidus_ps'], dirs['spider_eos_dir']

    return provide


def _figure(gaps):
    """Plot the entropy and temperature gaps between the melting curves."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True)
    for (curve, (P, dS, dT, P_ref, dS_ref, dT_ref)), style in zip(
        gaps.items(), ('-', '--', '-.')
    ):
        for ax, gap, ref in zip(axes, (dS, dT), (dS_ref, dT_ref)):
            (line,) = ax.plot(P, gap, style, label=curve)
            ax.plot(P_ref, ref, 'o', ms=4, mfc='none', color=line.get_color())
    for ax in axes:
        ax.axhline(0, lw=0.8, color=plt.rcParams['axes.edgecolor'])
    axes[0].set_ylabel('Entropy gap\n[J/(kg K)]', fontsize=11)
    axes[1].set_ylabel('Temperature gap\n[K]', fontsize=11)
    axes[1].set_xlabel('Pressure [GPa]', fontsize=11)
    for ax in axes:
        ax.tick_params(labelsize=10)
        ax.grid(False)
        ax.locator_params(nbins=5)
    handles = axes[0].get_legend_handles_labels()
    legend = fig.legend(*handles, loc='upper center', ncol=3, frameon=False, fontsize=10)
    fig.align_ylabels(axes)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.canvas.draw()
    texts = [legend, *(ax.yaxis.label for ax in axes), axes[1].xaxis.label]
    boxes = [artist.get_window_extent() for artist in (*texts, *axes)]
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[:i])
    return fig


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_melting_curves_cross_where_the_heat_capacity_of_spider_turns_negative(
    tables, validation_plot
):
    """Compare entropies, temperatures and the accepted range with SPIDER 7c120115."""
    from proteus.interior_energetics import spider
    from proteus.interior_energetics.common import InitialConditionError

    ref = np.genfromtxt(
        REFERENCE, delimiter=',', skip_header=5, names=True, dtype=None, encoding='utf-8'
    )
    gaps = {}
    for curve, highest in HIGHEST_GPA.items():
        paths = tables(curve)
        rows = ref[ref['curve'] == curve]
        P = rows['pressure_GPa'] * 1e9
        fine = np.r_[0:20:5, 20:1000:20] * 1e9
        lookup = {}
        for path, phase, name in (
            (paths[0], 'melt', 'liquidus'),
            (paths[1], 'solid', 'solidus'),
        ):
            P_curve, S_curve, T = spider._load_phase_boundary(
                path, f'{paths[2]}/temperature_{phase}.dat', curve
            )
            for key, p in (('ref', P), ('fine', fine)):
                S = np.interp(p, P_curve, S_curve)
                lookup[name, key] = S, T((p, np.clip(S, T.grid[1][0], T.grid[1][-1])))
            np.testing.assert_allclose(lookup[name, 'ref'][0], rows[f'S_{name}'], rtol=1e-8)
            np.testing.assert_allclose(lookup[name, 'ref'][1], rows[f'T_{name}'], rtol=1e-8)

        valid = spider._melting_interval_is_valid(P, *paths)
        np.testing.assert_array_equal(valid, rows['cp_midpoint'] > 0)
        assert P[valid].max() / 1e9 == pytest.approx(highest, abs=1e-6)
        assert P[~valid].min() / 1e9 == pytest.approx(highest + 0.01, abs=1e-6)

        spider._check_melting_interval(np.array([0.0, highest * 1e9]), *paths, curve)
        with pytest.raises(InitialConditionError, match=f'only up to {highest:.2f} GPa'):
            spider._check_melting_interval(
                np.array([0.0, (highest + 0.01) * 1e9]), *paths, curve
            )

        gap = {
            k: np.subtract(lookup['liquidus', k], lookup['solidus', k]) for k in ('ref', 'fine')
        }
        # The entropy gap alone does not show the crossing.
        first = np.flatnonzero(~valid)[0]
        assert gap['ref'][0][first] > 1000 and gap['ref'][1][first] < 0
        shown = np.isclose(P % 200e9, 0)
        gaps[curve] = (
            fine / 1e9,
            *gap['fine'],
            P[shown] / 1e9,
            *(g[shown] for g in gap['ref']),
        )

    validation_plot(lambda: _figure(gaps), 'interior_energetics_spider_melting_curves')
