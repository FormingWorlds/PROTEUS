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
# Pressure [GPa] at which the liquidus reaches the last entropy of the melt table.
TABLE_END_GPA = {'Wolf_Bower+2018': 398, 'Monteux+600': 539, 'Monteux-600': 714}
# Relative limit [1] of interpolation and rounding errors in the temperature lookup of PROTEUS.
ROUNDING = 1e-10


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


def _figure(curves):
    """Plot the error of the liquidus and the heat capacity in the mush."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True)
    for (curve, (P, lines, P_ref, points)), marker in zip(curves.items(), 'os^'):
        end = TABLE_END_GPA[curve]
        used, refused = P <= end, P >= end  # both line styles meet at the limit
        for ax, line, point in zip(axes, lines, points):
            (drawn,) = ax.plot(P[used], line[used], label=curve)
            style = dict(color=drawn.get_color(), marker=marker, ms=5, mfc='none')
            ax.plot(P[refused], line[refused], ':', color=drawn.get_color())
            ax.plot(P_ref, point, ls='none', **style)
    axes[0].set_ylabel('Liquidus error\n[K]', fontsize=11)
    axes[1].set_ylabel('Heat capacity\n[kJ/(kg K)]', fontsize=11)
    axes[1].set_ylim(0, 100)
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
def test_spider_follows_a_melting_curve_until_the_melt_table_ends(tables, validation_plot):
    """Compare the liquidus with SPIDER 7c120115 and with the P-T file of the curve."""
    from proteus.interior_energetics import spider
    from proteus.interior_energetics.common import InitialConditionError
    from proteus.utils.data import resolve_melting_curve_files

    ref = np.genfromtxt(
        REFERENCE, delimiter=',', skip_header=5, names=True, dtype=None, encoding='utf-8'
    )
    curves = {}
    for curve, end in TABLE_END_GPA.items():
        paths = tables(curve)
        rows = ref[ref['curve'] == curve]
        P = rows['pressure_GPa']
        states = spider._phase_boundary_states(P * 1e9, *paths)
        for (S, T, _), name in zip(states, ('liquidus', 'solidus')):
            np.testing.assert_allclose(S, rows[f'S_{name}'], rtol=1e-8, err_msg=name)
            np.testing.assert_allclose(T, rows[f'T_{name}'], rtol=1e-8, err_msg=name)

        valid = spider._melting_interval_is_valid(P * 1e9, *paths)
        np.testing.assert_array_equal(valid, P < end)
        spider._check_melting_interval(np.array([0.0, end - 0.01]) * 1e9, *paths, curve)
        with pytest.raises(InitialConditionError, match=f'down to {end - 0.01:.2f} GPa'):
            spider._check_melting_interval(np.array([0.0, end]) * 1e9, *paths, curve)

        solidus, liquidus = resolve_melting_curve_files(curve)
        np.testing.assert_allclose(
            rows['T_solidus'], np.interp(P * 1e9, *np.loadtxt(solidus).T), rtol=0, atol=0.01
        )
        file = np.loadtxt(liquidus).T
        error = rows['T_liquidus'] - np.interp(P * 1e9, *file)
        # The file has a node at each GPa; the table ends inside the last interval below ``end``.
        assert np.abs(error[P < end - 1]).max() < 0.01
        assert np.abs(error[P < end]).max() < 6.0
        assert np.all(rows['cp_midpoint'][valid] > 0)
        if curve != 'Wolf_Bower+2018':  # this file lies on the edge of the melt table
            assert error[P > end + 40].max() < -150

        fine = np.unique(np.r_[np.arange(0, 999, 20.0), 470, 610, end])
        (Sl, Tl, _), (Ss, Ts, _) = spider._phase_boundary_states(fine * 1e9, *paths)
        with np.errstate(divide='ignore'):
            cp = (Sl - Ss) * (Ts + Tl) / 2 / (Tl - Ts)
        cp[(cp <= 0) | (cp > 3e5)] = np.nan
        published = np.interp(fine * 1e9, *file)
        used = fine < end
        np.testing.assert_allclose(Tl[used], published[used], rtol=ROUNDING, atol=0)
        # Rounding differs per platform, so the plot shows it as 0.
        same = np.isclose(Tl, published, rtol=ROUNDING, atol=0)
        line = np.where(same, 0.0, Tl - published)
        shown = np.isclose(P % 150, 0)
        positive = np.where(
            np.abs(rows['cp_midpoint'] - 5e4) < 5e4, rows['cp_midpoint'], np.nan
        )
        curves[curve] = (
            fine,
            (line, cp / 1e3),
            P[shown],
            (error[shown], positive[shown] / 1e3),
        )

    validation_plot(lambda: _figure(curves), 'interior_energetics_spider_melting_curves')
