"""Validation of the O of sulfide and nitride for 67 planets that freeze from molten to 1 % melt.

Module under test: ``proteus.outgas`` with the real CALLIOPE and ``outgas.calliope.melt_oxygen``.
The reference is the offset of a separate search, stored in
``tests/data/outgas/melt_oxygen_planets.json``. See ``docs/Validation/outgas/melt_oxygen.md``.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip('calliope')

from ._melt_oxygen_path import PLANETS, TABLE, Planet  # noqa: E402

pytestmark = [pytest.mark.slow, pytest.mark.timeout(1800)]

LAWS = ('none', 'sulfide', 'sulfide_nitride')
ROOT_DEX = 1e-3
SHOWN = (1, 3, 4, 5)  # states of the figure: 50, 10, 5 and 1 % melt


@pytest.fixture(scope='module')
def grid():
    """Rows of each planet by setting, for the last case and the figure."""
    return {}


def _check_sign(grid):
    """The shift by the 2 terms has the sign of the O that the silicate took back or gave up."""
    shift, given = np.empty((2, len(PLANETS), len(TABLE['states'])))
    for i, name in enumerate(PLANETS):
        off, on = grid['none'][name], grid['sulfide_nitride'][name]
        shift[i] = [
            b['fO2_shift_IW_derived'] - a['fO2_shift_IW_derived']
            for a, b in zip(off[1:], on[1:])
        ]
        budget = on[0]['O_kg_seed'] + on[0]['O_kg_seed_from_silicate']
        start = on[0]['O_kg_seed_from_silicate']
        given[i] = [(row['O_kg_from_silicate'] - start) / budget for row in on[1:]]
    clear = np.abs(shift) > 1e-4
    assert clear.sum() > 200
    assert (np.sign(shift[clear]) == np.sign(given[clear])).all()
    return shift


def _figure(grid, shift):
    """How much more reduced each planet is with the 2 terms, against its O at the start.

    A planet with a share below 1e-4 is drawn at 1e-4."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows = [grid['sulfide_nitride'][name] for name in PLANETS]
    share = np.array([row[0]['O_kg_seed_from_silicate'] / row[0]['O_kg_seed'] for row in rows])
    fig, axes = plt.subplots(
        2, 2, figsize=(8.6, 7.4), sharex=True, sharey=True, layout='constrained'
    )
    for ax, k in zip(axes.flat, SHOWN):
        full = np.array([row[k + 1]['melt_overfull'] == 1 for row in rows])
        x, y = np.maximum(share, 1e-4), -shift[:, k]
        ax.axhline(0.0, color=plt.rcParams['text.color'], lw=0.8)
        ax.plot(x[~full], y[~full], 'o', ms=5, color='C0')
        ax.plot(x[full], y[full], 'o', ms=5, mfc='none', color='C1')
        ax.set(xscale='log', xlim=(6e-5, 1e3))
        ax.set_yscale('symlog', linthresh=0.01, linscale=0.6)
        ax.set_yticks([-10, -1, -0.1, 0, 0.1, 1, 10], '-10 -1 -0.1 0 0.1 1 10'.split())
        ax.set(ylim=(-20, 20), xticks=[1e-4, 1e-2, 1, 1e2])
        ax.minorticks_off()
        ax.set_title(f'{100 * TABLE["states"][k][0]:g} % melt', loc='left')
    fig.supxlabel('O from the silicate / O of the volatiles, at the start')
    fig.supylabel('more reduced by [dex]')
    handles = [
        Line2D([], [], marker='o', ls='', ms=5, color='C0', label='melt inside its limits'),
        Line2D([], [], marker='o', ls='', ms=5, mfc='none', color='C1', label='overfull melt'),
    ]
    fig.legend(handles=handles, loc='outside upper center', ncols=2, frameon=False)
    return fig


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('law', LAWS)
def test_67_planets_have_the_offsets_of_the_separate_search(law, tmp_path, grid, request):
    """6 states of each planet under the setting ``law``: the derived offset is the stored root
    within 0.001 dex. The last setting also checks the sign of the shift by the 2 terms."""
    grid[law] = {}
    for name, inputs in PLANETS.items():
        planet = Planet(inputs, tmp_path, law)
        for phi, T in TABLE['states']:
            planet.step(phi, T)
        grid[law][name] = planet.rows
        for row, root in zip(planet.rows[1:], TABLE['roots'][law][name]):
            offset = row['fO2_shift_IW_derived']
            if root is None:  # the search ends at IW+13
                assert offset > 13.0, name
            else:
                assert offset == pytest.approx(root, abs=ROOT_DEX), (name, row['Phi_global'])
    if len(grid) == len(LAWS):
        shift = _check_sign(grid)
        request.getfixturevalue('validation_plot')(
            lambda: _figure(grid, shift), 'outgas_melt_oxygen_map', kind='map'
        )
