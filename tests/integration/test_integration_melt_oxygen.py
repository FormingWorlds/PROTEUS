"""Integration test: a coupled run keeps the O that sulfide and nitride take from the silicate.

Sources: ``proteus.outgas.melt_oxygen`` and the main loop. The planet of
``input/tutorials/tutorial_melt_oxygen.toml`` freezes from molten to 1 % melt, once with each
setting of ``outgas.calliope.melt_oxygen``, with the real CALLIOPE and dummy modules.
See ``docs/Validation/outgas/melt_oxygen.md``.

Contract clauses checked on every output row:
  - the O of the volatiles less the O from the silicate changes by escape alone
  - the O from the silicate is that of a separate count of the sulfide and the nitride
  - the rock mass stays, and the planet mass counts the O from the silicate once
"""

from __future__ import annotations

import copy

import pytest
from helpers import PROTEUS_ROOT

pytest.importorskip('calliope')

from proteus import Proteus  # noqa: E402
from proteus.utils.constants import secs_per_year  # noqa: E402
from tests.outgas._silicate_atoms import (  # noqa: E402
    WEIGHT,
    nitride_kg,
    oxygen_of,
    silicate_oxygen,
)

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]

# O counted for the S and for the nitride N of the melt with each setting
LAWS = {'none': (0, 0), 'sulfide': (1, 0), 'sulfide_nitride': (1, 1)}
CLOSURE_REL = 1e-12  # relative to the O of the volatiles
SPECIES_REL = 3e-5  # CALLIOPE rounds the molar mass of H2O apart from its atoms by 1.6e-5
SOLVE_REL = 1e-3  # 10 times outgas.solver_rtol of the run


@pytest.fixture(scope='module')
def tracks():
    """Rows of the runs by setting, for 1 figure."""
    return {}


def _count(row, law):
    """O of gas and melt, and O that the silicate gave up under ``law`` [kg]."""
    sulfide, nitride = LAWS[law]
    given = silicate_oxygen(sulfide * row['S2_kg_liquid'], nitride * nitride_kg(row))
    volatile = sum(oxygen_of(row, part) for part in ('atm', 'liquid'))
    return WEIGHT['O'] * volatile, WEIGHT['O'] * given


def _solve_at(runner, row):
    """Gas and melt of the state of ``row`` from a solve at its IW offset, without the terms."""
    from proteus.outgas.wrapper import run_outgassing

    config, state = copy.deepcopy(runner.config), dict(row)
    config.planet.fO2_source, config.outgas.calliope.melt_oxygen = 'user_constant', 'none'
    config.outgas.fO2_shift_IW = row['fO2_shift_IW_derived']
    run_outgassing(runner.directories, config, state, initial=False)
    assert state['O_kg_from_silicate'] == 0.0
    return state


def _figure(tracks):
    """IW offset of the 3 runs, and the gas of the runs without and with both terms."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams['svg.fonttype'] = 'none'
    fig, (ax, gas) = plt.subplots(1, 2, figsize=(9.6, 4.8), layout='constrained')
    column = {law: {k: [r[k] for r in rows] for k in rows[0]} for law, rows in tracks.items()}
    for k, (law, style) in enumerate(zip(LAWS, ('--', '-.', '-'))):
        x, y = column[law]['Phi_global'], column[law]['fO2_shift_IW_derived']
        ax.plot(x, y, style, color=f'C{k}', label=f'"{law}"')
    ax.set(ylabel=r'oxygen fugacity [$\Delta$IW]')
    for k, name in enumerate(('H2', 'H2S', 'SO2')):
        for law, style in (('none', '--'), ('sulfide_nitride', '-')):
            x, y = column[law]['Phi_global'], column[law][f'{name}_bar']
            gas.plot(x, y, style, color=f'C{k + 3}')
    ink = plt.rcParams['text.color']
    keys = [Line2D([], [], color=f'C{k + 3}') for k in range(3)]
    keys += [Line2D([], [], color=ink, ls=style) for style in ('--', '-')]
    names = ['H$_2$', 'H$_2$S', 'SO$_2$', '"none"', '"sulfide_nitride"']
    gas.set(ylabel='partial pressure [bar]', yscale='log', ylim=(1e-3, 2e3))
    for a in (ax, gas):
        a.set(xscale='log', xlim=(1.0, 0.0083), xlabel='melt fraction of the mantle')
        a.set_xticks([1.0, 0.3, 0.1, 0.03, 0.01], ['1', '0.3', '0.1', '0.03', '0.01'])
        a.minorticks_off()
    where = {'loc': 'lower left', 'bbox_to_anchor': (0.0, 1.0), 'frameon': False}
    ax.legend(**where, ncols=1)
    gas.legend(keys, names, **where, ncols=2)
    fig.canvas.draw()
    boxes = [a.get_legend().get_window_extent() for a in (ax, gas)]
    assert not any(box.overlaps(a.get_window_extent()) for box in boxes for a in (ax, gas))
    assert not boxes[0].overlaps(boxes[1])
    return fig


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('law', LAWS)
def test_a_coupled_run_keeps_the_oxygen_of_its_silicate(law, tmp_path, tracks, request):
    """1 Earth mass with 1000 ppmw S and 300 ppmw N from IW-3 to 1 % melt. Reference: 1 O per S
    and 1.5 O per nitride N by a separate count, escape as the only loss, and solves at the set
    offset of the run without the terms, which hold the same O."""
    text = (PROTEUS_ROOT / 'input/tutorials/tutorial_melt_oxygen.toml').read_text()
    assert text.count('"tutorial_melt_oxygen"') == text.count('"sulfide_nitride"') == 1
    text = text.replace('"tutorial_melt_oxygen"', f'"{tmp_path / "run"}"')
    (tmp_path / 'run.toml').write_text(text.replace('"sulfide_nitride"', f'"{law}"'))
    runner = Proteus(config_path=tmp_path / 'run.toml')
    runner.config.params.out.plot_mod = 0
    runner.start(resume=False, offline=True)
    rows = runner.hf_all.to_dict('records')
    assert rows[-1]['Phi_global'] < 0.01 < rows[-2]['Phi_global']  # the run froze

    lost, first = 0.0, rows[0]
    start = first['O_kg_total'] - first['O_kg_from_silicate']
    for before, row in zip([first, *rows[:-1]], rows):
        volatile, given = _count(row, law)
        assert row['O_kg_from_silicate'] == pytest.approx(given, rel=1e-9)
        assert row['O_kg_total'] == pytest.approx(volatile, rel=SPECIES_REL)
        lost += row['esc_rate_O'] * (row['Time'] - before['Time']) * secs_per_year
        moved = row['O_kg_total'] - row['O_kg_from_silicate'] + lost - start
        assert abs(moved) <= CLOSURE_REL * row['O_kg_total'], row['Time']
        elements = row['M_ele'] + row['O_kg_from_silicate']
        assert elements == pytest.approx(sum(row[f'{e}_kg_total'] for e in 'HCNSO'), rel=1e-12)
        assert row['M_planet'] == pytest.approx(row['M_int'] + row['M_ele'], rel=1e-12)
    assert lost > 1e-4 * start  # far above the limit, so an escape that is not counted shows

    for row in (rows[len(rows) // 3], rows[2 * len(rows) // 3], rows[-1]):
        volatile, given = _count(_solve_at(runner, row), law)
        budget = row['O_kg_total'] - row['O_kg_from_silicate']
        assert volatile - given == pytest.approx(budget, abs=SOLVE_REL * volatile)
    tracks[law] = rows
    if len(tracks) == len(LAWS):
        ends = [tracks[name][-1]['fO2_shift_IW_derived'] for name in LAWS]
        assert ends[0] - ends[1] > 1.0 and ends[1] > ends[2]  # each term leaves less O
        request.getfixturevalue('validation_plot')(
            lambda: _figure(tracks), 'outgas_melt_oxygen_run'
        )
