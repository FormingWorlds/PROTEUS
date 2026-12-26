"""Validation of the O that dissolved sulfide and nitride set free, along the steps of a run.

Module under test: ``proteus.outgas.melt_oxygen`` with the start mode, the trapping, the escape
and the outgassing step of PROTEUS, and the real CALLIOPE. A planet cools, freezes, traps melt,
loses gas and melts again. The atoms are counted by ``_silicate_atoms``, which uses no function
and no O column of the code. See ``docs/Validation/outgas/melt_oxygen.md``.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

pytest.importorskip('calliope')

from ._melt_oxygen_path import (  # noqa: E402
    PLANETS,
    TABLE,
    Planet,
    config_of,
    start_row,
)
from ._silicate_atoms import (  # noqa: E402
    WEIGHT,
    NitrideLedger,
    nitride_kg,
    oxygen_of,
    silicate_oxygen,
)

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]

LAWS = {'none': '--', 'sulfide': '-.', 'sulfide_nitride': '-'}
STATES = [tuple(state) for state in TABLE['states']]  # melt fraction, temperature [K]
T_SEED = 2173.0
RESERVOIRS = (
    '_kg_atm',
    '_kg_liquid',
    '_kg_solid',
    '_kg_trapped',
    '_kg_total',
    '_from_silicate',
)
# CALLIOPE rounds the molar mass of H2O apart from the sum of its atoms by 1.6e-5
SPECIES_REL = 3e-5
CLOSED_FORM_REL, ROOT_DEX, COUNT_REL, RETURN_DEX = 1e-6, 1e-3, 1e-9, 1e-6
STORED_DEX = 1e-4  # what that rounding moves the root of the atom count by, at most 5e-5


def _volatile_o(row):
    """O of gas, melt and trapped melt [mol], from the masses of the species."""
    return sum(oxygen_of(row, part) for part in ('atm', 'liquid', 'trapped'))


def _legends_clear(fig):
    """Assert that no legend or free text covers a point of a line or a band; close the figure."""
    import matplotlib.pyplot as plt

    fig.canvas.draw()
    for ax in fig.axes:
        boxes = [t.get_window_extent() for t in ax.texts]
        boxes += [ax.get_legend().get_window_extent()] if ax.get_legend() else []
        marks = [line.get_transform().transform(line.get_xydata()) for line in ax.get_lines()]
        for box in boxes:
            for xy in marks:
                fine = [np.linspace(a, b, 200) for a, b in zip(xy[:-1], xy[1:])]
                assert not any(box.contains(*p) for p in np.vstack([xy, *fine]))
            for band in ax.collections:
                for path in band.get_paths():
                    xy = band.get_transform().transform(path.vertices)
                    assert not any(box.contains(*p) for p in xy)
    plt.close(fig)


# IW offset of the start; S and N [ppmw of the mantle], for 1 Earth mass with 150 ppmw H, 50 C
STARTS = [(0, 200, 2), (-2, 200, 2), (-3, 200, 20), (-3, 50, 40), (1, 1000, 2), (-1, 750, 75)]


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_a_frozen_mantle_took_back_the_o_of_its_sulfur_and_nitrogen(tmp_path, validation_plot):
    """A molten planet freezes in 1 step, so all S and N are in the gas. Reference, by hand: the O
    of the gas is the O of the volatiles at the start less 1 O per S and 1.5 O per nitride N of
    the melt at the start. Without the terms the gas would keep all O of the start."""
    x_mol, y_mol, miss = [], [], []
    for k, (iw, s_ppmw, n_ppmw) in enumerate(STARTS):
        inputs = {'planet_mass': 1.0, 'core_frac': 0.325, 'H_ppmw': 150.0, 'C_ppmw': 50.0}
        inputs |= {'S_ppmw': s_ppmw, 'N_ppmw': n_ppmw, 'dIW': iw}
        planet = Planet(inputs, tmp_path)
        start, end = planet.rows[0], planet.step(0.0, T_SEED)
        held = (start['O_kg_atm'] + start['O_kg_liquid']) / WEIGHT['O']
        taken = silicate_oxygen(start['S2_kg_liquid'], nitride_kg(start))
        gas = end['O_kg_atm'] / WEIGHT['O']
        assert gas == pytest.approx(held - taken, rel=CLOSED_FORM_REL), (iw, s_ppmw)
        assert oxygen_of(end, 'atm') == pytest.approx(gas, rel=SPECIES_REL)
        assert end['O_kg_from_silicate'] == end['N_kg_nitride'] == 0.0
        assert end['O_kg_total'] == pytest.approx(end['O_kg_atm'], rel=1e-8)
        assert taken > 0.03 * held  # the terms are far above the tolerance
        (
            x_mol.append(taken),
            y_mol.append(held - gas),
            miss.append(abs(gas / (held - taken) - 1)),
        )

    def figure():
        import matplotlib.pyplot as plt

        plt.rcParams['svg.fonttype'] = 'none'
        fig, (ax, err) = plt.subplots(1, 2, figsize=(9.6, 4.6), layout='constrained')
        top = 1.15 * max(x_mol) / 1e22
        ax.plot([0, top], [0, top], '--', color='C1', label='all goes back')
        ax.plot([0, top], [0, 0], ':', color='C2', label='nothing goes back')
        ax.plot(np.array(x_mol) / 1e22, np.array(y_mol) / 1e22, 'o', color='C0', label='code')
        ax.set(xlabel='O for S and N of the melt [$10^{22}$ mol]')
        ax.set(ylabel='O that the gas lacks [$10^{22}$ mol]', ylim=(-0.05 * top, 1.35 * top))
        ax.legend(loc='upper left', fontsize='small', frameon=False)
        x = np.arange(1, len(miss) + 1)
        err.plot(x, np.maximum(miss, 1e-10), 'o', color='C0')
        err.axhline(CLOSED_FORM_REL, color='C1', ls='--')
        err.text(1, 2 * CLOSED_FORM_REL, 'limit', va='bottom', color='C1')
        err.set(yscale='log', ylim=(3e-11, 1e-4), ylabel='relative error')
        err.set(xticks=x, xlabel='start')
        return fig

    _legends_clear(figure())
    validation_plot(figure, 'outgas_melt_oxygen_freeze')


class _Search:
    """IW offsets that keep the O budget of a planet, from solves at a set offset without the
    terms and from the atom count, with a search of its own."""

    def __init__(self, inputs, output):
        self.inputs, self.dirs, self.kept = inputs, {'output': str(output)}, {}
        self.config = config_of(inputs, 'none')
        self.config.planet.fO2_source = 'user_constant'

    def count(self, iw, phi, T, law):
        """O of gas and melt less the O that the silicate gave up under ``law`` [mol]."""
        from proteus.outgas.wrapper import calc_target_elemental_inventories, run_outgassing

        if (iw, phi) not in self.kept:
            row = start_row(self.inputs, phi, T)
            self.config.outgas.fO2_shift_IW = iw
            calc_target_elemental_inventories(self.dirs, self.config, row)
            run_outgassing(self.dirs, self.config, row, initial=True)
            assert row['O_kg_from_silicate'] == 0.0
            self.kept[iw, phi] = row
        row = self.kept[iw, phi]
        sulfide = row['S2_kg_liquid'] if law != 'none' else 0.0
        nitride = nitride_kg(row) if law == 'sulfide_nitride' else 0.0
        return _volatile_o(row) - silicate_oxygen(sulfide, nitride)

    def root(self, phi, T, law):
        """First root from the start offset, in steps of 0.5 dex and then by Brent's method."""
        start = float(self.inputs['dIW'])
        budget = self.count(start, 1.0, T_SEED, law)

        def miss(iw):
            return self.count(iw, phi, T, law) - budget

        a, b = start, start + 0.5 * np.sign(-miss(start))
        while miss(a) * miss(b) > 0.0:
            a, b = b, 2 * b - a
        return brentq(miss, a, b, xtol=1e-7)


@pytest.fixture(scope='module')
def paths():
    """Offsets of the planets of the case below, for 1 figure."""
    return {}


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('name', ['g8_a', 'e4_01', 'g3_a', 'c05'])
def test_the_offset_of_a_freezing_planet_is_that_of_a_separate_search(
    name, tmp_path, paths, request
):
    """4 planets from molten to 1 % melt under each setting. Reference: the offset at which solves
    without the terms, at a set offset, hold the atoms of the start; it agrees with the stored
    offsets of the 67 planets. g8_a is rich in S, e4_01 in N, g3_a and c05 have little O."""
    search, tested = _Search(PLANETS[name], tmp_path), (1, 3, 5)
    code, root = {}, {}
    for law in LAWS:
        planet = Planet(PLANETS[name], tmp_path, law)
        code[law] = [planet.step(phi, T)['fO2_shift_IW_derived'] for phi, T in STATES]
        root[law] = [search.root(*STATES[k], law) for k in tested]
        stored = [TABLE['roots'][law][name][k] for k in tested]
        assert root[law] == pytest.approx(stored, abs=STORED_DEX), law
        assert [code[law][k] for k in tested] == pytest.approx(root[law], abs=ROOT_DEX), law
    ends = [root[law][-1] for law in LAWS]
    assert ends[0] > ends[1] > ends[2]  # each term leaves less O to the gas of these 4
    assert ends[0] - ends[2] > 100 * ROOT_DEX
    paths[name] = (code, root)

    def figure():
        import matplotlib.pyplot as plt

        plt.rcParams['svg.fonttype'] = 'none'
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.6), sharex=True, layout='constrained')
        for ax, (planet, (code, root)) in zip(axes.flat, paths.items()):
            melt = [1.0, *(phi for phi, _ in STATES)]
            for k, (law, style) in enumerate(LAWS.items()):
                y = [PLANETS[planet]['dIW'], *code[law]]
                ax.plot(melt, y, style, color=f'C{k}', label=f'"{law}"')
                x = [STATES[k][0] for k in tested]
                ax.plot(x, root[law], 's', mfc='none', ms=7, color=f'C{k}')
            ink = plt.rcParams['text.color']
            ax.plot([], [], 's', mfc='none', ms=7, color=ink, label='separate search')
            p = PLANETS[planet]
            ax.set_title(f'{p["S_ppmw"]:.0f} ppmw S, {p["N_ppmw"]:.0f} N', loc='left')
            ax.set(xscale='log', xlim=(1.15, 0.0085))
            ax.set_xticks([1.0, 0.1, 0.01], ['1', '0.1', '0.01'])
            ax.minorticks_off()
        fig.supxlabel('melt fraction')
        fig.supylabel(r'oxygen fugacity [$\Delta$IW]')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside upper center', ncols=4, frameon=False)
        return fig

    if len(paths) == 4:  # the last planet makes the figure of all
        request.getfixturevalue('validation_plot')(figure, 'outgas_melt_oxygen_planets')


# melt fraction of each step of a run that freezes from below and then melts again
COOLING = (1.0, 0.9, 0.8, 0.65, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01)
REMELT = (0.05, 0.2, 0.5, 1.0)


def _temperature(phi):
    """Magma temperature [K] on the line through the states of the table."""
    melt, temp = zip(*STATES[::-1])
    return float(np.interp(phi, melt, temp))


def _follow(planet, melts, lost):
    """Take the steps; assert the own atom count in each row; return the parts of the O [mol].

    Parts: gas, melt, trapped melt, lost to space; from the silicate for the S and N of the
    melt and of the trapped melt; the change that escape does not explain, over the O counted.
    """
    from proteus.outgas.melt_oxygen import oxygen_budget

    ledger, space, parts = NitrideLedger(), 0.0, []
    first = planet.rows[0]
    start = _volatile_o(first) - silicate_oxygen(first['S2_kg_liquid'], nitride_kg(first))
    for phi, T in melts:
        before, row = planet.rows[-1], planet.step(phi, T, lost)
        buried = ledger.follow(before, row)
        in_melt = silicate_oxygen(row['S2_kg_liquid'], nitride_kg(row))
        in_solid = silicate_oxygen(row['S2_kg_trapped'], buried)
        given = WEIGHT['O'] * (in_melt + in_solid)
        assert row['O_kg_from_silicate'] == pytest.approx(given, rel=COUNT_REL), phi
        trapped = row['O_kg_from_silicate_trapped']
        assert trapped == pytest.approx(WEIGHT['O'] * in_solid, rel=COUNT_REL, abs=1.0), phi
        space += planet.escaped[-1]
        moved = oxygen_budget(row) - oxygen_budget(first) + space
        size = row['O_kg_total'] + row['O_kg_from_silicate'] + space
        assert abs(moved) <= COUNT_REL * size, phi
        assert row['O_kg_total'] == pytest.approx(
            WEIGHT['O'] * _volatile_o(row), rel=SPECIES_REL
        )
        masses = {k: v for k, v in row.items() if k.endswith(RESERVOIRS)}
        assert len(masses) > 90 and min(masses.values()) >= 0.0, (
            phi,
            min(masses, key=masses.get),
        )
        volatile = [oxygen_of(row, part) for part in ('atm', 'liquid', 'trapped')]
        parts.append([*volatile, space / WEIGHT['O'], in_melt, in_solid, abs(moved) / size])
    return start, np.array(parts)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('name', ['e4_01', 'c05'])
def test_the_oxygen_of_a_run_with_trapped_melt_and_escape_is_all_there(name, tmp_path, request):
    """A planet freezes from below with trapped melt, loses 8 % of its gas in each step and melts
    again. Reference at each step: 1 O per S and 1.5 O per nitride N of melt and trapped melt,
    with a ledger of the test for the trapped nitride; the O budget changes by escape alone."""
    melts = [(phi, _temperature(phi)) for phi in (*COOLING, *REMELT[:3])]
    planet = Planet(PLANETS[name], tmp_path, trap_mode='front')
    start, parts = _follow(planet, melts, lost=0.08)
    trapped = parts[:, 5] / parts[:, 4:6].sum(axis=1)
    assert trapped.max() > 0.3  # the traps hold a large part of it, so their count matters
    assert parts[-1, 3] > 0.01 * parts[0, :3].sum()  # and so does the escape

    def figure():
        import matplotlib.pyplot as plt

        plt.rcParams['svg.fonttype'] = 'none'
        fig, (ax, err) = plt.subplots(
            2, 1, figsize=(8.4, 7.2), sharex=True, height_ratios=(3, 1), layout='constrained'
        )
        x, y = np.arange(len(parts)), parts / 1e23
        up = np.cumsum(np.c_[np.zeros(len(x)), y[:, :4]], axis=1)
        down = -np.cumsum(np.c_[np.zeros(len(x)), y[:, 4:6]], axis=1)
        names = ('in the gas', 'in the melt', 'in trapped melt', 'lost to space')
        for k, label in enumerate(names):
            ax.fill_between(x, up[:, k], up[:, k + 1], color=f'C{k}', lw=0, label=label)
        for k, label in enumerate(('from the silicate, melt', 'from the silicate, trapped')):
            low, high = down[:, k + 1], down[:, k]
            ax.fill_between(x, low, high, color=f'C{k + 1}', alpha=0.45, lw=0, label=label)
        ink = plt.rcParams['text.color']
        ax.plot(x, up[:, 4] + down[:, 2], 'o-', ms=4, color=ink, label='sum')
        ax.axhline(0.0, color=ink, lw=0.8)
        ax.set(ylabel='O [$10^{23}$ mol]', xlim=(0, len(x) - 1))
        fig.legend(loc='outside upper center', ncols=2, fontsize='small', frameon=False)
        err.plot(x, np.maximum(parts[:, 6], 1e-14), 'o', color='C0', clip_on=False)
        err.axhline(COUNT_REL, color='C1', ls='--')
        err.text(0.2, 0.25 * COUNT_REL, 'limit', va='top', color='C1')
        err.set(yscale='log', ylim=(1e-15, 1e-7), ylabel='error')
        err.set_xticks(x, [f'{100 * phi:g}' for phi, _ in melts], fontsize='small')
        err.set_xlabel('melt fraction of each step [%]')
        return fig

    if name == 'e4_01':
        request.getfixturevalue('validation_plot')(figure, 'outgas_melt_oxygen_path')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('trap_mode', ['none', 'front'])
@pytest.mark.parametrize('name', ['e4_01', 'c05'])
def test_a_planet_that_melts_again_has_the_offset_of_its_start(name, trap_mode, tmp_path):
    """Without escape the molten planet at 2173 K is the start again, whatever it trapped."""
    planet = Planet(PLANETS[name], tmp_path, trap_mode=trap_mode)
    melts = [(phi, _temperature(phi)) for phi in (*COOLING[::3], 0.01, *REMELT[:3])]
    _follow(planet, [*melts, (1.0, T_SEED)], lost=0.0)
    first, last = planet.rows[0], planet.rows[-1]
    assert abs(last['fO2_shift_IW_derived'] - first['fO2_shift_IW_derived']) <= RETURN_DEX
    for key in ('O_kg_total', 'O_kg_from_silicate', 'N_kg_nitride', 'S2_kg_liquid'):
        assert last[key] == pytest.approx(first[key], rel=1e-5), key
    assert last['O_kg_from_silicate_trapped'] == last['N_kg_nitride_trapped'] == 0.0
    low = min(row['fO2_shift_IW_derived'] for row in planet.rows)
    high = max(row['fO2_shift_IW_derived'] for row in planet.rows)
    assert high - low > 1.0  # the path left the start by far more than the limit
