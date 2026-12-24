"""The moved grid against coupled runs of 2 planets: surface pressure and temperatures.

Module under test: ``proteus.interior_struct.slide``. Stored rows and grids of coupled runs
(``tests/data/structure_slide/coupled_runs.npz``) go through the real ``slide_structure``.
Invariants: the pressure on top of the grid of a step is the surface pressure at the end of that
step, within 100 bar in all rows and 12 bar from the third row after a start or a structure
solve; the temperatures at the surface and at the core-mantle boundary of the runs stay within
1 K of the limit of small steps with a structure solve in each step, when a change of 2.5 % in
the dissolved water starts a solve. See ``docs/Validation/interior_struct/slide.md``.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from proteus.interior_struct.slide import (
    StructureSlide,
    StructureSolve,
    slide_structure,
    write_mesh_file,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

DATA = Path(__file__).parents[1] / 'data' / 'structure_slide' / 'coupled_runs.npz'
LIMIT_ALL = 100.0  # [bar], 1 K in the surface temperature at 0.010 K/bar
LIMIT_SETTLED = 12.0  # [bar], from the third row after a start or a solve
LIMIT_T = 1.0  # [K], both temperatures in all rows
LIMIT_PHI = 1e-3  # melt fraction in all rows
LIMIT_ESCAPED = 1e-3  # relative error of the escaped mass


def _replay(folder, planet='gj9827d', dw='0.05'):
    """Misses [bar] at the end of each stored step of a run with ``update_dw_comp_abs = dw``: of
    the grid of the code, of a pressure held at the start of the step, and of a straight line
    through the pressures of the rows. ``replay`` and ``layers`` compare the code with the run at
    6 nodes of the grid: the largest difference in pressure, the one at the centre of the planet
    included [bar], and in radius, density and gravity (relative)."""
    data = np.load(DATA)
    table = pd.DataFrame(data[f'{planet}_{dw}_rows'], columns=data['columns'])
    grids = data[f'{planet}_{dw}_grids']
    assert grids.shape == (len(table) - 2, 6, 4) and np.isfinite(table).all(axis=None)
    start = {
        key: data[f'{planet}_start_{key}']
        for key in ('grid', 'solve', 'before', 'melt_pressure')
    }
    keys = ('R_int', 'R_core', 'gravity', 'M_core', 'core_density')
    row = table.loc[1].to_dict()
    Phi, P_center, Phi_before, P_center_before = start['melt_pressure']
    state = StructureSlide(
        StructureSolve(start['solve'], Phi, P_center),
        StructureSolve(start['before'], Phi_before, P_center_before),
        start['grid'],
        {key: row[key] for key in keys},
        row['n_impacts_applied'],
    )
    file, solves, steps, since = str(folder / 'zalmoxis_output.dat'), 0, [], 0
    write_mesh_file(file, state.grid)
    for i in range(1, len(table) - 1):
        now, end = table.loc[i], table.loc[i + 1]
        dt, since = end.Time - now.Time, since + 1
        moved = now.to_dict()  # the code writes the central pressure of the moved grid here
        state = slide_structure(moved, table[: i + 1], state, dt, file)
        solve = end.struct_ref_time != now.struct_ref_time
        past = table[table.Time <= now.Time - 0.5 * dt].iloc[-1]
        slope = (now.P_surf - past.P_surf) / (now.Time - past.Time)
        grid = np.loadtxt(file)  # the grid that the interior reads
        guess = np.array([grid[-1, 1] / 1e5, now.P_surf, now.P_surf + dt * slope])
        miss = guess - end.P_surf
        nodes, run = np.linspace(0, len(grid) - 1, 6, dtype=int), grids[i - 1]
        centre = moved['P_center'] - end.P_center
        replay = np.abs([*(grid[nodes, 1] - run[:, 1]), centre]).max() / 1e5
        layers = np.abs(grid[nodes][:, [0, 2, 3]] / run[:, [0, 2, 3]] - 1).max()
        steps.append((end.Time / 1e6, end.Phi_global, solve, since, replay, layers, *miss))
        if solve:
            write_mesh_file(file, data[f'{planet}_{dw}_solve{solves}'])
            solves, since = solves + 1, 0
    names = ['Myr', 'Phi', 'solve', 'since', 'replay', 'layers', 'code', 'held', 'line']
    return pd.DataFrame(steps, columns=names).astype({'solve': bool})


def _same_grid(steps, bar):
    """Whether the grid of the code is the one of the run, within ``bar`` in pressure and 1e-9 in
    the other columns. A row with a solve stores the grid of the solve, so it does not count."""
    moved = steps[~steps.solve]
    return moved.replay.to_numpy().max() < bar and moved.layers.to_numpy().max() < 1e-9


def _within_limits(steps, rule):
    """Whether the misses of ``rule`` keep both limits."""
    miss, settled = steps[rule].abs(), (steps.since >= 3) & ~steps.solve
    return bool(miss.max() <= LIMIT_ALL and miss[settled].max() <= LIMIT_SETTLED)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_grid_of_a_coupled_run_ends_at_the_surface_pressure_of_the_step(
    tmp_path, validation_plot
):
    """13 steps with 3 structure solves. The code keeps both limits; the pressure at the start
    of the step and a straight line through the pressures break them. The largest misses are
    pinned too, because the page names them."""
    steps = _replay(tmp_path)
    settled = (steps.since >= 3) & ~steps.solve
    assert (len(steps), steps.solve.sum(), settled.sum()) == (13, 3, 4)
    assert _same_grid(steps, 1e-6)
    assert _within_limits(steps, 'code')
    assert steps.code[settled].abs().max() == pytest.approx(2.55, abs=0.01)
    assert steps.code[~steps.solve].abs().max() == pytest.approx(28.53, abs=0.01)
    assert steps.code[steps.solve].abs().max() == pytest.approx(74.16, abs=0.01)
    assert not _within_limits(steps, 'held') and steps.held.abs().min() > LIMIT_ALL
    assert not _within_limits(steps, 'line') and (steps.line.abs() > LIMIT_ALL).sum() == 2
    assert steps.line[steps.Myr.between(9.7, 9.8)].item() == pytest.approx(-83.6, abs=0.1)

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7, 5.6), layout='constrained')
        rules = (
            ('code', 'o', 'code'),
            ('line', 'x', 'line through $P$'),
            ('held', 's', 'held $P$'),
        )
        for i, (rule, marker, label) in enumerate(rules):
            for ax in axes if rule == 'code' else axes[:1]:
                ax.plot(steps.Myr, steps[rule], marker, color=f'C{i}', label=label)
        for ax in axes:
            for limit in (-LIMIT_ALL, LIMIT_ALL):
                ax.axhline(limit, ls='--', lw=1, color='C3', label='limit, all rows')
        late = steps[settled]
        axes[1].errorbar(
            late.Myr,
            0 * late.Myr,
            LIMIT_SETTLED,
            fmt='none',
            capsize=6,
            color='C4',
            label='limit, third row on',
        )
        solves = steps[steps.solve]
        axes[1].plot(
            solves.Myr, solves.code, 'o', ms=12, mfc='none', color='C5', label='solve row'
        )
        axes[0].set(ylabel='miss [bar]', ylim=(-480, 200))
        axes[1].set(xlabel='time [Myr]', ylabel='miss [bar]', ylim=(-125, 125))
        shown = {l: h for ax in axes for h, l in zip(*ax.get_legend_handles_labels())}
        fig.legend(shown.values(), shown, loc='outside upper center', ncols=3, frameon=False)
        return fig

    validation_plot(figure, 'interior_struct_slide_surface_pressure')


def _errors(planet, fine='solve_12.5kyr', coarse='solve_25kyr'):
    """Error of each stored run at the end of each step, as ``{run: table}``.

    The reference is the limit of small steps, ``2 fine - coarse``: 2 runs with a structure
    solve in each step, with the assumption that half the step halves the error. Temperatures
    in K, the total escaped mass since the start row as a relative error."""
    data = np.load(DATA)
    assert np.isfinite(data[f'{planet}_values']).all()
    values = dict(zip(data['runs'], data[f'{planet}_values']))
    limit = 2 * values[fine] - values[coarse]
    names, myr = list(data['quantities']), data[f'{planet}_Time'] / 1e6
    assert (limit > 0).all()
    out = {}
    for run, value in values.items():
        out[run] = pd.DataFrame(value - limit, columns=names, index=myr)
        out[run]['escaped_mass'] /= limit[:, names.index('escaped_mass')]
    return out


PLANETS = {'gj9827d': '3 Earth masses, GJ 9827 d', 'earth': '1 Earth mass, 1 au'}


def _error_figure(errors, key, place):
    """Figure of the error of temperature ``key`` against time, one panel per planet."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.4, 3.2), layout='constrained')
    runs = (
        ('slide_0.05', 's', 'C1', 'solve at 5 % change (default)'),
        ('slide_0.025', 'o', 'C0', 'solve at 2.5 % change'),
    )
    for ax, (planet, title) in zip(axes, PLANETS.items()):
        ax.axhspan(-LIMIT_T, LIMIT_T, color='C2', alpha=0.25, lw=0, label='limit 1 K')
        for run, marker, color, label in runs:
            ax.plot(errors[planet][run][key], marker + '-', color=color, label=label)
        ax.set_title(title, fontweight='normal')
        ax.text(0.04, 0.09, place, transform=ax.transAxes)
        ax.grid(False)
        ax.locator_params(axis='x', nbins=3)
        ax.set_xlabel('time [Myr]')
    axes[0].set(ylabel='error [K]', ylim=(-2, 2), yticks=(-2, -1, 0, 1, 2))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncols=3, frameon=False)
    return fig


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_solves_at_a_change_of_2_5_percent_keep_the_temperatures_of_2_planets_within_1_K(
    tmp_path, validation_plot
):
    """Both temperatures of 2 coupled runs keep the limit of 1 K in all rows when a change of
    2.5 % in the dissolved water starts a structure solve. With 5 % the temperature at the
    core-mantle boundary breaks it in 3 and 2 rows, and a grid that stays breaks it by far.
    The replay shows that the grids of these runs are the grids of the code."""
    data = np.load(DATA)
    errors = {planet: _errors(planet) for planet in PLANETS}
    values = {planet: dict(zip(data['runs'], data[f'{planet}_values'])) for planet in PLANETS}
    # The runs of the second planet continued the surface pressure and not the mass of the
    # atmosphere, so their grids differ by up to 2.1 bar.
    for planet, dw, solves, bar in (
        ('gj9827d', '0.05', 3, 1e-6),
        ('gj9827d', '0.025', 5, 1e-6),
        ('earth', '0.05', 1, 2.1),
        ('earth', '0.025', 2, 2.1),
    ):
        steps, run = _replay(tmp_path, planet, dw), f'slide_{dw}'
        assert steps.solve.sum() == solves and _same_grid(steps, bar)
        # The rows of the replay and the table of temperatures belong to one run.
        np.testing.assert_array_equal(steps.Phi, values[planet][run][:, 2])
        np.testing.assert_array_equal(steps.Myr, errors[planet][run].index)

    largest = {'gj9827d': (1.367, 0.903, 3), 'earth': (1.173, 0.633, 2)}
    # Spread of 2 references in both temperatures [K]: first row, largest of the later rows.
    spread = {
        'gj9827d': ([0.530, 1.368], [0.160, 0.066]),
        'earth': ([0.019, 0.105], [0.007, 0.007]),
    }
    for planet, (default, half, rows) in largest.items():
        coarse, fine = (errors[planet][f'slide_{dw}'].abs() for dw in ('0.05', '0.025'))
        assert fine.T_cmb.max() == pytest.approx(half, abs=1e-3)
        assert max(fine.T_cmb.max(), fine.T_surf.max()) <= LIMIT_T
        assert coarse.T_cmb.max() == pytest.approx(default, abs=1e-3)
        assert (coarse.T_cmb > LIMIT_T).sum() == rows
        assert coarse.T_surf.max() <= LIMIT_T
        assert max(coarse.Phi_global.max(), fine.Phi_global.max()) <= LIMIT_PHI
        assert errors[planet]['held'].T_cmb.abs().max() > 4 * LIMIT_T
        other = _errors(planet, 'solve_25kyr', 'solve_50kyr')['held'] - errors[planet]['held']
        first, *later = other[['T_cmb', 'T_surf']].abs().to_numpy()
        assert first == pytest.approx(spread[planet][0], abs=1e-3)
        assert np.max(later, axis=0) == pytest.approx(spread[planet][1], abs=1e-3)

    # Steps of 12,500 yr are long for the first row of GJ 9827 d: 3125 and 6250 yr check it.
    step_3125, step_6250 = data['gj9827d_first_step']
    error = (values['gj9827d']['slide_0.025'][0] - (2 * step_3125 - step_6250))[:2]
    assert error == pytest.approx([0.921, -0.731], abs=1e-3)
    assert np.abs(error).max() <= LIMIT_T

    for key, place, name in (
        ('T_cmb', 'core-mantle boundary', 'interior_struct_slide_coupled_t_cmb'),
        ('T_surf', 'surface', 'interior_struct_slide_coupled_t_surf'),
    ):
        validation_plot(partial(_error_figure, errors, key, place), name)


@pytest.mark.physics_invariant
def test_the_escaped_mass_of_the_coupled_runs_misses_its_limit_in_the_first_steps():
    """The mass that escaped since the start row has an error above 0.1 % after the first step of
    both planets with both settings, so this quantity is no passed check. A finer threshold does
    not repair it: the escape step books the rate at its end. The steps above the limit are
    those given here and no others."""
    errors = {planet: _errors(planet) for planet in PLANETS}
    for planet, run, first, above in (
        ('gj9827d', 'slide_0.05', 1.84e-3, [1]),
        ('gj9827d', 'slide_0.025', 1.52e-3, [1]),
        ('earth', 'slide_0.05', 3.65e-3, range(1, 11)),
        ('earth', 'slide_0.025', 3.33e-3, range(1, 7)),
    ):
        miss = errors[planet][run].escaped_mass.abs().to_numpy()
        assert miss[0] == pytest.approx(first, abs=1e-5)
        assert list(np.flatnonzero(miss > LIMIT_ESCAPED) + 1) == list(above)
