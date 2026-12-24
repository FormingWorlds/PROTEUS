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
    through the pressures of the rows. ``replay`` is the difference in the pressure at the
    core-mantle boundary between the grid of the code and the one of the run."""
    data = np.load(DATA)
    table = pd.DataFrame(data[f'{planet}_{dw}_rows'], columns=data['columns'])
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
        state = slide_structure(now.to_dict(), table[: i + 1], state, dt, file)
        solve = end.struct_ref_time != now.struct_ref_time
        past = table[table.Time <= now.Time - 0.5 * dt].iloc[-1]
        slope = (now.P_surf - past.P_surf) / (now.Time - past.Time)
        bottom, top = np.loadtxt(file)[[0, -1], 1] / 1e5  # the grid that the interior reads
        guess = np.array([top, now.P_surf, now.P_surf + dt * slope])
        # A row with a solve stores the grid of the solve in place of the one of the step.
        replay = np.nan if solve else bottom - end.P_cmb / 1e5
        steps.append((end.Time / 1e6, solve, since, replay, *(guess - end.P_surf)))
        if solve:
            write_mesh_file(file, data[f'{planet}_{dw}_solve{solves}'])
            solves, since = solves + 1, 0
    return pd.DataFrame(
        steps, columns=['Myr', 'solve', 'since', 'replay', 'code', 'held', 'line']
    ).astype({'solve': bool})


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
    replay = steps.replay[~steps.solve].to_numpy()
    assert np.abs(replay).max() < 1e-6  # the replay is the run; a missing value fails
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
    """Error of each stored run at the end of each step of 100,000 yr, as ``{run: table}``.

    The reference is the limit of small steps, ``2 fine - coarse``: 2 runs with a structure
    solve in each step, where half the step halves the error. Temperatures in K, the escaped
    mass since the start row as a relative error."""
    data = np.load(DATA)
    values = dict(zip(data['runs'], data[f'{planet}_values']))
    limit = 2 * values[fine] - values[coarse]
    names, myr = list(data['quantities']), data[f'{planet}_Time'] / 1e6
    out = {}
    for run, value in values.items():
        out[run] = pd.DataFrame(value - limit, columns=names, index=myr)
        out[run]['escaped_mass'] /= limit[:, names.index('escaped_mass')]
    return out


PLANETS = {'gj9827d': '3 Earth masses, GJ 9827 d', 'earth': '1 Earth mass, 1 au'}


def _error_figure(errors, key, place):
    """Figure of the error of temperature ``key`` against time, one panel per planet."""

    def figure():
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

    return figure


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_solves_at_a_change_of_2_5_percent_keep_the_temperatures_of_2_planets_within_1_K(
    tmp_path, validation_plot
):
    """Both temperatures of 2 coupled runs keep the limit of 1 K in all rows when a change of
    2.5 % in the dissolved water starts a structure solve. With 5 % the temperature at the
    core-mantle boundary breaks it in 3 and 2 rows, and a grid that stays breaks it by far.
    The replay shows that the grids of these runs are the grids of the code."""
    errors = {planet: _errors(planet) for planet in PLANETS}
    # [bar]; the runs of the second planet continued the pressure and not the gas mass
    same_grid = {'gj9827d': 1e-6, 'earth': 2.1}
    solves = {('gj9827d', '0.05'): 3, ('gj9827d', '0.025'): 5}
    solves |= {('earth', '0.05'): 1, ('earth', '0.025'): 2}
    for (planet, dw), count in solves.items():
        steps = _replay(tmp_path, planet, dw)
        assert steps.solve.sum() == count
        assert steps.replay[~steps.solve].abs().to_numpy().max() < same_grid[planet]
    largest = {'gj9827d': (1.367, 0.903, 3), 'earth': (1.173, 0.633, 2)}
    for planet, (default, half, rows) in largest.items():
        T_cmb, T_surf = (
            pd.DataFrame({run: table[key].abs() for run, table in errors[planet].items()})
            for key in ('T_cmb', 'T_surf')
        )
        assert T_cmb['slide_0.025'].max() == pytest.approx(half, abs=1e-3)
        assert max(T_cmb['slide_0.025'].max(), T_surf['slide_0.025'].max()) <= LIMIT_T
        assert T_cmb['slide_0.05'].max() == pytest.approx(default, abs=1e-3)
        assert (T_cmb['slide_0.05'] > LIMIT_T).sum() == rows
        assert T_surf['slide_0.05'].max() <= LIMIT_T
        assert T_cmb['held'].max() > 4 * LIMIT_T
        coarse = _errors(planet, 'solve_25kyr', 'solve_50kyr')['held'] - errors[planet]['held']
        assert coarse[['T_cmb', 'T_surf']].iloc[1:].abs().to_numpy().max() < 0.2 * LIMIT_T
        for run in ('slide_0.05', 'slide_0.025'):
            assert errors[planet][run].Phi_global.abs().max() <= LIMIT_PHI

    for key, place, name in (
        ('T_cmb', 'core-mantle boundary', 'interior_struct_slide_coupled_t_cmb'),
        ('T_surf', 'surface', 'interior_struct_slide_coupled_t_surf'),
    ):
        validation_plot(_error_figure(errors, key, place), name)


@pytest.mark.physics_invariant
def test_the_escaped_mass_of_the_coupled_runs_misses_its_limit_in_the_first_steps():
    """The escaped mass has an error above 0.1 % in the first step of both planets with both
    settings, so this quantity is no passed check. A finer threshold does not repair it: the
    escape step books the rate at its end. It keeps the limit from the row given here on."""
    for planet, run, first, kept in (
        ('gj9827d', 'slide_0.05', 1.84e-3, 1),
        ('gj9827d', 'slide_0.025', 1.52e-3, 1),
        ('earth', 'slide_0.05', 3.65e-3, None),
        ('earth', 'slide_0.025', 3.33e-3, 6),
    ):
        miss = _errors(planet)[run].escaped_mass.abs().to_numpy()
        assert miss[0] == pytest.approx(first, abs=1e-5)
        late = np.flatnonzero(miss > LIMIT_ESCAPED)[-1] + 1
        assert late == (len(miss) if kept is None else kept)
