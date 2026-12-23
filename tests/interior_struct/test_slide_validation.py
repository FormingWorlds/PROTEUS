"""The surface pressure that the moved grid expects, against the one a coupled run reached.

Module under test: ``proteus.interior_struct.slide``. Stored rows and grids of a coupled run of
GJ 9827 d (``tests/data/structure_slide/gj9827d_rows.npz``) go through the real
``slide_structure``. Invariant: the pressure on top of the grid of a step is the surface
pressure at the end of that step, within 100 bar in all rows and 12 bar from the third row after
a start or a structure solve. See ``docs/Validation/interior_struct/slide.md``.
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

DATA = Path(__file__).parents[1] / 'data' / 'structure_slide' / 'gj9827d_rows.npz'
LIMIT_ALL = 100.0  # [bar], 1 K in the surface temperature at 0.010 K/bar
LIMIT_SETTLED = 12.0  # [bar], from the third row after a start or a solve


def _replay(folder):
    """Misses [bar] at the end of each stored step: of the grid of the code, of a pressure held
    at the start of the step, and of a straight line through the pressures of the rows."""
    data = np.load(DATA)
    table = pd.DataFrame(data['rows'], columns=data['columns'])
    keys = ('R_int', 'R_core', 'gravity', 'M_core', 'core_density')
    row = table.loc[1].to_dict()
    Phi, P_center, Phi_before, P_center_before = data['start_values']
    state = StructureSlide(
        StructureSolve(data['start_solve'], Phi, P_center),
        StructureSolve(data['start_before'], Phi_before, P_center_before),
        data['start_grid'],
        {key: row[key] for key in keys},
        row['n_impacts_applied'],
    )
    file, solves, steps, since = (
        str(folder / 'zalmoxis_output.dat'),
        iter(data['solves']),
        [],
        0,
    )
    write_mesh_file(file, state.grid)
    for i in range(1, len(table) - 1):
        now, end = table.loc[i], table.loc[i + 1]
        dt, since = end.Time - now.Time, since + 1
        state = slide_structure(now.to_dict(), table[: i + 1], state, dt, file)
        solve = end.struct_ref_time != now.struct_ref_time
        past = table[table.Time <= now.Time - 0.5 * dt].iloc[-1]
        slope = (now.P_surf - past.P_surf) / (now.Time - past.Time)
        top = np.loadtxt(file)[-1, 1] / 1e5  # of the grid that the interior solver reads
        guess = np.array([top, now.P_surf, now.P_surf + dt * slope])
        # A row with a solve stores the grid of the solve in place of the one of the step.
        replay = np.nan if solve else top - data['grid_top'][i + 1] / 1e5
        steps.append((end.Time / 1e6, solve, since, replay, *(guess - end.P_surf)))
        if solve:
            write_mesh_file(file, next(solves))
            since = 0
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
