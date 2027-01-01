"""Integration test: the dummy structure holds the planet mass at planet.mass_tot.

Source: ``proteus.interior_struct.dummy`` (``solve_dummy_structure``,
``equilibrate_dummy_structure``) and its call in each init loop of
``Proteus.start``. Two runs of ``input/dummy.toml`` to 3 yr with the dummy
interior, outgassing and atmosphere: the file as it is (H 1e4 ppmw of the
mantle) and with H 5e4 ppmw, where the inventory is a fifth of the planet.

Contract clauses checked:
  - M_planet equals planet.mass_tot M_earth plus M_volatile_change on every row
  - each ppmw budget is that fraction of the final mantle on every init row
  - the secant solve of the first init loop converges below 1e-10
  - with CALLIOPE and the fO2 of input/dummy.toml, M_planet moves after the init stage by the
    change of O_kg_total less O_kg_from_silicate, the O that the melt takes from the silicate
  - with Aragog energetics, M_planet closes and falls by the escaped mass, also with CALLIOPE
    and the default oxygen law, planet.fO2_source = 'from_O_budget'
"""

from __future__ import annotations

import numpy as np
import pytest
from helpers import PROTEUS_ROOT

from proteus import Proteus
from proteus.utils.constants import M_earth, secs_per_year

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300)]

CASES = {'H 1e4 ppmw': 1.0e4, 'H 5e4 ppmw': 5.0e4}
FLOOR = 1e-12  # relative errors below this are drawn at it, so the plot does not hold round-off
TOL = 1e-9


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    """Run both cases and return per case the helpfile and the secant residuals per init loop."""
    import proteus.interior_struct.dummy as dummy

    out = {}
    for name, h_budget in CASES.items():
        histories = []
        solve = dummy.equilibrate_dummy_structure
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                dummy,
                'equilibrate_dummy_structure',
                lambda *a, **k: histories.append(solve(*a, **k)) or histories[-1],
            )
            runner = Proteus(config_path=PROTEUS_ROOT / 'input' / 'dummy.toml')
            runner.config.planet.elements.H_budget = h_budget
            runner.config.params.out.path = str(tmp_path_factory.mktemp('dummy') / 'output')
            runner.init_directories()
            runner.config.params.stop.time.minimum = 0.0
            runner.config.params.stop.time.maximum = 3.0
            runner.config.params.out.plot_mod = 0
            runner.config.params.out.archive_mod = 'none'
            runner.start(resume=False, offline=True)
        out[name] = (runner.hf_all, histories, runner.config.planet.mass_tot, h_budget)
    return out


# Escape rate [kg/s] and outgassing module; CALLIOPE runs with the default oxygen law.
ARAGOG_CASES = {
    'no escape': (0.0, 'dummy'),
    'escape 1e10 kg/s': (1.0e10, 'dummy'),
    'escape 1e10 kg/s, CALLIOPE': (1.0e10, 'calliope'),
}


@pytest.fixture(scope='module')
def aragog_runs(tmp_path_factory):
    """Run ``input/dummy.toml`` to 20 yr with Aragog energetics for each of ``ARAGOG_CASES``.

    Escape starts 2 loops after the init stage. The step cap is dt.maximum + dt.maximum_rel
    times the model time (2 yr + Time here), so escape acts on the last 2 rows.
    """
    from proteus.config._interior import default_rtol

    out = {}
    for name, (rate, outgas) in ARAGOG_CASES.items():
        runner = Proteus(config_path=PROTEUS_ROOT / 'input' / 'dummy.toml')
        cfg = runner.config
        if outgas == 'calliope':
            cfg.outgas.module = outgas
            cfg.planet.fO2_source = 'from_O_budget'
        cfg.interior_energetics.module = 'aragog'
        cfg.interior_energetics.rtol = default_rtol(
            'aragog'
        )  # dummy.toml resolved it for 'dummy'
        cfg.interior_struct.melting_dir = 'Monteux-600'
        # A coarse entropy table, as in the slow accretion tests: each run builds its own.
        cfg.interior_struct.zalmoxis.lookup_nP = 150
        cfg.interior_struct.zalmoxis.lookup_nS = 60
        cfg.escape.dummy.rate = rate
        cfg.params.out.path = str(tmp_path_factory.mktemp('dummy_aragog') / 'output')
        runner.init_directories()
        cfg.params.dt.maximum = 2.0
        cfg.params.stop.time.minimum = 0.0
        cfg.params.stop.time.maximum = 20.0
        cfg.params.out.plot_mod = 0
        cfg.params.out.archive_mod = 'none'
        runner.start(resume=False, offline=True)
        out[name] = (runner.hf_all, runner.loops['init_loops'], cfg.planet.mass_tot)
    return out


def _floored(values):
    return np.maximum(np.abs(np.asarray(values, dtype=float)), FLOOR)


def _assert_no_overlap(fig):
    """Assert that no legend or text box of the figure covers a plotted point."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    artists = [a for ax in fig.axes for a in [*ax.texts, ax.get_legend()] if a is not None]
    boxes = [a.get_window_extent(renderer) for a in artists]
    for ax in fig.axes:
        for line in ax.get_lines():
            x, y = ax.transData.transform(line.get_xydata()).T
            for b in boxes:
                inside = (b.x0 <= x) & (x <= b.x1) & (b.y0 <= y) & (y <= b.y1)
                assert not inside.any(), line.get_label()


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_planet_mass_and_the_ppmw_budget_close_on_every_row(runs, validation_plot):
    """M_planet = mass_tot M_earth + M_volatile_change on every row, and H_kg_total /
    M_mantle = H_budget on every init row, both within 1e-9."""
    errors = {}
    for name, (hf, histories, mass_tot, h_budget) in runs.items():
        target = mass_tot * M_earth + hf['M_volatile_change']
        mass_err = (hf['M_planet'] - target) / target
        init = slice(0, len(histories))
        ppmw_err = (hf['H_kg_total'] / hf['M_mantle'] * 1e6 / h_budget - 1.0).iloc[init]
        assert len(hf) >= len(histories) + 2, 'the run must leave the init stage'
        assert np.all(np.abs(mass_err) <= TOL), name
        assert np.all(np.abs(ppmw_err) <= TOL), name
        errors[name] = (hf['Time'], mass_err, np.arange(len(ppmw_err)), ppmw_err)
    # The large inventory makes the interior a fifth lighter than mass_tot.
    hf_big = runs['H 5e4 ppmw'][0]
    assert hf_big['M_int'].iloc[-1] < 0.85 * M_earth

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
        cases = zip('os', (-0.1, 0.1), errors.items())
        for marker, dx, (name, (t, mass_err, rows, ppmw_err)) in cases:
            axes[0].plot(np.arange(len(t)) + dx, _floored(mass_err), marker, label=name)
            axes[1].plot(rows + dx, _floored(ppmw_err), marker, label=name)
        for ax, xlabel in zip(axes, ['Row: planet mass', 'Init row: H per mantle mass']):
            ax.axhline(TOL, ls='--', label='pass mark')
            ax.set_yscale('log')
            ax.set_ylim(FLOOR / 10, 1e-6)
            ax.set_yticks([1e-12, 1e-9, 1e-6])
            ax.set_xlabel(xlabel)
        axes[0].set_ylabel('Relative error')
        axes[1].legend(loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout()
        _assert_no_overlap(fig)
        return fig

    validation_plot(figure, 'interior_struct_dummy_mass_closure')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.timeout(900)
def test_with_aragog_the_planet_mass_closes_and_falls_by_the_escaped_mass(
    aragog_runs, validation_plot
):
    """With Aragog energetics on the dummy structure, M_planet = mass_tot M_earth +
    M_volatile_change on every row, M_int = M_int_struct and M_mantle = M_int - M_core on every
    row after the init stage, and with escape M_planet falls by the escaped mass, all within
    1e-9; each escape step removes the prescribed rate times the step, the control nothing."""
    curves = {}
    for name, (hf, last_init, mass_tot) in aragog_runs.items():
        # The row at index init_loops (1 yr) still runs the init solve of the structure.
        # Each later step is at most 2 yr + Time, and the last one ends at the stop time.
        times = hf['Time'].iloc[last_init:]
        np.testing.assert_allclose(times, [1.0, 2.0, 6.0, 14.0, 20.0], rtol=1e-12, err_msg=name)
        moved = np.ptp(hf['M_int_struct'].iloc[last_init:])
        assert moved == 0.0, f'{name}: the structure mass must not move after the init stage'
        post = hf.iloc[last_init + 1 :]
        rate, outgas = ARAGOG_CASES[name]
        step = np.diff(hf['esc_kg_cumulative'].to_numpy(), prepend=0.0)
        dt_s = np.diff(hf['Time'].to_numpy(), prepend=0.0) * secs_per_year
        expected = np.zeros_like(step)
        expected[-2:] = rate * dt_s[-2:]  # escape acts on the last 2 steps
        np.testing.assert_allclose(step, expected, rtol=TOL, atol=0.0, err_msg=name)
        target = mass_tot * M_earth + hf['M_volatile_change']
        mass_err = hf['M_planet'] / target - 1.0
        assert np.all(np.abs(mass_err) <= TOL), name
        assert np.all(post['M_int'] == post['M_int_struct']), name
        assert np.all(post['M_mantle'] == post['M_int'] - post['M_core']), name
        split = post['M_mantle_liquid'] + post['M_mantle_solid']
        np.testing.assert_allclose(split, post['M_mantle'], rtol=1e-12, err_msg=name)
        lost = post['esc_kg_cumulative'] - post['esc_kg_cumulative'].iloc[0]
        fall = post['M_planet'].iloc[0] - post['M_planet']
        assert np.all(np.abs(fall - lost) <= TOL * post['M_planet']), name
        if outgas == 'dummy':  # the CALLIOPE points fall on those of the other escape case
            curves[name] = (lost, fall)
    lost = aragog_runs['escape 1e10 kg/s'][0]['esc_kg_cumulative'].iloc[-1]
    assert lost > 1e2 * TOL * M_earth, 'the escape case must lose a mass above the tolerance'

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        for marker, z, (name, (lost, fall)) in zip('os', (3, 2), curves.items()):
            label = name.split()[0] if name.startswith('escape') else name
            ax.plot(lost / 1e18, fall / 1e18, marker, label=label, zorder=z)
        top = max(float(lost.max()) for lost, _ in curves.values()) / 1e18
        ax.plot([0.0, top], [0.0, top], '-', alpha=0.5, label='equality')
        ax.set_xlabel('Escaped mass [1e18 kg]')
        ax.set_ylabel('Mass fall [1e18 kg]')
        ax.minorticks_off()
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout()
        _assert_no_overlap(fig)
        return fig

    validation_plot(figure, 'interior_struct_dummy_mass_aragog_escape')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_secant_solve_of_the_first_init_loop_converges(runs, validation_plot):
    """The residual of the first init loop falls below 1e-10 of the planet mass in at
    most 6 solves; each later init loop starts converged and takes 1 solve."""
    for name, (_, histories, _, _) in runs.items():
        first = histories[0]
        assert abs(first[-1]) <= 1e-10 < abs(first[0]), name
        assert len(first) <= 6, name
        assert all(len(h) == 1 for h in histories[1:]), name

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 3.6))
        for marker, (name, (_, histories, _, _)) in zip('os', runs.items()):
            first = histories[0]
            ax.plot(np.arange(1, len(first) + 1), _floored(first), marker + '-', label=name)
        ax.axhline(1e-10, ls='--', label='tolerance')
        ax.set_yscale('log')
        ax.set_ylim(FLOOR / 10, 1.0)
        ax.set_yticks([1e-12, 1e-8, 1e-4, 1.0])
        ax.set_xticks(range(1, 7))
        ax.set_xlabel('Structure solve, first init loop')
        ax.set_ylabel('Relative residual')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout()
        _assert_no_overlap(fig)
        return fig

    validation_plot(figure, 'interior_struct_dummy_mass_secant')


@pytest.mark.physics_invariant
def test_every_row_splits_the_solved_mantle_and_takes_the_orbit_from_it(runs):
    """Row 0 is written after the secant solve: its melt and solid mantle sum to the solved
    M_mantle and its Hill radius, Roche limit and breakup period use the solved M_int, as
    on every later row (a first interior step on the whole planet mass is 6 % heavier)."""
    from proteus.utils.constants import const_G

    for hf, _, _, _ in runs.values():
        split = (hf['M_mantle_liquid'] + hf['M_mantle_solid']) / hf['M_mantle'] - 1.0
        m, r = hf['M_int'], hf['R_int']
        hill = (
            hf['semimajorax'] * (1 - hf['eccentricity']) * (m / (3 * hf['M_star'])) ** (1 / 3)
        )
        orbit = np.concatenate(
            [
                hf['hill_radius'] / hill - 1.0,
                hf['roche_limit'] / (r * (2 * hf['M_star'] / m) ** (1 / 3)) - 1.0,
                hf['breakup_period'] / (2 * np.pi / np.sqrt(const_G * m / r**3)) - 1.0,
            ]
        )
        assert np.abs(split).max() < 1e-12
        assert np.abs(orbit).max() < 1e-12


@pytest.mark.physics_invariant
def test_with_calliope_the_planet_mass_moves_by_the_oxygen_the_buffer_takes(tmp_path):
    """With CALLIOPE, M_planet closes on the target on the init rows; after them it moves by the
    O that the fO2 buffer takes, within 1e-9: the change of O_kg_total less that of
    O_kg_from_silicate, which only moves between the silicate and the volatiles."""
    runner = Proteus(config_path=PROTEUS_ROOT / 'input' / 'dummy.toml')
    runner.config.outgas.module = 'calliope'
    runner.config.params.out.path = str(tmp_path / 'output')
    runner.init_directories()
    runner.config.params.stop.time.minimum = 0.0
    runner.config.params.stop.time.maximum = 3.0
    runner.config.params.out.plot_mod = 0
    runner.config.params.out.archive_mod = 'none'
    runner.start(resume=False, offline=True)
    hf = runner.hf_all
    target = runner.config.planet.mass_tot * M_earth + hf['M_volatile_change']
    last_init = runner.loops['init_loops']
    assert list(hf['Time'].iloc[last_init - 1 : last_init + 1]) == pytest.approx([0.0, 1.0])
    assert len(hf) >= last_init + 3, 'the run must leave the init stage'
    init_err = ((hf['M_planet'] - target) / target).iloc[: last_init + 1]
    assert np.all(np.abs(init_err) <= TOL)
    after = slice(last_init, None)
    d_planet = (hf['M_planet'] - hf['M_planet'].iloc[last_init]).iloc[after]
    d_total, d_silicate = (
        (hf[key] - hf[key].iloc[last_init]).iloc[after]
        for key in ('O_kg_total', 'O_kg_from_silicate')
    )
    assert np.all(np.abs(d_planet - (d_total - d_silicate)) <= TOL * target.iloc[after])
    # Both parts move by more than the tolerance, so a mass that leaves out one of them fails.
    assert min(np.abs(d_total).max(), np.abs(d_silicate).max()) > 10 * TOL * target.iloc[-1]


def _wet_impact_run(out, impact_time, t_max, num_impacts=1):
    runner = Proteus(config_path=PROTEUS_ROOT / 'input' / 'dummy.toml')
    config = runner.config
    config.outgas.module = 'calliope'
    config.params.out.path = str(out)
    elements = config.planet.elements
    elements.H_budget, elements.C_budget, elements.N_budget, elements.S_budget = 500.0, 0, 0, 0
    config.accretion.module = 'dummy'
    config.accretion.dummy.num_impacts, config.accretion.dummy.time_last = (
        num_impacts,
        impact_time,
    )
    config.accretion.dummy.mass_accreted = 0.1
    config.accretion.impactor_volatiles, config.accretion.impactor_H_ppmw = 'ppmw', 1.0e4
    config.params.stop.time.minimum = 0.0
    config.params.stop.time.maximum = t_max
    config.params.out.plot_mod = 0
    config.params.out.archive_mod = 'none'
    runner.init_directories()
    return runner


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'last_impact, num_impacts', [(3.5, 1), (4.0, 4)], ids=['after_save', 'init_and_post_init']
)
def test_a_run_saved_without_the_structure_mass_resumes_across_an_impact(
    tmp_path, last_impact, num_impacts
):
    """A run whose helpfile has no M_int_struct resumes and takes a later impact on the
    structure mass of the run that saved it plus the rock. With 4 impacts (1, 2, 3, 4 yr) the
    rock of the last init row differs from that of the saved row."""
    import pandas as pd

    first = _wet_impact_run(tmp_path / 'output', last_impact, 3.0, num_impacts)
    first.start(resume=False, offline=True)
    hf = first.hf_all
    init_rock = hf['M_accreted_rock'].iloc[first.loops['init_loops']]
    assert (init_rock > 0.0) == (num_impacts > 1)
    assert hf['M_accreted_rock'].iloc[-1] > init_rock or num_impacts == 1
    path = tmp_path / 'output' / 'runtime_helpfile.csv'
    pd.read_csv(path, sep='\t', float_precision='round_trip').drop(
        columns=['M_int_struct']
    ).to_csv(path, index=False, sep='\t', na_rep='nan')
    resumed = _wet_impact_run(tmp_path / 'output', last_impact, 5.0, num_impacts)
    resumed.start(resume=True, offline=True)
    after = resumed.hf_all.iloc[-1]
    rock = after['M_accreted_rock'] - hf['M_accreted_rock'].iloc[-1]
    assert rock > 0.02 * M_earth / num_impacts  # the impact after the resume happened
    assert after['M_int_struct'] == pytest.approx(hf['M_int_struct'].iloc[-1] + rock, rel=1e-9)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'impact_time', [1.0, 2.0], ids=['init_stage_impact', 'post_init_impact']
)
def test_a_dummy_run_resumes_after_a_wet_impact(tmp_path, impact_time):
    """A wet impact with CALLIOPE in the init stage (1 yr) grows mass_tot before the last init
    row; one after it (2 yr) grows the inventory past twice that of the init stage. Both runs
    resume, since the core is that of mass_tot less the inventory of the last init row. After
    the init stage M_int_struct grows by the rock alone, and the resume keeps it."""
    first = _wet_impact_run(tmp_path / 'output', impact_time, 3.0)
    first.start(resume=False, offline=True)
    hf = first.hf_all
    last_init = first.loops['init_loops']
    if impact_time <= 1.0:
        assert hf['M_accreted_rock'].iloc[last_init] > 0.0
    else:
        assert hf['M_accreted_rock'].iloc[last_init] == pytest.approx(0.0)
        assert hf['M_ele'].iloc[-1] > 2 * hf['M_ele'].iloc[last_init]
    resumed = _wet_impact_run(tmp_path / 'output', impact_time, 4.0)
    resumed.start(resume=True, offline=True)
    after = resumed.hf_all.iloc[-1]
    assert after['Time'] > hf['Time'].iloc[-1]
    assert after['M_core'] == pytest.approx(hf['M_core'].iloc[-1], rel=1e-12)
    assert after['M_int_struct'] == pytest.approx(hf['M_int_struct'].iloc[-1], rel=1e-12)
    d_struct = hf['M_int_struct'].iloc[-1] - hf['M_int_struct'].iloc[last_init]
    d_rock = hf['M_accreted_rock'].iloc[-1] - hf['M_accreted_rock'].iloc[last_init]
    assert d_struct == pytest.approx(d_rock, rel=1e-12, abs=1e-12 * hf['M_planet'].iloc[-1])
    d_planet = after['M_planet'] - hf['M_planet'].iloc[-1]
    d_oxygen = after['O_kg_total'] - hf['O_kg_total'].iloc[-1]
    assert abs(d_planet - d_oxygen) <= TOL * after['M_planet']
