"""Cooling times and outward heat from eight coupled runs with two atmosphere masses."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

DATA = Path(__file__).parents[1] / 'validation' / 'data' / 'gas_pressure'
RUNS = DATA / 'coupled_runs.csv'
UNITS = {
    'Time': 'yr',
    'Phi_global': '1',
    'P_surf': 'bar',
    'struct_converged': '1',
    'T_cmb': 'K',
    'step_dE_F_cmb_J': 'J',
    'step_dE_struct_core_J': 'J',
    'step_dE_core_J': 'J',
}
# Age [yr] and outward heat [J] at the final target, before rounding to percentages.
REFERENCE = {
    'thick': (8909318.311376, 3.069052258254e29),
    'thin': (16640.46067296, 1.537903532296e29),
}
WINDOW = 5  # A change in melt fraction of 0.02, sampled every 0.005 with both ends included.
# For each atmosphere, step and final melt fraction, the two pairs give the largest
# absolute mean age difference and the outward heat difference [%].
CASES = (
    #                       follow               last_solve
    ('thick', 0.02, 0.28, (0.0351, -0.3097), (0.8040, 1.0668)),
    ('thick', 0.05, 0.28, (0.0380, -0.8878), (1.6380, 1.9956)),
    ('thin', 0.02, 0.15, (0.2705, -0.0671), (0.1732, -0.6117)),
)


@pytest.mark.parametrize(
    ('planet', 'end', 'inputs'),
    [
        ('thick', 0.28, (0.24, 0.055, 4.8, 0.28, 3.1, 11000, 34, 8400, 78)),
        ('thin', 0.15, (0.10, 0.0036, 0.7, 0.7, -6.0, 10, 10, 10000, 10000)),
    ],
)
def test_reference_inputs_give_the_stated_run_settings(planet, end, inputs):
    """Check the rounded examples and the settings for the reference pressure rule."""
    from proteus.config import read_config_object

    config = read_config_object(str(RUNS.with_name(f'{planet}_atmosphere.toml')))
    elements = config.planet.elements
    # Solar masses, au, Earth masses, core mass fraction, IW offset and budgets [ppmw].
    assert (
        config.star.mass,
        config.orbit.semimajoraxis,
        config.planet.mass_tot,
        config.interior_struct.core_frac,
        config.outgas.fO2_shift_IW,
        elements.H_budget,
        elements.C_budget,
        elements.N_budget,
        elements.S_budget,
    ) == inputs
    assert (elements.H_mode, elements.C_mode, elements.N_mode, elements.S_mode) == ('ppmw',) * 4
    assert config.params.stop.solid.phi_crit == pytest.approx(end)
    assert config.interior_struct.zalmoxis.gas_pressure == 'follow'
    assert config.interior_struct.zalmoxis.update_dphi_abs == pytest.approx(0.01)
    assert config.interior_energetics.aragog.core_bc == 'core_module'
    assert not config.interior_energetics.aragog.rheology.enabled
    assert config.outgas.calliope.melt_oxygen == 'none'


def test_archive_units_inputs_and_versions():
    """Check the interpretation of the step columns and identify the reference inputs."""
    source = json.loads((DATA / 'coupled_sources.json').read_text())
    assert source.get('units') == UNITS
    assert '2 significant digits' in source['comparison']
    assert 'unrounded' in source['comparison']
    assert {
        'fwl-mors',
        'fwl-zephyrus',
        'fwl-io',
        'fwl-calliope',
        'socrates',
        'jax',
        'jaxlib',
    } <= source['versions'].keys()
    assert source['environment'] == {
        'JAX_ENABLE_X64': '1',
        'XLA_FLAGS': '--xla_cpu_enable_fast_math=false',
    }
    for planet in REFERENCE:
        path = DATA / f'{planet}_atmosphere.toml'
        assert sha256(path.read_bytes()).hexdigest() == source['inputs'][path.name]


@pytest.mark.physics_invariant
def test_absolute_reference_ages_and_heat():
    """A common change of units cancels in the ratios of the runs."""
    runs = pd.read_csv(RUNS, comment='#')
    for planet, expected in REFERENCE.items():
        ref = runs.query("planet == @planet and gas_pressure == 'follow' and step == 0.01")
        assert ref['melt'].iloc[0] == pytest.approx(0.6)
        np.testing.assert_allclose(
            ref[['time_yr', 'core_heat_J']].iloc[-1], expected, rtol=1e-12
        )


def _crossings(time, melt, outward, targets):
    """Return ages [yr] at the first descent and outward heat [J] since the first target."""
    if melt[0] <= targets[0] or np.any(np.diff(time) <= 0):
        raise ValueError('Start above the first melt target and use increasing ages')
    ages = []
    for target in targets:
        below = np.flatnonzero(melt <= target)
        if not len(below):
            raise ValueError(f'No crossing at {target}')
        j = below[0]
        fraction = (melt[j - 1] - target) / (melt[j - 1] - melt[j])
        ages.append(time[j - 1] + fraction * (time[j] - time[j - 1]))
    heat = np.interp(ages, time, np.cumsum(outward))
    return np.array(ages), heat - heat[0]


@pytest.mark.physics_invariant
def test_first_descent_and_signed_heat_in_partial_steps():
    """The first half of the 8 J step precedes the interval. The next step returns 6 J."""
    time = np.array([1, 3, 6, 7, 9])
    melt = np.array([0.7, 0.5, 0.4, 0.7, 0.2])
    outward = np.array([1, 8, -6, 5, 14])
    ages, heat = _crossings(time, melt, outward, [0.6, 0.55, 0.5, 0.45, 0.4, 0.3])
    np.testing.assert_allclose(ages, [2, 2.5, 3, 4.5, 6, 8.6], rtol=1e-14)
    np.testing.assert_allclose(heat, [0, 2, 4, 1, -2, 14.2], rtol=1e-14)
    with pytest.raises(ValueError, match='No crossing'):
        _crossings(time, melt, outward, [0.6, 0.1])
    with pytest.raises(ValueError, match='Start above'):
        _crossings(time, melt, outward, [0.7, 0.6])
    with pytest.raises(ValueError, match='increasing ages'):
        _crossings(time[::-1], melt, outward, [0.6, 0.5])


def _series_key(planet, mode, step):
    """Identify a history by atmosphere, pressure rule and threshold in percentage points."""
    return f'{planet}_{mode}_{round(100 * step):02d}'


@pytest.mark.physics_invariant
def test_stored_histories_reproduce_every_crossing():
    """Recompute all ages and outward heat from the step columns, including both endpoints."""
    runs = pd.read_csv(RUNS, comment='#')
    source = json.loads((DATA / 'coupled_sources.json').read_text())
    histories = source['runtime_helpfile.csv']
    expected = {_series_key(r['planet'], r['gas_pressure'], r['step']) for r in histories}
    with np.load(DATA / 'coupled_steps.npz', allow_pickle=False) as archive:
        assert set(archive.files) == expected
        groups = runs.groupby(['planet', 'gas_pressure', 'step'])
        assert len(groups) == len(histories) == len(expected) == 8
        for key, series in groups:
            rows = archive[_series_key(*key)]
            assert rows.dtype.names == tuple(UNITS)
            ages, heat = _crossings(
                rows['Time'],
                rows['Phi_global'],
                rows['step_dE_F_cmb_J'],
                series['melt'].to_numpy(),
            )
            np.testing.assert_allclose(ages, series['time_yr'], rtol=1e-12)
            np.testing.assert_allclose(heat, series['core_heat_J'], rtol=2e-11, atol=0)


def _core_budget(rows, lo, hi):
    """Return structure energy and core energy change net of internal sources [J]."""
    time = rows['Time']
    jumps = rows['step_dE_struct_core_J']
    # Each nonzero jump belongs to the solve on the preceding row.
    np.testing.assert_array_equal(jumps[1:] != 0, rows['struct_converged'][:-1] == 1)
    structure = jumps[1:][(time[:-1] > lo) & (time[:-1] < hi)].sum()
    continuous = np.cumsum(rows['step_dE_core_J'] - jumps)
    start, end = np.interp([lo, hi], time, continuous)
    return structure, structure + (end - start)


@pytest.mark.physics_invariant
def test_thick_atmosphere_core_budget():
    """Compare the structure term, core energy and final core temperature with the reference."""
    runs = pd.read_csv(RUNS, comment='#').query("planet == 'thick'")
    reference = (3.268835659e29, 1.997894969e28)
    # Differences in the two energies [%] and final core temperature [K].
    expected = {
        ('follow', 0.02): (2.71, 49.17, -2.456),
        ('last_solve', 0.02): (3.62, 42.91, -2.821),
        ('follow', 0.05): (14.02, 243.09, -1.323),
        ('last_solve', 0.05): (14.68, 209.47, -2.241),
    }
    with np.load(DATA / 'coupled_steps.npz', allow_pickle=False) as archive:
        fine = archive['thick_follow_01']
        for (mode, step), series in runs.groupby(['gas_pressure', 'step']):
            rows = archive[_series_key('thick', mode, step)]
            lo, hi = series['time_yr'].iloc[[0, -1]]
            budget = _core_budget(rows, lo, hi)
            if step == pytest.approx(0.01):
                np.testing.assert_allclose(budget, reference, rtol=1e-9)
                assert rows['step_dE_struct_core_J'][-1] > 0
                assert rows['Time'][-2] < hi < rows['Time'][-1]
                continue
            differences = 100 * (np.divide(budget, reference) - 1)
            structure, change, temperature = expected[mode, step]
            assert differences == pytest.approx([structure, change], abs=0.005)
            delta = rows['T_cmb'][-1] - fine['T_cmb'][-1]
            assert delta == pytest.approx(temperature, abs=0.0005)


@pytest.mark.physics_invariant
def test_thin_atmosphere_solve_intervals():
    """Compare actual drops in melt fraction with the thresholds, in percentage points."""
    with np.load(DATA / 'coupled_steps.npz', allow_pickle=False) as archive:
        for key, mean, largest in [
            ('thin_follow_01', 1.41, 2.35),
            ('thin_follow_02', 2.42, 2.63),
            ('thin_last_solve_02', 2.42, 2.63),
        ]:
            rows = archive[key]
            melt = rows['Phi_global']
            start, end = (np.flatnonzero(melt <= target)[0] for target in (0.6, 0.15))
            solves = melt[start:end][rows['struct_converged'][start:end] == 1]
            assert -100 * np.diff(solves).mean() == pytest.approx(mean, abs=0.005)
            # Include both time steps that bracket the endpoints.
            drops = -100 * np.diff(melt[start - 1 : end + 1])
            assert drops.max() == pytest.approx(largest, abs=0.005)


def test_documented_age_and_heat_differences():
    """Match both signs and the order of the pressure rules in the comparison table."""
    page = DATA.parents[3] / 'docs' / 'Validation' / 'interior_struct' / 'gas_pressure.md'
    lines = [
        line
        for line in page.read_text().splitlines()
        if line.startswith(('| Thick |', '| Thin |'))
    ]
    assert len(lines) == len(CASES)
    for line, (planet, step, _, follow, held) in zip(lines, CASES, strict=True):
        cells = [cell.strip() for cell in line.strip('|').split('|')]
        assert cells[:2] == [planet.capitalize(), f'{step:.2f}']
        assert cells[2:] == [
            f'{follow[0]:.4f} %',
            f'{held[0]:.4f} %',
            f'{follow[1]:+.4f} %',
            f'{held[1]:+.4f} %',
        ]


def _errors(runs, mode, step, end):
    """Return mean age differences [%] by melt window and outward heat difference [%]."""
    fine = runs.query("gas_pressure == 'follow' and step == 0.01")
    run = runs.query('gas_pressure == @mode and step == @step')
    melt = np.arange(120, round(200 * end) - 1, -1) / 200
    for series in (run, fine):
        np.testing.assert_array_equal(series['melt'], melt)
        assert np.all(np.diff(series['time_yr']) > 0)
        # Each of these histories has a positive net flux out of the core in every interval.
        assert series['core_heat_J'].iloc[0] == 0.0
        assert np.all(np.diff(series['core_heat_J']) > 0)
    error = 100.0 * (run['time_yr'].to_numpy() / fine['time_yr'].to_numpy() - 1.0)
    mean = np.convolve(error, np.ones(WINDOW) / WINDOW, mode='valid')
    heat = 100.0 * (run['core_heat_J'].iloc[-1] / fine['core_heat_J'].iloc[-1] - 1.0)
    return melt[WINDOW - 1 :], mean, heat


@pytest.mark.physics_invariant
def test_cooling_time_and_core_heat_against_the_finer_melt_step(validation_plot):
    """Compare the runs in coupled_runs.csv with the 0.01 melt step for each planet.

    For follow, the age difference limit is 0.5% and the outward heat limit at step 0.02 is 1%.
    The calculated age and heat differences must match CASES within 0.00005 percentage points.
    """
    runs = pd.read_csv(RUNS, comment='#')
    shown = {}
    for planet, step, end, expected_follow, expected_held in CASES:
        case = runs[runs['planet'] == planet]
        melt, follow, heat = _errors(case, 'follow', step, end)
        _, held, held_heat = _errors(case, 'last_solve', step, end)
        assert np.all(np.abs(follow) < 0.5), (planet, step, np.abs(follow).max())
        if step <= 0.02:
            assert abs(heat) < 1.0
        assert (np.abs(follow).max(), heat) == pytest.approx(expected_follow, abs=0.00005)
        assert (np.abs(held).max(), held_heat) == pytest.approx(expected_held, abs=0.00005)
        shown[planet, step] = melt, follow, held

    delay = shown['thick', 0.02][2]
    assert delay[-2] == pytest.approx(0.793, abs=0.0005)
    assert delay[-2] < delay[-1] == delay.max()
    assert shown['thick', 0.05][2].max() > 1.0

    def figure():
        """Plot relative age differences at the lower end of each melt window."""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.6), sharey=True)
        for ax, ((planet, step), (melt, follow, held)) in zip(axes, shown.items(), strict=True):
            ax.axhspan(-0.5, 0.5, alpha=0.15, color='C0', lw=0, label='limit for follow')
            ax.plot(100.0 * melt, held, '--', color='C1', label='last_solve')
            ax.plot(100.0 * melt, follow, '-', color='C2', label='follow')
            ax.set(xlabel='Melt [%]', title=f'{planet.capitalize()}, {step:.0%}')
            ax.set_xlim(60, 10)
            ax.set_xticks([60, 40, 20])
        axes[0].set(ylabel='Age error [%]', ylim=(-0.7, 1.85))
        handles = axes[0].get_legend_handles_labels()
        legend = fig.legend(*handles, loc='lower center', ncol=3, frameon=False)
        fig.tight_layout(rect=(0.0, 0.12, 1.0, 1.0))
        fig.canvas.draw()
        labels = [
            legend,
            *(text for ax in axes for text in (ax.title, ax.xaxis.label, ax.yaxis.label)),
        ]
        for ax in axes:
            for line in ax.lines:
                for label in labels:
                    assert (
                        not line.get_path()
                        .transformed(line.get_transform())
                        .intersects_bbox(label.get_window_extent(), filled=False)
                    )
        return fig

    validation_plot(figure, 'interior_struct_gas_pressure_runs')
