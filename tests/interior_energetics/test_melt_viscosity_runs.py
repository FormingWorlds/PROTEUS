"""
Validation of the melt viscosity in the coupled evolution of an Earth-mass planet.

Invariants: with ``interior_energetics.melt_viscosity = "constant"`` every column of every output
row equals that of the code without the setting. With the law for liquid MgSiO3 the planet
reaches 80 and 50 % melt at the time of a planet with a constant 0.02 Pa s, the viscosity of the
law in a hot magma ocean, and not at that of one with 100 Pa s. The 4 stored runs and the tool
that stores them: ``tools/verification/melt_viscosity/store_runs.py``. See
``docs/Validation/interior_energetics/melt_viscosity.md``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

_ROOT = Path(__file__).parents[2]
_DIR = _ROOT / 'tools' / 'verification' / 'melt_viscosity'
DATA = _ROOT / 'tests' / 'data' / 'melt_viscosity' / 'earth_mass_runs.npz'


def _tool():
    """Load store_runs.py of the tools folder."""
    spec = importlib.util.spec_from_file_location(
        'store_melt_viscosity_runs', _DIR / 'store_runs.py'
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


TOOL = _tool()


MELTS = (0.8, 0.5)  # melt fractions at which case 9 compares the times
RUNS = {
    'constant': '100 Pa s',
    'thin': '0.02 Pa s',
    'law': 'MgSiO$_3$ law',
}


def _figure(cases, marked=None):
    """Melt fraction, layer thickness and trapped share of the hydrogen against time for
    ``cases``, with every 5th row of ``marked`` as a point."""

    def panels(case):
        """Time [kyr] and the 3 quantities of the panels, from the first step on."""
        run = TOOL.read_case(DATA, case)
        run = run[run.Time > 0]
        trapped = 100.0 * run.H_kg_trapped / run.H_kg_total  # %
        layer = 1e3 * run.boundary_layer_thickness  # mm
        return run.Time / 1e3, (100.0 * run.Phi_global, layer, trapped)

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7.0, 6.4), layout='constrained')
        for case, style in zip(cases, ('-', '--', '-')):
            time, values = panels(case)
            for ax, y in zip(axes, values):
                ax.plot(time, y, style, lw=1.3, label=RUNS[case] if ax is axes[0] else None)
        if marked:
            time, values = panels(marked)
            for ax, y in zip(axes, values):
                label = 'without the setting' if ax is axes[0] else None
                ax.plot(time[::5], y[::5], 'o', ms=4, label=label)
        for ax, name in zip(axes, ('Melt [%]', 'Layer [mm]', 'Trapped H [%]')):
            ax.set_ylabel(name)
            ax.locator_params(nbins=5)
        axes[-1].set_xlabel('Time [kyr]')
        fig.legend(loc='outside upper center', ncol=3)
        return fig

    return figure


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_constant_gives_every_row_of_the_code_without_the_setting(validation_plot):
    """The text of all helpfile columns but the wall clock is the same for the 2 runs, in every
    row. The run with 0.02 Pa s and that with the law have other rows, so the text shows a
    change of the viscosity."""
    digest = TOOL.read_meta(DATA, 'digest')
    code = TOOL.read_meta(DATA, 'proteus')
    main, constant = (TOOL.read_case(DATA, case) for case in ('main', 'constant'))
    assert digest['main'] == digest['constant']
    assert code['main'] != code['constant'] == code['thin'] == code['law']
    assert len({digest[case] for case in RUNS}) == 3
    physics = [c for c in TOOL.COLUMNS if c != TOOL.WALL_CLOCK]
    assert np.array_equal(main[physics], constant[physics])
    assert constant.Phi_global.iloc[-1] < 0.5 < constant.Phi_global.iloc[0]
    validation_plot(
        _figure(['constant'], 'main'), 'interior_energetics_melt_viscosity_constant'
    )


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_law_cools_the_planet_like_a_melt_of_its_own_viscosity(validation_plot):
    """The planet with the law reaches 80 and 50 % melt within 10 % of the time of the planet with
    0.02 Pa s, and the planet with 100 Pa s does not. The law passes 0.02 Pa s near 2519 K, at 82 %
    melt, so its planet is first ahead and falls back later. Hydrogen only falls, by escape. The
    interior solver needs at most 1.2 times the steps that it needs with 100 Pa s."""
    runs = {case: TOOL.read_case(DATA, case) for case in RUNS}
    lead = {}
    for melt in MELTS:
        time = {case: TOOL.time_at_melt(run, melt) for case, run in runs.items()}
        assert time['law'] == pytest.approx(time['thin'], rel=0.10)
        assert abs(time['constant'] / time['thin'] - 1.0) > 0.10
        lead[melt] = time['thin'] / time['law'] - 1.0
    assert lead[0.8] > 0.0 > lead[0.5]
    steps = TOOL.read_steps(DATA, 0.95, 0.45)
    assert 0 < steps['law'] < 1.2 * steps['constant']
    for run in runs.values():
        hydrogen = run.H_kg_total[run.Time > 0].to_numpy()
        assert np.all(np.diff(hydrogen) <= 1e-9 * hydrogen[0])
    validation_plot(_figure(list(RUNS)), 'interior_energetics_melt_viscosity_law')


def test_the_tool_stores_the_rows_the_code_and_the_solver_steps(tmp_path):
    """A run folder of 3 rows and 2 solves comes back from the .npz: the rows, the versions, the
    steps of the solves in a range of melt fractions, and the time at 1 melt fraction. A digest
    ignores the wall clock and sees every other column."""
    log = (
        f'PROTEUS git hash  {"a" * 40}\nInterior module   aragog version 1.2.3\n'
        'EntropySolver: integrating from 0.0 to 5.0 yr (Phi_init=1.0000, atol_scale=1x)\n'
        'EntropySolver: 100 internal steps, 300 RHS evals\n'
        'EntropySolver: integrating from 5.0 to 9.0 yr (Phi_init=0.9000, atol_scale=1x)\n'
        'EntropySolver: 40 internal steps, 90 RHS evals\n'
    )
    melt = {'Phi_global': (1.0, 0.9, 0.7), 'Time': (0.0, 5.0, 9.0)}
    for i, case in enumerate(TOOL.CASES):
        rows = np.array([melt.get(c, (1.0, 2.0, 3.0)) for c in TOOL.COLUMNS]).T
        rows[:, TOOL.COLUMNS.index(TOOL.WALL_CLOCK)] += i
        rows[1, TOOL.COLUMNS.index('T_surf')] += case == 'law'
        (tmp_path / case).mkdir()
        text = '\n'.join('\t'.join(f'{v:.6e}' for v in row) for row in rows)
        table = '\t'.join(TOOL.COLUMNS) + '\n' + text + '\n'
        (tmp_path / case / 'runtime_helpfile.csv').write_text(table)
        (tmp_path / case / 'proteus_00.log').write_text(log)
    npz = tmp_path / 'runs.npz'
    TOOL.main([str(tmp_path), str(npz)])
    digest = TOOL.read_meta(npz, 'digest')
    assert digest['main'] == digest['constant'] == digest['thin'] != digest['law']
    assert TOOL.read_meta(npz, 'aragog')['thin'] == '1.2.3'
    assert TOOL.read_steps(npz, 0.95, 0.45) == dict.fromkeys(TOOL.CASES, 40)
    assert TOOL.read_steps(npz, 1.0, 0.45)['main'] == 140
    run = TOOL.read_case(npz, 'main')
    assert TOOL.time_at_melt(run, 0.8) == pytest.approx(7.0, rel=1e-12)
    with pytest.raises(ValueError, match='never falls'):
        TOOL.time_at_melt(run, 0.6)


def test_digest_keeps_empty_columns_and_line_endings(tmp_path):
    """Only the value of runtime can change without a change of digest."""
    path = tmp_path / 'rows.csv'

    def digest(row):
        """Hash a row with an empty field and a clock in the middle."""
        path.write_bytes(b'Time\truntime\tA\tB\n' + row)
        return TOOL.rows_digest(path)

    reference = digest(b'2\t0.2\t\t3\n')
    assert reference == digest(b'2\t9\t\t3\n')
    assert reference != digest(b'2\t0.2\t3\t\n')
    assert reference != digest(b'2\t0.2\t\t3\r\n')


@pytest.mark.parametrize('bad', ['extra', 'missing', 'orphan', 'duplicate', 'shift', 'empty'])
def test_solve_log_must_match_each_accepted_interval_once(bad):
    """The mass fraction belongs to the initial row, even when the log gives a different mean."""
    start = 'integrating from 1.00e+00 to 5.00e+00 yr (Phi_init=0.712)\n'
    end = 'EntropySolver: 120 internal steps\n'
    log = start + end
    bad_log = {
        'extra': log + end,
        'missing': start,
        'orphan': end,
        'duplicate': log * 2,
        'shift': log.replace('5.00e+00', '4.00e+00'),
        'empty': '',
    }[bad]
    rows = TOOL.pd.DataFrame({'Time': [0.0, 1.0, 5.0], 'Phi_global': [1.0, 0.93, 0.85]})
    with pytest.raises(ValueError, match='solve'):
        TOOL.solver_steps(bad_log, rows)
    np.testing.assert_array_equal(TOOL.solver_steps(log, rows), [[0.93, 120]])


def test_first_crossing_requires_a_finite_bracket():
    """A missing melt fraction cannot supply a crossing time."""
    run = TOOL.pd.DataFrame({'Time': [0.0, 1.0, 3.0], 'Phi_global': [1.0, np.nan, 0.7]})
    with pytest.raises(ValueError, match='finite'):
        TOOL.time_at_melt(run, 0.8)
    run.loc[1, 'Phi_global'] = 0.9
    assert TOOL.time_at_melt(run, 1.0) == pytest.approx(0.0)
    assert TOOL.time_at_melt(run, 0.8) == pytest.approx(2.0)
