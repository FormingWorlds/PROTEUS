"""The pressure of the gas on the mantle between 2 structure solves, on real solves and tables.

A planet of 4.8 Earth masses with a molten mantle of one entropy lies under 57 kbar of gas.
Zalmoxis solves its structure, Aragog reads it with ``gas_pressure = 'follow'``, and the PALEOS
P-S tables that PROTEUS writes give the temperature.

Invariants: the followed pressure is that of a new solve, less the small contraction of the
planet; the rock keeps its entropy and gains the enthalpy that the pressure adds, with its sign;
the ground warms as in the first row after a structure solve of a coupled run.
"""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from scipy.constants import G
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq

from proteus.config import read_config_object
from proteus.interior_energetics.aragog import AragogRunner
from proteus.interior_energetics.wrapper import evaluate_molten_state
from proteus.interior_struct import table_options as opts
from proteus.interior_struct import zalmoxis as zmod
from proteus.interior_struct.gas_pressure import TOP_TOLERANCE, surface_pressure_line
from proteus.utils.constants import M_earth

pytest.importorskip('aragog')
pytest.importorskip('zalmoxis.eos.melt_overlay')

pytestmark = [
    pytest.mark.slow,
    pytest.mark.timeout(3600),
]

ROOT = Path(__file__).parents[2]
DATA = ROOT / 'tests' / 'validation' / 'data' / 'gas_pressure'
JUMPS, STORED = DATA / 'ground_jumps.csv', DATA / 'new_solves.csv'
SAME = 0.002, 1.5e-5  # distance of a solve from its stored curve: [kbar], part of the pressure
KBAR = 1.0e8  # [Pa]
P_SURF = 57.0 * KBAR  # surface pressure of the first solve [Pa]
ENTROPY = 4311.6  # of the molten mantle [J kg-1 K-1], that of the coupled run of JUMPS
CHANGES = (1.0, 5.0, 10.0, -5.0)  # of the surface pressure [kbar]


@pytest.fixture(scope='module')
def config():
    """The planet, with the MgSiO3 tables of 2 phases; the process gets its options back."""
    planet = read_config_object(ROOT / 'input' / 'all_options.toml')
    planet.planet.mass_tot = 4.8
    planet.planet.temperature_mode = 'liquidus_super'
    planet.interior_struct.core_frac = 0.276
    z = planet.interior_struct.zalmoxis
    z.mantle_eos, z.melt_heat, z.brg_entropy = 'PALEOS-2phase:MgSiO3', 'twostate', 'debye893'
    z.dry_mantle, z.use_jax = True, False  # the numpy path takes T as a function of pressure
    z.gas_pressure = 'follow'
    liquid = zmod.load_zalmoxis_material_dictionaries()[z.mantle_eos]['melted_mantle']
    if not Path(liquid['eos_file']).is_file():
        pytest.skip('no PALEOS MgSiO3 tables in FWL_DATA')
    before = {option: opts.selected_value(option) for option in opts.OPTIONS}
    opts.select_table_options(planet, '')
    yield planet
    for option, value in before.items():
        opts.use_value(option, value)
    zmod._clear_superliquidus_cache()


@pytest.fixture(scope='module')
def eos(config, tmp_path_factory):
    """The P-S tables that PROTEUS writes for the planet."""
    from aragog.eos.entropy import EntropyEOS

    with pytest.MonkeyPatch.context() as mp:
        mp.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
        out = tmp_path_factory.mktemp('tables')
        return EntropyEOS(Path(zmod.generate_spider_tables(config, str(out))['eos_dir']))


def _at(eos, name, pressure, entropy=ENTROPY):
    """Property ``name`` of the tables at ``pressure`` [Pa] and ``entropy`` [J kg-1 K-1]."""
    pressure = np.asarray(pressure, dtype=float)
    return np.ravel(getattr(eos, name)(pressure, np.full_like(pressure, entropy)))


@pytest.fixture(scope='module')
def solves(config, eos, tmp_path_factory):
    """``zalmoxis_output.dat`` of a structure solve at each surface pressure, by its change
    [kbar]. The planet has the temperature of ``ENTROPY`` at every pressure up to the end of the
    tables, which lies in the core, and one temperature deeper in."""
    pressure = np.geomspace(1.0e9, eos.P_end, 6000)
    temperature = _at(eos, 'temperature', pressure)

    def adiabat(radius, p):
        return float(np.interp(p, pressure, temperature))

    files = {}
    for change in (0.0, *CHANGES):
        out = tmp_path_factory.mktemp('solve')
        (out / 'data').mkdir()
        zmod._density_cache.update(dict.fromkeys(zmod._density_cache))
        row = {'P_surf': (P_SURF + change * KBAR) / 1.0e5}
        zmod.zalmoxis_solver(config, str(out), row, temperature_function=adiabat)
        files[change] = out / 'data' / 'zalmoxis_output.dat'
    return files


def _structure(file):
    """Radius [m], pressure [Pa] and mass above [kg] of the mantle levels, base first."""
    r, p, rho = np.loadtxt(file)[:, :3].T
    mass = cumulative_trapezoid(4.0 * np.pi * r**2 * rho, r, initial=0.0)
    return r, p, mass[-1] - mass


def _solver(eos, file, entropy=ENTROPY):
    """An Aragog solver on the structure ``file``, with ``entropy`` in all of its cells."""
    from aragog.solver.entropy_solver import EntropySolver

    from tests.interior_energetics.test_aragog_core_balance_smoke import _parameters

    r = np.loadtxt(file)[:, 0]
    fields = dict(eos_method=2, eos_file=str(file), number_of_nodes=80)
    fields |= dict(inner_radius=float(r[0]), outer_radius=float(r[-1]))
    parameters = _parameters()
    parameters = replace(parameters, mesh=replace(parameters.mesh, **fields))
    solver = EntropySolver(parameters, entropy_eos=eos)
    solver.initialize()
    solver.set_initial_entropy(np.full(solver._n_stag, entropy))
    return solver


def _next_row(config, solver, p_surf):
    """Move ``solver`` to the surface pressure ``p_surf`` [Pa] as the loop does between solves;
    returns the output row that PROTEUS writes for this state."""
    n = solver._n_stag
    row = dict(Time=0.0, P_surf=p_surf / 1.0e5, F_atm=1.0e5, T_eqm=255.0, M_core=8.0e24)
    mesh = solver.parameters.mesh
    row |= dict(R_int=mesh.outer_radius, R_core=mesh.inner_radius, gravity=20.0)
    interior_o = SimpleNamespace(aragog_solver=solver, ic=2, tides=np.zeros(n))
    interior_o._last_entropy = solver._S0[:n].copy()
    settings = MagicMock()
    settings.interior_struct = config.interior_struct
    settings.planet = config.planet
    settings.interior_energetics.aragog.core_bc = 'energy_balance'
    with patch.object(AragogRunner, '_refresh_entropy_eos'):
        AragogRunner._replay_structure_update(settings, row, interior_o, 1.0)
    return AragogRunner._build_helpfile_output(evaluate_molten_state(solver, row), row)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_followed_pressure_is_that_of_a_new_structure_solve(
    config, eos, solves, validation_plot
):
    """Hydrostatic balance (Seager et al. 2007, Eqs. 1 and 2, doi:10.1086/521346): 1, 5 and
    10 kbar more gas and 5 kbar less change the pressure at equal mass above by the same amount
    at every depth, less the contraction of the planet. Against a new Zalmoxis solve the followed
    pressure is off by less than 5 percent of the change at 100 kbar below the surface and 20
    percent at 320 kbar, with the sign and, within a tenth, the size of 4 int eps dP, eps the
    fractional fall of the radius. A shift added twice or missing is off by 100 percent.

    The plot comes from stored curves, because solves on Linux and macOS differ by up to 0.035
    kbar at the base; each solve lies within ``SAME`` of its curve, 0.003 kbar at the surface and
    0.1 kbar at the base."""
    r, p, above = _structure(solves[0.0])
    depth = np.array([100.0, 320.0])  # pressure below the surface [kbar]
    table = np.loadtxt(STORED, delimiter=',', skiprows=5)
    assert table.shape == (4 * 21, 4) and np.isfinite(table).all()
    stored = {change: table[table[:, 0] == change, 1:].T for change in CHANGES}
    assert all(curves.shape == (3, 21) for curves in stored.values())
    for change, (levels, *curves) in stored.items():
        solver = _solver(eos, solves[0.0])
        _next_row(config, solver, P_SURF + change * KBAR)
        mesh = solver.evaluator.mesh
        followed = np.ravel(mesh.eos.get_pressure_from_radii(r))
        r_new, p_new, above_new = _structure(solves[change])
        order = np.argsort(above_new)
        at_equal_mass = [np.interp(above, above_new[order], y[order]) for y in (p_new, r_new)]
        gain = (at_equal_mass[0] - p) / (change * KBAR)
        missed = (at_equal_mass[0] - followed) / (change * KBAR)
        eps = 1.0 - at_equal_mass[1] / r
        law = cumulative_trapezoid(4.0 * eps[::-1], p[::-1], initial=0.0)[::-1] / (
            change * KBAR
        )
        below = (p - p[-1]) / KBAR
        at = [np.interp(depth, below[::-1], y[::-1]) for y in (missed, law)]
        assert np.all(at[0] > 0.0), (change, at)
        assert at[0][0] < 0.05 and at[0][1] < 0.20, (change, at)
        np.testing.assert_allclose(at[0], at[1], rtol=0.1)
        found = [np.interp(levels, below[::-1], y[::-1]) for y in (gain, 1.0 + law)]
        limit = (SAME[0] + SAME[1] * (P_SURF / KBAR + levels)) / abs(change)
        assert np.all(np.abs(np.subtract(found, curves)) <= limit), (change, STORED.name)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        ax.axvline(1.0, color=plt.rcParams['text.color'], alpha=0.5, ls='--', label='follow')
        for i, (change, (below, gain, law)) in enumerate(stored.items()):
            some = slice(i, None, 4)  # no mark lies on another
            label = f'{change:+.0f} kbar'
            ax.plot(gain[some], below[some], 'osD^'[i], color=f'C{i}', label=label)
            ax.plot(law, below, color=f'C{i}', lw=1)
        ax.set(xlabel='change of the pressure / change of the surface pressure')
        ax.set(ylabel='pressure below the surface [kbar]')
        ax.invert_yaxis()
        fig.legend(*ax.get_legend_handles_labels(), loc='lower center', ncol=5, frameon=False)
        fig.tight_layout(rect=(0.0, 0.07, 1.0, 1.0))
        return fig

    validation_plot(figure, 'interior_struct_gas_pressure_new_solve')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_rock_takes_the_enthalpy_and_the_temperature_of_the_table(
    config, eos, solves, validation_plot
):
    """10 kbar more and 5 kbar less gas on the solved mantle, at the entropy of each cell: the
    heat equation gives the top cell the temperature of the table at the new pressure within 1e-6
    K, and warms each cell by the step of the table within 1 percent (near the liquidus it blends
    the 2 phases, up to 3.7 K at every pressure). The booked enthalpy is the sum of m int dP / rho
    over the cells within 0.3 percent, positive for more gas."""

    def cells(solver):
        """Temperature [K] of each cell from the phase evaluator of the heat equation."""
        solver.state.update(solver._S0[: solver._n_stag], 0.0)
        return np.ravel(solver.state.phase_staggered.temperature()).copy()

    shown = {}
    for change in (10.0, -5.0):
        solver = _solver(eos, solves[0.0])
        mass, old, before = np.ravel(solver._mass_flat), solver._P_stag_flat, cells(solver)
        added = _next_row(config, solver, P_SURF + change * KBAR)['step_dE_compression_J']
        np.testing.assert_allclose(solver._P_stag_flat - old, change * KBAR, rtol=1e-9)
        temperature, start = cells(solver), _at(eos, 'temperature', old)
        expected = _at(eos, 'temperature', old + change * KBAR)
        assert temperature[-1] == pytest.approx(expected[-1], abs=1e-6)
        np.testing.assert_allclose(temperature - before, expected - start, rtol=0.01)
        levels = old + np.linspace(0.0, 1.0, 5)[:, None] * change * KBAR
        volume = np.array([1.0 / _at(eos, 'density', q) for q in levels])  # [m3 kg-1]
        simpson = np.array([1.0, 4.0, 2.0, 4.0, 1.0]) @ volume / 12.0
        assert added == pytest.approx(np.sum(mass * simpson) * change * KBAR, rel=3e-3)
        assert np.sign(added) == np.sign(change)
        shown[change] = old / 1.0e9, temperature - before, expected - start

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        for i, (change, (pressure, solved, table)) in enumerate(shown.items()):
            label = f'{change:+.0f} kbar'
            some = np.unique(np.geomspace(1, pressure.size, 16).astype(int)) * -1
            ax.plot(pressure, table.round(3), color=f'C{i}', lw=1, label=f'table, {label}')
            ax.plot(pressure[some], solved[some].round(3), 'os'[i], color=f'C{i}', label=label)
        ax.set(xlabel='pressure before the change [GPa]', xscale='log')
        ax.set(ylabel='change of the temperature [K]')
        fig.legend(*ax.get_legend_handles_labels(), loc='lower center', ncol=4, frameon=False)
        fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
        return fig

    validation_plot(figure, 'interior_struct_gas_pressure_rock')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_ground_jumps_of_a_coupled_run_are_those_of_the_followed_pressure(
    config, eos, solves, tmp_path, validation_plot
):
    """5 jumps of the ground temperature in the first row after a structure solve of a coupled
    run with ``last_solve``, 95 to 74 percent melt: 3.7 to 3.9 K per 1,000 bar. The followed
    pressure gives ``T_magma`` each jump within 2.5 percent from the state before it. A mantle
    that held the gas of the row after the solve would jump by more than 5 percent less.

    A file that names the gas of that later row as the gas of its solve leaves the ground as it
    is, since no pressure falls below the gas; its error of 300 to 700 bar is in the deep mantle."""
    with open(JUMPS) as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith('#')))
    assert len(rows) == 5
    columns, shown = np.loadtxt(solves[0.0]), []
    for row in rows:
        p_ref, p_now, late, before, after = (
            float(row[k]) for k in ('P_solve', 'P_now', 'P_solve_late', 'T_before', 'T_after')
        )

        def step(held, named):
            """Rise of the ground [K] and of the pressure at the base [bar] for a mantle solved
            under ``held`` [bar] of gas, whose file names ``named`` [bar]."""
            file = tmp_path / 'structure.dat'
            table = columns.copy()
            table[:, 1] += held * 1.0e5 - columns[-1, 1]
            footer = surface_pressure_line(named * 1.0e5).rstrip()
            np.savetxt(file, table, fmt='%.17e', footer=footer, comments='')

            def excess(s):
                return _at(eos, 'temperature', [held * 1.0e5], s)[0] - before

            solver = _solver(eos, file, brentq(excess, 4000.0, 4600.0, xtol=1e-9))
            ground = _next_row(config, solver, p_now * 1.0e5)['T_magma']
            return ground - before, (solver._P_basic_flat[0] - table[0, 1]) / 1.0e5

        jump = after - before
        (followed, base), (other_mantle, _) = step(p_ref, p_ref), step(late, late)
        assert followed == pytest.approx(jump, rel=0.025)
        assert base == pytest.approx(p_now - p_ref, abs=0.01)
        assert other_mantle < 0.95 * jump
        ground, base = step(p_ref, late)
        assert ground == pytest.approx(followed, abs=1e-6)
        assert p_now - p_ref - base > 300.0
        shown.append((100.0 * float(row['melt']), jump, followed, other_mantle))

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        melt, *jumps = np.round(np.transpose(shown), 3)
        labels = ('coupled run', 'follow', 'mantle 1 row later')
        for y, marker, size, label in zip(jumps, 'oxv', (10, 7, 7), labels):
            ax.plot(melt, y, marker, ms=size, mfc='none', label=label)
        ax.invert_xaxis()
        ax.set(xlabel='melt [%]', ylabel='jump of the ground temperature [K]')
        fig.legend(*ax.get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)
        fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
        return fig

    validation_plot(figure, 'interior_struct_gas_pressure_jumps')


@pytest.mark.physics_invariant
def test_each_solve_has_the_planet_mass_and_its_surface_pressure(eos, solves):
    """The gravity of the top level gives the 4.8 Earth masses of the planet in all solves within
    1e-4, the top level and the last line of each file hold the surface pressure that the solve
    was asked for, and each level has the temperature of ``ENTROPY`` at its pressure."""
    top = {change: np.loadtxt(file)[-1] for change, file in solves.items()}
    mass = [level[3] * level[0] ** 2 / G for level in top.values()]
    np.testing.assert_allclose(mass, 4.8 * M_earth, rtol=1e-4)
    for change, file in solves.items():
        asked = P_SURF + change * KBAR
        name, _, value = file.read_text().splitlines()[-1].partition(' = ')
        assert name == '# surface_pressure_Pa'
        assert float(value) == pytest.approx(asked, rel=1e-12)
        assert top[change][1] == pytest.approx(asked, abs=TOP_TOLERANCE)
        pressure, temperature = np.loadtxt(file, usecols=(1, 4), unpack=True)
        assert pressure.max() < eos.P_end
        np.testing.assert_allclose(temperature, _at(eos, 'temperature', pressure), rtol=1e-4)
