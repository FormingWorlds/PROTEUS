"""Gas mass per surface pressure with the real CALLIOPE solver.

Module under test: ``proteus.outgas.mass_factor`` with ``proteus.atmos_clim.gas_shell`` and the
real chemistry. Invariant: the gas mass of the chemistry solve is the mass of the hydrostatic
shell above the surface pressure of that solve, integrated here over radius.
See ``docs/Validation/atmos_clim/gas_shell.md``.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import proteus.outgas.calliope as calliope_wrapper
from proteus.atmos_clim.gas_shell import EXTENDED_SLOPE, shell_mass_factor
from proteus.atmos_clim.shell_profile import ShellProfile
from proteus.outgas.calliope import calc_surface_pressures
from proteus.outgas.mass_factor import PASS_WEIGHT, settle_mass_factor, update_mass_factor
from proteus.outgas.wrapper import run_outgassing
from proteus.proteus import Proteus
from proteus.utils.constants import const_G, const_R, vol_gas_list
from proteus.utils.coupler import ZeroHelpfileRow
from proteus.utils.helper import ReadStatus, UpdateStatusfile

from ._from_o_budget_helpers import _earth_hf_row, _make_from_o_budget_config
from .test_fo2_start_smoke import _assert_legend_clear

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(120)]

H_BUDGET = np.array([1.0e21, 3.0e21, 1.0e22, 2.0e22, 4.0e22])  # kg, 250 to 1e4 ppm by mass
T_GROUND, T_TOP, KAPPA = 3000.0, 1000.0, 0.28  # K, K, adiabatic exponent
R_HILL = 1.5e9  # m
P_TOP = 1.0  # Pa


def _temperature(p, p_ground):
    """Adiabat above the ground, with the temperature T_TOP above it [K]."""
    return np.maximum(T_GROUND * (p / p_ground) ** KAPPA, T_TOP)


def _shell_mass(p_ground, row):
    """Gas mass [kg] between the ground and P_TOP, by steps in radius [m]."""
    m_int = row['gravity'] * row['R_int'] ** 2 / const_G
    specific = const_R / row['atm_kg_per_mol']  # J kg-1 K-1

    def slope(r, state):
        log_p, gas = state
        rho = np.exp(log_p) / (specific * _temperature(np.exp(log_p), p_ground))
        weight = rho * const_G * (m_int + gas) / r**2
        return -weight / np.exp(log_p), 4.0 * np.pi * r**2 * rho

    def at_top(_, state):
        return state[0] - np.log(P_TOP)

    at_top.terminal = True
    path = solve_ivp(
        slope,
        (row['R_int'], R_HILL),
        (np.log(p_ground), 0.0),
        events=at_top,
        rtol=1e-9,
        atol=(1e-9, 1e10),
        max_step=1e5,
    )
    assert path.t_events[0].size == 1, 'the column does not end below the Hill radius'
    return path.y[1, -1]


def _config(spherical):
    """CALLIOPE at 2 log units below the iron-wüstite buffer, below an AGNI atmosphere."""
    config = _make_from_o_budget_config(fO2_shift_IW=-2.0)
    config.atmos_clim.module = 'agni'
    config.outgas.spherical_mass = spherical
    return config


def _column(row):
    """Put the factor and the flag of the column above the row into it, as AGNI does."""
    p = np.geomspace(row['P_surf'] * 1e5, P_TOP, 300)
    p_over_rho = const_R * _temperature(p, p[0]) / row['atm_kg_per_mol']
    row['atm_mass_factor'], growth = shell_mass_factor(
        p, p_over_rho, row['R_int'], row['gravity'], R_HILL
    )
    assert growth < EXTENDED_SLOPE


def _planet(h_budget, spherical):
    """Row of an Earth, and a function that solves the chemistry and then the column."""
    config = _config(spherical)
    config.planet.fO2_source = 'user_constant'
    row = _earth_hf_row() | {'H_kg_total': h_budget, 'T_magma': T_GROUND}

    def solve(weight=1.0):
        update_mass_factor(config, row, initial=False, weight=weight)
        np.random.seed(1)
        calc_surface_pressures({'output': '/tmp/test'}, config, row)
        _column(row)
        return True

    return config, row, solve


def _solve(h_budget, spherical):
    """Row after 8 steps of chemistry and column, each with the factor of the step before."""
    _, row, solve = _planet(h_budget, spherical)
    for _ in range(8):
        solve()
    return row


def _gas_mass(row):
    """Gas mass [kg] of the chemistry solve."""
    return sum(row.get(f'{s}_kg_atm', 0.0) for s in vol_gas_list)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_chemistry_holds_the_gas_mass_of_the_shell(validation_plot):
    """The gas mass that CALLIOPE gives equals the mass of the shell above its surface
    pressure, for 5 hydrogen budgets on an Earth. The gas of a flat layer is about a third too
    light for the shell above its pressure, so that pressure is too high."""
    rows = {rule: [_solve(h, rule) for h in H_BUDGET] for rule in (True, False)}
    ratio = {
        rule: np.array([_gas_mass(r) / _shell_mass(r['P_surf'] * 1e5, r) for r in solved])
        for rule, solved in rows.items()
    }
    pressure = {rule: np.array([r['P_surf'] for r in solved]) for rule, solved in rows.items()}
    assert ratio[True] == pytest.approx(np.ones(5), rel=1e-4)
    assert np.all(ratio[False] < 0.7)
    assert np.all(pressure[True] < pressure[False])

    def figure():
        import matplotlib.pyplot as plt

        plt.rcParams['svg.fonttype'] = 'none'  # text as SVG text, not glyph paths
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6, 5.5), sharex=True)
        for rule, marker, label in ((True, 'o-', 'shell'), (False, 's--', 'flat layer')):
            ax.plot(H_BUDGET, pressure[rule], marker, mfc='none', label=label)
            ax2.plot(H_BUDGET, np.round(ratio[rule], 4), marker, mfc='none', label=label)
        ax.set_yscale('log')
        ax.set_ylabel('Pressure (bar)')
        ax2.set_xscale('log')
        ax2.set_xlabel('Hydrogen budget (kg)')
        ax2.set_ylabel('Mass ratio')
        ax.legend(loc='upper left')
        fig.tight_layout()
        _assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'outgas_mass_factor_calliope')


@pytest.mark.physics_invariant
@pytest.mark.parametrize('h_budget', H_BUDGET[[0, -1]])
def test_row_settles_on_the_shell_of_its_own_column(h_budget):
    """One row starts from a flat layer and repeats the chemistry and the column by the rule of
    a run. After 5 passes at most, its gas mass is within 0.5 % of the shell above its pressure,
    integrated over radius. Before the passes the gas is about a third too light."""
    config, row, solve = _planet(h_budget, True)
    solve()
    assert _gas_mass(row) / _shell_mass(row['P_surf'] * 1e5, row) < 0.7
    row |= {'atm_extended': 0.0, 'atm_mass_passes': 0.0}
    passes = settle_mass_factor(config, row, lambda: solve(PASS_WEIGHT))
    assert 1 <= passes <= 5 and row['atm_mass_passes'] == passes
    assert row['atm_mass_unsettled'] == 0.0
    shell = _shell_mass(row['P_surf'] * 1e5, row)
    assert _gas_mass(row) == pytest.approx(shell, rel=5e-3)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('h_budget', H_BUDGET[[0, -1]])
def test_chemistry_ends_at_the_pressure_of_the_last_column(h_budget):
    """The outgassing step of a run finds the pressure at which the last column holds the gas. The
    melt keeps less hydrogen at a lower pressure, so each solve has another gas mass and another
    molar mass. From a flat layer the gas mass ends within 0.2 % of the shell above the pressure
    of its own solve, integrated over radius, after at most 6 solves."""
    config, row, solve = _planet(h_budget, True)
    solve()
    p = np.geomspace(row['P_surf'] * 1e5, P_TOP, 300)
    ratio = np.full(300, const_R / row['atm_kg_per_mol'])
    profile = ShellProfile(p, _temperature(p, p[0]), ratio, 1.0, row['atm_kg_per_mol'])
    row |= {'atm_mass_factor': 1.0, 'atm_mass_factor_used': 1.0, 'hill_radius': R_HILL}
    solves = []

    def outgas(weight=1.0, factor=None):
        solves.append(factor)
        update_mass_factor(config, row, initial=False, weight=weight, factor=factor)
        np.random.seed(1)
        calc_surface_pressures({'output': '/tmp/test'}, config, row)
        row['M_atm'] = _gas_mass(row)

    planet = SimpleNamespace(
        config=config,
        hf_row=row,
        lid_sealed=False,
        atmos_o=SimpleNamespace(shell_profile=profile),
        _run_outgassing=outgas,
        _try_outgassing=lambda solve: solve() or True,
    )
    Proteus._outgas_under_the_column(planet)
    assert 2 <= len(solves) <= 6
    assert row['atm_mass_factor_used'] > 1.3
    shell = _shell_mass(row['P_surf'] * 1e5, row)
    assert _gas_mass(row) == pytest.approx(shell, rel=2e-3)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('source', ['user_constant', 'from_O_budget'])
def test_row_keeps_its_first_chemistry_when_a_later_solve_fails(source, tmp_path):
    """The search of a run asks for a second chemistry solve, and CALLIOPE uses up its guesses
    there, and again with 10 times as many. The row then equals one that made no search, in each
    column but the mark: same pressures, and the same mass of each element in gas and melt."""
    config, dirs = _config(spherical=True), {'output': str(tmp_path)}
    config.planet.fO2_source = source
    first = ZeroHelpfileRow() | _earth_hf_row(O_kg_total=2.0e21)
    first |= {'H_kg_total': 1.0e22, 'T_magma': T_GROUND, 'fO2_shift_IW_derived': -2.0}
    first |= {'atm_mass_factor': 1.0, 'atm_mass_factor_used': 1.0, 'hill_radius': R_HILL}
    name = 'equilibrium_atmosphere'
    message = 'Could not find solution for volatile abundances (max attempts, {})'
    if source == 'from_O_budget':
        name += '_authoritative_O'
        message = (
            'Could not find solution for volatile abundances + fO2 under authoritative-O mode '
            '(max attempts: {}). Final attempt: none'
        )
    real, guesses, ends = getattr(calliope_wrapper, name), [], []

    def solver(*args, **kwargs):
        guesses.append(kwargs['nguess'])
        if len(guesses) in (3, 4):  # the first is the solve of the row without a search
            raise RuntimeError(message.format(kwargs['nguess']))
        return real(*args, **kwargs)

    UpdateStatusfile(dirs, 1)
    with patch.object(calliope_wrapper, name, solver):
        for search in (False, True):
            row = dict(first)

            def outgas(weight=1.0, factor=None):
                update_mass_factor(config, row, initial=False, weight=weight, factor=factor)
                run_outgassing(dirs, config, row, initial=False)
                row['M_atm'] = _gas_mass(row)

            planet = SimpleNamespace(
                config=config,
                hf_row=row,
                lid_sealed=False,
                directories=dirs,
                atmos_o=SimpleNamespace(shell_profile=None),
                _run_outgassing=outgas,
            )
            planet._try_outgassing = lambda solve: Proteus._try_outgassing(planet, solve)
            if search:
                p = np.geomspace(ends[0]['P_surf'] * 1e5, P_TOP, 300)
                mu = ends[0]['atm_kg_per_mol']
                planet.atmos_o.shell_profile = ShellProfile(
                    p, _temperature(p, p[0]), np.full(300, const_R / mu), 1.0, mu
                )
            Proteus._outgas_under_the_column(planet)
            ends.append(row)
    assert len(guesses) == 5 and guesses[3] == 10 * guesses[2]
    assert ReadStatus(tmp_path) == 1
    alone, back = ends
    assert (alone.pop('atm_mass_unsettled'), back.pop('atm_mass_unsettled')) == (0.0, 1.0)
    assert alone['P_surf'] > 100.0  # bar
    assert back == alone


@pytest.mark.physics_invariant
@pytest.mark.parametrize('seed_at', ['start', 'reference'])
def test_run_starts_at_the_configured_fo2_of_the_shell(seed_at):
    """The first row has no column, so it seeds the oxygen for a flat layer. The init rows
    seed it again for the shell, which holds less gas pressure and here a fifth less oxygen.
    The seed made last is then held. It gives the configured offset of -2, a reference seed
    at the reference temperature above a molten mantle."""
    config = _config(spherical=True)
    config.params.resume = False
    config.planet.elements.O_mode = 'ic_chemistry'
    config.planet.elements.O_seed_at = seed_at
    config.planet.elements.O_seed_T = 2173.0
    config.outgas.solver_rtol, config.outgas.solver_atol = 1e-8, 1e-10
    row = ZeroHelpfileRow() | _earth_hf_row(O_kg_total=0.0)
    row |= {'H_kg_total': 1.0e22, 'T_magma': T_GROUND}
    seeds, offsets = [], []
    for step in range(6):
        initial = step < 4
        update_mass_factor(config, row, initial=initial)
        np.random.seed(1)
        run_outgassing({'output': '/tmp/test'}, config, row, initial=initial)
        assert row['O_kg_total'] == pytest.approx(row['O_kg_seed'], rel=1e-12)
        assert row['T_O_seed'] == pytest.approx(T_GROUND if seed_at == 'start' else 2173.0)
        seeds.append(row['O_kg_seed'])
        offsets.append(row['fO2_shift_IW_derived'])
        _column(row)
    assert row['atm_mass_factor_used'] > 1.4
    assert seeds[1] < 0.9 * seeds[0]
    assert seeds[2:4] == pytest.approx([seeds[1]] * 2, rel=1e-2)
    assert seeds[4:] == [seeds[3]] * 2
    if seed_at == 'reference':
        row |= {'T_magma': 2173.0, 'Phi_global': 1.0, 'M_mantle_liquid': row['M_mantle']}
    found = []
    for seed in (seeds[-1], seeds[0]):
        held = row | {'O_kg_seed': seed, 'O_kg_total': seed}
        np.random.seed(1)
        run_outgassing({'output': '/tmp/test'}, config, held, initial=False)
        found.append(held['fO2_shift_IW_derived'])
    assert found[0] == pytest.approx(-2.0, abs=1e-2)
    assert abs(found[1] + 2.0) > 0.05  # what the seed of the flat layer would give
    if seed_at == 'start':
        assert offsets[3:] == pytest.approx([-2.0] * 3, abs=1e-2)
