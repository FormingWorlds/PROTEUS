"""The grid of the interior between two structure solves.

Module under test: ``proteus.interior_struct.slide``.
Invariants: each layer keeps its mass, the pressure falls and the radius rises outwards, the
top pressure is the surface pressure, G M(r) = g r^2 in each node, and the last interval is
repeated at most twice. The solves are planets of a constant-density core and a mantle whose
density rises with depth, contracted homologously: r scales with x, density with x^-3, gravity
with x^-2 and P - P_surf with x^-4, so each answer is known in closed form.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import netCDF4 as nc
import numpy as np
import pandas as pd
import pytest
from scipy.constants import G
from scipy.integrate import cumulative_trapezoid

from proteus.interior_struct import slide
from proteus.interior_struct.slide import (
    StructureSlide,
    StructureSolve,
    interval_fraction,
    read_slide_state,
    slid_mesh,
    slide_structure,
    state_at_step_end,
    write_slide_state,
)
from proteus.outgas.wrapper import run_crystallized
from proteus.utils.phys import surface_gravity

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

R_CORE, R_INT, M_CORE = 3.4e6, 6.5e6, 1.9e24  # [m], [m], [kg]


def _mantle_mass(r):
    """Mantle mass [kg] below r [m] for the density 7000 - 5e-4 r [kg m-3]."""
    return 4.0 * np.pi * (7000.0 * (r**3 - R_CORE**3) / 3.0 - 5e-4 * (r**4 - R_CORE**4) / 4.0)


def _planet(x=1.0, P_surf=3.0e7, nodes=70, power=1.0):
    """Hydrostatic mantle contracted by ``x``, on ``nodes`` nodes that ``power`` stretches."""
    r = R_CORE + (R_INT - R_CORE) * np.linspace(0.0, 1.0, nodes) ** power
    rho, fine = 7000.0 - 5e-4 * r, np.linspace(R_CORE, R_INT, 200_001)
    g_fine = G * (M_CORE + _mantle_mass(fine)) / fine**2
    weight = (7000.0 - 5e-4 * fine) * g_fine
    below = np.r_[0.0, np.cumsum(0.5 * (weight[1:] + weight[:-1]) * np.diff(fine))]
    P = below[-1] - np.interp(r, fine, below)
    g = G * (M_CORE + _mantle_mass(r)) / r**2
    return np.c_[x * r, P_surf + P / x**4, rho / x**3, g / x**2, np.linspace(5e3, 2e3, nodes)]


def _solve(x=1.0, Phi=0.3, P_surf=3.0e7, **grid):
    mesh = _planet(x, P_surf, **grid)
    return StructureSolve(mesh, Phi, mesh[0, 1] + 2.3e11 / x**4)


def _below(mesh):
    """Mantle mass [kg] below each node."""
    return cumulative_trapezoid(4 * np.pi * mesh[:, 0] ** 2 * mesh[:, 2], mesh[:, 0], initial=0)


def _mass(mesh):
    return _below(mesh)[-1]


@pytest.mark.physics_invariant
def test_the_grid_at_a_solve_is_the_solve_bit_by_bit():
    """At the melt fraction and surface pressure of the solve nothing moves, with and without
    an earlier solve, and the arrays of the solve are not changed by a later slide."""
    before, solve = _solve(1.0, 0.3), _solve(0.998, 0.25)
    kept = solve.mesh.copy()
    for earlier in (before, None):
        q = interval_fraction(0.25, solve, earlier)
        assert np.array_equal(slid_mesh(solve, earlier, q, solve.mesh[-1, 1]), kept)
    moved = slid_mesh(solve, before, 1.0, 5.0e7)
    assert not np.array_equal(moved, kept)
    assert np.array_equal(solve.mesh, kept)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_a_surface_load_moves_the_pressure_of_each_layer_by_the_load(validation_plot):
    """Layers of fixed mass and radius: the hydrostatic equation in mass coordinates,
    dP/dm = -G m / (4 pi r^4) (Zhang & Rogers 2022, doi 10.3847/1538-4357/ac8e65), holds no
    pressure, so the load of the atmosphere adds at each depth. Checked for an atmosphere that
    grows and for one that escapes."""
    solve = _solve(P_surf=3.0e7)
    r = solve.mesh[:, 0]
    m = M_CORE + _mantle_mass(r)
    dP_dm = -G * m / (4.0 * np.pi * r**4)
    layers = np.r_[np.cumsum((0.5 * (dP_dm[1:] + dP_dm[:-1]) * np.diff(m))[::-1])[::-1], 0.0]
    change = {}
    for load in (3.7e7, -2.9e7):
        mesh = slid_mesh(solve, None, 0.0, 3.0e7 + load)
        with_load, without = 3.0e7 + load - layers, 3.0e7 - layers  # the same integral, 2 tops
        change[load] = mesh[:, 1] - solve.mesh[:, 1], with_load - without
        assert change[load][0] == pytest.approx(change[load][1], rel=1e-6)
        assert mesh[:, 1] == pytest.approx(solve.mesh[:, 1] + load, rel=1e-12)
        assert np.array_equal(mesh[:, [0, 2, 3, 4]], solve.mesh[:, [0, 2, 3, 4]])
        # Discrimination: a pressure scaled with the surface pressure is off by GPa at the core.
        assert abs(solve.mesh[0, 1] * (3.0e7 + load) / 3.0e7 - mesh[0, 1]) > 1e9

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
        f = _mantle_mass(r) / _mantle_mass(r[-1])
        for i, (load, (got, exact)) in enumerate(change.items()):
            name = f'{load / 1e6:+.0f} MPa'
            ax.plot(f, exact / 1e6, color=f'C{i}', label=f'exact, {name}')
            ax.plot(f[::6], got[::6] / 1e6, 'o', color=f'C{i}', label=f'code, {name}')
        ax.set(xlabel='mantle mass fraction', ylabel='pressure change [MPa]')
        ax.set(xlim=(-0.02, 1.02), ylim=(-45, 45))
        fig.legend(loc='outside upper center', ncols=2, frameon=False)
        return fig

    validation_plot(figure, 'interior_struct_slide_surface_load')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_a_homologous_contraction_goes_on_with_its_scaling_laws(validation_plot):
    """2 solves contracted by x = 1 and 0.998 give at q = 1 the planet of x = 0.996: r with x,
    density with x^-3, gravity with x^-2, and the pressure change of the last interval again.
    The earlier solve can have other nodes (53 for 70, closer together at the core), since the
    change is read at equal mass: read at equal node number the radius is off by 380 km.
    The surface pressure rises from 10 to 30 and 45 MPa, and this load counts once."""
    solve, start = _solve(0.998, 0.25, 3.0e7), _planet(1.0, 1.0e7)
    truth = _planet(0.996, 4.5e7)
    change = (solve.mesh[:, 1] - 3.0e7) - (start[:, 1] - 1.0e7) + 1.5e7
    grids = {}
    for nodes, power in ((70, 1.0), (53, 1.4)):
        before, exact = _solve(1.0, 0.30, 1.0e7, nodes=nodes, power=power), nodes == 70
        q = interval_fraction(0.20, solve, before)
        mesh = grids[nodes] = slid_mesh(solve, before, q, 4.5e7)
        assert q == pytest.approx(1.0, rel=1e-12)
        assert mesh[:, 0] == pytest.approx(0.996 * start[:, 0], rel=1e-12 if exact else 2e-6)
        assert mesh[:, 2] == pytest.approx(0.996**-3 * start[:, 2], rel=1e-9 if exact else 2e-4)
        assert mesh[:, 3] == pytest.approx(0.996**-2 * start[:, 3], rel=1e-9 if exact else 4e-6)
        assert mesh[:, 1] - solve.mesh[:, 1] == pytest.approx(change, abs=1.0 if exact else 1e6)
        # The planet of x = 0.996 has x^-4 in the pressure: the straight line misses the core
        # pressure by the second-order term, below 2 % of the change; the held grid misses all.
        assert abs(mesh[0, 1] - truth[0, 1]) < 0.02 * (truth[0, 1] - solve.mesh[0, 1])
    assert truth[0, 1] - solve.mesh[0, 1] > 1.0e9
    by_number = np.interp(np.linspace(0, 1, 70), np.linspace(0, 1, 53), before.mesh[:, 0])
    assert np.abs(2.0 * solve.mesh[:, 0] - by_number - 0.996 * start[:, 0]).max() > 3e5

    def figure(column, unit, label):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
        f = _mantle_mass(start[:, 0]) / _mantle_mass(start[-1, 0])
        ax.plot(f, (truth - solve.mesh)[:, column] / unit, label='exact')
        for nodes, marker, first in ((70, 'o', 0), (53, 'x', 4)):
            got = (grids[nodes] - solve.mesh)[first::8, column] / unit
            ax.plot(f[first::8], got, marker, label=f'code, {nodes} nodes')
        ax.plot([0.0, 1.0], [0.0, 0.0], ':', label='grid held')
        ax.set(xlabel='mantle mass fraction', ylabel=label)
        fig.legend(loc='outside upper center', ncols=2, frameon=False)
        return fig

    validation_plot(
        lambda: figure(1, 1e9, 'pressure change [GPa]'), 'interior_struct_slide_pressure'
    )
    validation_plot(
        lambda: figure(0, 1e3, 'radius change [km]'), 'interior_struct_slide_radius'
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('first', [0.02, 0.49, 0.5, 0.51, 1.0])
def test_layers_keep_their_mass_on_uneven_nodes(first):
    """The outer mantle contracts more than the deep one, and the first layer above the core is
    2 to 100 % as thick as on an even grid, as in a structure solve. Each density follows from
    the thickness of its layer, dm = 4 pi r^2 rho dr, and each node keeps the mass below it."""
    mesh = _planet(nodes=250)
    mesh[1] = _planet(nodes=100_001)[round(first * 100_000 / 249)]
    r, s = mesh[:, 0], (mesh[:, 0] - R_CORE) / (R_INT - R_CORE)
    old, new = (r * (1.0 + sign * 0.004 * s**2) for sign in (1.0, -1.0))
    stretch = [
        1.0 + sign * 0.004 * (s**2 + 2.0 * r * s / (R_INT - R_CORE)) for sign in (1.0, -1.0)
    ]  # dr_old/dr and dr_new/dr
    wide = mesh.copy()
    wide[:, 0], wide[:, 2] = old, mesh[:, 2] * (r / old) ** 2 / stretch[0]
    moved = slid_mesh(
        StructureSolve(mesh, 0.25, 4e11), StructureSolve(wide, 0.3, 4e11), 1.0, 3e7
    )
    assert moved[:, 0] == pytest.approx(new, rel=1e-5)
    assert moved[:, 2] == pytest.approx(mesh[:, 2] * (r / new) ** 2 / stretch[1], rel=2e-3)
    assert _below(moved) == pytest.approx(_below(mesh), abs=1e-4 * _mass(mesh))
    assert abs(stretch[1][-1] - 1.0) > 0.01  # the held density is off by more


@pytest.mark.physics_invariant
def test_each_slid_grid_is_a_hydrostatic_mantle_of_the_same_mass():
    """Over the whole range of contraction, expansion, surface pressure and position in the
    interval: mass of the solve below each node, monotone r and P, P_surf on top, and
    g r^2 = G M(r)."""
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')

    @hypothesis.settings(max_examples=150, deadline=None)
    @hypothesis.given(
        x=st.floats(0.98, 1.02),
        Phi=st.floats(0.0, 1.0),
        P_surf=st.floats(0.0, 1e10),
        nodes=st.tuples(st.integers(20, 90), st.integers(40, 90)),
        power=st.tuples(st.floats(0.6, 1.6), st.floats(0.8, 1.4)),
    )
    @hypothesis.example(x=0.98, Phi=0.0, P_surf=0.0, nodes=(20, 40), power=(0.6, 1.4))
    @hypothesis.example(x=1.02, Phi=1.0, P_surf=1e10, nodes=(90, 70), power=(1.6, 1.0))
    def _check(x, Phi, P_surf, nodes, power):
        before = _solve(1.0, 0.40, nodes=nodes[0], power=power[0])
        solve = _solve(x, 0.35, nodes=nodes[1], power=power[1])
        q = interval_fraction(Phi, solve, before)
        mesh = slid_mesh(solve, before, q, P_surf)
        assert 0.0 <= q <= 2.0
        assert _mass(mesh) == pytest.approx(_mass(solve.mesh), rel=1e-12)
        assert _below(mesh) == pytest.approx(_below(solve.mesh), abs=1e-3 * _mass(mesh))
        assert (np.diff(mesh[:, 0]) > 0).all() and (np.diff(mesh[:, 1]) < 0).all()
        assert mesh[-1, 1] == pytest.approx(P_surf, rel=1e-15, abs=0.0)
        assert (mesh[:, 2] > 0).all()
        assert mesh[:, 3] * mesh[:, 0] ** 2 == pytest.approx(
            solve.mesh[:, 3] * solve.mesh[:, 0] ** 2, rel=1e-12
        )

    _check()


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'Phi_before, Phi_solve, Phi, expected',
    [
        (0.30, 0.25, 0.225, 0.5),
        (0.30, 0.25, 0.10, 2.0),
        (0.30, 0.25, 0.27, 0.0),
        (0.25, 0.30, 0.325, 0.5),
        (np.nan, 0.25, 0.20, 0.0),
        (1.0, 1.0, 0.9, 0.0),
        (1.0, 0.999, 0.9, 0.0),
        (1.05e-5, 1.0e-5, 0.0, 0.0),
        (1.0e-3, 0.0, 0.0, 0.0),
    ],
    ids=[
        'half an interval',
        'cut at 2',
        'melt fraction rises again',
        'mantle that melts',
        'first interval after the start',
        'molten mantle',
        'first crystals',
        'last melt',
        'solid mantle',
    ],
)
def test_the_melt_fraction_is_the_clock_of_the_interval(Phi_before, Phi_solve, Phi, expected):
    """q counts intervals of the melt fraction, 0 when it moves back and at most 2. An interval
    in which it hardly moved is no clock: the first crystals of a molten mantle (0.1 % of Phi
    while it cooled by 5 %) must not repeat that cooling twice at once."""
    solve, before = _solve(0.998, Phi_solve), _solve(1.0, Phi_before)
    assert interval_fraction(Phi, solve, before) == pytest.approx(expected, rel=1e-9)
    assert interval_fraction(Phi, solve, None) == pytest.approx(0.0, abs=1e-30)


@pytest.mark.physics_invariant
def test_a_grid_that_is_no_hydrostatic_mantle_is_refused():
    """A pressure below 0, a value that is not finite, a position outside the 2 intervals and
    layers that cross stop the run with the numbers in the message."""
    before, solve = _solve(1.0, 0.3), _solve(0.998, 0.25)
    for q, P_surf in ((0.0, -1.0), (0.0, np.nan), (2.5, 3e7), (-0.1, 3e7), (np.nan, 3e7)):
        with pytest.raises(RuntimeError, match='not a hydrostatic mantle'):
            slid_mesh(solve, before, q, P_surf)
    crossed = before.mesh.copy()
    crossed[:30, 1] += 6e9  # falls again in the next interval, below the 2 GPa of 1 layer
    with pytest.raises(RuntimeError, match=r'largest pressure step [1-9].*e\+09 Pa'):
        slid_mesh(solve, StructureSolve(crossed, 0.3, 4e11), 1.0, 3e7)
    # A mantle that was 2.1 times as thick is inside out 1 interval later: volume and density
    # are both negative, so the mass is right and only the order of the radii is wrong.
    puffed, r = solve.mesh.copy(), solve.mesh[:, 0]
    puffed[:, 0] = r[0] + 2.1 * (r - r[0])
    puffed[:, 2] *= np.gradient(r**3, edge_order=2) / np.gradient(
        puffed[:, 0] ** 3, edge_order=2
    )
    with pytest.raises(
        RuntimeError, match=r'smallest radius step -.* misses \d\.\d+e-(0[4-9]|1\d) of'
    ):
        slid_mesh(solve, StructureSolve(puffed, 0.3, 4e11), 1.0, 3e7)
    for column, value in ((4, np.nan), (2, 0.0)):  # 1 node without a temperature or a density
        hole = before.mesh.copy()
        hole[5, column] = value
        with pytest.raises(RuntimeError, match='not a hydrostatic mantle'):
            slid_mesh(StructureSolve(hole, 0.3, 4e11), None, 0.0, 3e7)
    # 3 thick layers that grow unevenly: the grid is monotone and misses 0.3 % of the mass.
    coarse = _solve(1.0, 0.25, nodes=4)
    uneven = coarse.mesh.copy()
    uneven[:, 0] *= 1.0 + 0.08 * np.linspace(0.0, 1.0, 4) ** 2
    with pytest.raises(RuntimeError, match=r'misses [1-9]\.\d+e-03 of the mantle mass'):
        slid_mesh(coarse, StructureSolve(uneven, 0.3, 4e11), 1.0, 3e7)
    # 6 thick layers: the error passes the limit when the density gets the mass of the mantle.
    coarse, before_coarse = _solve(0.998, 0.25, nodes=7), _solve(1.0, 0.3, nodes=6, power=1.4)
    with pytest.raises(RuntimeError, match=r'misses 1\.0e-03 of the mantle mass'):
        slid_mesh(coarse, before_coarse, 1.5, 3e7)
    assert np.array_equal(slid_mesh(solve, before, 0.0, 3e7), solve.mesh)
    hollow = before.mesh.copy()
    hollow[5, 2] = -1.0  # a layer of negative density
    with pytest.raises(RuntimeError, match='not a hydrostatic mantle'):
        slid_mesh(StructureSolve(hollow, 0.3, 4e11), None, 0.0, 3e7)


@pytest.mark.physics_invariant
def test_the_mass_of_the_final_grid_decides_and_not_that_of_a_step_before():
    """10 thick layers: the grid misses 1.13e-3 of the mass before the density gets the mass of
    the mantle and 8.2e-4 after it. The limit of 1e-3 holds for the grid that is used."""
    solve, before = _solve(0.998, 0.25, nodes=10, power=1.4), _solve(1.0, 0.3, nodes=5)
    mesh = slid_mesh(solve, before, 1.0, 3e7)
    misfit = np.abs(_below(mesh) - _below(solve.mesh)).max() / _mass(solve.mesh)
    assert misfit == pytest.approx(8.2e-4, rel=0.01)
    assert _mass(mesh) == pytest.approx(_mass(solve.mesh), rel=1e-12)


def _rows(*rows, impacts=None):
    table = pd.DataFrame(rows, columns=['Time', 'Phi_global', 'P_surf'])
    table['n_impacts_applied'] = [0.0] * len(rows) if impacts is None else impacts
    table['R_int'], table['gravity'] = R_INT, 10.0
    table['M_atm'] = 5.4e19 * table['P_surf']  # [kg], at this radius and gravity
    return table, table.iloc[-1].to_dict()


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'rows, dt, expected',
    [
        ([(0.0, 0.40, 100.0), (1e5, 0.38, 110.0)], 1e5, (0.36, 120.0)),
        ([(0.0, 0.40, 100.0), (1e5, 0.38, 110.0)], 2e4, (0.376, 112.0)),
        ([(0.0, 0.40, 100.0), (1e5, 0.38, 110.0), (1.01e5, 0.37, 130.0)], 1e5, (0.3403, 159.7)),
        ([(0.0, 0.40, 100.0), (1e5, 0.38, 50.0)], 1e5, (0.36, 25.0)),
        ([(0.0, 0.40, 10.0), (1e5, 0.38, 110.0)], 2e5, (0.34, 220.0)),
        ([(0.0, 0.20, 100.0), (1e5, 0.02, 110.0)], 1e5, (0.0, 120.0)),
        ([(0.0, 0.80, 100.0), (1e5, 0.95, 110.0)], 1e5, (1.0, 120.0)),
        ([(0.0, 0.40, 100.0), (0.0, 0.38, 110.0)], 1e5, (0.38, 110.0)),
        ([(0.0, 0.40, 0.0), (1e5, 0.38, 0.0)], 1e5, (0.36, 0.0)),
    ],
    ids=[
        'equal steps',
        'last short step',
        'step after a short row',
        'pressure falls by half',
        'pressure rises 11 times',
        'end of the mush',
        'mantle melts in full',
        'first step after the start',
        'no atmosphere',
    ],
)
def test_the_state_at_the_end_of_the_step_continues_the_last_rows(rows, dt, expected):
    """Straight line over the real step from at least half a step back; the melt fraction
    stays in 0..1 and the surface pressure within a factor of 2 of the row."""
    table, row = _rows(*rows)
    Phi, P_surf = state_at_step_end(row, table, dt)
    assert Phi == pytest.approx(expected[0], rel=1e-3, abs=1e-12)
    assert P_surf == pytest.approx(expected[1], rel=1e-3, abs=1e-12)
    assert state_at_step_end(row, table, 0.0) == (row['Phi_global'], row['P_surf'])
    assert state_at_step_end(row, None, dt) == (row['Phi_global'], row['P_surf'])
    assert state_at_step_end(row | {'M_atm': 0.0}, None, dt)[1] == row['P_surf']


def test_rows_before_an_impact_and_values_that_are_not_finite_give_no_trend():
    """The jump of a giant impact is no trend: the row of the impact is taken as it is, and the
    row after it follows the impact row. A value that is not finite, in the row, in the row
    before or in the step, and a surface pressure below 0 stop the run: the bounds of the
    prediction must not hide them."""
    rows = [(0.0, 0.1, 100.0), (1e5, 0.09, 101.0), (2e5, 0.9, 900.0), (3e5, 0.8, 800.0)]
    table, _ = _rows(*rows, impacts=[0.0, 0.0, 1.0, 1.0])
    impact = state_at_step_end(table.iloc[2].to_dict(), table[:3], 1e5)
    assert impact == pytest.approx((0.9, 900.0), rel=1e-12)
    after = state_at_step_end(table.iloc[3].to_dict(), table, 1e5)
    assert after == (pytest.approx(0.7), pytest.approx(700.0))
    names, short = ('Time', 'Phi_global', 'M_atm'), (1.2e5, 0.088, 101.2)
    for i, name, value in product((0, 1, 2), names, (np.nan, np.inf, -np.inf, -1.0)):
        bad, _ = _rows(*rows[:2], short)
        bad.loc[i, name] = value
        with pytest.raises(RuntimeError, match='No grid for the step'):
            state_at_step_end(bad.iloc[2].to_dict(), bad, 1e5)
    good, row = _rows(*rows[:2])
    alone = [({**row, k: v}, 1e5) for k in (*names, 'P_surf') for v in (np.nan, np.inf, -1.0)]
    for (start, dt), history in product(
        [*alone, (row, np.nan), (row, np.inf), (row, -1e5)], (good, None)
    ):
        with pytest.raises(RuntimeError, match='No grid for the step'):
            state_at_step_end(start, history, dt)


@pytest.mark.physics_invariant
def test_the_trend_of_the_surface_pressure_is_that_of_the_gas_mass():
    """At a fixed gas mass the pressure of the row holds, whatever changed it since the row
    before: a solve that moved the radius, or an outgassing module that counts the dissolved
    gas in its gravity. The line through the pressures gives 287 and 102 bar. A gas mass that
    grows by 5 % gives 5 % more pressure at the same time."""
    for P_before, P_surf in ((312.3, 300.0), (100.0, 101.0)):
        table, row = _rows((0.0, 0.40, P_before), (1e5, 0.38, P_surf))
        for growth in (1.0, 1.05):
            row['M_atm'] = 3.0e22
            table['M_atm'] = [3.0e22 * (2.0 - growth), 3.0e22]
            Phi, P_end = state_at_step_end(row, table, 1e5)
            assert Phi == pytest.approx(0.36, rel=1e-12)
            assert P_end == pytest.approx(growth * P_surf, rel=1e-12)
            assert abs(P_end - (2.0 * P_surf - P_before)) > 0.9  # the line through P_surf


@pytest.mark.parametrize('spacings', [1, 2, 3])
def test_a_step_near_the_resolution_of_the_time_has_a_state_at_its_end(spacings):
    """A step of a few float spacings of the time reads its trend from the row before, not from
    the row it starts from, where the trend is 0 / 0."""
    table, row = _rows((9.9e8, 0.40, 100.0), (1e9, 0.38, 110.0))
    Phi, P_surf = state_at_step_end(row, table, spacings * np.spacing(1e9))
    assert Phi == pytest.approx(0.38, rel=1e-12)
    assert P_surf == pytest.approx(110.0, rel=1e-12)


class _Run:
    """The part of a coupled run that the grid sees: the mesh file, the rows and the solves."""

    def __init__(self, tmp_path):
        self.file, self.state = str(tmp_path / 'zalmoxis_output.dat'), None
        self.row = {'Time': 0.0, 'Phi_global': 0.40, 'P_surf': 300.0, 'n_impacts_applied': 0.0}
        self.row |= {'M_atm': 5.4e19 * 300.0}
        self.row |= {'M_core': M_CORE, 'M_int': M_CORE + _mantle_mass(R_INT)}
        self.solve(1.0)
        self.rows = [dict(self.row)]

    def solve(self, x):
        """A structure solve: the file and the structure keys of the row."""
        mesh = _planet(x, self.row['P_surf'] * 1e5)
        np.savetxt(self.file, mesh, fmt='%.17e')
        self.row |= {'R_core': mesh[0, 0], 'R_int': mesh[-1, 0], 'P_cmb': mesh[0, 1]}
        self.row |= {'gravity': surface_gravity(self.row['M_int'], mesh[-1, 0])}
        self.row |= {'P_center': mesh[0, 1] + 2.3e11 / x**4}
        self.row |= {'struct_ref_Phi': self.row['Phi_global']}

    def step(self, Phi, P_surf, M_atm=None):
        """Slide for a step of 1e5 yr, then the state at its end, with the gas mass ``M_atm``
        [kg] or the one in proportion to the pressure."""
        dt = 1e5  # [yr]
        table = pd.DataFrame(self.rows)
        self.state = slide_structure(self.row, table, self.state, dt, self.file)
        self.row |= {'Time': self.row['Time'] + dt, 'Phi_global': Phi, 'P_surf': P_surf}
        self.row |= {'M_atm': 5.4e19 * P_surf if M_atm is None else M_atm}

    def end_row(self):
        self.rows.append(dict(self.row))


@pytest.mark.physics_invariant
def test_the_grid_carries_the_weight_of_the_atmosphere_at_the_end_of_the_step(tmp_path):
    """The gas mass grows by the same amount in each step. The grid then ends at its weight per
    area, M_atm g / (4 pi R_int^2), at the end of the step, also in the row after a solve that
    moved the radius back out and took 7e-4 off the mass of the interior. A straight line
    through the surface pressures carries that jump on and misses by more than 1 bar."""

    def gas(step):  # [kg]
        return 3.0e22 * (1.0 + 0.007 * step)

    def pressure(step):  # [bar]
        return 1e-5 * gas(step) * run.row['gravity'] / (4.0 * np.pi * run.row['R_int'] ** 2)

    run = _Run(tmp_path)
    for row in (run.row, run.rows[0]):
        row |= {'P_surf': pressure(0), 'M_atm': gas(0)}
    positions, line_error = [], {}  # [1], [bar]
    for i, x in enumerate((0.990, 0.988, None, 0.9875, None, None), start=1):
        run.step(0.40 - 0.05 * i, np.nan, gas(i))
        positions.append(run.row['struct_slide_q'])
        if i > 1:
            assert run.state.grid[-1, 1] == pytest.approx(1e5 * pressure(i), rel=1e-9)
            line = 2.0 * run.rows[-1]['P_surf'] - run.rows[-2]['P_surf']
            line_error[i] = line - pressure(i)
        run.row['P_surf'] = pressure(i)
        if x is not None:
            run.row['M_int'] *= 1.0 - 7e-4
            run.solve(x)
            run.row['P_surf'] = pressure(i)
        run.end_row()
    assert positions == pytest.approx([0.0, 0.0, 1.0, 2.0, 0.5, 1.0], abs=1e-9)
    assert min(abs(line_error[3]), abs(line_error[5])) > 1.0  # the rows after a solve


@pytest.mark.physics_invariant
@pytest.mark.parametrize('esc_rate', [0.0, 3.0e7], ids=['held', 'escaping'])
def test_a_frozen_atmosphere_keeps_its_pressure_on_the_moved_grid(tmp_path, esc_rate):
    """Once the mantle is solid the outgassing step only takes the escaped share off the surface
    pressure, also in the row in which a structure solve moved the radius. The grid of the next
    step ends at that pressure, less the share of 1 more step. A solve at 0.98 of the radius is
    no loss of gas: read as one, it takes 25 bar off."""
    config = SimpleNamespace(escape=SimpleNamespace(effective_reservoir='outgas'))
    config.outgas = SimpleNamespace(lid_seal=False)
    run = _Run(tmp_path)
    for x in (None, None, 0.98):
        P_surf, M_atm = run.row['P_surf'], run.row['M_atm']
        run.step(0.0, P_surf, M_atm)
        if x is not None:
            run.solve(x)
        run.row |= {'esc_rate_total': esc_rate, 'H2O_kg_atm': M_atm, 'H2O_bar': P_surf}
        run_crystallized(config, run.row, 1e5)
        run.end_row()
    share = run.rows[-1]['M_atm'] / run.rows[-2]['M_atm']
    assert share == pytest.approx(1.0 - esc_rate * 1e5 * 3.15576e7 / run.rows[-2]['M_atm'])
    run.step(0.0, 0.0)
    expected = run.rows[-1]['P_surf'] * (2.0 - 1.0 / share)
    assert run.state.grid[-1, 1] == pytest.approx(1e5 * expected, rel=1e-9)


@pytest.mark.physics_invariant
def test_the_row_and_the_mesh_file_hold_the_same_slid_structure(tmp_path):
    """From the second interval on the radii shrink between the solves. The file, the state and
    the row agree, and the row keeps G M_int = g R_int^2 and the core its mass. The structure
    of the initial condition starts no interval, so until then only the load moves."""
    run = _Run(tmp_path)
    run.step(0.35, 280.0)
    assert run.row['struct_slide_q'] == pytest.approx(0.0, abs=1e-30)
    run.solve(0.99)  # another temperature representation than the initial condition
    run.end_row()
    run.step(0.30, 260.0)
    assert run.row['struct_slide_q'] == pytest.approx(0.0, abs=1e-30)
    assert run.row['R_int'] == pytest.approx(0.99 * R_INT, rel=1e-14)
    # The gas mass fell by 20 parts in 300, so 260 parts are left at the radius of the row.
    assert run.state.grid[-1, 1] == pytest.approx(260.0e5, rel=1e-12)
    run.solve(0.988)
    run.end_row()
    run.step(0.25, 240.0)

    grid, row = np.loadtxt(run.file), run.row
    assert np.array_equal(grid, run.state.grid)
    assert row['struct_slide_q'] == pytest.approx(1.0, rel=1e-9)
    assert (row['R_core'], row['R_int'], row['P_cmb']) == (*grid[[0, -1], 0], grid[0, 1])
    assert row['R_int'] == pytest.approx(0.986 * R_INT, rel=1e-9)
    # 1e-5: the constants of the model and of scipy differ by 3e-6 in G.
    assert row['gravity'] * row['R_int'] ** 2 == pytest.approx(G * row['M_int'], rel=1e-5)
    assert row['gravity'] == pytest.approx(grid[-1, 3], rel=1e-5)
    stored = run.state.row
    volume = 4.0 / 3.0 * np.pi * row['R_core'] ** 3
    assert stored['core_density'] * volume == pytest.approx(M_CORE, rel=1e-12)
    # The core contracts with its mass: P_center - P_cmb goes with R_core^-4.
    assert row['P_center'] - row['P_cmb'] == pytest.approx(2.3e11 / 0.986**4, rel=1e-9)
    assert abs(2.3e11 / 0.988**4 - 2.3e11 / 0.986**4) > 1e9  # the held value


@pytest.mark.physics_invariant
def test_a_planet_that_lost_its_atmosphere_carries_1_atm(tmp_path):
    """Without an atmosphere the grid ends at 1 atm, the floor of the structure solve for bare
    rock, and not at the 300 bar of gas that the run started with."""
    run = _Run(tmp_path)
    run.step(0.35, 0.0)
    run.end_row()
    run.step(0.30, 0.0)
    assert run.state.grid[-1, 1] == pytest.approx(101325.0, rel=1e-12)
    drop = run.state.solve.mesh[:, 1] - run.state.grid[:, 1]
    assert drop == pytest.approx(300.0e5 - 101325.0, rel=1e-6)
    assert run.row['P_cmb'] == run.state.grid[0, 1]


def _run_between_solves(tmp_path):
    """A run with 2 solves, at Phi = 0.35 and 0.30, and the slide of 1 step after them."""
    run = _Run(tmp_path)
    for Phi, P_surf, x in ((0.35, 280.0, 0.990), (0.30, 260.0, 0.988)):
        run.step(Phi, P_surf)
        run.solve(x)
        run.end_row()
    run.step(0.28, 250.0)
    return run


@pytest.mark.physics_invariant
def test_a_failed_solve_leaves_the_interval_as_it_was(tmp_path):
    """A failed or refused solve puts the mesh file back and moves the reference melt fraction
    of the triggers. The slide goes on from the last 2 solves, not from the failed attempt."""
    run = _run_between_solves(tmp_path)
    run.row['struct_ref_Phi'] = 0.28  # the attempt after this step fails, the file is kept
    run.end_row()
    run.step(0.26, 240.0)

    assert run.state.solve.Phi == pytest.approx(0.30, rel=1e-12)
    assert run.state.before.Phi == pytest.approx(0.35, rel=1e-12)
    assert run.row['struct_slide_q'] == pytest.approx(0.8, rel=1e-9)  # (0.30 - 0.26) / 0.05
    assert run.row['R_int'] == pytest.approx((0.988 - 0.8 * 0.002) * R_INT, rel=1e-9)


@pytest.mark.parametrize('key', ['R_int', 'R_core'])
@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf, 0.0, 6.4e6])
def test_a_mesh_file_of_another_structure_than_the_row_is_refused(tmp_path, key, value):
    """A rejected solve whose mesh stayed on disk, and a row without a valid radius, stop the
    run. They must not become the last solve or a grid without an atmosphere."""
    run = _Run(tmp_path)
    held = np.loadtxt(run.file)
    run.row[key] = value
    row = dict(run.row)
    with pytest.raises(RuntimeError, match='is not the grid of the row'):
        slide_structure(run.row, None, None, 1e5, run.file)
    assert np.array_equal(np.loadtxt(run.file), held)
    np.testing.assert_equal(run.row, row)


def test_a_pressure_that_is_no_number_is_not_a_missing_atmosphere(tmp_path):
    """Half of the smallest step a float holds is 0, so the row is its own last row and the
    trend is 0/0. The run stops; it does not go on with 1 atm in place of 300 bar."""
    run = _Run(tmp_path)
    held, table = np.loadtxt(run.file), pd.DataFrame([run.row])
    with np.errstate(invalid='ignore', divide='ignore'):
        with pytest.raises(RuntimeError, match='not a hydrostatic mantle'):
            slide_structure(run.row, table, None, 5e-324, run.file)
    assert np.array_equal(np.loadtxt(run.file), held)


@pytest.mark.parametrize('key', ['R_int', 'R_core'])
@pytest.mark.parametrize('gap', [-1.5, -0.5, 0.5, 1.5])
def test_the_radii_of_the_mesh_file_and_the_row_agree_to_1_m(tmp_path, key, gap):
    """The helpfile rounds the radii, so a gap below 1 m passes and a larger one does not."""
    run = _Run(tmp_path)
    run.row[key] += gap
    refused = pytest.raises(RuntimeError, match='is not the grid of the row')
    with refused if abs(gap) > 1.0 else nullcontext():
        state = slide_structure(run.row, None, None, 1e5, run.file)
        assert run.row[key] == state.row[key]  # the radius of the file
    assert ('struct_slide_q' in run.row) == (abs(gap) < 1.0)  # a refused grid sets nothing


def test_a_mesh_file_that_is_cut_off_is_refused(tmp_path):
    """A mesh file without its last bytes still reads as numbers, with a surface temperature of
    2 K. The check of the file finds that its last line has no end."""
    run = _Run(tmp_path)
    with open(run.file, 'rb+') as file:
        file.truncate(file.seek(0, 2) - 5)  # the exponent of 2000 K
    assert np.loadtxt(run.file)[-1, [0, 4]] == pytest.approx([run.row['R_int'], 2.0])
    with pytest.raises(RuntimeError, match='is not the grid of the row'):
        slide_structure(run.row, None, None, 1e5, run.file)
    assert run.state is None and 'struct_slide_q' not in run.row


def test_a_grid_that_cannot_be_written_leaves_the_row_as_it_was(tmp_path, monkeypatch):
    """On a full disk the mesh file keeps the last grid, so the row keeps its structure."""
    run = _run_between_solves(tmp_path)
    run.end_row()
    held, row = np.loadtxt(run.file), dict(run.row)

    def full(*args, **kwargs):
        raise OSError(28, 'No space left on device')

    monkeypatch.setattr(slide, 'write_mesh_file', full)
    with pytest.raises(OSError, match='No space left'):
        run.step(0.26, 240.0)
    assert run.row == row and np.array_equal(np.loadtxt(run.file), held)


@pytest.mark.physics_invariant
def test_a_giant_impact_starts_the_slide_again(tmp_path):
    """After an impact the grid is that of its structure solve: no interval and no trend over
    the impact, and the next solve starts the first interval."""
    run = _run_between_solves(tmp_path)
    run.row |= {'n_impacts_applied': 1.0, 'Phi_global': 0.95, 'P_surf': 900.0}
    run.row['M_atm'] = 5.4e19 * 900.0
    run.solve(1.03)
    run.end_row()
    run.step(0.90, 880.0)

    assert run.state.before is None and np.isnan(run.state.solve.Phi)
    assert np.array_equal(run.state.grid, _planet(1.03, 900.0e5))
    run.solve(1.02)
    run.end_row()
    run.step(0.85, 860.0)
    assert run.row['struct_slide_q'] == pytest.approx(0.0, abs=1e-30)
    assert run.row['R_int'] == pytest.approx(1.02 * R_INT, rel=1e-14)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'solved', [True, False], ids=['row with a solve', 'row between solves']
)
def test_a_run_that_stops_between_two_solves_goes_on_with_the_same_grid(tmp_path, solved):
    """The state in the interior snapshot gives the next grid bit by bit, also when a structure
    solve came after the interior step of the last row. The first state holds no earlier solve
    and a melt fraction of NaN; it comes back as it was."""
    run = _Run(tmp_path)
    snapshot = tmp_path / '100p000_int.nc'
    steps = ((0.35, 280.0, 0.990), (0.30, 260.0, 0.988), (0.28, 250.0, 0.987))
    for i, (Phi, P_surf, x) in enumerate(steps):
        run.step(Phi, P_surf)
        with nc.Dataset(snapshot, 'w') as ds:
            write_slide_state(ds, run.state)
        stored = read_slide_state(snapshot)
        assert np.array_equal(stored.grid, run.state.grid) and stored.row == run.state.row
        assert (stored.before is None) is (i == 0)
        if i < 2 or solved:
            run.solve(x)
        run.end_row()

    mesh, row, table = np.loadtxt(run.file), dict(run.row), pd.DataFrame(run.rows)
    run.step(0.26, 240.0)
    np.savetxt(run.file, mesh, fmt='%.17e')
    again = slide_structure(row, table, stored, 1e5, run.file)
    assert isinstance(again, StructureSlide) and np.array_equal(again.grid, run.state.grid)
    assert again.row == run.state.row and again.solve.Phi == run.state.solve.Phi
    assert run.row['struct_slide_q'] > 0.1


def test_a_snapshot_without_a_slid_grid_holds_no_state(tmp_path):
    """A snapshot of a run without the slide reads as no state, and so does one whose writing
    stopped before all its solves were in it; a missing file is an error."""
    run = _run_between_solves(tmp_path)
    part = replace(run.state, before=replace(run.state.before, mesh=np.zeros((3, 4))))
    with nc.Dataset(tmp_path / 'part_int.nc', 'w') as ds:
        with pytest.raises((IndexError, ValueError)):
            write_slide_state(ds, part)
        assert 'slide_solve' in ds.variables and 'slide_grid' not in ds.variables
    assert read_slide_state(str(tmp_path / 'part_int.nc')) is None
    with nc.Dataset(tmp_path / 'a_int.nc', 'w') as ds:
        ds.createDimension('basic', 3)
    assert read_slide_state(str(tmp_path / 'a_int.nc')) is None
    with pytest.raises(FileNotFoundError):
        read_slide_state(str(tmp_path / 'b_int.nc'))
