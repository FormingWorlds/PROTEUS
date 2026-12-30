"""Tests for ``src/proteus/outgas/column_pressure.py``: the surface pressure at which a column
holds the mass of the atmosphere.

Invariants covered:
  - the column mass equals the mass of the atmosphere at the accepted pressure
  - a thin atmosphere keeps the pressure ``M g / (4 pi R^2)``
  - the row holds the state of the accepted ratio
  - a search without a solution, or beyond the density tables, raises

See docs/How-to/testing.md and docs/Explanations/test_framework.md.
"""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace

import numpy as np
import pytest

from proteus.outgas.column_pressure import (
    MASS_RTOL,
    P_TABLE_MAX,
    mass_ratio,
    solve_column_pressure,
    warn_thin_shell,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# Interior of the test planet: 4.72 Earth masses, 1.54 Earth radii
GRAVITY, R_INT = 19.5, 9.817e6
AREA = 4.0 * math.pi * R_INT**2


def _thin_pressure(mass: float) -> float:
    """Surface pressure [bar] of a thin shell of ``mass`` [kg]."""
    return mass * GRAVITY / AREA * 1e-5


class _Planet:
    """An atmosphere of fixed mass whose column holds ``1 + (P / p0)**a`` thin shells."""

    def __init__(self, mass, p0=math.inf, a=1.0):
        self.mass, self.p0, self.a, self.calls = mass, p0, a, 0
        self.row = {'atm_mass_ratio': 0.0}

    def ratio(self, p_bar):
        return 1.0 + (p_bar / self.p0) ** self.a

    def partition(self):
        self.calls += 1
        self.row['H2_kg_atm'] = 0.7 * self.mass
        self.row['He_kg_atm'] = 0.3 * self.mass
        self.row['P_surf'] = _thin_pressure(self.mass) / self.row['atm_mass_ratio']

    def column_mass(self, row):
        return self.ratio(row['P_surf']) * row['P_surf'] * 1e5 * AREA / GRAVITY

    def solve(self):
        solve_column_pressure(self.row, self.partition, self.column_mass)
        return self.row


@pytest.mark.parametrize(
    ('stored', 'expected'),
    [
        pytest.param(2.5, 2.5, id='recorded'),
        pytest.param(0.0, 1.0, id='older-helpfile'),
        pytest.param(float('nan'), 1.0, id='unreadable'),
        pytest.param(-1.0, 1.0, id='negative'),
    ],
)
def test_a_row_without_a_usable_ratio_is_a_thin_shell(stored, expected):
    """A missing, zero, negative or NaN ratio reads as 1, so an older row keeps its pressure.

    A run resumed with the thin relation drops a stored ratio.
    """
    column, thin = (
        SimpleNamespace(outgas=SimpleNamespace(surface_pressure=option))
        for option in ('column', 'thin')
    )
    assert mass_ratio(column, {'atm_mass_ratio': stored}) == pytest.approx(expected, rel=1e-15)
    assert mass_ratio(column, {}) == pytest.approx(1.0, rel=1e-15)
    assert mass_ratio(thin, {'atm_mass_ratio': stored}) == pytest.approx(1.0, rel=1e-15)


@pytest.mark.physics_invariant
def test_a_thin_atmosphere_keeps_the_thin_pressure():
    """A column that holds the thin mass at every pressure needs one evaluation, at ratio 1."""
    planet = _Planet(4.0e20)
    row = planet.solve()
    assert row['P_surf'] == pytest.approx(_thin_pressure(4.0e20), rel=1e-12)
    assert row['atm_mass_ratio'] == pytest.approx(1.0, rel=1e-12)
    assert planet.calls == 1


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_pressure_solves_the_closed_form_column(validation_plot):
    """A column of ``1 + P / p0`` thin shells has ``P (1 + P / p0) = P_thin``.

    The positive root of that quadratic is the analytic answer, from a thin atmosphere of
    1e21 kg to a young envelope of 3e24 kg. The thin pressure, the plausible wrong answer,
    is more than twice too high for the envelopes.
    """
    p0 = 2.0e4
    masses = np.geomspace(1.0e21, 3.0e24, 8)
    thin = np.array([_thin_pressure(m) for m in masses])

    def root(p_thin):
        return 0.5 * p0 * (np.sqrt(1.0 + 4.0 * p_thin / p0) - 1.0)

    analytic = root(thin)
    solved = []
    for mass, expected in zip(masses, analytic, strict=True):
        planet = _Planet(mass, p0=p0)
        row = planet.solve()
        assert row['P_surf'] == pytest.approx(expected, rel=2.0 * MASS_RTOL)
        assert planet.column_mass(row) == pytest.approx(mass, rel=2.0 * MASS_RTOL)
        solved.append(row['P_surf'])
    assert thin[-1] / analytic[-1] > 2.0
    assert thin[0] / analytic[0] == pytest.approx(1.0, abs=0.02)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        fine = np.geomspace(masses[0], masses[-1], 60)
        ax.loglog(fine, root(_thin_pressure(fine)), '-', label='Column, analytic')
        ax.loglog(masses, thin, ':', label='Thin shell')
        ax.loglog(masses, solved, 'o', label='Column, pressure solve')
        ax.set_xlabel('Mass of the atmosphere [kg]')
        ax.set_ylabel('Surface pressure [bar]')
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    validation_plot(figure, 'outgas_column_pressure_closed_form')


@pytest.mark.physics_invariant
@pytest.mark.parametrize('start', [0.0, 40.0], ids=['from-thin', 'from-a-larger-ratio'])
def test_a_steep_column_is_solved_where_a_fixed_point_diverges(start):
    """The ratio of an inflated envelope can rise faster than the pressure (a = 1.75).

    Reusing the ratio of the last pressure then moves away from the solution, which the
    control shows; the bracketed search reaches it from both sides.
    """
    planet = _Planet(3.0e24, p0=5.0e4, a=1.75)
    planet.row['atm_mass_ratio'] = start
    row = planet.solve()
    assert planet.column_mass(row) == pytest.approx(3.0e24, rel=2.0 * MASS_RTOL)
    assert planet.calls < 15

    p_thin, solution = _thin_pressure(3.0e24), row['P_surf']
    p = 1.01 * solution
    for _ in range(6):
        p = p_thin / planet.ratio(p)
    assert abs(math.log(p / solution)) > 5.0 * math.log(1.01)


@pytest.mark.physics_invariant
def test_a_ratio_that_jumps_with_pressure_needs_the_bracket():
    """A ratio that rises from 1 to 6 within a few percent of one pressure, near the solution.

    The secant step alone jumps back and forth over the rise and does not converge in 40
    evaluations; the bracket halves the interval instead.
    """
    planet = _Planet(1.0e24)
    planet.ratio = lambda p: 1.0 + 5.0 / (1.0 + (p / 8.1e4) ** (-50.0))
    row = planet.solve()
    assert planet.column_mass(row) == pytest.approx(1.0e24, rel=2.0 * MASS_RTOL)
    assert 1.5 < row['atm_mass_ratio'] < 5.9
    assert planet.calls < 30


@pytest.mark.physics_invariant
def test_the_row_holds_the_state_of_the_accepted_ratio():
    """Pressure, ratio and masses of the row belong to one evaluation, the last one."""
    planet = _Planet(8.0e23, p0=3.0e4, a=0.6)
    row = planet.solve()
    assert row['P_surf'] * row['atm_mass_ratio'] == pytest.approx(
        _thin_pressure(8.0e23), rel=1e-12
    )
    assert row['H2_kg_atm'] + row['He_kg_atm'] == pytest.approx(8.0e23, rel=1e-12)
    assert row['atm_mass_ratio'] > 1.5
    # A second solve starts from the stored ratio and accepts it at once
    calls = planet.calls
    planet.solve()
    assert planet.calls == calls + 1


def test_a_column_without_a_solution_raises():
    """A column mass that jumps across the target has no solution within the tolerance."""
    planet = _Planet(1.0e23)

    def jump(row):
        return 1.1e23 if row['P_surf'] > 0.5 * _thin_pressure(1.0e23) else 0.9e23

    with pytest.raises(RuntimeError, match='No surface pressure found'):
        solve_column_pressure(planet.row, planet.partition, jump)
    assert planet.calls == 40


@pytest.mark.parametrize('held', [0.0, float('nan')], ids=['empty', 'not-a-number'])
def test_an_unreadable_column_mass_raises(held):
    """An empty or NaN column cannot be matched, and the search stops at once."""
    planet = _Planet(1.0e23)
    with pytest.raises(RuntimeError, match='Cannot match a column'):
        solve_column_pressure(planet.row, planet.partition, lambda row: held)
    assert planet.calls == 1


def test_a_pressure_beyond_the_density_tables_raises():
    """A thin gas of 1e25 kg needs 1.6e6 bar, beyond the 1e6 bar of the AGNI tables."""
    mass = 1.0e25
    assert _thin_pressure(mass) > P_TABLE_MAX
    with pytest.raises(RuntimeError, match='beyond the density tables'):
        _Planet(mass).solve()
    assert _Planet(0.5 * mass).solve()['P_surf'] < P_TABLE_MAX


@pytest.mark.parametrize(
    ('option', 'held', 'warns'),
    [
        pytest.param('thin', 1.39, True, id='sub-neptune'),
        pytest.param('thin', 1.04, False, id='steam-300-bar'),
        pytest.param('thin', 0.0, False, id='no-column-recorded'),
        pytest.param('column', 1.39, False, id='column'),
    ],
)
def test_the_warning_names_a_column_that_holds_too_much_gas(option, held, warns, caplog):
    """The thin relation warns above 1.1 times the mass, and never with the column relation."""
    config = SimpleNamespace(outgas=SimpleNamespace(surface_pressure=option))
    row = {'M_atm': 3.0e23, 'M_atm_column': held * 3.0e23}
    with caplog.at_level(logging.WARNING):
        assert warn_thin_shell(config, row) is warns
    assert ('outgas.surface_pressure = "column"' in caplog.text) is warns
