"""
Validation of the separation flux of Aragog on stored coupled runs of PROTEUS.

Invariants: separation never heats the clear magma above a mush, and no cell gives away a phase
that it does not hold. The tool that stores and measures the runs, with its own tests here:
``tools/verification/separation_flux/clear_magma.py``. The flux between 2 cells:
``test_separation_flux_validation.py``. See
``docs/Validation/interior_energetics/separation_flux.md``.
"""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_ROOT = Path(__file__).parents[2]
_TOOL = _ROOT / 'tools' / 'verification' / 'separation_flux' / 'clear_magma.py'
RUNS = _ROOT / 'tests' / 'data' / 'separation_flux' / 'clear_magma.npz'
# Per planet, from the stored runs: the steps with each flux, the end [yr], the steps with a clear
# top over a mush, the largest separation flux [W/m^2] and the last top temperatures [K].
RECORD = {
    'oxidised': ((50, 40), 165000.0, 50, 20876.1, (2334.544, 2327.342)),
    'cold': ((100, 100), 46000.0, 92, 24338.4, (2103.671, 2103.670)),
}
SOLIDUS, LIQUIDUS = np.array([1000.0, 1000.0]), np.array([2000.0, 1900.0])  # at 1 and 2 Pa


@pytest.fixture(scope='module')
def tool():
    """The functions of clear_magma.py by name."""
    return runpy.run_path(str(_TOOL))


@pytest.fixture
def measure(tool, tmp_path):
    """Function that stores cell entropies [J/kg/K] and face fluxes [W/m^2], 1 row per state, as
    a case at 1 Pa (liquidus 2000 J/kg/K, solidus 1000 J/kg/K), and returns its steps. ``P`` and
    the other arrays of the case can be given."""

    def run(S, J, **arrays):
        S, J = np.array(S, float), np.array(J, float)
        case = {'time': np.arange(len(S)), 'P': np.ones_like(S), 'T_top': S[:, -1]}
        case |= {'S': S, 'J': J} | arrays
        curves = {'curve_P': np.array([1.0, 2.0]), 'solidus': SOLIDUS, 'liquidus': LIQUIDUS}
        np.savez(tmp_path / 'case.npz', **curves, **{f'x.{k}': v for k, v in case.items()})
        return tool['steps'](tmp_path / 'case.npz', 'x')

    return run


@pytest.mark.parametrize(
    ('start', 'end', 'excess'),
    [
        # the largest start entropy above the mush (2050), not the one of the mush below (2300)
        ([2300.0, 2050.0, 2020.0], [1500.0, 2045.0, 2040.0], -10.0),
        # the liquidus of the highest mush cell (1950 at 1.5 Pa), not of the lowest (1900)
        ([1800.0, 1850.0, 1940.0], [1500.0, 1800.0, 2010.0], 60.0),
        ([2300.0, 2050.0, 2020.0], [2300.0, 2045.0, 2040.0], np.nan),  # no mush
        ([1500.0, 1500.0, 1500.0], [1500.0, 1500.0, 1500.0], np.nan),  # no clear top
    ],
    ids=['start entropy', 'liquidus', 'all clear', 'all mush'],
)
def test_the_bound_of_a_step_is_the_value_worked_out_by_hand(measure, start, end, excess):
    """The excess of a clear top cell over a mush is its entropy minus the larger of the liquidus
    entropy of the highest mush cell and the largest start entropy above this cell. It has no
    value without a clear top or without a mush."""
    pressure = np.array([[2.0, 1.5, 1.0]] * 2)
    found = measure([start, end], [[np.nan] * 2, [0.0] * 2], P=pressure)
    assert found.excess.to_numpy() == pytest.approx([excess], abs=1e-9, nan_ok=True)
    assert found.rise.to_numpy() == pytest.approx([end[-1] - start[-1]], abs=1e-9)


@pytest.mark.parametrize(
    ('below', 'above', 'flux', 'missing'),
    [
        (900.0, 1500.0, 7.0, 7.0),  # melt out of a solid cell
        (1500.0, 2100.0, 7.0, 7.0),  # crystals out of a clear cell
        (1500.0, 900.0, -7.0, 7.0),  # dense melt out of a solid cell
        (2100.0, 1500.0, -7.0, 7.0),  # light crystals out of a clear cell
        (2100.0, 1500.0, 7.0, 0.0),
        (900.0, 1500.0, -7.0, 0.0),
        (1500.0, 1600.0, 7.0, 0.0),
        (900.0, 2100.0, 0.0, 0.0),
    ],
)
def test_a_missing_phase_is_the_one_that_the_flux_takes_out(
    measure, below, above, flux, missing
):
    """A positive flux takes melt out of the lower and crystals out of the upper cell, a negative
    one the reverse. ``missing`` is its size where that cell does not hold the phase, else 0."""
    found = measure([[below, above]] * 2, [[np.nan], [flux]])
    assert found.missing.to_numpy() == pytest.approx([missing], abs=0.0)
    assert found.largest.to_numpy() == pytest.approx([abs(flux)], abs=0.0)


@pytest.mark.parametrize(
    ('arrays', 'message'),
    [
        ({'S': np.array([[1500.0, 2100.0], [1500.0, np.nan]])}, 'not finite'),
        ({'P': np.array([[1.0, 1.0], [np.inf, 1.0]])}, 'not finite'),
        ({'T_top': np.array([2000.0, np.nan])}, 'not finite'),
        ({'J': np.array([[np.nan], [np.nan]])}, 'not finite'),
        ({'time': np.array([1.0, 1.0])}, 'do not rise'),
        ({'time': np.array([2.0, 1.0])}, 'do not rise'),
    ],
)
def test_a_run_with_a_broken_array_is_refused(measure, arrays, message):
    """A NaN or an infinity, which would hide a flux of a missing phase, and times that do not
    rise stop the measurement and name the case."""
    good = {'S': [[1500.0, 2100.0]] * 2, 'J': [[np.nan], [0.0]]}
    assert len(measure(**good)) == 1
    with pytest.raises(ValueError, match=f'x.*{message}'):
        measure(**good | arrays)


def test_a_liquidus_at_the_solidus_is_refused(tool):
    """A cell without a melting interval has no melt fraction."""
    curves = {'curve_P': np.array([1.0, 2.0]), 'solidus': SOLIDUS, 'liquidus': SOLIDUS}
    with pytest.raises(ValueError, match='liquidus must lie above the solidus'):
        tool['melt_fraction'](np.array([1.0]), np.array([1500.0]), curves)
    melt, _ = tool['melt_fraction'](
        np.array([1.0]), np.array([1500.0]), curves | {'liquidus': LIQUIDUS}
    )
    assert melt == pytest.approx([0.5], abs=1e-12)


@pytest.mark.parametrize(
    ('solver', 'stored'),
    [(0.5, 0.5001), (1.0, 1.0 - 1e-9), (0.0, 1e-9), (0.5, np.nan)],
    ids=['other tables', 'clear to mush', 'solid to mush', 'nan'],
)
def test_stored_arrays_that_change_a_melt_fraction_are_refused(tool, solver, stored):
    """The stored single-precision arrays must give the melt fraction of the solver to 1e-5, and
    the same side of both phase boundaries. A cell beyond a boundary, where the solver gives 0 or
    1, passes."""
    solver = np.array([solver])
    beyond = solver + 0.3 * np.sign(solver - 0.5)
    assert tool['check_phases']('x', solver, solver) is None
    assert tool['check_phases']('x', solver, beyond) is None
    with pytest.raises(ValueError, match='of x do not give the melt fractions'):
        tool['check_phases']('x', solver, np.array([stored]))


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('planet', ['oxidised', 'cold'])
def test_separation_never_heats_the_clear_magma_of_a_coupled_run(tool, planet, validation_plot):
    """In a coupled run the entropy of the clear magma above a mush ends each step at most
    0.1 J/kg/K above its bound, and no face takes a phase out of a cell that lacks it. The
    same run with the flux at the melt fraction of the face takes over 1 kW/m^2 out of such
    cells. After the first step, which adjusts the start state, the entropy of the magma falls in
    each step with the flux of the 2 cells; with the other flux the oxidised magma gains over
    20 J/kg/K in 1 step."""
    cells, face = (tool['steps'](RUNS, f'{planet}_{flux}') for flux in ('cells', 'face'))
    rows, end, clear, largest, T_top = RECORD[planet]
    assert (len(cells), len(face)) == rows
    assert (cells.time.iloc[-1], face.time.iloc[-1]) == pytest.approx((end, end), rel=1e-9)
    with np.load(RUNS) as data:  # both runs of a planet start from the same state
        assert np.array_equal(data[f'{planet}_cells.S'][0], data[f'{planet}_face.S'][0])
    assert cells.excess.notna().sum() == clear
    assert cells.largest.max() == pytest.approx(largest, rel=1e-3)
    assert (cells.T_top.iloc[-1], face.T_top.iloc[-1]) == pytest.approx(T_top, abs=0.01)
    assert cells.excess.max() <= 0.1
    assert not cells.missing.any()
    assert face.missing.max() > 1000.0
    assert cells.rise[1:].max() < 0.0
    if planet == 'oxidised':
        assert face.rise[1:].max() > 20.0

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, figsize=(7.6, 7.6), sharex=True)
        labels = (
            ('T_top', 1.0, 'temperature [K]'),
            ('excess', 1.0, 'excess [J kg$^{-1}$ K$^{-1}$]'),
            ('missing', 1e-3, 'missing phase\n[kW m$^{-2}$]'),
        )
        for ax, (column, scale, label) in zip(axes, labels, strict=True):
            ax.plot(cells.time / 1e3, scale * cells[column], label='both cells')
            ax.plot(face.time / 1e3, scale * face[column], '--', label='face state')
            ax.set_ylabel(label)
        axes[1].axhline(0.0, lw=1, alpha=0.6, color=plt.rcParams['text.color'])
        axes[2].set_xlabel('time [kyr]')
        axes[0].legend(loc='center left', bbox_to_anchor=(1.01, 0.5))
        fig.align_ylabels()
        fig.tight_layout()
        return fig

    validation_plot(figure, f'interior_energetics_separation_flux_{planet}')
