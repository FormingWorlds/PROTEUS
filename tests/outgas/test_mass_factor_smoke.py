"""Gas mass per surface pressure with the real CALLIOPE solver.

Module under test: ``proteus.outgas.mass_factor`` with ``proteus.atmos_clim.gas_shell`` and the
real chemistry. Invariant: the gas mass of the chemistry solve is the mass of the hydrostatic
shell above the surface pressure of that solve, integrated here over radius.
See ``docs/Validation/atmos_clim/gas_shell.md``.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from proteus.atmos_clim.gas_shell import shell_mass_factor
from proteus.outgas.calliope import calc_surface_pressures
from proteus.outgas.mass_factor import update_mass_factor
from proteus.utils.constants import const_G, const_R, vol_gas_list

from ._from_o_budget_helpers import _earth_hf_row, _make_from_o_budget_config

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


def _solve(h_budget, spherical):
    """Row after 8 steps of chemistry and column, each with the factor of the step before."""
    config = _make_from_o_budget_config(fO2_shift_IW=-2.0)
    config.planet.fO2_source = 'user_constant'
    config.outgas.spherical_mass = spherical
    row = _earth_hf_row() | {'H_kg_total': h_budget, 'T_magma': T_GROUND}
    for _ in range(8):
        update_mass_factor(config, row, initial=False)
        np.random.seed(1)
        calc_surface_pressures({'output': '/tmp/test'}, config, row)
        p = np.geomspace(row['P_surf'] * 1e5, P_TOP, 300)
        p_over_rho = const_R * _temperature(p, p[0]) / row['atm_kg_per_mol']
        row['atm_mass_factor'], extended = shell_mass_factor(
            p, p_over_rho, row['R_int'], row['gravity'], R_HILL
        )
        assert not extended
    return row


def _gas_mass(row):
    """Gas mass [kg] of the chemistry solve."""
    return sum(row.get(f'{s}_kg_atm', 0.0) for s in vol_gas_list)


def _assert_legend_clear(fig):
    """No legend holds a point of a line and no 2 axis labels overlap, on the display."""
    fig.canvas.draw()
    top, low = (ax.yaxis.label.get_window_extent() for ax in fig.axes)
    assert not top.overlaps(low), 'axis labels overlap'
    boxes = [ax.get_legend().get_window_extent() for ax in fig.axes if ax.get_legend()]
    for ax in fig.axes:
        for line in ax.get_lines():
            xy = ax.transData.transform(np.column_stack(line.get_data()))
            for b in boxes:
                assert not any(b.contains(x, y) for x, y in xy), line.get_label()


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
