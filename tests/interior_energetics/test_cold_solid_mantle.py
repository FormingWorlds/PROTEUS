"""Aragog on the solid P-S tables that Zalmoxis builds from the PALEOS states down to 100 K.

A solid mantle column with a set surface flux and no core heat cools from 400 K. Aragog runs
alone: no convection, melt, radionuclides or tides.

Invariants checked:
- the heat that leaves the column is the integral of Cp dT over the PALEOS solid table, times
  the mass of each cell;
- at each level the temperature follows the entropy of the PALEOS solid table.

The test builds the full tables, so it runs in the slow nightly tier. It fails when a PALEOS
MgSiO3 table is missing.
See ``docs/How-to/testing.md`` and ``docs/Validation/interior_energetics/cold_mantle.md``.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
from helpers import PROTEUS_ROOT
from scipy.constants import Julian_year

from proteus.config import read_config_object
from proteus.interior_struct import zalmoxis
from tests.interior_energetics.test_aragog_core_balance_smoke import _parameters
from tests.interior_energetics.test_rheology_paleos_tables import _installed_tables

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

T_START = 400.0  # [K]
FLUX = 40.0  # surface heat flux [W/m2]
END = 7.0e5  # [yr]
TIMES = np.linspace(0.0, END, 36)  # [yr]
LEVELS = (2e9, 5e10, 1.4e11)  # plotted pressures [Pa]


def _column(folder):
    """Solver of the cooling column on the tables that PROTEUS builds for its default mantle.

    The tolerance of 1e-9 keeps the effect of round-off on the temperatures below 1e-5 K, a
    small part of the tolerance of the stored plot.
    """
    from aragog.eos.entropy import EntropyEOS
    from aragog.solver.entropy_solver import EntropySolver

    config = read_config_object(PROTEUS_ROOT / 'input' / 'dummy.toml')
    tables = zalmoxis.generate_spider_tables(config, str(folder))

    p = _parameters()
    bc, energy = p.boundary_conditions, p.energy
    bc.outer_boundary_condition, bc.outer_boundary_value = 4, FLUX
    bc.inner_boundary_condition, bc.core_bc = 2, 'quasi_steady'
    energy.convection, energy.kappah_floor = False, 0.0
    p.phase_solid.thermal_conductivity = 1.0e7  # [W/m/K]: at most 13 K within a phase
    p.mesh.number_of_nodes, p.solver.end_time = 40, END
    p.solver.atol = p.solver.rtol = 1e-9
    p.solver.strict_accepted_range = True  # as PROTEUS sets it
    solver = EntropySolver(p, entropy_eos=EntropyEOS(tables['eos_dir']))
    solver.initialize()
    return solver


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_a_cold_solid_column_loses_the_heat_of_the_paleos_table(
    tmp_path, monkeypatch, validation_plot
):
    """A solid mantle that loses 40 W/m2 cools from 400 K to 223-276 K in 7e5 yr.

    The heat that leaves equals the integral of Cp dT over the PALEOS solid rows, times the mass
    of each cell, within 0.2 % every 0.02 Myr, for the temperatures of the rows and for those
    that Aragog returns. At these times the temperature of each level is that of the PALEOS rows
    at its entropy, within 0.1 K below 11.8 GPa, 1.7 K to 113 GPa and 3 K above.
    Tables without the states below 297 K begin at about 308 K between the 2 top levels. The run
    on them stops there, when the first run cools to that temperature.

    Reference: the PALEOS MgSiO3 solid table (Attia et al. 2026,
    https://doi.org/10.1051/0004-6361/202660790), with the entropy and the heat capacity of
    bridgmanite that Zalmoxis uses.
    """
    from aragog.solver.entropy_solver import AcceptedStateRangeError
    from scipy.interpolate import CubicSpline
    from zalmoxis import eos_export

    monkeypatch.delenv('PROTEUS_PS_CACHE_DIR', raising=False)
    paths = _installed_tables()
    cut = tmp_path / 'solid_from_297K.dat'
    with open(paths['solid']) as src, open(cut, 'w') as dst:
        dst.writelines(ln for ln in src if ln[0] == '#' or float(ln.split()[1]) > 297.0)
    raw = eos_export.load_paleos_all_properties(paths['solid'])

    def rows(key):
        """PALEOS solid property on rows of pressure ``P`` [Pa] and columns ``T_axis`` [K]."""
        table = eos_export._build_interpolator(
            raw['unique_log_p'], raw['unique_log_t'], raw[key]
        )
        return table((np.log10(P[:, None]), np.log10(T_axis)))

    T_axis = np.linspace(100.0, 500.0, 4001)
    at_start = np.abs(T_axis - T_START).argmin()
    solver = _column(tmp_path / 'cold')
    P, mass = np.ravel(solver._P_stag_flat), np.ravel(solver._mass_flat)
    S_rows = rows('s')
    solver.set_initial_entropy(S_rows[:, at_start])
    solver.solve()
    assert solver._solution.success and solver._solution.t[-1] == END
    t = TIMES
    steps, first = np.unique(solver._solution.t, return_index=True)
    S = CubicSpline(steps, solver._solution.y[: P.size, first], axis=1)(t)
    T = np.array([np.ravel(solver.entropy_eos.temperature(P, s)) for s in S.T]).T
    T_rows = np.array([np.interp(s, s_rows, T_axis) for s, s_rows in zip(S, S_rows)])
    tol = np.select([P < 11.8e9, P < 113e9], [0.1, 1.7], 3.0)
    assert (np.abs(T - T_rows).max(axis=1) < tol).all()
    assert 215.0 < T[:, -1].min() and T[:, -1].max() < 285.0

    # Heat content per level above 100 K [J/kg], on T_axis
    cp = rows('cp')
    dT = T_axis[1] - T_axis[0]
    content = np.cumsum((cp[:, 1:] + cp[:, :-1]) / 2, axis=1) * dT
    content = np.column_stack([np.zeros(P.size), content])
    area = 4.0 * np.pi * 6.371e6**2
    out = FLUX * area * t * Julian_year

    def lost(temperature):
        """Heat [J] that the column has lost since the first of its temperatures [K]."""
        kept = np.array([np.interp(T_i, T_axis, c) for T_i, c in zip(temperature, content)])
        return mass @ (kept[:, [0]] - kept)

    lost_rows = lost(T_rows)
    np.testing.assert_allclose(lost_rows[1:], out[1:], rtol=2e-3)
    np.testing.assert_allclose(lost(T)[1:], out[1:], rtol=2e-3)

    # Without the states below 297 K the top of the column leaves the tables, and the run stops
    pair = (str(cut), str(paths['liquid']))
    monkeypatch.setattr(zalmoxis, 'resolve_2phase_mgsio3_paths', lambda *a: pair)
    solver = _column(tmp_path / 'warm')
    solver.set_initial_entropy(S_rows[:, at_start])
    with pytest.raises(AcceptedStateRangeError, match='cold solid') as err:
        solver.solve()
    assert err.value.limit_kind == 'cold'
    P_stop, eos = err.value.pressure_pa, solver.entropy_eos
    assert P.min() <= P_stop <= np.sort(P)[1]
    T_low = eos.temperature(P_stop, eos.domain.solid.ends(P_stop)[0]).item()
    assert T_low == pytest.approx(308.0, abs=3.0)
    t_stop = float(re.search(r't=(\S+) yr', str(err.value))[1])
    order = np.argsort(P)
    T_first = np.array([np.interp(t_stop, t, T_i) for T_i in T[order]])
    assert np.interp(P_stop, P[order], T_first) == pytest.approx(T_low, abs=2.0)

    def figure():
        import matplotlib.pyplot as plt

        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6, 7), sharex=True)
        ink = plt.rcParams['text.color']
        for color, p in zip(('C0', 'C1', 'C2'), LEVELS):
            i = np.abs(P - p).argmin()
            ax.plot(t / 1e6, T[i], color=color, label=f'{P[i] / 1e9:.0f} GPa')
            ax.plot(t[::7] / 1e6, T_rows[i, ::7], 'o', color=color, ms=5)
        ax.plot([], [], 'o', color=ink, ms=5, label='PALEOS rows')
        stop = (round(t_stop / 1e6, 3), round(T_low))  # round-off moves the exact time
        ax.plot(*stop, 'x', color=ink, ms=9, mew=2, label='stop, tables from 297 K')
        ax.set_ylabel('Temperature [K]')
        ax2.plot(t / 1e6, out / 1e29, color=ink)
        ax2.plot(t[::7] / 1e6, lost_rows[::7] / 1e29, 'o', color=ink, ms=5)
        ax2.set_ylabel(r'Heat lost [$10^{29}$ J]')
        ax2.set_xlabel('Time [Myr]')
        legend = fig.legend(loc='lower center', ncol=3, fontsize='small')
        fig.canvas.draw()
        height = legend.get_window_extent().height / fig.bbox.height
        fig.tight_layout(rect=(0, height + 0.03, 1, 1))
        fig.canvas.draw()
        box = legend.get_window_extent()
        assert not any(box.overlaps(a.get_tightbbox()) for a in (ax, ax2))
        return fig

    validation_plot(figure, 'interior_energetics_cold_solid_column')
