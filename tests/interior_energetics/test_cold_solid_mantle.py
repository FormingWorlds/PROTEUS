"""Aragog on the solid P-S tables that Zalmoxis builds from the PALEOS states down to 100 K.

A solid mantle column with a set surface flux and no core heat cools from 400 K. Aragog runs
alone: no convection, melt, radionuclides or tides.

Invariants checked:
- the heat that leaves the column is the integral of rho Cp dT over the PALEOS solid table;
- at each level the temperature follows the entropy of the PALEOS solid table.

The test builds the full tables, so it runs in the slow nightly tier; it fails when a pinned
table is missing and skips when no PALEOS dataset is installed.
See ``docs/How-to/testing.md`` and ``docs/Validation/interior_energetics/cold_mantle.md``.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import Julian_year

from tests.interior_energetics.test_aragog_core_balance_smoke import _parameters
from tests.interior_energetics.test_rheology_paleos_tables import _installed_tables

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

T_START = 400.0  # [K]
FLUX = 40.0  # surface heat flux [W/m2]
END = 7.0e5  # [yr]
TIMES = np.linspace(0.0, END, 36)  # [yr]
LEVELS = (2e9, 5e10, 1.4e11)  # plotted pressures [Pa]


def _column(solid, liquid, folder):
    """Solver of the cooling column on tables built from the P-T files ``solid`` and ``liquid``.

    The tolerance of 1e-9 keeps the effect of round-off on the temperatures below 1e-5 K, a
    small part of the tolerance of the stored plot.
    """
    from aragog.eos.entropy import EntropyEOS
    from aragog.solver.entropy_solver import EntropySolver
    from zalmoxis import eos_export
    from zalmoxis.melting_curves import derive_solidus_from_liquidus, paleos_liquidus

    solidus = derive_solidus_from_liquidus(paleos_liquidus, 0.8)
    kw = dict(P_range=(1e5, 3.5e11), n_P=1350, output_dir=str(folder))
    kw |= dict(solid_eos_file=str(solid), liquid_eos_file=str(liquid))
    eos_export.generate_spider_eos_tables(str(solid), solidus, paleos_liquidus, n_S=280, **kw)
    eos_export.generate_spider_phase_boundaries(solidus, paleos_liquidus, str(solid), **kw)

    p = _parameters()
    bc, energy = p.boundary_conditions, p.energy
    bc.outer_boundary_condition, bc.outer_boundary_value = 4, FLUX
    bc.inner_boundary_condition, bc.core_bc = 2, 'quasi_steady'
    energy.convection, energy.kappah_floor = False, 0.0
    p.phase_solid.thermal_conductivity = 1.0e7  # [W/m/K]: at most 13 K within a phase
    p.mesh.number_of_nodes, p.solver.end_time = 40, END
    p.solver.atol = p.solver.rtol = 1e-9
    solver = EntropySolver(p, entropy_eos=EntropyEOS(folder))
    solver.initialize()
    return solver


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_a_cold_solid_column_loses_the_heat_of_the_paleos_table(tmp_path, validation_plot):
    """A solid mantle that loses 40 W/m2 cools from 400 K to 160-250 K in 7e5 yr.

    The heat that leaves equals the integral of rho Cp dT over the PALEOS solid rows within
    0.2 % every 0.02 Myr, and at these times the temperature of each level is that of the
    PALEOS rows at its entropy, within 0.1 K below 11.8 GPa, 1.7 K to 113 GPa and 7.5 K above.
    On tables without the states below 297 K no level cools below 297 K, and the run leaves
    the tables before its end.

    Reference: the PALEOS MgSiO3 solid table (Attia et al. 2026,
    https://doi.org/10.1051/0004-6361/202660790).
    """
    from scipy.interpolate import CubicSpline
    from zalmoxis import eos_export

    paths = _installed_tables()
    if paths is None:
        pytest.skip('no default PALEOS MgSiO3 tables and FWL_DATA is unset')
    cut = tmp_path / 'solid_from_297K.dat'
    with open(paths['solid']) as src, open(cut, 'w') as dst:
        dst.writelines(ln for ln in src if ln[0] == '#' or float(ln.split()[1]) > 297.0)
    raw = eos_export.load_paleos_all_properties(paths['solid'])

    def rows(key, P, T):
        """PALEOS solid property at pressure ``P`` [Pa] and temperatures ``T`` [K]."""
        table = eos_export._build_interpolator(
            raw['unique_log_p'], raw['unique_log_t'], raw[key]
        )
        return table(np.column_stack([np.full(T.size, np.log10(P)), np.log10(T)]))

    T_axis = np.linspace(100.0, 500.0, 4001)
    at_start = np.abs(T_axis - T_START).argmin()
    runs = {}
    for name, solid in (('cold', paths['solid']), ('warm', cut)):
        folder = tmp_path / name
        folder.mkdir()
        solver = _column(solid, paths['liquid'], folder)
        P = np.ravel(solver._P_stag_flat)
        S_rows = np.array([rows('s', p, T_axis) for p in P])
        solver.set_initial_entropy(S_rows[:, at_start])
        solver.solve()
        t, new = np.unique(solver._solution.t, return_index=True)
        times = TIMES[TIMES <= t[-1]]
        S = CubicSpline(t, solver._solution.y[: P.size, new], axis=1)(times)
        T = np.array([np.ravel(solver.entropy_eos.temperature(P, s)) for s in S.T]).T
        runs[name] = (times, S, T)
    t, S, T = runs['cold']
    assert t[-1] == END
    T_rows = np.array([np.interp(s, s_rows, T_axis) for s, s_rows in zip(S, S_rows)])
    tol = np.select([P < 11.8e9, P < 113e9], [0.1, 1.7], 7.5)
    assert (np.abs(T - T_rows).max(axis=1) < tol).all()
    assert 160.0 < T[:, -1].min() and T[:, -1].max() < 260.0

    # Heat content per level above 100 K [J/m3], on T_axis
    rho_cp = np.array([rows('rho', p, T_axis) * rows('cp', p, T_axis) for p in P])
    dT = T_axis[1] - T_axis[0]
    content = np.cumsum((rho_cp[:, 1:] + rho_cp[:, :-1]) / 2, axis=1) * dT
    content = np.column_stack([np.zeros(P.size), content])
    volume = np.ravel(solver._volume_flat)
    area = 4.0 * np.pi * 6.371e6**2
    kept = np.array([np.interp(T_i, T_axis, c) for T_i, c in zip(T_rows, content)])
    lost = volume @ (content[:, [at_start]] - kept)
    out = FLUX * area * t * Julian_year
    np.testing.assert_allclose(lost[1:], out[1:], rtol=2e-3)

    t_warm, _, T_warm = runs['warm']
    shown = t_warm <= 5.6e5  # round-off moves the time at which this run leaves its tables
    assert shown.sum() == 29 and t_warm[-1] < END and T_warm.min() > 297.0

    def figure():
        import matplotlib.pyplot as plt

        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6, 7), sharex=True)
        ink = plt.rcParams['text.color']
        for color, p in zip(('C0', 'C1', 'C2'), LEVELS):
            i = np.abs(P - p).argmin()
            ax.plot(t / 1e6, T[i], color=color, label=f'{P[i] / 1e9:.0f} GPa')
            ax.plot(t_warm[shown] / 1e6, T_warm[i, shown], '--', color=color)
            ax.plot(t[::7] / 1e6, T_rows[i, ::7], 'o', color=color, ms=5)
        ax.plot([], [], 'o', color=ink, ms=5, label='PALEOS rows')
        ax.plot([], [], '--', color=ink, label='tables from 297 K')
        ax.set_ylabel('Temperature [K]')
        ax2.plot(t / 1e6, out / 1e29, color=ink)
        ax2.plot(t[::7] / 1e6, lost[::7] / 1e29, 'o', color=ink, ms=5)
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
