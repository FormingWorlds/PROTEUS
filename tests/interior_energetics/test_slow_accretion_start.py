"""The accretion start on the real PALEOS tables: 2 solved planets, White & Li (2025), table end.

The ``start`` fixture solves the structure of a dry planet of 1 and of 5 Earth masses with the real
Zalmoxis code, which takes about 10 min for each. The ``large_tables`` fixture makes the P-S tables
of the largest planet that starts, which cover the core-mantle boundary of all smaller planets.
``solved_starts.csv`` holds solved starts of this code: its numbers show a change of the code, and
they are no independent reference.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

pytest.importorskip('zalmoxis')

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

DATA = pathlib.Path(__file__).parents[1] / 'validation' / 'data' / 'accretion_start'
ALL_OPTIONS = pathlib.Path(__file__).parents[2] / 'input' / 'all_options.toml'
MANTLE = 'PALEOS:MgSiO3'
T_EQM = 278.3  # star light at 1 au [K]

# Planet mass [Earth masses]: temperature of the surface and of the core-mantle boundary [K], mean
# melt fraction of the mantle, and relative tolerance of the isentrope at all nodes and the deepest
STARTS = {
    1.0: (1897.2, 4835.0, 0.187, 0.04, 0.015),
    5.0: (4506.6, 12210.5, 1.0, 0.002, 0.002),
}


def _config(mass):
    """A planet of ``mass`` Earth masses with the core and the heat shares of White & Li (2025)."""
    from proteus.config import read_config_object

    config = read_config_object(str(ALL_OPTIONS))
    config.planet.temperature_mode = 'accretion'
    config.planet.f_accretion, config.planet.f_differentiation = 0.04, 0.5
    config.planet.mass_tot = mass
    config.interior_struct.core_frac, config.interior_struct.core_frac_mode = 0.32, 'mass'
    config.interior_struct.zalmoxis.mantle_eos = MANTLE
    config.interior_energetics.aragog.core_module.adiabat_mode = 'power_law'
    return config


def _solved():
    """Columns of ``solved_starts.csv``: mass [Earth masses], surface and core-mantle boundary
    temperature [K], pressure of the core-mantle boundary [Pa]."""
    return np.loadtxt(DATA / 'solved_starts.csv', delimiter=',', skiprows=4, unpack=True)


def _row():
    from proteus.utils.coupler import ZeroHelpfileRow

    row = ZeroHelpfileRow()
    row['T_eqm'] = T_EQM
    return row


def _legend_below(fig, ncol):
    """Put 1 legend below the axes; each text lies in the figure and holds no vertex of a line."""
    legend = fig.legend(loc='lower center', ncol=ncol, fontsize='small')
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    height = legend.get_window_extent(renderer).height / fig.bbox.height
    fig.tight_layout(rect=(0, height + 0.03, 1, 1))
    fig.canvas.draw()
    boxes = [legend.get_window_extent(renderer)]
    boxes += [
        a.label.get_window_extent(renderer) for ax in fig.axes for a in (ax.xaxis, ax.yaxis)
    ]
    assert all(b.x0 >= 0 and b.y0 >= 0 and b.y1 <= fig.bbox.height for b in boxes)
    for line in (line for ax in fig.axes for line in ax.get_lines() if len(line.get_xdata())):
        x, y = line.get_transform().transform(np.asarray(line.get_xydata(), float)).T
        for b in boxes:
            assert not np.any((x > b.x0) & (x < b.x1) & (y > b.y0) & (y < b.y1))
    return fig


@pytest.fixture(scope='module')
def paleos():
    """The PALEOS tables of rock and iron on disk."""
    from proteus.utils.data import download_zalmoxis_eos

    download_zalmoxis_eos(MANTLE, core_eos='PALEOS:iron')


@pytest.fixture(scope='module')
def large_tables(paleos, tmp_path_factory):
    """P-S tables of a planet of 5.7 Earth masses."""
    from proteus.interior_energetics.common import _load_entropy_eos
    from proteus.interior_energetics.wrapper import _store_ps_tables

    dirs, out = {}, tmp_path_factory.mktemp('large_tables')
    (out / 'data').mkdir()
    _store_ps_tables(_config(5.7), str(out), dirs)
    return _load_entropy_eos(dirs['spider_eos_dir'])


@pytest.fixture(scope='module', params=STARTS, ids='{:.0f}_earth_masses'.format)
def start(request, paleos, tmp_path_factory):
    """Mass [Earth masses], row and P-S tables of a solved start, and the radius [m], pressure
    [Pa], density [kg/m^3] and temperature [K] of its mantle nodes."""
    from proteus.interior_energetics.accretion_start import (
        set_start_temperature,
        solve_accretion_start,
    )
    from proteus.interior_energetics.common import _load_entropy_eos
    from proteus.interior_energetics.wrapper import _store_ps_tables
    from proteus.interior_struct.zalmoxis import zalmoxis_solver

    out = tmp_path_factory.mktemp('accretion_start')
    (out / 'data').mkdir()
    config, dirs, row = _config(request.param), {}, _row()
    _store_ps_tables(config, str(out), dirs)
    eos = _load_entropy_eos(dirs['spider_eos_dir'])
    set_start_temperature(config, row, eos)
    zalmoxis_solver(config, str(out), row)
    solve_accretion_start(config, dirs['spider_eos_dir'], str(out), row)
    profile = np.loadtxt(
        out / 'data' / 'zalmoxis_output.dat', usecols=(0, 1, 2, 4), unpack=True
    )
    return request.param, row, eos, profile


def _pt_isentrope(config, P, entropy):
    """Temperature [K] at ``P`` [Pa] on the isentrope of the P-T tables of solid and liquid rock.

    These are the original PALEOS tables of pressure and temperature. In the melting interval the
    entropy and the temperature are both linear in the melt fraction.
    """
    from scipy.interpolate import RegularGridInterpolator
    from zalmoxis.eos_export import load_paleos_all_properties

    from proteus.interior_struct import zalmoxis as Z

    pair = Z.resolve_2phase_mgsio3_paths(
        MANTLE, Z.load_zalmoxis_material_dictionaries(), required=True
    )
    solidus, liquidus = Z.load_zalmoxis_solidus_liquidus_functions(MANTLE, config)
    lookup = []
    for path in pair:
        table = load_paleos_all_properties(path)
        axes = table['unique_log_p'], table['unique_log_t']
        lookup.append(RegularGridInterpolator(axes, np.array(table['s'], float)))

    def temperature(p):
        T_melt = np.array([float(solidus(p)), float(liquidus(p))])
        S_melt = [s((np.log10(p), np.log10(t))).item() for s, t in zip(lookup, T_melt)]
        if S_melt[0] < entropy < S_melt[1]:
            return np.interp(entropy, S_melt, T_melt)
        molten = entropy >= S_melt[1]
        T = (
            np.linspace(T_melt[1], 10.0 ** axes[1][-1], 6000)
            if molten
            else np.linspace(300.0, T_melt[0], 2000)
        )
        S = lookup[int(molten)]((np.log10(p), np.log10(T)))
        known = np.isfinite(S)
        return np.interp(entropy, S[known], T[known])

    P = np.maximum(P, 1.0e5)
    return np.array([temperature(p) for p in P]), solidus(P), liquidus(P)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_solved_start_lies_on_one_isentrope(start, validation_plot):
    """The solved mantle against the isentrope of the original P-T tables, a second format.

    Each node lies within 4 % at 1 Earth mass, where the minerals change in the solid, and within
    0.2 % in the fully molten mantle of 5 Earth masses. The surface, the core-mantle boundary and
    the mean melt fraction keep their values, and the heat between star light and the surface
    equals the heat that the planet keeps.
    """
    from proteus.interior_energetics.accretion_start import (
        P_HEAT,
        _kept_heat,
        heat_curve,
        start_entropy,
    )

    mass, row, eos, (r, P, rho, T) = start
    config, (T_surf, T_cmb, mean_melt, rtol_nodes, rtol_cmb) = _config(mass), STARTS[mass]
    entropy = start_entropy(row, eos)
    T_ref, solidus, liquidus = _pt_isentrope(config, P, entropy)
    np.testing.assert_allclose(T, T_ref, rtol=rtol_nodes)
    assert T[0] == pytest.approx(T_ref[0], rel=rtol_cmb)
    # Without the heat of melting the surface starts 268 K hotter at 1 Earth mass, 280 K at 5
    S_hot = float(eos.entropy_at_temperature(P_HEAT, T_surf + 268.0))
    assert _pt_isentrope(config, P[:1], S_hot)[0][0] / T[0] > 1.04

    assert row['T_surface_initial'] == pytest.approx(T_surf, rel=0.002)
    assert row['T_surface_initial'] + row['DeltaT_adiabat'] == pytest.approx(T_cmb, rel=0.002)
    masses, _, _, P_solved = _solved()
    assert row['P_cmb'] == pytest.approx(P_solved[masses == mass].item(), rel=0.002)
    shell = np.diff(r**3) * (rho[1:] + rho[:-1])
    melt = eos.melt_fraction(np.maximum(P, P_HEAT), np.full_like(P, entropy))
    assert np.sum(shell * (melt[1:] + melt[:-1]) / 2.0) / shell.sum() == pytest.approx(
        mean_melt, abs=0.01
    )

    core_fraction = row['M_core'] / row['M_int']
    taken = np.diff(
        np.interp([T_EQM, row['T_surface_initial']], *heat_curve(config, core_fraction))
    )[0]
    assert taken == pytest.approx(
        sum(_kept_heat(config, row['M_int'], core_fraction)), rel=1e-4
    )

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.5, 5.4))
        x = P / 1e9
        ax.plot(x, liquidus, '--', color='C1', label='liquidus')
        ax.plot(x, solidus, ':', color='C2', label='solidus')
        ax.plot(x, T_ref, '-', color='C0', label='isentrope, P-T tables')
        ax.plot(x[::8], T[::8], 'o', ms=5, mfc='none', color='C3', label='start, nodes')
        ax.set(xlabel='Pressure [GPa]', ylabel='Temperature [K]')
        return _legend_below(fig, 2)

    validation_plot(figure, f'accretion_start_isentrope_{mass:.0f}')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_core_mantle_boundary_against_white_and_li_2025(large_tables, validation_plot):
    """Core-mantle boundary temperatures of 1.04, 2.23 and 4.30 Earth masses.

    Reference: White & Li (2025), https://doi.org/10.1029/2024JE008550, Fig. 2, with 4 % and 50 %
    of the heat, at equal mass. The starts are 4, 16 and 17 % colder, as PROTEUS counts the heat of
    melting; each difference is pinned within 2 percentage points. The pressures of the
    core-mantle boundary come from solved starts of this code (``solved_starts.csv``).
    """
    from proteus.interior_energetics.accretion_start import (
        set_start_temperature,
        start_entropy,
    )

    eos = large_tables
    paper = np.loadtxt(DATA / 'white2025_fig2_temperatures.csv', delimiter=',', skiprows=6)
    masses, T_paper = paper[:3, 1], paper[:3, 4]
    solved_masses, _, T_solved, P_solved = _solved()

    def cmb(mass):
        row = _row()
        set_start_temperature(_config(mass), row, eos)
        P_cmb = np.exp(np.interp(np.log(mass), np.log(solved_masses), np.log(P_solved)))
        return eos.temperature_scalar(P_cmb, start_entropy(row, eos))

    T = np.array([cmb(mass) for mass in masses])
    np.testing.assert_allclose(T / T_paper - 1.0, [-0.04, -0.16, -0.17], atol=0.02)
    line = np.array([cmb(mass) for mass in solved_masses])
    np.testing.assert_allclose(line, T_solved, rtol=0.002)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.5, 5.4))
        ax.plot(
            masses, T_paper / 1e3, 's', ms=6, mfc='none', color='C1', label='White & Li (2025)'
        )
        ax.plot(masses, T / 1e3, 'o', ms=6, color='C0', label='PROTEUS, same mass')
        ax.plot(solved_masses, line / 1e3, '-', color='C0', label='PROTEUS, all starts')
        ax.set(xlabel='Planet mass [Earth masses]', ylabel='CMB temperature [1000 K]')
        return _legend_below(fig, 2)

    validation_plot(figure, 'accretion_start_white2025')


def test_a_planet_past_the_end_of_the_tables_stops_the_run(large_tables):
    """The tables end near 4870 K at 1 bar: 5.70 Earth masses start, and 5.74 stop with an error
    that names the mass, the temperature and the end of the tables."""
    from proteus.interior_energetics.accretion_start import set_start_temperature
    from proteus.interior_energetics.common import InitialConditionError

    row = _row()
    set_start_temperature(_config(5.70), row, large_tables)
    assert 4850.0 < row['T_surface_initial'] < 4870.0
    with pytest.raises(
        InitialConditionError, match=r'5\.740 Earth masses.*48[78]\d K.*48[67]\d K'
    ):
        set_start_temperature(_config(5.74), _row(), large_tables)
