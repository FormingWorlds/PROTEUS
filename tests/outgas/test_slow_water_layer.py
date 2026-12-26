"""Tests of ``proteus.outgas.water_layer`` on the full PALEOS water table (240 MB).

Invariants checked: the excerpt of the unit tests holds the nodes of the table; both give the
same start of the ice; the isentrope of the ocean has the slope of the ``nabla_ad`` column,
the gradient that Zalmoxis integrates through a water layer.

The tests parse the full table, so they run in the slow nightly tier. They fetch the table
when it is not installed.
"""

from __future__ import annotations

import numpy as np
import pytest

from proteus.data import EOS_PALEOS_H2O, dataset_dir, fetch_dataset_file
from proteus.outgas import water_layer as wl

from ._water_layer_helpers import excerpt, water

pytestmark = [pytest.mark.slow, pytest.mark.timeout(600)]


@pytest.fixture(scope='module')
def path():
    """Path of the installed table, fetched first when it is missing."""
    file = dataset_dir(EOS_PALEOS_H2O) / wl.WATER_TABLE
    if not file.is_file():
        fetch_dataset_file(EOS_PALEOS_H2O, wl.WATER_TABLE)
    return file


@pytest.fixture(scope='module')
def nodes(path):
    """Every node of the table in the range of the excerpt, as grids over (P, T)."""
    from zalmoxis.eos.interpolation import read_table_columns

    names = ('P', 'T', 'rho', 's', 'nabla_ad', 'phase')
    kind = [(name, 'U16' if name == 'phase' else float) for name in names]
    data = read_table_columns(str(path), usecols=(0, 1, 2, 4, 8, 9), dtype=kind)
    P, T = excerpt()['P'], excerpt()['T']
    keep = (data['P'] >= P[0] * 0.999) & (data['P'] <= P[-1] * 1.001)
    keep &= (data['T'] >= T[0] - 0.1) & (data['T'] <= T[-1] + 0.1)
    data = np.sort(data[keep], order=('P', 'T'))
    assert data.size == P.size * T.size
    return {name: data[name].reshape(P.size, T.size) for name in names}


def test_excerpt_holds_the_nodes_of_the_table(nodes):
    """Axes, density, entropy and phase of all 69,660 nodes are those of the table, to the
    rounding of the excerpt (0.01 kg m-3, 0.1 J kg-1 K-1)."""
    data = excerpt()
    np.testing.assert_allclose(nodes['P'][:, 0], data['P'], rtol=1e-8)
    np.testing.assert_allclose(nodes['T'][0], data['T'], rtol=1e-8)
    np.testing.assert_allclose(nodes['rho'], data['rho'], atol=0.0051, rtol=1e-6)
    np.testing.assert_allclose(nodes['s'], data['s'], atol=0.051, rtol=1e-6)
    np.testing.assert_array_equal(nodes['phase'], data['phase'])
    assert nodes['P'].size == 69660


@pytest.mark.physics_invariant
def test_cold_water_under_thin_gas_is_ice_in_the_full_table(path):
    """Below 611 Pa the table has ice beside vapour, down to 253 K at 100 Pa. Water there
    freezes at 273 K all the same, and above it boils."""
    full = wl.read_water_table(str(path))
    for P_gas in (0.0, 100.0, 300.0, 600.0, 1.0e3, 1.0e5):
        cold, warm = (
            wl.split_water(full, 1.4e21, P_gas, T, 6.371e6, 9.81) for T in (272.0, 274.5)
        )
        assert (cold.state, cold.M_ice) == (wl.ICE_UNDER_GAS, pytest.approx(1.4e21))
        if P_gas < 670.0:  # the vapour pressure at 274.5 K is 674 Pa
            assert warm is None
        else:
            assert (warm.state, warm.M_ice) == (wl.OCEAN, 0.0)


@pytest.mark.physics_invariant
def test_full_table_and_excerpt_start_the_ice_at_the_same_pressure(path):
    """From 276 to 400 K the ice starts at the same pressure to 0.1 %, and the full table
    follows the ocean at 420 K, whose ice starts below the excerpt, to the ice at 18 GPa. The
    full table ends at 38 GPa: an ocean at 481 K stays liquid to there, and water that goes
    deeper, where its isentrope meets the melting line, is not evaluated."""
    full = wl.read_water_table(str(path))
    T = np.arange(276.0, 401.0, 4.0)
    a, b = (np.array([wl._column(table, 1.0e7, t)[2] for t in T]) for table in (full, water()))
    np.testing.assert_allclose(b, a, rtol=1e-3)
    assert np.all(np.diff(a) > 0.0)
    assert wl._column(full, 1.0e7, 420.0)[2] == pytest.approx(18.5e9, rel=0.02)
    assert 37.5e9 < full.P[-1] < full.line_P[-1] < 38.5e9
    deep, deeper = (
        wl.split_water(full, M, 1e7, 481.0, 6.371e6, 9.82) for M in (2.6e24, 2.7e24)
    )
    assert deep.state == wl.OCEAN and deep.P_base == pytest.approx(37.5e9, rel=0.01)
    assert deeper is None


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_isentrope_has_the_adiabatic_gradient_of_the_table(path, nodes, validation_plot):
    """From 30 MPa down to 3 % above the melting temperature, d ln T / d ln P of the isentrope is the
    ``nabla_ad`` column at each pressure node that has 2 pure liquid neighbours in temperature:
    to 5 % at each node, and to 0.5 % for the mean over these nodes, for 280 to 500 K. An
    isothermal ocean has the slope 0."""
    table = wl.read_water_table(str(path))
    wet = np.isin(nodes['phase'], ('liquid', 'supercritical'))
    pure = wet & ~wl._grow(~wet)
    lnP, lnT = np.log(nodes['P'][:, 0]), np.log(nodes['T'][0])
    curves, ratio = {}, {}
    for T_surf in (280.0, 300.0, 350.0, 400.0, 500.0):
        P, T, _ = table.isentrope(1.0e7, T_surf)
        slope = np.gradient(np.log(T), np.log(P))
        use = (P > 3.0e7) & (P < np.exp(lnP[-1])) & (T > 1.03 * table.melting_temperature(P))
        rows = []
        for p, t, d in zip(P[use], T[use], slope[use]):
            i = np.argmin(np.abs(lnP - np.log(p)))
            j = np.searchsorted(lnT, np.log(t)) - 1
            if j + 1 < lnT.size and pure[i, j : j + 2].all():
                gradient = np.interp(np.log(t), lnT[j : j + 2], nodes['nabla_ad'][i, j : j + 2])
                rows.append((p, d, gradient))
        curves[T_surf] = np.array(rows).T
        ratio[T_surf] = curves[T_surf][1].sum() / curves[T_surf][2].sum()
        assert curves[T_surf].shape[1] > 100
        np.testing.assert_allclose(curves[T_surf][1], curves[T_surf][2], rtol=0.05)
    np.testing.assert_allclose(list(ratio.values()), 1.0, atol=0.005)
    assert min(c[2].min() for c in curves.values()) > 0.0

    def figure():
        import matplotlib.pyplot as plt

        plt.rcParams['svg.fonttype'] = 'none'
        fig, ax = plt.subplots(figsize=(6, 4.2), layout='constrained')
        for k, (T_surf, (P, slope, gradient)) in enumerate(curves.items()):
            label = 'nabla_ad column' if k == 0 else None
            ax.semilogx(
                P[::8] / 1e9, gradient[::8], 'o', color=f'C{k}', mfc='none', label=label
            )
            ax.semilogx(P / 1e9, slope, color=f'C{k}', label=f'isentrope, {T_surf:.0f} K')
        ax.set_xlabel('Pressure [GPa]')
        ax.set_ylabel('d ln T / d ln P [1]')
        fig.legend(loc='outside upper center', ncols=3)
        return fig

    validation_plot(figure, 'outgas_water_layer_adiabat')
