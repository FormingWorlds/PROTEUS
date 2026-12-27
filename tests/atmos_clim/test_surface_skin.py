"""Tests for the conductive surface skin from saturated condensate layers.

Source under test: ``src/proteus/atmos_clim/surface_skin.py``. Invariants checked:

- a stack of layers conducts the series flux ``dT / sum(d_i / k_i)``: the closed form, a
  finite-volume steady conduction solve, and a conductivity bounded by the layer values;
- a layer is its condensed mass spread over ``4 pi R_int**2`` at its density;
- only a saturated or held condensate forms a layer, and a stack with a thermal
  resistance below ``SKIN_RESISTANCE_MIN`` leaves the surface fixed;
- the skin step is the only writer of the skin columns, in every mode, and a skin that
  becomes negligible is cleared rather than left over from the previous iteration;
- with ``surface_d = 'convection'`` the layer carries the heat loss of a melt that convects
  with Nu = C Ra^(1/3), for the closed form and 7 published cooling curves;
- the layer reads the melt viscosity of Aragog and the heat loss of the last row, and a
  skin that does not carry the flux of the atmosphere solve stops the run.
"""

from __future__ import annotations

import logging
import math
from functools import partial
from itertools import combinations, product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from helpers import PROTEUS_ROOT
from scipy.constants import Stefan_Boltzmann
from scipy.optimize import brentq

from proteus.atmos_clim.dummy import RunDummyAtm, net_flux
from proteus.atmos_clim.surface_skin import (
    agni_sol_type,
    assert_skin_carries_flux,
    condensate_layer_thickness,
    convective_layer_thickness,
    effective_surf_state,
    saturated_condensate_mass,
    update_surface_skin,
)
from proteus.config._atmos_clim import AtmosClim
from proteus.utils.constants import (
    SKIN_RESISTANCE_MIN,
    condensate_conductivity,
    condensate_density,
    const_sigma,
)
from proteus.utils.helper import ReadStatus

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

R_MERCURY = 2.4397e6  # m


@pytest.fixture
def dirs(tmp_path):
    """Directories of a run whose status file is in ``tmp_path``."""
    return {'output': tmp_path}


def _saturation_config():
    """Config namespace with the skin derived from saturation."""
    return SimpleNamespace(
        atmos_clim=SimpleNamespace(
            surface_d='saturation', surface_k='saturation', surf_state='skin', surf_state_int=2
        )
    )


def _numeric_config(surf_state='skin', d=0.01, k=2.0):
    """Config namespace with a fixed numeric skin [m, W m-1 K-1]."""
    codes = {'fixed': 1, 'skin': 2}
    return SimpleNamespace(
        atmos_clim=SimpleNamespace(
            surface_d=d, surface_k=k, surf_state=surf_state, surf_state_int=codes[surf_state]
        )
    )


def _hf_row(R_int=R_MERCURY, **condensates):
    """Helpfile row with no condensate except those given as c=(mass kg, activity)."""
    row = {'R_int': R_int, 'boundary_layer_thickness': 0.0, 'boundary_layer_conductivity': 0.0}
    row.update(T_magma=2500.0, P_surf=100.0)  # [K], [bar]
    for c in condensate_density:
        mass, activity = condensates.get(c, (0.0, 0.0))
        row[f'{c}_cd_kg'] = mass
        row[f'{c}_cd_activity'] = activity
    return row


def _mass_for_thickness(c, d, R_int=R_MERCURY):
    """Mass [kg] of condensate c spread into a layer of thickness d [m]."""
    return d * condensate_density[c] * 4.0 * np.pi * R_int**2


def _skin_of(**layers):
    """Run the skin step on layers given as c=thickness [m]; return the state and row."""
    row = _hf_row(**{c: (_mass_for_thickness(c, d), 1.0) for c, d in layers.items()})
    state = update_surface_skin(_saturation_config(), row)
    return state, row['boundary_layer_thickness'], row['boundary_layer_conductivity']


@pytest.mark.physics_invariant
def test_combined_conductivity_is_series_mean_of_graphite_over_sulfur():
    """1 m of graphite (100 W/m/K) under 0.1 m of sulfur (0.269 W/m/K) acts as one
    1.1 m skin of k = 1.1 / (1/100 + 0.1/0.269) = 2.8815 W/m/K, the series value."""
    state, d, k = _skin_of(C=1.0, S=0.1)
    assert state == 'skin'
    assert d == pytest.approx(1.1, rel=1e-12)
    assert k == pytest.approx(2.8814879735125136, rel=1e-12)
    # The skin flux k dT / d equals the series flux dT / R for any dT
    resistance = 1.0 / 100.0 + 0.1 / 0.269  # m2 K W-1
    assert k * 700.0 / d == pytest.approx(700.0 / resistance, rel=1e-12)
    # Plausible wrong means: thickness-weighted arithmetic (parallel layers) 90.93,
    # unweighted harmonic 0.537, thickness-weighted geometric 58.4
    for wrong in (90.93354545454544, 0.5365566625776661, 58.39035509323326):
        assert abs(k - wrong) > 0.3 * k
    assert 0.269 < k < 10.0


@pytest.mark.physics_invariant
def test_stack_conductivity_is_bounded_by_its_layers():
    """3 layers give a conductivity between the smallest and largest layer value, and
    one layer gives back its own conductivity."""
    _, d, k = _skin_of(C=2.0, S=0.05, H2O4S=0.2)
    assert d == pytest.approx(2.25, rel=1e-12)
    assert condensate_conductivity['S'] <= k <= condensate_conductivity['C']
    assert k == pytest.approx(2.578677535717329, rel=1e-12)
    _, d_one, k_one = _skin_of(S=0.3)
    assert d_one == pytest.approx(0.3, rel=1e-12)
    assert k_one == pytest.approx(condensate_conductivity['S'], rel=1e-12)


@pytest.mark.physics_invariant
def test_layer_thickness_spreads_mass_over_the_whole_surface():
    """1e18 kg of graphite (2260 kg/m3) over Mercury (R = 2.4397e6 m) is a
    5.916 m layer: mass / (rho 4 pi R**2), not the pi R**2 disc (23.66 m)."""
    layers = condensate_layer_thickness(_hf_row(C=(1.0e18, 1.0)))
    assert set(layers) == {'C'}
    assert layers['C'] == pytest.approx(5.915736815008217, rel=1e-12)
    assert abs(layers['C'] - 23.66294726003287) > 10.0  # area of a disc
    # The thickness falls with the square of the radius
    doubled = condensate_layer_thickness(_hf_row(R_int=2 * R_MERCURY, C=(1.0e18, 1.0)))
    assert doubled['C'] == pytest.approx(layers['C'] / 4.0, rel=1e-12)
    assert condensate_layer_thickness(_hf_row()) == {}


def test_a_non_finite_condensate_state_is_reported_and_counted_as_no_layer(caplog):
    """A NaN mass or activity logs a warning and forms no layer, while a valid
    neighbour in the same row still does."""
    row = _hf_row(C=(float('nan'), 1.0), S=(1.0e3, float('inf')), H2O=(1.0e10, 0.0))
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.atmos_clim.surface_skin'):
        masses = saturated_condensate_mass(row)
    assert masses == {'H2O': pytest.approx(1.0e10)}
    assert 'Non-finite' in caplog.text and 'C' in caplog.text


@pytest.mark.physics_invariant
def test_only_saturated_or_held_condensates_form_layers():
    """A saturated condensate (a >= 0.999) or a held mass above 1 kg forms a layer;
    the solver floor below saturation and a saturated zero mass do not."""
    row = _hf_row(
        C=(1.0e3, 1.0),  # saturated, small mass
        S=(1.0e-6, 0.5),  # floor mass below saturation
        H2O=(1.0e10, 0.0),  # held by prevent_desaturation at zero activity
        H2O4S=(0.0, 1.0),  # saturated without mass
    )
    masses = saturated_condensate_mass(row)
    assert masses == {'C': pytest.approx(1.0e3), 'H2O': pytest.approx(1.0e10)}
    # Just below the saturation activity a small mass is still the solver floor
    assert saturated_condensate_mass(_hf_row(C=(1.0e-3, 0.998))) == {}
    assert saturated_condensate_mass(_hf_row(C=(1.0e-3, 0.999))) == {'C': pytest.approx(1.0e-3)}


@pytest.mark.physics_invariant
def test_a_negligible_stack_leaves_the_surface_fixed():
    """A graphite layer with d/k just below SKIN_RESISTANCE_MIN (1e-5 m2 K/W, so
    d = 1 mm) keeps the surface fixed; just above it gives a skin with k = 100."""
    d_min = SKIN_RESISTANCE_MIN * condensate_conductivity['C']  # m
    assert d_min == pytest.approx(1.0e-3, rel=1e-12)
    assert _skin_of(C=0.9 * d_min) == ('fixed', 0.0, 0.0)
    state, d, k = _skin_of(C=1.1 * d_min)
    assert state == 'skin'
    assert d == pytest.approx(1.1e-3, rel=1e-10)
    assert k == pytest.approx(100.0, rel=1e-12)
    # No condensate at all is the fixed state too
    assert _skin_of() == ('fixed', 0.0, 0.0)


@pytest.mark.physics_invariant
def test_a_skin_that_becomes_negligible_is_cleared_from_the_row():
    """When the layer shrinks below the threshold, the skin step writes zeros over the
    previous iteration's skin, so the atmosphere does not keep solving with it."""
    config = _saturation_config()
    row = _hf_row(C=(1.0e18, 1.0))
    assert update_surface_skin(config, row) == 'skin'
    assert row['boundary_layer_thickness'] == pytest.approx(5.915736815008217, rel=1e-12)
    # The graphite re-vapourises: the row carries the old skin until the step runs
    row['C_cd_kg'], row['C_cd_activity'] = 1.0e-6, 0.2
    assert update_surface_skin(config, row) == 'fixed'
    assert (row['boundary_layer_thickness'], row['boundary_layer_conductivity']) == (0.0, 0.0)
    assert effective_surf_state(config, row) == 'fixed'
    assert agni_sol_type(config, row) == 1


def test_numeric_config_values_are_written_over_any_interior_value():
    """With numeric values the skin step writes the configured skin (0.05 m, 3 W/m/K)
    into both columns, over a value an interior wrote (40 m), whatever the condensates,
    and the state and the AGNI code are the configured ones."""
    config = _numeric_config(surf_state='fixed', d=0.05, k=3.0)
    row = _hf_row(C=(1.0e18, 1.0))
    row['boundary_layer_thickness'] = 40.0  # m, e.g. a thermal boundary layer
    assert update_surface_skin(config, row) == 'fixed'
    assert row['boundary_layer_thickness'] == pytest.approx(0.05, rel=1e-12)
    assert row['boundary_layer_conductivity'] == pytest.approx(3.0, rel=1e-12)
    assert effective_surf_state(config, row) == 'fixed'
    assert agni_sol_type(config, row) == 1
    assert agni_sol_type(_numeric_config(surf_state='skin'), row) == 2


@pytest.mark.physics_invariant
def test_update_surface_skin_records_the_skin_the_consumers_read(caplog):
    """The written boundary_layer_thickness and boundary_layer_conductivity set the
    state and the AGNI code that the atmosphere modules then read."""
    config = _saturation_config()
    row = _hf_row(C=(1.0e18, 1.0), S=(_mass_for_thickness('S', 0.1), 1.0))
    with caplog.at_level(logging.INFO, logger='fwl.proteus.atmos_clim.surface_skin'):
        assert update_surface_skin(config, row) == 'skin'
    d_row, k_row = row['boundary_layer_thickness'], row['boundary_layer_conductivity']
    assert d_row == pytest.approx(5.915736815008217 + 0.1, rel=1e-12)
    resistance = 5.915736815008217 / 100.0 + 0.1 / 0.269  # m2 K W-1
    assert k_row == pytest.approx(d_row / resistance, rel=1e-12)
    assert effective_surf_state(config, row) == 'skin'
    assert agni_sol_type(config, row) == 2
    assert 'skin' in caplog.text


def _finite_volume_stack(thickness, conductivity, order, T_bottom, T_top, cells=16):
    """Steady 1D conduction through stacked layers on a cell-centred finite-volume grid.

    Layer interfaces lie on cell faces and each face uses the series conductance of
    its two half cells. Returns the cell centres [m], their temperatures [K] and the
    upward flux through the bottom and the top face [W m-2].
    """
    widths = np.concatenate([np.full(cells, thickness[c] / cells) for c in order])
    k = np.concatenate([np.full(cells, conductivity[c]) for c in order])
    n = widths.size
    g_face = 1.0 / (widths[:-1] / (2 * k[:-1]) + widths[1:] / (2 * k[1:]))
    g_bottom, g_top = 2 * k[0] / widths[0], 2 * k[-1] / widths[-1]
    A = np.zeros((n, n))
    b = np.zeros(n)
    for i, g in enumerate(g_face):
        A[i, i] += g
        A[i + 1, i + 1] += g
        A[i, i + 1] -= g
        A[i + 1, i] -= g
    A[0, 0] += g_bottom
    b[0] += g_bottom * T_bottom
    A[-1, -1] += g_top
    b[-1] += g_top * T_top
    T = np.linalg.solve(A, b)
    z = np.cumsum(widths) - widths / 2
    return z, T, g_bottom * (T_bottom - T[0]), g_top * (T[-1] - T_top)


@pytest.mark.physics_invariant
def test_combined_skin_conducts_the_flux_of_a_layered_conduction_solve():
    """Analytical law of steady 1D conduction through layers in series (Fourier's law
    with continuous temperature and flux at each interface): 2 m of graphite, 5 cm of
    sulfur and 20 cm of sulfuric acid at Mercury's radius between 1800 K magma and a
    1200 K surface. A finite-volume solve with the layer conductivities gives the flux
    of the combined skin, dT k / d, and the piecewise-linear analytic profile."""
    order = ('C', 'S', 'H2O4S')  # bottom to top, densest first
    thickness = {'C': 2.0, 'S': 0.05, 'H2O4S': 0.2}  # m
    state, d, k = _skin_of(**thickness)
    assert state == 'skin'
    assert d == pytest.approx(2.25, rel=1e-12)

    T_bottom, T_top = 1800.0, 1200.0  # K
    z, T, q_bottom, q_top = _finite_volume_stack(
        thickness, condensate_conductivity, order, T_bottom, T_top
    )
    q_skin = k * (T_bottom - T_top) / d  # W m-2
    # Exact for piecewise-constant k up to round-off in the linear solve
    assert q_bottom == pytest.approx(q_skin, rel=1e-9)
    assert q_top == pytest.approx(q_bottom, rel=1e-9)  # no heat lost inside the stack
    # Analytic profile: linear in each layer, with the drop q d_i / k_i across it
    tops = np.cumsum([thickness[c] for c in order])
    T_faces = T_bottom - q_skin * np.cumsum(
        [thickness[c] / condensate_conductivity[c] for c in order]
    )
    T_exact = np.interp(z, np.concatenate([[0.0], tops]), np.concatenate([[T_bottom], T_faces]))
    np.testing.assert_allclose(T, T_exact, rtol=1e-9)
    assert T_faces[-1] == pytest.approx(T_top, rel=1e-12)
    # Parallel layers (thickness-weighted arithmetic k) would carry about 34 times more
    k_parallel = sum(thickness[c] * condensate_conductivity[c] for c in order) / d
    assert k_parallel * (T_bottom - T_top) / d > 10 * q_bottom
    assert 0.0 < q_bottom < (T_bottom - T_top) * condensate_conductivity['C'] / d


# surface_d = 'convection': the layer at the top of a convecting melt

# Melt constants of the law, typed here so that a changed constant in the code fails
DENSITY, HEAT_CAPACITY, EXPANSIVITY = 2400.0, 2400.0, 7.0e-5  # kg m-3, J kg-1 K-1, K-1
FLUXES = (1.0e3, 1.0e4, 1.0e5, 1.0e6)  # W m-2
VISCOSITIES = (0.01, 0.1, 100.0)  # Pa s
GRAVITIES = (10.0, 23.0)  # m s-2
BASE = {
    'flux': 1.0e5,
    'viscosity': 0.1,
    'gravity': 10.0,
    'conductivity': 2.0,
    'coefficient': 0.089,
}


# Layer thickness [m] of the law at BASE; keyword arguments replace its inputs
_thickness = partial(convective_layer_thickness, **BASE)


def _nusselt_thickness(flux, viscosity, gravity, depth, power=1 / 3):
    """k dT / F [m] with dT from F = C k dT / D Ra^power, solved for a melt of depth D [m]."""
    c, k = BASE['coefficient'], BASE['conductivity']

    def excess(log_dT):
        dT = np.exp(log_dT)
        rayleigh = DENSITY**2 * HEAT_CAPACITY * EXPANSIVITY * gravity * dT * depth**3
        return c * k * dT / depth * (rayleigh / (viscosity * k)) ** power / flux - 1.0

    return k * np.exp(brentq(excess, -20.0, 25.0, xtol=1e-15, rtol=1e-15)) / flux


def _legend_above(fig):
    """Put one legend above the panels, assert that it covers none, and return the figure."""
    handles, labels = fig.axes[0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc='upper center', ncol=len(labels))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.canvas.draw()
    bottom = legend.get_window_extent().y0
    assert all(bottom > ax.get_tightbbox().y1 for ax in fig.axes), 'legend on a panel'
    return fig


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_layer_thickness_is_the_closed_form_of_the_nusselt_law(validation_plot):
    """Solomatov (2015), Treatise on Geophysics 9, eq. 19 and 20: F = 0.089 k dT / D Ra^(1/3).
    The code gives d = k dT / F of this law, solved numerically at depths of 1 m, 1 km and
    3000 km, at 24 states; plausible wrong forms miss it by more than 15 %."""
    for F, eta, g in product(FLUXES, VISCOSITIES, GRAVITIES):
        d = _thickness(flux=F, viscosity=eta, gravity=g)
        for depth in (1.0, 1.0e3, 3.0e6):
            expected = _nusselt_thickness(F, eta, g, depth)
            assert d == pytest.approx(expected, rel=1e-10, abs=0.0)
        ratio = eta * 2.0**2 / (0.089**3 * DENSITY**2 * HEAT_CAPACITY * EXPANSIVITY * g * F)
        wrong = {
            'kinematic viscosity': _thickness(flux=F, viscosity=eta / DENSITY, gravity=g),
            'flux in erg cm-2 s-1': _thickness(flux=1e3 * F, viscosity=eta, gravity=g),
            'root 1/3': ratio ** (1 / 3),
            'density once': (ratio * DENSITY) ** 0.25,
            'coefficient once': (ratio * 0.089**2) ** 0.25,
            'conductivity once': (ratio / 2.0) ** 0.25,
            '2/7 law': _nusselt_thickness(F, eta, g, 1.0e6, power=2 / 7),
        }
        for name, value in wrong.items():
            assert abs(value / d - 1.0) > 0.15, name
    assert _thickness() == pytest.approx(4.9205e-3, rel=1e-3)  # m, about 5 mm

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.4))
        F = np.geomspace(1e3, 1e6, 25)
        for eta in VISCOSITIES:
            (line,) = ax.plot(
                F, [1e3 * _thickness(flux=f, viscosity=eta) for f in F], label=f'{eta:g} Pa s'
            )
            exact = [1e3 * _nusselt_thickness(f, eta, 10.0, 1e3) for f in FLUXES]
            ax.plot(FLUXES, exact, 'o', color=line.get_color())
        ax.set(xscale='log', yscale='log')
        ax.set_xlabel('Heat loss [W m$^{-2}$]')
        ax.set_ylabel('Layer thickness [mm]')
        return _legend_above(fig)

    validation_plot(figure, 'atmos_clim_surface_layer_closed_form')


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('name', 'power'),
    [
        ('flux', -1 / 4),
        ('viscosity', 1 / 4),
        ('gravity', -1 / 4),
        ('conductivity', 1 / 2),
        ('coefficient', -3 / 4),
    ],
)
def test_layer_thickness_follows_the_powers_of_the_law(name, power):
    """d goes with F^(-1/4), eta^(1/4), g^(-1/4), k^(1/2) and C^(-3/4)."""
    for factor in (0.5, 3.0):
        ratio = _thickness(**{name: factor * BASE[name]}) / _thickness()
        assert ratio == pytest.approx(factor**power, rel=1e-10)
        assert abs(ratio - factor ** (power / 2)) > 0.05


# k rho = 6000 W kg m-4 K-1 fits both figures; neither paper prints the k of its figure
K_RHO = 6000.0
FIG4 = {'density': 4000.0, 'heat_capacity': 1.0e3, 'expansivity': 5.0e-5}  # Table 1
FIG1A = {'density': 4000.0, 'heat_capacity': 1.0e4, 'expansivity': 1.0e-3}  # p. 5381


def _black_body(T):
    """Heat loss [W m-2] of a surface without gas."""
    return Stefan_Boltzmann * T**4


def _steam(T):
    """Heat loss [W m-2] through steam, Solomatov and Stevenson (1993), eq. 40."""
    return 1e-3 * (1.5e5 + 1.02e-2 * np.exp(0.011 * T))


def _settled_surface(T_magma, emitted, layer):
    """Heat loss [W m-2] and surface temperature [K] after repeated coupling steps.

    Each step takes the thickness from the heat loss of the step before, as a run does.
    """
    k, F = layer['conductivity'], emitted(T_magma)
    for _ in range(40):
        d = convective_layer_thickness(flux=F, gravity=10.0, coefficient=0.089, **layer)
        T_surf = brentq(lambda T: k * (T_magma - T) / d - emitted(T), 200.0, T_magma)
        F = emitted(T_surf)
    return F, T_surf


def _cooling_curve(temperatures, emitted, viscosity, melt):
    """Settled heat loss [W m-2] and surface temperature [K] at each magma temperature [K]."""
    layer = {'viscosity': viscosity, 'conductivity': K_RHO / melt['density'], **melt}
    return np.array([_settled_surface(T, emitted, layer) for T in temperatures])


def _readings(name):
    """Published curve read from its figure, one row per point."""
    folder = PROTEUS_ROOT / 'tests' / 'validation' / 'data' / 'surface_layer'
    return pd.read_csv(folder / name, comment='#')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_cooling_of_a_molten_surface_follows_solomatov_2015(validation_plot):
    """Solomatov (2015), Fig. 4, curve "soft": heat loss and surface temperature of a black
    body over melt of 0.1 Pa s, for potential temperatures of 1500 to 2500 K, within 5 %
    and 5 K. A layer of fixed thickness that fits at 2000 K misses by more than 5 %."""
    fig4 = _readings('solomatov2015_fig4.csv')
    np.testing.assert_array_equal(fig4['T_pot_K'], np.arange(1500, 2501, 50))
    # The 2 readings of each point agree
    np.testing.assert_allclose(fig4['F1_MW_m2'], fig4['F2_MW_m2'], rtol=0.004)
    np.testing.assert_allclose(fig4['T_surf1_K'], fig4['T_surf2_K'], rtol=0, atol=0.6)
    T_magma = fig4['T_pot_K'].to_numpy(float)
    F_read = 5e5 * (fig4['F1_MW_m2'] + fig4['F2_MW_m2']).to_numpy()  # W m-2
    T_read = 0.5 * (fig4['T_surf1_K'] + fig4['T_surf2_K']).to_numpy()
    law = _cooling_curve(T_magma, _black_body, 0.1, FIG4)
    np.testing.assert_allclose(law[:, 0], F_read, rtol=0.05)
    np.testing.assert_allclose(law[:, 1], T_read, atol=5.0, rtol=0)

    mid = int(np.argmin(abs(T_magma - 2000.0)))
    G = F_read[mid] / (T_magma[mid] - T_read[mid])  # W m-2 K-1, layer of fixed thickness
    fixed_T = np.array(
        [brentq(lambda x: G * (T - x) - _black_body(x), 200.0, T) for T in T_magma]
    )
    fixed = np.column_stack([_black_body(fixed_T), fixed_T])
    assert np.max(abs(fixed[:, 0] / F_read - 1.0)) > 0.05

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
        for ax, read, j, scale in ((axes[0], F_read, 0, 1e-6), (axes[1], T_read, 1, 1.0)):
            ax.plot(T_magma, read * scale, 'o', label='Solomatov (2015)')
            ax.plot(T_magma, law[:, j] * scale, label='Layer law, 0.1 Pa s')
            ax.plot(T_magma, fixed[:, j] * scale, '--', label='Fixed layer')
            ax.set_xlabel('Magma temperature [K]')
            ax.locator_params(nbins=4)
            ax.minorticks_off()
        axes[0].set_ylabel('Heat loss [MW m$^{-2}$]')
        axes[1].set_ylabel('Surface temperature [K]')
        return _legend_above(fig)

    validation_plot(figure, 'atmos_clim_surface_layer_solomatov2015')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_cooling_through_steam_follows_solomatov_and_stevenson_1993(validation_plot):
    """Solomatov and Stevenson (1993), Fig. 1a: heat loss of a black body and through steam at
    1, 100 and 1e4 Pa s, within 5 %. The layer of 1 Pa s loses more than 3 times the heat of
    the 1e4 Pa s curves, so the figure tests the power of the viscosity."""
    fig1a = _readings('solomatov1993_fig1a.csv')
    assert fig1a.groupby('atmosphere').size().to_dict() == {'black': 57, 'steam': 21}
    np.testing.assert_allclose(fig1a['F1_W_m2'], fig1a['F2_W_m2'], rtol=0.02)  # 2 readings
    fig1a['F'] = np.sqrt(fig1a['F1_W_m2'] * fig1a['F2_W_m2'])
    emitted = {'black': _black_body, 'steam': _steam}
    curves = {}
    for (gas, eta), read in fig1a.groupby(['atmosphere', 'eta_Pa_s']):
        law = _cooling_curve(read['T_pot_K'], emitted[gas], eta, FIG1A)[:, 0]
        np.testing.assert_allclose(law, read['F'], rtol=0.05, err_msg=f'{gas}, {eta:g} Pa s')
        if eta > 1e3:
            thin = _cooling_curve(read['T_pot_K'], emitted[gas], 1.0, FIG1A)[:, 0]
            assert np.max(thin / read['F']) > 3.0
        curves[gas, eta] = (read['T_pot_K'].to_numpy(float), read['F'].to_numpy(), law)
    assert len(curves) == 6

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
        panels = (('black', 'No gas', (50, 100, 200)), ('steam', 'Steam', (1, 3, 10)))
        for ax, (gas, title, ticks) in zip(axes, panels):
            for eta in (1.0, 100.0, 1e4):
                T, read, law = curves[gas, eta]
                (line,) = ax.plot(T, law / 1e3, label=f'{eta:g} Pa s')
                ax.plot(T[::2], read[::2] / 1e3, 'o', mfc='none', color=line.get_color())
            ax.set(yscale='log', title=title)
            ax.set_yticks(ticks, ticks)
            ax.set_xlabel('Magma temperature [K]')
            ax.locator_params(axis='x', nbins=4)
            ax.minorticks_off()
        axes[0].set_ylabel('Heat loss [kW m$^{-2}$]')
        return _legend_above(fig)

    validation_plot(figure, 'atmos_clim_surface_layer_solomatov1993')


def _convection_config(
    *, prevent_warming=False, melt_log10visc=-1.0, melt_viscosity='constant', **atmos
):
    """Config with the thickness of the skin from convection, over a melt of 0.1 Pa s unless
    ``melt_log10visc`` or ``melt_viscosity`` differs."""
    return SimpleNamespace(
        atmos_clim=AtmosClim(**{'rayleigh': False, 'surface_d': 'convection', **atmos}),
        interior_energetics=SimpleNamespace(
            melt_viscosity=melt_viscosity, melt_log10visc=melt_log10visc
        ),
        planet=SimpleNamespace(prevent_warming=prevent_warming),
    )


def _grey_steps(dirs, T_magma, F_guess=None, F_ins=0.0):
    """Rows of 40 skin and dummy atmosphere steps of a planet without gas.

    The first step takes the heat loss ``F_guess`` [W m-2], by default that of a black body
    at ``T_magma`` [K]; ``F_ins`` is the star light that the surface absorbs [W m-2].
    """
    config = _convection_config(module='dummy')
    config.atmos_clim.dummy.gamma = 0.0
    config.atmos_clim.surf_greyalbedo = 0.0
    config.orbit = SimpleNamespace(s0_factor=1.0, zenith_angle=0.0)
    row = _hf_row()
    row.update(gravity=10.0, F_ins=F_ins, albedo_pl=0.0, T_magma=T_magma)
    row['F_atm'] = _black_body(T_magma) if F_guess is None else F_guess
    rows = []
    for _ in range(40):
        update_surface_skin(config, row)
        G = row['boundary_layer_conductivity'] / row['boundary_layer_thickness']
        row['T_surf'] = brentq(
            lambda T: G * (T_magma - T) - net_flux(config, row, T), 100.0, 6000.0, xtol=1e-10
        )
        row['F_atm'] = net_flux(config, row, row['T_surf'])
        assert_skin_carries_flux(dirs, row, row['F_atm'], 1e-5)
        rows.append(dict(row))
    return rows


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_bare_surface_has_a_drop_with_the_cube_of_its_temperature(validation_plot, dirs):
    """Bower et al. (2018), PEPI 274, 49, eq. 18: without gas the drop across the layer is
    b T_surf^3, with b = 1e-7 K^-2 (Table 2). The settled skin steps give the power 3 and a
    b within a factor of 2 of the paper at 0.1 Pa s."""
    T_magma = np.linspace(1500.0, 3500.0, 9)
    rows = [_grey_steps(dirs, T)[-1] for T in T_magma]
    T_surf = np.array([row['T_surf'] for row in rows])
    drop = T_magma - T_surf
    assert np.all(np.diff(T_surf) > 0) and np.all(drop > 0)
    power = np.diff(np.log(drop)) / np.diff(np.log(T_surf))
    np.testing.assert_allclose(power, 3.0, rtol=1e-6)
    # The law alone, without the root search of the surface
    F = _black_body(np.array([1500.0, 2500.0]))
    exact = [f * _thickness(flux=f) / 2.0 for f in F]
    assert np.log(exact[1] / exact[0]) / np.log(2500 / 1500) == pytest.approx(3.0, rel=1e-10)
    b = drop / T_surf**3
    np.testing.assert_allclose(b, 1.608e-7, rtol=1e-3)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.4))
        T = np.linspace(T_surf[0], T_surf[-1], 40)
        ax.plot(T_surf, drop, 'o', label='Layer law')
        ax.plot(T, 1e-7 * T**3, '--', label='Bower et al. (2018)')
        ax.set_xlabel('Surface temperature [K]')
        ax.set_ylabel('Temperature drop [K]')
        return _legend_above(fig)

    validation_plot(figure, 'atmos_clim_surface_layer_bare_surface')


@pytest.mark.physics_invariant
def test_the_layer_settles_within_4_steps_of_a_wrong_first_heat_loss(dirs):
    """The thickness uses the heat loss of the row before. A first guess 270 times too small
    (1000 W m-2 over magma of 2000 K without gas) gives a layer 4.06, 1.26, 1.04 and 1.01
    times the settled one in steps 1 to 4: the error falls to less than 1/4 per step."""
    rows = _grey_steps(dirs, 2000.0, F_guess=1.0e3)
    d = np.array([row['boundary_layer_thickness'] for row in rows])
    np.testing.assert_allclose(d[:4] / d[-1], [4.06, 1.26, 1.04, 1.005], atol=0.005)
    error = np.log(d[:6] / d[-1])
    assert np.all(error[1:] < 0.25 * error[:-1]) and np.all(error > 0)


@pytest.mark.physics_invariant
def test_a_planet_that_gains_heat_keeps_the_layer_of_the_smallest_heat_loss(dirs):
    """Star light of 2e6 W m-2 on magma of 1800 K heats the planet: F_atm is below 0, the
    surface is hotter than the magma, and the layer has its value at 100 W m-2."""
    last = _grey_steps(dirs, 1800.0, F_ins=2.0e6)[-1]
    assert last['F_atm'] < 0.0
    assert last['T_surf'] > last['T_magma'] + 100.0
    assert last['boundary_layer_thickness'] == pytest.approx(_thickness(flux=100.0), rel=1e-12)


@pytest.mark.physics_invariant
def test_skin_step_takes_the_heat_loss_of_the_row_and_the_melt_viscosity(caplog):
    """The skin step writes the law at the F_atm of the row, not at its F_int, and at its
    gravity. It replaces a thickness that the row holds, writes surface_k as it is, and gives
    every reader the skin state."""
    config = _convection_config(surface_k=3.7)
    row = _hf_row()
    row.update(F_atm=3.0e4, F_int=9.0e4, gravity=23.0, T_magma=2500.0)
    row['boundary_layer_thickness'] = 40.0
    with caplog.at_level(logging.INFO, logger='fwl.proteus.atmos_clim.surface_skin'):
        assert update_surface_skin(config, row) == 'skin'
    d = _thickness(flux=3.0e4, gravity=23.0, conductivity=3.7)
    assert row['boundary_layer_thickness'] == pytest.approx(d, rel=1e-12)
    assert row['boundary_layer_conductivity'] == pytest.approx(3.7, rel=1e-12)
    assert f'{d:.3e}' in caplog.text
    assert effective_surf_state(config, row) == 'skin'
    assert agni_sol_type(config, row) == 2
    # The coefficient of the config reaches the law: 0.156 makes the layer 0.656 times as thick
    other = _convection_config(surface_k=3.7, surface_convection_coefficient=0.156)
    update_surface_skin(other, row)
    assert row['boundary_layer_thickness'] / d == pytest.approx(0.656, rel=1e-3)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'converged, F_atm, F_layer',
    [
        ([1, 1] + [-1] * 40, [2e5, 1e5] + [3e4] * 40, 1e5),
        ([1, -1, 1], [2e5, 3e4, 5e4], 5e4),
        ([1, -1], [-1e4, 3e4], -1e4),
        ([-1, -1], [2e5, 3e4], 3e4),
        ([0, 0, -1], [2e5, 1e5, 3e4], 3e4),
    ],
    ids=['long-gap', 'converged', 'heat-gain', 'no-converged-row', 'no-solve'],
)
def test_the_layer_takes_the_heat_loss_of_the_last_converged_solve(
    caplog, converged, F_atm, F_layer
):
    """The committed rows name a converged solve with atm_converged = 1, a rejected one with -1
    and a row without a solve with 0. A gap of any length keeps the last converged flux, also a
    heat gain, which has the layer of the smallest loss. Without a converged row the layer takes
    the F_atm of the row, as in the first iteration. The log names the flux that it takes."""
    row = _hf_row() | {'F_atm': F_atm[-1], 'gravity': 10.0}
    rows = pd.DataFrame({'atm_converged': converged, 'F_atm': F_atm})
    with caplog.at_level(logging.INFO, logger='fwl.proteus.atmos_clim.surface_skin'):
        update_surface_skin(_convection_config(), row, rows)
    assert row['boundary_layer_thickness'] == pytest.approx(_thickness(flux=F_layer), rel=1e-12)
    assert f'at F = {F_layer:.3e} W m-2' in caplog.text
    assert row['F_atm'] == F_atm[-1]


@pytest.mark.physics_invariant
def test_one_setting_sets_the_melt_viscosity_of_the_layer_and_of_aragog():
    """melt_log10visc from 2 to -1 makes the layer 1000^(-1/4) = 0.178 times as thick, and the
    Aragog melt phase of the same config takes the same viscosity."""
    from proteus.config import read_config, structure_config
    from proteus.interior_energetics.aragog_phase import build_jax_phase_params

    thickness = {}
    for log10visc in (2.0, -1.0):
        raw = read_config(PROTEUS_ROOT / 'input' / 'minimal.toml')
        raw['atmos_clim'] = {'surface_d': 'convection'}
        raw['interior_energetics'] = {'melt_log10visc': log10visc}
        config = structure_config(raw, 'case.toml')
        row = _hf_row()
        row.update(F_atm=1.0e5, gravity=10.0)
        update_surface_skin(config, row)
        thickness[log10visc] = row['boundary_layer_thickness']
        viscosity = 10.0 ** float(build_jax_phase_params(config).log10_visc_liquid)
        assert thickness[log10visc] == pytest.approx(_thickness(viscosity=viscosity), rel=1e-12)
    assert thickness[-1.0] / thickness[2.0] == pytest.approx(0.17783, rel=1e-4)


@pytest.mark.physics_invariant
def test_the_melt_viscosity_law_acts_at_the_magma_temperature_and_surface_pressure(caplog):
    """With melt_viscosity = 'mgsio3' the layer takes the viscosity of the law at T_magma [K]
    and P_surf, which the row holds in bar. At 2500 K and 100,000 bar (10 GPa) that is
    0.0240 Pa s; the surface temperature of the row, or a pressure of 100,000 Pa, changes the
    thickness by more than 2 percent."""
    from aragog.rheology_melt import log10_melt_viscosity

    config = _convection_config(melt_viscosity='mgsio3')
    row = _hf_row()
    row.update(F_atm=1.0e5, gravity=10.0, T_magma=2500.0, T_surf=2200.0, P_surf=1.0e5)
    with caplog.at_level(logging.INFO, logger='fwl.proteus.atmos_clim.surface_skin'):
        update_surface_skin(config, row)
    d = row['boundary_layer_thickness']
    eta = 10.0 ** log10_melt_viscosity(2500.0, 1.0e10)
    assert eta == pytest.approx(0.0240, abs=5e-5)
    assert d == pytest.approx(_thickness(viscosity=eta), rel=1e-12)
    assert f'{eta:.3g} Pa s' in caplog.text
    for state in ((2200.0, 1.0e10), (2500.0, 1.0e5)):
        wrong = _thickness(viscosity=10.0 ** log10_melt_viscosity(*state))
        assert abs(wrong / d - 1.0) > 0.02


# Thickness [mm] of the layer with the melt viscosity law, by magma temperature [K] and heat
# loss [W m-2], at 10 m s-2 and 2 W m-1 K-1: a separate calculation from the 2 formulas.
LAW_THICKNESS = {
    (2000.0, 1.0e4): 10.125,
    (2000.0, 1.0e5): 5.6934,
    (2500.0, 1.0e4): 5.9344,
    (2500.0, 1.0e5): 3.3372,
    (3000.0, 1.0e4): 4.5434,
    (3000.0, 1.0e5): 2.5550,
}


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_layer_over_mgsio3_melt_has_the_calculated_thickness(validation_plot):
    """The skin step with melt_viscosity = 'mgsio3' gives the 6 thicknesses of LAW_THICKNESS, from
    Solomatov (2015, doi 10.1016/B978-0-444-53802-4.00155-X), Eqs. 19 and 20, and the formula of
    aragog.rheology_melt, both evaluated apart from the code. The constant gives 4.9205 mm at
    0.1 Pa s and 1e5 W m-2. Against it the thickness goes with the viscosity to the power 1/4 and
    the heat loss to the power -1/4. The viscosity at the surface or at the middle of the layer
    would make it thicker by more than 5 % at 2000 K and 1e5 W m-2."""
    from aragog.rheology_melt import log10_melt_viscosity

    def layer(T_magma, F, **melt):
        row = _hf_row()
        row.update(F_atm=F, gravity=10.0, T_magma=T_magma, P_surf=0.0)
        update_surface_skin(_convection_config(**melt), row)
        return row['boundary_layer_thickness']

    def viscosity(T):
        return 10.0 ** log10_melt_viscosity(T, 0.0)

    law = {state: layer(*state, melt_viscosity='mgsio3') for state in LAW_THICKNESS}
    constant = layer(2000.0, 1.0e5)  # 0.1 Pa s
    assert 1e3 * constant == pytest.approx(4.9205, rel=1e-4)
    for (T, F), d in law.items():
        assert 1e3 * d == pytest.approx(LAW_THICKNESS[T, F], rel=1e-4)
        ratio = (viscosity(T) / 0.1 * 1.0e5 / F) ** 0.25
        assert d / constant == pytest.approx(ratio, rel=1e-10)
    d = law[2000.0, 1.0e5]
    drop = 1.0e5 * d / 2.0  # K, 285 K
    for T in (2000.0 - drop, 2000.0 - drop / 2):
        assert _thickness(viscosity=viscosity(T)) / d > 1.05

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.4))
        T = np.linspace(1800.0, 3500.0, 35)
        for F, label in ((1.0e4, '10$^4$ W m$^{-2}$'), (1.0e5, '10$^5$ W m$^{-2}$')):
            (line,) = ax.plot(
                T, [1e3 * layer(t, F, melt_viscosity='mgsio3') for t in T], label=label
            )
            points = [(t, v) for (t, f), v in LAW_THICKNESS.items() if f == F]
            ax.plot(*zip(*points), 'o', color=line.get_color())
            for log10visc in (2.0, -1.0):
                y = 1e3 * layer(2000.0, F, melt_log10visc=log10visc)
                ax.plot(T[[0, -1]], [y, y], ':', color=line.get_color())
        ax.set(yscale='log', ylim=(1.5, 80.0))
        ax.set_yticks([2, 5, 10, 20, 50], ['2', '5', '10', '20', '50'])
        ax.minorticks_off()
        ax.set_xlabel('Magma temperature [K]')
        ax.set_ylabel('Layer thickness [mm]')
        return _legend_above(fig)

    validation_plot(figure, 'atmos_clim_surface_layer_melt_viscosity')


@pytest.mark.physics_invariant
def test_layer_thickness_is_finite_and_falls_with_the_heat_loss():
    """Property: any finite heat loss gives a finite layer above 0 that is never thicker for a
    larger loss; at and below 100 W m-2, a loss of 0 or a gain included, the layer keeps the
    value at 100 W m-2, which changes the surface by less than 1 K at 100 Pa s."""
    hypothesis = pytest.importorskip('hypothesis')
    st = pytest.importorskip('hypothesis.strategies')

    @hypothesis.settings(max_examples=300, deadline=None)
    @hypothesis.given(
        flux=st.floats(-1e9, 1e9),
        larger=st.floats(0.0, 1e9),
        log10visc=st.floats(-6.0, 30.0),
        gravity=st.floats(0.1, 200.0),
        coefficient=st.floats(0.05, 0.2),
        conductivity=st.floats(0.0, exclude_min=True, allow_infinity=False),
    )
    @hypothesis.example(0.0, 100.0, 2.0, 10.0, 0.089, 2.0)
    @hypothesis.example(-0.0, 0.0, -6.0, 0.1, 0.2, 2.0)
    @hypothesis.example(1e5, 0.0, -1.0, 10.0, 0.089, 1e200)
    @hypothesis.example(1e5, 0.0, -1.0, 10.0, 0.089, 1e-200)
    def check(flux, larger, log10visc, gravity, coefficient, conductivity):
        rest = (10.0**log10visc, gravity, conductivity, coefficient)
        d = convective_layer_thickness(flux, *rest)
        at_floor = convective_layer_thickness(100.0, *rest)
        assert math.isfinite(d) and d > 0.0
        assert convective_layer_thickness(flux + larger, *rest) <= d <= at_floor
        if flux <= 100.0:
            assert d == at_floor

    check()
    F = np.linspace(1.0, 100.0, 400)
    free = _thickness(viscosity=100.0, gravity=5.0) * (1.0e5 / F) ** 0.25  # m, without limit
    held = _thickness(flux=100.0, viscosity=100.0, gravity=5.0)
    assert np.max(F * (free - held) / 2.0) == pytest.approx(0.98, abs=0.01)  # K


# Inputs of which 2 wrong signs cancel in the law
WRONG_SIGNS = {
    'gravity': -9.81,
    'expansivity': -7e-5,
    'heat_capacity': -2400.0,
    'coefficient': -0.089,
}


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'bad',
    [
        *({'flux': x} for x in (math.nan, math.inf, -math.inf)),
        *({'viscosity': x} for x in (math.nan, math.inf, 0.0, -0.1)),
        *({'gravity': x} for x in (math.nan, 0.0, -9.81)),
        {'conductivity': -2.0},
        *({'density': x} for x in (1e-200, -2400.0)),  # 1e-200 squared is 0
        *map(dict, combinations(WRONG_SIGNS.items(), 2)),
    ],
    ids=str,
)
def test_a_state_without_a_layer_stops_the_run(bad):
    """An input that gives no finite thickness above 0 raises, also where 2 wrong signs or an
    even power cancel, and the message holds the heat loss, the viscosity and the gravity."""
    with pytest.raises(RuntimeError, match='surface layer') as excinfo:
        _thickness(**bad)
    for name in {'flux', 'viscosity', 'gravity'} & set(bad):
        assert f'{bad[name]:.6g} ' in str(excinfo.value)
    assert _thickness() > 0.0


def _solved_row(F_atm=1.0e5, miss=0.0, conductivity=3.7):
    """Row after an atmosphere solve whose skin carries ``F_atm`` plus ``miss`` [W m-2]."""
    row = {'T_magma': 2500.0, 'boundary_layer_conductivity': conductivity}
    row['boundary_layer_thickness'] = _thickness(flux=F_atm, conductivity=conductivity)
    G = conductivity / row['boundary_layer_thickness']
    row['T_surf'] = row['T_magma'] - (F_atm + miss) / G
    return row


@pytest.mark.physics_invariant
@pytest.mark.parametrize('sign', [-1.0, 1.0])
@pytest.mark.parametrize('conductivity', [2.0, 3.7])
@pytest.mark.parametrize('F_atm', [-20.0, 0.0, 300.0, 1.0e5])
def test_a_skin_that_misses_the_flux_stops_the_run(dirs, F_atm, conductivity, sign):
    """The skin carries the flux of the atmosphere solve to within the limit of that solve,
    here 40 W m-2, at each conductivity; a larger difference stops the run with status 22."""
    accepted = _solved_row(F_atm, sign * 0.995 * 40.0, conductivity)
    assert assert_skin_carries_flux(dirs, accepted, F_atm, 40.0) is None
    assert not (dirs['output'] / 'status').exists()
    with pytest.raises(RuntimeError, match='does not carry') as excinfo:
        row = _solved_row(F_atm, sign * 1.005 * 40.0, conductivity)
        assert_skin_carries_flux(dirs, row, F_atm, 40.0)
    assert f'{F_atm:.6g}' in str(excinfo.value)
    assert ReadStatus(dirs['output']) == 22


@pytest.mark.physics_invariant
@pytest.mark.parametrize('bad', [math.nan, math.inf, -math.inf])
def test_the_flux_check_catches_a_state_that_no_solve_gives(dirs, bad):
    """An atmosphere that solves with another layer than the row holds, 10 % thicker or the
    default 1 cm, fails the check at 1e5 W m-2, and so does a flux, a surface temperature or
    a limit that is not finite."""
    row, limit = _solved_row(), 0.5 + 3e-3 * 1.0e5  # W m-2, AGNI with its default tolerances
    assert assert_skin_carries_flux(dirs, row, 1.0e5, limit) is None
    drop = row['T_magma'] - row['T_surf']
    states = [(row, bad, limit), (row, 1.0e5, bad), ({**row, 'T_surf': bad}, 1.0e5, limit)]
    for used in (1.1 * row['boundary_layer_thickness'], 0.01):
        T_surf = row['T_magma'] - drop * used / row['boundary_layer_thickness']
        states.append(({**row, 'T_surf': T_surf}, 1.0e5, limit))
    for state in states:
        with pytest.raises(RuntimeError, match='does not carry'):
            assert_skin_carries_flux(dirs, *state)


def _dummy_solve(dirs, F_ins, T_magma=2500.0, gamma=0.0, albedo=0.0, **settings):
    """Skin step and dummy atmosphere of a planet without gas.

    Returns the row and the balance of the dummy: its flux and limit [W m-2].
    """
    config = _convection_config(module='dummy', surf_greyalbedo=albedo, **settings)
    config.atmos_clim.dummy.gamma = gamma
    config.orbit = SimpleNamespace(s0_factor=1.0, zenith_angle=0.0)
    config.escape = SimpleNamespace(effective_hill_clamp=False)
    row = _hf_row()
    row.update(gravity=10.0, F_ins=F_ins, albedo_pl=0.0, T_magma=T_magma, F_atm=100.0)
    row.update(atm_kg_per_mol=0.018, P_surf=1.0)
    update_surface_skin(config, row)
    output = RunDummyAtm(dirs, config, row)
    row.update(T_surf=output['T_surf'], F_atm=output['F_atm'])
    return row, output['skin_balance']


@pytest.mark.physics_invariant
@pytest.mark.parametrize('gamma', [0.0, 0.3])
@pytest.mark.parametrize('melt_log10visc', [-6.0, -1.0, 2.0])
@pytest.mark.parametrize('light', [0.0, 1.0 - 1e-6, 1.0 + 1e-6, 1.5])
def test_the_dummy_atmosphere_balances_the_skin_within_its_own_limit(
    dirs, light, melt_log10visc, gamma
):
    """The dummy returns the flux of its solve and the difference that its root search leaves:
    1e-7 K times the change of the 2 fluxes per K, k / d of the skin plus 4 sigma T^3 of the
    radiation at T = (1 - gamma) T_surf. Each solve passes the check, for star light from 0
    to 1.5 times the emission at the magma temperature, and for thin and thick layers."""
    F_ins = light * const_sigma * ((1.0 - gamma) * 2500.0) ** 4
    row, (flux, limit) = _dummy_solve(dirs, F_ins, gamma=gamma, melt_log10visc=melt_log10visc)
    emitting = (1.0 - gamma) * row['T_surf']  # K
    assert flux == pytest.approx(const_sigma * emitting**4 - F_ins, abs=1e-8)
    assert np.sign(flux) == np.sign(1.0 - light)
    conducted = row['boundary_layer_conductivity'] / row['boundary_layer_thickness']
    radiated = 4.0 * const_sigma * (1.0 - gamma) * emitting**3
    assert limit == pytest.approx(1e-7 * (conducted + radiated), rel=1e-4, abs=0.0)
    assert assert_skin_carries_flux(dirs, row, flux, limit) is None
    row['boundary_layer_thickness'] *= 2.0
    with pytest.raises(RuntimeError, match='does not carry'):
        assert_skin_carries_flux(dirs, row, flux, limit)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('F_ins', 'T_magma', 'melt_log10visc', 'gamma', 'albedo'),
    [
        (2.0e6, 4000.0, 20.0, 1.0, 0.1),
        (2.0e6, 300.0, 30.0, 0.0, 0.5),
        (3.80015099e7, 1448.36177, 18.6282946, 1.0, 0.0),
        (1.19968612e6, 5112.08525, 26.6886665, 1.0, 0.0),
    ],
)
def test_the_limit_of_the_dummy_holds_the_rounding_of_its_fluxes(
    dirs, F_ins, T_magma, melt_log10visc, gamma, albedo
):
    """With a thick layer and strong star light, the skin and the atmosphere agree to the
    rounding of their fluxes, but 1e-7 K times their change per K is below it. The limit holds
    both, so the solve passes. The rounding part is below 1e-14 of the star light, and a flux
    that is 1e-12 of the star light above the limit stops the run."""
    row, (flux, limit) = _dummy_solve(
        dirs, F_ins, T_magma, gamma, albedo, melt_log10visc=melt_log10visc
    )
    assert assert_skin_carries_flux(dirs, row, flux, limit) is None
    conducted = row['boundary_layer_conductivity'] / row['boundary_layer_thickness']
    radiated = 4.0 * const_sigma * (1.0 - gamma) ** 4 * row['T_surf'] ** 3
    assert 0.0 < limit - 1e-7 * (conducted + radiated) < 1e-14 * F_ins
    with pytest.raises(RuntimeError, match='does not carry'):
        assert_skin_carries_flux(dirs, row, flux + limit + 1e-12 * F_ins, limit)


@pytest.mark.physics_invariant
def test_a_replaced_flux_does_not_hide_the_balance_of_the_dummy(dirs):
    """Star light of 2 MW m-2 heats magma of 1800 K. prevent_warming raises F_atm of the row to
    1e-8 W m-2; the balance keeps the solved flux below 0, which the skin carries."""
    row, (flux, limit) = _dummy_solve(dirs, 2.0e6, T_magma=1800.0, prevent_warming=True)
    assert row['F_atm'] == pytest.approx(1e-8, rel=1e-12)
    assert flux < -1.0e4
    assert assert_skin_carries_flux(dirs, row, flux, limit) is None


@pytest.mark.physics_invariant
@pytest.mark.parametrize('surface_d', ['convection', 0.01])
@pytest.mark.parametrize('warmer', [-100.0, 0.0])
def test_the_dummy_atmosphere_refuses_a_surface_at_or_below_0_K(dirs, warmer, surface_d):
    """A white surface below a black sky reflects all light, so no surface above 0 K balances
    more light than the skin conducts at 0 K; the run stops with status 22. With 1 % less
    light the surface is at 20 K."""
    white = {'T_magma': 2000.0, 'gamma': 1.0, 'albedo': 1.0, 'surface_d': surface_d}
    row, _ = _dummy_solve(dirs, 0.0, **white)
    assert row['T_surf'] == pytest.approx(2000.0, rel=1e-9)
    conducted = row['boundary_layer_conductivity'] / row['boundary_layer_thickness']
    row, _ = _dummy_solve(dirs, 0.99 * conducted * 2000.0, **white)
    assert row['T_surf'] == pytest.approx(20.0, rel=1e-6)
    with pytest.raises(RuntimeError, match='Could not find solution'):
        _dummy_solve(dirs, conducted * (2000.0 - warmer), **white)
    assert ReadStatus(dirs['output']) == 22


def test_the_dummy_atmosphere_refuses_a_search_that_did_not_converge(dirs, monkeypatch):
    """A root search that ends without convergence stops the run with status 22, also when its
    last temperature is a plausible one."""
    search = SimpleNamespace(root=2400.0, converged=False, iterations=40)
    monkeypatch.setattr('scipy.optimize.root_scalar', lambda *args, **kwargs: search)
    with pytest.raises(RuntimeError, match='Could not find solution'):
        _dummy_solve(dirs, 0.0)
    assert ReadStatus(dirs['output']) == 22


@pytest.mark.physics_invariant
def test_the_law_accepts_vacuum_but_refuses_negative_surface_pressure():
    """A negative absolute pressure cannot represent a vacuum."""
    pytest.importorskip('aragog.rheology_melt')
    config = _convection_config(melt_viscosity='mgsio3')
    row = _hf_row()
    row.update(F_atm=1e5, T_magma=2500.0, P_surf=-1.0, gravity=10.0)
    with pytest.raises(RuntimeError, match='pressure'):
        update_surface_skin(config, row)
    row['P_surf'] = 0.0
    update_surface_skin(config, row)
    assert row['boundary_layer_thickness'] == pytest.approx(0.0033372, rel=5e-5)
