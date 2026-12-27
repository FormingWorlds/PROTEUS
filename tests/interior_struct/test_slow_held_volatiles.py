"""Slow test: the dissolved water that a wet Zalmoxis structure holds, on real solves.

Source: ``proteus.interior_struct.held_volatiles`` through ``zalmoxis_solver``. The row books the
water of a planet of 1 Earth mass; the structure is solved for a heavier planet, as at a giant
impact, with a melt fraction that rises from the base to the top of the mantle. A second set has
the melt in a layer below the surface that is thinner than a cell of the structure.

Contract clauses checked:
  - the water mass of the solved structure, from an integration of its own with steps of at most
    2 km, is the booked mass within 1 %
  - the mass fractions of the row would miss the booked mass by more than the growth
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

pytest.importorskip('zalmoxis')
from helpers import PROTEUS_ROOT  # noqa: E402

from proteus.config import read_config_object  # noqa: E402
from proteus.interior_struct import zalmoxis as zal  # noqa: E402
from proteus.interior_struct.held_volatiles import HELD_RTOL  # noqa: E402
from proteus.utils.constants import M_earth, const_G  # noqa: E402
from tests.helpers._mass_grid_structure import mass_grid_structure  # noqa: E402

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

WATER = 'PALEOS:H2O'
CORE_FRACTION = 0.325
M_MANTLE_ROW = (1.0 - CORE_FRACTION) * M_earth  # mantle mass of the row, before the growth [kg]
W_MELT = 0.02  # water mass fraction of the melt of the row [1]
P_SURF = 100.0  # surface pressure [bar]
CASES = [(0.05, 1.0), (0.5, 0.5), (1.0, 0.05), (1.0, 0.7)]  # growth and melt fraction [1]
LAYERS = [0.003, 0.006, 0.009, 0.012]  # mass share of a molten layer below the surface [1]
W_LAYER = 0.1  # water mass fraction of the melt of the thin layer [1]


def _config(growth):
    config = read_config_object(PROTEUS_ROOT / 'input' / 'dummy.toml')
    config.planet.mass_tot = 1.0 + growth
    config.interior_struct.module = 'zalmoxis'
    config.interior_struct.core_frac = CORE_FRACTION
    config.interior_struct.core_frac_mode = 'mass'
    config.interior_struct.zalmoxis.dry_mantle = False
    return config


def _mantle_temperature(phi, solidus, liquidus):
    """Temperature [K] at a mass share and pressure whose melt fraction has the mean ``phi``."""

    def temperature(share, P):
        x = phi + min(phi, 1.0 - phi) * (2.0 * share - 1.0)
        T_sol, T_liq = np.vectorize(solidus)(P), np.vectorize(liquidus)(P)
        return T_sol + x * (T_liq - T_sol) if phi < 1.0 else 1.1 * T_liq

    return temperature


def _molten_layer(share_melt, liquidus):
    """Temperature [K] of a solid mantle below a molten layer with the mass ``share_melt`` [1]."""

    def temperature(share, P):
        T_liq = np.vectorize(liquidus)(P)
        return np.where(share > 1.0 - share_melt, 1.1, 0.7) * T_liq

    return temperature


def _phase_masses(mesh, temperature, density, solidus, liquidus):
    """Melt and solid mass [kg] of a structure from an integration of dm/dr and dP/dr.

    It starts at the base of the mantle ``mesh`` and takes steps of at most 2 km, so it sees a
    melt layer that lies between 2 levels. ``temperature`` [K] is a function of the radius [m],
    ``density`` [kg/m^3] one of arrays of pressure [Pa] and temperature [K].
    """
    r, P, _, g, _ = mesh
    mass = g * r**2 / const_G

    def slopes(x, y):
        P_x, T = max(y[1], P[-1]), temperature(x)
        T_sol, T_liq = solidus(P_x), liquidus(P_x)
        melt = np.clip((T - T_sol) / (T_liq - T_sol), 0.0, 1.0)
        dm = 4.0 * np.pi * x**2 * density(np.array([P_x]), np.array([T]))[0]
        return [dm, -const_G * y[0] * dm / (4.0 * np.pi * x**4), melt * dm, (1.0 - melt) * dm]

    start = [mass[0], P[0], 0.0, 0.0]
    scale = [1e15, 1e3, 1e13, 1e13]
    path = solve_ivp(slopes, (r[0], r[-1]), start, max_step=2.0e3, rtol=1e-8, atol=scale)
    assert path.success
    # The same structure: its surface pressure and its mass
    assert path.y[1, -1] == pytest.approx(P[-1], abs=1e-5 * P[0])
    assert path.y[0, -1] == pytest.approx(mass[-1], rel=1e-4)
    return path.y[2, -1], path.y[3, -1]


def _solve_case(folder, monkeypatch, growth, phi, w_melt=W_MELT, layer=False):
    """Wet structure of the grown planet; returns the booked water and the held water [kg], and
    the water that the mass fractions of the row would give in the same melt. ``layer`` puts the
    melt in a layer below the surface."""
    from zalmoxis.mixing import calculate_mixed_density_batch, parse_layer_components

    config = _config(growth)
    struct = config.interior_struct.zalmoxis
    curves = zal.load_zalmoxis_solidus_liquidus_functions(struct.mantle_eos, config)
    materials, cache = zal.load_zalmoxis_material_dictionaries(), {}

    def density(eos, **wet):
        mix = parse_layer_components(eos)
        factors = dict.fromkeys(mix.components, struct.mushy_zone_factor)
        return lambda P, T: calculate_mixed_density_batch(
            P, T, mix, materials, *curves, cache, mushy_zone_factors=factors, **wet
        )

    booked = w_melt * phi * M_MANTLE_ROW
    row = {
        'P_surf': P_SURF,
        'M_mantle': M_MANTLE_ROW,
        'Phi_global': phi,
        'H2O_kg_liquid': booked,
        'H2O_kg_solid': 0.0,
    }
    # The temperature that is handed over belongs to the dry planet of the grown mass, and that
    # of a thin layer to the wet planet, as the water moves the surface by more than the layer
    mantle_eos, wet = struct.mantle_eos, {}
    if layer:
        wet = {'volatile_profile': zal.build_volatile_profile(row, mantle_eos)}
        mantle_eos = zal.extend_mantle_eos_with_volatiles(mantle_eos, wet['volatile_profile'])
    mass = (1.0 + growth) * M_earth
    start = mass_grid_structure(
        m_core=CORE_FRACTION * mass,
        m_mantle=(1.0 - CORE_FRACTION) * mass,
        surface_pressure=1.0e5 * P_SURF,
        core_density=density(struct.core_eos),
        mantle_density=density(mantle_eos, **wet),
        core_temperature=lambda P: np.full_like(P, 6000.0),
        mantle_temperature=(
            _molten_layer(phi, curves[1]) if layer else _mantle_temperature(phi, *curves)
        ),
    )

    def temperature(r):
        return float(np.interp(r, start['r'], start['T']))

    solves = []
    solve = zal.main

    def recorded(*args, **kwargs):
        solves.append((args[0]['layer_eos_config']['mantle'], kwargs['volatile_profile']))
        return solve(*args, **kwargs)

    monkeypatch.setattr(zal, 'main', recorded)
    monkeypatch.setattr(zal, '_density_cache', dict.fromkeys(zal._density_cache))
    (folder / 'data').mkdir(parents=True)
    zal.zalmoxis_solver(
        config,
        str(folder),
        row,
        num_spider_nodes=0,
        temperature_function=lambda r, P: temperature(r),
        temperature_arrays=(start['r'], start['T']),
    )
    monkeypatch.setattr(zal, 'main', solve)
    mesh = np.loadtxt(folder / 'data' / 'zalmoxis_output.dat', unpack=True)
    eos, profile = solves[-1]
    wet = density(eos, volatile_profile=profile)
    melt, solid = _phase_masses(mesh, temperature, wet, *curves)
    held = profile.w_liquid[WATER] * melt + profile.w_solid[WATER] * solid
    print(f'CASE {growth} {phi} solves {len(solves)} {held / booked} {w_melt * melt / booked}')
    return booked, held, w_melt * melt


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_grown_wet_structure_holds_the_booked_water(tmp_path, monkeypatch, validation_plot):
    """For 4 pairs of growth (5 to 100 %) and melt fraction (0.05 to 1) the water in the shells
    of the solved structure is the booked water within 1 %. The mass fractions of the row give
    the water of the grown melt instead, too much by at least 0.9 times the growth."""
    cases = [
        _solve_case(tmp_path / f'case_{i}', monkeypatch, *case) for i, case in enumerate(CASES)
    ]
    for (growth, _), (booked, held, row_fractions) in zip(CASES, cases):
        assert held == pytest.approx(booked, rel=HELD_RTOL)
        assert row_fractions / booked - 1.0 > 0.9 * growth

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4), layout='constrained')
        labels = [f'{g:.0%}\n{phi:g}' for g, phi in CASES]
        # Rounded, as the solved masses differ by up to 1e-4 between Linux and macOS
        row_ratio = [round(row / booked, 3) for booked, _, row in cases]
        held_ratio = [round(held / booked, 2) for booked, held, _ in cases]
        ax.plot(labels, row_ratio, 's', mfc='none', label='Row')
        ax.plot(labels, held_ratio, 'o', label='Structure')
        ax.axhspan(1.0 - HELD_RTOL, 1.0 + HELD_RTOL, alpha=0.3, label='Tolerance')
        ax.set_xlabel('Growth of the planet (top) and melt fraction (bottom)')
        ax.set_ylabel('Held water / booked water')
        ax.legend()
        return fig

    validation_plot(figure, 'interior_struct_held_water')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_melt_layer_thinner_than_a_cell_holds_the_booked_water(
    tmp_path, monkeypatch, validation_plot
):
    """A solid mantle below a molten layer with 0.3 to 1.2 % of its mass and 10 % water in the
    melt. The outer cell of each structure has more mass than the layer. The solved structure
    holds the booked water within 1 %; mass fractions from the melt at its levels alone, half of
    the outer cell, would miss it by more than 10 % at 1 thickness or more."""
    cases = [
        _solve_case(tmp_path / f'layer_{i}', monkeypatch, 0.0, share, W_LAYER, layer=True)
        for i, share in enumerate(LAYERS)
    ]
    from_levels = []
    for i, (booked, held, water) in enumerate(cases):
        r, _, rho, *_ = np.loadtxt(
            tmp_path / f'layer_{i}/data/zalmoxis_output.dat', unpack=True
        )
        cell = 2.0 / 3.0 * np.pi * (r[-1] ** 3 - r[-2] ** 3) * (rho[-1] + rho[-2])
        melt = water / W_LAYER
        assert melt / M_MANTLE_ROW == pytest.approx(LAYERS[i], rel=0.2)
        assert melt < cell
        assert held == pytest.approx(booked, rel=HELD_RTOL)
        from_levels.append(melt / (0.5 * cell))
    assert np.abs(np.array(from_levels) - 1.0).max() > 10.0 * HELD_RTOL

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4.4), layout='constrained')
        # Rounded, as the solved masses differ by up to 1e-4 between Linux and macOS
        percent = [100.0 * share for share in LAYERS]
        ax.axhspan(1.0 - HELD_RTOL, 1.0 + HELD_RTOL, alpha=0.3, label='Tolerance')
        ax.plot(percent, [round(h / b, 2) for b, h, _ in cases], 'o', label='Fine grid')
        ax.plot(
            percent, [round(x, 2) for x in from_levels], 's', mfc='none', label='Levels alone'
        )
        ax.set_xlabel('Mass share of the molten layer [%]')
        ax.set_ylabel('Held water / booked water')
        fig.legend(loc='outside upper center', ncols=3)
        return fig

    validation_plot(figure, 'interior_struct_held_water_layer')
