"""Slow test: the dissolved water that a wet Zalmoxis structure holds, on real solves.

Source: ``proteus.interior_struct.held_volatiles`` through ``zalmoxis_solver``. The row books the
water of a planet of 1 Earth mass; the structure is solved for a heavier planet, as at a giant
impact, with a melt fraction that rises from the base to the top of the mantle. A second set has
the melt in a layer below the surface that is thinner than a cell of the structure. A third
set has the melt share alone, without a structure solve, for thin melting fronts.

Contract clauses checked:
  - the water mass of the solved structure, from an integration of its own with steps of at most
    2 km, is the booked mass within 1 %
  - the mass fractions of the row would miss the booked mass by at least 0.9 times the growth
  - the melt share of a thin front is that of a separate integration within 0.2 %
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

pytest.importorskip('zalmoxis')
from helpers import PROTEUS_ROOT  # noqa: E402

from proteus.config import read_config_object  # noqa: E402
from proteus.interior_struct import zalmoxis as zal  # noqa: E402
from proteus.interior_struct.held_volatiles import HELD_RTOL, melt_share  # noqa: E402
from proteus.utils.constants import M_earth, const_G  # noqa: E402
from tests.helpers._mass_grid_structure import mass_grid_structure  # noqa: E402
from tests.helpers._melt_cells import melt_cells  # noqa: E402

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

WATER = 'PALEOS:H2O'
CORE_FRACTION = 0.325
M_MANTLE_ROW = (1.0 - CORE_FRACTION) * M_earth  # mantle mass of the row, before the growth [kg]
W_MELT = 0.02  # water mass fraction of the melt of the row [1]
P_SURF = 100.0  # surface pressure [bar]
CASES = [(0.05, 1.0), (0.5, 0.5), (1.0, 0.05), (1.0, 0.7)]  # growth and melt fraction [1]
LAYERS = [12.0, 20.0, 28.0]  # thickness of a molten layer below the surface [km]
W_LAYER = 0.1  # water mass fraction of the melt of the thin layer, about [1]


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


def _wet_density(config, eos, profile=None):
    """Density [kg/m^3] of a mixture ``eos`` from arrays of pressure [Pa] and temperature [K]."""
    from zalmoxis.mixing import calculate_mixed_density_batch, parse_layer_components

    struct = config.interior_struct.zalmoxis
    curves = zal.load_zalmoxis_solidus_liquidus_functions(struct.mantle_eos, config)
    mix, tables, cache = (
        parse_layer_components(eos),
        zal.load_zalmoxis_material_dictionaries(),
        {},
    )
    factors = dict.fromkeys(mix.components, struct.mushy_zone_factor)
    return lambda P, T: calculate_mixed_density_batch(
        P, T, mix, tables, *curves, cache, mushy_zone_factors=factors, volatile_profile=profile
    )


def _start_planet(config, mantle_temperature):
    """Dry planet of the mass of ``config`` from a solver of its own, in ``mass_grid_structure``."""
    struct, mass = config.interior_struct.zalmoxis, config.planet.mass_tot * M_earth
    return mass_grid_structure(
        m_core=CORE_FRACTION * mass,
        m_mantle=(1.0 - CORE_FRACTION) * mass,
        surface_pressure=1.0e5 * P_SURF,
        core_density=_wet_density(config, struct.core_eos),
        mantle_density=_wet_density(config, struct.mantle_eos),
        core_temperature=lambda P: np.full_like(P, 6000.0),
        mantle_temperature=mantle_temperature,
    )


def _solve(folder, monkeypatch, config, booked, phi, arrays, function):
    """Wet structure with ``booked`` kg of water in the melt of the row, with the temperature
    ``arrays`` (radius [m], temperature [K]) and the temperature ``function`` of the pressure.
    Returns the structure file, the melt and solid mass [kg] and the water in each of them [kg]."""
    solves = []
    solve = zal.main

    def recorded(*args, **kwargs):
        solves.append((args[0]['layer_eos_config']['mantle'], kwargs['volatile_profile']))
        return solve(*args, **kwargs)

    row = {'P_surf': P_SURF, 'M_mantle': M_MANTLE_ROW, 'Phi_global': phi}
    row |= {'H2O_kg_liquid': booked, 'H2O_kg_solid': 0.0}
    with monkeypatch.context() as patch:
        patch.setattr(zal, 'main', recorded)
        zal.zalmoxis_solver(
            config,
            str(folder),
            row,
            num_spider_nodes=0,
            temperature_function=function,
            temperature_arrays=arrays,
        )
    mesh = np.loadtxt(folder / 'data' / 'zalmoxis_output.dat', unpack=True)
    eos, profile = solves[-1]
    curves = zal.load_zalmoxis_solidus_liquidus_functions(
        config.interior_struct.zalmoxis.mantle_eos, config
    )
    phases = _phase_masses(
        mesh,
        lambda r: float(np.interp(r, *arrays)),
        _wet_density(config, eos, profile),
        *curves,
    )
    water = [profile.w_liquid[WATER] * phases[0], profile.w_solid[WATER] * phases[1]]
    print(f'CASE {folder.name} solves {len(solves)} R {mesh[0, -1]} held {sum(water) / booked}')
    return mesh, phases, water


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Function that gives a run folder with an empty density cache."""

    def new(name):
        monkeypatch.setattr(zal, '_density_cache', dict.fromkeys(zal._density_cache))
        (tmp_path / name / 'data').mkdir(parents=True)
        return tmp_path / name

    return new


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_grown_wet_structure_holds_the_booked_water(folder, monkeypatch, validation_plot):
    """For 4 pairs of growth (5 to 100 %) and melt fraction (0.05 to 1) the water in the mantle
    of the solved structure is the booked water within 1 %. The mass fractions of the row give
    the water of the grown melt instead, too much by at least 0.9 times the growth."""
    cases = []
    for growth, phi in CASES:
        config = _config(growth)
        mantle_eos = config.interior_struct.zalmoxis.mantle_eos
        curves = zal.load_zalmoxis_solidus_liquidus_functions(mantle_eos, config)
        start = _start_planet(config, _mantle_temperature(phi, *curves))
        booked, arrays = W_MELT * phi * M_MANTLE_ROW, (start['r'], start['T'])
        _, (melt, _), water = _solve(
            folder(f'{growth}_{phi}'),
            monkeypatch,
            config,
            booked,
            phi,
            arrays,
            lambda r, P: float(np.interp(r, *arrays)),
        )
        cases.append((booked, sum(water), W_MELT * melt))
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
    folder, monkeypatch, validation_plot
):
    """A solid mantle below a molten layer that grows from 12 to 28 km in 3 updates, thinner than
    the outer cell, with about 10 % water in the melt. Each update takes the temperature at the
    radii and pressures of the last structure, as in a run. An update before them gives the first
    radii and pressures. The solved structure holds the booked water within 1 %; mass fractions
    from the melt at its levels alone would miss it by more than 10 %. The temperature function is
    solid everywhere: Zalmoxis takes the arrays."""
    from zalmoxis.mixing import compute_melt_fraction

    config = _config(0.0)
    curves = zal.load_zalmoxis_solidus_liquidus_functions(
        config.interior_struct.zalmoxis.mantle_eos, config
    )

    def cold(P):
        return 0.7 * np.vectorize(curves[1])(P)

    start = _start_planet(config, lambda share, P: cold(P))
    run, r, P, held, from_levels = folder('layers'), start['r'], start['P'], [], []
    for update, km in enumerate([LAYERS[0], *LAYERS]):
        booked = W_LAYER * 2500.0 * 4.0 * np.pi * r[-1] ** 2 * 1.0e3 * km  # melt of 2500 kg/m^3
        base = r[-1] - 1.0e3 * km
        x = np.sort(np.concatenate([np.linspace(r[0], r[-1], 2000), [base, base + 1.0]]))
        T = cold(np.interp(x, r, P)) * np.where(x > base, 1.1 / 0.7, 1.0)
        share = booked / W_LAYER / M_MANTLE_ROW
        mesh, (melt, _), water = _solve(
            run, monkeypatch, config, booked, share, (x, T), lambda r, P: float(cold(P))
        )
        r, P, _, g, _ = mesh
        if update == 0:  # the planet of _start_planet is larger by more than the layer
            continue
        cells = np.diff(g * r**2 / const_G)
        assert 0.0 < melt < cells[-1]
        assert sum(water) == pytest.approx(booked, rel=HELD_RTOL)
        assert water[1] < HELD_RTOL * booked
        held.append(sum(water) / booked)
        phi = [compute_melt_fraction(p, t, *curves) for p, t in zip(P, np.interp(r, x, T))]
        from_levels.append(melt / np.dot(0.5 * np.add(phi[1:], phi[:-1]), cells))
    assert np.abs(np.array(from_levels) - 1.0).max() > 10.0 * HELD_RTOL

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4.4), layout='constrained')
        # Rounded, as the solved masses differ by up to 1e-4 between Linux and macOS
        ax.axhspan(1.0 - HELD_RTOL, 1.0 + HELD_RTOL, alpha=0.3, label='Tolerance')
        ax.plot(LAYERS, [round(h, 2) for h in held], 'o', label='Fine grid')
        ax.plot(
            LAYERS, [round(x, 2) for x in from_levels], 's', mfc='none', label='Levels alone'
        )
        ax.set_xlabel('Thickness of the molten layer [km]')
        ax.set_ylabel('Held water / booked water')
        fig.legend(loc='outside upper center', ncols=3)
        return fig

    validation_plot(figure, 'interior_struct_held_water_layer')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_melt_share_of_a_thin_front_is_that_of_a_separate_integration(validation_plot):
    """Molten rock with 10 % water above solid rock, on the PALEOS tables. The front between them
    is 2 km thick, at 0 to 60 km depth, below levels 54 km apart. The melt share is within 0.2 %
    of a separate integration; the mean over the levels is off by more than 50 % down to 20 km."""
    from zalmoxis.mixing import compute_melt_fraction

    config = _config(0.0)
    mantle_eos = config.interior_struct.zalmoxis.mantle_eos
    curves = zal.load_zalmoxis_solidus_liquidus_functions(mantle_eos, config)
    row = {'M_mantle': M_MANTLE_ROW, 'Phi_global': 0.01, 'H2O_kg_solid': 0.0}
    row['H2O_kg_liquid'] = W_LAYER * 0.01 * M_MANTLE_ROW
    profile = zal.build_volatile_profile(row, mantle_eos)
    assert profile.w_liquid[WATER] == pytest.approx(W_LAYER, rel=1e-12)
    eos = zal.extend_mantle_eos_with_volatiles(mantle_eos, profile)
    density = _wet_density(config, eos, profile)

    depths = np.array([0.0, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 53.0, 60.0])  # km
    expected, shares, from_levels = [], [], []
    for depth in depths:
        front = [depth, depth + 2.0], [2150.0, 1400.0]
        levels, temperature, knots, share = melt_cells(1.0e5 * P_SURF, *front, density, curves)
        r, mass, P, _ = levels
        expected.append(share)
        shares.append(melt_share(levels, curves, temperature, knots, density))
        phi = [compute_melt_fraction(p, t, *curves) for p, t in zip(P, temperature(r, P))]
        from_levels.append(np.average(0.5 * np.add(phi[1:], phi[:-1]), weights=np.diff(mass)))
    assert np.array(shares) == pytest.approx(np.array(expected), rel=2e-3)
    assert np.abs(np.array(from_levels) / expected - 1.0)[depths <= 20.0].min() > 0.5

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4.4), layout='constrained')
        for values, style, label in (
            (expected, '-', 'Separate integration'),
            (shares, 'o', 'Fine grid'),
            (from_levels, '--', 'Mean over the levels'),
        ):
            ax.plot(depths, [round(100.0 * x, 2) for x in values], style, label=label)
        ax.set_xlabel('Depth of the top of the melting front [km]')
        ax.set_ylabel('Melt share [%]')
        fig.legend(loc='outside upper center', ncols=2)
        return fig

    validation_plot(figure, 'interior_struct_melt_front')
