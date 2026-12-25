"""Slow test: the dissolved water that a wet Zalmoxis structure holds, on real solves.

Source: ``proteus.interior_struct.held_volatiles`` through ``zalmoxis_solver``. The row books the
water of a planet of 1 Earth mass; the structure is solved for a heavier planet, as at a giant
impact, with a melt fraction that rises from the base to the top of the mantle.

Contract clauses checked:
  - the water mass, integrated over the shells of the structure, is the booked mass within 1 %
  - the mass fractions of the row would miss the booked mass by more than the growth
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip('zalmoxis')
from helpers import PROTEUS_ROOT  # noqa: E402

from proteus.config import read_config_object  # noqa: E402
from proteus.interior_struct import zalmoxis as zal  # noqa: E402
from proteus.interior_struct.held_volatiles import HELD_RTOL  # noqa: E402
from proteus.utils.constants import M_earth  # noqa: E402
from tests.helpers._mass_grid_structure import mass_grid_structure  # noqa: E402

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

WATER = 'PALEOS:H2O'
CORE_FRACTION = 0.325
M_MANTLE_ROW = (1.0 - CORE_FRACTION) * M_earth  # mantle mass of the row, before the growth [kg]
W_MELT = 0.02  # water mass fraction of the melt of the row [1]
P_SURF = 100.0  # surface pressure [bar]
CASES = [(0.05, 1.0), (0.5, 0.5), (1.0, 0.05), (1.0, 0.7)]  # growth and melt fraction [1]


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


def _held_water(mesh, w_melt, w_solid, solidus, liquidus):
    """Water [kg] in the mantle ``mesh``: the integral of ``4 pi r^2 rho w`` over radius."""
    r, P, rho, _, T = mesh
    T_sol, T_liq = np.vectorize(solidus)(P), np.vectorize(liquidus)(P)
    x = np.clip((T - T_sol) / (T_liq - T_sol), 0.0, 1.0)
    return np.trapezoid(4.0 * np.pi * r**2 * rho * (x * w_melt + (1.0 - x) * w_solid), r)


def _solve_case(folder, monkeypatch, growth, phi):
    """Wet structure of the grown planet; returns the booked water and the held water [kg], and
    the water that the mass fractions of the row would give on the same shells."""
    from zalmoxis.mixing import calculate_mixed_density_batch, parse_layer_components

    config = _config(growth)
    struct = config.interior_struct.zalmoxis
    curves = zal.load_zalmoxis_solidus_liquidus_functions(struct.mantle_eos, config)
    materials, cache = zal.load_zalmoxis_material_dictionaries(), {}

    def density(eos):
        mix = parse_layer_components(eos)
        factors = dict.fromkeys(mix.components, struct.mushy_zone_factor)
        return lambda P, T: calculate_mixed_density_batch(
            P, T, mix, materials, *curves, cache, mushy_zone_factors=factors
        )

    # The temperature that is handed over belongs to the dry planet of the grown mass
    mass = (1.0 + growth) * M_earth
    dry = mass_grid_structure(
        m_core=CORE_FRACTION * mass,
        m_mantle=(1.0 - CORE_FRACTION) * mass,
        surface_pressure=1.0e5 * P_SURF,
        core_density=density(struct.core_eos),
        mantle_density=density(struct.mantle_eos),
        core_temperature=lambda P: np.full_like(P, 6000.0),
        mantle_temperature=_mantle_temperature(phi, *curves),
    )
    profiles = []
    solve = zal.main

    def recorded(*args, **kwargs):
        profiles.append(kwargs['volatile_profile'])
        return solve(*args, **kwargs)

    monkeypatch.setattr(zal, 'main', recorded)
    monkeypatch.setattr(zal, '_density_cache', dict.fromkeys(zal._density_cache))
    (folder / 'data').mkdir(parents=True)
    booked = W_MELT * phi * M_MANTLE_ROW
    row = {
        'P_surf': P_SURF,
        'M_mantle': M_MANTLE_ROW,
        'Phi_global': phi,
        'H2O_kg_liquid': booked,
        'H2O_kg_solid': 0.0,
    }
    zal.zalmoxis_solver(
        config,
        str(folder),
        row,
        num_spider_nodes=0,
        temperature_function=lambda r, P: float(np.interp(r, dry['r'], dry['T'])),
        temperature_arrays=(dry['r'], dry['T']),
    )
    monkeypatch.setattr(zal, 'main', solve)
    mesh = np.loadtxt(folder / 'data' / 'zalmoxis_output.dat', unpack=True)
    w_melt, w_solid = profiles[-1].w_liquid[WATER], profiles[-1].w_solid[WATER]
    held = _held_water(mesh, w_melt, w_solid, *curves)
    row_fractions = _held_water(mesh, W_MELT, 0.0, *curves)
    print(
        f'CASE {growth} {phi} solves {len(profiles)} {held / booked} {row_fractions / booked}'
    )
    return booked, held, row_fractions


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
