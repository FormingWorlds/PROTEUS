"""Independent hydrostatic structure on a mass grid, for comparison with Zalmoxis.

Solves dP/dm = -G m / (4 pi r^4) and d(r^3)/dm = 3 / (4 pi rho) by fixed-point iteration, with
the mass as the coordinate. Zalmoxis integrates dP/dr and dm/dr on radius from the centre
outwards, so the 2 solutions share the equation of state tables and nothing else.
"""

from __future__ import annotations

import numpy as np

from proteus.utils.constants import const_G


def _outward_volume(mass, density):
    """Volume [m3] between the first level and each level."""
    shells = np.diff(mass) * 0.5 * (1.0 / density[1:] + 1.0 / density[:-1])
    return np.concatenate(([0.0], np.cumsum(shells)))


def _inward_pressure(steps):
    """Pressure rise [Pa] from the last level down to each level."""
    return np.concatenate((np.cumsum(steps[::-1])[::-1], [0.0]))


def mass_grid_structure(
    m_core,
    m_mantle,
    surface_pressure,
    core_density,
    mantle_density,
    core_temperature,
    mantle_temperature,
):
    """Solve a 2-layer planet in hydrostatic balance.

    Parameters
    ----------
    m_core, m_mantle : float
        Mass of the core and of the mantle [kg].
    surface_pressure : float
        Pressure at the top of the mantle, below the atmosphere [Pa].
    core_density, mantle_density : callable
        Density [kg m-3] at arrays of pressure [Pa] and temperature [K].
    core_temperature : callable
        Core temperature [K] at pressure [Pa].
    mantle_temperature : callable
        Mantle temperature [K] at the mantle mass share (0 at the base) and pressure [Pa].

    Returns
    -------
    dict
        ``R_int``, ``R_core`` [m], ``P_cmb`` [Pa] and the mantle arrays ``share``, ``r``, ``P``,
        ``T``, ``rho``.
    """
    # Levels crowd towards the surface, where the pressure changes fastest per unit of mass
    share = 1.0 - np.concatenate(
        (np.linspace(1.0, 0.01, 200), np.geomspace(0.01, 1e-8, 200)[1:])
    )
    share = np.concatenate((share, [1.0]))
    m_c, m_m = m_core * np.linspace(0.0, 1.0, 200), m_core + m_mantle * share
    rho_c, rho_m = np.full(m_c.size, 1.2e4), np.full(m_m.size, 4.8e3)
    sphere, last = 4.0 * np.pi / 3.0, 0.0
    for _ in range(300):
        r_c = np.cbrt(_outward_volume(m_c, rho_c) / sphere)
        r = np.cbrt(r_c[-1] ** 3 + _outward_volume(m_m, rho_m) / sphere)
        weight = const_G * m_m / (4.0 * np.pi * r**4)
        P = surface_pressure + _inward_pressure(np.diff(m_m) * 0.5 * (weight[1:] + weight[:-1]))
        # dP = -rho g dr is regular at the centre, where r^-4 is not
        pull = rho_c * np.concatenate(([0.0], const_G * m_c[1:] / r_c[1:] ** 2))
        P_c = P[0] + _inward_pressure(np.diff(r_c) * 0.5 * (pull[1:] + pull[:-1]))
        T = mantle_temperature(share, P)
        rho_c = 0.5 * (rho_c + core_density(P_c, core_temperature(P_c)))
        rho_m = 0.5 * (rho_m + mantle_density(P, T))
        if abs(r[-1] / last - 1.0) < 1e-9 if last else False:
            break
        last = r[-1]
    else:
        raise RuntimeError('the mass-grid structure has no fixed point')
    return {
        'R_int': float(r[-1]),
        'R_core': float(r[0]),
        'P_cmb': float(P[0]),
        'share': share,
        'r': r,
        'P': P,
        'T': T,
        'rho': rho_m,
    }
