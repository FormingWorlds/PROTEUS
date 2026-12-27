"""Independent melt share of the cells below the surface, for comparison with ``melt_share``.

An adaptive ODE solver integrates the mass, the pressure and the melt mass from the surface down.
PROTEUS takes trapezoidal sums on a grid that it refines itself. The 2 share the density and the
melting curves and nothing else.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from proteus.utils.constants import const_G

R_SURF = 8.0e6  # radius of the surface [m]
M_SURF = 1.33e25  # mass below the surface [kg]
CELL = 5.4e4  # distance of the levels [m]


def melt_cells(P_surf, depths, T, density, curves):
    """3 levels of a planet with the temperatures ``T`` at ``depths`` below its surface.

    Parameters
    ----------
    P_surf : float
        Surface pressure [Pa].
    depths, T : array_like
        Depths [km], ascending, and temperature there [K], linear between them.
    density : callable
        Density [kg/m^3] from arrays of pressure [Pa] and temperature [K].
    curves : tuple of callable
        Solidus and liquidus temperature [K] at a pressure [Pa].

    Returns
    -------
    levels : tuple of numpy.ndarray
        Radius [m], ascending, enclosed mass [kg], pressure [Pa] and density [kg/m^3].
    temperature : callable
        Temperature [K] at a radius [m] and a pressure [Pa].
    knots : numpy.ndarray
        Radii [m] of the temperature profile.
    share : float
        Melt mass over the mass between the levels [1].
    """
    knots = R_SURF - 1.0e3 * np.array(depths)[::-1]

    def temperature(r, P):
        return np.interp(r, knots, T[::-1])

    def slopes(r, y):
        T_r = float(temperature(r, y[1]))
        solidus, liquidus = (float(curve(y[1])) for curve in curves)
        phi = min(max((T_r - solidus) / (liquidus - solidus), 0.0), 1.0)
        dm = 4.0 * np.pi * r**2 * float(density(np.array([y[1]]), np.array([T_r]))[0])
        return [dm, -const_G * y[0] * dm / (4.0 * np.pi * r**4), phi * dm]

    r = R_SURF - CELL * np.arange(3)
    # Steps of at most 50 m that stop at each kink of the temperature
    stops = np.unique(np.clip([*r, *knots], r[-1], R_SURF))[::-1]
    at = {R_SURF: np.array([M_SURF, P_surf, 0.0])}
    for a, b in zip(stops, stops[1:]):
        path = solve_ivp(
            slopes, (a, b), at[a], max_step=50.0, rtol=1e-9, atol=[1e14, 1.0, 1e11]
        )
        assert path.success, path.message
        at[b] = path.y[:, -1]
    mass, P, melt = np.array([at[x] for x in r[::-1]]).T
    r = r[::-1]
    share = (melt[-1] - melt[0]) / (mass[-1] - mass[0])
    return (r, mass, P, density(P, temperature(r, P))), temperature, knots, share
