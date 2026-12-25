"""Gas mass that an extended atmosphere holds, relative to a flat layer.

The outgassing codes turn a surface pressure into a gas mass with one area and one
gravity, ``M = 4 pi R^2 p_s / g``. In hydrostatic balance a shell between the ground and
its top holds ``c`` times that mass,

    c = int (r/R)^4 M_int / (M_int + m) dp / p_s,
    d(1/r) = (p/rho) d ln p / (G (M_int + m)),

with ``m`` [kg] the gas mass below the level. ``c`` is above 1 where the area grows and the
gravity falls with height, and below 1 for a heavy, compact gas that adds to the gravity.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.integrate import solve_ivp

from proteus.utils.constants import const_G

log = logging.getLogger('fwl.' + __name__)

# A level is bound while its radius is at least this many pressure scale heights: above it a
# static shell gains mass with height.
BOUND_SCALE_HEIGHTS = 4.0
# d ln(c) / d ln(r) at the top of the shell [1] above which c depends on where the shell ends.
# A shell of one temperature passes it below about 15 scale heights per ground radius.
EXTENDED_SLOPE = 0.01
# e-folds of pressure over which the gas continues above the column at its top temperature
_EFOLDS_ABOVE = 20.0


def shell_mass_factor(
    p: np.ndarray, p_over_rho: np.ndarray, r_int: float, gravity: float, r_max: float
) -> tuple[float, bool]:
    """Mass of a hydrostatic gas shell over that of a flat layer of the same pressure.

    The shell ends at its outermost bound level (``BOUND_SCALE_HEIGHTS``) or at ``r_max``,
    whichever is lower. The rotation of the planet is left out.

    Parameters
    ----------
    p : ndarray
        Pressure [Pa] from the ground upwards, strictly decreasing.
    p_over_rho : ndarray
        Pressure over mass density [J kg-1] at ``p``; ``R_gas T / mu`` for an ideal gas.
    r_int : float
        Radius of the ground [m].
    gravity : float
        Gravity at the ground without the gas above it [m s-2].
    r_max : float
        Largest radius of the shell, the Hill radius [m].

    Returns
    -------
    factor : float
        Mass factor c [1]; 1 when no level is bound.
    extended : bool
        True when c depends on where the shell ends, or when no level is bound.
    """
    if not r_max > r_int:
        return 1.0, True
    efolds = np.log(p[0] / p)
    height = p_over_rho / (gravity * r_int)  # scale height at r_int over r_int
    flat = 4.0 * np.pi * const_G * p[0] / gravity**2  # flat gas mass over the planet mass

    def slope(x, state):
        inv_r, gas = state  # r_int / r, and the gas mass below over the planet mass
        grav = 1.0 + gas
        return -np.interp(x, efolds, height) / grav, flat * np.exp(-x) / (inv_r**4 * grav)

    def at_r_max(_, state):
        return state[0] - r_int / r_max

    at_r_max.terminal = True
    span = (0.0, efolds[-1] + _EFOLDS_ABOVE)
    path = solve_ivp(
        slope, span, (1.0, 0.0), events=at_r_max, rtol=1e-8, atol=1e-12, max_step=0.25
    )
    inv_r, gas = path.y
    # Radius in scale heights, and d ln(gas) / d ln(r)
    scale_heights = (1.0 + gas) * inv_r / np.interp(path.t, efolds, height)
    with np.errstate(divide='ignore'):
        growth = scale_heights * slope(path.t, path.y)[1] / gas

    bound = np.flatnonzero(scale_heights >= BOUND_SCALE_HEIGHTS)
    if bound.size == 0:
        return 1.0, True
    top = bound[-1]
    if top == inv_r.size - 1:
        return float(gas[top] / flat), bool(growth[top] > EXTENDED_SLOPE)
    # The shell ends between two steps, where the radius is BOUND_SCALE_HEIGHTS scale heights
    part = (scale_heights[top] - BOUND_SCALE_HEIGHTS) / (
        scale_heights[top] - scale_heights[top + 1]
    )
    at_top = [a[top] + part * (a[top + 1] - a[top]) for a in (gas, growth)]
    return float(at_top[0] / flat), bool(at_top[1] > EXTENDED_SLOPE)


def agni_mass_factor(atmos, hf_row: dict) -> tuple[float, float] | None:
    """Values of ``atm_mass_factor`` and ``atm_mass_extended`` for a solved AGNI column.

    The gas mass follows from the pressure, temperature and density of the column, not from
    the gravity and layer masses that AGNI stores: those hold the rotation, and a lower limit
    of the gravity where a layer is not bound. A water layer that AGNI condenses lies on the
    ground, where it is flat, so only the share ``p_boa / P_surf`` of the pressure gets the
    factor of the gas.

    Parameters
    ----------
    atmos : AGNI.atmosphere.Atmos_t
        Solved atmosphere struct (pressures in Pa, ground last).
    hf_row : dict
        Helpfile row; read for ``P_surf`` [bar], ``R_int``, ``hill_radius`` [m] and
        ``gravity`` [m s-2].

    Returns
    -------
    tuple of float or None
        The mass factor c and the flag, 1.0 or 0.0. None for a transparent column with gas:
        the row then keeps the last values, and the gas does not cross the pressure limit of
        the transparent solver at each step.
    """
    if bool(atmos.transparent):
        return None if float(hf_row['P_surf']) > 0.0 else (1.0, 0.0)

    ground_up = slice(None, None, -1)
    centre, edge = np.array(atmos.p)[ground_up], np.array(atmos.pl)[ground_up]
    temp, temp_edge = np.array(atmos.tmp)[ground_up], np.array(atmos.tmpl)[ground_up]
    gas_constant = centre / (np.array(atmos.layer_ρ)[ground_up] * temp)  # [J kg-1 K-1]
    order = np.argsort(-np.concatenate([edge, centre]), kind='stable')
    p = np.concatenate([edge, centre])[order]
    temp = np.concatenate([temp_edge, temp])[order]
    p_over_rho = temp * np.interp(-np.log(p), -np.log(centre), gas_constant)

    factor, extended = shell_mass_factor(
        p,
        p_over_rho,
        float(hf_row['R_int']),
        float(hf_row['gravity']),
        float(hf_row['hill_radius']),
    )
    gas_share = float(atmos.p_boa) / (float(hf_row['P_surf']) * 1e5)
    factor = 1.0 + (factor - 1.0) * gas_share
    if extended:
        log.warning(
            'The atmosphere is so extended that its mass depends on where it ends '
            '(mass factor %.3f)',
            factor,
        )
    return factor, float(extended)
