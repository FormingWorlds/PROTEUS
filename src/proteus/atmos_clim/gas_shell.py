"""Gas mass that an extended atmosphere holds, relative to a flat layer.

The outgassing codes turn a surface pressure into a gas mass with one area and one
gravity, ``M = 4 pi R^2 p_s / g``. In hydrostatic balance a shell between the ground and
its top holds ``c`` times that mass,

    c = int (r/R)^4 M_int / (M_int + m) dp / p_s,
    d(1/r) = (p/rho) d ln p / (G (M_int + m)),

with ``m`` [kg] the gas mass below the level and ``M_int = gravity R^2 / G`` [kg] the mass
under the ground. Both equations follow from ``dm = 4 pi r^2 rho dr`` and
``dp/dr = -rho G (M_int + m) / r^2``. ``c`` is above 1 where the area grows and the gravity
falls with height, and below 1 for a heavy, compact gas that adds to the gravity.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.integrate import solve_ivp

from proteus.utils.constants import const_G

log = logging.getLogger('fwl.' + __name__)

# A level is bound while its radius is at least this many pressure scale heights. Above it the
# mass per e-fold of pressure, which goes as r^4 p, grows with height.
BOUND_SCALE_HEIGHTS = 4.0
# d ln(c) / d ln(r) at the top of the shell [1] above which c depends on where the shell ends.
# A shell of one temperature passes it below about 15 scale heights per ground radius.
EXTENDED_SLOPE = 0.01
# A flagged column keeps its flag down to this share of the limit. The flag changes the
# pressure, and the pressure the slope: by a factor up to 1.5 for an Earth under 200,000 bar.
EXTENDED_HOLD = 0.5
# e-folds of pressure over which the gas continues above the column at its top temperature
_EFOLDS_ABOVE = 20.0
# Longest step of the integral in e-folds of pressure; AGNI levels are about 0.1 to 1 apart
_MAX_STEP = 0.05


def shell_mass_factor(
    p: np.ndarray,
    p_over_rho: np.ndarray,
    r_int: float,
    gravity: float,
    r_max: float,
    *,
    was_extended: bool = False,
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
    was_extended : bool
        Flag of the column before; it stays on down to ``EXTENDED_HOLD`` of the limit.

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
    scale_height = p_over_rho / (gravity * r_int)  # at r_int, over r_int
    flat = 4.0 * np.pi * const_G * p[0] / gravity**2  # flat gas mass over the planet mass

    def slope(x, state):
        inv_r, gas = state  # r_int / r, and the gas mass below over the planet mass
        enclosed = 1.0 + gas  # mass inside the level over the planet mass
        d_inv_r = -np.interp(x, efolds, scale_height) / enclosed
        return d_inv_r, flat * np.exp(-x) / (inv_r**4 * enclosed)

    def at_r_max(_, state):
        return state[0] - r_int / r_max

    at_r_max.terminal = True
    span = (0.0, efolds[-1] + _EFOLDS_ABOVE)
    path = solve_ivp(
        slope, span, (1.0, 0.0), events=at_r_max, rtol=1e-8, atol=1e-12, max_step=_MAX_STEP
    )
    inv_r, gas = path.y
    # Radius over the scale height there
    r_over_h = (1.0 + gas) * inv_r / np.interp(path.t, efolds, scale_height)
    bound = np.flatnonzero(r_over_h >= BOUND_SCALE_HEIGHTS)
    if bound.size == 0:
        return 1.0, True
    steps = np.array([path.t, inv_r, gas, r_over_h])[:, bound[-1] :][:, :2]
    end = steps[:, 0]
    if steps.shape[1] == 2:  # the shell ends between two steps, at BOUND_SCALE_HEIGHTS
        part = (end[3] - BOUND_SCALE_HEIGHTS) / (end[3] - steps[3, 1])
        end = end + part * (steps[:, 1] - end)
    x, inv_r, gas, r_over_h = end
    if gas == 0.0:  # bound at the ground only
        return 1.0, True
    growth = r_over_h * slope(x, (inv_r, gas))[1] / gas  # d ln(gas) / d ln(r)
    limit = EXTENDED_SLOPE * (EXTENDED_HOLD if was_extended else 1.0)
    return float(gas / flat), bool(growth > limit)


def agni_mass_factor(atmos, hf_row: dict, *, solved: bool = True) -> tuple[float, float] | None:
    """Values of ``atm_mass_factor`` and ``atm_extended`` for an AGNI column.

    The gas mass follows from the pressure, temperature and density of the column, not from
    the gravity and layer masses that AGNI stores: those hold the rotation, and a lower limit
    of the gravity where a layer is not bound. A water layer that AGNI condenses lies on the
    ground, where it is flat, so only the share ``p_boa / P_surf`` of the pressure gets the
    factor of the gas.

    Parameters
    ----------
    atmos : AGNI.atmosphere.Atmos_t
        Atmosphere struct after the solve (pressures in Pa, ground last).
    hf_row : dict
        Helpfile row; read for ``P_surf`` [bar], ``R_int``, ``hill_radius`` [m],
        ``gravity`` [m s-2] and the flag ``atm_extended`` of the last column.
    solved : bool
        Whether the column converged and can set the energy balance.

    Returns
    -------
    tuple of float or None
        The mass factor c and the flag, 1.0 or 0.0; the factor is 1 without gas. None for a
        column that is not solved, is transparent or has a density that is not positive: the
        row then keeps the last values, and the gas does not cross the pressure limit of the
        transparent solver at each step.
    """
    if not float(hf_row['P_surf']) > 0.0:
        return 1.0, 0.0
    if not solved or bool(atmos.transparent):
        return None

    # AGNI lists the ground last; the density, so R_gas/mu, is known in the cells only
    p_cell, t_cell = np.array(atmos.p)[::-1], np.array(atmos.tmp)[::-1]
    density = np.array(atmos.layer_ρ)[::-1]
    if not np.all((density > 0.0) & np.isfinite(density)):
        log.warning('The AGNI column has a density that is not positive: mass factor kept')
        return None
    r_specific = p_cell / (density * t_cell)  # R_gas/mu [J kg-1 K-1]
    p = np.concatenate([np.array(atmos.pl)[::-1], p_cell])
    order = np.argsort(-p, kind='stable')  # edges and cells in one profile, ground first
    p = p[order]
    temp = np.concatenate([np.array(atmos.tmpl)[::-1], t_cell])[order]
    p_over_rho = temp * np.interp(-np.log(p), -np.log(p_cell), r_specific)

    was_extended = float(hf_row.get('atm_extended', 0.0)) != 0.0
    factor, extended = shell_mass_factor(
        p,
        p_over_rho,
        float(hf_row['R_int']),
        float(hf_row['gravity']),
        float(hf_row['hill_radius']),
        was_extended=was_extended,
    )
    gas_share = float(atmos.p_boa) / (float(hf_row['P_surf']) * 1e5)
    factor = 1.0 + (factor - 1.0) * gas_share
    if extended and not was_extended:
        log.warning(
            'The atmosphere is so extended that its mass depends on where it ends '
            '(mass factor %.3f)',
            factor,
        )
    return factor, float(extended)
