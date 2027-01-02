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
from scipy.integrate import cumulative_trapezoid

from proteus.utils.constants import const_G

log = logging.getLogger('fwl.' + __name__)

# Scale heights per radius at the sonic point of an isothermal wind, r_s = G M / (2 p/rho).
# Gas farther out flows away and is not in hydrostatic balance.
SONIC_SCALE_HEIGHTS = 2.0
# d ln(gas mass) / d ln(r) at the top of the shell [1] above which it depends on where it ends.
# A shell of one temperature passes it below about 15 scale heights per ground radius.
EXTENDED_SLOPE = 0.01
# e-folds of pressure over which the gas continues above the column at its top temperature
_EFOLDS_ABOVE = 20.0
# Longest step of the integral in e-folds of pressure. The levels of the column are steps too.
_MAX_STEP = 0.01
# Repeats of the 2 integrals; each holds more of the pull and height of the gas below. Columns
# up to 250,000 bar with 2 to 100 scale heights per radius need at most 26 for 1e-7.
_REPEATS = 40


def shell_mass_factor(
    p: np.ndarray, p_over_rho: np.ndarray, r_int: float, gravity: float, r_max: float
) -> tuple[float, float]:
    """Mass of a hydrostatic gas shell over that of a flat layer of the same pressure.

    The shell ends at the sonic radius (``SONIC_SCALE_HEIGHTS``) or at ``r_max``, whichever is
    lower. The sonic radius is the first one above the lowest level that the planet alone holds,
    without any pull of the gas. Dense gas below that level, where p/rho is no sound speed, does
    not end the shell. The pull of the gas in the shell moves its sonic radius outward. The pressure
    left at the end counts as a flat layer, so the factor goes to 1 where the shell shrinks to the
    ground. The rotation of the planet is left out.

    Parameters
    ----------
    p : ndarray
        Pressure [Pa] from the ground upwards, decreasing.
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
        Mass factor c [1]; 1 without a shell, where no level lies below both ends.
    growth : float
        d ln(m) / d ln(r) of the gas mass m below the top [1], the share that it gains when the
        shell ends higher; infinite without a shell.
    """
    if not r_max > r_int:
        return 1.0, np.inf
    efolds = np.log(p[0] / p)
    x = np.union1d(efolds, np.arange(0.0, efolds[-1] + _EFOLDS_ABOVE, _MAX_STEP))
    scale_height = np.interp(x, efolds, p_over_rho) / (gravity * r_int)  # at r_int, over r_int
    flat = 4.0 * np.pi * const_G * p[0] / gravity**2  # flat gas mass over the planet mass
    inv_r_min = r_int / r_max

    def gas_per_efold(efold, gas_below, r_ratio):
        # Nothing above r_max acts on the gas below it
        return flat * np.exp(-efold) * np.maximum(r_ratio, inv_r_min) ** -4 / (1.0 + gas_below)

    gas = np.zeros_like(x)  # gas mass below each level over the planet mass
    for _ in range(_REPEATS):
        # r_int / r
        inv_r = 1.0 - cumulative_trapezoid(scale_height / (1.0 + gas), x, initial=0.0)
        gas = cumulative_trapezoid(gas_per_efold(x, gas, inv_r), x, initial=0.0)

    # Room to the 2 ends of the shell in inverse radii, negative outside
    hill_room = inv_r - inv_r_min
    alone = 1.0 - cumulative_trapezoid(scale_height, x, initial=0.0)  # r_int / r without gas
    enter, leave = _inside_both(alone - SONIC_SCALE_HEIGHTS * scale_height, hill_room)
    held = np.flatnonzero(enter <= leave)  # by the planet alone
    if held.size == 0:
        return 1.0, np.inf
    sonic_room = (1.0 + gas) * inv_r - SONIC_SCALE_HEIGHTS * scale_height
    leave = _inside_both(sonic_room, hill_room)[1]
    ends = np.flatnonzero(leave[held[0] :] < 1.0)
    top = held[0] + ends[0] if ends.size else x.size - 2  # the shell ends in this step
    x_top, gas_top, inv_r_top, scale_height_top = (
        a[top] + leave[top] * (a[top + 1] - a[top]) for a in (x, gas, inv_r, scale_height)
    )
    if gas_top <= 0.0:  # bound at the ground only
        return 1.0, np.inf
    r_over_h = (1.0 + gas_top) * inv_r_top / scale_height_top  # dx = r/H dln(r)
    growth = r_over_h * gas_per_efold(x_top, gas_top, inv_r_top) / gas_top
    return float(gas_top / flat + np.exp(-x_top) / (1.0 + gas_top)), float(growth)


def _inside_both(room: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shares [1] of each step at which both rooms start and stop to be >= 0 (:func:`_inside`)."""
    starts, stops = zip(_inside(room), _inside(other))
    return np.maximum(*starts), np.minimum(*stops)


def _inside(room: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shares [1] of each step between 2 levels at which ``room`` starts and stops to be >= 0.

    A step that is outside all the way starts after it stops.
    """
    below, above = room[:-1], room[1:]
    crossing = below / np.where(below == above, 1.0, below - above)
    enter = np.where(below >= 0.0, 0.0, np.where(above >= 0.0, crossing, 2.0))
    return enter, np.where(above >= 0.0, 1.0, np.where(below >= 0.0, crossing, -1.0))


def column_profile(
    atmos, p_surf: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Edges and cells of an AGNI column, ground first: pressure [Pa], temperature [K] and
    p/(rho T) [J kg-1 K-1]. Also the gas pressure on the ground [Pa]. None if they are no column
    under ``p_surf`` [Pa]."""
    # AGNI lists the ground last
    p_edge, t_edge = np.array(atmos.pl)[::-1], np.array(atmos.tmpl)[::-1]
    p_cell, t_cell = np.array(atmos.p)[::-1], np.array(atmos.tmp)[::-1]
    density = np.array(atmos.layer_ρ)[::-1]
    p_gas = float(atmos.p_boa)  # pressure on the ground without a condensed layer [Pa]
    # Each cell lies between its 2 edges
    p, temp = np.empty((2, p_edge.size + p_cell.size))
    p[::2], p[1::2] = p_edge, p_cell
    temp[::2], temp[1::2] = t_edge, t_cell
    state = np.concatenate([p, temp, density, [p_gas]])
    if not (
        np.all((state > 0.0) & (state < np.inf))
        and np.all(np.diff(p) < 0.0)
        and p_gas <= p_surf * (1.0 + 1e-6)
    ):
        return None
    # p/(rho T) [J kg-1 K-1] is known in the cells only; a dense gas raises it toward the ground
    x, r_specific = -np.log(p), p_cell / (density * t_cell)
    at_level = np.interp(x, x[1::2], r_specific)
    at_level[0] = r_specific[0] * (r_specific[0] / r_specific[1]) ** (
        (x[1] - x[0]) / (x[3] - x[1])
    )
    return p, temp, at_level, p_gas


def factor_with_ground_water(
    p: np.ndarray, p_over_rho: np.ndarray, hf_row: dict, gas_share: float
) -> tuple[float, float]:
    """Mass factor c of the gas and the flat water layer below it, and its growth at the top [1].

    ``p`` [Pa] and ``p_over_rho`` [J kg-1] are those of :func:`shell_mass_factor`, and
    ``gas_share`` is the share of the surface pressure that the gas carries [1]. The row gives
    ``R_int``, ``hill_radius`` [m] and ``gravity`` [m s-2].
    """
    planet = (float(hf_row[key]) for key in ('R_int', 'gravity', 'hill_radius'))
    c_gas, growth = shell_mass_factor(p, p_over_rho, *planet)
    factor = 1.0 + (c_gas - 1.0) * gas_share
    # d ln(factor) / d ln(r), from dfactor = gas_share * dc_gas
    return factor, growth * c_gas * gas_share / factor


def agni_mass_factor(atmos, hf_row: dict, *, solved: bool = True) -> tuple[float, float] | None:
    """Values of ``atm_mass_factor`` and ``atm_extended`` for an AGNI column.

    The gas mass follows from the pressure, temperature and density of the column, not from
    the gravity and layer masses that AGNI stores: those hold the rotation, and a lower limit
    of the gravity where a layer is not bound. A water layer that AGNI condenses lies on the
    ground, where it is flat, so only the share ``p_boa / P_surf`` of the pressure gets the
    factor of the gas.

    The flag marks a factor that grows by more than ``EXTENDED_SLOPE`` per e-fold of the radius
    at the top. It changes nothing in the run: a warning says when it goes on.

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
        column that is not solved, is transparent or holds a value that is no state of a gas:
        the row then keeps the last values, and the gas does not cross the pressure limit of
        the transparent solver at each step.
    """
    if not float(hf_row['P_surf']) > 0.0:
        return 1.0, 0.0
    if not solved or bool(atmos.transparent):
        return None
    p_surf = float(hf_row['P_surf']) * 1e5  # bar -> Pa
    column = column_profile(atmos, p_surf)
    if column is None:
        log.warning(
            'The AGNI column has a pressure, temperature or density that is not positive and '
            'finite, or pressures out of order: mass factor kept'
        )
        return None
    p, temp, r_specific, p_gas = column
    factor, growth = factor_with_ground_water(p, temp * r_specific, hf_row, p_gas / p_surf)
    extended = growth > EXTENDED_SLOPE
    if extended and not hf_row.get('atm_extended', 0.0) and np.isinf(growth):
        log.warning(
            'The atmosphere is so extended that no level lies below the sonic and the Hill '
            'radius: its mass is that of a flat layer',
        )
    elif extended and not hf_row.get('atm_extended', 0.0):
        log.warning(
            'The atmosphere is so extended that its mass depends on where it ends, the sonic or '
            'the Hill radius (mass factor %.3f, %.1f %% more gas for a radius 10 %% larger)',
            factor,
            10.0 * growth,
        )
    return factor, float(extended)
