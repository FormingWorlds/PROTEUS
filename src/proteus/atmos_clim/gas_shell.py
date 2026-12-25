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

# A level is bound while its radius is at least this many pressure scale heights. Above it the
# mass per e-fold of pressure, which goes as r^4 p, grows with height.
BOUND_SCALE_HEIGHTS = 4.0
# d ln(c) / d ln(r) at the top of the shell [1] above which c depends on where the shell ends.
# A shell of one temperature passes it below about 15 scale heights per ground radius.
EXTENDED_SLOPE = 0.01
# The flag goes off only below this share of the limit, at the pressure that the row then gets.
# With 1/2, a few convective columns of 4.6 scale heights per radius swing in and out.
EXTENDED_HOLD = 0.25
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

    The shell ends at its outermost bound level (``BOUND_SCALE_HEIGHTS``) or at ``r_max``,
    whichever is lower. The rotation of the planet is left out.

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
        Mass factor c [1]; 1 when no level is bound.
    growth : float
        d ln(c) / d ln(r) at the top [1], the share that c gains when the shell ends higher;
        infinite when no level is bound.
    """
    if not r_max > r_int:
        return 1.0, np.inf
    efolds = np.log(p[0] / p)
    x = np.union1d(efolds, np.arange(0.0, efolds[-1] + _EFOLDS_ABOVE, _MAX_STEP))
    scale_height = np.interp(x, efolds, p_over_rho) / (gravity * r_int)  # at r_int, over r_int
    flat = 4.0 * np.pi * const_G * p[0] / gravity**2  # flat gas mass over the planet mass

    gas = np.zeros_like(x)  # gas mass below each level over the planet mass
    for _ in range(_REPEATS):
        # r_int / r, held at r_max
        drop = cumulative_trapezoid(scale_height / (1.0 + gas), x, initial=0.0)
        inv_r = np.maximum(1.0 - drop, r_int / r_max)
        d_gas = flat * np.exp(-x) / (inv_r**4 * (1.0 + gas))  # d(gas) / dx
        gas = cumulative_trapezoid(d_gas, x, initial=0.0)

    r_over_h = (1.0 + gas) * inv_r / scale_height  # radius over the scale height there
    bound = np.flatnonzero((r_over_h >= BOUND_SCALE_HEIGHTS) & (inv_r > r_int / r_max))
    if bound.size == 0:
        return 1.0, np.inf
    top = bound[-1]
    levels = np.array([d_gas, gas, r_over_h])
    end = levels[:, top]
    if top + 1 < x.size and r_over_h[top + 1] < BOUND_SCALE_HEIGHTS:
        # The shell ends between two levels, at BOUND_SCALE_HEIGHTS
        part = (end[2] - BOUND_SCALE_HEIGHTS) / (end[2] - levels[2, top + 1])
        end = end + part * (levels[:, top + 1] - end)
    d_gas_top, gas_top, r_over_h_top = end
    if gas_top == 0.0:  # bound at the ground only
        return 1.0, np.inf
    # dx = r/H dln(r)
    return float(gas_top / flat), float(r_over_h_top * d_gas_top / gas_top)


def _column_profile(atmos) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Pressure [Pa] and p/rho [J kg-1] of the edges and cells of an AGNI column, ground first,
    and the gas pressure on the ground [Pa]; None if a value is no state of a gas."""
    # AGNI lists the ground last
    p_edge, t_edge = np.array(atmos.pl)[::-1], np.array(atmos.tmpl)[::-1]
    p_cell, t_cell = np.array(atmos.p)[::-1], np.array(atmos.tmp)[::-1]
    density = np.array(atmos.layer_ρ)[::-1]
    p_gas = float(atmos.p_boa)  # pressure on the ground without a condensed layer [Pa]
    state = np.concatenate([p_edge, t_edge, p_cell, t_cell, density, [p_gas]])
    if not np.all((state > 0.0) & (state < np.inf)):
        log.warning(
            'The AGNI column has a pressure, temperature or density that is not positive and '
            'finite: mass factor kept'
        )
        return None
    p = np.concatenate([p_edge, p_cell])
    order = np.argsort(-p, kind='stable')  # edges and cells in one profile, ground first
    p = p[order]
    r_specific = p_cell / (density * t_cell)  # R_gas/mu [J kg-1 K-1], known in the cells only
    p_over_rho = np.concatenate([t_edge, t_cell])[order]
    p_over_rho *= np.interp(-np.log(p), -np.log(p_cell), r_specific)
    return p, p_over_rho, p_gas


def agni_mass_factor(atmos, hf_row: dict, *, solved: bool = True) -> tuple[float, float] | None:
    """Values of ``atm_mass_factor`` and ``atm_extended`` for an AGNI column.

    The gas mass follows from the pressure, temperature and density of the column, not from
    the gravity and layer masses that AGNI stores: those hold the rotation, and a lower limit
    of the gravity where a layer is not bound. A water layer that AGNI condenses lies on the
    ground, where it is flat, so only the share ``p_boa / P_surf`` of the pressure gets the
    factor of the gas.

    The flag marks a factor that grows by more than ``EXTENDED_SLOPE`` per e-fold of the radius
    at the top. The outgassing uses 1 for a flagged column, so the flag changes the pressure,
    and the pressure the growth: the flag goes off only when it also stays off at the pressure
    of the shell, with the margin ``EXTENDED_HOLD``.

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

    column = _column_profile(atmos)
    if column is None:
        return None
    p, p_over_rho, p_gas = column
    planet = [float(hf_row[key]) for key in ('R_int', 'gravity', 'hill_radius')]
    gas_share = p_gas / (float(hf_row['P_surf']) * 1e5)

    def factor_and_growth(pressure):
        """Factor of the gas and the flat layer below it, and its growth at the top."""
        c_gas, growth = shell_mass_factor(pressure, p_over_rho, *planet)
        factor = 1.0 + (c_gas - 1.0) * gas_share
        # d ln(factor) / d ln(r), from dfactor = gas_share * dc_gas
        return factor, growth * c_gas * gas_share / factor

    factor, growth = factor_and_growth(p)
    was_extended = float(hf_row.get('atm_extended', 0.0)) != 0.0
    extended = growth > EXTENDED_SLOPE
    if was_extended and not extended:
        # Without the flag the pressure goes down by the factor, and the gas pulls less on itself
        p_next = p / factor_and_growth(p / factor)[0]
        extended = factor_and_growth(p_next)[1] > EXTENDED_HOLD * EXTENDED_SLOPE
    if extended and not was_extended:
        log.warning(
            'The atmosphere is so extended that its mass depends on where it ends '
            '(mass factor %.3f)',
            factor,
        )
    return factor, float(extended)
