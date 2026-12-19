"""Grey tangent surface law of the interior step (``surface_bc_mode = 'tangent'``).

The held flux of the ``'flux'`` mode is explicit in the top temperature, so it flips sign from
step to step once a step exceeds about twice the top-cell time scale ``rho c_p dz / F'``. The
tangent mode gives the interior a surface law with the flux ``F0`` and the slope ``s`` of the
atmosphere at the start of the step, ``eps sigma (T^4 - T_eq^4)`` (Aragog's grey-body boundary),
which the solver evaluates at its own top temperature inside the step. For a lumped column the
error then decays at every step length when ``s >= F'/2``, and without a sign change when
``s >= F'``.
"""

from __future__ import annotations

import math
from numbers import Real

from proteus.atmos_clim.common import _earlier_rows, _usable_secant
from proteus.utils.constants import const_sigma


def grey_tangent(F0: float, slope: float, T0: float) -> tuple[float, float] | None:
    """Grey body ``eps sigma (T^4 - T_eq^4)`` with the flux ``F0`` and the slope at ``T0``.

    Parameters
    ----------
    F0 : float
        Surface flux at the start of the step [W m-2], positive out of the interior.
    slope : float
        Slope ``dF/dT`` of the surface flux with the top temperature [W m-2 K-1].
    T0 : float
        Top temperature at the start of the step [K].

    Returns
    -------
    tuple of float or None
        ``(eps, T_eq)`` with ``eps = slope / (4 sigma T0^3)`` (an effective emissivity, which
        can exceed 1) and ``T_eq^4 = T0^3 (T0 - 4 F0 / slope)`` [K]; None when an input is
        not a finite real number, ``slope <= 0``, ``T0 <= 0``, or ``F0 > slope T0 / 4``,
        where no real ``T_eq`` exists.
    """
    vals = (F0, slope, T0)
    if any(isinstance(v, bool) or not isinstance(v, Real) for v in vals):
        return None
    F0, slope, T0 = (float(v) for v in vals)
    if not all(math.isfinite(v) for v in (F0, slope, T0)) or slope <= 0.0 or T0 <= 0.0:
        return None
    T_eq4 = T0**3 * (T0 - 4.0 * F0 / slope)
    if not T_eq4 >= 0.0:
        return None
    return slope / (4.0 * const_sigma * T0**3), T_eq4**0.25


# smallest change of T_magma [K] between the 2 rows of the slope: AGNI accepts a flux to
# 0.5 W m-2 + 0.3 %, so a span of 2 K holds the noise near 0.25 W m-2 K-1
TANGENT_DT_MIN = 2.0
# most rows back to the other end of the slope, which bounds its age
TANGENT_ROWS_BACK = 50
# surface_tangent_code: 0 other mode, 1 grey tangent, 2 held F_atm without a slope, 3 held F_atm
# where no grey fit exists (F_atm > s T_magma / 4)
TANGENT_FIT, TANGENT_NO_SLOPE, TANGENT_NO_FIT = 1, 2, 3


def tangent_slope(hf_all, hf_row: dict) -> tuple[float, int]:
    """Slope ``dF_atm/dT_magma`` [W m-2 K-1] for the next step, with its span in rows.

    Parameters
    ----------
    hf_all : pandas.DataFrame or None
        Helpfile rows, with or without the current row as the last one.
    hf_row : dict
        Current helpfile row, with ``Time``, ``T_magma`` and ``F_atm``.

    Returns
    -------
    tuple
        ``(slope, rows_back)``: the secant from the newest of the last ``TANGENT_ROWS_BACK``
        earlier rows whose ``T_magma`` differs from the current one by ``TANGENT_DT_MIN`` or
        more, and the number of rows back to it; ``(0, 0)`` without such a row, or for a
        secant of 0 or below or not finite.
    """
    rows = _earlier_rows(hf_all, hf_row)
    if rows is None:
        return 0.0, 0
    T = rows['T_magma'].to_numpy(dtype=float)[-TANGENT_ROWS_BACK:]
    F = rows['F_atm'].to_numpy(dtype=float)[-TANGENT_ROWS_BACK:]
    T_now, F_now = float(hf_row['T_magma']), float(hf_row['F_atm'])
    for i in range(len(T) - 1, -1, -1):
        if abs(T_now - T[i]) >= TANGENT_DT_MIN:
            slope = _usable_secant(T[i], T_now, F[i], F_now)
            return (slope, len(T) - i) if slope > 0.0 else (0.0, 0)
    return 0.0, 0


def tangent_boundary(hf_all, hf_row: dict) -> tuple[dict, float, int]:
    """Aragog surface condition of the next step in tangent mode.

    Parameters
    ----------
    hf_all : pandas.DataFrame or None
        Helpfile rows, with or without the current row as the last one.
    hf_row : dict
        Current helpfile row, with ``Time``, ``T_magma``, ``F_atm`` and ``T_eqm``.

    Returns
    -------
    tuple
        ``(fields, slope, code)``: the boundary fields ``outer_boundary_condition``,
        ``emissivity`` and ``equilibrium_temperature``, the slope of :func:`tangent_slope`
        and the ``surface_tangent_code``. With a slope and a grey fit, type 1 with the fit of
        :func:`grey_tangent`; otherwise type 4 (the held ``F_atm``) with emissivity 1 and
        ``T_eqm``, the fields of the flux mode.
    """
    slope, _ = tangent_slope(hf_all, hf_row)
    held = {
        'outer_boundary_condition': 4,
        'emissivity': 1.0,
        'equilibrium_temperature': float(hf_row['T_eqm']),
    }
    if slope <= 0.0:
        return held, 0.0, TANGENT_NO_SLOPE
    fit = grey_tangent(float(hf_row['F_atm']), slope, float(hf_row['T_magma']))
    if fit is None:
        return held, slope, TANGENT_NO_FIT
    eps, T_eq = fit
    return (
        {'outer_boundary_condition': 1, 'emissivity': eps, 'equilibrium_temperature': T_eq},
        slope,
        TANGENT_FIT,
    )
