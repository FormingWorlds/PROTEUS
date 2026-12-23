"""Power that a fast gas loss needs, over the power that star and interior can give.

ZEPHYRUS sets no energy limit on boil-off and on the loss through the inner
Lagrange point, so their rates can ask for more power than there is. The ratio
marks such steps. It changes no rate.
"""

from __future__ import annotations

import logging
import math

import numpy as np

from proteus.utils.constants import const_G, const_k

log = logging.getLogger('fwl.' + __name__)

# Rate branches without an energy limit: the ZEPHYRUS diagnostics block of each, and
# the keys of its outflow temperature [K] and isothermal sound speed [m s-1].
OUTFLOW_KEYS = {
    'boiloff': ('bolometric', 'T_wind', 'c_s'),
    'roche_overflow': ('nozzle', 'T_K', 'v_th'),
}


def gas_heat(profile, T_surf: float, T_out: float, cp=None) -> float:
    """Heat that the gas gives off between the surface and the outflow [J kg-1].

    Minus the integral of cp dT from the surface temperature up the column, to
    the point where the gas first reaches the outflow temperature. cp is linear
    in T between 2 levels. The lowest and the top level hold it beyond the column.

    Parameters
    ----------
    profile : zephyrus.profiles.Profile
        Atmosphere column, base to top.
    T_surf, T_out : float
        Temperature of the surface and of the outflow [K].
    cp : numpy.ndarray or None
        Specific heat capacity of each level [J kg-1 K-1]. None takes the
        constant 7/2 k / m of a diatomic gas, with the mean particle mass m of
        the lowest level.
    """
    if cp is None:
        return 3.5 * const_k / profile.mmw[0] * (T_surf - T_out)
    if T_surf == T_out:
        return 0.0
    T = np.concatenate(([T_surf], profile.T, [T_out]))
    cp = np.concatenate((cp[:1], cp, cp[-1:]))
    end = np.argmax((T - T_out) * (T_surf - T_out) <= 0.0)  # first point at or beyond T_out
    pair = slice(end - 1, end + 1)
    cp_out = cp[end - 1] + (cp[end] - cp[end - 1]) * (T_out - T[end - 1]) / np.diff(T[pair])[0]
    return -float(np.trapezoid(np.append(cp[:end], cp_out), np.append(T[:end], T_out)))


def energy_ratio(inputs, result, T_surf: float, cp=None) -> float:
    """Power that the loss needs over the power at hand [1].

    First law for 1 kg of gas in a steady stream, from rest at the surface to the
    sound speed at the Hill radius r_H of the whole planet::

        need = (G M / r_H) (1/x + x^2/2 - 3/2) + c_s^2 / 2 - (heat of the gas)
        ratio = rate * need / (pi r_H^2 F_ins + 4 pi R_int^2 F_int),  x = min(R_int / r_H, 1)

    The first term is the lift in the potential of the planet with the stellar
    tide, on the line to the star (Erkaev et al. 2007). The power at hand is an
    upper limit: it takes all starlight on the disc of the Hill radius, and an
    interior that takes up heat counts as 0.

    Parameters
    ----------
    inputs : zephyrus.EscapeInputs
        Planet state that the dispatcher read, with its lower limit on both fluxes.
    result : zephyrus.EscapeResult
        Its verdict.
    T_surf : float
        Surface temperature [K].
    cp : numpy.ndarray or None
        Heat capacity of each level, see :func:`gas_heat`.

    Returns
    -------
    ratio : float
        0 without loss, for the rates with an energy limit of their own, and
        where the heat of the gas pays for everything.
    """
    limited = result.rate_branch not in OUTFLOW_KEYS or 'bolometric_residual' in result.flags
    if limited or result.mdot <= 0.0:
        return 0.0
    block, key_T, key_c = OUTFLOW_KEYS[result.rate_branch]
    outflow = result.diagnostics[block]
    T_out, c_s = outflow[key_T], outflow[key_c]
    r_hill = result.diagnostics['roche']['R_hill_periapsis']
    x = min(inputs.R_p / r_hill, 1.0)
    lift = const_G * inputs.M_p / r_hill * (1.0 / x + 0.5 * x**2 - 1.5)
    need = lift + 0.5 * c_s**2 - gas_heat(inputs.profile, T_surf, T_out, cp)
    if need <= 0.0:
        return 0.0
    power = math.pi * (r_hill**2 * inputs.F_bol + 4.0 * inputs.R_p**2 * inputs.F_int)
    return float(result.mdot * need / power)


def warn_energy_ratio(hf_row: dict) -> bool:
    """Warn when the loss of this step needs more power than there is.

    Returns
    -------
    bool
        True when ``esc_energy_ratio`` is above 1 and the warning was logged.
    """
    ratio = hf_row['esc_energy_ratio']
    if not ratio > 1.0:
        return False
    log.warning(
        'At %.4g yr the gas loss needs more power than star and interior give (%.3g times). '
        'It is too fast, so do not read its duration as a result. '
        'See esc_energy_ratio for the later steps',
        hf_row['Time'],
        ratio,
    )
    return True
