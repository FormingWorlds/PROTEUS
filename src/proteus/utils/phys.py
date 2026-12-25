# Small physics functions that can be used universally
# This file should not depend on too many other files, as this can cause circular import issues

from __future__ import annotations

import numpy as np

from proteus.utils.constants import const_c, const_G, const_h, const_k


def surface_gravity(mass: float, radius: float) -> float:
    """Surface gravity G M / R^2 [m s-2] of a spherically symmetric body.

    Parameters
    ----------
    mass : float
        Mass below the surface [kg].
    radius : float
        Surface radius [m], greater than zero.

    Returns
    -------
    float
        ``const_G * mass / (radius * radius)``. A zero Python float radius raises
        ZeroDivisionError; a zero NumPy radius gives inf (or NaN for a zero mass).
    """
    return const_G * mass / (radius * radius)


def absorbed_stellar_flux(F_ins, albedo_pl, orbit):
    """Stellar flux [W m-2] that the atmosphere column absorbs, per unit area of the planet.

    ``F_ins * (1 - albedo_pl) * s0_factor * cos(zenith_angle)``. The product of the last
    2 factors is the share of the geometry: 1/4 is the mean over the whole planet (disk over
    sphere). ``albedo_pl`` is the only reflection in this flux; light that the gas or the
    surface reflects in the atmosphere module is not taken off.

    Parameters
    ----------
    F_ins : float, numpy.ndarray or pandas.Series
        Stellar flux at the planet [W m-2].
    albedo_pl : float, numpy.ndarray or pandas.Series
        Bond albedo of the planet, 0 to 1.
    orbit : proteus.config._orbit.Orbit
        Orbit options, for ``s0_factor`` (greater than 0) and ``zenith_angle``
        [deg] (0 to below 90).

    Returns
    -------
    float, numpy.ndarray or pandas.Series
        Absorbed flux [W m-2].
    """
    cos_zenith = np.cos(orbit.zenith_angle * np.pi / 180.0)
    return F_ins * (1.0 - albedo_pl) * orbit.s0_factor * cos_zenith


def planck_wav(tmp: float, wav: float):
    """
    Evaluate the planck function at a given temperature and wavelength.
    All in SI units.

    Parameters
    -----------
        tmp : float
            Temperature [K]
        wav : float
            Wavelength [m]

    Returns
    -----------
        flx : float
            Spectral flux density [W m-2 m-1]
    """

    # Optimisation variables
    wav5 = wav * wav * wav * wav * wav
    hc = const_h * const_c

    # Calculate planck function value [W m-2 sr-1 m-1]
    # http://spiff.rit.edu/classes/phys317/lectures/planck.html
    with np.errstate(all='raise'):
        # Catch overflow error, which can occur when evaluating at short wavelengths
        try:
            flx = 2.0 * hc * (const_c / wav5) / (np.exp(hc / (wav * const_k * tmp)) - 1.0)
        except FloatingPointError:
            flx = 0.0

    # Integrate solid angle (hemisphere)
    flx = flx * np.pi

    # Do not allow zero or near-zero fluxes
    flx = max(flx, 1e-40)

    return flx
