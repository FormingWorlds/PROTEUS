"""Silicate mass fraction of a mantle that holds dissolved volatiles.

The density of a wet Zalmoxis mantle includes the dissolved volatiles. Aragog reads the silicate
fraction of that density from column 6 of ``zalmoxis_output.dat`` and heats only the silicate
with the decay of the radionuclides.
"""

from __future__ import annotations

import logging

import numpy as np
from zalmoxis.mixing import compute_melt_fraction

from proteus.utils.constants import VOLATILE_EOS_MAP

log = logging.getLogger('fwl.' + __name__)

SILICATE_MASS_RTOL = 5e-3  # warning limit on the silicate mass of the column, relative


def silicate_mass_fraction(volatile_profile, pressure, temperature, melt_curves):
    """Silicate mass fraction of each mantle node, 1 minus the volatile fractions of its density.

    The fractions come from the profile that the density of the node takes, at the same melt
    fraction, so both hold the same species. Zalmoxis then lowers the weight of a volatile in the
    density where it is gas-like or does not mix with the melt. The full share is subtracted
    here, because the mass of the mantle includes all dissolved volatiles. Where the core-mantle
    boundary lies between 2 nodes, the density of its row is extrapolated, and the fraction is
    that of the pressure and temperature of the row.

    Parameters
    ----------
    volatile_profile : zalmoxis.mixing.VolatileProfile or None
        Dissolved volatiles of the density; None for a dry mantle, which is all silicate.
    pressure, temperature : array_like
        Pressure [Pa] and temperature [K] of the nodes.
    melt_curves : tuple of callable or None
        Solidus and liquidus [K] as functions of pressure [Pa]. Without them Zalmoxis takes a
        melt fraction of 0.5.

    Returns
    -------
    np.ndarray
        Silicate mass over total mass of each node, in (0, 1].
    """
    if volatile_profile is None:
        return np.ones(len(pressure))
    silicate = volatile_profile.primary_component
    solidus, liquidus = melt_curves or (None, None)
    return np.array(
        [
            volatile_profile.blend(compute_melt_fraction(P, T, solidus, liquidus))[silicate]
            for P, T in zip(pressure, temperature)
        ]
    )


def check_silicate_mass(
    radius, density, fraction, mantle_mass: float, volatile_profile, hf_row: dict
) -> float:
    """Compare the silicate mass of the column with the mantle mass less its dissolved volatiles.

    The two differ where the melt fraction from the melting curves is not the ``Phi_global``
    with which the chemistry dissolved the volatiles, by that difference times the volatile
    fraction of the melt. A warning is logged above ``SILICATE_MASS_RTOL`` and for a NaN.

    Parameters
    ----------
    radius, density, fraction : np.ndarray
        Radius [m], density [kg m-3] and silicate mass fraction of the mantle nodes.
    mantle_mass : float
        Mass between the core and the surface of the structure [kg].
    volatile_profile : zalmoxis.mixing.VolatileProfile or None
        Dissolved volatiles of the density. A species it does not hold stays in the silicate.
    hf_row : dict
        Helpfile row with the dissolved masses ``<species>_kg_liquid`` and ``_kg_solid`` [kg].

    Returns
    -------
    float
        Silicate mass of the column over that of the mass budget, minus 1.
    """
    held = {} if volatile_profile is None else volatile_profile.w_liquid
    dissolved = sum(
        float(hf_row.get(f'{species}_kg_{phase}', 0.0))
        for species, eos in VOLATILE_EOS_MAP.items()
        if eos in held
        for phase in ('liquid', 'solid')
    )
    column = np.trapezoid(4.0 * np.pi * radius**2 * density * fraction, radius)
    excess = float(column / (mantle_mass - dissolved) - 1.0)
    log.debug('Silicate mass of the structure column: %+.3f %%', 100 * excess)
    if not abs(excess) <= SILICATE_MASS_RTOL:  # also a NaN
        log.warning(
            'The silicate mass of the structure is %+.2f %% off the mantle mass less its '
            'dissolved volatiles (limit %.2f %%), and so is the radiogenic heat. In a wet mantle '
            'the melt fraction of the structure can differ from Phi_global.',
            100 * excess,
            100 * SILICATE_MASS_RTOL,
        )
    return excess
