"""Viscosity of the silicate melt: a constant, or the law of Aragog for liquid MgSiO3.

Every part of PROTEUS that needs the viscosity of the melt takes it from here: the surface layer,
both trapping schemes and the tides. Aragog evaluates the same law at its own nodes. The law is
``aragog.rheology_melt.log10_melt_viscosity``; "The viscosity of the melt" in
``docs/Explanations/model.md`` says where it acts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from proteus.config import Config


def melt_viscosity(config: Config, temperature, pressure) -> float | np.ndarray:
    """Dynamic viscosity of the melt [Pa s] at a temperature and a pressure.

    Parameters
    ----------
    config : Config
        PROTEUS config; ``interior_energetics.melt_viscosity`` selects the law.
    temperature : float or np.ndarray
        Temperature of the melt [K]; read only by the law.
    pressure : float or np.ndarray
        Pressure [Pa]; read only by the law.

    Returns
    -------
    float or np.ndarray
        With ``'constant'`` 1 number, ``10**melt_log10visc``. With ``'mgsio3'`` 1 value for each
        state.

    Raises
    ------
    RuntimeError
        If the law gives a value that is not finite or not above 0, as for a NaN input.
    """
    interior = config.interior_energetics
    if interior.melt_viscosity == 'constant':
        return 10.0 ** float(interior.melt_log10visc)
    # Imported here: the solver package takes seconds to load.
    from aragog.rheology_melt import log10_melt_viscosity

    viscosity = 10.0 ** log10_melt_viscosity(temperature, pressure)
    if not np.all(np.isfinite(viscosity) & (viscosity > 0.0)):
        raise RuntimeError(
            f'The melt has no viscosity at a temperature of {temperature} K and a pressure of '
            f'{pressure} Pa.'
        )
    return viscosity


def mean_melt_viscosity(config: Config, temperature, pressure, melt_mass) -> float:
    """Geometric mean of the melt viscosity [Pa s] over the mass of the melt.

    The mean of ``ln(eta)``, for a module that takes 1 melt viscosity for the whole mantle. The
    viscosity spans orders of magnitude, so an arithmetic mean gives that of the stiffest melt.

    Parameters
    ----------
    config : Config
        PROTEUS config, as for :func:`melt_viscosity`.
    temperature, pressure : np.ndarray
        State of each cell [K], [Pa].
    melt_mass : np.ndarray
        Mass of the melt in each cell [kg].

    Returns
    -------
    float
        ``10**melt_log10visc`` with ``'constant'``, or when no cell holds melt.
    """
    if config.interior_energetics.melt_viscosity == 'constant' or not np.any(melt_mass):
        return 10.0 ** float(config.interior_energetics.melt_log10visc)
    ln_viscosity = np.log(melt_viscosity(config, temperature, pressure))
    return float(np.exp(np.average(ln_viscosity, weights=melt_mass)))
