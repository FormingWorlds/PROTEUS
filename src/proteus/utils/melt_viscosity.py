"""Viscosity of the silicate melt: a constant, or the law of Aragog for liquid MgSiO3.

The surface layer, both trapping schemes and the tides take the viscosity of the melt from here.
Aragog evaluates the same law, of ``aragog.rheology_melt``, at its own nodes. "The viscosity of the
melt" in ``docs/Explanations/model.md`` says where it acts.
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
    temperature, pressure : float or np.ndarray
        State of the melt [K], [Pa]; ``'constant'`` does not read them.

    Returns
    -------
    float or np.ndarray
        With ``'constant'`` 1 number, ``10**melt_log10visc``. With ``'mgsio3'`` 1 value for each
        state.

    Raises
    ------
    RuntimeError
        If a temperature is not finite and above 0 K, or a pressure or a viscosity not finite.
    """
    interior = config.interior_energetics
    if interior.melt_viscosity == 'constant':
        return 10.0 ** float(interior.melt_log10visc)
    # Imported here: the solver package takes seconds to load.
    from aragog.rheology_melt import MELT_VISCOSITY_LAWS

    viscosity = 10.0 ** MELT_VISCOSITY_LAWS[interior.melt_viscosity](temperature, pressure)
    # The law holds its value below 1400 K and 0 Pa, so it would hide a state that is not physical.
    state = np.isfinite(temperature) & np.greater(temperature, 0.0) & np.isfinite(pressure)
    if not np.all(state & np.isfinite(viscosity) & (viscosity > 0.0)):
        raise RuntimeError(
            f'The melt has no viscosity at a temperature of {temperature} K and a pressure of '
            f'{pressure} Pa.'
        )
    return viscosity


def mean_melt_viscosity(config: Config, temperature, pressure, melt_mass) -> float:
    """Geometric mean of the melt viscosity [Pa s] over the mass of the melt.

    For a module that takes 1 melt viscosity for the whole mantle. The viscosity spans orders of
    magnitude, so an arithmetic mean gives that of the stiffest melt.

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
        ``10**melt_log10visc`` with ``'constant'``, when no cell holds melt, and with any interior
        but Aragog, which alone has a temperature and a pressure for each cell.

    Raises
    ------
    RuntimeError
        If the mass of the melt in a cell is negative or not finite, and as for
        :func:`melt_viscosity`.
    """
    interior = config.interior_energetics
    constant = 10.0 ** float(interior.melt_log10visc)
    if interior.melt_viscosity == 'constant' or interior.module != 'aragog':
        return constant
    if not np.all(np.isfinite(melt_mass) & np.greater_equal(melt_mass, 0.0)):
        raise RuntimeError(
            f'The melt mass of a cell is negative or not finite: {melt_mass} kg.'
        )
    if not np.any(melt_mass):
        return constant
    ln_viscosity = np.log(melt_viscosity(config, temperature, pressure))
    return float(np.exp(np.average(ln_viscosity, weights=melt_mass)))
