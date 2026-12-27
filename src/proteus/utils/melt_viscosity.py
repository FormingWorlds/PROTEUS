"""Viscosity of the silicate melt: a constant, or the law of Aragog for liquid MgSiO3.

The surface layer, both trapping schemes and the tides take the viscosity of the melt from here.
Aragog evaluates the same law, of ``aragog.rheology_melt``, at its own nodes. "The viscosity of the
melt" in ``docs/Explanations/model.md`` says where it acts.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from proteus.config import Config


def melt_temperature(interior):
    """Return each node's phase temperature [K], or its EOS temperature without a phase profile."""
    return interior.temp if interior.temp_melt is None else interior.temp_melt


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

    # The law holds its value below 1400 K and 0 Pa, so it would hide a state that is not physical.
    if not np.all(np.isfinite(temperature) & np.greater(temperature, 0.0)) or not np.all(
        np.isfinite(pressure)
    ):
        raise RuntimeError(f'The melt has no viscosity at {temperature} K and {pressure} Pa.')
    viscosity = 10.0 ** MELT_VISCOSITY_LAWS[interior.melt_viscosity](temperature, pressure)
    if not np.all(np.isfinite(viscosity) & np.greater(viscosity, 0.0)):
        raise RuntimeError(
            f'The melt has no viscosity at a temperature of {temperature} K and a pressure of '
            f'{pressure} Pa.'
        )
    return viscosity


def melt_viscosity_change(config: Config, temperature: float, pressure: float) -> float:
    """Relative change of the melt viscosity per kelvin, d(ln eta)/dT [1/K], at a fixed pressure.

    0 with ``'constant'``, which does not read the state. Takes the temperature [K], the pressure
    [Pa] and the errors of :func:`melt_viscosity`.
    """
    if config.interior_energetics.melt_viscosity == 'constant':
        return 0.0
    step = 1e-3  # [K]; small, because a law holds its value below a temperature
    warmer = melt_viscosity(config, temperature + step, pressure)
    return float(
        np.log(warmer / melt_viscosity(config, temperature - step, pressure)) / (2 * step)
    )


def melt_viscosity_reach(config: Config, temperature: float) -> float:
    """Fall in ``temperature`` [K] down to where the law starts to hold its value, else infinite: with
    ``'constant'``, and in a melt that is already there."""
    if config.interior_energetics.melt_viscosity == 'constant':
        return math.inf
    from aragog.rheology_melt import TEMPERATURE_MIN

    return temperature - TEMPERATURE_MIN if temperature > TEMPERATURE_MIN else math.inf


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
    ln_viscosity = np.log(melt_viscosity(config, temperature, pressure))
    if not np.any(melt_mass):
        return constant
    # Scaling by the largest mass keeps the sum finite and the largest weight at 1.
    weights = np.asarray(melt_mass, dtype=float) / np.max(melt_mass)
    return float(np.exp(np.average(ln_viscosity, weights=weights)))
