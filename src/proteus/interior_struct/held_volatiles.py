"""Dissolved volatiles that a wet structure holds, against the mass that the outgassing booked.

Zalmoxis gives each mantle shell the volatile mass fraction ``phi w_liquid + (1 - phi) w_solid``,
where phi is the melt fraction at the temperature and pressure of the shell on its own melting
curves. The interior solver has another melt fraction, and at a giant impact also another mantle
mass. The functions here divide the booked mass by the phase masses of the structure itself, so
that the structure holds the booked mass.
"""

from __future__ import annotations

import logging
import os

import numpy as np

log = logging.getLogger('fwl.' + __name__)

# Largest relative difference of the held and the booked mass of a species in an accepted solve.
HELD_RTOL = 1.0e-2

# Largest number of new solves with the melt share that the structure found.
HELD_MAX_SOLVES = 3

# Largest volatile mass fraction of a phase; the rest is silicate.
MAX_VOLATILE_FRACTION = 0.95


def melt_share(mass_enclosed, pressure, temperature, melting_curves, cmb_mass=0.0) -> float:
    """Melt mass over mantle mass [1] of a structure, on the melting curves of the solver.

    Parameters
    ----------
    mass_enclosed, pressure, temperature : array_like
        Enclosed mass [kg], pressure [Pa] and temperature [K] at the levels, from inside out.
    melting_curves : tuple of callable or None
        Solidus and liquidus temperature [K] at a pressure [Pa]. Without them Zalmoxis takes a
        melt fraction of 0.5 everywhere.
    cmb_mass : float, optional
        Enclosed mass [kg] at the base of the mantle.
    """
    from zalmoxis.mixing import compute_melt_fraction

    shells = np.diff(np.maximum(np.asarray(mass_enclosed, dtype=float), cmb_mass))
    curves = melting_curves or (None, None)
    phi = [compute_melt_fraction(p, t, *curves) for p, t in zip(pressure, temperature)]
    middle = 0.5 * (np.asarray(phi[1:]) + np.asarray(phi[:-1]))
    return float(np.sum(shells * middle) / np.sum(shells))


def row_phases(hf_row: dict) -> tuple[float, float]:
    """Mantle mass [kg] and melt share [1] of the row, from the fields of ``build_volatile_profile``."""
    mantle = float(hf_row.get('M_mantle', 0.0))
    if mantle > 0.0 and 'Phi_global' in hf_row:
        return mantle, min(max(float(hf_row['Phi_global']), 0.0), 1.0)
    melt = float(hf_row.get('M_mantle_liquid', 0.0))
    mantle = melt + float(hf_row.get('M_mantle_solid', 0.0))
    return mantle, melt / mantle


def expected_melt_share(
    outdir, hf_row, melting_curves, temperature_function=None, temperature_arrays=None
) -> float:
    """Melt share [1] of the structure to solve, from the temperature that it will take.

    The pressures are those of the last structure, at the same radius. Without a temperature
    source or an earlier structure it is the melt share of the row.

    Parameters
    ----------
    outdir : str
        Run directory; ``data/zalmoxis_output.dat`` holds the last structure.
    hf_row : dict
        Helpfile row with the phase masses.
    melting_curves : tuple of callable
        Solidus and liquidus temperature [K] at a pressure [Pa].
    temperature_function : callable or None, optional
        Temperature [K] at radius [m] and pressure [Pa].
    temperature_arrays : tuple of numpy.ndarray or None, optional
        Radius [m], ascending, and temperature [K]; used before ``temperature_function``.
    """
    path = os.path.join(outdir, 'data', 'zalmoxis_output.dat')
    no_source = temperature_function is None and temperature_arrays is None
    if no_source or not os.path.isfile(path) or os.path.getsize(path) == 0:
        return row_phases(hf_row)[1]
    r, P, rho = np.loadtxt(path, usecols=(0, 1, 2), unpack=True)
    if temperature_arrays is not None:
        T = np.interp(r, *temperature_arrays)
    else:
        T = [temperature_function(ri, Pi) for ri, Pi in zip(r, P)]
    shells = 2.0 / 3.0 * np.pi * np.diff(r**3) * (rho[1:] + rho[:-1])
    return melt_share(np.concatenate(([0.0], np.cumsum(shells))), P, T, melting_curves)


def booked_masses(profile, hf_row) -> dict:
    """Mass [kg] that the melt and the solid must hold, as ``{component: (melt, solid)}``.

    The mass fractions of ``build_volatile_profile`` belong to the melt fraction of the row, so
    a phase that shrinks in the step keeps its mass fraction and not its mass.
    """
    mantle, phi = row_phases(hf_row)
    return {
        name: (w * phi * mantle, profile.w_solid.get(name, 0.0) * (1.0 - phi) * mantle)
        for name, w in profile.w_liquid.items()
    }


def spread(profile, booked: dict, mantle: float, share: float) -> dict:
    """Set the mass fractions of ``profile`` so that the structure holds the ``booked`` masses.

    The part that a phase cannot hold, because the phase is absent or full at
    ``MAX_VOLATILE_FRACTION``, goes to the other phase.

    Parameters
    ----------
    profile : zalmoxis.mixing.VolatileProfile
        ``w_liquid`` and ``w_solid`` are replaced.
    booked : dict
        ``{component: (melt, solid)}`` in kg.
    mantle : float
        Mantle mass of the structure [kg].
    share : float
        Melt share of this mantle [1].

    Returns
    -------
    dict
        ``{component: mass}`` [kg] that the structure must hold.

    Raises
    ------
    ValueError
        If the melt share is not in 0 to 1, or the booked mass does not fit in the mantle.
    """
    room = MAX_VOLATILE_FRACTION * mantle
    totals = [sum(masses[i] for masses in booked.values()) for i in (0, 1)]
    if not (0.0 <= share <= 1.0 and sum(totals) <= room * (1.0 + 1.0e-12)):
        raise ValueError(
            f'{sum(totals):.4g} kg of dissolved volatiles do not fit in {mantle:.4g} kg of '
            f'mantle at a melt share of {share:.4g}'
        )
    phases = (share, 1.0 - share)
    keep = [min(1.0, room * x / m) if m > 0.0 else 1.0 for x, m in zip(phases, totals)]
    if min(keep) < 1.0:
        log.warning(
            'The melt of the structure has no room for %.2g of its booked volatiles, the solid '
            'for %.2g: the other phase takes them',
            *(1.0 - part for part in keep),
        )
    for i, fractions in enumerate((profile.w_liquid, profile.w_solid)):
        for name, masses in booked.items():
            kg = masses[i] * keep[i] + masses[1 - i] * (1.0 - keep[1 - i])
            fractions[name] = kg / (phases[i] * mantle) if phases[i] > 0.0 else 0.0
    return {name: sum(masses) for name, masses in booked.items()}


def held_masses(profile, mantle: float, share: float) -> dict:
    """``{component: mass}`` [kg] in a mantle of ``mantle`` kg with the melt ``share`` [1]."""
    return {
        name: (share * w + (1.0 - share) * profile.w_solid.get(name, 0.0)) * mantle
        for name, w in profile.w_liquid.items()
    }


def held_error(target: dict, held: dict) -> float:
    """Largest relative difference [1] of the ``held`` from the ``target`` masses."""
    return max((abs(held[k] / m - 1.0) for k, m in target.items() if m > 0.0), default=0.0)
