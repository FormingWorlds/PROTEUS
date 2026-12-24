"""Dissolved volatiles that a wet structure holds, against the mass that the outgassing booked.

Zalmoxis gives each mantle shell the volatile mass fraction ``phi w_liquid + (1 - phi) w_solid``,
where phi is the melt fraction at the temperature and pressure of the shell on its own melting
curves. The interior solver has another melt fraction, and at a giant impact also another mantle
mass. The functions here divide the booked mass by the phase masses of the structure itself, so
that the structure holds the booked mass.
"""

from __future__ import annotations

import contextlib
import logging
import os

import numpy as np

log = logging.getLogger('fwl.' + __name__)

# Largest ``held_error`` of an accepted solve.
HELD_RTOL = 1.0e-2

# Largest number of new solves with the melt share that the structure found.
HELD_MAX_SOLVES = 3

# Largest volatile mass fraction of a phase; the rest is silicate.
MAX_VOLATILE_FRACTION = 0.95


def melt_share(mass, pressure, temperature, melting_curves) -> float:
    """Melt mass over mantle mass [1], on the melting curves of the structure solver.

    Parameters
    ----------
    mass, pressure, temperature : array_like
        Enclosed mass [kg], pressure [Pa] and temperature [K] at the levels of the mantle, from
        its base up.
    melting_curves : tuple of callable or None
        Solidus and liquidus temperature [K] at a pressure [Pa]. Without them Zalmoxis takes a
        melt fraction of 0.5 everywhere.

    Raises
    ------
    RuntimeError
        If a value is not finite, as the lever rule would give it a melt fraction, or if the
        levels hold no mass.
    """
    from zalmoxis.mixing import compute_melt_fraction

    if not np.all(np.isfinite([mass, pressure, temperature])):
        raise RuntimeError('a mantle level of the structure is not finite: no melt share')
    if not mass[-1] > mass[0]:
        raise RuntimeError('the structure has no mantle: no melt share')
    curves = melting_curves or (None, None)
    phi = np.array(
        [compute_melt_fraction(p, t, *curves) for p, t in zip(pressure, temperature)]
    )
    return float(np.average(0.5 * (phi[1:] + phi[:-1]), weights=np.diff(mass)))


def row_phases(hf_row: dict) -> tuple[float, float]:
    """Mantle mass [kg] and melt share [1] of the row, from the fields of ``build_volatile_profile``."""
    mantle = float(hf_row.get('M_mantle', 0.0))
    if mantle > 0.0 and 'Phi_global' in hf_row:
        return mantle, min(max(float(hf_row['Phi_global']), 0.0), 1.0)
    melt = float(hf_row.get('M_mantle_liquid', 0.0))
    mantle = melt + float(hf_row.get('M_mantle_solid', 0.0))
    return mantle, melt / mantle


def expected_melt_share(
    outdir,
    hf_row,
    melting_curves,
    temperature_function=None,
    temperature_arrays=None,
    layer_share=1.0,
    surface_pressure=0.0,
) -> float:
    """Melt share [1] of the structure to solve, from the temperature that it will take.

    The pressures are those of the last structure, at the same radius. Without a temperature
    source, or an earlier structure with complete levels, it is the melt share of the row.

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
    layer_share : float, optional
        Mantle mass over the mass outside the core [1]; below 1 with an ice layer on top.
    surface_pressure : float, optional
        Lowest pressure [Pa] of a level; the outermost levels of the file can be at 0 Pa.
    """
    path = os.path.join(outdir, 'data', 'zalmoxis_output.dat')
    levels = np.empty((0, 3))
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        with contextlib.suppress(ValueError):  # a line without 3 numbers
            levels = np.loadtxt(path, usecols=(0, 1, 2), ndmin=2)
    no_source = temperature_function is None and temperature_arrays is None
    if no_source or len(levels) < 2 or not np.all(np.isfinite(levels)):
        return row_phases(hf_row)[1]
    r, P, rho = levels.T
    P = np.maximum(P, surface_pressure)
    if temperature_arrays is not None:
        T = np.interp(r, *temperature_arrays)
    else:
        T = [temperature_function(ri, Pi) for ri, Pi in zip(r, P)]
    shells = 2.0 / 3.0 * np.pi * np.diff(r**3) * (rho[1:] + rho[:-1])
    mass = np.concatenate(([0.0], np.cumsum(shells)))
    return melt_share(np.minimum(mass, layer_share * mass[-1]), P, T, melting_curves)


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


def allot(booked: dict, mantle: float, share: float) -> dict:
    """Mass [kg] that each phase of a structure holds, as ``{component: (melt, solid)}``.

    A phase holds its booked mass, up to ``MAX_VOLATILE_FRACTION`` of the phase for all species
    together. The rest goes to the other phase.

    Parameters
    ----------
    booked : dict
        ``{component: (melt, solid)}`` in kg.
    mantle : float
        Mantle mass of the structure [kg].
    share : float
        Melt share of this mantle [1].

    Raises
    ------
    RuntimeError
        If the melt share is not in 0 to 1, a booked mass is below 0 or not finite, or the
        booked masses do not fit in the mantle.
    """
    room = [MAX_VOLATILE_FRACTION * (x * mantle) for x in (share, 1.0 - share)]
    totals = [sum(masses[i] for masses in booked.values()) for i in (0, 1)]
    positive = all(kg >= 0.0 for masses in booked.values() for kg in masses)
    if not (0.0 <= share <= 1.0 and positive and sum(totals) <= sum(room) * (1.0 + 1.0e-12)):
        raise RuntimeError(
            f'{sum(totals):.4g} kg of dissolved volatiles do not fit in {mantle:.4g} kg of '
            f'mantle at a melt share of {share:.4g}'
        )
    kept = [min(kg, r) for kg, r in zip(totals, room)]
    moved = [min(totals[i] - kept[i], room[1 - i] - kept[1 - i]) for i in (0, 1)]

    def part(kg, i):
        """Share [1] of a species in the booked mass of phase ``i``."""
        return kg[i] / totals[i] if totals[i] > 0.0 else 0.0

    return {
        name: tuple(part(kg, i) * kept[i] + part(kg, 1 - i) * moved[1 - i] for i in (0, 1))
        for name, kg in booked.items()
    }


def spread(profile, booked: dict, mantle: float, share: float) -> None:
    """Set the mass fractions of ``profile`` so that the structure holds the ``booked`` masses.

    ``profile`` is a ``zalmoxis.mixing.VolatileProfile``, whose ``w_liquid`` and ``w_solid``
    change; the other parameters and the errors are those of ``allot``.
    """
    allotted = allot(booked, mantle, share)
    moved = sum(abs(allotted[name][0] - kg[0]) for name, kg in booked.items())
    total = sum(sum(kg) for kg in booked.values())
    if moved > HELD_RTOL * total:
        log.warning(
            '%.2g of the dissolved volatiles have no room in their phase at a melt share of '
            '%.4f of the structure: the other phase takes them',
            moved / total,
            share,
        )
    phases = (share * mantle, (1.0 - share) * mantle)
    for i, fractions in enumerate((profile.w_liquid, profile.w_solid)):
        for name, kg in allotted.items():
            fractions[name] = kg[i] / phases[i] if phases[i] > 0.0 else 0.0


def held_error(profile, booked: dict, mantle: float, share: float) -> float:
    """Largest error [1] of the mass that a phase of the structure holds of a species.

    The held mass is the mass fraction of ``profile`` times the phase mass of the solved
    structure, and the right mass that of ``allot`` for this structure. The error is relative to
    the booked mass of the species in both phases.
    """
    phases = (share * mantle, (1.0 - share) * mantle)
    errors = [0.0]
    for name, right in allot(booked, mantle, share).items():
        held = (phases[0] * profile.w_liquid[name], phases[1] * profile.w_solid[name])
        if sum(right) > 0.0:
            errors += [abs(h - m) / sum(right) for h, m in zip(held, right)]
    return max(errors)
