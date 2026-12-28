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

from proteus.outgas.trapping import remelted_fraction
from proteus.utils.constants import VOLATILE_EOS_MAP, const_G

log = logging.getLogger('fwl.' + __name__)

# Largest ``held_error`` of an accepted solve.
HELD_RTOL = 1.0e-2

# Largest number of new solves with the melt share that the structure found.
HELD_MAX_SOLVES = 3

# First grid of the melt share: equal steps per cell between 2 structure levels.
FIRST_STEPS = 16

# Estimated relative error of the smaller of melt and solid at which the grid is fine enough. A
# phase below ``TRACE_SHARE`` holds no mass that matters: the error is relative to this value.
MELT_RTOL = 1.0e-3
TRACE_SHARE = 1.0e-9

# Most grids of the melt share, and most radii of a grid.
MAX_GRIDS = 60
MAX_RADII = 100_000

# Largest volatile mass fraction of a phase; the rest is silicate.
MAX_VOLATILE_FRACTION = 0.95


def temperature_source(temperature_function, temperature_arrays, use_jax) -> tuple:
    """Mantle temperature that Zalmoxis takes in a solve, and the radii of its profile.

    With ``use_jax`` and ``temperature_arrays`` Zalmoxis takes the arrays, also where it falls
    back to its numpy solver. Else it takes ``temperature_function``, and without both a
    temperature of its own.

    Parameters
    ----------
    temperature_function : callable or None
        Temperature [K] at a radius [m] and a pressure [Pa].
    temperature_arrays : tuple of numpy.ndarray or None
        Radius [m], ascending, and temperature [K].
    use_jax : bool
        Setting of the solve.

    Returns
    -------
    temperature : callable or None
        Temperature [K] from arrays of radius [m] and pressure [Pa].
    T_radii : array_like
        Radii [m] at which the temperature can change its slope.
    """
    T_radii = () if temperature_arrays is None else temperature_arrays[0]
    if use_jax and temperature_arrays is not None:
        return lambda r, P: np.interp(r, *temperature_arrays), T_radii
    if temperature_function is not None:
        return np.vectorize(temperature_function, otypes=[float]), T_radii
    return None, ()


def cell_profiles(levels, r_fine, rho) -> tuple:
    """Enclosed mass [kg] and pressure [Pa] at the radii ``r_fine``, from the density there.

    The trapezoidal integrals of dm/dr = 4 pi r^2 rho and dP/dm = -G m / (4 pi r^4) are scaled in
    each cell, so that every level keeps its solved mass and pressure.

    Parameters
    ----------
    levels : tuple of array_like
        Radius [m], ascending, enclosed mass [kg], pressure [Pa] and density [kg/m^3].
    r_fine : numpy.ndarray
        Radii [m], ascending, with those of the levels.
    rho : numpy.ndarray
        Density [kg/m^3] at ``r_fine``.
    """
    r, mass, pressure, _ = levels

    def through_levels(steps, solved):
        total = np.concatenate(([0.0], np.cumsum(steps)))
        return np.interp(total, np.interp(r, r_fine, total), solved)

    shells = 2.0 / 3.0 * np.pi * np.diff(r_fine**3) * (rho[1:] + rho[:-1])
    m = through_levels(shells, mass)
    dP_dm = m / r_fine**4  # without -G / (4 pi), which drops out of the scaled integral
    return m, through_levels(shells * (dP_dm[1:] + dP_dm[:-1]), pressure)


def trapezoid_errors(x, y) -> np.ndarray:
    """Estimated error of the trapezoidal integral of ``y`` in each step h of the points ``x``.

    A kink inside a step gives an error of at most h^2 / 8 times the change of the slope between
    the steps before and after it. The estimate is twice this, for a jump inside the step.
    """
    h = np.diff(x)
    turn = np.concatenate(([0.0], np.abs(np.diff(np.diff(y) / h)), [0.0]))
    return 0.25 * h**2 * (turn[1:] + turn[:-1])


def melt_share(levels, melting_curves, temperature, T_radii=(), density=None) -> float:
    """Melt mass over mantle mass [1], on the melting curves of the structure solver.

    The structure solver integrates the melt fraction over the radius with steps of its own. At
    the levels alone, a melt layer as thin as a cell counts with a melt share that jumps when a
    level changes between melt and solid. So the mean is taken on a grid with ``FIRST_STEPS`` per
    cell and the ``T_radii``. It is made finer where the density or the melt fraction bends, until
    the estimated error is at most ``MELT_RTOL`` of the smaller of the melt and the solid share,
    or of ``TRACE_SHARE`` where this is larger. The density, the pressure and the melt fraction
    depend on each other: each grid starts with the pressure of the grid before.

    Parameters
    ----------
    levels : tuple of array_like
        The mantle from its base up, as in ``cell_profiles``.
    melting_curves : tuple of callable or None
        Solidus and liquidus temperature [K] at a pressure [Pa]. Without them Zalmoxis takes a
        melt fraction of 0.5 everywhere.
    temperature : callable
        Temperature [K] from arrays of radius [m] and pressure [Pa].
    T_radii : array_like, optional
        Radii [m] at which the temperature can change its slope.
    density : callable or None, optional
        Density [kg/m^3] from arrays of pressure [Pa] and temperature [K], with the dissolved
        volatiles. Where it is None or not finite, the density is linear between the levels.

    Raises
    ------
    RuntimeError
        If a value is not finite, as the lever rule would give it a melt fraction, if the levels
        hold no mass, or if the estimated error stays above ``MELT_RTOL``.
    """
    from zalmoxis.mixing import compute_melt_fraction

    if not all(np.all(np.isfinite(column)) for column in (*levels, T_radii)):
        raise RuntimeError('a mantle level of the structure is not finite: no melt share')
    r, mass, pressure, rho = levels
    if not mass[-1] > mass[0]:
        raise RuntimeError('the structure has no mantle: no melt share')
    curves = melting_curves or (None, None)
    steps = np.linspace(r[:-1], r[1:], FIRST_STEPS, endpoint=False).ravel()
    r_fine = np.unique(np.concatenate([steps, r, np.clip(T_radii, r[0], r[-1])]))
    P, share = np.interp(r_fine, r, pressure), np.nan
    for _ in range(MAX_GRIDS):
        T = temperature(r_fine, P)
        if not np.all(np.isfinite(T)):
            raise RuntimeError('the mantle temperature is not finite: no melt share')
        phi = np.array([compute_melt_fraction(p, t, *curves) for p, t in zip(P, T)])
        linear = np.interp(r_fine, r, rho)
        solved = linear if density is None else density(P, T)
        known = np.isfinite(solved)
        rho_fine = np.where(known, solved, linear)
        m, P = cell_profiles(levels, r_fine, rho_fine)
        shells = np.diff(m)
        before, share = share, np.average(0.5 * (phi[1:] + phi[:-1]), weights=shells)
        # Estimated error of the melt mass: that of the integral of rho (phi - share)
        errors = trapezoid_errors(r_fine, 4.0 * np.pi * r_fine**2 * rho_fine * (phi - share))
        tolerance = MELT_RTOL * max(min(share, 1.0 - share), TRACE_SHARE)
        limit = tolerance * np.sum(shells)
        if np.sum(errors) <= limit and abs(share - before) <= tolerance:
            if not known.all():
                log.warning('no mantle density at %d of %d radii', np.sum(~known), known.size)
            return float(share)
        halves = 0.5 * (r_fine[1:] + r_fine[:-1])[errors > limit / len(errors)]
        finer = np.sort(np.concatenate([r_fine, halves]))
        if len(finer) > MAX_RADII:
            break
        r_fine, P = finer, np.interp(finer, r_fine, P)
    raise RuntimeError(
        f'no melt share within {MELT_RTOL} in {MAX_GRIDS} grids of at most {MAX_RADII} radii'
    )


def row_phases(hf_row: dict) -> tuple[float, float]:
    """Mantle mass [kg] and melt share [1] of the row; without mantle mass both are 0.

    The phase masses of Aragog use its own EOS (about 7 % denser than the wet mantle), so they
    serve only where ``M_mantle`` or ``Phi_global`` is missing.
    """
    mantle = float(hf_row.get('M_mantle', 0.0))
    if mantle > 0.0 and 'Phi_global' in hf_row:
        return mantle, min(max(float(hf_row['Phi_global']), 0.0), 1.0)
    melt = float(hf_row.get('M_mantle_liquid', 0.0))
    mantle = melt + float(hf_row.get('M_mantle_solid', 0.0))
    return (mantle, melt / mantle) if mantle > 0.0 else (0.0, 0.0)


def expected_melt_share(
    outdir,
    hf_row,
    melting_curves,
    temperature=None,
    T_radii=(),
    density=None,
    surface_pressure=0.0,
) -> float:
    """Melt share [1] of the structure to solve, from the temperature that it will take.

    The pressures are those of the last structure, at the same radius. Without a temperature
    source, or an earlier structure with complete levels, it is the melt share of the row. The same
    holds for a file with 1 gravity (``scalar_gravity_override``), which hides the enclosed mass.

    Parameters
    ----------
    outdir : str
        Run directory; ``data/zalmoxis_output.dat`` holds the last structure.
    hf_row : dict
        Helpfile row with the phase masses.
    melting_curves : tuple of callable
        Solidus and liquidus temperature [K] at a pressure [Pa].
    temperature, T_radii : callable or None, array_like, optional
        The source of the solve, from ``temperature_source``.
    density : callable or None, optional
        Mantle density, as in ``melt_share``, with the mass fractions that the row gives.
    surface_pressure : float, optional
        Lowest pressure [Pa] of a level; the outermost levels of the file can be at 0 Pa.
    """
    path = os.path.join(outdir, 'data', 'zalmoxis_output.dat')
    levels = np.empty((0, 4))
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        with contextlib.suppress(ValueError):  # a line without 4 numbers
            levels = np.loadtxt(path, usecols=(0, 1, 2, 3), ndmin=2)
    r, P, rho, gravity = levels.T
    complete = len(levels) > 1 and np.all(np.isfinite(levels))
    if temperature is None or not complete or np.all(gravity == gravity[0]):
        return row_phases(hf_row)[1]
    columns = (r, gravity * r**2 / const_G, np.maximum(P, surface_pressure), rho)
    return melt_share(columns, melting_curves, temperature, T_radii, density)


def booked_masses(hf_row: dict, h2_in_density: bool = True) -> dict:
    """Mass [kg] that the melt and the solid must hold, as ``{component: (melt, solid)}``.

    The masses are those of the row, which belong to the melt fraction of the row before,
    ``_Phi_global_prev``. Rock that melted in the step gives the melt its volatiles in
    proportion to its mass. Melt that froze leaves its volatiles to the outgassing of the same
    step, so the rest keeps its mass fraction. At a melt fraction at or below
    ``_Phi_frozen_below`` the step has no volatile exchange, and the whole mass stays.

    Species without dissolved mass are left out, and H2 without ``h2_in_density``.

    Raises
    ------
    ValueError
        If ``M_mantle`` is positive and one of the melt fractions is not finite.
    """
    # Shares [1] of the melt and of the solid of the row before
    stays, remelted, unmelted = 1.0, 0.0, 1.0
    if float(hf_row.get('M_mantle', 0.0)) > 0.0 and 'Phi_global' in hf_row:
        phi = float(hf_row['Phi_global'])
        before = float(hf_row.get('_Phi_global_prev', phi))
        if not (np.isfinite(phi) and np.isfinite(before)):
            raise ValueError(f'melt fraction not finite: {phi!r}, row before {before!r}')
        phi, before = min(max(phi, 0.0), 1.0), min(max(before, 0.0), 1.0)
        remelted = remelted_fraction(before, phi)
        # 1 - remelted loses its digits when little solid is left
        unmelted = (1.0 - phi) / (1.0 - before) if phi > before else 1.0
        if phi > hf_row.get('_Phi_frozen_below', -1.0):
            stays = phi / max(phi, before) if phi > 0.0 else 0.0

    booked = {}
    for species, name in VOLATILE_EOS_MAP.items():
        if species == 'H2' and not h2_in_density:
            continue
        melt = float(hf_row.get(f'{species}_kg_liquid', 0.0))
        solid = float(hf_row.get(f'{species}_kg_solid', 0.0))
        if not melt + solid <= 0.0:  # a NaN goes on, so allot refuses it
            booked[name] = (stays * melt + remelted * solid, unmelted * solid)
    return booked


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


def mass_fractions(masses: dict, mantle: float, share: float) -> tuple[dict, dict]:
    """Volatile mass fractions [1] of the melt and of the solid that hold ``masses``.

    Parameters
    ----------
    masses : dict
        ``{component: (melt, solid)}`` in kg, from ``allot``.
    mantle, share : float
        Mantle mass [kg] and melt share [1]; an absent phase gets 0.
    """
    phases = (share * mantle, (1.0 - share) * mantle)
    return tuple(
        {name: kg[i] / phase if phase > 0.0 else 0.0 for name, kg in masses.items()}
        for i, phase in enumerate(phases)
    )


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
    melt, solid = mass_fractions(allotted, mantle, share)
    profile.w_liquid.update(melt)
    profile.w_solid.update(solid)


def held_error(profile, booked: dict, mantle: float, share: float) -> float:
    """Largest error [1] of the mass of a species that the melt, the solid or both hold.

    The held mass is the mass fraction of ``profile`` times the phase mass of the solved
    structure, and the right mass that of ``allot`` for this structure. The error is relative to
    the booked mass of the species in both phases.
    """
    phases = (share * mantle, (1.0 - share) * mantle)
    errors = [0.0]
    for name, right in allot(booked, mantle, share).items():
        held = (phases[0] * profile.w_liquid[name], phases[1] * profile.w_solid[name])
        if sum(right) > 0.0:
            pairs = [*zip(held, right), (sum(held), sum(right))]
            errors += [abs(h - m) / sum(right) for h, m in pairs]
    return max(errors)
