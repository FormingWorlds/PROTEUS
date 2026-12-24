"""Structure of a planet after a giant impact, at the temperature of its re-melted mantle.

The structure solve of an impact puts the whole mantle on the molten adiabat, or on a linear
temperature guess, before the re-melt decides which part of the mantle melts. The interior
solver keeps the entropy of each cell and gives the cell the same share of the mantle mass in
the grown planet. :func:`carry_to_structure` moves the stored profiles there, and
:func:`settle_structure_after_impact` solves the structure again until it has the temperature
of these cells.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from proteus.interior_energetics.adiabat import mesh_path, read_mantle_mesh

if TYPE_CHECKING:
    from proteus.config import Config
    from proteus.interior_energetics.common import Interior_t

log = logging.getLogger('fwl.' + __name__)

# Mean relative difference of the structure and interior temperatures that needs no new solve.
IMPACT_T_RTOL = 5.0e-3

# Largest number of structure solves after one impact, besides the solve that adds its mass.
IMPACT_MAX_SOLVES = 3


def mass_below(radius: np.ndarray, density: np.ndarray) -> np.ndarray:
    """Mass [kg] between the first level and each level.

    The integral of ``4 pi r^2 rho`` is exact for a density that is linear between the levels.

    Parameters
    ----------
    radius : np.ndarray
        Radius of the levels [m], strictly ascending.
    density : np.ndarray
        Density at the levels [kg m-3].
    """
    slope = np.diff(density) / np.diff(radius)
    at_centre = density[:-1] - slope * radius[:-1]
    shells = at_centre * np.diff(radius**3) / 3.0 + slope * np.diff(radius**4) / 4.0
    return 4.0 * np.pi * np.concatenate(([0.0], np.cumsum(shells)))


def _structural_cell_mass(solver) -> np.ndarray:
    """Mass [kg] of each Aragog cell in the structure its mesh was built on, from the CMB up."""
    density = np.asarray(solver.evaluator.mesh.staggered_effective_density, dtype=float)
    return density.ravel() * np.asarray(solver._volume_flat, dtype=float).ravel()


def carry_to_structure(
    dirs: dict, config: Config, hf_row: dict, interior_o: Interior_t
) -> None:
    """Move the stored Aragog profiles to the structure of the row, in place.

    Each cell keeps its entropy and its share of the mantle mass, as in the next interior
    solve on the mass-coordinate mesh. Its boundaries, mass, density and pressure come from the
    structure file, and its temperature from the entropy at the new pressure.

    Parameters
    ----------
    dirs : dict
        Run directories; ``output`` holds the structure file.
    config : Config
        Model configuration.
    hf_row : dict
        Current helpfile row, which the structure file must match.
    interior_o : Interior_t
        Interior state; ``radius`` [m], ``mass`` [kg], ``density`` [kg m-3], ``pres`` [Pa] and
        ``temp`` [K] are replaced.
    """
    solver = interior_o.aragog_solver
    mantle = read_mantle_mesh(config, dirs['output'], hf_row)
    below = mass_below(mantle.radius, mantle.density)

    cells = _structural_cell_mass(solver)
    share = np.concatenate(([0.0], np.cumsum(cells))) / np.sum(cells)
    radius = np.cbrt(np.interp(share, below / below[-1], mantle.radius**3))
    middle = 0.5 * (radius[:-1] + radius[1:])

    interior_o.radius = radius
    interior_o.mass = np.diff(share) * below[-1]
    interior_o.density = interior_o.mass / (4.0 / 3.0 * np.pi * np.diff(radius**3))
    interior_o.pres = np.interp(middle, mantle.radius, mantle.pressure)
    # Constant properties have no entropy table, and their T does not depend on pressure.
    if solver.entropy_eos is not None:
        temp = solver.entropy_eos.temperature(interior_o.pres, interior_o._last_entropy)
        interior_o.temp = np.asarray(temp, dtype=float).ravel()


def follow_structure(dirs: dict, config: Config, hf_row: dict, interior_o: Interior_t) -> None:
    """Move the stored Aragog profiles to the structure of the row, where they are not on it.

    A step without an interior solve leaves them on the structure of the last solve, whose
    outer radius is not ``R_int`` [m] of the row. The arguments are those of
    :func:`carry_to_structure`.
    """
    if not np.isclose(np.max(interior_o.radius), hf_row['R_int'], rtol=1.0e-6, atol=0.0):
        carry_to_structure(dirs, config, hf_row, interior_o)


def temperature_misfit(outdir: str, interior_o: Interior_t) -> float:
    """Mean relative difference [1] of the structure temperature and the cell temperature.

    The mean of the absolute difference, weighted with the mass of the cells. The temperature
    jumps at the melt front of a partial re-melt, where the levels of the structure cannot
    follow it; an rms would count this one cell as much as all others together.
    """
    radius, temp = np.loadtxt(mesh_path(outdir), usecols=(0, 4), unpack=True)
    middle = 0.5 * (interior_o.radius[:-1] + interior_o.radius[1:])
    miss = np.interp(middle, radius, temp) / interior_o.temp - 1.0
    return float(np.average(np.abs(miss), weights=interior_o.mass))


def settle_structure_after_impact(
    dirs: dict, config: Config, hf_row: dict, interior_o: Interior_t
) -> None:
    """Solve the structure of an impact at the temperature of the re-melted mantle.

    Called after the re-melt, for the Aragog interior on a Zalmoxis structure. The structure
    that the impact solve left is kept where its temperature agrees with the re-melted cells
    (``IMPACT_T_RTOL``), as after a full re-melt of a run that starts on the super-liquidus
    adiabat. The state after the impact then becomes the reference of the structure-update
    triggers.

    A failed solve keeps the last accepted structure and the ``T_magma`` and ``Phi_global``
    references from before the impact, so that a run with structure updates solves again in
    the next step.

    Parameters
    ----------
    dirs : dict
        Run directories.
    config : Config
        Model configuration.
    hf_row : dict
        Current helpfile row, after the re-melt; the structure columns change in place.
    interior_o : Interior_t
        Interior state after the re-melt; its profiles move to the final structure.

    Raises
    ------
    RuntimeError
        If the temperatures still differ after ``IMPACT_MAX_SOLVES`` solves.
    """
    from proteus.interior_energetics.wrapper import (
        _commit_structure_refs,
        update_structure_from_interior,
    )
    from proteus.utils.helper import UpdateStatusfile

    if (config.interior_energetics.module, config.interior_struct.module) != (
        'aragog',
        'zalmoxis',
    ):
        return

    refs = {key: hf_row[key] for key in ('struct_ref_T_magma', 'struct_ref_Phi')}
    for n_solve in range(IMPACT_MAX_SOLVES + 1):
        carry_to_structure(dirs, config, hf_row, interior_o)
        misfit = temperature_misfit(dirs['output'], interior_o)
        log.info(
            '    structure after the impact: %d new solve(s), temperature differs from the '
            're-melted mantle by %.2g (mean)',
            n_solve,
            misfit,
        )
        if misfit <= IMPACT_T_RTOL:
            _commit_structure_refs(hf_row)
            return
        if n_solve == IMPACT_MAX_SOLVES:
            break
        update_structure_from_interior(dirs, config, hf_row, interior_o, force=True)
        if interior_o.structure_stale:
            hf_row.update(refs)
            log.warning('    no new solve after the impact: the last structure stays')
            return
    UpdateStatusfile(dirs, 21)
    raise RuntimeError(
        f'The structure after the impact at t = {hf_row["Time"]:.4e} yr does not take the '
        f'temperature of the re-melted mantle: {misfit:.2g} (mean) after {n_solve} solves, '
        f'limit {IMPACT_T_RTOL:.2g}'
    )
