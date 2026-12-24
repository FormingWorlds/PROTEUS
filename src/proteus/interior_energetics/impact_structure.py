"""Structure of the planet after a giant impact, for the Aragog interior on Zalmoxis.

An impact adds rock and melts a share of the mantle. The structure solve of the impact knows the
new mass, but it takes a fully molten mantle and the core temperature from before the impact.
``settle_structure_after_impact`` solves again at the temperature of the re-melted planet, until
the structure and the interior agree.
"""

from __future__ import annotations

import copy
import logging
from typing import TYPE_CHECKING

import numpy as np

from proteus.interior_energetics.adiabat import mesh_path

if TYPE_CHECKING:
    from proteus.config import Config
    from proteus.interior_energetics.common import Interior_t

log = logging.getLogger('fwl.' + __name__)

# Largest relative difference of the structure and interior temperatures, and of new solves, at
# one impact. On a mass grid with re-melts of 2 to 100 % the difference falls below this limit in
# 1 to 3 solves, and the radius is then within 0.03 % of the one that more solves give.
IMPACT_T_RTOL = 5.0e-3
IMPACT_MAX_SOLVES = 3


def state_on_structure(config: Config, hf_row: dict, interior_o: Interior_t):
    """Evaluate the Aragog state on the structure of the row, without a time step.

    The structure update of the next interior solve runs on a copy of the solver: it builds the
    mesh on the structure file and carries the entropy by mantle mass share. The live solver
    keeps its mesh, its state and its heat ledgers for that solve.

    Parameters
    ----------
    config : Config
        Model configuration.
    hf_row : dict
        Current helpfile row, which the structure file belongs to; read only.
    interior_o : Interior_t
        Interior state; its profiles (radius, mass, density, pressure, temperature, melt
        fraction, viscosity, gravity) move to the structure of the row.

    Returns
    -------
    aragog.solver.entropy_solver.SolverOutput
        State of the copied solver on the structure of the row.
    """
    from proteus.interior_energetics.aragog import AragogRunner
    from proteus.interior_energetics.wrapper import evaluate_molten_state

    trial = copy.copy(interior_o)
    trial.aragog_solver = solver = copy.copy(interior_o.aragog_solver)
    solver.parameters = copy.deepcopy(solver.parameters)
    AragogRunner._apply_structure_update(config, dict(hf_row), trial, dt=0.0)
    out = evaluate_molten_state(solver, hf_row)
    AragogRunner._store_profiles(interior_o, out)
    return out


def follow_structure(config: Config, hf_row: dict, interior_o: Interior_t) -> None:
    """Move the profiles to the structure of the row, where a skipped interior solve left them.

    They are on another structure when their outer or inner radius [m] is not ``R_int`` or
    ``R_core`` of the row.
    """
    ends = np.min(interior_o.radius), np.max(interior_o.radius)
    if not np.allclose(ends, (hf_row['R_core'], hf_row['R_int']), rtol=1.0e-6, atol=0.0):
        state_on_structure(config, hf_row, interior_o)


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
) -> bool:
    """Solve the structure of an impact at the temperature of the re-melted planet.

    Called after the re-melt, for the Aragog interior on a Zalmoxis structure. There is at
    least one new solve, because the core of the impact solve has the temperature from before
    the impact. The solves end when the temperatures that the last one used, in the mantle and
    at the top of the core, are within ``IMPACT_T_RTOL`` of the interior on the solved
    structure. This state is then the reference of the structure-update triggers.

    A failed solve keeps the structure before it. With structure updates on,
    ``struct_ref_T_magma`` = 0 in the row makes the structure update of the next time step call
    this function again; without them the run stops, as nothing would correct the structure.

    Parameters
    ----------
    dirs : dict
        Run directories.
    config : Config
        Model configuration.
    hf_row : dict
        Current helpfile row, after the re-melt; the structure columns, ``M_mantle``, the
        columns of the melt state and the ``struct_ref_*`` columns change in place.
    interior_o : Interior_t
        Interior state after the re-melt; its profiles and its rheology move to the final
        structure.

    Returns
    -------
    bool
        False, with nothing changed, for other interior or structure modules.

    Raises
    ------
    RuntimeError
        If the temperatures still differ after ``IMPACT_MAX_SOLVES`` solves, or a solve fails
        in a run without structure updates.
    """
    from zalmoxis.structure_model import core_temperature

    from proteus.interior_energetics.aragog_core_impact import lift_core_again
    from proteus.interior_energetics.wrapper import (
        _commit_structure_refs,
        update_planet_mass,
        update_structure_from_interior,
        write_melt_state,
    )
    from proteus.utils.helper import UpdateStatusfile

    if (config.interior_energetics.module, config.interior_struct.module) != (
        'aragog',
        'zalmoxis',
    ):
        return False

    def evaluate():
        hf_row['M_mantle'] = hf_row['M_int'] - hf_row['M_core']
        update_planet_mass(hf_row)
        lift_core_again(hf_row, interior_o)
        out = state_on_structure(config, hf_row, interior_o)
        write_melt_state(config, hf_row, interior_o, out)
        interior_o.update_rheology(config=config, dirs=dirs)

    hf_row['struct_ref_time'] = hf_row['Time']  # the solves below do not start a repeat
    evaluate()
    for n_solve in range(1, IMPACT_MAX_SOLVES + 1):
        update_structure_from_interior(dirs, config, hf_row, interior_o, force=True)
        if interior_o.structure_stale:
            if config.interior_struct.zalmoxis.update_interval > 0:
                hf_row['struct_ref_T_magma'] = 0.0
                log.warning('    no structure after the impact: the next step solves again')
                return True
            miss = f'solve {n_solve} failed, and this run has no structure updates'
            break
        evaluate()
        mantle = temperature_misfit(dirs['output'], interior_o)
        T_core = core_temperature(hf_row['P_cmb'], interior_o.structure_core_table)
        core = abs(float(T_core) / hf_row['T_cmb'] - 1.0)
        miss = f'{mantle:.2g} in the mantle (mean) and {core:.2g} in the core'
        log.info(
            '    structure after the impact, solve %d: temperature differs from the re-melted '
            'planet by %s',
            n_solve,
            miss,
        )
        if mantle <= IMPACT_T_RTOL and core <= IMPACT_T_RTOL:
            _commit_structure_refs(hf_row)
            return True
    UpdateStatusfile(dirs, 21)
    raise RuntimeError(
        f'The structure after the impact at t = {hf_row["Time"]:.4e} yr does not take the '
        f'temperature of the re-melted planet: {miss} (limit {IMPACT_T_RTOL:.2g}, '
        f'{IMPACT_MAX_SOLVES} solves)'
    )
