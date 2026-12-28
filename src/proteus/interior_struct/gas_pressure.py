"""Pressure of the gas on the mantle between two structure solves.

With ``interior_struct.zalmoxis.gas_pressure = 'follow'`` each pressure of the Aragog mantle is that
of the last Zalmoxis solve plus the change of the surface pressure since this solve,

    P(r) = P_solve(r) + P_surf(now) - P_surf(solve),

because in hydrostatic balance the gas adds its weight equally at every depth at fixed masses and
radii (Seager et al. 2007, Eqs. 1 and 2, doi:10.1086/521346). The solve writes its surface pressure
as the last line of ``zalmoxis_output.dat``, and Aragog adds the change when it reads the file. The
core of ``core_bc = 'core_module'`` keeps the pressure of the solve; the ``energy_balance`` core has
the temperature of the lowest mantle node and moves with it.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.constants import atm, bar
from scipy.interpolate import PchipInterpolator

if TYPE_CHECKING:
    from proteus.config import Config

TOP_TOLERANCE = 5.0e5  # largest error of the pressure of the top node [Pa]
NODE_TOLERANCE = 1.0e3  # largest error of the shifted pressure of the file in a node [Pa]


def surface_pressure_line(pressure: float) -> str:
    """Last line of ``zalmoxis_output.dat``: the surface pressure [Pa] of its solve."""
    return f'# surface_pressure_Pa = {pressure:.17g}\n'


def surface_pressure_now(config: Config, hf_row: dict) -> float | None:
    """Surface pressure [Pa] of ``hf_row`` that the mantle follows; None where it keeps the
    pressures of the last solve. A solve on the same row uses the same value, but takes the gas of
    the start again where the planet lost all its gas; the mantle then gets 1 atm."""
    from proteus.interior_struct.zalmoxis import _get_target_surface_pressure

    if config.interior_struct.zalmoxis.gas_pressure != 'follow':
        return None
    pressure = float(hf_row.get('P_surf', math.nan))
    if hf_row.get('Time', 0.0) <= 0.0 or 0.0 < pressure < math.inf:
        return _get_target_surface_pressure(config, hf_row)
    return atm if pressure == 0.0 else pressure  # Aragog refuses all but a finite number >= 0


def row_of_last_step(config: Config, hf_row: dict, hf_all: pd.DataFrame | None) -> dict:
    """Return the row with the surface pressure [bar] used by its interior step.

    Outgassing follows the step, so replay starts at the previous row's pressure.
    Return the original object when there is no gas update to replay, including
    after an impact. The caller uses object identity to decide whether to replay.
    """
    if config.interior_struct.zalmoxis.gas_pressure != 'follow' or not config.params.resume:
        return hf_row
    if hf_all is None or len(hf_all) < 2:
        return hf_row
    before = hf_all.iloc[-2]
    if before.get('n_impacts_applied', 0.0) != hf_row.get('n_impacts_applied', 0.0):
        return hf_row
    return {**hf_row, 'P_surf': surface_pressure_now(config, before) / bar}


def check_gas_pressure(config: Config, hf_row: dict, solver) -> None:
    """Check that each node and cell of the mantle holds the change of the surface pressure once.

    Each must be at ``max(P_solve(r) + P_surf(now) - P_surf(solve), P_surf(now))`` [Pa], with
    ``P_solve(r)`` of the structure file and ``P_surf(now)`` of ``hf_row``, and the top node at
    ``P_surf(now)``. Without a change, or in a file that does not name the surface pressure of its
    solve, the pressures are those of the file and are not checked.

    Raises
    ------
    RuntimeError
        When a pressure is wrong or not finite.
    """
    now = surface_pressure_now(config, hf_row)
    if now is None:
        return
    mesh = solver.parameters.mesh
    solved = mesh.eos_surface_pressure
    if solved is None or now == solved:
        return
    radii = np.append(solver._r_basic_flat, solver._r_stag_flat)
    pressure = np.append(solver._P_basic_flat, solver._P_stag_flat)
    at_solve = PchipInterpolator(mesh.eos_radius, mesh.eos_pressure)(radii)
    error = np.max(np.abs(pressure - np.maximum(at_solve + now - solved, now)))
    top = solver._P_basic_flat[-1] - now
    if not (error <= NODE_TOLERANCE and abs(top) <= TOP_TOLERANCE):
        raise RuntimeError(
            f'The surface pressure went from {solved:.6e} Pa at the structure solve to '
            f'{now:.6e} Pa, but the pressure of the mantle is wrong by up to {error:.3e} Pa, '
            f'and by {top:.3e} Pa at the top.'
        )
