"""Pressure of the gas on the mantle between two structure solves.

With ``interior_struct.zalmoxis.gas_pressure = 'follow'`` each pressure of the Aragog mantle is that
of the last Zalmoxis solve plus the change of the surface pressure since this solve,

    P(r) = P_solve(r) + P_surf(now) - P_surf(solve),

because in hydrostatic balance the gas adds its weight equally at every depth at fixed masses and
radii: Seager et al. (2007, doi:10.1086/521346), Eqs. 1 and 2. The solve writes its surface pressure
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


def row_of_last_step(config: Config, hf_row: dict, hf_all: pd.DataFrame | None) -> dict | None:
    """Return ``hf_row`` with the surface pressure [bar] that its interior step used.

    Outgassing follows the step, so this is the pressure of the row before, and a resume repeats
    the change to that of ``hf_row``. None where there is nothing to repeat, as after an impact.
    """
    if config.interior_struct.zalmoxis.gas_pressure != 'follow' or not config.params.resume:
        return None
    if hf_all is None or len(hf_all) < 2:
        return None
    before = hf_all.iloc[-2]
    if before.get('n_impacts_applied', 0.0) != hf_row.get('n_impacts_applied', 0.0):
        return None
    return {**hf_row, 'P_surf': surface_pressure_now(config, before) / bar}


def check_gas_pressure(config: Config, hf_row: dict, solver) -> None:
    """Check that each node and cell of the mantle holds the change of the surface pressure once.

    Each must be at ``max(P_solve(r) + P_surf(now) - P_surf(solve), P_surf(now))`` [Pa], with
    ``P_solve(r)`` of the structure file and ``P_surf(now)`` of ``hf_row``, and the top node at
    ``P_surf(now)``. Without a change each must be at ``P_solve(r)``, whose top can lie below the
    gas. Not checked for a file that does not name the surface pressure of its solve.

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
    if solved is None:
        return
    radii = np.append(solver._r_basic_flat, solver._r_stag_flat)
    pressure = np.append(solver._P_basic_flat, solver._P_stag_flat)
    want, top = PchipInterpolator(mesh.eos_radius, mesh.eos_pressure)(radii), 0.0
    if now != solved:
        want = np.maximum(want + now - solved, now)
        top = solver._P_basic_flat[-1] - now
    error = np.max(np.abs(pressure - want))
    if not (error <= NODE_TOLERANCE and abs(top) <= TOP_TOLERANCE):
        raise RuntimeError(
            f'The surface pressure went from {solved:.6e} Pa at the structure solve to '
            f'{now:.6e} Pa, but the pressure of the mantle is wrong by up to {error:.3e} Pa, '
            f'and by {top:.3e} Pa at the top.'
        )
