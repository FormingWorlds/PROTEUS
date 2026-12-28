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

import pandas as pd
from scipy.constants import atm, bar

if TYPE_CHECKING:
    from proteus.config import Config

TOP_TOLERANCE = 5.0e5  # largest error of the pressure of the top node [Pa]
SUM_TOLERANCE = 1.0e-9  # largest error of the change at the core, relative to its pressure [1]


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
    """``hf_row`` with the surface pressure ``P_surf`` [bar] that its interior step used.

    The step takes the pressure of the row before, as the outgassing comes after it. A resume
    builds the solver at this pressure and then moves it to that of ``hf_row``, so its first step
    books the same compression work as a run without a stop.

    Returns
    -------
    dict
        ``hf_row`` itself where the mantle does not follow the gas, where no row comes before, and
        after a giant impact in the last row, whose structure update is not repeated either.
    """
    if config.interior_struct.zalmoxis.gas_pressure != 'follow' or not config.params.resume:
        return hf_row
    if hf_all is None or len(hf_all) < 2:
        return hf_row
    before = hf_all.iloc[-2]
    if before.get('n_impacts_applied', 0.0) != hf_row.get('n_impacts_applied', 0.0):
        return hf_row
    return {**hf_row, 'P_surf': surface_pressure_now(config, before) / bar}


def check_gas_pressure(config: Config, solver) -> None:
    """Check that the mantle of ``solver`` holds the change of the surface pressure once.

    The top node must be at the surface pressure of now, and the core-mantle boundary must be above
    the pressure of the solve by the change. Without a change the pressures are those of the file.

    Raises
    ------
    RuntimeError
        When one of the 2 pressures is wrong or not finite.
    """
    if config.interior_struct.zalmoxis.gas_pressure != 'follow':
        return
    mesh, pressure = solver.parameters.mesh, solver._P_basic_flat
    now, solved = mesh.gas_pressure_now, mesh.eos_surface_pressure
    if solved is None or now == solved:
        return
    top = float(pressure[-1]) - now
    base = float(pressure[0]) - solver.structure_pressure_cmb - (now - solved)
    if not (abs(top) <= TOP_TOLERANCE and abs(base) <= SUM_TOLERANCE * float(pressure[0])):
        raise RuntimeError(
            f'The surface pressure went from {solved:.6e} Pa at the structure solve to '
            f'{now:.6e} Pa, but the pressure of the mantle is wrong by {top:.3e} Pa at the top '
            f'and by {base:.3e} Pa at the core-mantle boundary.'
        )
