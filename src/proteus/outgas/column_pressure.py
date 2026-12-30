"""Surface pressure of an atmosphere that is not thin (``outgas.surface_pressure = 'column'``).

A thin shell of mass ``M`` has the surface pressure ``P = M g / (4 pi R_int^2)``. An
extended envelope lies farther out, where the gravity is lower and the area larger, so
the same pressure holds more gas. The ratio of the two masses,

    atm_mass_ratio = M_column(P) / (4 pi R_int^2 P / g),

divides the gravity that the chemistry solver receives. Its partial pressures are then
those at the base of the column, and its masses those of the inventory.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import TYPE_CHECKING

from proteus.utils.constants import gas_list

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# Largest accepted |ln(column mass / atmosphere mass)| of the pressure solve [1]
MASS_RTOL = 1e-4
# Evaluations of the chemistry and of the column in one pressure solve
MAX_EVALS = 40
# Largest step of ln(atm_mass_ratio) in one evaluation [1]
MAX_STEP = 1.5
# End of the density tables of AGNI [bar]
P_TABLE_MAX = 1.0e6
# Column mass over M_atm above which the thin relation warns [1]
THIN_WARN_RATIO = 1.1


def mass_ratio(config: Config, hf_row: dict) -> float:
    """``atm_mass_ratio`` of the row [1]; 1 with the thin relation or where none is recorded.

    A run resumed with ``outgas.surface_pressure = 'thin'`` so drops the ratio of its rows.
    """
    if config.outgas.surface_pressure != 'column':
        return 1.0
    return _stored_ratio(hf_row)


def _stored_ratio(hf_row: dict) -> float:
    """``atm_mass_ratio`` of the row [1], or 1 where it is missing, zero or not finite."""
    ratio = float(hf_row.get('atm_mass_ratio', 0.0))
    return ratio if math.isfinite(ratio) and ratio > 0.0 else 1.0


def atmosphere_mass(hf_row: dict) -> float:
    """Mass of all gases in the atmosphere of the row [kg]."""
    return sum(float(hf_row.get(f'{s}_kg_atm', 0.0)) for s in gas_list)


def solve_column_pressure(
    hf_row: dict, partition: Callable[[], None], column_mass: Callable[[dict], float]
) -> None:
    """Find the ``atm_mass_ratio`` at which the column holds the mass of the atmosphere.

    Each evaluation calls ``partition``, which writes the partial pressures and masses for
    the ratio in the row, and then ``column_mass`` [kg] at that pressure and composition.
    The column mass rises with pressure and the pressure falls with the ratio, so there is
    one solution. A secant search inside a bracket finds it from the ratio of the last row.
    The row holds the state of the accepted ratio on return.

    Raises
    ------
    RuntimeError
        If the search does not converge, or needs a pressure beyond the density tables.
    """

    def mismatch(x: float) -> float:
        hf_row['atm_mass_ratio'] = math.exp(x)
        partition()
        held, mass = column_mass(hf_row), atmosphere_mass(hf_row)
        if not (held > 0.0 and mass > 0.0 and math.isfinite(held)):
            raise RuntimeError(
                f'Cannot match a column of {held:.4e} kg below the Hill radius to an '
                f'atmosphere of {mass:.4e} kg'
            )
        return math.log(held / mass)

    x = math.log(_stored_ratio(hf_row))
    low = high = None  # (x, mismatch) with a positive and with a negative mismatch
    last = None
    for n_eval in range(1, MAX_EVALS + 1):
        f = mismatch(x)
        if abs(f) <= MASS_RTOL:
            break
        if f > 0.0:
            low = (x, f)
        else:
            high = (x, f)
        # The slope is -1 for a thin shell and steeper for an inflated envelope
        slope = -1.0 if last is None or last[0] == x else (f - last[1]) / (x - last[0])
        step = -f / slope if slope < 0.0 else f
        last = (x, f)
        x_new = x + min(max(step, -MAX_STEP), MAX_STEP)
        if low is not None and high is not None and not low[0] < x_new < high[0]:
            x_new = 0.5 * (low[0] + high[0])
        x = x_new
    else:
        raise RuntimeError(
            f'No surface pressure found for the mass of the atmosphere in {MAX_EVALS} evaluations: '
            f'atm_mass_ratio = {hf_row["atm_mass_ratio"]:.6g}, P_surf = {hf_row["P_surf"]:.4e} bar, '
            f'column over atmosphere mass = {math.exp(f):.6g}'
        )
    if hf_row['P_surf'] > P_TABLE_MAX:
        raise RuntimeError(
            f'The atmosphere needs P_surf = {hf_row["P_surf"]:.4e} bar, beyond the density '
            f'tables of AGNI, which end at {P_TABLE_MAX:.0e} bar'
        )
    log.info(
        '    column holds %.3f times the mass of a thin shell (%d evaluations)',
        hf_row['atm_mass_ratio'],
        n_eval,
    )


def warn_thin_shell(config: Config, hf_row: dict) -> bool:
    """Warn when the solved column holds much more gas than the inventory.

    Only under ``outgas.surface_pressure = 'thin'``, and only where the atmosphere module
    records ``M_atm_column``. Returns whether it warned.
    """
    if config.outgas.surface_pressure != 'thin':
        return False
    held, mass = float(hf_row.get('M_atm_column', 0.0)), float(hf_row.get('M_atm', 0.0))
    if not (mass > 0.0 and held > THIN_WARN_RATIO * mass):
        return False
    log.warning(
        'The atmosphere column holds %.2f times the mass of the atmosphere (M_atm_column = %.3e kg, '
        'M_atm = %.3e kg), because P_surf follows from a thin shell. '
        'Set outgas.surface_pressure = "column" for an extended envelope.',
        held / mass,
        held,
        mass,
    )
    return True
