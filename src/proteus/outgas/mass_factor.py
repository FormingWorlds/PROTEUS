"""Gas mass per surface pressure in the outgassing step.

The outgassing codes take ``M = 4 pi R_int^2 P_surf / gravity`` for the gas mass above the
ground. A hydrostatic shell holds ``c`` times that mass (``atmos_clim.gas_shell``). With
``outgas.spherical_mass`` they get the gravity ``gravity / c`` instead, so that the mass that
belongs to a pressure is the mass of the shell. ``c`` comes from the last AGNI column, the one
of the row before.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

from proteus.utils.constants import gas_list

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)


def _flat_layer_reason(config: Config) -> str:
    """Why every row of this run uses a flat layer; empty when the run uses the shell."""
    if not config.outgas.spherical_mass:
        return 'outgas.spherical_mass = false'
    if config.outgas.module == 'atmodeller':
        return 'atmodeller has no other geometry'
    if config.atmos_clim.module != 'agni':
        return 'only AGNI gives the mass of the shell'
    return ''


def log_mass_rule(config: Config) -> None:
    """Log which gas mass per surface pressure the run uses."""
    reason = _flat_layer_reason(config)
    log.info(
        'Gas mass per surface pressure: %s',
        f'a flat layer ({reason})'
        if reason
        else 'the shell of the last AGNI column (outgas.spherical_mass = true)',
    )


def _valid_factor(factor: float) -> float:
    """Check a mass factor [1] of the helpfile; 0 is no record and gives 1, the flat layer."""
    if not 0.0 <= factor < math.inf:
        raise ValueError(
            f'atm_mass_factor or atm_mass_factor_used is {factor} in the helpfile, no gas mass factor'
        )
    return float(factor) or 1.0


def column_factor(config: Config, hf_row: dict) -> float:
    """Mass factor [1] that the outgassing takes from the last AGNI column.

    It is 1, the flat layer, for the settings of ``_flat_layer_reason`` and before the first
    column. A column whose mass depends on where it ends (``atm_extended``) also gives 1.
    """
    if _flat_layer_reason(config) or hf_row.get('atm_extended', 0.0) != 0.0:
        return 1.0
    return _valid_factor(hf_row.get('atm_mass_factor', 0.0))


def update_mass_factor(config: Config, hf_row: dict, *, initial: bool) -> None:
    """Take the mass factor of this step and move the pressures of the row onto it.

    Called once per step before the outgassing. The gas masses stay as they are and every
    pressure [bar] changes by the ratio of the old to the new factor. This keeps an atmosphere
    in balance that no solve updates in this step (a frozen mantle, a sealed crust).

    Parameters
    ----------
    config : Config
        Configuration object.
    hf_row : dict
        Helpfile row of this iteration; ``atm_mass_factor_used`` and the pressures are updated.
    initial : bool
        Whether the run is in its init stage. A new factor then clears ``O_kg_seed``: the
        oxygen budget is seeded again, and the run starts at the configured fO2.
    """
    old = _valid_factor(hf_row.get('atm_mass_factor_used', 0.0))
    new = column_factor(config, hf_row)
    # After the init stage each row of this version holds a factor
    older_row = not (initial or hf_row.get('atm_mass_factor_used'))
    if older_row and not _flat_layer_reason(config):
        log.warning(
            'The resumed run took the gas mass of a flat layer. It goes on with the shell of '
            'the AGNI column, which can change the pressure; outgas.spherical_mass = false keeps '
            'the flat layer.'
        )
    hf_row['atm_mass_factor_used'] = new
    if new == old:
        return
    for key in ('P_surf', 'P_vol', 'P_vap'):
        hf_row[key] = float(hf_row.get(key, 0.0)) * old / new
    for s in gas_list:
        hf_row[f'{s}_bar'] = float(hf_row.get(f'{s}_bar', 0.0)) * old / new
    if initial:
        hf_row['O_kg_seed'] = 0.0


def gas_gravity(hf_row: dict) -> float:
    """Gravity [m s-2] that ties gas mass to pressure, ``P = M g / (4 pi R_int^2)``.

    ``gravity`` over the mass factor of this step (``atm_mass_factor_used``).
    """
    return float(hf_row['gravity']) / _valid_factor(hf_row.get('atm_mass_factor_used', 0.0))
