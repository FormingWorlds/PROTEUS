"""Gas mass per surface pressure in the outgassing step.

The outgassing codes take ``M = 4 pi R_int^2 P_surf / gravity`` for the gas mass above the
ground. A hydrostatic shell holds ``c`` times that mass (``atmos_clim.gas_shell``). With
``outgas.spherical_mass`` they get the gravity ``gravity / c`` instead, so that the mass that
belongs to a pressure is the mass of the shell. ``c`` comes from the last AGNI column, the one
of the row before.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from proteus.utils.constants import gas_list

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

_PRESSURES = ('P_surf', 'P_vol', 'P_vap', *(f'{s}_bar' for s in gas_list))


def log_mass_rule(config: Config) -> None:
    """Log which gas mass per surface pressure the run uses."""
    if not config.outgas.spherical_mass:
        rule = 'a flat layer'
    elif config.outgas.module == 'atmodeller':
        rule = 'a flat layer, the only one atmodeller has'
    elif config.atmos_clim.module != 'agni':
        rule = 'a flat layer, as only AGNI gives the mass of the shell'
    else:
        rule = 'the shell of the last AGNI column'
    log.info(
        'outgas.spherical_mass = %s: gas mass of %s',
        str(config.outgas.spherical_mass).lower(),
        rule,
    )


def column_factor(config: Config, hf_row: dict) -> float:
    """Mass factor [1] that the outgassing takes from the last AGNI column.

    It is 1, the flat layer, without ``outgas.spherical_mass``, with atmodeller, which has its
    own flat geometry, and before the first column. A column whose mass depends on where it
    ends (``atm_extended``) also gives 1.
    """
    if not config.outgas.spherical_mass or config.outgas.module == 'atmodeller':
        return 1.0
    if hf_row.get('atm_extended', 0.0) == 1.0:
        return 1.0
    return float(hf_row.get('atm_mass_factor', 0.0)) or 1.0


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
    old = float(hf_row.get('atm_mass_factor_used', 0.0)) or 1.0
    new = column_factor(config, hf_row)
    hf_row['atm_mass_factor_used'] = new
    if new == old:
        return
    for key in _PRESSURES:
        hf_row[key] = float(hf_row.get(key, 0.0)) * old / new
    if initial:
        hf_row['O_kg_seed'] = 0.0


def gas_gravity(hf_row: dict) -> float:
    """Gravity [m s-2] that ties gas mass to pressure, ``P = M g / (4 pi R_int^2)``.

    ``gravity`` over the mass factor of this step (``atm_mass_factor_used``; 0 or missing reads as 1,
    the flat layer).
    """
    return float(hf_row['gravity']) / (float(hf_row.get('atm_mass_factor_used', 0.0)) or 1.0)
