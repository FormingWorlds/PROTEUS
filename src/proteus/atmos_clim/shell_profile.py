"""Last converged AGNI column, for the surface pressure at which it holds the gas of a row.

The outgassing step runs before the atmosphere step. It lays the temperature and density of
this column under another surface pressure and gets the mass factor there without a new solve
(:func:`proteus.outgas.mass_factor.find_mass_factor`).
"""

from __future__ import annotations

import logging
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from proteus.atmos_clim.gas_shell import column_profile, factor_with_ground_water

if TYPE_CHECKING:
    import pandas as pd

    from proteus.atmos_clim.common import Atmos_t

log = logging.getLogger('fwl.' + __name__)


class ShellProfile(NamedTuple):
    """Last converged AGNI column, to find the gas mass that it holds at another pressure."""

    p: np.ndarray  # pressure from the ground upwards [Pa]
    temp: np.ndarray  # temperature at ``p`` [K]
    r_specific: np.ndarray  # pressure over density and temperature at ``p`` [J kg-1 K-1]
    gas_share: float  # share of the surface pressure that the gas carries [1]
    kg_per_mol: float  # mean molar mass of the gas [kg mol-1]


def shell_profile(atmos, hf_row: dict) -> ShellProfile | None:
    """Profile of an AGNI column with gas; None where it holds a value that is no gas state."""
    p_surf = float(hf_row['P_surf']) * 1e5  # bar -> Pa
    column = column_profile(atmos, p_surf)
    if column is None:
        return None
    p, temp, r_specific, p_gas = column
    return ShellProfile(p, temp, r_specific, p_gas / p_surf, float(hf_row['atm_kg_per_mol']))


def factor_at_pressure(profile: ShellProfile, hf_row: dict, p_surf: float) -> float:
    """Mass factor c [1] of ``profile`` under another surface pressure.

    The ground keeps its temperature, so each level keeps its share of the surface pressure and
    its temperature. The density follows from p/(rho T), which belongs to the pressure: it goes
    with 1 over the molar mass, and below the ground of the column its logarithm goes on with the
    slope in ln(p) between the 2 lowest cells. The gas keeps its share of the surface pressure
    over water on the ground.

    Parameters
    ----------
    profile : ShellProfile
        The last converged column.
    hf_row : dict
        Helpfile row; read for ``R_int``, ``hill_radius`` [m], ``gravity`` [m s-2] and
        ``atm_kg_per_mol``.
    p_surf : float
        Surface pressure [bar].
    """
    p = profile.p * (p_surf * 1e5 * profile.gas_share / profile.p[0])
    x, x_known, ln_r = -np.log(p), -np.log(profile.p), np.log(profile.r_specific)
    # Points 1 and 3 are the centres of the 2 lowest cells, where the density is known
    slope = (ln_r[1] - ln_r[3]) / (x_known[1] - x_known[3])
    ln_r_new = np.interp(x, x_known, ln_r) + slope * np.minimum(x - x_known[0], 0.0)
    r_specific = np.exp(ln_r_new) * profile.kg_per_mol / float(hf_row['atm_kg_per_mol'])
    p_over_rho = profile.temp * r_specific
    return factor_with_ground_water(p, p_over_rho, hf_row, profile.gas_share)[0]


def store_shell_profile(atmos_o: Atmos_t, hf_row: dict) -> None:
    """Keep the AGNI column of a converged solve.

    A rejected solve and a column with an unusable value leave the one before. A transparent
    column is collapsed and one without gas has no mass, so these clear it.
    """
    if not atmos_o.converged:
        return
    if not float(hf_row['P_surf']) > 0.0 or bool(atmos_o._atm.transparent):
        atmos_o.shell_profile = None
        return
    atmos_o.shell_profile = shell_profile(atmos_o._atm, hf_row) or atmos_o.shell_profile


def restore_shell_profile(atmos_o: Atmos_t, hf_all: pd.DataFrame, output_dir: str) -> None:
    """Read the last converged AGNI column of a resumed run from its snapshot.

    Without that snapshot (``params.out.write_mod`` above 1), or with one that cannot be read,
    nothing is restored. The first row then starts from the factor of the row before.
    """
    from netCDF4 import Dataset

    from proteus.atmos_clim.common import ncdf_flag_to_bool
    from proteus.atmos_clim.escape_profile import converged_snapshot

    found = converged_snapshot(hf_all, output_dir)
    if found is None or not os.path.isfile(found[1]):
        log.info('Resume: no snapshot of a converged AGNI column for the surface pressure')
        return
    row, path, _ = found
    try:
        with Dataset(path) as ds:
            column = {key: np.array(ds[key][:]) for key in ('p', 'pl', 'tmp', 'tmpl')}
            column |= {'layer_ρ': np.array(ds['density'][:]), 'p_boa': column['pl'][-1]}
            column['transparent'] = ncdf_flag_to_bool(ds['transparent'])
    except (IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        log.warning('Resume: AGNI column not restored from %s: %s', path, exc)
        return
    if row['P_surf'] > 0.0 and not column['transparent']:
        atmos_o.shell_profile = shell_profile(SimpleNamespace(**column), row)
