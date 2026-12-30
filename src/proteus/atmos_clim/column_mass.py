"""Gas mass of the AGNI column, for ``outgas.surface_pressure = 'column'``."""

from __future__ import annotations

import functools
import logging
import os
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from juliacall import Main as jl

from proteus.utils.helper import UpdateStatusfile, snapshot_path_for_time

if TYPE_CHECKING:
    import pandas as pd

    from proteus.atmos_clim.common import Atmos_t
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

# Share of the column mass in cut-off layers above which a warning is due [1]
CAPPED_WARN_SHARE = 0.01

# Copy every number, number array and dictionary of number arrays of a struct, and write the
# copies back into the same arrays, which other objects may refer to.
_JL_SAVE = """
function (a)
    keep(v) = v isa Number || (v isa AbstractArray && eltype(v) <: Number)
    saved = Any[]
    for f in fieldnames(typeof(a))
        isdefined(a, f) || continue
        v = getfield(a, f)
        if keep(v)
            push!(saved, (f, v, copy(v)))
        elseif v isa AbstractDict && valtype(v) <: Union{Number, AbstractArray{<:Number}}
            push!(saved, (f, v, Dict(k => (x, copy(x)) for (k, x) in v)))
        end
    end
    return saved
end
"""
_JL_RESTORE = """
function (a, saved)
    for (f, v, c) in saved
        if v isa AbstractArray
            copyto!(v, c)
            setfield!(a, f, v)
        elseif v isa AbstractDict
            empty!(v)
            for (k, (x, y)) in c
                v[k] = x isa AbstractArray ? copyto!(x, y) : y
            end
            setfield!(a, f, v)
        else
            setfield!(a, f, c)
        end
    end
end
"""


@functools.cache
def _state_functions():
    """The compiled save and restore functions of the AGNI struct."""
    return jl.seval(_JL_SAVE), jl.seval(_JL_RESTORE)


def column_mass(atmos, hill_radius: float) -> float:
    """Gas mass [kg] of the column on the struct, below its top and ``hill_radius`` [m]."""
    edges = np.minimum(np.asarray(atmos.rl, dtype=float), hill_radius)
    density = np.asarray(getattr(atmos, 'layer_ρ'), dtype=float)
    # r_top^3 - r_base^3 without the cancellation of a layer much thinner than the radius
    top, base = edges[:-1], edges[1:]
    volume = 4.0 / 3.0 * np.pi * (top - base) * (top**2 + top * base + base**2)
    return float(np.sum(density * volume))


def capped_mass_share(atmos, hill_radius: float) -> float:
    """Share of the column mass [1] in and above the lowest layer that AGNI has cut off.

    AGNI limits a half layer to half of ``atmos_clim.agni.hydrograv_maxdr``. A layer at the
    limit and those above it are not in hydrostatic balance, so their mass depends on it.
    """
    centres = np.asarray(atmos.r, dtype=float)
    edges = np.asarray(atmos.rl, dtype=float)
    limit = 0.5 * float(atmos.hydrograv_maxdr) * (1.0 - 1e-6)
    capped = (centres - edges[1:] >= limit) | (edges[:-1] - centres >= limit)
    if not capped.any():
        return 0.0
    base = min(edges[int(np.flatnonzero(capped).max()) + 1], hill_radius)
    total = column_mass(atmos, hill_radius)
    return 1.0 - column_mass(atmos, base) / total if total > 0.0 else 0.0


def warn_capped_column(atmos) -> None:
    """Warn when the layer limit of AGNI affects more than 1 % of the column mass."""
    if bool(atmos.transparent):
        return
    share = capped_mass_share(atmos, float(atmos.hill_radius))
    if share > CAPPED_WARN_SHARE:
        log.warning(
            'AGNI cut off layers that hold %.1f %% of the column mass at '
            'atmos_clim.agni.hydrograv_maxdr = %.3e m. The surface pressure depends on that '
            'limit: raise it, or use more levels.',
            100.0 * share,
            float(atmos.hydrograv_maxdr),
        )


def store_column_profile(atmos_o: Atmos_t) -> None:
    """Keep p [Pa] and T [K] of a converged AGNI column for the next pressure solve."""
    atmos = atmos_o._atm
    if atmos_o.converged and not bool(atmos.transparent):
        atmos_o.column_profile = (list(map(float, atmos.p)), list(map(float, atmos.tmp)))


def _profile_of_run(output_dir: str, hf_all: pd.DataFrame | None, psurf_thresh: float):
    """p [Pa] and T [K] of the newest helpfile row with a converged column and its file.

    Rows below ``psurf_thresh`` [bar] are transparent and hold a collapsed profile.
    """
    from netCDF4 import Dataset

    if hf_all is None or 'atm_converged' not in hf_all:
        return None
    usable = (hf_all['atm_converged'] == 1.0) & (hf_all['P_surf'] >= psurf_thresh)
    for time in hf_all.loc[usable, 'Time'].iloc[::-1]:
        path = snapshot_path_for_time(os.path.join(output_dir, 'data'), time, '_atm.nc')
        if os.path.exists(path):
            with Dataset(path) as ds:
                return ds['p'][:].tolist(), ds['tmp'][:].tolist()
    return None


def trial_column_mass(atmos, config: Config, dirs: dict, hf_row: dict, profile: tuple) -> float:
    """Gas mass [kg] of the column at the surface pressure and composition of the row.

    The column has the temperatures of ``profile`` (p [Pa], T [K]), as in the first guess of
    the next atmosphere solve, and AGNI integrates it upward with its own densities and
    self-gravity. No radiative transfer is run, and the struct is as before on return.
    """
    from proteus.atmos_clim.agni import set_agni_column

    save, restore = _state_functions()
    saved = save(atmos)
    try:
        # Below the threshold the column is transparent; its limit keeps the mass continuous
        p_surf = max(hf_row['P_surf'], config.atmos_clim.agni.psurf_thresh)
        set_agni_column(atmos, config, dirs, hf_row, *profile, p_surf=p_surf)
        jl.AGNI.atmosphere.calc_layer_props_b(atmos)
        mass = column_mass(atmos, float(atmos.hill_radius))
    finally:
        restore(atmos, saved)
    return mass * hf_row['P_surf'] / p_surf


def column_mass_solver(
    atmos_o: Atmos_t,
    config: Config,
    dirs: dict,
    hf_row: dict,
    hf_all: pd.DataFrame | None,
    *,
    init_stage: bool,
) -> Callable[[dict], float] | None:
    """Function of a helpfile row that gives the gas mass [kg] of its column.

    None under ``outgas.surface_pressure = 'thin'``, on the first iteration of a run, and
    while the atmosphere is transparent: the row then keeps its ``atm_mass_ratio``. Without
    any converged column it is None with a warning in the init stage, and after it the run
    stops with a RuntimeError, because the pressure would be that of a thin shell.
    A resumed run has no struct yet at its first outgassing step, so it is set up here, and
    the profile comes from the file of the newest converged row.
    """
    if config.outgas.surface_pressure != 'column':
        return None
    thresh = config.atmos_clim.agni.psurf_thresh
    if hf_all is None or float(hf_all['P_surf'].iloc[-1]) < thresh:
        return None
    if atmos_o.column_profile is None and config.params.resume:
        atmos_o.column_profile = _profile_of_run(dirs['output'], hf_all, thresh)
    if atmos_o.column_profile is None:
        message = 'outgas.surface_pressure = "column" has no converged AGNI column to use'
        if not init_stage:
            UpdateStatusfile(dirs, 22)
            raise RuntimeError(message)
        log.warning('%s; this iteration takes a thin shell', message)
        return None
    if atmos_o._atm is None:
        from proteus.atmos_clim.wrapper import prepare_agni_struct

        prepare_agni_struct(atmos_o, config, dirs, hf_row, hf_all, False)
    if bool(atmos_o._atm.transparent):
        return None
    return lambda row: trial_column_mass(
        atmos_o._atm, config, dirs, row, atmos_o.column_profile
    )
