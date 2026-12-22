"""Move the grid of the interior between two structure solves.

Zalmoxis solves the structure of the planet at some rows only. Between two solves the mantle
freezes, the planet contracts and the surface pressure changes, so the grid of the last solve
gets out of date. This module repeats the change of the last solve interval, with the global
melt fraction Phi as the clock. At equal mass fraction f of the mantle, with k the last solve
and k-1 the solve before it::

    q = (Phi - Phi_k) / (Phi_k - Phi_k-1), cut to 0 <= q <= 2
    r(f) = r_k + q (r_k - r_k-1)
    P(f) = P_k + (P_s - P_s,k) + q [(P_k - P_k-1) - (P_s,k - P_s,k-1)]

P_s is the surface pressure. A load on the surface moves the pressure of all layers of fixed
mass and radius by the same amount, because dP/dm = -G m / (4 pi r^4) holds no pressure (the
hydrostatic equation in mass coordinates, Zhang & Rogers 2022, doi 10.3847/1538-4357/ac8e65).
Phi and P_s are the values expected at the end of the step.

The slid grid replaces ``zalmoxis_output.dat``, so that file always holds the grid of the row.
A file that is not the grid written last is a new solve.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from proteus.config import Config
from proteus.utils.helper import atomic_target
from proteus.utils.phys import surface_gravity

log = logging.getLogger('fwl.' + __name__)

Q_MAX = 2.0  # largest q: the last interval is repeated at most twice [1]
MIN_PHI_CHANGE = 1e-6  # smallest change of Phi between 2 solves that can be a clock [1]
MIN_PHI_CHANGE_REL = 0.01  # the same as a share of Phi at the last solve [1]
MASS_MISFIT_MAX = 1e-3  # largest mass error of the slid layers before they are scaled [1]


@dataclass(frozen=True)
class StructureSolve:
    """One structure solve.

    ``mesh`` has one row per node from the CMB to the surface: radius [m], pressure [Pa],
    density [kg m-3], gravity [m s-2], temperature [K]. ``Phi`` is the global melt fraction
    [1] at the solve, NaN for a structure that no interval can start from (the initial
    condition, a giant impact). ``P_center`` is the central pressure [Pa].
    """

    mesh: np.ndarray
    Phi: float
    P_center: float


@dataclass(frozen=True)
class StructureSlide:
    """The last 2 solves, the grid in force and the structure keys of its helpfile row."""

    solve: StructureSolve
    before: StructureSolve | None
    grid: np.ndarray
    row: dict
    n_impacts: float


def slides(config: Config) -> bool:
    """Whether the grid moves between the structure solves of this run."""
    return config.interior_struct.zalmoxis.slide_between_updates is True


def _cumulative_mass(mesh: np.ndarray) -> np.ndarray:
    """Mantle mass below each node [kg], by the trapezoidal rule in radius."""
    dm_dr = 4.0 * np.pi * mesh[:, 0] ** 2 * mesh[:, 2]
    return np.r_[0.0, np.cumsum(0.5 * (dm_dr[1:] + dm_dr[:-1]) * np.diff(mesh[:, 0]))]


def interval_fraction(
    Phi: float, solve: StructureSolve, before: StructureSolve | None
) -> float:
    """Position q [1] of the melt fraction ``Phi`` in units of the last solve interval.

    0 at the last solve and 1 when Phi has changed again by as much as in the last interval.
    0 as well without an earlier solve, when Phi moves back, and when Phi changed too little
    in the last interval to be its clock, as in a mantle that is molten throughout.
    """
    change = np.nan if before is None else solve.Phi - before.Phi
    if not abs(change) > max(MIN_PHI_CHANGE, MIN_PHI_CHANGE_REL * solve.Phi):
        return 0.0
    return float(np.clip((Phi - solve.Phi) / change, 0.0, Q_MAX))


def slid_mesh(
    solve: StructureSolve, before: StructureSolve | None, q: float, P_surf: float
) -> np.ndarray:
    """Grid of the last solve, moved by ``q`` intervals and to the surface pressure ``P_surf``.

    The layers keep their mass, so the density follows from their volume and the gravity
    from the radius. The 2 solves can have other nodes: a monotone cubic reads the earlier one
    at the mass fractions of the last. The temperature column is that of the solve.

    Parameters
    ----------
    solve, before : StructureSolve
        The last solve and the one before it (None: only the surface load moves).
    q : float
        Position in units of the last interval [1], see :func:`interval_fraction`.
    P_surf : float
        Surface pressure [Pa].

    Returns
    -------
    np.ndarray
        Grid with the columns of ``StructureSolve.mesh``.

    Raises
    ------
    RuntimeError
        If q is outside 0..2, the radius does not rise or the pressure does not fall
        outwards, a value is not finite, or the layers miss the mass of the solve.
    """
    old, mesh = solve.mesh, solve.mesh.copy()
    if q != 0.0 and before is not None:
        mass, mass_before = _cumulative_mass(old), _cumulative_mass(before.mesh)
        f, f_before = mass / mass[-1], mass_before / mass_before[-1]
        dr, dP = (old[:, :2] - PchipInterpolator(f_before, before.mesh[:, :2])(f)).T
        mesh[:, 0] += q * dr
        mesh[:, 1] += q * (dP - dP[-1])
        volume_old, volume = (np.gradient(r**3, edge_order=2) for r in (old[:, 0], mesh[:, 0]))
        mesh[:, 2] *= volume_old / volume
        mesh[:, 3] *= (old[:, 0] / mesh[:, 0]) ** 2
        scale = mass[-1] / _cumulative_mass(mesh)[-1]
        mesh[:, 2] *= scale
    else:
        scale = 1.0
    if P_surf != old[-1, 1]:
        mesh[:, 1] += P_surf - old[-1, 1]
        mesh[-1, 1] = P_surf
    if not (
        0.0 <= q <= Q_MAX
        and np.isfinite(mesh).all()
        and (np.diff(mesh[:, 0]) > 0.0).all()
        and (np.diff(mesh[:, 1]) < 0.0).all()
        and mesh[-1, 1] >= 0.0
        and abs(scale - 1.0) <= MASS_MISFIT_MAX
    ):
        raise RuntimeError(
            f'The grid between two structure solves is not a hydrostatic mantle: q = {q!r}, '
            f'P_surf = {P_surf!r} Pa, smallest radius step {np.diff(mesh[:, 0]).min():.3e} m, '
            f'largest pressure step {np.diff(mesh[:, 1]).max():.3e} Pa, mass of the layers / '
            f'mass of the solve = {1.0 / scale:.6f}.'
        )
    return mesh


def state_at_step_end(
    hf_row: dict, hf_all: pd.DataFrame | None, dt: float
) -> tuple[float, float]:
    """Melt fraction [1] and surface pressure [bar] expected at the end of the next step.

    Linear continuation of the last rows (the first-order predictor of Piperno & Farhat
    2000, Eq. 2) over the real step. The change is read over at least half of ``dt``, so a
    short last row is not extrapolated far. Rows before the last giant impact do not count.
    Phi stays in 0..1 and the surface pressure within a factor of 2 of the row. A value that
    is not finite raises a RuntimeError.

    Parameters
    ----------
    hf_row : dict
        Row the step starts from.
    hf_all : pandas.DataFrame or None
        Helpfile table up to that row.
    dt : float
        Length of the step [yr].
    """
    now = np.array([hf_row['Time'], hf_row['Phi_global'], hf_row['P_surf']], dtype=float)
    Phi, P_surf = now[1], now[2]
    if hf_all is not None and dt > 0.0:
        columns = hf_all['Time'], hf_all['Phi_global'], hf_all['P_surf']
        rows = np.column_stack(columns).astype(float)
        same = hf_all['n_impacts_applied'].to_numpy(dtype=float) == hf_row['n_impacts_applied']
        earlier = rows[same & (rows[:, 0] <= now[0] - 0.5 * dt)]
        if len(earlier):
            span, dPhi, dP = now - earlier[-1]
            Phi = np.clip(Phi + dt / span * dPhi, 0.0, 1.0)
            P_surf = np.clip(P_surf + dt / span * dP, 0.5 * now[2], 2.0 * now[2])
    if not (np.isfinite(Phi) and np.isfinite(P_surf)):
        raise RuntimeError(
            f'No grid for the step from t = {now[0]:.6e} yr: Phi_global = {Phi}, '
            f'P_surf = {P_surf} bar at its end.'
        )
    return float(Phi), float(P_surf)


def slide_structure(
    config: Config,
    hf_row: dict,
    hf_all: pd.DataFrame | None,
    state: StructureSlide | None,
    dt: float,
    mesh_file: str,
) -> StructureSlide:
    """Move the grid in ``mesh_file`` and the structure of the row to the end of the step.

    Parameters
    ----------
    config : Config
        Model configuration.
    hf_row : dict
        Row the step starts from. Its ``R_int`` and ``R_core`` [m], ``P_cmb`` and
        ``P_center`` [Pa], ``gravity`` [m s-2] and ``struct_slide_q`` [1] are set.
    hf_all : pandas.DataFrame or None
        Helpfile table up to that row.
    state : StructureSlide or None
        State of the last step, None at the start.
    dt : float
        Length of the step [yr].
    mesh_file : str
        Path of ``zalmoxis_output.dat``; the slid grid replaces it.

    Returns
    -------
    StructureSlide
        State of this step.
    """
    from proteus.interior_struct.zalmoxis import _get_target_surface_pressure

    mesh, impacts = np.loadtxt(mesh_file), float(hf_row['n_impacts_applied'])
    if state is None or state.n_impacts != impacts:
        solve, before = StructureSolve(mesh, np.nan, float(hf_row['P_center'])), None
    elif not np.array_equal(mesh, state.grid):
        Phi_solve = float(hf_row['struct_ref_Phi'])
        solve, before = StructureSolve(mesh, Phi_solve, float(hf_row['P_center'])), state.solve
    else:
        solve, before = state.solve, state.before

    Phi, P_surf = state_at_step_end(hf_row, hf_all, dt)
    q = interval_fraction(Phi, solve, before)
    P_top = _get_target_surface_pressure(config, {**hf_row, 'P_surf': P_surf})  # [Pa]
    grid = slid_mesh(solve, before, q, P_top)
    write_mesh_file(mesh_file, grid)

    R_core, R_int, P_cmb = float(grid[0, 0]), float(grid[-1, 0]), float(grid[0, 1])
    # A core of fixed mass that contracts by the factor x in radius has x^-4 times the pressure
    # difference from its centre to the CMB (dP/dm = -G m / (4 pi r^4)).
    contraction = float(solve.mesh[0, 0]) / R_core
    P_core = solve.P_center - float(solve.mesh[0, 1])
    hf_row['R_int'] = R_int
    hf_row['R_core'] = R_core
    hf_row['gravity'] = surface_gravity(float(hf_row['M_int']), R_int)
    hf_row['core_density'] = float(hf_row['M_core']) / (4.0 / 3.0 * np.pi * R_core**3)
    hf_row['P_cmb'] = P_cmb
    hf_row['P_center'] = P_cmb + P_core * contraction**4
    hf_row['struct_slide_q'] = q
    row = {
        'R_int': R_int,
        'R_core': R_core,
        'gravity': hf_row['gravity'],
        'M_core': float(hf_row['M_core']),
        'core_density': hf_row['core_density'],
    }
    log.info(
        'Interior grid moved between structure solves: q = %.4f, P_surf %+.4e Pa, P_cmb %+.4e Pa, '
        'R_int %+.3e m, R_core %+.3e m from the last solve',
        q,
        P_top - solve.mesh[-1, 1],
        P_cmb - solve.mesh[0, 1],
        R_int - solve.mesh[-1, 0],
        R_core - solve.mesh[0, 0],
    )
    return StructureSlide(solve, before, grid, row, impacts)


def write_mesh_file(mesh_file: str, grid: np.ndarray) -> None:
    """Write a grid as a Zalmoxis mesh file, with the digits that read back bit by bit."""
    with atomic_target(mesh_file) as partial:
        np.savetxt(partial, grid, fmt='%.17e')


def _write_mesh(ds: nc.Dataset, name: str, mesh: np.ndarray, scalars: dict) -> None:
    """Write a grid to the variable ``name`` with ``scalars`` as its attributes."""
    ds.createDimension(f'{name}_node', len(mesh))
    var = ds.createVariable(name, 'f8', (f'{name}_node', 'mesh_column'))
    var[:] = mesh
    var.columns = 'radius [m], pressure [Pa], density [kg m-3], gravity [m s-2], T [K]'
    for key, value in scalars.items():
        var.setncattr(key, np.float64(value))


def _read_mesh(ds: nc.Dataset, name: str) -> tuple[np.ndarray | None, dict]:
    """Grid and scalars that :func:`_write_mesh` stored; ``(None, {})`` without the variable."""
    if name not in ds.variables:
        return None, {}
    var = ds[name]
    scalars = {key: float(var.getncattr(key)) for key in var.ncattrs() if key != 'columns'}
    return np.array(var[:], dtype=float), scalars


def write_slide_state(ds: nc.Dataset, state: StructureSlide) -> None:
    """Store the 2 solves and the grid in force in an open interior snapshot."""
    ds.createDimension('mesh_column', 5)
    _write_mesh(ds, 'slide_grid', state.grid, {**state.row, 'n_impacts': state.n_impacts})
    for name, part in (('slide_solve', state.solve), ('slide_before', state.before)):
        if part is not None:
            _write_mesh(ds, name, part.mesh, {'Phi': part.Phi, 'P_center': part.P_center})


def read_slide_state(snapshot: str) -> StructureSlide | None:
    """State stored in an interior snapshot, None when the snapshot holds none."""
    with nc.Dataset(snapshot) as ds:
        if 'slide_grid' not in ds.variables:
            return None
        grid, row = _read_mesh(ds, 'slide_grid')
        solve, before = (
            StructureSolve(mesh, **scalars) if mesh is not None else None
            for mesh, scalars in (_read_mesh(ds, 'slide_solve'), _read_mesh(ds, 'slide_before'))
        )
    n_impacts = row.pop('n_impacts')
    return StructureSlide(solve, before, grid, row, n_impacts)
