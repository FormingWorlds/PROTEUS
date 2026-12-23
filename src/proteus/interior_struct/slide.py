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
mass and radius by the same amount, because dP/dm = -G m / (4 pi r^4) holds no pressure
(Zhang & Rogers (2022), Eqs. 1 and 2, https://doi.org/10.3847/1538-4357/ac8e65).
Phi and P_s are the values expected at the end of the step. P_s is the weight of the atmosphere
per area, M_atm g / (4 pi R^2). A solve corrects the radius and the mass of the interior in one
row, so the trend is that of the mass M_atm: the pressure of the row is scaled with the change
of M_atm and with R^-4, at a fixed interior mass, to the radius of the slid grid.

The slid grid replaces ``zalmoxis_output.dat``, so that file always holds the grid of the row.
A file that is not the grid written last is a new solve.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy.constants import atm
from scipy.interpolate import PchipInterpolator

from proteus.config import Config
from proteus.utils.helper import atomic_target
from proteus.utils.phys import surface_gravity

log = logging.getLogger('fwl.' + __name__)

Q_MAX = 2.0  # largest q: the last interval is repeated at most twice [1]
MIN_PHI_CHANGE = 1e-6  # smallest change of Phi between 2 solves that can be a clock [1]
MIN_PHI_CHANGE_REL = 0.01  # the same as a share of Phi at the last solve [1]
MASS_MISFIT_MAX = 1e-3  # largest error of the mass below a slid node, per mantle mass [1]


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
    if abs(change) > max(MIN_PHI_CHANGE, MIN_PHI_CHANGE_REL * solve.Phi):
        return float(np.clip((Phi - solve.Phi) / change, 0.0, Q_MAX))
    return 0.0


def slid_mesh(
    solve: StructureSolve, before: StructureSolve | None, q: float, P_surf: float
) -> np.ndarray:
    """Grid of the last solve, moved by ``q`` intervals and to the surface pressure ``P_surf``.

    The layers keep their mass, so the density follows from the volume between the nodes and
    the gravity from the radius. The 2 solves can have other nodes: a monotone cubic reads the
    earlier one at the mass fractions of the last. The temperature column is that of the solve.

    Parameters
    ----------
    solve, before : StructureSolve
        The last solve and the one before it (None: only the surface load moves).
    q : float
        Position in units of the last interval [1], from ``interval_fraction``.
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
        outwards, a value is not finite, a density is not above 0, or a node misses the mass
        below it in the solve.
    """
    old, mesh = solve.mesh, solve.mesh.copy()
    misfit = 0.0
    if q != 0.0 and before is not None:
        mass, mass_before = _cumulative_mass(old), _cumulative_mass(before.mesh)
        f, f_before = mass / mass[-1], mass_before / mass_before[-1]
        dr, dP = (old[:, :2] - PchipInterpolator(f_before, before.mesh[:, :2])(f)).T
        mesh[:, 0] += q * dr
        mesh[:, 1] += q * (dP - dP[-1])
        # A layer of fixed mass has a density that goes with 1 / volume, known at its middle.
        volume_ratio = np.diff(old[:, 0] ** 3) / np.diff(mesh[:, 0] ** 3)
        mesh[:, 2] *= np.interp(mass, 0.5 * (mass[1:] + mass[:-1]), volume_ratio)
        mesh[:, 3] *= (old[:, 0] / mesh[:, 0]) ** 2
        mesh[:, 2] *= mass[-1] / _cumulative_mass(mesh)[-1]
        misfit = np.abs(_cumulative_mass(mesh) - mass).max() / mass[-1]
    if P_surf != old[-1, 1]:
        mesh[:, 1] += P_surf - old[-1, 1]
        mesh[-1, 1] = P_surf
    if not (
        0.0 <= q <= Q_MAX
        and np.isfinite(mesh).all()
        and (np.diff(mesh[:, 0]) > 0.0).all()
        and (np.diff(mesh[:, 1]) < 0.0).all()
        and mesh[-1, 1] >= 0.0
        and (mesh[:, 2] > 0.0).all()
        and misfit <= MASS_MISFIT_MAX
    ):
        raise RuntimeError(
            f'The grid between two structure solves is not a hydrostatic mantle: q = {q!r}, '
            f'P_surf = {P_surf!r} Pa, smallest radius step {np.diff(mesh[:, 0]).min():.3e} m, '
            f'largest pressure step {np.diff(mesh[:, 1]).max():.3e} Pa, smallest density '
            f'{mesh[:, 2].min():.3e} kg m-3, mass below a node misses {misfit:.1e} of the '
            'mantle mass.'
        )
    return mesh


def state_at_step_end(
    hf_row: dict, hf_all: pd.DataFrame | None, dt: float
) -> tuple[float, float]:
    """Melt fraction [1] and surface pressure [bar] expected at the end of the next step.

    The surface pressure is that of ``hf_row``, scaled with the expected change of the mass of
    the atmosphere; it holds at the radius and the gravity of ``hf_row``.
    Linear continuation of the last rows over the real step, the first-order predictor of
    Piperno & Farhat (2000), Eq. 2 (https://doi.org/10.1080/12506559.2000.10511480). The change
    is read over at least half of ``dt``, so a short last row is not extrapolated far. Rows
    before the last giant impact do not count. Phi stays in 0..1 and the surface pressure within
    a factor of 2 of the row. A step or a value of these rows that is negative or not finite
    raises a RuntimeError.

    Parameters
    ----------
    hf_row : dict
        Row the step starts from, with ``M_atm`` [kg] and ``P_surf`` [bar].
    hf_all : pandas.DataFrame or None
        Helpfile table up to that row.
    dt : float
        Length of the step [yr].
    """
    now = np.array([hf_row['Time'], hf_row['Phi_global'], hf_row['M_atm']], dtype=float)
    P_surf, rows = float(hf_row['P_surf']), now[None]
    Phi, M_atm = now[1:]
    if hf_all is not None:
        same = hf_all['n_impacts_applied'] == hf_row['n_impacts_applied']
        table = hf_all.loc[same, ['Time', 'Phi_global', 'M_atm']]
        rows = np.r_[table.to_numpy(dtype=float), rows]
    values = np.r_[rows.ravel(), dt, P_surf]
    if not (np.isfinite(values).all() and (values >= 0.0).all()):
        raise RuntimeError(
            f'No grid for the step of {dt} yr from t = {now[0]:.6e} yr: Phi_global = {Phi}, '
            f'M_atm = {M_atm} kg, P_surf = {P_surf} bar, or a value of an earlier row, is '
            'negative or not finite.'
        )
    earlier = rows[now[0] - rows[:, 0] >= 0.5 * dt] if dt > 0.0 else []
    if len(earlier):
        change = now - earlier[-1]
        Phi, M_atm = now[1:] + dt / change[0] * change[1:]
    gas = np.clip(M_atm / now[2], 0.5, 2.0) if now[2] > 0.0 else 1.0
    return float(np.clip(Phi, 0.0, 1.0)), float(P_surf * gas)


def slide_structure(
    hf_row: dict,
    hf_all: pd.DataFrame | None,
    state: StructureSlide | None,
    dt: float,
    mesh_file: str,
) -> StructureSlide:
    """Move the grid in ``mesh_file`` and the structure of the row to the end of the step.

    Parameters
    ----------
    hf_row : dict
        Row the step starts from. Its ``R_int`` and ``R_core`` [m], ``P_cmb`` and
        ``P_center`` [Pa], ``gravity`` [m s-2], ``core_density`` [kg m-3] and
        ``struct_slide_q`` [1] are set. Without an atmosphere the grid ends at 1 atm.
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

    Raises
    ------
    RuntimeError
        If the grid in ``mesh_file`` does not have the radii of the row, or no grid follows.
    """
    from proteus.interior_energetics.aragog_resume import STRUCTURE_ROW_KEYS
    from proteus.interior_struct.zalmoxis import zalmoxis_mesh_gaps

    gaps = zalmoxis_mesh_gaps(mesh_file, hf_row)
    if gaps is None or not np.abs(gaps[:2]).max() <= gaps[2] < np.inf:
        raise RuntimeError(
            f'{mesh_file} is not the grid of the row (R_core = {hf_row["R_core"]} m, R_int = '
            f'{hf_row["R_int"]} m): distance of both radii and tolerance [m] {gaps}.'
        )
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
    R_solve = solve.mesh[-1, 0]
    R_end = R_solve + (q * (R_solve - before.mesh[-1, 0]) if q else 0.0)
    P_surf *= (hf_row['R_int'] / R_end) ** 4  # g / R^2 at a fixed interior mass
    P_top = atm if P_surf == 0.0 else 1e5 * P_surf  # [Pa]
    grid = slid_mesh(solve, before, q, P_top)

    R_core, R_int, P_cmb = float(grid[0, 0]), float(grid[-1, 0]), float(grid[0, 1])
    # A core of fixed mass that contracts evenly has a pressure drop from its centre to the CMB
    # that goes with R_core^-4 (dP/dm = -G m / (4 pi r^4)).
    old_over_new = float(solve.mesh[0, 0]) / R_core
    P_core = solve.P_center - float(solve.mesh[0, 1])
    write_mesh_file(mesh_file, grid)
    hf_row['R_int'] = R_int
    hf_row['R_core'] = R_core
    hf_row['gravity'] = surface_gravity(float(hf_row['M_int']), R_int)
    hf_row['core_density'] = float(hf_row['M_core']) / (4.0 / 3.0 * np.pi * R_core**3)
    hf_row['P_cmb'] = P_cmb
    hf_row['P_center'] = P_cmb + P_core * old_over_new**4
    hf_row['struct_slide_q'] = q
    row = {key: float(hf_row[key]) for key in STRUCTURE_ROW_KEYS}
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
    """Store the 2 solves and then the grid in force in an open interior snapshot.

    A reader takes the grid as the sign that the state is complete, so it is written last.
    """
    ds.createDimension('mesh_column', 5)
    for name, part in (('slide_solve', state.solve), ('slide_before', state.before)):
        if part is not None:
            _write_mesh(ds, name, part.mesh, {'Phi': part.Phi, 'P_center': part.P_center})
    _write_mesh(ds, 'slide_grid', state.grid, {**state.row, 'n_impacts': state.n_impacts})


def read_slide_state(snapshot: str) -> StructureSlide | None:
    """State stored in an interior snapshot, None when the snapshot holds none."""
    with nc.Dataset(snapshot) as ds:
        grid, row = _read_mesh(ds, 'slide_grid')
        if grid is None:
            return None
        solve, before = (
            StructureSolve(mesh, **scalars) if mesh is not None else None
            for mesh, scalars in (_read_mesh(ds, 'slide_solve'), _read_mesh(ds, 'slide_before'))
        )
    n_impacts = row.pop('n_impacts')
    return StructureSlide(solve, before, grid, row, n_impacts)
