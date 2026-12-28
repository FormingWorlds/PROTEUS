"""The per-node record of the layer scheme in the interior snapshots.

The record of :mod:`proteus.outgas.node_record` is written beside the solver
fields of each Aragog ``<time>_int.nc`` snapshot, on its ``staggered``
dimension, so a resumed run reads it back from the snapshot it resumes from.
"""

from __future__ import annotations

import os
from typing import NamedTuple

import numpy as np

from proteus.outgas.node_record import RECORD_TRACERS, NodeRecord

# Per-node arrays written to the interior snapshot, with their units.
_RECORD_FIELDS = {
    'phase': '0 liquid, 1 mush, 2 solid',
    'psi': '',
    'psi_entry': '',
    't_entry': 'yr',
    'melt_fraction': '',
    't_darcy': 'yr',
    't_matrix': 'yr',
    't_held': 'yr',
}

# Written beside them, but optional on reading: a snapshot written before a
# field existed reads the carried pore melt as the pore melt, and no remelt.
_OPTIONAL_FIELDS = {'psi_carried': '', 'psi_remelt': ''}

# Per-species stores, by the prefix of their snapshot variables.
_STORES = ('crystal', 'pore')


def _snapshot_name(name: str) -> str:
    """Variable name of a per-node record array in the interior snapshot."""
    return f'trap_{name}_s'


class SnapshotIdentity(NamedTuple):
    """Writer and version of a layer snapshot at model time [yr]."""

    path: str
    time: float
    size: int
    mtime: int
    inode: int
    device: int
    ctime: int
    pid: int


def snapshot_identity(path: str, time: float, st: os.stat_result) -> SnapshotIdentity:
    """Identify a snapshot of this process at time [yr] by its path and file version."""
    return SnapshotIdentity(
        os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path)),
        time,
        st.st_size,
        st.st_mtime_ns,
        st.st_ino,
        st.st_dev,
        st.st_ctime_ns,
        os.getpid(),
    )


def write_record(
    path: str, record: NodeRecord, expected: SnapshotIdentity | None = None
) -> os.stat_result:
    """Add the per-node record to an interior snapshot, beside the solver fields.

    The snapshot must already hold the ``staggered`` dimension the solver
    writes, sized for this record. Variables present from an earlier write of
    the same file are overwritten. The record goes into a copy, which replaces
    the snapshot in one step (``atomic_target``), so a write that fails or is
    stopped leaves the snapshot as it was.

    Parameters
    ----------
    path : str
        Interior snapshot to update.
    record : NodeRecord
        Layer state for the same row.
    expected : SnapshotIdentity, optional
        File version the layer step accepted before the copy.

    Returns
    -------
    os.stat_result
        File metadata of the completed copy before it replaces the snapshot.

    Raises
    ------
    ValueError
        If the source changed or lacks a ``staggered`` dimension of the record's size.
    """
    import shutil

    from proteus.utils.helper import atomic_target

    with atomic_target(path) as partial:
        shutil.copyfile(path, partial)
        if (
            expected is not None
            and snapshot_identity(path, expected.time, os.stat(path)) != expected
        ):
            raise ValueError('snapshot changed during the copy')
        _append_record(partial, record)
        return os.stat(partial)


def _append_record(path: str, record: NodeRecord) -> None:
    """Write the record's variables into the netCDF file at ``path``, in place."""
    import netCDF4 as nc

    from proteus.utils.helper import NETCDF_DIGEST, netcdf_digest

    with nc.Dataset(path, mode='a') as ds:
        dim = ds.dimensions.get('staggered')
        if dim is None or len(dim) != record.size:
            raise ValueError(
                f'{path} has no staggered dimension of {record.size} nodes to hold '
                'the per-node trapping record'
            )
        units = {**_RECORD_FIELDS, **_OPTIONAL_FIELDS}
        columns = {name: getattr(record, name) for name in units}
        for store in _STORES:
            for species, kg in getattr(record, store).items():
                columns[f'{store}_{species}'] = kg
                units[f'{store}_{species}'] = 'kg'
        for name, values in columns.items():
            key = _snapshot_name(name)
            var = ds.variables.get(key)
            if var is None:
                var = ds.createVariable(key, np.float64, ('staggered',))
            var[:] = np.asarray(values, dtype=float)
            var.units = units[name]
        ds.setncattr(NETCDF_DIGEST, netcdf_digest(ds))


def read_record(path: str, n: int | None = None) -> NodeRecord | None:
    """The per-node record stored in an interior snapshot, or ``None``.

    ``n`` is the number of nodes the record must cover; ``None`` takes the
    snapshot's own ``staggered`` dimension. ``None`` is returned when the
    snapshot carries no record, as one written before the layer scheme ran
    does, or a record sized for another mesh.
    """
    import netCDF4 as nc

    with nc.Dataset(path) as ds:
        if n is None:
            dim = ds.dimensions.get('staggered')
            if dim is None:
                return None
            n = len(dim)
        names = [_snapshot_name(f) for f in _RECORD_FIELDS]
        if any(name not in ds.variables for name in names):
            return None

        def column(key, fill):
            return np.ma.filled(ds.variables[key][:].astype(float), fill)

        arrays = {f: column(_snapshot_name(f), np.nan) for f in _RECORD_FIELDS}
        for f in _OPTIONAL_FIELDS:
            key = _snapshot_name(f)
            if key in ds.variables:
                arrays[f] = column(key, np.nan)
            elif f == 'psi_remelt':
                arrays[f] = np.zeros(np.size(arrays['psi']))
            else:
                arrays[f] = arrays['psi'].copy()
        stores = {store: {} for store in _STORES}
        for species in RECORD_TRACERS:
            for store in _STORES:
                key = _snapshot_name(f'{store}_{species}')
                if key in ds.variables:
                    stores[store][species] = column(key, 0.0)
    stored = list(arrays.values()) + [a for s in stores.values() for a in s.values()]
    if any(np.size(a) != n for a in stored):
        return None
    for store in _STORES:
        for species in RECORD_TRACERS:
            stores[store].setdefault(species, np.zeros(n))
    return NodeRecord(
        phase=np.rint(arrays['phase']).astype(int),
        psi=arrays['psi'],
        psi_entry=arrays['psi_entry'],
        t_entry=arrays['t_entry'],
        melt_fraction=arrays['melt_fraction'],
        t_darcy=arrays['t_darcy'],
        t_matrix=arrays['t_matrix'],
        t_held=arrays['t_held'],
        psi_carried=arrays['psi_carried'],
        psi_remelt=np.nan_to_num(arrays['psi_remelt']),
        crystal=stores['crystal'],
        pore=stores['pore'],
    )


def read_melt_profile(path: str) -> tuple[np.ndarray, np.ndarray] | None:
    """The solver melt fraction [1] and radius [m] of every node in a snapshot.

    Read from the Aragog fields ``phi_s`` and ``radius_s`` [km] on the
    ``staggered`` dimension, ordered by radius; ``None`` when either is missing,
    mis-sized or not finite.
    """
    import netCDF4 as nc

    with nc.Dataset(path) as ds:
        if 'phi_s' not in ds.variables or 'radius_s' not in ds.variables:
            return None
        x = np.ma.filled(ds.variables['phi_s'][:].astype(float), np.nan).ravel()
        r = 1.0e3 * np.ma.filled(ds.variables['radius_s'][:].astype(float), np.nan).ravel()
    if x.size < 2 or x.size != r.size or not np.all(np.isfinite(x) & np.isfinite(r)):
        return None
    order = np.argsort(r)
    return np.clip(x[order], 0.0, 1.0), r[order]
