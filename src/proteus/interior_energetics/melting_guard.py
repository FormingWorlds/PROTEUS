"""Pressure range over which a melting-curve set is valid, and the check that stops a run beyond it.

A set of solidus and liquidus files is valid up to the last row before its first faulty row.
Three faults end the valid range:

- order check: the solidus lies above the liquidus;
- table edge (entropy path): a row lies above the temperature ceiling of the EOS table the
  curve is mapped into, so the derived entropy is clipped to the table edge;
- file limit (temperature path, which reads no EOS table): the stored limit of a served set
  whose rows above it are not melting temperatures (``FILE_LIMITS``).

The structure solve and the temperature path compare the highest pressure of the mantle with
these limits and raise ``MeltingCurveRangeError`` beyond them.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

log = logging.getLogger('fwl.' + __name__)

ORDER_CHECK = 'order check, solidus above liquidus'
TABLE_EDGE_SOLIDUS = 'table edge, solidus above the EOS temperature ceiling'
TABLE_EDGE_LIQUIDUS = 'table edge, liquidus above the EOS temperature ceiling'
FILE_LIMIT = 'file limit'

# Rows of record r15728072 above 397 GPa hold T at the entropy maximum of the 1 TPa EOS table
# r19473625, not melting temperatures; test_served_sets_fail_where_the_records_show derives it.
FILE_LIMITS = {'Wolf_Bower+2018': ('r15728072', 397.0e9)}


class MeltingCurveRangeError(ValueError):
    """The mantle reaches a pressure at which its melting-curve set is not valid."""


def make_limit(name: str, check: str, valid_to: float | None, fault_at: float) -> dict:
    """Return the record of 1 failed check: set name, check, valid_to and fault_at [Pa]."""
    return {'set': name, 'check': check, 'valid_to': valid_to, 'fault_at': fault_at}


def valid_to(P: np.ndarray, bad: np.ndarray) -> tuple[float | None, float | None]:
    """Return the pressure [Pa] of the last row before the first bad row, and of that bad row.

    ``(None, None)`` when no row is bad; ``(None, P[0])`` when the first row is bad.
    """
    idx = np.flatnonzero(bad)
    if idx.size == 0:
        return None, None
    i = int(idx[0])
    return (float(P[i - 1]) if i > 0 else None), float(P[i])


def read_pt_curve(path) -> tuple[np.ndarray, np.ndarray]:
    """Read a 2-column melting curve, pressure [Pa] and temperature [K].

    Raises
    ------
    ValueError
        Fewer than 2 rows, a pressure that does not increase, or a temperature that is not
        finite and positive.
    """
    data = np.loadtxt(path, comments='#', ndmin=2)
    if data.shape[0] < 2 or data.shape[1] < 2:
        raise ValueError(
            f'{path}: a melting curve needs 2 columns and 2 rows, got {data.shape}'
        )
    P, T = data[:, 0], data[:, 1]
    if not (np.all(np.isfinite(P)) and np.all(np.diff(P) > 0)):
        raise ValueError(
            f'{path}: the pressure column must be finite and increase at every row'
        )
    if not (np.all(np.isfinite(T)) and np.all(T > 0)):
        raise ValueError(f'{path}: every temperature must be finite and positive')
    return P, T


def order_limit(name: str, solidus_path, liquidus_path) -> dict | None:
    """Return the order-check limit of a P-T pair, or None when the solidus never passes the liquidus.

    The liquidus is interpolated to the solidus rows inside its pressure range; equal rows are legal.
    """
    P_s, T_s = read_pt_curve(solidus_path)
    P_l, T_l = read_pt_curve(liquidus_path)
    inside = (P_s >= P_l[0]) & (P_s <= P_l[-1])
    bad = inside & (T_s > np.interp(P_s, P_l, T_l))
    v, fault = valid_to(P_s, bad)
    return None if fault is None else make_limit(name, ORDER_CHECK, v, fault)


def file_limit(name: str, solidus_path) -> dict | None:
    """Return the stored file limit of a served set, or None for another set or record."""
    record, limit = FILE_LIMITS.get(name, (None, None))
    if record is None:
        return None
    served = Path(solidus_path).parent.name
    if served != record:
        log.warning(
            'melting curves %r come from %s; the stored file limit belongs to %s, so only the '
            'order check runs',
            name,
            served,
            record,
        )
        return None
    return make_limit(name, FILE_LIMIT, limit, None)


def check_limits(limits, P_max: float) -> None:
    """Raise MeltingCurveRangeError when P_max [Pa] lies beyond any of the limits."""
    for lim in limits:
        if lim['valid_to'] is None:
            raise MeltingCurveRangeError(
                f'melting curves {lim["set"]!r} fail the {lim["check"]} from their first row at '
                f'{lim["fault_at"] / 1e9:.1f} GPa; the mantle reaches {P_max / 1e9:.1f} GPa'
            )
        if P_max > lim['valid_to']:
            raise MeltingCurveRangeError(
                f'melting curves {lim["set"]!r} are valid to {lim["valid_to"] / 1e9:.1f} GPa '
                f'({lim["check"]}); the mantle reaches {P_max / 1e9:.1f} GPa at the '
                'core-mantle boundary'
            )


def mantle_pressure_max(hf_row: dict, outdir: str) -> float:
    """Highest mantle pressure [Pa]: the larger of hf_row P_cmb and the base of the mesh file.

    The dummy structure leaves P_cmb at 0 and writes the mesh (column 1, pressure [Pa]).
    """
    P = hf_row.get('P_cmb', 0.0)
    if isinstance(P, (bool, np.bool_)):
        raise ValueError(f'the mantle pressure P_cmb must be a number, got {P!r}')
    P = float(P)
    mesh = os.path.join(outdir, 'data', 'zalmoxis_output.dat')
    if os.path.isfile(mesh):
        P = max(P, float(np.max(np.loadtxt(mesh, ndmin=2)[:, 1])))
    if not (np.isfinite(P) and P > 0):
        raise ValueError(
            f'the highest mantle pressure must be finite and positive, got {P!r} Pa'
        )
    return P


def check_structure(dirs: dict, hf_row: dict) -> None:
    """Check the solved structure against the limits stored by the P-S derivation."""
    limits = dirs.get('melting_curve_limits')
    if limits:
        check_limits(limits, mantle_pressure_max(hf_row, dirs['output']))


def check_temperature_path(name: str, solidus_path, pres, tmp_sol, tmp_liq) -> None:
    """Check the curves of the temperature path on the mesh: the file limit and the order.

    Parameters
    ----------
    name : str
        Melting-curve set (``interior_struct.melting_dir``).
    solidus_path : path-like
        Solidus file, whose folder names the served record.
    pres, tmp_sol, tmp_liq : np.ndarray
        Mesh pressure [Pa] and the solidus and liquidus [K] evaluated there.
    """
    pres = np.asarray(pres, dtype=float)
    order = np.argsort(pres)
    v, fault = valid_to(pres[order], (np.asarray(tmp_sol) > np.asarray(tmp_liq))[order])
    limits = [] if fault is None else [make_limit(name, ORDER_CHECK, v, fault)]
    lim = file_limit(name, solidus_path)
    if lim is not None:
        limits.append(lim)
    check_limits(limits, float(np.max(pres)))
