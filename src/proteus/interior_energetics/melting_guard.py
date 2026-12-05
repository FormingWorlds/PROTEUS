"""Pressure range over which a melting-curve set is valid, and the check that stops a run beyond it.

A set of solidus and liquidus files is valid up to the last row before its first faulty row.
Three faults end the valid range:

- order check: the solidus lies above the liquidus;
- table edge (entropy path): a row lies above the temperature ceiling of the EOS table the
  curve is mapped into, so the derived entropy is clipped to the table edge;
- file limit (temperature path, which reads no EOS table): the stored limit of a served set
  whose rows above it are not melting temperatures (``FILE_LIMITS``);
- file end: the last row of either curve file, beyond which the readers hold the last value.

The structure solve and the temperature path compare the highest pressure of the mantle with
these limits and raise ``MeltingCurveRangeError`` beyond them. The entropy path writes its limits
to ``LIMITS_FILE`` next to the derived P-S curves, so a resumed run checks the same limits.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np

log = logging.getLogger('fwl.' + __name__)

ORDER_CHECK = 'order check, solidus above liquidus'
TABLE_EDGE_SOLIDUS = 'table edge, solidus above the EOS temperature ceiling'
TABLE_EDGE_LIQUIDUS = 'table edge, liquidus above the EOS temperature ceiling'
FILE_END = 'file end'
LIMITS_FILE = 'melting_curve_limits.json'
_warned_records = set()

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
        Fewer than 2 rows, a pressure that decreases, or a temperature that is not finite
        and positive.
    """
    data = np.loadtxt(path, comments='#', ndmin=2)
    if data.shape[0] < 2 or data.shape[1] < 2:
        raise ValueError(
            f'{path}: a melting curve needs 2 columns and 2 rows, got {data.shape}'
        )
    P, T = data[:, 0], data[:, 1]
    if not (np.all(np.isfinite(P)) and np.all(np.diff(P) >= 0)):
        raise ValueError(f'{path}: the pressure column must be finite and never decrease')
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


def end_limit(name: str, solidus_path, liquidus_path) -> dict:
    """Return the file-end limit of a P-T pair: the lower of its 2 last pressures, and that file."""
    ends = [(read_pt_curve(p)[0][-1], str(p)) for p in (solidus_path, liquidus_path)]
    P_end, path = min(ends)
    return make_limit(name, FILE_END, float(P_end), None) | {'file': path}


def file_limit(name: str, solidus_path) -> dict | None:
    """Return the stored file limit of a served set, or None for another set or record."""
    record, limit = FILE_LIMITS.get(name, (None, None))
    if record is None:
        return None
    served = Path(solidus_path).parent.name
    if served != record:
        if (name, served) in _warned_records:
            return None
        _warned_records.add((name, served))
        log.warning(
            'melting curves %r come from %s; the stored file limit belongs to %s, so only the '
            'order check runs',
            name,
            served,
            record,
        )
        return None
    return make_limit(name, 'file limit', limit, None)


def check_limits(limits, P_max: float) -> None:
    """Raise MeltingCurveRangeError when P_max [Pa] lies beyond any of the limits."""
    for lim in limits:
        if lim['valid_to'] is None:
            raise MeltingCurveRangeError(
                f'melting curves {lim["set"]!r} fail the {lim["check"]} from their first row at '
                f'{lim["fault_at"] / 1e9:.1f} GPa; the mantle reaches {P_max / 1e9:.1f} GPa'
            )
        if P_max > lim['valid_to']:
            where = (
                f', last row at {lim["valid_to"] / 1e9:.1f} GPa in {lim["file"]}'
                if 'file' in lim
                else ''
            )
            raise MeltingCurveRangeError(
                f'melting curves {lim["set"]!r} are valid to {lim["valid_to"] / 1e9:.1f} GPa '
                f'({lim["check"]}{where}); the mantle reaches {P_max / 1e9:.1f} GPa'
            )


def mantle_pressure_max(hf_row: dict, outdir: str, P_profile: float | None = None) -> float:
    """Highest mantle pressure [Pa] that a structure solve left behind.

    The larger of hf_row P_cmb (Zalmoxis), the base of the mesh file ``data/zalmoxis_output.dat``
    (dummy structure, column 1) and ``P_profile``, the deepest level of the interior profile of the
    SPIDER structure (a staggered level, half a cell above the core-mantle boundary).

    Raises
    ------
    ValueError
        A source that is not a finite number, or no source above 0.
    """
    P = hf_row.get('P_cmb', 0.0)
    if isinstance(P, (bool, np.bool_)):
        raise ValueError(f'the mantle pressure P_cmb must be a number, got {P!r}')
    values = [float(P)] + ([] if P_profile is None else [float(P_profile)])
    mesh = os.path.join(outdir, 'data', 'zalmoxis_output.dat')
    if os.path.isfile(mesh):
        values.extend(np.loadtxt(mesh, ndmin=2)[:, 1])
    if not np.all(np.isfinite(values)) or max(values) <= 0:
        raise ValueError(
            f'the highest mantle pressure must be finite and positive, got {values!r} Pa'
        )
    return float(max(values))


def write_limits(eos_dir: str, limits: list[dict]) -> None:
    """Write the limits of the entropy path to ``LIMITS_FILE`` in ``eos_dir``."""
    with open(os.path.join(eos_dir, LIMITS_FILE), 'w') as f:
        json.dump(limits, f)


def read_limits(eos_dir: str | None) -> list[dict] | None:
    """Read ``LIMITS_FILE`` from ``eos_dir``; None when there is none."""
    path = os.path.join(eos_dir or '', LIMITS_FILE)
    if not (eos_dir and os.path.isfile(path)):
        return None
    with open(path) as f:
        return json.load(f)


def structure_limits(config) -> list[dict]:
    """Limits of the ``melting_dir`` that a Zalmoxis structure with a T-dependent mantle EOS reads.

    The structure solve reads the P-T curves itself (no EOS table), so the order check, the file
    limit and the file end apply, as on the temperature path. Empty for any other structure.
    """
    from proteus.utils.constants import TDEP_EOS_PREFIXES
    from proteus.utils.data import FWL_DATA_DIR, resolve_melting_curve_files
    from proteus.utils.helper import energetics_eos_key

    struct = config.interior_struct
    name = getattr(struct, 'melting_dir', None)
    if struct.module != 'zalmoxis' or not isinstance(name, str):
        return []
    if not (energetics_eos_key(struct.zalmoxis.mantle_eos) or '').startswith(TDEP_EOS_PREFIXES):
        return []
    sol, liq = resolve_melting_curve_files(name, data_root=FWL_DATA_DIR)
    limits = (order_limit(name, sol, liq), file_limit(name, sol), end_limit(name, sol, liq))
    return [lim for lim in limits if lim]


def check_structure(dirs: dict, hf_row: dict, config) -> None:
    """Check the solved structure against the melting-curve limits of the run.

    The limits of the entropy path come from the P-S derivation of this run, else from
    ``LIMITS_FILE`` of a resumed run (``dirs['melting_curve_limits']``); ``structure_limits`` adds
    those of the structure solve (``dirs['structure_melting_limits']``).
    """
    if dirs.get('melting_curve_limits') is None:
        dirs['melting_curve_limits'] = read_limits(dirs.get('spider_eos_dir')) or []
    if 'structure_melting_limits' not in dirs:
        dirs['structure_melting_limits'] = structure_limits(config)
    limits = dirs['melting_curve_limits'] + dirs['structure_melting_limits']
    if limits:
        P = mantle_pressure_max(hf_row, dirs['output'], dirs.get('mantle_pressure_max'))
        check_limits(limits, P)


def check_temperature_path(name: str, paths, pres, tmp_sol, tmp_liq) -> None:
    """Check the curves of the temperature path on the mesh: the order, the file limit and the file end.

    Parameters
    ----------
    name : str
        Melting-curve set (``interior_struct.melting_dir``).
    paths : tuple of path-like
        Solidus and liquidus files; the solidus folder names the served record.
    pres, tmp_sol, tmp_liq : np.ndarray
        Mesh pressure [Pa] and the solidus and liquidus [K] evaluated there.
    """
    pres = np.asarray(pres, dtype=float)
    order = np.argsort(pres)
    v, fault = valid_to(pres[order], (np.asarray(tmp_sol) > np.asarray(tmp_liq))[order])
    order_lim = None if fault is None else make_limit(name, ORDER_CHECK, v, fault)
    limits = (order_lim, file_limit(name, paths[0]), end_limit(name, *paths))
    check_limits(filter(None, limits), float(np.max(pres)))
