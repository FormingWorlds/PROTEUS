"""Pressure range over which a melting-curve set is valid, and the check that stops a run beyond it.

A set of solidus and liquidus files is valid up to the last row before its first faulty row.
Four checks end the valid range and stop a run beyond it:

- order check: the solidus lies above the liquidus by more than the round-off ``MARGIN``;
- table edge (entropy path): a row lies outside the temperature range of the EOS table the curve
  is mapped into, or beyond its pressure grid, so the derived entropy is clipped;
- file limit (temperature path and the Zalmoxis structure, which read no EOS table): the stored
  limit of a served set whose rows above it are not melting temperatures (``FILE_LIMITS``);
- file end: the last row of either curve file.

A fifth check, the file start, applies where the mantle reaches a lower pressure than the first
row of either file, or than the rows held at the floor of the EOS table. The melt fraction of
the temperature path and the entropy path hold the first value there and warn once per run. The
Zalmoxis structure and the adiabatic gradient of a two-phase mantle EOS on the temperature path
read no value there and take the solid phase, so they stop (``stop``).

The structure solve and the temperature path compare the highest and lowest pressure of the
mantle with these limits and raise ``MeltingCurveRangeError`` beyond them. The entropy path writes its limits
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
TABLE_EDGE_SOLIDUS = 'table edge, solidus outside the EOS temperature range'
TABLE_EDGE_LIQUIDUS = 'table edge, liquidus outside the EOS temperature range'
FILE_END = 'file end'
FILE_START = 'file start'
FLOOR_START = 'first row above the EOS temperature floor'
LIMITS_FILE = 'melting_curve_limits.json'
_warned_records = set()

# Rows of record r15728072 above 397 GPa hold T at the entropy maximum of the 1 TPa EOS table
# r19473625, not melting temperatures; test_wolf_bower_fails_where_the_record_shows derives it.
FILE_LIMITS = {'Wolf_Bower+2018': ('r15728072', 397.0e9)}


MARGIN = 1e-9  # relative round-off margin of the order check and the table edge
STOP_STRUCTURE = (
    'the mantle top, which the structure anchors at the surface pressure P_surf, lies at {P} GPa, '
    'less than {rows}; the structure reads no value there and takes the solid phase'
)
UNIT_NOTE = '; a last row below 1e4 Pa points to pressures in GPa, but PROTEUS reads Pa'
STOP_GRADIENT = (
    'the mantle reaches {P} GPa, less than {rows}; the adiabatic gradient of the two-phase mantle '
    'EOS reads no value there and takes the solid table'
)


class MeltingCurveRangeError(ValueError):
    """The mantle reaches a pressure at which its melting-curve set is not valid."""


def make_limit(
    name: str, check: str, valid_to: float | None, fault_at: float | None, **extra
) -> dict:
    """Return the record of 1 check of a melting-curve set.

    Parameters
    ----------
    name : str
        Melting-curve set (``interior_struct.melting_dir``).
    check : str
        The check, one of the module constants or ``'file limit'``.
    valid_to : float or None
        Pressure [Pa] to which the set is valid; None when it fails from its first row.
    fault_at : float or None
        Pressure [Pa] of the first faulty row; None for the file limit and the file ends.
    **extra
        Further keys: ``file`` (file end), ``starts`` and ``stop`` (file start).

    Returns
    -------
    dict
        Keys ``set``, ``check``, ``valid_to``, ``fault_at`` and the ``extra`` keys.
    """
    return {'set': name, 'check': check, 'valid_to': valid_to, 'fault_at': fault_at} | extra


def valid_to(P: np.ndarray, bad: np.ndarray) -> tuple[float | None, float | None]:
    """Return the last pressure [Pa] below the first bad row by pressure, and that row's pressure.

    ``(None, None)`` when no row is bad; ``(None, P_bad)`` when no row lies below the first bad row.
    """
    order = np.argsort(P, kind='stable')
    P, bad = np.asarray(P)[order], np.asarray(bad)[order]
    idx = np.flatnonzero(bad)
    if idx.size == 0:
        return None, None
    i = int(idx[0])
    below = np.flatnonzero(P[:i] < P[i])
    return (float(P[below[-1]]) if below.size else None), float(P[i])


def above(T: np.ndarray, T_ref: np.ndarray) -> np.ndarray:
    """Rows where T [K] lies above T_ref [K] by more than the relative ``MARGIN``."""
    return T > T_ref * (1.0 + MARGIN)


def _mesh_pressures(outdir: str) -> list[float]:
    """Pressures [Pa] of the mesh file ``data/zalmoxis_output.dat`` (column 1), or []."""
    mesh = os.path.join(outdir, 'data', 'zalmoxis_output.dat')
    return list(np.loadtxt(mesh, ndmin=2)[:, 1]) if os.path.isfile(mesh) else []


def read_pt_curve(path) -> tuple[np.ndarray, np.ndarray]:
    """Read a 2-column melting curve, pressure [Pa] and temperature [K], sorted by pressure.

    The rows are sorted as ``load_melting_curve`` (scipy ``interp1d``) sorts them.

    Raises
    ------
    ValueError
        Fewer than 2 rows or 2 columns, a value that is not finite, a pressure below 0 Pa, or 2
        rows at 1 pressure.
    """
    data = np.loadtxt(path, comments='#', ndmin=2)
    if data.shape[0] < 2 or data.shape[1] < 2:
        raise ValueError(
            f'{path}: a melting curve needs 2 columns and 2 rows, got {data.shape}'
        )
    if not np.all(np.isfinite(data[:, :2])):
        raise ValueError(f'{path}: every pressure and temperature must be finite')
    data = data[np.argsort(data[:, 0], kind='stable')]
    P = data[:, 0]
    if P[0] < 0.0:
        raise ValueError(f'{path}: a pressure below 0 Pa ({P[0] / 1e9:.4g} GPa)')
    dup = P[:-1][np.diff(P) == 0.0]
    if dup.size:
        n = int(np.count_nonzero(P == dup[0]))
        raise ValueError(f'{path}: {n} rows at {dup[0] / 1e9:.4g} GPa; give 1 row per pressure')
    return P, data[:, 1]


def order_limit(name: str, solidus_path, liquidus_path) -> dict | None:
    """Return the order-check limit of a P-T pair, or None when the solidus never passes the liquidus.

    Both curves are interpolated to the rows of either file inside the range they share, so a
    crossing between the rows of one file is found; equal values within ``MARGIN`` are legal.
    """
    P_s, T_s = read_pt_curve(solidus_path)
    P_l, T_l = read_pt_curve(liquidus_path)
    P = np.union1d(P_s, P_l)
    P = P[(P >= max(P_s[0], P_l[0])) & (P <= min(P_s[-1], P_l[-1]))]
    v, fault = valid_to(P, above(np.interp(P, P_s, T_s), np.interp(P, P_l, T_l)))
    return None if fault is None else make_limit(name, ORDER_CHECK, v, fault)


def range_limits(name: str, solidus_path, liquidus_path) -> list[dict]:
    """Return the file-start and file-end records of a P-T pair, reading each file once.

    The start record holds ``starts``, the file, pressure [Pa], temperature [K] and kind of the
    first row of each file. The end record is valid to the lower of the 2 last pressures and names
    that file.
    """
    paths = [str(p) for p in (solidus_path, liquidus_path)]
    curves = [read_pt_curve(p) for p in paths]
    starts = [[p, float(c[0][0]), float(c[1][0]), 'first row'] for p, c in zip(paths, curves)]
    P_end, path = min((float(c[0][-1]), p) for p, c in zip(paths, curves))
    return [
        make_limit(name, FILE_START, None, None, starts=starts),
        make_limit(name, FILE_END, P_end, None, file=path),
    ]


def file_limit(name: str, solidus_path) -> dict | None:
    """Return the stored file limit of a served set, or None for another set or record.

    A served set from another record is logged once per run (``_warned_records``).
    """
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
            'order check and the file end run where no EOS table is read',
            name,
            served,
            record,
        )
        return None
    return make_limit(name, 'file limit', limit, None)


def _check_start(lim: dict, P_min: float, unit: str = '') -> None:
    """Warn once per run, or raise with ``stop``, when P_min [Pa] is less than a first row.

    ``stop`` is the text of the stop message, with the fields ``{P}`` (P_min in GPa) and ``{rows}``;
    ``unit`` ends the stop message.
    """
    low = [st for st in lim['starts'] if P_min < st[1]]
    if not low:
        return
    rows = '; '.join(
        f'the {w} of {p} ({_apart(P_min, P0)[1]} GPa, {T0:.1f} K)' for p, P0, T0, w in low
    )
    P_top = _apart(P_min, min(st[1] for st in low))[0]
    name = f'melting curves {lim["set"]!r}'
    if lim.get('stop'):
        text = lim['stop'].format(P=P_top, rows=rows)
        raise MeltingCurveRangeError(
            f'{name}: {text}. Add a first row at 0 GPa to the set{unit}'
        )
    key = (FILE_START, lim['set'], tuple(st[0] for st in low))
    if key not in _warned_records:
        _warned_records.add(key)
        log.warning(
            '%s: the mantle reaches %s GPa, less than %s; there the readers hold an edge value, '
            'not the curve',
            name,
            P_top,
            rows,
        )


def _apart(a: float, b: float) -> tuple[str, str]:
    """Pressures a and b [Pa] in GPa, to 4 significant digits, or more (up to 17) until they differ."""
    for n in (4, 7, 10, 13, 17):
        pair = f'{a / 1e9:.{n}g}', f'{b / 1e9:.{n}g}'
        if pair[0] != pair[1]:
            break
    return pair


def _fails_from(lim: dict) -> float:
    """Pressure [Pa] from which a record fails; a file-start record comes first."""
    if lim['check'] == FILE_START:
        return -np.inf
    return lim['fault_at'] if lim['valid_to'] is None else lim['valid_to']


def check_limits(limits, P_max: float, P_min: float = 0.0) -> None:
    """Raise MeltingCurveRangeError when P_max [Pa] lies beyond any of the limits.

    The record that fails from the lowest pressure (its first fault when it has no valid row)
    raises first, so the message gives the shallowest fault of the set. A record without a
    valid row raises only when P_max reaches its first fault; above that fault the mantle lies
    in the file start. A file-start record warns once per run when ``P_min`` [Pa], the lowest
    mantle pressure, is less than the first row of a file, and raises when it carries ``stop``;
    the default 0 assumes the mantle reaches the surface.

    Raises
    ------
    ValueError
        P_max or P_min is not finite.
    """
    if not (np.isfinite(P_max) and np.isfinite(P_min)):
        raise ValueError(f'the mantle pressures must be finite, got {P_max!r} and {P_min!r} Pa')
    limits = sorted(limits, key=_fails_from)
    ends = [lim['valid_to'] for lim in limits if lim['check'] == FILE_END]
    unit = UNIT_NOTE if any(v is not None and v < 1.0e4 for v in ends) else ''
    for lim in limits:
        if lim['check'] == FILE_START:
            _check_start(lim, P_min, unit)
        elif lim['valid_to'] is None:
            if P_max >= lim['fault_at']:
                P_fault, P_top = _apart(lim['fault_at'], P_max)
                raise MeltingCurveRangeError(
                    f'melting curves {lim["set"]!r} fail the {lim["check"]} from {P_fault} GPa; '
                    f'the mantle reaches {P_top} GPa{unit}'
                )
        elif P_max > lim['valid_to']:
            P_end, P_top = _apart(lim['valid_to'], P_max)
            where = f', last row at {P_end} GPa in {lim["file"]}' if 'file' in lim else ''
            raise MeltingCurveRangeError(
                f'melting curves {lim["set"]!r} are valid to {P_end} GPa ({lim["check"]}{where}); '
                f'the mantle reaches {P_top} GPa{unit}'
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
    values = (
        [float(P)] + ([] if P_profile is None else [float(P_profile)]) + _mesh_pressures(outdir)
    )
    if not np.all(np.isfinite(values)) or max(values) <= 0:
        raise ValueError(
            f'the highest mantle pressure must be finite and positive, got {values!r} Pa'
        )
    return float(max(values))


def mantle_pressure_min(outdir: str, P_profile: float | None = None) -> float:
    """Lowest mantle pressure [Pa] that a structure solve left behind.

    The smaller of the top of the mesh file ``data/zalmoxis_output.dat`` and ``P_profile``, the
    lowest pressure of the interior solve (with the SPIDER structure a staggered level, half a
    cell below the top); 0 (the surface) when neither exists.

    Raises
    ------
    ValueError
        A source that is not finite, or a negative pressure.
    """
    values = ([] if P_profile is None else [float(P_profile)]) + _mesh_pressures(outdir)
    if not (np.all(np.isfinite(values)) and np.all(np.asarray(values) >= 0)):
        raise ValueError(
            f'the lowest mantle pressure must be finite and >= 0, got {values!r} Pa'
        )
    return float(min(values, default=0.0))


def write_limits(eos_dir: str, limits: list[dict]) -> None:
    """Write the limits of the entropy path to ``LIMITS_FILE`` in ``eos_dir``, replacing it whole."""
    path = os.path.join(eos_dir, LIMITS_FILE)
    with open(path + '.tmp', 'w') as f:
        json.dump(limits, f)
    os.replace(path + '.tmp', path)


def read_limits(eos_dir: str | None, name: str | None) -> list[dict] | None:
    """Read the limits of the set ``name`` from ``LIMITS_FILE`` in ``eos_dir``.

    Returns None when there is no file, and only the limits of ``name`` otherwise.

    Raises
    ------
    ValueError
        The file is not a JSON list of complete limit records.
    """
    path = os.path.join(eos_dir or '', LIMITS_FILE)
    if not (eos_dir and os.path.isfile(path)):
        return None
    try:
        with open(path) as f:
            limits = [lim for lim in json.load(f) if lim['set'] == name]
        bad = [lim for lim in limits if not _complete(lim)]
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f'{path}: the melting-curve limits cannot be read ({exc!r})') from exc
    if bad:
        raise ValueError(f'{path}: incomplete melting-curve limit record {bad[0]!r}')
    return limits


def _complete(lim: dict) -> bool:
    """True when a limit record holds every value check_limits reads, as finite numbers >= 0."""

    def number(x):
        return type(x) in (int, float) and np.isfinite(x) and x >= 0

    if lim['check'] == FILE_START:
        starts = lim['starts']
        return (
            isinstance(starts, list)
            and len(starts) == 2
            and all(
                isinstance(st, list)
                and len(st) == 4
                and all(number(x) for x in st[1:3])
                and all(isinstance(x, str) for x in (st[0], st[3]))
                for st in starts
            )
        )
    v, f = lim['valid_to'], lim['fault_at']
    if lim['check'] == FILE_END:
        return number(v) and f is None
    return (
        (v, f) != (None, None)
        and all(x is None or number(x) for x in (v, f))
        and (None in (v, f) or v < f)
    )


def structure_limits(config) -> list[dict]:
    """Limits of the ``melting_dir`` that a Zalmoxis structure with a T-dependent mantle EOS reads.

    The structure solve reads the P-T curves itself (no EOS table), so the order check, the file
    limit and the file end apply, as on the temperature path. Above the first row the reader gives
    NaN and Zalmoxis takes the solid phase, so the file start stops there (``stop``). A PALEOS
    mantle takes the analytic PALEOS liquidus, so the list is empty for it and any other structure.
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
    start, end = range_limits(name, sol, liq)
    limits = (order_limit(name, sol, liq), file_limit(name, sol))
    return [*filter(None, limits), start | {'stop': STOP_STRUCTURE}, end]


def check_structure(dirs: dict, hf_row: dict, config) -> None:
    """Check the solved structure against the melting-curve limits of the run.

    The limits of the entropy path come from the P-S derivation of this run, else from
    ``LIMITS_FILE`` of a resumed run (``dirs['melting_curve_limits']``); ``structure_limits`` adds
    those of the structure solve (``dirs['structure_melting_limits']``).
    """
    if dirs.get('melting_curve_limits') is None:
        name = getattr(config.interior_struct, 'melting_dir', None)
        dirs['melting_curve_limits'] = read_limits(dirs.get('spider_eos_dir'), name) or []
    if 'structure_melting_limits' not in dirs:
        dirs['structure_melting_limits'] = structure_limits(config)
    limits = dirs['melting_curve_limits'] + dirs['structure_melting_limits']
    if limits:
        P = mantle_pressure_max(hf_row, dirs['output'], dirs.get('mantle_pressure_max'))
        check_limits(
            limits, P, mantle_pressure_min(dirs['output'], dirs.get('mantle_pressure_min'))
        )


def check_temperature_path(
    name: str, paths, pres, tmp_sol, tmp_liq, stop: str | None = None
) -> None:
    """Check the curves of the temperature path on the mesh: order, file limit, file start and end.

    Parameters
    ----------
    name : str
        Melting-curve set (``interior_struct.melting_dir``).
    paths : tuple of path-like
        Solidus and liquidus files; the solidus folder names the served record.
    pres, tmp_sol, tmp_liq : np.ndarray
        Mesh pressure [Pa] and the solidus and liquidus [K] evaluated there.
    stop : str or None
        Stop text of the file start (``STOP_GRADIENT``), or None to warn there.
    """
    pres = np.asarray(pres, dtype=float)
    v, fault = valid_to(pres, above(np.asarray(tmp_sol), np.asarray(tmp_liq)))
    order_lim = None if fault is None else make_limit(name, ORDER_CHECK, v, fault)
    start, end = range_limits(name, *paths)
    limits = [
        *filter(None, (order_lim, file_limit(name, paths[0]))),
        start | {'stop': stop},
        end,
    ]
    check_limits(limits, float(np.max(pres)), float(np.min(pres)))
