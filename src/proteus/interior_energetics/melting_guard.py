"""Valid pressure range of a melting-curve set, and the stop of a run that leaves it.

A set is the solidus and the liquidus file of ``interior_struct.melting_dir``. Its range is a dict
with ``set`` (name), ``valid_from`` and ``valid_to`` [Pa] and ``reason``, the check that ends it:

- the files end, or the solidus passes the liquidus (every reader);
- a curve reaches the edge of the EOS table that maps it to entropy, or the entropy of fusion is
  not positive (SPIDER, Aragog);
- the stored limit of a served record (``FILE_LIMITS``; readers without an EOS table).

A mantle deeper than ``valid_to`` raises ``MeltingCurveRangeError``. A mantle that starts above
``valid_from`` raises it only where the reader gives no value there. The range of the entropy curves
is kept in ``LIMITS_FILE`` next to them, for the later structure solves of a run or its resume.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np

log = logging.getLogger('fwl.' + __name__)

LIMITS_FILE = 'melting_curve_limits.json'
MARGIN = 1e-9  # relative round-off margin of the order check and the table edge
# Highest pressure [Pa] by record. Wolf_Bower+2018 holds T at the entropy maximum of its EOS
# table above it; test_wolf_bower_fails_where_the_record_shows derives the value.
FILE_LIMITS = {'r15728072': 397.0e9}


class MeltingCurveRangeError(ValueError):
    """The mantle reaches a pressure at which its melting-curve set is not valid."""


def read_pt_curve(path) -> tuple[np.ndarray, np.ndarray]:
    """Read a 2-column melting curve, pressure [Pa] and temperature [K], sorted by pressure.

    Raises
    ------
    ValueError
        A file that is not a table of numbers in 2 columns, fewer than 2 rows, a value that is not
        finite, a negative pressure, a temperature that is not above 0, or 2 rows at 1 pressure.
    """
    try:
        data = np.loadtxt(path, comments='#', ndmin=2)
    except ValueError as exc:
        raise ValueError(f'{path}: {exc}') from exc
    if data.shape[1] != 2 or data.shape[0] < 2:
        raise ValueError(f'{path}: expected 2-column (P, T) format, got shape {data.shape}')
    P, T = data[np.argsort(data[:, 0], kind='stable')].T
    if not np.all(np.isfinite(data)) or P[0] < 0.0 or T.min() <= 0.0 or np.any(np.diff(P) == 0):
        raise ValueError(
            f'{path}: needs finite values, temperatures above 0 K and 1 row per pressure, '
            'at 0 Pa or more'
        )
    return P, T


def last_valid(P: np.ndarray, bad: np.ndarray) -> float:
    """Last pressure [Pa] before the first bad row of an ascending ``P``.

    The last pressure when no row is bad. 0, which stops every run, when the first row is bad.
    """
    if not np.any(bad):
        return float(P[-1])
    first_bad = np.argmax(bad)
    return float(P[first_bad - 1]) if first_bad else 0.0


def ordered_to(P_s, solidus, P_l, liquidus, strict: bool = False) -> float:
    """Pressure [Pa] to which ``solidus`` stays at or below ``liquidus``, in T [K] or S [J/kg/K].

    Both curves are interpolated to the rows of either one, so a crossing between the rows of one
    file is found. Outside its rows a curve holds its end value, as it does in the solvers. Equal
    values, within round-off, are in order unless ``strict``.
    """
    P = np.union1d(P_s, P_l)
    gap = np.interp(P, P_l, liquidus) - np.interp(P, P_s, solidus)
    tolerance = MARGIN * np.max(np.abs(liquidus))
    return last_valid(P, gap <= tolerance if strict else gap < -tolerance)


def lower_end(limits: dict, valid_to: float, reason: str) -> None:
    """End the range ``limits`` at ``valid_to`` [Pa] for ``reason`` when that is a lower pressure."""
    if valid_to < limits['valid_to']:
        limits.update(valid_to=valid_to, reason=reason)


def file_range(name: str, solidus_path, liquidus_path) -> dict:
    """Range of a P-T pair from its files: the rows both files cover, and the order check."""
    P_s, T_s = read_pt_curve(solidus_path)
    P_l, T_l = read_pt_curve(liquidus_path)
    end, path = min((P_s[-1], solidus_path), (P_l[-1], liquidus_path))
    limits = {
        'set': name,
        'valid_from': float(max(P_s[0], P_l[0])),
        'valid_to': float(end),
        'reason': f'last row of {path}, with the first column read in Pa',
    }
    lower_end(limits, ordered_to(P_s, T_s, P_l, T_l), 'the solidus lies above the liquidus')
    return limits


def check_range(limits: dict, P_max: float, P_min: float | None = None) -> None:
    """Raise MeltingCurveRangeError if mantle pressures [Pa] exceed the set's range.

    Always check the deepest pressure, ``P_max``. Pass the shallowest pressure as
    ``P_min`` only for readers that give no value below the first tabulated pressure.
    """
    if not (np.isfinite(P_max) and P_max > 0.0):
        raise ValueError(
            f'the highest mantle pressure must be finite and above 0, got {P_max} Pa'
        )
    name = f'melting curves {limits["set"]!r}'
    if P_max > limits['valid_to']:
        raise MeltingCurveRangeError(
            f'{name} are valid to {limits["valid_to"] / 1e9:.6g} GPa ({limits["reason"]}); '
            f'the mantle reaches {P_max / 1e9:.6g} GPa'
        )
    if P_min is not None and P_min < limits['valid_from']:
        raise MeltingCurveRangeError(
            f'{name} start at {limits["valid_from"] / 1e9:.6g} GPa, but the mantle starts at '
            f'{P_min / 1e9:.6g} GPa, where they give no melting temperature. Add a first row at 0 GPa'
        )


def check_files(name: str, paths, P_max: float, P_min: float | None = None) -> None:
    """Check a reader of the P-T files ``paths`` (solidus, liquidus), which reads no EOS table.

    ``P_max`` and ``P_min`` as in ``check_range``.
    """
    limits = file_range(name, *paths)
    lower_end(
        limits, FILE_LIMITS.get(Path(paths[0]).parent.name, np.inf), 'limit of the served file'
    )
    check_range(limits, P_max, P_min)


def write_limits(eos_dir: str, limits: dict) -> None:
    """Write the range of the entropy curves in ``eos_dir`` to ``LIMITS_FILE``."""
    with open(os.path.join(eos_dir, LIMITS_FILE), 'w') as f:
        json.dump(limits, f)


def read_limits(eos_dir: str | None) -> dict | None:
    """Read the range of the entropy curves in ``eos_dir``, or None when no file holds it."""
    path = os.path.join(eos_dir or '', LIMITS_FILE)
    if not (eos_dir and os.path.isfile(path)):
        return None
    with open(path) as f:
        return json.load(f)


def reads_entropy_curves(config) -> bool:
    """Whether the interior solver reads entropy curves derived from ``melting_dir``.

    False for the constant-property mode, and for a PALEOS mantle EOS with the dummy or Zalmoxis
    structure, whose curves come with the PALEOS tables.
    """
    from proteus.utils.constants import PALEOS_REGISTRY_KEYS
    from proteus.utils.helper import energetics_eos_key

    struct, energetics = config.interior_struct, config.interior_energetics
    if energetics.module not in ('spider', 'aragog') or energetics.const_properties:
        return False
    return struct.module == 'spider' or (
        energetics_eos_key(struct.zalmoxis.mantle_eos) not in PALEOS_REGISTRY_KEYS
    )


def mantle_pressures(hf_row: dict, dirs: dict) -> tuple[float, float]:
    """Highest and lowest mantle pressure [Pa] of a Zalmoxis structure.

    The highest is the higher one of ``hf_row['P_cmb']`` and the mesh file. The lowest is that of
    the mesh, 0 without one; nodes at P <= 0 are padding past the surface.
    """
    from proteus.interior_energetics.adiabat import mesh_path

    mesh = mesh_path(dirs['output'])
    P = np.loadtxt(mesh, ndmin=2)[:, 1] if os.path.isfile(mesh) else np.empty(0)
    P = P[~(P <= 0.0)]
    P_max = np.maximum(hf_row.get('P_cmb') or 0.0, P.max(initial=0.0))
    return float(P_max), float(P.min()) if P.size else 0.0


def structure_reads_files(config) -> bool:
    """Whether the Zalmoxis structure reads the P-T files: a WolfBower2018 or RTPress100TPa mantle.

    Raises
    ------
    MissingMeltingCurveError
        It reads them, but ``melting_dir`` is not set: such a mantle has no density without them.
    """
    from proteus.interior_energetics.common import MissingMeltingCurveError
    from proteus.utils.constants import TDEP_EOS_PREFIXES
    from proteus.utils.helper import energetics_eos_key

    mantle_eos = config.interior_struct.zalmoxis.mantle_eos
    reads = (energetics_eos_key(mantle_eos) or '').startswith(TDEP_EOS_PREFIXES)
    if reads and config.interior_struct.melting_dir is None:
        raise MissingMeltingCurveError(
            'interior_struct.melting_dir is not set, but the Zalmoxis structure needs its melting '
            f'curves for the mantle EOS {mantle_eos!r}. Set melting_dir to a melting curve name '
            '(e.g. "Monteux-600").'
        )
    return reads


def check_structure(dirs: dict, hf_row: dict, config) -> None:
    """Check a solved Zalmoxis structure against the melting curves that the run reads.

    SPIDER and Aragog read the entropy curves in ``dirs['spider_eos_dir']``. The structure itself
    reads the P-T files for a WolfBower2018 or RTPress100TPa mantle and takes the solid phase
    above the first row, so it stops there. PALEOS curves are not checked.
    """
    from proteus.utils.data import FWL_DATA_DIR, resolve_melting_curve_files

    limits = read_limits(dirs.get('spider_eos_dir')) if reads_entropy_curves(config) else None
    reads_files = structure_reads_files(config)
    if limits is None and not reads_files:
        return
    P_max, P_min = mantle_pressures(hf_row, dirs)
    if limits is not None:
        check_range(limits, P_max)
    if reads_files:
        name = config.interior_struct.melting_dir
        paths = resolve_melting_curve_files(name, data_root=FWL_DATA_DIR)
        check_files(name, paths, P_max, P_min)


def check_solver(dirs: dict, hf_row: dict, config, aragog_solver=None) -> None:
    """Check the deepest pressure that SPIDER or Aragog used in its last step.

    On the dummy and SPIDER structures it follows the gravity of the step, and after a resume the
    mesh can differ from the row. SPIDER writes ``hf_row['P_cmb']`` [Pa]; Aragog does not, so its
    basic nodes give the value.
    """
    limits = read_limits(dirs.get('spider_eos_dir')) if reads_entropy_curves(config) else None
    if limits is not None:
        P = hf_row['P_cmb'] if aragog_solver is None else np.max(aragog_solver._P_basic_flat)
        check_range(limits, float(P))


def check_resumed_limits(dirs: dict, config) -> None:
    """Check the mesh file of a resumed run, and warn when its curves have no range or another set.

    The solver reads the curves already in ``dirs['spider_eos_dir']``, so a range stored there
    applies whatever ``melting_dir`` names. The mesh file that SPIDER takes can be newer than the
    resumed row, and a solve that fails keeps the pressure of the row.
    """
    if not reads_entropy_curves(config):
        return
    eos_dir, name = dirs.get('spider_eos_dir'), config.interior_struct.melting_dir
    limits = read_limits(eos_dir)
    if limits is None:
        log.warning(
            '%s holds no pressure limits of the melting curves %r: this run does not check '
            'whether its mantle leaves their valid range',
            eos_dir,
            name,
        )
        return
    if limits['set'] != name:
        log.warning(
            'the resumed run reads the melting curves %r, but melting_dir names %r; the limits '
            'of %r apply',
            limits['set'],
            name,
            limits['set'],
        )
    if dirs.get('spider_mesh'):
        check_range(limits, float(np.max(np.loadtxt(dirs['spider_mesh'])[:, 1])))
