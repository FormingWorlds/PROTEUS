#!/usr/bin/env python3
"""Translate a PROTEUS configuration file from an earlier 3.x format version to the current one.

Each version step changed defaults that a file can rely on without stating them, so the loader refuses an older file. This tool applies every step from the version of the file to the current one (``STEPS``):

- 3.0 to 3.1: ``escape.zephyrus.scheme`` is new and defaults to ``"dispatcher"``, the ZEPHYRUS regime dispatcher. Under it an unset ``escape.reservoir`` resolves to ``"pxuv"``, ``escape.hill_clamp`` to off, and ``escape.zephyrus.tidal`` to on. 3.0 computed energy-limited escape with ``"outgas"``, the Hill clip on, and the tidal factor off, which ``scheme = "el"`` reproduces. ``atmos_clim.p_top`` went from 1e-6 to 1e-10 bar, so that the XUV wind base of the dispatcher lies inside the atmosphere column.
- 3.1 to 3.2: the default spectral file went from Honeyside with 48 bands to Proudspire with 64 bands. AGNI includes the gas continuum by default. If an AGNI or grid file omits ``atmos_clim.continua``, the tool writes nothing for it and prints a notice that AGNI results change.
- 3.2 to 3.3: pin the fixed IW offset with ``planet.fO2_source = "user_constant"``.
- 3.3 to 3.4: the tool writes ``atmos_clim.agni.psurf_thresh = 0.1`` (bar) where the file omits it. The default for new files is 0.0001 bar. It also writes ``outgas.spherical_mass = false``, the gas mass of a flat layer, which every earlier version used.

The tool pins the settings above where the file leaves them unset, keeps every value the file states, and writes the current ``config_version``. Comments and layout are kept. The pins are written whatever modules the file selects, so a grid that switches a module per case keeps them.

The tool also removes the keys that are no longer read (``RETIRED``), which the loader refuses. A file of the current version only has these keys removed.

A grid file (one with ``ref_config``) only has its ``config_version`` updated,
since the grid manager does not read the key and the pins belong in the
reference config. A grid that varies a retired key is refused, since its cases
change without that dimension.

Usage
-----
    python tools/migrate_config_v3.py old.toml -o new.toml
    python tools/migrate_config_v3.py old.toml      # writes old.v3_4.toml
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

import tomlkit

# One entry per step: from version, to version, dotted path -> default before the step.
STEPS = (
    ('3.0', '3.1', {'escape.zephyrus.scheme': 'el', 'atmos_clim.p_top': 1.0e-6}),
    (
        '3.1',
        '3.2',
        {'atmos_clim.spectral_group': 'Honeyside', 'atmos_clim.spectral_bands': '48'},
    ),
    ('3.2', '3.3', {'planet.fO2_source': 'user_constant'}),
    (
        '3.3',
        '3.4',
        {'atmos_clim.agni.psurf_thresh': 0.1, 'outgas.spherical_mass': False},
    ),
)
OLDEST_VERSION, NEW_VERSION = STEPS[0][0], STEPS[-1][1]


def pins_from(version: str) -> dict:
    """Return old defaults to pin, raising ValueError for an unknown version."""
    known = [old for old, _, _ in STEPS] + [NEW_VERSION]
    if version not in known:
        raise ValueError(f'expected config_version {", ".join(known)}, found "{version}"')
    pins = {}
    for _, _, changed in reversed(STEPS[known.index(version) :]):
        pins.update(changed)
    return pins


# Keys no longer read; the loader gives the reason for each (RETIRED_KEYS in config/orphans.py)
RETIRED = (
    'interior_struct.zalmoxis.lowt_extension',
    'orbit.obliqua.solid.bulk_l',
    'orbit.obliqua.solid.dbulk_power',
)


def _table(doc, keys: list[str]):
    """Return the table at ``keys``, creating any that are missing."""
    node = doc
    for key in keys:
        if key not in node:
            node[key] = tomlkit.table()
        node = node[key]
    return node


def _has(doc, path: str) -> bool:
    node = doc
    for key in path.split('.'):
        if not hasattr(node, 'keys') or key not in node:
            return False
        node = node[key]
    return True


def drop_retired(doc) -> list[str]:
    """Remove the ``RETIRED`` keys from a parsed document and return their paths."""
    dropped = []
    for path in RETIRED:
        if _has(doc, path):
            *parents, leaf = path.split('.')
            del _table(doc, parents)[leaf]
            dropped.append(path)
    return dropped


def migrate(doc) -> list[str]:
    """Translate a parsed 3.x document in place and return what was pinned.

    A document of the current version takes no pins. The ``RETIRED`` keys are left to
    :func:`drop_retired`. An unknown version raises the ``ValueError`` of :func:`pins_from`,
    and a grid with a retired key as a dimension also raises ``ValueError``.
    """
    pins = pins_from(str(doc.get('config_version', OLDEST_VERSION)))
    if varied := [path for path in RETIRED if path in doc]:
        raise ValueError(
            f'the file has the quoted key {", ".join(varied)}, which PROTEUS no longer reads. '
            'Remove it by hand: a grid without this dimension has other cases.'
        )
    doc['config_version'] = NEW_VERSION
    if 'ref_config' in doc:
        return []
    pinned = []
    for path, value in pins.items():
        if _has(doc, path):
            continue
        *parents, leaf = path.split('.')
        _table(doc, parents)[leaf] = value
        pinned.append(f'{path} = {tomlkit.item(value).as_string()}')
    return pinned


def wrong_type(doc) -> str | None:
    """Return which key that this tool reads has the wrong type, or None."""
    for path in (
        *pins_from(OLDEST_VERSION),
        *RETIRED,
        'outgas.lid_seal.enabled',
        'outgas.calliope.melt_oxygen',
    ):
        *parents, _ = path.split('.')
        node = doc
        for depth, key in enumerate(parents, 1):
            node = node.get(key, {})
            if not hasattr(node, 'keys'):
                return f'{".".join(parents[:depth])} must be a [section]'
    if isinstance(doc.get('atmos_clim', {}).get('p_top'), bool):
        return 'atmos_clim.p_top must be a pressure in bar, not a boolean'
    return None


def limit_problem(doc) -> str | None:
    """Return why PROTEUS refuses the pressure limit of a translated document, or None."""
    from migrate_config_v2_to_v3 import _stub_pipeline

    _stub_pipeline()
    from proteus.config._atmos_clim import Agni, AtmosClim, _check_agni_pressure_grid

    clim, default = doc.get('atmos_clim', {}), AtmosClim()
    stated = clim.get('agni', {}).get('psurf_thresh', default.agni.psurf_thresh)
    try:
        levels = int(clim.get('num_levels', default.num_levels))
        limit = Agni(psurf_thresh=stated).psurf_thresh
        if clim.get('module', default.module) == 'agni':
            _check_agni_pressure_grid(clim.get('p_top', default.p_top), levels, limit)
    except (TypeError, ValueError, OverflowError) as exc:
        return str(exc)
    return None


def _flat(data: dict, prefix: str = '') -> dict:
    out = {}
    for key, value in data.items():
        path = f'{prefix}{key}'
        if isinstance(value, dict):
            out.update(_flat(value, path + '.'))
        else:
            out[path] = value
    return out


def check(before: str, after: str) -> list[str]:
    """Problems with a translation: what changed beyond the version and the pins.

    Values compare by ``repr``, so that NaN equals NaN.
    Both texts are read back with ``tomllib``, so a pin that tomlkit placed
    where it changes the meaning of other keys (after dotted keys, or inside an
    inline table) is caught here rather than by the loader later.
    """
    try:
        old, new = _flat(tomllib.loads(before)), _flat(tomllib.loads(after))
    except tomllib.TOMLDecodeError as exc:
        return [f'the output is not valid TOML ({exc})']
    pins = (
        {} if 'ref_config' in old else pins_from(str(old.get('config_version', OLDEST_VERSION)))
    )
    want = {k: v for k, v in old.items() if k not in RETIRED}
    want['config_version'] = NEW_VERSION
    want.update({k: v for k, v in pins.items() if k not in old})
    problems = [f'{k} is missing or changed' for k in want if repr(new.get(k)) != repr(want[k])]
    problems += [f'{k} was added' for k in new if k not in want]
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('input', type=Path, help='3.x config or grid file')
    suffix = f'.v{NEW_VERSION.replace(".", "_")}.toml'
    parser.add_argument(
        '-o', '--output', type=Path, help=f'output path (default: <input>{suffix})'
    )
    args = parser.parse_args(argv)

    out = args.output or args.input.with_suffix(suffix)
    if out.resolve() == args.input.resolve():
        print('Refusing to overwrite the input file. Choose another --output.', file=sys.stderr)
        return 1
    if out.exists():
        print(f'{out} exists. Choose another --output.', file=sys.stderr)
        return 1

    text = args.input.read_text()
    doc = tomlkit.parse(text)
    if 'version' in doc and 'config_version' not in doc:
        print(
            f'{args.input}: a file with version and without config_version is from before 3.0. '
            'Run tools/migrate_config_v2_to_v3.py first. Nothing was written.',
            file=sys.stderr,
        )
        return 1
    version = str(doc.get('config_version', OLDEST_VERSION))
    if problem := wrong_type(doc):
        print(f'{args.input}: {problem}. Nothing was written.', file=sys.stderr)
        return 1
    try:
        pinned = migrate(doc)
    except ValueError as exc:
        print(f'{args.input}: {exc}', file=sys.stderr)
        return 1
    dropped = drop_retired(doc)
    problems = check(text, tomlkit.dumps(doc))
    if problems:
        keys = [path.split('.') for path in pins_from(version)]
        tables = ', '.join(
            sorted({'.'.join(key[:n]) for key in keys for n in range(1, len(key))})
        )
        print(
            f'{args.input}: the translation would change the file, so nothing was written. '
            f'Write {tables} as [section] tables, not dotted keys or inline tables, and put '
            'config_version first. ' + '. '.join(problems),
            file=sys.stderr,
        )
        return 1
    out.write_text(tomlkit.dumps(doc))

    print(f'Wrote {out} (config_version = "{NEW_VERSION}")')
    clim = doc.get('atmos_clim', {})
    if (
        version in ('3.0', '3.1')
        and ('ref_config' in doc or clim.get('module', 'agni') == 'agni')
        and 'continua' not in clim
        and 'atmos_clim.continua' not in doc
    ):
        print(
            'AGNI now includes the gas continuum by default (atmos_clim.continua), '
            'so AGNI runs with a spectral file give different results.'
        )
    if any(line.startswith('planet.fO2_source =') for line in pinned):
        print(
            'New files use planet.fO2_source = "from_O_budget" by default. '
            'For element budgets with CALLIOPE or atmodeller, the default chemistry solve sets the initial oxygen inventory. '
            'This file keeps the fixed offset with planet.fO2_source = "user_constant".'
        )
    if (
        version != NEW_VERSION
        and 'ref_config' not in doc
        and doc.get('outgas', {}).get('lid_seal', {}).get('enabled') is True
        and not _has(doc, 'outgas.calliope.melt_oxygen')
    ):
        print(
            'PROTEUS refuses the new file. A sealed lid (outgas.lid_seal.enabled = true) '
            'requires outgas.calliope.melt_oxygen = "none".'
        )
    if problem := limit_problem(doc):
        print(f'PROTEUS refuses the new file: {problem}')
    for line in pinned:
        print(f'  pinned {line}')
    for path in dropped:
        print(f'  removed {path} (no longer read)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
