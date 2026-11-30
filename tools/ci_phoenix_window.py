"""Keep the PHOENIX Teff/log g window that the std-config nightly test reads offline.

The "Download full integration data" step of ``.github/actions/setup-proteus/action.yml``
runs this on Linux runners. It reads the ``window:`` key of the ``stellar_spectra_phoenix``
block in ``.github/data-manifest.yaml``; that file is also part of the FWL_DATA cache key,
so a new window gives a new key and a fresh fetch.

Two failure classes:

- a missing or malformed window stops the step (exit 1) before any fetch;
- a failure after that (fetch, unpack, prune, no file in the window) prints a
  ``::warning::``, removes the grid and its archive so the cache never saves a
  full grid, and exits 0; the std-config nightly test then fails on the missing file.

A broken ``input/all_options.toml`` raises and stops the step.
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path
from typing import NamedTuple

MANIFEST = Path('.github/data-manifest.yaml')
CONFIG = 'input/all_options.toml'
MARKER = '.ci-window'
_NUM = r'(\d+(?:\.\d+)?)'
WINDOW_RE = re.compile(rf'Teff(\d+)-(\d+)_logg{_NUM}-{_NUM}')
SPECTRUM_RE = re.compile(rf'LTE_T(\d+)_logg{_NUM}_')


class Window(NamedTuple):
    """A Teff [K] and log g [cgs] range, bounds inclusive."""

    label: str
    teff_lo: int
    teff_hi: int
    logg_lo: float
    logg_hi: float

    def contains(self, name: str) -> bool:
        """Return True if the PHOENIX spectrum file ``name`` lies inside the window."""
        m = SPECTRUM_RE.match(name)
        return bool(m) and (
            self.teff_lo <= int(m[1]) <= self.teff_hi
            and self.logg_lo <= float(m[2]) <= self.logg_hi
        )


def parse_window(text: str) -> Window:
    """Read the window of the ``stellar_spectra_phoenix`` block from the manifest text.

    Raises
    ------
    ValueError
        If the block or its ``window:`` line is missing or repeated, or the value is
        not ``Teff<lo>-<hi>_logg<lo>-<hi>`` with lo <= hi.
    """
    lines = text.splitlines()
    starts = [
        i
        for i, s in enumerate(lines)
        if re.fullmatch(r'\s*stellar_spectra_phoenix:\s*(#.*)?', s)
    ]
    if len(starts) != 1:
        raise ValueError(f'expected 1 stellar_spectra_phoenix block, found {len(starts)}')
    indent = len(lines[starts[0]]) - len(lines[starts[0]].lstrip())
    values = []
    for line in lines[starts[0] + 1 :]:
        body = line.split('#', 1)[0].rstrip()
        if not body:
            continue
        if len(body) - len(body.lstrip()) <= indent:
            break
        if m := re.fullmatch(r'\s*window:\s*(.*)', body):
            values.append(m[1])
    if len(values) != 1:
        raise ValueError(
            f'expected 1 window: line in stellar_spectra_phoenix, found {len(values)}'
        )
    value = values[0]
    if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
        value = value[1:-1]
    m = WINDOW_RE.fullmatch(value)
    if not m or int(m[1]) > int(m[2]) or float(m[3]) > float(m[4]):
        raise ValueError(f'malformed PHOENIX window {value!r} in stellar_spectra_phoenix')
    return Window(value, int(m[1]), int(m[2]), float(m[3]), float(m[4]))


def apply_window(win: Window, grid: Path, base: Path, fetch) -> int:
    """Fetch the grid when its marker differs from the window and keep only the window.

    ``fetch(force)`` returns True when the unpacked grid is on disk. Returns the number
    of spectra kept, or 0 after a failure, which warns and removes the grid and archives.
    """
    marker = grid / MARKER
    stale = not marker.is_file() or marker.read_text() != win.label
    try:
        if not fetch(stale):
            raise RuntimeError('PHOENIX grid fetch failed')
        for path in grid.glob('LTE_T*.txt'):
            if not win.contains(path.name):
                path.unlink()
        for path in base.glob('*.zip'):
            path.unlink()
        kept = len(list(grid.glob('LTE_T*.txt')))
        if not kept:
            raise RuntimeError(f'PHOENIX window {win.label} kept no file in {grid}')
        marker.write_text(win.label)
    except Exception as exc:
        print(f'::warning::{exc}; the std-config nightly test will fail')
        shutil.rmtree(grid, ignore_errors=True)
        for path in base.glob('*.zip'):
            path.unlink(missing_ok=True)
        return 0
    print(f'PHOENIX: kept {kept} files ({win.label}) in {grid}')
    return kept


def main(manifest: Path = MANIFEST, config: str = CONFIG) -> int:
    """Validate the window, then fetch and prune the grid of ``config``; return the exit code."""
    try:
        win = parse_window(Path(manifest).read_text())
    except (OSError, ValueError) as exc:
        print(f'::error::{exc}')
        return 1
    from proteus.config import read_config_object
    from proteus.data import STELLAR_SPECTRA_PHOENIX, dataset_dir
    from proteus.utils.data import GetFWLData, download_phoenix
    from proteus.utils.phoenix_helper import phoenix_param

    mors = read_config_object(config).star.mors
    base = dataset_dir(STELLAR_SPECTRA_PHOENIX, data_root=GetFWLData())
    grid = base / (
        f'FeH{phoenix_param(mors.phoenix_FeH, kind="FeH")}'
        f'_alpha{phoenix_param(mors.phoenix_alpha, kind="alpha")}'
    )
    apply_window(
        win,
        grid,
        base,
        lambda force: download_phoenix(
            FeH=mors.phoenix_FeH, alpha=mors.phoenix_alpha, force=force
        ),
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
