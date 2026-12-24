from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.constants as const

log = logging.getLogger('fwl.' + __name__)

OBS_SOURCES = ('outgas', 'profile', 'offchem')


STAR_JOIN_WINDOW = 2.0  # a spectrum joined at wavelength L is scaled over [L / 2, L]
STAR_PLANCK_JOIN_WINDOW = 1.01  # the Planck tail is scaled over the last 1 % in wavelength
STAR_JOIN_MIN_POINTS = 5  # a join window holds at least this many points of the spectrum
STAR_EXT_STEP = 1.0e-3  # step in ln(wavelength) of the Planck extension


def check_stellar_spectrum(path: str | None) -> None:
    """Require the file of `observe.stellar_spectrum`, after expanding ~ and variables.

    Called when observe runs, not at config load, so a config that names a file on one
    machine still loads on another (grids, plotting). None means no file is used.
    """
    if path is None:
        return
    if not os.path.isfile(os.path.expandvars(os.path.expanduser(path))):
        raise FileNotFoundError(f'observe.stellar_spectrum: no file at {path!r}')


def latest_sflux_path(outdir: str) -> Path:
    """Path of the stellar spectrum ``data/<time>.sflux`` with the largest numeric time."""
    data_dir = Path(outdir) / 'data'
    numbered = []
    for fpath in data_dir.glob('*.sflux'):
        try:
            numbered.append((float(fpath.stem), fpath))
        except ValueError:
            continue
    if not numbered:
        raise FileNotFoundError(f"No stellar spectrum files (*.sflux) found in '{data_dir}'")
    return max(numbered, key=lambda item: item[0])[1]


def read_spectrum(fpath: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a two-column spectrum: wavelength [nm] and flux [erg s-1 cm-2 nm-1].

    Header lines that do not start with a number are skipped, as are lines
    starting with '#'. The rows are returned in order of increasing wavelength.
    """
    skip = 0
    with open(fpath) as handle:
        for line in handle:
            try:
                float(line.split()[0])
                break
            except (ValueError, IndexError):
                skip += 1
    data = np.loadtxt(fpath, skiprows=skip, comments='#', usecols=(0, 1), ndmin=2)
    order = np.argsort(data[:, 0])
    return data[order, 0], data[order, 1]


def black_body_start(fpath: str | Path) -> float:
    """Wavelength [nm] above which a ``.sflux`` file holds a black body, inf without one.

    `proteus.star.wrapper.write_spectrum` names it in the header line.
    """
    with open(fpath) as handle:
        found = re.search(r'black body above (\S+) nm', handle.readline())
    return float(found[1]) if found else np.inf


def planck_lambda(wl_nm: np.ndarray, temperature: float) -> np.ndarray:
    """Planck spectral radiance at `wl_nm` [nm] and `temperature` [K] [W m-3 sr-1]."""
    wl = np.asarray(wl_nm, dtype=float) * 1.0e-9
    x = const.h * const.c / (wl * const.k * temperature)
    return 2 * const.h * const.c**2 / wl**5 / np.expm1(x)


def _join_scale(
    wl: np.ndarray, flux: np.ndarray, model, window: float = STAR_JOIN_WINDOW
) -> float:
    """Median ratio of `flux` to `model(wl)` over the reddest factor `window` of `wl`.

    `model` is evaluated only where it is defined (it returns NaN elsewhere). A window
    that holds fewer than STAR_JOIN_MIN_POINTS points takes the last that many instead.
    """
    sel = wl >= wl[-1] / window
    if sel.sum() < STAR_JOIN_MIN_POINTS:
        sel = np.arange(len(wl)) >= len(wl) - STAR_JOIN_MIN_POINTS
    ratio = flux[sel] / model(wl[sel])
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    if len(ratio) < 2:
        raise ValueError(
            f'Cannot join a spectrum to the stellar spectrum: no overlap between '
            f'{wl[-1] / window:.0f} and {wl[-1]:.0f} nm'
        )
    return float(np.median(ratio))


def stellar_spectrum(
    outdir: str, extension: str | None, t_star: float | None, wl_max_nm: float, purpose: str
) -> tuple[np.ndarray, np.ndarray]:
    """Latest stellar spectrum of the run, extended to at least `wl_max_nm` [nm].

    Returns wavelength [nm] and flux [erg s-1 cm-2 nm-1] at the distance of the
    ``.sflux`` file. Past the end of the star's own spectrum in that file, the spectrum
    continues with `extension` (a spectrum file, `observe.stellar_spectrum`) in place of the
    black body that the star module can write there, then, if the result still ends before
    `wl_max_nm`, with a Planck curve at `t_star` [K]. Each
    continuation sets the shape and the run's own spectrum sets the level: the file is
    scaled to the median ratio over the reddest factor STAR_JOIN_WINDOW of what comes
    before it, which it shares the molecular bands with; the Planck curve, which has no
    bands, over the last STAR_PLANCK_JOIN_WINDOW only, so it starts where the spectrum
    ends. `purpose` names the caller in the log messages.
    """
    star_file = latest_sflux_path(outdir)
    wl, flux = read_spectrum(star_file)
    end = min(black_body_start(star_file), wl[-1])
    if extension is not None:
        own = wl <= end
        wl, flux = wl[own], flux[own]
        if end < wl_max_nm:
            fpath = os.path.expandvars(os.path.expanduser(extension))
            wl_x, flux_x = read_spectrum(fpath)
            scale = _join_scale(
                wl, flux, lambda w: np.interp(w, wl_x, flux_x, left=np.nan, right=np.nan)
            )
            beyond = wl_x > end
            log.info(
                f'{purpose}: stellar spectrum continued from {end / 1e3:.2f} um with {fpath}'
            )
            wl = np.concatenate([wl, wl_x[beyond]])
            flux = np.concatenate([flux, scale * flux_x[beyond]])
            end = wl[-1]
    if end >= wl_max_nm:
        return wl, flux

    source = 'the black body of the star module'
    if wl[-1] < wl_max_nm:
        if t_star is None or not t_star > 0:
            raise ValueError(f'{purpose}: a Planck extension needs T_star > 0, got {t_star}')
        source = f'a {t_star:.0f} K Planck extension'
        scale = _join_scale(
            wl, flux, lambda w: planck_lambda(w, t_star), STAR_PLANCK_JOIN_WINDOW
        )
        n_ext = int(np.ceil(np.log(wl_max_nm / wl[-1]) / STAR_EXT_STEP))
        ext = wl[-1] * np.exp(STAR_EXT_STEP * np.arange(1, n_ext + 1))
        wl = np.concatenate([wl, ext])
        flux = np.concatenate([flux, scale * planck_lambda(ext, t_star)])
    log.warning(
        f'{purpose} needs the stellar spectrum up to {wl_max_nm / 1e3:.1f} um, but it ends at '
        f'{end / 1e3:.2f} um. Using {source}, which misses the molecular bands of cool stars; '
        'consider setting observe.stellar_spectrum to a stellar spectrum that covers this range.'
    )
    return wl, flux


def get_transit_fpath(outdir: str, source: str, stage: str):
    """Get the path to the transit spectrum file."""
    return os.path.join(outdir, 'observe', f'transit_{source}_{stage}.csv')


def get_eclipse_fpath(outdir: str, source: str, stage: str):
    """Get the path to the eclipse spectrum file."""
    return os.path.join(outdir, 'observe', f'eclipse_{source}_{stage}.csv')


def read_transit(outdir: str, source: str, stage: str):
    """Read the transit spectrum file."""
    fpath = get_transit_fpath(outdir, source, stage)
    if not os.path.isfile(fpath):
        raise FileNotFoundError(f"Transit spectrum file '{fpath}' not found.")
    return pd.read_csv(fpath, sep=r'\s+')


def read_eclipse(outdir: str, source: str, stage: str):
    """Read the eclipse spectrum file."""
    fpath = get_eclipse_fpath(outdir, source, stage)
    if not os.path.isfile(fpath):
        raise FileNotFoundError(f"Eclipse spectrum file '{fpath}' not found.")
    return pd.read_csv(fpath, sep=r'\s+')
