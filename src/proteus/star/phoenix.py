# Everything that has to do with PHOENIX stellar spectra
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import scipy.constants as const

from proteus.data import STELLAR_SPECTRA_PHOENIX, dataset_dir
from proteus.utils.constants import M_sun, R_sun, const_G
from proteus.utils.data import RELOCATE_HINT, GetFWLData, download_phoenix
from proteus.utils.helper import UpdateStatusfile
from proteus.utils.phoenix_helper import (
    PHOENIX_TEFF,
    phoenix_filename,
    phoenix_param,
    phoenix_to_grid,
)

log = logging.getLogger('fwl.' + __name__)

if TYPE_CHECKING:
    from proteus import Proteus

# Mass limits on stellar tracks [Msun]
MASS_LIM = {'spada': (0.10, 1.25), 'baraffe': (0.01, 1.40)}

LOGG_GRID = np.arange(3.0, 6.1, 0.5)  # the log g of the PHOENIX files that a star can need
WL_BINS = np.geomspace(300.5, 2499.0, 423)  # edges of bins of resolution 200 in the files [nm]
WL_MID = np.sqrt(WL_BINS[1:] * WL_BINS[:-1])  # their centres [nm]


def log_g(mass: float, radius: float) -> float:
    """Surface gravity log10(g [cm s-2]) of a star of `mass` [M_sun] and `radius` [R_sun]."""
    return float(np.log10(100 * const_G * mass * M_sun / (radius * R_sun) ** 2))


def phoenix_params(handler: Proteus, stellar_track=None, age_yr: float | None = None):
    """
    Build PHOENIX parameters.

    Parameters
    ----------
    handler : Proteus
        Proteus object instance
    stellar_track :
        MORS stellar track object (mors.Star or BaraffeTrack), if available.
        If provided, it is used to compute Teff and radius when missing.
    age_yr : float, optional
        Stellar age in years at which PHOENIX should represent the star.
        If None, defaults to config.star.mors.age_now.

    Returns
    -------
    dict
        Dictionary with keys: 'Teff', 'logg', 'radius', 'FeH', 'alpha'.

        - Teff   : effective temperature [K]
        - logg   : surface gravity log10(g [cgs])
        - radius : stellar radius [R_sun]
        - FeH    : [Fe/H]
        - alpha  : [alpha/M]
    """
    star_cfg = handler.config.star
    mors_cfg = star_cfg.mors

    if age_yr is None:
        age_yr = mors_cfg.age_now * 1e9  # Gyr -> yr

    # Composition parameters from config
    FeH = mors_cfg.phoenix_FeH
    alpha = mors_cfg.phoenix_alpha

    if FeH == 0.0:
        log.info(
            'PHOENIX: Using solar metallicity [Fe/H]=0.0. Set star.mors.FeH to change the composition.'
        )
    if alpha == 0.0:
        log.info(
            'PHOENIX: Using solar [alpha/M]=0.0. Set star.mors.alpha to change the alpha fraction.'
        )

    # Overrides from config
    Teff = getattr(mors_cfg, 'phoenix_Teff', None)
    radius = getattr(mors_cfg, 'phoenix_radius', None)  # [R_sun]
    logg = getattr(mors_cfg, 'phoenix_log_g', None)  # log10(g [cgs])

    # If we have a stellar track, use it to fill Teff / radius
    if stellar_track is not None:
        age_Myr = age_yr / 1e6

        # Track type: 'spada' vs 'baraffe'
        track_type = mors_cfg.tracks

        if Teff is None:
            if track_type == 'spada':
                Teff = float(stellar_track.Value(age_Myr, 'Teff'))
            else:  # baraffe
                Teff = float(stellar_track.BaraffeStellarTeff(age_yr))
            log.info(
                f'PHOENIX: Assuming calculated effective temperature {Teff:.0f} K from {track_type} tracks'
            )

        if radius is None:
            if track_type == 'spada':
                radius = float(stellar_track.Value(age_Myr, 'Rstar'))  # [R_sun]
            else:  # baraffe
                radius = float(stellar_track.BaraffeStellarRadius(age_yr))  # [R_sun]
            log.info(
                f'PHOENIX: Assuming calculated stellar radius {radius:.2f} R_sun from {track_type} tracks'
            )

    # If log g is missing but we know mass and radius, compute it
    if logg is None and radius is not None:
        # Only use allowed mass range for the chosen tracks
        Mstar = float(star_cfg.mass)
        Mmin, Mmax = MASS_LIM[mors_cfg.tracks]

        if not (Mmin <= Mstar <= Mmax):
            msg = (
                f'Cannot compute log g: stellar mass {Mstar:.3f} Msun outside of '
                f'allowed range [{Mmin:.2f}, {Mmax:.2f}] for {mors_cfg.tracks} tracks. '
                'Please set log g manually, adjust the star mass or use a different stellar track.'
            )
            log.error(msg)

            UpdateStatusfile(handler.directories, 23)
            raise ValueError(msg)

        logg = log_g(Mstar, radius)

        log.info(
            f'PHOENIX: Assuming calculated surface gravity log g = {logg:.2f} from mass and radius'
        )

    return {
        'Teff': Teff,
        'logg': logg,
        'radius': radius,
        'FeH': FeH,
        'alpha': alpha,
    }


def ln_planck_ratio(wl, teff: float, teff_ref: float):
    """ln of the ratio of the black bodies at `teff` and `teff_ref` [K] at `wl` [nm].

    Written with the difference of the exponents, so it stays finite at short wavelengths.
    """
    x, x_ref = (const.h * const.c / (const.k * T * wl * 1e-9) for T in (teff, teff_ref))
    return x_ref - x + np.log(np.expm1(-x_ref) / np.expm1(-x))


def _weights(grid, value):
    """Grid points with positive interpolation weight for a value inside the grid."""
    i = min(np.searchsorted(grid, value, side='right') - 1, len(grid) - 2)
    x = (value - grid[i]) / (grid[i + 1] - grid[i])
    return [(grid[j], w) for j, w in ((i, 1 - x), (i + 1, x)) if w > 0]


class PhoenixGrid:
    """PHOENIX spectra at the stellar surface for one composition, at any Teff and log g.

    ln(flux) is linear in Teff and in log g between the four nearest files. Outside the
    grid it is the value at the edge times the ratio of two black bodies.

    Parameters
    ----------
    folder : Path
        Folder with the files of this composition.
    FeH, alpha : float
        [Fe/H] and [alpha/M] of the files.
    """

    def __init__(self, folder: Path, FeH: float, alpha: float):
        self.folder, self.FeH, self.alpha = folder, FeH, alpha
        self._files: dict = {}

    def _read(self, teff: float, logg: float) -> dict:
        """Wavelengths [nm], ln(flux), and ln(mean flux) in WL_BINS, of the file at a grid point."""
        name = phoenix_filename(teff, logg, self.FeH, self.alpha)
        if name not in self._files:
            if not (self.folder / name).is_file():
                raise FileNotFoundError(
                    f'{name} is missing in {self.folder}. Delete that folder, then run '
                    f'`proteus get phoenix --feh {self.FeH:+0.1f} --alpha {self.alpha:+0.1f}`.'
                )
            wl, fl = np.loadtxt(self.folder / name, comments='#', usecols=(0, 1), unpack=True)
            light = np.append(0.0, np.cumsum(0.5 * (fl[1:] + fl[:-1]) * np.diff(wl)))
            bins = np.diff(np.interp(WL_BINS, wl, light)) / np.diff(WL_BINS)
            ln_flux = np.log(np.maximum(fl, 1e-30))
            self._files[name] = {'wl': wl, 'spectrum': ln_flux, 'bins': np.log(bins)}
        return self._files[name]

    def _interpolate(self, teff: float, logg: float, key: str) -> tuple[np.ndarray, np.ndarray]:
        """Wavelengths [nm] and ln(flux) at `teff` [K] and `logg`."""
        if not (0 < teff < np.inf and np.isfinite(logg)):
            raise ValueError(f'PHOENIX needs a Teff above 0 and a log g, got {teff} and {logg}')
        edge = np.clip(teff, PHOENIX_TEFF[0], PHOENIX_TEFF[-1])
        temperatures = _weights(PHOENIX_TEFF, edge)
        gravities = _weights(LOGG_GRID, np.clip(logg, LOGG_GRID[0], LOGG_GRID[-1]))
        files = [(self._read(t, g), a * b) for t, a in temperatures for g, b in gravities]
        wl = files[0][0]['wl'] if key == 'spectrum' else WL_MID
        ln_flux = sum(weight * file[key] for file, weight in files)
        return wl, ln_flux + ln_planck_ratio(wl, teff, edge)

    def ln_bins(self, teff: float, logg: float) -> np.ndarray:
        """ln of the mean flux [erg s-1 cm-2 nm-1] in each of WL_BINS."""
        return self._interpolate(teff, logg, 'bins')[1]

    def spectrum(self, teff: float, logg: float) -> tuple[np.ndarray, np.ndarray]:
        """Wavelengths [nm] and flux [erg s-1 cm-2 nm-1] at the resolution of the files."""
        wl, ln_flux = self._interpolate(teff, logg, 'spectrum')
        return wl, np.exp(ln_flux)


def phoenix_grid(handler: Proteus, teffs) -> PhoenixGrid:
    """PHOENIX grid for a star that has the effective temperatures `teffs` [K] on its track.

    A star has one composition at all ages, the grid point nearest to `star.mors.phoenix_FeH` and
    `phoenix_alpha`: a change of the composition with age would be a jump of the spectrum.
    [alpha/M] other than 0 exists from 3500 K (4000 K for [Fe/H] = -3) to 8000 K only, so it
    becomes 0 when any of `teffs` is outside. A missing grid is downloaded, unless PROTEUS
    runs offline.
    """
    mors_cfg = handler.config.star.mors
    point = phoenix_to_grid(FeH=mors_cfg.phoenix_FeH, alpha=mors_cfg.phoenix_alpha)
    FeH, alpha = point['FeH'], point['alpha']
    coolest = 4000 if FeH == -3.0 else 3500
    if alpha != 0 and not (coolest <= min(teffs) and max(teffs) <= 8000):
        log.warning(
            f'PHOENIX has no spectra with [alpha/M] = {alpha:+.1f} for the whole range of Teff '
            f'of this star, {min(teffs):.0f} to {max(teffs):.0f} K. Using [alpha/M] = 0.'
        )
        alpha = 0.0
    log.info(f'PHOENIX: Using grid [Fe/H] = {FeH:+.1f}, [alpha/M] = {alpha:+.1f}')

    name = f'FeH{phoenix_param(FeH, kind="FeH")}_alpha{phoenix_param(alpha, kind="alpha")}'
    folder = dataset_dir(STELLAR_SPECTRA_PHOENIX, data_root=GetFWLData()) / name
    if not any(folder.glob('LTE_T*.txt')):
        if handler.config.params.offline:
            UpdateStatusfile(handler.directories, 23)
            raise FileNotFoundError(
                f'PHOENIX grid not found: {folder} (offline mode). Each star with evolution '
                f'tracks needs it. Fetch it with `proteus get phoenix --feh {FeH:+0.1f} '
                f'--alpha {alpha:+0.1f}`. {RELOCATE_HINT}'
            )
        if not download_phoenix(alpha=alpha, FeH=FeH):
            UpdateStatusfile(handler.directories, 23)
            raise RuntimeError(
                f'Failed to download PHOENIX grid for [Fe/H]={FeH:+0.1f}, [alpha/M]={alpha:+0.1f}'
            )
    return PhoenixGrid(folder, FeH, alpha)
