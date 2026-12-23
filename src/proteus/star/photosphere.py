"""Spectrum of a star at any age, from its spectrum today and its evolution track.

The flux at 1 au, wavelength wl and age t is ``F(wl, t) = k(t) F_now(wl) q(wl, t)``:

- ``F_now`` is the spectrum of the star today, continued to 1 mm as a black body;
- ``q`` is the change of the star since then. From 300 nm to 2.5 um it is the ratio of two
  PHOENIX spectra, ``(R / R0)**2 S(wl; Teff, log g) / S(wl; Teff0, log g0)``; above 2.5 um it
  goes on as the ratio of two black bodies, at the median level of the last 6 % in wavelength;
  below 300 nm it is the ratio of the light of the track in the X-ray and extreme-ultraviolet
  bands, and of the total light from 92 to 300 nm;
- ``k`` sets the integral to the bolometric flux of the track, ``L / (4 pi a**2)``.

[Claire et al. (2012)](https://doi.org/10.1088/0004-637X/757/1/95) scale the photosphere of the
present Sun with the ratio of two model spectra in the same way.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np

from proteus.observe.common import join_scale, planck_lambda
from proteus.star.phoenix import WL_MID, PhoenixGrid, ln_planck_ratio, log_g
from proteus.utils.constants import AU, ergcm2stoWm2
from proteus.utils.phoenix_helper import PHOENIX_TEFF

log = logging.getLogger('fwl.' + __name__)

WL_XUV = (12.5, 32.0, 92.0)  # upper ends of the MORS bands X-ray, EUV1 and EUV2 [nm]
WL_PHOT = 300.0  # the ratio of two PHOENIX spectra starts at this wavelength [nm]
WL_PHOENIX_END = 2500.0  # and ends here [nm]
WL_END = 1.0e6  # every spectrum reaches 1 mm [nm]
JOIN_WINDOW = 1.06  # a black body has the median level of this last factor in wavelength
DLN_FAR = 0.015  # step in ln(wavelength) of the black body
LEVEL_MAX = 0.1  # difference in total light between spectrum and track that is an error
FLUX_MIN = 1.0e-20  # floor of the flux today, as MORS sets it [erg s-1 cm-2 nm-1]
DTEFF_MAX = 50.0  # change of Teff that needs a new spectrum [K]
DLOGG_MAX = 0.1  # change of log10(g) that needs a new spectrum [dex]


class StarState(NamedTuple):
    """The star at one age, from its evolution track."""

    teff: float  # effective temperature [K]
    radius: float  # radius [R_sun]
    logg: float  # surface gravity, log10(g [cm s-2])
    flux: np.ndarray  # flux at 1 au in the bands X-ray, EUV1, EUV2 and all light [erg s-1 cm-2]


class StarLight:
    """Spectrum of a star at 1 au at any age of its evolution track.

    Parameters
    ----------
    track : mors.Star or mors.BaraffeTrack
        Evolution track of the star.
    tracks : str
        Kind of the track, 'spada' or 'baraffe'. A 'baraffe' track has no X-ray or
        extreme-ultraviolet light, so all light below 300 nm follows its total light.
    mass : float
        Stellar mass of the track [M_sun].
    age_now : float
        Age at which the star has the spectrum `wl`, `fl` [yr].
    grid : PhoenixGrid
        PHOENIX spectra of the composition of the star.
    wl, fl : np.ndarray
        Spectrum today at 1 au: wavelength [nm] and flux [erg s-1 cm-2 nm-1].
    calibrated : bool
        Whether that spectrum is a PHOENIX spectrum of solar composition with the Teff, radius
        and log g of the track, so its total light must agree with the track.
    """

    def __init__(
        self,
        track,
        tracks: str,
        mass: float,
        age_now: float,
        grid: PhoenixGrid,
        wl: np.ndarray,
        fl: np.ndarray,
        calibrated: bool = False,
    ):
        self.track, self.tracks, self.mass, self.grid = track, tracks, mass, grid
        self.calibrated = calibrated
        self.now = self.state(age_now)

        wl, first = np.unique(wl, return_index=True)  # increasing, each wavelength once
        fl = np.fmax(fl[first], FLUX_MIN)
        lit = np.flatnonzero(fl > FLUX_MIN)
        if not (lit.size and wl[0] > 0 and np.isfinite(wl).all() and np.isfinite(fl).all()):
            raise ValueError(
                'The stellar spectrum of today has a wavelength or flux out of range'
            )
        wl, fl = wl[: lit[-1] + 1], fl[: lit[-1] + 1]  # it ends at the last point with light
        self.wl_black_body = wl[-1]  # above this wavelength the light is a black body [nm]
        if wl[-1] < WL_END:
            level = join_scale(wl, fl, lambda w: planck_lambda(w, self.now.teff), JOIN_WINDOW)
            n_far = int(np.ceil(np.log(WL_END / wl[-1]) / DLN_FAR))
            far = np.geomspace(wl[-1], WL_END, n_far + 1)[1:]
            wl = np.append(wl, far)
            fl = np.append(fl, level * planck_lambda(far, self.now.teff))
        self.wl, self.fl_now = wl, fl

    def state(self, age: float) -> StarState:
        """The star at `age` [yr]."""
        track = self.track
        if self.tracks == 'spada':
            names = ('Teff', 'Rstar', 'Lx', 'Leuv1', 'Leuv2', 'Lbol')
            teff, radius, *lum = (float(track.Value(age / 1e6, name)) for name in names)
            flux = np.array(lum) / (4 * np.pi * (AU * 100) ** 2)
        else:
            teff = float(track.BaraffeStellarTeff(age))
            radius = float(track.BaraffeStellarRadius(age))
            flux = np.full(4, track.BaraffeSolarConstant(age, 1.0) / ergcm2stoWm2)
        return StarState(teff, radius, log_g(self.mass, radius), flux)

    def outdated(self, age_last: float, age: float) -> bool:
        """Whether the star changed so much from `age_last` to `age` [yr] that it needs a new spectrum."""
        last, new = self.state(age_last), self.state(age)
        return abs(new.teff - last.teff) > DTEFF_MAX or abs(new.logg - last.logg) > DLOGG_MAX

    def change(self, star: StarState) -> np.ndarray:
        """Flux of `star` over the flux today at the wavelengths `wl`, before the scaling to L."""
        now, wl = self.now, self.wl
        ln_bins = self.grid.ln_bins(star.teff, star.logg) - self.grid.ln_bins(
            now.teff, now.logg
        )
        ratio = (star.radius / now.radius) ** 2 * np.exp(
            np.interp(np.log(wl), np.log(WL_MID), ln_bins)
        )
        far, join = wl > WL_PHOENIX_END, WL_MID > WL_PHOENIX_END / JOIN_WINDOW
        level = np.median(ln_bins[join] - ln_planck_ratio(WL_MID[join], star.teff, now.teff))
        ratio[far] = (star.radius / now.radius) ** 2 * np.exp(
            ln_planck_ratio(wl[far], star.teff, now.teff) + level
        )
        below = wl < WL_PHOT
        band = np.searchsorted(WL_XUV, wl[below], side='right')
        ratio[below] = (star.flux / now.flux)[band]
        return ratio

    def spectrum(self, age: float) -> tuple[np.ndarray, np.ndarray]:
        """Wavelength [nm] and flux at 1 au [erg s-1 cm-2 nm-1] at `age` [yr]."""
        star = self.state(age)
        fl = self.fl_now * self.change(star)
        k = star.flux[-1] / np.trapezoid(fl, self.wl)
        self._check_level(k, min(star.teff, self.now.teff))
        fl *= k
        total = np.trapezoid(fl, self.wl)
        if not (fl.min() >= 0 and np.isclose(total, star.flux[-1], rtol=1e-6, atol=0)):
            raise ValueError(
                f'The stellar spectrum at {age:.4g} yr has a flux below 0 or a total of '
                f'{total:.6g} erg s-1 cm-2, and the track has {star.flux[-1]:.6g}'
            )
        return self.wl, fl

    def _check_level(self, k: float, teff: float) -> None:
        """Compare the total light before the scaling, 1 / `k`, with that of the track.

        For a PHOENIX star with the Teff, radius and log g of its track and solar composition
        (`calibrated`) both agree within 7 % above 2300 K, the coolest file. For another
        spectrum `k` holds its own calibration.
        """
        if abs(1 / k - 1) <= LEVEL_MAX:
            return
        text = f'The total of the stellar spectrum is {1 / k:.3g} times that of the track'
        if self.calibrated and teff >= PHOENIX_TEFF[0]:
            raise ValueError(text)
        log.warning(f'{text}. The spectrum is scaled to the track.')
