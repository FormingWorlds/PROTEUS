"""Tidal response of the planet at the present forcing frequency.

An orbit step keeps the Love numbers of the last Obliqua call. Close to a
spin-orbit resonance the forcing frequency of a tidal mode goes through zero
within a step, and the loss changes with it. This module finds such a step and
samples the loss as a function of frequency, so that the step can follow it.
See "Response at the present rotation" in docs/Explanations/orbit.md.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.interpolate import PchipInterpolator

from proteus.utils.constants import const_G
from proteus.utils.helper import UpdateStatusfile
from proteus.utils.julia_env import exit_if_stopped

if TYPE_CHECKING:
    from proteus.config import Config
    from proteus.interior_energetics.common import Interior_t

log = logging.getLogger('fwl.' + __name__)

# A forcing frequency below this fraction of the mean motion is zero to round-off
STATIC_FRACTION = 1e-12
# Largest relative change of a forcing frequency for which the kept Love numbers hold
MAX_FREQUENCY_SHIFT = 0.02
SAMPLES_PER_DECADE = 4


def sign_width(mean_motion):
    """Width [rad/s] over which the loss of a kept Love number changes sign.

    Parameters
    ----------
    mean_motion : float or ndarray
        Orbital frequency [rad/s].
    """
    return np.maximum(1e-12, 1e-4 * mean_motion)


def response_outdated(spin, mean_motion, modes) -> bool:
    """Whether the Love numbers of the last tidal call do not hold along a path.

    They do not hold when a mode that was static at the call leaves zero frequency, when
    a mode comes so close to zero that the kept loss is smoothed, or when a forcing
    frequency m * spin - k * mean_motion changes by more than MAX_FREQUENCY_SHIFT.

    Parameters
    ----------
    spin, mean_motion : ndarray
        Rotation and orbital frequency [rad/s] at each accepted point; the first point
        is the state of the call.
    modes : ndarray
        Degree, order m and harmonic k of each mode, one row per mode.
    """
    spin, mean_motion = np.atleast_1d(spin), np.atleast_1d(mean_motion)
    modes = modes[np.isin(modes[:, 1], (0, 2))]
    sigma = np.outer(spin, modes[:, 1]) - np.outer(mean_motion, modes[:, 2])
    magnitude = np.abs(sigma)
    static = magnitude <= STATIC_FRACTION * mean_motion[:, None]
    # tanh(5) = 0.9999: beyond 5 widths the kept loss is not smoothed
    smoothed = ~static & (magnitude < 5 * sign_width(mean_motion)[:, None])
    left_zero = static[0] & ~static
    shifted = ~static[0] & (np.abs(sigma - sigma[0]) > MAX_FREQUENCY_SHIFT * magnitude[0])
    return bool(np.any(smoothed | left_zero | shifted))


class ResponseTable:
    """Loss -Im k2 of a body as an odd function of the forcing frequency.

    Between the samples the logarithm of the loss is a monotone cubic in the logarithm of
    the frequency. Below the lowest sample the loss is proportional to the frequency (the
    viscous limit). Above the highest sample it keeps its last logarithmic slope, limited to
    the range from -1 to 0, so that it does not pass the largest sample.

    Parameters
    ----------
    sigma : array_like
        Forcing frequencies [rad/s], positive and increasing.
    loss : array_like
        Loss -Im k2 at these frequencies [1], positive.

    Raises
    ------
    ValueError
        If there are fewer than 2 samples, or if a sample breaks a condition above.
    """

    def __init__(self, sigma, loss):
        self.sigma, self.loss = np.array(sigma, dtype=float), np.array(loss, dtype=float)
        if self.sigma.ndim != 1 or self.sigma.shape != self.loss.shape or self.sigma.size < 2:
            raise ValueError('A tidal response needs 2 or more pairs of frequency and loss')
        for name, values in (('frequency', self.sigma), ('loss', self.loss)):
            if not np.all(np.isfinite(values) & (values > 0)):
                raise ValueError(f'The {name} of a tidal response must be finite and positive')
        if not np.all(np.diff(self.sigma) > 0):
            raise ValueError('The frequencies of a tidal response must increase')
        self._x = np.log(self.sigma)
        self._log_loss = PchipInterpolator(self._x, np.log(self.loss))
        self._top_slope = np.clip(self._log_loss.derivative()(self._x[-1]), -1, 0)

    def __call__(self, sigma):
        """Loss [1] at the forcing frequencies sigma [rad/s], with the sign of sigma."""
        with np.errstate(divide='ignore'):
            x = np.log(np.abs(sigma))
        log_loss = self._log_loss(np.clip(x, self._x[0], self._x[-1]))
        log_loss = log_loss + np.minimum(x - self._x[0], 0)
        log_loss = log_loss + self._top_slope * np.maximum(x - self._x[-1], 0)
        return np.sign(sigma) * np.exp(log_loss)


def lowest_frequencies(
    visc, shear, visc_solid: float, mass: float, radius: float, mean_motion: float
) -> tuple[float, float]:
    """Lowest frequency to sample, and the one below which a layer solver can fail.

    A homogeneous Maxwell body loses most at shear / (visc (1 + A)), with
    A = 38 pi R^4 shear / (3 G M^2) from Makarov (2015), Eqs. 11 and 12. The samples start a
    factor 100 below the lowest such frequency of the solid layers and at 1e-4 of the mean
    motion or less, where the loss is proportional to the frequency.

    Parameters
    ----------
    visc, shear : ndarray
        Viscosity [Pa s] and shear modulus [Pa] of each layer.
    visc_solid : float
        Viscosity above which a layer is solid [Pa s].
    mass, radius : float
        Mass [kg] and radius [m] of the interior.
    mean_motion : float
        Orbital frequency [rad/s].

    Returns
    -------
    lowest : float
        Lowest frequency to sample [rad/s].
    unsafe : float
        Frequency [rad/s] at which the softest solid layer has a complex rigidity
        visc * sigma of 1e8 Pa; 0 without a solid layer.
    """
    solid = (visc > visc_solid) & (shear > 0)
    if not solid.any():
        return 1e-4 * mean_motion, 0.0
    visc, shear = visc[solid], shear[solid]
    ratio = 38 * np.pi * radius**4 * shear / (3 * const_G * mass**2)
    relaxation = np.min(shear / (visc * (1 + ratio)))
    return float(min(0.01 * relaxation, 1e-4 * mean_motion)), float(1e8 / visc.min())


def first_trusted_sample(sigma, loss, unsafe: float) -> int:
    """Index of the lowest sample that is above the numerical noise of a layer solver.

    A layer solver returns noise below some frequency, where the complex rigidity of a layer
    is far below its bulk modulus. As the frequency rises, a relaxing body never loses less
    power, sigma * loss, and its ratio loss / sigma never rises. The noise ends where a whole
    decade of samples follows these 2 rules within 1 %. A resonance above this decade breaks
    them too, but it is real, and it stays with the samples below it.

    Parameters
    ----------
    sigma : ndarray
        Forcing frequencies [rad/s], increasing, SAMPLES_PER_DECADE per decade.
    loss : ndarray
        Loss -Im k2 at these frequencies [1].
    unsafe : float
        Frequency [rad/s] from which a sample only needs a positive loss.

    Returns
    -------
    int
        The number of samples when none is above the noise.
    """
    good = np.isfinite(loss) & (loss > 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        power, ratio = np.diff(np.log(sigma * loss)), np.diff(np.log(loss / sigma))
    relaxes = np.append((power > -0.01) & (ratio < 0.01), np.zeros(SAMPLES_PER_DECADE, bool))
    decade = sliding_window_view(relaxes, SAMPLES_PER_DECADE).all(axis=1)
    lowest = len(sigma) - np.argmin(good[::-1]) if not good.all() else 0
    trusted = np.flatnonzero((decade | (sigma >= unsafe))[lowest:])
    return int(lowest + trusted[0]) if len(trusted) else len(sigma)


def planet_response(
    hf_row: dict, dirs: dict, interior_o: Interior_t, config: Config, modes
) -> ResponseTable | None:
    """Sample the loss of the planet at all frequencies its spin can reach in a step.

    Parameters
    ----------
    hf_row : dict
        Runtime variables with the spin and orbit of the last tidal call.
    dirs : dict
        Dictionary of directories.
    interior_o : Interior_t
        Interior profiles.
    config : Config
        PROTEUS configuration.
    modes : ndarray
        Degree, order and harmonic of each mode of the last tidal call.

    Returns
    -------
    ResponseTable or None
        None when Obliqua gives fewer than 2 usable samples.

    Notes
    -----
    A layer solver that fails over the whole range gets a second call from the frequency
    above which its samples are safe. When that fails too, the result is None.
    """
    from proteus.orbit.obliqua import run_love_spectrum

    spin, mean_motion = (2 * np.pi / hf_row[key] for key in ('axial_period', 'orbital_period'))
    fastest = np.max(np.abs(modes[:, 1] * spin - modes[:, 2] * mean_motion))
    highest = 2 * max(fastest, mean_motion)
    lowest, unsafe = lowest_frequencies(
        np.atleast_1d(interior_o.visc),
        np.atleast_1d(interior_o.shear),
        config.orbit.obliqua.visc_sus,
        hf_row['M_int'],
        hf_row['R_int'],
        mean_motion,
    )
    if not config.orbit.obliqua.module_solid.startswith('solid1d'):
        unsafe = 0.0  # only the layer solver has this noise
    sigma = loss = np.empty(0)
    # The matrices of the layer solver overflow far below the unsafe frequency
    for start in [lowest, unsafe] if lowest < unsafe < highest else [lowest]:
        samples = int(np.ceil(SAMPLES_PER_DECADE * np.log10(highest / start))) + 1
        try:
            sigma, love = run_love_spectrum(
                hf_row, dirs, interior_o, config, start, highest, samples
            )
        except RuntimeError:
            if not unsafe:
                raise
            exit_if_stopped()
            UpdateStatusfile(dirs, 1)
            log.warning(
                'Obliqua cannot sample the tidal loss from %.1e to %.1e rad/s', start, highest
            )
            continue
        first = first_trusted_sample(sigma, -love.imag, unsafe)
        sigma, loss = sigma[first:], -love.imag[first:]
        break
    if len(sigma) < 2:
        log.warning(
            '%d samples of the tidal loss from %.1e to %.1e rad/s are above the noise. The orbit '
            'step keeps the Love numbers of the last tidal call, which can miss a resonance',
            len(sigma),
            lowest,
            highest,
        )
        return None
    log.debug('Tidal response sampled from %.3e to %.3e rad/s', sigma[0], sigma[-1])
    return ResponseTable(sigma, loss)
