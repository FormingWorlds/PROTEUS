"""Rayleigh scattering in the spectral bands below the first wavelength of the stellar spectrum.

SOCRATES averages the scattering coefficient of each gas over a band with the stellar spectrum
as the weight. A band in which the spectrum holds no flux gets the coefficient 0, and light that
a hot surface emits there would cross the atmosphere unscattered. PHOENIX spectra start at
300 nm. `fill_dark_bands` gives such bands the average over the Planck function at the effective
temperature of the star, and changes neither the stellar spectrum nor the spectral file.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from proteus.utils.constants import const_c, const_h, const_k

log = logging.getLogger('fwl.' + __name__)

N_WEIGHTS = 4096  # wavelengths of the weights, over all dark bands together
MIN_WEIGHT = 1e-30  # keeps the average defined where the Planck function underflows


def planck_weights(wl, t_star: float):
    """Planck function of wavelength, relative to its largest value on the grid.

    Parameters
    ----------
    wl : array_like
        Wavelengths [m]
    t_star : float
        Temperature [K], above 0

    Returns
    -------
    numpy.ndarray
        Weights [1], from `MIN_WEIGHT` to 1

    Raises
    ------
    ValueError
        The temperature is not above 0 or not finite.
    """
    if not 0 < t_star < np.inf:
        raise ValueError(f'The star needs a finite temperature above 0 K, not {t_star}')
    wl = np.asarray(wl, dtype=float)
    x = const_h * const_c / (wl * const_k * t_star)
    log_b = -5 * np.log(wl) - x - np.log(-np.expm1(-x))
    return np.maximum(np.exp(log_b - log_b.max()), MIN_WEIGHT)


def rayleigh_coefficients(spectral_file: str, wl_min: float, wl_max: float, t_star: float):
    """Band averages of the SOCRATES Rayleigh coefficients with Planck weights.

    Runs `prep_spec` of SOCRATES on the gas list and the band limits of the spectral file.

    Parameters
    ----------
    spectral_file : str
        Spectral file with the gases (block 0) and the band limits (block 1)
    wl_min, wl_max : float
        Range that the weights cover [m]. The coefficients of bands that reach outside it are
        not valid: `prep_spec` takes no light below the range and the light of the Sun above it.
    t_star : float
        Temperature of the Planck function [K]

    Returns
    -------
    coeff : numpy.ndarray
        Mass scattering coefficients [m2 kg-1], shape (bands, gases); 0 for a gas without
        scattering data in SOCRATES
    gases : numpy.ndarray
        Position of each gas in the gas list of the file, from 1

    Raises
    ------
    RuntimeError
        `prep_spec` wrote no coefficients.
    ValueError
        The temperature is not above 0 or not finite.
    """
    # Gases, bands, and gases and continua per band. Without blocks 4 and 18 prep_spec counts
    # with memory it never set; without the opacities it needs no `_k` file.
    blocks = re.findall(
        r'\*BLOCK: TYPE = +(?:0|1|4|18):.*?\*END *\n', Path(spectral_file).read_text(), re.S
    )
    wl = np.geomspace(wl_min, wl_max, N_WEIGHTS)
    rows = ''.join(f'{w:.9e} {f:.9e}\n' for w, f in zip(wl, planck_weights(wl, t_star)))
    # Menu: file, append to it, block 3, weights, custom gas mixture, all gases, write and exit
    answers = ['band.sf', 'a', '3', 'star.dat', 'c', 'a', '-1']
    if re.search(r'gaseous absorbers = +1\n', blocks[0]):
        answers.insert(-1, 'n')  # keep the table per gas also for a file with 1 gas
    # SOCRATES reads file names of at most 132 bytes, so the names are relative.
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'band.sf'
        out.write_text(''.join(blocks))
        Path(tmp, 'star.dat').write_text(f'Planck\nW m-3\nm\n*BEGIN_DATA\n{rows}*END\n')
        subprocess.run(
            [os.path.abspath(os.path.join(os.environ['RAD_DIR'], 'bin', 'prep_spec'))],
            input='\n'.join(answers) + '\n',
            text=True,
            cwd=tmp,
            stdout=subprocess.DEVNULL,
            timeout=60,
            check=True,
        )
        block = out.read_text().partition('*BLOCK: TYPE =    3')[2].partition('*END')[0]
    if not block:
        raise RuntimeError(f'prep_spec wrote no Rayleigh coefficients for {spectral_file}')
    head, *bands = re.split(r'Band = *\d+ .*\n', block)
    gases = np.array(head.partition('Indexing numbers of gases')[2].split(), dtype=int)
    return np.array([band.split() for band in bands], dtype=float), gases


def spectrum_temperature(hf_row: dict) -> float:
    """Temperature of the star at the time of its last spectrum [K].

    `T_star` changes in almost every row, the spectrum seldom. An atmosphere that is built
    again, also by a resumed run, needs the temperature that belongs to its spectrum.

    Parameters
    ----------
    hf_row : dict
        Helpfile row with `T_star` [K]. Without a `star_spec_temp` above 0 the row takes `T_star`
        and keeps it. A resumed run sets the value before, so this applies to an atmosphere that
        is built from the row of an older run alone.

    Returns
    -------
    float
        `star_spec_temp` of the row [K]
    """
    if not hf_row.get('star_spec_temp', 0.0) > 0:
        log.info('The row has no star_spec_temp and takes T_star = %.3f K', hf_row['T_star'])
        hf_row['star_spec_temp'] = hf_row['T_star']
    return hf_row['star_spec_temp']


def fill_dark_bands(spectrum, spectral_file: str, t_star: float) -> None:
    """Set the Rayleigh coefficients of the bands in which the stellar spectrum holds no flux.

    The coefficients change in the memory of SOCRATES. All other bands and the band fluxes of
    the star stay as they are.

    Parameters
    ----------
    spectrum : SOCRATES.StrSpecData
        Spectral data of an allocated AGNI atmosphere
    spectral_file : str
        Spectral file from which AGNI built the spectral data
    t_star : float
        Effective temperature of the star at the time of its spectrum [K]

    Raises
    ------
    RuntimeError
        The gases of the spectral file and of the spectral data differ, a new coefficient
        is negative or not finite, or the memory of SOCRATES did not change.
    ValueError
        A band needs the weights and the temperature is not above 0 or not finite.
    """
    dark = np.flatnonzero(np.asarray(spectrum.Solar.solar_flux_band) == 0)
    if not dark.size:
        return
    # The weights must reach past the band limits, where prep_spec interpolates them.
    wl_min = 0.99 * np.asarray(spectrum.Basic.wavelength_short)[dark].min()
    wl_max = 1.01 * np.asarray(spectrum.Basic.wavelength_long)[dark].max()
    coeff, gases = rayleigh_coefficients(spectral_file, wl_min, wl_max, t_star)
    new = coeff[dark]
    if not np.all(np.isfinite(new) & (new >= 0)):
        raise RuntimeError(f'prep_spec wrote invalid Rayleigh coefficients for {spectral_file}')

    rayleigh = spectrum.Rayleigh
    if gases.size == 1:  # AGNI stores the coefficients of a file with 1 gas without a gas index
        name, where, new = 'rayleigh_coeff', (), new[:, 0]
    elif np.array_equal(gases, np.asarray(rayleigh.index_rayleigh)[: gases.size]):
        name, where = 'rayleigh_coeff_gas', (slice(gases.size),)
    else:
        raise RuntimeError(f'The gases of {spectral_file} are not those that AGNI uses')
    # numpy only gets a copy of these arrays, so the Julia array itself takes the values.
    table = getattr(rayleigh, name)
    for band, value in zip(dark.tolist(), new):
        table[(*where, band)] = value
    if not np.array_equal(np.asarray(getattr(rayleigh, name))[(*where, dark)].T, new):
        raise RuntimeError('SOCRATES did not take the new Rayleigh coefficients')
    log.info(
        'Rayleigh scattering uses Planck weights at %.0f K in bands %s',
        t_star,
        ', '.join(map(str, dark + 1)),
    )
