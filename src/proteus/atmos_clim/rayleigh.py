"""Rayleigh scattering by dilute gases in the spectral bands of AGNI.

SOCRATES averages the scattering coefficient of each gas over a band with the stellar spectrum
as the weight. A band in which the spectrum holds no flux gets the coefficient 0, and light that
a hot surface emits there would cross the atmosphere unscattered. PHOENIX spectra start at
300 nm. `fill_dark_bands` gives such bands the average over the Planck function at the effective
temperature of the star, and changes neither the stellar spectrum nor the spectral file.

`add_missing_gases` sets the coefficients of 5 gases that SOCRATES leaves at 0 and corrects the
one of methane. It runs after `fill_dark_bands`, so that the methane correction also covers the
dark bands that this function fills.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from proteus.utils.constants import const_c, const_h, const_k, const_Nav, const_R
from proteus.utils.helper import eval_gas_mmw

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


# A and B [1e27 Hz2] of the fits of Cuthbertson & Cuthbertson (1910, 1914, 1920), polarised
# depolarisation ratio [1] of Bridge & Buckingham (1966) and Bogaard et al. (1978), and the
# molar volume of the fit [m3 mol-1]: ideal gas for CO, hydrogen for the others.
_V_H2 = 0.0224288
_DISPERSION = {
    'CO': (3.64067, 11124, 0.00480, const_R * 273.15 / 101325),
    'SO2': (5.728, 8929, 0.01850, _V_H2),
    'H2S': (4.834, 7808, 0.00061, _V_H2),
    'NH3': (2.9658, 8135.3, 0.00108, _V_H2),
    'S2': (4.808, 4600, 0.0, _V_H2),  # taken as isotropic, no measured ratio
}


def mass_scattering(gas: str, wl):
    """Rayleigh mass coefficient of a dilute gas.

    Parameters
    ----------
    gas : str
        CO, SO2, H2S, NH3 or S2.
    wl : array_like
        Positive vacuum wavelengths [m]. Outside the visible range the dispersion
        fits are extrapolations. Below 200 nm only the refractive index stays fixed.

    Returns
    -------
    float or numpy.ndarray
        Scattering cross section per unit mass [m2 kg-1].

    Notes
    -----
    Sneep & Ubachs (2005), Eqs. 2 and 7. The fits use the light frequency squared in
    1e27 Hz2, which is 90 / wl**2 for wl in micrometres and the 3e8 m s-1 of these papers.
    The molar volumes are for 273.15 K and 101325 Pa; Cuthbertson & Cuthbertson (1914),
    pp. 5 to 6, give the one of hydrogen.
    """
    wl = np.asarray(wl, dtype=float)
    if not np.all(np.isfinite(wl) & (wl > 0)):
        raise ValueError('Rayleigh scattering needs positive finite wavelengths in metres')
    a, b, p, volume = _DISPERSION[gas]
    n_minus_one = a / (b - 90 / np.maximum(wl * 1e6, 0.2) ** 2)
    n2_minus_one = n_minus_one * (2 + n_minus_one)
    lorentz = n2_minus_one / (3 + n2_minus_one)
    king = (3 + 6 * p) / (3 - 4 * p)
    sigma = 24 * np.pi**3 * (lorentz * volume / const_Nav) ** 2 * king / wl**4
    return sigma * const_Nav / eval_gas_mmw(gas)


def _band_weights(star_file, basic, t_star):
    """Yield wavelengths [m] and normalised trapezoid weights for each band.

    The weight is the spectrum in `star_file` in the part of the band that it covers. A band
    without stellar power uses the Planck function at t_star [K]. `basic` holds the band
    limits [m].

    SOCRATES averages the other gases over the whole band: its weight rises from 0 at the band
    edge to the first value of the spectrum, and beyond the last value it is sunlight. It gets
    the spectrum from AGNI on equal steps of log wavelength, so a narrow line can differ.
    """
    wave_nm, flux = np.loadtxt(star_file, ndmin=2, unpack=True)
    wave, first = np.unique(wave_nm, return_index=True)  # AGNI keeps the first value too
    if (
        wave.size < 2
        or not np.all(np.diff(wave_nm) >= 0)
        or not np.all(np.isfinite(wave) & (wave > 0))
        or not np.all(np.isfinite(flux))
    ):
        raise ValueError(f'Invalid stellar spectrum in {star_file}')
    flux = np.maximum(flux[first], 0)  # AGNI raises negative flux to almost 0
    # Rounded in nm, a band limit equals the same number in the star file bit for bit.
    limits = np.round(np.column_stack((basic.wavelength_short, basic.wavelength_long)) * 1e9, 9)
    for lo, hi in limits:
        if not 0 < lo < hi < np.inf:
            raise ValueError(f'Invalid wavelength limits {lo}, {hi} nm')
        left, right = max(lo, wave[0]), min(hi, wave[-1])
        # A star file can have 2 points per band, too few for a mean of wl**-4.
        wl = np.union1d(np.geomspace(left, right, 513), wave[(wave > left) & (wave < right)])
        w = np.interp(wl, wave, flux)
        if left >= right or not w.any():
            wl = np.geomspace(lo, hi, 513)
            w = planck_weights(wl / 1e9, t_star)
        # Each interval contributes half its width to each endpoint. Dividing by the largest
        # weight first keeps the products of a very faint star above 0.
        weights = w / w.max() * (np.diff(wl, prepend=wl[0]) + np.diff(wl, append=wl[-1]))
        yield wl / 1e9, weights / weights.sum()


def add_missing_gases(atmos, star_file: str, t_star: float) -> None:
    """Set the coefficients of 5 gases and rescale methane once per allocation.

    Parameters
    ----------
    atmos : AGNI.Atmos_t
        Newly allocated atmosphere with the dark bands filled.
    star_file : str
        Stellar spectrum with wavelengths [nm] and flux [erg s-1 cm-2 nm-1].
    t_star : float
        Stellar temperature at the last spectrum update [K].

    Raises
    ------
    RuntimeError
        The spectral file holds 1 gas alone, a gas has no unique index, a coefficient
        is invalid or the SOCRATES table does not retain the coefficients.
    ValueError
        The stellar spectrum, a band limit or the temperature is not valid.
    """
    names = list(atmos.gas_soc_names)
    gases = sorted(set(names).intersection(_DISPERSION))
    if not gases and 'CH4' not in names:
        log.warning(
            'scatter_missing_gases has no effect: the spectral file has none of its gases'
        )
        return
    n = len(names)
    if n == 1:
        raise RuntimeError('scatter_missing_gases needs a spectral file with more than 1 gas')
    ray = atmos.spectrum.Rayleigh
    indices = np.asarray(ray.index_rayleigh)[:n]
    if (
        len(set(names)) != n
        or ray.n_gas_rayleigh != n
        or not np.array_equal(np.sort(indices), np.arange(1, n + 1))
    ):
        raise RuntimeError('Invalid Rayleigh gas indices in SOCRATES')
    rows = {names[index - 1]: row for row, index in enumerate(indices)}
    bands = list(_band_weights(star_file, atmos.spectrum.Basic, t_star)) if gases else []
    new = {gas: np.array([w @ mass_scattering(gas, wl) for wl, w in bands]) for gas in gases}
    if 'CH4' in names:
        # Loria (1909) measured the index at 273.15 K. SOCRATES takes the number density N of
        # 293.15 K for it, and the coefficient goes as N**-2.
        methane = np.asarray(ray.rayleigh_coeff_gas)[rows['CH4']]
        new['CH4'] = methane * (273.15 / 293.15) ** 2
    for gas, values in new.items():
        if not np.all(np.isfinite(values) & (values > 0)):
            raise RuntimeError(f'Invalid Rayleigh coefficient for {gas}')
    for gas, values in new.items():
        ray.rayleigh_coeff_gas[rows[gas], :] = values
        if not np.array_equal(np.asarray(ray.rayleigh_coeff_gas)[rows[gas]], values):
            raise RuntimeError(f'SOCRATES did not take the Rayleigh coefficients of {gas}')
    log.info('SOCRATES takes new Rayleigh coefficients for %s', ', '.join(new))
