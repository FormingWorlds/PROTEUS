# JWST noise for the synthetic spectra, with PandExo
from __future__ import annotations

import logging
import os
import zlib
from typing import TYPE_CHECKING

import numpy as np

from proteus.observe.common import (
    get_eclipse_fpath,
    get_transit_fpath,
    read_eclipse,
    read_transit,
    stellar_spectrum,
)

if TYPE_CHECKING:
    from proteus.config import Config

log = logging.getLogger('fwl.' + __name__)

PANDEIA_ENV = ('pandeia_refdata', 'PSF_DIR', 'PYSYN_CDBS')
SYNTHESIS_DEPTH_COLUMN = 'None/ppm'
OUTPUT_HEADER = ('Wavelength/um', 'Depth/ppm', 'Error/ppm', 'Noisy/ppm')
# Red edge of each mode [um], just past the longest wavelength PandExo 2026.7 returns;
# the stellar spectrum must reach it.
RED_EDGE_UM = {
    'MIRI LRS': 14.0,
    'NIRISS SOSS': 2.9,
    'NIRSpec G140M': 1.9,
    'NIRSpec G140H': 1.9,
    'NIRSpec G235M': 3.2,
    'NIRSpec G235H': 3.2,
    'NIRSpec G395M': 5.3,
    'NIRSpec G395H': 5.3,
    'NIRSpec Prism': 5.4,
    'NIRCam F322W2': 4.3,
    'NIRCam F444W': 5.1,
}


def instrument_slug(instrument: str) -> str:
    """File name part of a PandExo mode name, e.g. 'NIRSpec G395H' -> 'nirspec_g395h'."""
    return instrument.lower().replace(' ', '_')


def check_environment() -> None:
    """Raise an error naming each Pandeia data variable that is unset or not a folder."""
    bad = [v for v in PANDEIA_ENV if not os.path.isdir(os.environ.get(v, ''))]
    if bad:
        raise EnvironmentError(
            f'PandExo needs the Pandeia data: set {", ".join(bad)} to existing folders '
            '(see the How-to page on synthetic observations)'
        )


def load_engine():
    """Check the Pandeia data and return the ``pandexo.engine.justdoit`` module."""
    check_environment()
    try:
        import pandexo.engine.justdoit as jdi
    except ImportError as exc:
        raise ImportError(
            "observe.noise = 'pandexo' needs the pandexo.engine package "
            '(pip install "fwl-proteus[pandexo]")'
        ) from exc
    return jdi


def transit_duration(hf_row: dict) -> float:
    """Duration of a central transit on a circular orbit, from first to last contact [s].

    T = P / pi * arcsin((R_star + R_p) / a), with the orbital period P [s], the
    semi-major axis a [m], the stellar radius R_star [m] and the transit radius
    R_p [m] (`R_obs`, or `R_int` while it is unset). An eclipse lasts as long.
    """
    r_p = hf_row['R_obs'] if hf_row['R_obs'] > 0 else hf_row['R_int']
    x = (hf_row['R_star'] + r_p) / hf_row['semimajorax']
    if not 0 < x < 1:
        raise ValueError(f'(R_star + R_p) / a = {x} gives no transit')
    return hf_row['orbital_period'] / np.pi * np.arcsin(x)


def stellar_spectrum_flam(outdir: str, config: Config, t_star: float) -> dict:
    """Stellar spectrum of the run in PandExo units: wavelength [um], flux [FLAM].

    Reads the run's spectrum, continued past its end up to the red edge of the
    reddest mode in `observe.pandexo.instruments`, as in
    `proteus.observe.common.stellar_spectrum` (wavelength [nm], flux
    [erg s-1 cm-2 nm-1]). FLAM is erg s-1 cm-2 A-1. PandExo scales the flux to
    `star_mag`, so the distance at which the file gives it does not matter.
    """
    wl_max_um = max(RED_EDGE_UM[i] for i in config.observe.pandexo.instruments)
    wl_nm, flux = stellar_spectrum(
        outdir, config.observe.stellar_spectrum, t_star, wl_max_um * 1.0e3, 'PandExo'
    )
    return {'w': wl_nm * 1.0e-3, 'f': flux * 0.1}


def noise_rng(seed: int | None, source: str, kind: str, instrument: str):
    """Random generator of the noisy draw of one spectrum, independent of every other one.

    Seeded from `seed` and the key ``source/kind/instrument``, so the same seed repeats
    each draw while two sources, kinds or modes never share one. A `seed` of None
    draws from fresh entropy.
    """
    if seed is None:
        return np.random.default_rng()
    key = zlib.crc32(f'{source}/{kind}/{instrument}'.encode())
    return np.random.default_rng(np.random.SeedSequence([seed, key]))


def build_input(jdi, config: Config, star: dict, planet: dict, kind: str, t_dur: float):
    """PandExo input dictionary for one spectrum.

    `planet` holds wavelength [um] and depth as a fraction; `kind` is 'transit'
    (depth (R_p/R_star)^2) or 'eclipse' (depth F_p/F_star); `t_dur` is in s.
    """
    p = config.observe.pandexo
    exo = jdi.load_exo_dict()
    exo['star'].update(
        type='user',
        starpath=star,
        w_unit='um',
        f_unit='FLAM',
        mag=float(p.star_mag),
        ref_wave=float(p.ref_wave),
    )
    exo['planet'].update(
        type='user',
        exopath=planet,
        w_unit='um',
        f_unit='rp^2/r*^2' if kind == 'transit' else 'fp/f*',
        transit_duration=float(t_dur),
        td_unit='s',
    )
    # PandExo's 'frac' baseline is in-occultation over out-of-occultation time, the
    # inverse of observe.pandexo.baseline; it applies a floor only as a float or int.
    exo['observation'].update(
        sat_level=float(p.sat_level),
        sat_unit='%',
        noccultations=int(p.n_occultations),
        R=None,
        baseline=1.0 / float(p.baseline),
        baseline_unit='frac',
        noise_floor=float(p.noise_floor),
    )
    return exo


def simulate(jdi, exo: dict, instrument: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run PandExo for one mode: wavelength [um], binned depth and its 1-sigma error [fraction].

    Logs each PandExo warning that is not 'All good', such as saturation, which
    leaves NaN errors at the saturated wavelengths.
    """
    result = jdi.run_pandexo(exo, [instrument], save_file=False, verbose=False)
    for key, text in result.get('warning', {}).items():
        if not str(text).startswith('All good'):
            log.warning(f'PandExo {instrument}, {key} {text}')
    spec = result['FinalSpectrum']
    return (
        np.asarray(spec['wave'], dtype=float),
        np.asarray(spec['spectrum'], dtype=float),
        np.asarray(spec['error_w_floor'], dtype=float),
    )


def _read_synthesis(outdir: str, source: str, kind: str):
    reader = read_transit if kind == 'transit' else read_eclipse
    data = reader(outdir, source, 'synthesis')
    return (
        data['Wavelength/um'].to_numpy(dtype=float),
        data[SYNTHESIS_DEPTH_COLUMN].to_numpy(dtype=float) * 1.0e-6,
    )


def _write(fpath: str, wave, depth, error, noisy) -> None:
    table = np.column_stack([wave, depth * 1e6, error * 1e6, noisy * 1e6])
    header = '\t'.join(name.ljust(14, ' ') for name in OUTPUT_HEADER)
    np.savetxt(fpath, table, delimiter='\t', fmt='%.8e', header=header, comments='')


def observe_with_pandexo(
    hf_row: dict, config: Config, dirs: dict[str, str], sources: list[str], kinds: list[str]
) -> list[str]:
    """Add JWST noise to each synthetic spectrum and write one file per mode.

    For each source in `sources`, each kind in `kinds` ('transit', 'eclipse') and
    each mode of `observe.pandexo.instruments`, writes
    ``observe/<kind>_<source>_<mode>.csv`` with wavelength [um], the binned depth,
    its 1-sigma error and one noisy draw of it [ppm]. Returns the paths written.
    """
    jdi = load_engine()
    outdir = dirs['output']
    star = stellar_spectrum_flam(outdir, config, hf_row['T_star'])
    t_dur = transit_duration(hf_row)
    p = config.observe.pandexo
    log.info(
        f'Simulating JWST noise with PandExo: star_mag {p.star_mag:g} at {p.ref_wave:g} um, '
        f'{p.n_occultations} occultation(s) of {t_dur / 3600:.2f} h, baseline {p.baseline:g}'
    )

    written = []
    for source in sources:
        for kind in kinds:
            wave, depth = _read_synthesis(outdir, source, kind)
            for instrument in p.instruments:
                # PandExo changes the input dictionary, so each mode gets a new one.
                planet = {'w': wave.copy(), 'f': depth.copy()}
                exo = build_input(jdi, config, star, planet, kind, t_dur)
                w, d, e = simulate(jdi, exo, instrument)
                rng = noise_rng(p.seed, source, kind, instrument)
                noisy = d + e * rng.standard_normal(len(d))
                get_fpath = get_transit_fpath if kind == 'transit' else get_eclipse_fpath
                fpath = get_fpath(outdir, source, instrument_slug(instrument))
                _write(fpath, w, d, e, noisy)
                written.append(fpath)
    return written
