from __future__ import annotations

from typing import Literal, Union

from attrs import define, field
from attrs.validators import ge, gt, in_, le, lt

from ._converters import int_if_whole, none_if_none


@define
class PetitRADTRANS:
    """Parameters for the petitRADTRANS module.

    Attributes
    ----------
    line_opacity_mode: str
        Opacity treatment: 'c-k' (correlated-k) or 'lbl' (line-by-line).
    include_rayleigh: bool
        Include Rayleigh scattering contributions.
    include_cia: bool
        Include collision-induced absorption contributions.
    silent: bool
        Suppress petitRADTRANS stdout/stderr during Radtrans initialization.

    Note
    ----
    Input data is discovered at runtime from dirs['fwl']/prt/input_data,
    where dirs['fwl'] is populated from the FWL_DATA environment variable
    during PROTEUS startup.
    """

    line_opacity_mode: str = field(default='c-k', validator=in_(('c-k', 'lbl')))
    include_rayleigh: bool = field(default=True)
    include_cia: bool = field(default=True)
    silent: bool = field(default=True)


def valid_star_mag(instance, attribute, value):
    """Require none or a number between -2 and 25 (not a bool or a string)."""
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'observe.pandexo.star_mag must be a number or none, got {value!r}')
    if not -2 < value < 25:
        raise ValueError(f'observe.pandexo.star_mag must be > -2 and < 25, got {value}')


# Wavelength windows of the J, H and K bands that PandExo has zero points for [um].
PANDEXO_BANDS = {'J': (1.2, 1.3), 'H': (1.6, 1.7), 'K': (2.1, 2.3)}


def valid_ref_wave(instance, attribute, value):
    """Require a wavelength inside the J, H or K window of PandExo [um]."""
    if not any(lo <= value <= hi for lo, hi in PANDEXO_BANDS.values()):
        raise ValueError(
            'observe.pandexo.ref_wave must lie in the J (1.2 to 1.3 um), H (1.6 to 1.7 um) '
            f'or K (2.1 to 2.3 um) band, the only ones PandExo has zero points for, got {value}'
        )


def valid_n_occultations(instance, attribute, value):
    """Require a whole number of occultations of at least 1 (not 2.5, inf, nan or a bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(
            f'observe.pandexo.n_occultations must be a whole number >= 1, got {value!r}'
        )


PANDEXO_INSTRUMENTS = (
    'MIRI LRS',
    'NIRISS SOSS',
    'NIRSpec G140M',
    'NIRSpec G140H',
    'NIRSpec G235M',
    'NIRSpec G235H',
    'NIRSpec G395M',
    'NIRSpec G395H',
    'NIRSpec Prism',
    'NIRCam F322W2',
    'NIRCam F444W',
)


def valid_instruments(instance, attribute, value):
    """Require a non-empty list of distinct JWST mode names that PandExo knows."""
    if not isinstance(value, list) or len(value) == 0:
        raise ValueError(f'observe.pandexo.instruments must be a non-empty list, got {value!r}')
    unknown = [v for v in value if v not in PANDEXO_INSTRUMENTS]
    if unknown:
        raise ValueError(
            f'observe.pandexo.instruments: unknown {unknown}; choose from {PANDEXO_INSTRUMENTS}'
        )
    if len(set(value)) != len(value):
        raise ValueError(f'observe.pandexo.instruments lists a mode twice: {value}')


@define
class Pandexo:
    """Parameters for the JWST noise model of PandExo.

    PandExo takes the synthetic spectrum and the stellar spectrum of the run and
    returns the spectrum binned to each instrument mode with its 1-sigma error.

    Attributes
    ----------
    instruments: list[str]
        JWST modes to simulate, by their PandExo names, e.g. 'MIRI LRS', 'NIRSpec Prism'.
    star_mag: float | None
        Apparent magnitude of the star in the band of `ref_wave`, which sets the photon count; > -2 and < 25. Required with observe.noise = 'pandexo'.
    ref_wave: float
        Wavelength of the band of `star_mag` [um]: 1.25 for J, 1.60 for H, 2.22 for K. Must lie in the J (1.2 to 1.3), H (1.6 to 1.7) or K (2.1 to 2.3) window, the bands PandExo has zero points for.
    n_occultations: int
        Number of transits (or eclipses) observed and combined; a whole number >= 1 (3.0 is read as 3).
    baseline: float
        Time observed out of transit or eclipse, as a fraction of its duration.
    noise_floor: float
        Lowest error per spectral point [ppm]; 0 means no floor.
    sat_level: float
        Highest fill of a detector pixel before PandExo shortens the integration [% full well].
    seed: int | None
        Seed of the noisy draw of each spectrum, >= 0; 'none' draws a new realisation each run.

    Note
    ----
    Needs the pandexo.engine package and the Pandeia data: the environment variables
    pandeia_refdata, PSF_DIR and PYSYN_CDBS must point at it.
    """

    instruments: list[str] = field(factory=lambda: ['MIRI LRS'], validator=valid_instruments)
    star_mag: float | str | None = field(
        default=None, converter=none_if_none, validator=valid_star_mag
    )
    ref_wave: float = field(default=2.22, validator=valid_ref_wave)
    # Unannotated, so the loader hands 2.5 to the validator instead of cutting it to 2.
    n_occultations = field(default=1, converter=int_if_whole, validator=valid_n_occultations)
    baseline: float = field(default=1.0, validator=gt(0))
    noise_floor: float = field(default=0.0, validator=ge(0))
    sat_level: float = field(default=80.0, validator=(gt(0), le(100)))
    # The union type routes the TOML value through structure_k_val, which keeps 'none'.
    seed: Union[int, Literal['none']] = field(default=0, converter=none_if_none)

    @seed.validator
    def _seed_is_int(self, attribute, value):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            raise ValueError(
                f"observe.pandexo.seed must be an integer >= 0 or 'none', got {value!r}"
            )


@define
class Observe:
    """Synthetic observations.

    Attributes
    ----------
    module: str
        Module to use for calculating synthetic spectra.
    clip_vmr: float
        Minimum VMR to include a species in radiative transfer.
    reference_pressure: float
        Reference pressure for synthetic spectrum generation [bar].
    source: str
        Composition source selection: 'all', 'outgas', 'profile', or 'offchem'.
    spectrum_type: str
        Synthetic spectrum products to compute: 'both', 'transit', or 'eclipse'.
    remove_one_gas: bool
        If True, also compute one spectrum per gas without the opacity of that gas. Needs a mixture of at least 2 gases.
    stellar_spectrum: str
        Spectrum that continues the star's own spectrum past its end (2.5 um for PHOENIX, 5.5 um for most MUSCLES stars) for the eclipse depth and the telescope noise: wavelength [nm] and flux [erg s-1 cm-2 nm-1] at any distance, scaled to the run's spectrum where both overlap. 'none' continues with a Planck curve at the stellar temperature.
    noise: str
        Telescope noise model applied to the synthetic spectra: 'none' or 'pandexo'.
    """

    module: str | None = field(
        default='none',
        validator=in_((None, 'petitRADTRANS')),
        converter=none_if_none,
    )
    clip_vmr: float = field(default=1e-8, validator=(gt(0), lt(1)))
    reference_pressure: float = field(default=10, validator=gt(0))
    source: str = field(default='all', validator=in_(('all', 'outgas', 'profile', 'offchem')))
    spectrum_type: str = field(default='both', validator=in_(('both', 'transit', 'eclipse')))
    remove_one_gas: bool = field(default=True)
    stellar_spectrum: str | None = field(default='none', converter=none_if_none)
    noise: str | None = field(
        default='none', validator=in_((None, 'pandexo')), converter=none_if_none
    )

    petitRADTRANS: PetitRADTRANS = field(factory=PetitRADTRANS)
    pandexo: Pandexo = field(factory=Pandexo)

    @noise.validator
    def _noise_needs_spectra(self, attribute, value):
        if value is not None and self.module is None:
            raise ValueError(
                f"observe.noise = '{value}' needs the synthetic spectra of observe.module"
            )

    @pandexo.validator
    def _pandexo_needs_star_mag(self, attribute, value):
        if self.noise == 'pandexo' and value.star_mag is None:
            raise ValueError(
                "observe.noise = 'pandexo' needs observe.pandexo.star_mag, the apparent "
                'magnitude of the star in the band of observe.pandexo.ref_wave'
            )
