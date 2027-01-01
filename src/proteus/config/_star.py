from __future__ import annotations

from attrs import define, field
from attrs.validators import ge, gt, in_, le, optional

from ._converters import none_if_none


def valid_mors(instance, attribute, value):
    """Validate MORS settings: positive age, spectrum-source requirements, and rotation
    set by exactly one of percentile or period."""
    if instance.module != 'mors':
        return

    if (instance.mors.age_now is None) or (instance.mors.age_now <= 0):
        raise ValueError('mors.age_now must be > 0')
    src = instance.mors.spectrum_source

    # star_name required for solar and muscles spectra (not for phoenix)
    if instance.mors.star_name is None and src in ('solar', 'muscles'):
        raise ValueError('Must provide mors.star_name for spectrum_source=%s' % src)
    if src == 'phoenix':
        if instance.mors.phoenix_alpha is None or instance.mors.phoenix_FeH is None:
            raise ValueError(
                'mors.phoenix_alpha and mors.phoenix_FeH must be set when using PHOENIX spectra'
            )

    set_pcntle = instance.mors.rot_pcntle is not None
    set_period = instance.mors.rot_period is not None

    if set_pcntle and set_period:
        raise ValueError('Stellar rotation must be set by percentile or period, not both')
    if (not set_pcntle) and (not set_period):
        raise ValueError('Stellar rotation must be set either by percentile or period')

    if set_pcntle and not (0 <= instance.mors.rot_pcntle <= 100):
        raise ValueError('Rotation percentile must be >=0 and <=100')

    if set_period and (instance.mors.rot_period <= 0):
        raise ValueError('Rotation period must be greater than zero')


@define
class Mors:
    """Module parameters for MORS module.

    Attributes
    ----------
    rot_pcntle: float
        Rotation, as percentile of stellar population.
    rot_period: float
        Rotation period [days] at age_now. To use it, set rot_pcntle = 'none': a config needs exactly one of the 2. Only the Spada tracks use them, but the Baraffe tracks need one set too.
    tracks: str
        Stellar evolution track to be used. Choices: 'spada', 'baraffe'.
    age_now: float
        Observed estimated age of the star [Gyr]. The star has the spectrum of spectrum_source or star_path at this age.
    star_name: str
        Name of the star, to find its spectrum. See [stellar spectra](https://proteus-framework.org/PROTEUS/Reference/data.html#stellar-spectra).
    star_path: str
        Path to a custom stellar spectrum file. If 'none', spectrum_source decides: 'phoenix' makes a synthetic spectrum, 'solar' and 'muscles' look for the file of star_name, and 'none' looks for it in the MUSCLES, solar and Named data, in that order. 'solar' and 'muscles' need star_name, also with a custom path.
    spectrum_source: str
        Source of stellar spectra. Choices: 'solar', 'muscles', 'phoenix', 'none'.
    phoenix_FeH: float
        Stellar metallicity [Fe/H] of the PHOENIX spectra, -4.0 to +1.0, rounded to the nearest grid point. They give the spectrum of a 'phoenix' star, and the change of the spectrum with age for each spectrum_source.
    phoenix_alpha: float
        Alpha-element enhancement [alpha/M] of the PHOENIX spectra, -0.2 to +1.2, rounded and used like phoenix_FeH. A value other than 0 becomes 0 at all ages when PHOENIX has no such files for the metallicity or for a temperature of the star, see [PHOENIX synthetic spectra](https://proteus-framework.org/PROTEUS/Reference/data.html#phoenix-synthetic-spectra).
    phoenix_radius: float
        Stellar radius [R_sun]. If 'none', radius will be calculated using mors' stellar tracks, if spectrum_source is 'phoenix'.
    phoenix_log_g: float
        Surface gravity, log10(g [cm s-2]). If 'none', it is calculated from the mass and the radius, if spectrum_source is 'phoenix'.
    phoenix_Teff: float
        Effective temperature [K]. If 'none', it is calculated using mors' stellar tracks, if spectrum_source is 'phoenix'.
    """

    age_now: float = field(default=4.567)
    star_name: str | None = field(default=None, converter=none_if_none)
    star_path: str | None = field(default=None, converter=none_if_none)
    # Type hint includes `str` so cattrs can structure the literal string
    # `"none"` (or other sentinels) before the `none_if_none` converter
    # maps them to Python None. Pure `float | None` would make cattrs try
    # `float("none")` and raise `could not convert string to float: 'none'`,
    # because None is a singleton type not a string-coercion target. Same
    # pattern as phoenix_radius/log_g/Teff below.
    rot_pcntle: float | str | None = field(default=50.0, converter=none_if_none)
    rot_period: float | str | None = field(default=None, converter=none_if_none)
    tracks: str = field(default='spada', validator=in_(('spada', 'baraffe')))

    spectrum_source: str = field(
        default='phoenix',
        validator=in_(('solar', 'muscles', 'phoenix', None)),
        converter=none_if_none,
    )

    ### PHOENIX parameters

    # Solar by default
    phoenix_FeH: float = field(default=0.0, validator=[ge(-4.0), le(1.0)])  # [Fe/H]
    phoenix_alpha: float = field(default=0.0, validator=[ge(-0.2), le(1.2)])  # [alpha/M]

    # calculated if none
    phoenix_radius: float | str = field(
        default=None, validator=optional(gt(0)), converter=none_if_none
    )
    phoenix_log_g: float | str = field(
        default=None, validator=optional(gt(0)), converter=none_if_none
    )
    phoenix_Teff: float | str = field(
        default=None, validator=optional(gt(0)), converter=none_if_none
    )


def valid_bol_scale_start(instance, attribute, value):
    """A bolometric scaling other than 1 requires bol_scale_start and a positive duration."""
    if instance.bol_scale == 1.0:
        return
    if value is None:
        raise ValueError('star.bol_scale_start must be set when star.bol_scale != 1.0')
    if instance.bol_scale_duration <= 0.0:
        raise ValueError('star.bol_scale_duration must be > 0 when star.bol_scale != 1.0')


def valid_stardummy(instance, attribute, value):
    """Dummy star requires a consistent radius specification and a valid Teff."""
    if instance.module != 'dummy':
        return

    if instance.dummy.calculate_radius:
        if instance.dummy.radius is not None:
            raise ValueError("Star radius must be 'none' when calculate_radius is True")

    else:
        if (instance.dummy.radius is None) or (instance.dummy.radius <= 0):
            raise ValueError('Star radius MUST be set >0 when calculate_radius is False')

    if (instance.dummy.Teff is None) or (instance.dummy.Teff < 1):
        raise ValueError('star.dummy.Teff must be >0 K')


@define
class StarDummy:
    """Dummy star module.

    Attributes
    ----------
    radius: float
        Observed radius [R_sun].
    calculate_radius: bool
        Calculate the radius using empirical mass-luminosity and mass-radius relation
    Teff: float
        Observed effective temperature [K].
    """

    Teff: float = field(default=5772.0)
    radius: float | str = field(default=None, converter=none_if_none)
    calculate_radius: bool = field(default=False)


@define
class Star:
    """Stellar parameters, model selection.

    You can find useful reference data in the [documentation](https://proteus-framework.org/PROTEUS/Reference/data.html).

    Attributes
    ----------
    bol_scale: float
        Scale factor applied to bolometrically modulate the stellar fluxes.
    bol_scale_start: float | None
        Stellar age from which bol_scale is applied [Gyr]. 'None' to disable.
    bol_scale_duration: float
        Duration for which bol_scale is applied [Gyr].
    mass: float
        Stellar mass [M_sun]. The MORS tracks cover 0.1 to 1.25 (Spada) or 0.01 to 1.40
        (Baraffe) solar masses. Outside this range the track takes the nearest limit and the
        orbit keeps the configured mass; a PHOENIX spectrum then stops the run,
        unless phoenix_log_g is set.
    age_ini: float
        Stellar age at model initialisation, relative to stellar birthline [Gyr].
    module: str | None
        Select star module to use.
    mors: Mors
        Parameters for MORS module.
    dummy: StarDummy
        Parameters for the dummy star module
    """

    module: str | None = field(
        default='mors',
        validator=in_((None, 'mors', 'dummy')),
        converter=none_if_none,
    )

    mass: float = field(default=1.0, validator=gt(0))
    age_ini: float = field(default=0.1, validator=gt(0))

    mors: Mors = field(factory=Mors, validator=valid_mors)
    dummy: StarDummy = field(factory=StarDummy, validator=valid_stardummy)

    bol_scale: float = field(default=1.0, validator=ge(0.0))
    # Must be defined before bol_scale_start: attrs sets attributes in
    # field-definition order, and valid_bol_scale_start (below) reads
    # instance.bol_scale_duration, which must already exist on the instance.
    bol_scale_duration: float = field(default=0.0, validator=ge(0.0))
    bol_scale_start: float | str | None = field(
        default=None,
        converter=none_if_none,
        validator=[optional(ge(0.0)), valid_bol_scale_start],
    )
