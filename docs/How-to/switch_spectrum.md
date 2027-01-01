# Switch and choose a stellar spectrum

Choose the spectrum that your star has at the age `star.mors.age_now`; PROTEUS
[makes the spectra of other ages from it](../Explanations/star_light.md). There
are three built-in sources, set with `star.mors.spectrum_source`, and your own file,
set with `star.mors.star_path`.

!!! info "Applies to `module = "mors"` only"
    Spectrum selection is only available when `star.module = "mors"`.
    The dummy stellar module uses a fixed blackbody and ignores these settings.

## Which source should I use?

| Source | Best for |
|---|---|
| `"solar"` | Simulating the Sun or a planet in the Solar System |
| `"muscles"` | A real M, K, or G star with an observed UV/X-ray spectrum |
| `"phoenix"` | Any star without an observed spectrum; flexible grid coverage |
| `star_path` | Your own spectrum file from any source |

When in doubt, use `"phoenix"`. It covers the widest range of stellar
parameters and is downloaded automatically.

Each source gives the spectrum of the star **today**, at the age
`star.mors.age_now`. At any other age PROTEUS changes the brightness and the
colour with the evolution track, for each of the 4 sources:
[The light of the star](../Explanations/star_light.md) explains how. This step
uses the PHOENIX library, so every star needs the PHOENIX files of its
composition ([download](#downloading-phoenix-spectra)).

With `spectrum_source = "none"`, PROTEUS looks up `star_name` in MUSCLES, then
solar, then the named-star spectra (for example `toi561`).

---

## Option 1: Solar spectrum

The default spectrum source is `"phoenix"`. For a solar spectrum, select `"solar"` and give a `star_name`.
PROTEUS reads the stellar track at `age_now` in Gyr. The modern Sun example uses the default of 4.567 Gyr. For another epoch, set `age_now` to the age of the Sun at that epoch.

```toml
[star.mors]
    spectrum_source = "solar"
    star_name       = "sun"       # modern NREL solar spectrum
```

For a run that starts with a young Sun, keep the modern spectrum and set
`star.age_ini`: PROTEUS makes the young spectrum. To use a published
**young or future Sun**, set `age_now` to the age of the Sun in that file and
choose one of the
[VPL spectra](https://live-vpl-test.pantheonsite.io/models/evolution-of-solar-flux/)
by Claire et al. (2012)[^cite-claire2012]:

```toml
[star.mors]
    spectrum_source = "solar"
    star_name       = "Sun3.8Ga"  # Sun as it was 3.8 Gyr ago
    age_now         = 0.76        # its age then [Gyr]: 4.56 - 3.8
```

Available `star_name` values for the solar source (case-insensitive):

| `star_name` | Description |
|---|---|
| `sun` | Modern NREL spectrum |
| `SunModern` | Alternative modern solar spectrum |
| `Sun0.6Ga` | 0.6 Gyr ago, age ~ 4.0 Gyr |
| `Sun1.8Ga` | 1.8 Gyr ago, age ~ 2.8 Gyr |
| `Sun2.4Ga` | 2.4 Gyr ago, age ~ 2.2 Gyr |
| `Sun2.7Ga` | 2.7 Gyr ago, age ~ 1.9 Gyr |
| `Sun3.8Ga` | 3.8 Gyr ago, age ~ 800 Myr |
| `Sun4.4Ga` | 4.4 Gyr ago, age ~ 200 Myr |
| `Sun5.6Gyr` | Future Sun, age 5.6 Gyr |

### Downloading solar spectra

Solar spectra are downloaded automatically on first run. You can also
pre-download manually with the CLI:

```bash
proteus get solar
```

If a listed solar spectrum is absent after the data check, the run stops and the error message names this command.
If you give the name of a MUSCLES star with `spectrum_source = "solar"` and only its MUSCLES file is present, PROTEUS warns you and uses that file.

---

## Option 2: MUSCLES / Mega-MUSCLES observed spectrum

Use this when your host star is a real star covered by the
[MUSCLES](https://archive.stsci.edu/prepds/muscles/) or
[Mega-MUSCLES](https://archive.stsci.edu/prepds/mega-muscles/) surveys.
These spectra include observed UV and X-ray flux, which matters most for
photochemistry and escape calculations.

```toml
[star.mors]
    spectrum_source = "muscles"
    star_name       = "trappist-1"
```

The full list of available stars is in the
[Reference data](../Reference/data.md#muscles-mega-muscles-spectra)
page. `star_name` is case-insensitive; the names listed in the reference
catalog are the canonical forms (e.g. `gj551` for Proxima Centauri,
`v-eps-eri` for Epsilon Eridani).

### Downloading MUSCLES spectra

Spectra are downloaded automatically on first run. You can also pre-download
manually with the CLI:

```bash
# List all available star names
proteus get muscles --list

# Single star
proteus get muscles --star trappist-1

# All available stars
proteus get muscles --all
```

---

## Option 3: PHOENIX synthetic spectrum

Use this when no observed spectrum exists for your target star. PHOENIX
provides a grid of synthetic spectra over a wide range of stellar parameters.
The spectra start at 300 nm and hold no light below. With
`atmos_clim.rayleigh = true`, AGNI still scatters the ultraviolet light of the
planet itself; see
[Scattering of ultraviolet light](../Explanations/model.md#scattering-of-ultraviolet-light).

```toml
[star.mors]
    spectrum_source = "phoenix"
```

By default, `Teff`, `log_g`, and `radius` are derived from the stellar
mass via the MORS stellar evolution tracks, and metallicity defaults to
solar. To override any of these:

```toml
[star.mors]
    spectrum_source  = "phoenix"
    phoenix_Teff     = 3500       # effective temperature [K]
    phoenix_log_g    = 5.0        # surface gravity [log10 cgs]
    phoenix_radius   = 0.12       # stellar radius [R_sun]
    phoenix_FeH      = 0.0        # metallicity [Fe/H]; 0.0 = solar
    phoenix_alpha    = 0.0        # alpha enhancement; 0.0 = solar
```

!!! info "Defaults"
    Set `phoenix_Teff`, `phoenix_log_g` or `phoenix_radius` to `"none"` to derive that quantity from the stellar track.
    `phoenix_FeH` and `phoenix_alpha` require numbers. Both default to `0.0` (solar).

!!! warning "Stellar mass limits"
    The MORS tracks used to derive PHOENIX parameters cover a limited mass
    range. If `star.mass` falls outside this range, the run takes the track of
    the nearest mass and logs a warning, and it stops with an error unless you
    also set `phoenix_log_g`:

    | Track (`star.mors.tracks`) | Valid range |
    |---|---|
    | `spada` | 0.10 – 1.25 M$_\odot$ |
    | `baraffe` | 0.01 – 1.40 M$_\odot$ |

    With the `spada` tracks, a star above 1.20 M$_\odot$ always stops the run:
    these tracks end before 5 Gyr, the age at which MORS places the habitable zone.

### Downloading PHOENIX spectra

PHOENIX spectra are downloaded automatically on first run. To pre-download
for a specific parameter combination, `--feh` and `--alpha` are required;
`--teff` is optional but helps select the correct alpha availability:

```bash
proteus get phoenix --feh 0.0 --alpha 0.0 --teff 3500
```

---

## Option 4: Custom spectrum file

Use this when you have your own spectrum file that PROTEUS should use
directly, regardless of what `spectrum_source` is set to.

```toml
[star.mors]
    star_path = "/absolute/path/to/my_spectrum.txt"
    # or, for a file inside $FWL_DATA:
    # star_path = "$FWL_DATA/stellar_spectra/my_spectrum.txt"
```

!!! warning "Which settings still count"
    With `star_path`, the file of `spectrum_source` and `star_name` is not read, and
    `phoenix_Teff`, `phoenix_log_g` and `phoenix_radius` have no effect. The config
    still needs a `star_name` when `spectrum_source` is `"solar"` or `"muscles"`.
    `phoenix_FeH`, `phoenix_alpha` and `age_now` still count: they set how the
    spectrum changes with age.

Your spectrum file must be:

- A **two-column ASCII** file (comments with `#`)
- Column 1: wavelength in **nm**
- Column 2: flux in **erg s$^{-1}$ cm$^{-2}$ nm$^{-1}$**, **scaled to 1 AU**
- With light up to **1,000 nm** at least. MORS continues the spectrum above its last point with a black body, and a file that ends in the visible does not give the level of the infrared light. The run stops with an error for such a file.

[^cite-claire2012]: M. W. Claire, J. Sheets, M. Cohen, I. Ribas, V. S. Meadows, D. C. Catling, *[The evolution of solar flux from 0.1 nm to 160 μm: Quantitative estimates for planetary studies](https://doi.org/10.1088/0004-637x/757/1/95)*, The Astrophysical Journal, 757, 95, 2012. [SciX](https://scixplorer.org/abs/2012ApJ...757...95C/abstract).
