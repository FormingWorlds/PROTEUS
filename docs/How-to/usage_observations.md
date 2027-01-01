# Synthetic observations

PROTEUS can turn the atmosphere of a simulated planet into the spectra an
observer would measure: the transit depth, when the planet passes in front of
its star, and the eclipse depth, the light of the planet that disappears when
it passes behind the star. [petitRADTRANS](https://petitradtrans.readthedocs.io/)
computes these spectra without noise, and [PandExo](https://natashabatalha.github.io/PandExo/)
adds the noise of a JWST observation.

This page goes through the steps in order: install petitRADTRANS, make the
noise-free spectra, check them, and add JWST noise. The
[observations reference](../Reference/config/observe.md) lists every option.

## Install petitRADTRANS

```console
bash tools/get_prt.sh
```

The script installs the FormingWorlds version of petitRADTRANS into the active
Python environment and downloads its opacity tables, about 2.6 GB, to
`$FWL_DATA/prt/input_data`. Set `FWL_DATA` before you run it, or the tables go
to the current folder. Before it points petitRADTRANS at `FWL_DATA`, the script
loads one table once, which petitRADTRANS downloads to `~/petitRADTRANS`
(about 190 MB). On a machine with a small home quota, delete that folder
afterwards; PROTEUS does not use it.

The line opacities cover 0.3 to 50 μm or more for every species, so the MIRI
range up to 14 μm is included.

## Make the noise-free spectra

Set `observe.module = "petitRADTRANS"` and PROTEUS computes the spectra at the
end of a simulation, from its last state. For a completed run, copy its `init_coupler.toml` to `observe.toml` and set the observation options there.
Keep the resolved `params.out.path`. The original `"auto"` setting selects a new folder.

```console
proteus observe -c observe.toml
```

The command writes to `observe/` inside the run folder.
To preserve the original run, copy its folder and set `params.out.path` in `observe.toml` to the copy.

For a planet with a thick atmosphere the step took about 15 minutes on one
core, with the leave-one-out spectra (see below) included.

### Composition sources

Synthetic observations require a resolved atmosphere. The configuration rejects `atmos_clim.module = "dummy"` for every source.
Choose the composition with `observe.source`.

- `all` (default): run all available sources below
- `outgas`, `profile`, or `offchem`: run only that source

| Source | Description | Requirement |
|--------|-------------|-------------|
| `outgas` | Constant-with-height VMR from the outgassing module | Resolved atmosphere |
| `profile` | Full T(p) + VMR profile from the atmosphere NetCDF | Resolved atmosphere |
| `offchem` | Mixing ratios from the atmospheric chemistry calculation | A chemistry result at the time of the spectrum |

For `offchem`, PROTEUS needs both the atmosphere snapshot and the chemistry result at the last time in the helpfile.
Select a chemistry module and set `atmos_chem.mode = "offline"` to run chemistry at the end of the simulation, or run `proteus offchem` before `proteus observe`.
The default `atmos_chem.times = "end"` selects the final time.
To include other times, use a [table of chemistry targets](usage_postprocessing.md#states-of-the-evolution-a-table-of-helpfile-columns) with `end = true`, for example `times = {Time = [10, 1e4], end = true}` under `[atmos_chem]`.
This selects the last step even if the run stops before the last requested time.

If the chemistry result is absent, PROTEUS logs a warning and writes no `offchem` spectrum.
Without a chemistry module, `all` omits `offchem` and a request for `offchem` alone raises an error.

When the climate model keeps the outgassed composition at every height, as
it does without offline chemistry by default, `outgas` and `profile` give the
same spectra.

### Output files

For each source, two CSV files are written to `observe/` inside the run
directory:

- `transit_<source>_synthesis.csv`: primary transit depth
- `eclipse_<source>_synthesis.csv`: secondary eclipse depth

Use `observe.spectrum_type` to choose which products are written:

- `both` (default): writes both files above
- `transit`: writes only `transit_<source>_synthesis.csv`
- `eclipse`: writes only `eclipse_<source>_synthesis.csv`

Both files are tab-separated with the following column layout:

| Column | Description |
|--------|-------------|
| `Wavelength/um` | Wavelength [μm] |
| `None/ppm` | Baseline depth [ppm] with all species present |
| `<SPECIES>_removed/ppm` | Depth [ppm] with that species removed (one column per line species in the mix) |

Set `observe.remove_one_gas = false` to disable the
`<SPECIES>_removed/ppm` columns and write baseline-only spectra.

The baseline column uses the full set of line species found in the
petitRADTRANS opacity table directory (`$FWL_DATA/prt/input_data`). Species
below the `clip_vmr` threshold are excluded.

### Plotting

The `plot_spectra` diagnostic draws three panels that share a wavelength axis:

- **Top**: transit depth of the full atmosphere.
- **Middle**: eclipse depth of the full atmosphere.
- **Bottom**: for each gas, the full transit depth minus the transit depth with that gas removed, which is how much that gas adds to the spectrum. A negative value means that removing the gas deepens the transit, for example because a heavy gas lowers the scale height. Without a transit spectrum this panel uses the eclipse.

Only 0.5 to 20 μm is drawn, and each panel scales its y axis to that range. The gases keep fixed colours (H₂O blue, CO₂ red, CH₄ purple and so on). When [proteus-mpl](https://pypi.org/project/proteus-mpl/) is installed (the `docs` and `develop` extras install it) the figure uses its light style; otherwise it uses the active matplotlib style. It is saved to `plots/plot_spectra_profile.<fmt>`, with the format from `params.out.plot_fmt`.

<figure markdown="span">
  ![Example synthetic spectrum: transit depth, eclipse depth and the contribution of each gas](../assets/example_spectrum.avif#only-light){ width="90%" }
  ![Example synthetic spectrum: transit depth, eclipse depth and the contribution of each gas](../assets/example_spectrum_dark.avif#only-dark){ width="90%" }
  <figcaption><strong>Example <code>plot_spectra</code> output</strong> for a rocky planet around L 98-59 at 2 Gyr, all depths in ppm. Top: transit depth. Middle: eclipse depth. Bottom: transit depth that each gas adds, the full spectrum minus the spectrum without that gas.</figcaption>
</figure>

!!! warning "Check the top of the model atmosphere"
    petitRADTRANS sees only the atmosphere down from `atmos_clim.p_top`. If a strong band is still opaque at that top layer, the transit depth stops at the size of that layer: band centres come out flat and too shallow, and eclipse depths can come out too large. Compare the largest transit depth with the depth of the top layer:

    ```python
    import netCDF4, pandas as pd

    run = 'output/<run>'
    R_star = pd.read_csv(f'{run}/runtime_helpfile.csv', sep=r'\s+')['R_star'].iloc[-1]
    r_top = float(netCDF4.Dataset(f'{run}/data/<time>_atm.nc')['rl'][0])  # last snapshot [m]
    depth = pd.read_csv(f'{run}/observe/transit_outgas_synthesis.csv', sep=r'\s+')['None/ppm']
    print((r_top / R_star) ** 2 * 1e6, depth.max())
    ```

    If the two are within a few ppm, the spectrum is cut off: run again with a lower `p_top`, for example `1e-6` bar instead of `1e-3` bar.

## The stellar spectrum

The transit depth needs no stellar spectrum, but the eclipse depth is the
planet flux divided by the stellar flux, so it needs the stellar spectrum at
every wavelength. PROTEUS takes the latest `data/<time>.sflux` file of the run
and does two things with it:

- **It brings the spectrum to the current star.** The star module writes a
  new spectrum [only when it is needed](../Explanations/star_light.md#when-a-run-makes-a-new-spectrum),
  while the star changes a little at every step. PROTEUS scales the file by the ratio of the instellation
  `F_ins` now to that at the time of the file, and logs the factor. An M dwarf
  that dims by a factor of 2 over the run would otherwise halve every eclipse
  depth. The file does not carry `star.bol_scale`, so the `bol_scale` at its
  time is divided out of the `F_ins` of then; the star then has the brightness
  that heats the planet now, as in the `eclipse_depth` column. Where `F_ins` or
  `bol_scale` is 0 the file is used unscaled, with a warning.
- **It continues the spectrum past the end of the star's own spectrum**, with the spectrum in
  `observe.stellar_spectrum`. Without one it keeps the black body that the
  `.sflux` file of a star with an evolution track holds from there to 1 mm.
  When the spectrum still ends before the last wavelength of the observation, a
  Planck curve at the temperature of the star follows, scaled to the last 1 % of the
  spectrum, or to its last 5 points when that part has fewer. A warning names the black body or the Planck curve that the observation
  uses. The evolution itself keeps
  using the star module's spectrum, and the `observe.stellar_spectrum` file is
  checked only when the observations run, so a configuration that names it
  still loads on a machine without it.

!!! warning "Eclipse depths need a stellar spectrum that reaches the observed wavelengths"
    The star's own spectrum ends at 2.5 μm (PHOENIX) or, for most MUSCLES stars, at 5.5 μm; some MUSCLES files, such as `trappist-1`, `gj1132` and `gj699`, go on to 999.5 μm. Past that, eclipse depths divide by a black body, which misses the molecular bands of an M dwarf, unless you give a model spectrum such as SPHINX:

    1. Convert it to wavelength in nm and flux in erg s-1 cm-2 nm-1 (the flux scale does not matter, only its shape). For SPHINX, in μm and W m-2 m-1:

        ```python
        import numpy as np

        wl, flux = np.loadtxt('l-98-59.txt', unpack=True)
        np.savetxt('l-98-59_nm.txt', np.column_stack([wl * 1e3, flux * 1e-6]))
        ```

    2. Set it in the config:

        ```toml
        [observe]
        stellar_spectrum = "$FWL_DATA/stellar_spectra/SPHINX/l-98-59_nm.txt"
        ```

    3. Plot it once against the run's `.sflux` file. It must overlap the reddest factor of 2 of that spectrum (2.75 to 5.5 μm for a MUSCLES file that ends at 5.5 μm), where it is scaled to it. Remove stray points: the SPHINX L 98-59 file, for example, starts with one row whose flux is about 1e17 times too high.

## JWST noise with PandExo

With `observe.noise = "pandexo"`, PROTEUS passes each noise-free spectrum to [PandExo](https://natashabatalha.github.io/PandExo/) (Batalha et al. 2017 [^cite-batalha2017]). PandExo runs the STScI Pandeia engine for each chosen JWST mode and returns the spectrum binned to that mode, with its 1-sigma error.

!!! info "JWST only for now"
    PandExo is the only noise model implemented, so only JWST modes are available. Other telescopes may follow.

**Install.** Run `pip install -e ".[pandexo]"` and download, from the [Pandeia installation page](https://outerspace.stsci.edu/display/PEN/Pandeia+Engine+Installation), the JWST reference data, the JWST PSFs and the "Synphot 1" atlas. The synphot `trds` folder must also hold the Vega spectrum `calspec/alpha_lyr_stis_011.fits`. Then set:

```console
export pandeia_refdata=/path/to/pandeia_data-<version>-jwst   # holds VERSION_DATA
export PSF_DIR=/path/to/pandeia_psfs-<version>-jwst          # holds VERSION_PSF
export PYSYN_CDBS=/path/to/grp/redcat/trds
```

Pandeia reads `pandeia_refdata` in lower case, which `conda env config vars set` does not keep; set it in your shell start file or an `activate.d` script instead.

**Configure.** For example, two transits of a K = 8 star with MIRI LRS and NIRSpec G395H:

```toml
[observe]
    module = "petitRADTRANS"
    noise  = "pandexo"

    [observe.pandexo]
        instruments    = ["MIRI LRS", "NIRSpec G395H"]
        star_mag       = 8.0    # required: apparent magnitude at ref_wave, e.g. from 2MASS
        ref_wave       = 2.22   # K band [μm]
        n_occultations = 2
```

`star_mag` sets the photon count, so it has no default: give the magnitude of your star in the band of `ref_wave` (K with the default 2.22 μm). Where photon noise dominates, 1 magnitude fainter gives errors about 1.6 times larger.

PROTEUS takes the occultation duration as that of a central transit on a circular orbit, `T = P / pi * arcsin((R_star + R_obs) / a)`, for both transit and eclipse. The stellar spectrum is the one used for the eclipse depth (see [The stellar spectrum](#the-stellar-spectrum)), scaled by PandExo to `star_mag`. If a bright star saturates a mode (NIRSpec Prism first), PROTEUS logs it and the saturated points have no error; choose another mode. Lowering `sat_level` does not help, as it only shortens the integrations further.

**Output.** One file per spectrum and mode, `observe/<kind>_<source>_<mode>.csv` (for example `transit_outgas_miri_lrs.csv`):

| Column | Meaning |
|---|---|
| `Wavelength/um` | Centre of the spectral point [μm] |
| `Depth/ppm` | Model depth binned to the mode [ppm] |
| `Error/ppm` | 1-sigma error [ppm] |
| `Noisy/ppm` | One random draw of the depth with that error [ppm], seeded by `observe.pandexo.seed` |

At the end of the run, `plot_observed` draws the PandExo spectra of each mode, binned for display (R = 100, and R = 50 for MIRI LRS; the `resolution` argument of `plot_observed` changes it) with 1/error² weights, over the noise-free depth binned the same way. It is saved as `plots/plot_observed_<source>.<fmt>`, and `proteus plot -c <config> observed` draws it again.

<figure markdown="span">
  ![Simulated NIRSpec G395H and MIRI LRS spectra with PandExo errors](../assets/example_observed.avif#only-light){ width="90%" }
  ![Simulated NIRSpec G395H and MIRI LRS spectra with PandExo errors](../assets/example_observed_dark.avif#only-dark){ width="90%" }
  <figcaption><strong>Example <code>plot_observed</code> output</strong> for the planet of the spectrum above, with 4 transits and 4 eclipses per mode, MIRI LRS binned to R = 30 with the <code>resolution</code> argument. Points: one noisy draw with its PandExo error, photon and detector noise only. Line: the noise-free depth. Error bars that run past the axes belong to the noisiest bins at the red end of MIRI LRS.</figcaption>
</figure>

!!! warning "Check the errors before you use them"
    The files have one point per detector pixel column, with photon and detector noise only. These errors keep falling with more occultations and coarser bins, while real JWST spectra stop improving at a level set by systematic noise. Before you use them:

    - Read the log line `Simulating JWST noise with PandExo: ...`. `star_mag` must be the magnitude in the band of `ref_wave`, and the duration is that of a central transit, the longest possible; if the known duration is shorter, the errors are too small.
    - Compare the binned errors in the plot with a published JWST spectrum of a target with a similar star brightness and number of visits.
    - `observe.pandexo.noise_floor` is not a floor on the binned errors: PandExo applies it to each pixel column, and binning N columns lowers it by √N. Add the systematic noise to the binned spectrum yourself.

**Reference models.** A blackbody planet is a useful comparison for an eclipse spectrum: depth `(R_obs / R_star)^2 * pi * B(T) / F_star`, with `F_star` the flux at the stellar surface. For a tidally locked planet with zero albedo, two temperatures bracket the options: full redistribution, `T_star * sqrt(R_star / (2 a))`, and a bare-rock dayside without redistribution, `T_star * sqrt(R_star / a) * (2/3)^(1/4)`.

[^cite-batalha2017]: Batalha, N.E., Mandell, A., Pontoppidan, K., et al., *[PandExo: A Community Tool for Transiting Exoplanet Science with JWST & HST](https://doi.org/10.1088/1538-3873/aa65b0)*, Publications of the Astronomical Society of the Pacific, 129, 064501, 2017.

---

**See also:** [Postprocessing and chemistry](usage_postprocessing.md) | [Observations reference](../Reference/config/observe.md) | [Output format](../Reference/output.md) | [Optional modules](optionalmodules_installation.md)
