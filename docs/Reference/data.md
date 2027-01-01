# Reference data

This page documents the reference datasets that PROTEUS uses at runtime:
where they come from, what they contain, and how they are identified in
config files. For instructions on switching between spectrum sources, see
[Switch and choose a stellar spectrum](../How-to/switch_spectrum.md).
## Automatic data download

PROTEUS downloads reference data from
[Zenodo](https://zenodo.org/communities/proteus_framework/) on first run,
through fwl-io; the stellar evolution tracks come through MORS, which uses
fwl-io as well.

**fwl-io.** [fwl-io](https://github.com/FormingWorlds/fwl-io) pins a dataset to
a Zenodo version DOI declared in a manifest, verifies every file against a
checksum registry committed beside that manifest,
and places the files in a version directory named for the record, so a re-pinned
deposit lands beside its predecessor rather than overwriting it. Every request
carries a connect and read timeout, and a transient failure is retried with
backoff. A file that Zenodo does not serve is fetched from the
[DataverseNL](https://dataverse.nl/dataverse/Proteus_Fr) mirror the manifest pins
beside the record, and checked against the same registry.
Data several models read (spectral files, stellar spectra, equations of state,
melting curves, lookup tables, mass-radius curves) is declared in the shared manifest that fwl-io
ships; data only PROTEUS reads is declared in `src/proteus/data/proteus_manifest.toml`.
A data folder in the older layout is brought into this one as described in
[Upgrading an older data folder](#upgrading-an-older-data-folder).

`proteus start` stops when fwl-io is missing or below the version PROTEUS requires, and
names the command that installs or updates it.

| Dataset | Provisioned by | Downloaded by |
|---|---|---|
| Stellar spectra (solar, named stars, MUSCLES) | fwl-io | `proteus get solar`, `proteus get muscles` |
| PHOENIX synthetic spectra | fwl-io | `proteus get phoenix`, or fetched when a run needs a grid |
| Stellar evolution tracks | MORS, through fwl-io | `proteus get stellar` |
| Spectral k-tables | fwl-io | `proteus get spectral` |
| Surface albedos | fwl-io | `proteus get surfaces` |
| Scattering properties | fwl-io | `proteus get scattering` |
| Refractive indices for Mie aerosols | fwl-io | `proteus get refractive` |
| Gas data of AGNI (heat capacities, saturation curves, real-gas densities) | AGNI, [Zenodo record 23419000](https://doi.org/10.5281/zenodo.23419000) | the AGNI setup, or `bash AGNI/src/get_data.sh thermodynamics` |
| Exoplanet populations, mass-radius curves | fwl-io | `proteus get reference` |
| Interior structure EOS tables | fwl-io | `proteus get interiordata`, or fetched when a run needs them |
| Melting curves | fwl-io | `proteus get interiordata`, or fetched when a run needs them |
| P-S lookup tables | fwl-io | fetched when SPIDER or Aragog run without a generated PALEOS table set |

The scattering tables in the version directory below `$FWL_DATA/atmos_clim/scattering/socrates_aerosols`
decide which `.mon` aerosol species PROTEUS offers to AGNI; AGNI reads the tables
themselves from its own `res/scattering` folder. Fetch them with `proteus get scattering`
before a run with `--offline` and aerosols enabled: without them that run only warns
and offers no `.mon` aerosol species.

With aerosols enabled, PROTEUS also fetches the aerosol refractive indices (`proteus get refractive`)
and points AGNI at their version directory below `$FWL_DATA/atmos_clim/refractive/agni_aerosols`
through `AGNI_DIR_refractive` once every file of the dataset is present, from which AGNI computes
Mie optical properties; an incomplete fetch is a warning and leaves the variable unset. A value of
`AGNI_DIR_refractive` or `AGNI_DIR_res` set before the run is kept, with a warning when the folder
AGNI then reads holds no refractive index file. Fetch them before a run with
`--offline`: without them, and without the copy AGNI's `get_data.sh` places in its `res/refractive`, AGNI
lists no Mie aerosol species.

### Gas data of AGNI

AGNI reads 1 NetCDF file per gas from `AGNI/res/thermodynamics`, for example `S2.nc`. 2 environment variables change the folder: `AGNI_DIR_thermodynamics` names it directly, and `AGNI_DIR_res` names a folder that holds `thermodynamics`. If both are set, the first one counts.

- **Version.** Each file holds its creation date (`created`, YYYYMMDD). AGNI refuses a file that is older than its `MIN_DATA_VERSION`, 20261016 at the pinned commit. The run then stops at its first atmosphere setup, and the AGNI log names the file and the command that updates it. Download the files again with `bash AGNI/src/get_data.sh thermodynamics`. The script writes to `AGNI/res/thermodynamics`. If one of the 2 variables is set, unset it or copy the new files to its folder.
- **Log line.** Each setup of the atmosphere writes 1 line to the run log. It starts with `AGNI gas data:` and gives the folder that AGNI used, the creation dates of its gas files, and the critical temperature of S$_2$ (`S2 not loaded` for a column without S$_2$).
- **CO$_2$, NH$_3$, SO$_2$, CH$_4$, O$_2$ and H$_2$S.** AGNI replaces the saturation curves and latent heats of these files by fits when it loads them, because the values in the files are up to 4 times wrong near the critical point, and the heat over ice is too small. The [thermodynamics page of AGNI](https://www.h-nicholls.space/AGNI/dev/explanation/model_thermodynamics/) gives the sources.
- **S$_2$.** The saturation curve in `S2.nc` ends at 717.15 K. AGNI continues it to 1313 K when it loads the file ([Where sulfur rains out](../Explanations/sulfur_condensation.md)).

### Upgrading an older data folder

A `$FWL_DATA` folder written by an older PROTEUS keeps its files at paths that are no longer read. Three steps bring it into the current layout:

1. Run `fwl-io relocate`. It moves every dataset whose files all match their pinned checksums into its version directory. `fwl-io relocate --dry-run` lists what would move, what is incomplete and what does not match, without moving anything.
2. Run `proteus start --config <config.toml>` once without `--offline`, which downloads the data that configuration needs, or `proteus get interiordata --config-path <config.toml>` for the interior tables alone. This downloads what the first step left: incomplete and mismatched datasets, and those it cannot move (the Chabrier archive, the surface albedos, the Seager tables, the Spada tracks and the scattering tables).
3. Delete `$FWL_DATA/scattering`, which PROTEUS does not read; `proteus get scattering` fetches the tables into their version directory. The `zenodo_download.log` and `zenodo_validate.log` files in `$FWL_DATA` and the `*.zenodo` files beside downloaded files are no longer written or read and can be deleted too.

A run with `--offline` stops when an interior EOS table, a melting curve, a P-S lookup table, a spectral file, a stellar spectrum or a surface albedo file is missing. The error names its download command and ends with: "Data kept in the older FWL_DATA layout can be moved into place with `fwl-io relocate`." Two stops have no download command. A spectral file of a group and band count that no manifest declares is not downloaded, so its error says to place the file at the path it names; for a group that the manifest declares, the error also lists the band counts of that group. PALEOS-API tables are built at start from the `paleos` package, so their error names that package.

The stop writes a [status code](output.md) as follows:

| Missing data | Status |
| ---------------------------------------------------------------- | ------------------ |
| Zalmoxis EOS tables, including the MgSiO$_3$ two-phase pair | 20 |
| spectral file, surface albedo file | 20 |
| solar, MUSCLES or PHOENIX spectrum | 23 |
| melting curve, SPIDER or Aragog P-S or lookup table | 20 |

---

## Stellar spectra

The spectrum source is set via `star.mors.spectrum_source` and
`star.mors.star_name` (or `star.mors.star_path` for a custom file).
See [Switch and choose a stellar spectrum](../How-to/switch_spectrum.md)
for full usage instructions.

### Solar spectra

Observed solar spectra are stored under `$FWL_DATA/star/spectra/solar/r<record>/`,
where `<record>` is the Zenodo record that the manifest pins.
The modern spectrum is from Gueymard (2004)[^cite-gueymard2004]
via [NREL](https://www.nrel.gov/grid/solar-resource/spectra.html).
Historical and future spectra are from
Claire et al. (2012)[^cite-claire2012].

| `star_name` | Description | Age of Sun |
|---|---|---|
| `sun` | Modern NREL spectrum | 4.6 Gyr |
| `SunModern` | Alternative modern solar spectrum | 4.6 Gyr |
| `Sun0.6Ga` | 0.6 Gyr ago | ~4.0 Gyr |
| `Sun1.8Ga` | 1.8 Gyr ago | ~2.8 Gyr |
| `Sun2.4Ga` | 2.4 Gyr ago | ~2.2 Gyr |
| `Sun2.7Ga` | 2.7 Gyr ago | ~1.9 Gyr |
| `Sun3.8Ga` | 3.8 Gyr ago | ~800 Myr |
| `Sun4.4Ga` | 4.4 Gyr ago | ~200 Myr |
| `Sun5.6Gyr` | Future Sun | 5.6 Gyr |

`star_name` matching is case-insensitive.

### MUSCLES / Mega-MUSCLES spectra

Observed UV-optical-IR spectra from the
[MUSCLES](https://archive.stsci.edu/prepds/muscles/) and
[Mega-MUSCLES](https://archive.stsci.edu/prepds/mega-muscles/) surveys,
stored under `$FWL_DATA/star/spectra/muscles/r<record>/` as `<star_name>.txt`.
`star_name` matching is case-insensitive.

??? info "Full star catalog"

    | Star | `star_name` | Type | Teff (K) | Age | L (L☉) | M (M☉) | R (R☉) | Survey |
    |---|---|---|---|---|---|---|---|---|
    | [Epsilon Eridani](https://exoplanetarchive.ipac.caltech.edu/overview/eps%20Eri) | `v-eps-eri` | K2V | 5020 | 400-800 Myr | 0.32 | 0.82 | 0.759 | MUSCLES |
    | [GJ 1132](https://exoplanetarchive.ipac.caltech.edu/overview/GJ%201132) | `gj1132` | M4.5V | 3229 | n/a | 0.005 | 0.195 | 0.221 | Mega-MUSCLES |
    | [GJ 1214](https://exoplanetarchive.ipac.caltech.edu/overview/GJ%201214) | `gj1214` | M4V | 3100 | 5-10 Gyr | 0.00351 | 0.182 | 0.216 | MUSCLES |
    | [GJ 15 A](https://exoplanetarchive.ipac.caltech.edu/overview/GJ%2015) | `gj15a` | M1-M2V | ~3700 | n/a | ~0.021 | ~0.40 | ~0.38 | Mega-MUSCLES |
    | [GJ 163](https://exoplanetarchive.ipac.caltech.edu/overview/gj%20163%20b) | `gj163` | M3.5V | ~3300-3500 | ~2-10 Gyr | ~0.02 | ~0.40 | ~0.41 | Mega-MUSCLES |
    | [GJ 176](https://exoplanetarchive.ipac.caltech.edu/overview/HD%20285968) | `gj176` | M2.5V | ~3700 | ~4 Gyr | 0.034 | 0.51 | 0.48 | MUSCLES |
    | [GJ 436](https://exoplanetarchive.ipac.caltech.edu/overview/GJ%20436) | `gj436` | M2.5-M3V | ~3600 | ~6-15 Gyr | 0.023 | 0.44 | 0.42 | MUSCLES |
    | [GJ 551 (Proxima Cen)](https://exoplanetarchive.ipac.caltech.edu/overview/alpha%20Cen) | `gj551` | M5.5Ve | ~2900-3000 | ~4.8 Gyr | 0.0015 | 0.12 | 0.14 | MUSCLES |
    | [GJ 581](https://exoplanetarchive.ipac.caltech.edu/overview/GJ%20581) | `gj581` | M3V | ~3500 | ~4 Gyr | ~0.012 | ~0.30 | ~0.30 | MUSCLES |
    | [GJ 649](https://exoplanetarchive.ipac.caltech.edu/overview/GJ%20649) | `gj649` | M1-M2V | ~3700 | n/a | ~0.044 | 0.51 | 0.50 | Mega-MUSCLES |
    | [GJ 667 C](https://exoplanetarchive.ipac.caltech.edu/overview/GJ%20667C) | `gj667c` | M1.5V | ~3700 | >2 Gyr | ~0.014 | ~0.33 | ~0.32-0.42 | MUSCLES |
    | [GJ 674](https://exoplanetarchive.ipac.caltech.edu/overview/GJ%20674) | `gj674` | M2.5V | ~3400-3600 | ~0.5-3 Gyr | 0.017 | 0.35 | 0.36 | Mega-MUSCLES |
    | [GJ 676 A](https://exoplanetarchive.ipac.caltech.edu/overview/GJ%20676A) | `gj676a` | M0V | ~3800-4000 | n/a | 0.083 | 0.63 | 0.65 | Mega-MUSCLES |
    | [GJ 699 (Barnard's Star)](https://exoplanetarchive.ipac.caltech.edu/overview/barnard's%20star) | `gj699` | M3.5-4V | ~3200-3300 | ~10 Gyr | 0.0035 | ~0.16 | ~0.19 | Mega-MUSCLES |
    | [GJ 729 (Ross 154)](https://simbad.cds.unistra.fr/simbad/sim-id?Ident=GJ+729) | `gj729` | M3.5V | ~3200-3300 | <1-2 Gyr | ~0.004-0.005 | ~0.18 | ~0.20 | Mega-MUSCLES |
    | [GJ 832](https://exoplanetarchive.ipac.caltech.edu/overview/HIP%20106440) | `gj832` | M1-M3V | ~3500 | ~4-12 Gyr | ~0.03 | 0.45 | 0.45 | MUSCLES |
    | GJ 832 (synthetic) | `gj832_synth` | M1-M3V | ~3500 | ~4-12 Gyr | ~0.03 | 0.45 | 0.45 | MUSCLES |
    | [GJ 849](https://exoplanetarchive.ipac.caltech.edu/overview/GJ%20849) | `gj849` | M3.5V | 3467 | >3 Gyr | 0.02887 | 0.45 | 0.45 | Mega-MUSCLES |
    | [GJ 876](https://exoplanetarchive.ipac.caltech.edu/overview/GJ%20876) | `gj876` | M2-4V | ~3200-3300 | ~2-15 Gyr | ~0.013 | ~0.37 | ~0.37 | MUSCLES |
    | [HAT-P-12](https://exoplanetarchive.ipac.caltech.edu/overview/HAT-P-12) | `hat-p-12` | K4V | 4500-4800 | 2-14 Gyr | ~0.20 | 0.74 | 0.70 | MUSCLES ext. |
    | [HAT-P-26](https://exoplanetarchive.ipac.caltech.edu/overview/HAT-P-26) | `hat-p-26` | K1V | ~5050 | 4-12 Gyr | ~0.44 | 0.85 | 0.86 | MUSCLES ext. |
    | [HD 40307](https://exoplanetarchive.ipac.caltech.edu/overview/HD%2040307) | `hd40307` | K2.5V | ~4800-5000 | ~2-5 Gyr | ~0.22 | ~0.79 | ~0.71 | MUSCLES |
    | [HD 85512](https://exoplanetarchive.ipac.caltech.edu/overview/HD%2085512) | `hd85512` | M0V | ~4400 | ~6 Gyr | 0.17 | 0.69 | 0.69 | MUSCLES |
    | [HD 97658](https://exoplanetarchive.ipac.caltech.edu/overview/HD%2097658%20b) | `hd97658` | K1V | 5212 | 3.9 Gyr | 0.351 | 0.773 | 0.728 | MUSCLES |
    | [HD 149026](https://exoplanetarchive.ipac.caltech.edu/overview/HD%20149026%20b) | `hd-149026` | G0V | ~6100-6200 | ~2-3 Gyr | ~2.6 | ~1.14 | ~1.46 | MUSCLES ext. |
    | [L 98-59](https://exoplanetarchive.ipac.caltech.edu/overview/L%2098-59) | `l-98-59` | M3V | 3415 | ~5 Gyr | 0.012 | 0.292 | 0.316 | Mega-MUSCLES |
    | [L 678-39 (GJ 357)](https://exoplanetarchive.ipac.caltech.edu/overview/GJ%20357) | `l-678-39` | M2.5V | ~3500 | n/a | 0.0017 | ~0.34 | ~0.34 | MUSCLES ext. |
    | [L 980-5](https://simbad.u-strasbg.fr/simbad/sim-id?Ident=l+980-5) | `l-980-5` | M4V | n/a | n/a | n/a | n/a | n/a | Mega-MUSCLES |
    | [LHS 2686](https://simbad.cds.unistra.fr/simbad/sim-id?Ident=LHS+2686) | `lhs-2686` | M5V | n/a | n/a | n/a | n/a | n/a | Mega-MUSCLES |
    | [LP 791-18](https://exoplanetarchive.ipac.caltech.edu/overview/LP%20791-18) | `lp-791-18` | M6V | ~2960 | >0.5 Gyr | ~0.002 | 0.139 | 0.182 | MUSCLES ext. |
    | [TOI-193 (LTT 9779)](https://exoplanetarchive.ipac.caltech.edu/overview/LTT%209779) | `toi-193` | G7V | ~5400-5500 | ~2 Gyr | ~0.7 | ~1.0 | ~0.95 | MUSCLES ext. |
    | [TRAPPIST-1](https://exoplanetarchive.ipac.caltech.edu/overview/TRAPPIST-1) | `trappist-1` | M8V | 2566 | ~8 Gyr | 0.000553 | 0.0898 | 0.1192 | Mega-MUSCLES |
    | [WASP-17](https://exoplanetarchive.ipac.caltech.edu/overview/WASP-17) | `wasp-17` | F4-F6V | ~6550 | ~3 Gyr | ~4 | 1.35 | 1.57 | MUSCLES ext. |
    | [WASP-43](https://exoplanetarchive.ipac.caltech.edu/overview/WASP-43) | `wasp-43` | K7V | ~4100 | ~7 Gyr | ~0.15 | ~0.65 | ~0.76 | MUSCLES ext. |
    | [WASP-77 A](https://exoplanetarchive.ipac.caltech.edu/overview/WASP-77%20A) | `wasp-77a` | G8V | ~5600 | ~6 Gyr | ~0.74 | ~0.90 | ~0.91 | MUSCLES ext. |
    | [WASP-127](https://exoplanetarchive.ipac.caltech.edu/overview/WASP-127) | `wasp-127` | G5 | ~5600-5800 | ~10-12 Gyr | ~1.8 | ~0.95-1.10 | ~1.3 | MUSCLES ext. |

### PHOENIX synthetic spectra

Med-resolution synthetic spectra from the PHOENIX library, stored under
`$FWL_DATA/star/spectra/phoenix/r17674612/FeH<FeH>_alpha<alpha>/`. Each
subdirectory corresponds to one metallicity-alpha combination
(e.g. `FeH-0.5_alpha+0.0/`). The Zenodo record holds one zip archive per
combination. PROTEUS fetches only the archive that a run needs, checks it
against the committed checksum, and unpacks it next to the archive. Each star
with `star.module = "mors"` needs the archive of its composition, also a star
with an observed spectrum: the library sets how the spectrum
[changes with age](../Explanations/star_light.md).

PROTEUS does not fetch a folder again that already holds some files of the
composition. When a file is missing there, the run stops with status 23 and names
the file and the command that fetches the whole folder again, for example
`mors download phoenix --feh 0.0 --alpha 0.0 --force`.

Parameters defining the PHOENIX grid:

| Parameter | Config key | Unit | Default |
|---|---|---|---|
| Effective temperature | `phoenix_Teff` | K | Derived from MORS tracks |
| Surface gravity | `phoenix_log_g` | log$_{10}$ (cgs) | Derived from MORS tracks |
| Stellar radius | `phoenix_radius` | R$_\odot$ | Derived from MORS tracks |
| Metallicity | `phoenix_FeH` | \[Fe/H\] dex | 0.0 (solar) |
| Alpha enhancement | `phoenix_alpha` | \[α/M\] dex | 0.0 (solar) |

Set `phoenix_Teff`, `phoenix_log_g` or `phoenix_radius` to `"none"` to derive it
from the MORS stellar evolution tracks and `star.mass`. The metallicity and the
alpha enhancement need a number, which is rounded to the nearest grid point. In
effective temperature and surface gravity MORS interpolates between the files.

An alpha enhancement other than 0 needs all of these; without one of them the star
uses the archive with 0 at all ages:

- \[Fe/H\] on the grid is above -4 and at most 0;
- every temperature on the track, and `phoenix_Teff` of a `phoenix` star, lies between
  3,500 K (4,000 K for \[Fe/H\] = -3) and 8,000 K.

### Custom stellar spectrum

A user-supplied spectrum is loaded when `star.mors.star_path` is set. It
replaces the file of `spectrum_source` and `star_name`, and `phoenix_Teff`,
`phoenix_log_g` and `phoenix_radius` have no effect.
Environment variables (e.g. `$FWL_DATA`, `$HOME`) in the path are expanded
at load time.

**Required file format:**

| Column | Quantity | Unit |
|---|---|---|
| 1 | Wavelength | nm |
| 2 | Flux | erg s$^{-1}$ cm$^{-2}$ nm$^{-1}$ |

The spectrum must be scaled to a distance of 1 AU. Comment lines begin
with `#`.

---

## Spectral files

Correlated-k opacity tables used by the atmosphere climate modules
(AGNI, JANUS). Selected via `atmos_clim.spectral_group` and
`atmos_clim.spectral_bands` in the config. Stored under
`$FWL_DATA/atmos_clim/spectral_files/<group>/<bands>/r<record-id>/`, with the group name in lower case.
For the spectral coverage and gas species of Honeyside, Dayspring,
Frostflow and Oak, see `docs/assets/spectral_files.pdf` in the PROTEUS
repository. For the other groups, the Zenodo record of each file lists
its line and continuum absorbers and the sources of their data; the
record id is the `r<record-id>` folder name.

| Group | Available band counts | Notes |
|---|---|---|
| `Honeyside` | 16, 48, 256, 4096 | Broad gas coverage |
| `Dayspring` | 16, 48, 256, 4096 | |
| `Frostflow` | 16, 48, 256, 4096 | |
| `Oak` | 318 | |
| `Snowline` | 32, 64, 128, 256, 2048 | Lines: H2O |
| `Breezehome` | 32, 64, 128, 256, 2048 | Lines: H2O, CO2, CO, O2, SO2, OCS, S2 |
| `Cliffshade` | 32, 64, 128, 256, 2048 | Lines: H2, CO, CH4, S2, H2S, N2, NH3 |
| `Volenfell` | 32, 64, 128, 256, 2048 | Lines: CO, O2, SiO, TiO, MgO, Na, K, Fe |
| `Skyborn` | 32, 64, 128, 256, 2048 | Lines: H2O, H2, CO2, CO, SiO, TiO, VO, MgO, Na, K, Fe |
| `Atmora` | 32, 64, 128, 256, 2048 | Lines: H2O, H2, CO2, CO, O2, CH4, SO2, S2, H2S, NH3, SiO, TiO, Na, K |
| `Proudspire` | 32, 64, 128, 256, 2048 | Default (64). Lines: H2O, H2, CO2, CO, O2, O3, CH4, SO2, OCS, S2, H2S, N2, NH3, HCN |
| `Sovngarde` | 32, 64, 128, 256, 2048 | Lines: the Proudspire set plus SiO, TiO, MgO, Na, K, Fe |

The default configuration uses `Proudspire` / `64`, and every AGNI or JANUS run also
downloads `Proudspire` / `2048` for post-processing. Higher band counts
increase spectral resolution and runtime cost; [The spectral file](../Explanations/model.md#the-spectral-file) explains how to choose a group and a band count. The line absorbers listed
for the groups from `Snowline` on come from the descriptions of their
Zenodo records, which also list the continuum absorbers of each file.

### Continuum data of the default file

Proudspire holds [continuum absorption](../Explanations/model.md#the-gas-continuum) for 15 pairs of gases. The H$_2$O-H$_2$O continuum follows the MT_CKD model of Mlawer et al. (2012)[^cite-mlawer2012]. The other pairs come from the HITRAN collection of data on collision-induced absorption by Terragni et al. (2025)[^cite-terragni2025]. For these HITRAN pairs the file uses, beyond the temperatures in the table, the absorption cross-section of the nearest one. MT_CKD instead gives the self-continuum at 296 K and scales it with a temperature exponent, which the file also applies far above 296 K. The values of the file, which are means over a band, can still change there, because the weighting of the wavenumbers in a band depends on the temperature. At wavenumbers with no data there is no continuum.

| Pair | Data temperatures (K) | Data wavenumbers (cm$^{-1}$) |
|---|---|---|
| H$_2$O-H$_2$O | 296, with a temperature exponent | MT_CKD |
| H$_2$-H$_2$ | 200 to 3000 | 20 to 10,000 |
| CO$_2$-CO$_2$ | 192 to 800 (above 500 only below 750 cm$^{-1}$) | 1 to 4500, in 6 parts |
| CO$_2$-H$_2$ | 100 to 600 | 5 to 1500 |
| CO$_2$-CH$_4$ | 100 to 600 | 0 to 720 |
| N$_2$-CH$_4$ | 70 to 400 | 0 to 800 |
| N$_2$-N$_2$ | 70 to 400 | 0 to 5000, in 3 parts |
| N$_2$-H$_2$ | 40 to 400 | 0 to 1886; 3900 to 5100 |
| H$_2$-CH$_4$ | 40 to 400 | 0 to 1946 |
| CH$_4$-CH$_4$ | 40 to 400 | 0 to 990 |
| O$_2$-N$_2$ | 193 to 363 | 1300 to 13,840, in 3 parts |
| O$_2$-O$_2$ | 193 to 353 | 1150 to 33,670, in 9 parts |
| N$_2$-H$_2$O | 250 to 350 | 1930 to 2830 |
| O$_2$-CO$_2$ | 293 and 296 | 9105 to 9545; 12,600 to 13,840 |
| CO$_2$-H$_2$O | 296 | 5700 to 6300 |

---

## Surfaces

Surface reflectance spectra from Hammond et al. (2024)[^cite-hammond2024]:
[Zenodo record 15880455](https://zenodo.org/records/15880455).
`proteus get surfaces` downloads them into the versioned dataset directory `$FWL_DATA/atmos_clim/surface_albedos/hammond_2024/r15880455`.

Set `atmos_clim.agni.surf_material` to the file name of a spectrum, for example `"lunarmarebasalt.dat"`.
The path form `"surface_albedos/Hammond24/lunarmarebasalt.dat"` is also accepted and selects the same file.

Available surface types can be listed with:

```console
proteus get surfaces
ls $FWL_DATA/atmos_clim/surface_albedos/hammond_2024/r15880455
```

---

## Exoplanet population data

Obtained from the DACE PlanetS database
updated by Parc et al. (2024)[^cite-parc2024].

Fetched through fwl-io into
`$FWL_DATA/observe/exoplanet_reference/r<record-id>/`, where `<record-id>` is
the Zenodo record the manifest pins. The population diagram resolves this
directory from the pin, so the version segment never has to be typed by hand.
The catalogue is decorative for a simulation: when it is absent or cannot be
downloaded, the population diagram is skipped with a warning rather than
failing the run.

A copy under `$FWL_DATA/planet_reference/Exoplanets` is not read and can be
deleted.

---

## Mass-radius relations

Theoretical mass-radius curves for a range of interior and atmospheric
structures, from Zeng et al. (2019)[^cite-zeng2019],
taken from the author's [planet model tables](https://lweb.cfa.harvard.edu/~lzeng/planetmodels.html#mrtables).

Declared in the fwl-io shared manifest and fetched into
`$FWL_DATA/interior/mass_radius/zeng_2019/r<record-id>/`, on the same terms as
the exoplanet catalogue above. Copies under `$FWL_DATA/mass_radius/Zeng2019` and
`$FWL_DATA/observe/mass_radius/zeng_2019` are not read and can be deleted; the
curves (57 files, 20 kB) are fetched again. On a machine that runs with `--offline`, such
as a cluster node, run `proteus get reference` once before the first offline run.

---

## Equations of state 

The interior structure solver of PROTEUS, Zalmoxis, uses equation-of-state tables by Seager et al. (2007)[^cite-seager2007], and from [PALEOS](https://github.com/maraattia/PALEOS) by Attia et al. (2026)[^cite-attia2026]. An overview of equation of state tables can be found [here](https://proteus-framework.org/Zalmoxis/Reference/data.html#data-inventory).

All equation-of-state tables are fetched through fwl-io into `$FWL_DATA/<dataset directory>/r<record-id>/`, on the same terms as the datasets above. Only the files that the selected equations of state read are fetched.

| Dataset directory | Contents | Fetched |
|---|---|---|
| `interior/eos/seager_2007` | Seager et al. (2007) iron, silicate and water tables | whole record |
| `interior/eos/wolf_bower_2018_1tpa` | Wolf & Bower (2018)[^cite-wolf2018] MgSiO3 melt and solid tables to 1 TPa | melt density, melt adiabatic gradient and solid density for `WolfBower2018`; the solid density alone for `RTPress100TPa` |
| `interior/eos/rtpress_melt_100tpa` | RTPress MgSiO3 melt tables to 100 TPa | melt density and melt adiabatic gradient |
| `interior/eos/paleos_mgsio3` | PALEOS MgSiO3 solid and liquid tables, 150 and 600 points per decade | the 150 points-per-decade pair for `PALEOS-2phase:MgSiO3`, the 600 points-per-decade pair for `PALEOS-2phase:MgSiO3-highres` |
| `interior/eos/paleos_iron`, `paleos_mgsio3_unified`, `paleos_h2o` | PALEOS unified tables for iron, MgSiO3 and water | the table of each selected component |
| `interior/eos/chabrier_2021_hhe` | Chabrier et al. hydrogen and helium tables | archive extracted into `r<record-id>/EOS_Chabrier2021_HHe/` |

Tables under `$FWL_DATA/zalmoxis_eos`, `$FWL_DATA/EOS_material_properties` and `$FWL_DATA/interior_struct/eos/seager_2007` are not read where they are; the Seager tables (0.2 MB) are fetched again into `interior/eos/seager_2007`; before an `--offline` run, fetch them once with `proteus get interiordata --config-path <config.toml>`. `fwl-io relocate` moves a `zalmoxis_eos` folder that holds every file of its dataset; the rest can be deleted once the run has fetched them.

---

## Melting curves and P-S lookup tables

The `Monteux+600`, `Monteux-600` and `Wolf_Bower+2018` solidus/liquidus
curves used by `interior_struct.melting_dir` and by Zalmoxis are fetched
through fwl-io into `$FWL_DATA/interior/melting_curves/<dataset>/r<record-id>/`
(datasets `monteux_plus_600`, `monteux_minus_600` and `wolf_bower_2018`).
For these three names the checksum-verified fetched copy is read; a local
directory `$FWL_DATA/interior_lookup_tables/Melting_curves/<melting_dir>/` of the
same name is read only while the fetched copy is not on disk. Any other name is
read from that local directory, which holds `solidus_P-T.dat` and
`liquidus_P-T.dat` (as written by `tools/solidus_func.py`) or `solidus.dat` and
`liquidus.dat`; see [Melting curves](melting_curves.md) for the full list of
parametrizations and how to generate them. When SPIDER or
Aragog read `melting_dir`, a configured curve whose files are missing stops the
run with an error naming the missing files instead of switching to other curves.
With `interior_struct.module = "zalmoxis"` and a PALEOS mantle equation of
state (for a mixture: a PALEOS MgSiO$_3$ component, or no MgSiO$_3$ component and
a PALEOS one), the curves are derived from the PALEOS liquidus and `melting_dir` is
not read; a configured `melting_dir` then gives a warning when the configuration
is loaded. Without a PALEOS table set, `melting_dir` must be set, rather than
use whichever curves are on disk: an Aragog configuration without it is rejected
when it is loaded, and a SPIDER run stops with an error when it starts. A SPIDER
run with `const_properties = true` reads no melting curves and is exempt.
With a `melting_dir` set that the run reads, the run stops when the mantle is
deeper than the valid pressure range of the set; see
[Valid pressure range of a melting-curve set](melting_curves.md#valid-pressure-range-of-a-melting-curve-set).

The Wolf & Bower (2018) pressure-entropy lookup table that SPIDER and
Aragog read for `eos_dir = "WolfBower2018_MgSiO3"` is fetched the same way,
into `$FWL_DATA/interior/eos/dk09_1tpa_elec_free/mgsio3_wolf_bower_2018_1tpa/r<record-id>/`
when SPIDER or Aragog run without a generated PALEOS table set: with the dummy or
SPIDER structure, or with Zalmoxis and a non-PALEOS or mixed mantle EOS. It is
also fetched whenever `interior_struct.eos_dir` is set and SPIDER or Aragog run.
`proteus get interiordata --config-path <config>` fetches it for such a config
before an offline run. A local table takes precedence: SPIDER reads
`$FWL_DATA/interior_lookup_tables/EOS/dynamic/<eos_dir>/P-S/` and Aragog reads
`$FWL_DATA/interior_lookup_tables/EOS/dynamic/<eos_dir>/P-T/`. SPIDER uses the
table bundled with it (`lookup_data/1TPa-dK09-elec-free/`) when neither the
local nor a complete fetched table is available.

[^cite-gueymard2004]: C. A. Gueymard, *[The sun’s total and spectral irradiance for solar energy applications and solar radiation models](https://doi.org/10.1016/j.solener.2003.08.039)*, Solar Energy, 76, 423-453, 2004. [SciX](https://scixplorer.org/abs/2004SoEn...76..423G/abstract).

[^cite-claire2012]: M. W. Claire, J. Sheets, M. Cohen, I. Ribas, V. S. Meadows, D. C. Catling, *[The evolution of solar flux from 0.1 nm to 160 μm: Quantitative estimates for planetary studies](https://doi.org/10.1088/0004-637x/757/1/95)*, The Astrophysical Journal, 757, 95, 2012. [SciX](https://scixplorer.org/abs/2012ApJ...757...95C/abstract).

[^cite-hammond2024]: M. Hammond, C. M. Guimond, T. Lichtenberg, H. Nicholls, C. Fisher, R. Luque, T. G. Meier, J. Taylor, Q. Changeat, L. Dang, H. C. F. C. Hay, O. Herbort, J. Teske, *[Reliable Detections of Atmospheres on Rocky Exoplanets with Photometric JWST Phase Curves](https://doi.org/10.3847/2041-8213/ada0bc)*, The Astrophysical Journal Letters, 978, L40, 2025. Preprint (2024) [arXiv:2409.04386](https://arxiv.org/abs/2409.04386). PROTEUS downloads the surface spectra from [Zenodo record 15880455](https://zenodo.org/records/15880455). [SciX](https://scixplorer.org/abs/2025ApJ...978L..40H/abstract).

[^cite-parc2024]: L. Parc, F. Bouchy, J. Venturini, C. Dorn, R. Helled, *[From super-Earths to sub-Neptunes: Observational constraints and connections to theoretical models](https://doi.org/10.1051/0004-6361/202449911)*, Astronomy & Astrophysics, 688, A59, 2024. Preprint [arXiv:2406.04311](https://arxiv.org/abs/2406.04311). [SciX](https://scixplorer.org/abs/2024A%26A...688A..59P/abstract).

[^cite-zeng2019]: L. Zeng, S. B. Jacobsen, D. D. Sasselov, M. I. Petaev, A. Vanderburg, M. Lopez-Morales, J. Perez-Mercader, T. R. Mattsson, G. Li, M. Z. Heising, A. S. Bonomo, M. Damasso, T. A. Berger, H. Cao, A. Levi, R. D. Wordsworth, *[Growth model interpretation of planet size distribution](https://doi.org/10.1073/pnas.1812905116)*, Proceedings of the National Academy of Sciences, 116, 9723-9728, 2019. [SciX](https://scixplorer.org/abs/2019PNAS..116.9723Z/abstract).

[^cite-seager2007]: S. Seager, M. Kuchner, C. A. Hier-Majumder, B. Militzer, *[Mass-radius relationships for solid exoplanets](https://doi.org/10.1086/521346)*, The Astrophysical Journal, 669, 1279-1297, 2007. [SciX](https://scixplorer.org/abs/2007ApJ...669.1279S/abstract).

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy & Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).

[^cite-wolf2018]: A. S. Wolf, D. J. Bower, *[An equation of state for high pressure-temperature liquids (RTpress) with application to MgSiO$_3$ melt](https://doi.org/10.1016/j.pepi.2018.02.004)*, Physics of the Earth and Planetary Interiors, 278, 59-74, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..278...59W/abstract).

[^cite-mlawer2012]: E. J. Mlawer, V. H. Payne, J.-L. Moncet, J. S. Delamere, M. J. Alvarado, D. C. Tobin, *[Development and recent evaluation of the MT_CKD model of continuum absorption](https://doi.org/10.1098/rsta.2011.0295)*, Philosophical Transactions of the Royal Society A, 370, 2520-2556, 2012.

[^cite-terragni2025]: J. Terragni, I. Gordon, E. Adkins, C. Boulet, A. Campargue, D. Chistikov, A. Finenko, H. Finkenzeller, H. Fleurbaey, R. Hargreaves, R. Hanson, J.-M. Hartmann, A. Klingberg, E. Kohler, A. Koroleva, D. Mondelain, G. Piccioni, S. Stefani, C. Strand, H. Tran, M. Turbet, A. Vigasin, F. Vitali, R. Volkamer, C. Wei, *[Collision induced absorption in HITRAN2024: enhanced and improved data for atmospheric and planetary studies](https://doi.org/10.1016/j.jqsrt.2025.109631)*, Journal of Quantitative Spectroscopy and Radiative Transfer, 347, 109631, 2025.
