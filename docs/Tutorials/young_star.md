# A young star and its planet

This tutorial shows how the light of a star changes while the star is young, and how to read it from the files of a run.
You run a planet around a star of 1 solar mass from an age of 3 Myr on.
Then you list the spectra of the run, add up the light in 3 parts of the spectrum, and draw the result.

The star of this run is 1,300 K cooler at 3 Myr than at 100 Myr, so its light is redder.
[The light of the star](../Explanations/star_light.md) explains how PROTEUS makes the spectrum.

## Prerequisites

- PROTEUS installed with `bash install.sh` (see the [installation guide](../How-to/installation.md)) and its environment active (`conda activate proteus`).
- `FWL_DATA` set to a directory with the evolution tracks and the PHOENIX files of solar composition. Fetch them once:

    ```console
    proteus get stellar
    proteus get phoenix --feh 0.0 --alpha 0.0
    ```

Run the commands from the PROTEUS folder. Run the Python blocks in one Python session, in the order of the steps.

## Step 1: the configuration

The configuration is `input/tutorials/tutorial_young_star.toml`.
The planet, its atmosphere and its chemistry are dummy models, so the run takes about 1 minute.
Its star section is:

```toml
[star]
    module  = "mors"
    mass    = 1.0                    # [M_sun]
    age_ini = 0.003                  # [Gyr]; the age at the start of the run
    [star.mors]
        tracks          = "spada"
        spectrum_source = "phoenix"
        age_now         = 4.567      # [Gyr]; the age at which the star has its spectrum of today
```

The age of the star is `age_ini` plus the time of the run.
The run makes a new spectrum at the first step more than `params.dt.starspec` years after the last one, here 0.1 Gyr.
A new spectrum also comes when the star changes its temperature by more than 50 K or its $\log_{10} g$ by more than 0.1.

## Step 2: run the planet

```console
proteus start --offline -c input/tutorials/tutorial_young_star.toml
```

The output goes to `output/tutorial_young_star/`. The run stops at 0.3 Gyr.

## Step 3: list the spectra

Each spectrum is a file `data/<time>.sflux`, named after the time of the run in years: `884p700.sflux` belongs to 884.7 yr.
The file `-1.sflux` is the spectrum of today, at 1 au.

```python
from pathlib import Path
import numpy as np
import pandas as pd

run = Path('output/tutorial_young_star')
rows = pd.read_csv(run / 'runtime_helpfile.csv', sep=r'\s+')

def time(f):
    """Time of a spectrum file [yr]."""
    return float(f.stem.replace('p', '.'))

files = sorted(run.glob('data/[0-9]*.sflux'), key=time)
print(f'{len(rows)} rows, {len(files)} spectra')

for f in files[::4]:
    now = rows.iloc[(rows['Time'] - time(f)).abs().argmin()]
    print(f"star {now['age_star'] / 1e6:6.1f} Myr, {now['T_star']:.0f} K, {now['R_star'] / 6.957e8:.3f} R_sun")
```

```text
268 rows, 25 spectra
star    3.0 Myr, 4411 K, 1.584 R_sun
star   11.1 Myr, 4480 K, 1.144 R_sun
star   16.1 Myr, 4787 K, 1.068 R_sun
star   21.0 Myr, 5147 K, 1.039 R_sun
star   26.3 Myr, 5581 K, 1.040 R_sun
star   31.0 Myr, 5820 K, 0.977 R_sun
star  240.7 Myr, 5729 K, 0.891 R_sun
```

The loop prints every fourth file; write `files` instead of `files[::4]` to see all 25.

The star first shrinks at nearly the same temperature, and then warms by 1,300 K between 11 and 31 Myr.
Most of the 25 spectra belong to this time.
Then the star cools by 100 K, and the temperature asks for 2 more, at 35 and 39 Myr.
After that the star changes so slowly that only `starspec` asks for the last 2, at 140 and 241 Myr.

## Step 4: add up the light

A spectrum file has 2 columns: the wavelength in nm and the flux in erg s$^{-1}$ cm$^{-2}$ nm$^{-1}$ at the distance of the planet.
The integral over the wavelength is the light that the planet gets, `F_ins`; the factor `1e-3` changes erg s$^{-1}$ cm$^{-2}$ to W m$^{-2}$.

```python
def light(f, edges=(0, 700, 2500, 1e7)):
    """Light between the edges [nm], in W m-2 at the planet."""
    wl, fl = np.loadtxt(f, skiprows=1, unpack=True)
    total = np.append(0, np.cumsum(0.5 * (fl[1:] + fl[:-1]) * np.diff(wl)))
    return np.diff(np.interp(edges, wl, total)) * 1e-3

for f in (files[0], files[4], files[-1]):
    now = rows.iloc[(rows['Time'] - time(f)).abs().argmin()]
    part = light(f)
    share = 100 * part / part.sum()
    print(f"{now['age_star'] / 1e6:5.0f} Myr: {part.sum():6.1f} W m-2, F_ins {now['F_ins']:6.1f}; "
          f"below 0.7 um {share[0]:.1f} %, above 2.5 um {share[2]:.1f} %")
```

```text
    3 Myr: 1161.2 W m-2, F_ins 1161.2; below 0.7 um 24.6 %, above 2.5 um 7.7 %
   11 Myr:  645.0 W m-2, F_ins  645.0; below 0.7 um 25.7 %, above 2.5 um 7.4 %
  241 Myr: 1046.8 W m-2, F_ins 1046.8; below 0.7 um 45.8 %, above 2.5 um 3.8 %
```

At 3 Myr the planet gets more light than at 241 Myr, but only half the share of blue and visible light.
A gas scatters this part best, so the same atmosphere reflects less of the light of the young star.

## Step 5: draw the spectra

```python
import matplotlib.pyplot as plt

for f in (files[0], files[4], files[-1]):
    wl, fl = np.loadtxt(f, skiprows=1, unpack=True)
    plt.loglog(wl, wl * fl * 1e-3, lw=0.5, label=f'{time(f):.3g} yr')
plt.xlim(300, 1e4)
plt.ylim(1, 2e3)
plt.xlabel('Wavelength [nm]')
plt.ylabel('Wavelength times flux [W m$^{-2}$]')
plt.legend()
plt.savefig(run / 'spectra.png')
```

The labels are the times of the run, so add the 3 Myr of `age_ini` to get the age of the star.
The figure below is made from the same run by `tools/make_docs_figures.py`. It shows 4 spectra as means over narrow bands, and the 2 shares of step 4 for each file:

![Spectra of a star of 1 solar mass at 4 ages, and 2 parts of its light against age](../assets/star/young_star_light.avif#only-light){ width="100%" }
![Spectra of a star of 1 solar mass at 4 ages, and 2 parts of its light against age](../assets/star/young_star_light_dark.avif#only-dark){ width="100%" }

*(a) The light of the star at the planet for 4 files of the run. (b) The share of the light below 700 nm (circles) and above 2.5 μm (squares) for each file.*

## What to try next

- Change `mass` to 0.3. The star keeps nearly its temperature while it shrinks, so its colour changes little and its light falls by a factor of 9 between 3 and 100 Myr.
- Give the star an observed spectrum, for example `spectrum_source = "solar"` with `star_name = "sun"`. The files then also hold the light below 300 nm. [Switch and choose a stellar spectrum](../How-to/switch_spectrum.md) lists the sources.
- See the effect on a planet. The dummy atmosphere of this run only reads the total light. An atmosphere with `atmos_clim.module = "agni"` and `rayleigh = true` also reads the colour.

**Where this is checked.** [Light of a star in a run](../Validation/star/star_light.md) checks these files, and [Light of a star at any age](https://proteus-framework.org/MORS/Validation/photosphere.html) in MORS compares the spectra with tracks and with observed stars.
