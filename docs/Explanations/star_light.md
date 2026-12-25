# The light of the star

This page answers one question: **which light does the planet get from its star at each wavelength, and how does a run keep that light up to date?**

The short answer: MORS makes the spectrum of the star at each age. A young star gets the brightness and also the colour of its own temperature. PROTEUS brings the spectrum to the distance of the planet and writes it to a file for the atmosphere and chemistry modules. It asks MORS for a new spectrum when the star has changed enough. This holds for every star with an evolution track (`star.module = "mors"`).

**Why it matters.** The Sun at 10 Myr had a surface temperature of about 4,430 K, against 5,840 K today on the same track. Its light was redder. Gas molecules scatter blue light much more than red light, and H$_2$O, CO$_2$ and CH$_4$ absorb mostly in the infrared. A hydrogen atmosphere of 100 bar therefore reflects 28 % of the light of a star of 0.6 solar masses at an age of 10 Myr, and 34 % with the colour of the same star today ([validation case](../Validation/atmos_clim/star_colour.md)). The absorbed light sets how fast a magma ocean cools.

## Terms used on this page

- **Spectrum**: the flux of the star per wavelength, in erg s$^{-1}$ cm$^{-2}$ nm$^{-1}$.
- **Today**: the age `star.mors.age_now`. The star has the colours of its known spectrum at that age.
- **Evolution track**: the effective temperature $T$, the radius $R$, the surface gravity $g$ (in cm s$^{-2}$) and the total luminosity $L$ of the star against its age, from MORS.
- **PHOENIX**: a library of model spectra at the surface of a star, from Husser et al. (2013)[^cite-husser2013].

## From the star to the planet

1. **The spectrum of today.** `star.mors.spectrum_source` and `star_name` choose an observed spectrum, or a PHOENIX spectrum for the temperature, radius and gravity of the star. [Switch and choose a stellar spectrum](../How-to/switch_spectrum.md) lists the sources.
2. **The spectrum at each age.** `mors.StarLight` multiplies the flux at each wavelength by the change of the star between today and the wanted age. This factor comes from the track and from the PHOENIX library. A last factor for all wavelengths makes the total equal to the luminosity of the track.
3. **The distance.** PROTEUS multiplies the spectrum at 1 au by $(1\ \mathrm{au} / a)^2$. For an eccentric orbit with eccentricity $e$, the distance is $a\,(1 - e^2)^{1/4}$, which gives the mean flux of the orbit.
4. **The file.** The spectrum goes into `data/<time>.sflux` ([format and size](../Reference/output.md#stellar-spectrum-files)). AGNI, VULCAN and the synthetic observations read it; JANUS gets the same values from memory.

An observed star has the colours of its known spectrum today, but its total is that of the track. For the Sun, each flux is 1.075 times the observed one ([validation case](https://proteus-framework.org/MORS/Validation/photosphere.html#an-observed-star-keeps-its-observed-colours-today)).

[The spectrum of a star at any age](https://proteus-framework.org/MORS/Explanations/spectral_synthesis.html) in the MORS documentation gives the equations, the sources for each part of the spectrum, figures for stars of 0.1 to 1.2 solar masses, and the limits of the method. The method follows Claire et al. (2012)[^cite-claire2012], who use it for the Sun.

## What the colour does to a magma ocean

The figure shows 2 runs of one planet: 0.5 Earth masses at 1 au from a star of 1 solar mass, which starts 10 Myr old. The atmosphere grows from 104 bar, mostly He, CO$_2$, CO and O$_2$, to about 380 bar, mostly H$_2$O. AGNI solves it with Rayleigh scattering. One run gets the spectrum of this page. The other gets the spectrum of the star today up to 2.5 μm, made fainter as a whole, and above 2.5 μm the light of the Sun today. The total light of the star is the same in both runs.

![Melt in the mantle and reflected share of the light against time for 2 colours of the star](../assets/star/star_light_melt.avif#only-light){ width="100%" }
![Melt in the mantle and reflected share of the light against time for 2 colours of the star](../assets/star/star_light_melt_dark.avif#only-dark){ width="100%" }

*(a) Share of the mantle that is melt. (b) Share of the light of the star that the planet reflects. Each small step of the solid line in (b) is a new spectrum.*

The gas scatters less of the redder light back to space, so the planet absorbs more of it and its magma ocean lives longer. The effect grows with time, because the interior gives off less and less heat, so the light of the star counts more:

| Melt in the mantle | Time with the colour of today (Myr) | Time with the colour at its age (Myr) | Ratio |
|---|---|---|---|
| 50 % | 0.482 | 0.488 | 1.01 |
| 25 % | 2.143 | 2.384 | 1.11 |
| 10 % | 3.979 | 4.833 | 1.21 |
| 5 % | 5.619 | 7.727 | 1.38 |
| 4 % | 6.115 | 9.543 | 1.56 |

These numbers hold for this planet and this atmosphere. With a fixed albedo of 10 % in place of the scattering, the same planet has 10 % melt slightly earlier, after 4.02 in place of 4.14 Myr, because redder light is also absorbed higher up.

## When a run makes a new spectrum

The atmosphere module reads the spectrum from a file, and a new file costs time. A run therefore keeps a spectrum and makes a new one at the first step where 1 of these is true:

- the effective temperature changed by more than 50 K since the last spectrum;
- $\log_{10} g$ changed by more than 0.1 since the last spectrum;
- more than `params.dt.starspec` years have passed (default 0.1 Gyr).

The total light does not wait for a new spectrum: `F_ins` follows the track at each new spectrum and after each `params.dt.starinst` years, and AGNI and JANUS scale the spectrum to it. VULCAN does not: it corrects the flux of the file for an orbit that has moved since, but not for a change of the star. While the star shrinks, the last file can have up to about 30 % more light than the star: a change of 0.1 in $\log_{10} g$ is a change of 26 % in its surface. With these limits the light that 24 test atmospheres absorb differs by at most 1.0 % of the incoming light from that with a new spectrum at each step. With `starspec` = 0.1 Gyr alone the error is 1.9 to 24 %, for stars of 0.1 to 1.2 solar masses from 3 or 10 Myr on ([validation case](../Validation/star/star_light.md#the-update-rule-keeps-the-absorbed-light)).

A star of 1 solar mass gets about 20 new spectra between 3 and 100 Myr. Each one is a file `data/<time>.sflux` ([format and size](../Reference/output.md#stellar-spectrum-files)).

The first 2 conditions are `mors.StarLight.outdated`. They follow the visible surface and not the X-ray and extreme-ultraviolet light. With the default `starspec`, the X-ray light of stars of 0.1 to 1.2 solar masses changes by up to a factor of 1.7 between 2 spectra, and of 2.1 for a slow rotator (`rot_pcntle = 5`). The escape modules do not depend on this: they get `F_xuv` from the track whenever `F_ins` is updated. VULCAN reads this light from the file, so a shorter `params.dt.starspec` gives a smaller error there.

## Accuracy and limits

- **The spectrum.** MORS checks the total light, the colours and the light of the young Sun against tracks and observations ([Light of a star at any age](https://proteus-framework.org/MORS/Validation/photosphere.html)). [Its limits](https://proteus-framework.org/MORS/Explanations/spectral_synthesis.html#accuracy-and-limits) hold for each run.
- **Photochemistry with a young star.** From 92 to 300 nm the spectrum follows the total light of the star, because MORS has no better source for this range. Do not trust the result of VULCAN for a star that is much younger than its known spectrum.
- **No light below 300 nm for a PHOENIX star.** The file starts at 300 nm. The X-ray and ultraviolet light for the escape modules (`F_xuv`) comes from the track and not from this file.
- **Hot gas.** The line lists of the default spectral files hold no alkali metals (Na, K) and no H$^-$. These absorb visible and near-infrared light in hot gas, so a hot clear atmosphere can reflect too much light in the model. This holds for an old star and for a young one.
- **The library is needed for each star.** An observed star also needs the PHOENIX files of its composition. An `--offline` run without them stops and names the download command.

## Where to go next

- [Switch and choose a stellar spectrum](../How-to/switch_spectrum.md): give the star its spectrum of today.
- [A young star and its planet](../Tutorials/young_star.md): run a star from 3 Myr on and read its spectrum files.
- [Star and orbit configuration](../Reference/config/star_orbit.md), and the class [`mors.StarLight`](https://proteus-framework.org/MORS/Reference/api/photosphere.html).

**Where this is checked.** [Light of a star in a run](../Validation/star/star_light.md) checks the total light, the light above 2.5 μm, the update rule and a resumed run. [Reflected light of a young star](../Validation/atmos_clim/star_colour.md) checks the light that reaches the radiative transfer.

[^cite-husser2013]: T.-O. Husser, S. Wende-von Berg, S. Dreizler, D. Homeier, A. Reiners, T. Barman, P. H. Hauschildt, *[A new extensive library of PHOENIX stellar atmospheres and synthetic spectra](https://doi.org/10.1051/0004-6361/201219058)*, Astronomy & Astrophysics, 553, A6, 2013. [SciX](https://scixplorer.org/abs/2013A%26A...553A...6H/abstract).
[^cite-claire2012]: M. W. Claire, J. Sheets, M. Cohen, I. Ribas, V. S. Meadows, D. C. Catling, *[The evolution of solar flux from 0.1 nm to 160 μm: Quantitative estimates for planetary studies](https://doi.org/10.1088/0004-637x/757/1/95)*, The Astrophysical Journal, 757, 95, 2012. [SciX](https://scixplorer.org/abs/2012ApJ...757...95C/abstract).
