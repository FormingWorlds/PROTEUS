# The light of the star

This page answers one question: **which light does the planet get from its star at each wavelength, and how does that light change with the age of the star?**

The short answer: PROTEUS starts from the spectrum of the star today. It multiplies the flux at each wavelength by one factor, the flux of the star at the wanted age over its flux today. This factor comes from the evolution track and from the PHOENIX library of model spectra. So a young star has the brightness and also the colour of its own temperature. This holds for every star with an evolution track (`star.module = "mors"`).

**Why it matters.** The Sun at 10 Myr had a surface temperature of about 4,430 K, against 5,840 K today on the same track. Its light was redder. Gas molecules scatter blue light much more than red light, and H$_2$O, CO$_2$ and CH$_4$ absorb mostly in the infrared. A hydrogen atmosphere of 100 bar therefore reflects 28 % of the light of a star of 0.6 solar masses at an age of 10 Myr, and 34 % with the colour of the same star today ([validation case](../Validation/atmos_clim/star_colour.md)). The absorbed light sets how fast a magma ocean cools.

## Terms used on this page

- **Spectrum** $F(\lambda, t)$: the flux of the star per wavelength $\lambda$ at a distance of 1 au (astronomical unit), at the star age $t$, in erg s$^{-1}$ cm$^{-2}$ nm$^{-1}$.
- **Today**: the age `star.mors.age_now`. The star has its known spectrum $F_0(\lambda)$ at that age. The index 0 marks each value of today.
- **Evolution track**: the effective temperature $T$, the radius $R$, the surface gravity $g$ and the total luminosity $L$ of the star against its age, from MORS.
- **PHOENIX**: a library of model spectra $S(\lambda; T, g)$ at the surface of a star, from Husser et al. (2013)[^cite-husser2013].
- **Bands of MORS**: X-ray (below 12.5 nm), EUV1 (12.5 to 32 nm) and EUV2 (32 to 92 nm). EUV means extreme ultraviolet.

## How the spectrum is made

The flux at each age is the flux today times a factor per wavelength, $q$, and times one number for all wavelengths, $k$:

$$F(\lambda, t) = k(t)\, q(\lambda, t)\, F_0(\lambda)$$

The factor $q$ has 4 parts in wavelength. Each part uses the best source for its wavelengths:

| Wavelength | Factor $q$ | Reason |
|---|---|---|
| below 92 nm, Spada track | ratio of the MORS light in the X-ray, EUV1 or EUV2 band | this light comes from the hot outer layers, which weaken as the rotation of the star slows |
| below 92 nm, Baraffe track | $L / L_0$ | these tracks have no X-ray or extreme-ultraviolet light |
| 92 to 300 nm | $L / L_0$ | the library starts at 300 nm, and the code has no better source for this range yet ([limits](#accuracy-and-limits)) |
| 300 nm to 2.5 μm | $(R / R_0)^2\, S(\lambda; T, g) / S(\lambda; T_0, g_0)$ | the light of the visible surface; the library covers it |
| above 2.5 μm | the ratio of 2 black bodies of $T$ and $T_0$, at the median level of the factor from 2.36 to 2.5 μm | the library ends at 2.5 μm |

The last number, $k$, makes the sum over all wavelengths equal to the light of the track, $L / (4 \pi a^2)$ with $a$ = 1 au. For a PHOENIX star of solar composition above 2,300 K with the temperature, radius and gravity of its track, it is about 0.98 to 1.05 on Spada tracks and about 0.97 to 1.09 on Baraffe tracks. For an observed star, or for a star with your own temperature, radius or gravity, it also holds the difference in brightness from the track.

At $t$ = today, $q$ is 1 at every wavelength. An observed star then has exactly its observed colours.

Claire et al. (2012)[^cite-claire2012] use the same idea for the visible surface of the Sun: the present solar spectrum times the ratio of 2 model spectra, there from ATLAS9.

## Between and beyond the library files

The files have steps of 100 K in $T$ (200 K above 7,000 K) and 0.5 in $\log_{10} g$. PROTEUS averages each file in 422 bins from 300 nm to 2.5 μm and interpolates the logarithm of the flux in both directions. Outside 2,300 to 12,000 K it takes the edge of the library times the ratio of 2 black bodies. Outside $\log_{10} g$ of 3.0 to 6.0 it takes the edge.

A star has one composition at all ages, the grid point nearest to `star.mors.phoenix_FeH` and `phoenix_alpha`. The library has files with an alpha enhancement other than 0 for a part of its temperatures and metallicities only. When it has none for the metallicity, or for a temperature of the star on its track, PROTEUS logs a warning and uses the files with an enhancement of 0 at all ages. [Stellar spectra](../Reference/data.md#phoenix-synthetic-spectra) gives the limits.

A second black body belongs to the spectrum of today itself. When its last point with light lies before 1 mm, a black body of the temperature $T_0$ continues it from there to 1 mm, at the median level of the points with light in the last 6 % in wavelength. The header of each file `data/<time>.sflux` of a run names the wavelength where the black body starts.

## Example: the Sun at 10 Myr

On the track of a star of 1 solar mass:

- $R / R_0$ = 1.152, so the surface is 1.33 times larger than today;
- $T / T_0$ = 0.759, so each surface element gives $0.759^4$ = 0.331 times the light;
- the total light is 1.33 × 0.331 = 0.44 times that of today.

The factor is far from 0.44 at most wavelengths. It is 0.19 at 500 nm, 0.53 at 1 μm and 0.91 at 2 μm. The light below 700 nm falls from 47 % to 25 % of all light, and the light above 2.5 μm rises from 3.6 % to 7.6 %.

![Light of a star of 1 solar mass at 10 Myr against the colour of today](../assets/star/star_light_factor.avif#only-light){ width="100%" }
![Light of a star of 1 solar mass at 10 Myr against the colour of today](../assets/star/star_light_factor_dark.avif#only-dark){ width="100%" }

*(a) The light of the star at 10 Myr (solid) and the spectrum of today scaled to the same total (dashed). (b) The flux at 10 Myr over the flux today. One factor for all wavelengths would be the dashed line; the dotted line marks 2.5 μm.*

## Stars of different mass and age

A star of 0.1 to 0.3 solar masses keeps nearly the same temperature while it shrinks, so mostly its brightness changes. A star of 0.8 to 1.2 solar masses is 1,000 to 1,500 K cooler at 10 Myr than at 100 Myr, so its colour changes strongly. The spectral types in the figures belong to the temperature of the track, after Tables 4 and 6 of Pecaut & Mamajek (2013)[^cite-pecaut2013].

![Spectra of stars of 0.1, 0.3 and 0.6 solar masses at 6 ages](../assets/star/star_light_cool.avif#only-light){ width="90%" }
![Spectra of stars of 0.1, 0.3 and 0.6 solar masses at 6 ages](../assets/star/star_light_cool_dark.avif#only-dark){ width="90%" }

![Spectra of stars of 0.8, 1.0 and 1.2 solar masses at 6 ages](../assets/star/star_light_warm.avif#only-light){ width="90%" }
![Spectra of stars of 0.8, 1.0 and 1.2 solar masses at 6 ages](../assets/star/star_light_warm_dark.avif#only-dark){ width="90%" }

*Wavelength times flux at 1 au for 6 ages, from faint (3 Myr) to full colour (4.6 Gyr). The shaded and open bands mark the parts of the table above; L marks the part that follows the total light. A star with `spectrum_source = "phoenix"` has no light below 300 nm.*

A star with an observed spectrum also has the light below 300 nm:

![Spectra of the Sun, Proxima Centauri and HIP 67522 at 6 ages](../assets/star/star_light_observed.avif#only-light){ width="90%" }
![Spectra of the Sun, Proxima Centauri and HIP 67522 at 6 ages](../assets/star/star_light_observed_dark.avif#only-dark){ width="90%" }

*The same for the Sun, for Proxima Centauri (MUSCLES survey) and for the young star HIP 67522. The steps above 10 μm in panel (a) come from the few points of the observed solar file at those wavelengths.*

## When a run makes a new spectrum

The atmosphere module reads the spectrum from a file, and a new file costs time. A run therefore keeps a spectrum and makes a new one at the first step where 1 of these is true:

- the effective temperature changed by more than 50 K since the last spectrum;
- $\log_{10} g$ changed by more than 0.1 since the last spectrum;
- more than `params.dt.starspec` years have passed (default 0.1 Gyr).

The total light does not wait for a new spectrum: `F_ins` follows the track at each new spectrum and after each `params.dt.starinst` years, and AGNI and JANUS scale the spectrum to it. VULCAN does not: it reads the flux of the file as it is. While the star shrinks, the last file can have up to about 30 % more light than the star. With these limits the light that 24 test atmospheres absorb differs by at most 1.0 % of the incoming light from that with a new spectrum at each step. With `starspec` = 0.1 Gyr alone the error is 1.9 to 24 % ([validation case](../Validation/star/photosphere.md#the-update-rule-keeps-the-absorbed-light)).

A star of 1 solar mass gets about 20 new spectra between 3 and 100 Myr. Each one is a file `data/<time>.sflux` ([format and size](../Reference/output.md#stellar-spectrum-files)).

## Accuracy and limits

- **The method itself.** For a PHOENIX star at 10 Myr the result can be compared with the PHOENIX spectrum of the young star. In 6 wide bands from 300 nm to 2.5 μm, each band has the same share of this light within 0.02 percentage points. In 60 narrow bands, the light in each band agrees within 2 % of its value, and within 3 % in the band next to 300 nm. A [test](../Validation/star/photosphere.md#tests) checks both.
- **The light above 2.5 μm.** A star emits $\sigma T^4$ per area in total, and the library has its light from 300 nm to 2.5 μm. The rest is an estimate of the light above 2.5 μm, since these stars have very little light below 300 nm. At 10 Myr the share of the light above 2.5 μm agrees with this estimate within 0.8 percentage points for stars of 0.1 to 1.0 solar masses. The age of the known spectrum matters little: for 1 solar mass, a known spectrum of 10 Myr instead of 4.567 Gyr changes the light above 2.5 μm by up to 1.2 % of its value.
- **The track.** The colour is right for the temperature of the track, but the track can be wrong. Below 5,000 K, 34 members of 3 young star groups (Tables 1 and 9 of Pecaut & Mamajek 2013[^cite-pecaut2013]) are redder in V-K$_s$ than the track gives at their luminosity, by 0.2 to 0.7 mag in the median. 0.2 mag is about 140 K at 4,400 K. Real cool stars are also larger and cooler than their tracks: Spada et al. (2013)[^cite-spada2013] discuss this radius discrepancy.
- **No light below 300 nm for a PHOENIX star.** The file starts at 300 nm. The X-ray and ultraviolet light for the escape modules (`F_xuv`) comes from the track and not from this file.
- **The light from 92 to 300 nm of a young star.** An observed star gets the factor $L / L_0$ here, which is wrong in both directions. Near 300 nm it is most likely too high: the Sun at 10 Myr gets 7.0 W m$^{-2}$ at 1 au from 200 to 300 nm. Its visible surface of 4,430 K alone would give about 0.2 to 0.3 W m$^{-2}$ (the factor at 300 to 310 nm, continued to 200 nm). In the far ultraviolet it is too low, because this light comes from the hot outer layers, which are more active in a young star. At 0.1 Gyr the Lyman-α line (121.6 nm) of the Sun is about 16 times as strong as today (equation 2 and Figure 2 of Claire et al. 2012[^cite-claire2012], whose fit is less certain before 0.6 Gyr), but the factor here is 0.69. The range has only 1.1 % of the light of the Sun at 10 Myr, so the effect on the climate is most likely small. Do not trust it for photochemistry (VULCAN reads this file) or for Lyman-α when the star is much younger than its known spectrum.
- **Hot gas.** The line lists of the default spectral files hold no alkali metals (Na, K) and no H$^-$. These absorb visible and near-infrared light in hot gas, so a hot clear atmosphere can reflect too much light in the model. This holds for an old star and for a young one.
- **The library is needed for each star.** An observed star also needs the PHOENIX files of its composition. An `--offline` run without them stops and names the download command.

## Steps at 300 nm and at 2.5 μm

The parts of the factor come from different sources, so the flux can have a step where 2 parts meet.

- **The step at 300 nm.** The factor changes from $L / L_0$ to the ratio of the library there. For Proxima Centauri at 10 Myr the step is 12 %. For the Sun at 10 Myr the factor falls from 0.42 to about 0.01, because the photosphere at 4,430 K gives very little light below 400 nm. Real young stars have extra ultraviolet light from their active outer layers, so the true value near 300 nm most likely lies between the two. The light from 92 to 300 nm is 1.1 % of all light for the Sun and 1.4 % for HIP 67522. The step has little effect on the climate, but it can matter for the photochemistry of VULCAN.
- **The join at 2.5 μm.** The black body has the median level of the last 6 % in wavelength, and a water band lowers the flux at the end of the files of cool stars. The largest step in the figure below is therefore 19 %, for 0.1 solar masses. A black body from the last point on would have no step, but it would miss about 10 % of the light above 2.5 μm for a star of 0.8 solar masses at 10 Myr.

![Steps at 300 nm and at 2.5 μm at an age of 10 Myr](../assets/star/star_light_joins.avif#only-light){ width="100%" }
![Steps at 300 nm and at 2.5 μm at an age of 10 Myr](../assets/star/star_light_joins_dark.avif#only-dark){ width="100%" }

*(a, c) Flux at 10 Myr over the flux today near 300 nm (dashed line). (b, d) Flux at 10 Myr near 2.5 μm (dashed line) and the black body (dotted). Each title gives the size of the step.*

## Where to go next

- [Switch and choose a stellar spectrum](../How-to/switch_spectrum.md): give the star its spectrum of today.
- [A young star and its planet](../Tutorials/young_star.md): run a star from 3 Myr on and read its spectrum files.
- [Star and orbit configuration](../Reference/config/star_orbit.md), and the functions in [`proteus.star.photosphere`](../Reference/api/star_photosphere.md).

**Where this is checked.** [Light of a star at any age](../Validation/star/photosphere.md) compares the total light, the colours and the update rule with tracks and observations. [Reflected light of a young star](../Validation/atmos_clim/star_colour.md) checks the light that reaches the radiative transfer.

[^cite-husser2013]: T.-O. Husser, S. Wende-von Berg, S. Dreizler, D. Homeier, A. Reiners, T. Barman, P. H. Hauschildt, *[A new extensive library of PHOENIX stellar atmospheres and synthetic spectra](https://doi.org/10.1051/0004-6361/201219058)*, Astronomy & Astrophysics, 553, A6, 2013. [SciX](https://scixplorer.org/abs/2013A%26A...553A...6H/abstract).
[^cite-claire2012]: M. W. Claire, J. Sheets, M. Cohen, I. Ribas, V. S. Meadows, D. C. Catling, *[The evolution of solar flux from 0.1 nm to 160 μm: Quantitative estimates for planetary studies](https://doi.org/10.1088/0004-637x/757/1/95)*, The Astrophysical Journal, 757, 95, 2012. [SciX](https://scixplorer.org/abs/2012ApJ...757...95C/abstract).
[^cite-pecaut2013]: M. J. Pecaut, E. E. Mamajek, *[Intrinsic colors, temperatures, and bolometric corrections of pre-main-sequence stars](https://doi.org/10.1088/0067-0049/208/1/9)*, The Astrophysical Journal Supplement Series, 208, 9, 2013. [SciX](https://scixplorer.org/abs/2013ApJS..208....9P/abstract).
[^cite-spada2013]: F. Spada, P. Demarque, Y.-C. Kim, A. Sills, *[The radius discrepancy in low-mass stars: Single versus binaries](https://doi.org/10.1088/0004-637x/776/2/87)*, The Astrophysical Journal, 776, 87, 2013. [SciX](https://scixplorer.org/abs/2013ApJ...776...87S/abstract).
