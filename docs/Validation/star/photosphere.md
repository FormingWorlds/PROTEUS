# Light of a star at any age

## What this page checks

This page checks the spectrum that a star with an evolution track gives to the planet at each age, from `src/proteus/star/photosphere.py`. The code multiplies the spectrum of the star today by the change of its visible surface, and makes the total equal to the luminosity of the track. Validation means that a test runs the code on real PHOENIX spectra and real evolution tracks, and compares the result with a known right answer: the track itself, published colours of young stars, or published spectra of the young Sun. If this part is wrong, a planet of a young star gets light of the wrong colour or the wrong amount, and its atmosphere absorbs a wrong share of it. Each case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends each case.

[The light of the star](../../Explanations/star_light.md) explains how the spectrum is made.

## Source under test

`StarLight` in `src/proteus/star/photosphere.py`, called as in a run: `init_star`, then the stellar step of the main loop, which writes the file `data/<time>.sflux`

## Tests

| Test | Reference | What it checks |
|---|---|---|
| `test_the_light_in_the_file_is_the_luminosity_of_the_track` | luminosity of the track, $L / (4 \pi a^2)$ | total light of 5 stars at 6 ages (rel=1e-6) |
| `test_a_phoenix_star_at_10_myr_has_the_library_spectrum_of_that_age` | PHOENIX spectrum of the young star | share of the light from 300 nm to 2.5 μm of 6 stars in 6 wide bands (0.0002 of that light); light in 60 narrow bands (rel=0.02, first band 0.035) |
| `test_a_star_of_10_myr_has_the_colour_of_real_young_stars` | Pecaut & Mamajek (2013)[^cite-pecaut2013], Table 6 | V-K$_s$ of 6 stars at 10 Myr (0.10 mag) |
| `test_a_star_of_100_myr_has_the_colours_of_the_pleiades` | Kamai et al. (2014)[^cite-kamai2014], Table 2; colours of the Sun | B-V and V-K$_s$ of 4 stars at 100 Myr and of the Sun (0.10 mag) |
| `test_the_young_sun_agrees_with_claire_et_al` | Claire et al. (2012)[^cite-claire2012] | flux of the young Sun over the flux today in 11 bands (rel=0.02) |
| `test_the_light_above_2500_nm_is_that_of_the_star_at_every_orbit` | energy balance of the PHOENIX spectrum; black body; observed solar spectrum | share of the light above 2.5 μm (0.005 of all light) |
| `test_the_spectrum_today_is_the_observed_one_times_one_number` | observed solar spectrum | each wavelength of an observed star today (rel=1e-12) |
| `test_the_update_rule_keeps_the_absorbed_light` | a new spectrum at each step | error of the light that 24 atmospheres absorb (0.015 of the incoming light) |

## The file holds the light of the track

**Why this check exists.** The spectrum is put together from parts with different sources. A wrong unit or a wrong distance gives a planet the wrong amount of energy.

**What it tests.** The test sums the flux $F(\lambda)$ in the spectrum file over all wavelengths for 5 stars at 6 ages from 5 Myr to 4.567 Gyr. The star of 0.2 solar masses has a Baraffe track, and those of 0.1, 0.6, 1.0 and 1.2 solar masses have Spada tracks. The sum must be $L / (4 \pi a^2)$, with $L$ the luminosity of the track and $a$ = 1 au. `F_ins` in the same helpfile row must have the same value.

**How we know the right answer.** This is energy conservation: the light through a sphere around the star is its luminosity. The test reads $L$ from the track and not from the spectrum code.

**Why it matters.** The total sets the energy that reaches the planet, and VULCAN and the eclipse depth read the absolute flux in the file.

![Total light in the spectrum file against age for 5 stars](../../assets/validation/star_photosphere_total_light.svg#only-light){ width="80%" }
![Total light in the spectrum file against age for 5 stars](../../assets/validation/star_photosphere_total_light_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the age of the star in Myr and the y-axis the light at 1 au in W m$^{-2}$, both on log scales. Each line is the luminosity of a track over $4 \pi a^2$. The circles are the sums over the spectrum files, which the test asserts. A pass means that each circle lies on its line. The tolerance of 1e-6 is too small to see.

**Known limit.** The code scales each spectrum to the luminosity of the track, so a spectrum with a missing band also passes this test. The colours and the light above 2.5 μm below test how the light is spread over the wavelengths.

??? info "Test details"
    - Reference: luminosity of the evolution track, Spada et al. (2013)[^cite-spada2013] or Baraffe et al. (2015)[^cite-baraffe2015], an analytical identity.
    - Tolerance: relative 1e-6 on the sum and on `F_ins`.
    - Test id: `tests/star/test_slow_photosphere_validation.py::test_the_light_in_the_file_is_the_luminosity_of_the_track`
    - Command: `pytest -m reference_pinned tests/star/test_slow_photosphere_validation.py --validation-plots`

## Colour of stars of 10 Myr

**Why this check exists.** A young star is cooler than the same star today, so its light is redder. If the code only makes the star of today brighter or fainter, the total is right but the colour is wrong.

**What it tests.** The colour V-K$_s$ is the brightness in green light (V, 550 nm) minus that in the near infrared (K$_s$, 2.16 μm), in magnitudes; a larger value means a redder star. The test computes it from the spectrum file of 6 stars of 0.1 to 1.2 solar masses at 10 Myr. It compares it with the published colour at the effective temperature of the track. The colour of the same stars today must miss the published value by more than 0.2 mag, so the test can tell a young star from an old one.

**How we know the right answer.** Pecaut & Mamajek (2013)[^cite-pecaut2013] measured the colours of stars of 5 to 30 Myr. The zero point of the colour scale comes from the observed V-K$_s$ of the Sun, 1.560 mag in Casagrande et al. (2012)[^cite-casagrande2012].

**Why it matters.** The colour decides which share of the light an atmosphere scatters back to space and which share it absorbs.

![V-Ks colour of 6 stars at 10 Myr against effective temperature](../../assets/validation/star_photosphere_colour_10_myr.svg#only-light){ width="80%" }
![V-Ks colour of 6 stars at 10 Myr against effective temperature](../../assets/validation/star_photosphere_colour_10_myr_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the effective temperature of the track at 10 Myr and the y-axis the colour V-K$_s$. The line is the published sequence, with bars of 0.10 mag at the 6 stars, the tolerance of the test. The circles are the model at 10 Myr; the largest difference is 0.05 mag. The crosses are the same 6 stars today; they lie 0.28 to 1.48 mag below the line. A pass means that each circle lies within its bar and no cross within 0.2 mag of the line.

**Known limit.** The comparison is at the temperature of the track. At the measured luminosity instead, members of young groups below 5,000 K are 0.2 to 0.7 mag redder than track and spectrum together, because the tracks of cool young stars are too hot. [The light of the star](../../Explanations/star_light.md#accuracy-and-limits) gives this limit.

??? info "Test details"
    - Reference: Pecaut & Mamajek (2013), Table 6, in `tests/validation/data/star_light/pecaut_mamajek_2013_table6.csv`.
    - Tolerance: absolute 0.10 mag; more than 0.2 mag for the star of today.
    - Test id: `tests/star/test_slow_photosphere_validation.py::test_a_star_of_10_myr_has_the_colour_of_real_young_stars`
    - Command: `pytest -m reference_pinned tests/star/test_slow_photosphere_validation.py --validation-plots`

## Colours of the Pleiades and of the Sun

**Why this check exists.** At 100 Myr a star of 0.6 to 1.2 solar masses has nearly the temperature of today. The spectrum must then give both the right brightness and the right colour: the test reads the colour of the cluster at the brightness V of the model star.

**What it tests.** The test places the model star of 100 Myr at the distance of the Pleiades cluster from Melis et al. (2014)[^cite-melis2014], 136.2 pc, and dims its V by the dust in front of the cluster. It reads the colours of the cluster at this V and removes the reddening by the dust, 0.04 mag in B-V. The colours B-V (blue minus green) and V-K$_s$ of the model must agree with them. The star of 1 solar mass at 4.567 Gyr must have the observed colours of the Sun.

**How we know the right answer.** Kamai et al. (2014)[^cite-kamai2014] give the sequence of single stars of the Pleiades. The observed colours of the Sun are B-V = 0.653 from Ramírez et al. (2012)[^cite-ramirez2012] and V-K$_s$ = 1.560 from Casagrande et al. (2012).

**Why it matters.** The cluster checks track and spectrum together with real stars of one age, without a temperature scale between them.

![B-V and V-K of 4 stars at 100 Myr against the Pleiades](../../assets/validation/star_photosphere_pleiades.svg#only-light){ width="100%" }
![B-V and V-K of 4 stars at 100 Myr against the Pleiades](../../assets/validation/star_photosphere_pleiades_dark.svg#only-dark){ width="100%" }

**How to read the plot.** The x-axis is the brightness V, bright stars on the left. The left panel has B-V and the right panel V-K$_s$, with the axis label V-K. The lines are the Pleiades without reddening, with bars of 0.10 mag, the tolerance. The circles are the model stars of 0.6, 0.8, 1.0 and 1.2 solar masses, from right to left. A pass means that each circle lies within its bar. The largest difference is 0.034 mag.

![V-Ks colour of 6 stars against age with published colours](../../assets/validation/star_photosphere_colour_over_age.svg#only-light){ width="80%" }
![V-Ks colour of 6 stars against age with published colours](../../assets/validation/star_photosphere_colour_over_age_dark.svg#only-dark){ width="80%" }

**How to read the plot.** This plot puts both colour checks on one axis of age (context). Each solid line is V-K$_s$ of a star in the model, and the dotted line of the same hue is its colour today. The open circles at 10 Myr are the colours of Pecaut & Mamajek (2013), and the open squares at 100 Myr those of the Pleiades. The dotted line is also the colour that the star would have at every age if only its brightness changed.

**Known limit.** The observed colours of the Sun also set the zero points of all model colours on this page. The comparison with the Sun therefore tests only the shape of the model spectrum against the observed solar spectrum. The colours of the Pleiades are independent data, so an error in the zero points would show there.

??? info "Test details"
    - Reference: Kamai et al. (2014), Table 2, in `tests/validation/data/star_light/kamai_2014_table2.csv`; Melis et al. (2014) for the distance; Ramírez et al. (2012) and Casagrande et al. (2012) for the Sun.
    - Tolerance: absolute 0.10 mag.
    - Test id: `tests/star/test_slow_photosphere_validation.py::test_a_star_of_100_myr_has_the_colours_of_the_pleiades`
    - Command: `pytest -m reference_pinned tests/star/test_slow_photosphere_validation.py --validation-plots`

## The young Sun against published spectra

**Why this check exists.** The two colours above are wide averages. An error in the ratio of 2 library spectra in one part of the range, such as swapped files or a wrong interpolation, can hide in them.

**What it tests.** The test divides the light of the Sun 3.8, 1.8 and 0.6 Gyr ago by the light today, in 11 bands from 300 to 2,390 nm. The start is the solar spectrum `SunModern`.

**How we know the right answer.** Claire et al. (2012) published spectra of the Sun at these ages. They use ATLAS9 model atmospheres instead of PHOENIX and the solar track of Bahcall et al. (2001)[^cite-bahcall2001] instead of Spada et al. (2013), so the two results are independent.

**Why it matters.** The Sun is the star for which the change of the spectrum was studied in most detail.

![Flux of the Sun at 3 ages over the flux today against wavelength](../../assets/validation/star_photosphere_young_sun.svg#only-light){ width="80%" }
![Flux of the Sun at 3 ages over the flux today against wavelength](../../assets/validation/star_photosphere_young_sun_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the wavelength in nm and the y-axis the flux over the flux today. The lines are the published spectra and the circles the model, with bars of 2 % of the model. The test allows 2 % of the published value, so a pass means that each bar meets its line, or misses it by less than 0.1 %. The Sun of 3.8 Gyr ago is fainter at each wavelength, and more so in blue light.

**Known limit.** The Sun of 0.6 Gyr ago has nearly the colour of today, so one factor for all wavelengths would also pass at that age. The Sun of 3.8 Gyr ago has another colour: the published ratio changes by 0.10 from blue to infrared light, and the test requires that this published change is more than 0.05.

??? info "Test details"
    - Reference: Claire et al. (2012), spectra `SunModern`, `Sun0.6Ga`, `Sun1.8Ga` and `Sun3.8Ga` in `FWL_DATA`.
    - Tolerance: relative 0.02 in each of 11 bands.
    - Test id: `tests/star/test_slow_photosphere_validation.py::test_the_young_sun_agrees_with_claire_et_al`
    - Command: `pytest -m reference_pinned tests/star/test_slow_photosphere_validation.py --validation-plots`

## Light above 2.5 μm

**Why this check exists.** The PHOENIX files end at 2.5 μm. The code continues them to 1 mm. Without that part, the spectral file of the atmosphere module has to add its own light there, and it does not know the temperature of the star.

**What it tests.** The test measures the share of the light above 2.5 μm, in % of all light:

- for 1 solar mass it must be 7.6 % at 10 Myr and 3.6 % today, each within 0.5 percentage points;
- at each age it must agree within 1 percentage point with a black body of the temperature of the track;
- at 3.16 au it must be the same as at 1 au, with 1/10 of the total light;
- for 0.1 and 0.8 solar masses at 10 Myr it must agree within 0.5 percentage points with the energy balance of the PHOENIX spectrum, 14.8 % and 9.9 %.

**How we know the right answer.** The observed solar spectrum has 3.2 % of its light above 2.5 μm. For a cool star the energy balance gives the answer: a surface of the temperature $T$ emits $\sigma T^4$ in total, and the PHOENIX file has the part from 300 nm to 2.5 μm. The rest is the light outside that range. Nearly all of it is above 2.5 μm: a black body has at most 0.2 % of its light below 300 nm for these 2 stars. This check does not use the continuation of the code.

**Why it matters.** H$_2$O and CO$_2$ absorb nearly all light above 2.5 μm, high in the atmosphere.

![Share of the light above 2.5 micrometres against age](../../assets/validation/star_photosphere_light_above_2500_nm.svg#only-light){ width="80%" }
![Share of the light above 2.5 micrometres against age](../../assets/validation/star_photosphere_light_above_2500_nm_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the age of the star in Myr and the y-axis the share of its light above 2.5 μm in %, for 1 solar mass. The line is a black body of the temperature of the track. The open circles are the spectrum files at 1 au and the crosses those at 3.16 au. A pass means that each cross lies in its circle and each circle within 1 percentage point of the line. The plot does not show the stars of 0.1 and 0.8 solar masses.

??? info "Test details"
    - Reference: $1 - \int S\,d\lambda / (\sigma T^4)$ of the PHOENIX spectrum below 2.5 μm; black body at the temperature of the track; 3.2 % in the observed solar spectrum `sun`.
    - Tolerance: absolute 0.005 of all light on 0.076, 0.036 and the energy balance; absolute 0.0005 on the 2 stored values of the energy balance; absolute 0.01 against the black body; relative 1e-6 between the orbits.
    - Test id: `tests/star/test_slow_photosphere_validation.py::test_the_light_above_2500_nm_is_that_of_the_star_at_every_orbit`
    - Command: `pytest -m reference_pinned tests/star/test_slow_photosphere_validation.py --validation-plots`

## An observed star keeps its observed colours today

**Why this check exists.** The code multiplies an observed spectrum by a factor from the library. At the age of today that factor must be 1 at each wavelength, or the model would change the observation.

**What it tests.** The test divides the spectrum of the Sun at `age_now` by the observed solar spectrum. The ratio must be one number for all wavelengths, and that number must be 1.075.

**How we know the right answer.** The first part follows from the definition of the factor. The number is the luminosity of the track at 4.567 Gyr, 1.08 solar luminosities, over the total of the observed spectrum.

**Why it matters.** A user who gives the spectrum of a real star expects its colours in the run.

![Flux of the Sun in the run over the observed flux against wavelength](../../assets/validation/star_photosphere_sun_today.svg#only-light){ width="80%" }
![Flux of the Sun in the run over the observed flux against wavelength](../../assets/validation/star_photosphere_sun_today_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the wavelength and the y-axis the flux in the run over the observed flux. The points are a sample of the wavelengths of the file. The dashed line is 1, the observed level (context). A pass means that all points have the same height, 1.075.

??? info "Test details"
    - Reference: observed solar spectrum `sun` in `FWL_DATA`.
    - Tolerance: relative 1e-12 between the wavelengths; absolute 0.005 on 1.075.
    - Test id: `tests/star/test_slow_photosphere_validation.py::test_the_spectrum_today_is_the_observed_one_times_one_number`
    - Command: `pytest -m reference_pinned tests/star/test_slow_photosphere_validation.py --validation-plots`

## The update rule keeps the absorbed light

**Why this check exists.** A run does not make a new spectrum at each step. If it waits too long while the star changes, the atmosphere absorbs light of an old colour.

**What it tests.** Stars of 0.1, 0.4, 0.8 and 1.2 solar masses evolve from 3 and from 10 Myr to 1 Gyr. At each of about 100 ages the test takes the spectrum of the last update and a new one. It computes the light that 24 planets absorb with each. The planets are clear atmospheres of 4 gas mixtures at 10, 100 and 1,000 bar with surfaces at 300 and 1,700 K. The largest difference can be 1.5 % of the incoming light, and each star must get 10 to 60 updates (the plot does not show their number). An update each 0.1 Gyr alone must exceed this limit for each star.

**How we know the right answer.** The new spectrum at each age is the reference. The reflected share of each planet in each spectral band comes from AGNI with Rayleigh scattering, stored in `reflected_share.npz`.

**Why it matters.** The rule decides how many spectra a run makes, so it sets the balance between run time and accuracy.

![Largest error of the absorbed light against stellar mass](../../assets/validation/star_photosphere_update_rule.svg#only-light){ width="80%" }
![Largest error of the absorbed light against stellar mass](../../assets/validation/star_photosphere_update_rule_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the mass of the star in solar masses and the y-axis the largest error over all planets and ages, in % of the incoming light, on a log scale. The circles are the rule of the code: a new spectrum after a change of more than 50 K in effective temperature or of more than 0.1 in $\log_{10} g$, or after 0.1 Gyr. The crosses are an update each 0.1 Gyr alone. The dotted line is the limit of the test. A pass means that no circle lies above it and all crosses do. The circles lie at 0.6 to 1.0 % and the crosses at 1.9 to 24 %.

??? info "Test details"
    - Reference: the same calculation with a new spectrum at each age; reflected shares in `tests/validation/data/star_light/reflected_share.npz`.
    - Tolerance: 0.015 of the light at the top of the atmosphere; 10 to 60 updates per star.
    - Test id: `tests/star/test_slow_photosphere_validation.py::test_the_update_rule_keeps_the_absorbed_light`
    - Command: `pytest -m reference_pinned tests/star/test_slow_photosphere_validation.py --validation-plots`

## Last verified
2026-12-23

[^cite-baraffe2015]: I. Baraffe, D. Homeier, F. Allard, G. Chabrier, *[New evolutionary models for pre-main sequence and main sequence low-mass stars down to the hydrogen-burning limit](https://doi.org/10.1051/0004-6361/201425481)*, Astronomy & Astrophysics, 577, A42, 2015. [SciX](https://scixplorer.org/abs/2015A%26A...577A..42B/abstract).
[^cite-spada2013]: F. Spada, P. Demarque, Y.-C. Kim, A. Sills, *[The radius discrepancy in low-mass stars: Single versus binaries](https://doi.org/10.1088/0004-637x/776/2/87)*, The Astrophysical Journal, 776, 87, 2013. [SciX](https://scixplorer.org/abs/2013ApJ...776...87S/abstract).
[^cite-pecaut2013]: M. J. Pecaut, E. E. Mamajek, *[Intrinsic colors, temperatures, and bolometric corrections of pre-main-sequence stars](https://doi.org/10.1088/0067-0049/208/1/9)*, The Astrophysical Journal Supplement Series, 208, 9, 2013. [SciX](https://scixplorer.org/abs/2013ApJS..208....9P/abstract).
[^cite-casagrande2012]: L. Casagrande, I. Ramírez, J. Meléndez, M. Asplund, *[The infrared colors of the Sun](https://doi.org/10.1088/0004-637x/761/1/16)*, The Astrophysical Journal, 761, 16, 2012. [SciX](https://scixplorer.org/abs/2012ApJ...761...16C/abstract).
[^cite-kamai2014]: B. L. Kamai, F. J. Vrba, J. R. Stauffer, K. G. Stassun, *[New BVI$_C$ photometry of low-mass Pleiades stars: Exploring the effects of rotation on broadband colors](https://doi.org/10.1088/0004-6256/148/2/30)*, The Astronomical Journal, 148, 30, 2014. [SciX](https://scixplorer.org/abs/2014AJ....148...30K/abstract).
[^cite-melis2014]: C. Melis, M. J. Reid, A. J. Mioduszewski, J. R. Stauffer, G. C. Bower, *[A VLBI resolution of the Pleiades distance controversy](https://doi.org/10.1126/science.1256101)*, Science, 345, 1029-1032, 2014. [SciX](https://scixplorer.org/abs/2014Sci...345.1029M/abstract).
[^cite-ramirez2012]: I. Ramírez, R. Michel, R. Sefako, M. Tucci Maia, W. J. Schuster, F. van Wyk, J. Meléndez, L. Casagrande, B. V. Castilho, *[The UBV(RI)$_C$ colors of the Sun](https://doi.org/10.1088/0004-637x/752/1/5)*, The Astrophysical Journal, 752, 5, 2012. [SciX](https://scixplorer.org/abs/2012ApJ...752....5R/abstract).
[^cite-claire2012]: M. W. Claire, J. Sheets, M. Cohen, I. Ribas, V. S. Meadows, D. C. Catling, *[The evolution of solar flux from 0.1 nm to 160 μm: Quantitative estimates for planetary studies](https://doi.org/10.1088/0004-637x/757/1/95)*, The Astrophysical Journal, 757, 95, 2012. [SciX](https://scixplorer.org/abs/2012ApJ...757...95C/abstract).
[^cite-bahcall2001]: J. N. Bahcall, M. H. Pinsonneault, S. Basu, *[Solar models: Current epoch and time dependences, neutrinos, and helioseismological properties](https://doi.org/10.1086/321493)*, The Astrophysical Journal, 555, 990-1012, 2001. [SciX](https://scixplorer.org/abs/2001ApJ...555..990B/abstract).
