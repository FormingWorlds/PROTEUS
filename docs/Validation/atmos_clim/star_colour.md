# Reflected light of a young star

## What this page checks

This page checks that the light of a young star reaches the radiative transfer of AGNI with the right colour. Validation means that a test compares the result of the code with a known right answer. Here the test compares the light that 4 atmospheres reflect under the spectrum of PROTEUS with the light that they reflect under a library spectrum of the young star itself. The reflected share is a good probe: gas molecules scatter blue light much more than red light, so a wrong colour of the star changes the share at once. If this step is wrong, an atmosphere of a young planet absorbs too little or too much light, and the planet cools at the wrong rate.

[The light of the star](../../Explanations/star_light.md) explains the spectrum, and [Light of a star at any age](../star/photosphere.md) checks the spectrum itself.

## Source under test

`StarLight` in `src/proteus/star/photosphere.py`, through the spectrum file of the stellar step and `src/proteus/atmos_clim/agni.py`

## Tests

| Test | Reference | What it checks |
|---|---|---|
| `test_slow_star_colour_reflection::test_an_atmosphere_reflects_the_light_of_a_young_star` | the same columns under the light of the nearest PHOENIX file, 3,700 K | reflected share of the light for 4 gas mixtures (0.015 of the light) |

## Reflected share of 4 atmospheres under a star of 10 Myr

**Why this check exists.** Each part of the chain can be right alone while the coupled result is wrong: the atmosphere module can read the wrong file, or drop a part of the spectrum. The test fails when AGNI receives the colour of the star of today instead of that of the young star.

**What it tests.** The star has 0.6 solar masses. Its track gives 3,698 K at 10 Myr and 3,970 K today. The stellar step writes both spectra. AGNI then does the radiative transfer of 4 fixed atmospheres of 100 bar over a surface of 1,700 K, with Rayleigh scattering. Their main gases are H$_2$, H$_2$O, CO$_2$, and a mixture of CH$_4$, H$_2$ and He. The reflected share is the upward over the downward starlight at the top of the atmosphere.

**How we know the right answer.** The reference uses the same 4 columns under the light of one file of the PHOENIX library: 3,700 K and $\log_{10} g$ = 4.0, with $g$ the surface gravity of the star in cm s$^{-2}$. It is the nearest file to the star, which has 3,698 K and $\log_{10} g$ = 4.2497 on its track. This file is a model of the young star itself, without any scaling from today.

**Why it matters.** The reflected share is the albedo that the planet gets from its own atmosphere when `atmos_clim.rayleigh = true`.

![Reflected share of the light for 4 atmospheres and 2 ages of the star](../../assets/validation/atmos_clim_star_colour_reflection.svg#only-light){ width="80%" }
![Reflected share of the light for 4 atmospheres and 2 ages of the star](../../assets/validation/atmos_clim_star_colour_reflection_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis names the main gas and the y-axis is the reflected share of the light. The open squares are the reference, with bars of 0.015, the tolerance. The circles are the model star at 10 Myr. The crosses are the model star today. A pass means that each circle lies within its bar and below its cross. For the H$_2$ atmosphere the cross must be more than 0.05 higher.

??? info "Test details"
    - Reference: AGNI with the PHOENIX file `LTE_T03700_logg4.00` and a black body above 2.5 μm; the stored values are in the test module.
    - Tolerance: absolute 0.015 of the light; the choice of the nearest file, instead of the star between 2 files, is worth up to 0.010.
    - Test id: `tests/atmos_clim/test_slow_star_colour_reflection.py::test_an_atmosphere_reflects_the_light_of_a_young_star`
    - Command: `pytest -m reference_pinned tests/atmos_clim/test_slow_star_colour_reflection.py --validation-plots`

## Last verified
2026-12-23
