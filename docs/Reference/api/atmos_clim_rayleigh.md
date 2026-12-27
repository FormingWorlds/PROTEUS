# `proteus.atmos_clim.rayleigh`

This module computes the Rayleigh scattering coefficients of the gases in bands with zero stellar flux. SOCRATES has scattering data for H$_2$O, H$_2$, CO$_2$, N$_2$, O$_2$, CH$_4$, He and Ar. The other gases get 0. The default spectral file does not contain He and Ar, so these 2 gases do not scatter in AGNI.

For how this part works, see [Scattering of ultraviolet light](../../Explanations/model.md#scattering-of-ultraviolet-light).

When AGNI reads a spectral file, `init_agni_atmos` calls `fill_dark_bands` if Rayleigh scattering is on and `atmos_clim.agni.spectral_file` is unset. The same rule applies on a restart and when the file comes from `atmos_clim.spectral_cache`. The weight uses `star_spec_temp` (K), the effective temperature of the star at the last update of its spectrum. A resumed run reads it from the row and gets the same coefficients as a run in one go. Without this column, in a helpfile of an older run, the resumed run takes the temperature that the star had at the age of that spectrum (`star_spec_age`), and keeps it. The log lists the affected bands in file order, starting at 1.

PROTEUS changes the coefficients in memory. The file `runtime.sf` still shows zero in these bands. If you supply this file as `atmos_clim.agni.spectral_file`, AGNI uses its coefficients as written.

## Limits of the coefficients

The numbers are for the default spectral file with 64 bands.

- The temperature of the black-body weight matters little: between 2600 K and 6500 K the coefficients below 290 nm change by 3 to 5 %.
- One mean coefficient per band changes the light that leaves a thick scattering gas. For a ground at 3500 K and stars of 3300 to 5800 K, the light below 290 nm is 1 to 3 % too small. With 32 bands it is 3 to 11 % too small, and with 256 bands 0.2 % or less. For a star at 2600 K it is 0.3 % too large with 64 bands.
- The published fits of the refractive index start at 350 nm for H$_2$O, 400 nm for O$_2$, 468 nm for N$_2$ and 529 nm for CH$_4$. Below, SOCRATES keeps the index of the first wavelength. The extended fits give coefficients that are larger by 14 % (N$_2$) and 19 % (H$_2$O) at 250 nm, and by 28 % and 63 % at 200 nm.
- The model spectra end at 2.5 µm. Compared with an average weighted by a black body at 3300 K, the coefficients are 4 % too high from there to 40 µm and up to 130 % too high beyond. In the band that holds the end of the spectrum, the error depends on the starlight at the planet, compared with the sunlight at 1 AU: from 18 % too low for much weaker light to 13 % too high for much stronger light. Scattering is weak there: at 2.5 µm, 100 bar of N$_2$ has a scattering optical depth of 0.02.

## Functions

::: proteus.atmos_clim.rayleigh
    options:
      show_source: true
      show_root_heading: true
