# `proteus.atmos_clim.rayleigh`

This module computes Rayleigh scattering in bands with zero stellar flux and for gases with no scattering data in SOCRATES. It also corrects the methane coefficient. SOCRATES has scattering data for H$_2$O, H$_2$, CO$_2$, N$_2$, O$_2$, CH$_4$, He and Ar. By default the other gases get 0. The default spectral file does not contain He and Ar, so these 2 gases do not scatter in AGNI.

For how this part works, see [Scattering of ultraviolet light](../../Explanations/model.md#scattering-of-ultraviolet-light) and [Scattering by carbon monoxide and sulphur gases](../../Explanations/model.md#scattering-by-carbon-monoxide-and-sulphur-gases).

When AGNI reads a spectral file, `init_agni_atmos` calls `fill_dark_bands` if Rayleigh scattering is on and `atmos_clim.agni.spectral_file` is unset. The same rule applies on a restart and when the file comes from `atmos_clim.spectral_cache`. The weight uses `star_spec_temp` (K), the effective temperature of the star at the last update of its spectrum. A resumed run reads it from the row and gets the same coefficients as a run in one go. The helpfile of an older run lacks this column; the resumed run then takes the temperature of the star at `star_spec_age`. The log lists the affected bands in file order, starting at 1.

PROTEUS changes the coefficients in memory. The file `runtime.sf` still shows zero in these bands. If you supply this file as `atmos_clim.agni.spectral_file`, AGNI uses its coefficients as written.

## Scattering by the additional gases

With `atmos_clim.agni.scatter_missing_gases = true`, PROTEUS computes the mass scattering coefficient $\kappa$ (m$^2$ kg$^{-1}$) of each gas in the table below that occurs in the spectral file.

- **Weight.** It uses the stellar spectrum where it covers the band and a black body at `star_spec_temp` where the band has no starlight.
- **When.** The calculation runs after each allocation, also when the file comes from the cache.
- **Storage.** The new coefficients exist in memory only: `runtime.sf` holds 0 for the 5 gases and the methane coefficient without the correction.

The calculation has 2 steps: a dispersion fit gives the refractive index, and the index gives $\kappa$.

For vacuum wavelength $\lambda$ (m), write $u=\max(10^6\lambda,0.2)$ for the wavelength in micrometres used in the fit.
The refractive index is $n=1+A/(B-90/u^2)$ at number density $N$ (m$^{-3}$).
The term $90/u^2$ is the square of the light frequency in units of $10^{27}$ Hz$^2$, and $A$ and $B$ have the same unit.
The depolarisation ratio $p$ compares the 2 polarisations of the light that is scattered at right angles. The incident light is polarised perpendicular to the plane of scattering.
With molar mass $M$ (kg mol$^{-1}$) and Avogadro's constant $N_A$ (mol$^{-1}$), Eqs. 2 and 7 of Sneep & Ubachs (2005)[^cite-sneep2005] give

$$
\kappa = \frac{24\pi^3 N_A}{\lambda^4 N^2 M}
\left(\frac{n^2-1}{n^2+2}\right)^2\frac{3+6p}{3-4p}.
$$

| Gas | $A$ | $B$ | $p$ | Source of the dispersion fit |
|---|---:|---:|---:|---|
| CO | 3.64067 | 11124 | 0.00480 | Cuthbertson & Cuthbertson (1920)[^cite-cuthbertson1920], Table II |
| SO$_2$ | 5.728 | 8929 | 0.01850 | Cuthbertson & Cuthbertson (1910a)[^cite-cuthbertson1910a], p. 172 |
| H$_2$S | 4.834 | 7808 | 0.00061 | Same paper, p. 174 |
| NH$_3$ | 2.9658 | 8135.3 | 0.00108 | Cuthbertson & Cuthbertson (1914)[^cite-cuthbertson1914], Table XII |
| S$_2$ | 4.808 | 4600 | 0 | Cuthbertson & Cuthbertson (1910b)[^cite-cuthbertson1910b], p. 168 |

For CO, $N$ is the ideal gas value at 101325 Pa and 273.15 K.
For the other fits, the reference molar volume is 0.0224288 m$^3$ mol$^{-1}$ (Cuthbertson & Cuthbertson (1914), pp. 5 to 6).
Bogaard et al. (1978)[^cite-bogaard1978], Table 1, give $p$ for SO$_2$ and H$_2$S at 514.5 nm.
Bridge & Buckingham (1966)[^cite-bridge1966], Table 1, give $p$ for CO and NH$_3$ at 632.8 nm.
The code holds $p$ constant and assumes that the sulphur vapour is pure, isotropic S$_2$.

For methane the code multiplies each SOCRATES coefficient by $(273.15/293.15)^2 = 0.868$.
Loria (1909)[^cite-loria1909] gives the refractive index at 273.15 K and 760 mm Hg.
SOCRATES uses 293.15 K to infer the number density at the same pressure.
The square follows from the factor $N^{-2}$ in the equation.
The correction does not extend the range of the fit: outside 529 to 658.5 nm, SOCRATES keeps the index of the nearest limit.

## Limits of the coefficients

The numbers are for the default spectral file with 64 bands.

**Bands without starlight.**

- The temperature of the black-body weight matters little: between 2600 K and 6500 K the coefficients below 290 nm change by 3 to 5 %.
- One mean coefficient per band changes the light that leaves a thick scattering gas. For a ground at 3500 K and stars of 3300 to 5800 K, the light below 290 nm is 1 to 3 % too small. With 32 bands it is 3 to 11 % too small, and with 256 bands 0.2 % or less. For a star at 2600 K it is 0.3 % too large with 64 bands.
- The published fits of the refractive index start at 350 nm for H$_2$O, 400 nm for O$_2$, 468 nm for N$_2$ and 529 nm for CH$_4$. Below, SOCRATES keeps the index of the first wavelength. The extended fits give coefficients that are larger by 14 % (N$_2$) and 19 % (H$_2$O) at 250 nm, and by 28 % and 63 % at 200 nm.
- The model spectra end at 2.5 µm. Compared with an average weighted by a black body at 3300 K, the coefficients are 4 % too high from there to 40 µm and up to 130 % too high beyond. In the band that holds the end of the spectrum, the error depends on the starlight at the planet, compared with the sunlight at 1 AU: from 18 % too low for much weaker light to 13 % too high for much stronger light. Scattering is weak there: at 2.5 µm, 100 bar of N$_2$ has a scattering optical depth of 0.02.

**The additional gases.**

- In a band that the stellar spectrum covers only in part, only the covered part counts. PHOENIX spectra start at 300 nm. In the band at 290 to 318 nm the CO coefficient is therefore 5 to 7 % lower than the average over the whole band, for stars of 2500 to 7000 K. SOCRATES weights the rest of the band too, from 0 at the band edge to the first value of the spectrum. With this weight the CO coefficient would be 2 to 4 % higher than it is.
- O$_3$, OCS and HCN are also in the default spectral file and keep the coefficient 0.
- The fits extend visible measurements into the ultraviolet and infrared. Below 200 nm the refractive index stays constant, but the $\lambda^{-4}$ factor still changes.

## Functions

::: proteus.atmos_clim.rayleigh
    options:
      show_source: true
      show_root_heading: true

[^cite-sneep2005]: M. Sneep, W. Ubachs, *[Direct measurement of the Rayleigh scattering cross section in various gases](https://doi.org/10.1016/j.jqsrt.2004.07.025)*, Journal of Quantitative Spectroscopy and Radiative Transfer, 92, 293-310, 2005.

[^cite-bogaard1978]: M. P. Bogaard, A. D. Buckingham, R. K. Pierens, A. H. White, *[Rayleigh scattering depolarization ratio and molecular polarizability anisotropy for gases](https://doi.org/10.1039/F19787403008)*, Journal of the Chemical Society, Faraday Transactions 1, 74, 3008-3015, 1978.

[^cite-bridge1966]: N. J. Bridge, A. D. Buckingham, *[The polarization of laser light scattered by gases](https://doi.org/10.1098/rspa.1966.0244)*, Proceedings of the Royal Society A, 295, 334-349, 1966.

[^cite-loria1909]: S. Loria, *[Über die Dispersion des Lichtes in gasförmigen Kohlenwasserstoffen](https://doi.org/10.1002/andp.19093340809)*, Annalen der Physik, 334, 605-622, 1909.

[^cite-cuthbertson1920]: C. Cuthbertson, M. Cuthbertson, *[On the refraction and dispersion of carbon dioxide, carbon monoxide, and methane](https://doi.org/10.1098/rspa.1920.0020)*, Proceedings of the Royal Society A, 97, 152-159, 1920.

[^cite-cuthbertson1910a]: C. Cuthbertson, M. Cuthbertson, *[On the refraction and dispersion of sulphur dioxide and hydrogen sulphide, and their relation to those of their constituents](https://doi.org/10.1098/rspa.1910.0003)*, Proceedings of the Royal Society A, 83, 171-176, 1910.

[^cite-cuthbertson1910b]: C. Cuthbertson, M. Cuthbertson, *[On the refraction and dispersion of air, oxygen, nitrogen, and hydrogen, and their relations](https://doi.org/10.1098/rspa.1910.0002)*, Proceedings of the Royal Society A, 83, 151-171, 1910.

[^cite-cuthbertson1914]: C. Cuthbertson, M. Cuthbertson, *[On the refraction and dispersion of the halogens, halogen acids, ozone, steam, oxides of nitrogen and ammonia](https://doi.org/10.1098/rsta.1914.0001)*, Philosophical Transactions of the Royal Society A, 213, 1-26, 1914.
