# Validation: `src/proteus/outgas/water_layer.py`

## What this page checks

This page checks how `proteus.outgas.water_layer` splits the condensed water of a planet into a liquid ocean and the high-pressure ice below it. [Ocean and high-pressure ice in condensed water](../../Explanations/water_layer.md) explains the model.

Validation here means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. The answers come from closed forms, from the equations that built the water table, and from 2 published figures. If this part of the code is wrong, the helpfile columns `P_ice_top` to `water_state` give ice for a planet that has none, or give no warning for a planet whose ocean freezes from below. No other result of a run depends on these columns.

The unit tests use an excerpt of the PALEOS water table, 1 bar to 25 GPa and 240 to 900 K, in `tests/data/water_layer/`. A nightly test compares the excerpt with the full table.

Each case below has the same layout: why the check exists, what it tests, how we know the right answer, why it matters, the plot, and a box "Test details". Symbols used on this page:

- $T$, $P$: temperature \[K\] and pressure \[Pa or GPa\];
- $\rho$, $s$: density \[kg m$^{-3}$\] and specific entropy \[J kg$^{-1}$ K$^{-1}$\];
- $g$: gravity \[m s$^{-2}$\], and $\log g$ the base-10 logarithm of $g$ in cm s$^{-2}$, as the papers give it;
- $R$: the radius of the rock surface \[m\];
- Earth ocean: here $1.37 \times 10^{21}$ kg of water, the unit of Nakayama et al. (2019)[^cite-nakayama2019].

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/outgas/test_water_layer_validation.py::test_iapws_function_gives_the_check_values_of_the_release` | IAPWS R14-08(2011)[^cite-iapws2011], Table 3 | The function that measures the line of the table; the model does not use it. | 2026-12-26 |
| `tests/outgas/test_water_layer_validation.py::test_vapour_pressure_and_ice_III_give_the_published_values` | Wagner & Pruß (2002)[^cite-wagner2002], Table 13.1; IAPWS R14-08(2011), Table 2 | The vapour pressure and the melting line of ice III in the model. | 2026-12-26 |
| `tests/outgas/test_water_layer_validation.py::test_melting_line_of_the_table_is_the_line_that_built_it` | Haldemann et al. (2020)[^cite-haldemann2020], Eq. 23; IAPWS R14-08(2011) | The melting line read from the nodes of the table. | 2026-12-26 |
| `tests/outgas/test_water_layer_validation.py::test_melting_line_obeys_clapeyron_with_the_table` | Clapeyron equation | Entropy, density and melting line of ice VI against each other. | 2026-12-25 |
| `tests/outgas/test_slow_water_layer.py::test_isentrope_has_the_adiabatic_gradient_of_the_table` | `nabla_ad` column of the PALEOS table | The temperature of the ocean with depth. | 2026-12-25 |
| `tests/outgas/test_water_layer_validation.py::test_shell_of_constant_density_matches_its_closed_form` | Closed form of a spherical shell | Depth and mass of the layer. | 2026-12-24 |
| `tests/outgas/test_water_layer_validation.py::test_water_for_ice_matches_nakayama_2019` | Nakayama et al. (2019), Fig. 1 | Water that brings the first ice below an ocean of constant temperature. | 2026-12-25 |
| `tests/outgas/test_water_layer_validation.py::test_ocean_depth_matches_nixon_2021` | Nixon & Madhusudhan (2021)[^cite-nixon2021], Fig. 10 | Depth of an ocean that warms along the isentrope. | 2026-12-25 |

## The IAPWS function gives the check values of the release

**Why this check exists.** The next case states how far the melting line of the model is from the international standard IAPWS R14-08. A typing error in the equations of the standard would give a wrong difference. This case tests that function. It does not test the melting line of a run, which comes from the PALEOS table above 257 K.

**What it tests.** The function gives the melting pressure of the ices III, V, VI and VII from 251.165 to 715 K. The test evaluates it at the 3 temperatures for which the release prints a check value, 1 for each of the ices V, VI and VII.

**How we know the right answer.** Table 3 of the release gives 479.640 MPa at 265 K, 1356.76 MPa at 320 K and 6308.71 MPa at 550 K.

**Why it matters.** The function is only in the tests. The statement on the difference to the standard, on this page and in the Explanation, depends on it.

The 3 values are the open circles in the plot of the next case.

??? info "Test details"
    - Reference: IAPWS R14-08(2011), Eqs. 3 to 5 and Table 3 (p. 7).
    - Tolerance: relative 1e-5. The equation of ice VI, used at 265 K, misses by more than 1 %.
    - Test id: `tests/outgas/test_water_layer_validation.py::test_iapws_function_gives_the_check_values_of_the_release`
    - Command: `pytest tests/outgas/test_water_layer_validation.py -k iapws`

## The vapour pressure and the melting line of ice III have the published values

**Why this check exists.** The model takes 2 laws from the international standard and not from the PALEOS table. The vapour pressure decides if the sea surface boils. The melting pressure of ice III decides where a very cold ocean ends. Both are typed equations, and a wrong coefficient gives a smooth curve that looks right.

**What it tests.** The vapour pressure of the code at 5 temperatures from 300 to 640 K and at the triple point, 273.16 K. The melting line of the code at 251.165 and 256.164 K, the 2 ends of ice III.

**How we know the right answer.** Table 13.1 of Wagner & Pruß (2002) prints the vapour pressure: 0.003537, 0.93220, 9.9800, 12.345 and 20.265 MPa at 300, 450, 584, 600 and 640 K. At the triple point it is 611.657 Pa. Table 2 of IAPWS R14-08 gives 208.566 MPa where the ices Ih and III meet the liquid, and 350.1 MPa where the ices III and V meet it.

**Why it matters.** With a vapour pressure that is too low, hot vapour counts as an ocean. AGNI uses the same law, so an ocean in balance with its steam counts as liquid in both codes.

The ends of ice III are the open squares in the plot of the next case.

??? info "Test details"
    - Reference: Wagner & Pruß (2002), Eq. 2.5 (p. 398) and Table 13.1 (pp. 486 to 491); IAPWS R14-08(2011), Eq. 2 and Table 2.
    - Tolerance: relative 1.5e-4 for the vapour pressure, the rounding of the table, 1e-5 at the triple point, and 1e-3 for ice III. The vapour pressure 1 K away misses by more than 1 %, and the equation of ice V at 251.165 K by more than 10 %.
    - Test id: `tests/outgas/test_water_layer_validation.py::test_vapour_pressure_and_ice_III_give_the_published_values`
    - Command: `pytest tests/outgas/test_water_layer_validation.py -k vapour`

## The melting line is the line that built the table

**Why this check exists.** Above 257 K the code finds the melting line from the phases of the table nodes. A line drawn through single nodes has steps: it misses the reference by up to 4.3 % for ice VII and by up to 9.5 % for the ices V and VI. A line on the wrong phase boundary, for example between 2 ices, puts the top of the ice at a wrong depth.

**What it tests.** The melting pressure of the code from 258 to 860 K. Above 360 K, where the ice is ice VII, it must be Eq. 23 of Haldemann et al. (2020). From 258 to 350 K, for the ices V and VI, it must agree with IAPWS R14-08.

**How we know the right answer.** PALEOS holds the AQUA equation of state on a finer grid. The authors of AQUA drew the boundary of ice VII with their Eq. 23, so the nodes must give this equation back. For the ices V and VI, AQUA and the standard are 2 different fits to laboratory data.

**Why it matters.** This line decides at which pressure, and so with how much water, the first ice forms.

![Melting pressure of ice III, V, VI and VII against temperature from the code, AQUA Eq. 23, IAPWS R14-08 and 2 laboratory fits, with the relative differences below](../../assets/validation/outgas_water_layer_melting_line.svg#only-light){ width="80%" }
![Melting pressure of ice III, V, VI and VII against temperature from the code, AQUA Eq. 23, IAPWS R14-08 and 2 laboratory fits, with the relative differences below](../../assets/validation/outgas_water_layer_melting_line_dark.svg#only-dark){ width="80%" }

*Melting line of the code against the source equation of the table, the international standard and 2 laboratory fits.*

**How to read the plot.** The upper panel shows the melting pressure in GPa against the temperature in K. The lower panel shows each curve relative to the code, in %. Below 257 K the code uses the IAPWS equation of ice III, so the dashed line is 0 there. The test asserts that AQUA Eq. 23 (dotted) and, below 350 K, IAPWS (dashed) stay in the grey band of 2.5 %. The open circles are the check values of the first case, and the open squares are the ends of ice III from the case before. The curves of Frank et al. (2004)[^cite-frank2004] and Lin et al. (2004)[^cite-lin2004] are fits to laboratory measurements of ice VII and are context.

**Known limit.** For ice VII the standard is up to 11 % higher than the line of the table from 360 to 600 K, and 45 to 52 % higher at 700 K. The test asserts these differences, so a change of the line shows. The 2 laboratory fits lie on both sides of the table at 700 K, and the standard lies above both.

??? info "Test details"
    - Reference: Haldemann et al. (2020), Eq. 23 (p. 4); IAPWS R14-08(2011), Eqs. 3 to 5; context: Frank et al. (2004), Eq. 6, and Lin et al. (2004), Eq. 1.
    - Tolerance: 2.5 % at each temperature against Eq. 23 and 1.2 % root mean square, 360 to 860 K; 2.5 % against IAPWS, 258 to 350 K. Neighbouring pressures of the table differ by 1.5 %. The line through single nodes misses by more than 4 % in both ranges.
    - Test id: `tests/outgas/test_water_layer_validation.py::test_melting_line_of_the_table_is_the_line_that_built_it`
    - Command: `pytest tests/outgas/test_water_layer_validation.py -k that_built_it`

## Entropy, density and melting line agree through the Clapeyron equation

**Why this check exists.** The code reads the entropy of the liquid, the density of the 2 phases and the melting line from different columns and nodes. A shifted column, a node with a mix of 2 phases, or the density of another ice breaks the relation between them.

**What it tests.** The latent heat of ice VI from 280 to 350 K in 2 ways. The first is $T\,(s_\mathrm{liquid} - s_\mathrm{ice})$. The second is $T\,(1/\rho_\mathrm{liquid} - 1/\rho_\mathrm{ice})\,\mathrm{d}P/\mathrm{d}T$ with the slope of the melting line. The slope is that of a smooth curve, a parabola in $\ln T$, through the points of the line. The test carries the entropy and density of the ice to the line from the 3 warmest nodes that hold ice only.

**How we know the right answer.** On a melting line both phases have the same Gibbs energy. The Clapeyron equation follows from this alone, so the 2 values must be equal.

**Why it matters.** The entropy sets how the ocean warms with depth, and the densities set its depth and the thickness of the ice.

![Latent heat of ice VI against the melting temperature from the entropies and from the densities, with the relative difference below](../../assets/validation/outgas_water_layer_latent_heat.svg#only-light){ width="80%" }
![Latent heat of ice VI against the melting temperature from the entropies and from the densities, with the relative difference below](../../assets/validation/outgas_water_layer_latent_heat_dark.svg#only-dark){ width="80%" }

*Latent heat of ice VI from the entropies and from the densities of the table.*

**How to read the plot.** The upper panel shows the latent heat in kJ kg$^{-1}$ against the melting temperature in K. The lower panel shows the difference of the 2 ways in %. The circles must lie in the grey band of 5 %.

**Known limit.** The line itself is straight between its points in $\ln T$ and $\ln P$. The slope of one such piece differs from the smooth curve by up to 25 %, so this case tests the entropies, the densities and the mean slope, and the case before tests the line. Within a few K of the point where ice VI, ice VII and the liquid meet (355 K) the nodes of the coarse AQUA grid mix the phases. The case stops at 350 K.

??? info "Test details"
    - Reference: the Clapeyron equation; both sides come from the PALEOS table.
    - Tolerance: 5 % from 280 to 350 K. With the density of ice Ih the second value changes sign.
    - Test id: `tests/outgas/test_water_layer_validation.py::test_melting_line_obeys_clapeyron_with_the_table`
    - Command: `pytest tests/outgas/test_water_layer_validation.py -k clapeyron`

## The ocean warms with depth as the table says

**Why this check exists.** The code finds the temperature at depth by looking for equal entropy. Near the melting line it continues the liquid past the last pure liquid node. An error in the entropy column or in this extrapolation bends the profile.

**What it tests.** The slope $\mathrm{d}\ln T/\mathrm{d}\ln P$ of 5 isentropes, with 280, 300, 350, 400 and 500 K at 100 bar, from 30 MPa down to the depth where the water is 3 % warmer than its melting temperature. It uses the pressures at which both neighbouring temperature nodes hold liquid only.

**How we know the right answer.** The table has this slope in a column of its own, `nabla_ad`. Zalmoxis integrates this column through a water layer, so both codes must give the same ocean.

**Why it matters.** The warming with depth decides where the ocean meets the melting line. For an ocean of constant temperature the first ice needs 1.5 to 2.5 times less water for a sea surface of 276 to 366 K, and 5.4 times less at 398 K.

![Adiabatic gradient of water against pressure for 5 sea-surface temperatures, from the isentropes of the code and from the nabla_ad column of the table](../../assets/validation/outgas_water_layer_adiabat.svg#only-light){ width="80%" }
![Adiabatic gradient of water against pressure for 5 sea-surface temperatures, from the isentropes of the code and from the nabla_ad column of the table](../../assets/validation/outgas_water_layer_adiabat_dark.svg#only-dark){ width="80%" }

*Slope of the isentropes of the code and the adiabatic gradient of the table.*

**How to read the plot.** The axes show the pressure in GPa and the slope, which has no unit. Lines are the isentropes of the code; circles are the column of the table at the same pressure and temperature. The circles must lie on the lines. The test compares both at each circle, and their means over all circles.

??? info "Test details"
    - Reference: column `nabla_ad` of the PALEOS water table v2.0.0.
    - Tolerance: 5 % at each pressure and 0.5 % on the mean over the compared pressures, for each isentrope.
    - Test id: `tests/outgas/test_slow_water_layer.py::test_isentrope_has_the_adiabatic_gradient_of_the_table`
    - Command: `pytest tests/outgas/test_slow_water_layer.py` (needs the full table, 240 MB)

## A shell of constant density has the mass and depth of its closed form

**Why this check exists.** The code adds up the weight of the water level by level on a sphere. The formula for a flat layer gives 1.6 % too little water at 100 km depth and 14 % too little at 1000 km.

**What it tests.** Depth and mass of water with a constant density of 1100 kg m$^{-3}$ on a rock surface with the radius of the Earth, for depths $D$ from 1 to 1000 km.

**How we know the right answer.** The depth is $P/(\rho g)$ and the mass is $\frac{4}{3} \pi \rho\,((R + D)^3 - R^3)$.

**Why it matters.** The mass above the top of the ice is the ocean, the rest is ice. An error in the shell puts water into the wrong phase.

![Mass of a water layer of constant density against its depth from the code, the closed form and the plane formula, with the relative difference below](../../assets/validation/outgas_water_layer_shell.svg#only-light){ width="80%" }
![Mass of a water layer of constant density against its depth from the code, the closed form and the plane formula, with the relative difference below](../../assets/validation/outgas_water_layer_shell_dark.svg#only-dark){ width="80%" }

*Mass of a water layer of constant density.*

**How to read the plot.** The upper panel shows the mass in kg against the depth in km. The lower panel shows the difference to the closed form in %. The circles of the code must lie on 0; the tolerance is too small to draw. The dashed line is the formula for a flat layer.

??? info "Test details"
    - Reference: volume of a spherical shell and hydrostatic pressure with constant $g$.
    - Tolerance: relative 1e-10 for mass and depth.
    - Test id: `tests/outgas/test_water_layer_validation.py::test_shell_of_constant_density_matches_its_closed_form`
    - Command: `pytest tests/outgas/test_water_layer_validation.py -k closed_form`

## The water for the first ice agrees with Nakayama et al. (2019)

**Why this check exists.** This case tests the parts together: the melting line, the density of the liquid and the shell. A wrong unit of the pressure or a wrong gravity would move the whole curve.

**What it tests.** Nakayama et al. (2019) give the water mass at which ice appears below an ocean of constant temperature on an Earth-mass planet. The test gives the code an ocean of constant temperature too, and compares 22 temperatures from 276 to 398 K.

**How we know the right answer.** The curve is the solid line in Fig. 1 of the paper. It was read twice, from the vector path of the figure and from its pixels; the 2 reads differ by 0.4 % or less.

**Why it matters.** This mass decides if a planet gets the warning. The code does not use a constant temperature in a run; the next case tests the ocean that warms with depth.

![Water mass for the first ice against the temperature of the ocean from Nakayama et al. 2019 and from the code, with the relative difference below](../../assets/validation/outgas_water_layer_nakayama.svg#only-light){ width="80%" }
![Water mass for the first ice against the temperature of the ocean from Nakayama et al. 2019 and from the code, with the relative difference below](../../assets/validation/outgas_water_layer_nakayama_dark.svg#only-dark){ width="80%" }

*Water that brings the first ice below an ocean of constant temperature.*

**How to read the plot.** The upper panel shows the water mass in Earth oceans against the temperature of the ocean in K. The lower panel shows the difference to the paper in %. Circles are the code. Triangles are the code with the melting line of the paper, by Dunaeva et al. (2010)[^cite-dunaeva2010], in place of the line of the table. The grey band is 5 %.

**Known limit.** The code gives 4 to 6 % less water from 390 K. With the melting line of the paper the whole curve agrees to 3 %, so this difference comes mostly from the melting line of ice VII.

??? info "Test details"
    - Reference: Nakayama et al. (2019), Fig. 1 (p. 3), isothermal line; `tests/validation/data/water_layer/nakayama2019_fig1.csv`.
    - Tolerance: 5 % from 276 to 390 K and 6 % to 398 K; 3 % at all temperatures with the melting line of the paper (Eq. 5 and Table 1, p. 4). An ocean on the isentrope needs 1.5 to 2.5 times the water up to 366 K, and 2.5 to 6 times from 372 to 398 K.
    - Test id: `tests/outgas/test_water_layer_validation.py::test_water_for_ice_matches_nakayama_2019`
    - Command: `pytest tests/outgas/test_water_layer_validation.py -k nakayama`

## The depth of the ocean agrees with Nixon & Madhusudhan (2021)

**Why this check exists.** This is the ocean of a run: it warms along the isentrope, and its depth ends at the ice. An ocean of constant temperature is more than 30 % too shallow above 290 K.

**What it tests.** The depth of the ocean below 100 bar of gas, for 3 gravities ($\log g$ of 3.0, 3.4 and 3.8) and 19 temperatures from 276 to 380 K. The test runs the code 2 times: with the melting line of the PALEOS table, as in a run, and with the melting line that the paper cites, by Dunaeva et al. (2010).

**How we know the right answer.** Nixon & Madhusudhan (2021) computed these depths with their own compilation of the equation of state of water. The 3 curves are in the right panel of their Fig. 10. They were read twice, from the vector path and from the pixels; the 2 reads differ by 4.1 % or less.

**Why it matters.** The depth, the mass of the ocean and the start of the ice in the helpfile come from the same calculation. The run with the line of the paper tests the isentrope, the density and the shell. The run with the line of the table shows how much the melting line changes the result.

![Depth of the ocean above high-pressure ice against the temperature at 100 bar for 3 gravities from Nixon and Madhusudhan 2021 and from the code with 2 melting lines, with the relative difference below](../../assets/validation/outgas_water_layer_nixon.svg#only-light){ width="80%" }
![Depth of the ocean above high-pressure ice against the temperature at 100 bar for 3 gravities from Nixon and Madhusudhan 2021 and from the code with 2 melting lines, with the relative difference below](../../assets/validation/outgas_water_layer_nixon_dark.svg#only-dark){ width="80%" }

*Depth of an ocean above high-pressure ice for 3 gravities.*

**How to read the plot.** The upper panel shows the depth in km against the temperature at 100 bar in K. Lines are the paper, with 1 colour for each gravity. Circles are the code. Triangles are the code with the melting line of the paper. The lower panel shows the difference in %. The triangles must lie within 2 % of 0. The circles must lie in the grey band of 10 % up to 350 K.

**Known limit.** Above 350 K the code gives deeper oceans than the paper: 15 % at 360 K, 34 % at 370 K and 52 % at 380 K. With the melting line of the paper the difference is at most 2 %, so it comes mostly from the melting line of ice VII. The isentrope and the melting line cross at a small angle there, so a small change of the line moves the crossing far. The test asserts the difference at 380 K, so a change of the line shows. The [Explanation](../../Explanations/water_layer.md#the-melting-line) gives the effect on the water for the first ice.

??? info "Test details"
    - Reference: Nixon & Madhusudhan (2021), Fig. 10 right (p. 11); `tests/validation/data/water_layer/nixon2021_fig10.csv`.
    - Tolerance: 2 % from 276 to 380 K with the melting line of Dunaeva et al. (2010), which the paper cites in the caption of its Fig. 3 (p. 5). With the line of the table 10 % up to 350 K, and 45 to 60 % at 380 K. An ocean of constant temperature is more than 30 % too shallow above 290 K.
    - Test id: `tests/outgas/test_water_layer_validation.py::test_ocean_depth_matches_nixon_2021`
    - Command: `pytest tests/outgas/test_water_layer_validation.py -k nixon`

[^cite-nakayama2019]: A. Nakayama, T. Kodama, M. Ikoma, Y. Abe, *[Runaway climate cooling of ocean planets in the habitable zone: a consequence of seafloor weathering enhanced by melting of high-pressure ice](https://doi.org/10.1093/mnras/stz1812)*, Monthly Notices of the Royal Astronomical Society, 488, 1580-1596, 2019. [SciX](https://scixplorer.org/abs/2019MNRAS.488.1580N/abstract).
[^cite-dunaeva2010]: A. N. Dunaeva, D. V. Antsyshkin, O. L. Kuskov, *[Phase diagram of H$_2$O: Thermodynamic functions of the phase transitions of high-pressure ices](https://doi.org/10.1134/S0038094610030044)*, Solar System Research, 44, 202-222, 2010. [SciX](https://scixplorer.org/abs/2010SoSyR..44..202D/abstract).
[^cite-nixon2021]: M. C. Nixon, N. Madhusudhan, *[How deep is the ocean? Exploring the phase structure of water-rich sub-Neptunes](https://doi.org/10.1093/mnras/stab1500)*, Monthly Notices of the Royal Astronomical Society, 505, 3414-3432, 2021. [SciX](https://scixplorer.org/abs/2021MNRAS.505.3414N/abstract).
[^cite-haldemann2020]: J. Haldemann, Y. Alibert, C. Mordasini, W. Benz, *[AQUA: a collection of H$_2$O equations of state for planetary models](https://doi.org/10.1051/0004-6361/202038367)*, Astronomy & Astrophysics, 643, A105, 2020. [SciX](https://scixplorer.org/abs/2020A%26A...643A.105H/abstract).
[^cite-iapws2011]: International Association for the Properties of Water and Steam, *[Revised Release on the Pressure along the Melting and Sublimation Curves of Ordinary Water Substance](https://iapws.org/documents/release/MeltSub)*, IAPWS R14-08(2011), 2011.
[^cite-wagner2002]: W. Wagner, A. Pruß, *[The IAPWS Formulation 1995 for the Thermodynamic Properties of Ordinary Water Substance for General and Scientific Use](https://doi.org/10.1063/1.1461829)*, Journal of Physical and Chemical Reference Data, 31, 387-535, 2002. [SciX](https://scixplorer.org/abs/2002JPCRD..31..387W/abstract).
[^cite-frank2004]: M. R. Frank, Y. Fei, J. Hu, *[Constraining the equation of state of fluid H$_2$O to 80 GPa using the melting curve, bulk modulus, and thermal expansivity of Ice VII](https://doi.org/10.1016/j.gca.2003.12.007)*, Geochimica et Cosmochimica Acta, 68, 2781-2790, 2004. [SciX](https://scixplorer.org/abs/2004GeCoA..68.2781F/abstract).
[^cite-lin2004]: J.-F. Lin, B. Militzer, V. V. Struzhkin, E. Gregoryanz, R. J. Hemley, H.-K. Mao, *[High pressure-temperature Raman measurements of H$_2$O melting to 22 GPa and 900 K](https://doi.org/10.1063/1.1784438)*, The Journal of Chemical Physics, 121, 8423-8427, 2004. [SciX](https://scixplorer.org/abs/2004JChPh.121.8423L/abstract).
