# Validation: `src/proteus/interior_chem/eos_deng.py`

## What this page checks

Oxidation changes the volume of molten rock. The change in volume determines how pressure affects the iron ratio at a given oxygen fugacity.
The tests compare two equations of state for the melt with data from Deng et al. (2020)[^cite-deng2020] and check the pressure integral for metallic iron.
The default for `planet.interior_chem.redox_dV_eos` is `keane_table`. The alternative is `deng2020`.
The comparison date for the Keane and Komabayashi tests is 2026-10-23 unless the table gives a separate date.

| Test id | Reference | Source page | Scope |
|---|---|---|---|
| `tests/interior_chem/test_eos_deng.py::test_oxidation_integral_reproduces_the_deng_values_of_zhang_2024` | Zhang et al. (2024)[^cite-zhang2024], Sci. Adv. 10, eadp1752 | Supplementary Fig. S5 (Deng 12.5 mol% FeO* values), Table S1 (P, T) | The `deng2020` oxidation integral at 38, 43 and 71 GPa within 3% of the values read from the figure. Guard: dropping the factor 1/2 doubles the value. |
| `tests/interior_chem/test_eos_deng.py::test_reaction_volume_change_is_positive_near_the_surface_and_negative_at_depth` | Schaefer et al. (2024)[^cite-schaefer2024], JGR Planets 129, e2023JE008262 | Metal-saturation results (no metal in the 500 km models, metal at the base of the whole-mantle models) | The disproportionation integral changes sign with depth at 2500 K. |
| `tests/interior_chem/test_eos_deng.py::test_lange_carmichael_feo_reproduces_the_archived_disproportionation_integral` | Schaefer et al. (2024) archived code, `deltaGFeOFeO15_Deng.m` | `VdPFeO_LC` (Lange & Carmichael (1987)[^cite-lange1987] volume, Murnaghan K0 = 30.33 GPa, K' = 4) | With `feo_volume = 'lange_carmichael'` the disproportionation integral at 5-130 GPa, 2000-4500 K within 2e-4 of a numpy port of the archived function (observed 6e-5, the liquid-Fe trapezoid). Guard: the Komabayashi FeO volume misses by more than 4 kJ/mol beyond 5 GPa (log10 K differs by +0.28 at 40 GPa, +2.11 at 100 GPa). Last compared 2026-10-26. |
| `tests/interior_chem/test_eos_deng.py::test_liquid_volumes_reproduce_komabayashi_2014_table3` | Komabayashi (2014)[^cite-komabayashi2014], JGR Solid Earth 119, 4164 | Table 2 (Vinet + Anderson-Gruneisen parameters), Table 3 (end-member columns X_Fe = 1 and 0) | Liquid Fe and FeO volumes at 136 GPa, 4000 K and 330 GPa, 5000 K within 0.2 % of Table 3 (observed: 0.1 % at most). Guards: the Lange & Carmichael FeO volume of Schaefer's archived code is 14 % and 37 % too large there, and the volume without thermal expansion more than 1 % off. |
| `tests/interior_chem/test_eos_deng.py::test_keane_table_matches_deng_inside_the_fpmd_coverage` | Deng et al. (2020), Nat. Commun. 11, 2007, Fig. 1 (FPMD points) | Cross-implementation: `keane_table` against `deng2020` | Inside the FPMD coverage of the 12.5 mol% Fe3+ melt (3000 K to 74 GPa, 4000 K to 94 GPa), at 5-80 GPa, the two models differ by less than 0.15 in int dV dP / (R T ln10) (0.113 at most observed). Guard: doubling the table value misses by more than 1 at 50 GPa and above. |
| `tests/interior_chem/test_eos_deng.py::test_keane_table_follows_deng_along_the_fpmd_isotherms` | Deng et al. (2020), Nat. Commun. 11, 2007, Fig. 1 (FPMD points) | Cross-implementation: `keane_table` against `deng2020` along the 2000, 3000 and 4000 K isotherms | From 1 GPa to the deepest FPMD point of each isotherm (17, 74, 94 GPa) the two models differ by less than 0.25 (2000 K) and 0.15 (3000, 4000 K) in $I/(RT\ln 10)$. Doubling the table value gives a difference above 1 at the deepest point of the 3000 and 4000 K isotherms. Last compared 2026-12-29. |

## `keane_table` against `deng2020` on the FPMD isotherms

**Why this check exists.** Oxidation changes the volume of the melt. An error in this volume change affects the oxygen fugacity inferred at depth.

**What it tests.** Both models integrate the molar volume change $\Delta V$ for oxidation of FeO to FeO1.5 from 1 bar to pressure $P$.
The test compares $I/(RT\ln 10)$, where $I = \int_{1\,\mathrm{bar}}^P \Delta V\,\mathrm{d}P$ in J/mol, $R$ is the gas constant and $T$ is temperature in K.
The iron equilibrium equation subtracts this term from the value of $\log_{10}(\mathrm{Fe}^{3+}/\mathrm{Fe}^{2+})$ at 1 bar.

**How we know the right answer.** Both models fit the first-principles molecular dynamics (FPMD) data of Deng et al. (2020), Fig. 1a.
The test compares the models at 40 pressures per isotherm, from 1 GPa to the deepest ferric melt point.
The table gives the largest absolute differences on this grid.

| Temperature (K) | Upper pressure (GPa) | Difference in $I/(RT\ln 10)$ | Difference in $\log_{10} f_{\mathrm{O}_2}$ |
|---:|---:|---:|---:|
| 2000 | 16.989 | 0.2404 | 1.245 |
| 3000 | 73.616 | 0.1131 | 0.5854 |
| 4000 | 94.277 | 0.02748 | 0.1423 |

**Why it matters.** At fixed temperature and melt composition, including the iron ratio, the pressure term raises $\log_{10} f_{\mathrm{O}_2}$ by $I/(0.19317\,RT\ln 10)$.
The difference in this quantity is therefore $1/0.19317$, or about 5.18, times the difference in the plotted term.
At 2000 K and 16.989 GPa, `deng2020` gives an oxygen fugacity 17.6 times that of `keane_table`.
The surface calculation at 1 bar omits this term. Metal formation can still change the surface result through the iron ratio.

![Oxidation integral of the two melt EOS on the FPMD isotherms](../../assets/validation/eos_deng_keane_table_fpmd_isotherms.svg#only-light){ width="80%" }
![Oxidation integral of the two melt EOS on the FPMD isotherms](../../assets/validation/eos_deng_keane_table_fpmd_isotherms_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis gives pressure in GPa and the vertical axis gives $I/(RT\ln 10)$.
Each colour shows one temperature, with a solid line for `deng2020` and a dashed line for `keane_table`.
For each colour, the dotted line marks the highest pressure in the comparison. The curves to its right extrapolate beyond that pressure.
The test uses logarithmically spaced pressures, so its sample points differ from the points drawn on the curves.

**Known limit.** Agreement between two fits to the same data cannot establish the accuracy of either integral.

??? info "Test details"
    - Reference: Deng et al. (2020), Nat. Commun. 11, 2007, Fig. 1 (FPMD points); cross-implementation check.
    - Tolerance: 0.25 (2000 K) and 0.15 (3000, 4000 K) in $I/(RT\ln 10)$; the doubled table value must miss by more than 1 at the deepest point of the 3000 and 4000 K isotherms.
    - Test id: `tests/interior_chem/test_eos_deng.py::test_keane_table_follows_deng_along_the_fpmd_isotherms`
    - Command: `pytest -m reference_pinned tests/interior_chem/test_eos_deng.py --validation-plots`

## The `keane_table` model

The table, built in memory once per process by `src/proteus/interior_chem/keane_table.py` (about 1.5 s)
from the fitted parameters in that file, holds the oxidation integral of
P(V, T) = P_Keane(V) + (a - b x + c x^2)/1000 (T - 3000 K), x = V/V0, for the 12.5 mol% Fe melts
Mg14Fe2Si16O48 and Mg14Fe2Si16O49, on a grid uniform in log10 P (1 bar - 4 TPa) and log10 T
(1000 - 20000 K), 100 points per decade. The Keane cold curve (Attia et al. (2026)[^cite-attia2026], A&A 713, A225, Eq. 12) and the
Deng thermal term describe the pressure of each melt as a function of volume and temperature.
The fit uses the pressure and volume data for the two melts in Deng et al. (2020), Fig. 1. Its residuals do not bound the error outside that range.

The test `tests/interior_chem/test_keane_table.py::test_bilinear_table_matches_direct_evaluation_off_the_grid` compares bilinear interpolation in log pressure and log temperature with direct integration.
At 40 points drawn with seed 1, the largest difference in $I/(RT\ln 10)$ is 0.000899, equivalent to 0.00465 in $\log_{10} f_{\mathrm{O}_2}$.
The test requires the maximum to stay below 0.01 and the median below 0.001 in the plotted term.

Beyond the FPMD coverage the table is an extrapolation.
Above about 4206 K the fit has no liquid at 1 bar.
At each pressure on the integration path, the code finds the highest temperature on a separate search grid at which both melts have liquid solutions.
It evaluates $\Delta V$ at the lower of the requested temperature and this limit minus 10 K.

## The FeO and Fe terms of the disproportionation integral

`int_dV_dP` (3FeO = 2FeO1.5 + Fe) is 2 int dV_melt dP - int V_FeO dP + int V_Fe dP (Schaefer et al. (2024), Eqs. 11 and 12).
Both liquids follow Komabayashi (2014): Vinet at 298 K (Eq. 3) with the Anderson-Gruneisen thermal expansivity
(Eq. 5) evaluated at the 298 K volume, Table 2 parameters (kappa = 0.56 for liquid Fe, 1.4 for liquid FeO), integrated
from 1 bar on 400 nodes. Liquid FeO replaces the Lange & Carmichael (1987) volume of Schaefer's archived code
(`VdPFeO_LC`), which follows their Eq. 11 text but not their code; the archived form overestimates V_FeO by 14 % at
136 GPa and 4000 K and grows without bound with temperature. Komabayashi's database extends to 350 GPa and 7000 K;
beyond that both terms are extrapolated and a warning is logged once per process.

[^cite-deng2020]: J. Deng, Z. Du, B. B. Karki, D. B. Ghosh, K. K. M. Lee, *[A magma ocean origin to divergent redox evolutions of rocky planetary bodies and early atmospheres](https://doi.org/10.1038/s41467-020-15757-0)*, Nature Communications, 11, 2007, 2020. [SciX](https://scixplorer.org/abs/2020NatCo..11.2007D/abstract).

[^cite-zhang2024]: H. L. Zhang, M. M. Hirschmann, O. T. Lord, A. Rosenthal, S. Yaroslavtsev, E. Cottrell, A. I. Chumakov, M. J. Walter, *[Ferric iron stabilization at deep magma ocean conditions](https://doi.org/10.1126/sciadv.adp1752)*, Science Advances, 10, eadp1752, 2024. [SciX](https://scixplorer.org/abs/2024SciA...10P1752Z/abstract).

[^cite-schaefer2024]: L. Schaefer, K. Pahlevan, L. T. Elkins-Tanton, *[Ferric Iron Evolution During Crystallization of the Earth and Mars](https://doi.org/10.1029/2023JE008262)*, Journal of Geophysical Research: Planets, 129, e2023JE008262, 2024. [SciX](https://scixplorer.org/abs/2024JGRE..12908262S/abstract).

[^cite-lange1987]: R. A. Lange, I. S. E. Carmichael, *[Densities of Na2O-K2O-CaO-MgO-FeO-Fe2O3-Al2O3-TiO2-SiO2 liquids: New measurements and derived partial molar properties](https://doi.org/10.1016/0016-7037%2887%2990368-1)*, Geochimica et Cosmochimica Acta, 51, 2931-2946, 1987. [SciX](https://scixplorer.org/abs/1987GeCoA..51.2931L/abstract).

[^cite-komabayashi2014]: T. Komabayashi, *[Thermodynamics of melting relations in the system Fe-FeO at high pressure: Implications for oxygen in the Earth's core](https://doi.org/10.1002/2014JB010980)*, Journal of Geophysical Research: Solid Earth, 119, 4164-4177, 2014. [SciX](https://scixplorer.org/abs/2014JGRB..119.4164K/abstract).

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy & Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
