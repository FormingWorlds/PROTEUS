# dispatcher.py Validation

## What this page checks

This page checks `src/proteus/escape/dispatcher.py`, the coupling of PROTEUS to the escape regime dispatcher of ZEPHYRUS. The dispatcher chooses how the atmosphere escapes at each step and returns a mass loss rate for each element. ZEPHYRUS validates the physics of each regime in its own documentation. This page checks what PROTEUS adds: the planet state and the atmosphere column it hands over, the units of the settings, and the rates it writes back. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this coupling is wrong, every escape rate of a run is wrong while the ZEPHYRUS tests still pass.

## Source under test
`src/proteus/escape/dispatcher.py` (the settings conversion, the atmosphere column handed to the dispatcher, and the helpfile record of its result).

## Reference-pinned tests

| Test ID | Reference | What is pinned |
|---|---|---|
| `test_dispatcher::test_energy_limited_state_matches_the_energy_limited_formula` | Energy-limited escape, $\dot M = \epsilon \pi R_\mathrm{xuv}^2 F_\mathrm{xuv} R_p / (G M_p)$ (Erkaev et al. 2007[^cite-erkaev2007], without the tidal factor), as the released `zephyrus.escape.EL_escape` evaluates it | The rate of a state the dispatcher labels energy-limited, at three XUV fluxes, to `rel=1e-6`, with the per-element rates summing to the bulk rate. |

## An energy-limited state escapes at the energy-limited rate

**Why this check exists.** PROTEUS builds the planet state that the dispatcher reads: the mass, the radius, the orbit, the XUV flux, and the atmosphere column. A wrong unit or a radius taken from the wrong level changes every rate, and the ZEPHYRUS tests cannot see it.

**What it tests.** A planet of 5 Earth masses and 1.5 Earth radii with an isothermal envelope of hydrogen and helium at 800 K, at 0.1 au from a Sun-like star, at XUV fluxes of 1, 10, and 100 W m⁻². The photon and recombination limits are off, so the hydrodynamic rate is the energy-limited one. The test runs the dispatcher through PROTEUS and checks that it labels the state energy-limited and that the rate equals the energy-limited formula at the wind base of the same column, the level near a nanobar where the gas absorbs the XUV. It also checks that the rates of hydrogen and helium sum to the bulk rate and that the rate is proportional to the XUV flux.

**How we know the right answer.** The energy-limited rate is a closed form. The test evaluates it with the released ZEPHYRUS function `EL_escape` (`scaling = 2`), which ZEPHYRUS validates against Erkaev et al. (2007), at the radius of the wind base. The test finds this radius by itself on the column: it is the level where the pressure equals the one of Lopez (2017)[^cite-lopez2017], $P_\mathrm{base} = \bar{m} g / \sigma_{\nu_0}$, with the mean mass per atom $\bar{m}$, the gravity $g$ at this level, and the cross section per atom $\sigma_{\nu_0}$ of the gas for ionizing light. The test computes this pressure from the published cross sections of hydrogen (Murray-Clay et al. 2009)[^cite-murrayclay2009] and helium (Verner et al. 1996)[^cite-verner1996], without the ZEPHYRUS function for it.

**Why it matters.** The energy-limited rate is a closed form that can be evaluated by hand, so a coupling error shows here directly. The case does not reproduce the rates of the `el` scheme, which PROTEUS used before the dispatcher. That scheme takes the $R_\mathrm{xuv}^3$ form, which the dashed line shows at the same radius, and reads $R_\mathrm{xuv}$ at `escape.zephyrus.Pxuv` (5e-5 bar by default) rather than at the wind base.

**Known limit.** The case checks the coupling on one branch. The other branches (boil-off, recombination- and photon-limited winds, Jeans escape, and Roche-lobe overflow) take the same inputs, and ZEPHYRUS validates their rates. [Boil-off stops at the power at hand](energy.md#boil-off-stops-at-the-power-at-hand) checks the boil-off rate and its energy limit.

![Escape rate against XUV flux for an energy-limited state](../../assets/validation/escape_dispatcher_energy_limited.svg#only-light){ width="80%" }
![Escape rate against XUV flux for an energy-limited state](../../assets/validation/escape_dispatcher_energy_limited_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the XUV flux, and the y-axis the bulk escape rate, both on logarithmic axes. The solid line is the energy-limited formula at the wind base. The circles are the rates of the dispatcher run through PROTEUS. The dashed line is the same formula with $R_\mathrm{xuv}^3$ in place of $R_\mathrm{xuv}^2 R_p$, the form PROTEUS used before the dispatcher, which sits above by $R_\mathrm{xuv}/R_p$. A pass means that the circles lie on the solid line.

??? info "Test details"
    - Reference: Erkaev et al. (2007) energy-limited escape, through `zephyrus.escape.EL_escape` with `scaling = 2`.
    - Tolerance: relative 1e-6 on the rate, because the code and the test find the wind base by different methods. The $R_\mathrm{xuv}^3$ form, and the formula at the radius of the 0.02 bar level, must miss by more than 5%.
    - Test id: `tests/escape/test_dispatcher.py::test_energy_limited_state_matches_the_energy_limited_formula`
    - Command: `pytest -m reference_pinned tests/escape/test_dispatcher.py --validation-plots`
    - Last compared: 28 December 2026.

[^cite-erkaev2007]: N. V. Erkaev, Yu. N. Kulikov, H. Lammer, F. Selsis, D. Langmayr, G. F. Jaritz, H. K. Biernat, *[Roche lobe effects on the atmospheric loss from “Hot Jupiters”](https://doi.org/10.1051/0004-6361:20066929)*, Astronomy & Astrophysics, 472, 329-334, 2007. [SciX](https://scixplorer.org/abs/2007A%26A...472..329E/abstract).
[^cite-lopez2017]: E. D. Lopez, *[Born dry in the photoevaporation desert: Kepler's ultra-short-period planets formed water-poor](https://doi.org/10.1093/mnras/stx1558)*, Monthly Notices of the Royal Astronomical Society, 472, 245-253, 2017. [SciX](https://scixplorer.org/abs/2017MNRAS.472..245L/abstract).
[^cite-murrayclay2009]: R. A. Murray-Clay, E. I. Chiang, N. Murray, *[Atmospheric Escape From Hot Jupiters](https://doi.org/10.1088/0004-637X/693/1/23)*, The Astrophysical Journal, 693, 23-42, 2009. [SciX](https://scixplorer.org/abs/2009ApJ...693...23M/abstract).
[^cite-verner1996]: D. A. Verner, G. J. Ferland, K. T. Korista, D. G. Yakovlev, *[Atomic Data for Astrophysics. II. New Analytic Fits for Photoionization Cross Sections of Atoms and Ions](https://doi.org/10.1086/177435)*, The Astrophysical Journal, 465, 487, 1996. [SciX](https://scixplorer.org/abs/1996ApJ...465..487V/abstract).
