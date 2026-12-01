# agni.py Validation

## What this page checks

This page checks 2 things in the AGNI atmosphere of PROTEUS. The first is the transparent limit, the branch of `run_agni` for an atmosphere with no opacity. In that limit the outgoing longwave radiation (OLR) is the thermal emission of the surface alone, which the Stefan-Boltzmann law gives in closed form. The second is how far a full radiative-convective solve at the default solver tolerance can be from energy balance with the conductive skin, the thin layer between the magma and the atmosphere.

AGNI has 2 radiation schemes. The grey-gas scheme treats the opacity as one value for all wavelengths; the banded scheme splits the spectrum into bands from a SOCRATES spectral file. PROTEUS maps the AGNI fluxes onto the helpfile, the table of output values that PROTEUS writes at each step.

Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this part of the code is wrong, the surface boundary condition, the band integration or the mapping of the AGNI fluxes onto the helpfile is wrong, or, for the energy balance, the atmosphere returns a top flux that does not match the heat that crosses the skin. Each case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends each case.


These tests need the Julia AGNI installation; they skip unless `PROTEUS_CI_NIGHTLY=1` is set, as in the nightly workflow.

## Source under test
`src/proteus/atmos_clim/agni.py` (transparent-atmosphere branch and energy solve of `run_agni`) and the default of `atmos_clim.agni.solution_rtol` in `src/proteus/config/_atmos_clim.py`

## Reference-pinned tests

| Test ID | Reference | What is pinned |
|---|---|---|
| `test_integration_agni_transparent_limit::test_transparent_greygas_olr_equals_blackbody_emission` | Stefan-Boltzmann law, CODATA 2018 constant 5.670374419e-8 W m-2 K-4 | Transparent grey-gas solve returns `F_olr` = sigma T_surf^4 at 1000, 1500, 2000 and 3000 K (rel=1e-5) |
| `test_integration_agni_transparent_limit::test_transparent_greygas_olr_scales_with_surface_emissivity` | Kirchhoff's law: emissivity 1 minus the albedo | A surface of albedo 0.3 under a transparent column (optical depth 0) emits 0.7 sigma T_surf^4 at the top of the atmosphere and at the surface boundary (rel=1e-9) |
| `test_integration_agni_transparent_limit::test_transparent_banded_olr_recovers_blackbody_emission` | Stefan-Boltzmann law, evaluated through the spectral file and the SOCRATES two-stream solver | The banded transparent solve recovers sigma T_surf^4 from 1000 K to 3000 K. The largest residual measured across that range is 8.1e-5 relative, and the test admits 5e-4 |
| `test_slow_agni_skin_balance::test_hot_thick_column_carries_the_skin_flux_within_the_acceptance_bound` | Nicholls et al. (2025) Eq. 11 and 18, with the acceptance rule of the AGNI solver | Every level flux of the first-row solve at 4168 K and 154 bar lies within 51^(3/4) (atol + 3e-2 c_max) of the skin flux F_t; measured 1.39 F_t at the top against a bound of 1.57 F_t |

## Black-body emission of a grey-gas transparent column

**Why this check exists.** In the transparent limit the OLR must equal $\sigma T_s^4$, with $T_s$ the surface temperature and $\sigma$ the Stefan-Boltzmann constant. A wrong temperature power, a wrong constant or a wrong mapping of the AGNI flux onto `F_olr` gives a wrong OLR without an error message.

**What it tests.** The test runs the grey-gas scheme in transparent mode, with a black surface (albedo 0) and no stellar flux, at surface temperatures of 1000, 1500, 2000 and 3000 K and compares `F_olr` with $\sigma T_s^4$ at each. The span of a factor of 3 separates the $T^4$ law from a $T^3$ law (flux ratios 81 against 27).

**How we know the right answer.** With no opacity, the surface emission reaches the top unchanged, so the OLR is the black-body flux of the surface, with the CODATA 2018 constant 5.670374419e-8 W m$^{-2}$ K$^{-4}$.

**Why it matters.** `F_olr` is the energy flux that the planet loses to space. PROTEUS uses this branch when the surface pressure is below `agni.psurf_thresh`, and the test drives it as the coupling loop does (`init_agni_atmos`, `update_agni_atmos`, `run_agni`).

![Outgoing longwave flux of the transparent grey-gas column against surface temperature](../../assets/validation/atmos_clim_agni_greygas_blackbody.svg#only-light){ width="80%" }
![Outgoing longwave flux of the transparent grey-gas column against surface temperature](../../assets/validation/atmos_clim_agni_greygas_blackbody_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the surface temperature $T_s$ and the y-axis the flux, both on log scales. The line is the black-body law $\sigma T_s^4$, with $\sigma$ the Stefan-Boltzmann constant, and the dashed line the $\sigma T_s^3$ form that the test rejects. The atmosphere is a transparent grey gas, with one absorption coefficient for all wavelengths, above a black surface. The circles are the asserted outgoing longwave radiation $F_\mathrm{olr}$ at 1000, 1500, 2000 and 3000 K. A pass means that the circles lie on the line (relative 1e-5).

??? info "Test details"
    - Reference: Stefan-Boltzmann law, CODATA 2018 constant 5.670374419e-8 W m-2 K-4.
    - Tolerance: relative 1e-5 at each surface temperature.
    - Test id: `tests/integration/test_integration_agni_transparent_limit.py::test_transparent_greygas_olr_equals_blackbody_emission`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_integration_agni_transparent_limit.py --validation-plots`

## Emission of a grey surface

**Why this check exists.** A surface with albedo $a$ emits only $(1 - a)$ of the black-body flux. A dropped emissivity, or $a$ used in place of $1 - a$, gives a wrong surface flux without an error message.

**What it tests.** With a surface albedo of 0.3 the test checks, at each of the 4 temperatures, that the column has zero optical depth and that both `F_olr` and the upward longwave flux at the surface equal $0.7\,\sigma T_s^4$. It also checks that the result is more than 25 % away from $\sigma T_s^4$ (a dropped emissivity) and away from $0.3\,\sigma T_s^4$ (the albedo used as the emissivity).

**How we know the right answer.** Kirchhoff's law sets the emissivity of the surface to 1 minus its albedo, and with zero optical depth that emission reaches the top unchanged.

**Why it matters.** The surface emissivity sets `F_olr`: a wrong emissivity scales it by the wrong factor, here $1 - a$ = 0.7.

![Outgoing longwave flux and surface upward flux of the transparent column above a grey surface](../../assets/validation/atmos_clim_agni_greygas_grey_surface.svg#only-light){ width="80%" }
![Outgoing longwave flux and surface upward flux of the transparent column above a grey surface](../../assets/validation/atmos_clim_agni_greygas_grey_surface_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the surface temperature $T_s$ and the y-axis the flux, both on log scales, for a surface albedo of 0.3. The solid line is $0.7\,\sigma T_s^4$, the emission of a surface with emissivity $1 - 0.3 = 0.7$. The dashed line is $\sigma T_s^4$ (emissivity dropped), and the dotted line $0.3\,\sigma T_s^4$ (albedo used as emissivity); the test rejects both. The circles are the asserted outgoing longwave radiation $F_\mathrm{olr}$, and the hollow squares the asserted upward longwave flux at the surface. A pass means that circles and squares lie on the solid line (relative 1e-9).

??? info "Test details"
    - Reference: Kirchhoff's law, emissivity 1 minus the albedo, with zero optical depth (analytical limit).
    - Tolerance: relative 1e-9 on `F_olr` and on the surface flux; absolute 1e-12 on the optical depth.
    - Test id: `tests/integration/test_integration_agni_transparent_limit.py::test_transparent_greygas_olr_scales_with_surface_emissivity`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_integration_agni_transparent_limit.py --validation-plots`

## Black-body emission through the banded scheme

**Why this check exists.** The banded scheme integrates the Planck function over the bands of a spectral file with the SOCRATES two-stream solver. A wrong band integration gives a wrong OLR without an error message.

**What it tests.** The banded transparent solve at the 4 surface temperatures must recover $\sigma T_s^4$, with more than 1 band. The largest residual measured over that range is 8.1e-5 relative.

**How we know the right answer.** The same Stefan-Boltzmann limit. The banded scheme falls slightly below it, because it evaluates the Planck function at band centres and truncates it outside the spectral range.

**Why it matters.** Runs with a SOCRATES spectral file take `F_olr` from this band integration.

**Known limit.** The test needs the spectral file in `FWL_DATA` and skips without it.

![Outgoing longwave flux of the transparent banded solve against surface temperature](../../assets/validation/atmos_clim_agni_banded_blackbody.svg#only-light){ width="80%" }
![Outgoing longwave flux of the transparent banded solve against surface temperature](../../assets/validation/atmos_clim_agni_banded_blackbody_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The axes and lines are those of the grey-gas case: $\sigma T_s^4$ (line) and $\sigma T_s^3$ (dashed, context). Here the solve uses the banded spectral file and the SOCRATES two-stream radiative transfer solver. The circles are the asserted outgoing longwave radiation $F_\mathrm{olr}$ at the 4 temperatures. The banded flux lies below $\sigma T_s^4$ by less than the tolerance, too little to see at this scale. A pass means that the circles lie on the line (relative 5e-4).

??? info "Test details"
    - Reference: Stefan-Boltzmann law, through the spectral file and the SOCRATES two-stream solver.
    - Tolerance: relative 5e-4 at each surface temperature.
    - Test id: `tests/integration/test_integration_agni_transparent_limit.py::test_transparent_banded_olr_recovers_blackbody_emission`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_integration_agni_transparent_limit.py --validation-plots`

## Energy balance of a hot, thick column

**Why this check exists.** AGNI accepts a temperature profile when its flux residuals are small against the solver tolerance `solution_rtol`. A loose tolerance lets AGNI accept a column whose top flux $F_\mathrm{atm}$ is several times the skin flux $F_t$. PROTEUS takes $F_\mathrm{atm}$ as the heat that the planet loses, so the atmosphere and the interior then disagree on the heat that crosses the surface. The test fails when PROTEUS hands AGNI a looser tolerance than 3e-2, or when it hands AGNI a skin or a magma temperature that differs from the helpfile row.

**What it tests.** The test solves one hot, thick atmosphere as PROTEUS solves the first row of a run, from an isothermal first guess. The state is a row of a `minimal.toml` run after 462 years: magma temperature $T_m$ = 4168 K, surface pressure 154 bar, mostly CO$_2$, CO and O$_2$. The surface is a conductive skin (`surf_state = 'skin'`). The solve uses the Honeyside 48 spectral file, no stellar flux, and the default solver settings with 50 layers. The test checks that every layer is bound by gravity, then compares the net upward flux $F_i$ at each of the 51 levels with $F_t$.

**How we know the right answer.** In radiative-convective equilibrium every level carries the same net flux. At the surface, a skin of conductivity $k$ and thickness $d$ carries $F_t = k\,(T_m - T_s)/d$, with $T_s$ the surface temperature (Nicholls et al. 2025[^cite-nicholls2025], Eq. 11 and 18 of the arXiv version).

A solver stops before exact equilibrium, so the test takes the largest difference that the acceptance rule of AGNI allows. The rule has 3 steps:

- AGNI forms $n$ = 51 residuals: the flux change across each of the 50 layers, and the gap between the flux at the lowest level and $F_t$.
- It takes their 4-norm, the 4th root of the sum of their 4th powers.
- It accepts the profile when this norm is below `solution_atol` plus `solution_rtol` times $c_\mathrm{max}$, the largest net flux of the 4 deepest levels.

The flux $F_i$ at level $i$ differs from $F_t$ by a sum of these residuals. A sum of $m$ numbers is at most $m^{3/4}$ times their 4-norm (Hölder's inequality). So $|F_i - F_t| < n^{3/4}\,(\mathrm{atol} + \mathrm{rtol}\,c_\mathrm{max})$ at every level. The test puts rtol = 3e-2 into this bound, which gives 0.57 $F_t$ here. The bound is a property of the acceptance rule: the case checks what the default tolerance allows and that PROTEUS passes it on, not how close the profile is to the exact equilibrium.

**Why it matters.** $F_\mathrm{atm}$ is the heat loss that the interior module takes for the next time step, and the first rows of a run are hot and thick, like this state. In one coupled `minimal.toml` run with Proudspire 64, the time to solidification at 3e-2 and at 0.15 differed by 1.2 %, inside the 2.3 % spread of 6 runs with round-off changes to the start.

![Net flux over skin flux against pressure for a hot, thick column accepted at rtol 3e-2 and at rtol 0.15](../../assets/validation/atmos_clim_agni_skin_balance.svg#only-light){ width="80%" }
![Net flux over skin flux against pressure for a hot, thick column accepted at rtol 3e-2 and at rtol 0.15](../../assets/validation/atmos_clim_agni_skin_balance_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the flux ratio $F_i / F_t$, the y-axis the pressure in bar, with the surface at the bottom. The dotted line at 1 is exact balance, and the shaded band is the bound at rtol 3e-2. The solid line is the profile that AGNI accepts at the default tolerance 3e-2: its top flux is 1.39 $F_t$. The dashed line is the profile that AGNI accepts at 0.15 for the same state, with a top flux of 2.81 $F_t$, for context. A pass means that the solid line stays inside the band. The lines show a stored solve made on macOS; the test asserts the bound on its own solve and that the stored lines lie inside and outside the band.

**Known limit.**

- The bound is wide: at the default tolerance AGNI can accept a top flux that differs from $F_t$ by up to 57 %.
- The case checks 1 state, solved from an isothermal guess. In a coupled run each solve after the first starts from the profile of the previous row.
- In one `minimal.toml` run with Proudspire 64, the top flux differed from $F_t$ by at most 27 %, at the first row.
- The case uses the Honeyside 48 spectral file. With Proudspire 64 the same solve gives a top flux of 1.32 $F_t$ at 3e-2, against a bound of 0.57 $F_t$, and 2.45 $F_t$ at 0.15.
- The test is in the slow tier, with a timeout of 3600 s.

??? info "Test details"
    - Reference: Nicholls et al. (2025) Eq. 11 and 18 (numbered as in the arXiv version 2412.11987v1, p. 4), and the acceptance rule of AGNI (`src/solver/energy.jl`).
    - Tolerance: $|F_i - F_t| < 51^{3/4}\,(0.5\ \mathrm{W\,m^{-2}} + 3\times10^{-2}\,c_\mathrm{max})$ at every level.
    - Test id: `tests/integration/test_slow_agni_skin_balance.py::test_hot_thick_column_carries_the_skin_flux_within_the_acceptance_bound`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_skin_balance.py --validation-plots`

## Coverage

Besides the values in the cases, the grey-gas test and the banded test both run the shared asserts of `_assert_blackbody_limit`, each at its own tolerance. They assert that `F_olr` is positive, between 1e4 and 1e5 W m$^{-2}$ at 1000 K, and rises with the surface temperature. They also assert that the upward longwave flux is the same at the top and at the bottom of the column, that the net upward flux `F_atm` equals `F_olr`, and that the reflected flux `F_sct` is 0, as there is no stellar flux.

The energy-balance test also asserts that the solve converged and is not the transparent branch, that the column has 51 residuals, that every layer is bound by gravity with a gravity within 10 % of its surface value, that `F_atm` equals the flux of the top level, that the skin flux from the helpfile row equals the one AGNI computes, that $F_t$ lies between 1e4 and 1e6 W m$^{-2}$, and that the bound itself is below 0.63 $F_t$.

## Scope and limits

The transparent cases constrain the surface boundary condition, the band
integration and the flux plumbing. The energy-balance case constrains what the
default tolerance of the energy-conserving solver allows, at 1 state; it does
not measure how close an accepted profile is to the exact equilibrium. No case
constrains the treatment of gas opacity, convection or condensation, which have
no closed-form reference at the conditions PROTEUS runs. The banded case builds its spectral file from
FWL_DATA and skips when that file is absent.

## Last verified
2026-12-01

[^cite-nicholls2025]: H. Nicholls, R. T. Pierrehumbert, T. Lichtenberg, L. Soucasse, S. Smeets, *[Convective shutdown in the atmospheres of lava worlds](https://doi.org/10.1093/mnras/stae2772)*, Monthly Notices of the Royal Astronomical Society, 536, 2957-2971, 2025. [SciX](https://scixplorer.org/abs/2025MNRAS.536.2957N/abstract).
