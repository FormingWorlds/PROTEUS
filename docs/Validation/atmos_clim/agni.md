# agni.py Validation

## What this page checks

AGNI supplies the heat flux that cools the interior. For a transparent atmosphere the surface emits directly to space, so the Stefan-Boltzmann law gives the outgoing longwave radiation (OLR). For a full atmosphere the flux at the top must agree with the heat conducted through the surface layer. We compare the calculated fluxes with these physical references to within the stated tolerances. If the first solve fails, a second attempt starts from a temperature estimate, and we compare that estimate with the balance of emission and conduction.

Another case checks that the starlight which AGNI absorbs is the one behind the equilibrium temperature of the star step.

A further case checks that levels concentrated at the surface give the heat loss of a much finer grid.

A separate test checks the pressure grid at the [transparent limit](../../Explanations/coupling_loop.md#when-does-agni-treat-the-atmosphere-as-transparent). Pairs of stored columns show how much gas opacity matters near this pressure.

## Source under test
`src/proteus/atmos_clim/agni.py` (transparent-atmosphere branch and energy solve of `run_agni`, and `_set_skin_retry`) and the default of `atmos_clim.agni.solution_rtol` in `src/proteus/config/_atmos_clim.py`

## Reference-pinned tests

| Test ID | Reference | What is pinned |
|---|---|---|
| `test_integration_agni_transparent_limit::test_transparent_greygas_olr_equals_blackbody_emission` | Stefan-Boltzmann law, CODATA 2018 constant 5.670374419e-8 W m-2 K-4 | Transparent grey-gas solve returns `F_olr` = sigma T_surf^4 at 1000, 1500, 2000 and 3000 K (rel=1e-5) |
| `test_integration_agni_transparent_limit::test_transparent_greygas_olr_scales_with_surface_emissivity` | Kirchhoff's law: emissivity 1 minus the albedo | A surface of albedo 0.3 under a transparent column (optical depth 0) emits 0.7 sigma T_surf^4 at the top of the atmosphere and at the surface boundary (rel=1e-9) |
| `test_integration_agni_transparent_limit::test_transparent_banded_olr_recovers_blackbody_emission` | Stefan-Boltzmann law, evaluated through the spectral file and the SOCRATES two-stream solver | The banded transparent solve recovers sigma T_surf^4 from 1000 K to 3000 K. The largest residual measured across that range with the default spectral file, Proudspire 64, is 6.9e-5 relative, and the test admits 5e-4 |
| `test_integration_agni_transparent_limit::test_absorbed_starlight_equals_the_equilibrium_emission` | Geometry of the planet mean, S (1 - A) / 4, and the cosine law | The starlight that AGNI absorbs at the top of the column equals sigma T_eqm^4 of the star step at 8 pairs of zenith angle and scale factor (rel=3e-5), and 952.7 / 4 = 238.175 W m-2 for Earth at the default pair (rel=1e-5) |
| `test_slow_agni_skin_balance::test_hot_thick_column_carries_the_skin_flux_within_the_acceptance_bound` | Nicholls et al. (2025)[^cite-nicholls2025] Eq. 11 and 18, with the acceptance rule of the AGNI solver | Every level flux of the first-row solve at 4168 K and 154 bar lies within 51^(3/4) (atol + 3e-3 c_max) of the skin flux F_t, and AGNI's acceptance value is below atol + 3e-3 c_max; stored solve: top flux 1.0000 F_t, largest level difference 0.00045 F_t, against a bound of 0.057 F_t |
| `test_integration_agni_transparent_limit::test_real_agni_grid_at_transparency_limit` | Configured top pressure and imposed surface pressure | The full grid extends to 10 Pa at the default limit. |
| `test_integration_agni_transparency_pairs::test_agni_transparency_pairs` | Heat conducted through the surface layer | The stored net fluxes of 30 pairs agree with the conductive flux to within the bound from the solver residuals. |
| `test_integration_agni_retry::test_skin_retry_balances_emission_and_conduction` | Black-body emission and conduction through the skin | The retry temperatures satisfy the flux balance and agree with the logged estimates to 0.0005 K |
| `test_slow_agni_surface_levels::test_levels_at_the_surface_give_the_heat_loss_of_the_finest_grid` | The same column with 200 levels and `surf_level_density` = 5.5 | Net heat loss with 72 levels and a density of 5.5 at the surface (rel=0.15); 50 even levels miss it by more than 50 % |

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

**What it tests.** The banded transparent solve at the 4 surface temperatures must recover $\sigma T_s^4$, with more than 1 band. The largest difference over that range with the default spectral file, Proudspire 64, is 2.1e-5 relative.

**How we know the right answer.** The same Stefan-Boltzmann limit. SOCRATES reads the light of each band from a table with 1196 temperatures between 25 K and 6000 K, and it takes a straight line between 2 neighbours. $T^4$ curves upwards, so the straight line lies above it, by at most 3.2e-5 relative. SOCRATES also uses older values of the constants $h$ and $k$, which make $\sigma$ smaller by 1.0e-5. So the flux must lie between 1.1e-5 below and 2.2e-5 above $\sigma T_s^4$.

**Why it matters.** Runs with a SOCRATES spectral file take `F_olr` from this band integration.

**Known limit.** The test needs the default spectral file, Proudspire 64, in `FWL_DATA` and skips without it.

![Outgoing longwave flux of the transparent banded solve against surface temperature](../../assets/validation/atmos_clim_agni_banded_blackbody.svg#only-light){ width="80%" }
![Outgoing longwave flux of the transparent banded solve against surface temperature](../../assets/validation/atmos_clim_agni_banded_blackbody_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The axes and lines are those of the grey-gas case: $\sigma T_s^4$ (line) and $\sigma T_s^3$ (dashed, context). Here the solve uses the banded spectral file and the SOCRATES two-stream radiative transfer solver. The circles are the asserted outgoing longwave radiation $F_\mathrm{olr}$ at the 4 temperatures. The banded flux differs from $\sigma T_s^4$ by at most 2.2e-5, too little to see at this scale. A pass means that the circles lie on the line within these limits.

??? info "Test details"
    - Reference: Stefan-Boltzmann law, through the spectral file and the SOCRATES two-stream solver.
    - Tolerance: from 1.1e-5 below to 2.2e-5 above at each surface temperature.
    - Test id: `tests/integration/test_integration_agni_transparent_limit.py::test_transparent_banded_olr_recovers_blackbody_emission`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_integration_agni_transparent_limit.py --validation-plots`

## Absorbed starlight at the top of the column

**Why this check exists.** Two parts of PROTEUS calculate the absorbed starlight on their own: AGNI for the top of its column, and the star step for the equilibrium temperature `T_eqm`. If one of them leaves out the zenith angle, the escape module sees a planet of another temperature than the atmosphere module, without an error message.

**What it tests.** The test gives AGNI a stellar flux of 1361 W m$^{-2}$, a planet albedo (`albedo_pl`) of 0.3 and a transparent column above a black surface, which absorbs all the light that enters. It solves the column at zenith angles of 0°, 48.19°, 54.74° and 75°, each with a scale factor `s0_factor` of 0.375 and 0.25. At each pair the net downward starlight at the top must equal $\sigma T_\mathrm{eqm}^4$, with $\sigma$ the Stefan-Boltzmann constant, and it must fall as the angle grows. The case does not cover a gas or a surface that reflects light.

**How we know the right answer.** The planet catches light on a disk and has the area of a sphere, so the mean over the planet is 1/4 of 1361 × 0.7 = 952.7 W m$^{-2}$, which is 238.175 W m$^{-2}$. The default pair, 48.19° and 0.375, must give this value to a relative 1e-5, as 48.19° is a rounded angle. At a larger angle the light spreads over a larger area, and the flux falls with the cosine.

**Why it matters.** AGNI calculates the cooling of the planet from this flux, and [escape](../../Explanations/model.md#how-much-starlight-the-planet-absorbs) decides from `T_eqm` whether the atmosphere boils off.

![Absorbed starlight against the zenith angle for 2 scale factors](../../assets/validation/atmos_clim_agni_absorbed_starlight.svg#only-light){ width="80%" }
![Absorbed starlight against the zenith angle for 2 scale factors](../../assets/validation/atmos_clim_agni_absorbed_starlight_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the zenith angle in degrees and the y-axis the absorbed starlight in W m$^{-2}$. The lines are the cosine law for the 2 scale factors (context). The hollow marks are the flux in AGNI and the dots inside them $\sigma T_\mathrm{eqm}^4$ from the star step; the test asserts that they agree. A pass means that each dot lies inside its mark and both lie on the line.

??? info "Test details"
    - Reference: planet mean S (1 - A) / 4 and the cosine law (analytical limit); comparison of 2 codes, AGNI and the star step.
    - Tolerance: relative 3e-5 between the 2 fluxes, as the Stefan-Boltzmann constant of PROTEUS lies 2.4e-5 above the CODATA value of the test; relative 1e-5 on 952.7 / 4 W m-2 and on 137.4955 W m-2 at 54.74 degrees with 0.25.
    - Test id: `tests/integration/test_integration_agni_transparent_limit.py::test_absorbed_starlight_equals_the_equilibrium_emission`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_integration_agni_transparent_limit.py --validation-plots`

## Energy balance of a hot, thick column

**Why this check exists.** AGNI accepts a temperature profile when its flux residuals are small against the solver tolerance `solution_rtol`. With a loose tolerance, AGNI can accept a column whose top flux $F_\mathrm{atm}$ is more than twice the skin flux $F_t$ (2.54 $F_t$ at 0.15), and then the atmosphere and the interior disagree on the heat that crosses the surface. Every stored solve of this state at 3e-2 or 0.15 has a level that differs from $F_t$ by 0.0276 $F_t$ or more, outside the test limit of 1e-2; the 3e-2 solves of the 2 spectral files and 2 top pressures in `tests/data/agni_skin_balance/rtol_series.csv` differ by 0.0276 to 0.31 $F_t$, and the 0.15 solve by 1.54 $F_t$. The test also fails when PROTEUS hands AGNI a skin conductivity, skin thickness, planet or boundary condition other than those of the helpfile row.

**What it tests.** The test solves one hot, thick atmosphere the way PROTEUS solves the first row of a run, and checks that the accepted profile carries the skin flux to within the acceptance bound defined below, and to within 1e-2 $F_t$. The set-up:

- State: magma temperature $T_m$ = 4168 K and surface pressure 154 bar, mostly CO$_2$, CO and O$_2$, from a later row of a `minimal.toml` run, after 462 years.
- Surface: a conductive skin (`surf_state = 'skin'`); the surface starts at $T_m$, as on the first row of a run.
- Start: an isothermal first guess and the first-row solver settings.
- Atmosphere: the Honeyside spectral file with 48 bands ([Spectral files](../../Reference/data.md#spectral-files)), no stellar flux, and the default solver settings with 50 layers, from the default top pressure `p_top` of 1e-10 bar to the surface.

The test checks that every layer is gravitationally bound, which is the AGNI flag for a layer whose gas the planet holds. It then compares the net upward flux $F_i$ at each of the 51 levels with $F_t$. It also checks the value that AGNI uses to accept a profile, the 4-norm defined below, against its threshold at 3e-3. Every $F_i$ must lie within 1e-2 $F_t$ of $F_t$. This limit comes from 3 measured solves at 3e-3, not from the bound: 0.0028 and 0.0039 $F_t$ in 2 nightly runs on Linux and 0.00045 $F_t$ on macOS (`tests/data/agni_skin_balance/rtol3e3_solves.csv`). The limit does not tell a default of 1e-2 from 3e-3: the 2 solves at 1e-2, both on macOS, differ by 0.0080 and 0.0087 $F_t$ (`rtol_series.csv`), and no solve at 1e-2 was made on Linux. At a tolerance of 3e-2, AGNI accepts a profile of the same state with a top flux of 1.31 $F_t$, and at 0.15 one with a top flux of 2.54 $F_t$. Both differences, 0.31 and 1.54 $F_t$, are outside the acceptance bound at 3e-3, 0.057 $F_t$.

**How we know the right answer.** In radiative-convective equilibrium every level carries the same net flux. At the surface, a skin of conductivity $k$ and thickness $d$ carries $F_t = k\,(T_m - T_s)/d$, with $T_s$ the surface temperature (Nicholls et al. 2025[^cite-nicholls2025], Eq. 11 and 18 of the arXiv version).

A solver stops before exact equilibrium, so the test takes the largest difference that the acceptance rule of AGNI allows. The rule has 3 steps:

- AGNI forms $n$ = 51 residuals: the flux change across each of the 50 layers, and the gap between the flux at the lowest level and $F_t$.
- It takes their 4-norm, the 4th root of the sum of their 4th powers.
- It accepts the profile when this norm is below `solution_atol` plus `solution_rtol` times $c_\mathrm{max}$, the largest absolute net flux of the 4 deepest levels.

The flux $F_i$ at level $i$ differs from $F_t$ by a sum of these residuals. A sum of $m \le n$ numbers is at most $m^{3/4}$ times their 4-norm (Hölder's inequality). So $|F_i - F_t| < n^{3/4}\,(\mathrm{atol} + \mathrm{rtol}\,c_\mathrm{max})$ at every level. The test puts rtol = 3e-3 and atol = 0.5 W m$^{-2}$ into this bound, which gives 0.057 $c_\mathrm{max}$ + 9.5 W m$^{-2}$, or 0.057 $F_t$ here. The bound is a property of the acceptance rule: it shows what the default tolerance allows. The limit of 1e-2 on the balance itself comes from measured solves, not from the rule.

**Why it matters.** $F_\mathrm{atm}$ is the heat loss that the interior module takes for the next time step, and the first rows of a run are hot and thick, like this state.

![Net flux over skin flux against pressure for a hot, thick column accepted at rtol 3e-3, 3e-2 and 0.15](../../assets/validation/atmos_clim_agni_skin_balance.svg#only-light){ width="80%" }
![Net flux over skin flux against pressure for a hot, thick column accepted at rtol 3e-3, 3e-2 and 0.15](../../assets/validation/atmos_clim_agni_skin_balance_dark.svg#only-dark){ width="80%" }

**How to read the plot.** In the left panel, the x-axis is the flux ratio $F_i / F_t$, and the y-axis the pressure in bar, with the surface at the bottom. The dotted line at 1 is exact balance; the shaded band is the acceptance bound at rtol 3e-3. The solid line is a stored solve at the default 3e-3, made on macOS: its top flux is 1.0000 $F_t$, and its largest difference from $F_t$ is 0.00045 $F_t$, at 1.2 bar. The dash-dotted line is a stored solve of the same state at 3e-2, and the dashed line one at 0.15, for context. The right panel shows $F_i / F_t - 1$ of the solid line on a symmetric log scale, linear between -1e-5 and 1e-5, with the same shaded band; its 2 dashed lines are the test limit at -1e-2 and 1e-2. The plot draws the stored macOS solve, not the solve of the test. The test solves the column again and passes when every level of its own profile lies inside the shaded band and between the 2 dashed lines of the right panel. The solve on Linux is another profile inside these limits (see the known limits).

**Known limit.**

- The acceptance bound is not tight: at the default tolerance AGNI can accept a level flux that differs from $F_t$ by up to 5.7 % of the largest absolute net flux of the 4 deepest levels plus 9.5 W m$^{-2}$, 5.7 % of $F_t$ here. The stored solve at 3e-3 differs by at most 0.045 %.
- At the same tolerance, the solve on Linux accepts another profile than the one on macOS: its largest difference from $F_t$ is 0.28 % in the nightly run [47284852168](https://github.com/FormingWorlds/PROTEUS/actions/runs/47284852168) at commit e1dc18c1 and 0.39 % in the nightly run [47314053058](https://github.com/FormingWorlds/PROTEUS/actions/runs/47314053058) at commit 99c3cc7b, against 0.045 %, and it differs from the stored profile by up to 0.23 % and 0.34 % of $F_t$ (log line of the test in the job 'Slow tier (agni / ubuntu-latest)'; `tests/data/agni_skin_balance/rtol3e3_solves.csv`). All are inside the acceptance rule; the test limit of 1 % holds all. Both use AGNI 1.15.2: the stored solve ran with Julia 1.12.6 on an Apple M1 Ultra, the 2 nightly runs with Julia 1.13.0 on x86-64 processors, and these runs do not separate the effects of the operating system, the processor and the Julia version.
- Only 3e-2 and 0.15 were measured to fail; a default between 3e-3 and 3e-2 is not shown to fail. At 3e-2 the size of the failure depends on the set-up: with `p_top` at 1e-6 bar, a solve of this state converged on its second attempt with a top flux of 1.01 $F_t$ and a largest difference of 0.0276 $F_t$, and with the Proudspire spectral file of 64 bands at the default `p_top` one converged on its second attempt with 0.0321 $F_t$. Both are outside the test limit of 1e-2 by less than a factor of 4 (measured once each, not by a test; `tests/data/agni_skin_balance/rtol_series.csv`).
- The threshold is `solution_atol` + `solution_rtol` $c_\mathrm{max}$, so the atol term is the larger one below $c_\mathrm{max}$ = atol/rtol, about 167 W m$^{-2}$ at the defaults. Late columns near equilibrium with the interior carry such small fluxes; there the change of `solution_rtol` does little, and this case, with $F_t$ = 1.9e5 W m$^{-2}$, does not validate that regime.
- With the surface starting at $T_m$, the skin flux check cannot tell $T_m$ from the surface temperature. The unit tests of `lid_boundary` in `tests/atmos_clim/test_common.py` check the magma temperature handed to AGNI.
- The case checks 1 state, with the Honeyside spectral file of 48 bands. In a coupled run each solve after the first starts from the profile of the previous row; no test checks those solves. In 5 runs of `input/minimal.toml` at the default tolerance on the Habrok cluster, which differ only by a relative change of 1e-10 to 5e-10 in `planet.elements.H_budget` (the hydrogen inventory, 0.5 Earth oceans), every run reached a solid mantle, 1 of 455 AGNI solves needed a second attempt, and the time at a melt fraction of 0.05 differed by 1.1e-4 of its mean. No run stopped on the CMB closure check of Aragog: 7 to 14 calls per run missed the solver bound by up to 7.7 times, below the stop limit of 10 times. The runs took 97 to 116 min on 1 core each; the run time depends on the load of the shared nodes. These numbers were measured once, not by a test; `tests/data/agni_skin_balance/minimal_perturbed_runs.csv` holds them with the module versions.
- The tutorials `tutorial_earth` and `tutorial_venus` take the default tolerance. With Aragog 26.11.24, 5 of 10 runs of the 2 files at a tolerance of 0.15, 5 per file that differ by a relative change of 0 to 4e-10 in `planet.elements.H_budget`, stopped on the CMB closure check of Aragog, in a call between 1.3e5 and 3.0e5 yr and at a melt fraction of 0.62 to 0.76. The 1 run of each file at 3e-3 reached its end. With the same modules and Aragog at the later commit 29e9b510, all 12 runs reached their end with no CMB closure error. A tolerance of 0.15 does not prevent these stops; with 1 run per file at 3e-3, these runs do not show whether 3e-3 makes a stop more or less likely. With JAX 0.10.2 instead of 0.9.2, 1 of 5 runs of `tutorial_earth` at 0.15 stopped in the same way. These numbers were measured once on the Habrok cluster, not by a test; `tests/data/agni_skin_balance/tutorial_closure_runs.csv` holds them with the module versions.

??? info "Test details"
    - Reference: Nicholls et al. (2025) Eq. 11 and 18 (numbered as in the arXiv version 2412.11987v1, p. 4), and the acceptance rule of AGNI (`src/solver/energy.jl`).
    - Tolerance: $|F_i - F_t| < 51^{3/4}\,(0.5\ \mathrm{W\,m^{-2}} + 3\times10^{-3}\,c_\mathrm{max})$ at every level, and AGNI's acceptance value below $0.5\ \mathrm{W\,m^{-2}} + 3\times10^{-3}\,c_\mathrm{max}$; $|F_i / F_t - 1| < 10^{-2}$ at every level.
    - Test id: `tests/integration/test_slow_agni_skin_balance.py::test_hot_thick_column_carries_the_skin_flux_within_the_acceptance_bound`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_skin_balance.py --validation-plots`
    - Tier: slow, timeout 3600 s; the unit tier checks the consistency of the stored file with `tests/atmos_clim/test_agni.py::test_stored_skin_balance_profile_lies_inside_its_bound_at_3e_3_and_outside_at_3e_2`.

## Levels at the surface

**Why this check exists.** A hot planet close to the balance with its star loses the small difference of 2 large fluxes. In a thin atmosphere the gas just above the surface sets this difference: it cools by about 45 K within the lowest 20 % of the pressure. With 50 evenly spaced levels, 1 layer covers this step, and the net heat loss comes out much too small. The test fails when AGNI ignores `surf_level_density`, or puts the extra levels at another place in the column.

**What it tests.** The test solves 1 atmosphere of 73 bar above a surface at 2662 K on 3 grids:

- 50 evenly spaced levels, the default,
- 72 levels with `surf_level_density = 5.5` ([where AGNI puts its levels](../../Explanations/model.md#where-agni-puts-its-levels)),
- 200 levels with the same density, the finest grid.

The state is that of a super-Earth of 2.1 Earth masses at a melt fraction of 10 %, with an atmosphere of 59 % S$_2$, 21 % SO$_2$, 11 % H$_2$O, 4 % H$_2$ and 4 % H$_2$S. The surface has a fixed temperature. The star is a black body at 5632 K, whose flux of 1.525 MW m$^{-2}$ at the planet puts the column near the balance. The heat loss on 72 levels must agree with that on the finest grid to within 15 %, and its error must be below 20 % of the error of 50 even levels. The even levels must miss the finest grid by more than 50 %.

**How we know the right answer.** The reference is the same model on a finer grid, so the case checks the resolution and not the physics. Above the thin layer at the surface, the levels are 2.8 times closer on the finest grid than on the grid under test. The even grids rise towards the same value: 104, 486 and 739 W m$^{-2}$ with 50, 100 and 200 levels, against 921 W m$^{-2}$ on the finest grid. A straight line in the inverse number of levels through the last 2 grids of each series gives a limit of 992 W m$^{-2}$ for the even levels and 982 W m$^{-2}$ for the dense ones, so the finest grid is still about 6 % below the limit.

**Why it matters.** The net heat loss sets how fast the magma ocean freezes. Near the balance with the star, an error of the grid changes the time that a planet needs for its last cooling.

![Net heat loss against the number of levels, and temperature above the surface for 3 grids](../../assets/validation/atmos_clim_agni_surface_levels.svg#only-light){ width="100%" }
![Net heat loss against the number of levels, and temperature above the surface for 3 grids](../../assets/validation/atmos_clim_agni_surface_levels_dark.svg#only-dark){ width="100%" }

**How to read the plot.** The left panel shows the net heat loss in W m$^{-2}$ against the number of levels. Circles are even levels, squares are levels with a density of 5.5 at the surface. The band is the test limit of 15 % around the finest grid. The test asserts that the square at 72 lies in the band and that the circle at 50 lies far below it; the other points are context. The right panel shows the temperature in K against the pressure divided by the surface pressure, with the surface at the bottom. Each mark is a level; the finest grid is a line without marks. The plot draws stored solves (`tests/data/agni_surface_levels.json`); the test solves its 3 grids again and compares the heat loss with the stored one to 10 W m$^{-2}$.

**Known limit.** The error of a grid in W m$^{-2}$ hardly changes with the starlight: it was 111 W m$^{-2}$ with 72 dense levels and 817 W m$^{-2}$ with 50 even levels here, and 109 and 806 W m$^{-2}$ with a stellar flux 1.1 % higher (measured once, not by a test). So the relative error of each grid grows as the planet gets closer to the balance. The case has 1 state with a fixed surface temperature. In a coupled run the surface temperature reacts to the heat loss, which corrects a part of the error of a coarse grid. The option is of use for a surface pressure below about 100 bar near the balance with the star. In 38 cooling columns of 189 bar to 151,000 bar, the heat loss on 50 even levels was within 4 % of that on 200 even levels, except in 1 column at 2027 bar with 9 % (measured once, not by a test).

??? info "Test details"
    - Reference: the same column with 200 levels and `surf_level_density = 5.5`.
    - Tolerance: $|F_{72} / F_{200} - 1| \le 0.15$, $|F_{72} - F_{200}| < 0.2\,|F_{50} - F_{200}|$, and $0 < F_{50} < 0.5\,F_{200}$ for the even grid.
    - Test id: `tests/integration/test_slow_agni_surface_levels.py::test_levels_at_the_surface_give_the_heat_loss_of_the_finest_grid`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_slow_agni_surface_levels.py --validation-plots`
    - Tier: slow, timeout 3600 s.

## Gas opacity near the transparent limit

**Why this check exists.** A thin gas can still absorb radiation. Ignoring absorption can change the sign of the heat flux. For steam at 0.1 bar with a reference temperature of 800 K, the full column gives a net flux of about -3.60 kW/m² and the transparent column gives +7.82 kW/m². A negative flux heats the planet.

**What it tests.** Each pair compares a full column with a transparent column at the same gravity, stellar spectrum and magma temperature. The reference temperature is the surface temperature of the transparent solution, either 800 K or 1680 K. The three gases are water vapour, carbon dioxide and hydrogen. Each full column uses 64 Proudspire bands and continuum absorption. Each column starts isothermal. Rayleigh scattering, rainout and oceans are off.

**How we know the right answer.** The heat through the surface layer is its conductivity times the temperature drop divided by its thickness. The outgoing net flux at the top must agree with this heat flux within the accumulated solver residuals. The [skin balance check](#energy-balance-of-a-hot-thick-column) gives the bound. One test checks the stored fluxes against this bound. A second test runs AGNI again for one of the 30 full columns, steam at 800 K and 0.01 bar, and compares the net flux with the stored one. There the full column has a net flux of 2.19 kW/m² and the transparent column 7.82 kW/m², so a solve that ignores the opacity fails. The separate grid test runs AGNI at the limit and on either side of it.

**Why it matters.** At 0.0001 bar, steam reduces the net outward flux by 7.07% at 800 K and 3.69% at 1680 K. Carbon dioxide reduces it by 8.87% and 1.79%. The resulting surface temperature affects the heat loss from the interior.

![Flux and surface temperature changes for three pure gases](../../assets/validation/atmos_clim_agni_transparency.svg#only-light){ width="100%" }
![Flux and surface temperature changes for three pure gases](../../assets/validation/atmos_clim_agni_transparency_dark.svg#only-dark){ width="100%" }

**How to read the plot.** The horizontal axis gives the full column's surface pressure in bar. The leftmost points mark the default limit. The upper panels show the difference in net upward flux (full minus transparent) as a percentage of the transparent net flux; a positive value means a larger outward flux, and a value below -100% means that the full column heats the planet. The lower panels show full minus transparent surface temperature in kelvin; a positive value means a hotter surface in the full solution. The vertical scales are linear near zero and logarithmic farther away. The test checks the energy balance of each column. For steam at 800 K, it also checks that the full column cools the planet at 0.0001 bar and heats it at 0.1 bar.

**Known limit.** These pairs cannot give a pressure at which every gas is transparent.

- **Hot hydrogen.** A static molecular hydrogen column at 1680 K cannot extend to the specified top pressure on this planet. The pressure work of ideal molecular hydrogen, $(R_g / \mu) \int T\,\mathrm{d}\ln p$ from the top at 1e-10 bar to 10 Pa, is 1.70 times the difference in gravitational potential between the surface and the Hill radius of 1.5e8 m. Here $R_g$ is the gas constant, $\mu$ the molar mass, and the mean of $T$ over $\ln p$ is 1667 K. These pairs test the numerical calculation only.
- **Radial grid.** The columns `bound_full` and `bound_transparent` in the data file record AGNI's radial step check. A false value flags a problem with the radial grid even if the energy solver converges. The full hydrogen columns at 1680 K fail this check at 0.03 and 0.01 bar.
- **Initial grid.** At 0.1 bar the transparent hydrogen columns at 800 K and 1680 K retain warnings about the radial extent of the initial grid. The flags clear when AGNI calculates the layer properties again on the final grid.
- **Cold columns with condensation.** Rainout and oceans are off in all pairs, and no pair is colder than 800 K. A column of pure water vapour at 0.01 bar with rainout and oceans on, above magma at 300 K, fails in all 3 solve attempts, and the run stops. The same column at 0.2 bar fails too. With rainout and oceans off, the column at 0.01 bar converges. `psurf_thresh = 0.1` avoids the failure below 0.1 bar, because the column is then transparent. These columns have the settings of `input/dummy.toml` with AGNI and 64 Proudspire bands, `surf_state = "skin"` with a skin 0.01 m thick and a conductivity of 2 W/(m K), a first surface temperature of 300 K, a surface albedo of 0.1, a radius of 6371 km and a gravity of 9.81 m/s². The star is a blackbody of 5772 K with an instellation of 1361 W/m². They were solved once, not by a test.
- **Small differences.** For weak absorbers the difference can be comparable to the solver tolerance. For hydrogen it can be smaller than the uncertainty from the residuals, so its sign alone does not establish a change in cooling rate or in surface temperature. The flux through the surface layer in place of the flux at the top changes the reductions at 0.0001 bar to 7.16% and 3.75% for steam and to 9.32% and 2.00% for carbon dioxide.

??? info "Test details"
    - Reference: [30 pairs of AGNI columns](https://github.com/FormingWorlds/PROTEUS/blob/main/tests/data/atmos_clim/agni_transparency.csv). The flux unit is W/m². The calculations use AGNI 1.15.2 and a 50-cell grid. The pressure label refers to the full column. The transparent column spans 1 to 1.1 times the top pressure of 1e-10 bar.
    - Source of the data: `python tools/verification/agni_transparency/solve_pairs.py H2 800 0.1 0.03 0.01 0.001 0.0001` solves the 5 rows of 1 gas and 1 reference temperature and prints them in the column order of the file. The script holds the configuration of both kinds of column. `psurf_thresh` is 1e-5 bar for the full column and 1 bar for the transparent column. The stored columns were solved on Linux with AGNI commit a0647c83, SOCRATES 2603.10 and MORS 26.12.25. A repeat of all 30 rows on macOS gave the same transparent columns to 1e-11 W/m². The full columns agreed to 0.12 K and 21 W/m², inside the tolerance of each solve.
    - Boundary condition: a fixed surface temperature gives the transparent flux. Add this flux times 0.01 m divided by 2 W/(m K) to the reference temperature to obtain the magma temperature. Solve both columns with this magma temperature.
    - Planet: mass 5.97e24 kg, radius 6798 km, surface gravity 8.62 m/s², instellation 6.46e4 W/m², zenith angle 48.19°, instellation factor 0.375, albedo and surface albedo 0.1. The spectrum is that of a star of 1 solar mass at an age of 10 Myr: a PHOENIX model up to 2.5 μm and a black body above, from MORS 26.12.25 ([the light of the star](../../Explanations/star_light.md)).
    - Tolerance: the recorded residual $r$ must be below 0.5 W/m² plus 0.003 times the largest absolute net flux at the deepest 4 levels. For a full column, $r$ is the fourth norm of the 50 flux differences and the lower boundary residual, and the mismatch between the top flux and the skin flux must be at most $51^{3/4}\,r$. For a transparent column, the mismatch must equal $r$ to 1e-6 W/m². The transparent surface must recover its reference temperature to 0.001 K.
    - Tolerance of the live column: 135 W/m² for the net flux. This is the largest mismatch between the top flux and the skin flux that AGNI can accept in 1 solve of this column, $51^{3/4}\,r$ with $r$ = 7.1 W/m². It is 2.4% of the difference between the full and the transparent flux. The skin flux of the solve must agree with its top flux to $51^{3/4}\,r$, with the residual $r$ of that solve. The scatter between solves was measured and is smaller. In single solves on macOS, a tolerance 25 times smaller moved the flux by 3.2 W/m², and first surface temperatures of 750 to 900 K moved it by at most 3.7 W/m².
    - Test id: `test_agni_transparency_pairs` checks the stored columns. `test_live_steam_column_matches_its_stored_row` solves one of them. `test_real_agni_grid_at_transparency_limit` checks the live solver selection and grid at 10 Pa and the adjacent pressures.
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_integration_agni_transparent_limit.py tests/integration/test_integration_agni_transparency_pairs.py --validation-plots`. The live column needs the PHOENIX spectra (`proteus get phoenix --feh 0.0 --alpha 0.0`).

### Coupled runs across the limit

An Earth-mass planet at 0.1 au from a solar-mass star loses its atmosphere through escape. The runs use Proudspire 64, a hydrogen inventory of 0.01 ppm by mass in the mantle and an escape stop pressure of 0.0000999 bar. These numbers were measured once, not by a test.

**Limit at 0.0001 bar.** Two runs start from the same state at 2082 yr and use the same time steps of at most 40 yr. One run has the default limit, so its column is full until the surface pressure falls below 0.0001 bar. The other run has `psurf_thresh = 0.1`, so its column is transparent at every step. The atmosphere is oxygen with some helium. After 2082 yr each full column passes the acceptance test of AGNI, and the flux of each transparent column equals the flux through the surface skin to 9 W/m².

| Time (yr) | Surface pressure (bar) | `F_atm`, default limit (W/m²) | `F_atm`, transparent (W/m²) | `T_surf`, default limit (K) | `T_surf`, transparent (K) |
|---|---|---|---|---|---|
| 2121.8 | 0.000129 | 225725 | 225372 | 1471.43 | 1470.28 |
| 2153.8 | 0.000116 | 223311 | 223453 | 1467.75 | 1467.32 |
| 2193.8 | 0.000102 | 221010 | 221110 | 1464.17 | 1463.67 |
| 2233.8 | 0.000090 | 218795 | 218795 | 1460.04 | 1460.04 |

At the last step above the limit the full column has a flux 0.05% lower and a surface 0.50 K hotter than the transparent column. The flux difference of 100 W/m² is smaller than the solver tolerance of about 660 W/m², so its sign has no physical meaning. Over the step across the limit the planet itself cools: `F_atm` falls by 1.0% in both runs. The change of solver at the limit is too small to see in these runs. They do not give its value at exactly 0.0001 bar.

**Limit at 0.1 bar.** With `psurf_thresh = 0.1` the surface pressure falls from 0.114 to 0.0814 bar between 122 and 282 yr. `F_atm` falls by 2.4% and `T_surf` falls by 10.5 K. The atmosphere solve at 122 yr did not converge (`atm_converged = -1`). These differences include the evolution of the planet over the step and the error in the first atmosphere, so they cannot isolate the effect of the solver change.

**Known limit.** The runs cover one planet with an oxygen atmosphere. The column pairs above show the effect for steam, carbon dioxide and hydrogen.

## The second attempt in AGNI

**Why this check exists.** If the estimate omits the skin thickness, AGNI starts its next attempt with a column that can be much too cold.

**What it tests.** The [retry test](../../Tutorials/earth_analogue.md#check-a-second-atmosphere-attempt) sets a grey AGNI column to the [skin estimate](../../Explanations/coupling_loop.md#how-agni-starts-a-second-attempt). It checks the temperature that PROTEUS assigns to the surface, every cell centre and every edge. The test uses steam with the melt temperature and pressure of each recorded case. The estimate ignores the gas composition. AGNI starts its own surface temperature 1 K above the lowest cell centre.

**How we know the right answer.** Black-body emission equals conduction through the skin at just one temperature. The test finds this temperature by bisection with the Stefan-Boltzmann constant used in AGNI. For melt at 4227 K, the answer is about 1724 K. Omitting the skin thickness gives only 598 K.

**Why it matters.** A retry can recover a usable heat flux for the interior.

<figure markdown="span">
![Differences from the logged estimates, first call times and dry oxygen errors](../../assets/validation/atmos_clim_agni_retry.svg#only-light)
![Differences from the logged estimates, first call times and dry oxygen errors](../../assets/validation/atmos_clim_agni_retry_dark.svg#only-dark)
<figcaption>Absolute differences from the rounded retry temperatures in the log (a), time for the first call in case 26 (b) and errors in surface temperature (c) and net flux (d) for the dry column. Case 26 has 1 Earth mass and 99% oxygen by volume. The dry column has 90.3% oxygen at 0.1 bar.</figcaption>
</figure>

**How to read the plot.** Panel (a) checks the absolute difference between each test temperature and the estimate in the run log. Rounding to 3 decimal places allows a difference of 0.5 mK. The other panels show recorded runs. Panel (b) compares the time for a failed first call with a grey retry and a successful one with a skin retry. Panels (c) and (d) show absolute errors in surface temperature and net flux relative to the tighter dry oxygen solve. The bars compare a single solve from 1500 K with the result of attempt 3 after a failed skin retry. Bars below the dashed lines meet the targets.

**Known limit.** The skin estimate led to convergence on attempt 2 in only 1 of the 2 thin columns. Neither case tests a retry in a thick atmosphere. The runs missed the targets of half the time, 0.1 K and 0.1%.

- **Case 26.** At 0.86 bar, the first attempt reached the iteration limit. With the grey retry, attempts 2 and 3 reached the time limit of 900 s each. With the skin estimate, attempt 2 succeeded. The first call took 1515 s instead of 2676 s, a 43% reduction against a target of 50%. This single pair does not measure a general speed gain. The run with the grey retry rejected 1 of 6 complete calls through 12 yr. The skin run rejected none of 9 through 280 yr. Later calls follow different trajectories. PALEOS clamps a temperature outside its table and CALLIOPE extrapolates the oxygen buffer. This case tests the solver, not the physics of this planet.
- **Dry oxygen.** The skin retry ran out of time. Attempt 3 converged. The full call took 2266 s against 338 s for one solve from 1500 K. The initial profiles differ. The surface was 0.90 K cooler and the net flux 0.22% lower than the reference. The default relative tolerance of 0.003 applies to the flux residuals. It does not guarantee 0.1% accuracy in the net flux. The reference starts at 1500 K with both solver tolerances 100 times tighter, giving 1683.193 K and 396021 W m$^{-2}$. At default tolerances the same isothermal start gave a surface 0.99 K cooler and a flux 0.24% lower. Both starts missed both targets, so this comparison cannot attribute the errors to the retry. The original dry adiabatic start with the grey retry ran out of time.

**First-attempt results.** For the same input, a successful first attempt keeps the temperature and flux bit for bit, except when the [bottom cell bound](../../Reference/lid_coupling.md#agni-start-temperatures) changes the start. In a coupled Earth run, the first 5 calls agreed exactly. On call 6 at 10 yr, pressure fell from 169.64 to 169.44 bar. Both solves took 1 step without a retry. The surface temperature changed by $-5.5\times10^{-5}$ K and the net flux by $+0.011$ W m$^{-2}$. Of 83 numeric profile fields, 42 differed. The dry carbon dioxide and 270 bar steam controls agreed bit for bit in all 83 fields. These controls converged on attempt 1.

??? info "Test details"
    - Reference: Stefan-Boltzmann emission and conduction through a 0.01 m skin of conductivity 2 W m$^{-1}$ K$^{-1}$. The recorded comparisons in `tests/data/agni_skin_balance/agni_retry.csv` use the default solver tolerances of 0.5 W m$^{-2}$ and 0.003, both divided by `tolerance_divisor`. Empty fields denote a rejected solution.
    - Tolerance: the two fluxes at the PROTEUS estimate agree to $10^{-12}$ relative. The test also compares the root from `const_sigma` with the one from the Stefan-Boltzmann constant in AGNI. The hotter root receives less heat by conduction. Thus the ratio of the hotter to the cooler temperature cannot exceed $(\sigma_\mathrm{large}/\sigma_\mathrm{small})^{1/4}$. The test allows another $10^{-8}$ K for numerical error. The logged temperatures have a resolution of 0.001 K, so the allowed difference from the log is 0.0005 K.
    - Test id: `tests/integration/test_integration_agni_retry.py::test_skin_retry_balances_emission_and_conduction`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest tests/integration/test_integration_agni_retry.py -m reference_pinned --validation-plots`
    - In `tests/atmos_clim/test_agni.py`, `test_first_skin_attempt_needs_no_isothermal_profile` replaces the solver with a stand-in and checks that PROTEUS returns the result of a successful first attempt byte for byte. It does not test whether AGNI itself repeats a solve exactly. `test_skin_estimate_follows_the_conductance_of_the_row` checks the estimate for a thicker skin and under a partial lid. `test_pressure_drop_keeps_the_hot_bottom_cell` and `test_small_pressure_drop_logs_only_a_changed_start` check the bound.

## Coverage

The integration test checks the starting profile. Its comparison with the logged temperatures checks the value of the Stefan-Boltzmann constant independently of the bound on the root ratio. The unit test `test_agni_retry_comparisons_distinguish_the_accepted_attempt` checks the recorded inputs, times, accepted outputs and errors. The unit tests check when the retry runs and when the pressure bound changes the lowest cell.

Besides the values in the cases, the grey-gas test and the banded test both run the shared asserts of `_assert_blackbody_limit`, each at its own tolerance. They assert that `F_olr` is positive, between 1e4 and 1e5 W m$^{-2}$ at 1000 K, and rises with the surface temperature. They also assert that the upward longwave flux is the same at the top and at the bottom of the column, that the net upward flux `F_atm` equals `F_olr`, and that the reflected flux `F_sct` is 0, as there is no stellar flux.

The energy-balance test also asserts that:

- the solve converged and is not the transparent branch;
- PROTEUS passes AGNI the skin boundary condition, and the column has 51 residuals;
- AGNI holds the skin ($k$ = 2 W m$^{-1}$ K$^{-1}$, $d$ = 1 cm), interior mass, rotation period and Hill radius of the helpfile row;
- every layer is gravitationally bound, and the gravity at every level equals $G M_\mathrm{int}/r^2$ within 1 %, with $G$ the gravitational constant, $M_\mathrm{int}$ the interior mass and $r$ the radius of the level;
- `F_atm` equals the flux of the top level, and the AGNI skin flux equals the one from the helpfile row;
- $F_t$ lies between 1e4 and 1e6 W m$^{-2}$;
- $c_\mathrm{max}$ is below 1.0086 $F_t$ + 1.43 W m$^{-2}$, the largest value that acceptance at rtol 3e-3 and atol 0.5 W m$^{-2}$ allows; this follows from the acceptance value and checks the derivation, which keeps the bound below 0.06 $F_t$ for $F_t$ above 1e4 W m$^{-2}$.

A unit test checks that the stored file is consistent, without a solve: the acceptance value of each stored profile, computed from the stored fluxes, is below the threshold of its own tolerance, and each profile lies inside or outside the bound, and another one that `_solve_energy` hands AGNI the configured `solution_atol` and `solution_rtol`.

## Scope and limits

Only the recorded runs test whether a second attempt converges. They use 64 bands of the Proudspire spectral file with continuum absorption enabled in a separate configuration. The grey test does not use this spectral file. These runs ended an attempt after 900 s. PROTEUS now ends an attempt after a number of steps, 200 in the first 3 iterations, so a repeat can give other times and other failed attempts. Timings also depend on the machine.

The transparent cases constrain the surface boundary condition, the band
integration and the flux plumbing. The energy-balance case constrains what the
default tolerance of the energy-conserving solver allows, and the flux balance
of the accepted profile to 1e-2 of the skin flux, at 1 state; it does not check
the temperature profile itself. No case
constrains the treatment of gas opacity, convection or condensation, which have
no closed-form reference at the conditions PROTEUS runs. The banded case builds its spectral file from
FWL_DATA and skips when that file is absent.

## Last verified

- Levels at the surface, 2026-12-29.
- Absorbed starlight, 2026-12-25.
- Paired columns and live steam column, 2026-12-26.
- Transparent emission and pressure grid, 2026-12-20.
- Hot, thick column, 2026-12-04.
- Retry profile and recorded comparisons, 2026-12-25.

[^cite-nicholls2025]: H. Nicholls, R. T. Pierrehumbert, T. Lichtenberg, L. Soucasse, S. Smeets, *[Convective shutdown in the atmospheres of lava worlds](https://doi.org/10.1093/mnras/stae2772)*, Monthly Notices of the Royal Astronomical Society, 536, 2957-2971, 2025. [SciX](https://scixplorer.org/abs/2025MNRAS.536.2957N/abstract).
