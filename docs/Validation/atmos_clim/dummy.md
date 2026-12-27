# dummy.py Validation

## What this page checks

The dummy atmosphere is a fast stand-in for a full climate model: it turns a surface temperature and the starlight into the heat flux that leaves the planet. This page checks how much of the starlight a surface with an albedo keeps. The right answer comes from the energy balance of a bare surface, and from AGNI, the radiative-convective atmosphere model of PROTEUS, with an atmosphere that lets all light through.

## Source under test
`src/proteus/atmos_clim/dummy.py` (`_fluxes`, `RunDummyAtm`)

## Reference-pinned tests

| Test ID | Reference | What is pinned |
|---|---|---|
| `test_integration_agni_transparent_limit::test_dummy_atmosphere_keeps_the_light_of_a_transparent_column` | Energy balance of a surface, and AGNI with the SOCRATES two-stream solver | At surface albedos of 0, 0.1 and 0.6 the dummy atmosphere and a transparent AGNI column keep 1 minus the albedo of the incident starlight (absolute 1e-6) |

## Starlight that the surface keeps

**Why this check exists.** A surface with albedo $a$ reflects the share $a$ of the light that reaches it and keeps $1 - a$. A code that takes the albedo off the incident light and then also subtracts the reflected light counts it twice. The surface then keeps only $1 - 2a$, without an error message.

**What it tests.** The dummy atmosphere and AGNI get the same planet: a surface at 1000 K and a stellar flux of 5444 W m$^{-2}$, of which 1089 W m$^{-2}$ reach the surface. AGNI has a thin column of steam in its transparent mode, which removes the opacity of the gas, and solves the bands of the spectral file with SOCRATES. At surface albedos of 0, 0.1 and 0.6 the test takes the absorbed starlight as `F_olr` minus `F_atm`, the outgoing longwave flux minus the net upward flux. It divides this by the light that reaches the surface. It also compares the reflected flux `F_sct` with $a$ times that light.

**How we know the right answer.** Light that meets an opaque surface is either reflected or absorbed, so the 2 shares add up to 1. With no gas opacity nothing else takes up light on the way. AGNI finds the same shares from its own radiative transfer, with code that the dummy atmosphere does not use.

**Why it matters.** The absorbed starlight offsets part of the heat loss of the planet. At $a$ = 0.1 an albedo counted twice removes 11 % of the absorbed light, so a magma ocean close to its star cools too fast.

![Share of the starlight that the surface keeps against the surface albedo](../../assets/validation/atmos_clim_dummy_kept_light.svg#only-light){ width="80%" }
![Share of the starlight that the surface keeps against the surface albedo](../../assets/validation/atmos_clim_dummy_kept_light_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the surface albedo $a$ and the y-axis the absorbed share of the starlight that reaches the surface. The solid line is $1 - a$. The dashed line is $1 - 2a$, the result of an albedo counted twice. The hollow squares are AGNI and the filled circles the dummy atmosphere. A pass means that both lie on the solid line (absolute 1e-6).

**Known limit.** The dummy surface emits with emissivity 1 at every albedo, and AGNI emits with $1 - a$. The test therefore compares the starlight and not the net flux. It needs the default spectral file, Proudspire 64, in `FWL_DATA` and skips without it.

??? info "Test details"
    - Reference: energy balance of an opaque surface, absorbed share 1 - a (analytical limit), and AGNI with SOCRATES (cross-code check).
    - Tolerance: absolute 1e-6 on each share of the incident light.
    - Test id: `tests/integration/test_integration_agni_transparent_limit.py::test_dummy_atmosphere_keeps_the_light_of_a_transparent_column`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_integration_agni_transparent_limit.py --validation-plots`

## Other checks of the dummy fluxes

These tests have no plot: each compares a returned number with a closed form.

| Test id | Reference | Scope |
|---|---|---|
| `tests/atmos_clim/test_atmos_clim.py::test_rundummyatm_counts_the_surface_albedo_once` | $F_\mathrm{atm} = \sigma \lbrack(1 - \gamma) T\rbrack^4 - (1 - a) F_\downarrow$ | Surface at the magma temperature, albedo 0, 0.1, 0.3 and 1, relative 1e-13 |
| `tests/atmos_clim/test_atmos_clim.py::test_rundummyatm_skin_balance_counts_the_surface_albedo_once` | The heat conducted through the skin equals that net flux | The same albedos, relative 1e-7 |
| `tests/atmos_clim/test_atmos_clim.py::test_rundummyatm_without_shortwave_reports_the_olr_and_albedo_zero` | No starlight, no reflected flux | Albedo 0.3, relative 1e-13 |

## Last verified
2026-12-27
