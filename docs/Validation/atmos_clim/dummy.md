# Validation: the starlight that the dummy surface keeps

## What this page checks

The dummy atmosphere is a fast stand-in for a full climate model. It turns a surface temperature and the starlight into the heat flux that leaves the planet. This page checks how much starlight its surface keeps, given the albedo (the share of the light that the surface reflects). We run the code on a case with a known answer, from the energy balance of a bare surface and from AGNI, the radiative-convective atmosphere model of PROTEUS. If this part were wrong, the net flux `F_atm`, and with it the cooling of the planet, would be wrong. The case below says why the check exists, what it tests, how we know the right answer and why it matters. A table lists the other tests.

## Source under test
`src/proteus/atmos_clim/dummy.py` (`_fluxes`, `RunDummyAtm`)

## Starlight that the surface keeps

**Why this check exists.** A surface with albedo $a$ reflects the share $a$ of the light that reaches it and keeps $1 - a$. A code that takes the albedo off the incident light and then also subtracts the reflected light counts it twice. The surface then keeps only $1 - 2a$, without an error message.

**What it tests.** The dummy atmosphere and AGNI get the same planet:

- a surface at 1000 K;
- a stellar flux of 5444 W m$^{-2}$;
- of that flux, 1089 W m$^{-2}$ reach the surface, after a planetary albedo of 0.2, the factor `orbit.s0_factor` = 0.375 and a zenith angle of 48.19°.

AGNI has a thin column of steam in its transparent mode, which removes the opacity of the gas, and the dummy atmosphere is transparent too, with $\gamma$ = 0 ($\gamma$ is the factor that lowers its radiating temperature). AGNI solves the bands of the spectral file with SOCRATES, a radiative transfer code.

The test uses surface albedos $a$ of 0, 0.1 and 0.6 ($a$ is $\alpha_s$ on the [Dummy modules](../../Explanations/dummy_modules.md) page). For each model it takes 2 fluxes:

1. the absorbed starlight, `F_olr` (outgoing longwave flux) minus `F_atm` (net upward flux);
2. the reflected starlight, `F_sct`.

It divides each by the light that reaches the surface. The results must be $1 - a$ and $a$.

**How we know the right answer.** Light that meets an opaque surface is either reflected or absorbed, so the 2 shares add up to 1. With no gas opacity nothing else takes up light on the way. AGNI finds the same shares from its own radiative transfer, with code that the dummy atmosphere does not use.

**Why it matters.** The absorbed starlight offsets part of the heat loss of the planet. At $a$ = 0.1 an albedo counted twice removes 11 % of the absorbed light, so a magma ocean close to its star cools too fast.

![Share of the starlight that the surface keeps against the surface albedo](../../assets/validation/atmos_clim_dummy_kept_light.svg#only-light){ width="80%" }
![Share of the starlight that the surface keeps against the surface albedo](../../assets/validation/atmos_clim_dummy_kept_light_dark.svg#only-dark){ width="80%" }

*Absorbed share of the starlight against the surface albedo, for AGNI and the dummy atmosphere.*

**How to read the plot.** The x-axis is the surface albedo $a$ and the y-axis the absorbed share of the starlight that reaches the surface; both have no unit. The test asserts the hollow squares (AGNI) and the filled circles (dummy atmosphere). The solid line is $1 - a$. The dashed line, $1 - 2a$, is context: it shows an albedo counted twice. A pass means that squares and circles lie on the solid line (absolute 1e-6, too small to see). The plot does not show the reflected share, which the test compares with $a$.

**Known limit.** The dummy surface emits with emissivity 1 at every albedo, and AGNI emits with $1 - a$. The test therefore compares the starlight and not the net flux.

??? info "Test details"
    - Reference: energy balance of an opaque surface, absorbed share 1 - a (analytical limit), and AGNI with the SOCRATES two-stream solver (cross-code check).
    - Tolerance: absolute 1e-6 on shares of the incident light. The absorbed share of AGNI is compared with 1 - a, that of the dummy atmosphere with AGNI, and each reflected share and reported albedo with a.
    - Needs: Julia with AGNI, and the default spectral file, Proudspire 64, in `FWL_DATA`. The test skips without the file, and also when `PROTEUS_CI_NIGHTLY=1` is not set.
    - Test id: `tests/integration/test_integration_agni_transparent_limit.py::test_dummy_atmosphere_keeps_the_light_of_a_transparent_column`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/integration/test_integration_agni_transparent_limit.py --validation-plots`

## Other checks of the dummy fluxes

These tests have no plot: each compares a returned number with a closed form. $F_\mathrm{atm}$ is the net upward flux and $F_\downarrow$ the starlight that reaches the surface, both in W m$^{-2}$. $T$ is the surface temperature (K), $\sigma$ the Stefan-Boltzmann constant, and $\gamma$ (`atmos_clim.dummy.gamma`) the factor that lowers the radiating temperature.

| Test id | Reference | Scope |
|---|---|---|
| `tests/atmos_clim/test_atmos_clim.py::test_rundummyatm_counts_the_surface_albedo_once` | $F_\mathrm{atm} = \sigma \lbrack(1 - \gamma) T\rbrack^4 - (1 - a) F_\downarrow$ | Surface at the magma temperature, albedo 0, 0.1, 0.3 and 1, relative 1e-13 |
| `tests/atmos_clim/test_atmos_clim.py::test_rundummyatm_skin_balance_counts_the_surface_albedo_once` | The heat conducted through the surface skin equals that net flux; reflected flux and albedo as above | Albedo 0, 0.1, 0.3 and 1, relative 1e-7 on the conducted heat |
| `tests/atmos_clim/test_atmos_clim.py::test_rundummyatm_without_shortwave_reports_the_olr_and_albedo_zero` | No starlight, no reflected flux | Albedo 0.3, relative 1e-13 |
| `tests/atmos_clim/test_atmos_clim.py::test_rundummyatm_prevent_warming_floors_a_warming_net_flux` | A negative net flux is held at 1e-8 W m$^{-2}$ with `planet.prevent_warming`, and kept without it | Albedo 0.9, relative 1e-12 |
| `tests/atmos_clim/test_atmos_clim.py::test_rundummyatm_fixed_flux_returns_the_same_quantities_as_the_grey_body` | Same output keys as the grey body; gravity at the transit radius follows the inverse-square law | Fixed flux of 250 W m$^{-2}$, 8 scale heights, Hill radius 6.6e6 m, relative 1e-12 |

Command: `pytest tests/atmos_clim/test_atmos_clim.py -k rundummyatm`

## Last verified
2026-12-27
