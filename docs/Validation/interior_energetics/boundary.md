# Heat loss and melting in the boundary interior model

## What this page checks

This page checks the boundary interior model in `src/proteus/interior_energetics/boundary.py` (`interior_energetics.module = "boundary"`),
which follows the energy balance of Schaefer et al. (2016)[^cite-schaefer2016].
It represents the mantle with a single potential temperature $T_p$ (K).
Each test runs the code on a case with a known answer, from an analytical limit or a second calculation.
The checks cover the heat capacity, the heat of melting, the viscosity for the tides, the melt fraction at the top of the mantle, the tidal heating and the structure re-solve.
A fault in one of them can change how fast the mantle cools in a run.

## Checks and their sources

The table lists the `reference_pinned` tests. The [common helpers page](common.md)
covers radioactive decay and the position of the solidification front.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_energetics/test_boundary.py::test_adiabat_isothermal_limit_reproduces_the_linear_cooling_rate` | Cross-implementation: the solidification-front energy balance of Schaefer et al. (2016), section 2, as implemented by the linear melt model with `sensible_heat = "whole"` | With no adiabatic gradient, pressure-independent melting curves and a uniform density, the adiabat melt model's heat capacity must equal `M (c_p + L / (T_liq - T_sol))` and its cooling rate must equal the linear model's. Guards against charging only the molten part's sensible heat, dropping the latent term, and a scale or sign slip. | 2026-11-13 |
| `tests/interior_energetics/test_boundary.py::test_core_heat_capacity_is_added_only_when_requested` | Closed form: core heat capacity `core_heatcap * M_core` lumped with the mantle, as in the dummy backend | With `include_core_heat_capacity` the heat capacity gains 450 J kg-1 K-1 x 2e24 kg = 9.0e26 J/K whatever the melt state, so a wholly molten mantle holds 5.7e27 J/K; the reported `Cp_eff` stays the mantle's own. On an isothermal mantle T_cmb follows T_p one to one. | 2026-11-13 |
| `tests/interior_energetics/test_boundary.py::test_default_heat_of_melting_in_the_linear_mantle` | [Linear melt fraction](#heat-released-by-the-linear-melt-model), `L + c_p (T_liq - T_sol) / 2` | Checks the default heat of melting (`L = 4 MJ/kg`) and the heat released per kilogram as the mantle freezes with `sensible_heat = "molten"`. | 2026-12-30 |
| `tests/interior_energetics/test_boundary.py::test_sensible_heat_whole_cools_the_whole_partly_molten_mantle` | Closed form: `c_p M + L M / (T_liq - T_sol)` against `c_p phi M + L M / (T_liq - T_sol)` | Pins 7.46667e27 J/K (`"whole"`) and 6.10987e27 J/K (`"molten"`) on the linear model at 1850.4 K, equal outside the mushy zone, and no jump in sensible heat at the solidus with `"whole"`. The adiabat model gives 7.46667e27 J/K with either setting. | 2026-11-13 |
| `tests/interior_energetics/test_boundary.py::test_tidal_viscosity_kervazo_hands_the_tides_the_dummy_rheology` | Kervazo et al. (2021)[^cite-kervazo2021]: melt-fraction rheology, as `eval_rheoparam` evaluates it | With `tidal_viscosity = "kervazo"` a wholly solid mantle is handed 9.9798e18 Pa s per shell (critical melt fraction 1 - 0.569 of their Table 3) and a wholly molten one 1.0 Pa s, either side of the 1e9 Pa s viscous-block threshold of LovePy; the convective viscosity is unchanged. | 2026-11-10 |
| `tests/interior_energetics/test_boundary.py::test_top_melt_fraction_is_the_top_level_of_the_adiabat` | Cross-implementation: the top level of the full adiabat integration, `AdiabatMeltModel.state(T_p).phi[-1]` | The closed form `(T_p - T_sol,top) / (T_liq,top - T_sol,top)` used with `viscosity_phi = "top"` matches the integrated adiabat and exceeds the mass average, because the mantle freezes from the bottom up. | 2026-11-10 |

## Energy balance

While the mantle is partially molten, Schaefer et al. (2016) charge sensible
heat only to the magma ocean above the solidification radius $r_s$, and add the
latent heat the front releases as it moves:

$$\left\lbrack \tfrac{4}{3}\pi\rho c_p\,(R^3 - r_s^3)
- 4\pi r_s^2 \rho L \frac{\mathrm{d}r_s}{\mathrm{d}T_p}\right\rbrack \frac{\mathrm{d}T_p}{\mathrm{d}t}
= -4\pi R^2 q_m + M_\mathrm{mantle}\,(Q_\mathrm{radio} + Q_\mathrm{tidal}).$$

The linear melt model (`boundary.melt_model = "linear"`, the default) keeps
this form with `sensible_heat = "molten"`, and charges the whole mantle,
$c_p M_\mathrm{mantle}$, with `"whole"`. With a uniform density the molten
mass above the front is $\phi M_\mathrm{mantle}$, so the latent term is
$L M_\mathrm{mantle}\,\mathrm{d}\phi/\mathrm{d}T_p$.

The boundary model uses one heat of melting $L$ for the whole mantle.
Its default, `interior_energetics.latent_heat_of_fusion`, is $4 \times 10^6$ J/kg.
Schaefer et al. (2016) use $4 \times 10^5$ J/kg in Eq. 13.
Their value is close to our estimate of $T\Delta s$ at 1 bar.

### How much heat does the mantle release as it freezes?

The boundary model default of 4 MJ/kg lies between our two estimates of the mean latent heat of the mantle, 3.83 and 5.26 MJ/kg.

**Latent heat.** To estimate the latent heat alone, we can compare the liquid and solid at one temperature.
We use the PALEOS tables for MgSiO$_3$ in Zalmoxis 26.12.28.
At each pressure we compare liquid and solid at the same temperature $T$, halfway between the solidus and liquidus.
Here $\Delta s$ and $\Delta h$ are the specific entropy and specific enthalpy of the liquid minus those of the solid.

| Heat per unit mass (MJ/kg) | 1 bar | 135 GPa | Mantle mean |
|---|---|---|---|
| Temperature times the entropy difference, $T\Delta s$ | 0.47 | 5.63 | 3.83 |
| Enthalpy difference, $\Delta h$ | 0.53 | 7.21 | 5.26 |

The difference $\Delta h - T\Delta s$ is the specific Gibbs energy difference.
It vanishes where the phases coexist in equilibrium on the melting curve.
Our calculation compares separate phase tables at prescribed temperatures.
It does not impose equality of Gibbs energy, even at the tabulated liquidus.
This comparison does not establish the cause of the difference.

**Latent and sensible heat.** Aragog 26.12.28 evolves specific entropy $s$.
In a cell of mass $m$, the net heating power is $mT\,\mathrm{d}s/\mathrm{d}t$.
The solver uses the local temperature at each evaluation.
For a drop from $s_1$ to $s_2$ at fixed pressure $P$, the change in heat content of each cell is $m\int_{s_1}^{s_2}T(P,s)\,\mathrm{d}s$.
Aragog sums these negative changes over the cells.
To find the heat released, we reverse the sign of the sum.
From liquidus to solidus the mantle releases a mean of 5.45 MJ/kg, including sensible heat.
At constant net heat loss, the latent heat alone takes 27 % less time to escape for 3.83 MJ/kg than for 5.26 MJ/kg.
The total time to freeze also depends on the sensible heat and the evolution of the surface flux.

??? info "How we calculated the mantle means"

    We used the default Zalmoxis correction (`debye893`) for bridgmanite and post-perovskite.
    We sampled 1 bar and every 1 GPa from 1 to 135 GPa.
    We used the nearest pressure in the pressure-temperature table, with a relative difference below 0.8 %.
    We interpolated the solid properties at $T$ and the liquid properties at 1.01 times the liquidus temperature.
    Where the liquid table did not reach this temperature, we used its nearest endpoint.
    We then brought the liquid to $T$ at constant pressure with its specific heat capacity held constant.

    In Aragog 26.12.28, `_dSdt_mantle` evaluates the entropy equation (`aragog/solver/entropy_solver.py`, lines 4813 to 4831).
    For the heat diagnostic we called `_step_heat_content` (lines 7615 to 7631) with `n_quad = 512`.
    At each pressure we integrated temperature over entropy with the trapezoidal rule and 512 equally spaced points.

    We weighted 500 spherical shells by mass, with a surface radius of 6371 km and constant gravity of 9.9 m s$^{-2}$.
    We used the solid density at the solidus to convert pressure increments to shell thicknesses.

## Heat released by the linear melt model

**Why this check exists.** As the mantle freezes, less molten rock remains to lose sensible heat.
The latent heat still applies to every kilogram that freezes.

**What it tests.** With `sensible_heat = "molten"`, only the molten part of the mantle loses sensible heat.
The test checks the default heat of melting and the heat released per kilogram from the liquidus to the solidus.

**How we know the right answer.** The liquid mass fraction falls linearly from 1 at the liquidus $T_\mathrm{liq}$ to 0 at the solidus $T_\mathrm{sol}$.
Its mean is 1/2.
For a specific heat capacity $c_p$ (J kg$^{-1}$ K$^{-1}$), the heat released per kilogram is therefore $L + c_p (T_\mathrm{liq} - T_\mathrm{sol})/2$.
The effective heat capacity varies linearly over this interval, so its midpoint value gives its exact mean.
Counting sensible heat for the whole mantle would double the second term.

**Why it matters.** A smaller $L$ lets the mantle freeze faster at a given rate of heat loss.

There is no plot because the test checks an exact identity for the heat released over one interval.

??? info "Test details"

    - Reference: the linear melt fraction in the energy balance above, with the boundary model default $L = 4 \times 10^6$ J/kg.
    - Tolerance: the default must match exactly. The relative tolerance on released heat is $10^{-12}$.
    - Test id: `tests/interior_energetics/test_boundary.py::test_default_heat_of_melting_in_the_linear_mantle`.
    - Command: `pytest tests/interior_energetics/test_boundary.py -k test_default_heat_of_melting_in_the_linear_mantle`.

## Heat capacity on an adiabat

The adiabat melt model (`boundary.melt_model = "adiabat"`) ties the
temperature of every level to $T_p$ along the adiabat, so a change of $T_p$
moves the whole mantle, solid or molten, and moves the deep levels more than
the top. The heat capacity is

$$C = c_p M_\mathrm{mantle} \left\langle \left(\frac{\partial T}{\partial T_p}\right)_P \right\rangle_m
+ L M_\mathrm{mantle} \frac{\mathrm{d}\phi}{\mathrm{d}T_p}
+ c_\mathrm{core} M_\mathrm{core} \frac{\mathrm{d}T_\mathrm{cmb}}{\mathrm{d}T_p},$$

with $\langle\cdot\rangle_m$ the mass mean over the mantle, $\phi$ the mass
melt fraction of the adiabat against the pressure-dependent solidus and
liquidus, and the core term present with `include_core_heat_capacity`.
`sensible_heat` is not read. All three responses come from the
[melt curve](resolved_mantle.md), so the heat drawn along a step closes on the
change in mean mantle temperature, melt fraction and core temperature. With a
constant $\nabla_\mathrm{ad}$ the adiabat is $T \propto T_p$, so
$\partial T/\partial T_p = T/T_p$ exceeds 1 at depth, and taking the
responses as 1 understates the heat capacity. A wholly molten or wholly solid
mantle has no front and draws no latent heat.

The sensible term does not depend on the melt fraction, so the heat capacity
changes only by the latent term where the top of the mantle crosses its
solidus. A molten-only sensible term, $c_p \phi M_\mathrm{mantle}$, would fall
there from about 1200 to about 50 J kg-1 K-1, because only a thin top layer is
molten and $\mathrm{d}\phi/\mathrm{d}T_p$ is small;
`test_adiabat_heat_capacity_follows_the_adiabat` checks both.

## Isothermal limit of the adiabat

`test_adiabat_isothermal_limit_reproduces_the_linear_cooling_rate` drives both models to the same state, where the adiabat model
must reduce to the linear one with `sensible_heat = "whole"`: an isothermal
mantle between constant melting temperatures, uniform in density, at a
potential temperature between two nodes of the melt curve.

## Tides

Under the adiabat model the mantle is handed to the tides modules as
`num_levels - 1` shells of equal thickness, and the tidal heat in the energy
balance is each shell's rate times its mass, summed. A uniform rate reduces to
the single-layer `H M_mantle / A` of the linear model;
`test_adiabat_tidal_heating_is_summed_over_the_shells` checks this to rounding,
and that heating only the base shell deposits that shell's share alone.

## Structure re-solve

Under the adiabat model the backend publishes the adiabat on every level of the
structure's profile (`interior_o.temp_profile`), and a Zalmoxis re-solve
(`wrapper.interior_temperature_handoff`) follows it on pressure, so the top of
the mantle stays at $T_p$ wherever the re-solve puts it. The re-solve also
leaves `T_magma` and `T_surf` to the backend: Zalmoxis sets them from the
solved structure only in the initial-condition solves. Feeding the shell means
back instead, with the top node written to `T_magma`, raised $T_p$ by the top
shell's adiabatic increment on every re-solve.
`test_adiabat_structure_resolve_does_not_heat_the_mantle` runs five boundary
steps without net cooling, each followed by the real re-solve with a stand-in
Zalmoxis solve on a temperature-scaled adiabat, and requires `T_magma` to stay
at its starting value; without the change it rises by 300 K.

[^cite-kervazo2021]: M. Kervazo, G. Tobie, G. Choblet, C. Dumoulin, M. Běhounková, *[Solid tides in Io's partially molten interior: Contribution of bulk dissipation](https://doi.org/10.1051/0004-6361/202039433)*, Astronomy & Astrophysics, 650, A72, 2021. [SciX](https://scixplorer.org/abs/2021A%26A...650A..72K/abstract).

[^cite-schaefer2016]: L. Schaefer, R. D. Wordsworth, Z. Berta-Thompson, D. Sasselov, *[Predictions of the atmospheric composition of GJ 1132b](https://doi.org/10.3847/0004-637X/829/2/63)*, The Astrophysical Journal, 829, 63, 2016. [SciX](https://scixplorer.org/abs/2016ApJ...829...63S/abstract).
