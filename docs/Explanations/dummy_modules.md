# Dummy modules

## Motivation

Every module slot in PROTEUS has a **dummy** implementation that replaces
the full physics with a minimal parameterisation. Dummy modules serve two
purposes:

1. **Testing and validation.** Running all modules in dummy mode exercises
   the full coupling architecture (helpfile data bus, timestep control,
   convergence checks, output pipeline) without external solvers,
   compiled code, or reference data. This makes it possible to write fast
   unit tests, verify that a new module slot is wired correctly, and
   diagnose coupling bugs in isolation from solver bugs.

2. **Physics grounding.** Simplified models provide analytical or
   semi-analytical end-member behaviour that the production modules must
   reproduce in the appropriate limits. When a full solver produces a
   result, comparing it against the dummy equivalent answers the question
   "does this output make sense at zeroth order?" If the dummy predicts
   100 Myr of cooling and Aragog predicts 10 Gyr, something is wrong
   in the setup, not the solver. This hierarchical modelling philosophy
   is central to PROTEUS.

Dummy modules are not designed for quantitatively meaningful science.
They capture qualitative behaviour (a planet cools, volatiles outgas,
the atmosphere radiates) without the numerical resolution, coupled
feedbacks, or calibrated parameterisations of the production modules.

## Module descriptions

### Structure: dummy (`interior_struct.module = 'dummy'`)

Uses the Noack & Lasbleis (2020)[^cite-noack2020] analytical scaling laws
for rocky planet interior structure. Given the interior mass and the iron
mass fraction, the scaling laws return the core radius, mantle thickness,
CMB pressure, surface gravity, and radial profiles of density, pressure,
and temperature. The parameterisation is calibrated against full interior
structure models for planets between 0.8 and 2 M$_\oplus$ with
Earth-like mineralogy and variable iron content.

The dummy structure module provides all the radial profiles that SPIDER and
Aragog need as boundary conditions without running a hydrostatic
equilibrium solver. With a PALEOS `interior_struct.zalmoxis.mantle_eos` (a
mixture follows its MgSiO3 component), SPIDER and Aragog read P-S tables and
P-S melting curves generated from PALEOS; with any other mantle EOS they read
the P-S tables from FWL_DATA or the SPIDER lookup data and the melting curves
named by `interior_struct.melting_dir`. With a PALEOS mantle EOS, PROTEUS
still passes Aragog the `melting_dir` curves and the Wolf and Bower lookup
tables (or `interior_struct.eos_dir`) and requires them to exist, but the
solve uses the PALEOS P-S set and its curves. When paired with the dummy
energetics module, the entire interior is analytically specified.

#### How the dummy structure holds the planet mass

How much of `planet.mass_tot` is rock, and how much is the volatile inventory?

`planet.mass_tot` is the total planet mass: the interior plus the volatile inventory. The dummy interior holds this mass less the volatile inventory. A budget in ppmw (parts per million by mass) refers to the mantle of that interior, so the inventory depends on the interior mass. For this reason the init stage (the first 4 coupling iterations, which set up the planet; each iteration is an init loop and writes 1 init row of the helpfile) solves the interior mass and the inventory together.

In symbols, the mass of the dummy structure $M_\mathrm{struct}$ (kg) solves

$$M_\mathrm{struct} + M_\mathrm{vol}(M_\mathrm{struct}) = M_\mathrm{tot} + \Delta M_\mathrm{vol},$$

so that interior and inventory make up the planet mass `M_planet`. The symbols are:

- $M_\mathrm{struct}$ (kg), the interior mass of the dummy structure. The helpfile column `M_int_struct` keeps the value of the last secant solve, grown by the rock of each impact after the init stage.
- $M_\mathrm{vol}$ (kg), the volatile inventory: the sum of the element totals of H, O, C, N, S and the noble gases (the helpfile column `M_ele`). The rock vapour elements (Si, Mg, Na and others) stay part of the interior mass.
- $M_\mathrm{tot}$ (kg), `planet.mass_tot` (set in Earth masses) times the Earth mass.
- $\Delta M_\mathrm{vol}$ (kg), the helpfile column `M_volatile_change`: the volatile mass that impacts delivered, less the mass that stripping, escape and desiccation removed.

The secant method, a root finder that draws a straight line through the last 2 trial masses, finds $M_\mathrm{struct}$. Each trial solves the structure, the budgets and the outgassing again.

Example: `input/dummy.toml` (budgets of the mantle: H 10000, C 1000, N 500 and S 500 ppmw) gives $M_\mathrm{struct}$ = 0.9426 Earth masses and `M_ele` = 0.0574 Earth masses after 3 solves. The helpfile column `M_int` holds the same value. The limits of the solve are on the [Validation page](../Validation/interior_struct/dummy_mass.md#limits-of-the-solve).

#### What the solved mass sets

Which values of an init row follow the solved structure mass, and which do not? Each init loop ends with the solved structure mass. These values follow it:

- `M_mantle_liquid` and `M_mantle_solid`, the liquid and solid parts of the mantle mass. The code scales them to the solved mantle `M_mantle` (`rescale_mantle_split`), so the melt share of the split, `M_mantle_liquid / M_mantle`, stays the same.
- `hill_radius`, `roche_limit` and `breakup_period`, and `roche_limit_sat` when `orbit.satellite.include_satellite` is true. The code computes them again from the solved interior mass (`refresh_mass_dependent_orbit`). The [Output format](../Reference/output.md) page describes each column.

The interior and orbit steps of the loop ran on the trial structure, the structure in place before the secant solve. The radiogenic and tidal heat fluxes and the satellite periods on the init rows still come from that structure.

**Known limit.** The radius and the surface gravity of the dummy structure leave out the volatiles that the melt dissolves. They add mass but also expand the mantle, and for water the expansion is the larger effect, so the gravity is too high. `input/dummy.toml` starts with a dissolved mass of 5.5 % of `M_int`. If all of it has the density of dissolved water, 1816 kg m$^{-3}$ from Karki et al. (2021)[^cite-karki2021], and the atmosphere mass stays the same, the gravity is about 5 % too high and the surface pressure about 17 %. A run logs a warning once when the dissolved mass is more than 0.4 % of `M_int`. [The gravity with dissolved volatiles](model.md#the-gravity-with-dissolved-volatiles) explains the size and the sign.

#### When the planet mass moves after the init stage

Does `M_planet` stay at its target, `planet.mass_tot` plus `M_volatile_change`, after the init stage? It does with every interior energetics module (dummy, boundary, Aragog and SPIDER), as long as the outgassing module does not set the O total itself. That holds for the dummy outgassing, and for CALLIOPE and atmodeller with `planet.fO2_source = "from_O_budget"`. 3 events move the target itself:

- A giant impact adds the impactor rock to `planet.mass_tot` and to the structure mass, and the delivered volatiles, less the stripped atmosphere, to `M_volatile_change`.
- Escape takes volatiles out of `M_ele` and `M_volatile_change` alike, so `M_planet` falls by the escaped mass and by the traces that the escape step deletes below `outgas.mass_thresh` (`esc_kg_floor_deleted`). The column `esc_kg_cumulative` also counts the atmosphere that impacts strip.
- Desiccation empties the atmosphere, any volatiles sealed under a crust, and the melt when `outgas.trap_mode` is `"none"`. Volatiles in the solid mantle and condensed on the surface stay. The removed mass leaves `M_volatile_change` and goes to `M_desiccated`.

After each energetics step PROTEUS sets `M_int` to `M_int_struct` and `M_mantle` to that mass less the core, and keeps the melt share of the energetics output. A structure mantle (`M_int_struct` less `M_core`) or an energetics mantle that is not finite and positive stops the run with `StructureMassError`. Before the first secant solve `M_int_struct` is 0; until then `M_int` is the energetics mantle plus `M_core`.

#### Which mantle Aragog uses on the dummy structure

Which densities does Aragog use when the structure is the dummy module? The uniform density of the structure sets its mesh and mantle mass; the equation of state (EOS) sets the density in its energy equation.

**The mesh and the mantle mass.** The dummy structure writes its mantle to `data/zalmoxis_output.dat`, on $N$ = `interior_energetics.num_levels` radii. Aragog builds its mesh on this file, and a resumed run writes it again before Aragog starts. Aragog integrates the mass of the profile with the trapezoid rule, so its mantle mass differs from the structure mantle by the trapezoid error only: 8.8e-6 relative for `input/dummy.toml` at the default 80 levels, at most $1 / (2 (N - 1)^2)$. Above $1 / (N - 1)^2$ the run stops with `StructureMassError`.

**Known limit: the cell masses of the energy equation.** In the energy equation, the mass of a cell is its volume times the PALEOS table density $\rho(P, S)$, with $P$ the pressure (Pa) and $S$ the specific entropy (J kg$^{-1}$ K$^{-1}$) of the cell. For `input/dummy.toml` with Aragog and `interior_struct.melting_dir = "Monteux-600"` these cells hold 0.868 of the structure mantle at the start and 0.876 after 300 yr (PALEOS v2.0.0 tables, [10.5281/zenodo.24929219](https://doi.org/10.5281/zenodo.24929219), with the separate solid and liquid MgSiO3 tables [10.5281/zenodo.25242964](https://doi.org/10.5281/zenodo.25242964)). The radiogenic and tidal powers `Q_radio_W` and `Q_tidal_W` (W) sum over the same cells, so they are the same share of the heating rate per kg times `M_mantle`.

**Known limit: pressure and gravity inside the mantle.** The dummy structure takes both as straight lines in radius, and Aragog reads both. In a shell of uniform density the gravity inside the mantle is lower than its line, so the pressure at the core-mantle boundary (CMB) is too high. For the solved interior of `input/dummy.toml` (0.9426 Earth masses), against a shell of the same mass, radii and density:

- the pressure at the CMB is 130.8 GPa, against 121.7 GPa from hydrostatic balance (7.5 % too high);
- the gravity is too high by up to 11.6 %, at 42 % of the mantle thickness above the core.

Aragog therefore takes the melting curves and the mantle properties near the core at too high a pressure. Use `interior_struct.module = "zalmoxis"`, which integrates pressure and gravity through the planet, when the lower mantle is part of the result.

#### When the outgassing sets the oxygen

Which module choice moves `M_planet` off its target? With CALLIOPE or atmodeller and `planet.fO2_source = "user_constant"` or `"from_mantle_redox"`, the O total follows the oxygen fugacity (fO2) each time the chemistry is solved. The oxygen that this adds or removes is not interior rock: it changes `M_planet` and not the interior mass, also across an impact. `M_planet` moves by the change of `O_kg_total` less that of `O_kg_from_silicate`, the oxygen that [dissolved sulfur and nitrogen set free from the silicate](melt_oxygen.md) and that `M_int` still holds. For `input/dummy.toml` with CALLIOPE it ends 0.527 % below `planet.mass_tot`.

**Where this is checked.** [Validation: the planet mass of the dummy structure](../Validation/interior_struct/dummy_mass.md). With the SPIDER and the boundary energetics only unit tests check the rule.

### Interior energetics: dummy (`interior_energetics.module = 'dummy'`)

A parameterised cooling model with prescribed solidus and liquidus
temperatures. The mantle is treated as a single thermal reservoir whose
temperature evolves by integrating a heat-capacity ODE:
$dT/dt = -(F_\mathrm{int} - F_\mathrm{tidal} - F_\mathrm{radio}) \cdot A / C_p$.
Here $A$ (m$^2$) is the surface area of the interior, $C_p$ (J K$^{-1}$) is the heat
capacity of the mantle plus the core, and $F_\mathrm{int}$, $F_\mathrm{tidal}$ and
$F_\mathrm{radio}$ (W m$^{-2}$) are the interior, tidal and radiogenic heat fluxes.
A larger $C_p$ slows the cooling and a larger $A$ speeds it.
The interior heat flux is set equal to the atmospheric heat flux from the
previous iteration, so the cooling rate is driven by whatever the
atmosphere module computes. The melt fraction is a linear interpolation
between the solidus (default 1700 K) and liquidus (default 2700 K).
No radial grid, no phase-dependent material properties.

This module is useful for verifying that the coupling loop handles the
melt-fraction-to-outgassing feedback correctly: as the dummy cools and
the melt fraction drops, the outgassing module should respond with
decreasing atmospheric partial pressures.

### Atmosphere climate: dummy (`atmos_clim.module = 'dummy'`)

A grey-body model for the atmospheric radiative properties. It turns the surface
temperature and the starlight into the heat flux that leaves the planet. All fluxes
are in W m$^{-2}$.

The upward longwave (heat) flux is

$$F_\mathrm{OLR} = \sigma \bigl\lbrack T_\mathrm{surf} (1 - \gamma)\bigr\rbrack^4$$

Here $\sigma$ is the Stefan-Boltzmann constant and $T_\mathrm{surf}$ (K) is the
surface temperature. The factor $\gamma$ (`atmos_clim.dummy.gamma`) reduces the
effective radiating temperature (0 = transparent atmosphere, 1 = perfectly opaque).

The shortwave flux (starlight) that reaches the surface is

$$F_\downarrow = F_\mathrm{ins} (1 - \alpha_\mathrm{pl})\, s_0 \cos\theta$$

Here $F_\mathrm{ins}$ is the stellar flux at the planet and $\alpha_\mathrm{pl}$ is
the planetary albedo `atmos_clim.albedo_pl`. The factor $s_0$ is `orbit.s0_factor`,
and $\theta$ is the zenith angle `orbit.zenith_angle`.

The surface has the albedo $\alpha_s$ (`atmos_clim.surf_greyalbedo`) and reflects
$\alpha_s F_\downarrow$. The net upward flux is

$$F_\mathrm{atm} = F_\mathrm{OLR} - (1 - \alpha_s)\, F_\downarrow$$

The emissivity is 1, so the surface albedo does not reduce $F_\mathrm{OLR}$.

For example, take $T_\mathrm{surf}$ = 1000 K, $\gamma$ = 0,
$F_\mathrm{ins}$ = 5444 W m$^{-2}$, $\alpha_\mathrm{pl}$ = 0.2, $s_0$ = 0.375,
$\theta$ = 48.19° and $\alpha_s$ = 0.1. Then $F_\mathrm{OLR}$ = 56704,
$F_\downarrow$ = 1089, the surface reflects 109, and
$F_\mathrm{atm}$ = 55724 W m$^{-2}$.

#### How the surface temperature is set

`atmos_clim.surf_state` sets how the code finds the surface temperature
$T_\mathrm{surf}$ (K). Use one of the 2 values below.

- `"skin"` (default): a thin conductive layer, the skin, lies on the melt. The code
  finds the $T_\mathrm{surf}$ at which the heat conducted through the skin,
  $k\,(T_\mathrm{magma} - T_\mathrm{surf})/d$, equals the net flux. Here
  $T_\mathrm{magma}$ (K) is the magma temperature, $k$ (W m$^{-1}$ K$^{-1}$) the
  conductivity (`atmos_clim.surface_k`) and $d$ (m) the thickness
  (`atmos_clim.surface_d`). A [sub-grid lid](lid_coupling.md) changes this balance.
- `"fixed"`: $T_\mathrm{surf}$ is the magma temperature. With
  `interior_energetics.module = "boundary"` it is the surface temperature of that
  module.

**Why `"mixed_layer"` fails here.** A new run stops because the atmosphere needs a previous row, even in fixed-flux mode.
Even with a previous row, the grey-body dummy atmosphere rejects `"mixed_layer"`.
With a previous row and a fixed flux, the code sets `T_surf` to `T_magma` and discards the mixed-layer temperature.

The boundary interior requires `"fixed"` at configuration time.

**Skin from condensates.** Use `outgas.module = "atmodeller"` with
`outgas.atmodeller.include_condensates = true` to allow condensates to form.
To use the condensates as the skin, set `surf_state = "skin"`, `surface_d = "saturation"` and
`surface_k = "saturation"`. Then $k$ and $d$ come from the layers of condensate, for example
graphite, that float on the melt. While no such layer exists, or its resistance $d/k$ is
below $10^{-5}$ m$^2$ K W$^{-1}$, the surface counts as `"fixed"`.

#### Flux limit, albedo and transit radius

- With `planet.prevent_warming`, the net flux is held at
  $10^{-8}\,\mathrm{W\,m^{-2}}$ or above.
- The reported albedo is $\alpha_s$, without $\alpha_\mathrm{pl}$. It is 0 when no
  shortwave reaches the surface.

The transit radius lies `atmos_clim.dummy.height_factor` scale heights (default 3)
above the surface.

#### Fixed-flux mode

A positive `atmos_clim.dummy.fixed_flux` skips the grey-body
calculation and returns a constant atmospheric flux. The surface temperature is then
the magma temperature, and the reported albedo is 0. The transit radius, and the
gravity at that radius, follow as in the grey-body mode. This mode is useful for
testing the interior module's response to a prescribed boundary condition.

**Where this is checked.** [Starlight that the surface keeps](../Validation/atmos_clim/dummy.md)
compares the share of the starlight that the surface absorbs with AGNI.

### Atmosphere chemistry: dummy (`atmos_chem.module = 'dummy'`)

A parameterised vertical composition model. The dummy chemistry module
builds vertical profiles for all tracked species across the atmosphere's
pressure levels. It applies a Clausius-Clapeyron cold trap to H$_2$O,
generates approximate photolysis products (O, OH, H, HCN, NO, C$_2$H$_2$)
that increase exponentially toward the top of the atmosphere, and
renormalises all volume mixing ratios to sum to unity at each level.
Output is written in VULCAN-compatible CSV format.

Unlike the other dummy modules, this one produces non-trivial vertical
structure. It is useful for testing the observation pipeline (transit
spectra, emission spectra) with a physically plausible composition
profile without running the full VULCAN photochemistry solver.

### Star: dummy (`star.module = 'dummy'`)

A fixed star with no time evolution. The effective temperature
(`dummy.Teff`) and luminosity are constant; the spectrum is a Planck
function at that temperature, scaled to the flux-weighted planet-star distance
`a (1 - e^2)^(1/4)`.
The stellar radius is either set explicitly or derived from an
empirical mass-radius relation of Demircan & Kahraman (1991)[^cite-demircan1991].

Useful for isolating the planetary evolution from stellar evolution
effects: the instellation stays constant, so all atmospheric and
interior changes are driven by the planet's own thermal evolution.

### Escape: dummy (`escape.module = 'dummy'`)

A constant bulk mass loss rate (user-specified in kg/s). The total rate
is distributed across elements proportionally to their atmospheric
abundance (unfractionated). No dependence on XUV flux, planet mass, or
atmospheric structure.

Useful for testing that the element-tracking machinery (per-element
escape rates, cumulative escaped mass, stop at desiccation) works correctly
with a known, constant input rate.

### Outgassing: dummy (`outgas.module = 'dummy'`)

For dummy outgassing, set `planet.fO2_source = "user_constant"`. The default requires a chemistry solver to derive oxygen fugacity from the [oxygen budget](fo2_start.md). The dummy module has no such solver and imposes no chemical buffer.

Parameterised volatile partitioning without a thermodynamic solver.
Elemental budgets are split between atmosphere and melt by the global
melt fraction: the atmosphere holds $1 - 0.9\,\Phi_\mathrm{global}$ of each
budget and the melt the rest, so a fully molten mantle leaves 10 % in the
atmosphere. Species mapping uses fixed stoichiometry
(H $\to$ H$_2$O, C $\to$ CO$_2$, N $\to$ N$_2$, S $\to$ SO$_2$).
Surface pressure is computed from $P = mg / (4\pi R^2 c)$, with the gas mass
$m$, the gravity $g$ and the radius of the ground $R$, where $c$ is the
[mass factor](gas_mass.md) that the outgassing uses. With $c = 1$ this is the
thin-atmosphere approximation; [When the flat mass stays](gas_mass.md#when-the-flat-mass-stays)
lists those cases.

No chemical equilibrium, no solubility laws, no fO$_2$ buffer, no
real-gas equation of state. The dummy preserves the correct qualitative
behaviour (the atmosphere gains gas as the mantle freezes) without the cost
of a Gibbs minimisation or real-gas solver.

### Orbit: dummy (`orbit.module = 'dummy'`)

No orbital evolution: semi-major axis and eccentricity remain at their
initial values throughout the simulation. The orbital period is computed
from Kepler's third law. A configurable tidal heating amplitude
(`H_tide`) is applied to mantle layers where the melt fraction exceeds
a threshold (`Phi_tide`), providing a simple parameterised heat source
for testing the interior module's response to tidal power without
running the full LovePy or Obliqua viscoelastic solvers.

---

**See also:** [Model description](model.md) | [Quick start tutorial](../Tutorials/quick_start_dummy.md) | [Configuration reference](../Reference/config/params.md)

[^cite-noack2020]: L. Noack, M. Lasbleis, *[Parameterisations of interior properties of rocky planets. An investigation of planets with Earth-like compositions but variable iron content](https://doi.org/10.1051/0004-6361/202037723)*, Astronomy & Astrophysics, 638, A129, 2020. [SciX](https://scixplorer.org/abs/2020A%26A...638A.129N/abstract).

[^cite-demircan1991]: O. Demircan, G. Kahraman, *[Stellar mass-luminosity and mass-radius relations](https://doi.org/10.1007/BF00639097)*, Astrophysics and Space Science, 181, 313-322, 1991. [SciX](https://scixplorer.org/abs/1991Ap%26SS.181..313D/abstract).
[^cite-karki2021]: B. B. Karki, D. B. Ghosh, S. Karato, *[Behavior and properties of water in silicate melts under deep mantle conditions](https://doi.org/10.1038/s41598-021-90124-7)*, Scientific Reports, 11, 10588, 2021. [SciX](https://scixplorer.org/abs/2021NatSR..1110588K/abstract).
