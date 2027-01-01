# Scientific validation

These pages track the tests that pin PROTEUS physics against published
benchmarks, analytical limits, and cross-implementation checks. Each
page names the code under test and records the reference, the test
ids that carry the `reference_pinned` marker, and the scope of the
comparison. `reference_pinned` is a pytest marker for a test that compares
the code with a published value, an analytical limit or a second
implementation. A physics module's behavior is considered validated when
every source file with a public physical API has at least one pinned
test inventoried here.

A case with a plot shows the tested values against their reference in a light and a dark version. The test writes the plot with the same numbers it asserts, through `validation_plot`, a pytest fixture of the proteus-mpl package that draws and checks the plot of a test. This command writes the reference plots to `docs/assets/validation/`:

```console
PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests --validation-plots
```

Without `--validation-plots` the tests write nothing, but each plot test compares the data of its plot with the committed pair and fails when that pair is missing or stale. Commit only the pair of the case you changed, because the bytes match only for the same matplotlib and Pillow versions. The physics inside a coupled module, such as Zalmoxis, is validated in the documentation of that module.

The [cooling time comparison](interior_struct/gas_pressure.md#the-cooling-time-with-large-and-small-steps) checks the output tables of 8 coupled runs. Its test runs no solver and has no `reference_pinned` marker. Use this separate command to check the tables and draw the plots.

```console
pytest tests/interior_struct/test_gas_pressure_runs.py --validation-plots
```

## Pages by process

| Process | Source file | Page | Plot |
|---|---|---|---|
| Accretion | `accretion/dummy.py` | [Analytical accretion](accretion/dummy.md) | [collision speed](accretion/dummy.md#collision-speed-and-the-mutual-escape-speed) |
| Accretion | `accretion/wrapper.py` | [Impact atmosphere loss and impactor mass](accretion/wrapper.md) | [Kegerreis loss law](accretion/wrapper.md#kegerreis-et-al-2020-loss-law) |
| Atmosphere climate | `atmos_clim/agni.py` | [Transparent black-body limit and energy balance](atmos_clim/agni.md) | [grey-gas column](atmos_clim/agni.md#black-body-emission-of-a-grey-gas-transparent-column), [absorbed starlight](atmos_clim/agni.md#absorbed-starlight-at-the-top-of-the-column), [skin flux](atmos_clim/agni.md#energy-balance-of-a-hot-thick-column), [gas opacity near the transparent limit](atmos_clim/agni.md#gas-opacity-near-the-transparent-limit), [second attempt](atmos_clim/agni.md#the-second-attempt-in-agni) |
| Atmosphere climate | `atmos_clim/agni.py` | [Gas continuum](atmos_clim/continuum.md) | [steam with and without the continuum](atmos_clim/continuum.md#steam-atmosphere-with-and-without-the-continuum) |
| Atmosphere climate | `atmos_clim/agni.py` | [Condensation of sulfur](atmos_clim/sulfur_condensation.md) | [S$_2$ pressure over liquid sulfur](atmos_clim/sulfur_condensation.md#the-pressure-of-sulfur-gas-over-liquid-sulfur), [passage of 717 K](atmos_clim/sulfur_condensation.md#a-layer-passes-717-k-there-and-back), [passage of 1313 K](atmos_clim/sulfur_condensation.md#a-layer-cools-through-the-critical-temperature), [cloud inside the fade](atmos_clim/sulfur_condensation.md#a-layer-condenses-sulfur-inside-the-fade) |
| Atmosphere climate | `atmos_clim/common.py` | [Lid and open surface in the call](atmos_clim/common.md) | [parallel sum](atmos_clim/common.md#the-atmosphere-call-sees-the-lid-and-the-open-surface-in-parallel) |
| Atmosphere climate | `atmos_clim/surface_skin.py` | [Surface layer from convection](atmos_clim/surface_layer.md) | [flux law](atmos_clim/surface_layer.md#layer-thickness-against-the-heat-flux-law), [cooling without gas](atmos_clim/surface_layer.md#cooling-of-a-molten-surface-without-gas), [steam](atmos_clim/surface_layer.md#cooling-with-and-without-steam-at-3-viscosities), [drop of a bare surface](atmos_clim/surface_layer.md#temperature-drop-of-a-bare-surface) |
| Atmosphere climate | `atmos_clim/gas_shell.py` | [Gas mass of an extended atmosphere](atmos_clim/gas_shell.md) | [shell of one temperature](atmos_clim/gas_shell.md#a-shell-of-one-temperature-holds-the-mass-of-the-exact-integral) |
| Atmosphere climate | `atmos_clim/rayleigh.py` | [Rayleigh scattering](atmos_clim/rayleigh.md) | [coefficient per band](atmos_clim/rayleigh.md#coefficients-against-the-published-laws), [light of a hot ground](atmos_clim/rayleigh.md#light-of-a-hot-ground-through-a-scattering-gas), [heat loss under a dense atmosphere](atmos_clim/rayleigh.md#heat-loss-of-a-hot-planet-with-a-dense-atmosphere) |
| Atmosphere climate | `atmos_clim/dummy.py` | [Starlight that the surface keeps](atmos_clim/dummy.md) | [kept share against albedo](atmos_clim/dummy.md#starlight-that-the-surface-keeps) |
| Atmosphere climate | `config/_atmos_clim.py` | [Spectral resolution of the default spectral file](atmos_clim/spectral_file.md) | [band-count error](atmos_clim/spectral_file.md#net-upward-flux-with-64-bands-against-2048-bands) |
| Atmosphere climate | `atmos_clim/agni.py` | [Reflected light of a young star](atmos_clim/star_colour.md) | [reflected share](atmos_clim/star_colour.md#reflected-share-of-4-atmospheres-under-a-star-of-10-myr) |
| Atmosphere climate | `atmos_clim/flux_slope.py` | [Slope of the heat loss](atmos_clim/flux_slope.md) | [3 columns against 2 more solves](atmos_clim/flux_slope.md#sensitivity-of-the-heat-loss-to-the-magma-temperature) |
| Atmosphere climate | `atmos_clim/wrapper.py` | [Column that cannot set the energy balance](atmos_clim/wrapper.md) | [steam column at the fill value](atmos_clim/wrapper.md#a-failed-steam-column-at-the-fill-value-takes-the-last-converged-fluxes) |
| Escape | `escape/dispatcher.py` | [Coupling to the ZEPHYRUS dispatcher](escape/dispatcher.md) | [energy-limited rate](escape/dispatcher.md#an-energy-limited-state-escapes-at-the-energy-limited-rate) |
| Escape | `escape/energy.py` | [Power that a gas loss needs](escape/energy.md) | [power that a fast loss needs](escape/energy.md#the-power-that-a-fast-loss-needs-follows-from-the-first-law) |
| Escape | `escape/wrapper.py` | [Loss of a thin atmosphere](escape/wrapper.md) | [loss law](escape/wrapper.md#the-surface-pressure-of-a-planet-that-loses-its-atmosphere) |
| Inference | `inference/loss.py` | [Score of the parameter inference](inference/loss.md) | [two targets](inference/loss.md#one-pressure-with-two-targets-gives-their-geometric-mean), [miss of 1 %](inference/loss.md#a-miss-of-1-percent-counts-the-same-for-every-target), [published runs](inference/loss.md#the-published-runs-scored-again) |
| Interior energetics | `interior_energetics/adiabat.py` | [Mantle adiabat and melt fraction](interior_energetics/adiabat.md) | |
| Interior energetics | `interior_energetics/boundary.py` | [Boundary backend on a mantle adiabat](interior_energetics/boundary.md) | |
| Interior energetics | `interior_energetics/common.py` | [Radiogenic decay and solidification front](interior_energetics/common.md) | |
| Interior energetics | `interior_energetics/aragog.py` | [Aragog heat fluxes](interior_energetics/aragog.md) | [core heat flux](interior_energetics/aragog.md#the-constant-length-keeps-the-heat-flux-out-of-the-core-on-every-mesh), [radiogenic power](interior_energetics/aragog.md#the-radiogenic-power-is-that-of-the-silicate-earth) |
| Interior energetics | `interior_energetics/aragog.py` | [Solid mantle below 300 K](interior_energetics/cold_mantle.md) (Aragog alone, on tables that `interior_struct/zalmoxis.py` makes) | [heat lost by a cold column](interior_energetics/cold_mantle.md#heat-that-a-solid-column-loses-below-300-k) |
| Interior energetics | `interior_energetics/aragog_core.py` | [Core temperature in the structure solve](interior_struct/core_temperature.md) | [liquid core after a pressure change](interior_struct/core_temperature.md#liquid-core-temperature-after-a-pressure-change) |
| Interior energetics | `interior_energetics/aragog_phase.py` | [Mantle viscosity](interior_energetics/aragog_phase.md) | [slope in melt volume fraction](interior_energetics/aragog_phase.md#slope-of-the-viscosity-in-melt-volume-fraction), [diffusion creep](interior_energetics/aragog_phase.md#diffusion-creep-in-the-solid-mantle) |
| Interior energetics | `interior_energetics/core_transition.py` | [Aragog heat fluxes](interior_energetics/aragog.md) | [extra rows while the base freezes](interior_energetics/aragog.md#extra-rows-while-the-lowest-mantle-cell-freezes) |
| Interior chemistry | `interior_chem/redox.py` | [Melt Fe3+/Fe2+ against Schaefer et al. (2024)](interior_chem/redox.md)[^cite-schaefer2024] | [melt ferric fraction](interior_chem/redox.md#crystallisation-on-the-schaefer-et-al-2024-sequence) |
| Interior energetics | `interior_energetics/impact_structure.py` | [Structure after a giant impact](interior_energetics/impact_structure.md) | [radius after an impact](interior_energetics/impact_structure.md#the-radius-after-an-impact-that-melts-part-of-the-mantle) |
| Interior energetics | `interior_energetics/melting_guard.py` | [Valid pressure range of the melting curves](interior_energetics/melting_guard.md) | [Wolf_Bower+2018 temperature and order limits](interior_energetics/melting_guard.md#the-served-sets-fail-where-their-rows-show) |
| Interior energetics | `interior_energetics/remelt.py` | [Partial giant-impact re-melt](interior_energetics/remelt.md) | [melt front](interior_energetics/remelt.md#melt-front-against-the-closed-form) |
| Interior energetics | `interior_energetics/surface_flux_law.py` | [Long steps with a heat loss that follows the magma temperature](interior_energetics/surface_flux_law.md) | [long against short steps](interior_energetics/surface_flux_law.md#a-coupled-planet-with-long-steps) |
| Interior energetics | `interior_energetics/timestep.py` | [Time step after a giant impact](interior_energetics/timestep.md) | [cooling after an impact](interior_energetics/timestep.md#cooling-after-an-impact-against-the-closed-form), [coupled planet with smaller steps](interior_energetics/timestep.md#a-coupled-planet-after-an-impact-with-4-times-smaller-steps) |
| Interior energetics | `interior_energetics/rheology_paleos.py` | [Mush end members](interior_energetics/rheology_paleos.md) | |
| Interior energetics | `interior_energetics/rheology_prf.py` | [Elastic-moduli profiles](interior_energetics/rheology_prf.md) | |
| Interior structure | `interior_struct/table_options.py` | [Bridgmanite entropy of the tables](interior_struct/brg_entropy.md) | [heat flow at uniform temperature](interior_struct/brg_entropy.md#conduction-in-a-mantle-of-uniform-temperature), [solidus](interior_struct/brg_entropy.md#solidus-that-aragog-reads) |
| Interior energetics | `utils/melt_viscosity.py` | [Melt viscosity in the coupled planet](interior_energetics/melt_viscosity.md) | [surface layer](interior_energetics/melt_viscosity.md#surface-layer-over-mgsio3-melt), [constant](interior_energetics/melt_viscosity.md#the-constant-changes-no-output), [Earth-mass planet](interior_energetics/melt_viscosity.md#an-earth-mass-planet-with-the-law) |
| Interior structure | `interior_struct/common.py` | [Gravity with dissolved volatiles](interior_struct/dissolved_volatiles.md) | [first-order law](interior_struct/dissolved_volatiles.md#the-error-of-the-dry-gravity-follows-the-first-order-law), [density of dissolved water](interior_struct/dissolved_volatiles.md#two-sources-agree-on-the-density-of-dissolved-water) |
| Interior structure | `interior_struct/held_volatiles.py` | [Dissolved water of a wet structure](interior_struct/held_volatiles.md) | [booked water](interior_struct/held_volatiles.md#the-structure-of-a-planet-that-grew-holds-the-booked-water), [melt share of a thin layer](interior_struct/held_volatiles.md#with-a-thin-melt-layer-the-structure-finds-the-melt-share-of-the-interior-solver), [booked water with a thin layer](interior_struct/held_volatiles.md#a-structure-with-a-thin-melt-layer-holds-the-booked-water), [melt share of a thin front](interior_struct/held_volatiles.md#the-melt-share-of-a-thin-melting-front-is-that-of-a-separate-integration) |
| Interior structure | `interior_struct/gas_pressure.py` | [Pressure of the gas on the mantle](interior_struct/gas_pressure.md) | [new structure solve](interior_struct/gas_pressure.md#the-pressure-of-a-new-structure-solve), [pressed rock](interior_struct/gas_pressure.md#the-temperature-and-the-enthalpy-of-the-pressed-rock), [ground jumps](interior_struct/gas_pressure.md#the-jumps-of-the-ground-temperature-in-a-coupled-run), [cooling time from stored histories](interior_struct/gas_pressure.md#the-cooling-time-with-large-and-small-steps) |
| Interior structure | `interior_struct/core_temperature.py` | [Core temperature in the structure solve](interior_struct/core_temperature.md) | [2 independent paths](interior_struct/core_temperature.md#the-core-table-gives-the-structure-of-2-independent-paths), [pressure law](interior_struct/core_temperature.md#the-core-table-follows-the-pressure-law) |
| Interior structure | `interior_struct/dummy.py` | [Planet mass of the dummy structure](interior_struct/dummy_mass.md) | [mass and budget closure](interior_struct/dummy_mass.md#the-planet-mass-and-the-ppmw-budget-close-on-every-row), [secant solve](interior_struct/dummy_mass.md#the-interior-mass-converges-in-a-few-structure-solves), [Aragog mass and escape](interior_struct/dummy_mass.md#with-aragog-the-planet-mass-closes-and-falls-by-the-escaped-mass), [Aragog mesh mass](interior_struct/dummy_mass.md#aragog-integrates-the-dummy-mantle-profile-to-the-trapezoid-error) |
| Interior structure | `interior_struct/zalmoxis.py` | [Liquidus-super IC anchor](interior_struct/zalmoxis.md) | [MgSiO3 liquidus](interior_struct/zalmoxis.md#mgsio3-liquidus-at-135-gpa), [liquidus that Aragog reads](interior_struct/zalmoxis.md#liquidus-that-aragog-reads), [one melting curve in the run](interior_struct/zalmoxis.md#one-melting-curve-in-the-whole-run) |
| Orbit | `orbit/orbit.py` | [Orbital evolution](orbit/orbit.md) | [eccentricity rate](orbit/orbit.md#eccentricity-rate-of-sp0d) |
| Orbit | `orbit/parameterized.py` | [Prescribed migration laws](orbit/parameterized.md) | [eccentricity decay](orbit/parameterized.md#eccentricity-decay-of-high-eccentricity-migration) |
| Orbit | `orbit/hansen.py` | [Hansen coefficients](orbit/hansen.md) | [Through 0.9](orbit/hansen.md#hansen-coefficients-at-high-eccentricity), [above 0.9](orbit/hansen.md#coefficients-above-eccentricity-09) |
| Orbit | `orbit/satellite.py` | [Satellite angular momentum](orbit/satellite.md) | [Earth-Moon angular momentum](orbit/satellite.md#angular-momentum-of-the-earth-moon-system), [tidal precession](orbit/satellite.md#tidal-precession-of-a-nearly-circular-orbit) |
| Orbit | `orbit/wrapper.py` | [Orbit module wrapper](orbit/wrapper.md) | [orbital period](orbit/wrapper.md#orbital-period-of-the-earth) |
| Orbit | `orbit/obliqua.py` | [Tidal Love-number lookup](orbit/obliqua.md) | [Love number](orbit/obliqua.md#love-number-at-a-negative-forcing-frequency), [harmonics above e = 0.9](orbit/obliqua.md#harmonics-of-a-star-orbit-above-eccentricity-09) |
| Outgassing | `outgas/atmodeller.py` | [Element budgets, IW buffer, FactSage, surface pressure, atmodeller 1.0.2 and trace oxygen](outgas/atmodeller.md) | [element closure](outgas/atmodeller.md#element-budgets-close-on-real-solves), [surface pressure](outgas/atmodeller.md#surface-pressure-is-the-weight-of-the-atmosphere), [fall of fO2 with trace oxygen](outgas/atmodeller.md#how-fast-the-oxygen-fugacity-falls-with-trace-oxygen), [trace oxygen in a coupled run](outgas/atmodeller.md#trace-oxygen-in-a-coupled-run) |
| Outgassing | `outgas/binodal.py` | [H2-MgSiO3 binodal](outgas/binodal.md) | [moles of H2](outgas/binodal.md#moles-of-h2-from-the-molecular-mass) |
| Outgassing | `outgas/burial_ledger.py` | [Burial ledger for remelting](outgas/burial_ledger.md) | [ledger against a fine grid](outgas/burial_ledger.md#the-ledger-against-a-fine-grid) |
| Outgassing | `outgas/calliope.py` | [Hydrogen dissolved in the melt](outgas/h2_melt.md) | [budgets and law](outgas/h2_melt.md#budgets-close), [mass of the interior](outgas/h2_melt.md#interior-mass) |
| Outgassing | `outgas/compaction.py` | [Melt drainage across the freezing front](outgas/compaction.md) | [drainage velocity](outgas/compaction.md#drainage-velocity-in-each-regime) |
| Outgassing | `outgas/fo2_start.py` | [fO2 start mode](outgas/fo2_start.md) | [conserving solve](outgas/fo2_start.md#the-conserving-solve-gives-back-the-start-offset), [freezing](outgas/fo2_start.md#freezing-at-a-fixed-o-budget-puts-all-o-in-the-atmosphere), [temperature sweep](outgas/fo2_start.md#one-o-budget-across-temperature-keeps-the-bounds-of-its-seed), [reference seed](outgas/fo2_start.md#the-seed-is-the-o-of-the-molten-start-state-at-the-reference-temperature), [oxygen of a started planet](outgas/fo2_start.md#a-started-planet-holds-the-oxygen-of-its-start-offset) |
| Outgassing | `outgas/fractionated_debit.py` | [Escape from a frozen atmosphere](outgas/fractionated_debit.md) | [water losing hydrogen](outgas/fractionated_debit.md#water-that-loses-hydrogen-leaves-its-oxygen-as-o2) |
| Outgassing | `outgas/lavatmos.py` | [Rock-vapour molar masses](outgas/lavatmos.md) | [molar masses](outgas/lavatmos.md#molar-masses-from-fastchem-formulas) |
| Outgassing | `outgas/layer_drainage.py` | [Pore-melt drainage of the layer scheme](outgas/layer_drainage.md) | [single node](outgas/layer_drainage.md#one-node-drains-as-the-front-schemes-parcel), [compaction-limited node](outgas/layer_drainage.md#a-node-limited-by-its-crystal-framework-loses-melt-exponentially), [kinematic wave](outgas/layer_drainage.md#a-draining-column-follows-the-kinematic-wave), [thin surface cell](outgas/layer_drainage.md#a-thin-surface-cell-converges-with-the-sub-step) |
| Outgassing | `outgas/layer_mixing.py` | [Mixing of the mush with the ocean](outgas/layer_mixing.md) | [uniform diffusivity](outgas/layer_mixing.md#a-cosine-profile-fades-at-the-diffusion-rate), [diffusivity that varies with depth](outgas/layer_mixing.md#a-legendre-profile-fades-under-a-diffusivity-that-varies-with-depth), [shared ocean](outgas/layer_mixing.md#the-ocean-loses-what-the-mush-takes-up-in-the-same-step) |
| Outgassing | `outgas/mass_factor.py` | [Gas mass of an extended atmosphere](atmos_clim/gas_shell.md) | [chemistry solve](atmos_clim/gas_shell.md#a-chemistry-solve-holds-the-gas-mass-of-the-shell) |
| Outgassing | `outgas/melt_oxygen.py` | [Oxygen from sulfur and nitrogen in the melt](outgas/melt_oxygen.md) | [gas of a solid mantle](outgas/melt_oxygen.md#the-gas-once-the-mantle-is-solid), [4 planets](outgas/melt_oxygen.md#4-planets-on-their-way-to-1-melt), [40 planets](outgas/melt_oxygen.md#40-planets-against-a-separate-search), [coupled run](outgas/melt_oxygen.md#a-coupled-run-keeps-the-oxygen-of-its-silicate), [trapped melt and escape](outgas/melt_oxygen.md#the-oxygen-of-a-run-with-trapped-melt-and-escape) |
| Outgassing | `outgas/node_record.py` | [Per-node record of the layer scheme](outgas/node_record.md) | [matrix-limited node](outgas/node_record.md#a-node-limited-by-its-crystal-framework-keeps-the-exponential-share-of-its-melt), [freezing within a step](outgas/node_record.md#a-node-that-freezes-within-a-step-keeps-what-the-continuous-drainage-keeps) |
| Outgassing | `outgas/node_entry.py` | [Per-node record of the layer scheme](outgas/node_record.md) | [entry within a step](outgas/node_record.md#a-node-that-enters-the-mush-within-a-step-keeps-what-the-continuous-drainage-keeps) |
| Outgassing | `outgas/layer_trapping.py` | [Layer trapping step](outgas/layer_trapping.md) | [no-drainage bound](outgas/layer_trapping.md#a-mush-that-cannot-drain-traps-the-front-schemes-no-drainage-bound), [draining mush](outgas/layer_trapping.md#a-draining-mush-traps-what-the-continuous-drainage-of-its-nodes-keeps) |
| Outgassing | `outgas/lid_seal.py` | [Volatiles under a closed crust](outgas/lid_seal.md) | [held mass against the exponential at a constant floor](outgas/lid_seal.md#at-a-constant-floor-the-held-mass-relaxes-as-the-exponential-for-any-step-length) |
| Outgassing | `outgas/trapping.py` | [Solid-phase volatile trapping](outgas/trapping.md) | [interstitial-melt trapping](outgas/trapping.md#trapping-through-the-interstitial-melt) |
| Star | `star/dummy.py` | [Stellar luminosity and instellation](star/dummy.md) | [solar luminosity](star/dummy.md#luminosity-of-the-sun) |
| Star | `star/wrapper.py` | [Stellar wrapper dispatch](star/wrapper.md) | [equilibrium temperature](star/wrapper.md#equilibrium-temperature-of-4-planets) |
| Star | `star/wrapper.py` | [Light of a star in a run](star/star_light.md) | [light above 2.5 μm](star/star_light.md#light-above-25-m), [update rule](star/star_light.md#the-update-rule-keeps-the-absorbed-light) |

## Adding a page

Create `docs/Validation/<module>/<file>.md` when the first
`reference_pinned` test for that source file lands, add it to the
table above and to the `Validation` tab in the `nav` of `mkdocs.yml`, and cite
the benchmark (paper, figure, table), the analytical limit, or the
cross-implementation setup the test compares against.

## Adding a plot

Give the test the `validation_plot` fixture and call it after the asserts with a function that draws a new figure from the tested values, and a case name: `validation_plot(figure, '<case>')`. The fixture writes `<case>.svg` and `<case>_dark.svg` (`kind='map'` writes AVIF for maps), at most 60 kB per file. Commit both files and show them on the page with the `#only-light` and `#only-dark` suffixes, followed by the reference, the tolerance, the test id and the command.

[^cite-schaefer2024]: L. Schaefer, K. Pahlevan, L. T. Elkins-Tanton, *[Ferric Iron Evolution During Crystallization of the Earth and Mars](https://doi.org/10.1029/2023JE008262)*, Journal of Geophysical Research: Planets, 129, e2023JE008262, 2024. [SciX](https://scixplorer.org/abs/2024JGRE..12908262S/abstract).
