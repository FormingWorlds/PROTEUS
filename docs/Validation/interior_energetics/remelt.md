# Validation: partial giant-impact re-melt

## What this page checks

This page checks how PROTEUS melts part of the mantle at a giant impact (`src/proteus/interior_energetics/remelt.py`).
An impact melts the mass fraction $f$ of the mantle.
The rule raises the outermost mantle cells (thin spherical shells) that hold this mass to the initial condition of the run.
Validation here means that we run the code on a case where another source gives the right answer.
The test then checks that the code gives that answer within a stated tolerance.
Here the right answer comes from geometry, since the melt front of a mantle of uniform density has a closed form, and from the masses of the mantle cells before the impact.
If this part of the code is wrong, an impact melts too much or too little of the mantle, or melts it at the wrong depth, and the evolution after the impact starts from the wrong state.
Each case below says why the check exists, what it tests, how we know the right answer and why it matters.
The box "Test details" at the end of each case gives the reference, the tolerance, the test id and the command.

**Terms of this page.**

- Cell: the interior solver divides the mantle into cells, thin spherical shells; Aragog places them on a staggered mesh, with the cell centres between the mesh nodes.
- $r_c$, $R$ and $r_f$: the radius of the core-mantle boundary, of the surface and of the melt front.
- $S_\mathrm{end}$ and $S_\mathrm{ic}$: the specific entropy of a cell, in J kg$^{-1}$ K$^{-1}$, at the end of the step before the impact, and at the initial condition of the run.
- Weight $w$: the melted share of the mass of a cell, from 0 (not melted) to 1 (melted in full).

The table lists the `@pytest.mark.reference_pinned` test and the slow-tier test that anchor the re-melt in `proteus.interior_energetics.remelt`, with the reference and the date of the last comparison.

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/interior_energetics/test_remelt.py::test_the_melt_front_of_a_uniform_mantle_matches_the_closed_form` | Analytical limit: in a shell of uniform density between $r_c$ and $R$, the outer mass fraction $f$ lies above $r_f = (R^3 - f (R^3 - r_c^3))^{1/3}$ | `remelt_weights` on 400 cells uniform in radius between 3500 and 6400 km, at $f$ = 0.05 to 0.99. The front of the partly melted cell matches the closed form to `rtol=1e-12`. A fill linear in radius misses by 282 km at $f = 0.3$, and a fill from the base up misses by at least 1040 km at each tested fraction except $f = 0.5$, where the two fills meet. | 2026-10-24 |
| `tests/integration/test_slow_accretion_partial_remelt.py::test_the_melted_mass_closes_on_the_pre_impact_cell_masses` | Wiring check against the interior solver: the staggered mesh and its structural density in the Aragog solver PROTEUS builds (fwl-aragog later than 26.12.22, with a constant mass in each cell), after a short cooled run | Slow tier. At $f = 0.3$ on a real solver, on the Zalmoxis structure with the `energy_balance` and the `core_module` core and on the dummy structure with the `energy_balance` core, the weights recovered from the re-melted entropy close against $f$ times the structural mantle mass of the pre-impact mesh to `rel=1e-9`. Against the equation of state (EOS) masses $\rho(P, S_\mathrm{end}) V$ they miss by more than 1e-4 in all 3 cases. Against the cell volumes they miss by more than 1e-3 on the Zalmoxis structure only, since the dummy mantle has one density. | 2026-12-28 |

## Melt front against the closed form

**Why this check exists.** The rule must put the melt into the outermost shells by mass, not by radius. A fill that is linear in radius, or a fill from the base up, puts the melt at the wrong depth.

**What it tests.** `remelt_weights` on 400 cells uniform in radius between 3500 and 6400 km, at $f$ = 0.05 to 0.99, for a mantle of uniform density. In a shell of uniform density between $r_c$ and $R$, the outer mass fraction $f$ lies above $r_f = (R^3 - f (R^3 - r_c^3))^{1/3}$. The front of the partly melted cell must match this closed form.

**How we know the right answer.** The closed form follows from the mass of a spherical shell of density $\rho$: $\frac{4}{3}\pi\rho(R^3 - r_f^3) = f\,\frac{4}{3}\pi\rho(R^3 - r_c^3)$.

**Why it matters.** The melt front sets which part of the mantle starts hot after the impact. A fill linear in radius misses by 282 km at $f = 0.3$. A fill from the base up misses by at least 1040 km at each tested fraction except $f = 0.5$, where the two fills meet.

![Melt front radius against the melted mass fraction](../../assets/validation/interior_energetics_remelt_front.svg#only-light){ width="80%" }
![Melt front radius against the melted mass fraction](../../assets/validation/interior_energetics_remelt_front_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the melted mass fraction $f$, and the y-axis the radius of the melt front in km. The mantle has a uniform density between 3500 and 6400 km radius. The line is the closed form, and the dashed line a fill linear in radius. The circles are the fronts of the weights from `remelt_weights` at the 7 fractions of the test. The front sits above the linear fill, because the outer shells hold more mass per unit radius. A pass means that the circles lie on the line.

??? info "Test details"
    - Reference: the closed form above, from the shell mass $\frac{4}{3}\pi\rho(R^3 - r_f^3) = f\,\frac{4}{3}\pi\rho(R^3 - r_c^3)$.
    - Tolerance: `rtol=1e-12`, the round-off of the cumulative cell masses.
    - Test id: `tests/interior_energetics/test_remelt.py::test_the_melt_front_of_a_uniform_mantle_matches_the_closed_form`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_remelt.py --validation-plots`

## Melted mass on a real Aragog solver

**Why this check exists.** The Aragog solver that PROTEUS builds has a staggered mesh and its own structural density. The melted mass must close on the cell masses of that mesh, not on the cell volumes or on densities from the equation of state (EOS).

**What it tests.** A short cooled run of the Aragog solver that PROTEUS builds (fwl-aragog later than 26.12.22, with a constant mass in each cell), for the `energy_balance` and the `core_module` core. At $f = 0.3$, the test recovers the weights from the re-melted entropy. They must close against $f$ times the structural mantle mass of the mesh before the impact.
Both cores run on the Zalmoxis structure, whose density rises with depth; only then does a weight by cell volume give a melted mass that differs by more than the 1e-3 that the test asks for.
A third case runs the `energy_balance` core on the uniform dummy structure, where the volume share must equal $f$ as well, to the trapezoid error $h^2 / (6 R_\mathrm{core}^2)$ of a cell of height $h$, with $R_\mathrm{core}$ the core radius.
All cases run on the uniform mesh (`cmb_cell_thickness = 0`, `surface_cell_thickness = 0`), not on the default mesh with its thin cell at the core-mantle boundary (CMB).
The reason is the stored plot: its data must be the same on the Linux and the macOS test machines within the plot tolerance.
On the default mesh, the `core_module` volume share differs between the two machines by 2.0e-7, and the plot tolerance is about 5.8e-8.
The mass closure itself holds on both meshes: the structural share equals $f$ to round-off.

**How we know the right answer.** Mass balance gives it. The melted mass is $f$ times the mantle mass before the impact. The reference uses the same mesh and density as the weights, so the case checks the wiring and the mass closure, not the density itself. Against the cell volumes and against the EOS masses $\rho(P, S_\mathrm{end}) V$, the weights miss by more than 1e-3 and 1e-4, respectively, on the Zalmoxis structure, so the test tells the right masses from the wrong ones.

**Why it matters.** The melted mass sets the heat that the impact puts into the mantle of a coupled run, `step_dE_impact_J`.

![Melted share of the mantle by structural mass, cell volume and EOS mass, energy_balance core](../../assets/validation/interior_energetics_remelt_melted_mass_energy_balance.svg#only-light){ width="80%" }
![Melted share of the mantle by structural mass, cell volume and EOS mass, energy_balance core](../../assets/validation/interior_energetics_remelt_melted_mass_energy_balance_dark.svg#only-dark){ width="80%" }
![Melted share of the mantle by structural mass, cell volume and EOS mass, core_module core](../../assets/validation/interior_energetics_remelt_melted_mass_core_module.svg#only-light){ width="80%" }
![Melted share of the mantle by structural mass, cell volume and EOS mass, core_module core](../../assets/validation/interior_energetics_remelt_melted_mass_core_module_dark.svg#only-dark){ width="80%" }
![Melted share of the mantle by structural mass, cell volume and EOS mass, energy_balance core on the dummy structure](../../assets/validation/interior_energetics_remelt_melted_mass_energy_balance_dummy.svg#only-light){ width="80%" }
![Melted share of the mantle by structural mass, cell volume and EOS mass, energy_balance core on the dummy structure](../../assets/validation/interior_energetics_remelt_melted_mass_energy_balance_dummy_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The first 2 plots show the Zalmoxis structure with the `energy_balance` and the `core_module` core; the third shows the `energy_balance` core on the dummy structure (`energy_balance_dummy`). Each bar is the melted share of the mantle at the melted fraction $f$ = 0.3 (dashed line). The 3 bars weight the melt of each cell in 3 ways. The first uses the cell mass of the pre-impact mesh, the second the cell volume. The third uses the equation-of-state (EOS) mass $\rho(P, S_\mathrm{end})V$, with $S_\mathrm{end}$ the cell entropy before the re-melt. A pass means that the first bar ends on the line (relative 1e-9) and the other bars miss it by more than 1e-3 for volume and 1e-4 for EOS mass; on the dummy structure the second bar ends on the line too. On the Zalmoxis structure the miss of the EOS mass is too small to see in the plot. The EOS mass misses the target by 0.000572 for `energy_balance`, 0.000297 for `core_module` and 0.0653 for `energy_balance_dummy`.

??? info "Test details"
    - Reference: wiring check against the interior solver: the staggered mesh and its structural density in the Aragog solver PROTEUS builds (fwl-aragog later than 26.12.22, with a constant mass in each cell), after a short cooled run. The plots use the PALEOS v2.0.0 tables ([10.5281/zenodo.24929219](https://doi.org/10.5281/zenodo.24929219), and for the separate solid and liquid MgSiO3 tables [10.5281/zenodo.25242964](https://doi.org/10.5281/zenodo.25242964)).
    - Tolerance: `rel=1e-9` against $f$ times the structural mantle mass of the mesh before the impact.
    - Test id: `tests/integration/test_slow_accretion_partial_remelt.py::test_the_melted_mass_closes_on_the_pre_impact_cell_masses` (slow tier)
    - Command: `pytest -m reference_pinned tests/integration/test_slow_accretion_partial_remelt.py --validation-plots` (slow tier)

## Limits of the rule and the partly melted cell

**Why this check exists.** At $w = 1$ the blend $S_\mathrm{end} + w (S_\mathrm{ic} - S_\mathrm{end})$ can land 1 unit in the last place off $S_\mathrm{ic}$, so the full re-melt must take $\max(S_\mathrm{end}, S_\mathrm{ic})$ itself. Without the clamp $\max(S_\mathrm{ic} - S_\mathrm{end}, 0)$ in the blend, a cell that is hotter than the initial condition would cool. Both faults change the profile where the right answer is known exactly.

**What it tests.** `tests/interior_energetics/test_remelt.py` pins the ends of the rule. $f = 1$ gives `np.maximum(S_end, S_ic)` bit for bit, the full re-melt. $f = 0$ leaves every cell unchanged, and no cell cools. The scalar mantle of the dummy interior moves to $T_\mathrm{end} + f\,(T_\mathrm{init} - T_\mathrm{end})$, the enthalpy mean of a melted and an unmelted part of one heat capacity. Here $T_\mathrm{end}$ is its temperature before the impact and $T_\mathrm{init}$ the initial temperature.

**How we know the right answer.** These are the limits of the rule itself. At $f = 1$ the whole mantle melts, and at $f = 0$ none of it melts, so the expected profile is known cell by cell without a model. The blends are computed by hand: from $S_\mathrm{end}$ = 2400 to $S_\mathrm{ic}$ = 3000 J kg$^{-1}$ K$^{-1}$, a cell at $w = 1/3$ takes 2600 and one at $w = 0.7$ takes 2820; the scalar mantle at $f = 0.3$ moves from 2000 K towards 4000 K to 2600 K.

**Why it matters.** With $f = 1$ the rule must give exactly the full re-melt of `accretion.remelt = "full"`. A cell that cooled at an impact would remove heat that the impact never took out.

**Known limit.** The partly melted cell takes the mass-weighted mean entropy of its melted and unmelted parts. This mean holds less heat than the two parts. The deficit is first order in $dT/dS$, the rise of temperature with entropy, so it vanishes when the temperature does not change over the jump: $w(1-w)\,m\,\Delta S\,\Delta T/2$ for a temperature linear in entropy over the cell, with $w$ the melted share of the cell, $m$ its mass, $\Delta S = S_\mathrm{ic} - S_\mathrm{end}$ and $\Delta T$ the temperature rise over $\Delta S$. Relative to the injected heat it is largest when all the melt fits in the top cell. The booked `step_dE_impact_J` integrates the heat of the actual re-melted profile, so the energy budget of an Aragog run closes.

![Entropy of a re-melted cell against its melted share](../../assets/validation/interior_energetics_remelt_blend.svg#only-light){ width="80%" }
![Entropy of a re-melted cell against its melted share](../../assets/validation/interior_energetics_remelt_blend_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the melted share $w$ of a cell, and the y-axis its entropy after the re-melt in J kg$^{-1}$ K$^{-1}$. $S_\mathrm{end}$ is the cell entropy before the re-melt, and $S_\mathrm{ic}$ = 3000 the entropy of the initial condition (dashed line). The solid line is `remelt_entropy` for a cell at $S_\mathrm{end}$ = 2400, and the dotted line for a hotter cell at 3950 (context). The hollow squares are the hand-computed values, and the filled circles the asserted values of the blend test. These are 2400 at $w = 0$, 2600 at $w = 1/3$, 2820 at $w = 0.7$, and 3950 for the hotter cell at $w = 0.5$. A pass means that each circle sits in its square: the cold cell moves its share, and the hot cell does not cool.

??? info "Test details"
    - Reference: the limits $f = 0$ and $f = 1$ of the rule, and the hand-computed blends above.
    - Tolerance: bit for bit at $f = 0$ and $f = 1$; relative 1e-15 for the blends and the scalar mantle.
    - Test id: `tests/interior_energetics/test_remelt.py::test_partial_weight_blends_by_mass_share_and_never_cools` (writes the plot)
    - Supporting tests: `tests/interior_energetics/test_remelt.py::test_weights_at_the_ends_are_exact`, `::test_full_weight_is_the_maximum_bit_for_bit`, `::test_scalar_mantle_moves_by_the_melted_share`
    - Command for the plot: `pytest -m reference_pinned tests/interior_energetics/test_remelt.py --validation-plots`
    - Command for the supporting tests: `pytest tests/interior_energetics/test_remelt.py`
