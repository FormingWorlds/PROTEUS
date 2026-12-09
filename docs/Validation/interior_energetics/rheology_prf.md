# rheology_prf.py Validation

## What this page checks

This page checks `src/proteus/interior_energetics/rheology_prf.py`, which gives the tidal modules the elastic moduli and the bulk viscosity of a partially molten mantle. It has two profiles: the fits of Kervazo et al. (2021), which take the melt fraction alone, and the critical-porosity model of Nur et al. (1998), which mixes the solid and melt moduli of PALEOS. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this part of the code is wrong, a tidal run dissipates its heat in the wrong layers without an error message. Each case below says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends each case.

The Nur profile is not available yet: it needs the PALEOS tables with elastic moduli. Its formulas are checked here on fixed end members, so the checks hold when the tables arrive.

## Hashin-Shtrikman shear bounds

**Why this check exists.** The Nur profile takes the shear modulus of a crystal suspension from the Hashin-Shtrikman (HS) lower bound. A wrong coefficient, or the solid and melt swapped, gives a modulus that still lies between the end members, so nothing reports it.

**What it tests.** The HS bounds for a solid with shear modulus 120 GPa and a melt with 10 GPa, at melt volume fractions 0.1, 0.5 and 0.9. Both bounds must equal the closed form of Berryman (1995) to 1e-12, lie inside the Voigt and Reuss averages, and equal the common modulus when the two phases share it (also as plain floats, where a division by the modulus difference would fail).

**How we know the right answer.** Berryman (1995) writes each bound as `[(1 - v)/(mu_s + zeta) + v/(mu_l + zeta)]^-1 - zeta`, with `zeta = mu/6 (9K + 8mu)/(K + 2mu)` of the melt for the lower and of the solid for the upper bound. Equal moduli are an analytical limit.

**Why it matters.** The lower bound sets the shear modulus of the mush above the critical melt fraction, where the tides dissipate most.

![HS shear bounds against the Voigt and Reuss averages and the Berryman closed form](../../assets/validation/rheology_prf_hs_bounds.svg#only-light){ width="80%" }
![HS shear bounds against the Voigt and Reuss averages and the Berryman closed form](../../assets/validation/rheology_prf_hs_bounds_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the melt volume fraction and the y-axis the shear modulus. The solid and dashed lines are the upper and lower HS bounds from the code; the dotted and dash-dotted lines are the Voigt and Reuss averages. The circles and squares are the Berryman closed form at the tested fractions. A pass means that the markers lie on the code lines, and both lines lie between the Voigt and Reuss averages. The Reuss average lies more than 20 % below the lower bound at v = 0.5, so a Reuss average in place of the bound fails.

??? info "Test details"
    - Reference: Hashin and Shtrikman (1963, J. Mech. Phys. Solids 11, 127); Berryman (1995, Mixture theories for rock properties, AGU Reference Shelf 3); Hill (1952, Proc. Phys. Soc. A 65, 349).
    - Tolerance: relative 1e-12 against the closed form; 1e-15 for equal moduli.
    - Test id: `tests/interior_energetics/test_rheology_prf.py::test_hs_shear_bounds_analytical_limits`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_rheology_prf.py --validation-plots`

## Bulk viscosity of the Nur profile

**Why this check exists.** The bulk (compaction) viscosity sets how much a layer dissipates when it is compressed. A dilute-limit formula in its place gives too large a value at high melt fraction without an error message.

**What it tests.** `zeta = (4/3) eta (1 - v) / v` for a shear viscosity eta. At v = 0.25 it must be 4 eta to 1e-12. Pure melt gives a small positive floor, a solid gives a large finite value, and the value stays below the bound for empty pores.

**How we know the right answer.** Prud'homme and Bird (1978), as given by Simpson, Spiegelman and Weinstein (2010, eq. 11b). The dilute form of Taylor (1954), `(4/3) eta / v`, gives 5.33 eta at v = 0.25, 33 % more.

**Why it matters.** Obliqua builds the complex bulk modulus of each layer from this viscosity.

![Bulk viscosity over shear viscosity against melt volume fraction](../../assets/validation/rheology_prf_bulk_viscosity.svg#only-light){ width="80%" }
![Bulk viscosity over shear viscosity against melt volume fraction](../../assets/validation/rheology_prf_bulk_viscosity_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Both axes are logarithmic: the x-axis is the melt volume fraction, the y-axis the ratio of bulk to shear viscosity. The solid line is the code and the dashed line the dilute form; they agree at small v and part at large v. The circle is the pinned value 4 at v = 0.25. A pass means that the circle lies on the solid line.

??? info "Test details"
    - Reference: Prud'homme and Bird (1978, J. Non-Newtonian Fluid Mech. 3, 261); Simpson, Spiegelman and Weinstein (2010, eq. 11b; arXiv:0903.0437).
    - Tolerance: relative 1e-12; the dilute form must differ by more than 30 %.
    - Test id: `tests/interior_energetics/test_rheology_prf.py::test_bulk_viscosity_prudhomme_bird_form`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_rheology_prf.py --validation-plots`

## Kervazo fits and their critical crystal fraction

**Why this check exists.** Kervazo et al. (2021) tabulate the critical fraction of their fits as a crystal fraction, while the code takes the melt fraction. Reading it as a melt fraction moves the transition and gives a plausible curve, so nothing reports it.

**What it tests.** For the viscosity, the shear modulus and the bulk modulus, the code at melt fractions 0, 0.1, 0.3, 0.5 and 0.8 must equal the law of Costa et al. (2009) in the crystal fraction 1 - phi with the Table 3 parameters, to 1e-10. Pure melt must return the melt value of the fit.

**How we know the right answer.** Kervazo et al. (2021), Table 3 and eqs. 1-3, with the law written out again in the test. Reading the critical fraction as a melt fraction changes the value at phi = 0.5 by at least a factor 2.6 in every channel.

**Why it matters.** The dummy interior, and every tidal run with `rheology_elastic_prf = "kervazo"`, takes its moduli from these fits.

![Kervazo viscosity fit against the Costa form](../../assets/validation/rheology_prf_kervazo_visc.svg#only-light){ width="80%" }
![Kervazo viscosity fit against the Costa form](../../assets/validation/rheology_prf_kervazo_visc_dark.svg#only-dark){ width="80%" }

![Kervazo shear modulus fit against the Costa form](../../assets/validation/rheology_prf_kervazo_shear.svg#only-light){ width="80%" }
![Kervazo shear modulus fit against the Costa form](../../assets/validation/rheology_prf_kervazo_shear_dark.svg#only-dark){ width="80%" }

![Kervazo bulk modulus fit against the Costa form](../../assets/validation/rheology_prf_kervazo_bulk.svg#only-light){ width="80%" }
![Kervazo bulk modulus fit against the Costa form](../../assets/validation/rheology_prf_kervazo_bulk_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the melt fraction and the y-axis, logarithmic, the viscosity or modulus. The solid line is the code, the circles the Costa law with the Table 3 critical crystal fraction, and the dotted vertical line the critical melt fraction phist = 1 - phi_*. The dashed line is the law with phi_* read as a melt fraction, drawn where it is defined. A pass means that the circles lie on the solid line, and the dashed line is far from them.

??? info "Test details"
    - Reference: Kervazo et al. (2021, A&A 650, A72), Table 3; Costa, Caricchi and Bagdassarov (2009, G-cubed 10, Q03010).
    - Tolerance: relative 1e-10; the swapped reading must differ by more than a factor 2.5 at phi = 0.5.
    - Test id: `tests/interior_energetics/test_rheology_prf.py::test_kervazo_table3_critical_crystal_fraction`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_rheology_prf.py --validation-plots`

## Nur modified Voigt bound

**Why this check exists.** The Nur profile scales the Voigt average with a critical melt fraction v_c. The plain Voigt average, which ignores v_c, gives a slightly stiffer mush, and nothing reports it.

**What it tests.** With v_c = 0.45, the bulk modulus must be `(1 - v/v_c) K_s + (v/v_c) K_c` below v_c, with K_c the Reuss average at v_c, and the Reuss average above it, to 1e-12. For a melt without rigidity the shear modulus must be `(1 - v/v_c) mu_s`. The bulk modulus must be continuous at v_c.

**How we know the right answer.** Nur, Mavko, Dvorkin and Galmudi (1998), p. 361. The plain Voigt average is 3 % higher at v = 0.15.

**Why it matters.** One-phase tidal solvers take this saturated bulk modulus with the Nur profile.

![Nur modified Voigt bulk and shear moduli against melt volume fraction](../../assets/validation/rheology_prf_nur_modified_voigt.svg#only-light){ width="80%" }
![Nur modified Voigt bulk and shear moduli against melt volume fraction](../../assets/validation/rheology_prf_nur_modified_voigt_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the melt volume fraction and the y-axis the modulus. The solid lines are the bulk and shear moduli from the code, the circles the formula of the paper, and the dashed line the plain Voigt average. The dotted vertical line is v_c, where the shear modulus reaches zero. A pass means that the circles lie on the bulk-modulus line, below the dashed line.

??? info "Test details"
    - Reference: Nur, Mavko, Dvorkin and Galmudi (1998, The Leading Edge 17(3), 357-362; doi:10.1190/1.1437977), p. 361.
    - Tolerance: relative 1e-12 on the bulk modulus; 1e-6 on the shear modulus; the plain Voigt average must be more than 3 % higher at v = 0.15.
    - Test id: `tests/interior_energetics/test_rheology_prf.py::test_nur_modified_voigt_matches_paper_formula`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_rheology_prf.py --validation-plots`

## Gassmann saturation of the Nur frame

**Why this check exists.** The two-phase tidal solvers rebuild the saturated modulus from the dry frame, the grain and the melt moduli with the Biot-Gassmann relation. If the frame the code hands them is not the dry limit of the Nur bound, the solver gets a different mush from the one-phase solvers.

**What it tests.** With v_c = 0.3, the Gassmann modulus of the dry frame `K_d = (1 - v/v_c) K_s`, with Biot coefficient v/v_c, must equal the saturated Nur curve to 1e-10. The Biot storativity must stay positive. A storativity with the porosity 1 - v in place of alpha - v must be at least 10 GPa softer at v = 0.1.

**How we know the right answer.** Nur et al. (1998), p. 361, and Gassmann (1951): the identity holds algebraically.

**Why it matters.** The two-phase solvers read these drained and grain moduli once the Nur profile is available.

![Gassmann saturation of the Nur dry frame against the saturated modified Voigt curve](../../assets/validation/rheology_prf_gassmann_nur.svg#only-light){ width="80%" }
![Gassmann saturation of the Nur dry frame against the saturated modified Voigt curve](../../assets/validation/rheology_prf_gassmann_nur_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the melt volume fraction and the y-axis the bulk modulus. The solid line is the saturated Nur curve, the dash-dotted line the dry frame, the circles the Gassmann modulus of the frame, and the crosses the same with the wrong storativity. A pass means that the circles lie on the solid line and the crosses below it.

??? info "Test details"
    - Reference: Nur et al. (1998), p. 361; Gassmann (1951).
    - Tolerance: relative 1e-10; the wrong storativity must miss by more than 10 GPa at v = 0.1.
    - Test id: `tests/interior_energetics/test_rheology_prf.py::test_gassmann_of_nur_frame_reproduces_saturated_modified_voigt`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_rheology_prf.py --validation-plots`

## Notes

The solid and melt end members of the Nur profile are taken at the layer's (P, T) from the PALEOS MgSiO3 solid and liquid tables, including the unrelaxed melt shear modulus; their validation is on the [rheology_paleos.py page](rheology_paleos.md).

The Kervazo fits treat the mush as one phase and give no drained or melt bulk modulus; the profile leaves those at zero. Their bulk viscosity is `eta / phi` (Kervazo et al. 2021, eq. 4). With Obliqua, both profiles take `(4/3) eta / 1e-15` below `orbit.obliqua.solid.porosity_thresh`, where the melt is isolated and cannot compact.

The Kervazo fits previously used phist = 0.4 for all three channels. With the Table 3 values the log-midpoint of the transition, in melt fraction, moves from 0.303 to 0.336 for the viscosity, from 0.353 to 0.356 for the shear modulus and from 0.534 to 0.468 for the bulk modulus; the solid values at phi = 0 become 1.0e19 Pa s (was 1.3e19), 59.7 GPa (65.9) and 200 GPa (148).

Nur et al. (1998) scale the Voigt and Reuss bounds with an empirical critical porosity per rock class (0.05 to 0.8, their Table 1) and relate it to the porosity of the random close packing (0.36 for identical spheres). The scaled interpolation is not a rigorous bound: the dry frame (1 - v/v_c) K_s exceeds the HS upper bound for empty pores for v_c above about 0.4 (by 3 % at 0.45 and 15 % at 0.6), so the frame is capped there. For a melt with a finite shear modulus the suspension modulus is the HS lower bound rather than the Reuss average, which lies 22 to 32 % below it for the MgSiO3 mush at 25 GPa; for a melt of vanishing rigidity both vanish and the paper's formula is recovered.
