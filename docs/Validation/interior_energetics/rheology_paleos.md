# Elastic properties of solid and liquid MgSiO3

## What this page checks

A partially molten layer contains crystals and melt. The PALEOS tables give the density, adiabatic bulk modulus and unrelaxed shear modulus of each phase at the pressure and temperature of the layer.
This test compares the table reader in `rheology_paleos.py` with an independent evaluation by the PALEOS Python API.
It checks the six inputs to the [Nur mush profile](../../Reference/config/interior.md#mush-rheology-interior_energeticsrheology). The configuration rejects the Nur profile, even with these tables installed.

The interpolation, the handling of missing nodes, the bridging of empty pressure rows and the clamping onto each pressure row's valid temperature range are checked against synthetic tables with an analytic bilinear answer, in `tests/interior_energetics/test_rheology_paleos.py`.

## Tables against the PALEOS API

**Why this check exists.** The reader picks the columns of the PALEOS export by position and interpolates on its grid. A shifted column, swapped phases or a wrong axis gives end members of the right order of magnitude, so nothing reports it.

**What it tests.** At 50 GPa and 3000 K, inside both tables (the liquid table starts at 2321 K at that pressure), the interpolated density, adiabatic bulk modulus and shear modulus of bridgmanite and of the melt must reproduce the PALEOS Python API to 2e-3, and the solid must be more than 3 times stiffer in shear than the melt.

**How we know the right answer.** The PALEOS Python API (`paleos.mgsio3_eos`, Wolf15 bridgmanite and Wolf18 melt; Attia et al. (2026)[^cite-attia2026], A&A 713, A225) computes the same quantities directly. The tolerance covers the bilinear interpolation on the 150 points-per-decade grid.

**Why it matters.** The Nur calculation uses these six values in each layer. The shear modulus measures how strongly each phase resists distortion. Interchanging the solid and melt columns would assign the weaker response to the crystals.

![Relative difference of the six end members between the tables and the PALEOS API](../../assets/validation/rheology_paleos_api_crosscheck.svg#only-light)
![Relative difference of the six end members between the tables and the PALEOS API](../../assets/validation/rheology_paleos_api_crosscheck_dark.svg#only-dark)

*PALEOS v2 table values against the API at 50 GPa and 3000 K.*

**How to read the plot.** Each point shows the table value divided by the API value, minus one, in thousandths. Zero means agreement. The shaded band spans the allowed relative difference of ±0.002. All six points must lie inside it.

??? info "Test details"
    - Reference: PALEOS Python API, `paleos.mgsio3_eos` (cross-implementation check).
    - Tolerance: relative 2e-3; the solid shear modulus must exceed 3 times the melt value.
    - Test id: `tests/interior_energetics/test_rheology_paleos_tables.py::test_tables_match_paleos_api_for_bridgmanite_and_melt`
    - Command: `pytest -m reference_pinned tests/interior_energetics/test_rheology_paleos_tables.py --validation-plots`
    - Last compared: 2026-12-18.

## Notes

The elastic moduli are those of PALEOS (columns `K_T K_S mu` after `phase`): `K_S` from the equation of state of each phase, the solid shear modulus from Stixrude & Lithgow-Bertelloni (2005)[^cite-stixrude2005] with the parameters of Stixrude & Lithgow-Bertelloni (2024)[^cite-stixrude2024] at the PALEOS volume, and the unrelaxed melt shear modulus from the MgSiO3 glass moduli of Ghosh et al. (2014)[^cite-ghosh2014] at the melt density. The file names come from the list that the data download fetches (`_PALEOS_2PHASE_FILES` in `src/proteus/utils/data.py`).

PALEOS returns NaN for the solid shear modulus beyond the maximum of its third-order finite-strain expansion (post-perovskite above about 3.9 TPa), while rho and K_S stay finite. In each temperature column, the run of missing mu that reaches the high-pressure edge of the table is filled with `mu / K_S = (mu / K_S)_last (rho / rho_last)^(-1/3)`, anchored at the last finite node, and a warning is logged when a layer uses these values. The exponent is the limit of an ionic lattice in a degenerate electron gas (shear modulus proportional to rho^(4/3), bulk modulus to rho^(5/3)): the ratio keeps falling with compression but never reaches zero. This is a closure, not a PALEOS result. The fall of mu/K_S in PALEOS steepens toward the cutoff (d ln(mu/K_S) / d ln rho from -0.7 at 0.2-1 TPa to -2.3 at 3-3.9 TPa), the signature of the truncated expansion rather than of the material, so the expansion is uncertain well before the cutoff. A core-mantle boundary at 3.9 TPa needs roughly 36 to 50 Earth masses (core mass fraction 0.2 to 0.5) in the Noack & Lasbleis (2020)[^cite-noack2020] scaling that PROTEUS uses for its first estimate, extrapolated far beyond Earth mass, so the region is a guard against stopping a run rather than a regime the model is built for.

For a layer hotter than the liquidus, PROTEUS evaluates the crystals at the Zalmoxis `PALEOS-liquidus`. The header of the [PALEOS v2 solid table](https://doi.org/10.5281/zenodo.25242964) sets the upper limit at 1.2 times the melting temperature on each isobar. This cutoff sets the extent of the table and does not mark a loss of crystal stability. Across the pressure nodes from 0.1 GPa to 1 TPa, the smallest gap between the last valid temperature and the liquidus is 336.5 K at 0.156 GPa. At 0.1 GPa the gap is 343.7 K. NaN mu on the hot side of a column is not filled; any query there is clamped onto the valid temperature range. Pressure rows without a valid node are dropped before interpolation, so a query on one is bridged from its neighbours; pressures beyond the table take the edge value.

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy & Astrophysics, 713, A225, 2026. [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).

[^cite-stixrude2005]: L. Stixrude, C. Lithgow-Bertelloni, *[Thermodynamics of mantle minerals - I. Physical properties](https://doi.org/10.1111/j.1365-246X.2005.02642.x)*, Geophysical Journal International, 162, 610-632, 2005. [SciX](https://scixplorer.org/abs/2005GeoJI.162..610S/abstract).

[^cite-stixrude2024]: L. Stixrude, C. Lithgow-Bertelloni, *[Thermodynamics of mantle minerals - III: the role of iron](https://doi.org/10.1093/gji/ggae126)*, Geophysical Journal International, 237, 1699-1733, 2024. [SciX](https://scixplorer.org/abs/2024GeoJI.237.1699S/abstract).

[^cite-ghosh2014]: D. B. Ghosh, B. B. Karki, L. Stixrude, *[First-principles molecular dynamics simulations of MgSiO3 glass: Structure, density, and elasticity at high pressure](https://doi.org/10.2138/am.2014.4631)*, American Mineralogist, 99, 1304-1314, 2014. [SciX](https://scixplorer.org/abs/2014AmMin..99.1304G/abstract).

[^cite-noack2020]: L. Noack, M. Lasbleis, *[Parameterisations of interior properties of rocky planets. An investigation of planets with Earth-like compositions but variable iron content](https://doi.org/10.1051/0004-6361/202037723)*, Astronomy & Astrophysics, 638, A129, 2020. [SciX](https://scixplorer.org/abs/2020A%26A...638A.129N/abstract).
