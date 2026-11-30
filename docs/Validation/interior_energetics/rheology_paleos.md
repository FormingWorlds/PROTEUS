# Validation: `src/proteus/interior_energetics/rheology_paleos.py`

This page tracks the `@pytest.mark.reference_pinned` tests that anchor the end members
of the crystal-melt mush (density, adiabatic bulk modulus and unrelaxed shear modulus of
the solid and the melt) against the PALEOS equation-of-state package. Last comparison:
2026-11-30.

| Test id | Reference | Source page | Scope |
|---|---|---|---|
| `tests/interior_energetics/test_rheology_paleos_tables.py::test_tables_match_paleos_api_for_bridgmanite_and_melt` | PALEOS Python API (`paleos.mgsio3_eos`, Wolf15 bridgmanite and Wolf18 melt; Attia et al. 2026, A&A 713, A225) | n/a (cross-implementation) | At 50 GPa and 2000 K the interpolated solid and liquid tables reproduce rho, K_S and mu of the API to 2e-3. Slow nightly tier; runs when the installed PALEOS 2-phase MgSiO3 tables (FWL_DATA) carry the `K_T K_S mu` columns. |

## Notes

The elastic moduli are those of PALEOS (columns `K_T K_S mu` after `phase`): `K_S` from
the equation of state of each phase, the solid shear modulus from Stixrude and
Lithgow-Bertelloni (2005) with their 2024 parameters at the PALEOS volume, and the
unrelaxed melt shear modulus from the MgSiO3 glass moduli of Ghosh et al. (2014) at the
melt density. The interpolation, the handling of missing nodes and the clamping onto each
pressure row's valid temperature range are checked against synthetic tables with an
analytic bilinear answer.

PALEOS returns NaN for the solid shear modulus beyond the maximum of its third-order
finite-strain expansion (post-perovskite above about 3.9 TPa), while rho and K_S stay
finite. In each temperature column, the run of missing mu that reaches the high-pressure
edge of the table is filled with `mu / K_S = (mu / K_S)_last (rho / rho_last)^(-1/3)`,
anchored at the last finite node, and a warning is logged when a layer uses these values.
The exponent is the limit of an ionic lattice in a degenerate electron gas (shear modulus
proportional to rho^(4/3), bulk modulus to rho^(5/3)): the ratio keeps falling with
compression but never reaches zero. This is a closure, not a PALEOS result. The fall of
mu/K_S in PALEOS steepens toward the cutoff (d ln(mu/K_S) / d ln rho from -0.7 at
0.2-1 TPa to -2.3 at 3-3.9 TPa), the signature of the truncated expansion rather than of
the material, so the expansion is uncertain well before the cutoff. A core-mantle boundary
at 3.9 TPa needs roughly 36 to 50 Earth masses (core mass fraction 0.2 to 0.5) in the
Noack and Lasbleis (2020) scaling that PROTEUS uses for its first estimate, extrapolated
far beyond Earth mass, so the region is a guard against stopping a run rather than a
regime the model is built for.

The crystals of a layer hotter than the liquidus are evaluated at the liquidus (the
Zalmoxis `PALEOS-liquidus` that the interior melts on): no crystal exists above it, and
the solid table's own stability edge, where mu collapses towards zero, lies at least
390 K above that liquidus between 0.1 GPa and 1 TPa (closest at 0.1 GPa). NaN mu on the
hot side of a column is not filled; any query there is clamped onto the valid temperature
range.
