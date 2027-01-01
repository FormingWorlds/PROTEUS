# Slope of the heat loss

## What this page checks

When `interior_energetics.surface_flux_law = "follow"`, the mantle can lose less heat as it cools during a step. PROTEUS needs to know how much the heat flux changes for each kelvin of change in the magma temperature. This ratio is the slope of the heat loss. A wrong slope changes how far the mantle cools in a long step.

This page compares the slope from the equations of an AGNI column with the change in flux between two separate solutions. The case below gives the reason, the setup, the reference and a plot. [Heat loss of the mantle during a step](../../Explanations/surface_heat_loss.md) gives the equations.

## Source under test

`src/proteus/atmos_clim/flux_slope.py` uses the atmospheric column that `src/proteus/atmos_clim/agni.py` solves.

## Tests

| Test | Reference | What it checks |
|---|---|---|
| `test_slow_flux_slope::test_the_slope_is_the_derivative_of_the_solved_flux` | Fluxes at magma temperatures 5 K above and below the central value | Slope for 3 gases and 2 surface layers, within 3 % or 0.005 W m$^{-2}$ K$^{-1}$, whichever is larger |

## Sensitivity of the heat loss to the magma temperature

**Why this check exists.** The Jacobian is the matrix of derivatives of the column equations with respect to the temperatures. PROTEUS reads the slope from the last entry of its inverse. A sign error or a wrong row can give a plausible but wrong value.

**What it tests.** The 3 atmospheres have different pressures and compositions. Thin CO$_2$ is mostly CO$_2$ at 1 bar. The reduced gas is rich in H$_2$ and CO at 40 bar. The nitrogen case is mostly N$_2$ at 100 bar. Their central magma temperatures are 1900, 2100 and 2600 K, respectively. In each case the test first uses a surface layer 1 cm thick. It then lets convection set the thickness. A layer that thins as the flux increases conducts heat more readily. The slope from the matrix must agree with the slope from separate solutions, within the tolerance in the box below.

**How we know the right answer.** For each gas and layer, the test solves the column at the central magma temperature $T$ and at $T \pm 5$ K. It keeps the gas composition fixed. If convection sets the thickness, it repeats the calculation at each temperature until the flux changes by at most 0.1 W m$^{-2}$. The reference slope is the difference of the two outer fluxes divided by 10 K. This calculation uses only the fluxes.

A black body gives a simple estimate of the radiative response, $4F_\mathrm{olr}/T_\mathrm{surf}$. Here $F_\mathrm{olr}$ is the outgoing thermal radiation and $T_\mathrm{surf}$ is the surface temperature. The test puts this estimate in series with the surface layer. It requires the estimate to miss the reference by more than 3 times the tolerance for both thick atmospheres. This checks that the test can distinguish the column response from the simpler estimate.

**Why it matters.** If the slope is too small, a long step can cool the mantle too far.

![Slope of heat loss for 3 gases with a fixed layer and a layer set by convection](../../assets/validation/atmos_clim_flux_slope_columns.svg#only-light){ width="90%" }
![Slope of heat loss for 3 gases with a fixed layer and a layer set by convection](../../assets/validation/atmos_clim_flux_slope_columns_dark.svg#only-dark){ width="90%" }

**How to read the plot.** Panel (a) uses the 1 cm layer, and in panel (b) convection sets the thickness. The horizontal axis names the gas: thin CO$_2$, reduced gas or nitrogen. The vertical axis shows the slope in W m$^{-2}$ K$^{-1}$ on a logarithmic scale. Open squares (`3 solves`) are the reference values, and their bars show the tolerance. Each circle (`slope of the code`), the slope from the matrix, must lie between the ends of its bar. The crosses (`black body`) show the black body estimates.

**Known limit.** This test holds the gas composition fixed. In a separate calculation the melt fraction increased by 0.001 per kelvin and CALLIOPE, the outgassing model, recalculated the gas at each temperature. Across 3 gas mixtures and both layers, the slope with recalculated gas, from fluxes 10 K apart, was 1.37 to 1.53 times the slope at fixed composition. This range applies only to those mixtures and that choice of melt fraction. No test in the repository covers it.

??? info "Test details"
    - Reference: central difference of two AGNI solutions 10 K apart. AGNI accepts a flux residual of 0.01 W m$^{-2}$ plus $10^{-6}$ of the absolute flux.
    - Tolerance: 3 % of the reference slope or 0.005 W m$^{-2}$ K$^{-1}$, whichever is larger.
    - Plot: drawn from the slopes in `tests/validation/data/surface_flux_law/column_slopes.csv`, because the last digits differ between Linux and macOS. Each slope of the test must agree with its stored value within 1 %. After a change of the model that moves a slope by more, write the new slopes into the file and make the plot again.
    - Test id: `tests/atmos_clim/test_slow_flux_slope.py::test_the_slope_is_the_derivative_of_the_solved_flux`
    - Command: `PROTEUS_CI_NIGHTLY=1 pytest -m reference_pinned tests/atmos_clim/test_slow_flux_slope.py --validation-plots`
    - Last compared: 27 December 2026.
