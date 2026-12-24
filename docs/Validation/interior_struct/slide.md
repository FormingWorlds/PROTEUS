# Validation: the interior grid between two structure updates

## What this page checks

PROTEUS moves the grid of the interior between two structure solves when `interior_struct.zalmoxis.slide_between_updates = true`. If the moved grid were wrong, the pressure in the mantle and in the core would be wrong between two solves. The surface temperature, the temperature at the core-mantle boundary (CMB) and the heat loss of the run follow this pressure.

Validation means that a test runs the code on a case where the answer comes from another source, and checks the result within a stated tolerance. The 5 cases compare the code with exact laws, with the steps of a coupled run, and with runs that use shorter steps. Each case says why the check exists, what it tests, how we know the right answer and why it matters; a box "Test details" ends it. [The interior grid between two structure updates](../../Explanations/structure_slide.md) explains how the grid moves.

## Source under test

The first 4 cases test `src/proteus/interior_struct/slide.py`:

- **A surface load** tests `slid_mesh`, which moves the grid.
- **An even contraction** also tests `interval_fraction`, which reads the position in the interval from the melt fraction.
- **The steps of a coupled run** and **the coupled runs of 2 planets** test `state_at_step_end` and `slide_structure`, which predict the surface pressure at the end of a step and write the grid.

The fifth case, **the core of a contracting planet**, tests `carry_core_across_update` in `src/proteus/interior_energetics/aragog_core.py`. This function gives the core its temperature on a new grid when `interior_energetics.aragog.core_bc = "core_module"`.

## A surface load moves the pressure at each depth by the load

**Why this check exists.** The surface pressure changes when the atmosphere grows or escapes. A code that changes only the top node, or that scales the whole pressure profile with the surface pressure, gives a wrong pressure at depth.

**What it tests.** The planet has a core of $1.9 \times 10^{24}$ kg and a mantle between 3400 and 6500 km whose density rises with depth. Its surface pressure is 30 MPa. The test adds 37 MPa for an atmosphere that grows, and removes 29 MPa for one that escapes. The pressure must change by the load at all 70 nodes. The radius, density, gravity and temperature must stay equal bit by bit.

**How we know the right answer.** Zhang & Rogers (2022)[^cite-zhangrogers2022] give the hydrostatic equation in mass coordinates: $\mathrm{d}P/\mathrm{d}m = -G m / (4 \pi r^4)$, with the pressure $P$, the mass $m$ inside the radius $r$ and the gravitational constant $G$. The right side holds no pressure. The test integrates this equation from the surface down to each node, starts it from the old and from the new surface pressure, and takes the difference.

**Why it matters.** The melt below the surface follows an adiabat that starts at the surface pressure. The surface temperature of a run, and with it the heat loss, follows this pressure.

![Pressure change against mantle mass fraction for 2 surface loads](../../assets/validation/interior_struct_slide_surface_load.svg#only-light){ width="80%" }
![Pressure change against mantle mass fraction for 2 surface loads](../../assets/validation/interior_struct_slide_surface_load_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the mantle mass fraction: 0 is the CMB and 1 the surface. The y-axis is the change of the pressure in MPa. The lines are the hydrostatic equation and the points the moved grid, at every 6th node. A pass means that the points lie on the lines, which are flat because the load is the same at each depth. The test checks all 70 nodes.

??? info "Test details"
    - Reference: hydrostatic equation in mass coordinates, Zhang & Rogers (2022), Eqs. 1 and 2.
    - Tolerance: relative 1e-6 between the pressure change and the difference of the 2 calculated pressures (round-off of the difference); relative 1e-12 between the moved pressure and the old pressure plus the load.
    - Discrimination: a pressure profile scaled with the surface pressure differs by more than 1 GPa at the CMB.
    - Last compared: 2026-12-22.
    - Test id: `tests/interior_struct/test_slide.py::test_a_surface_load_moves_the_pressure_of_each_layer_by_the_load`
    - Command: `pytest tests/interior_struct/test_slide.py -m reference_pinned --validation-plots`

## A contraction goes on as in the last interval

**Why this check exists.** Between two solves the code repeats the last change of the radii and pressures. Radii and pressures must be compared at equal mass, also when the nodes of the 2 solves lie at other depths. A comparison node by node gives each layer the change of another layer. The change of the surface pressure in the last interval must not count twice.

**What it tests.** The planet of the first case contracts evenly. The factor $x$ is each radius as a share of its value at the start:

| State | Factor $x$ | Melt fraction | Surface pressure |
|---|---:|---:|---:|
| First solve | 1 | 0.30 | 10 MPa |
| Second solve | 0.998 | 0.25 | 30 MPa |
| Moved grid | 0.996 | 0.20 | 45 MPa |

The melt fraction falls by the same amount twice, so the position $q$ must be 1 and the planet must have the radii, densities and gravity of $x = 0.996$. The pressure must change by the new load of 15 MPa, plus the part of the last change that did not come from the surface. The second solve has 70 evenly spaced nodes. The first solve has the same 70 nodes in one run of the test, and 53 nodes that lie closer together near the core in the other.

**How we know the right answer.** An even contraction has exact scaling laws. For layers of fixed mass, the radius goes with $x$, the density with $x^{-3}$, the gravity with $x^{-2}$, and the pressure difference to the surface with $x^{-4}$. The last law follows from the hydrostatic equation of the first case.

**Why it matters.** The rise of the CMB pressure heats the core and the deep mantle by compression. In this case the pressure at the CMB rises by 1.1 GPa. A grid that stays at the last solve misses all of it until the next solve.

![Pressure change since the last solve against mantle mass fraction](../../assets/validation/interior_struct_slide_pressure.svg#only-light){ width="80%" }
![Pressure change since the last solve against mantle mass fraction](../../assets/validation/interior_struct_slide_pressure_dark.svg#only-dark){ width="80%" }

![Radius change since the last solve against mantle mass fraction](../../assets/validation/interior_struct_slide_radius.svg#only-light){ width="80%" }
![Radius change since the last solve against mantle mass fraction](../../assets/validation/interior_struct_slide_radius_dark.svg#only-dark){ width="80%" }

**How to read the plots.** The x-axis is the mantle mass fraction: 0 is the CMB and 1 the surface. The y-axis is the change since the second solve, of the pressure in GPa and of the radius in km. The line is the exact planet at $x = 0.996$. Circles and crosses are the moved grid, with 70 and 53 nodes in the first solve. The dotted line is a grid that stays at the last solve. A pass in radius means that the circles and crosses lie on the line. In pressure the first circle, at the CMB, lies 1.0 % below the line, which is the known limit below. The test compares the radius and the repeated pressure change at all nodes, and the exact pressure change at the CMB.

**Known limit.** The code repeats the pressure change in a straight line, and the exact law is a power law. At the CMB the moved grid therefore misses 1.0 % of the exact pressure change, and the test allows 2 %. In a run the contraction can also slow down or speed up, which this case does not test.

??? info "Test details"
    - Reference: scaling laws of an even contraction at fixed layer mass (analytical).
    - Tolerance with 70 nodes: relative 1e-12 in radius, 1e-9 in density and gravity, 1 Pa in the repeated pressure change. With 53 nodes: relative 2e-6 in radius, 2e-4 in density, 4e-6 in gravity, 1 MPa in the repeated pressure change. In both: 1e-12 in $q$, and 2 % of the exact change of the CMB pressure.
    - Discrimination: a comparison at equal node number misses the radius by more than 300 km in the case with 53 nodes.
    - Last compared: 2026-12-22.
    - Test id: `tests/interior_struct/test_slide.py::test_a_homologous_contraction_goes_on_with_its_scaling_laws`
    - Command: `pytest tests/interior_struct/test_slide.py -m reference_pinned --validation-plots`

## The grid of a coupled run ends at the surface pressure of the step

**Why this check exists.** The grid of a step must end at the surface pressure that the planet has at the end of the step, but the code knows only the rows before it. It therefore predicts this pressure from the mass of the atmosphere. A pressure held at the start of the step, or a straight line through the old pressures, is a simpler rule. The check shows that both are too inexact.

**What it tests.** The test reads 13 stored steps of a coupled run of GJ 9827 d (3 Earth masses), from 8.75 to 10.00 Myr. The steps are 100,000 yr long, the last one 50,000 yr, and 3 of them end with a structure solve. The function `slide_structure` moves the grid through these steps again. The miss is the pressure on top of the grid minus the surface pressure at the end of the step. It must keep 2 limits:

- 100 bar in all rows;
- 12 bar in each row without a solve, from the third row after the start of the window or after a solve.

**How we know the right answer.** The surface pressure at the end of the step is in the output of the run. PROTEUS computes it after the step, from the atmosphere that the outgassing and escape modules left and from the radius and gravity of the planet. The predicted pressure is not used there. In the 10 steps without a solve, the pressure at the CMB of the replayed grid also equals the one of the run to $10^{-6}$ bar. A step with a solve stores the grid of the solve, so this second comparison leaves it out.

**Why it matters.** The melt below the surface follows an adiabat that starts at the top of the grid. In other runs of this planet the surface temperature follows the pressure on the grid with 0.008 to 0.010 K/bar. The limit of 100 bar is therefore an error of about 1 K, and 12 bar about 0.1 K. The test does not check a temperature. The "Test details" box says how the factor was measured.

| Rule for the pressure | Largest miss, rows without a solve | Largest miss, rows with a solve | Largest miss, 4 rows with the limit of 12 bar | Keeps the limits |
|---|---:|---:|---:|---|
| Code: trend of the mass of the atmosphere | 28.5 bar | 74.2 bar | 2.6 bar | yes |
| Straight line through the pressures | 238.8 bar | 73.5 bar | 7.1 bar | no |
| Pressure held at the start of the step | 435.6 bar | 311.3 bar | 320.9 bar | no |

![Miss of the surface pressure in each step for 3 rules](../../assets/validation/interior_struct_slide_surface_pressure.svg#only-light){ width="80%" }
![Miss of the surface pressure in each step for 3 rules](../../assets/validation/interior_struct_slide_surface_pressure_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the time at the end of the step in Myr. The y-axis is the miss in bar: above zero the pressure on the grid is too high. Dots are the code, crosses the straight line and squares the held pressure. The upper panel compares the 3 rules, and the lower panel shows the code alone on a finer scale. Dashed lines are the limit of 100 bar. The bars with caps are the limit of 12 bar, drawn in the 4 rows where it holds. A ring marks a row with a solve. A pass means that all dots of the code lie between the dashed lines, and in the 4 rows inside the bars.

**The limits were set after the measurement.** The first limit, set before the rows were read, was 12 bar in all rows without a solve. The code does not meet it: 3 of these 10 rows miss by 14.0, 23.6 and 28.5 bar. The 2 limits above replaced it when these numbers were known. The case therefore shows how large the error is and keeps it from growing. It is no blind test of the rule.

**Known limits.** The misses have 2 causes:

- **Rows after a start or a solve, up to 28.5 bar.** The outgassing answers the new structure within 2 rows, and a straight line cannot foresee this. The mass of the interior also changes once more in the row after a solve, because the interior module then writes the mass of its own grid. In the row with 28.5 bar, the gas gives 19.0 bar and the interior mass 9.5 bar.
- **Row of a solve, up to 74 bar.** The solve finds another radius and another interior mass than the moved grid had. The grid of the step was made before the solve and cannot hold this change.

The straight line breaks the limit of 100 bar only in the first 2 steps, where the grid of this run moved for the first time and the surface pressure jumped with the radius. After a solve it misses by up to 84 bar, which the limits allow. A unit test covers this difference: at a fixed gas mass, a jump of the pressure must give no trend.

??? info "Test details"
    - Reference: `P_surf` at the end of each step of the coupled run.
    - Tolerance: 100 bar in all 13 rows; 12 bar in the 4 rows without a solve from the third row on; $10^{-6}$ bar between the CMB pressures of the replayed grid and of the run in the 10 rows without a solve.
    - Discrimination: the held pressure misses by more than 100 bar in all 13 rows, the straight line in 2 rows. The line reads the pressures over the same rows as the code reads the masses.
    - Temperature per bar, first source: 8 rows, from 8.849 to 9.549 Myr, of a run with a straight line through the pressures, against a run with a solve in each step of 25,000 yr. A fit of the surface temperature against the pressure on the grid gives 0.0079 K/bar with a free offset and 0.0101 K/bar through zero.
    - Temperature per bar, second source: the step to 9.749 Myr, done twice with only the predicted pressure changed. A grid pressure 85 bar higher gives a surface 0.76 K warmer, or 0.0089 K/bar. These runs are not stored in the repository.
    - Data: `tests/data/structure_slide/coupled_runs.npz`, 15 helpfile rows and 6 grids of the run; the file names the commit of the run.
    - Last compared: 2026-12-24.
    - Test id: `tests/interior_struct/test_slide_validation.py::test_the_grid_of_a_coupled_run_ends_at_the_surface_pressure_of_the_step`
    - Command: `pytest tests/interior_struct/test_slide_validation.py -m reference_pinned --validation-plots`

## The temperatures of 2 coupled runs follow runs with a solve in each step

**Why this check exists.** The first 3 cases check pressures. A user reads temperatures, and in a run each step starts from the errors of the steps before it. This case shows how large the error of the temperatures is, and which setting keeps it small.

**What it tests.** One of the [triggers of a structure solve](../../Explanations/model.md#structure-interior-coupling) divides the dissolved mass of water, and that of hydrogen, by the mantle mass. `update_dw_comp_abs` is the relative change of either fraction since the last solve that can start another one. The case has 2 planets: GJ 9827 d with 3 Earth masses, from 8.75 to 10.00 Myr, and a planet of 1 Earth mass at 1 au from its star, from 5.00 to 6.00 Myr. Each planet has a run with the default 0.05 and a run with 0.025, both with steps of 100,000 yr (the last step of GJ 9827 d has 50,000 yr). GJ 9827 d uses the default core option `core_bc = "energy_balance"`, the other planet `"core_module"`. The runs are stored. The limits were set before the runs:

- 1 K for the temperatures at the surface and at the CMB, at the end of each step;
- 0.001 for the melt fraction of the mantle;
- 0.1 % for the mass that has escaped since the start of the window.

The test reads the temperatures from the stored runs. It also calls `slide_structure` again for each stored step. At 6 depths the radius, pressure, density and gravity must be those of the run, and at the centre the pressure. A step with a solve stores the grid of the solve, so this comparison leaves it out.

**How we know the right answer.** Each planet also has 2 runs that solve the structure in each step, with steps of 12,500 and 25,000 yr. We assume that half the step gives half the error. Twice the first run minus the second one is then the result for very small steps. This is the reference. A second estimate from steps of 25,000 and 50,000 yr checks the assumption: from the second step on it differs by less than 0.2 K.

**Why it matters.** The temperature at the CMB sets the heat flow out of the core, and the temperature at the surface the heat loss of the planet.

| Largest error | GJ 9827 d, 0.05 | GJ 9827 d, 0.025 | 1 Earth mass, 0.05 | 1 Earth mass, 0.025 | Limit |
|---|---:|---:|---:|---:|---:|
| CMB temperature | **1.37 K** | 0.90 K | **1.17 K** | 0.63 K | 1 K |
| Surface temperature | 0.80 K | 0.80 K | 0.25 K | 0.25 K | 1 K |
| Melt fraction | 0.0008 | 0.0008 | 0.0003 | 0.0004 | 0.001 |
| Escaped mass | **0.18 %** | **0.15 %** | **0.37 %** | **0.33 %** | 0.1 % |
| Structure solves in the window | 3 | 5 | 1 | 2 | |

The table and the plots use the reference from steps of 12,500 and 25,000 yr. Values above the limit are bold. The default 0.05 misses the limit of the CMB temperature in 3 of 13 steps of GJ 9827 d and in 2 of 10 steps of the other planet. All of these steps come before the first solve of the window reaches the interior. With 0.025 both temperatures keep the limit in all steps. A finer reference for the first step of GJ 9827 d gives 0.92 K at the CMB, see the known limits. A grid that stays between the solves misses the CMB temperature by up to 8.9 K and 4.4 K.

![Error of the temperature at the core-mantle boundary against time for 2 planets and 2 settings](../../assets/validation/interior_struct_slide_coupled_t_cmb.svg#only-light){ width="80%" }
![Error of the temperature at the core-mantle boundary against time for 2 planets and 2 settings](../../assets/validation/interior_struct_slide_coupled_t_cmb_dark.svg#only-dark){ width="80%" }

![Error of the surface temperature against time for 2 planets and 2 settings](../../assets/validation/interior_struct_slide_coupled_t_surf.svg#only-light){ width="80%" }
![Error of the surface temperature against time for 2 planets and 2 settings](../../assets/validation/interior_struct_slide_coupled_t_surf_dark.svg#only-dark){ width="80%" }

**How to read the plots.** The x-axis is the time at the end of the step in Myr. The y-axis is the error in K: above zero the run is too hot. Squares are the default 0.05 and dots 0.025. The band is the limit of 1 K. A pass means that all dots lie in the band. The squares leave it at the CMB, which the test asserts too.

**The escaped mass does not pass.** The test compares the total mass that has escaped since the start of the window. Its error is above 0.1 % after the first step of both planets, with both settings. In GJ 9827 d it keeps the limit from the second step on. In the other planet it keeps the limit from the seventh step on with 0.025, and in no step with 0.05. The escape step uses the escape rate at its end, so its error depends on the length of the step and not only on the grid.

**Known limits.**

- **Stored temperatures.** The test does not run the interior or the atmosphere again. In steps without a solve it checks the grid at 6 depths and the pressure at the centre, within the tolerances below. It does not see a change between these depths or in another module.
- **First step.** The runs start from a row of a run whose grid did not move. The heat loss of this row holds for the whole first step, so the first step is too hot at the CMB with both settings. For GJ 9827 d this step needs a finer reference: twice a run with steps of 3125 yr minus a run with steps of 6250 yr. Against it the run with 0.025 is 0.92 K too hot at the CMB and 0.73 K too cold at the surface. The CMB error is below 1 K, but the distance of 0.08 K is only about as large as the scatter of this reference from step to step, 0.07 K.
- **Second planet.** Its runs continued the surface pressure and not the mass of the atmosphere. The present code gives a pressure on the grid that differs by at most 2.1 bar.
- **Step to 5.90 Myr of the run with 1 Earth mass and 0.05.** The atmosphere solver ended at its limit of 900 s, and the run kept the last converged atmosphere for this step. This depends on the speed of the machine. A second run ended this step without a converged atmosphere too, and its temperatures differ by at most 0.005 K. The logs and the second run are not in the repository.

??? info "Test details"
    - Reference: the limit of small steps, twice the run with steps of 12,500 yr minus the run with steps of 25,000 yr, both with a structure solve in each step.
    - Error of the reference: the largest difference to the estimate from 25,000 and 50,000 yr is 0.160 K at the CMB and 0.066 K at the surface for GJ 9827 d from the second step on, and 0.019 K and 0.105 K in all steps of the other planet. In the first step of GJ 9827 d it is 0.53 K and 1.37 K, because the steps of 50,000 yr are too long there. The scatter of the finer reference is the root mean square distance of its CMB temperature to a parabola in time, over the 12 common steps of the 2 runs from 8.78 to 8.85 Myr. The repository holds only the values of these 2 runs at the end of the first step.
    - Tolerance: 1 K in both temperatures and 0.001 in the melt fraction, in all steps. In the steps without a solve the pressure of the replayed grid equals the one of the run within $10^{-6}$ bar (GJ 9827 d) and 2.1 bar (1 Earth mass), and the radius, density and gravity within a relative $10^{-9}$.
    - Not passed: 0.1 % in the escaped mass. The second test pins the steps that miss it.
    - Discrimination: the default 0.05 misses the CMB temperature by more than 1 K in 3 and 2 steps; a grid that stays misses it by more than 4 K.
    - Data: `tests/data/structure_slide/coupled_runs.npz`: 4 runs with their rows and grids, and the values of all runs at the end of each step. The file names the commits.
    - Last compared: 2026-12-24.
    - Test ids: `tests/interior_struct/test_slide_validation.py::test_solves_at_a_change_of_2_5_percent_keep_the_temperatures_of_2_planets_within_1_K` and, for the escaped mass, `tests/interior_struct/test_slide_validation.py::test_the_escaped_mass_of_the_coupled_runs_misses_its_limit_in_the_first_steps`
    - Command: `pytest tests/interior_struct/test_slide_validation.py --validation-plots`

## The core of an evenly contracting planet heats with the exact law

**Why this check exists.** When the grid contracts, the core gets a smaller radius and new pressures. With `core_bc = "core_module"` PROTEUS then computes the core temperature that keeps the total entropy of the core. A small error in this rule would add up over the many steps of a run. The case does not cover the other core options.

**What it tests.** A liquid core of $1.89 \times 10^{24}$ kg starts at 5315 K at the CMB. It contracts evenly by 0.2 % of its radius in 10 structure updates. `carry_core_across_update` gives the temperature after each update. The rise is 9.955 K, and the code must keep the exact law within $10^{-4}$ K after each update.

**How we know the right answer.** Let $x$ be the radius as a share of its start value. Each layer keeps its mass. In an even contraction the density then goes with $x^{-3}$, the gravity with $x^{-2}$ and the pressure difference between a layer and the CMB with $x^{-4}$. The test lets the pressure at the CMB go with $x^{-4}$ too, so the pressure of each layer follows the same law.

The liquid core lies on an adiabat before and after the update. The update keeps the total entropy of the core, but not the entropy of each layer. Let $T$ be the temperature at the CMB and $s$ the temperature of a layer divided by $T$. The entropy of a layer changes per unit mass by $c_p\, \mathrm{d}\ln (s T) - (\alpha/\rho)\, \mathrm{d}P$, with the density $\rho$, a constant expansion coefficient $\alpha$ and a constant heat capacity $c_p$. The mean over the mass of the core must be zero.

Two integrals give the answer. The integral of $\mathrm{d}P/\rho$ is $4 (P/\rho)(1/x - 1)$. On the adiabat $\ln s$ is the integral of $\alpha g / c_p$ over the distance to the CMB. The gravity $g$ goes with $x^{-2}$ and the distance with $x$, so $\ln s$ goes with $1/x$ and changes by $\ln s\,(1/x - 1)$. Here $P$, $\rho$ and $s$ are those at the start. With the start temperature $T_0$ at the CMB and the mean $\langle\,\rangle$ over the mass:

$$\ln\frac{T}{T_0} = K \left(\frac{1}{x} - 1\right), \qquad K = \left\langle \frac{4 \alpha P}{\rho c_p} - \ln s \right\rangle \approx 0.934.$$

The test uses the full value of $K$ and not the rounded one.

**Why it matters.** The core holds a large part of the heat of the planet. Its temperature drives the heat flow into the mantle and sets when the inner core starts to freeze.

![Rise of the core temperature against the contraction, and its miss from the exact law](../../assets/validation/interior_struct_slide_core_contraction.svg#only-light){ width="80%" }
![Rise of the core temperature against the contraction, and its miss from the exact law](../../assets/validation/interior_struct_slide_core_contraction_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the contraction of the core radius in percent. The upper panel shows the rise of the core temperature in K: the line is the exact law and the dots the code. The dotted line is a core whose adiabat keeps its shape, which is 1.4 K too hot at the end. The lower panel shows the miss of the code in $10^{-5}$ K. Dots are the code, crosses the code with a finer grid, and dashed lines the limit.

A pass needs 3 things. The dots lie between the dashed lines. The last cross lies more than 5 times closer to zero than the last dot. The dotted line ends more than 0.1 K above the exact law.

**Known limit.** The code misses the exact law by $-2.1 \times 10^{-5}$ K at the end. It comes from the grid that the code uses for the core: 256 parcels of equal mass and a table of 513 radii. With 1024 parcels and 8193 radii the miss is $-0.3 \times 10^{-5}$ K. The core in this case is liquid, so the case does not check a core that freezes.

??? info "Test details"
    - Reference: total entropy of a core at fixed layer mass in an even contraction (analytical), with $K = 0.933775$ from an integral over 200,001 radii.
    - Tolerance: $10^{-4}$ K after each of the 10 updates. With 1024 parcels and 8193 radii the last miss is more than 5 times smaller (measured: 6.8 times).
    - Parts of the miss, from runs of this case that refine 2 of the 3 numbers at a time (the test does not repeat them): $-2.7 \times 10^{-5}$ K from the 256 parcels, $+0.7 \times 10^{-5}$ K from the 513 radii, and $-0.02 \times 10^{-5}$ K from the 10 updates, because the code takes the mean density of 2 states.
    - Discrimination: a core whose adiabat keeps its shape is more than 0.1 K too hot.
    - Last compared: 2026-12-24.
    - Test id: `tests/interior_energetics/test_aragog_core.py::test_a_core_that_contracts_evenly_heats_with_the_exact_law`
    - Command: `pytest tests/interior_energetics/test_aragog_core.py -m reference_pinned --validation-plots`

[^cite-zhangrogers2022]: J. Zhang, L. A. Rogers, *[Thermal Evolution and Magnetic History of Rocky Planets](https://doi.org/10.3847/1538-4357/ac8e65)*, The Astrophysical Journal, 938, 131, 2022. [SciX](https://scixplorer.org/abs/2022ApJ...938..131Z/abstract).
