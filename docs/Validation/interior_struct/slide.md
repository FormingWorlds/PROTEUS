# Validation: the interior grid between two structure updates

## What this page checks

This page checks how PROTEUS moves the grid of the interior between two structure solves, with `interior_struct.zalmoxis.slide_between_updates = true`. [The interior grid between two structure updates](../../Explanations/structure_slide.md) explains the rule. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. We can calculate the right answer of the first 2 cases by hand, and the third one compares the prediction with the end of the step in a stored PROTEUS run:

- The first case changes the surface pressure and keeps the radii. The answer comes from the hydrostatic equation.
- The second case lets a planet contract evenly while each layer keeps its mass. The answer comes from the scaling laws of such a contraction.
- The third case takes the steps of a coupled run. The answer is the surface pressure that the run reached at the end of each step.

If the moved grid were wrong, the pressure in the mantle and in the core would be wrong between two solves. The surface temperature, the temperature at the core-mantle boundary (CMB) and the heat loss of the run follow this pressure. Each case says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends each case.

## Source under test

`src/proteus/interior_struct/slide.py`: the function `slid_mesh`, which moves the grid, and `interval_fraction`, which reads the position from the melt fraction. The first 2 cases give the surface pressure to `slid_mesh`. The third case checks how `state_at_step_end` and `slide_structure` predict it for the end of a step.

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

**How we know the right answer.** The surface pressure at the end of the step is in the output of the run. PROTEUS computes it after the step, from the atmosphere that the outgassing and escape modules left and from the radius and gravity of the planet. The predicted pressure is not used there. In the 10 steps without a solve, the pressure on top of the replayed grid also equals the stored one to $10^{-6}$ bar. A step with a solve stores the grid of the solve, so this second comparison leaves it out.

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
    - Tolerance: 100 bar in all 13 rows; 12 bar in the 4 rows without a solve from the third row on; $10^{-6}$ bar between the top pressures of the replayed and the stored grid in the 10 rows without a solve.
    - Discrimination: the held pressure misses by more than 100 bar in all 13 rows, the straight line in 2 rows. The line reads the pressures over the same rows as the code reads the masses.
    - Temperature per bar, first source: 8 rows, from 8.849 to 9.549 Myr, of a run with a straight line through the pressures, against a run with a solve in each step of 25,000 yr. A fit of the surface temperature against the pressure on the grid gives 0.0079 K/bar with a free offset and 0.0101 K/bar through zero.
    - Temperature per bar, second source: the step to 9.749 Myr, done twice with only the predicted pressure changed. A grid pressure 85 bar higher gives a surface 0.76 K warmer, or 0.0089 K/bar. These runs are not stored in the repository.
    - Data: `tests/data/structure_slide/gj9827d_rows.npz`, 15 helpfile rows and 6 grids of the run; the file names the commit of the run.
    - Last compared: 2026-12-23.
    - Test id: `tests/interior_struct/test_slide_validation.py::test_the_grid_of_a_coupled_run_ends_at_the_surface_pressure_of_the_step`
    - Command: `pytest tests/interior_struct/test_slide_validation.py -m reference_pinned --validation-plots`

[^cite-zhangrogers2022]: J. Zhang, L. A. Rogers, *[Thermal Evolution and Magnetic History of Rocky Planets](https://doi.org/10.3847/1538-4357/ac8e65)*, The Astrophysical Journal, 938, 131, 2022. [SciX](https://scixplorer.org/abs/2022ApJ...938..131Z/abstract).
