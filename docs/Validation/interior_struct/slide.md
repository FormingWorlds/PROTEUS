# Validation: the interior grid between two structure updates

## What this page checks

This page checks how PROTEUS moves the grid of the interior between two structure solves, with `interior_struct.zalmoxis.slide_between_updates = true`. [The interior grid between two structure updates](../../Explanations/structure_slide.md) explains the rule. Validation means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. We can calculate the right answer of both cases by hand:

- The first case changes the surface pressure and keeps the radii. The answer comes from the hydrostatic equation.
- The second case lets a planet contract evenly while each layer keeps its mass. The answer comes from the scaling laws of such a contraction.

If the moved grid were wrong, the pressure in the mantle and in the core would be wrong between two solves. The surface temperature, the temperature at the core-mantle boundary (CMB) and the heat loss of the run follow this pressure. Each case says why the check exists, what it tests, how we know the right answer and why it matters. A box "Test details" ends each case.

## Source under test

`src/proteus/interior_struct/slide.py`: the function `slid_mesh`, which moves the grid, and `interval_fraction`, which reads the position from the melt fraction. Both cases give the surface pressure to the code. They do not check how PROTEUS predicts it for the end of a step.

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

[^cite-zhangrogers2022]: J. Zhang, L. A. Rogers, *[Thermal Evolution and Magnetic History of Rocky Planets](https://doi.org/10.3847/1538-4357/ac8e65)*, The Astrophysical Journal, 938, 131, 2022. [SciX](https://scixplorer.org/abs/2022ApJ...938..131Z/abstract).
