# The interior grid between two structure updates

How does the interior know that the planet contracts, when the structure is solved only now and then?

Zalmoxis solves the structure of the planet (radii, pressure, density, gravity) at some rows of a run only. With `interior_struct.zalmoxis.slide_between_updates = true`, PROTEUS moves the grid of the interior in each step between two of these solves. The surface pressure moves the pressure of all layers. The contraction of the last interval goes on, with the melt fraction of the mantle as its clock.

The option is off by default. It needs the zalmoxis structure with `update_interval > 0`, and the aragog interior with `scalar_gravity_override = false`. Any other choice stops the run with a config error.

## Why the grid must move

A mantle that freezes contracts, so the pressure in the planet rises. A higher pressure heats a layer that keeps its entropy, as a bicycle pump heats air. The core and the deep mantle feel this heating at all times.

Without the option, the grid keeps the radii and the pressures of the last solve. The next solve brings the whole contraction of the interval at once. The interior takes the new pressures in the step after the solve, and with them all of the heating of the interval. The temperature at the core-mantle boundary (CMB) then jumps in 1 row.

The surface has a similar error. The melt at the top of the mantle follows an adiabat that starts at the surface pressure. With an old surface pressure in the grid, the surface temperature is too low while the atmosphere grows, and too high while it escapes. This error changes the heat loss of the planet.

## Which state the grid belongs to

The interior needs the grid at the end of its step, but the melt fraction $\Phi$ and the surface pressure $P_s$ are known only at the start. PROTEUS continues their last change over the real step, the first-order predictor of Piperno & Farhat (2000)[^cite-pipernofarhat2000]. It reads the change from the last row that is at least half a step old, so a very short row cannot give a wild value. Rows before the last giant impact do not count. Without such a row the present values stay. The predicted $\Phi$ stays between 0 and 1. A planet without an atmosphere has $P_s$ = 1 atm in the grid.

The surface pressure is the weight of the atmosphere on 1 m², $P_s = M_\mathrm{atm}\, g / (4 \pi R^2)$, with the mass of the atmosphere $M_\mathrm{atm}$, the gravity $g$ and the planet radius $R$. The mass grows or falls smoothly, but a structure solve corrects $R$ and $g$ in one row, and $P_s$ jumps with them. PROTEUS therefore continues the mass: it continues the change of $M_\mathrm{atm}$ in the last rows, and multiplies the pressure of the row by the ratio of the new mass to the old one (between 1/2 and 2). The factor $(R / R_\mathrm{end})^4$ then gives the pressure at the radius $R_\mathrm{end}$ of the moved grid, because $g$ goes with $R^{-2}$ at a fixed interior mass. In GJ 9827 d with steps of 100,000 yr, a straight line through the pressures themselves ends 80 bar too low in the step after a solve, and the surface temperature is 0.8 K too low there; with the mass, it ends 1 bar too high there and 29 bar too low in the step after the solve before it. The [validation page](../Validation/interior_struct/slide.md#the-grid-of-a-coupled-run-ends-at-the-surface-pressure-of-the-step) compares all steps of this run.

Each step computes the grid again from the 2 solves. An error of the prediction in one step does not add to the grid of the next one.

## How the grid moves

All changes are read at equal mass fraction $f$ of the mantle: $f = 0$ at the CMB and $f = 1$ at the surface. The change of the earlier solve is interpolated to the nodes of the last one. In the equations, $k$ is the last solve and $k-1$ the solve before it, $\Phi$ and $P_s$ are the predicted values, all pressures are in Pa and all radii in m.

**The clock.** The melt fraction $\Phi$ of the whole mantle says how far the planet is in its contraction. The position $q$ is 0 at the last solve, and 1 when $\Phi$ has changed by as much as in the last interval:

$$q = \min\left[2,\ \max\left(0,\ \frac{\Phi - \Phi_k}{\Phi_k - \Phi_{k-1}}\right)\right].$$

When $\Phi$ hardly changed between the 2 solves, it is no clock and $q = 0$ (see the limits below).

**The radius** $r$ repeats the change of the last interval:

$$r(f) = r_k + q\,(r_k - r_{k-1}).$$

**The pressure** $P$ gets the change of the surface pressure at each depth, and $q$ times the part of the last change that did not come from the surface:

$$P(f) = P_k + (P_s - P_{s,k}) + q\,\left[(P_k - P_{k-1}) - (P_{s,k} - P_{s,k-1})\right].$$

The surface pressure adds the same amount at each depth because of the hydrostatic equation in mass coordinates, $\mathrm{d}P/\mathrm{d}m = -G m / (4 \pi r^4)$, which Zhang & Rogers (2022)[^cite-zhangrogers2022] use in their Eqs. 1 and 2. Here $m$ is the mass inside $r$, and $G$ the gravitational constant. The right side holds no pressure. A layer of fixed mass and radius therefore keeps its pressure difference when the load on top changes.

**Density and gravity** follow from the mass. The density of a layer changes with the inverse of its volume, and the gravity with $r^{-2}$. A common factor on the density then keeps the total mass of the mantle. The central pressure follows from a core that contracts evenly: the pressure difference from the centre to the CMB grows with $R_\mathrm{core}^{-4}$, where $R_\mathrm{core}$ is the core radius.

## Example: GJ 9827 d

A run of the planet GJ 9827 d (3 Earth masses) with a melt fraction of 0.304 takes a step of 100,000 yr, some time after a solve. The position is $q = 0.69$. Against the last solve, the surface pressure is 0.12 GPa higher, the CMB pressure 0.88 GPa higher, the planet radius 11.1 km smaller and the core radius 1.1 km smaller.

## How often the structure must be solved

Which value of `update_dw_comp_abs` keeps the error small when the grid moves? Use 0.025 in place of the default 0.05:

```toml
[interior_struct.zalmoxis]
slide_between_updates = true
update_dw_comp_abs = 0.025
```

PROTEUS divides the dissolved mass of water, and that of hydrogen, by the mantle mass. A relative change of 2.5 % in either fraction since the last solve can then start another one; [Structure-interior coupling](model.md#structure-interior-coupling) gives the smallest fraction and the shortest time between 2 solves. The grid repeats the contraction of the last interval, and a shorter interval is a better guide to the next one.

The setting was tested on 2 planets with steps of up to 100,000 yr, against [runs with a structure solve in each step](../Validation/interior_struct/slide.md#the-temperatures-of-2-coupled-runs-follow-runs-with-a-solve-in-each-step):

| Planet and window | Setting | Largest error at the CMB | Largest error at the surface | Structure solves |
|---|---:|---:|---:|---:|
| GJ 9827 d, 1.25 Myr | 0.05 | 1.4 K | 0.8 K | 3 |
| GJ 9827 d, 1.25 Myr | 0.025 | 0.9 K | 0.8 K | 5 |
| 1 Earth mass at 1 au, 1 Myr | 0.05 | 1.2 K | 0.25 K | 1 |
| 1 Earth mass at 1 au, 1 Myr | 0.025 | 0.6 K | 0.25 K | 2 |

**Cost.** One structure solve took 60 to 110 s on 1 processor core. That is about the time of a whole step of the GJ 9827 d run, and 1/8 of a step of the other run.

The smaller value does not repair everything. The first step after the option goes on has almost the same temperature errors with both values. The escaped mass is off by 0.15 to 0.37 % after this step. Other planets were not tested.

## Limits

The contraction waits or stops in 4 cases:

- **Start and giant impact.** The contraction starts after 2 structure updates in the run, because the structure of the initial condition and the one right after an impact start no interval. Until then $q = 0$, and only the surface pressure moves the grid.
- **Melt fraction that hardly changes.** The change of $\Phi$ between the 2 solves must be larger than $10^{-6}$ and larger than 1 % of $\Phi$ at the last solve. Otherwise it is no clock and $q = 0$. A fully molten or fully solid mantle is such a case.
- **Melt fraction that turns back.** $q$ is 0 for as long as $\Phi$ is on the other side of its value at the last solve. Each step checks this again.
- **Long interval.** The last interval is repeated at most twice, so $q$ stops at 2.

The grid is less exact in 4 cases:

- **First crystals.** A molten mantle cools and contracts while $\Phi$ stays at 1. The interval in which the first crystals form holds this contraction too, so the grid runs ahead in the interval after it.
- **Change of speed.** The contraction per change of $\Phi$ is not constant. The grid runs ahead of the next solve when the contraction slows down, and behind it when the contraction speeds up. The next solve corrects this in one step.
- **Shortened step.** When the interior solver fails and tries again with a shorter step, the grid stays the one for the end of the planned step. The next step corrects this.
- **Failed solve.** PROTEUS keeps the previous structure, and the grid goes on from the last good solve.

The run stops in 2 cases:

- **Grid of another structure.** `data/zalmoxis_output.dat` does not have the radii of the row, as after a failed solve that a full disk kept from being taken back.
- **Grid that is no planet.** The radius does not rise outwards, the pressure does not fall outwards, a value is not finite, the surface pressure is below 0, a density is not above 0, or the mass below a node differs from that of the solve by more than 0.1 % of the mantle mass.

## What a run writes

The moved grid replaces `data/zalmoxis_output.dat`, so this file holds the grid of the current row. The [output columns](../Reference/output.md#planet-structure) `R_int`, `R_core`, `P_cmb`, `P_center`, `gravity` and `core_density` follow the grid. `P_surf` is the pressure of the atmosphere in bar and not the predicted value. `struct_slide_q` holds $q$; it is 0 in a row with a structure update, because that row holds the grid of the solve. The interior snapshot `data/<time>_int.nc` keeps the 2 solves and the grid. A run that stops between two solves therefore resumes on the grid it had. When the option is switched off at such a resume, the grid and $q$ stay as they are until the next structure update.

The output column `step_dE_compression_J` compares the layers by node number and not at equal mass. In the run of the example above it is 9 to 13 % smaller than the work at equal mass. It is a diagnostic: no part of the run and no check uses it.

**Try it.** [The interior grid between two structure updates](../Tutorials/structure_slide.md) runs a planet with a grid that moves, a grid that stays, and a solve in each step.

**Where this is checked.** [The interior grid between two structure updates](../Validation/interior_struct/slide.md). The errors of the table above come from [the case with 2 coupled runs](../Validation/interior_struct/slide.md#the-temperatures-of-2-coupled-runs-follow-runs-with-a-solve-in-each-step).

[^cite-zhangrogers2022]: J. Zhang, L. A. Rogers, *[Thermal Evolution and Magnetic History of Rocky Planets](https://doi.org/10.3847/1538-4357/ac8e65)*, The Astrophysical Journal, 938, 131, 2022. [SciX](https://scixplorer.org/abs/2022ApJ...938..131Z/abstract).
[^cite-pipernofarhat2000]: S. Piperno, C. Farhat, *[Design of Efficient Partitioned Procedures for the Transient Solution of Aeroelastic Problems](https://doi.org/10.1080/12506559.2000.10511480)*, Revue Européenne des Éléments Finis, 9, 655-680, 2000.
