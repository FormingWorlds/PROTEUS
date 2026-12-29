# Validation: the lid and the open surface in the atmosphere call

## What this page checks

This page checks how the atmosphere sees a thin solid crust, the sub-grid lid of Aragog, at the surface (`src/proteus/atmos_clim/common.py`).
Under a lid the surface has two parts at one surface temperature: the part covered by the lid and the open part, where the melt conducts through the skin.
Validation here means that we run the code on a case where another source gives the right answer, and the test checks that the code gives that answer within a stated tolerance.
The right answer comes from 3 sources:

- algebra, for the first 2 cases: two conductors in parallel, and a sum of two fluxes, have closed forms;
- a numerical derivative of the surface balance, for the third case;
- stored coupled runs with the response off, on the same code version, for the fourth case.

If this part of the code were wrong, the atmosphere would solve for the wrong surface temperature, or the interior would lose more or less heat than the atmosphere takes.
Each case below says why the check exists, what it tests, how we know the right answer and why it matters; the box "Test details" at the end of each case gives the reference, the tolerance, the test id and the command.

**Terms of this page.**

- Lid weight $w$: the share of the surface under the lid, from 0 (no lid) to 1 (a full lid).
- Conductance $G$, in W m$^{-2}$ K$^{-1}$: the heat flux through a layer for each kelvin of temperature difference across it. $G_\mathrm{skin} = k / d$ is the conductance of the skin, with $k$ its conductivity and $d$ its thickness; $G_\mathrm{lid}$ is that of the lid.
- $T_b$: the temperature at the base of the lid, the solidus with `lid_mush_base`, the setting that runs the lid in PROTEUS. $T_\mathrm{node}$: the temperature of the top node of the interior mesh, under the open part. $T_m = \max(T_\mathrm{node}, T_b)$: the open node as the coupling uses it, held at least at the lid base (a model choice: melt under the open surface is not colder than the solidus). $T_\mathrm{surf}$: the surface temperature.
- $F_\mathrm{atm}$: the net flux that the atmosphere carries away. $C$: the cap, the flux that the last atmosphere balance gave the lid part.

The physics of the lid in the coupling is on the page [Sub-grid lid and the surface skin](../../Explanations/lid_coupling.md).

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/atmos_clim/test_common.py::test_the_call_flux_is_the_parallel_sum_of_the_lid_and_the_open_surface` | Analytical limit: two conductors in parallel at one surface temperature | `lid_boundary` at 110 surface temperatures, 4 weights, 3 lid conductances | 2026-11-08 |
| `tests/atmos_clim/test_common.py::test_the_weighted_parts_sum_to_f_atm` | Analytical limit: the sum of the two weighted parts | `lid_flux_cap` and `lid_open_flux` at 21 weights, 3 ratios $r$ and 2 lid conductances | 2026-11-19 |
| `tests/atmos_clim/test_lid_open_flux_instep.py::test_the_response_is_the_change_of_the_shared_surface` | Derivative of the shared surface balance (central difference) | the response of the run, `lid_open_fields` passed to Aragog's `open_conductance`, at 19 weights and 3 slopes $F'$ | 2026-11-18 |
| `tests/interior_energetics/test_lid_open_flux_coupled.py::test_the_open_part_carries_the_coupled_runs_through_the_live_lid_step` | Stored coupled runs with the response off | 2 segments of 1 Earth-mass runs through the lid onset | 2026-11-20 |

## The atmosphere call sees the lid and the open surface in parallel

**Why this check exists.** AGNI and the dummy atmosphere solve the surface balance against one skin. The code must write the two parts of the surface as one skin with the same flux at every surface temperature. A skin added in series with the lid, or a lid that conducts more than the open surface, gives the atmosphere the wrong flux, and the test sees both.

**What it tests.** The function `lid_boundary` returns the skin thickness $d_\mathrm{call}$ and the melt temperature $T_\mathrm{magma,call}$ of the call. The test computes the flux of that one skin, $\frac{k}{d_\mathrm{call}}(T_\mathrm{magma,call} - T_\mathrm{surf})$, at 110 surface temperatures from 300 to 1390 K. It uses $T_b$ = 1400 K, $T_\mathrm{node}$ = 1500 K (so $T_m = T_\mathrm{node}$), a 10 mm skin with $k$ = 2 W m$^{-1}$ K$^{-1}$ ($G_\mathrm{skin}$ = 200 W m$^{-2}$ K$^{-1}$), the weights 0, 0.3, 0.7 and 1, and a lid conductance of 1/4, 1 and 2 times $G_\mathrm{skin}$. The expected flux is the sum of the two parts,

$$F = w \min(G_\mathrm{lid}, G_\mathrm{skin}) (T_b - T_\mathrm{surf}) + (1 - w)\, G_\mathrm{skin} (T_m - T_\mathrm{surf}).$$

**How we know the right answer.** Two layers side by side, at one surface temperature, conduct in parallel: their fluxes add. The lid conductance is capped at $G_\mathrm{skin}$, so that a lid never loses more heat than the open surface would. The one skin of the call has the conductance $G = w \min(G_\mathrm{lid}, G_\mathrm{skin}) + (1 - w) G_\mathrm{skin}$ and the melt temperature $(w \min(G_\mathrm{lid}, G_\mathrm{skin}) T_b + (1 - w) G_\mathrm{skin} T_m) / G$, the mean of $T_b$ and $T_m$ weighted by the two conductances, so its flux equals $F$ at every $T_\mathrm{surf}$.

**Why it matters.** The atmosphere sets the surface temperature from this flux. The surface temperature then sets the heat the interior loses and the weight of the lid in the next step.

![Flux of the call against the surface temperature for 4 lid weights, with the skin in series as a dashed line](../../assets/validation/atmos_clim_lid_parallel_sum.svg#only-light){ width="80%" }
![Flux of the call against the surface temperature for 4 lid weights, with the skin in series as a dashed line](../../assets/validation/atmos_clim_lid_parallel_sum_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the surface temperature in K, the vertical axis the flux of the call in kW m$^{-2}$. The plot shows the lid conductance of $G_\mathrm{skin}/4$. The solid lines are the closed form $F$ for each weight $w$, and the dots are the flux of `lid_boundary`. The dots lie on the lines. The dashed line is context, computed in the test: a skin in series with the lid at $w = 1$, which conducts 20 % less.

??? info "Test details"
    - Reference: analytical limit, two conductors in parallel at one surface temperature.
    - Tolerance: relative $10^{-12}$ at each surface temperature.
    - Discrimination (computed in the test): at $w = 1$ a skin in series with the lid gives 0.8 of $F$ at $G_\mathrm{lid} = G_\mathrm{skin}/4$ and 0.5 at $G_\mathrm{lid} = G_\mathrm{skin}$. A lid without the cap at $G_\mathrm{skin}$ gives 2 times $F$ at $G_\mathrm{lid} = 2 G_\mathrm{skin}$. Each of these fails the main comparison at all 110 surface temperatures.
    - Test id: `tests/atmos_clim/test_common.py::test_the_call_flux_is_the_parallel_sum_of_the_lid_and_the_open_surface`
    - Command: `pytest tests/atmos_clim/test_common.py -k parallel_sum_of_the_lid` (add `--validation-plots` to write the plot pair)

## The two parts of the surface sum to the atmosphere flux

**Why this check exists.** After the atmosphere step the coupling splits `F_atm` into two start fluxes, the lid part and the open part $F_\mathrm{open}$ (the column `lid_F_open`), and their weighted sum must not count a flux twice or lose one. The test fails for 2 wrong forms of the open part:

- an open part equal to $F_\mathrm{atm}$ counts the lid part twice, because $F_\mathrm{atm}$ already holds it;
- an open part equal to the skin flux scaled by $r$, the ratio of $F_\mathrm{atm}$ to the skin balance of the call, loses the share $w C (r - 1)$ of the gap that falls on the lid.

**What it tests.** The test builds a surface with $T_\mathrm{surf}$ = 900 K, the temperatures and skin of the first case, and $G_\mathrm{lid}$ = 100 and 400 W m$^{-2}$ K$^{-1}$ (half of $G_\mathrm{skin}$ and twice it, where the cap at $G_\mathrm{skin}$ acts). It sets $F_\mathrm{atm}$ to $r$ times the skin balance of the call, for $r$ = 0.95, 1 and 1.06, at 21 weights from 0 to 1. The ratio $r$ says how far the atmosphere is from the skin balance; AGNI closes it only to its solver tolerance. The code gives the open part the rest of the atmosphere flux, $F_\mathrm{open} = (F_\mathrm{atm} - w L) / (1 - w)$ per open area, with $L$ the signed flux of the lid part in the call; for a surface below $T_b$, as here, $L$ is the cap $C$ ([explanation](../../Explanations/lid_coupling.md#what-the-interior-takes)). The test checks the sum

$$w C + (1 - w) F_\mathrm{open} = F_\mathrm{atm}.$$

A property test, `test_the_weighted_parts_sum_to_f_atm_on_both_sides_of_the_lid_base` in `tests/atmos_clim/test_lid_open_flux_instep.py`, checks the same sum with the signed lid flux at up to 400 random states, with `F_atm` of either sign and the surface on either side of $T_b$.

**How we know the right answer.** The sum is the flux that the atmosphere carries away, by the definition of the open part, so the case checks that `lid_open_flux` and `lid_flux_cap` use the same lid flux, the cap at $G_\mathrm{skin}$ included. The test computes $C = \min(G_\mathrm{lid}, G_\mathrm{skin}) (T_b - T_\mathrm{surf})$ and the skin balance from these formulas, not from the code. At $r = 1$ the open part is the second term of the parallel sum of the first case, the skin flux $G_\mathrm{skin}(T_m - T_\mathrm{surf})$.

**Why it matters.** The interior loses the sum of the two parts. A flux counted twice would cool the interior too fast under a growing lid, and a flux lost would let it cool too slowly.

![Sum of the two weighted parts divided by the atmosphere flux, against the lid weight, for 3 ratios r](../../assets/validation/atmos_clim_lid_open_part_sum.svg#only-light){ width="80%" }
![Sum of the two weighted parts divided by the atmosphere flux, against the lid weight, for 3 ratios r](../../assets/validation/atmos_clim_lid_open_part_sum_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the lid weight $w$, the vertical axis the sum $w C + (1 - w) F_\mathrm{open}$ divided by $F_\mathrm{atm}$, for $G_\mathrm{lid}$ = 100 W m$^{-2}$ K$^{-1}$. The dots are the sum from `lid_flux_cap` and `lid_open_flux`; they lie at 1 for every weight below 1. The dashed lines are the sum with the open part equal to the skin flux scaled by $r$, $1 - w C (r - 1) / F_\mathrm{atm}$, for comparison. At $w = 1$ the open area is 0, and both give the lid part alone, $C / F_\mathrm{atm} = 1/r$.

**Known limit.** This sum checks the row diagnostic `lid_F_open` per unit open area. The residual `lid_F_resid` is $F_\mathrm{atm} - B$ per unit total area, where $B$ is the skin balance of the atmosphere call. Its contribution to `lid_F_open` grows as $1/(1-w)$. For an open fraction of $10^{-9}$ or less, `lid_F_open` stores $F_\mathrm{atm}$. Aragog solves for its own surface temperature $T_\mathrm{surf}$ and takes $(1-w)G_\mathrm{skin}(T_m-T_\mathrm{surf})$ through the open area. This term vanishes at full cover. See [What the interior takes](../../Explanations/lid_coupling.md#what-the-interior-takes).

??? info "Test details"
    - Reference: analytical limit, the sum of the two weighted parts from the definitions of the cap and the open part.
    - Tolerance: relative $10^{-12}$ at each weight below 1, and $1/r$ to $10^{-12}$ at $w = 1$.
    - Discrimination (computed in the test): at $w = 0.5$ and $G_\mathrm{lid} = G_\mathrm{skin}/2$, an open part equal to $F_\mathrm{atm}$ misses $F_\mathrm{atm}$ by 21 % at $r = 1$, and the skin flux scaled by $r$ misses it by $w C (r - 1)$, 1.7 % at $r = 1.06$.
    - Test id: `tests/atmos_clim/test_common.py::test_the_weighted_parts_sum_to_f_atm`
    - Command: `pytest tests/atmos_clim/test_common.py -k test_the_weighted_parts_sum_to_f_atm` (add `--validation-plots` to write the plot pair)

## The response of the shared surface to the melt temperature

**Why this check exists.** The open melt and the lid share a surface temperature $T_\mathrm{surf}$. When the melt warms, the open area loses more heat and the lid conducts less. A test of the sum alone can miss errors of opposite sign.

**What it tests.** At fixed lid fraction $w$, change the melt temperature $T_m$ by $\pm 10^{-3}$ K. Compare the changes in the open, covered and total fluxes from Aragog's `at_cover` with the response of the PROTEUS surface balance. The test uses 19 fractions from 0.05 to 0.95 and atmosphere slopes $F'$ of 0.05, 0.306 and 3 W m$^{-2}$ K$^{-1}$. These slopes are test inputs.

**How we know the right answer.** Let $s$ be the central difference of $T_\mathrm{surf}$ with respect to $T_m$. The lid base stays at the same temperature. Its flux per unit total area therefore changes by $-wG_\mathrm{lid}s$ per kelvin of melt temperature. The atmosphere takes $F's$, so the open part must supply $(F'+wG_\mathrm{lid})s$. For example, take $w=0.703$ and conductances $G_\mathrm{lid}=7.27$, $G_\mathrm{skin}=200$ and $F'=0.306$ in W m$^{-2}$ K$^{-1}$. A rise of 1 K in the melt adds 4.964 W m$^{-2}$ through the open part and subtracts 4.684 W m$^{-2}$ through the lid. The net increase is 0.280 W m$^{-2}$.

**Why it matters.** The net response sets how much more heat reaches the atmosphere. The separate contributions determine how the loss divides between the melt and the lid.

![Net flux response divided by the atmosphere slope at successive lid fractions](../../assets/validation/atmos_clim_lid_open_response.svg#only-light){ width="80%" }
![Net flux response divided by the atmosphere slope at successive lid fractions](../../assets/validation/atmos_clim_lid_open_response_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis gives the fraction $w$ that the lid covers. The vertical axis gives the net flux response divided by $F'$, a dimensionless ratio. The lines show $s$ from the PROTEUS surface balance. The open symbols show the Aragog response for each slope in W m$^{-2}$ K$^{-1}$. The surface warms less as the lid covers more of the melt.

??? info "Test details"
    - Reference: the derivative of the shared surface balance, by central difference at $\pm 10^{-3}$ K.
    - Tolerance: relative $10^{-7}$ at each weight and slope.
    - Discrimination: the series response without the lid part, $(1 - w)\, G_\mathrm{skin} F' / (G_\mathrm{skin} + F')$, is 47 % below the reference at $w$ = 0.5 and $F'$ = 3 W m$^{-2}$ K$^{-1}$; the test asserts a miss of more than 10 %, and the code with that form fails the main comparison.
    - Test id: `tests/atmos_clim/test_lid_open_flux_instep.py::test_the_response_is_the_change_of_the_shared_surface`
    - Slope guard: `tests/atmos_clim/test_lid_open_flux_instep.py::test_the_grey_secant_cuts_a_cooling_and_a_warming_secant` and `tests/atmos_clim/test_lid_open_flux_instep.py::test_without_a_finite_other_end_the_cut_is_the_grey_tangent` check the cut, and `tests/interior_energetics/test_lid_open_flux_guards.py::test_update_solver_cuts_the_slope_at_the_grey_secant_of_the_last_2_rows` checks it at its call site after a warming and a cooling step.
    - Command: `pytest tests/atmos_clim/test_lid_open_flux_instep.py -k shared_surface` (add `--validation-plots` to write the plot pair)

## Coupled runs through the lid onset

**Why this check exists.** The response of the previous case must also work in a coupled run. In the first step after a lid forms, the interior must lose about what the atmosphere takes, and the surface temperature must not swing. The test fails if a stored run with the response books an interior loss outside the atmosphere flux band of that step, clips the magma temperature, or moves the surface by 2/3 or more of the change in the same step with the response off. The runs with the response off lie inside their band too: the band checks the energy closure of each run, and the change of the surface and of the magma temperature in that step separates the runs.

**What it tests.** Two segments of 1 Earth-mass runs, each from a stored row with a live lid (its weight is above 0). The first segment runs to 10 Myr on a mesh with a 1500 m bottom cell at the core-mantle boundary, the second to 8.82 Myr on a mesh with a 3000 m bottom cell. Each segment is run with the response and with the response off, so that the open part keeps its start value through each step. All rows after the stored row come from one code version. In each pair the 2 runs agree up to the live-lid row, so the step after it shows the effect of the response alone. Later rows differ because the runs took different paths, and the test does not credit them to the response. The `provenance` entry of `tests/data/lid_open_flux/coupled_rows.json` gives the code version, the mesh, the settings and how the response is switched off. The test reads the rows of these runs from that file; it does not run PROTEUS. It asserts:

- in the step after the live-lid row of each run with the response, an interior loss inside the band of the atmosphere flux at the 2 ends of the step, widened by $2.4 \times 10^{-4}$ of the start value: 1.99 W m$^{-2}$ in the band from -0.75 to 4.05 W m$^{-2}$ in the first segment, in the step from 9.440 to 9.611 Myr, and 2.54 W m$^{-2}$ in the band from -0.31 to 4.00 W m$^{-2}$ in the second, in the step from 8.056 to 8.184 Myr; the runs with the response off also lie inside their band, with -0.68 W m$^{-2}$ in the band from -0.75 to 7.76 W m$^{-2}$ and -0.27 W m$^{-2}$ in the band from -0.31 to 6.95 W m$^{-2}$, because a step without the response books about the atmosphere flux at its start;
- in that step, a change of the surface temperature of less than 2/3 of the change with the response off, in the first segment (16.0 K against 27.3 K) and in the second (13.9 K against 22.9 K), the same for the magma temperature (16.2 K against 27.5 K) and (13.9 K against 22.9 K), and a lower magma temperature at the end of the step (1550 K against 1561 K) and (1548 K against 1557 K);
- in every run, no clip of $T_\mathrm{magma}$ and a magma temperature below 1600 K;
- in every run, an energy residual of at most $10^{-5}$ of the content, a sanity bound (the largest stored residual is $7.0 \times 10^{-6}$).

**How we know the right answer.** The two runs in each stored pair agree up to the live-lid row. Compare the next surface temperature change in that pair. The two endpoint fluxes bound a step mean only if they describe the same flux as the interior and that flux stays between the endpoints throughout the step. The band is a diagnostic for these runs.

**Why it matters.** The surface temperature sets the outgassing and the next atmosphere step. Swings of the surface and a jump of the magma temperature give wrong outgassing and can stop a run.

![Surface temperature against time in 2 coupled segments, with the response off and with the in-step open part](../../assets/validation/atmos_clim_lid_open_coupled.svg#only-light){ width="80%" }
![Surface temperature against time in 2 coupled segments, with the response off and with the in-step open part](../../assets/validation/atmos_clim_lid_open_coupled_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Both panels show the surface temperature in K against time in Myr, one mark per coupled step, for the run with the response off (dotted) and the run with the response (solid). The dashed vertical line marks the live-lid row. The top panel is the first segment, the bottom panel the second. In each panel the 2 lines lie on each other up to the dashed line. A pass is a solid line that moves less than the dotted line in the step after the dashed line.

**Known limit.** The test checks stored rows of 2 segments and credits the response with the step after the live-lid row only. The later rows show the paths of the runs, not the response: in the first segment with the response the lid is live again on 1 row (9.747 Myr, $w$ = 0.888), and after that step the surface of every run changes by up to 18.9 and 18.1 K between rows in the first segment and 14.8 and 12.7 K in the second, with and without the response. The bound 2/3 lies above the 2 stored ratios, 0.59 and 0.61. In both segments the lid is live on single rows inside a row-to-row swing that the runs without the response show too; in separate runs with the surface temperature held during the interior step, `F_int` lies below the band by 4 to 14 % in the 7 onset steps (4 to 11 % without the step that also takes the compression work of a structure update) ([Lid onset within a step](../../Reference/lid_coupling.md#lid-onset-within-a-step)). In the first segment with the response, the atmosphere solve at the end of that step did not converge, and PROTEUS kept the atmosphere levels of the last committed row; the upper end of the `F_atm` band of that step comes from this solve. The surface of that row lies 0.02 K below the magma temperature of the interior step, and the magma temperature separates the 2 runs as the surface does. The test does not run PROTEUS, so a change of the code after the stored runs is not seen here. The stored rows come from runs on 2026-11-23 with Aragog 26.11.23. The 4 runs take no structure solve, so the core temperature table of the structure solve does not change them. Runs of the same segments on an older version of the lid code wrote the same digits for every stored value, and the `provenance` entry names both builds. The values are read with `read_helpfile_table`, which returns each float as written; the default float parser of pandas reads 57 of the 988 values off by at most 1.6e-15 relative. The preceding case checks the response of the shared surface directly.

??? info "Test details"
    - Reference: the band of the atmosphere flux of each step, and the stored runs with the response off on the same code version.
    - Tolerance: the bounds in the list above.
    - Test id: `tests/interior_energetics/test_lid_open_flux_coupled.py::test_the_open_part_carries_the_coupled_runs_through_the_live_lid_step`; the test that ties each number of this case to the stored rows: `tests/interior_energetics/test_lid_open_flux_coupled.py::test_the_page_states_the_numbers_of_the_stored_coupled_rows`
    - Command: `pytest tests/interior_energetics/test_lid_open_flux_coupled.py` (add `--validation-plots` to write the plot pair)
