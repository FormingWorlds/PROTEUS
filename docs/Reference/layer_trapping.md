# Layer trapping details

This page holds the integration, the bookkeeping, the resume path, the output columns and the limits of the layer scheme, `outgas.trap_mode = "layers"`. The physics and the symbols are explained on [Layer drainage node by node](../Explanations/outgas.md#layer-drainage-node-by-node); read that page first.

Symbols used here:

- $\psi$: the pore melt of a node, as a fraction of its volume \[1\];
- $\phi$: the solver's melt volume fraction of the node, its porosity \[1\];
- $V$, $A$: the volume \[m$^3$\] and the upper face area \[m$^2$\] of a node;
- $q$: the melt volume that leaves the top of a node per second \[m$^3$ s$^{-1}$\];
- $D_Z$: the crystal/melt partition coefficient of species $Z$, `outgas.D_const_<Z>` \[1\].

## The porosity bound within a step

`drain_mush_layers` in `outgas/layer_drainage.py` holds the pore melt of every mush node to the solver porosity:

- The bound starts at the porosity of the previous step's melt fraction, taken with this step's phase-boundary densities, and ends at this step's porosity. Between the two it is linear in time.
- Pore melt beyond the bound crystallises at the start of the step, after each sub-step against the bound at its end, and at the end of the step.
- A node that enters the mush from above drains from its entry time, interpolated within the step on its melt fraction (`drain_step` in `outgas/node_entry.py`). Its bound runs linear in time from the transition at its entry to this step's porosity. The step is split at the entry times, and over each piece the mush of earlier steps and the nodes that have entered drain together as contiguous mush layers: open where the node above the layer was liquid at the start of the step, which a node that has not entered yet still is, held where it is solid. A node entering below a mush node of an earlier step drains up through it from its entry time. The volatiles the entering nodes bury are carried as tracers of their own and scaled by the burial cap of the step afterwards, which is exact since drainage is linear in them. A mush node of an earlier step that becomes liquid by the end of the step returns the share of this burial that drained into it with all it holds, as remelting; one that reaches the porosity floor locks the share in its pore melt in its crystal store, as it does its own pore melt.
- The crystals keep $D_Z$ times the concentration of the melt they grow from. Integrated over the change, a pore melt crystallising from $\psi$ to $\psi'$ keeps $(\psi'/\psi)^{D_Z}$ of each species. `drain_record` in `outgas/node_entry.py` moves the rest from the node's pore store to its crystal store, which does not drain.
- Warming and cooling are symmetric about the solver porosity. When the porosity rises, the crystals melt the rise into the pore melt, up to the porosity, and the node records that melt as `psi_remelt`; the pore melt takes $(\psi'/\psi)^{D_Z} - 1$ times its volatiles from the crystal store, what the same crystals took when they grew. When the porosity falls, the remelt crystallises first, and only then does the bound act. A cycle of the melt fraction with no net change therefore leaves the pore melt and both stores as they were, drained or not, and a node that only cools follows $\min(\psi, \phi)$ as before. Drainage takes the remelt with the rest of the pore melt, in proportion.
- Nodes of a sealed or held mush layer do not drain, but follow the porosity at the start and the end of the step.

## Sub-steps

The fluxes are integrated with Heun's second-order Runge-Kutta scheme. The first stage takes the fluxes of the pore melt against the bound at the start of the sub-step, the second those of the trial state, held to the bound at its end, against that bound.

- Each sub-step spans at most a tenth (`SUBSTEP_FRACTION = 0.1`) of the shortest time any node takes to pass on what it holds, $\psi V / q$, with the fluxes of the first stage. This keeps the first stage positive.
- Melt that the first stage moves into a nearly empty node raises its permeability; at low pore melt the percolation speed grows about as the square of it. The second stage can then ask more of that node than the first, most of all in a thin node at the top of a layer. Let $s$ be the largest share $q\,\Delta t / (\psi V)$ that the second stage takes from the trial stock of a node. A sub-step with $s$ above twice `SUBSTEP_FRACTION`, 0.2, is repeated with the length $\Delta t \cdot$ `SUBSTEP_FRACTION` $/ s$, and after a repeat each sub-step is at most twice the one before. With neither stage taking more than the stock of a node, the pore melt and the volatiles of every node stay non-negative, and what leaves the nodes is what the layer tops pass on. `Drainage.repeated` counts the repeats; a negative stock beyond rounding stops the run with an error.
- The limit keeps the error of a sub-step small, not zero. In a 150 m surface cell that a deeper cell refills, a step of 500 yr drains 11 % more water than a sub-step fraction 1000 times smaller, 5.7e-4 of the water trapped in the cell. A nearly empty node that fills in one sub-step can be in error with no share above the limit, because the sub-step follows how fast each node empties, not how fast an empty node fills: a 100 m cell drains 44 % too much water in a step of 300 yr, 1.3e-3 of the water trapped.
- While the porosity of a draining node changes within the step, a sub-step also spans at most a tenth of the step, so the bound is followed in ten pieces or more.
- What a node receives is capped in each stage at what it passes on plus its free pore space, taken from the top of the layer down (`_limit_inflow`). The cap needs no sub-step limit of its own, so a nearly closed node holds the melt below it without shortening the sub-steps.
- After `MAX_SUBSTEPS = 20000` sub-steps of one drainage call, repeats included, the rest of that call is left undrained (a coupled step drains in one call per interval between the times nodes enter the mush), with a warning: an upper bound on what the mush keeps. A draining column slows as it drains, so this is a safety net.

## Sealed layers and dense melt

Melt that leaves the top of a mush layer rejoins the magma ocean, or leaves through the surface when the layer reaches the top of the mesh. A mush layer with a solid node above it is sealed and keeps its melt. At equal melt and solid densities there is no buoyant separation. Denser melt would sink. In both cases the scheme holds the pore melt in that node and in the mush nodes below it in the same layer (`split_at_dense`). These nodes follow the no-drainage bound of the front scheme. The time a node spends held, `t_held`, counts towards the no-drainage branch of its exit.

## Percolation and compaction

Miyazaki & Korenaga (2019b)[^cite-miyazaki2019b] divide the mantle into 200 grid cells. In Section 2.4 they move melt from cell to cell at the percolation velocity $v_\mathrm{perc}$ (Eq. 7). The product $\phi v_\mathrm{perc} \Delta t$ is the equivalent thickness of melt transported in one step, in metres. Its sign gives the direction of transport. Buoyant melt rises and dense melt sinks.

For a rigid layer of thickness $L$, they estimate the compaction time as $\eta_s / ((\rho_s - \rho_l) g L)$, where $\eta_s$ is the solid matrix viscosity. This estimate is separate from the transport step. PROTEUS uses the [depth of each node centre below the top of its mush layer](../Explanations/outgas.md#drainage) to calculate the matrix time.

## Node masses

The node masses are Aragog's cell masses, rescaled so that they sum to $M_\mathrm{mantle}$, the mass the melt concentrations of the chemistry refer to. Aragog writes each cell mass as its current density times a fixed volume, and that sum grows past the mantle mass as the mantle cools.

## Returns, escape and desiccation

Every mass the record returns to the melt, by a remelting node or by pore melt that drains back to the ocean, is written to `trap_kg_returned`, also on a step that buries more than it returns. The drainage return is the flux of each species out of the tops of the open mush layers, summed over the sub-steps (`Drainage.left`), not the difference of the stores before and after, so a sealed or held mush returns exactly 0 kg. On a step with a return, the escape floor is off and a desiccated planet is checked again. The floor empties an element whose reachable mass falls below `outgas.mass_thresh`; on a step that resupplies the melt it would delete the return whenever the return is small, so the result would depend on how many steps the return takes. A remelt and a drainage return resupply the melt alike, so the floor is off for both. `trap_branch = 7` marks a net return by remelting nodes, as a diagnostic only.

## Remelting node by node

A node that becomes liquid again returns everything trapped at it to the melt, also what nodes entering the mush below it drained into it within the step. A liquid node whose melt fraction rises from $x_0$ to $x$ melts the share $(x - x_0)/(1 - x_0)$ of its crystals, and returns that share of its crystal store to the ocean, so a liquid node at $x = 1$ holds nothing. A mush node gains the porosity its melting adds, $\phi(x) - \phi(x_0)$, up to the solver porosity, as remelt within the drainage, and its crystals give that melt the volatiles their growth took ([The porosity bound within a step](#the-porosity-bound-within-a-step)); it drains with the rest of the pore melt, and cooling crystallises it back first. Crystals of a mush node richer than the pore melt they last grew from, as mass assigned on a resume, give their excess back only when the node turns liquid. Nodes that stay solid keep theirs, even when the global melt fraction rises. A solid node that re-enters the mush from below makes its new pore melt from its own locked material, the share $(x - x_0)/(1 - x_0)$ of its crystal store, and buries nothing new from the ocean. The burial ledger of the front scheme is not used in this mode.

## The ocean melt the chemistry sees

A layer step writes `trap_Phi_ocean` together with its count of mush nodes, `trap_n_mush`. Each iteration of the layer scheme sets both to 0 before it steps, so an iteration that takes no layer step, as in the initialisation stage, leaves 0 in both. A row with 0 in both leaves `Phi_global` to the solve, as on a fresh row. A value of 0 with mush nodes means that all the melt is in the mush, and the solve then dissolves nothing.

## Resume, mesh changes and missing profiles

The per-node record lives on the interior object between steps. It is saved in each interior snapshot as `trap_*_s` variables, and a resumed run reads it back. A snapshot written before `trap_psi_carried_s` existed reads that field as the pore melt, and one written before `trap_psi_remelt_s` existed reads no remelt.

Without a saved record, or with one sized for another mesh, the record restarts on the melt fraction of the snapshot the run resumes from, taken onto the current mesh by radius. The mush it finds there dates from the snapshot's time. The trapped mass on the helpfile is assigned to the nodes that were not liquid there, in proportion to their mass, so those nodes bury nothing new. A node that leaves the ocean in the first step buries its pore melt, as in a run that kept its record. Without that snapshot, the new record starts on the current profiles, and the mush it finds buries nothing new.

A step without the interior profiles traps at $D_Z\,C_Z\,\Delta M$ alone when the mantle freezes. When it remelts, the step returns the remelted share of the solid and takes the same share out of the record. It does not use the burial ledger, so nothing is returned twice.

## Output columns

The trapping columns have one meaning in both modes. For `"layers"` they read as follows:

- `trap_F_tl` \[1\]: the mass-weighted trapped melt fraction of the nodes that froze in the step, 0 when none did. For each node it is its entry melt fraction times the share of its entry volatiles it locked, for a species the crystals do not take, so it compares with the front scheme's trapped melt fraction. The record carries that share as `psi_carried`, the pore melt at the entry concentration that the node's volatiles amount to: drainage lowers it, crystallisation does not.
- `trap_n_front`, `trap_L_front` \[m\], `trap_tau_D` and `trap_tau_s` \[yr\]: the node count, thickness, percolation time and matrix time of the thickest mush layer, which stands for the front. The matrix time takes the harmonic mean of the layer's blended viscosity weighted by node thickness, as the front scheme does over its front.
- `trap_v_front` \[m s$^{-1}$\] and `trap_front_courant` \[1\]: the front speed from the mass that froze, at the base of the thickest mush layer, and its advance in that layer's thicknesses. `trap_w_matrix_over_vf` is not computed, since no single front top exists, and the helpfile stores it as 0.
- `trap_t_res` \[yr\]: the mass-weighted time the nodes that froze spent in the mush.
- `trap_n_mush`: the mush nodes of the whole mesh; 0 with `"front"`. `trap_n_exited`: the nodes that froze in the step.
- `trap_frac_bound` \[1\]: the mass share of the nodes that froze on the no-drainage bound; 0 when none froze. It includes nodes that drained before their mush layer was sealed, so it is not the share that kept their entry pore melt.
- `trap_kg_returned` \[kg\]: the mass returned to the melt this step. `trap_Phi_ocean` \[1\]: the ocean melt the chemistry dissolves into; 0 with `"front"`. `trap_n_substeps`: the drainage sub-steps of the step.

## Limits

- The pore melt of a cooling node is held at $\min(\psi, \phi)$, less any remelt it gained: melt that drained below the solver porosity does not crystallise until the porosity falls to it. This is the most drainage the porosity allows, so the trapped share is a lower bound in this respect.
- The bound is linear in time between the step ends; the solver's own path within the step is not known.
- The crystals of a mush node exchange volatiles with its pore melt at $D_Z$ times the pore melt's concentration, as fractional crystallisation run forwards or backwards; they are not re-equilibrated with the pore melt as a whole.
- With `params.dt.mushy_maximum` set, the interior time step is capped while `params.stop.solid.phi_crit` < `Phi_global` < `params.dt.mushy_upper`, and not below that band. Many nodes can then cross the floor in one step, which the record follows only at that step's resolution.
- Before the record starts, the code knows no earlier melt fraction per node. The crystals grown in the step before it are not counted.

[^cite-miyazaki2019b]: Y. Miyazaki, J. Korenaga, *[On the Timescale of Magma Ocean Solidification and Its Chemical Consequences: 2. Compositional Differentiation Under Crystal Accumulation and Matrix Compaction](https://doi.org/10.1029/2018jb016928)*, Journal of Geophysical Research: Solid Earth, 124, 3399-3419, 2019. [SciX](https://scixplorer.org/abs/2019JGRB..124.3399M/abstract).
