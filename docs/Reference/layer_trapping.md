# Layer trapping details

This page holds the integration, the bookkeeping, the resume path, the output columns and the limits of the layer scheme, `outgas.trap_mode = "layers"`. The physics and the symbols are explained on [Layer drainage node by node](../Explanations/outgas.md#layer-drainage-node-by-node); read that page first.

Symbols used here:

- $\psi$: the pore melt of a node, as a fraction of its volume \[1\];
- $\phi$: the solver's melt volume fraction of the node, its porosity \[1\];
- $V$, $A$: the volume \[m$^3$\] and the upper face area \[m$^2$\] of a node;
- $\Delta t$: the duration of a drainage sub-step \[s\].
- $q$: the melt volume that leaves the top of a node per second \[m$^3$ s$^{-1}$\];
- $D_Z$: the crystal/melt partition coefficient of species $Z$, `outgas.D_const_<Z>` \[1\].

## The porosity bound within a step

`drain_mush_layers` in `outgas/layer_drainage.py` holds the pore melt of every mush node to the solver porosity:

- The bound starts at the porosity of the previous step's melt fraction, taken with this step's phase-boundary densities, and ends at this step's porosity. Between the two it is linear in time.
- Pore melt beyond the bound crystallises at the start of the step, after each sub-step against the bound at its end, and at the end of the step.

### Nodes that enter the mush within a step

A node that enters the mush from above drains from its entry time, interpolated within the step on its melt fraction (`drain_step` in `outgas/node_entry.py`). Its bound runs linear in time from the transition at its entry to this step's porosity.

Each entry time splits the step. In each interval, the new and existing mush nodes drain together in contiguous layers. The top of a layer is open at the surface or if the node above it was liquid at the start of the step. Otherwise the layer is sealed. A node with dense melt blocks drainage at that node and at the nodes below it in the same mush layer. A node entering below a mush node of an earlier step drains up through it from its entry time.

The volatiles the entering nodes bury are carried as tracers of their own and scaled by the burial cap of the step afterwards, which is exact since drainage is linear in them. A mush node of an earlier step that becomes liquid by the end of the step returns the share of this burial that drained into it with all it holds, as remelting; one that reaches the porosity floor locks the share in its pore melt in its crystal store, as it does its own pore melt.

### Crystallisation and remelting

- The crystals keep $D_Z$ times the concentration of the melt they grow from. Integrated over the change, a pore melt crystallising from $\psi$ to $\psi'$ keeps $(\psi'/\psi)^{D_Z}$ of each species. `drain_record` in `outgas/node_entry.py` moves the rest from the node's pore store to its crystal store, which does not drain.
- Pore melt follows changes in porosity. When the porosity rises, the crystals melt the rise into the pore melt, up to the porosity, and the node records that melt as `psi_remelt`. The pore melt then takes back $(\psi'/\psi)^{D_Z} - 1$ times the volatiles it holds from the crystal store. It never takes more than the store holds. A pore that was closed ($\psi = 0$) takes the share $\psi'$ of the store. When the porosity falls, the remelt crystallises first, and only then does the bound act. A fall in porosity can leave a partly drained pore unchanged if it holds no remelt and the remaining melt fits the smaller pore. A subsequent rise can then refill part of the pore, even if the porosity returns to its initial value. Drainage takes the remelt with the rest of the pore melt, in proportion.
- Nodes of a sealed or held mush layer do not drain, but follow the porosity at the start and the end of the step.

## Sub-steps

The fluxes are integrated with Heun's second-order Runge-Kutta scheme. The first stage takes the fluxes of the pore melt against the bound at the start of the sub-step, the second those of the trial state, held to the bound at its end, against that bound.

- Let $f$ be the sub-step fraction, with $0 < f \leq 1$. Values outside this interval raise `ValueError`. The default is `SUBSTEP_FRACTION = 0.1`. Each sub-step spans at most $f$ times the shortest turnover time $\psi V/q$ in the first stage.
- Inflow can raise the permeability of a nearly empty node. Let $s$ be the largest share $q\,\Delta t/(\psi V)$ of any node's trial pore-melt volume $\psi V$ that the second stage would pass on. Here $q$ is the flux after the inflow limit. If $s > \min(1,2f)$, the solver discards the trial and retries with duration $\Delta t\,\min(f,0.5)/s$. Each retry thus takes less than half the rejected interval. At the default fraction, the limit is 0.2.
- After a retry, each sub-step can at most double the preceding duration. `Drainage.repeated` counts rejected attempts. For pore-melt fraction and each amount carried per unit volume, the scale is the largest absolute initial value across the open layers of the sub-step, with a minimum of 1e-300. For a tracer, each node uses the larger of that scale and its own trial density. A value below -1e-12 times its scale raises `RuntimeError`.
- The limit controls outflow. A nearly empty node can still fill too fast for the chosen duration. The [thin-cell comparison](../Validation/outgas/layer_drainage.md#a-thin-surface-cell-converges-with-the-sub-step) shows how this affects the volume drained in one step, even in cells several kilometres thick.
- While the porosity of a draining node changes within the step, a sub-step also spans at most $f$ times the step.
- What a node receives is capped in each stage at what it passes on plus its free pore space, taken from the top of the layer down (`_limit_inflow`). The cap needs no sub-step limit of its own, so a nearly closed node holds the melt below it without shortening the sub-steps.
- Each interval between the times when nodes enter the mush has its own drainage call. If the call reaches `MAX_SUBSTEPS = 20000` attempts before it finishes, the scheme logs a warning and leaves the rest of that interval undrained.

## Sealed layers and dense melt

Melt that leaves the top of a mush layer rejoins the magma ocean, or leaves through the surface when the layer reaches the top of the mesh. A mush layer with a solid node above it is sealed and keeps its melt. At equal melt and solid densities there is no buoyant separation. Denser melt would sink. In both cases the scheme holds the pore melt in that node and in the mush nodes below it in the same layer (`split_at_dense`). These nodes follow the no-drainage bound of the front scheme. The time a node spends held, `t_held`, counts towards the no-drainage branch of its exit.

## Percolation and compaction

Miyazaki & Korenaga (2019b)[^cite-miyazaki2019b] divide the mantle into 200 grid cells. In Section 2.4 they move melt from cell to cell at the percolation velocity $v_\mathrm{perc}$ (Eq. 7). The product $\phi v_\mathrm{perc} \Delta t$ is the equivalent thickness of melt transported in one step, in metres. Its sign gives the direction of transport. Buoyant melt rises and dense melt sinks.

For a rigid layer of thickness $L$, they estimate the compaction time as $\eta_s / ((\rho_s - \rho_l) g L)$, where $\eta_s$ is the solid matrix viscosity. This estimate is separate from the transport step. PROTEUS uses the [depth of each node centre below the top of its mush layer](../Explanations/outgas.md#drainage) to calculate the matrix time.

## Node masses

The standard Aragog solver writes the mass of each cell as the density of the structure times the cell volume. PROTEUS rescales these masses so that they sum to $M_\mathrm{mantle}$, the mass the melt concentrations of the chemistry refer to. Before this, the sum of the cell masses can differ from $M_\mathrm{mantle}$, when a structure update follows the interior step.

## Trapped mass check

The code checks each `_kg_trapped` mass before and after the layer step against the available node record, with at most one warning per species per step. If the mantle froze without profiles, the code checks for a shortfall after the crystals take up the missing mass. It warns if either mass is negative or non-finite. It also warns if the absolute difference exceeds 1e-9 times the largest of the two masses and the species inventory in kg. Only a finite, non-negative `_kg_total` contributes to this scale.

## Returns, escape and desiccation

Every mass the record returns to the melt, by a remelting node, by pore melt that drains back to the ocean or by mixing of the mush with the ocean ([Mixing of the mush with the ocean](../Explanations/outgas.md#mixing-of-the-mush-with-the-ocean)), is written to `trap_kg_returned`, also on a step that buries more than it returns. Mixing counts per mush layer, so a layer that gives volatiles off adds to it while another takes up more, and a layer with no liquid neighbour adds exactly 0 kg. The drainage return is the flux of each species out of the tops of the open mush layers, summed over the sub-steps (`Drainage.left`), not the difference of the stores before and after, so a sealed or held mush returns exactly 0 kg. On a step with a return, the escape floor is off and a desiccated planet is checked again. The floor empties an element whose reachable mass falls below the [mass threshold](../Explanations/outgas.md#terms-used-on-this-page); on a step that resupplies the melt it would delete the return whenever the return is small, so the result would depend on how many steps the return takes. A remelt and a drainage return resupply the melt alike, so the floor is off for both. `trap_branch = 7` marks a net return by remelting nodes, as a diagnostic only.

## Remelting node by node

A node that becomes liquid again returns everything trapped at it to the melt, also what nodes entering the mush below it drained into it within the step. A liquid node whose melt fraction rises from $x_0$ to $x$ melts the share $(x - x_0)/(1 - x_0)$ of its crystals, and returns that share of its crystal store to the ocean, so a liquid node at $x = 1$ holds nothing. A mush node gains the porosity its melting adds, $\phi(x) - \phi(x_0)$, up to the solver porosity, as remelt within the drainage, and its crystals give that melt the volatiles their growth took ([The porosity bound within a step](#the-porosity-bound-within-a-step)); it drains with the rest of the pore melt, and cooling crystallises it back first. Crystals of a mush node richer than the pore melt they last grew from, as mass assigned on a resume, give their excess back only when the node turns liquid. Nodes that stay solid keep theirs, even when the global melt fraction rises. A solid node that re-enters the mush from below makes its new pore melt from its own locked material, the share $(x - x_0)/(1 - x_0)$ of its crystal store, and buries nothing new from the ocean. The burial ledger of the front scheme is not used in this mode.

## The ocean melt the chemistry sees

A layer step writes `trap_Phi_ocean` together with its count of mush nodes, `trap_n_mush`. Each iteration of the layer scheme sets both to 0 before it steps, so an iteration that takes no layer step, as in the initialisation stage, leaves 0 in both. A row with 0 in both leaves `Phi_global` to the solve, as on a fresh row. A value of 0 with mush nodes means that all the melt is in the mush, and the solve then dissolves nothing. If no gas holds the oxygen budget of such a row, the exchange ends and `gas_melt_exchange_ended` is 1 ([When the last melt is gone](../Explanations/melt_oxygen.md#last-melt)).

## The end of the exchange

Escape runs before the chemistry, so on the step that ends the exchange it has already taken gas from the melt too. PROTEUS repeats the escape of this step on the atmosphere alone. The dissolved mass of the last ocean stays in the columns of the melt (`H2O_kg_liquid` and so on).

This mass is the part of the last ocean that the step does not bury in the mush, so it depends on the mesh and on the step. In 4 test planets with 40 mantle nodes it was at most 1.1 % of any of H, C, N and S. With 20 nodes and a step that froze an ocean of 2.8 % of the mantle at once, it was up to 7 % of the nitrogen and sulfur.

A giant impact that leaves the mantle solid can strip gas from such a planet. It lowers the element masses of the gas (`H_kg_atm` and so on). The pressures and the masses of the species keep their values until the next chemistry solve.

## Resume, mesh changes and missing profiles

The per-node record lives on the interior object between steps. It is saved in each interior snapshot as `trap_*_s` variables, and a resumed run reads it back. A snapshot written before `trap_psi_carried_s` existed reads that field as the pore melt, and one written before `trap_psi_remelt_s` existed reads no remelt.

Without a saved record, or with one sized for another mesh, the record restarts on the melt fraction of the snapshot the run resumes from, taken onto the current mesh by radius. The mush it finds there dates from the snapshot's time. The trapped mass on the helpfile is assigned to the nodes that were not liquid there, in proportion to their mass, so those nodes bury nothing new. A node that leaves the ocean in the first step buries its pore melt, as in a run that kept its record. Without that snapshot, the new record starts on the current profiles, and the mush it finds buries nothing new.

A step without the interior profiles traps at $D_Z\,C_Z\,\Delta M$ alone when the mantle freezes. When it remelts, the step returns the remelted share of the solid and takes the same share out of the record. It does not use the burial ledger, so nothing is returned twice.

## Output columns

The trapping columns have one meaning in both modes. For `"layers"` they read as follows:

- `trap_F_tl` \[1\]: the mass-weighted trapped melt fraction of the nodes that froze in the step, 0 when none did. For each node it is its entry melt fraction times the share of its entry volatiles it locked, for a species the crystals do not take, so it compares with the front scheme's trapped melt fraction. The record carries that share as `psi_carried`, the pore melt at the entry concentration that the node's volatiles amount to: drainage lowers it, crystallisation and mixing do not, so with `outgas.trap_mixing` it is the share that drainage alone leaves.
- `trap_n_front`, `trap_L_front` \[m\], `trap_tau_D` and `trap_tau_s` \[yr\]: the node count, thickness, percolation time and matrix time of the thickest mush layer, which stands for the front. The matrix time takes the harmonic mean of the layer's blended viscosity weighted by node thickness, as the front scheme does over its front.
- `trap_v_front` \[m s$^{-1}$\] and `trap_front_courant` \[1\]: the front speed from the mass that froze, at the base of the thickest mush layer, and its advance in that layer's thicknesses. `trap_w_matrix_over_vf` is not computed, since no single front top exists, and the helpfile stores it as 0.
- `trap_t_res` \[yr\]: the mass-weighted time the nodes that froze spent in the mush. Nodes that went from liquid to solid within the step do not count.
- `trap_n_mush`: the mush nodes of the whole mesh; 0 with `"front"`. `trap_n_exited`: the nodes that froze in the step.
- `trap_frac_bound` \[1\]: the mass share of the nodes that froze on the no-drainage bound; 0 when none froze. It includes nodes that drained before their mush layer was sealed, so it is not the share that kept their entry pore melt.
- `trap_kg_returned` \[kg\]: the mass returned to the melt this step. `trap_Phi_ocean` \[1\]: the ocean melt the chemistry dissolves into; 0 with `"front"`.
- `trap_n_substeps` \[1\] counts all drainage attempts in the coupling step, including rejected attempts.

## Limits

- At a mobility ratio of $10^{12}$ and $f = 1$, a two-node column can exhaust its attempts before the step ends. The warning gives the undrained time in seconds.
- The pore melt of a cooling node is held at $\min(\psi, \phi)$, less any remelt it gained: melt that drained below the solver porosity does not crystallise until the porosity falls to it. This is the most drainage the porosity allows, so the trapped share is a lower bound in this respect.
- The bound is linear in time between the step ends; the solver's own path within the step is not known.
- The crystals of a mush node exchange volatiles with its pore melt at $D_Z$ times the pore melt's concentration, as fractional crystallisation run forwards or backwards; they are not re-equilibrated with the pore melt as a whole.
- With `params.dt.mushy_maximum` set, the interior time step is capped while `params.stop.solid.phi_crit` < `Phi_global` < `params.dt.mushy_upper`, and not below that band. Many nodes can then cross the floor in one step, which the record follows only at that step's resolution.
- Before the record starts, the code knows no earlier melt fraction per node. The crystals grown in the step before it are not counted.
- Mixing follows the drainage within each step, not alongside it. The ocean exchanges with the mush as one well-mixed melt reservoir, the melt of the liquid nodes at the current step; the atmosphere follows only at the next chemistry solve. The first step of a new record does not mix. The pore melt has no solubility limit, and the eddy diffusivity does not include the damping of convection by sinking crystals ([Mixing of the mush with the ocean](../Explanations/outgas.md#mixing-of-the-mush-with-the-ocean)).

[^cite-miyazaki2019b]: Y. Miyazaki, J. Korenaga, *[On the Timescale of Magma Ocean Solidification and Its Chemical Consequences: 2. Compositional Differentiation Under Crystal Accumulation and Matrix Compaction](https://doi.org/10.1029/2018jb016928)*, Journal of Geophysical Research: Solid Earth, 124, 3399-3419, 2019. [SciX](https://scixplorer.org/abs/2019JGRB..124.3399M/abstract).
