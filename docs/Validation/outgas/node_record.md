# Validation: `src/proteus/outgas/node_record.py`

## What this page checks

This page checks the per-node record of the layer trapping scheme (`proteus.outgas.node_record`), and the drainage of the nodes that enter the mush within a step (`proteus.outgas.node_entry`). For every node of the Aragog mesh, the record keeps the melt still held between its crystals, the pore melt, and the volatiles stored at the node. It moves each node between the liquid, mush and solid states from one step to the next. A node in the mush buries the volatiles of its pore melt, and a node that freezes locks what it still holds.

Validation here means that a test runs the code on a case with a known right answer and checks the result within a stated tolerance. If this part of the code were wrong, a run would keep the wrong share of its water in the mantle, and the atmosphere would get the rest. The cases below run the record over many coupling steps, as a PROTEUS run does.

Each case has the layout of every Validation page: why the check exists, what it tests, how we know the right answer, why it matters, a plot, and a box "Test details". Symbols used on this page:

- $\Phi_c$: the melt fraction at which a node enters the mush from the magma ocean, `interior_energetics.rfront_loc` \[1\];
- $\tau_s$: the time the crystal framework takes to compact and push out its melt, the matrix time \[s\];
- $C$: the mass fraction of water in the melt \[1\];
- $m$: the mass of the node \[kg\];
- $h$: the sub-step of the drainage, in units of $\tau_s$ \[1\];
- $\phi$: the solver's melt volume fraction of a node, its porosity \[1\];
- $D$: the crystal/melt partition coefficient of water, the ratio of its mass fraction in the crystals to that in the melt \[1\].

| Test id | Reference | Scope | Last compared |
|---|---|---|---|
| `tests/outgas/test_node_record.py::test_a_matrix_limited_node_traps_the_closed_form_share_of_its_melt` | Analytical limit of the matrix branch, $\Phi_c e^{-t/\tau_s}$ | One node held in the mush for 3 matrix times over 52 coupling steps, then frozen. | 2026-12-02 |
| `tests/outgas/test_node_record.py::test_a_node_freezing_within_a_step_keeps_what_the_continuous_drainage_keeps` | Second code: the continuous drainage of one node, integrated by SciPy's LSODA without coupling steps | One node whose porosity falls to zero over 1000 yr, in 1 to 64 coupling steps. | 2026-12-02 |
| `tests/outgas/test_node_entry.py::test_a_node_entering_within_a_step_keeps_what_the_continuous_drainage_keeps` | Second code: the same continuous drainage, along the porosity of a falling melt fraction | One node whose melt fraction falls from 1 to 0.3 over 1000 yr, in 1 to 32 coupling steps, and that then freezes. | 2026-12-02 |

## A node limited by its crystal framework keeps the exponential share of its melt

**Why this check exists.** The record carries a node's pore melt from step to step and locks what is left when the node freezes. An error in how the record hands the pore melt from one step to the next, or in the depth that sets the matrix time, would change what the node locks. Using the depth of the node's base in place of its centre halves $\tau_s$ and locks $\Phi_c e^{-6}$, and the test fails. A forward-Euler step at the same sub-steps ends 8 % low, and the test requires more than 5 %.

**What it tests.** The top node of a mantle of 6 nodes enters the mush at $\Phi_c = 0.5$. Its melt fraction is then held just below $\Phi_c$, so it stays in the mush, and the crystal framework alone drains it, with a 1 cm grain, a melt of 0.1 Pa s and a mush of $10^{22}$ Pa s. After 3 matrix times, over 52 coupling steps, the node freezes. The test checks the trapped fraction that the code records at freezing, $\Phi_c e^{-3}$.
It checks the water from the pores separately. Of the initial pore water $C\,\Phi_c\,m$, a fraction $e^{-3}$ remains.
The crystals already held $D C (1-\Phi_c)m$ of water on entry. The test subtracts that mass before it compares the result with the drainage law.

**How we know the right answer.** With a constant matrix time the pore melt follows $d\psi/dt = -\psi/\tau_s$, where $\psi$ is the pore melt volume fraction.
The record multiplies the melt mass fraction at entry, $\Phi_c$, by the volume ratio $\psi/\psi_\mathrm{entry}=e^{-t/\tau_s}$.
This quantity differs from the mass fraction obtained by converting the final pore volume with the two densities. The front scheme pins the same branch on [Melt drainage across the freezing front](compaction.md#analytic-limit-checked-alongside).

**Why it matters.** A real node spends many coupling steps in the mush. This case shows that the record loses no melt and no water between steps, and that what a node locks follows from the drainage law.

![Pore melt of a node limited by its crystal framework against the exponential decay, over 52 coupling steps](../../assets/validation/node_record_matrix_limited_node.svg#only-light){ width="95%" }
![Pore melt of a node limited by its crystal framework against the exponential decay, over 52 coupling steps](../../assets/validation/node_record_matrix_limited_node_dark.svg#only-dark){ width="95%" }

**How to read the plot.** The left panel shows the pore melt of the node over its entry pore melt, on a log scale, against time in the mush in units of $\tau_s$, here 346 kyr. The line is $e^{-t/\tau_s}$; the circles are the record at every third coupling step. The right panel shows their relative deviation, with the dashed bias $t h^2/6$ that the second-order sub-steps build up at $h = 0.058$, and the tolerance as a line. A pass means that the circles lie on the line and the deviation stays below the tolerance; it follows the dashed bias, so it is integration error.

??? info "Test details"
    - Reference: the matrix branch of the drainage equation, $\Phi_c e^{-t/\tau_s}$, with $\tau_s = \mu_s/(\Delta\rho\,g\,d)$ at the depth $d$ of the node's centre.
    - Tolerance: relative 5e-3 on the locked melt fraction; the record equals the sum of the steps' moves to relative 1e-10.
    - Test id: `tests/outgas/test_node_record.py::test_a_matrix_limited_node_traps_the_closed_form_share_of_its_melt`
    - Command: `pytest -m reference_pinned tests/outgas/test_node_record.py --validation-plots`

## A node that freezes within a step keeps what the continuous drainage keeps

**Why this check exists.** The coupling step of a run is set by the interior and the atmosphere, not by the trapping, and a node can freeze within one or a few steps. If the record held the porosity at one value over a step, or let melt that crystallised flow again in the next step, what a node locks would depend on how many steps its freezing took. The record did both before: it locked 0.93 of the water of this case in one step and 0.49 in 64.

**What it tests.** The top node of a mantle of 6 nodes falls from a melt fraction of 1 to 0.3 in a step of 1 yr, and enters the mush 5/7 of the way through it. Its porosity $\phi$ then falls linearly in time to 0 over 1000 yr, in 1, 2, 4, 16 or 64 coupling steps, with a 1 mm grain, a melt of 0.1 Pa s, a mush of $10^{19}$ Pa s and $D = 0.0017$. Each run must lock the share of its buried water that the continuous drainage keeps.

**How we know the right answer.** The continuous problem: the pore melt drains at its own rate relative to itself, the lesser of $w_D/L$ and $1/\tau_s$. While the porosity falls faster than the melt drains, the pore melt equals the porosity and the difference crystallises, its crystals keeping $D$ times the concentration; otherwise the melt drains freely below the porosity. The node drains from its entry, so the porosity path starts with the 2/7 yr in which it falls from the transition to that of x = 0.3. SciPy's LSODA integrates the two regimes without coupling steps or sub-steps, with events where they switch (`tests/helpers/_layer_reference.py`). Its integration is checked against 3 closed forms in `tests/helpers/test_layer_reference.py`.

**Why it matters.** A node may spend only a few coupling steps in the mush. This case shows that what it locks depends on its drainage and its freezing, not on the coupling step.

![Water a node freezing within a step locks, against the number of coupling steps, beside the continuous drainage](../../assets/validation/node_record_freezing_within_a_step.svg#only-light){ width="95%" }
![Water a node freezing within a step locks, against the number of coupling steps, beside the continuous drainage](../../assets/validation/node_record_freezing_within_a_step_dark.svg#only-dark){ width="95%" }

**How to read the plot.** The left panel shows the water the node locks over the water it buried, against the number of coupling steps over its freezing. The line is the continuous drainage, 0.482; the dashed line is the same with crystals that keep the concentration of the melt they grow from, 0.684. The right panel shows the relative deviation of the record in units of 1e-3, with the tolerance as a line. A pass means that every circle lies below the tolerance. The deviation falls as the steps shrink, from 2.3e-3 in one step: the sub-steps of one step each span a tenth of the freezing.

??? info "Test details"
    - Reference: the continuous drainage of `tests/helpers/_layer_reference.py`, LSODA at a relative tolerance of 1e-10.
    - Tolerance: relative 5e-3 for every number of steps and 1e-4 at 64 steps; at 64 steps the water the pore crystals keep, the difference between $D = 0.0017$ and $D = 0$, lies within 10 % of the reference's.
    - Test id: `tests/outgas/test_node_record.py::test_a_node_freezing_within_a_step_keeps_what_the_continuous_drainage_keeps`
    - Command: `pytest -m reference_pinned tests/outgas/test_node_record.py --validation-plots`

## A node that enters the mush within a step keeps what the continuous drainage keeps

**Why this check exists.** A node crosses the transition into the mush at a time within a coupling step, which the record interpolates on its melt fraction. If it drained only from the next step, a node that entered early in a long step would keep the melt it should have drained in the rest of that step, and what it locks would follow from the coupling step. The record did that before: a node that fell from a melt fraction of 1 to 0.3 over 1000 yr locked 0.48 of its water when its fall took 1 or 2 steps and 0.28 when it took 32.

**What it tests.** The top node of a mantle of 6 nodes falls from a melt fraction of 1 to 0.3 linearly in time over 1000 yr, in 1, 2, 4 or 32 coupling steps, and crosses the transition at 0.5 after 714 yr. Its porosity then falls linearly to 0 over 1000 yr in 64 steps. With the grain, the melt, the mush and $D$ of the case above, each run must lock the share of its buried water that the continuous drainage keeps.

**How we know the right answer.** The continuous drainage of `tests/helpers/_layer_reference.py`, as in the case above, along the solver porosity of a melt fraction that falls linearly in time: from the transition at 714 yr to that of 0.3 at 1000 yr, in 400 linear pieces, and then linearly to 0.

**Why it matters.** The interior sets the coupling step, so a node may cross the transition anywhere within a long step. This case shows that what it locks follows from when it crosses, not from where the steps fall.

![Water a node entering within a step locks, against the number of coupling steps over its fall, beside the continuous drainage](../../assets/validation/node_entry_within_a_step.svg#only-light){ width="95%" }
![Water a node entering within a step locks, against the number of coupling steps over its fall, beside the continuous drainage](../../assets/validation/node_entry_within_a_step_dark.svg#only-dark){ width="95%" }

**How to read the plot.** The left panel shows the water the node locks over the water it buried, against the number of coupling steps over its fall. The line is the continuous drainage, 0.281; the dashed line is a node that drains only from the end of the step it enters in, 0.482 in one step. The right panel shows the relative deviation of the record in units of 1e-3, with the tolerance as lines. A pass means that every circle lies within the tolerance. One and two steps give the same result, as the crossing falls in the last step in both; the deviation, 4.8e-4 there, comes from the scheme's porosity, linear in time within a step, against the curved porosity of a linear melt fraction.

??? info "Test details"
    - Reference: the continuous drainage of `tests/helpers/_layer_reference.py` (`kept_share_path`), LSODA at a relative tolerance of 1e-10.
    - Tolerance: relative 2e-3 for every number of steps and 1e-4 at 32 steps.
    - Test id: `tests/outgas/test_node_entry.py::test_a_node_entering_within_a_step_keeps_what_the_continuous_drainage_keeps`
    - Command: `pytest -m reference_pinned tests/outgas/test_node_entry.py --validation-plots`

## Rules checked alongside

The node-record tests also check these rules, which have no published reference:

- volatiles are conserved between the melt reservoir, the pore melt and the record over a step;
- a node entering the mush from above buries $C\,\Phi_c\,m$ in its pore melt, and crystals grown in liquid nodes take $D\,C$ of their mass, with $D$ the crystal/melt partition coefficient;
- one common factor scales every new burial when the melt holds too little, and the cap counts the melt reservoir plus what the same step returns to it;
- buried volatiles move with the drained melt; on the pore melt the record carries at the entry concentration a node keeps that concentration, while the pore melt itself is richer where part of it crystallised and passed its water on;
- a node that becomes liquid again returns its pore melt and its crystal store, species by species, noble gases included;
- a mush node that partly remelts gains the porosity its melting adds in its pore melt, up to the solver porosity, and its crystals give that melt the volatiles their growth took, $(\psi'/\psi)^{D}-1$ times its own;
- a mush node drained below its porosity that cycles its melt fraction 20 times between 0.21 and 0.2 under a solid node ends with its pore melt and both stores as they began, to 1e-12, and returns 0 kg; under an open column it returns the same whatever its crystal store holds, within 1.5 times a node held at 0.2;
- a node entering the mush directly below, or directly above, a mush node of an earlier step keeps within 0.5 % of the same water at 1, 2, 4 and 64 coupling steps over its fall, as does the record as a whole;
- a mush sealed below a solid node returns exactly nothing, at any concentration, and an open mush returns what its nodes lost;
- two nodes entering in one step drain into one another only once both have entered;
- a mush node that becomes liquid in the step a node enters below it returns the share of that burial drained into it, 28 % in a 4-node case, to the melt as remelting, and one that reaches the porosity floor locks its share, 0.3 % there, in its crystal store; in 4 random histories of 12 nodes over 60 steps no node outside the mush holds pore-melt volatiles, and a node that turns liquid holds nothing;
- a liquid node returns the share of its crystal store that melts, all of it at a melt fraction of 1, so cycles of cooling and heating do not pump volatiles into the record;
- a solid node that re-enters the mush from below starts with its own pore melt, not the pore melt of the transition, and buries nothing new from the ocean;
- a node that crosses the whole mush within one step, a mush layer under a solid layer, and the nodes at and below a dense-melt node keep their pore melt, the no-drainage bound;
- trapped mass the record does not hold is assigned to the nodes that are not liquid, and a record restarted on the previous step's melt fraction tells the nodes already in the mush from those that leave the ocean.

The round trip of the record through an interior snapshot is tested in `tests/outgas/test_node_record_io.py`.
