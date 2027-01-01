"""Per-node record of the layer scheme, and the volatiles it traps.

:mod:`proteus.outgas.layer_drainage` drains the pore melt of the mush layers
node by node. This module carries what that drainage needs from one coupling
step to the next: the pore melt every node still holds and the volatile mass
trapped at it. It moves every node between the liquid, mush and solid phase
states and keeps the record consistent with them;
:mod:`proteus.outgas.node_record_io` saves it in the interior snapshots so a
resumed run continues it.

Vocabulary
----------
A node is one cell of the 1-D interior mesh. A layer is a contiguous set of
nodes in one phase state: a liquid, mush or solid layer. Volatiles held at a
mush node are buried; volatiles held at a solid node are locked. Trapped is
both together, the mass the ``_kg_trapped`` columns hold.

Volatile budget
---------------
A node's pore melt leaves contact with the magma ocean when its crystal
framework connects: melt drains upward only, so nothing flows back from the
ocean to renew it, and the chemistry solver dissolves volatiles into the ocean
melt alone. The pore melt's volatiles are therefore buried from that moment, at
the concentration the chemistry solver held then, and carried with the melt as
it drains. A node entering the mush from above buries

    R_Z = C_Z F m

of each species, with ``C_Z`` that step's melt concentration, ``m`` the node
mass and ``F`` the melt mass fraction of its pore melt, exactly ``rfront_loc``
on entry from above; it drains from its entry time within the step
(:mod:`proteus.outgas.node_entry`). Drainage removes melt, and the volatiles
in it, in proportion to the pore melt volume. Melt passing from one node into the next
takes its share of the buried mass with it; melt that drains out of the top of
a mush layer rejoins the ocean and its volatiles return to the melt reservoir.
What a node holds when it reaches the porosity floor is locked. Crystals that
grow in a liquid node take ``D_Z C_Z`` of their mass from the ocean; crystals
that grow in the pores of the mush, where the solver's porosity falls below
the pore melt, take ``D_Z`` times the pore melt's concentration and pass the
rest of its volatiles to the melt that still flows. A node that does not drain
keeps both, ``[F + (1 - F) D_Z] C m`` in all, Sim et al. (2024) Eq. 6 applied
to the node's own mass. The noble gases follow the same rules at ``D_Z = 0``.

The record keeps two stores per species: ``pore``, the volatiles dissolved in
the pore melt, which drain with it, and ``crystal``, the volatiles in the
crystals and in pore melt that froze at the floor, which stay at their node.
For the diagnostics it also carries ``psi_carried``, the pore melt at its
entry concentration that a node's buried volatiles amount to: it moves with
the volatiles of a species with ``D_Z = 0``, so the pore melt a node locks at
the floor, over its entry pore melt, is the share of its entry volatiles it
keeps.

The new burials of a step, crystals included, are capped together at what the
melt reservoir holds after this step's returns, so the net mass a step moves
into the solid reservoir can be negative, when returns exceed new burials.

Mixing
------
With an eddy diffusivity from the interior solver, the mush also mixes after the
step's burials (:mod:`proteus.outgas.layer_mixing`, Miyazaki 2026 Eq. 8): the
total mass of a species at each mush node, as a fraction of the node mass, mixes
with its mush neighbours and with the liquid nodes next to the layer. What the
mush takes up from the ocean counts as buried, what it gives off as released, each
mush layer on its own.

Remelting
---------
Remelting is followed node by node. A node that becomes liquid again, from the
mush or from the solid, returns everything trapped at it to the melt
reservoir: its solid has rejoined the magma ocean. A liquid node whose melt
fraction rises from ``x0`` to ``x`` melts ``(x - x0) / (1 - x0)`` of its
crystals and returns that share of its crystal store to the ocean, so a liquid
node that reaches ``x = 1`` holds nothing. A mush node melts the rise of its
solver porosity into its pore melt and records it as ``psi_remelt``; its
crystals give that melt what their growth would take from it, and cooling
crystallises the remelt first (:mod:`~proteus.outgas.layer_drainage`).
A partly drained pore can hold more melt after porosity falls and returns
to its initial value.
A solid node that re-enters the mush from below makes its new pore melt from its
own locked material, the share ``(x - x0) / (1 - x0)`` of its crystal store,
so it buries nothing new from the ocean. The record is kept per species, so a
release returns exactly the species that went in.

Trapped mass that the record does not hold, as after resuming a run whose
snapshot carries no record, is assigned to the nodes that are not liquid in
proportion to their mass (:func:`adopt_unrecorded`), so it remelts with them.
Such a record starts on the melt fraction of the previous step
(:func:`seed_record`): the mush found there holds the assigned mass, and a
node that leaves the ocean in the step buries its pore melt as in a run that
kept its record. A record started on a run that has trapped mass already,
without that profile, buries nothing new at first sight.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from proteus.outgas.compaction import (
    BRANCH_DARCY,
    BRANCH_GUARD,
    BRANCH_MATRIX,
    BRANCH_NONE,
    darcy_velocity,
    harmonic_mean_viscosity,
)
from proteus.outgas.layer_drainage import (
    MAX_SUBSTEPS,
    PHASE_LIQUID,
    PHASE_MUSH,
    PHASE_SOLID,
    SUBSTEP_FRACTION,
    DrainageParams,
    classify_nodes,
    mass_fraction_of_volume,
    melt_volume_fraction,
    node_array,
    node_geometry,
    thickest_mush_layer,
)
from proteus.outgas.layer_mixing import face_conductance, mix_layer_totals, ocean_factor
from proteus.outgas.node_entry import EntryDrainage, drain_record, entry_fractions
from proteus.outgas.trap_bookkeeping import NITRIDE, melt_concentration
from proteus.utils.constants import noble_gases, secs_per_year, vol_list

log = logging.getLogger('fwl.' + __name__)

# Species the per-node record carries: the volatiles and the noble gases.
RECORD_SPECIES = tuple(vol_list) + tuple(noble_gases)
# What each node stores: the species, and the nitride N as a tracer that is a part of N2.
RECORD_TRACERS = (*RECORD_SPECIES, NITRIDE)


@dataclass
class NodeRecord:
    """Per-node trapping record on the staggered nodes of the interior mesh."""

    phase: np.ndarray  # PHASE_* code at the last classification
    psi: np.ndarray  # pore-melt volume fraction [1]; NaN outside the mush
    psi_entry: np.ndarray  # pore-melt volume fraction on entering the mush [1]
    t_entry: np.ndarray  # time the node entered the mush [yr]
    melt_fraction: np.ndarray  # solver melt fraction at the last classification [1]
    t_darcy: np.ndarray  # time spent percolation-limited in this residence [yr]
    t_matrix: np.ndarray  # time spent compaction-limited in this residence [yr]
    t_held: np.ndarray  # time spent unable to drain, sealed [yr]
    psi_carried: np.ndarray  # pore melt at entry concentration its volatiles amount to [1]
    crystal: dict[str, np.ndarray] = field(default_factory=dict)  # per species [kg]
    pore: dict[str, np.ndarray] = field(default_factory=dict)  # in pore melt [kg]
    psi_remelt: np.ndarray | None = None  # of the pore melt, grown from crystals [1]

    def __post_init__(self):
        if self.psi_remelt is None:
            self.psi_remelt = np.zeros(np.size(self.phase))

    @property
    def size(self) -> int:
        """Number of staggered nodes the record covers."""
        return int(self.phase.size)

    def copy(self) -> NodeRecord:
        """Independent copy, so a step never mutates the record it started from."""
        return NodeRecord(
            phase=self.phase.copy(),
            psi=self.psi.copy(),
            psi_entry=self.psi_entry.copy(),
            t_entry=self.t_entry.copy(),
            melt_fraction=self.melt_fraction.copy(),
            t_darcy=self.t_darcy.copy(),
            t_matrix=self.t_matrix.copy(),
            t_held=self.t_held.copy(),
            psi_carried=self.psi_carried.copy(),
            crystal={s: v.copy() for s, v in self.crystal.items()},
            pore={s: v.copy() for s, v in self.pore.items()},
            psi_remelt=self.psi_remelt.copy(),
        )

    def species_profile(self, species: str) -> np.ndarray:
        """Mass of one species trapped at every node, in crystals or pore melt [kg]."""
        zero = np.zeros(self.size)
        return np.asarray(self.crystal.get(species, zero), dtype=float) + np.asarray(
            self.pore.get(species, zero), dtype=float
        )

    def trapped(self, species: str) -> float:
        """Mass of one species trapped in the mesh, summed over nodes [kg]."""
        return float(np.sum(self.species_profile(species)))

    @classmethod
    def initial(
        cls,
        phase: np.ndarray,
        volume_fraction: np.ndarray,
        melt_fraction: np.ndarray,
        time: float,
    ) -> NodeRecord:
        """Record of a mesh first seen at ``time`` [yr], with nothing trapped yet.

        Mush nodes start with their current volume fraction: how much they
        drained before they were first seen is unknown, and this is the most
        they can still hold. The caller buries their volatiles.
        """
        n = int(np.size(phase))
        mush = np.asarray(phase) == PHASE_MUSH
        psi = np.where(mush, volume_fraction, np.nan)
        return cls(
            phase=np.asarray(phase, dtype=int).copy(),
            psi=psi,
            psi_entry=psi.copy(),
            t_entry=np.where(mush, float(time), np.nan),
            melt_fraction=np.asarray(melt_fraction, dtype=float).copy(),
            t_darcy=np.zeros(n),
            t_matrix=np.zeros(n),
            t_held=np.zeros(n),
            psi_carried=psi.copy(),
            crystal={s: np.zeros(n) for s in RECORD_TRACERS},
            pore={s: np.zeros(n) for s in RECORD_TRACERS},
        )


def seed_record(
    melt_fraction_prev: np.ndarray,
    rho_solid: np.ndarray,
    rho_melt: np.ndarray,
    rfront_loc: float,
    phi_min: float,
    time_prev: float,
) -> NodeRecord:
    """A record with nothing trapped on the melt fraction of the previous step.

    For a run that has trapped mass but no record to continue: the nodes are
    classified on ``melt_fraction_prev`` [1] with this step's phase-boundary
    densities [kg m-3], so the step that follows tells the nodes that were
    already in the mush, which hold the trapped mass the caller assigns with
    :func:`adopt_unrecorded`, from those that leave the ocean in it and bury
    their pore melt. ``time_prev`` [yr] is the time of that profile.
    """
    x = np.clip(np.asarray(melt_fraction_prev, dtype=float).ravel(), 0.0, 1.0)
    n = x.size
    phi = melt_volume_fraction(
        x, node_array(rho_solid, n, 'rho_solid'), node_array(rho_melt, n, 'rho_melt')
    )
    phase = classify_nodes(x, phi, rfront_loc, phi_min)
    return NodeRecord.initial(phase, phi, x, time_prev)


@dataclass
class LayerStep:
    """What one coupling step of the layer scheme did."""

    exited: np.ndarray  # nodes that reached the porosity floor this step
    trapped: np.ndarray  # trapped melt fraction, F_entry psi_carried / psi_entry [1]
    branch: np.ndarray  # drainage branch code of each exited node
    residence: np.ndarray  # time each exited node spent in the mush [yr]
    node_branch: np.ndarray  # branch code of every node that drained this step
    n_mush: int = 0
    n_entered: int = 0
    n_remelted: int = 0  # nodes that became liquid again this step
    n_dense: int = 0  # mush nodes whose tables put the melt above the solid density
    n_substeps: int = 0
    held: list[str] = field(default_factory=list)  # why nodes could not drain
    thickness: float = float('nan')  # radial extent of the thickest mush layer [m]
    r_base: float = float('nan')  # base radius of that layer [m]
    rho_solid_base: float = float('nan')  # solid density at that base [kg m-3]
    layer_nodes: int = 0  # nodes of that layer
    tau_d: float = float('nan')  # percolation time of that layer at its top [s]
    tau_s: float = float('nan')  # matrix time of that layer [s]
    matrix_speed: float = float('nan')  # largest melt flux per area [m s-1]
    moved_kg: dict[str, float] = field(default_factory=dict)  # net into the solid [kg]
    buried_kg: dict[str, float] = field(default_factory=dict)  # newly buried [kg]
    released_kg: dict[str, float] = field(default_factory=dict)  # returned to melt [kg]
    remelt_kg: dict[str, float] = field(default_factory=dict)  # of it, by remelting [kg]
    mixed_kg: dict[str, float] = field(default_factory=dict)  # net mixed in from the ocean [kg]
    capped: list[str] = field(default_factory=list)  # species limited by the melt

    def take(self, tracer: str) -> float:
        """Remove a tracer from the species masses and return its net move [kg].

        A tracer is a part of a species, so a sum over the species leaves it out.
        """
        moves = (self.buried_kg, self.released_kg, self.remelt_kg, self.mixed_kg)
        for moved in moves:
            moved.pop(tracer, None)
        self.capped = [name for name in self.capped if name != tracer]
        return self.moved_kg.pop(tracer, 0.0)


@dataclass
class _Mesh:
    """Profiles of one step on the staggered nodes, shared by the stage functions."""

    x: np.ndarray  # solver melt fraction [1]
    phi: np.ndarray  # melt volume fraction it implies [1]
    phase: np.ndarray  # phase state of every node now
    rho_s: np.ndarray  # solid phase-boundary density [kg m-3]
    rho_l: np.ndarray  # melt phase-boundary density [kg m-3]
    gravity: np.ndarray  # [m s-2]
    mass: np.ndarray  # node mass [kg]
    r_basic: np.ndarray  # node boundaries [m]
    volume: np.ndarray  # node volumes [m3]
    area_top: np.ndarray  # upper-face areas [m2]
    centre: np.ndarray  # node centres [m]
    psi_transition: np.ndarray  # volume fraction at the transition [1]
    rfront_loc: float

    @property
    def n(self) -> int:
        """Number of staggered nodes."""
        return int(self.x.size)


def _mesh(melt_fraction, rho_solid, rho_melt, gravity, r_basic, mass, rfront_loc, phi_min):
    """Validated profiles and phase states of one step."""
    if not 0.0 < rfront_loc <= 1.0:
        raise ValueError(f'rfront_loc must lie in (0, 1], got {rfront_loc!r}')
    x = np.clip(np.asarray(melt_fraction, dtype=float).ravel(), 0.0, 1.0)
    n = x.size
    rho_s = node_array(rho_solid, n, 'rho_solid')
    rho_l = node_array(rho_melt, n, 'rho_melt')
    r_b = np.asarray(r_basic, dtype=float).ravel()
    if r_b.size != n + 1:
        raise ValueError(f'r_basic must hold {n + 1} node boundaries, got {r_b.size}')
    volume, area_top, centre = node_geometry(r_b)
    phi = melt_volume_fraction(x, rho_s, rho_l)
    return _Mesh(
        x=x,
        phi=phi,
        phase=classify_nodes(x, phi, rfront_loc, phi_min),
        rho_s=rho_s,
        rho_l=rho_l,
        gravity=node_array(gravity, n, 'gravity'),
        mass=node_array(mass, n, 'mass'),
        r_basic=r_b,
        volume=volume,
        area_top=area_top,
        centre=centre,
        psi_transition=melt_volume_fraction(np.full(n, rfront_loc), rho_s, rho_l),
        rfront_loc=float(rfront_loc),
    )


@dataclass
class _Transitions:
    """Which nodes a step moves between phase states, and the mass they free or bury."""

    burying: np.ndarray  # nodes whose pore melt is buried now [bool]
    bound: np.ndarray  # nodes that crossed the whole mush in the step [bool]
    freeze: dict[str, np.ndarray]  # pore-melt volatiles locked at the floor [kg]
    release: dict[str, float]  # mass returned to the melt reservoir [kg]
    remelt: dict[str, float]  # of it, by nodes becoming liquid [kg]
    x_prev: np.ndarray  # melt fraction at the previous classification [1]
    turned: np.ndarray  # nodes that became liquid this step [bool]
    locked: np.ndarray  # drained nodes that reached the porosity floor this step [bool]
    entry: EntryDrainage | None = None  # the entry-step drainage of the burying nodes


def _exits(record, new, mesh, active, time_now):
    """Nodes that reached the porosity floor, their trapped fraction and branch."""
    floor = mesh.phase == PHASE_SOLID
    # A mush node with no pore melt on record, as a damaged snapshot could
    # leave, has no drainage history either and is bounded like one never seen.
    stray = (record.phase == PHASE_MUSH) & ~np.isfinite(record.psi)
    exit_drained = active & floor
    exit_bound = ((record.phase == PHASE_LIQUID) | stray) & floor
    exited = np.flatnonzero(exit_drained | exit_bound)
    drained_exit = exit_drained[exited]
    # The carried pore melt over the entry pore melt is the share of its entry
    # volatiles a node locks, whatever crystallised in its pores.
    entry = new.psi_entry[exited]
    f_entry = mass_fraction_of_volume(entry, mesh.rho_l[exited], mesh.rho_s[exited])
    scaled = np.divide(
        f_entry * new.psi_carried[exited], entry, out=np.zeros(exited.size), where=entry > 0.0
    )
    trapped = np.where(drained_exit, scaled, mesh.rfront_loc)
    spent = new.t_darcy[exited] + new.t_matrix[exited]
    bounded = ~drained_exit | (new.t_held[exited] > spent)
    branch = np.where(
        bounded,
        BRANCH_GUARD,
        np.where(new.t_darcy[exited] >= new.t_matrix[exited], BRANCH_DARCY, BRANCH_MATRIX),
    )
    residence = np.where(drained_exit, time_now - new.t_entry[exited], np.nan)
    return exited, trapped, branch, residence, exit_drained, exit_bound, stray


def _branches(n, drained):
    """Branch code of every node that drained or was held at the end, and why nodes were held."""
    node_branch = np.full(n, BRANCH_NONE)
    for layer in drained.open_layers:
        node_branch[layer] = np.where(
            drained.t_darcy[layer] >= drained.t_matrix[layer], BRANCH_DARCY, BRANCH_MATRIX
        )
    for layer in (*drained.sealed, *drained.dense):
        node_branch[layer] = BRANCH_GUARD
    reasons = []
    if drained.sealed:
        reasons.append(f'{sum(lay.size for lay in drained.sealed)} sealed below a solid layer')
    if drained.dense:
        reasons.append(f'{sum(lay.size for lay in drained.dense)} at or below dense melt')
    return node_branch, reasons


def _freeze_and_remelt(record, new, mesh, species, exit_drained, release):
    """Lock the pore melt reaching the floor, and free what melting crystals held.

    A node turning liquid returns everything trapped at it. A liquid node
    whose melt fraction rises from ``x0`` to ``x`` melts ``(x - x0) / (1 - x0)``
    of its crystals and returns that share of its crystal store to the ocean;
    a solid node re-entering the mush puts that share into its new pore melt.
    The mush of the record exchanged volatiles with its crystals as its pore
    melt followed the porosity, in
    :func:`~proteus.outgas.node_entry.drain_record`. Returns the frozen
    pore-melt volatiles per node, the mass returned to the ocean per species,
    and which nodes turned liquid.
    """
    remelt = (record.phase != PHASE_LIQUID) & (mesh.phase == PHASE_LIQUID)
    x0 = record.melt_fraction
    drained_mush = (record.phase == PHASE_MUSH) & np.isfinite(record.psi)
    melting = (mesh.x > x0) & ~remelt & (mesh.phase != PHASE_SOLID) & ~drained_mush
    share = np.zeros(mesh.n)
    np.divide(mesh.x - x0, 1.0 - x0, out=share, where=melting & (x0 < 1.0))
    share = np.clip(share, 0.0, 1.0)
    to_ocean = mesh.phase == PHASE_LIQUID
    freeze, remelted = {}, {}
    for sp in species:
        freed = share * new.crystal[sp]
        freeze[sp] = np.where(exit_drained, new.pore[sp], 0.0)
        whole = new.pore[sp][remelt] + new.crystal[sp][remelt]
        remelted[sp] = float(np.sum(whole) + np.sum(freed[to_ocean & ~remelt]))
        release[sp] = release.get(sp, 0.0) + remelted[sp]
        new.pore[sp] = np.where(exit_drained | remelt, 0.0, new.pore[sp])
        new.pore[sp] = new.pore[sp] + np.where(to_ocean, 0.0, freed)
        new.crystal[sp] = np.where(remelt, 0.0, new.crystal[sp] - freed)
    return freeze, remelted, remelt


def _reclassify(record, new, mesh, active, exit_bound, stray, time_prev, time_now):
    """Move every node to its phase state of this step; return the entering nodes."""
    dt_yr = max(time_now - time_prev, 0.0)
    leave = active & (mesh.phase != PHASE_MUSH)
    new.psi[leave] = np.nan
    new.psi_remelt[leave] = 0.0
    new.psi_entry[leave] = np.nan
    new.psi_carried[leave] = np.nan
    new.t_entry[leave] = np.nan
    for arr in (new.t_darcy, new.t_matrix, new.t_held):
        arr[leave | exit_bound] = 0.0

    from_above = (record.phase == PHASE_LIQUID) & (mesh.phase == PHASE_MUSH)
    from_below = ((record.phase == PHASE_SOLID) | stray) & (mesh.phase == PHASE_MUSH)
    entering = from_above | from_below
    new.psi[from_above] = mesh.psi_transition[from_above]
    new.psi[from_below] = mesh.phi[from_below]
    new.psi_entry[entering] = new.psi[entering]
    new.psi_remelt[entering] = 0.0
    new.psi_carried[entering] = new.psi[entering]
    # Crossing time of the transition, interpolated within the step on the melt
    # fraction, so a node's residence is resolved finer than one step.
    frac = entry_fractions(record.melt_fraction, mesh.x, mesh.rfront_loc, from_above)
    crossing = time_prev + frac * dt_yr
    new.t_entry[from_above] = crossing[from_above]
    new.t_entry[from_below] = time_now
    for arr in (new.t_darcy, new.t_matrix, new.t_held):
        arr[entering] = 0.0
    new.phase = mesh.phase.copy()
    new.melt_fraction = mesh.x.copy()
    return from_above, entering


def _evolve(record: NodeRecord, mesh: _Mesh, species, times, params, part, conc):
    """Drain the mush of the step, then move every node to its phase state of this step.

    ``times`` holds the previous and the current model time [yr]. Returns the
    new record, whose carried, frozen and remelted mass is settled but whose
    new burials are not yet applied, the step record, and the transitions.
    """
    time_prev, time_now = times
    new = record.copy()
    for sp in species:
        new.pore.setdefault(sp, np.zeros(mesh.n))
        new.crystal.setdefault(sp, np.zeros(mesh.n))
    dt_yr = max(time_now - time_prev, 0.0)
    active = (record.phase == PHASE_MUSH) & np.isfinite(record.psi)
    from_above = (record.phase == PHASE_LIQUID) & (mesh.phase == PHASE_MUSH)
    start = entry_fractions(record.melt_fraction, mesh.x, mesh.rfront_loc, from_above)
    drained, entry, release = drain_record(
        new, record, mesh, species, dt_yr, params, part, conc, from_above, start
    )
    node_branch, reasons = _branches(mesh.n, drained)

    exited, trapped, branch, residence, exit_drained, exit_bound, stray = _exits(
        record, new, mesh, active, time_now
    )
    if np.any(exit_bound):
        reasons.append(f'{int(exit_bound.sum())} crossed the whole mush within one step')
    freeze, remelted, remelt = _freeze_and_remelt(
        record, new, mesh, species, exit_drained, release
    )
    from_above, entering = _reclassify(
        record, new, mesh, active, exit_bound, stray, time_prev, time_now
    )
    # The entering nodes drained from their entry time within the step.
    new.psi[from_above] = entry.psi[from_above]
    new.psi_remelt[from_above] = entry.psi_remelt[from_above]
    new.psi_carried[from_above] = entry.psi_carried[from_above]
    new.t_darcy[from_above] = entry.t_darcy[from_above]
    new.t_matrix[from_above] = entry.t_matrix[from_above]
    new.t_held[from_above] = entry.t_held[from_above]

    step = LayerStep(
        exited=exited,
        trapped=trapped,
        branch=branch,
        residence=residence,
        node_branch=node_branch,
        n_entered=int(entering.sum()),
        n_remelted=int(remelt.sum()),
        n_substeps=drained.n_substeps,
        held=reasons,
        matrix_speed=drained.matrix_speed,
    )
    moves = _Transitions(
        burying=from_above,
        bound=exit_bound,
        freeze=freeze,
        release=release,
        remelt=remelted,
        x_prev=record.melt_fraction,
        turned=remelt,
        locked=exit_drained,
        entry=entry,
    )
    return new, step, moves


def _settle(new, mesh, moves, step, species, conc, part, liquid) -> None:
    """Bury, lock and cap the volatiles of one step, and write them into the record.

    Entering nodes bury ``C F m`` in their pore melt, all the volatiles that
    melt held when it left the ocean. Nodes that crossed the whole mush lock
    the same for the melt of the transition. Crystals that grew in liquid
    nodes take ``D C`` of their mass from the ocean, ``m (x0 - max(x, F))``
    for a node that cooled from ``x0`` to ``x``; crystals growing in the pores
    of the mush draw on the pore melt, which the record already holds. These
    new burials are scaled together per species so they never exceed what the
    ocean holds after this step's returns. Frozen pore melt was buried already
    and moves to the crystal store unscaled. Of the entering nodes' burial,
    what ends the step at a node that became liquid returns with that node,
    counted as remelting, and what ends it in the pore melt of a node that
    reached the floor is locked in its crystal store. Nitride is a part of the N2, so the
    step buries it with the N2, at its share of all N2 in the ocean after the returns.
    """
    held_melt = mass_fraction_of_volume(np.nan_to_num(new.psi), mesh.rho_l, mesh.rho_s)
    held_melt = held_melt * mesh.mass
    transition_melt = mesh.rfront_loc * mesh.mass
    grown = mesh.mass * np.maximum(
        np.minimum(moves.x_prev, 1.0) - np.maximum(mesh.x, mesh.rfront_loc), 0.0
    )
    if moves.entry is not None:
        # Entering nodes bury the melt of the transition, drained since entry.
        held_melt = np.where(moves.burying, transition_melt, held_melt)

    def pool(sp):
        return max(float(liquid.get(sp, 0.0)), 0.0) + float(moves.release.get(sp, 0.0))

    for sp in species:
        source, share = sp, 1.0
        if sp == NITRIDE:
            source, share = 'N2', pool(NITRIDE) / pool('N2') if pool('N2') > 0.0 else 0.0
        c = share * conc.get(source, 0.0)
        d = part.get(source, 0.0)
        bury = np.where(moves.burying, c * held_melt, 0.0)
        into_crystal = np.where(moves.bound, c * transition_melt, 0.0) + d * c * grown
        release = float(moves.release.get(sp, 0.0))
        wanted = float(np.sum(bury) + np.sum(into_crystal))
        available = share * pool(source)
        scale = 1.0
        if wanted > available:
            scale = available / wanted
            step.capped.append(sp)
        entered, kept, left, back = bury, 0.0, 0.0, 0.0
        if moves.entry is not None:
            # Draining is linear in the burial, so its outcome scales with it.
            # Melt passing up carries it into the mush above the entering nodes too.
            entered, kept = share * moves.entry.pore[source], share * moves.entry.kept[source]
            left = share * moves.entry.left[source]
            # _freeze_and_remelt emptied the nodes that became liquid and froze
            # those at the floor; their share of the burial goes the same way.
            back = float(np.sum((entered + kept)[moves.turned]))
            kept = np.where(moves.turned, 0.0, kept + np.where(moves.locked, entered, 0.0))
            entered = np.where(moves.turned | moves.locked, 0.0, entered)
        new.pore[sp] = new.pore.get(sp, np.zeros(mesh.n)) + scale * entered
        new.crystal[sp] = (
            new.crystal.get(sp, np.zeros(mesh.n))
            + scale * (into_crystal + kept)
            + moves.freeze.get(sp, np.zeros(mesh.n))
        )
        step.buried_kg[sp] = scale * wanted
        step.released_kg[sp] = release + scale * (left + back)
        step.remelt_kg[sp] = float(moves.remelt.get(sp, 0.0)) + scale * back
        step.moved_kg[sp] = scale * wanted - release - scale * (left + back)


def _ocean_start(species, conc, liquid, step, ocean_melt):
    """What the melt holds after the step's other moves, and its concentration.

    The mass left in the melt [kg] and its concentration in ``ocean_melt`` [kg], the
    melt the ocean has now, per species. A species the ocean had none of counts what
    the step returned. With ``ocean_melt`` of ``None`` the concentration is ``conc``,
    scaled by the share the moves leave.
    """
    held = np.array([float(liquid.get(sp, 0.0)) for sp in species])
    moved = np.array([step.moved_kg.get(sp, 0.0) for sp in species])
    left = np.maximum(held - moved, 0.0)
    if ocean_melt is not None:
        return left, melt_concentration(left, np.full(left.size, float(ocean_melt)))
    given = np.array([conc.get(sp, 0.0) for sp in species])
    return left, given * np.divide(left, held, out=np.zeros(left.size), where=held > 0.0)


def _mix(new, mesh, step, species, conc, part, liquid, eddy_diff, dt_s, ocean_melt) -> None:
    """Mix the volatiles of the mush with each other and the ocean over ``dt_s`` [s].

    The split step of :mod:`proteus.outgas.layer_mixing`, after the step's burials.
    The ocean starts from what the melt reservoir still holds after this step's
    moves, dissolved in ``ocean_melt`` [kg], the melt of the liquid nodes now
    (``None`` holds it fixed), so the mush takes up at most what remains. A layer that
    takes mass up counts as buried and one that gives mass off as released, so a
    return shows also when another layer takes up more. The change at a node is
    shared between its pore and crystal stores as they hold its mass, all to the
    pore melt at a node that holds none, so the drainage is not re-equilibrated.
    ``psi_carried`` follows the drainage alone.
    """
    if not species:
        return
    totals = np.stack([new.species_profile(sp) for sp in species], axis=1)
    available, start = _ocean_start(species, conc, liquid, step, ocean_melt)
    factor = ocean_factor(mesh.x, [part.get(sp, 0.0) for sp in species])
    g = face_conductance(mesh.r_basic, mesh.centre, mesh.mass, mesh.volume, eddy_diff)
    ocean = np.inf if ocean_melt is None else max(float(ocean_melt), 0.0)
    mixed, _, exchange = mix_layer_totals(
        totals, new.phase, mesh.mass, g, factor, start, ocean, dt_s
    )
    change = mixed - totals
    for j, sp in enumerate(species):
        taken = sum(max(float(layer.uptake[j]), 0.0) for layer in exchange)
        given = sum(max(-float(layer.uptake[j]), 0.0) for layer in exchange)
        if taken - given > available[j]:
            # Reached only with a fixed ocean, or by round-off: scale the uptakes alone.
            scale = (available[j] + given) / taken
            for layer in exchange:
                if layer.uptake[j] > 0.0:
                    change[layer.start : layer.stop, j] *= scale
            taken *= scale
            if sp not in step.capped:
                step.capped.append(sp)
        pore = new.pore.setdefault(sp, np.zeros(mesh.n))
        crystal = new.crystal.setdefault(sp, np.zeros(mesh.n))
        share = np.divide(pore, totals[:, j], out=np.ones(mesh.n), where=totals[:, j] > 0.0)
        new.pore[sp] = np.maximum(pore + share * change[:, j], 0.0)
        new.crystal[sp] = np.maximum(crystal + (1.0 - share) * change[:, j], 0.0)
        step.mixed_kg[sp] = taken - given
        step.moved_kg[sp] = step.moved_kg.get(sp, 0.0) + taken - given
        step.buried_kg[sp] = step.buried_kg.get(sp, 0.0) + taken
        step.released_kg[sp] = step.released_kg.get(sp, 0.0) + given


def _first_sight(mesh: _Mesh, time_now: float, bury: bool) -> tuple:
    """A new record on the current profiles, and transitions that bury its mush if ``bury``."""
    n = mesh.n
    new = NodeRecord.initial(mesh.phase, mesh.phi, mesh.x, time_now)
    empty = np.array([], dtype=int)
    step = LayerStep(
        exited=empty,
        trapped=np.array([]),
        branch=empty,
        residence=np.array([]),
        node_branch=np.full(n, BRANCH_NONE),
    )
    moves = _Transitions(
        burying=(mesh.phase == PHASE_MUSH) & bool(bury),
        bound=np.zeros(n, dtype=bool),
        freeze={},
        release={},
        remelt={},
        x_prev=mesh.x,
        turned=np.zeros(n, dtype=bool),
        locked=np.zeros(n, dtype=bool),
    )
    return new, step, moves


def advance_record(
    record: NodeRecord | None,
    *,
    time_prev: float,
    time_now: float,
    melt_fraction: np.ndarray,
    rho_solid: np.ndarray,
    rho_melt: np.ndarray,
    gravity: np.ndarray,
    r_basic: np.ndarray,
    mass: np.ndarray,
    rfront_loc: float,
    phi_min: float,
    grain_size: float,
    melt_visc: float | np.ndarray,
    mush_visc: float | np.ndarray,
    buoyancy: str,
    concentration: dict[str, float] | None = None,
    partition: dict[str, float] | None = None,
    liquid: dict[str, float] | None = None,
    substep_fraction: float = SUBSTEP_FRACTION,
    max_substeps: int = MAX_SUBSTEPS,
    bury_found_mush: bool = True,
    eddy_diff: np.ndarray | None = None,
    ocean_melt: float | None = None,
) -> tuple[NodeRecord, LayerStep]:
    """Advance the per-node record and its volatiles over one coupling step.

    Drains the mush of the previous step, then classifies every node on the
    current profiles and moves each node between the liquid, mush and solid
    phase states, burying, carrying, returning and locking volatiles as the
    module docstring states. A node that enters the mush from above drains
    from its entry time to the end of the step (:mod:`proteus.outgas.node_entry`). Returns a new record, leaving ``record``
    untouched, and what the step did; ``LayerStep.moved_kg`` is the net mass of
    each species the caller moves from the melt into the solid reservoir.

    Parameters
    ----------
    time_prev, time_now : float
        Model time at the previous and the current step [yr].
    melt_fraction : ndarray
        Solver melt mass fraction at every staggered node [1].
    rho_solid, rho_melt : ndarray
        Solid and melt phase-boundary densities at every node [kg m-3].
    gravity : ndarray
        Gravity at every node [m s-2].
    r_basic : ndarray
        Node boundaries [m], one more than the nodes, ascending.
    mass : ndarray
        Node masses [kg].
    rfront_loc, phi_min : float
        Rheological transition and porosity floor [1].
    grain_size : float
        Crystal grain size [m].
    melt_visc : float or ndarray
        Melt viscosity [Pa s], one value for every node or one per node.
    mush_visc : float or ndarray
        Matrix viscosity of the mush [Pa s], one value for every node or one per
        node; positive and finite.
    buoyancy : str
        The solver's ``separation_buoyancy``, ``'mixture'`` or ``'solid'``.
    concentration : dict
        Melt concentration of each species the chemistry solver last computed
        [kg kg-1].
    partition : dict
        Crystal/melt partition coefficient of each species [1].
    liquid : dict
        Mass of each species in the melt reservoir [kg], the cap on new burials.
    eddy_diff : ndarray or None
        Eddy diffusivity at every node boundary [m2 s-1]. When given, the mush
        then mixes with itself and the ocean over the step
        (:mod:`proteus.outgas.layer_mixing`); ``None`` leaves mixing out.
    ocean_melt : float or None
        Melt mass of the liquid nodes on the current profiles [kg], which can differ
        from the melt ``concentration`` refers to. Mixing takes what the mush gains
        from the volatiles dissolved in it and returns what the mush loses to it
        within the step; ``None`` holds the ocean concentration fixed.

    Notes
    -----
    A ``record`` of ``None``, or one sized for another mesh, starts the record
    on the current profiles without draining. With ``bury_found_mush``, the
    mush it finds buries its pore melt at the current concentrations; without
    it, as on a run that has trapped mass already, it buries nothing new.
    """
    mesh = _mesh(
        melt_fraction, rho_solid, rho_melt, gravity, r_basic, mass, rfront_loc, phi_min
    )
    conc = {sp: max(float(c), 0.0) for sp, c in (concentration or {}).items()}
    part = {sp: max(float(d), 0.0) for sp, d in (partition or {}).items()}
    params = DrainageParams(
        grain_size=grain_size,
        melt_visc=_node_viscosity(melt_visc, mesh.n, 'melt'),
        mush_visc=_node_viscosity(mush_visc, mesh.n, 'mush'),
        buoyancy=buoyancy,
        substep_fraction=substep_fraction,
        max_substeps=max_substeps,
    )

    if record is None or record.size != mesh.n:
        if record is not None:
            log.warning(
                'Trapping: the per-node record covers %d nodes but the mesh has %d; '
                'the layer drainage restarts from the current mush.',
                record.size,
                mesh.n,
            )
        species = list(RECORD_TRACERS)
        new, step, moves = _first_sight(mesh, time_now, bury_found_mush)
    else:
        species = sorted(set(RECORD_TRACERS) | set(record.pore) | set(record.crystal))
        new, step, moves = _evolve(
            record, mesh, species, (float(time_prev), float(time_now)), params, part, conc
        )

    _settle(new, mesh, moves, step, species, conc, part, liquid or {})
    if eddy_diff is not None and record is not None and record.size == mesh.n:
        dt_s = max(float(time_now) - float(time_prev), 0.0) * secs_per_year
        _mix(new, mesh, step, species, conc, part, liquid or {}, eddy_diff, dt_s, ocean_melt)
    mush = new.phase == PHASE_MUSH
    step.n_dense = int(np.sum(mush & (mesh.rho_s - mesh.rho_l <= 0.0)))
    _describe(step, new, mesh, params)
    return new, step


def _describe(step, record, mesh, params: DrainageParams):
    """Front-like diagnostics of the thickest mush layer, for comparison runs."""
    step.n_mush = int(np.sum(record.phase == PHASE_MUSH))
    layer, extent = thickest_mush_layer(record.phase, mesh.r_basic)
    if layer is None:
        return
    top = int(layer[-1])
    drho = mesh.rho_s - mesh.rho_l
    step.thickness = extent
    step.r_base = float(mesh.r_basic[layer[0]])
    step.rho_solid_base = float(mesh.rho_s[layer[0]])
    step.layer_nodes = int(layer.size)
    psi_top = float(record.psi[top]) if np.isfinite(record.psi[top]) else 0.0
    psi_top = min(psi_top, float(mesh.phi[top]))
    w_top = darcy_velocity(
        psi_top,
        params.grain_size,
        float(drho[top]),
        float(mesh.gravity[top]),
        float(params.melt_visc[top]),
        buoyancy=params.buoyancy,
    )
    step.tau_d = extent / w_top if w_top > 0.0 else float('inf')
    load = abs(float(np.mean(drho[layer]))) * float(np.mean(mesh.gravity[layer])) * extent
    # The layer's matrix time, as the front scheme takes it: harmonic mean by thickness.
    mu = harmonic_mean_viscosity(params.mush_visc[layer], np.diff(mesh.r_basic)[layer])
    step.tau_s = mu / load if load > 0.0 else float('inf')


def _node_viscosity(viscosity: float | np.ndarray, n: int, name: str) -> np.ndarray:
    """``name`` viscosity of each of ``n`` nodes [Pa s], from one value or one per node.

    Raises
    ------
    ValueError
        If it is neither one value nor ``n`` values, or one is not positive and finite.
    """
    mu = np.asarray(viscosity, dtype=float)
    mu = np.full(n, float(mu)) if mu.ndim == 0 else mu.ravel().copy()
    if mu.size != n or not np.all(np.isfinite(mu) & (mu > 0.0)):
        raise ValueError(
            f'the {name} viscosity must be one positive value or one per node ({n} nodes), '
            f'got {viscosity!r}'
        )
    return mu


def adopt_unrecorded(
    record: NodeRecord, mass: np.ndarray, trapped: dict[str, float], rtol: float = 1.0e-9
) -> dict[str, float]:
    """Assign trapped mass the per-node record does not hold to the nodes that are not liquid.

    ``trapped`` holds the whole-planet trapped mass of each species [kg], the
    ``_kg_trapped`` columns. Where it exceeds what the record holds by more
    than ``rtol`` of itself, the difference is added to the crystal store of
    the mush and solid nodes in proportion to their ``mass`` [kg], so it
    remelts with them. Returns the mass adopted per species [kg]; nothing is
    adopted while every node is liquid.
    """
    m = np.asarray(mass, dtype=float).ravel()
    holders = record.phase != PHASE_LIQUID
    weight = np.where(holders, np.maximum(m, 0.0), 0.0)
    total = float(np.sum(weight))
    adopted = {}
    if not total > 0.0:
        return adopted
    for sp, kg in trapped.items():
        missing = float(kg) - record.trapped(sp)
        if not np.isfinite(missing) or missing <= rtol * max(float(kg), 0.0):
            continue
        store = record.crystal.setdefault(sp, np.zeros(record.size))
        record.crystal[sp] = store + missing * weight / total
        adopted[sp] = missing
    return adopted
