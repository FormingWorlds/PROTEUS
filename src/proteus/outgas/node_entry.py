"""Drainage of the mush over one coupling step, split at the entry times of its nodes.

A node that crosses the rheological transition from above within a coupling
step enters the mush at the time :mod:`proteus.outgas.node_record` interpolates
on its melt fraction, ``t_entry``. Its pore melt starts at the melt of the
transition, buries its volatiles, and drains from that time to the end of the
step, so what a node keeps does not depend on whether it enters the mush early
or late in a step. Its solver porosity is taken linear in time from the
transition at ``t_entry`` to the porosity at the end of the step; that of a
node in the mush since an earlier step, linear over the whole step.

The step is split at the entry times. Over each piece the mush of earlier
steps and the nodes that have entered drain together, as contiguous mush
layers: open where the node above the layer is liquid at the start of the
step, which a node that has not entered yet still is, or lies above the mesh;
held where it is solid or in the mush without a record; held at and below a
dense-melt node, as :func:`~proteus.outgas.layer_drainage.split_at_dense`
holds them. So a node entering below a mush layer of an earlier step drains
through that layer from its entry time, and one entering above it takes the
melt that layer passes up from its own entry time.

The volatiles the entering nodes bury are carried as tracers of their own.
Draining is linear in the tracers, so :func:`drain_record`, which drains the
per-node record of :mod:`proteus.outgas.node_record` this way, returns their
share unscaled, and the record scales it afterwards by the cap on the burials
of the step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from proteus.outgas.compaction import darcy_velocity
from proteus.outgas.layer_drainage import (
    PHASE_LIQUID,
    PHASE_MUSH,
    compaction_times,
    drain_mush_layers,
    melt_volume_fraction,
    mush_layers,
    split_at_dense,
)
from proteus.utils.constants import secs_per_year


@dataclass
class StepDrainage:
    """What the drainage of one coupling step did, over all its pieces."""

    psi: np.ndarray  # pore melt at the end of the step [1]
    tracer: np.ndarray  # carried quantity per node volume at the end, per row
    kept: np.ndarray  # net gain of the crystals per node volume, per row
    left: np.ndarray  # carried quantity out of the layer tops, per row
    t_darcy: np.ndarray  # time each node spent percolation-limited [s]
    t_matrix: np.ndarray  # time each node spent compaction-limited [s]
    t_held: np.ndarray  # time each node was held, sealed or dense [yr]
    remelt: np.ndarray  # of the pore melt, grown from crystals [1]
    n_substeps: int = 0
    matrix_speed: float = float('nan')  # largest melt flux per area at the end [m s-1]
    open_layers: list = field(default_factory=list)  # draining at the end of the step
    sealed: list = field(default_factory=list)  # held below a solid layer at the end
    dense: list = field(default_factory=list)  # held at and below dense melt at the end


@dataclass
class EntryDrainage:
    """What the nodes entering the mush from above buried and drained in their entry step."""

    psi: np.ndarray  # pore melt at the end of the step [1]
    psi_remelt: np.ndarray  # of it, grown from crystals [1]
    psi_carried: np.ndarray  # carried pore melt at the end of the step [1]
    t_darcy: np.ndarray  # [yr]
    t_matrix: np.ndarray  # [yr]
    t_held: np.ndarray  # [yr]
    pore: dict[str, np.ndarray]  # of the unscaled burial, in the pore melt at the end [kg]
    kept: dict[str, np.ndarray]  # of it, taken into crystals [kg]
    left: dict[str, float]  # of it, out of the layer tops [kg]


def entry_fractions(x_prev, x, rfront_loc, from_above):
    """Fraction of the step at which each node crosses the transition; 1 for the rest.

    Interpolated on the melt fraction between the previous step, ``x_prev``,
    and this one, ``x``, for the nodes ``from_above`` that enter the mush.
    """
    drop = x_prev - x
    frac = np.divide(x_prev - rfront_loc, drop, out=np.ones(x.size), where=drop > 0.0)
    return np.where(from_above, np.clip(frac, 0.0, 1.0), 1.0)


def classify_layers(active, phase_start, delta_rho):
    """Open, sealed and dense parts of the mush layers of the ``active`` nodes.

    ``phase_start`` is the phase state of every node at the start of the step.
    """
    n = active.size
    open_layers, sealed, dense = [], [], []
    for layer in mush_layers(active):
        above = int(layer[-1]) + 1
        if above < n and phase_start[above] != PHASE_LIQUID:
            sealed.append(layer)
            continue
        held, draining = split_at_dense(layer, delta_rho)
        if held.size:
            dense.append(held)
        if draining.size:
            open_layers.append(draining)
    return open_layers, sealed, dense


def drain_step(psi, rows, mesh, record, entering, start, dt_yr, params):
    """Drain the mush of one coupling step.

    ``psi`` is a tuple of the pore melt of every node and the share of it
    that grew from crystals as the porosity rose: that of the mush of ``record``,
    the record at the start of the step, and the transition's for the
    ``entering`` nodes, which enter at the fractions ``start`` of the step
    (:func:`entry_fractions`). ``rows`` is a tuple ``(tracer, crystal, keep)``:
    what the pore melt and the crystals of every node hold per node volume,
    one row per carried quantity, and the partition coefficient of each row.
    ``mesh`` holds the step's profiles (``node_record._Mesh``).
    """
    tracer, crystal, keep = rows
    psi, remelt = psi
    n = psi.size
    span = max(float(dt_yr), 0.0)
    known = (record.phase == PHASE_MUSH) & np.isfinite(record.psi)
    phi0 = melt_volume_fraction(record.melt_fraction, mesh.rho_s, mesh.rho_l)
    out = StepDrainage(
        psi=np.array(psi, dtype=float, copy=True),
        tracer=np.array(tracer, dtype=float, copy=True),
        kept=np.zeros_like(tracer, dtype=float),
        left=np.zeros(tracer.shape[0]),
        t_darcy=np.zeros(n),
        t_matrix=np.zeros(n),
        t_held=np.zeros(n),
        remelt=np.array(remelt, dtype=float, copy=True),
    )

    def bound(f):
        # Old mush: linear over the step; entering nodes: from the transition at entry.
        w = np.divide(f - start, 1.0 - start, out=np.ones(n), where=start < 1.0)
        entry = mesh.psi_transition + (mesh.phi - mesh.psi_transition) * np.clip(w, 0.0, 1.0)
        return np.where(entering, entry, phi0 + (mesh.phi - phi0) * f)

    inner = sorted({float(s) for s in start[entering] if 0.0 < s < 1.0})
    edges = [0.0, *inner, 1.0]
    for a, b in zip(edges[:-1], edges[1:]):
        active = known | (entering & (start <= a))
        piece = ((b - a) * span, bound(a), bound(b))
        _drain_piece(out, active, piece, (crystal, keep), mesh, record.phase, params)
    return out


def _drain_piece(out, active, piece, stores, mesh, phase_start, params):
    """Drain the mush layers of the ``active`` nodes over one piece of the step, into ``out``.

    ``piece`` holds the length of the piece [yr] and the solver porosity at
    its start and its end [1]; ``stores`` is the pair ``(crystal, keep)`` of
    :func:`drain_step`, and ``phase_start`` the phase state of every node at
    the start of the step.
    """
    years, porosity_start, porosity = piece
    crystal, keep = stores
    delta_rho = mesh.rho_s - mesh.rho_l
    layers, sealed, dense = classify_layers(active, phase_start, delta_rho)
    tau_s = compaction_times(
        layers, mesh.r_basic, mesh.centre, delta_rho, mesh.gravity, params.mush_visc
    )

    def speed_of(p, index):
        return darcy_velocity(
            p,
            params.grain_size,
            delta_rho[index],
            mesh.gravity[index],
            params.melt_visc[index],
            buoyancy=params.buoyancy,
        )

    drained = drain_mush_layers(
        np.where(active, out.psi, np.nan),
        layers,
        mesh.volume,
        mesh.area_top,
        speed_of,
        tau_s,
        years * secs_per_year,
        substep_fraction=params.substep_fraction,
        max_substeps=params.max_substeps,
        tracer=out.tracer,
        porosity=porosity,
        porosity_start=porosity_start,
        keep=keep,
        crystal=crystal + out.kept,
        remelt=out.remelt,
    )
    out.psi = np.where(active, drained.psi, out.psi)
    out.remelt = np.where(active, drained.remelt, out.remelt)
    out.tracer = drained.tracer
    out.kept = out.kept + drained.kept
    out.left = out.left + drained.left
    out.t_darcy = out.t_darcy + drained.t_darcy
    out.t_matrix = out.t_matrix + drained.t_matrix
    for layer in (*sealed, *dense):
        out.t_held[layer] += years
    out.n_substeps += drained.n_substeps
    out.matrix_speed = drained.matrix_speed if layers else float('nan')
    out.open_layers, out.sealed, out.dense = layers, sealed, dense


def drain_record(new, record, mesh, species, dt_yr, params, part, conc, entering, start):
    """Drain the mush of one step, the recorded mush and the nodes entering it.

    The pore melt of every mush node follows the solver porosity, taken linear
    in time from the previous step's melt fraction to this one, or from the
    transition at entry for a node entering from above; the crystals that grow
    or melt exchange the partition coefficient ``part`` times the pore melt's
    concentration of each species (:mod:`~proteus.outgas.layer_drainage`).
    The entering nodes bury ``C F m`` at the concentrations ``conc`` and drain
    from their entry fractions ``start`` of the step (:func:`drain_step`).
    ``new`` is the record of this step and ``record`` that of the last.
    Updates the recorded mush in ``new`` and returns the drainage, the
    entering nodes' share of it, and the mass of each species of the recorded
    mush that left through the tops of the open layers.
    """
    n, k = mesh.n, len(species)
    known = (record.phase == PHASE_MUSH) & np.isfinite(record.psi)
    burial = mesh.rfront_loc * mesh.mass / mesh.volume
    rows = [new.pore[sp] / mesh.volume for sp in species]
    rows += [np.where(entering, conc.get(sp, 0.0) * burial, 0.0) for sp in species]
    rows.append(np.where(entering, mesh.psi_transition, new.psi_carried))
    crystal = [new.crystal[sp] / mesh.volume for sp in species] + [np.zeros(n)] * (k + 1)
    keep = np.array([part.get(sp, 0.0) for sp in species] * 2 + [0.0])
    drained = drain_step(
        (
            np.where(entering, mesh.psi_transition, new.psi),
            np.where(known, new.psi_remelt, 0.0),
        ),
        (np.array(rows).reshape(2 * k + 1, n), np.array(crystal).reshape(2 * k + 1, n), keep),
        mesh,
        record,
        entering,
        start,
        dt_yr,
        params,
    )
    moved = known | entering
    release = {}
    for i, sp in enumerate(species):
        new.pore[sp] = np.where(moved, drained.tracer[i] * mesh.volume, new.pore[sp])
        new.crystal[sp] = new.crystal[sp] + drained.kept[i] * mesh.volume
        # Counted from the flux out of the open layer tops, so a sealed mush returns 0.
        release[sp] = float(drained.left[i])
    new.psi = np.where(known, drained.psi, new.psi)
    new.psi_remelt = np.where(known, drained.remelt, 0.0)
    new.psi_carried = np.where(known, drained.tracer[-1], new.psi_carried)
    new.t_darcy = new.t_darcy + drained.t_darcy / secs_per_year
    new.t_matrix = new.t_matrix + drained.t_matrix / secs_per_year
    new.t_held = new.t_held + drained.t_held
    entry = EntryDrainage(
        psi=drained.psi.copy(),
        psi_remelt=drained.remelt.copy(),
        psi_carried=drained.tracer[-1].copy(),
        t_darcy=drained.t_darcy / secs_per_year,
        t_matrix=drained.t_matrix / secs_per_year,
        t_held=drained.t_held.copy(),
        pore={sp: drained.tracer[k + i] * mesh.volume for i, sp in enumerate(species)},
        kept={sp: drained.kept[k + i] * mesh.volume for i, sp in enumerate(species)},
        left={sp: float(drained.left[k + i]) for i, sp in enumerate(species)},
    )
    return drained, entry, release
