"""Drainage of the nodes that enter the mush, over the rest of their entry step.

A node that crosses the rheological transition from above within a coupling
step enters the mush at the time :mod:`proteus.outgas.node_record` interpolates
on its melt fraction, ``t_entry``. Its pore melt starts at the melt of the
transition, buries its volatiles, and drains from that time to the end of the
step, so what a node keeps does not depend on whether it enters the mush early
or late in a step. Its solver porosity is taken linear in time from the
transition at ``t_entry`` to the porosity at the end of the step.

The step is split at the entry times of the nodes. Over each piece the nodes
that have entered drain as mush layers of their own: open where the node above
is liquid, or has not entered yet, or lies above the mesh; held where it is
solid or in the mush of an earlier step; held at and below a dense-melt node,
as :func:`~proteus.outgas.layer_drainage.split_at_dense` holds them. A mush
layer of an earlier step below an entering node drains on its own over the
whole step, so in the entry step the melt it passes up goes to the ocean, not
through the entering node.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from proteus.outgas.compaction import darcy_velocity
from proteus.outgas.layer_drainage import (
    PHASE_LIQUID,
    compaction_times,
    drain_mush_layers,
    mush_layers,
    split_at_dense,
)
from proteus.utils.constants import secs_per_year


@dataclass
class EntryDrainage:
    """What the drainage of the entering nodes did in their entry step."""

    released: dict[str, float]  # mass of each species out of the layer tops [kg]
    n_substeps: int = 0


def _open_layers(active, waiting, phase, delta_rho):
    """Draining parts of the mush layers of the ``active`` nodes, by what lies above."""
    n = active.size
    layers = []
    for layer in mush_layers(active):
        above = int(layer[-1]) + 1
        if above < n and not (phase[above] == PHASE_LIQUID or waiting[above]):
            continue
        draining = split_at_dense(layer, delta_rho)[1]
        if draining.size:
            layers.append(draining)
    return layers


def drain_entries(new, mesh, entering, time_prev, time_now, species, params, part):
    """Drain the ``entering`` nodes of ``new`` from their entry time to ``time_now``.

    ``new`` is the record after this step's burials, ``mesh`` the step's
    profiles (``node_record._Mesh``), ``entering`` the nodes that entered the
    mush from above in this step. Updates the pore melt, the carried pore
    melt, the pore and crystal stores and the drainage times of those nodes in
    place, and returns the mass of each species that left the layer tops.
    """
    out = EntryDrainage(released={sp: 0.0 for sp in species})
    span = time_now - time_prev
    if span <= 0.0 or not np.any(entering):
        return out
    start = np.clip((new.t_entry - time_prev) / span, 0.0, 1.0)
    start = np.where(entering, start, 1.0)
    edges = sorted(set(start[start < 1.0].tolist())) + [1.0]
    delta_rho = mesh.rho_s - mesh.rho_l
    keep = np.array([part.get(sp, 0.0) for sp in species] + [0.0])
    for a, b in zip(edges[:-1], edges[1:]):
        active = start <= a
        layers = _open_layers(active, entering & (start > a), mesh.phase, delta_rho)
        _drain_piece(new, mesh, species, params, keep, active, layers, (a, b), start, span, out)
    return out


def _drain_piece(new, mesh, species, params, keep, active, layers, piece, start, span, out):
    """Drain the ``active`` nodes over the fractions ``piece`` of the step."""
    a, b = piece

    def bound(f):
        # Linear in time from the transition at entry to the end-of-step porosity.
        w = np.divide(f - start, 1.0 - start, out=np.ones_like(start), where=start < 1.0)
        return mesh.psi_transition + (mesh.phi - mesh.psi_transition) * np.clip(w, 0.0, 1.0)

    delta_rho = mesh.rho_s - mesh.rho_l

    def speed_of(p, index):
        return darcy_velocity(
            p,
            params.grain_size,
            delta_rho[index],
            mesh.gravity[index],
            params.melt_visc,
            buoyancy=params.buoyancy,
        )

    tau_s = compaction_times(
        layers, mesh.r_basic, mesh.centre, delta_rho, mesh.gravity, params.mush_visc
    )
    rows = [np.where(active, new.pore[sp] / mesh.volume, 0.0) for sp in species]
    rows.append(np.where(active, new.psi_carried, 0.0))
    drained = drain_mush_layers(
        np.where(active, new.psi, np.nan),
        layers,
        mesh.volume,
        mesh.area_top,
        speed_of,
        tau_s,
        (b - a) * span * secs_per_year,
        substep_fraction=params.substep_fraction,
        max_substeps=params.max_substeps,
        tracer=np.array(rows),
        porosity=bound(b),
        porosity_start=bound(a),
        keep=keep,
    )
    new.psi = np.where(active, drained.psi, new.psi)
    for k, sp in enumerate(species):
        new.pore[sp] = np.where(active, drained.tracer[k] * mesh.volume, new.pore[sp])
        new.crystal[sp] = new.crystal[sp] + np.where(active, drained.kept[k] * mesh.volume, 0.0)
        out.released[sp] += float(drained.left[k])
    new.psi_carried = np.where(active, drained.tracer[-1], new.psi_carried)
    new.t_darcy = new.t_darcy + drained.t_darcy / secs_per_year
    new.t_matrix = new.t_matrix + drained.t_matrix / secs_per_year
    out.n_substeps += drained.n_substeps
