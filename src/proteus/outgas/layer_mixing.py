"""Eddy mixing of the volatiles buried in the mush of the layer scheme.

Miyazaki (2026, Eq. 8) carries each component as a mass fraction ``c`` of the
mixture and mixes it with the eddy diffusivity of the heat flux:

    rho dc/dt = (1/r^2) d/dr (r^2 rho kappa_h dc/dr) + (percolation term).

:mod:`proteus.outgas.node_record` already moves the pore melt and its volatiles,
which is the percolation term. This module adds the mixing term as a split step
after the drainage of each coupling step. It mixes the total mass of a species at
a mush node, in its pore melt and its crystals, as the mass fraction
``c = (pore + crystal) / m`` of the node mass ``m``. Within each contiguous mush
layer the nodes mix with each other. A mush node next to a liquid node also
exchanges with it. The liquid nodes are the magma ocean, which the chemistry
solver keeps well mixed: one melt concentration ``C`` in a melt mass ``M``. A liquid node of melt
fraction ``x`` holds ``C [x + D (1 - x)]``, with ``D`` the crystal/melt partition
coefficient. ``C`` is solved together with the mush, from ``M (C' - C) = -U``
for the net uptake ``U`` of the mush over the step, so what the mush takes up
leaves the ocean within the same step and the ocean can never give more than it
holds. With ``C`` held fixed instead, a mush that holds as much as the ocean
would take up the whole ocean in one step and give it back in the next. A layer
with no liquid neighbour is closed: it only evens out, and its round-off never
counts as exchange with the ocean. The core-mantle boundary, the surface and the
faces to solid nodes pass nothing: a solid node's volatiles are locked.

Each face carries the conductance ``G = 4 pi r^2 rho kappa / dr`` [kg s-1], with
``kappa`` the solver's eddy diffusivity at the face (a basic node), ``rho`` the
mean density of the two nodes and ``dr`` the distance between their centres. The
step is backward Euler over the coupling step. Its matrix has non-positive
off-diagonal terms and column sums equal to the node masses and ``M``, so at any
step length it conserves the mass of every species in the mush and the ocean
together and keeps every mass non-negative. With a fixed ocean, every mush mass
fraction also stays between the extremes of its layer and the ocean.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.linalg import solve_banded

from proteus.outgas.layer_drainage import PHASE_LIQUID, PHASE_MUSH, mush_layers


class LayerExchange(NamedTuple):
    """What one open mush layer, nodes ``start`` to ``stop - 1``, takes from the ocean."""

    start: int
    stop: int
    uptake: np.ndarray  # per species [kg]; negative where the layer returns mass


def face_conductance(
    r_basic: np.ndarray,
    centre: np.ndarray,
    mass: np.ndarray,
    volume: np.ndarray,
    eddy_diff: np.ndarray,
) -> np.ndarray:
    """Mixing conductance ``4 pi r^2 rho kappa / dr`` of every face [kg s-1].

    Face ``f`` is the basic node between nodes ``f - 1`` and ``f``. The first and
    last faces, the core-mantle boundary and the surface, pass nothing.

    Parameters
    ----------
    r_basic : ndarray
        Node boundaries [m], ascending, one more than the nodes.
    centre : ndarray
        Node centres [m].
    mass, volume : ndarray
        Node masses [kg] and volumes [m3].
    eddy_diff : ndarray
        Eddy diffusivity at every basic node [m2 s-1].

    Raises
    ------
    ValueError
        If ``eddy_diff`` is not one non-negative, finite value per basic node.
    """
    r = np.asarray(r_basic, dtype=float).ravel()
    kappa = np.asarray(eddy_diff, dtype=float).ravel()
    if kappa.size != r.size or not np.all(np.isfinite(kappa) & (kappa >= 0.0)):
        raise ValueError(
            f'the eddy diffusivity must hold {r.size} non-negative values, one per basic '
            f'node, got {kappa.size}'
        )
    rho = np.asarray(mass, dtype=float).ravel() / np.asarray(volume, dtype=float).ravel()
    g = np.zeros(r.size)
    rho_face = 0.5 * (rho[:-1] + rho[1:])
    dr = np.diff(np.asarray(centre, dtype=float).ravel())
    g[1:-1] = 4.0 * np.pi * r[1:-1] ** 2 * rho_face * kappa[1:-1] / dr
    return g


def ocean_factor(melt_fraction: np.ndarray, partition: np.ndarray) -> np.ndarray:
    """Mass fraction of each species at every node per unit melt concentration [1].

    ``x + D (1 - x)``, shape ``(n, n_species)``, from the melt fraction ``x`` of each
    of the ``n`` nodes and the partition coefficient ``D`` of each species. A liquid
    node at melt concentration ``C`` holds ``C`` times this. Only the liquid nodes'
    values are used.
    """
    x = np.asarray(melt_fraction, dtype=float).ravel()[:, None]
    d = np.asarray(partition, dtype=float).ravel()[None, :]
    return x + d * (1.0 - x)


def mix_layer_totals(
    totals: np.ndarray,
    phase: np.ndarray,
    mass: np.ndarray,
    conductance: np.ndarray,
    factor: np.ndarray,
    concentration: np.ndarray,
    ocean_mass: float,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, list[LayerExchange]]:
    """Mass of each species at every node, and the ocean, after one mixing step.

    Solves, backward Euler, for the mass fraction ``c`` of every mush node and the
    melt concentration ``C`` of the ocean:

        m (c' - c) = dt sum_f G_f (c'_nb - c'),    M (C' - C) = -U,

    over the faces of each mush node, with ``c'_nb`` the new value of a mush
    neighbour or ``C' a`` of a liquid one (``a`` from :func:`ocean_factor`), and
    ``U`` the net uptake of the mush. Each mush layer is tridiagonal in ``c'`` for
    a given ``C'``, and ``U`` is linear in ``C'``, so the two solves per layer give
    ``C'`` in closed form. ``U`` is summed from the node masses, not over the faces,
    which would cancel at long steps. An infinite ``ocean_mass`` holds ``C`` fixed. Nodes
    outside the mush keep their mass. A closed layer, one that no conducting face
    joins to a liquid node, has ``U = 0`` by definition: it is left out of the sum
    and scaled back to the mass it started with, which removes the solve's round-off.

    Parameters
    ----------
    totals : ndarray
        Mass of each species at every node, shape ``(n, n_species)`` [kg].
    phase : ndarray
        Phase code of every node.
    mass : ndarray
        Node masses [kg].
    conductance : ndarray
        Face conductances from :func:`face_conductance` [kg s-1], ``n + 1`` values.
    factor : ndarray
        :func:`ocean_factor` at every node, shape ``(n, n_species)``; read at the
        liquid nodes only.
    concentration : ndarray
        Melt concentration of each species in the ocean at the start [kg kg-1].
    ocean_mass : float
        Melt mass of the ocean [kg]; ``inf`` holds the ocean fixed.
    dt : float
        Step length [s].

    Returns
    -------
    totals : ndarray
        Mass of each species at every node after the step [kg].
    concentration : ndarray
        Melt concentration of each species in the ocean after the step [kg kg-1].
    exchange : list of LayerExchange
        Uptake of each open layer, bottom up; closed layers are not listed.
    """
    out = np.array(totals, dtype=float, copy=True)
    conc = np.array(concentration, dtype=float, copy=True).ravel()
    if not dt > 0.0:
        return out, conc, []
    phase = np.asarray(phase).ravel()
    m = np.asarray(mass, dtype=float).ravel()
    g = dt * np.asarray(conductance, dtype=float).ravel()
    n = phase.size
    solved = []
    # The mush's uptake is base + C' * per_unit, both summed from the layer solves.
    base = np.zeros(conc.size)
    per_unit = np.zeros(conc.size)
    for layer in mush_layers(phase == PHASE_MUSH):
        a, b = int(layer[0]), int(layer[-1]) + 1
        inner = g[a + 1 : b]  # faces inside the layer couple its nodes
        diag = m[a:b].copy()
        diag[:-1] += inner
        diag[1:] += inner
        rhs = out[a:b].copy()
        towards = np.zeros_like(rhs)  # what each unit of C' adds to the right side
        is_open = False
        for f, inside, outside in ((a, 0, a - 1), (b, b - a - 1, b)):
            if 0 <= outside < n and phase[outside] == PHASE_LIQUID and g[f] > 0.0:
                diag[inside] += g[f]
                towards[inside] += g[f] * factor[outside]
                is_open = True
        bands = np.zeros((3, b - a))
        bands[0, 1:] = -inner
        bands[1] = diag
        bands[2, :-1] = -inner
        u = solve_banded((1, 1), bands, rhs)
        if not is_open:
            after = m[a:b, None] * u
            held, now = np.sum(rhs, axis=0), np.sum(after, axis=0)
            out[a:b] = after * np.divide(held, now, out=np.ones_like(now), where=now > 0.0)
            continue
        w = solve_banded((1, 1), bands, towards)
        base += np.sum(m[a:b, None] * u - out[a:b], axis=0)
        per_unit += np.sum(m[a:b, None] * w, axis=0)
        solved.append((a, b, u, w))
    if np.isfinite(ocean_mass):
        # M (C' - C) = -(base + C' per_unit); per_unit is a sum of positive terms.
        denom = ocean_mass + per_unit
        conc = np.divide(ocean_mass * conc - base, denom, out=conc, where=denom > 0.0)
    exchange = []
    for a, b, u, w in solved:
        after = m[a:b, None] * (u + conc[None, :] * w)
        exchange.append(LayerExchange(a, b, np.sum(after - out[a:b], axis=0)))
        out[a:b] = after
    return out, conc, exchange
