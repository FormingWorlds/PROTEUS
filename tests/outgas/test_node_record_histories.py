"""Random histories of the per-node record of ``proteus.outgas.node_record``.

Twelve nodes follow random melt-fraction histories that pass through the
transitions of the layer scheme together: entry next to older mush, warming
and remelting, freezing, sealed layers and capped burials. In every step the
test checks that each species is conserved, that the stores and the pore melt
stay within their bounds, and that no node outside the mush holds pore-melt
volatiles.

The helpers come from ``test_node_record.py``. See ``docs/How-to/testing.md``
and ``docs/Explanations/test_framework.md`` for the test framework.
"""

from __future__ import annotations

import numpy as np
import pytest

from proteus.outgas.layer_drainage import PHASE_LIQUID, PHASE_MUSH, melt_volume_fraction
from proteus.outgas.node_record import advance_record

from .test_node_record import _RHO_L, _RHO_S, _mesh_kwargs

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _random_step(rng, x, phase):
    """Step length [yr], melt fractions and volatiles of the next random step.

    The nodes mostly cool, some warm, one now and then jumps to any melt
    fraction, and now and then a liquid node enters the mush below a mush node
    that turns liquid or solid in the same step.
    """
    dt = 10 ** rng.uniform(0, 3)
    n = x.size
    x = np.clip(x - rng.uniform(-0.04, 0.08, n) * rng.random(n), 0.0, 1.0)
    if rng.random() < 0.1:
        x[rng.integers(n)] = rng.uniform(0.0, 1.0)
    pairs = np.flatnonzero((phase[:-1] == PHASE_LIQUID) & (phase[1:] == PHASE_MUSH))
    if pairs.size and rng.random() < 0.1:
        i = rng.choice(pairs)
        x[i], x[i + 1] = rng.uniform(0.1, 0.45), rng.choice([0.0, rng.uniform(0.5, 1.0)])
    conc = {'H2O': rng.uniform(1e-4, 1e-2), 'CO2': rng.uniform(1e-5, 1e-3), 'He': 1e-8}
    part = {'H2O': 0.0017, 'CO2': float(rng.choice([0.0, 0.002, 0.3]))}
    liquid = {sp: 1e30 if rng.random() < 0.8 else rng.uniform(1e15, 1e20) for sp in conc}
    return dt, x, dict(concentration=conc, partition=part, liquid=liquid)


def _count_events(seen, record, new, step, x_prev):
    """Add the events of one step from ``record`` to ``new`` to ``seen``."""
    n = new.phase.size
    mush_before = record.phase == PHASE_MUSH
    entered = (record.phase == PHASE_LIQUID) & (new.phase == PHASE_MUSH)
    neighbours = np.zeros(n, dtype=bool)
    neighbours[1:] |= mush_before[:-1]
    neighbours[:-1] |= mush_before[1:]
    # Melt drains up, so an entering node's burial reaches the node above it.
    below_leaving = np.zeros(n, dtype=bool)
    below_leaving[:-1] = mush_before[1:] & (new.phase[1:] != PHASE_MUSH)
    seen['entry_next_to_mush'] += int(np.any(entered & neighbours))
    seen['entry_below_leaving'] += int(np.any(entered & below_leaving))
    seen['remelt'] += int(np.any(new.psi_remelt > 0.0))
    seen['returned'] += int(step.released_kg['H2O'] > 0.0)
    seen['capped'] += int(bool(step.capped))
    seen['warming'] += int(np.any(mush_before & (new.melt_fraction > x_prev)))


@pytest.mark.physics_invariant
def test_random_histories_conserve_every_species_in_every_step():
    """Twelve nodes follow 4 random melt-fraction histories of 60 steps:
    mostly cooling, with warming and remelting, nodes entering the mush next
    to older mush, sealed layers and capped burials. In every step the record
    of each species changes by exactly the net move the step reports, to 1e-12
    of the larger of the record, the burial and the return; no store goes
    negative beyond rounding; the pore melt stays within [0, phi] and the
    remelt within [0, psi]; no node outside the mush holds pore-melt
    volatiles, and a node that became liquid holds none at all. The histories
    must contain each of those events, and nodes entering the mush below an
    older mush node that leaves it in the same step."""
    rng = np.random.default_rng(20261204)
    n = 12
    seen = dict.fromkeys(
        (
            'entry_next_to_mush',
            'entry_below_leaving',
            'remelt',
            'returned',
            'capped',
            'warming',
        ),
        0,
    )
    for _ in range(4):
        kw = _mesh_kwargs(
            n, melt_visc=10 ** rng.uniform(-2, 2), mush_visc=10 ** rng.uniform(16, 20)
        )
        x = np.ones(n)
        record, _ = advance_record(None, time_prev=0.0, time_now=0.0, melt_fraction=x, **kw)
        t = 0.0
        for _ in range(60):
            x_prev = x
            dt, x, vol = _random_step(rng, x, record.phase)
            before = {sp: record.trapped(sp) for sp in vol['concentration']}
            new, step = advance_record(
                record, time_prev=t, time_now=t + dt, melt_fraction=x, **vol, **kw
            )
            turned = (record.phase != PHASE_LIQUID) & (new.phase == PHASE_LIQUID)
            for sp in before:
                scale = max(before[sp], step.buried_kg[sp], step.released_kg[sp], 1.0)
                assert new.trapped(sp) - before[sp] == pytest.approx(
                    step.moved_kg[sp], abs=1e-12 * scale
                )
                assert min(new.pore[sp].min(), new.crystal[sp].min()) >= -1e-15 * scale
                assert np.all(new.pore[sp][new.phase != PHASE_MUSH] == 0.0), sp
                assert np.all(new.crystal[sp][turned] == 0.0), sp
            mush = np.isfinite(new.psi)
            phi = melt_volume_fraction(x, _RHO_S, _RHO_L)
            assert np.all((new.psi[mush] >= 0.0) & (new.psi[mush] <= phi[mush] + 1e-12))
            assert np.all(new.psi_remelt >= 0.0)
            assert np.all(new.psi_remelt[mush] <= new.psi[mush] + 1e-15)
            _count_events(seen, record, new, step, x_prev)
            record, t = new, t + dt
    assert all(count > 0 for count in seen.values()), seen
