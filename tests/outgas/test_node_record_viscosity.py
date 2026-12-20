"""Per-node matrix viscosity of the per-node record of ``proteus.outgas.node_record``.

The record takes one matrix viscosity for every node or one per node. Each mush node
compacts with its own, and the matrix time it reports for the thickest mush layer is that
of the layer's harmonic mean by thickness, as in the front scheme. The helpers come from
``test_node_record.py``. See ``docs/How-to/testing.md`` and
``docs/Explanations/test_framework.md`` for the test framework.
"""

from __future__ import annotations

import numpy as np
import pytest

from proteus.outgas.node_record import advance_record
from proteus.utils.constants import secs_per_year

from .test_node_record import _DRHO, _G, _mesh_kwargs

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_N = 6
_HELD = 1.0e22  # matrix viscosity of the held node [Pa s]


def _hold_top_node(mush_visc, held_for: float = 1.0):
    """The top node of a 6-node mantle enters at the transition and stays in the mush.

    A 1 cm grain and a 0.1 Pa s melt keep the percolation far faster than the matrix,
    so the node drains by compaction alone. ``held_for`` is the time after entry in
    matrix times of a node at ``_HELD`` Pa s. Returns the record, the last step and
    that matrix time [yr].
    """
    kw = _mesh_kwargs(_N, grain_size=1.0e-2, melt_visc=0.1, mush_visc=mush_visc)
    vol = dict(concentration={'H2O': 1.0e-3}, partition={'H2O': 0.0017}, liquid={'H2O': 1e21})
    r = kw['r_basic']
    tau = _HELD / (_DRHO * _G * 0.5 * (r[-1] - r[-2])) / secs_per_year
    x = np.ones(_N)
    record, _ = advance_record(None, time_prev=0.0, time_now=0.0, melt_fraction=x, **kw)
    x[-1] = 0.5 - 1.0e-6
    record, _ = advance_record(
        record, time_prev=0.0, time_now=100.0, melt_fraction=x, **vol, **kw
    )
    record, step = advance_record(
        record, time_prev=100.0, time_now=100.0 + held_for * tau, melt_fraction=x, **vol, **kw
    )
    return record, step, tau


@pytest.mark.physics_invariant
def test_a_held_node_drains_with_its_own_matrix_viscosity():
    """A node held in the mush for one matrix time keeps ``exp(-1)`` of its pore melt.

    The held node has 1e22 Pa s and the liquid nodes below it 1e12 Pa s. The record
    equals the one with 1e22 Pa s for every node bit for bit, since only mush nodes
    compact. Discrimination: the arithmetic mean of the array, 1.7e21 Pa s, and the
    array taken upside down each leave the node less than 1 percent of its pore melt,
    against the 37 percent it keeps.
    """
    per_node = np.full(_N, 1.0e12)
    per_node[-1] = _HELD
    record, step, _ = _hold_top_node(per_node)
    scalar, scalar_step, _ = _hold_top_node(_HELD)

    kept = record.psi[-1] / record.psi_entry[-1]
    assert kept == pytest.approx(np.exp(-1.0), rel=5e-3)
    np.testing.assert_array_equal(record.psi, scalar.psi)
    np.testing.assert_array_equal(record.pore['H2O'], scalar.pore['H2O'])
    assert step.moved_kg['H2O'] == scalar_step.moved_kg['H2O']

    mean, _, _ = _hold_top_node(float(np.mean(per_node)))
    assert mean.psi[-1] / mean.psi_entry[-1] < 0.01
    flipped, _, _ = _hold_top_node(per_node[::-1].copy())
    assert flipped.psi[-1] / flipped.psi_entry[-1] < 0.01


@pytest.mark.physics_invariant
def test_the_layer_matrix_time_is_the_harmonic_mean_of_its_nodes():
    """The matrix time the step reports for the thickest mush layer uses the layer's
    viscosity averaged harmonically by node thickness.

    Two mush nodes of equal thickness at 1e19 and 1e21 Pa s: ``tau_s`` is
    ``2 / (1e-19 + 1e-21) / (|drho| g L)``. The arithmetic mean would make it 25 times
    longer. One value for both nodes reports that value's time, as before.
    """
    kw = _mesh_kwargs(_N, mush_visc=np.array([1e12, 1e12, 1e12, 1e12, 1e19, 1e21]))
    x = np.ones(_N)
    x[-2:] = 0.3
    _, step = advance_record(None, time_prev=0.0, time_now=0.0, melt_fraction=x, **kw)
    r = kw['r_basic']
    extent = r[-1] - r[-3]
    load = _DRHO * _G * extent
    assert step.layer_nodes == 2
    assert step.thickness == pytest.approx(extent, rel=1e-12)
    assert step.tau_s == pytest.approx(2.0 / (1.0e-19 + 1.0e-21) / load, rel=1e-12)
    assert step.tau_s < (0.5 * (1.0e19 + 1.0e21) / load) / 20.0

    kw['mush_visc'] = 1.0e20
    _, single = advance_record(None, time_prev=0.0, time_now=0.0, melt_fraction=x, **kw)
    assert single.tau_s == pytest.approx(1.0e20 / load, rel=1e-12)


@pytest.mark.parametrize(
    'mush_visc',
    [np.full(_N - 1, 1.0e20), np.array([1e20, 1e20, 0.0, 1e20, 1e20, 1e20]), -1.0e20, np.nan],
    ids=['too-few', 'zero-node', 'negative', 'nan'],
)
def test_a_mush_viscosity_that_is_not_one_positive_value_per_node_is_refused(mush_visc):
    """A viscosity array of the wrong size, or a value that is not positive and finite,
    is refused before the step changes anything; the record passed in stays as it was."""
    kw = _mesh_kwargs(_N)
    x = np.ones(_N)
    x[-1] = 0.3
    record, _ = advance_record(None, time_prev=0.0, time_now=0.0, melt_fraction=x, **kw)
    kept = record.copy()
    kw['mush_visc'] = mush_visc
    with pytest.raises(ValueError, match='mush viscosity'):
        advance_record(record, time_prev=0.0, time_now=1.0e3, melt_fraction=x, **kw)
    np.testing.assert_array_equal(record.psi, kept.psi)
    np.testing.assert_array_equal(record.phase, kept.phase)
