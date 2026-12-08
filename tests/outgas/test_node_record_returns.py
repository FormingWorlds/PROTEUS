"""Unit tests for the mass ``proteus.outgas.node_record`` returns to the melt.

A step of the layer scheme returns to the melt reservoir what leaves the tops
of its open mush layers, and any return turns the escape floor off. These
tests exercise:

* a mush sealed below a solid node, which returns exactly nothing while its
  pore melt crystallises, at every concentration,
* an open mush, whose return is what its nodes lost to the ocean.

The helpers come from ``test_node_record.py``. See ``docs/How-to/testing.md``
and ``docs/Explanations/test_framework.md`` for the test framework.
"""

from __future__ import annotations

import numpy as np
import pytest

from proteus.outgas.node_record import RECORD_SPECIES, advance_record

from .test_node_record import _mesh_kwargs

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]


def _two_steps(x0, x1, c, **overrides):
    """A record found at ``x0`` burying water and CO2 at ``c``, then one step to ``x1``."""
    kw = _mesh_kwargs(x0.size, melt_visc=0.1, **overrides)
    vol = dict(
        concentration={'H2O': c, 'CO2': 3.0 * c},
        partition={'H2O': 0.0017, 'CO2': 0.0005},
        liquid={'H2O': 1.0e30, 'CO2': 1.0e30},
    )
    record, _ = advance_record(None, time_prev=0.0, time_now=1.0, melt_fraction=x0, **vol, **kw)
    new, step = advance_record(
        record, time_prev=1.0, time_now=1.0e3, melt_fraction=x1, **vol, **kw
    )
    return record, new, step


@pytest.mark.physics_invariant
def test_a_sealed_mush_returns_exactly_nothing_at_any_concentration():
    """Two mush nodes under a solid node cool from 0.4 to 0.3, so their pore
    melt crystallises, but nothing can leave them. At 40 concentrations from
    1e-6 to 1e-2 the step returns exactly 0 kg of every species, takes no
    sub-step and keeps what the nodes held. A return taken as the difference
    of the stores before and after gave round-off of up to 5e4 kg here."""
    x0, x1 = np.array([0.4, 0.4, 0.0, 1.0]), np.array([0.3, 0.3, 0.0, 1.0])
    for c in np.logspace(-6.0, -2.0, 40):
        record, new, step = _two_steps(x0, x1, c)
        assert step.n_substeps == 0, c
        for sp in RECORD_SPECIES:
            assert step.released_kg.get(sp, 0.0) == pytest.approx(0.0, abs=0.0), (c, sp)
        assert new.trapped('H2O') == pytest.approx(record.trapped('H2O'), rel=1e-12), c
        assert new.crystal['H2O'][0] > record.crystal['H2O'][0], c


@pytest.mark.physics_invariant
def test_an_open_mush_returns_what_its_nodes_lost():
    """The same mush under a liquid node drains to the ocean: the step returns
    what the record lost, to rounding, and a sizeable share of it."""
    x0, x1 = np.array([0.4, 0.4, 1.0, 1.0]), np.array([0.3, 0.3, 1.0, 1.0])
    record, new, step = _two_steps(x0, x1, 1.0e-3)
    for sp in ('H2O', 'CO2'):
        lost = record.trapped(sp) - new.trapped(sp)
        assert step.released_kg[sp] == pytest.approx(lost, rel=1e-10), sp
        assert step.released_kg[sp] > 0.1 * record.trapped(sp), sp
