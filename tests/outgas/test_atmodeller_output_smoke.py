"""Repeated solves of one atmodeller model through the PROTEUS wrapper.

Runs the real atmodeller solver through ``calc_surface_pressures_atmodeller`` on 4 states of
one cached model and counts the JAX backend compiles of each call. JAX keeps every compiled
program, so a call that compiles anew on every solve grows the memory of a run without bound.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import pytest

pytest.importorskip('atmodeller')

from jax import monitoring  # noqa: E402

import proteus.outgas.atmodeller as wrapper  # noqa: E402
from tests.outgas._atmodeller_fake import make_config, make_row  # noqa: E402

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(300)]

_COMPILE_EVENT = '/jax/core/compile/backend_compile_duration'


def _solve_states(n: int) -> tuple[list[int], list[dict]]:
    """Backend compiles and the written row of ``n`` solves of one H-C model, 1500-1530 K."""
    config = make_config(shift=0.0, condensates=True)
    count = [0]

    def listener(event, duration, **kwargs):
        count[0] += event == _COMPILE_EVENT

    monitoring.register_event_duration_secs_listener(listener)
    compiles, rows = [], []
    try:
        for i in range(n):
            row = make_row(T=1500.0 + 10.0 * i, phi=0.0, H=1e20 * (1 + 0.01 * i), C=1e20)
            count[0] = 0
            wrapper.calc_surface_pressures_atmodeller({'output': '/tmp'}, config, row)
            compiles.append(count[0])
            rows.append(row)
    finally:
        monitoring.unregister_event_duration_listener(listener)
    return compiles, rows


def test_repeated_solves_of_one_model_compile_no_new_program(monkeypatch):
    """The 3rd and 4th solve of one cached model compile no JAX program; the first does."""
    monkeypatch.setattr(wrapper, '_MODEL_CACHE', {})
    compiles, rows = _solve_states(4)
    assert compiles[0] > 0, compiles  # the listener counts: the first solve builds the model
    assert compiles[2:] == [0, 0], compiles
    assert all(r['P_surf'] > 0.0 for r in rows)
