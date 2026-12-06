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


def test_the_compiled_output_writes_the_same_row_as_an_eager_to_dict(monkeypatch):
    """On a C-H-N-S state over a half-molten mantle (H2O dissolved) with condensates on, every
    value the wrapper writes from the compiled ``to_dict`` equals, bitwise, the value from an
    eager one."""
    config = make_config(shift=1.0, condensates=True)
    eager_calls = []

    def solve() -> dict:
        row = make_row(T=1800.0, phi=0.5, H=1.6e20, C=1.0e20, N=4.0e18, S=3.0e20)
        wrapper.calc_surface_pressures_atmodeller({'output': '/tmp'}, config, row)
        return row

    compiled = solve()

    def eager(output):
        eager_calls.append(1)
        return output.to_dict(to_numpy=True)

    monkeypatch.setattr(wrapper, '_output_dict', eager)
    reference = solve()
    assert eager_calls == [1]
    assert compiled.keys() == reference.keys()
    differ = {
        k: (v, reference[k])
        for k, v in compiled.items()
        if not (v == reference[k] or (v != v and reference[k] != reference[k]))
    }
    assert differ == {}
    assert compiled['P_surf'] > 0.0 and compiled['H2O_kg_liquid'] > 0.0
