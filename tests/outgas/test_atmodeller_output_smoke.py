"""Real atmodeller solves through the PROTEUS wrapper: repeated solves and the O2-only network.

Runs the real atmodeller solver through ``calc_surface_pressures_atmodeller`` on 4 states of
one cached model and counts the JAX backend compiles of each call. JAX keeps every compiled
program, so a call that compiles anew on every solve grows the memory of a run without bound.
A row with no budget above the threshold gets the buffered O2-only atmosphere.

Testing standards:
  - docs/How-to/testing.md
  - docs/Explanations/test_framework.md
"""

from __future__ import annotations

import numpy as np
import pytest
from calliope.oxygen_fugacity import OxygenFugacity
from scipy.constants import G

from proteus.interior_chem.redox import IW_BUFFER

pytest.importorskip('atmodeller')

from jax import monitoring  # noqa: E402

import proteus.outgas.atmodeller as wrapper  # noqa: E402
from proteus.outgas.common import RETURN_FACTOR  # noqa: E402
from proteus.utils.constants import noble_gases, vol_list  # noqa: E402
from tests.outgas._atmodeller_fake import FIELDS as _FIELDS  # noqa: E402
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

    monkeypatch.setattr(wrapper, '_TO_DICT', eager)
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


@pytest.mark.physics_invariant
def test_empty_constraints_user_constant_solves_o2_only():
    """A real O2-only solve replaces a stale atmosphere: O2 at CALLIOPE's IW+2, every other
    species 0 in all 10 fields, C_kg_atm 0, and O_kg_total = O_kg_atm. The O2 column uses the
    gravity G M_int / R_int^2 of the interior below the surface (no species dissolves), which
    differs from the row's gravity (9.81) by 7e-4."""
    config = make_config(shift=2.0)
    hf_row = make_row(2200.0)
    hf_row.update({f'CO2_{f}': 1.0e10 * (i + 1) for i, f in enumerate(_FIELDS)})
    hf_row.update(O2_bar=2.227, C_kg_atm=8.76e15, P_surf=2.232)

    wrapper.calc_surface_pressures_atmodeller({'output': '/tmp/test'}, config, hf_row)

    p_o2 = 10.0 ** OxygenFugacity(IW_BUFFER)(2200.0, 2.0)
    g_planet = G * hf_row['M_int'] / hf_row['R_int'] ** 2
    column = p_o2 * 1e5 * 4.0 * np.pi * hf_row['R_int'] ** 2 / g_planet
    assert hf_row['O2_bar'] == pytest.approx(p_o2, rel=1e-9)
    assert hf_row['P_surf'] == pytest.approx(hf_row['O2_bar'], rel=1e-12)
    assert hf_row['O2_vmr'] == pytest.approx(1.0, rel=1e-12)
    assert hf_row['O_kg_atm'] == pytest.approx(column, rel=1e-9)
    others = {f'{s}_{f}': hf_row[f'{s}_{f}'] for s in vol_list + noble_gases if s != 'O2'
              for f in _FIELDS}  # fmt: skip
    assert others == dict.fromkeys(others, 0.0)
    assert hf_row['C_kg_atm'] == 0.0
    assert hf_row['O_kg_total'] == pytest.approx(hf_row['O_kg_atm'], rel=1e-12)


def _nitrogen_steps(config, row, n):
    """N in the gas [kg] after each of ``n`` solves of ``row`` at constant element totals."""
    gas = []
    for _ in range(n):
        wrapper.calc_surface_pressures_atmodeller({'output': '/tmp'}, config, row)
        row['M_atm'] = sum(row[f'{s}_kg_atm'] for s in vol_list)
        gas.append(row['N_kg_atm'])
        assert row['N_kg_atm'] + row['N_kg_liquid'] == pytest.approx(row['N_kg_total'])
    return gas


@pytest.mark.physics_invariant
def test_nitrogen_near_the_moving_threshold_does_not_alternate():
    """1.0005e15 kg of N beside 1e18 kg of O raises the mass threshold by 0.1 %, to above the N
    mass. At constant totals N then stays in the melt and closes; it comes back once it is above
    ``RETURN_FACTOR`` times the threshold, and stays."""
    config = make_config('from_O_budget')
    config.outgas.mass_thresh, config.params.stop.escape.p_stop = 1.0e16, 1.0e-3
    row = make_row(T=2100.0, phi=0.3, O=1.0e18, N=1.0005e15) | {'M_atm': 1.0e18}
    row |= {'O2_bar': 1.0, 'N2_bar': 1.0}
    first, *later = _nitrogen_steps(config, row, 5)
    assert first == pytest.approx(1.0005e15, rel=1e-3)
    assert later == [0.0] * 4
    threshold = 1.0e-3 * row['M_atm']
    row['N_kg_total'] = 0.999 * RETURN_FACTOR * threshold
    assert _nitrogen_steps(config, row, 1) == [0.0]
    row['N_kg_total'] = 1.001 * RETURN_FACTOR * threshold
    assert min(_nitrogen_steps(config, row, 3)) > 0.9e15


@pytest.mark.physics_invariant
@pytest.mark.parametrize('source', ['user_constant', 'from_mantle_redox'])
def test_nitrogen_beside_buffered_o2_alone_does_not_alternate(source):
    """The O2 of a held fO2 sets the mass threshold of an atmosphere without another gas. N at
    1.0005 times it stays in the melt, although every volatile budget is below its limit; it
    comes back once it is above ``RETURN_FACTOR`` times the threshold, and stays."""
    config = make_config(source, shift=4.0)
    config.outgas.mass_thresh, config.params.stop.escape.p_stop = 1.0e16, 1.0e-3
    row = make_row(T=2500.0, phi=0.3) | {'fO2_shift_IW_mantle': 4.0}
    assert _nitrogen_steps(config, row, 1) == [0.0]
    assert row['M_atm'] == row['O2_kg_atm'] > 1.0e18
    threshold = 1.0e-3 * row['M_atm']
    row['N_kg_total'] = 1.0005 * threshold
    assert _nitrogen_steps(config, row, 6) == [0.0] * 6
    row['N_kg_total'] = 1.001 * RETURN_FACTOR * threshold
    assert min(_nitrogen_steps(config, row, 3)) > threshold
