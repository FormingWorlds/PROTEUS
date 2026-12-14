"""Property test of the escape share check over real steps of the case row.

Module under test: ``proteus.escape.wrapper`` (``check_escape_shares`` in ``run_escape``).
The case is the last row of a 1 Earth-mass run (``tests/data/escape/o_trace_case32``).

Related documentation:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
"""

from __future__ import annotations

import pytest

from tests.helpers._o_trace_cases import o_trace_case

pytest.importorskip('hypothesis')
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]


@pytest.fixture(scope='module')
def case32():
    return o_trace_case()


_KG = st.floats(min_value=0.0, max_value=1.0e19)
_RATE = st.floats(min_value=0.0, max_value=1.0e6)


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    reservoir=st.sampled_from(['outgas', 'bulk', 'pxuv']),
    vapourise=st.booleans(),
    frozen=st.booleans(),
    noble=st.fixed_dictionaries({'He': _KG, 'Ar': _KG}),
    vapour=st.fixed_dictionaries({'Si': _KG, 'Mg': _KG}),
    rates=st.fixed_dictionaries({e: _RATE for e in ('H', 'O', 'C', 'N', 'S', 'He', 'Si')}),
    trapped=st.floats(min_value=0.0, max_value=0.5),
    dt=st.floats(min_value=1.0, max_value=1.0e5),
)
def test_real_steps_pass_the_share_check(
    case32, reservoir, vapourise, frozen, noble, vapour, rates, trapped, dt
):
    """run_escape on the case row passes the share check over the 3 reservoirs, with and
    without rock vapour in the atmosphere (its totals 0), with noble gases, on a molten and
    a frozen mantle, and with trapped H and O."""
    import attrs

    import proteus.escape.wrapper as wrapper
    from proteus.utils.constants import element_list

    base, row = case32
    scheme = 'dispatcher' if reservoir == 'pxuv' else 'el'
    zeph = attrs.evolve(base.escape.zephyrus, scheme=scheme)
    config = attrs.evolve(
        base,
        escape=attrs.evolve(base.escape, zephyrus=zeph, reservoir=reservoir),
        outgas=attrs.evolve(base.outgas, vapourise=vapourise),
    )
    hf = {k: (0.0 if v is None else v) for k, v in row.items()}
    for g, kg in noble.items():
        hf[f'{g}_kg_total'] = hf[f'{g}_kg_atm'] = kg
    for g, kg in (vapour if vapourise else {}).items():
        hf[f'{g}_kg_atm'], hf[f'{g}_kg_total'] = kg, 0.0  # totals reset by vapourisation
    for e in ('H', 'O'):
        hf[f'{e}_kg_trapped'] = trapped * (hf[f'{e}_kg_total'] - hf[f'{e}_kg_atm'])

    def set_rates(*args, **kwargs):
        hf.update({f'esc_rate_{e}': rates.get(e, 0.0) for e in element_list})
        hf['esc_rate_total'] = sum(rates.values())

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(wrapper, 'run_escape_module', set_rates)
        wrapper.run_escape(config, hf, dt=dt, atmosphere_only=frozen)
    assert hf['esc_step_kg'] >= 0.0
    assert all(hf[f'{e}_kg_total'] >= 0.0 for e in element_list)
