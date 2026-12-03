"""Tests for the atmodeller wrapper when no volatile element budget is above the threshold.

Module under test: ``proteus.outgas.atmodeller``.

Under ``user_constant`` the wrapper solves the O2-only network against the IW
buffer, as CALLIOPE does, so an atmosphere left from an earlier call is replaced
by the buffered O2 column. Under ``from_O_budget`` with the O budget also at or
below the threshold it returns without a solve and writes an empty atmosphere.
A non-finite total of a constrained element or a noble gas raises with it named.

See ``docs/How-to/testing.md``.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from calliope.oxygen_fugacity import OxygenFugacity
from scipy.constants import G

pytest.importorskip('atmodeller')
pytest.importorskip('hypothesis')

from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.outgas.atmodeller import _MODEL_CACHE, NOBLE_MOL_FLOOR  # noqa: E402
from proteus.utils.constants import noble_gases, vol_list  # noqa: E402
from proteus.utils.helper import eval_gas_mmw  # noqa: E402
from tests.outgas._atmodeller_fake import FakeModel, make_config, make_row, run  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_THRESH = 1e8  # config.outgas.mass_thresh of make_config
_FIELDS = ('bar', 'vmr', 'kg_atm', 'kg_liquid', 'kg_solid', 'kg_total',
           'mol_atm', 'mol_liquid', 'mol_solid', 'mol_total')  # fmt: skip
_IW = OxygenFugacity('hirschmann')


@pytest.mark.physics_invariant
@pytest.mark.timeout(180)  # one real atmodeller compile
def test_empty_constraints_user_constant_solves_o2_only():
    """A real O2-only solve replaces a stale atmosphere: O2 at CALLIOPE's IW+2, every other
    species 0 in all 10 fields, C_kg_atm 0, and O_kg_total = O_kg_atm. The O2 column uses
    atmodeller's surface gravity G M / R^2, which differs from the row's gravity (9.81) by
    7e-4, so rel 1e-4 tells the two apart."""
    from proteus.outgas.atmodeller import calc_surface_pressures_atmodeller

    config = make_config(shift=2.0)
    hf_row = make_row(2200.0)
    hf_row.update({f'CO2_{f}': 1.0e10 * (i + 1) for i, f in enumerate(_FIELDS)})
    hf_row.update(O2_bar=2.227, C_kg_atm=8.76e15, P_surf=2.232)

    calc_surface_pressures_atmodeller({'output': '/tmp/test'}, config, hf_row)

    p_o2 = 10.0 ** _IW(2200.0, 2.0)
    g_planet = G * hf_row['M_planet'] / hf_row['R_int'] ** 2
    column = p_o2 * 1e5 * 4.0 * np.pi * hf_row['R_int'] ** 2 / g_planet
    assert hf_row['O2_bar'] == pytest.approx(p_o2, rel=1e-9)
    assert hf_row['P_surf'] == pytest.approx(hf_row['O2_bar'], rel=1e-12)
    assert hf_row['O2_vmr'] == pytest.approx(1.0, rel=1e-12)
    assert hf_row['O_kg_atm'] == pytest.approx(column, rel=1e-4)
    others = {f'{s}_{f}': hf_row[f'{s}_{f}'] for s in vol_list + noble_gases if s != 'O2'
              for f in _FIELDS}  # fmt: skip
    assert others == dict.fromkeys(others, 0.0)
    assert hf_row['C_kg_atm'] == 0.0
    assert hf_row['O_kg_total'] == pytest.approx(hf_row['O_kg_atm'], rel=1e-12)


def test_empty_constraints_from_o_budget_returns_an_empty_atmosphere():
    """Under from_O_budget with O also at or below the threshold no model is built, the
    atmosphere left from an earlier call is replaced by an empty one with its vmrs kept,
    and the derived IW offset and the O residual are undefined."""
    config = make_config('from_O_budget')
    hf_row = make_row(2200.0)
    hf_row.update({f'{s}_{f}': 1.0 for s in vol_list + noble_gases for f in _FIELDS})
    totals = {'H': 1e7, 'C': 2e7, 'N': 3e7, 'S': 4e7, 'O': 5e7,
              'He': -5.0, 'Ne': -3.0, 'Ar': -2.0, 'Kr': -1.0, 'Xe': -0.5}  # fmt: skip
    hf_row.update({f'{e}_kg_total': v for e, v in totals.items()})
    hf_row.update(
        O2_bar=2.227, O2_kg_atm=1.1e19, P_surf=2.232, fO2_shift_IW_derived=2.0, O_res=0.0
    )
    hf_row.update({f'{e}_kg_{r}': 7.0e18 for e in 'HCNOS' for r in ('atm', 'liquid')})
    model = FakeModel()
    run(config, hf_row, model)
    assert model.parameters == [] and model.solves == 0
    assert np.isnan(hf_row['fO2_shift_IW_derived'])
    assert np.isnan(hf_row['O_res'])
    columns = {f'{s}_{f}': hf_row[f'{s}_{f}'] for s in vol_list + noble_gases
               for f in _FIELDS if f != 'vmr'
               if not (s in noble_gases and f in ('kg_total', 'mol_total'))}  # fmt: skip
    assert columns == dict.fromkeys(columns, 0.0)
    vmrs = {s: hf_row[f'{s}_vmr'] for s in vol_list + noble_gases}
    assert vmrs == dict.fromkeys(vmrs, 1.0)
    assert {e: hf_row[f'{e}_kg_total'] for e in totals} == totals
    mol = {g: hf_row[f'{g}_mol_total'] for g in noble_gases}
    assert mol == pytest.approx(
        {g: totals[g] / eval_gas_mmw(g) for g in noble_gases}, rel=1e-12
    )
    reservoirs = {
        f'{e}_kg_{r}': hf_row[f'{e}_kg_{r}'] for e in 'HCNOS' for r in ('atm', 'liquid')
    }
    assert reservoirs == dict.fromkeys(reservoirs, 0.0)
    assert hf_row['P_surf'] == 0.0


def test_empty_from_o_budget_row_keeps_a_composition_agni_accepts(monkeypatch):
    """The empty from_O_budget return keeps the columns run_desiccated keeps (every vmr
    and atm_kg_per_mol), so the next AGNI call builds its composition without the
    zero-vmr raise (status 20) and goes to transparent mode on P_surf 0."""
    agni = pytest.importorskip('proteus.atmos_clim.agni')
    from proteus.outgas.common import EMPTY_ATMOSPHERE_KEPT_KEYS
    from proteus.utils.constants import gas_list

    hf_row = make_row(2200.0)
    vmr = {g: 0.0 for g in gas_list} | {'H2O': 0.6, 'CO2': 0.3, 'N2': 0.1}
    hf_row.update({f'{g}_vmr': v for g, v in vmr.items()}, atm_kg_per_mol=0.0251, P_surf=2.2)
    kept = {k: hf_row[k] for k in EMPTY_ATMOSPHERE_KEPT_KEYS}
    status = []
    monkeypatch.setattr(agni, 'UpdateStatusfile', lambda dirs, code: status.append(code))
    model = FakeModel()
    run(make_config('from_O_budget'), hf_row, model)
    assert model.parameters == []
    cfg = MagicMock()
    cfg.atmos_clim.agni.chemistry = 'none'
    try:
        composition = agni._construct_voldict(cfg, hf_row, {'output': '/tmp/test'})
    except ValueError as e:
        pytest.fail(f'AGNI refuses the empty from_O_budget row: {e}')
    assert sum(composition.values()) == pytest.approx(1.0, rel=1e-12)
    assert status == []
    assert {k: hf_row[k] for k in EMPTY_ATMOSPHERE_KEPT_KEYS} == kept
    assert hf_row['P_surf'] == 0.0


@pytest.mark.parametrize(
    'element,source',
    [(e, 'user_constant') for e in ('H', 'C', 'N', 'S', 'He', 'Xe')] + [('O', 'from_O_budget')],
)
@pytest.mark.parametrize('value', [float('nan'), float('inf'), float('-inf')])
def test_non_finite_element_total_raises_with_the_element_named(element, source, value):
    """A NaN or infinite total of a constrained element or a noble gas raises before any
    model is built: H, C, N, S, every noble gas, and O when it is a constraint."""
    hf_row = make_row(2200.0, H=1.2e22, S=1.9e21, O=1.0e20)
    hf_row[f'{element}_kg_total'] = value
    model = FakeModel()
    with pytest.raises(ValueError, match=f'{element}_kg_total is not finite'):
        run(make_config(source), hf_row, model)
    assert model.parameters == []


_TOTALS = st.sampled_from(
    [0.0, -1.0, _THRESH * (1 - 1e-12), _THRESH, _THRESH * (1 + 1e-12), 1e30]
)


@settings(max_examples=60, deadline=None)
@given(
    totals=st.fixed_dictionaries({e: _TOTALS for e in 'HCNS'}),
    noble=st.sampled_from(noble_gases),
    noble_mol=st.sampled_from([0.0, NOBLE_MOL_FLOOR * (1 - 1e-12), NOBLE_MOL_FLOOR * 1.001]),
    t_magma=st.sampled_from([500.0, 1200.0, 5000.0]),
    shift=st.floats(-10.0, 10.0),
)
def test_o2_only_network_exactly_when_no_budget_is_above_the_threshold(
    totals, noble, noble_mol, t_magma, shift
):
    """The network is O2 alone, with no mass constraint, exactly when no H, C, N or S
    total exceeds mass_thresh and no noble gas is above the mole floor; the O2 target is
    CALLIOPE's IW at the temperature clamped at T_floor plus the shift."""
    hf_row = make_row(t_magma, **totals, **{noble: noble_mol * eval_gas_mmw(noble)})
    _MODEL_CACHE.clear()  # the autouse fixture clears once per test, not per example
    model = FakeModel()
    p_spy, k_spy = run(make_config(shift=shift), hf_row, model)

    empty = max(totals.values()) <= _THRESH and noble_mol <= NOBLE_MOL_FLOOR
    kw = k_spy.call_args.kwargs
    T = max(t_magma, 1200.0)
    assert ([s.name for s in p_spy.call_args.args[0]] == ['O2_g']) == empty
    assert (kw['mass_constraints'] == {}) == empty
    target = float(np.log10(kw['activity_constraints']['O2_g'].activity))
    assert target == pytest.approx(_IW(T, shift), abs=1e-12)
    assert p_spy.call_args.kwargs['temperature'] == T
