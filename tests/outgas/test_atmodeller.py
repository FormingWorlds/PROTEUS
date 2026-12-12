"""Tests for the helpfile columns the atmodeller wrapper writes.

Module under test: ``proteus.outgas.atmodeller``. The model is the
:class:`FakeModel` of ``_atmodeller_fake``, whose output has the layout of
atmodeller 2.1.1 ``Output.to_dict``. The wrapper reads the per-species columns
from the species tables and the per-element reservoirs (``{e}_kg_atm``,
``_kg_liquid``, ``_kg_condensed``) from atmodeller's element tables, so the
element split closes against the constraint of the solve; escape then debits a
live atmospheric reservoir.

See ``docs/How-to/testing.md``, ``docs/Explanations/test_framework.md``.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from calliope.oxygen_fugacity import OxygenFugacity

from proteus.escape.wrapper import calc_new_elements
from proteus.interior_chem.redox import IW_BUFFER
from proteus.utils.constants import (
    condensate_conductivity,
    condensate_density,
    condensate_names,
    gas_list,
    noble_gases,
    secs_per_year,
    vol_element_list,
    vol_list,
)
from proteus.utils.helper import eval_gas_mmw
from tests.outgas._atmodeller_fake import (
    FIELDS,
    FakeModel,
    element_totals,
    make_config,
    make_row,
    molar_mass,
    run,
    solved,
)

pytest.importorskip('hypothesis')
from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

_IW = OxygenFugacity(IW_BUFFER)
_T = 2200.0


def _o2(shift: float = 0.0, kg: float = 1.0e10) -> tuple[float, float]:
    """O2 partial pressure [bar] at CALLIOPE's IW + shift at _T, and its mass [kg]."""
    return 10.0 ** _IW(_T, shift), kg


@pytest.fixture
def atm():
    """Skip without atmodeller; the wrapper builds real species and parameters."""
    return pytest.importorskip('atmodeller')


# Gas species of each redox scenario: (partial pressure [bar], gas [kg], dissolved [kg]).
# Sulfur dioxide is keyed 'O2S' by atmodeller (Hill formula), the name the wrapper maps.
_SCENARIOS = {
    'reducing_IWm2': (
        -2.0,
        {'H2': (30, 7.2e21, 4.8e21), 'S2': (2, 1.2e21, 7.7e20), 'H2O': (1, 2e20, 1e20)},
    ),
    'mid_IW0': (
        0.0,
        {'H2O': (20, 3.2e22, 2.2e22), 'H2': (10, 3.6e21, 2.4e21), 'O2S': (1, 1.4e21, 9e20)},
    ),
    'oxidising_IWp4': (
        4.0,
        {'H2O': (40, 6.4e22, 4.3e22), 'O2S': (3, 2.3e21, 1.5e21), 'H2': (1, 1e19, 0)},
    ),
}


@pytest.mark.physics_invariant
@pytest.mark.parametrize('scenario', sorted(_SCENARIOS))
def test_element_split_closes_and_reads_hill_named_species(atm, scenario):
    """The element reservoirs close against the budgets; each species keeps its own masses.

    The H and S budgets are the element totals of the output. A species the wrapper did
    not read (for example SO2 under a stale 'SO2' key) breaks the surface pressure check,
    and a gas/melt swap of one species shows in its per-species columns.
    """
    shift, major = _SCENARIOS[scenario]
    species = {'H2O': (1e-3, 1e15, 0), 'H2': (1e-3, 1e15, 0), 'S2': (1e-3, 1e15, 0)}
    species |= {'O2S': (1e-3, 1e15, 0), 'H2S': (1e-3, 1e15, 0)} | major
    gas = {s: (p, g) for s, (p, g, _) in species.items()} | {'O2': _o2(shift)}
    out = solved(
        gas, melt={s: d for s, (_, _, d) in species.items() if s in ('H2O', 'H2', 'S2')}
    )
    totals = element_totals(out)
    config = make_config(shift=shift)
    config.outgas.atmodeller.solubility_H2 = 'H2_basalt_hirschmann12'
    config.outgas.atmodeller.solubility_S2 = 'S2_sulfide_basalt_boulliung23'
    row = make_row(_T, H=totals['H'], S=totals['S'])
    run(config, row, FakeModel(out))
    for el in ('H', 'S'):
        assert row[f'{el}_kg_atm'] + row[f'{el}_kg_liquid'] == pytest.approx(
            totals[el], rel=1e-12
        )
    assert row['O_kg_total'] == pytest.approx(totals['O'], rel=1e-12)
    for s, (p, g, d) in species.items():
        name = {'O2S': 'SO2'}.get(s, s)
        liquid = d if s in ('H2O', 'H2', 'S2') else 0.0  # SO2 and H2S have no solubility law
        assert (row[f'{name}_bar'], row[f'{name}_kg_atm'], row[f'{name}_kg_liquid']) == (
            p,
            g,
            liquid,
        )
    if 'O2S' in major:
        assert row['SO2_kg_atm'] > 1e20


@pytest.mark.physics_invariant
def test_escape_debits_the_element_atmosphere_the_solve_writes(atm):
    """Escape under reservoir 'outgas' debits H by its share of the atmosphere the wrapper wrote."""
    gas = {
        'H2O': (40.0, 2.0e21),
        'H2': (4.0, 1.0e19),
        'CO2': (5.0, 1.0e20),
        'CO': (1.0, 1.0e19),
    }
    gas |= {'CH4': (1e-3, 1.0e15), 'O2': _o2()}
    out = solved(gas, melt={'H2O': 2.0e21})
    totals = element_totals(out)
    row = make_row(_T, H=totals['H'], C=totals['C'])
    run(make_config(shift=0.0), row, FakeModel(out))
    row['esc_rate_total'] = 3.0e12  # kg/s
    atm_kg = sum(row[f'{e}_kg_atm'] for e in ('H', 'O', 'C'))
    expected = totals['H'] - 3.0e12 * secs_per_year * row['H_kg_atm'] / atm_kg
    tgt = calc_new_elements(row, dt=1.0, reservoir='outgas')
    assert totals['H'] - tgt['H'] > 0.01 * totals['H']
    assert tgt['H'] == pytest.approx(expected, rel=1e-9)


@pytest.mark.physics_invariant
def test_an_o2_atmosphere_keeps_a_live_oxygen_budget(atm):
    """With no H, C, N or S budget the O2-only solve writes its O to O_kg_atm, which escape debits."""
    out = solved({'O2': _o2(4.0, 9.0e21)})
    row = make_row(_T)
    run(make_config(shift=4.0), row, FakeModel(out))
    assert row['O_kg_atm'] == pytest.approx(9.0e21, rel=1e-12)
    assert row['O_kg_total'] == pytest.approx(9.0e21, rel=1e-12)
    row['esc_rate_total'] = 1.0e3
    tgt = calc_new_elements(row, dt=1.0, reservoir='outgas')
    assert 9.0e21 - tgt['O'] == pytest.approx(1.0e3 * secs_per_year, rel=1e-4)


@pytest.mark.physics_invariant
def test_condensed_carbon_enters_the_condensed_reservoir_and_closes(atm, caplog):
    """Graphite carbon goes to C_kg_condensed (not the mantle) and C closes; the log names it."""
    gas = {'CO2': (20.0, 0.3 * 5.0e21 / (12.011 / 44.009)), 'CO': (1.0, 1.0e10), 'O2': _o2()}
    out = solved(gas, cd={'C': (1.0, 0.7 * 5.0e21)})
    totals = element_totals(out)
    row = make_row(_T, C=totals['C'])
    with caplog.at_level(logging.INFO, logger='fwl.proteus.outgas.atmodeller'):
        run(make_config(shift=0.0, condensates=True), row, FakeModel(out))
    assert row['C_kg_condensed'] == 0.7 * 5.0e21
    assert row['C_kg_solid'] == 0.0
    split = sum(row[f'C_kg_{r}'] for r in ('atm', 'liquid', 'solid', 'condensed'))
    assert split == pytest.approx(totals['C'], rel=1e-12)
    assert (row['C_cd_activity'], row['C_cd_kg']) == (1.0, 0.7 * 5.0e21)
    assert 'Condensate C: activity=1.000, condensed mass=3.50e+21 kg' in caplog.text


def test_condensate_tables_hold_every_atmodeller_condensate_of_the_outgassing_elements(atm):
    """PROTEUS lists exactly atmodeller's condensed formulas of the volatile elements and noble gases."""
    from atmodeller.database import Database

    allowed = (*vol_element_list, *noble_gases)
    every = Database.default().end_members()
    condensed = {f for f, ems in every.items() if set(ems) - {'gas'}}
    reachable = {
        f for f, ems in Database.default().end_members(allowed).items() if set(ems) - {'gas'}
    }
    assert len(condensed) > len(reachable)  # rock-forming condensates are left out
    assert reachable == set(condensate_density)
    assert set(condensate_names) == set(condensate_conductivity) == set(condensate_density)


def test_condensates_join_when_their_elements_have_budgets(atm):
    """With H and C budgets graphite and water join; sulfur and sulfuric acid need S."""
    gas = {
        'H2O': (40.0, 2.0e20),
        'H2': (4.0, 1.0e19),
        'CO2': (5.0, 1.0e20),
        'CO': (1.0, 1.0e19),
        'CH4': (1e-3, 1.0e15),
        'O2': _o2(),
    }
    out = solved(gas, melt={'H2O': 5.0e19}, cd={'C': (0.1, 1.0), 'H2O': (1e-9, 1.0)})
    totals = element_totals(out)
    p_spy, k_spy = run(
        make_config(shift=0.0, condensates=True),
        make_row(_T, H=totals['H'], C=totals['C']),
        FakeModel(out),
    )
    assert [c.name for c in p_spy.call_args.kwargs['condensates']] == ['C_cd', 'H2O_cd']
    assert set(k_spy.call_args.kwargs['mass_constraints']) == {'H', 'C'}


@pytest.mark.parametrize('source', ['from_O_budget', 'user_constant'])
def test_no_budget_left_resets_every_condensate_column_to_zero(atm, source):
    """With no budget above the threshold every condensate column reads 0, from stale values.

    Under from_O_budget no solve runs in the init stage (after it the run stops); under
    user_constant the O2-only network has no condensate.
    """
    row = make_row(_T)
    stale = [f'{c}_cd_{q}' for c in condensate_density for q in ('activity', 'kg')]
    stale += [f'{e}_kg_condensed' for e in vol_element_list]
    row.update(dict.fromkeys(stale, 1.0e20))
    model = FakeModel(solved({'O2': _o2()}))
    config = make_config(source, shift=0.0, condensates=True)
    p_spy, _ = run(config, row, model, initial=source == 'from_O_budget')
    assert [row[k] for k in stale] == [0.0] * len(stale)
    if source == 'from_O_budget':
        assert model.solves == 0
    else:
        assert p_spy.call_args.kwargs['condensates'] == ()


@pytest.mark.physics_invariant
def test_condensed_columns_present_and_zero_when_condensates_disabled(atm):
    """Every volatile element has a condensed column, 0 without condensates (stale values reset)."""
    from proteus.utils.coupler import GetHelpfileKeys

    assert {f'{e}_kg_condensed' for e in vol_element_list} <= set(GetHelpfileKeys())
    out = solved({'CO2': (20.0, 1.0e21), 'CO': (1.0, 1.0e19), 'O2': _o2()})
    row = make_row(_T, C=element_totals(out)['C'])
    row.update({f'{e}_kg_condensed': 1.0e20 for e in vol_element_list})
    run(make_config(shift=0.0), row, FakeModel(out))
    assert [row[f'{e}_kg_condensed'] for e in vol_element_list] == [0.0] * len(vol_element_list)
    split = sum(row[f'C_kg_{r}'] for r in ('atm', 'liquid', 'solid', 'condensed'))
    assert split == pytest.approx(row['C_kg_total'], rel=1e-12)


@pytest.mark.physics_invariant
def test_mol_columns_written_across_solve_noble_and_excluded_species(atm):
    """Mole columns: from atmodeller for a solved species, from kg_total for a noble below the floor.

    H2O moles are the output's number_moles; Ar (solved) keeps its escape-owned kg_total
    with the matching mol_total; He below the floor is booked in the gas, its atmosphere moles
    the mol_total of its kg_total; NH3 outside the solve reports 0 everywhere.
    """
    gas = {'H2O': (40.0, 4.0e20), 'H2': (4.0, 1.0e19), 'Ar': (1e-3, 4.0e15), 'O2': _o2()}
    out = solved(gas, melt={'H2O': 1.0e20, 'Ar': 1.0e15})
    totals = element_totals(out)
    row = make_row(_T, H=totals['H'], Ar=totals['Ar'], He=1.0)
    row['NH3_mol_atm'] = row['NH3_kg_atm'] = 3.0e18
    run(make_config(shift=0.0), row, FakeModel(out))
    assert row['H2O_mol_atm'] == pytest.approx(4.0e20 / molar_mass('H2O'), rel=1e-12)
    assert row['H2O_mol_liquid'] == pytest.approx(1.0e20 / molar_mass('H2O'), rel=1e-12)
    assert row['H2O_mol_total'] == row['H2O_mol_atm'] + row['H2O_mol_liquid']
    assert row['H2O_mol_solid'] == 0.0
    assert row['Ar_kg_total'] == totals['Ar']
    assert row['Ar_mol_total'] == pytest.approx(totals['Ar'] / eval_gas_mmw('Ar'), rel=1e-12)
    assert (row['He_kg_atm'], row['He_mol_liquid'], row['He_kg_total']) == (1.0, 0.0, 1.0)
    assert row['He_mol_atm'] == row['He_mol_total']
    assert row['He_mol_total'] == pytest.approx(1.0 / eval_gas_mmw('He'), rel=1e-12)
    assert [row[f'NH3_{c}'] for c in ('kg_atm', 'mol_atm', 'mol_liquid', 'mol_total')] == [
        0.0
    ] * 4


@pytest.mark.physics_invariant
@pytest.mark.parametrize('elements', [('H', 'S'), ('S',), ('H',)])
def test_a_species_that_leaves_the_solve_reports_zero_in_every_field(atm, elements):
    """Each species outside this solve reports 0 in every field; a noble gas below the floor
    keeps its total and is booked in the gas.

    The vmrs sum to 1 and the partial pressures to P_surf.
    """
    gas = {'O2': _o2()}
    if 'H' in elements:
        gas |= {'H2O': (40.0, 2.0e20), 'H2': (4.0, 1.0e19)}
    if 'S' in elements:
        gas |= {'S2': (1.0, 1.0e19), 'O2S': (2.0, 4.0e19)}
    if len(elements) == 2:
        gas |= {'H2S': (0.5, 1.0e18)}
    out = solved(gas)
    totals = element_totals(out)
    row = make_row(_T, **{el: totals[el] for el in elements})
    solved_names = {{'O2S': 'SO2'}.get(s, s) for s in gas}
    carried = [s for s in vol_list + noble_gases if s not in solved_names]
    for k, sp in enumerate(carried):
        fields = [f for f in FIELDS if sp not in noble_gases or 'total' not in f]
        row.update({f'{sp}_{f}': 1.0e10 * (10 * k + i + 1) for i, f in enumerate(fields)})
    row |= {f'{g}_kg_total': 1.0 for g in noble_gases}  # below the mole floor
    run(make_config(shift=0.0), row, FakeModel(out))
    stale = {
        f'{sp}_{f}': row[f'{sp}_{f}']
        for sp in carried
        for f in FIELDS
        if not (
            sp in noble_gases
            and f in ('kg_total', 'mol_total', 'kg_atm', 'mol_atm', 'bar', 'vmr')
        )
    }
    assert stale == dict.fromkeys(stale, 0.0)
    assert {row[f'{g}_{c}'] for g in noble_gases for c in ('kg_total', 'kg_atm')} == {1.0}
    assert all(row[f'{g}_mol_atm'] == row[f'{g}_mol_total'] > 0.0 for g in noble_gases)
    assert all(0.0 < row[f'{g}_bar'] < 1e-12 * row['P_surf'] for g in noble_gases)
    assert sum(row[f'{s}_vmr'] for s in gas_list) == pytest.approx(1.0, rel=1e-12)
    assert sum(row.get(f'{s}_bar', 0.0) for s in gas_list) == pytest.approx(
        row['P_surf'], rel=1e-12
    )


_VALUES = st.one_of(
    st.sampled_from(['atmodeller', 'calliope', 'dummy', 'from_O_budget', 'user_constant']),
    st.sampled_from(['Atmodeller', 'from_O_budget ', '']),
    st.text(max_size=20),
    st.none(),
    st.booleans(),
    st.floats(allow_nan=True),
)


def _cfg(module, source, mass_thresh=1e16):
    return SimpleNamespace(
        outgas=SimpleNamespace(module=module, mass_thresh=mass_thresh),
        planet=SimpleNamespace(fO2_source=source),
    )


@settings(max_examples=100, deadline=None, derandomize=True)
@given(
    initial=st.booleans(),
    source=_VALUES,
    thresh=st.sampled_from([1e16, 1e6, 1e5, 1.0]),
)
@example(initial=False, source='from_O_budget', thresh=1e16)
@example(initial=True, source='from_O_budget', thresh=1e16)
@example(initial=False, source='from_O_budget', thresh=1e5)
def test_o_enters_the_solve_above_its_threshold(initial, source, thresh):
    """The O threshold is min(mass_thresh, O_TRACE_MIN_KG) after the init stage under the
    trace rule and mass_thresh otherwise; H keeps mass_thresh."""
    from proteus.outgas.atmodeller import element_mass_threshold
    from proteus.outgas.common import O_TRACE_MIN_KG

    trace = source == 'from_O_budget' and not initial
    cfg = _cfg('atmodeller', source, mass_thresh=thresh)
    o_min = min(thresh, O_TRACE_MIN_KG) if trace else thresh
    assert element_mass_threshold(cfg, 'O', initial=initial) == o_min
    assert element_mass_threshold(cfg, 'H', initial=initial) == thresh
