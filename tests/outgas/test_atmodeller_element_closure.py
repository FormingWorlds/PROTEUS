"""Element closure of an atmodeller step with elements on both sides of the mass threshold.

Module under test: ``proteus.outgas.atmodeller``, through ``run_outgassing`` and the closure
check of the main loop (``assert_mass_conservation``), with the model replaced by a fake solve.
Invariants: each element total equals its gas, melt, solid and condensed mass; an element that
the solve leaves out is in the melt, at every melt fraction; an unexplained loss of every
volatile, which leaves an empty atmosphere, stops at the check.

Related documentation:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
- docs/Explanations/outgas.md: Where an element below the mass threshold is booked
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from calliope.oxygen_fugacity import OxygenFugacity
from helpers import PROTEUS_ROOT

from proteus import Proteus
from proteus.config import read_config_object
from proteus.interior_chem.redox import IW_BUFFER
from proteus.outgas.common import RETURN_FACTOR
from proteus.outgas.trapping import derived_total_elements, trapping_active
from proteus.outgas.wrapper import check_desiccation, run_outgassing_and_vapourisation
from proteus.utils.constants import noble_gases, vol_element_list
from proteus.utils.coupler import ZeroHelpfileRow, assert_mass_conservation

atmodeller = pytest.importorskip('atmodeller')
pytest.importorskip('hypothesis')

from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.outgas.atmodeller import _ATMODELLER_NAME, _MODEL_CACHE  # noqa: E402
from tests.outgas._atmodeller_fake import _GASES, FakeModel, solved  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

THRESH_KG = 1.0e16  # outgas.mass_thresh, which applies with the escape stop at 3 bar
RETURN_KG = RETURN_FACTOR * THRESH_KG  # for an element that the last solve left out
T_MAGMA = 2200.0  # K
_OWN_GAS = {'H': 'H2', 'C': 'CO', 'N': 'N2', 'S': 'S2', 'O': 'O2'}  # CO also holds O


def _config(source='user_constant', escape='none', rate=0.0, hold=False):
    """Config with atmodeller, front trapping and an escape rate [kg s-1]."""
    config = read_config_object(PROTEUS_ROOT / 'input' / 'dummy.toml')
    config.outgas.module = 'atmodeller'
    config.outgas.trap_mode = 'front'
    config.outgas.mass_thresh = THRESH_KG
    config.outgas.fO2_shift_IW = 0.0
    config.outgas.prevent_desaturation = hold
    config.outgas.atmodeller.include_condensates = True
    config.planet.fO2_source = source
    config.planet.elements.O_mode = 'kg'
    config.params.stop.escape.p_stop = 3.0
    config.escape.module = None if escape == 'none' else escape
    config.escape.reservoir = 'outgas'
    config.escape.dummy.rate = rate
    return config


def _row(seen, trapped, held=0.0, phi=0.7, there='HCNSO'):
    """Row whose solve sees ``seen`` [kg], beside trapped and held condensed mass [kg]. The
    last solve held the elements ``there``."""
    row = ZeroHelpfileRow()
    row.update(Time=10.0, T_magma=T_MAGMA, Phi_global=phi, M_mantle=4e24, M_core=2e24)
    row.update(M_int=6e24, M_planet=6.01e24, R_int=6.3e6, gravity=10.0, P_surf=200.0)
    for e, kg in seen.items():
        solid = 0.0 if e in noble_gases else trapped
        cd = held if e == 'C' else 0.0
        row[f'{e}_kg_atm'] = kg
        row[f'{e}_kg_solid'] = row[f'{e}_kg_trapped'] = solid
        row[f'{e}_kg_total'] = kg + solid + cd
    row.update(C_kg_condensed=held, C_cd_kg=held, fO2_shift_IW_derived=0.0)
    row['M_atm'] = sum(kg for e, kg in seen.items() if e in there or e in noble_gases)
    row.update({f'{_OWN_GAS[e]}_bar': 1.0 for e in there})
    return row


def _shares(element, phi):
    """Shares of a solved element in the gas, the melt and graphite."""
    melt, graphite = 0.3 if phi > 0.0 else 0.0, 0.2 if element == 'C' else 0.0
    return {'gas': 1.0 - melt - graphite, 'silicate_melt': melt, 'C_cd': graphite}


def _split_solve(mass, phi):
    """A solve that divides the element masses [kg] by ``_shares`` between its phases."""
    log10_fO2 = OxygenFugacity(IW_BUFFER)(T_MAGMA, 0.0)
    noble = {g: mass[g] for g in noble_gases if g in mass}
    gas = {_ATMODELLER_NAME.get(s, s): (0.0, noble.get(s, 0.0)) for s in _GASES}
    gas['O2'] = (10.0**log10_fO2, 0.0)
    output = solved(gas, melt={}, cd={'C': (1.0, 0.0)})
    for phase in ('gas', 'silicate_melt', 'C_cd'):
        output.data[phase]['elements']['mass'] = {
            e: np.full((1, 1), _shares(e, phi)[phase] * kg)
            for e, kg in mass.items()
            if e not in noble
        }
    return FakeModel(output)


def _outgas(config, row, mass):
    """Run the outgassing step on a solve of ``mass`` [kg], then the check of the main loop.

    The wrapper must give the solve these masses, except O that the fO2 sets."""
    _MODEL_CACHE.clear()  # one model per call: a property test draws many in one test
    model = _split_solve(mass, row['Phi_global'])
    with (
        patch('atmodeller.EquilibriumModel', new=model),
        patch('atmodeller.Parameters', side_effect=atmodeller.Parameters) as spy,
    ):
        run_outgassing_and_vapourisation({}, config, row, False)
    if model.solves:
        free = {'O'} if config.planet.fO2_source == 'user_constant' else set()
        assert spy.call_args.kwargs['mass_constraints'] == pytest.approx(
            {e: kg for e, kg in mass.items() if e not in free}, rel=1e-12
        )
    assert_mass_conservation(
        row,
        check_element_closure=trapping_active(config),
        derived_elements=derived_total_elements(config),
        closure_rtol=config.outgas.solver_rtol,
    )
    return model


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('escape', 'rate', 'returned'),
    [('dummy', 0.0, 0.0), ('none', 0.0, 0.0), ('dummy', 1.0e5, 1.0e15)],
    ids=['escape rate 0', 'escape off', 'step after a remelt'],
)
def test_nitrogen_below_the_threshold_beside_trapped_nitrogen_closes(escape, rate, returned):
    """9e15 kg of N in the gas and 2e15 kg in the solid pass a step on which the escape floor
    is off: the solve leaves N out, and its reachable mass is then in the melt."""
    config = _config(escape=escape, rate=rate)
    row = _row({'H': 1e21, 'N': 9e15}, trapped=0.0)
    row.update(N_kg_solid=2e15, N_kg_trapped=2e15, N_kg_total=1.1e16, trap_kg_returned=returned)
    runner = object.__new__(Proteus)
    vars(runner).update(
        config=config, hf_row=row, loops={'total': 100, 'init_loops': 2}, crystallized=False,
        desiccated=False, lid_sealed=False, directories={}, atmos_o=None,
        interior_o=SimpleNamespace(dt=1.0), escape_energy_warned=False,
    )  # fmt: skip
    runner._run_escape_step()
    left = row['N_kg_total'] - 2e15
    assert left == pytest.approx(9e15, rel=1e-3)  # the floor did not empty it
    _outgas(config, row, {'H': row['H_kg_total'], 'O': 2e21})
    assert row['N_kg_liquid'] == pytest.approx(left, rel=1e-12)
    assert row['N_kg_atm'] == row['N2_kg_liquid'] == 0.0
    assert row['H_kg_liquid'] == pytest.approx(0.3 * row['H_kg_total'], rel=1e-12)
    # The fO2 sets the O of the solve: it has no constraint, but it is not left out.
    assert row['O_kg_liquid'] == pytest.approx(0.3 * 2e21, rel=1e-12)


@pytest.mark.physics_invariant
def test_a_carbon_total_a_round_off_below_its_held_graphite_books_no_melt():
    """Held graphite of 4 kg more than the C total leaves a melt of 0 kg, not of -4 kg."""
    config, held = _config(hold=True), 2e16
    row = _row({'H': 1e21, 'C': 0.0}, trapped=0.0, held=held)
    row['C_kg_total'] = total = held - 4.0  # the float spacing at 2e16
    _outgas(config, row, {'H': 1e21})
    assert row['C_kg_liquid'] == row['C_kg_atm'] == 0.0
    assert row['C_kg_condensed'] == held and row['C_kg_total'] == total


@pytest.mark.physics_invariant
def test_an_unexplained_loss_of_every_volatile_stops_at_the_closure_check():
    """9e15 kg of O is left of 1e21 kg, and escape explains none of the loss: the desiccation
    check refuses, no solve runs, and the O without a reservoir stops the run."""
    config = _config('from_O_budget')
    row = _row({'O': 9e15}, trapped=0.0)
    row['M_vol_initial'] = 1e21
    assert not check_desiccation(config, row)
    with pytest.raises(RuntimeError, match='reservoir closure failed for O'):
        _outgas(config, row, {})
    assert row['outgas_called'] == row['P_surf'] == 0.0


_SEEN = st.one_of(
    st.sampled_from([0.0, THRESH_KG * (1 - 1e-6), THRESH_KG, THRESH_KG * (1 + 1e-6)]),
    st.sampled_from([RETURN_KG * (1 - 1e-6), RETURN_KG * (1 + 1e-6)]),
    st.floats(min_value=1.0e7, max_value=1.0e21),
)


@pytest.mark.physics_invariant
@settings(max_examples=150, deadline=None)
@example(  # 3e16 kg of trapped mass rounds the H that the solve sees to the threshold itself
    drawn=dict.fromkeys('CNSO', 0.0) | {'H': THRESH_KG + 2.0},
    he=0.0, trapped=3.0e16, held=0.0, phi=0.4, source='user_constant', there=set('HO'),
)  # fmt: skip
@example(  # H between the 2 thresholds comes to an atmosphere of a little He
    drawn=dict.fromkeys('CNS', 0.0) | {'H': THRESH_KG * 1.01, 'O': 2.0e15},
    he=1.0e12, trapped=0.0, held=0.0, phi=0.4, source='from_O_budget', there=set(),
)  # fmt: skip
@given(
    drawn=st.fixed_dictionaries({e: _SEEN for e in 'HCNSO'}),
    he=st.sampled_from([0.0, 1.0e12]),
    trapped=st.sampled_from([0.0, 5.0e15, 3.0e16]),
    held=st.sampled_from([0.0, 2.0e16]),
    phi=st.sampled_from([0.0, 0.4, 1.0]),
    source=st.sampled_from(['user_constant', 'from_O_budget']),
    there=st.sets(st.sampled_from('HCNSO')),
)
def test_every_element_closes_on_both_sides_of_the_threshold(
    drawn, he, trapped, held, phi, source, there
):
    """Every total is gas plus melt plus solid plus condensed mass. An element that the solve
    sees at or below its threshold, the higher one if the last solve left it out beside an
    atmosphere above the threshold, is in the melt, also at a melt fraction of 0; one above it is
    where the solve puts it. O below it is solved beside H, C, N or S."""
    budget = source == 'from_O_budget'
    config = _config(source, hold=held > 0.0)
    row = _row(drawn | {'He': he}, trapped, held, phi, there)
    totals = {e: row[f'{e}_kg_total'] for e in (*vol_element_list, *noble_gases)}
    # What the solve sees of each total, with its round-off.
    seen = {e: totals[e] - (held if e == 'C' else 0.0) - trapped for e in 'HCNSO'}
    there = there | ({'O'} if 'C' in there else set())
    thin = row['M_atm'] <= THRESH_KG
    least = {e: THRESH_KG if thin or e in there else RETURN_KG for e in seen}
    mass = {e: kg for e, kg in seen.items() if e != 'O' and kg > least[e]}
    if budget and seen['O'] > (1.0e6 if mass else least['O']):
        mass['O'] = seen['O']
    if budget and 'O' not in mass and (mass or not he):
        return  # the run stops: no oxygen for the oxygen law, or an unexplained loss
    model = _outgas(config, row, mass | ({'He': he} if he else {}))
    assert model.solves == (bool(mass) or not budget)
    for e in vol_element_list:
        if e == 'O' and not budget:
            continue  # derived from the fO2, not a budget
        assert row[f'{e}_kg_total'] == totals[e]
        parts = [row[f'{e}_kg_{r}'] for r in ('atm', 'liquid', 'solid', 'condensed')]
        assert sum(parts) == pytest.approx(totals[e], rel=1e-9, abs=1.0)
        gas, melt, _ = _shares(e, phi).values() if e in mass else (0.0, 1.0, 0.0)
        assert parts[:2] == pytest.approx([gas * seen[e], melt * seen[e]], rel=1e-9)
    assert row['He_kg_atm'] + row['He_kg_liquid'] == totals['He'] == he
