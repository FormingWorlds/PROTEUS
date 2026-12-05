"""Tests for oxygen as a trace mass constraint under ``from_O_budget`` with atmodeller.

The data are the last row of a 1 Earth-mass run (``tests/data/escape/o_trace_case32``)
whose next escape step takes ``O_kg_total`` from 1.0165e16 kg to below
``outgas.mass_thresh`` (1e16 kg). With atmodeller and ``from_O_budget`` the volatile
O sets fO2, so the run goes on with O as a trace constraint: the escape floor
leaves O at its escape share, and escape is credited with every kilogram that left.

Related documentation:
- docs/How-to/testing.md: Running, writing, and marking tests; coverage and CI
- docs/Explanations/test_framework.md: Test tiers, physics invariants, and quality rules
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

DATA = Path(__file__).parents[1] / 'data' / 'escape' / 'o_trace_case32'

# Capped loss of the last step and its length, as the run logged them.
ESC_STEP_KG = 4.337e17
DT_YR = 0.169


@pytest.fixture(scope='module')
def case32():
    from proteus.config import read_config_object

    config = read_config_object(DATA / 'config.toml')
    row = json.loads((DATA / 'row.json').read_text())
    return config, row


@pytest.mark.physics_invariant
def test_escape_leaves_trace_oxygen_at_its_escape_share(case32):
    """The step takes O below mass_thresh; only the escape share of O leaves."""
    from proteus.escape.wrapper import calc_new_elements

    config, row = case32
    tgt = calc_new_elements(
        copy.deepcopy(row),
        DT_YR,
        config.escape.effective_reservoir,
        min_thresh=config.outgas.mass_thresh,
        esc_mass=ESC_STEP_KG,
        config=config,
    )
    old = row['O_kg_total']
    assert old == pytest.approx(1.0164544832123596e16, rel=1e-12)
    assert tgt['O'] < config.outgas.mass_thresh
    assert tgt['O'] == pytest.approx(9.201782685508326e15, rel=1e-6)
    assert old - tgt['O'] == pytest.approx(9.62762146615270e14, rel=1e-6)


@pytest.mark.physics_invariant
def test_escape_is_credited_with_all_oxygen_that_left(case32):
    """run_escape on the same row: the credit equals the drop of every element."""
    from proteus.escape.wrapper import run_escape
    from proteus.utils.constants import element_list

    config, row = case32
    config = copy.deepcopy(config)
    config.escape.module = 'dummy'
    config.escape.dummy.rate = row['esc_rate_total']
    hf = copy.deepcopy(row)
    before = {e: hf[f'{e}_kg_total'] for e in element_list}
    cum0 = hf['esc_kg_cumulative']

    run_escape(config, hf, dt=DT_YR)

    drop = sum(before[e] - hf[f'{e}_kg_total'] for e in element_list)
    assert hf['esc_step_kg'] == pytest.approx(ESC_STEP_KG, rel=1e-3)
    assert hf['O_kg_total'] == pytest.approx(9.2018e15, rel=1e-3)
    assert hf['esc_kg_cumulative'] - cum0 == pytest.approx(drop, rel=1e-9)
