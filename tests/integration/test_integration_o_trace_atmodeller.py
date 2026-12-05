"""Integration test: atmodeller solves a from_O_budget step with O as a trace constraint.

The data are the last rows of a 1 Earth-mass run (``tests/data/escape/o_trace_case32``)
and a 10 Earth-mass run (``o_trace_case106``), both atmodeller with ``from_O_budget``.
The 1 Earth-mass step takes O below ``outgas.mass_thresh``; the solve after it runs
with O as a mass constraint, and the derived fO2, the O residual and the surface
pressure stay continuous across the threshold. The 10 Earth-mass row is the state where
atmodeller 1.0.2 first fails at low O (1e3 kg); it solves just above ``O_TRACE_MIN_KG``.

atmodeller is an optional dependency, so the module skips without it.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

pytest.importorskip('atmodeller')

pytestmark = [pytest.mark.integration, pytest.mark.timeout(600)]

DATA = Path(__file__).parents[1] / 'data' / 'escape'


def _case(name):
    from proteus.config import read_config_object

    config = read_config_object(DATA / name / 'config.toml')
    return config, json.loads((DATA / name / 'row.json').read_text())


@pytest.mark.physics_invariant
def test_the_step_below_mass_thresh_solves_with_trace_oxygen(tmp_path):
    """Escape takes O from 1.0165e16 to 9.2018e15 kg, its escape share; the solve after
    it returns, and dIW, O_res and P_surf stay continuous. P_surf follows the H loss of
    the step as on the 5 steps before it, where d ln P_surf / d ln H_total is 1.817-1.828."""
    from proteus.escape.wrapper import calc_new_elements
    from proteus.outgas.wrapper import run_outgassing

    config, row = _case('o_trace_case32')
    before = copy.deepcopy(row)
    parts = {}
    tgt = calc_new_elements(
        copy.deepcopy(row),
        0.169,
        config.escape.effective_reservoir,
        min_thresh=config.outgas.mass_thresh,
        esc_mass=4.337e17,
        config=config,
        parts=parts,
    )
    assert tgt['O'] == pytest.approx(9.201782685508326e15, rel=1e-6)
    assert parts['O'][0] == pytest.approx(9.62762146615270e14, rel=1e-6)
    assert parts['O'][1] == 0.0
    for e, m in tgt.items():
        row[f'{e}_kg_total'] = m

    run_outgassing({'output': str(tmp_path)}, config, row, initial=False)

    assert row['O_kg_total'] == pytest.approx(tgt['O'], rel=1e-12)
    d_iw = row['fO2_shift_IW_derived'] - before['fO2_shift_IW_derived']
    assert -0.3 <= d_iw < 0.0
    assert abs(row['O_res']) / row['O_kg_total'] < 1e-4
    ratio = math.log(row['P_surf'] / before['P_surf']) / math.log(
        row['H_kg_total'] / before['H_kg_total']
    )
    assert ratio == pytest.approx(1.82, abs=0.02)


@pytest.mark.physics_invariant
def test_the_ten_earth_mass_row_solves_just_above_the_trace_minimum(tmp_path):
    """At 1.01e6 kg O the 10 Earth-mass row solves (atmodeller 1.0.2 fails at 1e3 kg);
    dIW is about -62 (4 IW units per decade of O below 1e12 kg), and P_surf, set by H2,
    keeps the value of the row."""
    from proteus.outgas.common import O_TRACE_MIN_KG
    from proteus.outgas.wrapper import run_outgassing

    config, row = _case('o_trace_case106')
    p_surf = row['P_surf']
    row['O_kg_total'] = 1.01 * O_TRACE_MIN_KG

    run_outgassing({'output': str(tmp_path)}, config, row, initial=False)

    assert row['fO2_shift_IW_derived'] == pytest.approx(-62.04, abs=0.05)
    assert abs(row['O_res']) / row['O_kg_total'] < 1e-4
    assert row['P_surf'] == pytest.approx(p_surf, rel=1e-3)
