"""Integration test: atmodeller solves a from_O_budget step with O as a trace constraint.

The data are the last rows of a 1 Earth-mass run (``tests/data/escape/o_trace_case32``)
and a 10 Earth-mass run (``o_trace_case106``), both atmodeller with ``from_O_budget``.
The 1 Earth-mass step takes O below ``outgas.mass_thresh``; the solve after it runs
with O as a mass constraint, and the derived fO2, the O residual and the surface
pressure stay continuous across the threshold. atmodeller 2.1.1 solves the 10 Earth-mass
row down to 3 kg of O and fails at 1.5 kg; the test solves it just above ``O_TRACE_MIN_KG``.

atmodeller is an optional dependency, so the module skips without it.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('atmodeller')

pytestmark = [pytest.mark.integration, pytest.mark.timeout(600)]

DATA = Path(__file__).parents[1] / 'data' / 'escape'


def _case(name):
    from proteus.config import read_config_object

    config = read_config_object(DATA / name / 'config.toml')
    return config, json.loads((DATA / name / 'row.json').read_text())


def _trace_solve(tmp_path, config, row):
    """Solve the row after the init stage; a trace stop here fails the test."""
    from proteus.outgas.common import OxygenTraceSpent
    from proteus.outgas.wrapper import run_outgassing

    try:
        run_outgassing({'output': str(tmp_path)}, config, row, initial=False)
    except OxygenTraceSpent as exc:
        pytest.fail(f'the solve stopped at {row["O_kg_total"]:.3e} kg O: {exc}')


@pytest.mark.physics_invariant
def test_the_step_below_mass_thresh_solves_with_trace_oxygen(tmp_path):
    """Escape takes O from 1.0165e16 to 9.2018e15 kg, its escape share; the solve after
    it returns, and dIW, O_res and P_surf stay continuous against a solve of the row before
    the step. P_surf follows the H loss of the step as on the 5 steps before it, where
    d ln P_surf / d ln H_total is 1.817-1.828."""
    from proteus.escape.wrapper import calc_new_elements
    from proteus.outgas.wrapper import run_outgassing

    config, row = _case('o_trace_case32')
    before = copy.deepcopy(row)
    run_outgassing({'output': str(tmp_path)}, config, before, initial=False)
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

    _trace_solve(tmp_path, config, row)

    assert row['O_kg_total'] == pytest.approx(tgt['O'], rel=1e-12)
    d_iw = row['fO2_shift_IW_derived'] - before['fO2_shift_IW_derived']
    assert -0.3 <= d_iw < 0.0
    assert abs(row['O_res']) / row['O_kg_total'] < 1e-4
    ratio = math.log(row['P_surf'] / before['P_surf']) / math.log(
        row['H_kg_total'] / before['H_kg_total']
    )  # before: the row solved again on this code, not its stored P_surf
    assert ratio == pytest.approx(1.82, abs=0.02)


@pytest.mark.physics_invariant
def test_the_ten_earth_mass_row_solves_just_above_the_trace_minimum(tmp_path):
    """At 1.01e6 kg O the 10 Earth-mass row solves, 5 decades above its first failure;
    dIW is about -62 (4 IW units per decade of O below 1e12 kg), and P_surf, set by H2,
    keeps the value of a solve of the row."""
    from proteus.outgas.common import O_TRACE_MIN_KG
    from proteus.outgas.wrapper import run_outgassing

    config, row = _case('o_trace_case106')
    control = copy.deepcopy(row)
    run_outgassing({'output': str(tmp_path)}, config, control, initial=False)
    row['O_kg_total'] = 1.01 * O_TRACE_MIN_KG

    _trace_solve(tmp_path, config, row)

    assert row['fO2_shift_IW_derived'] == pytest.approx(-62.04, abs=0.05)
    assert abs(row['O_res']) / row['O_kg_total'] < 1e-4
    assert row['P_surf'] == pytest.approx(control['P_surf'], rel=1e-3)


def _legend_clear_of_lines(fig, legend):
    """Assert that no line vertex of the figure lies inside the legend box."""
    box = legend.get_window_extent()
    for ax in fig.axes:
        for line in ax.get_lines():
            xy = ax.transData.transform(line.get_xydata())
            inside = (xy[:, 0] >= box.x0) & (xy[:, 0] <= box.x1)
            inside &= (xy[:, 1] >= box.y0) & (xy[:, 1] <= box.y1)
            assert not inside.any(), f'the legend covers {line.get_label()}'


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_trace_oxygen_in_the_melt_sets_the_fall_of_the_iw_offset(tmp_path, validation_plot):
    """Sieverts' law sets how fast dIW falls with trace O.

    The law H2O_peridotite_sossi23 is 647 fH2O^(1/2) ppmw, the H2O term of Sossi et al.
    (2023) Eq. 11. At fixed pH2, fH2O scales as fO2^(1/2), so melt O scales as fO2^(1/4).
    Gas O is CO over graphite (a_C = 1), which also scales as fO2^(1/2). With f_gas the gas
    share of O,
    d log10 fO2 / d log10 O = 1 / (0.5 f_gas + 0.25 (1 - f_gas)), and 4 in the trace
    limit. Central differences (O x 1.01^-1, x 1.01) on the case 32 row match the formula
    within 0.5 % at the row and at 1e14 kg, and 4 within 1e-3 at 1e11 kg. A solve that
    leaves dissolved O out gives 2; one that leaves the gas share out gives 4 at the row,
    19 % above the formula there.
    """
    from proteus.outgas.wrapper import run_outgassing

    config, row0 = _case('o_trace_case32')

    def solve(o_kg):
        row = copy.deepcopy(row0)
        row['O_kg_total'] = o_kg
        run_outgassing({'output': str(tmp_path)}, config, row, initial=False)
        return row

    def local(o_kg):
        lo, hi = solve(o_kg / 1.01), solve(o_kg * 1.01)
        rise = hi['fO2_shift_IW_derived'] - lo['fO2_shift_IW_derived']
        return rise / math.log10(1.01**2)

    def predicted(row):
        f_gas = row['O_kg_atm'] / row['O_kg_total']
        return 1.0 / (0.5 * f_gas + 0.25 * (1.0 - f_gas))

    o_row = row0['O_kg_total']
    curve = {o: solve(o) for o in (o_row, 1e15, 1e14, 1e12, 1e10, 1e8)}
    checks = {o: (local(o), predicted(curve[o])) for o in (o_row, 1e14)}
    for measured, pred in checks.values():
        assert measured == pytest.approx(pred, rel=5e-3)
    limit = local(1e11)
    assert limit == pytest.approx(4.0, abs=1e-3)
    assert checks[o_row][1] < 3.5  # the gas share matters at the row
    for row in curve.values():
        assert row['C_cd_activity'] == pytest.approx(1.0, abs=1e-9)

    logs = np.log10(list(curve))
    pred = [round(predicted(r), 3) for r in curve.values()]

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(logs, pred, '.-', label='Formula')
        ax.plot(logs, [4.0] * len(logs), '--', label='Limit 4')
        # Rounded to the drawing resolution; the asserts above hold the tolerances.
        x = [math.log10(o) for o in (o_row, 1e14, 1e11)]
        y = [round(v, 3) for v in (checks[o_row][0], checks[1e14][0], limit)]
        ax.plot(x, y, 's', mfc='none', label='Solve')
        ax.set_ylabel('IW drop per decade of O')
        ax.set_xlabel('log10 O budget [kg]')
        ax.set_ylim(3.2, 4.2)
        legend = ax.legend(loc='lower left')
        fig.tight_layout()
        fig.canvas.draw()
        _legend_clear_of_lines(fig, legend)
        return fig

    validation_plot(figure, 'outgas_trace_oxygen_sieverts')
