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

import contextlib
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip('hypothesis')
from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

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

    config, row = case32
    tgt = _step(config, row)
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


# Totals of the same step when the escape floor applies to O, which it then empties.
MAIN_TOTALS = {
    'H': 1.6632087943171635e19,
    'O': 0.0,
    'C': 3.7161112451953734e20,
    'N': 4.017683228161328e20,
    'S': 4.017683333926169e20,
}
_VALUES = st.one_of(
    st.sampled_from(['atmodeller', 'calliope', 'dummy', 'from_O_budget', 'user_constant']),
    st.sampled_from(['Atmodeller', 'from_O_budget ', '']),
    st.text(max_size=20),
    st.none(),
    st.booleans(),
    st.floats(allow_nan=True),
)
_MASSES = st.one_of(
    st.floats(min_value=0.0, max_value=2e16),
    st.sampled_from([1e6, 1e16, math.nan, math.inf, -math.inf, -1.0, 0.0]),
)


def _cfg(module, source, mass_thresh=1e16):
    return SimpleNamespace(
        outgas=SimpleNamespace(module=module, mass_thresh=mass_thresh),
        planet=SimpleNamespace(fO2_source=source),
    )


def _step(config, row, *, parts=None):
    from proteus.escape.wrapper import calc_new_elements

    return calc_new_elements(
        copy.deepcopy(row),
        DT_YR,
        config.escape.effective_reservoir,
        min_thresh=config.outgas.mass_thresh,
        esc_mass=ESC_STEP_KG,
        config=config,
        parts=parts,
    )


@settings(max_examples=300, deadline=None, derandomize=True)
@given(module=_VALUES, source=_VALUES)
@example(module='atmodeller', source='from_O_budget')
@example(module='calliope', source='from_O_budget')
@example(module='atmodeller', source='user_constant')
def test_the_trace_rule_holds_only_for_atmodeller_with_the_o_budget(module, source):
    """The predicate is a bool, true only for (atmodeller, from_O_budget), for any value."""
    from proteus.outgas.common import o_is_trace_constraint

    got = o_is_trace_constraint(_cfg(module, source))
    assert type(got) is bool
    assert got == (module == 'atmodeller' and source == 'from_O_budget')


@settings(max_examples=300, deadline=None, derandomize=True)
@given(
    o_kg=_MASSES,
    initial=st.booleans(),
    source=_VALUES,
    thresh=st.sampled_from([1e16, 1e6, 1e5, 1.0]),
)
@example(o_kg=1e6, initial=False, source='from_O_budget', thresh=1e16)
@example(o_kg=1e16, initial=False, source='from_O_budget', thresh=1e16)
@example(o_kg=5e15, initial=True, source='from_O_budget', thresh=1e16)
@example(o_kg=5e5, initial=False, source='from_O_budget', thresh=1e5)
def test_o_enters_the_solve_above_its_threshold(o_kg, initial, source, thresh):
    """O is a mass constraint above min(mass_thresh, O_TRACE_MIN_KG) after the init stage
    under the trace rule and above mass_thresh otherwise; a NaN never enters, and H keeps
    mass_thresh."""
    from proteus.outgas.atmodeller import element_mass_constraints
    from proteus.outgas.common import O_TRACE_MIN_KG

    trace = source == 'from_O_budget' and not initial
    row = {'O_kg_total': o_kg, 'H_kg_total': o_kg}
    cfg = _cfg('atmodeller', source, mass_thresh=thresh)
    got = element_mass_constraints(cfg, row, 'OH', initial=initial)
    finite_above = not math.isnan(o_kg)
    o_min = min(thresh, O_TRACE_MIN_KG) if trace else thresh
    assert ('O' in got) == (finite_above and o_kg > o_min)
    assert ('H' in got) == (finite_above and o_kg > thresh)
    assert all(v == o_kg for v in got.values())


def test_the_stop_returns_to_the_last_row_and_names_its_cause(tmp_path, caplog):
    """The stop writes status 19, puts the last helpfile row back as hf_row, marks the run
    so its interior state is not written, moves aside the interior snapshot the dropped
    step wrote, and logs the O the solve sees and its threshold."""
    import pandas as pd

    from proteus.outgas.common import OxygenTraceSpent
    from proteus.utils.helper import ReadStatus, format_subyear_time
    from proteus.utils.terminate import stop_o_trace_spent

    data = tmp_path / 'data'
    data.mkdir()
    kept, ahead = (data / (format_subyear_time(t) + '_int.nc') for t in (2.0, 3.0))
    kept.write_bytes(b'kept')
    ahead.write_bytes(b'ahead')
    for t in (-1, 2, 3):
        (data / f'{t}.sflux').write_text(str(t))
    handler = SimpleNamespace(
        config=SimpleNamespace(interior_energetics=SimpleNamespace(module='aragog')),
        hf_all=pd.DataFrame({'Time': [1.0, 2.0], 'O_kg_total': [5e7, 2e6]}),
        hf_row={'Time': 3.0, 'O_kg_total': 9.99e5},
        directories={'output': str(tmp_path), 'output/data': str(data)},
        finished_prev=False,
        finished_both=False,
    )
    with caplog.at_level('WARNING'):
        stop_o_trace_spent(handler, OxygenTraceSpent(9.99e5, 1e6))
    assert ReadStatus(tmp_path) == 19
    assert handler.finished_both and handler.finished_prev and handler.o_trace_stop
    assert handler.hf_row == {'Time': 2.0, 'O_kg_total': 2e6}
    assert kept.read_bytes() == b'kept' and not ahead.exists()
    assert (data / (ahead.name + '.incomplete')).read_bytes() == b'ahead'
    assert sorted(f.name for f in data.glob('*sflux*')) == [
        '-1.sflux',
        '2.sflux',
        '3.sflux.incomplete',
    ]
    text = caplog.text
    assert 'the solve sees' in text and 'from_O_budget' in text and '9.990e+05' in text
    assert 'prevent_desaturation' in text
    assert '1.0e+06' in text


def test_a_failed_move_does_not_hide_the_stop(tmp_path, caplog):
    """A snapshot that cannot be moved aside is logged; status 19 and the finished flags
    are still written."""
    import pandas as pd

    from proteus.outgas.common import OxygenTraceSpent
    from proteus.utils.helper import ReadStatus, format_subyear_time
    from proteus.utils.terminate import stop_o_trace_spent

    data = tmp_path / 'data'
    data.mkdir()
    (data / (format_subyear_time(3.0) + '_int.nc')).write_bytes(b'ahead')
    handler = SimpleNamespace(
        config=SimpleNamespace(interior_energetics=SimpleNamespace(module='aragog')),
        hf_all=pd.DataFrame({'Time': [2.0], 'O_kg_total': [2e6]}),
        hf_row={'Time': 3.0},
        directories={'output': str(tmp_path), 'output/data': str(data)},
        finished_prev=False,
        finished_both=False,
    )
    with patch('os.rename', side_effect=OSError('read-only')), caplog.at_level('WARNING'):
        stop_o_trace_spent(handler, OxygenTraceSpent(9.99e5, 1e6))
    assert ReadStatus(tmp_path) == 19
    assert handler.finished_both and handler.o_trace_stop
    assert 'read-only' in caplog.text


def test_status_19_counts_as_completed():
    """Status 19 is a completed run, with the comment that names the spent O."""
    from proteus.grid.summarise import status_category
    from proteus.utils.helper import CommentFromStatus

    assert status_category(19) == 'Completed'
    assert CommentFromStatus(19) == 'Completed (volatile O spent)'


@pytest.mark.parametrize(
    ('module', 'source'),
    [
        ('atmodeller', 'user_constant'),
        ('atmodeller', 'from_mantle_redox'),
        ('calliope', 'user_constant'),
        ('calliope', 'from_mantle_redox'),
        ('calliope', 'from_O_budget'),
    ],
)
def test_other_modes_keep_the_step_of_main(case32, module, source):
    """Outside the trace rule the step gives the totals of main, O emptied by the floor."""
    config, row = case32
    config = copy.deepcopy(config)
    config.outgas.module, config.planet.fO2_source = module, source
    parts = {}
    got = _step(config, row, parts=parts)
    assert {e: got[e] for e in MAIN_TOTALS} == pytest.approx(MAIN_TOTALS, rel=1e-12)
    assert sum(parts['O']) == pytest.approx(row['O_kg_total'], rel=1e-12)  # all O left


@pytest.mark.parametrize(
    ('module', 'source', 'o_deleted'),
    [
        ('atmodeller', 'from_O_budget', 0.0),
        ('calliope', 'from_O_budget', 9.201782685508326e15),
        ('atmodeller', 'user_constant', 0.0),
        ('calliope', 'from_mantle_redox', 0.0),
        ('dummy', 'user_constant', 0.0),
    ],
)
def test_the_floor_ledger_books_what_the_floor_deleted(case32, module, source, o_deleted):
    """<E>_kg_floor_deleted holds the floor-deleted mass, 0 for an O total the outgassing
    derives, and the drop of each total is its escape share plus that mass."""
    from proteus.escape.wrapper import run_escape
    from proteus.utils.constants import vol_element_list

    config, row = case32
    config = copy.deepcopy(config)
    config.outgas.module, config.planet.fO2_source = module, source
    config.escape.module = 'dummy'
    config.escape.dummy.rate = row['esc_rate_total']
    hf = copy.deepcopy(row)
    hf['O_kg_floor_deleted'] = 2.0e3  # booked on an earlier step
    o_before = hf['O_kg_total']

    run_escape(config, hf, dt=DT_YR)

    # run_escape sizes its own capped step, 1e-6 relative off the logged one.
    assert hf['O_kg_floor_deleted'] == pytest.approx(2.0e3 + o_deleted, rel=1e-5)
    assert (hf['O_kg_floor_deleted'] > 2.0e3) == (o_deleted > 0.0)
    for e in vol_element_list:
        if e != 'O':
            assert hf.get(f'{e}_kg_floor_deleted', 0.0) == 0.0
    parts = {}
    tgt = _step(config, row, parts=parts)
    share, deleted = parts['O']
    assert share + deleted == pytest.approx(o_before - tgt['O'], rel=1e-12)
    assert share == pytest.approx(9.62762146615270e14, rel=1e-6)


def test_the_floor_ledger_counts_each_floor_step():
    """A molten step that tips H under the floor books the rest; a second step adds on."""
    from proteus.escape.wrapper import run_escape
    from proteus.utils.constants import element_list

    hf = {f'{e}_kg_atm': 0.0 for e in element_list}
    hf.update({f'{e}_kg_total': 0.0 for e in element_list})
    hf.update(H_kg_total=1.2e16, H_kg_atm=1.2e16, esc_kg_cumulative=0.0, M_vol_initial=1.2e16)
    config = SimpleNamespace(
        escape=SimpleNamespace(
            module='dummy',
            effective_reservoir='outgas',
            dummy=SimpleNamespace(rate=8.0e4),
            step_max_frac=0.25,
            step_dt_floor_frac=1.0e-3,
        ),
        outgas=SimpleNamespace(module='calliope', mass_thresh=1e16, prevent_desaturation=False),
        planet=SimpleNamespace(fO2_source='from_O_budget'),
    )
    run_escape(config, hf, dt=1.0e3)
    first = hf['H_kg_floor_deleted']
    assert hf['H_kg_total'] == 0.0
    assert first + hf['esc_kg_cumulative'] == pytest.approx(1.2e16, rel=1e-12)
    hf.update(H_kg_total=1.1e16, H_kg_atm=1.1e16)
    run_escape(config, hf, dt=1.0e3)
    assert hf['H_kg_floor_deleted'] - first == pytest.approx(
        1.1e16 - hf['esc_step_kg'], rel=1e-12
    )


def test_a_share_far_below_the_total_passes_the_split_check():
    """A share 1e-14 of the total is lost to round-off in the subtraction; the check
    scale (1e-12 of the total, at least 1 kg) accepts it, and a missing share fails."""
    from proteus.escape.wrapper import book_floor_deleted

    total, share = 1.0e20, 1.0e6
    hf = {'H_kg_total': total - share}
    book_floor_deleted(None, hf, {'H': total}, {'H': (share, 0.0)})
    with pytest.raises(RuntimeError, match='floor-deleted'):
        book_floor_deleted(None, hf, {'H': total}, {'H': (share + 2e8, 0.0)})
    hf = {'H_kg_total': 10.0}
    with pytest.raises(RuntimeError, match='escape share'):
        book_floor_deleted(None, hf, {'H': 20.0}, {'H': (8.0, 0.0)})


def test_the_frozen_debit_is_checked_against_the_loss_the_gases_gave(case32):
    """On a frozen atmosphere the check uses the loss plan_frozen_debit applied, which
    can be smaller than the share asked for; nothing is booked as floor-deleted."""
    from proteus.escape.wrapper import book_floor_deleted
    from proteus.outgas.fractionated_debit import plan_frozen_debit
    from proteus.utils.constants import element_list

    config, row = case32
    hf = copy.deepcopy(row)
    hf['O2_kg_atm'] = hf['H2O_kg_atm'] = hf['CO2_kg_atm'] = hf['CO_kg_atm'] = 0.0
    hf['SO2_kg_atm'] = 0.0
    before = {e: hf[f'{e}_kg_total'] for e in element_list}
    target = dict(before, O=before['O'] - 1e15, H=before['H'] - 1e17)
    out = plan_frozen_debit(hf, target)
    applied = hf['_esc_frozen_atm_kg']['applied_kg']
    assert applied['O'] < 1e15  # the gases hold too little O to give it all
    for e, mass in out.items():
        hf[f'{e}_kg_total'] = mass
    asked = {e: (before[e] - target[e], 0.0) for e in target}
    book_floor_deleted(config, hf, before, {e: (kg, 0.0) for e, kg in applied.items()})
    with pytest.raises(RuntimeError, match='O total'):
        book_floor_deleted(config, hf, before, asked)
    assert all(hf.get(f'{e}_kg_floor_deleted', 0.0) == 0.0 for e in 'HOCNS')


@settings(max_examples=40, deadline=None, derandomize=True)
@given(booked=st.floats(min_value=0.0, max_value=1e22), older=st.booleans())
@example(booked=0.0, older=False)
@example(booked=9.201782685508326e15, older=True)
def test_the_floor_ledger_is_restored_on_resume(tmp_path_factory, booked, older):
    """A resumed run reads <E>_kg_floor_deleted back from its helpfile; a helpfile written
    before the columns resumes with them at 0."""
    import pandas as pd

    from proteus.utils.coupler import GetHelpfileKeys, ReadHelpfileFromCSV, ZeroHelpfileRow

    out = tmp_path_factory.mktemp('resume')
    row = ZeroHelpfileRow()
    row['O_kg_floor_deleted'] = row['S_kg_floor_deleted'] = booked
    if older:
        for e in 'HOCNS':
            del row[f'{e}_kg_floor_deleted']
    pd.DataFrame([row]).to_csv(out / 'runtime_helpfile.csv', sep='\t', index=False)

    loaded = ReadHelpfileFromCSV(str(out)).iloc[-1]
    expect = 0.0 if older else booked
    assert loaded['O_kg_floor_deleted'] == pytest.approx(expect, rel=1e-15, abs=0.0)
    assert loaded['S_kg_floor_deleted'] == pytest.approx(expect, rel=1e-15, abs=0.0)
    assert loaded['H_kg_floor_deleted'] == 0.0
    assert set(ReadHelpfileFromCSV(str(out)).columns) == set(GetHelpfileKeys())


def test_the_end_of_run_summary_counts_the_solved_trace_rows(caplog):
    """The summary counts solved rows at or below mass_thresh, gives the first time and the
    lowest offset, and stays silent outside the trace rule or without such a row."""
    import pandas as pd

    from proteus.outgas.fo2_warnings import summarise_trace_oxygen

    hf_all = pd.DataFrame(
        {
            'Time': [1.0, 2.0, 3.0, 4.0, 5.0],
            'O_kg_total': [2e16, 9e15, 5e15, 1e15, 8e14],
            'outgas_called': [1.0, 1.0, 0.0, 1.0, 1.0],
            'fO2_shift_IW_derived': [-19.0, -20.2, -99.0, -23.7, -24.1],
        }
    )
    with caplog.at_level('WARNING'):
        summarise_trace_oxygen(_cfg('atmodeller', 'from_O_budget'), hf_all)
    assert '3 solved rows from t = 2.000000e+00 yr' in caplog.text
    assert 'IW-24.10' in caplog.text
    caplog.clear()
    summarise_trace_oxygen(_cfg('calliope', 'from_O_budget'), hf_all)
    summarise_trace_oxygen(_cfg('atmodeller', 'from_O_budget'), hf_all.iloc[:1])
    summarise_trace_oxygen(_cfg('atmodeller', 'from_O_budget'), hf_all.iloc[:0])
    assert caplog.text == ''


@pytest.mark.parametrize('branch', ['crystallized', 'desiccated'])
def test_a_step_without_a_solve_does_not_reach_the_trace_stop(case32, branch):
    """The real crystallized and desiccated steps run no atmodeller solve, so a spent O
    budget there raises nothing."""
    from proteus.outgas.wrapper import run_crystallized, run_desiccated

    config, row = case32
    hf = copy.deepcopy(row)
    hf['O_kg_total'] = 5.0e5
    with patch('proteus.outgas.atmodeller.calc_surface_pressures_atmodeller') as solve:
        if branch == 'crystallized':
            run_crystallized(config, hf, DT_YR)
        else:
            run_desiccated({'output': '/tmp/test'}, config, hf, False)
    assert not solve.called
    assert hf['O_kg_total'] <= 5.0e5


def test_the_stop_moves_aside_a_spectrum_newer_than_the_kept_one(tmp_path):
    """The kept row reads the spectrum of its star_spec_time (400 yr); a spectrum the
    dropped step wrote in the kept row's whole year (500.9 yr, 500.sflux) moves aside."""
    import pandas as pd

    from proteus.outgas.common import OxygenTraceSpent
    from proteus.utils.terminate import stop_o_trace_spent

    data = tmp_path / 'data'
    data.mkdir()
    for t in (-1, 400, 500):
        (data / f'{t}.sflux').write_text(str(t))
    handler = SimpleNamespace(
        config=SimpleNamespace(interior_energetics=SimpleNamespace(module='dummy')),
        hf_all=pd.DataFrame({'Time': [500.6], 'star_spec_time': [400.0]}),
        hf_row={'Time': 500.9, 'star_spec_time': 500.9},
        directories={'output': str(tmp_path), 'output/data': str(data)},
        finished_prev=False,
        finished_both=False,
    )
    stop_o_trace_spent(handler, OxygenTraceSpent(9.99e5, 1e6))
    assert sorted(f.name for f in data.iterdir()) == [
        '-1.sflux',
        '400.sflux',
        '500.sflux.incomplete',
    ]
    assert handler.hf_row['star_spec_time'] == pytest.approx(400.0)


@pytest.mark.parametrize('sealed', [True, False])
def test_the_lid_seal_step_stops_the_run_only_where_it_solves(case32, sealed):
    """With a spent O budget, a closed seal runs no solve and raises nothing; an open seal
    solves and the solve stops the run."""
    import proteus.outgas.atmodeller as atm
    from proteus.outgas.common import OxygenTraceSpent
    from proteus.outgas.lid_seal import run_lid_seal_step

    config, row = case32
    hf = copy.deepcopy(row)
    hf['O_kg_total'] = 5.0e5
    stop = pytest.raises(OxygenTraceSpent) if not sealed else contextlib.nullcontext()
    with (
        patch(
            'proteus.outgas.lid_seal.closure_state',
            return_value=(1e9 if sealed else 0.0, 0.0, 1),
        ),
        patch('proteus.outgas.lid_seal.leak_step'),
        patch('proteus.outgas.lid_seal.assert_sealed_row'),
        patch.object(
            atm,
            'calc_surface_pressures_atmodeller',
            wraps=atm.calc_surface_pressures_atmodeller,
        ) as solve,
        stop,
    ):
        run_lid_seal_step(
            {'output': '/tmp/test'},
            config,
            hf,
            SimpleNamespace(impact_reset=False),
            sealed,
            hf_all=None,
            first_iter=False,
            init_stage=False,
            dt=DT_YR,
        )
    assert solve.call_count == int(not sealed)
    assert hf['O_kg_total'] == pytest.approx(5.0e5, rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('case', ['o_trace_case32', 'o_trace_case106'])
def test_the_logged_oxygen_share_follows_from_the_row_rates(case, caplog):
    """The O escape share in the step log equals esc_step_kg * esc_rate_O / esc_rate_total
    of the row, and the O drop, on the 1 and 10 Earth-mass rows: the per-step O closure of
    a run can be checked from the helpfile and the log alone."""
    from proteus.config import read_config_object
    from proteus.escape.wrapper import run_escape

    data = DATA.parent / case
    config = read_config_object(data / 'config.toml')
    hf = json.loads((data / 'row.json').read_text())
    config.escape.module = 'dummy'
    config.escape.dummy.rate = hf['esc_rate_total']
    o_before = hf['O_kg_total']
    with caplog.at_level('DEBUG', logger='fwl.proteus.escape.wrapper'):
        run_escape(config, hf, dt=DT_YR)
    shares = [r.args for r in caplog.records if r.msg.startswith('Escape share of %s')]
    logged = {e: s for e, s, _ in shares}
    assert 'O' in logged, 'the step log holds no O escape share'
    o_share = logged['O']
    assert hf['esc_rate_O'] > 0.0 and o_share > 0.0
    assert o_share == pytest.approx(
        hf['esc_step_kg'] * hf['esc_rate_O'] / hf['esc_rate_total'], rel=1e-9
    )
    assert o_share == pytest.approx(o_before - hf['O_kg_total'], rel=1e-9)
