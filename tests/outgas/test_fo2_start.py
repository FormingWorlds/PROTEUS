"""Check fo2_start.py and wrapper.py for one finite positive O seed per start-mode run.

Init resets restore the seed, escape reduces the conserved budget, and other modes
never seed. Reference failures restore the row and retry at the start state.
"""

from __future__ import annotations

import contextlib
import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from calliope.oxygen_fugacity import FO2_MODELS

pytest.importorskip('hypothesis')

from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.config._config import CURRENT_CONFIG_VERSION
from proteus.outgas import fo2_start
from proteus.outgas.wrapper import calc_target_elemental_inventories, run_outgassing
from proteus.utils.constants import gas_list
from proteus.utils.helper import ReadStatus, UpdateStatusfile

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

O_SEED = 6.96e21  # O mass of the CALLIOPE seed of a 5 M_E, IW-4 start [kg]
T_REF = 2173.0  # reference seed temperature [K]


def _config(source='from_O_budget', O_mode='ic_chemistry', module='calliope', seed_at='start'):
    """Config with the fields the start mode reads; rtol, mass_thresh and T_floor as in the defaults."""
    config = MagicMock()
    config.planet.fO2_source = source
    config.planet.elements.O_mode = O_mode
    config.planet.elements.O_seed_at = seed_at
    config.planet.elements.O_seed_T = T_REF
    config.params.resume = False
    config.outgas.T_floor = 700.0
    config.outgas.atmodeller.include_condensates = True
    config.planet.volatile_reservoir = 'mantle'
    config.outgas.module = module
    config.outgas.fO2_shift_IW = -4.0
    config.outgas.iw_buffer = 'sastre27'
    config.outgas.solver_rtol = 1e-4
    config.outgas.mass_thresh = 1e16
    config.params.stop.escape.p_stop = 3.0
    config.interior_struct.zalmoxis.global_miscibility = False
    config.outgas.h2_binodal = False
    return config


def _row(**extra):
    """Helpfile row with an empty atmosphere, as before an outgassing call."""
    row = {'Time': 0.0, 'P_surf': 0.0, 'atm_kg_per_mol': 0.018}
    for s in gas_list:
        row[s + '_kg_atm'] = row[s + '_vmr'] = row[s + '_bar'] = 0.0
    row.update(extra)
    return row


class _Chemistry:
    """Stand-in for the module solve: a fixed offset writes O from T_magma, a conserving call keeps it."""

    def __init__(self, *, write_uncertainty=True):
        self.sources = []
        self.write_uncertainty = write_uncertainty

    def __call__(self, dirs, config, hf_row, *, initial):
        source = fo2_start.call_fO2_source(config, hf_row)
        self.sources.append(source)
        if source == 'user_constant':
            hf_row['O_kg_total'] = O_SEED * (1.0 + (-2.0e-3) * (hf_row['T_magma'] - 3000.0))
        else:
            hf_row['fO2_shift_IW_derived'] = config.outgas.fO2_shift_IW + 2e-4
            hf_row['O_res'] = 1e-9 * hf_row['O_kg_total']
            if self.write_uncertainty:
                hf_row['fO2_shift_uncertainty'] = 0.02


def _outgas(config, row, chem, *, initial=True):
    """Run the wrapper on ``row``; a RuntimeError passes, any other error fails the test."""
    with patch('proteus.outgas.wrapper._solve_chemistry', chem):
        try:
            run_outgassing({}, config, row, initial=initial)
        except RuntimeError:
            raise
        except Exception as err:
            pytest.fail(f'run_outgassing raised {err!r}')


@pytest.mark.parametrize(
    ('source', 'O_mode', 'seed', 'due'),
    [
        ('from_O_budget', 'ic_chemistry', 0.0, True),
        ('from_O_budget', 'ic_chemistry', O_SEED, False),
        ('from_O_budget', 'ic_chemistry', float('nan'), True),
        ('from_O_budget', 'ic_chemistry', float('inf'), True),
        ('from_O_budget', 'kg', 0.0, False),
        ('user_constant', 'ic_chemistry', 0.0, False),
        ('from_mantle_redox', 'ic_chemistry', 0.0, False),
    ],
    ids=[
        'start-unseeded',
        'start-seeded',
        'start-nan-seed',
        'start-inf-seed',
        'kg-budget',
        'buffered',
        'redox',
    ],
)
def test_seed_is_due_only_in_the_start_mode_before_a_seed(source, O_mode, seed, due):
    """Only from_O_budget with ic_chemistry and no positive seed solves at the fixed offset."""
    config, row = _config(source, O_mode), {'O_kg_seed': seed}
    assert fo2_start.seed_due(config, row) is due
    assert fo2_start.call_fO2_source(config, row) == ('user_constant' if due else source)


@settings(max_examples=60, deadline=None)
@given(seed=st.floats(allow_nan=True, allow_infinity=True))
@example(seed=float('inf'))
def test_seed_is_due_for_every_seed_that_is_not_finite_and_positive(seed):
    """Any seed that is not a finite positive mass (0, negative, NaN, infinite) is no seed."""
    due = fo2_start.seed_due(_config(), {'O_kg_seed': seed})
    assert due is not bool(np.isfinite(seed) and seed > 0.0)
    assert fo2_start.call_fO2_source(_config(), {'O_kg_seed': seed}) == (
        'user_constant' if due else 'from_O_budget'
    )


@pytest.mark.physics_invariant
def test_store_seed_keeps_the_o_mass_of_the_seed_call():
    """The seed is the O mass of the fixed-offset solve, and O_kg_total equals it."""
    row = {'O_kg_total': O_SEED, 'Time': 0.0}
    fo2_start.store_seed(row)
    assert row['O_kg_seed'] == O_SEED
    assert row['O_kg_total'] == O_SEED  # the seed call leaves O_kg_total as solved


@pytest.mark.parametrize('bad', [0.0, -1.0e21, float('nan'), float('inf')])
def test_store_seed_refuses_an_o_mass_that_is_not_positive_and_finite(bad):
    """A seed solve without a positive finite O mass raises and stores nothing."""
    row = {'O_kg_total': bad, 'Time': 0.0}
    with pytest.raises(RuntimeError, match='O_kg_seed'):
        fo2_start.store_seed(row)
    assert 'O_kg_seed' not in row
    assert row['O_kg_total'] is bad  # the row keeps the solved value


@pytest.mark.physics_invariant
def test_init_stage_seeds_once_and_conserves_the_seed():
    """3 init calls at rising T_magma: call 1 seeds at the fixed offset, calls 2 and 3 conserve it."""
    config, chem = _config(), _Chemistry()
    row = _row(T_magma=3000.0)
    with patch('proteus.outgas.calliope.calc_target_masses'):
        for T in (3000.0, 3008.0, 3016.0):
            row['T_magma'] = T
            calc_target_elemental_inventories({}, config, row)
            _outgas(config, row, chem)
    assert chem.sources == ['user_constant', 'from_O_budget', 'from_O_budget']
    assert row['O_kg_seed'] == O_SEED  # the call-1 value, not the T = 3016 K one
    assert row['O_kg_total'] == O_SEED
    assert abs(O_SEED * (1.0 - 2.0e-3 * 16.0) - row['O_kg_seed']) > 1e19  # a re-seed differs


def test_init_reset_restores_the_seed_and_keeps_the_sentinel():
    """calc_target_elemental_inventories zeroes the element totals but puts the seed back as O."""
    config = _config()
    row = {'O_kg_seed': O_SEED, 'O_kg_total': 1.0, 'Time': 0.0}
    with patch('proteus.outgas.calliope.calc_target_masses'):
        calc_target_elemental_inventories({}, config, row)
    assert row['O_kg_total'] == O_SEED
    assert row['O_kg_user_ic'] == pytest.approx(-1.0, abs=0.0)
    assert row['M_ele'] == pytest.approx(O_SEED, rel=1e-15)


def test_init_reset_leaves_o_at_zero_in_the_buffered_mode():
    """With user_constant and ic_chemistry the reset leaves O at 0 even if a seed column is set."""
    config = _config(source='user_constant')
    row = {'O_kg_seed': O_SEED, 'Time': 0.0}
    with patch('proteus.outgas.calliope.calc_target_masses'):
        calc_target_elemental_inventories({}, config, row)
    assert row['O_kg_total'] == pytest.approx(0.0, abs=0.0)
    assert row['O_kg_user_ic'] == pytest.approx(-1.0, abs=0.0)


@pytest.mark.physics_invariant
def test_escape_debit_after_the_seed_is_conserved_not_reseeded():
    """After the seed, a lower O_kg_total (escape) goes into the next call unchanged."""
    config, chem = _config(), _Chemistry()
    row = _row(T_magma=2500.0, Time=1.0e3, O_kg_seed=O_SEED, O_kg_total=0.9 * O_SEED)
    _outgas(config, row, chem, initial=False)
    assert chem.sources == ['from_O_budget']
    assert row['O_kg_total'] == 0.9 * O_SEED
    assert row['O_kg_seed'] == O_SEED


def test_buffered_mode_never_seeds():
    """A user_constant run with ic_chemistry runs no seed and writes no seed column."""
    config, chem = _config(source='user_constant'), _Chemistry()
    row = _row(T_magma=3000.0)
    _outgas(config, row, chem)
    assert chem.sources == ['user_constant']
    assert 'O_kg_seed' not in row


def test_conserving_call_keeps_the_previous_derived_offset_for_the_warm_start():
    """Before a conserving solve the derived offset of the last call stays, not the config offset."""
    config = _config()
    row = _row(T_magma=2500.0, Time=1.0e3, O_kg_seed=O_SEED, O_kg_total=O_SEED)
    row['fO2_shift_IW_derived'] = -2.7
    seen = []

    def chem(dirs, config, hf_row, *, initial):
        seen.append(hf_row['fO2_shift_IW_derived'])

    _outgas(config, row, chem, initial=False)
    assert seen == [-2.7]
    assert row['fO2_shift_IW_derived'] == pytest.approx(-2.7, abs=0.0)  # the stand-in kept it


def _check(row, *, initial=True, prev=float('nan')):
    fo2_start.check_conserving_call(
        _config(), row, initial=initial, prev_uncertainty=prev, O_budget=row['O_kg_total']
    )


def _conserved(**extra):
    row = {'O_kg_seed': O_SEED, 'O_kg_total': O_SEED, 'O_res': 0.0, 'Time': 0.0}
    row.update({'fO2_shift_IW_derived': -4.0, 'fO2_shift_uncertainty': 0.02}, **extra)
    return row


@pytest.mark.parametrize('frac', [1.0, 0.01, 1e-4], ids=['seed', 'after-escape', 'small'])
def test_closure_warning_fires_above_ten_times_the_solver_bound(caplog, frac):
    """|O_res| above 10 rtol O_kg_total of the call warns, at or below is silent; no atol term."""
    O_kg = frac * O_SEED
    bound = 10.0 * 1e-4 * O_kg  # [kg]
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.fo2_start'):
        _check(_conserved(O_kg_total=O_kg, O_res=0.99 * bound))
        _check(_conserved(O_kg_total=O_kg, O_res=fo2_start.closure_bound(_config(), O_kg)))
        assert 'O closure' not in caplog.text
        _check(_conserved(O_kg_total=O_kg, O_res=-1.01 * bound))
    assert 'O closure' in caplog.text


@pytest.mark.parametrize(('factor', 'warns'), [(0.99, False), (1.01, True)])
def test_closure_bound_is_on_the_o_the_solve_sees(caplog, factor, warns):
    """Trapped O is withheld from the solve, so the bound is on the reachable O, not the planet's."""
    reachable = 0.1 * O_SEED

    def chem(dirs, config, hf_row, *, initial):
        bound = 10.0 * 1e-4 * hf_row['O_kg_total']
        hf_row.update(
            fO2_shift_IW_derived=-1.0, fO2_shift_uncertainty=0.02, O_res=factor * bound
        )

    trapped = O_SEED - reachable
    row = _row(T_magma=2000.0, O_kg_seed=O_SEED, O_kg_total=O_SEED, O_kg_trapped=trapped)
    row['O_kg_solid'] = trapped
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.fo2_start'):
        _outgas(_config(), row, chem, initial=False)
    assert ('O closure' in caplog.text) is warns
    assert row['O_kg_total'] == pytest.approx(O_SEED, rel=1e-15)  # trapped O is back


@pytest.mark.parametrize(
    ('shift', 'level'), [(0.9e-3, logging.INFO), (1.1e-3, logging.WARNING)]
)
def test_start_offset_is_logged_once(caplog, shift, level):
    """The init-stage offset line is one record, at INFO within the limit and WARNING above it."""
    row = _conserved(fO2_shift_IW_derived=-4.0 + shift, fO2_shift_uncertainty=0.0)
    with caplog.at_level(logging.INFO, logger='fwl.proteus.outgas.fo2_start'):
        _check(row, prev=0.0)
    lines = [r.levelno for r in caplog.records if 'start offset' in r.getMessage()]
    assert lines == [level]
    assert f'{shift:.3e} dex' in caplog.text


def test_closure_warning_fires_on_a_nan_residual(caplog):
    """A NaN O residual is no closure and warns."""
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.fo2_start'):
        _check(_conserved(O_res=float('nan')))
    assert 'O closure' in caplog.text
    assert 'start offset' not in caplog.text  # only the closure fails


@pytest.mark.parametrize(
    ('shift', 'u', 'warns'),
    [
        (1.1e-3, 0.0, True),
        (0.9e-3, 0.0, False),
        (0.15, 0.02, False),
        (0.25, 0.02, True),
        (5.0, float('inf'), False),
        (-1.1e-3, 0.0, True),
        (-0.9e-3, 0.0, False),
        (-0.25, 0.02, True),
    ],
    ids=[
        'above-floor',
        'below-floor',
        'within-10u',
        'above-10u',
        'unbounded',
        'below-start',
        'below-start-in-floor',
        'below-start-above-10u',
    ],
)
def test_start_offset_warning_uses_max_of_floor_and_ten_uncertainties(caplog, shift, u, warns):
    """In the init stage |dIW_derived - dIW_start| warns above max(1e-3, 10 fO2_shift_uncertainty)."""
    row = _conserved(fO2_shift_IW_derived=-4.0 + shift, fO2_shift_uncertainty=u)
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.fo2_start'):
        _check(row, prev=u)
    assert ('start offset' in caplog.text) is warns
    assert 'O closure' not in caplog.text


def test_start_offset_warning_falls_back_to_the_floor_without_an_uncertainty(caplog):
    """With no uncertainty (atmodeller writes NaN) the floor of 1e-3 dex alone applies."""
    row = _conserved(fO2_shift_IW_derived=-4.0 + 2e-3, fO2_shift_uncertainty=float('nan'))
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.fo2_start'):
        _check(row)
    assert 'start offset' in caplog.text
    assert '2.000e-03 dex' in caplog.text


def test_start_offset_is_not_checked_after_the_init_stage(caplog):
    """After the init stage the derived offset may drift from the start offset without a warning."""
    row = _conserved(fO2_shift_IW_derived=-1.0)
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.fo2_start'):
        _check(row, initial=False, prev=0.02)
    assert 'start offset' not in caplog.text
    assert caplog.text == ''  # no closure or uncertainty warning either


@pytest.mark.parametrize(
    ('prev', 'u', 'text'),
    [
        (0.05, 0.2, 'rises above'),
        (float('nan'), 0.2, 'rises above'),
        (0.2, 0.05, 'falls below'),
        (0.2, 0.3, None),
        (0.05, 0.08, None),
        (0.2, float('nan'), None),
        (0.05, float('inf'), 'rises above'),
        (float('inf'), 0.05, 'falls below'),
        (float('inf'), float('inf'), None),
        (0.05, 0.1, None),
    ],
    ids=[
        'up',
        'up-from-none',
        'down',
        'stays-above',
        'stays-below',
        'no-value',
        'up-to-unbounded',
        'down-from-unbounded',
        'stays-unbounded',
        'up-to-the-limit',
    ],
)
def test_uncertainty_warning_only_on_crossing_a_tenth_dex(caplog, prev, u, text):
    """fO2_shift_uncertainty warns when it crosses 0.1 dex up or down, not while it stays."""
    row = _conserved(fO2_shift_uncertainty=u, Time=2.0e4)
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.fo2_start'):
        _check(row, initial=False, prev=prev)
    if text is None:
        assert 'uncertainty' not in caplog.text
    else:
        assert text in caplog.text and '2.00e+04 yr' in caplog.text


def test_conserving_call_accepts_an_o_total_of_zero(caplog):
    """A planet that lost all its O is a valid state: no error and no closure warning."""
    row = _conserved(O_kg_total=0.0)
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.fo2_start'):
        try:
            _check(row, initial=False)
        except RuntimeError as err:
            pytest.fail(f'zero O refused: {err}')
    assert row['O_kg_total'] == 0.0 and row['O_kg_seed'] == O_SEED
    assert 'O closure' not in caplog.text


def test_speciation_names_each_ratio_the_right_way_up():
    """The state text gives H2/H2O, CO/CO2 and the O2 share of the O, not their inverses."""
    row = {'P_surf': 12.5, 'O_kg_total': 4.0e20, 'O2_kg_atm': 1.0e20}
    row.update(H2_bar=3.0, H2O_bar=4.0, CO_bar=2.0, CO2_bar=8.0)
    text = fo2_start.speciation(row)
    assert 'H2/H2O 0.75,' in text and text.endswith('CO/CO2 0.25')
    assert 'P_surf 12.5 bar' in text and 'O2 0.25 of the O' in text


def test_speciation_gives_nan_for_a_ratio_without_its_denominator():
    """A gas without H2O or CO2 has no defined ratio, so the state text says nan, not 0."""
    text = fo2_start.speciation(dict(H2_bar=1.0, H2O_bar=0.0, CO_bar=2.0, CO2_bar=0.0))
    assert 'H2/H2O nan,' in text
    assert text.endswith('CO/CO2 nan')


def test_an_unbounded_uncertainty_stays_infinite_in_the_row():
    """The O budget does not fix fO2 when the solve returns inf; the row must not hide it."""
    row = _row(T_magma=2500.0, Time=1.0e3, O_kg_seed=O_SEED, O_kg_total=O_SEED)

    def chem(dirs, config, hf_row, *, initial):
        hf_row.update(fO2_shift_IW_derived=-4.0, O_res=0.0, fO2_shift_uncertainty=np.inf)

    _outgas(_config(), row, chem, initial=False)
    assert np.isposinf(row['fO2_shift_uncertainty'])
    assert row['O_kg_total'] == O_SEED  # the row is accepted with its budget


@pytest.mark.parametrize('bad', [-1.0, float('nan'), float('inf')])
def test_conserving_call_refuses_an_o_total_that_is_not_finite_and_non_negative(bad):
    """An accepted conserving row holds a finite O_kg_total >= 0."""
    row = _conserved(O_kg_total=bad)
    with pytest.raises(RuntimeError, match='O_kg_total'):
        _check(row)
    assert row['O_kg_seed'] == O_SEED  # nothing was changed


def test_run_outgassing_checks_every_conserving_call_of_the_start_mode():
    """The wrapper runs the checks after each conserving call and passes the earlier uncertainty."""
    config, chem = _config(), _Chemistry()
    row = _row(T_magma=2500.0, Time=1.0e3, O_kg_seed=O_SEED, O_kg_total=O_SEED)
    row['fO2_shift_uncertainty'] = 0.3
    with patch.object(fo2_start, 'check_conserving_call') as check:
        _outgas(config, row, chem, initial=False)
    check.assert_called_once_with(
        config, row, initial=False, prev_uncertainty=0.3, O_budget=O_SEED
    )
    assert row['fO2_shift_uncertainty'] == pytest.approx(0.02, abs=0.0)  # the solve's value


def test_run_outgassing_runs_no_start_checks_in_the_kg_budget_mode():
    """from_O_budget with an explicit kg budget neither seeds nor runs the start checks."""
    config = _config(O_mode='kg')
    row = _row(T_magma=2500.0, Time=1.0e3, O_kg_total=O_SEED)
    with (
        patch.object(fo2_start, 'check_conserving_call') as check,
        patch.object(fo2_start, 'store_seed') as store,
    ):
        _outgas(config, row, _Chemistry(), initial=False)
    check.assert_not_called()
    store.assert_not_called()
    assert 'O_kg_seed' not in row


def test_seed_call_output_equals_the_buffered_call():
    """At the seed call the start mode writes the same row as user_constant with ic_chemistry."""
    rows = []
    for source in ('from_O_budget', 'user_constant'):
        config = _config(source=source)
        row = _row(T_magma=3000.0)
        _outgas(config, row, _Chemistry())
        for key in ('O_kg_seed', 'T_O_seed'):  # seed bookkeeping, not solved state
            row.pop(key, None)
        rows.append(row)
    assert rows[0].keys() == rows[1].keys()
    for k in rows[0]:
        a, b = rows[0][k], rows[1][k]
        assert (a == b) or (np.isnan(a) and np.isnan(b)), k


@pytest.mark.parametrize(
    ('source', 'seed'),
    [
        ('user_constant', 0.0),
        ('from_mantle_redox', 0.0),
        ('from_O_budget', 0.0),
        ('from_O_budget', O_SEED),
    ],
    ids=['buffered', 'redox', 'seed-call', 'conserving-without-u'],
)
def test_a_call_that_computes_no_uncertainty_writes_zero(source, seed):
    """The row leaves the call with 0 dex, the schema's no-uncertainty value, not NaN that the
    helpfile writer would replace with a warning at every step; the check still sees NaN."""
    config = _config(source=source)
    row = _row(
        T_magma=2500.0, Time=1.0e3, O_kg_seed=seed, O_kg_total=O_SEED, fO2_shift_IW_mantle=-1.0
    )
    row['fO2_shift_uncertainty'] = 0.3  # the previous call's value must not stay
    seen = []
    with patch.object(
        fo2_start,
        'check_conserving_call',
        lambda c, r, **k: seen.append(r['fO2_shift_uncertainty']),
    ):
        _outgas(config, row, _Chemistry(write_uncertainty=False), initial=not seed)
    assert row['fO2_shift_uncertainty'] == 0.0
    assert all(np.isnan(u) for u in seen) and len(seen) == (
        source == 'from_O_budget' and seed > 0
    )


@pytest.mark.parametrize(
    ('source', 'O_mode', 'seed', 'raises'),
    [
        ('from_O_budget', 'ic_chemistry', 0.0, False),
        ('from_O_budget', 'ic_chemistry', O_SEED, True),
        ('from_O_budget', 'kg', 0.0, True),
        ('user_constant', 'ic_chemistry', 0.0, False),
    ],
    ids=['unseeded', 'seeded', 'kg-budget', 'buffered'],
)
def test_only_a_call_that_takes_the_o_as_input_refuses_a_negative_o(
    source, O_mode, seed, raises
):
    """The buffered seed call reads no O total, so a negative one does not stop it."""
    chem, row = _Chemistry(), _row(T_magma=3000.0, O_kg_seed=seed, O_kg_total=-1.0)
    error = pytest.raises(ValueError, match='O_kg_total is negative')
    solve = patch('proteus.outgas.wrapper._solve_chemistry', chem)
    with solve, error if raises else contextlib.nullcontext():
        run_outgassing({}, _config(source, O_mode), row, initial=True)
    assert chem.sources == ([] if raises else ['user_constant'])
    assert row['O_kg_total'] == (-1.0 if raises else O_SEED)


def test_a_skipped_solve_runs_no_start_mode_checks(caplog):
    """atmodeller solves nothing when no element is above mass_thresh and leaves O_res and the
    offset undefined: there is no closure or offset to warn about."""

    def skip(dirs, config, hf_row, *, initial):
        hf_row['outgas_called'] = 0.0
        hf_row['O_res'] = hf_row['fO2_shift_IW_derived'] = float('nan')

    row = _row(T_magma=2000.0, O_kg_seed=1.0e8, O_kg_total=1.0e8)
    with caplog.at_level(logging.INFO, logger=LOG):
        _outgas(_config(module='atmodeller'), row, skip)
    assert caplog.text == ''
    assert (row['outgas_called'], row['fO2_shift_uncertainty']) == (0.0, 0.0)


@pytest.mark.parametrize(
    ('thresh', 'warns'), [(1.01 * O_SEED, True), (O_SEED, True), (0.99 * O_SEED, False)]
)
def test_a_seed_at_or_below_the_mass_threshold_warns_at_the_seed_call(caplog, thresh, warns):
    """A seed that the mass threshold treats as no O gives one WARNING, at the seed call."""
    config, row = _config(), _row(T_magma=3000.0)
    config.outgas.mass_thresh = thresh
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.wrapper'):
        for _ in range(2):  # the seed call, then a conserving call
            _outgas(config, row, _Chemistry())
            assert caplog.text.count('outgas.mass_thresh') == int(warns)
            if warns:
                (msg,) = [
                    r.getMessage()
                    for r in caplog.records
                    if 'outgas.mass_thresh' in r.getMessage()
                ]
                assert f'{O_SEED:.3e} kg' in msg
                assert f'{thresh:.3e} kg' in msg
                assert 'too small' in msg and 'IW-4.000' in msg
                assert 'planet.fO2_source = "user_constant"' in msg and 'fixed' in msg
    assert row['O_kg_seed'] == O_SEED


ROW0_MOVE = -0.5  # stand-in move of the row-0 offset from the start offset [dex]
T0 = 4227.0  # start temperature of the stand-in run [K]
LOG = 'fwl.proteus.outgas.fo2_start'


def _o_at(T):
    """O mass [kg] the stand-in module gives at the start offset and temperature T [K]."""
    return O_SEED * (1.0 - 1.0e-4 * (T - 3000.0))


def _start_row(**extra):
    """Start state of a run, hotter than T_REF and part frozen, before any seed."""
    return _row(
        **{'T_magma': T0, 'Phi_global': 0.6, 'O_kg_seed': 0.0, 'O_kg_total': 0.0, **extra}
    )


class _RefChemistry:
    """Stand-in module that records (source, T, Phi, condensates) per solve and raises on the
    listed solves after writing junk, so a row restore is visible."""

    def __init__(self, *, fail=(), check_shift=0.0, u=0.02, res=1e-9, exc=RuntimeError):
        self.fail, self.calls, self.exc = set(fail), [], exc
        self.check_shift, self.u, self.res, self.O, self.initial = check_shift, u, res, [], []

    def __call__(self, dirs, config, hf_row, *, initial):
        source = fo2_start.call_fO2_source(config, hf_row)
        cond = config.outgas.atmodeller.include_condensates
        self.calls.append((source, hf_row['T_magma'], hf_row['Phi_global'], cond))
        self.O.append(hf_row['O_kg_total'])
        self.initial.append(initial)
        if len(self.calls) in self.fail:
            hf_row['O_res'] = hf_row['fO2_shift_IW_derived'] = 1e30
            hf_row['solve_marker'] = 1.0  # a key the start row does not hold
            if dirs:  # as calc_surface_pressures: status 27 before it raises
                UpdateStatusfile(dirs, 27)
            raise self.exc('no solution')
        if source == 'user_constant':
            hf_row['O_kg_total'] = _o_at(max(hf_row['T_magma'], config.outgas.T_floor))
            return
        at_ref = hf_row['T_magma'] == config.planet.elements.O_seed_T
        move = self.check_shift if at_ref else ROW0_MOVE
        hf_row['fO2_shift_IW_derived'] = config.outgas.fO2_shift_IW + move
        hf_row['O_res'] = self.res * hf_row['O_kg_total']
        hf_row['fO2_shift_uncertainty'] = self.u


@pytest.mark.physics_invariant
@pytest.mark.parametrize('module', ['calliope', 'atmodeller'])
def test_reference_seed_solves_a_molten_copy_at_t_ref_without_condensates(module):
    """Seed and inverse check run on a copy at T_REF, Phi = 1, no condensates (atmodeller);
    row 0 is the O-budget solve of that seed at the start state, which keeps its T and Phi."""
    config = _config(seed_at='reference', module=module)
    chem, row = _RefChemistry(), _start_row()
    _outgas(config, row, chem)
    off = module == 'calliope'  # CALLIOPE has no condensates; its flag is left alone
    assert chem.calls == [
        ('user_constant', T_REF, 1.0, off),
        ('from_O_budget', T_REF, 1.0, off),
        ('from_O_budget', T0, 0.6, True),
    ]
    assert chem.initial == [True] * 3  # every solve knows it is in the init stage
    assert row['O_kg_seed'] == pytest.approx(_o_at(T_REF), rel=1e-15)
    assert row['O_kg_total'] == row['O_kg_seed']
    assert chem.O == [0.0, row['O_kg_seed'], row['O_kg_seed']]  # solve 1 is buffered
    assert row['T_O_seed'] == T_REF
    assert (row['T_magma'], row['Phi_global']) == (T0, 0.6)
    assert row['fO2_shift_IW_derived'] == pytest.approx(-4.0 + ROW0_MOVE, abs=1e-12)
    assert config.outgas.atmodeller.include_condensates is True


@pytest.mark.parametrize(
    ('fail', 'shift', 'solve', 'exc'),
    [
        ((1,), 0.0, 1, RuntimeError),
        ((2,), 0.0, 2, RuntimeError),
        ((), 0.3, 2, RuntimeError),
        ((3,), 0.0, 3, RuntimeError),
        ((), float('nan'), 2, RuntimeError),
        ((1,), 0.0, 1, ValueError),
        ((3,), 0.0, 3, ValueError),
    ],
    ids=[
        'seed-raises',
        'check-raises',
        'check-off-the-start-offset',
        'row0-raises',
        'check-gives-nan',
        'seed-value-error',
        'row0-value-error',
    ],
)
def test_failed_reference_seed_falls_back_to_the_start_state(caplog, fail, shift, solve, exc):
    """A raising solve, or a check off the start offset, seeds at the start state: the
    buffered row with configured condensates, T_O_seed = T0, a WARNING naming the solve."""
    config = _config(seed_at='reference', module='atmodeller')
    chem, row = _RefChemistry(fail=fail, check_shift=shift, exc=exc), _start_row()
    with caplog.at_level(logging.WARNING, logger=LOG):
        _outgas(config, row, chem)
    assert chem.calls[-1] == ('user_constant', T0, 0.6, True)
    assert row['O_kg_seed'] == pytest.approx(_o_at(T0), rel=1e-15)
    assert row['T_O_seed'] == T0 and 'solve_marker' not in row
    assert (row['fO2_shift_IW_derived'], row['O_res']) == (-4.0, 0.0)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert f'solve {solve}' in warnings[0] and '2173' in warnings[0] and '4227' in warnings[0]
    assert config.outgas.atmodeller.include_condensates is True


@pytest.mark.parametrize(
    ('u', 'shift', 'kept'),
    [
        (0.02, 0.19, True),
        (0.02, 0.21, False),
        (0.02, -0.19, True),
        (0.02, -0.21, False),
        (float('nan'), 9e-4, True),
        (float('nan'), 1.1e-3, False),
    ],
)
def test_inverse_check_limit_is_the_start_offset_rule(u, shift, kept):
    """The check keeps the seed within max(1e-3 dex, 10 u) of the start offset, and the floor
    alone without an uncertainty (atmodeller); beyond it the run seeds at the start state."""
    config = _config(seed_at='reference')
    row = _start_row()
    _outgas(config, row, _RefChemistry(check_shift=shift, u=u))
    assert row['T_O_seed'] == (T_REF if kept else T0)
    assert row['O_kg_seed'] == pytest.approx(_o_at(T_REF if kept else T0), rel=1e-15)


@pytest.mark.parametrize('exc', [RuntimeError, ValueError])
def test_reference_seed_raises_when_the_start_state_seed_also_fails(exc):
    """With the reference seed and the start-state seed both failing, nothing is left: raise."""
    config = _config(seed_at='reference')
    chem = _RefChemistry(fail=(1, 2), exc=exc)
    with pytest.raises(RuntimeError, match='start state') as err:
        _outgas(config, _start_row(), chem)
    assert 'solve 1' in str(err.value)
    assert len(chem.calls) == 2


@pytest.mark.parametrize(
    ('T', 'expected'), [(T0, T0), (500.0, 700.0)], ids=['hot', 'below-floor']
)
def test_start_mode_seeds_once_at_the_start_state(T, expected):
    """O_seed_at = 'start' makes one buffered solve of the start row with configured
    condensates; T_O_seed is the solve temperature, T_magma clipped to outgas.T_floor."""
    config = _config(seed_at='start', module='atmodeller')
    chem, row = _RefChemistry(), _start_row(T_magma=T)
    _outgas(config, row, chem)
    assert chem.calls == [('user_constant', T, 0.6, True)]
    assert row['T_O_seed'] == expected
    assert row['O_kg_seed'] == pytest.approx(_o_at(expected), rel=1e-15)


@pytest.mark.parametrize('T_seed', [1800.0, 2600.0])
def test_the_reference_seed_takes_the_configured_temperature(T_seed):
    """O_seed_T sets the temperature of the seed solves, its mass and T_O_seed."""
    config = _config(seed_at='reference')
    config.planet.elements.O_seed_T = T_seed
    chem, row = _RefChemistry(), _start_row()
    _outgas(config, row, chem)
    assert [c[1] for c in chem.calls] == [T_seed, T_seed, T0]
    assert row['T_O_seed'] == T_seed
    assert row['O_kg_seed'] == pytest.approx(_o_at(T_seed), rel=1e-15)
    assert abs(_o_at(T_seed) / _o_at(T_REF) - 1.0) > 1e-2


@pytest.mark.parametrize('seed', [0.0, float('nan'), float('inf'), -1.0])
@pytest.mark.parametrize(('resume', 'initial'), [(True, True), (True, False), (False, False)])
def test_a_seed_due_after_the_start_of_a_run_raises_before_any_solve(resume, initial, seed):
    """Resume and evolution need a valid seed: a new one would restore escaped O."""
    config = _config(seed_at='reference')
    config.params.resume = resume
    chem, row = _RefChemistry(), _start_row(O_kg_seed=seed, O_kg_total=1.0e18, O_res=3.0)
    before = repr(row)
    advice = r'O_kg_seed.*Start a new run\. With .*O_mode = "kg", a resumed run keeps the O of its last row'
    with pytest.raises(RuntimeError, match=advice):
        _outgas(config, row, chem, initial=initial)
    assert chem.calls == [] and repr(row) == before
    row = _start_row(O_kg_seed=O_SEED, O_kg_total=O_SEED)
    _outgas(config, row, chem, initial=False)
    assert [c[0] for c in chem.calls] == ['from_O_budget']


@pytest.mark.parametrize(('res', 'warns'), [(1e-9, False), (1e-2, True)])
def test_reference_mode_checks_row_zero_closure_not_the_start_offset(caplog, res, warns):
    """Row 0 and the init calls after a reference seed differ from the start offset by
    design: no start-offset line; the O closure of row 0 is still checked."""
    config = _config(seed_at='reference')
    chem, row = _RefChemistry(res=res), _start_row()
    with caplog.at_level(logging.INFO, logger=LOG):
        _outgas(config, row, chem)
        row0 = caplog.text
        _outgas(config, row, chem)
    assert 'start offset by' not in caplog.text
    assert ('O closure' in row0) is warns
    assert f'{ROW0_MOVE:+.3f} dex' in row0


@pytest.mark.parametrize(
    ('fail', 'before', 'status'),
    [((1,), 1, 1), ((1,), 0, 0), ((1, 2), 1, 27)],
    ids=['recovered', 'recovered-from-0', 'both-fail'],
)
def test_a_recovered_reference_seed_leaves_the_status_it_found(tmp_path, fail, before, status):
    """A solve that writes status 27 and raises, then a start-state seed that works, leaves
    the status as before the seed; when the start-state seed fails too, 27 stays."""
    dirs = {'output': str(tmp_path)}
    UpdateStatusfile(dirs, before)
    config = _config(seed_at='reference')
    raises = pytest.raises(RuntimeError) if status == 27 else contextlib.nullcontext()
    with (
        raises,
        patch('proteus.outgas.wrapper._solve_chemistry', _RefChemistry(fail=fail)),
    ):
        run_outgassing(dirs, config, row := _start_row(), initial=True)
    assert ReadStatus(tmp_path) == status
    seeded = (row.get('O_kg_seed', 0.0) > 0.0, row.get('T_O_seed'))
    assert seeded == ((True, T0) if status != 27 else (False, None))  # no seed stored


def test_a_reference_seed_that_falls_back_checks_the_start_offset(caplog):
    """After a fallback the seed is made at the start state, so the init calls that follow
    report a move from the start offset, as with O_seed_at = 'start'."""
    config = _config(seed_at='reference')
    chem, row = _RefChemistry(fail=(1,)), _start_row()
    with caplog.at_level(logging.INFO, logger=LOG):
        _outgas(config, row, chem)
        _outgas(config, row, chem)
    assert row['T_O_seed'] == T0
    warned = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any('start offset by 5.000e-01' in r.getMessage() for r in warned)


def test_the_reference_seed_keeps_condensates_off_when_the_config_has_them_off():
    """With atmodeller condensates off in the config, every solve runs without them and the
    flag stays off after the seed."""
    config = _config(seed_at='reference', module='atmodeller')
    config.outgas.atmodeller.include_condensates = False
    chem = _RefChemistry()
    _outgas(config, _start_row(), chem)
    assert [c[3] for c in chem.calls] == [False] * 3
    assert config.outgas.atmodeller.include_condensates is False


def test_a_fallback_at_a_start_temperature_equal_to_t_ref_still_warns(caplog):
    """With T0 equal to O_seed_T, a failed reference seed is not told apart from a reference
    seed by T_O_seed; the fallback itself logs its WARNING when it seeds at the start state."""
    config = _config(seed_at='reference')
    chem, row = _RefChemistry(fail=(1,)), _start_row(T_magma=T_REF)
    with caplog.at_level(logging.WARNING, logger=LOG):
        _outgas(config, row, chem)
    assert len(caplog.messages) == 1 and 'seeding at the start state' in caplog.messages[0]
    assert row['T_O_seed'] == T_REF
    assert chem.calls[-1] == ('user_constant', T_REF, 0.6, True)


@pytest.mark.parametrize('version', ['3.0', '3.1', '3.2'])
def test_resume_requires_the_original_implicit_source(tmp_path, version):
    """A fixed offset must not become an oxygen inventory by omission."""
    record = tmp_path / 'init_coupler.toml'
    record.write_text(f'config_version = "{version}"\n[planet]\nmass_tot = 1.0\n')
    path = tmp_path / 'config.toml'
    path.write_text('config_version = "3.4"\n')
    with pytest.raises(ValueError, match='user_constant') as exc:
        fo2_start.check_resume_oxygen(_config(), path, tmp_path)
    assert 'O_mode' not in str(exc.value)
    path.write_text('[planet]\nfO2_source = "user_constant"\n')
    fo2_start.check_resume_oxygen(_config(source='user_constant'), path, tmp_path)
    path.write_text('[planet]\nfO2_source = "from_O_budget"\n')
    with pytest.raises(ValueError, match='O_kg_seed'):
        fo2_start.check_resume_oxygen(_config(), path, tmp_path)


@pytest.mark.parametrize('record', [None, '[bad', '', 'planet = 1', 'config_version = "9"'])
def test_resume_requires_explicit_oxygen_when_record_is_ambiguous(tmp_path, record):
    """Both settings must be explicit without a readable oxygen record."""
    if record is not None:
        (tmp_path / 'init_coupler.toml').write_text(record)
    path = tmp_path / 'config.toml'
    source = 'planet.fO2_source = "from_O_budget"\n'
    mode = 'planet.elements.O_mode = "ic_chemistry"\n'
    for text, key in [('', 'fO2_source'), (source, 'O_mode'), (mode, 'fO2_source')]:
        path.write_text(text)
        with pytest.raises(ValueError, match=key) as exc:
            fo2_start.check_resume_oxygen(_config(), path, tmp_path)
        assert str(tmp_path / 'init_coupler.toml') in str(exc.value)
    path.write_text(source + mode)
    fo2_start.check_resume_oxygen(_config(), path, tmp_path)


@pytest.mark.parametrize('version', ['3.2', '3.3', '3.4'])
def test_resume_preserves_an_explicit_budget_mode(tmp_path, version):
    """An explicit oxygen mass must not turn into a chemistry seed by omission."""
    saved = tmp_path / 'init_coupler.toml'
    source = 'planet.fO2_source = "from_O_budget"\n'
    saved.write_text(f'config_version = "{version}"\n{source}planet.elements.O_mode = "kg"')
    path = tmp_path / 'config.toml'
    path.write_text(source)
    with pytest.raises(ValueError, match='kg') as exc:
        fo2_start.check_resume_oxygen(_config(), path, tmp_path)
    assert 'fO2_source' not in str(exc.value)
    path.write_text(source + 'planet.elements.O_mode = "ic_chemistry"')
    with pytest.raises(ValueError, match='O_kg_seed'):
        fo2_start.check_resume_oxygen(_config(), path, tmp_path)
    saved.write_text('config_version = "3.4"\n')
    path.write_text('')
    fo2_start.check_resume_oxygen(_config(), path, tmp_path)


def test_resume_requires_each_implicit_oxygen_setting_to_match(tmp_path):
    """Distinguish a change by default from a request for a missing oxygen seed."""
    sources = st.sampled_from(['user_constant', 'from_O_budget', 'from_mantle_redox'])
    modes = st.sampled_from(['ic_chemistry', 'kg', 'ppmw', 'FeO_mantle_wt_pct'])
    record = tmp_path / 'init_coupler.toml'
    request = tmp_path / 'request.toml'

    @given(sources, modes, sources, modes, st.booleans(), st.booleans())
    @settings(deadline=None)
    def compare(old, old_mode, new, new_mode, set_source, set_mode):
        """Compare a saved law with the choices in a resume file."""
        record.write_text(
            f'config_version = "3.4"\nplanet.fO2_source = "{old}"\n'
            f'planet.elements.O_mode = "{old_mode}"\n'
        )
        source = f'planet.fO2_source = "{new}"\n' if set_source else ''
        mode = f'planet.elements.O_mode = "{new_mode}"\n' if set_mode else ''
        request.write_text(source + mode)
        config = _config(
            source=new if set_source else 'from_O_budget',
            O_mode=new_mode if set_mode else 'ic_chemistry',
        )
        original = record.read_bytes()
        seeded = old == 'from_O_budget' and old_mode == 'ic_chemistry'
        wants_seed = (not set_source or new == 'from_O_budget') and (
            not set_mode or new_mode == 'ic_chemistry'
        )
        if (not set_source and old != 'from_O_budget') or (
            not set_mode and old_mode != 'ic_chemistry'
        ):
            with pytest.raises(ValueError, match='requested defaults change'):
                fo2_start.check_resume_oxygen(config, request, tmp_path)
        elif wants_seed and not seeded:
            with pytest.raises(ValueError, match='supplies no initial O_kg_seed'):
                fo2_start.check_resume_oxygen(config, request, tmp_path)
        else:
            fo2_start.check_resume_oxygen(config, request, tmp_path)
        assert record.read_bytes() == original

    compare()


@pytest.mark.parametrize('version', ['3.3', CURRENT_CONFIG_VERSION])
def test_a_record_without_oxygen_settings_uses_the_budget(tmp_path, version):
    """From 3.3 to the current version an omitted source means the free oxygen budget."""
    (tmp_path / 'init_coupler.toml').write_text(f'config_version = "{version}"\n')
    request = tmp_path / 'request.toml'
    request.write_text('')
    fo2_start.check_resume_oxygen(_config(), request, tmp_path)
    with pytest.raises(ValueError, match='from_O_budget') as exc:
        fo2_start.check_resume_oxygen(_config(source='user_constant'), request, tmp_path)
    assert 'O_mode' not in str(exc.value)


@pytest.mark.parametrize('header', ['', 'config_version = "9.9"\n'])
def test_recorded_oxygen_choices_do_not_need_a_version(tmp_path, header):
    """The version supplies missing values only."""
    saved = tmp_path / 'init_coupler.toml'
    request = tmp_path / 'request.toml'
    request.write_text('')
    text = header + 'planet.elements.O_mode = "ic_chemistry"\n'
    saved.write_text(text + 'planet.fO2_source = "from_O_budget"')
    fo2_start.check_resume_oxygen(_config(), request, tmp_path)
    saved.write_text(text + 'planet.fO2_source = "user_constant"')
    with pytest.raises(ValueError, match='user_constant'):
        fo2_start.check_resume_oxygen(_config(), request, tmp_path)
    saved.write_text(text)
    with pytest.raises(ValueError, match='Cannot determine'):
        fo2_start.check_resume_oxygen(_config(), request, tmp_path)


@pytest.mark.parametrize('version', ['3.2', '"3.2"'])
def test_unreadable_request_cannot_authorise_a_change(tmp_path, version):
    """Both version spellings supply the fixed offset when the request is absent."""
    (tmp_path / 'init_coupler.toml').write_text(f'config_version = {version}\n')
    with pytest.raises(ValueError, match='user_constant') as exc:
        fo2_start.check_resume_oxygen(_config(), tmp_path / 'missing.toml', tmp_path)
    assert 'O_mode' not in str(exc.value)


@pytest.mark.parametrize('text', ['planet = 1', 'planet.elements = 1'])
def test_bad_request_tables_cannot_authorise_a_change(tmp_path, text):
    """Name the malformed request before any write to the saved run."""
    request = tmp_path / 'request.toml'
    request.write_text(text)
    with pytest.raises(ValueError, match='request.toml') as exc:
        fo2_start.check_resume_oxygen(_config(), request, tmp_path)
    assert 'planet.elements' in str(exc.value)


@pytest.mark.parametrize('key, value', [('fO2_source', '"bogus"'), ('elements.O_mode', '999')])
def test_bad_saved_oxygen_values_are_never_recommended(tmp_path, key, value):
    """An invalid oxygen setting cannot serve as advice for a restart."""
    saved = tmp_path / 'init_coupler.toml'
    request = tmp_path / 'request.toml'
    request.write_text('')
    saved.write_text(f'config_version = "3.4"\nplanet.{key} = {value}\n')
    with pytest.raises(ValueError, match='Cannot determine') as exc:
        fo2_start.check_resume_oxygen(_config(), request, tmp_path)
    message = str(exc.value).replace(str(saved), '')
    assert value.strip('"') not in message
    request.write_text(
        'planet.' + key + ' = "' + ('user_constant' if key == 'fO2_source' else 'kg') + '"'
    )
    config = _config(source='user_constant') if key == 'fO2_source' else _config(O_mode='kg')
    fo2_start.check_resume_oxygen(config, request, tmp_path)


def test_malformed_elements_preserve_the_recorded_oxygen_source(tmp_path):
    """A fixed offset supplies no seed even if the elements table is unreadable."""
    record = tmp_path / 'init_coupler.toml'
    saved = 'planet.fO2_source = "user_constant"\nplanet.elements = 1\n'
    record.write_text(saved)
    request = tmp_path / 'request.toml'
    request.write_text(
        'planet.fO2_source = "from_O_budget"\nplanet.elements.O_mode = "ic_chemistry"\n'
    )
    with pytest.raises(ValueError, match='supplies no initial O_kg_seed'):
        fo2_start.check_resume_oxygen(_config(), request, tmp_path)
    assert record.read_text() == saved


@pytest.mark.physics_invariant
@pytest.mark.parametrize('temperature', [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_invalid_start_temperature_never_reaches_the_seed_solve(temperature):
    """The magma temperature must be finite and above 0 K before the first solve."""
    row = _start_row(T_magma=temperature)
    solve = MagicMock()
    with pytest.raises(RuntimeError, match='T_magma must be finite and above 0 K') as exc:
        fo2_start.seed_call(_config(), row, solve)
    assert f'got {temperature} K' in str(exc.value)
    solve.assert_not_called()


def test_malformed_saved_elements_cannot_supply_a_default_mode(tmp_path):
    """An invalid elements table leaves the oxygen mode unknown even with a version."""
    saved = (
        'config_version = "3.2"\nplanet.fO2_source = "user_constant"\nplanet.elements = false\n'
    )
    record = tmp_path / 'init_coupler.toml'
    record.write_text(saved)
    request = tmp_path / 'request.toml'
    request.write_text('')
    with pytest.raises(ValueError, match='Cannot determine the oxygen law') as exc:
        fo2_start.check_resume_oxygen(_config(source='user_constant'), request, tmp_path)
    assert 'planet.elements.O_mode' in str(exc.value)
    assert record.read_text() == saved


@pytest.mark.parametrize(
    'source, mode, text',
    [
        ('user_constant', 'ic_chemistry', '['),
        ('from_mantle_redox', 'ic_chemistry', ''),
        ('user_constant', 'ppmw', ''),
        ('user_constant', 'FeO_mantle_wt_pct', ''),
    ],
)
def test_resume_accepts_the_recorded_law_without_an_override(tmp_path, source, mode, text):
    """An empty or unreadable request cannot override an explicit saved oxygen law."""
    saved = f'planet.fO2_source = "{source}"\nplanet.elements.O_mode = "{mode}"\n'
    record = tmp_path / 'init_coupler.toml'
    record.write_text(saved)
    request = tmp_path / 'request.toml'
    request.write_text(text)
    config = _config(source=source, O_mode=mode)
    fo2_start.check_resume_oxygen(config, request, tmp_path)
    assert (config.planet.fO2_source, config.planet.elements.O_mode) == (source, mode)
    assert record.read_text() == saved


@pytest.mark.physics_invariant
def test_positive_temperature_below_one_kelvin_seeds_at_the_floor():
    """A positive magma temperature below the floor still permits a seed solve."""
    config = _config()
    row = _start_row(T_magma=0.5)
    solve = MagicMock(side_effect=lambda state: state.update(O_kg_total=O_SEED))
    fo2_start.seed_call(config, row, solve)
    solve.assert_called_once_with(row)
    assert row['T_O_seed'] == config.outgas.T_floor
    assert row['O_kg_seed'] == O_SEED


def _resume_files(tmp_path, record, request):
    """Write the stored record and the input file of a resume; return the 2 path arguments."""
    (tmp_path / 'init_coupler.toml').write_text(record)
    (tmp_path / 'request.toml').write_text(request)
    return tmp_path / 'request.toml', tmp_path


@pytest.mark.parametrize('stated', [True, False], ids=['key stated', 'key omitted'])
@pytest.mark.parametrize('requested', FO2_MODELS)
@pytest.mark.parametrize('stored', FO2_MODELS)
def test_a_resume_keeps_the_iw_buffer_of_the_stored_run(tmp_path, stored, requested, stated):
    """Every IW offset of one helpfile has one reference: a resume with another
    ``outgas.iw_buffer`` stops, names both buffers and leaves the record as it is."""
    record = f'config_version = "3.4"\noutgas.iw_buffer = "{stored}"\n'
    request = f'outgas.iw_buffer = "{requested}"\n' if stated else ''
    paths = _resume_files(tmp_path, record, request)
    config = _config()
    config.outgas.iw_buffer = requested
    if requested == stored:
        fo2_start.check_resume_buffer(config, *paths)
    else:
        with pytest.raises(ValueError, match=f'set outgas.iw_buffer = "{stored}"') as exc:
            fo2_start.check_resume_buffer(config, *paths)
        assert f'"{requested}"' in str(exc.value)
    assert (tmp_path / 'init_coupler.toml').read_text() == record


@pytest.mark.parametrize('version', ['3.1', '3.2', '3.3', '3.4'])
@pytest.mark.parametrize('table', ['', 'outgas.module = "calliope"\n'])
def test_a_record_without_the_buffer_key_counts_as_sastre27(tmp_path, version, table):
    """A run stored without ``outgas.iw_buffer`` at version 3.1 to 3.4 used the Hirschmann
    (2021) fit at 1 bar, which is sastre27: the default resumes it, another buffer does not."""
    paths = _resume_files(tmp_path, f'config_version = "{version}"\n{table}', '')
    config = _config()
    config.outgas.iw_buffer = 'fischer'
    with pytest.raises(ValueError, match='set outgas.iw_buffer = "sastre27"') as exc:
        fo2_start.check_resume_buffer(config, *paths)
    assert 'requests "fischer"' in str(exc.value)
    config.outgas.iw_buffer = 'sastre27'
    assert fo2_start.check_resume_buffer(config, *paths) is None


@pytest.mark.parametrize(
    'record',
    [
        'config_version = "3.0"\n',
        '',
        '[bad',
        'outgas = 1',
        'config_version = "9"\n',
        'config_version = "3.4"\noutgas.iw_buffer = "bogus"\n',
        'config_version = "3.4"\noutgas.iw_buffer = 999\n',
        'config_version = "3.4"\noutgas = 1\n',
    ],
)
def test_a_record_with_an_unknown_buffer_needs_the_key_in_the_input_file(tmp_path, record):
    """At version 3.0 the buffer followed the CALLIOPE of that time, and a damaged record names
    none: only an input file that states ``outgas.iw_buffer`` can resume such a run."""
    config = _config()
    config.outgas.iw_buffer = 'oneill'
    with pytest.raises(ValueError, match='Cannot determine the IW buffer') as exc:
        fo2_start.check_resume_buffer(config, *_resume_files(tmp_path, record, ''))
    assert str(tmp_path / 'init_coupler.toml') in str(exc.value)
    stated = _resume_files(tmp_path, record, 'outgas.iw_buffer = "oneill"\n')
    assert fo2_start.check_resume_buffer(config, *stated) is None


@pytest.mark.parametrize(
    'request_text', ['outgas = 1\n', 'outgas.iw_buffer = "bogus"\n', '[bad']
)
def test_a_damaged_input_file_cannot_name_the_buffer_of_an_unknown_record(
    tmp_path, request_text
):
    """Only a valid ``outgas.iw_buffer`` in the input file replaces a buffer that the record
    does not name: a damaged table, an unknown name and an unreadable file stop the resume."""
    record = 'config_version = "3.0"\n'
    paths = _resume_files(tmp_path, record, request_text)
    with pytest.raises(ValueError, match='Cannot determine the IW buffer'):
        fo2_start.check_resume_buffer(_config(), *paths)
    assert (tmp_path / 'init_coupler.toml').read_text() == record
