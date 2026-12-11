"""Tests for src/proteus/outgas/fo2_start.py and its calls in src/proteus/outgas/wrapper.py.

A run with ``planet.fO2_source = 'from_O_budget'`` and ``planet.elements.O_mode =
'ic_chemistry'`` starts at the offset ``outgas.fO2_shift_IW``: the first outgassing call
solves at that fixed offset and stores its O mass [kg] as ``O_kg_seed``, and every later
call conserves that budget less the escaped O. Invariants: the seed is taken once; the
seed is finite and positive; ``O_kg_total`` equals the seed right after the seed call and
after each init reset; the other modes never seed. Commands: docs/How-to/testing.md.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

pytest.importorskip('hypothesis')

from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from proteus.outgas import fo2_start
from proteus.outgas.wrapper import calc_target_elemental_inventories, run_outgassing
from proteus.utils.constants import gas_list

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

O_SEED = 6.96e21  # O mass of the CALLIOPE seed of a 5 M_E, IW-4 start [kg]


def _config(source='from_O_budget', O_mode='ic_chemistry', module='calliope', offset=-4.0):
    """Config with the fields the start mode reads; rtol and mass_thresh as in the defaults."""
    config = MagicMock()
    config.planet.fO2_source = source
    config.planet.elements.O_mode = O_mode
    config.planet.volatile_reservoir = 'mantle'
    config.outgas.module = module
    config.outgas.fO2_shift_IW = offset
    config.outgas.solver_rtol = 1e-4
    config.outgas.mass_thresh = 1e16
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

    def __init__(self, config, slope=-2.0e-3):
        self.config, self.slope, self.sources = config, slope, []

    def __call__(self, dirs, config, hf_row, *, initial):
        source = fo2_start.call_fO2_source(config, hf_row)
        self.sources.append(source)
        if source == 'user_constant':
            hf_row['O_kg_total'] = O_SEED * (1.0 + self.slope * (hf_row['T_magma'] - 3000.0))
        else:
            hf_row['fO2_shift_IW_derived'] = config.outgas.fO2_shift_IW + 2e-4
            hf_row['O_res'] = 1e-9 * hf_row['O_kg_total']
            hf_row['fO2_shift_uncertainty'] = 0.02


def _outgas(config, row, chem, *, initial=True):
    with patch('proteus.outgas.wrapper._solve_chemistry', chem):
        run_outgassing({}, config, row, initial=initial)


@pytest.mark.parametrize(
    ('source', 'O_mode', 'seed', 'due'),
    [
        ('from_O_budget', 'ic_chemistry', 0.0, True),
        ('from_O_budget', 'ic_chemistry', O_SEED, False),
        ('from_O_budget', 'ic_chemistry', float('nan'), True),
        ('from_O_budget', 'kg', 0.0, False),
        ('user_constant', 'ic_chemistry', 0.0, False),
        ('from_mantle_redox', 'ic_chemistry', 0.0, False),
    ],
    ids=['start-unseeded', 'start-seeded', 'start-nan-seed', 'kg-budget', 'buffered', 'redox'],
)
def test_seed_is_due_only_in_the_start_mode_before_a_seed(source, O_mode, seed, due):
    """Only from_O_budget with ic_chemistry and no positive seed solves at the fixed offset."""
    config, row = _config(source, O_mode), {'O_kg_seed': seed}
    assert fo2_start.seed_due(config, row) is due
    assert fo2_start.call_fO2_source(config, row) == ('user_constant' if due else source)


@settings(max_examples=60, deadline=None)
@given(seed=st.floats(allow_nan=True, allow_infinity=True))
def test_seed_is_due_for_every_seed_that_is_not_positive(seed):
    """Any seed that is not a positive number (0, negative, NaN) leaves the seed due."""
    due = fo2_start.seed_due(_config(), {'O_kg_seed': seed})
    assert due is (not seed > 0.0)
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
    config, chem = _config(), _Chemistry(_config())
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
    config, chem = _config(), _Chemistry(_config())
    row = _row(T_magma=2500.0, Time=1.0e3, O_kg_seed=O_SEED, O_kg_total=0.9 * O_SEED)
    _outgas(config, row, chem, initial=False)
    assert chem.sources == ['from_O_budget']
    assert row['O_kg_total'] == 0.9 * O_SEED
    assert row['O_kg_seed'] == O_SEED


def test_buffered_mode_never_seeds():
    """A user_constant run with ic_chemistry runs no seed and writes no seed column."""
    config, chem = _config(source='user_constant'), _Chemistry(_config(source='user_constant'))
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


def _check(row, *, initial=True, prev=float('nan'), config=None):
    fo2_start.check_conserving_call(
        config or _config(),
        row,
        initial=initial,
        prev_uncertainty=prev,
        O_budget=row['O_kg_total'],
    )


def _conserved(**extra):
    row = {'O_kg_seed': O_SEED, 'O_kg_total': O_SEED, 'O_res': 0.0, 'Time': 0.0}
    row.update({'fO2_shift_IW_derived': -4.0, 'fO2_shift_uncertainty': 0.02}, **extra)
    return row


@pytest.mark.parametrize('frac', [1.0, 0.01, 1e-4], ids=['seed', 'after-escape', 'small'])
def test_closure_warning_fires_above_ten_times_the_solver_bound(caplog, frac):
    """|O_res| above 10 rtol O_kg_total of the call warns, just below is silent; no atol term."""
    O_kg = frac * O_SEED
    bound = 10.0 * 1e-4 * O_kg  # [kg]
    with caplog.at_level(logging.WARNING, logger='fwl.proteus.outgas.fo2_start'):
        _check(_conserved(O_kg_total=O_kg, O_res=0.99 * bound))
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


@pytest.mark.parametrize('bad', [-1.0, float('nan'), float('inf')])
def test_conserving_call_refuses_an_o_total_that_is_not_finite_and_non_negative(bad):
    """An accepted conserving row holds a finite O_kg_total >= 0."""
    row = _conserved(O_kg_total=bad)
    with pytest.raises(RuntimeError, match='O_kg_total'):
        _check(row)
    assert row['O_kg_seed'] == O_SEED  # nothing was changed


def test_run_outgassing_checks_every_conserving_call_of_the_start_mode():
    """The wrapper runs the checks after each conserving call and passes the earlier uncertainty."""
    config, chem = _config(), _Chemistry(_config())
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
        _outgas(config, row, _Chemistry(config), initial=False)
    check.assert_not_called()
    store.assert_not_called()
    assert 'O_kg_seed' not in row


def test_seed_call_output_equals_the_buffered_call():
    """At the seed call the start mode writes the same row as user_constant with ic_chemistry."""
    rows = []
    for source in ('from_O_budget', 'user_constant'):
        config = _config(source=source)
        row = _row(T_magma=3000.0)
        _outgas(config, row, _Chemistry(config))
        row.pop('O_kg_seed', None)
        rows.append(row)
    assert rows[0].keys() == rows[1].keys()
    for k in rows[0]:
        a, b = rows[0][k], rows[1][k]
        assert (a == b) or (np.isnan(a) and np.isnan(b)), k


class _NoUncertainty(_Chemistry):
    """A module that computes no uncertainty, as atmodeller: it leaves the column as it finds it."""

    def __call__(self, dirs, config, hf_row, *, initial):
        u = hf_row['fO2_shift_uncertainty']
        super().__call__(dirs, config, hf_row, initial=initial)
        hf_row['fO2_shift_uncertainty'] = u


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
        _outgas(config, row, _NoUncertainty(config), initial=False)
    assert row['fO2_shift_uncertainty'] == 0.0
    assert all(np.isnan(u) for u in seen) and len(seen) == (
        source == 'from_O_budget' and seed > 0
    )
