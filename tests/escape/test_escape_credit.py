"""Escape credit, the floor-deleted column and the escape-balance check of desiccation.

Floor sequences run through the real run_escape on synthetic states built from the case 32
row: fixed escape rates, and after each step the atmosphere is set to a fixed fraction of
each total and a derived O total is written back, stand-ins for the outgassing solve.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

DATA = Path(__file__).resolve().parents[1] / 'data' / 'escape' / 'o_trace_case32'

# reservoir, outgas module, fO2 source, sequence, verdict with a credit min(drop, cap) and no
# floor term, verdict of check_desiccation
VERDICTS = [
    ('pxuv', 'atmodeller', 'from_O_budget', 'S2', True, True),
    ('pxuv', 'atmodeller', 'from_O_budget', 'S2+Orate', True, True),
    ('pxuv', 'atmodeller', 'from_O_budget', 'S3', False, True),
    ('pxuv', 'atmodeller', 'from_O_budget', 'S2 fatm0.1', False, False),
    ('pxuv', 'atmodeller', 'from_O_budget', 'bigO', False, False),
    ('pxuv', 'calliope', 'from_O_budget', 'S2', True, True),
    ('pxuv', 'calliope', 'from_O_budget', 'S2+Orate', True, True),
    ('pxuv', 'calliope', 'from_O_budget', 'S3', False, True),
    ('pxuv', 'calliope', 'from_O_budget', 'S2 fatm0.1', False, False),
    ('pxuv', 'calliope', 'from_O_budget', 'bigO', False, False),
    ('pxuv', 'calliope', 'user_constant', 'S2', True, True),
    ('pxuv', 'calliope', 'user_constant', 'S2+Orate', True, True),
    ('pxuv', 'calliope', 'user_constant', 'S3', True, True),
    ('pxuv', 'calliope', 'user_constant', 'S2 fatm0.1', False, False),
    ('pxuv', 'calliope', 'user_constant', 'bigO', False, False),
    ('pxuv', 'atmodeller', 'from_mantle_redox', 'S2', True, True),
    ('pxuv', 'atmodeller', 'from_mantle_redox', 'S2+Orate', True, True),
    ('pxuv', 'atmodeller', 'from_mantle_redox', 'S3', True, True),
    ('pxuv', 'atmodeller', 'from_mantle_redox', 'S2 fatm0.1', False, False),
    ('pxuv', 'atmodeller', 'from_mantle_redox', 'bigO', False, False),
    ('outgas', 'atmodeller', 'from_O_budget', 'S2', True, True),
    ('outgas', 'atmodeller', 'from_O_budget', 'S2+Orate', True, True),
    ('outgas', 'atmodeller', 'from_O_budget', 'S3', False, True),
    ('outgas', 'atmodeller', 'from_O_budget', 'S2 fatm0.1', False, False),
    ('outgas', 'atmodeller', 'from_O_budget', 'bigO', True, True),
    ('outgas', 'calliope', 'from_O_budget', 'S2', False, True),
    ('outgas', 'calliope', 'from_O_budget', 'S2+Orate', True, True),
    ('outgas', 'calliope', 'from_O_budget', 'S3', False, True),
    ('outgas', 'calliope', 'from_O_budget', 'S2 fatm0.1', False, False),
    ('outgas', 'calliope', 'from_O_budget', 'bigO', True, True),
    ('outgas', 'calliope', 'user_constant', 'S2', True, True),
    ('outgas', 'calliope', 'user_constant', 'S2+Orate', True, True),
    ('outgas', 'calliope', 'user_constant', 'S3', False, True),
    ('outgas', 'calliope', 'user_constant', 'S2 fatm0.1', False, False),
    ('outgas', 'calliope', 'user_constant', 'bigO', False, False),
    ('outgas', 'atmodeller', 'from_mantle_redox', 'S2', True, True),
    ('outgas', 'atmodeller', 'from_mantle_redox', 'S2+Orate', True, True),
    ('outgas', 'atmodeller', 'from_mantle_redox', 'S3', False, True),
    ('outgas', 'atmodeller', 'from_mantle_redox', 'S2 fatm0.1', False, False),
    ('outgas', 'atmodeller', 'from_mantle_redox', 'bigO', False, False),
    ('bulk', 'atmodeller', 'from_O_budget', 'S2', True, True),
    ('bulk', 'atmodeller', 'from_O_budget', 'S2+Orate', True, True),
    ('bulk', 'atmodeller', 'from_O_budget', 'S3', False, True),
    ('bulk', 'atmodeller', 'from_O_budget', 'S2 fatm0.1', True, True),
    ('bulk', 'atmodeller', 'from_O_budget', 'bigO', True, True),
    ('bulk', 'calliope', 'from_O_budget', 'S2', False, True),
    ('bulk', 'calliope', 'from_O_budget', 'S2+Orate', True, True),
    ('bulk', 'calliope', 'from_O_budget', 'S3', False, True),
    ('bulk', 'calliope', 'from_O_budget', 'S2 fatm0.1', False, True),
    ('bulk', 'calliope', 'from_O_budget', 'bigO', True, True),
    ('bulk', 'calliope', 'user_constant', 'S2', True, True),
    ('bulk', 'calliope', 'user_constant', 'S2+Orate', True, True),
    ('bulk', 'calliope', 'user_constant', 'S3', False, True),
    ('bulk', 'calliope', 'user_constant', 'S2 fatm0.1', True, True),
    ('bulk', 'calliope', 'user_constant', 'bigO', False, False),
    ('bulk', 'atmodeller', 'from_mantle_redox', 'S2', True, True),
    ('bulk', 'atmodeller', 'from_mantle_redox', 'S2+Orate', True, True),
    ('bulk', 'atmodeller', 'from_mantle_redox', 'S3', False, True),
    ('bulk', 'atmodeller', 'from_mantle_redox', 'S2 fatm0.1', True, True),
    ('bulk', 'atmodeller', 'from_mantle_redox', 'bigO', False, False),
]
SEQUENCES = {
    'S2': (
        {'H': 4e16, 'C': 3e16, 'N': 2e16, 'S': 2e16, 'O': 5e15},
        {'H': 6e4, 'C': 2e4, 'N': 1e4, 'S': 1e4},
        0.9,
    ),
    'S2+Orate': (
        {'H': 4e16, 'C': 3e16, 'N': 2e16, 'S': 2e16, 'O': 5e15},
        {'H': 6e4, 'C': 2e4, 'N': 1e4, 'S': 1e4, 'O': 1e4},
        0.9,
    ),
    'S3': (
        {'H': 2e16, 'C': 1.3e16, 'N': 1.3e16, 'S': 1.3e16, 'O': 5e15},
        {'H': 9.7e4, 'C': 1e3, 'N': 1e3, 'S': 1e3},
        0.9,
    ),
    'S2 fatm0.1': (
        {'H': 4e16, 'C': 3e16, 'N': 2e16, 'S': 2e16, 'O': 5e15},
        {'H': 6e4, 'C': 2e4, 'N': 1e4, 'S': 1e4},
        0.1,
    ),
    'bigO': (
        {'H': 4e16, 'C': 3e16, 'N': 2e16, 'S': 2e16, 'O': 3e17},
        {'H': 6e4, 'C': 2e4, 'N': 1e4, 'S': 1e4},
        0.9,
    ),
}


@pytest.fixture(scope='module')
def base_config():
    from proteus.config import read_config_object

    return read_config_object(str(DATA / 'config.toml'))


def _config(base, reservoir, module='atmodeller', source='from_O_budget'):
    import attrs

    z = attrs.evolve(base.escape.zephyrus, scheme='dispatcher' if reservoir == 'pxuv' else 'el')
    return attrs.evolve(
        base,
        escape=attrs.evolve(base.escape, zephyrus=z, reservoir=reservoir),
        outgas=attrs.evolve(base.outgas, module=module),
        planet=attrs.evolve(base.planet, fO2_source=source),
    )


def _row(totals, fatm):
    from proteus.utils.constants import element_list

    hf = {
        k: (0.0 if v is None else v)
        for k, v in json.loads((DATA / 'row.json').read_text()).items()
    }
    for e in element_list:
        hf[f'{e}_kg_total'] = hf[f'{e}_kg_atm'] = hf[f'esc_rate_{e}'] = 0.0
    for e, v in totals.items():
        hf[f'{e}_kg_total'], hf[f'{e}_kg_atm'] = v, fatm * v
    for k in list(hf):
        if k.endswith(('_kg_solid', '_kg_trapped', '_kg_liquid_held', '_kg_condensed_held')):
            hf[k] = 0.0
    hf.update(M_vol_initial=0.0, esc_kg_cumulative=0.0, M_desiccated=0.0)
    return hf


def _steps(monkeypatch, cfg, hf, rates, steps, dt, fatm):
    """Run escape steps; returns the sum of min(drop of the totals, capped loss)."""
    import proteus.escape.wrapper as W
    from proteus.outgas.wrapper import outgassing_derives_o_kg_total
    from proteus.utils.constants import element_list

    def set_rates(*a, **k):
        hf.update({f'esc_rate_{e}': r for e, r in rates.items()})
        hf['esc_rate_total'] = sum(rates.values())

    seen = {}
    orig = W.calc_new_elements

    def record(*a, **k):
        seen['cap'] = k['esc_mass']
        return orig(*a, **k)

    monkeypatch.setattr(W, 'run_escape_module', set_rates)
    monkeypatch.setattr(W, 'calc_new_elements', record)
    o_start, capped = hf.get('O_kg_total', 0.0), 0.0
    for _ in range(steps):
        before = W.readable_total(hf)
        try:
            W.run_escape(cfg, hf, dt=dt)
        except RuntimeError as exc:
            pytest.fail(f'a floor step stopped: {exc}')
        capped += max(0.0, min(before - W.readable_total(hf), seen['cap']))
        if outgassing_derives_o_kg_total(cfg):
            hf['O_kg_total'] = o_start
        for e in element_list:
            hf[f'{e}_kg_atm'] = fatm * hf[f'{e}_kg_total']
    return capped


@pytest.mark.physics_invariant
def test_the_credit_counts_escape_alone_and_the_column_the_floor(monkeypatch, base_config):
    """pxuv step: the H share is held to its atmosphere, so the shares fill less than the
    cap, and the floor deletes C. Credit plus column equal the drop of the totals."""
    import proteus.escape.wrapper as W

    cfg = _config(base_config, 'pxuv')
    hf = _row({'H': 1e20, 'C': 1.002e16, 'O': 1e18}, 0.0)
    hf.update(H_kg_atm=1e14, C_kg_atm=5e15, O_kg_atm=1e17)
    before = W.readable_total(hf)
    _steps(monkeypatch, cfg, hf, {'H': 9e4, 'C': 1e4}, 1, 1e2, 0.0)
    drop = before - W.readable_total(hf)
    assert hf['C_kg_floor_deleted'] > 0.0
    assert hf['esc_kg_floor_deleted'] == pytest.approx(hf['C_kg_floor_deleted'], rel=1e-15)
    assert hf['esc_kg_cumulative'] + hf['esc_kg_floor_deleted'] == pytest.approx(
        drop, rel=1e-12
    )
    assert hf['esc_step_kg'] == hf['esc_kg_cumulative']


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('reservoir', 'module', 'source', 'seq', 'nofloor_ok', 'ok'), VERDICTS)
def test_the_desiccation_verdicts_of_the_floor_sequences(
    monkeypatch, base_config, reservoir, module, source, seq, nofloor_ok, ok
):
    """40 steps of 3000 yr; the verdict of check_desiccation, and with a credit that holds
    floor mass up to the cap and no floor term, against the pinned table. Where only the
    floor term turns the verdict, the floor removed 34 to 61 % of the lost mass."""
    import proteus.escape.wrapper as W
    from proteus.outgas.trapping import derived_total_elements
    from proteus.outgas.wrapper import check_desiccation

    cfg = _config(base_config, reservoir, module, source)
    totals, rates, fatm = SEQUENCES[seq]
    hf = _row(totals, fatm)
    capped = _steps(monkeypatch, cfg, hf, rates, 40, 3e3, fatm)
    nofloor = dict(hf, esc_kg_cumulative=capped, esc_kg_floor_deleted=0.0)
    assert (check_desiccation(cfg, nofloor), check_desiccation(cfg, hf)) == (nofloor_ok, ok)
    booked = sum(hf[f'{e}_kg_floor_deleted'] for e in 'HOCNS')
    assert hf['esc_kg_floor_deleted'] == pytest.approx(booked, rel=1e-12, abs=1.0)
    if 'O' in derived_total_elements(cfg):
        assert hf['O_kg_floor_deleted'] == 0.0
    if reservoir != 'pxuv' and ok and not nofloor_ok:
        share = hf['esc_kg_floor_deleted'] / (hf['M_vol_initial'] - W.readable_total(hf))
        assert 0.34 <= share <= 0.61


def test_the_verdict_table_changes_only_toward_desiccation():
    """13 sequences turn to desiccated with the floor term, 11 of them with the outgas or
    bulk reservoir; none turns the other way."""
    flips = [v for v in VERDICTS if v[4] != v[5]]
    assert len(VERDICTS) == 60 and len(flips) == 13
    assert sum(v[0] != 'pxuv' for v in flips) == 11
    assert all(not nofloor_ok and ok for *_, nofloor_ok, ok in flips)


def test_the_column_starts_at_zero_with_the_escape_baseline(monkeypatch, base_config):
    """The first escape step resets the column with M_vol_initial and esc_kg_cumulative."""
    cfg = _config(base_config, 'outgas')
    hf = _row({'H': 4e20, 'C': 3e20}, 0.5)
    hf['esc_kg_floor_deleted'] = 5e15
    _steps(monkeypatch, cfg, hf, {'H': 1e3}, 1, 1e2, 0.5)
    assert hf['esc_kg_floor_deleted'] == 0.0
    assert hf['esc_kg_cumulative'] > 0.0


def test_a_frozen_step_books_no_floor_mass(monkeypatch, base_config):
    """With the atmosphere frozen the floor is off: C below mass_thresh loses only its escape
    share, and nothing is booked."""
    import proteus.escape.wrapper as W

    cfg = _config(base_config, 'outgas')
    hf = _row({'H': 4e20, 'C': 5e15}, 0.5)
    monkeypatch.setattr(
        W, 'run_escape_module', lambda *a, **k: hf.update(esc_rate_H=1e3, esc_rate_total=1e3)
    )
    W.run_escape(cfg, hf, dt=1e2, atmosphere_only=True)
    assert hf['esc_kg_floor_deleted'] == 0.0
    assert hf['C_kg_total'] > 4.9e15  # escape only; the floor would leave 0


def test_the_column_below_the_element_columns_is_an_error():
    """The column holds every booked element column; a smaller value raises."""
    from types import SimpleNamespace

    from proteus.escape.wrapper import book_floor_deleted

    cfg = SimpleNamespace(
        outgas=SimpleNamespace(module='atmodeller'),
        planet=SimpleNamespace(fO2_source='from_O_budget'),
    )
    hf = {'H_kg_total': 1e18, 'H_kg_floor_deleted': 1e15, 'esc_kg_floor_deleted': 0.0}
    with pytest.raises(RuntimeError, match='esc_kg_floor_deleted'):
        book_floor_deleted(cfg, hf, {'H': 1e18}, {'H': (0.0, 0.0)})
    hf['esc_kg_floor_deleted'] = 1e15
    assert book_floor_deleted(cfg, hf, {'H': 1e18}, {'H': (0.0, 0.0)}) is None
    hf['esc_kg_floor_deleted'] = float('nan')  # a non-finite column counts 0
    with pytest.raises(RuntimeError, match='esc_kg_floor_deleted'):
        book_floor_deleted(cfg, hf, {'H': 1e18}, {'H': (0.0, 0.0)})
    hf['H_kg_floor_deleted'] = float('nan')  # a non-finite element column skips the check
    assert book_floor_deleted(cfg, hf, {'H': 1e18}, {'H': (0.0, 0.0)}) is None


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('lost', 'floor', 'ok'),
    [
        (2.7e16, 1e16, False),
        (2.4e16, 1e16, True),
        (2.0e16, float('nan'), False),
        (1.4e16, 0.0, True),
    ],
)
def test_the_balance_check_adds_the_floor_column_outside_the_slack(lost, floor, ok):
    """Refuse when lost - floor > 1.5 esc_kg_cumulative + 1e3 kg (credit 1e16 kg): a loss of
    2.7e16 kg with 1e16 kg floored is refused, though 1.5 (credit + floor) is 3e16 kg; a
    non-finite column counts as 0."""
    from types import SimpleNamespace

    from proteus.outgas.wrapper import check_desiccation
    from proteus.utils.constants import element_list

    cfg = SimpleNamespace(outgas=SimpleNamespace(mass_thresh=1e16))
    hf = {f'{e}_kg_total': 0.0 for e in element_list}
    hf.update(
        M_vol_initial=lost, esc_kg_cumulative=1e16, esc_kg_floor_deleted=floor, M_desiccated=0.0
    )
    assert check_desiccation(cfg, hf) is ok
    assert check_desiccation(cfg, dict(hf, esc_kg_floor_deleted=0.0)) is (lost <= 1.5e16 + 1e3)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('reservoir', ['pxuv', 'outgas', 'bulk'])
def test_floor_deleted_oxygen_of_the_dummy_outgassing_is_booked(
    monkeypatch, base_config, reservoir
):
    """The dummy outgassing keeps the O total that escape leaves, so the O the floor deletes
    is lost mass: the credit and esc_kg_floor_deleted explain the whole loss."""
    import proteus.escape.wrapper as W

    cfg = _config(base_config, reservoir, 'dummy', 'user_constant')
    totals, rates, fatm = SEQUENCES['S3']
    hf = _row(totals, fatm)
    _steps(monkeypatch, cfg, hf, rates, 40, 3e3, fatm)
    lost = hf['M_vol_initial'] - W.readable_total(hf)
    assert hf['O_kg_total'] == 0.0
    assert hf['esc_kg_cumulative'] + hf['esc_kg_floor_deleted'] == pytest.approx(lost, rel=1e-9)


def test_a_total_raised_to_its_unreachable_mass_gets_no_credit(monkeypatch, base_config):
    """A C total below its trapped mass, an accounting fault upstream of escape, rises to it
    in the step: the escaped mass is negative, the credit is 0 and the step neither stops
    nor repairs the fault."""
    import proteus.escape.wrapper as W

    cfg = _config(base_config, 'outgas')
    hf = _row({'H': 4e20, 'C': 1e15}, 0.5)
    hf['C_kg_trapped'] = 2e15
    monkeypatch.setattr(
        W, 'run_escape_module', lambda *a, **k: hf.update(esc_rate_H=1e3, esc_rate_total=1e3)
    )
    try:
        W.run_escape(cfg, hf, dt=1e2)
    except RuntimeError as exc:
        pytest.fail(f'a rising total stopped the step: {exc}')
    assert hf['C_kg_total'] == pytest.approx(2e15, rel=1e-12)
    assert hf['esc_step_kg'] == 0.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('reservoir', ['outgas', 'pxuv'])
def test_rock_vapour_gives_the_floor_no_mass(monkeypatch, base_config, reservoir):
    """At escape the rock-element totals are 0 (the vapourisation step resets them) while
    Si is in the atmosphere: Si takes no share and no floor deletion, and the column holds
    the floor-deleted C alone."""
    cfg = _config(base_config, reservoir)
    hf = _row({'H': 1e20, 'C': 1.00001e16, 'O': 1e18}, 0.0)
    hf.update(H_kg_atm=1e14, C_kg_atm=5e15, O_kg_atm=1e17, Si_kg_atm=5e15, Si_kg_total=0.0)
    _steps(monkeypatch, cfg, hf, {'H': 9e4, 'C': 1e4, 'Si': 1e4}, 1, 1e2, 0.0)
    assert hf['Si_kg_total'] == 0.0
    assert hf['C_kg_floor_deleted'] > 0.0
    assert hf['esc_kg_floor_deleted'] == pytest.approx(hf['C_kg_floor_deleted'], rel=1e-15)


@pytest.mark.physics_invariant
def test_a_wipe_after_a_floor_sequence_is_refused(monkeypatch, base_config, caplog):
    """After 2 steps in which the floor deleted C, N and S, an upstream failure empties the
    1.4e16 kg of H left: the floor column does not hold that mass, so the check refuses."""
    import logging

    from proteus.outgas.wrapper import check_desiccation

    cfg = _config(base_config, 'outgas')
    totals, rates, fatm = SEQUENCES['S3']
    hf = _row(totals, fatm)
    _steps(monkeypatch, cfg, hf, rates, 2, 3e3, fatm)
    assert hf['H_kg_total'] > cfg.outgas.mass_thresh
    assert hf['esc_kg_floor_deleted'] > 2e16
    for e in 'HCNS':
        hf[f'{e}_kg_total'] = hf[f'{e}_kg_atm'] = 0.0
    with caplog.at_level(logging.ERROR):
        assert check_desiccation(cfg, hf) is False
    assert 'unexplained by cumulative escape' in caplog.text


@pytest.mark.parametrize(('m_init', 'ok'), [(3.4e16, True), (3.6e16, False)])
def test_the_balance_check_takes_both_ledgers_off_the_loss(m_init, ok):
    """M_desiccated and esc_kg_floor_deleted (1e16 kg each) both come off the lost mass,
    which then meets 1.5 times a credit of 1e16 kg."""
    from types import SimpleNamespace

    from proteus.outgas.wrapper import check_desiccation
    from proteus.utils.constants import element_list

    cfg = SimpleNamespace(outgas=SimpleNamespace(mass_thresh=1e16))
    hf = {f'{e}_kg_total': 0.0 for e in element_list}
    hf.update(
        M_vol_initial=m_init,
        esc_kg_cumulative=1e16,
        esc_kg_floor_deleted=1e16,
        M_desiccated=1e16,
    )
    assert check_desiccation(cfg, hf) is ok
    assert check_desiccation(cfg, dict(hf, M_desiccated=0.0)) is False


def _nitride_row(**row):
    """Nitride took 1.713 kg of O per kg from the silicate, more than all volatiles weigh [kg]."""
    from proteus.utils.constants import element_list

    hf = {f'{e}_kg_total': 0.0 for e in element_list}
    hf.update(
        H_kg_total=2.0e20, N_kg_total=2.0e21, O_kg_total=1.0e21, O_kg_from_silicate=3.4e21
    )
    return hf | row


def test_escape_adds_up_where_the_net_volatile_mass_is_below_0():
    """The volatiles less the O of the silicate can weigh less than 0. The first step sets the
    baseline, and later steps add to the escaped mass."""
    from unittest.mock import MagicMock

    import proteus.escape.wrapper as W

    config = MagicMock()
    config.escape.module = 'dummy'
    config.escape.dummy.rate = 1e9
    config.escape.effective_reservoir = 'bulk'
    config.outgas.mass_thresh = 1e10
    hf = _nitride_row()
    start = W.readable_total(hf)
    assert start == pytest.approx(-2.0e20)
    for n in (1, 2, 3):
        W.run_escape(config, hf, dt=1000.0, stellar_track=None)
        assert hf['M_vol_initial'] == pytest.approx(start, rel=1e-12)
        assert hf['esc_kg_cumulative'] == pytest.approx(n * hf['esc_step_kg'], rel=1e-9)
        assert start - W.readable_total(hf) == pytest.approx(hf['esc_kg_cumulative'], rel=1e-9)


@pytest.mark.parametrize(('escaped', 'ok'), [(1.0e20, True), (0.0, False)])
def test_the_balance_check_reads_a_baseline_below_0(escaped, ok):
    """A lost atmosphere needs escape to explain it, whatever the sign of the baseline."""
    from types import SimpleNamespace

    from proteus.outgas.wrapper import check_desiccation

    cfg = SimpleNamespace(outgas=SimpleNamespace(mass_thresh=1e16))
    hf = _nitride_row(H_kg_total=0.0, N_kg_total=0.0, O_kg_total=0.0, O_kg_from_silicate=1.0e20)
    hf.update(M_vol_initial=-1.0e18, esc_kg_cumulative=escaped)
    assert check_desiccation(cfg, hf) is ok
    assert check_desiccation(cfg, hf | {'M_vol_initial': 0.0}) is True  # 0: no baseline yet
