"""Unit tests for the core split (outgas/core_split.py) on the real CALLIOPE split.

Invariants: per element ``<e>_kg_total == <e>_kg_bulk - <e>_kg_core`` exactly; the core share
of a constant mass-basis law is ``D M_core / (M_mantle + D M_core)``; an element not split keeps
its whole bulk in ``<e>_kg_total``; a resume with the split on refuses a row the split did not
write, and the row is not changed by the refusal.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from proteus.config._core_split import CoreSplit
from proteus.outgas.core_split import apply_core_split, check_core_ledger, check_resume

pytest.importorskip('calliope.core_split')

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# D chosen apart (and S above 1/F) so a swapped mass or element shows
CONSTANT_D = {'H': 30.0, 'C': 3.0, 'N': 0.5, 'S': 100.0}
M_CORE, M_MANTLE = 2.0e24, 4.0e24  # unequal, so M_core and M_mantle swapped give other shares
BULK = {'H': 6.0e21, 'C': 2.0e21, 'N': 1.0e20, 'S': 3.0e20}


def _config(**split):
    """A config stub with only the split section, which is all the split reads."""
    return SimpleNamespace(planet=SimpleNamespace(core_split=CoreSplit(enabled=True, **split)))


def _row():
    """A row after the budgets of an init pass: bulk totals and the solved masses."""
    row = {f'{el}_kg_total': m for el, m in BULK.items()}
    row.update(M_core=M_CORE, M_mantle=M_MANTLE, O_kg_total=7.0e20)
    return row


def _law_file(tmp_path, d=CONSTANT_D):
    """A CALLIOPE law file with a constant mass-basis D per element, in range everywhere."""
    lines = ['schema_version = 1', '[meta]', 'name = "constant-test"', 'placeholder = false']
    for el, value in d.items():
        lines += [
            f'[{el}]',
            'form = "log10_linear"',
            'quantity = "D"',
            'basis = "mass"',
            f'a = {math.log10(value)!r}',
            *(f'{k} = 0.0' for k in 'bcde'),
            'dIW_factor = 1.0',
            'eps = {}',
            'covariance = []',
            'P_range_GPa = [0.0, 1000.0]',
            'T_range_K = [100.0, 100000.0]',
            'dIW_range = [-20.0, 20.0]',
            'P_unit = "GPa"',
            'source = "constant law of the test"',
            'doi = "none"',
        ]
    path = tmp_path / 'laws.toml'
    path.write_text('\n'.join(lines) + '\n')
    return str(path)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_constant_law_core_share_is_the_single_stage_mass_balance(tmp_path):
    """A constant mass-basis D puts D M_core / (M_mantle + D M_core) of the bulk in the core.

    Single-stage mass balance (Suer et al. 2023, Front. Earth Sci., Eqs. 8 and 9). The shares
    0.9375, 0.6, 0.2 and 0.98039 of H, C, N, S rule out a swapped core and mantle mass
    (0.98361, 0.85714, 0.5, 0.99502).
    """
    row = _row()
    apply_core_split(_config(law_file=_law_file(tmp_path)), row)
    for el, d in CONSTANT_D.items():
        share = d * M_CORE / (M_MANTLE + d * M_CORE)
        swapped = d * M_MANTLE / (M_CORE + d * M_MANTLE)
        assert row[f'{el}_kg_core'] / BULK[el] == pytest.approx(share, rel=1e-10)
        assert abs(share - swapped) > 0.01
        assert row[f'{el}_kg_bulk'] == BULK[el]
        assert row[f'{el}_kg_total'] == BULK[el] - row[f'{el}_kg_core']
        assert row[f'{el}_core_split_oor'] == 0.0
    assert row['core_split_done'] == 1.0
    assert row['O_kg_total'] == 7.0e20  # rock O is not part of the split


@pytest.mark.physics_invariant
def test_element_not_split_keeps_its_bulk_and_a_named_law_wins_over_the_file(tmp_path):
    """Only the listed elements move to the core; laws by name replace the law file entry.

    S with the packaged Suer et al. 2017 law gives a share other than the constant D = 100.
    """
    row = _row()
    cfg = _config(elements=['H', 'S'], law_file=_law_file(tmp_path), laws={'S': 'suer2017_eq7'})
    apply_core_split(cfg, row)
    for el in ('C', 'N'):
        assert row[f'{el}_kg_core'] == 0.0
        assert row[f'{el}_kg_total'] == row[f'{el}_kg_bulk'] == BULK[el]
        assert row[f'{el}_core_split_oor'] == 0.0
    s_share = row['S_kg_core'] / BULK['S']
    assert 0.0 < s_share < 1.0
    assert abs(s_share - 100.0 * M_CORE / (M_MANTLE + 100.0 * M_CORE)) > 1e-3
    assert row['H_kg_core'] / BULK['H'] == pytest.approx(
        30.0 * M_CORE / (M_MANTLE + 30.0 * M_CORE)
    )
    for el in BULK:
        assert row[f'{el}_kg_total'] + row[f'{el}_kg_core'] == pytest.approx(
            BULK[el], rel=1e-15
        )


@pytest.mark.physics_invariant
def test_default_laws_flag_out_of_range_per_element():
    """At 60 GPa, 4000 K, IW-1 the default laws give an out-of-range flag per element.

    The flag of each element is the CALLIOPE flag of that element's law, so one law out of
    range does not mark the others.
    """
    from calliope.core_split import split_core_mantle

    row = _row()
    apply_core_split(_config(), row)
    _, _, flags = split_core_mantle(BULK, M_CORE, M_MANTLE, dIW=-1.0)
    for el in BULK:
        assert row[f'{el}_core_split_oor'] == float(flags[el]['out_of_range'])
        assert 0.0 <= row[f'{el}_kg_core'] <= BULK[el]
    assert len({row[f'{el}_core_split_oor'] for el in BULK}) == 2  # the flags differ


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('m_core', 'm_mantle'), [(0.0, 4e24), (2e24, 0.0), (math.nan, 4e24)])
def test_split_without_a_solved_structure_is_refused_and_changes_nothing(m_core, m_mantle):
    """No positive core or mantle mass in the row: refused, and the row keeps its budgets."""
    row = _row()
    row.update(M_core=m_core, M_mantle=m_mantle)
    keys = set(row)
    with pytest.raises(ValueError, match='needs a solved structure'):
        apply_core_split(_config(), row)
    assert set(row) == keys
    assert all(row[f'{el}_kg_total'] == m for el, m in BULK.items())


def test_split_off_leaves_the_row_unchanged():
    """With the split off the row is not touched, also without a solved structure."""
    row = {'H_kg_total': 1.0e21}
    off = SimpleNamespace(planet=SimpleNamespace(core_split=CoreSplit()))
    apply_core_split(off, row)
    assert row == {'H_kg_total': 1.0e21}
    check_resume(off, {'core_split_done': 0.0})


@pytest.mark.parametrize(
    'row',
    [{}, {'core_split_done': 0.0}, {'core_split_done': math.nan}],
    ids=['column missing', 'split not run', 'NaN'],
)
def test_resume_with_the_split_on_refuses_a_row_without_the_split(row):
    """A row without core_split_done = 1 is refused with the split on; the row is not changed."""
    before = dict(row)
    with pytest.raises(ValueError, match='started without the core split'):
        check_resume(_config(), row)
    assert row.keys() == before.keys()
    check_resume(_config(), {'core_split_done': 1.0})


def _ledger_row():
    """A row as the split leaves it: total equals bulk minus core for every element."""
    row = {'esc_kg_cumulative': 0.0}
    for el, m in BULK.items():
        core = 0.37 * m  # a share below 0.5, where core + total can miss the bulk by 1 ulp
        row.update({f'{el}_kg_bulk': m, f'{el}_kg_core': core, f'{el}_kg_total': m - core})
    return row


def _trapping_off(monkeypatch):
    """Trapping off, whatever the config stub holds."""
    monkeypatch.setattr('proteus.outgas.trapping.trapping_active', lambda config: False)


@pytest.mark.physics_invariant
def test_core_ledger_passes_a_row_the_split_wrote(monkeypatch):
    """A row with total = bulk - core and the core of the previous row passes both checks."""
    _trapping_off(monkeypatch)
    row = _ledger_row()
    check_core_ledger(_config(), row, None)
    check_core_ledger(_config(), row, dict(row))
    assert all(
        row[f'{el}_kg_total'] == row[f'{el}_kg_bulk'] - row[f'{el}_kg_core'] for el in BULK
    )


@pytest.mark.physics_invariant
def test_core_mass_that_moves_after_the_init_stage_is_refused(monkeypatch):
    """A core mass 1 ulp off the previous row after the init stage stops the run."""
    _trapping_off(monkeypatch)
    row, prev = _ledger_row(), _ledger_row()
    prev['N_kg_core'] = math.nextafter(prev['N_kg_core'], math.inf)
    with pytest.raises(RuntimeError, match='N_kg_core changed after the core split'):
        check_core_ledger(_config(), row, prev)
    check_core_ledger(_config(), row, None)  # in the init stage the core may move


@pytest.mark.physics_invariant
def test_total_that_is_not_bulk_minus_core_is_refused_without_escape(monkeypatch):
    """A total 1 ulp off bulk minus core stops a run without escape, trapping or condensate."""
    _trapping_off(monkeypatch)
    row = _ledger_row()
    row['C_kg_total'] = math.nextafter(row['C_kg_total'], 0.0)
    with pytest.raises(RuntimeError, match='C_kg_total .* is not bulk minus core'):
        check_core_ledger(_config(), row, None)


@pytest.mark.parametrize(
    'change',
    [
        {'esc_kg_cumulative': 1.0e15},
        {'S_kg_condensed': 2.0e18},
    ],
    ids=['escape', 'held condensate'],
)
def test_totals_that_escape_or_a_held_condensate_moves_are_not_checked(monkeypatch, change):
    """Escape or a held condensate of the element moves its total on purpose: no error."""
    _trapping_off(monkeypatch)
    row = _ledger_row()
    row.update(change)
    row['S_kg_total'] *= 0.9
    check_core_ledger(_config(), row, dict(row))
    assert row['S_kg_total'] != row['S_kg_bulk'] - row['S_kg_core']
    row['esc_kg_cumulative'], row['S_kg_condensed'] = 0.0, 0.0
    with pytest.raises(RuntimeError, match='S_kg_total'):
        check_core_ledger(_config(), row, None)


def test_totals_with_trapping_on_are_not_checked(monkeypatch):
    """Trapping moves the totals on purpose, so the total check is off; the core check stays."""
    monkeypatch.setattr('proteus.outgas.trapping.trapping_active', lambda config: True)
    row = _ledger_row()
    row['H_kg_total'] *= 0.5
    check_core_ledger(_config(), row, None)
    prev = dict(row, H_kg_core=row['H_kg_core'] * 2)
    with pytest.raises(RuntimeError, match='H_kg_core changed'):
        check_core_ledger(_config(), row, prev)


def test_core_ledger_with_the_split_off_checks_nothing():
    """With the split off a row without the split columns passes."""
    off = SimpleNamespace(planet=SimpleNamespace(core_split=CoreSplit()))
    check_core_ledger(off, {}, {})
