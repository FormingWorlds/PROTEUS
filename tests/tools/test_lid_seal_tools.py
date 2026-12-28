"""Unit tests for the lid seal tools in ``tools/verification/lid_seal/``.

The data tools run on small synthetic run folders: the closing row is the first active row, the
data extractor keeps the closing row and the 13 after it and every 5th row before closure, the
ensemble tool writes the superheat offset and the end values of each start. The number check runs
on the real pages and the stored rows, and finds a wrong digit on each page. The replay tools need the full tutorial
runs and have no stored input small enough for a unit test.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

# The shared set-up replays 451 steps: 5 s, but over 30 s on a loaded machine.
pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

_DIR = Path(__file__).resolve().parents[2] / 'tools' / 'verification' / 'lid_seal'


def _load(name: str):
    """Load a script of the folder; its sibling imports resolve from the folder."""
    sys.path.insert(0, str(_DIR))
    try:
        spec = importlib.util.spec_from_file_location(f'{name}_uut', _DIR / f'{name}.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(_DIR))
    return module


def _run(folder: Path, n=30, close=12, h2o=1.0, superheat=None):
    """A run folder with ``n`` rows whose seal is active from row ``close`` on."""
    folder.mkdir()
    t = np.arange(n) * 100.0
    data = {
        'Time': t, 'Phi_global': np.linspace(0.5, 0.1, n), 'M_mantle': np.full(n, 4e24),
        'R_int': np.full(n, 6.4e6), 'gravity': np.full(n, 9.8), 'T_magma': np.linspace(3000, 1500, n),
        'fO2_shift_IW_derived': np.full(n, 2.0), 'M_atm': np.full(n, 1e19),
        'seal_active': (np.arange(n) >= close).astype(float), 'H2O_kg_atm': h2o * (1 + t / 1e4),
        'H2O_mol_atm': np.full(n, 3.0), 'CO2_kg_atm': np.zeros(n),
        'H2O_kg_sealed': np.where(np.arange(n) >= close, 5e18, 0.0),
        'H2O_kg_eq': np.where(np.arange(n) >= close, 4e18, 0.0),
        'esc_step_kg': np.full(n, 1e10), 'esc_rate_total': np.full(n, 1e3),
        'seal_delta': np.full(n, 6e4), 'seal_phi_top': np.zeros(n), 'P_surf': 1.0 + t / 1e4,
        'H2O_kg_liquid': np.full(n, 5e18), 'H2_kg_atm': np.full(n, h2o), 'CO_kg_atm': np.ones(n),
    }  # fmt: skip
    pd.DataFrame(data).to_csv(folder / 'runtime_helpfile.csv', sep=' ', index=False)
    planet = '' if superheat is None else f'delta_T_super = {superheat!r}\n'
    (folder / 'init_coupler.toml').write_text(f'[planet]\n{planet}')
    return folder


def test_the_closing_row_is_the_first_active_row_and_a_run_without_one_is_refused(tmp_path):
    """The closing row is the first row with the seal active; a run that never closes is refused."""
    runs = _load('_runs')
    seal = runs.read_run(_run(tmp_path / 'a', close=7))
    assert runs.closing_row(seal) == 7
    with pytest.raises(ValueError, match='never closes'):
        runs.closing_row(runs.read_run(_run(tmp_path / 'b', close=99)))


def test_the_data_extractor_keeps_the_closing_rows_and_thins_the_span_before(tmp_path):
    """The extractor keeps the rows around the closing and thins the rows before it."""
    tool = _load('extract_data')
    seal, off, hold = (_run(tmp_path / name) for name in ('seal', 'off', 'hold'))
    tool.main(
        [
            str(seal),
            str(off),
            str(hold),
            str(tmp_path / 'out'),
            '--commit',
            'abc',
            '--aragog',
            'def',
            '--calliope',
            '1',
        ]
    )
    rows = pd.read_csv(tmp_path / 'out' / 'tutorial_closing_rows.csv', comment='#')
    assert list(rows['row']) == list(range(12, 26))
    assert 'H2O_kg_sealed' in rows and 'CO2_kg_atm' not in rows  # zero on the closing row
    water = pd.read_csv(tmp_path / 'out' / 'tutorial_water.csv', comment='#')
    assert list(water['Time'] / 100) == [0, 5, 10, *range(12, 30)]
    head = (tmp_path / 'out' / 'tutorial_water.csv').read_text().splitlines()[0]
    assert 'PROTEUS commit abc, aragog commit def, CALLIOPE 1.' in head
    ends = pd.read_csv(tmp_path / 'out' / 'tutorial_end_rows.csv', comment='#')
    assert list(ends['run']) == ['seal', 'seal', 'open']
    assert list(ends['Time']) == [1200.0, 2900.0, 2900.0]
    assert ends['P_surf'].tolist() == pytest.approx([1.12, 1.29, 1.29])
    assert list(ends.columns[1:3]) == ['Time', 'Phi_global']


def test_the_ensemble_writes_the_superheat_offset_and_refuses_unpaired_starts(tmp_path):
    """The ensemble writes the superheat offset of each paired start and refuses an unpaired start."""
    tool = _load('ensemble')
    v = 500.0 + 5e-10
    s, o = _run(tmp_path / 's', superheat=v, h2o=2.0), _run(tmp_path / 'o', superheat=v)
    out = tmp_path / 'e.csv'
    tool.main(
        [str(out), '--commit', 'abc', '--aragog', 'def', '--calliope', '1', f'k1={s},{o}']
    )
    d = pd.read_csv(out, comment='#', float_precision='round_trip')
    assert d['dT'].item() == v - 500.0 and d['t_close'].item() == pytest.approx(1200.0)
    assert d['seal_atm'].item() == 2.0 * d['open_atm'].item()
    other = _run(tmp_path / 'p', superheat=500.0)
    with pytest.raises(AssertionError, match='other superheats'):
        tool.main(
            [
                str(out),
                '--commit',
                'abc',
                '--aragog',
                'def',
                '--calliope',
                '1',
                f'k1={s},{other}',
            ]
        )


DOCS = _DIR.parents[2] / 'docs'


@pytest.fixture(scope='module')
def number_check():
    """The number check and the values of its page fragments, without the convergence table."""
    tool = _load('check_numbers')
    env = tool.run_blocks((DOCS / tool.TUTORIAL).read_text())[1]
    return tool, tool.NO_TABLE | tool.page_values(env)


def test_every_number_of_the_lid_seal_pages_has_a_check_that_passes(number_check):
    """No number and no printed block of the 3 pages is wrong or without a check."""
    tool, _ = number_check
    faults, count = tool.check(DOCS, table=False)
    assert faults == []
    assert count > 400  # an empty page or a pattern that finds nothing also has no fault


@pytest.mark.parametrize(
    ('page', 'right', 'wrong', 'fault'),
    [
        ('Tutorials/lid_seal.md', 'holds 0.57 % less', 'holds 0.58 % less', '0.58: less is'),
        ('Tutorials/lid_seal.md', '65999 W', '65989 W', '65989: f_skin is'),
        ('Explanations/lid_seal.md', '8.8\\times10^{14}', '8.8\\times10^{15}', 'h2_open is'),
        ('Explanations/lid_seal.md', 'less than 3 %', 'less than 4 %', '4: carbon_gap is'),
        ('Explanations/lid_seal.md', 'in 3 cases', 'in 4 cases', "not on the page: 'in 3 cases'"),
        ('Validation/outgas/lid_seal.md', 'span 2.5 yr', 'span 2.6 yr', 'old_close_span is'),
        ('Validation/outgas/lid_seal.md', 'relative 1e-9 for', 'relative 1e-7 for', 'no check for 1e-7'),
        ('Validation/outgas/lid_seal.md', '$\\Phi$ = 0.2 and', '$\\Phi$ = 0.4 and', 'listed'),
        ('Validation/outgas/lid_seal.md', 'at least 10 times', 'at least 20 times', '20: hold_'),
        ('Validation/outgas/lid_seal.md', 'the PALEOS v2 tables', 'the PALEOS v3 tables', 'for 3'),
        ('Explanations/lid_seal.md', '$8.8\\times', '$-8.8\\times', '-8.8\\times10^{14}: h2_open'),
        ('Explanations/lid_seal.md', 'CO$_2$ masses', 'CO$_3$ masses', "NAMES: 'CO$_3$'"),
    ],
    ids=['run', 'hand', 'power', 'limit', 'count', 'spread', 'tolerance', 'setting']
    + ['bound', 'version', 'sign', 'formula'],
)  # fmt: skip
def test_one_wrong_digit_on_a_page_is_a_fault(number_check, page, right, wrong, fault):
    """One changed digit gives a fault that names the number, and the page has none before it."""
    tool, values = number_check
    text = (DOCS / page).read_text()
    assert right in text
    assert tool.page_faults(page, text, values)[0] == []
    faults, _ = tool.page_faults(page, text.replace(right, wrong), values)
    assert any(fault in f for f in faults), faults


def test_a_wrong_digit_in_a_printed_block_and_an_unlisted_number_are_faults(
    number_check, tmp_path
):
    """A wrong digit in the output of a tutorial block and a new number both fail the tool."""
    tool, _ = number_check
    for name in tool.RULES:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        text = (DOCS / name).read_text()
        text = text.replace('closed at 29310 yr', 'closed at 29311 yr')
        text = text.replace("on['Time'] / 1e3, on", "on['Time'] / 1e2, on")  # code of a plot
        text = text.replace('at 1 AU', '<!-- at 1 AU -->')
        text = text.replace('## The leak stops at the floor of the end state', '')
        (tmp_path / name).write_text(text + '\nA new sentence with 77 rows and .75 kg.\n')
    faults, _ = tool.check(tmp_path, table=False)
    assert sum('code numbers' in f and '7.5 6 1e2 1e3' in f for f in faults) == 1
    assert sum("not on the page: 'at 1 AU'" in f for f in faults) == 1
    assert sum("no section 'The leak stops at the floor" in f for f in faults) == 1
    assert sum('no check for .75' in f for f in faults) == len(tool.RULES)
    assert sum('block prints' in f and '29311' in f for f in faults) == 1
    assert sum('no check for 77' in f for f in faults) == len(tool.RULES)
    assert tool.main(['--docs', str(tmp_path), '--no-table']) == 1


def test_a_code_block_that_prints_needs_its_output_on_the_page():
    """The output of each block has its own text block; one that is missing is a pair with ''.

    A text block is never run as code, nor is a python block that saves a plot or edits a config.
    """
    tool = _load('check_numbers')
    assert tool.run_blocks('```text\nprint(1)\n```\n')[0] == [('', 'print(1)\n')]
    code = "```python\nprint('{}')\n```\n"
    page = code.format('a') + code.format('b') + '```text\nb\n```\n' + code.format('c')
    pairs, _ = tool.run_blocks(page)
    assert pairs == [('a\n', ''), ('b\n', 'b\n'), ('c\n', '')]
    assert tool.run_blocks(code.format('savefig') + code.format('tomlkit'))[0] == []


def test_a_message_at_the_import_of_proteus_is_no_output_of_a_block(
    number_check, monkeypatch, tmp_path, capsys
):
    """The Julia set-up can print while PROTEUS loads, for example when it waits for a lock."""
    tool, _ = number_check
    (tmp_path / 'proteus.py').write_text("print('Waiting for lock')\n")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, 'proteus')
    page = "```python\nimport proteus\nprint('b')\n```\n```text\nb\n```\n"
    assert tool.run_blocks(page)[0] == [('b\n', 'b\n')]
    assert 'Waiting for lock' in capsys.readouterr().out  # the stand-in was loaded


def test_the_stored_helpfiles_take_the_last_row_of_each_run_from_its_own_row(number_check):
    """The open run has its own melt fraction, and the seal run keeps it on every row."""
    tool, _ = number_check
    csv = 'tutorial_end_rows.csv'
    ends = pd.read_csv(tool.DATA / csv, comment='#')
    ends.loc[ends['run'] == 'open', 'Phi_global'] = 0.1234
    read = tool._read
    with patch.object(tool, '_read', lambda name: ends if name == csv else read(name)):
        runs = tool.stored_helpfiles()
    assert runs['open']['Phi_global'].iloc[-1] == pytest.approx(0.1234)
    assert runs['seal']['Phi_global'].iloc[-1] == pytest.approx(0.0503, abs=1e-4)
    assert runs['seal']['Phi_global'].notna().all()


def test_the_bound_of_the_held_run_is_a_lower_limit_and_no_rounded_value(number_check):
    """A ratio of 9.6 to the run that keeps its gas does not pass as 'at least 10 times'."""
    tool, values = number_check
    env = tool.run_blocks((DOCS / tool.TUTORIAL).read_text())[1]
    page = (DOCS / tool.VALIDATION).read_text()
    read = tool._read
    water = read('tutorial_water.csv')
    water.loc[water.index[-1], 'hold_atm'] = water['seal_atm'].iloc[-1] / 9.6
    with patch.object(tool, '_read', lambda name: water if 'water' in name else read(name)):
        changed = tool.page_values(env)
    assert values['hold_bound'] == '10'
    faults, _ = tool.page_faults(tool.VALIDATION, page, tool.NO_TABLE | changed)
    assert len(faults) == 2 and all('below 10' in f for f in faults)
    # The ratio itself is no value that a page can print
    assert not tool.agrees('9.6', changed['hold_bound'])
    water.loc[water.index[-1], ['seal_atm', 'hold_atm']] = 10.0, 1.0
    with patch.object(tool, '_read', lambda name: water if 'water' in name else read(name)):
        # Exactly 10 times is at least 10 times
        assert tool.page_values(env)['hold_bound'] == '10'


def test_a_block_on_a_page_without_run_code_is_read_as_text(number_check):
    """Only the tutorial runs its blocks; on the other pages their numbers need a check too."""
    tool, values = number_check
    for name in ('Explanations/lid_seal.md', tool.VALIDATION):
        text = (DOCS / name).read_text() + '\n```text\nheld: 42 kg in CO$_{5}$\n```\n'
        faults, _ = tool.page_faults(name, text, values)
        assert sum('no check for 42' in f for f in faults) == 1
        assert sum('no check for 5' in f for f in faults) == 1


def test_the_table_values_are_the_errors_of_the_convergence_test(monkeypatch):
    """Each column of the convergence table has its definition, on a code with a known error."""
    from tests.outgas import test_lid_seal_convergence as conv

    tool = _load('check_numbers')
    ref = np.array([3.0, 5.0, 2.0, 1.0, 3.0, 6.0])  # 3 masses in the atmosphere, 3 held
    err = np.array([0.36, 0.2, 0.0, 0.2, 0.5, 0.6])  # at 120 steps, first order
    monkeypatch.setattr(conv, 'ATM0', {'H2O': 1.0, 'CO2': 1.0, 'N2': 1.0})
    monkeypatch.setattr(conv, '_reference', lambda tau: ref)
    monkeypatch.setattr(conv, '_code', lambda tau, n: ref + err * 120 / n * (tau / 1e7))
    v = tool.table_values()
    assert v['coarse7'] == pytest.approx(0.09)  # atmospheric H2O: 0.36 / (3 + 1)
    assert v['fine7'] == pytest.approx(0.0225)
    assert v['cut7'] == pytest.approx(4.0)
    assert v['mass7'] == pytest.approx(0.2)  # held H2O, not divided by the inventory
    assert v['water_slow'] == pytest.approx(0.12)
    assert v['held_gas_max'] == pytest.approx([0.5 / 3.0, 0.1])  # held CO2, N2
    assert v['co2_moved'] == pytest.approx(100.0 * 0.2 / 4.0)  # 0.2 of the 4 that moved
    assert v['coarse_max'] == v['coarse7']
    assert v['mass6'] == pytest.approx(0.02)
    assert v['co2_held3'] == pytest.approx(0.5 / 3.0 * 1e-4)
    assert v['co2_held4'] == pytest.approx(0.5 / 3.0 * 1e-3)
    assert np.isnan(v['n2_entries']).all()  # held H2O has the largest error here
    err[3], err[5] = 0.02, 1.2
    assert tool.table_values()['n2_entries'] == pytest.approx([0.2e-4, 0.2e-3])
    err[0] = 1.2  # now an atmospheric mass has the largest error
    assert np.isnan(tool.table_values()['n2_entries']).all()


def test_the_convergence_text_names_its_gases_and_an_upper_limit():
    """The text gives N2 for the largest entries, CO2 beside it, and a limit above the error."""
    tool = _load('check_numbers')
    page = (DOCS / tool.VALIDATION).read_text()
    values = {
        'n2_entries': np.array([1.898e-3, 1.862e-3]), 'co2_held3': 1.869e-3,
        'co2_held4': 1.832e-3, 'coarse_max': 4.410e-5,
    }  # fmt: skip
    rules = [r for r in tool.TABLE if 'entries' in r or 'at most' in r]
    assert {name for r in rules for _, name in tool.FIELD.findall(r)} == set(values)
    assert tool.apply_rules(page, rules, values)[0] == []
    # A rounded value below the error is no upper limit, and another gas has its own error
    low = page.replace('at most $4.5\\times', 'at most $4.4\\times')
    assert any(
        '4.4\\times10^{-5}: coarse_max' in f for f in tool.apply_rules(low, rules, values)[0]
    )
    swapped = values | {'co2_held4': 1.862e-3}
    assert any('co2_held4 is' in f for f in tool.apply_rules(page, rules, swapped)[0])


def test_a_printed_number_agrees_at_its_own_precision():
    """The last printed digit sets the tolerance; a limit is the closest one above the value."""
    tool = _load('check_numbers')
    assert tool.agrees('0.57', 0.5671) and not tool.agrees('0.57', 0.5751)
    assert tool.agrees('8.8\\times10^{14}', 8.846e14) and not tool.agrees('8.8', 8.86)
    assert tool.agrees('1.730', np.array([1.7297, 1.7302]))
    assert not tool.agrees('1.730', np.array([1.7290, 1.7310]))  # the mean alone agrees
    assert not tool.agrees('-10^{-20}', 1e-20) and tool.agrees('.75', 0.75)
    assert not tool.agrees('0.57', 0.57502)  # just past the rounding midpoint
    assert tool.agrees('3', 2.6, limit=True) and not tool.agrees('3', 3.0, limit=True)
    assert not tool.agrees('4', 2.6, limit=True) and not tool.agrees('2', 2.6, limit=True)
    assert tool.agrees('10^{-5}', 4.4e-6, limit=True)
    assert not tool.agrees('10^{-4}', 4.4e-6, limit=True)
    assert tool.agrees('26.12.28', '26.12.28') and not tool.agrees('26.12.2', '26.12.28')


def test_a_number_of_the_page_is_a_number_of_the_tests_only_when_it_is_equal():
    """Units are converted, a near value or a version does not pass."""
    tool = _load('check_numbers')
    page = 'within 0.005 percentage points, 100 kyr, 0.201 and CALLIOPE 1.2.3'
    points, time, near, version = tool.numbers(page)
    assert tool.in_tests(page, points, {5e-5}) and not tool.in_tests(page, points, {5.01e-5})
    assert tool.in_tests(page, time, {1e5}) and tool.in_tests(page, time, {100.0})
    assert not tool.in_tests(page, near, {0.2})
    assert not tool.in_tests(page, version, {1.2, 1.0})
