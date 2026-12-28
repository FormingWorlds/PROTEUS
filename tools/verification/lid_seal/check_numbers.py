"""Check every number that the lid seal pages print.

A number passes in one of 3 ways:

- it stands in a fragment of ``_page_rules.py``, and equals the value that this tool computes from
  the stored rows (``tests/data/lid_seal/``), the tutorial config or the code, to the last digit
  that the page prints;
- it stands in an output block of the tutorial that equals the output of the code above it; the
  numbers of the code are an ordered list in ``_page_rules.py``;
- it stands on the Validation page, in the ordered list of its section in ``_page_rules.py``, and
  is a number in the code of the tests that the section names. This shows that the test uses the
  number, not that the sentence gives it the right role.

A number that passes in none of these ways fails, and so does a fragment that is on no page. The
other digits of a fragment, for example ``the 2 atmospheres``, are only held to its text. A digit
in a formula or a unit must belong to a name of ``NAMES``. Not checked: dates, equation and table
numbers, links and references, and that a formula is the right one of the names.

Usage::

    python tools/verification/lid_seal/check_numbers.py [--docs docs] [--no-table]

``--no-table`` leaves out the table of the convergence section, which needs about 20 s.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import functools
import io
import itertools
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]

from _page_rules import (  # noqa: E402
    CODE_NUMBERS,
    NAMES,
    RULES,
    TABLE,
    TABLE_POWERS,
    TEST_NUMBERS,
)

DATA = ROOT / 'tests' / 'data' / 'lid_seal'
CONFIG = ROOT / 'input' / 'tutorials' / 'tutorial_lid_seal.toml'
TUTORIAL, VALIDATION = 'Tutorials/lid_seal.md', 'Validation/outgas/lid_seal.md'

NUMBER = re.compile(
    r'(?<![\w.^])-?(?:(?P<m>\d+(?:\.\d+)?) ?\\times ?)?10\^\{?(?P<e>-?\d+)\}?'
    r'|(?<![\w.^])(?:(?<![^\s$(\[`])-)?\.?\d+(?:\.\d+)*(?:e[-+]?\d+)?|(?<=PALEOS v)\d+'
)
NUMBER_TEXT = r'-?(?:\d+(?:\.\d+)? ?\\times ?)?10\^\{?-?\d+\}?|-?\d+(?:\.\d+)*(?:e[-+]?\d+)?'
FIELD = re.compile(r'<(below:)?([a-z]\w*)>')
NO_TABLE = {name: None for _, name in FIELD.findall(' '.join(TABLE))}
# A formula or a unit with a digit, in text or code form.
NAME = re.compile(
    r'[A-Z][A-Za-z]*\$_\d+\$[A-Z]?|[A-Za-z]*[A-Z]\d+[A-Z]?|\b(?:W|m|K)-\d+'
    r'|[\w}]+(?<!10)\$?\^\{?-?\d+\}?|\bM_\d|\blog\d+'
)
COMMENT = re.compile(r'(?s)<!--.*?-->')
# Text that holds digits but no quoted number: links, references, dates, indices, units.
LINK_TEXT = r'^\[\^.*$|\]\([^)\s]*\)|\[\^[^\]]*\]|\{ width.*?\}|https?://\S+'
LINK = re.compile(LINK_TEXT, re.M)
BLOCK = re.compile(r'(?s)```(?:python|text)\n.*?```')
MASKED = re.compile(
    LINK_TEXT + r'|\\\[1\\\]|\b\d{4}-\d\d-\d\d\b'
    r'|\((?:19|20)\d\d\)|\bEq\. \d+|\bTable \d+|_\{[^}\d]*\}|_\w+|(?<!10)\^\{?[-\d]+\}?'
    r'|\b(?:W|m|K)-\d',
    re.M,
)
TAU_FAST = 1.0e2  # leak time [yr] of the replay that the pages quote
UNITS = {' %': 1e-2, ' percentage points': 1e-2, ' kyr': 1e3, ' Myr': 1e6}


def parse(text: str) -> tuple[float, float]:
    """Value of a printed number and half a unit of its last printed digit.

    The unit of a bare power of 10 is the distance to the next lower power.
    """
    m = NUMBER.fullmatch(text)
    if m and m['e']:
        if not m['m']:
            power = 10.0 ** int(m['e'])
            return -power if text[0] == '-' else power, 0.45 * power
        mantissa, exponent = text[: m.end('m')], int(m['e'])
    else:
        mantissa, _, exponent = text.partition('e')
        exponent = int(exponent or 0)
    decimals = len(mantissa.partition('.')[2])
    return float(mantissa) * 10.0**exponent, 0.5 * 10.0 ** (exponent - decimals)


def agrees(text: str, value, limit: bool = False) -> bool:
    """Whether the printed number is ``value``, or its closest upper limit at the last digit.

    All values of an array must agree. ``None`` stands for a value that was not computed, and
    agrees with any number.
    """
    if value is None or isinstance(value, str):
        return value is None or text == value
    printed, half = parse(text)
    if limit:
        return value < printed <= value + 2.0 * half
    return bool(np.all(np.abs(printed - value) <= half * (1.0 + 1e-6)))


def _blank(m: re.Match) -> str:
    """Spaces in place of a match, so that the positions on the page stay."""
    return re.sub(r'[^\n]', ' ', m[0])


def numbers(page: str) -> list[re.Match]:
    """Every number of a page outside its masked parts."""
    return list(NUMBER.finditer(MASKED.sub(_blank, page)))


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, comment='#', float_precision='round_trip')


def stored_helpfiles() -> dict[str, pd.DataFrame]:
    """The stored rows under the helpfile names, for the seal run and the open run."""
    water, close = _read('tutorial_water.csv'), _read('tutorial_closing_rows.csv')
    ends = _read('tutorial_end_rows.csv')
    names = {'seal_atm': 'H2O_kg_atm', 'seal_held': 'H2O_kg_sealed', 'seal_eq': 'H2O_kg_eq'}
    on = water.rename(columns=names).merge(close[['Time', 'CO2_kg_sealed']], how='left')
    off = water[['Time']].assign(H2O_kg_atm=water['open_atm'])
    ends_on = ends[ends['run'] == 'seal'].drop(columns=['run', 'Phi_global'])
    ends_off = ends[ends['run'] == 'open'].drop(columns='run')
    return {
        'seal': on.merge(ends_on, on='Time', how='left'),
        'open': off.merge(ends_off, on='Time', how='left'),
    }


def run_blocks(page: str) -> tuple[list[tuple[str, str]], dict]:
    """Run the python blocks of the tutorial on the stored rows, in a temporary folder.

    Returns the pairs (output, text on the page) and the variables of the blocks.
    """
    import proteus  # noqa: F401  the Julia set-up can print here, outside a block

    env, output, pairs, runs = {}, '', [], stored_helpfiles()
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        for run, folder in (('seal', 'tutorial_lid_seal'), ('open', 'tutorial_lid_seal_off')):
            path = Path('output', folder, 'runtime_helpfile.csv')
            path.parent.mkdir(parents=True)
            runs[run].to_csv(path, sep=' ', index=False, na_rep='nan')
        for kind, body in re.findall(r'(?s)```(python|text)\n(.*?)```', page):
            if kind == 'text':
                pairs.append((output, body))
                output = ''
                continue
            pairs += [(output, '')] if output else []  # printed, but no block on the page
            output = ''
            if 'savefig' not in body and 'tomlkit' not in body:
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    exec(body, env)
                output = out.getvalue()
    return pairs + ([(output, '')] if output else []), env


@functools.cache
def fast_replay() -> np.ndarray:
    """Held water, its floor and the water in the atmosphere [kg] of the replay at ``TAU_FAST``.

    One column per held step of the stored seal run; takes about 5 s.
    """
    from tests.outgas import test_lid_seal_tutorial as tut

    water = _read('tutorial_water.csv')
    held = water[water['seal_active'] > 0.5]
    return tut._replay(tut._config(solubility=True, tau_leak=TAU_FAST), held).T


def lid_values(block_env: dict) -> dict:
    """Values of the rows that the tutorial builds by hand.

    Times [yr], temperatures [K], fluxes [W m-2] and slopes [W m-2 K-1].
    """
    from proteus.atmos_clim.common import LID_RESID_WARN, LID_SLOPE_DT_MIN

    lid, row = block_env['lid'], block_env['row']
    skin = lid['boundary_layer_conductivity'] / lid['boundary_layer_thickness']
    f_skin = skin * (lid['lid_T_node'] - row['T_surf'])
    w, f_lid = lid['lid_weight'], block_env['fields']['open_lid_flux']
    return {
        'dt_surf': row['T_surf'] - block_env['T_other'],
        'dt_surf_min': LID_SLOPE_DT_MIN,
        'secant': block_env['slope'],
        'rows_back': block_env['rows_back'],
        'grey': block_env['grey'],
        'f_skin': f_skin,
        'f_open': (row['F_atm'] - w * f_lid) / (1.0 - w),
        'f_resid': row['F_atm'] - (w * f_lid + (1.0 - w) * f_skin),
        'resid_warn': LID_RESID_WARN,
        **{f'row_{x}': t for x, t in zip('abcde', block_env['run']['Time'])},
    }


def page_values(block_env: dict) -> dict:
    """The values of the names in ``_page_rules.py``; ``block_env`` holds the tutorial blocks."""
    from aragog.surface_lid import LID_WEIGHT_FLOOR
    from calliope.solubility import SolubilityCH4, SolubilityCO, SolubilityCO2
    from tests.outgas import test_lid_seal_convergence as conv
    from tests.outgas import test_lid_seal_tutorial as tut

    from proteus.config import read_config_object
    from proteus.outgas import lid_seal

    config = read_config_object(CONFIG)
    seal, water = config.outgas.lid_seal, _read('tutorial_water.csv')
    held = water[water['seal_active'] > 0.5]
    first, last, second = held.iloc[0], held.iloc[-1], held.iloc[1]
    ends = _read('tutorial_end_rows.csv')
    close, end_on, end_off = (ends.iloc[i] for i in range(3))
    gap = 100.0 * (water['seal_atm'] / water['open_atm'] - 1.0)
    hold_ratio = last['seal_atm'] / last['hold_atm']
    kept, floor, atm = fast_replay()
    fast = 100.0 * (atm / held['open_atm'].values[1:] - 1.0)
    steps, carbon = np.diff(held['Time']), ('CO_kg_atm', 'CO2_kg_atm')
    ens = _read('tutorial_ensemble.csv')
    spread = lambda c: 100.0 * np.ptp(ens[c]) / ens[c].mean()  # noqa: E731

    row, closing_rows = tut._closing_row()
    per_kg = {'H2O': row['H2O_mol_atm'] / row['H2O_kg_atm']}
    floor_of = lid_seal._floor_model(config, row, per_kg)
    d_floor = (floor_of({'H2O': 1e9}, 'H2O') - floor_of({}, 'H2O')) / 1e9

    header = (DATA / 'tutorial_water.csv').read_text().split('\n', 1)[0]
    old_header = (DATA / 'tutorial_ensemble.csv').read_text().split('\n', 1)[0]
    calliope = r'CALLIOPE (\d+\.\d+\.\d+)'
    return {
        # Settings
        'tau': seal.tau_leak,
        'tau_fast': TAU_FAST,
        'tau_kyr': seal.tau_leak / 1e3,
        'end_kyr': config.params.stop.time.maximum / 1e3,
        'delta_close_km': seal.delta_close / 1e3,
        'phi_close': seal.phi_close,
        'phi_open_percent': 100.0 * seal.phi_open_value,
        'phi_band': seal.phi_open_value - seal.phi_close,
        'delta_ratio': seal.delta_open_value / seal.delta_close,
        'chi_d': seal.chi_d,
        'cells': config.interior_energetics.num_levels - 1,
        'calliope': re.search(calliope, header)[1],
        'calliope_old': re.search(calliope, old_header)[1],
        # Closing row and end of the stored runs
        'crust_km': close['seal_delta'] / 1e3,
        'crust_km_down': math.floor(close['seal_delta'] / 100.0) / 10.0,
        'phi_c': first['Phi_global'],
        'phi_next': second['Phi_global'],
        'phi_end': last['Phi_global'],
        'close_kyr': first['Time'] / 1e3,
        'held_kyr': (last['Time'] - first['Time']) / 1e3,
        'step_min': steps.min(),
        'step_max': steps.max(),
        'iw_close': close['fO2_shift_IW_derived'],
        'iw_open': end_off['fO2_shift_IW_derived'],
        'h2_open': end_off['H2_kg_atm'],
        'h2_seal': end_on['H2_kg_atm'],
        'less': -gap.iloc[-1],
        'less_max': gap.abs().max(),
        'hold_bound': '10' if hold_ratio >= 10.0 else f'{hold_ratio}, below 10',
        'fast_more': fast[-1],
        'fast_max': np.abs(fast).max(),
        'fast_floor': np.abs(kept / floor - 1.0).max(),
        'carbon_gap': 100.0 * max(abs(end_on[c] / end_off[c] - 1.0) for c in carbon),
        'rows_after': len(closing_rows) - 1,
        'above_floor': 100.0 * (last['seal_held'] / last['seal_eq'] - 1.0),
        'floor_per_kg': round(d_floor, -2),
        # Older runs of the 6 starts
        'old_more': 100.0 * (ens['seal_atm'] / ens['open_atm'] - 1.0).values,
        'old_close_span': np.ptp(ens['t_close']),
        'old_dt': ens['dT'].max(),
        'old_seal_span': spread('seal_atm'),
        'old_open_span': spread('open_atm'),
        'old_pairs': len(ens),
        # Laws and constants of the code
        'co2_peak': round(SolubilityCO2().pressure_of_maximum(1500.0), -2),
        'co_peak': round(SolubilityCO().pressure_of_maximum(), -3),
        'ch4_peak': round(SolubilityCH4().pressure_of_maximum(), -2),
        'weight_floor': LID_WEIGHT_FLOOR,
        'sweep_tol': lid_seal.SWEEP_TOL,
        's2_cutoff': lid_seal.S2_CUTOFF,
        'scan_points': lid_seal.SCAN_POINTS,
        **lid_values(block_env),
        # Convergence section
        'euler_miss': 100.0 * (1.0 - 0.9**10 * math.e),
        'conv_step': conv.SPAN / conv.STEPS,
        'conv_ratio_2': conv.SPAN / conv.STEPS / 1e2,
        'conv_ratio_3': conv.SPAN / conv.STEPS / 1e3,
        # Front trapping: rate at Phi 0.001, Phi_c 0.19, D 0.0017; 0.15 of solid at the mean F_tl
        'front_rate': 0.001 / (0.001 + 0.0017 * (0.19 - 0.001)),
        'mean_melt': 0.15 * (0.1 + 0.4) / 2.0,
    }  # fmt: skip


def table_values() -> dict:
    """The errors of the convergence section, from the functions of its test."""
    from tests.outgas import test_lid_seal_convergence as conv

    v, names, held_errors, n2_largest = {}, list(conv.ATM0), [], []
    h2o, co2, n2 = (names.index(x) for x in ('H2O', 'CO2', 'N2'))
    for power in TABLE_POWERS:
        tau = 10.0**power  # [yr]
        ref = conv._reference(tau)  # masses in the atmosphere, then held [kg]
        err = {n: np.abs(conv._code(tau, n) - ref) for n in (120, 480)}
        inventory = np.tile(ref[:3] + ref[3:], 2)
        coarse, fine = ((err[n] / inventory).max() for n in (120, 480))
        v[f'coarse{power}'], v[f'fine{power}'], v[f'cut{power}'] = coarse, fine, coarse / fine
        relative = err[120] / ref
        v[f'mass{power}'] = relative.max()
        held_errors.append(relative[[3 + co2, 3 + n2]])
        v[f'co2_held{power}'] = relative[3 + co2]
        n2_largest.append(relative[3 + n2] if relative.argmax() == 3 + n2 else np.nan)
    v['coarse_max'] = max(v[f'coarse{p}'] for p in TABLE_POWERS)
    v['held_gas_max'] = np.max(held_errors, axis=0)
    # Rows 10^3 and 10^4 yr; nan where another mass has the largest error
    v['n2_entries'] = np.array(n2_largest[1:3])
    # At the last relaxation time, 10 Myr
    v['water_slow'] = relative[h2o]
    v['co2_moved'] = 100.0 * err[120][co2] / (ref[co2] - conv.ATM0['CO2'])
    return v


def numbers_of_tests(section: str) -> set[float]:
    """The numbers in the code of the tests that a section names, without their docstrings.

    Follows the names that a test uses to the functions and constants of its file, and to
    ``test_lid_seal.py`` for the names that a file imports from it.
    """
    found = set()
    base = _definitions('tests/outgas/test_lid_seal.py')

    def visit(name, scope, seen):
        if name in seen or name not in scope:
            return
        seen.add(name)
        for sub in ast.walk(scope[name]):
            if isinstance(sub, ast.Constant) and type(sub.value) in (int, float):
                found.add(float(sub.value))
            elif isinstance(sub, ast.Name):
                visit(sub.id, scope, seen)

    for path, name in re.findall(r'`(tests/\S+?\.py)::(\w+)`', section):
        visit(name, base | _definitions(path), set())
    return found


@functools.cache
def _definitions(path: str) -> dict[str, ast.AST]:
    """Code of each function and constant at the top level of a file."""
    out = {}
    for node in ast.parse((ROOT / path).read_text()).body:
        if isinstance(node, ast.FunctionDef):
            out[node.name] = node
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name):
                        out[name.id] = node.value
    return out


def in_tests(page: str, m: re.Match, known: set[float]) -> bool:
    """Whether a number of the page, in its unit or as printed, is a number of the tests."""
    if m[0].count('.') > 1:  # a version
        return False
    value, _ = parse(m[0])
    factors = [1.0] + [f for unit, f in UNITS.items() if page.startswith(unit, m.end())]
    return any(math.isclose(value * f, k, rel_tol=1e-9) for f in factors for k in known)


def apply_rules(page: str, fragments: list[str], values: dict) -> tuple[list[str], list]:
    """Faults of the fragments on a page, and the spans of the page that they cover."""
    faults, spans = [], []
    for fragment in fragments:
        names = FIELD.findall(fragment)
        pattern = FIELD.sub(lambda _: f'({NUMBER_TEXT})', re.escape(fragment))
        found = list(re.finditer(pattern, page))
        if not found:
            faults.append(f'not on the page: {fragment!r}')
        for m in found:
            spans.append(m.span())
            for (limit, name), text in zip(names, m.groups()):
                if not agrees(text, values[name], bool(limit)):
                    faults.append(f'{text}: {name} is {values[name]} in {fragment!r}')
    return faults, spans


def page_faults(name: str, page: str, values: dict) -> tuple[list[str], int]:
    """Faults of the numbers of one page, and their count.

    The python and text blocks of the tutorial are left out; ``check`` compares them.
    """
    faults, spans = apply_rules(page, RULES[name], values)
    heads = [0, *(m.start() for m in re.finditer(r'(?m)^## ', page)), len(page)]
    found, titles = numbers(BLOCK.sub(_blank, page) if name == TUTORIAL else page), set()
    expected = TEST_NUMBERS if name == VALIDATION else {}
    for start, end in itertools.pairwise(heads):
        section = page[start:end]
        rest = [m for m in found if start <= m.start() < end]
        rest = [m for m in rest if not any(a <= m.start() and m.end() <= b for a, b in spans)]
        title = section.split('\n', 1)[0].strip('# ')
        titles.add(title)
        printed, listed = ' '.join(m[0] for m in rest), expected.get(title, '')
        if printed != listed:
            faults.append(f'{title}: numbers {printed!r}, listed {listed!r}')
        known = numbers_of_tests(section) if name == VALIDATION else set()
        for m in rest:
            if not in_tests(page, m, known):
                around = page[max(m.start() - 40, 0) : m.end() + 25]
                faults.append(f'{title}: no check for {m[0]} in {around!r}')
    faults += [f'no section {title!r}' for title in expected if title not in titles]
    unknown = set(NAME.findall(LINK.sub(' ', page))) - NAMES
    faults += [f'no formula or unit of NAMES: {x!r}' for x in sorted(unknown)]
    return [f'{name}: {fault}' for fault in faults], len(found)


def code_faults(page: str) -> list[str]:
    """Faults of the numbers in the python blocks of the tutorial, against ``CODE_NUMBERS``."""
    blocks = re.findall(r'(?s)```python\n(.*?)```', page)
    printed = [' '.join(m[0] for m in NUMBER.finditer(block)) for block in blocks]
    pairs = itertools.zip_longest(printed, CODE_NUMBERS)
    return [f'{TUTORIAL}: code numbers {a!r}, listed {b!r}' for a, b in pairs if a != b]


def check(docs: Path, table: bool = True) -> tuple[list[str], int]:
    """All faults of the pages under ``docs``, and the count of numbers and printed blocks."""
    pages = {name: COMMENT.sub('', (docs / name).read_text()) for name in RULES}
    pairs, env = run_blocks(pages[TUTORIAL])
    faults = [f'{TUTORIAL}: block prints {a!r}, page {b!r}' for a, b in pairs if a != b]
    faults += code_faults(pages[TUTORIAL])
    values = NO_TABLE | page_values(env) | (table_values() if table else {})
    count = len(pairs)
    for name, page in pages.items():
        bad, n = page_faults(name, page, values)
        faults, count = faults + bad, count + n
    return faults, count


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--docs', type=Path, default=ROOT / 'docs')
    ap.add_argument('--no-table', action='store_true', help='leave out the convergence table')
    a = ap.parse_args(argv)
    faults, count = check(a.docs, not a.no_table)
    print(*faults, f'{count} numbers and printed blocks, {len(faults)} faults', sep='\n')
    return int(bool(faults))


if __name__ == '__main__':
    sys.exit(main())
