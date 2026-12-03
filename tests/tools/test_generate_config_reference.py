"""Unit tests for ``tools/generate_config_reference.py`` and ``tools/_config_schema.py``.

The modules under test extract the attrs Config schema (types, defaults,
choices, bounds, three description channels, cross-field constraints) and
render it into the reference pages plus a JSON sidecar. These tests exercise:

* the converter probe that maps the TOML string 'none' to Python None,
* recovery of fields with no source annotation (``planet.R_int_override``),
* enum and bound extraction across the validator shapes the schema uses,
* the missing-docstring error contract for cross-field validators,
* the two-way ``all_options.toml`` completeness check in both directions,
* PAGE_MAP coverage of every section the walk produces.

See ``docs/How-to/testing.md`` and ``docs/Explanations/test_framework.md``
for the test framework.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import attrs
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    """Load a tools/ script by path, resolving sibling imports via sys.modules.

    The ``tools/`` directory is not a package; registering each module under
    its plain name lets ``import _docgen`` inside the scripts resolve without
    putting the repo root on ``sys.path`` (which would shadow installed
    ecosystem packages).
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _REPO_ROOT / 'tools' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Registered for its sys.modules side effect only; the scripts import it by name.
_load('_docgen')
_cs = _load('_config_schema')
_gcr = _load('generate_config_reference')


@pytest.fixture(scope='module')
def schema():
    """Build the schema once per module; the walk is pure and read-only."""
    return _cs.build_schema()


def test_accepts_none_probe_discriminates_converters(schema):
    """The probe is true exactly for none_if_none-style fields: rot_period
    maps 'none' to None; zero_if_none (escape.dummy.rate) maps it to 0.0 and
    must NOT be reported as accepting none; plain floats have no converter."""
    by_path = {f['path']: f for f in schema['fields']}
    assert by_path['star.mors.rot_period']['accepts_none'] is True
    assert by_path['star.mors.rot_period']['type'] == 'float or none'
    # zero_if_none: 'none' means 0.0, not None; the display type stays bare.
    assert by_path['escape.dummy.rate']['accepts_none'] is False
    assert by_path['escape.dummy.rate']['type'] == 'float'
    assert by_path['planet.mass_tot']['accepts_none'] is False


def test_unannotated_fields_survive_with_declared_types(schema):
    """Fields with no source annotation (edge case: attrs reports type=None)
    must appear with the display type declared in ANNOTATION_OVERRIDES, not
    be silently dropped from the schema."""
    by_path = {f['path']: f for f in schema['fields']}
    for path in _cs.ANNOTATION_OVERRIDES:
        assert path in by_path, f'{path} missing from schema'
    assert by_path['planet.R_int_override']['type'] == 'float or none'
    assert by_path['planet.R_int_override']['bounds'] == [{'op': '>', 'value': 0}]
    assert by_path['outgas.lid_seal.delta_close']['type'] == 'float'
    # The override list must not rot: every entry still lacks an annotation.
    assert len(_cs.ANNOTATION_OVERRIDES) == 19


def test_enum_and_bound_extraction_pins_real_validator_sets(schema):
    """Choices come from in_() validators (tuple, list, and single shapes all
    occur in the schema) and bounds from ge/gt/le/lt, pinned against known
    source values rather than derived from the extraction itself."""
    by_path = {f['path']: f for f in schema['fields']}
    assert by_path['star.mors.tracks']['choices'] == ['spada', 'baraffe']
    assert set(by_path['escape.module']['choices']) == {None, 'dummy', 'zephyrus', 'boreas'}
    # fO2_source passes its validators as a LIST (wrapped by attrs into and_):
    # the in_ options must still be recovered through the wrapper.
    assert by_path['planet.fO2_source']['choices'] == [
        'user_constant',
        'from_O_budget',
        'from_mantle_redox',
    ]
    zeph = by_path['escape.zephyrus.efficiency']
    assert zeph['bounds'] == [{'op': '>=', 'value': 0}, {'op': '<=', 'value': 1}]


def test_cross_field_validators_all_documented(schema):
    """Every constraint carries a non-empty doc summary and at least one
    attachment path; the known inert hooks are excluded."""
    names = {c['validator'] for c in schema['constraints']}
    for skipped in _cs.SKIP_VALIDATORS:
        assert skipped not in names
    assert 'spada_zephyrus' in names
    for c in schema['constraints']:
        assert c['doc'].strip(), f'{c["validator"]} has an empty doc summary'
        assert c['attached_to'], f'{c["validator"]} is attached nowhere'


def test_post_init_cross_field_checks_are_listed(schema, monkeypatch):
    """The checks that run in __attrs_post_init__ are listed with the paths they read and
    reach the interior page; a table entry the source does not back is a SchemaError."""
    by_name = {c['validator']: c for c in schema['constraints']}
    fields = {f['path'] for f in schema['fields']}
    calls = _cs._post_init_calls()
    for (stem, name), entry in _cs.POST_INIT_CHECKS.items():
        assert by_name[name]['attached_to'] == sorted(entry['paths'])
        assert set(entry['paths']) <= fields
        assert {(stem, c, name) for c in entry['classes']} <= calls
    pair = by_name['_check_top_cell_dt_rel_dT_pair']['doc']
    assert 'top_cell_dt_rel_dT_solid <= top_cell_dt_rel_dT' in pair
    assert 'grey_body' in by_name['_check_aragog_top_cell_dt_limit_surface_bc']['doc']
    assert pair.rstrip('.') in _gcr._constraints_block(schema['constraints'])

    pair_paths = _cs.POST_INIT_CHECKS[('_interior', '_check_top_cell_dt_rel_dT_pair')]['paths']
    for entry, value, error in (
        (
            ('_interior', '_no_such_check'),
            {'classes': ('Interior',), 'paths': ('a.b',)},
            r'not in the config source: _interior\.py:_no_such_check$',
        ),
        (
            ('_interior', '_check_top_cell_dt_rel_dT_pair'),
            {'classes': ('Aragog', 'Interior', 'Spider'), 'paths': pair_paths},
            r'no __attrs_post_init__ makes: _interior\.py:Spider\._check_top_cell_dt_rel_dT_pair$',
        ),
        (
            ('_interior', '_check_top_cell_dt_rel_dT_pair'),
            {'classes': ('Aragog',), 'paths': ('interior_energetics.aragog.no_such_field',)},
            r'not config fields: interior_energetics\.aragog\.no_such_field$',
        ),
    ):
        with monkeypatch.context() as m:
            m.setitem(_cs.POST_INIT_CHECKS, entry, value)
            with pytest.raises(_cs.SchemaError, match=error):
                _cs.build_schema()


def test_post_init_calls_count_only_statement_level_calls_per_class(tmp_path, monkeypatch):
    """A call under a branch, in a nested function or in a method other than
    __attrs_post_init__ does not count; each call is keyed by the class that makes it."""
    (tmp_path / '_fake.py').write_text(
        'class A:\n'
        '    def __attrs_post_init__(self):\n'
        '        _ok(self)\n'
        '        if False:\n'
        '            _dead(self)\n'
        '        def inner():\n'
        '            _nested(self)\n'
        '\n'
        '    def other(self):\n'
        '        _elsewhere(self)\n'
        '\n'
        '\n'
        'class B:\n'
        '    def __attrs_post_init__(self):\n'
        '        x = _assigned(self)\n'
        '        _other_class(self)\n'
    )
    real = _cs._post_init_calls()
    assert {
        ('_interior', 'Aragog', '_check_top_cell_dt_rel_dT_pair'),
        ('_interior', 'Interior', '_check_top_cell_dt_rel_dT_pair'),
        ('_interior', 'Interior', '_check_aragog_top_cell_dt_limit_surface_bc'),
    } <= real
    monkeypatch.setattr(_cs, 'CONFIG_DIR', tmp_path)
    assert _cs._post_init_calls() == {('_fake', 'A', '_ok'), ('_fake', 'B', '_other_class')}


def test_missing_validator_docstring_is_schema_error():
    """Error contract: a cross-field validator without a docstring raises
    SchemaError naming the offender, so an undocumented rule cannot silently
    vanish from the generated constraint list."""
    validator_src = {
        ('_fake', 'undocumented_rule'): {'doc': None, 'cross': True, 'touches': ['a.b']},
    }
    with pytest.raises(_cs.SchemaError, match='undocumented_rule'):
        _cs._build_constraints(validator_src, {'undocumented_rule': ['a.b']})
    # A local (non-cross) undocumented validator is not an error: it guards a
    # single field and is not rendered into the constraints list.
    ok = _cs._build_constraints(
        {('_fake', 'local_rule'): {'doc': None, 'cross': False, 'touches': []}},
        {'local_rule': ['a.b']},
    )
    assert ok == []


def test_attributes_block_parser_handles_multiline_and_sections():
    """The numpydoc parser joins wrapped descriptions, tolerates both
    'name: type' and 'name : type', and stops at the next underlined
    section instead of swallowing it (edge case: trailing Notes block)."""
    doc = (
        'Class summary.\n\n'
        'Attributes\n----------\n'
        'alpha: float\n    First line\n    second line.\n'
        'beta : str\n    Beta doc.\n\n'
        'Notes\n-----\nNot an attribute.\n'
    )
    parsed = _cs.parse_attributes_block(doc)
    assert parsed['alpha'] == 'First line second line.'
    assert parsed['beta'] == 'Beta doc.'
    assert 'Notes' not in parsed and len(parsed) == 2
    # Error-contract adjacent edges: no docstring, and no Attributes block.
    assert _cs.parse_attributes_block(None) == {}
    assert _cs.parse_attributes_block('Just a summary.') == {}


def test_page_map_covers_every_section(schema):
    """Every TOML section the walk produces resolves to exactly one page;
    an unmapped section would make build_targets raise instead of silently
    dropping its table."""
    sections = {f['toml_section'] for f in schema['fields']}
    for section in sections:
        assert section.split('.')[0] in _gcr.PAGE_MAP, f'[{section}] unmapped'
    # The map points only at the eight real pages.
    pages = set(_gcr.PAGE_MAP.values())
    assert len(pages) == 8
    for page in pages:
        assert (_REPO_ROOT / 'docs' / 'Reference' / 'config' / page).is_file()


def test_check_all_options_catches_drift_both_directions(schema, monkeypatch, tmp_path):
    """Error contract: an unknown key in all_options.toml and a schema field
    absent from it are each reported; a fully matching file yields none."""
    lines = []
    tables: dict[str, list[str]] = {}
    for f in schema['fields']:
        tables.setdefault(f['toml_section'], []).append(f['path'].rsplit('.', 1)[-1])
    for section in sorted(tables, key=lambda s: (s != '', s)):
        if section:
            lines.append(f'[{section}]')
        lines.extend(f'{name} = 1' for name in tables[section])
    good = tmp_path / 'all_options.toml'
    good.write_text('\n'.join(lines) + '\n')
    monkeypatch.setattr(_gcr, 'ALL_OPTIONS', good)
    assert _gcr.check_all_options(schema) == []

    bad = tmp_path / 'drifted.toml'
    bad.write_text('\n'.join(lines) + '\nrogue_key = 1\n')
    monkeypatch.setattr(_gcr, 'ALL_OPTIONS', bad)
    problems = _gcr.check_all_options(schema)
    assert any('rogue_key' in p and 'does not exist' in p for p in problems)

    # Missing direction: drop the first line (a root-level schema field).
    partial = tmp_path / 'partial.toml'
    partial.write_text('\n'.join(lines[1:]) + '\n')
    monkeypatch.setattr(_gcr, 'ALL_OPTIONS', partial)
    problems = _gcr.check_all_options(schema)
    assert any('missing from input/all_options.toml' in p for p in problems)


def test_check_all_options_takes_a_table_valued_field_as_one_key(schema, monkeypatch, tmp_path):
    """Error contract: a field whose value is a table (planet.core_split.laws) counts as
    present when the file sets it, empty or not; a key inside it is not a schema field, so
    it is not reported, while a table that is not a field is still searched for keys."""
    assert 'planet.core_split.laws' in {f['path'] for f in schema['fields']}
    text = (_gcr.ALL_OPTIONS).read_text()
    monkeypatch.setattr(_gcr, 'ALL_OPTIONS', tmp_path / 'all_options.toml')
    for laws in ('{}', '{ S = "suer2017_eq7" }'):
        _gcr.ALL_OPTIONS.write_text(re.sub(r'(?m)^(\s*laws\s*=\s*)\{\}', rf'\g<1>{laws}', text))
        assert f'laws                  = {laws}' in _gcr.ALL_OPTIONS.read_text()
        assert _gcr.check_all_options(schema) == []
    _gcr.ALL_OPTIONS.write_text(re.sub(r'(?m)^\s*laws\s*=.*\n', '', text))
    assert _gcr.check_all_options(schema) == [
        'schema field "planet.core_split.laws" is missing from input/all_options.toml'
    ]


def test_section_table_and_choices_dedup(schema):
    """The rendered table carries one row per field, folds bounds into the
    description, and does not repeat a hand-written trailing 'Choices:'
    sentence next to the validator-derived one."""
    fields = [f for f in schema['fields'] if f['toml_section'] == 'escape']
    table = _gcr._section_table(fields)
    assert table.count('\n| `') == len(fields)
    module_row = next(line for line in table.split('\n') if line.startswith('| `module`'))
    assert module_row.count('Choices:') == 1
    assert '`"zephyrus"`' in module_row  # authoritative validator-derived list
    rate_row = next(
        line for line in table.split('\n') if line.startswith('| `hill_clamp_frac`')
    )
    assert 'Must be > 0.' in rate_row


# Independently written, but CommonMark-faithful on backtick runs: a span
# delimited by N backticks may hold shorter runs, so the content is .+?, not
# [^`]*?, or a ``code with ` inside`` span would desynchronise the sweep.
_CODE_OR_LINK = re.compile(
    r'(?s:(`+).+?\1)|\[[^\]]*\]\([^)]*\)|\[[^\]]*\]\[[^\]]*\]|\[\^[A-Za-z0-9_-]+\]'
)


def test_generated_blocks_leave_no_bare_square_bracket(schema):
    """Units keep their brackets but escaped, so markdown cannot read them as a
    shortcut reference, while code spans and real links stay verbatim."""
    p_top = next(f for f in schema['fields'] if f['path'] == 'atmos_clim.p_top')
    assert '\\[bar\\]' in _gcr._describe(p_top)
    linked = next(f for f in schema['fields'] if '](' in f['description'])
    assert '](' in _gcr._describe(linked)
    code_span = next(f for f in schema['fields'] if '``[' in f['description'])
    cited = next(f for f in schema['fields'] if '[^cite-' in f['description'])
    assert '[^cite-' in _gcr._describe(cited)  # a footnote mark stays a footnote mark
    assert '``[' in _gcr._describe(code_span)  # a backslash would render literally

    sections = sorted({f['toml_section'] for f in schema['fields']})
    blocks = [
        _gcr._section_table([f for f in schema['fields'] if f['toml_section'] == s])
        for s in sections
    ]
    blocks.append(_gcr._constraints_block(schema['constraints']))
    offenders = []
    for block in blocks:
        for line in _CODE_OR_LINK.sub('', block).split('\n'):
            if re.search(r'(?<!\\)[\[\]]', line):
                offenders.append(line)
    assert offenders == []
    # The sweep must have something to check, or it passes vacuously.
    assert sum(block.count('\\[') for block in blocks) > 100


def test_describe_escapes_pipes_region_aware():
    """The cell renderer must escape a free-text pipe (table syntax) while a
    pipe inside a code span survives; a blind replace would backslash both."""
    field = {
        'description': 'Selector `H2|CO2` keyed on |X|.',
        'choices': [],
        'bounds': [{'op': '>', 'value': 0}],
    }
    cell = _gcr._describe(field)
    assert '`H2|CO2`' in cell  # a backslash inside the span renders literally
    assert '\\|X\\|' in cell
    assert 'Must be > 0.' in cell  # bounds still folded into the same cell


def test_json_sidecar_descriptions_stay_raw(schema):
    """The sidecar carries unrendered text: markdown escaping belongs to the
    page render, so no description or constraint doc may hold an escaped
    bracket or pipe, while the bracketed units are still present and bare."""
    for f in schema['fields']:
        assert '\\[' not in f['description'] and '\\]' not in f['description']
        assert '\\|' not in f['description']
    for c in schema['constraints']:
        assert '\\[' not in c['doc'] and '\\]' not in c['doc']
    # Non-vacuity: the raw text really does carry bare bracketed units.
    assert any('[bar]' in f['description'] for f in schema['fields'])
    assert any('[' in c['doc'] for c in schema['constraints'])


def test_every_real_link_survives_rendering(schema):
    """Every inline link written in a source docstring must reach the page
    verbatim; over-escaping would silently turn a working link into text."""
    link = re.compile(r'\[[^\]]*\]\([^()]*(?:\([^()]*\)[^()]*)*\)')
    found = 0
    for f in schema['fields']:
        for m in link.finditer(f['description']):
            found += 1
            assert m.group(0) in _gcr._describe(f), f'{f["path"]} lost {m.group(0)}'
    assert found >= 1  # the sweep is not vacuous: the schema has real links


def test_committed_pages_are_current_and_fully_described(schema):
    """The committed pages and JSON byte-match a fresh render, every field
    carries a description, and all_options.toml agrees with the schema; any
    of these failing means a source edit landed without regeneration."""
    targets = _gcr.build_targets(schema)
    assert len(targets) == 9  # eight pages plus the JSON sidecar
    for path, content in targets:
        assert path.read_text() == content, f'{path.name} is stale'
    assert _gcr.check_all_options(schema) == []
    undocumented = [f['path'] for f in schema['fields'] if f['doc_source'] == 'missing']
    assert undocumented == []


# ---------------------------------------------------------------------------
# DOC_GROUPS contract: _group_lookup accounts for every option exactly once
# ---------------------------------------------------------------------------


@attrs.define
class _GroupedSection:
    """Synthetic config section for the grouping contract.

    Declared here rather than reusing a real section so the tests below can
    move the grouping around without depending on how any page is laid out
    today. Field order differs from the reading order used in the groups,
    which is the distinction the ordering test relies on.
    """

    alpha: int = 1
    beta: int = 2
    gamma: int = 3


_FIELDS = ['alpha', 'beta', 'gamma']


def _with_groups(monkeypatch, groups):
    """Publish *groups* as this module's DOC_GROUPS for the synthetic class.

    ``_doc_groups_for`` reads the dict from the module the class was defined
    in, so the test module stands in for a config module.
    """
    monkeypatch.setattr(
        sys.modules[__name__], 'DOC_GROUPS', {'_GroupedSection': groups}, raising=False
    )


def test_group_lookup_orders_options_by_reading_order_not_declaration(monkeypatch):
    """Grouping drives the order, so a page reads as written, not as declared.

    The synthetic section declares alpha, beta, gamma while the groups put
    gamma first, so a lookup that fell back to declaration order would place
    them the other way round.
    """
    _with_groups(
        monkeypatch,
        (
            (None, None, ('gamma',)),
            ('Second', 'when enabled', ('beta', 'alpha')),
        ),
    )
    lookup = _cs._group_lookup(_GroupedSection, _FIELDS)

    assert lookup['gamma'] == (0, 0, None, None)
    assert lookup['beta'] == (1, 0, 'Second', 'when enabled')
    assert lookup['alpha'] == (1, 1, 'Second', 'when enabled')
    # Discrimination: declaration order would have put alpha at the front.
    assert lookup['alpha'][:2] > lookup['gamma'][:2]
    assert lookup['beta'][1] < lookup['alpha'][1]


def test_group_lookup_rejects_an_option_named_twice(monkeypatch):
    """An option listed in two groups is refused, naming the option.

    Rendering it twice would put the same setting on the page under two
    headings, so the two copies could drift apart in later edits.
    """
    _with_groups(
        monkeypatch,
        (
            ('First', None, ('alpha', 'beta')),
            ('Second', None, ('beta', 'gamma')),
        ),
    )
    with pytest.raises(_cs.SchemaError, match='"beta" more than once'):
        _cs._group_lookup(_GroupedSection, _FIELDS)

    # Discrimination: the same class with beta listed once is accepted, so the
    # refusal above is about the repeat and not about this grouping shape.
    _with_groups(
        monkeypatch,
        (('First', None, ('alpha',)), ('Second', None, ('beta', 'gamma'))),
    )
    assert set(_cs._group_lookup(_GroupedSection, _FIELDS)) == set(_FIELDS)


def test_group_lookup_rejects_an_option_left_out_of_every_group(monkeypatch):
    """An option in no group fails the build rather than vanishing quietly.

    A silent drop is the failure that matters here: the option keeps working
    while disappearing from the page that is supposed to document it.
    """
    _with_groups(monkeypatch, (('Only', None, ('alpha', 'beta')),))
    with pytest.raises(_cs.SchemaError, match='gamma is in no DOC_GROUPS group'):
        _cs._group_lookup(_GroupedSection, _FIELDS)

    # Discrimination: adding the missing option is enough to make it pass, so
    # the refusal names the real omission rather than rejecting the shape.
    _with_groups(monkeypatch, (('Only', None, ('alpha', 'beta', 'gamma')),))
    assert set(_cs._group_lookup(_GroupedSection, _FIELDS)) == set(_FIELDS)


def test_group_lookup_rejects_a_group_naming_something_that_is_not_an_option(monkeypatch):
    """A group naming a field the section does not have is refused.

    This is what a renamed or removed option leaves behind, and the page
    would otherwise carry a heading for a setting that no longer exists.
    """
    _with_groups(monkeypatch, (('Only', None, ('alpha', 'beta', 'gamma', 'delta')),))
    with pytest.raises(_cs.SchemaError, match='"delta", which is not an option'):
        _cs._group_lookup(_GroupedSection, _FIELDS)

    # Discrimination: dropping the name that does not exist is enough, so the
    # refusal is about delta and not about the group carrying four names.
    _with_groups(monkeypatch, (('Only', None, ('alpha', 'beta', 'gamma')),))
    assert set(_cs._group_lookup(_GroupedSection, _FIELDS)) == set(_FIELDS)


def test_group_lookup_returns_nothing_when_no_grouping_is_declared(monkeypatch):
    """A section with no grouping renders flat, which is the default.

    The extension proceeds page by page, so an ungrouped section has to stay
    valid rather than fail the build for a grouping nobody has written yet.
    """
    monkeypatch.setattr(sys.modules[__name__], 'DOC_GROUPS', {}, raising=False)
    assert _cs._group_lookup(_GroupedSection, _FIELDS) == {}

    # Discrimination: the same class does produce a lookup once grouped, so
    # the empty result above reflects the absent declaration and not a
    # helper that always returns nothing.
    _with_groups(monkeypatch, ((None, None, ('alpha', 'beta', 'gamma')),))
    assert len(_cs._group_lookup(_GroupedSection, _FIELDS)) == 3


def _table_cells(row: str) -> int:
    """Count the cells of one Markdown table row as the docs renderer
    (Python-Markdown tables) splits it: a pipe separates cells unless it is
    backslash-escaped or inside a code span, which a run of N backticks opens
    and the next run of N closes."""
    cells, open_run, i = 1, 0, 0
    body = row.strip()[1:-1]
    while i < len(body):
        ch = body[i]
        if ch == '\\' and not open_run:
            i += 2
            continue
        if ch == '`':
            run = len(body[i:]) - len(body[i:].lstrip('`'))
            if not open_run:
                open_run = run
            elif run == open_run:
                open_run = 0
            i += run
            continue
        if ch == '|' and not open_run:
            cells += 1
        i += 1
    return cells


def test_every_table_row_has_the_header_cell_count(schema):
    """A union type or a free-text pipe that leaks into a cell shifts the
    Default and Description columns; every rendered row must match its
    header's cell count, and the union types read with 'or', never '|'."""
    targets = _gcr.build_targets(schema)
    rows_checked = 0
    for path, content in targets:
        if path.suffix != '.md':
            continue
        header_cells = None
        for line in content.splitlines():
            if not line.startswith('|'):
                header_cells = None
                continue
            if header_cells is None:
                header_cells = _table_cells(line)
                continue
            assert _table_cells(line) == header_cells, f'{path.name}: {line[:80]}'
            rows_checked += 1
    assert rows_checked > 300  # the sweep covers every option row, not a vacuous subset
    by_path = {f['path']: f for f in schema['fields']}
    assert by_path['accretion.morrigan.selector_value']['type'] == 'float or int or none'
    assert by_path['interior_struct.core_density']['type'] == 'float or str'
    assert '|' not in ''.join(f['type'] for f in schema['fields'])


def test_every_footnote_mark_of_a_config_page_has_its_definition():
    """A footnote mark [^key] that a docstring puts into a generated table needs its definition
    at the end of the same page (outside the generated blocks), and every definition needs a mark,
    so neither a dropped mark nor a deleted definition goes unnoticed."""
    pages = sorted((_REPO_ROOT / 'docs' / 'Reference' / 'config').glob('*.md'))
    assert pages
    checked = 0
    for page in pages:
        text = page.read_text()
        defined = set(re.findall(r'^\s*\[\^([A-Za-z0-9_-]+)\]:', text, flags=re.M))
        used = set(re.findall(r'\[\^([A-Za-z0-9_-]+)\](?!:)', text))
        assert used == defined, (page.name, sorted(used ^ defined))
        checked += len(used)
    assert checked >= 6  # the sweep must have marks to check
