"""Unit tests for ``tools/docs_install_steps.py``.

The tool turns the install page into the commands a user types for one
platform tab and into a bash script that runs them in one shell session.
These tests check:

* tab selection: shared blocks run on every tab, tab blocks only on their tab,
  and an unknown tab exits 2,
* admonition blocks are skipped from the plan and listed on request,
* page line numbers of the commands, including backslash continuations,
* a substitution applies, and a stale substitution exits 2,
* the generated script runs in one shell session, writes the timing TSV and
  stops at the first non-zero exit code.

See ``docs/How-to/testing.md`` for the test framework.
"""

from __future__ import annotations

import importlib.util
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOL = _REPO_ROOT / 'tools' / 'docs_install_steps.py'

_spec = importlib.util.spec_from_file_location('docs_install_steps', _TOOL)
steps = importlib.util.module_from_spec(_spec)
assert _spec is not None and _spec.loader is not None
sys.modules['docs_install_steps'] = steps
_spec.loader.exec_module(steps)

_PAGE = """\
# Install

```console
echo shared-one
```

=== "Alpha"

    ```console
    echo alpha-one
    # a whole-line comment to skip
    echo alpha-two \\
      --long
    ```

=== "Beta"

    ```console
    echo beta-one   # a trailing comment
    echo beta-two \\
    ```

!!! note "Optional"
    ```console
    echo optional-shared
    ```

??? note "Collapsible"
    ```console
    echo optional-collapsible
    ```

=== "Alpha"

    !!! tip "Optional for Alpha"
        ```console
        echo optional-alpha
        ```

```python
print("not a console block")
```

```console
$ echo shared-two
```
"""


@pytest.fixture
def page(tmp_path: Path) -> Path:
    """Write the fixture page and return its path."""
    path = tmp_path / 'page.md'
    path.write_text(_PAGE, encoding='utf-8')
    return path


def _run(capsys, *args: str) -> subprocess.CompletedProcess[str]:
    """Run steps.main in-process, capturing stdout/stderr and exit code."""
    capsys.readouterr()
    rc = steps.main(list(args))
    captured = capsys.readouterr()
    return subprocess.CompletedProcess(
        args=list(args), returncode=rc, stdout=captured.out, stderr=captured.err
    )


def _write_subs(tmp_path: Path, match: str, replace: str = 'true') -> Path:
    """Write a one-entry substitution table and return its path."""
    path = tmp_path / 'subs.toml'
    path.write_text(
        f'[[substitution]]\nmatch = "{match}"\nreplace = "{replace}"\nreason = "test"\n',
        encoding='utf-8',
    )
    return path


def test_cli_subprocess_invocation(page):
    """Running the tool as a subprocess executes __main__ and exits 0."""
    out = subprocess.run(
        [sys.executable, str(_TOOL), str(page), '--tab', 'Alpha'],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0
    assert 'echo alpha-one' in out.stdout


def test_cli_subprocess_failure_exits_2(page):
    """Running the tool as a subprocess exits with code 2 on error."""
    out = subprocess.run(
        [sys.executable, str(_TOOL), str(page), '--tab', 'Gamma'],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 2
    assert 'error:' in out.stderr
    assert 'unknown tab' in out.stderr


def test_tab_selection_keeps_shared_blocks_and_selected_tab_only(page, capsys):
    """Alpha gets the shared blocks and its own, in page order, and no Beta command."""
    out = _run(capsys, str(page), '--tab', 'Alpha')
    assert out.returncode == 0
    assert out.stdout.splitlines() == [
        'echo shared-one',
        'echo alpha-one',
        'echo alpha-two --long',
        'echo shared-two',
    ]
    assert 'beta-one' not in out.stdout and 'beta-two' not in out.stdout
    assert '# a whole-line comment to skip' not in out.stdout


def test_other_tab_does_not_see_first_tab_commands(page, capsys):
    """Beta gets its own commands and the shared ones, none of Alpha's."""
    out = _run(capsys, str(page), '--tab', 'Beta')
    assert out.returncode == 0
    assert out.stdout.splitlines() == [
        'echo shared-one',
        'echo beta-one   # a trailing comment',
        'echo beta-two',
        'echo shared-two',
    ]
    assert 'alpha' not in out.stdout


def test_repeated_tab_cli_options_select_all_specified_tabs(page, capsys):
    """Passing multiple --tab options selects commands for all specified tabs in page order."""
    out = _run(capsys, str(page), '--tab', 'Alpha', '--tab', 'Beta')
    assert out.returncode == 0
    assert out.stdout.splitlines() == [
        'echo shared-one',
        'echo alpha-one',
        'echo alpha-two --long',
        'echo beta-one   # a trailing comment',
        'echo beta-two',
        'echo shared-two',
    ]
    assert 'echo alpha-one' in out.stdout and 'echo beta-one' in out.stdout


def test_unknown_tab_exits_2_and_names_known_tabs(page, capsys):
    """A tab name that is not on the page is a structural error."""
    out = _run(capsys, str(page), '--tab', 'Gamma')
    assert out.returncode == 2
    assert 'unknown tab' in out.stderr
    assert 'Alpha' in out.stderr and 'Beta' in out.stderr
    assert out.stdout == ''


def test_page_without_console_block_exits_2(tmp_path, capsys):
    """A page with no console block cannot yield a plan."""
    path = tmp_path / 'empty.md'
    path.write_text('# Title\n\nNo commands here.\n\n```python\nx = 1\n```\n', encoding='utf-8')
    out = _run(capsys, str(path))
    assert out.returncode == 2
    assert 'no console block' in out.stderr
    assert out.stdout == ''


def test_unreadable_page_file_exits_2_and_names_file(tmp_path, capsys):
    """An unreadable or non-existent page file causes an exit code of 2 naming the file."""
    missing = tmp_path / 'nonexistent_page.md'
    out = _run(capsys, str(missing))
    assert out.returncode == 2
    assert str(missing) in out.stderr
    assert 'cannot read' in out.stderr


def test_admonition_blocks_are_skipped_and_listed(page, capsys):
    """Admonition blocks are optional: not in the plan, listed with --list-skipped."""
    plan = _run(capsys, str(page), '--tab', 'Alpha').stdout
    assert 'optional' not in plan
    listing = _run(capsys, str(page), '--tab', 'Alpha', '--list-skipped').stdout.splitlines()
    assert len(listing) == 3
    assert listing[0].endswith('(note) echo optional-shared')
    assert listing[1].endswith('(note) echo optional-collapsible')
    assert listing[2].endswith('(tip) echo optional-alpha')
    beta = _run(capsys, str(page), '--tab', 'Beta', '--list-skipped').stdout
    assert 'optional-alpha' not in beta
    assert 'optional-shared' in beta and 'optional-collapsible' in beta


def test_list_skipped_with_no_optional_steps(tmp_path, capsys):
    """Listing skipped steps on a page without admonitions reports no optional steps."""
    p = tmp_path / 'no_opt.md'
    p.write_text('```console\necho standalone\n```\n', encoding='utf-8')
    out = _run(capsys, str(p), '--list-skipped')
    assert out.returncode == 0
    assert out.stdout == 'No optional steps.\n'


def test_line_numbers_are_page_lines_of_each_command(page):
    """Each command keeps the page line it starts on, also after a continuation."""
    required, _ = steps.select_steps(steps.parse_page(_PAGE), 'Alpha')
    lines = _PAGE.splitlines()
    for step in required:
        assert lines[step.line - 1].strip().lstrip('$ ').startswith(step.command.split(' ')[0])
    assert [s.line for s in required] == [4, 10, 12, 45]
    assert lines[9].strip() == 'echo alpha-one'
    assert lines[11].strip() == 'echo alpha-two \\'
    assert lines[44].strip() == '$ echo shared-two'


def test_substitution_replaces_command_and_table_shows_deviation(page, tmp_path, capsys):
    """A matching substitution changes the job command and shows its reason."""
    subs = _write_subs(tmp_path, 'echo alpha-one', 'echo replaced')
    out = _run(
        capsys, str(page), '--tab', 'Alpha', '--substitutions', str(subs), '--format', 'table'
    )
    assert out.returncode == 0
    assert '| 10 | `echo alpha-one` | `echo replaced` | test |' in out.stdout
    assert '| 4 | `echo shared-one` | as written |  |' in out.stdout


def test_substitution_matches_command_with_its_page_comment(page, tmp_path, capsys):
    """The match may be the command text as on the page, trailing comment included."""
    subs = _write_subs(tmp_path, 'echo beta-one   # a trailing comment', 'echo replaced')
    out = _run(
        capsys, str(page), '--tab', 'Beta', '--substitutions', str(subs), '--format', 'table'
    )
    assert out.returncode == 0
    assert '`echo replaced`' in out.stdout
    assert '(page comment: `# a trailing comment`)' in out.stdout


def test_substitution_matches_command_without_page_comment(page, tmp_path, capsys):
    """A substitution match without the trailing comment applies to the page command."""
    subs = _write_subs(tmp_path, 'echo beta-one', 'echo replaced-beta')
    out = _run(
        capsys,
        str(page),
        '--tab',
        'Beta',
        '--substitutions',
        str(subs),
        '--format',
        'commands',
    )
    assert out.returncode == 0
    assert 'echo replaced-beta' in out.stdout.splitlines()
    assert 'echo beta-one' not in out.stdout


def test_commands_format_prints_job_command_when_substituted(page, tmp_path, capsys):
    """The commands format prints the substituted job command rather than the page command."""
    subs = _write_subs(tmp_path, 'echo alpha-one', 'echo replaced-alpha')
    out = _run(
        capsys,
        str(page),
        '--tab',
        'Alpha',
        '--substitutions',
        str(subs),
        '--format',
        'commands',
    )
    assert out.returncode == 0
    assert 'echo replaced-alpha' in out.stdout.splitlines()
    assert 'echo alpha-one' not in out.stdout


def test_stale_substitution_exits_2(page, tmp_path, capsys):
    """A match that is not on the page fails the run and names all stale matches."""
    path = tmp_path / 'subs.toml'
    path.write_text(
        '[[substitution]]\nmatch = "echo alpha-one-renamed"\nreplace = "true"\nreason = "r1"\n\n'
        '[[substitution]]\nmatch = "echo alpha-two-renamed"\nreplace = "true"\nreason = "r2"\n',
        encoding='utf-8',
    )
    out = _run(
        capsys, str(page), '--tab', 'Alpha', '--substitutions', str(path), '--format', 'script'
    )
    assert out.returncode == 2
    assert 'matches no command on the page' in out.stderr
    assert "'echo alpha-one-renamed'" in out.stderr
    assert "'echo alpha-two-renamed'" in out.stderr
    assert out.stdout == ''


def test_substitution_for_other_tab_command_is_stale(page, tmp_path, capsys):
    """A match that exists only on another tab is stale for the selected tab."""
    subs = _write_subs(tmp_path, 'echo beta-one   # a trailing comment')
    out = _run(capsys, str(page), '--tab', 'Alpha', '--substitutions', str(subs))
    assert out.returncode == 2
    assert 'matches no command on the page' in out.stderr
    assert 'echo beta-one' in out.stderr


def test_substitution_matching_prefix_only_is_stale(page, tmp_path, capsys):
    """A substitution whose match is only a prefix of a command is rejected as stale."""
    subs = _write_subs(tmp_path, 'echo alpha-two', 'echo replaced')
    out = _run(capsys, str(page), '--tab', 'Alpha', '--substitutions', str(subs))
    assert out.returncode == 2
    assert 'matches no command on the page' in out.stderr
    assert 'echo alpha-two' in out.stderr


@pytest.mark.parametrize('reason_line', ['', 'reason = "   "\n'], ids=['missing', 'blank'])
def test_substitution_without_reason_exits_2(page, tmp_path, capsys, reason_line):
    """A substitution whose reason is omitted or only whitespace is rejected with exit code 2."""
    path = tmp_path / 'subs.toml'
    path.write_text(
        f'[[substitution]]\nmatch = "echo alpha-one"\nreplace = "true"\n{reason_line}',
        encoding='utf-8',
    )
    out = _run(capsys, str(page), '--tab', 'Alpha', '--substitutions', str(path))
    assert out.returncode == 2
    assert "'reason'" in out.stderr


def test_substitution_without_replace_exits_2(page, tmp_path, capsys):
    """A substitution entry lacking the replace key is rejected with exit code 2."""
    path = tmp_path / 'subs.toml'
    path.write_text(
        '[[substitution]]\nmatch = "echo alpha-one"\nreason = "test"\n',
        encoding='utf-8',
    )
    out = _run(capsys, str(page), '--tab', 'Alpha', '--substitutions', str(path))
    assert out.returncode == 2
    assert 'error:' in out.stderr
    assert "'replace'" in out.stderr


def test_duplicate_substitution_match_exits_2(page, tmp_path, capsys):
    """Duplicate substitution match entries in one table are rejected with exit code 2."""
    path = tmp_path / 'subs.toml'
    path.write_text(
        '[[substitution]]\nmatch = "echo alpha-one"\nreplace = "true"\nreason = "first"\n\n'
        '[[substitution]]\nmatch = "echo alpha-one"\nreplace = "false"\nreason = "second"\n',
        encoding='utf-8',
    )
    out = _run(capsys, str(page), '--tab', 'Alpha', '--substitutions', str(path))
    assert out.returncode == 2
    assert 'repeats a match' in out.stderr


def test_missing_substitutions_file_exits_2_and_names_file(page, tmp_path, capsys):
    """A missing substitutions file causes an exit code of 2 naming the missing file."""
    missing = tmp_path / 'nonexistent_subs.toml'
    out = _run(capsys, str(page), '--tab', 'Alpha', '--substitutions', str(missing))
    assert out.returncode == 2
    assert str(missing) in out.stderr
    assert 'cannot read substitutions' in out.stderr


def test_invalid_toml_substitutions_file_exits_2(page, tmp_path, capsys):
    """A malformed TOML substitutions file causes an exit code of 2 with an error message."""
    bad_toml = tmp_path / 'bad.toml'
    bad_toml.write_text('[[substitution\nmatch = broken', encoding='utf-8')
    out = _run(capsys, str(page), '--tab', 'Alpha', '--substitutions', str(bad_toml))
    assert out.returncode == 2
    assert 'cannot read substitutions' in out.stderr


def test_table_format_escapes_pipe_characters_in_commands(tmp_path, capsys):
    """Commands and reasons with pipe characters are escaped with a backslash in tables."""
    page_file = tmp_path / 'pipe.md'
    page_file.write_text('```console\necho hello | tr a-z A-Z\n```\n', encoding='utf-8')
    subs = tmp_path / 'subs.toml'
    subs.write_text(
        '[[substitution]]\nmatch = "echo hello | tr a-z A-Z"\n'
        'replace = "cat a | cat b"\nreason = "pipe | test"\n',
        encoding='utf-8',
    )
    out = _run(capsys, str(page_file), '--substitutions', str(subs), '--format', 'table')
    assert out.returncode == 0
    assert r'`echo hello \| tr a-z A-Z`' in out.stdout
    assert r'`cat a \| cat b`' in out.stdout
    assert r'pipe \| test' in out.stdout


def test_table_format_escapes_backticks_in_commands(tmp_path, capsys):
    """Commands with backticks are displayed with single quotes in table cells."""
    page_file = tmp_path / 'backtick.md'
    page_file.write_text('```console\necho `date`\n```\n', encoding='utf-8')
    out = _run(capsys, str(page_file), '--format', 'table')
    assert out.returncode == 0
    assert "`echo 'date'`" in out.stdout
    assert '`echo `date``' not in out.stdout


def _bash_script(
    page: Path,
    tmp_path: Path,
    tab: str | None,
    subs: Path | None = None,
    *,
    capsys,
    timing: Path | None = None,
) -> Path:
    """Generate the script for ``tab`` into ``tmp_path`` and return its path."""
    timing_path = str(timing or (tmp_path / 't.tsv'))
    args = [str(page), '--format', 'script', '--timing', timing_path]
    if tab is not None:
        args += ['--tab', tab]
    if subs is not None:
        args += ['--substitutions', str(subs)]
    out = _run(capsys, *args)
    assert out.returncode == 0, out.stderr
    script = tmp_path / 'run.sh'
    script.write_text(out.stdout, encoding='utf-8')
    return script


def test_generated_script_passes_bash_syntax_check(page, tmp_path, capsys):
    """The generated script parses with ``bash -n``."""
    script = _bash_script(page, tmp_path, 'Alpha', capsys=capsys)
    done = subprocess.run(['bash', '-n', str(script)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert script.is_file()
    assert '#!/usr/bin/env bash' in script.read_text(encoding='utf-8')


def _exec(
    tmp_path: Path, capsys, body: str, *, subs: Path | None = None, timing: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Write the page body, build the script and execute it with bash -e in tmp_path."""
    p = tmp_path / 'p.md'
    p.write_text(body, encoding='utf-8')
    script = _bash_script(p, tmp_path, None, subs=subs, capsys=capsys, timing=timing)
    return subprocess.run(
        ['bash', '-e', str(script)], capture_output=True, text=True, cwd=tmp_path
    )


def test_generated_script_runs_in_one_session_and_writes_timing(tmp_path, capsys):
    """State carries between commands, and the TSV has one row per command."""
    body = (
        '```console\nexport STEP_VAR=carried\nmkdir sub\ncd sub\n'
        'echo "$STEP_VAR" > out.txt\ntest "$(basename "$PWD")" = sub\n'
        'sleep 1\n```\n'
    )
    done = _exec(tmp_path, capsys, body)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / 'sub' / 'out.txt').read_text().strip() == 'carried'
    rows = (tmp_path / 't.tsv').read_text().splitlines()
    assert rows[0] == 'page_line\twall_seconds\texit_code\tcommand'
    assert [r.split('\t')[0] for r in rows[1:]] == ['2', '3', '4', '5', '6', '7']
    assert {r.split('\t')[2] for r in rows[1:]} == {'0'}
    for r in rows[1:]:
        assert re.match(r'^\d+\.\d$', r.split('\t')[1])
    assert 0.9 <= float(rows[-1].split('\t')[1]) <= 30.0
    assert done.stdout.count('::group::') == done.stdout.count('::endgroup::') == 6
    assert '::group::[page line 4] cd sub' in done.stdout


def test_generated_script_uses_date_fallback_when_epochrealtime_is_unset(tmp_path, capsys):
    """The generated script measures timing using the date fallback when EPOCHREALTIME is unset."""
    p = tmp_path / 'p.md'
    p.write_text('```console\nsleep 1\n```\n', encoding='utf-8')
    timing = tmp_path / 'timing.tsv'
    script = _bash_script(p, tmp_path, None, capsys=capsys, timing=timing)
    wrapper = f'unset EPOCHREALTIME\n. {shlex.quote(str(script))}\n'
    done = subprocess.run(
        ['bash', '-c', wrapper],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    rows = timing.read_text(encoding='utf-8').splitlines()
    assert len(rows) == 2
    assert rows[0] == 'page_line\twall_seconds\texit_code\tcommand'
    line, wall_str, rc, cmd = rows[1].split('\t')
    assert line == '2'
    assert rc == '0'
    assert cmd == 'sleep 1'
    assert 1.0 <= float(wall_str) <= 30.0
    assert re.match(r'^\d+(\.\d+)?$', wall_str)


def test_generated_script_handles_timing_path_with_spaces(tmp_path, capsys):
    """A timing file path containing spaces is quoted properly in the bash script."""
    timing_dir = tmp_path / 'my dir'
    timing_dir.mkdir()
    timing_file = timing_dir / 't.tsv'
    done = _exec(tmp_path, capsys, '```console\necho hello\n```\n', timing=timing_file)
    assert done.returncode == 0, done.stdout + done.stderr
    rows = timing_file.read_text(encoding='utf-8').splitlines()
    assert len(rows) == 2
    assert rows[0] == 'page_line\twall_seconds\texit_code\tcommand'
    assert rows[1].startswith('2\t')


def test_timing_row_replaces_tab_characters_in_command(tmp_path, capsys):
    """A command containing tab characters produces a TSV row with exactly 4 columns."""
    done = _exec(tmp_path, capsys, '```console\necho\twith\ttabs\n```\n')
    assert done.returncode == 0, done.stderr
    rows = (tmp_path / 't.tsv').read_text(encoding='utf-8').splitlines()
    assert len(rows) == 2
    cols = rows[1].split('\t')
    assert len(cols) == 4
    assert cols[3] == 'echo with tabs'


def test_generated_script_stops_at_first_failure(tmp_path, capsys):
    """The step after a non-zero exit code does not run; the exit code is passed on."""
    body = (
        '```console\ntouch first.flag\nexit_code_seven() { return 7; }; exit_code_seven\n'
        'touch after.flag\n```\n'
    )
    done = _exec(tmp_path, capsys, body)
    assert done.returncode == 7
    assert (tmp_path / 'first.flag').exists()
    assert not (tmp_path / 'after.flag').exists()
    rows = [r.split('\t') for r in (tmp_path / 't.tsv').read_text().splitlines()[1:]]
    assert [(r[0], r[2]) for r in rows] == [('2', '0'), ('3', '7')]
    assert '::error::[page line 3] exit code 7' in done.stdout


def test_generated_script_prints_deviation_line_for_substituted_command(tmp_path, capsys):
    """A substituted command prints the page text, the job text and the reason."""
    subs = _write_subs(tmp_path, 'echo on-the-page', 'echo on-the-job')
    done = _exec(tmp_path, capsys, '```console\necho on-the-page\n```\n', subs=subs)
    assert done.returncode == 0
    assert (
        'DEVIATION: page says echo on-the-page; job runs echo on-the-job; reason: test'
        in done.stdout
    )
    assert 'on-the-job' in done.stdout.splitlines()
    assert '::group::[page line 2] echo on-the-page' in done.stdout


@pytest.mark.parametrize(
    ('tab', 'table', 'clone'),
    [
        ('Debian / Ubuntu', 'linux', 'git clone "$GITHUB_WORKSPACE" PROTEUS'),
        (
            'conda-forge (no root rights)',
            'conda',
            'git clone "https://github.com/$GITHUB_REPOSITORY.git" PROTEUS'
            ' && git -C PROTEUS checkout -q "$GITHUB_SHA"`',
        ),
    ],
)
def test_committed_substitutions_match_the_install_page(capsys, tab, table, clone):
    """Every committed substitution matches a command on its tab of the page."""
    out = _run(
        capsys,
        str(_REPO_ROOT / 'docs' / 'How-to' / 'installation.md'),
        '--tab',
        tab,
        '--substitutions',
        str(_REPO_ROOT / '.github' / f'docs-install-{table}-substitutions.toml'),
        '--format',
        'table',
    )
    assert out.returncode == 0, out.stderr
    assert f'`{clone}' in out.stdout
    assert '`bash install.sh` | as written' in out.stdout


_CONDA_TAB = 'conda-forge (no root rights)'
_CONDA_PACKAGES = {
    'python=3.12',
    'binutils',
    'make',
    'gfortran',
    'netcdf-fortran',
    'cmake',
    'gxx',
    'git',
    'unzip',
    'wget',
}


def _page_steps(name):
    return steps.parse_page((_REPO_ROOT / 'docs' / 'How-to' / name).read_text(encoding='utf-8'))


def _conda_create(page_steps):
    found = [
        s
        for s in page_steps
        if s.command.startswith('conda create') and 'conda-forge' in s.command
    ]
    assert len(found) == 1, [s.command for s in found]
    return found[0]


def test_conda_route_activates_afresh_after_the_installer():
    """The conda tab activates the environment afresh after the installer, to load its variables."""
    plan, _ = steps.select_steps(_page_steps('installation.md'), _CONDA_TAB)
    cmds = [s.command for s in plan]
    create = _conda_create(plan).command
    assert cmds[cmds.index(create) + 1] == 'conda activate proteus'
    after = cmds[cmds.index('bash install.sh') + 1 :]
    assert 'conda deactivate && conda activate proteus' in after
    assert not any('activate proteus' in c and 'deactivate' not in c for c in after)


def test_conda_route_line_is_the_same_on_both_install_pages():
    """Both pages give one conda-forge line with the full package set, before the clone."""
    lines = []
    for name in ('installation.md', 'manual_installation.md'):
        page_steps = _page_steps(name)
        create = _conda_create(page_steps)
        words = create.command.split()
        assert words[:6] == ['conda', 'create', '-n', 'proteus', '--override-channels', '-c']
        assert words[6] == 'conda-forge' and set(words[7:]) == _CONDA_PACKAGES
        assert len(words[7:]) == len(_CONDA_PACKAGES)
        clone = next(s for s in page_steps if s.command.startswith('git clone https://'))
        assert create.line < clone.line
        lines.append(create.command)
    assert lines[0] == lines[1]


def test_conda_route_runs_its_conda_lines_as_written():
    """No substitution of the nightly job rewrites the conda lines of the conda tab."""
    plan, _ = steps.select_steps(_page_steps('installation.md'), _CONDA_TAB)
    table = steps.load_substitutions(
        _REPO_ROOT / '.github' / 'docs-install-conda-substitutions.toml'
    )
    entries = {p.step.command: p for p in steps.build_plan(plan, table)}
    create = _conda_create(plan).command
    for command in (
        create,
        'conda activate proteus',
        'conda deactivate && conda activate proteus',
    ):
        assert not entries[command].substituted


def test_conda_tab_holds_the_macos_export_and_spans_steps_1_and_3():
    """The macOS export is the note of the conda tab; the tab is in step 1 and step 3."""
    export = [s for s in _page_steps('installation.md') if s.command == 'export CC=gcc CXX=g++']
    assert [(s.tab, s.admonition) for s in export] == [(_CONDA_TAB, 'note')]
    page = (_REPO_ROOT / 'docs' / 'How-to' / 'installation.md').read_text(encoding='utf-8')
    sections = re.split(r'^## ', page, flags=re.MULTILINE)
    marker = f'=== "{_CONDA_TAB}"'
    assert [sec.split(maxsplit=1)[0] for sec in sections if marker in sec] == ['1.', '3.']
    manual = (_REPO_ROOT / 'docs' / 'How-to' / 'manual_installation.md').read_text(
        encoding='utf-8'
    )
    tip = manual[manual.index('!!! tip "Build tools from conda-forge"') :]
    assert 'export CC=gcc CXX=g++' in tip[: tip.index('\n## ')]


def test_install_page_tabs_and_verification_commands_parse_into_plans():
    """Install page tabs select bash install.sh and verify commands into their plans."""
    page_text = (_REPO_ROOT / 'docs' / 'How-to' / 'installation.md').read_text(encoding='utf-8')
    all_steps = steps.parse_page(page_text)
    ubuntu_steps, _ = steps.select_steps(all_steps, 'Debian / Ubuntu')
    ubuntu_cmds = [s.command for s in ubuntu_steps]
    assert 'conda deactivate && conda activate proteus' in ubuntu_cmds
    assert 'proteus start --offline -c input/dummy.toml' in ubuntu_cmds
    for tab in ('macOS (Homebrew)', 'Fedora / RHEL'):
        tab_steps, _ = steps.select_steps(all_steps, tab)
        tab_cmds = [s.command for s in tab_steps]
        assert 'bash install.sh' in tab_cmds


def test_an_unknown_name_among_several_tabs_is_refused():
    """One wrong name stops the selection, so a renamed tab cannot drop its commands silently."""
    with pytest.raises(steps.InstallStepsError, match="unknown tab 'Gamma'") as exc_info:
        steps.select_steps(steps.parse_page(_PAGE), ['Alpha', 'Gamma'])
    assert 'Alpha' in str(exc_info.value)
    assert 'Beta' in str(exc_info.value)


def test_plan_entry_substituted_property():
    """PlanEntry.substituted is true only when the job command differs from the step command."""
    step = steps.Step(1, 'echo original', None, None)
    entry_same = steps.PlanEntry(step, 'echo original', '')
    entry_diff = steps.PlanEntry(step, 'echo replacement', 'reason')
    assert not entry_same.substituted
    assert entry_diff.substituted


def test_tab_with_no_required_commands_exits_2(tmp_path, capsys):
    """A tab containing only optional steps and no required command raises an error."""
    p = tmp_path / 'only_optional.md'
    p.write_text(
        '=== "Gamma"\n\n    !!! note "Only optional"\n        ```console\n        echo opt\n        ```\n',
        encoding='utf-8',
    )
    out = _run(capsys, str(p), '--tab', 'Gamma')
    assert out.returncode == 2
    assert 'no console block found for the selection' in out.stderr


def test_fence_like_line_does_not_close_console_block():
    """Three backticks followed by text do not close the console block; the line stays a command."""
    page_text = '```console\necho before\n```not-a-fence\necho after\n```\n'
    steps_list = steps.parse_page(page_text)
    assert [s.command for s in steps_list] == ['echo before', '```not-a-fence', 'echo after']
    assert [s.line for s in steps_list] == [2, 3, 4]


def test_substitutions_plural_table_name_exits_2(page, tmp_path, capsys):
    """A substitutions file using the plural table name is rejected with exit code 2."""
    path = tmp_path / 'subs.toml'
    path.write_text(
        '[[substitutions]]\nmatch = "echo alpha-one"\nreplace = "true"\nreason = "test"\n',
        encoding='utf-8',
    )
    out = _run(capsys, str(page), '--tab', 'Alpha', '--substitutions', str(path))
    assert out.returncode == 2
    assert 'error:' in out.stderr
    assert 'substitutions' in out.stderr
    assert out.stdout == ''


def test_substitutions_file_with_extra_top_level_key_exits_2(page, tmp_path, capsys):
    """A substitutions file with an unknown top-level key is rejected with exit code 2."""
    path = tmp_path / 'subs.toml'
    path.write_text(
        'extra = 1\n[[substitution]]\nmatch = "echo alpha-one"\nreplace = "true"\nreason = "test"\n',
        encoding='utf-8',
    )
    out = _run(capsys, str(page), '--tab', 'Alpha', '--substitutions', str(path))
    assert out.returncode == 2
    assert 'error:' in out.stderr
    assert 'extra' in out.stderr
    assert str(path) in out.stderr


def test_substitutions_file_with_multiple_unknown_top_level_keys_names_all(
    page, tmp_path, capsys
):
    """A substitutions file with several unknown top-level keys names every unknown key."""
    path = tmp_path / 'subs.toml'
    path.write_text(
        '[[substitutions]]\nmatch = "echo alpha-one"\nreplace = "true"\nreason = "test"\n\n'
        '[[extra]]\nfoo = "bar"\n',
        encoding='utf-8',
    )
    out = _run(capsys, str(page), '--tab', 'Alpha', '--substitutions', str(path))
    assert out.returncode == 2
    assert 'error:' in out.stderr
    assert 'extra' in out.stderr
    assert 'substitutions' in out.stderr


def test_empty_substitutions_file_exits_2(page, tmp_path, capsys):
    """An empty substitutions file without a substitution table is rejected with exit code 2."""
    path = tmp_path / 'empty.toml'
    path.write_text('', encoding='utf-8')
    out = _run(capsys, str(page), '--tab', 'Alpha', '--substitutions', str(path))
    assert out.returncode == 2
    assert 'error:' in out.stderr
    assert 'no substitution table' in out.stderr
    assert str(path) in out.stderr


def test_substitution_key_that_is_not_a_list_exits_2(page, tmp_path, capsys):
    """A substitution key defined as a string rather than a table is rejected with exit code 2."""
    path = tmp_path / 'subs.toml'
    path.write_text('substitution = "x"\n', encoding='utf-8')
    out = _run(capsys, str(page), '--tab', 'Alpha', '--substitutions', str(path))
    assert out.returncode == 2
    assert 'error:' in out.stderr
    assert 'has no substitution table' in out.stderr


def test_committed_linux_substitutions_file_loads_entries():
    """The committed Linux substitutions file loads successfully with at least 3 entries."""
    path = _REPO_ROOT / '.github' / 'docs-install-linux-substitutions.toml'
    entries = steps.load_substitutions(path)
    assert isinstance(entries, list)
    assert len(entries) >= 3


def test_relative_timing_path_resolves_against_initial_working_directory(
    tmp_path, monkeypatch, capsys
):
    """A relative timing path remains absolute in the script and does not move with cd."""
    monkeypatch.chdir(tmp_path)
    p = tmp_path / 'p.md'
    p.write_text('```console\nmkdir sub\ncd sub\necho hi\n```\n', encoding='utf-8')
    out = _run(capsys, str(p), '--format', 'script', '--timing', 'rel_timing.tsv')
    assert out.returncode == 0
    script = tmp_path / 'run.sh'
    script.write_text(out.stdout, encoding='utf-8')
    done = subprocess.run(
        ['bash', '-e', str(script)], capture_output=True, text=True, cwd=tmp_path
    )
    assert done.returncode == 0, done.stdout + done.stderr
    timing_file = tmp_path / 'rel_timing.tsv'
    assert timing_file.is_file()
    rows = timing_file.read_text(encoding='utf-8').splitlines()
    assert len(rows) == 4
    assert not (tmp_path / 'sub' / 'rel_timing.tsv').exists()


def test_malformed_tab_header_raises_structural_error(tmp_path, capsys):
    """A line starting with three equals signs that is not a valid tab header exits 2."""
    p = tmp_path / 'bad_tab.md'
    p.write_text('=== Malformed\n```console\necho test\n```\n', encoding='utf-8')
    out = _run(capsys, str(p))
    assert out.returncode == 2
    assert 'malformed tab header' in out.stderr
    assert 'line 1' in out.stderr


def test_unclosed_console_fence_raises_structural_error(tmp_path, capsys):
    """A console code fence that is not closed before the end of the page exits 2."""
    p = tmp_path / 'unclosed.md'
    p.write_text('```console\necho unclosed\n', encoding='utf-8')
    out = _run(capsys, str(p))
    assert out.returncode == 2
    assert 'never closed' in out.stderr
    assert 'line 1' in out.stderr


def test_arm64_miniforge_installer_stays_on_macos():
    """The Miniforge3-Darwin-arm64.sh commands sit in a macOS note or tab and in no plan of another
    tab; the Linux uname form sits in a note or at column 0, never in a tab. On the local machine
    guide, which has a section per platform, the arm64 form is under macOS and the uname form
    under the Linux sections only."""
    pages = {
        'installation.md': ((None, 'note'), (None, None)),
        'manual_installation.md': (('macOS (Homebrew)', None), (None, 'note')),
    }
    for name, (macos, linux) in pages.items():
        page_steps = _page_steps(name)

        def where(needle, page_steps=page_steps):
            return [(s.tab, s.admonition) for s in page_steps if needle in s.command]

        assert where('Miniforge3-Darwin-arm64.sh') == [macos] * 2, name
        assert where('Miniforge3-$(uname)-$(uname -m).sh') == [linux] * 2, name
        tabs = {s.tab for s in page_steps} - {None, 'macOS (Homebrew)'}
        assert len(tabs) >= 2, (name, tabs)
        for tab in tabs:
            plan, _ = steps.select_steps(page_steps, tab)
            assert not [s.command for s in plan if 'Darwin' in s.command], (name, tab)
    guide = _page_steps('local_machine_guide.md')
    lines = (_REPO_ROOT / 'docs' / 'How-to' / 'local_machine_guide.md').read_text().splitlines()

    def heading(step):
        return next(ln for ln in reversed(lines[: step.line]) if ln.startswith('## '))

    def under(needle):
        return [heading(s) for s in guide if needle in s.command]

    assert under('Miniforge3-Darwin-arm64.sh') == ['## macOS'] * 2
    assert under('Miniforge3-$(uname)-$(uname -m).sh') == [
        '## Debian / Ubuntu Linux',
        '## Debian / Ubuntu Linux',
        '## Fedora / RedHat Linux',
        '## Fedora / RedHat Linux',
    ]
