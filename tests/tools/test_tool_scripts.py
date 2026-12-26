"""Run installer and coverage scripts with isolated commands and files."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]
TOOLS = Path(__file__).resolve().parents[2] / 'tools'


def _stub(folder, name, body):
    """Add an executable stand-in to the test path."""
    path = folder / name
    path.write_text('#!/bin/bash\nset -eu\n' + body + '\n')
    path.chmod(0o755)


@pytest.fixture
def run_script(tmp_path):
    """Isolate the installer home and replace network commands."""
    (tmp_path / '_get_common.sh').write_text("""
make_room() { return 0; }
use_proteus_julia() { return 0; }
resolve_module_pin() { module_url=test; module_ref=test; [[ "$FAIL" != pin ]] || exit 1; }
""")
    _stub(
        tmp_path,
        'git',
        """mkdir -p prt/petitRADTRANS/opacities
touch prt/petitRADTRANS/{__file_conversion.py,opacities/opacities.py}""",
    )
    _stub(
        tmp_path,
        'python',
        '''if [[ "$1" == -m ]]; then exit 0; fi
exec "$PY" "$@"''',
    )
    (tmp_path / 'prt_fixture').mkdir()
    (tmp_path / 'prt_fixture/radtrans.py').write_text("""
from pathlib import Path
import os
home = Path.home()
def Radtrans(**kwargs):
    path = home/'.petitradtrans/petitradtrans_config_file.ini'
    path.parent.mkdir(exist_ok=True)
    if 'rayleigh_species' in kwargs:
        assert 'HITEMP' in path.read_text()
        if os.environ['FAIL']=='import':
            raise RuntimeError('import failed')
    else:
        path.write_text('[Aliases]\\n[Paths]\\nprt_input_data_path = old\\n'
                        f'prt_outputs_path = {home}/petitRADTRANS/outputs\\n')
""")
    (tmp_path / 'prt_fixture/__init__.py').touch()
    (tmp_path / 'petitRADTRANS').symlink_to(tmp_path / 'prt_fixture')
    (tmp_path / 'proteus/utils').mkdir(parents=True)
    (tmp_path / 'proteus/__init__.py').write_text("""
import os
assert os.environ['HOME'] == os.environ['USER_HOME'], 'Julia packages not found'
""")
    (tmp_path / 'proteus/utils/constants.py').write_text(
        'prt_cia_species = prt_rayleigh_species = []'
    )
    _stub(
        tmp_path,
        'julia',
        """echo "$*" >> julia.log
if [[ "$*" == *Pkg.add* ]]; then [[ "$FAIL" != add ]]; else [[ "$FAIL" != load ]]; fi""",
    )

    def run(script, fail=''):
        """Run one script without access to the actual user config."""
        shutil.copyfile(TOOLS / script, tmp_path / script)
        return subprocess.run(
            ['bash', script],
            cwd=tmp_path,
            text=True,
            capture_output=True,
            env={
                'HOME': str(tmp_path),
                'USER_HOME': str(tmp_path),
                'PATH': f'{tmp_path}:/usr/bin:/bin',
                'PY': sys.executable,
                'PYTHONPATH': str(tmp_path),
                'FAIL': fail,
                'FWL_DATA': str(tmp_path / 'data'),
            },
            timeout=15,
        )

    return run


@pytest.mark.parametrize('fail,calls', [('pin', 0), ('add', 1), ('load', 2), ('', 2)])
def test_lovepy_status(run_script, tmp_path, fail, calls):
    """Stop at the first failed command and report success only after import."""
    result = run_script('get_lovepy.sh', fail)
    log = tmp_path / 'julia.log'
    assert (len(log.read_text().splitlines()) if log.exists() else 0) == calls
    assert (result.returncode == 0) == (not fail)
    assert ('Done!' in result.stdout) == (not fail)


@pytest.mark.parametrize('kind', ['file', 'link', 'folder', 'absent'])
@pytest.mark.parametrize('fail', ['', 'import'])
def test_prt_config(run_script, tmp_path, kind, fail):
    """Neither an installation nor a failed import replaces a config or backup."""
    path = tmp_path / '.petitradtrans/petitradtrans_config_file.ini'
    path.parent.mkdir()
    backup = path.with_suffix('.ini.bak')
    backup.write_bytes(b'backup')
    if kind == 'link':
        path.symlink_to(tmp_path / 'mine')
    user_file = path / 'mine' if kind == 'folder' else path
    if kind == 'folder':
        path.mkdir()
    if kind != 'absent':
        user_file.write_bytes(b'user')
    result = run_script('get_prt.sh', fail)
    assert backup.read_bytes() == b'backup'
    assert (result.returncode == 0) == (not fail), result.stderr
    assert not list(path.parent.glob('setup.*'))
    data_line = f'prt_input_data_path = {tmp_path}/data/prt/input_data'
    if kind != 'absent':
        assert user_file.is_file() and user_file.read_bytes() == b'user'
        assert path.is_symlink() == (kind == 'link')
        assert all((s in result.stdout) == (not fail) for s in (data_line, 'HITEMP'))
    elif fail:
        assert not path.exists()
    else:
        lines = path.read_text().splitlines()
        assert data_line in lines
        assert f'prt_outputs_path = {tmp_path}/petitRADTRANS/outputs' in lines
        path.write_bytes(b'edited')
        assert run_script('get_prt.sh').returncode == 0
        assert path.read_bytes() == b'edited' and backup.read_bytes() == b'backup'


@pytest.mark.parametrize('bc', [True, False])
def test_priority_percentages(run_script, tmp_path, bc):
    """Read the percentage beside a Missing column and print the total below the limit."""
    _stub(tmp_path, 'pytest', 'exit 0')
    if bc:
        _stub(tmp_path, 'bc', 'echo 0')
    _stub(
        tmp_path,
        'coverage',
        """cat <<'EOF'
Name Stmts Miss Cover Missing
-----------------------------
full.py 100 0 100%
first.py 100 50 50% 2-51
next.py 100 20 80.0% 3, 7-25
middle.py 1000 201 79.9% 1-201
last.py 1000 501 49.9% 5->8, 9-509
-----------------------------
TOTAL 2300 772 66.4%
EOF
[[ "$*" == *--fail-under=0* ]] && exit 0
echo 'Coverage failure: total of 66.4 is less than fail-under=90.00'
exit 2""",
    )
    result = run_script('coverage_analysis.sh')
    assert result.returncode == 0, result.stderr
    report, low = result.stdout.split('Priority Modules')
    assert 'WARN first.py' in report and 'OK next.py' in report
    assert 'OK full.py: 100%' in report
    assert low.partition('Tips:')[0].splitlines()[-2] == 'TOTAL 2300 772 66.4%'
    assert 'WARN middle.py' in report and 'LOW last.py' in report
    assert 'TOTAL' not in report
    assert [s for s in low.splitlines() if s.startswith('- ')] == ['- last.py (49.9%)']


def test_coverage_report_failure(run_script, tmp_path):
    """Without a coverage report the script fails and lists no module."""
    _stub(tmp_path, 'pytest', 'exit 0')
    _stub(tmp_path, 'coverage', "echo 'No data to report.'\nexit 1")
    result = run_script('coverage_analysis.sh')
    assert result.returncode == 1
    assert 'No data to report.' in result.stdout
    assert 'Priority Modules' not in result.stdout
