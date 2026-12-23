"""Unit tests for the choice of the stellar spectrum in ``tools/postprocess.jl``.

The script needs AGNI and a full run, so the tests run its function ``star_paths`` alone, in a
Julia process without packages.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

SCRIPT = Path(__file__).parents[2] / 'tools' / 'postprocess.jl'


def _star_paths(years, spfile=''):
    """Spectrum file of each snapshot time in `years` [yr], with spectra of 0, 10, 100 and 1000 yr."""
    if shutil.which('julia') is None:
        pytest.skip('needs julia')
    script = SCRIPT.read_text()
    found = re.search(r'^function star_paths.*?^end$', script, flags=re.M | re.S)
    assert found, 'tools/postprocess.jl has no function star_paths'
    assert script.count('star_paths(') == 2, 'the script does not call star_paths once'
    call = f'star_paths("data", [0, 10, 100, 1000], {years}, "{spfile}")'
    done = subprocess.run(
        ['julia', '--startup-file=no', '-e', f'{found[0]}\nprint(join({call}, " "))'],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.split(' ')


def test_each_snapshot_gets_the_newest_spectrum_written_before_it():
    """A snapshot takes the newest spectrum at or before its time, also when several spectra lie
    between two snapshots or when it is the only sample; a snapshot from before the first
    spectrum takes the first."""
    paths = _star_paths([-1.0, 0.0, 9.9, 10.0, 500.0, 5e3])
    assert paths == [f'data/{year}.sflux' for year in (0, 0, 0, 10, 100, 1000)]
    assert _star_paths([500.0]) == ['data/100.sflux']


def test_a_spectral_file_of_the_user_keeps_its_own_star():
    """A spectral file given on the command line holds a stellar spectrum, so no snapshot gets
    another one (an empty path), whatever the number of samples."""
    assert _star_paths([0.0, 500.0, 5e3], spfile='runtime.sf') == ['', '', '']
    assert _star_paths([500.0], spfile='runtime.sf') == ['']
