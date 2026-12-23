"""Unit tests for the choice of the stellar spectrum in ``tools/postprocess.jl``.

The script needs AGNI and a full run, so the test runs its function ``star_index`` alone, in a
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


def test_each_snapshot_gets_the_newest_spectrum_written_before_it():
    """With spectra of 0, 10, 100 and 1000 yr, a snapshot takes the newest one at or before its
    time, also when several spectra lie between two snapshots or when it is the only sample; a
    snapshot from before the first spectrum takes the first."""
    if shutil.which('julia') is None:
        pytest.skip('needs julia')
    found = re.search(r'^star_index\(.*$', SCRIPT.read_text(), flags=re.M)
    assert found, 'tools/postprocess.jl has no function star_index'
    code = (
        found[0]
        + '\nprint(join([star_index([0, 10, 100, 1000], t) for t in (-1.0, 0.0, 9.9, 10.0, 500.0, 5e3)], " "))'
    )
    done = subprocess.run(
        ['julia', '--startup-file=no', '-e', code], capture_output=True, text=True, check=True
    )
    assert done.stdout == '1 1 1 2 3 4'
