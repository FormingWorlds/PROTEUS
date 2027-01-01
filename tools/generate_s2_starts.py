"""Solve 2 start columns of the sulfur tests again, for AGNI 784e425d.

Run python tools/generate_s2_starts.py NEW_FILE with this AGNI installed. NEW_FILE is
tests/data/atmos_clim/s2_columns.json with a new 'end_column' and 'passage_column'. Both
solves start from tests/data/atmos_clim/s2_first_starts.json, never from their own earlier
result, so the same machine gives the same file again. Its SHA256 goes to stderr.

'end_column' is the solution at a surface of 1500 K, 1 step of 2 K above the first surface
of its series. 'passage_column' is the solution at the first row of its series, after 5 rows
forward and back: AGNI accepts a solve on its flux, so the thin top layers of a single solve
can keep a part of the start.

The test module sets the solver: 50 layers, 64 Proudspire bands, real gas, no Rayleigh
scattering, perturb_all, dx_max = 15 K and 70 steps per attempt at loop 5. For another
AGNI, change AGNI and SOURCE_SHA256 here, 'provenance' in the data file, and the AGNI commit and
the far start on docs/Validation/atmos_clim/sulfur_condensation.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'tests/data/atmos_clim'
AGNI = '784e425d8fcc433d39548a3c90cb678ac207eb32'
SOURCE_SHA256 = '2d98f893ad78ca05828ef8bd456b3cc277eff13904d570bf60052de8d7a26548'


def _profile(s2, setup, case, rows):
    """Return cell pressures [Pa] and temperatures [K] after the last of the solved rows."""
    atmos = s2._column(setup, rows[0], case)
    try:
        for row in rows:
            result = s2._solve(setup, atmos, row)
            p, t = result['p'], result['tmp']
            if not (
                s2.converged(result)
                and p.shape == t.shape == (50,)
                and np.isfinite([p, t]).all()
                and min(p[0], t.min()) > 0
                and (np.diff(p) > 0).all()
            ):
                raise ValueError(f'Invalid {case} column at {row["T_surf"]} K')
        return {'p_Pa': p.tolist(), 'tmp_K': t.tolist()}
    finally:
        s2.agni_mod.deallocate_atmos(atmos)


def _generate():
    """Return the text of the store with both start columns solved again."""
    from tests.atmos_clim import test_slow_s2_saturation as s2

    store = json.loads((DATA / 's2_columns.json').read_text())
    first = json.loads((DATA / 's2_first_starts.json').read_text())
    with tempfile.TemporaryDirectory() as folder:
        start = Path(folder) / 'start.json'
        start.write_text(json.dumps(store | first))
        with patch.object(s2, 'STORE', start), s2._agni_setup() as setup:
            paths = sorted(Path(setup[1]['agni'], 'src').rglob('*.jl'))
            source = hashlib.sha256(b''.join(path.read_bytes() for path in paths)).hexdigest()
            if source != SOURCE_SHA256:
                raise ValueError(f'Expected the Julia source of AGNI {AGNI}, found {source}')
            hot = s2._row('end_row', T_surf=1500.0, T_magma=1500.0)
            store['end_column'] = _profile(s2, setup, 'end', [hot])
            rows = s2.passage_rows(store)[:6]
            store['passage_column'] = _profile(s2, setup, 'passage', rows + rows[-2::-1])
    lines = (f'{json.dumps(k)}: {json.dumps(v, allow_nan=False)}' for k, v in store.items())
    return '{\n' + ',\n'.join(lines) + '\n}\n'


def main():
    """Write the new data file after both solves succeed; never overwrite a file."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('output', type=Path)
    output = parser.parse_args().output
    if output.exists() or not os.access(output.parent, os.W_OK):
        parser.error(f'{output} must be a new file in a folder that you can write to')
    sys.path[:0] = [str(ROOT / 'tests/helpers'), str(ROOT), str(ROOT / 'src')]
    text = _generate()
    with output.open('x') as f:
        f.write(text)
    print('SHA256', hashlib.sha256(text.encode()).hexdigest(), file=sys.stderr)


if __name__ == '__main__':
    main()
