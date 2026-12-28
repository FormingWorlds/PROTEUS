"""Generate the sulfur start profiles with the AGNI source pinned in pyproject.toml.

Run python tools/generate_s2_starts.py s2_columns.json from a full checkout. The
output is tests/data/atmos_clim/s2_columns.json with new 'end_column' and
'passage_column'. Both solves start from the profiles of the seed, a fixed earlier
version of this file in the git history, so a repeat never starts from its own output.
For a source archive, pass the seed file with --seed. The SHA256 checks identify the
seed and the Julia sources. The output checksum goes to stderr.

The sulfur test setup uses 50 layers, 64 Proudspire bands, real gas, no Rayleigh
scattering, perturb_all, dx_max = 15 K and 70 steps per attempt at loop 5.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests/helpers'), str(ROOT), str(ROOT / 'src')]

STORE = ROOT / 'tests/data/atmos_clim/s2_columns.json'
AGNI = '784e425d8fcc433d39548a3c90cb678ac207eb32'
SOURCE_SHA256 = '2d98f893ad78ca05828ef8bd456b3cc277eff13904d570bf60052de8d7a26548'
SEED_BLOB = '0067cc574a392f6c133016ccb8a3d3b507944db2'
SEED_SHA256 = '03ddb1f1908b1ade52cc27b82cd43945598b26e49944a0738394ebd7174970a7'


def _profile(s2, setup, case, rows):
    """Return cell pressures [Pa] and temperatures [K] after the last accepted row."""
    atmos = s2._column(setup, rows[0], case)
    try:
        for row in rows:
            result = s2._solve(setup, atmos, row)
            p, t = result['p'], result['tmp']
            if not s2._converged(result) or not (
                p.shape == t.shape == (50,)
                and np.isfinite(p).all()
                and p[0] > 0
                and (np.diff(p) > 0).all()
            ):
                raise ValueError(f'Invalid {case} column at {row["T_surf"]} K')
        return {'p_Pa': p.tolist(), 'tmp_K': t.tolist()}
    finally:
        s2.agni_mod.deallocate_atmos(atmos)


def _generate(seed):
    """Return the store with both warm starts solved again and every other entry unchanged."""
    from tests.atmos_clim import test_slow_s2_saturation as s2

    store, old = json.loads(STORE.read_bytes()), json.loads(seed.read_bytes())
    base, change = old['passage_row'], old['passage_change']
    with patch.object(s2, 'STORE', seed), s2._agni_setup() as setup:
        src = Path(setup[1]['agni']) / 'src'
        digest = hashlib.sha256()
        for path in sorted(src.rglob('*.jl')):
            digest.update(path.read_bytes())
        if digest.hexdigest() != SOURCE_SHA256:
            raise ValueError(f'Expected the Julia source of AGNI {AGNI}')
        hot = s2._row('end_row', T_surf=1500.0, T_magma=1500.0)
        store['end_column'] = _profile(s2, setup, 'end', [hot])
        rows = [
            s2._row('passage_row', **{k: base[k] + n * dk for k, dk in change.items()})
            for n in old['passage_steps'][:6]
        ]
        store['passage_column'] = _profile(s2, setup, 'passage', rows + rows[-2::-1])
    body = ',\n'.join(
        f'{json.dumps(k)}: {json.dumps(v, allow_nan=False)}' for k, v in store.items()
    )
    return ('{\n' + body + '\n}\n').encode()


def main():
    """Write the complete data file to a new file after both solves succeed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=Path)
    args = parser.parse_args()
    pin = tomllib.loads((ROOT / 'pyproject.toml').read_text())['tool']['proteus']['modules'][
        'agni'
    ]
    if pin['ref'] != AGNI:
        raise ValueError(f'Expected AGNI {AGNI}')
    data = (
        args.seed.read_bytes()
        if args.seed
        else subprocess.check_output(['git', 'cat-file', 'blob', SEED_BLOB], cwd=ROOT)
    )
    if hashlib.sha256(data).hexdigest() != SEED_SHA256:
        raise ValueError('Unexpected sulfur seed file')
    with tempfile.TemporaryDirectory() as folder:
        seed = Path(folder) / 'seed.json'
        seed.write_bytes(data)
        output = _generate(seed)
    print('SHA256', hashlib.sha256(output).hexdigest(), file=sys.stderr)
    with args.output.open('xb') as f:
        f.write(output)


if __name__ == '__main__':
    main()
