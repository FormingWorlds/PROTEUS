#!/usr/bin/env bash
set -euo pipefail

sha=e3315a8abe30c4eace9edb073b6c552b1d33cde9
python -m pip install --no-deps --force-reinstall "fwl-zephyrus @ git+https://github.com/FormingWorlds/ZEPHYRUS.git@$sha"
python - "$sha" <<'PY'
import json
import sys
from importlib.metadata import distribution
from pathlib import Path

import zephyrus

dist = distribution('fwl-zephyrus')
source = json.loads(dist.read_text('direct_url.json') or '{}')
commit = source.get('vcs_info', {}).get('commit_id')
path = Path(zephyrus.__file__).resolve()
print('ZEPHYRUS', dist.version, commit, path)
if commit != sys.argv[1] or path != dist.locate_file('zephyrus/__init__.py').resolve():
    sys.exit('ZEPHYRUS does not match the requested commit or installation path')
PY
