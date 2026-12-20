#!/bin/bash
# Keep the Aragog interface and its SUNDIALS extension together.
set -eu

python -m pip install \
    'fwl-aragog @ git+https://github.com/FormingWorlds/aragog.git@074232a71177b172e0aafa91eb6083d03b34d91b' \
    'sundials4py==7.9.0'
python -c "from aragog.solver.cvode import available; raise SystemExit(not available())"
