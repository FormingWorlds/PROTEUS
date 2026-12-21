#!/bin/bash
# Keep an editable Aragog installation when it can already use CVODE.
set -eu

probe='from aragog.solver.cvode import available; raise SystemExit(not available())'
if python -c "$probe" >/dev/null 2>&1; then
    exit 0
fi

# pip can report a damaged extension as installed.
if python -m pip show sundials4py >/dev/null 2>&1 &&
    ! python -c 'from sundials4py import core, cvodes' >/dev/null 2>&1; then
    python -m pip install --force-reinstall --no-deps --no-cache-dir 'sundials4py==7.9.0'
    if python -c "$probe" >/dev/null 2>&1; then
        exit 0
    fi
fi

source "$(dirname "${BASH_SOURCE[0]}")/_get_common.sh" || exit 1
bash "$proteus_tools_dir/get_aragog.sh" --cvode
python -c "$probe"
