#!/bin/bash
# Keep the Aragog interface and its SUNDIALS extension together.
set -eu

source "$(dirname "${BASH_SOURCE[0]}")/_get_common.sh" || exit 1
bash "$proteus_tools_dir/get_aragog.sh" --cvode
python -c "from aragog.solver.cvode import available; raise SystemExit(not available())"
