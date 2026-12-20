#!/bin/bash
# Keep the Aragog interface and its SUNDIALS extension together.
set -eu

bash "$(dirname "$0")/get_aragog.sh" --cvode
python -c "from aragog.solver.cvode import available; raise SystemExit(not available())"
