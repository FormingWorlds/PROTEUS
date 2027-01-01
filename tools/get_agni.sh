#!/bin/bash
# Clone AGNI and run its Julia Pkg.instantiate.
#
# Wraps the upstream AGNI/src/get_agni.sh so the clone target and ref
# come from pyproject.toml's [tool.proteus.modules.agni] table. Use
# AGNI_GIT_URL / AGNI_GIT_REF env vars to override for local dev.
#
# Usage:
#   tools/get_agni.sh           # clone into ./AGNI/ at the pinned ref
#   tools/get_agni.sh 0         # also skip tests in AGNI's get_agni.sh
#   tools/get_agni.sh some/path # custom destination

set -euo pipefail

# Shared helpers: see tools/_get_common.sh.
source "$(dirname "${BASH_SOURCE[0]}")/_get_common.sh" || exit 1
use_proteus_julia

if ! command -v julia >/dev/null 2>&1; then
    echo "ERROR: julia is not on PATH. Install Julia first (see https://www.h-nicholls.space/AGNI/dev/howto/getting_started/)." >&2
    exit 1
fi

ag_url="${AGNI_GIT_URL:-$(python "$proteus_tools_dir/_module_pins.py" agni url)}"
ag_ref="${AGNI_GIT_REF:-$(python "$proteus_tools_dir/_module_pins.py" agni ref)}"

# "0" goes on to AGNI's own get_agni.sh, where it skips Pkg.test. --check only tests whether the
# AGNI folder can move to the pin: it stops with an error at local work.
skip_tests=""
dest="$proteus_root/AGNI"
case "${1:-}" in
    "" | --check) ;;
    0) skip_tests="0" ;;
    *) dest="$1" ;;
esac

if [ -n "$(ls -A "$dest" 2>/dev/null)" ]; then
    fetch_movable_clone "$dest" "$ag_ref"
elif [ "${1:-}" != --check ]; then
    echo "Cloning AGNI ($ag_url @ $ag_ref) into $dest..."
    git clone "$ag_url" "$dest"
fi
[ "${1:-}" != --check ] || exit 0
git -C "$dest" checkout --quiet "$ag_ref"

echo "AGNI at $(git -C "$dest" rev-parse --short HEAD)"

cd "$dest"
if [ -f src/get_agni.sh ]; then
    # The setup runs Julia, and make through it; a conda lib/ on LD_LIBRARY_PATH
    # shadows the libraries Julia ships, so clear it as the other Julia calls do.
    LD_LIBRARY_PATH="" bash src/get_agni.sh ${skip_tests}
else
    echo "WARNING: AGNI/src/get_agni.sh not found; skipping Pkg.instantiate." >&2
fi
