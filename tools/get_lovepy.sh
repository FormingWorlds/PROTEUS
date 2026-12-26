#!/bin/bash
# Download and install LovePy

# Shared helpers: see tools/_get_common.sh.
source "$(dirname "${BASH_SOURCE[0]}")/_get_common.sh" || exit 1
use_proteus_julia || exit 1

# Julia installed?
if ! [ -x "$(command -v julia)" ]; then
  echo 'ERROR: Julia is not installed.' >&2
  exit 1
fi

# Resolve the pinned LovePy URL + ref from pyproject.toml. Julia's Pkg.add
# accepts a `rev=` kwarg for a specific commit / tag / branch.
resolve_module_pin lovepy || exit 1
lp_url="$module_url"
lp_ref="$module_ref"

echo "Installing LovePy into Julia environment ($lp_url @ $lp_ref)..."
LD_LIBRARY_PATH="" julia -e "using Pkg; Pkg.add(url=\"$lp_url\", rev=\"$lp_ref\")" || exit 1
LD_LIBRARY_PATH="" julia -e 'using LovePy; println("Installed to: "*pathof(LovePy))' || exit 1

echo "Done!"
