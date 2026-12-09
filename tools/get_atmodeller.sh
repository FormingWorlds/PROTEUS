#!/bin/bash
# Clone fwl-atmodeller (the FormingWorlds fork of atmodeller) into ./Atmodeller/ at the pinned
# commit and install it editable; an existing folder is installed as it is, and --force replaces it.

set -euo pipefail

echo "Set up atmodeller..."

# Shared helpers: see tools/_get_common.sh.
source "$(dirname "${BASH_SOURCE[0]}")/_get_common.sh" || exit 1

# Path to PROTEUS folder
root="$proteus_root"

get_parse_args "$@"
workpath="$root/Atmodeller/"

resolve_module_pin atmodeller

# The upstream distribution atmodeller provides the same import package; it goes before the install.
remove_upstream() {
    if pip show -q atmodeller >/dev/null 2>&1; then
        pip uninstall -y atmodeller || { echo "ERROR: pip could not uninstall atmodeller" >&2; exit 1; }
    fi
}

# An existing folder is installed as it is, so it must be the fork and not the upstream project.
if [ "${get_force:-false}" != true ] && [ -f "$workpath/pyproject.toml" ]; then
    if ! grep -qE '^name *= *"fwl-atmodeller"' "$workpath/pyproject.toml"; then
        echo "ERROR: ${workpath%/} is not a clone of fwl-atmodeller; to replace it with one, run" >&2
        echo "       bash tools/get_atmodeller.sh --force  from the PROTEUS folder" >&2
        exit 1
    fi
    remove_upstream
fi

install_existing_clone atmodeller "$workpath" get_atmodeller.sh "" "$module_ref"

# Detect SSH access to GitHub.
uri="$module_url"
[ "$(github_use_ssh)" != true ] || uri=$(github_ssh_url "$module_url")

echo "Cloning from GitHub"
echo "    $uri -> ${workpath%/}.tmp.$$"
clone_at_ref "$uri" "$module_ref" "$workpath"

# Install fwl-atmodeller as editable
remove_upstream
pip install -U -e "$workpath" || { echo "ERROR: editable install failed" >&2; exit 1; }

# Done
echo "Done!"
