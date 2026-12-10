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

# The upstream distribution atmodeller provides the same import package; it goes once the fork is in.
remove_upstream() {
    if pip show -q atmodeller >/dev/null 2>&1; then
        pip uninstall -y atmodeller || { echo "ERROR: pip could not uninstall atmodeller" >&2; exit 1; }
    fi
}

# An existing package folder is installed as it is, so it must hold the fork. A clone of another
# package (the upstream project) without local work is replaced as under --force; other folders stay.
fork_name="^[[:space:]]*name[[:space:]]*=[[:space:]]*[\"']fwl[-_.]atmodeller[\"']"
if [ "${get_force:-false}" != true ] && { [ -f "$workpath/pyproject.toml" ] || [ -f "$workpath/setup.py" ]; } &&
    ! grep -qiE "$fork_name" "$workpath/pyproject.toml" 2>/dev/null; then
    if [ ! -d "$workpath/.git" ]; then
        echo "ERROR: ${workpath%/} does not hold fwl-atmodeller; to replace it with a new clone, run" >&2
        echo "       bash tools/get_atmodeller.sh --force  from the PROTEUS folder" >&2
        exit 1
    fi
    guard_dirty_checkout "$workpath" get_atmodeller.sh
    echo "atmodeller: ${workpath%/} holds another package; a new clone of fwl-atmodeller replaces it"
    get_force=true
fi

install_existing_clone atmodeller "$workpath" get_atmodeller.sh "" "$module_ref" remove_upstream

# Detect SSH access to GitHub.
uri="$module_url"
[ "$(github_use_ssh)" != true ] || uri=$(github_ssh_url "$module_url")

echo "Cloning from GitHub"
echo "    $uri -> ${workpath%/}.tmp.$$"
clone_at_ref "$uri" "$module_ref" "$workpath"

# Install fwl-atmodeller as editable
pip install -U -e "$workpath" || { echo "ERROR: editable install failed" >&2; exit 1; }
remove_upstream

# Done
echo "Done!"
