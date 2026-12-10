#!/bin/bash
# Clone fwl-atmodeller (the FormingWorlds fork of atmodeller) into ./Atmodeller/ at the pinned
# commit and install it editable; an existing fork folder is installed as it is, a folder with another
# package moves aside, and --force replaces any folder.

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

# An existing package folder is installed as it is, so it must hold the fork. A folder with another
# package (the upstream project) moves aside whole, with every file in it, and a new clone follows.
fork_name="^[[:space:]]*name[[:space:]]*=[[:space:]]*[\"']fwl[-_.]atmodeller[\"']"
moved=""
put_back() {
    if [ -n "$moved" ] && [ ! -e "${workpath%/}" ] && mv "$moved" "${workpath%/}"; then
        echo "ERROR: the old folder is back at ${workpath%/}" >&2
    elif [ -n "$moved" ]; then
        echo "ERROR: the old folder stays at $moved" >&2
    fi
}
if [ "${get_force:-false}" != true ] && { [ -f "$workpath/pyproject.toml" ] || [ -f "$workpath/setup.py" ]; } &&
    ! grep -qiE "$fork_name" "$workpath/pyproject.toml" 2>/dev/null; then
    moved="${workpath%/}.upstream-$(date +%Y%m%d-%H%M%S)"
    while [ -e "$moved" ]; do moved="$moved-$$"; done
    mv "${workpath%/}" "$moved" || { echo "ERROR: could not move ${workpath%/} to $moved" >&2; exit 1; }
    trap 'put_back; exit 130' INT TERM
    echo "atmodeller: ${workpath%/} holds another package; it is now at $moved"
    echo "            when nothing in it is needed any more, delete it with: rm -rf $(printf '%q' "$moved")"
fi

install_existing_clone atmodeller "$workpath" get_atmodeller.sh "" "$module_ref" remove_upstream

# Detect SSH access to GitHub.
uri="$module_url"
[ "$(github_use_ssh)" != true ] || uri=$(github_ssh_url "$module_url")

echo "Cloning from GitHub"
echo "    $uri -> ${workpath%/}.tmp.$$"
( clone_at_ref "$uri" "$module_ref" "$workpath" ) || { put_back; exit 1; }
trap - INT TERM

# Install fwl-atmodeller as editable
pip install -U -e "$workpath" || {
    echo "ERROR: editable install failed; an installed upstream distribution atmodeller stays until this script succeeds" >&2
    [ -z "$moved" ] || echo "ERROR: the old folder is at $moved; to put it back:" \
        "rm -rf $(printf '%q' "${workpath%/}") && mv $(printf '%q %q' "$moved" "${workpath%/}")" >&2
    exit 1
}
remove_upstream

# Done
echo "Done!"
