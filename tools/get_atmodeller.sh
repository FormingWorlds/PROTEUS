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

# atmodeller shares the environment with PROTEUS: every pip install of this script, the one in
# install_existing_clone included, adds the PROTEUS dependencies as a -c constraint file, on top of
# the constraints of pip.conf and PIP_CONSTRAINT. They are read here, before any folder changes.
proteus_deps=$(python -c 'import sys, tomllib; print(*tomllib.load(open(sys.argv[1], "rb"))["project"]["dependencies"], sep="\n")' \
    "$root/pyproject.toml") ||
    { echo "ERROR: cannot read the PROTEUS dependencies from $root/pyproject.toml" >&2; exit 1; }
pip() {
    [ "$1" = install ] || { command pip "$@"; return; }
    local file rc=0
    file=$(mktemp "${TMPDIR:-/tmp}/proteus-constraints.XXXXXX") ||
        { echo "ERROR: cannot create a temporary file for the pip constraints" >&2; return 1; }
    { printf '%s\n' "$proteus_deps" > "$file" && command pip "$@" -c "$file"; } || rc=$?
    rm -f "$file"
    return "$rc"
}

# The upstream distribution atmodeller provides the same import package; it goes once the fork is in.
remove_upstream() {
    if pip show -q atmodeller >/dev/null 2>&1; then
        pip uninstall -y atmodeller || { echo "ERROR: pip could not uninstall atmodeller" >&2; exit 1; }
    fi
}

# An existing package folder is installed as it is, so it must hold the fork. A folder with another
# package (the upstream project) is kept whole at a new path when the new clone takes its place.
fork_name="^[[:space:]]*name[[:space:]]*=[[:space:]]*[\"']fwl[-_.]atmodeller[\"']"
keep=""
if [ "${get_force:-false}" != true ] && { [ -f "$workpath/pyproject.toml" ] || [ -f "$workpath/setup.py" ]; } &&
    ! grep -qiE "$fork_name" "$workpath/pyproject.toml" 2>/dev/null; then
    keep="${workpath%/}.upstream-$(date +%Y%m%d-%H%M%S)"
    while [ -e "$keep" ] || [ -L "$keep" ]; do keep="$keep-$$"; done
    echo "atmodeller: ${workpath%/} holds another package; it moves to $keep once the new clone is in place"
fi
[ -n "$keep" ] || install_existing_clone atmodeller "$workpath" get_atmodeller.sh "" "$module_ref" remove_upstream

# Detect SSH access to GitHub.
uri="$module_url"
[ "$(github_use_ssh)" != true ] || uri=$(github_ssh_url "$module_url")

echo "Cloning from GitHub"
echo "    $uri -> ${workpath%/}.tmp.$$"
clone_at_ref "$uri" "$module_ref" "$workpath" "$keep"
[ -e "$keep" ] || [ -L "$keep" ] || keep=""
if [ -n "$keep" ]; then
    echo "atmodeller: the old folder is now at $keep"
    echo "            when nothing in it is needed any more, delete it with: rm -rf $(printf '%q' "$keep")"
fi

# Install fwl-atmodeller as editable
pip install -U -e "$workpath" || {
    echo "ERROR: editable install failed; an installed upstream distribution atmodeller stays until this script succeeds; start no PROTEUS run until then" >&2
    echo "       pip ran with the PROTEUS dependency ranges of pyproject.toml as constraints; a conflict that pip reports above can come from them" >&2
    [ -z "$keep" ] || echo "ERROR: the old folder is at $keep; to put it back:" \
        "rm -rf $(printf '%q' "${workpath%/}") && mv $(printf '%q %q' "$keep" "${workpath%/}")" >&2
    exit 1
}
remove_upstream

# Done
echo "Done!"
