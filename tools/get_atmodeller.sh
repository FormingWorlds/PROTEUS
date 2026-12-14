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

# atmodeller shares the environment with PROTEUS: its pip installs run with the PROTEUS dependencies
# (jax, equinox, ...) as constraints, after any constraint file that the caller set. The file exists
# only around an install, so the EXIT trap of clone_at_ref cannot leave it behind.
proteus_constraints() {
    pins=$(mktemp "${TMPDIR:-/tmp}/proteus-constraints.XXXXXX") ||
        { echo "ERROR: cannot create a temporary file for the pip constraints" >&2; exit 1; }
    trap 'rm -f "$pins"' EXIT
    python -c 'import sys, tomllib; print(*tomllib.load(open(sys.argv[1], "rb"))["project"]["dependencies"], sep="\n")' \
        "$root/pyproject.toml" > "$pins" ||
        { echo "ERROR: cannot read the PROTEUS dependencies from $root/pyproject.toml" >&2; exit 1; }
    constraints="${PIP_CONSTRAINT:+$PIP_CONSTRAINT }$pins"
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
if [ -z "$keep" ]; then
    proteus_constraints
    PIP_CONSTRAINT="$constraints" install_existing_clone atmodeller "$workpath" get_atmodeller.sh "" \
        "$module_ref" remove_upstream
    rm -f "$pins"
fi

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
proteus_constraints
PIP_CONSTRAINT="$constraints" pip install -U -e "$workpath" || {
    echo "ERROR: editable install failed; an installed upstream distribution atmodeller stays until this script succeeds; start no PROTEUS run until then" >&2
    echo "       pip ran with the PROTEUS dependency ranges of pyproject.toml as constraints: an atmodeller that needs a version outside them does not install" >&2
    [ -z "$keep" ] || echo "ERROR: the old folder is at $keep; to put it back:" \
        "rm -rf $(printf '%q' "${workpath%/}") && mv $(printf '%q %q' "$keep" "${workpath%/}")" >&2
    exit 1
}
remove_upstream

# Done
echo "Done!"
