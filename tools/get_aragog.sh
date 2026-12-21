#!/bin/bash
# Clone Aragog into ./aragog/ and install it editable. A new clone, and the one --force puts in
# place of an old one, takes the Aragog branch named like the PROTEUS feature branch, if any, else
# the fwl-aragog floor tag. An existing folder is installed as it is; only --force replaces it.

aragog_https="https://github.com/FormingWorlds/aragog.git"
source "$(dirname "${BASH_SOURCE[0]}")/_get_common.sh" || exit 1

# --cvode installs the minimum requirement without a checkout.
for arg in "$@"; do
    [ "$arg" = --cvode ] || continue
    if [ "$#" -ne 1 ]; then
        echo "Use --cvode alone to install Aragog without a checkout." >&2
        exit 2
    fi
    floor=$(python "$proteus_tools_dir/_module_pins.py" fwl-aragog floor) || exit 1
    exec python -m pip install "fwl-aragog>=$floor"
done

echo "Set up Aragog..."

# Path to PROTEUS folder
root="$proteus_root"

get_parse_args "$@"
get_pairs_branch=true
workpath="$root/aragog/"
install_existing_clone fwl-aragog "$workpath" get_aragog.sh

# The new clone replaces the checkout only once it is on its branch or release tag.
tmp_clone="${workpath%/}.tmp.$$"
rm -rf "$tmp_clone"
trap 'rm -rf "$tmp_clone"' EXIT

# Check SSH access to GitHub
use_ssh=$(github_use_ssh)

# Download
echo "Cloning from GitHub"
if [ "$use_ssh" = true ]; then
    uri="git@github.com:FormingWorlds/aragog.git"
else
    uri="$aragog_https"
fi
echo "    $uri -> $tmp_clone"
git clone "$uri" "$tmp_clone" ||
    { echo "ERROR: git clone failed$(unchanged_note "$workpath")" >&2; exit 1; }

checkout_paired_or_floor fwl-aragog "$tmp_clone" aragog

swap_in_checkout "$tmp_clone" "$workpath" || exit 1
trap - EXIT

# Install aragog package as editable
pip install -U -e "${workpath%/}" || { echo "ERROR: editable install failed" >&2; exit 1; }

# Done
echo "Done!"
