#!/usr/bin/env bash
# =============================================================================
# get_spider.sh — Download and compile SPIDER for PROTEUS
# =============================================================================
#
# Clones the SPIDER interior evolution model from GitHub and compiles it
# against a local PETSc installation. PETSc must be installed first
# (via get_petsc.sh).
#
# SPIDER is a pure C code that uses PETSc for numerics and sundials2 for
# ODE integration. The Makefile includes PETSc's build rules, so PETSC_DIR
# and PETSC_ARCH must be set correctly.
#
# Supported platforms:
#   - macOS 10.15 (Catalina) and later, Intel and Apple Silicon
#   - Linux (Ubuntu, Debian, Fedora/RHEL, HPC clusters)
#
# Prerequisites:
#   - PETSc built via ./tools/get_petsc.sh (must complete first)
#   - C compiler accessible via MPI wrapper (mpicc)
#   - git (for cloning the repository)
#
# Usage:
#   ./tools/get_spider.sh              # clone into ./SPIDER/
#   ./tools/get_spider.sh /path/to/dir # clone into specified directory
#
# The script is also called programmatically by proteus install-all
# (see src/proteus/utils/data.py:get_spider).
#
# =============================================================================

set -e

# -----------------------------------------------------------------------------
# Shared helpers, portable_realpath among them: see tools/_get_common.sh.
# -----------------------------------------------------------------------------
source "$(dirname "${BASH_SOURCE[0]}")/_get_common.sh" || exit 1

# -----------------------------------------------------------------------------
# Error handling: report which step failed on any non-zero exit
# -----------------------------------------------------------------------------
current_step="initialising"
on_error() {
    local rc=$?  # must be first line — captures the failing command's exit code
    echo ""
    echo "========================================"
    echo " ERROR: SPIDER installation failed"
    echo ""
    echo " Step that failed: $current_step"
    echo " Command:          $BASH_COMMAND"
    echo " Exit code:        $rc"
    echo ""
    echo " Troubleshooting:"
    case "$current_step" in
        *"Cloning"*)
            echo "   - Check your internet connection"
            echo "   - Verify you can reach GitHub: git ls-remote https://github.com/FormingWorlds/SPIDER.git"
            echo "   - If using SSH, check your SSH key: ssh -T git@github.com"
            ;;
        *"Building"*)
            echo "   - Check the compiler output above for errors"
            echo "   - Verify mpicc is working: mpicc --version"
            echo "   - Verify PETSc is intact: ls \$PETSC_DIR/\$PETSC_ARCH/lib/libpetsc.*"
            echo "   - On macOS: ensure SDKROOT is set (xcrun --show-sdk-path)"
            echo "   - See PROTEUS docs/How-to/troubleshooting.md for platform-specific fixes"
            ;;
        *"Verif"*)
            echo "   - The build completed without make errors but no binary was produced"
            echo "   - This usually indicates a linker failure that was suppressed"
            echo "   - Try rebuilding with verbose output: cd $workpath && make V=1"
            ;;
        *)
            echo "   - See docs/How-to/troubleshooting.md for platform-specific advice"
            ;;
    esac
    echo ""
    echo " PETSc environment used:"
    echo "   PETSC_DIR  = ${PETSC_DIR:-<not set>}"
    echo "   PETSC_ARCH = ${PETSC_ARCH:-<not set>}"
    echo "========================================"
}
trap on_error ERR

# -----------------------------------------------------------------------------
# 1. Detect platform and set PETSC_ARCH
# -----------------------------------------------------------------------------
current_step="Detecting platform"

if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    PETSC_ARCH=arch-linux-c-opt
elif [[ "$OSTYPE" == "darwin"* ]]; then
    PETSC_ARCH=arch-darwin-c-opt
else
    echo "ERROR: Unsupported OS type '$OSTYPE'. Only Linux and macOS are supported."
    exit 1
fi

# -----------------------------------------------------------------------------
# 2. Locate and validate PETSc installation
# -----------------------------------------------------------------------------
current_step="Validating PETSc installation"

# The repo root comes from this script's location, through the shared
# helpers, rather than from the caller's CWD: data.py:get_spider() invokes
# the script without setting cwd.
#
# PETSc is expected at <repo root>/petsc/.
petsc_path="$proteus_root/petsc"
if [[ ! -d "$petsc_path" ]]; then
    echo "ERROR: petsc/ directory not found at $petsc_path."
    echo "Run ./tools/get_petsc.sh first to install PETSc."
    exit 1
fi
PETSC_DIR=$(portable_realpath "$petsc_path")

# Verify PETSc was actually built (not just downloaded/configured).
# The library name varies by platform:
#   macOS:  libpetsc.dylib
#   Linux:  libpetsc.so or libpetsc.so.X.Y (versioned, symlink may be absent)
petsc_lib_dir="$PETSC_DIR/$PETSC_ARCH/lib"
petsc_lib_found=false
for f in "$petsc_lib_dir"/libpetsc.*; do
    if [[ -f "$f" ]]; then
        petsc_lib_found=true
        break
    fi
done
if [[ "$petsc_lib_found" != "true" ]]; then
    echo "ERROR: PETSc library not found in $petsc_lib_dir."
    echo "PETSc may have been downloaded but not compiled successfully."
    echo "Re-run ./tools/get_petsc.sh to rebuild."
    exit 1
fi

# Verify PETSc's Makefile includes exist (required by SPIDER's Makefile)
petsc_conf_dir="$PETSC_DIR/lib/petsc/conf"
if [[ ! -f "$petsc_conf_dir/variables" ]] || \
   [[ ! -f "$petsc_conf_dir/rules" ]]; then
    echo "ERROR: PETSc configuration files not found in $petsc_conf_dir."
    echo "The PETSc installation appears incomplete. Re-run ./tools/get_petsc.sh."
    exit 1
fi

export PETSC_ARCH
export PETSC_DIR

echo "PETSC_DIR  = $PETSC_DIR"
echo "PETSC_ARCH = $PETSC_ARCH"

# -----------------------------------------------------------------------------
# 3. macOS-specific environment setup
# -----------------------------------------------------------------------------
if [[ "$OSTYPE" == "darwin"* ]]; then
    # Set SDKROOT so the compiler can find macOS system headers.
    # Required on Catalina+ where headers are no longer in /usr/include.
    if command -v xcrun >/dev/null 2>&1; then
        export SDKROOT
        SDKROOT=$(xcrun --show-sdk-path)
        echo "SDKROOT    = $SDKROOT"
    fi
fi

# -----------------------------------------------------------------------------
# 4. Verify build tools are available
# -----------------------------------------------------------------------------
current_step="Verifying build tools"

if ! command -v mpicc >/dev/null 2>&1; then
    echo "ERROR: mpicc not found. A C compiler with MPI support is required."
    if [[ "$OSTYPE" == "darwin"* ]]; then
        echo "Install via Homebrew: brew install open-mpi"
    else
        echo "Install via package manager, e.g.: sudo apt install libopenmpi-dev"
    fi
    exit 1
fi

if ! command -v make >/dev/null 2>&1; then
    echo "ERROR: make not found. Install build tools for your platform."
    exit 1
fi

if ! command -v git >/dev/null 2>&1; then
    echo "ERROR: git not found. Install git to clone the SPIDER repository."
    exit 1
fi

# -----------------------------------------------------------------------------
# 5. Clone SPIDER from GitHub
# -----------------------------------------------------------------------------
current_step="Cloning SPIDER from GitHub"

# Default install directory: ./SPIDER/ ; override via first argument.
# The --force flag is separated from the optional path argument.
get_parse_args "$@"
workpath="SPIDER"
if [[ -n "$get_install_path" ]]; then
    workpath="$get_install_path"
fi

# Resolve the pinned URL + ref from pyproject.toml. Allow override via
# the SPIDER_GIT_URL / SPIDER_GIT_REF env vars for local dev.
sp_url="${SPIDER_GIT_URL:-$(python "$proteus_tools_dir/_module_pins.py" spider url)}"
sp_ref="${SPIDER_GIT_REF:-$(python "$proteus_tools_dir/_module_pins.py" spider ref)}"
make_room "$workpath" get_spider.sh "$sp_url"

echo ""
echo "Cloning SPIDER from GitHub..."

git clone "$sp_url" "$workpath"
git -C "$workpath" checkout --quiet "$sp_ref"

# -----------------------------------------------------------------------------
# 6. Build SPIDER
# -----------------------------------------------------------------------------
current_step="Building SPIDER (make)"

# Determine number of parallel jobs.
# Uses nproc (Linux) or sysctl (macOS) to detect available CPU cores.
if command -v nproc >/dev/null 2>&1; then
    njobs=$(nproc)
elif command -v sysctl >/dev/null 2>&1; then
    njobs=$(sysctl -n hw.ncpu)
else
    njobs=2
fi

echo ""
echo "Building SPIDER ($njobs parallel jobs)..."
olddir=$(pwd)
cd "$workpath"

make -j "$njobs"

# -----------------------------------------------------------------------------
# 7. Verify the build produced the SPIDER binary
# -----------------------------------------------------------------------------
current_step="Verifying SPIDER binary"

if [[ ! -x "spider" ]]; then
    echo "ERROR: SPIDER binary not found after build."
    echo "Check the build output above for compilation errors."
    cd "$olddir"
    exit 1
fi

# No pipe into `head`: on Linux SPIDER does not end, and fills the memory, when its output closes.
# Python sets the time limit, because macOS has no `timeout` command.
start_limit=60  # [s]
run_with_limit='import subprocess, sys
try:
    subprocess.run(sys.argv[2:], stdout=subprocess.PIPE, text=True, errors="replace",
                   timeout=float(sys.argv[1]), check=True)
except subprocess.CalledProcessError as end:
    sys.exit("\n".join([*end.stdout.splitlines()[-5:], str(end)]))
except subprocess.TimeoutExpired:
    sys.exit(f"SPIDER did not end within {sys.argv[1]} s")'
echo ""
if python -c "$run_with_limit" "$start_limit" ./spider -help intro; then
    echo "Build successful: SPIDER starts."
else
    echo "WARNING: SPIDER was built, but '$workpath/spider -help intro' failed; the lines above give the reason."
fi

# -----------------------------------------------------------------------------
# 8. Done
# -----------------------------------------------------------------------------
cd "$olddir"

echo ""
echo "========================================"
echo " SPIDER installation complete."
echo ""
echo " Binary: $(portable_realpath "$workpath/spider")"
echo " PETSC_DIR  = $PETSC_DIR"
echo " PETSC_ARCH = $PETSC_ARCH"
echo "========================================"
