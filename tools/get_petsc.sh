#!/usr/bin/env bash
# =============================================================================
# get_petsc.sh — Download, configure, and compile PETSc for PROTEUS/SPIDER
# =============================================================================
#
# Downloads the PETSc 3.19.0 source archive from Zenodo, or its DataverseNL
# mirror, checks its SHA-256, and builds it with sundials2 support.
# SPIDER is a pure C code, so C++ and Fortran compilers are disabled.
#
# Supported platforms:
#   - macOS 10.15 (Catalina) and later, Intel and Apple Silicon
#   - Linux (Ubuntu, Debian, Fedora/RHEL, HPC clusters)
#
# Prerequisites:
#   macOS:  brew install gcc open-mpi
#           xcode-select --install
#   Ubuntu: sudo apt install build-essential libopenmpi-dev
#   Fedora: sudo dnf install gcc openmpi openmpi-devel lapack lapack-devel \
#               lapack-static f2c f2c-libs
#
# Usage:
#   ./tools/get_petsc.sh           # install into ./petsc/
#   ./tools/get_petsc.sh /path     # install into /path/petsc/
#
# Environment after completion:
#   PETSC_DIR  = <install path>/petsc
#   PETSC_ARCH = arch-{linux,darwin}-c-opt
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
    echo " ERROR: PETSc installation failed"
    echo ""
    echo " Step that failed: $current_step"
    echo " Command:          $BASH_COMMAND"
    echo " Exit code:        $rc"
    echo ""
    echo " Troubleshooting:"
    case "$current_step" in
        *"Download"*)
            echo "   - Check your internet connection"
            echo "   - The sources and the SHA-256 are in pyproject.toml [tool.proteus.modules.petsc];"
            echo "     PETSC_URL and PETSC_MIRROR_URL override the sources"
            ;;
        *"Decompress"*)
            echo "   - The downloaded archive may be corrupted"
            echo "   - Delete petsc/ and re-run this script"
            ;;
        *"Configure"*)
            echo "   - Check petsc/configure.log for details"
            echo "   - On macOS: ensure Xcode CLI tools are installed (xcode-select --install)"
            echo "   - Verify MPI is installed (mpicc --version)"
            echo "   - See PROTEUS docs/How-to/troubleshooting.md for platform-specific fixes"
            ;;
        *"Build"*)
            echo "   - Check petsc/make.log for compiler errors"
            echo "   - Ensure your C compiler is working (mpicc --version)"
            echo "   - On macOS: verify SDKROOT is set (xcrun --show-sdk-path)"
            ;;
        *"Test"*)
            echo "   - PETSc built but tests failed"
            echo "   - Check petsc/make.log for details"
            echo "   - On macOS: check /etc/hosts for localhost entry"
            echo "     (see docs/How-to/troubleshooting.md: PETSc tests error)"
            ;;
        *)
            echo "   - See docs/How-to/troubleshooting.md for platform-specific advice"
            ;;
    esac
    echo "========================================"
}
trap on_error ERR

# -----------------------------------------------------------------------------
# 1. Detect platform and set PETSC_ARCH
# -----------------------------------------------------------------------------
current_step="Detecting platform"

if [[ "$OSTYPE" == "linux"* ]]; then
    export PETSC_ARCH=arch-linux-c-opt
elif [[ "$OSTYPE" == "darwin"* ]]; then
    export PETSC_ARCH=arch-darwin-c-opt
else
    echo "ERROR: Unsupported OS type '$OSTYPE'. Only Linux and macOS are supported."
    exit 1
fi

# -----------------------------------------------------------------------------
# 2. Set up working directory
# -----------------------------------------------------------------------------
current_step="Setting up working directory"

# Default: ./petsc/ relative to current directory; override via first argument.
# When called from data.py:get_petsc(), the full path is passed as $1.
# petsc_dest keeps the path as given, so that a symbolic link there is seen as one.
petsc_dest="${1:-petsc}"
if [[ -n "$1" ]]; then
    mkdir -p "$1"
    workpath=$(portable_realpath "$1")
else
    mkdir -p petsc
    workpath=$(portable_realpath petsc)
fi

export PETSC_DIR="$workpath"
echo "PETSC_DIR  = $PETSC_DIR"
echo "PETSC_ARCH = $PETSC_ARCH"

# Read the archive pins before the previous installation is removed
petsc_pin() { python "$proteus_tools_dir/_module_pins.py" petsc "$1"; }
petsc_sha256=$(petsc_pin sha256) || petsc_sha256=""
petsc_url=$(petsc_pin url) || petsc_url=""
petsc_mirror=$(petsc_pin mirror) || petsc_mirror=""
if [[ -z "$petsc_sha256" || -z "$petsc_url" || -z "$petsc_mirror" ]]; then
    echo "ERROR: cannot read the PETSc url, mirror and sha256 from [tool.proteus.modules.petsc]" \
        "in pyproject.toml; this needs python 3.11 or newer (tomllib) on PATH" >&2
    exit 1
fi

# Only an empty folder or a tree this script made goes
remove_own_install "${petsc_dest:-$workpath}" "get_petsc.sh${1:+ $(printf '%q' "$1")}" ""
mkdir "$workpath"
echo get_petsc.sh >"$workpath/.proteus-installed-by"

# -----------------------------------------------------------------------------
# 3. Download the PETSc 3.19.0 archive: Zenodo first, then the DataverseNL mirror
# -----------------------------------------------------------------------------
current_step="Downloading PETSc archive"

zipfile="$workpath/petsc.zip"
fetch_verified "$petsc_sha256" "$zipfile" \
    "${PETSC_URL:-$petsc_url}" "${PETSC_MIRROR_URL:-$petsc_mirror}"

current_step="Decompressing PETSc archive"
echo "Decompressing..."
unzip -qq "$zipfile" -d "$workpath"
rm "$zipfile"

# -----------------------------------------------------------------------------
# 4. Determine platform-specific configure flags
# -----------------------------------------------------------------------------
current_step="Determining platform-specific flags"

# These variables collect optional flags that vary by platform.
# Defaults assume a generic Linux system without system MPI or BLAS/LAPACK.
mpi_flag="--download-mpich"
blas_flag="--download-f2cblaslapack"
ldflags=""
cflags=""

# ---- Linux special cases ----------------------------------------------------
if [[ "$OSTYPE" == "linux"* ]]; then

    host=$(hostname -f 2>/dev/null)

    # Snellius HPC cluster: use the cluster's MPI (loaded via module)
    if [[ "$host" == *"snellius"* ]]; then
        echo "    Detected Snellius cluster — using system MPI"
        mpi_flag=""

    elif [[ "$host" == *"hpc.rug.nl" ]]; then
        echo "    Detected Habrok cluster - downloading BLAS and MPI"

    # Fedora / RHEL / Rocky: system packages may provide MPI and BLAS/LAPACK.
    # Only skip downloads if the tools are actually on PATH (some RHEL systems
    # install MPI via RPM but require "module load" to make mpicc visible).
    elif [[ -f "/etc/fedora-release" || -f "/etc/redhat-release" ]]; then
        echo "    Detected Fedora/RHEL"
        if command -v mpicc >/dev/null 2>&1; then
            echo "    Found system MPI ($(which mpicc)) — skipping mpich download"
            mpi_flag=""
        else
            echo "    mpicc not in PATH — will download MPICH"
        fi

        if [[ "$host" == *"ast.cam.ac.uk" ]]; then
            echo "    Detected IoA cluster "
        else
            blas_flag=""
        fi

        # RHEL 9+ / Rocky 9+ GCC enables -Werror=format-security by default,
        # which breaks sundials 2.5. LTO type-mismatch warnings also cause
        # PETSc's library probe to fail. Suppress both.
        cflags="-fPIC -Wno-error=format-security -Wno-lto-type-mismatch -Wno-stringop-overflow"


    # Generic Linux: if mpicc is available, prefer system MPI over download
    elif [[ -n "$mpi_flag" ]] && command -v mpicc >/dev/null 2>&1; then
        echo "    Found system MPI ($(which mpicc)) — skipping mpich download"
        mpi_flag=""
    fi
fi

# ---- macOS -------------------------------------------------------------------
if [[ "$OSTYPE" == "darwin"* ]]; then

    # Verify Xcode Command Line Tools are installed (provides system headers)
    if ! command -v xcrun >/dev/null 2>&1; then
        echo "ERROR: xcrun not found. Install Xcode Command Line Tools:"
        echo "    xcode-select --install"
        exit 1
    fi

    # Set SDKROOT so the compiler can find macOS system headers.
    # Required on Catalina+ where headers are no longer in /usr/include.
    export SDKROOT
    SDKROOT=$(xcrun --show-sdk-path)
    echo "    SDKROOT = $SDKROOT"

    # Use the MPI on PATH if there is one, for example Homebrew's Open MPI
    if command -v mpicc >/dev/null 2>&1; then
        echo "    Found system MPI ($(which mpicc)) — skipping mpich download"
        mpi_flag=""
    else
        echo "WARNING: mpicc not found. Install MPI via Homebrew:"
        echo "    brew install open-mpi"
        echo "Falling back to --download-mpich (may fail on Apple Silicon)"
    fi

    # macOS provides Accelerate framework with BLAS/LAPACK; no download needed
    blas_flag=""

    # -Wl,-w: macOS 26+ turns deprecated-flag warnings into configure errors. No Homebrew -L:
    # mpicc brings its own, and a Homebrew SUNDIALS there would hide PETSc's SUNDIALS 2.5.
    ldflags="-Wl,-w"
fi

# Final check: if we skipped mpich download, mpicc/mpirun must be available
if [[ -z "$mpi_flag" ]] && ! command -v mpirun >/dev/null 2>&1; then
    echo "ERROR: MPI not found and --download-mpich was disabled."
    echo "Install MPI first (e.g. 'brew install open-mpi' or 'apt install libopenmpi-dev')."
    exit 1
fi

# -----------------------------------------------------------------------------
# 5. Configure PETSc
# -----------------------------------------------------------------------------
# Key flags:
#   --with-fc=0   : disable Fortran (SPIDER does not use Fortran)
#   --with-cxx=0  : disable C++ (SPIDER is pure C; also avoids clang 17+
#                    errors in PETSc 3.19's CUDA/CUPM template headers)
#   --download-sundials2 : required by SPIDER for ODE integration
#   --COPTFLAGS   : optimization flags for the C compiler
current_step="Configuring PETSc (./configure)"

echo ""
echo "Configuring PETSc..."
echo "    MPI:    ${mpi_flag:-system}"
echo "    BLAS:   ${blas_flag:-system}"
echo "    CFLAGS: ${cflags:-<none>}"
echo "    LDFLAGS: ${ldflags:-<none>}"

olddir=$(pwd)
cd "$workpath"

./configure \
    --with-debugging=0 \
    --with-fc=0 \
    --with-cxx=0 \
    --download-sundials2 \
    --COPTFLAGS="-g -O3" \
    $mpi_flag \
    $blas_flag \
    ${cflags:+"CFLAGS=$cflags"} \
    ${ldflags:+"LDFLAGS=$ldflags"}

# -----------------------------------------------------------------------------
# 6. Build PETSc
# -----------------------------------------------------------------------------
current_step="Building PETSc (make all)"

# Number of processes to use for `make all`; fixed at a reasonable number.
ncpu=4

echo ""
echo "Building PETSc with $ncpu CPUs..."
make PETSC_DIR="$PETSC_DIR" PETSC_ARCH="$PETSC_ARCH" -j $ncpu all

# -----------------------------------------------------------------------------
# 7. Run PETSc self-tests
# -----------------------------------------------------------------------------
current_step="Testing PETSc (make check)"

echo ""
echo "Testing PETSc..."
make PETSC_DIR="$PETSC_DIR" PETSC_ARCH="$PETSC_ARCH" check

# -----------------------------------------------------------------------------
# 8. Done
# -----------------------------------------------------------------------------
cd "$olddir"

echo ""
echo "========================================"
echo " PETSc installation complete."
echo ""
echo " PETSC_DIR  = $PETSC_DIR"
echo " PETSC_ARCH = $PETSC_ARCH"
echo ""
echo " To rebuild SPIDER by hand, set these in"
echo " your conda environment:"
env_opt='-p "$CONDA_PREFIX"'; [ -n "${CONDA_PREFIX:-}" ] || env_opt='-n <your environment>'
echo "   conda env config vars set $env_opt PETSC_DIR=$PETSC_DIR PETSC_ARCH=$PETSC_ARCH"
echo " and then run: conda deactivate && conda activate <your environment>"
echo "========================================"
