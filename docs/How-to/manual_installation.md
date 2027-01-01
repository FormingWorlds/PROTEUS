# Manual installation

If the automated installer does not work on your system, or if you prefer to
control each step, follow the manual procedure below. These steps cover the
same ground as the installer script.

!!! info "Prerequisites"
    - Tested in CI: Linux x86_64 (Ubuntu) and macOS on Apple Silicon. Linux ARM64 is not
      tested; the Linux Miniconda commands below download the x86_64 installer. Intel
      macOS, and an x86_64 Python under Rosetta on Apple Silicon, are not supported:
      jaxlib, a required dependency, has no x86_64 macOS build of the 0.10 releases PROTEUS
      requires. Under Rosetta, `uname -m` prints `x86_64`, so install
      `Miniforge3-Darwin-arm64.sh`.
    - ~20 GB disk space (conda, Julia, reference data, submodules)
    - Standard command-line tools: `curl`, `wget`, `make`
    - Git
    - With the build tools from conda-forge (step 2), conda-forge supplies `make`, `wget`
      and Git for the steps after it. From the system you need `curl` (Linux) or the Xcode
      command line tools (macOS). CI tests this route only through the quick installation,
      on Linux
    - Internet connection for initial setup and data downloads
    - Allow ~60 minutes for a full installation including all submodules

On Windows, install PROTEUS under
[WSL2](local_machine_guide.md#microsoft-windows). Depending on your system
configuration, some steps may differ. If you run into problems, check the
[Troubleshooting](troubleshooting.md) page or
[contact the developers](../Community/contact.md).

!!! tip "Environment variables"
    The steps below set each PROTEUS environment variable in the conda environment
    `proteus` with `conda env config vars set -n proteus`, as `install.sh` does,
    not in a shell start file. Conda sets the variables when it activates the
    environment, so each step ends with `conda deactivate && conda activate proteus`.

---

## 1. System pre-configuration

Install the required system packages for your platform before proceeding. Without
root rights, or without a compiler on the system, skip them and use the conda-forge tip
of [step 2](#2-set-up-a-python-environment), which supplies the build tools; on macOS,
that route still needs the Xcode command line tools.

**Local machine** (laptop/desktop): follow the
[Local machine guide](local_machine_guide.md).

**Compute cluster**: use the dedicated guides:

* [Kapteyn cluster](kapteyn_cluster_guide.md)
* [Habrok cluster](habrok_cluster_guide.md)
* [Snellius cluster](snellius_cluster_guide.md)
* [Cambridge IoA cluster](ioa_cluster_guide.md)

## 2. Set up a Python environment

!!! tip "Using pixi instead of conda"
    PROTEUS can also be installed into a [pixi](https://pixi.sh) environment,
    which replaces the conda steps below. See [Install with pixi](pixi.md)
    (experimental). With pixi, skip the conda lines in the steps below
    (`conda activate`, `conda deactivate` and `conda env config vars set`); write
    each variable instead as an `export NAME='value'` line to `.proteus-env.sh`
    in the PROTEUS folder, and run `source .proteus-env.sh` in each new shell,
    as [Install with pixi](pixi.md) describes.

Python **3.12** is required, and is installed via
[miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install)
or [miniforge](https://github.com/conda-forge/miniforge). If you do not have [miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install)
or [miniforge](https://github.com/conda-forge/miniforge) installed yet:

=== "macOS (Homebrew)"

    ```console
    curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Darwin-arm64.sh"
    bash Miniforge3-Darwin-arm64.sh
    ```

=== "Debian / Ubuntu"

    ```console
    mkdir -p ~/miniconda3
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
    bash ~/miniconda3/miniconda.sh
    rm ~/miniconda3/miniconda.sh
    ```

=== "Fedora / RHEL"

    ```console
    mkdir -p ~/miniconda3
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
    bash ~/miniconda3/miniconda.sh
    rm ~/miniconda3/miniconda.sh
    ```

!!! note "Linux without `wget`"
    Install miniforge instead:

    ```console
    curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
    bash Miniforge3-$(uname)-$(uname -m).sh
    ```

!!! note "Install miniconda/miniforge in your personal directory"
    Installing miniconda/miniforge in your personal directory gives you full control over your environment and is recommended even on clusters (see the cluster guides: [Kapteyn](kapteyn_cluster_guide.md), [Habrok](habrok_cluster_guide.md), [Snellius](snellius_cluster_guide.md), [Cambridge IoA](ioa_cluster_guide.md)). 

Then create a conda environment with Python 3.12:

```console 
conda create -n proteus python=3.12
conda activate proteus
```

!!! tip "Build tools from conda-forge"
    With no root rights, or no compiler on the system, make the environment with the
    build tools of conda-forge: run the 2 lines below instead of the 2 lines above, not
    both. The builds of steps 5 and 6
    then find the compilers, NetCDF, `make` and `cmake` in the active environment. This
    is the [conda-forge route](installation.md#1-system-packages) of the quick
    installation.

    ```console
    conda create -n proteus --override-channels -c conda-forge python=3.12 binutils make gfortran netcdf-fortran cmake gxx git unzip wget
    conda activate proteus
    ```

    On macOS, 2 more things apply:

    - The Xcode command line tools (`xcode-select --install`) must be there, since the
      build of SOCRATES expects their SDK (software development kit).
    - In each terminal where you build, from step 6 on, run `export CC=gcc CXX=g++`.
      Then CMake builds FastChem with the compilers of the environment, not with the
      clang of the system.

## 3. Install Julia

Some PROTEUS modules (AGNI, LovePy, Obliqua) are written in Julia. Install via
the official installer:

```console
curl -fsSL https://install.julialang.org | sh
```
After installing, add Julia 1.13, which is the version exercised by CI. Your
default Julia stays as it is; PROTEUS finds 1.13 through `PYTHON_JULIAPKG_EXE`
below:

```console
juliaup add 1.13
```

!!! warning "Do **not** use your package manager"
    Package managers often install the wrong Julia version. Use only the
    official installer. If you previously installed Julia another way,
    uninstall the old version first and remove old Julia entries from your
    `PATH`.

Set the Julia environment variable to the binary of Julia 1.13, not to the
juliaup launcher:

```console
conda env config vars set -n proteus PYTHON_JULIAPKG_EXE="$(julia +1.13 --startup-file=no -e 'print(joinpath(Sys.BINDIR, "julia"))')"
conda deactivate && conda activate proteus
```

Give this install its own Julia packages and compile files, so that it shares them with no other install and leaves `~/.julia` as it is. Keep the colon at the end: it keeps the compile files that come with Julia and does not add `~/.julia`. If you skip this step, the packages go to `~/.julia`, shared, and `proteus doctor` warns:

```console
conda env config vars set -n proteus JULIA_DEPOT_PATH="$CONDA_PREFIX/julia_depot:"
conda deactivate && conda activate proteus
```

## 4. Create environment variables and clone PROTEUS

The `FWL_DATA` environment variable points to the folder where PROTEUS stores
reference data. This variable must always be set.

```console
mkdir -p /your/local/path/FWL_DATA
conda env config vars set -n proteus FWL_DATA=/your/local/path/FWL_DATA/
conda deactivate && conda activate proteus
```

Clone the repository:

```console
git clone https://github.com/FormingWorlds/PROTEUS.git
cd PROTEUS
```

!!! tip "Cloning over SSH"
    To push changes back to GitHub, clone over SSH instead. This needs an
    [SSH key registered with GitHub](https://docs.github.com/en/authentication/connecting-to-github-with-ssh):

    ```console
    git clone git@github.com:FormingWorlds/PROTEUS.git
    ```

## 5. Install SOCRATES (radiative transfer)

[SOCRATES](https://github.com/FormingWorlds/SOCRATES) is a Fortran spectral radiative transfer code used by [AGNI](https://www.h-nicholls.space/AGNI/) and [JANUS](https://proteus-framework.org/JANUS/).

!!! note "Fortran compiler, NetCDF, and make"
    SOCRATES requires `gfortran` (version 9+), the NetCDF Fortran
    development libraries, and `make`. Verify they are available:

    ```console
    which make
    which gfortran
    which nc-config
    which nf-config
    nf-config --version
    ```

```console
bash tools/get_socrates.sh
```

Set `RAD_DIR` to point to the SOCRATES installation:

```console
conda env config vars set -n proteus RAD_DIR="$PWD/socrates/"
conda deactivate && conda activate proteus
```

## 6. Install AGNI and FastChem

[AGNI](https://www.h-nicholls.space/AGNI/) solves the atmospheric energy balance using Julia and the [SOCRATES](https://github.com/FormingWorlds/SOCRATES) spectral library. [FastChem](https://github.com/exoclime/FastChem) provides equilibrium chemistry for AGNI. Installation steps are also documented at the [AGNI wiki](https://www.h-nicholls.space/AGNI/dev/howto/getting_started/).

!!! note
    This step requires `make`, `unzip`, and `cmake`. Check with:

    ```console
    which make && which unzip && which cmake
    ```

From the PROTEUS folder:

```console
bash tools/get_agni.sh 0
(cd AGNI && bash src/get_fastchem.sh)
```

`tools/get_agni.sh` clones AGNI into `./AGNI/` at the version that `pyproject.toml`
pins and sets it up with the Julia that `PYTHON_JULIAPKG_EXE` names (else the one
on `PATH`); the argument `0` skips the AGNI tests. It runs the AGNI setup with
`LD_LIBRARY_PATH` empty, because a conda `lib/` folder on that path makes Julia
load the conda zstd in place of its own, and the Julia registry download then fails.
Run it again to update AGNI
and its data files; it stops at a clone with
[work of your own](doctor.md#agni-with-work-of-your-own). AGNI must be available at `./AGNI/` inside your PROTEUS
folder (either a symbolic link or the true location).

Set the FastChem environment variable:

```console
conda env config vars set -n proteus FC_DIR="$PWD/AGNI/fastchem/"
conda deactivate && conda activate proteus
```

## 7. Install Python submodules

Run the module setup scripts from the PROTEUS root.
They make editable installations from local clones.

```console
# MORS - stellar evolution (https://proteus-framework.org/MORS/)
bash tools/get_python_module.sh MORS

# JANUS - 1D convective atmosphere (https://proteus-framework.org/JANUS/)
bash tools/get_python_module.sh JANUS

# CALLIOPE - volatile outgassing (https://proteus-framework.org/CALLIOPE/)
bash tools/get_python_module.sh CALLIOPE

# ZEPHYRUS - atmospheric escape (https://github.com/FormingWorlds/ZEPHYRUS)
bash tools/get_python_module.sh ZEPHYRUS

# Aragog - interior thermal evolution (https://proteus-framework.org/aragog/)
bash tools/get_aragog.sh

# Zalmoxis - planetary interior structure (https://proteus-framework.org/Zalmoxis/)
bash tools/get_zalmoxis.sh
```

Aragog uses SUNDIALS CVODE by default. From the PROTEUS root, check the
`sundials4py==7.9.0` binding and install it if necessary.

```console
bash tools/get_cvode.sh
```

The command keeps an editable Aragog installation that can load CVODE.
If the installed `sundials4py` fails to import, the command reinstalls it and checks again.
If Aragog still cannot load CVODE, the command installs Aragog at or above the minimum version in `pyproject.toml`. Aragog requires `sundials4py==7.9.0`. This replaces the editable
installation and leaves the source folder intact.
Run `proteus doctor` to check which packages Python imports.

!!! warning "A module folder that is already there is kept"
    The editable module installers keep a module folder that is already there,
    whatever it holds: they run no git command that changes it, delete or
    replace nothing in it, install it as it is and print the commands that
    move it to its release tag by hand. The editable install can still
    write files of its own into the folder (for example a version file or
    an `.egg-info` folder), and `get_vulcan.sh` builds fastchem in it. An
    empty folder gets a new clone. Pass `--force` (e.g.
    `bash tools/get_aragog.sh --force`) to delete the folder and clone the
    module again.

## 8. Install PROTEUS

```console
python -m pip install -e ".[develop]"
```

If the Aragog clone is below the minimum version in `pyproject.toml`, pip replaces its editable installation with a release from PyPI.
This applies even if Aragog can load CVODE.

VULCAN, atmodeller, Morrigan, Obliqua and the parameter-inference stack are not part of this
install, and the tests of VULCAN, atmodeller and the inference stack skip without them. To
set up the four modules as `bash install.sh` does:

```console
bash tools/get_morrigan.sh
bash tools/get_vulcan.sh
bash tools/get_atmodeller.sh
bash tools/get_obliqua.sh
```

To match what CI runs, which takes fwl-atmodeller from PyPI and VULCAN from a fresh clone at its release tag (the fwl-vulcan wheel has no network files; `--force` replaces an existing `VULCAN/` folder):

```console
python -m pip install -e ".[develop,vulcan,atmodeller,inference]"
bash tools/get_vulcan.sh --force
```

## 9. Enable pre-commit hooks

```console
pre-commit install -f
```

## 10. Download reference data

Download the essential reference data files (the default-config and
tutorial k-tables, stellar spectra, the PHOENIX grid of the default star,
and the interior tables, including the structure-solver EOS):

```console
proteus get spectral -n Proudspire -b 64
proteus get spectral -n Dayspring -b 48
proteus get stellar
proteus get phoenix --feh 0.0 --alpha 0.0
proteus get interiordata
```

The PHOENIX grid is in the essential set because the default star, which a
config without a `[star]` section uses, takes its spectrum from it.

The post-processing of a run computes its emission spectra with Proudspire 2048. A run with AGNI or JANUS and with network downloads this file when it starts; on a machine without network, download it now:

```console
proteus get spectral -n Proudspire -b 2048
```

Running `proteus get spectral` without arguments downloads every
spectral file group (~7.5 GB).

`proteus get stellar` already requests the MUSCLES spectra.
Use the first command below for MUSCLES alone and the second for the reference data.

```console
proteus get muscles --all
proteus get reference
```

## 11. Done!

Verify the installation:

```console
proteus doctor
proteus start --offline -c input/dummy.toml
```
