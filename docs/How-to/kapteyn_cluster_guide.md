# Kapteyn Cluster Guide


## Access the Kapteyn cluster via VS Code

Follow the instructions at [VS Code Instructions Kapteyn Cluster](https://docs.google.com/document/d/1Hm1J8x9CQ10dnyDJo1iohZHU6go_hxiUR7gTD2csv-M/edit?usp=sharing) to set up your VS Code environment for the Kapteyn cluster. This allows you to use the Kapteyn cluster as a remote server, enabling you to edit PROTEUS files and run simulations directly from your local machine.

## Installation

1. If you have not followed the VS Code Instructions above, then now manage your authentication keys to avoid entering your password every time you connect (optional). You can find the instructions on the Kapteyn intranet: [How to generate authentication keys for SSH, SFTP, and SCP](https://www.astro.rug.nl/intranet/computing/index.php) (Go to Computing > Howto's > How to generate authentication keys for ssh, sftp and scp):

    ```console
    ssh-keygen -t rsa
    ```
    Press Enter to accept the default file location and enter a passphrase if desired. This will create a public/private key pair in `~/.ssh/`.

    Then, copy the public key to the Kapteyn cluster:
    ```console
    ssh-copy-id -i ~/.ssh/id_rsa.pub <username>@kapteyn.astro.rug.nl
    ```

    Finally, add the following entry in your `~/.ssh/config` file, making sure to add your username where appropriate.
    ```
    Host kapteyngateway
        HostName kapteyn.astro.rug.nl
        User YOUR_USERNAME_HERE
        IdentityFile ~/.ssh/id_rsa
        ForwardAgent yes

    Host norma2
        HostName norma2
        User YOUR_USERNAME_HERE
        IdentityFile ~/.ssh/id_rsa
        ProxyJump kapteyngateway
        ServerAliveInterval 120
        ServerAliveCountMax 60
    ```

    You can now log in without entering your password.

2. Connect to the cluster via SSH. Use `norma2` whenever possible.

    ```console
    ssh norma2
    ```

3. Create a folder with your username in `/dataserver/users/formingworlds/`. If you cannot create a folder in there, please contact Tim Lichtenberg to get access rights.

    ```console
    mkdir -p /dataserver/users/formingworlds/<username>
    cd /dataserver/users/formingworlds/<username>
    ```

4. Check the soft and hard limits on open file descriptors.

    ```console
    ulimit -Sn
    ulimit -Hn
    ```

    If a job runs out of file descriptors, raise the soft limit in the job shell with `ulimit -Sn` followed by the required number. The soft limit cannot exceed the hard limit. Ask the cluster administrators if you need a higher hard limit.

5. Install conda, by following step 3 of the [installation steps](installation.md),
   and stop before you clone PROTEUS. Since your home folder is capped at 9GB, install
   miniconda or conda-forge in "/dataserver/users/formingworlds/<username>"
   rather than in the default location. See
   [Miniconda and conda-forge considerations](#miniconda-and-conda-forge-considerations)
   below. Then make the PROTEUS environment:
    ```console
    conda create -n proteus python=3.12
    conda activate proteus
    ```

6. Install NetCDF-Fortran into that environment. The Kapteyn module system
   does not provide it, and SOCRATES needs it both to build and to run:
    ```console
    conda install -c conda-forge netcdf-fortran gfortran
    conda env config vars set LD_LIBRARY_PATH="$CONDA_PREFIX/lib"
    conda activate proteus
    ```
    The last command reactivates the environment so that the variable takes
    effect. Setting `LD_LIBRARY_PATH` is necessary because SOCRATES links
    against the absolute path that `nf-config` reports but records no run path
    of its own. Without the variable SOCRATES still compiles, and the binaries
    it produces then fail with `libnetcdff.so.7: cannot open shared object
    file`. Installing `gfortran` alongside NetCDF-Fortran makes SOCRATES build
    with a compiler that can read its module files, which the system compiler
    cannot always do.

7. Set up Julia as in [Julia considerations](#julia-considerations) below. Then clone PROTEUS, run the installer and complete the remaining
   [installation steps](installation.md).

### Julia considerations
If you have already installed Julia in your home folder, you could remove that through `rm -rf ~/.julia`.

If you install Julia through Juliaup, first add this variable to your `~/.shellrc`, e.g. `~/.bashrc`, so that it is set at each login. `JULIAUP_DEPOT_PATH` places the Julia versions of Juliaup outside `$HOME`:
```console
export JULIAUP_DEPOT_PATH=/dataserver/users/formingworlds/<username>/.juliaup
```

Load it in this terminal and run the official installer. It places the juliaup program in `~/.juliaup` and downloads a first Julia into the folder of `JULIAUP_DEPOT_PATH`:
```console
source ~/.bashrc
curl -fsSL https://install.julialang.org | sh
```

Then open a new terminal and add Julia 1.13, which the PROTEUS installer checks for and does not install:
```console
juliaup add 1.13
```

Do not set `JULIA_DEPOT_PATH` in `~/.bashrc` for PROTEUS: `bash install.sh` keeps the Julia packages of each install in its conda environment, which step 5 places outside `$HOME`. With a value in `~/.bashrc`, the installer keeps it for each environment with no value of its own, and these installs share that one folder. A Julia that you use outside PROTEUS then keeps its packages in `~/.julia`, in your capped home folder. A job must run through an activated environment or `conda run`, or it does not get the depot, as for `FWL_DATA`.

If you install Julia using `tar`, use the following steps:

```
export JULIA_DIR=/dataserver/users/formingworlds/<username>/julia-1.13.0

mkdir -p $JULIA_DIR

cd /dataserver/users/formingworlds/<username>

wget https://julialang-s3.julialang.org/bin/linux/x64/1.13/julia-1.13.0-linux-x86_64.tar.gz

tar -xvzf julia-1.13.0-linux-x86_64.tar.gz

echo 'export PATH=/dataserver/users/formingworlds/<username>/julia-1.13.0/bin:$PATH' >> ~/.bashrc

source ~/.bashrc
```

### Miniconda and conda-forge considerations
When installing miniconda or conda-forge, make sure you do not choose the default path, which is always your home folder. Adjust it to `/dataserver/users/formingworlds/<username>`.
Alternatively, you can set default paths upfront for miniconda:
```console
mkdir -p /dataserver/users/formingworlds/<username>/miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /dataserver/users/formingworlds/<username>/miniconda3/miniconda.sh
bash /dataserver/users/formingworlds/<username>/miniconda3/miniconda.sh -b -u -p /dataserver/users/formingworlds/<username>/miniconda3
rm /dataserver/users/formingworlds/<username>/miniconda3/miniconda.sh
```
and similarly for conda-forge:
```console
mkdir -p /dataserver/users/formingworlds/${USER}/miniforge3
wget "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh" -O /dataserver/users/formingworlds/${USER}/miniforge3/miniforge.sh
bash /dataserver/users/formingworlds/${USER}/miniforge3/miniforge.sh -b -p /dataserver/users/formingworlds/${USER}/miniforge3
rm /dataserver/users/formingworlds/${USER}/miniforge3/miniforge.sh
```
For both Miniconda and conda-forge follow the instructions wrt updating your `~/.shellrc` file.

### Pip cache consideration
The pip cache can easily take more than 3 GB when installing PROTEUS and this may exceed your
disk quota on your home directory. Therefore, you need to setup your pip cache folder in a different
place:
```console
mkdir /dataserver/users/formingworlds/${USER}/.pip-cache
export PIP_CACHE_DIR=/dataserver/users/formingworlds/${USER}/.pip-cache
```

## Queuing Manager: Condormaster

- To use the queuing manager on the Kapteyn cluster, you first need to SSH into Norma1 or Norma2.
    ```console
    ssh norma1
    ```

- To access Condormaster, run the following command :
    ```console
    ssh condormaster
    ```

### Submitting a Job on Condormaster
- To run a job using Condormaster, you first need to write a submit script. Begin by navigating to your home directory and creating a new submit script using :
    ```console
    nano name_of_your_script.submit
    ```

- You can copy and paste the example submit script below (to start a single PROTEUS simulation) and modify it according to your needs.

```text
getenv = True
universe = vanilla
executable = /dataserver/users/formingworlds/${USER}/miniconda3/bin/conda
arguments = run --name proteus --no-capture-output proteus start --config /dataserver/users/formingworlds/${USER}/PROTEUS/input/dummy.toml
log = condor_outputs/log/logfile.$(PROCESS)
output = condor_outputs/output/outfile.$(PROCESS)
error = condor_outputs/output/errfile.$(PROCESS)
notify_user = <your-email>@astro.rug.nl
Requirements = (Cluster == "normas")
queue 1
```

To exit nano, press `Ctrl+X`, then press `Enter` when prompted to save the file.

### Updating the Submit Script
Modify the following variables according to your needs :

- **`executable`**: Specify the absolute path to the Python environment (pyenv or  conda) you use to run PROTEUS. If you want to run another (python) script, you can modify the ```executable``` line with the absolute path to your script :

``` executable = /dataserver/users/formingworlds/lania/mscthesis/results/testscript.py```

- **`arguments`**. Set the absolute path to the configuration file.
  For a grid, replace `proteus start --config` and its file path with `proteus grid -c input/example.grid.toml`.
  Replace the example path with the absolute path to your grid file.
  For a separate Python script, use the arguments that the script expects.

``` arguments = -input [absolute path to input file] -outputdirectory [absolute path to output directory]```

- **`notify_user`**: Enter your email address to receive job completion notifications.

- **`output`** : The outfile will contain the outputs/print statements of your job.

- **`error`** : The errfile file will contain the handled exceptions or runtime errors occuring while your job was running.

For further details, refer to the documentation on the Kapteyn intranet: [How to use Condor?](https://www.astro.rug.nl/intranet/computing/index.php) (Go to Computing > Howto's > linux > How to use Condor?)
This documentation is updated regularly, so be sure to check for the latest information. Also for more details about condor, the HTCondor documentation can be found here [HT Condor manual](https://htcondor.readthedocs.io/en/latest/users-manual/submitting-a-job.html).

### Submitting and Monitoring Jobs
- To submit your script, run: ```condor_submit name_of_your_script.submit```
    ```console
    condor_submit name_of_your_script.submit
    ```

- To check the status of your job, use:
    ```console
    condor_q
    ```
or
    ```console
    condor_q -better-analyze
    ```
The second command provides a more detailed job status analysis.

- Another useful command is
    ```console
    condor_status
    ```
This displays the jobs currently running on Condormaster, including both your jobs and those of other users.

### Exiting Condormaster
- To exit Condormaster and return to Norma1/Norma2, run:
    ```console
    exit
    ```

## Troubleshooting

### NetCDF Error

Either the SOCRATES build stops with `ERROR: NetCDF-Fortran library is not
installed`, or a run fails with `libnetcdff.so.7: cannot open shared object
file`.

The cluster provides no NetCDF-Fortran of its own, so both the library and the
path to it come from your conda environment. Check that the environment is
active and that it supplies them:

```console
conda activate proteus
nf-config --flibs
echo $LD_LIBRARY_PATH
```

`nf-config` should report a `-L` path inside your conda environment, and
`LD_LIBRARY_PATH` should contain that same environment's `lib` directory. If
either is missing, apply the NetCDF-Fortran installation step from the
[installation section](#installation) above and reactivate the environment.

To check that an existing SOCRATES build can find the library at run time:

```console
ldd $RAD_DIR/bin/l_run_cdf | grep netcdff
```

A working installation prints a path to `libnetcdff.so`; a broken one prints
`not found`.

### Error reporting

- If you encounter an error that is not listed here, please create a new issue on the [PROTEUS GitHub webpage](https://github.com/FormingWorlds/PROTEUS/issues) (green button 'New issue' on the top right, choose 'Bug').
- Include details about what you were trying to do and how the error occurred. Providing a screenshot or copying/pasting the error message and log file can help others understand the issue better.
- Once the issue has been resolved, ensure that this troubleshooting section is updated to include the solution for future reference. You can check the [documentation guide](documentation.md) for how to edit the docs.
