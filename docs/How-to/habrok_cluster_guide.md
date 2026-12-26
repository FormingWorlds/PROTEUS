# Habrok Cluster Guide

This guide covers access to Habrok at the University of Groningen (RUG), installation and job submission. It also shows how to transfer results to Kapteyn.

## Access the Habrok Cluster

You will need a RUG account, with an account name (e.g. `p321401`) and two-factor authentication set up.
To do this, first follow [the instructions](https://wiki.hpc.rug.nl/habrok/connecting_to_the_system/connecting) on the online documentation.

We recommend that you also add your public SSH key to Habrok, so each connection only asks for your two-factor code rather than your password.
Your SSH key pair is shared across all clusters, so if you already generated one while setting up the [Kapteyn cluster](kapteyn_cluster_guide.md), do **not** run `ssh-keygen` again: regenerating overwrites the existing key and locks you out of the other cluster.
If you do not have a key yet, create one (Ed25519 is the current default; RSA also works):
```console
ssh-keygen -t ed25519
```
Then copy your public key to Habrok (`ssh-copy-id` selects your default key automatically):
```console
ssh-copy-id YOUR_USERNAME@interactive1.hb.hpc.rug.nl
```

Once you have added your SSH key to Habrok, modify the entry below and insert it into your `~/.ssh/config` file:
```
Host habrok
    HostName interactive1.hb.hpc.rug.nl
    User YOUR_USERNAME
    IdentityFile ~/.ssh/id_ed25519   # match the key you generated (e.g. ~/.ssh/id_rsa)
    ServerAliveInterval 120
    ServerAliveCountMax 60
    ControlMaster auto
    ControlPath ~/.ssh/controlmasters/%r@%h:%p
    ControlPersist 24h
```
Create the socket directory once with `mkdir -p ~/.ssh/controlmasters`.
The `ControlMaster` settings reuse a single authenticated connection: after you log in once with `ssh habrok` and enter your two-factor code, every later `ssh habrok` and `rsync` command (including the transfer workflow below) runs without prompting again, for up to 24 hours.

## Configure environment

Once you are connected to one of the interactive servers, use these steps to configure your environment **before running PROTEUS**.

1. We need to configure the correct modules. Run the following commands to set your bashrc file:
    ```console
    echo "module purge" >>  "$HOME/.bashrc"
    ```
    ```console
    echo "module load netCDF-Fortran libarchive"  >>  "$HOME/.bashrc"
    ```

2. Log out of Habrok, and then login again

3. You can now follow the usual installation steps [here](installation.md).

## File system partitioning

The standard size of your home folder is 50 GB. This is sufficient for installing PROTEUS and its submodules, but not for storing output data.
You should store output data in your personal folder within `/scratch/`, which is accessible to the compute nodes.
Since `/scratch/` is frequently emptied, you should then copy important data to `/projects/` for long term storage.

See the [information on the HPC wiki](https://wiki.hpc.rug.nl/habrok/job_management/partitions) for details.

The best way to organise this is to create a symbolic link from the PROTEUS output folder to `/scratch`.
Once you have installed PROTEUS, this can be done by running the following commands inside your PROTEUS folder:
```console
rm -rf output
mkdir /scratch/$USER/proteus_output
ln -sf /scratch/$USER/proteus_output output
```
Anything written to `output/` will then be stored inside the `/scratch` partition.

## Resource limits

For a first run with AGNI, Aragog and Zalmoxis, try 6 GB per case. If you use the [3 Linux memory settings](usage_memory.md#lower-the-memory-with-3-variables), include them in the job script before `proteus start`. [Measure the peak](usage_memory.md#measure-your-own-run) before you choose a limit for a parameter grid.

Use the `regular` partition for PROTEUS. Habrok [limits job runtime](https://wiki.hpc.rug.nl/habrok/job_management/partitions) to 10 days on `regular`, 5 days on `parallel` and 3 days on `gpu`.

## Submitting jobs, and running grids of simulations

There is information on the HPC wiki on [how to submit jobs](https://wiki.hpc.rug.nl/habrok/job_management/scheduling_system) with SLURM.

- To submit a generic script, run:
    ```console
    sbatch name_of_your_script.sh
    ```

- To check the status of your jobs, use:
    ```console
    squeue -u $USER
    ```

See the [parameter grids guide](usage_grids.md) for how to submit grids to the nodes via Slurm.

You can also submit a single PROTEUS run to the nodes. Write it as a script file rather than using `sbatch --wrap`: a batch shell does not source `~/.bashrc`, so the modules and the conda environment have to be set up inside the script itself. A `--wrap` one-liner skips that setup, and the job then fails with errors like `proteus: command not found` or `libnetcdff.so: cannot open shared object file`.

Create `run_proteus.sh`:
```bash
#!/bin/bash
#SBATCH --job-name=proteus
#SBATCH --mem-per-cpu=6G
#SBATCH --time=1-00:00:00          # up to 10 days on the regular partition

# A batch shell does not source ~/.bashrc, so set up the environment explicitly.
module purge
module load netCDF-Fortran libarchive

# Initialise conda (use the full path, e.g. ~/miniforge3/bin/conda, if not on PATH).
eval "$(conda shell.bash hook)"
conda activate proteus

srun proteus start --offline -c input/all_options.toml
```

Submit it with:
```console
sbatch run_proteus.sh
```

### Stop a run with scancel or the time limit {#stop-signals}

When SLURM stops a job, the run must write status 25 (died, or exit requested by user). The status is the number on the first line of the file `status` in the output folder of the run. A run that SLURM stops without this keeps status 1 (running). How you start `proteus` in the batch script decides which one you get:

- **Python handles the signals (the default, 1 Julia thread).** Start `proteus` with `srun`, as in the script above. The run records status 25 at `scancel` and at the time limit, when the current call into Julia returns less than 30 s after the SIGTERM (see below).
- **Julia handles the signals** (`PYTHON_JULIACALL_THREADS` above 1, or `PYTHON_JULIACALL_HANDLE_SIGNALS=yes`). Do not use `srun` for a single run. Change the last line of the script to:

    ```bash
    exec proteus start --offline -c input/all_options.toml
    ```

    The run then gets 1 SIGTERM and records status 25 at `scancel` and at the time limit.

- **A Slurm grid (`proteus grid` with `use_slurm = true`).** No change. Its batch script writes status 25 for each case that ends with status 0 (started), 1 (running) or no status, or status 30 when srun reports in the case log that the kernel killed the case for memory.

**Why `srun`.** At `scancel` and at the time limit, SLURM sends SIGTERM (the request to stop) to each job step and to the batch shell (the shell that runs your script). It does not send it to a program that the batch shell started on its own. Such a program gets SIGKILL (the forced stop) 30 s later (`KillWait` on Habrok), and its run keeps status 1.

**Why a long Julia call matters.** When Python handles the signals, PROTEUS handles SIGTERM when the current call into Julia (for example an AGNI solve) returns: it writes status 25 at once and ends the run. A status that the run writes after this, for example at its end condition, is also 25. When that call goes on for more than 30 s after the SIGTERM, SIGKILL ends the run first, and the run keeps status 1.

**Why Julia needs `exec`.** When Julia handles the signals, it handles them at once (see [Julia threads and signals](troubleshooting.md#julia-threads-and-signals)). At the time limit, a run under `srun` can then get 2 SIGTERMs within a few milliseconds, and the second one can end it before it records status 25.

## Transferring data from Habrok to Kapteyn

Habrok and Kapteyn are on different networks. Habrok cannot reach Kapteyn (the firewall blocks outgoing SSH), and although Kapteyn can reach Habrok, Habrok requires two-factor authentication (2FA) for every connection, which makes automated transfers from Kapteyn difficult.

So you cannot simply run `rsync` or `scp` in either direction between the two clusters. The workaround is to relay data through a machine that can reach both, like your laptop:

```
Habrok  -->  your laptop  -->  Kapteyn (norma2)
         pull                push
```

### Prerequisites

You need SSH access to both clusters configured on your laptop. See the [Habrok SSH setup](#access-the-habrok-cluster) above and the [Kapteyn cluster guide](kapteyn_cluster_guide.md) for SSH config instructions, including the ProxyJump setup needed to reach `norma2`.

Test that both connections work before proceeding.
Run each command on its own and type `exit` to leave the first cluster before testing the second.
Do not paste both lines together: the second `ssh` would then run from *inside* the first session, and Habrok cannot reach `norma2`.

```console
ssh habrok    # asks for your two-factor code, then logs you in; type `exit` to return
```

```console
ssh norma2    # key-based via ProxyJump, no two-factor; type `exit` to return
```

### Step 1: Pull data from Habrok to your laptop

On Habrok, PROTEUS output typically lives in `/scratch/<habrok_user>/proteus_output/`. Check what is there:

```console
ssh habrok 'ls -lh /scratch/<habrok_user>/proteus_output/'
```

Pull it to a temporary folder on your laptop:

```console
mkdir -p /tmp/habrok_transfer
rsync -avz habrok:/scratch/<habrok_user>/proteus_output/my_run/ /tmp/habrok_transfer/my_run/
```

Replace `<habrok_user>` with your Habrok username (e.g., `p000000`) and `my_run` with your simulation directory name.

If you only need the CSV and plots (not the raw per-timestep data), add `--exclude=data/` to save time and disk space:

```console
rsync -avz --exclude=data/ habrok:/scratch/<habrok_user>/proteus_output/my_run/ /tmp/habrok_transfer/my_run/
```

### Step 2: Push data from your laptop to Kapteyn

Push the staged data to the Kapteyn dataserver:

```console
ssh norma2 'mkdir -p /dataserver/users/formingworlds/<kapteyn_user>/proteus_output/my_run'
rsync -avz /tmp/habrok_transfer/my_run/ norma2:/dataserver/users/formingworlds/<kapteyn_user>/proteus_output/my_run/
```

Replace `<kapteyn_user>` with your Kapteyn username.

### Step 3: Clean up

Remove the temporary staging data from your laptop:

```console
rm -rf /tmp/habrok_transfer/my_run
```

### Alternative: direct pipe (no staging on your laptop)

Instead of storing data on your laptop in between, you can pipe the data straight through in a single command using SSH and `tar`:

First, make sure the target directory exists on Kapteyn:

```console
ssh norma2 'mkdir -p /dataserver/users/formingworlds/<kapteyn_user>/proteus_output'
```

Then pipe the data through:

```console
ssh habrok 'tar -cf - -C /scratch/<habrok_user>/proteus_output my_run' \
  | ssh norma2 'tar -xf - -C /dataserver/users/formingworlds/<kapteyn_user>/proteus_output'
```

This streams data from Habrok through your laptop to Kapteyn without writing anything to disk locally. The downside is that if the connection drops, you have to start over from scratch (unlike `rsync`, which can resume). This approach is best for smaller transfers.

To exclude the `data/` directory (slim transfer):

```console
ssh habrok 'tar -cf - --exclude=data -C /scratch/<habrok_user>/proteus_output my_run' \
  | ssh norma2 'tar -xf - -C /dataserver/users/formingworlds/<kapteyn_user>/proteus_output'
```

### Tips

- **rsync is incremental.** If the transfer gets interrupted (laptop goes to sleep, WiFi drops), re-run the same `rsync` command. It picks up where it left off and only transfers new or changed files. For runs with large individual files, add `--partial` (or `-P`, which also shows progress) so an interrupted file resumes mid-file instead of restarting.
- **Verify the transfer** before deleting anything on Habrok. For an `rsync` transfer, re-run the same command with `-n` (dry run): if it reports no files left to copy, both sides are identical. As a quick sanity check when you copied the whole run, compare directory sizes on each cluster:
    ```console
    ssh habrok 'du -sh /scratch/<habrok_user>/proteus_output/my_run/'
    ssh norma2 'du -sh /dataserver/users/formingworlds/<kapteyn_user>/proteus_output/my_run/'
    ```
    The sizes differ by design if you used a slim `--exclude=data/` transfer; in that case rely on the dry-run check instead.
- **Check sizes first.** Before pulling, check how large the data is: `ssh habrok 'du -sh /scratch/<habrok_user>/proteus_output/my_run/'`. Large runs can be tens of GB.
- **The `data/` directory is often not needed.** It contains raw NetCDF/JSON output at every timestep. The `runtime_helpfile.csv` and `plots/` directory are usually sufficient for analysis.
- **Habrok storage quotas.** Your home, projects, and scratch partitions on Habrok also have limited space. Check your usage with `hbquota` when logged in to the interactive servers.
- **Kapteyn storage quotas.** The formingworlds dataserver has also limited space. Check your usage with `ssh norma2 'du -sh /dataserver/users/formingworlds/<kapteyn_user>/'` before transferring large datasets.
