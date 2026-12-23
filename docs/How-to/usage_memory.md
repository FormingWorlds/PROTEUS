# Memory of a run

This page tells you how much memory a PROTEUS run needs, which 3 environment variables lower that need on Linux, and which part of the memory your cluster counts.

## How much memory a run needs

A run with AGNI, Aragog and Zalmoxis needs about 5 GiB at its peak. The peak lasts a few seconds, during an update of the interior structure. Between the updates the run stays at a lower level, the plateau.

| Run | Rows | Peak [MiB] | Plateau [MiB] | Private part of the plateau [MiB] |
|---|---|---|---|---|
| 1 Earth mass | 51 | 4808 | 4028 to 4137 | 3564 to 3673 |
| 10 Earth masses | 51 | 4930 | 4118 to 4257 | 3653 to 3792 |
| 1 Earth mass, first 16 rows | 16 | 4761 | 4058 to 4111 | 3594 to 3647 |
| 1 Earth mass, first 16 rows, with the 3 variables below | 16 | 4409 | 3631 to 3707 | 3164 to 3240 |

The values are the resident memory of the process: all memory that it holds in RAM. Rows are the rows of `runtime_helpfile.csv`, 1 for each step of the run; the plateau is the range from row 7 to the last one. The runs used Zalmoxis 26.12.10, AGNI with 64 spectral bands and 50 levels, and CALLIOPE, on 1 core of an AMD EPYC 7713 under Linux. A run with other modules, more bands or more species needs another amount, so measure 1 run of your own set-up before you start many.

Give each run a limit above its peak, not above its plateau: a job that passes its limit for a moment can be stopped.

## Lower the memory with 3 variables

Set these variables in the job script, before `proteus start`:

```bash
export MALLOC_ARENA_MAX=1
export MALLOC_TRIM_THRESHOLD_=262144
export MALLOC_MMAP_THRESHOLD_=262144
```

The `_` at the end of the last 2 names is part of the name. The variables control `malloc`, the function of the C library that gives memory to a program. In the 16 rows of the table they lower the peak by 352 MiB and the plateau by about 400 MiB, and every column except the wall time is equal to the last bit.

- `MALLOC_ARENA_MAX=1` keeps 1 pool of free memory for all threads. By default threads get pools of their own, and free memory in one pool is of no use to the others.
- `MALLOC_TRIM_THRESHOLD_=262144` returns free memory at the top of the pool to the system when it is larger than 256 KiB.
- `MALLOC_MMAP_THRESHOLD_=262144` gives each block of 256 KiB or more its own place in memory, which goes back to the system as soon as the block is released. Without it glibc raises this limit while the program runs, and large tables then leave holes that stay with the process.

The variables act only with glibc, the C library of most Linux systems. macOS ignores them. The [manual page of mallopt](https://man7.org/linux/man-pages/man3/mallopt.3.html) describes each one.

## What your cluster counts

A process holds 2 kinds of memory. Its private memory belongs to it alone: tables, arrays and compiled code. Its file pages are parts of files, such as program libraries, that all processes on the node share. For the runs above the file pages are about 465 MiB. Schedulers count the 2 kinds in different ways:

| Scheduler | What it reports |
|---|---|
| HTCondor, `MemoryUsage` | On the Kapteyn cluster: the private memory of the job |
| Slurm with `jobacct_gather/cgroup`, `MaxRSS` | The private memory of the job and the file pages it uses, each page once per job |
| Slurm with `jobacct_gather/linux`, `MaxRSS` | The sum of the resident memory of all processes, so a shared page counts once per process |

This command shows which kind your Slurm cluster uses:

```console
scontrol show config | grep -i JobAcctGather
```

The limit works in another way than the report. Where Slurm limits a job through a cgroup (a group of processes that the Linux kernel limits together), the kernel first drops file pages that it can read again, and [stops the job only when that is not enough](https://docs.kernel.org/admin-guide/cgroup-v2.html). Private memory is thus the part that decides.

With many runs in 1 job, as in a [parameter grid](usage_grids.md#with-slurm), the private memory adds up and the file pages count once.

## Measure your own run

- **Slurm:** `sacct -j <jobid> --format=JobName,MaxRSS,ReqMem,State` after the job ends. Slurm samples the memory at intervals, so it can miss a short peak.
- **HTCondor:** `condor_history <jobid> -limit 1 -af MemoryUsage RequestMemory` after the job ends.
- **Any Linux system:** `/usr/bin/time -v proteus start --offline -c <config.toml>`. The line `Maximum resident set size` gives the exact peak in KiB.
