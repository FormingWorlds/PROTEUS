# Memory of a run

A run that needs more memory than you ask for can be stopped by the cluster. This page helps you to choose the limit, shows 3 environment variables that lower the need on Linux, and explains what the memory report of a cluster contains.

## How much memory a run needs

A run with AGNI, Aragog and Zalmoxis needs about 5 GiB at its peak. **Set the limit above the peak**, for example at 6 GB: a job that passes its limit for a moment can be stopped.

The peak lasts a few seconds, during an update of the interior structure. Between the updates the run stays at a lower level, the plateau. The table gives resident memory, which is all memory that the process holds in RAM:

- **Rows** is the number of steps that the line covers, from the start of the run. Each step is 1 row of `runtime_helpfile.csv`.
- **Peak** is the highest value in these steps.
- **Plateau** is the lowest and the highest value at the end of a step, from row 7 on. The last column gives the part of it that is [anonymous memory](#what-your-cluster-counts).

| Run | Rows | Peak [MiB] | Plateau [MiB] | Anonymous part of the plateau [MiB] |
|---|---|---|---|---|
| 1 Earth mass | 601 | 5101 | 4120 to 4460 | 3654 to 3992 |
| 1 Earth mass | 51 | 4808 | 4028 to 4137 | 3564 to 3673 |
| 10 Earth masses | 51 | 4930 | 4118 to 4257 | 3653 to 3792 |
| 1 Earth mass, first 16 rows of the run with 51 | 16 | 4761 | 4058 to 4111 | 3594 to 3647 |
| 1 Earth mass, with the 3 variables below | 16 | 4409 | 3631 to 3707 | 3164 to 3240 |

The memory grows slowly with the length of the run. Two runs of one configuration can also differ: over its first 51 rows, the run of 601 rows had a peak of 4952 MiB, 144 MiB above the run in the second line. All runs used Zalmoxis 26.12.10, AGNI with 64 spectral bands and 50 levels, and CALLIOPE, on 1 core of an AMD EPYC 7713 under Linux.

A run with other modules, more bands or more species needs another amount, so [measure 1 run](#measure-your-own-run) of your own set-up before you start many.

## Lower the memory with 3 variables

These variables act on glibc, the C library of most Linux systems. macOS ignores them. Set them in the job script, before `proteus start`:

```bash
export MALLOC_ARENA_MAX=1
export MALLOC_TRIM_THRESHOLD_=262144
export MALLOC_MMAP_THRESHOLD_=262144
```

The `_` at the end of the last 2 names is part of the name.

The last 2 lines of the table cover the same 16 steps without and with the variables: the peak is about 350 MiB lower and the plateau about 400 MiB. In these 16 rows of `runtime_helpfile.csv` every column is equal to the last bit, except `runtime`, the wall time.

The 3 variables control `malloc`, the function of the C library that gives memory to a program:

- `MALLOC_ARENA_MAX=1` limits glibc to 1 pool of memory, called an arena. By default a program with several threads can get several arenas, and free memory in one is of no use to a request in another.
- `MALLOC_TRIM_THRESHOLD_=262144` returns free memory at the top of the arena to the system when it is larger than 256 KiB.
- `MALLOC_MMAP_THRESHOLD_=262144` gives a new block of 256 KiB or more its own place in memory when no free block fits. Such a block goes back to the system as soon as it is released.

By default glibc raises the last 2 limits while the program runs, and large tables then leave free memory that stays with the process. The [manual page of mallopt](https://man7.org/linux/man-pages/man3/mallopt.3.html) describes each variable.

## Measure your own run

- **Any Linux system:** `/usr/bin/time -v proteus start --offline -c <config.toml>`. The line `Maximum resident set size` gives the peak of the largest process in KiB.
- **Slurm:** `sacct -j <jobid> --format=JobID,JobName%24,MaxRSS,ReqMem,State` after the job ends. Read `MaxRSS` on the line of the job step that ran your case. `ReqMem`, on the line of the job, is the memory of the whole job; in a [parameter grid](usage_grids.md#with-slurm) compare with `max_mem`, the memory of 1 case. Slurm can sample the memory at intervals, so it can miss a short peak.
- **HTCondor:** `condor_history <jobid> -limit 1 -af MemoryUsage RequestMemory` after the job ends. `MemoryUsage` is sampled and can miss the peak: for the 2 runs of 51 rows it was 3634 and 3793 MiB, the level of the anonymous memory on the plateau.

## What your cluster counts

A process holds 2 kinds of memory. Its anonymous memory has no file behind it: tables, arrays and other data of the program. Its file pages are parts of files, such as program libraries, which the processes on a node can share. For the runs above the file pages are about 465 MiB.

Slurm counts them in different ways. `MaxRSS` is the largest value of 1 task in a job step, and the plugin that collects it decides what is in it. This command shows the plugin and the options of your cluster:

```console
scontrol show config | grep -i JobAcctGather
```

| Plugin | Option | What `MaxRSS` contains |
|---|---|---|
| `jobacct_gather/cgroup` | none | All memory that the kernel charges to the task, file pages included |
| `jobacct_gather/cgroup` | `no_file_cache` | The same without the file pages; a short peak can be missed (cgroup v2 only) |
| `jobacct_gather/linux` | none | The resident memory of all processes of the task; a shared page counts once per process |
| `jobacct_gather/linux` | `UsePss` | The same, but the processes that share a page divide it between them |
| `jobacct_gather/linux` | `NoShared` | The resident memory without file pages and shared memory |

The [Slurm manual](https://slurm.schedmd.com/slurm.conf.html) describes the options.

The limit works in another way than the report. Many clusters limit a job through a cgroup, a group of processes that the Linux kernel limits together. At the limit the kernel first frees what it can, such as file pages that it can read again, and [stops a process when that is not enough](https://docs.kernel.org/admin-guide/cgroup-v2.html). It cannot free anonymous memory on a node without swap space, so at least the anonymous memory of the peak must fit.

With many runs in 1 job, as in a [parameter grid](usage_grids.md#with-slurm), each run needs its own anonymous memory, while the file pages can be shared.
