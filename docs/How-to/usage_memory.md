# Memory of a run

**Set the memory limit above the peak of your run.** A cluster can stop a job even if it exceeds the limit for only a few seconds. For a first run with AGNI, Aragog and Zalmoxis, try 6 GB per case. [Measure your own run](#measure-your-own-run) before you start a grid.

## How much memory a run needs

With one copy of each PALEOS table per process, the 601-step example below peaks at 3446 MiB (3.37 GiB). The run uses 1 core of an AMD EPYC 7713 under Linux, AGNI with 64 spectral bands and 50 levels, Aragog, CALLIOPE and Zalmoxis. More bands, species or levels can change the memory requirement.

All runs in the table use the [same 3 glibc variables](#lower-the-memory-with-3-variables). In the reference runs, the structure solver and other readers keep separate copies. With one copy, the readers share the same data and PROTEUS releases the text tables after use.

| Earth masses | Steps | Copies | Peak [MiB] | Resident range [MiB] | Anonymous range [MiB] |
|---|---|---|---|---|---|
| 1 | 51 | Separate | 4673 | 3619 to 3939 | 3151 to 3471 |
| 1 | 51 | Separate, repeat | 4724 | 3710 to 3997 | 3244 to 3531 |
| 1 | 51 | One | 3210 | 2976 to 3063 | 2510 to 2597 |
| 10 | 51 | Separate | 4543 | 3728 to 3822 | 3258 to 3352 |
| 10 | 51 | One | 3267 | 3051 to 3150 | 2585 to 2683 |
| 1 | 26 | Separate, before a stop | 4573 | 3766 to 3841 | 3298 to 3373 |
| 1 | 26 | One, before a stop | 3105 | 2876 to 2960 | 2410 to 2494 |
| 1 | 25 | Separate, after resume | 4563 | 3731 to 3847 | 3264 to 3380 |
| 1 | 25 | One, after resume | 2913 | 2687 to 2815 | 2221 to 2349 |
| 1 | 601 | One | 3446 | 3015 to 3400 | 2547 to 2931 |

The peak is the highest resident memory that the kernel records. It includes the final output after the last step. The ranges cover the end of each step from step 7 of each process. Each step writes 1 row of `runtime_helpfile.csv`. Resident memory is the memory of the process in RAM. The [anonymous part](#what-your-cluster-counts) includes the arrays that hold the tables.

The 2 runs with separate copies at 1 Earth mass peak at 4673.3 and 4723.5 MiB over 51 steps. At 10 Earth masses, the first atmosphere solve reaches its time limit at different iterations. Both retries converge, but the output values differ.

Allow room for a structure update after a restart. In the example, the first update that reads the tables raises resident memory by 251 MiB. The largest recorded rise in the uninterrupted runs with one copy is 20 MiB.

## Lower the memory with 3 variables

These variables act on glibc, the C library of most Linux systems. macOS ignores them. Set them in the job script, before `proteus start`:

```bash
export MALLOC_ARENA_MAX=1
export MALLOC_TRIM_THRESHOLD_=262144
export MALLOC_MMAP_THRESHOLD_=262144
```

The `_` at the end of the last 2 names is part of the name.

At 1 Earth mass with separate copies of the tables, the first 16 steps give the following comparison. The peak through step 16 falls from 4760.6 to 4409.4 MiB. All columns of `runtime_helpfile.csv` match except `runtime`, the wall time.

| glibc options | Peak through step 16 [MiB] | Resident range, steps 7 to 16 [MiB] | Anonymous range, steps 7 to 16 [MiB] |
|---|---|---|---|
| Defaults | 4761 | 4058 to 4111 | 3594 to 3647 |
| The 3 variables | 4409 | 3631 to 3707 | 3164 to 3240 |

The 3 variables control `malloc`, the function of the C library that gives memory to a program:

- `MALLOC_ARENA_MAX=1` limits glibc to 1 pool of memory, called an arena. By default a program with several threads can get several arenas, and free memory in one is of no use to a request in another.
- `MALLOC_TRIM_THRESHOLD_=262144` returns free memory at the top of the arena to the system when it is larger than 256 KiB.
- `MALLOC_MMAP_THRESHOLD_=262144` gives a new block of 256 KiB or more its own place in memory when no free block fits. Such a block goes back to the system as soon as it is released.

By default glibc raises the last 2 limits while the program runs, and large tables then leave free memory that stays with the process. The [manual page of mallopt](https://man7.org/linux/man-pages/man3/mallopt.3.html) describes each variable.

## Measure your own run

On Linux, use GNU time to record peak resident memory in KiB. Look for `Maximum resident set size`.

```console
/usr/bin/time -v proteus start --offline -c <config.toml>
```

On Slurm, read `MaxRSS` on the line for the job step that ran the case. In a [parameter grid](usage_grids.md#with-slurm), compare it with `max_mem` per case. The job line gives the memory request for the job in `ReqMem`.

```console
sacct -j <jobid> --format=JobID,JobName%24,MaxRSS,ReqMem,State
```

On HTCondor, read the report for the whole job. If it runs several cases in sequence, the report does not give a value for each case.

```console
condor_history <jobid> -limit 1 -af MemoryUsage RequestMemory
```

## What your cluster counts

Anonymous memory has no file behind it. File pages hold parts of files such as program libraries. Processes on the same node can share these pages. The [proportional set size](https://docs.kernel.org/filesystems/proc.html) (PSS) divides each shared page equally among the processes that use it.

- Habrok counts the memory that the kernel charges to the task, including the file cache. This can exceed the resident memory of the process.
- Snellius uses `UsePss` and samples proportional memory every 30 s. It can miss a short peak.
- On norma, HTCondor reports `MemoryUsage` for the job. For the 601-step run with one copy it reports 2920 MiB. The process reaches 3446 MiB of resident memory.

Slurm reports the largest value for any one task in a job step as `MaxRSS`. Check the local settings before you compare clusters.

```console
scontrol show config | grep -i JobAcctGather
```

| Plugin | Option | What `MaxRSS` contains |
|---|---|---|
| `jobacct_gather/cgroup` | none | All memory that the kernel charges to the task, file pages included |
| `jobacct_gather/cgroup` | `no_file_cache` | Excludes the file cache and can miss short peaks (cgroup v2 only) |
| `jobacct_gather/linux` | none | Sum of the resident memory of all processes in the task, with shared pages counted once per process |
| `jobacct_gather/linux` | `UsePss` | The same, but the processes that share a page divide it between them |
| `jobacct_gather/linux` | `NoShared` | The resident memory without file pages and shared memory |

The [Slurm manual](https://slurm.schedmd.com/slurm.conf.html) describes the options. With [cgroup v2](https://slurm.schedmd.com/cgroup_v2.html), Slurm can use the kernel peak counter when it includes the file cache.

The report alone does not tell you when the cluster will stop your job. Many clusters use a cgroup to limit the memory of several processes together. At the limit the kernel first frees what it can, such as file pages that it can read again, and [stops a process when that is not enough](https://docs.kernel.org/admin-guide/cgroup-v2.html). It cannot free anonymous memory on a node without swap space, so at least the anonymous memory of the peak must fit.

In a [parameter grid](usage_grids.md#with-slurm), each process needs space for its own tables. The processes can share file pages.
