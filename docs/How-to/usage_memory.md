# Memory of a run

The peak is the highest resident memory the kernel records for a process. Resident memory is the part of the process in physical memory. **Set the memory limit above the peak.** A cluster can stop a job even if it exceeds the limit for only a few seconds.

For a first run with AGNI, Aragog and Zalmoxis, try 6 GB per case. Use the examples below to estimate how much memory you need. On Linux, check the [3 memory settings](#lower-the-memory-with-3-variables) before you [measure your own run](#measure-your-own-run). When you choose a limit for a grid, check [what your cluster counts](#what-your-cluster-counts).

## How much memory a run needs

The examples use 1 core of an AMD EPYC 7713 under Linux. AGNI uses 64 spectral bands and 50 levels. More bands, species or levels can change the memory requirement.

Alongside AGNI, the runs use Aragog, CALLIOPE and Zalmoxis. PALEOS supplies tables for the mantle equation of state. The readers in each process share one copy of each table. PROTEUS releases the text tables after use. All runs but one set [3 variables](#lower-the-memory-with-3-variables) for glibc, the GNU C library.

- **Peak** includes the final output, which can use more memory than the last model step.
- **Resident range** gives the lowest and highest values at the end of each step from step 7 of each process. Each step writes 1 row of `runtime_helpfile.csv`.
- **Anonymous range** covers the same steps. It counts only memory without a file behind it, including the arrays that hold the tables.

| Earth masses | Steps | Run | Peak [MiB] | Resident range [MiB] | Anonymous range [MiB] |
|---|---|---|---|---|---|
| 1 | 51 | Continuous | 3210 | 2976 to 3063 | 2510 to 2597 |
| 1 | 51 | Continuous, without the 3 variables | 3559 | 3351 to 3504 | 2883 to 3036 |
| 10 | 51 | Continuous | 3267 | 3051 to 3150 | 2585 to 2683 |
| 1 | 26 | Before a stop | 3105 | 2876 to 2960 | 2410 to 2494 |
| 1 | 25 | After resume | 2913 | 2687 to 2815 | 2221 to 2349 |
| 1 | 601 | Continuous | 3446 | 3015 to 3400 | 2547 to 2931 |

With the 3 variables, the 51-step runs peak at 3.13 and 3.19 GiB. Without them, the run at 1 Earth mass peaks at 3.48 GiB. The 601-step run peaks at 3.37 GiB.

Allow room for a structure update after resume. In the example, the first update that reads the tables raises resident memory by 251 MiB. The peak of 2913 MiB already includes that rise. In the continuous runs, the largest rise during an update is 20 MiB.

## Lower the memory with 3 variables

On Linux with glibc, set these variables in the job script before `proteus start`. They affect how glibc allocates and releases memory. In the 1 Earth mass run of 51 steps, they lower the peak from 3559 to 3210 MiB and leave the results unchanged. macOS ignores them.

```bash
export MALLOC_ARENA_MAX=1
export MALLOC_TRIM_THRESHOLD_=262144
export MALLOC_MMAP_THRESHOLD_=262144
```

The `_` at the end of the last 2 names is part of the name.

The 3 variables control `malloc`, the function that allocates memory for a program.

- `MALLOC_ARENA_MAX=1` limits glibc to 1 pool of memory, called an arena. By default, a program with several threads can get several arenas. A request in one arena cannot use free memory in another.
- `MALLOC_TRIM_THRESHOLD_=262144` lets glibc try to return free memory at the top of the arena once it reaches 256 KiB.
- `MALLOC_MMAP_THRESHOLD_=262144` lets glibc map a block of 256 KiB or more separately if no free block fits. Such a block goes back to the system as soon as it is released.

By default, glibc can raise the last 2 limits as the program runs. When the solver releases a large table, glibc can keep that memory for later use. The [manual page of mallopt](https://man7.org/linux/man-pages/man3/mallopt.3.html) describes each variable.

## Measure your own run

On Linux, use GNU time to record peak resident memory in KiB. Look for `Maximum resident set size`.

```console
/usr/bin/time -v proteus start --offline -c <config.toml>
```

On Slurm, run [`sacct`](https://slurm.schedmd.com/sacct.html) after the job ends. Read `MaxRSS` (maximum resident set size) on the line for the job step that ran the case. Depending on [what your cluster counts](#what-your-cluster-counts), `MaxRSS` can miss a short peak. In a [parameter grid](usage_grids.md#with-slurm), compare it with `max_mem` per case. The job line gives the memory request for the job in `ReqMem`.

```console
sacct -j <jobid> --format=JobID,JobName%24,MaxRSS,ReqMem,State
```

On HTCondor, run [`condor_history`](https://htcondor.readthedocs.io/en/latest/man-pages/condor_history.html) after the job ends. The report covers the whole job. Its `MemoryUsage` can fall below the peak resident memory. If the job runs several cases in sequence, the report does not give a value for each case.

```console
condor_history <jobid> -limit 1 -af MemoryUsage RequestMemory
```

## What your cluster counts

A control group (cgroup) lets the Linux kernel track and limit the memory of a group of processes. File pages hold parts of files such as program libraries. Processes on the same node can share these pages. The [proportional set size](https://docs.kernel.org/filesystems/proc.html) (PSS) divides each shared page equally among the processes that use it.

- Habrok counts the memory that the kernel charges to the task, file pages included. This can exceed the resident memory of the process.
- Snellius samples PSS every 30 s with the Slurm option `UsePss`. It can miss a short peak.
- On the norma nodes of the Kapteyn cluster, HTCondor reports `MemoryUsage` for the job. For the 601-step run it reports 2920 MiB. The process reaches 3446 MiB of resident memory.

Slurm reports the largest value for any one task in a job step as `MaxRSS`. Check the local settings before you compare clusters.

```console
scontrol show config | grep -i JobAcctGather
```

| Plugin | Option | What `MaxRSS` contains |
|---|---|---|
| `jobacct_gather/cgroup` | none | All memory that the kernel charges to the task, file pages included |
| `jobacct_gather/cgroup` | `no_file_cache` | The same without file pages; it can miss short peaks (cgroup v2 only) |
| `jobacct_gather/linux` | none | Sum of the resident memory of all processes in the task, with shared pages counted once per process |
| `jobacct_gather/linux` | `UsePss` | The same, but the processes that share a page divide it between them |
| `jobacct_gather/linux` | `NoShared` | The resident memory without file pages and shared memory |

The [Slurm manual](https://slurm.schedmd.com/slurm.conf.html) describes the options. With [cgroup v2](https://slurm.schedmd.com/cgroup_v2.html), Slurm can use the kernel peak counter when it includes file pages.

### When a cluster stops a job

The report alone does not tell you when the cluster will stop your job. Many clusters use a cgroup to limit the memory of several processes together. At the limit the kernel first frees what it can, such as file pages that it can read again, and [stops a process when that is not enough](https://docs.kernel.org/admin-guide/cgroup-v2.html). It cannot free anonymous memory on a node without swap space, so at least the anonymous memory of the peak must fit.

In a [parameter grid](usage_grids.md#with-slurm), each process needs space for its own tables. The processes can share file pages.
