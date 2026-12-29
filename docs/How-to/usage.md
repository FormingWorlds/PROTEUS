# Usage

This section describes how to use PROTEUS. The framework can be run three ways:

- **Standalone**: a single forward model from one configuration file.
- **As a grid (ensemble)**: many forward models sweeping over parameters.
- **Within a retrieval framework**: PROTEUS as the forward model in a parameter inference loop.

In all cases you configure the model through a configuration file, described in the [configuration guide](config.md). If you run into problems, see the [troubleshooting](troubleshooting.md) page.

!!! tip "Quick start"
    ```console
    proteus start -c input/all_options.toml
    ```
    Results appear in a timestamped `output/run_<timestamp>_xxxx/` folder (this config sets `params.out.path = "auto"`). See [Running and output](usage_running.md#output-and-results) for details.

## Where to go next

| Page | What it covers |
|---|---|
| [Running and output](usage_running.md) | Launching a single run from the terminal, running on remote machines, where results are written, and archiving output. |
| [Initial thermal conditions](usage_initial_conditions.md) | Setting the mantle's starting temperature profile, what the initial state controls, and which option to favour. |
| [Core evolution](usage_core_evolution.md) | Evolving the core with its own energy budget in Aragog: inner-core growth, the heat flux through the core-mantle boundary, and the output columns to read. |
| [Lid seal](usage_lid_seal.md) | Holding the volatiles of the melt under a closed crust: the settings that switch the seal on, what it needs, and the output columns to read. |
| [Much sulfur or nitrogen](usage_sulfur_nitrogen.md) | Choosing how a run counts the oxygen that sulfur and nitrogen in the melt set free, the output columns to read, and what to do when a run warns or stops. |
| [Parameter grids](usage_grids.md) | Defining and dispatching ensembles of simulations, with or without Slurm. |
| [Memory of a run](usage_memory.md) | Choosing the memory limit of a job from measured peaks, 3 variables that lower the memory, and what the report of a cluster contains. |
| [Postprocessing and chemistry](usage_postprocessing.md) | Atmospheric chemistry with VULCAN, and multi-angle thermal profiles. |
| [Synthetic observations](usage_observations.md) | Transit and eclipse spectra with petitRADTRANS, and JWST noise with PandExo. |
| [Bayesian inference](inference.md) | Using PROTEUS as the forward model in a Bayesian-optimisation retrieval. |

Related pages: the [configuration file](config.md) reference, [diagnosing and updating your installation](doctor.md), and the worked [tutorials](../Tutorials/quick_start_dummy.md).

## Tutorials

For guided, end-to-end walkthroughs, see the tutorials:

- [Quick start (all-dummy)](../Tutorials/quick_start_dummy.md): a fast first run with placeholder modules.
- [Earth analogue](../Tutorials/earth_analogue.md): a physically realistic Earth-like case.
- [Parameter grid sweep](../Tutorials/parameter_grid.md): building and running an ensemble.
- [Solar System CHILI intercomparison](../Tutorials/chili_intercomparison.md): reproducing the CHILI benchmark cases.

---

**See also:** [Running and output](usage_running.md) | [Parameter grids](usage_grids.md) | [Postprocessing and chemistry](usage_postprocessing.md) | [Configuration file](config.md) | [Diagnose and update](doctor.md) | [Troubleshooting](troubleshooting.md)
