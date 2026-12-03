# Module versions

PROTEUS pins the version of every submodule it depends on. The pins live in
[`pyproject.toml`](https://github.com/FormingWorlds/PROTEUS/blob/main/pyproject.toml)
and serve as the single source of truth for which versions are tested and
supported together. [`proteus doctor`](../How-to/doctor.md) checks your
installation against these pins, and
[`proteus update`](../How-to/doctor.md#proteus-update) aligns your
installation to them.

## Current pins

### Python packages (PyPI)

These modules are installed via `pip` and pinned with minimum version bounds
in `[project] dependencies`. Click a badge to view the pinned release.

<!-- BEGIN PYPI_TABLE -->
| Module | Role | Pin | Docs |
|--------|------|-----|------|
| fwl-janus | 1D convective atmosphere | [![fwl-janus](https://img.shields.io/badge/fwl--janus-%3E%3D26.11.5-blue)](https://pypi.org/project/fwl-janus/26.11.5/){target="_blank" rel="noopener"} | [Docs](https://proteus-framework.org/JANUS/) |
| fwl-mors | Stellar evolution | [![fwl-mors](https://img.shields.io/badge/fwl--mors-%3E%3D26.10.6-blue)](https://pypi.org/project/fwl-mors/26.10.6/){target="_blank" rel="noopener"} | [Docs](https://proteus-framework.org/MORS/) |
| fwl-calliope | Volatile outgassing | [![fwl-calliope](https://img.shields.io/badge/fwl--calliope-%3E%3D26.11.8-blue)](https://pypi.org/project/fwl-calliope/26.11.8/){target="_blank" rel="noopener"} | [Docs](https://proteus-framework.org/CALLIOPE/) |
| fwl-zephyrus | Atmospheric escape | [![fwl-zephyrus](https://img.shields.io/badge/fwl--zephyrus-%3E%3D26.11.14-blue)](https://pypi.org/project/fwl-zephyrus/26.11.14/){target="_blank" rel="noopener"} | [GitHub](https://github.com/FormingWorlds/ZEPHYRUS) |
| fwl-aragog | Interior thermal evolution | [![fwl-aragog](https://img.shields.io/badge/fwl--aragog-%3E%3D26.11.24-blue)](https://pypi.org/project/fwl-aragog/26.11.24/){target="_blank" rel="noopener"} | [Docs](https://proteus-framework.org/aragog/) |
| fwl-zalmoxis | Interior structure | [![fwl-zalmoxis](https://img.shields.io/badge/fwl--zalmoxis-%3E%3D26.11.22-blue)](https://pypi.org/project/fwl-zalmoxis/26.11.22/){target="_blank" rel="noopener"} | [Docs](https://proteus-framework.org/Zalmoxis/) |
<!-- END PYPI_TABLE -->

### Git-pinned modules (non-PyPI)

These modules are installed from source via dedicated setup scripts and pinned
to exact commit SHAs in `[tool.proteus.modules]`. Click a badge to view the
pinned commit.

<!-- BEGIN GIT_TABLE -->
| Module | Role | Pin | Docs |
|--------|------|-----|------|
| AGNI | Radiative-convective atmosphere (Julia) | [![AGNI](https://img.shields.io/badge/AGNI-861d7a33-green)](https://github.com/nichollsh/AGNI/commit/861d7a3375185b503f22cc6e0d6c4db2a920b46b){target="_blank" rel="noopener"} | [Docs](https://www.h-nicholls.space/AGNI/) |
| SOCRATES | Spectral radiative transfer (Fortran) | [![SOCRATES](https://img.shields.io/badge/SOCRATES-c3296586-green)](https://github.com/FormingWorlds/SOCRATES/commit/c32965865c2c6bb1ba27b94e958a36982d74b0bf){target="_blank" rel="noopener"} | [Docs](https://proteus-framework.org/SOCRATES/) |
| SPIDER | Interior evolution (C, requires PETSc) | [![SPIDER](https://img.shields.io/badge/SPIDER-c9a3fd43-green)](https://github.com/FormingWorlds/SPIDER/commit/c9a3fd4301c7008291d4f4921506d36b6288f8ca){target="_blank" rel="noopener"} | [Docs](https://proteus-framework.org/SPIDER/) |
| Obliqua | Multi-phase tidal response (Julia) | [![Obliqua](https://img.shields.io/badge/Obliqua-ee1ef40d-green)](https://github.com/FormingWorlds/Obliqua/commit/ee1ef40deaac47e1ba9e6d344a8541f500bb9e94){target="_blank" rel="noopener"} | [Docs](https://proteus-framework.org/Obliqua/) |
<!-- END GIT_TABLE -->

### Further modules

`bash install.sh` sets up atmodeller, VULCAN, Morrigan and Obliqua. In `pyproject.toml`, VULCAN and Morrigan are package extras with a version floor, and atmodeller is a package extra pinned to one version. The installer clones atmodeller at the commit under `[tool.proteus.modules.atmodeller]`; the table above gives the commit of Obliqua. LovePy follows the branch under `[tool.proteus.modules.lovepy]`.

<!-- BEGIN OPTIONAL_TABLE -->
| Module | Role | Pin | Docs |
|--------|------|-----|------|
| LovePy | Solid-phase tidal heating (Julia) | [![LovePy](https://img.shields.io/badge/LovePy-main-lightgrey)](https://github.com/nichollsh/LovePy){target="_blank" rel="noopener"} | [GitHub](https://github.com/nichollsh/LovePy) |
| atmodeller | Alternative outgassing module (Apache-2.0) | [![atmodeller](https://img.shields.io/badge/atmodeller-2.1.1-blue)](https://pypi.org/project/atmodeller/2.1.1/){target="_blank" rel="noopener"} [![atmodeller](https://img.shields.io/badge/atmodeller-f00e09dd-green)](https://github.com/ExPlanetology/atmodeller/commit/f00e09ddbdf01360448f14f067c8c198d55c3615){target="_blank" rel="noopener"} | [GitHub](https://github.com/ExPlanetology/atmodeller) |
| VULCAN | Atmospheric chemistry (GPL-3.0) | [![VULCAN](https://img.shields.io/badge/VULCAN-%3E%3D26.11.18-blue)](https://pypi.org/project/fwl-vulcan/26.11.18/){target="_blank" rel="noopener"} | [GitHub](https://github.com/FormingWorlds/VULCAN) |
| Morrigan | Protoplanet accretion via giant impacts | [![Morrigan](https://img.shields.io/badge/Morrigan-%3E%3D26.10.23-blue)](https://pypi.org/project/fwl-morrigan/26.10.23/){target="_blank" rel="noopener"} | [GitHub](https://github.com/FormingWorlds/Morrigan) |
<!-- END OPTIONAL_TABLE -->

---

## How version pinning works

PROTEUS uses two pinning mechanisms depending on the module type:

### PyPI packages (`[project] dependencies`)

Python submodules distributed on PyPI are pinned with minimum version bounds:

```toml
[project]
dependencies = [
    "fwl-aragog>=26.05.13",
    "fwl-janus>=24.11.05",
    ...
]
```

When you run `pip install -e ".[develop]"`, pip resolves the latest version
that satisfies these bounds. For editable (development) installs, the local
git checkout takes precedence over the PyPI version on `sys.path`.

### Git modules (`[tool.proteus.modules]`)

Non-PyPI modules (AGNI, SOCRATES, SPIDER) are pinned to exact commit SHAs:

```toml
[tool.proteus.modules.agni]
url = "https://github.com/nichollsh/AGNI.git"
ref = "b06a3fed51e0f1610556634d5b5a5e0425428f0e"
```

The `tools/get_*.sh` setup scripts read these pins via
`tools/_module_pins.py` and clone or checkout the pinned commit. CI uses the
same mechanism to guarantee reproducible builds.

### Bumping a version

To update a module pin:

1. **PyPI package**: edit the version bound in `[project] dependencies`
   (e.g. `fwl-aragog>=26.06.01`).
2. **Git module**: edit the `ref` field in `[tool.proteus.modules.<name>]`
   to the new commit SHA.

Both are single-line changes in `pyproject.toml`. After bumping, run
`python tools/generate_version_badges.py` to update the badge tables on
this page, then `proteus update` to apply the new pin locally.

For the full procedure with worked examples (PyPI bump, git-commit bump,
and choosing between a commit, tag, or branch), see
[Updating module pins](../How-to/update_module_pins.md).

---

**See also:** [Updating module pins](../How-to/update_module_pins.md) | [Diagnose and update](../How-to/doctor.md) | [Installation](../How-to/installation.md) | [Model description](../Explanations/model.md)
