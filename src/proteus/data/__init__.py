"""Datasets PROTEUS fetches through fwl-io.

Data only PROTEUS reads is declared in ``proteus_manifest.toml`` beside this
module; data several models read (spectral files, stellar spectra, equations of
state, melting curves, mass-radius curves) is declared in the shared manifest fwl-io ships. Each
dataset has a committed registry of file checksums next to its manifest. fwl-io
derives each dataset's location from its manifest key and places it in a version
directory named for the pinned Zenodo record, so a dataset lands in
``<FWL_DATA>/<key-as-path>/r<record-id>`` and the pin, the location, and the
checksums have a single source of truth.

Readers resolve a dataset directory through :func:`dataset_dir` rather than
joining a path by hand, so the version segment stays an implementation detail of
the pin. A manifest may pin a DataverseNL mirror beside the Zenodo record, which
fwl-io tries when Zenodo does not serve a file.
"""

from __future__ import annotations

import dataclasses
import tomllib
from collections.abc import Iterable
from pathlib import Path

# Manifest keys of the datasets PROTEUS reads. Readers refer to these constants
# rather than repeating the dotted strings, so a key rename is a single edit here.
# Declared in proteus_manifest.toml:
EXOPLANET_REFERENCE = 'observe.exoplanet_reference'
SURFACE_ALBEDOS_HAMMOND_2024 = 'atmos_clim.surface_albedos.hammond_2024'
SCATTERING = 'atmos_clim.scattering.socrates_aerosols'
REFRACTIVE = 'atmos_clim.refractive.agni_aerosols'
# Declared in the fwl-io shared manifest:
EOS_SEAGER_2007 = 'interior.eos.seager_2007'
MASS_RADIUS_ZENG_2019 = 'interior.mass_radius.zeng_2019'
EOS_WOLF_BOWER_2018 = 'interior.eos.wolf_bower_2018_1tpa'
EOS_RTPRESS_100TPA = 'interior.eos.rtpress_melt_100tpa'
EOS_PALEOS_MGSIO3 = 'interior.eos.paleos_mgsio3'
EOS_PALEOS_IRON = 'interior.eos.paleos_iron'
EOS_PALEOS_MGSIO3_UNIFIED = 'interior.eos.paleos_mgsio3_unified'
EOS_PALEOS_H2O = 'interior.eos.paleos_h2o'
EOS_CHABRIER_2021 = 'interior.eos.chabrier_2021_hhe'
LOOKUP_WOLF_BOWER_2018_1TPA = 'interior.eos.dk09_1tpa_elec_free.mgsio3_wolf_bower_2018_1tpa'
MELTING_MONTEUX_PLUS600 = 'interior.melting_curves.monteux_plus_600'
MELTING_MONTEUX_MINUS600 = 'interior.melting_curves.monteux_minus_600'
MELTING_WOLF_BOWER_2018 = 'interior.melting_curves.wolf_bower_2018'
STELLAR_SPECTRA_SOLAR = 'star.spectra.solar'
STELLAR_SPECTRA_NAMED = 'star.spectra.named'
STELLAR_SPECTRA_MUSCLES = 'star.spectra.muscles'
STELLAR_SPECTRA_PHOENIX = 'star.spectra.phoenix'


def spectral_file_key(group: str, bands: str | int) -> str:
    """Return the manifest key of one spectral-file dataset.

    Parameters
    ----------
    group : str
        Spectral file group, e.g. ``Dayspring``.
    bands : str or int
        Number of bands, e.g. ``256``.

    Returns
    -------
    str
        Dotted key in the fwl-io shared manifest, e.g.
        ``atmos_clim.spectral_files.dayspring.256``. The key is not checked
        against the manifest; an unknown pair raises ``KeyError`` when the
        dataset is resolved.
    """
    return f'atmos_clim.spectral_files.{str(group).lower()}.{bands}'


def _pyproject_path() -> Path | None:
    """Return the repository pyproject.toml beside the source tree, or None."""
    parents = Path(__file__).resolve().parents
    if len(parents) <= 3:
        return None
    return parents[3] / 'pyproject.toml'


def _extract_fwl_io_requirement(specs: Iterable[str]):
    """Return the core ``fwl-io`` Requirement from PEP 508 strings, or None."""
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name

    for text in specs:
        try:
            req = Requirement(text)
        except InvalidRequirement:
            continue
        if canonicalize_name(req.name) != 'fwl-io':
            continue
        if req.marker is not None and not req.marker.evaluate({'extra': ''}):
            continue
        return req
    return None


def fwl_io_requirement() -> str:
    """Return the declared ``fwl-io`` dependency requirement string.

    Reads ``pyproject.toml`` when running from a PROTEUS source tree so a pulled
    pin bump takes effect without reinstalling, and falls back to the installed
    ``fwl-proteus`` package metadata in a wheel install. Returns ``'fwl-io'``
    when neither source declares a requirement.

    Returns
    -------
    str
        Declared requirement string, e.g. ``'fwl-io>=26.12.24'``, or ``'fwl-io'``
        if no requirement can be read.
    """
    path = _pyproject_path()
    if path is not None and path.is_file():
        try:
            data = tomllib.loads(path.read_text(encoding='utf-8'))
        except (OSError, tomllib.TOMLDecodeError):
            data = {}
        project = data.get('project', {})
        if isinstance(project, dict) and project.get('name') == 'fwl-proteus':
            deps = project.get('dependencies', ())
            if isinstance(deps, list):
                req = _extract_fwl_io_requirement(deps)
                if req is not None:
                    return f'fwl-io{req.specifier}'
    from importlib.metadata import PackageNotFoundError, requires

    try:
        meta_reqs = requires('fwl-proteus') or ()
    except PackageNotFoundError:
        return 'fwl-io'
    req = _extract_fwl_io_requirement(meta_reqs)
    return f'fwl-io{req.specifier}' if req is not None else 'fwl-io'


def fwl_io_floor() -> str | None:
    """Return the minimum ``fwl-io`` version declared for PROTEUS, or None.

    Returns
    -------
    str or None
        Lower-bound version string from :func:`fwl_io_requirement`, e.g.
        ``'26.12.24'``, or None when no ``>=`` bound is declared.
    """
    from packaging.requirements import Requirement

    req = Requirement(fwl_io_requirement())
    bounds = [spec.version for spec in req.specifier if spec.operator == '>=']
    return bounds[0] if len(bounds) == 1 else None


def manifest_path() -> Path:
    """Return the path of the dataset manifest fwl-io reads.

    This is the target of the ``fwl_io.manifests`` entry point, so fwl-io
    discovers PROTEUS's datasets from an installed package without PROTEUS
    having to register them at import time.

    Returns
    -------
    Path
        Location of ``proteus_manifest.toml`` inside the installed package.
    """
    return Path(__file__).parent / 'proteus_manifest.toml'


def _fwl_io_derives_the_location() -> bool:
    """Report whether the installed fwl-io derives a dataset location from its key.

    The question is whether ``subdir`` is still a manifest field, so the answer
    is read off the dataset fields rather than off how the attribute happens to
    be implemented. Only positive evidence of the older schema counts: an fwl-io
    that cannot be introspected is reported as current, so a manifest error is
    never blamed on a version mismatch that has not been demonstrated.

    Returns
    -------
    bool
        True when the installed fwl-io derives locations from manifest keys.
    """
    try:
        from fwl_io.manifest import Dataset

        return 'subdir' not in {field.name for field in dataclasses.fields(Dataset)}
    except Exception:
        return True


def _data_root() -> Path:
    """Return the FWL_DATA root PROTEUS resolves its data against.

    Imported here rather than at module scope so that :mod:`proteus.utils.data`
    can delegate to this module without an import cycle, and so the root is read
    when a dataset is resolved rather than frozen at import.

    Returns
    -------
    Path
        Root of the local reference-data tree.
    """
    from proteus.utils.data import GetFWLData

    return GetFWLData()


def _dataset(key: str):
    """Return one dataset declared in the PROTEUS manifest or the fwl-io shared one.

    Parameters
    ----------
    key : str
        Dotted manifest key of the dataset, e.g. ``observe.exoplanet_reference``.

    Returns
    -------
    fwl_io.manifest.Dataset
        The declared dataset, carrying its Zenodo pin and registry.

    Raises
    ------
    RuntimeError
        The installed fwl-io predates the manifest schema PROTEUS ships.
    KeyError
        The key is absent from both manifests.
    """
    from fwl_io import load_manifest

    try:
        datasets = {ds.key: ds for ds in load_manifest(manifest_path())}
    except ValueError as exc:
        if _fwl_io_derives_the_location():
            raise
        raise RuntimeError(
            f'fwl-io could not read the manifest PROTEUS ships ({exc}); the installed '
            f'fwl-io predates the manifest schema: upgrade to {fwl_io_requirement()}.'
        ) from exc
    if key in datasets:
        return datasets[key]
    from importlib.metadata import PackageNotFoundError, version

    try:
        from fwl_io.manifest import shared_manifest_path
    except ImportError as exc:
        raise RuntimeError(
            f'the installed fwl-io ships no shared manifest; upgrade to {fwl_io_requirement()}.'
        ) from exc
    try:
        shared = {ds.key: ds for ds in load_manifest(shared_manifest_path())}
    except ValueError as exc:
        if _fwl_io_derives_the_location():
            raise
        raise RuntimeError(
            f'fwl-io could not read its shared manifest ({exc}); the installed fwl-io '
            f'predates the manifest schema: upgrade to {fwl_io_requirement()}.'
        ) from exc
    if key not in shared:
        try:
            installed = version('fwl-io')
        except PackageNotFoundError:
            installed = 'unknown'
        raise KeyError(
            f'{key!r} is declared neither in the PROTEUS manifest nor in the fwl-io '
            f'shared manifest (installed fwl-io {installed}; upgrade to '
            f'{fwl_io_requirement()})'
        )
    return shared[key]


def _fetcher(key: str, data_root: str | Path | None = None):
    """Build an fwl-io fetcher for one declared dataset.

    Parameters
    ----------
    key : str
        Dotted manifest key of the dataset.
    data_root : str or Path, optional
        Reference-data tree to resolve against. Defaults to the tree PROTEUS
        resolves from the environment.

    Returns
    -------
    fwl_io.fetch.Fetcher
        Fetcher bound to the pinned record and the committed registry.
    """
    from fwl_io import create_fetcher

    ds = _dataset(key)
    return create_fetcher(
        subdir=ds.subdir,
        zenodo=ds.zenodo,
        dataverse=ds.dataverse,
        registry=ds.registry(),
        data_root=_data_root() if data_root is None else Path(data_root),
        extract=ds.extract,
    )


def dataset_dir(key: str, data_root: str | Path | None = None) -> Path:
    """Return the version directory holding one dataset's files.

    Resolving the path creates the data root if it is absent (an fwl-io side
    effect) but downloads nothing; call :func:`fetch_dataset` to populate it.
    The ``r<record-id>`` segment comes from the manifest pin, so callers never
    join it themselves.

    Parameters
    ----------
    key : str
        Dotted manifest key of the dataset.
    data_root : str or Path, optional
        Reference-data tree to resolve against. Defaults to the tree PROTEUS
        resolves from the environment.

    Returns
    -------
    Path
        Directory the dataset's files are placed in.

    Raises
    ------
    RuntimeError
        fwl-io resolved a directory without a version segment, which would put
        the files one level above where every reader looks for them.
    """
    fetcher = _fetcher(key, data_root=data_root)
    if getattr(fetcher, 'version_dir', None) is None:
        raise RuntimeError(
            f'fwl-io resolved an unversioned directory {fetcher.target_dir} for dataset '
            f'{key!r}; the files are expected under an r<record-id> version directory.'
        )
    return fetcher.target_dir


def missing_files(key: str, data_root: str | Path | None = None) -> list[str]:
    """Return the registry files of a dataset that are absent from its version directory.

    Parameters
    ----------
    key : str
        Dotted manifest key of the dataset.
    data_root : str or Path, optional
        Reference-data tree to resolve against. Defaults to the tree PROTEUS
        resolves from the environment.

    Returns
    -------
    list of str
        Sorted names of the missing files; empty when every file is present. Presence
        only: the contents are checked when fwl-io fetches the files.

    Raises
    ------
    ValueError
        The dataset is an archive (``extract``): its registry names the archive, which
        fwl-io removes after unpacking, so file presence says nothing about it.
    """
    fetcher = _fetcher(key, data_root=data_root)
    if fetcher.extract is not None:
        raise ValueError(
            f'missing_files cannot check {key!r}: it is a {fetcher.extract} archive dataset, '
            'whose registry names the archive that is removed after unpacking'
        )
    return sorted(n for n in fetcher.registry if not (fetcher.target_dir / n).is_file())


def fetch_dataset(key: str, data_root: str | Path | None = None) -> list[Path]:
    """Fetch one declared dataset, verifying every file against the registry.

    The fetch is idempotent: files already present with a matching checksum are
    left alone, so calling this on a populated tree costs no download.

    Parameters
    ----------
    key : str
        Dotted manifest key of the dataset.
    data_root : str or Path, optional
        Reference-data tree to fetch into. Defaults to the tree PROTEUS resolves
        from the environment.

    Returns
    -------
    list of Path
        The verified files of the dataset.
    """
    return _fetcher(key, data_root=data_root).fetch_all()


def fetch_dataset_file(key: str, name: str, data_root: str | Path | None = None) -> Path:
    """Fetch one file of a declared dataset, verifying it against the registry.

    Datasets that hold many independent files (one observed spectrum per star)
    can be fetched file by file so a reader downloads only what it needs. The
    fetch is idempotent: a file already present with a matching checksum is left
    alone.

    Parameters
    ----------
    key : str
        Dotted manifest key of the dataset.
    name : str
        File name as listed in the dataset registry.
    data_root : str or Path, optional
        Reference-data tree to fetch into. Defaults to the tree PROTEUS resolves
        from the environment.

    Returns
    -------
    Path
        The verified file.

    Raises
    ------
    KeyError
        ``name`` is not in the dataset registry.
    """
    return _fetcher(key, data_root=data_root).fetch(name)
