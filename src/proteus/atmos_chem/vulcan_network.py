"""Chemical network files of VULCAN: the file each option selects and the file behind a stored result.

VULCAN writes the path of its network file into each result, ``data/<time>_chem.nc``. The
results of one run folder come from one network, so that a difference between two times is
never a difference between two networks.
"""

from __future__ import annotations

import os
from collections.abc import Collection, Iterable
from typing import TYPE_CHECKING

from proteus.utils import archive
from proteus.utils.helper import format_subyear_time

if TYPE_CHECKING:
    from proteus.config import Config

CHEM_SUFFIX = '_chem.nc'

# (atmos_chem.vulcan.network, atmos_chem.photo_on) -> file in the thermo folder of VULCAN
NETWORK_FILES = {
    ('CHO', True): 'CHO_photo_network.txt',
    ('CHO', False): 'CHO_thermo_network.txt',
    ('NCHO', True): 'NCHO_photo_network.txt',
    ('NCHO', False): 'NCHO_thermo_network.txt',
    ('SNCHO', True): 'SNCHO_photo_network_2025.txt',
    ('SNCHO_2024', True): 'SNCHO_photo_network.txt',
}

# A result without a network record comes from a PROTEUS version with this sulfur network
UNRECORDED_NETWORK = NETWORK_FILES['SNCHO_2024', True]


def stored_networks(data_dir: str, skip: Collection[str] = ()) -> dict[str, str | None]:
    """Network file of each VULCAN result in a data folder and in its archive.

    Parameters
    ----------
    data_dir : str
        The ``data`` folder of a run. Nothing is written or unpacked there.
    skip : collection of str
        Names of result files to leave out. They are not opened, so they can be damaged.

    Returns
    -------
    dict
        Name of the network file, or None for a result without a record, keyed by the name
        of the result file and sorted by it. A loose result comes before its archived copy.
    """
    import netCDF4 as nc

    def network_of(name: str, memory: bytes | None = None) -> str | None:
        with nc.Dataset(os.path.join(data_dir, name), memory=memory) as ds:
            return os.path.basename(getattr(ds, 'network', '')) or None

    loose, archived = (
        {n for n in names if n.endswith(CHEM_SUFFIX) and n not in skip}
        for names in (
            os.listdir(data_dir) if os.path.isdir(data_dir) else [],
            archive.member_names(data_dir),
        )
    )
    found = {name: network_of(name) for name in loose}
    for name, content in archive.read_members(data_dir, archived - loose):
        found[name] = network_of(name, content)
    return dict(sorted(found.items()))


def _how_to_continue(networks: set[str]) -> str:
    """Sentence on the options that select the one file in `networks`, where there are any."""
    if len(networks) > 1:
        return f'The stored results come from {len(networks)} networks.'
    options = {file: key for key, file in NETWORK_FILES.items()}.get(next(iter(networks)))
    if options is None:
        return 'No option selects that file.'
    network, photo_on = options
    return (
        f"To continue with it, set atmos_chem.vulcan.network = '{network}' and "
        f'atmos_chem.photo_on = {str(photo_on).lower()}.'
    )


def check_stored_networks(
    config: Config, data_dir: str, replaced: Iterable[float] = ()
) -> None:
    """Stop when a stored VULCAN result comes from another network than the config selects.

    Parameters
    ----------
    config : Config
        Configuration with `atmos_chem.vulcan.network` and `atmos_chem.photo_on`.
    data_dir : str
        The ``data`` folder of the run.
    replaced : iterable of float
        Times [yr] at which the caller computes the chemistry again; the stored results at
        these times are not checked, since the new ones overwrite them.

    Raises
    ------
    ValueError
        Naming the first such result, its network file, the option that selects it when all
        kept results have that file, and how to go on with the network of the config.
    """
    selected = NETWORK_FILES[config.atmos_chem.vulcan.network, config.atmos_chem.photo_on]
    overwritten = {format_subyear_time(t) + CHEM_SUFFIX for t in replaced}
    records = stored_networks(data_dir, skip=overwritten)
    networks = {name: record or UNRECORDED_NETWORK for name, record in records.items()}
    other = [name for name, network in networks.items() if network != selected]
    if not other:
        return

    path = os.path.join(data_dir, other[0])
    recorded = records[other[0]] is not None
    origin = 'was made with' if recorded else 'names no network, so it counts as a result of'
    unpack = '' if os.path.isfile(path) else 'unpack them with `proteus extract-archives` and '
    raise ValueError(
        f'{path} {origin} the VULCAN network {networks[other[0]]}, but the config selects '
        f'{selected}, and one run folder holds the results of one network. '
        f'{_how_to_continue(set(networks.values()))} To use {selected}, compute the '
        f'{len(other)} {CHEM_SUFFIX} file(s) of other networks again with `proteus offchem`, '
        f'or {unpack}move them out of the data folder.'
    )
