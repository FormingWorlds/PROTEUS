"""Chemical network files of VULCAN: the file each option selects and the file behind a stored result.

VULCAN writes the path of its network file into each result, ``data/<time>_chem.nc``. The
results of one run folder come from one network, so that a difference between two times is
never a difference between two networks.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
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


def stored_networks(data_dir: str) -> dict[str, str | None]:
    """Network file of each VULCAN result in a data folder and in its archive.

    Parameters
    ----------
    data_dir : str
        The ``data`` folder of a run. Nothing is written or unpacked there.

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

    loose = os.listdir(data_dir) if os.path.isdir(data_dir) else []
    found = {name: network_of(name) for name in loose if name.endswith(CHEM_SUFFIX)}
    archived = {n for n in archive.member_names(data_dir) if n.endswith(CHEM_SUFFIX)}
    for name, content in archive.read_members(data_dir, archived - set(found)):
        found[name] = network_of(name, content)
    return dict(sorted(found.items()))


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
        Naming the first such result, its network file and the option that selects it.
    """
    selected = NETWORK_FILES[config.atmos_chem.vulcan.network, config.atmos_chem.photo_on]
    overwritten = {format_subyear_time(t) + CHEM_SUFFIX for t in replaced}
    other = {
        name: record
        for name, record in stored_networks(data_dir).items()
        if name not in overwritten and (record or UNRECORDED_NETWORK) != selected
    }
    if not other:
        return

    name, record = next(iter(other.items()))
    stored = record or UNRECORDED_NETWORK
    origin = 'was made with' if record else 'names no network, so it counts as a result of'
    options = {file: key for key, file in NETWORK_FILES.items()}.get(stored)
    keep = 'No option selects that file.'
    if options:
        keep = (
            f"To continue with it, set atmos_chem.vulcan.network = '{options[0]}' and "
            f'atmos_chem.photo_on = {str(options[1]).lower()}.'
        )
    raise ValueError(
        f'{os.path.join(data_dir, name)} {origin} the VULCAN network {stored}, but the config '
        f'selects {selected}, and one run folder holds the results of one network. {keep} '
        f'To use {selected}, first move the {len(other)} {CHEM_SUFFIX} file(s) of other '
        'networks out of the data folder.'
    )
