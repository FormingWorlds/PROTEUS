"""Tests for `proteus.atmos_chem.vulcan_network`.

VULCAN records its network file in each result. The tests cover the reader of that record,
loose and in the data archive, and the check that a run folder holds the results of one
network: the same file, another file, and a result without a record.
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from proteus.atmos_chem.vulcan_network import (
    NETWORK_FILES,
    check_stored_networks,
    stored_networks,
)
from proteus.utils import archive
from tests.helpers._vulcan_netcdf import vulcan_layers, write_vulcan_netcdf

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

NEW = 'SNCHO_photo_network_2025.txt'
OLD = 'SNCHO_photo_network.txt'


def _config(network='SNCHO', photo_on=True):
    """The two options that select a network file."""
    return SimpleNamespace(
        atmos_chem=SimpleNamespace(vulcan=SimpleNamespace(network=network), photo_on=photo_on)
    )


def _store(data_dir, name, network):
    """Write a VULCAN result called `name` whose record is the path of `network`, or none."""
    data_dir.mkdir(exist_ok=True)
    layers = vulcan_layers()
    x_gas = np.full((len(layers['p']), 2), 0.5)
    record = network and f'/any/install/VULCAN/thermo/{network}'
    write_vulcan_netcdf(str(data_dir / name), layers, ['H2', 'H2O'], x_gas, network=record)


def test_each_sulfur_option_selects_its_own_file():
    """SNCHO is the 2025 file and SNCHO_2024 the older one, both with photochemistry only; no
    file belongs to two options, so a stored file names one option to continue with."""
    assert NETWORK_FILES['SNCHO', True] == NEW
    assert NETWORK_FILES['SNCHO_2024', True] == OLD
    assert not {('SNCHO', False), ('SNCHO_2024', False)} & set(NETWORK_FILES)
    assert len(set(NETWORK_FILES.values())) == len(NETWORK_FILES) == 6


@pytest.mark.parametrize('archived', [False, True], ids=['loose', 'archived'])
@pytest.mark.parametrize(
    'record,config,option',
    [
        (NEW, _config('SNCHO'), None),
        (OLD, _config('SNCHO_2024'), None),
        (None, _config('SNCHO_2024'), None),
        (OLD, _config('SNCHO'), "'SNCHO_2024' and atmos_chem.photo_on = true"),
        (None, _config('SNCHO'), "'SNCHO_2024' and atmos_chem.photo_on = true"),
        (NEW, _config('SNCHO_2024'), "'SNCHO' and atmos_chem.photo_on = true"),
        ('CHO_thermo_network.txt', _config('CHO'), "'CHO' and atmos_chem.photo_on = false"),
    ],
    ids=[
        'same_2025',
        'same_2024',
        'no_record_with_2024',
        'other_2024',
        'no_record_with_2025',
        'other_2025',
        'other_photo_on',
    ],
)
def test_a_result_of_another_network_stops_and_names_the_option(
    tmp_path, record, config, option, archived
):
    """The network of the record passes. Another one stops with the result file, its network and
    the options that continue with it. A result without a record counts as the 2024 file, never
    as the network of the config. The archive of the run is read in place."""
    data = tmp_path / 'data'
    _store(data, '100p000_chem.nc', record)
    (data / '100p000_atm.nc').write_text('not a chemistry result')
    if archived:
        archive.create(str(data))
    before = sorted(p.name for p in data.iterdir())

    assert stored_networks(str(data)) == {'100p000_chem.nc': record}
    if option is None:
        check_stored_networks(config, str(data))
    else:
        with pytest.raises(ValueError, match=re.escape(option)) as err:
            check_stored_networks(config, str(data))
        text = str(err.value)
        assert str(data / '100p000_chem.nc') in text
        assert (record or OLD) in text
        assert ('names no network' in text) is (record is None)
    assert sorted(p.name for p in data.iterdir()) == before


def test_a_file_of_no_option_asks_to_move_the_results(tmp_path):
    """A result made with a network file that no option selects cannot be continued, so the
    error offers only to move the results away and names no option."""
    _store(tmp_path / 'data', '5p000_chem.nc', 'my_network.txt')
    with pytest.raises(ValueError, match='my_network.txt.*No option selects that file') as err:
        check_stored_networks(_config(), str(tmp_path / 'data'))
    assert 'atmos_chem.vulcan.network' not in str(err.value)
    assert 'move the 1 _chem.nc file(s)' in str(err.value)


def test_a_loose_result_counts_before_its_archived_copy(tmp_path):
    """After a new run at the same time, the loose result is the current one and the archive
    still holds the older copy; the reader returns the loose record, and an empty or missing
    data folder gives no result."""
    data = tmp_path / 'data'
    assert stored_networks(str(data)) == {}
    _store(data, '7p000_chem.nc', OLD)
    archive.create(str(data))
    _store(data, '7p000_chem.nc', NEW)

    assert stored_networks(str(data)) == {'7p000_chem.nc': NEW}
    check_stored_networks(_config(), str(data))


def test_the_check_stops_exactly_for_a_kept_result_of_another_network():
    """Over any set of stored results, times computed again and options, the check stops when a
    result that stays comes from another file than the selected one. The option it names then
    passes for that result, so following the message continues the run."""
    hypothesis = pytest.importorskip('hypothesis')
    st = hypothesis.strategies
    times = [1.0, 12.32, 500.0, 1.0e6]
    records = st.sampled_from([*NETWORK_FILES.values(), None, 'my_network.txt'])

    @hypothesis.settings(derandomize=True, deadline=None, max_examples=200)
    @hypothesis.given(
        stored=st.dictionaries(st.sampled_from(times), records),
        replaced=st.sets(st.sampled_from(times)),
        key=st.sampled_from(sorted(NETWORK_FILES)),
    )
    def check(stored, replaced, key):
        names = {1.0: '1p000', 12.32: '12p320', 500.0: '500p000', 1.0e6: '1000000p000'}
        files = {f'{names[t]}_chem.nc': record for t, record in sorted(stored.items())}
        other = [
            f'{names[t]}_chem.nc'
            for t, record in sorted(stored.items())
            if t not in replaced and (record or OLD) != NETWORK_FILES[key]
        ]
        with patch(
            'proteus.atmos_chem.vulcan_network.stored_networks', return_value=files
        ) as reader:
            try:
                check_stored_networks(_config(*key), 'data', replaced)
                message = None
            except ValueError as exc:
                message = str(exc)
            assert (message is not None) is bool(other)
            assert not other or f'move the {len(other)} _chem.nc file(s)' in message
            named = message and re.search(r"network = '(\w+)' and \S+ = (true|false)", message)
            if named:
                first = re.search(r'data/(\S+_chem.nc)', message)[1]
                assert first == other[0]
                reader.return_value = {first: files[first]}
                check_stored_networks(_config(named[1], named[2] == 'true'), 'data')

    check()
