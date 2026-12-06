import datetime as dt

import h5py
import numpy as np
import pytest

from ipps_brightness_series import InversionIPPSampler, compute_receiver_ipp_samples


@pytest.mark.parametrize('color,dataset,value', [('Q','q_mW_m2',2.),('E0','e0_eV',1500.)])
def test_ipp_inversion_samples_and_coverage(tmp_path, color, dataset, value):
    path = tmp_path / 'inversion.h5'
    with h5py.File(path,'w') as h:
        h.attrs['common_mapping_altitude_km'] = 110.
        h.attrs['step_seconds'] = 1.
        h['gridlon'],h['gridlat'] = np.meshgrid(np.linspace(-150,-140,5),np.linspace(65,70,5))
        h['time_iso'] = np.array(['2026-02-10T10:24:00','2026-02-10T10:24:01','2026-02-10T10:24:04'],dtype='S')
        h['completed'] = [True,False,True]
        h[f'combined/{dataset}'] = np.full((3,5,5),value)
    sampler = InversionIPPSampler(path,color)
    sampler.select_time(dt.datetime(2026,2,10,10,24))
    assert sampler.sample(67.,-145.)['brightness'] == value
    assert sampler.sample(80.,-145.) is None
    cached = sampler.frame
    sampler.select_time(dt.datetime(2026,2,10,10,24,0,100000))
    assert sampler.frame is cached
    receiver = [{'acronym':'TEST', 'lat':67., 'lon':-145., 'alt_m':0}]
    sample = compute_receiver_ipp_samples(receiver,[67.,-145.,200.],{}, {},110.,sampler)[0]
    assert sample['brightness'] == value
    assert compute_receiver_ipp_samples(receiver,[67.,-145.,100.],{}, {},110.,sampler)[0]['brightness'] is None
    for seconds in (-1,1,2,5):
        sampler.select_time(dt.datetime(2026,2,10,10,24)+dt.timedelta(seconds=seconds))
        assert sampler.sample(67.,-145.) is None


def test_apex_maps_grid_without_changing_product_values(tmp_path):
    from core.magnetic import get_mission_apex

    path = tmp_path / 'mapped.h5'
    lon, lat = np.meshgrid(np.linspace(-148, -144, 6), np.linspace(65, 69, 6))
    values = np.arange(36, dtype=float).reshape(6, 6) + 1
    with h5py.File(path, 'w') as h:
        h.attrs['common_mapping_altitude_km'] = 110.
        h.attrs['step_seconds'] = 1.
        h['gridlat'], h['gridlon'] = lat, lon
        h['time_iso'] = np.array(['2026-02-10T10:24:00'], dtype='S')
        h['combined/q_mW_m2'] = values[None]
    original = InversionIPPSampler(path, 'Q')
    mapped = InversionIPPSampler(path, 'Q', 180.)
    expected_lat, expected_lon, _ = get_mission_apex('20260210').map_to_height(lat.ravel(), lon.ravel(), 110., 180.)
    np.testing.assert_allclose(mapped.sampler['tree'].data,
                               np.column_stack((expected_lon * mapped.sampler['cos_lat'], expected_lat)))
    assert not np.allclose(original.sampler['tree'].data, mapped.sampler['tree'].data)
    assert mapped.source_altitude == 110. and mapped.altitude == 180.
    assert mapped.apex_remapped and not original.apex_remapped
    mapped.select_time(dt.datetime(2026, 2, 10, 10, 24))
    np.testing.assert_array_equal(mapped.frame, values)
