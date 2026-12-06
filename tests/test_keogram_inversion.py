import datetime as dt
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from traj_keogram import inversion_metadata, sample_inversion_series


@pytest.mark.parametrize('color,dataset,value', [('Q','q_mW_m2', 2.), ('E0','e0_eV', 1500.)])
def test_inversion_coverage_completion_and_saved_values(tmp_path, color, dataset, value):
    path = tmp_path / 'inversion.h5'
    with h5py.File(path, 'w') as h:
        h.attrs['common_mapping_altitude_km'] = 110.
        h.attrs['step_seconds'] = 1.
        h['gridlon'], h['gridlat'] = np.meshgrid(np.linspace(-150,-140,5),np.linspace(65,70,5))
        h['time_iso'] = np.array(['2026-02-10T10:24:00Z', '2026-02-10T10:24:01Z', '2026-02-10T10:24:04Z'], dtype='S')
        h['completed'] = [True,False,True]
        h[f'combined/{dataset}'] = np.full((3,5,5),value)
    args = SimpleNamespace(inversion_h5=path, color=color, step=1.)
    traj = {'lats':np.array([67.,80.]),'lons':np.array([-145.,-145.]),'cols':[]}
    info = inversion_metadata(path,color)
    sample_inversion_series(args,[traj],dt.datetime(2026,2,10,10,23,59),dt.datetime(2026,2,10,10,24,5),info)
    data = np.column_stack(traj['cols'])
    np.testing.assert_allclose(data[0], [np.nan,value,np.nan,np.nan,np.nan,value,np.nan],equal_nan=True)
    assert np.isnan(data[1]).all()
    assert args.inversion_frame_indices == [-1,0,-1,-1,-1,2,-1]
