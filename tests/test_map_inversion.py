import h5py
import numpy as np
import pytest
import map_asi_archive as maps


@pytest.mark.parametrize('color,product', [('q','q_mW_m2'),('e0','e0_eV')])
def test_map_uses_saved_product_and_altitude(tmp_path, monkeypatch, color, product):
    path=tmp_path/'inversion.h5'
    values=np.arange(25,dtype=float).reshape(5,5)+1
    values[0,0]=np.nan
    with h5py.File(path,'w') as h:
        h.attrs['common_mapping_altitude_km']=120.
        h.attrs['step_seconds']=.9
        h.attrs['site_codes_json']='{"ARV":1,"VEE":2,"BVR":3}'
        h['gridlon'],h['gridlat']=np.meshgrid(np.arange(5)-148,np.arange(5)+65)
        h['owner_site']=np.ones((5,5),dtype=int)
        h['time_iso']=np.array(['2026-02-10T10:24:00'],dtype='S')
        h['completed']=[True]
        h[f'combined/{product}']=values[None]
    captured={}
    def plot(skymaps, imgs, **kwargs):
        captured.update(kwargs)
        np.testing.assert_array_equal(imgs['inversion'],values)
    monkeypatch.setattr(maps,'plot_map',plot)
    output=tmp_path/'map.png'
    argv=['--color',color,'--time','102400','--inversion-h5',str(path),'--no-shared-norm','--output',str(output)]
    assert maps.main(argv)==output
    assert captured['map_alt_km']==120.
    assert 'Rayleigh' not in captured['colorbar_label']
    with pytest.raises(ValueError,match='No completed'):
        maps.main([a if a!='102400' else '102401' for a in argv])
