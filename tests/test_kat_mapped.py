import datetime as dt
import numpy as np
import pytest
import kat_mapped as kat


def test_utc_seconds_respects_timezone():
    utc = dt.datetime(2026,2,10,10,24)
    local = dt.datetime(2026,2,10,5,24,tzinfo=dt.timezone(dt.timedelta(hours=-5)))
    assert kat.utc_seconds(utc) == kat.utc_seconds(local)


@pytest.mark.parametrize('step', [0, -1, float('nan'), float('inf'), 1e-8])
def test_invalid_steps_cannot_stall_loop(step):
    with pytest.raises(ValueError):
        kat.build_times('20260210','102400','102401',step)


@pytest.mark.parametrize('color,cadence', [('green',.3),('red',.9),('blue',.90178)])
def test_calibrate_before_applying_display_mask(monkeypatch,color,cadence):
    raw=np.array([[100.,200.],[300.,400.]])
    mask=np.array([[True,False],[True,False]])
    elevation=np.zeros((2,2))
    def load(*args,**kwargs):
        assert kwargs['frame_interval']==cadence
        return raw,{'frame_time':'2026-02-10T10:24:00'}
    def calibrate(site,frame,display_mask,channel,key,cache,**kwargs):
        np.testing.assert_array_equal(frame,raw)
        assert channel==color and kwargs['elevation'] is elevation
        return (frame-50)*2,{'center':50}
    monkeypatch.setattr(kat,'load_tiff_frame_with_metadata',load)
    monkeypatch.setattr(kat,'calibrate_image_cached',calibrate)
    result,_,bg=kat.masked_site_frame({'ARV':{'metadata':[]}},'ARV',{'ARV':mask},dt.datetime(2026,2,10),{'ARV':{'mask':~mask,'elev':elevation}},color,{})
    np.testing.assert_allclose(result,[[100,np.nan],[500,np.nan]],equal_nan=True)
    assert bg==50


def test_merged_grid_preserves_values_masks_and_coordinates():
    lat, lon = np.meshgrid(np.arange(3.), np.arange(3.), indexing='ij')
    maps = {site: {'lat':lat, 'lon':lon} for site in kat.SITES}
    masks = {site:np.zeros((3,3),dtype=bool) for site in kat.SITES}
    masks['ARV'][:,0] = True
    masks['VEE'][:,1] = True
    # Leave the third column uncovered even though finite pixels exist there.
    images = np.stack([np.full((3,3), value,dtype=float) for value in (10,20,30)])
    grid = kat.build_merged_grid(maps,masks,(0,2,0,2),111.32)
    result = kat.merge_timestamp(images,grid)
    np.testing.assert_allclose(grid[0],lat)
    np.testing.assert_allclose(grid[1],lon)
    np.testing.assert_allclose(result[:,0],10)
    np.testing.assert_allclose(result[:,1],20)
    assert np.isnan(result[:,2]).all()
    images[0,1,0] = np.nan
    assert np.isnan(kat.merge_timestamp(images,grid)[1,0])
