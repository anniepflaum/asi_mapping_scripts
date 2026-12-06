import numpy as np
import pytest
from core.rgb_mapping import project_red, build_rgb_lookup, sample_rgb, display_rgba
import map_asi_archive as maps


def geometry(mask=False):
    lon, lat = np.meshgrid(np.arange(3, dtype=float), np.arange(3, dtype=float)+65)
    return dict(lon=lon, lat=lat, mask=np.full((3, 3), mask), extra_masks={})


def test_red_apex_and_preserved_ownership():
    sm = geometry()
    sm['extra_masks']['BVR'] = np.eye(3, dtype=bool)
    class Apex:
        def map_to_height(self, lat, lon, source, target):
            assert (source, target) == (180, 110)
            return lat-.2, lon+.1, np.zeros_like(lat)
    result = project_red({'VEE': sm}, Apex())['VEE']
    np.testing.assert_allclose(result['lat'], sm['lat']-.2)
    np.testing.assert_array_equal(result['extra_masks']['BVR'], sm['extra_masks']['BVR'])
    assert sm['lat'][0, 0] == 65


def test_independent_sites_missing_channel_and_zero():
    geo = {'red': {'VEE': geometry()}, 'green': {'BVR': geometry()}, 'blue': {'BVR': geometry()}}
    grid = build_rgb_lookup(geo, (-.5, 2.5, 64.5, 67.5), max_dim=12)
    images = {'red': {'VEE': np.full((3, 3), 3.)}, 'green': {'BVR': np.full((3, 3), 2.)},
              'blue': {'BVR': np.zeros((3, 3))}}
    rgb = sample_rgb(images, grid)
    finite = np.all(np.isfinite(rgb), axis=-1)
    assert finite.any()
    np.testing.assert_array_equal(rgb[finite][0], [3, 2, 0])
    rgba = display_rgba(rgb, {c:(.1, 4) for c in geo}, 'log')
    assert np.all(rgba[..., 3][finite] == 1)
    images['blue'] = {}
    rgb = sample_rgb(images, grid)
    assert np.isfinite(rgb[..., 0]).any()
    assert not display_rgba(rgb, {c:(0, 4) for c in geo}, 'linear')[..., 3].any()


def test_masked_hole_not_filled_and_no_extrapolation():
    sm = geometry()
    sm['extra_masks']['other'] = np.zeros((3, 3), dtype=bool)
    sm['extra_masks']['other'][1, 1] = True
    geo = {c:{'VEE':sm} for c in ('red','green','blue')}
    grid = build_rgb_lookup(geo, (-2, 4, 63, 69), max_dim=60)
    rgb = sample_rgb({c:{'VEE':np.ones((3,3))} for c in geo}, grid)
    lon, lat, _ = grid
    hole = (abs(lon-1)<.2)&(abs(lat-66)<.2)
    assert hole.any()
    assert np.isnan(rgb[hole]).all()
    assert np.isnan(rgb[lat<64]).all()


@pytest.mark.parametrize('alias', ['rgb','rbg','RGB'])
def test_cli_alias_dispatch(monkeypatch, alias):
    monkeypatch.setattr(maps, 'render_rgb_map', lambda args, date, apex: args.color)
    assert maps.main(['--time','102400','--color',alias,'--sites','VEE','BVR']) == 'rgb'


def test_rgb_entry_real_renderer(tmp_path, monkeypatch):
    lon, lat = np.meshgrid(np.linspace(-148, -147, 3), np.linspace(65, 66, 3))
    lookup = {c:{'VEE':(np.arange(9), np.ones(9, dtype=bool), np.zeros(9))}
              for c in ('red','green','blue')}
    monkeypatch.setattr(maps, 'cached_rgb_grid', lambda *a:(lon,lat,lookup))
    monkeypatch.setattr(maps, 'cached_skymaps', lambda *a:{})
    monkeypatch.setattr(maps, 'get_site_tiff_candidates', lambda *a, **kw:[])
    monkeypatch.setattr(maps, 'load_best_frame_from_tiffs', lambda *a, **kw:(np.arange(9.).reshape(3,3),None))
    monkeypatch.setattr(maps, 'calibrate_image_for_map', lambda site, raw, *a:(raw,None))
    output = tmp_path/'rgb.png'
    maps.main(['--color','rbg','--time','102400','--sites','VEE','--no-shared-norm',
               '--hide-traj','--bounds','-148','-147','65','66','--output',str(output)])
    assert output.stat().st_size > 1000


def test_series_alias_and_forwarding(monkeypatch):
    import sys
    import map_asi_archive_series as series
    captured = {}
    class Done(Exception):
        pass
    def stop(args):
        captured['color'] = args.color
        captured['argv'] = series.build_map_args(args, '102400')
        raise Done
    monkeypatch.setattr(series, 'series_output_dir', stop)
    monkeypatch.setattr(sys, 'argv', ['series', '--color','rbg','--start','102400','--end','102401'])
    with pytest.raises(Done):
        series.main()
    assert captured['color'] == 'rgb'
    assert captured['argv'][captured['argv'].index('--color')+1] == 'rgb'
