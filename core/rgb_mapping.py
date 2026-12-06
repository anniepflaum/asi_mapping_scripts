"""Common-grid RGB sampling with native ownership and coverage retained."""
import numpy as np
from scipy.spatial import cKDTree

CHANNELS = ("red", "green", "blue")


def project_red(skymaps, apex):
    """Copy geometry; preserve ownership at 180 km while mapping to 110 km."""
    result = {}
    for site, sm in skymaps.items():
        mapped = dict(sm)
        lat, lon = np.full_like(sm['lat'], np.nan), np.full_like(sm['lon'], np.nan)
        finite = np.isfinite(sm['lat']) & np.isfinite(sm['lon'])
        lat[finite], lon[finite], _ = apex.map_to_height(
            sm['lat'][finite], sm['lon'][finite], 180., 110.)
        mapped.update(lat=lat, lon=lon, map_alt_km=110.)
        result[site] = mapped
    return result


def build_rgb_lookup(geometry, bounds, max_dim=900):
    """Fixed grid and nearest native samples; never search past a masked pixel."""
    west, east, south, north = bounds
    cosine = np.cos(np.deg2rad((south + north) / 2))
    width, height = (east-west)*cosine, north-south
    nx = max(2, int(max_dim * width / max(width, height)))
    ny = max(2, int(max_dim * height / max(width, height)))
    # Cell centers: extent is the outer edge of the rendered raster.
    lon, lat = np.meshgrid(west+(np.arange(nx)+.5)*(east-west)/nx,
                          south+(np.arange(ny)+.5)*(north-south)/ny)
    query = np.column_stack((lon.ravel()*cosine, lat.ravel()))
    lookup = {}
    for color in CHANNELS:
        lookup[color] = {}
        for site, sm in geometry[color].items():
            x, y = sm['lon']*cosine, sm['lat']
            finite = np.isfinite(x) & np.isfinite(y)
            flat = np.flatnonzero(finite)
            if not flat.size:
                continue
            radius = np.zeros(x.shape)
            for axis in (0, 1):
                left, right = [slice(None)]*2, [slice(None)]*2
                left[axis], right[axis] = slice(None, -1), slice(1, None)
                left, right = tuple(left), tuple(right)
                distance = np.hypot(x[right]-x[left], y[right]-y[left])
                distance = np.where(np.isfinite(distance), distance, 0.)
                radius[left] = np.maximum(radius[left], distance)
                radius[right] = np.maximum(radius[right], distance)
            distance, index = cKDTree(np.column_stack((x.ravel()[flat], y.ravel()[flat]))).query(query)
            pixel = flat[index]
            valid = ~np.asarray(sm['mask'], dtype=bool).copy()
            for mask in sm.get('extra_masks', {}).values():
                valid &= ~mask
            covered = valid.ravel()[pixel] & (distance <= radius.ravel()[pixel]/np.sqrt(2))
            lookup[color][site] = (pixel, covered, distance)
    return lon, lat, lookup


def sample_rgb(images, grid):
    """Return Rayleigh triplets; each channel may belong to a different site."""
    lon, lat, lookup = grid
    rgb = np.full((*lat.shape, 3), np.nan)
    for channel, color in enumerate(CHANNELS):
        values = np.full(lat.size, np.nan)
        best = np.full(lat.size, np.inf)
        for site, (pixel, covered, distance) in lookup[color].items():
            if site not in images[color]:
                continue
            samples = images[color][site].ravel()[pixel]
            take = covered & (distance < best)
            values[take], best[take] = samples[take], distance[take]
        rgb[..., channel] = values.reshape(lat.shape)
    return rgb


def display_rgba(rgb, limits, scale):
    """Keep finite zero/negative measurements valid, clipping only for display."""
    rgba = np.zeros((*rgb.shape[:2], 4))
    rgba[..., 3] = np.all(np.isfinite(rgb), axis=-1)
    for index, color in enumerate(CHANNELS):
        low, high = limits[color]
        if low is None or high is None:
            continue
        values = np.nan_to_num(rgb[..., index], nan=low)
        if scale == 'log':
            low = max(low, np.finfo(float).tiny)
            high = max(high, low * (1 + 1e-6))
            values = (np.log(np.maximum(values, low))-np.log(low))/(np.log(high)-np.log(low))
        else:
            values = (values-low)/max(high-low, 1e-12)
        rgba[..., index] = np.clip(values, 0, 1)
    return rgba
