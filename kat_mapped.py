#!/usr/bin/env python3
"""Export merged, calibrated ASI maps on a regular geographic grid to HDF5."""

import argparse
import datetime as dt
import json
import os
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial import cKDTree
import h5py

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from core.constants import FRAME_INTERVAL_SECONDS_GREEN, FRAME_INTERVAL_SECONDS_RED
from core.calibration import calibrate_image_cached, calibration_metadata, exposure_time_s
from core.masks import build_overlap_masks
from core.missions import mission_output_dir
from core.paths import IMAGE_DIR
from core.series_utils import format_time_arg, load_tiff_frame_with_metadata, print_progress
from core.skymaps import load_skymaps
from core.time_utils import parse_date_and_time, sanitize_time_for_filename
from core.tiff_utils import build_tiff_metadata, get_site_tiff_candidates
from core.traj_utils import mapped_apex_height


SITES = ("ARV", "VEE", "BVR")
DEFAULT_DATE = "20260210"
DEFAULT_START = "100000"
DEFAULT_END = "104500"
DEFAULT_STEP_S = 2.0
SITE_CODES = {site: idx + 1 for idx, site in enumerate(SITES)}
FILL_VALUE = np.float32(np.nan)


def parse_args():
    ap = argparse.ArgumentParser(
        description=(
            "Build one merged geographic GNEISS ASI map file from the selected channel TIFF "
            "chunks, with UTC timestamps and matching latitude/longitude matrices."
        )
    )
    ap.add_argument("--date", default=DEFAULT_DATE, help="Image date as YYYYMMDD")
    ap.add_argument("--start", default=DEFAULT_START, help="Start time HHMMSS(.fraction)")
    ap.add_argument("--end", default=DEFAULT_END, help="End time HHMMSS(.fraction)")
    ap.add_argument("--step", type=float, default=DEFAULT_STEP_S, help="Output cadence in seconds")
    ap.add_argument("--color", choices=("green", "red", "blue"), default="green", help="ASI color channel")
    ap.add_argument("--grid-spacing-km", type=float, default=None, help="Geographic grid spacing at its center latitude; default: finest retained native pixel spacing")
    ap.add_argument("--workers", type=int, default=4, help="Timestamp worker processes (default: 4); 1 for serial execution")
    ap.add_argument("--input-dir", type=Path, default=None, help="Input image root; default: ASI_IMAGE_ROOT/<color> with site subfolders")
    ap.add_argument("--output", type=Path, default=None, help="Output HDF5 path")
    ap.add_argument(
        "--bounds",
        nargs=4,
        type=float,
        metavar=("LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX"),
        default=None,
        help="Geographic output grid bounds. Default derives from valid mapped ASI pixels.",
    )
    ap.add_argument("--overwrite", action="store_false", help="Replace an existing output file")
    args = ap.parse_args()
    if args.grid_spacing_km is not None and (not np.isfinite(args.grid_spacing_km) or args.grid_spacing_km <= 0):
        ap.error("--grid-spacing-km must be finite and positive")
    if args.workers < 1:
        ap.error("--workers must be >= 1")
    if args.bounds is not None:
        lo, hi, bottom, top = args.bounds
        if not np.all(np.isfinite(args.bounds)) or lo >= hi or bottom >= top:
            ap.error("--bounds must be finite and increasing")
    return args


def build_times(date, start, end, step_s):
    if not np.isfinite(step_s) or step_s < 1e-6:
        raise ValueError("--step must be finite and at least one microsecond")
    start_dt = parse_date_and_time(date, start)
    end_dt = parse_date_and_time(date, end)
    if end_dt < start_dt:
        raise ValueError("--end must be at or after --start")

    times = []
    current = start_dt
    step = dt.timedelta(seconds=step_s)
    while current <= end_dt + dt.timedelta(microseconds=1):
        times.append(current)
        current += step
    return times


def default_output_path(args):
    start_token = sanitize_time_for_filename(args.start)
    end_token = sanitize_time_for_filename(args.end)
    step_token = f"{args.step:g}".replace(".", "p")
    name = f"GNEISS_KAT_merged_{args.color}_{start_token}_{end_token}_step{step_token}s.h5"
    return mission_output_dir("GNEISS", color=args.color, date=args.date) / name


def site_search_dirs(input_root, site):
    if input_root is None:
        return None
    site_dir = input_root / site
    if site_dir.exists():
        return [str(site_dir)]
    return [str(input_root)]


def load_site_tiffs(input_root, date, color):
    tiffs = {}
    for site in SITES:
        candidates = get_site_tiff_candidates(
            site,
            date,
            color,
            override_dirs=site_search_dirs(input_root, site),
            mission="GNEISS",
        )
        metadata = build_tiff_metadata(candidates, frame_interval(color))
        if not metadata:
            search_root = input_root if input_root is not None else IMAGE_DIR / color / site
            raise FileNotFoundError(f"No TIFFs found for {site} in {search_root}")
        first_path = metadata[0]["path"]
        with tifffile.TiffFile(first_path) as tif:
            shape = tif.pages[0].shape
            dtype = tif.pages[0].dtype
        tiffs[site] = {
            "paths": [meta["path"] for meta in metadata],
            "metadata": metadata,
            "n_pages": sum(int(meta["n_frames"]) for meta in metadata),
            "shape": shape,
            "dtype": str(dtype),
        }
    return tiffs


def valid_site_mask(skymap):
    valid = ~np.asarray(skymap["mask"], dtype=bool)
    valid &= np.isfinite(skymap["lat"]) & np.isfinite(skymap["lon"])
    for mask in skymap.get("extra_masks", {}).values():
        valid &= ~np.asarray(mask, dtype=bool)
    return valid


def derive_bounds(skymaps, valid_masks):
    lats = []
    lons = []
    for site in SITES:
        valid = valid_masks[site]
        lats.append(np.asarray(skymaps[site]["lat"])[valid])
        lons.append(np.asarray(skymaps[site]["lon"])[valid])
    lat_values = np.concatenate(lats)
    lon_values = np.concatenate(lons)
    return (
        float(np.nanmin(lon_values)),
        float(np.nanmax(lon_values)),
        float(np.nanmin(lat_values)),
        float(np.nanmax(lat_values)),
    )


UTC_UNITS = "seconds since 1970-01-01 00:00:00 +00:00"


def utc_seconds(time):
    if time.tzinfo is None:
        time = time.replace(tzinfo=dt.timezone.utc)
    return time.timestamp()


def frame_interval(color):
    return {"green": FRAME_INTERVAL_SECONDS_GREEN, "red": FRAME_INTERVAL_SECONDS_RED, "blue": 0.90178}[color]


def masked_site_frame(tiffs, site, valid_masks, sample_dt, skymaps, color, cache):
    frame, frame_info = load_tiff_frame_with_metadata(
        site, tiffs[site]["metadata"], sample_dt, frame_interval=frame_interval(color)
    )
    calibrated, background = calibrate_image_cached(
        site, frame, skymaps[site]["mask"], color, frame_info["frame_time"], cache,
        elevation=skymaps[site]["elev"],
    )
    masked = np.full(frame.shape, FILL_VALUE, dtype=np.float32)
    valid = valid_masks[site] & np.isfinite(calibrated)
    masked[valid] = calibrated[valid]
    return masked, frame_info["frame_time"], background["center"]


def initialize_worker(tiffs, valid_masks, skymaps, color):
    global _worker_state
    _worker_state = (tiffs, valid_masks, skymaps, color, {})


def process_timestamp(job):
    index, sample_dt = job
    tiffs, valid_masks, skymaps, color, cache = _worker_state
    try:
        results = [masked_site_frame(tiffs, site, valid_masks, sample_dt, skymaps, color, cache) for site in SITES]
    except Exception as exc:
        raise RuntimeError(f"Timestamp {sample_dt.isoformat()} UTC failed: {exc}") from exc
    return index, np.stack([r[0] for r in results]), [r[1] for r in results], [r[2] for r in results]


def iter_timestamp_frames(times, tiffs, valid_masks, skymaps, color, workers):
    """Bound pending images; only the parent process writes HDF5."""
    workers = min(workers, len(times))
    state = (tiffs, valid_masks, skymaps, color)
    if workers == 1:
        initialize_worker(*state)
        for job in enumerate(times):
            yield process_timestamp(job)
        return
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    previous = {key: os.environ.get(key) for key in names}
    try:
        for key in names:
            os.environ[key] = "1"
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize_worker, initargs=state) as pool:
            jobs = iter(enumerate(times))
            pending = {pool.submit(process_timestamp, job) for job in [next(jobs) for _ in range(workers)]}
            try:
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        yield future.result()
                        job = next(jobs, None)
                        if job is not None:
                            pending.add(pool.submit(process_timestamp, job))
            finally:
                for future in pending:
                    future.cancel()
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def build_merged_grid(skymaps, valid_masks, bounds, spacing_km=None):
    """Build a geographic grid and fixed nearest-native-pixel lookup.

    Query all finite native coordinates, including masked pixels, so masked
    regions cannot be filled by reaching into a different part of a camera.
    Limit each match to the local pixel diagonal to avoid extrapolating edges.
    """
    lon_min, lon_max, lat_min, lat_max = bounds
    cos_lat = np.cos(np.deg2rad((lat_min + lat_max) / 2))
    native = {}
    finest = np.inf
    for site in SITES:
        lat, lon = np.asarray(skymaps[site]["lat"]), np.asarray(skymaps[site]["lon"])
        x, y = lon * 111.32 * cos_lat, lat * 111.32
        finite = np.isfinite(x) & np.isfinite(y)
        radius = np.zeros(lat.shape)
        for axis in (0, 1):
            left, right = [slice(None)] * 2, [slice(None)] * 2
            left[axis], right[axis] = slice(None, -1), slice(1, None)
            left, right = tuple(left), tuple(right)
            distance = np.hypot(x[right] - x[left], y[right] - y[left])
            retained = valid_masks[site][left] & valid_masks[site][right] & np.isfinite(distance) & (distance > 1e-6)
            if np.any(retained):
                finest = min(finest, float(np.min(distance[retained])))
            distance = np.where(np.isfinite(distance), distance, 0.)
            radius[left] = np.maximum(radius[left], distance)
            radius[right] = np.maximum(radius[right], distance)
        native[site] = (x, y, finite, radius / np.sqrt(2))
    if spacing_km is None:
        spacing_km = finest
    if not np.isfinite(spacing_km) or spacing_km <= 0:
        raise ValueError("Unable to determine a valid grid spacing")
    nx = max(2, int(np.ceil((lon_max - lon_min) * 111.32 * cos_lat / spacing_km)) + 1)
    ny = max(2, int(np.ceil((lat_max - lat_min) * 111.32 / spacing_km)) + 1)
    lon, lat = np.meshgrid(np.linspace(lon_min, lon_max, nx), np.linspace(lat_min, lat_max, ny))
    coords = np.column_stack((lon.ravel() * 111.32 * cos_lat, lat.ravel() * 111.32))
    owner = np.full(coords.shape[0], -1, dtype=np.int8)
    source_pixel = np.zeros(coords.shape[0], dtype=np.int64)
    best_distance = np.full(coords.shape[0], np.inf)
    for site_index, site in enumerate(SITES):
        x, y, finite, radius = native[site]
        flat = np.flatnonzero(finite)
        tree = cKDTree(np.column_stack((x.ravel()[flat], y.ravel()[flat])))
        # Bound temporary query arrays for full-resolution grids.
        for start in range(0, len(coords), 250000):
            stop = min(start + 250000, len(coords))
            distance, indices = tree.query(coords[start:stop])
            pixels = flat[indices]
            take = (valid_masks[site].ravel()[pixels] & (distance <= radius.ravel()[pixels])
                    & (distance < best_distance[start:stop]))
            selected = np.flatnonzero(take) + start
            owner[selected] = site_index
            source_pixel[selected] = pixels[take]
            best_distance[selected] = distance[take]
    return lat, lon, owner, source_pixel, spacing_km


def merge_timestamp(images, grid):
    lat, _lon, owner, source_pixel, _spacing = grid
    merged = np.full(owner.shape, np.nan, dtype=np.float32)
    for site_index in range(len(SITES)):
        selected = owner == site_index
        merged[selected] = images[site_index].ravel()[source_pixel[selected]]
    return merged.reshape(lat.shape)


def write_hdf5(path, args, times, skymaps, valid_masks, tiffs, bounds):
    if path.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {path} (use --overwrite to replace it)")
    grid = build_merged_grid(skymaps, valid_masks, bounds, args.grid_spacing_km)
    lat, lon, _owner, _pixels, spacing = grid
    ny, nx = lat.shape
    print(f"Merged geographic grid: {ny} x {nx}; nominal spacing {spacing:g} km")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w" if args.overwrite else "x") as h5:
        h5.attrs.update(format="gneiss_kat_merged_map", schema_version="4.0", mission="GNEISS",
                        color=args.color, map_alt_km=float(mapped_apex_height(args.color)),
                        timezone="UTC", grid_spacing_km=spacing,
                        spatial_layout="regular_geographic_grid", processing_complete=0,
                        resampling="nearest native pixel; fixed overlap masks; no temporal interpolation",
                        calibration_json=json.dumps(calibration_metadata(SITES, args.color), sort_keys=True),
                        bounds=json.dumps(list(bounds)),
                        source_tiffs=json.dumps({site: [str(p) for p in tiffs[site]["paths"]] for site in SITES}),
                        cadence_seconds=float(args.step))
        time_var = h5.create_dataset("time", data=[utc_seconds(t) for t in times])
        time_var.attrs.update(units=UTC_UNITS, timezone="UTC", standard_name="time")
        options = dict(compression="gzip", compression_opts=4, shuffle=True)
        for name, values, units in (("lat", lat, "degrees_north"), ("lon", lon, "degrees_east")):
            var = h5.create_dataset(name, data=values, **options)
            var.attrs.update(units=units, dimensions="y,x")
        brightness = h5.create_dataset("brightness", shape=(len(times), ny, nx), dtype="f4",
                                       chunks=(1, min(ny, 256), min(nx, 256)), fillvalue=np.nan, **options)
        brightness.attrs.update(units="Rayleighs", dimensions="time,y,x", coordinates="time lat lon")
        for completed, (index, images, _source_times, _backgrounds) in enumerate(
            iter_timestamp_frames(times, tiffs, valid_masks, skymaps, args.color, args.workers), start=1
        ):
            brightness[index] = merge_timestamp(images, grid)
            print_progress(completed, len(times), format_time_arg(times[index]))
        h5.attrs["processing_complete"] = 1


def main():
    args = parse_args()
    input_root = args.input_dir
    output_path = args.output or default_output_path(args)
    if output_path.suffix.lower() not in {".h5", ".hdf5"}:
        output_path = output_path.with_suffix(".h5")
    times = build_times(args.date, args.start, args.end, args.step)
    tiffs = load_site_tiffs(input_root, args.date, args.color)

    skymaps = load_skymaps(set(SITES), color=args.color, mission="GNEISS")
    build_overlap_masks(skymaps)
    valid_masks = {site: valid_site_mask(skymaps[site]) for site in SITES}
    bounds = tuple(args.bounds) if args.bounds is not None else derive_bounds(skymaps, valid_masks)
    y_size, x_size = tiffs[SITES[0]]["shape"]

    print(f"Processing timestamps with {min(args.workers, len(times))} worker(s)")
    print(f"Writing KAT ASI mapped image HDF5 to {output_path}")
    print(f"Native grids: {len(SITES)} sites x {y_size} y x {x_size} x, {len(times)} timestamps")
    write_hdf5(output_path, args, times, skymaps, valid_masks, tiffs, bounds)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
