#!/usr/bin/env python3
"""
map_asi_archive.py

Script for mapping and visualizing all-sky imager (ASI) data from multiple ground sites (ARV, VEE, BVR, PKR).
Processes local multi-page TIFFs for ARV, VEE, BVR, and fetches PKR images from the web.
Selects frames by timestamp, normalizes intensities, overlays rocket trajectories, and saves unified output.


Usage:
    python map_asi_archive.py --time HHMMSS.s --sites ARV BVR VEE PKR

Arguments:
    --rocket         Rocket ID used to select the ASI image date
    --time           Time for the ASI images (format: HHMMSS or HHMMSS.s)
    --sites          List of sites to process (default: all sites)
    --pretty         Use pretty Cartopy plotting (default: fast plotting)
    --vmax           Upper percentile used as vmax for ASI normalization (default: 99)
"""

###############################################################
# --- Standard imports and dependencies ---
###############################################################
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import argparse
import datetime as dt
import functools
import h5py
from pathlib import Path
import time
import matplotlib
import numpy as np

matplotlib.use("Agg")

from core.calibration import BACKGROUND_EDGE_BUFFER_PX, calibrate_image, calibration_factor
from core.masks import build_overlap_masks
from core.magnetic import get_mission_apex
from core.constants import (
    FRAME_INTERVAL_SECONDS_GREEN,
    FRAME_INTERVAL_SECONDS_RED,
    NORMALIZATION_LOWER_PERCENTILE,
    NORMALIZATION_UPPER_PERCENTILE,
)
from core.plot_norm import compute_linear_image_limits, compute_log_image_limits, reference_normalization_time
from core.plotting import plot_map
from core.remote_data import load_pkr_image
from core.skymaps import load_skymaps
from core.missions import default_sites, mission_output_dir, resolve_mission_and_date, validate_color_and_sites
from core.time_utils import (
    parse_date_and_time,
    parse_hhmmss_fractional,
    sanitize_time_for_filename,
)
from core.tiff_utils import get_site_tiff_candidates, load_best_frame_from_tiffs
from core.traj_utils import mapped_apex_height
from e_b_featherplot import (
    EXB_PATHS,
    TG_SECONDS_OF_DAY,
    TRAJECTORY_PATHS,
    load_exb,
    load_trajectory,
    sample_vectors,
    velocity_to_degree_offsets,
    vector_time_window,
)

# Suppress runtime and user warnings
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

_SKYMAP_CACHE = {}
_REFERENCE_NORM_CACHE = {}


from core.missions import output_date_prefix


def map_featherplot_geometry(apex, trajectory, vectors, target_height_km, source="e-b"):
    """Apex-map the trajectory and tails, then draw geographic EN arrows."""
    traj_lat, traj_lon, _ = apex.map_to_height(
        trajectory["latitude_deg"],
        trajectory["longitude_deg"],
        trajectory["altitude_km"],
        target_height_km,
    )
    tail_lat, tail_lon, _ = apex.map_to_height(
        vectors["latitude_deg"],
        vectors["longitude_deg"],
        vectors["altitude_km"],
        target_height_km,
    )
    if source == "delta-b":
        from delta_b_fealtherplot import field_to_degree_offsets
        dlon, dlat = field_to_degree_offsets(
            tail_lat, vectors["east_nT"], vectors["north_nT"],
            scale_m_per_nT=80.0, altitude_km=target_height_km,
        )
    else:
        dlon, dlat = velocity_to_degree_offsets(
            tail_lat, vectors["east_m_s"], vectors["north_m_s"],
            scale_seconds=160.0, altitude_km=target_height_km,
        )
    return {
        "label": "ΔB" if source == "delta-b" else "ExB",
        "trajectory": {
            **trajectory,
            "latitude_deg": np.asarray(traj_lat, dtype=float),
            "longitude_deg": np.asarray(traj_lon, dtype=float),
        },
        "vectors": {
            **vectors,
            "latitude_deg": np.asarray(tail_lat, dtype=float),
            "longitude_deg": np.asarray(tail_lon, dtype=float),
            "dlat": np.asarray(dlat, dtype=float),
            "dlon": np.asarray(dlon, dtype=float),
        },
    }


@functools.lru_cache(maxsize=4)
def cached_featherplot_context(color="green", date="20260210", step_seconds=5.0, map_alt_km=None, source="e-b"):
    """Load GNEISS vectors and place geographic EN arrows on mapped trajectories."""
    if source not in {"e-b", "delta-b"}:
        raise ValueError(f"Unknown featherplot source: {source}")
    if source == "delta-b":
        from delta_b_fealtherplot import DELTA_B_PATHS, load_delta_b, sample_vectors as sample_delta_b
        paths, loader, sampler = DELTA_B_PATHS, load_delta_b, sample_delta_b
    else:
        paths, loader, sampler = EXB_PATHS, load_exb, sample_vectors
    apex = get_mission_apex(date)
    target_height_km = mapped_apex_height(color) if map_alt_km is None else map_alt_km
    context = {}
    for rocket in ("397", "398"):
        trajectory = load_trajectory(TRAJECTORY_PATHS[rocket], rocket)
        flow = loader(paths[rocket], rocket)
        start_s, end_s = vector_time_window(rocket, 100.0, 500.0)
        targets = np.arange(
            np.ceil(start_s / step_seconds),
            np.floor(end_s / step_seconds) + 1,
        ) * step_seconds
        vectors = sampler(trajectory, flow, targets)
        vectors = {
            **vectors,
            "utc_seconds": vectors["time_s"] + TG_SECONDS_OF_DAY,
        }
        context[rocket] = map_featherplot_geometry(
            apex, trajectory, vectors, target_height_km, source=source
        )
    return context


def calibrate_image_for_map(site, im_raw, skymaps, color):
    calibrated, bg = calibrate_image(site, im_raw, skymaps[site]["mask"], color, edge_buffer_px=BACKGROUND_EDGE_BUFFER_PX, elevation=skymaps[site]["elev"])
    if calibrated is None:
        print(f"{site}: no {color} calibration factor configured; using raw counts.")
        return im_raw, None
    print(
        f"{site}: calibrated {color} image using bg={bg['center']:.2f} counts, "
        f"sigma={bg['sigma']:.2f}, factor={calibration_factor(site, color):g} R s/count"
    )
    return calibrated, bg


def wavelength_title(color, red_wavelength="6300"):
    if str(color).lower() == "blue":
        return "427.8nm"
    if str(color).lower() == "green":
        return "557.7nm"
    if str(color).lower() == "red":
        red_labels = {
            "6300": "630nm",
            "8446": "844.6nm",
        }
        return red_labels.get(str(red_wavelength), f"{red_wavelength}nm")
    return str(color)


def cached_skymaps(selected_sites, color, mission, map_alt_km=None):
    key = (tuple(sorted(selected_sites)), str(color).lower(), str(mission).upper(), map_alt_km)
    if key not in _SKYMAP_CACHE:
        skymaps = load_skymaps(selected_sites, color=color, mission=mission, map_alt_km=map_alt_km)
        build_overlap_masks(skymaps)
        _SKYMAP_CACHE[key] = skymaps
    return _SKYMAP_CACHE[key]


def cached_reference_norm_limits(
    skymaps,
    selected_sites,
    date,
    ref_time_str,
    color,
    frame_interval,
    colorbar_scale,
    mission,
    red_wavelength,
    upper_percentile,
):
    key = (
        tuple(sorted(selected_sites)),
        str(date),
        str(ref_time_str),
        str(color).lower(),
        float(frame_interval),
        str(colorbar_scale),
        str(mission).upper(),
        str(red_wavelength),
        float(upper_percentile),
        tuple((site, skymaps[site].get("map_alt_km")) for site in sorted(skymaps)),
    )
    if key not in _REFERENCE_NORM_CACHE:
        _REFERENCE_NORM_CACHE[key] = calibrated_reference_norm_limits(
            skymaps,
            selected_sites,
            date,
            ref_time_str,
            color,
            frame_interval,
            colorbar_scale=colorbar_scale,
            mission=mission,
            red_wavelength=red_wavelength,
            upper_percentile=upper_percentile,
        )
    return _REFERENCE_NORM_CACHE[key]


def calibrated_reference_norm_limits(
    skymaps,
    selected_sites,
    date,
    ref_time_str,
    color,
    frame_interval,
    colorbar_scale="linear",
    mission="GNEISS",
    red_wavelength="6300",
    upper_percentile=NORMALIZATION_UPPER_PERCENTILE,
):
    ref_dt = parse_date_and_time(date, ref_time_str)
    norm_pool = []
    for site in ["ARV", "VEE", "BVR"]:
        if site not in selected_sites:
            continue
        try:
            tiff_candidates = get_site_tiff_candidates(
                site,
                date,
                color,
                mission=mission,
                red_wavelength=red_wavelength,
            )
            im_raw, _im_display = load_best_frame_from_tiffs(
                site,
                tiff_candidates,
                ref_dt,
                frame_interval=frame_interval,
                color=color,
                verbose=False,
            )
            im, _bg = calibrate_image_for_map(site, im_raw, skymaps, color)
            side_img = im.copy()
            side_img[skymaps[site]["mask"]] = np.nan
            main_img = side_img.copy()
            for mask in skymaps[site].get("extra_masks", {}).values():
                main_img[mask] = np.nan
            vals = main_img[np.isfinite(main_img)]
            if vals.size > 0:
                norm_pool.append(vals)
        except Exception as exc:
            print(f"{site}: reference calibration frame unavailable at {ref_time_str}: {exc}")

    if not norm_pool:
        print(f"Reference normalization at {ref_time_str} found no valid calibrated pixels; falling back to per-frame normalization.")
        return None, None

    if colorbar_scale == "log":
        vmin, vmax = compute_log_image_limits(norm_pool, upper_percentile=upper_percentile)
        if vmin is None or vmax is None:
            print(f"Reference normalization at {ref_time_str} found no positive calibrated pixels; falling back to per-frame normalization.")
            return None, None
    else:
        vmin, vmax = compute_linear_image_limits(norm_pool, upper_percentile=upper_percentile)
        if vmin is None or vmax is None:
            print(f"Reference normalization at {ref_time_str} found no finite calibrated pixels; falling back to per-frame normalization.")
            return None, None
    print(f"Calibrated normalization fixed to {ref_time_str}: vmin={vmin:.2f}, vmax={vmax:.2f} R")
    return vmin, vmax


@functools.lru_cache(maxsize=4)
def inversion_map_metadata(path, color, size, mtime):
    from traj_keogram import inversion_metadata
    return inversion_metadata(path, color)


@functools.lru_cache(maxsize=4)
def inversion_map_frame(path, color, index, size, mtime):
    from traj_keogram import INVERSION_PRODUCTS
    with h5py.File(path, "r") as h5:
        return np.asarray(h5[INVERSION_PRODUCTS[color][0]][index], dtype=float)


def render_inversion_map(args, date, apex):
    from traj_keogram import INVERSION_PRODUCTS, quantity_label
    path = args.inversion_h5.resolve()
    stat = path.stat()
    signature = (stat.st_size, stat.st_mtime_ns)
    altitude, lat, lon, seconds, completed, cadence = inversion_map_metadata(str(path), args.color, *signature)

    def frame_at(time_arg):
        target = (parse_date_and_time(date, time_arg) - dt.datetime(1970, 1, 1)).total_seconds()
        index = int(np.argmin(np.abs(seconds - target)))
        if not (seconds[0] <= target <= seconds[-1] and completed[index]
                and abs(seconds[index] - target) <= cadence / 2 + 1e-6):
            raise ValueError(f"No completed {args.color} inversion frame covers {date} {time_arg} in {path}")
        return inversion_map_frame(str(path), args.color, index, *signature), index

    frame, index = frame_at(args.time)
    selected = set(site.upper() for site in args.sites)
    with h5py.File(path, "r") as h5:
        import json
        codes = json.loads(h5.attrs['site_codes_json'])
        unknown = selected - set(codes)
        if unknown:
            raise ValueError(f"Unknown inversion sites: {sorted(unknown)}; choose from {sorted(codes)}")
        owner = np.asarray(h5['owner_site'])
    mask = ~np.isfinite(lat) | ~np.isfinite(lon) | ~np.isin(owner, [codes[site] for site in selected])
    skymaps = {"inversion": {"lat": lat, "lon": lon, "mask": mask, "extra_masks": {}}}
    limits = None
    if not args.no_shared_norm:
        reference, _ = frame_at(reference_normalization_time(args.mission, date, args.time))
        values = reference[~mask & np.isfinite(reference)]
        norm_fn = compute_log_image_limits if args.colorbar_scale == "log" else compute_linear_image_limits
        limits = norm_fn([values], upper_percentile=args.vmax)
    suffix = f"_{args.featherplot.replace('-', '_')}_feather" if args.featherplot else ""
    sites = '_'.join(sorted(selected))
    output = Path(args.output) if args.output else mission_output_dir(args.mission, color=args.color, date=date) / f"inversion_{args.color}{suffix}_{sites}_{sanitize_time_for_filename(args.time)}.png"
    source_time = (dt.datetime(1970, 1, 1) + dt.timedelta(seconds=float(seconds[index]))).isoformat()
    print(f"Using {path.name}: {args.color} frame {index}, UTC {source_time}, altitude {altitude:g} km")
    plot_map(
        skymaps, {"inversion": frame}, output_path=output,
        map_time=args.time, map_date=date, bounds=args.bounds, map_alt_km=altitude,
        color=args.color, imgs_raw=None, norm_limits=limits,
        colorbar_scale=args.colorbar_scale, colorbar_color="viridis",
        shared_norm=not args.no_shared_norm, apex=apex,
        plot_receivers=args.plot_receivers, plot_ipps=args.plot_ipps, pretty=args.pretty,
        plot_geodetic_traj=args.plot_geodetic_traj,
        hide_traj=args.hide_traj,
        featherplot_highlight_count=args.featherplot_highlight_count,
        featherplot_ctx=cached_featherplot_context(args.color, date, map_alt_km=altitude, source=args.featherplot) if args.featherplot else None,
        plot_ezie=args.plot_ezie, mission=args.mission, upper_percentile=args.vmax,
        colorbar_label=quantity_label(args.color),
        channel_title=f"{args.color} · {path.name}\nInversion UTC {source_time}",
        render_mode="pcolormesh" if args.render_mode == "auto" else args.render_mode,
    )
    return output


@functools.lru_cache(maxsize=4)
def cached_rgb_grid(sites, mission, date, bounds):
    from core.rgb_mapping import project_red, build_rgb_lookup
    geometry = {color: cached_skymaps(sites, color, mission, 180. if color == 'red' else 110.)
                for color in ('red', 'green', 'blue')}
    geometry['red'] = project_red(geometry['red'], get_mission_apex(date))
    return build_rgb_lookup(geometry, bounds)


def render_rgb_map(args, date, apex):
    from core.rgb_mapping import CHANNELS, sample_rgb, display_rgba
    sites = tuple(sorted(site.upper() for site in args.sites))
    bounds = tuple(args.bounds or (-170., -135., 57.5, 72.))
    grid = cached_rgb_grid(sites, args.mission, date, bounds)
    images, limits = {}, {}
    target = parse_date_and_time(date, args.time)
    intervals = dict(red=FRAME_INTERVAL_SECONDS_RED, green=FRAME_INTERVAL_SECONDS_GREEN, blue=.90178)
    for color in CHANNELS:
        images[color] = {}
        skymaps = cached_skymaps(sites, color, args.mission, 180. if color == 'red' else 110.)
        for site in sites:
            try:
                candidates = get_site_tiff_candidates(site, date, color, mission=args.mission,
                                                       red_wavelength=args.red_wavelength)
                raw, _ = load_best_frame_from_tiffs(site, candidates, target,
                                                    frame_interval=intervals[color], color=color)
                images[color][site], _ = calibrate_image_for_map(site, raw, skymaps, color)
            except Exception as exc:
                print(f'{site} {color}: unavailable: {exc}', flush=True)
        limits[color] = (None, None)
        if not args.no_shared_norm:
            limits[color] = cached_reference_norm_limits(
                skymaps, sites, date, reference_normalization_time(args.mission, date, args.time),
                color, intervals[color], args.colorbar_scale, args.mission, args.red_wavelength, args.vmax)
    rgb = sample_rgb(images, grid)
    valid = np.all(np.isfinite(rgb), axis=-1)
    if not np.any(valid):
        raise ValueError('No common valid RGB coverage for requested time/sites')
    for index, color in enumerate(CHANNELS):
        if limits[color][0] is None:
            norm = compute_log_image_limits if args.colorbar_scale == 'log' else compute_linear_image_limits
            limits[color] = norm([rgb[..., index][valid]], upper_percentile=args.vmax)
    rgba = display_rgba(rgb, limits, args.colorbar_scale)
    suffix = f"_{args.featherplot.replace('-', '_')}_feather" if args.featherplot else ''
    render_suffix = '' if args.render_mode == 'auto' else f'_{args.render_mode}'
    filename = (f"calibrated_rgb{suffix}_{'_'.join(sites)}_{output_date_prefix(args.mission, date)}"
                f"{sanitize_time_for_filename(args.time)}{render_suffix}.png")
    output = args.output or mission_output_dir(args.mission, color='rgb', date=date) / filename
    print(f'Rendering RGB: {np.count_nonzero(valid)} valid shared-grid cells; limits (R): {limits}', flush=True)
    plot_map({}, {'RGB': rgba}, output_path=output, map_time=args.time, map_date=date,
             bounds=bounds, color='rgb', map_alt_km=110., rgb_image=rgba,
             apex=apex, pretty=args.pretty, mission=args.mission,
             plot_receivers=args.plot_receivers, plot_ipps=args.plot_ipps,
             plot_geodetic_traj=args.plot_geodetic_traj, hide_traj=args.hide_traj,
             plot_ezie=args.plot_ezie, featherplot_highlight_count=args.featherplot_highlight_count,
             featherplot_ctx=cached_featherplot_context('green', date, map_alt_km=110., source=args.featherplot) if args.featherplot else None,
             channel_title='RGB: red 180 km → Apex 110 km; green/blue 110 km')
    return output


def main(argv=None):
    """
    Main entry point: parses command-line arguments, loads skymaps, processes images for each site,
    normalizes and selects frames, overlays rocket trajectories, and saves the mapped output.
    """
    ticall = time.time()
    # --- Parse command-line arguments ---
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretty", action='store_true')  # Use pretty Cartopy plotting
    ap.add_argument("--date", default="20260210", help="UTC image date in YYYYMMDD format (default: 20260210)")
    ap.add_argument("--rocket", choices=["397", "398", "380", "381"], default=None, help="Rocket ID used to select the ASI image date")
    ap.add_argument("--time", required=True, type=str, default=dt.datetime.now(dt.UTC).strftime("%H%M%S"), help="Time for the ASI images (format: HHMMSS or HHMMSS.s)")
    ap.add_argument("--sites", nargs='*', default=None, help="List of sites to process (default: mission-specific sites)")
    ap.add_argument("--mission", choices=["GNEISS", "GIRAFF"], default=None, help="Mission dataset to use for trajectories and mission-specific site assets")
    ap.add_argument("--color", type=lambda value: {"q": "Q", "e0": "E0", "rbg": "rgb"}.get(value.lower(), value.lower()), choices=["green", "red", "blue", "rgb", "Q", "E0"], default="green", help="ASI channel or saved GNEISS inversion Q (mW/m²) / E0 (eV); q/e0 accepted; rgb (alias rbg): red 180 km via Apex to 110 km, green/blue 110 km")
    ap.add_argument("--inversion-h5", type=Path, default=Path("/Users/anniepflaum/lab317/asispectralinversion/outputs/gneiss_rgb_095000_103000_step0.9s.h5"), help="Saved combined inversion for Q/E0")
    ap.add_argument("--output", type=Path, default=None, help="Output PNG path")
    ap.add_argument("--red-wavelength", choices=["6300", "8446"], default="6300", help="Red-channel wavelength directory to use; default preserves the 6300 workflow")
    ap.add_argument(
        "--bounds",
        nargs="+",
        metavar="BOUND",
        default=None,
        help="Optional map bounds: lon_min lon_max lat_min lat_max, or 'traj' for lon [-155, -138], lat [63.5, 71]",
    )
    ap.add_argument("--colorbar-scale", choices=["linear", "log"], default="log", help="Colorbar scaling for ASI intensity")
    ap.add_argument("--vmax", type=float, default=NORMALIZATION_UPPER_PERCENTILE, help="Upper percentile used as vmax for ASI normalization")
    ap.add_argument(
        "--no-shared-norm",
        dest="no_shared_norm",
        action="store_true",
        default=False,
        help="Disable cross-site shared brightness normalization",
    )
    ap.add_argument("--plot-receivers", action="store_true", help="Plot receiver locations from receivers.csv on the map")
    ap.add_argument("--plot-ipps", action="store_true", help="Plot receiver ionospheric pierce points on the map")
    ap.add_argument("--hide-traj", action="store_true", help="Hide trajectory lines, payload markers, and the legend")
    ap.add_argument("--plot-geodetic-traj", dest="plot_geodetic_traj", action="store_true", help="Overlay the rocket trajectories in geodetic coordinates as blue traces")
    feathers = ap.add_mutually_exclusive_group()
    feathers.add_argument("--e-b-featherplot", dest="featherplot", action="store_const", const="e-b", help="Overlay GNEISS ExB vectors")
    feathers.add_argument("--delta-b-featherplot", dest="featherplot", action="store_const", const="delta-b", help="Overlay GNEISS delta-B vectors")
    ap.add_argument("--plot-ezie", action="store_true", help="Overlay EZIE MEM trajectories mapped along magnetic field lines to 110 km")
    ap.add_argument(
        "--render-mode",
        choices=["auto", "pcolor", "pcolormesh", "points", "regrid"],
        default="pcolormesh",
        help="ASI rendering method; auto uses pcolor for green and regrid for red",
    )
    ap.add_argument("--featherplot-highlight-count", type=int, default=1, help="Number of feathers nearest map time to highlight per rocket")
    ap.add_argument("--red-alt", type=float, default=None, metavar="KM", help="Mapping altitude for red 6300 images in km (default: 180)")
    args = ap.parse_args(argv)
    if args.red_alt is not None:
        if not np.isfinite(args.red_alt) or args.red_alt <= 0:
            ap.error("--red-alt must be a finite positive altitude in km")
        if args.color != "red" or args.red_wavelength != "6300":
            ap.error("--red-alt requires --color red --red-wavelength 6300")
    if args.featherplot_highlight_count < 1:
        ap.error("--featherplot-highlight-count must be >= 1")
    if args.bounds is not None:
        if args.bounds == ["traj"]:
            args.bounds = [-155.0, -138.0, 63.5, 71.0]
        else:
            if len(args.bounds) != 4:
                ap.error("--bounds requires 'traj' or four numbers: LON_MIN LON_MAX LAT_MIN LAT_MAX")
            try:
                args.bounds = [float(value) for value in args.bounds]
            except ValueError:
                ap.error("--bounds requires 'traj' or four numbers: LON_MIN LON_MAX LAT_MIN LAT_MAX")
    shared_norm = not args.no_shared_norm
    try:
        args.mission, _ = resolve_mission_and_date(args.mission, args.rocket)
        if len(args.date) != 8 or not args.date.isdigit():
            raise ValueError("--date must be a valid YYYYMMDD date")
        dt.datetime.strptime(args.date, "%Y%m%d")
        date = args.date
    except ValueError as exc:
        ap.error(str(exc))
    args.date = date
    apex = get_mission_apex(date)
    if args.sites is None:
        args.sites = default_sites(args.mission)
    if args.color in {"blue", "rgb"} and (args.mission != "GNEISS" or not set(map(str.upper, args.sites)).issubset({"ARV", "BVR", "VEE"})):
        ap.error("--color blue/rgb currently supports only --mission GNEISS with sites ARV, BVR, VEE")
    try:
        parse_hhmmss_fractional(args.time)
    except ValueError as exc:
        ap.error(f"--time {exc}")
    if args.color in {"red", "rgb"} and args.red_wavelength != "6300":
        ap.error("red calibration factors are currently configured for 6300 only; use --red-wavelength 6300")
    if args.featherplot and args.mission != "GNEISS":
        ap.error("Featherplots are currently available only for --mission GNEISS")
    if args.bounds is not None:
        lon_min, lon_max, lat_min, lat_max = args.bounds
        if lon_min >= lon_max or lat_min >= lat_max:
            ap.error("--bounds must satisfy LON_MIN < LON_MAX and LAT_MIN < LAT_MAX")
    if not (NORMALIZATION_LOWER_PERCENTILE < args.vmax <= 100):
        ap.error(f"--vmax must be > {NORMALIZATION_LOWER_PERCENTILE:g} and <= 100")
    if args.color in {"Q", "E0"}:
        if args.mission != "GNEISS":
            ap.error("Q/E0 require --mission GNEISS")
        return render_inversion_map(args, date, apex)
    if args.color == "rgb":
        return render_rgb_map(args, date, apex)
    # --- Load geographic mapping for each ASI site ---
    selected_sites = set([s.upper() for s in args.sites])
    validate_color_and_sites(ap, args.mission, args.color, selected_sites, giraff_message_site="VEE TIFFs and PKR PNGs")
    print(
        f"Preparing {args.mission} {args.color} map for {date} {args.time}: "
        "loading starmaps and building overlap masks...",
        flush=True,
    )
    skymaps = cached_skymaps(selected_sites, args.color, args.mission, args.red_alt)

    imgs = dict()  # Stores normalized display images for each site
    imgs_raw = dict()  # Stores raw image values for brightness sampling
    time_str = args.time
    try:
        target_dt = parse_date_and_time(date, time_str)
    except ValueError as exc:
        ap.error(str(exc))
    time_token = sanitize_time_for_filename(time_str)

    frame_interval = {"green": FRAME_INTERVAL_SECONDS_GREEN, "red": FRAME_INTERVAL_SECONDS_RED, "blue": 0.90178}[args.color]

    # --- Process TIFF-backed sites: search multiple tiles and select closest frame ---
    fixed_norm_limits = None
    if shared_norm:
        reference_norm_time = reference_normalization_time(args.mission, date, time_str)
        print(
            f"Computing shared brightness normalization at {reference_norm_time}...",
            flush=True,
        )
        fixed_norm_limits = cached_reference_norm_limits(
            skymaps,
            selected_sites,
            date,
            reference_norm_time,
            args.color,
            frame_interval,
            args.colorbar_scale,
            args.mission,
            args.red_wavelength,
            args.vmax,
        )
    for site in ['ARV', 'VEE', 'BVR']:
        if site not in selected_sites:
            continue
        print(f"Loading {site} {args.color} image at {time_str}...", flush=True)
        try:
            tiff_candidates = get_site_tiff_candidates(
                site,
                date,
                args.color,
                mission=args.mission,
                red_wavelength=args.red_wavelength,
            )
            im_raw, _im_display = load_best_frame_from_tiffs(
                site,
                tiff_candidates,
                target_dt,
                frame_interval=frame_interval,
                color=args.color,
            )
            im_calibrated, _bg = calibrate_image_for_map(site, im_raw, skymaps, args.color)
            imgs_raw[site] = im_calibrated
            imgs[site] = im_calibrated
        except Exception as e:
            print(f"Could not load {site} TIFF image: {e}")
    # --- Process PKR site: prefer local PNGs and fall back to archive URL ---
    if 'PKR' in selected_sites:
        try:
            pkr_lookup_time = target_dt.strftime("%H%M%S")
            pkr_img, _pkr_source, _pkr_frame_dt = load_pkr_image(date, pkr_lookup_time, color=args.color)
            imgs_raw['PKR'] = pkr_img
            imgs['PKR'] = pkr_img
        except Exception as e:
            print(f"Could not load PKR image: {e}")

    # --- Compose output path for mapped image, include plotting mode ---
    sites_str = '_'.join(sorted(selected_sites))
    color = args.color
    feather_suffix = f"_{args.featherplot.replace('-', '_')}_feather" if args.featherplot else ""
    render_suffix = "" if args.render_mode == "auto" else f"_{args.render_mode}"
    intensity_prefix = "calibrated"
    output_path = mission_output_dir(args.mission, color=args.color, date=date) / f"{intensity_prefix}_{color}{feather_suffix}_{sites_str}_{output_date_prefix(args.mission, date)}{time_token}.png"

    if args.output is not None:
        output_path = args.output
    # --- Run downstream plotting even if no TIFFs were found ---
    print(f"Rendering map to {output_path}...", flush=True)
    plot_map(
        skymaps,
        imgs,
        output_path=output_path,
        map_time=args.time,
        map_date=date,
        bounds=args.bounds,
        map_alt_km=args.red_alt,
        color=args.color,
        imgs_raw=imgs_raw,
        norm_limits=fixed_norm_limits,
        colorbar_scale=args.colorbar_scale,
        colorbar_color="monochromatic",
        shared_norm=shared_norm,
        apex=apex,
        plot_receivers=args.plot_receivers,
        plot_ipps=args.plot_ipps,
        pretty=args.pretty,
        plot_geodetic_traj=args.plot_geodetic_traj,
        hide_traj=args.hide_traj,
        featherplot_highlight_count=args.featherplot_highlight_count,
        featherplot_ctx=(
            cached_featherplot_context(args.color, date, map_alt_km=args.red_alt, source=args.featherplot)
            if args.featherplot else None
        ),
        plot_ezie=args.plot_ezie,
        mission=args.mission,
        upper_percentile=args.vmax,
        colorbar_label="Rayleighs",
        channel_title=wavelength_title(args.color, args.red_wavelength),
        render_mode=args.render_mode,
    )

    tocall = time.time()
    print(f"Total run time: {tocall - ticall:.2f} s")
    return output_path

if __name__ == "__main__":
    main()
