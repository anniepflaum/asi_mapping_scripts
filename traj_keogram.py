#!/usr/bin/env python3
"""Build ASI brightness or saved inversion Q/E0 keograms along trajectories."""

import argparse
import csv
import datetime as dt
import json
from pathlib import Path

import h5py
from core.plot_norm import choose_image_cmap
from core.constants import FRAME_INTERVAL_SECONDS_GREEN, FRAME_INTERVAL_SECONDS_RED
from core.masks import build_overlap_masks
from core.missions import (
    default_sites,
    default_time_range,
    mission_output_dir,
    resolve_mission_and_date,
    trajectory_config_tuples,
    validate_color_and_sites,
)
from core.skymaps import load_skymaps
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree, Delaunay
from core.magnetic import get_mission_apex

from core.calibration import (
    BACKGROUND_EDGE_BUFFER_PX,
    calibration_metadata,
    calibrate_image_cached,
    calibration_factor,
    exposure_time_s,
    partition_calibrated_sites,
)
from core.series_utils import load_tiff_frame_with_metadata
from core.time_utils import format_time_label, parse_date_and_time, parse_hhmmss_fractional, sanitize_time_for_filename
from traj_brightness_series import format_time_arg
from core.tiff_utils import build_tiff_metadata, get_site_tiff_candidates
from core.traj_utils import build_traj_lookup, get_launch_start_from_traj_csv, resample_traj_by_time


GNEISS_MAGLAT_CSV = mission_output_dir("GNEISS", color="green") / "tg_to_maglat.csv"


from core.missions import output_date_prefix


DEFAULT_INVERSION_H5 = Path("/Users/anniepflaum/lab317/asispectralinversion/outputs/gneiss_rgb_095000_103000_step0.9s.h5")
INVERSION_PRODUCTS = {"Q": ("combined/q_mW_m2", "mW m-2", "Energy flux Q (mW/m²)"),
                      "E0": ("combined/e0_eV", "eV", "Characteristic energy E0 (eV)")}


def quantity_units(color):
    return INVERSION_PRODUCTS[color][1] if color in INVERSION_PRODUCTS else "Rayleighs"


def quantity_label(color):
    return INVERSION_PRODUCTS[color][2] if color in INVERSION_PRODUCTS else "Brightness (Rayleighs)"


def inversion_metadata(path, color):
    with h5py.File(path, "r") as h5:
        altitude = float(h5.attrs["common_mapping_altitude_km"])
        lat, lon = np.asarray(h5["gridlat"]), np.asarray(h5["gridlon"])
        times = [dt.datetime.fromisoformat(value.decode() if isinstance(value, bytes) else str(value))
                 for value in h5["time_iso"][:]]
        times = [value.astimezone(dt.timezone.utc).replace(tzinfo=None) if value.tzinfo else value for value in times]
        seconds = np.asarray([(value - dt.datetime(1970, 1, 1)).total_seconds() for value in times])
        if not len(seconds) or not np.all(np.isfinite(seconds)) or np.any(np.diff(seconds) <= 0):
            raise ValueError("Inversion timestamps must be finite and strictly increasing")
        if lat.ndim != 2 or lat.shape != lon.shape or h5[INVERSION_PRODUCTS[color][0]].shape != (len(times), *lat.shape):
            raise ValueError("Inversion grid, timestamps, and product shapes do not match")
        if not np.isfinite(altitude) or altitude <= 0:
            raise ValueError("Invalid inversion mapping altitude")
        completed = np.asarray(h5["completed"], dtype=bool) if "completed" in h5 else np.ones(len(times), dtype=bool)
        if completed.shape != seconds.shape:
            raise ValueError("Inversion completion flags do not match timestamps")
        cadence = float(h5.attrs.get("step_seconds", np.median(np.diff(seconds)) if len(seconds) > 1 else 0))
    return altitude, lat, lon, seconds, completed, cadence


def sample_inversion_series(args, traj_data, start_dt, end_dt, info):
    """Read one saved inversion frame at a time; never extrapolate coverage."""
    altitude, lat, lon, seconds, completed, cadence = info
    valid = np.isfinite(lat) & np.isfinite(lon)
    sampler = build_site_sampler({"inversion": {"lat": lat, "lon": lon, "mask": ~valid}}, "inversion")
    hull = Delaunay(np.column_stack((lon[valid], lat[valid])))
    inside = []
    for traj in traj_data:
        points = np.column_stack((traj["lons"], traj["lats"]))
        finite = np.all(np.isfinite(points), axis=1)
        covered = np.zeros(len(points), dtype=bool)
        covered[finite] = hull.find_simplex(points[finite]) >= 0
        inside.append(covered)
    times, indices = [], []
    step = dt.timedelta(seconds=args.step)
    if step <= dt.timedelta(0):
        raise ValueError("--step must be at least one microsecond")
    cached_index, frame = None, None
    with h5py.File(args.inversion_h5, "r") as h5:
        dataset = h5[INVERSION_PRODUCTS[args.color][0]]
        t = start_dt
        while t <= end_dt:
            target = (t - dt.datetime(1970, 1, 1)).total_seconds()
            index = int(np.argmin(np.abs(seconds - target)))
            usable = seconds[0] <= target <= seconds[-1] and completed[index] and abs(seconds[index] - target) <= cadence / 2 + 1e-6
            if usable and index != cached_index:
                frame = np.asarray(dataset[index], dtype=float)
                cached_index = index
            for traj, covered in zip(traj_data, inside):
                profile = np.full(traj["lats"].shape, np.nan)
                if usable and np.any(covered):
                    profile[covered], _ = sample_profile_from_site(frame, sampler, traj["lats"][covered], traj["lons"][covered])
                traj["cols"].append(profile)
            times.append(t)
            indices.append(index if usable else -1)
            t += step
    args.inversion_frame_indices = indices
    return times


def build_output_path(output_arg, mission, date_str, start, end, color):
    if output_arg:
        return Path(output_arg)
    start_tok = sanitize_time_for_filename(start)
    end_tok = sanitize_time_for_filename(end)
    prefix = "trajectory_keogram" if mission == "GNEISS" else f"{mission}_trajectory_keogram"
    return mission_output_dir(mission, color=color, date=date_str) / f"{prefix}_{color}_{output_date_prefix(mission, date_str)}{start_tok}_{end_tok}.png"


def build_data_output_path(data_output_arg, output_path):
    if data_output_arg:
        path = Path(data_output_arg)
        if path.suffix.lower() not in {".h5", ".hdf5"}:
            path = path.with_suffix(".h5")
        return path
    return Path(output_path).with_suffix(".h5")


def build_maglat_output_path(output_path):
    output_path = Path(output_path)
    return output_path.with_name(f"{output_path.stem}_maglat{output_path.suffix}")


def build_site_sampler(skymaps, site):
    lat_grid = skymaps[site]["lat"]
    lon_grid = skymaps[site]["lon"]
    valid = (~skymaps[site]["mask"]) & np.isfinite(lat_grid) & np.isfinite(lon_grid)
    for mask in skymaps[site].get("extra_masks", {}).values():
        valid &= ~mask
    flat_idx = np.flatnonzero(valid.ravel())
    if flat_idx.size == 0:
        raise ValueError(f"{site} has no valid mapped pixels after overlap masking")

    lat_valid = lat_grid.ravel()[flat_idx]
    lon_valid = lon_grid.ravel()[flat_idx]
    mean_lat = np.deg2rad(np.nanmean(lat_valid))
    coords = np.column_stack((lon_valid * np.cos(mean_lat), lat_valid))
    tree = cKDTree(coords)
    return {
        "flat_idx": flat_idx,
        "tree": tree,
        "cos_lat": np.cos(mean_lat),
        "k": min(25, flat_idx.size),
    }


def sample_profile_from_site(raw_img, site_sampler, sample_lats, sample_lons):
    coords = np.column_stack((sample_lons * site_sampler["cos_lat"], sample_lats))
    distances, idx = site_sampler["tree"].query(coords, k=site_sampler["k"])
    if site_sampler["k"] == 1:
        distances = distances[:, np.newaxis]
        idx = idx[:, np.newaxis]
    flat = raw_img.ravel()
    sampled = flat[site_sampler["flat_idx"][idx]]
    brightness = np.mean(sampled, axis=1).astype(float)
    mean_distance = np.mean(distances, axis=1).astype(float)
    return brightness, mean_distance


def build_combined_profile(sample_lats, sample_lons, imgs_calibrated, samplers, selected_sites):
    best_brightness = np.full(sample_lats.shape, np.nan, dtype=float)
    best_distance = np.full(sample_lats.shape, np.inf, dtype=float)
    best_site = np.full(sample_lats.shape, "", dtype=object)

    for site in selected_sites:
        if site not in imgs_calibrated or site not in samplers:
            continue
        brightness, distance = sample_profile_from_site(
            imgs_calibrated[site],
            samplers[site],
            sample_lats,
            sample_lons,
        )
        take = np.isfinite(brightness) & (distance < best_distance)
        best_brightness[take] = brightness[take]
        best_distance[take] = distance[take]
        best_site[take] = site

    best_brightness[~np.isfinite(best_distance)] = np.nan
    return best_brightness, best_site


def build_flight_time_line(times, launch_dt, traj_lookup):
    """Return flight-time values for plotting, masked outside the trajectory file range."""
    traj_times = np.asarray(traj_lookup["times"], dtype=float)
    if traj_times.size == 0:
        return np.full(len(times), np.nan, dtype=float)
    line = np.array([(t - launch_dt).total_seconds() for t in times], dtype=float)
    valid = (line >= float(traj_times[0])) & (line <= float(traj_times[-1]))
    line[~valid] = np.nan
    return line


def compute_flight_time_bounds(start_dt, end_dt, launch_dt, traj_lookup):
    """Return flight-time y-bounds with launch fixed at 0 seconds."""
    traj_times = np.asarray(traj_lookup["times"], dtype=float)
    if traj_times.size == 0:
        raise ValueError("trajectory lookup has no time samples")
    y_min = 0.0
    y_max = float(traj_times[-1])
    req_end = (end_dt - launch_dt).total_seconds()
    if y_min <= req_end <= y_max:
        y_max = req_end
    return y_min, y_max


def tg_reference_datetime(mission, date):
    """Return the mission TG reference time used for x-axis elapsed seconds."""
    if mission == "GNEISS":
        tg_start, _tg_end = default_time_range(mission, date, rocket_tags=["397", "398"])
    else:
        tg_start, _tg_end = default_time_range(mission, date)
    return parse_date_and_time(date, tg_start)


def load_gneiss_maglat_lookup(csv_path=GNEISS_MAGLAT_CSV):
    """Load TG-relative magnetic latitude series for each GNEISS rocket."""
    lookup = {}
    with Path(csv_path).open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"time_since_TG_s", "397_magnetic_lat_deg", "398_magnetic_lat_deg"}
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"{csv_path} missing column(s): {', '.join(missing)}")
        rows = list(reader)
    for tag in ("397", "398"):
        times = []
        maglats = []
        field = f"{tag}_magnetic_lat_deg"
        for row in rows:
            if row.get("time_since_TG_s") and row.get(field):
                times.append(float(row["time_since_TG_s"]))
                maglats.append(float(row[field]))
        if not times:
            raise ValueError(f"{csv_path} has no magnetic latitude samples for rocket {tag}")
        lookup[tag] = (np.asarray(times, dtype=float), np.asarray(maglats, dtype=float))
    return lookup


def interpolate_maglat_arrays(time_since_tg, tags, maglat_lookup):
    """Interpolate magnetic latitude onto keogram times for each rocket."""
    arrays = {}
    for tag in tags:
        source_times, source_maglats = maglat_lookup[str(tag)]
        values = np.full(time_since_tg.shape, np.nan, dtype=float)
        valid = (time_since_tg >= source_times[0]) & (time_since_tg <= source_times[-1])
        values[valid] = np.interp(time_since_tg[valid], source_times, source_maglats)
        arrays[str(tag)] = values
    return arrays


def save_keogram_data(
    data_output_path,
    args,
    panels,
    time_since_tg,
    x_min,
    x_max,
    vmin,
    vmax,
    source_data_files,
    maglat_by_tag=None,
):
    """Save the plotted keogram arrays so another script can redraw the panel."""
    data = {
        "mission": np.asarray(args.mission),
        "date": np.asarray(args.date),
        "color": np.asarray(args.color),
        "start": np.asarray(args.start),
        "end": np.asarray(args.end),
        "time_since_tg_s": np.asarray(time_since_tg, dtype=float),
        "x_limits_s": np.asarray([x_min, x_max], dtype=float),
        "brightness_limits": np.asarray([max(vmin, 1e-6), max(vmax, max(vmin, 1e-6) * 1.0001)], dtype=float),
        "brightness_units": np.asarray(quantity_units(args.color)),
        "tags": np.asarray([str(panel[-1]) for panel in panels]),
        "metadata_json": np.asarray(
            json.dumps(
                {
                    "source_data_file": source_data_files,
                    "brightness_units": quantity_units(args.color),
                    "calibration": calibration_metadata(args.sites, args.color) if args.color not in INVERSION_PRODUCTS else None,
                    "quantity": args.color,
                    "mapping_altitude_km": getattr(args, "mapping_altitude_km", None),
                    "sampling": "mean of nearest 25 grid cells; nearest saved time; no extrapolation" if args.color in INVERSION_PRODUCTS else "ASI brightness",
                }
            )
        ),
    }
    for _ax, img, flight_times, line_y, y_bounds, _title, _launch_start, tag in panels:
        tag = str(tag)
        y_min, y_max = y_bounds
        start_idx = int(np.searchsorted(flight_times, y_min, side="left"))
        end_idx = int(np.searchsorted(flight_times, y_max, side="right"))
        start_idx = max(0, min(start_idx, len(flight_times) - 1))
        end_idx = max(start_idx + 1, min(end_idx, len(flight_times)))
        data[f"brightness_{tag}"] = np.asarray(img[start_idx:end_idx, :], dtype=float)
        data[f"flight_time_{tag}_s"] = np.asarray(flight_times[start_idx:end_idx], dtype=float)
        data[f"trajectory_line_{tag}_s"] = np.asarray(line_y, dtype=float)
        data[f"y_limits_{tag}_s"] = np.asarray([y_min, y_max], dtype=float)
        if maglat_by_tag is not None and tag in maglat_by_tag:
            data[f"magnetic_latitude_{tag}_deg"] = np.asarray(maglat_by_tag[tag], dtype=float)

    data_output_path.parent.mkdir(parents=True, exist_ok=True)
    string_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(data_output_path, "w") as h5:
        h5.attrs["format"] = "trajectory_keogram"
        h5.attrs["schema_version"] = "2.0"
        h5.attrs["brightness_units"] = quantity_units(args.color)
        h5.attrs["quantity"] = args.color
        if args.color in INVERSION_PRODUCTS:
            h5.create_dataset("inversion_frame_index", data=args.inversion_frame_indices)
            h5.attrs["source_dataset"] = INVERSION_PRODUCTS[args.color][0]
        for name, values in data.items():
            array = np.asarray(values)
            if array.dtype.kind in {"O", "S", "U"}:
                if array.ndim == 0:
                    dataset = h5.create_dataset(name, data=str(array.item()), dtype=string_dtype)
                else:
                    strings = np.asarray([str(value) for value in array.ravel()], dtype=object).reshape(array.shape)
                    dataset = h5.create_dataset(name, data=strings, dtype=string_dtype)
                if name == "brightness_units":
                    dataset.attrs["description"] = "Physical units for brightness arrays and limits"
                continue

            options = {}
            if array.ndim > 0 and array.size > 0:
                options = {"compression": "gzip", "compression_opts": 4, "shuffle": True}
            dataset = h5.create_dataset(name, data=array, **options)
            if name == "brightness_limits" or name.startswith("brightness_"):
                dataset.attrs["units"] = quantity_units(args.color)
    print(f"Saved keogram data to {data_output_path}")


def plot_maglat_keogram(output_path, panels, maglat_by_tag, log_norm, color, colorbar_color=""):
    """Plot GNEISS keograms with magnetic latitude on the x-axis."""
    fig_height = 5 if len(panels) == 1 else 5 * len(panels)
    fig, axes = plt.subplots(len(panels), 1, figsize=(14, fig_height), sharex=True, constrained_layout=True)
    if len(panels) == 1:
        axes = [axes]
    trajectory_line_colors = {
        "397": "tab:blue",
        "398": "tab:orange",
    }
    image_handle = None
    image_cmap = choose_image_cmap("viridis" if color in INVERSION_PRODUCTS else colorbar_color, color)
    for ax, panel in zip(axes, panels):
        _time_ax, img, flight_times, line_y, y_bounds, title, _launch_start, tag = panel
        tag = str(tag)
        maglats = maglat_by_tag[tag]
        y_min, y_max = y_bounds
        start_idx = int(np.searchsorted(flight_times, y_min, side="left"))
        end_idx = int(np.searchsorted(flight_times, y_max, side="right"))
        start_idx = max(0, min(start_idx, len(flight_times) - 1))
        end_idx = max(start_idx + 1, min(end_idx, len(flight_times)))
        valid_cols = np.isfinite(maglats)
        image_handle = ax.pcolormesh(
            maglats[valid_cols],
            flight_times[start_idx:end_idx],
            img[start_idx:end_idx, :][:, valid_cols],
            cmap=image_cmap,
            norm=log_norm,
            shading="auto",
        )
        valid_line = valid_cols & np.isfinite(line_y) & (line_y >= y_min) & (line_y <= y_max)
        if np.any(valid_line):
            ax.plot(
                maglats[valid_line],
                line_y[valid_line],
                color=trajectory_line_colors.get(tag, "#ff3b30"),
                linewidth=1.4,
                alpha=1.0,
                label=f"{tag} trajectory",
            )
            ax.legend(loc="upper right")
        ax.set_title(title)
        ax.set_ylabel("Flight Time Since Launch (s)")
        ax.set_ylim(float(y_min), float(y_max))

    axes[-1].set_xlabel("Magnetic Latitude (deg)")
    cbar = fig.colorbar(image_handle, ax=axes, orientation="vertical", shrink=0.95)
    cbar.set_label(quantity_label(color))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved magnetic-latitude keogram to {output_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocket", choices=["397", "398", "380", "381"], default=None, help="Rocket ID used to select the mission date and default time window")
    ap.add_argument("--start", default=None, help="Start time HHMMSS(.fraction); defaults to mission rocket window")
    ap.add_argument("--end", default=None, help="End time HHMMSS(.fraction); defaults to mission rocket window")
    ap.add_argument("--step", type=float, default=0.3, help="Step size in seconds")
    ap.add_argument("--samples", type=int, default=480, help="Number of equal-time samples along each trajectory")
    ap.add_argument("--ymin", type=float, default=None, help="Lower flight-time axis limit in seconds since each rocket's launch")
    ap.add_argument("--ymax", type=float, default=None, help="Upper flight-time axis limit in seconds since each rocket's launch")
    ap.add_argument("--sites", nargs="*", default=None, help="ASI sites to merge; Q/E0 use the saved combined inversion")
    ap.add_argument("--mission", choices=["GNEISS", "GIRAFF"], default=None, help="Mission dataset to use")
    ap.add_argument("--color", choices=["green", "red", "blue", "Q", "E0"], default="green", help="ASI channel, or saved GNEISS inversion Q (mW/m²) or E0 (eV)")
    ap.add_argument("--inversion-h5", type=Path, default=DEFAULT_INVERSION_H5, help="Saved RGB inversion used for --color Q or E0")
    ap.add_argument("--output", default=None, help="Output PNG path")
    ap.add_argument(
        "--data-output",
        default=None,
        help="Output HDF5 path for redrawable keogram data; defaults to the PNG path with .h5",
    )
    args = ap.parse_args()
    for name in ("ymin", "ymax"):
        value = getattr(args, name)
        if value is not None and not np.isfinite(value):
            ap.error(f"--{name} must be finite")
    if args.ymin is not None and args.ymax is not None and args.ymin >= args.ymax:
        ap.error("--ymin must be less than --ymax")
    try:
        args.mission, args.date = resolve_mission_and_date(args.mission, args.rocket)
    except ValueError as exc:
        ap.error(str(exc))
    default_start, default_end = default_time_range(
        args.mission,
        args.date,
        rocket_tags=[args.rocket] if args.rocket is not None else None,
    )
    if args.start is None:
        args.start = default_start
    if args.end is None:
        args.end = default_end
    if args.sites is None:
        args.sites = default_sites(args.mission)
    if args.color == "blue" and (args.mission != "GNEISS" or not set(map(str.upper, args.sites)).issubset({"ARV", "BVR", "VEE"})):
        ap.error("--color blue currently supports only --mission GNEISS with sites ARV, BVR, VEE")
    inversion = args.color in INVERSION_PRODUCTS
    if inversion:
        if args.mission != "GNEISS":
            ap.error("Q and E0 are supported only for GNEISS")
        info = inversion_metadata(args.inversion_h5, args.color)
        args.mapping_altitude_km = info[0]
    else:
        validate_color_and_sites(ap, args.mission, args.color, args.sites)
        args.sites, unsupported_sites = partition_calibrated_sites(
            [site.upper() for site in args.sites],
            args.color,
        )
        if unsupported_sites:
            print(
                f"Skipping sites without {args.color} Rayleigh calibration: "
                f"{', '.join(unsupported_sites)}"
            )
        if not args.sites:
            ap.error(f"none of the requested sites has a {args.color} Rayleigh calibration")
        for site in args.sites:
            print(
                f"{site}: calibration factor={calibration_factor(site, args.color):g} R s/count, "
                f"exposure={exposure_time_s(args.color):g}s"
            )

    try:
        parse_hhmmss_fractional(args.start)
        parse_hhmmss_fractional(args.end)
    except ValueError as exc:
        ap.error(str(exc))
    if args.step <= 0:
        ap.error("--step must be > 0")
    if args.samples < 2:
        ap.error("--samples must be at least 2")

    start_dt = parse_date_and_time(args.date, args.start)
    end_dt = parse_date_and_time(args.date, args.end)
    if end_dt < start_dt:
        ap.error("--end must be >= --start")

    selected_sites = list(args.sites)
    if not inversion:
        skymaps = load_skymaps(set(selected_sites), color=args.color, mission=args.mission)
        build_overlap_masks(skymaps)
        samplers = {site: build_site_sampler(skymaps, site) for site in selected_sites if site in skymaps}

        frame_interval = {"green": FRAME_INTERVAL_SECONDS_GREEN, "red": FRAME_INTERVAL_SECONDS_RED, "blue": 0.90178}[args.color]
        tiff_metadata = {}
        for site in ["ARV", "VEE", "BVR"]:
            if site in selected_sites:
                candidates = get_site_tiff_candidates(site, args.date, args.color, mission=args.mission)
                tiff_metadata[site] = build_tiff_metadata(candidates, frame_interval)

    traj_configs = trajectory_config_tuples(args.mission, date=args.date)
    if args.rocket is not None:
        traj_configs = [
            cfg
            for cfg in traj_configs
            if cfg[2].replace(".", "").endswith(args.rocket) or str(cfg[1]).endswith(args.rocket)
        ]
        if not traj_configs:
            ap.error(f"No trajectory is configured for --rocket {args.rocket}")
    traj_data = []
    for key, tag, label, path in traj_configs:
        lookup = build_traj_lookup(str(path), color=args.color, date=args.date)
        if inversion:
            apex = get_mission_apex(args.date)
            lookup["lats"], lookup["lons"], _ = apex.map_to_height(
                lookup["raw_lats"], lookup["raw_lons"], lookup["raw_alts_km"], args.mapping_altitude_km
            )
        lats, lons, flight_times = resample_traj_by_time(lookup, args.samples)
        launch_start = get_launch_start_from_traj_csv(str(path))
        launch_dt = parse_date_and_time(args.date, launch_start) if launch_start else None
        traj_data.append(
            {
                "key": key,
                "tag": tag,
                "label": label,
                "path": path,
                "lookup": lookup,
                "lats": lats,
                "lons": lons,
                "flight_times": flight_times,
                "launch_start": launch_start,
                "launch_dt": launch_dt,
                "cols": [],
            }
        )
    if args.mission == "GNEISS":
        plot_order = {"398": 0, "397": 1}
        traj_data.sort(key=lambda traj: plot_order.get(str(traj["tag"]), 99))

    if inversion:
        times = sample_inversion_series(args, traj_data, start_dt, end_dt, info)
    else:
        times = []
        calibration_cache = {}
        step_td = dt.timedelta(seconds=args.step)
        t = start_dt
        frame_idx = 0
        while t <= end_dt:
            time_arg = format_time_arg(t)
            imgs_calibrated = {}
            for site in ["ARV", "VEE", "BVR"]:
                if site not in selected_sites:
                    continue
                try:
                    im_raw, frame_info = load_tiff_frame_with_metadata(
                        site,
                        tiff_metadata.get(site, []),
                        t,
                        frame_interval=frame_interval,
                    )
                    calibrated, _background = calibrate_image_cached(
                        site,
                        im_raw,
                        skymaps[site]["mask"],
                        args.color,
                        frame_info["frame_time"],
                        calibration_cache,
                        edge_buffer_px=BACKGROUND_EDGE_BUFFER_PX,
                        elevation=skymaps[site]["elev"],
                    )
                    if calibrated is not None:
                        imgs_calibrated[site] = calibrated
                except Exception as exc:
                    print(f"{time_arg} {site}: frame load/calibration failed: {exc}")

            for traj in traj_data:
                profile, _site = build_combined_profile(
                    traj["lats"],
                    traj["lons"],
                    imgs_calibrated,
                    samplers,
                    selected_sites,
                )
                traj["cols"].append(profile)
            times.append(t)

            frame_idx += 1
            if frame_idx % 50 == 0:
                print(f"Processed {frame_idx} frames through {time_arg}")
            t += step_td

    for traj in traj_data:
        traj["img"] = np.column_stack(traj["cols"])
    finite_arrays = [traj["img"][np.isfinite(traj["img"])] for traj in traj_data]
    all_vals = np.concatenate(finite_arrays)
    if all_vals.size == 0:
        raise ValueError("No valid keogram brightness samples were found")
    pos_vals = all_vals[all_vals > 0]
    if pos_vals.size > 0:
        vmin = float(np.percentile(pos_vals, 1))
        vmax = float(np.percentile(pos_vals, 99))
    else:
        vmin = float(np.percentile(all_vals, 1))
        vmax = float(np.percentile(all_vals, 99))

    output_path = build_output_path(args.output, args.mission, args.date, args.start, args.end, args.color)
    fig_height = 5 if len(traj_data) == 1 else 5 * len(traj_data)
    fig, axes = plt.subplots(len(traj_data), 1, figsize=(14, fig_height), sharex=True, constrained_layout=True)
    if len(traj_data) == 1:
        axes = [axes]
    log_norm = mpl.colors.LogNorm(vmin=max(vmin, 1e-6), vmax=max(vmax, max(vmin, 1e-6) * 1.0001))

    panels = []
    for ax, traj in zip(axes, traj_data):
        if traj["launch_dt"] is None:
            line_y = np.full(len(times), np.nan, dtype=float)
            y_bounds = (0.0, float(traj["flight_times"][-1]))
        else:
            line_y = build_flight_time_line(times, traj["launch_dt"], traj["lookup"])
            y_bounds = compute_flight_time_bounds(start_dt, end_dt, traj["launch_dt"], traj["lookup"])
        y_bounds = (
            y_bounds[0] if args.ymin is None else args.ymin,
            y_bounds[1] if args.ymax is None else args.ymax,
        )
        if y_bounds[0] >= y_bounds[1]:
            ap.error(f"Invalid flight-time limits for rocket {traj['tag']}: {y_bounds}; require ymin < ymax")
        panels.append(
            (
                ax,
                traj["img"],
                traj["flight_times"],
                line_y,
                y_bounds,
                f"{traj['tag']} {args.color} Trajectory Keogram" + (f"\n{args.inversion_h5.name}" if inversion else ""),
                traj["launch_start"],
                traj["tag"],
            )
        )
    image_handle = None
    tg_dt = tg_reference_datetime(args.mission, args.date)
    time_since_tg = np.asarray([(time - tg_dt).total_seconds() for time in times], dtype=float)
    x_min = (start_dt - tg_dt).total_seconds()
    x_max = (end_dt - tg_dt).total_seconds()
    if x_min == x_max:
        pad = max(args.step, 1.0)
        x_min -= pad / 2.0
        x_max += pad / 2.0
    trajectory_line_colors = {
        "397": "tab:blue",
        "398": "tab:orange",
    }
    image_cmap = choose_image_cmap("viridis" if inversion else "", args.color)
    for ax, img, flight_times, line_y, y_bounds, title, launch_start, tag in panels:
        y_min, y_max = y_bounds
        start_idx = int(np.searchsorted(flight_times, y_min, side="left"))
        end_idx = int(np.searchsorted(flight_times, y_max, side="right"))
        start_idx = max(0, min(start_idx, len(flight_times) - 1))
        end_idx = max(start_idx + 1, min(end_idx, len(flight_times)))
        img_to_plot = img[start_idx:end_idx, :]
        flight_times_to_plot = flight_times[start_idx:end_idx]
        # Keep image rows at their sampled flight times when changing view limits.
        half_step = float(flight_times[1] - flight_times[0]) / 2
        extent = [x_min, x_max, float(flight_times_to_plot[0]) - half_step,
                  float(flight_times_to_plot[-1]) + half_step]
        image_handle = ax.imshow(
            img_to_plot,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap=image_cmap,
            norm=log_norm,
        )
        ax.set_title(f"{title}")
        ax.set_ylabel("Flight Time Since Launch (s)")
        valid_line = np.isfinite(line_y) & (line_y >= y_min) & (line_y <= y_max)
        if np.any(valid_line):
            ax.plot(
                time_since_tg[valid_line],
                line_y[valid_line],
                color=trajectory_line_colors.get(str(tag), "#ff3b30"),
                linewidth=1.4,
                alpha=1.0,
                label=f"{tag} trajectory",
            )
            ax.legend(loc="upper right")
        ax.set_ylim(float(y_min), float(y_max))

    axes[-1].set_xlabel("Time since TG (s)")

    cbar = fig.colorbar(image_handle, ax=axes, orientation="vertical", shrink=0.95)
    cbar.set_label(quantity_label(args.color))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    data_output_path = build_data_output_path(args.data_output, output_path)
    maglat_by_tag = None
    if args.mission == "GNEISS":
        maglat_lookup = load_gneiss_maglat_lookup()
        maglat_by_tag = interpolate_maglat_arrays(time_since_tg, [panel[-1] for panel in panels], maglat_lookup)
    source_data_files = [Path(traj["path"]).name for traj in traj_data]
    if inversion:
        source_data_files.append(str(args.inversion_h5))
    save_keogram_data(
        data_output_path,
        args,
        panels,
        time_since_tg,
        x_min,
        x_max,
        vmin,
        vmax,
        source_data_files,
        maglat_by_tag=maglat_by_tag,
    )
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved keogram to {output_path}")
    if maglat_by_tag is not None:
        plot_maglat_keogram(build_maglat_output_path(output_path), panels, maglat_by_tag, log_norm, args.color)


if __name__ == "__main__":
    main()
