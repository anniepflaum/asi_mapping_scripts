#!/usr/bin/env python3
"""
Run map_asi_archive.py repeatedly over a requested time range.

Example:
    python3 map_asi_archive_series.py \
      --rocket 397 \
      --step 10 \
      --sites ARV BVR VEE \
      --color green \
      --bounds -150 -142 65 69 \
      --plot-ipps
"""

import argparse
import datetime as dt
import io
import math
import multiprocessing
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import shutil
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

from core.constants import NORMALIZATION_LOWER_PERCENTILE, NORMALIZATION_UPPER_PERCENTILE
from core.series_utils import count_steps, format_time_arg, print_progress
from core.time_utils import parse_date_and_time, parse_hhmmss_fractional, sanitize_time_for_filename
from core.missions import default_sites, default_time_range, mission_output_dir, resolve_mission_and_date, validate_color_and_sites
import map_asi_archive


from core.missions import output_date_prefix


def clear_progress_line():
    cols = shutil.get_terminal_size(fallback=(80, 24)).columns
    sys.stdout.write("\r" + (" " * max(cols - 1, 1)) + "\r")
    sys.stdout.flush()


def format_step_token(step_seconds):
    return str(step_seconds).replace(".", "p").rstrip("0").rstrip("p")


def wavelength_token(color, red_wavelength="6300"):
    if str(color).lower() == "blue":
        return "427p8nm"
    if str(color).lower() == "green":
        return "557p7nm"
    if str(color).lower() == "red":
        red_tokens = {
            "6300": "630nm",
            "8446": "844p6nm",
        }
        return red_tokens.get(str(red_wavelength), f"{str(red_wavelength).replace('.', 'p')}nm")
    return str(color).lower()


def effective_sites(args):
    if args.sites is not None:
        sites = [site.upper() for site in args.sites]
    else:
        sites = default_sites(args.mission)
    return sorted(sites)


def series_output_dir(args):
    sites_str = "_".join(effective_sites(args))
    start_token = sanitize_time_for_filename(args.start)
    end_token = sanitize_time_for_filename(args.end)
    step_token = format_step_token(args.step)
    folder_name = f"{wavelength_token(args.color, args.red_wavelength)}_{sites_str}_{output_date_prefix(args.mission, args.date)}{start_token}_to_{end_token}_step_{step_token}"
    if args.featherplot:
        folder_name += f"_{args.featherplot.replace('-', '_')}_feather"
    if args.plot_ipps:
        folder_name += "_ipps"
    return mission_output_dir(args.mission, color=args.color, date=args.date) / folder_name


def frame_output_path(args, time_arg):
    sites_str = "_".join(effective_sites(args))
    feather_suffix = f"_{args.featherplot.replace('-', '_')}_feather" if args.featherplot else ""
    time_token = sanitize_time_for_filename(time_arg)
    render_suffix = "" if args.render_mode == "auto" else f"_{args.render_mode}"
    if args.color in {"Q", "E0"}:
        return mission_output_dir(args.mission, color=args.color, date=args.date) / f"inversion_{args.color}{feather_suffix}_{sites_str}_{time_token}.png"
    filename = (
        f"calibrated_{args.color}{feather_suffix}_{sites_str}_{output_date_prefix(args.mission, args.date)}{time_token}"
        f"{render_suffix}.png"
    )
    return mission_output_dir(args.mission, color=args.color, date=args.date) / filename


def move_frame_to_series_dir(args, time_arg, output_dir, source_path=None):
    source_path = Path(source_path) if source_path is not None else frame_output_path(args, time_arg)
    if not source_path.exists():
        raise FileNotFoundError(f"Expected mapped frame was not created: {source_path}")
    destination_path = output_dir / source_path.name
    if destination_path.exists():
        destination_path.unlink()
    shutil.move(str(source_path), str(destination_path))
    return destination_path


def build_map_args(args, time_arg):
    map_args = [
        "--time",
        time_arg,
        "--date",
        args.date,
        "--mission",
        args.mission,
        "--color",
        args.color,
        "--red-wavelength",
        args.red_wavelength,
        "--colorbar-scale",
        args.colorbar_scale,
        "--vmax",
        str(args.vmax),
        "--render-mode",
        args.render_mode,
    ]
    if args.color in {"Q", "E0"}:
        map_args.extend(["--inversion-h5", str(args.inversion_h5)])
    if args.rocket is not None:
        map_args.extend(["--rocket", args.rocket])
    if args.sites is not None:
        map_args.extend(["--sites", *args.sites])
    if args.no_shared_norm:
        map_args.append("--no-shared-norm")
    if args.bounds is not None:
        map_args.extend(["--bounds", *(str(v) for v in args.bounds)])
    if args.pretty:
        map_args.append("--pretty")
    if args.plot_receivers:
        map_args.append("--plot-receivers")
    if args.plot_ipps:
        map_args.append("--plot-ipps")
    if args.hide_traj:
        map_args.append("--hide-traj")
    if args.plot_geodetic_traj:
        map_args.append("--plot-geodetic-traj")
    if args.featherplot:
        map_args.extend([f"--{args.featherplot}-featherplot", "--featherplot-highlight-count", str(max(1, math.ceil(args.step)))])
    if args.plot_ezie:
        map_args.append("--plot-ezie")
    return map_args


def render_series_frame(args, time_arg, output_dir):
    """Render in an isolated process, retaining caches for its subsequent frames."""
    stdout, stderr = io.StringIO(), io.StringIO()
    try:
        with redirect_stdout(stdout), redirect_stderr(stderr):
            source_path = map_asi_archive.main(build_map_args(args, time_arg))
            destination = move_frame_to_series_dir(args, time_arg, output_dir, source_path)
    except (Exception, SystemExit):
        raise RuntimeError(
            f"Frame {time_arg} failed:\n{stdout.getvalue()}{stderr.getvalue()}"
            f"\n{traceback.format_exc()}"
        ) from None
    return time_arg, destination, stdout.getvalue(), stderr.getvalue()


def completed_frames(args, times, output_dir):
    workers = min(args.workers, len(times))
    if workers == 1:
        for time_arg in times:
            yield render_series_frame(args, time_arg, output_dir)
        return
    # Spawn avoids sharing Matplotlib and native-library state across processes.
    # Limit native math threads so each process does not occupy every CPU.
    thread_vars = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    previous = {name: os.environ.get(name) for name in thread_vars}
    try:
        for name in thread_vars:
            os.environ[name] = "1"
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(render_series_frame, args, time_arg, output_dir) for time_arg in times]
            try:
                for future in as_completed(futures):
                    yield future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="20260210", help="UTC image date in YYYYMMDD format (default: 20260210)")
    ap.add_argument("--rocket", choices=["397", "398", "380", "381"], default=None, help="Rocket ID used to select the ASI image date")
    ap.add_argument("--start", default=None, help="Start time HHMMSS(.fraction); defaults to mission rocket window")
    ap.add_argument("--end", default=None, help="End time HHMMSS(.fraction); defaults to mission rocket window")
    ap.add_argument("--workers", type=int, default=4, help="Parallel frame processes (default: 4); use 1 for serial rendering")
    ap.add_argument("--step", type=float, default=10.0, help="Cadence in seconds")
    ap.add_argument("--sites", nargs="*", default=None, help="Sites to pass to map_asi_archive.py")
    ap.add_argument("--mission", choices=["GNEISS", "GIRAFF"], default=None, help="Mission dataset to use")
    ap.add_argument("--color", type=lambda value: {"q": "Q", "e0": "E0", "rbg": "rgb"}.get(value.lower(), value.lower()), choices=["green", "red", "blue", "rgb", "Q", "E0"], default="green", help="ASI channel or saved GNEISS inversion Q (mW/m²) / E0 (eV); q/e0 accepted; rgb (alias rbg): red 180 km via Apex to 110 km, green/blue 110 km")
    ap.add_argument("--inversion-h5", type=Path, default=Path("/Users/anniepflaum/lab317/asispectralinversion/outputs/gneiss_rgb_095000_103000_step0.9s.h5"), help="Saved combined inversion for Q/E0")
    ap.add_argument("--red-wavelength", choices=["6300", "8446"], default="6300", help="Red-channel wavelength directory to pass through to map_asi_archive.py")
    ap.add_argument(
        "--bounds",
        nargs="+",
        metavar="BOUND",
        default=None,
        help="Optional map bounds: lon_min lon_max lat_min lat_max, or 'traj' to use the map_asi_archive.py preset",
    )
    ap.add_argument("--colorbar-scale", choices=["linear", "log"], default="log", help="Colorbar scaling")
    ap.add_argument("--vmax", type=float, default=NORMALIZATION_UPPER_PERCENTILE, help="Upper percentile used as vmax for downstream ASI normalization")
    ap.add_argument(
        "--no-shared-norm",
        dest="no_shared_norm",
        action="store_true",
        default=False,
        help="Disable cross-site shared brightness normalization in downstream map calls",
    )
    ap.add_argument("--pretty", action="store_true", help="Use Cartopy plotting")
    ap.add_argument("--plot-receivers", action="store_true", help="Pass --plot-receivers through to map_asi_archive.py")
    ap.add_argument("--plot-ipps", action="store_true", help="Pass --plot-ipps through to map_asi_archive.py")
    ap.add_argument("--hide-traj", action="store_true", help="Hide trajectory lines, payload markers, and the legend")
    ap.add_argument("--plot-geodetic-traj", action="store_true", help="Pass --plot-geodetic-traj through to map_asi_archive.py")
    feathers = ap.add_mutually_exclusive_group()
    feathers.add_argument("--e-b-featherplot", dest="featherplot", action="store_const", const="e-b", help="Overlay ExB feathers; highlight step nearest vectors per rocket")
    feathers.add_argument("--delta-b-featherplot", dest="featherplot", action="store_const", const="delta-b", help="Overlay delta-B feathers; highlight step nearest vectors per rocket")
    ap.add_argument("--plot-ezie", action="store_true", help="Pass --plot-ezie through to map_asi_archive.py")
    ap.add_argument(
        "--render-mode",
        choices=["auto", "pcolor", "pcolormesh", "points", "regrid"],
        default="pcolormesh",
        help="ASI rendering method passed to map_asi_archive.py (default: pcolormesh)",
    )
    ap.add_argument(
        "--verbose",
        action="store_true",
        help="Print the detailed map_asi_archive.py log for every frame",
    )
    args = ap.parse_args()
    try:
        args.mission, _ = resolve_mission_and_date(args.mission, args.rocket)
        if len(args.date) != 8 or not args.date.isdigit():
            raise ValueError("--date must be a valid YYYYMMDD date")
        dt.datetime.strptime(args.date, "%Y%m%d")
    except ValueError as exc:
        ap.error(str(exc))
    if args.color in {"Q", "E0"} and args.mission != "GNEISS":
        ap.error("Q/E0 require --mission GNEISS")
    if args.color in {"blue", "rgb"}:
        sites = args.sites if args.sites is not None else default_sites(args.mission)
        if args.mission != "GNEISS" or not set(map(str.upper, sites)).issubset({"ARV", "BVR", "VEE"}):
            ap.error("--color blue/rgb currently supports only --mission GNEISS with sites ARV, BVR, VEE")
    if not (NORMALIZATION_LOWER_PERCENTILE < args.vmax <= 100):
        ap.error(f"--vmax must be > {NORMALIZATION_LOWER_PERCENTILE:g} and <= 100")
    default_start, default_end = default_time_range(
        args.mission,
        args.date,
        rocket_tags=[args.rocket] if args.rocket is not None else None,
    )
    if args.start is None:
        args.start = default_start
    if args.end is None:
        args.end = default_end
    if args.sites is not None:
        validate_color_and_sites(ap, args.mission, args.color, args.sites, giraff_message_site="VEE TIFFs and PKR PNGs")
    else:
        validate_color_and_sites(ap, args.mission, args.color, default_sites(args.mission), giraff_message_site="VEE TIFFs and PKR PNGs")

    try:
        parse_hhmmss_fractional(args.start)
        parse_hhmmss_fractional(args.end)
    except ValueError as exc:
        ap.error(str(exc))
    if args.workers < 1:
        ap.error("--workers must be >= 1")
    if args.step <= 0:
        ap.error("--step must be > 0")
    if args.bounds is not None and args.bounds != ["traj"]:
        if len(args.bounds) != 4:
            ap.error("--bounds requires 'traj' or four numbers: LON_MIN LON_MAX LAT_MIN LAT_MAX")
        try:
            args.bounds = [float(value) for value in args.bounds]
        except ValueError:
            ap.error("--bounds requires 'traj' or four numbers: LON_MIN LON_MAX LAT_MIN LAT_MAX")
        lon_min, lon_max, lat_min, lat_max = args.bounds
        if lon_min >= lon_max or lat_min >= lat_max:
            ap.error("--bounds must satisfy LON_MIN < LON_MAX and LAT_MIN < LAT_MAX")

    start_dt = parse_date_and_time(args.date, args.start)
    end_dt = parse_date_and_time(args.date, args.end)
    if end_dt < start_dt:
        ap.error("--end must be >= --start")

    total_steps = count_steps(start_dt, end_dt, args.step)
    output_dir = series_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving series frames to {output_dir}")

    times = []
    step_td = dt.timedelta(seconds=args.step)
    if step_td <= dt.timedelta(0):
        ap.error("--step must be at least one microsecond")
    t = start_dt
    while t <= end_dt:
        times.append(format_time_arg(t))
        t += step_td
    if len(set(times)) != len(times):
        ap.error("--step produces duplicate frame timestamps; increase it")
    total_steps = len(times)
    print(f"Rendering {total_steps} frames with {min(args.workers, total_steps)} worker(s)")
    step_idx = 0
    print_progress(0, total_steps, times[0])
    try:
        for time_arg, destination_path, stdout, stderr in completed_frames(args, times, output_dir):
            if args.verbose:
                clear_progress_line()
                sys.stdout.write(stdout)
                sys.stderr.write(stderr)
                print(f"Moved frame to {destination_path}")
            step_idx += 1
            print_progress(step_idx, total_steps, time_arg)
    except BaseException:
        clear_progress_line()
        raise
    print(f"Saved {step_idx} frames to {output_dir}")


if __name__ == "__main__":
    main()
