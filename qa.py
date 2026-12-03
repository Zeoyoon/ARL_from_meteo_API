#!/usr/bin/env python3
"""Inspect HYSPLIT ARL record structure and run a small STILT binary smoke test."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pipeline as run
from pipeline import BBOX, PRODUCTS, ROOT, configure_from_manifest, levels_for, merra2_source_times, save_status, window


STILT_ROOT = ROOT.parent / "pySTILT"
DEMO = STILT_ROOT / "demo_project" / "simulations" / "by-id" / "gfs_202307151800_-105_40_X"
HYSPLIT = STILT_ROOT / "src" / "stilt" / "transport" / "hysplit"
SURFACE = {"SHGT", "PRSS", "T02M", "U10M", "V10M", "PBLH"}
UPPER = {"TEMP", "UWND", "VWND", "WWND"}


def config_path(folder, product):
    if product == "MERRA2":
        paths = sorted((folder / "convert").glob("*/METGRID.CFG"))
        return paths[0] if paths else folder / "convert" / "METGRID.CFG"
    if product == "ERA5":
        if levels_for("ERA5") != run.LEVELS:
            candidates = sorted((folder / "convert").glob("*/arldata.cfg"))
            candidates += [folder / "convert" / "arldata.cfg"]
            for path in candidates:
                if path.exists() and config_field(path.read_text(), "Numb Levels:") == len(levels_for("ERA5")) + 1:
                    return path
            return folder / "convert" / "missing_expanded_era5.cfg"
        if (folder / "convert" / "arldata.cfg").exists():
            return folder / "convert" / "arldata.cfg"
        paths = sorted((folder / "convert").glob("*/arldata.cfg"))
        return paths[0] if paths else folder / "convert" / "arldata.cfg"
    return folder / "convert" / "arldata.cfg"


def config_field(text, key):
    match = re.search(rf"^{re.escape(key)}\s+([-+]?\d+(?:\.\d+)?)\s*$", text, re.M)
    if not match:
        raise ValueError(f"Missing ARL config field: {key}")
    return float(match.group(1))


def inspect_arl(product, folder):
    arl = folder / f"{run.CASE}_{product}.ARL"
    cfg = config_path(folder, product)
    if not arl.exists() or not cfg.exists():
        raise FileNotFoundError(f"Missing {arl} or {cfg}")
    text = cfg.read_text()
    nx = int(config_field(text, "Numb X pt:"))
    ny = int(config_field(text, "Numb Y pt:"))
    nlev = int(config_field(text, "Numb Levels:"))
    south = config_field(text, "Sync Lat:")
    raw_west = config_field(text, "Sync Lon:")
    west = BBOX["west"] + ((raw_west - BBOX["west"] + 180) % 360) - 180
    dlat = config_field(text, "Ref Lat:")
    dlon = config_field(text, "Ref Lon:")
    if dlat <= 0 or dlon <= 0:
        raise ValueError(f"ARL grid spacing must be positive: {(dlat, dlon)}")
    north = south + (ny - 1) * dlat
    east = west + (nx - 1) * dlon
    if not (abs(BBOX["south"] - south) <= dlat + 0.01 and
            abs(BBOX["north"] - north) <= dlat + 0.01 and
            abs(BBOX["west"] - west) <= dlon + 0.01 and
            abs(BBOX["east"] - east) <= dlon + 0.01):
        raise ValueError(f"ARL geolocation mismatches configured bounds: {(south, north, west, east)}")
    if not (south <= run.RECEPTOR[0] <= north and west <= run.RECEPTOR[1] <= east):
        raise ValueError("Receptor lies outside ARL grid")
    levels = re.findall(r"^Level\s+\d+:.*$", text, re.M)
    if len(levels) != nlev:
        raise ValueError(f"ARL level count mismatch: {len(levels)} != {nlev}")
    fields = [set(re.findall(r"\b[A-Z][A-Z0-9]{3}\b", line)) for line in levels]
    if product != "MERRA2":
        pressures = [float(re.search(r"^Level\s+\d+:\s+([-+]?\d*\.?\d+)", line).group(1))
                     for line in levels[1:]]
        if [round(level) for level in pressures] != list(levels_for(product)):
            raise ValueError(f"ARL pressure levels are missing or out of order: {pressures}")
    if not SURFACE.issubset(fields[0]):
        raise ValueError(f"Missing surface fields: {sorted(SURFACE - fields[0])}")
    humidity = "SPHU" if "SPHU" in text else "RELH"
    required_upper = UPPER | ({"PRES", humidity} if product == "MERRA2" else {"HGTS", humidity})
    for index, field_set in enumerate(fields[1:], 1):
        if not required_upper.issubset(field_set):
            raise ValueError(f"Level {index} missing {sorted(required_upper - field_set)}")
    vars_per_record = [int(re.search(r"\s(\d+)\s+(?:[A-Z0-9]{4}\s*)+$", line).group(1)) for line in levels]
    record_bytes = 50 + nx * ny
    size = arl.stat().st_size
    expected = ([dt.replace(minute=0) for dt in merra2_source_times()]
                if product == "MERRA2" else window(1 if product == "ERA5" else 3))
    count = len(expected)
    if size % (record_bytes * count):
        raise ValueError(f"ARL size {size} is incompatible with {count} expected times")
    nrec = size // (record_bytes * count)
    nindex = nrec - sum(vars_per_record)
    if nindex < 1:
        raise ValueError(f"ARL has no index records: nindex={nindex}")
    timestep_bytes = record_bytes * nrec
    times = []
    with arl.open("rb") as stream:
        for index in range(count):
            stream.seek(index * timestep_bytes)
            label = stream.read(50).decode("ascii")
            if label[14:18] != "INDX":
                raise ValueError(f"Time {index} lacks INDX record: {label!r}")
            yy, mm, dd, hour = (int(label[a:b]) for a, b in ((0, 2), (2, 4), (4, 6), (6, 8)))
            times.append(datetime(2000 + yy, mm, dd, hour, tzinfo=timezone.utc))
    if times != sorted(set(times)):
        raise ValueError("ARL time labels are not strictly increasing")
    cadence = 1 if product == "ERA5" else 3
    if any(b - a != timedelta(hours=cadence) for a, b in zip(times, times[1:])):
        raise ValueError(f"ARL time labels have gaps or incorrect {cadence}h cadence")
    if times != expected:
        raise ValueError(f"ARL labels do not match the expected {product} UTC times")
    if times[0] > run.OVERPASS - timedelta(hours=24) or times[-1] < run.OVERPASS:
        raise ValueError("ARL time range does not cover backward 24h simulation")
    report = {"product": product, "passed": True, "arl_file": str(arl), "bytes": size,
              "records": count, "index_records_per_time": nindex,
              "levels": nlev - 1, "surface_fields": sorted(fields[0]),
              "upper_fields": sorted(fields[1]), "start_utc": times[0].isoformat(),
              "end_utc": times[-1].isoformat(), "bbox": [west, south, east, north],
              "pressure_levels_hpa": pressures if product != "MERRA2" else None}
    (folder / "qa.json").write_text(json.dumps(report, indent=2) + "\n")
    save_status(folder, qa="passed", qa_error=None)
    return report


def smoke(product, folder, release_height=None, hours=-24, model_top=25000):
    folder = folder.resolve()
    inspect_arl(product, folder)
    height = run.RECEPTOR[2] if release_height is None else float(release_height)
    if height < 0 or model_top <= height or hours >= 0:
        raise ValueError("Need nonnegative release height below model top and negative hours")
    work = (folder / "stilt_smoke" if release_height is None and hours == -24
            else folder / f"stilt_smoke_{int(height)}m_{abs(hours)}h")
    work.mkdir(exist_ok=True)
    for name in ("ASCDATA.CFG", "LANDUSE.ASC", "ROUGLEN.ASC", "TERRAIN.ASC"):
        link = work / name
        target = HYSPLIT / "data" / name
        if link.is_symlink() and link.resolve() != target.resolve():
            link.unlink()
        if not link.exists():
            link.symlink_to(target)
    shutil.copyfile(DEMO / "CONC.CFG", work / "CONC.CFG")
    setup = (DEMO / "SETUP.CFG").read_text().replace("NUMPAR=1000", "NUMPAR=20").replace("MAXPAR=1000", "MAXPAR=5000")
    (work / "SETUP.CFG").write_text(setup)
    met = folder / f"{run.CASE}_{product}.ARL"
    control = [run.OVERPASS.strftime("%y %m %d %H %M"), "1",
               f"{run.RECEPTOR[0]} {run.RECEPTOR[1]} {height}",
               str(hours), "0", str(float(model_top)), "1", f"{folder}/", met.name]
    control += (DEMO / "CONTROL").read_text().splitlines()[14:]
    (work / "CONTROL").write_text("\n".join(control) + "\n")
    for name in ("MESSAGE", "WARNING", "cdump", "PARTICLE.DAT", "PARTICLE_STILT.DAT"):
        (work / name).unlink(missing_ok=True)
    result = subprocess.run([str(HYSPLIT / "bin" / "linux_x64" / "hycs_std")], cwd=work,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    (work / "run.log").write_text(result.stdout)
    message = (work / "MESSAGE").read_text() if (work / "MESSAGE").exists() else ""
    warning = (work / "WARNING").read_text() if (work / "WARNING").exists() else ""
    if result.returncode or not (work / "cdump").exists() or (work / "cdump").stat().st_size == 0:
        raise RuntimeError(f"STILT/HYSPLIT smoke failed: {result.stdout[-1000:]} {message[-1000:]}")
    particle_file = work / "PARTICLE_STILT.DAT"
    if not particle_file.exists() or particle_file.stat().st_size == 0:
        raise RuntimeError("STILT/HYSPLIT smoke did not write particle trajectories")
    min_age = 0.0
    track_west, track_south = float("inf"), float("inf")
    track_east, track_north = float("-inf"), float("-inf")
    end_particles = set()
    with particle_file.open() as stream:
        next(stream)
        for line in stream:
            fields = line.split()
            if len(fields) < 4:
                continue
            age, ident, lon, lat = map(float, fields[:4])
            min_age = min(min_age, age)
            track_west, track_east = min(track_west, lon), max(track_east, lon)
            track_south, track_north = min(track_south, lat), max(track_north, lat)
            if age <= hours * 60:
                end_particles.add(int(ident))
    out_of_domain = "off spatial domain" in (message + warning).lower()
    full_duration = min_age <= hours * 60 and bool(end_particles)
    report = {"product": product, "passed": full_duration and not out_of_domain,
              "out_of_domain": out_of_domain, "cdump_bytes": (work / "cdump").stat().st_size,
              "particle_stilt_bytes": particle_file.stat().st_size,
              "minimum_particle_age_minutes": min_age, "particles_at_end": len(end_particles),
              "release_height_m": height, "hours": hours, "model_top_m": model_top,
              "trajectory_bbox": [track_west, track_south, track_east, track_north]}
    if release_height is None and hours == -24:
        report["particles_at_minus_24h"] = len(end_particles)
    report_path = (folder / "smoke.json" if release_height is None and hours == -24
                   else folder / f"{work.name}.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if release_height is None and hours == -24:
        save_status(folder, stilt_smoke="out_of_domain" if out_of_domain else
                    "passed" if full_duration else "incomplete_duration")
    return report


def smoke_trials(product, folder, count, release_height=None, hours=-24, model_top=25000):
    if count < 1:
        raise ValueError("Smoke trial count must be positive")
    folder = folder.resolve()
    reports = []
    for index in range(1, count + 1):
        report = smoke(product, folder, release_height, hours, model_top)
        reports.append({"trial": index, **report})
        work = (folder / "stilt_smoke" if release_height is None and hours == -24
                else folder / f"stilt_smoke_{int(release_height)}m_{abs(hours)}h")
        for name in ("MESSAGE", "WARNING", "run.log"):
            source = work / name
            if source.exists():
                shutil.copyfile(source, work / f"trial_{index:02d}.{name}")
    all_passed = all(report["passed"] for report in reports)
    result = {"product": product, "passed": all_passed, "trials": reports}
    report_path = (folder / "smoke_trials.json" if release_height is None and hours == -24
                   else folder / f"{work.name}_trials.json")
    report_path.write_text(json.dumps(result, indent=2) + "\n")
    if release_height is None and hours == -24:
        save_status(folder, stilt_smoke="passed" if all_passed else "out_of_domain"
                    if any(r["out_of_domain"] for r in reports) else "incomplete_duration")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "smoke"))
    parser.add_argument("product", choices=PRODUCTS)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs" / run.CASE)
    parser.add_argument("--trials", type=int, default=1,
                        help="Number of independent STILT smoke runs (smoke command only)")
    parser.add_argument("--release-height", type=float,
                        help="Test an actual high-altitude release in meters AGL")
    parser.add_argument("--hours", type=int, default=-24)
    parser.add_argument("--model-top", type=float, default=25000)
    args = parser.parse_args(argv)
    configure_from_manifest(args.output_root)
    folder = args.output_root / args.product
    try:
        report = (inspect_arl(args.product, folder) if args.command == "inspect" else
                  smoke_trials(args.product, folder, args.trials,
                               args.release_height, args.hours, args.model_top)
                  if args.trials > 1 else
                  smoke(args.product, folder, args.release_height, args.hours, args.model_top))
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
    except Exception as exc:
        save_status(folder, qa="failed" if args.command == "inspect" else "not_passed", qa_error=str(exc))
        raise


if __name__ == "__main__":
    main()
