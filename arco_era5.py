#!/usr/bin/env python3
"""Fetch an urban ERA5 window from public ARCO Zarr and encode regional GRIB2.

Run with `.venv312/bin/python -B arco_era5.py` when CDS is stalled. This is
ERA5 regridded to 0.25 degrees by the public ARCO project, not CDS GRIB1.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

from convert import write_message
import pipeline as run
from pipeline import BBOX, LEVELS, ROOT, configure_from_manifest, iso, levels_for, save_status, window


ARCO = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
UPPER = {
    "gh": ("geopotential", "m**2 s**-2", 1 / 9.80665),
    "t": ("temperature", "K", 1.0),
    "u": ("u_component_of_wind", "m s**-1", 1.0),
    "v": ("v_component_of_wind", "m s**-1", 1.0),
    "w": ("vertical_velocity", "Pa s**-1", 1.0),
    "q": ("specific_humidity", "kg kg**-1", 1.0),
}
SURFACE = {
    "orog": ("geopotential_at_surface", "m**2 s**-2", 1 / 9.80665),
    "sp": ("surface_pressure", "Pa", 1.0),
    "2t": ("2m_temperature", "K", 1.0),
    "10u": ("10m_u_component_of_wind", "m s**-1", 1.0),
    "10v": ("10m_v_component_of_wind", "m s**-1", 1.0),
    "blh": ("boundary_layer_height", "m", 1.0),
}


def region_slices():
    north = np.floor(BBOX["north"] * 4) / 4
    south = np.ceil(BBOX["south"] * 4) / 4
    west = np.ceil(BBOX["west"] * 4) / 4
    east = np.floor(BBOX["east"] * 4) / 4
    shape = (round((north - south) / 0.25) + 1,
             round((east - west) / 0.25) + 1)
    return slice(north, south), slice(west, east), shape


def select_region(ds, lat_slice, lon_slice):
    subset = ds.sel(latitude=lat_slice)
    west, east = lon_slice.start, lon_slice.stop
    source_lon = np.asarray(ds.longitude.values)
    if source_lon.min() >= 0 and source_lon.max() > 180:
        if west < 0 < east:
            left = subset.sel(longitude=slice(west + 360, 360))
            right = subset.sel(longitude=slice(0, east))
            subset = xr.concat((left, right), dim="longitude")
        else:
            offset = 360 if east <= 0 else 0
            subset = subset.sel(longitude=slice(west + offset, east + offset))
        subset = subset.assign_coords(longitude=((subset.longitude + 180) % 360) - 180)
    else:
        subset = subset.sel(longitude=lon_slice)
    return subset


def plane(data, source_name, expected_unit, factor, shape):
    if data.attrs.get("units") != expected_unit:
        raise ValueError(f"ARCO {source_name} units {data.attrs.get('units')!r} != {expected_unit}")
    values = np.asarray(data.values, dtype=np.float64) * factor
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"ARCO {source_name} is not a finite {shape} configured grid")
    return values


def encode_hour(ds, dt, target, levels=LEVELS):
    lat_slice, lon_slice, shape = region_slices()
    subset = select_region(ds[[spec[0] for spec in (*UPPER.values(), *SURFACE.values())]].sel(
        time=np.datetime64(dt.replace(tzinfo=None)), level=list(levels)),
        lat_slice, lon_slice).load()
    lat = np.asarray(subset.latitude.values, dtype=float)
    lon = np.asarray(subset.longitude.values, dtype=float)
    if (len(lat) != shape[0] or len(lon) != shape[1] or
            not np.allclose(np.diff(lat), -0.25)
            or not np.allclose(np.diff(lon), 0.25)):
        raise ValueError(f"ARCO grid spacing mismatch at {iso(dt)}")
    partial = target.with_suffix(".tmp.grib2")
    with partial.open("wb") as output:
        # api2arl_v6 indexes GRIB pressure messages from top to bottom.
        for level in reversed(levels):
            for short, (source, expected_unit, factor) in UPPER.items():
                values = plane(subset[source].sel(level=level), source, expected_unit, factor, shape)
                write_message(output, short, dt, lat, lon, values, level)
        for short, (source, expected_unit, factor) in SURFACE.items():
            values = plane(subset[source], source, expected_unit, factor, shape)
            write_message(output, short, dt, lat, lon, values)
    if partial.stat().st_size < 1000:
        raise ValueError(f"ARCO GRIB output too small at {iso(dt)}")
    partial.replace(target)


def encode_surface_patch(ds, dt, target):
    lat_slice, lon_slice, shape = region_slices()
    names = [SURFACE[key][0] for key in ("orog", "blh")]
    subset = select_region(ds[names].sel(time=np.datetime64(dt.replace(tzinfo=None))),
                           lat_slice, lon_slice).load()
    lat = np.asarray(subset.latitude.values, dtype=float)
    lon = np.asarray(subset.longitude.values, dtype=float)
    partial = target.with_suffix(".tmp.grib2")
    with partial.open("wb") as output:
        for short in ("orog", "blh"):
            source, expected_unit, factor = SURFACE[short]
            write_message(output, short, dt, lat, lon,
                          plane(subset[source], source, expected_unit, factor, shape))
    partial.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs" / run.CASE)
    parser.add_argument("--high-levels", action="store_true",
                        help="Encode all pressure levels used by the expanded ERA5 ARL profile")
    args = parser.parse_args()
    configure_from_manifest(args.output_root)
    folder = args.output_root / "ERA5"
    folder.mkdir(parents=True, exist_ok=True)
    ds = xr.open_zarr(ARCO, chunks=None, storage_options={"token": "anon"})
    try:
        outputs = []
        for dt in window(1):
            suffix = "_high" if args.high_levels else ""
            target = folder / f"era5_arco_{dt:%Y%m%d%H}{suffix}.grib2"
            if not target.exists() or target.stat().st_size < 1000:
                encode_hour(ds, dt, target, levels_for("ERA5") if args.high_levels else LEVELS)
            outputs.append(str(target))
            print(f"ARCO ERA5 {iso(dt)} done", flush=True)
        for dt in sorted(set(window(3)) - set(window(1))):
            target = folder / f"era5_arco_{dt:%Y%m%d%H}.grib2"
            if not target.exists() or target.stat().st_size < 1000:
                encode_surface_patch(ds, dt, target)
            outputs.append(str(target))
            print(f"ARCO ERA5 IFS edge patch {iso(dt)} done", flush=True)
        save_status(folder, download="passed", download_source="ARCO-ERA5 Zarr v3",
                    file_count=len(outputs), arco_download=None, arco_source=None,
                    arco_files=None, error=None, traceback=None)
    finally:
        ds.close()


if __name__ == "__main__":
    main()
