#!/usr/bin/env python3
"""Encode regional NetCDF to GRIB2 and run the bundled HYSPLIT converter."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import eccodes as ec
import numpy as np
import xarray as xr

import pipeline as run
from pipeline import BBOX, LEVELS, ROOT, configure_from_manifest, levels_for, save_status, window


FNL_3D = {
    "gh": ("Geopotential_height_isobaric", "gpm"),
    "t": ("Temperature_isobaric", "K"),
    "u": ("u-component_of_wind_isobaric", "m/s"),
    "v": ("v-component_of_wind_isobaric", "m/s"),
    "w": ("Vertical_velocity_pressure_isobaric", "Pa/s"),
    "r": ("Relative_humidity_isobaric", "%"),
}
FNL_SFC = {
    "orog": ("Geopotential_height_surface", "gpm"),
    "sp": ("Pressure_surface", "Pa"),
    "2t": ("Temperature_height_above_ground", "K", "height_above_ground3", 2),
    "10u": ("u-component_of_wind_height_above_ground", "m/s", "height_above_ground2", 10),
    "10v": ("v-component_of_wind_height_above_ground", "m/s", "height_above_ground2", 10),
    "blh": ("Planetary_Boundary_Layer_Height_surface", "m"),
}
def fnl_grid():
    return {edge: round(float(BBOX[edge]) * 4) / 4
            for edge in ("north", "south", "west", "east")}


def unit(da, expected):
    got = da.attrs.get("units", "").replace(" ", "")
    choices = {"m/s": {"m/s", "ms-1", "ms**-1"}, "Pa/s": {"Pa/s", "Pas-1", "Pas**-1"},
               "gpm": {"gpm", "m"}, "K": {"K"}, "Pa": {"Pa"}, "%": {"%"}, "m": {"m"}}
    if got not in choices[expected]:
        raise ValueError(f"{da.name}: expected {expected}, got {da.attrs.get('units')!r}")


def sorted_plane(da, latitude="latitude", longitude="longitude"):
    da = da.squeeze(drop=True).transpose(latitude, longitude)
    lat = np.asarray(da[latitude].values, dtype=float)
    lon = np.asarray(da[longitude].values, dtype=float)
    if np.any(np.diff(lon) <= 0):
        raise ValueError(f"{da.name}: longitude must increase")
    if np.any(np.diff(lat) >= 0):
        da = da.sortby(latitude, ascending=False)
        lat = np.asarray(da[latitude].values, dtype=float)
    if np.any(np.diff(lat) >= 0):
        raise ValueError(f"{da.name}: latitude must decrease")
    values = np.asarray(da.values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{da.name}: nonfinite cells={np.size(values)-np.isfinite(values).sum()}")
    return lat, lon, values


def write_message(output, short_name, dt, lat, lon, values, level=None):
    sample = "regular_ll_pl_grib2" if level is not None else "regular_ll_sfc_grib2"
    handle = ec.codes_grib_new_from_samples(sample)
    try:
        ec.codes_set(handle, "centre", "ecmf")
        ec.codes_set(handle, "tablesVersion", 31)
        ec.codes_set(handle, "shortName", short_name)
        if level is not None:
            ec.codes_set(handle, "typeOfLevel", "isobaricInhPa")
            ec.codes_set(handle, "level", int(level))
        ec.codes_set(handle, "dataDate", int(dt.strftime("%Y%m%d")))
        ec.codes_set(handle, "dataTime", int(dt.strftime("%H%M")))
        ec.codes_set(handle, "step", 0)
        ec.codes_set(handle, "Ni", len(lon))
        ec.codes_set(handle, "Nj", len(lat))
        ec.codes_set(handle, "latitudeOfFirstGridPointInDegrees", float(lat[0]))
        ec.codes_set(handle, "longitudeOfFirstGridPointInDegrees", float(lon[0] % 360))
        ec.codes_set(handle, "latitudeOfLastGridPointInDegrees", float(lat[-1]))
        ec.codes_set(handle, "longitudeOfLastGridPointInDegrees", float(lon[-1] % 360))
        ec.codes_set(handle, "iDirectionIncrementInDegrees", float(np.median(np.diff(lon))))
        ec.codes_set(handle, "jDirectionIncrementInDegrees", float(-np.median(np.diff(lat))))
        ec.codes_set(handle, "jScansPositively", 0)
        ec.codes_set(handle, "iScansNegatively", 0)
        ec.codes_set_values(handle, values.reshape(-1))
        ec.codes_write(handle, output)
    finally:
        ec.codes_release(handle)


def encode_fnl(source, target, dt):
    with xr.open_dataset(source) as opened, target.open("wb") as output:
        ds = opened.assign_coords(longitude=((opened.longitude + 180) % 360) - 180).sortby("longitude")
        grid = fnl_grid()
        expected_lat = np.arange(grid["north"], grid["south"] - 0.001, -0.25)
        expected_lon = np.arange(grid["west"], grid["east"] + 0.001, 0.25)
        if not (np.array_equal(ds.latitude.values, expected_lat) and
                np.array_equal(ds.longitude.values, expected_lon)):
            raise ValueError("FNL NCSS grid differs from the configured domain")
        if set(round(float(v)) for v in ds.isobaric.values) < {100 * x for x in levels_for("FNL")}:
            raise ValueError("FNL source lacks requested pressure levels")
        # Match the top-to-bottom message order of native FNL GRIB for api2arl_v6.
        for level in reversed(levels_for("FNL")):
            for grib_name, (source_name, expected_unit) in FNL_3D.items():
                da = ds[source_name].sel(isobaric=level * 100)
                unit(da, expected_unit)
                lat, lon, values = sorted_plane(da)
                write_message(output, grib_name, dt, lat, lon, values, level)
        for grib_name, spec in FNL_SFC.items():
            source_name, expected_unit = spec[:2]
            da = ds[source_name]
            if len(spec) == 4:
                dimension, height = spec[2:]
                da = da.sel({dimension: height})
            unit(da, expected_unit)
            lat, lon, values = sorted_plane(da)
            write_message(output, grib_name, dt, lat, lon, values)


def encode_geosfp(source, target, dt):
    upper = {"gh": "h", "t": "t", "u": "u", "v": "v", "w": "omega", "r": "rh"}
    surface = {"sp": "ps", "2t": "t2m", "10u": "u10m", "10v": "v10m", "blh": "pblh"}
    with xr.open_dataset(source) as ds, target.open("wb") as output:
        missing = set(upper.values()) | set(surface.values()) | {"phis"}
        if missing - set(ds.data_vars):
            raise ValueError(f"GEOS-FP missing required fields: {sorted(missing - set(ds.data_vars))}")
        if set(float(x) for x in LEVELS) - set(float(x) for x in ds.lev.values):
            raise ValueError("GEOS-FP missing a requested pressure level")
        filled = {}
        for grib_name, source_name in upper.items():
            cube = np.asarray(ds[source_name].sel(lev=list(LEVELS)).transpose("lev", "lat", "lon").values,
                              dtype=np.float64).copy()
            filled[grib_name] = int((~np.isfinite(cube)).sum())
            for index in range(len(LEVELS) - 2, -1, -1):
                cube[index] = np.where(np.isfinite(cube[index]), cube[index], cube[index + 1])
            if not np.isfinite(cube).all():
                raise ValueError(f"GEOS-FP {source_name} missing values above all requested levels")
            for index in range(len(LEVELS) - 1, -1, -1):
                level = LEVELS[index]
                plane = xr.DataArray(cube[index], coords={"lat": ds.lat, "lon": ds.lon},
                                     dims=("lat", "lon"), name=source_name)
                lat, lon, values = sorted_plane(plane, "lat", "lon")
                if grib_name == "r":
                    if values.min() < 0 or values.max() > 1.5:
                        raise ValueError("GEOS-FP RH is not the documented 0-1 fraction")
                    values = values * 100.0
                write_message(output, grib_name, dt, lat, lon, values, level)
        for grib_name, source_name in surface.items():
            lat, lon, values = sorted_plane(ds[source_name], "lat", "lon")
            write_message(output, grib_name, dt, lat, lon, values)
        lat, lon, phis = sorted_plane(ds.phis, "lat", "lon")
        if phis.min() < -1000 or phis.max() > 90000:
            raise ValueError("GEOS-FP PHIS range is implausible for surface geopotential")
        write_message(output, "orog", dt, lat, lon, phis / 9.80665)
    target.with_suffix(".fill.json").write_text(json.dumps(filled, indent=2) + "\n")


def regular_grid(handle):
    ni = int(ec.codes_get(handle, "Ni"))
    nj = int(ec.codes_get(handle, "Nj"))
    if int(ec.codes_get(handle, "iScansNegatively")) or int(ec.codes_get(handle, "jScansPositively")):
        raise ValueError("Unsupported GRIB scanning order; expected eastward, north-to-south")
    west = float(ec.codes_get(handle, "longitudeOfFirstGridPointInDegrees"))
    north = float(ec.codes_get(handle, "latitudeOfFirstGridPointInDegrees"))
    dx = float(ec.codes_get(handle, "iDirectionIncrementInDegrees"))
    dy = float(ec.codes_get(handle, "jDirectionIncrementInDegrees"))
    lons = ((west + np.arange(ni) * dx + 180) % 360) - 180
    lats = north - np.arange(nj) * dy
    values = np.asarray(ec.codes_get_values(handle)).reshape(nj, ni)
    return lats, lons, values


def encode_fnl_grib(source, target, dt):
    """Crop GDEX's native global GRIB2 when its NCSS subset is unavailable."""
    upper = {"gh": "gpm", "t": "K", "u": "m s**-1", "v": "m s**-1",
             "w": "Pa s**-1", "r": "%"}
    surface = {"orog": "m", "sp": "Pa", "2t": "K",
               "10u": "m s**-1", "10v": "m s**-1"}
    needed = {(name, level) for name in upper for level in levels_for("FNL")}
    needed |= {(name, None) for name in surface}
    needed.add(("blh", None))
    grid = fnl_grid()
    expected_ny = round((grid["north"] - grid["south"]) / 0.25) + 1
    expected_nx = round((grid["east"] - grid["west"]) / 0.25) + 1
    found = set()
    with source.open("rb") as inp, target.open("wb") as out:
        while handle := ec.codes_grib_new_from_file(inp):
            try:
                short = ec.codes_get(handle, "shortName")
                level_type = ec.codes_get(handle, "typeOfLevel")
                level = int(ec.codes_get(handle, "level")) if level_type == "isobaricInhPa" else None
                pblh = (int(ec.codes_get(handle, "discipline")) == 0 and
                        int(ec.codes_get(handle, "parameterCategory")) == 3 and
                        int(ec.codes_get(handle, "parameterNumber")) == 196 and
                        level_type == "surface")
                name = "blh" if pblh else short
                key = (name, level)
                if key not in needed:
                    continue
                if name in upper and level_type != "isobaricInhPa":
                    continue
                if name in surface and level_type not in ("surface", "heightAboveGround"):
                    continue
                if key in found:
                    raise ValueError(f"Duplicate FNL field {key} at {dt}")
                if (int(ec.codes_get(handle, "validityDate")) != int(dt.strftime("%Y%m%d")) or
                        int(ec.codes_get(handle, "validityTime")) != dt.hour * 100):
                    raise ValueError(f"FNL {key} valid time does not match {dt}")
                if not pblh and ec.codes_get(handle, "units") != (upper if level is not None else surface)[name]:
                    raise ValueError(f"FNL {key} unexpected units at {dt}")
                lat, lon, values = regular_grid(handle)
                yi = np.where((lat >= grid["south"]) & (lat <= grid["north"]))[0]
                xi = np.where((lon >= grid["west"] - 1e-6) & (lon <= grid["east"] + 1e-6))[0]
                xi = xi[np.argsort(lon[xi])]
                if len(yi) < 2 or len(xi) < 2:
                    raise ValueError("FNL global GRIB lacks the configured domain cells")
                if len(yi) != expected_ny or len(xi) != expected_nx:
                    raise ValueError("FNL OSDF grid differs from the expected NCSS grid")
                values = values[np.ix_(yi, xi)]
                if not np.isfinite(values).all() or np.max(np.abs(values)) > 1e9:
                    raise ValueError(f"FNL {key} missing or implausible values at {dt}")
                write_message(out, name, dt, lat[yi], lon[xi], values, level)
                found.add(key)
            finally:
                ec.codes_release(handle)
    if needed != found:
        target.unlink(missing_ok=True)
        raise ValueError(f"FNL native GRIB lacks {sorted(map(str, needed - found))}")


def era5_patch(surface_file, dt, target_lat, target_lon):
    wanted = {"z": "orog", "orog": "orog", "blh": "blh"}
    patches = {}
    with surface_file.open("rb") as stream:
        while handle := ec.codes_grib_new_from_file(stream):
            try:
                short = ec.codes_get(handle, "shortName")
                if short not in wanted:
                    continue
                date = int(ec.codes_get(handle, "validityDate"))
                hour = int(ec.codes_get(handle, "validityTime"))
                if date != int(dt.strftime("%Y%m%d")) or hour != dt.hour * 100:
                    continue
                lat, lon, values = regular_grid(handle)
                lat_indices = np.argmin(abs(lat[:, None] - target_lat[None, :]), axis=0)
                lon_indices = np.argmin(abs(lon[:, None] - target_lon[None, :]), axis=0)
                if (max(abs(lat[lat_indices] - target_lat)) > 0.2 or
                        max(abs(lon[lon_indices] - target_lon)) > 0.2):
                    raise ValueError(f"ERA5 patch grid too far from IFS at {dt}")
                patch = values[np.ix_(lat_indices, lon_indices)]
                if not np.isfinite(patch).all():
                    raise ValueError(f"ERA5 {short} patch has missing cells")
                patches[wanted[short]] = patch / 9.80665 if short == "z" else patch
            finally:
                ec.codes_release(handle)
    if set(patches) != {"orog", "blh"}:
        raise ValueError(f"ERA5 patch lacks {sorted({'orog', 'blh'} - set(patches))} at {dt}")
    return patches


def encode_ifs(source, target, dt, era5_surface):
    levels = levels_for("IFS")
    expected_3d = {"gh", "t", "u", "v", "w", "r"}
    expected_sfc = {"sp", "2t", "10u", "10v"}
    units = {"gh": "gpm", "t": "K", "u": "m s**-1", "v": "m s**-1",
             "w": "Pa s**-1", "r": "%", "sp": "Pa", "2t": "K",
             "10u": "m s**-1", "10v": "m s**-1"}
    records = {}
    target_grid = None
    with source.open("rb") as inp:
        while handle := ec.codes_grib_new_from_file(inp):
            try:
                short = ec.codes_get(handle, "shortName")
                level_type = ec.codes_get(handle, "typeOfLevel")
                level = int(ec.codes_get(handle, "level")) if level_type == "isobaricInhPa" else None
                if not ((short in expected_3d and level in levels) or (short in expected_sfc and level is None)):
                    continue
                if (int(ec.codes_get(handle, "validityDate")) != int(dt.strftime("%Y%m%d")) or
                        int(ec.codes_get(handle, "validityTime")) != dt.hour * 100):
                    raise ValueError(f"IFS {short} message valid time does not match {dt}")
                if ec.codes_get(handle, "units") != units[short]:
                    raise ValueError(f"IFS {short} has unexpected units at {dt}")
                lat, lon, values = regular_grid(handle)
                yi = np.where((lat >= BBOX["south"]) & (lat <= BBOX["north"]))[0]
                xi = np.where((lon >= BBOX["west"] - 1e-6) & (lon <= BBOX["east"] + 1e-6))[0]
                xi = xi[np.argsort(lon[xi])]
                if len(yi) < 2 or len(xi) < 2:
                    raise ValueError("IFS GRIB does not contain the configured domain cells")
                cropped_lat, cropped_lon = lat[yi], lon[xi]
                cropped = values[np.ix_(yi, xi)]
                if not np.isfinite(cropped).all():
                    raise ValueError(f"IFS {short} {level} has missing cells")
                if target_grid is None:
                    target_grid = (cropped_lat, cropped_lon)
                elif not (np.array_equal(target_grid[0], cropped_lat) and np.array_equal(target_grid[1], cropped_lon)):
                    raise ValueError("IFS messages use inconsistent grids")
                key = (short, level)
                if key in records:
                    raise ValueError(f"IFS has duplicate field {key} at {dt}")
                records[key] = cropped
            finally:
                ec.codes_release(handle)
    needed = {(name, level) for name in expected_3d for level in levels}
    needed |= {(name, None) for name in expected_sfc}
    if needed - set(records):
        raise ValueError(f"IFS missing {len(needed - set(records))} fields: {sorted(map(str, needed - set(records)))[:8]}")
    lat, lon = target_grid
    patches = era5_patch(era5_surface, dt, lat, lon)
    with target.open("wb") as out:
        for level in reversed(levels):
            for name in ("gh", "t", "u", "v", "w", "r"):
                write_message(out, name, dt, lat, lon, records[(name, level)], level)
        for name in ("sp", "2t", "10u", "10v"):
            write_message(out, name, dt, lat, lon, records[(name, None)])
        for name in ("orog", "blh"):
            write_message(out, name, dt, lat, lon, patches[name])


def validate_pressure_message_order(source, levels=LEVELS):
    with source.open("rb") as stream:
        while handle := ec.codes_grib_new_from_file(stream):
            try:
                if ec.codes_get(handle, "typeOfLevel") == "isobaricInhPa":
                    first_level = int(ec.codes_get(handle, "level"))
                    if first_level != min(levels):
                        raise ValueError(
                            f"{source}: first GRIB pressure level is {first_level} hPa; "
                            f"api2arl_v6 requires {min(levels)} hPa first (top-down messages)")
                    return
            finally:
                ec.codes_release(handle)
    raise ValueError(f"{source}: no pressure-level GRIB messages")


def api2arl(source, output, work, first, config=None, levels=LEVELS):
    validate_pressure_message_order(source, levels)
    binary = ROOT / "build" / "api2arl" / "api2arl_v6"
    if not binary.exists():
        raise FileNotFoundError(f"Build converters first: {binary}")
    cfg = work / "api2arl.cfg"
    if first:
        shutil.copyfile(config or ROOT / "api2arl.cfg", cfg)
        (work / "arldata.cfg").unlink(missing_ok=True)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(ROOT / ".eccodes" / "lib") + ":" + env.get("LD_LIBRARY_PATH", "")
    # The Fortran CLI uses fixed 80-character filenames; work-relative paths matter.
    command = [str(binary), f"-i{os.path.relpath(source, work)}", "-osingle.ARL",
               "-dapi2arl.cfg", f"-t{min(levels)}", "-z1"]
    result = subprocess.run(command, cwd=work, env=env, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=300)
    with (work / "converter.log").open("a") as log:
        log.write(f"{source.name}: {' '.join(command)}\n{result.stdout}\n")
    if result.returncode or not (work / "single.ARL").exists():
        raise RuntimeError(f"api2arl failed for {source}: {result.stdout[-3000:]}")
    with output.open("wb" if first else "ab") as out, (work / "single.ARL").open("rb") as inp:
        shutil.copyfileobj(inp, out)
    (work / "single.ARL").unlink()


def convert_fnl(folder):
    work = folder / "convert"
    work.mkdir(exist_ok=True)
    output = folder / f"{run.CASE}_FNL.ARL"
    pending = folder / f".{run.CASE}_FNL.pending.ARL"
    missing = [dt for dt in window(3)
               if not (folder / f"fnl_{dt:%Y%m%d%H}_high.nc").exists()
               and not (folder / f"fnl_{dt:%Y%m%d%H}_high.grib2").exists()]
    if missing:
        raise FileNotFoundError(f"FNL has {len(missing)} missing hours; first: {missing[0]}")
    for index, dt in enumerate(window(3)):
        source = folder / f"fnl_{dt:%Y%m%d%H}_high.nc"
        if source.exists():
            grib = work / f"fnl_{dt:%Y%m%d%H}_high.grib2"
            if not grib.exists() or grib.stat().st_size < 1000:
                temporary = grib.with_suffix(".tmp.grib2")
                try:
                    encode_fnl(source, temporary, dt)
                    if temporary.stat().st_size < 1000:
                        raise ValueError(f"FNL encoded GRIB is too small: {temporary}")
                    temporary.replace(grib)
                finally:
                    temporary.unlink(missing_ok=True)
        else:
            grib = folder / f"fnl_{dt:%Y%m%d%H}_high.grib2"
        api2arl(grib, pending, work, first=index == 0, levels=levels_for("FNL"))
        print(f"FNL converted {dt:%Y-%m-%d %H} UTC", flush=True)
    pending.replace(output)
    return output


def convert_geosfp(folder):
    work = folder / "convert"
    work.mkdir(exist_ok=True)
    output = folder / f"{run.CASE}_GEOSFP.ARL"
    for index, dt in enumerate(window(3)):
        source = folder / f"geosfp_{dt:%Y%m%d%H}.nc"
        if not source.exists():
            raise FileNotFoundError(source)
        grib = work / f"geosfp_{dt:%Y%m%d%H}.grib2"
        encode_geosfp(source, grib, dt)
        api2arl(grib, output, work, first=index == 0)
        print(f"GEOSFP converted {dt:%Y-%m-%d %H} UTC", flush=True)
    return output


def era5_surface_for_ifs(era5, dt):
    candidates = (era5 / f"era5_arco_{dt:%Y%m%d%H}.grib2",
                  era5 / f"era5_arco_{dt:%Y%m%d%H}_high.grib2",
                  era5 / (f"era5_{dt:%Y%m%d}_surface.grib" if dt in window(1)
                          else f"era5_{dt:%Y%m%d%H}_ifs_patch.grib"))
    return next((path for path in candidates if path.exists()), candidates[-1])


def convert_ifs(folder):
    work = folder / "convert"
    work.mkdir(exist_ok=True)
    era5 = folder.parent / "ERA5"
    output = folder / f"{run.CASE}_IFS.ARL"
    pending = folder / f".{run.CASE}_IFS.pending.ARL"
    missing = []
    surfaces = {}
    for dt in window(3):
        source = folder / f"ifs_{dt:%Y%m%d%H}_high.grib2"
        surface = era5_surface_for_ifs(era5, dt)
        surfaces[dt] = surface
        missing.extend(path for path in (source, surface) if not path.exists())
    if missing:
        raise FileNotFoundError(f"IFS has {len(missing)} missing inputs; first: {missing[0]}")
    for index, dt in enumerate(window(3)):
        source = folder / f"ifs_{dt:%Y%m%d%H}_high.grib2"
        surface = surfaces[dt]
        if not source.exists() or not surface.exists():
            raise FileNotFoundError(f"IFS source or ERA5 surface patch missing for {dt}")
        grib = work / f"ifs_{dt:%Y%m%d%H}_regional.grib2"
        encode_ifs(source, grib, dt, surface)
        api2arl(grib, pending, work, first=index == 0, levels=levels_for("IFS"))
        print(f"IFS converted {dt:%Y-%m-%d %H} UTC", flush=True)
    pending.replace(output)
    return output


def converter_env():
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(ROOT / ".eccodes" / "lib") + ":" + env.get("LD_LIBRARY_PATH", "")
    return env


def order_cached_arco_grib(source, target, levels=LEVELS):
    """Reorder cached ARCO messages for api2arl_v6 without resampling values."""
    upper = ("gh", "t", "u", "v", "w", "q")
    surface = ("orog", "sp", "2t", "10u", "10v", "blh")
    messages = {}
    with source.open("rb") as stream:
        while handle := ec.codes_grib_new_from_file(stream):
            try:
                name = ec.codes_get(handle, "shortName")
                level = (int(ec.codes_get(handle, "level"))
                         if ec.codes_get(handle, "typeOfLevel") == "isobaricInhPa" else None)
                key = (level, name)
                if key in messages:
                    raise ValueError(f"Duplicate ARCO GRIB field {key}: {source}")
                messages[key] = ec.codes_get_message(handle)
            finally:
                ec.codes_release(handle)
    expected = {(level, name) for level in levels for name in upper}
    expected |= {(None, name) for name in surface}
    if messages.keys() != expected:
        raise ValueError(f"ARCO GRIB fields differ from expected: missing={expected - messages.keys()}, "
                         f"extra={messages.keys() - expected}")
    temporary = target.with_name(target.name + ".tmp")
    with temporary.open("wb") as output:
        for level in reversed(levels):
            for name in upper:
                output.write(messages[(level, name)])
        for name in surface:
            output.write(messages[(None, name)])
    temporary.replace(target)


def convert_era5(folder):
    binary = ROOT / "build" / "era52arl" / "era52arl"
    output = folder / f"{run.CASE}_ERA5.ARL"
    pending = folder / f".{run.CASE}_ERA5.pending.ARL"
    high_arco_sources = [folder / f"era5_arco_{dt:%Y%m%d%H}_high.grib2" for dt in window(1)]
    cds_days = sorted({dt.date() for dt in window(1)})
    cds_complete = all((folder / f"era5_{day:%Y%m%d}_{kind}.grib").exists()
                       for day in cds_days for kind in ("pressure_high", "surface"))
    if not cds_complete and all(source.exists() and source.stat().st_size >= 1000
                                for source in high_arco_sources):
        work = folder / "convert"
        work.mkdir(exist_ok=True)
        config = (ROOT / "api2arl.cfg").read_text()
        replacements = {
            "atmgrb = 'gh','t','u','v','w','r',": "atmgrb = 'gh','t','u','v','w','q',",
            "atmnum = 5,0,2,3,8,1,": "atmnum = 5,0,2,3,8,0,",
            "atmarl = 'HGTS','TEMP','UWND','VWND','WWND','RELH',":
                "atmarl = 'HGTS','TEMP','UWND','VWND','WWND','SPHU',",
        }
        for original, updated in replacements.items():
            if config.count(original) != 1:
                raise ValueError(f"Unexpected ARCO converter configuration: {original}")
            config = config.replace(original, updated)
        arco_config = work / "arco_api2arl.cfg"
        arco_config.write_text(config)
        for index, source in enumerate(high_arco_sources):
            ordered = work / f"{source.stem}_ordered.grib2"
            order_cached_arco_grib(source, ordered, levels=levels_for("ERA5"))
            api2arl(ordered, pending, work, first=index == 0,
                    config=arco_config, levels=levels_for("ERA5"))
            print(f"ARCO high-level ERA5 converted {source.stem}", flush=True)
        pending.replace(output)
        return output
    dates = sorted({dt.date() for dt in window(1)})
    needed = [folder / f"era5_{day:%Y%m%d}_{kind}.grib" for day in dates
              for kind in ("pressure_high", "surface")]
    missing = [path for path in needed if not path.exists()]
    if missing:
        raise FileNotFoundError(f"ERA5 has {len(missing)} missing inputs; first: {missing[0]}")
    with pending.open("wb") as combined:
        for day in dates:
            pressure = folder / f"era5_{day:%Y%m%d}_pressure_high.grib"
            surface = folder / f"era5_{day:%Y%m%d}_surface.grib"
            if not pressure.exists() or not surface.exists():
                raise FileNotFoundError(f"ERA5 GRIB pair missing for {day}")
            work = folder / "convert" / f"{day:%Y%m%d}"
            work.mkdir(parents=True, exist_ok=True)
            template = (ROOT / "era52arl.cfg").read_text()
            original_levels = ",".join(map(str, LEVELS))
            wanted_levels = ",".join(map(str, levels_for("ERA5")))
            if f"numlev = {len(LEVELS)}," not in template or f"plev = {original_levels}," not in template:
                raise ValueError("Unexpected era52arl pressure-level configuration")
            config = template.replace(f"numlev = {len(LEVELS)},",
                                      f"numlev = {len(levels_for('ERA5'))},")
            config = config.replace(f"plev = {original_levels},",
                                    f"plev = {wanted_levels},")
            with surface.open("rb") as surface_stream:
                surface_message = ec.codes_grib_new_from_file(surface_stream)
                if surface_message is None:
                    raise ValueError(f"Empty ERA5 surface GRIB: {surface}")
                try:
                    surface_first = ec.codes_get(surface_message, "shortName")
                finally:
                    ec.codes_release(surface_message)
            if surface_first == "orog":
                config = config.replace("sfcgrb = 'z'", "sfcgrb = 'orog'")
                config = config.replace("sfccnv = 0.10197162", "sfccnv = 1.0")
            elif surface_first != "z":
                raise ValueError(f"Unsupported ERA5 surface geopotential field: {surface_first}")
            (work / "era52arl.cfg").write_text(config)
            command = [str(binary), f"-i{os.path.relpath(pressure, work)}",
                       f"-a{os.path.relpath(surface, work)}", "-dera52arl.cfg", "-osingle.ARL"]
            result = subprocess.run(command, cwd=work, env=converter_env(), text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
            (work / "converter.log").write_text(result.stdout)
            single = work / "single.ARL"
            if result.returncode or not single.exists() or single.stat().st_size < 1000:
                raise RuntimeError(f"era52arl failed on {day}: {result.stdout[-2500:]}")
            with single.open("rb") as inp:
                shutil.copyfileobj(inp, combined)
            print(f"ERA5 converted {day}", flush=True)
    pending.replace(output)
    return output


def convert_merra2(folder):
    binary = ROOT / "build" / "mer2arl" / "mer2arl"
    output = folder / f"{run.CASE}_MERRA2.ARL"
    pending = folder / f".{run.CASE}_MERRA2.pending.ARL"
    dates = sorted({dt.date() for dt in window(3)})
    with pending.open("wb") as combined:
        for day in dates:
            stream = run.load_existing("MERRA2").merra2_stream(datetime(day.year, day.month, day.day))
            work = folder / "convert" / f"{day:%Y%m%d}"
            work.mkdir(parents=True, exist_ok=True)
            for tag in ("tavg3_3d_asm_Nv", "tavg1_2d_flx_Nx", "tavg1_2d_slv_Nx", "tavg1_2d_int_Nx"):
                name = f"MERRA2_{stream}.{tag}.{day:%Y%m%d}.nc4"
                source = folder / name
                if not source.exists():
                    raise FileNotFoundError(source)
                link = work / name
                if not link.exists():
                    link.symlink_to(source)
            with xr.open_dataset(folder / f"MERRA2_{stream}.tavg3_3d_asm_Nv.{day:%Y%m%d}.nc4") as ds:
                lat = np.asarray(ds.lat.values, dtype=float)
                lon = np.asarray(ds.lon.values, dtype=float)
                if not np.allclose(np.diff(lat), 0.5) or not np.allclose(np.diff(lon), 0.625):
                    raise ValueError(f"MERRA2 subset grid is not the expected regular native grid on {day}")
                expected = {"PL": "Pa", "T": "K", "U": "m s-1", "V": "m s-1",
                            "OMEGA": "Pa s-1", "QV": "kg kg-1", "PHIS": "m+2 s-2"}
                if ds.sizes.get("lev") != 72 or ds.sizes.get("time") != 8:
                    raise ValueError(f"MERRA2 does not contain 72 hybrid layers and 8 times on {day}")
                for name, expected_unit in expected.items():
                    if name not in ds or ds[name].attrs.get("units") != expected_unit:
                        raise ValueError(f"MERRA2 {name} missing or unit mismatch on {day}")
                    if not np.isfinite(ds[name].values).all():
                        raise ValueError(f"MERRA2 {name} has nonfinite cells on {day}")
                if float(ds.PL.isel(lev=0).max()) >= 40000:
                    raise ValueError(f"MERRA2 uppermost hybrid layer does not reach 400 hPa on {day}")
                env = converter_env()
                env["MERRA_ARL_SOUTH"] = str(lat[0])
                env["MERRA_ARL_WEST"] = str(lon[0] % 360)
            (work / "METGRID.CFG").unlink(missing_ok=True)
            (work / "ARLDATA.BIN").unlink(missing_ok=True)
            stdin = f"{day.year}\n{day.month}\n{day.day}\nMERRA2_{stream}\nnc4\n"
            result = subprocess.run([str(binary)], input=stdin, cwd=work, env=env,
                                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
            (work / "converter.log").write_text(result.stdout)
            single = work / "ARLDATA.BIN"
            if result.returncode or not single.exists() or result.stdout.count("Completed:") != 8:
                raise RuntimeError(f"mer2arl did not produce eight records for {day}: {result.stdout[-2500:]}")
            grid = (work / "METGRID.CFG").read_text()
            if "Numb Levels:          73" not in grid or "WWND" not in grid or "PBLH" not in grid:
                raise RuntimeError(f"mer2arl grid/variables incomplete for {day}")
            if f"{lat[0]:.3f}" not in grid or f"{lon[0] % 360:.3f}" not in grid:
                raise RuntimeError(f"mer2arl geolocation does not match subset on {day}")
            with single.open("rb") as inp:
                shutil.copyfileobj(inp, combined)
            print(f"MERRA2 converted {day}", flush=True)
    from merra2_numeric_qa import check as check_merra2_values
    report = check_merra2_values(folder, pending)
    (folder / "numeric_qa.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise ValueError(f"MERRA2 ARL differs from source NetCDF in {len(report['failed'])} numerical checks")
    pending.replace(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", choices=("FNL", "ERA5", "MERRA2", "GEOSFP", "IFS"))
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs" / run.CASE)
    args = parser.parse_args(argv)
    configure_from_manifest(args.output_root)
    folder = args.output_root / args.product
    actions = {"FNL": convert_fnl, "ERA5": convert_era5, "MERRA2": convert_merra2,
               "GEOSFP": convert_geosfp, "IFS": convert_ifs}
    save_status(folder, conversion="running")
    try:
        output = actions[args.product](folder)
        save_status(folder, conversion="passed", arl_file=None, conversion_error=None)
        print(output)
    except Exception as exc:
        save_status(folder, conversion="failed", conversion_error=str(exc))
        raise


if __name__ == "__main__":
    main()
