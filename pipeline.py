#!/usr/bin/env python3
"""Download an urban meteorology window and prepare HYSPLIT ARL inputs.

Run `python pipeline.py plan` before any network operation. Each product is
independent, resumable, and records its own failure in status.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import requests
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MET_ROOT = ROOT.parent / "meteorology_download"
CASE = "oco3sam_250222_Seoul"
OVERPASS = datetime(2025, 2, 22, 1, 12, 17, tzinfo=timezone.utc)
INV_DOMAIN = {"north": 38.3, "south": 36.8, "west": 126.2, "east": 127.7}
RECEPTOR = (37.489475, 127.01633, 100.0)
DEFAULT_RECEPTOR = RECEPTOR
PADDING_DEG = 5.0
BBOX = {key: round(value + (PADDING_DEG if key in ("north", "east") else -PADDING_DEG), 3)
        for key, value in INV_DOMAIN.items()}
LEVELS = (1000, 925, 850, 700, 600, 500, 400, 300, 200, 100)
PRODUCT_LEVELS = {
    "FNL": (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200,
            150, 100, 70, 50, 30, 20, 10),
    "ERA5": (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200,
             150, 100, 70, 50, 30, 20, 10, 7, 5, 3, 2, 1),
    "IFS": (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50),
    "GEOSFP": LEVELS,
}
PRODUCTS = ("ERA5", "FNL", "MERRA2", "GEOSFP", "IFS")


def levels_for(product):
    return PRODUCT_LEVELS[product]


def set_padding(padding):
    global PADDING_DEG
    if not math.isfinite(padding) or not 0 <= padding <= 30:
        raise ValueError("Domain padding must be between 0 and 30 degrees")
    bounds = {key: round(value + (padding if key in ("north", "east") else -padding), 3)
              for key, value in INV_DOMAIN.items()}
    if not (-90 < bounds["south"] < bounds["north"] < 90 and
            -180 < bounds["west"] < bounds["east"] < 180):
        raise ValueError("Expanded domain crosses a pole or the longitude seam; split such runs")
    PADDING_DEG = float(padding)
    BBOX.clear()
    BBOX.update(bounds)


def configure_case(case, overpass, domain, receptor, padding):
    global CASE, OVERPASS, RECEPTOR
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", case):
        raise ValueError("Case ID must contain only letters, digits, underscore or hyphen")
    if isinstance(overpass, str):
        overpass = datetime.fromisoformat(overpass.replace("Z", "+00:00"))
    if overpass.tzinfo is None or overpass.utcoffset() is None:
        raise ValueError("Observation time must include a UTC offset, e.g. 2025-02-22T01:12:17Z")
    overpass = overpass.astimezone(timezone.utc)
    if not 2000 <= overpass.year <= 2099:
        raise ValueError("ARL label validation currently supports years 2000-2099")
    domain = {key: float(domain[key]) for key in ("west", "south", "east", "north")}
    if not all(map(math.isfinite, domain.values())) or not (
            -180 < domain["west"] < domain["east"] < 180 and
            -90 < domain["south"] < domain["north"] < 90):
        raise ValueError("Domain must be west < east and south < north, without dateline crossing")
    receptor = tuple(map(float, receptor))
    if len(receptor) != 3 or not all(map(math.isfinite, receptor)) or receptor[2] < 0:
        raise ValueError("Receptor must be finite latitude, longitude, and nonnegative AGL height")
    if not (domain["south"] <= receptor[0] <= domain["north"] and
            domain["west"] <= receptor[1] <= domain["east"]):
        raise ValueError("Receptor must lie inside the urban domain")
    CASE, OVERPASS, RECEPTOR = case, overpass, receptor
    INV_DOMAIN.clear()
    INV_DOMAIN.update({"north": domain["north"], "south": domain["south"],
                       "west": domain["west"], "east": domain["east"]})
    set_padding(padding)


def configure_from_manifest(output_root):
    path = output_root / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Run pipeline.py download first: {path}")
    data = json.loads(path.read_text())
    default_receptor = DEFAULT_RECEPTOR if data.get("case") == "oco3sam_250222_Seoul" else None
    receptor = data.get("receptor", default_receptor)
    if receptor is None:
        raise ValueError(f"Manifest lacks receptor: {path}")
    configure_case(data["case"], data["overpass_utc"], data["inversion_domain"],
                   receptor, data["domain_padding_deg"])
    if BBOX != data.get("bounds"):
        raise ValueError(f"Manifest bounds do not match its inputs: {path}")
    return data


def load_existing(name):
    path = MET_ROOT / f"{name}_download.py"
    spec = importlib.util.spec_from_file_location(f"meteorology_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def window(step):
    start = OVERPASS - timedelta(hours=24)
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    a = int((start - epoch).total_seconds() // (step * 3600)) - 1
    end_hour = (OVERPASS - epoch).total_seconds() / (step * 3600)
    b = -int(-end_hour // 1) + 1
    return [epoch + timedelta(hours=i * step) for i in range(a, b + 1)]


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def merra2_source_times():
    """M2T3NVASM time-averaged fields are centered at 01:30, 04:30, ... UTC."""
    days = sorted({dt.date() for dt in window(3)})
    return [datetime(day.year, day.month, day.day, 1, 30, tzinfo=timezone.utc)
            + timedelta(hours=3 * slot) for day in days for slot in range(8)]


def manifest():
    return {
        "case": CASE,
        "overpass_utc": iso(OVERPASS),
        "domain_padding_deg": PADDING_DEG,
        "inversion_domain": INV_DOMAIN,
        "bounds": BBOX,
        "receptor": list(RECEPTOR),
        "pressure_levels_by_product_hpa": {
            product: list(levels) for product, levels in PRODUCT_LEVELS.items()
        },
    }


def save_status(folder, **values):
    path = folder / "status.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    for key, value in values.items():
        if value is None:
            old.pop(key, None)
        else:
            old[key] = value
    path.write_text(json.dumps(old, indent=2, sort_keys=True) + "\n")


def check_nonempty(path):
    if not path.is_file() or path.stat().st_size < 1000:
        raise RuntimeError(f"Missing or suspiciously small download: {path}")
    return str(path)


def regional_subset(ds, fields):
    import xarray as xr

    subset = ds[list(fields)].sel(lat=slice(BBOX["south"], BBOX["north"]))
    lon = ds.lon.values
    if lon.min() >= 0 and lon.max() > 180:
        west, east = BBOX["west"], BBOX["east"]
        if west < 0 < east:
            subset = xr.concat((subset.sel(lon=slice(west + 360, 360)),
                                subset.sel(lon=slice(0, east))), dim="lon")
        else:
            offset = 360 if east <= 0 else 0
            subset = subset.sel(lon=slice(west + offset, east + offset))
        subset = subset.assign_coords(lon=((subset.lon + 180) % 360) - 180)
    else:
        subset = subset.sel(lon=slice(BBOX["west"], BBOX["east"]))
    if subset.sizes.get("lat", 0) < 2 or subset.sizes.get("lon", 0) < 2:
        raise ValueError("Meteorology spatial subset is empty")
    return subset


def cached_era5_arco_surface(folder, day, hours, target):
    """Reuse ERA5 ARCO surface GRIB2 messages at the same 0.25-degree grid."""
    import eccodes as ec

    sources = [folder / f"era5_arco_{day:%Y%m%d}{hour[:2]}.grib2" for hour in hours]
    if not all(path.is_file() and path.stat().st_size >= 1000 for path in sources):
        return False
    required = {"orog", "sp", "2t", "10u", "10v", "blh"}
    partial = target.with_suffix(".partial.grib")
    partial.unlink(missing_ok=True)
    with partial.open("wb") as output:
        for hour, source in zip(hours, sources):
            found = set()
            with source.open("rb") as stream:
                while handle := ec.codes_grib_new_from_file(stream):
                    try:
                        if ec.codes_get(handle, "typeOfLevel") == "isobaricInhPa":
                            continue
                        name = ec.codes_get(handle, "shortName")
                        if name not in required:
                            continue
                        if (int(ec.codes_get(handle, "validityDate")) != int(day.strftime("%Y%m%d"))
                                or int(ec.codes_get(handle, "validityTime")) != int(hour[:2]) * 100):
                            raise ValueError(f"ERA5 ARCO {source} has incorrect valid time")
                        if name in found:
                            raise ValueError(f"Duplicate ERA5 ARCO surface field: {name}")
                        output.write(ec.codes_get_message(handle))
                        found.add(name)
                    finally:
                        ec.codes_release(handle)
            if found != required:
                raise ValueError(f"ERA5 ARCO {source} missing {sorted(required - found)}")
    check_nonempty(partial)
    partial.replace(target)
    return True


def download_era5(folder):
    module = load_existing("ERA5")
    module.check_cds_credentials()
    client = module.cds_client()
    bounds = module.Bounds(**BBOX)
    times = window(1)
    pressure = ["geopotential", "temperature", "u_component_of_wind", "v_component_of_wind", "vertical_velocity", "relative_humidity"]
    surface = ["geopotential", "surface_pressure", "2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind", "boundary_layer_height"]
    outputs = []
    for day in sorted({t.date() for t in times}):
        hours = [t.strftime("%H:00") for t in times if t.date() == day]
        common = {"product_type": ["reanalysis"], "year": [str(day.year)], "month": [f"{day.month:02d}"],
                  "day": [f"{day.day:02d}"], "time": hours, "area": bounds.era5_area(),
                  "data_format": "grib", "download_format": "unarchived"}
        for label, dataset, variables in (("pressure", module.PRESSURE_DATASET, pressure),
                                          ("surface", module.SINGLE_LEVEL_DATASET, surface)):
            suffix = "pressure_high" if label == "pressure" else label
            target = folder / f"era5_{day:%Y%m%d}_{suffix}.grib"
            if not target.exists() or target.stat().st_size < 1000:
                if label == "surface" and cached_era5_arco_surface(folder, day, hours, target):
                    save_status(folder, surface_origin="cached ERA5 ARCO GRIB2")
                    outputs.append(check_nonempty(target))
                    continue
                request = dict(common, variable=variables)
                if label == "pressure":
                    request["pressure_level"] = [str(x) for x in levels_for("ERA5")]
                partial = target.with_suffix(".partial.grib")
                partial.unlink(missing_ok=True)
                client.retrieve(dataset, request, str(partial))
                check_nonempty(partial)
                partial.replace(target)
            outputs.append(check_nonempty(target))
    for dt in sorted(set(window(3)) - set(times)):
        cached_patch = folder / f"era5_arco_{dt:%Y%m%d%H}.grib2"
        if cached_patch.exists() and cached_patch.stat().st_size >= 1000:
            outputs.append(check_nonempty(cached_patch))
            continue
        target = folder / f"era5_{dt:%Y%m%d%H}_ifs_patch.grib"
        if not target.exists() or target.stat().st_size < 1000:
            request = module.era5_request(dt, bounds, ["geopotential", "boundary_layer_height"],
                                          data_format="grib")
            client.retrieve(module.SINGLE_LEVEL_DATASET, request, str(target))
        outputs.append(check_nonempty(target))
    return outputs


FNL_VARS = (
    "Geopotential_height_isobaric", "Temperature_isobaric",
    "u-component_of_wind_isobaric", "v-component_of_wind_isobaric",
    "Vertical_velocity_pressure_isobaric", "Relative_humidity_isobaric",
    "Geopotential_height_surface", "Pressure_surface",
    "Temperature_height_above_ground", "u-component_of_wind_height_above_ground",
    "v-component_of_wind_height_above_ground", "Planetary_Boundary_Layer_Height_surface",
)


class FNLNCSSUnavailable(RuntimeError):
    """NCSS returned a response that cannot be decoded as NetCDF3."""


def open_fnl_ncss_response(reply, dt):
    from io import BytesIO
    import xarray as xr

    payload = reply.content
    if not payload.startswith(b"CDF"):
        preview = repr(payload[:120])
        raise FNLNCSSUnavailable(
            f"FNL NCSS {iso(dt)} returned {len(payload)} bytes instead of NetCDF3 "
            f"(content-type={reply.headers.get('Content-Type')!r}, start={preview})")
    try:
        with xr.open_dataset(BytesIO(payload), engine="scipy") as opened:
            return opened.load()
    except (OSError, ValueError) as exc:
        raise FNLNCSSUnavailable(f"FNL NCSS {iso(dt)} returned invalid NetCDF3: {exc}") from exc


def download_fnl_hour(folder, dt):
    import requests
    import xarray as xr

    module = load_existing("FNL")
    target = folder / f"fnl_{dt:%Y%m%d%H}_high.nc"
    if target.exists() and target.stat().st_size >= 1000:
        return check_nonempty(target)
    params = [("north", BBOX["north"]), ("south", BBOX["south"]),
              ("west", BBOX["west"]), ("east", BBOX["east"]),
              ("horizStride", 1), ("time", iso(dt)), ("accept", "netcdf3")]

    def fetch(names, timeout=(15, 60)):
        query = [("var", name) for name in names] + params
        reply = requests.get(module.thredds_file_url(dt), params=query, timeout=timeout)
        reply.raise_for_status()
        return open_fnl_ncss_response(reply, dt)

    try:
        ds = fetch(FNL_VARS, timeout=(15, 80))
    except requests.ConnectionError as exc:
        raise FNLNCSSUnavailable(f"FNL NCSS connection failed at {iso(dt)}: {exc}") from exc
    except requests.RequestException as exc:
        print(f"FNL {iso(dt)} large query failed ({exc}); splitting variables", flush=True)
        pieces = []
        for offset in range(0, len(FNL_VARS), 3):
            part_vars = FNL_VARS[offset:offset + 3]
            try:
                pieces.append(fetch(part_vars))
            except requests.ConnectionError as sub_exc:
                raise FNLNCSSUnavailable(
                    f"FNL NCSS connection failed after splitting at {iso(dt)}: {sub_exc}") from sub_exc
            except requests.RequestException:
                pieces.extend(fetch((name,)) for name in part_vars)
        ds = xr.merge(pieces, compat="override")
    try:
        if "isobaric" not in ds.coords:
            raise FNLNCSSUnavailable(f"No isobaric coordinate for {iso(dt)}: {list(ds.coords)}")
        missing = sorted(set(FNL_VARS) - set(ds.data_vars))
        if missing:
            raise FNLNCSSUnavailable(f"FNL NCSS omitted required variables: {missing}")
        available = set(round(float(x)) for x in ds.isobaric.values)
        missing_levels = [x for x in levels_for("FNL") if x * 100 not in available]
        if missing_levels:
            raise FNLNCSSUnavailable(f"FNL NCSS missing levels (hPa): {missing_levels}")
        partial = target.with_suffix(".tmp.nc")
        ds.sel(isobaric=[x * 100 for x in levels_for("FNL")]).load().to_netcdf(partial)
        partial.replace(target)
    finally:
        ds.close()
    return check_nonempty(target)


def download_fnl_osdf_hour(folder, dt):
    import requests
    import urllib3
    import eccodes as ec
    from convert import configure_from_manifest, encode_fnl_grib, fnl_grid

    configure_from_manifest(folder.parent)
    grid = fnl_grid()

    def valid_regional(path):
        if not path.exists() or path.stat().st_size < 1000:
            return False
        with path.open("rb") as stream:
            handle = ec.codes_grib_new_from_file(stream)
            if handle is None:
                return False
            try:
                return (int(ec.codes_get(handle, "Ni")) == round((grid["east"] - grid["west"]) / 0.25) + 1
                        and int(ec.codes_get(handle, "Nj")) == round((grid["north"] - grid["south"]) / 0.25) + 1
                        and abs(((float(ec.codes_get(handle, "longitudeOfFirstGridPointInDegrees")) - grid["west"] + 180) % 360) - 180) < 0.01
                        and abs(float(ec.codes_get(handle, "latitudeOfFirstGridPointInDegrees")) - grid["north"]) < 0.01)
            finally:
                ec.codes_release(handle)

    target = folder / f"fnl_{dt:%Y%m%d%H}_high.grib2"
    if valid_regional(target):
        return check_nonempty(target)
    module = load_existing("FNL")
    init, lead = module.init_time_and_forecast_hour(dt)
    name = f"gdas1.fnl0p25.{init:%Y%m%d%H}.f{lead:02d}.grib2"
    url = f"https://osdf-data.gdex.ucar.edu/ncar/gdex/d083003/{init:%Y}/{init:%Y%m}/{name}"
    cache = folder / "raw_osdf"
    cache.mkdir(exist_ok=True)
    raw = cache / name
    if not raw.exists() or raw.stat().st_size < 100_000_000:
        partial = raw.with_suffix(".part")
        print(f"FNL OSDF fallback {iso(dt)}: TLS certificate verification disabled; no credentials sent", flush=True)
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with requests.get(url, headers=headers, stream=True, timeout=(30, 180), verify=False) as response:
            response.raise_for_status()
            if offset and response.status_code == 206:
                content_range = response.headers.get("Content-Range", "")
                if not content_range.startswith(f"bytes {offset}-"):
                    raise ValueError(f"Unexpected OSDF resume range: {content_range}")
                mode = "ab"
            elif response.status_code == 200:
                mode = "wb"
            else:
                raise ValueError(f"Unexpected OSDF HTTP status: {response.status_code}")
            expected_total = (response.headers.get("Content-Range", "").rsplit("/", 1)[-1]
                              if response.status_code == 206 else response.headers.get("Content-Length"))
            with partial.open(mode) as output:
                for chunk in response.iter_content(chunk_size=16 * 1024 * 1024):
                    if chunk:
                        output.write(chunk)
        if expected_total and expected_total.isdigit() and partial.stat().st_size != int(expected_total):
            raise ValueError(f"OSDF FNL download truncated: {partial.stat().st_size} != {expected_total}")
        if partial.stat().st_size < 100_000_000:
            raise ValueError(f"OSDF returned suspiciously small FNL file: {partial}")
        partial.replace(raw)
    regional = target.with_suffix(".tmp.grib2")
    encode_fnl_grib(raw, regional, dt)
    regional.replace(target)
    raw.unlink()
    return check_nonempty(target)


def download_fnl(folder, source="auto"):
    if source not in ("auto", "ncss", "osdf"):
        raise ValueError(f"Unsupported FNL source: {source}")
    outputs, failures = [], {}
    use_osdf = source == "osdf"
    for dt in window(3):
        ncss = folder / f"fnl_{dt:%Y%m%d%H}_high.nc"
        if ncss.exists() and ncss.stat().st_size >= 1000:
            outputs.append(check_nonempty(ncss))
            continue
        regional = folder / f"fnl_{dt:%Y%m%d%H}_high.grib2"
        if regional.exists() and regional.stat().st_size >= 1000:
            if not use_osdf:
                outputs.append(check_nonempty(regional))
                continue
            from convert import configure_from_manifest, fnl_grid
            import eccodes as ec
            configure_from_manifest(folder.parent)
            grid = fnl_grid()
            with regional.open("rb") as stream:
                handle = ec.codes_grib_new_from_file(stream)
                try:
                    valid = (handle is not None and
                             int(ec.codes_get(handle, "Ni")) == round((grid["east"] - grid["west"]) / 0.25) + 1 and
                             int(ec.codes_get(handle, "Nj")) == round((grid["north"] - grid["south"]) / 0.25) + 1)
                finally:
                    if handle is not None:
                        ec.codes_release(handle)
            if valid:
                outputs.append(check_nonempty(regional))
                continue
        try:
            if use_osdf:
                outputs.append(download_fnl_osdf_hour(folder, dt))
            else:
                try:
                    outputs.append(download_fnl_hour(folder, dt))
                except (FNLNCSSUnavailable, requests.RequestException) as exc:
                    if source == "ncss":
                        raise
                    print(f"FNL NCSS unavailable at {iso(dt)} ({exc}); "
                          "switching this case to public OSDF GRIB", flush=True)
                    use_osdf = True
                    outputs.append(download_fnl_osdf_hour(folder, dt))
        except Exception as exc:
            failures[iso(dt)] = str(exc)
            print(f"FNL {iso(dt)} failed, continuing: {exc}", flush=True)
    if failures:
        (folder / "failed_times.json").write_text(json.dumps(failures, indent=2) + "\n")
        raise RuntimeError(f"FNL incomplete: {len(outputs)} files, {len(failures)} failed times")
    (folder / "failed_times.json").unlink(missing_ok=True)
    save_status(folder, fnl_source="osdf" if use_osdf else "ncss")
    return outputs


MERRA_COLLECTIONS = {
    "Nv": ("M2T3NVASM", "tavg3_3d_asm_Nv", ("PL", "T", "U", "V", "OMEGA", "QV", "PHIS")),
    "FLX": ("M2T1NXFLX", "tavg1_2d_flx_Nx", ("PBLH", "USTAR", "Z0M", "HFLUX", "EFLUX", "PRECTOTCORR")),
    "SLV": ("M2T1NXSLV", "tavg1_2d_slv_Nx", ("PS", "T2M", "U10M", "V10M")),
    "INT": ("M2T1NXINT", "tavg1_2d_int_Nx", ("SWNETSRF",)),
}


def collection_id(short_name):
    import requests

    response = requests.get("https://cmr.earthdata.nasa.gov/search/collections.json",
                            params={"short_name": short_name, "version": "5.12.4", "page_size": 10}, timeout=30)
    response.raise_for_status()
    entries = response.json()["feed"]["entry"]
    if not entries:
        raise RuntimeError(f"No CMR collection for {short_name}")
    return entries[0]["id"]


def download_merra2(folder):
    import xarray as xr
    from urllib.parse import quote

    module = load_existing("MERRA2")
    outputs = []
    for dt in sorted({t.date() for t in window(3)}):
        stream = module.merra2_stream(datetime(dt.year, dt.month, dt.day))
        for _, (collection, tag, fields) in MERRA_COLLECTIONS.items():
            filename = f"MERRA2_{stream}.{tag}.{dt:%Y%m%d}.nc4"
            target = folder / filename
            complete = target.exists() and target.stat().st_size >= 1000
            if complete:
                with xr.open_dataset(target) as existing:
                    complete = set(fields).issubset(existing.data_vars)
            if not complete:
                granule = quote(f"{collection}.5.12.4:{filename}", safe="")
                url = f"https://opendap.earthdata.nasa.gov/collections/{collection_id(collection)}/granules/{granule}"
                with xr.open_dataset(url, engine="netcdf4") as ds:
                    missing = set(fields) - set(ds.data_vars)
                    if missing:
                        raise ValueError(f"{collection} lacks {sorted(missing)}; available={list(ds.data_vars)}")
                    subset = regional_subset(ds, fields).load()
                    subset.to_netcdf(target)
            outputs.append(check_nonempty(target))
    return outputs


GEOS_COLLECTIONS = {
    "Np": ("GEOSFP_NP_OPENDAP", ("H", "T", "U", "V", "OMEGA", "RH", "PHIS")),
    "SLV": ("GEOSFP_SLV_OPENDAP", ("PS", "T2M", "U10M", "V10M")),
    "FLX": ("GEOSFP_FLX_OPENDAP", ("PBLH",)),
}


def download_geosfp(folder):
    import cftime
    import numpy as np
    import xarray as xr

    module = load_existing("GEOSFP")
    outputs = []
    for dt in window(3):
        target = folder / f"geosfp_{dt:%Y%m%d%H}.nc"
        complete = target.exists() and target.stat().st_size >= 1000
        if complete:
            with xr.open_dataset(target) as existing:
                complete = {"h", "t", "u", "v", "omega", "rh", "phis", "ps",
                            "t2m", "u10m", "v10m", "pblh"}.issubset(existing.data_vars)
        if not complete:
            pieces = []
            for url_key, fields in GEOS_COLLECTIONS.values():
                for attempt in range(1, 5):
                    try:
                        with xr.open_dataset(getattr(module, url_key), engine="netcdf4", decode_times=False) as ds:
                            if "time" not in ds or "units" not in ds.time.attrs:
                                raise OSError(f"GEOS-FP {url_key} returned no valid time coordinate")
                            names = {name.lower(): name for name in ds.data_vars}
                            missing = [name for name in fields if name.lower() not in names]
                            if missing:
                                raise ValueError(f"GEOS-FP {url_key} lacks {missing}; available={list(ds.data_vars)}")
                            units = ds.time.attrs["units"]
                            numeric_time = cftime.date2num(dt.replace(tzinfo=None), units, calendar="standard")
                            times = np.asarray(ds.time.values)
                            index = int(np.argmin(abs(times - numeric_time)))
                            if abs(times[index] - numeric_time) > 1.6 / 24:
                                raise ValueError(f"GEOS-FP {url_key} has no time near {iso(dt)}")
                            piece = regional_subset(ds[[names[name.lower()] for name in fields]].isel(time=index),
                                                    [names[name.lower()] for name in fields]).load().drop_vars("time")
                            pieces.append(piece)
                        break
                    except (OSError, KeyError) as exc:
                        if attempt == 4:
                            raise RuntimeError(f"GEOS-FP {url_key} {iso(dt)} failed after {attempt} attempts") from exc
                        delay = 15 * attempt
                        print(f"GEOS-FP {url_key} {iso(dt)} attempt {attempt} failed: {exc}; retry in {delay}s", flush=True)
                        time.sleep(delay)
            xr.merge(pieces, compat="override").to_netcdf(target)
        outputs.append(check_nonempty(target))
    return outputs


def valid_ifs_subset(path, expected_messages):
    """Reject interrupted Range downloads before reusing Herbie's subset cache."""
    import eccodes as ec

    if not path.is_file() or path.stat().st_size < 1000:
        return False
    count = 0
    try:
        with path.open("rb") as stream:
            while handle := ec.codes_grib_new_from_file(stream):
                count += 1
                ec.codes_release(handle)
    except Exception:
        return False
    return count == expected_messages


def download_full_ifs_grib(url, target):
    """Resume a complete IFS GRIB when a public mirror's index is unavailable."""
    partial = target.with_suffix(".full.part")
    last_error = None
    for attempt in range(3):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                if offset and response.status_code == 206:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {offset}-"):
                        raise ValueError(f"Unexpected IFS resume range: {content_range}")
                    mode = "ab"
                elif response.status_code == 200:
                    mode = "wb"
                else:
                    raise ValueError(f"Unexpected IFS HTTP status: {response.status_code}")
                expected_total = (response.headers.get("Content-Range", "").rsplit("/", 1)[-1]
                                  if response.status_code == 206 else response.headers.get("Content-Length"))
                with partial.open(mode) as output:
                    for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                        if chunk:
                            output.write(chunk)
            size = partial.stat().st_size
            if expected_total and expected_total.isdigit() and size != int(expected_total):
                raise ValueError(f"IFS GRIB download truncated: {size} != {expected_total}")
            if size < 1_000_000:
                raise ValueError(f"IFS GRIB unexpectedly small: {size}")
            with partial.open("rb") as stream:
                if stream.read(4) != b"GRIB":
                    raise ValueError("IFS response is not a GRIB file")
                stream.seek(-4, 2)
                if stream.read(4) != b"7777":
                    raise ValueError("IFS GRIB has an incomplete last message")
            partial.replace(target)
            return check_nonempty(target)
        except (requests.RequestException, OSError, ValueError) as exc:
            last_error = exc
            print(f"IFS full GRIB attempt {attempt + 1}/3 failed: {exc}", flush=True)
            if attempt < 2:
                time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"IFS full GRIB unavailable: {last_error}") from last_error


class IFSIndexUnavailable(RuntimeError):
    """The GRIB object exists, but its remote Herbie index is unavailable."""


def download_ifs(folder, reuse_raw_from=None, source="auto"):
    from herbie import Herbie

    module = load_existing("IFS")
    historical = window(3)[0] < datetime.now(timezone.utc) - timedelta(days=3)
    if historical:
        print("IFS: historical Open Data is outside ECMWF's rolling archive; "
              "public mirrors may not retain it. Use --reuse-ifs-raw-from for archived GRIB.",
              flush=True)
    preferred = ("azure" if historical else "aws") if source == "auto" else source
    outputs = []
    cache = folder / "herbie_cache"
    cache.mkdir(exist_ok=True)
    for dt in window(3):
        target = folder / f"ifs_{dt:%Y%m%d%H}_high.grib2"
        if not target.exists() or target.stat().st_size < 1000:
            if reuse_raw_from is not None:
                raw_source = reuse_raw_from / target.name
                if raw_source.exists() and raw_source.stat().st_size >= 1000:
                    shutil.copy2(raw_source, target)
                    outputs.append(check_nonempty(target))
                    continue
            init, step = module.init_time_and_forecast_hour(dt)
            level_regex = "|".join(str(x) for x in levels_for("IFS"))
            fields = [rf":{v}:(?:{level_regex}):" for v in ("gh", "t", "u", "v", "w", "r")]
            fields += [rf":{v}:" for v in ("sp", "2t", "10u", "10v")]
            pieces = []
            requests_by_mirror = {}
            try:
                for field_index, search in enumerate(fields):
                    last_error = None
                    downloaded = False
                    for attempt in range(2):
                        for mirror in module.herbie_priority(preferred):
                            try:
                                request = requests_by_mirror.get(mirror)
                                if request is None:
                                    request = Herbie(init.replace(tzinfo=None), model="ifs",
                                                     product=module.open_data_stream(init), resolution="0p25",
                                                     fxx=step, priority=[mirror], save_dir=cache,
                                                     overwrite=True, verbose=False)
                                    if request.grib_source is None or request.idx_source is None:
                                        raise RuntimeError(f"No IFS GRIB/index at {mirror}")
                                    requests_by_mirror[mirror] = request
                                cached = Path(request.get_localFilePath(search))
                                expected_count = len(levels_for("IFS")) if field_index < 6 else 1
                                if not valid_ifs_subset(cached, expected_count):
                                    cached.unlink(missing_ok=True)
                                    piece = Path(request.download(search))
                                else:
                                    piece = cached
                                check_nonempty(piece)
                                if not valid_ifs_subset(piece, expected_count):
                                    raise ValueError(f"IFS subset is incomplete: {piece}")
                                pieces.append(piece)
                                downloaded = True
                                break
                            except requests.HTTPError as exc:
                                response = exc.response
                                if (mirror == "aws" and response is not None
                                        and response.status_code in (500, 502, 503, 504)
                                        and ".index" in response.url):
                                    raise IFSIndexUnavailable(f"AWS IFS index failed: {exc}") from exc
                                last_error = exc
                                requests_by_mirror.pop(mirror, None)
                                print(f"IFS {iso(dt)} {search} mirror={mirror} failed: {exc}", flush=True)
                            except Exception as exc:
                                if (mirror == "aws" and "503 Server Error" in str(exc)
                                        and ".grib2" in str(exc)):
                                    raise IFSIndexUnavailable(f"AWS IFS Range request failed: {exc}") from exc
                                last_error = exc
                                requests_by_mirror.pop(mirror, None)
                                print(f"IFS {iso(dt)} {search} mirror={mirror} failed: {exc}", flush=True)
                        if downloaded:
                            break
                        if attempt == 0:
                            time.sleep(15)
                    else:
                        raise RuntimeError(f"IFS {iso(dt)} {search} unavailable on all mirrors; "
                                           f"last error: {last_error}") from last_error
                partial = target.with_suffix(".partial.grib2")
                with partial.open("wb") as output:
                    for piece in pieces:
                        output.write(piece.read_bytes())
                check_nonempty(partial)
                partial.replace(target)
            except RuntimeError as exc:
                print(f"IFS indexed subsets failed at {iso(dt)} ({exc}); trying full GRIB", flush=True)
                aws = requests_by_mirror.get("aws")
                if aws is None:
                    aws = Herbie(init.replace(tzinfo=None), model="ifs",
                                 product=module.open_data_stream(init), resolution="0p25",
                                 fxx=step, priority=["aws"], save_dir=cache, verbose=False)
                last_error = exc
                candidates = [(init, step, aws)]
                for hours_back in (6, 12):
                    previous = init - timedelta(hours=hours_back)
                    forecast_hour = int((dt - previous).total_seconds() // 3600)
                    candidates.append((previous, forecast_hour, None))
                for cycle, forecast_hour, request in candidates:
                    if request is None:
                        try:
                            request = Herbie(cycle.replace(tzinfo=None), model="ifs",
                                             product=module.open_data_stream(cycle), resolution="0p25",
                                             fxx=forecast_hour, priority=["google"],
                                             save_dir=cache, verbose=False)
                        except Exception as mirror_error:
                            last_error = mirror_error
                            continue
                        target.with_suffix(".full.part").unlink(missing_ok=True)
                    for mirror in module.herbie_priority(preferred if cycle == init else "google"):
                        url = request.SOURCES.get(mirror)
                        if not url:
                            continue
                        try:
                            download_full_ifs_grib(url, target)
                            if cycle != init:
                                print(f"IFS {iso(dt)} using {iso(cycle)} +{forecast_hour}h forecast",
                                      flush=True)
                            break
                        except RuntimeError as mirror_error:
                            last_error = mirror_error
                            print(f"IFS full GRIB mirror={mirror} failed: {mirror_error}", flush=True)
                    if target.exists() and target.stat().st_size >= 1000:
                        break
                else:
                    raise RuntimeError(f"IFS full GRIB unavailable at {iso(dt)} on all mirrors") from last_error
        outputs.append(check_nonempty(target))
    return outputs


DOWNLOADERS = {"ERA5": download_era5, "FNL": download_fnl, "MERRA2": download_merra2,
               "GEOSFP": download_geosfp, "IFS": download_ifs}


def run_product(product, output_root, fnl_osdf=False, reuse_ifs_raw_from=None,
                ifs_source="auto", fnl_source="auto"):
    folder = output_root / product
    folder.mkdir(parents=True, exist_ok=True)
    save_status(folder, product=product, download="running", error=None)
    try:
        if product == "FNL":
            files = download_fnl(folder, source="osdf" if fnl_osdf else fnl_source)
        elif product == "IFS":
            files = download_ifs(folder, reuse_raw_from=reuse_ifs_raw_from, source=ifs_source)
        else:
            files = DOWNLOADERS[product](folder)
        save_status(folder, download="passed", file_count=len(files), error=None,
                    files=None, traceback=None, started_utc=None, finished_utc=None)
        print(f"{product}: downloaded {len(files)} files", flush=True)
        return True
    except Exception as exc:
        save_status(folder, download="failed", error=str(exc), traceback=None)
        print(f"{product}: FAILED: {exc}", file=sys.stderr, flush=True)
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "download"))
    parser.add_argument("--products", nargs="*", choices=PRODUCTS, default=list(PRODUCTS))
    parser.add_argument("--output-root", type=Path,
                        help="Run directory; defaults to runs/<case-id>")
    parser.add_argument("--case-id", help="Unique output/ARL identifier; provide all four case settings together")
    parser.add_argument("--overpass-utc", help="Observation time with timezone, e.g. 2025-02-22T01:12:17Z")
    parser.add_argument("--domain", type=float, nargs=4, metavar=("WEST", "SOUTH", "EAST", "NORTH"),
                        help="Urban domain in degrees; non-dateline-crossing")
    parser.add_argument("--receptor", type=float, nargs=3, metavar=("LAT", "LON", "AGL_M"),
                        help="Test receptor inside the urban domain")
    parser.add_argument("--padding-deg", type=float,
                        help="Expand each side of the urban domain by this many degrees (default: 5)")
    parser.add_argument("--reuse-ifs-raw-from", type=Path,
                        help="Optional directory with the same global IFS GRIB messages to copy before cropping")
    parser.add_argument("--ifs-source", choices=("auto", "aws", "azure", "google", "ecmwf"),
                        default="auto", help="Herbie source priority; auto uses Azure for historical IFS")
    parser.add_argument("--fnl-osdf-fallback", action="store_true",
                        help="Legacy alias: force public OSDF GRIB for FNL")
    parser.add_argument("--fnl-source", choices=("auto", "ncss", "osdf"), default="auto",
                        help="auto switches from NCSS to OSDF on an invalid response or network error")
    args = parser.parse_args(argv)
    case_options = (args.case_id, args.overpass_utc, args.domain, args.receptor)
    if any(value is not None for value in case_options) and not all(
            value is not None for value in case_options):
        parser.error("For a new case, provide --case-id, --overpass-utc, --domain, and --receptor together")
    output_root = (args.output_root or ROOT / "runs" / (args.case_id or CASE)).resolve()
    existing = output_root / "manifest.json"
    if existing.exists():
        original = configure_from_manifest(output_root)
        if args.case_id is not None:
            configure_case(args.case_id, args.overpass_utc,
                           dict(zip(("west", "south", "east", "north"), args.domain)),
                           args.receptor, args.padding_deg if args.padding_deg is not None else PADDING_DEG)
        elif args.padding_deg is not None:
            set_padding(args.padding_deg)
        if any(manifest()[key] != original.get(key) for key in
               ("case", "overpass_utc", "inversion_domain", "bounds", "domain_padding_deg")) or \
                list(RECEPTOR) != list(original.get("receptor", DEFAULT_RECEPTOR)):
            raise ValueError(f"Output directory already belongs to a different run: {existing}")
    elif args.case_id is not None:
        configure_case(args.case_id, args.overpass_utc,
                       dict(zip(("west", "south", "east", "north"), args.domain)),
                       args.receptor, args.padding_deg if args.padding_deg is not None else 5.0)
    else:
        set_padding(args.padding_deg if args.padding_deg is not None else 5.0)
    if args.command == "plan":
        print(json.dumps(manifest(), indent=2))
        return 0
    output_root.mkdir(parents=True, exist_ok=True)
    planned = manifest()
    if not existing.exists() or json.loads(existing.read_text()).get(
            "pressure_levels_by_product_hpa") != planned["pressure_levels_by_product_hpa"]:
        existing.write_text(json.dumps(planned, indent=2) + "\n")
    results = [run_product(product, output_root, fnl_osdf=args.fnl_osdf_fallback,
                           reuse_ifs_raw_from=args.reuse_ifs_raw_from,
                           ifs_source=args.ifs_source, fnl_source=args.fnl_source)
               for product in args.products]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
