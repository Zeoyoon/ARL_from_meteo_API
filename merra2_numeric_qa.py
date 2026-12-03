#!/usr/bin/env python3
"""Compare unpacked MERRA2 ARL winds and state against the regional NetCDF inputs."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr

import pipeline as run
from pipeline import ROOT, configure_from_manifest
from qa import config_path, config_field


FIELDS = (
    ("U10M", "SLV", "U10M", 1.0, None),
    ("V10M", "SLV", "V10M", 1.0, None),
    ("PRSS", "SLV", "PS", 0.01, None),
    ("PBLH", "FLX", "PBLH", 1.0, None),
    ("UWND", "Nv", "U", 1.0, 0),
    ("VWND", "Nv", "V", 1.0, 0),
    ("TEMP", "Nv", "T", 1.0, 0),
    ("PRES", "Nv", "PL", 0.01, 0),
    ("UWND", "Nv", "U", 1.0, 35),
    ("VWND", "Nv", "V", 1.0, 35),
    ("WWND", "Nv", "OMEGA", 0.01, 35),
    ("SPHU", "Nv", "QV", 1.0, 35),
    ("UWND", "Nv", "U", 1.0, 71),
    ("VWND", "Nv", "V", 1.0, 71),
    ("TEMP", "Nv", "T", 1.0, 71),
    ("PRES", "Nv", "PL", 0.01, 71),
)
TAGS = {"Nv": "tavg3_3d_asm_Nv", "SLV": "tavg1_2d_slv_Nx", "FLX": "tavg1_2d_flx_Nx"}


def unpack_record(record: bytes, nx: int, ny: int, name: str) -> tuple[np.ndarray, float]:
    label = record[:50].decode("ascii")
    if label[14:18] != name:
        raise ValueError(f"Expected {name}, got {label[14:18]} in ARL record")
    exponent = int(label[18:22])
    precision = float(label[22:36])
    initial = float(label[36:50])
    scale = 2.0 ** (exponent - 7)
    packed = np.frombuffer(record[50:], dtype=np.uint8).reshape(ny, nx).astype(np.int16)
    first_column = initial + np.cumsum((packed[:, 0] - 127) * scale)
    values = np.empty((ny, nx), dtype=np.float64)
    values[:, 0] = first_column
    values[:, 1:] = first_column[:, None] + np.cumsum((packed[:, 1:] - 127) * scale, axis=1)
    return values, precision


def record_offsets(cfg: Path) -> tuple[int, int, dict[tuple[int, str], int], int]:
    text = cfg.read_text()
    nx = int(config_field(text, "Numb X pt:"))
    ny = int(config_field(text, "Numb Y pt:"))
    offsets = {}
    pos = 0
    for level, line in enumerate(line for line in text.splitlines() if line.startswith("Level ")):
        words = line.split()
        # Level N: value count VAR1 VAR2 ...
        count = int(words[3])
        for name in words[4:4 + count]:
            offsets[level, name] = pos
            pos += 1
    return nx, ny, offsets, pos


def check(folder: Path, arl: Path | None = None) -> dict:
    cfg = config_path(folder, "MERRA2")
    nx, ny, offsets, nvars = record_offsets(cfg)
    arl = arl or folder / f"{run.CASE}_MERRA2.ARL"
    record_bytes = 50 + nx * ny
    dates = sorted({t.date() for t in run.window(3)})
    ntime = 8 * len(dates)
    total_records = arl.stat().st_size // record_bytes
    if arl.stat().st_size % record_bytes or total_records % ntime:
        raise ValueError("ARL record length or time count is inconsistent")
    records_per_time = total_records // ntime
    nindex = records_per_time - nvars
    if nindex < 1:
        raise ValueError("ARL index records missing")
    results = []
    with arl.open("rb") as stream:
        for day_index, day in enumerate(dates):
            stream_number = run.load_existing("MERRA2").merra2_stream(datetime(day.year, day.month, day.day))
            datasets = {}
            try:
                for source in TAGS:
                    filename = f"MERRA2_{stream_number}.{TAGS[source]}.{day:%Y%m%d}.nc4"
                    datasets[source] = xr.open_dataset(folder / filename)
                for hour_index in (0, 1, 4, 7):
                    time_index = day_index * 8 + hour_index
                    index_offset = time_index * records_per_time * record_bytes
                    stream.seek(index_offset)
                    index_label = stream.read(50).decode("ascii")
                    if index_label[14:18] != "INDX" or int(index_label[6:8]) != 1 + hour_index * 3:
                        raise ValueError(f"Unexpected ARL time label at record {time_index}: {index_label}")
                    for name, source, variable, factor, level in FIELDS:
                        arl_level = 0 if level is None else level + 1
                        offset = nindex + offsets[arl_level, name]
                        stream.seek(index_offset + offset * record_bytes)
                        values, precision = unpack_record(stream.read(record_bytes), nx, ny, name)
                        src = datasets[source][variable]
                        src_time = 1 + hour_index * 3 if level is None else hour_index
                        if level is not None:
                            src = src.isel(lev=71 - level)
                        expected = np.asarray(src.isel(time=src_time).values, dtype=float) * factor
                        delta = values - expected
                        rmse = float(np.sqrt(np.mean(delta ** 2)))
                        tolerance = max(0.05, 4 * precision)
                        results.append({"time": f"{day}T{1 + hour_index * 3:02d}:30Z",
                                        "field": name, "arl_level": arl_level,
                                        "rmse": rmse, "max_abs_error": float(np.max(np.abs(delta))),
                                        "packing_precision": precision,
                                        "tolerance": tolerance, "passed": bool(rmse <= tolerance)})
            finally:
                for ds in datasets.values():
                    ds.close()
    return {"passed": all(item["passed"] for item in results), "checks": len(results),
            "failed": [item for item in results if not item["passed"]], "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs" / run.CASE)
    args = parser.parse_args()
    configure_from_manifest(args.output_root)
    folder = args.output_root / "MERRA2"
    report = check(folder)
    (folder / "numeric_qa.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passed": report["passed"], "checks": report["checks"],
                      "failures": len(report["failed"]), "examples": report["failed"][:3]}, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
