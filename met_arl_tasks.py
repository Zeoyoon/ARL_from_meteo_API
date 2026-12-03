#!/usr/bin/env python3
"""Batch-build city overpass ARLs from footprint_OCO_urban CSV files.

Preview: python met_arl_tasks.py --dry-run --limit 3
Run:     python met_arl_tasks.py --cities Seoul --products FNL ERA5 --limit 1
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import arl
import pipeline


URBAN_INV_DOMAINS = {
    "Seoul": {"lat_min": 36.8, "lat_max": 38.3, "lon_min": 126.2, "lon_max": 127.7},
    "Paris": {"lat_min": 48.1, "lat_max": 49.6, "lon_min": 1.6, "lon_max": 3.1},
    "Shanghai": {"lat_min": 30.5, "lat_max": 32.0, "lon_min": 120.7, "lon_max": 122.2},
    "Riyadh": {"lat_min": 24.0, "lat_max": 25.5, "lon_min": 46.0, "lon_max": 47.5},
    "Baghdad": {"lat_min": 32.5, "lat_max": 34.0, "lon_min": 43.6, "lon_max": 45.1},
    "Melbourne": {"lat_min": -38.5, "lat_max": -37.0, "lon_min": 144.2, "lon_max": 145.7},
    "BuenosAires": {"lat_min": -35.3, "lat_max": -33.8, "lon_min": -59.2, "lon_max": -57.7},
}
DEFAULT_CITIES = ("Seoul", "Shanghai", "Riyadh", "BuenosAires",)# "Baghdad")
DEFAULT_CSV_ROOT = pipeline.ROOT.parent / "footprint_OCO_urban"


def read_cases(cities, csv_root):
    """Read one case per city and UTC hour; reject ambiguous collisions."""
    cases = {}
    for city in cities:
        domain = URBAN_INV_DOMAINS[city]
        path = csv_root / f"{city}.csv"
        with path.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            required = {"city", "snapshot", "date", "overpass_time_utc"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"{path}: missing required CSV columns")
            for line, row in enumerate(reader, 2):
                if row["city"] != city:
                    raise ValueError(f"{path}:{line}: city mismatch: {row['city']}")
                raw = row["overpass_time_utc"].strip()
                try:
                    moment = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                except ValueError as exc:
                    raise ValueError(f"{path}:{line}: invalid overpass time: {raw}") from exc
                moment = moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)
                case_id = f"{city}_{moment:%Y%m%d%H}"
                if case_id in cases:
                    if cases[case_id][0].replace(microsecond=0) != moment.replace(microsecond=0):
                        raise ValueError(f"{path}:{line}: two distinct overpasses share {case_id}")
                    continue
                bounds = (domain["lon_min"], domain["lat_min"],
                          domain["lon_max"], domain["lat_max"])
                cases[case_id] = (moment, bounds)
    return sorted(cases.items(), key=lambda item: (item[1][0], item[0]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cities", nargs="+", choices=tuple(URBAN_INV_DOMAINS), default=list(DEFAULT_CITIES))
    parser.add_argument("--products", nargs="+", choices=pipeline.PRODUCTS, default=list(pipeline.PRODUCTS))
    parser.add_argument("--padding-deg", type=float, default=10.0)
    parser.add_argument("--csv-root", type=Path, default=DEFAULT_CSV_ROOT)
    parser.add_argument("--runs-root", type=Path, default=pipeline.ROOT / "runs")
    parser.add_argument("--temp-root", type=Path, default=pipeline.ROOT / "temp")
    parser.add_argument("--era5-source", choices=("cds", "arco"), default="arco")
    parser.add_argument("--fnl-osdf-fallback", action="store_true")
    parser.add_argument("--fnl-source", choices=("auto", "ncss", "osdf"), default="auto")
    parser.add_argument("--ifs-raw-root", type=Path,
                        help="Optional archive with <case-id>/IFS/ifs_*_high.grib2 inputs")
    parser.add_argument("--ifs-source", choices=("auto", "aws", "azure", "google", "ecmwf"),
                        default="auto")
    parser.add_argument("--limit", type=int, help="Process only the first N cases")
    parser.add_argument("--dry-run", action="store_true", help="Print work without network or file writes")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not 0 <= args.padding_deg <= 30:
        parser.error("--padding-deg must be between 0 and 30")
    cases = read_cases(args.cities, args.csv_root)
    if args.limit:
        cases = cases[:args.limit]
    failures = []
    for case_id, (moment, domain) in cases:
        final = args.runs_root / case_id
        stage = args.temp_root / case_id
        missing = [product for product in args.products if not (final / f"{case_id}_{product}.ARL").is_file()]
        print(f"{case_id} {moment.isoformat()} missing={','.join(missing) or 'none'}")
        if args.dry_run or not missing:
            continue
        try:
            passed = arl.build_case(case_id, moment.isoformat(), domain, args.products,
                                    padding_deg=args.padding_deg, output_root=final,
                                    temp_root=stage, era5_source=args.era5_source,
                                    fnl_osdf_fallback=args.fnl_osdf_fallback,
                                    fnl_source=args.fnl_source,
                                    reuse_ifs_raw_from=(args.ifs_raw_root / case_id / "IFS"
                                                        if args.ifs_raw_root else None),
                                    ifs_source=args.ifs_source)
            if not passed:
                failures.append(case_id)
        except Exception as exc:
            print(f"{case_id}: failed: {exc}", flush=True)
            failures.append(case_id)
    print(f"Cases: {len(cases)}; incomplete: {len(failures)}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
