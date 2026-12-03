#!/usr/bin/env python3
"""Download regional meteorology and convert it to HYSPLIT/STILT ARL.

Run `python arl.py --help` for the small set of case and product options.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import convert
import pipeline
import qa


def build_case(case_id, overpass_utc, domain, products, *, padding_deg=10.0,
               output_root=None, temp_root=None, era5_source="cds",
               fnl_osdf_fallback=False, reuse_ifs_raw_from=None, ifs_source="auto",
               fnl_source="auto"):
    """Run the existing converter in temp and publish only QA-passed ARLs."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", case_id):
        raise ValueError("Invalid case ID")
    requested = list(dict.fromkeys(products))
    if not requested or any(product not in pipeline.PRODUCTS for product in requested):
        raise ValueError("Select one or more supported products")
    final = Path(output_root or pipeline.ROOT / "runs" / case_id).absolute()
    stage = Path(temp_root or pipeline.ROOT / "temp" / case_id).absolute()
    if final == stage or final in stage.parents or stage in final.parents:
        raise ValueError("Final and temporary directories must be separate")
    if stage.is_symlink():
        raise ValueError(f"Refusing a symlinked temporary directory: {stage}")
    if final.exists() and (final.is_symlink() or any(
            path.suffix != ".ARL" or not path.is_file() or path.is_symlink()
            for path in final.iterdir())):
        raise ValueError(f"Final directory contains non-ARL files: {final}")
    names = {product: f"{case_id}_{product}.ARL" for product in requested}
    missing = [product for product in requested if not (final / names[product]).is_file()]
    if not missing:
        print(f"{case_id}: all requested ARLs already present", flush=True)
        return True
    args = ["run", "--case-id", case_id, "--overpass-utc", overpass_utc,
            "--domain", *map(str, domain), "--padding-deg", str(padding_deg),
            "--output-root", str(stage), "--products", *missing,
            "--era5-source", era5_source]
    if fnl_osdf_fallback:
        args.append("--fnl-osdf-fallback")
    if reuse_ifs_raw_from is not None:
        args += ["--reuse-ifs-raw-from", str(reuse_ifs_raw_from)]
    args += ["--ifs-source", ifs_source, "--fnl-source", fnl_source]
    manifest_path = stage / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        west, south, east, north = map(float, domain)
        expected_domain = {"west": west, "south": south, "east": east, "north": north}
        expected_time = datetime.fromisoformat(overpass_utc.replace("Z", "+00:00"))
        expected_time = expected_time.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if (existing.get("case") != case_id or existing.get("overpass_utc") != expected_time
                or existing.get("inversion_domain") != expected_domain
                or existing.get("domain_padding_deg") != padding_deg):
            raise ValueError(f"Temporary directory belongs to a different case: {stage}")
    def staged_and_valid(product):
        status = stage / product / "status.json"
        source = stage / product / names[product]
        if not source.is_file() or not status.is_file():
            return False
        state = json.loads(status.read_text())
        return state.get("conversion") == "passed" and state.get("qa") == "passed"

    if not all(staged_and_valid(product) for product in missing):
        try:
            main(args)
        except Exception as exc:
            print(f"{case_id}: staging failed: {exc}", file=sys.stderr, flush=True)
    for product in missing:
        source = stage / product / names[product]
        if not staged_and_valid(product):
            continue
        final.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=final, prefix=".publishing-", delete=False) as tmp:
            pending = Path(tmp.name)
            try:
                with source.open("rb") as inp:
                    shutil.copyfileobj(inp, tmp)
            except BaseException:
                pending.unlink(missing_ok=True)
                raise
        os.replace(pending, final / names[product])
        print(f"{case_id}: published {product}", flush=True)
    complete = all((final / name).is_file() for name in names.values())
    unrelated = [product for product in pipeline.PRODUCTS
                 if product not in requested and not (product == "ERA5" and "IFS" in requested)
                 and (stage / product).exists()]
    if complete and stage.exists() and not unrelated:
        shutil.rmtree(stage)
    return complete


def case_arguments(args, parser):
    supplied = (args.case_id, args.overpass_utc, args.domain)
    if any(value is not None for value in supplied) and not all(value is not None for value in supplied):
        parser.error("New cases require --case-id, --overpass-utc and --domain together")
    if args.receptor is not None and args.domain is None:
        parser.error("--receptor requires a new case with --domain")
    if args.case_id is None:
        return []
    west, south, east, north = args.domain
    receptor = args.receptor or ((south + north) / 2, (west + east) / 2, 100.0)
    return ["--case-id", args.case_id, "--overpass-utc", args.overpass_utc,
            "--domain", *map(str, args.domain), "--receptor", *map(str, receptor)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "download", "convert", "check", "run", "build"),
                        help="build publishes only validated ARLs; run keeps the legacy layout")
    parser.add_argument("--products", nargs="+", choices=pipeline.PRODUCTS,
                        default=list(pipeline.PRODUCTS))
    parser.add_argument("--output-root", type=Path, help="Case directory under runs/ by default")
    parser.add_argument("--temp-root", type=Path, help="Temporary case directory for build")
    parser.add_argument("--case-id", help="Short name for a new case")
    parser.add_argument("--overpass-utc", help="Observation time, e.g. 2025-02-22T01:12:17Z")
    parser.add_argument("--domain", type=float, nargs=4,
                        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
                        help="Urban inversion domain in degrees")
    parser.add_argument("--padding-deg", type=float, default=None,
                        help="Meteorology margin on each side; default 5 degrees")
    parser.add_argument("--receptor", type=float, nargs=3,
                        metavar=("LAT", "LON", "AGL_M"),
                        help="Optional test receptor; default is domain center at 100 m")
    parser.add_argument("--era5-source", choices=("cds", "arco"), default="cds",
                        help="CDS GRIB or public high-level ARCO-ERA5 fallback")
    parser.add_argument("--fnl-osdf-fallback", action="store_true",
                        help="Legacy alias: force public OSDF GRIB for FNL")
    parser.add_argument("--fnl-source", choices=("auto", "ncss", "osdf"), default="auto",
                        help="auto switches from invalid NCSS responses to public OSDF GRIB")
    parser.add_argument("--reuse-ifs-raw-from", type=Path,
                        help="Optional directory containing the same global IFS GRIB messages")
    parser.add_argument("--ifs-source", choices=("auto", "aws", "azure", "google", "ecmwf"),
                        default="auto", help="Herbie source priority; auto uses Azure for historical IFS")
    args = parser.parse_args(argv)
    if args.action == "build":
        case_arguments(args, parser)
        if not args.case_id:
            parser.error("build requires --case-id, --overpass-utc and --domain")
        return int(not build_case(args.case_id, args.overpass_utc, args.domain,
                                  args.products, padding_deg=args.padding_deg if args.padding_deg is not None else 10.0,
                                  output_root=args.output_root, temp_root=args.temp_root,
                                  era5_source=args.era5_source,
                                  fnl_osdf_fallback=args.fnl_osdf_fallback,
                                  reuse_ifs_raw_from=args.reuse_ifs_raw_from,
                                  ifs_source=args.ifs_source, fnl_source=args.fnl_source))
    output_root = (args.output_root or pipeline.ROOT / "runs" / (args.case_id or pipeline.CASE)).resolve()
    requested = list(dict.fromkeys(args.products))
    common = ["--output-root", str(output_root)]

    if args.action in ("plan", "download", "run"):
        common += case_arguments(args, parser)
        if args.padding_deg is not None:
            common += ["--padding-deg", str(args.padding_deg)]
    elif any(value is not None for value in (args.overpass_utc, args.domain, args.receptor,
                                              args.padding_deg)):
        parser.error("Case settings are used with plan/download/run; convert/check read manifest.json")

    if args.action == "plan":
        return pipeline.main(["plan", *common])

    if args.action == "check":
        pipeline.configure_from_manifest(output_root)

    failed = False
    if args.action in ("download", "run"):
        needs_era5 = "ERA5" in requested or "IFS" in requested
        downloads = list(requested)
        if needs_era5 and args.era5_source == "cds" and "ERA5" not in downloads:
            downloads.insert(0, "ERA5")
        if needs_era5 and args.era5_source == "arco":
            downloads = [product for product in downloads if product != "ERA5"]
        download_args = ["download", "--products", *downloads, *common]
        if args.fnl_osdf_fallback:
            download_args.append("--fnl-osdf-fallback")
        download_args += ["--fnl-source", args.fnl_source]
        if args.reuse_ifs_raw_from:
            download_args += ["--reuse-ifs-raw-from", str(args.reuse_ifs_raw_from)]
        download_args += ["--ifs-source", args.ifs_source]
        failed = pipeline.main(download_args) != 0
        if needs_era5 and args.era5_source == "arco":
            arco_python = pipeline.ROOT / ".venv312" / "bin" / "python"
            python = arco_python if arco_python.exists() else Path(sys.executable)
            result = subprocess.run([str(python), str(pipeline.ROOT / "arco_era5.py"),
                                     "--high-levels", "--output-root", str(output_root)],
                                    check=False)
            failed |= result.returncode != 0
        if args.action == "download":
            return int(failed)

    for product in requested:
        if args.action in ("convert", "run"):
            try:
                convert.main([product, "--output-root", str(output_root)])
            except Exception as exc:
                print(f"{product}: conversion failed: {exc}", file=sys.stderr, flush=True)
                failed = True
                continue
        if args.action in ("check", "run"):
            try:
                report = qa.inspect_arl(product, output_root / product)
                print(f"{product}: ARL QA passed ({report['records']} times, "
                      f"{report['levels']} levels)", flush=True)
            except Exception as exc:
                pipeline.save_status(output_root / product, qa="failed", qa_error=str(exc))
                print(f"{product}: QA failed: {exc}", file=sys.stderr, flush=True)
                failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
