"""Local regression checks for the urban ARL workflow (no network required)."""

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import eccodes as ec
import numpy as np
import xarray as xr

import pipeline as run
import arl
import qa
from merra2_numeric_qa import check as check_merra2_values
from arco_era5 import select_region
from convert import (era5_surface_for_ifs, fnl_grid, order_cached_arco_grib, regular_grid,
                     validate_pressure_message_order, write_message)
from pipeline import BBOX, LEVELS, OVERPASS, load_existing, merra2_source_times, set_padding, window


class ARLWorkflowTest(unittest.TestCase):
    def setUp(self):
        run.configure_case("oco3sam_250222_Seoul", "2025-02-22T01:12:17Z",
                           {"west": 126.2, "south": 36.8, "east": 127.7, "north": 38.3},
                           (37.489475, 127.01633, 100), 5)

    def tearDown(self):
        self.setUp()

    def test_configurable_case_manifest_and_window(self):
        domain = {"west": -88.2, "south": 41.4, "east": -87.0, "north": 42.2}
        run.configure_case("chicago_test", "2025-02-22T10:20:00-05:00",
                           domain, (41.88, -87.63, 100), 10)
        self.assertEqual(run.manifest()["overpass_utc"], "2025-02-22T15:20:00Z")
        self.assertEqual(BBOX, {"west": -98.2, "south": 31.4,
                                "east": -77.0, "north": 52.2})
        self.assertEqual(run.RECEPTOR, (41.88, -87.63, 100.0))
        self.assertEqual(window(3)[0].hour, 12)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(run.manifest()))
            run.configure_case("temporary", "2024-01-01T00:00:00Z",
                               {"west": 10, "south": 10, "east": 11, "north": 11},
                               (10.5, 10.5, 100), 0)
            run.configure_from_manifest(Path(directory))
            self.assertEqual(run.CASE, "chicago_test")
            self.assertEqual(run.RECEPTOR[1], -87.63)
            self.assertEqual(BBOX["west"], -98.2)

    def test_invalid_run_inputs(self):
        domain = {"west": -88.2, "south": 41.4, "east": -87.0, "north": 42.2}
        with self.assertRaises(ValueError):
            run.configure_case("../bad", "2025-02-22T15:20:00Z", domain,
                               (41.88, -87.63, 100), 10)
        with self.assertRaises(ValueError):
            run.configure_case("good", "2025-02-22T15:20:00Z", domain,
                               (41.88, -89, 100), 10)
        with self.assertRaises(ValueError):
            run.configure_case("good", "2025-02-22T15:20:00", domain,
                               (41.88, -87.63, 100), 10)

    def test_unified_cli_defaults_receptor_and_handles_arco_only(self):
        case = ["--case-id", "demo", "--overpass-utc", "2025-02-22T01:12:17Z",
                "--domain", "126", "37", "128", "39"]
        with patch.object(run, "main", return_value=0) as downloader:
            self.assertEqual(arl.main(["plan", *case]), 0)
            called = downloader.call_args.args[0]
            self.assertEqual(called[called.index("--receptor") + 1:][:3],
                             ["38.0", "127.0", "100.0"])
        with patch.object(run, "main", return_value=0) as downloader, \
                patch.object(arl.subprocess, "run") as arco_run:
            arco_run.return_value.returncode = 0
            self.assertEqual(arl.main(["download", *case, "--products", "ERA5",
                                       "--era5-source", "arco"]), 0)
            called = downloader.call_args.args[0]
            self.assertEqual(called[called.index("--products") + 1], "--output-root")
            self.assertIn("--high-levels", arco_run.call_args.args[0])
        with patch.object(run, "main", return_value=0) as downloader, \
                patch.object(arl.convert, "main") as converter, \
                patch.object(arl.qa, "inspect_arl", return_value={"records": 12, "levels": 13}):
            self.assertEqual(arl.main(["run", *case, "--products", "IFS"]), 0)
            called = downloader.call_args.args[0]
            self.assertEqual(called[called.index("--products") + 1:][:2], ["ERA5", "IFS"])
            converter.assert_called_once()

    def test_cli_creates_immutable_manifest_and_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            common = ["--output-root", directory, "--products", "FNL"]
            case = ["--case-id", "chicago_test", "--overpass-utc", "2025-02-22T15:20:00Z",
                    "--domain", "-88.2", "41.4", "-87.0", "42.2",
                    "--receptor", "41.88", "-87.63", "100", "--padding-deg", "10"]
            with patch.object(run, "run_product", return_value=True) as downloader:
                self.assertEqual(run.main(["download", *common, *case]), 0)
                self.assertEqual(run.main(["download", *common]), 0)
                self.assertEqual(downloader.call_count, 2)
            saved = json.loads((Path(directory) / "manifest.json").read_text())
            self.assertEqual(saved["case"], "chicago_test")
            self.assertEqual(saved["bounds"]["west"], -98.2)
            with self.assertRaises(ValueError):
                run.main(["download", *common, "--padding-deg", "9"])
            with patch.object(run, "run_product", return_value=False):
                self.assertEqual(run.main(["download", *common]), 1)

    def test_empty_product_download_prepares_manifest_for_arco(self):
        with tempfile.TemporaryDirectory() as directory:
            args = ["download", "--products", "--output-root", directory,
                    "--case-id", "arco_test", "--overpass-utc", "2025-02-22T01:12:17Z",
                    "--domain", "126", "37", "128", "39",
                    "--receptor", "38", "127", "100"]
            with patch.object(run, "run_product") as downloader:
                self.assertEqual(run.main(args), 0)
                downloader.assert_not_called()
            saved = json.loads((Path(directory) / "manifest.json").read_text())
            self.assertEqual(saved["case"], "arco_test")
            self.assertNotIn("times", saved)

    def test_signed_longitude_grib_and_arco_selection(self):
        lat = np.array([42.0, 41.75])
        lon = np.array([-87.75, -87.5, -87.25])
        values = np.arange(6, dtype=float).reshape(2, 3) + 270
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "negative_lon.grib2"
            with path.open("wb") as output:
                write_message(output, "t", window(3)[0], lat, lon, values, 850)
            with path.open("rb") as stream:
                handle = ec.codes_grib_new_from_file(stream)
                try:
                    got_lat, got_lon, got_values = regular_grid(handle)
                    np.testing.assert_allclose(got_lat, lat)
                    np.testing.assert_allclose(got_lon, lon)
                    np.testing.assert_allclose(got_values, values)
                finally:
                    ec.codes_release(handle)
        ds = xr.Dataset(coords={"latitude": [42.0, 41.75],
                                "longitude": [0.0, 0.25, 359.75]})
        selected = select_region(ds, slice(42.0, 41.75), slice(-0.25, 0.25))
        np.testing.assert_allclose(selected.longitude.values, [-0.25, 0.0, 0.25])
        run.configure_case("greenwich_test", "2025-02-22T01:12:17Z",
                           {"west": -0.25, "south": 41.75, "east": 0.25, "north": 42.0},
                           (41.875, 0.0, 100), 0)
        native = xr.Dataset({"T": (("lat", "lon"), np.ones((2, 3)))},
                            coords={"lat": [41.75, 42.0], "lon": [0.0, 0.25, 359.75]})
        subset = run.regional_subset(native, ("T",))
        np.testing.assert_allclose(subset.lon.values, [-0.25, 0.0, 0.25])

    def test_arco_pressure_messages_are_ordered_top_down(self):
        lat = np.array([42.0, 41.75])
        lon = np.array([127.0, 127.25])
        dt = window(3)[0]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.grib2"
            ordered = Path(directory) / "ordered.grib2"
            with source.open("wb") as output:
                for level in LEVELS:
                    for name in ("gh", "t", "u", "v", "w", "q"):
                        write_message(output, name, dt, lat, lon,
                                      np.full((2, 2), float(level)), level)
                for name in ("orog", "sp", "2t", "10u", "10v", "blh"):
                    write_message(output, name, dt, lat, lon, np.ones((2, 2)))
            order_cached_arco_grib(source, ordered)
            with self.assertRaisesRegex(ValueError, "top-down messages"):
                validate_pressure_message_order(source)
            validate_pressure_message_order(ordered)
            pressure_levels = []
            with ordered.open("rb") as stream:
                while handle := ec.codes_grib_new_from_file(stream):
                    try:
                        if ec.codes_get(handle, "typeOfLevel") == "isobaricInhPa":
                            pressure_levels.append(int(ec.codes_get(handle, "level")))
                    finally:
                        ec.codes_release(handle)
            self.assertEqual(pressure_levels,
                             [level for level in reversed(LEVELS) for _ in range(6)])

    def test_existing_arl_with_new_case_and_receptor(self):
        source = run.ROOT / "runs" / "oco3sam_250222_Seoul_pad10" / "IFS"
        arl = source / "oco3sam_250222_Seoul_IFS.ARL"
        cfg = source / "convert" / "arldata.cfg"
        binary = qa.HYSPLIT / "bin" / "linux_x64" / "hycs_std"
        if not arl.exists() or not cfg.exists() or not binary.exists():
            self.skipTest("Seoul +10 IFS ARL is not installed")
        run.configure_case("new_receptor_test", "2025-02-22T01:12:17Z",
                           {"west": 126.2, "south": 36.8, "east": 127.7, "north": 38.3},
                           (37.6, 127.1, 150), 10)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "IFS"
            (folder / "convert").mkdir(parents=True)
            (folder / "new_receptor_test_IFS.ARL").symlink_to(arl)
            (folder / "convert" / "arldata.cfg").symlink_to(cfg)
            report = qa.inspect_arl("IFS", folder)
            self.assertTrue(report["passed"])
            self.assertEqual(report["records"], 12)
            smoke = qa.smoke("IFS", folder)
            self.assertTrue(smoke["passed"])
            self.assertEqual((folder / "stilt_smoke" / "CONTROL").read_text().splitlines()[2],
                             "37.6 127.1 150.0")

    def test_window_brackets_backward_run(self):
        for step, count in ((1, 28), (3, 12)):
            times = window(step)
            self.assertEqual(len(times), count)
            self.assertTrue(times[0] < OVERPASS - timedelta(hours=24))
            self.assertTrue(times[-1] > OVERPASS)
            self.assertTrue(all(b - a == timedelta(hours=step)
                                for a, b in zip(times, times[1:])))

    def test_domain_and_vertical_extent(self):
        self.assertEqual(BBOX, {"north": 43.3, "south": 31.8,
                                "west": 121.2, "east": 132.7})
        self.assertEqual(LEVELS[-1], 100)
        self.assertIn(400, LEVELS)
        self.assertEqual(run.levels_for("FNL")[-1], 10)
        self.assertEqual(run.levels_for("ERA5")[-1], 1)
        self.assertEqual(run.levels_for("IFS")[-1], 50)
        self.assertEqual(run.levels_for("GEOSFP"), LEVELS)
        self.assertEqual(run.manifest()["pressure_levels_by_product_hpa"]["IFS"][-1], 50)

    def test_expanded_domain_and_fnl_grid(self):
        set_padding(10)
        try:
            self.assertEqual(BBOX, {"north": 48.3, "south": 26.8,
                                    "west": 116.2, "east": 137.7})
            self.assertEqual(fnl_grid(), {"north": 48.25, "south": 26.75,
                                          "west": 116.25, "east": 137.75})
        finally:
            set_padding(5)

    def test_fnl_grid_rounds_southern_domain_to_native_cells(self):
        run.configure_case("buenos_aires", "2024-11-14T09:00:00Z",
                           {"west": -58.8, "south": -35.1, "east": -57.8, "north": -34.1},
                           (-34.6, -58.3, 100), 10)
        self.assertEqual(fnl_grid(), {"west": -68.75, "south": -45.0,
                                      "east": -47.75, "north": -24.0})

    def test_merra2_time_centers(self):
        times = merra2_source_times()
        self.assertEqual(len(times), 24)
        self.assertEqual(times[0].strftime("%Y-%m-%dT%H:%M"), "2025-02-20T01:30")
        self.assertEqual(times[-1].strftime("%Y-%m-%dT%H:%M"), "2025-02-22T22:30")

    def test_merra2_time_centers_two_day_window(self):
        run.configure_case("riyadh_test", "2024-07-29T09:00:13Z",
                           {"west": 46, "south": 24, "east": 47.5, "north": 25.5},
                           (24.75, 46.75, 100), 10)
        self.assertEqual(len(merra2_source_times()), 16)

    def test_ifs_mirror_fallback(self):
        dt = datetime(2024, 7, 28, 6, tzinfo=timezone.utc)
        module = type("IFSModule", (), {
            "init_time_and_forecast_hour": staticmethod(lambda value: (value, 0)),
            "open_data_stream": staticmethod(lambda value: "scda"),
            "herbie_priority": staticmethod(lambda value: ["aws", "google"]),
        })()
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            mirrors = []

            class FakeRequest:
                def __init__(self, *args, priority, **kwargs):
                    self.mirror = priority[0]
                    self.grib_source = self.mirror
                    self.idx_source = self.mirror
                    mirrors.append(self.mirror)

                def get_localFilePath(self, search):
                    return folder / f"subset_{abs(hash(search))}.grib2"

                def download(self, search):
                    if self.mirror == "aws":
                        raise RuntimeError("503")
                    path = Path(self.get_localFilePath(search))
                    path.write_bytes(b"G" * 1024)
                    return path

            with patch.object(run, "window", return_value=[dt]), \
                    patch.object(run, "load_existing", return_value=module), \
                    patch.object(run, "valid_ifs_subset",
                                 side_effect=lambda path, count: path.is_file() and path.stat().st_size >= 1000), \
                    patch("herbie.Herbie", FakeRequest):
                files = run.download_ifs(folder)
            self.assertEqual(len(files), 1)
            self.assertEqual(mirrors[:2], ["aws", "google"])
            self.assertEqual(mirrors.count("google"), 1)

    def test_ifs_full_grib_tries_other_mirrors(self):
        dt = datetime(2025, 2, 10, 15, tzinfo=timezone.utc)
        module = type("IFSModule", (), {
            "init_time_and_forecast_hour": staticmethod(lambda value: (value, 0)),
            "open_data_stream": staticmethod(lambda value: "oper"),
            "herbie_priority": staticmethod(lambda value: ["aws", "google"]),
        })()

        class FakeRequest:
            grib_source = "aws"
            idx_source = "aws"
            grib = "https://aws.example/file.grib2"
            SOURCES = {"aws": "https://aws.example/file.grib2",
                       "google": "https://google.example/file.grib2"}

            def __init__(self, *args, **kwargs):
                pass

            def get_localFilePath(self, search):
                return Path("/tmp/nonexistent-ifs-test.grib2")

            def download(self, search):
                raise RuntimeError("503 Server Error for .grib2")

        def full_download(url, target):
            if "aws" in url:
                raise RuntimeError("AWS 503")
            target.write_bytes(b"GRIB" + b"x" * 1000 + b"7777")
            return target

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(run, "window", return_value=[dt]), \
                    patch.object(run, "load_existing", return_value=module), \
                    patch.object(run, "valid_ifs_subset", return_value=False), \
                    patch.object(run, "download_full_ifs_grib", side_effect=full_download) as download, \
                    patch("herbie.Herbie", FakeRequest):
                self.assertEqual(len(run.download_ifs(Path(directory))), 1)
            self.assertEqual(download.call_count, 2)

    def test_ifs_uses_arco_high_level_surface_patch(self):
        dt = window(1)[0]
        with tempfile.TemporaryDirectory() as directory:
            era5 = Path(directory)
            high = era5 / f"era5_arco_{dt:%Y%m%d%H}_high.grib2"
            patch_file = era5 / f"era5_arco_{dt:%Y%m%d%H}.grib2"
            high.touch()
            self.assertEqual(era5_surface_for_ifs(era5, dt), high)
            patch_file.touch()
            self.assertEqual(era5_surface_for_ifs(era5, dt), patch_file)

    def test_fnl_empty_ncss_response_is_not_a_netcdf_dependency_error(self):
        reply = SimpleNamespace(content=b"", headers={})
        with self.assertRaisesRegex(run.FNLNCSSUnavailable, "returned 0 bytes"):
            run.open_fnl_ncss_response(reply, datetime(2025, 9, 6, 12, tzinfo=timezone.utc))

    def test_fnl_auto_fallback_is_sticky_for_one_case(self):
        times = [datetime(2025, 9, 6, hour, tzinfo=timezone.utc) for hour in (9, 12)]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)

            def osdf_hour(path, dt):
                target = path / f"fnl_{dt:%Y%m%d%H}_high.grib2"
                target.write_bytes(b"G" * 1024)
                return str(target)

            with patch.object(run, "window", return_value=times), \
                    patch.object(run, "download_fnl_hour",
                                 side_effect=run.FNLNCSSUnavailable("empty")) as ncss, \
                    patch.object(run, "download_fnl_osdf_hour", side_effect=osdf_hour) as osdf:
                self.assertEqual(len(run.download_fnl(folder, source="auto")), 2)
            self.assertEqual(ncss.call_count, 1)
            self.assertEqual(osdf.call_count, 2)

    def test_merra2_regional_arl_matches_native_fields(self):
        folder = run.ROOT / "runs" / "oco3sam_250222_Seoul_pad10" / "MERRA2"
        if not (folder / "oco3sam_250222_Seoul_MERRA2.ARL").exists():
            self.skipTest("Corrected Seoul MERRA2 ARL is not installed")
        run.set_padding(10)
        try:
            report = check_merra2_values(folder)
            self.assertTrue(report["passed"], report["failed"][:3])
            self.assertGreaterEqual(report["checks"], 192)
        finally:
            run.set_padding(5)

    def test_fnl_cycle_mapping(self):
        fnl = load_existing("FNL")
        for dt in window(3):
            init, lead = fnl.init_time_and_forecast_hour(dt)
            self.assertIn(init.hour, (0, 6, 12, 18))
            self.assertIn(lead, (0, 3))
            self.assertEqual(init + timedelta(hours=lead), dt)

    def test_grib2_grid_and_valid_time(self):
        lat = np.array([43.25, 43.0, 42.75])
        lon = np.array([121.25, 121.5, 121.75])
        values = np.arange(9, dtype=float).reshape(3, 3) + 270
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.grib2"
            with path.open("wb") as output:
                write_message(output, "t", window(3)[0], lat, lon, values, 850)
            with path.open("rb") as stream:
                handle = ec.codes_grib_new_from_file(stream)
                try:
                    self.assertEqual(ec.codes_get(handle, "edition"), 2)
                    self.assertEqual(ec.codes_get(handle, "shortName"), "t")
                    self.assertEqual(ec.codes_get(handle, "level"), 850)
                    self.assertEqual(ec.codes_get(handle, "Ni"), 3)
                    self.assertEqual(ec.codes_get(handle, "Nj"), 3)
                    self.assertEqual(ec.codes_get(handle, "validityDate"),
                                     int(window(3)[0].strftime("%Y%m%d")))
                    self.assertEqual(ec.codes_get(handle, "validityTime"),
                                     int(window(3)[0].strftime("%H%M")))
                    np.testing.assert_allclose(ec.codes_get_values(handle).reshape(3, 3), values)
                finally:
                    ec.codes_release(handle)


if __name__ == "__main__":
    unittest.main()
