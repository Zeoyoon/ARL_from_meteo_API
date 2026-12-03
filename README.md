# Regional Meteorology to ARL

This package builds on the `hysplit_data2arl` meteorological conversion utilities developed by NOAA's Air Resources Laboratory (ARL). It adds regional data downloads, an automated ARL conversion workflow, and output validation. [Original NOAA `hysplit_data2arl` source code](https://github.com/noaa-oar-arl/hysplit_data2arl) · [Official NOAA HYSPLIT model](https://ready2.arl.noaa.gov/HYSPLIT.php)

This package downloads regional meteorological fields around a UTC overpass and converts them to ARL files for HYSPLIT and STILT. It supports FNL, ERA5, MERRA-2 (`MERRA2`), GEOS-FP (`GEOSFP`), and IFS. The output uses product-specific horizontal grids and vertical levels and covers the preceding 24 hours, with extra records on both ends for time interpolation. The package prepares meteorological inputs for downstream simulations.

## Setup

Use a fresh source checkout on Linux x86-64 with `uv`, `micromamba`, and GNU Make available. From the package directory, run:

```bash
bash recreate_envs.sh
source .venv/bin/activate
```

The setup script creates the main Python environment, a separate Python 3.12 environment for ARCO-ERA5, and the ecCodes/Fortran environment used to compile the ARL converters.

The download workflow loads five companion modules from a sibling `meteorology_download/` directory: `FNL_download.py`, `ERA5_download.py`, `MERRA2_download.py`, `GEOSFP_download.py`, and `IFS_download.py`. Make those modules available alongside the package before running the corresponding downloads. Configure any data-provider credentials required by your selected products outside the checkout.

## Build a case

Supply a case ID, the overpass time in UTC, and the domain bounds in west, south, east, north order. Use `--padding-deg` to expand the meteorological domain on each side.

```bash
python arl.py plan --case-id seoul_demo --overpass-utc 2025-02-22T01:12:17Z \
  --domain 126.2 36.8 127.7 38.3 --padding-deg 10

python arl.py build --case-id seoul_demo --overpass-utc 2025-02-22T01:12:17Z \
  --domain 126.2 36.8 127.7 38.3 --padding-deg 10 \
  --products FNL ERA5 --era5-source arco
```

`plan` prints the case configuration. `build` downloads, converts, and validates the selected products, then writes each passing file to `runs/<case-id>/<case-id>_<PRODUCT>.ARL`. If the build is incomplete, staging files in `temp/<case-id>/` can be reused on a rerun. Existing final files are skipped. Use a new case ID when changing the domain or overpass time.

Select products with `--products`. ERA5 uses CDS by default. Use `--era5-source arco` to select the public ARCO-ERA5 dataset. IFS conversion also prepares ERA5 inputs for terrain and boundary-layer height. Run `python arl.py --help` for the full list of options.

For multiple overpasses, put one `<city>.csv` per city in a directory of your choice, with the columns `city`, `snapshot`, `date`, and `overpass_time_utc`. Preview the batch with:

```bash
python met_arl_tasks.py --csv-root ./overpasses --cities Seoul \
  --products FNL ERA5 --dry-run
```

Remove `--dry-run` to build the listed cases.

## Run the tests

From the package directory with the main environment active, run the local regression suite:

```bash
python -m unittest -v test_arl
```

The suite runs offline once dependencies and the companion modules are available. It covers case configuration, time windows, grid handling, and conversion checks. Tests that require prebuilt ARL fixtures or the HYSPLIT executable are skipped when those resources are unavailable.

To run just the time-window test:

```bash
python -m unittest -v test_arl.ARLWorkflowTest.test_window_brackets_backward_run
```
