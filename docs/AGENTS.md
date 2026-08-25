# Repository Guide for Coding Agents

## Purpose and shape

This repository is a notebook-first collection of utilities for finding,
downloading, loading, plotting, spectrally analyzing, and regridding SWOT sea
surface height data. It is not currently an installable Python package: the
example notebooks add `../src/` to `sys.path` and import modules directly.

The intended workflow is:

1. Create the pinned Conda environment from `swot_python12.yml`.
2. Configure Earthdata/Copernicus credentials with `gen_netrc.py` and provide
   AVISO+ credentials separately.
3. Download orbit geometry into the ignored `orbit_data/` directory.
4. Work through the numbered notebooks in `examples/`: locate passes, download
   swaths, plot them, calculate spectra, and regrid them.

Large scientific inputs and generated products generally belong outside Git.
The main ignored local-data locations are `orbit_data/`,
`ne_10m_bathymetry_all/`, and `SWOT_L3/`.

## Code map

- `README.md`: short setup guide and ordered notebook tour.
- `examples/001_*.ipynb`: locate intersecting SWOT passes from orbit
  shapefiles.
- `examples/002_*.ipynb`: legacy SFTP download and spatial subsetting.
- `examples/0021_*.ipynb`: preferred, parallel-capable THREDDS download path.
- `examples/003_*.ipynb`: load and plot Kuroshio swaths.
- `examples/004_*.ipynb`: along-swath SSH power spectra.
- `examples/005_*.ipynb`: ENU projection and regular-grid resampling.
- `src/THREDDS_download_swaths.py`: AVISO THREDDS catalog parsing, HTTP
  downloads, optional variable selection/subsetting, and its CLI.
- `src/download_swaths.py`: orbit intersection plus older Paramiko/SFTP
  downloader.
- `src/data_loaders.py`: load local cycle/pass NetCDF files and remap quality
  flags.
- `src/swot_utils.py`: fast index-based and general xarray spatial subsetting,
  plus spectral analysis.
- `src/interp_utils.py`: latitude/longitude to local ENU transforms and 2-D
  binning for regular grids.
- `src/plotting_scripts.py`: bathymetry retrieval and Cartopy swath plotting.
- `src/download_SST.py`: Earthaccess SST retrieval, filtering, regridding, and
  time aggregation.
- `src/make_gif.py`: animate time-indexed xarray fields.
- `src/download_swot_orbit.sh`: downloads AVISO orbit shapefile archives.

## Development conventions

- Run commands from the repository root unless a notebook explicitly assumes
  `examples/` as its working directory. Several paths are relative and differ
  between scripts and notebooks, so inspect the caller before changing them.
- Preserve zero-padded three-character cycle and pass IDs (for example `001`).
  Filename parsing and directory names such as `cycle_001` depend on them.
- SWOT fields are xarray datasets with 2-D `latitude` and `longitude`; many
  helpers assume the first dimension is along-track and the second is
  cross-track. Treat dimension-order changes as behavior changes.
- `swot_utils.subset` is the faster, index-oriented path for roughly
  north-south SWOT swaths. Use `swot_utils.xr_subset` for arbitrary spatial
  grids, accepting its higher loading cost.
- Longitude normalization uses the `[-180, 180)` convention in the general
  subsetting and ENU paths. Check dateline behavior explicitly when editing.
- Avoid mutable list defaults in new APIs. Existing code has some; do not copy
  the pattern.
- Keep notebooks readable and avoid committing large cell outputs or generated
  NetCDF/Zarr products. Do not overwrite reference figures unless the requested
  result intentionally changes them.
- Do not add credentials, access tokens, `.netrc` contents, or private data URLs
  to code, notebooks, logs, or documentation. Prefer interactive input,
  environment variables, or local ignored configuration.

## Verification

There is currently no automated test suite or package configuration. Use checks
proportional to the change:

```bash
python -m compileall -q src gen_netrc.py
bash -n src/download_swot_orbit.sh
```

For numerical helpers, add small synthetic xarray/NumPy checks that verify
dimensions, coordinates, NaN handling, and values without requiring network
access or large datasets. For notebook changes, execute the affected notebook
in the `swot_python12` environment when its data and credentials are available;
otherwise validate imports and the changed cells separately and state what was
not exercised. Network download checks should use the smallest possible
catalog/query and must not commit downloaded data.

## Known repository hazards

- `src/download_swot_orbit.sh` currently contains unresolved Git conflict
  markers, so its shell syntax check and the README setup command fail until the
  conflict is resolved.
- Download modules currently include credential-like CLI/function defaults.
  Treat them as exposed: remove them from source, rotate the corresponding
  credentials, and use runtime configuration before relying on these paths.
- `src/swot_utils.py` calls `xrft` in its spectral helper while the module import
  is commented out. The spectrum notebook may supply the name interactively,
  but direct module use can fail.
- A few NetCDF data products under a literal `examples/~/scratch/...` path are
  tracked despite the repository's general large-data policy. Do not add more;
  confirm provenance before moving or deleting existing files.
- Some helpers delete or replace local files during cleanup/subsetting. Resolve
  and validate the exact output path before exercising `clean=True` or cleanup
  functions.

