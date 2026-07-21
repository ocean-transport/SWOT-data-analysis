# SWOT-data-analysis

⚠️ Formalizing a collection of scripts I (Tatsu) have been using to analyze SWOT data. More to come hopefully. Contributions welcome!

<img src="Figures/Kuroshio_SSHA_DUACS_overlay_PSD_lowres.gif" alt="" width="1000">

## Getting started

1. Create the conda environment from the provided spec: `conda env create -f swot_python12.yml`.
2. Set up your data-access credentials by running `python gen_netrc.py`, which writes a `.netrc` for NASA Earthdata and Copernicus Marine (used by the SST and regridding examples). To download SWOT data you will also need an [AVISO+ account](https://www.aviso.altimetry.fr/en/my-aviso-plus.html).
3. Download the SWOT orbit shapefiles with `bash src/download_swot_orbit.sh` (they land in `orbit_data/`). These are needed by the examples below to locate swaths.

## Quick Examples 

1. [Find swaths using orbit shapefile](examples/001_Find_swaths_using_orbit_shapefile.ipynb). The first notebook gives an example of using the SWOT orbit shapefiles to find specific orbits. You can also use the .kmz orbit files provided by NASA to look at the tracks using Google Earth ([our group's example here](https://earth.google.com/earth/d/1a7fJPbcbpzafBJjMzASRo6DcGhQb9Sq_?usp=sharing)). 

   <img src="Figures/find_swaths.png" alt="" width="200">
   
1. [Download 1-day repeat swaths for the Kuroshio region](examples/002_Download_1-day_repeat_swaths_for_kuroshio_and_subset.ipynb). An example notebook for pulling SWOT data from the AVISO+ server over [sftp](https://en.wikipedia.org/wiki/SSH_File_Transfer_Protocol). This works, but sftp is rather slow — see the THREDDS example below for a faster alternative.

1. [Download swaths via the AVISO THREDDS server](examples/0021_Download_swaths_using_THREDDS.ipynb). A faster way to pull the same data using HTTP GET requests against the AVISO THREDDS catalog, which also supports parallel downloads. This is the recommended download path.

1. [Plot 1-day repeat swaths with bathymetry](examples/003_Plot_1-day_repeat_swaths_off_of_Kuroshio.ipynb). Once you are able to download the data plotting the actual swaths is fairly straightforward using `cartopy` and `matplotlib`. This notebook also gives an example of using some helper scripts to open and automatically subset the SWOT data (referred to as "data_loaders").

   <img src="Figures/plot_swaths_example.png" alt="" width="400">

1. [Calculate along-swath spectrum](examples/004_Calculate_the_spectrum_of_the_kuroshio_swaths.ipynb). Once we have a swath loaded we can go ahead and calculate the along-swath SSH spectrum to get a sense for SWOT's effective resolution and how the SWOT noise floor changes over time. I still need to add some plots here and get the notebook working smoothly, but the code is here if you would like to try playing around with it. 

1. [Regrid a swath section to a regular grid](examples/005_Regrid_Kuroshio.ipynb). Next, I've added some helper scripts from Scott Martin's NeurOST project to resample SWOT data to a regular lat-lon grid. These scripts will technically work on any xarray dataset with lat-lon coordinates.

   <img src="Figures/regridding_example.png" alt="" width="200">
