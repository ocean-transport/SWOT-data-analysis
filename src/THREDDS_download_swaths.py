#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
This file contains scripts for downloading SWOT data from the CNES AVISO
THREDDS Data Server. In addition to the listed Python dependencies, you will
need to include your own AVISO+ credentials to retrieve SWOT data from AVISO:
https://www.aviso.altimetry.fr/en/my-aviso-plus.html.

Functions:
1. list_nc_files_from_thredds_catalog: list the .nc files available under a
   THREDDS catalog URL by parsing the catalog XML.
2. download_nc_file: download a single .nc file from the THREDDS server via an
   HTTP GET request.
3. find_swaths: find the passes whose swaths intersect a given lat-lon bounding
   box using the orbit shapefile.
4. run_download: download the requested passes/cycles into a local directory.

Author: Jinbo Wang (First version), Tatsu
Date: First version: 11.15.2024

Dependencies:
    - numpy
    - xarray
    - paramiko
    - geopandas
    - shapely
    - tqdm 
    - xml
"""

import os
import argparse
import requests
import xml.etree.ElementTree as ET # For parsing the THREDDS 
import tqdm
import xarray as xr
import geopandas as gpd  # For working with geospatial data
import shapely.geometry as geometry  # For defining bounding boxes and geometry
import warnings
warnings.simplefilter("default")
import sys
sys.path.append('../../SWOT-data-analysis/src')
import download_swaths
import swot_utils

# ─────────────────────────────────────────────
# XML Catalog Parsing
# ─────────────────────────────────────────────
def list_nc_files_from_thredds_catalog(catalog_url, ssh_kwargs):
    """Return list of .nc filenames from a THREDDS catalog URL."""
    response = requests.get(catalog_url, auth=(ssh_kwargs["username"], ssh_kwargs["password"]))
    response.raise_for_status()

    ns = {'ns': 'http://www.unidata.ucar.edu/namespaces/thredds/InvCatalog/v1.0'}
    root = ET.fromstring(response.content)

    datasets = root.findall('.//ns:dataset', namespaces=ns)
    return [ds.attrib['name'] for ds in datasets if 'name' in ds.attrib and ds.attrib['name'].endswith('.nc')]


# ─────────────────────────────────────────────
# File Downloader with Progress Bar
# ─────────────────────────────────────────────
def download_nc_file(download_url, save_path, ssh_kwargs, variables=[], clean=False, subset=False, lon_lims=None, lat_lims=None, pull_vars=False, **kwargs):
    """Download a .nc file from THREDDS fileServer with a progress bar, if not already downloaded."""
    os.makedirs(save_path, exist_ok=True)
    local_filename = os.path.join(save_path, os.path.basename(download_url))
    skip_download = False
    if os.path.exists(local_filename):
        print(f"✔ File already exists under: {local_filename}")
        skip_download = True
        try:
            ds = xr.open_dataset(local_filename)
            ds.close()
        except Exception as e:
            if not clean:
                print(f"WARNING {local_filename} is possibley corrupted. Set clean=True to automatically redownload")
                skip_download = True
            else:
                print(f"{local_filename} is possibley corrupted. Deleting local data...")
                os.remove(local_filename)
                skip_download = False
    if skip_download:
        print("Skipping download...")
        return local_filename
    print("Attempting download...")
    
    with requests.get(download_url, stream=True, auth=(ssh_kwargs["username"], ssh_kwargs["password"])) as r:
        r.raise_for_status()
        total_size = int(r.headers.get('content-length', 0))
        chunk_size = 512 * 1024  # 512 KB

        with open(local_filename, 'wb') as f, tqdm.tqdm(
            total=total_size, unit='B', unit_scale=True, desc=os.path.basename(local_filename)
        ) as pbar:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

    if len(variables) > 0 or pull_vars or subset:
        raw_swath = xr.open_dataset(local_filename)
        if pull_vars or subset:
            print(f"Pulling {variables} from swath...")
            swot_variables = []
            for var in variables:
                if not var in list(raw_swath.keys()):
                    print(f"Could not find variable {var} in swot variales {list(raw_swath.keys())}")
                else:
                    swot_variables.append(var)
            if len(swot_variables) == 0:
                print(f"No variables {variables} found in swot dataset, pulling all variables")
            raw_swath = raw_swath[swot_variables]
        if subset and lat_lims is not None:
            print(f"Subsetting swath in lon_bounds={lon_lims}, lat_bounds={lat_lims}, where Nonetype = no subsetting")
            subset_result = swot_utils.subset(raw_swath, lon_bounds=lon_lims, lat_bounds=lat_lims)
            if subset_result is not None:
                raw_swath = subset_result
            else:
                print(f"WARNING: subsetting returned None, saving full swath instead")
        raw_swath = raw_swath.load()
        raw_swath.close()
        os.remove(local_filename)
        raw_swath.to_netcdf(local_filename)
    return local_filename


# ─────────────────────────────────────────────
# Find swaths within a specified lat-lon range
# ─────────────────────────────────────────────
def find_swaths(sw_corner, ne_corner, path_to_sph_file="./orbit_data/sph_science_swath.zip"):
    """
    Finds SWOT passes that intersect a given geographical bounding box.
    - Uses GeoPandas to load the shapefile and filter passes based on intersection with the bounding box.
    - The bounding box is extended by 0.2° to account for potential nadir data overlaps.
    """
    try:
        # Load the SWOT shapefile containing orbital data
        gdf_karin = gpd.read_file(path_to_sph_file)
    except:
        print("Error: Ensure the shapefile exists in the correct directory.")
        return []
    # Define the bounding box as a Shapely geometry
    bbox = geometry.box(sw_corner[0], sw_corner[1], ne_corner[0], ne_corner[1])
    # Extend the bounding box by 0.2° for better coverage
    extended_bbox = geometry.box(
        bbox.bounds[0] - 0.2, bbox.bounds[1] - 0.2,
        bbox.bounds[2] + 0.2, bbox.bounds[3] + 0.2
    )
    # Filter the GeoDataFrame for passes that intersect the bounding box
    overlapping_segments = gdf_karin[gdf_karin.intersects(extended_bbox)]
    # Extract pass IDs and format them as 3-digit strings with leading zeros
    pass_IDs_list = []
    for foo in overlapping_segments["ID_PASS"].values:
        pass_IDs_list.append(str(foo).zfill(3))
    return pass_IDs_list



# ─────────────────────────────────────────────
# Main Logic to Download SWOT .nc Files
# ─────────────────────────────────────────────
def run_download(pass_IDs_list, 
                 cycles, 
                 remote_path, 
                 save_path, 
                 ssh_kwargs,
                 variables=[], 
                 do_find_swaths=False, 
                 sw_corner=[-180,-90],
                 ne_corner=[180,90], 
                 orbit_file_path="../../orbit_files",
                 clean=False, 
                 subset=False,
                 **kwargs):
    """
    Download SWOT .nc files from THREDDS that intersect with a region
    and match given cycles.
    """
    lon_lims, lat_lims = None, None
    if subset:
        if sw_corner[1] is not None and ne_corner[1] is not None:
            lat_lims = [sw_corner[1], ne_corner[1]]
        if sw_corner[0] is not None and ne_corner[0] is not None:
            lon_lims = [sw_corner[0], ne_corner[0]]
    # Specify the remote and catalog paths.
    # Add some logic in case people speciify the entire remote path..
    if "https://tds-odatis.aviso.altimetry.fr/" in remote_path:
        remote_path = "dataset"+remote_path.split("dataset")[1]
    if "catalog.html" in remote_path:
        remote_path = remote_path.split("catalog.html")[0]
    remote_catalog_path = f"https://tds-odatis.aviso.altimetry.fr/thredds/catalog/{remote_path}"
    remote_fileserver_path = f"https://tds-odatis.aviso.altimetry.fr/thredds/fileServer/{remote_path}"
    # Get the data product you are accessing. This should be the last string in the URL
    product = remote_path.split("/")[-1]
    print(f"product {product}")
    if product not in ["Basic","Expert","Unsmoothed","WindWave"]:
        warnings.warn(f"Can't find {product} in expected products ['Basic','Expert','Unsmoothed','WindWave']. \
                        Check that the data product exists at {remote_catalog_path}.",UserWarning)

    # Look for swaths if you want to..
    if do_find_swaths:
        # Split the cycles into science (<472) and calval (>=472)
        science_cycles = [c for c in sorted(cycles) if int(c) < 472]
        calval_cycles = [c for c in sorted(cycles) if int(c) >= 472]
        print(f"science_cycles: {science_cycles}, calval_cycles: {calval_cycles}")
        
        # Get Pass IDs for Science cycles
        pass_IDs_list = []
        if len(science_cycles) > 0:
            pass_IDs_list = find_swaths(sw_corner, ne_corner, path_to_sph_file=f"{orbit_file_path}/sph_science_nadir.zip")
        science_cycle_n = len(pass_IDs_list)
        print(f"Found {science_cycle_n} passes for the science phase.")
        # Get Pass IDs for CalVal cycles
        if len(calval_cycles) > 0:
            calval_ids = find_swaths(sw_corner, ne_corner, path_to_sph_file=f"{orbit_file_path}/shp_calval_nadir.zip")
            # Only add calval IDs that aren't already in the list
            for pid in calval_ids:
                if pid not in pass_IDs_list:
                    pass_IDs_list.append(pid)
        print(f"Found {len(pass_IDs_list)-science_cycle_n} additional passes for the calval phase")

    print(f"Looking for swaths with PIDS {pass_IDs_list} in cycles {cycles}")

    # Loop through cycles
    for cycle in cycles:
        cycle_str = str(cycle).zfill(3)
        catalog_url = f"{remote_catalog_path}/cycle_{cycle_str}/catalog.xml"
        print(f"Fetching catalog for {product} cycle {cycle_str}...")
        try:
            nc_files = list_nc_files_from_thredds_catalog(catalog_url, ssh_kwargs)
        except Exception as e:
            print(f"Failed to fetch or parse catalog for {product} cycle {cycle_str}: {e}")
            continue
        for pass_id in pass_IDs_list:
            for nc_file in nc_files:
                if pass_id in nc_file.split(f"{product}_{cycle_str}_")[1].split("_")[0]:
                    print(f"Found PID {pass_id} in {nc_file}")
                    #print("ncfile split [0]: ", nc_file.split(f"{product}_{cycle_str}_")[1].split("_")[0])
                    #print("ncfile split [1]: ", nc_file.split(f"{product}_{cycle_str}_")[1].split("_")[1])
                    download_url = f"{remote_fileserver_path}/cycle_{cycle_str}/{nc_file}"
                    print("save_path outer",save_path)
                    save_path_ncfile = os.path.join(save_path, f"cycle_{cycle_str}")
                    try:
                        download_nc_file(download_url, 
                                         save_path_ncfile, 
                                         ssh_kwargs,
                                         variables=variables, 
                                         clean=clean, 
                                         subset=subset, 
                                         lon_lims=lon_lims, 
                                         lat_lims=lat_lims)
                    except Exception as e:
                        print(f"Failed to download {download_url}: {e}")    



# ─────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download SWOT .nc files for a given region and cycles.")
    
    parser.add_argument("--sw_corner", nargs=2, type=float, required=True, help="Southwest corner (lon lat)")
    parser.add_argument("--ne_corner", nargs=2, type=float, required=True, help="Northeast corner (lon lat)")
    parser.add_argument("--cycles", nargs='+', type=int, required=True, help="Cycle number to download")

    # Specify remote path to access data and local path to save data
    parser.add_argument("--remote_path", type=str, required=True, help="Path to access remote files. NOTE: this path needs to include \
                                                                                    both the overall version (e.x. 'dataset-l3-swot-karin-nadir-validated'), the  \
                                                                                    processing version (e.x. 'l3_lr_ssh'), and the base product version (e.x. \
                                                                                    'Unsmoothed'). You can look at the data products available by accessing the \
                                                                                    THREDDS catalog at https://tds-odatis.aviso.altimetry.fr/thredds/catalog/ " )
    parser.add_argument("--save_path", type=str, required=True, help="Path to save downloaded files.")

    # Optional arguments
    parser.add_argument("--orbit_file_path", type=str, required=False, default="../orbit_data", help="Path to sph orbit files. Default is ../orbit_data/ directory")    
    parser.add_argument("--username", type=str, required=False, default="tdmonkman@uchicago.edu", help="AVISO+ username")
    parser.add_argument("--password", type=str, required=False, default="2prSvl", help="AVISO+ password")
    
    args = parser.parse_args()
    
    ssh_kwargs = {"username":args.username,"password":args.password}
    cycles = [f"{int(c):03}" for c in args.cycles]
    run_download(pass_IDs_list=[], 
                 cycles=cycles, 
                 remote_path=args.remote_path, 
                 save_path=args.save_path, 
                 ssh_kwargs=ssh_kwargs,
                 do_find_swaths=True,
                 sw_corner=args.sw_corner, 
                 ne_corner=args.ne_corner,
                 orbit_file_path=args.orbit_file_path)


