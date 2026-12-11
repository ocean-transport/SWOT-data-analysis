#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
This file contains routines for interpolating and regridding SWOT (Surface Water and Ocean Topography) and VIIRS 
(Visible Infrared Imaging Radiometer Suite, onboard the NOAA-20, -21, and -NPP satellites) swath data. 
It includes functions for coordinate transformations between geodetic latitude-longitude-altitude and 
local ENU (East-North-Up) coordinates. The code is adapted from the interp_utils package in Scott Martin's NeurOST 
project, with references to PyProj transformations and a Stack Overflow discussion on ENU conversions.

This code is pretty flexible and can be used for regridding any lat-lon spatial dataset, for example llc4320.

Author: Tatsu
Date: First version: 1.27.2025

Dependencies:
    numpy
    scipy
    pyproj
    xarray
"""

# Import necessary libraries
import numpy as np
import pyproj  # For geodetic coordinate transformations
import xarray as xr  # For handling multidimensional datasets
import scipy.spatial.transform  # For 3D rotation matrices
from scipy import stats # For binning the swath on a 2D domain
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator, RegularGridInterpolator
from datetime import date, timedelta  # For handling dates
import os  # For interacting with the operating system
import pandas as pd # Just using this to convert weird datetime values 

# Define pyproj transformer objects for coordinate transformations
# These objects handle transformations between geodetic coordinates (lat, lon, alt)
# and Earth-Centered-Earth-Fixed (ECEF) coordinates.
TRANSFORMER_LL2XYZ = pyproj.Transformer.from_crs(
    {"proj": 'latlong', "ellps": 'WGS84', "datum": 'WGS84'},  # Source CRS: Geodetic
    {"proj": 'geocent', "ellps": 'WGS84', "datum": 'WGS84'}   # Target CRS: ECEF
)

TRANSFORMER_XYZ2LL = pyproj.Transformer.from_crs(
    {"proj": 'geocent', "ellps": 'WGS84', "datum": 'WGS84'},  # Source CRS: ECEF
    {"proj": 'latlong', "ellps": 'WGS84', "datum": 'WGS84'}   # Target CRS: Geodetic
)


def _longitude_center(longitude):
    """Return a circular-mean longitude in degrees."""
    longitude = np.asarray(longitude, dtype=float)
    longitude = longitude[np.isfinite(longitude)]
    if longitude.size == 0:
        raise ValueError("Target longitudes contain no finite values.")
    longitude_radians = np.deg2rad(longitude)
    return np.rad2deg(
        np.arctan2(
            np.mean(np.sin(longitude_radians)),
            np.mean(np.cos(longitude_radians)),
        )
    )


def _wrap_longitude(longitude, center):
    """Wrap longitude into the interval centered on ``center``."""
    longitude = np.asarray(longitude, dtype=float)
    return (longitude - center + 180) % 360 - 180 + center


def _format_swot_output(values, swot_latitude, swot_longitude, source_data):
    """Attach SWOT dimensions and coordinates when the target is an xarray object."""
    if not isinstance(swot_latitude, xr.DataArray):
        return values
    if not isinstance(swot_longitude, xr.DataArray):
        raise TypeError(
            "swot_latitude and swot_longitude must both be xarray DataArrays "
            "or both be array-like."
        )
    if swot_latitude.dims != swot_longitude.dims:
        raise ValueError("SWOT latitude and longitude must have the same dimensions.")

    output = xr.DataArray(
        values,
        dims=swot_latitude.dims,
        coords=swot_latitude.coords,
        name=getattr(source_data, "name", None),
        attrs=getattr(source_data, "attrs", {}).copy(),
    )
    latitude_name = swot_latitude.name or "latitude"
    longitude_name = swot_longitude.name or "longitude"
    return output.assign_coords(
        {
            latitude_name: swot_latitude,
            longitude_name: swot_longitude,
        }
    )


def interpolate_to_swot(source_data, source_latitude, source_longitude,
                        swot_latitude, swot_longitude, method="linear",
                        fill_value=np.nan):
    """Interpolate an unstructured or curvilinear field to SWOT coordinates.

    Parameters
    ----------
    source_data, source_latitude, source_longitude : array-like
        Source values and their coordinates. All three inputs must have the
        same shape; two-dimensional curvilinear grids may be passed directly.
    swot_latitude, swot_longitude : array-like or xarray.DataArray
        Two-dimensional target SWOT coordinates. If these are DataArrays, the
        result preserves their dimensions and coordinates.
    method : {"linear", "nearest"}, optional
        Scattered-data interpolation method. Linear interpolation returns
        ``fill_value`` outside the source convex hull, whereas nearest-neighbor
        interpolation assigns the closest source value there.
    fill_value : float, optional
        Value used outside the convex hull by linear interpolation.

    Returns
    -------
    numpy.ndarray or xarray.DataArray
        Source data sampled at the SWOT coordinates.

    Notes
    -----
    Longitude is wrapped around the circular mean of the target swath so that
    source and target use a consistent convention near the antimeridian.
    Interpolation in longitude/latitude treats degrees as Cartesian distances;
    this is generally adequate for a small regional domain. For a large,
    high-latitude, or dateline-spanning domain, project both source and target
    coordinates to a suitable local CRS (for example the ENU transforms in
    this module) before interpolating.

    Delaunay triangulation can be expensive for a large source grid. Subset the
    source to the swath bounding box plus a small buffer first. When applying
    many fields on fixed coordinates, construct and reuse a triangulation or
    interpolator rather than calling this convenience function repeatedly.
    """
    method = method.lower()
    if method not in {"linear", "nearest"}:
        raise ValueError("method must be either 'linear' or 'nearest'.")

    source_values = np.asarray(source_data)
    source_latitude_values = np.asarray(source_latitude, dtype=float)
    source_longitude_values = np.asarray(source_longitude, dtype=float)
    target_latitude = np.asarray(swot_latitude, dtype=float)
    target_longitude = np.asarray(swot_longitude, dtype=float)

    if not (
        source_values.shape
        == source_latitude_values.shape
        == source_longitude_values.shape
    ):
        raise ValueError(
            "source_data, source_latitude, and source_longitude must have "
            "the same shape."
        )
    if target_latitude.shape != target_longitude.shape:
        raise ValueError("SWOT latitude and longitude must have the same shape.")

    longitude_center = _longitude_center(target_longitude)
    source_longitude_values = _wrap_longitude(
        source_longitude_values, longitude_center
    )
    target_longitude = _wrap_longitude(target_longitude, longitude_center)

    source_valid = (
        np.isfinite(source_values)
        & np.isfinite(source_latitude_values)
        & np.isfinite(source_longitude_values)
    )
    if not np.any(source_valid):
        raise ValueError("Source data contain no finite coordinate/value triplets.")

    points = np.column_stack(
        (
            source_longitude_values[source_valid],
            source_latitude_values[source_valid],
        )
    )
    if method == "linear":
        interpolator = LinearNDInterpolator(
            points, source_values[source_valid], fill_value=fill_value
        )
    else:
        interpolator = NearestNDInterpolator(points, source_values[source_valid])

    result = np.full(target_latitude.shape, fill_value, dtype=float)
    target_valid = np.isfinite(target_latitude) & np.isfinite(target_longitude)
    result[target_valid] = interpolator(
        target_longitude[target_valid], target_latitude[target_valid]
    )
    return _format_swot_output(
        result, swot_latitude, swot_longitude, source_data
    )


def interpolate_regular_grid_to_swot(source_data, source_latitude,
                                     source_longitude, swot_latitude,
                                     swot_longitude, method="linear",
                                     fill_value=np.nan):
    """Interpolate a field on 1-D latitude/longitude axes to a SWOT swath.

    Parameters
    ----------
    source_data : array-like
        Two-dimensional values ordered as ``(latitude, longitude)``.
    source_latitude, source_longitude : one-dimensional array-like
        Rectilinear source-grid axes. Ascending and descending axes are both
        accepted and sorted internally.
    swot_latitude, swot_longitude : array-like or xarray.DataArray
        Two-dimensional target SWOT coordinates. If these are DataArrays, the
        result preserves their dimensions and coordinates.
    method : {"linear", "nearest"}, optional
        Regular-grid interpolation method.
    fill_value : float or None, optional
        Value assigned outside the source grid. Pass ``None`` to extrapolate.

    Returns
    -------
    numpy.ndarray or xarray.DataArray
        Source data sampled at the SWOT coordinates.

    Notes
    -----
    This path avoids the Delaunay-triangulation cost of treating a rectilinear
    grid as unstructured data. Longitude is wrapped around the circular mean of
    the target swath and then sorted with the source data. Cyclic source axes
    that include the same longitude twice (for example both -180 and 180) must
    have one duplicate endpoint removed before calling this function.

    As with ``interpolate_to_swot``, interpolation in degrees is intended for
    regional use. Use a projected coordinate system when planar distances in
    latitude/longitude would be a poor approximation.
    """
    method = method.lower()
    if method not in {"linear", "nearest"}:
        raise ValueError("method must be either 'linear' or 'nearest'.")

    source_values = np.asarray(source_data)
    latitude_axis = np.asarray(source_latitude, dtype=float)
    longitude_axis = np.asarray(source_longitude, dtype=float)
    target_latitude = np.asarray(swot_latitude, dtype=float)
    target_longitude = np.asarray(swot_longitude, dtype=float)

    if latitude_axis.ndim != 1 or longitude_axis.ndim != 1:
        raise ValueError("Source latitude and longitude axes must be one-dimensional.")
    if source_values.shape != (latitude_axis.size, longitude_axis.size):
        raise ValueError(
            "source_data must have shape (source_latitude.size, "
            "source_longitude.size)."
        )
    if target_latitude.shape != target_longitude.shape:
        raise ValueError("SWOT latitude and longitude must have the same shape.")
    if not (
        np.all(np.isfinite(latitude_axis))
        and np.all(np.isfinite(longitude_axis))
    ):
        raise ValueError("Source grid axes must contain only finite values.")

    longitude_center = _longitude_center(target_longitude)
    longitude_axis = _wrap_longitude(longitude_axis, longitude_center)
    target_longitude = _wrap_longitude(target_longitude, longitude_center)

    latitude_order = np.argsort(latitude_axis)
    longitude_order = np.argsort(longitude_axis)
    latitude_axis = latitude_axis[latitude_order]
    longitude_axis = longitude_axis[longitude_order]
    source_values = source_values[np.ix_(latitude_order, longitude_order)]

    if np.any(np.diff(latitude_axis) <= 0) or np.any(np.diff(longitude_axis) <= 0):
        raise ValueError(
            "Source grid axes must contain unique coordinate values after "
            "longitude wrapping."
        )

    interpolator = RegularGridInterpolator(
        (latitude_axis, longitude_axis),
        source_values,
        method=method,
        bounds_error=False,
        fill_value=fill_value,
    )
    result = np.full(target_latitude.shape, fill_value, dtype=float)
    target_valid = np.isfinite(target_latitude) & np.isfinite(target_longitude)
    query_points = np.column_stack(
        (target_latitude[target_valid], target_longitude[target_valid])
    )
    result[target_valid] = interpolator(query_points)
    return _format_swot_output(
        result, swot_latitude, swot_longitude, source_data
    )


# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# ENU to lat/lon transformation
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
def xyz2ll(x, y, z, lat_org, lon_org, alt_org, transformer1=TRANSFORMER_LL2XYZ, transformer2=TRANSFORMER_XYZ2LL):
    """
    Converts local ENU (East-North-Up) coordinates back to geodetic latitude and longitude.

    Parameters
    ----------
    x, y, z : ndarray
        Arrays representing ENU coordinates relative to the origin.
    lat_org, lon_org, alt_org : float
        Geodetic coordinates (latitude, longitude, altitude) of the ENU origin.
    transformer1 : pyproj.Transformer, optional
        Transformer for geodetic to ECEF conversion (default: TRANSFORMER_LL2XYZ).
    transformer2 : pyproj.Transformer, optional
        Transformer for ECEF to geodetic conversion (default: TRANSFORMER_XYZ2LL).

    Returns
    -------
    lat, lon : ndarray
        Arrays of geodetic latitude and longitude corresponding to the input ENU coordinates.
    """

    # Convert the ENU origin's geodetic coordinates to ECEF coordinates (https://en.wikipedia.org/wiki/Earth-centered,_Earth-fixed_coordinate_system)
    # The origin is the reference point for the local tangent plane.
    x_org, y_org, z_org = transformer1.transform(lon_org, lat_org, alt_org, radians=False)
    ecef_org = np.array([[x_org, y_org, z_org]]).T

    # Create a rotation matrix to transform between ECEF and ENU coordinates (https://gssc.esa.int/navipedia/index.php/Transformations_between_ECEF_and_ENU_coordinates)
    # This involves two rotations:
    # 1. Rotating about the X-axis to account for the latitude.
    rot1 = scipy.spatial.transform.Rotation.from_euler('x', -(90 - lat_org), degrees=True).as_matrix()
    # 2. Rotating about the Z-axis to account for the longitude.
    rot3 = scipy.spatial.transform.Rotation.from_euler('z', -(90 + lon_org), degrees=True).as_matrix()
    # Combine the rotations into a single transformation matrix.
    rotMatrix = rot1.dot(rot3)

    # Transform ENU coordinates to ECEF by applying the inverse rotation matrix.
    ecefDelta = rotMatrix.T.dot(np.stack([x, y, np.zeros_like(x)], axis=-1).T)
    # Add the ECEF origin offset to obtain the absolute ECEF coordinates.
    ecef = ecefDelta + ecef_org

    # Convert ECEF coordinates back to geodetic latitude, longitude, and altitude.
    lon, lat, alt = transformer2.transform(ecef[0, :], ecef[1, :], ecef[2, :], radians=False)

    # only return lat, lon since we're interested in points on Earth. 
    # N.B. this amounts to doing an inverse stereographic projection from ENU to lat, lon so shouldn't be used to directly back calculate lat, lon from tangent plane coords
    # this is instead achieved by binning the data's lat/long variables onto the grid in the same way as is done for the variable of interest
    return lat, lon



# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# Lat/lon to ENU transformation
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
def ll2xyz(lat, lon, alt, lat_org, lon_org, alt_org, transformer=TRANSFORMER_LL2XYZ):
    """
    Converts geodetic latitude, longitude, and altitude to local ENU (East-North-Up) coordinates.

    Parameters
    ----------
    lat, lon, alt : ndarray
        Arrays representing geodetic coordinates of the points to be transformed.
    lat_org, lon_org, alt_org : float
        Geodetic coordinates of the ENU origin.
    transformer : pyproj.Transformer, optional
        Transformer for geodetic to ECEF conversion (default: TRANSFORMER_LL2XYZ).

    Returns
    -------
    X, Y, Z : ndarray
        Arrays representing the ENU coordinates relative to the origin.
    """

    # Convert geodetic coordinates to ECEF  (https://en.wikipedia.org/wiki/Earth-centered,_Earth-fixed_coordinate_system)
    x, y, z = transformer.transform(lon, lat, np.zeros_like(lon), radians=False)
    # Convert the ENU origin's geodetic coordinates to ECEF.
    x_org, y_org, z_org = transformer.transform(lon_org, lat_org, alt_org, radians=False)

    # Compute the vector from the origin to the points in ECEF coordinates.
    vec = np.array([[x - x_org, y - y_org, z - z_org]]).T

    # Create a rotation matrix to transform from ECEF to ENU (https://gssc.esa.int/navipedia/index.php/Transformations_between_ECEF_and_ENU_coordinates)
    rot1 = scipy.spatial.transform.Rotation.from_euler('x', -(90 - lat_org), degrees=True).as_matrix()
    rot3 = scipy.spatial.transform.Rotation.from_euler('z', -(90 + lon_org), degrees=True).as_matrix()
    rotMatrix = rot1.dot(rot3)

    # Apply the rotation matrix to convert ECEF vectors to ENU coordinates.
    enu = rotMatrix.dot(vec).T

    # Extract the X (East), Y (North), and Z (Up) components of the ENU coordinates.
    X, Y, Z = enu[0, :, 0], enu[0, :, 1], enu[0, :, 2]

    return X, Y, Z



# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# General gridding function
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
def grid_field_enu(x, y, ssh, n, L_x, L_y, statistic="mean"):
    """
    Interpolates a field onto a 2D grid in the ENU tangent plane using a statistical binning approach.
    Source: NeurOST (Scott Martin, UW)

    Parameters
    ----------
    x, y : ndarray
        Arrays representing the ENU coordinates of the data points. These are the horizontal axes
        (East and North) in the tangent plane.
    ssh : ndarray
        The input field to be gridded (e.g., sea surface height anomalies).
    n : int
        The number of bins along each axis of the output grid.
    L_x, L_y : float
        The extents (in meters) of the gridded region along the x (East) and y (North) axes.
    statistic : str
        Optional, binning method (see https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binned_statistic_2d.html)

    Returns
    -------
    gridded_data : ndarray
        A 2D array representing the gridded field, where each grid cell contains the mean value of
        the input field (`ssh`) for all data points within that cell.
        If no data points fall into a given cell, the value in that cell will be NaN.
    """
    # Use scipy's binned_statistic_2d to calculate the mean of `ssh` within 2D grid bins.
    # - `statistic = 'mean'` computes the average value in each bin.
    # - `bins = n` specifies the number of bins along each axis.
    # - `range=[[-L_x/2, L_x/2], [-L_y/2, L_y/2]]` defines the spatial extent of the grid.

    # Set NaN values to a negative number..
    #ssh[np.isnan(ssh)] = -20000
    
    gridded_data = np.rot90(
        stats.binned_statistic_2d(
            x, y, ssh,
            statistic=statistic,
            bins=n,
            range=[[-L_x / 2, L_x / 2], [-L_y / 2, L_y / 2]]
        )[0], k=-1
    )

    # Data comes out flipped for some reason
    gridded_data = np.flip(gridded_data,axis=1)
    
    # Rotate the resulting 2D array by 90 degrees to align the output with expected orientation.
    # This is often needed because binned_statistic_2d may produce an output with an inverted
    # or transposed axis order.

    return gridded_data
    

# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# Wrapper for resampling lat/lon fields to a gridded ENU projection
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
def grid_everything(swath_data, lat0, lon0, n=256, L_x=256e3, L_y=256e3, trim_edges=False):
    """
    Interpolates swath data onto a regular grid using an ENU projection.
    Thanks ChatGPT for writing the comments :,) 

    Parameters
    ----------
    swath_data : xarray.Dataset or xarray.DataArray
        The input data to be interpolated. If it is an xarray.Dataset, all variables
        will be gridded. If it is an xarray.DataArray, only the single variable will be gridded.
        Must include 'latitude' and 'longitude' coordinates, either as 1D or 2D fields.
    lat0 : float
        The latitude to use as the origin for the ENU projection.
    lon0 : float
        The longitude to use as the origin for the ENU projection.
    n : int, optional
        The number of bins in the output grid along each dimension (default: 256).
    L_x : float, optional
        The longitudinal range (extent) of the output grid in meters (default: 256,000 m).
    L_y : float, optional
        The latitudinal range (extent) of the output grid in meters (default: 256,000 m).
    trim_edges: boolean, optional
        Flag to trim the edges of the dataset to grid. You may need to do this for some 
        of the SST data where the edge coordinates sometimes contain NaNs.

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        A gridded version of the input data:
        - If the input is a Dataset, returns a Dataset with all variables gridded.
        - If the input is a DataArray, returns a DataArray for the single variable.
        The output includes associated latitude, longitude, ENU X, and ENU Y coordinates.
    """

    if any(size == 0 for size in swath_data.sizes.values()):
        print(f"Dataset is empty after initial subsetting! Check that {swath_data} is close to lat {lat0} and lon {lon0}")
        return
    # Add timestamp, if present
    time = np.nan
    if "time" in swath_data:
        try:
            time = pd.to_datetime(swath_data.time.mean().values, unit='s')
            swath_data = swath_data.drop_vars("time")
        except:
            print(f"Found time variable in dataset but cannot parse")
            print(f"Found {swath_data.time}")
            swath_data = swath_data.drop_vars("time")
    if "lat" in swath_data.dims:
        swath_data = swath_data.rename({"lat":"latitude"})
    if "lon" in swath_data.dims:
        swath_data = swath_data.rename({"lon":"longitude"})
    if trim_edges:
        # Trim edges of the field. I needed to add this to account for
        # some poorly gridded AVHRRF data.
        # NOTE I'M ASSUMING THE DIM NAMES ARE nj AND ni. NEED TO FIX THIS!
        swath_data = swath_data.isel(nj=slice(1,-1),ni=slice(1,-1))
    # Extract latitude and longitude from the input dataset or data array. 
    # Shift origin to Greenwhich to avoid dateline issues
    if (swath_data.latitude.ndim < 2) or (swath_data.longitude.ndim < 2):
        # Check if the lat-lon coordinates are gridded. If not (i.e. the fields are on 
        # a regular grid) just broadcast them here.
        lats, lons = xr.broadcast(swath_data.latitude, swath_data.longitude)
        lats = lats.values.flatten()
        lons = (lons.values.flatten() % 360 + 180) % 360 - 180
    else:
        lats = swath_data.latitude.values.flatten()
        lons = (swath_data.longitude.values.flatten() % 360 + 180) % 360 - 180
        
    # Project latitude and longitude coordinates onto an ENU coordinate system
    x, y, z = ll2xyz(lats, lons, 0, lat0, lon0, 0)
    # Generate regular cartesian points for grid coordinates
    x_c, y_c = np.linspace(-L_x / 2, L_x / 2, n), np.linspace(-L_y / 2, L_y / 2, n)
    # Generate gridded lat/lon coordinates for the ENU tangent plane
    xx_c, yy_c = np.meshgrid(x_c, y_c)
    lat_c, lon_c = xyz2ll(xx_c.flatten(), yy_c.flatten(), 0, lat0, lon0, 0)
    # reshape
    lat_c, lon_c = np.reshape(lat_c,yy_c.shape), np.reshape(lon_c,xx_c.shape)

    # Check if the input is a Dataset or a DataArray
    # If the input is a Dataset, grid each variable
    if isinstance(swath_data, xr.Dataset):
        # Initialize a dictionary to hold gridded variables
        gridded_vars = {}
        # Process each variable in the Dataset
        for var_name, data_array in swath_data.data_vars.items():
            # Grid the variable, assuming it's a 2D field!
            if var_name == "quality_level":
                # This is a small substep to filter for quality level. Sort of a difficult quantity to
                # choose since we want all of the data we can get... Leaving as "min" for now to
                # flag pixels that are contaminated.
                gridded_data = grid_field_enu(x, y, data_array.values.flatten(), n, L_x, L_y,"min")
            else:
                gridded_data = grid_field_enu(x, y, data_array.values.flatten(), n, L_x, L_y)
            gridded_vars[var_name] = (["y", "x"], gridded_data)
            # May want to revisit the xyz-latlon gridding..
        # Return a gridded xarray.Dataset
        return xr.Dataset(
            data_vars=gridded_vars,
            coords=dict(
                latitude=(["y", "x"], lat_c),
                longitude=(["y", "x"], lon_c),
                x=(["x"], x_c),
                y=(["y"], y_c),
                time=time,
            ),
        )
    # Elif the input is a Dataarray, grid the field
    elif isinstance(swath_data, xr.DataArray):
        # Interpolate the single data variable
        gridded_data = grid_field_enu(x, y, swath_data.values.flatten(), n, L_x, L_y)
        # May want to revisit the xyz-latlon gridding..
        # lat_gridded = grid_field_enu(x, y, lats, n, L_x, L_y)
        # lon_gridded = grid_field_enu(x, y, lons, n, L_x, L_y)
        # Return a gridded xarray.DataArray
        return xr.DataArray(
            data=gridded_data,
            dims=["y", "x"],
            coords=dict(
                latitude=(["y", "x"], lat_c),
                longitude=(["y", "x"], lon_c),
                x=(["x"], x_c),
                y=(["y"], y_c),
                time=time,
            ),
        )
    else:
        raise TypeError("Input must be an xarray.Dataset or xarray.DataArray")

    return



# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# Extra helper functions from NeursOST
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
def normalise_ssh(ssh, mean_ssh, std_ssh):    
    return (ssh-mean_ssh)/std_ssh


def rescale_x(x, L_x, n):
    return (x + 0.5*L_x)*(n - 1)/L_x


def rescale_y(y, L_y, n): 
    return (-y + 0.5*L_y)*(n - 1)/L_y




    
