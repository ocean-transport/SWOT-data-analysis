import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import interp_utils


def _swath():
    lat = np.linspace(39, 41, 200)
    lon = np.linspace(-61.5, -58.5, 300)
    lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
    quality = np.full(lat2.shape, 5.0)
    quality[::4, ::4] = 1.0
    return xr.Dataset(
        {"quality_level": (("nj", "ni"), quality), "lon_field": (("nj", "ni"), lon2)},
        coords={"latitude": (("nj", "ni"), lat2), "longitude": (("nj", "ni"), lon2)},
    )


def test_quality_level_uses_min():
    g = interp_utils.grid_everything(_swath(), 40.0, -60.0, n=16, L_x=128e3, L_y=64e3)
    assert g.quality_level.min().item() == 1.0


def test_x_runs_east():
    g = interp_utils.grid_everything(_swath(), 40.0, -60.0, n=16, L_x=128e3, L_y=64e3)
    assert np.all(np.diff(g.lon_field.isel(y=8).values) > 0)
    assert np.ptp(g.lon_field.isel(x=8).values) < 0.01
    assert np.all(np.diff(g.longitude.isel(y=8).values) > 0)
