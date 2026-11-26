"""
Loading of the daily SST products and the ERSSTv6 offset.

Every product is returned in the same form: SST in degC with dimensions
(time, lat, lon), latitudes ascending from 60S to 60N, longitudes 0-360,
and a `noleap_doy` coordinate (365-day calendar) along time.
"""

import glob

import xarray as xr

import config
from mhw_utils import noleap_dayofyear

# Whole time series in each chunk (needed for the percentile calculation)
CHUNKS = {"time": -1, "lat": 60, "lon": 80}


def load_sst(product, chunks=CHUNKS):
    """Daily SST (degC) of one product for the analysis period and domain."""
    info = config.PRODUCT_INFO[product]

    files = sorted(f for pattern in info["files"] for f in glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files found for {product}: {info['files']}")

    ds = xr.open_mfdataset(files, combine="by_coords", parallel=True, engine="h5netcdf",
                           coords="minimal", compat="override")
    sst = ds[info["variable"]].rename(info["rename"])

    # Drop ensemble/experiment coordinates that some products (ERA5) carry
    sst = sst.drop_vars([c for c in ["number", "expver"] if c in sst.coords])
    sst = sst.squeeze(drop=True)

    first_year = max(info["first_year"], config.START_YEAR)
    sst = (sst.sortby("lat")
              .sel(lat=slice(config.LAT_MIN, config.LAT_MAX),
                   time=slice(f"{first_year}-01-01", f"{config.END_YEAR}-12-31")))

    # Longitudes 0-360, the same convention for every product
    sst = sst.assign_coords(lon=sst.lon % 360).sortby("lon")

    if info["kelvin"]:
        sst = sst - 273.15
    sst = sst.rename("sst")
    sst.attrs = {"units": "degC", "product": product}

    if chunks is not None:
        sst = sst.chunk(chunks)
    return sst.assign_coords(noleap_doy=("time", noleap_dayofyear(sst.time.to_index())))


def offset_on_grid(target):
    """
    ERSSTv6 preindustrial offset (notebook 01) interpolated bilinearly onto
    the grid of `target`. One column is added on each side (wrapping in
    longitude) so the interpolation also works across 0E.
    """
    offset = xr.open_dataarray(config.OFFSET_FILE)
    offset = offset.assign_coords(lon=offset.lon % 360).sortby("lon").sortby("lat")
    cyclic = xr.concat([
        offset.isel(lon=[-1]).assign_coords(lon=offset.lon.values[-1:] - 360),
        offset,
        offset.isel(lon=[0]).assign_coords(lon=offset.lon.values[:1] + 360),
    ], dim="lon")
    return cyclic.interp(lat=target.lat, lon=target.lon)
