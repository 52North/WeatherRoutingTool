"""
Combine datasets of several sources into one dataset on a common grid.

The download provider writes the downloaded weather data as one file on the grid of a reference source. Keeping one
dataset per source instead might be implemented in the future.
"""
import logging

import numpy as np

import xarray as xr

import WeatherRoutingTool.utils.formatting as form
from WeatherRoutingTool.utils.errors import WRTAPIError, WRTEnvironmentalDataError
from WeatherRoutingTool.utils.unit_conversion import check_dataset_spacetime_consistency

logger = logging.getLogger('WRT.environmental_data')


def combine_datasets(datasets: dict[str, xr.Dataset], reference: str) -> xr.Dataset:
    """
    Harmonise datasets and combine them on the grid of a reference dataset.

    All datasets are harmonised (``harmonise``), interpolated linearly to the time and space grid of the reference
    dataset and merged.

    :param datasets: datasets with the names of their source, keyed by source name
    :type datasets: dict[str, xarray.Dataset]
    :param reference: name of the dataset whose grid is used
    :type reference: str
    :return: combined data on the grid of the reference dataset
    :rtype: xarray.Dataset
    :raises WRTAPIError: if the reference dataset is missing
    """
    if reference not in datasets:
        raise WRTAPIError(f"Reference source '{reference}' is missing in the datasets to combine")

    datasets = {name: harmonise(ds) for name, ds in datasets.items()}
    _log_consistency(datasets, reference)

    ref = datasets[reference]
    parts = [ds if name == reference else ds.interp_like(ref) for name, ds in datasets.items()]
    ds_combined = xr.merge(parts)
    logger.info(form.get_log_step('Weather data combined', 1))
    return ds_combined


def harmonise(ds: xr.Dataset) -> xr.Dataset:
    """
    Bring the coordinates of a dataset to the conventions of the WRT, so that it can be interpolated to another grid.

    - coordinates are named ``latitude`` and ``longitude``
    - longitudes are in the range [-180, 180)
    - latitudes and longitudes are sorted in ascending order
    - ``scale_factor`` and ``add_offset`` are applied, if the data is still packed (the downloaders usually return
      decoded data, then this step does nothing)

    :param ds: dataset of one source
    :type ds: xarray.Dataset
    :return: harmonised dataset
    :rtype: xarray.Dataset
    :raises WRTEnvironmentalDataError: if packed integer data has no ``_FillValue`` or ``missing_value``, so its
        missing values cannot be recognised
    """
    rename = {old: new for old, new in (('lat', 'latitude'), ('lon', 'longitude')) if old in ds.coords}
    if rename:
        ds = ds.rename(rename)

    if (ds['longitude'] >= 180).any():
        ds = ds.assign_coords(longitude=((ds['longitude'] + 180) % 360) - 180)

    ds = ds.sortby(['latitude', 'longitude'])

    packed = [var for var in ds.data_vars if 'scale_factor' in ds[var].attrs or 'add_offset' in ds[var].attrs]
    if packed:
        _check_fill_value(ds, packed)
        ds = xr.decode_cf(ds)
    return ds


def _check_fill_value(ds: xr.Dataset, packed: list[str]):
    """
    Check that packed integer variables state their fill value.

    ``decode_cf`` turns the fill value into NaN before it applies ``scale_factor`` and ``add_offset``. Without
    ``_FillValue`` or ``missing_value``, the fill value would be scaled like a value (e.g. -32767 → -327.67) and could
    not be recognised as missing anymore. Float data needs no fill value, as NaN stays NaN.
    """
    missing_fill = [var for var in packed if np.issubdtype(ds[var].dtype, np.integer)
                    and '_FillValue' not in ds[var].attrs and 'missing_value' not in ds[var].attrs]
    if missing_fill:
        raise WRTEnvironmentalDataError(f"Packed variables {missing_fill} have no '_FillValue' or 'missing_value', so "
                                        "their missing values cannot be recognised")


def _log_consistency(datasets: dict[str, xr.Dataset], reference: str):
    """Log the resolutions and shifts of time, latitude and longitude of all datasets with respect to the reference."""
    ref = datasets[reference]
    for name, ds in datasets.items():
        if name == reference:
            continue
        for coord in ('time', 'latitude', 'longitude'):
            check_dataset_spacetime_consistency(ref, ds, coord, reference, name)
