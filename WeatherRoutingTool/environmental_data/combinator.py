"""
Combine datasets of several sources into one dataset on a common grid.

The download provider writes the downloaded weather data as one file on the grid of a reference source. Keeping one
dataset per source instead might be implemented in the future.
"""
import logging

import xarray as xr

import WeatherRoutingTool.utils.formatting as form
from WeatherRoutingTool.utils.errors import WRTAPIError
from WeatherRoutingTool.utils.unit_conversion import check_dataset_spacetime_consistency

logger = logging.getLogger('WRT.environmental_data')


def combine_datasets(datasets: dict[str, xr.Dataset], reference: str) -> xr.Dataset:
    """
    Combine datasets on the grid of a reference dataset.

    All datasets are interpolated linearly to the time and space grid of the reference dataset and merged. They are
    expected as returned by the maridatadownloader: decoded, with the coordinates ``latitude`` and ``longitude``,
    longitudes in [-180, 180) and both sorted in ascending order.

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

    _log_consistency(datasets, reference)

    ref = datasets[reference]
    parts = [ds if name == reference else ds.interp_like(ref) for name, ds in datasets.items()]
    ds_combined = xr.merge(parts)
    logger.info(form.get_log_step('Weather data combined', 1))
    return ds_combined


def _log_consistency(datasets: dict[str, xr.Dataset], reference: str):
    """Log the resolutions and shifts of time, latitude and longitude of all datasets with respect to the reference."""
    ref = datasets[reference]
    for name, ds in datasets.items():
        if name == reference:
            continue
        for coord in ('time', 'latitude', 'longitude'):
            check_dataset_spacetime_consistency(ref, ds, coord, reference, name)
