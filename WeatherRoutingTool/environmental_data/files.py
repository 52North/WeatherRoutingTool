"""
Read and write files of environmental data of the WRT.

Data files keep the names and units of their source. The mapping to the canonical variables is stored next to the
data file (``<stem>.mapping.yaml``, see ``environmental_data/mapping.py``) and applied by ``open_environmental_file``,
so every module that reads such a file gets the same canonical data.
"""
import logging
from pathlib import Path
from typing import Iterable, Optional

import xarray as xr

from WeatherRoutingTool.environmental_data.catalogue import variable_catalogue
from WeatherRoutingTool.environmental_data.mapping import (SourceMapping, mapping_for_file, mapping_path_for_file,
                                                           write_mapping)
from WeatherRoutingTool.environmental_data.normaliser import normalise
from WeatherRoutingTool.utils.errors import WRTEnvironmentalDataError

logger = logging.getLogger('WRT.environmental_data')


def open_environmental_file(path, variables: Optional[Iterable[str]] = None,
                            mapping: Optional[SourceMapping] = None, lazy: bool = True) -> xr.Dataset:
    """
    Open a netCDF file of environmental data and convert it to canonical variables.

    By default, the data is read lazily (dask arrays with the chunks of the file), so the conversion to canonical
    variables does not load it. Use ``lazy=False`` if all data is needed in memory anyway: this avoids the overhead of
    dask.

    :param path: path of the netCDF file
    :type path: str or pathlib.Path
    :param variables: canonical names of the requested variables; if None, all variables of the mapping that are
        part of the file
    :type variables: iterable of str or None
    :param mapping: mapping of the file; if None, the mapping next to the file is used (see ``mapping_for_file``)
    :type mapping: SourceMapping or None
    :param lazy: if True, return dask arrays; otherwise the requested variables are loaded into memory
    :type lazy: bool
    :return: dataset with the canonical names, units and dimensions of the WRT variable catalogue
    :rtype: xarray.Dataset
    :raises WRTEnvironmentalDataError: if the file cannot be opened or the data cannot be converted
    """
    path = Path(path)
    if mapping is None:
        mapping = mapping_for_file(path)
    try:
        ds = xr.open_dataset(path, chunks={} if lazy else None)
    except (OSError, ValueError) as err:
        raise WRTEnvironmentalDataError(f"Cannot open '{path}': {err}")
    try:
        ds_canonical = normalise(ds, mapping, variable_catalogue(), variables)
    except WRTEnvironmentalDataError as err:
        raise WRTEnvironmentalDataError(f"'{path}': {err.detail}")
    if not lazy:
        ds_canonical = ds_canonical.load()
        ds.close()
    return ds_canonical


def write_environmental_file(ds: xr.Dataset, path, mapping: SourceMapping) -> Path:
    """
    Write a dataset with source names to a netCDF file and its mapping next to it.

    :param ds: dataset with source names
    :type ds: xarray.Dataset
    :param path: path of the netCDF file; an existing file is overwritten
    :type path: str or pathlib.Path
    :param mapping: mapping of the dataset
    :type mapping: SourceMapping
    :return: path of the netCDF file
    :rtype: pathlib.Path
    """
    path = Path(path)
    ds.to_netcdf(path)
    write_mapping(mapping, mapping_path_for_file(path))
    return path
