"""
Normalise source datasets to the canonical variables of the variable catalogue.

``normalise`` applies a mapping (``environmental_data/mapping.py``) and the variable catalogue to a dataset once, when
the data is loaded. Afterwards the data has canonical names, the catalogue units and dimensions and the coordinate
conventions of the WRT, so no other module needs to know source names. All operations are lazy if the dataset is
backed by dask, so the data is not loaded into memory here.
"""
import logging
from typing import Iterable, Optional

import numpy as np
import xarray as xr
from astropy import units as u

from WeatherRoutingTool.environmental_data.catalogue import VariableSpec, variable_catalogue
from WeatherRoutingTool.environmental_data.mapping import SourceMapping, VariableMapping, parse_source_unit
from WeatherRoutingTool.utils.errors import WRTEnvironmentalDataError

logger = logging.getLogger('WRT.environmental_data')

#: Coordinate names that are renamed by default.
DEFAULT_COORD_RENAME = {'lat': 'latitude', 'lon': 'longitude'}

DTYPE = 'float32'


def normalise(ds: xr.Dataset, mapping: SourceMapping, variables: Optional[Iterable[str]] = None) -> xr.Dataset:
    """
    Convert a source dataset to canonical variables.

    The steps are:

    1. rename coordinates (``lat``/``lon`` and the renaming of the mapping);
    2. select the vertical level (or other dimensions) given by ``select``, which removes these dimensions;
    3. apply ``scale`` and ``offset`` and convert to the catalogue unit;
    4. apply the sign convention of vertical quantities (``positive``);
    5. normalise the coordinates: longitude in [-180, 180], ascending latitude and longitude, time as ``datetime64``;
    6. cast to float32;
    7. check names, dimensions and units against the catalogue.

    Source variables that are not part of the mapping are dropped. Missing values stay NaN.

    :param ds: dataset with source names
    :type ds: xarray.Dataset
    :param mapping: mapping of the source
    :type mapping: SourceMapping
    :param variables: canonical names of the requested variables. If None, all variables of the mapping that are
        part of the dataset are converted.
    :type variables: iterable of str or None
    :return: dataset with canonical names; every variable has the attributes ``units`` (catalogue unit),
        ``standard_name`` (canonical name) and ``source_name``
    :rtype: xarray.Dataset
    :raises WRTEnvironmentalDataError: if a requested variable is missing or a variable cannot be converted
    """
    catalogue = variable_catalogue()
    ds = _rename_coords(ds, mapping)

    if variables is not None:
        variables = list(variables)
        unknown = [name for name in variables if name not in catalogue]
        if unknown:
            raise WRTEnvironmentalDataError(f"Unknown canonical variables {unknown}")
        not_mapped = [name for name in variables if mapping.source_name(name) is None]
        if not_mapped:
            raise WRTEnvironmentalDataError(f"Variables {not_mapped} are not part of the mapping")
        selected = {mapping.source_name(name): mapping.variables[mapping.source_name(name)] for name in variables}
        missing = [f"{entry.to} ('{source_name}')" for source_name, entry in selected.items()
                   if source_name not in ds.data_vars]
        if missing:
            raise WRTEnvironmentalDataError(f"Variables {missing} are not part of the dataset")
    else:
        selected = {source_name: entry for source_name, entry in mapping.variables.items()
                    if source_name in ds.data_vars}
        if not selected:
            raise WRTEnvironmentalDataError(f"None of the variables of the mapping is part of the dataset "
                                            f"(dataset variables: {list(ds.data_vars)})")

    ignored = [name for name in ds.data_vars if name not in selected]
    if ignored:
        logger.debug(f"Source variables without mapping are dropped: {ignored}")

    data_vars = {}
    for source_name, entry in selected.items():
        data_vars[entry.to] = _normalise_variable(ds[source_name], source_name, entry, catalogue[entry.to])

    return _normalise_coords(xr.Dataset(data_vars))


def _rename_coords(ds: xr.Dataset, mapping: SourceMapping) -> xr.Dataset:
    rename = {**DEFAULT_COORD_RENAME, **mapping.coords.rename}
    rename = {old: new for old, new in rename.items() if old in ds.variables or old in ds.dims}
    return ds.rename(rename) if rename else ds


def _normalise_variable(da: xr.DataArray, source_name: str, entry: VariableMapping,
                        spec: VariableSpec) -> xr.DataArray:
    """Select the level, convert the unit and apply the sign convention of one variable."""
    label = f"'{source_name}' -> '{spec.name}'"

    # 1. select level
    for dim, value in entry.select.items():
        if dim in da.dims:
            method = 'nearest' if np.issubdtype(da[dim].dtype, np.number) else None
            da = da.sel({dim: value}, method=method)
            logger.debug(f"{label}: selected {dim}={da[dim].values} (requested {value})")
            da = da.drop_vars(dim)
        elif dim in da.coords:
            da = da.drop_vars(dim)  # already reduced to one value
        else:
            raise WRTEnvironmentalDataError(f"{label}: cannot select '{dim}', the variable has dimensions {da.dims}")

    # 2. check the dimensions
    if set(da.dims) != set(spec.dims):
        raise WRTEnvironmentalDataError(f"{label}: dimensions {da.dims} (after level selection) do not match the "
                                        f"catalogue dimensions {spec.dims}")
    da = da.transpose(*spec.dims)
    da = da.reset_coords(drop=True)

    # 3. scale, offset and unit
    unit_string = entry.units if entry.units is not None else da.attrs.get('units')
    if unit_string is None:
        raise WRTEnvironmentalDataError(f"{label}: the variable has no 'units' attribute. Set 'units' in the "
                                        "mapping.")
    source_unit = parse_source_unit(unit_string)
    if not source_unit.is_equivalent(spec.unit, u.temperature()):
        raise WRTEnvironmentalDataError(f"{label}: unit '{unit_string}' cannot be converted to '{spec.unit}'")
    if entry.scale != 1.0 or entry.offset != 0.0:
        da = da * entry.scale + entry.offset
    factor, shift = _affine_conversion(source_unit, spec.unit)
    if factor != 1.0 or shift != 0.0:
        da = da * factor + shift

    # 4. sign convention of vertical quantities (no 'positive' in the mapping: same as the catalogue)
    if entry.positive is not None and entry.positive != spec.positive:
        da = -da

    # 6. data type and attributes
    da = da.astype(DTYPE)
    da.attrs = {'units': spec.unit.to_string(), 'standard_name': spec.name, 'source_name': source_name}
    da.name = spec.name
    return da


def _affine_conversion(source_unit: u.UnitBase, target_unit: u.UnitBase) -> tuple[float, float]:
    """
    Return ``(factor, shift)`` with ``target = factor * source + shift``.

    All unit conversions of astropy (including temperatures) are affine, so two points define the conversion. This
    allows converting lazy (dask) arrays without loading them.
    """
    shift = (0. * source_unit).to_value(target_unit, equivalencies=u.temperature())
    factor = (1. * source_unit).to_value(target_unit, equivalencies=u.temperature()) - shift
    return float(factor), float(shift)


def _normalise_coords(ds: xr.Dataset) -> xr.Dataset:
    """Longitude in [-180, 180], ascending latitude and longitude, time as datetime64."""
    for coord in ('latitude', 'longitude'):
        if coord not in ds.coords:
            raise WRTEnvironmentalDataError(f"The dataset has no coordinate '{coord}'")

    lon = ds['longitude']
    if (lon > 180).any() or (lon < -180).any():
        ds = ds.assign_coords(longitude=((lon + 180) % 360) - 180)
    for coord in ('latitude', 'longitude'):
        values = ds[coord].values
        if values.size > 1 and not np.all(np.diff(values) > 0):
            ds = ds.sortby(coord)
        if np.unique(ds[coord].values).size != ds[coord].size:
            raise WRTEnvironmentalDataError(f"Coordinate '{coord}' contains duplicate values")

    if 'time' in ds.dims:
        if not np.issubdtype(ds['time'].dtype, np.datetime64):
            raise WRTEnvironmentalDataError(f"Coordinate 'time' must be datetime64 (UTC), not {ds['time'].dtype}")
        if ds['time'].size > 1 and not np.all(np.diff(ds['time'].values) > np.timedelta64(0)):
            ds = ds.sortby('time')

    ds = ds.assign_coords(latitude=ds['latitude'].astype('float64'), longitude=ds['longitude'].astype('float64'))
    return ds
