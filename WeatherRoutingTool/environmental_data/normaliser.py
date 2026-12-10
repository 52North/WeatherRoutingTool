"""
Normalise source datasets to canonical variables and validate canonical datasets.

``normalise`` applies a mapping (``environmental_data/mapping.py``) and a target catalogue to a dataset once, when the
data is loaded. Afterwards the data has canonical names, the target units and dimensions and the coordinate
conventions, so no other module needs to know source names. All operations are lazy if the dataset is backed by dask,
so the data is not loaded into memory here.

``validate`` checks a dataset that is expected to be canonical already, e.g. data that was normalised by another tool.

The target catalogue is passed in (for the WRT: ``environmental_data.catalogue.variable_catalogue()``), so this
module does not depend on the WRT variable catalogue and can be moved to maridatadownloader (see
``weather_refactoring/weather_data_package_split.md``). A target catalogue maps canonical names to descriptions with
the attributes of ``TargetVariable``.
"""
import logging
from typing import Iterable, Mapping, Optional, Protocol

import numpy as np
import pandas as pd
import xarray as xr
from astropy import units as u

from WeatherRoutingTool.environmental_data.mapping import (SourceMapping, VariableMapping, check_mapping,
                                                           parse_source_unit)
from WeatherRoutingTool.utils.errors import WRTEnvironmentalDataError

logger = logging.getLogger('WRT.environmental_data')

#: Coordinate names that are renamed by default.
DEFAULT_COORD_RENAME = {'lat': 'latitude', 'lon': 'longitude'}

#: Coordinates of a canonical dataset.
CANONICAL_COORDS = ('time', 'latitude', 'longitude')

DTYPE = 'float32'


class TargetVariable(Protocol):
    """Description of one canonical variable of a target catalogue (e.g. ``catalogue.VariableSpec``)."""
    name: str  #: canonical name
    unit: u.UnitBase  #: unit of the canonical variable
    dims: tuple  #: dimensions of the canonical variable, in this order
    positive: Optional[str]  #: ``'up'`` or ``'down'`` for vertical quantities, else None


TargetCatalogue = Mapping[str, TargetVariable]


def normalise(ds: xr.Dataset, mapping: SourceMapping, target: TargetCatalogue,
              variables: Optional[Iterable[str]] = None) -> xr.Dataset:
    """
    Convert a source dataset to canonical variables.

    The steps are:

    1. rename coordinates (``lat``/``lon`` and the renaming of the mapping);
    2. select the vertical level (or other dimensions) given by ``select``, which removes these dimensions;
    3. apply ``scale`` and ``offset`` and convert to the target unit;
    4. apply the sign convention of vertical quantities (``positive``);
    5. normalise the coordinates: longitude in [-180, 180], ascending latitude and longitude, time as ``datetime64``;
    6. cast to float32;
    7. check the result with ``validate``.

    Source variables that are not part of the mapping are dropped. Missing values stay NaN.

    :param ds: dataset with source names
    :type ds: xarray.Dataset
    :param mapping: mapping of the source
    :type mapping: SourceMapping
    :param target: target catalogue, canonical name → ``TargetVariable``
    :type target: Mapping
    :param variables: canonical names of the requested variables. If None, all variables of the mapping that are
        part of the dataset are converted.
    :type variables: iterable of str or None
    :return: dataset with canonical names; every variable has the attributes ``units`` (target unit),
        ``standard_name`` (canonical name) and ``source_name``
    :rtype: xarray.Dataset
    :raises WRTEnvironmentalDataError: if a used mapping entry does not fit the target, a requested variable is
        missing or a variable cannot be converted
    """
    ds = _rename_coords(ds, mapping)

    if variables is not None:
        variables = list(variables)
        unknown = [name for name in variables if name not in target]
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

    # only the entries that are used must fit the target, so a mapping of several sources can be used with a target
    # catalogue that contains only some of their variables
    check_mapping(mapping.model_copy(update={'variables': selected}), target, mapping.description or 'mapping')

    ignored = [name for name in ds.data_vars if name not in selected]
    if ignored:
        logger.debug(f"Source variables without mapping are dropped: {ignored}")

    data_vars = {}
    for source_name, entry in selected.items():
        data_vars[entry.to] = _normalise_variable(ds[source_name], source_name, entry, target[entry.to])

    ds_canonical = _normalise_coords(xr.Dataset(data_vars))
    return validate(ds_canonical, target, variables)


def validate(ds: xr.Dataset, target: TargetCatalogue, variables: Optional[Iterable[str]] = None) -> xr.Dataset:
    """
    Check that a dataset consists of canonical variables of a target catalogue.

    Checked are: every variable is part of the target catalogue and has its dimensions (in this order), the data type
    float32 and a ``units`` attribute equal to the target unit; the coordinates are ``time`` (``datetime64``,
    ascending), ``latitude`` (ascending) and ``longitude`` (ascending, in [-180, 180]) without duplicates. The data is
    not loaded.

    :param ds: dataset to check
    :type ds: xarray.Dataset
    :param target: target catalogue, canonical name → ``TargetVariable``
    :type target: Mapping
    :param variables: canonical names that must be part of the dataset; if None, any non-empty subset of the target
        catalogue is accepted
    :type variables: iterable of str or None
    :return: the dataset
    :rtype: xarray.Dataset
    :raises WRTEnvironmentalDataError: if the dataset is not canonical
    """
    if not ds.data_vars:
        raise WRTEnvironmentalDataError("The dataset contains no variables")
    if variables is not None:
        missing = [name for name in variables if name not in ds.data_vars]
        if missing:
            raise WRTEnvironmentalDataError(f"Variables {missing} are not part of the dataset")

    for name, da in ds.data_vars.items():
        if name not in target:
            raise WRTEnvironmentalDataError(f"'{name}' is not a canonical name of the target catalogue")
        spec = target[name]
        if da.dims != tuple(spec.dims):
            raise WRTEnvironmentalDataError(f"'{name}': dimensions {da.dims} do not match the catalogue dimensions "
                                            f"{tuple(spec.dims)}")
        if da.dtype != np.dtype(DTYPE):
            raise WRTEnvironmentalDataError(f"'{name}': data type {da.dtype}, expected {DTYPE}")
        unit_string = da.attrs.get('units')
        if unit_string is None:
            raise WRTEnvironmentalDataError(f"'{name}': the variable has no 'units' attribute")
        if parse_source_unit(unit_string) != spec.unit:
            raise WRTEnvironmentalDataError(f"'{name}': unit '{unit_string}' is not the catalogue unit '{spec.unit}'")

    extra = [coord for coord in ds.coords if coord not in CANONICAL_COORDS]
    if extra:
        raise WRTEnvironmentalDataError(f"Unexpected coordinates {extra}")
    for coord in ('latitude', 'longitude'):
        if coord not in ds.coords:
            raise WRTEnvironmentalDataError(f"The dataset has no coordinate '{coord}'")
        _check_ascending(ds[coord].values, coord)
    lon = ds['longitude'].values
    if lon.size and (lon.min() < -180 or lon.max() > 180):
        raise WRTEnvironmentalDataError("Coordinate 'longitude' must be in [-180, 180]")
    if 'time' in ds.coords:
        if not np.issubdtype(ds['time'].dtype, np.datetime64):
            raise WRTEnvironmentalDataError(f"Coordinate 'time' must be datetime64 (UTC), not {ds['time'].dtype}")
        _check_ascending(ds['time'].values, 'time')
    return ds


def _check_ascending(values, coord):
    index = pd.Index(values)
    if not index.is_unique:
        raise WRTEnvironmentalDataError(f"Coordinate '{coord}' contains duplicate values")
    if not index.is_monotonic_increasing:
        raise WRTEnvironmentalDataError(f"Coordinate '{coord}' is not in ascending order")


def _rename_coords(ds: xr.Dataset, mapping: SourceMapping) -> xr.Dataset:
    rename = {**DEFAULT_COORD_RENAME, **mapping.coords.rename}
    rename = {old: new for old, new in rename.items() if old in ds.variables or old in ds.dims}
    return ds.rename(rename) if rename else ds


def _normalise_variable(da: xr.DataArray, source_name: str, entry: VariableMapping,
                        spec: TargetVariable) -> xr.DataArray:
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
                                        f"catalogue dimensions {tuple(spec.dims)}")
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
    """Longitude in [-180, 180], ascending latitude, longitude and time; latitude and longitude as float64."""
    for coord in ('latitude', 'longitude'):
        if coord not in ds.coords:
            raise WRTEnvironmentalDataError(f"The dataset has no coordinate '{coord}'")

    lon = ds['longitude']
    if (lon > 180).any() or (lon < -180).any():
        ds = ds.assign_coords(longitude=((lon + 180) % 360) - 180)
    for coord in ('latitude', 'longitude', 'time'):
        if coord in ds.dims and ds[coord].size > 1 and not ds.indexes[coord].is_monotonic_increasing:
            ds = ds.sortby(coord)

    return ds.assign_coords(latitude=ds['latitude'].astype('float64'), longitude=ds['longitude'].astype('float64'))
