"""
Facade of the environmental data module: ``EnvironmentalDataService``.

The service has two tasks:

- at setup: collect the variable requests of the modules that need environmental data (consumption model,
  constraints, algorithm, graphics), check them against the configured provider and load the data;
- at runtime: answer vectorised queries for points (``sample``) and fields (``field``).

Consumers only use canonical variable names (``catalogue.yaml``) and never access files or providers.

Missing values (NaN) are handled per variable as the catalogue defines it (``missing``): passed on (``nan``),
replaced by the nearest cell with a value within ``NEAREST_VALID_CELLS`` grid cells (``nearest_valid``, e.g. for
points at sea whose nearest cell is a land cell of the ocean data) or treated as an error (``error``).
"""
import logging
from collections import defaultdict
from typing import Iterable, Optional, Sequence, Union

import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt

import WeatherRoutingTool.utils.formatting as form
from WeatherRoutingTool.environmental_data.catalogue import get_variable, variable_catalogue
from WeatherRoutingTool.environmental_data.environment_along_route import EnvironmentAlongRoute
from WeatherRoutingTool.environmental_data.interface import Coverage, EnvironmentalDataProvider, VariableRequest
from WeatherRoutingTool.environmental_data.normaliser import validate
from WeatherRoutingTool.utils.errors import WRTEnvironmentalDataError

logger = logging.getLogger('WRT.environmental_data')

METHODS = ('nearest', 'linear')

#: search radius in grid cells of the missing-data policy ``nearest_valid``. The land mask of the routing (about 1 km)
#: is finer than the grid of ocean data (e.g. 1/12°, about 9 km), so a point at sea can have a land cell as nearest
#: cell; the next cell with a value is then at most a few cells away. Points further away (e.g. inland) stay NaN.
NEAREST_VALID_CELLS = 2


def resolve(requests: Iterable[VariableRequest],
            providers: Sequence[EnvironmentalDataProvider]) -> dict[str, EnvironmentalDataProvider]:
    """
    Assign a provider to every requested variable.

    For now exactly one provider is used per run, so this only checks that it offers every requested variable.
    Rules for choosing between several providers can be added here later without changing the consumers.

    :param requests: variable requests
    :type requests: iterable of VariableRequest
    :param providers: providers, in order of priority
    :type providers: sequence of EnvironmentalDataProvider
    :return: canonical name → provider
    :rtype: dict
    :raises WRTEnvironmentalDataError: if a requested variable is not offered by any provider
    """
    available = [(provider, provider.available_variables()) for provider in providers]
    resolution = {}
    missing = defaultdict(list)
    for request in requests:
        provider = next((provider for provider, variables in available if request.name in variables), None)
        if provider is None:
            missing[request.name].append(request.requested_by)
        else:
            resolution[request.name] = provider
    if missing:
        details = '; '.join(f"'{name}' required by {', '.join(sorted(set(by)))}" for name, by in missing.items())
        if not providers:
            raise WRTEnvironmentalDataError(f"No environmental data provider configured: {details}")
        names = ', '.join(f"'{provider.name}'" for provider in providers)
        raise WRTEnvironmentalDataError(f"Not available from provider {names}: {details}")
    return resolution


class EnvironmentalDataService:
    """
    Single entry point to environmental data for all other modules of the WRT.

    Usage: create the service with the provider, let every module ``request`` the variables it needs, call
    ``setup`` once and then query the data with ``sample`` and ``field``. Only requested variables can be queried.

    :param providers: the provider (for now at most one; a list is accepted for later extensions), or None if no
        environmental data is used (then no variable can be requested)
    :type providers: EnvironmentalDataProvider or list of EnvironmentalDataProvider or None
    :param required_coverage: area and time range of the routing run that every requested variable has to cover
        (static variables only the area); None for no check
    :type required_coverage: Coverage or None
    """

    def __init__(self, providers: Union[EnvironmentalDataProvider, Sequence[EnvironmentalDataProvider], None],
                 required_coverage: Optional[Coverage] = None):
        if providers is None:
            providers = []
        elif isinstance(providers, EnvironmentalDataProvider):
            providers = [providers]
        if len(providers) > 1:
            raise WRTEnvironmentalDataError("At most one environmental data provider can be configured")
        self.providers = list(providers)
        self.required_coverage = required_coverage
        self._requests: list[VariableRequest] = []
        self._datasets: dict[str, xr.Dataset] = {}  # canonical name → dataset that contains it
        self._interpolators: dict[str, RegularGridInterpolator] = {}
        self._valid_cells: dict[str, _ValidCellMap] = {}  # canonical name → replacement cells (nearest_valid)
        self._is_set_up = False

    # ------------------------------------------------------------------------------------------------------------
    # setup
    # ------------------------------------------------------------------------------------------------------------
    def request(self, variables: Iterable[str], requested_by: str):
        """
        Register variables that a module needs. Must be called before ``setup``; afterwards only variables that are
        already loaded can be requested.

        :param variables: canonical names or aliases
        :type variables: iterable of str
        :param requested_by: module that needs the variables, for error messages
        :type requested_by: str
        :raises WRTEnvironmentalDataError: if variables that are not loaded are requested after ``setup``
        """
        requests = [VariableRequest(name, requested_by) for name in variables]
        if self._is_set_up:
            not_loaded = [request.name for request in requests if request.name not in self._datasets]
            if not_loaded:
                raise WRTEnvironmentalDataError(f"Variables {not_loaded} requested by {requested_by} after the setup "
                                                "of the environmental data")
        self._requests.extend(requests)

    def available_variables(self) -> set[str]:
        """Canonical names of the variables that the configured providers offer (empty without provider)."""
        return set().union(*(provider.available_variables() for provider in self.providers))

    @property
    def requested_variables(self) -> list[str]:
        """Canonical names of all requested variables, in the order of the first request."""
        return list(dict.fromkeys(request.name for request in self._requests))

    def setup(self):
        """
        Check the requests against the provider and load the requested variables.

        Before loading, the coverage of every requested variable is checked against ``required_coverage``. After
        loading, variables with the missing-data policy ``error`` are checked for missing values within
        ``required_coverage``.

        :raises WRTEnvironmentalDataError: if a requested variable is not available, does not cover the area and
            time range of the routing run, or has missing values although it must never be missing
        """
        if self._is_set_up:
            return
        resolution = resolve(self._requests, self.providers)
        self._check_coverage(resolution)
        catalogue = variable_catalogue()
        by_provider = defaultdict(list)
        for name in self.requested_variables:
            by_provider[resolution[name]].append(name)
        for provider, names in by_provider.items():
            for ds in provider.load(names):
                validate(ds, catalogue)
                for name in ds.data_vars:
                    if name in names:
                        self._datasets[name] = ds
        not_loaded = [name for name in self.requested_variables if name not in self._datasets]
        if not_loaded:
            raise WRTEnvironmentalDataError(f"Variables {not_loaded} were not loaded by the provider")
        self._check_never_missing()
        self._prepare_nearest_valid()
        self._is_set_up = True
        if self._requests:
            logger.info(form.get_log_step(f"Environmental data loaded: {', '.join(self.requested_variables)}", 1))

    @property
    def is_set_up(self) -> bool:
        return self._is_set_up

    # ------------------------------------------------------------------------------------------------------------
    # queries
    # ------------------------------------------------------------------------------------------------------------
    def coverage(self, variables: Optional[Iterable[str]] = None) -> Coverage:
        """
        Return the area and time range covered by all given variables (default: all requested variables).

        Can be called before ``setup``; then the coverage reported by the provider is returned.
        """
        variables = self.requested_variables if variables is None else [get_variable(v).name for v in variables]
        if not variables:
            raise WRTEnvironmentalDataError("No environmental variables requested")
        if not self.providers:
            raise WRTEnvironmentalDataError("No environmental data provider configured")
        coverages = [Coverage.from_dataset(self._datasets[name]) if name in self._datasets
                     else self.providers[0].coverage(name) for name in variables]
        coverage = coverages[0]
        for other in coverages[1:]:
            coverage = coverage.intersection(other)
        return coverage

    def field(self, variable: str, time=None) -> xr.DataArray:
        """
        Return the field of a variable, optionally at the time step nearest to ``time``.

        :param variable: canonical name or alias
        :type variable: str
        :param time: time (datetime-like) or None for all time steps
        :return: field with canonical name, unit attribute and dimensions (latitude, longitude[, time]); missing
            values are NaN, whatever the missing-data policy of the variable
        :rtype: xarray.DataArray
        """
        name = self._check_requested([variable])[0]
        da = self._datasets[name][name]
        if time is not None and 'time' in da.dims:
            da = da.sel(time=np.datetime64(time, 'ns'), method='nearest')
        return da

    def sample(self, variables: Iterable[str], lat, lon, time=None, method: str = 'nearest') -> EnvironmentAlongRoute:
        """
        Sample variables at points.

        With ``method='nearest'`` the value of the nearest grid point in space and time is taken (points outside the
        data get the value at the border). With ``method='linear'`` the values are interpolated linearly in all
        dimensions (bilinear for static fields); points outside the data are NaN. Circular variables (angles) are
        interpolated via their sine and cosine, so that e.g. 350° and 10° give 0°.

        Missing values are then handled by the missing-data policy of each variable (``missing`` in the catalogue):
        ``nan`` passes them on, ``nearest_valid`` takes the value of the cell with a value that is nearest to the
        point's nearest cell, within ``NEAREST_VALID_CELLS`` grid cells (at the nearest time step; the replacement
        cells are computed at setup), and leaves the point NaN if there is none,
        ``error`` raises an error.

        :param variables: canonical names or aliases of requested variables
        :type variables: iterable of str
        :param lat: latitudes of the points
        :type lat: array-like
        :param lon: longitudes of the points, same shape as ``lat``
        :type lon: array-like
        :param time: times of the points (datetime-like), same shape as ``lat``; required for time-dependent
            variables
        :type time: array-like or None
        :param method: ``'nearest'`` or ``'linear'``
        :type method: str
        :return: values with canonical names and catalogue units, same shape as ``lat``; empty if no variables are
            given (also if the service is not set up)
        :rtype: EnvironmentAlongRoute
        :raises WRTEnvironmentalDataError: if a variable with the missing-data policy ``error`` is missing at a point
        """
        if method not in METHODS:
            raise WRTEnvironmentalDataError(f"Unknown sampling method '{method}', must be one of {METHODS}")
        variables = list(variables)
        if not variables:
            return EnvironmentAlongRoute()
        names = self._check_requested(variables)
        shape = np.shape(lat)
        lat = np.asarray(lat, dtype=float).ravel()
        lon = np.asarray(lon, dtype=float).ravel()
        if np.shape(lon) != np.shape(lat):
            raise WRTEnvironmentalDataError("lat and lon must have the same shape")
        if time is not None:
            time = np.asarray(time, dtype='datetime64[ns]').ravel()
            if time.shape != lat.shape:
                raise WRTEnvironmentalDataError("time must have the same shape as lat")

        # sample, then handle missing values by the policy of each variable; nearest sampling passes on the nearest
        # grid indices it computed, so that the policy does not compute them again
        values = {}
        if method == 'nearest':
            for (ds_id, dims), group in self._group(names).items():
                sampled, indices = self._sample_nearest(group, dims, lat, lon, time)
                for name in group:
                    values[name] = self._apply_missing_policy(name, sampled[name], lat, lon, time, indices)
        else:
            for name in names:
                values[name] = self._apply_missing_policy(name, self._sample_linear(name, lat, lon, time), lat, lon,
                                                          time)

        env = {name: values[name].reshape(shape) * get_variable(name).unit for name in names}
        return EnvironmentAlongRoute(env)

    # ------------------------------------------------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------------------------------------------------
    def _check_coverage(self, resolution):
        """Check that every requested variable covers ``required_coverage``; variables are grouped by coverage."""
        if self.required_coverage is None:
            return
        not_covered = defaultdict(list)  # coverage -> variables
        for name in self.requested_variables:
            coverage = resolution[name].coverage(name)
            if not coverage.covers(self.required_coverage):
                not_covered[coverage].append(name)
        if not_covered:
            details = '; '.join(f"{', '.join(names)} only cover {coverage}" for coverage, names in not_covered.items())
            raise WRTEnvironmentalDataError(f"The environmental data does not cover the area and time range of the "
                                            f"routing ({self.required_coverage}): {details}")

    def _check_requested(self, variables) -> list[str]:
        if not self._is_set_up:
            raise WRTEnvironmentalDataError("The environmental data has not been set up")
        names = [get_variable(variable).name for variable in variables]
        not_requested = [name for name in names if name not in self._datasets]
        if not_requested:
            raise WRTEnvironmentalDataError(f"Variables {not_requested} have not been requested")
        return names

    def _group(self, names):
        """Group variables by dataset and dimensions, so that each group is sampled with one selection."""
        groups = defaultdict(list)
        for name in names:
            ds = self._datasets[name]
            groups[(id(ds), ds[name].dims)].append(name)
        return groups

    def _sample_nearest(self, names, dims, lat, lon, time):
        """
        Return the values of the nearest grid points of variables of one dataset (without missing-data policy) and
        the nearest grid indices.
        """
        ds = self._datasets[names[0]]
        if 'time' in dims and time is None:
            raise WRTEnvironmentalDataError(f"Variables {names} depend on time, but no time is given")
        # FIXME: points outside the area or the time range of the data silently get the values of the border cells or
        #  of the first/last time step (the nearest grid point); they are not treated as missing. This happens for
        #  routes that leave DEFAULT_MAP or end after DEPARTURE_TIME + TIME_FORECAST, unless the constraints 'on_map'
        #  and 'in_time' are used (the routing setup only warns, see routing_setup._warn_about_missing_bounds).
        indices = _nearest_indices(ds, dims, lat, lon, time)
        # keeps the dtype of the data
        values = {name: ds[name].values[tuple(indices[dim] for dim in ds[name].dims)] for name in names}
        return values, indices

    def _sample_linear(self, name, lat, lon, time):
        """Return the linearly interpolated values of a variable (without missing-data policy)."""
        da = self._datasets[name][name]
        circular = get_variable(name).circular
        if name not in self._interpolators:
            axes = [da[dim].values.astype('datetime64[ns]').astype('float64') if dim == 'time' else da[dim].values
                    for dim in da.dims]
            # Keep floating-point data (usually float32) as it is: the interpolator stores the array it gets, so a
            # conversion to float64 would add a copy of the whole grid (twice the size). The interpolated values are
            # float64 anyway. Integer data is converted because it cannot hold NaN.
            data = da.values if np.issubdtype(da.dtype, np.floating) else da.values.astype(float)
            # angles are interpolated via their sine and cosine, not linearly across 0°/360°
            parts = (np.sin(np.radians(data)), np.cos(np.radians(data))) if circular else (data,)
            self._interpolators[name] = [RegularGridInterpolator(tuple(axes), part, method='linear',
                                                                 bounds_error=False, fill_value=np.nan)
                                         for part in parts]
        coords = {'latitude': lat, 'longitude': lon}
        if 'time' in da.dims:
            if time is None:
                raise WRTEnvironmentalDataError(f"Variable '{name}' depends on time, but no time is given")
            coords['time'] = time.astype('float64')
        points = np.column_stack([coords[dim] for dim in da.dims])
        results = [interpolator(points) for interpolator in self._interpolators[name]]
        if circular:
            sin, cos = results
            return np.degrees(np.arctan2(sin, cos)) % 360
        return results[0]

    def _apply_missing_policy(self, name, values, lat, lon, time, indices=None):
        """
        Handle the missing values of sampled values by the missing-data policy of the variable.

        ``indices`` are the nearest grid indices of the points, if they are already known (nearest sampling);
        otherwise they are computed for the points with missing values.
        """
        missing = np.isnan(values)
        if not missing.any():
            return values
        policy = get_variable(name).missing
        if policy == 'error':
            raise WRTEnvironmentalDataError(f"Variable '{name}' is missing at {int(missing.sum())} of {missing.size} "
                                            "points, although it must never be missing (missing-data policy "
                                            "'error'); are the points outside the data?")
        if policy == 'nearest_valid':
            da = self._datasets[name][name]
            if indices is None:
                indices = _nearest_indices(da, da.dims, lat[missing], lon[missing],
                                           None if time is None else time[missing])
            else:
                indices = {dim: index[missing] for dim, index in indices.items()}
            values = values.copy()
            values[missing] = self._nearest_valid(name, indices)
        return values

    def _nearest_valid(self, name, indices):
        """
        Return the values of the replacement cells (prepared at setup) of the given nearest cells; NaN where there is
        no cell with a value within ``NEAREST_VALID_CELLS`` cells.
        """
        da = self._datasets[name][name]
        i_time = indices.get('time')
        i_lat, i_lon = self._valid_cells[name].lookup(i_time, indices['latitude'], indices['longitude'])
        found = i_lat >= 0
        cell = {'latitude': np.where(found, i_lat, 0), 'longitude': np.where(found, i_lon, 0)}
        if i_time is not None:
            cell['time'] = i_time
        values = da.values[tuple(cell[dim] for dim in da.dims)]
        return np.where(found, values, np.nan)

    def _prepare_nearest_valid(self):
        """Prepare the replacement cells of the variables with the missing-data policy ``nearest_valid``."""
        for name in self.requested_variables:
            if get_variable(name).missing == 'nearest_valid':
                self._valid_cells[name] = _ValidCellMap(self._datasets[name][name], NEAREST_VALID_CELLS)

    def _check_never_missing(self):
        """Check that variables with the missing-data policy ``error`` have no missing values within the run."""
        for name in self.requested_variables:
            if get_variable(name).missing != 'error':
                continue
            da = _within_coverage(self._datasets[name][name], self.required_coverage)
            n_missing = int(da.isnull().sum())
            if n_missing:
                where = f" within {self.required_coverage}" if self.required_coverage is not None else ""
                raise WRTEnvironmentalDataError(f"Variable '{name}' has {n_missing} missing values (NaN){where}, "
                                                "although it must never be missing (missing-data policy 'error')")


def _nearest_indices(data, dims, lat, lon, time):
    """Return the indices of the nearest grid points along latitude, longitude and (if in ``dims``) time."""
    indices = {'latitude': data.indexes['latitude'].get_indexer(lat, method='nearest'),
               'longitude': data.indexes['longitude'].get_indexer(lon, method='nearest')}
    if 'time' in dims:
        indices['time'] = data.indexes['time'].get_indexer(np.asarray(time, dtype='datetime64[ns]'),
                                                           method='nearest')
    return indices


def _within_coverage(da: xr.DataArray, coverage: Optional[Coverage]) -> xr.DataArray:
    """
    Return the part of a field within a coverage, widened by one grid cell on every side, as nearest-neighbour
    sampling at the border of the coverage may use these cells.
    """
    if coverage is None:
        return da
    bounds = {'latitude': (coverage.lat_min, coverage.lat_max), 'longitude': (coverage.lon_min, coverage.lon_max)}
    if 'time' in da.dims and coverage.time_start is not None:
        bounds['time'] = (np.datetime64(coverage.time_start, 'ns'), np.datetime64(coverage.time_end, 'ns'))
    selection = {}
    for dim, (low, high) in bounds.items():
        index = da.indexes[dim]
        first = max(int(index.get_indexer([low], method='nearest')[0]) - 1, 0)
        last = min(int(index.get_indexer([high], method='nearest')[0]) + 1, len(index) - 1)
        selection[dim] = slice(first, last + 1)
    return da.isel(selection)


class _ValidCellMap:
    """
    Replacement cells of a field for the missing-data policy ``nearest_valid``.

    For every cell, the index of the nearest cell with a value (the cell itself if it has a value) within
    ``radius`` cells along latitude and longitude, or -1 if there is none. The distance is computed on a local plane
    (longitude differences scaled with the cosine of the mean latitude). Time steps with the same missing cells (e.g.
    the same land mask) share one map, so usually there is one map per field.

    :param da: canonical field with dimensions (time, latitude, longitude) or (latitude, longitude)
    :type da: xarray.DataArray
    :param radius: search radius in grid cells
    :type radius: int
    """

    def __init__(self, da: xr.DataArray, radius: int):
        data = np.asarray(da.values)
        masks = np.isnan(data if 'time' in da.dims else data[None])
        lat, lon = da['latitude'].values, da['longitude'].values
        spacing = (_spacing(lat), _spacing(lon) * np.cos(np.radians(np.mean(lat))))

        mask_ids = {}
        self.time_to_map = np.empty(len(masks), dtype=np.int32)
        maps = []
        for i_time, mask in enumerate(masks):
            key = mask.tobytes()
            if key not in mask_ids:
                mask_ids[key] = len(maps)
                maps.append(self._replacement_cells(mask, spacing, radius))
            self.time_to_map[i_time] = mask_ids[key]
        self.lat_index = np.stack([m[0] for m in maps])
        self.lon_index = np.stack([m[1] for m in maps])

    @staticmethod
    def _replacement_cells(mask, spacing, radius):
        rows, cols = np.indices(mask.shape)
        if not mask.any():
            return rows.astype(np.int32), cols.astype(np.int32)
        if mask.all():
            return np.full(mask.shape, -1, np.int32), np.full(mask.shape, -1, np.int32)
        # nearest cell without NaN for every cell (distance_transform_edt measures the distance to the nearest zero)
        _, (near_rows, near_cols) = distance_transform_edt(mask, sampling=spacing, return_indices=True)
        too_far = (np.abs(near_rows - rows) > radius) | (np.abs(near_cols - cols) > radius)
        return (np.where(too_far, -1, near_rows).astype(np.int32),
                np.where(too_far, -1, near_cols).astype(np.int32))

    def lookup(self, i_time, i_lat, i_lon):
        """Return the replacement cells (latitude and longitude indices; -1 if none) of the given cells."""
        i_map = self.time_to_map[i_time] if i_time is not None else 0
        return self.lat_index[i_map, i_lat, i_lon], self.lon_index[i_map, i_lat, i_lon]


def _spacing(axis):
    """Return the grid spacing of a coordinate axis (1 for an axis with a single value)."""
    return float(np.mean(np.diff(axis))) if len(axis) > 1 else 1.0
