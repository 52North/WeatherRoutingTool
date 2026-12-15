"""
Facade of the environmental data module: ``EnvironmentalDataService``.

The service has two tasks:

- at setup: collect the variable requests of the modules that need environmental data (consumption model,
  constraints, algorithm, graphics), check them against the configured provider and load the data;
- at runtime: answer vectorised queries for points (``sample``) and fields (``field``).

Consumers only use canonical variable names (``catalogue.yaml``) and never access files or providers.
"""
import logging
from collections import defaultdict
from typing import Iterable, Optional, Sequence, Union

import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

import WeatherRoutingTool.utils.formatting as form
from WeatherRoutingTool.environmental_data.catalogue import get_variable, variable_catalogue
from WeatherRoutingTool.environmental_data.environment_along_route import EnvironmentAlongRoute
from WeatherRoutingTool.environmental_data.interface import Coverage, EnvironmentalDataProvider, VariableRequest
from WeatherRoutingTool.environmental_data.normaliser import validate
from WeatherRoutingTool.utils.errors import WRTEnvironmentalDataError

logger = logging.getLogger('WRT.environmental_data')

METHODS = ('nearest', 'linear')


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

        Before loading, the coverage of every requested variable is checked against ``required_coverage``.

        :raises WRTEnvironmentalDataError: if a requested variable is not available or does not cover the area and
            time range of the routing run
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
        :return: field with canonical name, unit attribute and dimensions (latitude, longitude[, time])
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
        dimensions (bilinear for static fields); points outside the data are NaN.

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

        values = {}
        if method == 'nearest':
            for (ds_id, dims), group in self._group(names).items():
                values.update(self._sample_nearest(group, dims, lat, lon, time))
        else:
            for name in names:
                values[name] = self._sample_linear(name, lat, lon, time)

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
        ds = self._datasets[names[0]]
        indexers = {'latitude': xr.DataArray(lat, dims='point'), 'longitude': xr.DataArray(lon, dims='point')}
        if 'time' in dims:
            if time is None:
                raise WRTEnvironmentalDataError(f"Variables {names} depend on time, but no time is given")
            indexers['time'] = xr.DataArray(time, dims='point')
        sampled = ds[names].sel(indexers, method='nearest')
        return {name: sampled[name].to_numpy() for name in names}

    def _sample_linear(self, name, lat, lon, time):
        da = self._datasets[name][name]
        if name not in self._interpolators:
            axes = [da[dim].values.astype('datetime64[ns]').astype('float64') if dim == 'time' else da[dim].values
                    for dim in da.dims]
            self._interpolators[name] = RegularGridInterpolator(tuple(axes), da.values, method='linear',
                                                                bounds_error=False, fill_value=np.nan)
        coords = {'latitude': lat, 'longitude': lon}
        if 'time' in da.dims:
            if time is None:
                raise WRTEnvironmentalDataError(f"Variable '{name}' depends on time, but no time is given")
            coords['time'] = time.astype('float64')
        points = np.column_stack([coords[dim] for dim in da.dims])
        return self._interpolators[name](points)
